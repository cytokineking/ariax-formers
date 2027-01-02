# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Hybrid Structural + 1-Block Meta-FX PyTorch Converter for ``ariax-formers``.

Three-stage standalone conversion pipeline (zero upstream class-path fragility,
zero silent numerical corruption):

  1. **Stage 1 — Bottom-Up Structural Discovery (``nn.Module``):**
     Walks ``model.named_modules()`` bottom-up, recognizing homogeneous
     block stacks (``ModuleList``) across Boltz-2, BoltzGen, Protenix v1/v2,
     OpenFold3 v0.4.5/v0.5.0, ESMFold2, OpenDDE, RF3, Chai-1, ESMC/ESM2,
     MSAModule, DiffusionTransformer, and arbitrary forked/custom subclasses
     via both existing dialect extractors and a generic structural
     parameter-shape recognizer.
  2. **Stage 2 — Bounded 1-Block Meta / ``torch.fx`` Semantic Fingerprinter:**
     Produces a canonical :class:`ArchitectureDescriptor` recording full
     geometry & semantic flags, runs bounded (<2 ms) structural + FX/AST checks
     on block 0 (plus uniformity across all blocks), and strictly rejects
     unsafe topologies:
       - BoltzGen double-gated ``ConditionedTransitionBlock``
       - ``H_tri * D_tri != C_z`` (e.g. ``Protenix(c_z=256, hidden_scale_up=False)``)
       - Unsupported ``C_z`` widths outside the active native core ABI
       - OpenFold3 ``END_NO_T`` vs OpenBind-0 bias-transpose mismatch
       - Dynamic data-dependent Python control flow / unrecognized hooks /
         training mode (fail open cleanly; eval modules with ``p.requires_grad``
         wrap as ``eval_nograd_only`` and fail open whenever autograd is active).
  3. **Stage 3 — Mandatory First-Use Numerical Verification Gate (``verify=True``):**
     On the first forward (and first frozen-weight autograd backward) call for
     each ``(arch_fingerprint, param_version_tuple, device, dtype, shape_regime)``
     key, executes BOTH ``_orig_forward`` and native ``ariax_formers`` and checks
     finite outputs, valid- & masked-region cosine/rel-L2, backward gradient
     cosine/rel-L2, and CUDA native dispatch hit counter. Any failure records
     exact diagnostics into :class:`ConvertReport` and automatically fails open
     and reverts the submodule to ``_orig_forward``.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
import functools
import hashlib
import inspect
import itertools
import json
import logging
import math
import os
import statistics
import sys
import textwrap
import threading
import time
import types
from typing import Any, Callable, Mapping, Sequence
import weakref

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core.backends import configured_precision
from ariax_formers.core.contract import (
    CallContract,
    any_value,
    bind_strict,
    one_of,
    record_decline,
    record_dispatch,
    verify_enabled,
    verify_output_structure,
)
from ariax_formers.core.env import native_trunk_enabled, verbose_summary_enabled
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    PATCH_SOURCE_AUTO_PTH,
    PATCH_SOURCE_EXPLICIT,
    PatchOwnershipError,
    _BoundInstancePatch,
    clear_instance_autopatch_opted_out,
    get_instance_patch_owner,
    get_instance_patch_source,
    is_instance_method_patched,
    mark_instance_autopatch_opted_out,
    patch_instance_method,
    unpatch_instance_method,
)
from ariax_formers.plugins import boltz2 as _boltz2_plugin
from ariax_formers.plugins import boltzgen as _boltzgen_plugin
from ariax_formers.plugins import esmfold2 as _esmfold2_plugin
from ariax_formers.plugins import openfold3 as _of3_plugin
from ariax_formers.plugins import protenix as _protenix_plugin
from ariax_formers.torch.build import UnsupportedCudaArchError, detect_cuda_arch_id
from ariax_formers.torch import ops as _torch_ops
from ariax_formers.torch.diffusion_adapters import (
    bf16_denoiser_enabled,
    detect_unified_atom_transformer,
    detect_unified_diffusion_transformer,
    extract_unified_atom_weights,
    extract_unified_diffusion_weights,
    repack_boltz2_packed_bias,
)
from ariax_formers.torch.ops import (
    ModelKind,
    OpFlag,
    _compute_pf_t0_tape_bytes,
    _is_native_pf_bwd_supported,
    clear_last_pf_route_stats,
    get_native_pf_hit_counts,
    pack_pairformer_slab,
    resolve_pf_vram_budget_bytes,
)
from ariax_formers.torch.weight_cache import (
    GLOBAL_BOLTZGEN_TENSOR_CACHE,
    GLOBAL_TORCH_SLAB_CACHE,
    TorchWeightSlabCache,
    _fast_raw_tensor_versions,
    _module_weight_epoch,
    _safe_version,
    is_in_graph_capture,
)

logger = logging.getLogger("ariax_formers.torch.convert")

# Core C-ABI v2.1 supported pair channel widths (csrc/core/abi/afm_pairformer_v2_api.h).
_SUPPORTED_PAIR_CZ: tuple[int, ...] = (64, 128, 192, 256, 320, 384, 448, 512)
_SUPPORTED_DIFF_CS: tuple[int, ...] = (128, 256, 384, 512, 768, 1024)
_SUPPORTED_DIFF_HS: tuple[int, ...] = (4, 8, 16, 32)
_SUPPORTED_DIFF_DS: tuple[int, ...] = (16, 24, 32, 36, 48, 64)
_SUPPORTED_TRANS_FACTORS: tuple[int, ...] = (2, 4)
_MAX_VERIFY_SEQ_LEN = 64
_VERIFY_SLICE_SEQ_LEN = 64
_VERIFY_FP32_DEEP_BLOCKS = 48
_VERIFY_FP32_DEEP_SLICE_SEQ_LEN = 64
_VERIFY_BWD_MAX_SEQ_LEN = 32
_VERIFY_3WAY_SEEDS: tuple[int, ...] = (0, 1, 2)
_VERIFY_3WAY_CAT_REL_L2_FACTOR = 2.5
_VERIFY_3WAY_CAT_REL_L2_FLOOR = 0.50
_VERIFY_3WAY_CAT_COS_MIN = 0.85
_VERIFY_3WAY_CAT_COS_STK_REF = 0.90
_FROZEN_SAMPLE_LIMIT = 16
_NONINF_REL_L2_FACTOR = 1.15
_NONINF_REL_L2_ADD = 0.02
_NONINF_COS_CAP = 0.99
_NONINF_COS_MARGIN = 0.015
_NONINF_STK_ACCURATE_THRESH = 0.01
_NONINF_AFM_MAX_WHEN_STK_ACCURATE = 0.05
_MAX_FP_HASH_BYTES = 128 * 1024 * 1024

_CANDIDATE_LAYER_ATTRS: tuple[str, ...] = (
    "layers",
    "blocks",
    "transformer_blocks",
    "encoder_layers",
    "evoformer_blocks",
    "pairformer_blocks",
)
_TRANSITION_ATTRS: tuple[str, ...] = (
    "transition",
    "conditioned_transition",
    "transition_z",
    "pair_transition",
    "transition_s",
    "single_transition",
    "msa_transition",
    "transition_m",
    "ff",
    "ffn",
)
_DIFF_APB_ATTRS: tuple[str, ...] = (
    *_boltz2_plugin._APB_ATTRS,
    "pair_bias_attn",
    "self_attn",
    "attn",
)
_DIFF_TRANS_ATTRS: tuple[str, ...] = (
    *_TRANSITION_ATTRS,
    "conditioned_transition_block",
    "token_transformer",
)
_DIFF_ADALN_ATTRS: tuple[str, ...] = (
    "adaln",
    "ada_ln",
    "a_ada_ln",
    "c_ada_ln",
    "adaptive_layernorm",
    "condition_norm",
    "norm_a",
    "layernorm_a",
)
_DIFF_STACK_LN_Z_ATTRS: tuple[str, ...] = ("layer_norm_z", "norm_z", "ln_z", "layernorm_z")
_DIFF_BIAS_PROJ_NAMES: tuple[str, ...] = ("proj_z", "linear_z", "linear_nobias_z", "z", "b_proj")
_DIFF_STACK_BIAS_PROJ_NAMES: tuple[str, ...] = ("proj_z", "pair_bias_proj", "bias_proj", "linear_z", "linear_nobias_z")
_DIFF_OG_ATTRS: tuple[str, ...] = (
    "og",
    "proj_og",
    "linear_og",
    "output_gate",
    "out_gate",
    "output_projection_linear",
    "linear_a_last",
    "linear_s",
)
_VALID_MODES: frozenset[str] = frozenset(
    {"auto", "exact", "bf16", "fast_mxfp8", "mxfp8", "fast_fp8_f16", "comp_storage", "inference"}
)
_FP8_MODES: frozenset[str] = frozenset({"fast_mxfp8", "mxfp8", "fast_fp8_f16"})
_DYNAMIC_CTRL_CALLS: frozenset[str] = frozenset({"item", "tolist", "numpy", "cpu"})

_CONVERT_LOCK = threading.RLock()
_CONVERT_STATE: weakref.WeakKeyDictionary[nn.Module, "_ConvertedModuleState"] = (
    weakref.WeakKeyDictionary()
)
_PARENT_HOIST_STATE: weakref.WeakKeyDictionary[nn.Module, tuple[str, ...]] = (
    weakref.WeakKeyDictionary()
)
_LAST_MODULE_STATS: weakref.WeakKeyDictionary[nn.Module, dict[str, Any]] = (
    weakref.WeakKeyDictionary()
)
_MASK_FLAG_HINT = threading.local()


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchitectureDescriptor:
    """Canonical structural & semantic descriptor of a discovered module stack."""

    family: str
    dialect: str
    model_kind: int
    n_blocks: int
    C_z: int = 0
    C_mid: int = 0
    H_tri: int = 0
    D_tri: int = 0
    C_s: int = 0
    C_s_cond: int = 0
    H_s: int = 0
    D_s: int = 0
    w_q: int = 0
    w_k: int = 0
    kv_mode: str = ""
    C_m: int = 0
    H_m: int = 0
    D_m: int = 0
    C_opm: int = 0
    trans_factor: int = 0
    pair_trans_hidden: int = 0
    single_trans_hidden: int = 0
    msa_trans_hidden: int = 0
    norm_kind: str = "LN"
    norm_has_offset: bool = True
    eps: float = 1e-5
    use_bias: bool = False
    tri_in_swap_ab: bool = False
    end_bias_no_transpose: bool = False
    trans_kind: str = "unknown"
    opm_after_pwa: bool = False
    has_q_bias: bool = False
    opm_bias_after_mean: bool = False
    skip_last_m_update: bool = False
    mask_convention: str = "unknown"
    attn_mask_bias: float = -1e9
    requires_grad_mode: str = "frozen"
    op_flags: int = 0
    fingerprint: str = ""
    returns_tuple: bool = False
    has_pair_norm_bias: bool = False

    def with_fingerprint(self) -> "ArchitectureDescriptor":
        payload = {
            k: v
            for k, v in asdict(self).items()
            if k not in ("fingerprint", "requires_grad_mode")
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]
        return ArchitectureDescriptor(**{**asdict(self), "fingerprint": digest})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConvertedModuleDescriptor:
    """Dry-run or post-conversion record for one discovered candidate module."""

    path: str
    module_type: str
    arch: ArchitectureDescriptor
    eligible: bool
    status: str  # "eligible" | "rejected" | "unsupported" | "converted" | "reverted" | "fail_open" | "skipped"
    reason: str
    detector: str
    meta_fx_verified: bool = False
    meta_fx_ms: float = 0.0
    resolve_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arch"] = self.arch.to_dict()
        return d


@dataclass
class ConvertReport:
    """Summary returned by :func:`convert`, updated live if Stage 3 reverts a module."""

    converted: list[ConvertedModuleDescriptor] = field(default_factory=list)
    rejected: list[ConvertedModuleDescriptor] = field(default_factory=list)
    reverted: list[ConvertedModuleDescriptor] = field(default_factory=list)
    skipped: list[ConvertedModuleDescriptor] = field(default_factory=list)
    descriptors: list[ConvertedModuleDescriptor] = field(default_factory=list)
    verification_failures: dict[str, dict[str, Any]] = field(default_factory=dict)
    mode: str = "auto"
    verify: bool = True
    allow_fp8: bool = False
    vram_tape_budget_gb: float | str = "auto"
    compile_glue: bool = False
    native_dispatch_hits: int = 0
    cuda_dispatch_hits: int = 0
    mps_dispatch_hits: int = 0
    cpu_dispatch_hits: int = 0
    fallback_hits: int = 0
    module_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def total_converted(self) -> int:
        return len(self.converted)

    @property
    def total_rejected(self) -> int:
        return len(self.rejected)

    def stats(self) -> dict[str, Any]:
        modules = {k: dict(v) for k, v in self.module_stats.items()}
        return {
            "native_hits": sum(int(v.get("native_hits", 0)) for v in modules.values()),
            "cuda_kernel_hits": self.cuda_dispatch_hits,
            "mps_kernel_hits": self.mps_dispatch_hits,
            "cpu_kernel_hits": self.cpu_dispatch_hits,
            "fallback_hits": sum(int(v.get("fallback_hits", 0)) for v in modules.values()),
            "modules": modules,
        }

    def summary(self) -> str:
        return (
            f"ConvertReport(mode={self.mode!r}, converted={len(self.converted)}, "
            f"rejected={len(self.rejected)}, reverted={len(self.reverted)}, "
            f"skipped={len(self.skipped)}, native_hits={self.native_dispatch_hits}, "
            f"fallback_hits={self.fallback_hits})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "verify": self.verify,
            "allow_fp8": self.allow_fp8,
            "vram_tape_budget_gb": self.vram_tape_budget_gb,
            "compile_glue": self.compile_glue,
            "native_dispatch_hits": self.native_dispatch_hits,
            "cuda_dispatch_hits": self.cuda_dispatch_hits,
            "mps_dispatch_hits": self.mps_dispatch_hits,
            "cpu_dispatch_hits": self.cpu_dispatch_hits,
            "fallback_hits": self.fallback_hits,
            "module_stats": {k: dict(v) for k, v in self.module_stats.items()},
            "errors": list(self.errors),
            "verification_failures": dict(self.verification_failures),
            "converted": [d.to_dict() for d in self.converted],
            "rejected": [d.to_dict() for d in self.rejected],
            "reverted": [d.to_dict() for d in self.reverted],
            "skipped": [d.to_dict() for d in self.skipped],
        }


@dataclass
class _CandidateSpec:
    path: str
    mod: nn.Module
    arch: ArchitectureDescriptor
    detector: str
    extractor: Callable[[nn.Module], dict[str, torch.Tensor]] | None = None
    arg_style: str = "auto"
    pre_reject_reason: str = ""
    is_stack: bool = True
    resolve_source: str = ""


class _UnsupportedPairMaskError(RuntimeError):
    """Raised internally when a non-separable or unclassifiable pair_mask reaches native dispatch."""


class _GraphCaptureUncachedSlabError(RuntimeError):
    """Raised internally when CUDA Graph capture encounters an uncached weight slab."""


class _PairNormBiasRequiresPrecompError(RuntimeError):
    """Raised internally when raw-Z diffusion has pair_norm.bias without precomp v2 hoisting."""


def _is_empty_list_tensor_tuple(val: Any) -> bool:
    """Return True iff *val* matches Biohub ``DiffusionTransformer`` ``(Tensor, [])`` output."""
    return (
        isinstance(val, tuple)
        and len(val) == 2
        and isinstance(val[0], torch.Tensor)
        and isinstance(val[1], list)
        and len(val[1]) == 0
    )


def _is_dynamo_compiling() -> bool:
    dynamo = getattr(torch, "_dynamo", None)
    is_comp = getattr(dynamo, "is_compiling", None)
    if callable(is_comp):
        try:
            return bool(is_comp())
        except Exception:
            return False
    return False


def _make_orig_caller(orig_attr: Any, saved_fwd_kind: str) -> Callable[..., Any]:
    """Bind an unbound original ``forward`` attribute without retaining ``self``."""
    if isinstance(orig_attr, (classmethod, staticmethod)):
        return lambda cur_mod, *a, **kw: orig_attr.__get__(cur_mod, type(cur_mod))(*a, **kw)
    if saved_fwd_kind == "attr":
        return lambda _cur_mod, *a, **kw: orig_attr(*a, **kw)
    return lambda cur_mod, *a, **kw: orig_attr(cur_mod, *a, **kw)


def _make_non_retaining_forward_ref(
    mod: nn.Module,
    orig_forward: Any,
) -> Callable[[], Callable[..., Any] | None]:
    """Store a bound ``mod.forward`` via ``WeakMethod`` to avoid GC cycles."""
    if isinstance(orig_forward, types.MethodType) and orig_forward.__self__ is mod:
        return weakref.WeakMethod(orig_forward)
    return lambda _fn=orig_forward: _fn


def _lookup_class_patch_info(cls: type, attr: str) -> tuple[str | None, str | None]:
    """Return ``(owner, source)`` for the defining class attribute in *cls*'s MRO."""
    for base in cls.__mro__:
        if attr in base.__dict__:
            return PATCH_MANAGER.get_owner(base, attr), PATCH_MANAGER.get_source(base, attr)
    return None, None


def _is_delegated_from_owning_plugin(cls_owner: str) -> bool:
    """Return True when ``convert()`` is called directly from *cls_owner*'s plugin module."""
    if not cls_owner:
        return False
    target_mod = f"ariax_formers.plugins.{cls_owner}"
    frame: types.FrameType | None = None
    try:
        frame = sys._getframe(1)
        for _ in range(12):
            if frame is None:
                break
            if frame.f_globals.get("__name__", "") == target_mod:
                return True
            frame = frame.f_back
    except ValueError:
        return False
    finally:
        del frame
    return False


def _bind_raw_class_forward(
    mod: nn.Module,
    raw_desc: Any,
) -> tuple[Callable[..., Any], tuple[str, Any]]:
    """Bind an unwrapped class descriptor to *mod* with a non-retaining restore token."""
    if isinstance(raw_desc, staticmethod):
        return raw_desc.__get__(mod, type(mod)), ("attr", raw_desc.__func__)
    if isinstance(raw_desc, classmethod):
        bound = raw_desc.__get__(mod, type(mod))
        return bound, ("attr", bound)
    if hasattr(raw_desc, "__get__"):
        bound = raw_desc.__get__(mod, type(mod))
        saved: tuple[str, Any] = ("bound_method", raw_desc) if callable(raw_desc) else ("del", None)
        return bound, saved
    return raw_desc, ("attr", raw_desc)


def _capture_true_orig_forward(mod: nn.Module) -> tuple[Callable[..., Any], tuple[str, Any]]:
    """Capture the unwrapped stock ``forward`` and non-retaining restore token for *mod*.

    When ``mod.__dict__['forward']`` is absent or holds an ``auto_pth``
    :class:`_BoundInstancePatch`, unwraps any managed class patch via
    ``PATCH_MANAGER.get_original_attr`` so verification, FP32 oracle cloning,
    and fallback paths invoke the true stock implementation rather than a
    plugin wrapper such as ``_cls_forward``.
    """
    inst_dict = getattr(mod, "__dict__", None)
    has_inst = isinstance(inst_dict, dict) and "forward" in inst_dict
    raw_inst = inst_dict["forward"] if has_inst else None
    if has_inst and isinstance(raw_inst, _BoundInstancePatch):
        if raw_inst.patch_source != PATCH_SOURCE_AUTO_PTH:
            return mod.forward, _boltz2_plugin._capture_orig_forward(mod)
        if raw_inst._orig_kind == "bound_self_method":
            raw_fn = raw_inst._orig_attr
            return types.MethodType(raw_fn, mod), ("bound_method", raw_fn)
        if raw_inst._orig_kind == "instance_attr":
            raw_fn = raw_inst._orig_attr
            return raw_fn, ("attr", raw_fn)
        has_orig, orig_desc = PATCH_MANAGER.get_original_attr(type(mod), "forward")
        raw_desc = orig_desc if has_orig else raw_inst._orig_attr
        return _bind_raw_class_forward(mod, raw_desc)
    if has_inst:
        return mod.forward, _boltz2_plugin._capture_orig_forward(mod)
    has_orig, orig_desc = PATCH_MANAGER.get_original_attr(type(mod), "forward")
    if has_orig:
        return _bind_raw_class_forward(mod, orig_desc)
    return mod.forward, _boltz2_plugin._capture_orig_forward(mod)


def _capture_true_orig_kind(mod: nn.Module, attr: str = "forward") -> str:
    """Classify the unwrapped original ``mod.<attr>`` before takeover patching."""
    inst_dict = getattr(mod, "__dict__", None)
    if isinstance(inst_dict, dict) and attr in inst_dict:
        raw_inst = inst_dict[attr]
        if isinstance(raw_inst, _BoundInstancePatch):
            if raw_inst.patch_source != PATCH_SOURCE_AUTO_PTH:
                return _boltz2_plugin._capture_orig_kind(mod, attr)
            if raw_inst._orig_kind in ("class_function", "class_descriptor"):
                has_orig, true_orig = PATCH_MANAGER.get_original_attr(type(mod), attr)
                if has_orig:
                    return (
                        "class_descriptor"
                        if isinstance(true_orig, (classmethod, staticmethod))
                        else "class_function"
                    )
            return raw_inst._orig_kind
        return _boltz2_plugin._capture_orig_kind(mod, attr)
    has_orig, true_orig = PATCH_MANAGER.get_original_attr(type(mod), attr)
    if has_orig:
        return (
            "class_descriptor"
            if isinstance(true_orig, (classmethod, staticmethod))
            else "class_function"
        )
    return _boltz2_plugin._capture_orig_kind(mod, attr)


def _emit_autopth_takeover_notice(
    path: str,
    module_type: str,
    prev_owner: str | None,
    *,
    via: str,
    verbose: bool,
    seen: set[tuple[str, str]],
) -> None:
    """Emit a one-time stderr notice when ``convert()`` takes over an ``auto_pth`` patch."""
    if not (verbose or verbose_summary_enabled()):
        return
    key = (path, module_type)
    if key in seen:
        return
    seen.add(key)
    owner_desc = f" from {prev_owner!r}" if prev_owner else ""
    sys.stderr.write(
        f"[ariax-formers] torch.convert took over auto_pth module "
        f"{path or '<root>'} ({module_type}, {via}{owner_desc})\n"
    )


def _wraps_non_retaining(orig_forward: Any) -> Any:
    target = orig_forward.__func__ if isinstance(orig_forward, types.MethodType) else orig_forward
    return functools.wraps(target)


def _is_capturing_on_tensor(t: torch.Tensor) -> bool:
    if t.device.type == "cuda" and torch.cuda.is_available():
        cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        if callable(cap_fn):
            try:
                if bool(cap_fn()):
                    return True
            except RuntimeError:
                pass
    return bool(is_in_graph_capture())


def _get_non_inference_workspace(device: torch.device) -> torch.Tensor:
    return _boltzgen_plugin._get_non_inference_workspace(device)


@dataclass
class _ConvertedModuleState:
    path: str
    mod_ref: weakref.ReferenceType[nn.Module]
    saved_orig_forward: Any
    orig_forward_ref: Callable[[], Callable[..., Any] | None]
    desc: ConvertedModuleDescriptor
    extractor: Callable[[nn.Module], dict[str, torch.Tensor]]
    arg_style: str
    slab_op_flags: int
    cache: TorchWeightSlabCache
    report_ref: weakref.ReferenceType[ConvertReport] | None
    verify: bool
    enable_frozen_bwd: bool
    vram_tape_budget_gb: float | str
    compile_glue: bool
    verbose: bool
    orig_sig: inspect.Signature | None
    verified_keys: set[tuple[Any, ...]] = field(default_factory=set)
    active: bool = True
    native_hits: int = 0
    cuda_kernel_hits: int = 0
    mps_kernel_hits: int = 0
    cpu_kernel_hits: int = 0
    fallback_hits: int = 0
    last_fallback_reason: str = ""
    verify_status: str = "pending"
    verify_mode: str = "skipped"
    fp32_metrics: dict[str, Any] = field(default_factory=dict)
    direct_metrics: dict[str, Any] = field(default_factory=dict)
    cached_param_fp_ver: tuple[Any, ...] | None = None
    cached_param_fp: str | None = None
    expected_out_dtypes: tuple[torch.dtype, ...] | None = None
    expected_out_dtypes_by_key: dict[tuple[Any, ...], tuple[torch.dtype, ...]] = field(default_factory=dict)
    strict: bool = False
    frozen_plan_valid: bool = False
    frozen_plan_epoch: int = -1
    frozen_mod_id: int = 0
    frozen_has_versionless: bool = False
    frozen_ver_token: tuple[Any, ...] | None = None
    frozen_param_samples: tuple[tuple[weakref.ReferenceType[nn.Module], str, weakref.ReferenceType[nn.Parameter], int, int, bool, torch.device, torch.dtype], ...] = ()
    frozen_module_snapshots: tuple[tuple[weakref.ReferenceType[nn.Module], int, tuple[str, ...], tuple[str, ...]], ...] = ()
    frozen_child_bindings: tuple[tuple[weakref.ReferenceType[nn.Module], str, weakref.ReferenceType[nn.Module]], ...] = ()
    frozen_fail_reason: str = ""
    frozen_binding_gen: int = 0
    frozen_params_head: tuple[weakref.ReferenceType[nn.Parameter], ...] = ()
    frozen_slab_key: tuple[str, str, int, int] | None = None
    frozen_slab_entry: Any | None = None
    frozen_plan_fast_hits: int = 0
    frozen_plan_full_walks: int = 0
    lock: threading.RLock = field(default_factory=threading.RLock)

    def get_orig_forward(self) -> Callable[..., Any] | None:
        return self.orig_forward_ref()


# ---------------------------------------------------------------------------
# Internal helpers: inspection, norm/bias/hook/control-flow detection
# ---------------------------------------------------------------------------


def _get_candidate_layers(mod: nn.Module) -> nn.ModuleList | None:
    for attr in _CANDIDATE_LAYER_ATTRS:
        sub = getattr(mod, attr, None)
        if isinstance(sub, nn.ModuleList) and len(sub) > 0:
            return sub
    return None


def _unwrap_ckpt_block(blk: nn.Module) -> nn.Module:
    inner = getattr(blk, "_checkpoint_wrapped_module", None)
    if isinstance(inner, nn.Module):
        return inner
    return blk


def _is_rms_norm_module(norm: nn.Module) -> bool:
    cls_name = type(norm).__name__.lower()
    if "rms" in cls_name:
        return True
    if isinstance(norm, nn.LayerNorm) or "layernorm" in cls_name or "layer_norm" in cls_name:
        return False
    return hasattr(norm, "weight") and getattr(norm, "bias", None) is None


def _allow_auto_bwd_for_h_tri(
    c_z: int,
    h_tri: int,
    op_flags: int,
    d_tri: int = 32,
) -> bool:
    if int(op_flags) & int(OpFlag.SKIP_TRIATTN):
        return True
    if int(h_tri) < 10 or int(c_z) <= 128:
        return True
    from ariax_formers.core import env as _afm_env

    tc_mode = _afm_env.wide_bwd_tc_mode()
    if tc_mode == "off":
        return False
    # Unlocked aligned TC backward path: D_tri == 32, H_tri <= 16, certified C_z widths.
    if (
        tc_mode in ("auto", "on")
        and int(d_tri) == 32
        and int(h_tri) <= 16
        and int(c_z) in (128, 256, 320, 384, 448, 512)
    ):
        return True
    raw = os.environ.get("AFM_ALLOW_WIDE_H16_BWD", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _detect_norm_kind(mod: nn.Module) -> tuple[str, bool, float]:
    """Return ``(norm_kind, has_offset, eps)`` from first norm submodule found."""
    norm = _boltz2_plugin._get_norm(
        mod,
        (
            "norm_in",
            "layer_norm_in",
            "ln_in",
            "norm_start",
            "layer_norm",
            "norm",
            "ln",
            "norm_s",
            "layernorm_m",
            "input_layernorm",
            "attn_norm",
        ),
    )
    if norm is None:
        return "LN", True, 1e-5
    if isinstance(norm, nn.Identity):
        return "Identity", False, 1e-5
    is_rms = _is_rms_norm_module(norm)
    kind = "RMSNorm" if is_rms else "LN"
    has_offset = False if is_rms else (getattr(norm, "bias", None) is not None)
    eps = _boltz2_plugin._infer_norm_eps(norm, 1e-5)
    return kind, has_offset, eps


def _infer_requires_grad_mode(mod: nn.Module, *, enable_frozen_bwd: bool = True) -> str:
    if mod.training:
        return "trainable_fail_open"
    for p in mod.parameters():
        if p.requires_grad:
            return "eval_nograd_only"
    return "frozen_input_dgrad" if enable_frozen_bwd else "frozen"


_HOOK_DICT_ATTRS: tuple[str, ...] = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_full_backward_hooks",
    "_full_backward_pre_hooks",
)


def _module_has_any_hook(mod: nn.Module) -> bool:
    for attr in _HOOK_DICT_ATTRS:
        if getattr(mod, attr, None):
            return True
    return False


def _has_unrecognized_hooks(mod: nn.Module) -> bool:
    for sub in mod.modules():
        if _module_has_any_hook(sub):
            return True
    return False


def _has_double_gated_fx_or_struct(tr: nn.Module) -> tuple[bool, str]:
    """Detect BoltzGen double-gated ``ConditionedTransitionBlock`` via structure or FX."""
    if _boltzgen_plugin._is_double_gated_transition(tr):
        return True, "boltzgen_double_gated_transition_unsupported"

    # Generic structural check: a SwiGLU-like module plus an extra parallel linear gate.
    linears = [m for m in tr.modules() if isinstance(m, nn.Linear)]
    has_extra_gate_attr = any(
        hasattr(tr, name) for name in ("swish_gate", "a_to_b", "cond_gate", "extra_gate")
    )
    if has_extra_gate_attr and len(linears) >= 3:
        in_dims = [int(l.in_features) for l in linears]
        out_dims = [int(l.out_features) for l in linears]
        if any(o == 2 * i for i, o in zip(in_dims, out_dims)) and any(
            o == o2 // 2 for o in out_dims for o2 in out_dims if o2 == 2 * o
        ):
            return True, "boltzgen_double_gated_transition_unsupported"

    # Bounded FX symbolic trace check on pure transition submodule (catches renamed gates!).
    try:
        gm = fx.symbolic_trace(tr)
    except Exception:
        return False, ""

    linear_nodes = 0
    mul_nodes = 0
    has_silu = False
    has_relu = False
    for node in gm.graph.nodes:
        if node.op == "call_module":
            sub = gm.get_submodule(str(node.target))
            if isinstance(sub, nn.Linear):
                linear_nodes += 1
            elif isinstance(sub, nn.SiLU) or "swiglu" in type(sub).__name__.lower():
                has_silu = True
            elif isinstance(sub, nn.ReLU):
                has_relu = True
        elif node.op == "call_function":
            fn = node.target
            if fn in (F.linear,):
                linear_nodes += 1
            elif fn in (F.silu,):
                has_silu = True
            elif fn in (F.relu,):
                has_relu = True
            elif getattr(fn, "__name__", "") in ("mul", "multiply"):
                mul_nodes += 1
        elif node.op == "call_method" and node.target in ("mul", "mul_"):
            mul_nodes += 1

    # Standard SwiGLU has 1 activation mul (silu(a)*b) and <=3 linears (or 2 fused).
    # Double-gated SwiGLU has >=2 mul ops combined with silu + >=3 linears (e.g., (silu(a)*b)*c).
    if has_silu and mul_nodes >= 2 and linear_nodes >= 3:
        # Exclude simple AdaLN-Zero output-gate `sigmoid(s_cond) * swiglu(x)` if present,
        # WITHOUT letting AdaLN's own `sigmoid` mask a true chained `(silu(a)*b)*c` double gate!
        def _is_mul_node(n: fx.Node) -> bool:
            return (
                (n.op == "call_function" and getattr(n.target, "__name__", "") in ("mul", "multiply"))
                or (n.op == "call_method" and n.target in ("mul", "mul_"))
            )

        def _is_silu_node(n: fx.Node) -> bool:
            if n.op == "call_function" and n.target in (F.silu,):
                return True
            if n.op == "call_module":
                sub = gm.get_submodule(str(n.target))
                return isinstance(sub, nn.SiLU) or "swiglu" in type(sub).__name__.lower()
            return False

        def _is_sigmoid_node(n: fx.Node) -> bool:
            if n.op == "call_function" and n.target in (torch.sigmoid, F.sigmoid):
                return True
            if n.op == "call_method" and n.target == "sigmoid":
                return True
            if n.op == "call_module":
                return isinstance(gm.get_submodule(str(n.target)), nn.Sigmoid)
            return False

        def _feeds_mul_without_sigmoid(src: fx.Node) -> bool:
            for user in src.users:
                if _is_mul_node(user):
                    # True double-gate multiplies silu(a)*b directly with another non-sigmoid branch.
                    if not any(_is_sigmoid_node(arg) for arg in user.args if isinstance(arg, fx.Node)):
                        return True
            return False

        silu_chained_double_gate = False
        for n in gm.graph.nodes:
            if _is_silu_node(n):
                for u1 in n.users:
                    if _is_mul_node(u1) and _feeds_mul_without_sigmoid(u1):
                        silu_chained_double_gate = True
                        break
            if silu_chained_double_gate:
                break
        has_sigmoid = any(_is_sigmoid_node(n) for n in gm.graph.nodes)
        if silu_chained_double_gate or not has_sigmoid:
            return True, "boltzgen_double_gated_transition_unsupported"
    if has_relu and not has_silu and linear_nodes >= 3:
        return True, "unsupported_relu_3_linear_transition"
    return False, ""


def _transition_kind(tr: nn.Module | None) -> str:
    if tr is None:
        return "unknown"
    is_dg, reason = _has_double_gated_fx_or_struct(tr)
    if is_dg and "double_gated" in reason:
        return "double_gated"
    resolved = _boltz2_plugin._resolve_transition_linears(tr)
    if resolved is None:
        return "unknown"
    kind, _ = resolved
    if kind in ("swiglu_3", "swiglu_fused"):
        return "swiglu"
    if kind == "relu_2":
        return "relu"
    return "unknown"


def _has_dynamic_control_flow(mod: nn.Module) -> str:
    """Bounded AST scan for data-dependent Python control flow in forward()."""
    targets: list[Any] = [mod]
    layers = _get_candidate_layers(mod)
    if layers is not None and len(layers) > 0:
        targets.append(_unwrap_ckpt_block(layers[0]))
    for tgt in targets:
        fwd = getattr(type(tgt), "forward", None)
        if fwd is None:
            continue
        try:
            src = textwrap.dedent(inspect.getsource(fwd))
            tree = ast.parse(src)
        except (OSError, TypeError, SyntaxError, IndentationError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in _DYNAMIC_CTRL_CALLS:
                    return f"dynamic_control_flow_{node.func.attr}"
            if isinstance(node, ast.If):
                # Reject explicit bool(tensor_expr) or tensor.any()/all() branching.
                test = node.test
                if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute):
                    if test.func.attr in ("any", "all", "item"):
                        return f"dynamic_control_flow_branch_{test.func.attr}"
                if isinstance(test, ast.Call) and isinstance(test.func, ast.Name):
                    if test.func.id == "bool":
                        return "dynamic_control_flow_bool_cast"
    return ""


def _infer_mask_convention(mod: nn.Module, family: str) -> str:
    if family == "esmfold2":
        return "pair_only"
    if family == "pairformer_noseq":
        return "pair_only"
    if family == "msa_module":
        return "msa_and_pair"
    if family in ("esmc", "esm2"):
        return "seq_only"
    try:
        params = list(inspect.signature(mod.forward).parameters.keys())
    except (TypeError, ValueError):
        return "unknown"
    has_sm = any(n in params for n in ("seq_mask", "mask", "si_mask"))
    has_pm = any(n in params for n in ("pair_mask", "zij_mask"))
    if has_sm and has_pm:
        sm_name = next(n for n in ("seq_mask", "mask", "si_mask") if n in params)
        pm_name = next(n for n in ("pair_mask", "zij_mask") if n in params)
        return "seq_then_pair" if params.index(sm_name) < params.index(pm_name) else "pair_then_seq"
    if has_pm:
        return "pair_only"
    if has_sm:
        return "seq_only"
    return "unknown"


def _infer_arg_style(mod: nn.Module, family: str, dialect: str) -> str:
    if dialect == "openfold3" or dialect.startswith("openfold3_"):
        return "openfold3"
    if dialect == "boltz2":
        if family == "msa_module":
            return "boltz2_msa"
        if family == "pairformer_noseq":
            return "pair_only"
        return "boltz2_pf"
    if dialect == "boltzgen":
        return "pair_only" if family == "pairformer_noseq" else "boltz2_pf"
    if dialect == "esmfold2" or family == "esmfold2":
        return "esmfold2"
    if family == "msa_module":
        if dialect == "opendde":
            try:
                msa_params = inspect.signature(mod.forward).parameters
                if "input_feature_dict" in msa_params and "s_inputs" in msa_params:
                    return "opendde_msa"
            except (TypeError, ValueError):
                pass
        return "protenix_msa"
    if family == "pairformer_noseq":
        return "pair_only"
    try:
        params = list(inspect.signature(mod.forward).parameters.keys())
    except (TypeError, ValueError):
        return "protenix_pf"
    if "si" in params or "zij" in params:
        return "openfold3"
    if "mask" in params and "pair_mask" in params and params.index("mask") < params.index("pair_mask"):
        return "boltz2_pf"
    if "seq_mask" in params and "pair_mask" in params and params.index("seq_mask") < params.index("pair_mask"):
        return "boltz2_pf"
    return "protenix_pf"


def _check_uniform_blocks(layers: nn.ModuleList, family: str) -> str:
    """Verify all blocks in *layers* share required submodules & safe post-norms."""
    if len(layers) == 0:
        return "empty_layers"
    blk0 = _unwrap_ckpt_block(layers[0])
    required_groups: list[tuple[str, ...]] = []
    if family in ("pairformer", "pairformer_noseq", "msa_module"):
        required_groups.extend(
            [
                _boltz2_plugin._TM_OUT_ATTRS,
                _boltz2_plugin._TM_IN_ATTRS,
                _boltz2_plugin._TZ_ATTRS,
            ]
        )
        if family in ("pairformer", "pairformer_noseq"):
            required_groups.extend([_boltz2_plugin._TA_START_ATTRS, _boltz2_plugin._TA_END_ATTRS])
        if family == "pairformer":
            required_groups.extend([_boltz2_plugin._APB_ATTRS, _boltz2_plugin._TS_ATTRS])
    elif family == "esmfold2":
        required_groups.extend(
            [
                _boltz2_plugin._TM_OUT_ATTRS,
                _boltz2_plugin._TM_IN_ATTRS,
                _boltz2_plugin._TZ_ATTRS,
            ]
        )
    elif family == "diffusion_transformer":
        required_groups.extend([_DIFF_APB_ATTRS, _DIFF_TRANS_ATTRS])

    for idx, raw_blk in enumerate(layers):
        blk = _unwrap_ckpt_block(raw_blk)
        if _boltzgen_plugin._is_miniformer_or_mini_trimul(blk):
            return "miniformer_or_mini_trimul_unsupported"
        if getattr(blk, "post_layer_norm", False):
            return "s_post_norm_not_identity"
        s_post = getattr(blk, "s_post_norm", None)
        if s_post is not None and not isinstance(s_post, nn.Identity):
            return "s_post_norm_not_identity"
        z_post = getattr(blk, "z_post_norm", None)
        if z_post is not None and not isinstance(z_post, nn.Identity):
            return "z_post_norm_not_identity"
        apb_search = _DIFF_APB_ATTRS if family == "diffusion_transformer" else _boltz2_plugin._APB_ATTRS
        apb = _boltz2_plugin._get_blk_sub(blk, apb_search)
        if family != "diffusion_transformer" and apb is not None and (
            getattr(apb, "use_qk_norm", False)
            or getattr(apb, "q_norm", None) is not None
            or getattr(apb, "k_norm", None) is not None
        ):
            return "apb_qk_norm_unsupported"
        tr_search = _DIFF_TRANS_ATTRS if family == "diffusion_transformer" else _TRANSITION_ATTRS
        for attr in tr_search:
            tr = getattr(blk, attr, None)
            if isinstance(tr, nn.Module):
                is_dg, dg_reason = _has_double_gated_fx_or_struct(tr)
                if is_dg:
                    # Wave 11: double-gated transitions are supported uniformly inside DiffusionTransformer.
                    if family == "diffusion_transformer" and "double_gated" in dg_reason:
                        continue
                    return dg_reason
        if idx > 0 and family != "msa_module":
            for grp in required_groups:
                if _boltz2_plugin._get_blk_sub(blk, grp) is None:
                    return f"non_uniform_block_{idx}_missing_{grp[0]}"
        if family in ("pairformer", "pairformer_noseq", "msa_module", "esmfold2"):
            tm_out = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TM_OUT_ATTRS)
            tm_in = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TM_IN_ATTRS)
            if tm_out is not None and _boltzgen_plugin._is_miniformer_or_mini_trimul(tm_out):
                return "miniformer_or_mini_trimul_unsupported"
            if tm_in is not None and _boltzgen_plugin._is_miniformer_or_mini_trimul(tm_in):
                return "miniformer_or_mini_trimul_unsupported"
        # Reject blocks whose transition submodules have different shapes from block 0.
        if idx > 0 and family == "pairformer":
            tz0 = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TZ_ATTRS)
            tzi = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TZ_ATTRS)
            if tz0 is not None and tzi is not None:
                if _boltz2_plugin._transition_hidden_dim(tz0) != _boltz2_plugin._transition_hidden_dim(tzi):
                    return f"non_uniform_block_{idx}_tz_hidden"
        if idx > 0 and family == "diffusion_transformer":
            tr0 = _boltz2_plugin._get_blk_sub(blk0, _DIFF_TRANS_ATTRS)
            tri = _boltz2_plugin._get_blk_sub(blk, _DIFF_TRANS_ATTRS)
            dg0, dg0_r = _has_double_gated_fx_or_struct(tr0) if tr0 is not None else (False, "")
            dgi, dgi_r = _has_double_gated_fx_or_struct(tri) if tri is not None else (False, "")
            if (dg0 and "double_gated" in dg0_r) != (dgi and "double_gated" in dgi_r):
                return f"non_uniform_block_{idx}_diff_transition_kind"
            if dg0 and "double_gated" in dg0_r:
                continue
            p0 = _resolve_diff_transition_linears(tr0) if tr0 is not None else None
            pi = _resolve_diff_transition_linears(tri) if tri is not None else None
            if p0 is None or pi is None:
                return f"non_uniform_block_{idx}_diff_transition"
            h0 = int(p0[1]["fused"].out_features) // 2 if p0[0] == "swiglu_fused" else int(p0[1]["a"].out_features)
            hi = int(pi[1]["fused"].out_features) // 2 if pi[0] == "swiglu_fused" else int(pi[1]["a"].out_features)
            if h0 != hi:
                return f"non_uniform_block_{idx}_diff_trans_hidden"
        if idx == len(layers) - 1 and family == "pairformer":
            if getattr(blk, "no_update_s", False) or getattr(blk, "no_update_z", False):
                return "last_block_no_update_unsupported"
    return ""


def _check_double_gated_in_module(mod: nn.Module) -> str:
    if _boltzgen_plugin._is_double_gated_transition(mod):
        return "boltzgen_double_gated_transition_unsupported"
    layers = _get_candidate_layers(mod)
    if layers is None:
        return ""
    for raw_blk in layers:
        blk = _unwrap_ckpt_block(raw_blk)
        if _boltzgen_plugin._is_double_gated_transition(blk):
            return "boltzgen_double_gated_transition_unsupported"
        for attr in _DIFF_TRANS_ATTRS:
            sub = getattr(blk, attr, None)
            if isinstance(sub, nn.Module):
                is_dg, reason = _has_double_gated_fx_or_struct(sub)
                if is_dg and "double_gated" in reason:
                    return reason
    return ""


def _unwrap_linear_maybe_sigmoid(obj: Any) -> nn.Linear | None:
    if isinstance(obj, nn.Linear):
        return obj
    if isinstance(obj, nn.Sequential) and len(obj) == 2:
        if isinstance(obj[0], nn.Linear) and isinstance(obj[1], nn.Sigmoid):
            return obj[0]
    return None


def _get_diff_apb_z_norm_and_linear(apb: nn.Module) -> tuple[Any | None, Any | None]:
    """Resolve ``(ln_z, lin_z)`` on a diffusion APB module or nested ``attention``/``mha``."""
    ln_z, z_lin = _boltz2_plugin._get_apb_z_norm_and_linear(apb, _DIFF_BIAS_PROJ_NAMES)
    if z_lin is not None:
        return ln_z, z_lin
    for sub_attr in ("attention", "mha"):
        sub = getattr(apb, sub_attr, None)
        if isinstance(sub, nn.Module):
            sub_ln_z, sub_z_lin = _boltz2_plugin._get_apb_z_norm_and_linear(sub, _DIFF_BIAS_PROJ_NAMES)
            if sub_z_lin is not None:
                return (ln_z if ln_z is not None else sub_ln_z), sub_z_lin
    return ln_z, None


def _get_diff_stack_ln_z(mod: nn.Module) -> nn.Module | None:
    return _boltz2_plugin._get_norm(mod, _DIFF_STACK_LN_Z_ATTRS)


def _get_diff_declared_heads(apb: nn.Module) -> int:
    for obj in (apb, getattr(apb, "attention", None), getattr(apb, "mha", None)):
        if obj is None:
            continue
        h = int(getattr(obj, "num_heads", getattr(obj, "n_heads", getattr(obj, "no_heads", 0))) or 0)
        if h > 0:
            return h
    return 0


def _get_diff_stack_bias_linear(mod: nn.Module) -> nn.Linear | None:
    for name in _DIFF_STACK_BIAS_PROJ_NAMES:
        cand = getattr(mod, name, None)
        if isinstance(cand, nn.Linear):
            return cand
        if isinstance(cand, nn.Sequential):
            seq_lin = None
            for child in cand:
                if isinstance(child, nn.Linear):
                    seq_lin = child
            if seq_lin is not None:
                return seq_lin
    return None


def _has_tuple_return_annotation(mod: nn.Module) -> bool:
    try:
        ann = inspect.signature(mod.forward).return_annotation
    except (TypeError, ValueError):
        return False
    if ann is inspect.Signature.empty or ann is None:
        return False
    if isinstance(ann, str):
        s = ann.strip()
        return s in ("tuple", "Tuple", "typing.Tuple") or s.startswith(("tuple[", "Tuple[", "typing.Tuple["))
    origin = typing.get_origin(ann) if "typing" in globals() else getattr(ann, "__origin__", None)
    if origin is tuple:
        return True
    return isinstance(ann, type) and issubclass(ann, tuple)


def _diff_adaln_sub_attrs(slot: str) -> tuple[str, ...]:
    if slot == "attn":
        return ("adaln", "ada_ln", "a_ada_ln", "adaptive_layernorm", "condition_norm", "norm_a", "layernorm_a")
    return ("adaln", "ada_ln", "c_ada_ln", "a_ada_ln", "adaptive_layernorm", "condition_norm", "norm_a", "layernorm_a")


def _get_diff_adaln_parts(
    sub: nn.Module,
    blk: nn.Module | None,
    slot: str,
) -> tuple[dict[str, Any] | None, str]:
    """Resolve AF3 Alg. 26 AdaLN + adaLN-Zero output gate for a diffusion sublayer."""
    blk_adaln_names = (
        ("adaln_1", "adaln_attn", "a_ada_ln", "adaln", "ada_ln")
        if slot == "attn"
        else ("adaln_2", "adaln_trans", "adaln_ff", "c_ada_ln", "adaln", "ada_ln")
    )
    blk_og_names = (
        ("og_attn", "attn_og", "attn_out_gate", "output_proj_1", "proj_og_attn", "gate_attn")
        if slot == "attn"
        else ("og_trans", "trans_og", "trans_out_gate", "output_proj_2", "proj_og_trans", "gate_trans")
    )
    adaln = _boltz2_plugin._get_blk_sub(sub, _diff_adaln_sub_attrs(slot))
    if adaln is None and blk is not None:
        adaln = _boltz2_plugin._get_blk_sub(blk, blk_adaln_names)
    if adaln is None:
        return None, "diffusion_signature_unsupported"

    norm_a = _boltz2_plugin._get_norm(adaln, ("layernorm_a", "norm_a", "ln_a", "layer_norm_a"))
    if norm_a is not None and (
        getattr(norm_a, "weight", None) is not None or getattr(norm_a, "bias", None) is not None
    ):
        return None, "diffusion_adaln_affine_norm_a_unsupported"
    ln_s = _boltz2_plugin._get_norm(
        adaln, ("ln_s", "norm_s", "layer_norm_s", "layernorm_s", "norm")
    )
    if ln_s is None or getattr(ln_s, "weight", None) is None:
        return None, "diffusion_signature_unsupported"
    if getattr(ln_s, "bias", None) is not None:
        return None, "diffusion_adaln_ln_s_bias_unsupported"
    gamma = _boltz2_plugin._get_linear(adaln, ("gamma", "proj_gamma", "linear_gamma", "linear_s"))
    beta = _boltz2_plugin._get_linear(
        adaln, ("beta", "proj_beta", "linear_beta", "linear_s_nobias", "linear_nobias_s")
    )
    if gamma is None or beta is None:
        return None, "diffusion_signature_unsupported"
    if beta.bias is not None:
        return None, "diffusion_adaln_beta_bias_unsupported"

    og: nn.Linear | None = None
    for name in _DIFF_OG_ATTRS:
        cand_og = _unwrap_linear_maybe_sigmoid(getattr(sub, name, None))
        if cand_og is not None:
            og = cand_og
            break
    if og is None and blk is not None:
        for name in blk_og_names:
            cand_og = _unwrap_linear_maybe_sigmoid(getattr(blk, name, None))
            if cand_og is not None:
                og = cand_og
                break
    if og is None:
        return None, "diffusion_signature_unsupported"
    return {"ln_s": ln_s, "gamma": gamma, "beta": beta, "og": og}, ""


def _infer_single_trans_factor(arch: ArchitectureDescriptor) -> int:
    """Return ``single_trans_hidden // C_s`` when divisible (e.g. OpenDDE-v2 ``4`` vs pair ``2``)."""
    c_s = int(arch.C_s)
    st_h = int(arch.single_trans_hidden)
    if c_s > 0 and st_h > 0 and (st_h % c_s) == 0:
        return st_h // c_s
    return int(arch.trans_factor)


def _pack_accepts_asymmetric_single_tf() -> tuple[bool, str]:
    if _boltz2_plugin._ops_accepts_kwarg(pack_pairformer_slab, "single_trans_factor"):
        return True, "single_trans_factor"
    if _boltz2_plugin._ops_accepts_kwarg(pack_pairformer_slab, "single_trans_hidden"):
        return True, "single_trans_hidden"
    return False, ""


def _resolve_diff_transition_linears(tr: nn.Module) -> tuple[str, dict[str, nn.Linear]] | None:
    """Resolve single-gated SwiGLU linears for AF3/Boltz-2/Protenix/ESMFold2/ProMera-2 diffusion transitions."""
    is_dg, reason = _has_double_gated_fx_or_struct(tr)
    if is_dg and "double_gated" in reason:
        return None
    w_a = _boltz2_plugin._get_linear(tr, ("fc1", "w_a", "linear_a", "proj_a", "linear_nobias_a1", "a1", "a"))
    w_b = _boltz2_plugin._get_linear(tr, ("fc2", "w_b", "linear_b", "proj_b", "linear_nobias_a2", "a2", "b"))
    w_o = _boltz2_plugin._get_linear(tr, ("fc3", "w_out", "linear_o", "proj_out", "linear_nobias_b", "o", "out"))
    if w_a is not None and w_b is not None and w_o is not None:
        return "swiglu_3", {"a": w_a, "b": w_b, "o": w_o}
    fc12 = _boltz2_plugin._get_linear(tr, ("fc12", "w12", "gate_up_proj", "lin_swish"))
    fc_o = _boltz2_plugin._get_linear(tr, ("fc3", "fc2", "w_out", "linear_o", "proj_out", "o", "out", "down_proj", "w3"))
    if (
        fc12 is not None
        and fc_o is not None
        and fc12 is not fc_o
        and int(fc12.out_features) == 2 * int(fc_o.in_features)
        and int(fc12.in_features) == int(fc_o.out_features)
    ):
        return "swiglu_fused", {"fused": fc12, "o": fc_o}
    resolved = _boltz2_plugin._resolve_transition_linears(tr)
    if resolved is not None and resolved[0] in ("swiglu_3", "swiglu_fused"):
        kind, parts = resolved
        if kind == "swiglu_3":
            return kind, parts
        fused = parts["fused"]
        return kind, {"fused": fused, "a": fused, "b": fused, "o": parts["o"]}
    return None


def _extract_diffusion_tensors(mod: nn.Module, *, precomputed_bias: bool) -> dict[str, torch.Tensor]:
    layers = _get_candidate_layers(mod)
    assert layers is not None
    stack_ln_z = None if precomputed_bias else _get_diff_stack_ln_z(mod)
    out: dict[str, torch.Tensor] = {}
    for i, raw_blk in enumerate(layers):
        blk = _unwrap_ckpt_block(raw_blk)
        p = f"b{i}"
        apb = _boltz2_plugin._get_blk_sub(blk, _DIFF_APB_ATTRS)
        tr = _boltz2_plugin._get_blk_sub(blk, _DIFF_TRANS_ATTRS)
        assert apb is not None and tr is not None

        if not precomputed_bias:
            ln_z, z_lin = _get_diff_apb_z_norm_and_linear(apb)
            eff_ln_z = ln_z if ln_z is not None else stack_ln_z
            _boltz2_plugin._put_norm(out, f"{p}.apb.ln_z", eff_ln_z)
            _boltz2_plugin._put_linear(out, f"{p}.apb.z", z_lin)
        _boltz2_plugin._put_linear(
            out, f"{p}.apb.q",
            _boltz2_plugin._get_linear_with_sub(apb, ("proj_q", "linear_q", "q", "q_proj"), ("attention", "mha")),
        )
        _boltz2_plugin._put_linear(
            out, f"{p}.apb.k",
            _boltz2_plugin._get_linear_with_sub(apb, ("proj_k", "linear_k", "k", "k_proj"), ("attention", "mha")),
        )
        _boltz2_plugin._put_linear(
            out, f"{p}.apb.v",
            _boltz2_plugin._get_linear_with_sub(apb, ("proj_v", "linear_v", "v", "v_proj"), ("attention", "mha")),
        )
        _boltz2_plugin._put_linear(
            out, f"{p}.apb.g",
            _boltz2_plugin._get_linear_with_sub(apb, ("proj_g", "linear_g", "g", "g_proj"), ("attention", "mha")),
        )
        _boltz2_plugin._put_linear(
            out, f"{p}.apb.o",
            _boltz2_plugin._get_linear_with_sub(apb, ("proj_o", "linear_o", "o", "o_proj"), ("attention", "mha")),
        )
        a_parts, a_err = _get_diff_adaln_parts(apb, blk, "attn")
        assert a_parts is not None, a_err
        _boltz2_plugin._put_norm(out, f"{p}.apb.adaln.ln_s", a_parts["ln_s"])
        _boltz2_plugin._put_linear(out, f"{p}.apb.adaln.gamma", a_parts["gamma"])
        _boltz2_plugin._put_linear(out, f"{p}.apb.adaln.beta", a_parts["beta"])
        _boltz2_plugin._put_linear(out, f"{p}.apb.og", a_parts["og"])

        t_res = _resolve_diff_transition_linears(tr)
        assert t_res is not None
        t_kind, t_parts = t_res
        if t_kind == "swiglu_fused":
            fused = t_parts["fused"]
            wa, wb = fused.weight.chunk(2, dim=0)
            out[f"{p}.ct.a.w"] = wa
            out[f"{p}.ct.b.w"] = wb
            if fused.bias is not None:
                ba, bb = fused.bias.chunk(2, dim=0)
                out[f"{p}.ct.a.b"] = ba
                out[f"{p}.ct.b.b"] = bb
        else:
            _boltz2_plugin._put_linear(out, f"{p}.ct.a", t_parts["a"])
            _boltz2_plugin._put_linear(out, f"{p}.ct.b", t_parts["b"])
        _boltz2_plugin._put_linear(out, f"{p}.ct.o", t_parts["o"])

        t_parts_ad, t_err = _get_diff_adaln_parts(tr, blk, "trans")
        assert t_parts_ad is not None, t_err
        _boltz2_plugin._put_norm(out, f"{p}.ct.adaln.ln_s", t_parts_ad["ln_s"])
        _boltz2_plugin._put_linear(out, f"{p}.ct.adaln.gamma", t_parts_ad["gamma"])
        _boltz2_plugin._put_linear(out, f"{p}.ct.adaln.beta", t_parts_ad["beta"])
        _boltz2_plugin._put_linear(out, f"{p}.ct.og", t_parts_ad["og"])
    return {k: v.detach() for k, v in out.items()}


def _build_atom_candidate_from_spec(mod: nn.Module, atom_spec: Any) -> _CandidateSpec:
    """Build a verified ``atom_transformer`` or ``atom_swa_transformer`` candidate."""
    if atom_spec.layout == "esmfold2_swa":
        arch = ArchitectureDescriptor(
            family="atom_swa_transformer",
            dialect=atom_spec.dialect,
            model_kind=int(ModelKind.DIFFUSION),
            n_blocks=int(atom_spec.n_blocks),
            C_z=0,
            C_s=int(atom_spec.c_atom),
            C_s_cond=int(atom_spec.c_atom_cond),
            H_s=int(atom_spec.h_s),
            D_s=int(atom_spec.d_s),
            kv_mode=str(atom_spec.kv_mode),
            trans_factor=max(1, int(atom_spec.single_trans_hidden) // max(1, int(atom_spec.c_atom))),
            single_trans_hidden=int(atom_spec.single_trans_hidden),
            norm_kind="RMSNorm",
            norm_has_offset=False,
            eps=float(atom_spec.eps_norm),
            trans_kind=str(atom_spec.trans_kind),
            has_q_bias=bool(atom_spec.has_q_bias),
            mask_convention="seq_only",
            attn_mask_bias=float(atom_spec.attn_mask_bias),
            requires_grad_mode=_infer_requires_grad_mode(mod, enable_frozen_bwd=False),
            op_flags=int(atom_spec.op_flags),
        ).with_fingerprint()
        return _CandidateSpec(
            path="",
            mod=mod,
            arch=arch,
            detector="unified_atom_adapter",
            extractor=lambda m, sp=atom_spec: extract_unified_atom_weights(m, sp),
            arg_style="atom_swa_transformer",
        )
    arch = ArchitectureDescriptor(
        family="atom_transformer",
        dialect=atom_spec.dialect,
        model_kind=int(ModelKind.DIFFUSION),
        n_blocks=int(atom_spec.n_blocks),
        C_z=int(atom_spec.c_atompair),
        C_s=int(atom_spec.c_atom),
        C_s_cond=int(atom_spec.c_atom_cond),
        H_s=int(atom_spec.h_s),
        D_s=int(atom_spec.d_s),
        w_q=int(atom_spec.w_q),
        w_k=int(atom_spec.w_k),
        kv_mode=str(atom_spec.kv_mode),
        trans_factor=max(1, int(atom_spec.single_trans_hidden) // max(1, int(atom_spec.c_atom))),
        single_trans_hidden=int(atom_spec.single_trans_hidden),
        norm_kind="RMSNorm" if int(atom_spec.norm_kind) == int(_torch_ops.NormKind.RMS) else "AdaLN",
        norm_has_offset=False,
        eps=float(atom_spec.eps_norm),
        use_bias=bool(atom_spec.has_go_bias),
        trans_kind=str(atom_spec.trans_kind),
        has_q_bias=bool(atom_spec.has_q_bias),
        mask_convention="seq_only",
        attn_mask_bias=float(atom_spec.attn_mask_bias),
        requires_grad_mode=_infer_requires_grad_mode(mod, enable_frozen_bwd=False),
        op_flags=int(atom_spec.op_flags),
    ).with_fingerprint()
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="unified_atom_adapter",
        extractor=lambda m, sp=atom_spec: extract_unified_atom_weights(m, sp),
        arg_style="atom_transformer",
    )


def _build_diffusion_candidate_from_spec(mod: nn.Module, diff_spec: Any) -> _CandidateSpec:
    """Build a verified ``diffusion_transformer`` candidate from ``UnifiedDiffusionSpec``."""
    arch = ArchitectureDescriptor(
        family="diffusion_transformer",
        dialect=str(diff_spec.layout),
        model_kind=int(diff_spec.model_kind),
        n_blocks=int(diff_spec.n_blocks),
        C_z=int(diff_spec.c_z),
        C_s=int(diff_spec.c_s),
        C_s_cond=int(diff_spec.c_s_cond),
        H_s=int(diff_spec.h_s),
        D_s=int(diff_spec.d_s),
        trans_factor=int(diff_spec.trans_factor),
        single_trans_hidden=int(diff_spec.single_trans_hidden),
        norm_kind="RMSNorm" if int(diff_spec.norm_kind) == int(_torch_ops.NormKind.RMS) else "AdaLN",
        norm_has_offset=False,
        eps=float(diff_spec.eps_norm),
        use_bias=bool(diff_spec.has_go_bias),
        trans_kind=str(diff_spec.trans_kind),
        has_q_bias=bool(diff_spec.has_q_bias),
        mask_convention="seq_only",
        attn_mask_bias=float(diff_spec.attn_mask_bias),
        requires_grad_mode=_infer_requires_grad_mode(mod, enable_frozen_bwd=False),
        op_flags=int(diff_spec.op_flags),
        returns_tuple=bool(diff_spec.returns_tuple),
        has_pair_norm_bias=bool(getattr(diff_spec, "has_pair_norm_bias", False)),
    ).with_fingerprint()
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="unified_diffusion_adapter",
        extractor=lambda m, sp=diff_spec: extract_unified_diffusion_weights(m, sp),
        arg_style="diffusion",
    )


def _build_diffusion_candidate(
    mod: nn.Module,
    layers: nn.ModuleList,
    *,
    dialect_hint: str = "",
) -> _CandidateSpec:
    blk0 = _unwrap_ckpt_block(layers[0])
    mod_module = str(getattr(type(mod), "__module__", "") or "")
    apb = _boltz2_plugin._get_blk_sub(blk0, _DIFF_APB_ATTRS)
    tr = _boltz2_plugin._get_blk_sub(blk0, _DIFF_TRANS_ATTRS)
    c_s, c_z, h_s, d_s, st_h, tf = 0, 0, 0, 0, 0, 0
    if apb is not None:
        q0 = _boltz2_plugin._get_linear_with_sub(apb, ("proj_q", "linear_q", "q", "q_proj"), ("attention", "mha"))
        if q0 is not None:
            c_s = int(q0.in_features)
            h_s, d_s = _boltz2_plugin._infer_heads(apb, int(q0.out_features), 16)
    _, has_off, eps = _detect_norm_kind(blk0)
    tk = _transition_kind(tr)
    if mod_module.startswith("boltz."):
        dialect = "boltz2"
    elif mod_module.startswith("protenix."):
        dialect = "protenix"
    elif mod_module.startswith("openfold3."):
        dialect = "openfold3"
    elif "esmfold2" in mod_module:
        dialect = "esmfold2"
    else:
        dialect = dialect_hint or "generic_diffusion"

    def _reject(reason: str, *, trans_kind: str = tk, precomp: bool = False, op_flags: int = 0) -> _CandidateSpec:
        arch = ArchitectureDescriptor(
            family="diffusion_transformer",
            dialect="boltzgen" if trans_kind == "double_gated" else dialect,
            model_kind=int(ModelKind.DIFFUSION),
            n_blocks=len(layers),
            C_z=0 if precomp else c_z,
            C_s=c_s,
            H_s=h_s,
            D_s=d_s,
            trans_factor=tf,
            single_trans_hidden=st_h,
            norm_kind="AdaLN",
            norm_has_offset=has_off,
            eps=eps,
            trans_kind=trans_kind,
            mask_convention="seq_only",
            attn_mask_bias=-1e6 if dialect == "boltz2" else -1e9,
            requires_grad_mode=_infer_requires_grad_mode(mod, enable_frozen_bwd=False),
            op_flags=op_flags,
        ).with_fingerprint()
        return _CandidateSpec(path="", mod=mod, arch=arch, detector="generic_structural", pre_reject_reason=reason)

    # Wave 11: accept verified local 32x128 AtomTransformer (incl. cross_attention_mode=True!).
    atom_spec = detect_unified_atom_transformer(mod)
    if atom_spec is not None:
        return _build_atom_candidate_from_spec(mod, atom_spec)

    # Wave 11: accept Boltz-2 / BoltzGen double-gated DiffusionTransformer via unified adapter.
    if tk == "double_gated":
        diff_spec = detect_unified_diffusion_transformer(mod)
        if diff_spec is not None:
            return _build_diffusion_candidate_from_spec(mod, diff_spec)
        return _reject("boltzgen_double_gated_transition_unsupported", trans_kind="double_gated")
    if _has_tuple_return_annotation(mod):
        return _reject("diffusion_tuple_return_unsupported")
    try:
        diff_params = inspect.signature(mod.forward).parameters
        if "rope" in diff_params:
            diff_spec_r = detect_unified_diffusion_transformer(mod)
            if diff_spec_r is not None and not diff_spec_r.has_rope_3d:
                return _build_diffusion_candidate_from_spec(mod, diff_spec_r)
            return _reject("diffusion_rope_unsupported")
    except (TypeError, ValueError):
        pass
    if (
        bool(getattr(mod, "cross_attention_mode", False))
        or bool(getattr(blk0, "cross_attention_mode", False))
        or (apb is not None and bool(getattr(apb, "cross_attention_mode", False)))
    ):
        return _reject("diffusion_cross_attention_unsupported")
    if apb is None or tr is None:
        diff_spec = detect_unified_diffusion_transformer(mod)
        if diff_spec is not None:
            return _build_diffusion_candidate_from_spec(mod, diff_spec)
        return _reject("diffusion_signature_unsupported")
    if (
        getattr(apb, "use_qk_norm", False)
        or getattr(apb, "q_norm", None) is not None
        or getattr(apb, "k_norm", None) is not None
    ):
        diff_spec = detect_unified_diffusion_transformer(mod)
        if diff_spec is not None:
            return _build_diffusion_candidate_from_spec(mod, diff_spec)
        return _reject("apb_qk_norm_unsupported")

    q_lin = _boltz2_plugin._get_linear_with_sub(apb, ("proj_q", "linear_q", "q", "q_proj"), ("attention", "mha"))
    k_lin = _boltz2_plugin._get_linear_with_sub(apb, ("proj_k", "linear_k", "k", "k_proj"), ("attention", "mha"))
    v_lin = _boltz2_plugin._get_linear_with_sub(apb, ("proj_v", "linear_v", "v", "v_proj"), ("attention", "mha"))
    g_lin = _boltz2_plugin._get_linear_with_sub(apb, ("proj_g", "linear_g", "g", "g_proj"), ("attention", "mha"))
    o_lin = _boltz2_plugin._get_linear_with_sub(apb, ("proj_o", "linear_o", "o", "o_proj"), ("attention", "mha"))
    if None in (q_lin, k_lin, v_lin, g_lin, o_lin):
        diff_spec = detect_unified_diffusion_transformer(mod)
        if diff_spec is not None:
            return _build_diffusion_candidate_from_spec(mod, diff_spec)
        return _reject("diffusion_signature_unsupported")
    assert q_lin is not None and k_lin is not None and v_lin is not None and g_lin is not None and o_lin is not None
    if k_lin.bias is not None or v_lin.bias is not None:
        return _reject("diffusion_kv_bias_unsupported")

    c_s = int(q_lin.in_features)
    hd = int(q_lin.out_features)
    if c_s <= 0 or hd <= 0 or int(o_lin.in_features) != hd or int(o_lin.out_features) != c_s:
        return _reject("diffusion_signature_unsupported")

    declared_h = _get_diff_declared_heads(apb)
    ln_z, z_lin = _get_diff_apb_z_norm_and_linear(apb)
    stack_ln_z = _get_diff_stack_ln_z(mod)
    precomp_bias = z_lin is None
    if not precomp_bias:
        assert z_lin is not None
        if z_lin.bias is not None:
            return _reject("diffusion_z_bias_unsupported")
        if ln_z is not None and getattr(ln_z, "bias", None) is not None:
            return _reject("diffusion_ln_z_bias_unsupported")
        z_out = int(z_lin.out_features)
        if declared_h > 0 and z_out != declared_h:
            if len(layers) > 1 and z_out == len(layers) * declared_h:
                return _reject("diffusion_packed_depth_head_bias_unsupported", precomp=False)
            return _reject("diffusion_bias_head_mismatch_unsupported", precomp=False)
        if declared_h <= 0 and len(layers) > 1 and (z_out % len(layers)) == 0 and (z_out > hd or (hd % z_out) != 0):
            return _reject("diffusion_packed_depth_head_bias_unsupported", precomp=False)
        c_z = int(z_lin.in_features)
        h_s = z_out
        if h_s <= 0 or (hd % h_s) != 0:
            return _reject("diffusion_signature_unsupported", precomp=False)
        d_s = hd // h_s
    else:
        c_z = 0
        h_s = declared_h
        if h_s <= 0 or (hd % h_s) != 0:
            h_s, d_s = _boltz2_plugin._infer_heads(apb, hd, 16)
        else:
            d_s = hd // h_s
        if h_s <= 0 or d_s <= 0 or h_s * d_s != hd:
            return _reject("diffusion_signature_unsupported", precomp=True)
        stack_z_lin = _get_diff_stack_bias_linear(mod)
        if stack_z_lin is not None:
            sz_out = int(stack_z_lin.out_features)
            if sz_out != h_s:
                if len(layers) > 1 and (sz_out == len(layers) * h_s or (sz_out > h_s and sz_out % h_s == 0)):
                    return _reject("diffusion_packed_depth_head_bias_unsupported", precomp=True)
                return _reject("diffusion_bias_head_mismatch_unsupported", precomp=True)

    a_parts, a_err = _get_diff_adaln_parts(apb, blk0, "attn")
    if a_parts is None:
        return _reject(a_err, precomp=precomp_bias)
    t_parts_ad, t_err = _get_diff_adaln_parts(tr, blk0, "trans")
    if t_parts_ad is None:
        return _reject(t_err, precomp=precomp_bias)
    # Wave 11: accept asymmetric AdaLN (C_s_cond != C_s, e.g. Protenix 768/384, OpenDDE-v2 768/512).
    a_ln_s_w = getattr(a_parts["ln_s"], "weight", None)
    if a_ln_s_w is None or int(a_ln_s_w.numel()) <= 0:
        return _reject("diffusion_adaln_dim_mismatch", precomp=precomp_bias)
    c_s_cond = int(a_ln_s_w.numel())
    for parts in (a_parts, t_parts_ad):
        ln_s_w = getattr(parts["ln_s"], "weight", None)
        if (
            ln_s_w is None
            or int(ln_s_w.numel()) != c_s_cond
            or int(parts["gamma"].in_features) != c_s_cond
            or int(parts["gamma"].out_features) != c_s
            or int(parts["beta"].in_features) != c_s_cond
            or int(parts["beta"].out_features) != c_s
            or int(parts["og"].in_features) != c_s_cond
            or int(parts["og"].out_features) != c_s
        ):
            return _reject("diffusion_adaln_dim_mismatch", precomp=precomp_bias)

    t_res = _resolve_diff_transition_linears(tr)
    if t_res is None:
        return _reject("diffusion_signature_unsupported", precomp=precomp_bias)
    t_kind, t_parts = t_res
    if t_kind == "swiglu_fused":
        fused = t_parts["fused"]
        if fused.bias is not None or t_parts["o"].bias is not None:
            return _reject("diffusion_swiglu_bias_unsupported", precomp=precomp_bias)
        st_h = int(fused.out_features) // 2
    else:
        if t_parts["a"].bias is not None or t_parts["b"].bias is not None or t_parts["o"].bias is not None:
            return _reject("diffusion_swiglu_bias_unsupported", precomp=precomp_bias)
        st_h = int(t_parts["a"].out_features)
    if st_h <= 0 or (st_h % c_s) != 0 or int(t_parts["o"].in_features) != st_h or int(t_parts["o"].out_features) != c_s:
        return _reject("diffusion_signature_unsupported", precomp=precomp_bias)
    tf = st_h // c_s
    eps = _boltz2_plugin._infer_norm_eps(a_parts["ln_s"], eps)

    if stack_ln_z is not None:
        if precomp_bias:
            return _reject("diffusion_stack_ln_z_precomp_unsupported", precomp=True)
        for raw_blk in layers:
            blk_i = _unwrap_ckpt_block(raw_blk)
            apb_i = _boltz2_plugin._get_blk_sub(blk_i, _DIFF_APB_ATTRS)
            if apb_i is None:
                return _reject("diffusion_signature_unsupported", precomp=False)
            ln_zi, z_lini = _get_diff_apb_z_norm_and_linear(apb_i)
            if ln_zi is not None:
                return _reject("diffusion_double_pair_norm_unsupported", precomp=False)
            if z_lini is None or int(z_lini.in_features) != c_z or int(z_lini.out_features) != h_s:
                return _reject("diffusion_signature_unsupported", precomp=False)
        if getattr(stack_ln_z, "bias", None) is not None:
            return _reject("diffusion_stack_ln_z_bias_unsupported", precomp=False)
        slz_w = getattr(stack_ln_z, "weight", None)
        if slz_w is None:
            return _reject("diffusion_stack_ln_z_no_weight_unsupported", precomp=False)
        if int(slz_w.numel()) != c_z:
            return _reject("diffusion_stack_ln_z_dim_mismatch", precomp=False)
        slz_eps = float(getattr(stack_ln_z, "eps", eps))
        if not math.isclose(slz_eps, float(eps), rel_tol=0.0, abs_tol=1e-12):
            return _reject("diffusion_stack_ln_z_eps_mismatch", precomp=False)

    flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
    if precomp_bias:
        flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
    has_q_bias = q_lin.bias is not None
    has_go_bias = (g_lin.bias is not None) or (o_lin.bias is not None)
    if has_q_bias:
        flags |= int(OpFlag.SINGLE_Q_BIAS)
    if has_go_bias:
        flags |= int(OpFlag.SINGLE_GO_BIAS)

    is_rms_adaln = _is_rms_norm_module(a_parts["ln_s"])
    arch = ArchitectureDescriptor(
        family="diffusion_transformer",
        dialect=dialect,
        model_kind=int(ModelKind.DIFFUSION),
        n_blocks=len(layers),
        C_z=c_z,
        C_s=c_s,
        C_s_cond=c_s_cond,
        H_s=h_s,
        D_s=d_s,
        trans_factor=tf,
        single_trans_hidden=st_h,
        norm_kind="RMSNorm" if is_rms_adaln else "AdaLN",
        norm_has_offset=False,
        eps=eps,
        use_bias=has_go_bias,
        trans_kind="swiglu",
        has_q_bias=has_q_bias,
        mask_convention="seq_only",
        attn_mask_bias=-1e6 if dialect == "boltz2" else -1e9,
        requires_grad_mode=_infer_requires_grad_mode(mod, enable_frozen_bwd=False),
        op_flags=flags,
    ).with_fingerprint()
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="generic_structural",
        extractor=lambda m, pb=precomp_bias: _extract_diffusion_tensors(m, precomputed_bias=pb),
        arg_style="diffusion",
    )


def _extract_generic_pairformer_tensors(mod: nn.Module, *, has_single: bool, is_msa: bool) -> dict[str, torch.Tensor]:
    layers = _get_candidate_layers(mod)
    assert layers is not None
    tensors: dict[str, torch.Tensor] = {}
    for i, raw_blk in enumerate(layers):
        blk = _unwrap_ckpt_block(raw_blk)
        p = f"b{i}"
        if is_msa:
            opm = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._OPM_ATTRS)
            pwa = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._PWA_ATTRS)
            tm = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TM_ATTRS)
            if opm is not None:
                _boltz2_plugin._extract_opm(tensors, f"{p}.opm", opm)
            if pwa is not None:
                _boltz2_plugin._extract_pwa(tensors, f"{p}.pwa", pwa)
            if tm is not None:
                _boltz2_plugin._extract_transition(tensors, f"{p}.tm", tm)
        _boltz2_plugin._extract_trimul(
            tensors, f"{p}.tm_out", _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TM_OUT_ATTRS)  # type: ignore[arg-type]
        )
        _boltz2_plugin._extract_trimul(
            tensors, f"{p}.tm_in", _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TM_IN_ATTRS)  # type: ignore[arg-type]
        )
        ta_s = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TA_START_ATTRS)
        ta_e = _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TA_END_ATTRS)
        if ta_s is not None:
            _boltz2_plugin._extract_triattn(tensors, f"{p}.ta_start", ta_s)
        if ta_e is not None:
            _boltz2_plugin._extract_triattn(tensors, f"{p}.ta_end", ta_e)
        _boltz2_plugin._extract_transition(
            tensors, f"{p}.tz", _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TZ_ATTRS)  # type: ignore[arg-type]
        )
        if has_single:
            _boltz2_plugin._extract_apb(
                tensors,
                f"{p}.apb",
                _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._APB_ATTRS),  # type: ignore[arg-type]
                blk=blk,
            )
            _boltz2_plugin._extract_transition(
                tensors, f"{p}.ts", _boltz2_plugin._get_blk_sub(blk, _boltz2_plugin._TS_ATTRS)  # type: ignore[arg-type]
            )
    return {k: v.detach() for k, v in tensors.items()}


def _detach_extractor(fn: Callable[[nn.Module], dict[str, torch.Tensor]]) -> Callable[[nn.Module], dict[str, torch.Tensor]]:
    def _wrapped(mod: nn.Module) -> dict[str, torch.Tensor]:
        raw = fn(mod)
        return {k: v.detach() for k, v in raw.items()}

    return _wrapped


def _has_any_bias_flags(op_flags: int) -> bool:
    mask = int(
        OpFlag.TRIMUL_HAS_BIAS
        | OpFlag.TRIATTN_HAS_BIAS
        | OpFlag.SINGLE_GO_BIAS
        | OpFlag.OPM_HAS_LR_BIAS
        | OpFlag.OPM_HAS_OUT_BIAS
    )
    return bool(int(op_flags) & mask)


# ---------------------------------------------------------------------------
# Stage 1: Structural & dialect-aware candidate discovery
# ---------------------------------------------------------------------------


def _build_generic_descriptor(mod: nn.Module, *, dialect_hint: str = "") -> _CandidateSpec | None:
    """Generic parameter-shape recognizer for unknown/forked stacks."""
    layers = _get_candidate_layers(mod)
    if layers is None:
        return None
    blk0 = _unwrap_ckpt_block(layers[0])
    mod_module = str(getattr(type(mod), "__module__", "") or "")
    mod_cls = type(mod).__name__
    is_opendde = mod_module.startswith("opendde.") or dialect_hint == "opendde"

    # 1. Check double-gated DiffusionTransformer / AtomTransformer / ConditionedTransitionBlock first.
    dg_reason = _check_double_gated_in_module(mod)
    if dg_reason:
        # Wave 11: accept verified Boltz-2 / BoltzGen double-gated DiffusionTransformer & AtomTransformer.
        atom_spec_dg = detect_unified_atom_transformer(mod)
        if atom_spec_dg is not None:
            return _build_atom_candidate_from_spec(mod, atom_spec_dg)
        diff_spec_dg = detect_unified_diffusion_transformer(mod)
        if diff_spec_dg is not None:
            return _build_diffusion_candidate_from_spec(mod, diff_spec_dg)
        tr = None
        for attr in _TRANSITION_ATTRS:
            sub = getattr(blk0, attr, None)
            if isinstance(sub, nn.Module):
                tr = sub
                break
        apb = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._APB_ATTRS)
        c_s, h_s, d_s = 0, 0, 0
        if apb is not None:
            q = _boltz2_plugin._get_linear_with_sub(apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
            if q is not None:
                c_s = int(q.in_features)
                h_s, d_s = _boltz2_plugin._infer_heads(apb, int(q.out_features), 16)
        nk, has_off, eps = _detect_norm_kind(tr if tr is not None else blk0)
        is_diff = "diffusion" in mod_cls.lower() or hasattr(blk0, "adaln") or hasattr(blk0, "ada_ln")
        arch = ArchitectureDescriptor(
            family="diffusion_transformer" if is_diff else "transformer_stack",
            dialect="boltzgen" if ("boltz" in mod_module or "boltzgen" in mod_cls.lower() or dg_reason.startswith("boltzgen_")) else (dialect_hint or "generic"),
            model_kind=int(ModelKind.DIFFUSION) if is_diff else 0,
            n_blocks=len(layers),
            C_s=c_s,
            H_s=h_s,
            D_s=d_s,
            norm_kind=nk,
            norm_has_offset=has_off,
            eps=eps,
            trans_kind="double_gated",
            mask_convention="seq_only",
            requires_grad_mode=_infer_requires_grad_mode(mod),
        ).with_fingerprint()
        return _CandidateSpec(path="", mod=mod, arch=arch, detector="generic_structural", pre_reject_reason=dg_reason)

    # 2. Check Pairformer / PairformerNoSeq / MSAModule / ESMFold2 pair trunk.
    tm_out = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TM_OUT_ATTRS)
    tm_in = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TM_IN_ATTRS)
    ta_start = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TA_START_ATTRS)
    ta_end = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TA_END_ATTRS)
    tz = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TZ_ATTRS)
    if tm_out is not None and tm_in is not None and tz is not None:
        o_lin = _boltz2_plugin._get_linear(
            _boltz2_plugin._unwrap_trimul_engine(tm_out),
            ("proj_out", "linear_z", "proj_emit", "p_out", "o"),
        )
        if o_lin is None:
            return None
        c_z = int(o_lin.out_features)
        c_mid = int(o_lin.in_features)
        pt_h = _boltz2_plugin._transition_hidden_dim(tz) or 0
        tf = (pt_h // c_z) if (c_z > 0 and pt_h > 0 and pt_h % c_z == 0) else 0
        trans_kind = _transition_kind(tz)
        nk, has_off, eps = _detect_norm_kind(tm_out)

        h_tri, d_tri = 0, 0
        if ta_start is not None:
            ta_b = _boltz2_plugin._get_linear(ta_start, ("linear_b", "proj_z", "b", "linear", "linear_z"))
            ta_q = _boltz2_plugin._get_linear_with_sub(ta_start, ("linear_q", "proj_q", "q"), ("mha",))
            if ta_b is not None and ta_q is not None and int(ta_b.out_features) > 0:
                h_tri = int(ta_b.out_features)
                d_tri = int(ta_q.out_features) // h_tri

        opm = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._OPM_ATTRS)
        pwa = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._PWA_ATTRS)
        apb = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._APB_ATTRS)
        ts = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TS_ATTRS)

        if opm is not None and pwa is not None:
            opm_a = _boltz2_plugin._get_linear(opm, ("proj_a", "linear_a", "linear_1", "a"))
            pwa_v = _boltz2_plugin._get_linear(pwa, ("proj_v", "proj_m", "linear_v", "linear_no_bias_mv", "v"))
            pwa_b = _boltz2_plugin._get_linear(pwa, ("proj_z", "linear_b", "linear_no_bias_z", "b"))
            tm = _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._TM_ATTRS)
            c_m = int(opm_a.in_features) if opm_a is not None else 0
            c_opm = int(opm_a.out_features) if opm_a is not None else 0
            h_m = int(pwa_b.out_features) if pwa_b is not None else 0
            d_m = (int(pwa_v.out_features) // h_m) if (pwa_v is not None and h_m > 0) else 0
            mt_h = _boltz2_plugin._transition_hidden_dim(tm) if tm is not None else 0
            is_boltz_msa_trunk = (
                (
                    mod_module.startswith(("boltz.", "boltzgen."))
                    and (
                        mod_module.endswith((".trunk", ".trunkv2"))
                        or ".trunk." in mod_module
                        or ".trunkv2." in mod_module
                    )
                )
                or mod_module.endswith(".trunkv2")
                or ".trunkv2." in mod_module
            )
            opm_after_pwa = bool(
                is_boltz_msa_trunk
                or is_opendde
                or getattr(mod, "_opm_after_pwa", False)
                or getattr(mod, "opm_after_pwa", False)
                or getattr(mod, "msa_order", None) == "pwa_first"
            )
            last_blk = _unwrap_ckpt_block(layers[-1])
            skip_last_m = bool(
                getattr(mod, "skip_last_m_update", False)
                or (not is_opendde and getattr(last_blk, "is_last_block", False))
                or (_boltz2_plugin._get_blk_sub(last_blk, _boltz2_plugin._PWA_ATTRS) is None and _boltz2_plugin._get_blk_sub(last_blk, _boltz2_plugin._TM_ATTRS) is None)
            )
            opm_bias_after = bool(mod_module.startswith("boltz."))
            flags = int(OpFlag.TRANS_SWIGLU if trans_kind == "swiglu" else OpFlag.NONE)
            if opm_bias_after:
                flags |= int(OpFlag.OPM_BIAS_AFTER_MEAN)
            if opm_after_pwa:
                flags |= int(OpFlag.MSA_OPM_AFTER_PWA)
            if skip_last_m:
                flags |= int(OpFlag.MSA_SKIP_LAST_M_UPDATE)
            flags |= _boltz2_plugin._detect_bias_flags(layers, has_tm=True, has_ta=(ta_start is not None), has_opm=True, has_apb=False)
            arch = ArchitectureDescriptor(
                family="msa_module",
                dialect="opendde" if is_opendde else (dialect_hint or "generic_msa"),
                model_kind=int(ModelKind.MSA_PAIRFORMER),
                n_blocks=len(layers),
                C_z=c_z,
                C_mid=c_mid,
                H_tri=h_tri,
                D_tri=d_tri,
                C_m=c_m,
                H_m=h_m,
                D_m=d_m,
                C_opm=c_opm,
                trans_factor=tf,
                pair_trans_hidden=pt_h,
                msa_trans_hidden=int(mt_h or 0),
                norm_kind=nk,
                norm_has_offset=has_off,
                eps=eps,
                use_bias=_has_any_bias_flags(flags),
                trans_kind=trans_kind,
                opm_after_pwa=opm_after_pwa,
                opm_bias_after_mean=opm_bias_after,
                skip_last_m_update=skip_last_m,
                mask_convention="msa_and_pair",
                attn_mask_bias=-1e6 if mod_module.startswith("boltz.") else -1e9,
                requires_grad_mode=_infer_requires_grad_mode(mod),
                op_flags=flags,
            ).with_fingerprint()
            if ta_start is None or ta_end is None:
                return _CandidateSpec(
                    path="",
                    mod=mod,
                    arch=arch,
                    detector="generic_structural",
                    pre_reject_reason="msa_missing_tri_attn_unsupported",
                )
            msa_dialect = "opendde" if is_opendde else (dialect_hint or "generic_msa")
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=arch,
                detector="generic_structural",
                extractor=lambda m: _extract_generic_pairformer_tensors(m, has_single=False, is_msa=True),
                arg_style="boltz2_msa" if mod_module.startswith("boltz.") else _infer_arg_style(mod, "msa_module", msa_dialect),
            )

        if ta_start is None or ta_end is None:
            if apb is not None or ts is not None:
                return None
            # ESMFold2-style pair-only TriMul+Transition trunk.
            flags = int(OpFlag.SKIP_TRIATTN | (OpFlag.TRANS_SWIGLU if trans_kind == "swiglu" else OpFlag.NONE))
            flags |= _boltz2_plugin._detect_bias_flags(layers, has_tm=True, has_ta=False)
            arch = ArchitectureDescriptor(
                family="esmfold2" if c_z == 256 else "pairformer_noseq",
                dialect="esmfold2" if c_z == 256 else (dialect_hint or "generic_pair_only"),
                model_kind=int(ModelKind.ESMFOLD2) if c_z == 256 else int(ModelKind.AF3),
                n_blocks=len(layers),
                C_z=c_z,
                C_mid=c_mid,
                trans_factor=tf,
                pair_trans_hidden=pt_h,
                norm_kind=nk,
                norm_has_offset=has_off,
                eps=eps,
                use_bias=_has_any_bias_flags(flags),
                trans_kind=trans_kind,
                mask_convention="pair_only",
                attn_mask_bias=-1e9,
                requires_grad_mode=_infer_requires_grad_mode(mod),
                op_flags=flags,
            ).with_fingerprint()
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=arch,
                detector="generic_structural",
                extractor=lambda m: _extract_generic_pairformer_tensors(m, has_single=False, is_msa=False),
                arg_style="esmfold2" if c_z == 256 else "pair_only",
            )

        has_single = apb is not None and ts is not None
        c_s, h_s, d_s, st_h, has_q_bias = 0, 0, 0, 0, False
        if has_single:
            apb_q = _boltz2_plugin._get_linear_with_sub(apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
            _, apb_z = _boltz2_plugin._get_apb_z_norm_and_linear(apb)
            if apb_q is not None and apb_z is not None and int(apb_z.out_features) > 0:
                c_s = int(apb_q.in_features)
                h_s = int(apb_z.out_features)
                d_s = int(apb_q.out_features) // h_s
                has_q_bias = apb_q.bias is not None
            st_h = int(_boltz2_plugin._transition_hidden_dim(ts) or 0)
            if trans_kind == "swiglu" and _transition_kind(ts) != "swiglu":
                trans_kind = _transition_kind(ts)

        family = "pairformer" if has_single else "pairformer_noseq"
        end_no_t = bool(
            getattr(mod, "_end_bias_no_transpose", False)
            or (hasattr(mod, "end_attn_transpose_bias") and not bool(getattr(mod, "end_attn_transpose_bias")))
        )
        flags = int(OpFlag.TRANS_SWIGLU if trans_kind == "swiglu" else OpFlag.NONE)
        if has_single:
            flags |= int(OpFlag.SINGLE_APB)
            if has_q_bias:
                flags |= int(OpFlag.SINGLE_Q_BIAS)
        if end_no_t:
            flags |= int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
        flags |= _boltz2_plugin._detect_bias_flags(layers, has_tm=True, has_ta=True, has_opm=False, has_apb=has_single)
        if is_opendde:
            dialect = "opendde"
            model_kind = int(ModelKind.PROTENIX_V1 if c_z == 128 else (ModelKind.PROTENIX_V2 if c_z == 256 else ModelKind.AF3))
        elif mod_module.startswith("protenix."):
            dialect = "protenix_v2" if c_z == 256 else ("protenix_v1" if c_z == 128 else "protenix")
            model_kind = int(ModelKind.PROTENIX_V2 if c_z == 256 else (ModelKind.PROTENIX_V1 if c_z == 128 else ModelKind.AF3))
        else:
            dialect = dialect_hint or "generic_pairformer"
            model_kind = int(ModelKind.BOLTZ2 if mod_module.startswith("boltz.") else ModelKind.AF3)
        arch = ArchitectureDescriptor(
            family=family,
            dialect=dialect,
            model_kind=model_kind,
            n_blocks=len(layers),
            C_z=c_z,
            C_mid=c_mid,
            H_tri=h_tri,
            D_tri=d_tri,
            C_s=c_s,
            H_s=h_s,
            D_s=d_s,
            trans_factor=tf,
            pair_trans_hidden=pt_h,
            single_trans_hidden=st_h,
            norm_kind=nk,
            norm_has_offset=has_off,
            eps=eps,
            use_bias=_has_any_bias_flags(flags),
            tri_in_swap_ab=bool(flags & int(OpFlag.TRIMUL_IN_SWAP_AB)),
            end_bias_no_transpose=end_no_t,
            trans_kind=trans_kind,
            has_q_bias=has_q_bias,
            mask_convention=_infer_mask_convention(mod, family),
            attn_mask_bias=-1e6 if mod_module.startswith("boltz.") else -1e9,
            requires_grad_mode=_infer_requires_grad_mode(mod),
            op_flags=flags,
        ).with_fingerprint()
        return _CandidateSpec(
            path="",
            mod=mod,
            arch=arch,
            detector="generic_structural",
            extractor=lambda m, hs=has_single: _extract_generic_pairformer_tensors(m, has_single=hs, is_msa=False),
            arg_style=_infer_arg_style(mod, family, dialect),
        )

    # 3. Recognize standalone DiffusionTransformer & AtomTransformer (AF3 32x128 / ESMFold2 SWA).
    if "atomtransformer" in mod_cls.lower() or "swaatom" in mod_cls.lower():
        atom_spec = detect_unified_atom_transformer(mod)
        if atom_spec is not None:
            return _build_atom_candidate_from_spec(mod, atom_spec)
    if "diffusiontransformer" in mod_cls.lower() or (
        hasattr(blk0, "adaln") or hasattr(blk0, "ada_ln") or hasattr(blk0, "a_ada_ln")
    ):
        return _build_diffusion_candidate(mod, layers, dialect_hint=dialect_hint)

    # 4. Recognize ESMC / ESM2 TransformerStack for clean inspection reporting.
    if (
        "esmc" in mod_module.lower()
        or "esm." in mod_module.lower()
        or "transformerstack" in mod_cls.lower()
    ):
        attn = getattr(blk0, "attn", getattr(blk0, "self_attn", None))
        ffn = getattr(blk0, "ffn", getattr(blk0, "mlp", None))
        if isinstance(attn, nn.Module) and isinstance(ffn, nn.Module):
            qkv = getattr(attn, "layernorm_qkv", None)
            c_s = 0
            if isinstance(qkv, nn.Sequential):
                for ch in qkv:
                    if isinstance(ch, nn.Linear):
                        c_s = int(ch.in_features)
                        break
            if c_s == 0:
                q = _boltz2_plugin._get_linear(attn, ("q_proj", "proj_q", "linear_q", "q"))
                if q is not None:
                    c_s = int(q.in_features)
            h_s = int(getattr(attn, "n_heads", getattr(attn, "num_heads", 0)) or 0)
            d_s = (c_s // h_s) if (h_s > 0 and c_s > 0) else 0
            nk, has_off, eps = _detect_norm_kind(blk0)
            is_esmc = "esmc" in mod_module.lower() or hasattr(attn, "q_ln") or hasattr(attn, "rotary")
            arch = ArchitectureDescriptor(
                family="esmc" if is_esmc else "esm2",
                dialect="esmc" if is_esmc else "esm2",
                model_kind=0,
                n_blocks=len(layers),
                C_s=c_s,
                H_s=h_s,
                D_s=d_s,
                norm_kind=nk,
                norm_has_offset=has_off,
                eps=eps,
                trans_kind=_transition_kind(ffn),
                mask_convention="seq_only",
                requires_grad_mode=_infer_requires_grad_mode(mod),
            ).with_fingerprint()
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=arch,
                detector="generic_structural",
                pre_reject_reason="esmc_convert_adapter_not_enabled",
            )
    return None


def _spec_from_protenix(mod: nn.Module, spec: _protenix_plugin.ProtenixModuleSpec, *, dialect_prefix: str = "protenix") -> _CandidateSpec:
    family = "msa_module" if spec.kind == "msa" else "pairformer"
    layers = _get_candidate_layers(mod)
    nk, _, _ = _detect_norm_kind(_unwrap_ckpt_block(layers[0])) if layers is not None else ("LN", True, 1e-5)
    arch = ArchitectureDescriptor(
        family=family,
        dialect=f"{dialect_prefix}_{spec.variant}" if dialect_prefix == "protenix" else dialect_prefix,
        model_kind=int(spec.model_kind),
        n_blocks=spec.n_blocks,
        C_z=spec.c_z,
        C_mid=spec.c_z_mid,
        H_tri=spec.h_tri,
        D_tri=spec.d_tri,
        C_s=spec.c_s,
        H_s=spec.h_s,
        D_s=spec.d_s,
        C_m=spec.c_m,
        H_m=spec.h_msa,
        D_m=spec.d_msa,
        C_opm=spec.c_opm,
        trans_factor=spec.trans_factor,
        pair_trans_hidden=spec.pair_trans_hidden,
        single_trans_hidden=spec.single_trans_hidden,
        msa_trans_hidden=spec.msa_trans_hidden,
        norm_kind=nk,
        norm_has_offset=spec.norm_has_offset,
        eps=spec.eps_norm,
        use_bias=_has_any_bias_flags(spec.op_flags),
        tri_in_swap_ab=bool(spec.op_flags & int(OpFlag.TRIMUL_IN_SWAP_AB)),
        end_bias_no_transpose=bool(spec.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)),
        trans_kind="swiglu",
        opm_after_pwa=bool(spec.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA)),
        has_q_bias=bool(spec.op_flags & int(OpFlag.SINGLE_Q_BIAS)),
        opm_bias_after_mean=bool(spec.op_flags & int(OpFlag.OPM_BIAS_AFTER_MEAN)),
        skip_last_m_update=bool(spec.op_flags & int(OpFlag.MSA_SKIP_LAST_M_UPDATE)),
        mask_convention=_infer_mask_convention(mod, family),
        attn_mask_bias=-1e9,
        requires_grad_mode=_infer_requires_grad_mode(mod),
        op_flags=int(spec.op_flags),
    ).with_fingerprint()
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="plugin:protenix",
        extractor=_detach_extractor(lambda m: _protenix_plugin._extract_protenix_tensors(m, spec)),
        arg_style="protenix_msa" if spec.kind == "msa" else "protenix_pf",
    )


def _spec_from_boltz2(mod: nn.Module, spec: _boltz2_plugin.Boltz2ModuleSpec) -> _CandidateSpec:
    family = "msa_module" if spec.kind == "msa" else ("pairformer_noseq" if spec.kind == "pairformer_noseq" else "pairformer")
    layers = _get_candidate_layers(mod)
    nk, _, _ = _detect_norm_kind(_unwrap_ckpt_block(layers[0])) if layers is not None else ("LN", True, 1e-5)
    model_kind = int(ModelKind.MSA_PAIRFORMER if spec.kind == "msa" else ModelKind.BOLTZ2)
    eff_op_flags = int(spec.op_flags)
    if spec.kind == "msa":
        mod_module = str(getattr(type(mod), "__module__", "") or "")
        if (
            mod_module.startswith(("boltz.", "boltzgen."))
            and (
                mod_module.endswith((".trunk", ".trunkv2"))
                or ".trunk." in mod_module
                or ".trunkv2." in mod_module
            )
        ):
            eff_op_flags |= int(OpFlag.MSA_OPM_AFTER_PWA)
    arch = ArchitectureDescriptor(
        family=family,
        dialect="boltz2",
        model_kind=model_kind,
        n_blocks=spec.n_blocks,
        C_z=spec.c_z,
        C_mid=spec.c_z_mid,
        H_tri=spec.h_tri,
        D_tri=spec.d_tri,
        C_s=spec.c_s,
        H_s=spec.h_s,
        D_s=spec.d_s,
        C_m=spec.c_m,
        H_m=spec.h_msa,
        D_m=spec.d_msa,
        C_opm=spec.c_opm,
        trans_factor=spec.trans_factor,
        pair_trans_hidden=spec.pair_trans_hidden,
        single_trans_hidden=spec.single_trans_hidden,
        msa_trans_hidden=spec.msa_trans_hidden,
        norm_kind=nk,
        norm_has_offset=spec.norm_has_offset,
        eps=spec.eps_norm,
        use_bias=_has_any_bias_flags(eff_op_flags),
        tri_in_swap_ab=bool(eff_op_flags & int(OpFlag.TRIMUL_IN_SWAP_AB)),
        end_bias_no_transpose=bool(eff_op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)),
        trans_kind="swiglu",
        opm_after_pwa=bool(eff_op_flags & int(OpFlag.MSA_OPM_AFTER_PWA)),
        has_q_bias=bool(eff_op_flags & int(OpFlag.SINGLE_Q_BIAS)),
        opm_bias_after_mean=bool(eff_op_flags & int(OpFlag.OPM_BIAS_AFTER_MEAN)),
        skip_last_m_update=bool(eff_op_flags & int(OpFlag.MSA_SKIP_LAST_M_UPDATE)),
        mask_convention=_infer_mask_convention(mod, family),
        attn_mask_bias=-1e6,
        requires_grad_mode=_infer_requires_grad_mode(mod),
        op_flags=eff_op_flags,
    ).with_fingerprint()
    arg_style = (
        "boltz2_msa"
        if spec.kind == "msa"
        else (
            "pair_only"
            if spec.kind == "pairformer_noseq"
            else _infer_arg_style(mod, family, "generic")
        )
    )
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="plugin:boltz2",
        extractor=_detach_extractor(lambda m: _boltz2_plugin._extract_boltz2_tensors(m, spec)),
        arg_style=arg_style,
    )


def _spec_from_openfold3(mod: nn.Module, spec: _of3_plugin.OpenFold3ModuleSpec) -> _CandidateSpec:
    layers = _get_candidate_layers(mod)
    nk, _, _ = _detect_norm_kind(_unwrap_ckpt_block(layers[0])) if layers is not None else ("LN", True, 1e-5)
    arch = ArchitectureDescriptor(
        family="pairformer",
        dialect=f"openfold3_{spec.variant.replace('.', '')}",
        model_kind=int(ModelKind.OPENFOLD3),
        n_blocks=spec.n_blocks,
        C_z=spec.c_z,
        C_mid=spec.c_z_mid,
        H_tri=spec.h_tri,
        D_tri=spec.d_tri,
        C_s=spec.c_s,
        H_s=spec.h_s,
        D_s=spec.d_s,
        trans_factor=spec.trans_factor,
        pair_trans_hidden=spec.pair_trans_hidden,
        single_trans_hidden=spec.single_trans_hidden,
        norm_kind=nk,
        norm_has_offset=spec.norm_has_offset,
        eps=spec.eps_norm,
        use_bias=_has_any_bias_flags(spec.op_flags),
        tri_in_swap_ab=bool(spec.op_flags & int(OpFlag.TRIMUL_IN_SWAP_AB)),
        end_bias_no_transpose=bool(spec.end_bias_no_transpose),
        trans_kind="swiglu",
        has_q_bias=bool(spec.op_flags & int(OpFlag.SINGLE_Q_BIAS)),
        mask_convention=_infer_mask_convention(mod, "pairformer"),
        attn_mask_bias=-1e9,
        requires_grad_mode=_infer_requires_grad_mode(mod),
        op_flags=int(spec.op_flags),
    ).with_fingerprint()
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="plugin:openfold3",
        extractor=_detach_extractor(_of3_plugin._extract_of3_tensors),
        arg_style="openfold3",
        resolve_source=spec.resolve_source,
    )


def _spec_from_esmfold2(mod: nn.Module, spec: _esmfold2_plugin.ESMFold2ModuleSpec) -> _CandidateSpec:
    layers = _get_candidate_layers(mod)
    nk, _, _ = _detect_norm_kind(_unwrap_ckpt_block(layers[0])) if layers is not None else ("LN", True, 1e-5)
    arch = ArchitectureDescriptor(
        family="esmfold2",
        dialect="esmfold2",
        model_kind=int(ModelKind.ESMFOLD2),
        n_blocks=spec.n_blocks,
        C_z=spec.c_z,
        C_mid=spec.c_z_mid,
        trans_factor=spec.trans_factor,
        pair_trans_hidden=spec.pair_trans_hidden,
        norm_kind=nk,
        norm_has_offset=spec.norm_has_offset,
        eps=spec.eps_norm,
        use_bias=_has_any_bias_flags(spec.op_flags),
        trans_kind="swiglu",
        mask_convention="pair_only",
        attn_mask_bias=-1e9,
        requires_grad_mode=_infer_requires_grad_mode(mod),
        op_flags=int(spec.op_flags),
    ).with_fingerprint()
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="plugin:esmfold2",
        extractor=_detach_extractor(_esmfold2_plugin._extract_esmfold2_tensors),
        arg_style="esmfold2",
    )


def _spec_from_boltzgen(mod: nn.Module, spec: _boltzgen_plugin.BoltzGenModuleSpec) -> _CandidateSpec:
    family = "pairformer_noseq" if spec.kind == "pairformer_noseq" else "pairformer"
    layers = _get_candidate_layers(mod)
    nk, _, _ = _detect_norm_kind(_unwrap_ckpt_block(layers[0])) if layers is not None else ("LN", True, 1e-5)
    arch = ArchitectureDescriptor(
        family=family,
        dialect="boltzgen",
        model_kind=int(ModelKind.BOLTZGEN),
        n_blocks=spec.n_blocks,
        C_z=spec.c_z,
        C_mid=spec.c_z_mid,
        H_tri=spec.h_tri,
        D_tri=spec.d_tri,
        C_s=spec.c_s,
        H_s=spec.h_s,
        D_s=spec.d_s,
        trans_factor=spec.trans_factor,
        pair_trans_hidden=spec.pair_trans_hidden,
        single_trans_hidden=spec.single_trans_hidden,
        norm_kind=nk,
        norm_has_offset=spec.norm_has_offset,
        eps=spec.eps_norm,
        use_bias=_has_any_bias_flags(spec.op_flags),
        end_bias_no_transpose=bool(spec.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)),
        trans_kind="swiglu",
        has_q_bias=bool(spec.op_flags & int(OpFlag.SINGLE_Q_BIAS)),
        mask_convention=_infer_mask_convention(mod, family),
        attn_mask_bias=spec.attn_mask_bias,
        requires_grad_mode=_infer_requires_grad_mode(mod),
        op_flags=int(spec.op_flags),
    ).with_fingerprint()
    return _CandidateSpec(
        path="",
        mod=mod,
        arch=arch,
        detector="plugin:boltzgen",
        extractor=_detach_extractor(lambda m: _boltzgen_plugin._extract_boltzgen_tensors(m, spec)),
        arg_style="pair_only" if family == "pairformer_noseq" else _infer_arg_style(mod, family, "generic"),
    )


def _mro_has_module_prefix(mod: nn.Module, prefix: str) -> bool:
    for cls in type(mod).__mro__:
        if str(getattr(cls, "__module__", "") or "").startswith(prefix):
            return True
    return False


def _classify_module(mod: nn.Module) -> _CandidateSpec | None:
    """Run dialect-specific detectors plus generic structural fallback on *mod*."""
    # Standalone root BoltzGen W5-BOLTZGEN-OPS modules vs unsupported double-gated/miniformer mocks.
    layers = _get_candidate_layers(mod)
    if layers is None:
        if _boltzgen_plugin._is_exact_boltzgen_cond_trans(mod):
            c_a = int(mod.a_to_b.in_features)
            if c_a >= 512 and not (
                os.environ.get("AFM_BOLTZGEN_COND_TRANS_WIDE", "0") == "1"
                or os.environ.get("AFM_BG_COND_TRANS_WIDE", "0") == "1"
            ):
                return None
            arch = ArchitectureDescriptor(
                family="bg_cond_trans",
                dialect="boltzgen",
                model_kind=int(ModelKind.BOLTZGEN),
                n_blocks=1,
                C_s=c_a,
                single_trans_hidden=int(mod.a_to_b.out_features),
                norm_kind="LN",
                norm_has_offset=False,
                eps=float(getattr(mod.adaln.a_norm, "eps", 1e-5)),
                trans_kind="double_gated",
                requires_grad_mode=_infer_requires_grad_mode(mod),
                op_flags=int(OpFlag.BOLTZGEN_DOUBLE_GATE),
            ).with_fingerprint()
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=arch,
                detector="plugin:boltzgen_ops",
                extractor=_detach_extractor(_boltzgen_plugin._extract_boltzgen_cond_trans_tensors),
                arg_style="bg_cond_trans",
                is_stack=False,
            )
        if _boltzgen_plugin._is_exact_boltzgen_mini_trimul(mod):
            c_z = int(mod.p_in.in_features)
            arch = ArchitectureDescriptor(
                family="bg_mini_trimul",
                dialect="boltzgen",
                model_kind=int(ModelKind.BOLTZGEN),
                n_blocks=1,
                C_z=c_z,
                C_mid=int(mod.p_out.in_features),
                norm_kind="LN",
                norm_has_offset=True,
                eps=float(getattr(mod.norm_in, "eps", 1e-5)),
                requires_grad_mode=_infer_requires_grad_mode(mod),
                op_flags=int(OpFlag.BOLTZGEN_MINIFORMER),
            ).with_fingerprint()
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=arch,
                detector="plugin:boltzgen_ops",
                extractor=_detach_extractor(_boltzgen_plugin._extract_boltzgen_mini_trimul_tensors),
                arg_style="bg_mini_trimul",
                is_stack=False,
            )
        if _boltzgen_plugin._is_double_gated_transition(mod):
            nk, has_off, eps = _detect_norm_kind(mod)
            arch = ArchitectureDescriptor(
                family="transition",
                dialect="boltzgen",
                model_kind=0,
                n_blocks=0,
                norm_kind=nk,
                norm_has_offset=has_off,
                eps=eps,
                trans_kind="double_gated",
                requires_grad_mode=_infer_requires_grad_mode(mod),
            ).with_fingerprint()
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=arch,
                detector="plugin:boltzgen",
                pre_reject_reason="boltzgen_double_gated_transition_unsupported",
                is_stack=False,
            )
        if _boltzgen_plugin._is_miniformer_or_mini_trimul(mod):
            arch = ArchitectureDescriptor(
                family="miniformer",
                dialect="boltzgen",
                model_kind=0,
                n_blocks=0,
                requires_grad_mode=_infer_requires_grad_mode(mod),
            ).with_fingerprint()
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=arch,
                detector="plugin:boltzgen",
                pre_reject_reason="miniformer_or_mini_trimul_unsupported",
                is_stack=False,
            )
        diff_spec = detect_unified_diffusion_transformer(mod)
        if diff_spec is not None:
            return _build_diffusion_candidate_from_spec(mod, diff_spec)
        return None

    # Exact BoltzGen MiniformerModule / MiniformerNoSeqModule stack acceleration (W5-BOLTZGEN-OPS).
    if type(mod).__name__ == "MiniformerModule":
        mf_layers = getattr(mod, "layers", None)
        if isinstance(mf_layers, nn.ModuleList) and len(mf_layers) > 0:
            for mf_layer in mf_layers:
                mf_attn = getattr(mf_layer, "attention", None)
                if (
                    bool(getattr(mf_attn, "use_qk_norm", False))
                    or getattr(mf_attn, "q_norm", None) is not None
                    or getattr(mf_attn, "k_norm", None) is not None
                ):
                    arch = ArchitectureDescriptor(
                        family="miniformer",
                        dialect="boltzgen",
                        model_kind=0,
                        n_blocks=len(mf_layers),
                        requires_grad_mode=_infer_requires_grad_mode(mod),
                    ).with_fingerprint()
                    return _CandidateSpec(
                        path="",
                        mod=mod,
                        arch=arch,
                        detector="plugin:boltzgen",
                        pre_reject_reason="miniformer_qk_norm_unsupported",
                        is_stack=True,
                    )
    if _boltzgen_plugin._is_exact_boltzgen_miniformer(mod):
        meta, _ = _boltzgen_plugin._extract_boltzgen_miniformer_spec_and_layers(mod)
        has_single = bool(meta["has_single"])
        arch = ArchitectureDescriptor(
            family="bg_miniformer" if has_single else "bg_miniformer_noseq",
            dialect="boltzgen",
            model_kind=int(ModelKind.BOLTZGEN),
            n_blocks=int(meta["num_blocks"]),
            C_z=int(meta["c_z"]),
            C_mid=int(meta["c_mid"]),
            C_s=int(meta["c_s"]),
            H_s=int(meta["h_s"]),
            D_s=int(meta["d_s"]),
            norm_kind="LN",
            norm_has_offset=True,
            eps=float(meta["eps"]),
            trans_kind="swiglu" if meta["is_swiglu"] else "relu",
            has_q_bias=bool(meta["has_q_bias"]),
            requires_grad_mode=_infer_requires_grad_mode(mod),
            op_flags=int(OpFlag.BOLTZGEN_MINIFORMER),
        ).with_fingerprint()
        return _CandidateSpec(
            path="",
            mod=mod,
            arch=arch,
            detector="plugin:boltzgen_ops",
            extractor=_detach_extractor(lambda m: {"layers": _boltzgen_plugin._extract_boltzgen_miniformer_spec_and_layers(m)[1]}),
            arg_style="bg_miniformer" if has_single else "bg_miniformer_noseq",
            is_stack=True,
        )

    # First screen for double-gated BoltzGen transitions BEFORE any plugin tries to match!
    dg_reason = _check_double_gated_in_module(mod)
    if dg_reason:
        return _build_generic_descriptor(mod)

    blk0 = _unwrap_ckpt_block(layers[0])
    has_of3_marker = (
        _mro_has_module_prefix(mod, "openfold3.")
        or any(
            hasattr(t, a)
            for t in (mod, blk0)
            for a in ("_end_bias_no_transpose", "end_attn_transpose_bias", "openfold3_version")
        )
    )

    # 1. OpenFold3 (explicit marker or namespace — preserves END_NO_T vs OpenBind-0!).
    if has_of3_marker:
        of3_spec = _of3_plugin.detect_openfold3_module(mod)
        if of3_spec is not None:
            return _spec_from_openfold3(mod, of3_spec)

    # 2. BoltzGen (explicit namespace / MRO).
    if _mro_has_module_prefix(mod, "boltzgen."):
        if (
            _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._OPM_ATTRS) is not None
            and _boltz2_plugin._get_blk_sub(blk0, _boltz2_plugin._PWA_ATTRS) is not None
        ):
            return _build_generic_descriptor(mod, dialect_hint="boltzgen")
        ok, bg_reason = _boltzgen_plugin.check_boltzgen_compatibility(mod)
        if ok:
            bg_spec = _boltzgen_plugin.detect_boltzgen_module(mod)
            if bg_spec is not None:
                return _spec_from_boltzgen(mod, bg_spec)
        cand = _build_generic_descriptor(mod, dialect_hint="boltzgen")
        if cand is not None:
            if (
                cand.arch.family in ("diffusion_transformer", "atom_transformer", "atom_swa_transformer")
                and not cand.pre_reject_reason
            ):
                return cand
            return _CandidateSpec(
                path="",
                mod=mod,
                arch=cand.arch,
                detector="plugin:boltzgen",
                pre_reject_reason=bg_reason if not ok else cand.pre_reject_reason,
            )
        return None

    # 3. Boltz-2 / protein-hunter boltz_ph (namespace / MRO).
    if _mro_has_module_prefix(mod, "boltz."):
        b2_spec = _boltz2_plugin.detect_boltz2_module(mod)
        if b2_spec is not None:
            return _spec_from_boltz2(mod, b2_spec)

    # 4. Protenix v1 / v2 (namespace / MRO).
    if _mro_has_module_prefix(mod, "protenix."):
        px_spec = _protenix_plugin.detect_protenix_module(mod)
        if px_spec is not None:
            return _spec_from_protenix(mod, px_spec)
        # Fall through to generic structural recognizer so C_z=256 hidden_scale_up=False
        # gets captured with exact geometry and cleanly rejected in Stage 2!
        return _build_generic_descriptor(mod, dialect_hint="protenix")

    # 5. OpenDDE (unknown/forked repo — handled by generic structural recognizer!).
    if _mro_has_module_prefix(mod, "opendde."):
        gd = _build_generic_descriptor(mod, dialect_hint="opendde")
        if gd is not None:
            return gd
        atom_spec = detect_unified_atom_transformer(mod)
        if atom_spec is not None:
            return _build_atom_candidate_from_spec(mod, atom_spec)
        return None

    # 6. ESMFold2 pair-only C_z=256 trunk.
    esm_spec = _esmfold2_plugin.detect_esmfold2_module(mod)
    if esm_spec is not None:
        return _spec_from_esmfold2(mod, esm_spec)

    # 7. Namespace-agnostic plugin reuse (unknown/custom forks matching canonical layouts).
    b2_spec = _boltz2_plugin.detect_boltz2_module(mod)
    if b2_spec is not None:
        return _spec_from_boltz2(mod, b2_spec)

    px_spec = _protenix_plugin.detect_protenix_module(mod)
    if px_spec is not None:
        return _spec_from_protenix(mod, px_spec)

    # 8. Generic structural parameter-shape fallback + Wave 11 unified diffusion/atom adapters.
    cand = _build_generic_descriptor(mod)
    if cand is not None:
        return cand
    atom_spec = detect_unified_atom_transformer(mod)
    if atom_spec is not None:
        return _build_atom_candidate_from_spec(mod, atom_spec)
    diff_spec = detect_unified_diffusion_transformer(mod)
    if diff_spec is not None:
        return _build_diffusion_candidate_from_spec(mod, diff_spec)
    return None


def _has_nonempty_adapters(mod: Any) -> bool:
    """Return True if *mod* carries non-empty ``self.adapters`` (e.g. Mol-1 width adapters)."""
    adapters = getattr(mod, "adapters", None)
    if adapters is None:
        return False
    try:
        return bool(adapters)
    except RuntimeError:
        return True


def _discover_bottom_up(model: nn.Module) -> list[_CandidateSpec]:
    """Walk ``model.named_modules()`` bottom-up, claiming matched subtrees."""
    entries = list(model.named_modules())
    # Deepest paths first (post-order bottom-up), preserving declaration order on ties.
    entries.sort(key=lambda item: (item[0].count(".") + (1 if item[0] else 0)), reverse=True)
    claimed: set[int] = set()
    found: list[_CandidateSpec] = []
    for path, mod in entries:
        if id(mod) in claimed:
            continue
        # Inspect root standalone non-stack modules or Wave 11 Biohub ESMFold2 / AtomTransformer wrappers.
        has_parallel_ef2 = (
            isinstance(getattr(mod, "attn_blocks", None), nn.ModuleList)
            and isinstance(getattr(mod, "transition_blocks", None), nn.ModuleList)
        )
        has_inner_dt = isinstance(getattr(mod, "diffusion_transformer", None), nn.Module)
        if _get_candidate_layers(mod) is None and not has_parallel_ef2 and not has_inner_dt and path != "":
            continue
        cand = _classify_module(mod)
        if cand is None:
            continue
        pre_rej = cand.pre_reject_reason or (
            "module_has_adapters" if _has_nonempty_adapters(cand.mod) else ""
        )
        cand = _CandidateSpec(
            path=path,
            mod=cand.mod,
            arch=cand.arch,
            detector=cand.detector,
            extractor=cand.extractor,
            arg_style=cand.arg_style,
            pre_reject_reason=pre_rej,
            is_stack=cand.is_stack,
            resolve_source=cand.resolve_source,
        )
        found.append(cand)
        for sub in mod.modules():
            claimed.add(id(sub))
    return found


# ---------------------------------------------------------------------------
# Stage 2: Bounded 1-block meta/FX semantic verification & rejection rules
# ---------------------------------------------------------------------------


def _stage2_verify_candidate(
    cand: _CandidateSpec,
    *,
    enable_frozen_bwd: bool,
    allow_fp8: bool,
    prec_flags: int,
) -> ConvertedModuleDescriptor:
    t0 = time.perf_counter()
    mod = cand.mod
    arch = cand.arch
    mod_type = f"{type(mod).__module__}.{type(mod).__qualname__}"

    def _finish(eligible: bool, status: str, reason: str, verified: bool = True) -> ConvertedModuleDescriptor:
        ms = (time.perf_counter() - t0) * 1000.0
        return ConvertedModuleDescriptor(
            path=cand.path,
            module_type=mod_type,
            arch=arch,
            eligible=eligible,
            status=status,
            reason=reason,
            detector=cand.detector,
            meta_fx_verified=verified,
            meta_fx_ms=round(ms, 4),
            resolve_source=cand.resolve_source,
        )

    # Pre-rejected topology (e.g., incomplete/renamed double-gated mocks, Miniformer mocks, Diffusion, ESMC).
    if cand.pre_reject_reason:
        return _finish(False, "rejected", cand.pre_reject_reason, verified=True)
    if _has_nonempty_adapters(mod):
        return _finish(False, "rejected", "module_has_adapters", verified=True)

    # Exact BoltzGen W5-BOLTZGEN-OPS & Wave 11 AtomTransformer stacks bypass standard Pairformer checks.
    if arch.family in (
        "bg_cond_trans",
        "bg_mini_trimul",
        "bg_miniformer",
        "bg_miniformer_noseq",
        "atom_transformer",
        "atom_swa_transformer",
    ):
        if _has_unrecognized_hooks(mod):
            return _finish(False, "fail_open", "unrecognized_hooks")
        if (prec_flags & int(OpFlag.FAST_MXFP8 | OpFlag.FAST_FP8_F16)) and not allow_fp8:
            return _finish(False, "rejected", "fp8_mode_requires_allow_fp8")
        grad_mode = _infer_requires_grad_mode(mod, enable_frozen_bwd=False)
        arch = ArchitectureDescriptor(**{**arch.to_dict(), "requires_grad_mode": grad_mode})
        if grad_mode == "trainable_fail_open":
            reason = "training_mode" if mod.training else "param_requires_grad"
            ms = (time.perf_counter() - t0) * 1000.0
            return ConvertedModuleDescriptor(
                path=cand.path,
                module_type=mod_type,
                arch=arch,
                eligible=False,
                status="fail_open",
                reason=reason,
                detector=cand.detector,
                meta_fx_verified=True,
                meta_fx_ms=round(ms, 4),
                resolve_source=cand.resolve_source,
            )
        ms = (time.perf_counter() - t0) * 1000.0
        return ConvertedModuleDescriptor(
            path=cand.path,
            module_type=mod_type,
            arch=arch,
            eligible=True,
            status="eligible",
            reason="ok",
            detector=cand.detector,
            meta_fx_verified=True,
            meta_fx_ms=round(ms, 4),
            resolve_source=cand.resolve_source,
        )

    # Double-gated check across all blocks (belt-and-suspenders, allowed in DiffusionTransformer).
    if arch.trans_kind == "double_gated" and arch.family != "diffusion_transformer":
        return _finish(False, "rejected", "boltzgen_double_gated_transition_unsupported")

    layers = _get_candidate_layers(mod)
    if layers is None and arch.family == "diffusion_transformer" and cand.detector == "unified_diffusion_adapter":
        layers = getattr(mod, "attn_blocks", None)
    if layers is None:
        return _finish(False, "unsupported", "missing_layers")

    # Block uniformity, post-norm, QK-norm, double-gated FX check across ALL blocks.
    uniform_err = "" if cand.detector == "unified_diffusion_adapter" else _check_uniform_blocks(layers, arch.family)
    if uniform_err:
        return _finish(False, "rejected", uniform_err)

    # Geometry / ABI compatibility checks.
    if arch.family in ("pairformer", "pairformer_noseq", "msa_module"):
        if arch.C_z not in _SUPPORTED_PAIR_CZ:
            return _finish(False, "rejected", f"unsupported_c_z_{arch.C_z}")
        if arch.C_mid not in _SUPPORTED_PAIR_CZ:
            return _finish(False, "rejected", f"unsupported_c_mid_{arch.C_mid}")
        if arch.H_tri > 0 and arch.D_tri > 0:
            hd_tri = arch.H_tri * arch.D_tri
            if hd_tri <= 0 or (hd_tri & 31) != 0 or arch.H_tri > 16 or arch.D_tri > 64:
                return _finish(False, "rejected", "h_tri_d_tri_mismatch_c_z")
    elif arch.family == "esmfold2":
        if arch.C_z not in _SUPPORTED_PAIR_CZ:
            return _finish(False, "rejected", f"unsupported_c_z_{arch.C_z}")
        if arch.C_mid not in _SUPPORTED_PAIR_CZ:
            return _finish(False, "rejected", f"unsupported_c_mid_{arch.C_mid}")
    elif arch.family == "diffusion_transformer":
        if arch.C_s not in _SUPPORTED_DIFF_CS:
            return _finish(False, "rejected", f"unsupported_c_s_{arch.C_s}")
        if arch.H_s not in _SUPPORTED_DIFF_HS:
            return _finish(False, "rejected", f"unsupported_h_s_{arch.H_s}")
        if arch.D_s not in _SUPPORTED_DIFF_DS or arch.H_s * arch.D_s != arch.C_s:
            return _finish(False, "rejected", "h_s_d_s_mismatch_c_s")
        if not (int(arch.op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS)) and arch.C_z not in _SUPPORTED_PAIR_CZ:
            return _finish(False, "rejected", f"unsupported_c_z_{arch.C_z}")

    if arch.trans_factor not in _SUPPORTED_TRANS_FACTORS:
        return _finish(False, "rejected", f"unsupported_trans_factor_{arch.trans_factor}")
    allowed_trans = ("swiglu", "relu", "double_gated") if arch.family == "diffusion_transformer" else ("swiglu", "relu")
    if arch.trans_kind not in allowed_trans:
        return _finish(False, "rejected", f"unsupported_trans_kind_{arch.trans_kind}")
    allowed_norms = ("AdaLN", "RMSNorm") if arch.family == "diffusion_transformer" else ("LN",)
    if arch.norm_kind not in allowed_norms:
        return _finish(False, "rejected", f"unsupported_norm_kind_{arch.norm_kind}")
    if arch.family == "msa_module" and arch.C_opm <= 0:
        return _finish(False, "rejected", "invalid_c_opm")

    if arch.family == "pairformer" and arch.C_s > 0 and arch.single_trans_hidden > 0:
        st_tf = _infer_single_trans_factor(arch)
        if st_tf not in _SUPPORTED_TRANS_FACTORS:
            return _finish(False, "rejected", f"unsupported_single_trans_factor_{st_tf}")
        if st_tf != arch.trans_factor:
            has_asym_kw, _ = _pack_accepts_asymmetric_single_tf()
            if not has_asym_kw:
                first_p = next(mod.parameters(), None)
                if isinstance(first_p, torch.Tensor) and first_p.is_cuda:
                    return _finish(False, "fail_open", "asymmetric_single_trans_factor_unsupported")

    # Unrecognized forward/backward hooks.
    if _has_unrecognized_hooks(mod):
        return _finish(False, "fail_open", "unrecognized_hooks")

    # Dynamic data-dependent Python control flow check.
    dyn_err = _has_dynamic_control_flow(mod)
    if dyn_err:
        return _finish(False, "fail_open", dyn_err)

    # Check FP8 opt-in flag.
    if (prec_flags & int(OpFlag.FAST_MXFP8 | OpFlag.FAST_FP8_F16)) and not allow_fp8:
        return _finish(False, "rejected", "fp8_mode_requires_allow_fp8")

    # Training / parameter gradient fail-open check (Regime 3; Diffusion is forward-only).
    eff_enable_bwd = False if arch.family == "diffusion_transformer" else enable_frozen_bwd
    grad_mode = _infer_requires_grad_mode(mod, enable_frozen_bwd=eff_enable_bwd)
    arch = ArchitectureDescriptor(**{**arch.to_dict(), "requires_grad_mode": grad_mode})
    if grad_mode == "trainable_fail_open":
        reason = "training_mode" if mod.training else "param_requires_grad"
        ms = (time.perf_counter() - t0) * 1000.0
        return ConvertedModuleDescriptor(
            path=cand.path,
            module_type=mod_type,
            arch=arch,
            eligible=False,
            status="fail_open",
            reason=reason,
            detector=cand.detector,
            meta_fx_verified=True,
            meta_fx_ms=round(ms, 4),
            resolve_source=cand.resolve_source,
        )

    if cand.extractor is None:
        return _finish(False, "unsupported", "missing_weight_extractor")

    ms = (time.perf_counter() - t0) * 1000.0
    return ConvertedModuleDescriptor(
        path=cand.path,
        module_type=mod_type,
        arch=arch,
        eligible=True,
        status="eligible",
        reason="ok",
        detector=cand.detector,
        meta_fx_verified=True,
        meta_fx_ms=round(ms, 4),
        resolve_source=cand.resolve_source,
    )


# ---------------------------------------------------------------------------
# Argument binding, dispatch, Stage 3 verification & automatic fail-open
# ---------------------------------------------------------------------------


def _is_none_or_pos_int(val: Any) -> bool:
    return val is None or (isinstance(val, int) and not isinstance(val, bool) and val > 0)


_COMMON_NOOP_PARAMS: dict[str, Any] = {
    "inplace_safe": one_of(False, True),
    "use_deepspeed_evo_attention": one_of(False, True),
    "use_lma": one_of(False, True),
    "use_cuequivariance_attention": one_of(False, True),
    "use_cuequivariance_multiplicative_update": one_of(False, True),
    "use_triton_kernel": one_of(False, True),
    "use_kernels": one_of(False, True),
    "chunk_size": _is_none_or_pos_int,
    "chunk_size_tri_attn": _is_none_or_pos_int,
    "chunk_size_tri_mul": _is_none_or_pos_int,
    "triangle_multiplicative": one_of(None, "torch", "cuequivariance", "auto", "flashpairformer"),
    "triangle_attention": one_of(None, "torch", "cuequivariance", "triattention", "auto"),
    "pairformer_transition_chunk_size": _is_none_or_pos_int,
    "pairmixer_transition_chunk_size": _is_none_or_pos_int,
    "pair_transition_chunk_size": _is_none_or_pos_int,
    "blocks_per_ckpt": any_value,
}

_COMMON_DEFAULT_ONLY_PARAMS: dict[str, Any] = {
    "_mask_trans": True,
    "return_aux": False,
    "return_dict": False,
    "return_intermediates": False,
    "output_attentions": False,
    "output_hidden_states": False,
    "use_cache": False,
    "use_flash_attn": one_of(False, None),
    "conditioning_cache": None,
    "to_keys": None,
    "model_cache": None,
    "n_queries": None,
    "n_keys": None,
    "multiplicity": 1,
    "extra_attn_bias": None,
    "pair_bias_scales": None,
    "attn_bias": None,
    "recycle_index": None,
}

_CALL_CONTRACTS: dict[str, CallContract] = {
    "protenix_pf": CallContract(
        name="torch.convert.protenix_pf",
        accepted_params={
            "s": ("s", "s_in"),
            "z": ("z", "z_in"),
            "pair_mask": ("pair_mask", "pm"),
            "seq_mask": ("seq_mask", "sm", "mask"),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "boltz2_pf": CallContract(
        name="torch.convert.boltz2_pf",
        accepted_params={
            "s": ("s", "s_in"),
            "z": ("z", "z_in"),
            "seq_mask": ("mask", "seq_mask", "sm"),
            "pair_mask": ("pair_mask", "pm"),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "openfold3": CallContract(
        name="torch.convert.openfold3",
        accepted_params={
            "s": ("si", "s"),
            "z": ("zij", "z"),
            "seq_mask": ("si_mask", "single_mask", "seq_mask", "mask"),
            "pair_mask": ("zij_mask", "pair_mask"),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "pair_only": CallContract(
        name="torch.convert.pair_only",
        accepted_params={
            "s": ("s",),
            "z": ("z", "z_in", "pair", "pair_feats"),
            "pair_mask": ("pair_mask", "pair_attention_mask", "mask", "pm"),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "esmfold2": CallContract(
        name="torch.convert.esmfold2",
        accepted_params={
            "z": ("z", "z_in", "pair", "pair_feats", "pair_states"),
            "pair_mask": ("pair_mask", "pair_attention_mask", "mask", "pm"),
            "recycles": ("no_recycles", "num_recycles"),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "boltz2_msa": CallContract(
        name="torch.convert.boltz2_msa",
        accepted_params={
            "z": ("z", "z_in"),
            "m": ("m", "m_in"),
            "msa_mask": ("msa_mask",),
            "pair_mask": ("pair_mask",),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "protenix_msa": CallContract(
        name="torch.convert.protenix_msa",
        accepted_params={
            "m": ("m", "m_in"),
            "z": ("z", "z_in"),
            "msa_mask": ("msa_mask",),
            "pair_mask": ("pair_mask",),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "opendde_msa": CallContract(
        name="torch.convert.opendde_msa",
        accepted_params={
            "input_feature_dict": ("input_feature_dict",),
            "z": ("z", "z_in"),
            "s_inputs": ("s_inputs",),
            "pair_mask": ("pair_mask",),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
    "diffusion": CallContract(
        name="torch.convert.diffusion",
        accepted_params={
            "a": ("a", "x"),
            "s_cond": ("s", "s_cond", "c", "cond"),
            "z_bias": ("z", "bias", "z_bias", "pair_bias", "z_bias_in", "attention_biases"),
            "seq_mask": ("mask", "seq_mask", "attention_mask"),
            "extra_attn_bias": ("extra_attn_bias", "structural_pair_attn_bias"),
            "beta": ("beta",),
        },
        noop_params={
            **_COMMON_NOOP_PARAMS,
            "use_kernels": one_of(False, True, None),
            "enable_efficient_fusion": any_value,
            "n_queries": one_of(None),
            "n_keys": one_of(None),
            "num_diffusion_samples": lambda v: (
                v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 1)
            ),
        },
        default_only_params={
            k: v
            for k, v in _COMMON_DEFAULT_ONLY_PARAMS.items()
            if k != "extra_attn_bias"
        }
        | {"pair_mask": None},
    ),
    "atom_transformer": CallContract(
        name="torch.convert.atom_transformer",
        accepted_params={
            "a": ("a", "q", "x", "q_l"),
            "s_cond": ("s", "s_cond", "c", "cond", "c_l"),
            "pair_bias": ("p", "z", "bias", "pair_bias", "p_lm"),
            "atom_mask": ("mask", "atom_mask"),
        },
        noop_params={
            **_COMMON_NOOP_PARAMS,
            "to_keys": any_value,
            "model_cache": any_value,
            "multiplicity": any_value,
            "enable_efficient_fusion": any_value,
            "use_memory_efficient_kernel": one_of(False, True, None),
            "use_triton": one_of(False, True, None),
            "use_trifast": one_of(False, True, None),
            "use_cuequivariance_attention": one_of(False, True, None),
            "triangle_attention": one_of("torch", "cuequivariance", "triattention", None),
            "n_queries": one_of(None, 32),
            "n_keys": one_of(None, 128),
            "n_query": one_of(None, 32),
            "n_key": one_of(None, 128),
        },
        default_only_params={
            **_COMMON_DEFAULT_ONLY_PARAMS,
            "pair_mask": None,
            "extra_attn_bias": None,
        },
    ),
    "atom_swa_transformer": CallContract(
        name="torch.convert.atom_swa_transformer",
        accepted_params={
            "a": ("a", "x"),
            "mod_6way": ("mod_6way", "c", "s_cond", "cond"),
            "rope_cos": ("rope_cos", "cos"),
            "rope_sin": ("rope_sin", "sin"),
            "atom_mask": ("mask", "atom_mask"),
        },
        noop_params=_COMMON_NOOP_PARAMS,
        default_only_params=_COMMON_DEFAULT_ONLY_PARAMS,
    ),
}


class _SigProxy:
    __slots__ = ("__signature__",)

    def __init__(self, sig: inspect.Signature) -> None:
        self.__signature__ = sig

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("_SigProxy is for inspect.signature only")


def _detect_arch_id_for_device(device: torch.device) -> int | None:
    try:
        return detect_cuda_arch_id(device)
    except TypeError:
        return detect_cuda_arch_id()


def _build_orig_call_spec(
    sig: inspect.Signature,
    contract: CallContract,
    orig_args: tuple[Any, ...],
    orig_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Capture a tensor-free plan to replay the exact user call with substituted inputs."""
    alias_map = contract._alias_to_canonical
    pos_param_names = [
        p.name
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    args_plan: list[tuple[str, Any]] = []
    for idx, val in enumerate(orig_args):
        pname = pos_param_names[idx] if idx < len(pos_param_names) else None
        if pname is not None and pname in alias_map and alias_map[pname] != "recycles":
            args_plan.append(("canon", alias_map[pname]))
        elif isinstance(val, torch.Tensor):
            return {"valid": False}
        else:
            args_plan.append(("literal", val))
    kwargs_plan: list[tuple[str, tuple[str, Any]]] = []
    for k, val in orig_kwargs.items():
        if k in alias_map and alias_map[k] != "recycles":
            kwargs_plan.append((k, ("canon", alias_map[k])))
        elif isinstance(val, torch.Tensor):
            return {"valid": False}
        else:
            kwargs_plan.append((k, ("literal", val)))
    return {
        "valid": True,
        "args_plan": tuple(args_plan),
        "kwargs_plan": tuple(kwargs_plan),
    }


def _rebuild_orig_call(v_inputs: Mapping[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    spec = v_inputs.get("_orig_call_spec")
    if not isinstance(spec, dict) or not spec.get("valid", False):
        return None
    call_args = tuple(
        v_inputs.get(payload) if kind_tag == "canon" else payload
        for kind_tag, payload in spec["args_plan"]
    )
    call_kwargs = {
        k: (v_inputs.get(payload) if kind_tag == "canon" else payload)
        for k, (kind_tag, payload) in spec["kwargs_plan"]
    }
    return call_args, call_kwargs


def _input_dtype_key(kind: str, inputs: Mapping[str, Any]) -> tuple[torch.dtype | bool, ...]:
    if kind == "diffusion":
        return (inputs["a"].dtype, inputs["s_cond"].dtype, inputs["z_bias"].dtype)
    if kind == "atom_transformer":
        return (inputs["a"].dtype, inputs["s_cond"].dtype, inputs["pair_bias"].dtype)
    if kind == "atom_swa_transformer":
        return (inputs["a"].dtype, inputs["mod_6way"].dtype)
    if kind == "pairformer":
        return (inputs["s"].dtype, inputs["z"].dtype)
    if kind in ("pair_only", "esmfold2"):
        return (inputs["z"].dtype,)
    return (inputs["m"].dtype, inputs["z"].dtype, bool(inputs.get("return_z_first", False)))


def _semantic_call_sig(
    kind: str,
    inputs: Mapping[str, Any],
    orig_args: tuple[Any, ...],
    orig_kwargs: Mapping[str, Any],
) -> tuple[Any, ...]:
    dt_key = tuple(str(x) for x in _input_dtype_key(kind, inputs))
    opt_masks: list[tuple[str, str | None, int]] = []
    for mk in ("seq_mask", "pair_mask", "msa_mask"):
        mv = inputs.get(mk)
        if isinstance(mv, torch.Tensor):
            opt_masks.append((mk, str(mv.dtype), int(mv.ndim)))
        else:
            opt_masks.append((mk, None, -1))
    n_passes = int(inputs.get("_n_passes", 1))
    kw_names = tuple(sorted(str(k) for k in orig_kwargs.keys()))
    non_tensor_kw = tuple(
        sorted(
            (
                str(k),
                type(v).__name__,
                str(v) if isinstance(v, (bool, int, float, str, type(None))) else "<obj>",
            )
            for k, v in orig_kwargs.items()
            if not isinstance(v, torch.Tensor)
        )
    )
    return (dt_key, tuple(opt_masks), n_passes, len(orig_args), kw_names, non_tensor_kw)


def _promote_pair_only_mask(pm_raw: torch.Tensor, z: torch.Tensor, *, target_dtype: torch.dtype) -> torch.Tensor:
    if (
        (pm_raw.ndim == z.ndim - 2 and tuple(pm_raw.shape) == tuple(z.shape[:-2]))
        or (pm_raw.ndim == 1 and z.ndim == 4 and int(pm_raw.shape[0]) == int(z.shape[-2]))
    ):
        rm_f = pm_raw.to(dtype=target_dtype) if pm_raw.dtype == torch.bool else pm_raw
        pm = rm_f.unsqueeze(-1) * rm_f.unsqueeze(-2)
        if pm_raw.ndim == 1 and z.ndim == 4:
            # Keep promoted shared 1D masks as 3D [1, L, L] so repeated promotion is idempotent even when B == L.
            pm = pm.unsqueeze(0)
        _preserve_mask_tag(pm_raw, pm)
        return pm
    if pm_raw.dtype == torch.bool:
        pm = pm_raw.to(dtype=target_dtype)
        _preserve_mask_tag(pm_raw, pm)
        return pm
    return pm_raw


def _resolve_esmfold2_recycles(
    cur_mod: nn.Module,
    orig_sig: inspect.Signature | None,
    raw_rec: Any,
) -> tuple[bool, int]:
    has_rec_param = orig_sig is not None and (
        "no_recycles" in orig_sig.parameters or "num_recycles" in orig_sig.parameters
    )
    if raw_rec is None:
        if has_rec_param:
            cfg = getattr(cur_mod, "config", None)
            max_rec = getattr(cfg, "max_recycles", None)
            if isinstance(max_rec, int) and not isinstance(max_rec, bool) and max_rec >= 0:
                return True, max_rec + 1
        return True, 1
    if isinstance(raw_rec, int) and not isinstance(raw_rec, bool) and raw_rec >= 0:
        return True, raw_rec + 1
    return False, 1


def _bind_sig(sig: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | None:
    if sig is None:
        return None
    try:
        return dict(sig.bind_partial(*args, **kwargs).arguments)
    except TypeError:
        return None


_PROTENIX_PF_EXTRA_BIAS_CONTRACT = CallContract(
    name="torch.convert.protenix_pf_extra_bias",
    accepted_params={
        "s": ("s", "s_in"),
        "z": ("z", "z_in"),
        "pair_mask": ("pair_mask", "pm"),
        "seq_mask": ("seq_mask", "sm", "mask"),
        "extra_attn_bias": ("extra_attn_bias",),
    },
    noop_params=_COMMON_NOOP_PARAMS,
    default_only_params={
        k: v for k, v in _COMMON_DEFAULT_ONLY_PARAMS.items() if k != "extra_attn_bias"
    },
)


def _pairformer_extra_attn_bias_kwarg() -> str | None:
    """Return the ``pairformer_fwd`` kwarg name accepting ``extra_single_attn_bias`` if wired."""
    try:
        schemas = torch._C._jit_get_schemas_for_operator("ariax_formers::pairformer_fwd")
    except Exception:
        schemas = ()
    for sch in schemas:
        arg_names = {a.name for a in sch.arguments}
        if "extra_single_attn_bias" in arg_names:
            return "extra_single_attn_bias"
        if "extra_attn_bias" in arg_names:
            return "extra_attn_bias"
    return None


def _parse_call_inputs(
    arg_style: str,
    orig_sig: inspect.Signature | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Strictly bind ``(args, kwargs)`` via :class:`CallContract` or return ``None``."""
    extra_bias_kw = (
        _pairformer_extra_attn_bias_kwarg() if arg_style == "protenix_pf" else None
    )
    contract = (
        _PROTENIX_PF_EXTRA_BIAS_CONTRACT
        if extra_bias_kw is not None
        else _CALL_CONTRACTS.get(arg_style)
    )
    if contract is None or orig_sig is None:
        return None
    bound_c = bind_strict(_SigProxy(orig_sig), None, args, kwargs, contract=contract)
    if bound_c is None:
        return None
    vals = bound_c.values
    call_spec = _build_orig_call_spec(orig_sig, contract, args, kwargs)
    if not call_spec.get("valid", False):
        return None

    if arg_style in ("protenix_pf", "boltz2_pf", "openfold3"):
        s = vals.get("s")
        z = vals.get("z")
        sm = vals.get("seq_mask")
        pm = vals.get("pair_mask")
        eb = vals.get("extra_attn_bias")
        if not (isinstance(s, torch.Tensor) and isinstance(z, torch.Tensor)):
            return None
        if (pm is not None and not isinstance(pm, torch.Tensor)) or (sm is not None and not isinstance(sm, torch.Tensor)):
            return None
        if eb is not None:
            if not isinstance(eb, torch.Tensor) or eb.ndim not in (2, 3):
                return None
            if eb.dtype == torch.float16 or eb.device != z.device:
                return None
            l_seq = int(z.shape[-2])
            if eb.ndim == 2 and tuple(int(d) for d in eb.shape) != (l_seq, l_seq):
                return None
            if eb.ndim == 3 and tuple(int(d) for d in eb.shape) not in (
                (1, l_seq, l_seq),
                (int(s.shape[0]), l_seq, l_seq) if s.ndim == 3 else (1, l_seq, l_seq),
            ):
                return None
        out_pf: dict[str, Any] = {
            "s": s,
            "z": z,
            "seq_mask": sm,
            "pair_mask": pm,
            "_orig_call_spec": call_spec,
        }
        if eb is not None:
            out_pf["extra_attn_bias"] = eb
        return "pairformer", out_pf

    if arg_style in ("pair_only", "esmfold2"):
        if arg_style == "pair_only" and vals.get("s") is not None:
            return None
        z = vals.get("z")
        pm = vals.get("pair_mask")
        if not isinstance(z, torch.Tensor):
            return None
        if pm is not None and not isinstance(pm, torch.Tensor):
            return None
        out_po: dict[str, Any] = {
            "z": z,
            "pair_mask": pm,
            "_orig_call_spec": call_spec,
        }
        if arg_style == "pair_only" and "s" in vals:
            out_po["return_none_s_tuple"] = True
        if arg_style == "esmfold2":
            raw_rec = vals.get("recycles")
            if raw_rec is not None and (
                isinstance(raw_rec, bool) or not isinstance(raw_rec, int) or raw_rec < 0
            ):
                return None
            out_po["_recycles_raw"] = raw_rec
        return arg_style, out_po

    if arg_style == "opendde_msa":
        feat_dict = vals.get("input_feature_dict")
        z = vals.get("z")
        s_inputs = vals.get("s_inputs")
        pm = vals.get("pair_mask")
        if not isinstance(feat_dict, Mapping) or not isinstance(z, torch.Tensor) or not isinstance(s_inputs, torch.Tensor):
            return None
        if pm is not None and not isinstance(pm, torch.Tensor):
            return None
        # OpenDDE MSABlock calls outer_product_mean_msa(m) with mask=None (all-valid MSA rows).
        return "msa_module", {
            "input_feature_dict": feat_dict,
            "z": z,
            "s_inputs": s_inputs,
            "msa_mask": None,
            "pair_mask": pm,
            "return_z_only": True,
            "is_opendde_dict_msa": True,
            "_orig_call_spec": call_spec,
        }

    if arg_style in ("boltz2_msa", "protenix_msa"):
        z = vals.get("z")
        m = vals.get("m")
        mm = vals.get("msa_mask")
        pm = vals.get("pair_mask")
        if not (isinstance(z, torch.Tensor) and isinstance(m, torch.Tensor)):
            return None
        if (mm is not None and not isinstance(mm, torch.Tensor)) or (pm is not None and not isinstance(pm, torch.Tensor)):
            return None
        return "msa_module", {
            "m": m,
            "z": z,
            "msa_mask": mm,
            "pair_mask": pm,
            "return_z_first": arg_style == "boltz2_msa",
            "_orig_call_spec": call_spec,
        }

    if arg_style == "diffusion":
        a = vals.get("a")
        s_cond = vals.get("s_cond")
        z_bias = vals.get("z_bias")
        sm = vals.get("seq_mask")
        eb = vals.get("extra_attn_bias")
        if isinstance(z_bias, (list, tuple)) and z_bias and all(isinstance(t, torch.Tensor) for t in z_bias):
            z_bias = torch.cat(list(z_bias), dim=0)
        if not (isinstance(a, torch.Tensor) and isinstance(s_cond, torch.Tensor) and isinstance(z_bias, torch.Tensor)):
            return None
        if sm is not None and not isinstance(sm, torch.Tensor):
            return None
        if a.ndim != 3:
            return None
        bsz, seq_len, c_s = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
        if bsz < 1 or bsz > 64 or seq_len <= 0 or c_s <= 0:
            return None
        beta_in = vals.get("beta")
        if beta_in is not None and not _esmfold2_plugin._is_zero_ef2_beta(beta_in):
            return None
        nds_in = bound_c.noop_values.get("num_diffusion_samples")
        if nds_in is not None and bsz % nds_in != 0:
            return None
        if eb is not None:
            if (
                not isinstance(eb, torch.Tensor)
                or eb.dtype == torch.float16
                or eb.device != z_bias.device
                or eb.ndim not in (2, 3, 4)
                or tuple(int(d) for d in eb.shape[-2:]) != (seq_len, seq_len)
            ):
                return None
        # Wave 11: allow asymmetric s_cond width (C_s_cond != C_s); exact match checked against arch.C_s_cond.
        if s_cond.ndim == 2:
            if int(s_cond.shape[0]) != seq_len or int(s_cond.shape[1]) <= 0:
                return None
        elif s_cond.ndim == 3:
            if int(s_cond.shape[0]) not in (1, bsz) or int(s_cond.shape[1]) != seq_len or int(s_cond.shape[2]) <= 0:
                return None
        else:
            return None
        if sm is not None:
            if sm.ndim == 1:
                if int(sm.shape[0]) != seq_len:
                    return None
            elif sm.ndim == 2:
                if int(sm.shape[0]) != 1 or int(sm.shape[1]) != seq_len:
                    return None
            else:
                return None
        eff_fusion = bool(kwargs.get("enable_efficient_fusion", False))
        if not eff_fusion and "enable_efficient_fusion" not in kwargs:
            p_ef = orig_sig.parameters.get("enable_efficient_fusion")
            if p_ef is not None and p_ef.default is not inspect.Parameter.empty:
                eff_fusion = bool(p_ef.default)
        out_diff: dict[str, Any] = {
            "a": a,
            "s_cond": s_cond,
            "z_bias": z_bias,
            "seq_mask": sm,
            "_orig_call_spec": call_spec,
        }
        if eb is not None:
            out_diff["extra_attn_bias"] = eb
        if "beta" in vals and beta_in is not None:
            out_diff["beta"] = beta_in
        if eff_fusion:
            out_diff["_enable_efficient_fusion"] = True
        if nds_in is not None:
            out_diff["_num_diffusion_samples"] = nds_in
        return "diffusion", out_diff

    if arg_style == "atom_transformer":
        a = vals.get("a")
        s_cond = vals.get("s_cond")
        pair_bias = vals.get("pair_bias")
        am = vals.get("atom_mask")
        if not (isinstance(a, torch.Tensor) and isinstance(s_cond, torch.Tensor) and isinstance(pair_bias, torch.Tensor)):
            return None
        if am is not None and not isinstance(am, torch.Tensor):
            return None
        if a.ndim not in (2, 3):
            return None
        return "atom_transformer", {
            "a": a,
            "s_cond": s_cond,
            "pair_bias": pair_bias,
            "atom_mask": am,
            "_orig_call_spec": call_spec,
        }

    if arg_style == "atom_swa_transformer":
        a = vals.get("a")
        mod_6way = vals.get("mod_6way")
        rc = vals.get("rope_cos")
        rs = vals.get("rope_sin")
        am = vals.get("atom_mask")
        if not (isinstance(a, torch.Tensor) and isinstance(mod_6way, torch.Tensor)):
            return None
        if a.ndim != 3:
            return None
        return "atom_swa_transformer", {
            "a": a,
            "mod_6way": mod_6way,
            "rope_cos": rc,
            "rope_sin": rs,
            "atom_mask": am,
            "_orig_call_spec": call_spec,
        }

    return None


def _supported_batch_and_masks_for_call(
    kind: str,
    z: torch.Tensor,
    *,
    s: torch.Tensor | None = None,
    m: torch.Tensor | None = None,
    seq_mask: torch.Tensor | None = None,
    pair_mask: torch.Tensor | None = None,
    msa_mask: torch.Tensor | None = None,
) -> bool:
    if (
        z.device.type in ("cuda", "mps", "cpu")
        and kind in ("pairformer", "pair_only", "esmfold2")
        and z.ndim == 4
        and 1 < int(z.shape[0]) <= 64
    ):
        bsz = int(z.shape[0])
        seq_len = int(z.shape[-2])
        if seq_len <= 0 or int(z.shape[-3]) != seq_len:
            return False
        if s is not None and (s.ndim != 3 or int(s.shape[0]) != bsz or int(s.shape[-2]) != seq_len):
            return False
        if m is not None or msa_mask is not None:
            return False
        if seq_mask is not None and (
            seq_mask.ndim not in (1, 2)
            or (seq_mask.ndim == 2 and int(seq_mask.shape[0]) not in (1, bsz))
            or int(seq_mask.shape[-1]) != seq_len
        ):
            return False
        if pair_mask is not None and (
            pair_mask.ndim not in (2, 3)
            or (pair_mask.ndim == 3 and int(pair_mask.shape[0]) not in (1, bsz))
            or int(pair_mask.shape[-2]) != seq_len
            or int(pair_mask.shape[-1]) != seq_len
        ):
            return False
        return True
    return _boltz2_plugin._supported_batch_and_masks(
        z, s=s, m=m, seq_mask=seq_mask, pair_mask=pair_mask, msa_mask=msa_mask
    )


def _resolve_call_mask_flags_and_class(
    kind: str,
    inputs: Mapping[str, Any],
) -> tuple[int, str]:
    """Classify *inputs* mask provenance matching ``_run_native_dispatch`` semantics."""
    if kind == "diffusion":
        # Capture-safe (CMDBUF=1): zero .item() scans or host syncs during CUDA-graph capture.
        sm_raw = inputs.get("seq_mask")
        if sm_raw is None:
            return int(OpFlag.MASK_ALL_VALID), "all_valid"
        sk = _boltz2_plugin._classify_single_mask_all_valid(sm_raw)
        if sk == "all_valid":
            return int(OpFlag.MASK_ALL_VALID), "all_valid"
        return 0, "seq_masked"
    if kind in ("atom_transformer", "atom_swa_transformer"):
        am_raw = inputs.get("atom_mask")
        return (int(OpFlag.MASK_ALL_VALID), "all_valid") if am_raw is None else (0, "atom_masked")
    z: torch.Tensor = inputs["z"]
    if kind == "pairformer":
        sm_raw = inputs.get("seq_mask")
        pm_raw = inputs.get("pair_mask")
        return _boltz2_plugin._resolve_op_mask_flags_and_class(
            pair_mask=pm_raw,
            seq_mask=sm_raw,
            pair_mask_was_none=(pm_raw is None),
            seq_mask_was_none=(sm_raw is None),
            has_seq_mask=True,
            allow_uncached_inference_scan=True,
        )
    if kind in ("pair_only", "esmfold2"):
        pm_raw = inputs.get("pair_mask")
        if pm_raw is None:
            return _boltz2_plugin._resolve_op_mask_flags_and_class(
                pair_mask=None,
                pair_mask_was_none=True,
                has_seq_mask=False,
                allow_separable_padded=False,
            )
        if pm_raw.ndim == z.ndim - 2 and tuple(pm_raw.shape) == tuple(z.shape[:-2]):
            # 1D/2D sequence mask promoted to outer-product pair_mask; pair_only_fwd has no seq_mask.
            if z.device.type == "mps":
                pm_prom = _promote_pair_only_mask(pm_raw, z, target_dtype=z.dtype)
                return _boltz2_plugin._resolve_op_mask_flags_and_class(
                    pair_mask=pm_prom,
                    pair_mask_was_none=False,
                    has_seq_mask=False,
                    allow_separable_padded=False,
                    allow_uncached_inference_scan=True,
                )
            sk = _boltz2_plugin._classify_single_mask_all_valid(pm_raw)
            if sk is None:
                sk = _boltz2_plugin._scan_single_mask_uncached(pm_raw)
            if sk == "all_valid":
                return int(OpFlag.MASK_ALL_VALID), "all_valid"
            return 0, ("unknown" if sk is None else "non_separable")
        return _boltz2_plugin._resolve_op_mask_flags_and_class(
            pair_mask=pm_raw,
            pair_mask_was_none=False,
            has_seq_mask=False,
            allow_separable_padded=False,
            allow_uncached_inference_scan=True,
        )
    mm_raw = inputs.get("msa_mask")
    pm_raw = inputs.get("pair_mask")
    return _boltz2_plugin._resolve_op_mask_flags_and_class(
        pair_mask=pm_raw,
        msa_mask=mm_raw,
        pair_mask_was_none=(pm_raw is None),
        msa_mask_was_none=(mm_raw is None),
        has_msa_mask=True,
        allow_separable_padded=False,
        allow_uncached_inference_scan=True,
    )


def _diff_scond_bcast_eligible(arch: ArchitectureDescriptor, slab_flags: int) -> bool:
    """Exact mirror of native ``DIFF_SCOND_BROADCAST_B`` checks in ``pairformer_engine.cpp``."""
    precomp_bias = bool(slab_flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    has_go_bias = bool(slab_flags & int(OpFlag.SINGLE_GO_BIAS))
    return (
        bool(slab_flags & int(OpFlag.SINGLE_ADALN))
        and not has_go_bias
        and bool(slab_flags & int(OpFlag.TRANS_SWIGLU))
        and not bool(slab_flags & int(OpFlag.SINGLE_TRANS_FP32))
        and (int(arch.C_s) & 7) == 0
        and (int(arch.single_trans_hidden) & 7) == 0
        and (
            precomp_bias
            or (
                bool(slab_flags & int(OpFlag.COMP_HBM_STORAGE))
                and not has_go_bias
                and int(arch.C_z) > 0
            )
        )
    )


def _diff_dispatch_meta(
    arch: ArchitectureDescriptor,
    slab_flags: int,
    inputs: Mapping[str, Any],
    *,
    mask_flags: int = 0,
) -> tuple[int, str, str, bool]:
    """Return ``(call_flags, bias_layout, scond_mode, use_scond_bcast)`` for diffusion."""
    a_t: torch.Tensor = inputs["a"]
    s_t: torch.Tensor = inputs["s_cond"]
    z_t: torch.Tensor = inputs["z_bias"]
    bsz = int(a_t.shape[0])
    precomp_bias = bool(slab_flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    call_flags = (int(slab_flags) & ~int(OpFlag.DIFF_SCOND_BROADCAST_B)) | int(mask_flags)
    if precomp_bias:
        seq_len = int(a_t.shape[1])
        packed_dim = int(arch.n_blocks) * int(arch.H_s)
        if (
            (z_t.ndim == 4 and int(z_t.shape[0]) == 1 and int(z_t.shape[1]) == seq_len and int(z_t.shape[2]) == seq_len and int(z_t.shape[3]) == packed_dim)
            or (z_t.ndim == 3 and int(z_t.shape[0]) == seq_len and int(z_t.shape[1]) == seq_len and int(z_t.shape[2]) == packed_dim)
        ):
            bias_layout = "packed_channels_last"
            call_flags |= int(OpFlag.SINGLE_PER_BLOCK_BIAS)
        elif z_t.ndim == 3:
            bias_layout = "shared_bias_3d"
        elif z_t.ndim == 4 and int(z_t.shape[0]) == 1 and int(z_t.shape[1]) == int(arch.H_s):
            bias_layout = "shared_bias_4d"
        else:
            bias_layout = "per_block_bias"
            call_flags |= int(OpFlag.SINGLE_PER_BLOCK_BIAS)
    else:
        bias_layout = "live_z_3d" if z_t.ndim == 3 else ("live_z_4d" if z_t.ndim == 4 else f"live_z_{z_t.ndim}d")

    if s_t.ndim == 2:
        scond_mode = "scond_2d"
        scond_is_bcast = bsz > 1
    elif s_t.ndim == 3 and int(s_t.shape[0]) == 1 and bsz > 1:
        scond_mode = "scond_b1_bcast"
        scond_is_bcast = True
    else:
        scond_mode = "scond_full"
        scond_is_bcast = False

    use_scond_bcast = bool(scond_is_bcast and _diff_scond_bcast_eligible(arch, slab_flags))
    if use_scond_bcast:
        call_flags |= int(OpFlag.DIFF_SCOND_BROADCAST_B)
    return call_flags, bias_layout, scond_mode, use_scond_bcast


def _shape_regime(
    kind: str,
    inputs: Mapping[str, Any],
    *,
    mask_class: str = "unknown",
    arch: ArchitectureDescriptor | None = None,
    slab_op_flags: int = 0,
    mask_flags: int = 0,
) -> tuple[Any, ...]:
    if kind == "diffusion":
        a_t: torch.Tensor = inputs["a"]
        s_t: torch.Tensor = inputs["s_cond"]
        z_t: torch.Tensor = inputs["z_bias"]
        bsz = int(a_t.shape[0])
        seq_len = int(a_t.shape[1])
        if seq_len <= 16:
            bucket = "tiny"
        elif seq_len <= 64:
            bucket = "small"
        elif seq_len <= 256:
            bucket = "med"
        elif seq_len <= 1024:
            bucket = "large"
        else:
            bucket = "xl"
        has_sm = inputs.get("seq_mask") is not None
        if arch is not None:
            call_flags, bias_layout, scond_mode, use_bcast = _diff_dispatch_meta(
                arch, slab_op_flags, inputs, mask_flags=mask_flags
            )
            return (kind, bucket, bsz, scond_mode, use_bcast, bias_layout, has_sm, mask_class, call_flags)
        scond_bcast = (s_t.ndim == 2) or (s_t.ndim == 3 and int(s_t.shape[0]) == 1 and bsz > 1)
        return (kind, bucket, bsz, scond_bcast, z_t.ndim, has_sm, mask_class)
    if kind in ("atom_transformer", "atom_swa_transformer"):
        a_t = inputs["a"]
        return (kind, int(a_t.shape[0]), int(a_t.shape[1]), inputs.get("atom_mask") is not None, mask_class)
    z: torch.Tensor = inputs["z"]
    seq_len = int(z.shape[-2])
    if seq_len <= 16:
        bucket = "tiny"
    elif seq_len <= 64:
        bucket = "small"
    elif seq_len <= 256:
        bucket = "med"
    elif seq_len <= 1024:
        bucket = "large"
    else:
        bucket = "xl"
    has_pm = inputs.get("pair_mask") is not None
    has_sm = inputs.get("seq_mask") is not None
    return (kind, bucket, has_pm, has_sm, mask_class)


def _param_version_tuple(mod: nn.Module) -> tuple[Any, ...]:
    epoch = _module_weight_epoch(mod)
    out: list[Any] = [epoch]
    for p in mod.parameters():
        is_inf, ver = _safe_version(p)
        out.append(
            (
                int(p.data_ptr()),
                0 if (is_inf or ver is None) else int(ver),
                is_inf,
                tuple(int(d) for d in p.shape),
                tuple(int(s) for s in p.stride()),
                str(p.dtype),
            )
        )
    return tuple(out)


def _param_fast_ver(p: nn.Parameter) -> int:
    is_inf, ver = _safe_version(p)
    if is_inf or ver is None:
        return -1
    return int(ver)


def _select_param_samples(
    mod: nn.Module,
) -> tuple[
    tuple[tuple[weakref.ReferenceType[nn.Module], str, weakref.ReferenceType[nn.Parameter], int, int, bool, torch.device, torch.dtype], ...],
    tuple[tuple[weakref.ReferenceType[nn.Module], int, tuple[str, ...], tuple[str, ...]], ...],
    tuple[tuple[weakref.ReferenceType[nn.Module], str, weakref.ReferenceType[nn.Module]], ...],
]:
    """Return complete live-binding snapshots across ALL modules and parameters."""
    param_bindings: list[
        tuple[weakref.ReferenceType[nn.Module], str, weakref.ReferenceType[nn.Parameter], int, int, bool, torch.device, torch.dtype]
    ] = []
    mod_snapshots: list[tuple[weakref.ReferenceType[nn.Module], int, tuple[str, ...], tuple[str, ...]]] = []
    child_bindings: list[tuple[weakref.ReferenceType[nn.Module], str, weakref.ReferenceType[nn.Module]]] = []
    for sub in mod.modules():
        sub_ref = weakref.ref(sub)
        p_names = tuple(sub._parameters.keys())
        c_names = tuple(sub._modules.keys())
        mod_snapshots.append((sub_ref, id(sub), p_names, c_names))
        for pname, p in sub._parameters.items():
            if p is None:
                continue
            param_bindings.append(
                (
                    sub_ref,
                    pname,
                    weakref.ref(p),
                    int(p.data_ptr()),
                    _param_fast_ver(p),
                    bool(p.requires_grad),
                    p.device,
                    p.dtype,
                )
            )
        for cname, child in sub._modules.items():
            if child is None:
                continue
            child_bindings.append((sub_ref, cname, weakref.ref(child)))
    return tuple(param_bindings), tuple(mod_snapshots), tuple(child_bindings)


def _check_or_refresh_frozen_plan(
    state: _ConvertedModuleState,
    cur_mod: nn.Module,
    *,
    grad_on: bool | None = None,
) -> tuple[bool, tuple[Any, ...] | None]:
    """Full live-binding check over ALL parameters, child modules, and hooks.

    Invalidates immediately on ``load_state_dict`` (including ``assign=True``),
    direct attribute swap ``mod.layer.weight = nn.Parameter(...)`` even while
    the old parameter stays alive, child module replacement, newly registered
    forward/pre/backward hooks on root or any child, module identity change,
    ``mod.to(...)``, or ANY parameter ``_version`` change (and fails open on
    ``p.requires_grad`` whenever autograd is active).
    """
    eff_grad_on = _boltz2_plugin._autograd_active(torch) if grad_on is None else bool(grad_on)
    cur_epoch = _module_weight_epoch(cur_mod)
    cur_mod_id = id(cur_mod)
    fast_failed = False
    if (
        state.frozen_plan_valid
        and state.frozen_plan_epoch == cur_epoch
        and state.frozen_mod_id == cur_mod_id
        and not state.frozen_has_versionless
    ):
        match = True
        for m_ref, m_id, p_names, c_names in state.frozen_module_snapshots:
            m = m_ref()
            if (
                m is None
                or id(m) != m_id
                or tuple(m._parameters.keys()) != p_names
                or tuple(m._modules.keys()) != c_names
                or _module_has_any_hook(m)
            ):
                match = False
                break
        if match:
            for parent_ref, cname, child_ref in state.frozen_child_bindings:
                parent = parent_ref()
                child = child_ref()
                if parent is None or child is None or parent._modules.get(cname) is not child:
                    match = False
                    break
        if match:
            for parent_ref, pname, p_ref, ptr, ver, _rg, dev, dt in state.frozen_param_samples:
                parent = parent_ref()
                p = p_ref()
                if (
                    parent is None
                    or p is None
                    or parent._parameters.get(pname) is not p
                    or ver < 0
                    or (eff_grad_on and p.requires_grad)
                    or int(p.data_ptr()) != ptr
                    or _param_fast_ver(p) != ver
                    or p.device != dev
                    or p.dtype != dt
                ):
                    match = False
                    break
        if match:
            state.frozen_plan_fast_hits += 1
            return True, state.frozen_ver_token
        fast_failed = True

    # Cold start or invalidation: full scan over all modules, hooks, and parameters.
    state.frozen_plan_full_walks += 1
    if fast_failed:
        state.cache.invalidate(cur_mod, reason="frozen_validation_failed")
        with state.lock:
            state.frozen_binding_gen += 1
            state.frozen_slab_entry = None
            state.frozen_slab_key = None

    if _has_unrecognized_hooks(cur_mod):
        with state.lock:
            state.frozen_plan_valid = False
            state.frozen_has_versionless = False
            state.frozen_param_samples = ()
            state.frozen_module_snapshots = ()
            state.frozen_child_bindings = ()
            state.frozen_slab_entry = None
            state.frozen_slab_key = None
            state.frozen_fail_reason = "unrecognized_hooks"
        return False, None

    params = list(cur_mod.parameters())
    if eff_grad_on and any(p.requires_grad for p in params):
        with state.lock:
            state.frozen_plan_valid = False
            state.frozen_has_versionless = False
            state.frozen_param_samples = ()
            state.frozen_module_snapshots = ()
            state.frozen_child_bindings = ()
            state.frozen_slab_entry = None
            state.frozen_slab_key = None
            state.frozen_fail_reason = "param_requires_grad"
        return False, None

    ver_out: list[Any] = [cur_epoch, int(state.frozen_binding_gen)]
    has_versionless = False
    for p in params:
        is_inf, ver = _safe_version(p)
        if is_inf or ver is None or int(ver) < 0:
            has_versionless = True
        ver_out.append(
            (
                int(p.data_ptr()),
                0 if (is_inf or ver is None) else int(ver),
                is_inf,
                tuple(int(d) for d in p.shape),
                tuple(int(s) for s in p.stride()),
                str(p.dtype),
            )
        )
    ver_tuple = tuple(ver_out)
    head = tuple(weakref.ref(p) for p in params[:4])
    if has_versionless:
        # Never reuse local slab or fast-path plan for versionless inference tensors.
        with state.lock:
            state.frozen_plan_valid = False
            state.frozen_has_versionless = True
            state.frozen_plan_epoch = cur_epoch
            state.frozen_mod_id = cur_mod_id
            state.frozen_ver_token = ver_tuple
            state.frozen_param_samples = ()
            state.frozen_module_snapshots = ()
            state.frozen_child_bindings = ()
            state.frozen_params_head = head
            state.frozen_slab_entry = None
            state.frozen_slab_key = None
            state.frozen_fail_reason = ""
        return True, ver_tuple
    samples, mod_snaps, child_binds = _select_param_samples(cur_mod)
    with state.lock:
        if (
            state.frozen_ver_token != ver_tuple
            or state.frozen_plan_epoch != cur_epoch
            or state.frozen_mod_id != cur_mod_id
        ):
            state.frozen_slab_entry = None
            state.frozen_slab_key = None
        state.frozen_plan_epoch = cur_epoch
        state.frozen_mod_id = cur_mod_id
        state.frozen_has_versionless = False
        state.frozen_ver_token = ver_tuple
        state.frozen_param_samples = samples
        state.frozen_module_snapshots = mod_snaps
        state.frozen_child_bindings = child_binds
        state.frozen_params_head = head
        state.frozen_fail_reason = ""
        state.frozen_plan_valid = True
    return True, ver_tuple


def _estimate_tape_bytes(arch: ArchitectureDescriptor, inputs: Mapping[str, Any]) -> int:
    z: torch.Tensor = inputs["z"]
    bsz = int(z.shape[0]) if (z.ndim == 4 and int(z.shape[0]) > 1) else 1
    seq_len = int(z.shape[-2])
    n_blk = max(1, int(arch.n_blocks))
    c_z = max(1, int(arch.C_z))
    s_in = inputs.get("s")
    has_single = (
        bool(int(arch.op_flags) & int(OpFlag.SINGLE_APB))
        and int(arch.C_s) > 0
        and isinstance(s_in, torch.Tensor)
        and s_in.numel() > 0
    )
    c_s = int(arch.C_s) if has_single else 0
    n_passes = max(1, int(inputs.get("_n_passes", 1)))
    return int(
        _compute_pf_t0_tape_bytes(
            num_blocks=n_blk,
            seq_len=seq_len,
            c_z=c_z,
            c_s=c_s,
            has_single=has_single,
            b_samples=bsz,
        )
    ) * n_passes


_AFM_PF_CUBLAS_WS_BYTES = 32 << 20
_AFM_PF_TRANS_CHUNK_TOKENS = 32768


def _estimate_pf_scratch_bytes(
    arch: ArchitectureDescriptor,
    inputs: Mapping[str, Any],
    *,
    arch_id: int = 0,
    fwd_ws_override: int | None = None,
) -> tuple[int, int, int]:
    """Mirror ``pairformer_engine.cpp:1488-1845`` & ``pairformer_bwd.cuh:639-854``.

    Returns ``(out_bytes, fwd_scratch_bytes, bwd_scratch_bytes)`` (all 256B-aligned).
    """
    align256 = _torch_ops._align256
    z: torch.Tensor = inputs["z"]
    s_in = inputs.get("s")
    seq_len = max(1, int(z.shape[-2]))
    l2 = seq_len * seq_len
    b_samples = 1
    model_kind = int(arch.model_kind)
    op_flags = int(arch.op_flags)
    is_diff = model_kind == int(ModelKind.DIFFUSION)
    skip_tm = bool(op_flags & int(OpFlag.SKIP_TRIMUL))
    skip_ta = bool(op_flags & int(OpFlag.SKIP_TRIATTN))
    is_swiglu = bool(op_flags & int(OpFlag.TRANS_SWIGLU))
    has_adaln = bool(op_flags & int(OpFlag.SINGLE_ADALN))
    precomp_bias = bool(op_flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    c_z = max(1, int(arch.C_z))
    c_z_mid = int(arch.C_mid) if int(arch.C_mid) > 0 else c_z
    h_tri = int(arch.H_tri)
    d_tri = int(arch.D_tri)
    has_single = (
        (bool(op_flags & int(OpFlag.SINGLE_APB)) or is_diff)
        and int(arch.C_s) > 0
        and isinstance(s_in, torch.Tensor)
        and s_in.numel() > 0
    )
    c_s = int(arch.C_s) if has_single else 0
    h_s = int(arch.H_s) if has_single else 0
    d_s = int(arch.D_s) if has_single else 0
    tf = int(arch.trans_factor) if int(arch.trans_factor) > 0 else 4
    pt_h = int(arch.pair_trans_hidden) if int(arch.pair_trans_hidden) > 0 else (c_z * tf)
    st_h = int(arch.single_trans_hidden) if int(arch.single_trans_hidden) > 0 else (c_s * tf)

    bsz = max(1, int(z.shape[0])) if z.ndim == 4 else 1
    z_b = align256(l2 * c_z * 2)
    s_b = align256(b_samples * seq_len * c_s * 2) if has_single else 0
    z_out_elem = max(2, int(z.element_size()))
    s_out_elem = max(2, int(s_in.element_size())) if has_single and isinstance(s_in, torch.Tensor) else 2
    out_bytes = align256(bsz * l2 * c_z * z_out_elem) + (
        align256(bsz * seq_len * c_s * s_out_elem) if has_single else 0
    )

    has_tm = (not is_diff) and c_z > 0 and (not skip_tm)
    has_ta = (not is_diff) and c_z > 0 and (not skip_ta)
    has_pair_trans = (not is_diff) and c_z > 0
    has_v1_pair_c128 = (
        has_tm
        and has_ta
        and c_z == 128
        and c_z_mid == 128
        and h_tri == 4
        and d_tri == 32
        and arch.norm_kind == "LN"
    )
    if arch_id == 90:
        v1_geom_ok = 128 <= seq_len <= 512 and (seq_len & 7) == 0
    elif arch_id in (80, 86, 89, 120):
        v1_geom_ok = seq_len >= 64 and (seq_len <= 1920 or (seq_len & 7) == 0)
    else:
        v1_geom_ok = False
    v1_pair_ok = has_v1_pair_c128 and v1_geom_ok
    align_np32 = (arch_id == 120) and bool(
        op_flags & (int(OpFlag.FAST_MXFP8) | int(OpFlag.COMP_HBM_STORAGE))
    )
    np_tm = (
        ((seq_len + 31) & ~31)
        if align_np32
        else (seq_len + 1 if ((seq_len & 1) != 0 and seq_len >= 127) else seq_len)
    )

    if fwd_ws_override is not None and fwd_ws_override > 0:
        fwd_ws = align256(int(fwd_ws_override))
    else:
        fwd_ws = 2 * z_b + (2 * s_b if has_single else 0) + (align256(seq_len) if v1_pair_ok else 0)
        z_live_extra = (2 * z_b) if (has_tm or has_ta or has_pair_trans) else 0
        max_sub_ws = 0
        if has_tm:
            m_b = align256(np_tm * np_tm * c_z_mid * 2)
            row_b = align256(seq_len * c_z_mid * 2)
            tm_ws = z_b + max(z_b, row_b) + z_live_extra + 3 * m_b
            if v1_pair_ok:
                lp = ((seq_len + 31) & ~31) if align_np32 else ((seq_len + 15) & ~15)
                z_p = align256(lp * lp * 128 * 2)
                st_p = align256(lp * lp * 8)
                tm_ws = max(tm_ws, 5 * z_p + st_p + align256(lp) + z_live_extra)
            max_sub_ws = max(max_sub_ws, tm_ws)
        if has_ta and h_tri > 0 and d_tri > 0:
            bias_ld_ta = (seq_len + 7) & ~7
            qkvg_c = max(c_z, h_tri * d_tri)
            ta_ws = (
                z_b
                + align256(l2 * qkvg_c * 2)
                + z_live_extra
                + align256(l2 * 4 * qkvg_c * 2)
                + align256(h_tri * seq_len * bias_ld_ta * 2)
            )
            if v1_pair_ok:
                b_pad = align256(4 * seq_len * bias_ld_ta * 2)
                ta_ws = max(
                    ta_ws,
                    5 * z_b + 2 * b_pad + align256(l2 * 8) + z_live_extra,
                )
            max_sub_ws = max(max_sub_ws, ta_ws)

        def _add_trans_ws(c_dim: int, h_dim: int, max_tokens: int, adaln: bool, extra_live: int) -> None:
            nonlocal max_sub_ws
            t_tok = min(max_tokens, _AFM_PF_TRANS_CHUNK_TOKENS)
            xn_b = align256(t_tok * c_dim * 2)
            ab_b = align256(t_tok * 2 * h_dim * 2)
            h_b = align256(t_tok * h_dim * 2)
            ws_t = xn_b * (4 if adaln else 2) + ab_b + h_b + extra_live
            max_sub_ws = max(max_sub_ws, ws_t)

        if has_pair_trans and pt_h > 0:
            _add_trans_ws(c_z, pt_h, l2, False, z_live_extra)
        if has_single and h_s > 0 and d_s > 0:
            if st_h > 0:
                _add_trans_ws(c_s, st_h, b_samples * seq_len, has_adaln, 0)
            sn_b = align256(b_samples * seq_len * c_s * 2)
            apb_fwd = (
                align256(h_s * l2 * 2)
                + sn_b * (3 if has_adaln else 1)
                + align256(b_samples * seq_len * 4 * c_s * 2)
                + sn_b
            )
            max_sub_ws = max(max_sub_ws, apb_fwd)
        fwd_ws = align256(fwd_ws + max_sub_ws)

    # Backward scratch (matching pairformer_engine.cpp:1797-1844 & pairformer_bwd.cuh:639-854).
    n_z_slots = 4 + (2 if has_tm else 0) + (2 if has_ta else 0) + (1 if has_single else 0)
    n_s_slots = 4 if has_single else 0
    bwd_fixed = n_z_slots * z_b + n_s_slots * s_b
    bwd_sub = fwd_ws
    if has_tm:
        m_b0 = align256(l2 * c_z_mid * 2)
        st_l2 = align256(l2 * 8)
        tm_bwd = align256(5 * z_b + 5 * m_b0 + 2 * st_l2)
        tm_saved_bwd = align256(6 * m_b0 + 2 * z_b + 2 * st_l2)
        bwd_sub = max(bwd_sub, tm_bwd, tm_saved_bwd)
    if has_ta and h_tri > 0 and d_tri > 0:
        hd = h_tri * d_tri
        hd_b = align256(l2 * hd * 2)
        qkvg_b = align256(l2 * 4 * hd * 2)
        bias_b = align256(l2 * h_tri * 2)
        lse_b = align256(l2 * h_tri * 4)
        st_l2 = align256(l2 * 8)
        ta_bwd = align256(4 * z_b + 2 * qkvg_b + 5 * hd_b + 2 * bias_b + 2 * lse_b + st_l2)
        bwd_sub = max(bwd_sub, ta_bwd)

    def _trans_bwd_bytes(num_tokens: int, c_dim: int, h_dim: int, adaln: bool) -> int:
        t_tok = min(num_tokens, _AFM_PF_TRANS_CHUNK_TOKENS)
        ab_mult = 2 if is_swiglu else 1
        xn_b = align256(t_tok * c_dim * 2)
        ab_b = align256(t_tok * ab_mult * h_dim * 2)
        h_b = align256(t_tok * h_dim * 2)
        st_b = align256(t_tok * 8)
        return align256(
            (9 if adaln else 2) * xn_b + 2 * ab_b + h_b + (2 if adaln else 1) * st_b
        )

    if has_pair_trans and pt_h > 0:
        bwd_sub = max(bwd_sub, _trans_bwd_bytes(l2, c_z, pt_h, False))
    if has_single and h_s > 0 and d_s > 0:
        if st_h > 0:
            bwd_sub = max(bwd_sub, _trans_bwd_bytes(seq_len, c_s, st_h, has_adaln))
        hd_s = h_s * d_s
        sn_b = align256(seq_len * c_s * 2)
        hd_sb = align256(seq_len * hd_s * 2)
        qkvg_sb = align256(seq_len * 4 * hd_s * 2)
        bias_sb = align256(h_s * l2 * 2)
        lse_sb = align256(seq_len * h_s * 4)
        st_sb = align256(seq_len * 8)
        z_row_tot = (
            (align256(seq_len * c_z * 2) * 2 + align256(seq_len * 8))
            if (not precomp_bias and c_z > 0)
            else 0
        )
        apb_bwd = align256(
            (10 if has_adaln else 2) * sn_b
            + 2 * qkvg_sb
            + 5 * hd_sb
            + (2 if precomp_bias else 3) * bias_sb
            + 2 * lse_sb
            + (2 if has_adaln else 1) * st_sb
            + z_row_tot
        )
        bwd_sub = max(bwd_sub, apb_bwd)
    bwd_ws = align256(bwd_fixed + bwd_sub)
    return out_bytes, fwd_ws, bwd_ws


def _tape_fits_budget(
    arch: ArchitectureDescriptor,
    inputs: Mapping[str, Any],
    budget_gb: float | str,
) -> bool:
    z: torch.Tensor = inputs["z"]
    if isinstance(budget_gb, str) and budget_gb != "auto":
        try:
            budget_gb = float(budget_gb)
        except ValueError:
            budget_gb = "auto"
    is_auto = isinstance(budget_gb, str) and budget_gb == "auto"
    if not is_auto:
        budget_val = float(budget_gb)
        if budget_val < 0.0:
            return False
    else:
        budget_val = 0.0
    t0_bytes = _estimate_tape_bytes(arch, inputs)
    if not is_auto and budget_val > 0.0:
        budget_bytes = int(budget_val * (1024.0 ** 3))
        if t0_bytes > budget_bytes:
            return False
    if z.device.type != "cuda":
        return True
    avail_b: int | None = None
    try:
        free_b, _total_b = torch.cuda.mem_get_info(z.device)
        reserved_b = int(torch.cuda.memory_reserved(z.device))
        alloc_b = int(torch.cuda.memory_allocated(z.device))
        avail_b = int(free_b) + max(0, reserved_b - alloc_b)
    except Exception:
        avail_b = None
    if avail_b is None:
        return True

    s_in = inputs.get("s")
    op_flags = int(arch.op_flags)
    is_diff = int(arch.model_kind) == int(ModelKind.DIFFUSION)
    has_single = (
        (bool(op_flags & int(OpFlag.SINGLE_APB)) or is_diff)
        and int(arch.C_s) > 0
        and isinstance(s_in, torch.Tensor)
        and s_in.numel() > 0
    )
    n_passes = max(1, int(inputs.get("_n_passes", 1)))
    eff_arch_id = int(_detect_arch_id_for_device(z.device) or 0)
    native_sizes: dict[str, int] | None = None
    if _torch_ops._maybe_cuda_ext(z) is not None:
        resolved_budget_b = (
            0
            if (not is_auto and budget_val == 0.0)
            else resolve_pf_vram_budget_bytes(
                budget_gb,
                z.device,
                min_t0_bytes=t0_bytes,
            )
        )
        pass_budget_b = (
            (resolved_budget_b // n_passes)
            if (resolved_budget_b > 0 and n_passes > 1)
            else resolved_budget_b
        )
        eff_flags = op_flags if has_single else (op_flags & ~int(OpFlag.SINGLE_APB))
        bsz = int(z.shape[0]) if (z.ndim == 4 and int(z.shape[0]) > 1) else 1
        try:
            native_sizes = _torch_ops.query_pairformer_sizes(
                z,
                model_kind=int(arch.model_kind),
                op_flags=eff_flags,
                n_blocks=max(1, int(arch.n_blocks)),
                c_z_mid=int(arch.C_mid) if int(arch.C_mid) > 0 else int(arch.C_z),
                c_s=int(arch.C_s) if has_single else 0,
                h_tri=int(arch.H_tri),
                d_tri=int(arch.D_tri),
                h_s=int(arch.H_s) if has_single else 0,
                d_s=int(arch.D_s) if has_single else 0,
                pair_trans_hidden=int(arch.pair_trans_hidden),
                single_trans_hidden=int(arch.single_trans_hidden) if has_single else 0,
                eps_norm=float(arch.eps),
                attn_mask_bias=float(arch.attn_mask_bias),
                norm_has_offset=bool(arch.norm_has_offset),
                save_for_bwd=True,
                b_samples=bsz,
                arch_id=eff_arch_id,
                trans_factor=int(arch.trans_factor),
                vram_budget_bytes=int(pass_budget_b),
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            native_sizes = None

    if native_sizes is not None:
        tape_bytes = max(t0_bytes, int(native_sizes.get("bwd_tape_bytes", 0)) * n_passes)
        fwd_ws_override = int(native_sizes.get("fwd_scratch_bytes", 0)) or None
        cublas_ws_bytes = max(
            _AFM_PF_CUBLAS_WS_BYTES, int(native_sizes.get("cublas_ws_bytes", 0))
        )
    else:
        tape_bytes = t0_bytes
        fwd_ws_override = None
        cublas_ws_bytes = _AFM_PF_CUBLAS_WS_BYTES

    out_bytes, fwd_ws, bwd_ws = _estimate_pf_scratch_bytes(
        arch, inputs, arch_id=eff_arch_id, fwd_ws_override=fwd_ws_override
    )
    peak_bytes = tape_bytes + out_bytes + max(fwd_ws, bwd_ws) + cublas_ws_bytes
    return peak_bytes <= avail_b


def _cos_and_rel_l2(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, bool]:
    rf = ref.detach().float().reshape(-1)
    gf = got.detach().float().reshape(-1)
    if rf.numel() == 0:
        return 1.0, 0.0, True
    ref_finite = torch.isfinite(rf)
    got_finite = torch.isfinite(gf)
    if not bool(ref_finite.all().item()) or not bool(got_finite.all().item()):
        return 0.0, float("inf"), False
    diff_norm = float((gf - rf).norm().item())
    ref_norm = float(rf.norm().item())
    if not (math.isfinite(diff_norm) and math.isfinite(ref_norm)):
        return 0.0, float("inf"), False
    if ref_norm < 1e-7:
        return (1.0 if diff_norm <= 1e-4 else 0.0), diff_norm, True
    rel_l2 = diff_norm / (ref_norm + 1e-12)
    got_norm = float(gf.norm().item())
    if not (math.isfinite(rel_l2) and math.isfinite(got_norm)):
        return 0.0, float("inf"), False
    if got_norm < 1e-12:
        return 0.0, rel_l2, True
    cos = float(torch.dot(rf, gf).item() / (ref_norm * got_norm + 1e-12))
    if not math.isfinite(cos):
        return 0.0, float("inf"), False
    return cos, rel_l2, True


def _parity_tolerances(
    num_blocks: int,
    *,
    is_bwd: bool = False,
) -> tuple[float, float]:
    """Return geometrically consistent ``(cos_min, rel_l2_max)`` for *num_blocks*.

    For unit vectors, ``rel_l2 ~= sqrt(2 * (1 - cos_sim))`` (e.g. ``cos=0.9985``
    corresponds to ``rel_l2 ~= 0.055`` and ``cos=0.995`` to ``rel_l2 ~= 0.10``).
    Across 16-64 BF16 blocks, FP32-accumulated BF16 matmuls accumulate error
    roughly as ``sqrt(num_blocks)``. Zero-tolerance checks on non-finite values,
    dtype/shape mismatches, and zero-expected masked-region leaks remain strict.
    """
    n = max(1, int(num_blocks))
    base_rel_l2 = max(0.03, 0.02 * math.sqrt(float(n)))
    if is_bwd:
        return 0.990, min(0.15, max(0.05, base_rel_l2))
    cos_min = 0.990 if n >= 32 else 0.995
    rel_l2_max = min(0.12, base_rel_l2)
    return cos_min, rel_l2_max


def _check_tensor_pair_hard(
    name: str,
    ref: Any,
    got: Any,
) -> tuple[bool, str]:
    """Validate hard non-numerical invariants (type, shape, dtype, finiteness)."""
    if not isinstance(ref, torch.Tensor) or not isinstance(got, torch.Tensor):
        return False, f"{name}_not_tensor"
    if ref.shape != got.shape:
        return False, f"{name}_shape_mismatch"
    if ref.dtype != got.dtype:
        return False, f"{name}_dtype_mismatch"
    if (ref.is_floating_point() or ref.is_complex()) and not bool(torch.isfinite(ref).all().item()):
        return False, f"{name}_nonfinite"
    if (got.is_floating_point() or got.is_complex()) and not bool(torch.isfinite(got).all().item()):
        return False, f"{name}_nonfinite"
    return True, ""


def _check_parity_tensor(
    name: str,
    ref: torch.Tensor,
    got: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    cos_min: float = 0.995,
    rel_l2_max: float = 0.03,
) -> tuple[bool, dict[str, Any]]:
    metrics: dict[str, Any] = {}
    if ref.shape != got.shape:
        return False, {"reason": f"{name}_shape_mismatch", **metrics}
    if ref.dtype != got.dtype:
        return False, {"reason": f"{name}_dtype_mismatch", **metrics}
    cos, rel_l2, finite_ok = _cos_and_rel_l2(ref, got)
    metrics[f"{name}_cos"] = round(cos, 6)
    metrics[f"{name}_rel_l2"] = round(rel_l2, 6)
    if not finite_ok or not math.isfinite(cos) or not math.isfinite(rel_l2):
        return False, {"reason": f"{name}_nonfinite", **metrics}

    if mask is not None and mask.numel() > 0:
        mb = mask.detach().to(device=ref.device, dtype=torch.bool)
        target_shape = tuple(ref.shape[:-1])
        # Align optional leading singleton batch dim and broadcast to ref.shape[:-1]
        # (e.g., [1, L, L] for [L, L, C_z] or [L, L] for [1, L, L, C_z]).
        if mb.ndim == ref.ndim and tuple(mb.shape) != tuple(ref.shape) and mb.shape[0] == 1:
            mb = mb.squeeze(0)
        elif (
            len(target_shape) >= 2
            and mb.ndim == len(target_shape) - 1
            and tuple(mb.shape) == target_shape[1:]
        ):
            mb = mb.unsqueeze(0)
        if mb.ndim == len(target_shape):
            try:
                mb = torch.broadcast_to(mb, target_shape).unsqueeze(-1).expand_as(ref)
            except RuntimeError:
                mb = None
        if mb is not None and mb.ndim == ref.ndim and tuple(mb.shape) == tuple(ref.shape):
            has_valid = bool(mb.any().item())
            has_invalid = bool((~mb).any().item())
            if has_valid:
                vc, vr, vf = _cos_and_rel_l2(ref[mb], got[mb])
                metrics[f"{name}_valid_cos"] = round(vc, 6)
                metrics[f"{name}_valid_rel_l2"] = round(vr, 6)
                if not vf or not math.isfinite(vc) or not math.isfinite(vr) or vc < cos_min or vr > rel_l2_max:
                    return False, {"reason": f"{name}_valid_region_mismatch", **metrics}
            if has_invalid:
                ic, ir, inf_ok = _cos_and_rel_l2(ref[~mb], got[~mb])
                metrics[f"{name}_masked_cos"] = round(ic, 6)
                metrics[f"{name}_masked_rel_l2"] = round(ir, 6)
                if not inf_ok or not math.isfinite(ic) or not math.isfinite(ir) or ic < cos_min or ir > rel_l2_max:
                    return False, {"reason": f"{name}_masked_region_mismatch", **metrics}

    if cos < cos_min or rel_l2 > rel_l2_max:
        return False, {"reason": f"{name}_mismatch", **metrics}
    return True, metrics


def _cuda_ext_available() -> bool:
    try:
        from ariax_formers.torch.build import get_loaded_torch_ext

        ext = get_loaded_torch_ext()
        return ext is not None and int(ext.afm_torch_has_cuda()) == 1
    except Exception:
        return False


def _build_module_stats_dict(
    state: _ConvertedModuleState,
    *,
    status_override: str | None = None,
) -> dict[str, Any]:
    return {
        "path": state.path,
        "module_type": state.desc.module_type,
        "family": state.desc.arch.family,
        "status": status_override if status_override is not None else ("converted" if state.active else "reverted"),
        "native_hits": int(state.native_hits),
        "cuda_kernel_hits": int(state.cuda_kernel_hits),
        "mps_kernel_hits": int(state.mps_kernel_hits),
        "cpu_kernel_hits": int(state.cpu_kernel_hits),
        "fallback_hits": int(state.fallback_hits),
        "last_fallback_reason": state.last_fallback_reason,
        "verify_status": state.verify_status,
        "verify_mode": state.verify_mode,
        "fp32_metrics": dict(state.fp32_metrics) if state.fp32_metrics else {},
        "direct_metrics": dict(state.direct_metrics) if state.direct_metrics else {},
        "resolve_source": state.desc.resolve_source,
    }


def _sync_state_stats(
    state: _ConvertedModuleState,
    *,
    status_override: str | None = None,
) -> None:
    snap = _build_module_stats_dict(state, status_override=status_override)
    mod = state.mod_ref()
    if mod is not None:
        with _CONVERT_LOCK:
            _LAST_MODULE_STATS[mod] = snap
    report = state.report_ref() if state.report_ref is not None else None
    if report is not None:
        report.module_stats[state.path] = snap


def _record_fallback(state: _ConvertedModuleState, reason: str) -> None:
    clear_last_pf_route_stats()
    record_decline("torch.convert", state.desc.arch.family, reason)
    with state.lock:
        state.fallback_hits += 1
        state.last_fallback_reason = reason
    report = state.report_ref() if state.report_ref is not None else None
    if report is not None:
        report.fallback_hits += 1
    _sync_state_stats(state)


def _record_native_hit(
    state: _ConvertedModuleState,
    primary_t: torch.Tensor,
    hit_delta: int,
) -> None:
    report = state.report_ref() if state.report_ref is not None else None
    dev_type = str(primary_t.device.type)
    is_cuda = dev_type == "cuda"
    if dev_type == "cuda":
        backend = "cuda"
    elif dev_type == "mps":
        backend = "mps"
    elif dev_type == "xla":
        backend = "xla"
    else:
        backend = "cpu"
    if hit_delta > 0:
        record_dispatch("torch.convert", state.desc.arch.family, backend)
        with state.lock:
            if backend == "cuda":
                state.cuda_kernel_hits += hit_delta
            elif backend == "mps":
                state.mps_kernel_hits += hit_delta
            elif backend == "cpu":
                state.cpu_kernel_hits += hit_delta
            state.native_hits += hit_delta
        if report is not None:
            report.native_dispatch_hits += hit_delta
            if backend == "cuda":
                report.cuda_dispatch_hits += hit_delta
            elif backend == "mps":
                report.mps_dispatch_hits += hit_delta
            elif backend == "cpu":
                report.cpu_dispatch_hits += hit_delta
        _sync_state_stats(state)
    elif not is_cuda or not _cuda_ext_available():
        record_dispatch("torch.convert", state.desc.arch.family, backend)
        with state.lock:
            state.native_hits += 1
        _sync_state_stats(state)
    else:
        _record_fallback(state, "ops_cuda_dispatch_hit_zero")


def _checkpoint_param_fingerprint(
    state: _ConvertedModuleState,
    mod: nn.Module,
    ver_tuple: tuple[Any, ...],
) -> str | None:
    """Compute an exact SHA-256 fingerprint for CPU checkpoints within budget.

    Returns ``None`` on CUDA or oversized checkpoints so cross-model caching never
    triggers expensive device-to-host copies; per-instance ``state.verified_keys``
    still guarantees zero re-verification on repeated calls.
    """
    with state.lock:
        if state.cached_param_fp_ver == ver_tuple:
            return state.cached_param_fp
    total_bytes = 0
    params = list(mod.named_parameters())
    for _, p in params:
        if p.device.type != "cpu":
            with state.lock:
                state.cached_param_fp_ver = ver_tuple
                state.cached_param_fp = None
            return None
        total_bytes += int(p.numel()) * int(p.element_size())
        if total_bytes > _MAX_FP_HASH_BYTES:
            with state.lock:
                state.cached_param_fp_ver = ver_tuple
                state.cached_param_fp = None
            return None
    h = hashlib.sha256()
    with torch.no_grad():
        for name, p in params:
            h.update(name.encode("utf-8"))
            h.update(str(tuple(p.shape)).encode("ascii"))
            h.update(str(tuple(int(s) for s in p.stride())).encode("ascii"))
            h.update(str(p.dtype).encode("ascii"))
            # Convert via uint8 view after flattening so 0-D scalars and bfloat16/float16 hash cleanly.
            raw = p.detach().reshape(-1).contiguous().view(torch.uint8)
            h.update(raw.numpy().tobytes())
    digest = h.hexdigest()[:32]
    with state.lock:
        state.cached_param_fp_ver = ver_tuple
        state.cached_param_fp = digest
    return digest


def _forward_identity(mod: nn.Module, orig_fn: Any) -> tuple[Any, ...]:
    code = getattr(orig_fn, "__code__", None)
    if code is None:
        code = getattr(getattr(orig_fn, "__func__", None), "__code__", None)
    return (type(mod).__module__, type(mod).__qualname__, code)


def _make_global_ver_key(
    state: _ConvertedModuleState,
    mod: nn.Module,
    orig_fn: Any,
    ver_tuple: tuple[Any, ...],
    geometry: Any,
    dtype: Any,
    device: Any,
    op_identity: Any,
) -> tuple[Any, ...] | None:
    fp = _checkpoint_param_fingerprint(state, mod, ver_tuple)
    if fp is None:
        return None
    return (
        id(mod),
        state.desc.arch.fingerprint,
        fp,
        geometry,
        str(dtype),
        int(state.slab_op_flags),
        str(device),
        _forward_identity(mod, orig_fn),
        op_identity,
    )


def _crop_verify_len(
    orig_len: int,
    n_blocks: int,
    *,
    for_fp32: bool = False,
    for_bwd: bool = False,
) -> int:
    if for_bwd:
        return min(orig_len, _VERIFY_BWD_MAX_SEQ_LEN)
    if for_fp32 and n_blocks >= _VERIFY_FP32_DEEP_BLOCKS and orig_len > _MAX_VERIFY_SEQ_LEN:
        return min(orig_len, _VERIFY_FP32_DEEP_SLICE_SEQ_LEN)
    return min(orig_len, _MAX_VERIFY_SEQ_LEN)


def _preserve_mask_tag(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    orig_seq_mask: torch.Tensor | None = None,
    dst_seq_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    tag = getattr(src, "_afm_mask_kind", None)
    if tag == "all_valid":
        dst._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    elif tag in ("separable_padded", "separable"):
        has_binding = getattr(src, "_afm_mask_seq_ref", None) is not None
        if has_binding:
            if (
                orig_seq_mask is not None
                and dst_seq_mask is not None
                and _boltz2_plugin._is_separable_tag_bound_to(src, orig_seq_mask)
            ):
                _boltz2_plugin._bind_separable_mask_tag(dst, dst_seq_mask)
        else:
            dst._afm_mask_kind = "separable_padded"  # type: ignore[attr-defined]
    return dst


def _slice_verify_inputs(
    kind: str,
    inputs: Mapping[str, Any],
    *,
    max_seq_len: int = _MAX_VERIFY_SEQ_LEN,
    slice_seq_len: int = _VERIFY_SLICE_SEQ_LEN,
    start_offset: int = 0,
    precomp_bias: bool | None = None,
) -> tuple[dict[str, Any], bool]:
    if kind == "diffusion":
        a_t: torch.Tensor = inputs["a"]
        seq_len = int(a_t.shape[-2])
        if seq_len <= max_seq_len:
            out_d: dict[str, Any] = {}
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    vc = v.detach().clone()
                    if k == "seq_mask":
                        _preserve_mask_tag(v, vc)
                    out_d[k] = vc
                else:
                    out_d[k] = v
            return out_d, False
        lv = min(seq_len, int(slice_seq_len))
        st = max(0, min(int(start_offset), max(0, seq_len - lv)))
        en = st + lv
        out_d = {}
        for k, v in inputs.items():
            if not isinstance(v, torch.Tensor):
                out_d[k] = v
            elif k in ("a", "s_cond"):
                out_d[k] = v[..., st:en, :].detach().clone()
            elif k == "z_bias":
                # Live z is [..., L, L, C_z]; precomputed bias and enable_efficient_fusion z are [..., C/H, L, L].
                is_cf_layout = (
                    bool(inputs.get("_enable_efficient_fusion", False))
                    and v.ndim >= 3
                    and int(v.shape[-2]) == seq_len
                    and int(v.shape[-1]) == seq_len
                )
                is_precomp_layout = (
                    bool(precomp_bias)
                    if precomp_bias is not None
                    else (v.ndim >= 3 and int(v.shape[-2]) == seq_len and int(v.shape[-1]) == seq_len)
                )
                if (is_cf_layout or is_precomp_layout) and int(v.shape[-2]) == seq_len and int(v.shape[-1]) == seq_len:
                    out_d[k] = v[..., st:en, st:en].detach().clone()
                else:
                    out_d[k] = v[..., st:en, st:en, :].detach().clone()
            elif k == "extra_attn_bias":
                if v.ndim >= 2 and int(v.shape[-2]) == seq_len and int(v.shape[-1]) == seq_len:
                    out_d[k] = v[..., st:en, st:en].detach().clone()
                else:
                    out_d[k] = v.detach().clone()
            elif k == "seq_mask":
                out_d[k] = _preserve_mask_tag(v, v[..., st:en].detach().clone())
            else:
                out_d[k] = v.detach().clone()
        return out_d, True
    if kind in ("atom_transformer", "atom_swa_transformer"):
        return {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}, False
    z: torch.Tensor = inputs["z"]
    orig_sm = inputs.get("seq_mask")
    seq_len = int(z.shape[-2])
    if seq_len <= max_seq_len:
        out: dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                vc = v.detach().clone()
                if k in ("seq_mask", "msa_mask"):
                    _preserve_mask_tag(v, vc)
                out[k] = vc
            else:
                out[k] = v
        if isinstance(inputs.get("pair_mask"), torch.Tensor) and isinstance(out.get("pair_mask"), torch.Tensor):
            _preserve_mask_tag(
                inputs["pair_mask"],
                out["pair_mask"],
                orig_seq_mask=orig_sm if isinstance(orig_sm, torch.Tensor) else None,
                dst_seq_mask=out.get("seq_mask") if isinstance(out.get("seq_mask"), torch.Tensor) else None,
            )
        return out, False
    lv = min(seq_len, int(slice_seq_len))
    st = max(0, min(int(start_offset), max(0, seq_len - lv)))
    en = st + lv
    out = {}
    for k, v in inputs.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
        elif k == "z":
            out[k] = v[..., st:en, st:en, :].detach().clone()
        elif k == "s":
            out[k] = v[..., st:en, :].detach().clone()
        elif k == "seq_mask":
            out[k] = _preserve_mask_tag(v, v[..., st:en].detach().clone())
        elif k == "pair_mask":
            if v.ndim == 1:
                out[k] = v[st:en].detach().clone()
            elif v.ndim == 2 and z.ndim == 4 and tuple(int(d) for d in v.shape) == (int(z.shape[0]), seq_len):
                out[k] = v[:, st:en].detach().clone()
            else:
                out[k] = v[..., st:en, st:en].detach().clone()
        elif k == "m":
            out[k] = v[..., :min(int(v.shape[-3]), 16), st:en, :].detach().clone()
        elif k == "msa_mask":
            out[k] = _preserve_mask_tag(v, v[..., :min(int(v.shape[-2]), 16), st:en].detach().clone())
        elif k == "extra_attn_bias":
            if v.ndim >= 2 and int(v.shape[-2]) == seq_len and int(v.shape[-1]) == seq_len:
                out[k] = v[..., st:en, st:en].detach().clone()
            else:
                out[k] = v.detach().clone()
        else:
            out[k] = v.detach().clone()
    if isinstance(inputs.get("pair_mask"), torch.Tensor) and isinstance(out.get("pair_mask"), torch.Tensor):
        _preserve_mask_tag(
            inputs["pair_mask"],
            out["pair_mask"],
            orig_seq_mask=orig_sm if isinstance(orig_sm, torch.Tensor) else None,
            dst_seq_mask=out.get("seq_mask") if isinstance(out.get("seq_mask"), torch.Tensor) else None,
        )
    return out, True


def _cleanup_verify_temporaries(is_cuda: bool, *, capturing: bool = False) -> None:
    if is_cuda and not capturing and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _is_numerical_mismatch_reason(reason: str) -> bool:
    if reason.startswith("output_structure_mismatch"):
        return False
    return reason.endswith("mismatch") and not reason.endswith(("shape_mismatch", "dtype_mismatch"))


def _clone_module_fp32_non_mutating(
    mod: nn.Module,
    saved_orig_forward: Any,
) -> tuple[nn.Module, bool]:
    """Return ``(fp32_module, is_cloned)`` without ever mutating *mod*.

    Always constructs an isolated shallow module skeleton with freshly cloned
    buffers (all dtypes, including integer/bool/float32, even when parameters
    are already FP32) so oracle forward passes can never mutate live state on
    *mod*. Read-only FP32 parameters stay detached; non-FP32 floating-point
    parameters are cast to FP32 copies.
    """
    memo: dict[int, Any] = {}
    orig_by_clone_id: dict[int, nn.Module] = {}
    _HOOK_ATTRS = (
        "_forward_hooks",
        "_forward_pre_hooks",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_full_backward_hooks",
        "_full_backward_pre_hooks",
        "_load_state_dict_post_hooks",
        "_load_state_dict_pre_hooks",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
    )

    def _clone(m: nn.Module, is_root: bool) -> nn.Module:
        mid = id(m)
        if mid in memo:
            return memo[mid]
        c = object.__new__(type(m))
        memo[mid] = c
        orig_by_clone_id[id(c)] = m
        for k, v in m.__dict__.items():
            if k in ("_parameters", "_buffers", "_modules") or k in _HOOK_ATTRS:
                continue
            if is_root and k == "forward":
                continue
            if k == "_non_persistent_buffers_set" and isinstance(v, set):
                c.__dict__[k] = set(v)
            else:
                c.__dict__[k] = v
        for ha in _HOOK_ATTRS:
            if ha in m.__dict__:
                c.__dict__[ha] = OrderedDict()
        c_params: OrderedDict[str, nn.Parameter | None] = OrderedDict()
        for pk, pv in m._parameters.items():
            if pv is None:
                c_params[pk] = None
            elif id(pv) in memo:
                c_params[pk] = memo[id(pv)]
            else:
                pt = pv.detach().float() if (pv.is_floating_point() and pv.dtype != torch.float32) else pv.detach()
                np_param = nn.Parameter(pt, requires_grad=False)
                memo[id(pv)] = np_param
                c_params[pk] = np_param
        c.__dict__["_parameters"] = c_params
        c_bufs: OrderedDict[str, torch.Tensor | None] = OrderedDict()
        for bk, bv in m._buffers.items():
            if bv is None:
                c_bufs[bk] = None
            elif id(bv) in memo:
                c_bufs[bk] = memo[id(bv)]
            else:
                bt = (
                    bv.detach().float().clone()
                    if (bv.is_floating_point() and bv.dtype != torch.float32)
                    else bv.detach().clone()
                )
                memo[id(bv)] = bt
                c_bufs[bk] = bt
        c.__dict__["_buffers"] = c_bufs
        c_mods: OrderedDict[str, nn.Module | None] = OrderedDict()
        for mk, mv in m._modules.items():
            c_mods[mk] = _clone(mv, False) if mv is not None else None
        c.__dict__["_modules"] = c_mods
        if is_root:
            _boltz2_plugin._restore_orig_forward(c, saved_orig_forward)
        return c

    with torch.inference_mode(False):
        clone = _clone(mod, True)
        seen_subs: set[int] = set()
        for sub in clone.modules():
            if id(sub) in seen_subs:
                continue
            seen_subs.add(id(sub))
            orig_sub = orig_by_clone_id.get(id(sub))
            sub_cls = type(sub)
            for attr in list(sub.__dict__.keys()):
                val = sub.__dict__[attr]
                if isinstance(val, _BoundInstancePatch):
                    if val._orig_kind in ("class_function", "class_descriptor"):
                        has_orig, true_orig = PATCH_MANAGER.get_original_attr(sub_cls, attr)
                        raw_desc = true_orig if has_orig else val._orig_attr
                        sub.__dict__[attr] = _bind_raw_class_forward(sub, raw_desc)[0]
                    elif val._orig_kind == "bound_self_method":
                        sub.__dict__[attr] = types.MethodType(val._orig_attr, sub)
                    elif val._orig_kind == "instance_attr":
                        sub.__dict__[attr] = val._orig_attr
                    else:
                        sub.__dict__.pop(attr, None)
                    val = sub.__dict__.get(attr)
                if isinstance(val, types.MethodType) and orig_sub is not None and val.__self__ is orig_sub:
                    sub.__dict__[attr] = types.MethodType(val.__func__, sub)
            if sub is not clone and "forward" not in sub.__dict__:
                has_orig, orig_desc = PATCH_MANAGER.get_original_attr(sub_cls, "forward")
                if has_orig:
                    sub.__dict__["forward"] = _bind_raw_class_forward(sub, orig_desc)[0]
        return clone, True


def _cast_inputs_fp32(v_inputs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in v_inputs.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.float32:
            out[k] = v.detach().float()
        elif isinstance(v, torch.Tensor):
            out[k] = v.detach()
        else:
            out[k] = v
    return out


_OPTIONAL_KERNEL_KWARG_DEFAULTS: dict[str, Any] = {
    "use_kernels": False,
    "use_deepspeed_evo_attention": False,
    "triangle_multiplicative": "torch",
    "triangle_attention": "torch",
}


def _sanitize_optional_kernel_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    if not kwargs:
        return {}
    out = dict(kwargs)
    for k in list(out.keys()):
        if k in _OPTIONAL_KERNEL_KWARG_DEFAULTS:
            out[k] = _OPTIONAL_KERNEL_KWARG_DEFAULTS[k]
        elif k.startswith(("use_cuequiv_", "use_cuequivariance", "use_triton")):
            out[k] = False
    return out


def _call_diffusion_target(target_fn: Callable[..., Any], v_inputs: Mapping[str, Any]) -> Any:
    spec = v_inputs.get("_call_spec")
    if isinstance(spec, dict) and spec.get("use_bound"):
        call_kw: dict[str, Any] = dict(spec.get("extra", {}))
        for canon_k, param_name in spec.get("keys", {}).items():
            call_kw[param_name] = v_inputs.get(canon_k)
        return target_fn(**_sanitize_optional_kernel_kwargs(call_kw))
    if v_inputs.get("seq_mask") is not None:
        return target_fn(v_inputs["a"], v_inputs["s_cond"], v_inputs["z_bias"], v_inputs["seq_mask"])
    return target_fn(v_inputs["a"], v_inputs["s_cond"], v_inputs["z_bias"])


def _run_opendde_msa_blocks(mod_target: nn.Module, v_inputs: Mapping[str, Any]) -> Any:
    blocks = getattr(mod_target, "blocks", None)
    if blocks is None:
        blocks = _get_candidate_layers(mod_target)
    if blocks is None:
        raise RuntimeError("OpenDDE MSAModule has no blocks for verification")
    m_cur = v_inputs["m"]
    z_cur = v_inputs["z"]
    pm_cur = v_inputs.get("pair_mask")
    for blk in blocks:
        m_cur, z_cur = blk(m_cur, z_cur, pair_mask=pm_cur)
    return z_cur


def _call_orig_on_module(
    state: _ConvertedModuleState,
    mod_target: nn.Module,
    is_cloned: bool,
    kind: str,
    v_inputs: Mapping[str, Any],
) -> Any:
    if is_cloned:
        if v_inputs.get("is_opendde_dict_msa", False):
            return _run_opendde_msa_blocks(mod_target, v_inputs)
        rebuilt = _rebuild_orig_call(v_inputs)
        if rebuilt is not None:
            c_args, c_kwargs = rebuilt
            return mod_target(*c_args, **_sanitize_optional_kernel_kwargs(c_kwargs))
        if kind == "diffusion":
            return _call_diffusion_target(mod_target, v_inputs)
        if kind == "pairformer":
            if state.arg_style == "protenix_pf":
                kw: dict[str, Any] = {"pair_mask": v_inputs.get("pair_mask")}
                if v_inputs.get("seq_mask") is not None and (
                    state.orig_sig is None or "seq_mask" in state.orig_sig.parameters
                ):
                    kw["seq_mask"] = v_inputs.get("seq_mask")
                return mod_target(v_inputs["s"], v_inputs["z"], **kw)
            if state.arg_style == "openfold3":
                sm = v_inputs.get("seq_mask")
                pm = v_inputs.get("pair_mask")
                if state.orig_sig is not None and "si" in state.orig_sig.parameters:
                    if "single_mask" in state.orig_sig.parameters:
                        return mod_target(v_inputs["s"], v_inputs["z"], single_mask=sm, zij_mask=pm)
                    return mod_target(v_inputs["s"], v_inputs["z"], si_mask=sm, zij_mask=pm)
                return mod_target(v_inputs["s"], v_inputs["z"], sm, pm)
            return mod_target(v_inputs["s"], v_inputs["z"], v_inputs.get("seq_mask"), v_inputs.get("pair_mask"))
        if kind in ("pair_only", "esmfold2"):
            return mod_target(v_inputs["z"], v_inputs.get("pair_mask"))
        if v_inputs.get("return_z_first", False):
            return mod_target(v_inputs["z"], v_inputs["m"], v_inputs.get("msa_mask"), v_inputs.get("pair_mask"))
        return mod_target(v_inputs["m"], v_inputs["z"], v_inputs.get("msa_mask"), v_inputs.get("pair_mask"))
    return _call_orig_for_verify(state, kind, v_inputs)


def _eval_region_3way(
    tag: str,
    r_f32: torch.Tensor,
    r_stk: torch.Tensor,
    r_afm: torch.Tensor,
) -> tuple[bool, dict[str, Any], str]:
    c_afm, e_afm, fin_afm = _cos_and_rel_l2(r_f32, r_afm)
    c_stk, e_stk, fin_stk = _cos_and_rel_l2(r_f32, r_stk)
    if not (
        fin_afm and fin_stk
        and math.isfinite(c_afm) and math.isfinite(c_stk)
        and math.isfinite(e_afm) and math.isfinite(e_stk)
    ):
        return (
            False,
            {
                "cos_afm": 0.0,
                "cos_stock": 0.0,
                "rel_l2_afm": float("inf"),
                "rel_l2_stock": float("inf"),
                "passed": False,
            },
            f"{tag}_nonfinite",
        )
    rel_ok = e_afm <= max(_NONINF_REL_L2_FACTOR * e_stk, e_stk + _NONINF_REL_L2_ADD)
    cos_ok = c_afm >= min(_NONINF_COS_CAP, c_stk - _NONINF_COS_MARGIN)
    acc_ok = (e_stk >= _NONINF_STK_ACCURATE_THRESH) or (e_afm <= _NONINF_AFM_MAX_WHEN_STK_ACCURATE)
    ok = bool(rel_ok and cos_ok and acc_ok)
    entry = {
        "cos_afm": round(c_afm, 6),
        "cos_stock": round(c_stk, 6),
        "rel_l2_afm": round(e_afm, 6),
        "rel_l2_stock": round(e_stk, 6),
        "passed": ok,
    }
    return ok, entry, ("" if ok else f"{tag}_fp32_3way_inferior")


def _check_3way_non_inferiority(
    items: Sequence[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]],
) -> tuple[bool, dict[str, Any], str]:
    """Check strict non-inferiority of AFM vs Stock calibrated against FP32 oracle."""
    outputs_metrics: dict[str, dict[str, Any]] = {}
    all_ok = True
    fail_reason = ""
    def _summary_rank(entry: dict[str, Any]) -> tuple[int, float, float, float]:
        is_fail = 0 if entry.get("passed", True) else 1
        margin_pen = (entry["rel_l2_afm"] - entry["rel_l2_stock"]) if is_fail else 0.0
        return (is_fail, margin_pen, max(entry["rel_l2_stock"], entry["rel_l2_afm"]), entry["rel_l2_afm"])

    worst_score: tuple[int, float, float, float] = (-1, -1e30, -1e30, -1e30)
    summary_entry: dict[str, Any] = {
        "cos_afm": 1.0,
        "cos_stock": 1.0,
        "rel_l2_afm": 0.0,
        "rel_l2_stock": 0.0,
    }
    # Pass 1: Validate hard invariants (type, shape, dtype, 100% finiteness)
    # across ALL outputs before evaluating any numerical tolerances.
    for name, t_f32, t_stk, t_afm, _mask_opt in items:
        if not (
            isinstance(t_f32, torch.Tensor)
            and isinstance(t_stk, torch.Tensor)
            and isinstance(t_afm, torch.Tensor)
        ):
            return (
                False,
                {
                    "cos_afm": 0.0,
                    "cos_stock": 0.0,
                    "rel_l2_afm": float("inf"),
                    "rel_l2_stock": float("inf"),
                    "outputs": outputs_metrics,
                },
                f"{name}_not_tensor",
            )
        if t_stk.shape != t_afm.shape or t_f32.shape != t_stk.shape:
            return (
                False,
                {
                    "cos_afm": 0.0,
                    "cos_stock": 0.0,
                    "rel_l2_afm": float("inf"),
                    "rel_l2_stock": float("inf"),
                    "outputs": outputs_metrics,
                },
                f"{name}_shape_mismatch",
            )
        if t_stk.dtype != t_afm.dtype:
            return (
                False,
                {
                    "cos_afm": 0.0,
                    "cos_stock": 0.0,
                    "rel_l2_afm": float("inf"),
                    "rel_l2_stock": float("inf"),
                    "outputs": outputs_metrics,
                },
                f"{name}_dtype_mismatch",
            )
        for t_chk in (t_f32, t_stk, t_afm):
            if (t_chk.is_floating_point() or t_chk.is_complex()) and not bool(torch.isfinite(t_chk).all().item()):
                return (
                    False,
                    {
                        "cos_afm": 0.0,
                        "cos_stock": 0.0,
                        "rel_l2_afm": float("inf"),
                        "rel_l2_stock": float("inf"),
                        "outputs": outputs_metrics,
                    },
                    f"{name}_nonfinite",
                )

    for name, t_f32, t_stk, t_afm, mask_opt in items:
        ok, entry, rsn = _eval_region_3way(name, t_f32, t_stk, t_afm)
        outputs_metrics[name] = entry
        if rsn.endswith("_nonfinite"):
            return (
                False,
                {
                    "cos_afm": entry["cos_afm"],
                    "cos_stock": entry["cos_stock"],
                    "rel_l2_afm": entry["rel_l2_afm"],
                    "rel_l2_stock": entry["rel_l2_stock"],
                    "outputs": outputs_metrics,
                },
                rsn,
            )
        score = _summary_rank(entry)
        if score > worst_score:
            worst_score = score
            summary_entry = {
                "cos_afm": entry["cos_afm"],
                "cos_stock": entry["cos_stock"],
                "rel_l2_afm": entry["rel_l2_afm"],
                "rel_l2_stock": entry["rel_l2_stock"],
            }
        if not ok and all_ok:
            all_ok = False
            fail_reason = rsn

        if mask_opt is not None and mask_opt.numel() > 0:
            mb = mask_opt.detach().to(dtype=torch.bool)
            if mb.ndim == t_f32.ndim - 1:
                mb = mb.unsqueeze(-1).expand_as(t_f32)
            if mb.ndim == t_f32.ndim:
                if bool(mb.any().item()):
                    ok_v, ev, rv = _eval_region_3way(f"{name}_valid", t_f32[mb], t_stk[mb], t_afm[mb])
                    outputs_metrics[f"{name}_valid"] = ev
                    if rv.endswith("_nonfinite"):
                        return (
                            False,
                            {
                                "cos_afm": ev["cos_afm"],
                                "cos_stock": ev["cos_stock"],
                                "rel_l2_afm": ev["rel_l2_afm"],
                                "rel_l2_stock": ev["rel_l2_stock"],
                                "outputs": outputs_metrics,
                            },
                            rv,
                        )
                    sv = _summary_rank(ev)
                    if sv > worst_score:
                        worst_score = sv
                        summary_entry = {
                            "cos_afm": ev["cos_afm"],
                            "cos_stock": ev["cos_stock"],
                            "rel_l2_afm": ev["rel_l2_afm"],
                            "rel_l2_stock": ev["rel_l2_stock"],
                        }
                    if not ok_v and all_ok:
                        all_ok = False
                        fail_reason = rv
                if bool((~mb).any().item()):
                    ok_i, ei, ri = _eval_region_3way(f"{name}_masked", t_f32[~mb], t_stk[~mb], t_afm[~mb])
                    outputs_metrics[f"{name}_masked"] = ei
                    if ri.endswith("_nonfinite"):
                        return (
                            False,
                            {
                                "cos_afm": ei["cos_afm"],
                                "cos_stock": ei["cos_stock"],
                                "rel_l2_afm": ei["rel_l2_afm"],
                                "rel_l2_stock": ei["rel_l2_stock"],
                                "outputs": outputs_metrics,
                            },
                            ri,
                        )
                    si = _summary_rank(ei)
                    if si > worst_score:
                        worst_score = si
                        summary_entry = {
                            "cos_afm": ei["cos_afm"],
                            "cos_stock": ei["cos_stock"],
                            "rel_l2_afm": ei["rel_l2_afm"],
                            "rel_l2_stock": ei["rel_l2_stock"],
                        }
                    if not ok_i and all_ok:
                        all_ok = False
                        fail_reason = ri
    summary_entry["outputs"] = outputs_metrics
    return all_ok, summary_entry, fail_reason


def _run_fp32_oracle_context(
    device_type: str,
    run_fn: Callable[[], Any],
    *,
    enable_grad: bool = False,
) -> Any:
    is_cuda = device_type == "cuda"
    prev_matmul_tf32: bool | None = None
    prev_cudnn_tf32: bool | None = None
    if is_cuda and torch.cuda.is_available():
        try:
            prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:
            prev_matmul_tf32 = None
            prev_cudnn_tf32 = None
    try:
        grad_ctx = torch.enable_grad() if enable_grad else torch.no_grad()
        with torch.inference_mode(False), grad_ctx, torch.amp.autocast(device_type, enabled=False):
            return run_fn()
    finally:
        if prev_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _project_raw_atom_pair_bias(
    mod: nn.Module,
    state: _ConvertedModuleState,
    pb_in: torch.Tensor,
    arch: ArchitectureDescriptor,
) -> torch.Tensor | None:
    return _boltz2_plugin._project_raw_atom_pair_bias_from_tensors(
        state.extractor(mod),
        pb_in,
        n_blocks=int(arch.n_blocks),
        c_z=int(arch.C_z),
        w_q=int(arch.w_q or 32),
        w_k=int(arch.w_k or 128),
        eps_norm=float(arch.eps),
    )


_DIFF_HOIST_FROZEN_CACHE: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()


def _run_native_dispatch(
    state: _ConvertedModuleState,
    kind: str,
    inputs: Mapping[str, Any],
    *,
    save_for_bwd: bool,
) -> tuple[Any, int]:
    hint = getattr(_MASK_FLAG_HINT, "value", None)
    resolved_mask_flags = (
        int(hint[2])
        if (hint is not None and hint[0] == id(state) and hint[1] == id(inputs))
        else None
    )
    mod = state.mod_ref()
    assert mod is not None
    arch = state.desc.arch
    primary_t: torch.Tensor = inputs["a"] if kind in ("diffusion", "atom_transformer", "atom_swa_transformer") else inputs["z"]
    device = primary_t.device
    if device.type == "cpu":
        eff_arch = 0
    else:
        detected_arch = _detect_arch_id_for_device(device)
        if detected_arch is None:
            raise UnsupportedCudaArchError(
                f"Unsupported or unknown CUDA architecture for device {device}"
            )
        eff_arch = int(detected_arch)
    prec_pol = "bf16_ref" if device.type == "cpu" else "bf16"
    raw_atom_bias = kind == "atom_transformer" and not bool(
        int(state.slab_op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
    )
    raw_diff_hoist = (
        kind == "diffusion"
        and not bool(int(state.slab_op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
        and device.type == "cuda"
        and (
            _boltz2_plugin._has_diff_precompute_op()
            or bool(getattr(arch, "has_pair_norm_bias", False))
        )
    )
    slab_flags = (
        (int(state.slab_op_flags) | int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS))
        if raw_atom_bias
        else state.slab_op_flags
    )
    slab_c_z = 0 if raw_atom_bias else arch.C_z
    cur_epoch = _module_weight_epoch(mod)
    slab_key = (str(device), prec_pol, eff_arch, int(slab_flags))
    b_samples_pack = (
        (int(primary_t.shape[0]) if primary_t.ndim == 3 else 1)
        if kind in ("diffusion", "atom_transformer", "atom_swa_transformer")
        else 1
    )
    eff_st_tf = _infer_single_trans_factor(arch)
    has_asym_kw, asym_kw_name = _pack_accepts_asymmetric_single_tf()
    if (
        kind == "pairformer"
        and device.type == "cuda"
        and arch.C_s > 0
        and arch.single_trans_hidden > 0
        and eff_st_tf != arch.trans_factor
        and not has_asym_kw
    ):
        raise RuntimeError("asymmetric_single_trans_factor_unsupported")

    def _build_slab() -> torch.Tensor:
        w_dict = state.extractor(mod)
        if raw_atom_bias:
            w_dict = _boltz2_plugin._strip_raw_apb_pair_weights(w_dict)
        pack_kw: dict[str, Any] = dict(
            device=device,
            model_kind=int(arch.model_kind),
            op_flags=slab_flags,
            n_blocks=arch.n_blocks,
            c_z=slab_c_z,
            c_z_mid=arch.C_mid,
            c_s=arch.C_s,
            c_m=arch.C_m,
            h_tri=arch.H_tri,
            d_tri=arch.D_tri,
            h_s=arch.H_s,
            d_s=arch.D_s,
            h_m=arch.H_m,
            d_m=arch.D_m,
            trans_factor=arch.trans_factor,
            eps_norm=arch.eps,
            norm_has_offset=arch.norm_has_offset,
            arch_id=eff_arch,
            b_samples=b_samples_pack,
            c_opm=arch.C_opm if kind == "msa_module" else 0,
            attn_mask_bias=arch.attn_mask_bias,
            c_s_cond=arch.C_s_cond,
            norm_kind=int(_torch_ops.NormKind.RMS) if arch.norm_kind == "RMSNorm" else int(_torch_ops.NormKind.LAYER),
        )
        if kind == "pairformer" and has_asym_kw and eff_st_tf != arch.trans_factor:
            if asym_kw_name == "single_trans_factor":
                pack_kw["single_trans_factor"] = int(eff_st_tf)
            elif asym_kw_name == "single_trans_hidden":
                pack_kw["single_trans_hidden"] = int(arch.single_trans_hidden)
        return pack_pairformer_slab(w_dict, **pack_kw)

    entry: Any = None
    if not raw_diff_hoist:
        if (
            state.frozen_plan_valid
            and not state.frozen_has_versionless
            and state.frozen_plan_epoch == cur_epoch
            and state.frozen_mod_id == id(mod)
            and state.frozen_slab_entry is not None
            and state.frozen_slab_key == slab_key
        ):
            entry = state.frozen_slab_entry
            params_head = state.frozen_params_head
            state.cache.record_frozen_local_hit()
        else:
            params = list(mod.parameters())
            params_head = tuple(weakref.ref(p) for p in params[:4])
            if _is_capturing_on_tensor(primary_t):
                cached_entry = state.cache.get(
                    mod,
                    params,
                    device=device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(arch.model_kind),
                    op_flags=slab_flags,
                )
                if cached_entry is None:
                    raise _GraphCaptureUncachedSlabError(
                        "Lazy weight-slab packing is forbidden during CUDA Graph capture."
                    )
                entry = cached_entry
            else:
                entry = state.cache.get_or_build(
                    mod,
                    params,
                    device=device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(arch.model_kind),
                    op_flags=slab_flags,
                    allow_inference_cache=False,
                    builder=_build_slab,
                )
            if (
                state.frozen_plan_valid
                and not state.frozen_has_versionless
                and state.frozen_plan_epoch == cur_epoch
                and state.frozen_mod_id == id(mod)
            ):
                with state.lock:
                    state.frozen_slab_key = slab_key
                    state.frozen_slab_entry = entry
                    state.frozen_params_head = params_head
    ws = _get_non_inference_workspace(device)
    if save_for_bwd and kind not in ("diffusion", "atom_transformer", "atom_swa_transformer"):
        z_in_budget = inputs["z"]
        b_samples_budget = (
            int(z_in_budget.shape[0])
            if (z_in_budget.ndim == 4 and int(z_in_budget.shape[0]) > 1)
            else 1
        )
        n_passes_budget = (
            max(1, int(inputs.get("_n_passes", 1)))
            if kind in ("pair_only", "esmfold2")
            else 1
        )
        min_t0_budget = _compute_pf_t0_tape_bytes(
            num_blocks=arch.n_blocks,
            seq_len=int(z_in_budget.shape[-2]),
            c_z=arch.C_z,
            c_s=arch.C_s if kind == "pairformer" else 0,
            has_single=(kind == "pairformer" and bool(slab_flags & int(OpFlag.SINGLE_APB))),
            b_samples=b_samples_budget,
        ) * n_passes_budget
        budget_b = resolve_pf_vram_budget_bytes(
            state.vram_tape_budget_gb,
            device,
            min_t0_bytes=min_t0_budget,
        )
    else:
        budget_b = 0
    hits_before = sum(get_native_pf_hit_counts().values())

    if kind == "atom_transformer":
        a_t: torch.Tensor = inputs["a"]
        s_cond_t: torch.Tensor = inputs["s_cond"]
        pb_t: torch.Tensor = inputs["pair_bias"]
        am_raw = inputs.get("atom_mask")
        a_squeezed = a_t.ndim == 2
        use_bf16 = device.type == "cuda" and bf16_denoiser_enabled()
        a_in = a_t.to(dtype=torch.bfloat16) if (use_bf16 and a_t.dtype == torch.float32) else a_t
        s_in = s_cond_t.to(dtype=torch.bfloat16) if (use_bf16 and s_cond_t.dtype == torch.float32) else s_cond_t
        if raw_atom_bias:
            hoist_cache = _boltz2_plugin._get_pair_bias_hoist_cache()
            hoisted = _boltz2_plugin._hoist_cache_get_or_compute(
                hoist_cache,
                mod,
                f"convert_atom_raw_precomp:{int(arch.n_blocks)}:{int(arch.H_s)}:{arch.eps}",
                pb_t,
                lambda: _project_raw_atom_pair_bias(
                    mod,
                    state,
                    pb_t.to(dtype=torch.bfloat16) if (use_bf16 and pb_t.dtype == torch.float32) else pb_t,
                    arch,
                ),
                slab=entry.slab,
                use_e4m3=False,
                n_blocks=int(arch.n_blocks),
                h_s=int(arch.H_s),
                allow_inference=_boltz2_plugin.hoist_inference_tensors_enabled(),
                source_layout=0,
                allow_parent_scope=False,
            )
            if hoisted is None:
                raise RuntimeError("atom_raw_pair_bias_projection_failed")
            pb_in = hoisted[0] if isinstance(hoisted, tuple) else hoisted
        else:
            pb_in = pb_t.to(dtype=torch.bfloat16) if (use_bf16 and pb_t.dtype == torch.float32) else pb_t
        if a_squeezed:
            a_in = a_in.unsqueeze(0)
            if s_in.ndim == 2:
                s_in = s_in.unsqueeze(0)
            if am_raw is not None and am_raw.ndim == 1:
                am_raw = am_raw.unsqueeze(0)
        am_arg = torch.empty((0,), dtype=torch.uint8, device=device) if am_raw is None else am_raw
        a_out = _torch_ops.atom_transformer_fwd(
            a_in,
            s_in,
            pb_in,
            am_arg,
            entry.slab,
            ws,
            op_flags=int(slab_flags),
            n_blocks=int(arch.n_blocks),
            h_s=int(arch.H_s),
            d_s=int(arch.D_s),
            w_q=int(arch.w_q or 32),
            w_k=int(arch.w_k or 128),
            single_trans_hidden=int(arch.single_trans_hidden),
            eps_norm=float(arch.eps),
            attn_mask_bias=float(arch.attn_mask_bias),
        )
        if a_squeezed and isinstance(a_out, torch.Tensor) and a_out.ndim == 3 and int(a_out.shape[0]) == 1:
            a_out = a_out.squeeze(0)
        if isinstance(a_out, torch.Tensor) and a_out.dtype != a_t.dtype:
            a_out = a_out.to(dtype=a_t.dtype)
        hits_after = sum(get_native_pf_hit_counts().values())
        return a_out, hits_after - hits_before

    if kind == "atom_swa_transformer":
        a_t = inputs["a"]
        mod6_t: torch.Tensor = inputs["mod_6way"]
        rc_raw = inputs.get("rope_cos")
        rs_raw = inputs.get("rope_sin")
        am_raw = inputs.get("atom_mask")
        use_bf16 = device.type == "cuda" and bf16_denoiser_enabled()
        a_in = a_t.to(dtype=torch.bfloat16) if (use_bf16 and a_t.dtype == torch.float32) else a_t
        m_in = mod6_t.to(dtype=torch.bfloat16) if (use_bf16 and mod6_t.dtype == torch.float32) else mod6_t
        rc_arg = torch.empty((0,), dtype=torch.float32, device=device) if rc_raw is None else rc_raw
        rs_arg = torch.empty((0,), dtype=torch.float32, device=device) if rs_raw is None else rs_raw
        am_arg = torch.empty((0,), dtype=torch.uint8, device=device) if am_raw is None else am_raw
        a_out = _torch_ops.atom_swa_transformer_fwd(
            a_in,
            m_in,
            rc_arg,
            rs_arg,
            am_arg,
            entry.slab,
            ws,
            op_flags=int(slab_flags),
            n_blocks=int(arch.n_blocks),
            h_s=int(arch.H_s),
            d_s=int(arch.D_s),
            half_window=64,
            single_trans_hidden=int(arch.single_trans_hidden),
            eps_norm=float(arch.eps),
        )
        if isinstance(a_out, torch.Tensor) and a_out.dtype != a_t.dtype:
            a_out = a_out.to(dtype=a_t.dtype)
        hits_after = sum(get_native_pf_hit_counts().values())
        return a_out, hits_after - hits_before

    if kind == "diffusion":
        a_t = inputs["a"]
        s_cond_t = inputs["s_cond"]
        z_bias_t: torch.Tensor = inputs["z_bias"]
        sm_raw = inputs.get("seq_mask")
        bsz = int(a_t.shape[0])
        seq_len = int(a_t.shape[1])
        c_s_cond_in = int(s_cond_t.shape[-1])
        precomp_bias = bool(slab_flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
        cast_bf16 = device.type == "cuda" and bf16_denoiser_enabled()
        eff_fusion_in = bool(inputs.get("_enable_efficient_fusion", False))
        a_in = a_t.to(dtype=torch.bfloat16) if (cast_bf16 and a_t.dtype == torch.float32) else a_t
        s_in = s_cond_t.to(dtype=torch.bfloat16) if (cast_bf16 and s_cond_t.dtype == torch.float32) else s_cond_t

        def _materialize_convert_z() -> torch.Tensor:
            zt = z_bias_t.to(dtype=torch.bfloat16) if (cast_bf16 and z_bias_t.dtype == torch.float32) else z_bias_t
            if not precomp_bias and eff_fusion_in:
                if zt.ndim == 3 and tuple(int(d) for d in zt.shape) == (arch.C_z, seq_len, seq_len):
                    zt = zt.permute(1, 2, 0).contiguous()
                elif zt.ndim == 4 and tuple(int(d) for d in zt.shape) == (1, arch.C_z, seq_len, seq_len):
                    zt = zt.permute(0, 2, 3, 1).contiguous()
            return zt

        if resolved_mask_flags is not None:
            mask_flags = int(resolved_mask_flags)
        elif sm_raw is None:
            mask_flags = int(OpFlag.MASK_ALL_VALID)
        else:
            sk = _boltz2_plugin._classify_single_mask_all_valid(sm_raw)
            mask_flags = int(OpFlag.MASK_ALL_VALID) if sk == "all_valid" else 0
        call_flags, bias_layout, _scond_mode, use_scond_bcast = _diff_dispatch_meta(
            arch, slab_flags, inputs, mask_flags=mask_flags
        )
        eff_norm_kind = (
            int(_torch_ops.NormKind.RMS) if arch.norm_kind == "RMSNorm" else int(_torch_ops.NormKind.LAYER)
        )
        dispatch_slab: Any = entry.slab if entry is not None else None
        z_in: Any = None
        eb_raw = inputs.get("extra_attn_bias")

        def _materialize_convert_eb() -> Any:
            if eb_raw is None:
                return None
            return eb_raw.to(dtype=a_in.dtype) if eb_raw.dtype != a_in.dtype else eb_raw

        def _ensure_raw_diff_entry() -> Any:
            nonlocal entry
            if entry is not None:
                return entry
            if (
                state.frozen_plan_valid
                and not state.frozen_has_versionless
                and state.frozen_plan_epoch == cur_epoch
                and state.frozen_mod_id == id(mod)
                and state.frozen_slab_entry is not None
                and state.frozen_slab_key == slab_key
            ):
                entry = state.frozen_slab_entry
                return entry
            p_list = list(mod.parameters())
            if _is_capturing_on_tensor(primary_t):
                c_ent = state.cache.get(
                    mod,
                    p_list,
                    device=device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(arch.model_kind),
                    op_flags=slab_flags,
                )
                if c_ent is None:
                    raise _GraphCaptureUncachedSlabError(
                        "Lazy weight-slab packing is forbidden during CUDA Graph capture."
                    )
                entry = c_ent
            else:
                entry = state.cache.get_or_build(
                    mod,
                    p_list,
                    device=device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(arch.model_kind),
                    op_flags=slab_flags,
                    allow_inference_cache=False,
                    builder=_build_slab,
                )
            return entry

        has_pn_bias = (not precomp_bias) and bool(getattr(arch, "has_pair_norm_bias", False))
        want_hoist = (eb_raw is not None) or raw_diff_hoist
        if want_hoist:
            hoist_cache = _boltz2_plugin._get_pair_bias_hoist_cache()
            if precomp_bias and bias_layout in ("shared_bias_3d", "shared_bias_4d"):
                hoisted = _boltz2_plugin._hoist_cache_get_or_compute(
                    hoist_cache,
                    mod,
                    f"convert_diff_shared_fold:{int(slab_flags)}:{a_in.dtype}",
                    z_bias_t,
                    lambda: _boltz2_plugin._fold_extra_attn_bias(
                        _materialize_convert_z()[0] if bias_layout == "shared_bias_4d" else _materialize_convert_z(),
                        _materialize_convert_eb(),
                    ),
                    extra_attn_bias=eb_raw,
                    slab=entry.slab if entry is not None else None,
                    use_e4m3=False,
                    n_blocks=arch.n_blocks,
                    h_s=arch.H_s,
                    allow_inference=_boltz2_plugin.hoist_inference_tensors_enabled(),
                    source_layout=2,
                )
                if hoisted is None:
                    raise RuntimeError("extra_attn_bias_precompute_failed")
                z_in = hoisted[0] if isinstance(hoisted, tuple) else hoisted
            else:
                precomp_flags = (
                    int(slab_flags) | int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
                    if precomp_bias
                    else int(slab_flags)
                )
                precomp_slab_flags = int(slab_flags) | int(
                    OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS
                )
                stripped_slab_key = (str(device), prec_pol, eff_arch, int(precomp_slab_flags))
                if precomp_bias:
                    src_layout: int | None = (
                        2
                        if (
                            z_bias_t.ndim == 4
                            and int(z_bias_t.shape[0]) == int(arch.n_blocks)
                            and int(z_bias_t.shape[1]) == int(arch.H_s)
                        )
                        else 1
                    )
                    proj_slab_v2 = None
                    proj_flags_v2 = 0
                    snap_params: tuple[Any, ...] = ()
                else:
                    fb = _DIFF_HOIST_FROZEN_CACHE.get(mod)
                    if (
                        fb is not None
                        and fb["key"] == stripped_slab_key
                        and _boltz2_plugin._diff_param_snapshot_valid(
                            mod, fb["epoch"], fb["params"], fb["tokens"]
                        )
                    ):
                        snap_params = fb["params"]
                        snap_tokens = fb["tokens"]
                        proj_info = fb["proj_info"]
                    else:
                        snap_params, snap_tokens = _boltz2_plugin._collect_diff_param_snapshot(mod)
                        proj_info = None
                        fb = {
                            "key": stripped_slab_key,
                            "epoch": cur_epoch,
                            "params": snap_params,
                            "tokens": snap_tokens,
                            "proj_info": None,
                            "stripped_entry": None,
                        }
                        _DIFF_HOIST_FROZEN_CACHE[mod] = fb
                    if proj_info is None:
                        proj_info = _boltz2_plugin._get_or_build_diff_bias_proj_slab_v2(
                            mod,
                            lambda: state.extractor(mod),
                            n_blocks=arch.n_blocks,
                            c_z=arch.C_z,
                            h_s=arch.H_s,
                            norm_kind=eff_norm_kind,
                            eps_norm=arch.eps,
                            device=device,
                            arch_id=eff_arch,
                            param_tokens=snap_tokens,
                            epoch=cur_epoch,
                        )
                        if proj_info is not None:
                            fb["proj_info"] = proj_info
                    proj_slab_v2 = proj_info[0] if proj_info is not None else None
                    proj_flags_v2 = proj_info[1] if proj_info is not None else 5
                    if has_pn_bias and (proj_slab_v2 is None or not (int(proj_flags_v2) & 2)):
                        raise _PairNormBiasRequiresPrecompError("pair_norm_bias_requires_precomp")
                    src_layout = 0 if proj_slab_v2 is not None else None

                def _compute_convert_hoist() -> Any:
                    z_mat = _materialize_convert_z()
                    call_src_layout = src_layout
                    if precomp_bias and bias_layout == "packed_channels_last":
                        z_mat = repack_boltz2_packed_bias(z_mat, arch.n_blocks, arch.H_s)
                        call_src_layout = 2
                    elif precomp_bias and bias_layout == "shared_bias_4d":
                        z_mat = z_mat[0]
                    w_slab_arg = None if (proj_slab_v2 is not None or precomp_bias) else _ensure_raw_diff_entry().slab
                    return _boltz2_plugin._try_diff_precompute_biases(
                        z_mat,
                        w_slab_arg,
                        ws,
                        model_kind=int(ModelKind.DIFFUSION),
                        op_flags=precomp_flags,
                        n_blocks=arch.n_blocks,
                        h_s=arch.H_s,
                        eps_norm=arch.eps,
                        use_e4m3=False,
                        extra_attn_bias=_materialize_convert_eb(),
                        projection_slab=proj_slab_v2,
                        source_layout=call_src_layout,
                        z_channels=arch.C_z if proj_slab_v2 is not None else 0,
                        proj_flags=proj_flags_v2,
                        norm_kind=eff_norm_kind,
                        mask_bias=arch.attn_mask_bias,
                    )

                hoisted = _boltz2_plugin._hoist_cache_get_or_compute(
                    hoist_cache,
                    mod,
                    f"convert_diff_precomp:{int(precomp_flags)}:{arch.eps}:{eff_norm_kind}",
                    z_bias_t,
                    _compute_convert_hoist,
                    extra_attn_bias=eb_raw,
                    slab=proj_slab_v2 if proj_slab_v2 is not None else (entry.slab if entry is not None else None),
                    use_e4m3=False,
                    n_blocks=arch.n_blocks,
                    h_s=arch.H_s,
                    allow_inference=_boltz2_plugin.hoist_inference_tensors_enabled(),
                    source_layout=src_layout,
                )
                if hoisted is None:
                    if has_pn_bias:
                        raise _PairNormBiasRequiresPrecompError("pair_norm_bias_requires_precomp")
                    if eb_raw is not None:
                        raise RuntimeError("extra_attn_bias_precompute_failed")
                elif precomp_bias:
                    z_in = hoisted[0] if isinstance(hoisted, tuple) else hoisted
                    call_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
                else:
                    fb = _DIFF_HOIST_FROZEN_CACHE.get(mod)
                    stripped_entry = fb["stripped_entry"] if (fb is not None and fb["key"] == stripped_slab_key) else None
                    if stripped_entry is None:
                        stripped_pack_kw: dict[str, Any] = dict(
                            device=device,
                            model_kind=int(arch.model_kind),
                            op_flags=precomp_slab_flags,
                            n_blocks=arch.n_blocks,
                            c_z=0,
                            c_z_mid=arch.C_mid,
                            c_s=arch.C_s,
                            c_m=arch.C_m,
                            h_tri=arch.H_tri,
                            d_tri=arch.D_tri,
                            h_s=arch.H_s,
                            d_s=arch.D_s,
                            h_m=arch.H_m,
                            d_m=arch.D_m,
                            trans_factor=arch.trans_factor,
                            eps_norm=arch.eps,
                            norm_has_offset=arch.norm_has_offset,
                            arch_id=eff_arch,
                            b_samples=b_samples_pack,
                            c_opm=0,
                            attn_mask_bias=arch.attn_mask_bias,
                            c_s_cond=arch.C_s_cond,
                            norm_kind=eff_norm_kind,
                        )
                        is_cap = _is_capturing_on_tensor(primary_t)
                        stripped_entry = _boltz2_plugin._get_or_build_stripped_diff_precomp_slab(
                            mod,
                            snap_params if snap_params else list(mod.parameters()),
                            lambda: state.extractor(mod),
                            cache=state.cache,
                            pack_fn=pack_pairformer_slab,
                            pack_kwargs=stripped_pack_kw,
                            device=device,
                            arch_id=eff_arch,
                            precision_policy=prec_pol,
                            model_kind=int(arch.model_kind),
                            precomp_slab_flags=precomp_slab_flags,
                            allow_inference_cache=False,
                            capturing=is_cap,
                        )
                        if stripped_entry is not None and not is_cap and fb is not None and fb["key"] == stripped_slab_key:
                            fb["stripped_entry"] = stripped_entry
                    if stripped_entry is not None:
                        z_in = hoisted[0] if isinstance(hoisted, tuple) else hoisted
                        call_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
                        dispatch_slab = stripped_entry.slab
                    elif has_pn_bias:
                        raise _PairNormBiasRequiresPrecompError("pair_norm_bias_requires_precomp")
                    elif eb_raw is not None:
                        raise RuntimeError("extra_attn_bias_precompute_failed")

        if dispatch_slab is None and has_pn_bias:
            raise _PairNormBiasRequiresPrecompError("pair_norm_bias_requires_precomp")
        if dispatch_slab is None:
            dispatch_slab = _ensure_raw_diff_entry().slab
        if z_in is None:
            z_in = _materialize_convert_z()
            if precomp_bias and bias_layout == "packed_channels_last":
                z_in = repack_boltz2_packed_bias(z_in, arch.n_blocks, arch.H_s)
            elif precomp_bias and bias_layout == "shared_bias_4d":
                z_in = z_in[0]
        if use_scond_bcast:
            s_arg = s_in
        elif s_in.ndim == 2:
            s_exp = s_in.unsqueeze(0)
            s_arg = s_exp.expand(bsz, seq_len, c_s_cond_in).contiguous() if bsz > 1 else s_exp.contiguous()
        elif s_in.ndim == 3 and int(s_in.shape[0]) == 1 and bsz > 1:
            s_arg = s_in.expand(bsz, seq_len, c_s_cond_in).contiguous()
        else:
            s_arg = s_in
        sm_arg = torch.empty((0,), dtype=torch.uint8, device=device) if sm_raw is None else sm_raw
        a_out, _ = torch.ops.ariax_formers.diff_transformer_fwd(
            a_in,
            s_arg,
            z_in,
            sm_arg,
            dispatch_slab,
            ws,
            int(ModelKind.DIFFUSION),
            call_flags,
            arch.n_blocks,
            arch.H_s,
            arch.D_s,
            arch.single_trans_hidden,
            arch.eps,
            arch.attn_mask_bias,
            False,
            None,
            c_s_cond_in,
            eff_norm_kind,
        )
        dt_key = _input_dtype_key(kind, inputs)
        exp_dts = state.expected_out_dtypes_by_key.get(dt_key)
        if exp_dts is not None and len(exp_dts) >= 1 and isinstance(a_out, torch.Tensor) and a_out.dtype != exp_dts[0]:
            a_out = a_out.to(dtype=exp_dts[0])
        elif isinstance(a_out, torch.Tensor) and a_out.dtype != a_t.dtype:
            a_out = a_out.to(dtype=a_t.dtype)
        out_diff_val: Any = (a_out, []) if bool(getattr(arch, "returns_tuple", False)) else a_out
        hits_after = sum(get_native_pf_hit_counts().values())
        return out_diff_val, hits_after - hits_before

    z: torch.Tensor = inputs["z"]
    dt_key = _input_dtype_key(kind, inputs)
    exp_dts = state.expected_out_dtypes_by_key.get(dt_key)

    if kind == "pairformer":
        s: torch.Tensor = inputs["s"]
        sm_raw = inputs.get("seq_mask")
        pm_raw = inputs.get("pair_mask")
        sm_was_none = sm_raw is None
        pm_was_none = pm_raw is None
        s_in = s.to(dtype=torch.bfloat16) if (device.type == "cuda" and s.dtype == torch.float32) else s
        z_in = z.to(dtype=torch.bfloat16) if (device.type == "cuda" and z.dtype == torch.float32) else z
        sm = torch.ones(s_in.shape[:-1], dtype=s_in.dtype, device=device) if sm_raw is None else sm_raw
        pm = torch.ones(z_in.shape[:-1], dtype=z_in.dtype, device=device) if pm_raw is None else pm_raw
        if resolved_mask_flags is not None:
            mask_flags = int(resolved_mask_flags)
        else:
            mask_flags, mask_class = _boltz2_plugin._resolve_op_mask_flags_and_class(
                pair_mask=pm,
                seq_mask=sm,
                pair_mask_was_none=pm_was_none,
                seq_mask_was_none=sm_was_none,
                has_seq_mask=True,
                allow_uncached_inference_scan=True,
            )
            if not _boltz2_plugin._is_pair_mask_supported_for_native(mask_class):
                raise _UnsupportedPairMaskError(f"Unsupported pair_mask class {mask_class!r} for native pairformer dispatch")
        call_flags = slab_flags | mask_flags
        if mask_flags != int(OpFlag.MASK_ALL_VALID):
            call_flags |= int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)
        eb_opt = inputs.get("extra_attn_bias")
        eb_kw: dict[str, Any] = {}
        if eb_opt is not None:
            kw_name = _pairformer_extra_attn_bias_kwarg()
            if kw_name is None:
                raise RuntimeError("pairformer_fwd does not expose extra_single_attn_bias yet")
            eb_kw[kw_name] = eb_opt
        s_out, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
            s_in, z_in, sm, pm, entry.slab, ws,
            int(arch.model_kind), call_flags, arch.n_blocks, arch.C_mid,
            arch.H_tri, arch.D_tri, arch.H_s, arch.D_s,
            arch.pair_trans_hidden, arch.single_trans_hidden,
            arch.eps, arch.attn_mask_bias, arch.norm_has_offset, save_for_bwd, budget_b,
            **eb_kw,
        )
        exp_s_dt = exp_dts[0] if (exp_dts is not None and len(exp_dts) >= 2) else s.dtype
        exp_z_dt = exp_dts[1] if (exp_dts is not None and len(exp_dts) >= 2) else z.dtype
        if isinstance(s_out, torch.Tensor) and s_out.dtype != exp_s_dt:
            s_out = s_out.to(dtype=exp_s_dt)
        if isinstance(z_out, torch.Tensor) and z_out.dtype != exp_z_dt:
            z_out = z_out.to(dtype=exp_z_dt)
        hits_after = sum(get_native_pf_hit_counts().values())
        return (s_out, z_out), hits_after - hits_before

    if kind in ("pair_only", "esmfold2"):
        pm_raw = inputs.get("pair_mask")
        pm_was_none = pm_raw is None
        z_in = z.to(dtype=torch.bfloat16) if (device.type == "cuda" and z.dtype == torch.float32) else z
        if pm_raw is None:
            pm = torch.ones(z_in.shape[:-1], dtype=z_in.dtype, device=device)
        else:
            pm = _promote_pair_only_mask(pm_raw, z_in, target_dtype=z_in.dtype)
        if resolved_mask_flags is not None:
            mask_flags = int(resolved_mask_flags)
        else:
            mask_flags, mask_class = _boltz2_plugin._resolve_op_mask_flags_and_class(
                pair_mask=pm,
                pair_mask_was_none=pm_was_none,
                has_seq_mask=False,
                allow_separable_padded=False,
                allow_uncached_inference_scan=True,
            )
            if not _boltz2_plugin._is_pair_mask_supported_for_native(mask_class):
                raise _UnsupportedPairMaskError(f"Unsupported pair_mask class {mask_class!r} for native pair_only dispatch")
        call_flags = slab_flags | mask_flags
        if mask_flags != int(OpFlag.MASK_ALL_VALID):
            call_flags |= int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)
        n_passes = max(1, int(inputs.get("_n_passes", 1)))
        z_out = z_in
        if save_for_bwd:
            empty_s_dtype = torch.bfloat16 if z_in.dtype == torch.float32 else z_in.dtype
            empty_s = torch.empty((0,), dtype=empty_s_dtype, device=device)
            empty_sm = torch.empty((0,), dtype=z_in.dtype, device=device)
            pf_flags = call_flags & ~int(OpFlag.SINGLE_APB)
            pass_budget_b = (budget_b // n_passes) if (budget_b > 0 and n_passes > 1) else budget_b
            for _ in range(n_passes):
                _, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                    empty_s, z_out, empty_sm, pm, entry.slab, ws,
                    int(arch.model_kind), pf_flags,
                    arch.n_blocks, arch.C_mid,
                    arch.H_tri, arch.D_tri, 0, 0,
                    arch.pair_trans_hidden, 0,
                    arch.eps, arch.attn_mask_bias, arch.norm_has_offset, True, pass_budget_b,
                )
        else:
            for _ in range(n_passes):
                z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
                    z_out, pm, entry.slab, ws,
                    int(arch.model_kind), call_flags, arch.n_blocks, arch.C_mid,
                    arch.H_tri, arch.D_tri, arch.pair_trans_hidden,
                    arch.eps, arch.norm_has_offset, False, 0,
                )
        exp_z_dt = exp_dts[0] if (exp_dts is not None and len(exp_dts) >= 1) else z.dtype
        if isinstance(z_out, torch.Tensor) and z_out.dtype != exp_z_dt:
            z_out = z_out.to(dtype=exp_z_dt)
        hits_after = sum(get_native_pf_hit_counts().values())
        if bool(inputs.get("return_none_s_tuple", False)):
            return (None, z_out), hits_after - hits_before
        return z_out, hits_after - hits_before

    # msa_module
    m: torch.Tensor = inputs["m"]
    mm_raw = inputs.get("msa_mask")
    pm_raw = inputs.get("pair_mask")
    mm_was_none = mm_raw is None
    pm_was_none = pm_raw is None
    cast_m_bf16 = device.type == "cuda" and m.dtype == torch.float32
    cast_z_bf16 = device.type == "cuda" and z.dtype == torch.float32
    m_in = m.to(dtype=torch.bfloat16) if cast_m_bf16 else m
    z_in = z.to(dtype=torch.bfloat16) if cast_z_bf16 else z
    if mm_raw is None:
        mm = torch.ones(m_in.shape[:-1], dtype=m_in.dtype, device=device)
        mm._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    else:
        mm = mm_raw
    pm = torch.ones(z_in.shape[:-1], dtype=z_in.dtype, device=device) if pm_raw is None else pm_raw
    if resolved_mask_flags is not None:
        mask_flags = int(resolved_mask_flags)
    else:
        mask_flags, mask_class = _boltz2_plugin._resolve_op_mask_flags_and_class(
            pair_mask=pm,
            msa_mask=mm,
            pair_mask_was_none=pm_was_none,
            msa_mask_was_none=mm_was_none,
            has_msa_mask=True,
            allow_separable_padded=False,
            allow_uncached_inference_scan=True,
        )
        if not _boltz2_plugin._is_pair_mask_supported_for_native(mask_class):
            raise _UnsupportedPairMaskError(f"Unsupported pair_mask class {mask_class!r} for native msa_module dispatch")
    call_flags = slab_flags | mask_flags
    if mask_flags != int(OpFlag.MASK_ALL_VALID):
        call_flags |= int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)
    m_out, z_out, _ = torch.ops.ariax_formers.msa_module_fwd(
        m_in, z_in, mm, pm, entry.slab, ws,
        int(ModelKind.MSA_PAIRFORMER), call_flags, arch.n_blocks, arch.C_mid,
        arch.C_opm, arch.H_tri, arch.D_tri, arch.H_m, arch.D_m,
        arch.pair_trans_hidden, arch.msa_trans_hidden,
        arch.eps, 1e-3, arch.norm_has_offset, False,
    )
    if bool(inputs.get("return_z_only", False)):
        exp0 = exp_dts[0] if (exp_dts is not None and len(exp_dts) >= 1) else z.dtype
        if isinstance(z_out, torch.Tensor) and z_out.dtype != exp0:
            z_out = z_out.to(dtype=exp0)
        hits_after = sum(get_native_pf_hit_counts().values())
        return z_out, hits_after - hits_before
    ret_z_first = bool(inputs.get("return_z_first", False))
    if ret_z_first:
        out0, out1 = z_out, m_out
        def_dt0, def_dt1 = z.dtype, m.dtype
    else:
        out0, out1 = m_out, z_out
        def_dt0, def_dt1 = m.dtype, z.dtype
    exp0 = exp_dts[0] if (exp_dts is not None and len(exp_dts) >= 2) else def_dt0
    exp1 = exp_dts[1] if (exp_dts is not None and len(exp_dts) >= 2) else def_dt1
    if isinstance(out0, torch.Tensor) and out0.dtype != exp0:
        out0 = out0.to(dtype=exp0)
    if isinstance(out1, torch.Tensor) and out1.dtype != exp1:
        out1 = out1.to(dtype=exp1)
    hits_after = sum(get_native_pf_hit_counts().values())
    return (out0, out1), hits_after - hits_before


def _call_orig_for_verify(
    state: _ConvertedModuleState,
    kind: str,
    v_inputs: Mapping[str, Any],
) -> Any:
    orig_fn = state.get_orig_forward()
    if orig_fn is None:
        raise RuntimeError("Original forward callable is no longer available")
    if v_inputs.get("is_opendde_dict_msa", False):
        cur_mod = state.mod_ref()
        if cur_mod is None:
            raise RuntimeError("Module is no longer available")
        return _run_opendde_msa_blocks(cur_mod, v_inputs)
    rebuilt = _rebuild_orig_call(v_inputs)
    if rebuilt is not None:
        c_args, c_kwargs = rebuilt
        return orig_fn(*c_args, **_sanitize_optional_kernel_kwargs(c_kwargs))
    if kind == "diffusion":
        return _call_diffusion_target(orig_fn, v_inputs)
    if kind == "pairformer":
        if state.arg_style == "protenix_pf":
            kw: dict[str, Any] = {"pair_mask": v_inputs.get("pair_mask")}
            if v_inputs.get("seq_mask") is not None and (
                state.orig_sig is None or "seq_mask" in state.orig_sig.parameters
            ):
                kw["seq_mask"] = v_inputs.get("seq_mask")
            return orig_fn(v_inputs["s"], v_inputs["z"], **kw)
        if state.arg_style == "openfold3":
            sm = v_inputs.get("seq_mask")
            pm = v_inputs.get("pair_mask")
            if state.orig_sig is not None and "si" in state.orig_sig.parameters:
                if "single_mask" in state.orig_sig.parameters:
                    return orig_fn(v_inputs["s"], v_inputs["z"], single_mask=sm, zij_mask=pm)
                return orig_fn(v_inputs["s"], v_inputs["z"], si_mask=sm, zij_mask=pm)
            return orig_fn(v_inputs["s"], v_inputs["z"], sm, pm)
        return orig_fn(v_inputs["s"], v_inputs["z"], v_inputs.get("seq_mask"), v_inputs.get("pair_mask"))
    if kind in ("pair_only", "esmfold2"):
        return orig_fn(v_inputs["z"], v_inputs.get("pair_mask"))
    if v_inputs.get("return_z_first", False):
        return orig_fn(v_inputs["z"], v_inputs["m"], v_inputs.get("msa_mask"), v_inputs.get("pair_mask"))
    return orig_fn(v_inputs["m"], v_inputs["z"], v_inputs.get("msa_mask"), v_inputs.get("pair_mask"))


def _verify_first_use(
    state: _ConvertedModuleState,
    kind: str,
    inputs: Mapping[str, Any],
    *,
    verify_bwd: bool,
) -> tuple[bool, dict[str, Any], int]:
    """Run Stage 3 numerical verification against ``_orig_forward``.

    Uses fast cheap direct comparison (AFM vs Stock) first on a cropped
    sub-sequence (``L_crop = min(L, 64)``). Only if direct comparison fails a
    numerical mismatch (not non-finite, shape, or dtype mismatch) does it run
    an OOM-safe 3-way FP32-calibrated non-inferiority gate on ``min(L, 64)``
    (or ``min(L, 32)`` for deep stacks ``n_blocks >= 48`` when ``L > 64``).
    Optional backward verification is always cropped to ``min(L, 32)`` and
    releases all temporaries before returning.
    """
    z_full: torch.Tensor = inputs["a"] if kind in ("diffusion", "atom_transformer", "atom_swa_transformer") else inputs["z"]
    orig_len = int(z_full.shape[-2])
    n_blocks = int(state.desc.arch.n_blocks)
    is_cuda = z_full.device.type == "cuda"
    capturing = _is_capturing_on_tensor(z_full)
    fwd_crop = _crop_verify_len(orig_len, n_blocks, for_fp32=False, for_bwd=False)
    diff_precomp_opt = (
        bool(int(state.slab_op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
        if kind == "diffusion"
        else None
    )
    v_in, _was_sliced = _slice_verify_inputs(
        kind,
        inputs,
        max_seq_len=_MAX_VERIFY_SEQ_LEN,
        slice_seq_len=fwd_crop,
        precomp_bias=diff_precomp_opt,
    )
    z_v: torch.Tensor = v_in["a"] if kind in ("diffusion", "atom_transformer", "atom_swa_transformer") else v_in["z"]
    pm_v = v_in.get("pair_mask")
    sm_v = v_in.get("seq_mask")
    hit_delta = 0
    metrics: dict[str, Any] = {
        "was_sliced": _was_sliced,
        "verify_seq_len": int(z_v.shape[-2]),
        "verify_mode": "direct",
        "verify_status": "pending",
    }
    ref_out: Any = None
    nat_out: Any = None
    fp32_out: Any = None
    mod_fp32: nn.Module | None = None
    is_cloned = False
    v_3w: dict[str, Any] | None = None
    ref_3w: Any = None
    nat_3w: Any = None
    direct_metrics: dict[str, Any] = {}
    fp32_metrics: dict[str, Any] = {}

    def _compare_fwd_direct(
        r_out: Any,
        n_out: Any,
        sm_cmp: torch.Tensor | None,
        pm_cmp: torch.Tensor | None,
        cos_min: float,
        rel_l2_max: float,
    ) -> tuple[bool, dict[str, Any]]:
        m_out: dict[str, Any] = {}
        struct_ok, struct_reason = verify_output_structure(r_out, n_out)
        if not struct_ok:
            return False, {"reason": f"output_structure_mismatch:{struct_reason}", **m_out}
        pairs: list[tuple[str, Any, Any, torch.Tensor | None]]
        if kind == "pairformer":
            if not (isinstance(r_out, tuple) and len(r_out) == 2 and isinstance(n_out, tuple) and len(n_out) == 2):
                return False, {"reason": "output_structure_mismatch:unexpected_output_tuple"}
            pairs = [
                ("s", r_out[0], n_out[0], sm_cmp),
                ("z", r_out[1], n_out[1], pm_cmp),
            ]
        elif kind in ("diffusion", "atom_transformer", "atom_swa_transformer"):
            if kind == "diffusion" and bool(getattr(state.desc.arch, "returns_tuple", False)):
                if not (_is_empty_list_tensor_tuple(r_out) and _is_empty_list_tensor_tuple(n_out)):
                    return False, {"reason": "output_structure_mismatch:unexpected_diffusion_return_type"}
                pairs = [("a", r_out[0], n_out[0], sm_cmp)]
            elif not (isinstance(r_out, torch.Tensor) and isinstance(n_out, torch.Tensor)):
                return False, {"reason": "output_structure_mismatch:unexpected_diffusion_return_type"}
            else:
                pairs = [("a", r_out, n_out, sm_cmp)]
        elif kind in ("pair_only", "esmfold2"):
            if (
                isinstance(r_out, tuple)
                and len(r_out) == 2
                and r_out[0] is None
                and isinstance(n_out, tuple)
                and len(n_out) == 2
                and n_out[0] is None
            ):
                if not (isinstance(r_out[1], torch.Tensor) and isinstance(n_out[1], torch.Tensor)):
                    return False, {"reason": "output_structure_mismatch:expected_tensor_output"}
                pairs = [("z", r_out[1], n_out[1], pm_cmp)]
            elif isinstance(r_out, torch.Tensor) and isinstance(n_out, torch.Tensor):
                pairs = [("z", r_out, n_out, pm_cmp)]
            else:
                return False, {"reason": "output_structure_mismatch:expected_tensor_output"}
        elif kind == "msa_module" and bool(inputs.get("return_z_only", False)):
            if not (isinstance(r_out, torch.Tensor) and isinstance(n_out, torch.Tensor)):
                return False, {"reason": "output_structure_mismatch:expected_tensor_output"}
            pairs = [("z", r_out, n_out, pm_cmp)]
        else:
            if not (isinstance(r_out, tuple) and len(r_out) == 2 and isinstance(n_out, tuple) and len(n_out) == 2):
                return False, {"reason": "output_structure_mismatch:unexpected_output_tuple"}
            pairs = [
                ("msa_out0", r_out[0], n_out[0], None),
                ("msa_out1", r_out[1], n_out[1], None),
            ]
        # Pass 1: Check EVERY output for type, shape, dtype, and 100% finiteness
        # BEFORE evaluating tolerances so an earlier numerical mismatch can never
        # mask a later NaN/Inf and permit 3-way FP32 rescue.
        for name, rt, nt, _mask_t in pairs:
            hard_ok, hard_reason = _check_tensor_pair_hard(name, rt, nt)
            if not hard_ok:
                return False, {"reason": hard_reason, **m_out}
        # Pass 2: Evaluate numerical tolerances across all outputs.
        first_fail_reason = ""
        for name, rt, nt, mask_t in pairs:
            ok_t, m_t = _check_parity_tensor(name, rt, nt, mask_t, cos_min=cos_min, rel_l2_max=rel_l2_max)
            m_out.update(m_t)
            if not ok_t and not first_fail_reason:
                first_fail_reason = str(m_t.get("reason", f"{name}_mismatch"))
        if first_fail_reason:
            m_out["reason"] = first_fail_reason
            return False, m_out
        return True, m_out

    def _build_3way_items(
        f_out: Any,
        s_out: Any,
        n_out: Any,
        sm_cmp: torch.Tensor | None,
        pm_cmp: torch.Tensor | None,
    ) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        if kind == "pairformer":
            return [
                ("s", f_out[0], s_out[0], n_out[0], sm_cmp),
                ("z", f_out[1], s_out[1], n_out[1], pm_cmp),
            ]
        if kind in ("diffusion", "atom_transformer", "atom_swa_transformer"):
            if kind == "diffusion" and bool(getattr(state.desc.arch, "returns_tuple", False)):
                return [("a", f_out[0], s_out[0], n_out[0], sm_cmp)]
            return [("a", f_out, s_out, n_out, sm_cmp)]
        if kind in ("pair_only", "esmfold2"):
            rf = f_out[1] if (isinstance(f_out, tuple) and len(f_out) == 2 and f_out[0] is None) else f_out
            rs = s_out[1] if (isinstance(s_out, tuple) and len(s_out) == 2 and s_out[0] is None) else s_out
            rn = n_out[1] if (isinstance(n_out, tuple) and len(n_out) == 2 and n_out[0] is None) else n_out
            return [("z", rf, rs, rn, pm_cmp)]
        if kind == "msa_module" and bool(inputs.get("return_z_only", False)):
            return [("z", f_out, s_out, n_out, pm_cmp)]
        return [
            ("msa_out0", f_out[0], s_out[0], n_out[0], None),
            ("msa_out1", f_out[1], s_out[1], n_out[1], None),
        ]

    try:
        try:
            with torch.inference_mode(False), torch.no_grad():
                try:
                    ref_out = _call_orig_for_verify(state, kind, v_in)
                except (ModuleNotFoundError, ImportError) as imp_exc:
                    nat_out, hit_delta = _run_native_dispatch(state, kind, v_in, save_for_bwd=False)
                    if is_cuda and hit_delta <= 0 and _cuda_ext_available():
                        metrics["verify_status"] = "failed"
                        return False, {"reason": "native_dispatch_hit_counter_zero", **metrics}, hit_delta
                    metrics["verify_status"] = "skipped_missing_orig_dep"
                    metrics["verify_mode"] = "native_only_missing_dep"
                    metrics["skipped_orig_dep"] = f"{type(imp_exc).__name__}:{imp_exc}"
                    metrics["native_hit_delta"] = hit_delta
                    return True, metrics, hit_delta
                dt_key = _input_dtype_key(kind, v_in)
                rec_dts: tuple[torch.dtype, ...] | None = None
                if (
                    kind in ("pairformer", "msa_module")
                    and not (kind == "msa_module" and bool(inputs.get("return_z_only", False)))
                    and isinstance(ref_out, tuple)
                    and len(ref_out) == 2
                    and isinstance(ref_out[0], torch.Tensor)
                    and isinstance(ref_out[1], torch.Tensor)
                    and ref_out[0].is_floating_point()
                    and ref_out[1].is_floating_point()
                ):
                    rec_dts = (ref_out[0].dtype, ref_out[1].dtype)
                elif kind == "msa_module" and bool(inputs.get("return_z_only", False)):
                    if isinstance(ref_out, torch.Tensor) and ref_out.is_floating_point():
                        rec_dts = (ref_out.dtype,)
                elif kind in ("diffusion", "pair_only", "esmfold2"):
                    if (
                        kind == "diffusion"
                        and bool(getattr(state.desc.arch, "returns_tuple", False))
                        and _is_empty_list_tensor_tuple(ref_out)
                        and ref_out[0].is_floating_point()
                    ):
                        rec_dts = (ref_out[0].dtype,)
                    elif (
                        isinstance(ref_out, tuple)
                        and len(ref_out) == 2
                        and ref_out[0] is None
                        and isinstance(ref_out[1], torch.Tensor)
                        and ref_out[1].is_floating_point()
                    ):
                        rec_dts = (ref_out[1].dtype,)
                    elif isinstance(ref_out, torch.Tensor) and ref_out.is_floating_point():
                        rec_dts = (ref_out.dtype,)
                if rec_dts is not None:
                    with state.lock:
                        state.expected_out_dtypes_by_key[dt_key] = rec_dts
                        state.expected_out_dtypes = rec_dts
                nat_out, hit_delta = _run_native_dispatch(state, kind, v_in, save_for_bwd=False)
        except _PairNormBiasRequiresPrecompError:
            raise
        except Exception as exc:
            metrics["verify_status"] = "failed"
            return False, {"reason": f"verify_exception:{type(exc).__name__}:{exc}", **metrics}, 0

        metrics["native_hit_delta"] = hit_delta
        try:
            if is_cuda and hit_delta <= 0 and _cuda_ext_available():
                metrics["verify_status"] = "failed"
                return False, {"reason": "native_dispatch_hit_counter_zero", **metrics}, hit_delta

            fwd_cos_min, fwd_rel_l2_max = _parity_tolerances(n_blocks, is_bwd=False)
            ok_fwd, direct_metrics = _compare_fwd_direct(
                ref_out, nat_out, sm_v, pm_v, fwd_cos_min, fwd_rel_l2_max
            )
            metrics.update(direct_metrics)
            metrics["direct_metrics"] = dict(direct_metrics)

            if not ok_fwd:
                direct_reason = str(direct_metrics.get("reason", "verify_failed"))
                if not _is_numerical_mismatch_reason(direct_reason):
                    metrics["verify_status"] = "failed"
                    return False, {"reason": direct_reason, **metrics}, hit_delta

                # Fast cheap direct check failed numerical tolerance -> run OOM-safe
                # 3-way FP32-calibrated non-inferiority gate before reverting.
                cur_mod = state.mod_ref()
                if cur_mod is None:
                    metrics["verify_status"] = "failed"
                    return False, {"reason": direct_reason, **metrics}, hit_delta
                metrics["verify_mode"] = "fp32_3way"
                fp32_crop = _crop_verify_len(orig_len, n_blocks, for_fp32=True, for_bwd=False)
                metrics["fp32_verify_seq_len"] = fp32_crop
                # Deterministic multi-seed window crops spanning the sequence.
                if orig_len > fp32_crop:
                    span = orig_len - fp32_crop
                    raw_offs = (0, span // 2, span)
                    seen_offs: set[int] = set()
                    seed_plan: list[tuple[int, int]] = []
                    for sid, off in zip(_VERIFY_3WAY_SEEDS, raw_offs):
                        if off not in seen_offs:
                            seen_offs.add(off)
                            seed_plan.append((sid, off))
                else:
                    seed_plan = [(0, 0)]
                try:
                    mod_fp32, is_cloned = _clone_module_fp32_non_mutating(cur_mod, state.saved_orig_forward)
                    seed_records: list[dict[str, Any]] = []
                    per_out_series: dict[str, list[dict[str, Any]]] = {}
                    catastrophic_reason = ""
                    hard_fail_metrics: dict[str, Any] | None = None
                    hard_fail_reason = ""
                    for sid, start_off in seed_plan:
                        v_s: dict[str, Any] | None = None
                        ref_s: Any = None
                        nat_s: Any = None
                        fp32_s: Any = None
                        try:
                            if sid == 0 and start_off == 0 and fp32_crop >= int(z_v.shape[-2]):
                                v_s = v_in
                                ref_s = ref_out
                                nat_s = nat_out
                            else:
                                v_s, _ = _slice_verify_inputs(
                                    kind,
                                    inputs,
                                    max_seq_len=fp32_crop,
                                    slice_seq_len=fp32_crop,
                                    start_offset=start_off,
                                    precomp_bias=diff_precomp_opt,
                                )
                                with torch.inference_mode(False), torch.no_grad():
                                    ref_s = _call_orig_for_verify(state, kind, v_s)
                                    nat_s, hd_s = _run_native_dispatch(state, kind, v_s, save_for_bwd=False)
                                    hit_delta += hd_s
                                    metrics["native_hit_delta"] = hit_delta
                            sm_s = v_s.get("seq_mask")
                            pm_s = v_s.get("pair_mask")
                            v_s_f32 = _cast_inputs_fp32(v_s)
                            fp32_s = _run_fp32_oracle_context(
                                z_v.device.type,
                                lambda _vs=v_s_f32: _call_orig_on_module(state, mod_fp32, is_cloned, kind, _vs),
                                enable_grad=False,
                            )
                            del v_s_f32
                            if (
                                kind in ("pairformer", "msa_module")
                                and not (kind == "msa_module" and bool(inputs.get("return_z_only", False)))
                                and not (
                                    isinstance(fp32_s, tuple) and len(fp32_s) == 2
                                    and isinstance(ref_s, tuple) and len(ref_s) == 2
                                    and isinstance(nat_s, tuple) and len(nat_s) == 2
                                )
                            ):
                                hard_fail_reason = "output_structure_mismatch:unexpected_output_tuple"
                                break
                            if (
                                kind == "msa_module"
                                and bool(inputs.get("return_z_only", False))
                                and not (
                                    isinstance(fp32_s, torch.Tensor)
                                    and isinstance(ref_s, torch.Tensor)
                                    and isinstance(nat_s, torch.Tensor)
                                )
                            ):
                                hard_fail_reason = "output_structure_mismatch:unexpected_tensor_return_type"
                                break
                            if kind in ("diffusion", "pair_only", "esmfold2"):
                                ok_t_po = (
                                    isinstance(fp32_s, torch.Tensor)
                                    and isinstance(ref_s, torch.Tensor)
                                    and isinstance(nat_s, torch.Tensor)
                                )
                                ok_none_tup_po = (
                                    kind in ("pair_only", "esmfold2")
                                    and isinstance(fp32_s, tuple) and len(fp32_s) == 2 and fp32_s[0] is None and isinstance(fp32_s[1], torch.Tensor)
                                    and isinstance(ref_s, tuple) and len(ref_s) == 2 and ref_s[0] is None and isinstance(ref_s[1], torch.Tensor)
                                    and isinstance(nat_s, tuple) and len(nat_s) == 2 and nat_s[0] is None and isinstance(nat_s[1], torch.Tensor)
                                )
                                ok_empty_list_tup_diff = (
                                    kind == "diffusion"
                                    and bool(getattr(state.desc.arch, "returns_tuple", False))
                                    and _is_empty_list_tensor_tuple(fp32_s)
                                    and _is_empty_list_tensor_tuple(ref_s)
                                    and _is_empty_list_tensor_tuple(nat_s)
                                )
                                if not (ok_t_po or ok_none_tup_po or ok_empty_list_tup_diff):
                                    hard_fail_reason = "output_structure_mismatch:unexpected_tensor_return_type"
                                    break
                            st_ok, st_reason = verify_output_structure(ref_s, nat_s)
                            if not st_ok:
                                hard_fail_reason = f"output_structure_mismatch:{st_reason}"
                                break
                            items_s = _build_3way_items(fp32_s, ref_s, nat_s, sm_s, pm_s)
                            ok_s, m_s, fail_s = _check_3way_non_inferiority(items_s)
                            seed_records.append(
                                {
                                    "seed": sid,
                                    "start_offset": start_off,
                                    "seq_len": int((v_s["a"] if kind == "diffusion" else v_s["z"]).shape[-2]),
                                    "passed": ok_s,
                                    "fail_reason": fail_s,
                                    "cos_afm": m_s["cos_afm"],
                                    "cos_stock": m_s["cos_stock"],
                                    "rel_l2_afm": m_s["rel_l2_afm"],
                                    "rel_l2_stock": m_s["rel_l2_stock"],
                                    "outputs": dict(m_s.get("outputs", {})),
                                }
                            )
                            if fail_s and (
                                fail_s.endswith("_nonfinite")
                                or fail_s.endswith("_not_tensor")
                                or fail_s.endswith("_shape_mismatch")
                                or fail_s.endswith("_dtype_mismatch")
                            ):
                                hard_fail_metrics = m_s
                                hard_fail_reason = fail_s
                                break
                            for ok_name, ok_entry in m_s.get("outputs", {}).items():
                                per_out_series.setdefault(ok_name, []).append(ok_entry)
                                e_a = float(ok_entry["rel_l2_afm"])
                                e_st = float(ok_entry["rel_l2_stock"])
                                c_a = float(ok_entry["cos_afm"])
                                c_st = float(ok_entry["cos_stock"])
                                cat_rel_lim = max(
                                    _VERIFY_3WAY_CAT_REL_L2_FACTOR * max(e_st, 1e-4),
                                    _VERIFY_3WAY_CAT_REL_L2_FLOOR,
                                )
                                if (not math.isfinite(e_a)) or e_a > cat_rel_lim or (
                                    c_st >= _VERIFY_3WAY_CAT_COS_STK_REF and c_a < _VERIFY_3WAY_CAT_COS_MIN
                                ):
                                    catastrophic_reason = f"{ok_name}_fp32_3way_inferior_catastrophic_seed_{sid}"
                                    hard_fail_metrics = m_s
                                    break
                            if catastrophic_reason:
                                break
                        finally:
                            del fp32_s, ref_s, nat_s, v_s
                            fp32_s = ref_s = nat_s = v_s = None
                    if mod_fp32 is not cur_mod:
                        del mod_fp32
                    mod_fp32 = None
                    is_cloned = False

                    if hard_fail_reason:
                        if hard_fail_metrics is not None:
                            hard_fail_metrics["seeds"] = seed_records
                            hard_fail_metrics["num_seeds"] = len(seed_records)
                            metrics["fp32_metrics"] = hard_fail_metrics
                        metrics["verify_status"] = "failed"
                        metrics["fp32_3way_fail_reason"] = hard_fail_reason
                        return False, {"reason": direct_reason, **metrics}, hit_delta
                    if catastrophic_reason:
                        assert hard_fail_metrics is not None
                        hard_fail_metrics["seeds"] = seed_records
                        hard_fail_metrics["num_seeds"] = len(seed_records)
                        metrics["fp32_metrics"] = hard_fail_metrics
                        metrics["verify_status"] = "failed"
                        metrics["fp32_3way_fail_reason"] = catastrophic_reason
                        return False, {"reason": direct_reason, **metrics}, hit_delta

                    agg_outputs: dict[str, dict[str, Any]] = {}
                    all_ok = True
                    fp32_fail_reason = ""
                    worst_score: tuple[int, float, float, float] = (-1, -1e30, -1e30, -1e30)
                    summary_entry: dict[str, Any] = {
                        "cos_afm": 1.0,
                        "cos_stock": 1.0,
                        "rel_l2_afm": 0.0,
                        "rel_l2_stock": 0.0,
                    }
                    for o_name, entries in per_out_series.items():
                        med_c_afm = float(statistics.median(e["cos_afm"] for e in entries))
                        med_c_stk = float(statistics.median(e["cos_stock"] for e in entries))
                        med_e_afm = float(statistics.median(e["rel_l2_afm"] for e in entries))
                        med_e_stk = float(statistics.median(e["rel_l2_stock"] for e in entries))
                        worst_e_afm = float(max(e["rel_l2_afm"] for e in entries))
                        worst_c_afm = float(min(e["cos_afm"] for e in entries))
                        rel_ok = med_e_afm <= max(
                            _NONINF_REL_L2_FACTOR * med_e_stk, med_e_stk + _NONINF_REL_L2_ADD
                        )
                        cos_ok = med_c_afm >= min(_NONINF_COS_CAP, med_c_stk - _NONINF_COS_MARGIN)
                        acc_ok = (med_e_stk >= _NONINF_STK_ACCURATE_THRESH) or (
                            med_e_afm <= _NONINF_AFM_MAX_WHEN_STK_ACCURATE
                        )
                        o_ok = bool(rel_ok and cos_ok and acc_ok)
                        o_rec = {
                            "cos_afm": round(med_c_afm, 6),
                            "cos_stock": round(med_c_stk, 6),
                            "rel_l2_afm": round(med_e_afm, 6),
                            "rel_l2_stock": round(med_e_stk, 6),
                            "worst_rel_l2_afm": round(worst_e_afm, 6),
                            "worst_cos_afm": round(worst_c_afm, 6),
                            "num_seeds": len(entries),
                            "passed": o_ok,
                        }
                        agg_outputs[o_name] = o_rec
                        is_fail = 0 if o_ok else 1
                        margin_pen = (med_e_afm - med_e_stk) if is_fail else 0.0
                        score = (is_fail, margin_pen, max(med_e_stk, med_e_afm), med_e_afm)
                        if score > worst_score:
                            worst_score = score
                            summary_entry = {
                                "cos_afm": o_rec["cos_afm"],
                                "cos_stock": o_rec["cos_stock"],
                                "rel_l2_afm": o_rec["rel_l2_afm"],
                                "rel_l2_stock": o_rec["rel_l2_stock"],
                            }
                        if not o_ok and all_ok:
                            all_ok = False
                            fp32_fail_reason = f"{o_name}_fp32_3way_inferior"
                    summary_entry["outputs"] = agg_outputs
                    summary_entry["seeds"] = seed_records
                    summary_entry["num_seeds"] = len(seed_records)
                    summary_entry["seed_ids"] = [r["seed"] for r in seed_records]
                    metrics["fp32_metrics"] = summary_entry
                    if not all_ok:
                        metrics["verify_status"] = "failed"
                        metrics["fp32_3way_fail_reason"] = fp32_fail_reason
                        return False, {"reason": direct_reason, **metrics}, hit_delta
                    metrics["direct_failure_superseded"] = direct_reason
                except Exception as exc:
                    metrics["verify_status"] = "failed"
                    metrics["fp32_3way_error"] = f"{type(exc).__name__}:{exc}"
                    return False, {"reason": direct_reason, **metrics}, hit_delta
                finally:
                    del fp32_out, ref_3w, nat_3w, v_3w, mod_fp32
                    fp32_out = ref_3w = nat_3w = v_3w = mod_fp32 = None
                    is_cloned = False
        except Exception as exc:
            metrics["verify_status"] = "failed"
            return False, {"reason": f"verify_parity_exception:{type(exc).__name__}:{exc}", **metrics}, hit_delta
        finally:
            del ref_out, nat_out
            ref_out = nat_out = None
            _cleanup_verify_temporaries(is_cuda, capturing=capturing)

        # Optional OOM-safe cropped frozen-weight backward verification (L_crop <= 32).
        if verify_bwd and kind in ("pairformer", "pair_only", "esmfold2"):
            b_in: dict[str, Any] | None = None
            b_ref_in: dict[str, Any] | None = None
            b_nat_in: dict[str, Any] | None = None
            ref_b: Any = None
            nat_b: Any = None
            grads_ref: Any = None
            grads_nat: Any = None
            b_f32_in: dict[str, Any] | None = None
            fp32_b: Any = None
            grads_f32: Any = None
            mod_fp32_b: nn.Module | None = None
            try:
                bwd_crop = _crop_verify_len(orig_len, n_blocks, for_fp32=False, for_bwd=True)
                b_in, _ = _slice_verify_inputs(
                    kind, inputs, max_seq_len=_VERIFY_BWD_MAX_SEQ_LEN, slice_seq_len=bwd_crop
                )
                metrics["verify_bwd_seq_len"] = int(b_in["z"].shape[-2])
                with torch.inference_mode(False), torch.enable_grad():
                    b_ref_in = {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in b_in.items()
                    }
                    b_nat_in = {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in b_in.items()
                    }
                    leaf_keys = [
                        k for k in ("s", "z")
                        if k in b_ref_in and isinstance(b_ref_in[k], torch.Tensor) and inputs[k].requires_grad
                    ]
                    if not leaf_keys:
                        leaf_keys = ["z"]
                    for k in leaf_keys:
                        b_ref_in[k].requires_grad_(True)
                        b_nat_in[k].requires_grad_(True)

                    ref_b = _call_orig_for_verify(state, kind, b_ref_in)
                    nat_b, b_hit = _run_native_dispatch(state, kind, b_nat_in, save_for_bwd=True)
                    hit_delta += b_hit
                    metrics["native_hit_delta"] = hit_delta

                    st_b_ok, st_b_reason = verify_output_structure(ref_b, nat_b)
                    if not st_b_ok:
                        metrics["verify_status"] = "failed"
                        return False, {"reason": f"output_structure_mismatch:{st_b_reason}", **metrics}, hit_delta
                    if kind == "pairformer":
                        if not (
                            isinstance(ref_b, tuple) and len(ref_b) == 2
                            and isinstance(nat_b, tuple) and len(nat_b) == 2
                        ):
                            metrics["verify_status"] = "failed"
                            return False, {"reason": "output_structure_mismatch:unexpected_output_tuple", **metrics}, hit_delta
                        for name_b, rb_t, nb_t in (("bwd_s", ref_b[0], nat_b[0]), ("bwd_z", ref_b[1], nat_b[1])):
                            hard_ok, hard_reason = _check_tensor_pair_hard(name_b, rb_t, nb_t)
                            if not hard_ok:
                                metrics["verify_status"] = "failed"
                                return False, {"reason": hard_reason, **metrics}, hit_delta
                    else:
                        hard_ok, hard_reason = _check_tensor_pair_hard("bwd_z", ref_b, nat_b)
                        if not hard_ok:
                            metrics["verify_status"] = "failed"
                            return False, {"reason": hard_reason, **metrics}, hit_delta

                    g = torch.Generator(device=z_v.device).manual_seed(2026)
                    if kind == "pairformer":
                        gs = torch.randn(ref_b[0].shape, generator=g, device=z_v.device, dtype=ref_b[0].dtype)
                        gz = torch.randn(ref_b[1].shape, generator=g, device=z_v.device, dtype=ref_b[1].dtype)
                        loss_ref = (ref_b[0].float() * gs.float()).sum() + (ref_b[1].float() * gz.float()).sum()
                        loss_nat = (nat_b[0].float() * gs.float()).sum() + (nat_b[1].float() * gz.float()).sum()
                    else:
                        gs = None
                        gz = torch.randn(ref_b.shape, generator=g, device=z_v.device, dtype=ref_b.dtype)
                        loss_ref = (ref_b.float() * gz.float()).sum()
                        loss_nat = (nat_b.float() * gz.float()).sum()

                    grads_ref = torch.autograd.grad(
                        loss_ref, [b_ref_in[k] for k in leaf_keys], allow_unused=True
                    )
                    grads_nat = torch.autograd.grad(
                        loss_nat, [b_nat_in[k] for k in leaf_keys], allow_unused=True
                    )
                    del ref_b, nat_b, loss_ref, loss_nat
                    ref_b = nat_b = None

                    bwd_cos_min, bwd_rel_l2_max = _parity_tolerances(n_blocks, is_bwd=True)
                    # Pass 1: Validate every gradient for presence, type, shape, dtype, and finiteness
                    # before evaluating tolerances or permitting 3-way FP32 rescue.
                    for k, gr, gn in zip(leaf_keys, grads_ref, grads_nat):
                        if gr is None and gn is None:
                            continue
                        if gr is None or gn is None:
                            metrics["verify_status"] = "failed"
                            return False, {"reason": f"bwd_grad_{k}_missing", **metrics}, hit_delta
                        hard_ok, hard_reason = _check_tensor_pair_hard(f"grad_{k}", gr, gn)
                        if not hard_ok:
                            metrics["verify_status"] = "failed"
                            return False, {"reason": hard_reason, **metrics}, hit_delta
                    # Pass 2: Evaluate numerical tolerances across all present gradients.
                    bwd_ok = True
                    bwd_fail_reason = ""
                    for k, gr, gn in zip(leaf_keys, grads_ref, grads_nat):
                        if gr is None and gn is None:
                            continue
                        ok_g, m_g = _check_parity_tensor(
                            f"grad_{k}", gr, gn, None,
                            cos_min=bwd_cos_min, rel_l2_max=bwd_rel_l2_max,
                        )
                        metrics.update(m_g)
                        direct_metrics.update(m_g)
                        if not ok_g and bwd_ok:
                            bwd_ok = False
                            bwd_fail_reason = str(m_g.get("reason", f"grad_{k}_mismatch"))
                    if not bwd_ok:
                        direct_metrics["reason"] = bwd_fail_reason
                        metrics["reason"] = bwd_fail_reason
                    metrics["direct_metrics"] = dict(direct_metrics)

                    if not bwd_ok:
                        if not _is_numerical_mismatch_reason(bwd_fail_reason):
                            metrics["verify_status"] = "failed"
                            return False, {"reason": bwd_fail_reason, **metrics}, hit_delta
                        cur_mod = state.mod_ref()
                        if cur_mod is None:
                            metrics["verify_status"] = "failed"
                            return False, {"reason": bwd_fail_reason, **metrics}, hit_delta
                        metrics["verify_mode"] = "fp32_3way"
                        mod_fp32_b, is_cloned_b = _clone_module_fp32_non_mutating(
                            cur_mod, state.saved_orig_forward
                        )
                        b_f32_in = _cast_inputs_fp32(b_in)
                        for k in leaf_keys:
                            b_f32_in[k].requires_grad_(True)

                        def _run_bwd_fp32() -> tuple[torch.Tensor | None, ...]:
                            out_f = _call_orig_on_module(state, mod_fp32_b, is_cloned_b, kind, b_f32_in)
                            if kind == "pairformer":
                                assert gs is not None
                                lf = (out_f[0].float() * gs.float()).sum() + (out_f[1].float() * gz.float()).sum()
                            else:
                                if not isinstance(out_f, torch.Tensor):
                                    raise RuntimeError("output_structure_mismatch:expected_tensor_bwd_fp32_output")
                                lf = (out_f.float() * gz.float()).sum()
                            return torch.autograd.grad(
                                lf, [b_f32_in[k] for k in leaf_keys], allow_unused=True
                            )

                        grads_f32 = _run_fp32_oracle_context(
                            z_v.device.type, _run_bwd_fp32, enable_grad=True
                        )
                        if mod_fp32_b is not cur_mod:
                            del mod_fp32_b
                        mod_fp32_b = None
                        bwd_items: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
                        for k, gf, gr, gn in zip(leaf_keys, grads_f32, grads_ref, grads_nat):
                            if gf is None and gr is None and gn is None:
                                continue
                            if gf is None or gr is None or gn is None:
                                metrics["verify_status"] = "failed"
                                return False, {"reason": f"bwd_grad_{k}_missing", **metrics}, hit_delta
                            bwd_items.append((f"grad_{k}", gf, gr, gn, None))
                        ok_b3, fp32_b_metrics, b3_fail = _check_3way_non_inferiority(bwd_items)
                        if fp32_metrics:
                            merged_outputs = dict(fp32_metrics.get("outputs", {}))
                            merged_outputs.update(fp32_b_metrics.get("outputs", {}))
                            merged_summary = dict(fp32_metrics)
                            if (
                                fp32_b_metrics.get("rel_l2_afm", 0.0) > merged_summary.get("rel_l2_afm", 0.0)
                                or not ok_b3
                            ):
                                merged_summary = {
                                    "cos_afm": fp32_b_metrics["cos_afm"],
                                    "cos_stock": fp32_b_metrics["cos_stock"],
                                    "rel_l2_afm": fp32_b_metrics["rel_l2_afm"],
                                    "rel_l2_stock": fp32_b_metrics["rel_l2_stock"],
                                }
                            merged_summary["outputs"] = merged_outputs
                            fp32_metrics = merged_summary
                        else:
                            fp32_metrics = fp32_b_metrics
                        metrics["fp32_metrics"] = fp32_metrics
                        if not ok_b3:
                            metrics["verify_status"] = "failed"
                            metrics["fp32_3way_fail_reason"] = b3_fail
                            return False, {"reason": bwd_fail_reason, **metrics}, hit_delta
            except Exception as exc:
                metrics["verify_status"] = "failed"
                return False, {"reason": f"verify_bwd_exception:{type(exc).__name__}:{exc}", **metrics}, hit_delta
            finally:
                del b_in, b_ref_in, b_nat_in, ref_b, nat_b, grads_ref, grads_nat, b_f32_in, fp32_b, grads_f32, mod_fp32_b
                _cleanup_verify_temporaries(is_cuda, capturing=capturing)

        metrics["verify_status"] = "passed"
        return True, metrics, hit_delta
    finally:
        del v_in
        _cleanup_verify_temporaries(is_cuda, capturing=capturing)


def _revert_state(state: _ConvertedModuleState, reason: str, metrics: dict[str, Any]) -> None:
    """Atomically revert a converted module back to ``_orig_forward`` & update report."""
    with state.lock:
        if not state.active:
            return
        state.active = False
        state.verify_status = "failed"
        state.verify_mode = str(metrics.get("verify_mode", state.verify_mode))
        state.last_fallback_reason = reason
        if isinstance(metrics.get("fp32_metrics"), dict):
            state.fp32_metrics = dict(metrics["fp32_metrics"])
        if isinstance(metrics.get("direct_metrics"), dict):
            state.direct_metrics = dict(metrics["direct_metrics"])
    mod = state.mod_ref()
    if mod is not None:
        with _CONVERT_LOCK:
            _CONVERT_STATE.pop(mod, None)
        _boltzgen_plugin._ORIGINAL_INST_FORWARDS.pop(mod, None)
        if is_instance_method_patched(mod, "forward", owner_plugin="torch.convert"):
            unpatch_instance_method(mod, "forward", "torch.convert")
        mark_instance_autopatch_opted_out(mod)
        state.cache.evict_module(mod, remove_hook=True)
        GLOBAL_BOLTZGEN_TENSOR_CACHE.evict_module(mod, remove_hook=True)
    _sync_state_stats(state, status_override="reverted")
    report = state.report_ref() if state.report_ref is not None else None
    if report is not None:
        report.verification_failures[state.path] = {"reason": reason, **metrics}
        reverted_desc = ConvertedModuleDescriptor(
            path=state.desc.path,
            module_type=state.desc.module_type,
            arch=state.desc.arch,
            eligible=False,
            status="reverted",
            reason=reason,
            detector=state.desc.detector,
            meta_fx_verified=state.desc.meta_fx_verified,
            meta_fx_ms=state.desc.meta_fx_ms,
            resolve_source=state.desc.resolve_source,
        )
        report.converted = [d for d in report.converted if d.path != state.path]
        report.reverted.append(reverted_desc)
    if state.verbose:
        logger.warning(
            "ariax_formers.torch.convert reverted %r (%s): %s",
            state.path,
            state.desc.module_type,
            metrics,
        )


def _verify_boltzgen_first_use(
    state: _ConvertedModuleState,
    orig_fn: Callable[..., Any],
    call_orig_args: Callable[[], Any],
    run_native_fn: Callable[[], tuple[Any, int]],
    primary_tensor: torch.Tensor,
    mask_opt: torch.Tensor | None = None,
    call_orig_fp32_fn: Callable[[nn.Module, bool], Any] | None = None,
) -> tuple[bool, dict[str, Any], int]:
    """Run Stage 3 numerical, structure, and dtype verification for BoltzGen ops."""
    _ = orig_fn
    is_cuda = primary_tensor.device.type == "cuda"
    capturing = _is_capturing_on_tensor(primary_tensor)
    ref_out: Any = None
    nat_out: Any = None
    fp32_out: Any = None
    mod_fp32: nn.Module | None = None
    hit_delta = 0
    metrics: dict[str, Any] = {
        "verify_mode": "direct",
        "verify_status": "pending",
    }
    try:
        try:
            with torch.inference_mode(False), torch.no_grad():
                ref_out = call_orig_args()
                nat_out, hit_delta = run_native_fn()
        except Exception as exc:
            metrics["verify_status"] = "failed"
            return False, {"reason": f"verify_exception:{type(exc).__name__}:{exc}", **metrics}, 0

        metrics["native_hit_delta"] = hit_delta
        try:
            if is_cuda and hit_delta <= 0 and _cuda_ext_available():
                metrics["verify_status"] = "failed"
                return False, {"reason": "native_dispatch_hit_counter_zero", **metrics}, hit_delta

            fwd_cos_min, fwd_rel_l2_max = _parity_tolerances(state.desc.arch.n_blocks, is_bwd=False)
            direct_ok = True
            direct_metrics: dict[str, Any] = {}
            st_ok, st_reason = verify_output_structure(ref_out, nat_out)
            if not st_ok:
                metrics["verify_status"] = "failed"
                if isinstance(ref_out, torch.Tensor) and isinstance(nat_out, torch.Tensor):
                    if ref_out.shape != nat_out.shape:
                        return False, {"reason": "output_shape_mismatch", "structure_detail": st_reason, **metrics}, hit_delta
                    if ref_out.dtype != nat_out.dtype:
                        return False, {"reason": "output_dtype_mismatch", "structure_detail": st_reason, **metrics}, hit_delta
                return False, {"reason": f"output_structure_mismatch:{st_reason}", **metrics}, hit_delta
            if isinstance(ref_out, tuple):
                if not isinstance(nat_out, tuple) or len(ref_out) != len(nat_out):
                    metrics["verify_status"] = "failed"
                    return False, {"reason": "unexpected_output_tuple", **metrics}, hit_delta
                # Pass 1: Validate every output tensor for type, shape, dtype, and finiteness
                # BEFORE evaluating numerical tolerances so an earlier mismatch can never
                # mask a later NaN/Inf and permit 3-way FP32 rescue.
                for idx, (rt, nt) in enumerate(zip(ref_out, nat_out)):
                    hard_ok, hard_reason = _check_tensor_pair_hard(f"out{idx}", rt, nt)
                    if not hard_ok:
                        metrics["verify_status"] = "failed"
                        return False, {"reason": hard_reason, **metrics}, hit_delta
                # Pass 2: Evaluate numerical tolerances across all outputs.
                first_fail_reason = ""
                for idx, (rt, nt) in enumerate(zip(ref_out, nat_out)):
                    ok_t, m_t = _check_parity_tensor(
                        f"out{idx}", rt, nt, None,
                        cos_min=fwd_cos_min, rel_l2_max=fwd_rel_l2_max,
                    )
                    direct_metrics.update(m_t)
                    if not ok_t and direct_ok:
                        direct_ok = False
                        first_fail_reason = str(m_t.get("reason", f"out{idx}_mismatch"))
                if not direct_ok:
                    direct_metrics["reason"] = first_fail_reason
            else:
                if not isinstance(ref_out, torch.Tensor) or not isinstance(nat_out, torch.Tensor):
                    metrics["verify_status"] = "failed"
                    return False, {"reason": "unexpected_output_type", **metrics}, hit_delta
                if ref_out.shape != nat_out.shape:
                    metrics["verify_status"] = "failed"
                    return False, {"reason": "output_shape_mismatch", **metrics}, hit_delta
                if ref_out.dtype != nat_out.dtype:
                    metrics["verify_status"] = "failed"
                    return False, {"reason": "output_dtype_mismatch", **metrics}, hit_delta
                hard_ok, hard_reason = _check_tensor_pair_hard("out", ref_out, nat_out)
                if not hard_ok:
                    metrics["verify_status"] = "failed"
                    return False, {"reason": hard_reason, **metrics}, hit_delta
                ok_t, m_t = _check_parity_tensor(
                    "out", ref_out, nat_out, mask_opt,
                    cos_min=fwd_cos_min, rel_l2_max=fwd_rel_l2_max,
                )
                direct_metrics.update(m_t)
                if not ok_t:
                    direct_ok = False

            metrics.update(direct_metrics)
            metrics["direct_metrics"] = dict(direct_metrics)
            if not direct_ok:
                direct_reason = str(direct_metrics.get("reason", "verify_failed"))
                cur_mod = state.mod_ref()
                if (
                    call_orig_fp32_fn is None
                    or cur_mod is None
                    or not _is_numerical_mismatch_reason(direct_reason)
                ):
                    metrics["verify_status"] = "failed"
                    return False, {"reason": direct_reason, **metrics}, hit_delta
                metrics["verify_mode"] = "fp32_3way"
                try:
                    mod_fp32, is_cloned = _clone_module_fp32_non_mutating(cur_mod, state.saved_orig_forward)
                    fp32_out = _run_fp32_oracle_context(
                        primary_tensor.device.type,
                        lambda: call_orig_fp32_fn(mod_fp32, is_cloned),
                        enable_grad=False,
                    )
                    if mod_fp32 is not cur_mod:
                        del mod_fp32
                    mod_fp32 = None
                    if isinstance(ref_out, tuple):
                        if not isinstance(fp32_out, tuple) or len(fp32_out) != len(ref_out):
                            metrics["verify_status"] = "failed"
                            metrics["fp32_3way_fail_reason"] = "unexpected_output_tuple"
                            return False, {"reason": direct_reason, **metrics}, hit_delta
                        items = [
                            (f"out{idx}", ft, rt, nt, None)
                            for idx, (ft, rt, nt) in enumerate(zip(fp32_out, ref_out, nat_out))
                        ]
                    else:
                        items = [("out", fp32_out, ref_out, nat_out, mask_opt)]
                    ok_3w, fp32_metrics, fp32_fail = _check_3way_non_inferiority(items)
                    metrics["fp32_metrics"] = fp32_metrics
                    if not ok_3w:
                        metrics["verify_status"] = "failed"
                        metrics["fp32_3way_fail_reason"] = fp32_fail
                        return False, {"reason": direct_reason, **metrics}, hit_delta
                    metrics["direct_failure_superseded"] = direct_reason
                except Exception as exc:
                    metrics["verify_status"] = "failed"
                    metrics["fp32_3way_error"] = f"{type(exc).__name__}:{exc}"
                    return False, {"reason": direct_reason, **metrics}, hit_delta
        except Exception as exc:
            metrics["verify_status"] = "failed"
            return False, {"reason": f"verify_parity_exception:{type(exc).__name__}:{exc}", **metrics}, hit_delta

        metrics["verify_status"] = "passed"
        return True, metrics, hit_delta
    finally:
        del ref_out, nat_out, fp32_out, mod_fp32
        _cleanup_verify_temporaries(is_cuda, capturing=capturing)


def _install_boltzgen_wrapper(state: _ConvertedModuleState) -> bool:
    mod = state.mod_ref()
    assert mod is not None
    orig_forward = state.get_orig_forward()
    assert orig_forward is not None
    arg_style = state.arg_style

    def _run_ver_and_exec(
        cur_mod: nn.Module,
        orig_fn: Callable[..., Any],
        primary_t: torch.Tensor,
        ver_key: tuple[Any, ...],
        global_ver_key: tuple[Any, ...] | None,
        call_orig_fn: Callable[[], Any],
        run_native_fn: Callable[[], tuple[Any, int]],
        mask_opt: torch.Tensor | None = None,
        call_orig_fp32_fn: Callable[[nn.Module, bool], Any] | None = None,
    ) -> Any:
        _ = cur_mod
        if primary_t.device.type == "mps":
            _record_fallback(state, "mps_unsupported")
            return call_orig_fn()
        if state.verify:
            with state.lock:
                already_verified = ver_key in state.verified_keys
            if not already_verified:
                _ = global_ver_key
                if _is_capturing_on_tensor(primary_t):
                    _record_fallback(state, "cuda_graph_capture_unverified")
                    return call_orig_fn()
                ok, metrics, hit_delta = _verify_boltzgen_first_use(
                    state,
                    orig_fn,
                    call_orig_fn,
                    run_native_fn,
                    primary_t,
                    mask_opt=mask_opt,
                    call_orig_fp32_fn=call_orig_fp32_fn,
                )
                report = state.report_ref() if state.report_ref is not None else None
                if hit_delta > 0:
                    with state.lock:
                        state.cuda_kernel_hits += hit_delta
                    if report is not None:
                        report.native_dispatch_hits += hit_delta
                        report.cuda_dispatch_hits += hit_delta
                if not ok:
                    _revert_state(state, str(metrics.get("reason", "verify_failed")), metrics)
                    _record_fallback(state, str(metrics.get("reason", "verify_failed")))
                    return call_orig_fn()
                with state.lock:
                    state.verified_keys.add(ver_key)
                    state.verify_status = "passed"
                    state.verify_mode = str(metrics.get("verify_mode", "direct"))
                    state.fp32_metrics = dict(metrics.get("fp32_metrics", {}))
                    state.direct_metrics = dict(metrics.get("direct_metrics", {}))
                _sync_state_stats(state)
        try:
            out, hit_delta = run_native_fn()
        except Exception as exc:
            if state.strict:
                raise
            _record_fallback(state, f"native_dispatch_error:{type(exc).__name__}")
            return call_orig_fn()
        _record_native_hit(state, primary_t, hit_delta)
        return out

    saved_fwd_kind = state.saved_orig_forward[0] if isinstance(state.saved_orig_forward, tuple) else "attr"

    if arg_style == "bg_mini_trimul":
        def _bg_mtm_factory(orig_attr: Any) -> Callable[..., Any]:
            orig_caller = _make_orig_caller(orig_attr, saved_fwd_kind)

            @_wraps_non_retaining(orig_forward)
            def _bg_mtm_forward(self: nn.Module, x: Any = None, mask: Any = None, *args: Any, **kwargs: Any) -> Any:
                cur_mod = self
                used_z_kw = False
                if x is None and "z" in kwargs:
                    x = kwargs.pop("z")
                    used_z_kw = True

                def _call_orig() -> Any:
                    if x is None and not used_z_kw:
                        return orig_caller(cur_mod, *args, mask=mask, **kwargs)
                    if used_z_kw:
                        return orig_caller(cur_mod, z=x, mask=mask, *args, **kwargs)
                    return orig_caller(cur_mod, x, mask, *args, **kwargs)

                def _fallback(reason: str) -> Any:
                    _record_fallback(state, reason)
                    return _call_orig()

                if not state.active or not native_trunk_enabled() or _is_dynamo_compiling():
                    return _fallback("inactive_or_disabled" if not _is_dynamo_compiling() else "dynamo_compiling")
                if cur_mod.training:
                    return _fallback("training_mode")
                if _has_unrecognized_hooks(cur_mod):
                    return _fallback("unrecognized_hooks")
                grad_on = _boltz2_plugin._autograd_active(torch)
                if grad_on and any(p.requires_grad for p in cur_mod.parameters()):
                    return _fallback("param_requires_grad")
                if args:
                    return _fallback("extra_positional_args")
                bad_kw = _boltzgen_plugin._has_disallowed_boltzgen_kwargs(kwargs)
                if bad_kw:
                    return _fallback(f"unexpected_kwargs:{','.join(bad_kw)}")
                if not isinstance(x, torch.Tensor):
                    return _fallback("input_not_tensor")
                if grad_on and x.requires_grad:
                    return _fallback("input_requires_grad")
                if x.ndim != 4 or x.shape[1] != x.shape[2]:
                    return _fallback("unsupported_input_shape")
                if x.device.type == "mps" or (isinstance(mask, torch.Tensor) and mask.device.type == "mps"):
                    return _fallback("mps_unsupported")
                if x.is_cuda and x.dtype == torch.float16:
                    return _fallback("unsupported_cuda_dtype:torch.float16")
                if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                    return _fallback(f"unsupported_dtype:{x.dtype}")
                if x.is_cuda and detect_cuda_arch_id(x.device) is None:
                    return _fallback("unsupported_cuda_arch")
                if grad_on and isinstance(mask, torch.Tensor) and mask.requires_grad:
                    return _fallback("mask_requires_grad")

                proj_dtype = torch.bfloat16 if (x.is_cuda and x.dtype == torch.bfloat16) else None
                bound_orig = lambda *a, **kw: orig_caller(cur_mod, *a, **kw)

                def _run_native() -> tuple[Any, int]:
                    wt = _boltzgen_plugin._extract_boltzgen_mini_trimul_tensors(cur_mod, proj_dtype=proj_dtype)
                    empty_f = _boltzgen_plugin._get_empty_tensor(x.device, torch.float32)
                    empty_u8 = _boltzgen_plugin._get_empty_tensor(x.device, torch.uint8)
                    pm = _boltzgen_plugin._mask_to_u8(mask, empty_u8)
                    ws = _get_non_inference_workspace(x.device)
                    hits_before = sum(get_native_pf_hit_counts().values())
                    out = _torch_ops.boltzgen_mini_trimul_fwd(
                        x, wt["ln_in_s"], wt["ln_in_b"] if wt["ln_in_b"] is not None else empty_f,
                        wt["w_p_in"], wt["w_g_in"], wt["ln_out_s"],
                        wt["ln_out_b"] if wt["ln_out_b"] is not None else empty_f,
                        wt["w_p_out"], wt["w_g_out"], empty_u8, pm, ws,
                        wt["c_mid"], False, wt["eps_in"], wt["eps_out"],
                    )
                    return out, sum(get_native_pf_hit_counts().values()) - hits_before

                def _call_orig_fp32(mod_f32: nn.Module, is_cloned: bool) -> Any:
                    xf = x.detach().float()
                    mf = (
                        mask.detach().float()
                        if (isinstance(mask, torch.Tensor) and mask.is_floating_point())
                        else (mask.detach() if isinstance(mask, torch.Tensor) else mask)
                    )
                    if is_cloned:
                        if used_z_kw:
                            return mod_f32.forward(z=xf, mask=mf, **kwargs)
                        return mod_f32.forward(xf, mf, **kwargs)
                    if used_z_kw:
                        return orig_caller(cur_mod, z=xf, mask=mf, **kwargs)
                    return orig_caller(cur_mod, xf, mf, **kwargs)

                raw_sig, _ = _fast_raw_tensor_versions(_boltzgen_plugin._boltzgen_mini_trimul_raw_params(cur_mod))
                ver_tuple = (_module_weight_epoch(cur_mod), raw_sig)
                geom = ("bg_mini_trimul", tuple(x.shape), mask is not None)
                ver_key = (
                    state.desc.arch.fingerprint,
                    ver_tuple,
                    x.device,
                    x.dtype,
                    int(state.slab_op_flags),
                    geom,
                )
                global_ver_key = (
                    _make_global_ver_key(
                        state, cur_mod, orig_attr, ver_tuple, geom, x.dtype, x.device, id(_torch_ops.boltzgen_mini_trimul_fwd)
                    )
                    if (state.verify and ver_key not in state.verified_keys)
                    else None
                )
                pm_for_ver = mask if isinstance(mask, torch.Tensor) else None
                return _run_ver_and_exec(
                    cur_mod, bound_orig, x, ver_key, global_ver_key, _call_orig, _run_native,
                    mask_opt=pm_for_ver, call_orig_fp32_fn=_call_orig_fp32,
                )

            return _bg_mtm_forward

        return patch_instance_method(
            mod,
            "forward",
            _bg_mtm_factory,
            owner_plugin="torch.convert",
            strict=state.strict,
            source=PATCH_SOURCE_EXPLICIT,
            allow_autopth_takeover=True,
        )

    if arg_style == "bg_cond_trans":
        def _bg_ct_factory(orig_attr: Any) -> Callable[..., Any]:
            orig_caller = _make_orig_caller(orig_attr, saved_fwd_kind)

            @_wraps_non_retaining(orig_forward)
            def _bg_ct_forward(self: nn.Module, a: Any, s: Any, *args: Any, **kwargs: Any) -> Any:
                cur_mod = self

                def _call_orig() -> Any:
                    return orig_caller(cur_mod, a, s, *args, **kwargs)

                def _fallback(reason: str) -> Any:
                    _record_fallback(state, reason)
                    return _call_orig()

                if not state.active or not native_trunk_enabled() or _is_dynamo_compiling():
                    return _fallback("inactive_or_disabled" if not _is_dynamo_compiling() else "dynamo_compiling")
                if cur_mod.training:
                    return _fallback("training_mode")
                if _has_unrecognized_hooks(cur_mod):
                    return _fallback("unrecognized_hooks")
                grad_on = _boltz2_plugin._autograd_active(torch)
                if grad_on and any(p.requires_grad for p in cur_mod.parameters()):
                    return _fallback("param_requires_grad")
                if args:
                    return _fallback("extra_positional_args")
                bad_kw = _boltzgen_plugin._has_disallowed_boltzgen_kwargs(kwargs)
                if bad_kw:
                    return _fallback(f"unexpected_kwargs:{','.join(bad_kw)}")
                if not (isinstance(a, torch.Tensor) and isinstance(s, torch.Tensor)):
                    return _fallback("input_not_tensor")
                if grad_on and (a.requires_grad or s.requires_grad):
                    return _fallback("input_requires_grad")
                if a.device.type == "mps" or s.device.type == "mps":
                    return _fallback("mps_unsupported")
                if a.is_cuda and a.dtype == torch.float16:
                    return _fallback("unsupported_cuda_dtype:torch.float16")
                if a.dtype not in (torch.float32, torch.bfloat16, torch.float16) or s.dtype != a.dtype:
                    return _fallback(f"unsupported_dtype:{a.dtype}/{s.dtype}")
                if a.is_cuda and detect_cuda_arch_id(a.device) is None:
                    return _fallback("unsupported_cuda_arch")
                if a.ndim >= 2 and s.shape == a.shape:
                    s_exp = s
                else:
                    s_exp = _torch_ops._expand_bg_cond_to_tokens(a, s)
                    if s_exp is None:
                        return _fallback("incompatible_cond_shape")

                proj_dtype = torch.bfloat16 if (a.is_cuda and a.dtype == torch.bfloat16) else None
                bound_orig = lambda *aa, **kw: orig_caller(cur_mod, *aa, **kw)

                def _run_native() -> tuple[Any, int]:
                    wt = _boltzgen_plugin._extract_boltzgen_cond_trans_tensors(cur_mod, proj_dtype=proj_dtype)
                    empty = _boltzgen_plugin._get_empty_tensor(a.device, a.dtype)
                    empty_f = _boltzgen_plugin._get_empty_tensor(a.device, torch.float32)
                    ws = _get_non_inference_workspace(a.device)
                    hits_before = sum(get_native_pf_hit_counts().values())
                    out = _torch_ops.boltzgen_cond_trans_fwd(
                        a, s_exp, wt["adaln_s_ln_s"], wt["adaln_scale_w"], wt["adaln_scale_b"],
                        wt["adaln_bias_w"], wt["w_swish"], wt["w_ab"], wt["w_ba"],
                        wt["og_w"], wt["og_b"], empty, empty_f, empty_f, ws,
                        wt["eps_a"], wt["eps_s"], 1e-5,
                    )
                    return out, sum(get_native_pf_hit_counts().values()) - hits_before

                def _call_orig_fp32(mod_f32: nn.Module, is_cloned: bool) -> Any:
                    if is_cloned:
                        return mod_f32.forward(a.detach().float(), s.detach().float(), **kwargs)
                    return orig_caller(cur_mod, a.detach().float(), s.detach().float(), **kwargs)

                raw_sig, _ = _fast_raw_tensor_versions(_boltzgen_plugin._boltzgen_cond_trans_raw_params(cur_mod))
                ver_tuple = (_module_weight_epoch(cur_mod), raw_sig)
                geom = ("bg_cond_trans", tuple(a.shape), tuple(s.shape))
                ver_key = (
                    state.desc.arch.fingerprint,
                    ver_tuple,
                    a.device,
                    a.dtype,
                    int(state.slab_op_flags),
                    geom,
                )
                global_ver_key = (
                    _make_global_ver_key(
                        state, cur_mod, orig_attr, ver_tuple, geom, a.dtype, a.device, id(_torch_ops.boltzgen_cond_trans_fwd)
                    )
                    if (state.verify and ver_key not in state.verified_keys)
                    else None
                )
                return _run_ver_and_exec(
                    cur_mod, bound_orig, a, ver_key, global_ver_key, _call_orig, _run_native,
                    call_orig_fp32_fn=_call_orig_fp32,
                )

            return _bg_ct_forward

        return patch_instance_method(
            mod,
            "forward",
            _bg_ct_factory,
            owner_plugin="torch.convert",
            strict=state.strict,
            source=PATCH_SOURCE_EXPLICIT,
            allow_autopth_takeover=True,
        )

    # bg_miniformer / bg_miniformer_noseq
    has_single_expected = (arg_style == "bg_miniformer")

    def _bg_mf_factory(orig_attr: Any) -> Callable[..., Any]:
        orig_caller = _make_orig_caller(orig_attr, saved_fwd_kind)

        @_wraps_non_retaining(orig_forward)
        def _bg_mf_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
            cur_mod = self

            def _call_orig() -> Any:
                return orig_caller(cur_mod, *args, **kwargs)

            def _fallback(reason: str) -> Any:
                _record_fallback(state, reason)
                return _call_orig()

            if not state.active or not native_trunk_enabled() or _is_dynamo_compiling():
                return _fallback("inactive_or_disabled" if not _is_dynamo_compiling() else "dynamo_compiling")
            if os.environ.get("OPENDDE_FOLDCP_MODE", "").strip().lower() == "distributed":
                return _fallback("opendde_foldcp_distributed")
            if cur_mod.training:
                return _fallback("training_mode")
            if _has_unrecognized_hooks(cur_mod):
                return _fallback("unrecognized_hooks")
            grad_on = _boltz2_plugin._autograd_active(torch)
            if grad_on and any(p.requires_grad for p in cur_mod.parameters()):
                return _fallback("param_requires_grad")
            bad_kw = _boltzgen_plugin._has_disallowed_boltzgen_kwargs(
                kwargs, _boltzgen_plugin._MINIFORMER_ALLOWED_KWARGS
            )
            if bad_kw:
                return _fallback(f"unexpected_kwargs:{','.join(bad_kw)}")
            if has_single_expected and len(args) > 4:
                return _fallback("extra_positional_args")
            if not has_single_expected and len(args) > 2:
                return _fallback("extra_positional_args")
            if has_single_expected:
                s = args[0] if len(args) > 0 else kwargs.get("s")
                z = args[1] if len(args) > 1 else kwargs.get("z")
                sm = args[2] if len(args) > 2 else kwargs.get("mask")
                pm = args[3] if len(args) > 3 else kwargs.get("pair_mask")
            else:
                s = None
                z = args[0] if len(args) > 0 else kwargs.get("z")
                sm = None
                pm = args[1] if len(args) > 1 else kwargs.get("pair_mask")
            if not isinstance(z, torch.Tensor):
                return _fallback("input_not_tensor")
            if z.ndim != 4 or z.shape[1] != z.shape[2]:
                return _fallback("unsupported_input_shape")
            if grad_on and z.requires_grad:
                return _fallback("input_requires_grad")
            if (
                z.device.type == "mps"
                or (isinstance(s, torch.Tensor) and s.device.type == "mps")
                or (isinstance(sm, torch.Tensor) and sm.device.type == "mps")
                or (isinstance(pm, torch.Tensor) and pm.device.type == "mps")
            ):
                return _fallback("mps_unsupported")
            if z.is_cuda and z.dtype == torch.float16:
                return _fallback("unsupported_cuda_dtype:torch.float16")
            if z.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                return _fallback(f"unsupported_dtype:{z.dtype}")
            if z.is_cuda and detect_cuda_arch_id(z.device) is None:
                return _fallback("unsupported_cuda_arch")
            if grad_on and isinstance(sm, torch.Tensor) and sm.requires_grad:
                return _fallback("seq_mask_requires_grad")
            if grad_on and isinstance(pm, torch.Tensor) and pm.requires_grad:
                return _fallback("pair_mask_requires_grad")
            if has_single_expected:
                if not isinstance(s, torch.Tensor) or s.ndim != 3 or (grad_on and s.requires_grad):
                    return _fallback("invalid_single_input")
                # Upstream miniformer.py:123-131 requires FP32 single path; retain original module.
                if s.dtype == torch.float32 or (z.is_cuda and s.dtype != torch.bfloat16):
                    return _fallback("miniformer_single_fp32_or_non_bf16")

            bound_orig = lambda *aa, **kw: orig_caller(cur_mod, *aa, **kw)

            def _run_native() -> tuple[Any, int]:
                proj_dtype = torch.bfloat16 if (z.is_cuda and z.dtype == torch.bfloat16) else None
                meta, layers_d = _boltzgen_plugin._extract_boltzgen_miniformer_spec_and_layers(
                    cur_mod, proj_dtype=proj_dtype
                )
                empty_u8 = _boltzgen_plugin._get_empty_tensor(z.device, torch.uint8)
                empty_s = _boltzgen_plugin._get_empty_tensor(z.device, z.dtype)
                sm_t = _boltzgen_plugin._mask_to_u8(sm, empty_u8)
                pm_t = _boltzgen_plugin._mask_to_u8(pm, empty_u8)
                ws = _get_non_inference_workspace(z.device)
                hits_before = sum(get_native_pf_hit_counts().values())
                s_out, z_out = _torch_ops.boltzgen_miniformer_fwd(
                    s if s is not None else empty_s, z, layers_d, sm_t, pm_t, ws,
                    c_mid=meta["c_mid"], h_s=meta["h_s"], d_s=meta["d_s"],
                    h_z_trans=meta["h_z_trans"], h_s_trans=meta["h_s_trans"],
                    has_single=has_single_expected, has_s_to_z=meta["has_s_to_z"],
                    has_s_post_norm=meta["has_s_post_norm"], has_z_post_norm=meta["has_z_post_norm"],
                    is_swiglu=meta["is_swiglu"], has_q_bias=meta["has_q_bias"],
                    has_go_bias=meta["has_go_bias"], eps=meta["eps"],
                )
                exp_s_dtype, exp_z_dtype = _boltzgen_plugin._miniformer_expected_out_dtypes(
                    bound_orig, has_single_expected, s, z
                )
                if z_out.dtype != exp_z_dtype:
                    z_out = z_out.to(dtype=exp_z_dtype)
                if has_single_expected and s_out.dtype != exp_s_dtype:
                    s_out = s_out.to(dtype=exp_s_dtype)
                res = (s_out, z_out) if has_single_expected else z_out
                return res, sum(get_native_pf_hit_counts().values()) - hits_before

            def _call_orig_fp32(mod_f32: nn.Module, is_cloned: bool) -> Any:
                zf = z.detach().float()
                pmf = (
                    pm.detach().float()
                    if (isinstance(pm, torch.Tensor) and pm.is_floating_point())
                    else (pm.detach() if isinstance(pm, torch.Tensor) else pm)
                )
                extra_kw = {k: v for k, v in kwargs.items() if k in _boltzgen_plugin._BENIGN_BOLTZGEN_KWARGS}
                if has_single_expected:
                    sf = s.detach().float()
                    smf = (
                        sm.detach().float()
                        if (isinstance(sm, torch.Tensor) and sm.is_floating_point())
                        else (sm.detach() if isinstance(sm, torch.Tensor) else sm)
                    )
                    if is_cloned:
                        return mod_f32.forward(sf, zf, smf, pmf, **extra_kw)
                    return orig_caller(cur_mod, sf, zf, smf, pmf, **extra_kw)
                if is_cloned:
                    return mod_f32.forward(zf, pmf, **extra_kw)
                return orig_caller(cur_mod, zf, pmf, **extra_kw)

            ver_tuple = _param_version_tuple(cur_mod)
            geom = (arg_style, tuple(z.shape), sm is not None, pm is not None)
            ver_key = (
                state.desc.arch.fingerprint,
                ver_tuple,
                str(z.device),
                str(z.dtype),
                str(s.dtype) if s is not None else "",
                int(state.slab_op_flags),
                geom,
            )
            global_ver_key = (
                _make_global_ver_key(
                    state, cur_mod, orig_attr, ver_tuple, geom, (z.dtype, s.dtype if s is not None else None),
                    z.device, id(_torch_ops.boltzgen_miniformer_fwd),
                )
                if (state.verify and ver_key not in state.verified_keys)
                else None
            )
            return _run_ver_and_exec(
                cur_mod, bound_orig, z, ver_key, global_ver_key, _call_orig, _run_native,
                call_orig_fp32_fn=_call_orig_fp32,
            )

        return _bg_mf_forward

    return patch_instance_method(
        mod,
        "forward",
        _bg_mf_factory,
        owner_plugin="torch.convert",
        strict=state.strict,
        source=PATCH_SOURCE_EXPLICIT,
        allow_autopth_takeover=True,
    )


def _try_non_cuda_device_dispatch(
    state: _ConvertedModuleState,
    kind: str,
    cur_mod: nn.Module,
    inputs: Mapping[str, Any],
    *,
    primary_t: torch.Tensor,
    grad_on: bool,
) -> tuple[bool, Any, str]:
    """Route ``xla`` -> ``torch_xla_bridge`` and ``mps`` -> ``_mps_dispatch`` with fail-open."""
    dev_type = primary_t.device.type
    if dev_type == "xla":
        if kind not in ("pairformer", "pair_only", "msa_module"):
            return False, None, "xla_unsupported_kind"
        if inputs.get("extra_attn_bias") is not None:
            return False, None, "xla_extra_attn_bias_unsupported"
        if cur_mod.training or grad_on:
            return False, None, "xla_training_or_grad_disabled"
        try:
            from ariax_formers.tpu import torch_xla_bridge
        except Exception:
            return False, None, "xla_bridge_unavailable"
        if not torch_xla_bridge.is_torch_xla_tpu_available():
            return False, None, "xla_tpu_unavailable"
        try:
            weights = state.extractor(cur_mod)
            z = inputs["z"]
            if kind in ("pairformer", "pair_only"):
                s = inputs.get("s") if kind == "pairformer" else None
                res = torch_xla_bridge.run_torch_xla_pairformer(
                    state.desc,
                    s,
                    z,
                    weights,
                    seq_mask=inputs.get("seq_mask"),
                    pair_mask=inputs.get("pair_mask"),
                    is_inference=True,
                    is_training=False,
                    require_grad=False,
                )
                if res is None:
                    return False, None, "xla_pairformer_declined"
                s_out, z_out = res
                if kind == "pair_only":
                    if bool(inputs.get("return_none_s_tuple", False)):
                        return True, (None, z_out), "ok"
                    return True, z_out, "ok"
                return True, (s_out, z_out), "ok"
            # msa_module
            m = inputs.get("m")
            if m is None:
                return False, None, "xla_msa_missing_m"
            res = torch_xla_bridge.run_torch_xla_msa_module(
                state.desc,
                m,
                z,
                weights,
                msa_mask=inputs.get("msa_mask"),
                seq_mask=inputs.get("seq_mask"),
                pair_mask=inputs.get("pair_mask"),
                seq_weights=inputs.get("seq_weights"),
                is_inference=True,
                is_training=False,
                require_grad=False,
            )
            if res is None:
                return False, None, "xla_msa_declined"
            m_out, z_out = res
            if bool(inputs.get("return_z_only", False)):
                return True, z_out, "ok"
            if bool(inputs.get("return_z_first", False)):
                return True, (z_out, m_out), "ok"
            return True, (m_out, z_out), "ok"
        except Exception as exc:
            return False, None, f"xla_dispatch_error:{type(exc).__name__}"

    if dev_type == "mps":
        if cur_mod.training:
            return False, None, "mps_training_or_grad_disabled"
        mps_frozen_bwd = False
        if grad_on:
            if (
                kind not in ("esmfold2", "pair_only")
                or not bool(getattr(state, "enable_frozen_bwd", False))
                or not (isinstance(primary_t, torch.Tensor) and primary_t.requires_grad)
            ):
                return False, None, "mps_training_or_grad_disabled"
            params_fn = getattr(cur_mod, "parameters", None)
            if callable(params_fn) and any(p.requires_grad for p in params_fn()):
                return False, None, "mps_training_or_grad_disabled"
            mps_frozen_bwd = True
        if inputs.get("extra_attn_bias") is not None or inputs.get("extra_single_attn_bias") is not None:
            return False, None, "mps_extra_attn_bias_unsupported"
        try:
            from ariax_formers.core import backends as _afm_backends
            from ariax_formers.core import env as _afm_env
            from ariax_formers.metal import _mps_dispatch
        except Exception:
            return False, None, "mps_backend_unavailable"
        afm_backend = _afm_backends.configured_backend()
        if afm_backend in ("cuda", "tpu", "cpu"):
            return False, None, f"mps_skipped_for_backend_{afm_backend}"
        require_exp = afm_backend == "auto"
        mps_opt_in = (
            not _afm_env.mps_explicitly_disabled()
            and (afm_backend == "metal" or _afm_env.mps_enabled())
        )
        if not _mps_dispatch.is_mps_native_available(
            auto_build=mps_opt_in,
            require_experimental_flag=require_exp,
        ):
            return False, None, "mps_native_unavailable"
        elem_b = max(int(primary_t.element_size()), 2)
        if mps_frozen_bwd:
            n_blk = max(1, int(state.desc.arch.n_blocks))
            n_passes_est = max(1, int(inputs.get("_n_passes", 1))) if kind == "esmfold2" else 1
            est_bytes = max(
                int(primary_t.numel()) * elem_b * 8,
                int(primary_t.numel()) * elem_b * (n_blk * n_passes_est + 6),
            )
        else:
            est_bytes = int(primary_t.numel()) * elem_b * 8
        try:
            mem = _mps_dispatch.check_memory_fit(est_bytes)
            if isinstance(mem, Mapping) and not bool(mem.get("fits", True)):
                return False, None, "mps_memory_limit_exceeded"
        except Exception:
            return False, None, "mps_memory_check_failed"
        if kind == "diffusion":
            diff_runner = getattr(_mps_dispatch, "dispatch_plugin_diff_transformer", None)
            if not callable(diff_runner) or not callable(state.extractor):
                return False, None, "mps_op_unsupported"
            arch_d = state.desc.arch
            a_m = inputs["a"]
            s_cond_m = inputs["s_cond"]
            z_bias_m = inputs["z_bias"]
            sm_raw_m = inputs.get("seq_mask")
            if a_m.dtype not in (torch.float32, torch.float16, torch.bfloat16) or s_cond_m.dtype != a_m.dtype or z_bias_m.dtype != a_m.dtype:
                return False, None, "mps_mixed_or_unsupported_dtype"
            eff_c_s_cond_m = int(arch_d.C_s_cond) or int(arch_d.C_s)
            if int(s_cond_m.shape[-1]) != eff_c_s_cond_m:
                return False, None, "unsupported_diffusion_s_cond_width"
            bsz_m = int(a_m.shape[0])
            seq_len_m = int(a_m.shape[1])
            n_blk_m = int(arch_d.n_blocks)
            h_s_m = int(arch_d.H_s)
            d_s_m = int(arch_d.D_s)
            c_z_m = int(arch_d.C_z)
            precomp_m = bool(int(state.slab_op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
            z_raw_m: Any = None
            hbias_m: Any = None
            if not precomp_m:
                ok_z3_m = z_bias_m.ndim == 3 and tuple(int(d) for d in z_bias_m.shape) == (seq_len_m, seq_len_m, c_z_m)
                ok_z4_m = z_bias_m.ndim == 4 and tuple(int(d) for d in z_bias_m.shape) == (1, seq_len_m, seq_len_m, c_z_m)
                if not (ok_z3_m or ok_z4_m):
                    return False, None, "unsupported_diffusion_z_shape"
                z_raw_m = z_bias_m
            elif z_bias_m.ndim == 3 and tuple(int(d) for d in z_bias_m.shape) == (h_s_m, seq_len_m, seq_len_m):
                hbias_m = z_bias_m.unsqueeze(0).expand(n_blk_m, -1, -1, -1).contiguous()
            elif z_bias_m.ndim == 3 and tuple(int(d) for d in z_bias_m.shape) == (seq_len_m, seq_len_m, n_blk_m * h_s_m):
                hbias_m = repack_boltz2_packed_bias(z_bias_m, n_blk_m, h_s_m)
            elif z_bias_m.ndim == 4 and tuple(int(d) for d in z_bias_m.shape) == (1, seq_len_m, seq_len_m, n_blk_m * h_s_m):
                hbias_m = repack_boltz2_packed_bias(z_bias_m, n_blk_m, h_s_m)
            elif z_bias_m.ndim == 4 and tuple(int(d) for d in z_bias_m.shape) == (n_blk_m, h_s_m, seq_len_m, seq_len_m):
                hbias_m = z_bias_m.contiguous()
            elif z_bias_m.ndim == 4 and tuple(int(d) for d in z_bias_m.shape) == (1, h_s_m, seq_len_m, seq_len_m):
                hbias_m = z_bias_m.expand(n_blk_m, -1, -1, -1).contiguous()
            elif (
                z_bias_m.ndim == 5
                and int(z_bias_m.shape[0]) in (1, bsz_m)
                and int(z_bias_m.shape[1]) == n_blk_m
                and (
                    tuple(int(d) for d in z_bias_m.shape[2:]) == (h_s_m, seq_len_m, seq_len_m)
                    or tuple(int(d) for d in z_bias_m.shape[2:]) == (seq_len_m, seq_len_m, h_s_m)
                )
            ):
                hbias_m = z_bias_m.contiguous()
            else:
                return False, None, "unsupported_diffusion_bias_shape"
            s_m = s_cond_m.unsqueeze(0) if s_cond_m.ndim == 2 else s_cond_m
            sm_m = (
                sm_raw_m.to(dtype=torch.float32)
                if (isinstance(sm_raw_m, torch.Tensor) and sm_raw_m.dtype != torch.float32)
                else sm_raw_m
            )
            try:
                weights_m = state.extractor(cur_mod)
                mps_out = diff_runner(
                    cur_mod,
                    a_m,
                    s_m,
                    weights=weights_m,
                    n_blocks=n_blk_m,
                    n_heads=h_s_m,
                    head_dim=d_s_m,
                    z=z_raw_m,
                    hoisted_bias=hbias_m,
                    seq_mask=sm_m,
                    is_double_gated=(arch_d.trans_kind == "double_gated"),
                    has_qk_norm=bool(int(state.slab_op_flags) & int(OpFlag.DIFF_QK_NORM)),
                    has_post_lnorm=bool(int(state.slab_op_flags) & int(OpFlag.DIFF_POST_LNORM)),
                    eps=float(arch_d.eps),
                )
            except Exception as exc:
                return False, None, f"mps_dispatch_error:{type(exc).__name__}"
            if mps_out is None:
                return False, None, "mps_op_unsupported"
            out_m = (mps_out, []) if bool(getattr(arch_d, "returns_tuple", False)) else mps_out
            return True, out_m, "ok"
        runner = getattr(_mps_dispatch, "dispatch_converted_module", None)
        if callable(runner):
            try:
                mps_inputs = dict(inputs)
                if kind in ("pairformer", "pair_only", "esmfold2") and callable(state.extractor):
                    try:
                        mps_inputs.setdefault("weights", state.extractor(cur_mod))
                    except Exception:
                        pass
                if kind in ("pair_only", "esmfold2"):
                    pm_in = mps_inputs.get("pair_mask")
                    z_in = mps_inputs.get("z")
                    if isinstance(pm_in, torch.Tensor) and isinstance(z_in, torch.Tensor):
                        mps_inputs["pair_mask"] = _promote_pair_only_mask(
                            pm_in, z_in, target_dtype=z_in.dtype
                        )
                n_passes = max(1, int(inputs.get("_n_passes", 1))) if kind == "esmfold2" else 1
                if kind == "esmfold2" and n_passes > 1:
                    ret_none_s = bool(mps_inputs.get("return_none_s_tuple", False))
                    z_cur = mps_inputs["z"]
                    pass_inputs = dict(mps_inputs)
                    pass_inputs["_n_passes"] = 1
                    pass_inputs["return_none_s_tuple"] = False
                    for _ in range(n_passes):
                        pass_inputs["z"] = z_cur
                        step_res = (
                            runner(
                                state.desc, kind, cur_mod, pass_inputs,
                                state=state, allow_frozen_input_grad=True,
                            )
                            if mps_frozen_bwd
                            else runner(state.desc, kind, cur_mod, pass_inputs)
                        )
                        if step_res is None:
                            return False, None, "mps_op_unsupported"
                        z_cur = (
                            step_res[1]
                            if (
                                isinstance(step_res, tuple)
                                and len(step_res) == 2
                                and step_res[0] is None
                            )
                            else step_res
                        )
                    return True, ((None, z_cur) if ret_none_s else z_cur), "ok"
                res = (
                    runner(
                        state.desc, kind, cur_mod, mps_inputs,
                        state=state, allow_frozen_input_grad=True,
                    )
                    if mps_frozen_bwd
                    else runner(state.desc, kind, cur_mod, mps_inputs)
                )
                if res is not None:
                    return True, res, "ok"
            except Exception as exc:
                return False, None, f"mps_dispatch_error:{type(exc).__name__}"
        return False, None, "mps_op_unsupported"

    return False, None, "not_non_cuda"


def _non_cuda_verify_masks(
    kind: str,
    inputs: Mapping[str, Any],
    pairs: list[tuple[str, Any, Any]],
) -> list[torch.Tensor | None]:
    def _opt_t(val: Any) -> torch.Tensor | None:
        return val if isinstance(val, torch.Tensor) else None

    if kind == "pairformer" and len(pairs) == 2:
        return [_opt_t(inputs.get("seq_mask")), _opt_t(inputs.get("pair_mask"))]
    if kind in ("pair_only", "esmfold2") and len(pairs) == 1:
        pm_raw = _opt_t(inputs.get("pair_mask"))
        z_in = inputs.get("z")
        if (
            pm_raw is not None
            and isinstance(z_in, torch.Tensor)
            and pm_raw.ndim == z_in.ndim - 2
            and tuple(pm_raw.shape) == tuple(z_in.shape[:-2])
        ):
            pm_raw = _promote_pair_only_mask(pm_raw, z_in, target_dtype=z_in.dtype)
        return [pm_raw]
    if kind == "diffusion" and len(pairs) == 1:
        return [_opt_t(inputs.get("seq_mask"))]
    if kind in ("atom_transformer", "atom_swa_transformer") and len(pairs) == 1:
        return [_opt_t(inputs.get("atom_mask"))]
    if kind == "msa_module":
        if bool(inputs.get("return_z_only", False)) and len(pairs) == 1:
            return [_opt_t(inputs.get("pair_mask"))]
        if len(pairs) == 2:
            if bool(inputs.get("return_z_first", False)):
                return [_opt_t(inputs.get("pair_mask")), _opt_t(inputs.get("msa_mask"))]
            return [_opt_t(inputs.get("msa_mask")), _opt_t(inputs.get("pair_mask"))]
    return [None] * len(pairs)


def _verify_non_cuda_output(
    state: _ConvertedModuleState,
    kind: str,
    inputs: Mapping[str, Any],
    ref_out: Any,
    nat_out: Any,
    *,
    primary_t: torch.Tensor,
    ver_tuple: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    ver_mode: str = "non_cuda_fwd",
) -> tuple[bool, Any, str, dict[str, Any]]:
    struct_ok, struct_reason = verify_output_structure(ref_out, nat_out)
    if not struct_ok:
        return False, ref_out, f"output_structure_mismatch:{struct_reason}", {}
    if isinstance(ref_out, torch.Tensor):
        pairs = [("out", ref_out, nat_out)]
    elif (
        kind == "diffusion"
        and bool(getattr(state.desc.arch, "returns_tuple", False))
        and _is_empty_list_tensor_tuple(ref_out)
        and _is_empty_list_tensor_tuple(nat_out)
    ):
        pairs = [("a", ref_out[0], nat_out[0])]
    elif isinstance(ref_out, tuple) and isinstance(nat_out, tuple) and len(ref_out) == len(nat_out):
        pairs = [
            (f"out{i}", rt, nt)
            for i, (rt, nt) in enumerate(zip(ref_out, nat_out))
            if rt is not None or nt is not None
        ]
    else:
        return False, ref_out, "output_structure_mismatch:unsupported_return_type", {}
    metrics: dict[str, Any] = {}
    for name, rt, nt in pairs:
        hard_ok, hard_reason = _check_tensor_pair_hard(name, rt, nt)
        if not hard_ok:
            return False, ref_out, hard_reason, metrics
    pair_masks = _non_cuda_verify_masks(kind, inputs, pairs)
    for (name, rt, nt), mask_t in zip(pairs, pair_masks):
        ok_t, m_t = _check_parity_tensor(name, rt, nt, mask_t)
        metrics.update(m_t)
        if not ok_t:
            return False, ref_out, str(m_t.get("reason", f"{name}_mismatch")), metrics
    ver_key = (
        state.desc.arch.fingerprint,
        ver_tuple,
        str(primary_t.device),
        kind,
        _semantic_call_sig(kind, inputs, args, kwargs),
        ver_mode,
    )
    with state.lock:
        state.verified_keys.add(ver_key)
        state.verify_status = "passed"
        state.verify_mode = "non_cuda_direct"
    return True, nat_out, "ok", metrics


def _install_wrapper(state: _ConvertedModuleState) -> bool:
    mod = state.mod_ref()
    assert mod is not None
    orig_forward = state.get_orig_forward()
    assert orig_forward is not None
    saved_fwd_kind = state.saved_orig_forward[0] if isinstance(state.saved_orig_forward, tuple) else "attr"
    eff_orig_sig = state.orig_sig
    if eff_orig_sig is None:
        try:
            eff_orig_sig = inspect.signature(orig_forward)
        except (TypeError, ValueError):
            eff_orig_sig = None

    def _wrapper_factory(orig_attr: Any) -> Callable[..., Any]:
        orig_caller = _make_orig_caller(orig_attr, saved_fwd_kind)

        @_wraps_non_retaining(orig_forward)
        def _converted_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
            cur_mod = self

            def _fallback(reason: str) -> Any:
                _record_fallback(state, reason)
                return orig_caller(cur_mod, *args, **kwargs)

            if not state.active or not native_trunk_enabled():
                return _fallback("inactive_or_disabled")
            if os.environ.get("OPENDDE_FOLDCP_MODE", "").strip().lower() == "distributed":
                return _fallback("opendde_foldcp_distributed")
            if _is_dynamo_compiling():
                return _fallback("dynamo_compiling")

            # Regime 3: training, late hooks, parameter/child swaps, or requires_grad (with autograd on) -> immediate fail-open.
            if cur_mod.training:
                return _fallback("training_mode")
            grad_on = _boltz2_plugin._autograd_active(torch)
            frozen_ok, ver_tuple = _check_or_refresh_frozen_plan(state, cur_mod, grad_on=grad_on)
            if not frozen_ok:
                return _fallback(state.frozen_fail_reason or "param_requires_grad")

            parsed = _parse_call_inputs(state.arg_style, eff_orig_sig, args, kwargs)
            if parsed is None:
                return _fallback("unsupported_call_signature_or_extra_bias")
            kind, inputs = parsed

            if kind in ("atom_transformer", "atom_swa_transformer"):
                a_t = inputs["a"]
                if a_t.is_cuda and a_t.dtype == torch.float32 and not bf16_denoiser_enabled():
                    return _fallback("diff_strict_fp32_enabled")
                if a_t.is_cuda and a_t.dtype == torch.float16:
                    return _fallback("unsupported_cuda_dtype:torch.float16")
                if a_t.device.type in ("xla", "mps"):
                    am_opt = inputs.get("atom_mask")
                    if am_opt is not None and am_opt.device != a_t.device:
                        return _fallback("mask_device_mismatch")
                    if grad_on and am_opt is not None and am_opt.requires_grad:
                        return _fallback("mask_requires_grad")
                    _resolve_call_mask_flags_and_class(kind, inputs)
                    handled_nc, out_nc, reason_nc = _try_non_cuda_device_dispatch(
                        state, kind, cur_mod, inputs, primary_t=a_t, grad_on=grad_on
                    )
                    if handled_nc:
                        if state.verify:
                            ver_key_nc = (
                                state.desc.arch.fingerprint,
                                ver_tuple,
                                str(a_t.device),
                                kind,
                                _semantic_call_sig(kind, inputs, args, kwargs),
                                "non_cuda_fwd",
                            )
                            with state.lock:
                                already_ver_nc = ver_key_nc in state.verified_keys
                            if not already_ver_nc:
                                try:
                                    ref_nc = orig_caller(cur_mod, *args, **_sanitize_optional_kernel_kwargs(kwargs))
                                except (ModuleNotFoundError, ImportError) as imp_exc:
                                    with state.lock:
                                        state.verify_status = "skipped_missing_orig_dep"
                                        state.verify_mode = "native_only_missing_dep"
                                    logger.debug(
                                        "Skipping non-CUDA verify for %s due to missing optional dep: %s",
                                        kind,
                                        imp_exc,
                                    )
                                else:
                                    ok_nc, out_nc, fail_nc, metrics_nc = _verify_non_cuda_output(
                                        state, kind, inputs, ref_nc, out_nc,
                                        primary_t=a_t, ver_tuple=ver_tuple, args=args, kwargs=kwargs,
                                    )
                                    if not ok_nc:
                                        _revert_state(state, fail_nc, metrics_nc)
                                        _record_fallback(state, fail_nc)
                                        return out_nc
                        _record_native_hit(state, a_t, 1)
                        return out_nc
                    return _fallback(reason_nc)
                if grad_on and a_t.requires_grad:
                    return _fallback("input_requires_grad_bwd_disabled")
                if kind == "atom_swa_transformer":
                    mod_t = inputs["mod_6way"]
                    bsz_s, n_s, c_s_in = (int(d) for d in a_t.shape)
                    nb_s = int(state.desc.arch.n_blocks)
                    c_arch = int(state.desc.arch.C_s)
                    mshape = tuple(int(d) for d in mod_t.shape)
                    mod_ok = c_s_in == c_arch and (
                        (len(mshape) == 4 and mshape[0] == nb_s and mshape[1] in (1, bsz_s) and mshape[2] == n_s and mshape[3] == 6 * c_arch)
                        or (len(mshape) == 3 and nb_s == 1 and mshape[0] in (1, bsz_s) and mshape[1] == n_s and mshape[2] == 6 * c_arch)
                        or (len(mshape) == 3 and nb_s > 1 and mshape[0] == nb_s and mshape[1] == n_s and mshape[2] == 6 * c_arch)
                    )
                    if not mod_ok:
                        return _fallback("unsupported_swa_mod_shape")
                elif not bool(int(state.slab_op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS)):
                    pb_t = inputs["pair_bias"]
                    n_atoms_in = int(a_t.shape[-2])
                    w_q_arch = int(state.desc.arch.w_q or 32)
                    w_k_arch = int(state.desc.arch.w_k or 128)
                    eff_w_in = (n_atoms_in + w_q_arch - 1) // w_q_arch
                    c_z_arch = int(state.desc.arch.C_z)
                    pb_shape = tuple(int(d) for d in pb_t.shape)
                    if c_z_arch <= 0 or pb_shape not in (
                        (eff_w_in, w_q_arch, w_k_arch, c_z_arch),
                        (1, eff_w_in, w_q_arch, w_k_arch, c_z_arch),
                    ):
                        return _fallback("unsupported_atom_raw_bias_shape")
                mask_flags, mask_class = _resolve_call_mask_flags_and_class(kind, inputs)
                primary_t = a_t
                save_for_bwd = False
            elif kind == "diffusion":
                a_t = inputs["a"]
                s_cond_t: torch.Tensor = inputs["s_cond"]
                z_bias_t: torch.Tensor = inputs["z_bias"]
                sm_opt = inputs.get("seq_mask")
                precomp_bias = bool(int(state.slab_op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
                if (
                    not precomp_bias
                    and state.desc.arch.dialect in ("biohub", "biohub_esmfold2")
                    and int(a_t.shape[0]) != inputs.get("_num_diffusion_samples", 1)
                ):
                    return _fallback("num_diffusion_samples_mismatch")
                if a_t.is_cuda and a_t.dtype == torch.float32 and not bf16_denoiser_enabled():
                    return _fallback("diff_strict_fp32_enabled")
                if a_t.is_cuda and a_t.dtype == torch.float16:
                    return _fallback("unsupported_cuda_dtype:torch.float16")
                if a_t.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                    return _fallback(f"unsupported_dtype:{a_t.dtype}")
                if not (a_t.is_cuda and bf16_denoiser_enabled()):
                    if s_cond_t.dtype != a_t.dtype or z_bias_t.dtype != a_t.dtype:
                        return _fallback("mixed_input_dtypes")
                elif s_cond_t.dtype not in (torch.float32, torch.bfloat16) or z_bias_t.dtype not in (torch.float32, torch.bfloat16):
                    return _fallback("mixed_input_dtypes")
                if s_cond_t.device != a_t.device or z_bias_t.device != a_t.device:
                    return _fallback("mixed_input_devices")
                if sm_opt is not None and sm_opt.device != a_t.device:
                    return _fallback("mask_device_mismatch")
                if a_t.is_cuda and _detect_arch_id_for_device(a_t.device) is None:
                    return _fallback("unsupported_cuda_arch")
                if a_t.device.type in ("xla", "mps"):
                    if grad_on and sm_opt is not None and sm_opt.requires_grad:
                        return _fallback("mask_requires_grad")
                    _resolve_call_mask_flags_and_class(kind, inputs)
                    handled_nc, out_nc, reason_nc = _try_non_cuda_device_dispatch(
                        state, kind, cur_mod, inputs, primary_t=a_t, grad_on=grad_on
                    )
                    if handled_nc:
                        if state.verify:
                            ver_key_nc = (
                                state.desc.arch.fingerprint,
                                ver_tuple,
                                str(a_t.device),
                                kind,
                                _semantic_call_sig(kind, inputs, args, kwargs),
                                "non_cuda_fwd",
                            )
                            with state.lock:
                                already_ver_nc = ver_key_nc in state.verified_keys
                            if not already_ver_nc:
                                try:
                                    ref_nc = orig_caller(cur_mod, *args, **_sanitize_optional_kernel_kwargs(kwargs))
                                except (ModuleNotFoundError, ImportError) as imp_exc:
                                    with state.lock:
                                        state.verify_status = "skipped_missing_orig_dep"
                                        state.verify_mode = "native_only_missing_dep"
                                    logger.debug(
                                        "Skipping non-CUDA verify for %s due to missing optional dep: %s",
                                        kind,
                                        imp_exc,
                                    )
                                else:
                                    ok_nc, out_nc, fail_nc, metrics_nc = _verify_non_cuda_output(
                                        state, kind, inputs, ref_nc, out_nc,
                                        primary_t=a_t, ver_tuple=ver_tuple, args=args, kwargs=kwargs,
                                    )
                                    if not ok_nc:
                                        _revert_state(state, fail_nc, metrics_nc)
                                        _record_fallback(state, fail_nc)
                                        return out_nc
                        _record_native_hit(state, a_t, 1)
                        return out_nc
                    return _fallback(reason_nc)
                if grad_on and (
                    a_t.requires_grad
                    or s_cond_t.requires_grad
                    or z_bias_t.requires_grad
                    or (sm_opt is not None and sm_opt.requires_grad)
                ):
                    return _fallback("input_requires_grad_bwd_disabled")
                eff_c_s_cond = int(state.desc.arch.C_s_cond) or int(state.desc.arch.C_s)
                if int(s_cond_t.shape[-1]) != eff_c_s_cond:
                    return _fallback("unsupported_diffusion_s_cond_width")
                seq_len = int(a_t.shape[1])
                h_s = int(state.desc.arch.H_s)
                n_blk = int(state.desc.arch.n_blocks)
                c_z_arch = int(state.desc.arch.C_z)
                if precomp_bias:
                    ok_3d = z_bias_t.ndim == 3 and tuple(z_bias_t.shape) == (h_s, seq_len, seq_len)
                    ok_4d_b1 = z_bias_t.ndim == 4 and tuple(z_bias_t.shape) == (1, h_s, seq_len, seq_len)
                    ok_4d_nb = (
                        z_bias_t.ndim == 4
                        and tuple(z_bias_t.shape) == (n_blk, h_s, seq_len, seq_len)
                    )
                    ok_packed_4d = (
                        z_bias_t.ndim == 4
                        and tuple(z_bias_t.shape) == (1, seq_len, seq_len, n_blk * h_s)
                    )
                    ok_packed_3d = (
                        z_bias_t.ndim == 3
                        and tuple(z_bias_t.shape) == (seq_len, seq_len, n_blk * h_s)
                    )
                    if not (ok_3d or ok_4d_b1 or ok_4d_nb or ok_packed_4d or ok_packed_3d):
                        return _fallback("unsupported_diffusion_bias_shape")
                else:
                    ok_z3 = z_bias_t.ndim == 3 and tuple(z_bias_t.shape) == (seq_len, seq_len, c_z_arch)
                    ok_z4 = z_bias_t.ndim == 4 and tuple(z_bias_t.shape) == (1, seq_len, seq_len, c_z_arch)
                    eff_fusion = bool(inputs.get("_enable_efficient_fusion", False))
                    ok_cf3 = eff_fusion and z_bias_t.ndim == 3 and tuple(z_bias_t.shape) == (c_z_arch, seq_len, seq_len)
                    ok_cf4 = eff_fusion and z_bias_t.ndim == 4 and tuple(z_bias_t.shape) == (1, c_z_arch, seq_len, seq_len)
                    if not (ok_z3 or ok_z4 or ok_cf3 or ok_cf4):
                        return _fallback("unsupported_diffusion_z_shape")
                eb_opt = inputs.get("extra_attn_bias")
                if eb_opt is not None:
                    if grad_on and eb_opt.requires_grad:
                        return _fallback("extra_attn_bias_requires_grad")
                    if not _boltz2_plugin._has_diff_precompute_op():
                        return _fallback("extra_attn_bias_requires_precompute_op")
                    eb_shape = tuple(int(d) for d in eb_opt.shape)
                    eb_ok = eb_shape in (
                        (seq_len, seq_len),
                        (1, seq_len, seq_len),
                        (seq_len, seq_len, 1),
                        (h_s, seq_len, seq_len),
                        (1, 1, seq_len, seq_len),
                        (1, h_s, seq_len, seq_len),
                        (n_blk, h_s, seq_len, seq_len),
                        (1, n_blk, h_s, seq_len, seq_len),
                    ) or (
                        eb_opt.ndim == 4
                        and eb_shape[1] in (1, h_s)
                        and eb_shape[2:] == (seq_len, seq_len)
                        and eb_opt.stride(0) == 0
                    )
                    if not eb_ok:
                        return _fallback("extra_attn_bias_shape_mismatch")
                mask_flags, mask_class = _resolve_call_mask_flags_and_class(kind, inputs)
                if (
                    not precomp_bias
                    and bool(getattr(state.desc.arch, "has_pair_norm_bias", False))
                    and not (a_t.device.type == "cuda" and _boltz2_plugin._has_diff_precompute_op())
                ):
                    return _fallback("pair_norm_bias_requires_precomp")
                primary_t = a_t
                save_for_bwd = False
            else:
                if inputs.get("is_opendde_dict_msa", False):
                    prep_fn = getattr(cur_mod, "_prepare_msa_sample", None)
                    if not callable(prep_fn):
                        return _fallback("opendde_msa_no_prepare_fn")
                    s_inp = inputs["s_inputs"]
                    if grad_on and s_inp.requires_grad:
                        return _fallback("input_requires_grad_bwd_disabled")
                    with torch.no_grad():
                        m_sample = prep_fn(
                            input_feature_dict=inputs["input_feature_dict"],
                            s_inputs=s_inp,
                        )
                    if m_sample is None:
                        return _fallback("opendde_msa_empty")
                    if not isinstance(m_sample, torch.Tensor) or m_sample.ndim not in (3, 4):
                        return _fallback("opendde_msa_bad_sample")
                    inputs["m"] = m_sample
                z: torch.Tensor = inputs["z"]
                s_opt = inputs.get("s")
                m_opt = inputs.get("m")
                sm_opt = inputs.get("seq_mask")
                pm_opt = inputs.get("pair_mask")
                mm_opt = inputs.get("msa_mask")

                if z.ndim >= 3 and int(z.shape[-3]) != int(z.shape[-2]):
                    return _fallback("non_square_pair_grid")

                act_tensors = [t for t in (s_opt, m_opt, z) if isinstance(t, torch.Tensor)]
                if any(t.is_cuda and t.dtype == torch.float16 for t in act_tensors):
                    return _fallback("unsupported_cuda_dtype:torch.float16")
                if kind == "esmfold2":
                    rec_ok, n_passes = _resolve_esmfold2_recycles(
                        cur_mod, state.orig_sig, inputs.get("_recycles_raw")
                    )
                    if not rec_ok:
                        return _fallback("unsupported_esmfold2_recycles")
                    inputs["_n_passes"] = int(n_passes)

                if z.is_cuda:
                    for t in act_tensors:
                        if t.dtype not in (torch.float32, torch.bfloat16):
                            return _fallback(f"unsupported_cuda_dtype:{t.dtype}")
                    if _detect_arch_id_for_device(z.device) is None:
                        return _fallback("unsupported_cuda_arch")
                else:
                    for t in act_tensors:
                        if t.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                            return _fallback(f"unsupported_dtype:{t.dtype}")

                pm_chk = (
                    _promote_pair_only_mask(pm_opt, z, target_dtype=z.dtype)
                    if (kind in ("pair_only", "esmfold2") and isinstance(pm_opt, torch.Tensor))
                    else pm_opt
                )
                if not _supported_batch_and_masks_for_call(
                    kind, z, s=s_opt, m=m_opt, seq_mask=sm_opt, pair_mask=pm_chk, msa_mask=mm_opt
                ):
                    return _fallback("unsupported_batch_or_masks")
                if grad_on and (
                    (sm_opt is not None and sm_opt.requires_grad)
                    or (pm_opt is not None and pm_opt.requires_grad)
                    or (mm_opt is not None and mm_opt.requires_grad)
                ):
                    return _fallback("mask_requires_grad")
                mask_inputs = (
                    {**inputs, "pair_mask": pm_chk}
                    if (kind in ("pair_only", "esmfold2") and pm_chk is not pm_opt)
                    else inputs
                )
                mask_flags, mask_class = _resolve_call_mask_flags_and_class(kind, mask_inputs)
                if not _boltz2_plugin._is_pair_mask_supported_for_native(mask_class):
                    return _fallback("non_separable_2d_mask" if mask_class == "non_separable" else "unclassifiable_pair_mask")
                eb_opt = inputs.get("extra_attn_bias")
                if eb_opt is not None and grad_on and eb_opt.requires_grad:
                    return _fallback("extra_attn_bias_requires_grad")
                if z.is_cuda:
                    if eb_opt is not None and _pairformer_extra_attn_bias_kwarg() is None:
                        return _fallback("extra_single_attn_bias_unsupported")
                    if eb_opt is not None and z.ndim == 4 and int(z.shape[0]) > 1:
                        return _fallback("extra_single_attn_bias_batched_unsupported")
                    if kind == "msa_module" and state.desc.arch.C_opm != 32:
                        return _fallback("msa_unsupported_c_opm")
                    if kind == "msa_module" and state.desc.arch.C_z > 512:
                        return _fallback("msa_unsupported_c_z")
                elif z.device.type in ("xla", "mps"):
                    dispatch_inputs = mask_inputs if z.device.type == "mps" else inputs
                    handled_nc, out_nc, reason_nc = _try_non_cuda_device_dispatch(
                        state, kind, cur_mod, dispatch_inputs, primary_t=z, grad_on=grad_on
                    )
                    if handled_nc:
                        if state.verify:
                            nc_bwd = bool(grad_on and z.requires_grad)
                            nc_mode = "non_cuda_bwd" if nc_bwd else "non_cuda_fwd"
                            ver_key_nc = (
                                state.desc.arch.fingerprint,
                                ver_tuple,
                                str(z.device),
                                kind,
                                _semantic_call_sig(kind, dispatch_inputs, args, kwargs),
                                nc_mode,
                            )
                            with state.lock:
                                already_ver_nc = ver_key_nc in state.verified_keys
                            if not already_ver_nc:
                                try:
                                    if nc_bwd:
                                        with torch.no_grad():
                                            ref_nc = orig_caller(cur_mod, *args, **_sanitize_optional_kernel_kwargs(kwargs))
                                    else:
                                        ref_nc = orig_caller(cur_mod, *args, **_sanitize_optional_kernel_kwargs(kwargs))
                                except (ModuleNotFoundError, ImportError) as imp_exc:
                                    with state.lock:
                                        state.verify_status = "skipped_missing_orig_dep"
                                        state.verify_mode = "native_only_missing_dep"
                                    logger.debug(
                                        "Skipping non-CUDA verify for %s due to missing optional dep: %s",
                                        kind,
                                        imp_exc,
                                    )
                                else:
                                    ok_nc, out_nc, fail_nc, metrics_nc = _verify_non_cuda_output(
                                        state, kind, dispatch_inputs, ref_nc, out_nc,
                                        primary_t=z, ver_tuple=ver_tuple, args=args, kwargs=kwargs,
                                        ver_mode=nc_mode,
                                    )
                                    if not ok_nc:
                                        _revert_state(state, fail_nc, metrics_nc)
                                        _record_fallback(state, fail_nc)
                                        if nc_bwd:
                                            return orig_caller(cur_mod, *args, **_sanitize_optional_kernel_kwargs(kwargs))
                                        return out_nc
                        _record_native_hit(state, z, 1)
                        return out_nc
                    return _fallback(reason_nc)

                # Regime 1 (zero-tape inference) vs Regime 2 (frozen-weight dgrad).
                grad_enabled = grad_on
                any_input_req_grad = any(t.requires_grad for t in act_tensors)
                save_for_bwd = False
                if grad_enabled and any_input_req_grad:
                    if eb_opt is not None:
                        return _fallback("extra_attn_bias_bwd_unsupported")
                    if not state.enable_frozen_bwd or kind == "msa_module":
                        return _fallback("input_requires_grad_bwd_disabled")
                    if not _is_native_pf_bwd_supported(
                        model_kind=int(state.desc.arch.model_kind),
                        op_flags=int(state.slab_op_flags),
                        c_z=int(state.desc.arch.C_z),
                        h_tri=int(state.desc.arch.H_tri),
                        d_tri=int(state.desc.arch.D_tri),
                    ):
                        return _fallback("native_bwd_unsupported_geometry_or_flags")
                    if not _allow_auto_bwd_for_h_tri(
                        int(state.desc.arch.C_z),
                        int(state.desc.arch.H_tri),
                        int(state.slab_op_flags),
                        d_tri=int(state.desc.arch.D_tri),
                    ):
                        return _fallback("wide_h_tri_bwd_disabled_auto")
                    if not _tape_fits_budget(state.desc.arch, inputs, state.vram_tape_budget_gb):
                        return _fallback("tape_exceeds_vram_budget")
                    save_for_bwd = True
                primary_t = z

            # Stage 3: Mandatory first-use numerical verification gate.
            if state.verify:
                assert ver_tuple is not None
                call_sig = _semantic_call_sig(kind, inputs, args, kwargs)
                geom = (
                    _shape_regime(
                        kind,
                        inputs,
                        mask_class=mask_class,
                        arch=state.desc.arch,
                        slab_op_flags=int(state.slab_op_flags),
                        mask_flags=int(mask_flags),
                    ),
                    "bwd" if save_for_bwd else "fwd",
                    call_sig,
                )
                ver_key = (
                    state.desc.arch.fingerprint,
                    ver_tuple,
                    int(state.frozen_binding_gen),
                    str(primary_t.device),
                    tuple(str(x) for x in _input_dtype_key(kind, inputs)),
                    int(state.slab_op_flags),
                    geom,
                )
                with state.lock:
                    already_verified = ver_key in state.verified_keys
                if not already_verified:
                    if _is_capturing_on_tensor(primary_t):
                        return _fallback("cuda_graph_capture_unverified")
                    try:
                        ok, metrics, hit_delta = _verify_first_use(
                            state, kind, inputs, verify_bwd=save_for_bwd
                        )
                    except _PairNormBiasRequiresPrecompError:
                        return _fallback("pair_norm_bias_requires_precomp")
                    report = state.report_ref() if state.report_ref is not None else None
                    if hit_delta > 0:
                        with state.lock:
                            state.cuda_kernel_hits += hit_delta
                        if report is not None:
                            report.native_dispatch_hits += hit_delta
                            report.cuda_dispatch_hits += hit_delta
                    if not ok:
                        reason = str(metrics.get("reason", "verify_failed"))
                        _revert_state(state, reason, metrics)
                        _record_fallback(state, reason)
                        return orig_caller(cur_mod, *args, **kwargs)
                    with state.lock:
                        if metrics.get("verify_status") == "skipped_missing_orig_dep":
                            state.verify_status = "skipped_missing_orig_dep"
                            state.verify_mode = str(metrics.get("verify_mode", "native_only_missing_dep"))
                        else:
                            state.verified_keys.add(ver_key)
                            state.verify_status = "passed"
                            state.verify_mode = str(metrics.get("verify_mode", "direct"))
                            state.fp32_metrics = dict(metrics.get("fp32_metrics", {}))
                            state.direct_metrics = dict(metrics.get("direct_metrics", {}))
                    _sync_state_stats(state)

            prev_hint = getattr(_MASK_FLAG_HINT, "value", None)
            _MASK_FLAG_HINT.value = (id(state), id(inputs), int(mask_flags))
            try:
                out, hit_delta = _run_native_dispatch(state, kind, inputs, save_for_bwd=save_for_bwd)
            except _PairNormBiasRequiresPrecompError:
                return _fallback("pair_norm_bias_requires_precomp")
            except _UnsupportedPairMaskError:
                return _fallback("non_separable_2d_mask")
            except UnsupportedCudaArchError:
                return _fallback("unsupported_cuda_arch")
            except _GraphCaptureUncachedSlabError:
                return _fallback("cuda_graph_capture_uncached_slab")
            except Exception as exc:
                if state.strict:
                    raise
                return _fallback(f"native_dispatch_error:{type(exc).__name__}")
            finally:
                _MASK_FLAG_HINT.value = prev_hint
            _record_native_hit(state, primary_t, hit_delta)
            return out

        return _converted_forward

    return patch_instance_method(
        mod,
        "forward",
        _wrapper_factory,
        owner_plugin="torch.convert",
        strict=state.strict,
        source=PATCH_SOURCE_EXPLICIT,
        allow_autopth_takeover=True,
    )


def _resolve_mode_flags(mode: str, *, allow_fp8: bool) -> tuple[int, bool]:
    """Return ``(precision_op_flags, enable_frozen_bwd)`` for requested *mode*."""
    if mode not in _VALID_MODES:
        valid = ", ".join(sorted(_VALID_MODES))
        raise ValueError(f"Unsupported convert mode {mode!r}; expected one of: {valid}")
    if mode in _FP8_MODES and not allow_fp8:
        raise ValueError(f"mode={mode!r} requires allow_fp8=True")
    if mode in ("exact", "bf16"):
        return 0, True
    if mode == "auto":
        if allow_fp8 and configured_precision() == "fast":
            try:
                arch_id = int(detect_cuda_arch_id())
            except Exception:
                arch_id = 0
            if arch_id >= 120:
                return int(OpFlag.FAST_MXFP8), False
            if arch_id >= 89:
                return int(OpFlag.FAST_FP8_F16), False
        return 0, True
    if mode == "inference":
        return 0, False
    if mode in ("fast_mxfp8", "mxfp8"):
        return int(OpFlag.FAST_MXFP8), False
    if mode == "fast_fp8_f16":
        return int(OpFlag.FAST_FP8_F16), False
    if mode == "comp_storage":
        return int(OpFlag.COMP_HBM_STORAGE), True
    return 0, True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def inspect_model(
    model: nn.Module,
    *,
    enable_frozen_bwd: bool = True,
    allow_fp8: bool | None = None,
) -> list[ConvertedModuleDescriptor]:
    """Dry-run structural + 1-block meta/FX inspection without mutating *model*."""
    eff_allow_fp8 = (configured_precision() == "fast") if allow_fp8 is None else bool(allow_fp8)
    candidates = _discover_bottom_up(model)
    out: list[ConvertedModuleDescriptor] = []
    for cand in candidates:
        desc = _stage2_verify_candidate(
            cand,
            enable_frozen_bwd=enable_frozen_bwd,
            allow_fp8=eff_allow_fp8,
            prec_flags=0,
        )
        out.append(desc)
    return out


_TRUSTED_DIFFUSION_MODULE_PREFIXES: tuple[str, ...] = (
    "opendde.",
    "protenix.",
    "boltz.",
    "boltzgen.",
)


def _is_trusted_diffusion_passthrough(mod: nn.Module) -> bool:
    """Return True only for known pure-conditioning diffusion containers."""
    cls = type(mod)
    mod_path = str(getattr(cls, "__module__", "") or "")
    cls_name = str(getattr(cls, "__name__", "") or "")
    if not mod_path.startswith(_TRUSTED_DIFFUSION_MODULE_PREFIXES):
        return False
    return (
        cls_name.endswith("DiffusionModule")
        or cls_name.endswith("AtomDiffusion")
        or cls_name.endswith("DiffusionModel")
    )


def _install_parent_diffusion_hoist_scopes(
    model: nn.Module,
    *,
    verbose: bool = False,
    autopth_noticed: set[tuple[str, str]] | None = None,
) -> int:
    """Wrap parent ``DiffusionModule`` / ``AtomDiffusion`` ancestors with hoist scopes.

    Ensures standalone ``convert(model)`` runs (without Layer-2 plugins) push a
    ``ParentBiasHoistScope`` around converted ``diffusion_transformer`` children so
    200-step denoising achieves 199/200 parent-scope pair-bias hoist hits.
    Recognized OpenDDE/Protenix/Boltz-2/BoltzGen containers receive
    ``trusted_passthrough=True`` so ephemeral contiguous permutations of
    ``z_trunk`` hoist cleanly while unknown custom modules stay strict.
    Skips any module already owned by a non-``auto_pth`` Layer-2 plugin or
    ``torch.convert``; cleanly takes over ``auto_pth`` patches on *model* only.
    """
    with _CONVERT_LOCK:
        conv_diff_mods = {
            m
            for m in model.modules()
            if m in _CONVERT_STATE and _CONVERT_STATE[m].desc.arch.family == "diffusion_transformer"
        }
    if not conv_diff_mods:
        return 0
    installed_count = 0
    seen = autopth_noticed if autopth_noticed is not None else set()

    def _make_scope_factory(attr_name: str, orig_kind: str) -> Callable[[Any], Callable[..., Any]]:
        def _factory(orig_attr: Any) -> Callable[..., Any]:
            meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

            def _scoped(self_mod: nn.Module, *args: Any, **kwargs: Any) -> Any:
                if (
                    not native_trunk_enabled()
                    or getattr(self_mod, "training", False)
                    or _boltz2_plugin._autograd_active(torch)
                ):
                    return _boltz2_plugin._invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)
                bind_fn, _ = _boltz2_plugin._get_orig_sig_target(orig_attr, orig_kind, self_mod)
                trusted_pt = _is_trusted_diffusion_passthrough(self_mod)
                with _boltz2_plugin._enter_boltz2_hoist_scope(
                    self_mod, bind_fn, args, kwargs, trusted_passthrough=trusted_pt
                ):
                    return _boltz2_plugin._invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if callable(meta):
                try:
                    functools.update_wrapper(_scoped, meta)
                except Exception:
                    pass
            return _scoped

        return _factory

    for path, mod in model.named_modules():
        cls_name = type(mod).__name__
        if not (
            cls_name.endswith("DiffusionModule")
            or cls_name.endswith("AtomDiffusion")
            or cls_name.endswith("DiffusionModel")
        ):
            continue
        with _CONVERT_LOCK:
            if mod in _CONVERT_STATE or mod in _PARENT_HOIST_STATE:
                continue
        if not any(sub in conv_diff_mods for sub in mod.modules()):
            continue
        if (
            is_instance_method_patched(mod, "forward")
            and get_instance_patch_source(mod, "forward") != PATCH_SOURCE_AUTO_PTH
        ):
            continue
        fwd_cls_owner, fwd_cls_src = _lookup_class_patch_info(type(mod), "forward")
        if fwd_cls_owner is not None and fwd_cls_src != PATCH_SOURCE_AUTO_PTH:
            continue
        inst_dict = getattr(mod, "__dict__", None)
        attrs_patched: list[str] = []
        took_over_via: tuple[str, str | None] | None = None
        for attr in ("forward", "sample", "preconditioned_network_forward"):
            if not callable(getattr(mod, attr, None)):
                continue
            inst_patched = is_instance_method_patched(mod, attr)
            inst_src = get_instance_patch_source(mod, attr) if inst_patched else None
            if inst_patched and inst_src != PATCH_SOURCE_AUTO_PTH:
                continue
            prev_inst_owner = get_instance_patch_owner(mod, attr) if inst_patched else None
            cls_owner, cls_src = _lookup_class_patch_info(type(mod), attr)
            if cls_owner is not None and cls_src != PATCH_SOURCE_AUTO_PTH:
                continue
            had_unpatched_inst_attr = (
                isinstance(inst_dict, dict)
                and attr in inst_dict
                and not isinstance(inst_dict[attr], _BoundInstancePatch)
            )
            okind = _capture_true_orig_kind(mod, attr)
            if patch_instance_method(
                mod,
                attr,
                _make_scope_factory(attr, okind),
                owner_plugin="torch.convert.hoist",
                strict=False,
                source=PATCH_SOURCE_EXPLICIT,
                allow_autopth_takeover=True,
            ):
                attrs_patched.append(attr)
                if inst_src == PATCH_SOURCE_AUTO_PTH:
                    took_over_via = ("instance", prev_inst_owner)
                elif (
                    took_over_via is None
                    and not had_unpatched_inst_attr
                    and cls_src == PATCH_SOURCE_AUTO_PTH
                ):
                    took_over_via = ("class", cls_owner)
        if attrs_patched:
            clear_instance_autopatch_opted_out(mod)
            with _CONVERT_LOCK:
                _PARENT_HOIST_STATE[mod] = tuple(attrs_patched)
            installed_count += 1
            if took_over_via is not None:
                _emit_autopth_takeover_notice(
                    path,
                    cls_name,
                    took_over_via[1],
                    via=took_over_via[0],
                    verbose=verbose,
                    seen=seen,
                )
    return installed_count


def convert(
    model: nn.Module,
    *,
    mode: str = "auto",
    verify: bool = True,
    allow_fp8: bool | None = None,
    vram_tape_budget_gb: float | str = "auto",
    compile_glue: bool = False,
    strict: bool = False,
    verbose: bool = False,
    cache: TorchWeightSlabCache | None = None,
) -> ConvertReport:
    """Convert eligible PyTorch submodules in *model* to native ``ariax-formers``.

    100% reversible via :func:`unconvert`. Automatically fails open on training,
    trainable parameters (when autograd is enabled), unrecognized hooks, dynamic
    control flow, unsupported architectures, or Stage 3 first-use verification
    mismatches. Eval-mode modules with ``p.requires_grad=True`` are wrapped as
    ``eval_nograd_only`` so ``torch.no_grad()`` / ``torch.inference_mode()``
    inference accelerates while grad-enabled calls fail open cleanly.
    """
    eff_allow_fp8 = (configured_precision() == "fast") if allow_fp8 is None else bool(allow_fp8)
    prec_flags, enable_frozen_bwd = _resolve_mode_flags(mode, allow_fp8=eff_allow_fp8)
    eff_verify = bool(verify or verify_enabled())
    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    report = ConvertReport(
        mode=mode,
        verify=eff_verify,
        allow_fp8=eff_allow_fp8,
        vram_tape_budget_gb=vram_tape_budget_gb,
        compile_glue=bool(compile_glue),
    )

    autopth_noticed: set[tuple[str, str]] = set()
    candidates = _discover_bottom_up(model)
    for cand in candidates:
        with _CONVERT_LOCK:
            already = cand.mod in _CONVERT_STATE
        if already:
            existing_desc = _CONVERT_STATE[cand.mod].desc
            skipped_desc = ConvertedModuleDescriptor(
                path=cand.path,
                module_type=existing_desc.module_type,
                arch=existing_desc.arch,
                eligible=True,
                status="skipped",
                reason="already_converted",
                detector=cand.detector,
                meta_fx_verified=existing_desc.meta_fx_verified,
                meta_fx_ms=existing_desc.meta_fx_ms,
                resolve_source=existing_desc.resolve_source,
            )
            report.skipped.append(skipped_desc)
            report.descriptors.append(skipped_desc)
            continue

        desc = _stage2_verify_candidate(
            cand,
            enable_frozen_bwd=enable_frozen_bwd,
            allow_fp8=eff_allow_fp8,
            prec_flags=prec_flags,
        )
        if not desc.eligible or cand.extractor is None:
            report.rejected.append(desc)
            report.descriptors.append(desc)
            if strict and desc.status == "rejected":
                raise ValueError(
                    f"Module {desc.path!r} ({desc.module_type}) rejected: {desc.reason}"
                )
            continue

        inst_dict = getattr(cand.mod, "__dict__", None)
        had_unpatched_inst_fwd = (
            isinstance(inst_dict, dict)
            and "forward" in inst_dict
            and not isinstance(inst_dict["forward"], _BoundInstancePatch)
        )
        prev_inst_owner = get_instance_patch_owner(cand.mod, "forward")
        prev_inst_src = get_instance_patch_source(cand.mod, "forward")
        cls_owner, cls_src = _lookup_class_patch_info(type(cand.mod), "forward")
        # A lazy class wrapper owns the method even before its first forward.
        # Apply the same ownership rule as the parent hoist and warm instance paths,
        # except when the owning plugin itself delegates into convert(inst).
        if (
            cls_owner is not None
            and cls_src != PATCH_SOURCE_AUTO_PTH
            and not _is_delegated_from_owning_plugin(cls_owner)
        ):
            if strict:
                raise PatchOwnershipError(
                    f"{type(cand.mod).__name__}.forward is already owned by plugin {cls_owner!r}"
                )
            skip_desc = replace(desc, eligible=False, status="skipped", reason="patch_ownership_conflict")
            report.skipped.append(skip_desc)
            report.descriptors.append(skip_desc)
            continue

        if cand.arg_style in ("bg_mini_trimul", "bg_cond_trans", "bg_miniformer", "bg_miniformer_noseq"):
            orig_forward, saved_fwd = _capture_true_orig_forward(cand.mod)
            orig_fwd_ref = _make_non_retaining_forward_ref(cand.mod, orig_forward)
            del orig_forward
            conv_desc = ConvertedModuleDescriptor(
                path=desc.path,
                module_type=desc.module_type,
                arch=desc.arch,
                eligible=True,
                status="converted",
                reason="ok",
                detector=desc.detector,
                meta_fx_verified=desc.meta_fx_verified,
                meta_fx_ms=desc.meta_fx_ms,
                resolve_source=desc.resolve_source,
            )
            state = _ConvertedModuleState(
                path=cand.path,
                mod_ref=weakref.ref(cand.mod),
                saved_orig_forward=saved_fwd,
                orig_forward_ref=orig_fwd_ref,
                desc=conv_desc,
                extractor=cand.extractor,
                arg_style=cand.arg_style,
                slab_op_flags=int(desc.arch.op_flags) | int(prec_flags),
                cache=active_cache,
                report_ref=weakref.ref(report),
                verify=eff_verify,
                enable_frozen_bwd=False,
                vram_tape_budget_gb=vram_tape_budget_gb,
                compile_glue=bool(compile_glue),
                verbose=bool(verbose),
                orig_sig=None,
                strict=bool(strict),
                verify_status="pending" if eff_verify else "skipped",
                verify_mode="skipped",
            )
            try:
                installed = _install_boltzgen_wrapper(state)
            except PatchOwnershipError:
                if strict:
                    raise
                installed = False
            if not installed:
                skip_desc = ConvertedModuleDescriptor(
                    path=desc.path,
                    module_type=desc.module_type,
                    arch=desc.arch,
                    eligible=False,
                    status="skipped",
                    reason="patch_ownership_conflict",
                    detector=desc.detector,
                    meta_fx_verified=desc.meta_fx_verified,
                    meta_fx_ms=desc.meta_fx_ms,
                    resolve_source=desc.resolve_source,
                )
                report.skipped.append(skip_desc)
                report.descriptors.append(skip_desc)
                continue
            clear_instance_autopatch_opted_out(cand.mod)
            if prev_inst_src == PATCH_SOURCE_AUTO_PTH:
                _emit_autopth_takeover_notice(
                    cand.path,
                    desc.module_type,
                    prev_inst_owner,
                    via="instance",
                    verbose=bool(verbose),
                    seen=autopth_noticed,
                )
            elif prev_inst_src is None and not had_unpatched_inst_fwd and cls_src == PATCH_SOURCE_AUTO_PTH:
                _emit_autopth_takeover_notice(
                    cand.path,
                    desc.module_type,
                    cls_owner,
                    via="class",
                    verbose=bool(verbose),
                    seen=autopth_noticed,
                )
            active_cache.ensure_epoch_hook(cand.mod)
            with _CONVERT_LOCK:
                _CONVERT_STATE[cand.mod] = state
            _sync_state_stats(state)
            report.converted.append(conv_desc)
            report.descriptors.append(conv_desc)
            continue

        orig_forward, saved_fwd = _capture_true_orig_forward(cand.mod)
        orig_fwd_ref = _make_non_retaining_forward_ref(cand.mod, orig_forward)
        try:
            orig_sig: inspect.Signature | None = inspect.signature(orig_forward)
        except (TypeError, ValueError):
            orig_sig = None
        del orig_forward

        slab_flags = int(desc.arch.op_flags) | int(prec_flags)
        conv_desc = ConvertedModuleDescriptor(
            path=desc.path,
            module_type=desc.module_type,
            arch=desc.arch,
            eligible=True,
            status="converted",
            reason="ok",
            detector=desc.detector,
            meta_fx_verified=desc.meta_fx_verified,
            meta_fx_ms=desc.meta_fx_ms,
            resolve_source=desc.resolve_source,
        )
        state = _ConvertedModuleState(
            path=cand.path,
            mod_ref=weakref.ref(cand.mod),
            saved_orig_forward=saved_fwd,
            orig_forward_ref=orig_fwd_ref,
            desc=conv_desc,
            extractor=cand.extractor,
            arg_style=cand.arg_style,
            slab_op_flags=slab_flags,
            cache=active_cache,
            report_ref=weakref.ref(report),
            verify=eff_verify,
            enable_frozen_bwd=enable_frozen_bwd,
            vram_tape_budget_gb=vram_tape_budget_gb,
            compile_glue=bool(compile_glue),
            verbose=bool(verbose),
            orig_sig=orig_sig,
            strict=bool(strict),
            verify_status="pending" if eff_verify else "skipped",
            verify_mode="skipped",
        )
        try:
            installed = _install_wrapper(state)
        except PatchOwnershipError:
            if strict:
                raise
            installed = False
        if not installed:
            skip_desc = ConvertedModuleDescriptor(
                path=desc.path,
                module_type=desc.module_type,
                arch=desc.arch,
                eligible=False,
                status="skipped",
                reason="patch_ownership_conflict",
                detector=desc.detector,
                meta_fx_verified=desc.meta_fx_verified,
                meta_fx_ms=desc.meta_fx_ms,
                resolve_source=desc.resolve_source,
            )
            report.skipped.append(skip_desc)
            report.descriptors.append(skip_desc)
            continue
        clear_instance_autopatch_opted_out(cand.mod)
        if prev_inst_src == PATCH_SOURCE_AUTO_PTH:
            _emit_autopth_takeover_notice(
                cand.path,
                desc.module_type,
                prev_inst_owner,
                via="instance",
                verbose=bool(verbose),
                seen=autopth_noticed,
            )
        elif prev_inst_src is None and not had_unpatched_inst_fwd and cls_src == PATCH_SOURCE_AUTO_PTH:
            _emit_autopth_takeover_notice(
                cand.path,
                desc.module_type,
                cls_owner,
                via="class",
                verbose=bool(verbose),
                seen=autopth_noticed,
            )
        active_cache.ensure_epoch_hook(cand.mod)
        with _CONVERT_LOCK:
            _CONVERT_STATE[cand.mod] = state
        _sync_state_stats(state)
        report.converted.append(conv_desc)
        report.descriptors.append(conv_desc)

    _install_parent_diffusion_hoist_scopes(
        model,
        verbose=bool(verbose),
        autopth_noticed=autopth_noticed,
    )
    if verbose:
        logger.info("%s", report.summary())
    return report


def unconvert(model: nn.Module) -> int:
    """Restore every converted submodule inside *model* back to ``_orig_forward``."""
    restored = 0
    to_restore: list[tuple[nn.Module, _ConvertedModuleState]] = []
    hoist_to_restore: list[tuple[nn.Module, tuple[str, ...]]] = []
    with _CONVERT_LOCK:
        for mod in model.modules():
            state = _CONVERT_STATE.pop(mod, None)
            if state is not None:
                to_restore.append((mod, state))
            h_attrs = _PARENT_HOIST_STATE.pop(mod, None)
            if h_attrs is not None:
                hoist_to_restore.append((mod, h_attrs))
    for h_mod, h_attrs in hoist_to_restore:
        any_removed = False
        for attr in h_attrs:
            if unpatch_instance_method(h_mod, attr, "torch.convert.hoist"):
                any_removed = True
        if any_removed:
            mark_instance_autopatch_opted_out(h_mod)
            restored += 1
    if to_restore and torch.cuda.is_available():
        # Drain in-flight async kernels on the current stream before evicting
        # packed weight slabs so PyTorch's caching allocator never recycles an
        # in-use slab buffer into a subsequent model's allocation.
        is_cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        capturing = False
        if callable(is_cap_fn):
            try:
                capturing = bool(is_cap_fn())
            except RuntimeError:
                capturing = False
        if not capturing:
            try:
                torch.cuda.current_stream().synchronize()
            except RuntimeError:
                pass
    for mod, state in to_restore:
        with state.lock:
            state.active = False
        _boltzgen_plugin._ORIGINAL_INST_FORWARDS.pop(mod, None)
        if is_instance_method_patched(mod, "forward", owner_plugin="torch.convert"):
            unpatch_instance_method(mod, "forward", "torch.convert")
        mark_instance_autopatch_opted_out(mod)
        state.cache.evict_module(mod, remove_hook=True)
        GLOBAL_BOLTZGEN_TENSOR_CACHE.evict_module(mod, remove_hook=True)
        with _CONVERT_LOCK:
            _LAST_MODULE_STATS.pop(mod, None)
        restored += 1
    return restored


def conversion_stats(model: nn.Module) -> dict[str, Any]:
    """Return structured per-module and aggregate conversion telemetry for *model*.

    Includes both currently converted submodules and any submodules that were
    auto-reverted during Stage 3 verification (still alive under *model*).
    """
    modules: dict[str, dict[str, Any]] = {}
    with _CONVERT_LOCK:
        for path, mod in model.named_modules():
            state = _CONVERT_STATE.get(mod)
            if state is not None:
                modules[path] = _build_module_stats_dict(state)
                continue
            last = _LAST_MODULE_STATS.get(mod)
            if last is not None:
                snap = dict(last)
                snap["path"] = path
                modules[path] = snap
    return {
        "native_hits": sum(int(v.get("native_hits", 0)) for v in modules.values()),
        "cuda_kernel_hits": sum(int(v.get("cuda_kernel_hits", 0)) for v in modules.values()),
        "mps_kernel_hits": sum(int(v.get("mps_kernel_hits", 0)) for v in modules.values()),
        "cpu_kernel_hits": sum(int(v.get("cpu_kernel_hits", 0)) for v in modules.values()),
        "fallback_hits": sum(int(v.get("fallback_hits", 0)) for v in modules.values()),
        "modules": modules,
    }


__all__ = [
    "ArchitectureDescriptor",
    "ConvertReport",
    "ConvertedModuleDescriptor",
    "conversion_stats",
    "convert",
    "inspect_model",
    "unconvert",
]
