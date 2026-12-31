# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch JAX/Haiku plugin for ``google-deepmind/alphafold3@d620e0a7``.

Hooks the verified real Layer-2 Haiku module ``__call__`` boundaries:
  - ``alphafold3.model.network.modules:PairFormerIteration``
    ``__call__(self, act, pair_mask, single_act=None, seq_mask=None)``
    (pair-first args and pair-first ``(act, single_act)`` return when ``with_single=True``)
  - ``alphafold3.model.network.modules:EvoformerIteration``
    ``__call__(self, activations, masks)``
    (dict ``{'msa', 'pair'}`` in/out; ``OuterProductMean`` before ``MSAAttention``)
  - ``alphafold3.model.network.diffusion_transformer:Transformer``
    ``__call__(self, act, mask, single_cond, pair_cond)``
    (``mask`` is sequence mask, NOT ``pair_mask``)

``alphafold3.model.network.evoformer:Evoformer`` is intentionally NOT wrapped:
its ``__call__(self, batch, prev, target_feat, key)`` is a whole-trunk container
that executes sequence/pair/bond/template/MSA embeddings plus ``hk.experimental.layer_stack``
over ``modules.EvoformerIteration`` and ``modules.PairFormerIteration``. Keeping
``alphafold3.model.network.evoformer`` in ``trigger_modules`` ensures importing it
triggers incremental patching of the real Layer-2 boundaries without Layer-3 pipeline patches.

Routes:
  1. Optional non-CUDA backend hooks (Metal / TPU) when ``backend.get_af3_ops()``
     is available — evaluated lazily on first call, never at import/patch time.
  2. C-ABI v2.1 ``afm_pf_*`` CUDA JAX FFI bridge on NVIDIA CUDA GPUs.
  3. Clean stock upstream fallback on CPU or when a backend declines.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import logging
import operator
import sys
import threading
from typing import Any, Callable

from ariax_formers.core import backends as afm_backends, contract as afm_contract, env as afm_env
from ariax_formers.core.env import native_trunk_enabled
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import PatchResult, UpstreamPlugin, register_plugin
from ariax_formers.plugins._af2_common import (
    _cfg_get,
    _fail_open,
    _is_bfloat16,
    _is_hk_module_class,
    _is_haiku_running_init,
    _is_jax_tracer,
    _wrap_hk_module_method,
    safe_import_module,
)

logger = logging.getLogger("ariax_formers.plugins.af3")

_AF3_REENTRANCY_LOCAL = threading.local()


def _af3_reentrancy_set() -> set[Any]:
    s = getattr(_AF3_REENTRANCY_LOCAL, "active", None)
    if s is None:
        s = set()
        _AF3_REENTRANCY_LOCAL.active = s
    return s


_AF3_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("alphafold3.model.network.modules", "PairFormerIteration"),
    ("alphafold3.model.network.modules", "EvoformerIteration"),
    ("alphafold3.model.network.diffusion_transformer", "Transformer"),
)

# Translate real upstream Haiku class names to C-ABI v2.1 backend op names
# expected by pairformer_ops.af3_ffi_backend and non-CUDA backend adapters.
_BACKEND_OP_NAME: dict[str, str] = {
    "PairFormerIteration": "PairformerIteration",
    "EvoformerIteration": "MsaModule",
    "Transformer": "DiffusionTransformer",
}

_AF3_NOOP_PARAMS: dict[str, Any] = {
    "_afm_blocks": afm_contract.any_value,
    "_afm_cfg": afm_contract.any_value,
    "weights": afm_contract.any_value,
    "params": afm_contract.any_value,
    "use_ffi": afm_contract.any_value,
}

_AF3_PAIRFORMER_ITERATION_CONTRACT = afm_contract.CallContract(
    name="af3.PairFormerIteration",
    accepted_params={
        "act": ("act",),
        "pair_mask": ("pair_mask",),
        "single_act": ("single_act",),
        "seq_mask": ("seq_mask",),
        "is_training": ("is_training",),
        "is_inference": ("is_inference",),
    },
    noop_params=_AF3_NOOP_PARAMS,
    allow_unknown_kwargs=False,
    max_positional=4,
)
_AF3_EVOFORMER_ITERATION_CONTRACT = afm_contract.CallContract(
    name="af3.EvoformerIteration",
    accepted_params={
        "activations": ("activations",),
        "masks": ("masks",),
        "is_training": ("is_training",),
        "is_inference": ("is_inference",),
    },
    noop_params=_AF3_NOOP_PARAMS,
    allow_unknown_kwargs=False,
    max_positional=2,
)
_AF3_TRANSFORMER_CONTRACT = afm_contract.CallContract(
    name="af3.Transformer",
    accepted_params={
        "act": ("act",),
        "mask": ("mask",),
        "single_cond": ("single_cond",),
        "pair_cond": ("pair_cond",),
        "is_training": ("is_training",),
        "is_inference": ("is_inference",),
    },
    noop_params=_AF3_NOOP_PARAMS,
    allow_unknown_kwargs=False,
    max_positional=4,
)
_AF3_CONTRACTS: dict[str, afm_contract.CallContract] = {
    "PairFormerIteration": _AF3_PAIRFORMER_ITERATION_CONTRACT,
    "EvoformerIteration": _AF3_EVOFORMER_ITERATION_CONTRACT,
    "Transformer": _AF3_TRANSFORMER_CONTRACT,
}

_EVOFORMER_EXACT_KEYS: frozenset[str] = frozenset({"msa", "pair"})

AFM_PF_API_VERSION = 1
AFM_PF_MODEL_AF3 = 1
AFM_PF_MODEL_MSA_PAIRFORMER = 9

AFM_PF_FLAG_TRANS_SWIGLU = 1 << 2
AFM_PF_FLAG_SINGLE_APB = 1 << 3
AFM_PF_FLAG_SINGLE_ADALN = 1 << 4
AFM_PF_FLAG_SINGLE_PRECOMPUTED_BIAS = 1 << 5
AFM_PF_FLAG_TRIMUL_IN_SWAP_AB = 1 << 6
AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7
AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN = 1 << 8
AFM_PF_FLAG_SINGLE_Q_BIAS = 1 << 9
AFM_PF_FLAG_OPM_HAS_OUT_BIAS = 1 << 14
AFM_PF_FLAG_MSA_OPM_AFTER_PWA = 1 << 20

AFM_PF_FFI_TARGETS: tuple[str, ...] = (
    "afm_pf_pairformer_fwd",
    "afm_pf_msa_module_fwd",
    "afm_pf_diff_transformer_fwd",
    "afm_pf_pairformer_bwd",
)


def _check_global_config(inst: Any) -> str | None:
    """Reject explicitly non-bfloat16 ``GlobalConfig`` modes (``'none'``, ``'intermediate'``)."""
    gc = getattr(inst, "global_config", None)
    if gc is None:
        return None
    bf16_mode = _cfg_get(gc, "bfloat16", None)
    if bf16_mode is None:
        return None
    if isinstance(bf16_mode, bool):
        return None if bf16_mode else "non_bfloat16_config"
    if isinstance(bf16_mode, str):
        return None if bf16_mode.strip().lower() == "all" else "non_bfloat16_config"
    return "non_bfloat16_config"


def _check_transformer_config(inst: Any) -> str | None:
    """Validate ``Transformer.Config`` ``num_blocks % super_block_size == 0`` when present."""
    cfg = getattr(inst, "config", None)
    if cfg is None:
        return None
    nb = _cfg_get(cfg, "num_blocks", None)
    sb = _cfg_get(cfg, "super_block_size", None)
    if (
        nb is not None
        and sb is not None
        and isinstance(nb, int)
        and not isinstance(nb, bool)
        and isinstance(sb, int)
        and not isinstance(sb, bool)
    ):
        if nb <= 0 or sb <= 0 or (nb % sb) != 0:
            return "invalid_super_block_size"
    return None


def _as_concrete_int(val: Any) -> int | None:
    """Convert a concrete Python or NumPy integral scalar to ``int`` (reject bools/tracers/arrays)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    if _is_jax_tracer(val):
        return None
    dt = getattr(val, "dtype", None)
    if dt is not None:
        kind = getattr(dt, "kind", None)
        if kind == "b":
            return None
        if kind in ("i", "u") and getattr(val, "ndim", None) == 0:
            try:
                return int(operator.index(val))
            except Exception:
                return None
        return None
    try:
        return int(operator.index(val))
    except Exception:
        return None


def _extract_cfg_obj(obj: Any) -> Any | None:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj
    if hasattr(obj, "op_flags"):
        return obj
    return None


def _cfg_get_op_flags(cfg: Any) -> tuple[bool, Any]:
    if isinstance(cfg, Mapping):
        if "op_flags" not in cfg:
            return False, None
        return True, cfg.get("op_flags")
    if hasattr(cfg, "op_flags"):
        return True, getattr(cfg, "op_flags")
    return False, None


def _get_cached_af3_slab(inst: Any) -> Any | None:
    pf_mod = sys.modules.get("ariax_formers.jax.pairformer_ops")
    cache = getattr(pf_mod, "_AF3_SLAB_CACHE", None) if pf_mod is not None else None
    if cache is None:
        return None
    try:
        cached = cache.get(inst)
    except TypeError:
        return None
    if cached is None:
        return None
    return cached[1] if isinstance(cached, tuple) and len(cached) == 2 else cached


def _peek_af3_cfg(inst: Any, kwargs: Mapping[str, Any]) -> Any | None:
    """Locate the effective AF3 config without packing weights.

    Mirrors ``pairformer_ops._extract_af3_blocks_and_cfg`` and
    ``build_af3_packed_slab`` precedence byte-for-byte, falling back to a
    standalone ``_afm_cfg`` only when no extractable blocks+cfg pair or slab
    exists (e.g. mock backends in unit tests).
    """
    has_explicit_src = any(
        kwargs.get(k) is not None for k in ("_afm_blocks", "_afm_cfg", "weights", "params")
    )
    # 1. Exact pairformer_ops._extract_af3_blocks_and_cfg precedence.
    blocks = kwargs.get("_afm_blocks")
    cfg = kwargs.get("_afm_cfg")
    if blocks is None or cfg is None:
        for key in ("weights", "params"):
            src = kwargs.get(key)
            if isinstance(src, Mapping):
                if blocks is None and "blocks" in src:
                    blocks = src["blocks"]
                if cfg is None and "cfg" in src:
                    cfg = src["cfg"]
            if blocks is not None and cfg is not None:
                break
    if blocks is None:
        blocks = getattr(inst, "_afm_blocks", None)
    if cfg is None:
        cfg = getattr(inst, "_afm_cfg", None)
    if blocks is None or cfg is None:
        for attr in ("weights", "params", "_params"):
            src = getattr(inst, attr, None)
            if isinstance(src, Mapping):
                if blocks is None and "blocks" in src:
                    blocks = src["blocks"]
                if cfg is None and "cfg" in src:
                    cfg = src["cfg"]
            if blocks is not None and cfg is not None:
                break
    if (
        isinstance(blocks, Sequence)
        and not isinstance(blocks, (str, bytes))
        and len(blocks) > 0
        and isinstance(cfg, Mapping)
    ):
        return cfg

    # 2. When blocks+cfg extraction fails and no explicit kwarg source was
    # supplied, inspect the exact slab that build_af3_packed_slab executes:
    # inst._afm_packed_slab, then cached slab in pairformer_ops._AF3_SLAB_CACHE.
    if not has_explicit_src:
        slab = getattr(inst, "_afm_packed_slab", None)
        if slab is None:
            slab = _get_cached_af3_slab(inst)
        if slab is not None:
            slab_cfg = slab.get("cfg") if isinstance(slab, Mapping) else getattr(slab, "cfg", None)
            cfg_obj = _extract_cfg_obj(slab_cfg)
            if cfg_obj is not None:
                return cfg_obj
            # Concrete slab exists without inspectable cfg: force missing_op_flags.
            return {}

    # 3. Fallback for mock-backend tests that attach standalone _afm_cfg without
    # extractable blocks or a packed slab.
    cfg_obj = _extract_cfg_obj(kwargs.get("_afm_cfg"))
    if cfg_obj is not None:
        return cfg_obj
    for key in ("weights", "params"):
        src = kwargs.get(key)
        if isinstance(src, Mapping):
            cfg_obj = _extract_cfg_obj(src.get("cfg"))
            if cfg_obj is not None:
                return cfg_obj
    cfg_obj = _extract_cfg_obj(getattr(inst, "_afm_cfg", None))
    if cfg_obj is not None:
        return cfg_obj
    for attr in ("weights", "params", "_params"):
        src = getattr(inst, attr, None)
        if isinstance(src, Mapping):
            cfg_obj = _extract_cfg_obj(src.get("cfg"))
            if cfg_obj is not None:
                return cfg_obj
    return None


def _has_af3_prepacked_weights(inst: Any, kwargs: Mapping[str, Any]) -> bool:
    """Return True if *inst* or *kwargs* exposes a packed slab or extractable blocks+cfg."""
    has_explicit_src = any(
        kwargs.get(k) is not None for k in ("_afm_blocks", "_afm_cfg", "weights", "params")
    )
    blocks = kwargs.get("_afm_blocks")
    cfg = kwargs.get("_afm_cfg")
    if blocks is None or cfg is None:
        for key in ("weights", "params"):
            src = kwargs.get(key)
            if isinstance(src, Mapping):
                if blocks is None and "blocks" in src:
                    blocks = src["blocks"]
                if cfg is None and "cfg" in src:
                    cfg = src["cfg"]
    if blocks is None:
        blocks = getattr(inst, "_afm_blocks", None)
    if cfg is None:
        cfg = getattr(inst, "_afm_cfg", None)
    if blocks is None or cfg is None:
        for attr in ("weights", "params", "_params"):
            src = getattr(inst, attr, None)
            if isinstance(src, Mapping):
                if blocks is None and "blocks" in src:
                    blocks = src["blocks"]
                if cfg is None and "cfg" in src:
                    cfg = src["cfg"]
    if (
        isinstance(blocks, Sequence)
        and not isinstance(blocks, (str, bytes))
        and len(blocks) > 0
        and isinstance(cfg, Mapping)
    ):
        return True
    if has_explicit_src:
        return False
    if getattr(inst, "_afm_packed_slab", None) is not None:
        return True
    return _get_cached_af3_slab(inst) is not None


def _check_pairformer_cfg_flags(inst: Any, kwargs: Mapping[str, Any]) -> str | None:
    """Verify ``PairFormerIteration`` config sets ``TRIATTN_END_BIAS_NO_TRANSPOSE`` (bit 7)."""
    cfg = _peek_af3_cfg(inst, kwargs)
    if cfg is None:
        return None
    has_flags, raw_flags = _cfg_get_op_flags(cfg)
    if not has_flags or raw_flags is None:
        return "missing_op_flags"
    op_flags = _as_concrete_int(raw_flags)
    if op_flags is None:
        return "invalid_op_flags"
    if not (op_flags & AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE):
        return "triattn_end_bias_transpose_mismatch"
    return None


def _check_evoformer_cfg_flags(inst: Any, kwargs: Mapping[str, Any]) -> str | None:
    """Ensure ``EvoformerIteration`` never runs with mismatched OPM or TriAttn flags.

    Verified against ``google-deepmind/alphafold3@d620e0a7`` ``modules.py``:
      - ``OuterProductMean`` (lines 394-419) has learned ``output_b`` added BEFORE
        dividing by ``epsilon + norm`` (bit 14 set; bit 8 clear).
      - ``EvoformerIteration`` (lines 580-590) runs ``OuterProductMean`` BEFORE
        ``MSAAttention`` (bit 20 clear).
      - ``GridSelfAttention(transpose=True)`` (lines 223-237, 614-619) projects pair
        bias before transposing activations (bit 7 set).
    """
    cfg = _peek_af3_cfg(inst, kwargs)
    if cfg is None:
        return None
    has_flags, raw_flags = _cfg_get_op_flags(cfg)
    if not has_flags or raw_flags is None:
        return "missing_op_flags"
    op_flags = _as_concrete_int(raw_flags)
    if op_flags is None:
        return "invalid_op_flags"
    if op_flags & AFM_PF_FLAG_MSA_OPM_AFTER_PWA:
        return "opm_after_pwa_mismatch"
    if op_flags & AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN:
        return "opm_bias_after_mean_mismatch"
    if not (op_flags & AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE):
        return "triattn_end_bias_transpose_mismatch"
    if not (op_flags & AFM_PF_FLAG_OPM_HAS_OUT_BIAS):
        return "opm_missing_out_bias_flag"
    return None


def _check_evoformer_msa_mask(msa_mask: Any) -> str | None:
    """Decline nonuniform or partially masked (or traced) ``msa_mask`` inputs.

    Upstream ``MSAAttention`` (``modules.py:115-123, 587-593, 633``) masks
    attention keys while preserving query residuals, whereas ``pairformer_ops``
    zeroes masked MSA activations/residuals even for column-uniform masks such
    as ``[[1, 0], [1, 0]]``. Only all-valid concrete masks agree exactly.
    """
    if isinstance(msa_mask, (str, bytes)):
        return None
    if _is_jax_tracer(msa_mask):
        return "traced_msa_mask_unverified"
    is_array_like = hasattr(msa_mask, "shape") or isinstance(msa_mask, (list, tuple))
    if not is_array_like:
        return None
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(msa_mask)
    except Exception:
        return "traced_msa_mask_unverified"
    if arr.size == 0:
        return None
    if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
        return "nonuniform_msa_mask_unsupported"
    active = arr > 0
    if arr.ndim >= 2 and arr.shape[-2] > 0:
        col_any = np.any(active, axis=-2, keepdims=True)
        if not bool(np.all(active == col_any)):
            return "nonuniform_msa_mask_unsupported"
    if not bool(np.all(active)):
        return "masked_msa_residual_unsupported"
    return None


def _check_transformer_mask_all_valid(seq_mask: Any) -> str | None:
    """Decline masked or traced ``Transformer`` sequence masks.

    Upstream ``diffusion_transformer.py:139-141, 216-233`` applies a key bias
    and preserves query residuals, whereas ``pairformer_ops.diff_transformer_fwd_jax``
    zeroes masked queries and their residuals. Only all-valid concrete masks agree.
    """
    if seq_mask is None or isinstance(seq_mask, (str, bytes)):
        return None
    if _is_jax_tracer(seq_mask):
        return "traced_transformer_mask_unverified"
    is_array_like = hasattr(seq_mask, "shape") or isinstance(seq_mask, (list, tuple))
    if not is_array_like:
        return None
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(seq_mask)
    except Exception:
        return "traced_transformer_mask_unverified"
    if arr.size == 0:
        return None
    if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
        return "masked_transformer_residual_unsupported"
    if not bool(np.all(arr > 0)):
        return "masked_transformer_residual_unsupported"
    return None


def _normalize_transformer_mask_for_ffi(seq_mask: Any) -> tuple[Any | None, str | None]:
    """Adapt ``seq_mask`` to the all-valid 1D ``[L]`` layout expected by ``pairformer_ops``."""
    if seq_mask is None or isinstance(seq_mask, (str, bytes)):
        return seq_mask, None
    if not hasattr(seq_mask, "ndim"):
        mask_err = _check_transformer_mask_all_valid(seq_mask)
        if mask_err is not None:
            return None, mask_err
        return seq_mask, None
    nd = int(seq_mask.ndim)
    if nd == 1:
        mask_err = _check_transformer_mask_all_valid(seq_mask)
        if mask_err is not None:
            return None, mask_err
        return seq_mask, None
    if nd != 2:
        return None, "mask_rank_mismatch"
    batch_size = int(seq_mask.shape[0])
    if batch_size == 0:
        return None, "batched_mask_unsupported"
    if batch_size == 1:
        mask_1d = seq_mask[0]
        mask_err = _check_transformer_mask_all_valid(mask_1d)
        if mask_err is not None:
            return None, mask_err
        return mask_1d, None
    if _is_jax_tracer(seq_mask):
        return None, "batched_mask_unsupported"
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(seq_mask)
        if not bool(np.all(arr == arr[:1])):
            return None, "batched_mask_unsupported"
    except Exception:
        return None, "batched_mask_unsupported"
    mask_1d = seq_mask[0]
    mask_err = _check_transformer_mask_all_valid(mask_1d)
    if mask_err is not None:
        return None, mask_err
    return mask_1d, None


def _bind_af3_call_internal(
    cname: str,
    orig_fn: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[tuple[Any, ...], dict[str, Any], bool] | None, str, bool]:
    """Strictly bind real AF3 call args/kwargs; return ``(result, reason, squeeze_batch)``."""
    contract = _AF3_CONTRACTS.get(cname)
    if contract is None:
        return None, "unknown_class", False
    bound, bind_reason = afm_contract.bind_strict_reason(
        orig_fn, inst, args, kwargs, contract=contract
    )
    if bound is None:
        return None, bind_reason, False

    is_training = afm_contract.static_bool_or_none(bound.values.get("is_training", False))
    if is_training is None:
        return None, "traced_is_training", False

    is_inference_val = bound.values.get("is_inference", False)
    if "is_inference" in bound.values and is_inference_val is not None:
        is_inf = afm_contract.static_bool_or_none(is_inference_val)
        if is_inf is None:
            return None, "traced_is_inference", False
    else:
        is_inf = False

    norm_kw: dict[str, Any] = dict(bound.noop_values)
    if "is_training" in bound.explicit_names:
        norm_kw["is_training"] = is_training
    if "is_inference" in bound.explicit_names:
        norm_kw["is_inference"] = is_inf

    if cname == "PairFormerIteration":
        act = bound.values.get("act")
        pair_mask = bound.values.get("pair_mask")
        single_act = bound.values.get("single_act")
        seq_mask = bound.values.get("seq_mask")
        if act is None:
            return None, "missing_act", False
        if pair_mask is None:
            return None, "missing_pair_mask", False
        with_single = afm_contract.static_bool_or_none(getattr(inst, "with_single", False))
        if with_single is None:
            return None, "invalid_with_single", False
        norm_kw["pair_mask"] = pair_mask
        if seq_mask is not None:
            norm_kw["seq_mask"] = seq_mask
        flag_err = _check_pairformer_cfg_flags(inst, norm_kw)
        if flag_err is not None:
            return None, flag_err, False
        if with_single:
            if single_act is None:
                return None, "missing_single_act", False
            if seq_mask is None:
                return None, "missing_seq_mask", False
            return ((single_act, act), norm_kw, is_training), "ok", False
        return ((None, act), norm_kw, is_training), "ok", False

    if cname == "EvoformerIteration":
        activations = bound.values.get("activations")
        masks = bound.values.get("masks")
        if not isinstance(activations, Mapping) or set(activations.keys()) != _EVOFORMER_EXACT_KEYS:
            return None, "invalid_activations_dict", False
        if not isinstance(masks, Mapping) or set(masks.keys()) != _EVOFORMER_EXACT_KEYS:
            return None, "invalid_masks_dict", False
        msa_act = activations["msa"]
        pair_act = activations["pair"]
        msa_mask = masks["msa"]
        pair_mask = masks["pair"]
        if msa_act is None or pair_act is None:
            return None, "missing_activation", False
        if msa_mask is None or pair_mask is None:
            return None, "missing_mask", False
        norm_kw["msa_mask"] = msa_mask
        norm_kw["pair_mask"] = pair_mask
        flag_err = _check_evoformer_cfg_flags(inst, norm_kw)
        if flag_err is not None:
            return None, flag_err, False
        msa_mask_err = _check_evoformer_msa_mask(msa_mask)
        if msa_mask_err is not None:
            return None, msa_mask_err, False
        return ((msa_act, pair_act), norm_kw, is_training), "ok", False

    if cname == "Transformer":
        act = bound.values.get("act")
        mask = bound.values.get("mask")
        single_cond = bound.values.get("single_cond")
        pair_cond = bound.values.get("pair_cond")
        if act is None:
            return None, "missing_act", False
        if mask is None:
            return None, "missing_mask", False
        if single_cond is None:
            return None, "missing_single_cond", False
        if pair_cond is None:
            return None, "missing_pair_cond", False
        cfg_err = _check_transformer_config(inst)
        if cfg_err is not None:
            return None, cfg_err, False
        squeeze_batch = False
        if hasattr(act, "ndim") and hasattr(single_cond, "ndim") and hasattr(mask, "ndim") and hasattr(pair_cond, "ndim"):
            act_nd = int(act.ndim)
            sc_nd = int(single_cond.ndim)
            mask_nd = int(mask.ndim)
            pc_nd = int(pair_cond.ndim)
            if act_nd not in (2, 3):
                return None, "unsupported_activation_rank", False
            if sc_nd != act_nd:
                return None, "single_cond_rank_mismatch", False
            # Matches upstream diffusion_transformer.py:139 assert len(mask.shape) == len(x.shape) - 1.
            if mask_nd != act_nd - 1:
                return None, "mask_rank_mismatch", False
            if tuple(mask.shape) != tuple(act.shape[:-1]):
                return None, "mask_shape_mismatch", False
            if tuple(single_cond.shape[:-1]) != tuple(act.shape[:-1]):
                return None, "transformer_shape_mismatch", False
            if act_nd == 2:
                if pc_nd != 3:
                    return None, "pair_cond_rank_mismatch", False
                l_dim = int(act.shape[0])
                if tuple(pair_cond.shape[:2]) != (l_dim, l_dim):
                    return None, "transformer_shape_mismatch", False
                act = act[None, ...]
                single_cond = single_cond[None, ...]
                squeeze_batch = True
            else:
                if pc_nd not in (3, 4):
                    return None, "pair_cond_rank_mismatch", False
                b_dim, l_dim = int(act.shape[0]), int(act.shape[1])
                expected_pc = (l_dim, l_dim) if pc_nd == 3 else (b_dim, l_dim, l_dim)
                if tuple(pair_cond.shape[:-1]) != expected_pc:
                    return None, "transformer_shape_mismatch", False
        # Transformer's positional arg 1 (`mask`) is the sequence mask, NOT pair_mask.
        _, sm_err = _normalize_transformer_mask_for_ffi(mask)
        if sm_err is not None:
            return None, sm_err, False
        norm_kw["seq_mask"] = mask
        norm_kw["z_in"] = pair_cond
        return ((act, single_cond), norm_kw, is_training), "ok", squeeze_batch

    return None, "unknown_class", False


def _bind_af3_call_with_reason(
    cname: str,
    orig_fn: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[tuple[Any, ...], dict[str, Any], bool] | None, str]:
    """Strictly bind real AF3 call args/kwargs and normalize to backend ``(pos2, norm_kw, is_training)``.

    Returns ``(result, reason)`` where ``result`` is ``None`` on any decline.
    """
    bound, reason, _ = _bind_af3_call_internal(cname, orig_fn, inst, args, kwargs)
    return bound, reason


def _bind_af3_call(
    cname: str,
    orig_fn: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any], bool] | None:
    """Strictly bind AF3 call args/kwargs; return normalized ``(pos2, norm_kw, is_training)`` or ``None``."""
    bound, _ = _bind_af3_call_with_reason(cname, orig_fn, inst, args, kwargs)
    return bound


def _translate_backend_output(
    cname: str, inst: Any, out: Any, *, squeeze_batch: bool = False
) -> tuple[bool, Any]:
    """Translate backend ``(s_out, z_out)`` / ``(m_out, z_out)`` / ``a_out`` to exact upstream return contract."""
    if out is None:
        return False, None
    if cname == "PairFormerIteration":
        with_single = afm_contract.static_bool_or_none(getattr(inst, "with_single", False))
        if with_single is None:
            return False, None
        if with_single:
            if not isinstance(out, tuple) or len(out) != 2:
                return False, None
            s_out, z_out = out
            if s_out is None or z_out is None:
                return False, None
            # PairFormerIteration(with_single=True) returns PAIR-FIRST (act, single_act).
            return True, (z_out, s_out)
        if isinstance(out, tuple):
            if len(out) != 2 or out[0] is not None or out[1] is None:
                return False, None
            return True, out[1]
        if isinstance(out, Mapping):
            return False, None
        return True, out
    if cname == "EvoformerIteration":
        if not isinstance(out, tuple) or len(out) != 2:
            return False, None
        msa_out, pair_out = out
        if msa_out is None or pair_out is None:
            return False, None
        return True, {"msa": msa_out, "pair": pair_out}
    if cname == "Transformer":
        if isinstance(out, (tuple, Mapping)):
            return False, None
        if squeeze_batch:
            if not hasattr(out, "ndim") or int(out.ndim) != 3 or int(out.shape[0]) != 1:
                return False, None
            return True, out[0]
        return True, out
    return False, None


def ensure_af3_packed_slab(
    cname: str,
    inst: Any,
    *args: Any,
    use_native: bool | None = None,
    **kwargs: Any,
) -> Any:
    """Populate and cache ``inst._afm_packed_slab`` when extractable weights are present."""
    from ariax_formers.jax.pairformer_ops import build_af3_packed_slab

    backend_cname = _BACKEND_OP_NAME.get(cname, cname)
    return build_af3_packed_slab(backend_cname, inst, args, kwargs, use_native=use_native)


def _lazy_af3_ffi_backend(cname: str, inst: Any, *args: Any, **kwargs: Any) -> Any:
    """Lazy binding to ``ariax_formers.jax.pairformer_ops.af3_ffi_backend``."""
    global _AF3_FFI_BACKEND, _AF3_FFI_REGISTERED
    if not afm_backends.resolved_backend_allows_cuda():
        return None
    from ariax_formers.jax.pairformer_ops import (
        af3_ffi_backend,
        ensure_pairformer_ffi_registered,
    )

    if not _AF3_FFI_REGISTERED:
        try:
            if ensure_pairformer_ffi_registered():
                _AF3_FFI_REGISTERED = True
        except Exception as exc:
            logger.debug("ensure_pairformer_ffi_registered skipped (fallback active): %s", exc)
    _AF3_FFI_BACKEND = af3_ffi_backend
    return af3_ffi_backend(_BACKEND_OP_NAME.get(cname, cname), inst, *args, **kwargs)


_AF3_FFI_BACKEND: Callable[..., Any] | None = _lazy_af3_ffi_backend
_AF3_FFI_EXPLICIT = False
_AF3_FFI_REGISTERED = False


def build_af3_pairformer_config(
    *,
    seq_len: int,
    n_blocks: int = 48,
    c_z: int = 128,
    c_s: int = 384,
    h_tri: int = 4,
    d_tri: int = 32,
    h_s: int = 16,
    d_s: int = 24,
    pair_trans_hidden: int = 512,
    single_trans_hidden: int = 1536,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e9,
    n_msa: int = 0,
    c_m: int = 0,
    c_opm: int = 0,
    h_msa: int = 8,
    d_msa: int = 32,
    msa_trans_hidden: int = 0,
    norm_has_offset: bool = False,
    save_for_bwd: bool = False,
) -> dict[str, Any]:
    """Build an ``AfmPfConfig``-compatible descriptor dictionary for AF3 C-ABI v2.1.

    Verified against ``google-deepmind/alphafold3@d620e0a7``:
      - ``TransitionBlock`` uses SwiGLU (``AFM_PF_FLAG_TRANS_SWIGLU``).
      - ``PairFormerIteration(with_single=True)`` uses single attention with pair bias
        and ``q_projection(use_bias=True)`` (``AFM_PF_FLAG_SINGLE_APB | AFM_PF_FLAG_SINGLE_Q_BIAS``).
      - ``TriangleMultiplication(equation='kjc,kic->ijc')`` swaps incoming ``(a, b)``
        (``AFM_PF_FLAG_TRIMUL_IN_SWAP_AB``).
      - ``GridSelfAttention(transpose=True)`` projects pair bias before transposing
        activations (``AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE``).
      - ``OuterProductMean`` has learned ``output_b`` added before dividing by
        ``epsilon + norm`` (``AFM_PF_FLAG_OPM_HAS_OUT_BIAS`` when ``c_opm > 0`` or
        ``c_m > 0``; ``AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN = 0``).
      - ``EvoformerIteration`` runs ``OuterProductMean`` before ``MSAAttention``
        (``AFM_PF_FLAG_MSA_OPM_AFTER_PWA = 0``).
    Note: AF3 ``hm.LayerNorm`` defaults to ``create_offset=True`` (whereas
    ``diffusion_transformer.pair_input_layer_norm`` sets ``create_offset=False``);
    ``norm_has_offset`` defaults to ``False`` for compatibility with existing callers.
    """
    op_flags = (
        AFM_PF_FLAG_TRANS_SWIGLU
        | AFM_PF_FLAG_SINGLE_APB
        | AFM_PF_FLAG_SINGLE_Q_BIAS
        | AFM_PF_FLAG_TRIMUL_IN_SWAP_AB
        | AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE
    )
    if int(c_opm) > 0 or int(c_m) > 0:
        op_flags |= AFM_PF_FLAG_OPM_HAS_OUT_BIAS
    return {
        "abi_version": AFM_PF_API_VERSION,
        "model_kind": AFM_PF_MODEL_MSA_PAIRFORMER if int(c_m) > 0 else AFM_PF_MODEL_AF3,
        "op_flags": int(op_flags),
        "L": int(seq_len),
        "N_msa": int(n_msa),
        "N_blocks": int(n_blocks),
        "C_z": int(c_z),
        "C_z_mid": int(c_z),
        "C_s": int(c_s),
        "C_m": int(c_m),
        "C_cond": 0,
        "C_opm": int(c_opm),
        "H_tri": int(h_tri),
        "D_tri": int(d_tri),
        "H_s": int(h_s),
        "D_s": int(d_s),
        "H_msa": int(h_msa),
        "D_msa": int(d_msa),
        "pair_trans_hidden": int(pair_trans_hidden),
        "single_trans_hidden": int(single_trans_hidden),
        "msa_trans_hidden": int(msa_trans_hidden),
        "norm_has_offset": bool(norm_has_offset),
        "eps_norm": float(eps_norm),
        "attn_mask_bias": float(attn_mask_bias),
        "opm_eps": 1e-3,
        "save_for_bwd": bool(save_for_bwd),
    }


def _ensure_af3_ffi_backend() -> Callable[..., Any] | None:
    """Bind ``_AF3_FFI_BACKEND`` to ``pairformer_ops.af3_ffi_backend`` and attempt FFI registration.

    Strictly gated on CUDA selection so pinned/active non-CUDA backends (Metal/TPU)
    never register or load the CUDA FFI bridge.
    """
    global _AF3_FFI_BACKEND, _AF3_FFI_REGISTERED
    if _AF3_FFI_EXPLICIT:
        return _AF3_FFI_BACKEND if afm_backends.resolved_backend_allows_cuda() else None
    if not afm_backends.resolved_backend_allows_cuda():
        return None
    try:
        from ariax_formers.jax.pairformer_ops import (
            af3_ffi_backend,
            ensure_pairformer_ffi_registered,
        )
    except Exception as exc:
        logger.debug("Unable to import ariax_formers.jax.pairformer_ops: %s", exc)
        return _AF3_FFI_BACKEND
    if _AF3_FFI_BACKEND is None or _AF3_FFI_BACKEND is _lazy_af3_ffi_backend:
        _AF3_FFI_BACKEND = af3_ffi_backend
    if not _AF3_FFI_REGISTERED:
        try:
            if ensure_pairformer_ffi_registered():
                _AF3_FFI_REGISTERED = True
        except Exception as exc:
            logger.debug("ensure_pairformer_ffi_registered skipped (fallback active): %s", exc)
    return _AF3_FFI_BACKEND


def set_af3_ffi_backend(backend: Callable[..., Any] | None) -> None:
    """Inject or clear an ``afm_pf_*`` JAX FFI backend (used by tests and Phase 3B)."""
    global _AF3_FFI_BACKEND, _AF3_FFI_EXPLICIT
    _AF3_FFI_BACKEND = backend
    _AF3_FFI_EXPLICIT = True


def register_af3_ffi_targets(
    *, ffi_capsules: dict[str, Any] | None = None, platform: str = "gpu"
) -> tuple[str, ...]:
    """Register available ``afm_pf_*`` FFI targets with ``jax.ffi.register_ffi_target``."""
    global _AF3_FFI_REGISTERED
    if not ffi_capsules:
        return ()
    try:
        import jax.ffi  # type: ignore
    except Exception:
        return ()
    registered: list[str] = []
    for target in AFM_PF_FFI_TARGETS:
        capsule = ffi_capsules.get(target)
        if capsule is None:
            continue
        jax.ffi.register_ffi_target(target, capsule, platform=platform)
        registered.append(target)
    if registered:
        _AF3_FFI_REGISTERED = True
    return tuple(registered)


def _explicit_api_opted_out(target: Any | None = None) -> bool:
    """Return True when ``alphafold3`` or *target*'s package sets ``__ariax_formers_explicit_api__``."""
    if afm_env.package_uses_explicit_api("alphafold3"):
        return True
    if target is not None:
        cls = target if isinstance(target, type) else type(target)
        cls_mod = getattr(cls, "__module__", "") or ""
        if cls_mod and afm_env.package_uses_explicit_api(cls_mod):
            return True
    return False


def _explicit_af3_backend_allowed() -> bool:
    """Return True when an explicitly injected AF3 backend may run.

    Honors ``AFM_DISABLE=1`` and explicit ``AFM_BACKEND=metal|tpu|cpu`` pinning so
    CUDA FFI mocks never bypass a pinned non-CUDA backend, while preserving
    CPU unit tests that explicitly inject a backend under ``auto`` or ``cuda``.
    """
    if not _AF3_FFI_EXPLICIT or _AF3_FFI_BACKEND is None:
        return False
    if afm_env.is_disabled():
        return False
    raw_backend = (afm_env.get_env_str("AFM_BACKEND", default="") or "").strip().lower()
    if raw_backend in ("metal", "tpu", "cpu"):
        return False
    return afm_backends.configured_backend() not in ("metal", "tpu")


def _af3_bfloat16_inputs(
    cname: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[Any, ...]:
    if cname == "Transformer":
        return (
            args[0] if len(args) > 0 else None,
            args[1] if len(args) > 1 else None,
            kwargs.get("z_in"),
        )
    return args[:2]


def _af3_ineligible_reason(
    cname: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> str | None:
    if not native_trunk_enabled():
        return "disabled_by_env"
    if not (_explicit_af3_backend_allowed() or afm_backends.resolved_backend_allows_cuda()):
        return "cuda_unavailable"
    if _is_haiku_running_init():
        return "haiku_init"
    is_tr = afm_contract.static_bool_or_none(kwargs.get("is_training", False))
    if is_tr is None:
        return "traced_is_training"
    if is_tr:
        return "is_training"
    if _AF3_FFI_BACKEND is None:
        return "no_ffi_backend"
    # Expect bfloat16 activations when dispatching native CUDA FFI.
    for x in _af3_bfloat16_inputs(cname, args, kwargs):
        if x is not None and not _is_bfloat16(x):
            return "non_bfloat16_activation"
    return None


def _af3_eligible_call(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    cname: str = "PairFormerIteration",
) -> bool:
    return _af3_ineligible_reason(cname, args, kwargs) is None


def _dispatch_af3_alt_backend_ops(
    plugin_name: str,
    cname: str,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    strict: bool,
    squeeze_batch: bool = False,
) -> tuple[bool, Any]:
    """Consult optional non-CUDA (TPU/Metal) ``backend.get_af3_ops()`` lazily.

    Returns ``(handled, output)``. Falls open cleanly when absent or declining.
    """
    if _explicit_af3_backend_allowed():
        return False, None
    alt_backend, af3_ops = afm_backends.get_af3_backend_ops()
    if alt_backend is None or not af3_ops:
        return False, None
    bname = afm_backends.backend_name(alt_backend)
    ok_prec, prec_reason = afm_backends.backend_supports_precision(alt_backend)
    if not ok_prec:
        afm_contract.record_decline(plugin_name, cname, f"alt_precision:{prec_reason}")
        if strict:
            afm_backends.validate_backend_precision(alt_backend, strict=True)
        _fail_open(plugin_name, f"{cname} {prec_reason}", strict=False)
        return False, None
    backend_cname = _BACKEND_OP_NAME.get(cname, cname)
    fn: Callable[..., Any] | None = None
    call_cname = backend_cname
    if callable(af3_ops):
        fn = af3_ops
    elif isinstance(af3_ops, Mapping):
        cand_real = af3_ops.get(cname)
        cand_legacy = af3_ops.get(backend_cname)
        cand_disp = af3_ops.get("dispatch")
        if callable(cand_real):
            fn = cand_real
            call_cname = cname
        elif callable(cand_legacy):
            fn = cand_legacy
            call_cname = backend_cname
        elif callable(cand_disp):
            fn = cand_disp
            call_cname = backend_cname
    if fn is None:
        afm_contract.record_decline(plugin_name, cname, f"alt_op_missing:{bname}")
        return False, None
    try:
        out = fn(call_cname, inst, *args, **kwargs)
    except Exception as exc:
        afm_contract.record_decline(plugin_name, cname, f"alt_backend_error:{bname}")
        _fail_open(plugin_name, f"{cname} {bname} op error: {exc}", strict=strict, exc=exc)
        return False, None
    if out is None:
        afm_contract.record_decline(plugin_name, cname, f"alt_backend_declined:{bname}")
        return False, None
    ok_out, translated = _translate_backend_output(cname, inst, out, squeeze_batch=squeeze_batch)
    if not ok_out:
        afm_contract.record_decline(plugin_name, cname, "invalid_backend_output")
        return False, None
    det = afm_backends.backend_details(alt_backend) or cname
    afm_backends.emit_startup_banner(bname, det)
    afm_backends.emit_activation_banner(plugin_name, bname, det)
    afm_contract.record_dispatch(plugin_name, cname, bname)
    return True, translated


class AlphaFold3Plugin(UpstreamPlugin):
    name = "alphafold3"
    trigger_modules = (
        "alphafold3.model.network.modules",
        "alphafold3.model.network.evoformer",
        "alphafold3.model.network.diffusion_transformer",
    )

    def __init__(self) -> None:
        super().__init__()
        self._saved_calls: list[tuple[type[Any], str, Any]] = []

    def patch(self, *, strict: bool = False) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        if _explicit_api_opted_out():
            return PatchResult(self.name, active=False, reason="explicit_api")
        if afm_backends.resolved_backend_allows_cuda():
            _ensure_af3_ffi_backend()

        patched: list[str] = []
        saw_explicit_api = False
        already_owned = False
        seen_cls: set[type[Any]] = set()
        with PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in _AF3_TARGET_CLASSES:
                mod = safe_import_module(mod_name)
                if mod is None:
                    continue
                cls = getattr(mod, cls_name, None)
                if not isinstance(cls, type) or cls in seen_cls or not hasattr(cls, "__call__"):
                    continue
                if _explicit_api_opted_out(cls):
                    saw_explicit_api = True
                    continue
                seen_cls.add(cls)
                cur_owner = PATCH_MANAGER.get_owner(cls, "__call__")
                if cur_owner == self.name:
                    already_owned = True
                    continue
                if cur_owner is not None:
                    continue
                sym = f"{mod_name}.{cls_name}.__call__"

                def _make_wrapper(orig_fn: Any, cname: str, target_cls: type[Any]) -> Any:
                    guard_id = (self.name, id(target_cls), "__call__")
                    raw_orig = getattr(orig_fn, "__wrapped__", orig_fn) if callable(orig_fn) else orig_fn
                    backend_cname = _BACKEND_OP_NAME.get(cname, cname)

                    @functools.wraps(orig_fn)
                    def _wrapped_call(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        if not native_trunk_enabled():
                            afm_contract.record_decline(self.name, cname, "disabled_by_env")
                            return orig_fn(inst, *args, **kwargs)
                        if _explicit_api_opted_out(inst):
                            afm_contract.record_decline(self.name, cname, "explicit_api")
                            return orig_fn(inst, *args, **kwargs)
                        if _is_haiku_running_init():
                            afm_contract.record_decline(self.name, cname, "haiku_init")
                            return orig_fn(inst, *args, **kwargs)
                        active = _af3_reentrancy_set()
                        if guard_id in active:
                            afm_contract.record_decline(self.name, cname, "reentrant")
                            return orig_fn(inst, *args, **kwargs)
                        active.add(guard_id)
                        try:
                            bound, bind_reason, squeeze_batch = _bind_af3_call_internal(
                                cname, raw_orig, inst, args, kwargs
                            )
                            if bound is None:
                                afm_contract.record_decline(self.name, cname, bind_reason)
                                return orig_fn(inst, *args, **kwargs)
                            norm_args, norm_kw, is_training = bound
                            if is_training:
                                afm_contract.record_decline(self.name, cname, "is_training")
                                return orig_fn(inst, *args, **kwargs)
                            gc_err = _check_global_config(inst)
                            if gc_err is not None:
                                afm_contract.record_decline(self.name, cname, gc_err)
                                return orig_fn(inst, *args, **kwargs)
                            handled, alt_out = _dispatch_af3_alt_backend_ops(
                                self.name,
                                cname,
                                inst,
                                norm_args,
                                norm_kw,
                                strict=strict,
                                squeeze_batch=squeeze_batch,
                            )
                            if handled:
                                return alt_out
                            use_explicit = _explicit_af3_backend_allowed()
                            if not use_explicit and not afm_backends.resolved_backend_allows_cuda():
                                afm_contract.record_decline(self.name, cname, "cuda_unavailable")
                                return orig_fn(inst, *args, **kwargs)
                            elig_err = _af3_ineligible_reason(cname, norm_args, norm_kw)
                            if elig_err is not None:
                                afm_contract.record_decline(self.name, cname, elig_err)
                                return orig_fn(inst, *args, **kwargs)
                            if cname == "Transformer":
                                ffi_sm, sm_err = _normalize_transformer_mask_for_ffi(norm_kw.get("seq_mask"))
                                if sm_err is not None:
                                    afm_contract.record_decline(self.name, cname, sm_err)
                                    return orig_fn(inst, *args, **kwargs)
                                norm_kw["seq_mask"] = ffi_sm
                            backend = _AF3_FFI_BACKEND if use_explicit else _ensure_af3_ffi_backend()
                            if backend is None:
                                afm_contract.record_decline(self.name, cname, "no_ffi_backend")
                                return orig_fn(inst, *args, **kwargs)
                            if not _AF3_FFI_EXPLICIT and not _has_af3_prepacked_weights(inst, norm_kw):
                                afm_contract.record_decline(self.name, cname, "missing_prepacked_weights")
                                return orig_fn(inst, *args, **kwargs)
                            try:
                                if not _AF3_FFI_EXPLICIT:
                                    try:
                                        ensure_af3_packed_slab(cname, inst, *norm_args, **norm_kw)
                                    except Exception as pack_exc:
                                        logger.debug("ensure_af3_packed_slab skipped: %s", pack_exc)
                                out = backend(backend_cname, inst, *norm_args, **norm_kw)
                            except Exception as exc:
                                afm_contract.record_decline(self.name, cname, "ffi_backend_error")
                                _fail_open(self.name, f"{cname} ffi error: {exc}", strict=strict, exc=exc)
                                return orig_fn(inst, *args, **kwargs)
                            if out is None:
                                afm_contract.record_decline(self.name, cname, "ffi_backend_declined")
                                return orig_fn(inst, *args, **kwargs)
                            ok_out, translated = _translate_backend_output(
                                cname, inst, out, squeeze_batch=squeeze_batch
                            )
                            if not ok_out:
                                afm_contract.record_decline(self.name, cname, "invalid_backend_output")
                                return orig_fn(inst, *args, **kwargs)
                            afm_backends.emit_startup_banner("cuda", cname)
                            afm_backends.emit_activation_banner(self.name, "cuda", cname)
                            afm_contract.record_dispatch(self.name, cname, "cuda")
                            return translated
                        finally:
                            active.discard(guard_id)

                    if _is_hk_module_class(target_cls):
                        return _wrap_hk_module_method(target_cls, "__call__", _wrapped_call)
                    return _wrapped_call

                orig_call = cls.__call__
                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "__call__",
                    lambda raw, _cn=cls_name, _tc=cls: _make_wrapper(raw, _cn, _tc),
                    owner_plugin=self.name,
                    allow_same_owner=False,
                )
                self._saved_calls.append((cls, "__call__", orig_call))
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

        if not patched and not already_owned and not self._active:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            msg = "alphafold3_not_installed"
            if strict:
                raise RuntimeError(f"AlphaFold3 plugin unavailable: {msg}")
            return PatchResult(self.name, active=False, reason=msg)
        self._active = True
        return PatchResult(
            self.name,
            active=True,
            reason="patched" if patched else "already_patched",
            patched_symbols=tuple(self._patched_symbols),
        )

    def unpatch(self) -> PatchResult:
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._saved_calls.clear()
        self._patched_symbols.clear()
        self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(AlphaFold3Plugin())


def patch_alphafold3(*, strict: bool = False) -> PatchResult:
    return PLUGIN.patch(strict=strict)


def unpatch_alphafold3() -> PatchResult:
    return PLUGIN.unpatch()
