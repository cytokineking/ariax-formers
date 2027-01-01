# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""PyTorch ``torch.library.custom_op`` bindings & pure-PyTorch reference fallback.

Single registration authority:
  - ``ariax_formers::pairformer_fwd``
  - ``ariax_formers::pair_only_fwd``
  - ``ariax_formers::msa_module_fwd``
  - ``ariax_formers::diff_transformer_fwd``
  - ``ariax_formers::pairformer_bwd``

Every op provides:
  - Pure-CPU/meta ``@torch.library.register_fake`` (zero CUDA, zero data reads).
  - Modern ``@torch.library.register_autograd`` (no legacy ``autograd.Function``),
    marking non-differentiable tape outputs explicitly.
  - Exact pure-PyTorch reference execution when the CUDA bridge library is not
    loaded, operating on self-contained 256B-aligned ``uint8`` packed slabs.
"""
# Intentionally avoid `from __future__ import annotations` for torch.library schema compatibility.

from enum import IntEnum, IntFlag
import json
import math
import os
import struct
import threading
from typing import Any, Mapping, Optional, Sequence, Tuple
import weakref

import numpy as np
import torch
import torch.nn.functional as F

from ariax_formers.torch.build import (
    UnsupportedCudaArchError,
    detect_cuda_arch_id,
    detect_cuda_arch_tag,
    get_loaded_binary_provenance,
    get_loaded_torch_ext,
    load_torch_ext,
)

AFM_PF_API_VERSION = 1
SLAB_ALIGNMENT_BYTES = 256
CUBLAS_WS_BYTES = 32 << 20
_REF_SLAB_MAGIC = b"AFMPFS01"
_REF_SLAB_HEADER_FMT = "<8sIIQIII"
_REF_SLAB_HEADER_SIZE = struct.calcsize(_REF_SLAB_HEADER_FMT)
_REF_TAPE_HEADER_BYTES = 64


class ModelKind(IntEnum):
    """Exact mirror of ``AfmPfModelKind`` in ``afm_torch_contract.hpp``."""

    AF3 = 1
    BOLTZ2 = 2
    PROTENIX_V1 = 3
    PROTENIX_V2 = 4
    OPENFOLD3 = 5
    ESMFOLD2 = 6
    BOLTZGEN = 7
    CHAI1 = 8
    MSA_PAIRFORMER = 9
    DIFFUSION = 10


class NormKind(IntEnum):
    """Exact mirror of ``AfmPfNormKind`` in ``afm_torch_contract.hpp``."""

    LAYER = 0
    RMS = 1
    ADALN = 2


class OpFlag(IntFlag):
    """Exact mirror of ``AFM_PF_OP_*`` in ``csrc/core/abi/afm_pairformer_v2_api.h``."""

    NONE = 0
    SKIP_TRIATTN = 1 << 0
    SKIP_TRIMUL = 1 << 1
    TRANS_SWIGLU = 1 << 2
    SINGLE_APB = 1 << 3
    SINGLE_ADALN = 1 << 4
    SINGLE_PRECOMPUTED_BIAS = 1 << 5
    TRIMUL_IN_SWAP_AB = 1 << 6
    TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7
    OPM_BIAS_AFTER_MEAN = 1 << 8
    SINGLE_Q_BIAS = 1 << 9
    SINGLE_GO_BIAS = 1 << 10
    TRIMUL_HAS_BIAS = 1 << 11
    TRIATTN_HAS_BIAS = 1 << 12
    OPM_HAS_LR_BIAS = 1 << 13
    OPM_HAS_OUT_BIAS = 1 << 14
    MSA_SKIP_LAST_M_UPDATE = 1 << 15
    SINGLE_PER_BLOCK_BIAS = 1 << 16
    MASK_ALL_VALID = 1 << 17
    MASK_SEPARABLE_PADDED = 1 << 18
    MASK_PRESERVE_INVALID_RESIDUAL = 1 << 19
    MSA_OPM_AFTER_PWA = 1 << 20
    FAST_MXFP8 = 1 << 21
    FAST_FP8_F16 = 1 << 22
    COMP_HBM_STORAGE = 1 << 23
    BWD_DET_ZERO_ATOMIC = 1 << 24
    SINGLE_TRANS_FP32 = 1 << 25
    DIFF_WINDOWED_COND = 1 << 26
    BOLTZGEN_DOUBLE_GATE = 1 << 27
    BOLTZGEN_MINIFORMER = 1 << 28
    TRIMUL_MXFP8 = 1 << 29
    DIFF_SCOND_BROADCAST_B = 1 << 30
    DIFF_PRECOMP_E4M3_BIAS = 1 << 31
    DIFF_QK_NORM = 1 << 32
    DIFF_POST_LNORM = 1 << 33
    ATOM_KV_CHAINED = 1 << 34
    ATOM_KV_PARALLEL = 1 << 35
    ATOM_SWA_ROPE = 1 << 36
    DIFF_SWIGLU_SWAP_AB = 1 << 37
    SINGLE_SEQ_FP32 = 1 << 38


class EsmcSeqIdKind(IntEnum):
    """Exact mirror of ``AfmEsmcSeqIdKind`` in ``csrc/core/abi/afm_esmc_api.h``."""

    NONE = 0
    I32 = 1
    I64 = 2
    KEY_MASK_U8 = 3


class EsmcFp8Mode(IntEnum):
    """Exact mirror of ``AfmEsmcFp8Mode`` in ``csrc/core/abi/afm_esmc_api.h``."""

    OFF = 0
    WEIGHT_E4M3 = 1
    MXFP8_BLK32 = 2


class EsmcTapeTier(IntEnum):
    """Exact mirror of ``AfmEsmcTapeTier`` in ``csrc/core/abi/afm_esmc_api.h``."""

    T0_COMPACT = 0
    T1_RESIDENT = 1


class EsmcFlag(IntFlag):
    """Exact mirror of ``AFM_ESMC_FLAG_*`` in ``csrc/core/abi/afm_esmc_api.h``."""

    NONE = 0
    TAPE_RESIDENT = 1 << 2
    TAPE_AUTO = 1 << 3
    ACT_GELU = 1 << 4
    GELU_EXACT = 1 << 4
    LN_BIAS = 1 << 5
    FP8_BF16_ENDPOINTS = 1 << 6
    NO_QK_LN = 1 << 7
    PROJ_BIAS = 1 << 8


_AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET = 1 << 1
AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET = 1 << 23


class RouteKind(IntEnum):
    """Exact mirror of ``AfmPfRouteKind`` in ``csrc/core/abi/afm_pairformer_v2_api.h``."""

    NONE = 0
    V1_SM120A = 1
    V1_SM90A = 2
    V1_SM80 = 3
    GENERIC_C128 = 4
    GENERIC_C256 = 5
    DIFFUSION = 6
    MSA_MODULE = 7


class FallbackReason(IntFlag):
    """Exact mirror of ``AFM_PF_FALLBACK_*`` in ``csrc/core/abi/afm_pairformer_v2_api.h``."""

    NONE = 0
    HAS_PAIR_MASK_2D = 1 << 0
    UNSUPPORTED_NORM = 1 << 1
    END_BIAS_NO_T = 1 << 2
    GEOM_OR_ARCH = 1 << 3
    NO_V1_SLAB = 1 << 4
    PRESERVE_INVALID_RESIDUAL = 1 << 5
    C_Z_NOT_128 = 1 << 6


class AfmPfStatus(IntEnum):
    """Exact mirror of ``AfmPfStatus`` in ``csrc/core/abi/afm_pairformer_v2_api.h``."""

    OK = 0
    ERR_INVALID_ARG = 1
    ERR_UNSUPPORTED = 2
    ERR_OOM = 3
    ERR_CUDA = 4
    ERR_OVERFLOW = 5
    ERR_UNSUPPORTED_ARCH = 6
    ERR_INTERNAL = 7


_AFM_PF_STATUS_NAMES: dict[int, str] = {
    int(AfmPfStatus.OK): "OK",
    int(AfmPfStatus.ERR_INVALID_ARG): "INVALID_ARG",
    int(AfmPfStatus.ERR_UNSUPPORTED): "UNSUPPORTED",
    int(AfmPfStatus.ERR_OOM): "OOM",
    int(AfmPfStatus.ERR_CUDA): "CUDA",
    int(AfmPfStatus.ERR_OVERFLOW): "OVERFLOW",
    int(AfmPfStatus.ERR_UNSUPPORTED_ARCH): "UNSUPPORTED_ARCH",
    int(AfmPfStatus.ERR_INTERNAL): "INTERNAL",
}


def afm_pf_status_str(rc: int, *, arch_id: int = 0, op_flags: int = 0) -> str:
    """Decode an ``AfmPfStatus`` integer into a human-readable message with SM hints."""
    code = int(rc)
    name = _AFM_PF_STATUS_NAMES.get(code, f"UNKNOWN({code})")
    flags = int(op_flags)
    if code == int(AfmPfStatus.ERR_UNSUPPORTED_ARCH) and flags:
        if flags & int(OpFlag.FAST_MXFP8 | OpFlag.TRIMUL_MXFP8):
            return f"{name} (code={code}, arch_id={int(arch_id)}; FAST_MXFP8/TRIMUL_MXFP8 require sm_120a)"
        if flags & int(OpFlag.FAST_FP8_F16 | OpFlag.COMP_HBM_STORAGE | OpFlag.DIFF_PRECOMP_E4M3_BIAS):
            return f"{name} (code={code}, arch_id={int(arch_id)}; FP8/E4M3 flags require sm_89+)"
    if int(arch_id) > 0:
        return f"{name} (code={code}, arch_id={int(arch_id)})"
    return f"{name} (code={code})"


def _arch_tag_from_id(arch_id: int) -> str | None:
    aid = int(arch_id)
    if aid <= 0:
        return None
    if aid in (90, 100, 120):
        return f"sm_{aid}a"
    return f"sm_{aid}"


def _load_torch_ext_for_device(device: torch.device, *, allow_build: bool = False) -> Any | None:
    arch_tag = _detect_arch_tag_for_device(device) if device.type == "cuda" else None
    if arch_tag is not None:
        return load_torch_ext(arch_tag=arch_tag, allow_build=allow_build)
    return load_torch_ext(allow_build=allow_build)


def _check_cuda_sm_requirement(
    device: torch.device,
    *,
    min_arch: int,
    feature: str,
    arch_id: int = 0,
) -> None:
    if device.type != "cuda" and int(arch_id) <= 0:
        return
    eff_arch = int(arch_id) if int(arch_id) > 0 else _detect_arch_id_for_device(device)
    if eff_arch is not None and int(eff_arch) < int(min_arch):
        tag = "sm_120a" if int(min_arch) >= 120 else f"sm_{int(min_arch)}+"
        raise UnsupportedCudaArchError(
            f"{feature} requires {tag} (got sm_{int(eff_arch)} on {device})"
        )


def _check_esmc_fp8_sm(device: torch.device, fp8_weight_mode: int, *, arch_id: int = 0) -> None:
    mode = int(fp8_weight_mode)
    if mode == int(EsmcFp8Mode.WEIGHT_E4M3):
        _check_cuda_sm_requirement(device, min_arch=89, feature="EsmcFp8Mode.WEIGHT_E4M3", arch_id=arch_id)
    elif mode == int(EsmcFp8Mode.MXFP8_BLK32):
        _check_cuda_sm_requirement(device, min_arch=120, feature="EsmcFp8Mode.MXFP8_BLK32", arch_id=arch_id)


_NATIVE_PF_LOCK = threading.RLock()
_ROUTE_STATE = threading.local()
_LAST_CUDA_EXT: Any | None = None
_NATIVE_PF_HITS: dict[str, int] = {
    "pairformer_fwd": 0,
    "pair_only_fwd": 0,
    "msa_module_fwd": 0,
    "diff_transformer_fwd": 0,
    "diff_precompute_biases": 0,
    "diff_precompute_biases_v2": 0,
    "bias_projection_pack_v2": 0,
    "boltzgen_cond_trans_fwd_f32": 0,
    "atom_window_attn_fwd": 0,
    "atom_transformer_fwd": 0,
    "atom_swa_transformer_fwd": 0,
    "kabsch_align_fwd": 0,
    "diff_edm_step_update": 0,
    "diff_edm_pre_v2": 0,
    "diff_edm_post_v2": 0,
    "pairformer_bwd": 0,
    "esmc_fwd": 0,
    "esmc_bwd": 0,
    "mpnn_encode_fwd": 0,
    "mpnn_decode_sample_fwd": 0,
    "mpnn_sample_fwd": 0,
    "ipa_fwd": 0,
    "ipa_bwd": 0,
    "edge_knn_build": 0,
    "edge_attn_fwd": 0,
    "edge_attn_bwd": 0,
    "edge_message_reduce_fwd": 0,
    "edge_message_reduce_bwd": 0,
}


def _validate_mask_flags(op_flags: int) -> None:
    flags = int(op_flags)
    if (flags & int(OpFlag.MASK_ALL_VALID)) and (flags & int(OpFlag.MASK_SEPARABLE_PADDED)):
        raise ValueError(
            "OpFlag.MASK_ALL_VALID and OpFlag.MASK_SEPARABLE_PADDED are mutually exclusive"
        )


def _strip_redundant_masks_for_cuda(
    seq_mask: torch.Tensor | None,
    pair_mask: torch.Tensor | None,
    op_flags: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    flags = int(op_flags)
    all_valid = bool(flags & int(OpFlag.MASK_ALL_VALID))
    sep_padded = bool(flags & int(OpFlag.MASK_SEPARABLE_PADDED))
    empty_u8: torch.Tensor | None = None
    if all_valid:
        empty_u8 = torch.empty((0,), dtype=torch.uint8, device=device)
        return (
            empty_u8 if seq_mask is not None else None,
            empty_u8 if pair_mask is not None else None,
        )
    has_seq_mask = seq_mask is not None and seq_mask.numel() > 0
    if sep_padded and has_seq_mask and pair_mask is not None:
        empty_u8 = torch.empty((0,), dtype=torch.uint8, device=device)
        return seq_mask, empty_u8
    return seq_mask, pair_mask


def _resolve_ref_masks(
    seq_mask: torch.Tensor | None,
    pair_mask: torch.Tensor | None,
    *,
    op_flags: int,
    seq_len: int,
    lead_shape: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_mask_flags(op_flags)
    flags = int(op_flags)
    all_valid = bool(flags & int(OpFlag.MASK_ALL_VALID))
    sep_padded = bool(flags & int(OpFlag.MASK_SEPARABLE_PADDED))
    sm_shape = (*lead_shape, seq_len)
    pm_shape = (*lead_shape, seq_len, seq_len)
    if all_valid:
        return (
            torch.ones(sm_shape, dtype=dtype, device=device),
            torch.ones(pm_shape, dtype=dtype, device=device),
        )
    if seq_mask is not None and seq_mask.numel() > 0:
        eff_sm = seq_mask
    else:
        eff_sm = torch.ones(sm_shape, dtype=dtype, device=device)
    if sep_padded:
        if seq_mask is not None and seq_mask.numel() > 0:
            eff_pm = eff_sm.float().unsqueeze(-1) * eff_sm.float().unsqueeze(-2)
        elif pair_mask is not None and pair_mask.numel() > 0:
            eff_pm = pair_mask
        else:
            eff_pm = torch.ones(pm_shape, dtype=dtype, device=device)
    elif pair_mask is not None and pair_mask.numel() > 0:
        eff_pm = pair_mask
    else:
        eff_pm = torch.ones(pm_shape, dtype=dtype, device=device)
    return eff_sm, eff_pm


def _empty_route_stats() -> dict[str, Any]:
    return {
        "struct_bytes": 56,
        "route_kind": int(RouteKind.NONE),
        "route_name": RouteKind.NONE.name,
        "v1_pair_blocks": 0,
        "generic_pair_blocks": 0,
        "v1_trimul_blocks": 0,
        "v1_triattn_blocks": 0,
        "seam1_blocks": 0,
        "seam25_blocks": 0,
        "pairtrans_bf16_blocks": 0,
        "pairtrans_mxfp8_blocks": 0,
        "trimul_mxfp8_blocks": 0,
        "tape_tier": 0,
        "tape_bytes": 0,
        "fallback_reason": 0,
        "fallback_reasons": [],
        "model_kind": 0,
        "L": 0,
        "C_z": 0,
        "num_blocks": 0,
        "is_capturing": False,
        "op_flags": 0,
    }


def clear_last_pf_route_stats() -> None:
    """Clear thread-local route telemetry so Stock fallbacks never expose stale stats."""
    _ROUTE_STATE.cleared = True


def _strip_all_valid_msa_mask_for_cuda(
    msa_mask: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Strip *msa_mask* to empty u8 ONLY if explicitly tagged or proven all-ones.

    Never infers MSA validity from ``pair_mask`` or ``OpFlag.MASK_ALL_VALID``.
    """
    if msa_mask is None or msa_mask.numel() == 0:
        return msa_mask
    if getattr(msa_mask, "_afm_mask_kind", None) == "all_valid":
        return torch.empty((0,), dtype=torch.uint8, device=device)
    from ariax_formers.plugins import boltz2 as _boltz2_plugin

    if _boltz2_plugin._classify_single_mask_all_valid(msa_mask) == "all_valid":
        return torch.empty((0,), dtype=torch.uint8, device=device)
    return msa_mask


def _record_native_pf_hit(op_key: str, ext: Any | None = None) -> None:
    global _LAST_CUDA_EXT
    _ROUTE_STATE.cleared = False
    with _NATIVE_PF_LOCK:
        _NATIVE_PF_HITS[op_key] = _NATIVE_PF_HITS.get(op_key, 0) + 1
        if ext is not None:
            _LAST_CUDA_EXT = ext


_DEFAULT_PF_VRAM_BUDGET_BYTES = 3584 << 20  # 3.5 GiB safe auto tape cap.


def _is_native_pf_bwd_supported(
    *,
    model_kind: int,
    op_flags: int,
    c_z: int,
    h_tri: int,
    d_tri: int,
) -> bool:
    """Exact mirror of ``blk.bwd_supported`` in ``pairformer_engine.cpp`` (``D_tri <= 64, H_tri <= 16``)."""
    flags_i = int(op_flags)
    mk = int(model_kind)
    if mk in (int(ModelKind.DIFFUSION), int(ModelKind.MSA_PAIRFORMER)):
        return False
    if int(c_z) <= 0:
        return False
    if flags_i & int(OpFlag.FAST_MXFP8 | OpFlag.FAST_FP8_F16):
        return False
    if flags_i & int(OpFlag.SINGLE_SEQ_FP32 | OpFlag.SINGLE_TRANS_FP32):
        return False
    has_tm = not bool(flags_i & int(OpFlag.SKIP_TRIMUL))
    if has_tm and (flags_i & int(OpFlag.COMP_HBM_STORAGE)):
        return False
    has_ta = not bool(flags_i & int(OpFlag.SKIP_TRIATTN))
    if has_ta and (int(d_tri) > 64 or int(h_tri) > 16):
        return False
    return True


def _compute_pf_t0_tape_bytes(
    *,
    num_blocks: int,
    seq_len: int,
    c_z: int,
    c_s: int = 0,
    has_single: bool = False,
    b_samples: int = 1,
) -> int:
    """Exact T0 minimum boundary-only tape bytes matching ``pf_bwd_plan_tape``."""
    bsz = max(1, int(b_samples))
    nb = max(1, int(num_blocks))
    l_dim = max(0, int(seq_len))
    cz = max(0, int(c_z))
    if l_dim <= 0 or cz <= 0:
        return 0
    z_bytes = l_dim * l_dim * cz * 2
    want_s = bool(has_single) and int(c_s) > 0
    s_bytes = (l_dim * int(c_s) * 2) if want_s else 0
    t0_stride = _align256(_align256(z_bytes) + (_align256(s_bytes) if want_s else 0))
    lane_t0 = _align256(nb * t0_stride)
    if bsz <= 1:
        return lane_t0
    return bsz * _align256(lane_t0)


def resolve_pf_vram_budget_bytes(
    budget_gb: float | str = "auto",
    device: torch.device | str | None = None,
    *,
    min_t0_bytes: int = 0,
    num_blocks: int = 0,
    seq_len: int = 0,
    c_z: int = 0,
    c_s: int = 0,
    has_single: bool = False,
) -> int:
    """Resolve an explicit Pairformer backward tape VRAM budget in bytes.

    Honors ``AFM_PF_VRAM_BUDGET_MB`` when set (non-negative integer MB).
    Otherwise, ``"auto"`` caps the tape budget at 3.5 GiB (or 35% of free VRAM
    on CUDA when lower) so Boltz-2 L=384 stays well under 12 GiB peak VRAM.
    When ``"auto"`` computes a cap smaller than ``min_t0_bytes`` (provided directly
    or derived from geometry kwargs) and T0 still fits in free VRAM, returns ``0``
    so ``pf_bwd_plan_tape_from_cfg`` selects minimal T0 instead of rejecting with OOM.
    Explicit ``AFM_PF_VRAM_BUDGET_MB`` and numeric ``budget_gb`` limits are strictly enforced.
    Numeric ``budget_gb <= 0`` returns ``0`` (minimal T0 boundary tape).
    """
    env_raw = os.environ.get("AFM_PF_VRAM_BUDGET_MB")
    if env_raw is not None and env_raw.strip() != "":
        try:
            mb = int(env_raw.strip())
            if mb >= 0:
                return mb << 20
        except ValueError:
            pass
    if isinstance(budget_gb, str):
        if budget_gb != "auto":
            try:
                budget_gb = float(budget_gb)
            except ValueError:
                budget_gb = "auto"
    if isinstance(budget_gb, (int, float)):
        if float(budget_gb) <= 0.0:
            return 0
        return int(float(budget_gb) * (1024.0 ** 3))
    eff_min_t0 = int(min_t0_bytes)
    if eff_min_t0 <= 0 and int(num_blocks) > 0 and int(seq_len) > 0 and int(c_z) > 0:
        eff_min_t0 = _compute_pf_t0_tape_bytes(
            num_blocks=num_blocks,
            seq_len=seq_len,
            c_z=c_z,
            c_s=c_s,
            has_single=has_single,
        )
    auto_cap = _DEFAULT_PF_VRAM_BUDGET_BYTES
    free_b: int | None = None
    dev_obj = torch.device(device) if isinstance(device, str) else device
    if dev_obj is not None and dev_obj.type == "cuda" and torch.cuda.is_available():
        try:
            raw_free_b, _total_b = torch.cuda.mem_get_info(dev_obj)
            free_b = int(raw_free_b)
            cap_free = max(0, int(0.35 * free_b))
            if cap_free > 0:
                auto_cap = min(_DEFAULT_PF_VRAM_BUDGET_BYTES, cap_free)
        except Exception:
            free_b = None
    if eff_min_t0 > 0 and auto_cap < eff_min_t0:
        if free_b is None or eff_min_t0 <= free_b:
            return 0
    return auto_cap


def get_last_pf_route_stats() -> dict[str, Any]:
    """Return thread-local native route telemetry from the last ``afm_pf_*`` dispatch."""
    if getattr(_ROUTE_STATE, "cleared", False):
        return _empty_route_stats()
    with _NATIVE_PF_LOCK:
        ext = _LAST_CUDA_EXT
    if ext is None:
        ext = get_loaded_torch_ext()
    getter = getattr(ext, "afm_torch_get_last_route_stats", None) if ext is not None else None
    if callable(getter):
        raw = dict(getter())
        mask = int(raw.get("fallback_reason", 0))
        raw["fallback_reasons"] = [
            flag.name for flag in FallbackReason if flag.value != 0 and (mask & flag.value)
        ]
        raw.setdefault("v1_trimul_blocks", 0)
        raw.setdefault("v1_triattn_blocks", 0)
        raw.setdefault("seam1_blocks", 0)
        raw.setdefault("seam25_blocks", 0)
        raw.setdefault("pairtrans_bf16_blocks", 0)
        raw.setdefault("pairtrans_mxfp8_blocks", 0)
        raw.setdefault("trimul_mxfp8_blocks", 0)
        raw.setdefault("tape_tier", 0)
        raw.setdefault("tape_bytes", 0)
        return raw
    return _empty_route_stats()


def get_native_pf_hit_counts() -> dict[str, int]:
    """Return a snapshot of completed native CUDA ``afm_pf_*`` dispatches."""
    with _NATIVE_PF_LOCK:
        return dict(_NATIVE_PF_HITS)


def reset_native_pf_hit_counts() -> None:
    """Zero all native CUDA ``afm_pf_*`` dispatch counters."""
    with _NATIVE_PF_LOCK:
        for k in _NATIVE_PF_HITS:
            _NATIVE_PF_HITS[k] = 0


def _align_up(val: int, align: int = SLAB_ALIGNMENT_BYTES) -> int:
    return ((val + align - 1) // align) * align


def _dtype_to_str(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float32:
        return "f32"
    if dtype == torch.float16:
        return "f16"
    raise ValueError(f"Unsupported slab tensor dtype: {dtype}")


def _str_to_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "f32":
        return torch.float32
    if name == "f16":
        return torch.float16
    raise ValueError(f"Unknown slab tensor dtype tag: {name}")


def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    _reject_mps_ref_slab(t.device)
    tc = t.detach().cpu().contiguous()
    if tc.dtype == torch.bfloat16:
        return tc.view(torch.uint16).numpy().tobytes()
    return tc.numpy().tobytes()


def _bytes_to_tensor(raw: bytes, shape: Sequence[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if dtype == torch.bfloat16:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        t = torch.from_numpy(arr).view(torch.bfloat16).reshape(tuple(shape))
    elif dtype == torch.float32:
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        t = torch.from_numpy(arr).reshape(tuple(shape))
    elif dtype == torch.float16:
        arr = np.frombuffer(raw, dtype=np.float16).copy()
        t = torch.from_numpy(arr).reshape(tuple(shape))
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return t.to(device=device)


_MPS_REF_SLAB_ERROR = (
    "ariax_formers reference slab fallback is disabled on MPS; "
    "use native Metal dispatch or fail open"
)


def _is_mps_device(device: Any) -> bool:
    if device is None:
        return False
    dev_type = getattr(device, "type", None)
    if dev_type is not None:
        return dev_type == "mps"
    return torch.device(device).type == "mps"


def _reject_mps_ref_slab(device: Any) -> None:
    if _is_mps_device(device):
        raise RuntimeError(_MPS_REF_SLAB_ERROR)


def pack_ref_slab(
    tensors: Mapping[str, torch.Tensor],
    *,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Pack named weight tensors into a deterministic 256B-aligned ``uint8`` slab."""
    _reject_mps_ref_slab(device)
    for t in tensors.values():
        if isinstance(t, torch.Tensor):
            _reject_mps_ref_slab(t.device)
    entries: list[dict[str, Any]] = []
    payload_chunks: list[bytes] = []
    cursor = 0
    for key in sorted(tensors.keys()):
        t = tensors[key]
        raw = _tensor_to_bytes(t)
        offset = _align_up(cursor, SLAB_ALIGNMENT_BYTES)
        pad = offset - cursor
        if pad:
            payload_chunks.append(b"\x00" * pad)
            cursor += pad
        entries.append(
            {
                "k": key,
                "d": _dtype_to_str(t.dtype),
                "s": [int(x) for x in t.shape],
                "o": offset,
                "n": len(raw),
            }
        )
        payload_chunks.append(raw)
        cursor += len(raw)

    meta_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    data_start = _align_up(_REF_SLAB_HEADER_SIZE + len(meta_bytes), SLAB_ALIGNMENT_BYTES)
    header = struct.pack(
        _REF_SLAB_HEADER_FMT,
        _REF_SLAB_MAGIC,
        AFM_PF_API_VERSION,
        int(model_kind),
        int(op_flags),
        int(n_blocks),
        len(entries),
        len(meta_bytes),
    )
    buf = bytearray(data_start + cursor)
    buf[:_REF_SLAB_HEADER_SIZE] = header
    buf[_REF_SLAB_HEADER_SIZE : _REF_SLAB_HEADER_SIZE + len(meta_bytes)] = meta_bytes
    pos = data_start
    for chunk in payload_chunks:
        buf[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    arr = np.frombuffer(bytes(buf), dtype=np.uint8).copy()
    return torch.from_numpy(arr).to(device=torch.device(device))


def unpack_ref_slab(weight_slab: torch.Tensor, *, device: torch.device | None = None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Unpack a self-contained ``uint8`` slab produced by :func:`pack_ref_slab`."""
    _reject_mps_ref_slab(weight_slab.device)
    _reject_mps_ref_slab(device)
    raw_bytes = weight_slab.detach().cpu().contiguous().numpy().tobytes()
    if len(raw_bytes) < _REF_SLAB_HEADER_SIZE:
        raise ValueError("weight_slab shorter than header size")
    magic, ver, model_kind, op_flags, n_blocks, num_entries, meta_len = struct.unpack(
        _REF_SLAB_HEADER_FMT, raw_bytes[:_REF_SLAB_HEADER_SIZE]
    )
    if magic != _REF_SLAB_MAGIC:
        raise ValueError(f"Invalid weight_slab magic: {magic!r}")
    if ver != AFM_PF_API_VERSION:
        raise ValueError(f"weight_slab version mismatch: expected {AFM_PF_API_VERSION}, got {ver}")
    meta_end = _REF_SLAB_HEADER_SIZE + meta_len
    entries = json.loads(raw_bytes[_REF_SLAB_HEADER_SIZE:meta_end].decode("utf-8"))
    if len(entries) != num_entries:
        raise ValueError("Corrupt weight_slab entry count")
    data_start = _align_up(meta_end, SLAB_ALIGNMENT_BYTES)
    target_dev = device if device is not None else weight_slab.device
    out: dict[str, torch.Tensor] = {}
    for e in entries:
        off = data_start + int(e["o"])
        n = int(e["n"])
        out[e["k"]] = _bytes_to_tensor(raw_bytes[off : off + n], e["s"], _str_to_dtype(e["d"]), target_dev)
    meta = {
        "api_version": ver,
        "model_kind": int(model_kind),
        "op_flags": int(op_flags),
        "n_blocks": int(n_blocks),
    }
    return meta, out


# ---------------------------------------------------------------------------
# Pure-PyTorch reference kernels (used on CPU or when CUDA bridge is absent)
# ---------------------------------------------------------------------------


def _norm_f32(
    x: torch.Tensor,
    gamma: torch.Tensor | None,
    beta: torch.Tensor | None,
    *,
    eps: float,
    has_offset: bool,
    is_rms: bool = False,
) -> torch.Tensor:
    xf = x.float()
    if is_rms:
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
    else:
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        y = (xf - mean) * torch.rsqrt(var + eps)
    if gamma is not None:
        y = y * gamma.float()
    if has_offset and beta is not None:
        y = y + beta.float()
    return y


def _linear_f32(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    return F.linear(x.float(), w.float(), None if b is None else b.float())


def _trimul_ref(
    z: torch.Tensor,
    pair_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    outgoing: bool,
    swap_ab_in: bool,
    eps: float,
    has_offset: bool,
) -> torch.Tensor:
    zf = _norm_f32(
        z,
        weights.get(f"{prefix}.ln_in.w"),
        weights.get(f"{prefix}.ln_in.b"),
        eps=eps,
        has_offset=has_offset,
    )
    a = _linear_f32(zf, weights[f"{prefix}.pa.w"], weights.get(f"{prefix}.pa.b"))
    a = a * torch.sigmoid(_linear_f32(zf, weights[f"{prefix}.ga.w"], weights.get(f"{prefix}.ga.b")))
    b = _linear_f32(zf, weights[f"{prefix}.pb.w"], weights.get(f"{prefix}.pb.b"))
    b = b * torch.sigmoid(_linear_f32(zf, weights[f"{prefix}.gb.w"], weights.get(f"{prefix}.gb.b")))

    pm = pair_mask.float()
    if pm.ndim == zf.ndim - 2 and pm.shape[-2:] == zf.shape[-3:-1]:
        pm = pm.unsqueeze(0)
    if pm.ndim == zf.ndim - 1:
        pm = pm.unsqueeze(-1)
    a = a * pm
    b = b * pm

    if outgoing:
        tri = torch.einsum("...ikc,...jkc->...ijc", a, b)
    elif swap_ab_in:
        tri = torch.einsum("...kjc,...kic->...ijc", a, b)
    else:
        tri = torch.einsum("...kic,...kjc->...ijc", a, b)

    tri = _norm_f32(
        tri,
        weights.get(f"{prefix}.ln_out.w"),
        weights.get(f"{prefix}.ln_out.b"),
        eps=eps,
        has_offset=has_offset,
    )
    out = _linear_f32(tri, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))
    gate = torch.sigmoid(_linear_f32(zf, weights[f"{prefix}.go.w"], weights.get(f"{prefix}.go.b")))
    return out * gate


def _triattn_ref(
    z: torch.Tensor,
    pair_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    ending: bool,
    end_bias_no_transpose: bool,
    h_tri: int,
    d_tri: int,
    eps: float,
    has_offset: bool,
    attn_mask_bias: float = -1e9,
) -> torch.Tensor:
    z_work = z.transpose(-3, -2) if ending else z
    pm = pair_mask.float()
    if ending:
        pm = pm.transpose(-2, -1)

    zf = _norm_f32(
        z_work,
        weights.get(f"{prefix}.ln.w"),
        weights.get(f"{prefix}.ln.b"),
        eps=eps,
        has_offset=has_offset,
    )
    # OpenFold3 v0.4.5 quirk: ending TriAttn computes pair bias from untransposed z.
    if ending and end_bias_no_transpose:
        z_bias_src = _norm_f32(
            z,
            weights.get(f"{prefix}.ln.w"),
            weights.get(f"{prefix}.ln.b"),
            eps=eps,
            has_offset=has_offset,
        )
    else:
        z_bias_src = zf

    lead = zf.shape[:-3]
    seq_len = zf.shape[-2]
    q = _linear_f32(zf, weights[f"{prefix}.q.w"], weights.get(f"{prefix}.q.b")).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
    k = _linear_f32(zf, weights[f"{prefix}.k.w"], weights.get(f"{prefix}.k.b")).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
    v = _linear_f32(zf, weights[f"{prefix}.v.w"], weights.get(f"{prefix}.v.b")).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
    g = torch.sigmoid(
        _linear_f32(zf, weights[f"{prefix}.g.w"], weights.get(f"{prefix}.g.b"))
    ).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
    bias = _linear_f32(z_bias_src, weights[f"{prefix}.b.w"], weights.get(f"{prefix}.b.b"))
    bias = bias.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)  # [..., H, L, L]

    logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (1.0 / math.sqrt(float(d_tri)))
    logits = logits + bias.unsqueeze(-4)
    mask_bias = (1.0 - pm.unsqueeze(-2).unsqueeze(-2)) * float(attn_mask_bias)
    logits = logits + mask_bias
    attn = torch.softmax(logits, dim=-1)
    out = torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g
    out = out.reshape(*lead, seq_len, seq_len, h_tri * d_tri)
    out = _linear_f32(out, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))
    return out.transpose(-3, -2) if ending else out


def _transition_ref(
    x: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    swiglu: bool,
    eps: float,
    has_offset: bool,
) -> torch.Tensor:
    xf = _norm_f32(
        x,
        weights.get(f"{prefix}.ln.w"),
        weights.get(f"{prefix}.ln.b"),
        eps=eps,
        has_offset=has_offset,
    )
    if swiglu:
        a = _linear_f32(xf, weights[f"{prefix}.a.w"], weights.get(f"{prefix}.a.b"))
        b = _linear_f32(xf, weights[f"{prefix}.b.w"], weights.get(f"{prefix}.b.b"))
        return _linear_f32(F.silu(a) * b, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))
    h = F.relu(_linear_f32(xf, weights[f"{prefix}.w1.w"], weights.get(f"{prefix}.w1.b")))
    return _linear_f32(h, weights[f"{prefix}.w2.w"], weights.get(f"{prefix}.w2.b"))


def _adaln_ref(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    eps: float,
    is_rms: bool = False,
) -> torch.Tensor:
    a_norm = _norm_f32(a, None, None, eps=eps, has_offset=False, is_rms=is_rms)
    s_norm = _norm_f32(
        s_cond, weights.get(f"{prefix}.ln_s.w"), None, eps=eps, has_offset=False, is_rms=is_rms
    )
    gamma = torch.sigmoid(_linear_f32(s_norm, weights[f"{prefix}.gamma.w"], weights.get(f"{prefix}.gamma.b")))
    beta = _linear_f32(s_norm, weights[f"{prefix}.beta.w"], weights.get(f"{prefix}.beta.b"))
    return gamma * a_norm + beta


_KV_ADALN_REF_ALIASES: dict[str, tuple[str, ...]] = {
    "ln_s.w": ("ln_s.w", "s_ln_s", "ln_s_scale"),
    "gamma.w": ("gamma.w", "g_w", "gamma_w"),
    "gamma.b": ("gamma.b", "g_b", "gamma_b"),
    "beta.w": ("beta.w", "b_w", "beta_w"),
    "beta.b": ("beta.b", "b_b", "beta_b"),
}


def _adaln_kv_ref(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    block_idx: int,
    *,
    eps: float,
    is_rms: bool = False,
) -> torch.Tensor:
    prefixes = (
        f"b{block_idx}.apb.adaln_kv",
        f"b{block_idx}.kv_adaln",
        f"b{block_idx}.adaln_kv",
    )
    resolved: dict[str, torch.Tensor] = {}
    chosen_prefix = prefixes[0]
    for pfx in prefixes:
        if any(
            f"{pfx}.{alias}" in weights
            for aliases in _KV_ADALN_REF_ALIASES.values()
            for alias in aliases
        ):
            chosen_prefix = pfx
            for canon, aliases in _KV_ADALN_REF_ALIASES.items():
                for alias in aliases:
                    key = f"{pfx}.{alias}"
                    if key in weights:
                        resolved[f"{pfx}.{canon}"] = weights[key]
                        break
            break
    if not resolved:
        return _adaln_ref(a, s_cond, weights, chosen_prefix, eps=eps, is_rms=is_rms)
    return _adaln_ref(a, s_cond, resolved, chosen_prefix, eps=eps, is_rms=is_rms)


def _apb_ref(
    s: torch.Tensor,
    z_or_bias: torch.Tensor,
    seq_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    h_s: int,
    d_s: int,
    eps: float,
    has_offset: bool,
    attn_mask_bias: float,
    precomputed_bias: bool,
    use_adaln: bool,
    s_cond: torch.Tensor | None = None,
    qk_norm: bool = False,
    is_rms: bool = False,
    extra_single_attn_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if use_adaln and s_cond is not None:
        sf = _adaln_ref(s, s_cond, weights, f"{prefix}.adaln", eps=eps, is_rms=is_rms)
    else:
        sf = _norm_f32(
            s,
            weights.get(f"{prefix}.ln_s.w"),
            weights.get(f"{prefix}.ln_s.b"),
            eps=eps,
            has_offset=has_offset,
            is_rms=is_rms,
        )

    lead = sf.shape[:-2]
    seq_len = sf.shape[-2]
    q = _linear_f32(sf, weights[f"{prefix}.q.w"], weights.get(f"{prefix}.q.b")).reshape(*lead, seq_len, h_s, d_s)
    k = _linear_f32(sf, weights[f"{prefix}.k.w"], weights.get(f"{prefix}.k.b")).reshape(*lead, seq_len, h_s, d_s)
    v = _linear_f32(sf, weights[f"{prefix}.v.w"], weights.get(f"{prefix}.v.b")).reshape(*lead, seq_len, h_s, d_s)
    g = torch.sigmoid(
        _linear_f32(sf, weights[f"{prefix}.g.w"], weights.get(f"{prefix}.g.b"))
    ).reshape(*lead, seq_len, h_s, d_s)

    if qk_norm:
        qn_w = weights.get(f"{prefix}.q_norm.w")
        qn_b = weights.get(f"{prefix}.q_norm.b")
        kn_w = weights.get(f"{prefix}.k_norm.w")
        kn_b = weights.get(f"{prefix}.k_norm.b")
        q = _norm_f32(q, qn_w, qn_b, eps=eps, has_offset=(qn_b is not None), is_rms=is_rms)
        k = _norm_f32(k, kn_w, kn_b, eps=eps, has_offset=(kn_b is not None), is_rms=is_rms)

    if precomputed_bias:
        bias = z_or_bias.float()
        if (
            bias.ndim >= 3
            and bias.shape[-1] == h_s
            and bias.shape[-2] == seq_len
            and bias.shape[-3] == seq_len
            and bias.shape[-3] != h_s
        ):
            bias = bias.movedim(-1, -3)
    else:
        zf = _norm_f32(
            z_or_bias,
            weights.get(f"{prefix}.ln_z.w"),
            weights.get(f"{prefix}.ln_z.b"),
            eps=eps,
            has_offset=has_offset,
            is_rms=is_rms,
        )
        bias = _linear_f32(zf, weights[f"{prefix}.z.w"], weights.get(f"{prefix}.z.b"))
        bias = bias.movedim(-1, -3)

    logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (1.0 / math.sqrt(float(d_s))) + bias
    if extra_single_attn_bias is not None and extra_single_attn_bias.numel() > 0:
        ex_b = extra_single_attn_bias.float()
        if ex_b.ndim == 2:
            ex_b = ex_b.view(*((1,) * (logits.ndim - 2)), seq_len, seq_len)
        elif ex_b.ndim == 3 and logits.ndim == 4 and int(ex_b.shape[0]) in (1, int(logits.shape[0])):
            ex_b = ex_b.unsqueeze(1)
        elif ex_b.ndim == 3 and logits.ndim == 4:
            ex_b = ex_b.unsqueeze(0)
        logits = logits + ex_b
    sm = seq_mask.float()
    mask_bias = (1.0 - sm.unsqueeze(-2).unsqueeze(-2)) * float(attn_mask_bias)
    attn = torch.softmax(logits + mask_bias, dim=-1)
    out = torch.einsum("...hij,...jhd->...ihd", attn, v) * g
    out = out.reshape(*lead, seq_len, h_s * d_s)
    out = _linear_f32(out, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))
    if use_adaln and s_cond is not None:
        og = torch.sigmoid(_linear_f32(s_cond, weights[f"{prefix}.og.w"], weights.get(f"{prefix}.og.b")))
        out = out * og
    return out


def _opm_ref(
    m: torch.Tensor,
    msa_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    eps: float,
    opm_eps: float,
    has_offset: bool,
    bias_after_mean: bool,
) -> torch.Tensor:
    mf = _norm_f32(
        m,
        weights.get(f"{prefix}.ln.w"),
        weights.get(f"{prefix}.ln.b"),
        eps=eps,
        has_offset=has_offset,
    )
    mm = msa_mask.float().unsqueeze(-1)
    a = _linear_f32(mf, weights[f"{prefix}.a.w"], weights.get(f"{prefix}.a.b")) * mm
    b = _linear_f32(mf, weights[f"{prefix}.b.w"], weights.get(f"{prefix}.b.b")) * mm
    # [..., N_msa, L, c_opm] -> [..., L, L, c_opm * c_opm]
    lead = mf.shape[:-3]
    seq_len = mf.shape[-2]
    c_opm = a.shape[-1]
    outer = torch.einsum("...nic,...njd->...ijcd", a, b).reshape(*lead, seq_len, seq_len, c_opm * c_opm)
    norm = torch.einsum("...ni,...nj->...ij", msa_mask.float(), msa_mask.float()).unsqueeze(-1) + float(opm_eps)
    wo = weights[f"{prefix}.o.w"]
    bo = weights.get(f"{prefix}.o.b")
    if bias_after_mean:
        return _linear_f32(outer / norm, wo, bo)
    return _linear_f32(outer, wo, bo) / norm


def _msa_pwa_ref(
    m: torch.Tensor,
    z: torch.Tensor,
    pair_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    h_msa: int,
    d_msa: int,
    eps: float,
    has_offset: bool,
    attn_mask_bias: float = -1e9,
) -> torch.Tensor:
    mf = _norm_f32(
        m,
        weights.get(f"{prefix}.ln_m.w"),
        weights.get(f"{prefix}.ln_m.b"),
        eps=eps,
        has_offset=has_offset,
    )
    zf = _norm_f32(
        z,
        weights.get(f"{prefix}.ln_z.w"),
        weights.get(f"{prefix}.ln_z.b"),
        eps=eps,
        has_offset=has_offset,
    )
    lead = mf.shape[:-3]
    n_msa = mf.shape[-3]
    seq_len = mf.shape[-2]
    logits = _linear_f32(zf, weights[f"{prefix}.b.w"], weights.get(f"{prefix}.b.b"))
    logits = logits.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
    pm = pair_mask.float()
    mask_bias = (1.0 - pm.unsqueeze(-3)) * float(attn_mask_bias)
    w = torch.softmax(logits + mask_bias, dim=-1)  # [..., H, L, L]
    v = _linear_f32(mf, weights[f"{prefix}.v.w"], weights.get(f"{prefix}.v.b")).reshape(*lead, n_msa, seq_len, h_msa, d_msa)
    g = torch.sigmoid(
        _linear_f32(mf, weights[f"{prefix}.g.w"], weights.get(f"{prefix}.g.b"))
    ).reshape(*lead, n_msa, seq_len, h_msa, d_msa)
    out = torch.einsum("...hij,...njhd->...nihd", w, v) * g
    out = out.reshape(*lead, n_msa, seq_len, h_msa * d_msa)
    return _linear_f32(out, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))


def _run_pairformer_ref(
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    op_flags: int,
    n_blocks: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    extra_single_attn_bias: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    flags = int(op_flags)
    _validate_mask_flags(flags)
    skip_ta = bool(flags & int(OpFlag.SKIP_TRIATTN))
    skip_tm = bool(flags & int(OpFlag.SKIP_TRIMUL))
    swiglu = bool(flags & int(OpFlag.TRANS_SWIGLU))
    has_single = bool(flags & int(OpFlag.SINGLE_APB)) and s.numel() > 0
    swap_ab_in = bool(flags & int(OpFlag.TRIMUL_IN_SWAP_AB))
    end_no_t = bool(flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE))
    precomp_bias = bool(flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    eff_seq_mask, eff_pair_mask = _resolve_ref_masks(
        seq_mask,
        pair_mask,
        op_flags=flags,
        seq_len=int(z.shape[-2]),
        lead_shape=z.shape[:-3],
        dtype=z.dtype,
        device=z.device,
    )
    if z.ndim == 3:
        if eff_seq_mask.ndim == 2 and int(eff_seq_mask.shape[0]) == 1:
            eff_seq_mask = eff_seq_mask.squeeze(0)
        if eff_pair_mask.ndim == 3 and int(eff_pair_mask.shape[0]) == 1:
            eff_pair_mask = eff_pair_mask.squeeze(0)

    zf = z.float()
    sf = s.float() if has_single else torch.empty_like(s, dtype=torch.float32)
    for i in range(int(n_blocks)):
        p = f"b{i}"
        if not skip_tm:
            zf = zf + _trimul_ref(
                zf, eff_pair_mask, weights, f"{p}.tm_out",
                outgoing=True, swap_ab_in=False, eps=eps_norm, has_offset=norm_has_offset,
            )
            zf = zf + _trimul_ref(
                zf, eff_pair_mask, weights, f"{p}.tm_in",
                outgoing=False, swap_ab_in=swap_ab_in, eps=eps_norm, has_offset=norm_has_offset,
            )
        if not skip_ta:
            zf = zf + _triattn_ref(
                zf, eff_pair_mask, weights, f"{p}.ta_start",
                ending=False, end_bias_no_transpose=False, h_tri=h_tri, d_tri=d_tri,
                eps=eps_norm, has_offset=norm_has_offset, attn_mask_bias=attn_mask_bias,
            )
            zf = zf + _triattn_ref(
                zf, eff_pair_mask, weights, f"{p}.ta_end",
                ending=True, end_bias_no_transpose=end_no_t, h_tri=h_tri, d_tri=d_tri,
                eps=eps_norm, has_offset=norm_has_offset, attn_mask_bias=attn_mask_bias,
            )
        zf = zf + _transition_ref(
            zf, weights, f"{p}.tz", swiglu=swiglu, eps=eps_norm, has_offset=norm_has_offset,
        )
        if has_single:
            sf = sf + _apb_ref(
                sf, zf, eff_seq_mask, weights, f"{p}.apb",
                h_s=h_s, d_s=d_s, eps=eps_norm, has_offset=norm_has_offset,
                attn_mask_bias=attn_mask_bias, precomputed_bias=precomp_bias, use_adaln=False,
                extra_single_attn_bias=extra_single_attn_bias,
            )
            sf = sf + _transition_ref(
                sf, weights, f"{p}.ts", swiglu=swiglu, eps=eps_norm, has_offset=norm_has_offset,
            )
    return sf.to(dtype=torch.float32 if (flags & int(OpFlag.SINGLE_SEQ_FP32)) else s.dtype), zf.to(dtype=z.dtype)


def _run_msa_module_ref(
    m: torch.Tensor,
    z: torch.Tensor,
    msa_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    op_flags: int,
    n_blocks: int,
    h_tri: int,
    d_tri: int,
    h_msa: int,
    d_msa: int,
    eps_norm: float,
    opm_eps: float,
    norm_has_offset: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    flags = int(op_flags)
    _validate_mask_flags(flags)
    swiglu = bool(flags & int(OpFlag.TRANS_SWIGLU))
    swap_ab_in = bool(flags & int(OpFlag.TRIMUL_IN_SWAP_AB))
    end_no_t = bool(flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE))
    opm_bias_after = bool(flags & int(OpFlag.OPM_BIAS_AFTER_MEAN))
    skip_last_m = bool(flags & int(OpFlag.MSA_SKIP_LAST_M_UPDATE))
    opm_after_pwa = bool(flags & int(OpFlag.MSA_OPM_AFTER_PWA))
    _, eff_pair_mask = _resolve_ref_masks(
        None,
        pair_mask,
        op_flags=flags,
        seq_len=int(z.shape[-2]),
        lead_shape=z.shape[:-3],
        dtype=z.dtype,
        device=z.device,
    )

    mf = m.float()
    zf = z.float()
    for i in range(int(n_blocks)):
        p = f"b{i}"
        update_m = not (skip_last_m and (i + 1 == int(n_blocks)))
        if opm_after_pwa:
            if update_m:
                if f"{p}.pwa.v.w" in weights:
                    mf = mf + _msa_pwa_ref(
                        mf, zf, eff_pair_mask, weights, f"{p}.pwa",
                        h_msa=h_msa, d_msa=d_msa, eps=eps_norm, has_offset=norm_has_offset,
                    )
                if f"{p}.tm.a.w" in weights or f"{p}.tm.w1.w" in weights:
                    mf = mf + _transition_ref(
                        mf, weights, f"{p}.tm", swiglu=swiglu, eps=eps_norm, has_offset=norm_has_offset,
                    )
            zf = zf + _opm_ref(
                mf, msa_mask, weights, f"{p}.opm",
                eps=eps_norm, opm_eps=opm_eps, has_offset=norm_has_offset, bias_after_mean=opm_bias_after,
            )
        else:
            zf = zf + _opm_ref(
                mf, msa_mask, weights, f"{p}.opm",
                eps=eps_norm, opm_eps=opm_eps, has_offset=norm_has_offset, bias_after_mean=opm_bias_after,
            )
            if update_m:
                if f"{p}.pwa.v.w" in weights:
                    mf = mf + _msa_pwa_ref(
                        mf, zf, eff_pair_mask, weights, f"{p}.pwa",
                        h_msa=h_msa, d_msa=d_msa, eps=eps_norm, has_offset=norm_has_offset,
                    )
                if f"{p}.tm.a.w" in weights or f"{p}.tm.w1.w" in weights:
                    mf = mf + _transition_ref(
                        mf, weights, f"{p}.tm", swiglu=swiglu, eps=eps_norm, has_offset=norm_has_offset,
                    )
        zf = zf + _trimul_ref(
            zf, eff_pair_mask, weights, f"{p}.tm_out",
            outgoing=True, swap_ab_in=False, eps=eps_norm, has_offset=norm_has_offset,
        )
        zf = zf + _trimul_ref(
            zf, eff_pair_mask, weights, f"{p}.tm_in",
            outgoing=False, swap_ab_in=swap_ab_in, eps=eps_norm, has_offset=norm_has_offset,
        )
        zf = zf + _triattn_ref(
            zf, eff_pair_mask, weights, f"{p}.ta_start",
            ending=False, end_bias_no_transpose=False, h_tri=h_tri, d_tri=d_tri,
            eps=eps_norm, has_offset=norm_has_offset,
        )
        zf = zf + _triattn_ref(
            zf, eff_pair_mask, weights, f"{p}.ta_end",
            ending=True, end_bias_no_transpose=end_no_t, h_tri=h_tri, d_tri=d_tri,
            eps=eps_norm, has_offset=norm_has_offset,
        )
        zf = zf + _transition_ref(
            zf, weights, f"{p}.tz", swiglu=swiglu, eps=eps_norm, has_offset=norm_has_offset,
        )
    return mf.to(dtype=m.dtype), zf.to(dtype=z.dtype)


def _diff_cond_trans_ffn_ref(
    t_in: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    double_gate: bool,
    swiglu_swap_ab: bool,
) -> torch.Tensor:
    if double_gate:
        if f"{prefix}.swish.w" in weights:
            sw = _linear_f32(t_in, weights[f"{prefix}.swish.w"], weights.get(f"{prefix}.swish.b"))
            u, g = sw.chunk(2, dim=-1)
            if swiglu_swap_ab:
                u, g = g, u
            v = _linear_f32(t_in, weights[f"{prefix}.ab.w"], weights.get(f"{prefix}.ab.b"))
            b = (F.silu(g) * u) * v
            return _linear_f32(b, weights[f"{prefix}.ba.w"], weights.get(f"{prefix}.ba.b"))
        t_a = _linear_f32(t_in, weights[f"{prefix}.a.w"], weights.get(f"{prefix}.a.b"))
        t_b = _linear_f32(t_in, weights[f"{prefix}.b.w"], weights.get(f"{prefix}.b.b"))
        if swiglu_swap_ab:
            t_a, t_b = t_b, t_a
        t_v = _linear_f32(t_in, weights[f"{prefix}.ab.w"], weights.get(f"{prefix}.ab.b"))
        o_w = weights.get(f"{prefix}.o.w", weights.get(f"{prefix}.ba.w"))
        o_b = weights.get(f"{prefix}.o.b", weights.get(f"{prefix}.ba.b"))
        return _linear_f32((F.silu(t_a) * t_b) * t_v, o_w, o_b)
    t_a = _linear_f32(t_in, weights[f"{prefix}.a.w"], weights.get(f"{prefix}.a.b"))
    t_b = _linear_f32(t_in, weights[f"{prefix}.b.w"], weights.get(f"{prefix}.b.b"))
    if swiglu_swap_ab:
        t_act = t_a * F.silu(t_b)
    else:
        t_act = F.silu(t_a) * t_b
    return _linear_f32(t_act, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))


def _run_diff_transformer_ref(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    z_bias: torch.Tensor,
    seq_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    eps_norm: float,
    attn_mask_bias: float,
    pair_bias_scales: Optional[torch.Tensor] = None,
    c_s_cond: int = 0,
    norm_kind: int = 0,
) -> torch.Tensor:
    flags = int(op_flags)
    _validate_mask_flags(flags)
    precomp_bias = bool(flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    scond_bcast = bool(flags & int(OpFlag.DIFF_SCOND_BROADCAST_B))
    precomp_e4m3 = bool(flags & int(OpFlag.DIFF_PRECOMP_E4M3_BIAS))
    double_gate = bool(flags & int(OpFlag.BOLTZGEN_DOUBLE_GATE))
    qk_norm = bool(flags & int(OpFlag.DIFF_QK_NORM))
    post_lnorm = bool(flags & int(OpFlag.DIFF_POST_LNORM))
    swiglu_swap_ab = bool(flags & int(OpFlag.DIFF_SWIGLU_SWAP_AB))
    is_rms = int(norm_kind) == int(NormKind.RMS)
    seq_len = int(a.shape[-2])
    c_s_cond_eff = int(c_s_cond) if int(c_s_cond) > 0 else int(s_cond.shape[-1])
    if int(s_cond.shape[-1]) != c_s_cond_eff:
        raise ValueError(
            f"s_cond last dim mismatch: expected {c_s_cond_eff}, got {int(s_cond.shape[-1])}"
        )
    eff_seq_mask, _ = _resolve_ref_masks(
        seq_mask,
        None,
        op_flags=flags,
        seq_len=seq_len,
        lead_shape=a.shape[:-2],
        dtype=a.dtype,
        device=a.device,
    )
    if scond_bcast:
        if s_cond.ndim == 2:
            if tuple(s_cond.shape) != (seq_len, c_s_cond_eff):
                raise ValueError(
                    f"Broadcast s_cond must have shape ({seq_len}, {c_s_cond_eff}), got {tuple(s_cond.shape)}"
                )
            sf = s_cond.unsqueeze(0).expand(int(a.shape[0]), -1, -1).float()
        elif s_cond.ndim == 3 and int(s_cond.shape[0]) == 1 and tuple(s_cond.shape[1:]) == (seq_len, c_s_cond_eff):
            sf = s_cond.expand(int(a.shape[0]), -1, -1).float()
        else:
            raise ValueError(
                f"Broadcast s_cond must have shape ({seq_len}, {c_s_cond_eff}) or (1, {seq_len}, {c_s_cond_eff}), "
                f"got {tuple(s_cond.shape)}"
            )
    else:
        if s_cond.ndim == 2 and tuple(s_cond.shape) == (seq_len, c_s_cond_eff) and int(a.shape[0]) == 1:
            sf = s_cond.unsqueeze(0).float()
        elif s_cond.ndim == 3 and int(s_cond.shape[0]) == int(a.shape[0]) and tuple(s_cond.shape[1:]) == (seq_len, c_s_cond_eff):
            sf = s_cond.float()
        elif s_cond.ndim == 3 and int(s_cond.shape[0]) == 1 and tuple(s_cond.shape[1:]) == (seq_len, c_s_cond_eff):
            sf = s_cond.expand(int(a.shape[0]), -1, -1).float()
        else:
            raise ValueError(
                f"s_cond shape {tuple(s_cond.shape)} incompatible with a shape {tuple(a.shape)} "
                f"and c_s_cond={c_s_cond_eff}"
            )
    if precomp_e4m3:
        if not precomp_bias:
            raise ValueError("DIFF_PRECOMP_E4M3_BIAS requires SINGLE_PRECOMPUTED_BIAS")
        if pair_bias_scales is None or pair_bias_scales.numel() == 0:
            raise ValueError("DIFF_PRECOMP_E4M3_BIAS requires non-empty pair_bias_scales")
        if z_bias.dtype == torch.uint8:
            bias_vals = z_bias.view(torch.float8_e4m3fn).float()
        elif z_bias.dtype == torch.float8_e4m3fn:
            bias_vals = z_bias.float()
        else:
            raise ValueError(
                f"DIFF_PRECOMP_E4M3_BIAS expects uint8 or float8_e4m3fn pair_bias, got {z_bias.dtype}"
            )
        if z_bias.ndim == 3:
            eff_bias_all = bias_vals * pair_bias_scales.float().view(int(h_s), 1, 1)
        elif z_bias.ndim == 4:
            eff_bias_all = bias_vals * pair_bias_scales.float().view(int(n_blocks), int(h_s), 1, 1)
        else:
            raise ValueError(
                f"E4M3 pair_bias must be 3D or 4D, got shape {tuple(z_bias.shape)}"
            )
    else:
        eff_bias_all = z_bias
    per_block_bias = (
        precomp_bias
        and eff_bias_all.ndim == 4
        and int(eff_bias_all.shape[0]) == int(n_blocks)
        and int(eff_bias_all.shape[1]) == int(h_s)
        and int(eff_bias_all.shape[2]) == seq_len
        and int(eff_bias_all.shape[3]) == seq_len
    )
    af = a.float()
    for i in range(int(n_blocks)):
        p = f"b{i}"
        blk_bias = eff_bias_all[i] if per_block_bias else eff_bias_all
        af = af + _apb_ref(
            af, blk_bias, eff_seq_mask, weights, f"{p}.apb",
            h_s=h_s, d_s=d_s, eps=eps_norm, has_offset=False,
            attn_mask_bias=attn_mask_bias, precomputed_bias=precomp_bias,
            use_adaln=True, s_cond=sf, qk_norm=qk_norm, is_rms=is_rms,
        )
        t_in = _adaln_ref(af, sf, weights, f"{p}.ct.adaln", eps=eps_norm, is_rms=is_rms)
        t_out = _diff_cond_trans_ffn_ref(
            t_in, weights, f"{p}.ct", double_gate=double_gate, swiglu_swap_ab=swiglu_swap_ab
        )
        t_og = torch.sigmoid(_linear_f32(sf, weights[f"{p}.ct.og.w"], weights.get(f"{p}.ct.og.b")))
        af = af + t_out * t_og
        if post_lnorm:
            pl_w = weights.get(f"{p}.ct.post_ln.w")
            pl_b = weights.get(f"{p}.ct.post_ln.b")
            if pl_w is not None:
                af = _norm_f32(af, pl_w, pl_b, eps=eps_norm, has_offset=(pl_b is not None), is_rms=is_rms)
    return af.to(dtype=a.dtype)


# ---------------------------------------------------------------------------
# Deterministic tape-size helper (shared between fake meta & impl)
# ---------------------------------------------------------------------------


def _alloc_aligned_cuda_u8(nbytes: int, device: torch.device) -> torch.Tensor:
    if nbytes <= 0:
        return torch.empty((0,), dtype=torch.uint8, device=device)
    buf = torch.empty((int(nbytes),), dtype=torch.uint8, device=device)
    ptr = int(buf.data_ptr())
    if ptr % SLAB_ALIGNMENT_BYTES == 0:
        return buf
    padded = torch.empty((int(nbytes) + SLAB_ALIGNMENT_BYTES,), dtype=torch.uint8, device=device)
    rem = int(padded.data_ptr()) % SLAB_ALIGNMENT_BYTES
    off = 0 if rem == 0 else SLAB_ALIGNMENT_BYTES - rem
    return padded.narrow(0, off, int(nbytes))


_TRIMUL_KEY_MAP: dict[str, str] = {
    "ln_in.w": "ln_in_scale",
    "ln_in.b": "ln_in_offset",
    "ln_out.w": "ln_out_scale",
    "ln_out.b": "ln_out_offset",
    "pa.w": "left_p_w",
    "ga.w": "left_g_w",
    "pb.w": "right_p_w",
    "gb.w": "right_g_w",
    "pa.b": "left_p_b",
    "ga.b": "left_g_b",
    "pb.b": "right_p_b",
    "gb.b": "right_g_b",
    "o.w": "out_p_w",
    "go.w": "out_g_w",
    "o.b": "out_p_b",
    "go.b": "out_g_b",
}
_TRIATTN_KEY_MAP: dict[str, str] = {
    "ln.w": "ln_scale",
    "ln.b": "ln_offset",
    "q.w": "q_w",
    "k.w": "k_w",
    "v.w": "v_w",
    "g.w": "g_w",
    "b.w": "b_w",
    "o.w": "o_w",
    "g.b": "g_b",
    "o.b": "o_b",
}
_TRANS_KEY_MAP: dict[str, str] = {
    "ln.w": "ln_scale",
    "ln.b": "ln_offset",
    "a.w": "w_a",
    "b.w": "w_b",
    "o.w": "w_out",
    "swish.w": "w_swish",
    "ab.w": "w_ab",
    "ba.w": "w_ba",
    "w_swish.w": "w_swish",
    "w_ab.w": "w_ab",
    "w_ba.w": "w_ba",
    "post_ln.w": "post_ln_scale",
    "post_ln.b": "post_ln_offset",
    "w1.w": "w_1",
    "w1.b": "b_1",
    "w2.w": "w_2",
    "w2.b": "b_2",
    "adaln.ln_s.w": "adaln_s_ln_scale",
    "adaln.gamma.w": "adaln_gamma_w",
    "adaln.gamma.b": "adaln_gamma_b",
    "adaln.beta.w": "adaln_beta_w",
    "og.w": "og_w",
    "og.b": "og_b",
}
_SINGLE_APB_KEY_MAP: dict[str, str] = {
    "ln_s.w": "ln_s_scale",
    "ln_s.b": "ln_s_offset",
    "ln_z.w": "ln_z_scale",
    "ln_z.b": "ln_z_offset",
    "z.w": "z_proj_w",
    "q.w": "q_w",
    "q.b": "q_b",
    "k.w": "k_w",
    "v.w": "v_w",
    "g.w": "g_w",
    "g.b": "g_b",
    "o.w": "o_w",
    "o.b": "o_b",
    "q_norm.w": "q_norm_scale",
    "q_norm.b": "q_norm_offset",
    "k_norm.w": "k_norm_scale",
    "k_norm.b": "k_norm_offset",
    "adaln.ln_s.w": "adaln_s_ln_scale",
    "adaln.gamma.w": "adaln_gamma_w",
    "adaln.gamma.b": "adaln_gamma_b",
    "adaln.beta.w": "adaln_beta_w",
    "adaln_kv.ln_s.w": "kv_adaln_s_ln_s",
    "adaln_kv.gamma.w": "kv_adaln_g_w",
    "adaln_kv.gamma.b": "kv_adaln_g_b",
    "adaln_kv.beta.w": "kv_adaln_b_w",
    "og.w": "og_w",
    "og.b": "og_b",
}
_KV_ADALN_KEY_MAP: dict[str, str] = {
    "s_ln_s": "s_ln_s",
    "ln_s_scale": "ln_s_scale",
    "ln_s.w": "s_ln_s",
    "g_w": "g_w",
    "gamma_w": "gamma_w",
    "gamma.w": "g_w",
    "g_b": "g_b",
    "gamma_b": "gamma_b",
    "gamma.b": "g_b",
    "b_w": "b_w",
    "beta_w": "beta_w",
    "beta.w": "b_w",
}
_SWA_MOD_KEY_MAP: dict[str, str] = {
    "w": "w",
    "b": "b",
}
_MSA_OPM_KEY_MAP: dict[str, str] = {
    "ln.w": "ln_scale",
    "ln.b": "ln_offset",
    "a.w": "left_w",
    "b.w": "right_w",
    "a.b": "left_b",
    "b.b": "right_b",
    "o.w": "out_w",
    "o.b": "out_b",
}
_MSA_PWA_KEY_MAP: dict[str, str] = {
    "ln_m.w": "ln_m_scale",
    "ln_m.b": "ln_m_offset",
    "ln_z.w": "ln_z_scale",
    "ln_z.b": "ln_z_offset",
    "b.w": "z_proj_w",
    "v.w": "v_w",
    "g.w": "g_w",
    "o.w": "o_w",
    "o.b": "o_b",
}

_SUBLAYER_SPECS: tuple[tuple[tuple[str, ...], str, dict[str, str]], ...] = (
    (("tm_out",), "tm_out", _TRIMUL_KEY_MAP),
    (("tm_in",), "tm_in", _TRIMUL_KEY_MAP),
    (("ta_start",), "ta_start", _TRIATTN_KEY_MAP),
    (("ta_end",), "ta_end", _TRIATTN_KEY_MAP),
    (("tz", "pt", "pair_trans"), "pair_trans", _TRANS_KEY_MAP),
    (("apb", "single_apb"), "single_apb", _SINGLE_APB_KEY_MAP),
    (("kv_adaln", "adaln_kv"), "kv_adaln", _KV_ADALN_KEY_MAP),
    (("swa_mod",), "swa_mod", _SWA_MOD_KEY_MAP),
    (("ts", "st", "ct", "single_trans"), "single_trans", _TRANS_KEY_MAP),
    (("opm", "msa_opm"), "msa_opm", _MSA_OPM_KEY_MAP),
    (("pwa", "msa_pwa"), "msa_pwa", _MSA_PWA_KEY_MAP),
    (("tm", "mt", "msa_trans"), "msa_trans", _TRANS_KEY_MAP),
)


_BF16_EXACT_FIELDS: frozenset[str] = frozenset(
    {"w", "w_a", "w_b", "w_out", "w_swish", "w_ab", "w_ba", "w_1", "w_2"}
)


def _cast_pack_tensor(
    t: torch.Tensor,
    dst_field: str,
    device: torch.device,
    *,
    fp32_weights: bool = False,
) -> torch.Tensor:
    is_weight = dst_field.endswith("_w") or dst_field in _BF16_EXACT_FIELDS
    dtype = (torch.float32 if fp32_weights else torch.bfloat16) if is_weight else torch.float32
    return t.detach().to(device=device, dtype=dtype).contiguous()


def _map_block_to_pf_pack_dict(
    weights_dict: Mapping[str, torch.Tensor],
    blk_idx: int,
    *,
    device: torch.device,
    op_flags: int,
    c_z: int,
    c_z_mid: int,
    c_s: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    c_opm: int,
) -> dict[str, torch.Tensor]:
    prefix = f"b{blk_idx}."
    out: dict[str, torch.Tensor] = {}
    flags = int(op_flags)
    single_seq_fp32 = bool(flags & int(OpFlag.SINGLE_SEQ_FP32))
    single_trans_fp32 = single_seq_fp32 or bool(flags & int(OpFlag.SINGLE_TRANS_FP32))
    for src_subs, dst_sub, key_map in _SUBLAYER_SPECS:
        valid_dst = set(key_map.values())
        if dst_sub in ("tm_out", "tm_in"):
            valid_dst.update(("fused_p_w", "fused_g_w"))
        fp32_sub = (dst_sub == "single_apb" and single_seq_fp32) or (
            dst_sub == "single_trans" and single_trans_fp32
        )
        for src_sub in src_subs:
            sub_prefix = f"{prefix}{src_sub}."
            for k, t in weights_dict.items():
                if not k.startswith(sub_prefix):
                    continue
                tail = k[len(sub_prefix) :]
                dst_field = key_map.get(tail)
                if dst_field is None and tail in valid_dst:
                    dst_field = tail
                if dst_field is not None:
                    dst_key = f"{dst_sub}.{dst_field}"
                    if dst_key not in out:
                        out[dst_key] = _cast_pack_tensor(
                            t, dst_field, device, fp32_weights=fp32_sub
                        )

    def _ensure_zero_f32(key: str, size: int) -> None:
        if key not in out and size > 0:
            out[key] = torch.zeros((size,), dtype=torch.float32, device=device)
    if (flags & int(OpFlag.TRIMUL_HAS_BIAS)) and not (flags & int(OpFlag.SKIP_TRIMUL)):
        for sub in ("tm_out", "tm_in"):
            if f"{sub}.out_p_w" in out:
                for bf in ("left_p_b", "left_g_b", "right_p_b", "right_g_b"):
                    _ensure_zero_f32(f"{sub}.{bf}", c_z_mid)
                for bf in ("out_p_b", "out_g_b"):
                    _ensure_zero_f32(f"{sub}.{bf}", c_z)
    if (flags & int(OpFlag.TRIATTN_HAS_BIAS)) and not (flags & int(OpFlag.SKIP_TRIATTN)):
        for sub in ("ta_start", "ta_end"):
            if f"{sub}.o_w" in out:
                _ensure_zero_f32(f"{sub}.g_b", h_tri * d_tri)
                _ensure_zero_f32(f"{sub}.o_b", c_z)
    if flags & int(OpFlag.SINGLE_Q_BIAS):
        if "single_apb.q_w" in out:
            _ensure_zero_f32("single_apb.q_b", h_s * d_s)
    if flags & int(OpFlag.SINGLE_GO_BIAS):
        if "single_apb.o_w" in out:
            _ensure_zero_f32("single_apb.g_b", h_s * d_s)
            _ensure_zero_f32("single_apb.o_b", c_s)
    if flags & int(OpFlag.OPM_HAS_LR_BIAS):
        if "msa_opm.left_w" in out:
            _ensure_zero_f32("msa_opm.left_b", c_opm)
            _ensure_zero_f32("msa_opm.right_b", c_opm)
    if flags & int(OpFlag.OPM_HAS_OUT_BIAS):
        if "msa_opm.out_w" in out:
            _ensure_zero_f32("msa_opm.out_b", c_z)
    if (flags & int(OpFlag.ATOM_SWA_ROPE)) and "single_apb.q_w" in out and "single_apb.g_w" not in out:
        hd = int(h_s) * int(d_s)
        if hd > 0 and int(c_s) > 0:
            out["single_apb.g_w"] = torch.zeros((hd, int(c_s)), dtype=torch.bfloat16, device=device)
    return out


def pack_pairformer_slab(
    weights_dict: Mapping[str, torch.Tensor],
    *,
    device: torch.device | str,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z: int,
    c_z_mid: int,
    c_s: int,
    c_m: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    h_m: int,
    d_m: int,
    trans_factor: int,
    eps_norm: float = 1e-5,
    norm_has_offset: bool = True,
    arch_id: int = 0,
    b_samples: int = 1,
    seq_len_hint: int = 8,
    n_msa_hint: int = 0,
    c_opm: int = 32,
    opm_eps: float = 1e-3,
    attn_mask_bias: float = -1e6,
    c_s_cond: int = 0,
    norm_kind: int = 0,
    single_trans_hidden: int = 0,
) -> torch.Tensor:
    """Pack block weights into a native CUDA C-ABI v2.1 slab (or CPU ref slab fallback)."""
    dev = torch.device(device)
    if int(c_m) > 0 and int(model_kind) != int(ModelKind.MSA_PAIRFORMER):
        raise ValueError(
            f"c_m={int(c_m)} > 0 is only valid for ModelKind.MSA_PAIRFORMER ({int(ModelKind.MSA_PAIRFORMER)}), "
            f"got model_kind={int(model_kind)}"
        )
    eff_c_cond = int(c_s_cond) if (int(c_s_cond) > 0 and int(c_s_cond) != int(c_s)) else 0
    _ = norm_kind  # Passed explicitly to CUDA/ref dispatch when NormKind.RMS is used.
    if dev.type == "cuda":
        ext = _load_torch_ext_for_device(dev, allow_build=True)
        if ext is not None and int(ext.afm_torch_has_cuda()) == 1:
            if int(trans_factor) not in (2, 4):
                raise ValueError(f"trans_factor must be 2 or 4 for native CUDA packing, got {trans_factor}")
            if int(model_kind) == int(ModelKind.MSA_PAIRFORMER):
                if int(c_opm) != 32:
                    raise ValueError(f"Native CUDA MSA OPM requires c_opm == 32, got {c_opm}")
            elif int(c_opm) not in (0, 32):
                raise ValueError(f"Unsupported c_opm={c_opm}; expected 0 or 32")
            eff_arch_chk = int(arch_id) if int(arch_id) > 0 else detect_cuda_arch_id(dev)
            if eff_arch_chk is None:
                raise UnsupportedCudaArchError(
                    f"Unsupported or unknown CUDA architecture for device {dev}"
                )
            eff_arch = int(eff_arch_chk)
            eff_n_msa = max(1, int(n_msa_hint)) if int(model_kind) == int(ModelKind.MSA_PAIRFORMER) else 0
            eff_tf = int(trans_factor)
            blk_dicts: list[dict[str, torch.Tensor]] = []
            has_kv_adaln = False
            has_swa_mod = False
            has_swa_mod_b = False
            for i in range(int(n_blocks)):
                blk_dict = _map_block_to_pf_pack_dict(
                    weights_dict,
                    i,
                    device=dev,
                    op_flags=int(op_flags),
                    c_z=int(c_z),
                    c_z_mid=int(c_z_mid),
                    c_s=int(c_s),
                    h_tri=int(h_tri),
                    d_tri=int(d_tri),
                    h_s=int(h_s),
                    d_s=int(d_s),
                    c_opm=int(c_opm),
                )
                for k in blk_dict:
                    if k.startswith("kv_adaln.") or k.startswith("single_apb.kv_adaln_"):
                        has_kv_adaln = True
                    elif k == "swa_mod.w" or k == "single_apb.swa_mod_w":
                        has_swa_mod = True
                    elif k == "swa_mod.b" or k == "single_apb.swa_mod_b":
                        has_swa_mod = True
                        has_swa_mod_b = True
                blk_dicts.append(blk_dict)
            pt_h = int(c_z) * eff_tf if int(c_z) > 0 else 0
            st_h = int(single_trans_hidden) if int(single_trans_hidden) > 0 else (int(c_s) * eff_tf if int(c_s) > 0 else 0)
            if int(single_trans_hidden) <= 0 and int(c_s) > 0 and blk_dicts:
                for st_key in ("single_trans.w_a", "single_trans.w_1"):
                    st_t = blk_dicts[0].get(st_key)
                    if isinstance(st_t, torch.Tensor) and st_t.ndim == 2 and st_t.shape[1] == int(c_s):
                        inferred_h = int(st_t.shape[0])
                        if inferred_h in (2 * int(c_s), 4 * int(c_s)):
                            st_h = inferred_h
                            break
            mt_h = int(c_m) * eff_tf if int(c_m) > 0 else 0
            sizes = ext.afm_torch_query_sizes(
                int(model_kind),
                int(op_flags),
                max(1, int(seq_len_hint)),
                eff_n_msa,
                int(n_blocks),
                int(c_z),
                int(c_z_mid),
                int(c_s),
                int(c_m),
                eff_c_cond,
                int(c_opm),
                int(h_tri),
                int(d_tri),
                int(h_s),
                int(d_s),
                int(h_m),
                int(d_m),
                pt_h,
                st_h,
                mt_h,
                float(eps_norm),
                float(attn_mask_bias),
                float(opm_eps),
                bool(norm_has_offset),
                False,
                b_samples=int(b_samples),
                arch_id=eff_arch,
                trans_factor=eff_tf,
            )
            slab_bytes = int(sizes[1])
            if has_kv_adaln or has_swa_mod:
                cs_i = int(c_s)
                cc_i = eff_c_cond if eff_c_cond > 0 else cs_i
                extra_blk = 0
                kv_in_query = bool(
                    int(model_kind) == int(ModelKind.DIFFUSION)
                    and not (int(op_flags) & int(OpFlag.ATOM_SWA_ROPE))
                    and (int(c_z) == 0 or (int(op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS)))
                    and (int(op_flags) & int(OpFlag.SINGLE_ADALN))
                    and (int(op_flags) & int(OpFlag.TRANS_SWIGLU))
                    and (int(op_flags) & (int(OpFlag.ATOM_KV_CHAINED) | int(OpFlag.ATOM_KV_PARALLEL)))
                )
                if has_kv_adaln and not kv_in_query:
                    extra_blk += (
                        _align256(cc_i * 4)
                        + _align256(cs_i * cc_i * 2)
                        + _align256(cs_i * 4)
                        + _align256(cs_i * cc_i * 2)
                    )
                if has_swa_mod:
                    extra_blk += _align256(6 * cs_i * cc_i * 2)
                    if has_swa_mod_b:
                        extra_blk += _align256(6 * cs_i * 4)
                slab_bytes = _align256(slab_bytes + int(n_blocks) * extra_blk)
            slab = _alloc_aligned_cuda_u8(slab_bytes, dev)
            for i, blk_dict in enumerate(blk_dicts):
                ext.afm_torch_pack_block_weights(
                    blk_dict,
                    slab,
                    i,
                    int(model_kind),
                    int(op_flags),
                    max(1, int(seq_len_hint)),
                    eff_n_msa,
                    int(n_blocks),
                    int(c_z),
                    int(c_z_mid),
                    int(c_s),
                    int(c_m),
                    eff_c_cond,
                    int(c_opm),
                    int(h_tri),
                    int(d_tri),
                    int(h_s),
                    int(d_s),
                    int(h_m),
                    int(d_m),
                    pt_h,
                    st_h,
                    mt_h,
                    float(eps_norm),
                    float(attn_mask_bias),
                    float(opm_eps),
                    bool(norm_has_offset),
                    b_samples=int(b_samples),
                    arch_id=eff_arch,
                    trans_factor=eff_tf,
                )
            return slab

    _reject_mps_ref_slab(dev)
    return pack_ref_slab(
        weights_dict,
        model_kind=int(model_kind),
        op_flags=int(op_flags),
        n_blocks=int(n_blocks),
        device=dev,
    )


def _align256(n: int) -> int:
    return (int(n) + (SLAB_ALIGNMENT_BYTES - 1)) & ~(SLAB_ALIGNMENT_BYTES - 1)


def _query_tape_bytes_meta(save_for_bwd: bool, n_blocks: int, is_cuda: bool) -> int:
    # MSA and Diffusion forward paths do not emit native CUDA backward tapes yet.
    if not save_for_bwd or is_cuda:
        return 0
    return _REF_TAPE_HEADER_BYTES * max(1, int(n_blocks))


def _pf_chk_alloc(cur: int, nbytes: int) -> int:
    if nbytes <= 0:
        return cur
    return _align256(_align256(cur) + int(nbytes))


def _query_pf_bwd_tape_bytes_meta(
    z: torch.Tensor,
    s: torch.Tensor | None,
    op_flags: int,
    n_blocks: int,
    save_for_bwd: bool,
    *,
    c_z_mid: int = 0,
    h_tri: int = 0,
    d_tri: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    vram_budget_bytes: int = 0,
    model_kind: int = 0,
    arch_id: int | None = None,
) -> int:
    """Exact graded T0/T1A/T1B/T2 tape bytes matching ``pf_bwd_plan_tape_from_cfg``."""
    if not save_for_bwd:
        return 0
    nb = max(1, int(n_blocks))
    if not z.is_cuda:
        return _REF_TAPE_HEADER_BYTES * nb
    seq_len = int(z.shape[-3])
    c_z = int(z.shape[-1])
    flags_i = int(op_flags)
    if not _is_native_pf_bwd_supported(
        model_kind=model_kind,
        op_flags=flags_i,
        c_z=c_z,
        h_tri=h_tri,
        d_tri=d_tri,
    ):
        return 0
    is_diff = int(model_kind) == int(ModelKind.DIFFUSION)
    has_tm = (not is_diff) and c_z > 0 and not bool(flags_i & int(OpFlag.SKIP_TRIMUL))
    has_ta = (not is_diff) and c_z > 0 and not bool(flags_i & int(OpFlag.SKIP_TRIATTN))
    l2 = seq_len * seq_len
    z_bytes = l2 * c_z * 2
    c_mid_eff = int(c_z_mid) if int(c_z_mid) > 0 else c_z
    tm_cll_bytes = (l2 * c_mid_eff * 2) if has_tm else 0
    has_single = bool(flags_i & int(OpFlag.SINGLE_APB)) and s is not None and s.numel() > 0
    c_s = int(s.shape[-1]) if has_single else 0
    want_s = has_single and c_s > 0
    s_bytes = (seq_len * c_s * 2) if want_s else 0
    apb_lse_bytes = (int(h_s) * seq_len * 4) if (want_s and int(h_s) > 0) else 0
    apb_o_bytes = (seq_len * int(h_s) * int(d_s) * 2) if (want_s and int(h_s) > 0 and int(d_s) > 0) else 0
    apb_bias_bytes = (int(h_s) * l2 * 2) if (want_s and int(h_s) > 0) else 0
    # Mirror default 5-arg pf_bwd_plan_tape_from_cfg flags:
    # save_ta_olse=False, save_apb_olse=True, save_apb_bias=True,
    # save_tm_tcll=!bwd_cfg_uses_v1_skip_tcll(cfg).
    v1_geom = (
        has_tm
        and has_ta
        and c_z == 128
        and c_mid_eff == 128
        and int(h_tri) == 4
        and int(d_tri) == 32
        and not bool(
            flags_i
            & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE | OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)
        )
    )
    if v1_geom:
        if arch_id == 90:
            v1_skip_tcll = 128 <= seq_len <= 512 and (seq_len & 7) == 0
        elif arch_id in (80, 86, 89, 120):
            v1_skip_tcll = seq_len >= 64 and (seq_len <= 1920 or (seq_len & 7) == 0)
        else:
            v1_skip_tcll = seq_len >= 64 and (seq_len <= 1920 or (seq_len & 7) == 0)
    else:
        v1_skip_tcll = False
    save_tm_tcll = not v1_skip_tcll

    def _blk_bytes(inc_t1a: bool, inc_t1b: bool, inc_t2: bool) -> int:
        cur = 0
        cur = _pf_chk_alloc(cur, z_bytes)
        if want_s:
            cur = _pf_chk_alloc(cur, s_bytes)
        s_post_saved = False
        if inc_t1a and want_s:
            if apb_o_bytes > 0:
                cur = _pf_chk_alloc(cur, apb_o_bytes)
            if apb_lse_bytes > 0:
                cur = _pf_chk_alloc(cur, apb_lse_bytes)
            if apb_bias_bytes > 0:
                cur = _pf_chk_alloc(cur, apb_bias_bytes)
            cur = _pf_chk_alloc(cur, s_bytes)
            s_post_saved = True
        if inc_t1b and has_tm and save_tm_tcll:
            cur = _pf_chk_alloc(cur, tm_cll_bytes)
            cur = _pf_chk_alloc(cur, tm_cll_bytes)
        if inc_t2:
            if has_tm:
                cur = _pf_chk_alloc(cur, z_bytes)
                cur = _pf_chk_alloc(cur, z_bytes)
            if has_ta:
                cur = _pf_chk_alloc(cur, z_bytes)
                cur = _pf_chk_alloc(cur, z_bytes)
            if want_s and not s_post_saved:
                cur = _pf_chk_alloc(cur, s_bytes)
        return _align256(cur)

    bsz = int(z.shape[0]) if (len(z.shape) == 4 and int(z.shape[0]) > 1) else 1
    t0_blk = _blk_bytes(False, False, False)
    t0_total = _align256(nb * t0_blk)
    raw_budget = int(vram_budget_bytes)
    budget = (raw_budget // bsz) if (bsz > 1 and raw_budget > 0) else raw_budget
    if budget <= 0 or budget < t0_total:
        lane_tape = t0_total
    else:
        sample_t1a = _blk_bytes(True, False, False)
        sample_t1b = _blk_bytes(False, True, False)
        sample_full = _blk_bytes(True, True, True)
        t1a_extra = max(0, sample_t1a - t0_blk)
        t1b_extra = max(0, sample_t1b - t0_blk)
        rem = budget - t0_total
        global_t1a = False
        global_t1b = False
        if t1a_extra > 0 and rem >= t1a_extra * nb:
            global_t1a = True
            rem -= t1a_extra * nb
        if t1b_extra > 0 and rem >= t1b_extra * nb:
            global_t1b = True
            rem -= t1b_extra * nb
        sample_base = _blk_bytes(global_t1a, global_t1b, False)
        t2_extra = max(0, sample_full - sample_base)
        k_full = min(nb, rem // t2_extra) if t2_extra > 0 else 0
        lane_tape = _align256((nb - k_full) * sample_base + k_full * sample_full)
    if bsz <= 1:
        return lane_tape
    return bsz * _align256(lane_tape)


def _query_esmc_tape_bytes_meta(
    x: torch.Tensor,
    n_layers: int,
    n_heads: int,
    save_for_bwd: bool,
    ff_hidden: int = 0,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
) -> int:
    """Exact ESMC boundary/resident tape bytes matching ``esmc_compute_layout``."""
    if not save_for_bwd:
        return 0
    nl = max(1, int(n_layers))
    if not x.is_cuda:
        return _REF_TAPE_HEADER_BYTES * nl
    bsz, seq_len, d_model = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    tokens = bsz * seq_len
    lse_layer = _align256(tokens * int(n_heads) * 4)
    rstd_layer = _align256(tokens * 4)
    x_t0 = _align256(tokens * d_model * 4)
    t0_bytes = _align256(_align256(nl * x_t0) + _align256(nl * lse_layer))
    want_res = bool(int(op_flags) & int(EsmcFlag.TAPE_RESIDENT))
    want_auto = bool(int(op_flags) & int(EsmcFlag.TAPE_AUTO))
    if (want_res or want_auto) and int(ff_hidden) > 0:
        is_gelu = bool(int(op_flags) & int(EsmcFlag.ACT_GELU))
        ff_mul = 1 if is_gelu else 2
        t1_bytes = _align256(
            _align256(nl * _align256(tokens * d_model * 2)) * 2
            + _align256(nl * _align256(tokens * 3 * d_model * 2))
            + _align256(nl * _align256(tokens * d_model * 2))
            + _align256(nl * _align256(tokens * ff_mul * int(ff_hidden) * 2))
            + _align256(nl * lse_layer)
            + _align256(nl * rstd_layer) * 2
        )
        if want_res:
            return t1_bytes
        budget = int(vram_budget_bytes) if int(vram_budget_bytes) > 0 else (3 << 30)
        if t1_bytes <= budget:
            return t1_bytes
    return t0_bytes


def _detect_arch_id_for_device(dev: Any) -> int | None:
    try:
        return detect_cuda_arch_id(dev)
    except TypeError:
        return detect_cuda_arch_id()


def _detect_arch_tag_for_device(dev: Any) -> str | None:
    try:
        return detect_cuda_arch_tag(dev)
    except TypeError:
        return detect_cuda_arch_tag()


def query_pairformer_sizes(
    z: torch.Tensor,
    *,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    c_s: int = 0,
    c_m: int = 0,
    c_opm: int = 0,
    h_tri: int = 0,
    d_tri: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    h_m: int = 0,
    d_m: int = 0,
    pair_trans_hidden: int = 0,
    single_trans_hidden: int = 0,
    msa_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e6,
    opm_eps: float = 1e-3,
    norm_has_offset: bool = True,
    save_for_bwd: bool = False,
    b_samples: int = 1,
    n_msa: int = 0,
    arch_id: int = 0,
    trans_factor: int = 0,
    vram_budget_bytes: int = 0,
) -> dict[str, int] | None:
    """Query native C-ABI Pairformer buffer sizes via ``afm_torch_query_sizes``."""
    ext = _maybe_cuda_ext(z)
    query_fn = getattr(ext, "afm_torch_query_sizes", None) if ext is not None else None
    if not callable(query_fn):
        return None
    eff_arch = int(arch_id) if int(arch_id) > 0 else int(_detect_arch_id_for_device(z.device) or 0)
    if eff_arch <= 0:
        return None
    seq_len = max(1, int(z.shape[-2]))
    c_z = max(1, int(z.shape[-1]))
    eff_tf = int(trans_factor)
    pt_h = int(pair_trans_hidden) if int(pair_trans_hidden) > 0 else (c_z * eff_tf if eff_tf > 0 else 0)
    st_h = int(single_trans_hidden) if int(single_trans_hidden) > 0 else (int(c_s) * eff_tf if int(c_s) > 0 and eff_tf > 0 else 0)
    mt_h = int(msa_trans_hidden) if int(msa_trans_hidden) > 0 else (int(c_m) * eff_tf if int(c_m) > 0 and eff_tf > 0 else 0)
    z_batch = int(z.shape[0]) if len(z.shape) == 4 else 1
    eff_b = int(b_samples) if int(b_samples) > 1 else z_batch
    is_batched_pf = (
        eff_b > 1
        and int(model_kind) not in (int(ModelKind.DIFFUSION), int(ModelKind.MSA_PAIRFORMER))
    )
    query_b = 1 if is_batched_pf else int(b_samples)
    query_budget = (
        (int(vram_budget_bytes) // eff_b)
        if (is_batched_pf and int(vram_budget_bytes) > 0)
        else int(vram_budget_bytes)
    )
    raw = query_fn(
        int(model_kind),
        int(op_flags),
        seq_len,
        int(n_msa),
        int(n_blocks),
        c_z,
        int(c_z_mid),
        int(c_s),
        int(c_m),
        0,
        int(c_opm),
        int(h_tri),
        int(d_tri),
        int(h_s),
        int(d_s),
        int(h_m),
        int(d_m),
        pt_h,
        st_h,
        mt_h,
        float(eps_norm),
        float(attn_mask_bias),
        float(opm_eps),
        bool(norm_has_offset),
        bool(save_for_bwd),
        query_b,
        eff_arch,
        eff_tf,
        query_budget,
    )
    lane_tape = int(raw[3])
    total_tape = (
        eff_b * _align256(lane_tape)
        if (is_batched_pf and lane_tape > 0)
        else lane_tape
    )
    return {
        "block_stride_bytes": int(raw[0]),
        "slab_bytes": int(raw[1]),
        "fwd_scratch_bytes": int(raw[2]),
        "bwd_tape_bytes": total_tape,
        "cublas_ws_bytes": int(raw[4]),
        "align_bytes": int(raw[5]),
    }


def _maybe_cuda_ext(t: torch.Tensor) -> Any | None:
    if not t.is_cuda:
        return None
    arch_tag = _detect_arch_tag_for_device(t.device)
    if arch_tag is None:
        return None
    ext = load_torch_ext(arch_tag=arch_tag, allow_build=False)
    if ext is not None and int(ext.afm_torch_has_cuda()) == 1:
        return ext
    return None


# ---------------------------------------------------------------------------
# Single registration authority: torch.library.custom_op + register_fake + register_autograd
# ---------------------------------------------------------------------------


@torch.library.custom_op(
    "ariax_formers::pairformer_fwd",
    mutates_args=(),
    schema=(
        "(Tensor s, Tensor z, Tensor seq_mask, Tensor pair_mask, Tensor weight_slab, Tensor cublas_ws, "
        "int model_kind, int op_flags, int n_blocks, int c_z_mid, int h_tri, int d_tri, int h_s, int d_s, "
        "int pair_trans_hidden, int single_trans_hidden, float eps_norm, float attn_mask_bias, "
        "bool norm_has_offset, bool save_for_bwd, int vram_budget_bytes=0, "
        "Tensor? extra_single_attn_bias=None) -> (Tensor, Tensor, Tensor)"
    ),
)
def pairformer_fwd(
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    pair_trans_hidden: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    save_for_bwd: bool,
    vram_budget_bytes: int = 0,
    extra_single_attn_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_mask_flags(op_flags)
    has_extra_sb = extra_single_attn_bias is not None and extra_single_attn_bias.numel() > 0
    ext = _maybe_cuda_ext(z)
    if ext is not None:
        if save_for_bwd and has_extra_sb:
            raise NotImplementedError(
                "Native CUDA pairformer_fwd backward unsupported when extra_single_attn_bias is provided"
            )
        if save_for_bwd and not _is_native_pf_bwd_supported(
            model_kind=model_kind,
            op_flags=op_flags,
            c_z=int(z.shape[-1]),
            h_tri=h_tri,
            d_tri=d_tri,
        ):
            raise NotImplementedError(
                f"Native CUDA pairformer_fwd backward unsupported for model_kind={model_kind}, "
                f"op_flags={int(op_flags)}, c_z={int(z.shape[-1])}, h_tri={h_tri}, d_tri={d_tri}"
            )
        sm_arg, pm_arg = _strip_redundant_masks_for_cuda(seq_mask, pair_mask, op_flags, z.device)
        if has_extra_sb:
            out = ext.afm_torch_pairformer_fwd(
                s, z, sm_arg, pm_arg, weight_slab, cublas_ws,
                model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
                pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias,
                norm_has_offset, save_for_bwd, int(vram_budget_bytes),
                extra_single_attn_bias,
            )
        else:
            out = ext.afm_torch_pairformer_fwd(
                s, z, sm_arg, pm_arg, weight_slab, cublas_ws,
                model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
                pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias,
                norm_has_offset, save_for_bwd, int(vram_budget_bytes),
            )
        _record_native_pf_hit("pairformer_fwd", ext)
        return out
    _reject_mps_ref_slab(z.device)
    if s.numel() > 0:
        _reject_mps_ref_slab(s.device)
    _, weights = unpack_ref_slab(weight_slab, device=z.device)
    s_out, z_out = _run_pairformer_ref(
        s, z, seq_mask, pair_mask, weights,
        op_flags=op_flags, n_blocks=n_blocks, h_tri=h_tri, d_tri=d_tri,
        h_s=h_s, d_s=d_s, eps_norm=eps_norm, attn_mask_bias=attn_mask_bias,
        norm_has_offset=norm_has_offset,
        extra_single_attn_bias=extra_single_attn_bias if has_extra_sb else None,
    )
    tape_bytes = _query_pf_bwd_tape_bytes_meta(
        z, s, op_flags, n_blocks, save_for_bwd,
        c_z_mid=c_z_mid, h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s,
        vram_budget_bytes=vram_budget_bytes, model_kind=model_kind,
    )
    tape = torch.zeros((tape_bytes,), dtype=torch.uint8, device=z.device)
    return s_out, z_out, tape


@torch.library.register_fake("ariax_formers::pairformer_fwd")
def _pairformer_fwd_fake(
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    pair_trans_hidden: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    save_for_bwd: bool,
    vram_budget_bytes: int = 0,
    extra_single_attn_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (seq_mask, pair_mask, weight_slab, cublas_ws, pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias, norm_has_offset, extra_single_attn_bias)
    tape_bytes = _query_pf_bwd_tape_bytes_meta(
        z, s, op_flags, n_blocks, save_for_bwd,
        c_z_mid=c_z_mid, h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s,
        vram_budget_bytes=vram_budget_bytes, model_kind=model_kind,
    )
    s_dtype = torch.float32 if (int(op_flags) & int(OpFlag.SINGLE_SEQ_FP32)) else s.dtype
    return (
        torch.empty(s.shape, dtype=s_dtype, device=s.device),
        torch.empty_like(z),
        torch.empty((tape_bytes,), dtype=torch.uint8, device=z.device),
    )


@torch.library.custom_op(
    "ariax_formers::pair_only_fwd",
    mutates_args=(),
    schema=(
        "(Tensor z, Tensor pair_mask, Tensor weight_slab, Tensor cublas_ws, "
        "int model_kind, int op_flags, int n_blocks, int c_z_mid, int h_tri, int d_tri, "
        "int pair_trans_hidden, float eps_norm, bool norm_has_offset, bool save_for_bwd, "
        "int vram_budget_bytes=0) -> (Tensor, Tensor)"
    ),
)
def pair_only_fwd(
    z: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    pair_trans_hidden: int,
    eps_norm: float,
    norm_has_offset: bool,
    save_for_bwd: bool,
    vram_budget_bytes: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _validate_mask_flags(op_flags)
    ext = _maybe_cuda_ext(z)
    if ext is not None:
        if save_for_bwd and not _is_native_pf_bwd_supported(
            model_kind=model_kind,
            op_flags=int(op_flags) & ~int(OpFlag.SINGLE_APB),
            c_z=int(z.shape[-1]),
            h_tri=h_tri,
            d_tri=d_tri,
        ):
            raise NotImplementedError(
                f"Native CUDA pair_only_fwd backward unsupported for model_kind={model_kind}, "
                f"op_flags={int(op_flags)}, c_z={int(z.shape[-1])}, h_tri={h_tri}, d_tri={d_tri}"
            )
        eff_flags = int(op_flags)
        if (eff_flags & int(OpFlag.MASK_SEPARABLE_PADDED)) and pair_mask is not None and pair_mask.numel() > 0:
            eff_flags &= ~int(OpFlag.MASK_SEPARABLE_PADDED)
        _, pm_arg = _strip_redundant_masks_for_cuda(None, pair_mask, eff_flags, z.device)
        out = ext.afm_torch_pair_only_fwd(
            z, pm_arg, weight_slab, cublas_ws,
            model_kind, eff_flags, n_blocks, c_z_mid, h_tri, d_tri,
            pair_trans_hidden, eps_norm, norm_has_offset, save_for_bwd, int(vram_budget_bytes),
        )
        _record_native_pf_hit("pair_only_fwd", ext)
        return out
    _reject_mps_ref_slab(z.device)
    _, weights = unpack_ref_slab(weight_slab, device=z.device)
    empty_s = torch.empty((0,), dtype=z.dtype, device=z.device)
    empty_sm = torch.empty((0,), dtype=z.dtype, device=z.device)
    _, z_out = _run_pairformer_ref(
        empty_s, z, empty_sm, pair_mask, weights,
        op_flags=int(op_flags) & ~int(OpFlag.SINGLE_APB), n_blocks=n_blocks,
        h_tri=h_tri, d_tri=d_tri, h_s=0, d_s=0,
        eps_norm=eps_norm, attn_mask_bias=-1e9, norm_has_offset=norm_has_offset,
    )
    tape_bytes = _query_pf_bwd_tape_bytes_meta(
        z, None, int(op_flags) & ~int(OpFlag.SINGLE_APB), n_blocks, save_for_bwd,
        c_z_mid=c_z_mid, h_tri=h_tri, d_tri=d_tri,
        vram_budget_bytes=vram_budget_bytes, model_kind=model_kind,
    )
    tape = torch.zeros((tape_bytes,), dtype=torch.uint8, device=z.device)
    return z_out, tape


@torch.library.register_fake("ariax_formers::pair_only_fwd")
def _pair_only_fwd_fake(
    z: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    pair_trans_hidden: int,
    eps_norm: float,
    norm_has_offset: bool,
    save_for_bwd: bool,
    vram_budget_bytes: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _ = (pair_mask, weight_slab, cublas_ws, pair_trans_hidden, eps_norm, norm_has_offset)
    tape_bytes = _query_pf_bwd_tape_bytes_meta(
        z, None, int(op_flags) & ~int(OpFlag.SINGLE_APB), n_blocks, save_for_bwd,
        c_z_mid=c_z_mid, h_tri=h_tri, d_tri=d_tri,
        vram_budget_bytes=vram_budget_bytes, model_kind=model_kind,
    )
    return torch.empty_like(z), torch.empty((tape_bytes,), dtype=torch.uint8, device=z.device)


@torch.library.custom_op(
    "ariax_formers::msa_module_fwd",
    mutates_args=(),
    schema=(
        "(Tensor m, Tensor z, Tensor msa_mask, Tensor pair_mask, Tensor weight_slab, Tensor cublas_ws, "
        "int model_kind, int op_flags, int n_blocks, int c_z_mid, int c_opm, int h_tri, int d_tri, int h_msa, int d_msa, "
        "int pair_trans_hidden, int msa_trans_hidden, float eps_norm, float opm_eps, "
        "bool norm_has_offset, bool save_for_bwd) -> (Tensor, Tensor, Tensor)"
    ),
)
def msa_module_fwd(
    m: torch.Tensor,
    z: torch.Tensor,
    msa_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    c_opm: int,
    h_tri: int,
    d_tri: int,
    h_msa: int,
    d_msa: int,
    pair_trans_hidden: int,
    msa_trans_hidden: int,
    eps_norm: float,
    opm_eps: float,
    norm_has_offset: bool,
    save_for_bwd: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_mask_flags(op_flags)
    ext = _maybe_cuda_ext(z)
    if ext is not None:
        if int(c_opm) != 32:
            raise ValueError(f"Native CUDA MSA OPM requires c_opm == 32, got {c_opm}")
        eff_flags = int(op_flags)
        if (eff_flags & int(OpFlag.MASK_SEPARABLE_PADDED)) and pair_mask is not None and pair_mask.numel() > 0:
            eff_flags &= ~int(OpFlag.MASK_SEPARABLE_PADDED)
        _, pm_arg = _strip_redundant_masks_for_cuda(None, pair_mask, eff_flags, z.device)
        mm_arg = _strip_all_valid_msa_mask_for_cuda(msa_mask, z.device)
        out = ext.afm_torch_msa_module_fwd(
            m, z, mm_arg, pm_arg, weight_slab, cublas_ws,
            model_kind, eff_flags, n_blocks, c_z_mid, c_opm, h_tri, d_tri, h_msa, d_msa,
            pair_trans_hidden, msa_trans_hidden, eps_norm, opm_eps,
            norm_has_offset, save_for_bwd,
        )
        _record_native_pf_hit("msa_module_fwd", ext)
        return out
    _reject_mps_ref_slab(z.device)
    _reject_mps_ref_slab(m.device)
    _, weights = unpack_ref_slab(weight_slab, device=z.device)
    m_out, z_out = _run_msa_module_ref(
        m, z, msa_mask, pair_mask, weights,
        op_flags=op_flags, n_blocks=n_blocks, h_tri=h_tri, d_tri=d_tri,
        h_msa=h_msa, d_msa=d_msa, eps_norm=eps_norm, opm_eps=opm_eps,
        norm_has_offset=norm_has_offset,
    )
    tape_bytes = _query_tape_bytes_meta(save_for_bwd, n_blocks, is_cuda=z.is_cuda)
    tape = torch.zeros((tape_bytes,), dtype=torch.uint8, device=z.device)
    return m_out, z_out, tape


@torch.library.register_fake("ariax_formers::msa_module_fwd")
def _msa_module_fwd_fake(
    m: torch.Tensor,
    z: torch.Tensor,
    msa_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    c_opm: int,
    h_tri: int,
    d_tri: int,
    h_msa: int,
    d_msa: int,
    pair_trans_hidden: int,
    msa_trans_hidden: int,
    eps_norm: float,
    opm_eps: float,
    norm_has_offset: bool,
    save_for_bwd: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (msa_mask, pair_mask, weight_slab, cublas_ws, model_kind, op_flags, c_z_mid, c_opm, h_tri, d_tri, h_msa, d_msa, pair_trans_hidden, msa_trans_hidden, eps_norm, opm_eps, norm_has_offset)
    tape_bytes = _query_tape_bytes_meta(save_for_bwd, n_blocks, is_cuda=z.is_cuda)
    return torch.empty_like(m), torch.empty_like(z), torch.empty((tape_bytes,), dtype=torch.uint8, device=z.device)


@torch.library.custom_op(
    "ariax_formers::diff_transformer_fwd",
    mutates_args=(),
    schema=(
        "(Tensor a, Tensor s_cond, Tensor z_bias, Tensor seq_mask, Tensor weight_slab, Tensor cublas_ws, "
        "int model_kind, int op_flags, int n_blocks, int h_s, int d_s, int single_trans_hidden, "
        "float eps_norm, float attn_mask_bias, bool save_for_bwd, "
        "Tensor? pair_bias_scales=None, int c_s_cond=0, int norm_kind=0) -> (Tensor, Tensor)"
    ),
)
def diff_transformer_fwd(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    z_bias: torch.Tensor,
    seq_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    save_for_bwd: bool,
    pair_bias_scales: Optional[torch.Tensor] = None,
    c_s_cond: int = 0,
    norm_kind: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _validate_mask_flags(op_flags)
    eff_c_s_cond = int(c_s_cond) if int(c_s_cond) > 0 else int(s_cond.shape[-1])
    eff_z_bias = z_bias
    eff_flags = int(op_flags)
    if (eff_flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS)) and eff_z_bias.ndim == 4:
        if int(eff_z_bias.shape[0]) == int(n_blocks):
            eff_flags |= int(OpFlag.SINGLE_PER_BLOCK_BIAS)
        elif int(eff_z_bias.shape[0]) == 1 and int(n_blocks) > 1:
            eff_z_bias = eff_z_bias.squeeze(0)
            eff_flags &= ~int(OpFlag.SINGLE_PER_BLOCK_BIAS)
    ext = _maybe_cuda_ext(a)
    if ext is not None:
        sm_arg, _ = _strip_redundant_masks_for_cuda(seq_mask, None, eff_flags, a.device)
        if int(c_s_cond) == 0 and int(norm_kind) == 0 and eff_c_s_cond == int(a.shape[-1]):
            if pair_bias_scales is None:
                out = ext.afm_torch_diff_transformer_fwd(
                    a, s_cond, eff_z_bias, sm_arg, weight_slab, cublas_ws,
                    model_kind, eff_flags, n_blocks, h_s, d_s, single_trans_hidden,
                    eps_norm, attn_mask_bias, save_for_bwd,
                )
            else:
                out = ext.afm_torch_diff_transformer_fwd(
                    a, s_cond, eff_z_bias, sm_arg, weight_slab, cublas_ws,
                    model_kind, eff_flags, n_blocks, h_s, d_s, single_trans_hidden,
                    eps_norm, attn_mask_bias, save_for_bwd, pair_bias_scales,
                )
        else:
            out = ext.afm_torch_diff_transformer_fwd(
                a, s_cond, eff_z_bias, sm_arg, weight_slab, cublas_ws,
                model_kind, eff_flags, n_blocks, h_s, d_s, single_trans_hidden,
                eps_norm, attn_mask_bias, save_for_bwd, pair_bias_scales,
                eff_c_s_cond, int(norm_kind),
            )
        _record_native_pf_hit("diff_transformer_fwd", ext)
        return out
    _reject_mps_ref_slab(a.device)
    _, weights = unpack_ref_slab(weight_slab, device=a.device)
    a_out = _run_diff_transformer_ref(
        a, s_cond, eff_z_bias, seq_mask, weights,
        op_flags=eff_flags, n_blocks=n_blocks, h_s=h_s, d_s=d_s,
        eps_norm=eps_norm, attn_mask_bias=attn_mask_bias,
        pair_bias_scales=pair_bias_scales,
        c_s_cond=eff_c_s_cond,
        norm_kind=int(norm_kind),
    )
    tape_bytes = _query_tape_bytes_meta(save_for_bwd, n_blocks, is_cuda=a.is_cuda)
    tape = torch.zeros((tape_bytes,), dtype=torch.uint8, device=a.device)
    return a_out, tape


@torch.library.register_fake("ariax_formers::diff_transformer_fwd")
def _diff_transformer_fwd_fake(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    z_bias: torch.Tensor,
    seq_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    save_for_bwd: bool,
    pair_bias_scales: Optional[torch.Tensor] = None,
    c_s_cond: int = 0,
    norm_kind: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _ = (s_cond, z_bias, seq_mask, weight_slab, cublas_ws, model_kind, op_flags, h_s, d_s, single_trans_hidden, eps_norm, attn_mask_bias, pair_bias_scales, c_s_cond, norm_kind)
    tape_bytes = _query_tape_bytes_meta(save_for_bwd, n_blocks, is_cuda=a.is_cuda)
    return torch.empty_like(a), torch.empty((tape_bytes,), dtype=torch.uint8, device=a.device)


def _run_pairformer_bwd_ref(
    ds_out: torch.Tensor,
    dz_out: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    *,
    op_flags: int,
    n_blocks: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    extra_single_attn_bias: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, weights = unpack_ref_slab(weight_slab, device=z.device)
    with torch.enable_grad():
        s_req = s.detach().clone().requires_grad_(True) if s.numel() > 0 else s.detach()
        z_req = z.detach().clone().requires_grad_(True)
        s_out, z_out = _run_pairformer_ref(
            s_req, z_req, seq_mask.detach(), pair_mask.detach(), weights,
            op_flags=op_flags, n_blocks=n_blocks, h_tri=h_tri, d_tri=d_tri,
            h_s=h_s, d_s=d_s, eps_norm=eps_norm, attn_mask_bias=attn_mask_bias,
            norm_has_offset=norm_has_offset,
            extra_single_attn_bias=extra_single_attn_bias.detach() if extra_single_attn_bias is not None and extra_single_attn_bias.numel() > 0 else None,
        )
        outs = []
        grads = []
        inputs = []
        if s.numel() > 0:
            outs.append(s_out)
            grads.append(ds_out.detach())
            inputs.append(s_req)
        outs.append(z_out)
        grads.append(dz_out.detach())
        inputs.append(z_req)
        res = torch.autograd.grad(outs, inputs, grad_outputs=grads, allow_unused=True)
        if s.numel() > 0:
            ds_in = res[0] if res[0] is not None else torch.zeros_like(s)
            dz_in = res[1] if res[1] is not None else torch.zeros_like(z)
        else:
            ds_in = torch.zeros_like(s)
            dz_in = res[0] if res[0] is not None else torch.zeros_like(z)
    return ds_in, dz_in


@torch.library.custom_op(
    "ariax_formers::pairformer_bwd",
    mutates_args=(),
    schema=(
        "(Tensor ds_out, Tensor dz_out, Tensor s, Tensor z, Tensor seq_mask, Tensor pair_mask, "
        "Tensor weight_slab, Tensor cublas_ws, Tensor tape, int model_kind, int op_flags, int n_blocks, "
        "int c_z_mid, int h_tri, int d_tri, int h_s, int d_s, int pair_trans_hidden, int single_trans_hidden, "
        "float eps_norm, float attn_mask_bias, bool norm_has_offset, int vram_budget_bytes=0) -> (Tensor, Tensor)"
    ),
)
def _pairformer_bwd_custom_op(
    ds_out: torch.Tensor,
    dz_out: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    pair_trans_hidden: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    vram_budget_bytes: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _validate_mask_flags(op_flags)
    ext = _maybe_cuda_ext(z)
    if ext is not None:
        if not _is_native_pf_bwd_supported(
            model_kind=model_kind,
            op_flags=op_flags,
            c_z=int(z.shape[-1]),
            h_tri=h_tri,
            d_tri=d_tri,
        ):
            raise NotImplementedError(
                f"Native CUDA pairformer_fwd backward unsupported for model_kind={model_kind}, "
                f"op_flags={int(op_flags)}, c_z={int(z.shape[-1])}, h_tri={h_tri}, d_tri={d_tri}"
            )
        sm_arg, pm_arg = _strip_redundant_masks_for_cuda(seq_mask, pair_mask, op_flags, z.device)
        out = ext.afm_torch_pairformer_bwd(
            ds_out.contiguous(), dz_out.contiguous(), s, z, sm_arg, pm_arg, weight_slab, cublas_ws, tape,
            model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
            pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias, norm_has_offset,
            int(vram_budget_bytes),
        )
        _record_native_pf_hit("pairformer_bwd", ext)
        return out
    raise RuntimeError(
        "Direct torch.ops.ariax_formers.pairformer_bwd requires a loaded CUDA extension; "
        "call ariax_formers.torch.ops.pairformer_bwd(...) for CPU/reference fallback "
        "(PyTorch custom_op excludes Autograd dispatch keys)."
    )


def pairformer_bwd(
    ds_out: torch.Tensor,
    dz_out: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    pair_trans_hidden: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    vram_budget_bytes: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Pairformer backward: CPU/non-native runs outside ``@custom_op`` TLS."""
    _validate_mask_flags(op_flags)
    if _maybe_cuda_ext(z) is not None:
        return torch.ops.ariax_formers.pairformer_bwd(
            ds_out, dz_out, s, z, seq_mask, pair_mask, weight_slab, cublas_ws, tape,
            model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
            pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias, norm_has_offset,
            int(vram_budget_bytes),
        )
    return _run_pairformer_bwd_ref(
        ds_out, dz_out, s, z, seq_mask, pair_mask, weight_slab,
        op_flags=op_flags, n_blocks=n_blocks, h_tri=h_tri, d_tri=d_tri,
        h_s=h_s, d_s=d_s, eps_norm=eps_norm, attn_mask_bias=attn_mask_bias,
        norm_has_offset=norm_has_offset,
    )


@torch.library.register_fake("ariax_formers::pairformer_bwd")
def _pairformer_bwd_fake(
    ds_out: torch.Tensor,
    dz_out: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    pair_trans_hidden: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    vram_budget_bytes: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _ = (ds_out, dz_out, seq_mask, pair_mask, weight_slab, cublas_ws, tape, model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s, pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias, norm_has_offset, vram_budget_bytes)
    return torch.empty_like(s), torch.empty_like(z)


def _safe_non_inf_for_save(t: torch.Tensor) -> torch.Tensor:
    """Ensure non-differentiable context buffers saved for backward are never InferenceTensors."""
    if not isinstance(t, torch.Tensor):
        return t
    is_inf = False
    is_inf_fn = getattr(t, "is_inference", None)
    if callable(is_inf_fn):
        try:
            is_inf = bool(is_inf_fn())
        except RuntimeError:
            is_inf = True
    if not is_inf:
        return t
    with torch.inference_mode(False), torch.no_grad():
        return t.detach().clone()


def _pf_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
    (
        s, z, seq_mask, pair_mask, weight_slab, cublas_ws,
        model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
        pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias,
        norm_has_offset, _save_for_bwd, vram_budget_bytes, extra_single_attn_bias,
    ) = inputs
    _s_out, _z_out, tape = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(tape)
    extra_sb_save = (
        extra_single_attn_bias
        if extra_single_attn_bias is not None
        else torch.empty((0,), dtype=z.dtype, device=z.device)
    )
    ctx.save_for_backward(
        s,
        z,
        _safe_non_inf_for_save(seq_mask),
        _safe_non_inf_for_save(pair_mask),
        _safe_non_inf_for_save(weight_slab),
        _safe_non_inf_for_save(cublas_ws),
        _safe_non_inf_for_save(tape),
        _safe_non_inf_for_save(extra_sb_save),
    )
    ctx.meta = (
        model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
        pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias, norm_has_offset,
        int(vram_budget_bytes),
    )


def _pf_backward(ctx: Any, ds_out: torch.Tensor | None, dz_out: torch.Tensor | None, _dtape: torch.Tensor | None) -> Tuple[Any, ...]:
    if (ds_out is None and dz_out is None) or (not ctx.needs_input_grad[0] and not ctx.needs_input_grad[1]):
        return (None,) * 22
    s, z, seq_mask, pair_mask, weight_slab, cublas_ws, tape, extra_sb = ctx.saved_tensors
    (
        model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
        pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias, norm_has_offset,
        vram_budget_bytes,
    ) = ctx.meta
    if ds_out is None:
        ds_out = torch.zeros_like(s)
    if dz_out is None:
        dz_out = torch.zeros_like(z)
    ds_out = ds_out.contiguous()
    dz_out = dz_out.contiguous()
    if _maybe_cuda_ext(z) is not None:
        if extra_sb.numel() > 0:
            raise NotImplementedError(
                "Native CUDA pairformer_bwd unsupported when extra_single_attn_bias is provided"
            )
        if tape.numel() == 0:
            raise RuntimeError(
                "pairformer_fwd backward called with empty tape "
                "(save_for_bwd=False or unsupported backward configuration)."
            )
        ds_in, dz_in = torch.ops.ariax_formers.pairformer_bwd(
            ds_out, dz_out, s, z, seq_mask, pair_mask, weight_slab, cublas_ws, tape,
            model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s,
            pair_trans_hidden, single_trans_hidden, eps_norm, attn_mask_bias, norm_has_offset,
            int(vram_budget_bytes),
        )
    else:
        ds_in, dz_in = _run_pairformer_bwd_ref(
            ds_out, dz_out, s, z, seq_mask, pair_mask, weight_slab,
            op_flags=op_flags, n_blocks=n_blocks, h_tri=h_tri, d_tri=d_tri,
            h_s=h_s, d_s=d_s, eps_norm=eps_norm, attn_mask_bias=attn_mask_bias,
            norm_has_offset=norm_has_offset,
            extra_single_attn_bias=extra_sb if extra_sb.numel() > 0 else None,
        )
    return (
        ds_in if ctx.needs_input_grad[0] else None,
        dz_in if ctx.needs_input_grad[1] else None,
        *(None,) * 20,
    )


torch.library.register_autograd(
    "ariax_formers::pairformer_fwd",
    _pf_backward,
    setup_context=_pf_setup_context,
)


def _po_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[torch.Tensor, torch.Tensor]) -> None:
    (
        z, pair_mask, weight_slab, cublas_ws,
        model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri,
        pair_trans_hidden, eps_norm, norm_has_offset, _save_for_bwd, vram_budget_bytes,
    ) = inputs
    _z_out, tape = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(tape)
    ctx.save_for_backward(
        z,
        _safe_non_inf_for_save(pair_mask),
        _safe_non_inf_for_save(weight_slab),
        _safe_non_inf_for_save(cublas_ws),
        _safe_non_inf_for_save(tape),
    )
    ctx.meta = (
        model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri,
        pair_trans_hidden, eps_norm, norm_has_offset, int(vram_budget_bytes),
    )


def _po_backward(ctx: Any, dz_out: torch.Tensor | None, _dtape: torch.Tensor | None) -> Tuple[Any, ...]:
    if dz_out is None or not ctx.needs_input_grad[0]:
        return (None,) * 15
    z, pair_mask, weight_slab, cublas_ws, tape = ctx.saved_tensors
    (
        model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri,
        pair_trans_hidden, eps_norm, norm_has_offset, vram_budget_bytes,
    ) = ctx.meta
    dz_out = dz_out.contiguous()
    eff_flags = int(op_flags) & ~int(OpFlag.SINGLE_APB)
    empty_s = torch.empty((0,), dtype=z.dtype, device=z.device)
    empty_sm = torch.empty((0,), dtype=torch.uint8 if z.is_cuda else z.dtype, device=z.device)
    if _maybe_cuda_ext(z) is not None:
        if tape.numel() == 0:
            raise RuntimeError(
                "pair_only_fwd backward called with empty tape "
                "(save_for_bwd=False or unsupported backward configuration)."
            )
        _, dz_in = torch.ops.ariax_formers.pairformer_bwd(
            empty_s, dz_out, empty_s, z, empty_sm, pair_mask, weight_slab, cublas_ws, tape,
            model_kind, eff_flags, n_blocks, c_z_mid, h_tri, d_tri, 0, 0,
            pair_trans_hidden, 0, eps_norm, -1e9, norm_has_offset, int(vram_budget_bytes),
        )
    else:
        _, dz_in = _run_pairformer_bwd_ref(
            empty_s, dz_out, empty_s, z, empty_sm, pair_mask, weight_slab,
            op_flags=eff_flags, n_blocks=n_blocks, h_tri=h_tri, d_tri=d_tri,
            h_s=0, d_s=0, eps_norm=eps_norm, attn_mask_bias=-1e9,
            norm_has_offset=norm_has_offset,
        )
    return (dz_in if ctx.needs_input_grad[0] else None, *(None,) * 14)


torch.library.register_autograd(
    "ariax_formers::pair_only_fwd",
    _po_backward,
    setup_context=_po_setup_context,
)


def pack_esmc_slab(
    layers: Sequence[Mapping[str, torch.Tensor]],
    *,
    device: torch.device | str,
    d_model: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int = 0,
    residue_scaling_factor: float = 1.0,
    rope_base: float = 10000.0,
    ln_eps: float = 1e-5,
    attn_ln_has_bias: bool = False,
    ffn_ln_has_bias: bool = False,
    arch_id: int = 0,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
) -> torch.Tensor:
    """Pack ESMC/ESM2 layer weights into a native CUDA C-ABI slab (or CPU ref slab fallback)."""
    dev = torch.device(device)
    n_layers = len(layers)
    if n_layers == 0:
        raise ValueError("layers must be non-empty")
    if dev.type == "cuda":
        eff_arch_chk = int(arch_id) if int(arch_id) > 0 else detect_cuda_arch_id(dev)
        if eff_arch_chk is None:
            raise UnsupportedCudaArchError(
                f"Unsupported or unknown CUDA architecture for device {dev}"
            )
        _check_esmc_fp8_sm(dev, int(fp8_weight_mode), arch_id=int(eff_arch_chk))
        ext = _load_torch_ext_for_device(dev, allow_build=True)
        if ext is not None and int(ext.afm_torch_has_cuda()) == 1:
            eff_arch = int(eff_arch_chk)
            sz = ext.afm_torch_esmc_query_sizes(
                n_layers, int(d_model), int(n_heads), int(ff_hidden),
                1, 8, int(fp8_weight_mode), int(EsmcSeqIdKind.NONE),
                False, False, float(residue_scaling_factor), float(rope_base),
                float(ln_eps), bool(attn_ln_has_bias), bool(ffn_ln_has_bias),
                False, False, eff_arch, int(op_flags), int(vram_budget_bytes),
            )
            slab = _alloc_aligned_cuda_u8(int(sz["slab_bytes"]), dev)
            layer_dicts: list[dict[str, torch.Tensor]] = []
            for ld in layers:
                pd: dict[str, torch.Tensor] = {}
                for k, v in ld.items():
                    if v is None:
                        continue
                    dt = torch.bfloat16 if k in ("w_qkv", "w_o", "w_12", "w_3") else torch.float32
                    pd[k] = v.detach().to(device=dev, dtype=dt).contiguous()
                layer_dicts.append(pd)
            pack_fn = (
                getattr(ext, "afm_torch_esmc_pack_slab_v2", ext.afm_torch_esmc_pack_slab)
                if (int(op_flags) & int(EsmcFlag.NO_QK_LN | EsmcFlag.PROJ_BIAS))
                else ext.afm_torch_esmc_pack_slab
            )
            pack_fn(
                layer_dicts, slab, 0, n_layers, int(d_model), int(n_heads), int(ff_hidden),
                int(fp8_weight_mode), float(residue_scaling_factor), float(rope_base),
                float(ln_eps), bool(attn_ln_has_bias), bool(ffn_ln_has_bias), eff_arch,
                int(op_flags), int(vram_budget_bytes),
            )
            return slab

    _reject_mps_ref_slab(dev)
    for ld in layers:
        for v in ld.values():
            if isinstance(v, torch.Tensor):
                _reject_mps_ref_slab(v.device)
    flat: dict[str, torch.Tensor] = {}
    for i, ld in enumerate(layers):
        for k, v in ld.items():
            if v is not None:
                flat[f"b{i}.{k}"] = v.detach().to(device=dev).contiguous()
    return pack_ref_slab(flat, model_kind=0, op_flags=int(op_flags), n_blocks=n_layers, device=dev)


def _validate_esmc_seqlen_offset(seqlen_offset: int) -> int:
    if isinstance(seqlen_offset, bool):
        raise ValueError(f"seqlen_offset must be an integer, not bool (got {seqlen_offset!r})")
    off = int(seqlen_offset)
    if off < 0 or off > AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET:
        raise ValueError(
            f"seqlen_offset must be in [0, {AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET}], got {off}"
        )
    return off


def _check_esmc_cuda_rope_offset_support(ext: Any, fn_name: str, off: int) -> None:
    if off == 0:
        return
    cap_fn = getattr(ext, "afm_torch_esmc_capabilities_v2", None)
    if not callable(cap_fn):
        cap_fn = getattr(ext, "afm_torch_esmc_capabilities", None)
    if not callable(cap_fn):
        raise NotImplementedError(
            f"Loaded CUDA bridge does not expose afm_torch_esmc_capabilities_v2; "
            f"cannot verify RoPE seqlen_offset={off} support for {fn_name}"
        )
    caps = int(cap_fn())
    if not (caps & _AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET):
        raise NotImplementedError(
            f"Loaded CUDA bridge lacks AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET "
            f"(caps=0x{caps:x}); rebuild ariax_formers core/bridge to use seqlen_offset={off}"
        )


def _apply_esmc_rope_f32(t: torch.Tensor, rope_base: float, seqlen_offset: int = 0) -> torch.Tensor:
    # t: [B, H, L, 64] FP32, GPT-NeoX non-interleaved halves.
    off = _validate_esmc_seqlen_offset(seqlen_offset)
    seq_len = int(t.shape[2])
    head_dim = int(t.shape[3])
    half = head_dim // 2
    inv_freq = torch.pow(
        torch.tensor(float(rope_base), dtype=torch.float32, device=t.device),
        -torch.arange(0, half, dtype=torch.float32, device=t.device) * (2.0 / float(head_dim)),
    )
    pos = torch.arange(off, off + seq_len, dtype=torch.float32, device=t.device)
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _run_esmc_ref(
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    n_layers: int,
    n_heads: int,
    seq_id_kind: int,
    collect_all_hidden: bool,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_out_is_fp32: bool,
    op_flags: int = 0,
    seqlen_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, d_model = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    off = _validate_esmc_seqlen_offset(seqlen_offset)
    if off + seq_len > 0xFFFFFFFF:
        raise ValueError(f"seqlen_offset + seq_len exceeds uint32 max: {off} + {seq_len}")
    head_dim = d_model // int(n_heads)
    xf = x.to(dtype=torch.float32)
    out_dtype = (
        torch.float32
        if x_out_is_fp32
        else (torch.float16 if (not x.is_cuda and x.dtype == torch.float16) else torch.bfloat16)
    )
    hiddens = [xf.to(dtype=out_dtype)] if collect_all_hidden else []
    inv_res_scale = 1.0 / float(residue_scaling_factor)
    is_gelu = bool(int(op_flags) & int(EsmcFlag.ACT_GELU))
    ln_bias_flag = bool(int(op_flags) & int(EsmcFlag.LN_BIAS))
    use_qk_ln = not bool(int(op_flags) & int(EsmcFlag.NO_QK_LN))
    has_proj_bias = bool(int(op_flags) & int(EsmcFlag.PROJ_BIAS))
    use_attn_b = bool(attn_ln_has_bias or ln_bias_flag)
    use_ffn_b = bool(ffn_ln_has_bias or ln_bias_flag)

    attn_mask: torch.Tensor | None = None
    valid_q: torch.Tensor | None = None
    key_mask_only: torch.Tensor | None = None
    has_any_key: torch.Tensor | None = None
    if int(seq_id_kind) == int(EsmcSeqIdKind.KEY_MASK_U8) and sequence_id.numel() > 0:
        key_mask_only = sequence_id.reshape(bsz, seq_len) != 0
        has_any_key = key_mask_only.any(dim=-1, keepdim=True)[:, None, :]
    elif int(seq_id_kind) != int(EsmcSeqIdKind.NONE) and sequence_id.numel() > 0:
        sid = sequence_id.reshape(bsz, seq_len)
        valid_q = sid >= 0
        attn_mask = (sid[:, :, None] == sid[:, None, :]) & valid_q[:, :, None] & valid_q[:, None, :]

    for i in range(int(n_layers)):
        p = f"b{i}"
        an_w = weights[f"{p}.attn_ln_w"].to(dtype=torch.float32)
        an_b = weights[f"{p}.attn_ln_b"].to(dtype=torch.float32) if use_attn_b else None
        h = F.layer_norm(xf, (d_model,), weight=an_w, bias=an_b, eps=float(ln_eps))
        b_qkv_t = weights.get(f"{p}.b_qkv") if has_proj_bias else None
        b_o_t = weights.get(f"{p}.b_o") if has_proj_bias else None
        b_up_t = weights.get(f"{p}.b_up") if has_proj_bias else None
        b_down_t = weights.get(f"{p}.b_down") if has_proj_bias else None
        qkv = F.linear(
            h,
            weights[f"{p}.w_qkv"].to(dtype=torch.float32),
            None if b_qkv_t is None else b_qkv_t.to(dtype=torch.float32),
        )
        q, k, v = qkv.chunk(3, dim=-1)
        if use_qk_ln:
            q = F.layer_norm(q, (d_model,), weight=weights[f"{p}.q_ln_w"].to(dtype=torch.float32), bias=None, eps=float(ln_eps))
            k = F.layer_norm(k, (d_model,), weight=weights[f"{p}.k_ln_w"].to(dtype=torch.float32), bias=None, eps=float(ln_eps))
        q = q.reshape(bsz, seq_len, int(n_heads), head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, int(n_heads), head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, int(n_heads), head_dim).transpose(1, 2)
        q = _apply_esmc_rope_f32(q, rope_base, seqlen_offset=off)
        k = _apply_esmc_rope_f32(k, rope_base, seqlen_offset=off)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (float(head_dim) ** -0.5)
        if key_mask_only is not None and has_any_key is not None:
            safe_scores = scores.masked_fill(~key_mask_only[:, None, None, :], float("-inf"))
            safe_scores = torch.where(has_any_key.unsqueeze(-1), safe_scores, torch.zeros_like(safe_scores))
            probs = torch.where(
                has_any_key.unsqueeze(-1),
                torch.softmax(safe_scores, dim=-1),
                torch.zeros_like(safe_scores),
            )
        else:
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask[:, None, :, :], -1e9)
            probs = torch.softmax(scores, dim=-1)
            if valid_q is not None:
                probs = probs * valid_q[:, None, :, None].to(dtype=torch.float32)
        o = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, d_model)
        xf = xf + F.linear(
            o,
            weights[f"{p}.w_o"].to(dtype=torch.float32),
            None if b_o_t is None else b_o_t.to(dtype=torch.float32),
        ) * inv_res_scale

        fn_w = weights[f"{p}.ffn_ln_w"].to(dtype=torch.float32)
        fn_b = weights[f"{p}.ffn_ln_b"].to(dtype=torch.float32) if use_ffn_b else None
        hf = F.layer_norm(xf, (d_model,), weight=fn_w, bias=fn_b, eps=float(ln_eps))
        ab = F.linear(
            hf,
            weights[f"{p}.w_12"].to(dtype=torch.float32),
            None if b_up_t is None else b_up_t.to(dtype=torch.float32),
        )
        if is_gelu:
            h_act = F.gelu(ab, approximate="none")
        else:
            a, b = ab.chunk(2, dim=-1)
            h_act = F.silu(a) * b
        xf = xf + F.linear(
            h_act,
            weights[f"{p}.w_3"].to(dtype=torch.float32),
            None if b_down_t is None else b_down_t.to(dtype=torch.float32),
        ) * inv_res_scale
        if collect_all_hidden:
            hiddens.append(xf.to(dtype=out_dtype))

    x_out = xf.to(dtype=out_dtype)
    all_hidden = torch.stack(hiddens, dim=0) if collect_all_hidden else torch.empty((0,), dtype=out_dtype, device=x.device)
    return x_out, all_hidden


def _run_esmc_bwd_ref(
    dx_out: torch.Tensor,
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weight_slab: torch.Tensor,
    *,
    n_layers: int,
    n_heads: int,
    seq_id_kind: int,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_in_is_fp32: bool,
    op_flags: int = 0,
    seqlen_offset: int = 0,
) -> torch.Tensor:
    off = _validate_esmc_seqlen_offset(seqlen_offset)
    _, weights = unpack_ref_slab(weight_slab, device=x.device)
    with torch.enable_grad():
        x_req = x.detach().clone().to(dtype=torch.float32 if x_in_is_fp32 else x.dtype).requires_grad_(True)
        x_out, _ = _run_esmc_ref(
            x_req, sequence_id.detach(), weights,
            n_layers=n_layers, n_heads=n_heads, seq_id_kind=seq_id_kind,
            collect_all_hidden=False, residue_scaling_factor=residue_scaling_factor,
            rope_base=rope_base, ln_eps=ln_eps,
            attn_ln_has_bias=attn_ln_has_bias, ffn_ln_has_bias=ffn_ln_has_bias,
            x_out_is_fp32=(dx_out.dtype == torch.float32),
            op_flags=op_flags,
            seqlen_offset=off,
        )
        (dx_in,) = torch.autograd.grad(x_out, x_req, grad_outputs=dx_out.detach(), allow_unused=True)
    if dx_in is None:
        return torch.zeros_like(x)
    return dx_in.to(dtype=torch.float32 if x_in_is_fp32 else x.dtype)


@torch.library.custom_op(
    "ariax_formers::esmc_fwd",
    mutates_args=(),
    schema=(
        "(Tensor x, Tensor sequence_id, Tensor weight_slab, Tensor cublas_ws, "
        "int n_layers, int n_heads, int ff_hidden, int fp8_weight_mode, int seq_id_kind, "
        "bool collect_all_hidden, bool save_for_bwd, float residue_scaling_factor, "
        "float rope_base, float ln_eps, bool attn_ln_has_bias, bool ffn_ln_has_bias, "
        "bool x_out_is_fp32, int op_flags=0, int vram_budget_bytes=0, int seqlen_offset=0) "
        "-> (Tensor, Tensor, Tensor)"
    ),
)
def esmc_fwd(
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int,
    seq_id_kind: int,
    collect_all_hidden: bool,
    save_for_bwd: bool,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_out_is_fp32: bool,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    seqlen_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    off = _validate_esmc_seqlen_offset(seqlen_offset)
    _check_esmc_fp8_sm(x.device, int(fp8_weight_mode))
    ext = _maybe_cuda_ext(x)
    if ext is not None:
        if off > 0:
            _check_esmc_cuda_rope_offset_support(ext, "afm_torch_esmc_fwd", off)
            try:
                out = ext.afm_torch_esmc_fwd(
                    x, sequence_id, weight_slab, cublas_ws,
                    n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
                    collect_all_hidden, save_for_bwd, residue_scaling_factor,
                    rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias, x_out_is_fp32,
                    op_flags, vram_budget_bytes,
                    seqlen_offset=off,
                )
            except TypeError as exc:
                msg = str(exc)
                if (
                    "seqlen_offset" in msg
                    or "unexpected keyword argument" in msg
                    or "incompatible function arguments" in msg
                ):
                    raise NotImplementedError(
                        f"Loaded CUDA bridge afm_torch_esmc_fwd does not accept seqlen_offset={off}; "
                        "rebuild ariax_formers core/bridge."
                    ) from exc
                raise
        else:
            out = ext.afm_torch_esmc_fwd(
                x, sequence_id, weight_slab, cublas_ws,
                n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
                collect_all_hidden, save_for_bwd, residue_scaling_factor,
                rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias, x_out_is_fp32,
                op_flags, vram_budget_bytes,
            )
        _record_native_pf_hit("esmc_fwd", ext)
        return out
    _reject_mps_ref_slab(x.device)
    _, weights = unpack_ref_slab(weight_slab, device=x.device)
    x_out, all_hidden = _run_esmc_ref(
        x, sequence_id, weights,
        n_layers=n_layers, n_heads=n_heads, seq_id_kind=seq_id_kind,
        collect_all_hidden=collect_all_hidden, residue_scaling_factor=residue_scaling_factor,
        rope_base=rope_base, ln_eps=ln_eps,
        attn_ln_has_bias=attn_ln_has_bias, ffn_ln_has_bias=ffn_ln_has_bias,
        x_out_is_fp32=x_out_is_fp32, op_flags=op_flags, seqlen_offset=off,
    )
    tape_bytes = _query_esmc_tape_bytes_meta(
        x, n_layers, n_heads, save_for_bwd,
        ff_hidden=ff_hidden, op_flags=op_flags, vram_budget_bytes=vram_budget_bytes,
    )
    tape = torch.zeros((tape_bytes,), dtype=torch.uint8, device=x.device)
    return x_out, all_hidden, tape


@torch.library.register_fake("ariax_formers::esmc_fwd")
def _esmc_fwd_fake(
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int,
    seq_id_kind: int,
    collect_all_hidden: bool,
    save_for_bwd: bool,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_out_is_fp32: bool,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    seqlen_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (sequence_id, weight_slab, cublas_ws, fp8_weight_mode, seq_id_kind, residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias, seqlen_offset)
    out_dtype = (
        torch.float32
        if x_out_is_fp32
        else (torch.float16 if (not x.is_cuda and x.dtype == torch.float16) else torch.bfloat16)
    )
    x_out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    all_hidden = (
        torch.empty((int(n_layers) + 1, int(x.shape[0]), int(x.shape[1]), int(x.shape[2])), dtype=out_dtype, device=x.device)
        if collect_all_hidden
        else torch.empty((0,), dtype=out_dtype, device=x.device)
    )
    tape_bytes = _query_esmc_tape_bytes_meta(
        x, n_layers, n_heads, save_for_bwd,
        ff_hidden=ff_hidden, op_flags=op_flags, vram_budget_bytes=vram_budget_bytes,
    )
    tape = torch.empty((tape_bytes,), dtype=torch.uint8, device=x.device)
    return x_out, all_hidden, tape


@torch.library.custom_op(
    "ariax_formers::esmc_bwd",
    mutates_args=(),
    schema=(
        "(Tensor dx_out, Tensor x, Tensor sequence_id, Tensor weight_slab, Tensor cublas_ws, "
        "Tensor tape, int n_layers, int n_heads, int ff_hidden, int fp8_weight_mode, "
        "int seq_id_kind, float residue_scaling_factor, float rope_base, float ln_eps, "
        "bool attn_ln_has_bias, bool ffn_ln_has_bias, bool x_in_is_fp32, "
        "int op_flags=0, int vram_budget_bytes=0, int seqlen_offset=0) -> Tensor"
    ),
)
def _esmc_bwd_custom_op(
    dx_out: torch.Tensor,
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int,
    seq_id_kind: int,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_in_is_fp32: bool,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    seqlen_offset: int = 0,
) -> torch.Tensor:
    off = _validate_esmc_seqlen_offset(seqlen_offset)
    _check_esmc_fp8_sm(dx_out.device, int(fp8_weight_mode))
    ext = _maybe_cuda_ext(dx_out)
    if ext is not None:
        if off > 0:
            _check_esmc_cuda_rope_offset_support(ext, "afm_torch_esmc_bwd", off)
            try:
                out = ext.afm_torch_esmc_bwd(
                    dx_out.contiguous(), sequence_id, weight_slab, cublas_ws, tape,
                    n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
                    residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
                    x_in_is_fp32, op_flags, vram_budget_bytes,
                    seqlen_offset=off,
                )
            except TypeError as exc:
                msg = str(exc)
                if (
                    "seqlen_offset" in msg
                    or "unexpected keyword argument" in msg
                    or "incompatible function arguments" in msg
                ):
                    raise NotImplementedError(
                        f"Loaded CUDA bridge afm_torch_esmc_bwd does not accept seqlen_offset={off}; "
                        "rebuild ariax_formers core/bridge."
                    ) from exc
                raise
        else:
            out = ext.afm_torch_esmc_bwd(
                dx_out.contiguous(), sequence_id, weight_slab, cublas_ws, tape,
                n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
                residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
                x_in_is_fp32, op_flags, vram_budget_bytes,
            )
        _record_native_pf_hit("esmc_bwd", ext)
        return out
    raise RuntimeError(
        "Direct torch.ops.ariax_formers.esmc_bwd requires a loaded CUDA extension; "
        "call ariax_formers.torch.ops.esmc_bwd(...) for CPU/reference fallback "
        "(PyTorch custom_op excludes Autograd dispatch keys)."
    )


def esmc_bwd(
    dx_out: torch.Tensor,
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int,
    seq_id_kind: int,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_in_is_fp32: bool,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    seqlen_offset: int = 0,
) -> torch.Tensor:
    """Dispatch ESMC backward: CPU/non-native runs outside ``@custom_op`` TLS."""
    off = _validate_esmc_seqlen_offset(seqlen_offset)
    _check_esmc_fp8_sm(dx_out.device, int(fp8_weight_mode))
    if _maybe_cuda_ext(dx_out) is not None:
        return torch.ops.ariax_formers.esmc_bwd(
            dx_out, x, sequence_id, weight_slab, cublas_ws, tape,
            n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
            residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
            x_in_is_fp32, op_flags, vram_budget_bytes, off,
        )
    return _run_esmc_bwd_ref(
        dx_out, x, sequence_id, weight_slab,
        n_layers=n_layers, n_heads=n_heads, seq_id_kind=seq_id_kind,
        residue_scaling_factor=residue_scaling_factor, rope_base=rope_base, ln_eps=ln_eps,
        attn_ln_has_bias=attn_ln_has_bias, ffn_ln_has_bias=ffn_ln_has_bias,
        x_in_is_fp32=x_in_is_fp32, op_flags=op_flags, seqlen_offset=off,
    )


@torch.library.register_fake("ariax_formers::esmc_bwd")
def _esmc_bwd_fake(
    dx_out: torch.Tensor,
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int,
    seq_id_kind: int,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_in_is_fp32: bool,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    seqlen_offset: int = 0,
) -> torch.Tensor:
    _ = (sequence_id, weight_slab, cublas_ws, tape, n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind, residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias, op_flags, vram_budget_bytes, seqlen_offset)
    in_dtype = torch.float32 if x_in_is_fp32 else x.dtype
    return torch.empty(dx_out.shape, dtype=in_dtype, device=dx_out.device)


def _esmc_setup_context(
    ctx: Any,
    inputs: Tuple[Any, ...],
    output: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    (
        x, sequence_id, weight_slab, cublas_ws,
        n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
        _collect_all_hidden, _save_for_bwd, residue_scaling_factor,
        rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias, _x_out_is_fp32,
        op_flags, vram_budget_bytes, seqlen_offset,
    ) = inputs
    _x_out, all_hidden, tape = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(all_hidden, tape)
    ctx.save_for_backward(
        x,
        _safe_non_inf_for_save(sequence_id),
        _safe_non_inf_for_save(weight_slab),
        _safe_non_inf_for_save(cublas_ws),
        _safe_non_inf_for_save(tape),
    )
    ctx.seqlen_offset = int(seqlen_offset)
    ctx.meta = (
        n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
        residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
        x.dtype == torch.float32, op_flags, vram_budget_bytes,
    )


def _esmc_backward(
    ctx: Any,
    dx_out: torch.Tensor | None,
    _d_all_hidden: torch.Tensor | None,
    _dtape: torch.Tensor | None,
) -> Tuple[Any, ...]:
    if dx_out is None or not ctx.needs_input_grad[0]:
        return (None,) * 20
    x, sequence_id, weight_slab, cublas_ws, tape = ctx.saved_tensors
    (
        n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
        residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
        x_in_is_fp32, op_flags, vram_budget_bytes,
    ) = ctx.meta
    seqlen_offset = int(ctx.seqlen_offset)
    dx_out = dx_out.contiguous()
    if _maybe_cuda_ext(dx_out) is not None:
        dx_in = torch.ops.ariax_formers.esmc_bwd(
            dx_out, x, sequence_id, weight_slab, cublas_ws, tape,
            n_layers, n_heads, ff_hidden, fp8_weight_mode, seq_id_kind,
            residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
            x_in_is_fp32, op_flags, vram_budget_bytes, seqlen_offset,
        )
    else:
        dx_in = _run_esmc_bwd_ref(
            dx_out, x, sequence_id, weight_slab,
            n_layers=n_layers, n_heads=n_heads, seq_id_kind=seq_id_kind,
            residue_scaling_factor=residue_scaling_factor, rope_base=rope_base, ln_eps=ln_eps,
            attn_ln_has_bias=attn_ln_has_bias, ffn_ln_has_bias=ffn_ln_has_bias,
            x_in_is_fp32=x_in_is_fp32, op_flags=op_flags, seqlen_offset=seqlen_offset,
        )
    return (dx_in if ctx.needs_input_grad[0] else None, *(None,) * 19)


torch.library.register_autograd(
    "ariax_formers::esmc_fwd",
    _esmc_backward,
    setup_context=_esmc_setup_context,
)


ESM2_OP_FLAGS = int(
    EsmcFlag.ACT_GELU
    | EsmcFlag.LN_BIAS
    | EsmcFlag.NO_QK_LN
    | EsmcFlag.PROJ_BIAS
)


def esm2_forward(
    x: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    *,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    sequence_id: torch.Tensor | None = None,
    fp8_weight_mode: int = 0,
    collect_all_hidden: bool = False,
    save_for_bwd: bool = False,
    rope_base: float = 10000.0,
    ln_eps: float = 1e-5,
    x_out_is_fp32: bool = False,
    op_flags: int = 0,
    vram_budget_bytes: int | None = None,
    seqlen_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run an ESM2 encoder stack (NO QK-LN, linear biases, exact GELU, residue_scaling=1.0).

    Delegates directly to ``torch.ops.ariax_formers.esmc_fwd`` so both native CUDA
    forward/backward (frozen-weight ``dx_in``) and CPU reference autograd work identically.
    ``ESM2_OP_FLAGS`` is strictly architectural; callers select ``TAPE_AUTO``,
    ``TAPE_RESIDENT``, or T0 (neither flag) via ``op_flags``. When ``TAPE_AUTO`` is set
    and ``vram_budget_bytes`` is ``None``, defaults to 3 GiB; an explicit ``0`` is honored.
    """
    off = _validate_esmc_seqlen_offset(seqlen_offset)
    if sequence_id is not None and sequence_id.numel() > 0:
        if sequence_id.dtype == torch.int32:
            seq_id_kind = int(EsmcSeqIdKind.I32)
            sid_arg = sequence_id.contiguous()
        elif sequence_id.dtype == torch.int64:
            seq_id_kind = int(EsmcSeqIdKind.I64)
            sid_arg = sequence_id.contiguous()
        elif sequence_id.dtype == torch.uint8:
            seq_id_kind = int(EsmcSeqIdKind.KEY_MASK_U8)
            sid_arg = sequence_id.contiguous()
        else:
            raise ValueError(f"ESM2 sequence_id must be int32, int64, or uint8, got {sequence_id.dtype}")
    else:
        seq_id_kind = int(EsmcSeqIdKind.NONE)
        sid_arg = torch.empty((0,), dtype=torch.int64, device=x.device)
    eff_flags = int(op_flags) | ESM2_OP_FLAGS
    if (eff_flags & int(EsmcFlag.TAPE_AUTO)) and (eff_flags & int(EsmcFlag.TAPE_RESIDENT)):
        raise ValueError("EsmcFlag.TAPE_AUTO and EsmcFlag.TAPE_RESIDENT are mutually exclusive")
    if vram_budget_bytes is None:
        eff_budget = (3 << 30) if (eff_flags & int(EsmcFlag.TAPE_AUTO)) else 0
    else:
        eff_budget = int(vram_budget_bytes)
        if eff_budget < 0:
            raise ValueError(f"vram_budget_bytes must be >= 0, got {eff_budget}")
        if not (eff_flags & int(EsmcFlag.TAPE_AUTO)) and eff_budget != 0:
            raise ValueError("vram_budget_bytes must be 0 when EsmcFlag.TAPE_AUTO is not set")
    return torch.ops.ariax_formers.esmc_fwd(
        x, sid_arg, weight_slab, cublas_ws,
        int(n_layers), int(n_heads), int(ff_hidden),
        int(fp8_weight_mode), seq_id_kind,
        bool(collect_all_hidden), bool(save_for_bwd),
        1.0, float(rope_base), float(ln_eps),
        True, True, bool(x_out_is_fp32),
        eff_flags, eff_budget, off,
    )


# ---------------------------------------------------------------------------
# BoltzGen C-ABI v2.2 ops (MiniTriangularUpdate, Miniformer, double-gated
# ConditionedTransitionBlock) + exact pure-PyTorch reference fallbacks.
# ---------------------------------------------------------------------------


def _bg_mini_trimul_ref(
    z_in: torch.Tensor,
    ln_in_s: torch.Tensor,
    ln_in_b: torch.Tensor,
    w_p_in: torch.Tensor,
    w_g_in: torch.Tensor,
    ln_out_s: torch.Tensor,
    ln_out_b: torch.Tensor,
    w_p_out: torch.Tensor,
    w_g_out: torch.Tensor,
    seq_mask_u8: torch.Tensor,
    pair_mask_2d: torch.Tensor,
    c_mid: int,
    add_residual: bool,
    eps_in: float,
    eps_out: float,
) -> torch.Tensor:
    _ = c_mid
    c_z = int(z_in.shape[-1])
    orig_dtype = z_in.dtype
    zf = z_in.to(dtype=torch.float32)
    x_n = F.layer_norm(
        zf, (c_z,),
        weight=ln_in_s.to(torch.float32) if ln_in_s.numel() > 0 else None,
        bias=ln_in_b.to(torch.float32) if ln_in_b.numel() > 0 else None,
        eps=float(eps_in),
    )
    x = F.linear(x_n, w_p_in.to(torch.float32)) * torch.sigmoid(F.linear(x_n, w_g_in.to(torch.float32)))
    if pair_mask_2d.numel() > 0:
        pm = pair_mask_2d.to(dtype=torch.float32)
        if pm.ndim == 2:
            pm = pm.unsqueeze(0)
        x = x * pm.unsqueeze(-1)
    elif seq_mask_u8.numel() > 0:
        sm = seq_mask_u8.to(dtype=torch.float32)
        if sm.ndim == 1:
            sm = sm.unsqueeze(0)
        x = x * (sm[:, :, None] * sm[:, None, :]).unsqueeze(-1)
    a1, b1, a2, b2 = torch.chunk(x, 4, dim=-1)
    x1 = torch.einsum("bikd,bjkd->bijd", a1, b1)
    x2 = torch.einsum("bkid,bkjd->bijd", a2, b2)
    y = torch.cat((x1, x2), dim=-1)
    y_n = F.layer_norm(
        y, (int(y.shape[-1]),),
        weight=ln_out_s.to(torch.float32) if ln_out_s.numel() > 0 else None,
        bias=ln_out_b.to(torch.float32) if ln_out_b.numel() > 0 else None,
        eps=float(eps_out),
    )
    delta = F.linear(y_n, w_p_out.to(torch.float32)) * torch.sigmoid(F.linear(y_n, w_g_out.to(torch.float32)))
    out = (zf + delta) if add_residual else delta
    return out.to(dtype=orig_dtype)


def _expand_bg_cond_to_tokens(a_in: torch.Tensor, s_cond: torch.Tensor) -> torch.Tensor | None:
    """Explicitly expand compatible conditioning tensors to match ``a_in.shape[:-1]``."""
    if a_in.ndim < 2 or s_cond.ndim < 1 or s_cond.ndim > a_in.ndim:
        return None
    target_tok = tuple(a_in.shape[:-1])
    target_shape = (*target_tok, int(s_cond.shape[-1]))
    if tuple(s_cond.shape) == target_shape:
        return s_cond
    view = s_cond.reshape((1,) * (a_in.ndim - 1) + (int(s_cond.shape[-1]),)) if s_cond.ndim == 1 else s_cond
    try:
        if torch.broadcast_shapes(tuple(view.shape[:-1]), target_tok) != target_tok:
            return None
        return view.expand(target_shape).contiguous()
    except RuntimeError:
        return None


def _all_bf16_tensors(*tensors: torch.Tensor) -> bool:
    return all(t.dtype == torch.bfloat16 for t in tensors)


def _all_opt_f32_tensors(*tensors: torch.Tensor | None) -> bool:
    return all(t is None or t.numel() == 0 or t.dtype == torch.float32 for t in tensors)


@torch.library.custom_op(
    "ariax_formers::boltzgen_mini_trimul_fwd",
    mutates_args=(),
    schema=(
        "(Tensor z_in, Tensor ln_in_s, Tensor ln_in_b, Tensor w_p_in, Tensor w_g_in, "
        "Tensor ln_out_s, Tensor ln_out_b, Tensor w_p_out, Tensor w_g_out, "
        "Tensor seq_mask_u8, Tensor pair_mask_2d, Tensor cublas_ws, "
        "int c_mid=0, bool add_residual=True, float eps_in=1e-5, float eps_out=1e-5) -> Tensor"
    ),
)
def boltzgen_mini_trimul_fwd(
    z_in: torch.Tensor,
    ln_in_s: torch.Tensor,
    ln_in_b: torch.Tensor,
    w_p_in: torch.Tensor,
    w_g_in: torch.Tensor,
    ln_out_s: torch.Tensor,
    ln_out_b: torch.Tensor,
    w_p_out: torch.Tensor,
    w_g_out: torch.Tensor,
    seq_mask_u8: torch.Tensor,
    pair_mask_2d: torch.Tensor,
    cublas_ws: torch.Tensor,
    c_mid: int = 0,
    add_residual: bool = True,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
) -> torch.Tensor:
    ext = _maybe_cuda_ext(z_in)
    if (
        ext is not None
        and z_in.ndim == 4
        and z_in.shape[1] == z_in.shape[2]
        and _all_bf16_tensors(z_in, w_p_in, w_g_in, w_p_out, w_g_out)
        and _all_opt_f32_tensors(ln_in_s, ln_in_b, ln_out_s, ln_out_b)
    ):
        sm = seq_mask_u8 if (seq_mask_u8.numel() == 0 or seq_mask_u8.dtype == torch.uint8) else (seq_mask_u8 > 0.5).to(torch.uint8)
        pm = pair_mask_2d if (pair_mask_2d.numel() == 0 or pair_mask_2d.dtype == torch.uint8) else (pair_mask_2d > 0.5).to(torch.uint8)
        out = ext.afm_torch_boltzgen_mini_trimul_fwd(
            z_in.contiguous(), ln_in_s.contiguous(), ln_in_b.contiguous(),
            w_p_in.contiguous(), w_g_in.contiguous(),
            ln_out_s.contiguous(), ln_out_b.contiguous(),
            w_p_out.contiguous(), w_g_out.contiguous(),
            sm.contiguous(), pm.contiguous(), cublas_ws,
            int(c_mid), bool(add_residual), float(eps_in), float(eps_out),
        )
        _record_native_pf_hit("boltzgen_mini_trimul_fwd", ext)
        return out
    return _bg_mini_trimul_ref(
        z_in, ln_in_s, ln_in_b, w_p_in, w_g_in, ln_out_s, ln_out_b,
        w_p_out, w_g_out, seq_mask_u8, pair_mask_2d, c_mid, add_residual, eps_in, eps_out,
    )


@torch.library.register_fake("ariax_formers::boltzgen_mini_trimul_fwd")
def _bg_mini_trimul_fwd_fake(
    z_in: torch.Tensor,
    ln_in_s: torch.Tensor,
    ln_in_b: torch.Tensor,
    w_p_in: torch.Tensor,
    w_g_in: torch.Tensor,
    ln_out_s: torch.Tensor,
    ln_out_b: torch.Tensor,
    w_p_out: torch.Tensor,
    w_g_out: torch.Tensor,
    seq_mask_u8: torch.Tensor,
    pair_mask_2d: torch.Tensor,
    cublas_ws: torch.Tensor,
    c_mid: int = 0,
    add_residual: bool = True,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
) -> torch.Tensor:
    _ = (ln_in_s, ln_in_b, w_p_in, w_g_in, ln_out_s, ln_out_b, w_p_out, w_g_out, seq_mask_u8, pair_mask_2d, cublas_ws, c_mid, add_residual, eps_in, eps_out)
    return torch.empty_like(z_in)


def _bg_cond_trans_ref(
    a_in: torch.Tensor,
    s_cond: torch.Tensor,
    adaln_s_ln_s: torch.Tensor,
    adaln_scale_w: torch.Tensor,
    adaln_scale_b: torch.Tensor,
    adaln_bias_w: torch.Tensor,
    w_swish: torch.Tensor,
    w_ab: torch.Tensor,
    w_ba: torch.Tensor,
    og_w: torch.Tensor,
    og_b: torch.Tensor,
    res_in: torch.Tensor,
    post_ln_s: torch.Tensor,
    post_ln_b: torch.Tensor,
    eps_a: float,
    eps_s: float,
    eps_post: float,
) -> torch.Tensor:
    orig_dtype = a_in.dtype
    af = a_in.to(dtype=torch.float32)
    sf = s_cond.to(dtype=torch.float32)
    a_hat = F.layer_norm(af, (int(af.shape[-1]),), weight=None, bias=None, eps=float(eps_a))
    s_hat = F.layer_norm(
        sf, (int(sf.shape[-1]),),
        weight=adaln_s_ln_s.to(torch.float32), bias=None, eps=float(eps_s),
    )
    scale = torch.sigmoid(F.linear(s_hat, adaln_scale_w.to(torch.float32), adaln_scale_b.to(torch.float32)))
    a_tilde = scale * a_hat + F.linear(s_hat, adaln_bias_w.to(torch.float32))
    # Exact BoltzGen lucidrains SwiGLU order: u FIRST, g SECOND!
    u, g = F.linear(a_tilde, w_swish.to(torch.float32)).chunk(2, dim=-1)
    v = F.linear(a_tilde, w_ab.to(torch.float32))
    b = (F.silu(g) * u) * v
    # Output gate reads RAW s_cond (NEVER s_hat!).
    og = torch.sigmoid(F.linear(sf, og_w.to(torch.float32), og_b.to(torch.float32)))
    delta = og * F.linear(b, w_ba.to(torch.float32))
    y = (res_in.to(torch.float32) + delta) if res_in.numel() > 0 else delta
    if post_ln_s.numel() > 0:
        y = F.layer_norm(
            y, (int(y.shape[-1]),),
            weight=post_ln_s.to(torch.float32),
            bias=post_ln_b.to(torch.float32) if post_ln_b.numel() > 0 else None,
            eps=float(eps_post),
        )
    return y.to(dtype=orig_dtype)


@torch.library.custom_op(
    "ariax_formers::boltzgen_cond_trans_fwd",
    mutates_args=(),
    schema=(
        "(Tensor a_in, Tensor s_cond, Tensor adaln_s_ln_s, Tensor adaln_scale_w, "
        "Tensor adaln_scale_b, Tensor adaln_bias_w, Tensor w_swish, Tensor w_ab, "
        "Tensor w_ba, Tensor og_w, Tensor og_b, Tensor res_in, Tensor post_ln_s, "
        "Tensor post_ln_b, Tensor cublas_ws, float eps_a=1e-5, float eps_s=1e-5, "
        "float eps_post=1e-5) -> Tensor"
    ),
)
def boltzgen_cond_trans_fwd(
    a_in: torch.Tensor,
    s_cond: torch.Tensor,
    adaln_s_ln_s: torch.Tensor,
    adaln_scale_w: torch.Tensor,
    adaln_scale_b: torch.Tensor,
    adaln_bias_w: torch.Tensor,
    w_swish: torch.Tensor,
    w_ab: torch.Tensor,
    w_ba: torch.Tensor,
    og_w: torch.Tensor,
    og_b: torch.Tensor,
    res_in: torch.Tensor,
    post_ln_s: torch.Tensor,
    post_ln_b: torch.Tensor,
    cublas_ws: torch.Tensor,
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
    eps_post: float = 1e-5,
) -> torch.Tensor:
    ext = _maybe_cuda_ext(a_in)
    if (
        ext is not None
        and _all_bf16_tensors(
            a_in, s_cond, adaln_scale_w, adaln_bias_w, w_swish, w_ab, w_ba, og_w,
        )
        and (res_in.numel() == 0 or res_in.dtype == torch.bfloat16)
        and _all_opt_f32_tensors(adaln_s_ln_s, adaln_scale_b, og_b, post_ln_s, post_ln_b)
    ):
        s_exp = _expand_bg_cond_to_tokens(a_in, s_cond)
        if s_exp is not None:
            out = ext.afm_torch_boltzgen_cond_trans_fwd(
                a_in.contiguous(), s_exp.contiguous(),
                adaln_s_ln_s.contiguous(), adaln_scale_w.contiguous(),
                adaln_scale_b.contiguous(), adaln_bias_w.contiguous(),
                w_swish.contiguous(), w_ab.contiguous(), w_ba.contiguous(),
                og_w.contiguous(), og_b.contiguous(),
                res_in.contiguous(), post_ln_s.contiguous(), post_ln_b.contiguous(),
                cublas_ws, float(eps_a), float(eps_s), float(eps_post),
            )
            _record_native_pf_hit("boltzgen_cond_trans_fwd", ext)
            return out
    return _bg_cond_trans_ref(
        a_in, s_cond, adaln_s_ln_s, adaln_scale_w, adaln_scale_b, adaln_bias_w,
        w_swish, w_ab, w_ba, og_w, og_b, res_in, post_ln_s, post_ln_b,
        eps_a, eps_s, eps_post,
    )


@torch.library.register_fake("ariax_formers::boltzgen_cond_trans_fwd")
def _bg_cond_trans_fwd_fake(
    a_in: torch.Tensor,
    s_cond: torch.Tensor,
    adaln_s_ln_s: torch.Tensor,
    adaln_scale_w: torch.Tensor,
    adaln_scale_b: torch.Tensor,
    adaln_bias_w: torch.Tensor,
    w_swish: torch.Tensor,
    w_ab: torch.Tensor,
    w_ba: torch.Tensor,
    og_w: torch.Tensor,
    og_b: torch.Tensor,
    res_in: torch.Tensor,
    post_ln_s: torch.Tensor,
    post_ln_b: torch.Tensor,
    cublas_ws: torch.Tensor,
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
    eps_post: float = 1e-5,
) -> torch.Tensor:
    _ = (s_cond, adaln_s_ln_s, adaln_scale_w, adaln_scale_b, adaln_bias_w, w_swish, w_ab, w_ba, og_w, og_b, res_in, post_ln_s, post_ln_b, cublas_ws, eps_a, eps_s, eps_post)
    return torch.empty_like(a_in)


def _all_f32_tensors(*tensors: torch.Tensor) -> bool:
    return all(t.dtype == torch.float32 for t in tensors)


def _all_opt_f32_empty_or_f32(*tensors: torch.Tensor) -> bool:
    return all(t.numel() == 0 or t.dtype == torch.float32 for t in tensors)


@torch.library.custom_op(
    "ariax_formers::boltzgen_cond_trans_fwd_f32",
    mutates_args=(),
    schema=(
        "(Tensor a_in, Tensor s_cond, Tensor adaln_s_ln_s, Tensor adaln_scale_w, "
        "Tensor adaln_scale_b, Tensor adaln_bias_w, Tensor w_swish, Tensor w_ab, "
        "Tensor w_ba, Tensor og_w, Tensor og_b, Tensor res_in, Tensor post_ln_s, "
        "Tensor post_ln_b, Tensor cublas_ws, float eps_a=1e-5, float eps_s=1e-5, "
        "float eps_post=1e-5) -> Tensor"
    ),
)
def boltzgen_cond_trans_fwd_f32(
    a_in: torch.Tensor,
    s_cond: torch.Tensor,
    adaln_s_ln_s: torch.Tensor,
    adaln_scale_w: torch.Tensor,
    adaln_scale_b: torch.Tensor,
    adaln_bias_w: torch.Tensor,
    w_swish: torch.Tensor,
    w_ab: torch.Tensor,
    w_ba: torch.Tensor,
    og_w: torch.Tensor,
    og_b: torch.Tensor,
    res_in: torch.Tensor,
    post_ln_s: torch.Tensor,
    post_ln_b: torch.Tensor,
    cublas_ws: torch.Tensor,
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
    eps_post: float = 1e-5,
) -> torch.Tensor:
    ext = _maybe_cuda_ext(a_in)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_boltzgen_cond_trans_fwd_f32")
        and _all_f32_tensors(
            a_in, s_cond, adaln_s_ln_s, adaln_scale_w, adaln_scale_b, adaln_bias_w,
            w_swish, w_ab, w_ba, og_w, og_b,
        )
        and _all_opt_f32_empty_or_f32(res_in, post_ln_s, post_ln_b)
    ):
        s_exp = _expand_bg_cond_to_tokens(a_in, s_cond)
        if s_exp is not None:
            out = ext.afm_torch_boltzgen_cond_trans_fwd_f32(
                a_in.contiguous(), s_exp.contiguous(),
                adaln_s_ln_s.contiguous(), adaln_scale_w.contiguous(),
                adaln_scale_b.contiguous(), adaln_bias_w.contiguous(),
                w_swish.contiguous(), w_ab.contiguous(), w_ba.contiguous(),
                og_w.contiguous(), og_b.contiguous(),
                res_in.contiguous(), post_ln_s.contiguous(), post_ln_b.contiguous(),
                cublas_ws, float(eps_a), float(eps_s), float(eps_post),
            )
            _record_native_pf_hit("boltzgen_cond_trans_fwd_f32", ext)
            return out
    return _bg_cond_trans_ref(
        a_in, s_cond, adaln_s_ln_s, adaln_scale_w, adaln_scale_b, adaln_bias_w,
        w_swish, w_ab, w_ba, og_w, og_b, res_in, post_ln_s, post_ln_b,
        eps_a, eps_s, eps_post,
    )


@torch.library.register_fake("ariax_formers::boltzgen_cond_trans_fwd_f32")
def _bg_cond_trans_fwd_f32_fake(
    a_in: torch.Tensor,
    s_cond: torch.Tensor,
    adaln_s_ln_s: torch.Tensor,
    adaln_scale_w: torch.Tensor,
    adaln_scale_b: torch.Tensor,
    adaln_bias_w: torch.Tensor,
    w_swish: torch.Tensor,
    w_ab: torch.Tensor,
    w_ba: torch.Tensor,
    og_w: torch.Tensor,
    og_b: torch.Tensor,
    res_in: torch.Tensor,
    post_ln_s: torch.Tensor,
    post_ln_b: torch.Tensor,
    cublas_ws: torch.Tensor,
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
    eps_post: float = 1e-5,
) -> torch.Tensor:
    _ = (s_cond, adaln_s_ln_s, adaln_scale_w, adaln_scale_b, adaln_bias_w, w_swish, w_ab, w_ba, og_w, og_b, res_in, post_ln_s, post_ln_b, cublas_ws, eps_a, eps_s, eps_post)
    return torch.empty_like(a_in)


def boltzgen_miniformer_fwd(
    s_in: torch.Tensor,
    z_in: torch.Tensor,
    layers: Sequence[Mapping[str, torch.Tensor | None]],
    seq_mask_u8: torch.Tensor,
    pair_mask_2d: torch.Tensor,
    cublas_ws: torch.Tensor,
    *,
    c_mid: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    h_z_trans: int = 0,
    h_s_trans: int = 0,
    has_single: bool = True,
    has_s_to_z: bool = False,
    has_s_post_norm: bool = False,
    has_z_post_norm: bool = False,
    is_swiglu: bool = True,
    has_q_bias: bool = False,
    has_go_bias: bool = False,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run BoltzGen ``MiniformerModule`` or ``MiniformerNoSeqModule`` stack."""
    _BG_MF_BF16_KEYS = (
        "s2z_w1", "s2z_w2", "tm_w_p_in", "tm_w_g_in", "tm_w_p_out", "tm_w_g_out",
        "tz_w_ab", "tz_w_out", "apb_z_proj_w", "apb_w_qkvg", "apb_o_w",
        "ts_w_ab", "ts_w_out",
    )
    _BG_MF_F32_KEYS = (
        "tm_ln_in_s", "tm_ln_in_b", "tm_ln_out_s", "tm_ln_out_b",
        "tz_ln_s", "tz_ln_b", "tz_b1", "tz_b2",
        "apb_ln_s_s", "apb_ln_s_b", "apb_ln_z_s", "apb_ln_z_b",
        "apb_q_b", "apb_g_b", "apb_o_b",
        "ts_ln_s", "ts_ln_b", "ts_b1", "ts_b2",
        "s_post_ln_s", "s_post_ln_b", "z_post_ln_s", "z_post_ln_b",
    )
    ext = _maybe_cuda_ext(z_in)
    native_ok = (
        ext is not None
        and z_in.ndim == 4
        and z_in.shape[1] == z_in.shape[2]
        and z_in.dtype == torch.bfloat16
        and (not has_single or s_in.dtype == torch.bfloat16)
    )
    if native_ok:
        for ld in layers:
            for k in _BG_MF_BF16_KEYS:
                t = ld.get(k)
                if t is not None and t.numel() > 0 and t.dtype != torch.bfloat16:
                    native_ok = False
                    break
            if not native_ok:
                break
            for k in _BG_MF_F32_KEYS:
                t = ld.get(k)
                if t is not None and t.numel() > 0 and t.dtype != torch.float32:
                    native_ok = False
                    break
            if not native_ok:
                break
    if native_ok:
        ld_list = [{k: v.contiguous() for k, v in ld.items() if v is not None} for ld in layers]
        sm = seq_mask_u8 if (seq_mask_u8.numel() == 0 or seq_mask_u8.dtype == torch.uint8) else (seq_mask_u8 > 0.5).to(torch.uint8)
        pm = pair_mask_2d if (pair_mask_2d.numel() == 0 or pair_mask_2d.dtype == torch.uint8) else (pair_mask_2d > 0.5).to(torch.uint8)
        out = ext.afm_torch_boltzgen_miniformer_fwd(
            s_in.contiguous(), z_in.contiguous(), ld_list,
            sm.contiguous(), pm.contiguous(), cublas_ws,
            int(c_mid), int(h_s), int(d_s), int(h_z_trans), int(h_s_trans),
            bool(has_single), bool(has_s_to_z), bool(has_s_post_norm), bool(has_z_post_norm),
            bool(is_swiglu), bool(has_q_bias), bool(has_go_bias), float(eps),
        )
        _record_native_pf_hit("boltzgen_miniformer_fwd", ext)
        return out
    orig_z_dtype = z_in.dtype
    orig_s_dtype = s_in.dtype if has_single else orig_z_dtype
    z = z_in.to(dtype=torch.float32)
    s = s_in.to(dtype=torch.float32) if has_single else s_in
    empty_f = torch.empty((0,), dtype=torch.float32, device=z_in.device)
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=z_in.device)
    for ld in layers:
        if has_single and has_s_to_z and ld.get("s2z_w1") is not None and ld.get("s2z_w2") is not None:
            a = F.linear(s, ld["s2z_w1"].to(torch.float32))  # type: ignore[union-attr]
            b = F.linear(s, ld["s2z_w2"].to(torch.float32))  # type: ignore[union-attr]
            z = z + a[:, :, None, :] + b[:, None, :, :]
        # Upstream miniformer.py:119 supplies ONLY pair_mask to MiniTriangularUpdate.
        z = _bg_mini_trimul_ref(
            z,
            ld.get("tm_ln_in_s") if ld.get("tm_ln_in_s") is not None else empty_f,  # type: ignore[arg-type]
            ld.get("tm_ln_in_b") if ld.get("tm_ln_in_b") is not None else empty_f,  # type: ignore[arg-type]
            ld["tm_w_p_in"], ld["tm_w_g_in"],  # type: ignore[arg-type]
            ld.get("tm_ln_out_s") if ld.get("tm_ln_out_s") is not None else empty_f,  # type: ignore[arg-type]
            ld.get("tm_ln_out_b") if ld.get("tm_ln_out_b") is not None else empty_f,  # type: ignore[arg-type]
            ld["tm_w_p_out"], ld["tm_w_g_out"],  # type: ignore[arg-type]
            empty_u8, pair_mask_2d, c_mid, True, eps, eps,
        )
        tz_n = F.layer_norm(
            z, (int(z.shape[-1]),),
            weight=ld["tz_ln_s"].to(torch.float32) if ld.get("tz_ln_s") is not None else None,  # type: ignore[union-attr]
            bias=ld["tz_ln_b"].to(torch.float32) if ld.get("tz_ln_b") is not None else None,  # type: ignore[union-attr]
            eps=float(eps),
        )
        if is_swiglu:
            ta, tb = F.linear(tz_n, ld["tz_w_ab"].to(torch.float32)).chunk(2, dim=-1)  # type: ignore[union-attr]
            z = z + F.linear(F.silu(ta) * tb, ld["tz_w_out"].to(torch.float32))  # type: ignore[union-attr]
        else:
            th = F.relu(F.linear(tz_n, ld["tz_w_ab"].to(torch.float32), ld["tz_b1"].to(torch.float32) if ld.get("tz_b1") is not None else None))  # type: ignore[union-attr]
            z = z + F.linear(th, ld["tz_w_out"].to(torch.float32), ld["tz_b2"].to(torch.float32) if ld.get("tz_b2") is not None else None)  # type: ignore[union-attr]
        if has_single:
            sn = F.layer_norm(
                s, (int(s.shape[-1]),),
                weight=ld["apb_ln_s_s"].to(torch.float32) if ld.get("apb_ln_s_s") is not None else None,  # type: ignore[union-attr]
                bias=ld["apb_ln_s_b"].to(torch.float32) if ld.get("apb_ln_s_b") is not None else None,  # type: ignore[union-attr]
                eps=float(eps),
            )
            zn = F.layer_norm(
                z, (int(z.shape[-1]),),
                weight=ld["apb_ln_z_s"].to(torch.float32) if ld.get("apb_ln_z_s") is not None else None,  # type: ignore[union-attr]
                bias=ld["apb_ln_z_b"].to(torch.float32) if ld.get("apb_ln_z_b") is not None else None,  # type: ignore[union-attr]
                eps=float(eps),
            )
            bsz, seq_l, cs_dim = int(sn.shape[0]), int(sn.shape[1]), int(sn.shape[2])
            bias = F.linear(zn, ld["apb_z_proj_w"].to(torch.float32)).permute(0, 3, 1, 2)  # type: ignore[union-attr]
            qkvg = F.linear(sn, ld["apb_w_qkvg"].to(torch.float32))  # type: ignore[union-attr]
            q, k, v, g = qkvg.chunk(4, dim=-1)
            if has_q_bias and ld.get("apb_q_b") is not None:
                q = q + ld["apb_q_b"].to(torch.float32)  # type: ignore[union-attr]
            if has_go_bias and ld.get("apb_g_b") is not None:
                g = g + ld["apb_g_b"].to(torch.float32)  # type: ignore[union-attr]
            q = q.reshape(bsz, seq_l, h_s, d_s).transpose(1, 2)
            k = k.reshape(bsz, seq_l, h_s, d_s).transpose(1, 2)
            v = v.reshape(bsz, seq_l, h_s, d_s).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (float(d_s) ** -0.5) + bias
            if seq_mask_u8.numel() > 0:
                sm_f = seq_mask_u8.to(dtype=torch.float32)
                if sm_f.ndim == 1:
                    sm_f = sm_f.unsqueeze(0)
                # Match upstream boltzgen/model/layers/attention.py:118-119 additive penalty.
                sc = sc + (1.0 - sm_f[:, None, None, :]) * (-1e6)
            pr = torch.softmax(sc, dim=-1)
            ao = (torch.matmul(pr, v).transpose(1, 2).reshape(bsz, seq_l, cs_dim) * torch.sigmoid(g))
            s = s + F.linear(
                ao, ld["apb_o_w"].to(torch.float32),  # type: ignore[union-attr]
                ld["apb_o_b"].to(torch.float32) if (has_go_bias and ld.get("apb_o_b") is not None) else None,  # type: ignore[union-attr]
            )
            ts_n = F.layer_norm(
                s, (cs_dim,),
                weight=ld["ts_ln_s"].to(torch.float32) if ld.get("ts_ln_s") is not None else None,  # type: ignore[union-attr]
                bias=ld["ts_ln_b"].to(torch.float32) if ld.get("ts_ln_b") is not None else None,  # type: ignore[union-attr]
                eps=float(eps),
            )
            if is_swiglu:
                sa, sb = F.linear(ts_n, ld["ts_w_ab"].to(torch.float32)).chunk(2, dim=-1)  # type: ignore[union-attr]
                s = s + F.linear(F.silu(sa) * sb, ld["ts_w_out"].to(torch.float32))  # type: ignore[union-attr]
            else:
                sh = F.relu(F.linear(ts_n, ld["ts_w_ab"].to(torch.float32), ld["ts_b1"].to(torch.float32) if ld.get("ts_b1") is not None else None))  # type: ignore[union-attr]
                s = s + F.linear(sh, ld["ts_w_out"].to(torch.float32), ld["ts_b2"].to(torch.float32) if ld.get("ts_b2") is not None else None)  # type: ignore[union-attr]
            if has_s_post_norm and ld.get("s_post_ln_s") is not None:
                s = F.layer_norm(
                    s, (cs_dim,),
                    weight=ld["s_post_ln_s"].to(torch.float32),  # type: ignore[union-attr]
                    bias=ld["s_post_ln_b"].to(torch.float32) if ld.get("s_post_ln_b") is not None else None,  # type: ignore[union-attr]
                    eps=float(eps),
                )
        elif has_z_post_norm and ld.get("z_post_ln_s") is not None:
            z = F.layer_norm(
                z, (int(z.shape[-1]),),
                weight=ld["z_post_ln_s"].to(torch.float32),  # type: ignore[union-attr]
                bias=ld["z_post_ln_b"].to(torch.float32) if ld.get("z_post_ln_b") is not None else None,  # type: ignore[union-attr]
                eps=float(eps),
            )
    s_out = s.to(dtype=orig_s_dtype) if has_single else torch.empty((0,), dtype=orig_z_dtype, device=z_in.device)
    return s_out, z.to(dtype=orig_z_dtype)


def _atom_window_attn_ref(
    a_in: torch.Tensor,
    w_qkvg: torch.Tensor,
    o_w: torch.Tensor,
    q_b: torch.Tensor,
    g_b: torch.Tensor,
    o_b: torch.Tensor,
    z_atom_in: torch.Tensor,
    atom_pair_bias_in: torch.Tensor,
    ln_z_s: torch.Tensor,
    ln_z_b: torch.Tensor,
    z_proj_w: torch.Tensor,
    z_proj_b: torch.Tensor,
    q_window_start: torch.Tensor,
    k_window_start: torch.Tensor,
    atom_mask_u8: torch.Tensor,
    *,
    h_heads: int,
    d_head: int,
    w_windows: int = 0,
    norm_z_kind: int = 0,
    norm_z_scale: bool = True,
    norm_z_offset: bool = False,
    clamp_k_window: bool = False,
    has_gate: bool = True,
    eps_z: float = 1e-5,
    scale_override: float = 0.0,
    mask_bias: float = -1e9,
    save_bias: bool = False,
    save_lse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 CPU reference matching ``afm_pf_atom_window_attn_fwd`` semantics."""
    _ = mask_bias  # Kernel skips masked/OOB keys directly (exact -inf attention mask).
    if a_in.ndim != 3:
        raise ValueError(f"a_in must have shape [B, N_atoms, C_atom], got {tuple(a_in.shape)}")
    bsz, n_atoms, _c_atom = int(a_in.shape[0]), int(a_in.shape[1]), int(a_in.shape[2])
    h_i = int(h_heads)
    d_i = int(d_head)
    hd = h_i * d_i
    if bsz <= 0 or n_atoms <= 0 or h_i <= 0 or d_i <= 0 or d_i > 64:
        raise ValueError(
            f"Invalid AtomWindowAttn geometry: B={bsz}, N_atoms={n_atoms}, H={h_i}, D={d_i}"
        )
    eff_w = int(w_windows) if int(w_windows) > 0 else ((n_atoms + 31) // 32)
    orig_dtype = a_in.dtype
    dev = a_in.device

    if atom_pair_bias_in.numel() > 0:
        if tuple(atom_pair_bias_in.shape) != (eff_w, h_i, 32, 128):
            raise ValueError(
                f"atom_pair_bias_in must have shape ({eff_w}, {h_i}, 32, 128), "
                f"got {tuple(atom_pair_bias_in.shape)}"
            )
        bias = atom_pair_bias_in.to(dtype=torch.float32)
    else:
        if z_atom_in.numel() == 0 or z_proj_w.numel() == 0:
            raise ValueError("atom_window_attn_fwd requires either atom_pair_bias_in or (z_atom_in, z_proj_w)")
        if z_atom_in.ndim != 4 or tuple(z_atom_in.shape[:3]) != (eff_w, 32, 128):
            raise ValueError(
                f"z_atom_in must have shape ({eff_w}, 32, 128, C_atompair), got {tuple(z_atom_in.shape)}"
            )
        if not (math.isfinite(float(eps_z)) and float(eps_z) > 0.0):
            raise ValueError(f"eps_z must be finite and > 0, got {eps_z}")
        c_ap = int(z_atom_in.shape[3])
        zf = z_atom_in.to(dtype=torch.float32)
        nk = int(norm_z_kind)
        if nk == int(NormKind.LAYER):
            w_ln = ln_z_s.to(dtype=torch.float32) if (norm_z_scale and ln_z_s.numel() > 0) else None
            b_ln = ln_z_b.to(dtype=torch.float32) if (norm_z_offset and ln_z_b.numel() > 0) else None
            zn = F.layer_norm(zf, (c_ap,), weight=w_ln, bias=b_ln, eps=float(eps_z))
        elif nk == int(NormKind.RMS):
            zn = zf * torch.rsqrt(zf.pow(2).mean(dim=-1, keepdim=True) + float(eps_z))
            if norm_z_scale and ln_z_s.numel() > 0:
                zn = zn * ln_z_s.to(dtype=torch.float32)
            if norm_z_offset and ln_z_b.numel() > 0:
                zn = zn + ln_z_b.to(dtype=torch.float32)
        elif nk == 2:  # AFM_PF_NORM_IDENTITY
            zn = zf
        else:
            raise ValueError(f"Unsupported norm_z_kind={nk}; expected 0 (LN), 1 (RMS), or 2 (IDENTITY)")
        zb = z_proj_b.to(dtype=torch.float32) if z_proj_b.numel() > 0 else None
        bias = F.linear(zn, z_proj_w.to(dtype=torch.float32), zb).permute(0, 3, 1, 2).contiguous()

    qkvg = F.linear(a_in.to(dtype=torch.float32), w_qkvg.to(dtype=torch.float32))
    q, k, v, g = qkvg.chunk(4, dim=-1)
    if q_b.numel() > 0:
        q = q + q_b.to(dtype=torch.float32)
    if g_b.numel() > 0:
        g = g + g_b.to(dtype=torch.float32)
    q = q.reshape(bsz, n_atoms, h_i, d_i)
    k = k.reshape(bsz, n_atoms, h_i, d_i)
    v = v.reshape(bsz, n_atoms, h_i, d_i)
    g = g.reshape(bsz, n_atoms, h_i, d_i)

    has_qs = q_window_start.numel() > 0
    has_ks = k_window_start.numel() > 0
    has_mask = atom_mask_u8.numel() > 0
    if has_qs and tuple(q_window_start.shape) != (eff_w,):
        raise ValueError(f"q_window_start must have shape ({eff_w},), got {tuple(q_window_start.shape)}")
    if has_ks and tuple(k_window_start.shape) != (eff_w,):
        raise ValueError(f"k_window_start must have shape ({eff_w},), got {tuple(k_window_start.shape)}")
    if has_mask and tuple(atom_mask_u8.shape) != (n_atoms,):
        raise ValueError(f"atom_mask_u8 must have shape ({n_atoms},), got {tuple(atom_mask_u8.shape)}")

    scale = float(scale_override) if float(scale_override) > 0.0 else (1.0 / math.sqrt(float(d_i)))
    flt_max = float(torch.finfo(torch.float32).max)
    o_attn = torch.zeros((bsz, n_atoms, h_i, d_i), dtype=torch.float32, device=dev)
    lse = torch.full((bsz, h_i, n_atoms), -flt_max, dtype=torch.float32, device=dev)
    mask_bool = (atom_mask_u8 != 0) if has_mask else None
    q_arange = torch.arange(32, device=dev, dtype=torch.long)
    k_arange = torch.arange(128, device=dev, dtype=torch.long)

    for w in range(eff_w):
        qs = int(q_window_start[w].item()) if has_qs else (w * 32)
        if has_ks:
            ks = int(k_window_start[w].item())
        else:
            ks = w * 32 - 48
            if clamp_k_window:
                max_s = max(0, n_atoms - 128)
                ks = min(max(0, ks), max_s)

        q_idx = q_arange + qs
        k_idx = k_arange + ks
        q_valid = (q_idx >= 0) & (q_idx < n_atoms)
        k_valid = (k_idx >= 0) & (k_idx < n_atoms)
        q_safe = q_idx.clamp(0, n_atoms - 1)
        k_safe = k_idx.clamp(0, n_atoms - 1)
        if mask_bool is not None:
            k_valid = k_valid & mask_bool[k_safe]

        qb = q[:, q_safe]  # [B, 32, H, D]
        kb = k[:, k_safe]  # [B, 128, H, D]
        vb = v[:, k_safe]  # [B, 128, H, D]
        if bool(k_valid.any().item()):
            # Zero masked/OOB K and V rows before contraction so 0.0 * NaN never poisons valid outputs.
            kv_mask_4d = k_valid.view(1, 128, 1, 1)
            kb = torch.where(kv_mask_4d, kb, torch.zeros_like(kb))
            vb = torch.where(kv_mask_4d, vb, torch.zeros_like(vb))
            scores = torch.einsum("bqhd,bkhd->bhqk", qb, kb) * scale + bias[w].unsqueeze(0)
            scores = scores.masked_fill(~k_valid.view(1, 1, 1, 128), float("-inf"))
            m = scores.amax(dim=-1, keepdim=True)
            ex = torch.exp(scores - m) * k_valid.view(1, 1, 1, 128)
            denom = ex.sum(dim=-1, keepdim=True)
            probs = ex / denom
            o_win = torch.einsum("bhqk,bkhd->bqhd", probs, vb)
            lse_w = (m + torch.log(denom)).squeeze(-1)
        else:
            o_win = torch.zeros((bsz, 32, h_i, d_i), dtype=torch.float32, device=dev)
            lse_w = torch.full((bsz, h_i, 32), -flt_max, dtype=torch.float32, device=dev)

        if has_gate:
            o_win = o_win * torch.sigmoid(g[:, q_safe])

        valid_pos = torch.nonzero(q_valid, as_tuple=False).flatten()
        if valid_pos.numel() > 0:
            dst_idx = q_idx[valid_pos]
            o_attn[:, dst_idx] = o_win[:, valid_pos]
            lse[:, :, dst_idx] = lse_w[:, :, valid_pos]

    ob_f = o_b.to(dtype=torch.float32) if o_b.numel() > 0 else None
    a_out = F.linear(o_attn.reshape(bsz, n_atoms, hd), o_w.to(dtype=torch.float32), ob_f).to(dtype=orig_dtype)
    saved_bias = (
        bias.to(dtype=orig_dtype).contiguous().clone()
        if save_bias
        else torch.empty((0,), dtype=orig_dtype, device=dev)
    )
    saved_lse = lse.contiguous() if save_lse else torch.empty((0,), dtype=torch.float32, device=dev)
    return a_out.contiguous(), saved_bias, saved_lse


@torch.library.custom_op(
    "ariax_formers::atom_window_attn_fwd",
    mutates_args=(),
    schema=(
        "(Tensor a_in, Tensor w_qkvg, Tensor o_w, Tensor q_b, Tensor g_b, Tensor o_b, "
        "Tensor z_atom_in, Tensor atom_pair_bias_in, Tensor ln_z_s, Tensor ln_z_b, "
        "Tensor z_proj_w, Tensor z_proj_b, Tensor q_window_start, Tensor k_window_start, "
        "Tensor atom_mask_u8, Tensor cublas_ws, int h_heads, int d_head, "
        "int w_windows=0, int norm_z_kind=0, bool norm_z_scale=True, bool norm_z_offset=False, "
        "bool clamp_k_window=False, bool has_gate=True, int share_4win=0, "
        "float eps_z=1e-5, float scale_override=0.0, float mask_bias=-1e9, "
        "int op_flags=0, bool save_bias=False, bool save_lse=False) -> (Tensor, Tensor, Tensor)"
    ),
)
def atom_window_attn_fwd(
    a_in: torch.Tensor,
    w_qkvg: torch.Tensor,
    o_w: torch.Tensor,
    q_b: torch.Tensor,
    g_b: torch.Tensor,
    o_b: torch.Tensor,
    z_atom_in: torch.Tensor,
    atom_pair_bias_in: torch.Tensor,
    ln_z_s: torch.Tensor,
    ln_z_b: torch.Tensor,
    z_proj_w: torch.Tensor,
    z_proj_b: torch.Tensor,
    q_window_start: torch.Tensor,
    k_window_start: torch.Tensor,
    atom_mask_u8: torch.Tensor,
    cublas_ws: torch.Tensor,
    h_heads: int,
    d_head: int,
    w_windows: int = 0,
    norm_z_kind: int = 0,
    norm_z_scale: bool = True,
    norm_z_offset: bool = False,
    clamp_k_window: bool = False,
    has_gate: bool = True,
    share_4win: int = 0,
    eps_z: float = 1e-5,
    scale_override: float = 0.0,
    mask_bias: float = -1e9,
    op_flags: int = 0,
    save_bias: bool = False,
    save_lse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = _maybe_cuda_ext(a_in)
    full_w = ((int(a_in.shape[1]) + 31) // 32) if (a_in.ndim == 3 and int(a_in.shape[1]) > 0) else -1
    default_disjoint_windows = (
        full_w > 0
        and q_window_start.numel() == 0
        and (int(w_windows) == 0 or int(w_windows) == full_w)
    )
    if (
        ext is not None
        and hasattr(ext, "afm_torch_atom_window_attn_fwd")
        and default_disjoint_windows
        and _all_bf16_tensors(a_in, w_qkvg, o_w)
        and (atom_pair_bias_in.numel() == 0 or atom_pair_bias_in.dtype == torch.bfloat16)
        and (z_atom_in.numel() == 0 or z_atom_in.dtype == torch.bfloat16)
        and (z_proj_w.numel() == 0 or z_proj_w.dtype == torch.bfloat16)
        and _all_opt_f32_tensors(q_b, g_b, o_b, ln_z_s, ln_z_b, z_proj_b)
        and (k_window_start.numel() == 0 or k_window_start.dtype == torch.int32)
        and (atom_mask_u8.numel() == 0 or atom_mask_u8.dtype == torch.uint8)
    ):
        out = ext.afm_torch_atom_window_attn_fwd(
            a_in.contiguous(),
            w_qkvg.contiguous(),
            o_w.contiguous(),
            q_b.contiguous(),
            g_b.contiguous(),
            o_b.contiguous(),
            z_atom_in.contiguous(),
            atom_pair_bias_in.contiguous(),
            ln_z_s.contiguous(),
            ln_z_b.contiguous(),
            z_proj_w.contiguous(),
            z_proj_b.contiguous(),
            q_window_start.contiguous(),
            k_window_start.contiguous(),
            atom_mask_u8.contiguous(),
            cublas_ws,
            int(h_heads),
            int(d_head),
            int(w_windows),
            int(norm_z_kind),
            bool(norm_z_scale),
            bool(norm_z_offset),
            bool(clamp_k_window),
            bool(has_gate),
            int(share_4win),
            float(eps_z),
            float(scale_override),
            float(mask_bias),
            int(op_flags),
            bool(save_bias),
            bool(save_lse),
        )
        _record_native_pf_hit("atom_window_attn_fwd", ext)
        return out
    return _atom_window_attn_ref(
        a_in, w_qkvg, o_w, q_b, g_b, o_b, z_atom_in, atom_pair_bias_in,
        ln_z_s, ln_z_b, z_proj_w, z_proj_b, q_window_start, k_window_start, atom_mask_u8,
        h_heads=h_heads, d_head=d_head, w_windows=w_windows,
        norm_z_kind=norm_z_kind, norm_z_scale=norm_z_scale, norm_z_offset=norm_z_offset,
        clamp_k_window=clamp_k_window, has_gate=has_gate,
        eps_z=eps_z, scale_override=scale_override, mask_bias=mask_bias,
        save_bias=save_bias, save_lse=save_lse,
    )


@torch.library.register_fake("ariax_formers::atom_window_attn_fwd")
def _atom_window_attn_fwd_fake(
    a_in: torch.Tensor,
    w_qkvg: torch.Tensor,
    o_w: torch.Tensor,
    q_b: torch.Tensor,
    g_b: torch.Tensor,
    o_b: torch.Tensor,
    z_atom_in: torch.Tensor,
    atom_pair_bias_in: torch.Tensor,
    ln_z_s: torch.Tensor,
    ln_z_b: torch.Tensor,
    z_proj_w: torch.Tensor,
    z_proj_b: torch.Tensor,
    q_window_start: torch.Tensor,
    k_window_start: torch.Tensor,
    atom_mask_u8: torch.Tensor,
    cublas_ws: torch.Tensor,
    h_heads: int,
    d_head: int,
    w_windows: int = 0,
    norm_z_kind: int = 0,
    norm_z_scale: bool = True,
    norm_z_offset: bool = False,
    clamp_k_window: bool = False,
    has_gate: bool = True,
    share_4win: int = 0,
    eps_z: float = 1e-5,
    scale_override: float = 0.0,
    mask_bias: float = -1e9,
    op_flags: int = 0,
    save_bias: bool = False,
    save_lse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (
        w_qkvg, o_w, q_b, g_b, o_b, z_atom_in, atom_pair_bias_in, ln_z_s, ln_z_b,
        z_proj_w, z_proj_b, q_window_start, k_window_start, atom_mask_u8, cublas_ws,
        d_head, norm_z_kind, norm_z_scale, norm_z_offset, clamp_k_window, has_gate,
        share_4win, eps_z, scale_override, mask_bias, op_flags,
    )
    bsz, n_atoms, c_atom = a_in.shape
    eff_w = w_windows if w_windows > 0 else (n_atoms + 31) // 32
    a_out = torch.empty((bsz, n_atoms, c_atom), dtype=a_in.dtype, device=a_in.device)
    bias_out = (
        torch.empty((eff_w, h_heads, 32, 128), dtype=a_in.dtype, device=a_in.device)
        if save_bias
        else torch.empty((0,), dtype=a_in.dtype, device=a_in.device)
    )
    lse_out = (
        torch.empty((bsz, h_heads, n_atoms), dtype=torch.float32, device=a_in.device)
        if save_lse
        else torch.empty((0,), dtype=torch.float32, device=a_in.device)
    )
    return a_out, bias_out, lse_out


def _atom_window_attn_setup(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[torch.Tensor, ...]) -> None:
    _ = inputs
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[1], output[2])
    ctx.op_name = "ariax_formers::atom_window_attn_fwd"


def _atom_window_attn_bwd(ctx: Any, *_grads: Any) -> Tuple[Any, ...]:
    raise NotImplementedError(
        f"{ctx.op_name} autograd backward is not enabled on the fused op; "
        "plugins fail open to unmodified upstream modules when requires_grad=True."
    )


torch.library.register_autograd(
    "ariax_formers::atom_window_attn_fwd",
    _atom_window_attn_bwd,
    setup_context=_atom_window_attn_setup,
)


def _non_diff_tape_setup_factory(num_inputs: int, op_name: str):
    def _setup(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[torch.Tensor, ...]) -> None:
        _ = inputs
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(output[-1])
        ctx.op_name = op_name
        ctx.num_inputs = num_inputs

    def _bwd(ctx: Any, *_grads: Any) -> Tuple[Any, ...]:
        raise NotImplementedError(
            f"{ctx.op_name} autograd backward is not enabled on the fused op; "
            "plugins fail open to unmodified upstream modules when requires_grad=True."
        )

    return _setup, _bwd


# ---------------------------------------------------------------------------
# Wave 11 Diffusion & Atom Stack Ops (CUDA bridge dispatch + exact CPU ref)
# ---------------------------------------------------------------------------


def _apply_rope_ref(x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
    """Apply rotate-half 3D RoPE to ``x [B, N, H, D]``."""
    bsz, n_tok, _h_s, d_s = x.shape
    half = d_s // 2
    cf = rope_cos.float()
    sf = rope_sin.float()
    if cf.ndim == 2:
        cf = cf.unsqueeze(0)
        sf = sf.unsqueeze(0)
    if cf.ndim == 3:
        cf = cf.unsqueeze(2)
        sf = sf.unsqueeze(2)
    if cf.shape[0] == 1 and bsz > 1:
        cf = cf.expand(bsz, -1, -1, -1)
        sf = sf.expand(bsz, -1, -1, -1)
    if cf.shape[-1] == half:
        c1, c2 = cf, cf
        s1, s2 = sf, sf
    elif cf.shape[-1] == d_s:
        c1, c2 = cf[..., :half], cf[..., half:]
        s1, s2 = sf[..., :half], sf[..., half:]
    else:
        raise ValueError(
            f"rope_cos last dim must be {half} or {d_s}, got shape {tuple(rope_cos.shape)}"
        )
    if cf.shape[1] != n_tok:
        raise ValueError(f"rope_cos seq len mismatch: expected {n_tok}, got {cf.shape[1]}")
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1)


def _diff_precompute_biases_ref(
    z: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    eps_norm: float,
    use_e4m3: bool,
    extra_attn_bias: Optional[torch.Tensor],
    seq_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    nb = int(n_blocks)
    hs = int(h_s)
    flags = int(op_flags)
    precomp_in = bool(flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    if z.ndim == 4:
        if int(z.shape[0]) != 1:
            raise ValueError(f"Expected z batch dim 1 for precompute_biases, got shape {tuple(z.shape)}")
        z3 = z[0]
    elif z.ndim == 3:
        z3 = z
    else:
        raise ValueError(f"Expected 3D or 4D z in diff_precompute_biases, got shape {tuple(z.shape)}")
    seq_len = int(z3.shape[0])
    if int(z3.shape[1]) != seq_len:
        raise ValueError(f"z must be square [L, L, C], got shape {tuple(z3.shape)}")

    if precomp_in and int(z3.shape[-1]) == nb * hs:
        bias = z3.float().reshape(seq_len, seq_len, nb, hs).permute(2, 3, 0, 1).contiguous()
    else:
        per_blk: list[torch.Tensor] = []
        for i in range(nb):
            p = f"b{i}"
            ln_w = weights.get(f"{p}.apb.ln_z.w")
            ln_b = weights.get(f"{p}.apb.ln_z.b")
            zw = weights[f"{p}.apb.z.w"]
            zb = weights.get(f"{p}.apb.z.b")
            zn = _norm_f32(z3, ln_w, ln_b, eps=eps_norm, has_offset=(ln_b is not None))
            b_i = _linear_f32(zn, zw, zb).permute(2, 0, 1)  # [H_s, L, L]
            per_blk.append(b_i)
        bias = torch.stack(per_blk, dim=0).contiguous()  # [n_blocks, H_s, L, L]

    if extra_attn_bias is not None and extra_attn_bias.numel() > 0:
        ex = extra_attn_bias.float()
        if ex.ndim == 2:
            bias = bias + ex.view(1, 1, seq_len, seq_len)
        elif ex.ndim == 3 and int(ex.shape[0]) == 1:
            bias = bias + ex.view(1, 1, seq_len, seq_len)
        elif ex.ndim == 3 and int(ex.shape[0]) == hs:
            bias = bias + ex.view(1, hs, seq_len, seq_len)
        elif ex.ndim == 4 and int(ex.shape[0]) == 1 and int(ex.shape[1]) == hs:
            bias = bias + ex
        elif ex.ndim == 4 and int(ex.shape[0]) == nb and int(ex.shape[1]) == hs:
            bias = bias + ex
        elif ex.ndim == 4 and int(ex.shape[0]) == 1 and int(ex.shape[1]) == 1:
            bias = bias + ex
        else:
            raise ValueError(
                f"Incompatible extra_attn_bias shape {tuple(extra_attn_bias.shape)} for "
                f"(n_blocks={nb}, h_s={hs}, L={seq_len})"
            )

    if seq_mask is not None and seq_mask.numel() > 0:
        sm = seq_mask.float().reshape(-1)
        if int(sm.shape[0]) != seq_len:
            raise ValueError(f"seq_mask length {int(sm.shape[0])} != L={seq_len}")
        mask_bias = -1e6 if int(model_kind) in (int(ModelKind.BOLTZ2), int(ModelKind.BOLTZGEN)) else -1e9
        bias = bias + (1.0 - sm.view(1, 1, 1, seq_len)) * float(mask_bias)

    if use_e4m3:
        amax = bias.abs().amax(dim=(-2, -1))  # [n_blocks, H_s]
        scales = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax)).to(torch.float32)
        q_vals = (bias / scales.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q_vals.contiguous(), scales.contiguous()
    out_dt = z.dtype if z.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    return bias.to(dtype=out_dt).contiguous().clone(), torch.empty((0,), dtype=torch.float32, device=z.device)


@torch.library.custom_op(
    "ariax_formers::diff_precompute_biases",
    mutates_args=(),
    schema=(
        "(Tensor z, Tensor weight_slab, Tensor cublas_ws, int model_kind, int op_flags, "
        "int n_blocks, int h_s, float eps_norm=1e-5, bool use_e4m3=False, "
        "Tensor? extra_attn_bias=None, Tensor? seq_mask=None) -> (Tensor, Tensor)"
    ),
)
def _diff_precompute_biases_op(
    z: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    extra_attn_bias: Optional[torch.Tensor] = None,
    seq_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_e4m3:
        _check_cuda_sm_requirement(z.device, min_arch=89, feature="diff_precompute_biases(use_e4m3=True)")
    ext = _maybe_cuda_ext(z)
    if ext is not None and hasattr(ext, "afm_torch_diff_precompute_biases"):
        out = ext.afm_torch_diff_precompute_biases(
            z, weight_slab, cublas_ws,
            int(model_kind), int(op_flags), int(n_blocks), int(h_s),
            float(eps_norm), bool(use_e4m3), extra_attn_bias, seq_mask,
        )
        _record_native_pf_hit("diff_precompute_biases", ext)
        return out
    _, weights = unpack_ref_slab(weight_slab, device=z.device)
    return _diff_precompute_biases_ref(
        z, weights,
        model_kind=model_kind, op_flags=op_flags, n_blocks=n_blocks, h_s=h_s,
        eps_norm=eps_norm, use_e4m3=use_e4m3,
        extra_attn_bias=extra_attn_bias, seq_mask=seq_mask,
    )


@torch.library.register_fake("ariax_formers::diff_precompute_biases")
def _diff_precompute_biases_fake(
    z: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    extra_attn_bias: Optional[torch.Tensor] = None,
    seq_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _ = (weight_slab, cublas_ws, model_kind, op_flags, eps_norm, extra_attn_bias, seq_mask)
    seq_len = int(z.shape[-2])
    out_dt = torch.float8_e4m3fn if use_e4m3 else (z.dtype if z.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16)
    bias = torch.empty((int(n_blocks), int(h_s), seq_len, seq_len), dtype=out_dt, device=z.device)
    scales = (
        torch.empty((int(n_blocks), int(h_s)), dtype=torch.float32, device=z.device)
        if use_e4m3
        else torch.empty((0,), dtype=torch.float32, device=z.device)
    )
    return bias, scales


def diff_precompute_biases(
    z: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    *,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    extra_attn_bias: Optional[torch.Tensor] = None,
    seq_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute per-block token pair biases (BF16 or E4M3 + FP32 scales)."""
    if use_e4m3:
        _check_cuda_sm_requirement(z.device, min_arch=89, feature="diff_precompute_biases(use_e4m3=True)")
    return torch.ops.ariax_formers.diff_precompute_biases(
        z, weight_slab, cublas_ws,
        int(model_kind), int(op_flags), int(n_blocks), int(h_s),
        float(eps_norm), bool(use_e4m3), extra_attn_bias, seq_mask,
    )


def bias_projection_pack_v2(
    weights: Sequence[Mapping[str, torch.Tensor]],
    *,
    num_blocks: int,
    c_z: int,
    h_s: int,
    norm_kind: int = 0,
    flags: int = 5,
    eps: float = 1e-5,
    generation: int = 0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Pack an immutable raw-Z bias projection slab (C-ABI v2.3) or CPU ref slab."""
    w_list = list(weights)
    if not w_list:
        raise ValueError("weights must be non-empty")
    dev = torch.device(device) if device is not None else w_list[0]["z_proj_w"].device
    if dev.type == "cuda":
        ext = _load_torch_ext_for_device(dev, allow_build=True)
        if ext is not None and int(ext.afm_torch_has_cuda()) == 1 and hasattr(ext, "afm_torch_bias_projection_pack_v2"):
            cuda_w = [
                {
                    k: (
                        v.detach().to(device=dev, dtype=torch.bfloat16 if k == "z_proj_w" else torch.float32).contiguous()
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in d.items()
                    if v is not None
                }
                for d in w_list
            ]
            slab = ext.afm_torch_bias_projection_pack_v2(
                cuda_w,
                int(num_blocks),
                int(c_z),
                int(h_s),
                int(norm_kind),
                int(flags),
                float(eps),
                int(generation),
            )
            slab._afm_bias_proj_v2 = True  # type: ignore[attr-defined]
            _record_native_pf_hit("bias_projection_pack_v2", ext)
            return slab

    _reject_mps_ref_slab(dev)
    for d in w_list:
        for k in ("z_proj_w", "z_proj_b", "ln_z_s", "ln_z_b"):
            v = d.get(k)
            if isinstance(v, torch.Tensor):
                _reject_mps_ref_slab(v.device)
    flat: dict[str, torch.Tensor] = {}
    for i, d in enumerate(w_list):
        if "z_proj_w" in d and d["z_proj_w"] is not None:
            flat[f"b{i}.apb.z.w"] = d["z_proj_w"].detach().to(device=dev).contiguous()
        if "z_proj_b" in d and d["z_proj_b"] is not None:
            flat[f"b{i}.apb.z.b"] = d["z_proj_b"].detach().to(device=dev).contiguous()
        if "ln_z_s" in d and d["ln_z_s"] is not None:
            flat[f"b{i}.apb.ln_z.w"] = d["ln_z_s"].detach().to(device=dev).contiguous()
        if "ln_z_b" in d and d["ln_z_b"] is not None:
            flat[f"b{i}.apb.ln_z.b"] = d["ln_z_b"].detach().to(device=dev).contiguous()
    slab = pack_ref_slab(flat, model_kind=int(ModelKind.DIFFUSION), op_flags=int(flags), n_blocks=int(num_blocks), device=dev)
    slab._afm_bias_proj_v2 = True  # type: ignore[attr-defined]
    return slab


@torch.library.custom_op(
    "ariax_formers::diff_precompute_biases_v2",
    mutates_args=(),
    schema=(
        "(Tensor z, Tensor? projection_slab, Tensor? extra_attn_bias, Tensor? seq_mask, "
        "Tensor? pair_mask, int n_blocks, int h_s, int c_z, int source_layout, int proj_flags, "
        "float eps_norm=1e-5, bool use_e4m3=False, int norm_kind=0, float mask_bias=-1e9) -> (Tensor, Tensor)"
    ),
)
def _diff_precompute_biases_v2_op(
    z: torch.Tensor,
    projection_slab: Optional[torch.Tensor],
    extra_attn_bias: Optional[torch.Tensor],
    seq_mask: Optional[torch.Tensor],
    pair_mask: Optional[torch.Tensor],
    n_blocks: int,
    h_s: int,
    c_z: int,
    source_layout: int,
    proj_flags: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    norm_kind: int = 0,
    mask_bias: float = -1e9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_e4m3:
        _check_cuda_sm_requirement(z.device, min_arch=89, feature="diff_precompute_biases_v2(use_e4m3=True)")
    ext = _maybe_cuda_ext(z)
    if ext is not None and hasattr(ext, "afm_torch_diff_precompute_biases_v2"):
        out = ext.afm_torch_diff_precompute_biases_v2(
            z,
            projection_slab,
            extra_attn_bias,
            seq_mask,
            pair_mask,
            int(n_blocks),
            int(h_s),
            int(c_z),
            int(source_layout),
            int(proj_flags),
            float(eps_norm),
            bool(use_e4m3),
            int(norm_kind),
            float(mask_bias),
        )
        _record_native_pf_hit("diff_precompute_biases_v2", ext)
        return out

    nb = int(n_blocks)
    hs = int(h_s)
    src_mode = int(source_layout)
    if src_mode == 2:
        if z.ndim != 4 or int(z.shape[0]) != nb or int(z.shape[1]) != hs or int(z.shape[2]) != int(z.shape[3]):
            raise ValueError(f"source_layout=2 expects [T, H, L, L], got {tuple(z.shape)}")
        bias = z.float()
        seq_len = int(bias.shape[2])
    elif src_mode == 1:
        z3 = z[0] if (z.ndim == 4 and int(z.shape[0]) == 1) else z
        if z3.ndim != 3 or int(z3.shape[0]) != int(z3.shape[1]) or int(z3.shape[2]) != nb * hs:
            raise ValueError(f"source_layout=1 expects [L, L, T*H] or [1, L, L, T*H], got {tuple(z.shape)}")
        seq_len = int(z3.shape[0])
        bias = z3.float().reshape(seq_len, seq_len, nb, hs).permute(2, 3, 0, 1).contiguous()
    else:
        if projection_slab is None or projection_slab.numel() == 0:
            raise ValueError("projection_slab is required for source_layout=0")
        _, weights = unpack_ref_slab(projection_slab, device=z.device)
        z3 = z[0] if (z.ndim == 4 and int(z.shape[0]) == 1) else z
        seq_len = int(z3.shape[0])
        per_blk: list[torch.Tensor] = []
        is_rms = int(norm_kind) == int(NormKind.RMS)
        for i in range(nb):
            p = f"b{i}"
            ln_w = weights.get(f"{p}.apb.ln_z.w")
            ln_b = weights.get(f"{p}.apb.ln_z.b")
            zw = weights[f"{p}.apb.z.w"]
            zb = weights.get(f"{p}.apb.z.b")
            zn = (
                z3.float()
                if int(norm_kind) in (2, 3)
                else _norm_f32(z3, ln_w, ln_b, eps=eps_norm, has_offset=(ln_b is not None), is_rms=is_rms)
            )
            per_blk.append(_linear_f32(zn, zw, zb).permute(2, 0, 1))
        bias = torch.stack(per_blk, dim=0).contiguous()

    if extra_attn_bias is not None and extra_attn_bias.numel() > 0:
        ex = extra_attn_bias.float()
        if ex.ndim == 2:
            bias = bias + ex.view(1, 1, seq_len, seq_len)
        elif ex.ndim == 3 and int(ex.shape[0]) == 1:
            bias = bias + ex.view(1, 1, seq_len, seq_len)
        elif ex.ndim == 3 and int(ex.shape[0]) == hs:
            bias = bias + ex.view(1, hs, seq_len, seq_len)
        elif ex.ndim == 4:
            bias = bias + ex
        else:
            raise ValueError(f"Incompatible extra_attn_bias shape {tuple(extra_attn_bias.shape)}")
    if seq_mask is not None and seq_mask.numel() > 0:
        sm = (seq_mask.reshape(-1) != 0).float()
        bias = bias + (1.0 - sm.view(1, 1, 1, seq_len)) * float(mask_bias)
    if pair_mask is not None and pair_mask.numel() > 0:
        pm = (pair_mask.reshape(seq_len, seq_len) != 0).float()
        bias = bias + (1.0 - pm.view(1, 1, seq_len, seq_len)) * float(mask_bias)
    if use_e4m3:
        amax = bias.abs().amax(dim=(-2, -1))
        scales = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax)).to(torch.float32)
        q_vals = (bias / scales.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q_vals.contiguous(), scales.contiguous()
    out_dt = z.dtype if z.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    return bias.to(dtype=out_dt).contiguous().clone(), torch.empty((0,), dtype=torch.float32, device=z.device)


@torch.library.register_fake("ariax_formers::diff_precompute_biases_v2")
def _diff_precompute_biases_v2_fake(
    z: torch.Tensor,
    projection_slab: Optional[torch.Tensor],
    extra_attn_bias: Optional[torch.Tensor],
    seq_mask: Optional[torch.Tensor],
    pair_mask: Optional[torch.Tensor],
    n_blocks: int,
    h_s: int,
    c_z: int,
    source_layout: int,
    proj_flags: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    norm_kind: int = 0,
    mask_bias: float = -1e9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _ = (projection_slab, extra_attn_bias, seq_mask, pair_mask, c_z, proj_flags, eps_norm, norm_kind, mask_bias)
    seq_len = int(z.shape[2]) if int(source_layout) == 2 else int(z.shape[-2])
    out_dt = torch.float8_e4m3fn if use_e4m3 else (z.dtype if z.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16)
    bias = torch.empty((int(n_blocks), int(h_s), seq_len, seq_len), dtype=out_dt, device=z.device)
    scales = (
        torch.empty((int(n_blocks), int(h_s)), dtype=torch.float32, device=z.device)
        if use_e4m3
        else torch.empty((0,), dtype=torch.float32, device=z.device)
    )
    return bias, scales


def diff_precompute_biases_v2(
    z: torch.Tensor,
    weight_slab: Optional[torch.Tensor] = None,
    cublas_ws: Optional[torch.Tensor] = None,
    *,
    model_kind: int = int(ModelKind.DIFFUSION),
    op_flags: int = 0,
    n_blocks: int,
    h_s: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    extra_attn_bias: Optional[torch.Tensor] = None,
    seq_mask: Optional[torch.Tensor] = None,
    pair_mask: Optional[torch.Tensor] = None,
    source_layout: Optional[int] = None,
    z_channels: int = 0,
    proj_flags: int = 5,
    norm_kind: int = 0,
    mask_bias: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """V2.3 precompute per-block token pair biases (immutable raw-Z slab or precomputed modes).

    Accepts the legacy ``diff_precompute_biases`` call signature used by ``boltz2.py``.
    When ``source_layout`` is omitted and ``weight_slab`` is a V1 Pairformer slab (not
    tagged by :func:`bias_projection_pack_v2`) without ``SINGLE_PRECOMPUTED_BIAS``,
    dispatches cleanly to :func:`diff_precompute_biases` so existing callers remain safe.
    """
    precomp_in = bool(int(op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    if source_layout is None:
        if precomp_in:
            eff_layout = (
                2
                if (z.ndim == 4 and int(z.shape[0]) == int(n_blocks) and int(z.shape[1]) == int(h_s))
                else 1
            )
        else:
            eff_layout = 0
    else:
        eff_layout = int(source_layout)

    is_proj_v2_slab = bool(getattr(weight_slab, "_afm_bias_proj_v2", False))
    if (
        source_layout is None
        and eff_layout == 0
        and int(z_channels) == 0
        and not is_proj_v2_slab
        and weight_slab is not None
        and cublas_ws is not None
    ):
        return diff_precompute_biases(
            z,
            weight_slab,
            cublas_ws,
            model_kind=int(model_kind),
            op_flags=int(op_flags),
            n_blocks=int(n_blocks),
            h_s=int(h_s),
            eps_norm=float(eps_norm),
            use_e4m3=bool(use_e4m3),
            extra_attn_bias=extra_attn_bias,
            seq_mask=seq_mask,
        )

    if use_e4m3:
        _check_cuda_sm_requirement(z.device, min_arch=89, feature="diff_precompute_biases_v2(use_e4m3=True)")
    eff_cz = int(z_channels) if int(z_channels) > 0 else (int(z.shape[-1]) if eff_layout == 0 else 0)
    eff_mb = (
        float(mask_bias)
        if mask_bias is not None
        else (-1e6 if int(model_kind) in (int(ModelKind.BOLTZ2), int(ModelKind.BOLTZGEN)) else -1e9)
    )
    return torch.ops.ariax_formers.diff_precompute_biases_v2(
        z,
        weight_slab,
        extra_attn_bias,
        seq_mask,
        pair_mask,
        int(n_blocks),
        int(h_s),
        eff_cz,
        eff_layout,
        int(proj_flags),
        float(eps_norm),
        bool(use_e4m3),
        int(norm_kind),
        eff_mb,
    )


def _atom_transformer_ref(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    pair_bias_or_z: torch.Tensor,
    atom_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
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
) -> torch.Tensor:
    _ = (single_trans_hidden, attn_mask_bias)
    flags = int(op_flags)
    kv_chained = bool(flags & int(OpFlag.ATOM_KV_CHAINED))
    kv_parallel = bool(flags & int(OpFlag.ATOM_KV_PARALLEL))
    if kv_chained and kv_parallel:
        raise ValueError("ATOM_KV_CHAINED and ATOM_KV_PARALLEL are mutually exclusive")
    precomp_bias = bool(flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    double_gate = bool(flags & int(OpFlag.BOLTZGEN_DOUBLE_GATE))
    qk_norm = bool(flags & int(OpFlag.DIFF_QK_NORM))
    post_lnorm = bool(flags & int(OpFlag.DIFF_POST_LNORM))
    swiglu_swap_ab = bool(flags & int(OpFlag.DIFF_SWIGLU_SWAP_AB))

    bsz, n_atoms, _c_atom = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    nb = int(n_blocks)
    hs = int(h_s)
    ds = int(d_s)
    wq = int(w_q)
    wk = int(w_k)
    eff_w = (n_atoms + wq - 1) // wq
    k_offset = (wk - wq) // 2

    if s_cond.ndim == 2:
        sf = s_cond.unsqueeze(0).expand(bsz, -1, -1).float()
    elif s_cond.ndim == 3 and int(s_cond.shape[0]) == 1 and bsz > 1:
        sf = s_cond.expand(bsz, -1, -1).float()
    else:
        sf = s_cond.float()

    has_mask = atom_mask.numel() > 0
    if has_mask:
        if atom_mask.ndim == 1:
            mask_b = (atom_mask != 0).unsqueeze(0).expand(bsz, n_atoms)
        elif atom_mask.ndim == 2 and int(atom_mask.shape[0]) == 1 and bsz > 1:
            mask_b = (atom_mask != 0).expand(bsz, n_atoms)
        elif atom_mask.ndim == 2 and int(atom_mask.shape[0]) == bsz:
            mask_b = atom_mask != 0
        else:
            raise ValueError(f"Unsupported atom_mask shape {tuple(atom_mask.shape)}")
    else:
        mask_b = None

    q_arange = torch.arange(wq, device=a.device, dtype=torch.long)
    k_arange = torch.arange(wk, device=a.device, dtype=torch.long)
    scale = 1.0 / math.sqrt(float(ds))
    af = a.float()

    for i in range(nb):
        p = f"b{i}"
        q_x = _adaln_ref(af, sf, weights, f"{p}.apb.adaln", eps=eps_norm)
        if kv_chained:
            kv_x = _adaln_kv_ref(q_x, sf, weights, i, eps=eps_norm)
        elif kv_parallel:
            kv_x = _adaln_kv_ref(af, sf, weights, i, eps=eps_norm)
        else:
            kv_x = q_x

        q = _linear_f32(q_x, weights[f"{p}.apb.q.w"], weights.get(f"{p}.apb.q.b")).reshape(bsz, n_atoms, hs, ds)
        g = torch.sigmoid(
            _linear_f32(q_x, weights[f"{p}.apb.g.w"], weights.get(f"{p}.apb.g.b"))
        ).reshape(bsz, n_atoms, hs, ds)
        k = _linear_f32(kv_x, weights[f"{p}.apb.k.w"], weights.get(f"{p}.apb.k.b")).reshape(bsz, n_atoms, hs, ds)
        v = _linear_f32(kv_x, weights[f"{p}.apb.v.w"], weights.get(f"{p}.apb.v.b")).reshape(bsz, n_atoms, hs, ds)

        if qk_norm:
            qn_w = weights.get(f"{p}.apb.q_norm.w")
            qn_b = weights.get(f"{p}.apb.q_norm.b")
            kn_w = weights.get(f"{p}.apb.k_norm.w")
            kn_b = weights.get(f"{p}.apb.k_norm.b")
            q = _norm_f32(q, qn_w, qn_b, eps=eps_norm, has_offset=(qn_b is not None))
            k = _norm_f32(k, kn_w, kn_b, eps=eps_norm, has_offset=(kn_b is not None))

        if precomp_bias:
            pb = pair_bias_or_z.float()
            if pb.ndim == 5 and int(pb.shape[0]) == nb and int(pb.shape[1]) == eff_w and int(pb.shape[2]) == hs:
                bias_i = pb[i]  # [W, H, W_q, W_k]
            elif pb.ndim == 5 and int(pb.shape[0]) == 1 and int(pb.shape[-1]) == nb * hs:
                bias_i = pb[0].reshape(eff_w, wq, wk, nb, hs).permute(3, 0, 4, 1, 2)[i]
            elif pb.ndim == 4 and int(pb.shape[-1]) == nb * hs and int(pb.shape[0]) == eff_w:
                bias_i = pb.reshape(eff_w, wq, wk, nb, hs).permute(3, 0, 4, 1, 2)[i]
            elif pb.ndim == 4 and tuple(pb.shape) == (eff_w, hs, wq, wk):
                bias_i = pb
            else:
                raise ValueError(
                    f"Unsupported precomputed atom bias shape {tuple(pair_bias_or_z.shape)} "
                    f"for (n_blocks={nb}, W={eff_w}, H={hs}, W_q={wq}, W_k={wk})"
                )
        else:
            zp = pair_bias_or_z[0] if (pair_bias_or_z.ndim == 5 and int(pair_bias_or_z.shape[0]) == 1) else pair_bias_or_z
            ln_w = weights.get(f"{p}.apb.ln_z.w")
            ln_b = weights.get(f"{p}.apb.ln_z.b")
            zn = _norm_f32(zp, ln_w, ln_b, eps=eps_norm, has_offset=(ln_b is not None))
            bias_i = _linear_f32(zn, weights[f"{p}.apb.z.w"], weights.get(f"{p}.apb.z.b")).permute(0, 3, 1, 2)

        o_attn = torch.zeros((bsz, n_atoms, hs, ds), dtype=torch.float32, device=a.device)
        for w in range(eff_w):
            q_idx = q_arange + (w * wq)
            k_idx = k_arange + (w * wq - k_offset)
            q_valid = (q_idx >= 0) & (q_idx < n_atoms)
            k_valid = (k_idx >= 0) & (k_idx < n_atoms)
            q_safe = q_idx.clamp(0, n_atoms - 1)
            k_safe = k_idx.clamp(0, n_atoms - 1)
            if mask_b is not None:
                kv_valid_b = k_valid.unsqueeze(0) & mask_b[:, k_safe]  # [B, W_k]
            else:
                kv_valid_b = k_valid.unsqueeze(0).expand(bsz, wk)
            qb = q[:, q_safe]
            kb = torch.where(kv_valid_b.view(bsz, wk, 1, 1), k[:, k_safe], torch.zeros_like(k[:, k_safe]))
            vb = torch.where(kv_valid_b.view(bsz, wk, 1, 1), v[:, k_safe], torch.zeros_like(v[:, k_safe]))
            scores = torch.einsum("bqhd,bkhd->bhqk", qb, kb) * scale + bias_i[w].unsqueeze(0)
            scores = scores.masked_fill(~kv_valid_b.view(bsz, 1, 1, wk), float("-inf"))
            any_valid = kv_valid_b.any(dim=-1).view(bsz, 1, 1, 1)
            m = torch.where(any_valid, scores.amax(dim=-1, keepdim=True), torch.zeros((bsz, 1, 1, 1), dtype=torch.float32, device=a.device))
            ex = torch.exp(scores - m) * kv_valid_b.view(bsz, 1, 1, wk)
            denom = ex.sum(dim=-1, keepdim=True)
            probs = torch.where(denom > 0.0, ex / torch.where(denom > 0.0, denom, torch.ones_like(denom)), torch.zeros_like(ex))
            o_win = torch.einsum("bhqk,bkhd->bqhd", probs, vb) * g[:, q_safe]
            valid_pos = torch.nonzero(q_valid, as_tuple=False).flatten()
            if valid_pos.numel() > 0:
                o_attn[:, q_idx[valid_pos]] = o_win[:, valid_pos]

        attn_proj = _linear_f32(o_attn.reshape(bsz, n_atoms, hs * ds), weights[f"{p}.apb.o.w"], weights.get(f"{p}.apb.o.b"))
        og_attn = torch.sigmoid(_linear_f32(sf, weights[f"{p}.apb.og.w"], weights.get(f"{p}.apb.og.b")))
        af = af + attn_proj * og_attn

        t_in = _adaln_ref(af, sf, weights, f"{p}.ct.adaln", eps=eps_norm)
        t_out = _diff_cond_trans_ffn_ref(
            t_in, weights, f"{p}.ct", double_gate=double_gate, swiglu_swap_ab=swiglu_swap_ab
        )
        t_og = torch.sigmoid(_linear_f32(sf, weights[f"{p}.ct.og.w"], weights.get(f"{p}.ct.og.b")))
        af = af + t_out * t_og
        if post_lnorm:
            pl_w = weights.get(f"{p}.ct.post_ln.w")
            pl_b = weights.get(f"{p}.ct.post_ln.b")
            if pl_w is not None:
                af = _norm_f32(af, pl_w, pl_b, eps=eps_norm, has_offset=(pl_b is not None))
    return af.to(dtype=a.dtype)


@torch.library.custom_op(
    "ariax_formers::atom_transformer_fwd",
    mutates_args=(),
    schema=(
        "(Tensor a, Tensor s_cond, Tensor pair_bias_or_z, Tensor atom_mask, Tensor weight_slab, "
        "Tensor cublas_ws, int op_flags, int n_blocks, int h_s, int d_s, int w_q=32, int w_k=128, "
        "int single_trans_hidden=0, float eps_norm=1e-5, float attn_mask_bias=-1e9) -> Tensor"
    ),
)
def _atom_transformer_fwd_op(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    pair_bias_or_z: torch.Tensor,
    atom_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    w_q: int = 32,
    w_k: int = 128,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e9,
) -> torch.Tensor:
    ext = _maybe_cuda_ext(a)
    if ext is not None and hasattr(ext, "afm_torch_atom_transformer_fwd"):
        out = ext.afm_torch_atom_transformer_fwd(
            a, s_cond, pair_bias_or_z, atom_mask, weight_slab, cublas_ws,
            int(op_flags), int(n_blocks), int(h_s), int(d_s),
            int(w_q), int(w_k), int(single_trans_hidden),
            float(eps_norm), float(attn_mask_bias),
        )
        _record_native_pf_hit("atom_transformer_fwd", ext)
        return out
    _reject_mps_ref_slab(a.device)
    _, weights = unpack_ref_slab(weight_slab, device=a.device)
    return _atom_transformer_ref(
        a, s_cond, pair_bias_or_z, atom_mask, weights,
        op_flags=op_flags, n_blocks=n_blocks, h_s=h_s, d_s=d_s,
        w_q=w_q, w_k=w_k, single_trans_hidden=single_trans_hidden,
        eps_norm=eps_norm, attn_mask_bias=attn_mask_bias,
    )


@torch.library.register_fake("ariax_formers::atom_transformer_fwd")
def _atom_transformer_fwd_fake(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    pair_bias_or_z: torch.Tensor,
    atom_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    w_q: int = 32,
    w_k: int = 128,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e9,
) -> torch.Tensor:
    _ = (s_cond, pair_bias_or_z, atom_mask, weight_slab, cublas_ws, op_flags, n_blocks, h_s, d_s, w_q, w_k, single_trans_hidden, eps_norm, attn_mask_bias)
    return torch.empty_like(a)


def atom_transformer_fwd(
    a: torch.Tensor,
    s_cond: torch.Tensor,
    pair_bias_or_z: torch.Tensor,
    atom_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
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
) -> torch.Tensor:
    """Multi-block AF3 ``32x128`` windowed ``AtomTransformer`` (NONE/CHAINED/PARALLEL)."""
    return torch.ops.ariax_formers.atom_transformer_fwd(
        a, s_cond, pair_bias_or_z, atom_mask, weight_slab, cublas_ws,
        int(op_flags), int(n_blocks), int(h_s), int(d_s),
        int(w_q), int(w_k), int(single_trans_hidden),
        float(eps_norm), float(attn_mask_bias),
    )


def _apply_rope_interleaved_ref(
    x: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> torch.Tensor:
    bsz, n_tok, _n_head, d_s = x.shape
    half = d_s // 2
    cf = rope_cos.float()
    sf = rope_sin.float()
    if cf.ndim == 2:
        cf = cf.unsqueeze(0).expand(bsz, n_tok, -1)
        sf = sf.unsqueeze(0).expand(bsz, n_tok, -1)
    elif cf.ndim == 3 and int(cf.shape[0]) == 1 and bsz > 1:
        cf = cf.expand(bsz, n_tok, -1)
        sf = sf.expand(bsz, n_tok, -1)
    if int(cf.shape[-1]) == d_s:
        c = cf[..., ::2].unsqueeze(2)
        s = sf[..., ::2].unsqueeze(2)
    elif int(cf.shape[-1]) == half:
        c = cf.unsqueeze(2)
        s = sf.unsqueeze(2)
    else:
        raise ValueError(f"rope_cos last dim must be {half} or {d_s}, got shape {tuple(rope_cos.shape)}")
    xr = x.reshape(bsz, n_tok, _n_head, half, 2)
    x0 = xr[..., 0]
    x1 = xr[..., 1]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).reshape(bsz, n_tok, _n_head, d_s)


def _atom_swa_transformer_ref(
    a: torch.Tensor,
    mod_6way: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    atom_mask: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    half_window: int = 64,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    has_gate: bool = False,
    mod_silu: bool = False,
    zero_invalid_q: bool = False,
    rope_interleaved: bool = False,
    zero_invalid_attn_only: bool = False,
) -> torch.Tensor:
    _ = (single_trans_hidden, has_gate)
    if zero_invalid_q and zero_invalid_attn_only:
        raise ValueError("zero_invalid_q and zero_invalid_attn_only cannot both be true")
    flags = int(op_flags)
    qk_norm = bool(flags & int(OpFlag.DIFF_QK_NORM))
    use_rope = (rope_cos.numel() > 0 and rope_sin.numel() > 0)
    double_gate = bool(flags & int(OpFlag.BOLTZGEN_DOUBLE_GATE))
    swiglu_swap_ab = bool(flags & int(OpFlag.DIFF_SWIGLU_SWAP_AB))

    bsz, n_atoms, c_a = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    nb = int(n_blocks)
    hs = int(h_s)
    ds = int(d_s)
    hw = int(half_window)
    scale = 1.0 / math.sqrt(float(ds))

    has_mask = atom_mask.numel() > 0
    if has_mask:
        if atom_mask.ndim == 1:
            mask_b = (atom_mask != 0).unsqueeze(0).expand(bsz, n_atoms)
        elif atom_mask.ndim == 2 and int(atom_mask.shape[0]) == 1 and bsz > 1:
            mask_b = (atom_mask != 0).expand(bsz, n_atoms)
        else:
            mask_b = atom_mask != 0
    else:
        mask_b = None

    idx = torch.arange(n_atoms, device=a.device, dtype=torch.long)
    swa_mask = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= hw  # [N, N]
    xf = a.float()
    mf = F.silu(mod_6way.float()) if mod_silu else mod_6way.float()

    for i in range(nb):
        p = f"b{i}"
        if mf.ndim == 4:
            mi = mf[i]
        elif mf.ndim == 3 and nb == 1:
            mi = mf
        elif mf.ndim == 3 and int(mf.shape[0]) == nb:
            mi = mf[i].unsqueeze(0)
        else:
            raise ValueError(f"Unsupported mod_6way shape {tuple(mod_6way.shape)} for n_blocks={nb}")
        if mi.shape[0] == 1 and bsz > 1:
            mi = mi.expand(bsz, n_atoms, 6 * c_a)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mi.chunk(6, dim=-1)

        x_n = _norm_f32(xf, None, None, eps=eps_norm, has_offset=False, is_rms=True)
        x_m = x_n * (1.0 + scale_a) + shift_a

        q = _linear_f32(x_m, weights[f"{p}.apb.q.w"], weights.get(f"{p}.apb.q.b")).reshape(bsz, n_atoms, hs, ds)
        k = _linear_f32(x_m, weights[f"{p}.apb.k.w"], weights.get(f"{p}.apb.k.b")).reshape(bsz, n_atoms, hs, ds)
        v = _linear_f32(x_m, weights[f"{p}.apb.v.w"], weights.get(f"{p}.apb.v.b")).reshape(bsz, n_atoms, hs, ds)
        if qk_norm:
            qn_w = weights.get(f"{p}.apb.q_norm.w")
            kn_w = weights.get(f"{p}.apb.k_norm.w")
            q = _norm_f32(q, qn_w, None, eps=eps_norm, has_offset=False, is_rms=True)
            k = _norm_f32(k, kn_w, None, eps=eps_norm, has_offset=False, is_rms=True)
        if use_rope:
            rope_fn = _apply_rope_interleaved_ref if rope_interleaved else _apply_rope_ref
            q = rope_fn(q, rope_cos, rope_sin)
            k = rope_fn(k, rope_cos, rope_sin)

        if mask_b is not None:
            valid_k = swa_mask.unsqueeze(0) & mask_b.unsqueeze(1)  # [B, N_q, N_k]
            v_masked = torch.where(mask_b.view(bsz, n_atoms, 1, 1), v, torch.zeros_like(v))
            k_masked = torch.where(mask_b.view(bsz, n_atoms, 1, 1), k, torch.zeros_like(k))
        else:
            valid_k = swa_mask.unsqueeze(0).expand(bsz, n_atoms, n_atoms)
            v_masked = v
            k_masked = k

        scores = torch.einsum("bihd,bjhd->bhij", q, k_masked) * scale
        scores = scores.masked_fill(~valid_k.unsqueeze(1), float("-inf"))
        any_v = valid_k.any(dim=-1, keepdim=True).unsqueeze(1)  # [B, 1, N, 1]
        m = torch.where(any_v, scores.amax(dim=-1, keepdim=True), torch.zeros((bsz, 1, n_atoms, 1), dtype=torch.float32, device=a.device))
        ex = torch.exp(scores - m) * valid_k.unsqueeze(1)
        denom = ex.sum(dim=-1, keepdim=True)
        probs = torch.where(denom > 0.0, ex / torch.where(denom > 0.0, denom, torch.ones_like(denom)), torch.zeros_like(ex))
        attn_out = torch.einsum("bhij,bjhd->bihd", probs, v_masked)
        if (zero_invalid_q or zero_invalid_attn_only) and mask_b is not None:
            attn_out = torch.where(mask_b.view(bsz, n_atoms, 1, 1), attn_out, torch.zeros_like(attn_out))
        if f"{p}.apb.g.w" in weights:
            g = torch.sigmoid(_linear_f32(x_m, weights[f"{p}.apb.g.w"], weights.get(f"{p}.apb.g.b"))).reshape(bsz, n_atoms, hs, ds)
            attn_out = attn_out * g
        o = _linear_f32(attn_out.reshape(bsz, n_atoms, hs * ds), weights[f"{p}.apb.o.w"], weights.get(f"{p}.apb.o.b"))
        if zero_invalid_attn_only and mask_b is not None:
            o = torch.where(mask_b.unsqueeze(-1), o, torch.zeros_like(o))
        xf = xf + gate_a * o

        h_n = _norm_f32(xf, None, None, eps=eps_norm, has_offset=False, is_rms=True)
        h_m = h_n * (1.0 + scale_f) + shift_f
        f_out = _diff_cond_trans_ffn_ref(
            h_m, weights, f"{p}.ct", double_gate=double_gate, swiglu_swap_ab=swiglu_swap_ab
        )
        xf = xf + gate_f * f_out
    return xf.to(dtype=a.dtype)


@torch.library.custom_op(
    "ariax_formers::atom_swa_transformer_fwd",
    mutates_args=(),
    schema=(
        "(Tensor a, Tensor mod_6way, Tensor rope_cos, Tensor rope_sin, Tensor atom_mask, "
        "Tensor weight_slab, Tensor cublas_ws, int op_flags, int n_blocks, int h_s, int d_s, "
        "int half_window=64, int single_trans_hidden=0, float eps_norm=1e-5, "
        "bool has_gate=False, bool mod_silu=False, bool zero_invalid_q=False, "
        "bool rope_interleaved=False, bool zero_invalid_attn_only=False) -> Tensor"
    ),
)
def _atom_swa_transformer_fwd_op(
    a: torch.Tensor,
    mod_6way: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    atom_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    half_window: int = 64,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    has_gate: bool = False,
    mod_silu: bool = False,
    zero_invalid_q: bool = False,
    rope_interleaved: bool = False,
    zero_invalid_attn_only: bool = False,
) -> torch.Tensor:
    if zero_invalid_q and zero_invalid_attn_only:
        raise ValueError("zero_invalid_q and zero_invalid_attn_only cannot both be true")
    ext = _maybe_cuda_ext(a)
    if ext is not None and hasattr(ext, "afm_torch_atom_swa_transformer_fwd"):
        rc_arg = rope_cos
        rs_arg = rope_sin
        if rope_interleaved and rope_cos.numel() > 0 and int(rope_cos.shape[-1]) == int(d_s):
            if (int(d_s) & 1) != 0:
                raise ValueError(f"interleaved RoPE requires even d_s, got {d_s}")
            rc_arg = rope_cos[..., ::2].contiguous()
            rs_arg = rope_sin[..., ::2].contiguous()
        if zero_invalid_attn_only:
            out = ext.afm_torch_atom_swa_transformer_fwd(
                a, mod_6way, rc_arg, rs_arg, atom_mask, weight_slab, cublas_ws,
                int(op_flags), int(n_blocks), int(h_s), int(d_s),
                int(half_window), int(single_trans_hidden), float(eps_norm),
                bool(has_gate), bool(mod_silu), bool(zero_invalid_q),
                bool(rope_interleaved), bool(zero_invalid_attn_only),
            )
        elif has_gate or mod_silu or zero_invalid_q or rope_interleaved:
            out = ext.afm_torch_atom_swa_transformer_fwd(
                a, mod_6way, rc_arg, rs_arg, atom_mask, weight_slab, cublas_ws,
                int(op_flags), int(n_blocks), int(h_s), int(d_s),
                int(half_window), int(single_trans_hidden), float(eps_norm),
                bool(has_gate), bool(mod_silu), bool(zero_invalid_q), bool(rope_interleaved),
            )
        else:
            out = ext.afm_torch_atom_swa_transformer_fwd(
                a, mod_6way, rc_arg, rs_arg, atom_mask, weight_slab, cublas_ws,
                int(op_flags), int(n_blocks), int(h_s), int(d_s),
                int(half_window), int(single_trans_hidden), float(eps_norm),
            )
        _record_native_pf_hit("atom_swa_transformer_fwd", ext)
        return out
    _reject_mps_ref_slab(a.device)
    _, weights = unpack_ref_slab(weight_slab, device=a.device)
    return _atom_swa_transformer_ref(
        a, mod_6way, rope_cos, rope_sin, atom_mask, weights,
        op_flags=op_flags, n_blocks=n_blocks, h_s=h_s, d_s=d_s,
        half_window=half_window, single_trans_hidden=single_trans_hidden,
        eps_norm=eps_norm,
        has_gate=has_gate, mod_silu=mod_silu,
        zero_invalid_q=zero_invalid_q, rope_interleaved=rope_interleaved,
        zero_invalid_attn_only=zero_invalid_attn_only,
    )


@torch.library.register_fake("ariax_formers::atom_swa_transformer_fwd")
def _atom_swa_transformer_fwd_fake(
    a: torch.Tensor,
    mod_6way: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    atom_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    half_window: int = 64,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    has_gate: bool = False,
    mod_silu: bool = False,
    zero_invalid_q: bool = False,
    rope_interleaved: bool = False,
    zero_invalid_attn_only: bool = False,
) -> torch.Tensor:
    _ = (mod_6way, rope_cos, rope_sin, atom_mask, weight_slab, cublas_ws, op_flags, n_blocks, h_s, d_s, half_window, single_trans_hidden, eps_norm, has_gate, mod_silu, zero_invalid_q, rope_interleaved, zero_invalid_attn_only)
    return torch.empty_like(a)


def atom_swa_transformer_fwd(
    a: torch.Tensor,
    mod_6way: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    atom_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    *,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    half_window: int = 64,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    has_gate: bool = False,
    mod_silu: bool = False,
    zero_invalid_q: bool = False,
    rope_interleaved: bool = False,
    zero_invalid_attn_only: bool = False,
) -> torch.Tensor:
    """Multi-block ESMFold2 ``+-64`` SWA + 3D RoPE + 6-way adaLN-Zero atom stack."""
    return torch.ops.ariax_formers.atom_swa_transformer_fwd(
        a, mod_6way, rope_cos, rope_sin, atom_mask, weight_slab, cublas_ws,
        int(op_flags), int(n_blocks), int(h_s), int(d_s),
        int(half_window), int(single_trans_hidden), float(eps_norm),
        bool(has_gate), bool(mod_silu), bool(zero_invalid_q),
        bool(rope_interleaved), bool(zero_invalid_attn_only),
    )


def _kabsch_align_ref(
    x_src: torch.Tensor,
    x_tgt: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    squeezed = x_src.ndim == 2
    src = x_src.unsqueeze(0) if squeezed else x_src
    tgt = x_tgt.unsqueeze(0) if x_tgt.ndim == 2 else x_tgt
    if src.ndim != 3 or src.shape[-1] != 3 or tuple(tgt.shape) != tuple(src.shape):
        raise ValueError(
            f"kabsch_align_fwd expects matching [B, N, 3] tensors, got {tuple(x_src.shape)} and {tuple(x_tgt.shape)}"
        )
    bsz, n_pts, _ = src.shape
    w = weights.to(dtype=torch.float64).clamp_min(0.0)
    if w.ndim == 1:
        w = w.unsqueeze(0).expand(bsz, n_pts)
    elif w.ndim == 2 and int(w.shape[0]) == 1 and bsz > 1:
        w = w.expand(bsz, n_pts)
    if tuple(w.shape) != (bsz, n_pts):
        raise ValueError(f"kabsch_align_fwd weights shape {tuple(weights.shape)} incompatible with ({bsz}, {n_pts})")

    src64 = src.to(dtype=torch.float64)
    tgt64 = tgt.to(dtype=torch.float64)
    w_sum = w.sum(dim=-1, keepdim=True)  # [B, 1]
    valid_b = w_sum > 1e-12
    safe_sum = torch.where(valid_b, w_sum, torch.ones_like(w_sum))
    w3 = w.unsqueeze(-1)
    mu_src = (w3 * src64).sum(dim=1, keepdim=True) / safe_sum.unsqueeze(-1)
    mu_tgt = (w3 * tgt64).sum(dim=1, keepdim=True) / safe_sum.unsqueeze(-1)
    p = src64 - mu_src
    q = tgt64 - mu_tgt

    # H = P^T diag(w) Q = U S V^T -> row-vector rotation R_row = U diag(1, 1, det(VU^T)) V^T
    h_mat = torch.einsum("bni,bnj->bij", w3 * p, q)
    u, _s, vh = torch.linalg.svd(h_mat, full_matrices=True)
    r_raw = torch.matmul(u, vh)
    det_r = torch.linalg.det(r_raw)
    sign_z = torch.where(det_r < 0.0, -torch.ones_like(det_r), torch.ones_like(det_r))
    d_diag = torch.stack(
        (torch.ones_like(sign_z), torch.ones_like(sign_z), sign_z), dim=-1
    )
    r_row = torch.matmul(u * d_diag.unsqueeze(1), vh)
    aligned = torch.matmul(p, r_row) + mu_tgt
    aligned = torch.where(valid_b.unsqueeze(-1), aligned, src64)
    out = aligned.to(dtype=torch.float32)
    return out.squeeze(0) if squeezed else out


@torch.library.custom_op(
    "ariax_formers::kabsch_align_fwd",
    mutates_args=(),
    schema="(Tensor x_src, Tensor x_tgt, Tensor weights) -> Tensor",
)
def kabsch_align_fwd(
    x_src: torch.Tensor,
    x_tgt: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Exact FP64-SVD weighted rigid alignment (``det(R) = +1``, FP32 output)."""
    ext = _maybe_cuda_ext(x_src)
    if ext is not None and hasattr(ext, "afm_torch_kabsch_align_fwd"):
        out = ext.afm_torch_kabsch_align_fwd(x_src, x_tgt, weights)
        _record_native_pf_hit("kabsch_align_fwd", ext)
        return out
    return _kabsch_align_ref(x_src, x_tgt, weights)


@torch.library.register_fake("ariax_formers::kabsch_align_fwd")
def _kabsch_align_fwd_fake(
    x_src: torch.Tensor,
    x_tgt: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    _ = (x_tgt, weights)
    return torch.empty(x_src.shape, dtype=torch.float32, device=x_src.device)


def _diff_edm_step_update_ref(
    x: torch.Tensor,
    x_denoised: torch.Tensor,
    noise: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    *,
    gamma0: float,
    gamma_min: float,
    noise_scale: float,
    step_scale: float,
    gamma_policy: int = 0,
) -> torch.Tensor:
    idx = step_idx.to(device=sigma_sched.device, dtype=torch.long).reshape(())
    sched = sigma_sched.to(dtype=torch.float32)
    c_tau = sched.index_select(0, idx.view(1)).reshape(())
    sigma_t = sched.index_select(0, (idx + 1).view(1)).reshape(())
    gamma_ref = sigma_t if int(gamma_policy) == 1 else c_tau
    gamma = torch.where(
        gamma_ref > float(gamma_min),
        torch.tensor(float(gamma0), dtype=torch.float32, device=sched.device),
        torch.tensor(0.0, dtype=torch.float32, device=sched.device),
    )
    t_hat = c_tau * (1.0 + gamma)
    noise_std = torch.sqrt(torch.clamp(t_hat * t_hat - c_tau * c_tau, min=0.0))
    xf = x.to(dtype=torch.float32)
    xdf = x_denoised.to(dtype=torch.float32)
    nf = noise.to(dtype=torch.float32) if noise.numel() > 0 else torch.zeros_like(xf)
    x_noisy = xf + float(noise_scale) * noise_std.to(device=xf.device) * nf
    inv_t_hat = torch.where(
        t_hat > 0.0,
        1.0 / torch.where(t_hat > 0.0, t_hat, torch.ones_like(t_hat)),
        torch.zeros_like(t_hat),
    ).to(device=xf.device)
    delta = (x_noisy - xdf) * inv_t_hat
    dt = (sigma_t - t_hat).to(device=xf.device)
    return x_noisy + float(step_scale) * dt * delta


@torch.library.custom_op(
    "ariax_formers::diff_edm_step_update",
    mutates_args=(),
    schema=(
        "(Tensor x, Tensor x_denoised, Tensor noise, Tensor sigma_sched, Tensor step_idx, "
        "float gamma0=0.8, float gamma_min=1.0, float noise_scale=1.003, float step_scale=1.5, "
        "int gamma_policy=0) -> Tensor"
    ),
)
def _diff_edm_step_update_op(
    x: torch.Tensor,
    x_denoised: torch.Tensor,
    noise: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
) -> torch.Tensor:
    ext = _maybe_cuda_ext(x)
    if ext is not None and hasattr(ext, "afm_torch_diff_edm_step_update"):
        if int(gamma_policy) != 0:
            out = ext.afm_torch_diff_edm_step_update(
                x, x_denoised, noise, sigma_sched, step_idx,
                float(gamma0), float(gamma_min), float(noise_scale), float(step_scale),
                int(gamma_policy),
            )
        else:
            out = ext.afm_torch_diff_edm_step_update(
                x, x_denoised, noise, sigma_sched, step_idx,
                float(gamma0), float(gamma_min), float(noise_scale), float(step_scale),
            )
        _record_native_pf_hit("diff_edm_step_update", ext)
        return out
    return _diff_edm_step_update_ref(
        x, x_denoised, noise, sigma_sched, step_idx,
        gamma0=gamma0, gamma_min=gamma_min, noise_scale=noise_scale, step_scale=step_scale,
        gamma_policy=gamma_policy,
    )


@torch.library.register_fake("ariax_formers::diff_edm_step_update")
def _diff_edm_step_update_fake(
    x: torch.Tensor,
    x_denoised: torch.Tensor,
    noise: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
) -> torch.Tensor:
    _ = (x_denoised, noise, sigma_sched, step_idx, gamma0, gamma_min, noise_scale, step_scale, gamma_policy)
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)


def diff_edm_step_update(
    x: torch.Tensor,
    x_denoised: torch.Tensor,
    noise: Optional[torch.Tensor],
    sigma_sched: torch.Tensor,
    step_idx: int | torch.Tensor,
    *,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
) -> torch.Tensor:
    """Zero-sync EDM denoising step update in FP32."""
    idx_t = (
        step_idx
        if isinstance(step_idx, torch.Tensor)
        else torch.tensor(int(step_idx), dtype=torch.int64, device=sigma_sched.device)
    )
    noise_t = noise if noise is not None else torch.empty((0,), dtype=torch.float32, device=x.device)
    return torch.ops.ariax_formers.diff_edm_step_update(
        x, x_denoised, noise_t, sigma_sched, idx_t,
        float(gamma0), float(gamma_min), float(noise_scale), float(step_scale),
        int(gamma_policy),
    )


def _diff_edm_pre_v2_ref(
    x: torch.Tensor,
    noise: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    aug_rot: torch.Tensor,
    aug_trans: torch.Tensor,
    atom_weights: torch.Tensor,
    *,
    gamma0: float,
    gamma_min: float,
    noise_scale: float,
    gamma_policy: int = 0,
    center: bool = False,
    sigma_data: float = 0.0,
    seed_k0: int = 0,
    seed_k1: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (seed_k0, seed_k1)
    idx = step_idx.to(device=sigma_sched.device, dtype=torch.long).reshape(())
    sched = sigma_sched.to(dtype=torch.float32)
    c_tau = sched.index_select(0, idx.view(1)).reshape(())
    sigma_t = sched.index_select(0, (idx + 1).view(1)).reshape(())
    gamma_ref = sigma_t if int(gamma_policy) == 1 else c_tau
    gamma = torch.where(
        gamma_ref > float(gamma_min),
        torch.tensor(float(gamma0), dtype=torch.float32, device=sched.device),
        torch.tensor(0.0, dtype=torch.float32, device=sched.device),
    )
    t_hat = c_tau * (1.0 + gamma)
    noise_std = torch.sqrt(torch.clamp(t_hat * t_hat - c_tau * c_tau, min=0.0))
    xf = x.to(dtype=torch.float32)
    has_rot = aug_rot.numel() > 0
    has_trans = aug_trans.numel() > 0
    if center or has_rot or has_trans:
        squeezed = xf.ndim == 2
        if not (squeezed or xf.ndim == 3) or xf.shape[-1] != 3:
            raise ValueError(f"diff_edm_pre_v2 expects [N, 3] or [B, N, 3] for SE(3) aug/center, got {tuple(xf.shape)}")
        x3 = xf.unsqueeze(0) if squeezed else xf
        bsz, n_pts, _ = x3.shape
        if center:
            if atom_weights.numel() > 0:
                wf = atom_weights.to(device=x3.device, dtype=torch.float64)
                if wf.ndim == 1:
                    wf = wf.unsqueeze(0).expand(bsz, n_pts)
                wsum = wf.sum(dim=1, keepdim=True)
                inv_w = torch.where(wsum > 0.0, 1.0 / torch.where(wsum > 0.0, wsum, torch.ones_like(wsum)), torch.zeros_like(wsum))
                mean = (x3.double() * wf.unsqueeze(-1)).sum(dim=1, keepdim=True) * inv_w.unsqueeze(-1)
            else:
                mean = x3.double().mean(dim=1, keepdim=True)
            x3 = (x3.double() - mean).float()
        if has_rot:
            rf = aug_rot.to(device=x3.device, dtype=torch.float32)
            if rf.ndim == 2:
                rf = rf.unsqueeze(0).expand(bsz, 3, 3)
            x3 = torch.matmul(x3, rf.transpose(-1, -2))
        if has_trans:
            tf = aug_trans.to(device=x3.device, dtype=torch.float32)
            if tf.ndim == 1:
                tf = tf.unsqueeze(0).expand(bsz, 3)
            x3 = x3 + tf.unsqueeze(1)
        xf = x3.squeeze(0) if squeezed else x3
    eff_ns = float(noise_scale) if noise.numel() > 0 else 0.0
    if noise.numel() > 0 and eff_ns > 0.0:
        nf = noise.to(device=xf.device, dtype=torch.float32)
        x_aug = xf + eff_ns * noise_std.to(device=xf.device) * nf
    else:
        x_aug = xf.clone()
    t_hat_dev = t_hat.to(device=xf.device, dtype=torch.float32).reshape(1)
    if float(sigma_data) > 0.0:
        sd = float(sigma_data)
        c_in = torch.rsqrt(t_hat_dev * t_hat_dev + sd * sd)
        x_noisy_in = x_aug * c_in
    else:
        x_noisy_in = x_aug.clone()
    return x_noisy_in, x_aug, t_hat_dev


@torch.library.custom_op(
    "ariax_formers::diff_edm_pre_v2",
    mutates_args=(),
    schema=(
        "(Tensor x, Tensor noise, Tensor sigma_sched, Tensor step_idx, "
        "Tensor aug_rot, Tensor aug_trans, Tensor atom_weights, "
        "float gamma0=0.8, float gamma_min=1.0, float noise_scale=1.003, "
        "int gamma_policy=0, bool center=False, float sigma_data=0.0, "
        "int seed_k0=0, int seed_k1=0) -> (Tensor, Tensor, Tensor)"
    ),
)
def _diff_edm_pre_v2_op(
    x: torch.Tensor,
    noise: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    aug_rot: torch.Tensor,
    aug_trans: torch.Tensor,
    atom_weights: torch.Tensor,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    gamma_policy: int = 0,
    center: bool = False,
    sigma_data: float = 0.0,
    seed_k0: int = 0,
    seed_k1: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = _maybe_cuda_ext(x)
    if ext is not None and hasattr(ext, "afm_torch_diff_edm_pre_v2"):
        out = ext.afm_torch_diff_edm_pre_v2(
            x, noise, sigma_sched, step_idx, aug_rot, aug_trans, atom_weights,
            float(gamma0), float(gamma_min), float(noise_scale), int(gamma_policy),
            bool(center), float(sigma_data), int(seed_k0), int(seed_k1),
        )
        _record_native_pf_hit("diff_edm_pre_v2", ext)
        return out
    return _diff_edm_pre_v2_ref(
        x, noise, sigma_sched, step_idx, aug_rot, aug_trans, atom_weights,
        gamma0=gamma0, gamma_min=gamma_min, noise_scale=noise_scale,
        gamma_policy=gamma_policy, center=center, sigma_data=sigma_data,
        seed_k0=seed_k0, seed_k1=seed_k1,
    )


@torch.library.register_fake("ariax_formers::diff_edm_pre_v2")
def _diff_edm_pre_v2_fake(
    x: torch.Tensor,
    noise: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    aug_rot: torch.Tensor,
    aug_trans: torch.Tensor,
    atom_weights: torch.Tensor,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    gamma_policy: int = 0,
    center: bool = False,
    sigma_data: float = 0.0,
    seed_k0: int = 0,
    seed_k1: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (noise, sigma_sched, step_idx, aug_rot, aug_trans, atom_weights,
         gamma0, gamma_min, noise_scale, gamma_policy, center, sigma_data, seed_k0, seed_k1)
    return (
        torch.empty(x.shape, dtype=torch.float32, device=x.device),
        torch.empty(x.shape, dtype=torch.float32, device=x.device),
        torch.empty((1,), dtype=torch.float32, device=x.device),
    )


def diff_edm_pre_v2(
    x: torch.Tensor,
    noise: Optional[torch.Tensor],
    sigma_sched: torch.Tensor,
    step_idx: int | torch.Tensor,
    *,
    aug_rot: Optional[torch.Tensor] = None,
    aug_trans: Optional[torch.Tensor] = None,
    atom_weights: Optional[torch.Tensor] = None,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    gamma_policy: int = 0,
    center: bool = False,
    sigma_data: float = 0.0,
    seed_k0: int = 0,
    seed_k1: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture-safe split EDM V2 PRE step: returns ``(x_noisy_in, x_aug, t_hat)``."""
    idx_t = (
        step_idx
        if isinstance(step_idx, torch.Tensor)
        else torch.full((), int(step_idx), dtype=torch.int32, device=sigma_sched.device)
    )
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=x.device)
    noise_t = noise if noise is not None else empty_f32
    rot_t = aug_rot if aug_rot is not None else empty_f32
    trans_t = aug_trans if aug_trans is not None else empty_f32
    w_t = atom_weights if atom_weights is not None else empty_f32
    return torch.ops.ariax_formers.diff_edm_pre_v2(
        x, noise_t, sigma_sched, idx_t, rot_t, trans_t, w_t,
        float(gamma0), float(gamma_min), float(noise_scale), int(gamma_policy),
        bool(center), float(sigma_data), int(seed_k0), int(seed_k1),
    )


def _diff_edm_post_v2_ref(
    x_aug: torch.Tensor,
    x_denoised: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    align_weights: torch.Tensor,
    *,
    gamma0: float,
    gamma_min: float,
    step_scale: float,
    gamma_policy: int = 0,
    do_kabsch: bool = False,
) -> torch.Tensor:
    idx = step_idx.to(device=sigma_sched.device, dtype=torch.long).reshape(())
    sched = sigma_sched.to(dtype=torch.float32)
    c_tau = sched.index_select(0, idx.view(1)).reshape(())
    sigma_t = sched.index_select(0, (idx + 1).view(1)).reshape(())
    gamma_ref = sigma_t if int(gamma_policy) == 1 else c_tau
    gamma = torch.where(
        gamma_ref > float(gamma_min),
        torch.tensor(float(gamma0), dtype=torch.float32, device=sched.device),
        torch.tensor(0.0, dtype=torch.float32, device=sched.device),
    )
    t_hat = c_tau * (1.0 + gamma)
    xf = x_aug.to(dtype=torch.float32)
    xdf = x_denoised.to(dtype=torch.float32)
    if do_kabsch:
        w_opt = (
            align_weights
            if align_weights.numel() > 0
            else torch.ones(xf.shape[:-1], dtype=torch.float32, device=xf.device)
        )
        xdf = _kabsch_align_ref(xdf, xf, w_opt)
    inv_t_hat = torch.where(
        t_hat > 0.0,
        1.0 / torch.where(t_hat > 0.0, t_hat, torch.ones_like(t_hat)),
        torch.zeros_like(t_hat),
    ).to(device=xf.device)
    delta = (xf - xdf) * inv_t_hat
    dt = (sigma_t - t_hat).to(device=xf.device)
    return xf + float(step_scale) * dt * delta


@torch.library.custom_op(
    "ariax_formers::diff_edm_post_v2",
    mutates_args=(),
    schema=(
        "(Tensor x_aug, Tensor x_denoised, Tensor sigma_sched, Tensor step_idx, "
        "Tensor align_weights, float gamma0=0.8, float gamma_min=1.0, float step_scale=1.5, "
        "int gamma_policy=0, bool do_kabsch=False) -> Tensor"
    ),
)
def _diff_edm_post_v2_op(
    x_aug: torch.Tensor,
    x_denoised: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    align_weights: torch.Tensor,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
    do_kabsch: bool = False,
) -> torch.Tensor:
    ext = _maybe_cuda_ext(x_aug)
    if ext is not None and hasattr(ext, "afm_torch_diff_edm_post_v2"):
        out = ext.afm_torch_diff_edm_post_v2(
            x_aug, x_denoised, sigma_sched, step_idx, align_weights,
            float(gamma0), float(gamma_min), float(step_scale),
            int(gamma_policy), bool(do_kabsch),
        )
        _record_native_pf_hit("diff_edm_post_v2", ext)
        return out
    return _diff_edm_post_v2_ref(
        x_aug, x_denoised, sigma_sched, step_idx, align_weights,
        gamma0=gamma0, gamma_min=gamma_min, step_scale=step_scale,
        gamma_policy=gamma_policy, do_kabsch=do_kabsch,
    )


@torch.library.register_fake("ariax_formers::diff_edm_post_v2")
def _diff_edm_post_v2_fake(
    x_aug: torch.Tensor,
    x_denoised: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: torch.Tensor,
    align_weights: torch.Tensor,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
    do_kabsch: bool = False,
) -> torch.Tensor:
    _ = (x_denoised, sigma_sched, step_idx, align_weights, gamma0, gamma_min, step_scale, gamma_policy, do_kabsch)
    return torch.empty(x_aug.shape, dtype=torch.float32, device=x_aug.device)


def diff_edm_post_v2(
    x_aug: torch.Tensor,
    x_denoised: torch.Tensor,
    sigma_sched: torch.Tensor,
    step_idx: int | torch.Tensor,
    *,
    align_weights: Optional[torch.Tensor] = None,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
    do_kabsch: bool = False,
) -> torch.Tensor:
    """Capture-safe split EDM V2 POST step: optional Kabsch + Euler velocity update."""
    idx_t = (
        step_idx
        if isinstance(step_idx, torch.Tensor)
        else torch.full((), int(step_idx), dtype=torch.int32, device=sigma_sched.device)
    )
    w_t = align_weights if align_weights is not None else torch.empty((0,), dtype=torch.float32, device=x_aug.device)
    return torch.ops.ariax_formers.diff_edm_post_v2(
        x_aug, x_denoised, sigma_sched, idx_t, w_t,
        float(gamma0), float(gamma_min), float(step_scale),
        int(gamma_policy), bool(do_kabsch),
    )


# ---------------------------------------------------------------------------
# Wave 12 Track C MPNN custom_ops (ProteinMPNN / SolubleMPNN / LigandMPNN)
# ---------------------------------------------------------------------------

_MPNN_FLAG_SHARED_GRAPH = 1 << 0
_MPNN_FLAG_TIE_GROUPS = 1 << 1
_MPNN_FLAG_SIMULTANEOUS_GROUPS = 1 << 2
_MPNN_FLAG_EXTERNAL_NOISE = 1 << 3
_MPNN_FLAG_RETURN_LOG_PROBS = 1 << 5
_MPNN_FLAG_RETURN_PROBS = 1 << 6
_MPNN_FLAG_FAST_BF16 = 1 << 7


def _u64_seed(v: int) -> int:
    return int(v) & 0xFFFFFFFFFFFFFFFF


def _mpnn_omit_u8(omit_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if omit_mask is None or omit_mask.numel() == 0:
        return None
    if omit_mask.dtype == torch.uint8:
        return omit_mask.contiguous()
    return omit_mask.to(dtype=torch.uint8).contiguous()


@torch.library.custom_op(
    "ariax_formers::mpnn_encode_fwd",
    mutates_args=(),
    schema=(
        "(Tensor slab, Tensor X_backbone, Tensor mask, Tensor residue_idx, Tensor chain_labels, "
        "int k_neighbors=48, int flags=0, float scale=30.0, float eps=1e-5) -> (Tensor, Tensor, Tensor)"
    ),
)
def mpnn_encode_fwd(
    slab: torch.Tensor,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    residue_idx: torch.Tensor,
    chain_labels: torch.Tensor,
    k_neighbors: int = 48,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = _maybe_cuda_ext(X_backbone)
    if ext is not None and hasattr(ext, "afm_torch_mpnn_encode_fwd"):
        out = ext.afm_torch_mpnn_encode_fwd(
            slab, X_backbone.float().contiguous(), mask.float().contiguous(),
            residue_idx.to(torch.int32).contiguous(), chain_labels.to(torch.int32).contiguous(),
            int(k_neighbors), int(flags), float(scale), float(eps),
        )
        _record_native_pf_hit("mpnn_encode_fwd", ext)
        return out
    from ariax_formers.plugins import mpnn as _mpnn

    is_bf16 = bool(int(flags) & _MPNN_FLAG_FAST_BF16)
    h_v, h_e, e_idx = _mpnn.mpnn_encode_ref(
        slab, X_backbone, mask, residue_idx, chain_labels,
        k_neighbors=int(k_neighbors), is_bf16=is_bf16, scale=float(scale), eps=float(eps),
    )
    act_dt = torch.bfloat16 if is_bf16 else torch.float32
    return h_v.to(dtype=act_dt), h_e.to(dtype=act_dt), e_idx.to(dtype=torch.int32)


@torch.library.register_fake("ariax_formers::mpnn_encode_fwd")
def _mpnn_encode_fwd_fake(
    slab: torch.Tensor,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    residue_idx: torch.Tensor,
    chain_labels: torch.Tensor,
    k_neighbors: int = 48,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (slab, mask, residue_idx, chain_labels, scale, eps)
    gsz, seq_len = int(X_backbone.shape[0]), int(X_backbone.shape[1])
    k_eff = min(int(k_neighbors), seq_len)
    act_dt = torch.bfloat16 if (int(flags) & _MPNN_FLAG_FAST_BF16) else torch.float32
    dev = X_backbone.device
    return (
        torch.empty((gsz, seq_len, 128), dtype=act_dt, device=dev),
        torch.empty((gsz, seq_len, k_eff, 128), dtype=act_dt, device=dev),
        torch.empty((gsz, seq_len, k_eff), dtype=torch.int32, device=dev),
    )


@torch.library.custom_op(
    "ariax_formers::mpnn_decode_sample_fwd",
    mutates_args=(),
    schema=(
        "(Tensor slab, Tensor h_V_enc, Tensor h_E_enc, Tensor E_idx, Tensor mask, "
        "Tensor chain_mask, Tensor S_true, Tensor? decoding_order=None, "
        "Tensor? bias_per_res=None, Tensor? temperature_per_res=None, "
        "Tensor? omit_mask=None, Tensor? group_offsets=None, Tensor? group_nodes=None, "
        "Tensor? group_weights=None, Tensor? external_u_or_gumbel=None, "
        "int seed=0, int rng_offset=0, int sample_mode=0, int flags=0, "
        "float scale=30.0, float eps=1e-5) -> (Tensor, Tensor, Tensor)"
    ),
)
def mpnn_decode_sample_fwd(
    slab: torch.Tensor,
    h_V_enc: torch.Tensor,
    h_E_enc: torch.Tensor,
    E_idx: torch.Tensor,
    mask: torch.Tensor,
    chain_mask: torch.Tensor,
    S_true: torch.Tensor,
    decoding_order: Optional[torch.Tensor] = None,
    bias_per_res: Optional[torch.Tensor] = None,
    temperature_per_res: Optional[torch.Tensor] = None,
    omit_mask: Optional[torch.Tensor] = None,
    group_offsets: Optional[torch.Tensor] = None,
    group_nodes: Optional[torch.Tensor] = None,
    group_weights: Optional[torch.Tensor] = None,
    external_u_or_gumbel: Optional[torch.Tensor] = None,
    seed: int = 0,
    rng_offset: int = 0,
    sample_mode: int = 0,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = _maybe_cuda_ext(S_true)
    if ext is not None and hasattr(ext, "afm_torch_mpnn_decode_sample_fwd"):
        out = ext.afm_torch_mpnn_decode_sample_fwd(
            slab, h_V_enc.contiguous(), h_E_enc.contiguous(),
            E_idx.to(torch.int32).contiguous(), mask.float().contiguous(),
            chain_mask.float().contiguous(), S_true.to(torch.int32).contiguous(),
            decoding_order.to(torch.int32).contiguous() if decoding_order is not None else None,
            bias_per_res.float().contiguous() if bias_per_res is not None else None,
            temperature_per_res.float().contiguous() if temperature_per_res is not None else None,
            _mpnn_omit_u8(omit_mask),
            group_offsets.to(torch.int32).contiguous() if group_offsets is not None else None,
            group_nodes.to(torch.int32).contiguous() if group_nodes is not None else None,
            group_weights.float().contiguous() if group_weights is not None else None,
            external_u_or_gumbel.float().contiguous() if external_u_or_gumbel is not None else None,
            _u64_seed(seed), _u64_seed(rng_offset), int(sample_mode), int(flags),
            float(scale), float(eps),
        )
        _record_native_pf_hit("mpnn_decode_sample_fwd", ext)
        return out
    from ariax_formers.plugins import mpnn as _mpnn

    f_i = int(flags)
    ret_p = bool(f_i & _MPNN_FLAG_RETURN_PROBS)
    ret_lp = bool(f_i & _MPNN_FLAG_RETURN_LOG_PROBS)
    res = _mpnn.mpnn_decode_sample_ref(
        slab, h_V_enc, h_E_enc, E_idx, mask, chain_mask, S_true,
        decoding_order=decoding_order,
        bias_per_res=bias_per_res,
        temperature_per_res=temperature_per_res,
        omit_mask=omit_mask,
        group_offsets=group_offsets,
        group_nodes=group_nodes,
        group_weights=group_weights,
        external_u_or_gumbel=external_u_or_gumbel,
        seed=_u64_seed(seed),
        rng_offset=_u64_seed(rng_offset),
        sample_mode=int(sample_mode),
        tie_groups=bool(f_i & _MPNN_FLAG_TIE_GROUPS),
        simultaneous_groups=bool(f_i & _MPNN_FLAG_SIMULTANEOUS_GROUPS),
        shared_graph=bool(f_i & _MPNN_FLAG_SHARED_GRAPH),
        is_bf16=bool(f_i & _MPNN_FLAG_FAST_BF16),
        scale=float(scale),
        eps=float(eps),
        return_probs=ret_p,
        return_log_probs=ret_lp,
    )
    empty_f = torch.empty((0,), dtype=torch.float32, device=S_true.device)
    s_out = res["S"]
    assert s_out is not None
    return (
        s_out.to(dtype=torch.int32),
        res["probs"] if (ret_p and res["probs"] is not None) else empty_f,
        res["log_probs"] if (ret_lp and res["log_probs"] is not None) else empty_f,
    )


@torch.library.register_fake("ariax_formers::mpnn_decode_sample_fwd")
def _mpnn_decode_sample_fwd_fake(
    slab: torch.Tensor,
    h_V_enc: torch.Tensor,
    h_E_enc: torch.Tensor,
    E_idx: torch.Tensor,
    mask: torch.Tensor,
    chain_mask: torch.Tensor,
    S_true: torch.Tensor,
    decoding_order: Optional[torch.Tensor] = None,
    bias_per_res: Optional[torch.Tensor] = None,
    temperature_per_res: Optional[torch.Tensor] = None,
    omit_mask: Optional[torch.Tensor] = None,
    group_offsets: Optional[torch.Tensor] = None,
    group_nodes: Optional[torch.Tensor] = None,
    group_weights: Optional[torch.Tensor] = None,
    external_u_or_gumbel: Optional[torch.Tensor] = None,
    seed: int = 0,
    rng_offset: int = 0,
    sample_mode: int = 0,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (
        slab, h_V_enc, h_E_enc, E_idx, mask, chain_mask, decoding_order,
        bias_per_res, temperature_per_res, omit_mask, group_offsets, group_nodes,
        group_weights, external_u_or_gumbel, seed, rng_offset, sample_mode, scale, eps,
    )
    bsz, seq_len = int(S_true.shape[0]), int(S_true.shape[1])
    dev = S_true.device
    f_i = int(flags)
    return (
        torch.empty((bsz, seq_len), dtype=torch.int32, device=dev),
        torch.empty((bsz, seq_len, 21), dtype=torch.float32, device=dev) if (f_i & _MPNN_FLAG_RETURN_PROBS) else torch.empty((0,), dtype=torch.float32, device=dev),
        torch.empty((bsz, seq_len, 21), dtype=torch.float32, device=dev) if (f_i & _MPNN_FLAG_RETURN_LOG_PROBS) else torch.empty((0,), dtype=torch.float32, device=dev),
    )


@torch.library.custom_op(
    "ariax_formers::mpnn_sample_fwd",
    mutates_args=(),
    schema=(
        "(Tensor slab, Tensor X_backbone, Tensor mask, Tensor residue_idx, "
        "Tensor chain_labels, Tensor chain_mask, Tensor S_true, "
        "Tensor? decoding_order=None, Tensor? bias_per_res=None, "
        "Tensor? temperature_per_res=None, Tensor? omit_mask=None, "
        "Tensor? group_offsets=None, Tensor? group_nodes=None, "
        "Tensor? group_weights=None, Tensor? external_u_or_gumbel=None, "
        "int seed=0, int rng_offset=0, int k_neighbors=48, int sample_mode=0, "
        "int flags=0, float scale=30.0, float eps=1e-5) -> (Tensor, Tensor, Tensor)"
    ),
)
def mpnn_sample_fwd(
    slab: torch.Tensor,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    residue_idx: torch.Tensor,
    chain_labels: torch.Tensor,
    chain_mask: torch.Tensor,
    S_true: torch.Tensor,
    decoding_order: Optional[torch.Tensor] = None,
    bias_per_res: Optional[torch.Tensor] = None,
    temperature_per_res: Optional[torch.Tensor] = None,
    omit_mask: Optional[torch.Tensor] = None,
    group_offsets: Optional[torch.Tensor] = None,
    group_nodes: Optional[torch.Tensor] = None,
    group_weights: Optional[torch.Tensor] = None,
    external_u_or_gumbel: Optional[torch.Tensor] = None,
    seed: int = 0,
    rng_offset: int = 0,
    k_neighbors: int = 48,
    sample_mode: int = 0,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = _maybe_cuda_ext(S_true)
    if ext is not None and hasattr(ext, "afm_torch_mpnn_sample_fwd"):
        out = ext.afm_torch_mpnn_sample_fwd(
            slab, X_backbone.float().contiguous(), mask.float().contiguous(),
            residue_idx.to(torch.int32).contiguous(), chain_labels.to(torch.int32).contiguous(),
            chain_mask.float().contiguous(), S_true.to(torch.int32).contiguous(),
            decoding_order.to(torch.int32).contiguous() if decoding_order is not None else None,
            bias_per_res.float().contiguous() if bias_per_res is not None else None,
            temperature_per_res.float().contiguous() if temperature_per_res is not None else None,
            _mpnn_omit_u8(omit_mask),
            group_offsets.to(torch.int32).contiguous() if group_offsets is not None else None,
            group_nodes.to(torch.int32).contiguous() if group_nodes is not None else None,
            group_weights.float().contiguous() if group_weights is not None else None,
            external_u_or_gumbel.float().contiguous() if external_u_or_gumbel is not None else None,
            _u64_seed(seed), _u64_seed(rng_offset), int(k_neighbors), int(sample_mode),
            int(flags), float(scale), float(eps),
        )
        _record_native_pf_hit("mpnn_sample_fwd", ext)
        return out
    from ariax_formers.plugins import mpnn as _mpnn

    f_i = int(flags)
    ret_p = bool(f_i & _MPNN_FLAG_RETURN_PROBS)
    ret_lp = bool(f_i & _MPNN_FLAG_RETURN_LOG_PROBS)
    res = _mpnn.mpnn_sample_ref(
        slab, X_backbone, mask, residue_idx, chain_labels, chain_mask, S_true,
        k_neighbors=int(k_neighbors),
        decoding_order=decoding_order,
        bias_per_res=bias_per_res,
        temperature_per_res=temperature_per_res,
        omit_mask=omit_mask,
        group_offsets=group_offsets,
        group_nodes=group_nodes,
        group_weights=group_weights,
        external_u_or_gumbel=external_u_or_gumbel,
        seed=_u64_seed(seed),
        rng_offset=_u64_seed(rng_offset),
        sample_mode=int(sample_mode),
        tie_groups=bool(f_i & _MPNN_FLAG_TIE_GROUPS),
        simultaneous_groups=bool(f_i & _MPNN_FLAG_SIMULTANEOUS_GROUPS),
        shared_graph=bool(f_i & _MPNN_FLAG_SHARED_GRAPH),
        is_bf16=bool(f_i & _MPNN_FLAG_FAST_BF16),
        scale=float(scale),
        eps=float(eps),
        return_probs=ret_p,
        return_log_probs=ret_lp,
    )
    empty_f = torch.empty((0,), dtype=torch.float32, device=S_true.device)
    s_out = res["S"]
    assert s_out is not None
    return (
        s_out.to(dtype=torch.int32),
        res["probs"] if (ret_p and res["probs"] is not None) else empty_f,
        res["log_probs"] if (ret_lp and res["log_probs"] is not None) else empty_f,
    )


@torch.library.register_fake("ariax_formers::mpnn_sample_fwd")
def _mpnn_sample_fwd_fake(
    slab: torch.Tensor,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    residue_idx: torch.Tensor,
    chain_labels: torch.Tensor,
    chain_mask: torch.Tensor,
    S_true: torch.Tensor,
    decoding_order: Optional[torch.Tensor] = None,
    bias_per_res: Optional[torch.Tensor] = None,
    temperature_per_res: Optional[torch.Tensor] = None,
    omit_mask: Optional[torch.Tensor] = None,
    group_offsets: Optional[torch.Tensor] = None,
    group_nodes: Optional[torch.Tensor] = None,
    group_weights: Optional[torch.Tensor] = None,
    external_u_or_gumbel: Optional[torch.Tensor] = None,
    seed: int = 0,
    rng_offset: int = 0,
    k_neighbors: int = 48,
    sample_mode: int = 0,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = (
        slab, X_backbone, mask, residue_idx, chain_labels, chain_mask, decoding_order,
        bias_per_res, temperature_per_res, omit_mask, group_offsets, group_nodes,
        group_weights, external_u_or_gumbel, seed, rng_offset, k_neighbors, sample_mode,
        scale, eps,
    )
    bsz, seq_len = int(S_true.shape[0]), int(S_true.shape[1])
    dev = S_true.device
    f_i = int(flags)
    return (
        torch.empty((bsz, seq_len), dtype=torch.int32, device=dev),
        torch.empty((bsz, seq_len, 21), dtype=torch.float32, device=dev) if (f_i & _MPNN_FLAG_RETURN_PROBS) else torch.empty((0,), dtype=torch.float32, device=dev),
        torch.empty((bsz, seq_len, 21), dtype=torch.float32, device=dev) if (f_i & _MPNN_FLAG_RETURN_LOG_PROBS) else torch.empty((0,), dtype=torch.float32, device=dev),
    )


for _op_name, _arity in (
    ("ariax_formers::msa_module_fwd", 21),
    ("ariax_formers::diff_transformer_fwd", 18),
):
    _setup_fn, _bwd_fn = _non_diff_tape_setup_factory(_arity, _op_name)
    torch.library.register_autograd(_op_name, _bwd_fn, setup_context=_setup_fn)


# ---------------------------------------------------------------------------
# Wave 14 Track W14-I: Flash-IPA & Sparse-Edge custom_ops
# ---------------------------------------------------------------------------

_INT32_IDX_MAX = (1 << 31) - 2


def _same_cuda_dev(*tensors: Optional[torch.Tensor]) -> bool:
    dev = None
    for t in tensors:
        if t is None:
            continue
        if not t.is_cuda:
            return False
        if dev is None:
            dev = t.device
        elif t.device != dev:
            return False
    return dev is not None


def _mask_pos_bool(mask: torch.Tensor) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return mask
    if mask.is_floating_point():
        return torch.isfinite(mask) & (mask > 0)
    return mask > 0


def _opt_mask_to_f32(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Convert optional binary mask to contiguous FP32 {0.0, 1.0} using finite-positive semantics."""
    if mask is None:
        return None
    if mask.dtype == torch.bool:
        return mask.to(torch.float32).contiguous()
    if mask.is_floating_point():
        m = mask if mask.dtype == torch.float32 else mask.to(torch.float32)
        return torch.where(torch.isfinite(m) & (m > 0), m.new_ones(()), m.new_zeros(())).contiguous()
    return (mask > 0).to(torch.float32).contiguous()


def _opt_weight_mask_to_f32(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Convert optional weighted mask (edge_message_reduce) to FP32, preserving finite positive weights."""
    if mask is None:
        return None
    if mask.dtype == torch.bool:
        return mask.to(torch.float32).contiguous()
    m = mask if mask.dtype == torch.float32 else mask.to(torch.float32)
    if mask.is_floating_point():
        return torch.where(torch.isfinite(m) & (m > 0), m, m.new_zeros(())).contiguous()
    return torch.where(mask > 0, m, m.new_zeros(())).contiguous()


def _ipa_need_out_p_saved(*tensors: Optional[torch.Tensor]) -> bool:
    if torch.is_grad_enabled():
        return True
    return any(t is not None and t.requires_grad for t in tensors)


def _nbr_idx_to_i32_safe(nbr_idx: torch.Tensor, n_k: int) -> torch.Tensor:
    if nbr_idx.dtype == torch.int32:
        return nbr_idx.contiguous()
    idx64 = nbr_idx.to(torch.int64)
    return torch.where((idx64 >= 0) & (idx64 < int(n_k)), idx64, -1).to(torch.int32).contiguous()


def _ipa_native_eligible(
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    pair_bias: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> bool:
    if not _same_cuda_dev(
        q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z, mask
    ):
        return False
    io_dt = q_scalar.dtype
    if io_dt not in (torch.float32, torch.bfloat16):
        return False
    if k_scalar.dtype != io_dt or v_scalar.dtype != io_dt:
        return False
    if pair_bias is not None and pair_bias.dtype != io_dt:
        return False
    z_nonempty = z is not None and z.numel() > 0 and int(z.shape[-1]) > 0
    if z_nonempty and z is not None and z.dtype != io_dt:
        return False
    if any(t.dtype != torch.float32 for t in (q_pts, k_pts, v_pts, rot, trans, head_weights)):
        return False
    if q_scalar.ndim < 3:
        return False
    n, h, c_h = int(q_scalar.shape[-3]), int(q_scalar.shape[-2]), int(q_scalar.shape[-1])
    c_v = int(v_scalar.shape[-1])
    n_qp = int(q_pts.shape[-2])
    n_vp = int(v_pts.shape[-2])
    c_z = int(z.shape[-1]) if z_nonempty and z is not None else 0
    if c_v != c_h:
        return False
    if not (1 <= n <= 4096 and 1 <= h <= 32 and 1 <= c_h <= 64 and 0 <= n_qp <= 16 and 0 <= n_vp <= 16 and 0 <= c_z <= 256):
        return False
    if mask is not None and mask.ndim != q_scalar.ndim - 2:
        return False
    return True


def _ipa_ref_lse_from_inputs(
    q_s_c: torch.Tensor,
    k_s_c: torch.Tensor,
    sq_dist: torch.Tensor,
    w_h: torch.Tensor,
    pair_bias: Optional[torch.Tensor],
    mask_bool: Optional[torch.Tensor],
    *,
    n_qp: int,
    s_scalar: float,
    s_point: float,
    s_pair: float,
) -> torch.Tensor:
    _, _, h, _ = q_s_c.shape
    logits = s_scalar * torch.einsum("bihc,bjhc->bijh", q_s_c, k_s_c)
    if s_point != 0.0 and n_qp > 0:
        logits = logits - (0.5 * s_point) * w_h.view(1, 1, 1, h) * sq_dist
    if pair_bias is not None and s_pair != 0.0:
        logits = logits + s_pair * pair_bias
    valid_logits = torch.isfinite(logits) if mask_bool is None else (mask_bool & torch.isfinite(logits))
    row_valid = valid_logits.any(dim=2, keepdim=True)
    neg_inf = logits.new_full((), float("-inf"))
    zero = logits.new_zeros(())
    safe_logits = torch.where(valid_logits, logits, neg_inf)
    safe_logits = torch.where(row_valid, safe_logits, zero)
    lse = torch.logsumexp(safe_logits, dim=2)
    lse = torch.where(row_valid.squeeze(2), lse, zero)
    return lse.permute(0, 2, 1).to(dtype=torch.float32).contiguous()


@torch.library.custom_op(
    "ariax_formers::ipa_fwd",
    mutates_args=(),
    schema=(
        "(Tensor q_scalar, Tensor k_scalar, Tensor v_scalar, "
        "Tensor q_pts, Tensor k_pts, Tensor v_pts, "
        "Tensor rot, Tensor trans, Tensor head_weights, "
        "Tensor? pair_bias=None, Tensor? z=None, Tensor? mask=None, "
        "float logit_scale_scalar=0.0, float logit_scale_point=0.0, float logit_scale_pair=0.0, "
        "bool raw_head_weights=False, float eps=1e-8) "
        "-> (Tensor, Tensor, Tensor, Tensor?, Tensor?, Tensor)"
    ),
)
def _ipa_fwd_op(
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    pair_bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
]:
    ext = _maybe_cuda_ext(q_scalar)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_ipa_fwd")
        and _ipa_native_eligible(
            q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z, mask
        )
    ):
        z_eff = z if (z is not None and z.numel() > 0 and int(z.shape[-1]) > 0) else None
        out_s, out_pl, out_pn, out_p_raw, lse = ext.afm_torch_ipa_fwd(
            q_scalar.contiguous(),
            k_scalar.contiguous(),
            v_scalar.contiguous(),
            q_pts.contiguous(),
            k_pts.contiguous(),
            v_pts.contiguous(),
            rot.contiguous(),
            trans.contiguous(),
            head_weights.contiguous(),
            pair_bias.contiguous() if pair_bias is not None else None,
            z_eff.contiguous() if z_eff is not None else None,
            _opt_mask_to_f32(mask),
            float(logit_scale_scalar),
            float(logit_scale_point),
            float(logit_scale_pair),
            bool(raw_head_weights),
            float(eps),
        )
        _record_native_pf_hit("ipa_fwd", ext)
        out_p = out_p_raw if (z_eff is not None and out_p_raw.numel() > 0) else None
        need_saved = out_p is not None and _ipa_need_out_p_saved(
            q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
        )
        out_p_saved = out_p.clone() if need_saved else None
        return (out_s, out_pl, out_pn, out_p, out_p_saved, lse)

    from ariax_formers.torch import ipa_ops as _ipa_ops

    meta = _ipa_ops._validate_and_flatten(
        torch, q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z, mask
    )
    lead = meta["lead"]
    b, n, h = meta["b"], meta["n"], meta["h"]
    c_h, c_v, n_qp, n_vp, c_z = meta["c_h"], meta["c_v"], meta["n_qp"], meta["n_vp"], meta["c_z"]
    z_eff = meta["z_eff"]
    if float(logit_scale_scalar) == 0.0 and float(logit_scale_point) == 0.0 and float(logit_scale_pair) == 0.0:
        s_scalar, s_point, s_pair = _ipa_ops._default_scales(
            head_dim=c_h,
            num_qk_pts=n_qp,
            has_pair_bias=(pair_bias is not None),
            logit_scale_scalar=None,
            logit_scale_point=None,
            logit_scale_pair=None,
        )
    else:
        s_scalar, s_point, s_pair = float(logit_scale_scalar), float(logit_scale_point), float(logit_scale_pair)
    if n == 0:
        out_s = q_scalar.new_zeros((*lead, 0, h, c_v))
        out_pl = q_pts.new_zeros((*lead, 0, h, n_vp, 3))
        out_pn = q_pts.new_zeros((*lead, 0, h, n_vp))
        out_p = z_eff.new_zeros((*lead, 0, h, c_z)) if z_eff is not None else None
        need_saved = out_p is not None and _ipa_need_out_p_saved(
            q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
        )
        out_p_saved = out_p.clone() if need_saved else None
        lse = torch.empty((b, h, 0), dtype=torch.float32, device=q_scalar.device)
        return (out_s, out_pl, out_pn, out_p, out_p_saved, lse)

    cdtype = _ipa_ops._compute_dtype(
        torch, q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
    )
    q_s_c = q_scalar.to(cdtype).reshape(b, n, h, c_h)
    k_s_c = k_scalar.to(cdtype).reshape(b, n, h, c_h)
    v_s_c = v_scalar.to(cdtype).reshape(b, n, h, c_v)
    q_p_c = q_pts.to(cdtype).reshape(b, n, h, n_qp, 3)
    k_p_c = k_pts.to(cdtype).reshape(b, n, h, n_qp, 3)
    v_p_c = v_pts.to(cdtype).reshape(b, n, h, n_vp, 3)
    rot_c = rot.to(cdtype).reshape(b, n, 3, 3)
    trans_c = trans.to(cdtype).reshape(b, n, 3)
    hw_c = head_weights.to(cdtype).reshape(h)
    pb_c = pair_bias.to(cdtype).reshape(b, n, n, h) if pair_bias is not None else None
    z_c = z_eff.to(cdtype).reshape(b, n, n, c_z) if z_eff is not None else None

    out_s, out_pl, out_pn, out_p, cache = _ipa_ops._ipa_ref_fwd_core(
        torch,
        q_s_c, k_s_c, v_s_c, q_p_c, k_p_c, v_p_c, rot_c, trans_c, hw_c, pb_c, z_c, meta["mask_bool"],
        s_scalar=s_scalar, s_point=s_point, s_pair=s_pair,
        raw_head_weights=bool(raw_head_weights), eps=float(eps),
    )
    lse = _ipa_ref_lse_from_inputs(
        q_s_c, k_s_c, cache["sq_dist"], cache["w_h"], pb_c, meta["mask_bool"],
        n_qp=n_qp, s_scalar=s_scalar, s_point=s_point, s_pair=s_pair,
    )
    out_s_t = out_s.reshape(*lead, n, h, c_v).to(q_scalar.dtype)
    out_pl_t = out_pl.reshape(*lead, n, h, n_vp, 3).to(q_pts.dtype)
    out_pn_t = out_pn.reshape(*lead, n, h, n_vp).to(q_pts.dtype)
    out_p_t = out_p.reshape(*lead, n, h, c_z).to(z_eff.dtype) if (out_p is not None and z_eff is not None) else None
    need_saved = out_p_t is not None and _ipa_need_out_p_saved(
        q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
    )
    out_p_saved = out_p_t.clone() if need_saved else None
    return (out_s_t, out_pl_t, out_pn_t, out_p_t, out_p_saved, lse)


@torch.library.register_fake("ariax_formers::ipa_fwd")
def _ipa_fwd_fake(
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    pair_bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
]:
    _ = (
        k_scalar, q_pts, k_pts, rot, trans, head_weights, pair_bias, mask,
        logit_scale_scalar, logit_scale_point, logit_scale_pair, raw_head_weights, eps,
    )
    lead = tuple(q_scalar.shape[:-3])
    n, h = int(q_scalar.shape[-3]), int(q_scalar.shape[-2])
    c_v = int(v_scalar.shape[-1])
    n_vp = int(v_pts.shape[-2])
    b_flat = math.prod(lead) if lead else 1
    dev = q_scalar.device
    out_s = torch.empty((*lead, n, h, c_v), dtype=q_scalar.dtype, device=dev)
    out_pl = torch.empty((*lead, n, h, n_vp, 3), dtype=q_pts.dtype, device=dev)
    out_pn = torch.empty((*lead, n, h, n_vp), dtype=q_pts.dtype, device=dev)
    if z is not None and int(z.shape[-1]) > 0:
        c_z = int(z.shape[-1])
        out_p: Optional[torch.Tensor] = torch.empty((*lead, n, h, c_z), dtype=z.dtype, device=dev)
        need_saved = _ipa_need_out_p_saved(
            q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z
        )
        out_p_saved: Optional[torch.Tensor] = (
            torch.empty((*lead, n, h, c_z), dtype=z.dtype, device=dev) if need_saved else None
        )
    else:
        out_p = None
        out_p_saved = None
    lse = torch.empty((b_flat, h, n), dtype=torch.float32, device=dev)
    return (out_s, out_pl, out_pn, out_p, out_p_saved, lse)


@torch.library.custom_op(
    "ariax_formers::ipa_bwd",
    mutates_args=(),
    schema=(
        "(Tensor? grad_out_scalar, Tensor? grad_out_pts_local, Tensor? grad_out_pts_norm, "
        "Tensor? grad_out_pair, Tensor q_scalar, Tensor k_scalar, Tensor v_scalar, "
        "Tensor q_pts, Tensor k_pts, Tensor v_pts, Tensor rot, Tensor trans, "
        "Tensor head_weights, Tensor? pair_bias, Tensor? z, Tensor? mask, "
        "Tensor out_scalar, Tensor out_pts_local, Tensor out_pts_norm, "
        "Tensor? out_pair, Tensor lse, "
        "float logit_scale_scalar=0.0, float logit_scale_point=0.0, float logit_scale_pair=0.0, "
        "bool raw_head_weights=False, float eps=1e-8) "
        "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
    ),
)
def _ipa_bwd_op(
    grad_out_scalar: Optional[torch.Tensor],
    grad_out_pts_local: Optional[torch.Tensor],
    grad_out_pts_norm: Optional[torch.Tensor],
    grad_out_pair: Optional[torch.Tensor],
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    pair_bias: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    out_scalar: torch.Tensor,
    out_pts_local: torch.Tensor,
    out_pts_norm: torch.Tensor,
    out_pair: Optional[torch.Tensor],
    lse: torch.Tensor,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> Tuple[Optional[torch.Tensor], ...]:
    z_nonempty = z is not None and z.numel() > 0 and int(z.shape[-1]) > 0
    ext = _maybe_cuda_ext(q_scalar)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_ipa_bwd")
        and _ipa_native_eligible(
            q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z, mask
        )
        and lse.is_cuda
        and lse.dtype == torch.float32
        and lse.numel() > 0
        and (not z_nonempty or grad_out_pair is None or (out_pair is not None and out_pair.numel() > 0))
    ):
        d_qs, d_ks, d_vs, d_qp, d_kp, d_vp, d_rot, d_tr, d_hw, d_pb_raw, d_z_raw = ext.afm_torch_ipa_bwd(
            grad_out_scalar.contiguous() if grad_out_scalar is not None else None,
            grad_out_pts_local.contiguous() if grad_out_pts_local is not None else None,
            grad_out_pts_norm.contiguous() if grad_out_pts_norm is not None else None,
            grad_out_pair.contiguous() if grad_out_pair is not None else None,
            q_scalar.contiguous(),
            k_scalar.contiguous(),
            v_scalar.contiguous(),
            q_pts.contiguous(),
            k_pts.contiguous(),
            v_pts.contiguous(),
            rot.contiguous(),
            trans.contiguous(),
            head_weights.contiguous(),
            pair_bias.contiguous() if pair_bias is not None else None,
            z.contiguous() if (z_nonempty and z is not None) else None,
            _opt_mask_to_f32(mask),
            out_scalar.contiguous(),
            out_pts_local.contiguous(),
            out_pts_norm.contiguous(),
            out_pair.contiguous() if out_pair is not None else None,
            lse.contiguous(),
            float(logit_scale_scalar),
            float(logit_scale_point),
            float(logit_scale_pair),
            bool(raw_head_weights),
            float(eps),
        )
        _record_native_pf_hit("ipa_bwd", ext)
        return (
            d_qs, d_ks, d_vs, d_qp, d_kp, d_vp, d_rot, d_tr, d_hw,
            d_pb_raw if pair_bias is not None else None,
            d_z_raw if z_nonempty else None,
        )

    from ariax_formers.torch import ipa_ops as _ipa_ops

    meta = _ipa_ops._validate_and_flatten(
        torch, q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z, mask
    )
    b, n, h = meta["b"], meta["n"], meta["h"]
    c_h, c_v, n_qp, n_vp, c_z = meta["c_h"], meta["c_v"], meta["n_qp"], meta["n_vp"], meta["c_z"]
    z_eff = meta["z_eff"]
    if float(logit_scale_scalar) == 0.0 and float(logit_scale_point) == 0.0 and float(logit_scale_pair) == 0.0:
        s_scalar, s_point, s_pair = _ipa_ops._default_scales(
            head_dim=c_h,
            num_qk_pts=n_qp,
            has_pair_bias=(pair_bias is not None),
            logit_scale_scalar=None,
            logit_scale_point=None,
            logit_scale_pair=None,
        )
    else:
        s_scalar, s_point, s_pair = float(logit_scale_scalar), float(logit_scale_point), float(logit_scale_pair)
    cdtype = _ipa_ops._compute_dtype(
        torch, q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
    )
    q_s_c = q_scalar.to(cdtype).reshape(b, n, h, c_h)
    k_s_c = k_scalar.to(cdtype).reshape(b, n, h, c_h)
    v_s_c = v_scalar.to(cdtype).reshape(b, n, h, c_v)
    q_p_c = q_pts.to(cdtype).reshape(b, n, h, n_qp, 3)
    k_p_c = k_pts.to(cdtype).reshape(b, n, h, n_qp, 3)
    v_p_c = v_pts.to(cdtype).reshape(b, n, h, n_vp, 3)
    rot_c = rot.to(cdtype).reshape(b, n, 3, 3)
    trans_c = trans.to(cdtype).reshape(b, n, 3)
    hw_c = head_weights.to(cdtype).reshape(h)
    pb_c = pair_bias.to(cdtype).reshape(b, n, n, h) if pair_bias is not None else None
    z_c = z_eff.to(cdtype).reshape(b, n, n, c_z) if z_eff is not None else None

    _, _, _, _, cache = _ipa_ops._ipa_ref_fwd_core(
        torch,
        q_s_c, k_s_c, v_s_c, q_p_c, k_p_c, v_p_c, rot_c, trans_c, hw_c, pb_c, z_c, meta["mask_bool"],
        s_scalar=s_scalar, s_point=s_point, s_pair=s_pair,
        raw_head_weights=bool(raw_head_weights), eps=float(eps),
    )
    gs = grad_out_scalar.to(cdtype).reshape(b, n, h, c_v) if grad_out_scalar is not None else None
    gpl = grad_out_pts_local.to(cdtype).reshape(b, n, h, n_vp, 3) if grad_out_pts_local is not None else None
    gpn = grad_out_pts_norm.to(cdtype).reshape(b, n, h, n_vp) if grad_out_pts_norm is not None else None
    gp = (
        grad_out_pair.to(cdtype).reshape(b, n, h, c_z)
        if (grad_out_pair is not None and z_c is not None)
        else None
    )
    raw_grads = _ipa_ops._ipa_ref_bwd_core(
        torch, gs, gpl, gpn, gp,
        q_s_c, k_s_c, v_s_c, q_p_c, k_p_c, v_p_c, rot_c, trans_c, hw_c, z_c, meta["mask_bool"], cache,
        has_pair_bias=(pair_bias is not None),
        s_scalar=s_scalar, s_point=s_point, s_pair=s_pair,
        raw_head_weights=bool(raw_head_weights), eps=float(eps),
        needs_grad=(True,) * 11,
    )
    inputs_11 = (q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff)
    out_grads: list[Optional[torch.Tensor]] = []
    for g, inp in zip(raw_grads, inputs_11):
        if g is None or inp is None:
            out_grads.append(None)
        else:
            out_grads.append(g.reshape(inp.shape).to(inp.dtype))
    return tuple(out_grads)


@torch.library.register_fake("ariax_formers::ipa_bwd")
def _ipa_bwd_fake(
    grad_out_scalar: Optional[torch.Tensor],
    grad_out_pts_local: Optional[torch.Tensor],
    grad_out_pts_norm: Optional[torch.Tensor],
    grad_out_pair: Optional[torch.Tensor],
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    pair_bias: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    out_scalar: torch.Tensor,
    out_pts_local: torch.Tensor,
    out_pts_norm: torch.Tensor,
    out_pair: Optional[torch.Tensor],
    lse: torch.Tensor,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> Tuple[Optional[torch.Tensor], ...]:
    _ = (
        grad_out_scalar, grad_out_pts_local, grad_out_pts_norm, grad_out_pair,
        mask, out_scalar, out_pts_local, out_pts_norm, out_pair, lse,
        logit_scale_scalar, logit_scale_point, logit_scale_pair, raw_head_weights, eps,
    )
    return (
        torch.empty_like(q_scalar),
        torch.empty_like(k_scalar),
        torch.empty_like(v_scalar),
        torch.empty_like(q_pts),
        torch.empty_like(k_pts),
        torch.empty_like(v_pts),
        torch.empty_like(rot),
        torch.empty_like(trans),
        torch.empty_like(head_weights),
        torch.empty_like(pair_bias) if pair_bias is not None else None,
        torch.empty_like(z) if (z is not None and int(z.shape[-1]) > 0) else None,
    )


def _edge_knn_native_eligible(
    coords_q: torch.Tensor,
    coords_k: Optional[torch.Tensor],
    mask_q: Optional[torch.Tensor],
    mask_k: Optional[torch.Tensor],
    k: int,
    num_rbf: int,
) -> bool:
    if not _same_cuda_dev(coords_q, coords_k, mask_q, mask_k):
        return False
    if coords_q.dtype != torch.float32:
        return False
    if coords_k is not None and coords_k.dtype != torch.float32:
        return False
    if coords_q.ndim < 2 or int(coords_q.shape[-1]) != 3:
        return False
    ck = coords_q if coords_k is None else coords_k
    n_q, n_k = int(coords_q.shape[-2]), int(ck.shape[-2])
    return (
        1 <= n_q <= _INT32_IDX_MAX
        and 1 <= n_k <= _INT32_IDX_MAX
        and 1 <= int(k) <= 64
        and 0 <= int(num_rbf) <= 64
    )


@torch.library.custom_op(
    "ariax_formers::edge_knn_build",
    mutates_args=(),
    schema=(
        "(Tensor coords_q, Tensor? coords_k=None, Tensor? mask_q=None, Tensor? mask_k=None, "
        "int k=48, bool exclude_self=True, int num_rbf=16, "
        "float rbf_min=2.0, float rbf_max=22.0, float rbf_sigma=0.0, "
        "bool compute_unit_vec=False, float eps=1e-6) "
        "-> (Tensor, Tensor, Tensor, Tensor?, Tensor?)"
    ),
)
def _edge_knn_build_op(
    coords_q: torch.Tensor,
    coords_k: Optional[torch.Tensor] = None,
    mask_q: Optional[torch.Tensor] = None,
    mask_k: Optional[torch.Tensor] = None,
    k: int = 48,
    exclude_self: bool = True,
    num_rbf: int = 16,
    rbf_min: float = 2.0,
    rbf_max: float = 22.0,
    rbf_sigma: float = 0.0,
    compute_unit_vec: bool = False,
    eps: float = 1e-6,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    ext = _maybe_cuda_ext(coords_q)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_edge_knn_build")
        and _edge_knn_native_eligible(coords_q, coords_k, mask_q, mask_k, int(k), int(num_rbf))
    ):
        idx, dist, nm, rbf_raw, uvec_raw = ext.afm_torch_edge_knn_build(
            coords_q.contiguous(),
            coords_k.contiguous() if coords_k is not None else None,
            _opt_mask_to_f32(mask_q),
            _opt_mask_to_f32(mask_k),
            int(k),
            bool(exclude_self),
            int(num_rbf),
            float(rbf_min),
            float(rbf_max),
            float(rbf_sigma),
            bool(compute_unit_vec),
            float(eps),
        )
        _record_native_pf_hit("edge_knn_build", ext)
        return (
            idx,
            dist,
            nm,
            rbf_raw if (int(num_rbf) > 0 and rbf_raw.numel() > 0) else None,
            uvec_raw if (bool(compute_unit_vec) and uvec_raw.numel() > 0) else None,
        )

    from ariax_formers.torch import sparse_edge_ops as _se_ops

    # Bypass native op re-entry by running the reference path directly when called on CPU/unsupported.
    if coords_q.is_cuda:
        raise NotImplementedError("Native sparse-edge kNN unavailable for these tensor args")
    return _se_ops.edge_knn_build(
        coords_q,
        coords_k,
        mask_q=mask_q,
        mask_k=mask_k,
        k=int(k),
        exclude_self=bool(exclude_self),
        num_rbf=int(num_rbf),
        rbf_min=float(rbf_min),
        rbf_max=float(rbf_max),
        rbf_sigma=float(rbf_sigma),
        compute_unit_vec=bool(compute_unit_vec),
        eps=float(eps),
    )


@torch.library.register_fake("ariax_formers::edge_knn_build")
def _edge_knn_build_fake(
    coords_q: torch.Tensor,
    coords_k: Optional[torch.Tensor] = None,
    mask_q: Optional[torch.Tensor] = None,
    mask_k: Optional[torch.Tensor] = None,
    k: int = 48,
    exclude_self: bool = True,
    num_rbf: int = 16,
    rbf_min: float = 2.0,
    rbf_max: float = 22.0,
    rbf_sigma: float = 0.0,
    compute_unit_vec: bool = False,
    eps: float = 1e-6,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    _ = (coords_k, mask_q, mask_k, exclude_self, rbf_min, rbf_max, rbf_sigma, eps)
    lead = tuple(coords_q.shape[:-2])
    n_q = int(coords_q.shape[-2])
    k_i = int(k)
    dev = coords_q.device
    is_cuda_f32 = coords_q.is_cuda and coords_q.dtype == torch.float32
    idx_dt = torch.int32 if is_cuda_f32 else torch.int64
    mask_dt = torch.float32 if is_cuda_f32 else torch.bool
    val_dt = torch.float32 if is_cuda_f32 else coords_q.dtype
    nbr_idx = torch.empty((*lead, n_q, k_i), dtype=idx_dt, device=dev)
    nbr_dist = torch.empty((*lead, n_q, k_i), dtype=val_dt, device=dev)
    nbr_mask = torch.empty((*lead, n_q, k_i), dtype=mask_dt, device=dev)
    rbf = torch.empty((*lead, n_q, k_i, int(num_rbf)), dtype=val_dt, device=dev) if int(num_rbf) > 0 else None
    uvec = torch.empty((*lead, n_q, k_i, 3), dtype=val_dt, device=dev) if bool(compute_unit_vec) else None
    return (nbr_idx, nbr_dist, nbr_mask, rbf, uvec)


def _edge_attn_native_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_bias: Optional[torch.Tensor],
    nbr_mask: Optional[torch.Tensor],
) -> bool:
    if not _same_cuda_dev(q, k, v, nbr_idx, edge_bias, nbr_mask):
        return False
    io_dt = q.dtype
    if io_dt not in (torch.float32, torch.bfloat16):
        return False
    if k.dtype != io_dt or v.dtype != io_dt:
        return False
    if edge_bias is not None and edge_bias.dtype != io_dt:
        return False
    if q.ndim < 3 or nbr_idx.ndim != q.ndim - 1:
        return False
    n_q, h, d = int(q.shape[-3]), int(q.shape[-2]), int(q.shape[-1])
    n_k = int(k.shape[-3])
    d_v = int(v.shape[-1])
    k_nbr = int(nbr_idx.shape[-1])
    return (
        d_v == d
        and 1 <= n_q <= _INT32_IDX_MAX
        and 1 <= n_k <= _INT32_IDX_MAX
        and 1 <= k_nbr <= 64
        and 1 <= h <= 32
        and 1 <= d <= 64
    )


@torch.library.custom_op(
    "ariax_formers::edge_attn_fwd",
    mutates_args=(),
    schema=(
        "(Tensor q, Tensor k, Tensor v, Tensor nbr_idx, "
        "Tensor? edge_bias=None, Tensor? nbr_mask=None, float scale=0.0) "
        "-> (Tensor, Tensor)"
    ),
)
def _edge_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_bias: Optional[torch.Tensor] = None,
    nbr_mask: Optional[torch.Tensor] = None,
    scale: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = _maybe_cuda_ext(q)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_edge_attn_fwd")
        and _edge_attn_native_eligible(q, k, v, nbr_idx, edge_bias, nbr_mask)
    ):
        out, lse = ext.afm_torch_edge_attn_fwd(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            _nbr_idx_to_i32_safe(nbr_idx, int(k.shape[-3])),
            edge_bias.contiguous() if edge_bias is not None else None,
            _opt_mask_to_f32(nbr_mask),
            float(scale),
        )
        _record_native_pf_hit("edge_attn_fwd", ext)
        return (out, lse)

    if q.is_cuda:
        raise NotImplementedError("Native sparse-edge attn_fwd unavailable for these tensor args")
    from ariax_formers.torch import sparse_edge_ops as _se_ops

    lead, b, n_q, n_k, k_nbr, h, d, d_v = _se_ops._validate_edge_attn(q, k, v, nbr_idx, edge_bias, nbr_mask)
    scale_f = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(float(d)) if d > 0 else 0.0)
    if b == 0 or n_q == 0 or n_k == 0 or k_nbr == 0:
        return q.new_zeros((*lead, n_q, h, d_v)), torch.zeros((b, n_q, h), dtype=torch.float32, device=q.device)
    cdtype = _se_ops._compute_dtype(torch, q, k, v, edge_bias)
    q_c = q.to(cdtype).reshape(b, n_q, h, d)
    k_c = k.to(cdtype).reshape(b, n_k, h, d)
    v_c = v.to(cdtype).reshape(b, n_k, h, d_v)
    idx_l = nbr_idx.to(torch.int64).reshape(b, n_q, k_nbr)
    idx_valid = (idx_l >= 0) & (idx_l < n_k)
    safe_idx = idx_l.clamp(0, n_k - 1)
    valid = idx_valid if nbr_mask is None else (idx_valid & _mask_pos_bool(nbr_mask.reshape(b, n_q, k_nbr)))
    valid_4d = valid.unsqueeze(-1)
    zero_kv = k_c.new_zeros(())
    k_nbr_t = torch.where(valid_4d.unsqueeze(-1), _se_ops._gather_nodes_for_edges(torch, k_c, safe_idx), zero_kv)
    v_nbr_t = _se_ops._gather_nodes_for_edges(torch, v_c, safe_idx)
    logits = scale_f * (q_c.unsqueeze(2) * k_nbr_t).sum(dim=-1)
    if edge_bias is not None:
        logits = logits + edge_bias.to(cdtype).reshape(b, n_q, k_nbr, h)
    valid_logits = valid_4d & torch.isfinite(logits)
    v_nbr_t = torch.where(valid_logits.unsqueeze(-1), v_nbr_t, v_c.new_zeros(()))
    row_valid = valid_logits.any(dim=2, keepdim=True)
    neg_inf = logits.new_full((), float("-inf"))
    zero = logits.new_zeros(())
    safe_logits = torch.where(row_valid, torch.where(valid_logits, logits, neg_inf), zero)
    lse = torch.where(row_valid.squeeze(2), torch.logsumexp(safe_logits, dim=2), zero)
    attn = torch.where(valid_logits & row_valid, torch.softmax(safe_logits, dim=2), zero)
    out = (attn.unsqueeze(-1) * v_nbr_t).sum(dim=2)
    return out.reshape(*lead, n_q, h, d_v).to(q.dtype), lse.to(torch.float32).contiguous()


@torch.library.register_fake("ariax_formers::edge_attn_fwd")
def _edge_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_bias: Optional[torch.Tensor] = None,
    nbr_mask: Optional[torch.Tensor] = None,
    scale: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _ = (k, nbr_idx, edge_bias, nbr_mask, scale)
    lead = tuple(q.shape[:-3])
    n_q, h = int(q.shape[-3]), int(q.shape[-2])
    d_v = int(v.shape[-1])
    b_flat = math.prod(lead) if lead else 1
    out = torch.empty((*lead, n_q, h, d_v), dtype=q.dtype, device=q.device)
    lse = torch.empty((b_flat, n_q, h), dtype=torch.float32, device=q.device)
    return (out, lse)


@torch.library.custom_op(
    "ariax_formers::edge_attn_bwd",
    mutates_args=(),
    schema=(
        "(Tensor grad_out, Tensor q, Tensor k, Tensor v, Tensor nbr_idx, "
        "Tensor? edge_bias, Tensor? nbr_mask, Tensor out, Tensor lse, float scale=0.0) "
        "-> (Tensor, Tensor, Tensor, Tensor?)"
    ),
)
def _edge_attn_bwd_op(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_bias: Optional[torch.Tensor],
    nbr_mask: Optional[torch.Tensor],
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    ext = _maybe_cuda_ext(q)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_edge_attn_bwd")
        and _edge_attn_native_eligible(q, k, v, nbr_idx, edge_bias, nbr_mask)
        and grad_out.is_cuda
        and grad_out.dtype == q.dtype
    ):
        d_q, d_k, d_v, d_bias_raw = ext.afm_torch_edge_attn_bwd(
            grad_out.contiguous(),
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            _nbr_idx_to_i32_safe(nbr_idx, int(k.shape[-3])),
            edge_bias.contiguous() if edge_bias is not None else None,
            _opt_mask_to_f32(nbr_mask),
            out.contiguous(),
            lse.contiguous() if lse.numel() > 0 else None,
            float(scale),
        )
        _record_native_pf_hit("edge_attn_bwd", ext)
        return (d_q, d_k, d_v, d_bias_raw if edge_bias is not None else None)

    if q.is_cuda:
        raise NotImplementedError("Native sparse-edge attn_bwd unavailable for these tensor args")
    from ariax_formers.torch import sparse_edge_ops as _se_ops

    _, b, n_q, n_k, k_nbr, h, d, d_v = _se_ops._validate_edge_attn(q, k, v, nbr_idx, edge_bias, nbr_mask)
    if b == 0 or n_q == 0 or n_k == 0 or k_nbr == 0:
        return (
            torch.zeros_like(q),
            torch.zeros_like(k),
            torch.zeros_like(v),
            torch.zeros_like(edge_bias) if edge_bias is not None else None,
        )
    scale_f = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(float(d)) if d > 0 else 0.0)
    cdtype = _se_ops._compute_dtype(torch, q, k, v, edge_bias)
    q_c = q.to(cdtype).reshape(b, n_q, h, d)
    k_c = k.to(cdtype).reshape(b, n_k, h, d)
    v_c = v.to(cdtype).reshape(b, n_k, h, d_v)
    idx_l = nbr_idx.to(torch.int64).reshape(b, n_q, k_nbr)
    idx_valid = (idx_l >= 0) & (idx_l < n_k)
    safe_idx = idx_l.clamp(0, n_k - 1)
    valid = idx_valid if nbr_mask is None else (idx_valid & _mask_pos_bool(nbr_mask.reshape(b, n_q, k_nbr)))
    valid_4d = valid.unsqueeze(-1)
    zero_kv = k_c.new_zeros(())
    k_nbr_t = torch.where(valid_4d.unsqueeze(-1), _se_ops._gather_nodes_for_edges(torch, k_c, safe_idx), zero_kv)
    v_nbr_t = _se_ops._gather_nodes_for_edges(torch, v_c, safe_idx)
    logits = scale_f * (q_c.unsqueeze(2) * k_nbr_t).sum(dim=-1)
    if edge_bias is not None:
        logits = logits + edge_bias.to(cdtype).reshape(b, n_q, k_nbr, h)
    valid_logits = valid_4d & torch.isfinite(logits)
    valid_e = valid_logits.unsqueeze(-1)
    k_nbr_t = torch.where(valid_e, k_nbr_t, zero_kv)
    v_nbr_t = torch.where(valid_e, v_nbr_t, v_c.new_zeros(()))
    row_valid = valid_logits.any(dim=2, keepdim=True)
    neg_inf = logits.new_full((), float("-inf"))
    zero = logits.new_zeros(())
    safe_logits = torch.where(row_valid, torch.where(valid_logits, logits, neg_inf), zero)
    attn = torch.where(valid_logits & row_valid, torch.softmax(safe_logits, dim=2), zero)
    go = grad_out.to(cdtype).reshape(b, n_q, h, d_v)
    g_attn = (go.unsqueeze(2) * v_nbr_t).sum(dim=-1)
    g_v_nbr = torch.where(valid_e, attn.unsqueeze(-1) * go.unsqueeze(2), zero)
    g_v = _se_ops._scatter_add_from_edges(torch, g_v_nbr, safe_idx, n_k)
    dot = (attn * g_attn).sum(dim=2, keepdim=True)
    g_logits = torch.where(valid_logits & row_valid, attn * (g_attn - dot), zero)
    g_scores = scale_f * g_logits.unsqueeze(-1)
    g_q = (g_scores * k_nbr_t).sum(dim=2)
    g_k_edge = torch.where(valid_e, g_scores * q_c.unsqueeze(2), zero)
    g_k = _se_ops._scatter_add_from_edges(torch, g_k_edge, safe_idx, n_k)
    return (
        g_q.reshape(q.shape).to(q.dtype),
        g_k.reshape(k.shape).to(k.dtype),
        g_v.reshape(v.shape).to(v.dtype),
        g_logits.reshape(edge_bias.shape).to(edge_bias.dtype) if edge_bias is not None else None,
    )


@torch.library.register_fake("ariax_formers::edge_attn_bwd")
def _edge_attn_bwd_fake(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_bias: Optional[torch.Tensor],
    nbr_mask: Optional[torch.Tensor],
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    _ = (grad_out, nbr_idx, nbr_mask, out, lse, scale)
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(edge_bias) if edge_bias is not None else None,
    )


def _edge_reduce_native_eligible(
    src_nodes: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_feat: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    nbr_mask: Optional[torch.Tensor],
    reduce_op: str,
) -> bool:
    if reduce_op not in ("sum", "mean", "max"):
        return False
    if not _same_cuda_dev(src_nodes, nbr_idx, edge_feat, gate, nbr_mask):
        return False
    io_dt = src_nodes.dtype
    if io_dt not in (torch.float32, torch.bfloat16):
        return False
    if edge_feat is not None and edge_feat.dtype != io_dt:
        return False
    if src_nodes.ndim < 2 or nbr_idx.ndim != src_nodes.ndim:
        return False
    lead = tuple(src_nodes.shape[:-2])
    n_k, c = int(src_nodes.shape[-2]), int(src_nodes.shape[-1])
    n_q, k_nbr = int(nbr_idx.shape[-2]), int(nbr_idx.shape[-1])
    if gate is not None and (
        gate.dtype != io_dt
        or tuple(gate.shape) not in ((*lead, n_q, k_nbr), (*lead, n_q, k_nbr, 1), (*lead, n_q, k_nbr, c))
    ):
        return False
    return 1 <= n_q <= _INT32_IDX_MAX and 1 <= n_k <= _INT32_IDX_MAX and 1 <= k_nbr <= 64 and 1 <= c <= 512


@torch.library.custom_op(
    "ariax_formers::edge_message_reduce_fwd",
    mutates_args=(),
    schema=(
        "(Tensor src_nodes, Tensor nbr_idx, Tensor? edge_feat=None, Tensor? gate=None, "
        "bool gate_sigmoid=False, Tensor? nbr_mask=None, str reduce_op=\"sum\") "
        "-> (Tensor, Tensor)"
    ),
)
def _edge_message_reduce_fwd_op(
    src_nodes: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_feat: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    gate_sigmoid: bool = False,
    nbr_mask: Optional[torch.Tensor] = None,
    reduce_op: str = "sum",
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = _maybe_cuda_ext(src_nodes)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_edge_message_reduce_fwd")
        and _edge_reduce_native_eligible(src_nodes, nbr_idx, edge_feat, gate, nbr_mask, str(reduce_op))
    ):
        out, argmax_idx = ext.afm_torch_edge_message_reduce_fwd(
            src_nodes.contiguous(),
            _nbr_idx_to_i32_safe(nbr_idx, int(src_nodes.shape[-2])),
            edge_feat.contiguous() if edge_feat is not None else None,
            gate.contiguous() if gate is not None else None,
            bool(gate_sigmoid),
            _opt_weight_mask_to_f32(nbr_mask),
            str(reduce_op),
        )
        _record_native_pf_hit("edge_message_reduce_fwd", ext)
        return (out, argmax_idx)

    if src_nodes.is_cuda:
        raise NotImplementedError("Native sparse-edge message_reduce_fwd unavailable for these tensor args")
    from ariax_formers.torch import sparse_edge_ops as _se_ops

    lead, b, n_q, n_k, k_nbr, c = _se_ops._validate_edge_reduce(
        src_nodes, nbr_idx, edge_feat, gate, nbr_mask, str(reduce_op)
    )
    if b == 0 or n_q == 0 or n_k == 0 or k_nbr == 0:
        argmax_empty = (
            torch.full((b, n_q, c), -1, dtype=torch.int32, device=src_nodes.device)
            if str(reduce_op) == "max"
            else torch.empty((0,), dtype=torch.int32, device=src_nodes.device)
        )
        return src_nodes.new_zeros((*lead, n_q, c)), argmax_empty

    cdtype = _se_ops._compute_dtype(torch, src_nodes, edge_feat, gate)
    src_c = src_nodes.to(cdtype).reshape(b, n_k, c)
    idx_l = nbr_idx.to(torch.int64).reshape(b, n_q, k_nbr)
    idx_valid = (idx_l >= 0) & (idx_l < n_k)
    safe_idx = idx_l.clamp(0, n_k - 1)
    if nbr_mask is not None:
        nm_raw = nbr_mask.reshape(b, n_q, k_nbr)
        if nm_raw.dtype == torch.bool:
            nm_pos = nm_raw
            nm_w = nm_raw.to(cdtype)
        else:
            nm_c = nm_raw.to(cdtype)
            nm_pos = torch.isfinite(nm_c) & (nm_c > 0)
            nm_w = torch.where(nm_pos, nm_c, nm_c.new_zeros(()))
        valid = idx_valid & nm_pos
        eff_w = torch.where(valid, nm_w, nm_w.new_zeros(()))
    else:
        valid = idx_valid
        eff_w = valid.to(cdtype)
    valid_4d = valid.unsqueeze(-1)
    zero = src_c.new_zeros(())
    msg = _se_ops._gather_nodes_for_edges(torch, src_c, safe_idx)
    if edge_feat is not None:
        msg = msg + edge_feat.to(cdtype).reshape(b, n_q, k_nbr, c)
    msg = torch.where(valid_4d, msg, zero)
    if gate is not None:
        g_c = gate.to(cdtype)
        g_view = g_c.reshape(b, n_q, k_nbr, 1) if gate.ndim == len(lead) + 2 else g_c.reshape(b, n_q, k_nbr, int(gate.shape[-1]))
        g_safe = torch.where(valid_4d, g_view, zero)
        g_eff = torch.where(valid_4d, torch.sigmoid(g_safe) if bool(gate_sigmoid) else g_safe, zero)
        msg = torch.where(valid_4d, g_eff * msg, zero)
    row_valid = valid_4d.any(dim=2)
    if str(reduce_op) == "sum":
        out = torch.where(valid_4d, msg, zero).sum(dim=2)
        argmax_idx = torch.empty((0,), dtype=torch.int32, device=src_nodes.device)
    elif str(reduce_op) == "mean":
        w_sum = eff_w.sum(dim=2).unsqueeze(-1)
        out = torch.where(valid_4d, msg, zero).sum(dim=2) / w_sum.clamp_min(1.0)
        argmax_idx = torch.empty((0,), dtype=torch.int32, device=src_nodes.device)
    else:
        neg_inf = msg.new_full((), float("-inf"))
        masked_msg = torch.where(valid_4d, msg, neg_inf)
        max_val, win = masked_msg.max(dim=2)
        out = torch.where(row_valid, max_val, zero)
        argmax_idx = torch.where(row_valid, win.to(torch.int32), torch.full_like(win, -1, dtype=torch.int32)).contiguous()
    return out.reshape(*lead, n_q, c).to(src_nodes.dtype), argmax_idx


@torch.library.register_fake("ariax_formers::edge_message_reduce_fwd")
def _edge_message_reduce_fwd_fake(
    src_nodes: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_feat: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    gate_sigmoid: bool = False,
    nbr_mask: Optional[torch.Tensor] = None,
    reduce_op: str = "sum",
) -> Tuple[torch.Tensor, torch.Tensor]:
    _ = (edge_feat, gate, gate_sigmoid, nbr_mask)
    lead = tuple(src_nodes.shape[:-2])
    c = int(src_nodes.shape[-1])
    n_q = int(nbr_idx.shape[-2])
    b_flat = math.prod(lead) if lead else 1
    out = torch.empty((*lead, n_q, c), dtype=src_nodes.dtype, device=src_nodes.device)
    argmax_idx = (
        torch.empty((b_flat, n_q, c), dtype=torch.int32, device=src_nodes.device)
        if str(reduce_op) == "max"
        else torch.empty((0,), dtype=torch.int32, device=src_nodes.device)
    )
    return (out, argmax_idx)


@torch.library.custom_op(
    "ariax_formers::edge_message_reduce_bwd",
    mutates_args=(),
    schema=(
        "(Tensor grad_out, Tensor src_nodes, Tensor nbr_idx, Tensor? edge_feat, "
        "Tensor? gate, bool gate_sigmoid, Tensor? nbr_mask, "
        "str reduce_op, Tensor out, Tensor argmax_idx) "
        "-> (Tensor, Tensor?, Tensor?)"
    ),
)
def _edge_message_reduce_bwd_op(
    grad_out: torch.Tensor,
    src_nodes: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_feat: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    gate_sigmoid: bool,
    nbr_mask: Optional[torch.Tensor],
    reduce_op: str,
    out: torch.Tensor,
    argmax_idx: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    ext = _maybe_cuda_ext(src_nodes)
    if (
        ext is not None
        and hasattr(ext, "afm_torch_edge_message_reduce_bwd")
        and _edge_reduce_native_eligible(src_nodes, nbr_idx, edge_feat, gate, nbr_mask, str(reduce_op))
        and grad_out.is_cuda
        and grad_out.dtype == src_nodes.dtype
    ):
        d_src, d_ef_raw, d_gate_raw = ext.afm_torch_edge_message_reduce_bwd(
            grad_out.contiguous(),
            src_nodes.contiguous(),
            _nbr_idx_to_i32_safe(nbr_idx, int(src_nodes.shape[-2])),
            edge_feat.contiguous() if edge_feat is not None else None,
            gate.contiguous() if gate is not None else None,
            bool(gate_sigmoid),
            _opt_weight_mask_to_f32(nbr_mask),
            str(reduce_op),
            out.contiguous(),
            argmax_idx.contiguous(),
        )
        _record_native_pf_hit("edge_message_reduce_bwd", ext)
        return (
            d_src,
            d_ef_raw if edge_feat is not None else None,
            d_gate_raw if gate is not None else None,
        )

    if src_nodes.is_cuda:
        raise NotImplementedError("Native sparse-edge message_reduce_bwd unavailable for these tensor args")
    from ariax_formers.torch import sparse_edge_ops as _se_ops

    lead, b, n_q, n_k, k_nbr, c = _se_ops._validate_edge_reduce(
        src_nodes, nbr_idx, edge_feat, gate, nbr_mask, str(reduce_op)
    )
    if b == 0 or n_q == 0 or n_k == 0 or k_nbr == 0:
        return (
            torch.zeros_like(src_nodes),
            torch.zeros_like(edge_feat) if edge_feat is not None else None,
            torch.zeros_like(gate) if gate is not None else None,
        )
    cdtype = _se_ops._compute_dtype(torch, src_nodes, edge_feat, gate)
    src_c = src_nodes.to(cdtype).reshape(b, n_k, c)
    idx_l = nbr_idx.to(torch.int64).reshape(b, n_q, k_nbr)
    idx_valid = (idx_l >= 0) & (idx_l < n_k)
    safe_idx = idx_l.clamp(0, n_k - 1)
    if nbr_mask is not None:
        nm_raw = nbr_mask.reshape(b, n_q, k_nbr)
        if nm_raw.dtype == torch.bool:
            nm_pos = nm_raw
            nm_w = nm_raw.to(cdtype)
        else:
            nm_c = nm_raw.to(cdtype)
            nm_pos = torch.isfinite(nm_c) & (nm_c > 0)
            nm_w = torch.where(nm_pos, nm_c, nm_c.new_zeros(()))
        valid = idx_valid & nm_pos
        eff_w = torch.where(valid, nm_w, nm_w.new_zeros(()))
    else:
        valid = idx_valid
        eff_w = valid.to(cdtype)
    valid_4d = valid.unsqueeze(-1)
    zero = src_c.new_zeros(())
    base_msg = _se_ops._gather_nodes_for_edges(torch, src_c, safe_idx)
    if edge_feat is not None:
        base_msg = base_msg + edge_feat.to(cdtype).reshape(b, n_q, k_nbr, c)
    base_msg = torch.where(valid_4d, base_msg, zero)
    g_eff = None
    if gate is not None:
        g_c = gate.to(cdtype)
        g_view = g_c.reshape(b, n_q, k_nbr, 1) if gate.ndim == len(lead) + 2 else g_c.reshape(b, n_q, k_nbr, int(gate.shape[-1]))
        g_safe = torch.where(valid_4d, g_view, zero)
        g_eff = torch.where(valid_4d, torch.sigmoid(g_safe) if bool(gate_sigmoid) else g_safe, zero)
        msg = torch.where(valid_4d, g_eff * base_msg, zero)
    else:
        msg = base_msg
    go = grad_out.to(cdtype).reshape(b, n_q, c)
    if str(reduce_op) == "sum":
        g_msg = torch.where(valid_4d, go.unsqueeze(2), zero)
    elif str(reduce_op) == "mean":
        w_sum = eff_w.sum(dim=2).unsqueeze(-1)
        g_msg = torch.where(valid_4d, (go / w_sum.clamp_min(1.0)).unsqueeze(2), zero)
    else:
        if argmax_idx.numel() > 0 and tuple(argmax_idx.shape) == (b, n_q, c):
            win_eff = argmax_idx.to(torch.int64)
        else:
            neg_inf = msg.new_full((), float("-inf"))
            row_valid = valid_4d.any(dim=2)
            win = torch.where(valid_4d, msg, neg_inf).max(dim=2).indices
            win_eff = torch.where(row_valid, win, torch.full_like(win, -1))
        slot_ids = torch.arange(k_nbr, device=msg.device, dtype=torch.int64).view(1, 1, k_nbr, 1)
        is_winner = (win_eff >= 0).unsqueeze(2) & (win_eff < k_nbr).unsqueeze(2) & (slot_ids == win_eff.clamp_min(0).unsqueeze(2)) & valid_4d
        g_msg = torch.where(is_winner, go.unsqueeze(2), zero)
    g_gate = None
    if gate is not None and g_eff is not None:
        g_g_eff = torch.where(valid_4d, g_msg * base_msg, zero)
        if int(g_eff.shape[-1]) == 1 and c != 1:
            g_g_eff = g_g_eff.sum(dim=-1, keepdim=True)
        g_gate = torch.where(
            valid_4d,
            g_g_eff * g_eff * (1.0 - g_eff) if bool(gate_sigmoid) else g_g_eff,
            zero,
        )
        g_base = torch.where(valid_4d, g_msg * g_eff, zero)
    else:
        g_base = torch.where(valid_4d, g_msg, zero)
    g_src = _se_ops._scatter_add_from_edges(torch, g_base, safe_idx, n_k)
    return (
        g_src.reshape(src_nodes.shape).to(src_nodes.dtype),
        g_base.reshape(edge_feat.shape).to(edge_feat.dtype) if edge_feat is not None else None,
        g_gate.reshape(gate.shape).to(gate.dtype) if (g_gate is not None and gate is not None) else None,
    )


@torch.library.register_fake("ariax_formers::edge_message_reduce_bwd")
def _edge_message_reduce_bwd_fake(
    grad_out: torch.Tensor,
    src_nodes: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_feat: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    gate_sigmoid: bool,
    nbr_mask: Optional[torch.Tensor],
    reduce_op: str,
    out: torch.Tensor,
    argmax_idx: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    _ = (grad_out, nbr_idx, gate_sigmoid, nbr_mask, reduce_op, out, argmax_idx)
    return (
        torch.empty_like(src_nodes),
        torch.empty_like(edge_feat) if edge_feat is not None else None,
        torch.empty_like(gate) if gate is not None else None,
    )


# ---------------------------------------------------------------------------
# Wave 16-I additive Python wrappers (pf_grad_v1, w8_v1, ecosystem_ext)
# ---------------------------------------------------------------------------

def _w16_torch_ext(device_or_tensor: Any = None) -> Any | None:
    if device_or_tensor is not None:
        dev: torch.device | None = None
        if isinstance(device_or_tensor, torch.Tensor):
            dev = device_or_tensor.device
        elif isinstance(device_or_tensor, (torch.device, str)):
            dev = torch.device(device_or_tensor)
        if dev is not None and dev.type == "cuda":
            arch_tag = _detect_arch_tag_for_device(dev)
            if arch_tag is not None:
                return load_torch_ext(arch_tag=arch_tag, allow_build=False)
    return get_loaded_torch_ext()


def _call_w16_torch_ext(device_or_tensor: Any = None) -> Any | None:
    try:
        return _w16_torch_ext(device_or_tensor)
    except TypeError:
        return _w16_torch_ext()


def _first_cuda_or_tensor(*candidates: Any) -> torch.Tensor | None:
    first_t: torch.Tensor | None = None
    for c in candidates:
        if isinstance(c, torch.Tensor):
            if c.is_cuda:
                return c
            if first_t is None:
                first_t = c
    return first_t


def _contig_opt(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return t.contiguous() if isinstance(t, torch.Tensor) else None


def _snapshot_scalar_dict(d: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[str(k)] = v
        elif isinstance(v, IntEnum):
            out[str(k)] = int(v)
        elif isinstance(v, dict):
            out[str(k)] = _snapshot_scalar_dict(v)
        else:
            out[str(k)] = v
    return out


def pf_grad_route_stats_v1(*, reset: bool = False) -> dict[str, int] | None:
    """Query additive frozen-weight backward route counters (None if bridge absent)."""
    ext = _call_w16_torch_ext()
    fn = getattr(ext, "afm_torch_pf_grad_route_stats_v1", None) if ext is not None else None
    if not callable(fn):
        return None
    return dict(fn(bool(reset)))


def pf_grad_query_v1(spec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, int] | None:
    """Query additive ``afm_pf_grad_v1`` tape & scratch sizing (None if bridge absent)."""
    arch_tag = _arch_tag_from_id(int(cfg.get("arch_id", 0) or 0))
    ext = load_torch_ext(arch_tag=arch_tag, allow_build=False) if arch_tag is not None else None
    if ext is None:
        ext = _call_w16_torch_ext()
    fn = getattr(ext, "afm_torch_pf_grad_query_v1", None) if ext is not None else None
    if not callable(fn):
        return None
    return dict(fn(spec, cfg))


def pf_grad_save_v1(
    spec: dict[str, Any],
    cfg: dict[str, Any],
    slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    x_primary: torch.Tensor,
    *,
    x_aux: Optional[torch.Tensor] = None,
    x_cond: Optional[torch.Tensor] = None,
    x_bias: Optional[torch.Tensor] = None,
    seq_mask_u8: Optional[torch.Tensor] = None,
    pair_mask_2d_u8: Optional[torch.Tensor] = None,
    msa_mask_u8: Optional[torch.Tensor] = None,
    seq_weights_f32: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``afm_pf_grad_save_v1`` forward-save step via native bridge."""
    ext = _call_w16_torch_ext(_first_cuda_or_tensor(x_primary, slab, cublas_ws))
    fn = getattr(ext, "afm_torch_pf_grad_save_v1", None) if ext is not None else None
    if not callable(fn):
        raise RuntimeError("afm_torch_pf_grad_save_v1 unavailable in active torch bridge")
    return fn(
        spec, cfg, slab, cublas_ws, x_primary,
        x_aux, x_cond, x_bias,
        seq_mask_u8, pair_mask_2d_u8, msa_mask_u8, seq_weights_f32,
    )


def pf_grad_bwd_v1(
    spec: dict[str, Any],
    cfg: dict[str, Any],
    slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    x_primary: torch.Tensor,
    dy_primary: torch.Tensor,
    *,
    x_aux: Optional[torch.Tensor] = None,
    x_cond: Optional[torch.Tensor] = None,
    x_bias: Optional[torch.Tensor] = None,
    dy_aux: Optional[torch.Tensor] = None,
    seq_mask_u8: Optional[torch.Tensor] = None,
    pair_mask_2d_u8: Optional[torch.Tensor] = None,
    msa_mask_u8: Optional[torch.Tensor] = None,
    seq_weights_f32: Optional[torch.Tensor] = None,
    need_dx_aux: bool = False,
    need_dx_cond: bool = False,
    need_dx_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``afm_pf_grad_bwd_v1`` frozen-weight backward step via native bridge."""
    ext = _call_w16_torch_ext(_first_cuda_or_tensor(x_primary, dy_primary, slab, cublas_ws))
    fn = getattr(ext, "afm_torch_pf_grad_bwd_v1", None) if ext is not None else None
    if not callable(fn):
        raise RuntimeError("afm_torch_pf_grad_bwd_v1 unavailable in active torch bridge")
    dy_p_c = dy_primary.contiguous()
    dy_a_c = dy_aux.contiguous() if (dy_aux is not None and dy_aux.numel() > 0) else None
    return fn(
        spec, cfg, slab, cublas_ws, tape, x_primary,
        x_aux, x_cond, x_bias, dy_p_c, dy_a_c,
        seq_mask_u8, pair_mask_2d_u8, msa_mask_u8, seq_weights_f32,
        bool(need_dx_aux), bool(need_dx_cond), bool(need_dx_bias),
    )


class _PfGradV1Function(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_primary: torch.Tensor,
        x_aux: Optional[torch.Tensor],
        x_cond: Optional[torch.Tensor],
        x_bias: Optional[torch.Tensor],
        spec: dict[str, Any],
        cfg: dict[str, Any],
        slab: torch.Tensor,
        cublas_ws: torch.Tensor,
        seq_mask_u8: Optional[torch.Tensor],
        pair_mask_2d_u8: Optional[torch.Tensor],
        msa_mask_u8: Optional[torch.Tensor],
        seq_weights_f32: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spec_snap = _snapshot_scalar_dict(spec)
        cfg_snap = _snapshot_scalar_dict(cfg)
        y_primary, y_aux, tape = pf_grad_save_v1(
            spec_snap, cfg_snap, slab, cublas_ws, x_primary,
            x_aux=x_aux, x_cond=x_cond, x_bias=x_bias,
            seq_mask_u8=seq_mask_u8, pair_mask_2d_u8=pair_mask_2d_u8,
            msa_mask_u8=msa_mask_u8, seq_weights_f32=seq_weights_f32,
        )
        ctx.spec = spec_snap
        ctx.cfg = cfg_snap
        ctx.has_aux = x_aux is not None
        ctx.has_cond = x_cond is not None
        ctx.has_bias = x_bias is not None
        ctx.save_for_backward(
            slab, cublas_ws, tape, x_primary,
            x_aux if x_aux is not None else x_primary.new_empty((0,)),
            x_cond if x_cond is not None else x_primary.new_empty((0,)),
            x_bias if x_bias is not None else x_primary.new_empty((0,)),
            seq_mask_u8 if seq_mask_u8 is not None else x_primary.new_empty((0,), dtype=torch.uint8),
            pair_mask_2d_u8 if pair_mask_2d_u8 is not None else x_primary.new_empty((0,), dtype=torch.uint8),
            msa_mask_u8 if msa_mask_u8 is not None else x_primary.new_empty((0,), dtype=torch.uint8),
            seq_weights_f32 if seq_weights_f32 is not None else x_primary.new_empty((0,), dtype=torch.float32),
        )
        return y_primary, y_aux

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        dy_primary: torch.Tensor,
        dy_aux: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], ...]:
        (
            slab, cublas_ws, tape, x_primary,
            x_aux_s, x_cond_s, x_bias_s,
            sm_s, pm_s, mm_s, sw_s,
        ) = ctx.saved_tensors
        kind = int(ctx.spec.get("kind", 0))
        # PF-with-single (kind=1) and MSA (kind=2) always require non-null dy_aux/dx_aux scratch buffers.
        require_aux_scratch = bool(ctx.has_aux and kind in (1, 2))
        is_atom_swa = kind == 5
        dy_p_c = dy_primary.contiguous()
        if dy_aux is not None and dy_aux.numel() > 0:
            dy_a_c: Optional[torch.Tensor] = dy_aux.contiguous()
        elif require_aux_scratch:
            dy_a_c = torch.zeros_like(x_aux_s)
        else:
            dy_a_c = None
        need_dx_aux = bool(ctx.has_aux and (ctx.needs_input_grad[1] or require_aux_scratch))
        need_dx_cond = bool(ctx.has_cond and ctx.needs_input_grad[2] and not is_atom_swa)
        need_dx_bias = bool(ctx.has_bias and ctx.needs_input_grad[3] and not is_atom_swa)
        dx_p, dx_a, dx_c, dx_b = pf_grad_bwd_v1(
            ctx.spec, ctx.cfg, slab, cublas_ws, tape, x_primary, dy_p_c,
            x_aux=x_aux_s if ctx.has_aux else None,
            x_cond=x_cond_s if ctx.has_cond else None,
            x_bias=x_bias_s if ctx.has_bias else None,
            dy_aux=dy_a_c,
            seq_mask_u8=sm_s if sm_s.numel() > 0 else None,
            pair_mask_2d_u8=pm_s if pm_s.numel() > 0 else None,
            msa_mask_u8=mm_s if mm_s.numel() > 0 else None,
            seq_weights_f32=sw_s if sw_s.numel() > 0 else None,
            need_dx_aux=need_dx_aux,
            need_dx_cond=need_dx_cond,
            need_dx_bias=need_dx_bias,
        )
        return (
            dx_p if ctx.needs_input_grad[0] else None,
            dx_a if (ctx.has_aux and ctx.needs_input_grad[1] and dx_a.numel() > 0) else None,
            dx_c if (need_dx_cond and dx_c.numel() > 0) else None,
            dx_b if (need_dx_bias and dx_b.numel() > 0) else None,
            None, None, None, None, None, None, None, None,
        )


def pf_grad_apply_v1(
    module_name: str,
    spec: dict[str, Any],
    cfg: dict[str, Any],
    slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    x_primary: torch.Tensor,
    *,
    x_aux: Optional[torch.Tensor] = None,
    x_cond: Optional[torch.Tensor] = None,
    x_bias: Optional[torch.Tensor] = None,
    seq_mask_u8: Optional[torch.Tensor] = None,
    pair_mask_2d_u8: Optional[torch.Tensor] = None,
    msa_mask_u8: Optional[torch.Tensor] = None,
    seq_weights_f32: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Opt-in frozen-weight autograd wrapper gated by ``AFM_GRAD_MODULES`` (None on fail-open)."""
    from ariax_formers.core import env as afm_env

    if not afm_env.grad_module_enabled(module_name):
        return None
    if int(spec.get("kind", 0)) == 5 and (
        (x_cond is not None and bool(x_cond.requires_grad))
        or (x_bias is not None and bool(x_bias.requires_grad))
    ):
        # AtomSWA backward does not produce gradients for RoPE cos/sin (x_cond/x_bias).
        return None
    ext = _call_w16_torch_ext(_first_cuda_or_tensor(x_primary, slab, cublas_ws))
    if ext is None or not callable(getattr(ext, "afm_torch_pf_grad_save_v1", None)) or not callable(
        getattr(ext, "afm_torch_pf_grad_bwd_v1", None)
    ):
        return None
    spec_snap = _snapshot_scalar_dict(spec)
    cfg_snap = _snapshot_scalar_dict(cfg)
    return _PfGradV1Function.apply(
        x_primary, x_aux, x_cond, x_bias,
        spec_snap, cfg_snap, slab, cublas_ws,
        seq_mask_u8, pair_mask_2d_u8, msa_mask_u8, seq_weights_f32,
    )


_W8_FLAG_REQUIRES_GRAD = 1 << 2
_W8_FLAG_HAS_BIAS = 1 << 4
_W8_VALID_SCOPES: frozenset[str] = frozenset({"esmc", "diff", "all"})
_W8_ESMC_ROLES: frozenset[int] = frozenset({1, 2, 3, 4})
_W8_DIFF_ROLES: frozenset[int] = frozenset({5, 6, 7, 8, 9})
_W8_SLAB_META: dict[int, tuple[weakref.ReferenceType[torch.Tensor] | None, tuple[int, int, int, int, int, int, int]]] = {}
_W8_SLAB_META_LOCK = threading.Lock()


def _cleanup_w8_slab_meta(slab_id: int, ref: weakref.ReferenceType[torch.Tensor] | None) -> None:
    with _W8_SLAB_META_LOCK:
        rec = _W8_SLAB_META.get(slab_id)
        if rec is not None and rec[0] is ref:
            _W8_SLAB_META.pop(slab_id, None)


def _record_w8_slab_meta(
    slab: torch.Tensor,
    meta: tuple[int, int, int, int, int, int, int],
) -> None:
    slab_id = id(slab)
    try:
        ref: weakref.ReferenceType[torch.Tensor] | None = weakref.ref(slab)
    except TypeError:
        ref = None
    with _W8_SLAB_META_LOCK:
        _W8_SLAB_META[slab_id] = (ref, meta)
    if ref is not None:
        try:
            weakref.finalize(slab, _cleanup_w8_slab_meta, slab_id, ref)
        except TypeError:
            pass
    try:
        setattr(slab, "_afm_w8_meta", meta)
    except Exception:
        pass


def _lookup_w8_slab_meta(slab: torch.Tensor) -> tuple[int, int, int, int, int, int, int] | None:
    attr_meta = getattr(slab, "_afm_w8_meta", None)
    if isinstance(attr_meta, tuple) and len(attr_meta) == 7:
        return attr_meta
    with _W8_SLAB_META_LOCK:
        rec = _W8_SLAB_META.get(id(slab))
        if rec is None:
            return None
        ref, meta = rec
        if ref is not None and ref() is not slab:
            _W8_SLAB_META.pop(id(slab), None)
            return None
        return meta


def _check_w8_precision_firewall(*, requires_grad: bool = False, role: int = 0) -> None:
    from ariax_formers.core import env as afm_env

    if requires_grad:
        raise RuntimeError("W8A16 precision firewall: forbidden when requires_grad=True")
    prec = (afm_env.get_env_str("AFM_PRECISION", default="exact") or "exact").lower()
    if prec != "fast":
        raise RuntimeError("W8A16 precision firewall: requires AFM_PRECISION=fast")
    scope = afm_env.w8_scope()
    if scope not in _W8_VALID_SCOPES:
        raise RuntimeError(
            f"W8A16 precision firewall: requires explicit AFM_W8 in {sorted(_W8_VALID_SCOPES)}, got {scope!r}"
        )
    role_i = int(role)
    if role_i in _W8_ESMC_ROLES and scope not in ("esmc", "all"):
        raise RuntimeError(f"W8A16 precision firewall: role={role_i} incompatible with AFM_W8={scope!r}")
    if role_i in _W8_DIFF_ROLES and scope not in ("diff", "all"):
        raise RuntimeError(f"W8A16 precision firewall: role={role_i} incompatible with AFM_W8={scope!r}")


def _is_mps_device_arg(device: Any) -> bool:
    if device is None:
        return False
    if isinstance(device, torch.Tensor):
        return device.device.type == "mps"
    if isinstance(device, torch.device):
        return device.type == "mps"
    if isinstance(device, str):
        return device.strip().lower().split(":", 1)[0] == "mps"
    return getattr(device, "type", None) == "mps"


def w8_query_v1(
    format_id: int,
    flags: int,
    out_features: int,
    in_features: int,
    *,
    role: int = 0,
    scale_dtype: int = 0,
    m_tokens: int = 0,
    arch_id: int = 0,
    device: Any = None,
) -> dict[str, int] | None:
    """Query W8A16 slab sizing via native CUDA or MPS bridge (None if bridge absent)."""
    if _is_mps_device_arg(device):
        from ariax_formers.metal import _mps_dispatch

        return _mps_dispatch.w8_query(
            int(out_features), int(in_features), int(format_id),
            int(scale_dtype), int(flags), int(role),
        )
    arch_tag = _arch_tag_from_id(int(arch_id))
    ext = load_torch_ext(arch_tag=arch_tag, allow_build=False) if arch_tag is not None else None
    if ext is None:
        ext = _call_w16_torch_ext()
    fn = getattr(ext, "afm_torch_w8_query_v1", None) if ext is not None else None
    if not callable(fn):
        if device is None and int(arch_id) == 0:
            from ariax_formers.core import backends as afm_backends

            if afm_backends.is_mps_torch_routing_enabled(auto_build=False):
                from ariax_formers.metal import _mps_dispatch

                return _mps_dispatch.w8_query(
                    int(out_features), int(in_features), int(format_id),
                    int(scale_dtype), int(flags), int(role),
                )
        return None
    return dict(
        fn(int(format_id), int(flags), int(out_features), int(in_features),
           int(role), int(scale_dtype), int(m_tokens), int(arch_id))
    )


def w8_pack_v1(
    src_w: torch.Tensor,
    *,
    src_bias: Optional[torch.Tensor] = None,
    format_id: int = 2,
    flags: int = 3,
    role: int = 0,
    scale_dtype: int = 1,
    arch_id: int = 0,
) -> torch.Tensor:
    """Pack a raw BF16/FP16/FP32 weight matrix into an opt-in W8A16 slab."""
    bias_rg = src_bias is not None and bool(src_bias.requires_grad)
    _check_w8_precision_firewall(
        requires_grad=bool(src_w.requires_grad) or bias_rg,
        role=role,
    )
    if int(flags) & _W8_FLAG_REQUIRES_GRAD:
        raise RuntimeError("W8A16 precision firewall: AFM_W8_FLAG_REQUIRES_GRAD rejected")
    has_bias = src_bias is not None and src_bias.numel() > 0
    eff_flags = (int(flags) | _W8_FLAG_HAS_BIAS) if has_bias else (int(flags) & ~_W8_FLAG_HAS_BIAS)
    if src_w.device.type == "mps":
        from ariax_formers.metal import _mps_dispatch

        slab = _mps_dispatch.w8_pack(
            src_w,
            src_bias=src_bias,
            format_id=int(format_id),
            scale_dtype=int(scale_dtype),
            flags=eff_flags,
            role=int(role),
        )
    else:
        ext = _call_w16_torch_ext(_first_cuda_or_tensor(src_w, src_bias))
        fn = getattr(ext, "afm_torch_w8_pack_v1", None) if ext is not None else None
        if not callable(fn):
            raise RuntimeError("afm_torch_w8_pack_v1 unavailable in active torch bridge")
        slab = fn(src_w, src_bias, int(format_id), eff_flags, int(role), int(scale_dtype), int(arch_id))
    _record_w8_slab_meta(
        slab,
        (
            int(format_id),
            int(eff_flags),
            int(src_w.shape[0]),
            int(src_w.shape[1]),
            int(role),
            int(scale_dtype),
            int(slab.numel()),
        ),
    )
    return slab


def w8_fwd_v1(
    x_in: torch.Tensor,
    slab: torch.Tensor,
    out_features: int,
    in_features: int,
    *,
    format_id: int = 2,
    flags: Optional[int] = None,
    role: int = 0,
    scale_dtype: int = 1,
    arch_id: int = 0,
) -> torch.Tensor:
    """Execute opt-in W8A16 linear / fused-SwiGLU forward GEMM."""
    _check_w8_precision_firewall(
        requires_grad=bool(x_in.requires_grad) or bool(slab.requires_grad),
        role=role,
    )
    meta = _lookup_w8_slab_meta(slab)
    if meta is not None:
        m_fmt, m_flags, m_out, m_in, m_role, m_sd, m_nbytes = meta
        if (
            int(format_id) != m_fmt
            or int(out_features) != m_out
            or int(in_features) != m_in
            or int(role) != m_role
            or int(scale_dtype) != m_sd
            or int(slab.numel()) != m_nbytes
        ):
            raise ValueError(
                f"W8 slab layout mismatch: packed={(m_fmt, m_out, m_in, m_role, m_sd, m_nbytes)} "
                f"vs fwd={(int(format_id), int(out_features), int(in_features), int(role), int(scale_dtype), int(slab.numel()))}"
            )
        if flags is None:
            eff_flags = m_flags
        else:
            eff_flags = int(flags)
            if (eff_flags & _W8_FLAG_HAS_BIAS) != (m_flags & _W8_FLAG_HAS_BIAS):
                raise ValueError(
                    f"W8 slab HAS_BIAS flag mismatch: packed flags={m_flags}, fwd flags={eff_flags}"
                )
    else:
        eff_flags = 3 if flags is None else int(flags)
        q = w8_query_v1(
            format_id, eff_flags, out_features, in_features,
            role=role, scale_dtype=scale_dtype, arch_id=arch_id,
            device=slab.device if slab.device.type == "mps" else None,
        )
        if isinstance(q, dict) and "slab_bytes" in q and int(slab.numel()) != int(q["slab_bytes"]):
            raise ValueError(
                f"W8 slab size mismatch for flags={eff_flags}: expected {int(q['slab_bytes'])}, got {int(slab.numel())}"
            )
    if eff_flags & _W8_FLAG_REQUIRES_GRAD:
        raise RuntimeError("W8A16 precision firewall: AFM_W8_FLAG_REQUIRES_GRAD rejected")
    if x_in.device.type == "mps":
        from ariax_formers.metal import _mps_dispatch

        return _mps_dispatch.w8_fwd(
            x_in, slab, int(out_features), int(in_features),
            format_id=int(format_id), scale_dtype=int(scale_dtype),
            flags=int(eff_flags), role=int(role),
        )
    ext = _call_w16_torch_ext(_first_cuda_or_tensor(x_in, slab))
    fn = getattr(ext, "afm_torch_w8_fwd_v1", None) if ext is not None else None
    if not callable(fn):
        raise RuntimeError("afm_torch_w8_fwd_v1 unavailable in active torch bridge")
    return fn(
        x_in, slab, int(out_features), int(in_features),
        int(format_id), int(eff_flags), int(role), int(scale_dtype), int(arch_id),
    )


class _EcoAxialRope3dFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        coords: torch.Tensor,
        inv_freq: Optional[torch.Tensor],
        out_dim: int,
        rope_base: float,
        interleaved: bool,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        coords_c = coords.contiguous()
        inv_freq_c = _contig_opt(inv_freq)
        ext = _call_w16_torch_ext(_first_cuda_or_tensor(x_c, coords_c, inv_freq_c))
        fn = getattr(ext, "afm_torch_eco_axial_rope3d_fwd", None) if ext is not None else None
        if not callable(fn):
            raise RuntimeError("afm_torch_eco_axial_rope3d_fwd unavailable")
        ctx.in_dim = int(x_c.shape[-1])
        ctx.rope_base = float(rope_base)
        ctx.interleaved = bool(interleaved)
        ctx.has_inv_freq = inv_freq_c is not None
        ctx.save_for_backward(
            coords_c, x_c,
            inv_freq_c if inv_freq_c is not None else coords_c.new_empty((0,)),
        )
        return fn(x_c, coords_c, inv_freq_c, int(out_dim), float(rope_base), bool(interleaved))

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        d_out: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], ...]:
        coords, x, inv_freq_s = ctx.saved_tensors
        d_out_c = d_out.contiguous()
        coords_c = coords.contiguous()
        x_c = x.contiguous()
        inv_freq_c = inv_freq_s.contiguous() if ctx.has_inv_freq else None
        ext = _call_w16_torch_ext(_first_cuda_or_tensor(d_out_c, coords_c, x_c, inv_freq_c))
        fn = getattr(ext, "afm_torch_eco_axial_rope3d_bwd", None) if ext is not None else None
        if not callable(fn):
            raise RuntimeError("afm_torch_eco_axial_rope3d_bwd unavailable")
        need_dx = bool(ctx.needs_input_grad[0])
        need_dc = bool(ctx.needs_input_grad[1])
        dx, dc = fn(
            d_out_c, coords_c, x_c if need_dc else None,
            inv_freq_c,
            ctx.in_dim, ctx.rope_base, ctx.interleaved, need_dx, need_dc,
        )
        return (
            dx if (need_dx and dx.numel() > 0) else None,
            dc if (need_dc and dc.numel() > 0) else None,
            None, None, None, None,
        )


def eco_axial_rope3d(
    x: torch.Tensor,
    coords: torch.Tensor,
    *,
    inv_freq: Optional[torch.Tensor] = None,
    out_dim: int = 0,
    rope_base: float = 10000.0,
    interleaved: bool = False,
) -> torch.Tensor:
    """Apply 3D axial RoPE via native ecosystem kernel."""
    return _EcoAxialRope3dFunction.apply(x, coords, inv_freq, out_dim, rope_base, interleaved)


def eco_rfd4_rms_adaln(
    B: int,
    L: int,
    C: int,
    H: int,
    C_ff: int = 0,
    C_z: int = 0,
    *,
    eps: float = 1e-5,
    bf16_io: Optional[bool] = None,
    qk_per_head: bool = False,
    a: Optional[torch.Tensor] = None,
    gamma_a: Optional[torch.Tensor] = None,
    scale_raw: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    q_in: Optional[torch.Tensor] = None,
    k_in: Optional[torch.Tensor] = None,
    gamma_q: Optional[torch.Tensor] = None,
    gamma_k: Optional[torch.Tensor] = None,
    swiglu_ab: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    gamma_z: Optional[torch.Tensor] = None,
    w_pair_2h: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Run RFD4 asymmetric RMS-AdaLN + QK-RMSNorm + swapped SwiGLU + dual bias read."""
    acts = [t for t in (a, q_in, k_in, swiglu_ab, z) if t is not None]
    if not acts:
        raise ValueError("eco_rfd4_rms_adaln requires at least one activation tensor")
    act_dtype = acts[0].dtype
    if act_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"eco_rfd4_rms_adaln requires FP32 or BF16 activations, got {act_dtype}")
    for t in acts[1:]:
        if t.dtype != act_dtype:
            raise ValueError(
                f"eco_rfd4_rms_adaln activation dtype mismatch: expected {act_dtype}, got {t.dtype}"
            )
    for t in (scale_raw, shift, w_pair_2h):
        if t is not None and t.dtype != act_dtype:
            raise ValueError(
                f"eco_rfd4_rms_adaln operand dtype mismatch: expected {act_dtype}, got {t.dtype}"
            )
    for g in (gamma_a, gamma_q, gamma_k, gamma_z):
        if g is not None and g.dtype != torch.float32:
            raise ValueError(
                f"eco_rfd4_rms_adaln gamma tensor must be FP32, got {g.dtype}"
            )
    derived_bf16 = act_dtype == torch.bfloat16
    if bf16_io is not None and bool(bf16_io) != derived_bf16:
        raise ValueError(
            f"eco_rfd4_rms_adaln bf16_io={bf16_io} conflicts with activation dtype {act_dtype}"
        )
    ext = _call_w16_torch_ext(_first_cuda_or_tensor(*acts, scale_raw, shift, w_pair_2h))
    fn = getattr(ext, "afm_torch_eco_rfd4_rms_adaln_fwd", None) if ext is not None else None
    if not callable(fn):
        raise RuntimeError("afm_torch_eco_rfd4_rms_adaln_fwd unavailable")
    return dict(
        fn(
            int(B), int(L), int(C), int(H), int(C_ff), int(C_z),
            float(eps), bool(derived_bf16), bool(qk_per_head),
            _contig_opt(a), _contig_opt(gamma_a), _contig_opt(scale_raw), _contig_opt(shift),
            _contig_opt(q_in), _contig_opt(k_in), _contig_opt(gamma_q), _contig_opt(gamma_k),
            _contig_opt(swiglu_ab), _contig_opt(z), _contig_opt(gamma_z), _contig_opt(w_pair_2h),
        )
    )


def eco_chai1_parallel_pair_merge(
    z_in: torch.Tensor,
    tri_mul_out: torch.Tensor,
    tri_attn_out: torch.Tensor,
    *,
    gate_mul: Optional[torch.Tensor] = None,
    gate_attn: Optional[torch.Tensor] = None,
    pair_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run Chai-1 parallel pair residual merge via native ecosystem kernel."""
    ext = _call_w16_torch_ext(_first_cuda_or_tensor(z_in, tri_mul_out, tri_attn_out, gate_mul, gate_attn, pair_mask))
    fn = getattr(ext, "afm_torch_eco_chai1_parallel_pair_merge", None) if ext is not None else None
    if not callable(fn):
        raise RuntimeError("afm_torch_eco_chai1_parallel_pair_merge unavailable")
    return fn(
        z_in.contiguous(), tri_mul_out.contiguous(), tri_attn_out.contiguous(),
        _contig_opt(gate_mul), _contig_opt(gate_attn), _contig_opt(pair_mask),
    )


def eco_esm3_geom_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    *,
    q_dist_pts: Optional[torch.Tensor] = None,
    k_dist_pts: Optional[torch.Tensor] = None,
    q_dir_vecs: Optional[torch.Tensor] = None,
    k_dir_vecs: Optional[torch.Tensor] = None,
    v_pts: Optional[torch.Tensor] = None,
    dist_w: Optional[torch.Tensor] = None,
    dir_w: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    scale_scalar: float = 0.0,
    scale_dist: float = 0.0,
    scale_dir: float = 0.0,
    raw_weights: bool = False,
    origin_dist: bool = False,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ESM3 Block-0 GeometricAttention forward via native ecosystem kernel."""
    ext = _call_w16_torch_ext(_first_cuda_or_tensor(q, k, v, rot, trans, q_dist_pts, k_dist_pts, v_pts))
    fn = getattr(ext, "afm_torch_eco_esm3_geom_attn_fwd", None) if ext is not None else None
    if not callable(fn):
        raise RuntimeError("afm_torch_eco_esm3_geom_attn_fwd unavailable")
    return fn(
        q.contiguous(), k.contiguous(), v.contiguous(), rot.contiguous(), trans.contiguous(),
        _contig_opt(q_dist_pts), _contig_opt(k_dist_pts), _contig_opt(q_dir_vecs), _contig_opt(k_dir_vecs), _contig_opt(v_pts),
        _contig_opt(dist_w), _contig_opt(dir_w), _contig_opt(mask),
        float(scale_scalar), float(scale_dist), float(scale_dir),
        bool(raw_weights), bool(origin_dist), bool(return_lse),
    )


__all__ = [
    "AFM_PF_API_VERSION",
    "AfmPfStatus",
    "CUBLAS_WS_BYTES",
    "ESM2_OP_FLAGS",
    "EsmcFlag",
    "EsmcFp8Mode",
    "EsmcSeqIdKind",
    "EsmcTapeTier",
    "FallbackReason",
    "ModelKind",
    "NormKind",
    "OpFlag",
    "RouteKind",
    "SLAB_ALIGNMENT_BYTES",
    "afm_pf_status_str",
    "atom_swa_transformer_fwd",
    "atom_transformer_fwd",
    "atom_window_attn_fwd",
    "bias_projection_pack_v2",
    "boltzgen_cond_trans_fwd",
    "boltzgen_cond_trans_fwd_f32",
    "boltzgen_mini_trimul_fwd",
    "boltzgen_miniformer_fwd",
    "clear_last_pf_route_stats",
    "diff_edm_post_v2",
    "diff_edm_pre_v2",
    "diff_edm_step_update",
    "diff_precompute_biases",
    "diff_precompute_biases_v2",
    "diff_transformer_fwd",
    "eco_axial_rope3d",
    "eco_chai1_parallel_pair_merge",
    "eco_esm3_geom_attn",
    "eco_rfd4_rms_adaln",
    "esm2_forward",
    "esmc_bwd",
    "esmc_fwd",
    "get_last_pf_route_stats",
    "get_loaded_binary_provenance",
    "get_native_pf_hit_counts",
    "kabsch_align_fwd",
    "mpnn_decode_sample_fwd",
    "mpnn_encode_fwd",
    "mpnn_sample_fwd",
    "msa_module_fwd",
    "pack_esmc_slab",
    "pack_pairformer_slab",
    "pack_ref_slab",
    "pair_only_fwd",
    "pairformer_bwd",
    "pairformer_fwd",
    "pf_grad_apply_v1",
    "pf_grad_bwd_v1",
    "pf_grad_query_v1",
    "pf_grad_route_stats_v1",
    "pf_grad_save_v1",
    "reset_native_pf_hit_counts",
    "resolve_pf_vram_budget_bytes",
    "unpack_ref_slab",
    "w8_fwd_v1",
    "w8_pack_v1",
    "w8_query_v1",
]
