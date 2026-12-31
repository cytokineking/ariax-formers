# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""AlphaFold 3 / Pairformer C-ABI v2.1 JAX XLA FFI bindings and pure-JAX fallback.

Registers the 5 thin XLA FFI handlers exported by ``csrc/jax_ffi/pairformer_ffi.cpp``:
  - ``afm_jax_pf_pairformer_fwd``
  - ``afm_jax_pf_pair_only_fwd``
  - ``afm_jax_pf_msa_module_fwd``
  - ``afm_jax_pf_diff_transformer_fwd``
  - ``afm_jax_pf_pairformer_bwd``

Safe to import in CPU-only or non-JAX Python environments (JAX is imported lazily).
When ``jax_ffi.so`` is absent or running on CPU, all public entrypoints execute
an exact pure-JAX reference implementation supporting ``jax.jit`` and ``jax.grad``
via ``@jax.custom_vjp``.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import threading
from typing import Any, Mapping, Sequence
import weakref

import numpy as np

from ariax_formers.core import env as _afm_env

AFM_PF_API_VERSION = 1
AFM_PF_ALIGN = 256
AFM_PF_CUBLAS_WS_BYTES = 32 << 20
AFM_PF_SLAB_MAGIC = 0x41464D5046563231  # "AFMPFV21"

AFM_PF_MODEL_AF3 = 1
AFM_PF_MODEL_BOLTZ2 = 2
AFM_PF_MODEL_PROTENIX_V1 = 3
AFM_PF_MODEL_PROTENIX_V2 = 4
AFM_PF_MODEL_OPENFOLD3 = 5
AFM_PF_MODEL_ESMFOLD2 = 6
AFM_PF_MODEL_BOLTZGEN = 7
AFM_PF_MODEL_CHAI1 = 8
AFM_PF_MODEL_MSA_PAIRFORMER = 9
AFM_PF_MODEL_DIFFUSION = 10

AFM_PF_NORM_LN = 0
AFM_PF_NORM_RMS = 1
AFM_PF_NORM_IDENTITY = 2

AFM_PF_OP_SKIP_TRIATTN = 1 << 0
AFM_PF_OP_SKIP_TRIMUL = 1 << 1
AFM_PF_OP_TRANS_SWIGLU = 1 << 2
AFM_PF_OP_SINGLE_APB = 1 << 3
AFM_PF_OP_SINGLE_ADALN = 1 << 4
AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS = 1 << 5
AFM_PF_OP_TRIMUL_IN_SWAP_AB = 1 << 6
AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7
AFM_PF_OP_OPM_BIAS_AFTER_MEAN = 1 << 8
AFM_PF_OP_SINGLE_Q_BIAS = 1 << 9
AFM_PF_OP_SINGLE_GO_BIAS = 1 << 10
AFM_PF_OP_TRIMUL_HAS_BIAS = 1 << 11
AFM_PF_OP_TRIATTN_HAS_BIAS = 1 << 12
AFM_PF_OP_OPM_HAS_LR_BIAS = 1 << 13
AFM_PF_OP_OPM_HAS_OUT_BIAS = 1 << 14
AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE = 1 << 15
AFM_PF_OP_SINGLE_PER_BLOCK_BIAS = 1 << 16
AFM_PF_OP_MASK_ALL_VALID = 1 << 17
AFM_PF_OP_MASK_SEPARABLE_PADDED = 1 << 18
AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL = 1 << 19
AFM_PF_OP_MSA_OPM_AFTER_PWA = 1 << 20
AFM_PF_OP_FAST_MXFP8 = 1 << 21
AFM_PF_OP_FAST_FP8_F16 = 1 << 22
AFM_PF_OP_COMP_HBM_STORAGE = 1 << 23
AFM_PF_OP_BWD_DET_ZERO_ATOMIC = 1 << 24
AFM_PF_OP_SINGLE_TRANS_FP32 = 1 << 25
AFM_PF_OP_DIFF_WINDOWED_COND = 1 << 26
AFM_PF_OP_BOLTZGEN_DOUBLE_GATE = 1 << 27
AFM_PF_OP_BOLTZGEN_MINIFORMER = 1 << 28
AFM_PF_OP_DIFF_SCOND_BROADCAST_B = 1 << 30
AFM_PF_OP_DIFF_POST_LNORM = 1 << 33
AFM_PF_OP_SINGLE_SEQ_FP32 = 1 << 38
_UNSUPPORTED_JAX_FP32_FLAGS = AFM_PF_OP_SINGLE_TRANS_FP32 | AFM_PF_OP_SINGLE_SEQ_FP32


AFM_PF_STATUS_NAMES: dict[int, str] = {
    0: "OK",
    1: "INVALID_ARG",
    2: "UNSUPPORTED_ARCH",
    3: "OOM",
    4: "OVERFLOW",
    5: "CAPTURE_UNSAFE",
    6: "CUDA",
    7: "UNSUPPORTED",
}


def _format_pf_status(status: int, *, arch_id: int | None = None) -> str:
    code = int(status)
    name = AFM_PF_STATUS_NAMES.get(code, "UNKNOWN")
    if code == 0:
        return "AFM_PF_OK(0)"
    if code == 2:
        arch_txt = f"arch_id={arch_id}" if arch_id is not None else "configured arch_id"
        return (
            f"AFM_PF_ERR_{name}({code}) ({arch_txt} is unsupported or incompatible with requested "
            "op_flags; omit arch_id or pass arch_id=0 to auto-detect the active GPU, or disable "
            "unsupported arch-specific flags such as FP8/MXFP8 on < sm_89)"
        )
    if code == 3:
        return f"AFM_PF_ERR_{name}({code}) (insufficient GPU VRAM for requested Pairformer layout/tape budget)"
    if code == 7:
        return f"AFM_PF_ERR_{name}({code}) (unsupported model_kind/op_flags combination)"
    return f"AFM_PF_ERR_{name}({code})"


def _validate_cfg_model_semantics(norm_cfg: Mapping[str, Any]) -> None:
    if int(norm_cfg.get("C_m", 0)) > 0 and int(norm_cfg.get("model_kind", 0)) != AFM_PF_MODEL_MSA_PAIRFORMER:
        raise ValueError(
            f"C_m={norm_cfg.get('C_m')} requires model_kind=AFM_PF_MODEL_MSA_PAIRFORMER "
            f"({AFM_PF_MODEL_MSA_PAIRFORMER}), got model_kind={norm_cfg.get('model_kind')}."
        )


def _reject_unsupported_jax_fp32_flags(op_flags: int, where: str) -> None:
    if int(op_flags) & _UNSUPPORTED_JAX_FP32_FLAGS:
        raise ValueError(
            f"{where}: AFM_PF_OP_SINGLE_SEQ_FP32 and AFM_PF_OP_SINGLE_TRANS_FP32 "
            "are not supported by JAX BF16 packing/FFI."
        )


def afm_pf_set_vram_budget_bytes(cfg: Any, bytes_: int) -> None:
    """Store u64 backward-tape VRAM budget inside ``AfmPfConfig.reserved[0..1]``."""
    v = int(bytes_) & 0xFFFFFFFFFFFFFFFF
    cfg.reserved[0] = v & 0xFFFFFFFF
    cfg.reserved[1] = (v >> 32) & 0xFFFFFFFF


def afm_pf_get_vram_budget_bytes(cfg: Any) -> int:
    """Read u64 backward-tape VRAM budget from ``AfmPfConfig.reserved[0..1]``."""
    return int(cfg.reserved[0]) | (int(cfg.reserved[1]) << 32)


def afm_pf_set_c_s_cond(cfg: Any, c_s_cond: int) -> None:
    """Store asymmetric Diffusion AdaLN conditioning width in ``AfmPfConfig.reserved[2]``."""
    cfg.reserved[2] = int(c_s_cond) & 0xFFFFFFFF


def afm_pf_get_c_s_cond(cfg: Any) -> int:
    """Read asymmetric Diffusion AdaLN conditioning width from ``AfmPfConfig.reserved[2]``."""
    val = int(cfg.reserved[2])
    return val if val != 0 else int(cfg.C_s)


def afm_pf_set_single_trans_factor(cfg: Any, factor: int) -> None:
    """Store asymmetric single/diffusion transition factor in ``AfmPfConfig.reserved[3]``."""
    cfg.reserved[3] = int(factor) & 0xFFFFFFFF


def afm_pf_get_single_trans_factor(cfg: Any) -> int:
    """Read asymmetric single/diffusion transition factor from ``AfmPfConfig.reserved[3]``."""
    val = int(cfg.reserved[3])
    return val if val != 0 else int(cfg.trans_factor)

_PF_OPM_C = 32
_PF_TRANS_CHUNK_TOKENS = 32768
_PF_OPM_TILE_I = 32
_PF_OPM_TILE_J = 256
_PF_PWA_CHUNK_TOKENS = 32768

PAIRFORMER_FFI_TARGETS: tuple[str, ...] = (
    "afm_jax_pf_pairformer_fwd",
    "afm_jax_pf_pair_only_fwd",
    "afm_jax_pf_msa_module_fwd",
    "afm_jax_pf_diff_transformer_fwd",
    "afm_jax_pf_pairformer_bwd",
)


# ---------------------------------------------------------------------------
# LP64 ctypes mirrors of csrc/core/abi/afm_pairformer_v2_api.h
# ---------------------------------------------------------------------------

class CAfmPfNormDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("has_scale", ctypes.c_uint8),
        ("has_offset", ctypes.c_uint8),
        ("is_adaln", ctypes.c_uint8),
        ("eps_f32", ctypes.c_float),
    ]


class CAfmPfConfig(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("model_kind", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("B_samples", ctypes.c_uint32),
        ("N_msa", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("C_z_mid", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("C_m", ctypes.c_uint32),
        ("H_tri", ctypes.c_uint32),
        ("D_tri", ctypes.c_uint32),
        ("H_s", ctypes.c_uint32),
        ("D_s", ctypes.c_uint32),
        ("H_m", ctypes.c_uint32),
        ("D_m", ctypes.c_uint32),
        ("trans_factor", ctypes.c_uint32),
        ("op_flags", ctypes.c_uint64),
        ("ln_eps_f32", ctypes.c_float),
        ("_pad0", ctypes.c_uint32),
        ("norm_pair", CAfmPfNormDesc),
        ("norm_single", CAfmPfNormDesc),
        ("norm_msa", CAfmPfNormDesc),
        ("reserved", ctypes.c_uint32 * 8),
    ]


class CAfmPfSizes(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("slab_bytes", ctypes.c_uint64),
        ("block_stride_bytes", ctypes.c_uint64),
        ("fwd_scratch_bytes", ctypes.c_uint64),
        ("bwd_tape_bytes", ctypes.c_uint64),
        ("bwd_scratch_bytes", ctypes.c_uint64),
        ("cublas_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 4),
    ]


class CAfmPfTriMulRaw(ctypes.Structure):
    _fields_ = [
        ("ln_in_scale", ctypes.c_void_p),
        ("ln_in_offset", ctypes.c_void_p),
        ("ln_out_scale", ctypes.c_void_p),
        ("ln_out_offset", ctypes.c_void_p),
        ("left_p_w", ctypes.c_void_p),
        ("left_g_w", ctypes.c_void_p),
        ("right_p_w", ctypes.c_void_p),
        ("right_g_w", ctypes.c_void_p),
        ("fused_p_w", ctypes.c_void_p),
        ("fused_g_w", ctypes.c_void_p),
        ("left_p_b", ctypes.c_void_p),
        ("left_g_b", ctypes.c_void_p),
        ("right_p_b", ctypes.c_void_p),
        ("right_g_b", ctypes.c_void_p),
        ("out_p_b", ctypes.c_void_p),
        ("out_g_b", ctypes.c_void_p),
        ("out_p_w", ctypes.c_void_p),
        ("out_g_w", ctypes.c_void_p),
    ]


class CAfmPfTriAttnRaw(ctypes.Structure):
    _fields_ = [
        ("ln_scale", ctypes.c_void_p),
        ("ln_offset", ctypes.c_void_p),
        ("q_w", ctypes.c_void_p),
        ("k_w", ctypes.c_void_p),
        ("v_w", ctypes.c_void_p),
        ("g_w", ctypes.c_void_p),
        ("b_w", ctypes.c_void_p),
        ("o_w", ctypes.c_void_p),
        ("g_b", ctypes.c_void_p),
        ("o_b", ctypes.c_void_p),
    ]


class CAfmPfTransRaw(ctypes.Structure):
    _fields_ = [
        ("ln_scale", ctypes.c_void_p),
        ("ln_offset", ctypes.c_void_p),
        ("w_a", ctypes.c_void_p),
        ("w_b", ctypes.c_void_p),
        ("w_out", ctypes.c_void_p),
        ("w_1", ctypes.c_void_p),
        ("b_1", ctypes.c_void_p),
        ("w_2", ctypes.c_void_p),
        ("b_2", ctypes.c_void_p),
        ("adaln_s_ln_scale", ctypes.c_void_p),
        ("adaln_gamma_w", ctypes.c_void_p),
        ("adaln_gamma_b", ctypes.c_void_p),
        ("adaln_beta_w", ctypes.c_void_p),
        ("og_w", ctypes.c_void_p),
        ("og_b", ctypes.c_void_p),
    ]


class CAfmPfSingleApbRaw(ctypes.Structure):
    _fields_ = [
        ("ln_s_scale", ctypes.c_void_p),
        ("ln_s_offset", ctypes.c_void_p),
        ("ln_z_scale", ctypes.c_void_p),
        ("ln_z_offset", ctypes.c_void_p),
        ("z_proj_w", ctypes.c_void_p),
        ("q_w", ctypes.c_void_p),
        ("q_b", ctypes.c_void_p),
        ("k_w", ctypes.c_void_p),
        ("v_w", ctypes.c_void_p),
        ("g_w", ctypes.c_void_p),
        ("g_b", ctypes.c_void_p),
        ("o_w", ctypes.c_void_p),
        ("o_b", ctypes.c_void_p),
        ("adaln_s_ln_scale", ctypes.c_void_p),
        ("adaln_gamma_w", ctypes.c_void_p),
        ("adaln_gamma_b", ctypes.c_void_p),
        ("adaln_beta_w", ctypes.c_void_p),
        ("og_w", ctypes.c_void_p),
        ("og_b", ctypes.c_void_p),
    ]


class CAfmPfMsaOpmRaw(ctypes.Structure):
    _fields_ = [
        ("ln_scale", ctypes.c_void_p),
        ("ln_offset", ctypes.c_void_p),
        ("left_w", ctypes.c_void_p),
        ("right_w", ctypes.c_void_p),
        ("left_b", ctypes.c_void_p),
        ("right_b", ctypes.c_void_p),
        ("out_w", ctypes.c_void_p),
        ("out_b", ctypes.c_void_p),
    ]


class CAfmPfMsaPwaRaw(ctypes.Structure):
    _fields_ = [
        ("ln_m_scale", ctypes.c_void_p),
        ("ln_m_offset", ctypes.c_void_p),
        ("ln_z_scale", ctypes.c_void_p),
        ("ln_z_offset", ctypes.c_void_p),
        ("z_proj_w", ctypes.c_void_p),
        ("v_w", ctypes.c_void_p),
        ("g_w", ctypes.c_void_p),
        ("o_w", ctypes.c_void_p),
        ("o_b", ctypes.c_void_p),
    ]


class CAfmPfPackBlockArgs(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("cfg", CAfmPfConfig),
        ("blk_idx", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
        ("out_slab", ctypes.c_void_p),
        ("out_slab_bytes", ctypes.c_uint64),
        ("tm_out", CAfmPfTriMulRaw),
        ("tm_in", CAfmPfTriMulRaw),
        ("ta_start", CAfmPfTriAttnRaw),
        ("ta_end", CAfmPfTriAttnRaw),
        ("pair_trans", CAfmPfTransRaw),
        ("single_apb", CAfmPfSingleApbRaw),
        ("single_trans", CAfmPfTransRaw),
        ("msa_opm", CAfmPfMsaOpmRaw),
        ("msa_pwa", CAfmPfMsaPwaRaw),
        ("msa_trans", CAfmPfTransRaw),
        ("reserved", ctypes.c_uint64 * 4),
    ]


_REGISTER_LOCK = threading.RLock()
_REGISTERED_TARGETS: dict[str, tuple[str, ...]] = {}
_REGISTERED_SOURCES: dict[str, str] = {}
_LOADED_LIBS: dict[str, ctypes.CDLL] = {}
_LOADED_CORE_LIBS: dict[str, ctypes.CDLL] = {}
_AF3_SLAB_CACHE: "weakref.WeakKeyDictionary[Any, PackedPairformerSlab]" = weakref.WeakKeyDictionary()


def _align256(n: int) -> int:
    return (int(n) + (AFM_PF_ALIGN - 1)) & ~(AFM_PF_ALIGN - 1)


def _split_u64(val: int) -> tuple[np.int32, np.int32]:
    u = int(val) & 0xFFFFFFFFFFFFFFFF
    lo = struct.unpack("<i", struct.pack("<I", u & 0xFFFFFFFF))[0]
    hi = struct.unpack("<i", struct.pack("<I", (u >> 32) & 0xFFFFFFFF))[0]
    return np.int32(lo), np.int32(hi)


def _i32(val: Any) -> np.int32:
    return np.int32(int(val))


def _f32(val: Any) -> np.float32:
    return np.float32(float(val))


_CC_TO_ARCH_TAG: dict[tuple[int, int], str] = {
    (8, 0): "sm80",
    (8, 6): "sm86",
    (8, 9): "sm89",
    (9, 0): "sm90a",
    (12, 0): "sm120a",
}


def _resolve_default_arch_id() -> int:
    try:
        from ariax_formers.core import cuda_env as _cuda_env

        cc = _cuda_env.cuda_compute_capability()
        if cc and len(cc) >= 2:
            maj, mn = int(cc[0]), int(cc[1])
            if maj > 0:
                return maj * 10 + mn
    except Exception:
        pass
    return 120


def _detect_target_arch_tag() -> str | None:
    try:
        from ariax_formers.core import cuda_env as _cuda_env

        cc = tuple(_cuda_env.cuda_compute_capability())
        return _CC_TO_ARCH_TAG.get((int(cc[0]), int(cc[1])))
    except Exception:
        return None


def _filter_so_candidates(matches: Sequence[str]) -> list[str]:
    return sorted(
        {m for m in matches if not Path(m).name.endswith((".lock", ".tmp"))}
    )


def _pick_arch_matched_glob(directory: Path, target_arch: str | None) -> Path | None:
    if target_arch is not None:
        for pat in (
            f"libariax_formers_core_{target_arch}.so*",
            f"libariax_formers_core_{target_arch}_*.so*",
            f"libariax_formers_core_{target_arch}*.dylib",
        ):
            matches = _filter_so_candidates(glob.glob(str(directory / pat)))
            if matches:
                return Path(matches[-1])
        return None
    matches: list[str] = []
    for pat in ("libariax_formers_core*.so*", "libariax_formers_core*.dylib"):
        matches.extend(glob.glob(str(directory / pat)))
    unique = _filter_so_candidates(matches)
    return Path(unique[0]) if len(unique) == 1 else None


def _discover_core_so(explicit_path: str | Path | None = None) -> Path | None:
    from ariax_formers.jax import build as _jax_build

    target_arch = _detect_target_arch_tag()
    pkg_lib_dir = Path(__file__).resolve().parent.parent / "_lib"
    cache_dir = Path(_afm_env.cache_root()) / "cuda_trunk"
    return _jax_build.resolve_core_so(
        explicit_path,
        arch_tag=target_arch,
        pkg_lib_dir=pkg_lib_dir,
        cache_dir=cache_dir,
    )


def _load_core_lib(so_path: str | Path | None = None) -> ctypes.CDLL | None:
    with _REGISTER_LOCK:
        resolved = _discover_core_so(so_path)
        if resolved is None:
            return None
        key = str(resolved.resolve())
        lib = _LOADED_CORE_LIBS.get(key)
        if lib is not None:
            return lib
        try:
            from ariax_formers.core import cuda_env as _cuda_env

            _cuda_env.preload_nvidia_pip_libs()
        except Exception:
            pass
        try:
            rtld_local = getattr(ctypes, "RTLD_LOCAL", 0)
            lib = ctypes.CDLL(key, mode=rtld_local)
        except OSError:
            return None
        api_ver = getattr(lib, "afm_pf_api_version", None)
        query_fn = getattr(lib, "afm_pf_query_sizes", None)
        pack_fn = getattr(lib, "afm_pf_pack_block_weights", None)
        if api_ver is None or query_fn is None or pack_fn is None:
            return None
        api_ver.argtypes = []
        api_ver.restype = ctypes.c_uint32
        query_fn.argtypes = [ctypes.POINTER(CAfmPfConfig), ctypes.POINTER(CAfmPfSizes)]
        query_fn.restype = ctypes.c_int32
        pack_fn.argtypes = [ctypes.POINTER(CAfmPfPackBlockArgs), ctypes.c_void_p]
        pack_fn.restype = ctypes.c_int32
        if int(api_ver()) != AFM_PF_API_VERSION:
            return None
        _LOADED_CORE_LIBS[key] = lib
        return lib


def _build_c_pf_config(cfg: Mapping[str, Any]) -> CAfmPfConfig:
    norm_cfg = _normalize_cfg(cfg)
    op_flags = int(norm_cfg["op_flags"]) & 0xFFFFFFFFFFFFFFFF
    nk = int(norm_cfg["norm_kind"])
    has_scale = 0 if nk == AFM_PF_NORM_IDENTITY else 1
    has_off = 1 if (nk == AFM_PF_NORM_LN and bool(norm_cfg["norm_has_offset"])) else 0
    is_adaln = 1 if (op_flags & AFM_PF_OP_SINGLE_ADALN) else 0
    eps = float(np.float32(norm_cfg["ln_eps_f32"]))
    c_cfg = CAfmPfConfig()
    c_cfg.struct_bytes = ctypes.sizeof(CAfmPfConfig)
    c_cfg.arch_id = int(norm_cfg["arch_id"])
    c_cfg.model_kind = int(norm_cfg["model_kind"])
    c_cfg.num_blocks = int(norm_cfg["num_blocks"])
    c_cfg.L = int(norm_cfg["L"])
    c_cfg.B_samples = int(norm_cfg["B_samples"])
    c_cfg.N_msa = int(norm_cfg["N_msa"])
    c_cfg.C_z = int(norm_cfg["C_z"])
    c_cfg.C_z_mid = int(norm_cfg["C_z_mid"])
    c_cfg.C_s = int(norm_cfg["C_s"])
    c_cfg.C_m = int(norm_cfg["C_m"])
    c_cfg.H_tri = int(norm_cfg["H_tri"])
    c_cfg.D_tri = int(norm_cfg["D_tri"])
    c_cfg.H_s = int(norm_cfg["H_s"])
    c_cfg.D_s = int(norm_cfg["D_s"])
    c_cfg.H_m = int(norm_cfg["H_m"])
    c_cfg.D_m = int(norm_cfg["D_m"])
    c_cfg.trans_factor = int(norm_cfg["trans_factor"])
    c_cfg.op_flags = op_flags
    c_cfg.ln_eps_f32 = eps
    c_cfg._pad0 = 0
    c_cfg.norm_pair = CAfmPfNormDesc(nk, has_scale, has_off, 0, eps)
    c_cfg.norm_single = CAfmPfNormDesc(nk, has_scale, has_off, is_adaln, eps)
    c_cfg.norm_msa = CAfmPfNormDesc(nk, has_scale, has_off, 0, eps)
    afm_pf_set_vram_budget_bytes(c_cfg, int(norm_cfg["vram_budget_bytes"]))
    afm_pf_set_c_s_cond(c_cfg, int(norm_cfg.get("c_s_cond", 0)))
    afm_pf_set_single_trans_factor(c_cfg, int(norm_cfg.get("single_trans_factor", 0)))
    return c_cfg


def _wl_block_bytes(arch_id: int) -> int:
    """Exact mirror of tc2::trunk::wl_block_bytes(arch_id) in tc2_weight_layout.hpp."""
    sm90_family = arch_id in (90, 100)
    opm = (
        _align256(2 * 256 * 4)
        + _align256(256 * 32 * 2)
        + _align256(256 * 32 * 2)
        + _align256(2 * 32 * 4)
        + _align256(32 * 32 * 128 * 2)
        + _align256(128 * 4)
    )
    msa_row = (
        _align256(2 * 256 * 4)
        + _align256(2 * 128 * 4)
        + _align256(4 * 256 * 256 * 2)
        + _align256(128 * 8 * 2)
        + _align256(256 * 4)
        + _align256(256 * 256 * 2)
        + _align256(256 * 4)
    )
    msa_col = (
        _align256(2 * 256 * 4)
        + _align256(4 * 256 * 256 * 2)
        + _align256(256 * 4)
        + _align256(256 * 256 * 2)
        + _align256(256 * 4)
    )
    msa_trans = (
        _align256(2 * 256 * 4)
        + _align256(256 * 1024 * 2)
        + _align256(1024 * 4)
        + _align256(1024 * 256 * 2)
        + _align256(256 * 4)
    )
    pair_trans = (
        _align256(2 * 128 * 4)
        + _align256(128 * 512 * 2)
        + _align256(512 * 4)
        + _align256(512 * 128 * 2)
        + _align256(128 * 4)
    )
    tm = 365568 if sm90_family else 402432
    ta = 172032 if sm90_family else 709376
    return opm + msa_row + msa_col + msa_trans + 2 * tm + 2 * ta + pair_trans


def _v1_pair_c128_geom_ok(arch_id: int, L: int) -> bool:
    if arch_id == 90:
        return 128 <= L <= 512 and (L & 7) == 0
    if arch_id in (80, 86, 89, 120):
        return L >= 64 and (L <= 1920 or (L & 7) == 0)
    return False


def _alloc_field(cur: int, nbytes: int) -> int:
    if nbytes == 0:
        return cur
    return _align256(_align256(cur) + nbytes)


def _compute_pairformer_sizes_analytical(cfg: Mapping[str, Any]) -> dict[str, int]:
    """Exact Python mirror of ``pf_compute_layout`` + ``pf_bwd_plan_tape_from_cfg``."""
    nc = _normalize_cfg(cfg)
    arch_id = int(nc["arch_id"])
    model_kind = int(nc["model_kind"])
    num_blocks = max(1, int(nc["num_blocks"]))
    L = max(1, int(nc["L"]))
    B = max(1, int(nc["B_samples"]))
    N_msa = max(0, int(nc["N_msa"]))
    C_z = int(nc["C_z"])
    C_z_mid = int(nc["C_z_mid"])
    C_s = int(nc["C_s"])
    C_m = int(nc["C_m"])
    H_tri = int(nc["H_tri"])
    D_tri = int(nc["D_tri"])
    H_s = int(nc["H_s"])
    D_s = int(nc["D_s"])
    H_m = int(nc["H_m"])
    D_m = int(nc["D_m"])
    tf = int(nc["trans_factor"])
    op_flags = int(nc["op_flags"])
    nk = int(nc["norm_kind"])

    is_diff = model_kind == AFM_PF_MODEL_DIFFUSION
    is_msa = model_kind == AFM_PF_MODEL_MSA_PAIRFORMER
    skip_tm = bool(op_flags & AFM_PF_OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & AFM_PF_OP_SKIP_TRIATTN)
    is_swiglu = bool(op_flags & AFM_PF_OP_TRANS_SWIGLU)
    has_single = bool(op_flags & AFM_PF_OP_SINGLE_APB) or is_diff
    has_adaln = bool(op_flags & AFM_PF_OP_SINGLE_ADALN)
    precomp_bias = bool(op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS)
    tm_bias = bool(op_flags & AFM_PF_OP_TRIMUL_HAS_BIAS)
    ta_bias = bool(op_flags & AFM_PF_OP_TRIATTN_HAS_BIAS)
    opm_lr_bias = bool(op_flags & AFM_PF_OP_OPM_HAS_LR_BIAS)
    opm_out_bias = bool(op_flags & AFM_PF_OP_OPM_HAS_OUT_BIAS)
    has_q_bias = bool(op_flags & AFM_PF_OP_SINGLE_Q_BIAS)
    has_go_bias = bool(op_flags & AFM_PF_OP_SINGLE_GO_BIAS)
    c_s_cond = (int(nc.get("c_s_cond", 0)) or C_s) if is_diff else C_s
    st_tf = int(nc.get("single_trans_factor", 0)) or tf
    is_double_gate = is_diff and bool(op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE)
    has_post_ln = is_diff and bool(op_flags & AFM_PF_OP_DIFF_POST_LNORM)

    has_tm = (not is_diff) and C_z > 0 and (not skip_tm)
    has_ta = (not is_diff) and C_z > 0 and (not skip_ta)
    has_pair_trans = (not is_diff) and C_z > 0
    has_msa = is_msa
    has_v1_pair_c128 = (
        has_tm
        and has_ta
        and C_z == 128
        and C_z_mid == 128
        and H_tri == 4
        and D_tri == 32
        and nk == AFM_PF_NORM_LN
    )
    has_quant_fwd = bool(op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_FAST_FP8_F16))
    has_comp_tm_fwd = has_tm and bool(op_flags & AFM_PF_OP_COMP_HBM_STORAGE)
    bwd_ta_ok = (not has_ta) or (D_tri <= 64 and H_tri <= 16)
    bwd_supported = (
        (not is_diff)
        and (not is_msa)
        and C_z > 0
        and (not has_quant_fwd)
        and (not has_comp_tm_fwd)
        and bwd_ta_ok
    )

    cur = 0
    if has_tm:
        for _ in range(2):
            cur = _align256(cur)
            for nb in (
                C_z * 4,
                C_z * 4,
                C_z_mid * 4,
                C_z_mid * 4,
                C_z_mid * C_z * 2,
                C_z_mid * C_z * 2,
                C_z_mid * C_z * 2,
                C_z_mid * C_z * 2,
                C_z_mid * 4 if tm_bias else 0,
                C_z_mid * 4 if tm_bias else 0,
                C_z_mid * 4 if tm_bias else 0,
                C_z_mid * 4 if tm_bias else 0,
                C_z * C_z_mid * 2,
                C_z * C_z * 2,
                C_z * 4 if tm_bias else 0,
                C_z * 4 if tm_bias else 0,
            ):
                cur = _alloc_field(cur, nb)
    if has_ta:
        hd_tri = H_tri * D_tri
        for _ in range(2):
            cur = _align256(cur)
            for nb in (
                C_z * 4,
                C_z * 4,
                hd_tri * C_z * 2,
                hd_tri * C_z * 2,
                hd_tri * C_z * 2,
                hd_tri * C_z * 2,
                H_tri * C_z * 2,
                C_z * hd_tri * 2,
                hd_tri * 4 if ta_bias else 0,
                C_z * 4 if ta_bias else 0,
            ):
                cur = _alloc_field(cur, nb)
    if has_v1_pair_c128:
        cur = _alloc_field(cur, _align256(_wl_block_bytes(arch_id)))

    def _layout_trans_cur(
        c_cur: int,
        C: int,
        adaln: bool,
        *,
        factor: int = tf,
        c_cond: int = 0,
        double_gate: bool = False,
        post_ln: bool = False,
    ) -> tuple[int, int]:
        H = C * factor
        cc = c_cond if c_cond > 0 else C
        eff_double_gate = is_swiglu and double_gate
        eff_post_ln = adaln and post_ln
        c_cur = _align256(c_cur)
        w_ab_b = ((3 if eff_double_gate else 2) if is_swiglu else 1) * H * C * 2
        for nb in (
            0 if adaln else C * 4,
            0 if adaln else C * 4,
            w_ab_b,
            C * H * 2,
            0 if is_swiglu else H * 4,
            0 if is_swiglu else C * 4,
            cc * 4 if adaln else 0,
            C * cc * 2 if adaln else 0,
            C * 4 if adaln else 0,
            C * cc * 2 if adaln else 0,
            C * cc * 2 if adaln else 0,
            C * 4 if adaln else 0,
            C * 4 if eff_post_ln else 0,
            C * 4 if eff_post_ln else 0,
        ):
            c_cur = _alloc_field(c_cur, nb)
        return c_cur, H

    pt_H = C_z * tf
    if has_pair_trans:
        cur, pt_H = _layout_trans_cur(cur, C_z, False)
        want_mxfp8 = (
            arch_id == 120
            and bool(op_flags & AFM_PF_OP_FAST_MXFP8)
            and is_swiglu
            and 64 <= C_z <= 512
            and (C_z & 63) == 0
            and pt_H >= 64
            and (pt_H & 63) == 0
        )
        if want_mxfp8:
            hc = pt_H * C_z
            for nb in (hc, hc, hc, hc >> 5, hc >> 5, hc >> 5):
                cur = _alloc_field(cur, nb)

    st_H = C_s * st_tf
    if has_single:
        has_z_proj = C_z > 0 and (not precomp_bias)
        hd_s = H_s * D_s
        cur = _align256(cur)
        for nb in (
            0 if has_adaln else C_s * 4,
            0 if has_adaln else C_s * 4,
            C_z * 4 if has_z_proj else 0,
            C_z * 4 if has_z_proj else 0,
            H_s * C_z * 2 if has_z_proj else 0,
            4 * hd_s * C_s * 2,
            hd_s * 4 if has_q_bias else 0,
            hd_s * 4 if has_go_bias else 0,
            C_s * hd_s * 2,
            C_s * 4 if has_go_bias else 0,
            c_s_cond * 4 if has_adaln else 0,
            C_s * c_s_cond * 2 if has_adaln else 0,
            C_s * 4 if has_adaln else 0,
            C_s * c_s_cond * 2 if has_adaln else 0,
            C_s * c_s_cond * 2 if has_adaln else 0,
            C_s * 4 if has_adaln else 0,
        ):
            cur = _alloc_field(cur, nb)
        cur, st_H = _layout_trans_cur(
            cur,
            C_s,
            has_adaln,
            factor=st_tf,
            c_cond=c_s_cond,
            double_gate=is_double_gate,
            post_ln=has_post_ln,
        )
        want_diff_ffw_mxfp8 = (
            is_diff
            and arch_id == 120
            and bool(op_flags & AFM_PF_OP_FAST_MXFP8)
            and not bool(op_flags & AFM_PF_OP_SINGLE_TRANS_FP32)
            and is_swiglu
            and 64 <= C_s <= 1024
            and (C_s & 63) == 0
            and st_H >= 64
            and (st_H & 63) == 0
        )
        if want_diff_ffw_mxfp8:
            hc = st_H * C_s
            q_fields = (
                (hc, hc, hc, hc, hc >> 5, hc >> 5, hc >> 5, hc >> 5)
                if is_double_gate
                else (hc, hc, hc, hc >> 5, hc >> 5, hc >> 5)
            )
            for nb in q_fields:
                cur = _alloc_field(cur, nb)

    if has_msa:
        cur = _align256(cur)
        for nb in (
            C_m * 4,
            C_m * 4,
            2 * _PF_OPM_C * C_m * 2,
            _PF_OPM_C * 4 if opm_lr_bias else 0,
            _PF_OPM_C * 4 if opm_lr_bias else 0,
            C_z * _PF_OPM_C * _PF_OPM_C * 2,
            C_z * 4 if opm_out_bias else 0,
        ):
            cur = _alloc_field(cur, nb)
        hd_m = H_m * D_m
        cur = _align256(cur)
        for nb in (
            C_m * 4,
            C_m * 4,
            C_z * 4,
            C_z * 4,
            H_m * C_z * 2,
            2 * hd_m * C_m * 2,
            C_m * hd_m * 2,
            C_m * 4,
        ):
            cur = _alloc_field(cur, nb)
        cur, _ = _layout_trans_cur(cur, C_m, False)

    block_stride_bytes = max(AFM_PF_ALIGN, _align256(cur))
    slab_bytes = _align256(AFM_PF_ALIGN + block_stride_bytes * num_blocks)

    # Forward scratch sizing (exact mirror of pairformer_engine.cpp:969-1159).
    L2 = L * L
    N = N_msa if N_msa > 0 else 1
    fwd_ws = 0
    if C_z > 0:
        fwd_ws += 2 * _align256(L2 * C_z * 2)
    if has_single and C_s > 0:
        fwd_ws += 2 * _align256(B * L * C_s * 2)
    if has_msa and N_msa > 0 and C_m > 0:
        fwd_ws += 2 * _align256(N * L * C_m * 2)

    z_live_extra = 2 * _align256(L2 * C_z * 2) if (has_tm or has_ta or has_pair_trans) else 0
    v1_pair_ok = has_v1_pair_c128 and _v1_pair_c128_geom_ok(arch_id, L)
    if v1_pair_ok:
        fwd_ws += _align256(L)

    align_np32 = arch_id == 120 and bool(op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_COMP_HBM_STORAGE))
    np_tm = ((L + 31) & ~31) if align_np32 else ((L + 1) if ((L & 1) and L >= 127) else L)
    max_sub_ws = 0
    if has_tm:
        z_b = _align256(L2 * C_z * 2)
        m_b = _align256(np_tm * np_tm * C_z_mid * 2)
        row_b = _align256(L * C_z_mid * 2)
        tm_ws = z_b + max(z_b, row_b) + z_live_extra + 3 * m_b
        if v1_pair_ok:
            Lp = ((L + 31) & ~31) if align_np32 else ((L + 15) & ~15)
            z_p = _align256(Lp * Lp * 128 * 2)
            st_p = _align256(Lp * Lp * 8)
            lp_a = _align256(Lp)
            tm_ws = max(tm_ws, 5 * z_p + st_p + lp_a + z_live_extra)
        max_sub_ws = max(max_sub_ws, tm_ws)

    if has_ta:
        bias_ld_ta = (L + 7) & ~7
        z_b = _align256(L2 * C_z * 2)
        qkvg_b = _align256(L2 * 4 * C_z * 2)
        bias_b = _align256(H_tri * L * bias_ld_ta * 2)
        ta_ws = 2 * z_b + z_live_extra + qkvg_b + bias_b
        if v1_pair_ok:
            bias_ld = (L + 7) & ~7
            b_pad = _align256(4 * L * bias_ld * 2)
            st_b = _align256(L2 * 8)
            ta_ws = max(ta_ws, 5 * z_b + 2 * b_pad + st_b + z_live_extra)
        max_sub_ws = max(max_sub_ws, ta_ws)

    def _trans_ws(C: int, factor: int, max_tokens: int, adaln: bool, extra_live: int) -> int:
        T = min(max_tokens, _PF_TRANS_CHUNK_TOKENS)
        H = C * factor
        xn_b = _align256(T * C * 2)
        ab_b = _align256(T * 2 * H * 2)
        h_b = _align256(T * H * 2)
        return xn_b * (4 if adaln else 2) + ab_b + h_b + extra_live

    if has_pair_trans:
        max_sub_ws = max(max_sub_ws, _trans_ws(C_z, tf, L2, False, z_live_extra))
    diff_e4m3_bias = (
        is_diff
        and bool(op_flags & AFM_PF_OP_COMP_HBM_STORAGE)
        and (not precomp_bias)
        and (not has_go_bias)
        and C_z > 0
    )
    if has_single and C_s > 0:
        single_trans_has_mxfp8 = bool(want_diff_ffw_mxfp8)
        diff_ffw_fast = (
            is_diff
            and has_adaln
            and (not bool(op_flags & AFM_PF_OP_SINGLE_TRANS_FP32))
            and (
                single_trans_has_mxfp8
                or (
                    is_swiglu
                    and (
                        ((C_s & 7) == 0 and ((C_s * st_tf) & 7) == 0)
                        if (is_double_gate or c_s_cond != C_s or has_post_ln)
                        else (C_s == 768 and ((C_s * st_tf) & 31) == 0)
                    )
                )
            )
        )
        if not diff_ffw_fast:
            max_sub_ws = max(max_sub_ws, _trans_ws(C_s, st_tf, B * L, has_adaln, 0))
        bias_b = _align256(H_s * L2 * 2)
        sn_b = _align256(B * L * C_s * 2)
        shat_b = _align256(B * L * c_s_cond * 2)
        qkvg_b = _align256(B * L * 4 * C_s * 2)
        o_b = _align256(B * L * C_s * 2)
        eff_bias_b = bias_b
        if is_diff and diff_e4m3_bias:
            eff_bias_b = _align256(H_s * L2) + _align256(H_s * 4)
        attn_cond_b = (sn_b * 2 + shat_b) if has_adaln else sn_b
        max_sub_ws = max(max_sub_ws, eff_bias_b + attn_cond_b + qkvg_b + o_b)
        if is_diff and has_adaln:
            H_s_ff = C_s * st_tf
            if single_trans_has_mxfp8 and (not bool(op_flags & AFM_PF_OP_SINGLE_TRANS_FP32)):
                T_ffw = min(B * L, 32768 if st_tf <= 4 else 1024)
                ffw_ws = (
                    _align256(T_ffw * C_s)
                    + _align256(T_ffw * (C_s >> 5))
                    + _align256(T_ffw * H_s_ff)
                    + _align256(T_ffw * (H_s_ff >> 5))
                )
            else:
                T_ffw = min(B * L, 32768 if st_tf <= 2 else 1024)
                up_mult = 3 if is_double_gate else 2
                ffw_ws = _align256(T_ffw * up_mult * H_s_ff * 2)
            cond_ws = max(sn_b, shat_b) + sn_b * 3 + ffw_ws
            max_sub_ws = max(max_sub_ws, cond_ws)
            # Account for 2-site broadcast/B=1 conditioning: 4*csn + max(6*sn, max(sn, shat) + ffw_ws).
            cond_m_ws = L if bool(op_flags & AFM_PF_OP_DIFF_SCOND_BROADCAST_B) else (B * L)
            csn_b = _align256(cond_m_ws * C_s * 2)
            cshat_b = _align256(cond_m_ws * c_s_cond * 2)
            two_site_ws = 4 * csn_b + max(6 * sn_b, max(sn_b, cshat_b) + ffw_ws)
            max_sub_ws = max(max_sub_ws, two_site_ws)
    if has_msa and C_m > 0:
        max_sub_ws = max(max_sub_ws, _trans_ws(C_m, tf, N * L, False, 0))
        N16 = (N + 15) & ~15
        tile_i = min(L, _PF_OPM_TILE_I)
        tile_j = min(L, _PF_OPM_TILE_J)
        mn_b = _align256(N * L * C_m * 2)
        lr_b = _align256(L * _PF_OPM_C * N16 * 2)
        pf_b = _align256(tile_i * tile_j * 1024 * 4)
        pb_b = _align256(tile_i * tile_j * 1024 * 2)
        nij_b = _align256(L2 * 4)
        dz_b = _align256(tile_i * tile_j * C_z * 2)
        max_sub_ws = max(max_sub_ws, mn_b + 2 * lr_b + pf_b + pb_b + nij_b + dz_b)
        if (
            arch_id == 120
            and bool(op_flags & AFM_PF_OP_FAST_MXFP8)
            and C_m in (64, 128, 192, 256)
            and C_z in (64, 128, 256, 384, 448, 512)
            and N_msa > 0
        ):
            s32 = (N_msa + 31) & ~31
            n_s32 = s32 >> 5
            lc = L * _PF_OPM_C
            cur_mx = 0
            for nb in (lc * s32, lc * s32, lc * n_s32, lc * n_s32, C_z * 1024, C_z * 32):
                cur_mx = _alloc_field(cur_mx, nb)
            max_sub_ws = max(max_sub_ws, _align256(cur_mx))

        R = max(1, min(N, min(64, _PF_PWA_CHUNK_TOKENS // L)))
        hd_m = H_m * D_m
        w_b = _align256(H_m * L2 * 2)
        zn_b = _align256(L2 * C_z * 2)
        mch_b = _align256(R * L * C_m * 2)
        vg_b = _align256(R * L * hd_m * 2)
        vt_b = _align256(H_m * L * R * D_m * 2)
        max_sub_ws = max(max_sub_ws, w_b + zn_b + mch_b + 3 * vg_b + max(w_b, 2 * vt_b))

    fwd_scratch_bytes = _align256(fwd_ws + max_sub_ws)

    # Backward tape & scratch sizing (exact mirror of pf_bwd_plan_tape_from_cfg + engine).
    bwd_tape_bytes = 0
    bwd_scratch_bytes = 0
    if bwd_supported:
        vram_budget = int(nc["vram_budget_bytes"])
        z_bytes = L2 * C_z * 2
        want_s = has_single and C_s > 0
        s_bytes = (L * C_s * 2) if want_s else 0
        tm_cll_bytes = (L2 * (C_z_mid if C_z_mid > 0 else C_z) * 2) if has_tm else 0
        apb_lse_bytes = (H_s * L * 4) if want_s else 0
        apb_bias_bytes = (H_s * L2 * 2) if want_s else 0
        apb_o_bytes = (L * H_s * D_s * 2) if (want_s and D_s > 0) else 0
        ta_lse_bytes = (H_tri * L2 * 4) if has_ta else 0
        ta_o_bytes = (L2 * H_tri * D_tri * 2) if has_ta else 0

        allow_t1_ta_olse = False
        allow_t1_apb_olse = True
        allow_t1_apb_bias = True
        v1_skip_tcll = (
            has_v1_pair_c128
            and (op_flags & (AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL)) == 0
            and (
                (arch_id == 90 and 128 <= L <= 512 and (L & 7) == 0)
                or (arch_id in (80, 86, 89, 120) and L >= 64 and (L <= 1920 or (L & 7) == 0))
            )
        )
        allow_t1_tm_tcll = not v1_skip_tcll

        def _blk_tape_bytes(inc_t1a: bool, inc_t1b: bool, inc_t2: bool) -> int:
            tc_cur = _alloc_field(0, z_bytes)
            tc_cur = _alloc_field(tc_cur, s_bytes)
            if inc_t1a:
                if has_ta and allow_t1_ta_olse:
                    tc_cur = _alloc_field(tc_cur, ta_o_bytes)
                    tc_cur = _alloc_field(tc_cur, ta_o_bytes)
                    tc_cur = _alloc_field(tc_cur, ta_lse_bytes)
                    tc_cur = _alloc_field(tc_cur, ta_lse_bytes)
                saved_s_post_apb = False
                if want_s:
                    if allow_t1_apb_olse:
                        if apb_o_bytes > 0:
                            tc_cur = _alloc_field(tc_cur, apb_o_bytes)
                        tc_cur = _alloc_field(tc_cur, apb_lse_bytes)
                    if allow_t1_apb_bias:
                        tc_cur = _alloc_field(tc_cur, apb_bias_bytes)
                    if allow_t1_apb_olse or allow_t1_apb_bias:
                        tc_cur = _alloc_field(tc_cur, s_bytes)
                        saved_s_post_apb = True
            else:
                saved_s_post_apb = False
            if inc_t1b and has_tm and allow_t1_tm_tcll:
                tc_cur = _alloc_field(tc_cur, tm_cll_bytes)
                tc_cur = _alloc_field(tc_cur, tm_cll_bytes)
            if inc_t2:
                if has_tm:
                    tc_cur = _alloc_field(tc_cur, z_bytes)
                    tc_cur = _alloc_field(tc_cur, z_bytes)
                if has_ta:
                    tc_cur = _alloc_field(tc_cur, z_bytes)
                    tc_cur = _alloc_field(tc_cur, z_bytes)
                if want_s and not saved_s_post_apb:
                    tc_cur = _alloc_field(tc_cur, s_bytes)
            return _align256(tc_cur)

        t0_blk = _blk_tape_bytes(False, False, False)
        t0_total = _align256(t0_blk * num_blocks)
        if vram_budget > 0:
            if vram_budget < t0_total:
                raise RuntimeError(
                    f"vram_budget_bytes={vram_budget} is below minimum T0 tape {t0_total} (AFM_PF_ERR_OOM)"
                )
            t1a_blk = _blk_tape_bytes(True, False, False)
            t1b_blk = _blk_tape_bytes(False, True, False)
            full_blk = _blk_tape_bytes(True, True, True)
            t1a_extra = max(0, t1a_blk - t0_blk)
            t1b_extra = max(0, t1b_blk - t0_blk)
            rem = vram_budget - t0_total
            global_t1a = False
            global_t1b = False
            if t1a_extra > 0 and rem >= t1a_extra * num_blocks:
                global_t1a = True
                rem -= t1a_extra * num_blocks
            if t1b_extra > 0 and rem >= t1b_extra * num_blocks:
                global_t1b = True
                rem -= t1b_extra * num_blocks
            base_blk = _blk_tape_bytes(global_t1a, global_t1b, False)
            t2_extra = max(0, full_blk - base_blk)
            k_full = min(num_blocks, rem // t2_extra) if t2_extra > 0 else 0
            bwd_tape_bytes = _align256(
                base_blk * (num_blocks - k_full) + full_blk * k_full
            )
        else:
            bwd_tape_bytes = t0_total

        z_a = _align256(z_bytes)
        s_a = _align256(s_bytes)
        n_z_slots = 4 + (2 if has_tm else 0) + (2 if has_ta else 0) + (1 if has_single else 0)
        n_s_slots = 4 if has_single else 0
        bwd_fixed = n_z_slots * z_a + n_s_slots * s_a
        bwd_sub = fwd_scratch_bytes
        if has_tm and C_z_mid > 0:
            m_b = _align256(L2 * C_z_mid * 2)
            s_b = _align256(L2 * 8)
            bwd_sub = max(bwd_sub, _align256(5 * z_a + 5 * m_b + 2 * s_b))
        if has_ta and H_tri > 0 and D_tri > 0:
            hd_tri = H_tri * D_tri
            hd_b = _align256(L2 * hd_tri * 2)
            qkvg_b = _align256(L2 * 4 * hd_tri * 2)
            bias_b = _align256(L2 * H_tri * 2)
            lse_b = _align256(L2 * H_tri * 4)
            st_b = _align256(L2 * 8)
            bwd_sub = max(bwd_sub, _align256(4 * z_a + 2 * qkvg_b + 5 * hd_b + 2 * bias_b + 2 * lse_b + st_b))

        def _trans_bwd_ws(num_tokens: int, C: int, H: int, adaln: bool) -> int:
            if num_tokens == 0 or C == 0 or H == 0:
                return 0
            T = min(num_tokens, _PF_TRANS_CHUNK_TOKENS)
            ab_mult = 2 if is_swiglu else 1
            xn_b = _align256(T * C * 2)
            ab_b = _align256(T * ab_mult * H * 2)
            h_b = _align256(T * H * 2)
            st_b = _align256(T * 8)
            return _align256((9 if adaln else 2) * xn_b + 2 * ab_b + h_b + (2 if adaln else 1) * st_b)

        if has_pair_trans:
            bwd_sub = max(bwd_sub, _trans_bwd_ws(L2, C_z, pt_H, False))
        if has_single and C_s > 0:
            bwd_sub = max(bwd_sub, _trans_bwd_ws(L, C_s, st_H, has_adaln))
            if H_s > 0 and D_s > 0:
                BL = L
                hd_s = H_s * D_s
                sn_b = _align256(BL * C_s * 2)
                hd_b = _align256(BL * hd_s * 2)
                qkvg_b = _align256(BL * 4 * hd_s * 2)
                bias_b = _align256(H_s * L2 * 2)
                lse_b = _align256(BL * H_s * 4)
                st_b = _align256(BL * 8)
                z_row_b = _align256(L * C_z * 2) if (not precomp_bias and C_z > 0) else 0
                z_st_b = _align256(L * 8) if (not precomp_bias and C_z > 0) else 0
                apb_bwd = _align256(
                    (10 if has_adaln else 2) * sn_b
                    + 2 * qkvg_b
                    + 5 * hd_b
                    + (2 if precomp_bias else 3) * bias_b
                    + 2 * lse_b
                    + (2 if has_adaln else 1) * st_b
                    + 2 * z_row_b
                    + z_st_b
                )
                bwd_sub = max(bwd_sub, apb_bwd)
        bwd_scratch_bytes = _align256(bwd_fixed + bwd_sub)

    return {
        "slab_bytes": slab_bytes,
        "block_stride_bytes": block_stride_bytes,
        "fwd_scratch_bytes": fwd_scratch_bytes,
        "bwd_tape_bytes": bwd_tape_bytes,
        "bwd_scratch_bytes": bwd_scratch_bytes,
        "cublas_ws_bytes": AFM_PF_CUBLAS_WS_BYTES,
    }


def query_pairformer_sizes(
    cfg: Mapping[str, Any],
    *,
    so_path: str | Path | None = None,
    require_native: bool = False,
) -> dict[str, int]:
    """Query exact Pairformer C-ABI v2.1 buffer sizes via ``afm_pf_query_sizes``.

    Uses loaded ``libariax_formers_core`` via ``ctypes`` when available; otherwise
    falls back to the exact analytical Python mirror of ``pf_compute_layout`` and
    ``pf_bwd_plan_tape_from_cfg`` (unless ``require_native=True``).
    """
    norm_cfg = _normalize_cfg(cfg)
    core_lib = _load_core_lib(so_path)
    if core_lib is not None:
        c_cfg = _build_c_pf_config(norm_cfg)
        c_sizes = CAfmPfSizes()
        c_sizes.struct_bytes = ctypes.sizeof(CAfmPfSizes)
        rc = int(core_lib.afm_pf_query_sizes(ctypes.byref(c_cfg), ctypes.byref(c_sizes)))
        if rc == 0 and int(c_sizes.status) == 0:
            return {
                "slab_bytes": int(c_sizes.slab_bytes),
                "block_stride_bytes": int(c_sizes.block_stride_bytes),
                "fwd_scratch_bytes": int(c_sizes.fwd_scratch_bytes),
                "bwd_tape_bytes": int(c_sizes.bwd_tape_bytes),
                "bwd_scratch_bytes": int(c_sizes.bwd_scratch_bytes),
                "cublas_ws_bytes": int(c_sizes.cublas_ws_bytes),
            }
        if require_native:
            raise RuntimeError(
                f"afm_pf_query_sizes failed with rc={rc}, "
                f"status={_format_pf_status(int(c_sizes.status), arch_id=int(norm_cfg['arch_id']))} "
                f"for cfg={norm_cfg}"
            )
    elif require_native:
        raise RuntimeError(
            "Native afm_pf_query_sizes requires libariax_formers_core, which could not be loaded."
        )
    return _compute_pairformer_sizes_analytical(norm_cfg)


def _lazy_jax() -> tuple[Any, Any]:
    import jax
    import jax.numpy as jnp

    return jax, jnp


def _discover_jax_ffi_so(explicit_path: str | Path | None = None) -> Path | None:
    from ariax_formers.jax import build as _jax_build

    target_arch = _detect_target_arch_tag()
    pkg_lib_dir = Path(__file__).resolve().parent.parent / "_lib"
    cache_dir = Path(_afm_env.cache_root()) / "cuda_trunk"
    return _jax_build.resolve_jax_ffi_so(
        explicit_path,
        arch_tag=target_arch,
        pkg_lib_dir=pkg_lib_dir,
        cache_dir=cache_dir,
    )


def _has_cuda_backend(jax_mod: Any) -> bool:
    try:
        devs = jax_mod.devices()
    except Exception:
        return False
    return any(getattr(d, "platform", "") in ("gpu", "cuda") for d in devs)


def register_pairformer_ffi_capsules(
    capsules: Mapping[str, Any],
    *,
    platform: str = "CUDA",
) -> tuple[str, ...]:
    """Atomically register all explicit ``afm_jax_pf_*`` PyCapsules with ``jax.ffi``."""
    try:
        import jax.ffi  # type: ignore
    except Exception:
        return ()
    resolved_caps: list[tuple[str, Any]] = []
    for name in PAIRFORMER_FFI_TARGETS:
        cap = capsules.get(name)
        if cap is None:
            return ()
        resolved_caps.append((name, cap))
    with _REGISTER_LOCK:
        for name, cap in resolved_caps:
            jax.ffi.register_ffi_target(name, cap, platform=platform)
        names = tuple(name for name, _ in resolved_caps)
        _REGISTERED_TARGETS[platform] = names
        _REGISTERED_SOURCES[platform] = "<capsules>"
    return names


def ensure_pairformer_ffi_registered(
    so_path: str | Path | None = None,
    *,
    platform: str = "CUDA",
    require_cuda_device: bool = True,
) -> tuple[str, ...]:
    """Lazily load ``libariax_formers_jax_ffi.so`` and atomically register all 5 FFI targets.

    Returns ``()`` cleanly on CPU-only hosts, when JAX is unavailable, or when
    the native FFI shared library is absent or lacks any ``afm_jax_pf_*`` symbol.
    """
    with _REGISTER_LOCK:
        try:
            jax, _ = _lazy_jax()
            import jax.ffi  # type: ignore
        except Exception:
            return ()
        if require_cuda_device and platform.upper() in ("CUDA", "GPU") and not _has_cuda_backend(jax):
            return ()
        existing = _REGISTERED_TARGETS.get(platform)
        if so_path is None and existing and set(PAIRFORMER_FFI_TARGETS).issubset(existing):
            return existing
        resolved = _discover_jax_ffi_so(so_path)
        if resolved is None:
            return ()
        key = str(resolved.resolve())
        if (
            existing
            and _REGISTERED_SOURCES.get(platform) == key
            and set(PAIRFORMER_FFI_TARGETS).issubset(existing)
        ):
            return existing
        lib = _LOADED_LIBS.get(key)
        if lib is None:
            try:
                from ariax_formers.core import cuda_env as _cuda_env

                _cuda_env.preload_nvidia_pip_libs()
            except Exception:
                pass
            _load_core_lib()
            try:
                rtld_local = getattr(ctypes, "RTLD_LOCAL", 0)
                lib = ctypes.CDLL(key, mode=rtld_local)
            except OSError:
                return ()
            _LOADED_LIBS[key] = lib
        # Resolve ALL required symbols before registering any (atomic registration).
        resolved_caps: list[tuple[str, Any]] = []
        for sym in PAIRFORMER_FFI_TARGETS:
            fn = getattr(lib, sym, None)
            if fn is None:
                return ()
            resolved_caps.append((sym, jax.ffi.pycapsule(fn)))
        for sym, cap in resolved_caps:
            jax.ffi.register_ffi_target(sym, cap, platform=platform)
        names = tuple(sym for sym, _ in resolved_caps)
        _REGISTERED_TARGETS[platform] = names
        _REGISTERED_SOURCES[platform] = key
        return names


def _should_use_ffi(use_ffi: bool | None) -> bool:
    if use_ffi is False:
        return False
    if not _afm_env.native_trunk_enabled():
        return False
    targets = ensure_pairformer_ffi_registered(platform="CUDA")
    if len(targets) != len(PAIRFORMER_FFI_TARGETS):
        if use_ffi is True:
            raise RuntimeError(
                "Requested native CUDA Pairformer FFI, but afm_jax_pf_* targets are unavailable."
            )
        return False
    return True


# ---------------------------------------------------------------------------
# Config normalization & slab packing
# ---------------------------------------------------------------------------

def _validate_u32_override(name: str, val: Any) -> int:
    iv = int(val)
    if iv < 0 or iv > 0xFFFFFFFF:
        raise ValueError(f"{name} out of uint32 range: {iv}")
    return iv


def _normalize_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize either ``build_af3_pairformer_config`` or raw ``AfmPfConfig`` dict."""
    c_z = int(cfg.get("C_z", 128))
    c_s = int(cfg.get("C_s", 0))
    c_m = int(cfg.get("C_m", 0))
    pair_hidden = int(cfg.get("pair_trans_hidden", 0))
    single_hidden = int(cfg.get("single_trans_hidden", 0))
    msa_hidden = int(cfg.get("msa_trans_hidden", 0))
    if "trans_factor" in cfg:
        tf = int(cfg["trans_factor"])
    elif c_z > 0 and pair_hidden > 0 and pair_hidden % c_z == 0:
        tf = pair_hidden // c_z
    elif c_s > 0 and single_hidden > 0 and single_hidden % c_s == 0:
        tf = single_hidden // c_s
    elif c_m > 0 and msa_hidden > 0 and msa_hidden % c_m == 0:
        tf = msa_hidden // c_m
    else:
        tf = 4
    norm_has_offset = bool(cfg.get("norm_has_offset", False))
    norm_kind = int(cfg.get("norm_kind", AFM_PF_NORM_LN))
    eps = float(cfg.get("ln_eps_f32", cfg.get("eps_norm", 1e-5)))
    model_kind = int(cfg.get("model_kind", AFM_PF_MODEL_AF3))
    op_flags = int(cfg.get("op_flags", AFM_PF_OP_TRANS_SWIGLU))
    is_diff = model_kind == AFM_PF_MODEL_DIFFUSION
    skip_tm = bool(op_flags & AFM_PF_OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & AFM_PF_OP_SKIP_TRIATTN)
    if "C_z_mid" in cfg:
        c_z_mid = int(cfg["C_z_mid"])
    elif c_z == 0 or skip_tm or is_diff:
        c_z_mid = 0
    else:
        c_z_mid = c_z
    if "H_tri" in cfg:
        h_tri = int(cfg["H_tri"])
    elif c_z == 0 or skip_ta or is_diff:
        h_tri = 0
    else:
        h_tri = 4
    if "D_tri" in cfg:
        d_tri = int(cfg["D_tri"])
    elif c_z == 0 or skip_ta or is_diff:
        d_tri = 0
    else:
        d_tri = c_z // max(1, h_tri)
    raw_arch = cfg.get("arch_id")
    if raw_arch in (None, ""):
        arch_id = _resolve_default_arch_id()
    else:
        arch_id = int(raw_arch)
        if arch_id == 0:
            arch_id = _resolve_default_arch_id()
    raw_res = cfg.get("reserved")
    res_vals = (
        [int(raw_res[i]) for i in range(len(raw_res))]
        if raw_res is not None and not isinstance(raw_res, (str, bytes)) and hasattr(raw_res, "__len__") and hasattr(raw_res, "__getitem__")
        else []
    )

    def _res_at(idx: int) -> int:
        return res_vals[idx] if idx < len(res_vals) else 0

    raw_vram = cfg.get("vram_budget_bytes")
    if raw_vram is None:
        raw_vram = _res_at(0) | (_res_at(1) << 32)
    raw_c_s_cond = cfg.get("c_s_cond", cfg.get("C_s_cond"))
    if raw_c_s_cond is None:
        raw_c_s_cond = _res_at(2)
    raw_st_tf = cfg.get("single_trans_factor")
    if raw_st_tf is None:
        raw_st_tf = _res_at(3)
    vram_budget = int(raw_vram)
    if vram_budget < 0 or vram_budget > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"vram_budget_bytes out of uint64 range: {vram_budget}")
    return {
        "arch_id": arch_id,
        "model_kind": model_kind,
        "op_flags": op_flags,
        "num_blocks": int(cfg.get("num_blocks", cfg.get("N_blocks", 1))),
        "L": int(cfg.get("L", 0)),
        "B_samples": int(cfg.get("B_samples", 1)),
        "N_msa": int(cfg.get("N_msa", 0)),
        "C_z": c_z,
        "C_z_mid": c_z_mid,
        "C_s": c_s,
        "C_m": c_m,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "H_s": int(cfg.get("H_s", 0)) if c_s > 0 else 0,
        "D_s": int(cfg.get("D_s", 0)) if c_s > 0 else 0,
        "H_m": int(cfg.get("H_m", cfg.get("H_msa", 0))) if c_m > 0 else 0,
        "D_m": int(cfg.get("D_m", cfg.get("D_msa", 0))) if c_m > 0 else 0,
        "trans_factor": tf,
        "c_s_cond": _validate_u32_override("c_s_cond", raw_c_s_cond),
        "single_trans_factor": _validate_u32_override("single_trans_factor", raw_st_tf),
        "ln_eps_f32": eps,
        "opm_eps": float(cfg.get("opm_eps", 1e-3)),
        "attn_mask_bias": float(cfg.get("attn_mask_bias", -1e9)),
        "norm_kind": norm_kind,
        "norm_has_offset": norm_has_offset,
        "vram_budget_bytes": vram_budget,
    }


def _collect_block_weight_bytes(blocks: Sequence[Mapping[str, Any]]) -> bytes:
    """Deterministically serialize block arrays into a 256B-aligned payload."""
    chunks: list[bytes] = []

    def _visit(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, Mapping):
            for k in sorted(obj.keys()):
                _visit(obj[k])
            return
        arr = np.ascontiguousarray(np.asarray(obj))
        raw = arr.tobytes()
        chunks.append(raw)
        rem = len(raw) % AFM_PF_ALIGN
        if rem:
            chunks.append(b"\x00" * (AFM_PF_ALIGN - rem))

    for blk in blocks:
        _visit(blk)
    return b"".join(chunks)


@dataclass(frozen=True)
class PackedPairformerSlab:
    """256B-aligned packed weight slab paired with config and optional reference weights."""

    slab: Any
    cfg: dict[str, Any]
    sizes: dict[str, int]
    weights: tuple[Mapping[str, Any], ...]
    using_native_slab: bool = False


def _cuda_device_ptr(arr: Any) -> int:
    cai = getattr(arr, "__cuda_array_interface__", None)
    if isinstance(cai, Mapping) and "data" in cai and cai["data"]:
        return int(cai["data"][0])
    dev = getattr(arr, "device", None)
    if callable(dev):
        try:
            dev_obj = dev()
        except Exception:
            dev_obj = None
    else:
        dev_obj = dev
    platform = getattr(dev_obj, "platform", "") if dev_obj is not None else ""
    if platform in ("gpu", "cuda"):
        ubp = getattr(arr, "unsafe_buffer_pointer", None)
        if callable(ubp):
            return int(ubp())
    raise RuntimeError(
        "Native afm_pf_pack_block_weights requires CUDA device buffers; got non-CUDA array."
    )


def _pack_blocks_native(
    blocks: Sequence[Mapping[str, Any]],
    norm_cfg: dict[str, Any],
    *,
    core_so_path: str | Path | None = None,
    stream: int | None = None,
) -> PackedPairformerSlab:
    _reject_unsupported_jax_fp32_flags(int(norm_cfg["op_flags"]), "_pack_blocks_native")
    _validate_cfg_model_semantics(norm_cfg)
    core_lib = _load_core_lib(core_so_path)
    if core_lib is None:
        raise RuntimeError(
            "Native afm_pf_pack_block_weights slab packing requires libariax_formers_core on CUDA."
        )
    jax, jnp = _lazy_jax()
    if not _has_cuda_backend(jax):
        raise RuntimeError(
            "Native afm_pf_pack_block_weights slab packing requires a CUDA JAX backend."
        )
    c_cfg = _build_c_pf_config(norm_cfg)
    sizes = query_pairformer_sizes(norm_cfg, so_path=core_so_path, require_native=True)
    slab_arr = jnp.zeros((sizes["slab_bytes"],), dtype=jnp.uint8)
    slab_arr.block_until_ready()
    out_ptr = _cuda_device_ptr(slab_arr)
    if out_ptr == 0 or (out_ptr & (AFM_PF_ALIGN - 1)) != 0:
        raise RuntimeError(
            f"Native output slab buffer must be non-null and {AFM_PF_ALIGN}B-aligned, got {hex(out_ptr)}."
        )

    keepalive: list[Any] = [slab_arr]

    def _ptr(mapping: Mapping[str, Any] | None, key: str, dtype: Any) -> int:
        if not mapping:
            return 0
        val = mapping.get(key)
        if val is None:
            return 0
        arr_np = np.ascontiguousarray(np.asarray(val)) if not hasattr(val, "__cuda_array_interface__") and not hasattr(val, "addressable_data") else val
        dev_arr = jnp.asarray(arr_np, dtype=dtype)
        dev_arr.block_until_ready()
        keepalive.append(dev_arr)
        return _cuda_device_ptr(dev_arr)

    def _fill_trimul(dst: CAfmPfTriMulRaw, src: Mapping[str, Any] | None) -> None:
        if not src:
            return
        dst.ln_in_scale = _ptr(src, "ln_in_scale", jnp.float32)
        dst.ln_in_offset = _ptr(src, "ln_in_offset", jnp.float32)
        dst.ln_out_scale = _ptr(src, "ln_out_scale", jnp.float32)
        dst.ln_out_offset = _ptr(src, "ln_out_offset", jnp.float32)
        dst.left_p_w = _ptr(src, "left_p_w", jnp.bfloat16)
        dst.left_g_w = _ptr(src, "left_g_w", jnp.bfloat16)
        dst.right_p_w = _ptr(src, "right_p_w", jnp.bfloat16)
        dst.right_g_w = _ptr(src, "right_g_w", jnp.bfloat16)
        dst.fused_p_w = _ptr(src, "fused_p_w", jnp.bfloat16)
        dst.fused_g_w = _ptr(src, "fused_g_w", jnp.bfloat16)
        dst.left_p_b = _ptr(src, "left_p_b", jnp.float32)
        dst.left_g_b = _ptr(src, "left_g_b", jnp.float32)
        dst.right_p_b = _ptr(src, "right_p_b", jnp.float32)
        dst.right_g_b = _ptr(src, "right_g_b", jnp.float32)
        dst.out_p_b = _ptr(src, "out_p_b", jnp.float32)
        dst.out_g_b = _ptr(src, "out_g_b", jnp.float32)
        dst.out_p_w = _ptr(src, "out_p_w", jnp.bfloat16)
        dst.out_g_w = _ptr(src, "out_g_w", jnp.bfloat16)

    def _fill_triattn(dst: CAfmPfTriAttnRaw, src: Mapping[str, Any] | None) -> None:
        if not src:
            return
        dst.ln_scale = _ptr(src, "ln_scale", jnp.float32)
        dst.ln_offset = _ptr(src, "ln_offset", jnp.float32)
        dst.q_w = _ptr(src, "q_w", jnp.bfloat16)
        dst.k_w = _ptr(src, "k_w", jnp.bfloat16)
        dst.v_w = _ptr(src, "v_w", jnp.bfloat16)
        dst.g_w = _ptr(src, "g_w", jnp.bfloat16)
        dst.b_w = _ptr(src, "b_w", jnp.bfloat16)
        dst.o_w = _ptr(src, "o_w", jnp.bfloat16)
        dst.g_b = _ptr(src, "g_b", jnp.float32)
        dst.o_b = _ptr(src, "o_b", jnp.float32)

    def _fill_trans(dst: CAfmPfTransRaw, src: Mapping[str, Any] | None) -> None:
        if not src:
            return
        dst.ln_scale = _ptr(src, "ln_scale", jnp.float32)
        dst.ln_offset = _ptr(src, "ln_offset", jnp.float32)
        dst.w_a = _ptr(src, "w_a", jnp.bfloat16)
        dst.w_b = _ptr(src, "w_b", jnp.bfloat16)
        dst.w_out = _ptr(src, "w_out", jnp.bfloat16)
        dst.w_1 = _ptr(src, "w_1", jnp.bfloat16)
        dst.b_1 = _ptr(src, "b_1", jnp.float32)
        dst.w_2 = _ptr(src, "w_2", jnp.bfloat16)
        dst.b_2 = _ptr(src, "b_2", jnp.float32)
        dst.adaln_s_ln_scale = _ptr(src, "adaln_s_ln_scale", jnp.float32)
        dst.adaln_gamma_w = _ptr(src, "adaln_gamma_w", jnp.bfloat16)
        dst.adaln_gamma_b = _ptr(src, "adaln_gamma_b", jnp.float32)
        dst.adaln_beta_w = _ptr(src, "adaln_beta_w", jnp.bfloat16)
        dst.og_w = _ptr(src, "og_w", jnp.bfloat16)
        dst.og_b = _ptr(src, "og_b", jnp.float32)

    def _fill_single_apb(dst: CAfmPfSingleApbRaw, src: Mapping[str, Any] | None) -> None:
        if not src:
            return
        dst.ln_s_scale = _ptr(src, "ln_s_scale", jnp.float32)
        dst.ln_s_offset = _ptr(src, "ln_s_offset", jnp.float32)
        dst.ln_z_scale = _ptr(src, "ln_z_scale", jnp.float32)
        dst.ln_z_offset = _ptr(src, "ln_z_offset", jnp.float32)
        dst.z_proj_w = _ptr(src, "z_proj_w", jnp.bfloat16)
        dst.q_w = _ptr(src, "q_w", jnp.bfloat16)
        dst.q_b = _ptr(src, "q_b", jnp.float32)
        dst.k_w = _ptr(src, "k_w", jnp.bfloat16)
        dst.v_w = _ptr(src, "v_w", jnp.bfloat16)
        dst.g_w = _ptr(src, "g_w", jnp.bfloat16)
        dst.g_b = _ptr(src, "g_b", jnp.float32)
        dst.o_w = _ptr(src, "o_w", jnp.bfloat16)
        dst.o_b = _ptr(src, "o_b", jnp.float32)
        dst.adaln_s_ln_scale = _ptr(src, "adaln_s_ln_scale", jnp.float32)
        dst.adaln_gamma_w = _ptr(src, "adaln_gamma_w", jnp.bfloat16)
        dst.adaln_gamma_b = _ptr(src, "adaln_gamma_b", jnp.float32)
        dst.adaln_beta_w = _ptr(src, "adaln_beta_w", jnp.bfloat16)
        dst.og_w = _ptr(src, "og_w", jnp.bfloat16)
        dst.og_b = _ptr(src, "og_b", jnp.float32)

    def _fill_msa_opm(dst: CAfmPfMsaOpmRaw, src: Mapping[str, Any] | None) -> None:
        if not src:
            return
        dst.ln_scale = _ptr(src, "ln_scale", jnp.float32)
        dst.ln_offset = _ptr(src, "ln_offset", jnp.float32)
        dst.left_w = _ptr(src, "left_w", jnp.bfloat16)
        dst.right_w = _ptr(src, "right_w", jnp.bfloat16)
        dst.left_b = _ptr(src, "left_b", jnp.float32)
        dst.right_b = _ptr(src, "right_b", jnp.float32)
        dst.out_w = _ptr(src, "out_w", jnp.bfloat16)
        dst.out_b = _ptr(src, "out_b", jnp.float32)

    def _fill_msa_pwa(dst: CAfmPfMsaPwaRaw, src: Mapping[str, Any] | None) -> None:
        if not src:
            return
        dst.ln_m_scale = _ptr(src, "ln_m_scale", jnp.float32)
        dst.ln_m_offset = _ptr(src, "ln_m_offset", jnp.float32)
        dst.ln_z_scale = _ptr(src, "ln_z_scale", jnp.float32)
        dst.ln_z_offset = _ptr(src, "ln_z_offset", jnp.float32)
        dst.z_proj_w = _ptr(src, "z_proj_w", jnp.bfloat16)
        dst.v_w = _ptr(src, "v_w", jnp.bfloat16)
        dst.g_w = _ptr(src, "g_w", jnp.bfloat16)
        dst.o_w = _ptr(src, "o_w", jnp.bfloat16)
        dst.o_b = _ptr(src, "o_b", jnp.float32)

    stream_ptr = ctypes.c_void_p(0 if stream is None else int(stream))
    for blk_idx, blk in enumerate(blocks):
        args = CAfmPfPackBlockArgs()
        args.struct_bytes = ctypes.sizeof(CAfmPfPackBlockArgs)
        args._pad0 = 0
        args.cfg = c_cfg
        args.blk_idx = blk_idx
        args._pad1 = 0
        args.out_slab = out_ptr
        args.out_slab_bytes = int(sizes["slab_bytes"])
        _fill_trimul(args.tm_out, blk.get("tm_out"))
        _fill_trimul(args.tm_in, blk.get("tm_in"))
        _fill_triattn(args.ta_start, blk.get("ta_start"))
        _fill_triattn(args.ta_end, blk.get("ta_end"))
        _fill_trans(args.pair_trans, blk.get("pair_trans"))
        _fill_single_apb(args.single_apb, blk.get("single_apb"))
        _fill_trans(args.single_trans, blk.get("single_trans"))
        _fill_msa_opm(args.msa_opm, blk.get("msa_opm"))
        _fill_msa_pwa(args.msa_pwa, blk.get("msa_pwa"))
        _fill_trans(args.msa_trans, blk.get("msa_trans"))
        rc = int(core_lib.afm_pf_pack_block_weights(ctypes.byref(args), stream_ptr))
        if rc != 0:
            raise RuntimeError(
                f"afm_pf_pack_block_weights failed at block {blk_idx} with "
                f"{_format_pf_status(rc, arch_id=int(norm_cfg['arch_id']))}."
            )
    del keepalive
    return PackedPairformerSlab(
        slab=slab_arr,
        cfg=norm_cfg,
        sizes=sizes,
        weights=tuple(blocks),
        using_native_slab=True,
    )


def pack_pairformer_slab_jax(
    blocks: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    use_ffi: bool | None = None,
    use_native: bool | None = None,
    core_so_path: str | Path | None = None,
    stream: int | None = None,
) -> PackedPairformerSlab:
    """Pack per-block Pairformer/MSAModule/Diffusion weights into a 256B-aligned slab.

    When ``use_native=True`` (or ``use_ffi=True``), packs directly via
    ``afm_pf_pack_block_weights`` in ``libariax_formers_core`` on CUDA device
    buffers and sets ``using_native_slab=True``. Otherwise builds a deterministic
    Python-serialized reference slab (``using_native_slab=False``) with exact
    buffer sizes from ``query_pairformer_sizes``.
    """
    if use_ffi is not None and use_native is not None and bool(use_ffi) != bool(use_native):
        raise ValueError("Conflicting use_ffi and use_native arguments.")
    want_native = use_native if use_native is not None else use_ffi
    norm_cfg = _normalize_cfg(cfg)
    _reject_unsupported_jax_fp32_flags(int(norm_cfg["op_flags"]), "pack_pairformer_slab_jax")
    _validate_cfg_model_semantics(norm_cfg)
    if norm_cfg["num_blocks"] != len(blocks):
        norm_cfg["num_blocks"] = len(blocks)
    if len(blocks) == 0:
        raise ValueError("blocks must be non-empty")

    if want_native is True:
        return _pack_blocks_native(blocks, norm_cfg, core_so_path=core_so_path, stream=stream)
    if want_native is None and _afm_env.native_trunk_enabled():
        try:
            jax, _ = _lazy_jax()
            if _has_cuda_backend(jax) and _load_core_lib(core_so_path) is not None:
                return _pack_blocks_native(blocks, norm_cfg, core_so_path=core_so_path, stream=stream)
        except Exception:
            pass

    payload = _collect_block_weight_bytes(blocks)
    block_stride = _align256(max(256, len(payload) // len(blocks)))
    total_bytes = _align256(AFM_PF_ALIGN + len(payload))
    header = struct.pack(
        "<Q16IQ3Q",
        AFM_PF_SLAB_MAGIC,
        AFM_PF_API_VERSION,
        norm_cfg["arch_id"],
        norm_cfg["model_kind"],
        norm_cfg["num_blocks"],
        norm_cfg["C_z"],
        norm_cfg["C_z_mid"],
        norm_cfg["C_s"],
        norm_cfg["C_m"],
        norm_cfg["H_tri"],
        norm_cfg["D_tri"],
        norm_cfg["H_s"],
        norm_cfg["D_s"],
        norm_cfg["H_m"],
        norm_cfg["D_m"],
        norm_cfg["trans_factor"],
        0,  # _pad0
        norm_cfg["op_flags"],
        AFM_PF_ALIGN,  # data_offset
        block_stride,
        total_bytes,
    )
    header_padded = header + b"\x00" * (AFM_PF_ALIGN - len(header))
    raw_slab = header_padded + payload
    if len(raw_slab) < total_bytes:
        raw_slab += b"\x00" * (total_bytes - len(raw_slab))
    slab_np = np.frombuffer(raw_slab, dtype=np.uint8).copy()

    try:
        _, jnp = _lazy_jax()
        slab_arr: Any = jnp.asarray(slab_np)
    except Exception:
        slab_arr = slab_np

    sizes = query_pairformer_sizes(norm_cfg, so_path=core_so_path, require_native=False)
    return PackedPairformerSlab(
        slab=slab_arr,
        cfg=norm_cfg,
        sizes=sizes,
        weights=tuple(blocks),
        using_native_slab=False,
    )


_SLAB_LAYOUT_FIELDS: tuple[str, ...] = (
    "model_kind",
    "num_blocks",
    "C_z",
    "C_z_mid",
    "C_s",
    "C_m",
    "H_tri",
    "D_tri",
    "H_s",
    "D_s",
    "H_m",
    "D_m",
    "trans_factor",
    "c_s_cond",
    "single_trans_factor",
    "norm_kind",
    "norm_has_offset",
)
_SLAB_SIZING_FIELDS: tuple[str, ...] = (
    "L",
    "B_samples",
    "N_msa",
    "vram_budget_bytes",
    "op_flags",
    "arch_id",
)


def _effective_slab_field(cfg: Mapping[str, Any], field: str) -> Any:
    if field == "c_s_cond":
        c_s = int(cfg.get("C_s", 0))
        is_diff = int(cfg.get("model_kind", AFM_PF_MODEL_AF3)) == AFM_PF_MODEL_DIFFUSION
        return (int(cfg.get("c_s_cond", 0)) or c_s) if is_diff else c_s
    if field == "single_trans_factor":
        tf = int(cfg.get("trans_factor", 0))
        return int(cfg.get("single_trans_factor", 0)) or tf
    return cfg.get(field)


def _unpack_slab_and_cfg(
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None,
) -> tuple[Any, dict[str, Any], dict[str, int], tuple[Mapping[str, Any], ...], bool]:
    if isinstance(slab, PackedPairformerSlab):
        base_cfg = _normalize_cfg(slab.cfg)
        eff_cfg = _normalize_cfg(cfg if cfg is not None else slab.cfg)
        if cfg is not None:
            for field in _SLAB_LAYOUT_FIELDS:
                packed_val = _effective_slab_field(base_cfg, field)
                override_val = _effective_slab_field(eff_cfg, field)
                if packed_val != override_val:
                    raise ValueError(
                        f"Incompatible cfg override for PackedPairformerSlab: {field!r} "
                        f"mismatch (packed={packed_val!r}, override={override_val!r})"
                    )
            if bool(slab.using_native_slab) and base_cfg.get("arch_id") != eff_cfg.get("arch_id"):
                raise ValueError(
                    f"Incompatible cfg override for native PackedPairformerSlab: 'arch_id' "
                    f"mismatch (packed={base_cfg.get('arch_id')!r}, override={eff_cfg.get('arch_id')!r})"
                )
        sizing_changed = cfg is not None and any(
            base_cfg.get(field) != eff_cfg.get(field) for field in _SLAB_SIZING_FIELDS
        )
        cached = {} if sizing_changed else dict(slab.sizes)
        # Stash original packed sizing fields so _resolve_ffi_and_sizes compares against
        # the slab's packed config rather than an already-applied override dict.
        eff_cfg["_packed_L"] = int(base_cfg["L"])
        eff_cfg["_packed_B_samples"] = int(base_cfg["B_samples"])
        eff_cfg["_packed_N_msa"] = int(base_cfg["N_msa"])
        return slab.slab, eff_cfg, cached, slab.weights, bool(slab.using_native_slab)
    if cfg is None:
        raise ValueError("cfg is required when slab is not a PackedPairformerSlab")
    eff_cfg = _normalize_cfg(cfg)
    return slab, eff_cfg, {}, (), True


def _resolve_ffi_and_sizes(
    use_ffi: bool | None,
    using_native_slab: bool,
    eff_cfg: dict[str, Any],
    cached_sizes: dict[str, int],
    *,
    L: int,
    B_samples: int | None = None,
    N_msa: int | None = None,
) -> tuple[bool, dict[str, int]]:
    _reject_unsupported_jax_fp32_flags(int(eff_cfg["op_flags"]), "pairformer_ops_jax")
    orig_L = eff_cfg.pop("_packed_L", eff_cfg["L"])
    orig_B = eff_cfg.pop("_packed_B_samples", eff_cfg["B_samples"])
    orig_N = eff_cfg.pop("_packed_N_msa", eff_cfg["N_msa"])
    eff_cfg["L"] = int(L)
    if B_samples is not None:
        eff_cfg["B_samples"] = int(B_samples)
    if N_msa is not None:
        eff_cfg["N_msa"] = int(N_msa)

    if not using_native_slab:
        if use_ffi is True:
            raise RuntimeError(
                "Native CUDA Pairformer FFI requires a native packed slab (using_native_slab=True); "
                "refusing to dispatch a Python-serialized reference slab."
            )
        run_ffi = False
    else:
        run_ffi = _should_use_ffi(use_ffi)

    geom_changed = (
        eff_cfg["L"] != orig_L
        or eff_cfg["B_samples"] != orig_B
        or eff_cfg["N_msa"] != orig_N
    )
    if run_ffi:
        sizes = (
            query_pairformer_sizes(eff_cfg, require_native=True)
            if (geom_changed or not cached_sizes)
            else cached_sizes
        )
    elif geom_changed or not cached_sizes:
        sizes = query_pairformer_sizes(eff_cfg, require_native=False)
    else:
        sizes = cached_sizes
    return run_ffi, sizes


# ---------------------------------------------------------------------------
# Pure-JAX C-ABI v2.1 reference operators (exact parity & autodiff-ready)
# ---------------------------------------------------------------------------

def _apply_norm_jax(
    jnp: Any,
    x: Any,
    scale: Any | None,
    offset: Any | None,
    norm_kind: int,
    eps: float,
) -> Any:
    xf = x.astype(jnp.float32)
    if norm_kind == AFM_PF_NORM_IDENTITY:
        return xf
    if norm_kind == AFM_PF_NORM_RMS:
        denom = jnp.sqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
        h = xf / denom
    else:
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
        h = (xf - mean) / jnp.sqrt(var + eps)
    if scale is not None:
        h = h * scale.astype(jnp.float32)
    if offset is not None:
        h = h + offset.astype(jnp.float32)
    return h


def _linear_jax(jnp: Any, x: Any, w: Any, b: Any | None = None) -> Any:
    # C-ABI v2.1 convention: weights are [out_features, in_features] row-major.
    y = jnp.einsum("...i,oi->...o", x.astype(jnp.float32), w.astype(jnp.float32))
    if b is not None:
        y = y + b.astype(jnp.float32)
    return y


def _sigmoid_jax(jax: Any, x: Any) -> Any:
    return jax.nn.sigmoid(x)


def _silu_jax(jax: Any, x: Any) -> Any:
    return jax.nn.silu(x)


def _adaln_modulate_jax(
    jax: Any,
    jnp: Any,
    a: Any,
    s_cond: Any,
    w: Mapping[str, Any],
    eps: float,
) -> Any:
    a_norm = _apply_norm_jax(jnp, a, None, None, AFM_PF_NORM_LN, eps)
    s_norm = _apply_norm_jax(jnp, s_cond, w["adaln_s_ln_scale"], None, AFM_PF_NORM_LN, eps)
    gamma = _sigmoid_jax(jax, _linear_jax(jnp, s_norm, w["adaln_gamma_w"], w.get("adaln_gamma_b")))
    beta = _linear_jax(jnp, s_norm, w["adaln_beta_w"], None)
    return gamma * a_norm + beta


def _safe_masked_softmax(
    jax: Any,
    jnp: Any,
    logits: Any,
    attn_valid: Any,
    mask_bias: float,
) -> tuple[Any, Any]:
    """Compute masked softmax with strictly finite 0.0 outputs & grads on invalid/empty rows."""
    has_valid_key = jnp.any(attn_valid, axis=-1, keepdims=True)
    if math.isinf(mask_bias) and mask_bias < 0.0:
        l_max = jax.lax.stop_gradient(
            jnp.where(
                has_valid_key,
                jnp.max(jnp.where(attn_valid, logits, -jnp.inf), axis=-1, keepdims=True),
                0.0,
            )
        )
        exp_l = jnp.where(
            attn_valid,
            jnp.exp(jnp.where(attn_valid, logits - l_max, 0.0)),
            0.0,
        )
        denom = jnp.sum(exp_l, axis=-1, keepdims=True)
        attn = jnp.where(has_valid_key, exp_l / jnp.where(denom > 0.0, denom, 1.0), 0.0)
    else:
        fill_val = jnp.where(has_valid_key, float(mask_bias), 0.0)
        logits_safe = jnp.where(attn_valid, logits, fill_val)
        attn = jnp.where(has_valid_key, jax.nn.softmax(logits_safe, axis=-1), 0.0)
    return attn, has_valid_key


def _trimul_jax(
    jax: Any,
    jnp: Any,
    z: Any,
    pair_mask: Any,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    outgoing: bool,
) -> Any:
    op_flags = int(cfg["op_flags"])
    eps = float(cfg["ln_eps_f32"])
    nk = int(cfg["norm_kind"])
    swap_ab = (not outgoing) and bool(op_flags & AFM_PF_OP_TRIMUL_IN_SWAP_AB)
    has_bias = bool(op_flags & AFM_PF_OP_TRIMUL_HAS_BIAS)
    pm_bool = (pair_mask > 0)[..., None]
    z_safe = jnp.where(pm_bool, z, jnp.zeros((), dtype=z.dtype))
    h = _apply_norm_jax(
        jnp, z_safe, w["ln_in_scale"], w.get("ln_in_offset") if cfg["norm_has_offset"] else None, nk, eps
    )

    lp = _linear_jax(jnp, h, w["left_p_w"], w.get("left_p_b") if has_bias else None)
    lg = _sigmoid_jax(jax, _linear_jax(jnp, h, w["left_g_w"], w.get("left_g_b") if has_bias else None))
    rp = _linear_jax(jnp, h, w["right_p_w"], w.get("right_p_b") if has_bias else None)
    rg = _sigmoid_jax(jax, _linear_jax(jnp, h, w["right_g_w"], w.get("right_g_b") if has_bias else None))
    left = jnp.where(pm_bool, lp * lg, 0.0)
    right = jnp.where(pm_bool, rp * rg, 0.0)

    if outgoing:
        mid = jnp.einsum("ikc,jkc->ijc", left, right)
    else:
        a, b = (right, left) if swap_ab else (left, right)
        mid = jnp.einsum("kic,kjc->ijc", a, b)

    mid = _apply_norm_jax(
        jnp, mid, w["ln_out_scale"], w.get("ln_out_offset") if cfg["norm_has_offset"] else None, nk, eps
    )
    out = _linear_jax(jnp, mid, w["out_p_w"], w.get("out_p_b") if has_bias else None)
    gate = _sigmoid_jax(jax, _linear_jax(jnp, h, w["out_g_w"], w.get("out_g_b") if has_bias else None))
    return jnp.where(pm_bool, out * gate, 0.0)


def _resolve_pair_masks_ref(
    jnp: Any,
    op_flags: int,
    L: int,
    seq_mask: Any | None,
    pair_mask: Any | None,
) -> tuple[Any | None, Any | None, Any]:
    """Mirror C++ ``pf_resolve_pair_masks`` + build effective ``[L, L]`` validity mask."""
    all_valid = bool(op_flags & AFM_PF_OP_MASK_ALL_VALID) and (
        seq_mask is None and pair_mask is None
    )
    sep_padded = bool(op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED)
    if all_valid:
        eff_sm = None
        eff_pm = None
    elif sep_padded and seq_mask is not None:
        eff_sm = jnp.asarray(seq_mask, dtype=jnp.uint8)
        eff_pm = None
    else:
        eff_sm = None if seq_mask is None else jnp.asarray(seq_mask, dtype=jnp.uint8)
        eff_pm = None if pair_mask is None else jnp.asarray(pair_mask, dtype=jnp.uint8)

    eff_2d = jnp.ones((L, L), dtype=jnp.uint8)
    if eff_sm is not None:
        sm_b = (eff_sm > 0).astype(jnp.uint8)
        eff_2d = eff_2d * (sm_b[:, None] * sm_b[None, :])
    if eff_pm is not None:
        eff_2d = eff_2d * (eff_pm > 0).astype(jnp.uint8)
    return eff_sm, eff_pm, eff_2d


def _triattn_jax(
    jax: Any,
    jnp: Any,
    z: Any,
    pair_mask: Any,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    ending: bool,
) -> Any:
    op_flags = int(cfg["op_flags"])
    eps = float(cfg["ln_eps_f32"])
    nk = int(cfg["norm_kind"])
    H = int(cfg["H_tri"])
    D = int(cfg["D_tri"])
    mask_bias = float(cfg["attn_mask_bias"])
    has_bias = bool(op_flags & AFM_PF_OP_TRIATTN_HAS_BIAS)
    no_tr = ending and bool(op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE)

    z_work = jnp.swapaxes(z, 0, 1) if ending else z
    pm_work = jnp.swapaxes(pair_mask, 0, 1) if ending else pair_mask
    L = z_work.shape[0]

    h = _apply_norm_jax(
        jnp, z_work, w["ln_scale"], w.get("ln_offset") if cfg["norm_has_offset"] else None, nk, eps
    )
    q = _linear_jax(jnp, h, w["q_w"]).reshape(L, L, H, D)
    k = _linear_jax(jnp, h, w["k_w"]).reshape(L, L, H, D)
    v = _linear_jax(jnp, h, w["v_w"]).reshape(L, L, H, D)
    g = _sigmoid_jax(jax, _linear_jax(jnp, h, w["g_w"], w.get("g_b") if has_bias else None)).reshape(L, L, H, D)
    b = _linear_jax(jnp, h, w["b_w"])  # [L, L, H]
    # z_work is already transposed when ending=True, so use (2, 1, 0) ONLY for ending && no_tr.
    b_heads = jnp.transpose(b, (2, 1, 0)) if no_tr else jnp.transpose(b, (2, 0, 1))

    # logits[i, h, j, k] = dot(q[i, j, h], k[i, k, h]) / sqrt(D) + b[h, j, k] + mask
    scale = 1.0 / math.sqrt(float(D))
    if L > 128:
        max_chunk_bytes = 64 * 1024 * 1024
        bytes_per_row = max(1, H * L * L * 4)
        raw_chunk = max(1, min(32, max_chunk_bytes // bytes_per_row))
        chunk_i = next((c for c in (32, 16, 8, 4, 2, 1) if c <= raw_chunk and L % c == 0), 1)
        n_chunks = L // chunk_i

        def _row_chunk(_carry: Any, item: tuple[Any, Any, Any, Any, Any]) -> tuple[None, Any]:
            qc, kc, vc, gc, pmc = item
            logits_c = jnp.einsum("ijhd,ikhd->ihjk", qc, kc) * scale
            logits_c = logits_c + b_heads[None, :, :, :]
            km_c = (pmc > 0).astype(jnp.float32)[:, None, None, :]
            logits_c = logits_c + (1.0 - km_c) * mask_bias
            attn_c = jax.nn.softmax(logits_c, axis=-1)
            ctx_c = jnp.einsum("ihjk,ikhd->ijhd", attn_c, vc) * gc
            return None, ctx_c

        _, ctx_chunks = jax.lax.scan(
            jax.checkpoint(_row_chunk),
            None,
            (
                q.reshape(n_chunks, chunk_i, L, H, D),
                k.reshape(n_chunks, chunk_i, L, H, D),
                v.reshape(n_chunks, chunk_i, L, H, D),
                g.reshape(n_chunks, chunk_i, L, H, D),
                pm_work.reshape(n_chunks, chunk_i, L),
            ),
        )
        ctx = ctx_chunks.reshape(L, L, H, D)
    else:
        logits = jnp.einsum("ijhd,ikhd->ihjk", q, k) * scale
        logits = logits + b_heads[None, :, :, :]
        key_mask = (pm_work > 0).astype(jnp.float32)[:, None, None, :]
        logits = logits + (1.0 - key_mask) * mask_bias
        attn = jax.nn.softmax(logits, axis=-1)
        ctx = jnp.einsum("ihjk,ikhd->ijhd", attn, v) * g
    out = _linear_jax(jnp, ctx.reshape(L, L, H * D), w["o_w"], w.get("o_b") if has_bias else None)
    return jnp.swapaxes(out, 0, 1) if ending else out


def _transition_jax(
    jax: Any,
    jnp: Any,
    x: Any,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    s_cond: Any | None = None,
) -> Any:
    op_flags = int(cfg["op_flags"])
    eps = float(cfg["ln_eps_f32"])
    nk = int(cfg["norm_kind"])
    is_swiglu = bool(op_flags & AFM_PF_OP_TRANS_SWIGLU)
    has_adaln = s_cond is not None and bool(op_flags & AFM_PF_OP_SINGLE_ADALN)

    if has_adaln:
        h = _adaln_modulate_jax(jax, jnp, x, s_cond, w, eps)
    else:
        h = _apply_norm_jax(
            jnp, x, w["ln_scale"], w.get("ln_offset") if cfg["norm_has_offset"] else None, nk, eps
        )
    if is_swiglu:
        a = _linear_jax(jnp, h, w["w_a"])
        b = _linear_jax(jnp, h, w["w_b"])
        out = _linear_jax(jnp, _silu_jax(jax, a) * b, w["w_out"])
    else:
        mid = jax.nn.relu(_linear_jax(jnp, h, w["w_1"], w.get("b_1")))
        out = _linear_jax(jnp, mid, w["w_2"], w.get("b_2"))
    if has_adaln:
        og = _sigmoid_jax(jax, _linear_jax(jnp, s_cond, w["og_w"], w.get("og_b")))
        out = out * og
    return out


def _single_apb_jax(
    jax: Any,
    jnp: Any,
    s: Any,
    z: Any | None,
    pair_bias_in: Any | None,
    seq_mask: Any,
    pair_mask: Any,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    s_cond: Any | None = None,
) -> Any:
    op_flags = int(cfg["op_flags"])
    eps = float(cfg["ln_eps_f32"])
    nk = int(cfg["norm_kind"])
    H = int(cfg["H_s"])
    D = int(cfg["D_s"])
    mask_bias = float(cfg["attn_mask_bias"])
    has_adaln = s_cond is not None and bool(op_flags & AFM_PF_OP_SINGLE_ADALN)
    has_q_bias = bool(op_flags & AFM_PF_OP_SINGLE_Q_BIAS)
    has_go_bias = bool(op_flags & AFM_PF_OP_SINGLE_GO_BIAS)
    precomp = bool(op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS)

    batched = s.ndim == 3
    s_b = s if batched else s[None, :, :]
    sc_b = (s_cond if s_cond.ndim == 3 else s_cond[None, :, :]) if s_cond is not None else None
    B, L, _ = s_b.shape

    has_attn_mask = (seq_mask is not None) or (pair_mask is not None)
    if has_attn_mask:
        attn_valid = jnp.ones((1, 1, L, L), dtype=jnp.bool_)
        if seq_mask is not None:
            sm_b = seq_mask > 0
            attn_valid = attn_valid & sm_b[None, None, :, None] & sm_b[None, None, None, :]
        if pair_mask is not None:
            attn_valid = attn_valid & (pair_mask[None, None, :, :] > 0)
    else:
        attn_valid = None

    if seq_mask is not None:
        sm_3d = seq_mask[None, :, None] > 0
        s_safe = jnp.where(sm_3d, s_b, jnp.zeros((), dtype=s_b.dtype))
        sc_safe = (
            jnp.where(sm_3d, sc_b, jnp.zeros((), dtype=sc_b.dtype))
            if sc_b is not None
            else None
        )
    else:
        sm_3d = None
        s_safe = s_b
        sc_safe = sc_b

    if has_adaln:
        assert sc_safe is not None
        h = _adaln_modulate_jax(jax, jnp, s_safe, sc_safe, w, eps)
    else:
        h = _apply_norm_jax(
            jnp, s_safe, w["ln_s_scale"], w.get("ln_s_offset") if cfg["norm_has_offset"] else None, nk, eps
        )

    if precomp:
        if pair_bias_in is None:
            raise ValueError("pair_bias_in required when AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS is set")
        bias = pair_bias_in.astype(jnp.float32)  # [H, L, L] or [B, H, L, L]
        if bias.ndim == 3:
            bias = bias[None, :, :, :]
        if attn_valid is not None:
            bias = jnp.where(attn_valid, bias, 0.0)
    else:
        if z is None:
            raise ValueError("z required when AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS is cleared")
        if z.ndim == 4:
            z_safe = (
                jnp.where(attn_valid[:, 0, :, :, None], z, jnp.zeros((), dtype=z.dtype))
                if attn_valid is not None
                else z
            )
            zn = _apply_norm_jax(
                jnp, z_safe, w["ln_z_scale"], w.get("ln_z_offset") if cfg["norm_has_offset"] else None, nk, eps
            )
            bias = jnp.transpose(_linear_jax(jnp, zn, w["z_proj_w"]), (0, 3, 1, 2))  # [B, H, L, L]
        else:
            z_safe = (
                jnp.where(attn_valid[0, 0, :, :, None], z, jnp.zeros((), dtype=z.dtype))
                if attn_valid is not None
                else z
            )
            zn = _apply_norm_jax(
                jnp, z_safe, w["ln_z_scale"], w.get("ln_z_offset") if cfg["norm_has_offset"] else None, nk, eps
            )
            bias = jnp.transpose(_linear_jax(jnp, zn, w["z_proj_w"]), (2, 0, 1))[None, :, :, :]  # [1, H, L, L]
        if attn_valid is not None:
            bias = jnp.where(attn_valid, bias, 0.0)

    q = _linear_jax(jnp, h, w["q_w"], w.get("q_b") if has_q_bias else None).reshape(B, L, H, D)
    k = _linear_jax(jnp, h, w["k_w"]).reshape(B, L, H, D)
    v = _linear_jax(jnp, h, w["v_w"]).reshape(B, L, H, D)
    g = _sigmoid_jax(jax, _linear_jax(jnp, h, w["g_w"], w.get("g_b") if has_go_bias else None)).reshape(B, L, H, D)
    if sm_3d is not None:
        sm_4d = sm_3d[:, :, :, None]
        q = jnp.where(sm_4d, q, 0.0)
        k = jnp.where(sm_4d, k, 0.0)
        v = jnp.where(sm_4d, v, 0.0)
        g = jnp.where(sm_4d, g, 0.0)

    logits = jnp.einsum("bihd,bjhd->bhij", q, k) * (1.0 / math.sqrt(float(D)))
    logits = logits + bias
    if attn_valid is not None:
        attn, row_valid = _safe_masked_softmax(jax, jnp, logits, attn_valid, mask_bias)
        row_valid_q = row_valid[0, 0, :, 0]
        row_valid_3d = row_valid_q[None, :, None]
        row_valid_4d = row_valid_q[None, :, None, None]
    else:
        attn = jax.nn.softmax(logits, axis=-1)
        row_valid_3d = None
        row_valid_4d = None
    ctx = jnp.einsum("bhij,bjhd->bihd", attn, v) * g
    if row_valid_4d is not None:
        ctx = jnp.where(row_valid_4d, ctx, 0.0)
    out = _linear_jax(jnp, ctx.reshape(B, L, H * D), w["o_w"], w.get("o_b") if has_go_bias else None)
    if has_adaln:
        assert sc_safe is not None
        og = _sigmoid_jax(jax, _linear_jax(jnp, sc_safe, w["og_w"], w.get("og_b")))
        out = out * og
    if row_valid_3d is not None:
        out = jnp.where(row_valid_3d, out, 0.0)
    elif sm_3d is not None:
        out = jnp.where(sm_3d, out, 0.0)
    return out if batched else out[0]


def _opm_jax(
    jnp: Any,
    m: Any,
    msa_mask: Any,
    seq_weights: Any | None,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    seq_mask: Any | None = None,
) -> Any:
    op_flags = int(cfg["op_flags"])
    eps = float(cfg["ln_eps_f32"])
    opm_eps = float(cfg.get("opm_eps", 1e-3))
    nk = int(cfg["norm_kind"])
    bias_after_mean = bool(op_flags & AFM_PF_OP_OPM_BIAS_AFTER_MEAN)
    has_lr_bias = bool(op_flags & AFM_PF_OP_OPM_HAS_LR_BIAS)
    has_out_bias = bool(op_flags & AFM_PF_OP_OPM_HAS_OUT_BIAS)

    jax_mod, _ = _lazy_jax()
    m_valid = (
        jnp.ones((m.shape[0], m.shape[1]), dtype=jnp.bool_)
        if msa_mask is None
        else (msa_mask > 0)
    )
    if seq_mask is not None:
        m_valid = m_valid & jax_mod.lax.broadcast_in_dim(seq_mask > 0, m_valid.shape, (1,))
    if seq_weights is not None:
        sw_f32 = seq_weights.astype(jnp.float32)
        sw_pos = jnp.isfinite(sw_f32) & (sw_f32 > 0.0)
        sw_safe = jnp.where(sw_pos, sw_f32, 0.0)
        # Double-where keeps sqrt gradient finite (0.0) when seq_weights <= 0 or NaN.
        sw_sqrt = jnp.where(sw_pos, jnp.sqrt(jnp.where(sw_pos, sw_f32, 1.0)), 0.0)
        m_valid = m_valid & jax_mod.lax.broadcast_in_dim(sw_pos, m_valid.shape, (0,))
    else:
        sw_safe = None
        sw_sqrt = None

    m_valid_3d = jax_mod.lax.broadcast_in_dim(m_valid, m.shape, (0, 1))
    m_safe = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
    h = _apply_norm_jax(
        jnp, m_safe, w["ln_scale"], w.get("ln_offset") if cfg["norm_has_offset"] else None, nk, eps
    )
    mm_bin = m_valid.astype(jnp.float32)
    left = _linear_jax(jnp, h, w["left_w"], w.get("left_b") if has_lr_bias else None)
    right = _linear_jax(jnp, h, w["right_w"], w.get("right_b") if has_lr_bias else None)
    if sw_safe is not None and sw_sqrt is not None:
        # Explicit einsum avoids degenerate 1-dim broadcasts that trigger SIGILL
        # inside libtpu 0.0.48.1 RemoveBroadcastReshapeOneDim.
        left = jnp.einsum("s,slc->slc", sw_sqrt, left)
        left = jnp.einsum("sl,slc->slc", mm_bin, left)
        right = jnp.einsum("s,slc->slc", sw_sqrt, right)
        right = jnp.einsum("sl,slc->slc", mm_bin, right)
        mm_denom = jnp.einsum("s,sl->sl", sw_safe, mm_bin)
    else:
        left = jnp.einsum("sl,slc->slc", mm_bin, left)
        right = jnp.einsum("sl,slc->slc", mm_bin, right)
        mm_denom = mm_bin
    denom = opm_eps + jnp.einsum("si,sj->ij", mm_denom, mm_bin)
    inv_denom = jnp.reciprocal(denom)
    outer = jnp.einsum("sia,sjb->ijab", left, right)
    c_opm = outer.shape[-1]
    outer_flat = outer.reshape(m.shape[1], m.shape[1], c_opm * c_opm)
    out_b = w.get("out_b") if has_out_bias else None
    if bias_after_mean:
        return _linear_jax(
            jnp, jnp.einsum("ijc,ij->ijc", outer_flat, inv_denom), w["out_w"], out_b
        )
    return jnp.einsum("ijc,ij->ijc", _linear_jax(jnp, outer_flat, w["out_w"], out_b), inv_denom)


def _msa_pwa_jax(
    jax: Any,
    jnp: Any,
    m: Any,
    z: Any,
    seq_mask: Any | None,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    pair_mask: Any | None = None,
    msa_mask: Any | None = None,
) -> Any:
    eps = float(cfg["ln_eps_f32"])
    nk = int(cfg["norm_kind"])
    H = int(cfg["H_m"])
    D = int(cfg["D_m"])
    mask_bias = float(cfg["attn_mask_bias"])
    N_msa, L, _ = m.shape

    col_mask = jnp.any(msa_mask > 0, axis=0) if msa_mask is not None else None
    has_attn_mask = (seq_mask is not None) or (pair_mask is not None) or (col_mask is not None)
    if has_attn_mask:
        attn_valid = jnp.ones((1, L, L), dtype=jnp.bool_)
        if seq_mask is not None:
            sm_b = seq_mask > 0
            attn_valid = attn_valid & sm_b[None, :, None] & sm_b[None, None, :]
        if col_mask is not None:
            attn_valid = attn_valid & col_mask[None, :, None] & col_mask[None, None, :]
        if pair_mask is not None:
            attn_valid = attn_valid & (pair_mask[None, :, :] > 0)
        z_safe = jnp.where(attn_valid[0, :, :, None], z, jnp.zeros((), dtype=z.dtype))
    else:
        attn_valid = None
        z_safe = z

    has_m_mask = (msa_mask is not None) or (seq_mask is not None)
    if has_m_mask:
        m_valid = jnp.ones((N_msa, L), dtype=jnp.bool_)
        if msa_mask is not None:
            m_valid = m_valid & (msa_mask > 0)
        if seq_mask is not None:
            m_valid = m_valid & (seq_mask[None, :] > 0)
        m_valid_3d = m_valid[:, :, None]
        m_safe = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
    else:
        m_valid_3d = None
        m_safe = m

    mn = _apply_norm_jax(
        jnp, m_safe, w["ln_m_scale"], w.get("ln_m_offset") if cfg["norm_has_offset"] else None, nk, eps
    )
    zn = _apply_norm_jax(
        jnp, z_safe, w["ln_z_scale"], w.get("ln_z_offset") if cfg["norm_has_offset"] else None, nk, eps
    )
    b = jnp.transpose(_linear_jax(jnp, zn, w["z_proj_w"]), (2, 0, 1))  # [H, L, L]
    if attn_valid is not None:
        b = jnp.where(attn_valid, b, 0.0)
        attn, row_valid = _safe_masked_softmax(jax, jnp, b, attn_valid, mask_bias)  # [H, L, L]
        row_valid_q = row_valid[0, :, 0]
        row_valid_3d = row_valid_q[None, :, None]
        row_valid_4d = row_valid_q[None, :, None, None]
    else:
        attn = jax.nn.softmax(b, axis=-1)  # [H, L, L]
        row_valid_3d = None
        row_valid_4d = None
    v = _linear_jax(jnp, mn, w["v_w"])
    g = _sigmoid_jax(jax, _linear_jax(jnp, mn, w["g_w"], w.get("g_b")))
    if m_valid_3d is not None:
        v = jnp.where(m_valid_3d, v, 0.0)
        g = jnp.where(m_valid_3d, g, 0.0)
    ctx = jnp.einsum("hij,sjhd->sihd", attn, v.reshape(N_msa, L, H, D)) * g.reshape(N_msa, L, H, D)
    if row_valid_4d is not None:
        ctx = jnp.where(row_valid_4d, ctx, 0.0)
    out = _linear_jax(jnp, ctx.reshape(N_msa, L, H * D), w["o_w"], w.get("o_b"))
    if m_valid_3d is not None and row_valid_3d is not None:
        out = jnp.where(m_valid_3d & row_valid_3d, out, 0.0)
    elif m_valid_3d is not None:
        out = jnp.where(m_valid_3d, out, 0.0)
    elif row_valid_3d is not None:
        out = jnp.where(row_valid_3d, out, 0.0)
    return out


def _pairformer_ref_body(
    jax: Any,
    jnp: Any,
    s_in: Any | None,
    z_in: Any,
    weights: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    seq_mask: Any | None,
    pair_mask: Any | None,
) -> tuple[Any | None, Any]:
    op_flags = int(cfg["op_flags"])
    skip_tm = bool(op_flags & AFM_PF_OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & AFM_PF_OP_SKIP_TRIATTN)
    has_single = s_in is not None and bool(op_flags & AFM_PF_OP_SINGLE_APB)
    orig_dtype = z_in.dtype
    L = int(z_in.shape[0])
    eff_sm, eff_pm, eff_2d = _resolve_pair_masks_ref(jnp, op_flags, L, seq_mask, pair_mask)

    z = z_in.astype(jnp.float32)
    s = s_in.astype(jnp.float32) if has_single else None
    for bw in weights:
        if not skip_tm:
            z = z + _trimul_jax(jax, jnp, z, eff_2d, bw["tm_out"], cfg, outgoing=True)
            z = z + _trimul_jax(jax, jnp, z, eff_2d, bw["tm_in"], cfg, outgoing=False)
        if not skip_ta:
            z = z + _triattn_jax(jax, jnp, z, eff_2d, bw["ta_start"], cfg, ending=False)
            z = z + _triattn_jax(jax, jnp, z, eff_2d, bw["ta_end"], cfg, ending=True)
        z = z + _transition_jax(jax, jnp, z, bw["pair_trans"], cfg)
        if has_single and s is not None:
            s = s + _single_apb_jax(jax, jnp, s, z, None, eff_sm, eff_pm, bw["single_apb"], cfg)
            s = s + _transition_jax(jax, jnp, s, bw["single_trans"], cfg)

    z_out = z.astype(orig_dtype)
    s_out = s.astype(s_in.dtype) if (has_single and s is not None and s_in is not None) else None
    return s_out, z_out


# ---------------------------------------------------------------------------
# Public JAX API (with @jax.custom_vjp on pairformer_fwd_jax)
# ---------------------------------------------------------------------------

def pairformer_fwd_jax(
    s_in: Any | None,
    z_in: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    save_for_bwd: bool = False,
    use_ffi: bool | None = None,
) -> tuple[Any | None, Any]:
    """Run Pairformer stack forward with ``@jax.custom_vjp`` backward support.

    Uses ``afm_jax_pf_pairformer_fwd`` / ``afm_jax_pf_pairformer_bwd`` when CUDA
    FFI is registered AND ``slab`` is a native packed slab; otherwise executes
    the exact pure-JAX reference path.
    """
    jax, jnp = _lazy_jax()
    slab_arr, eff_cfg, cached_sizes, weights, using_native_slab = _unpack_slab_and_cfg(slab, cfg)
    L = int(z_in.shape[0])
    has_single = s_in is not None and bool(eff_cfg["op_flags"] & AFM_PF_OP_SINGLE_APB)
    run_ffi, sizes = _resolve_ffi_and_sizes(use_ffi, using_native_slab, eff_cfg, cached_sizes, L=L)

    if run_ffi:
        import jax.ffi  # type: ignore

        empty_u8 = jnp.empty((0,), dtype=jnp.uint8)
        sm_ffi = empty_u8 if seq_mask is None else jnp.asarray(seq_mask, dtype=jnp.uint8)
        pm_ffi = empty_u8 if pair_mask is None else jnp.asarray(pair_mask, dtype=jnp.uint8)
        op_lo, op_hi = _split_u64(eff_cfg["op_flags"])
        vb_lo, vb_hi = _split_u64(eff_cfg["vram_budget_bytes"])
        s_buf = s_in if has_single else jnp.zeros((0,), dtype=jnp.bfloat16)
        s_type = jax.ShapeDtypeStruct(s_buf.shape, s_buf.dtype)
        z_type = jax.ShapeDtypeStruct(z_in.shape, z_in.dtype)
        bwd_tape_bytes = int(sizes["bwd_tape_bytes"])
        if save_for_bwd and bwd_tape_bytes <= 0:
            raise RuntimeError("save_for_bwd=True requested for a configuration with bwd_tape_bytes == 0.")
        tape_bytes = bwd_tape_bytes if save_for_bwd else 0
        scratch_bytes = int(sizes["fwd_scratch_bytes"])
        bwd_scratch_bytes = int(sizes["bwd_scratch_bytes"])
        ws_bytes = int(sizes["cublas_ws_bytes"])
        common_attrs = dict(
            arch_id=_i32(eff_cfg["arch_id"]),
            model_kind=_i32(eff_cfg["model_kind"]),
            op_flags_lo=op_lo,
            op_flags_hi=op_hi,
            num_blocks=_i32(eff_cfg["num_blocks"]),
            c_z_mid=_i32(eff_cfg["C_z_mid"]),
            h_tri=_i32(eff_cfg["H_tri"]),
            d_tri=_i32(eff_cfg["D_tri"]),
            h_s=_i32(eff_cfg["H_s"]) if has_single else np.int32(0),
            d_s=_i32(eff_cfg["D_s"]) if has_single else np.int32(0),
            trans_factor=_i32(eff_cfg["trans_factor"]),
            ln_eps_f32=_f32(eff_cfg["ln_eps_f32"]),
            norm_kind=_i32(eff_cfg["norm_kind"]),
            norm_has_offset=_i32(bool(eff_cfg["norm_has_offset"])),
            vram_budget_lo=vb_lo,
            vram_budget_hi=vb_hi,
        )

        @jax.custom_vjp
        def _ffi_pairformer(s_arg: Any, z_arg: Any) -> tuple[Any, Any]:
            s_out, z_out, _tape, _sc, _ws = jax.ffi.ffi_call(
                "afm_jax_pf_pairformer_fwd",
                (
                    s_type,
                    z_type,
                    jax.ShapeDtypeStruct((tape_bytes,), jnp.uint8),
                    jax.ShapeDtypeStruct((scratch_bytes,), jnp.uint8),
                    jax.ShapeDtypeStruct((ws_bytes,), jnp.uint8),
                ),
            )(s_arg, z_arg, sm_ffi, pm_ffi, slab_arr, save_for_bwd=_i32(bool(save_for_bwd)), **common_attrs)
            return s_out, z_out

        def _ffi_fwd(s_arg: Any, z_arg: Any) -> tuple[tuple[Any, Any], Any]:
            if bwd_tape_bytes <= 0:
                raise RuntimeError("Native Pairformer backward is unsupported for this configuration.")
            s_out, z_out, tape, _sc, _ws = jax.ffi.ffi_call(
                "afm_jax_pf_pairformer_fwd",
                (
                    s_type,
                    z_type,
                    jax.ShapeDtypeStruct((bwd_tape_bytes,), jnp.uint8),
                    jax.ShapeDtypeStruct((scratch_bytes,), jnp.uint8),
                    jax.ShapeDtypeStruct((ws_bytes,), jnp.uint8),
                ),
            )(s_arg, z_arg, sm_ffi, pm_ffi, slab_arr, save_for_bwd=np.int32(1), **common_attrs)
            return (s_out, z_out), tape

        def _ffi_bwd(tape: Any, g: tuple[Any, Any]) -> tuple[Any, Any]:
            ds_out, dz_out = g
            ds_in, dz_in, _sc, _ws = jax.ffi.ffi_call(
                "afm_jax_pf_pairformer_bwd",
                (
                    s_type,
                    z_type,
                    jax.ShapeDtypeStruct((bwd_scratch_bytes,), jnp.uint8),
                    jax.ShapeDtypeStruct((ws_bytes,), jnp.uint8),
                ),
            )(ds_out, dz_out, sm_ffi, pm_ffi, slab_arr, tape, **common_attrs)
            return ds_in, dz_in

        _ffi_pairformer.defvjp(_ffi_fwd, _ffi_bwd)
        s_res, z_res = _ffi_pairformer(s_buf, z_in)
        return (s_res if has_single else None), z_res

    if not weights:
        raise ValueError("Pure-JAX reference fallback requires PackedPairformerSlab with weights")

    def _ref_pair_only(z_arg: Any) -> Any:
        _, z_o = _pairformer_ref_body(jax, jnp, None, z_arg, weights, eff_cfg, seq_mask, pair_mask)
        return z_o

    def _ref_full(s_arg: Any, z_arg: Any) -> tuple[Any, Any]:
        s_o, z_o = _pairformer_ref_body(jax, jnp, s_arg, z_arg, weights, eff_cfg, seq_mask, pair_mask)
        assert s_o is not None
        return s_o, z_o

    if not has_single:
        @jax.custom_vjp
        def _pair_fn(z_arg: Any) -> Any:
            return _ref_pair_only(z_arg)

        def _pair_fwd(z_arg: Any) -> tuple[Any, Any]:
            return _ref_pair_only(z_arg), z_arg

        def _pair_bwd(z_saved: Any, dz_out: Any) -> tuple[Any]:
            _, vjp_fn = jax.vjp(_ref_pair_only, z_saved)
            (dz_in,) = vjp_fn(dz_out)
            return (dz_in,)

        _pair_fn.defvjp(_pair_fwd, _pair_bwd)
        return None, _pair_fn(z_in)

    @jax.custom_vjp
    def _full_fn(s_arg: Any, z_arg: Any) -> tuple[Any, Any]:
        return _ref_full(s_arg, z_arg)

    def _full_fwd(s_arg: Any, z_arg: Any) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
        return _ref_full(s_arg, z_arg), (s_arg, z_arg)

    def _full_bwd(res: tuple[Any, Any], g: tuple[Any, Any]) -> tuple[Any, Any]:
        s_saved, z_saved = res
        _, vjp_fn = jax.vjp(_ref_full, s_saved, z_saved)
        ds_in, dz_in = vjp_fn(g)
        return ds_in, dz_in

    _full_fn.defvjp(_full_fwd, _full_bwd)
    return _full_fn(s_in, z_in)


def pair_only_fwd_jax(
    z_in: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    use_ffi: bool | None = None,
) -> Any:
    """Run pair-only Pairformer stack forward via ``afm_jax_pf_pair_only_fwd`` or pure JAX."""
    jax, jnp = _lazy_jax()
    slab_arr, eff_cfg, cached_sizes, weights, using_native_slab = _unpack_slab_and_cfg(slab, cfg)
    eff_cfg["op_flags"] = int(eff_cfg["op_flags"]) & ~AFM_PF_OP_SINGLE_APB
    L = int(z_in.shape[0])
    run_ffi, sizes = _resolve_ffi_and_sizes(use_ffi, using_native_slab, eff_cfg, cached_sizes, L=L)
    if run_ffi:
        import jax.ffi  # type: ignore

        empty_u8 = jnp.empty((0,), dtype=jnp.uint8)
        sm_ffi = empty_u8 if seq_mask is None else jnp.asarray(seq_mask, dtype=jnp.uint8)
        pm_ffi = empty_u8 if pair_mask is None else jnp.asarray(pair_mask, dtype=jnp.uint8)
        op_lo, op_hi = _split_u64(eff_cfg["op_flags"])
        scratch_bytes = int(sizes["fwd_scratch_bytes"])
        ws_bytes = int(sizes["cublas_ws_bytes"])
        z_out, _sc, _ws = jax.ffi.ffi_call(
            "afm_jax_pf_pair_only_fwd",
            (
                jax.ShapeDtypeStruct(z_in.shape, z_in.dtype),
                jax.ShapeDtypeStruct((scratch_bytes,), jnp.uint8),
                jax.ShapeDtypeStruct((ws_bytes,), jnp.uint8),
            ),
        )(
            z_in, sm_ffi, pm_ffi, slab_arr,
            arch_id=_i32(eff_cfg["arch_id"]),
            model_kind=_i32(eff_cfg["model_kind"]),
            op_flags_lo=op_lo,
            op_flags_hi=op_hi,
            num_blocks=_i32(eff_cfg["num_blocks"]),
            c_z_mid=_i32(eff_cfg["C_z_mid"]),
            h_tri=_i32(eff_cfg["H_tri"]),
            d_tri=_i32(eff_cfg["D_tri"]),
            trans_factor=_i32(eff_cfg["trans_factor"]),
            ln_eps_f32=_f32(eff_cfg["ln_eps_f32"]),
            norm_kind=_i32(eff_cfg["norm_kind"]),
            norm_has_offset=_i32(bool(eff_cfg["norm_has_offset"])),
        )
        return z_out
    if not weights:
        raise ValueError("Pure-JAX reference fallback requires PackedPairformerSlab with weights")
    _, z_out = _pairformer_ref_body(jax, jnp, None, z_in, weights, eff_cfg, seq_mask, pair_mask)
    return z_out


def msa_module_fwd_jax(
    m_in: Any,
    z_in: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    seq_mask: Any | None = None,
    msa_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_weights: Any | None = None,
    return_m: bool = True,
    use_ffi: bool | None = None,
) -> tuple[Any | None, Any]:
    """Run AlphaFold 3 / Boltz-2 ``MsaModule`` forward via ``afm_jax_pf_msa_module_fwd`` or pure JAX."""
    jax, jnp = _lazy_jax()
    slab_arr, eff_cfg, cached_sizes, weights, using_native_slab = _unpack_slab_and_cfg(slab, cfg)
    N_msa, L, _ = m_in.shape
    run_ffi, sizes = _resolve_ffi_and_sizes(
        use_ffi, using_native_slab, eff_cfg, cached_sizes, L=int(L), N_msa=int(N_msa)
    )

    if run_ffi:
        import jax.ffi  # type: ignore

        empty_u8 = jnp.empty((0,), dtype=jnp.uint8)
        sm_ffi = empty_u8 if seq_mask is None else jnp.asarray(seq_mask, dtype=jnp.uint8)
        mm_ffi = empty_u8 if msa_mask is None else jnp.asarray(msa_mask, dtype=jnp.uint8)
        pm_ffi = empty_u8 if pair_mask is None else jnp.asarray(pair_mask, dtype=jnp.uint8)
        sw_ffi = (
            jnp.empty((0,), dtype=jnp.float32)
            if seq_weights is None
            else jnp.asarray(seq_weights, dtype=jnp.float32)
        )
        op_lo, op_hi = _split_u64(eff_cfg["op_flags"])
        m_out_type = (
            jax.ShapeDtypeStruct(m_in.shape, m_in.dtype)
            if return_m
            else jax.ShapeDtypeStruct((0,), m_in.dtype)
        )
        scratch_bytes = int(sizes["fwd_scratch_bytes"])
        ws_bytes = int(sizes["cublas_ws_bytes"])
        m_out, z_out, _sc, _ws = jax.ffi.ffi_call(
            "afm_jax_pf_msa_module_fwd",
            (
                m_out_type,
                jax.ShapeDtypeStruct(z_in.shape, z_in.dtype),
                jax.ShapeDtypeStruct((scratch_bytes,), jnp.uint8),
                jax.ShapeDtypeStruct((ws_bytes,), jnp.uint8),
            ),
        )(
            m_in, z_in, sm_ffi, mm_ffi, pm_ffi, sw_ffi, slab_arr,
            arch_id=_i32(eff_cfg["arch_id"]),
            model_kind=_i32(eff_cfg["model_kind"]),
            op_flags_lo=op_lo,
            op_flags_hi=op_hi,
            num_blocks=_i32(eff_cfg["num_blocks"]),
            c_z_mid=_i32(eff_cfg["C_z_mid"]),
            h_tri=_i32(eff_cfg["H_tri"]),
            d_tri=_i32(eff_cfg["D_tri"]),
            h_m=_i32(eff_cfg["H_m"]),
            d_m=_i32(eff_cfg["D_m"]),
            trans_factor=_i32(eff_cfg["trans_factor"]),
            ln_eps_f32=_f32(eff_cfg["ln_eps_f32"]),
            norm_kind=_i32(eff_cfg["norm_kind"]),
            norm_has_offset=_i32(bool(eff_cfg["norm_has_offset"])),
        )
        return (m_out if return_m else None), z_out

    if not weights:
        raise ValueError("Pure-JAX reference fallback requires PackedPairformerSlab with weights")
    op_flags = int(eff_cfg["op_flags"])
    skip_last_m = bool(op_flags & AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE)
    opm_after_pwa = bool(op_flags & AFM_PF_OP_MSA_OPM_AFTER_PWA)
    skip_tm = bool(op_flags & AFM_PF_OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & AFM_PF_OP_SKIP_TRIATTN)
    eff_sm, eff_pm, eff_2d = _resolve_pair_masks_ref(jnp, op_flags, int(L), seq_mask, pair_mask)
    mm_eff = None if msa_mask is None else jnp.asarray(msa_mask, dtype=jnp.uint8)
    sw_eff = None if seq_weights is None else jnp.asarray(seq_weights, dtype=jnp.float32)

    m = m_in.astype(jnp.float32)
    z = z_in.astype(jnp.float32)
    has_m_mask = (mm_eff is not None) or (eff_sm is not None)
    if has_m_mask:
        m_valid = jnp.ones((int(N_msa), int(L)), dtype=jnp.bool_)
        if mm_eff is not None:
            m_valid = m_valid & (mm_eff > 0)
        if eff_sm is not None:
            m_valid = m_valid & (eff_sm[None, :] > 0)
        m_valid_3d: Any | None = m_valid[:, :, None]
        m = jnp.where(m_valid_3d, m, 0.0)
    else:
        m_valid_3d = None
    has_z_mask = (eff_sm is not None) or (eff_pm is not None)
    eff_2d_3d = (eff_2d > 0)[:, :, None] if has_z_mask else None
    if eff_2d_3d is not None:
        z = jnp.where(eff_2d_3d, z, 0.0)

    n_blk = len(weights)
    for idx, bw in enumerate(weights):
        update_m = not (skip_last_m and idx == n_blk - 1)
        if opm_after_pwa:
            # Boltz-2 / BoltzGen ordering: PWA -> MSATrans -> OPM -> PairStack.
            if update_m:
                if m_valid_3d is not None:
                    m = jnp.where(m_valid_3d, m, 0.0)
                if eff_2d_3d is not None:
                    z = jnp.where(eff_2d_3d, z, 0.0)
                m = m + _msa_pwa_jax(jax, jnp, m, z, eff_sm, bw["msa_pwa"], eff_cfg, pair_mask=eff_pm, msa_mask=mm_eff)
                if m_valid_3d is not None:
                    m = jnp.where(m_valid_3d, m, 0.0)
                m_tr = _transition_jax(jax, jnp, m, bw["msa_trans"], eff_cfg)
                m = m + (jnp.where(m_valid_3d, m_tr, 0.0) if m_valid_3d is not None else m_tr)
            if m_valid_3d is not None:
                m = jnp.where(m_valid_3d, m, 0.0)
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, 0.0)
            z = z + _opm_jax(jnp, m, mm_eff, sw_eff, bw["msa_opm"], eff_cfg, seq_mask=eff_sm)
        else:
            # AF3 / Protenix / OF3 ordering: OPM -> PWA -> MSATrans -> PairStack.
            if m_valid_3d is not None:
                m = jnp.where(m_valid_3d, m, 0.0)
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, 0.0)
            z = z + _opm_jax(jnp, m, mm_eff, sw_eff, bw["msa_opm"], eff_cfg, seq_mask=eff_sm)
            if update_m:
                if eff_2d_3d is not None:
                    z = jnp.where(eff_2d_3d, z, 0.0)
                m = m + _msa_pwa_jax(jax, jnp, m, z, eff_sm, bw["msa_pwa"], eff_cfg, pair_mask=eff_pm, msa_mask=mm_eff)
                if m_valid_3d is not None:
                    m = jnp.where(m_valid_3d, m, 0.0)
                m_tr = _transition_jax(jax, jnp, m, bw["msa_trans"], eff_cfg)
                m = m + (jnp.where(m_valid_3d, m_tr, 0.0) if m_valid_3d is not None else m_tr)
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, 0.0)
        if not skip_tm:
            z = z + _trimul_jax(jax, jnp, z, eff_2d, bw["tm_out"], eff_cfg, outgoing=True)
            z = z + _trimul_jax(jax, jnp, z, eff_2d, bw["tm_in"], eff_cfg, outgoing=False)
        if not skip_ta:
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, 0.0)
            z = z + _triattn_jax(jax, jnp, z, eff_2d, bw["ta_start"], eff_cfg, ending=False)
            z = z + _triattn_jax(jax, jnp, z, eff_2d, bw["ta_end"], eff_cfg, ending=True)
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, 0.0)
        z = z + _transition_jax(jax, jnp, z, bw["pair_trans"], eff_cfg)
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, 0.0)
    return (m.astype(m_in.dtype) if return_m else None), z.astype(z_in.dtype)


def diff_transformer_fwd_jax(
    a_in: Any,
    s_cond: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    z_in: Any | None = None,
    pair_bias_in: Any | None = None,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    use_ffi: bool | None = None,
) -> Any:
    """Run batched ``DiffusionTransformer`` forward via FFI or pure JAX."""
    jax, jnp = _lazy_jax()
    slab_arr, eff_cfg, cached_sizes, weights, using_native_slab = _unpack_slab_and_cfg(slab, cfg)
    B, L, _Cs = a_in.shape
    run_ffi, sizes = _resolve_ffi_and_sizes(
        use_ffi, using_native_slab, eff_cfg, cached_sizes, L=int(L), B_samples=int(B)
    )

    if run_ffi:
        import jax.ffi  # type: ignore

        empty_u8 = jnp.empty((0,), dtype=jnp.uint8)
        sm_ffi = empty_u8 if seq_mask is None else jnp.asarray(seq_mask, dtype=jnp.uint8)
        pm_ffi = empty_u8 if pair_mask is None else jnp.asarray(pair_mask, dtype=jnp.uint8)
        z_buf = jnp.empty((0,), dtype=a_in.dtype) if z_in is None else z_in
        bias_buf = jnp.empty((0,), dtype=a_in.dtype) if pair_bias_in is None else pair_bias_in
        op_lo, op_hi = _split_u64(eff_cfg["op_flags"])
        scratch_bytes = int(sizes["fwd_scratch_bytes"])
        ws_bytes = int(sizes["cublas_ws_bytes"])
        a_out, _sc, _ws = jax.ffi.ffi_call(
            "afm_jax_pf_diff_transformer_fwd",
            (
                jax.ShapeDtypeStruct(a_in.shape, a_in.dtype),
                jax.ShapeDtypeStruct((scratch_bytes,), jnp.uint8),
                jax.ShapeDtypeStruct((ws_bytes,), jnp.uint8),
            ),
        )(
            a_in, s_cond, z_buf, bias_buf, sm_ffi, pm_ffi, slab_arr,
            arch_id=_i32(eff_cfg["arch_id"]),
            model_kind=_i32(eff_cfg["model_kind"]),
            op_flags_lo=op_lo,
            op_flags_hi=op_hi,
            num_blocks=_i32(eff_cfg["num_blocks"]),
            h_s=_i32(eff_cfg["H_s"]),
            d_s=_i32(eff_cfg["D_s"]),
            trans_factor=_i32(eff_cfg["trans_factor"]),
            ln_eps_f32=_f32(eff_cfg["ln_eps_f32"]),
            norm_kind=_i32(eff_cfg["norm_kind"]),
            norm_has_offset=_i32(bool(eff_cfg["norm_has_offset"])),
        )
        return a_out

    if not weights:
        raise ValueError("Pure-JAX reference fallback requires PackedPairformerSlab with weights")
    op_flags = int(eff_cfg["op_flags"])
    per_blk_bias = bool(op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS)
    eff_sm, eff_pm, _ = _resolve_pair_masks_ref(jnp, op_flags, int(L), seq_mask, pair_mask)
    a = a_in.astype(jnp.float32)
    sc = s_cond.astype(jnp.float32)
    if eff_sm is not None:
        sm_3d = eff_sm[None, :, None] > 0
        a = jnp.where(sm_3d, a, 0.0)
        sc = jnp.where(sm_3d, sc, 0.0)
    else:
        sm_3d = None
    for idx, bw in enumerate(weights):
        blk_bias = None
        if pair_bias_in is not None:
            blk_bias = pair_bias_in[idx] if per_blk_bias else pair_bias_in
        a = a + _single_apb_jax(
            jax, jnp, a, z_in, blk_bias, eff_sm, eff_pm, bw["single_apb"], eff_cfg, s_cond=sc
        )
        if sm_3d is not None:
            a = jnp.where(sm_3d, a, 0.0)
        tr_delta = _transition_jax(jax, jnp, a, bw["single_trans"], eff_cfg, s_cond=sc)
        a = a + (jnp.where(sm_3d, tr_delta, 0.0) if sm_3d is not None else tr_delta)
    return a.astype(a_in.dtype)


# ---------------------------------------------------------------------------
# Backend adapter matching plugins/alphafold3.py (_AF3_FFI_BACKEND)
# ---------------------------------------------------------------------------

def _normalize_haiku_leaf_weight(obj: Any) -> Any:
    """Convert Haiku-style ``{"w": [in, out], "b": ...}`` dicts to C-ABI row-major arrays."""
    if isinstance(obj, Mapping) and "w" in obj and len(obj) <= 2:
        w = obj["w"]
        if hasattr(w, "ndim") and int(w.ndim) == 2:
            return w.T
        arr = np.asarray(w)
        return arr.T if arr.ndim == 2 else arr
    return obj


def _extract_af3_blocks_and_cfg(
    cname: str,
    inst: Any,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> tuple[Sequence[Mapping[str, Any]], dict[str, Any]] | None:
    blocks = kwargs.get("_afm_blocks")
    cfg = kwargs.get("_afm_cfg")

    # Explicit kwargs (weights / params) MUST take precedence over stale attributes on inst.
    if blocks is None or cfg is None:
        for src in (kwargs.get("weights"), kwargs.get("params")):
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
        for src in (
            getattr(inst, "weights", None),
            getattr(inst, "params", None),
            getattr(inst, "_params", None),
        ):
            if isinstance(src, Mapping):
                if blocks is None and "blocks" in src:
                    blocks = src["blocks"]
                if cfg is None and "cfg" in src:
                    cfg = src["cfg"]
            if blocks is not None and cfg is not None:
                break

    if blocks is None or not isinstance(blocks, Sequence) or len(blocks) == 0:
        return None
    if not isinstance(cfg, Mapping):
        return None

    norm_blocks: list[dict[str, Any]] = []
    for blk in blocks:
        if not isinstance(blk, Mapping):
            return None
        nb: dict[str, Any] = {}
        for sub_name, sub_map in blk.items():
            if not isinstance(sub_map, Mapping):
                nb[sub_name] = sub_map
                continue
            nb[sub_name] = {k: _normalize_haiku_leaf_weight(v) for k, v in sub_map.items()}
        norm_blocks.append(nb)

    eff_cfg = dict(cfg)
    eff_cfg.setdefault("num_blocks", len(norm_blocks))
    if cname in ("PairformerStack", "PairformerIteration") and len(args) >= 2 and hasattr(args[1], "shape"):
        if len(args[1].shape) == 3:
            eff_cfg.setdefault("L", int(args[1].shape[0]))
            eff_cfg.setdefault("C_z", int(args[1].shape[2]))
    elif cname == "MsaModule" and len(args) >= 2 and hasattr(args[0], "shape") and hasattr(args[1], "shape"):
        if len(args[0].shape) == 3:
            eff_cfg.setdefault("N_msa", int(args[0].shape[0]))
            eff_cfg.setdefault("L", int(args[0].shape[1]))
            eff_cfg.setdefault("C_m", int(args[0].shape[2]))
        if len(args[1].shape) == 3:
            eff_cfg.setdefault("C_z", int(args[1].shape[2]))
    elif cname == "DiffusionTransformer" and len(args) >= 2 and hasattr(args[0], "shape"):
        if len(args[0].shape) == 3:
            eff_cfg.setdefault("B_samples", int(args[0].shape[0]))
            eff_cfg.setdefault("L", int(args[0].shape[1]))
            eff_cfg.setdefault("C_s", int(args[0].shape[2]))
    return norm_blocks, eff_cfg


def _is_ndarray_or_base_writeable(obj: Any) -> bool:
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        flags = getattr(cur, "flags", None)
        if flags is not None and bool(getattr(flags, "writeable", False)):
            return True
        cur = getattr(cur, "base", None)
    return False


def _af3_leaf_fingerprint(obj: Any) -> object:
    if isinstance(obj, Mapping):
        return (
            "dict",
            tuple(sorted((str(k), _af3_leaf_fingerprint(v)) for k, v in obj.items())),
        )
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, tuple(_af3_leaf_fingerprint(v) for v in obj))
    if isinstance(obj, np.ndarray):
        if _is_ndarray_or_base_writeable(obj):
            contig = np.ascontiguousarray(obj)
            digest = hashlib.blake2b(memoryview(contig).cast("B"), digest_size=16).digest()
            return ("np_mut", obj.shape, str(obj.dtype), digest)
        return ("np_ro", id(obj), obj.shape, str(obj.dtype))
    flags = getattr(obj, "flags", None)
    if flags is not None and _is_ndarray_or_base_writeable(obj):
        try:
            raw = obj.tobytes()
            digest = hashlib.blake2b(raw, digest_size=16).digest()
            return ("mut", tuple(getattr(obj, "shape", ())), str(getattr(obj, "dtype", "")), digest)
        except Exception:
            return ("mut_uncacheable", object())
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        # Immutable array (e.g. JAX Array): track identity + shape + dtype.
        return ("arr", id(obj), tuple(obj.shape), str(obj.dtype))
    if isinstance(obj, (int, float, bool, str, bytes, type(None))):
        return (type(obj).__name__, obj)
    return ("obj", id(obj))


def _af3_slab_fingerprint(
    blocks: Sequence[Mapping[str, Any]],
    eff_cfg: Mapping[str, Any],
    *,
    use_native: bool | None,
    core_so_path: str | Path | None,
) -> object:
    return (
        _af3_leaf_fingerprint(eff_cfg),
        _af3_leaf_fingerprint(blocks),
        use_native,
        str(core_so_path) if core_so_path is not None else None,
    )


def build_af3_packed_slab(
    cname: str,
    inst: Any,
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
    *,
    use_native: bool | None = None,
    core_so_path: str | Path | None = None,
) -> PackedPairformerSlab | None:
    """Return cached slab for *inst*, rebuilding if explicit weights/config or mutable leaves changed."""
    kw = kwargs or {}
    has_explicit_src = any(
        kw.get(k) is not None for k in ("_afm_blocks", "_afm_cfg", "weights", "params")
    )
    extracted = _extract_af3_blocks_and_cfg(cname, inst, args, kw)
    if extracted is None:
        if has_explicit_src:
            return None
        slab = getattr(inst, "_afm_packed_slab", None)
        if slab is not None:
            return slab
        try:
            cached = _AF3_SLAB_CACHE.get(inst)
        except TypeError:
            cached = None
        if cached is None:
            return None
        return cached[1] if isinstance(cached, tuple) and len(cached) == 2 else cached

    blocks, eff_cfg = extracted
    fp = _af3_slab_fingerprint(blocks, eff_cfg, use_native=use_native, core_so_path=core_so_path)

    # Check cache only when fingerprint matches (mutable NumPy arrays are content-hashed).
    inst_slab = getattr(inst, "_afm_packed_slab", None)
    inst_fp = getattr(inst, "_afm_packed_slab_fp", None)
    if inst_slab is not None and inst_fp == fp:
        return inst_slab
    try:
        cached = _AF3_SLAB_CACHE.get(inst)
    except TypeError:
        cached = None
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == fp:
        return cached[1]

    slab = pack_pairformer_slab_jax(
        blocks, eff_cfg, use_native=use_native, core_so_path=core_so_path
    )
    if not has_explicit_src:
        try:
            setattr(inst, "_afm_packed_slab", slab)
            setattr(inst, "_afm_packed_slab_fp", fp)
        except (AttributeError, TypeError):
            pass
        try:
            _AF3_SLAB_CACHE[inst] = (fp, slab)  # type: ignore[assignment]
        except TypeError:
            pass
    return slab


def af3_ffi_backend(cname: str, inst: Any, *args: Any, **kwargs: Any) -> Any:
    """Drop-in callable matching ``plugins.alphafold3._AF3_FFI_BACKEND``.

    Returns ``None`` (fail-open) whenever *cname* or extractable/pre-packed slab
    weights are absent so upstream AlphaFold 3 modules safely execute unmodified.
    """
    if cname not in ("PairformerStack", "PairformerIteration", "MsaModule", "DiffusionTransformer"):
        return None
    use_ffi = kwargs.get("use_ffi")
    slab = build_af3_packed_slab(
        cname, inst, args, kwargs, use_native=(True if use_ffi is True else (False if use_ffi is False else None))
    )
    if slab is None:
        return None
    seq_mask = kwargs.get("seq_mask")
    pair_mask = kwargs.get("pair_mask")
    if cname in ("PairformerStack", "PairformerIteration"):
        if len(args) >= 2:
            return pairformer_fwd_jax(
                args[0], args[1], slab, seq_mask=seq_mask, pair_mask=pair_mask, use_ffi=use_ffi
            )
        return None
    if cname == "MsaModule":
        if len(args) >= 2:
            return msa_module_fwd_jax(
                args[0],
                args[1],
                slab,
                seq_mask=seq_mask,
                msa_mask=kwargs.get("msa_mask"),
                pair_mask=pair_mask,
                seq_weights=kwargs.get("seq_weights"),
                use_ffi=use_ffi,
            )
        return None
    if cname == "DiffusionTransformer":
        if len(args) >= 2:
            return diff_transformer_fwd_jax(
                args[0],
                args[1],
                slab,
                z_in=kwargs.get("z_in"),
                pair_bias_in=kwargs.get("pair_bias_in"),
                seq_mask=seq_mask,
                pair_mask=pair_mask,
                use_ffi=use_ffi,
            )
        return None
    return None


__all__ = [
    "AFM_PF_ALIGN",
    "AFM_PF_API_VERSION",
    "AFM_PF_CUBLAS_WS_BYTES",
    "AFM_PF_MODEL_AF3",
    "AFM_PF_MODEL_BOLTZ2",
    "AFM_PF_MODEL_DIFFUSION",
    "AFM_PF_NORM_IDENTITY",
    "AFM_PF_NORM_LN",
    "AFM_PF_NORM_RMS",
    "AFM_PF_OP_BWD_DET_ZERO_ATOMIC",
    "AFM_PF_OP_COMP_HBM_STORAGE",
    "AFM_PF_OP_FAST_FP8_F16",
    "AFM_PF_OP_FAST_MXFP8",
    "AFM_PF_OP_MASK_ALL_VALID",
    "AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL",
    "AFM_PF_OP_MASK_SEPARABLE_PADDED",
    "AFM_PF_OP_MSA_OPM_AFTER_PWA",
    "AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE",
    "AFM_PF_OP_OPM_BIAS_AFTER_MEAN",
    "AFM_PF_OP_OPM_HAS_LR_BIAS",
    "AFM_PF_OP_OPM_HAS_OUT_BIAS",
    "AFM_PF_OP_SINGLE_ADALN",
    "AFM_PF_OP_SINGLE_APB",
    "AFM_PF_OP_SINGLE_GO_BIAS",
    "AFM_PF_OP_SINGLE_PER_BLOCK_BIAS",
    "AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS",
    "AFM_PF_OP_SINGLE_Q_BIAS",
    "AFM_PF_OP_SKIP_TRIATTN",
    "AFM_PF_OP_SKIP_TRIMUL",
    "AFM_PF_OP_TRANS_SWIGLU",
    "AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE",
    "AFM_PF_OP_TRIATTN_HAS_BIAS",
    "AFM_PF_OP_TRIMUL_HAS_BIAS",
    "AFM_PF_OP_TRIMUL_IN_SWAP_AB",
    "AFM_PF_SLAB_MAGIC",
    "CAfmPfConfig",
    "CAfmPfMsaOpmRaw",
    "CAfmPfMsaPwaRaw",
    "CAfmPfNormDesc",
    "CAfmPfPackBlockArgs",
    "CAfmPfSingleApbRaw",
    "CAfmPfSizes",
    "CAfmPfTransRaw",
    "CAfmPfTriAttnRaw",
    "CAfmPfTriMulRaw",
    "PAIRFORMER_FFI_TARGETS",
    "PackedPairformerSlab",
    "af3_ffi_backend",
    "build_af3_packed_slab",
    "diff_transformer_fwd_jax",
    "ensure_pairformer_ffi_registered",
    "msa_module_fwd_jax",
    "pack_pairformer_slab_jax",
    "pair_only_fwd_jax",
    "pairformer_fwd_jax",
    "query_pairformer_sizes",
    "register_pairformer_ffi_capsules",
]
