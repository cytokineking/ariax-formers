# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2

"""Centralized, shape-dependent Metal kernel dispatch policy and telemetry.

Pure standard-library module (no JAX or Metal imports) so dispatch routing,
env overrides, capability decoding, and active-kernel counters remain cheap,
testable on CPU, and safe to import before PJRT initialization.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
import threading
from typing import Any

from ariax_formers.core import env as _afm_env

# FBC MetalJAX capability bitmask flags (bits 0..47, Waves M1-M11).
# Matches `metaljax_fbc_kernels_abi()` (uint32, bits 0..31) and
# `metaljax_fbc_kernels_abi_v2()` (uint64, bits 0..47) in
# `cytokineking/metaljax` `plugin-native/metal/metal_client.cc` and
# `plugin-native/runtime/m{6,7,8,9,10}_hooks.h`.
CAP_PORTABLE = 0x01                       # bit 0: portable Apple Silicon kernels (threefry, haiku_ln, tri_mul, clear_cache)
CAP_NAX_BIT = 0x02                        # bit 1: Metal 4 / M5 NAX Flash Triangle Attention
CAP_R2_PORTABLE = 0x04                    # bit 2: Round 2 portable kernels (tri_mul_pg4)
CAP_R2_QKVG_BIT = 0x08                    # bit 3: Round 2 Metal 4 NAX kernels (flash_tri_attn_qkvg + D=16)
CAP_FLASH_BASE_BIT = 0x10                 # bit 4: Flash Attention v2 ABI (L[B,H,N,2] float2 normalizer, bf16 dBpart)
CAP_SIMDGROUP_BIT = 0x20                  # bit 5: Portable Apple7+ (M1-M5) simdgroup_matrix Flash Triangle Attention
CAP_O2_DBIAS_BIT = 0x40                   # bit 6: fbc6 deterministic O(N^2) FP32 dBslab Flash backward
CAP_NATIVE_BATCHED_FFI_BIT = 0x80         # bit 7: fbc7 native T-batched FFI lowering
CAP_SUPER_KERNELS_BIT = 0x100             # bit 8: fbc7 super-kernels (TriMul-PG4-LN, NAX PairTransition, pack4 QKVG bwd)
CAP_WAVE5_KERNELS_BIT = 0x200             # bit 9: fbc7.2 fused Evoformer post-op kernels
CAP_RESERVED_BIT10 = 0x400                # bit 10: reserved / skipped (legacy fbc7.2.2)
CAP_FBC8_DROP_RES_ADD_LN = 0x800          # bit 11: fbc8 fused drop_res_add_ln & gate_drop_res_add_ln (M2-1a)
CAP_FBC8_TRI_MUL_V2 = 0x1000              # bit 12: fbc8 TriMul v2 (fused PG4 + TriMul + LN + nosave) (M2-2)
CAP_FBC8_PAIR_TRANS_ADDRES = 0x2000       # bit 13: fbc8 fused PairTransition + residual add (M2-1b)
CAP_FBC9_NATIVE_TRUNK = 0x4000            # bit 14: fbc9 native Metal Evoformer trunk T0 spike (M3-0)
CAP_FBC10_EVO_TRUNK_GRAD = 0x8000         # bit 15: fbc10 differentiable native Metal Evoformer trunk (M3-1/M3-2)
CAP_FBC10_FLASH_IPA = 0x10000             # bit 16: fbc10 native Metal Flash IPA (M3-3)
CAP_FBC10_FLASH_KV_ONLY = 0x20000         # bit 17: fbc10 KV-only Flash TriAttn & fused QKV+gate bwd (M3-4)
CAP_FBC11_GOVERNOR_TRUNK = 0x40000        # bit 18: fbc11 governor-aware trunk, compact masks, T4 pruning (M4-1/M4-2)
CAP_FBC11_TRIMUL_OUT_POST = 0x80000       # bit 19: fbc11 B7_lin & fused TriMul out/gate+post-op fwd/bwd (M4-3)
CAP_FBC11_FLASH_IPA_FUSED_LN = 0x100000   # bit 20: fbc11 raw-BF16 fused pair_layer_norm Flash-IPA (M4-4)
CAP_FBC12_TRIATTN_OUT_POST = 0x200000     # bit 21: fbc12 fused NAX TriAttn out-proj + post-op (M5-3)
CAP_FBC12_IPA_PAIR_LN_BIAS = 0x400000     # bit 22: fbc12 fused IEEE-FP32 pair LN + attention_2d bias (M5-4)

# Wave M6 (bits 23..26, m6_hooks.h)
CAP_M6_T25_YT_TAPE = 1 << 23              # 0x800000 (M6-1, kCapT25YtTape)
CAP_M6_TRIMUL_V3_STATIC = 1 << 24         # 0x1000000 (M6-2, kCapTriMulV3Static)
CAP_M6_TRIATTN_MW = 1 << 25               # 0x2000000 (M6-3, kCapTriAttnMW)
CAP_M6_MSA_S2_FUSED = 1 << 26             # 0x4000000 (M6-6, kCapMsaS2Fused)

# Wave M7 32-bit (bits 27..31, m7_hooks.h)
CAP_M7_MONOMER_EPILOGUE = 1 << 27         # 0x8000000 (M7-1, kCapM7MonomerEpilogue)
CAP_M7_NREAL_COMPACT = 1 << 28            # 0x10000000 (M7-2, kCapM7NRealCompact)
# Unavailable stub on fbc8/fbc9: M7StructModuleAvailable() returns false.
CAP_M7_STRUCT_MODULE = 1 << 29            # 0x20000000 (M7-3a, kCapM7StructModule)
CAP_M7_TEMPLATE_STACK = 1 << 30           # 0x40000000 (M7-3b, kCapM7TemplateStack)
CAP_ABI_V2_EXT = 1 << 31                  # 0x80000000 (abi_v2 64-bit export present, kCapAbiV2Ext)

# Wave M7 64-bit abi_v2 (bits 32..33, m7_hooks.h)
# Off when unset on fbc8/fbc9: M7DirectEncoderAvailable() returns false.
CAP_M7_DIRECT_ARENA = 1 << 32             # 0x100000000 (M7-4, kCapM7DirectArena)
CAP_M7_LOWERCACHE = 1 << 33               # 0x200000000 (M7-4, kCapM7LowerCache)

# Wave M8 64-bit abi_v2 (bits 34..37, m8_hooks.h)
CAP_M8_POOL_RNG = 1 << 34                 # 0x400000000 (M8-1, kCapM8PoolRng)
CAP_M8_TRIATTN_V2 = 1 << 35               # 0x800000000 (M8-2, kCapM8TriAttnV2)
CAP_M8_TRIMUL_POST_V3 = 1 << 36           # 0x1000000000 (M8-3, kCapM8TriMulPostV3)
CAP_M8_PREP_TAPE = 1 << 37                # 0x2000000000 (M8-4, kCapM8PrepTape)

# Wave M9 64-bit abi_v2 (bits 38..41, m9_hooks.h)
CAP_M9_UNIVERSAL_GOV = 1 << 38            # 0x4000000000 (M9-1, kCapM9UniversalGov)
CAP_M9_TRIATTN_STRIDED_DKV_SRAM = 1 << 39 # 0x8000000000 (M9-2, kCapM9TriAttnStridedAndDkvSram)
CAP_M9_PAIR_TRANS_MPP_V2 = 1 << 40        # 0x10000000000 (M9-3, kCapM9PairTransMppV2)
CAP_M9_COMPACT_TPL_BUDGET = 1 << 41       # 0x20000000000 (M9-4, kCapM9CompactAndTplBudget)

# Wave M10 64-bit abi_v2 (bits 42..46, m10_hooks.h)
CAP_M10_TRIATTN_BWD_MPP = 1 << 42         # 0x40000000000 (M10-1, kCapM10TriAttnBwdMpp)
CAP_M10_KV_COOP_EXACT_MPP = 1 << 43       # 0x80000000000 (M10-2, kCapM10KvCoopExactMpp)
CAP_M10_TRIMUL_SLC_MPP = 1 << 44          # 0x100000000000 (M10-3, kCapM10TriMulSlcMpp)
CAP_M10_POSTOPS_V4_MPP = 1 << 45          # 0x200000000000 (M10-4, kCapM10PostOpsV4Mpp)
CAP_M10_DESYNC_SLIM_TAPE = 1 << 46        # 0x400000000000 (M10-5, kCapM10DeSyncAndSlimTape)

# Wave M11 64-bit abi_v2 (bit 47, metal_client.cc)
CAP_M11_WAVE = 1 << 47                    # 0x800000000000 (kCapM11Wave: S=2 OPM, Tpl C=64/D=16, P1 hardening)

# Composite capability masks and live M5 Max reference masks.
CAP_NAX_FLASH = CAP_FLASH_BASE_BIT | CAP_NAX_BIT  # 0x12
CAP_R2_NAX = CAP_FLASH_BASE_BIT | CAP_R2_QKVG_BIT | CAP_NAX_BIT  # 0x1a
CAP_SIMDGROUP_FLASH = CAP_FLASH_BASE_BIT | CAP_SIMDGROUP_BIT  # 0x30
CAP_R2_SIMDGROUP_FLASH = (
    CAP_FLASH_BASE_BIT | CAP_SIMDGROUP_BIT | CAP_R2_QKVG_BIT
)  # 0x38

CAPS_LEGACY_FBC7_MASK = 0x3FF
CAPS_M9_TO_M11_MASK = (
    CAP_M9_UNIVERSAL_GOV
    | CAP_M9_TRIATTN_STRIDED_DKV_SRAM
    | CAP_M9_PAIR_TRANS_MPP_V2
    | CAP_M9_COMPACT_TPL_BUDGET
    | CAP_M10_TRIATTN_BWD_MPP
    | CAP_M10_KV_COOP_EXACT_MPP
    | CAP_M10_TRIMUL_SLC_MPP
    | CAP_M10_POSTOPS_V4_MPP
    | CAP_M10_DESYNC_SLIM_TAPE
    | CAP_M11_WAVE
)
CAPS_FBC8_V1_EXPECTED_MASK = 0xDFFFFBFF
CAPS_FBC8_V2_EXPECTED_MASK = 0xFFFEDFFFFBFF

# Canonical 48-bit capability specification table:
# (bit, const_name, decode_key, cpp_symbol, wave, status_note)
CAP_BIT_SPECS: tuple[tuple[int, str, str, str, str, str], ...] = (
    (0, "CAP_PORTABLE", "portable", "bit0_portable", "M1", "active"),
    (1, "CAP_NAX_BIT", "nax_bit", "bit1_nax", "M1", "active"),
    (2, "CAP_R2_PORTABLE", "r2_portable", "bit2_r2_portable", "M1", "active"),
    (3, "CAP_R2_QKVG_BIT", "r2_qkvg_bit", "bit3_r2_qkvg", "M1", "active"),
    (4, "CAP_FLASH_BASE_BIT", "flash_base_bit", "bit4_flash_v2_abi", "M1", "active"),
    (5, "CAP_SIMDGROUP_BIT", "simdgroup_bit", "bit5_simdgroup_flash", "M1", "active"),
    (6, "CAP_O2_DBIAS_BIT", "o2_dbias", "kCapFbc6On2Dbias", "M1", "active"),
    (7, "CAP_NATIVE_BATCHED_FFI_BIT", "native_batched_ffi", "kCapFbc7NativeBatchedFfi", "M1", "active"),
    (8, "CAP_SUPER_KERNELS_BIT", "super_kernels", "kCapFbc7SuperKernels", "M1", "active"),
    (9, "CAP_WAVE5_KERNELS_BIT", "wave5_kernels", "kCapFbc72EvoPostOp", "M1", "active"),
    (10, "CAP_RESERVED_BIT10", "reserved_bit10", "reserved_legacy_fbc7_2_2", "M1", "reserved_skipped"),
    (11, "CAP_FBC8_DROP_RES_ADD_LN", "drop_res_add_ln", "kCapFbc8DropResAddLn", "M2", "active"),
    (12, "CAP_FBC8_TRI_MUL_V2", "tri_mul_v2", "kCapFbc8TriMulV2", "M2", "active"),
    (13, "CAP_FBC8_PAIR_TRANS_ADDRES", "pair_trans_addres", "kCapFbc8PairTransAddRes", "M2", "active"),
    (14, "CAP_FBC9_NATIVE_TRUNK", "native_trunk_t0", "kCapFbc9NativeTrunk", "M3", "active"),
    (15, "CAP_FBC10_EVO_TRUNK_GRAD", "evo_trunk_grad", "kCapFbc10EvoTrunkGrad", "M3", "active"),
    (16, "CAP_FBC10_FLASH_IPA", "flash_ipa", "kCapFbc10FlashIpa", "M3", "active"),
    (17, "CAP_FBC10_FLASH_KV_ONLY", "flash_kv_only", "kCapFbc10FlashKvOnly", "M3", "active"),
    (18, "CAP_FBC11_GOVERNOR_TRUNK", "governor_trunk", "kCapFbc11GovernorTrunk", "M4", "active"),
    (19, "CAP_FBC11_TRIMUL_OUT_POST", "trimul_out_post", "kCapFbc11TriMulOutPost", "M4", "active"),
    (20, "CAP_FBC11_FLASH_IPA_FUSED_LN", "flash_ipa_fused_ln", "kCapFbc11FlashIpaFusedLn", "M4", "active"),
    (21, "CAP_FBC12_TRIATTN_OUT_POST", "triattn_out_post", "kCapFbc12TriAttnOutPost", "M5", "active"),
    (22, "CAP_FBC12_IPA_PAIR_LN_BIAS", "ipa_pair_ln_bias", "kCapFbc12IpaPairLnBias", "M5", "active"),
    (23, "CAP_M6_T25_YT_TAPE", "t25_yt_tape_m6", "kCapT25YtTape", "M6", "active"),
    (24, "CAP_M6_TRIMUL_V3_STATIC", "trimul_v3_static_m6", "kCapTriMulV3Static", "M6", "active"),
    (25, "CAP_M6_TRIATTN_MW", "triattn_mw_m6", "kCapTriAttnMW", "M6", "active"),
    (26, "CAP_M6_MSA_S2_FUSED", "msa_s2_fused_m6", "kCapMsaS2Fused", "M6", "active"),
    (27, "CAP_M7_MONOMER_EPILOGUE", "monomer_epilogue_m7", "kCapM7MonomerEpilogue", "M7", "active"),
    (28, "CAP_M7_NREAL_COMPACT", "nreal_compact_m7", "kCapM7NRealCompact", "M7", "active"),
    (29, "CAP_M7_STRUCT_MODULE", "struct_module_m7", "kCapM7StructModule", "M7", "unavailable_stub_on_fbc8_fbc9"),
    (30, "CAP_M7_TEMPLATE_STACK", "template_stack_m7", "kCapM7TemplateStack", "M7", "active"),
    (31, "CAP_ABI_V2_EXT", "abi_v2_ext", "kCapAbiV2Ext", "M7", "active"),
    (32, "CAP_M7_DIRECT_ARENA", "direct_arena_m7", "kCapM7DirectArena", "M7", "off_when_unset_on_fbc8_fbc9"),
    (33, "CAP_M7_LOWERCACHE", "lowercache_m7", "kCapM7LowerCache", "M7", "active"),
    (34, "CAP_M8_POOL_RNG", "pool_rng_m8", "kCapM8PoolRng", "M8", "active"),
    (35, "CAP_M8_TRIATTN_V2", "triattn_v2_m8", "kCapM8TriAttnV2", "M8", "active"),
    (36, "CAP_M8_TRIMUL_POST_V3", "trimul_post_v3_m8", "kCapM8TriMulPostV3", "M8", "active"),
    (37, "CAP_M8_PREP_TAPE", "prep_tape_m8", "kCapM8PrepTape", "M8", "active"),
    (38, "CAP_M9_UNIVERSAL_GOV", "universal_gov_m9", "kCapM9UniversalGov", "M9", "active"),
    (39, "CAP_M9_TRIATTN_STRIDED_DKV_SRAM", "triattn_strided_dkv_sram_m9", "kCapM9TriAttnStridedAndDkvSram", "M9", "active"),
    (40, "CAP_M9_PAIR_TRANS_MPP_V2", "pair_trans_mpp_v2_m9", "kCapM9PairTransMppV2", "M9", "active"),
    (41, "CAP_M9_COMPACT_TPL_BUDGET", "compact_tpl_budget_m9", "kCapM9CompactAndTplBudget", "M9", "active"),
    (42, "CAP_M10_TRIATTN_BWD_MPP", "triattn_bwd_mpp_m10", "kCapM10TriAttnBwdMpp", "M10", "active"),
    (43, "CAP_M10_KV_COOP_EXACT_MPP", "kv_coop_exact_mpp_m10", "kCapM10KvCoopExactMpp", "M10", "active"),
    (44, "CAP_M10_TRIMUL_SLC_MPP", "trimul_slc_mpp_m10", "kCapM10TriMulSlcMpp", "M10", "active"),
    (45, "CAP_M10_POSTOPS_V4_MPP", "postops_v4_mpp_m10", "kCapM10PostOpsV4Mpp", "M10", "active"),
    (46, "CAP_M10_DESYNC_SLIM_TAPE", "desync_slim_tape_m10", "kCapM10DeSyncAndSlimTape", "M10", "active"),
    (47, "CAP_M11_WAVE", "m11_wave", "kCapM11Wave", "M11", "active"),
)

_WAVE_ORDER: tuple[str, ...] = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11")

_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

# Env var names and legacy BC2_* fallbacks (TC2_* always takes precedence).
ENV_FLASH = "TC2_METAL_FLASH"
ENV_QKVG = "TC2_METAL_QKVG"
ENV_FLASH_D16 = "TC2_METAL_FLASH_D16"
ENV_MSA_ROW_FLASH = "TC2_METAL_MSA_ROW_FLASH"
ENV_PG4 = "TC2_METAL_PG4"
ENV_LN = "TC2_METAL_LN"
ENV_SIMDGROUP_FLASH = "TC2_METAL_SIMDGROUP_FLASH"
ENV_NATIVE_BATCHED_FFI = "TC2_METAL_NATIVE_BATCHED_FFI"
ENV_TRIMUL_FUSED_LN = "TC2_METAL_TRIMUL_FUSED_LN"
ENV_PAIR_TRANS_NAX = "TC2_METAL_PAIR_TRANS_NAX"
ENV_EVO_POST_OP = "TC2_METAL_EVO_POST_OP"
ENV_TRUNK_T0 = "TC2_METAL_TRUNK_T0"
ENV_TRUNK_GRAD = "TC2_METAL_TRUNK_GRAD"
ENV_TRUNK_TIER = "TC2_METAL_TRUNK_TIER"
ENV_FLASH_IPA = "TC2_METAL_FLASH_IPA"
ENV_FLASH_KV_ONLY = "TC2_METAL_FLASH_KV_ONLY"
ENV_TRUNK_DROPOUT_MASKS = "TC2_METAL_TRUNK_DROPOUT_MASKS"
ENV_TRIMUL_OUT_POST = "TC2_METAL_TRIMUL_OUT_POST"
ENV_FLASH_IPA_FUSED_LN = "TC2_METAL_FLASH_IPA_FUSED_LN"
ENV_DESIGN_SLOT_COMPACT = "TC2_METAL_DESIGN_SLOT_COMPACT"
ENV_TRIATTN_OUT_POST = "TC2_METAL_TRIATTN_OUT_POST"
ENV_IPA_PAIR_LN_BIAS = "TC2_METAL_IPA_PAIR_LN_BIAS"

LEGACY_FLASH = "BC2_METAL_FLASH_ATTN"
LEGACY_QKVG = "BC2_METAL_FLASH_QKVG"
LEGACY_PG4 = "BC2_METAL_TRI_MUL_PG4"
LEGACY_LN = "BC2_METAL_HAIKU_LN"
LEGACY_TRI_MUL = "BC2_METAL_TRI_MUL"
LEGACY_FAST_KERNELS = "BC2_FAST_KERNELS"

_TELEMETRY_LOCK = threading.Lock()
_KERNEL_COUNTS: dict[str, int] = {}
_KERNEL_FALLBACKS: dict[str, int] = {}
_KERNEL_ROLES: set[str] = set()


# Canonical AFM_* prefix helpers with TC2_METAL_* / METALJAX_* fallback aliases.
ENV_BACKEND = "AFM_BACKEND"
ENV_PRECISION = "AFM_PRECISION"
ENV_VERBOSE = "AFM_VERBOSE"
ENV_DISABLE = "AFM_DISABLE"


def afm_env_name(name: str) -> str:
    """Map a legacy TC2_METAL_* or METALJAX_* env var name to canonical AFM_METAL_*."""
    if name.startswith("TC2_METAL_"):
        return "AFM_METAL_" + name[len("TC2_METAL_"):]
    if name.startswith("METALJAX_"):
        return "AFM_METAL_" + name[len("METALJAX_"):]
    return name


def get_metal_env(
    name: str,
    *,
    aliases: tuple[str, ...] = (),
    default: str = "",
) -> str:
    """Lookup AFM_METAL_* primary env var first, then *name*, then *aliases*."""
    primary = afm_env_name(name)
    candidates: list[str] = [primary]
    if name != primary:
        candidates.append(name)
    for alias in aliases:
        if alias not in candidates:
            candidates.append(alias)
    val = _afm_env.get_env_str(candidates[0], aliases=tuple(candidates[1:]), default=None)
    return default if val is None else val


SUPPORTED_METAL_PRECISIONS: tuple[str, ...] = ("exact",)
_EXACT_PRECISION_ALIASES = frozenset({"", "exact", "bf16", "bfloat16"})
_FP32_PRECISION_ALIASES = frozenset({"fp32", "float32", "f32", "strict"})


def is_metal_disabled() -> bool:
    """Return True when global kill switch AFM_DISABLE=1 or AFM_METAL_DISABLE=1 is active."""
    if _afm_env.is_disabled():
        return True
    return _afm_env.get_env_bool("AFM_METAL_DISABLE", default=False)


def is_metal_verbose() -> bool:
    """Return True when AFM_VERBOSE is truthy."""
    return _afm_env.get_env_bool(ENV_VERBOSE, default=False)


def raw_metal_precision() -> str:
    """Return normalized raw AFM_PRECISION string (defaults to 'exact' when unset)."""
    return (_afm_env.get_env_str(ENV_PRECISION, default="exact") or "exact").strip().lower()


def is_metal_precision_supported(raw: str | None = None) -> tuple[bool, str]:
    """Validate whether *raw* (or AFM_PRECISION) is supported on Metal.

    Metal supports ``('exact',)`` (BF16 exact kernels; ``fp32`` disables BF16 kernels
    and runs strict IEEE-FP32 / upstream fallback). Modes such as ``'fast'`` and
    ``'big'`` are explicitly rejected rather than silently mapped to BF16.
    """
    tok = raw_metal_precision() if raw is None else str(raw).strip().lower()
    if tok in _EXACT_PRECISION_ALIASES or tok in _FP32_PRECISION_ALIASES:
        return True, tok or "exact"
    return False, tok


def resolve_metal_precision() -> str:
    """Return normalized Metal execution precision ('bf16' or 'fp32').

    Raises ``ValueError`` for unsupported precision modes such as ``'fast'`` or
    ``'big'`` instead of silently aliasing them to BF16.
    """
    raw = raw_metal_precision()
    if raw in _EXACT_PRECISION_ALIASES:
        return "bf16"
    if raw in _FP32_PRECISION_ALIASES:
        return "fp32"
    raise ValueError(
        f"Unsupported AFM_PRECISION={raw!r} on Metal backend; "
        f"supported_precisions={SUPPORTED_METAL_PRECISIONS!r} (aliases: 'bf16', 'fp32')."
    )


def requested_backend() -> str:
    """Return normalized AFM_BACKEND selector ('', 'auto', 'metal', 'cuda', 'tpu', ...)."""
    return (_afm_env.get_env_str(ENV_BACKEND, default="") or "").lower()


def _legacy_disabled(name: str | None) -> bool:
    if not name:
        return False
    raw = get_metal_env(name, default="").strip().lower()
    return bool(raw) and raw in _FALSE_VALUES



def parse_mode_env(
    name: str,
    *,
    legacy_disable_env: str | None = None,
    default: str = "auto",
) -> str:
    """Parse a tri-state kernel override env var returning 'auto', '1', or '0'."""
    if is_metal_disabled():
        return "0"
    raw = get_metal_env(name, default="").strip().lower()
    if raw:
        if raw == "auto":
            return "auto"
        if raw in _TRUE_VALUES:
            return "1"
        if raw in _FALSE_VALUES:
            return "0"
        raise ValueError(f"Invalid {name}={raw!r}; expected 'auto', '1', or '0'.")
    if _legacy_disabled(legacy_disable_env):
        return "0"
    return default


def caps_has_portable(caps: int) -> bool:
    return bool(caps & CAP_PORTABLE)


def caps_has_r2_portable(caps: int) -> bool:
    return bool(caps & CAP_R2_PORTABLE)


def caps_has_nax(caps: int) -> bool:
    return (caps & CAP_NAX_FLASH) == CAP_NAX_FLASH


def caps_has_r2_nax(caps: int) -> bool:
    return (caps & CAP_R2_NAX) == CAP_R2_NAX


def caps_has_simdgroup_flash(caps: int) -> bool:
    """Return True when an fbc5+ plugin advertises M1-M4 simdgroup Flash (caps & 0x30 == 0x30)."""
    return (caps & CAP_SIMDGROUP_FLASH) == CAP_SIMDGROUP_FLASH


def caps_has_r2_simdgroup_flash(caps: int) -> bool:
    return (caps & CAP_R2_SIMDGROUP_FLASH) == CAP_R2_SIMDGROUP_FLASH


def caps_has_o2_dbias(caps: int) -> bool:
    """Return True when an fbc6+ plugin advertises O(N^2) dBias and fbc6 kernels (caps & 0x40)."""
    return bool(caps & CAP_O2_DBIAS_BIT)


def caps_has_native_batched_ffi(caps: int) -> bool:
    """Return True when an fbc7+ plugin advertises native T-batched FFI lowering (caps & 0x80)."""
    return bool(caps & CAP_NATIVE_BATCHED_FFI_BIT)


def caps_has_super_kernels(caps: int) -> bool:
    """Return True when an fbc7+ plugin advertises super-kernels (caps & 0x100)."""
    return bool(caps & CAP_SUPER_KERNELS_BIT)


def caps_has_wave5_kernels(caps: int) -> bool:
    """Return True when the plugin advertises Wave 5.1 BF16 EvoPostOp and PairTransition mask hint (caps & 0x200)."""
    return bool(caps & CAP_WAVE5_KERNELS_BIT)


def caps_has_drop_res_add_ln(caps: int) -> bool:
    """Return True when the plugin advertises fused drop_res_add_ln / gate_drop_res_add_ln (caps & 0x800)."""
    return bool(caps & CAP_FBC8_DROP_RES_ADD_LN)


def caps_has_tri_mul_v2(caps: int) -> bool:
    """Return True when the plugin advertises TriMul v2 (caps & 0x1000)."""
    return bool(caps & CAP_FBC8_TRI_MUL_V2)


def caps_has_pair_trans_addres(caps: int) -> bool:
    """Return True when the plugin advertises fused PairTransition + residual add (caps & 0x2000)."""
    return bool(caps & CAP_FBC8_PAIR_TRANS_ADDRES)


def caps_has_native_trunk(caps: int) -> bool:
    """Return True when the plugin advertises the native Metal Evoformer trunk T0 spike (caps & 0x4000)."""
    return bool(caps & CAP_FBC9_NATIVE_TRUNK)


def caps_has_evo_trunk_grad(caps: int) -> bool:
    """Return True when the plugin advertises the differentiable native Metal Evoformer trunk (caps & 0x8000)."""
    return bool(caps & CAP_FBC10_EVO_TRUNK_GRAD)


def caps_has_flash_ipa(caps: int) -> bool:
    """Return True when the plugin advertises native Metal Flash IPA (caps & 0x10000)."""
    return bool(caps & CAP_FBC10_FLASH_IPA)


def caps_has_flash_kv_only(caps: int) -> bool:
    """Return True when the plugin advertises KV-only Flash TriAttn and fused QKV+gate bwd (caps & 0x20000)."""
    return bool(caps & CAP_FBC10_FLASH_KV_ONLY)


def caps_has_governor_trunk(caps: int) -> bool:
    """Return True when the plugin advertises governor-aware trunk, compact dropout masks, T4 pruning, and KV-only T0 (caps & 0x40000)."""
    return bool(caps & CAP_FBC11_GOVERNOR_TRUNK)


def caps_has_trimul_out_post(caps: int) -> bool:
    """Return True when the plugin advertises B7_lin & fused TriMul out/gate+post-op fwd/bwd (caps & 0x80000)."""
    return bool(caps & CAP_FBC11_TRIMUL_OUT_POST)


def caps_has_flash_ipa_fused_ln(caps: int) -> bool:
    """Return True when the plugin advertises raw-BF16 fused pair_layer_norm Flash-IPA (caps & 0x100000)."""
    return bool(caps & CAP_FBC11_FLASH_IPA_FUSED_LN)


def caps_has_triattn_out_post(caps: int) -> bool:
    """Return True when the plugin advertises fused NAX TriAttn out-proj + post-op (caps & 0x200000)."""
    return bool(caps & CAP_FBC12_TRIATTN_OUT_POST)


def caps_has_ipa_pair_ln_bias(caps: int) -> bool:
    """Return True when the plugin advertises fused IEEE-FP32 pair LN + attention_2d bias (caps & 0x400000)."""
    return bool(caps & CAP_FBC12_IPA_PAIR_LN_BIAS)


def caps_has_t25_yt_tape(caps: int) -> bool:
    """Return True when Wave M6 T2.5_YT tape tier is set (bit 23, 0x800000)."""
    return bool(caps & CAP_M6_T25_YT_TAPE)


def caps_has_trimul_v3_static(caps: int) -> bool:
    """Return True when Wave M6 TriMul v3 static/rebuild/stats is set (bit 24, 0x1000000)."""
    return bool(caps & CAP_M6_TRIMUL_V3_STATIC)


def caps_has_triattn_mw(caps: int) -> bool:
    """Return True when Wave M6 multi-warp Flash TriAttn is set (bit 25, 0x2000000)."""
    return bool(caps & CAP_M6_TRIATTN_MW)


def caps_has_msa_s2_fused(caps: int) -> bool:
    """Return True when Wave M6 fused S<=2 MSACol2 / S<=4 MSARow / opm_fold is set (bit 26, 0x4000000)."""
    return bool(caps & CAP_M6_MSA_S2_FUSED)


def caps_has_monomer_epilogue_m7(caps: int) -> bool:
    """Return True when Wave M7 monomer epilogue / T0 scratch is set (bit 27, 0x8000000)."""
    return bool(caps & CAP_M7_MONOMER_EPILOGUE)


def caps_has_nreal_compact_m7(caps: int) -> bool:
    """Return True when Wave M7 N_real compaction is set (bit 28, 0x10000000)."""
    return bool(caps & CAP_M7_NREAL_COMPACT)


def caps_has_struct_module_m7(caps: int) -> bool:
    """Return True when Wave M7 fused StructureModule loop is set (bit 29, 0x20000000; stubbed false on fbc8/fbc9)."""
    return bool(caps & CAP_M7_STRUCT_MODULE)


def caps_has_template_stack_m7(caps: int) -> bool:
    """Return True when Wave M7 fused TemplatePairStack is set (bit 30, 0x40000000)."""
    return bool(caps & CAP_M7_TEMPLATE_STACK)


def caps_has_abi_v2_ext(caps: int) -> bool:
    """Return True when metaljax_fbc_kernels_abi_v2() export bit is set (bit 31, 0x80000000)."""
    return bool(caps & CAP_ABI_V2_EXT)


def caps_has_direct_arena_m7(caps_v2: int) -> bool:
    """Return True when Wave M7 direct encoder + tape arena is set (bit 32; off when unset on fbc8/fbc9)."""
    return bool(caps_v2 & CAP_M7_DIRECT_ARENA)


def caps_has_lowercache_m7(caps_v2: int) -> bool:
    """Return True when Wave M7 lowering cache is set (bit 33, 0x200000000)."""
    return bool(caps_v2 & CAP_M7_LOWERCACHE)


def caps_has_pool_rng_m8(caps_v2: int) -> bool:
    """Return True when Wave M8 pool/governor + native RNG pack is set (bit 34, 0x400000000)."""
    return bool(caps_v2 & CAP_M8_POOL_RNG)


def caps_has_triattn_v2_m8(caps_v2: int) -> bool:
    """Return True when Wave M8 4H-coop TriAttn v2 is set (bit 35, 0x800000000)."""
    return bool(caps_v2 & CAP_M8_TRIATTN_V2)


def caps_has_trimul_post_v3_m8(caps_v2: int) -> bool:
    """Return True when Wave M8 TriMul v3-Bwd + Post V3 is set (bit 36, 0x1000000000)."""
    return bool(caps_v2 & CAP_M8_TRIMUL_POST_V3)


def caps_has_prep_tape_m8(caps_v2: int) -> bool:
    """Return True when Wave M8 TriAttn prep + tape diet is set (bit 37, 0x2000000000)."""
    return bool(caps_v2 & CAP_M8_PREP_TAPE)


def caps_has_universal_gov_m9(caps_v2: int) -> bool:
    """Return True when Wave M9 universal RAM-proportional governor is set (bit 38, 0x4000000000)."""
    return bool(caps_v2 & CAP_M9_UNIVERSAL_GOV)


def caps_has_triattn_strided_dkv_sram_m9(caps_v2: int) -> bool:
    """Return True when Wave M9 strided KvOnlyCoopFwd + dkv SRAM Bwd v2 is set (bit 39, 0x8000000000)."""
    return bool(caps_v2 & CAP_M9_TRIATTN_STRIDED_DKV_SRAM)


def caps_has_pair_trans_mpp_v2_m9(caps_v2: int) -> bool:
    """Return True when Wave M9 static tensor_inline MPP PairTransition v2 is set (bit 40, 0x10000000000)."""
    return bool(caps_v2 & CAP_M9_PAIR_TRANS_MPP_V2)


def caps_has_compact_tpl_budget_m9(caps_v2: int) -> bool:
    """Return True when Wave M9 budget-aware TemplatePairStack + NReal compact is set (bit 41, 0x20000000000)."""
    return bool(caps_v2 & CAP_M9_COMPACT_TPL_BUDGET)


def caps_has_triattn_bwd_mpp_m10(caps_v2: int) -> bool:
    """Return True when Wave M10 MPP Flash TriAttn bwd is set (bit 42, 0x40000000000)."""
    return bool(caps_v2 & CAP_M10_TRIATTN_BWD_MPP)


def caps_has_kv_coop_exact_mpp_m10(caps_v2: int) -> bool:
    """Return True when Wave M10 exact MPP KvOnlyCoopFwd is set (bit 43, 0x80000000000)."""
    return bool(caps_v2 & CAP_M10_KV_COOP_EXACT_MPP)


def caps_has_trimul_slc_mpp_m10(caps_v2: int) -> bool:
    """Return True when Wave M10 SLC-tuned MPP TriMul is set (bit 44, 0x100000000000)."""
    return bool(caps_v2 & CAP_M10_TRIMUL_SLC_MPP)


def caps_has_postops_v4_mpp_m10(caps_v2: int) -> bool:
    """Return True when Wave M10 v4 MPP post-ops / epilogue is set (bit 45, 0x200000000000)."""
    return bool(caps_v2 & CAP_M10_POSTOPS_V4_MPP)


def caps_has_desync_slim_tape_m10(caps_v2: int) -> bool:
    """Return True when Wave M10 de-synced trunk + slim tape is set (bit 46, 0x400000000000)."""
    return bool(caps_v2 & CAP_M10_DESYNC_SLIM_TAPE)


def caps_has_m11_wave(caps_v2: int) -> bool:
    """Return True when Wave M11 fused S=2 OPM / TemplatePairStack C=64/D=16 / P1 hardening is set (bit 47)."""
    return bool(caps_v2 & CAP_M11_WAVE)


def decode_metal_caps(caps_v1: int, caps_v2: int | None = None) -> dict[str, bool]:
    """Decode all 48 MetalJAX capability bits (0..47, Waves M1-M11) and composite flags.

    When *caps_v2* is omitted, *caps_v1* is used for both the 32-bit v1 range
    (bits 0..31) and the 64-bit v2 range (bits 32..47) so callers can pass a
    single 64-bit mask such as ``0xfffedffffbff`` or separate ``(v1, v2)`` values.
    """
    eff_v1 = int(caps_v1)
    eff_v2 = eff_v1 if caps_v2 is None else int(caps_v2)
    decoded: dict[str, bool] = {
        "portable": caps_has_portable(eff_v1),
        "r2_portable": caps_has_r2_portable(eff_v1),
        "nax_flash": caps_has_nax(eff_v1),
        "r2_nax": caps_has_r2_nax(eff_v1),
        "simdgroup_flash": caps_has_simdgroup_flash(eff_v1),
        "r2_simdgroup_flash": caps_has_r2_simdgroup_flash(eff_v1),
        "o2_dbias": caps_has_o2_dbias(eff_v1),
        "native_batched_ffi": caps_has_native_batched_ffi(eff_v1),
        "super_kernels": caps_has_super_kernels(eff_v1),
        "wave5_kernels": caps_has_wave5_kernels(eff_v1),
        "drop_res_add_ln": caps_has_drop_res_add_ln(eff_v1),
        "tri_mul_v2": caps_has_tri_mul_v2(eff_v1),
        "pair_trans_addres": caps_has_pair_trans_addres(eff_v1),
        "native_trunk_t0": caps_has_native_trunk(eff_v1),
        "evo_trunk_grad": caps_has_evo_trunk_grad(eff_v1),
        "flash_ipa": caps_has_flash_ipa(eff_v1),
        "flash_kv_only": caps_has_flash_kv_only(eff_v1),
        "governor_trunk": caps_has_governor_trunk(eff_v1),
        "trimul_out_post": caps_has_trimul_out_post(eff_v1),
        "flash_ipa_fused_ln": caps_has_flash_ipa_fused_ln(eff_v1),
        "triattn_out_post": caps_has_triattn_out_post(eff_v1),
        "ipa_pair_ln_bias": caps_has_ipa_pair_ln_bias(eff_v1),
        "template_stack_m7": caps_has_template_stack_m7(eff_v1),
        "lowercache_m7": caps_has_lowercache_m7(eff_v2),
        "pool_rng_m8": caps_has_pool_rng_m8(eff_v2),
        "triattn_v2_m8": caps_has_triattn_v2_m8(eff_v2),
        "trimul_post_v3_m8": caps_has_trimul_post_v3_m8(eff_v2),
        "prep_tape_m8": caps_has_prep_tape_m8(eff_v2),
    }
    for bit, _const_name, key, _cpp_symbol, _wave, _note in CAP_BIT_SPECS:
        src = eff_v1 if bit < 32 else eff_v2
        decoded[key] = bool(src & (1 << bit))
    return decoded


def jax_metal_tier_summary(caps: int = 0, caps_v2: int | None = None) -> dict[str, Any]:
    """Classify a JAX Metal plugin into one of the three MetalJAX capability tiers.

    Tiers:
      1. ``generic_pypi``: ``caps == 0`` (stock PyPI ``metaljax``; no Ariax Metal ABI).
      2. ``legacy_fbc7_fine_only``: bits within ``0x3ff`` (legacy ``fbc7`` fine-op kernels only).
      3. ``fbc8_fbc9_mpp``: M2-M11 / ``abi_v2`` builds such as ``cytokineking/metaljax``
         ``0.11.9+fbc8``/``fbc9`` (live M5 Max: v1 ``0xdffffbff``, v2 ``0xfffedffffbff``).

    Report the fine operations and coarse Metal trunk adapters supported by the
    advertised capabilities. Runtime routing also respects backend and precision settings.
    """
    eff_v1 = int(caps) & 0xFFFFFFFF
    eff_v2 = int(caps) if caps_v2 is None else int(caps_v2)
    decoded = decode_metal_caps(eff_v1, eff_v2)

    has_any_v1 = eff_v1 != 0
    has_any_v2_hi = (eff_v2 >> 32) != 0
    has_abi_v2 = bool(has_any_v2_hi or decoded["abi_v2_ext"])
    has_m9_to_m11_mpp = bool(eff_v2 & CAPS_M9_TO_M11_MASK)

    waves_seen: set[str] = set()
    for bit, _const_name, key, _cpp_symbol, wave, _note in CAP_BIT_SPECS:
        if bit == 10:
            continue
        if decoded[key]:
            waves_seen.add(wave)
    waves_present = [w for w in _WAVE_ORDER if w in waves_seen]

    if not has_any_v1 and not has_any_v2_hi:
        tier = "generic_pypi"
        label = "Generic PyPI metaljax (no Ariax Metal ABI)"
        abi_scope = "none"
    elif (eff_v1 & ~(CAPS_LEGACY_FBC7_MASK | CAP_RESERVED_BIT10)) == 0 and not has_any_v2_hi:
        tier = "legacy_fbc7_fine_only"
        label = "Legacy fbc7 fine-only Ariax Metal kernels"
        abi_scope = "v1_only"
    else:
        tier = "fbc8_fbc9_mpp"
        if has_m9_to_m11_mpp:
            label = "fbc8/fbc9 Metal 4 MPP (M1-M11, 64-bit abi_v2)"
            abi_scope = "v2_64bit"
        elif has_any_v2_hi:
            label = "fbc8/fbc9 (64-bit abi_v2)"
            abi_scope = "v2_64bit"
        else:
            label = "fbc8/fbc9 (32-bit abi_v1; query abi_v2 for M8-M11 bits)"
            abi_scope = "v1_only"

    routed: list[str] = []
    if decoded["portable"]:
        routed.extend(["threefry2x32", "haiku_ln", "tri_mul_v1"])
    if decoded["r2_portable"]:
        routed.append("tri_mul_pg4")
    if decoded["nax_flash"]:
        routed.append("flash_tri_attn_nax")
    elif decoded["simdgroup_flash"]:
        routed.append("flash_tri_attn_simdgroup")
    if decoded["r2_nax"] or decoded["r2_simdgroup_flash"]:
        routed.append("flash_tri_attn_qkvg_d16")
    if decoded["super_kernels"]:
        routed.extend(["tri_mul_pg4_ln", "pair_transition_nax"])
    if decoded["wave5_kernels"]:
        routed.append("evo_post_op")
    if decoded["tri_mul_v2"]:
        routed.append("tri_mul_v2")
    if decoded["flash_kv_only"]:
        routed.append("flash_kv_only")
    if decoded["lowercache_m7"]:
        routed.append("lowercache_m7")

    requires_wave1j: list[str] = []
    if decoded["native_trunk_t0"] or decoded["evo_trunk_grad"] or decoded["governor_trunk"]:
        requires_wave1j.append("evo_trunk")
    if decoded["evo_trunk_grad"]:
        requires_wave1j.append("extra_msa")
    if decoded["template_stack_m7"]:
        requires_wave1j.append("template_stack")
    if decoded["flash_ipa"] or decoded["flash_ipa_fused_ln"] or decoded["ipa_pair_ln_bias"]:
        requires_wave1j.append("structure_module_flash_ipa")
    if has_m9_to_m11_mpp:
        requires_wave1j.append("m9_m11_mpp_kernels")

    unavailable_notes: dict[str, str] = {}
    if not decoded["reserved_bit10"]:
        unavailable_notes["reserved_bit10"] = "Bit 10 (0x400) intentionally skipped (legacy fbc7.2.2)."
    if not decoded["struct_module_m7"]:
        unavailable_notes["struct_module_m7"] = (
            "Bit 29 (0x20000000, kCapM7StructModule) is an unavailable stub on fbc8/fbc9."
        )
    if not decoded["direct_arena_m7"]:
        unavailable_notes["direct_arena_m7"] = (
            "Bit 32 (0x100000000, kCapM7DirectArena) is off/unset on fbc8/fbc9."
        )

    return {
        "tier": tier,
        "label": label,
        "abi_scope": abi_scope,
        "caps_v1_hex": hex(eff_v1),
        "caps_v2_hex": hex(eff_v2),
        "has_fbc_abi": has_any_v1 or has_any_v2_hi,
        "has_abi_v2": has_abi_v2,
        "has_m9_to_m11_mpp": has_m9_to_m11_mpp,
        "waves_present": waves_present,
        "supports_fine_ops": has_any_v1,
        "supports_coarse_trunk_routed": bool(
            eff_v1 & (CAP_FBC9_NATIVE_TRUNK | CAP_FBC10_EVO_TRUNK_GRAD)
        ),
        "standard_plugin_routed": routed,
        "requires_wave1j_coarse_adapters": requires_wave1j,
        "unavailable_notes": unavailable_notes,
    }


def _select_flash_family(caps: int, *, simdgroup_mode: str) -> str | None:
    """Choose Flash attention backend family without disturbing M5+ NAX defaults."""
    # Always prefer NAX on M5+ (e.g. fbc4 caps=0x1f or fbc5 caps=0x3f).
    if caps_has_nax(caps):
        return "nax"
    # Optional fbc5 M1-M4 simdgroup Flash path when NAX is absent.
    if caps_has_simdgroup_flash(caps) and simdgroup_mode != "0":
        return "simdgroup"
    return None


def _family_supports_qkvg(caps: int, family: str | None) -> bool:
    if family == "nax":
        return caps_has_r2_nax(caps)
    if family == "simdgroup":
        return caps_has_r2_simdgroup_flash(caps)
    return False


def should_use_msa_row_flash(
    *,
    batch_size: int,
    seq_len: int,
    num_head: int,
    head_dim: int,
    mode: str | None = None,
    role: str | None = None,
) -> bool:
    """Shape-dependent gate for MSARowAttentionWithPairBias vs triangle attention."""
    del seq_len, num_head, head_dim
    is_msa_row = (role == "msa_row") if role is not None else (batch_size == 1)
    if not is_msa_row:
        return True
    eff = parse_mode_env(ENV_MSA_ROW_FLASH) if mode is None else mode
    if eff == "0":
        return False
    # `auto` currently enables MSARow Flash (preserving baseline) until M5 Max
    # Wave 0/H1 ablations define a shape-specific crossover threshold.
    return True


def should_use_flash_d16(
    *,
    caps: int,
    family: str | None,
    batch_size: int,
    seq_len: int,
    mode: str | None = None,
) -> bool:
    """Independent gate for D=16 Flash attention (decoupled from QKVG)."""
    del caps, batch_size, seq_len
    if family is None:
        return False
    eff = parse_mode_env(ENV_FLASH_D16) if mode is None else mode
    if eff == "0":
        return False
    # Both "auto" and "1" allow D=16 independently of QKVG; runtime self-test
    # verifies each (family, d_head, use_qkvg) tuple before activation.
    return True


@dataclass(frozen=True)
class FlashAttentionDecision:
    enabled: bool
    family: str | None  # "nax" | "simdgroup" | None
    use_qkvg: bool
    reason: str


@dataclass(frozen=True)
class TriMulDecision:
    impl: str  # "metal_pg4_ln" | "metal_pg4" | "metal_v1" | "stock"
    reason: str


@dataclass(frozen=True)
class LayerNormDecision:
    enabled: bool
    reason: str


@dataclass(frozen=True)
class TransitionDecision:
    enabled: bool
    reason: str


def select_flash_attention_policy(
    *,
    caps: int,
    batch_size: int,
    seq_len: int,
    num_head: int,
    head_dim: int,
    gating: bool,
    self_attn: bool,
    fast_kernels: bool = True,
    role: str | None = None,
) -> FlashAttentionDecision:
    """Return the exact Metal Flash attention routing decision for an Attention call."""
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return FlashAttentionDecision(False, None, False, "fast_kernels_disabled")

    flash_mode = parse_mode_env(ENV_FLASH, legacy_disable_env=LEGACY_FLASH)
    if flash_mode == "0":
        return FlashAttentionDecision(False, None, False, "flash_disabled")

    simdgroup_mode = parse_mode_env(ENV_SIMDGROUP_FLASH)
    family = _select_flash_family(caps, simdgroup_mode=simdgroup_mode)
    if family is None:
        if caps_has_simdgroup_flash(caps) and simdgroup_mode == "0":
            return FlashAttentionDecision(False, None, False, "simdgroup_flash_disabled")
        return FlashAttentionDecision(False, None, False, "no_flash_cap")

    if head_dim not in (16, 32):
        return FlashAttentionDecision(False, family, False, f"unsupported_head_dim_{head_dim}")

    if head_dim == 16:
        d16_mode = parse_mode_env(ENV_FLASH_D16)
        if not should_use_flash_d16(
            caps=caps,
            family=family,
            batch_size=batch_size,
            seq_len=seq_len,
            mode=d16_mode,
        ):
            return FlashAttentionDecision(False, family, False, "d16_disabled")

    is_msa_row = (role == "msa_row") if role is not None else (batch_size == 1)
    if is_msa_row:
        msa_row_mode = parse_mode_env(ENV_MSA_ROW_FLASH)
        if not should_use_msa_row_flash(
            batch_size=batch_size,
            seq_len=seq_len,
            num_head=num_head,
            head_dim=head_dim,
            mode=msa_row_mode,
            role=role,
        ):
            return FlashAttentionDecision(False, family, False, "msa_row_disabled")

    qkvg_mode = parse_mode_env(ENV_QKVG, legacy_disable_env=LEGACY_QKVG)
    can_qkvg = _family_supports_qkvg(caps, family) and bool(gating) and bool(self_attn)
    use_qkvg = (qkvg_mode != "0") and can_qkvg

    route = f"{family}_{'qkvg' if use_qkvg else 'base'}_d{head_dim}"
    return FlashAttentionDecision(True, family, use_qkvg, route)


def select_tri_mul_policy(
    *,
    caps: int,
    seq_len: int = 0,
    c_in: int = 0,
    c_mid: int = 0,
    fuse_projection_weights: bool = True,
    fast_kernels: bool = True,
    dtype_is_bf16: bool = True,
) -> TriMulDecision:
    """Return the Metal TriangleMultiplication routing decision."""
    del seq_len, c_in, fuse_projection_weights
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return TriMulDecision("stock", "fast_kernels_disabled")
    if _legacy_disabled(LEGACY_TRI_MUL):
        return TriMulDecision("stock", "tri_mul_disabled")
    if not caps_has_portable(caps):
        return TriMulDecision("stock", "no_portable_cap")
    pg4_mode = parse_mode_env(ENV_PG4, legacy_disable_env=LEGACY_PG4)
    if pg4_mode != "0" and caps_has_r2_portable(caps):
        fused_ln_mode = parse_mode_env(ENV_TRIMUL_FUSED_LN, default="auto")
        if (
            fused_ln_mode != "0"
            and caps_has_super_kernels(caps)
            and dtype_is_bf16
            and (c_mid == 128)
        ):
            return TriMulDecision("metal_pg4_ln", "metal_pg4_ln")
        return TriMulDecision("metal_pg4", "metal_pg4")
    return TriMulDecision("metal_v1", "metal_v1" if pg4_mode == "0" else "no_r2_portable_cap")


def select_pair_transition_policy(
    *,
    caps: int,
    fast_kernels: bool = True,
    c_in: int = 0,
    c_hidden: int = 0,
    num_rows: int = 16,
    dtype_is_bf16: bool = True,
    subbatch_size: int | None = None,
) -> TransitionDecision:
    """Return the Metal fbc7 NAX PairTransition FFI routing decision."""
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return TransitionDecision(False, "fast_kernels_disabled")
    mode = parse_mode_env(ENV_PAIR_TRANS_NAX, default="auto")
    if mode == "0":
        return TransitionDecision(False, "pair_trans_nax_disabled")
    if not caps_has_super_kernels(caps):
        return TransitionDecision(False, "no_super_kernels_cap")
    if subbatch_size is not None:
        return TransitionDecision(False, "subbatched")
    if not dtype_is_bf16:
        return TransitionDecision(False, "unsupported_dtype")
    if c_in < 64 or c_hidden < 64 or (c_in % 64) != 0 or (c_hidden % 64) != 0:
        return TransitionDecision(False, "unaligned_dims")
    if num_rows < 16:
        return TransitionDecision(False, "too_few_rows")
    return TransitionDecision(True, "pair_transition_nax")


def select_layernorm_policy(
    *,
    caps: int,
    fast_kernels: bool = True,
) -> LayerNormDecision:
    """Return the Metal Haiku LayerNorm FFI routing decision."""
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return LayerNormDecision(False, "fast_kernels_disabled")
    ln_mode = parse_mode_env(ENV_LN, legacy_disable_env=LEGACY_LN)
    if ln_mode == "0":
        return LayerNormDecision(False, "ln_disabled")
    if not caps_has_portable(caps):
        return LayerNormDecision(False, "no_portable_cap")
    return LayerNormDecision(True, "haiku_ln")


def current_dispatch_policy(
    *,
    caps: int = 0,
    caps_v2: int | None = None,
    fast_kernels: bool = True,
) -> dict[str, Any]:
    """Return parsed env overrides and resolved capability flags for telemetry."""
    fk = bool(fast_kernels) and not _legacy_disabled(LEGACY_FAST_KERNELS)
    eff_v1 = int(caps) & 0xFFFFFFFF
    eff_v2 = int(caps) if caps_v2 is None else int(caps_v2)
    simdgroup_mode = parse_mode_env(ENV_SIMDGROUP_FLASH)
    family = _select_flash_family(eff_v1, simdgroup_mode=simdgroup_mode) if fk else None
    tier_summary = jax_metal_tier_summary(eff_v1, eff_v2)
    return {
        "fast_kernels": fk,
        "caps": hex(eff_v1),
        "caps_v2": hex(eff_v2),
        "tier": tier_summary["tier"],
        "flash_mode": parse_mode_env(ENV_FLASH, legacy_disable_env=LEGACY_FLASH),
        "qkvg_mode": parse_mode_env(ENV_QKVG, legacy_disable_env=LEGACY_QKVG),
        "flash_d16_mode": parse_mode_env(ENV_FLASH_D16),
        "msa_row_flash_mode": parse_mode_env(ENV_MSA_ROW_FLASH),
        "pg4_mode": parse_mode_env(ENV_PG4, legacy_disable_env=LEGACY_PG4),
        "ln_mode": parse_mode_env(ENV_LN, legacy_disable_env=LEGACY_LN),
        "simdgroup_flash_mode": simdgroup_mode,
        "native_batched_ffi_mode": parse_mode_env(ENV_NATIVE_BATCHED_FFI, default="auto"),
        "trimul_fused_ln_mode": parse_mode_env(ENV_TRIMUL_FUSED_LN, default="auto"),
        "pair_trans_nax_mode": parse_mode_env(ENV_PAIR_TRANS_NAX, default="auto"),
        "evo_post_op_mode": parse_mode_env(ENV_EVO_POST_OP, default="auto"),
        "selected_flash_family": family,
        "has_nax": caps_has_nax(eff_v1),
        "has_r2_nax": caps_has_r2_nax(eff_v1),
        "has_simdgroup_flash": caps_has_simdgroup_flash(eff_v1),
        "has_r2_simdgroup_flash": caps_has_r2_simdgroup_flash(eff_v1),
        "has_o2_dbias": caps_has_o2_dbias(eff_v1),
        "has_native_batched_ffi": caps_has_native_batched_ffi(eff_v1),
        "has_super_kernels": caps_has_super_kernels(eff_v1),
        "has_wave5_kernels": caps_has_wave5_kernels(eff_v1),
        "has_drop_res_add_ln": caps_has_drop_res_add_ln(eff_v1),
        "has_tri_mul_v2": caps_has_tri_mul_v2(eff_v1),
        "has_pair_trans_addres": caps_has_pair_trans_addres(eff_v1),
        "has_native_trunk": caps_has_native_trunk(eff_v1),
        "has_evo_trunk_grad": caps_has_evo_trunk_grad(eff_v1),
        "has_flash_ipa": caps_has_flash_ipa(eff_v1),
        "has_flash_kv_only": caps_has_flash_kv_only(eff_v1),
        "has_governor_trunk": caps_has_governor_trunk(eff_v1),
        "has_trimul_out_post": caps_has_trimul_out_post(eff_v1),
        "has_flash_ipa_fused_ln": caps_has_flash_ipa_fused_ln(eff_v1),
        "has_triattn_out_post": caps_has_triattn_out_post(eff_v1),
        "has_ipa_pair_ln_bias": caps_has_ipa_pair_ln_bias(eff_v1),
        "has_t25_yt_tape_m6": caps_has_t25_yt_tape(eff_v1),
        "has_trimul_v3_static_m6": caps_has_trimul_v3_static(eff_v1),
        "has_triattn_mw_m6": caps_has_triattn_mw(eff_v1),
        "has_msa_s2_fused_m6": caps_has_msa_s2_fused(eff_v1),
        "has_monomer_epilogue_m7": caps_has_monomer_epilogue_m7(eff_v1),
        "has_nreal_compact_m7": caps_has_nreal_compact_m7(eff_v1),
        "has_struct_module_m7": caps_has_struct_module_m7(eff_v1),
        "has_template_stack_m7": caps_has_template_stack_m7(eff_v1),
        "has_abi_v2_ext": caps_has_abi_v2_ext(eff_v1),
        "has_direct_arena_m7": caps_has_direct_arena_m7(eff_v2),
        "has_lowercache_m7": caps_has_lowercache_m7(eff_v2),
        "has_pool_rng_m8": caps_has_pool_rng_m8(eff_v2),
        "has_triattn_v2_m8": caps_has_triattn_v2_m8(eff_v2),
        "has_trimul_post_v3_m8": caps_has_trimul_post_v3_m8(eff_v2),
        "has_prep_tape_m8": caps_has_prep_tape_m8(eff_v2),
        "has_universal_gov_m9": caps_has_universal_gov_m9(eff_v2),
        "has_triattn_strided_dkv_sram_m9": caps_has_triattn_strided_dkv_sram_m9(eff_v2),
        "has_pair_trans_mpp_v2_m9": caps_has_pair_trans_mpp_v2_m9(eff_v2),
        "has_compact_tpl_budget_m9": caps_has_compact_tpl_budget_m9(eff_v2),
        "has_triattn_bwd_mpp_m10": caps_has_triattn_bwd_mpp_m10(eff_v2),
        "has_kv_coop_exact_mpp_m10": caps_has_kv_coop_exact_mpp_m10(eff_v2),
        "has_trimul_slc_mpp_m10": caps_has_trimul_slc_mpp_m10(eff_v2),
        "has_postops_v4_mpp_m10": caps_has_postops_v4_mpp_m10(eff_v2),
        "has_desync_slim_tape_m10": caps_has_desync_slim_tape_m10(eff_v2),
        "has_m11_wave": caps_has_m11_wave(eff_v2),
        "has_portable": caps_has_portable(eff_v1),
        "has_r2_portable": caps_has_r2_portable(eff_v1),
    }


def record_kernel_dispatch(route: str, *, role: str | None = None) -> None:
    """Record a dispatched kernel route (called at trace/lowering time)."""
    with _TELEMETRY_LOCK:
        _KERNEL_COUNTS[route] = _KERNEL_COUNTS.get(route, 0) + 1
        if role:
            _KERNEL_ROLES.add(role)


def record_kernel_fallback(reason: str) -> None:
    """Record a policy/capability/selftest fallback reason for zero-silent-fallback checks."""
    with _TELEMETRY_LOCK:
        _KERNEL_FALLBACKS[reason] = _KERNEL_FALLBACKS.get(reason, 0) + 1


def reset_active_metal_kernels() -> None:
    """Clear recorded kernel dispatch and fallback counters."""
    with _TELEMETRY_LOCK:
        _KERNEL_COUNTS.clear()
        _KERNEL_FALLBACKS.clear()
        _KERNEL_ROLES.clear()


def active_metal_kernels() -> dict[str, Any]:
    """Return a snapshot of Metal kernel routes and fallbacks actually dispatched."""
    with _TELEMETRY_LOCK:
        counts = dict(_KERNEL_COUNTS)
        fallbacks = dict(_KERNEL_FALLBACKS)
        roles = set(_KERNEL_ROLES)

    flash_routes = sorted(
        k for k in counts if k.startswith(("nax_", "simdgroup_"))
    )
    tri_mul: str | None
    if "tri_mul_pg4_ln" in counts:
        tri_mul = "metal_pg4_ln"
    elif "tri_mul_pg4" in counts:
        tri_mul = "metal_pg4"
    elif "tri_mul_v1" in counts:
        tri_mul = "metal_v1"
    elif any(k in fallbacks for k in ("tri_mul_disabled", "no_portable_cap", "fast_kernels_disabled")):
        tri_mul = "stock"
    else:
        tri_mul = None

    return {
        "flash_attn": flash_routes,
        "flash_msa_row": "msa_row" in roles,
        "flash_tri_attn": "tri_attn" in roles,
        "flash_d16": any(k.endswith("_d16") for k in flash_routes),
        "flash_qkvg": any("_qkvg_" in k for k in flash_routes),
        "simdgroup_flash": any(k.startswith("simdgroup_") for k in flash_routes),
        "tri_mul": tri_mul,
        "tri_mul_fused_ln": counts.get("tri_mul_pg4_ln", 0) > 0,
        "pair_transition_nax": counts.get("pair_transition_nax", 0) > 0,
        "haiku_ln": counts.get("haiku_ln", 0) > 0,
        "msacol_nseq1_collapse": counts.get("msacol_nseq1_collapse", 0) > 0,
        "msacol_global_nseq1_collapse": counts.get("msacol_global_nseq1_collapse", 0) > 0,
        "align_impl": get_metal_env("TC2_METAL_ALIGN_IMPL", default="eigh").strip().lower() or "eigh",
        "counts": counts,
        "fallbacks": fallbacks,
    }


def load_cached_selftest(cache_key: Any) -> bool | None:
    """Load a persisted self-test result from `_metal_memory_policy` if available."""
    try:
        mem_policy = importlib.import_module("ariax_formers.metal._metal_memory_policy")
    except Exception:
        return None
    fn = (
        getattr(mem_policy, "load_cached_metal_selftest", None)
        or getattr(mem_policy, "load_selftest_result", None)
        or getattr(mem_policy, "get_cached_selftest", None)
    )
    if not callable(fn):
        return None
    try:
        val = fn(cache_key)
    except Exception:
        return None
    return val if isinstance(val, bool) else None


def store_cached_selftest(cache_key: Any, passed: bool) -> None:
    """Persist a self-test result via `_metal_memory_policy` if available."""
    try:
        mem_policy = importlib.import_module("ariax_formers.metal._metal_memory_policy")
    except Exception:
        return
    fn = (
        getattr(mem_policy, "save_cached_metal_selftest", None)
        or getattr(mem_policy, "store_selftest_result", None)
        or getattr(mem_policy, "set_cached_selftest", None)
    )
    if not callable(fn):
        return
    try:
        fn(cache_key, bool(passed))
    except Exception:
        return
