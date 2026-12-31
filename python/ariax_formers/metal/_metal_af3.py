# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Shared JAX-Metal external FFI loader, primitives, and AlphaFold 3 dispatcher.

Compiles and caches ``libariax_formers_core_metal.dylib`` (all 10 native Metal
C++ engine sources) and ``libariax_formers_jax_metal_ffi.dylib`` (pure C99 /
ObjC++ adapter with zero PyTorch / JAX / MLX / PJRT link dependencies) under
``~/.cache/ariax_formers/jax_metal_ffi/`` and registers
``afm_jax_metal_ffi_dispatch_v1`` into ``libmetal_pjrt_native.dylib`` via
``metaljax_register_external_ffi`` when present (``metaljax 0.11.9+fbc9``).

Module import invariants:
  - ZERO eager ``import jax`` / ``import torch`` / ``import numpy``.
  - ZERO Metal device creation or GPU probes at import time.
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any, Mapping, Sequence

from . import _apple
from . import _metal_dispatch_policy as policy
from . import _metal_memory_policy as mem_policy

# ---------------------------------------------------------------------------
# Pure C99 ABI mirrors matching csrc/jax_metal_ffi/afm_jax_metal_ffi.h
# ---------------------------------------------------------------------------
AFM_JAX_METAL_FFI_ABI_VERSION = 1

AFM_JAX_METAL_OK = 0
AFM_JAX_METAL_ERR_INVALID_ARG = 1
AFM_JAX_METAL_ERR_UNSUPPORTED = 2

AFM_JAX_METAL_DTYPE_FP32 = 0
AFM_JAX_METAL_DTYPE_FP16 = 1
AFM_JAX_METAL_DTYPE_BF16 = 2
AFM_JAX_METAL_DTYPE_I32 = 3
AFM_JAX_METAL_DTYPE_U8 = 4

AFM_JAX_METAL_TRIATTN_FLAG_ENDING = 1 << 0
AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS = 1 << 1
AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH = 1 << 2
AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE = 1 << 3
AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK = 1 << 4
AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE = 1 << 5
AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE = 1 << 6

AFM_JAX_METAL_GEMM_FLAG_HAS_BIAS = 1 << 0
AFM_JAX_METAL_GEMM_FLAG_HAS_RESIDUAL = 1 << 1
AFM_JAX_METAL_GEMM_FLAG_HAS_GATE = 1 << 2
AFM_JAX_METAL_GEMM_FLAG_GATE_SILU = 1 << 3
AFM_JAX_METAL_GEMM_FLAG_ACT_RELU = 1 << 4
AFM_JAX_METAL_GEMM_FLAG_ACT_SILU = 1 << 5
AFM_JAX_METAL_GEMM_FLAG_HAS_LN = 1 << 6
AFM_JAX_METAL_GEMM_FLAG_HAS_LN_BIAS = 1 << 7

AFM_JAX_METAL_SAPB_FLAG_HAS_BIAS = 1 << 0
AFM_JAX_METAL_SAPB_FLAG_HAS_SEQ_MASK = 1 << 1
AFM_JAX_METAL_SAPB_FLAG_HAS_GATE = 1 << 2
AFM_JAX_METAL_SAPB_FLAG_BIAS_BHLH = 1 << 3
AFM_JAX_METAL_SAPB_FLAG_WRITE_LSE = 1 << 4

AFM_JAX_METAL_TRIMUL_FLAG_INCOMING = 1 << 0
AFM_JAX_METAL_TRIMUL_FLAG_HAS_MASK = 1 << 1
AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN = 1 << 2
AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN_BIAS = 1 << 3
AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN = 1 << 4
AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN_BIAS = 1 << 5
AFM_JAX_METAL_TRIMUL_FLAG_HAS_RESIDUAL = 1 << 6

AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN = 1 << 0
AFM_JAX_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN = 1 << 1
AFM_JAX_METAL_PSWIGLU_FLAG_HAS_RESIDUAL = 1 << 2
AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN_BIAS = 1 << 3

AFM_JAX_METAL_AWATTN_FLAG_SLIDING_WINDOW = 1 << 0
AFM_JAX_METAL_AWATTN_FLAG_HAS_BIAS = 1 << 1
AFM_JAX_METAL_AWATTN_FLAG_BIAS_BHQK = 1 << 2
AFM_JAX_METAL_AWATTN_FLAG_HAS_MASK = 1 << 3
AFM_JAX_METAL_AWATTN_FLAG_HAS_GATE = 1 << 4
AFM_JAX_METAL_AWATTN_FLAG_WRITE_LSE = 1 << 5

AFM_JAX_METAL_HORN_FLAG_HAS_WEIGHTS = 1 << 0
AFM_JAX_METAL_HORN_FLAG_WRITE_ROT = 1 << 1
AFM_JAX_METAL_HORN_FLAG_WRITE_TRANS = 1 << 2

AFM_JAX_METAL_SLOT_ABSENT = 0xFFFF
AFM_JAX_METAL_PF_HEADER_SLOTS = 4
AFM_JAX_METAL_PF_BLOCK_STRIDE = 64
AFM_JAX_METAL_MSA_HEADER_SLOTS = 5
AFM_JAX_METAL_MSA_BLOCK_STRIDE = 69
AFM_JAX_METAL_DTRANS_HEADER_SLOTS = 4
AFM_JAX_METAL_DTRANS_BLOCK_STRIDE = 30

AFM_JAX_METAL_PF_FLAG_HAS_SINGLE = 1 << 0
AFM_JAX_METAL_PF_FLAG_HAS_PAIR_MASK = 1 << 1
AFM_JAX_METAL_PF_FLAG_HAS_SEQ_MASK = 1 << 2
AFM_JAX_METAL_PF_FLAG_TRANS_IS_RELU = 1 << 3
AFM_JAX_METAL_PF_FLAG_SINGLE_IS_RELU = 1 << 4
AFM_JAX_METAL_PF_FLAG_HAS_TA_BIAS_BHLH = 1 << 5
AFM_JAX_METAL_PF_FLAG_PAIR_LN_HAS_BIAS = 1 << 6
AFM_JAX_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7

AFM_JAX_METAL_MSA_STACK_FLAG_HAS_MSA_MASK = 1 << 0
AFM_JAX_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK = 1 << 1
AFM_JAX_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK = 1 << 2
AFM_JAX_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA = 1 << 3
AFM_JAX_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA = 1 << 4
AFM_JAX_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN = 1 << 5
AFM_JAX_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU = 1 << 6
AFM_JAX_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU = 1 << 7
AFM_JAX_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 8

AFM_JAX_METAL_DTRANS_FLAG_HAS_Z = 1 << 0
AFM_JAX_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS = 1 << 1
AFM_JAX_METAL_DTRANS_FLAG_BIAS_BHLL = 1 << 2
AFM_JAX_METAL_DTRANS_FLAG_HAS_SEQ_MASK = 1 << 3

AFM_JAX_METAL_ATTN_BWD_GRAD_DQ = 1 << 0
AFM_JAX_METAL_ATTN_BWD_GRAD_DK = 1 << 1
AFM_JAX_METAL_ATTN_BWD_GRAD_DV = 1 << 2
AFM_JAX_METAL_ATTN_BWD_GRAD_DBIAS = 1 << 3
AFM_JAX_METAL_ATTN_BWD_GRAD_DGATE = 1 << 4

AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DX = 1 << 0
AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_GATE = 1 << 1
AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_VAL = 1 << 2
AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_DOWN = 1 << 3
AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DB_DOWN = 1 << 4
AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_G = 1 << 5
AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_B = 1 << 6

AFM_JAX_METAL_TRIMUL_BWD_GRAD_DZ_IN = 1 << 0
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_A = 1 << 1
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GA = 1 << 2
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_B = 1 << 3
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GB = 1 << 4
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_OUT = 1 << 5
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_G = 1 << 6
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_G = 1 << 7
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_B = 1 << 8
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_G = 1 << 9
AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_B = 1 << 10

AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS = 1 << 0
AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL = 1 << 1
AFM_JAX_METAL_IPA_V2_FLAG_HAS_MASK = 1 << 2
AFM_JAX_METAL_IPA_V2_FLAG_RAW_HEAD_W = 1 << 3
AFM_JAX_METAL_IPA_V2_FLAG_BF16_IO = 1 << 4
AFM_JAX_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE = 1 << 5

AFM_JAX_METAL_IPA_V2_OUT_SCALAR = 1 << 0
AFM_JAX_METAL_IPA_V2_OUT_PTS_LOC = 1 << 1
AFM_JAX_METAL_IPA_V2_OUT_PTS_NORM = 1 << 2
AFM_JAX_METAL_IPA_V2_OUT_PAIR = 1 << 3
AFM_JAX_METAL_IPA_V2_OUT_LSE = 1 << 4

AFM_JAX_METAL_IPA_V2_GRAD_Q_SCALAR = 1 << 0
AFM_JAX_METAL_IPA_V2_GRAD_K_SCALAR = 1 << 1
AFM_JAX_METAL_IPA_V2_GRAD_V_SCALAR = 1 << 2
AFM_JAX_METAL_IPA_V2_GRAD_Q_PTS = 1 << 3
AFM_JAX_METAL_IPA_V2_GRAD_K_PTS = 1 << 4
AFM_JAX_METAL_IPA_V2_GRAD_V_PTS = 1 << 5
AFM_JAX_METAL_IPA_V2_GRAD_ROT = 1 << 6
AFM_JAX_METAL_IPA_V2_GRAD_TRANS = 1 << 7
AFM_JAX_METAL_IPA_V2_GRAD_HEAD_W = 1 << 8
AFM_JAX_METAL_IPA_V2_GRAD_PB = 1 << 9
AFM_JAX_METAL_IPA_V2_GRAD_Z = 1 << 10

AFM_JAX_METAL_SM_HEADER_SLOTS = 5
AFM_JAX_METAL_SM_LAYER_STRIDE = 29

AFM_JAX_METAL_SM_FLAG_HAS_MASK = 1 << 0
AFM_JAX_METAL_SM_FLAG_RAW_HEAD_W = 1 << 1
AFM_JAX_METAL_SM_FLAG_SHARED_WEIGHTS = 1 << 2
AFM_JAX_METAL_SM_FLAG_WRITE_TRAJ = 1 << 3
AFM_JAX_METAL_SM_FLAG_HAS_INIT_FRAME = 1 << 4

ENV_METAL_AF3 = "AFM_METAL_AF3"
ENV_METAL_AF3_CACHE_DIR = "AFM_METAL_JAX_FFI_CACHE_DIR"
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_REGISTER_SYM = b"metaljax_register_external_ffi"

AF3_SUPPORTED_CLASSES: tuple[str, ...] = (
    "PairformerStack",
    "PairformerIteration",
    "MsaModule",
    "DiffusionTransformer",
)

_CORE_MM_REL_PATHS: tuple[str, ...] = (
    "afm_metal_core.mm",
    "afm_metal_caps.mm",
    "engine/afm_metal_pairformer.mm",
    "engine/afm_metal_msa.mm",
    "engine/afm_metal_diffusion.mm",
    "engine/afm_metal_esmc.mm",
    "engine/afm_metal_bwd.mm",
    "engine/afm_metal_ipa_sm.mm",
    "engine/afm_metal_mpnn_sparse.mm",
    "engine/afm_metal_w8.mm",
)

_BUILD_FLAGS: tuple[str, ...] = (
    "-ObjC++",
    "-std=c++20",
    "-O3",
    "-fPIC",
    "-fobjc-arc",
    "-fvisibility=hidden",
    "-dynamiclib",
    "-Wall",
    "-Wextra",
    "-Werror",
)

# ---------------------------------------------------------------------------
# ctypes mirrors for core *_scratch_bytes_v1 (pure CPU math, zero GPU calls)
# ---------------------------------------------------------------------------


class _CAfmMetalSpanV1(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class _CAfmMetalTriMulFullDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("Cm", ctypes.c_uint32),
        ("c_chunk", ctypes.c_uint32),
        ("eps_in", ctypes.c_float),
        ("eps_out", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("z", _CAfmMetalSpanV1),
        ("mask", _CAfmMetalSpanV1),
        ("ln_in_g", _CAfmMetalSpanV1),
        ("ln_in_b", _CAfmMetalSpanV1),
        ("w_a", _CAfmMetalSpanV1),
        ("w_ga", _CAfmMetalSpanV1),
        ("w_b", _CAfmMetalSpanV1),
        ("w_gb", _CAfmMetalSpanV1),
        ("ln_out_g", _CAfmMetalSpanV1),
        ("ln_out_b", _CAfmMetalSpanV1),
        ("w_out", _CAfmMetalSpanV1),
        ("w_g", _CAfmMetalSpanV1),
        ("residual", _CAfmMetalSpanV1),
        ("out", _CAfmMetalSpanV1),
        ("scratch", _CAfmMetalSpanV1),
    ]


class _CAfmMetalPairSwigluDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("M", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("x", _CAfmMetalSpanV1),
        ("ln_gamma", _CAfmMetalSpanV1),
        ("ln_beta", _CAfmMetalSpanV1),
        ("w_gate", _CAfmMetalSpanV1),
        ("w_value", _CAfmMetalSpanV1),
        ("w_down", _CAfmMetalSpanV1),
        ("b_down", _CAfmMetalSpanV1),
        ("residual", _CAfmMetalSpanV1),
        ("out", _CAfmMetalSpanV1),
        ("scratch", _CAfmMetalSpanV1),
    ]


class _CAfmMetalPairformerStackDescV1(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("C_m", ctypes.c_uint32),
        ("H_ta", ctypes.c_uint32),
        ("D_ta", ctypes.c_uint32),
        ("H_z_ff", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("H_s", ctypes.c_uint32),
        ("D_s", ctypes.c_uint32),
        ("H_s_ff", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("n_passes", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("blocks", ctypes.c_void_p),
        ("z_inout", _CAfmMetalSpanV1),
        ("s_inout", _CAfmMetalSpanV1),
        ("pair_mask", _CAfmMetalSpanV1),
        ("seq_mask", _CAfmMetalSpanV1),
        ("workspace", _CAfmMetalSpanV1),
    ]


class _CAfmMetalMsaStackDescV1(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("S", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_m", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("C_o", ctypes.c_uint32),
        ("H_pwa", ctypes.c_uint32),
        ("D_pwa", ctypes.c_uint32),
        ("H_m_ff", ctypes.c_uint32),
        ("C_tm", ctypes.c_uint32),
        ("H_ta", ctypes.c_uint32),
        ("D_ta", ctypes.c_uint32),
        ("H_z_ff", ctypes.c_uint32),
        ("chunk_s", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("opm_eps", ctypes.c_float),
        ("blocks", ctypes.c_void_p),
        ("m_inout", _CAfmMetalSpanV1),
        ("z_inout", _CAfmMetalSpanV1),
        ("msa_mask", _CAfmMetalSpanV1),
        ("pair_mask", _CAfmMetalSpanV1),
        ("seq_mask", _CAfmMetalSpanV1),
        ("workspace", _CAfmMetalSpanV1),
    ]


class _CAfmMetalDiffTransformerDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_a", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("H_ff", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("eps_a", ctypes.c_float),
        ("eps_s", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("reserved1", ctypes.c_uint32),
        ("blocks", ctypes.c_void_p),
        ("a_inout", _CAfmMetalSpanV1),
        ("s_cond", _CAfmMetalSpanV1),
        ("z_or_bias", _CAfmMetalSpanV1),
        ("seq_mask", _CAfmMetalSpanV1),
        ("workspace", _CAfmMetalSpanV1),
    ]


class _CAfmMetalTriAttnBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("q", _CAfmMetalSpanV1),
        ("k", _CAfmMetalSpanV1),
        ("v", _CAfmMetalSpanV1),
        ("pair_bias", _CAfmMetalSpanV1),
        ("mask", _CAfmMetalSpanV1),
        ("gate", _CAfmMetalSpanV1),
        ("out", _CAfmMetalSpanV1),
        ("lse", _CAfmMetalSpanV1),
        ("d_out", _CAfmMetalSpanV1),
        ("d_q", _CAfmMetalSpanV1),
        ("d_k", _CAfmMetalSpanV1),
        ("d_v", _CAfmMetalSpanV1),
        ("d_pair_bias", _CAfmMetalSpanV1),
        ("d_gate", _CAfmMetalSpanV1),
        ("scratch", _CAfmMetalSpanV1),
    ]


class _CAfmMetalSingleApbBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("q", _CAfmMetalSpanV1),
        ("k", _CAfmMetalSpanV1),
        ("v", _CAfmMetalSpanV1),
        ("pair_bias", _CAfmMetalSpanV1),
        ("seq_mask", _CAfmMetalSpanV1),
        ("gate", _CAfmMetalSpanV1),
        ("out", _CAfmMetalSpanV1),
        ("lse", _CAfmMetalSpanV1),
        ("d_out", _CAfmMetalSpanV1),
        ("d_q", _CAfmMetalSpanV1),
        ("d_k", _CAfmMetalSpanV1),
        ("d_v", _CAfmMetalSpanV1),
        ("d_pair_bias", _CAfmMetalSpanV1),
        ("d_gate", _CAfmMetalSpanV1),
        ("scratch", _CAfmMetalSpanV1),
    ]


class _CAfmMetalPairSwigluBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("M", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("chunk_m", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("x", _CAfmMetalSpanV1),
        ("ln_g", _CAfmMetalSpanV1),
        ("ln_b", _CAfmMetalSpanV1),
        ("w_gate", _CAfmMetalSpanV1),
        ("w_val", _CAfmMetalSpanV1),
        ("w_down", _CAfmMetalSpanV1),
        ("d_out", _CAfmMetalSpanV1),
        ("d_x", _CAfmMetalSpanV1),
        ("d_w_gate", _CAfmMetalSpanV1),
        ("d_w_val", _CAfmMetalSpanV1),
        ("d_w_down", _CAfmMetalSpanV1),
        ("d_b_down", _CAfmMetalSpanV1),
        ("d_ln_g", _CAfmMetalSpanV1),
        ("d_ln_b", _CAfmMetalSpanV1),
        ("scratch", _CAfmMetalSpanV1),
    ]


class _CAfmMetalTriMulBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("Cm", ctypes.c_uint32),
        ("c_chunk", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("eps_in", ctypes.c_float),
        ("eps_out", ctypes.c_float),
        ("z_in", _CAfmMetalSpanV1),
        ("mask", _CAfmMetalSpanV1),
        ("ln_in_g", _CAfmMetalSpanV1),
        ("ln_in_b", _CAfmMetalSpanV1),
        ("w_a", _CAfmMetalSpanV1),
        ("w_ga", _CAfmMetalSpanV1),
        ("w_b", _CAfmMetalSpanV1),
        ("w_gb", _CAfmMetalSpanV1),
        ("ln_out_g", _CAfmMetalSpanV1),
        ("ln_out_b", _CAfmMetalSpanV1),
        ("w_out", _CAfmMetalSpanV1),
        ("w_g", _CAfmMetalSpanV1),
        ("d_out", _CAfmMetalSpanV1),
        ("d_z_in", _CAfmMetalSpanV1),
        ("d_w_a", _CAfmMetalSpanV1),
        ("d_w_ga", _CAfmMetalSpanV1),
        ("d_w_b", _CAfmMetalSpanV1),
        ("d_w_gb", _CAfmMetalSpanV1),
        ("d_w_out", _CAfmMetalSpanV1),
        ("d_w_g", _CAfmMetalSpanV1),
        ("d_ln_in_g", _CAfmMetalSpanV1),
        ("d_ln_in_b", _CAfmMetalSpanV1),
        ("d_ln_out_g", _CAfmMetalSpanV1),
        ("d_ln_out_b", _CAfmMetalSpanV1),
        ("scratch", _CAfmMetalSpanV1),
    ]


class _CAfmMetalIpaConfigV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("C_h", ctypes.c_uint32),
        ("N_qp", ctypes.c_uint32),
        ("N_vp", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("logit_scale_scalar", ctypes.c_float),
        ("logit_scale_point", ctypes.c_float),
        ("logit_scale_pair", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _CAfmMetalIpaSizesV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("fwd_ws_bytes", ctypes.c_uint64),
        ("bwd_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class _CAfmMetalStructureModuleDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("C_t", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("C_h", ctypes.c_uint32),
        ("N_qp", ctypes.c_uint32),
        ("N_vp", ctypes.c_uint32),
        ("n_iters", ctypes.c_uint32),
        ("n_weight_layers", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("ln_eps", ctypes.c_float),
        ("ipa_eps", ctypes.c_float),
        ("logit_scale_scalar", ctypes.c_float),
        ("logit_scale_point", ctypes.c_float),
        ("logit_scale_pair", ctypes.c_float),
        ("reserved1", ctypes.c_uint32),
        ("layers", ctypes.c_void_p),
        ("s_in", _CAfmMetalSpanV1),
        ("z", _CAfmMetalSpanV1),
        ("rot_in", _CAfmMetalSpanV1),
        ("trans_in", _CAfmMetalSpanV1),
        ("mask", _CAfmMetalSpanV1),
        ("s_out", _CAfmMetalSpanV1),
        ("rot_out", _CAfmMetalSpanV1),
        ("trans_out", _CAfmMetalSpanV1),
        ("traj_rot", _CAfmMetalSpanV1),
        ("traj_trans", _CAfmMetalSpanV1),
        ("workspace", _CAfmMetalSpanV1),
    ]


# ---------------------------------------------------------------------------
# Global lazy state (zero import-time side effects)
# ---------------------------------------------------------------------------
_LOAD_LOCK = threading.RLock()
_CORE_LIB: ctypes.CDLL | None = None
_FFI_LIB: ctypes.CDLL | None = None
_BUILT_DIR: Path | None = None
_REGISTERED_PLUGIN_KEYS: set[tuple[str, str | None]] = set()
_EXT_FFI_PRIM: Any = None
_EXT_FFI_LOWERED: bool = False
_VJP_FNS: dict[str, Any] = {}


def _align_up_256(n: int) -> int:
    return (int(n) + 255) & ~255


def _locate_csrc_dirs() -> tuple[Path, Path] | None:
    """Locate ``(metal_core, jax_metal_ffi)`` in bundled ``_csrc/`` or repo ``csrc/``."""
    env_core = os.environ.get("AFM_METAL_CORE_DIR", "").strip()
    roots: list[Path] = []
    seen: set[Path] = set()

    def _add_root(candidate: Path) -> None:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)

    if env_core:
        p = Path(env_core).resolve()
        _add_root(p.parent if p.name == "metal_core" else p)

    from ariax_formers.core.paths import find_csrc_root

    discovered = find_csrc_root()
    if discovered is not None:
        _add_root(discovered)

    here = Path(__file__).resolve()
    if len(here.parents) > 1:
        _add_root(here.parent.parent / "_csrc")
    for idx in (3, 2):
        if len(here.parents) > idx:
            _add_root(here.parents[idx] / "csrc")

    for csrc in roots:
        core_dir = csrc / "metal_core"
        ffi_dir = csrc / "jax_metal_ffi"
        if (
            core_dir.is_dir()
            and ffi_dir.is_dir()
            and (core_dir / "afm_metal_v1.h").is_file()
            and (core_dir / "afm_metal_kernels.metal").is_file()
            and (ffi_dir / "afm_jax_metal_ffi.mm").is_file()
            and (ffi_dir / "afm_jax_metal_ffi.h").is_file()
            and all((core_dir / rel).is_file() for rel in _CORE_MM_REL_PATHS)
        ):
            return core_dir, ffi_dir
    return None


def _default_cache_root() -> Path:
    override = os.environ.get(ENV_METAL_AF3_CACHE_DIR, "").strip()
    if override:
        return Path(override).expanduser()
    from ariax_formers.core import env as afm_env

    return Path(afm_env.cache_root()) / "jax_metal_ffi"


def _compute_sources_sha256(core_dir: Path, ffi_dir: Path) -> str:
    h = hashlib.sha256()
    h.update(platform.machine().encode("utf-8"))
    h.update(b"\0")
    for fl in _BUILD_FLAGS:
        h.update(fl.encode("utf-8"))
        h.update(b"\0")
    files: list[Path] = []
    files.extend(sorted(core_dir.glob("*.h")))
    files.extend(core_dir / rel for rel in _CORE_MM_REL_PATHS)
    files.extend(sorted(core_dir.glob("*.metal")))
    kdir = core_dir / "kernels"
    if kdir.is_dir():
        files.extend(sorted(kdir.glob("*.metal")))
    files.append(ffi_dir / "afm_jax_metal_ffi.h")
    files.append(ffi_dir / "afm_jax_metal_ffi.mm")
    for fpath in files:
        if not fpath.is_file():
            continue
        h.update(str(fpath.name).encode("utf-8"))
        h.update(b"\0")
        h.update(fpath.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def build_jax_metal_ffi_dylibs(
    *,
    cache_root: Path | None = None,
    force_rebuild: bool = False,
) -> tuple[Path, Path]:
    """Compile and cache ``(core_dylib, ffi_dylib)`` using ``clang++`` (zero torch/jax)."""
    if sys.platform != "darwin":
        raise RuntimeError("JAX-Metal external FFI requires macOS on Apple Silicon")
    dirs = _locate_csrc_dirs()
    if dirs is None:
        raise FileNotFoundError("Could not locate csrc/metal_core and csrc/jax_metal_ffi sources")
    core_dir, ffi_dir = dirs
    clangxx = shutil.which("clang++")
    if not clangxx:
        raise RuntimeError("clang++ not found on PATH; install Xcode Command Line Tools")

    digest = _compute_sources_sha256(core_dir, ffi_dir)
    root = _default_cache_root() if cache_root is None else Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    target_dir = root / digest
    core_dylib = target_dir / "libariax_formers_core_metal.dylib"
    ffi_dylib = target_dir / "libariax_formers_jax_metal_ffi.dylib"

    if not force_rebuild and core_dylib.is_file() and ffi_dylib.is_file():
        return core_dylib, ffi_dylib

    lock_path = root / f".{digest}.lock"
    with open(lock_path, "a+") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if not force_rebuild and core_dylib.is_file() and ffi_dylib.is_file():
                return core_dylib, ffi_dylib
            stage_dir = Path(tempfile.mkdtemp(prefix=f".build-{digest}-", dir=str(root)))
            try:
                st_core = stage_dir / core_dylib.name
                st_ffi = stage_dir / ffi_dylib.name
                core_cmd = [
                    clangxx,
                    *_BUILD_FLAGS,
                    "-install_name",
                    "@rpath/libariax_formers_core_metal.dylib",
                    "-I",
                    str(core_dir),
                    *[str(core_dir / rel) for rel in _CORE_MM_REL_PATHS],
                    "-framework",
                    "Metal",
                    "-framework",
                    "Foundation",
                    "-o",
                    str(st_core),
                ]
                res_core = subprocess.run(core_cmd, capture_output=True, text=True, check=False)
                if res_core.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile libariax_formers_core_metal.dylib:\n{res_core.stderr}"
                    )
                ffi_cmd = [
                    clangxx,
                    *_BUILD_FLAGS,
                    "-install_name",
                    "@rpath/libariax_formers_jax_metal_ffi.dylib",
                    "-I",
                    str(ffi_dir),
                    "-I",
                    str(core_dir),
                    str(ffi_dir / "afm_jax_metal_ffi.mm"),
                    "-L",
                    str(stage_dir),
                    "-lariax_formers_core_metal",
                    "-Wl,-rpath,@loader_path",
                    "-framework",
                    "Metal",
                    "-framework",
                    "Foundation",
                    "-o",
                    str(st_ffi),
                ]
                res_ffi = subprocess.run(ffi_cmd, capture_output=True, text=True, check=False)
                if res_ffi.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile libariax_formers_jax_metal_ffi.dylib:\n{res_ffi.stderr}"
                    )
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                os.replace(stage_dir, target_dir)
            except Exception:
                shutil.rmtree(stage_dir, ignore_errors=True)
                raise
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    return core_dylib, ffi_dylib


def _ensure_default_kernel_env() -> None:
    dirs = _locate_csrc_dirs()
    if dirs is None:
        return
    core_dir, _ = dirs
    ksrc = core_dir / "afm_metal_kernels.metal"
    kdir = core_dir / "kernels"
    if not os.environ.get("AFM_METAL_KERNEL_SOURCE") and ksrc.is_file():
        os.environ["AFM_METAL_KERNEL_SOURCE"] = str(ksrc)
    if not os.environ.get("AFM_METAL_KERNELS_DIR") and kdir.is_dir():
        os.environ["AFM_METAL_KERNELS_DIR"] = str(kdir)


def _bind_core_scratch_fns(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.afm_metal_trimul_full_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalTriMulFullDescV1)]
    lib.afm_metal_trimul_full_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_pair_swiglu_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalPairSwigluDescV1)]
    lib.afm_metal_pair_swiglu_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_pairformer_workspace_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalPairformerStackDescV1)]
    lib.afm_metal_pairformer_workspace_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_msa_stack_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalMsaStackDescV1)]
    lib.afm_metal_msa_stack_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_diff_transformer_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalDiffTransformerDescV1)]
    lib.afm_metal_diff_transformer_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_triattn_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalTriAttnBwdDescV1)]
    lib.afm_metal_triattn_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_single_apb_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalSingleApbBwdDescV1)]
    lib.afm_metal_single_apb_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalPairSwigluBwdDescV1)]
    lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_trimul_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(_CAfmMetalTriMulBwdDescV1)]
    lib.afm_metal_trimul_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_ipa_sizes_v2.argtypes = [
        ctypes.POINTER(_CAfmMetalIpaConfigV2),
        ctypes.POINTER(_CAfmMetalIpaSizesV2),
    ]
    lib.afm_metal_ipa_sizes_v2.restype = ctypes.c_int
    lib.afm_metal_structure_module_scratch_bytes_v1.argtypes = [
        ctypes.POINTER(_CAfmMetalStructureModuleDescV1),
    ]
    lib.afm_metal_structure_module_scratch_bytes_v1.restype = ctypes.c_uint64
    return lib


def _bind_ffi_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.afm_jax_metal_ffi_api_version.argtypes = []
    lib.afm_jax_metal_ffi_api_version.restype = ctypes.c_uint32
    lib.afm_jax_metal_ffi_last_error_v1.argtypes = []
    lib.afm_jax_metal_ffi_last_error_v1.restype = ctypes.c_char_p
    lib.afm_jax_metal_ffi_init_v1.argtypes = [ctypes.c_void_p]
    lib.afm_jax_metal_ffi_init_v1.restype = ctypes.c_int
    lib.afm_jax_metal_ffi_register_with_metaljax_v1.argtypes = [ctypes.c_void_p]
    lib.afm_jax_metal_ffi_register_with_metaljax_v1.restype = ctypes.c_int
    return lib


def ensure_jax_metal_ffi_loaded(*, cache_root: Path | None = None) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Build (if needed) and load ``(core_lib, ffi_lib)`` via ``ctypes`` (zero torch/jax)."""
    global _CORE_LIB, _FFI_LIB, _BUILT_DIR
    with _LOAD_LOCK:
        if _CORE_LIB is not None and _FFI_LIB is not None:
            return _CORE_LIB, _FFI_LIB
        _ensure_default_kernel_env()
        core_path, ffi_path = build_jax_metal_ffi_dylibs(cache_root=cache_root)
        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
        core_lib = _bind_core_scratch_fns(ctypes.CDLL(str(core_path), mode=rtld_global))
        ffi_lib = _bind_ffi_lib(ctypes.CDLL(str(ffi_path)))
        ver = int(ffi_lib.afm_jax_metal_ffi_api_version())
        if ver != AFM_JAX_METAL_FFI_ABI_VERSION:
            raise RuntimeError(
                f"Unexpected afm_jax_metal_ffi ABI version {ver} (expected {AFM_JAX_METAL_FFI_ABI_VERSION})"
            )
        _CORE_LIB = core_lib
        _FFI_LIB = ffi_lib
        _BUILT_DIR = core_path.parent
        return core_lib, ffi_lib


def _plugin_has_external_ffi_symbol(dylib_path: str | None) -> bool:
    if not dylib_path or not os.path.isfile(dylib_path):
        return False
    # Zero-dlopen Mach-O symbol check first (reuses backend.py helper logic cleanly).
    from . import backend as _metal_backend

    found = _metal_backend._macho_exported_symbols(dylib_path, (_REGISTER_SYM,))
    return _REGISTER_SYM in found


def has_external_ffi_support(*, probe_device: bool = False) -> bool:
    """Return True iff the installed/loaded ``metaljax`` exports ``metaljax_register_external_ffi``.

    Never imports ``jax`` or initializes Metal unless ``probe_device=True``.
    """
    if not _apple._native_apple() or not _apple._plugin_installed():
        return False
    ident = mem_policy.metal_plugin_identity()
    dylib_path = ident.get("dylib_path")
    if dylib_path and os.path.isfile(str(dylib_path)):
        return _plugin_has_external_ffi_symbol(str(dylib_path))
    if probe_device:
        try:
            import jax  # noqa: PLC0415

            jax.devices("metal")
        except Exception:
            return False
        ident = mem_policy.metal_plugin_identity()
        dylib_path = ident.get("dylib_path")
        if dylib_path and os.path.isfile(str(dylib_path)):
            return _plugin_has_external_ffi_symbol(str(dylib_path))
    return False


def is_af3_metal_supported() -> bool:
    """Zero-JAX, zero-GPU check for AF3-JAX Metal FFI readiness."""
    if policy.is_metal_disabled():
        return False
    if policy.get_metal_env(ENV_METAL_AF3, default="1").strip().lower() in _FALSE_VALUES:
        return False
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return False
    prec_ok, _ = policy.is_metal_precision_supported()
    if not prec_ok:
        return False
    if not (_apple._native_apple() and _apple._plugin_installed()):
        return False
    jax_choice = _apple._jax_choice()
    if jax_choice and jax_choice != "metal":
        return False
    if _locate_csrc_dirs() is None:
        return False
    return has_external_ffi_support(probe_device=False)


def ensure_metaljax_external_ffi_registered(*, probe_device: bool = True) -> bool:
    """Build/load FFI dylibs and register ``afm_jax_metal_ffi_dispatch_v1`` with ``metaljax``."""
    if not _apple._native_apple() or not _apple._plugin_installed():
        return False
    if probe_device:
        try:
            import jax  # noqa: PLC0415

            if not _apple.is_metal_backend():
                if not jax.devices("metal"):
                    return False
        except Exception:
            return False
    ident = mem_policy.metal_plugin_identity()
    plugin_path = ident.get("dylib_path")
    if not plugin_path or not os.path.isfile(str(plugin_path)):
        return False
    plugin_path = os.path.realpath(str(plugin_path))
    if not _plugin_has_external_ffi_symbol(plugin_path):
        return False

    key = (plugin_path, ident.get("dylib_sha256"))
    with _LOAD_LOCK:
        if key in _REGISTERED_PLUGIN_KEYS:
            return True
        _, ffi_lib = ensure_jax_metal_ffi_loaded()
        mj_lib = ctypes.CDLL(plugin_path)
        rc = int(ffi_lib.afm_jax_metal_ffi_register_with_metaljax_v1(ctypes.c_void_p(mj_lib._handle)))
        if rc != AFM_JAX_METAL_OK:
            return False
        _REGISTERED_PLUGIN_KEYS.add(key)
        return True


# ---------------------------------------------------------------------------
# Binary backend_config packers (exact C99 struct layouts)
# ---------------------------------------------------------------------------


def pack_triattn_attr(*, flags: int, scale: float = 0.0) -> bytes:
    return struct.pack("<IIIfII", 24, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), float(scale), 0, 0)


def pack_gemm_attr(*, flags: int, eps: float = 1e-5, alpha: float = 1.0) -> bytes:
    return struct.pack("<IIIffI", 24, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), float(eps), float(alpha), 0)


def pack_single_apb_attr(*, flags: int, scale: float = 0.0) -> bytes:
    return struct.pack("<IIIfII", 24, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), float(scale), 0, 0)


def pack_trimul_attr(
    *, flags: int, c_chunk: int = 0, eps_in: float = 1e-5, eps_out: float = 1e-5
) -> bytes:
    return struct.pack(
        "<IIIIffII", 32, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), int(c_chunk), float(eps_in), float(eps_out), 0, 0
    )


def pack_swiglu_attr(*, flags: int, eps: float = 1e-5) -> bytes:
    return struct.pack("<IIIfII", 24, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), float(eps), 0, 0)


def pack_atom_window_attr(*, flags: int, window_radius: int = 0, scale: float = 0.0) -> bytes:
    return struct.pack(
        "<IIIIfIII", 32, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), int(window_radius), float(scale), 0, 0, 0
    )


def pack_horn_align_attr(*, flags: int) -> bytes:
    return struct.pack("<IIII", 16, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), 0)


def pack_pairformer_stack_attr(
    *,
    flags: int,
    dtype_code: int,
    B: int,
    L: int,
    C_z: int,
    C_m: int,
    H_ta: int,
    D_ta: int,
    H_z_ff: int,
    C_s: int,
    H_s: int,
    D_s: int,
    H_s_ff: int,
    n_blocks: int,
    n_passes: int = 1,
    eps: float = 1e-5,
    slot_table: Sequence[int] | None = None,
) -> bytes:
    tbl = list(slot_table) if slot_table is not None else []
    hdr = struct.pack(
        "<17IfII",
        80,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(flags),
        int(dtype_code),
        int(B),
        int(L),
        int(C_z),
        int(C_m),
        int(H_ta),
        int(D_ta),
        int(H_z_ff),
        int(C_s),
        int(H_s),
        int(D_s),
        int(H_s_ff),
        int(n_blocks),
        int(n_passes),
        float(eps),
        AFM_JAX_METAL_PF_HEADER_SLOTS,
        len(tbl),
    )
    if not tbl:
        return hdr
    return hdr + struct.pack(f"<{len(tbl)}H", *(int(x) for x in tbl))


def pack_msa_stack_attr(
    *,
    flags: int,
    dtype_code: int,
    B: int,
    S: int,
    L: int,
    C_m: int,
    C_z: int,
    C_o: int,
    H_pwa: int,
    D_pwa: int,
    H_m_ff: int,
    C_tm: int,
    H_ta: int,
    D_ta: int,
    H_z_ff: int,
    chunk_s: int = 0,
    n_blocks: int = 1,
    eps: float = 1e-5,
    opm_eps: float = 1e-3,
    slot_table: Sequence[int] | None = None,
) -> bytes:
    tbl = list(slot_table) if slot_table is not None else []
    hdr = struct.pack(
        "<19IffI",
        88,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(flags),
        int(dtype_code),
        int(B),
        int(S),
        int(L),
        int(C_m),
        int(C_z),
        int(C_o),
        int(H_pwa),
        int(D_pwa),
        int(H_m_ff),
        int(C_tm),
        int(H_ta),
        int(D_ta),
        int(H_z_ff),
        int(chunk_s),
        int(n_blocks),
        float(eps),
        float(opm_eps),
        len(tbl),
    )
    if not tbl:
        return hdr
    return hdr + struct.pack(f"<{len(tbl)}H", *(int(x) for x in tbl))


def pack_diff_transformer_attr(
    *,
    flags: int,
    dtype_code: int,
    B: int,
    L: int,
    C_a: int,
    C_s: int,
    C_z: int,
    H: int,
    D: int,
    H_ff: int,
    n_blocks: int,
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
    scale: float = 0.0,
    slot_table: Sequence[int] | None = None,
) -> bytes:
    tbl = list(slot_table) if slot_table is not None else []
    hdr = struct.pack(
        "<13IfffII",
        72,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(flags),
        int(dtype_code),
        int(B),
        int(L),
        int(C_a),
        int(C_s),
        int(C_z),
        int(H),
        int(D),
        int(H_ff),
        int(n_blocks),
        float(eps_a),
        float(eps_s),
        float(scale),
        len(tbl),
        0,
    )
    if not tbl:
        return hdr
    return hdr + struct.pack(f"<{len(tbl)}H", *(int(x) for x in tbl))


def pack_triattn_bwd_attr(*, flags: int, scale: float = 0.0, grad_mask: int) -> bytes:
    return struct.pack(
        "<IIIfII", 24, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), float(scale), int(grad_mask), 0
    )


def pack_single_apb_bwd_attr(*, flags: int, scale: float = 0.0, grad_mask: int) -> bytes:
    return struct.pack(
        "<IIIfII", 24, AFM_JAX_METAL_FFI_ABI_VERSION, int(flags), float(scale), int(grad_mask), 0
    )


def pack_swiglu_bwd_attr(
    *, flags: int, chunk_m: int = 0, eps: float = 1e-5, grad_mask: int
) -> bytes:
    return struct.pack(
        "<IIIIfIII",
        32,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(flags),
        int(chunk_m),
        float(eps),
        int(grad_mask),
        0,
        0,
    )


def pack_trimul_bwd_attr(
    *,
    flags: int,
    c_chunk: int = 0,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
    grad_mask: int,
) -> bytes:
    return struct.pack(
        "<IIIIffIIII",
        40,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(flags),
        int(c_chunk),
        float(eps_in),
        float(eps_out),
        int(grad_mask),
        0,
        0,
        0,
    )


def pack_ipa_fwd_v2_attr(
    *,
    B: int,
    N: int,
    H: int,
    C_h: int,
    N_qp: int,
    N_vp: int,
    C_z: int,
    flags: int,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    eps: float = 0.0,
    out_mask: int,
) -> bytes:
    return struct.pack(
        "<10I4fII",
        64,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(B),
        int(N),
        int(H),
        int(C_h),
        int(N_qp),
        int(N_vp),
        int(C_z),
        int(flags),
        float(logit_scale_scalar),
        float(logit_scale_point),
        float(logit_scale_pair),
        float(eps),
        int(out_mask),
        0,
    )


def pack_ipa_bwd_v2_attr(
    *,
    B: int,
    N: int,
    H: int,
    C_h: int,
    N_qp: int,
    N_vp: int,
    C_z: int,
    flags: int,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    eps: float = 0.0,
    grad_mask: int,
) -> bytes:
    return struct.pack(
        "<10I4fII",
        64,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(B),
        int(N),
        int(H),
        int(C_h),
        int(N_qp),
        int(N_vp),
        int(C_z),
        int(flags),
        float(logit_scale_scalar),
        float(logit_scale_point),
        float(logit_scale_pair),
        float(eps),
        int(grad_mask),
        0,
    )


def pack_structure_module_attr(
    *,
    flags: int,
    B: int,
    N: int,
    C_s: int,
    C_z: int,
    C_t: int,
    H: int,
    C_h: int,
    N_qp: int,
    N_vp: int,
    n_iters: int,
    n_weight_layers: int,
    ln_eps: float = 1e-5,
    ipa_eps: float = 0.0,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    slot_table: Sequence[int] | None = None,
) -> bytes:
    tbl = list(slot_table) if slot_table is not None else []
    hdr = struct.pack(
        "<14I5fI",
        80,
        AFM_JAX_METAL_FFI_ABI_VERSION,
        int(flags),
        int(B),
        int(N),
        int(C_s),
        int(C_z),
        int(C_t),
        int(H),
        int(C_h),
        int(N_qp),
        int(N_vp),
        int(n_iters),
        int(n_weight_layers),
        float(ln_eps),
        float(ipa_eps),
        float(logit_scale_scalar),
        float(logit_scale_point),
        float(logit_scale_pair),
        len(tbl),
    )
    if not tbl:
        return hdr
    return hdr + struct.pack(f"<{len(tbl)}H", *(int(x) for x in tbl))


# ---------------------------------------------------------------------------
# Lazy JAX StableHLO custom_call primitive (emits raw backend_config bytes)
# ---------------------------------------------------------------------------


def _dtype_to_code(dtype: Any) -> int | None:
    import jax.numpy as jnp  # noqa: PLC0415

    dt = jnp.dtype(dtype)
    if dt == jnp.float32:
        return AFM_JAX_METAL_DTYPE_FP32
    if dt == jnp.float16:
        return AFM_JAX_METAL_DTYPE_FP16
    if dt == jnp.bfloat16:
        return AFM_JAX_METAL_DTYPE_BF16
    return None


def _ensure_ext_ffi_primitive() -> Any:
    global _EXT_FFI_PRIM, _EXT_FFI_LOWERED
    if _EXT_FFI_PRIM is not None and _EXT_FFI_LOWERED:
        return _EXT_FFI_PRIM
    import jax  # noqa: PLC0415
    from jax._src.core import Primitive  # noqa: PLC0415
    from jax._src.interpreters import mlir as _mlir  # noqa: PLC0415

    with _LOAD_LOCK:
        if _EXT_FFI_PRIM is None:
            prim = Primitive("afm_metal_ext_ffi")
            prim.multiple_results = True

            def _abstract_eval(*_args: Any, out_specs: tuple[tuple[tuple[int, ...], Any], ...], target_name: str, backend_config: bytes) -> list[Any]:
                del target_name, backend_config
                return [jax.core.ShapedArray(tuple(int(d) for d in shp), dt) for shp, dt in out_specs]

            prim.def_abstract_eval(_abstract_eval)
            _EXT_FFI_PRIM = prim

        if not _EXT_FFI_LOWERED:
            def _lower(
                ctx: Any,
                *operands: Any,
                out_specs: tuple[tuple[tuple[int, ...], Any], ...],
                target_name: str,
                backend_config: bytes,
            ) -> Any:
                del out_specs
                result_types = [_mlir.aval_to_ir_type(ctx.module_context, a) for a in ctx.avals_out]
                return _mlir.custom_call(
                    target_name,
                    result_types=result_types,
                    operands=list(operands),
                    backend_config=backend_config,
                    api_version=2,
                ).results

            _mlir.register_lowering(_EXT_FFI_PRIM, _lower, platform="metal")
            _EXT_FFI_LOWERED = True
        return _EXT_FFI_PRIM


def ext_ffi_call(
    target_name: str,
    operands: Sequence[Any],
    out_specs: Sequence[tuple[tuple[int, ...], Any]],
    backend_config: bytes,
    *,
    register: bool = True,
) -> tuple[Any, ...]:
    """Invoke a registered ``afm_metal_ffi.*`` StableHLO custom_call on Metal."""
    if register and not ensure_metaljax_external_ffi_registered(probe_device=True):
        raise RuntimeError(
            f"{target_name} requires metaljax exporting metaljax_register_external_ffi"
        )
    prim = _ensure_ext_ffi_primitive()
    import jax.numpy as jnp  # noqa: PLC0415

    norm_specs = tuple((tuple(int(d) for d in shp), jnp.dtype(dt)) for shp, dt in out_specs)
    res = prim.bind(
        *operands,
        out_specs=norm_specs,
        target_name=str(target_name),
        backend_config=bytes(backend_config),
    )
    return tuple(res)


# ---------------------------------------------------------------------------
# Exact scratch-byte helpers (uses core dylib pure-CPU planner when loaded)
# ---------------------------------------------------------------------------


def _elem_bytes(dtype_code: int) -> int:
    return 4 if dtype_code == AFM_JAX_METAL_DTYPE_FP32 else 2


def _scratch_pad_256(nbytes: int) -> int:
    if nbytes <= 0:
        return 256
    return _align_up_256(int(nbytes) + 256)


def _trimul_scratch_bytes(B: int, L: int, C: int, Cm: int, dtype_code: int, flags: int, c_chunk: int = 0) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalTriMulFullDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype = dtype_code
    d.flags = flags
    d.B, d.L, d.C, d.Cm, d.c_chunk = B, L, C, Cm, c_chunk
    n = int(core_lib.afm_metal_trimul_full_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError(f"Invalid trimul_full geometry (B={B}, L={L}, C={C}, Cm={Cm})")
    return _scratch_pad_256(n)


def _pair_swiglu_scratch_bytes(M: int, C: int, H: int, dtype_code: int, flags: int) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalPairSwigluDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype = dtype_code
    d.flags = flags
    d.M, d.C, d.H = M, C, H
    n = int(core_lib.afm_metal_pair_swiglu_scratch_bytes_v1(ctypes.byref(d)))
    return _scratch_pad_256(n) if n > 0 else 0


def _pairformer_scratch_bytes(
    *,
    B: int,
    L: int,
    C_z: int,
    C_m: int,
    H_ta: int,
    D_ta: int,
    H_z_ff: int,
    C_s: int,
    H_s: int,
    D_s: int,
    H_s_ff: int,
    n_blocks: int,
    n_passes: int,
    dtype_code: int,
    flags: int,
    eps: float,
) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalPairformerStackDescV1()
    d.abi_version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.struct_size = ctypes.sizeof(d)
    d.B, d.L, d.C_z, d.C_m = B, L, C_z, C_m
    d.H_ta, d.D_ta, d.H_z_ff = H_ta, D_ta, H_z_ff
    d.C_s, d.H_s, d.D_s, d.H_s_ff = C_s, H_s, D_s, H_s_ff
    d.n_blocks, d.n_passes = n_blocks, n_passes
    d.dtype, d.flags, d.eps = dtype_code, flags, float(eps)
    d.blocks = None
    n = int(core_lib.afm_metal_pairformer_workspace_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError("Unsupported pairformer_stack configuration for Metal")
    return _scratch_pad_256(n)


def _msa_stack_scratch_bytes(
    *,
    B: int,
    S: int,
    L: int,
    C_m: int,
    C_z: int,
    C_o: int,
    H_pwa: int,
    D_pwa: int,
    H_m_ff: int,
    C_tm: int,
    H_ta: int,
    D_ta: int,
    H_z_ff: int,
    chunk_s: int,
    n_blocks: int,
    dtype_code: int,
    flags: int,
    eps: float,
    opm_eps: float,
) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalMsaStackDescV1()
    d.abi_version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.struct_size = ctypes.sizeof(d)
    d.B, d.S, d.L = B, S, L
    d.C_m, d.C_z, d.C_o = C_m, C_z, C_o
    d.H_pwa, d.D_pwa, d.H_m_ff = H_pwa, D_pwa, H_m_ff
    d.C_tm, d.H_ta, d.D_ta, d.H_z_ff = C_tm, H_ta, D_ta, H_z_ff
    d.chunk_s, d.n_blocks = chunk_s, n_blocks
    d.dtype, d.flags = dtype_code, flags
    d.eps, d.opm_eps = float(eps), float(opm_eps)
    d.blocks = None
    n = int(core_lib.afm_metal_msa_stack_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError("Unsupported msa_stack configuration for Metal")
    return _scratch_pad_256(n)


def _diff_transformer_scratch_bytes(
    *,
    B: int,
    L: int,
    C_a: int,
    C_s: int,
    C_z: int,
    H: int,
    D: int,
    H_ff: int,
    n_blocks: int,
    dtype_code: int,
    flags: int,
    eps_a: float,
    eps_s: float,
    scale: float,
) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalDiffTransformerDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype, d.flags = dtype_code, flags
    d.B, d.L, d.C_a, d.C_s, d.C_z = B, L, C_a, C_s, C_z
    d.H, d.D, d.H_ff, d.n_blocks = H, D, H_ff, n_blocks
    d.eps_a, d.eps_s, d.scale = float(eps_a), float(eps_s), float(scale)
    d.blocks = None
    n = int(core_lib.afm_metal_diff_transformer_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError("Unsupported diff_transformer configuration for Metal")
    return _scratch_pad_256(n)


def _triattn_bwd_scratch_bytes(B: int, L: int, H: int, D: int, dtype_code: int, flags: int) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalTriAttnBwdDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype, d.flags = dtype_code, flags
    d.B, d.L, d.H, d.D = B, L, H, D
    n = int(core_lib.afm_metal_triattn_bwd_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError(f"Invalid triattn_bwd geometry (B={B}, L={L}, H={H}, D={D})")
    return _scratch_pad_256(n)


def _single_apb_bwd_scratch_bytes(B: int, L: int, H: int, D: int, dtype_code: int, flags: int) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalSingleApbBwdDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype, d.flags = dtype_code, flags
    d.B, d.L, d.H, d.D = B, L, H, D
    n = int(core_lib.afm_metal_single_apb_bwd_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError(f"Invalid single_apb_bwd geometry (B={B}, L={L}, H={H}, D={D})")
    return _scratch_pad_256(n)


def _pair_swiglu_bwd_scratch_bytes(
    M: int, C: int, H: int, dtype_code: int, flags: int, chunk_m: int = 0
) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalPairSwigluBwdDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype, d.flags = dtype_code, flags
    d.M, d.C, d.H, d.chunk_m = M, C, H, chunk_m
    n = int(core_lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError(f"Invalid pair_swiglu_bwd geometry (M={M}, C={C}, H={H})")
    return _scratch_pad_256(n)


def _trimul_bwd_scratch_bytes(
    B: int, L: int, C: int, Cm: int, dtype_code: int, flags: int, c_chunk: int = 0
) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalTriMulBwdDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype, d.flags = dtype_code, flags
    d.B, d.L, d.C, d.Cm, d.c_chunk = B, L, C, Cm, c_chunk
    n = int(core_lib.afm_metal_trimul_bwd_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError(f"Invalid trimul_bwd geometry (B={B}, L={L}, C={C}, Cm={Cm})")
    return _scratch_pad_256(n)


def _ipa_v2_sizes(
    *,
    B: int,
    N: int,
    H: int,
    C_h: int,
    N_qp: int,
    N_vp: int,
    C_z: int,
    flags: int,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    eps: float = 0.0,
) -> tuple[int, int]:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    cfg = _CAfmMetalIpaConfigV2()
    cfg.struct_bytes = ctypes.sizeof(cfg)
    cfg.version = AFM_JAX_METAL_FFI_ABI_VERSION
    cfg.B, cfg.N, cfg.H, cfg.C_h = B, N, H, C_h
    cfg.N_qp, cfg.N_vp, cfg.C_z, cfg.flags = N_qp, N_vp, C_z, flags
    cfg.logit_scale_scalar = float(logit_scale_scalar)
    cfg.logit_scale_point = float(logit_scale_point)
    cfg.logit_scale_pair = float(logit_scale_pair)
    cfg.eps = float(eps)
    sz = _CAfmMetalIpaSizesV2()
    sz.struct_bytes = ctypes.sizeof(sz)
    rc = int(core_lib.afm_metal_ipa_sizes_v2(ctypes.byref(cfg), ctypes.byref(sz)))
    if rc != AFM_JAX_METAL_OK:
        raise ValueError(f"Invalid Flash-IPA v2 config (rc={rc})")
    fwd_ws = 0 if int(sz.fwd_ws_bytes) == 0 else _scratch_pad_256(int(sz.fwd_ws_bytes))
    bwd_ws = 0 if int(sz.bwd_ws_bytes) == 0 else _scratch_pad_256(int(sz.bwd_ws_bytes))
    return fwd_ws, bwd_ws


def _structure_module_scratch_bytes(
    *,
    B: int,
    N: int,
    C_s: int,
    C_z: int,
    C_t: int,
    H: int,
    C_h: int,
    N_qp: int,
    N_vp: int,
    n_iters: int,
    n_weight_layers: int,
    flags: int,
    ln_eps: float = 1e-5,
    ipa_eps: float = 0.0,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
) -> int:
    core_lib, _ = ensure_jax_metal_ffi_loaded()
    d = _CAfmMetalStructureModuleDescV1()
    d.struct_bytes = ctypes.sizeof(d)
    d.version = AFM_JAX_METAL_FFI_ABI_VERSION
    d.dtype = AFM_JAX_METAL_DTYPE_FP32
    d.flags = flags
    d.B, d.N, d.C_s, d.C_z, d.C_t = B, N, C_s, C_z, C_t
    d.H, d.C_h, d.N_qp, d.N_vp = H, C_h, N_qp, N_vp
    d.n_iters, d.n_weight_layers = n_iters, n_weight_layers
    d.ln_eps, d.ipa_eps = float(ln_eps), float(ipa_eps)
    d.logit_scale_scalar = float(logit_scale_scalar)
    d.logit_scale_point = float(logit_scale_point)
    d.logit_scale_pair = float(logit_scale_pair)
    d.layers = None
    n = int(core_lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(d)))
    if n <= 0:
        raise ValueError("Unsupported structure_module_fwd configuration for Metal")
    return _scratch_pad_256(n)


# ---------------------------------------------------------------------------
# High-level single-op JAX-Metal wrappers (used by AF3 and live GPU tests)
# ---------------------------------------------------------------------------


def metal_triattn_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    pair_bias: Any | None = None,
    mask: Any | None = None,
    gate: Any | None = None,
    ending: bool = False,
    bias_bhlh: bool = False,
    bias_transpose: bool = False,
    scale: float = 0.0,
    write_lse: bool = False,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    dt = q.dtype
    empty = jnp.empty((0,), dtype=dt)
    flags = 0
    if ending:
        flags |= AFM_JAX_METAL_TRIATTN_FLAG_ENDING
    if pair_bias is not None:
        flags |= AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS
        if bias_bhlh:
            flags |= AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH
        if bias_transpose:
            flags |= AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE
    if mask is not None:
        flags |= AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK
    if gate is not None:
        flags |= AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE
    if write_lse:
        flags |= AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE

    ops = [
        q,
        k.astype(dt),
        v.astype(dt),
        empty if pair_bias is None else pair_bias.astype(dt),
        jnp.empty((0,), dtype=jnp.float32) if mask is None else mask.astype(jnp.float32),
        empty if gate is None else gate.astype(dt),
    ]
    B, L, _, H, _D = q.shape
    out_specs: list[tuple[tuple[int, ...], Any]] = [(tuple(q.shape), dt)]
    if write_lse:
        out_specs.append(((B, L, L, H), jnp.float32))
    res = ext_ffi_call(
        "afm_metal_ffi.triattn_fwd_v1",
        ops,
        out_specs,
        pack_triattn_attr(flags=flags, scale=scale),
    )
    return res if write_lse else res[0]


def metal_gemm(
    x: Any,
    w: Any,
    *,
    bias: Any | None = None,
    residual: Any | None = None,
    gate: Any | None = None,
    gate_silu: bool = False,
    act_relu: bool = False,
    act_silu: bool = False,
    ln_gamma: Any | None = None,
    ln_beta: Any | None = None,
    eps: float = 1e-5,
    alpha: float = 1.0,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    dt = x.dtype
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w.shape[0])
    flags = 0
    if bias is not None:
        flags |= AFM_JAX_METAL_GEMM_FLAG_HAS_BIAS
    if residual is not None:
        flags |= AFM_JAX_METAL_GEMM_FLAG_HAS_RESIDUAL
    if gate is not None:
        flags |= AFM_JAX_METAL_GEMM_FLAG_HAS_GATE
        if gate_silu:
            flags |= AFM_JAX_METAL_GEMM_FLAG_GATE_SILU
    if act_relu:
        flags |= AFM_JAX_METAL_GEMM_FLAG_ACT_RELU
    if act_silu:
        flags |= AFM_JAX_METAL_GEMM_FLAG_ACT_SILU
    if ln_gamma is not None:
        flags |= AFM_JAX_METAL_GEMM_FLAG_HAS_LN
        if ln_beta is not None:
            flags |= AFM_JAX_METAL_GEMM_FLAG_HAS_LN_BIAS
    empty = jnp.empty((0,), dtype=dt)
    empty_f32 = jnp.empty((0,), dtype=jnp.float32)
    ops = [
        x,
        w.astype(dt),
        empty if bias is None else bias.astype(dt),
        empty if residual is None else residual.astype(dt),
        empty if gate is None else gate.astype(dt),
        empty_f32 if ln_gamma is None else ln_gamma.astype(jnp.float32),
        empty_f32 if ln_beta is None else ln_beta.astype(jnp.float32),
    ]
    out_specs: list[tuple[tuple[int, ...], Any]] = [((M, N), dt)]
    if ln_gamma is not None:
        dt_code = _dtype_to_code(dt) or AFM_JAX_METAL_DTYPE_FP32
        out_specs.append(((_scratch_pad_256(M * K * _elem_bytes(dt_code)),), jnp.uint8))
    return ext_ffi_call(
        "afm_metal_ffi.gemm_v1",
        ops,
        out_specs,
        pack_gemm_attr(flags=flags, eps=eps, alpha=alpha),
    )[0]


def metal_single_apb_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    pair_bias: Any | None = None,
    seq_mask: Any | None = None,
    gate: Any | None = None,
    bias_bhlh: bool = False,
    scale: float = 0.0,
    write_lse: bool = False,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    dt = q.dtype
    flags = 0
    if pair_bias is not None:
        flags |= AFM_JAX_METAL_SAPB_FLAG_HAS_BIAS
        if bias_bhlh:
            flags |= AFM_JAX_METAL_SAPB_FLAG_BIAS_BHLH
    if seq_mask is not None:
        flags |= AFM_JAX_METAL_SAPB_FLAG_HAS_SEQ_MASK
    if gate is not None:
        flags |= AFM_JAX_METAL_SAPB_FLAG_HAS_GATE
    if write_lse:
        flags |= AFM_JAX_METAL_SAPB_FLAG_WRITE_LSE
    empty = jnp.empty((0,), dtype=dt)
    ops = [
        q,
        k.astype(dt),
        v.astype(dt),
        empty if pair_bias is None else pair_bias.astype(dt),
        jnp.empty((0,), dtype=jnp.float32) if seq_mask is None else seq_mask.astype(jnp.float32),
        empty if gate is None else gate.astype(dt),
    ]
    B, L, H, _D = q.shape
    out_specs: list[tuple[tuple[int, ...], Any]] = [(tuple(q.shape), dt)]
    if write_lse:
        out_specs.append(((B, L, H), jnp.float32))
    res = ext_ffi_call(
        "afm_metal_ffi.single_apb_fwd_v1",
        ops,
        out_specs,
        pack_single_apb_attr(flags=flags, scale=scale),
    )
    return res if write_lse else res[0]


def metal_trimul_full(
    z: Any,
    w_a: Any,
    w_ga: Any,
    w_b: Any,
    w_gb: Any,
    w_out: Any,
    w_g: Any,
    *,
    incoming: bool = False,
    mask: Any | None = None,
    ln_in_g: Any | None = None,
    ln_in_b: Any | None = None,
    ln_out_g: Any | None = None,
    ln_out_b: Any | None = None,
    residual: Any | None = None,
    c_chunk: int = 0,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    dt = z.dtype
    dt_code = _dtype_to_code(dt)
    if dt_code is None:
        raise TypeError(f"Unsupported dtype {dt} for metal_trimul_full")
    B, L, _, C = (int(x) for x in z.shape)
    Cm = int(w_a.shape[0])
    flags = 0
    if incoming:
        flags |= AFM_JAX_METAL_TRIMUL_FLAG_INCOMING
    if mask is not None:
        flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_MASK
    if ln_in_g is not None:
        flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN
        if ln_in_b is not None:
            flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN_BIAS
    if ln_out_g is not None:
        flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN
        if ln_out_b is not None:
            flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN_BIAS
    if residual is not None:
        flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_RESIDUAL
    sc_bytes = _trimul_scratch_bytes(B, L, C, Cm, dt_code, flags, c_chunk)
    empty = jnp.empty((0,), dtype=dt)
    empty_f32 = jnp.empty((0,), dtype=jnp.float32)
    ops = [
        z,
        empty_f32 if mask is None else mask.astype(jnp.float32),
        empty_f32 if ln_in_g is None else ln_in_g.astype(jnp.float32),
        empty_f32 if ln_in_b is None else ln_in_b.astype(jnp.float32),
        w_a.astype(dt),
        w_ga.astype(dt),
        w_b.astype(dt),
        w_gb.astype(dt),
        empty_f32 if ln_out_g is None else ln_out_g.astype(jnp.float32),
        empty_f32 if ln_out_b is None else ln_out_b.astype(jnp.float32),
        w_out.astype(dt),
        w_g.astype(dt),
        empty if residual is None else residual.astype(dt),
    ]
    return ext_ffi_call(
        "afm_metal_ffi.trimul_full_v1",
        ops,
        [(tuple(z.shape), dt), ((sc_bytes,), jnp.uint8)],
        pack_trimul_attr(flags=flags, c_chunk=c_chunk, eps_in=eps_in, eps_out=eps_out),
    )[0]


def metal_pair_swiglu(
    x: Any,
    w_gate: Any,
    w_value: Any,
    w_down: Any,
    *,
    ln_gamma: Any | None = None,
    ln_beta: Any | None = None,
    b_down: Any | None = None,
    residual: Any | None = None,
    eps: float = 1e-5,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    dt = x.dtype
    dt_code = _dtype_to_code(dt)
    if dt_code is None:
        raise TypeError(f"Unsupported dtype {dt} for metal_pair_swiglu")
    M, C = int(x.shape[0]), int(x.shape[1])
    H = int(w_gate.shape[0])
    flags = 0
    if ln_gamma is not None:
        flags |= AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN
        if ln_beta is not None:
            flags |= AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN_BIAS
    if b_down is not None:
        flags |= AFM_JAX_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN
    if residual is not None:
        flags |= AFM_JAX_METAL_PSWIGLU_FLAG_HAS_RESIDUAL
    sc_bytes = _pair_swiglu_scratch_bytes(M, C, H, dt_code, flags)
    empty = jnp.empty((0,), dtype=dt)
    empty_f32 = jnp.empty((0,), dtype=jnp.float32)
    ops = [
        x,
        empty_f32 if ln_gamma is None else ln_gamma.astype(jnp.float32),
        empty_f32 if ln_beta is None else ln_beta.astype(jnp.float32),
        w_gate.astype(dt),
        w_value.astype(dt),
        w_down.astype(dt),
        empty_f32 if b_down is None else b_down.astype(jnp.float32),
        empty if residual is None else residual.astype(dt),
    ]
    out_specs: list[tuple[tuple[int, ...], Any]] = [(tuple(x.shape), dt)]
    if sc_bytes > 0:
        out_specs.append(((sc_bytes,), jnp.uint8))
    return ext_ffi_call(
        "afm_metal_ffi.pair_swiglu_v1",
        ops,
        out_specs,
        pack_swiglu_attr(flags=flags, eps=eps),
    )[0]


def metal_atom_window_attn(
    q: Any,
    k: Any,
    v: Any,
    *,
    sliding_window: bool = False,
    window_radius: int = 0,
    pair_bias: Any | None = None,
    mask: Any | None = None,
    gate: Any | None = None,
    bias_bhqk: bool = False,
    scale: float = 0.0,
    write_lse: bool = False,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    dt = q.dtype
    flags = 0
    if sliding_window:
        flags |= AFM_JAX_METAL_AWATTN_FLAG_SLIDING_WINDOW
    if pair_bias is not None:
        flags |= AFM_JAX_METAL_AWATTN_FLAG_HAS_BIAS
        if bias_bhqk:
            flags |= AFM_JAX_METAL_AWATTN_FLAG_BIAS_BHQK
    if mask is not None:
        flags |= AFM_JAX_METAL_AWATTN_FLAG_HAS_MASK
    if gate is not None:
        flags |= AFM_JAX_METAL_AWATTN_FLAG_HAS_GATE
    if write_lse:
        flags |= AFM_JAX_METAL_AWATTN_FLAG_WRITE_LSE
    empty = jnp.empty((0,), dtype=dt)
    ops = [
        q,
        k.astype(dt),
        v.astype(dt),
        empty if pair_bias is None else pair_bias.astype(dt),
        jnp.empty((0,), dtype=jnp.float32) if mask is None else mask.astype(jnp.float32),
        empty if gate is None else gate.astype(dt),
    ]
    out_specs: list[tuple[tuple[int, ...], Any]] = [(tuple(q.shape), dt)]
    if write_lse:
        out_specs.append((tuple(int(d) for d in q.shape[:-1]), jnp.float32))
    res = ext_ffi_call(
        "afm_metal_ffi.atom_window_attn_v1",
        ops,
        out_specs,
        pack_atom_window_attr(flags=flags, window_radius=window_radius, scale=scale),
    )
    return res if write_lse else res[0]


def metal_horn_align(
    x_src: Any,
    x_dst: Any,
    *,
    weights: Any | None = None,
    write_rot: bool = False,
    write_trans: bool = False,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    flags = 0
    if weights is not None:
        flags |= AFM_JAX_METAL_HORN_FLAG_HAS_WEIGHTS
    if write_rot:
        flags |= AFM_JAX_METAL_HORN_FLAG_WRITE_ROT
    if write_trans:
        flags |= AFM_JAX_METAL_HORN_FLAG_WRITE_TRANS
    B = int(x_src.shape[0])
    empty_f32 = jnp.empty((0,), dtype=jnp.float32)
    ops = [
        x_src.astype(jnp.float32),
        x_dst.astype(jnp.float32),
        empty_f32 if weights is None else weights.astype(jnp.float32),
    ]
    out_specs: list[tuple[tuple[int, ...], Any]] = [(tuple(x_src.shape), jnp.float32)]
    if write_rot:
        out_specs.append(((B, 3, 3), jnp.float32))
    elif write_trans:
        out_specs.append(((0,), jnp.float32))
    if write_trans:
        out_specs.append(((B, 3), jnp.float32))
    res = ext_ffi_call(
        "afm_metal_ffi.horn_align_v1",
        ops,
        out_specs,
        pack_horn_align_attr(flags=flags),
    )
    if not write_rot and not write_trans:
        return res[0]
    if write_rot and not write_trans:
        return res[0], res[1]
    if not write_rot and write_trans:
        return res[0], res[2]
    return res[0], res[1], res[2]


# ---------------------------------------------------------------------------
# Compact slot-table builders for whole-stack AF3 engines
# ---------------------------------------------------------------------------


class _SlotBuilder:
    def __init__(self) -> None:
        self.operands: list[Any] = []
        self.table: list[int] = []

    def add(self, arr: Any | None, *, dtype: Any | None = None) -> None:
        if arr is None:
            self.table.append(AFM_JAX_METAL_SLOT_ABSENT)
            return
        if dtype is not None:
            arr = arr.astype(dtype)
        idx = len(self.operands)
        if idx >= AFM_JAX_METAL_SLOT_ABSENT:
            raise ValueError("Exceeded maximum 65534 FFI operands")
        self.operands.append(arr)
        self.table.append(idx)


def _add_trimul_slots(
    sb: _SlotBuilder,
    w: Mapping[str, Any],
    *,
    dt: Any,
    f32: Any,
    has_offset: bool,
    swap_ab: bool = False,
) -> None:
    sb.add(w["ln_in_scale"], dtype=f32)
    sb.add(w.get("ln_in_offset") if has_offset else None, dtype=f32)
    if swap_ab:
        sb.add(w["right_p_w"], dtype=dt)
        sb.add(w["right_g_w"], dtype=dt)
        sb.add(w["left_p_w"], dtype=dt)
        sb.add(w["left_g_w"], dtype=dt)
    else:
        sb.add(w["left_p_w"], dtype=dt)
        sb.add(w["left_g_w"], dtype=dt)
        sb.add(w["right_p_w"], dtype=dt)
        sb.add(w["right_g_w"], dtype=dt)
    sb.add(w["ln_out_scale"], dtype=f32)
    sb.add(w.get("ln_out_offset") if has_offset else None, dtype=f32)
    sb.add(w["out_p_w"], dtype=dt)
    sb.add(w["out_g_w"], dtype=dt)


def _add_triattn_slots(
    sb: _SlotBuilder,
    w: Mapping[str, Any] | None,
    *,
    dt: Any,
    f32: Any,
    has_offset: bool,
    has_bias: bool,
) -> None:
    if w is None:
        for _ in range(9):
            sb.add(None)
        return
    sb.add(w["ln_scale"], dtype=f32)
    sb.add(w.get("ln_offset") if has_offset else None, dtype=f32)
    sb.add(w["q_w"], dtype=dt)
    sb.add(w["k_w"], dtype=dt)
    sb.add(w["v_w"], dtype=dt)
    sb.add(w["g_w"], dtype=dt)
    sb.add(w["b_w"], dtype=dt)
    sb.add(w["o_w"], dtype=dt)
    sb.add(w.get("o_b") if has_bias else None, dtype=dt)


def _add_trans_slots(
    sb: _SlotBuilder,
    w: Mapping[str, Any] | None,
    *,
    dt: Any,
    f32: Any,
    has_offset: bool,
    is_relu: bool,
) -> None:
    if w is None:
        for _ in range(7):
            sb.add(None)
        return
    sb.add(w["ln_scale"], dtype=f32)
    sb.add(w.get("ln_offset") if has_offset else None, dtype=f32)
    if is_relu:
        sb.add(w["w_1"], dtype=dt)
        sb.add(None)
        sb.add(w.get("b_1"), dtype=dt)
        sb.add(w["w_2"], dtype=dt)
        sb.add(w.get("b_2"), dtype=dt)
    else:
        sb.add(w["w_a"], dtype=dt)
        sb.add(w["w_b"], dtype=dt)
        sb.add(None)
        sb.add(w["w_out"], dtype=dt)
        sb.add(w.get("b_out"), dtype=f32)


def _add_single_apb_slots(
    sb: _SlotBuilder,
    w: Mapping[str, Any] | None,
    *,
    dt: Any,
    f32: Any,
    has_offset: bool,
    has_q_bias: bool,
    has_o_bias: bool,
) -> None:
    if w is None:
        for _ in range(12):
            sb.add(None)
        return
    sb.add(w["ln_s_scale"], dtype=f32)
    sb.add(w.get("ln_s_offset") if has_offset else None, dtype=f32)
    sb.add(w.get("ln_z_scale"), dtype=f32)
    sb.add(w.get("ln_z_offset") if has_offset else None, dtype=f32)
    sb.add(w["q_w"], dtype=dt)
    sb.add(w["k_w"], dtype=dt)
    sb.add(w["v_w"], dtype=dt)
    sb.add(w["g_w"], dtype=dt)
    sb.add(w.get("q_b") if has_q_bias else None, dtype=dt)
    sb.add(w["z_proj_w"], dtype=dt)
    sb.add(w["o_w"], dtype=dt)
    sb.add(w.get("o_b") if has_o_bias else None, dtype=dt)


def _resolve_eps(cfg: Mapping[str, Any]) -> float:
    raw = cfg.get("ln_eps_f32")
    if raw is None:
        raw = cfg.get("eps_norm")
    return 1e-5 if raw is None else float(raw)


def _resolve_alias_int(cfg: Mapping[str, Any], primary: str, alias: str, default: int) -> int:
    raw = cfg.get(primary)
    if raw is None:
        raw = cfg.get(alias)
    return int(default) if raw is None else int(raw)


def _resolve_trans_hidden(
    cfg: Mapping[str, Any],
    cfg_key: str,
    blocks: Sequence[Mapping[str, Any]],
    blk_key: str,
    *,
    is_relu: bool,
    fallback: int,
    skip_last: bool = False,
) -> int:
    raw = cfg.get(cfg_key)
    if raw is not None:
        val = int(raw)
        if val < 0:
            return 0
        if val > 0:
            return val
    w_keys = ("w_1",) if is_relu else ("w_a", "w_gate")
    n_blk = len(blocks)
    for i, blk in enumerate(blocks):
        if skip_last and i + 1 == n_blk:
            continue
        sub = blk.get(blk_key)
        if isinstance(sub, Mapping):
            for wk in w_keys:
                wt = sub.get(wk)
                if wt is not None and hasattr(wt, "shape") and len(wt.shape) >= 1:
                    dim = int(wt.shape[0])
                    return dim if dim > 0 else 0
    return int(fallback) if int(fallback) > 0 else 0


def _pairformer_ops_from_cfg(
    s_in: Any | None,
    z_in: Any,
    blocks: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    pair_mask: Any | None = None,
    seq_mask: Any | None = None,
) -> tuple[list[Any], list[tuple[tuple[int, ...], Any]], bytes, bool, bool] | None:
    """Validate and pack PairformerStack/PairformerIteration inputs (pure shape/config check)."""
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415

    if not blocks:
        return None
    dt = z_in.dtype
    dt_code = _dtype_to_code(dt)
    if dt_code is None:
        return None
    op_flags = int(cfg.get("op_flags", 0))
    nk = int(cfg.get("norm_kind", pf_ops.AFM_PF_NORM_LN))
    if nk != pf_ops.AFM_PF_NORM_LN:
        return None
    if op_flags & (
        pf_ops.AFM_PF_OP_SKIP_TRIMUL
        | pf_ops.AFM_PF_OP_TRIMUL_HAS_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_ADALN
        | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_GO_BIAS
    ):
        return None
    if op_flags & pf_ops.AFM_PF_OP_TRIATTN_HAS_BIAS:
        for blk in blocks:
            for k in ("ta_start", "ta_end"):
                ta = blk.get(k)
                if isinstance(ta, Mapping) and ta.get("g_b") is not None:
                    return None

    unbatched_z = len(z_in.shape) == 3
    if unbatched_z:
        z_b = z_in[None, ...]
    elif len(z_in.shape) == 4:
        z_b = z_in
    else:
        return None
    B, L, L2, C_z = (int(x) for x in z_b.shape)
    if L != L2 or B <= 0 or L <= 0 or C_z <= 0:
        return None

    has_single = s_in is not None and bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_APB)
    if s_in is not None and not has_single:
        return None
    unbatched_s = False
    if has_single:
        assert s_in is not None
        unbatched_s = len(s_in.shape) == 2
        s_b = s_in[None, ...] if unbatched_s else s_in
        if len(s_b.shape) != 3 or int(s_b.shape[0]) != B or int(s_b.shape[1]) != L:
            return None
        if s_b.dtype != dt:
            return None
        C_s = int(s_b.shape[2])
        if C_s <= 0:
            return None
        H_s = int(cfg.get("H_s", 0))
        D_s = int(cfg.get("D_s", 0))
        if H_s <= 0 or H_s > 32 or D_s <= 0 or D_s > 128:
            return None
    else:
        s_b = None
        C_s, H_s, D_s = 0, 0, 0

    skip_ta = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIATTN)
    H_ta = 0 if skip_ta else int(cfg.get("H_tri", 4))
    D_ta = 0 if skip_ta else int(cfg.get("D_tri", 32))
    if not skip_ta and (H_ta <= 0 or H_ta > 32 or D_ta <= 0 or D_ta > 64):
        return None
    C_m = int(cfg.get("C_z_mid", C_z))
    tf = int(cfg.get("trans_factor", 4))
    is_relu = not bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    H_z_ff = _resolve_trans_hidden(
        cfg, "pair_trans_hidden", blocks, "pair_trans", is_relu=is_relu, fallback=C_z * tf
    )
    H_s_ff = (
        _resolve_trans_hidden(
            cfg, "single_trans_hidden", blocks, "single_trans", is_relu=is_relu, fallback=C_s * tf
        )
        if has_single
        else 0
    )
    if C_m <= 0 or H_z_ff <= 0 or (has_single and H_s_ff <= 0):
        return None
    has_offset = bool(cfg.get("norm_has_offset", False))
    swap_ab = bool(op_flags & pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB)
    end_no_t = bool(op_flags & pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE)
    has_ta_bias = bool(op_flags & pf_ops.AFM_PF_OP_TRIATTN_HAS_BIAS)
    has_q_bias = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_Q_BIAS)
    eps = _resolve_eps(cfg)
    n_blocks = len(blocks)

    pm_b = None
    if pair_mask is not None:
        pm_raw = pair_mask[None, ...] if len(pair_mask.shape) == 2 else pair_mask
        if len(pm_raw.shape) != 3 or int(pm_raw.shape[1]) != L or int(pm_raw.shape[2]) != L:
            return None
        if int(pm_raw.shape[0]) == 1 and B > 1:
            pm_raw = jnp.broadcast_to(pm_raw, (B, L, L))
        elif int(pm_raw.shape[0]) != B:
            return None
        pm_b = (pm_raw > 0).astype(jnp.float32)

    sm_pos = None
    if seq_mask is not None:
        sm_raw = seq_mask[None, ...] if len(seq_mask.shape) == 1 else seq_mask
        if len(sm_raw.shape) != 2 or int(sm_raw.shape[1]) != L:
            return None
        if int(sm_raw.shape[0]) == 1 and B > 1:
            sm_raw = jnp.broadcast_to(sm_raw, (B, L))
        elif int(sm_raw.shape[0]) != B:
            return None
        sm_pos = (sm_raw > 0).astype(jnp.float32)
        outer_sm = sm_pos[:, :, None] * sm_pos[:, None, :]
        pm_b = outer_sm if pm_b is None else (pm_b * outer_sm)

    sm_b = sm_pos if has_single else None

    pf_flags = 0
    if has_single:
        pf_flags |= AFM_JAX_METAL_PF_FLAG_HAS_SINGLE
    if pm_b is not None:
        pf_flags |= AFM_JAX_METAL_PF_FLAG_HAS_PAIR_MASK
    if sm_b is not None:
        pf_flags |= AFM_JAX_METAL_PF_FLAG_HAS_SEQ_MASK
    if is_relu:
        pf_flags |= AFM_JAX_METAL_PF_FLAG_TRANS_IS_RELU | AFM_JAX_METAL_PF_FLAG_SINGLE_IS_RELU
    if has_offset:
        pf_flags |= AFM_JAX_METAL_PF_FLAG_PAIR_LN_HAS_BIAS
    if not skip_ta and end_no_t:
        pf_flags |= AFM_JAX_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE

    sb = _SlotBuilder()
    f32 = jnp.float32
    sb.add(z_b, dtype=dt)
    sb.add(s_b)
    sb.add(pm_b, dtype=f32)
    sb.add(sm_b, dtype=f32)
    for blk in blocks:
        _add_trimul_slots(sb, blk["tm_out"], dt=dt, f32=f32, has_offset=has_offset, swap_ab=False)
        _add_trimul_slots(sb, blk["tm_in"], dt=dt, f32=f32, has_offset=has_offset, swap_ab=swap_ab)
        _add_triattn_slots(sb, None if skip_ta else blk["ta_start"], dt=dt, f32=f32, has_offset=has_offset, has_bias=has_ta_bias)
        _add_triattn_slots(sb, None if skip_ta else blk["ta_end"], dt=dt, f32=f32, has_offset=has_offset, has_bias=has_ta_bias)
        _add_trans_slots(sb, blk["pair_trans"], dt=dt, f32=f32, has_offset=has_offset, is_relu=is_relu)
        _add_single_apb_slots(
            sb, blk.get("single_apb") if has_single else None,
            dt=dt, f32=f32, has_offset=has_offset, has_q_bias=has_q_bias, has_o_bias=False,
        )
        _add_trans_slots(
            sb, blk.get("single_trans") if has_single else None,
            dt=dt, f32=f32, has_offset=has_offset, is_relu=is_relu,
        )

    assert len(sb.table) == AFM_JAX_METAL_PF_HEADER_SLOTS + n_blocks * AFM_JAX_METAL_PF_BLOCK_STRIDE
    sc_bytes = _pairformer_scratch_bytes(
        B=B, L=L, C_z=C_z, C_m=C_m, H_ta=H_ta, D_ta=D_ta, H_z_ff=H_z_ff,
        C_s=C_s, H_s=H_s, D_s=D_s, H_s_ff=H_s_ff,
        n_blocks=n_blocks, n_passes=1, dtype_code=dt_code, flags=pf_flags, eps=eps,
    )
    out_specs: list[tuple[tuple[int, ...], Any]] = [((B, L, L, C_z), dt)]
    if has_single:
        out_specs.append(((B, L, C_s), dt))
    out_specs.append(((sc_bytes,), jnp.uint8))
    bcfg = pack_pairformer_stack_attr(
        flags=pf_flags, dtype_code=dt_code, B=B, L=L, C_z=C_z, C_m=C_m,
        H_ta=H_ta, D_ta=D_ta, H_z_ff=H_z_ff, C_s=C_s, H_s=H_s, D_s=D_s, H_s_ff=H_s_ff,
        n_blocks=n_blocks, n_passes=1, eps=eps, slot_table=sb.table,
    )
    return sb.operands, out_specs, bcfg, unbatched_z, unbatched_s


def metal_pairformer_stack_fwd(
    z_in: Any,
    blocks: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    s_in: Any | None = None,
    pair_mask: Any | None = None,
    seq_mask: Any | None = None,
) -> tuple[Any | None, Any]:
    packed = _pairformer_ops_from_cfg(s_in, z_in, blocks, cfg, pair_mask=pair_mask, seq_mask=seq_mask)
    if packed is None:
        raise ValueError("Unsupported Pairformer configuration for Metal external FFI")
    operands, out_specs, bcfg, unbatched_z, unbatched_s = packed
    res = ext_ffi_call("afm_metal_ffi.pairformer_stack_fwd_v1", operands, out_specs, bcfg)
    z_out = res[0][0] if unbatched_z else res[0]
    if s_in is None:
        return None, z_out
    s_out = res[1][0] if unbatched_s else res[1]
    return s_out, z_out


def metal_msa_stack_fwd(
    m_in: Any,
    z_in: Any,
    blocks: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    msa_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_mask: Any | None = None,
) -> tuple[Any, Any]:
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415

    if not blocks:
        raise ValueError("metal_msa_stack_fwd requires non-empty blocks")
    dt = m_in.dtype
    dt_code = _dtype_to_code(dt)
    if dt_code is None or z_in.dtype != dt:
        raise ValueError("metal_msa_stack_fwd requires matching FP32/FP16/BF16 m_in and z_in")
    op_flags = int(cfg.get("op_flags", 0))
    nk = int(cfg.get("norm_kind", pf_ops.AFM_PF_NORM_LN))
    if nk != pf_ops.AFM_PF_NORM_LN:
        raise ValueError("metal_msa_stack_fwd requires LayerNorm")
    if op_flags & (
        pf_ops.AFM_PF_OP_SKIP_TRIMUL
        | pf_ops.AFM_PF_OP_TRIMUL_HAS_BIAS
    ):
        raise ValueError("Unsupported MsaModule op_flags for Metal")

    unbatched_m = len(m_in.shape) == 3
    m_b = m_in[None, ...] if unbatched_m else m_in
    unbatched_z = len(z_in.shape) == 3
    z_b = z_in[None, ...] if unbatched_z else z_in
    B, S, L, C_m = (int(x) for x in m_b.shape)
    C_z = int(z_b.shape[-1])
    n_blocks = len(blocks)
    skip_last_msa = bool(op_flags & pf_ops.AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE)
    is_relu = not bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    C_o = int(cfg.get("C_opm") or blocks[0]["msa_opm"]["left_w"].shape[0])
    H_pwa = _resolve_alias_int(cfg, "H_m", "H_msa", 8)
    D_pwa = _resolve_alias_int(cfg, "D_m", "D_msa", 32)
    tf = int(cfg.get("trans_factor", 4))
    H_m_ff = _resolve_trans_hidden(
        cfg,
        "msa_trans_hidden",
        blocks,
        "msa_trans",
        is_relu=is_relu,
        fallback=max(1, C_m * tf) if (skip_last_msa and n_blocks == 1) else C_m * tf,
        skip_last=skip_last_msa,
    )
    C_tm = int(cfg.get("C_z_mid", C_z))
    skip_ta = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIATTN)
    H_ta = 0 if skip_ta else int(cfg.get("H_tri", 4))
    D_ta = 0 if skip_ta else int(cfg.get("D_tri", 32))
    H_z_ff = _resolve_trans_hidden(
        cfg, "pair_trans_hidden", blocks, "pair_trans", is_relu=is_relu, fallback=C_z * tf
    )
    if C_o <= 0 or H_pwa <= 0 or D_pwa <= 0 or H_m_ff <= 0 or C_tm <= 0 or H_z_ff <= 0:
        raise ValueError("metal_msa_stack_fwd requires positive channel, head, and FF dimensions")
    if not skip_ta and (H_ta <= 0 or H_ta > 32 or D_ta <= 0 or D_ta > 64):
        raise ValueError("metal_msa_stack_fwd requires 1 <= H_tri <= 32 and 1 <= D_tri <= 64")
    has_offset = bool(cfg.get("norm_has_offset", False))
    swap_ab = bool(op_flags & pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB)
    end_no_t = bool(op_flags & pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE)
    opm_lr_b = bool(op_flags & pf_ops.AFM_PF_OP_OPM_HAS_LR_BIAS)
    opm_out_b = bool(op_flags & pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS)
    has_ta_b = bool(op_flags & pf_ops.AFM_PF_OP_TRIATTN_HAS_BIAS)
    opm_after_pwa = bool(op_flags & pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA)
    opm_bias_after = bool(op_flags & pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN)
    eps = _resolve_eps(cfg)
    opm_eps = float(cfg.get("opm_eps", 1e-3))

    mm_b = None if msa_mask is None else (msa_mask[None, ...] if len(msa_mask.shape) == 2 else msa_mask)
    pm_b = None if pair_mask is None else (pair_mask[None, ...] if len(pair_mask.shape) == 2 else pair_mask)
    sm_b = None if seq_mask is None else (seq_mask[None, ...] if len(seq_mask.shape) == 1 else seq_mask)

    msa_flags = 0
    if mm_b is not None:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_HAS_MSA_MASK
    if pm_b is not None:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK
    if sm_b is not None:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK
    if opm_after_pwa:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA
    if skip_last_msa:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA
    if opm_bias_after:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN
    if is_relu:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU | AFM_JAX_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU
    if not skip_ta and end_no_t:
        msa_flags |= AFM_JAX_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE

    sb = _SlotBuilder()
    f32 = jnp.float32
    sb.add(m_b, dtype=dt)
    sb.add(z_b, dtype=dt)
    sb.add(mm_b, dtype=f32)
    sb.add(pm_b, dtype=f32)
    sb.add(sm_b, dtype=f32)
    for i, blk in enumerate(blocks):
        req_msa = not (skip_last_msa and i + 1 == n_blocks)
        opm = blk["msa_opm"]
        sb.add(opm.get("ln_scale"), dtype=f32)
        sb.add(opm.get("ln_offset") if has_offset else None, dtype=f32)
        sb.add(opm["left_w"], dtype=dt)
        sb.add(opm.get("left_b") if opm_lr_b else None, dtype=dt)
        sb.add(opm["right_w"], dtype=dt)
        sb.add(opm.get("right_b") if opm_lr_b else None, dtype=dt)
        sb.add(opm["out_w"], dtype=dt)
        sb.add(opm.get("out_b") if opm_out_b else None, dtype=dt)
        pwa = blk.get("msa_pwa") if req_msa else None
        if pwa is None:
            for _ in range(9):
                sb.add(None)
        else:
            if pwa.get("g_b") is not None:
                raise ValueError("metal_msa_stack_fwd does not support MSA PWA learned gate bias g_b")
            sb.add(pwa.get("ln_z_scale"), dtype=f32)
            sb.add(pwa.get("ln_z_offset") if has_offset else None, dtype=f32)
            sb.add(pwa["z_proj_w"], dtype=dt)
            sb.add(pwa.get("ln_m_scale"), dtype=f32)
            sb.add(pwa.get("ln_m_offset") if has_offset else None, dtype=f32)
            sb.add(pwa["v_w"], dtype=dt)
            sb.add(pwa["g_w"], dtype=dt)
            sb.add(pwa["o_w"], dtype=dt)
            sb.add(pwa.get("o_b"), dtype=dt)
        _add_trans_slots(sb, blk.get("msa_trans") if req_msa else None, dt=dt, f32=f32, has_offset=has_offset, is_relu=is_relu)
        _add_trimul_slots(sb, blk["tm_out"], dt=dt, f32=f32, has_offset=has_offset, swap_ab=False)
        _add_trimul_slots(sb, blk["tm_in"], dt=dt, f32=f32, has_offset=has_offset, swap_ab=swap_ab)
        if has_ta_b and not skip_ta:
            for ta_k in ("ta_start", "ta_end"):
                ta_w = blk.get(ta_k)
                if isinstance(ta_w, Mapping) and ta_w.get("g_b") is not None:
                    raise ValueError("metal_msa_stack_fwd does not support TriAttn learned gate bias g_b")
        _add_triattn_slots(sb, None if skip_ta else blk["ta_start"], dt=dt, f32=f32, has_offset=has_offset, has_bias=has_ta_b)
        _add_triattn_slots(sb, None if skip_ta else blk["ta_end"], dt=dt, f32=f32, has_offset=has_offset, has_bias=has_ta_b)
        _add_trans_slots(sb, blk["pair_trans"], dt=dt, f32=f32, has_offset=has_offset, is_relu=is_relu)

    assert len(sb.table) == AFM_JAX_METAL_MSA_HEADER_SLOTS + n_blocks * AFM_JAX_METAL_MSA_BLOCK_STRIDE
    sc_bytes = _msa_stack_scratch_bytes(
        B=B, S=S, L=L, C_m=C_m, C_z=C_z, C_o=C_o, H_pwa=H_pwa, D_pwa=D_pwa,
        H_m_ff=H_m_ff, C_tm=C_tm, H_ta=H_ta, D_ta=D_ta, H_z_ff=H_z_ff,
        chunk_s=0, n_blocks=n_blocks, dtype_code=dt_code, flags=msa_flags, eps=eps, opm_eps=opm_eps,
    )
    bcfg = pack_msa_stack_attr(
        flags=msa_flags, dtype_code=dt_code, B=B, S=S, L=L, C_m=C_m, C_z=C_z, C_o=C_o,
        H_pwa=H_pwa, D_pwa=D_pwa, H_m_ff=H_m_ff, C_tm=C_tm, H_ta=H_ta, D_ta=D_ta, H_z_ff=H_z_ff,
        chunk_s=0, n_blocks=n_blocks, eps=eps, opm_eps=opm_eps, slot_table=sb.table,
    )
    res = ext_ffi_call(
        "afm_metal_ffi.msa_stack_fwd_v1",
        sb.operands,
        [((B, S, L, C_m), dt), ((B, L, L, C_z), dt), ((sc_bytes,), jnp.uint8)],
        bcfg,
    )
    m_out = res[0][0] if unbatched_m else res[0]
    z_out = res[1][0] if unbatched_z else res[1]
    return m_out, z_out


def metal_diff_transformer_fwd(
    a_in: Any,
    s_cond: Any,
    blocks: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    z_in: Any | None = None,
    pair_bias_in: Any | None = None,
    seq_mask: Any | None = None,
) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415

    dt = a_in.dtype
    dt_code = _dtype_to_code(dt)
    if dt_code is None:
        raise ValueError(f"Unsupported dtype {dt} for metal_diff_transformer_fwd")
    if s_cond.dtype != dt:
        raise ValueError(
            f"metal_diff_transformer_fwd requires matching s_cond dtype ({s_cond.dtype}) and a_in dtype ({dt})"
        )
    if z_in is not None and z_in.dtype != dt:
        raise ValueError(
            f"metal_diff_transformer_fwd requires matching z_in dtype ({z_in.dtype}) and a_in dtype ({dt})"
        )
    if z_in is None and pair_bias_in is not None and pair_bias_in.dtype != dt:
        raise ValueError(
            f"metal_diff_transformer_fwd requires matching pair_bias_in dtype ({pair_bias_in.dtype}) and a_in dtype ({dt})"
        )
    op_flags = int(cfg.get("op_flags", 0))
    nk = int(cfg.get("norm_kind", pf_ops.AFM_PF_NORM_LN))
    if nk != pf_ops.AFM_PF_NORM_LN or not (op_flags & pf_ops.AFM_PF_OP_SINGLE_ADALN):
        raise ValueError("metal_diff_transformer_fwd requires LN and SINGLE_ADALN")

    unbatched = len(a_in.shape) == 2
    a_b = a_in[None, ...] if unbatched else a_in
    if len(a_b.shape) != 3:
        raise ValueError(f"metal_diff_transformer_fwd expects rank 2 or 3 a_in, got {a_in.shape}")
    B, L, C_a = (int(x) for x in a_b.shape)
    if len(s_cond.shape) == 2:
        sc_b = s_cond[None, ...]
    elif len(s_cond.shape) == 3:
        sc_b = s_cond
    else:
        raise ValueError(f"metal_diff_transformer_fwd expects rank 2 or 3 s_cond, got {s_cond.shape}")
    if int(sc_b.shape[1]) != L:
        raise ValueError(f"s_cond sequence length {sc_b.shape[1]} does not match a_in L={L}")
    if int(sc_b.shape[0]) == 1 and B > 1:
        sc_b = jnp.broadcast_to(sc_b, (B, L, int(sc_b.shape[-1])))
    elif int(sc_b.shape[0]) != B:
        raise ValueError(f"s_cond batch {sc_b.shape[0]} does not match a_in B={B}")
    C_s = int(sc_b.shape[-1])
    if not blocks:
        raise ValueError("metal_diff_transformer_fwd requires non-empty blocks")
    H = int(cfg.get("H_s", 16))
    D = int(cfg.get("D_s", C_a // max(1, H)))
    tf = int(cfg.get("trans_factor", 4))
    H_ff = _resolve_trans_hidden(
        cfg, "single_trans_hidden", blocks, "single_trans", is_relu=False, fallback=C_a * tf
    )
    if H <= 0 or D <= 0 or H_ff <= 0:
        raise ValueError("metal_diff_transformer_fwd requires positive H_s, D_s, and single_trans_hidden")
    eps = _resolve_eps(cfg)
    n_blocks = len(blocks)
    has_q_bias = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_Q_BIAS)
    per_blk_bias = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS)
    has_offset = bool(cfg.get("norm_has_offset", False))

    dt_flags = 0
    C_z = 0
    zb_arg: Any | None = None
    if z_in is not None:
        z_b = z_in[None, ...] if len(z_in.shape) == 3 else z_in
        if int(z_b.shape[0]) == 1 and B > 1:
            z_b = jnp.broadcast_to(z_b, (B, L, L, int(z_b.shape[-1])))
        C_z = int(z_b.shape[-1])
        zb_arg = z_b
        dt_flags |= AFM_JAX_METAL_DTRANS_FLAG_HAS_Z
    elif pair_bias_in is not None:
        pb = pair_bias_in
        if len(pb.shape) == 3:  # [H, L, L]
            if per_blk_bias:
                raise ValueError(
                    "pair_bias_in rank 3 is incompatible with AFM_PF_OP_SINGLE_PER_BLOCK_BIAS"
                )
            if tuple(int(x) for x in pb.shape) != (H, L, L):
                raise ValueError(f"Expected pair_bias_in shape {(H, L, L)}, got {pb.shape}")
            pb = jnp.broadcast_to(pb[None, None, ...], (B, n_blocks, H, L, L))
        elif len(pb.shape) == 4:
            if per_blk_bias:
                if tuple(int(x) for x in pb.shape) != (n_blocks, H, L, L):
                    raise ValueError(
                        f"Expected per-block pair_bias_in shape {(n_blocks, H, L, L)}, got {pb.shape}"
                    )
                pb = jnp.broadcast_to(pb[None, ...], (B, n_blocks, H, L, L))
            else:
                if tuple(int(x) for x in pb.shape[1:]) != (H, L, L) or int(pb.shape[0]) not in (1, B):
                    raise ValueError(
                        f"Expected pair_bias_in shape (1|{B}, {H}, {L}, {L}), got {pb.shape}"
                    )
                pb = jnp.broadcast_to(pb[:, None, ...], (B, n_blocks, H, L, L))
        elif len(pb.shape) == 5:
            if not per_blk_bias:
                raise ValueError(
                    "pair_bias_in rank 5 requires AFM_PF_OP_SINGLE_PER_BLOCK_BIAS"
                )
            if (
                int(pb.shape[0]) != n_blocks
                or int(pb.shape[1]) not in (1, B)
                or tuple(int(x) for x in pb.shape[2:]) != (H, L, L)
            ):
                raise ValueError(
                    f"Expected per-block pair_bias_in shape ({n_blocks}, 1|{B}, {H}, {L}, {L}), got {pb.shape}"
                )
            pb = jnp.transpose(pb, (1, 0, 2, 3, 4))
            if int(pb.shape[0]) == 1 and B > 1:
                pb = jnp.broadcast_to(pb, (B, n_blocks, H, L, L))
        else:
            raise ValueError(f"Unsupported pair_bias_in rank {len(pb.shape)}: shape={pb.shape}")
        zb_arg = pb
        dt_flags |= AFM_JAX_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS | AFM_JAX_METAL_DTRANS_FLAG_BIAS_BHLL

    sm_b = None
    if seq_mask is not None:
        sm_b = jnp.broadcast_to(seq_mask[None, :], (B, L)) if len(seq_mask.shape) == 1 else seq_mask
        dt_flags |= AFM_JAX_METAL_DTRANS_FLAG_HAS_SEQ_MASK

    sb = _SlotBuilder()
    f32 = jnp.float32
    sb.add(a_b, dtype=dt)
    sb.add(sc_b, dtype=dt)
    sb.add(zb_arg, dtype=dt)
    sb.add(sm_b, dtype=f32)
    for blk in blocks:
        sa = blk["single_apb"]
        st_w = blk["single_trans"]
        if sa.get("g_b") is not None:
            raise ValueError("metal_diff_transformer_fwd does not support learned gate bias g_b")
        sb.add(sa.get("adaln_s_ln_scale"), dtype=f32)
        sb.add(sa.get("adaln_s_ln_offset") if has_offset else None, dtype=f32)
        sb.add(sa["adaln_gamma_w"], dtype=dt)
        sb.add(sa.get("adaln_gamma_b"), dtype=dt)
        sb.add(sa["adaln_beta_w"], dtype=dt)
        sb.add(sa.get("adaln_beta_b"), dtype=dt)
        sb.add(sa.get("ln_z_scale") if z_in is not None else None, dtype=f32)
        sb.add(sa.get("ln_z_offset") if (z_in is not None and has_offset) else None, dtype=f32)
        sb.add(sa.get("z_proj_w") if z_in is not None else None, dtype=dt)
        sb.add(sa["q_w"], dtype=dt)
        sb.add(sa.get("q_b") if has_q_bias else None, dtype=dt)
        sb.add(sa["k_w"], dtype=dt)
        sb.add(sa["v_w"], dtype=dt)
        sb.add(sa.get("g_w"), dtype=dt)
        sb.add(sa["o_w"], dtype=dt)
        sb.add(sa.get("o_b"), dtype=dt)
        sb.add(sa["og_w"], dtype=dt)
        sb.add(sa.get("og_b"), dtype=dt)
        sb.add(st_w.get("adaln_s_ln_scale"), dtype=f32)
        sb.add(st_w.get("adaln_s_ln_offset") if has_offset else None, dtype=f32)
        sb.add(st_w["adaln_gamma_w"], dtype=dt)
        sb.add(st_w.get("adaln_gamma_b"), dtype=dt)
        sb.add(st_w["adaln_beta_w"], dtype=dt)
        sb.add(st_w.get("adaln_beta_b"), dtype=dt)
        sb.add(st_w["w_a"], dtype=dt)
        sb.add(st_w["w_b"], dtype=dt)
        sb.add(st_w["w_out"], dtype=dt)
        sb.add(st_w.get("b_out"), dtype=dt)
        sb.add(st_w["og_w"], dtype=dt)
        sb.add(st_w.get("og_b"), dtype=dt)

    assert len(sb.table) == AFM_JAX_METAL_DTRANS_HEADER_SLOTS + n_blocks * AFM_JAX_METAL_DTRANS_BLOCK_STRIDE
    sc_bytes = _diff_transformer_scratch_bytes(
        B=B, L=L, C_a=C_a, C_s=C_s, C_z=C_z, H=H, D=D, H_ff=H_ff,
        n_blocks=n_blocks, dtype_code=dt_code, flags=dt_flags,
        eps_a=eps, eps_s=eps, scale=0.0,
    )
    bcfg = pack_diff_transformer_attr(
        flags=dt_flags, dtype_code=dt_code, B=B, L=L, C_a=C_a, C_s=C_s, C_z=C_z,
        H=H, D=D, H_ff=H_ff, n_blocks=n_blocks,
        eps_a=eps, eps_s=eps, scale=0.0, slot_table=sb.table,
    )
    res = ext_ffi_call(
        "afm_metal_ffi.diff_transformer_fwd_v1",
        sb.operands,
        [((B, L, C_a), dt), ((sc_bytes,), jnp.uint8)],
        bcfg,
    )
    return res[0][0] if unbatched else res[0]


# ---------------------------------------------------------------------------
# Wave 4J jax.custom_vjp wrappers + StructureModule forward
# ---------------------------------------------------------------------------


def _ensure_vjp_fns() -> dict[str, Any]:
    """Lazily construct and cache ``jax.custom_vjp`` callables (zero import-time JAX)."""
    with _LOAD_LOCK:
        if _VJP_FNS:
            return _VJP_FNS
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        # 1. Triangle Attention VJP
        def _triattn_impl(
            q: Any,
            k: Any,
            v: Any,
            pair_bias: Any | None,
            mask: Any | None,
            gate: Any | None,
            ending: bool,
            bias_bhlh: bool,
            bias_transpose: bool,
            scale: float,
        ) -> Any:
            return metal_triattn_fwd(
                q, k, v, pair_bias=pair_bias, mask=mask, gate=gate,
                ending=ending, bias_bhlh=bias_bhlh, bias_transpose=bias_transpose,
                scale=scale, write_lse=False,
            )

        _triattn_cvjp = jax.custom_vjp(_triattn_impl, nondiff_argnums=(6, 7, 8, 9))

        def _triattn_fwd(
            q: Any,
            k: Any,
            v: Any,
            pair_bias: Any | None,
            mask: Any | None,
            gate: Any | None,
            ending: bool,
            bias_bhlh: bool,
            bias_transpose: bool,
            scale: float,
        ) -> tuple[Any, tuple[Any, ...]]:
            out, lse = metal_triattn_fwd(
                q, k, v, pair_bias=pair_bias, mask=mask, gate=gate,
                ending=ending, bias_bhlh=bias_bhlh, bias_transpose=bias_transpose,
                scale=scale, write_lse=True,
            )
            return out, (q, k, v, pair_bias, mask, gate, out, lse)

        def _triattn_bwd(
            ending: bool,
            bias_bhlh: bool,
            bias_transpose: bool,
            scale: float,
            res: tuple[Any, ...],
            g_out: Any,
        ) -> tuple[Any, Any, Any, Any | None, None, Any | None]:
            q, k, v, pair_bias, mask, gate, out, lse = res
            dt = q.dtype
            dt_code = _dtype_to_code(dt)
            if dt_code is None:
                raise TypeError(f"Unsupported dtype {dt} for metal_triattn_vjp")
            B, L, _, H, D = (int(d) for d in q.shape)
            flags = 0
            if ending:
                flags |= AFM_JAX_METAL_TRIATTN_FLAG_ENDING
            if pair_bias is not None:
                flags |= AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS
                if bias_bhlh:
                    flags |= AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH
                if bias_transpose:
                    flags |= AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE
            if mask is not None:
                flags |= AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK
            if gate is not None:
                flags |= AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE
            grad_mask = (
                AFM_JAX_METAL_ATTN_BWD_GRAD_DQ
                | AFM_JAX_METAL_ATTN_BWD_GRAD_DK
                | AFM_JAX_METAL_ATTN_BWD_GRAD_DV
            )
            if pair_bias is not None:
                grad_mask |= AFM_JAX_METAL_ATTN_BWD_GRAD_DBIAS
            if gate is not None:
                grad_mask |= AFM_JAX_METAL_ATTN_BWD_GRAD_DGATE
            sc_bytes = _triattn_bwd_scratch_bytes(B, L, H, D, dt_code, flags)
            empty = jnp.empty((0,), dtype=dt)
            empty_f32 = jnp.empty((0,), dtype=jnp.float32)
            ops = [
                q,
                k.astype(dt),
                v.astype(dt),
                empty if pair_bias is None else pair_bias.astype(dt),
                empty_f32 if mask is None else mask.astype(jnp.float32),
                empty if gate is None else gate.astype(dt),
                out.astype(dt),
                lse.astype(jnp.float32),
                g_out.astype(dt),
            ]
            out_specs = [
                (tuple(int(d) for d in q.shape), dt),
                (tuple(int(d) for d in k.shape), dt),
                (tuple(int(d) for d in v.shape), dt),
                (((0,), dt) if pair_bias is None else (tuple(int(d) for d in pair_bias.shape), dt)),
                (((0,), dt) if gate is None else (tuple(int(d) for d in gate.shape), dt)),
                ((sc_bytes,), jnp.uint8),
            ]
            outs = ext_ffi_call(
                "afm_metal_ffi.triattn_bwd_v1",
                ops,
                out_specs,
                pack_triattn_bwd_attr(flags=flags, scale=scale, grad_mask=grad_mask),
            )
            d_q = outs[0]
            d_k = outs[1].astype(k.dtype)
            d_v = outs[2].astype(v.dtype)
            d_pair_bias = None if pair_bias is None else outs[3].astype(pair_bias.dtype)
            d_gate = None if gate is None else outs[4].astype(gate.dtype)
            return (d_q, d_k, d_v, d_pair_bias, None, d_gate)

        _triattn_cvjp.defvjp(_triattn_fwd, _triattn_bwd)

        # 2. Single-Track AttentionPairBias VJP
        def _sapb_impl(
            q: Any,
            k: Any,
            v: Any,
            pair_bias: Any | None,
            seq_mask: Any | None,
            gate: Any | None,
            bias_bhlh: bool,
            scale: float,
        ) -> Any:
            return metal_single_apb_fwd(
                q, k, v, pair_bias=pair_bias, seq_mask=seq_mask, gate=gate,
                bias_bhlh=bias_bhlh, scale=scale, write_lse=False,
            )

        _sapb_cvjp = jax.custom_vjp(_sapb_impl, nondiff_argnums=(6, 7))

        def _sapb_fwd(
            q: Any,
            k: Any,
            v: Any,
            pair_bias: Any | None,
            seq_mask: Any | None,
            gate: Any | None,
            bias_bhlh: bool,
            scale: float,
        ) -> tuple[Any, tuple[Any, ...]]:
            out, lse = metal_single_apb_fwd(
                q, k, v, pair_bias=pair_bias, seq_mask=seq_mask, gate=gate,
                bias_bhlh=bias_bhlh, scale=scale, write_lse=True,
            )
            return out, (q, k, v, pair_bias, seq_mask, gate, out, lse)

        def _sapb_bwd(
            bias_bhlh: bool,
            scale: float,
            res: tuple[Any, ...],
            g_out: Any,
        ) -> tuple[Any, Any, Any, Any | None, None, Any | None]:
            q, k, v, pair_bias, seq_mask, gate, out, lse = res
            dt = q.dtype
            dt_code = _dtype_to_code(dt)
            if dt_code is None:
                raise TypeError(f"Unsupported dtype {dt} for metal_single_apb_vjp")
            B, L, H, D = (int(d) for d in q.shape)
            flags = 0
            if pair_bias is not None:
                flags |= AFM_JAX_METAL_SAPB_FLAG_HAS_BIAS
                if bias_bhlh:
                    flags |= AFM_JAX_METAL_SAPB_FLAG_BIAS_BHLH
            if seq_mask is not None:
                flags |= AFM_JAX_METAL_SAPB_FLAG_HAS_SEQ_MASK
            if gate is not None:
                flags |= AFM_JAX_METAL_SAPB_FLAG_HAS_GATE
            grad_mask = (
                AFM_JAX_METAL_ATTN_BWD_GRAD_DQ
                | AFM_JAX_METAL_ATTN_BWD_GRAD_DK
                | AFM_JAX_METAL_ATTN_BWD_GRAD_DV
            )
            if pair_bias is not None:
                grad_mask |= AFM_JAX_METAL_ATTN_BWD_GRAD_DBIAS
            if gate is not None:
                grad_mask |= AFM_JAX_METAL_ATTN_BWD_GRAD_DGATE
            sc_bytes = _single_apb_bwd_scratch_bytes(B, L, H, D, dt_code, flags)
            empty = jnp.empty((0,), dtype=dt)
            empty_f32 = jnp.empty((0,), dtype=jnp.float32)
            ops = [
                q,
                k.astype(dt),
                v.astype(dt),
                empty if pair_bias is None else pair_bias.astype(dt),
                empty_f32 if seq_mask is None else seq_mask.astype(jnp.float32),
                empty if gate is None else gate.astype(dt),
                out.astype(dt),
                lse.astype(jnp.float32),
                g_out.astype(dt),
            ]
            out_specs = [
                (tuple(int(d) for d in q.shape), dt),
                (tuple(int(d) for d in k.shape), dt),
                (tuple(int(d) for d in v.shape), dt),
                (((0,), dt) if pair_bias is None else (tuple(int(d) for d in pair_bias.shape), dt)),
                (((0,), dt) if gate is None else (tuple(int(d) for d in gate.shape), dt)),
                ((sc_bytes,), jnp.uint8),
            ]
            outs = ext_ffi_call(
                "afm_metal_ffi.single_apb_bwd_v1",
                ops,
                out_specs,
                pack_single_apb_bwd_attr(flags=flags, scale=scale, grad_mask=grad_mask),
            )
            d_q = outs[0]
            d_k = outs[1].astype(k.dtype)
            d_v = outs[2].astype(v.dtype)
            d_pair_bias = None if pair_bias is None else outs[3].astype(pair_bias.dtype)
            d_gate = None if gate is None else outs[4].astype(gate.dtype)
            return (d_q, d_k, d_v, d_pair_bias, None, d_gate)

        _sapb_cvjp.defvjp(_sapb_fwd, _sapb_bwd)

        # 3. Fused LN + SwiGLU PairTransition VJP
        def _swiglu_impl(
            x: Any,
            w_gate: Any,
            w_value: Any,
            w_down: Any,
            b_down: Any | None,
            ln_gamma: Any | None,
            ln_beta: Any | None,
            eps: float,
            chunk_m: int,
            has_b_down: bool,
        ) -> Any:
            del chunk_m, has_b_down
            return metal_pair_swiglu(
                x, w_gate, w_value, w_down,
                ln_gamma=ln_gamma, ln_beta=ln_beta, b_down=b_down, eps=eps,
            )

        _swiglu_cvjp = jax.custom_vjp(_swiglu_impl, nondiff_argnums=(7, 8, 9))

        def _swiglu_fwd(
            x: Any,
            w_gate: Any,
            w_value: Any,
            w_down: Any,
            b_down: Any | None,
            ln_gamma: Any | None,
            ln_beta: Any | None,
            eps: float,
            chunk_m: int,
            has_b_down: bool,
        ) -> tuple[Any, tuple[Any, ...]]:
            del chunk_m, has_b_down
            out = metal_pair_swiglu(
                x, w_gate, w_value, w_down,
                ln_gamma=ln_gamma, ln_beta=ln_beta, b_down=b_down, eps=eps,
            )
            return out, (x, w_gate, w_value, w_down, ln_gamma, ln_beta, b_down)

        def _swiglu_bwd(
            eps: float,
            chunk_m: int,
            has_b_down: bool,
            res: tuple[Any, ...],
            g_out: Any,
        ) -> tuple[Any, Any, Any, Any, Any | None, Any | None, Any | None]:
            x, w_gate, w_value, w_down, ln_gamma, ln_beta, b_down = res
            dt = x.dtype
            dt_code = _dtype_to_code(dt)
            if dt_code is None:
                raise TypeError(f"Unsupported dtype {dt} for metal_pair_swiglu_vjp")
            M, C = (int(d) for d in x.shape)
            H = int(w_gate.shape[0])
            flags = 0
            if ln_gamma is not None:
                flags |= AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN
                if ln_beta is not None:
                    flags |= AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN_BIAS
            if has_b_down:
                flags |= AFM_JAX_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN
            grad_mask = (
                AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DX
                | AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_GATE
                | AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_VAL
                | AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_DOWN
            )
            if has_b_down:
                grad_mask |= AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DB_DOWN
            if ln_gamma is not None:
                grad_mask |= AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_G
            if ln_beta is not None:
                grad_mask |= AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_B
            sc_bytes = _pair_swiglu_bwd_scratch_bytes(M, C, H, dt_code, flags, chunk_m=chunk_m)
            empty_f32 = jnp.empty((0,), dtype=jnp.float32)
            ops = [
                x,
                empty_f32 if ln_gamma is None else ln_gamma.astype(jnp.float32),
                empty_f32 if ln_beta is None else ln_beta.astype(jnp.float32),
                w_gate.astype(dt),
                w_value.astype(dt),
                w_down.astype(dt),
                g_out.astype(dt),
            ]
            out_specs = [
                ((M, C), dt),
                ((H, C), dt),
                ((H, C), dt),
                ((C, H), dt),
                (((C,), jnp.float32) if has_b_down else ((0,), jnp.float32)),
                (((C,), jnp.float32) if ln_gamma is not None else ((0,), jnp.float32)),
                (((C,), jnp.float32) if ln_beta is not None else ((0,), jnp.float32)),
                ((sc_bytes,), jnp.uint8),
            ]
            outs = ext_ffi_call(
                "afm_metal_ffi.pair_swiglu_bwd_v1",
                ops,
                out_specs,
                pack_swiglu_bwd_attr(flags=flags, chunk_m=chunk_m, eps=eps, grad_mask=grad_mask),
            )
            d_x = outs[0]
            d_w_gate = outs[1].astype(w_gate.dtype)
            d_w_val = outs[2].astype(w_value.dtype)
            d_w_down = outs[3].astype(w_down.dtype)
            d_b_down = None if b_down is None else outs[4].astype(b_down.dtype)
            d_ln_g = None if ln_gamma is None else outs[5].astype(ln_gamma.dtype)
            d_ln_b = None if ln_beta is None else outs[6].astype(ln_beta.dtype)
            return (d_x, d_w_gate, d_w_val, d_w_down, d_b_down, d_ln_g, d_ln_b)

        _swiglu_cvjp.defvjp(_swiglu_fwd, _swiglu_bwd)

        # 4. Full Quarter-Blocked Triangle Multiplication VJP
        def _trimul_impl(
            z: Any,
            w_a: Any,
            w_ga: Any,
            w_b: Any,
            w_gb: Any,
            w_out: Any,
            w_g: Any,
            mask: Any | None,
            ln_in_g: Any | None,
            ln_in_b: Any | None,
            ln_out_g: Any | None,
            ln_out_b: Any | None,
            incoming: bool,
            add_residual: bool,
            c_chunk: int,
            eps_in: float,
            eps_out: float,
        ) -> Any:
            return metal_trimul_full(
                z, w_a, w_ga, w_b, w_gb, w_out, w_g,
                incoming=incoming, mask=mask,
                ln_in_g=ln_in_g, ln_in_b=ln_in_b,
                ln_out_g=ln_out_g, ln_out_b=ln_out_b,
                residual=(z if add_residual else None),
                c_chunk=c_chunk, eps_in=eps_in, eps_out=eps_out,
            )

        _trimul_cvjp = jax.custom_vjp(_trimul_impl, nondiff_argnums=(12, 13, 14, 15, 16))

        def _trimul_fwd(
            z: Any,
            w_a: Any,
            w_ga: Any,
            w_b: Any,
            w_gb: Any,
            w_out: Any,
            w_g: Any,
            mask: Any | None,
            ln_in_g: Any | None,
            ln_in_b: Any | None,
            ln_out_g: Any | None,
            ln_out_b: Any | None,
            incoming: bool,
            add_residual: bool,
            c_chunk: int,
            eps_in: float,
            eps_out: float,
        ) -> tuple[Any, tuple[Any, ...]]:
            out = _trimul_impl(
                z, w_a, w_ga, w_b, w_gb, w_out, w_g,
                mask, ln_in_g, ln_in_b, ln_out_g, ln_out_b,
                incoming, add_residual, c_chunk, eps_in, eps_out,
            )
            return out, (z, w_a, w_ga, w_b, w_gb, w_out, w_g, mask, ln_in_g, ln_in_b, ln_out_g, ln_out_b)

        def _trimul_bwd(
            incoming: bool,
            add_residual: bool,
            c_chunk: int,
            eps_in: float,
            eps_out: float,
            res: tuple[Any, ...],
            g_out: Any,
        ) -> tuple[Any, ...]:
            z, w_a, w_ga, w_b, w_gb, w_out, w_g, mask, ln_in_g, ln_in_b, ln_out_g, ln_out_b = res
            dt = z.dtype
            dt_code = _dtype_to_code(dt)
            if dt_code is None:
                raise TypeError(f"Unsupported dtype {dt} for metal_trimul_vjp")
            B, L, _, C = (int(d) for d in z.shape)
            Cm = int(w_a.shape[0])
            flags = 0
            if incoming:
                flags |= AFM_JAX_METAL_TRIMUL_FLAG_INCOMING
            if mask is not None:
                flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_MASK
            if ln_in_g is not None:
                flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN
                if ln_in_b is not None:
                    flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN_BIAS
            if ln_out_g is not None:
                flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN
                if ln_out_b is not None:
                    flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN_BIAS
            if add_residual:
                flags |= AFM_JAX_METAL_TRIMUL_FLAG_HAS_RESIDUAL
            grad_mask = (
                AFM_JAX_METAL_TRIMUL_BWD_GRAD_DZ_IN
                | AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_A
                | AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GA
                | AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_B
                | AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GB
                | AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_OUT
                | AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_G
            )
            if ln_in_g is not None:
                grad_mask |= AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_G
            if ln_in_b is not None:
                grad_mask |= AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_B
            if ln_out_g is not None:
                grad_mask |= AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_G
            if ln_out_b is not None:
                grad_mask |= AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_B
            sc_bytes = _trimul_bwd_scratch_bytes(B, L, C, Cm, dt_code, flags, c_chunk=c_chunk)
            empty_f32 = jnp.empty((0,), dtype=jnp.float32)
            ops = [
                z,
                empty_f32 if mask is None else mask.astype(jnp.float32),
                empty_f32 if ln_in_g is None else ln_in_g.astype(jnp.float32),
                empty_f32 if ln_in_b is None else ln_in_b.astype(jnp.float32),
                w_a.astype(dt),
                w_ga.astype(dt),
                w_b.astype(dt),
                w_gb.astype(dt),
                empty_f32 if ln_out_g is None else ln_out_g.astype(jnp.float32),
                empty_f32 if ln_out_b is None else ln_out_b.astype(jnp.float32),
                w_out.astype(dt),
                w_g.astype(dt),
                g_out.astype(dt),
            ]
            out_specs = [
                ((B, L, L, C), dt),
                ((Cm, C), dt),
                ((Cm, C), dt),
                ((Cm, C), dt),
                ((Cm, C), dt),
                ((C, Cm), dt),
                ((C, C), dt),
                (((C,), jnp.float32) if ln_in_g is not None else ((0,), jnp.float32)),
                (((C,), jnp.float32) if ln_in_b is not None else ((0,), jnp.float32)),
                (((Cm,), jnp.float32) if ln_out_g is not None else ((0,), jnp.float32)),
                (((Cm,), jnp.float32) if ln_out_b is not None else ((0,), jnp.float32)),
                ((sc_bytes,), jnp.uint8),
            ]
            outs = ext_ffi_call(
                "afm_metal_ffi.trimul_bwd_v1",
                ops,
                out_specs,
                pack_trimul_bwd_attr(
                    flags=flags, c_chunk=c_chunk, eps_in=eps_in, eps_out=eps_out, grad_mask=grad_mask
                ),
            )
            return (
                outs[0],
                outs[1].astype(w_a.dtype),
                outs[2].astype(w_ga.dtype),
                outs[3].astype(w_b.dtype),
                outs[4].astype(w_gb.dtype),
                outs[5].astype(w_out.dtype),
                outs[6].astype(w_g.dtype),
                None,
                None if ln_in_g is None else outs[7].astype(ln_in_g.dtype),
                None if ln_in_b is None else outs[8].astype(ln_in_b.dtype),
                None if ln_out_g is None else outs[9].astype(ln_out_g.dtype),
                None if ln_out_b is None else outs[10].astype(ln_out_b.dtype),
            )

        _trimul_cvjp.defvjp(_trimul_fwd, _trimul_bwd)

        # 5. Strict IEEE-FP32 Flash-IPA v2 VJP
        def _ipa_v2_run_fwd(
            q_s: Any,
            k_s: Any,
            v_s: Any,
            q_pts: Any | None,
            k_pts: Any | None,
            v_pts: Any | None,
            rot: Any | None,
            trans: Any | None,
            head_w: Any | None,
            pair_bias: Any | None,
            z: Any | None,
            mask: Any | None,
            raw_head_w: bool,
            bf16_io: bool,
            no_pair_term_scale: bool,
            logit_scale_scalar: float,
            logit_scale_point: float,
            logit_scale_pair: float,
            eps: float,
            write_lse: bool,
        ) -> tuple[Any, Any | None, Any | None, Any | None, Any | None]:
            io_dt = jnp.bfloat16 if bf16_io else jnp.float32
            f32 = jnp.float32
            if jnp.dtype(q_s.dtype) != io_dt:
                raise TypeError(
                    f"metal_ipa_v2 expected q_s.dtype=={io_dt} for bf16_io={bf16_io}, got {q_s.dtype}"
                )
            B, N, H, C_h = (int(d) for d in q_s.shape)
            N_qp = 0 if q_pts is None else int(q_pts.shape[3])
            N_vp = 0 if v_pts is None else int(v_pts.shape[3])
            C_z = 0 if z is None else int(z.shape[3])
            flags = 0
            if pair_bias is not None:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS
            if z is not None:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL
            if mask is not None:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_HAS_MASK
            if raw_head_w:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_RAW_HEAD_W
            if bf16_io:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_BF16_IO
            if no_pair_term_scale:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE
            out_mask = AFM_JAX_METAL_IPA_V2_OUT_SCALAR
            if N_vp > 0:
                out_mask |= AFM_JAX_METAL_IPA_V2_OUT_PTS_LOC | AFM_JAX_METAL_IPA_V2_OUT_PTS_NORM
            if z is not None:
                out_mask |= AFM_JAX_METAL_IPA_V2_OUT_PAIR
            if write_lse:
                out_mask |= AFM_JAX_METAL_IPA_V2_OUT_LSE
            fwd_ws, _ = _ipa_v2_sizes(
                B=B, N=N, H=H, C_h=C_h, N_qp=N_qp, N_vp=N_vp, C_z=C_z, flags=flags,
                logit_scale_scalar=logit_scale_scalar,
                logit_scale_point=logit_scale_point,
                logit_scale_pair=logit_scale_pair,
                eps=eps,
            )
            empty_io = jnp.empty((0,), dtype=io_dt)
            empty_f32 = jnp.empty((0,), dtype=f32)
            ops = [
                q_s,
                k_s.astype(io_dt),
                v_s.astype(io_dt),
                empty_f32 if q_pts is None else q_pts.astype(f32),
                empty_f32 if k_pts is None else k_pts.astype(f32),
                empty_f32 if v_pts is None else v_pts.astype(f32),
                empty_f32 if rot is None else rot.astype(f32),
                empty_f32 if trans is None else trans.astype(f32),
                empty_f32 if head_w is None else head_w.astype(f32),
                empty_io if pair_bias is None else pair_bias.astype(io_dt),
                empty_io if z is None else z.astype(io_dt),
                empty_f32 if mask is None else mask.astype(f32),
            ]
            out_specs: list[tuple[tuple[int, ...], Any]] = [
                ((B, N, H, C_h), io_dt),
                (((B, N, H, N_vp, 3), f32) if N_vp > 0 else ((0,), f32)),
                (((B, N, H, N_vp), f32) if N_vp > 0 else ((0,), f32)),
                (((B, N, H, C_z), io_dt) if z is not None else ((0,), io_dt)),
                (((B, H, N), f32) if write_lse else ((0,), f32)),
            ]
            if fwd_ws > 0:
                out_specs.append(((fwd_ws,), jnp.uint8))
            outs = ext_ffi_call(
                "afm_metal_ffi.ipa_fwd_v2",
                ops,
                out_specs,
                pack_ipa_fwd_v2_attr(
                    B=B, N=N, H=H, C_h=C_h, N_qp=N_qp, N_vp=N_vp, C_z=C_z,
                    flags=flags,
                    logit_scale_scalar=logit_scale_scalar,
                    logit_scale_point=logit_scale_point,
                    logit_scale_pair=logit_scale_pair,
                    eps=eps,
                    out_mask=out_mask,
                ),
            )
            return (
                outs[0],
                outs[1] if N_vp > 0 else None,
                outs[2] if N_vp > 0 else None,
                outs[3] if z is not None else None,
                outs[4] if write_lse else None,
            )

        def _ipa_impl(
            q_s: Any,
            k_s: Any,
            v_s: Any,
            q_pts: Any | None,
            k_pts: Any | None,
            v_pts: Any | None,
            rot: Any | None,
            trans: Any | None,
            head_w: Any | None,
            pair_bias: Any | None,
            z: Any | None,
            mask: Any | None,
            raw_head_w: bool,
            bf16_io: bool,
            no_pair_term_scale: bool,
            logit_scale_scalar: float,
            logit_scale_point: float,
            logit_scale_pair: float,
            eps: float,
        ) -> tuple[Any, Any | None, Any | None, Any | None]:
            out_s, out_pl, out_pn, out_p, _ = _ipa_v2_run_fwd(
                q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, mask,
                raw_head_w, bf16_io, no_pair_term_scale,
                logit_scale_scalar, logit_scale_point, logit_scale_pair, eps,
                write_lse=False,
            )
            return (out_s, out_pl, out_pn, out_p)

        _ipa_cvjp = jax.custom_vjp(_ipa_impl, nondiff_argnums=(12, 13, 14, 15, 16, 17, 18))

        def _ipa_fwd(
            q_s: Any,
            k_s: Any,
            v_s: Any,
            q_pts: Any | None,
            k_pts: Any | None,
            v_pts: Any | None,
            rot: Any | None,
            trans: Any | None,
            head_w: Any | None,
            pair_bias: Any | None,
            z: Any | None,
            mask: Any | None,
            raw_head_w: bool,
            bf16_io: bool,
            no_pair_term_scale: bool,
            logit_scale_scalar: float,
            logit_scale_point: float,
            logit_scale_pair: float,
            eps: float,
        ) -> tuple[tuple[Any, Any | None, Any | None, Any | None], tuple[Any, ...]]:
            out_s, out_pl, out_pn, out_p, lse = _ipa_v2_run_fwd(
                q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, mask,
                raw_head_w, bf16_io, no_pair_term_scale,
                logit_scale_scalar, logit_scale_point, logit_scale_pair, eps,
                write_lse=True,
            )
            return (
                (out_s, out_pl, out_pn, out_p),
                (q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, mask, out_s, out_pl, out_pn, out_p, lse),
            )

        def _ipa_bwd(
            raw_head_w: bool,
            bf16_io: bool,
            no_pair_term_scale: bool,
            logit_scale_scalar: float,
            logit_scale_point: float,
            logit_scale_pair: float,
            eps: float,
            res: tuple[Any, ...],
            g_out: tuple[Any | None, Any | None, Any | None, Any | None],
        ) -> tuple[Any, ...]:
            q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, mask, out_s, out_pl, out_pn, out_p, lse = res
            g_os, g_opl, g_opn, g_op = g_out
            io_dt = jnp.bfloat16 if bf16_io else jnp.float32
            f32 = jnp.float32
            B, N, H, C_h = (int(d) for d in q_s.shape)
            N_qp = 0 if q_pts is None else int(q_pts.shape[3])
            N_vp = 0 if v_pts is None else int(v_pts.shape[3])
            C_z = 0 if z is None else int(z.shape[3])
            need_rt = (N_qp > 0) or (N_vp > 0)
            flags = 0
            if pair_bias is not None:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS
            if z is not None:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL
            if mask is not None:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_HAS_MASK
            if raw_head_w:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_RAW_HEAD_W
            if bf16_io:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_BF16_IO
            if no_pair_term_scale:
                flags |= AFM_JAX_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE
            grad_mask = (
                AFM_JAX_METAL_IPA_V2_GRAD_Q_SCALAR
                | AFM_JAX_METAL_IPA_V2_GRAD_K_SCALAR
                | AFM_JAX_METAL_IPA_V2_GRAD_V_SCALAR
            )
            if N_qp > 0:
                grad_mask |= (
                    AFM_JAX_METAL_IPA_V2_GRAD_Q_PTS
                    | AFM_JAX_METAL_IPA_V2_GRAD_K_PTS
                    | AFM_JAX_METAL_IPA_V2_GRAD_HEAD_W
                )
            if N_vp > 0:
                grad_mask |= AFM_JAX_METAL_IPA_V2_GRAD_V_PTS
            if need_rt:
                grad_mask |= AFM_JAX_METAL_IPA_V2_GRAD_ROT | AFM_JAX_METAL_IPA_V2_GRAD_TRANS
            if pair_bias is not None:
                grad_mask |= AFM_JAX_METAL_IPA_V2_GRAD_PB
            if z is not None:
                grad_mask |= AFM_JAX_METAL_IPA_V2_GRAD_Z
            _, bwd_ws = _ipa_v2_sizes(
                B=B, N=N, H=H, C_h=C_h, N_qp=N_qp, N_vp=N_vp, C_z=C_z, flags=flags,
                logit_scale_scalar=logit_scale_scalar,
                logit_scale_point=logit_scale_point,
                logit_scale_pair=logit_scale_pair,
                eps=eps,
            )
            empty_io = jnp.empty((0,), dtype=io_dt)
            empty_f32 = jnp.empty((0,), dtype=f32)
            ops = [
                q_s,
                k_s.astype(io_dt),
                v_s.astype(io_dt),
                empty_f32 if q_pts is None else q_pts.astype(f32),
                empty_f32 if k_pts is None else k_pts.astype(f32),
                empty_f32 if v_pts is None else v_pts.astype(f32),
                empty_f32 if (not need_rt or rot is None) else rot.astype(f32),
                empty_f32 if (not need_rt or trans is None) else trans.astype(f32),
                empty_f32 if head_w is None else head_w.astype(f32),
                empty_io if pair_bias is None else pair_bias.astype(io_dt),
                empty_io if z is None else z.astype(io_dt),
                empty_f32 if mask is None else mask.astype(f32),
                out_s.astype(io_dt),
                empty_f32 if out_pl is None else out_pl.astype(f32),
                empty_f32 if out_pn is None else out_pn.astype(f32),
                empty_io if out_p is None else out_p.astype(io_dt),
                lse.astype(f32),
                empty_io if g_os is None else g_os.astype(io_dt),
                empty_f32 if (N_vp == 0 or g_opl is None) else g_opl.astype(f32),
                empty_f32 if (N_vp == 0 or g_opn is None) else g_opn.astype(f32),
                empty_io if (z is None or g_op is None) else g_op.astype(io_dt),
            ]
            out_specs: list[tuple[tuple[int, ...], Any]] = [
                ((B, N, H, C_h), io_dt),
                ((B, N, H, C_h), io_dt),
                ((B, N, H, C_h), io_dt),
                (((B, N, H, N_qp, 3), f32) if N_qp > 0 else ((0,), f32)),
                (((B, N, H, N_qp, 3), f32) if N_qp > 0 else ((0,), f32)),
                (((B, N, H, N_vp, 3), f32) if N_vp > 0 else ((0,), f32)),
                (((B, N, 3, 3), f32) if need_rt else ((0,), f32)),
                (((B, N, 3), f32) if need_rt else ((0,), f32)),
                (((H,), f32) if N_qp > 0 else ((0,), f32)),
                (((B, N, N, H), io_dt) if pair_bias is not None else ((0,), io_dt)),
                (((B, N, N, C_z), io_dt) if z is not None else ((0,), io_dt)),
            ]
            if bwd_ws > 0:
                out_specs.append(((bwd_ws,), jnp.uint8))
            outs = ext_ffi_call(
                "afm_metal_ffi.ipa_bwd_v2",
                ops,
                out_specs,
                pack_ipa_bwd_v2_attr(
                    B=B, N=N, H=H, C_h=C_h, N_qp=N_qp, N_vp=N_vp, C_z=C_z,
                    flags=flags,
                    logit_scale_scalar=logit_scale_scalar,
                    logit_scale_point=logit_scale_point,
                    logit_scale_pair=logit_scale_pair,
                    eps=eps,
                    grad_mask=grad_mask,
                ),
            )
            return (
                outs[0],
                outs[1].astype(k_s.dtype),
                outs[2].astype(v_s.dtype),
                None if q_pts is None else outs[3].astype(q_pts.dtype),
                None if k_pts is None else outs[4].astype(k_pts.dtype),
                None if v_pts is None else outs[5].astype(v_pts.dtype),
                None if (not need_rt or rot is None) else outs[6].astype(rot.dtype),
                None if (not need_rt or trans is None) else outs[7].astype(trans.dtype),
                None if head_w is None else outs[8].astype(head_w.dtype),
                None if pair_bias is None else outs[9].astype(pair_bias.dtype),
                None if z is None else outs[10].astype(z.dtype),
                None,
            )

        _ipa_cvjp.defvjp(_ipa_fwd, _ipa_bwd)

        _VJP_FNS["triattn"] = _triattn_cvjp
        _VJP_FNS["single_apb"] = _sapb_cvjp
        _VJP_FNS["pair_swiglu"] = _swiglu_cvjp
        _VJP_FNS["trimul"] = _trimul_cvjp
        _VJP_FNS["ipa_v2"] = _ipa_cvjp
        return _VJP_FNS


def metal_triattn_vjp(
    q: Any,
    k: Any,
    v: Any,
    pair_bias: Any | None = None,
    mask: Any | None = None,
    gate: Any | None = None,
    *,
    ending: bool = False,
    bias_bhlh: bool = False,
    bias_transpose: bool = False,
    scale: float = 0.0,
) -> Any:
    """Differentiable Flash Triangle Attention (``jax.custom_vjp``) on Metal."""
    return _ensure_vjp_fns()["triattn"](
        q, k, v, pair_bias, mask, gate,
        bool(ending), bool(bias_bhlh), bool(bias_transpose), float(scale),
    )


def metal_single_apb_vjp(
    q: Any,
    k: Any,
    v: Any,
    pair_bias: Any | None = None,
    seq_mask: Any | None = None,
    gate: Any | None = None,
    *,
    bias_bhlh: bool = False,
    scale: float = 0.0,
) -> Any:
    """Differentiable Flash Single-Track AttentionPairBias (``jax.custom_vjp``) on Metal."""
    return _ensure_vjp_fns()["single_apb"](
        q, k, v, pair_bias, seq_mask, gate, bool(bias_bhlh), float(scale),
    )


def metal_pair_swiglu_vjp(
    x: Any,
    w_gate: Any,
    w_value: Any,
    w_down: Any,
    b_down: Any | None = None,
    ln_gamma: Any | None = None,
    ln_beta: Any | None = None,
    *,
    eps: float = 1e-5,
    chunk_m: int = 0,
) -> Any:
    """Differentiable fused LN + SwiGLU PairTransition (``jax.custom_vjp``) on Metal."""
    if len(x.shape) != 2:
        raise ValueError(f"metal_pair_swiglu_vjp expects 2D x[M, C], got shape={x.shape}")
    if ln_beta is not None and ln_gamma is None:
        raise ValueError("metal_pair_swiglu_vjp requires ln_gamma when ln_beta is provided")
    return _ensure_vjp_fns()["pair_swiglu"](
        x, w_gate, w_value, w_down, b_down, ln_gamma, ln_beta,
        float(eps), int(chunk_m), b_down is not None,
    )


def metal_trimul_vjp(
    z: Any,
    w_a: Any,
    w_ga: Any,
    w_b: Any,
    w_gb: Any,
    w_out: Any,
    w_g: Any,
    mask: Any | None = None,
    ln_in_g: Any | None = None,
    ln_in_b: Any | None = None,
    ln_out_g: Any | None = None,
    ln_out_b: Any | None = None,
    *,
    incoming: bool = False,
    add_residual: bool = False,
    c_chunk: int = 0,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
) -> Any:
    """Differentiable full quarter-blocked Triangle Multiplication (``jax.custom_vjp``) on Metal."""
    if ln_in_b is not None and ln_in_g is None:
        raise ValueError("metal_trimul_vjp requires ln_in_g when ln_in_b is provided")
    if ln_out_b is not None and ln_out_g is None:
        raise ValueError("metal_trimul_vjp requires ln_out_g when ln_out_b is provided")
    return _ensure_vjp_fns()["trimul"](
        z, w_a, w_ga, w_b, w_gb, w_out, w_g,
        mask, ln_in_g, ln_in_b, ln_out_g, ln_out_b,
        bool(incoming), bool(add_residual), int(c_chunk), float(eps_in), float(eps_out),
    )


def metal_ipa_v2(
    q_s: Any,
    k_s: Any,
    v_s: Any,
    q_pts: Any | None = None,
    k_pts: Any | None = None,
    v_pts: Any | None = None,
    rot: Any | None = None,
    trans: Any | None = None,
    head_w: Any | None = None,
    pair_bias: Any | None = None,
    z: Any | None = None,
    mask: Any | None = None,
    *,
    raw_head_w: bool = False,
    bf16_io: bool = False,
    no_pair_term_scale: bool = False,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    eps: float = 0.0,
) -> tuple[Any, Any | None, Any | None, Any | None]:
    """Differentiable strict IEEE-FP32 Flash-IPA v2 (``jax.custom_vjp``) on Metal."""
    return _ensure_vjp_fns()["ipa_v2"](
        q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, mask,
        bool(raw_head_w), bool(bf16_io), bool(no_pair_term_scale),
        float(logit_scale_scalar), float(logit_scale_point), float(logit_scale_pair), float(eps),
    )


_SM_LAYER_KEYS: tuple[str, ...] = (
    "w_q_s", "b_q_s",
    "w_k_s", "b_k_s",
    "w_v_s", "b_v_s",
    "w_q_pts", "b_q_pts",
    "w_k_pts", "b_k_pts",
    "w_v_pts", "b_v_pts",
    "w_pb", "b_pb",
    "head_weights",
    "w_o", "b_o",
    "ipa_ln_g", "ipa_ln_b",
    "trans_w1", "trans_b1",
    "trans_w2", "trans_b2",
    "trans_w3", "trans_b3",
    "trans_ln_g", "trans_ln_b",
    "w_bb", "b_bb",
)


def metal_structure_module_fwd(
    s_in: Any,
    z: Any,
    layers: Sequence[Mapping[str, Any]],
    *,
    rot_in: Any | None = None,
    trans_in: Any | None = None,
    mask: Any | None = None,
    H: int | None = None,
    n_iters: int | None = None,
    shared_weights: bool = False,
    raw_head_w: bool = False,
    write_traj: bool = False,
    C_t: int = 0,
    ln_eps: float = 1e-5,
    ipa_eps: float = 0.0,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
) -> tuple[Any, ...]:
    """Single-encoder N-iteration strict IEEE-FP32 StructureModule forward on Metal."""
    import jax.numpy as jnp  # noqa: PLC0415

    if not layers:
        raise ValueError("metal_structure_module_fwd requires at least one weight layer")
    if (rot_in is None) != (trans_in is None):
        raise ValueError("Provide both rot_in and trans_in, or neither")
    n_weight_layers = len(layers)
    if shared_weights:
        if n_weight_layers != 1:
            raise ValueError("shared_weights=True requires exactly 1 weight layer")
        eff_iters = 8 if n_iters is None else int(n_iters)
    else:
        eff_iters = n_weight_layers if n_iters is None else int(n_iters)
        if eff_iters != n_weight_layers:
            raise ValueError(
                f"n_iters={eff_iters} must equal len(layers)={n_weight_layers} when shared_weights=False"
            )
    if eff_iters < 1 or eff_iters > 32:
        raise ValueError(f"n_iters must be in [1, 32], got {eff_iters}")

    f32 = jnp.float32
    B, N, C_s = (int(d) for d in s_in.shape)
    C_z = int(z.shape[3])
    l0 = layers[0]
    if H is None:
        if l0.get("head_weights") is not None:
            eff_h = int(l0["head_weights"].shape[0])
        elif l0.get("w_pb") is not None:
            eff_h = int(l0["w_pb"].shape[0])
        else:
            raise ValueError("Pass H explicitly when layer 0 omits both head_weights and w_pb")
    else:
        eff_h = int(H)
    hd = int(l0["w_q_s"].shape[0])
    if eff_h <= 0 or hd % eff_h != 0:
        raise ValueError(f"Invalid H={eff_h} for w_q_s out_features={hd}")
    C_h = hd // eff_h
    N_qp = 0 if l0.get("w_q_pts") is None else int(l0["w_q_pts"].shape[0]) // (eff_h * 3)
    N_vp = 0 if l0.get("w_v_pts") is None else int(l0["w_v_pts"].shape[0]) // (eff_h * 3)
    eff_ct = int(C_t) if C_t else int(l0["trans_w1"].shape[0])

    flags = 0
    if mask is not None:
        flags |= AFM_JAX_METAL_SM_FLAG_HAS_MASK
    if raw_head_w:
        flags |= AFM_JAX_METAL_SM_FLAG_RAW_HEAD_W
    if shared_weights:
        flags |= AFM_JAX_METAL_SM_FLAG_SHARED_WEIGHTS
    if write_traj:
        flags |= AFM_JAX_METAL_SM_FLAG_WRITE_TRAJ
    if rot_in is not None:
        flags |= AFM_JAX_METAL_SM_FLAG_HAS_INIT_FRAME

    sb = _SlotBuilder()
    sb.add(s_in, dtype=f32)
    sb.add(z, dtype=f32)
    sb.add(rot_in, dtype=f32)
    sb.add(trans_in, dtype=f32)
    sb.add(mask, dtype=f32)
    for lw in layers:
        if lw.get("b_pb") is not None and lw.get("w_pb") is None:
            raise ValueError("StructureModule layer provides b_pb without w_pb")
        for key in _SM_LAYER_KEYS:
            sb.add(lw.get(key), dtype=f32)

    assert len(sb.table) == AFM_JAX_METAL_SM_HEADER_SLOTS + n_weight_layers * AFM_JAX_METAL_SM_LAYER_STRIDE
    sc_bytes = _structure_module_scratch_bytes(
        B=B, N=N, C_s=C_s, C_z=C_z, C_t=eff_ct, H=eff_h, C_h=C_h, N_qp=N_qp, N_vp=N_vp,
        n_iters=eff_iters, n_weight_layers=n_weight_layers, flags=flags,
        ln_eps=ln_eps, ipa_eps=ipa_eps,
        logit_scale_scalar=logit_scale_scalar,
        logit_scale_point=logit_scale_point,
        logit_scale_pair=logit_scale_pair,
    )
    bcfg = pack_structure_module_attr(
        flags=flags, B=B, N=N, C_s=C_s, C_z=C_z, C_t=eff_ct, H=eff_h, C_h=C_h,
        N_qp=N_qp, N_vp=N_vp, n_iters=eff_iters, n_weight_layers=n_weight_layers,
        ln_eps=ln_eps, ipa_eps=ipa_eps,
        logit_scale_scalar=logit_scale_scalar,
        logit_scale_point=logit_scale_point,
        logit_scale_pair=logit_scale_pair,
        slot_table=sb.table,
    )
    out_specs: list[tuple[tuple[int, ...], Any]] = [
        ((B, N, C_s), f32),
        ((B, N, 3, 3), f32),
        ((B, N, 3), f32),
    ]
    if write_traj:
        out_specs.append(((eff_iters, B, N, 3, 3), f32))
        out_specs.append(((eff_iters, B, N, 3), f32))
    out_specs.append(((sc_bytes,), jnp.uint8))
    outs = ext_ffi_call(
        "afm_metal_ffi.structure_module_fwd_v1",
        sb.operands,
        out_specs,
        bcfg,
    )
    if write_traj:
        return (outs[0], outs[1], outs[2], outs[3], outs[4])
    return (outs[0], outs[1], outs[2])


# ---------------------------------------------------------------------------
# plugins/alphafold3.py adapter protocol
# ---------------------------------------------------------------------------


def metal_af3_dispatch(cname: str, inst: Any, *args: Any, **kwargs: Any) -> Any | None:
    """AF3-JAX Metal FFI dispatcher matching ``plugins/alphafold3.py`` protocol.

    Fails open (returns ``None``) whenever Metal AF3 FFI is unavailable,
    ``is_training=True``, ``use_ffi is False``, or parameter layouts/shapes are
    unsupported.
    """
    if cname not in AF3_SUPPORTED_CLASSES:
        return None
    if not is_af3_metal_supported():
        return None
    if kwargs.get("use_ffi") is False:
        return None
    if kwargs.get("is_training", False):
        return None
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415

    extracted = pf_ops._extract_af3_blocks_and_cfg(cname, inst, args, kwargs)
    if extracted is None:
        return None
    blocks, eff_cfg = extracted
    if not ensure_metaljax_external_ffi_registered(probe_device=True):
        return None

    seq_mask = kwargs.get("seq_mask")
    pair_mask = kwargs.get("pair_mask")
    try:
        if cname in ("PairformerStack", "PairformerIteration"):
            if len(args) < 2:
                return None
            return metal_pairformer_stack_fwd(
                args[1], blocks, eff_cfg, s_in=args[0], pair_mask=pair_mask, seq_mask=seq_mask
            )
        if cname == "MsaModule":
            if len(args) < 2 or kwargs.get("seq_weights") is not None:
                return None
            return metal_msa_stack_fwd(
                args[0], args[1], blocks, eff_cfg,
                msa_mask=kwargs.get("msa_mask"), pair_mask=pair_mask, seq_mask=seq_mask,
            )
        if cname == "DiffusionTransformer":
            if len(args) < 2 or pair_mask is not None:
                return None
            return metal_diff_transformer_fwd(
                args[0], args[1], blocks, eff_cfg,
                z_in=kwargs.get("z_in"), pair_bias_in=kwargs.get("pair_bias_in"), seq_mask=seq_mask,
            )
    except (ValueError, TypeError, NotImplementedError):
        return None
    return None


def get_metal_af3_ops() -> dict[str, Any]:
    """Return AF3-JAX Metal FFI class-level dispatch map, or ``{}`` when unsupported."""
    if not is_af3_metal_supported():
        return {}
    ops: dict[str, Any] = {name: metal_af3_dispatch for name in AF3_SUPPORTED_CLASSES}
    ops["dispatch"] = metal_af3_dispatch
    return ops
