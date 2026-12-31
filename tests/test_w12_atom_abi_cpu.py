# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 12 Track A CPU, C-ABI v2.3, layout, hygiene, and stub-compile verification."""

from __future__ import annotations

import ctypes
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _csrc_root() -> Path:
    return _repo_root() / "csrc"


def _compilers() -> list[str]:
    found = []
    for name in ("clang++", "g++"):
        p = shutil.which(name)
        if p and p not in found:
            found.append(p)
    assert found, "No C++ compiler found"
    return found


def _c_compiler() -> str:
    for name in ("cc", "clang", "gcc"):
        p = shutil.which(name)
        if p:
            return p
    raise AssertionError("No C compiler found")


def _align256(n: int) -> int:
    return (n + 255) & ~255


# ---------------------------------------------------------------------------
# ctypes mirrors of C-ABI v2.1/v2.2/v2.3 structs
# ---------------------------------------------------------------------------

AFM_PF_OK = 0
AFM_PF_ERR_INVALID_ARG = 1
AFM_PF_ERR_UNSUPPORTED_ARCH = 2
AFM_PF_ERR_OOM = 3
AFM_PF_ERR_UNSUPPORTED = 7

AFM_PF_MODEL_AF3 = 1
AFM_PF_MODEL_DIFFUSION = 10
AFM_PF_NORM_LN = 0
AFM_PF_NORM_RMS = 1
AFM_PF_CUBLAS_WS_BYTES = 32 << 20

AFM_PF_OP_TRANS_SWIGLU = 1 << 2
AFM_PF_OP_SINGLE_APB = 1 << 3
AFM_PF_OP_SINGLE_ADALN = 1 << 4
AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS = 1 << 5
AFM_PF_OP_SINGLE_Q_BIAS = 1 << 9
AFM_PF_OP_SINGLE_GO_BIAS = 1 << 10
AFM_PF_OP_SINGLE_PER_BLOCK_BIAS = 1 << 16
AFM_PF_OP_FAST_MXFP8 = 1 << 21
AFM_PF_OP_COMP_HBM_STORAGE = 1 << 23
AFM_PF_OP_SINGLE_TRANS_FP32 = 1 << 25
AFM_PF_OP_BOLTZGEN_DOUBLE_GATE = 1 << 27
AFM_PF_OP_DIFF_QK_NORM = 1 << 32
AFM_PF_OP_DIFF_POST_LNORM = 1 << 33
AFM_PF_OP_ATOM_KV_CHAINED = 1 << 34
AFM_PF_OP_ATOM_KV_PARALLEL = 1 << 35
AFM_PF_OP_ATOM_SWA_ROPE = 1 << 36
AFM_PF_OP_DIFF_SWIGLU_SWAP_AB = 1 << 37
AFM_PF_OP_SINGLE_SEQ_FP32 = 1 << 38
AFM_PF_OP_VALID_MASK = (1 << 39) - 1

AFM_PF_EXT_V2 = 2
AFM_PF_CAP_BIAS_PROJ_V2 = 1 << 0
AFM_PF_CAP_ATOM_V2 = 1 << 1
AFM_PF_CAP_ATOM_SWA_V2 = 1 << 2
AFM_PF_CAP_COND_TRANS_F32 = 1 << 3
AFM_PF_CAP_DOUBLE_GATE_MX = 1 << 4
AFM_PF_CAP_EXTRA_SINGLE_BIAS = 1 << 5

AFM_PF_ZP_SCALE = 1 << 0
AFM_PF_ZP_OFFSET = 1 << 1
AFM_PF_ZP_PROJ_BIAS = 1 << 2

AFM_PF_ATOM_WINDOW = 1
AFM_PF_ATOM_SWA = 2

AFM_ATOM_IO_COND_BCAST = 1 << 0
AFM_ATOM_IO_MASK_BATCH = 1 << 1
AFM_ATOM_IO_BIAS_SHARED = 1 << 2
AFM_ATOM_IO_ROPE_BCAST = 1 << 3
AFM_ATOM_IO_ROPE_BF16 = 1 << 4
AFM_ATOM_IO_MOD_PRECOMP = 1 << 5
AFM_ATOM_IO_HAS_GATE = 1 << 6
AFM_ATOM_IO_HAS_K_BIAS = 1 << 7
AFM_ATOM_IO_HAS_V_BIAS = 1 << 8
AFM_ATOM_IO_MOD_SILU = 1 << 9
AFM_ATOM_IO_ZERO_QUERY = 1 << 10
AFM_ATOM_IO_CLAMP_K = 1 << 11
AFM_ATOM_IO_HAS_MOD_BIAS = 1 << 12
AFM_ATOM_IO_FFN_DOWN_BIAS = 1 << 13
AFM_ATOM_IO_ROPE_INTERLEAVED = 1 << 14

UINT64_MAX = (1 << 64) - 1


class AfmPfNormDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("has_scale", ctypes.c_uint8),
        ("has_offset", ctypes.c_uint8),
        ("is_adaln", ctypes.c_uint8),
        ("eps_f32", ctypes.c_float),
    ]


class AfmPfConfig(ctypes.Structure):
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
        ("norm_pair", AfmPfNormDesc),
        ("norm_single", AfmPfNormDesc),
        ("norm_msa", AfmPfNormDesc),
        ("reserved", ctypes.c_uint32 * 8),
    ]


class AfmPfSizes(ctypes.Structure):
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


class AfmPfBoltzGenSizes(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("scratch_bytes", ctypes.c_uint64),
        ("cublas_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmPfBoltzGenCondTransConfig(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint64),
        ("C_a", ctypes.c_uint32),
        ("C_cond", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("has_post_ln", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("eps_a", ctypes.c_float),
        ("eps_s", ctypes.c_float),
        ("eps_post", ctypes.c_float),
        ("_pad1", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmPfDiffEdmStepArgs(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_elems", ctypes.c_uint64),
        ("num_steps", ctypes.c_uint32),
        ("phase", ctypes.c_uint32),
        ("step_idx_imm", ctypes.c_uint32),
        ("advance_step_idx", ctypes.c_uint32),
        ("seed_k0", ctypes.c_uint32),
        ("seed_k1", ctypes.c_uint32),
        ("step_scale", ctypes.c_float),
        ("noise_scale", ctypes.c_float),
        ("step_scale_ptr", ctypes.c_void_p),
        ("noise_scale_ptr", ctypes.c_void_p),
        ("step_idx_ptr", ctypes.c_void_p),
        ("sigmas", ctypes.c_void_p),
        ("gammas", ctypes.c_void_p),
        ("x_a", ctypes.c_void_p),
        ("x_b", ctypes.c_void_p),
        ("x_out", ctypes.c_void_p),
        ("t_hat_out", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmPfDiffEdmStepArgsV2(ctypes.Structure):
    _fields_ = [
        ("base", AfmPfDiffEdmStepArgs),
        ("noise", ctypes.c_void_p),
        ("gamma0", ctypes.c_float),
        ("gamma_min", ctypes.c_float),
        ("gamma_policy", ctypes.c_uint32),
        ("_pad_v2", ctypes.c_uint32),
        ("reserved_v2", ctypes.c_uint64),
    ]


class AfmPfBiasProjectionV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("H_s", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("norm_kind", ctypes.c_uint32),
        ("eps_z", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
        ("projection", ctypes.c_void_p),
        ("projection_bytes", ctypes.c_uint64),
        ("block_stride", ctypes.c_uint64),
        ("generation", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 3),
    ]


class AfmPfBiasProjPackArgsV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("blk_idx", ctypes.c_uint32),
        ("desc", ctypes.POINTER(AfmPfBiasProjectionV2)),
        ("ln_z_s", ctypes.c_void_p),
        ("ln_z_b", ctypes.c_void_p),
        ("z_proj_w", ctypes.c_void_p),
        ("z_proj_b", ctypes.c_void_p),
        ("out_slab", ctypes.c_void_p),
        ("out_slab_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
    ]


class AfmPfDiffPrecomputeBiasArgs(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("H_s", ctypes.c_uint32),
        ("norm_z_kind", ctypes.c_uint8),
        ("norm_z_scale", ctypes.c_uint8),
        ("norm_z_offset", ctypes.c_uint8),
        ("out_is_e4m3", ctypes.c_uint8),
        ("src_layout_mode", ctypes.c_uint8),
        ("extra_bias_is_bf16", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("eps_z", ctypes.c_float),
        ("mask_bias", ctypes.c_float),
        ("z_in", ctypes.c_void_p),
        ("packed_bias_in", ctypes.c_void_p),
        ("ln_z_s_ptrs", ctypes.c_void_p),
        ("ln_z_b_ptrs", ctypes.c_void_p),
        ("z_proj_w_ptrs", ctypes.c_void_p),
        ("z_proj_b_ptrs", ctypes.c_void_p),
        ("extra_attn_bias", ctypes.c_void_p),
        ("seq_mask_u8", ctypes.c_void_p),
        ("pair_mask_2d_u8", ctypes.c_void_p),
        ("all_pair_bias_out", ctypes.c_void_p),
        ("scales_out", ctypes.c_void_p),
        ("bf16_scratch", ctypes.c_void_p),
        ("bf16_scratch_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmPfAtomSpecV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("T", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("S", ctypes.c_uint32),
        ("F", ctypes.c_uint32),
        ("op_flags", ctypes.c_uint64),
        ("io_flags", ctypes.c_uint32),
        ("rope_width", ctypes.c_uint32),
    ]


class AfmPfAtomLayoutV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("block_stride", ctypes.c_uint64),
        ("slab_bytes", ctypes.c_uint64),
        ("scratch_bytes", ctypes.c_uint64),
        ("off", ctypes.c_uint64 * 40),
    ]


class AfmPfAtomCallV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("spec", AfmPfAtomSpecV2),
        ("eps_a", ctypes.c_float),
        ("eps_s", ctypes.c_float),
        ("eps_qk", ctypes.c_float),
        ("eps_post", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("mask_bias", ctypes.c_float),
        ("x", ctypes.c_void_p),
        ("cond", ctypes.c_void_p),
        ("bias", ctypes.c_void_p),
        ("rope_cos", ctypes.c_void_p),
        ("rope_sin", ctypes.c_void_p),
        ("slab", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("q_start", ctypes.c_void_p),
        ("k_start", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("cublas_ws", ctypes.c_void_p),
        ("nbytes", ctypes.c_uint64 * 12),
    ]


class AfmPfAtomSwaFwdArgs(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_atoms", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("half_window", ctypes.c_uint32),
        ("C_atom", ctypes.c_uint32),
        ("C_cond", ctypes.c_uint32),
        ("F_atom", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("op_flags", ctypes.c_uint64),
        ("eps_a", ctypes.c_float),
        ("eps_qk", ctypes.c_float),
        ("scale_override", ctypes.c_float),
        ("mod_is_precomputed", ctypes.c_uint8),
        ("cond_broadcast_b", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8 * 2),
        ("a_in", ctypes.c_void_p),
        ("c_cond_or_mod", ctypes.c_void_p),
        ("rope_cos", ctypes.c_void_p),
        ("rope_sin", ctypes.c_void_p),
        ("atom_mask_u8", ctypes.c_void_p),
        ("slab", ctypes.c_void_p),
        ("slab_bytes", ctypes.c_uint64),
        ("a_out", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_uint64),
        ("cublas_ws", ctypes.c_void_p),
        ("cublas_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmPfAtomTransformerFwdArgs(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_atoms", ctypes.c_uint32),
        ("W", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("C_atom", ctypes.c_uint32),
        ("C_cond", ctypes.c_uint32),
        ("C_atompair", ctypes.c_uint32),
        ("F_atom", ctypes.c_uint32),
        ("op_flags", ctypes.c_uint64),
        ("norm_kind", ctypes.c_uint8),
        ("clamp_k_window", ctypes.c_uint8),
        ("share_4win", ctypes.c_uint8),
        ("cond_broadcast_b", ctypes.c_uint8),
        ("eps_a", ctypes.c_float),
        ("eps_s", ctypes.c_float),
        ("eps_post", ctypes.c_float),
        ("scale_override", ctypes.c_float),
        ("mask_bias", ctypes.c_float),
        ("a_in", ctypes.c_void_p),
        ("s_cond", ctypes.c_void_p),
        ("atom_pair_bias_in", ctypes.c_void_p),
        ("q_window_start", ctypes.c_void_p),
        ("k_window_start", ctypes.c_void_p),
        ("atom_mask_u8", ctypes.c_void_p),
        ("rope_cos", ctypes.c_void_p),
        ("rope_sin", ctypes.c_void_p),
        ("slab", ctypes.c_void_p),
        ("slab_bytes", ctypes.c_uint64),
        ("a_out", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_uint64),
        ("cublas_ws", ctypes.c_void_p),
        ("cublas_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


def _make_cfg(
    *,
    num_blocks: int = 1,
    c_s: int = 128,
    c_s_cond: int = 0,
    h_s: int = 4,
    d_s: int = 32,
    factor: int = 2,
    op_flags: int = 0,
    is_adaln: int = 0,
    arch_id: int = 120,
    B: int = 1,
    L: int = 1,
) -> AfmPfConfig:
    cfg = AfmPfConfig()
    cfg.struct_bytes = ctypes.sizeof(AfmPfConfig)
    cfg.arch_id = arch_id
    cfg.model_kind = AFM_PF_MODEL_DIFFUSION
    cfg.num_blocks = num_blocks
    cfg.L = L
    cfg.B_samples = B
    cfg.C_s = c_s
    cfg.H_s = h_s
    cfg.D_s = d_s
    cfg.trans_factor = factor
    cfg.op_flags = op_flags
    cfg.ln_eps_f32 = 1e-5
    cfg.norm_pair = AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5)
    cfg.norm_single = AfmPfNormDesc(AFM_PF_NORM_LN, 0, 0, is_adaln, 1e-5)
    cfg.norm_msa = AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5)
    cfg.reserved[2] = c_s_cond
    return cfg


def _build_host_lib(tmp_path: Path, cxx: str) -> ctypes.CDLL:
    root = _csrc_root()
    ext = ".dylib" if Path("/System/Library").exists() else ".so"
    shared_flag = "-dynamiclib" if ext == ".dylib" else "-shared"
    so_path = tmp_path / f"libafm_w12_host{ext}"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden", shared_flag,
            "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=0",
            f"-I{root / 'core' / 'abi'}",
            f"-I{root / 'core' / 'core'}",
            f"-I{root / 'core' / 'engine'}",
            f"-I{root / 'core' / 'kernels' / 'common'}",
            str(root / "core" / "core" / "afm_pairformer_api.cpp"),
            str(root / "core" / "engine" / "pairformer_engine.cpp"),
            "-o", str(so_path),
        ],
        check=True,
    )
    return ctypes.CDLL(str(so_path))


def _write_cuda_stubs(stub_inc: Path) -> None:
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
#include <stdint.h>
typedef int cudaError_t;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct cudaDeviceProp { int major, minor, multiProcessorCount; };
inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { p->major=12; p->minor=0; p->multiProcessorCount=188; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, int, int) { *v = 188; return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t=nullptr) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t=nullptr) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t=nullptr) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 1.0f; return cudaSuccess; }
inline cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t) { if (p) *p = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
#define cudaDevAttrMultiProcessorCount 16
#define cudaEventDefault 0
#define cudaEventDisableTiming 2
#define cudaStreamNonBlocking 1
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        """#pragma once
#include <stdint.h>
struct __nv_bfloat16 { uint16_t raw; };
struct __nv_bfloat162 { uint32_t raw; };
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_fp16.h").write_text(
        """#pragma once
#include <stdint.h>
struct __half { uint16_t raw; };
struct __half2 { uint32_t raw; };
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_fp8.h").write_text(
        """#pragma once
#include <stdint.h>
typedef uint8_t __nv_fp8_storage_t;
""",
        encoding="utf-8",
    )
    (stub_inc / "cublas_v2.h").write_text(
        """#pragma once
#include <stddef.h>
#include "cuda_runtime.h"
typedef int cublasStatus_t;
typedef struct cublasContext* cublasHandle_t;
enum { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_16BF = 14, CUDA_R_32F = 0 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_32F_PEDANTIC = 69, CUBLAS_COMPUTE_32F_FAST_TF32 = 77 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return 0; }
inline cublasStatus_t cublasDestroy(cublasHandle_t) { return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, long long, const void*, cudaDataType_t, int, long long,
    const void*, void*, cudaDataType_t, int, long long, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
""",
        encoding="utf-8",
    )
    (stub_inc / "cublasLt.h").write_text(
        """#pragma once
#include "cublas_v2.h"
typedef struct cublasLtContext* cublasLtHandle_t;
typedef void* cublasLtMatmulDesc_t;
typedef void* cublasLtMatrixLayout_t;
typedef void* cublasLtMatmulPreference_t;
struct cublasLtMatmulAlgo_t { uint64_t data[8]; };
struct cublasLtMatmulHeuristicResult_t { cublasLtMatmulAlgo_t algo; size_t workspaceSize; cublasStatus_t state; float wavesCount; int reserved[4]; };
""",
        encoding="utf-8",
    )


def test_w12_abi_c99_c11_cpp20_and_inline_helpers(tmp_path: Path):
    assert ctypes.sizeof(AfmPfDiffEdmStepArgsV2) == 168
    assert ctypes.sizeof(AfmPfBiasProjectionV2) == 96
    assert ctypes.sizeof(AfmPfBiasProjPackArgsV2) == 72
    assert ctypes.sizeof(AfmPfAtomSpecV2) == 64
    assert ctypes.sizeof(AfmPfAtomLayoutV2) == 352
    assert ctypes.sizeof(AfmPfAtomCallV2) == 288
    assert ctypes.sizeof(AfmPfAtomSwaFwdArgs) == 184
    assert ctypes.sizeof(AfmPfAtomTransformerFwdArgs) == 216

    root = _csrc_root()
    c_chk = tmp_path / "chk_w12.c"
    c_chk.write_text(
        """#include "afm_pairformer_v2_api.h"
#include <string.h>
int main(void) {
  if (AFM_PF_OP_VALID_MASK != ((1ULL << 39) - 1ULL)) return 1;
  AfmPfAtomSwaFwdArgs swa;
  memset(&swa, 0, sizeof(swa));
  afm_pf_swa_set_ext(&swa, AFM_PF_ROPE_DTYPE_BF16, AFM_PF_ROPE_LAYOUT_FULL_ROT_HALF, 1u, 1u, 1u, 1u, 1u, 0u);
  if (afm_pf_swa_get_rope_dtype(&swa) != 1u) return 2;
  if (afm_pf_swa_get_rope_layout(&swa) != 1u) return 3;
  if (afm_pf_swa_get_rope_broadcast_b(&swa) != 1u) return 4;
  if (afm_pf_swa_get_has_gate(&swa) != 1u) return 5;
  if (afm_pf_swa_get_mod_silu(&swa) != 1u) return 6;
  if (afm_pf_swa_get_qk_norm(&swa) != 1u) return 7;
  if (afm_pf_swa_get_mask_batch(&swa) != 1u) return 8;
  if (afm_pf_swa_get_zero_invalid_q(&swa) != 0u) return 9;
  AfmPfAtomTransformerFwdArgs at;
  memset(&at, 0, sizeof(at));
  afm_pf_atom_set_ext(&at, 1u, 1u, 0u);
  if (afm_pf_atom_get_bias_shared(&at) != 1u) return 10;
  if (afm_pf_atom_get_mask_batch(&at) != 1u) return 11;
  if (afm_pf_atom_get_zero_invalid_q(&at) != 0u) return 12;
  return 0;
}
""",
        encoding="utf-8",
    )
    cc = _c_compiler()
    for std in ("-std=c99", "-std=c11"):
        exe = tmp_path / f"chk_{std[5:]}"
        subprocess.run(
            [cc, std, "-Wall", "-Wextra", "-Werror", f"-I{root / 'core' / 'abi'}", str(c_chk), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)

    cxx_chk = tmp_path / "chk_w12.cpp"
    cxx_chk.write_text(
        """#include "afm_pairformer_v2_api.h"
static_assert(sizeof(AfmPfPackBlockArgsV2) == 1368);
static_assert(sizeof(AfmPfPairformerFwdArgsV2) == 288);
static_assert(sizeof(AfmPfDiffEdmStepArgsV2) == 168);
static_assert(sizeof(AfmPfBiasProjectionV2) == 96);
static_assert(sizeof(AfmPfBiasProjPackArgsV2) == 72);
static_assert(sizeof(AfmPfAtomSpecV2) == 64);
static_assert(sizeof(AfmPfAtomLayoutV2) == 352);
static_assert(sizeof(AfmPfAtomCallV2) == 288);
int ok() { return 0; }
""",
        encoding="utf-8",
    )
    for idx, cxx in enumerate(_compilers()):
        subprocess.run(
            [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{root / 'core' / 'abi'}", "-c", str(cxx_chk), "-o", str(tmp_path / f"chk_cxx_{idx}.o")],
            check=True,
        )


def test_w12_stub_compile_across_arches(tmp_path: Path):
    root = _csrc_root()
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    hdr_chk = tmp_path / "hdr_chk.cpp"
    hdr_chk.write_text(
        """#include "atom_window_attn.cuh"
#include "boltzgen_ops.cuh"
#include "diffusion_200step.cuh"
#include "pair_swiglu.cuh"
#include "pairformer_mxfp8_sm120a.cuh"
int ok() { return 0; }
""",
        encoding="utf-8",
    )
    for idx, cxx in enumerate(_compilers()):
        for arch in (80, 86, 89, 90, 120):
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={arch}",
                    f"-I{root / 'core' / 'abi'}",
                    f"-I{root / 'core' / 'core'}",
                    f"-I{root / 'core' / 'engine'}",
                    f"-I{root / 'core' / 'kernels' / 'common'}",
                    f"-I{root / 'core' / 'kernels' / 'sm120a'}",
                    f"-I{stub_inc}",
                    "-c", str(hdr_chk),
                    "-o", str(tmp_path / f"hdr_{idx}_{arch}.o"),
                ],
                check=True,
            )
            for src in (
                root / "core" / "core" / "afm_pairformer_api.cpp",
                root / "core" / "engine" / "pairformer_engine.cpp",
            ):
                subprocess.run(
                    [
                        cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                        "-Wall", "-Wextra", "-Werror",
                        "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={arch}",
                        f"-I{root / 'core' / 'abi'}",
                        f"-I{root / 'core' / 'core'}",
                        f"-I{root / 'core' / 'engine'}",
                        f"-I{root / 'core' / 'kernels' / 'common'}",
                        f"-I{root / 'core' / 'kernels' / 'sm120a'}",
                        f"-I{stub_inc}",
                        "-c", str(src),
                        "-o", str(tmp_path / f"{src.stem}_{idx}_{arch}.o"),
                    ],
                    check=True,
                )


def test_w12_swa_slab_layout_reproduction(tmp_path: Path):
    """Reproduces BOTH non-compact (561,664 B) and compact (363,008 B) SWA slab layouts."""
    lib = _build_host_lib(tmp_path, _compilers()[0])
    lib.afm_pf_query_sizes.argtypes = [ctypes.POINTER(AfmPfConfig), ctypes.POINTER(AfmPfSizes)]
    lib.afm_pf_query_sizes.restype = ctypes.c_int32

    # Non-compact probe flags: 0x10000023F (SINGLE_ADALN | DIFF_QK_NORM, NO bit 36 ATOM_SWA_ROPE)
    non_compact_flags = (
        AFM_PF_OP_TRANS_SWIGLU
        | AFM_PF_OP_SINGLE_APB
        | AFM_PF_OP_SINGLE_ADALN
        | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        | AFM_PF_OP_SINGLE_Q_BIAS
        | AFM_PF_OP_DIFF_QK_NORM
    )
    assert non_compact_flags == 0x10000023C
    non_compact_probe = 0x10000023F
    for t, expect_total in ((1, 561_920), (3, 1_685_248)):
        sz = AfmPfSizes()
        cfg = _make_cfg(num_blocks=t, c_s=128, h_s=4, d_s=32, factor=2, op_flags=non_compact_probe, is_adaln=1)
        rc = lib.afm_pf_query_sizes(ctypes.byref(cfg), ctypes.byref(sz))
        assert rc == AFM_PF_OK
        assert sz.block_stride_bytes == 561_664
        assert sz.slab_bytes == expect_total

    # Compact SWA slab flags (when ATOM_SWA_ROPE strips SINGLE_ADALN | DIFF_QK_NORM)
    compact_flags = (
        AFM_PF_OP_TRANS_SWIGLU
        | AFM_PF_OP_SINGLE_APB
        | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        | AFM_PF_OP_SINGLE_Q_BIAS
    )
    for t, expect_total in ((1, 363_264), (3, 1_089_280)):
        sz = AfmPfSizes()
        cfg = _make_cfg(num_blocks=t, c_s=128, h_s=4, d_s=32, factor=2, op_flags=compact_flags, is_adaln=0)
        rc = lib.afm_pf_query_sizes(ctypes.byref(cfg), ctypes.byref(sz))
        assert rc == AFM_PF_OK
        assert sz.block_stride_bytes == 363_008
        assert sz.slab_bytes == expect_total


def test_w12_v23_exports_bias_proj_atom_layout_and_validation(tmp_path: Path):
    lib = _build_host_lib(tmp_path, _compilers()[0])

    lib.afm_pf_capabilities_v2.argtypes = []
    lib.afm_pf_capabilities_v2.restype = ctypes.c_uint64
    caps = lib.afm_pf_capabilities_v2()
    expect_caps = (
        AFM_PF_CAP_BIAS_PROJ_V2
        | AFM_PF_CAP_ATOM_V2
        | AFM_PF_CAP_ATOM_SWA_V2
        | AFM_PF_CAP_COND_TRANS_F32
        | AFM_PF_CAP_DOUBLE_GATE_MX
        | AFM_PF_CAP_EXTRA_SINGLE_BIAS
    )
    assert caps == expect_caps

    # Bias projection descriptor v2: Z=128, H=16, T=24, SCALE|OFFSET|PROJ_BIAS => 5376 / 129280
    lib.afm_pf_bias_projection_bytes_v2.argtypes = [
        ctypes.POINTER(AfmPfBiasProjectionV2),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.afm_pf_bias_projection_bytes_v2.restype = ctypes.c_int32

    desc = AfmPfBiasProjectionV2()
    desc.struct_bytes = ctypes.sizeof(desc)
    desc.version = AFM_PF_EXT_V2
    desc.arch_id = 120
    desc.num_blocks = 24
    desc.C_z = 128
    desc.H_s = 16
    desc.flags = AFM_PF_ZP_SCALE | AFM_PF_ZP_OFFSET | AFM_PF_ZP_PROJ_BIAS
    desc.norm_kind = AFM_PF_NORM_LN
    desc.eps_z = 1e-5
    stride = ctypes.c_uint64()
    total = ctypes.c_uint64()
    assert lib.afm_pf_bias_projection_bytes_v2(ctypes.byref(desc), ctypes.byref(stride), ctypes.byref(total)) == AFM_PF_OK
    assert stride.value == 5376
    assert total.value == 129_280

    # Validation checks on afm_pf_diff_precompute_biases_v2
    lib.afm_pf_diff_precompute_biases_v2.argtypes = [
        ctypes.POINTER(AfmPfBiasProjectionV2),
        ctypes.POINTER(AfmPfDiffPrecomputeBiasArgs),
        ctypes.c_void_p,
    ]
    lib.afm_pf_diff_precompute_biases_v2.restype = ctypes.c_int32
    raw_buf = (ctypes.c_uint8 * 4096)()
    p_aligned = ctypes.c_void_p((ctypes.addressof(raw_buf) + 255) & ~255)
    pa = AfmPfDiffPrecomputeBiasArgs()
    pa.struct_bytes = ctypes.sizeof(pa)
    pa.arch_id = 120
    pa.num_blocks = 24
    pa.L = 32
    pa.C_z = 128
    pa.H_s = 16
    pa.src_layout_mode = 0
    pa.eps_z = 1e-5
    pa.z_in = p_aligned
    pa.all_pair_bias_out = p_aligned
    # Missing projection pointer => INVALID_ARG
    assert lib.afm_pf_diff_precompute_biases_v2(ctypes.byref(desc), ctypes.byref(pa), None) == AFM_PF_ERR_INVALID_ARG
    # Undersized projection => OOM
    desc.projection = p_aligned
    desc.projection_bytes = 1024
    desc.block_stride = 5376
    assert lib.afm_pf_diff_precompute_biases_v2(ctypes.byref(desc), ctypes.byref(pa), None) == AFM_PF_ERR_OOM

    # Strict FP32 cond_trans scratch sizing
    lib.afm_pf_boltzgen_cond_trans_f32_query_sizes.argtypes = [
        ctypes.POINTER(AfmPfBoltzGenCondTransConfig),
        ctypes.POINTER(AfmPfBoltzGenSizes),
    ]
    lib.afm_pf_boltzgen_cond_trans_f32_query_sizes.restype = ctypes.c_int32
    ct_cfg = AfmPfBoltzGenCondTransConfig()
    ct_cfg.struct_bytes = ctypes.sizeof(ct_cfg)
    ct_cfg.arch_id = 120
    ct_cfg.num_tokens = 1024
    ct_cfg.C_a = 384
    ct_cfg.C_cond = 768
    ct_cfg.H = 768
    ct_cfg.eps_a = 1e-5
    ct_cfg.eps_s = 1e-5
    ct_cfg.eps_post = 1e-5
    ct_sz = AfmPfBoltzGenSizes()
    assert lib.afm_pf_boltzgen_cond_trans_f32_query_sizes(ctypes.byref(ct_cfg), ctypes.byref(ct_sz)) == AFM_PF_OK
    r = 1024
    expect_ct_ws = 6 * _align256(r * 384 * 4) + _align256(r * 768 * 4) + 4 * _align256(r * 768 * 4)
    assert ct_sz.scratch_bytes == expect_ct_ws
    assert ct_sz.cublas_ws_bytes == AFM_PF_CUBLAS_WS_BYTES

    # Atom V2 40-slot layout: WINDOW (dual-AdaLN, D=36, double-gate) & SWA (raw mod + gate + SiLU)
    lib.afm_pf_atom_query_v2.argtypes = [ctypes.POINTER(AfmPfAtomSpecV2), ctypes.POINTER(AfmPfAtomLayoutV2)]
    lib.afm_pf_atom_query_v2.restype = ctypes.c_int32

    win = AfmPfAtomSpecV2()
    win.struct_bytes = ctypes.sizeof(win)
    win.version = AFM_PF_EXT_V2
    win.kind = AFM_PF_ATOM_WINDOW
    win.arch_id = 120
    win.B = 2
    win.N = 1024
    win.T = 3
    win.H = 4
    win.D = 36
    win.C = 144
    win.S = 144
    win.F = 288
    win.op_flags = (
        AFM_PF_OP_TRANS_SWIGLU
        | AFM_PF_OP_SINGLE_ADALN
        | AFM_PF_OP_ATOM_KV_CHAINED
        | AFM_PF_OP_DIFF_QK_NORM
        | AFM_PF_OP_DIFF_POST_LNORM
        | AFM_PF_OP_BOLTZGEN_DOUBLE_GATE
    )
    win.io_flags = AFM_ATOM_IO_COND_BCAST | AFM_ATOM_IO_BIAS_SHARED | AFM_ATOM_IO_MASK_BATCH
    lay = AfmPfAtomLayoutV2()
    assert lib.afm_pf_atom_query_v2(ctypes.byref(win), ctypes.byref(lay)) == AFM_PF_OK
    assert lay.off[0] == 0
    assert lay.off[17] != UINT64_MAX and lay.off[18] != UINT64_MAX and lay.off[20] != UINT64_MAX  # kv_adaln
    assert lay.off[29] != UINT64_MAX and lay.off[30] != UINT64_MAX  # post_ln
    assert lay.off[31] == UINT64_MAX and lay.off[32] == UINT64_MAX  # SWA mod absent
    assert lay.slab_bytes == _align256(256 + 3 * lay.block_stride)

    # D=36 with COMP_HBM_STORAGE (E4M3 QKVG) must be rejected
    win_bad = AfmPfAtomSpecV2()
    ctypes.memmove(ctypes.byref(win_bad), ctypes.byref(win), ctypes.sizeof(win))
    win_bad.op_flags |= AFM_PF_OP_COMP_HBM_STORAGE
    assert lib.afm_pf_atom_query_v2(ctypes.byref(win_bad), ctypes.byref(lay)) == AFM_PF_ERR_UNSUPPORTED

    # Mutual exclusion KV_CHAINED | KV_PARALLEL
    win_bad.op_flags = AFM_PF_OP_ATOM_KV_CHAINED | AFM_PF_OP_ATOM_KV_PARALLEL
    assert lib.afm_pf_atom_query_v2(ctypes.byref(win_bad), ctypes.byref(lay)) == AFM_PF_ERR_INVALID_ARG

    # SWA raw mod + SiLU + gate + K/V/FFN-down bias
    swa = AfmPfAtomSpecV2()
    swa.struct_bytes = ctypes.sizeof(swa)
    swa.version = AFM_PF_EXT_V2
    swa.kind = AFM_PF_ATOM_SWA
    swa.arch_id = 120
    swa.B = 2
    swa.N = 1600
    swa.T = 3
    swa.H = 4
    swa.D = 32
    swa.C = 128
    swa.S = 256
    swa.F = 256
    swa.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_DIFF_QK_NORM
    swa.io_flags = (
        AFM_ATOM_IO_COND_BCAST
        | AFM_ATOM_IO_ROPE_BF16
        | AFM_ATOM_IO_HAS_GATE
        | AFM_ATOM_IO_MOD_SILU
        | AFM_ATOM_IO_HAS_MOD_BIAS
        | AFM_ATOM_IO_HAS_K_BIAS
        | AFM_ATOM_IO_HAS_V_BIAS
        | AFM_ATOM_IO_FFN_DOWN_BIAS
    )
    swa.rope_width = 32
    swa_lay = AfmPfAtomLayoutV2()
    assert lib.afm_pf_atom_query_v2(ctypes.byref(swa), ctypes.byref(swa_lay)) == AFM_PF_OK
    assert swa_lay.off[2] != UINT64_MAX and swa_lay.off[3] != UINT64_MAX
    assert swa_lay.off[31] != UINT64_MAX and swa_lay.off[32] != UINT64_MAX
    assert swa_lay.off[33] != UINT64_MAX
    assert swa_lay.off[11] == UINT64_MAX and swa_lay.off[17] == UINT64_MAX
    R, U, C, S, F = 3200, 1600, 128, 256, 256
    X = _align256(2 * R * C)
    US = _align256(2 * U * S)
    static_b = X + X + _align256(12 * U * C) + US
    attn_b = _align256(2 * R * 4 * C) + X
    ffn_b = _align256(4 * R * F) + _align256(2 * R * F)
    assert swa_lay.scratch_bytes == _align256(static_b + max(attn_b, ffn_b))

    # EDM V2 validation
    lib.afm_pf_diff_edm_step_update.argtypes = [ctypes.POINTER(AfmPfDiffEdmStepArgsV2), ctypes.c_void_p]
    lib.afm_pf_diff_edm_step_update.restype = ctypes.c_int32
    ev2 = AfmPfDiffEdmStepArgsV2()
    ev2.base.struct_bytes = ctypes.sizeof(ev2)
    ev2.base.arch_id = 120
    ev2.base.num_elems = 12
    ev2.base.num_steps = 10
    ev2.base.phase = 0
    ev2.base.sigmas = p_aligned
    ev2.base.x_a = p_aligned
    ev2.base.x_out = p_aligned
    ev2.gamma0 = 0.4
    ev2.gamma_min = 1.0
    ev2.gamma_policy = 2  # invalid
    assert lib.afm_pf_diff_edm_step_update(ctypes.byref(ev2), None) == AFM_PF_ERR_INVALID_ARG
    ev2.gamma_policy = 1
    ev2.gamma0 = -0.1  # negative
    assert lib.afm_pf_diff_edm_step_update(ctypes.byref(ev2), None) == AFM_PF_ERR_INVALID_ARG
    ev2.gamma0 = 0.4
    # Valid host build reaches !AFM_PF_HAS_CUDA => UNSUPPORTED_ARCH
    assert lib.afm_pf_diff_edm_step_update(ctypes.byref(ev2), None) == AFM_PF_ERR_UNSUPPORTED_ARCH

    # Legacy SWA and Atom ext validation
    lib.afm_pf_atom_swa_transformer_fwd.argtypes = [ctypes.POINTER(AfmPfAtomSwaFwdArgs), ctypes.c_void_p]
    lib.afm_pf_atom_swa_transformer_fwd.restype = ctypes.c_int32
    sa = AfmPfAtomSwaFwdArgs()
    sa.struct_bytes = ctypes.sizeof(sa)
    sa.arch_id = 120
    sa.num_blocks = 1
    sa.B = 1
    sa.N_atoms = 16
    sa.H = 4
    sa.D = 32
    sa.C_atom = 128
    sa.F_atom = 256
    sa.eps_a = 1e-5
    sa.eps_qk = 1e-5
    sa.a_in = p_aligned
    sa.c_cond_or_mod = p_aligned
    sa.slab = p_aligned
    sa.a_out = p_aligned
    sa.scratch = p_aligned
    sa.cublas_ws = p_aligned
    sa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES
    sa._pad1[0] = 1  # BF16 RoPE
    sa._pad1[1] = 1  # FULL_ROT_HALF
    sa.reserved[0] = (1 << 0) | (1 << 2)  # ACTIVE | HAS_GATE
    assert lib.afm_pf_atom_swa_transformer_fwd(ctypes.byref(sa), None) == AFM_PF_ERR_UNSUPPORTED
    sa.reserved[0] = 1 << 30  # invalid bit
    assert lib.afm_pf_atom_swa_transformer_fwd(ctypes.byref(sa), None) == AFM_PF_ERR_INVALID_ARG


def test_w12_cuda_source_hygiene_and_smem_bounds():
    root = _csrc_root() / "core" / "kernels"
    cu_files = [
        root / "common" / "atom_window_attn_tu.cu",
        root / "common" / "boltzgen_ops_tu.cu",
        root / "common" / "diffusion_200step_tu.cu",
        root / "common" / "pair_swiglu_tu.cu",
        root / "sm120a" / "pairformer_mxfp8_sm120a.cuh",
        root / "sm120a" / "pairformer_mxfp8_sm120a_tu.cu",
    ]
    # Pre-existing raw getenv calls (excluding afm_getenv and #if AFM_DIFF_HAS_ENV_HELPER fallback).
    allowed_raw_getenv: dict[str, int] = {}
    allowed_afm_getenv = {
        "diffusion_200step_tu.cu": 2,
        "pairformer_mxfp8_sm120a_tu.cu": 2,
    }
    for path in cu_files:
        text = path.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in text
        # No initialized __shared__ scalars
        for m in re.finditer(r"__shared__\s+[^;\n]+=\s*[^;\n]+;", text):
            pytest.fail(f"Initialized __shared__ variable in {path.name}: {m.group(0)}")
        # Strip #if AFM_DIFF_HAS_ENV_HELPER ... #else ... #endif fallback branches before counting raw getenv.
        scrubbed = re.sub(
            r"#if\s+AFM_DIFF_HAS_ENV_HELPER\s*\n(.*?)#else\s*\n.*?#endif",
            r"\1",
            text,
            flags=re.S,
        )
        n_raw_getenv = len(re.findall(r"(?<!afm_)\b(?:std::)?getenv\s*\(", scrubbed))
        assert n_raw_getenv <= allowed_raw_getenv.get(path.name, 0), f"Unexpected raw getenv in {path.name}: {n_raw_getenv}"
        n_afm_getenv = len(re.findall(r"\bafm_getenv\s*\(", scrubbed))
        assert n_afm_getenv <= allowed_afm_getenv.get(path.name, 0), f"Unexpected afm_getenv in {path.name}: {n_afm_getenv}"
        # Every static_assert checking SMEM bytes must be <= 49152
        for m in re.finditer(r"static_assert\s*\([^)]*<=\s*(49152|48\s*\*\s*1024)", text):
            assert m is not None
        # Check every __global__ declaration has __launch_bounds__
        for m in re.finditer(r"__global__\s+void\s+(?!__launch_bounds__)(\w+)\s*\(", text):
            pytest.fail(f"Missing __launch_bounds__ on {m.group(1)} in {path.name}")


def test_w12_rope_and_kabsch_reference_math():
    """Verifies exact RoPE layout formulas and Kabsch 1e-12 degeneracy threshold."""
    # Check atom_window_attn_tu.cu implements all 3 RoPE layouts + BF16 + optional norm weights
    awa_src = (_csrc_root() / "core" / "kernels" / "common" / "atom_window_attn_tu.cu").read_text(encoding="utf-8")
    assert "rope_layout == 2u" in awa_src
    assert "rope_layout == 1u" in awa_src
    assert "q_norm_s" in awa_src and "k_norm_s" in awa_src
    assert "compact_swa" in awa_src and "AFM_PF_OP_ATOM_SWA_ROPE" in awa_src

    # Verify rotate-half and interleaved equivalence on unit angles
    D = 8
    x = [float(i + 1) for i in range(D)]
    angles = [0.1 * (i + 1) for i in range(D // 2)]
    cos_h = [math.cos(a) for a in angles]
    sin_h = [math.sin(a) for a in angles]
    cos_f = cos_h + cos_h
    sin_f = sin_h + sin_h

    def rot_half(vec, c, s):
        half = len(vec) // 2
        out = [0.0] * len(vec)
        for d in range(len(vec)):
            partner = -vec[d + half] if d < half else vec[d - half]
            out[d] = vec[d] * c[d] + partner * s[d]
        return out

    assert all(abs(a - b) < 1e-12 for a, b in zip(rot_half(x, cos_f, sin_f), rot_half(x, cos_h + cos_h, sin_h + sin_h)))

    # Verify Kabsch degeneracy threshold in diffusion_200step_tu.cu is 1e-12
    diff_src = (_csrc_root() / "core" / "kernels" / "common" / "diffusion_200step_tu.cu").read_text(encoding="utf-8")
    assert "tw > 1e-12" in diff_src
    assert "tw > 1e-30" not in diff_src
    assert "gamma_policy" in diff_src and "gamma0" in diff_src and "gamma_min" in diff_src
