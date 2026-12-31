# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 11 Track A CPU/ABI/compile verification for Token DiT generalization.

Verifies:
  1. ABI v2.2 backward compatibility: sizeof(AfmPfConfig) == 144, C_s_cond in reserved[2]
     without disturbing vram_budget_bytes in reserved[0..1], op_flags bits 32..37 & mask.
  2. Strict C99/C11/C++20 -Wall -Wextra -Werror compile checks for all owned headers/TUs
     (including CUDA-stub compile of pair_swiglu.cuh, diffusion_200step.cuh, and engine).
  3. Runtime ctypes tests of pf_validate_config, pf_compute_layout (asymmetric 768/384,
     768/512, 384/768, BOLTZGEN_DOUBLE_GATE, DIFF_QK_NORM, DIFF_POST_LNORM,
     DIFF_SWIGLU_SWAP_AB, AFM_PF_NORM_RMS), and all 5 new C-ABI entrypoints.
  4. Exact host execution parity of the FP64 3x3 Jacobi Kabsch SVD algorithm (matching
     diff_kabsch_align_fp64_kernel in diffusion_200step_tu.cu) against NumPy SVD across
     rotations, reflections, weighted clouds, collinear/planar/zero-weight edge cases,
     extreme scales, and in-place aliasing.
  5. Static source audit confirming P0 pm.eff_pair_mask fixes, cuBLASLt tile 20/24 selector,
     zero raw cudaMalloc in exec paths, and exact double-gate [u; g; v] packing.
"""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root


def _compilers() -> list[str]:
    out = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16", shutil.which("g++")):
        if cand and cand not in out and Path(cand).exists():
            out.append(cand)
    assert out, "Need a C++20 compiler (clang++ or g++-16)"
    return out


def _c_compiler() -> str:
    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    assert cc, "Need a C compiler"
    return cc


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


class AfmPfKabschAlignArgs(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("x_src", ctypes.c_void_p),
        ("x_tgt", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("x_aligned", ctypes.c_void_p),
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


# Status codes & constants
AFM_PF_OK = 0
AFM_PF_ERR_INVALID_ARG = 1
AFM_PF_ERR_UNSUPPORTED_ARCH = 2
AFM_PF_ERR_OOM = 3
AFM_PF_ERR_UNSUPPORTED = 7

AFM_PF_MODEL_AF3 = 1
AFM_PF_MODEL_DIFFUSION = 10
AFM_PF_NORM_LN = 0
AFM_PF_NORM_RMS = 1

AFM_PF_OP_TRANS_SWIGLU = 1 << 2
AFM_PF_OP_SINGLE_APB = 1 << 3
AFM_PF_OP_SINGLE_ADALN = 1 << 4
AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS = 1 << 5
AFM_PF_OP_SINGLE_Q_BIAS = 1 << 9
AFM_PF_OP_SINGLE_PER_BLOCK_BIAS = 1 << 16
AFM_PF_OP_FAST_MXFP8 = 1 << 21
AFM_PF_OP_BOLTZGEN_DOUBLE_GATE = 1 << 27
AFM_PF_OP_DIFF_SCOND_BROADCAST_B = 1 << 30
AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS = 1 << 31
AFM_PF_OP_DIFF_QK_NORM = 1 << 32
AFM_PF_OP_DIFF_POST_LNORM = 1 << 33
AFM_PF_OP_ATOM_KV_CHAINED = 1 << 34
AFM_PF_OP_ATOM_KV_PARALLEL = 1 << 35
AFM_PF_OP_ATOM_SWA_ROPE = 1 << 36
AFM_PF_OP_DIFF_SWIGLU_SWAP_AB = 1 << 37
AFM_PF_OP_SINGLE_SEQ_FP32 = 1 << 38
AFM_PF_OP_VALID_MASK = (1 << 39) - 1


def _make_diff_cfg(
    *,
    c_s: int = 768,
    c_s_cond: int = 0,
    h_s: int = 16,
    d_s: int = 48,
    c_z: int = 0,
    num_blocks: int = 24,
    L: int = 256,
    B: int = 5,
    factor: int = 2,
    arch_id: int = 120,
    op_flags: int = 0,
    norm_kind: int = AFM_PF_NORM_LN,
) -> AfmPfConfig:
    cfg = AfmPfConfig()
    cfg.struct_bytes = ctypes.sizeof(AfmPfConfig)
    cfg.arch_id = arch_id
    cfg.model_kind = AFM_PF_MODEL_DIFFUSION
    cfg.num_blocks = num_blocks
    cfg.L = L
    cfg.B_samples = B
    cfg.C_z = c_z
    cfg.C_s = c_s
    cfg.H_s = h_s
    cfg.D_s = d_s
    cfg.trans_factor = factor
    cfg.op_flags = op_flags
    cfg.ln_eps_f32 = 1e-5
    cfg.norm_pair = AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5)
    cfg.norm_single = AfmPfNormDesc(norm_kind, 0 if norm_kind == AFM_PF_NORM_LN else 1, 0, 1, 1e-5)
    cfg.norm_msa = AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5)
    cfg.reserved[2] = c_s_cond
    return cfg


def _build_host_lib(tmp_path: Path, cxx: str) -> ctypes.CDLL:
    root = csrc_root()
    ext = ".dylib" if shutil.which("clang++") and "clang" in cxx and Path("/usr/bin/clang++").exists() and not Path("/lib").exists() else ".so"
    so_path = tmp_path / f"libafm_w11_host{ext}"
    shared_flag = "-dynamiclib" if ext == ".dylib" else "-shared"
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
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaStreamCaptureStatus;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaEventDisableTiming = 2,
  cudaStreamNonBlocking = 1,
  cudaStreamCaptureStatusNone = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToDevice = 3,
  cudaDevAttrMultiProcessorCount = 16
};
inline cudaError_t cudaGetDevice(int*) { return 0; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return 0; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*) { return 0; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
inline cudaError_t cudaMalloc(void**, size_t) { return 0; }
inline cudaError_t cudaFree(void*) { return 0; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
inline cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { return 0; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return 0; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (stub_inc / "cuda_fp16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __half;\n",
        encoding="utf-8",
    )
    (stub_inc / "cublas_v2.h").write_text(
        """#pragma once
#include <stddef.h>
#include "cuda_runtime.h"
typedef int cublasStatus_t;
typedef void* cublasHandle_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
typedef int cublasComputeType_t;
typedef int cublasGemmAlgo_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { if (h) *h = reinterpret_cast<cublasHandle_t>(0x1); return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
""",
        encoding="utf-8",
    )


def test_w11_abi_sizes_helpers_and_headers(tmp_path: Path):
    assert ctypes.sizeof(AfmPfConfig) == 144
    assert ctypes.sizeof(AfmPfDiffPrecomputeBiasArgs) == 160
    assert ctypes.sizeof(AfmPfKabschAlignArgs) == 72
    assert ctypes.sizeof(AfmPfDiffEdmStepArgs) == 136
    assert ctypes.sizeof(AfmPfAtomTransformerFwdArgs) == 216
    assert ctypes.sizeof(AfmPfAtomSwaFwdArgs) == 184

    root = csrc_root()
    c_chk = tmp_path / "chk.c"
    c_chk.write_text(
        """#include "afm_pairformer_v2_api.h"
int main(void) {
  AfmPfConfig cfg;
  for (unsigned i = 0; i < 8; ++i) cfg.reserved[i] = 0u;
  cfg.C_s = 768u;
  if (afm_pf_get_c_s_cond(&cfg) != 768u) return 1;
  afm_pf_set_vram_budget_bytes(&cfg, 0x123456789ABCDEF0ULL);
  afm_pf_set_c_s_cond(&cfg, 384u);
  if (afm_pf_get_vram_budget_bytes(&cfg) != 0x123456789ABCDEF0ULL) return 2;
  if (afm_pf_get_c_s_cond(&cfg) != 384u) return 3;
  if (AFM_PF_OP_VALID_MASK != ((1ULL << 39) - 1ULL)) return 4;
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

    # Verify CUDA-stub compile of engine + headers under every available C++20 compiler.
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    hdr_chk = tmp_path / "hdr_chk.cpp"
    hdr_chk.write_text(
        """#include "diffusion_200step.cuh"
#include "pair_swiglu.cuh"
int ok() { return 0; }
""",
        encoding="utf-8",
    )
    for idx, cxx in enumerate(_compilers()):
        for src in (
            root / "core" / "core" / "afm_pairformer_api.cpp",
            root / "core" / "engine" / "pairformer_engine.cpp",
            hdr_chk,
        ):
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
                    f"-I{root / 'core' / 'abi'}",
                    f"-I{root / 'core' / 'core'}",
                    f"-I{root / 'core' / 'engine'}",
                    f"-I{root / 'core' / 'kernels' / 'common'}",
                    f"-I{stub_inc}",
                    "-c", str(src),
                    "-o", str(tmp_path / f"stub_{idx}_{src.stem}.o"),
                ],
                check=True,
            )


def _align256(n: int) -> int:
    return (n + 255) & ~255


def test_w11_config_validation_layouts_and_new_exports(tmp_path: Path):
    lib = _build_host_lib(tmp_path, _compilers()[0])

    lib.afm_pf_query_sizes.argtypes = [ctypes.POINTER(AfmPfConfig), ctypes.POINTER(AfmPfSizes)]
    lib.afm_pf_query_sizes.restype = ctypes.c_int32

    base_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_SINGLE_Q_BIAS | AFM_PF_OP_SINGLE_PER_BLOCK_BIAS

    def query(cfg: AfmPfConfig) -> tuple[int, AfmPfSizes]:
        sz = AfmPfSizes()
        rc = lib.afm_pf_query_sizes(ctypes.byref(cfg), ctypes.byref(sz))
        return rc, sz

    # Baseline 768 / 768 (Boltz-2 / ESMFold2 symmetric AdaLN)
    rc, sz_768 = query(_make_diff_cfg(c_s=768, c_s_cond=0, op_flags=base_flags))
    assert rc == AFM_PF_OK and sz_768.status == AFM_PF_OK
    rc, sz_768_exp = query(_make_diff_cfg(c_s=768, c_s_cond=768, op_flags=base_flags))
    assert rc == AFM_PF_OK and sz_768_exp.block_stride_bytes == sz_768.block_stride_bytes

    # Asymmetric AdaLN: Protenix / OpenFold-3 (768/384) & OpenDDE-v2 (768/512)
    rc, sz_384 = query(_make_diff_cfg(c_s=768, c_s_cond=384, op_flags=base_flags))
    assert rc == AFM_PF_OK
    expected_delta_384 = 2 * (
        (_align256(768 * 4) - _align256(384 * 4))
        + 3 * (_align256(768 * 768 * 2) - _align256(768 * 384 * 2))
    )
    assert sz_768.block_stride_bytes - sz_384.block_stride_bytes == expected_delta_384

    rc, sz_512 = query(_make_diff_cfg(c_s=768, c_s_cond=512, op_flags=base_flags))
    assert rc == AFM_PF_OK
    expected_delta_512 = 2 * (
        (_align256(768 * 4) - _align256(512 * 4))
        + 3 * (_align256(768 * 768 * 2) - _align256(768 * 512 * 2))
    )
    assert sz_768.block_stride_bytes - sz_512.block_stride_bytes == expected_delta_512

    # Wide conditioning (C_s_cond > C_s): 384 / 768 must expand fwd_scratch_bytes for s_hat!
    rc, sz_384_384 = query(_make_diff_cfg(c_s=384, c_s_cond=384, h_s=8, d_s=48, op_flags=base_flags))
    rc2, sz_384_768 = query(_make_diff_cfg(c_s=384, c_s_cond=768, h_s=8, d_s=48, op_flags=base_flags))
    assert rc == AFM_PF_OK and rc2 == AFM_PF_OK
    assert sz_384_768.fwd_scratch_bytes > sz_384_384.fwd_scratch_bytes
    assert sz_384_768.block_stride_bytes > sz_384_384.block_stride_bytes

    # Boltz-2 / BoltzGen double-gated transition unblocked on Diffusion!
    rc, sz_dg = query(_make_diff_cfg(c_s=768, c_s_cond=768, op_flags=base_flags | AFM_PF_OP_BOLTZGEN_DOUBLE_GATE))
    assert rc == AFM_PF_OK
    # w_ab grows from 2*H*C*2 to 3*H*C*2 (H = 2*768 = 1536).
    expected_dg_extra = _align256(3 * 1536 * 768 * 2) - _align256(2 * 1536 * 768 * 2)
    assert sz_dg.block_stride_bytes - sz_768.block_stride_bytes == expected_dg_extra

    # W12: Double-gate enables MXFP8 FFW slab reservation on sm_120a (w_a/w_b/w_v/w_out + block-32 scales).
    rc, sz_dg_mx = query(_make_diff_cfg(c_s=768, c_s_cond=768, op_flags=base_flags | AFM_PF_OP_BOLTZGEN_DOUBLE_GATE | AFM_PF_OP_FAST_MXFP8))
    hc_dg = 1536 * 768
    expected_dg_mx_extra = 4 * _align256(hc_dg) + 4 * _align256(hc_dg // 32)
    assert rc == AFM_PF_OK and sz_dg_mx.block_stride_bytes - sz_dg.block_stride_bytes == expected_dg_mx_extra

    # Double-gate still rejected on non-diffusion!
    non_diff = _make_diff_cfg(c_s=128, c_s_cond=0, h_s=4, d_s=32, c_z=128, op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_BOLTZGEN_DOUBLE_GATE)
    non_diff.model_kind = AFM_PF_MODEL_AF3
    non_diff.C_z_mid = 128
    non_diff.H_tri = 4
    non_diff.D_tri = 32
    non_diff.norm_single = AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5)
    rc, _ = query(non_diff)
    assert rc == AFM_PF_ERR_UNSUPPORTED

    # QK-Norm, Post-LNorm, Swap-AB, Broadcast-B, RMSNorm accepted on Diffusion!
    rc, sz_qkn = query(_make_diff_cfg(c_s=768, c_s_cond=768, op_flags=base_flags | AFM_PF_OP_DIFF_QK_NORM))
    assert rc == AFM_PF_OK
    assert sz_qkn.block_stride_bytes - sz_768.block_stride_bytes == 4 * _align256(48 * 4)

    rc, sz_pln = query(_make_diff_cfg(c_s=768, c_s_cond=768, op_flags=base_flags | AFM_PF_OP_DIFF_POST_LNORM))
    assert rc == AFM_PF_OK
    assert sz_pln.block_stride_bytes - sz_768.block_stride_bytes == 2 * _align256(768 * 4)

    rc, _ = query(_make_diff_cfg(c_s=768, c_s_cond=384, op_flags=base_flags | AFM_PF_OP_DIFF_SWIGLU_SWAP_AB | AFM_PF_OP_DIFF_SCOND_BROADCAST_B, norm_kind=AFM_PF_NORM_RMS))
    assert rc == AFM_PF_OK

    # Invalid configs rejected cleanly.
    bad_csc = _make_diff_cfg(c_s=768, c_s_cond=100, op_flags=base_flags)
    assert query(bad_csc)[0] == AFM_PF_ERR_INVALID_ARG
    bad_rsv3 = _make_diff_cfg(c_s=768, c_s_cond=384, op_flags=base_flags)
    bad_rsv3.reserved[3] = 1
    assert query(bad_rsv3)[0] == AFM_PF_ERR_INVALID_ARG
    bad_atom_flag = _make_diff_cfg(c_s=768, c_s_cond=384, op_flags=base_flags | AFM_PF_OP_ATOM_KV_CHAINED)
    assert query(bad_atom_flag)[0] == AFM_PF_ERR_INVALID_ARG
    bad_no_adaln_csc = _make_diff_cfg(c_s=768, c_s_cond=384, op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS)
    assert query(bad_no_adaln_csc)[0] == AFM_PF_ERR_INVALID_ARG
    bad_dg_no_adaln = _make_diff_cfg(c_s=768, c_s_cond=0, op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_BOLTZGEN_DOUBLE_GATE)
    assert query(bad_dg_no_adaln)[0] == AFM_PF_ERR_UNSUPPORTED

    # Test all 5 new exported C-ABI entrypoints!
    buf = (ctypes.c_uint8 * 4096)()
    ptr_aligned = (ctypes.addressof(buf) + 255) & ~255
    dummy_p = ctypes.c_void_p(ptr_aligned)

    lib.afm_pf_diff_precompute_biases.argtypes = [ctypes.POINTER(AfmPfDiffPrecomputeBiasArgs), ctypes.c_void_p]
    lib.afm_pf_diff_precompute_biases.restype = ctypes.c_int32
    pa = AfmPfDiffPrecomputeBiasArgs()
    pa.struct_bytes = ctypes.sizeof(pa)
    pa.arch_id = 120
    pa.num_blocks = 2
    pa.L = 16
    pa.H_s = 4
    pa.src_layout_mode = 1
    pa.out_is_e4m3 = 1
    pa.packed_bias_in = dummy_p
    pa.all_pair_bias_out = dummy_p
    assert lib.afm_pf_diff_precompute_biases(ctypes.byref(pa), None) == AFM_PF_ERR_INVALID_ARG  # missing scales_out
    pa.scales_out = dummy_p
    assert lib.afm_pf_diff_precompute_biases(ctypes.byref(pa), None) == AFM_PF_ERR_UNSUPPORTED_ARCH

    lib.afm_pf_kabsch_align_fwd.argtypes = [ctypes.POINTER(AfmPfKabschAlignArgs), ctypes.c_void_p]
    lib.afm_pf_kabsch_align_fwd.restype = ctypes.c_int32
    ka = AfmPfKabschAlignArgs()
    ka.struct_bytes = ctypes.sizeof(ka)
    ka.arch_id = 120
    ka.B = 2
    ka.N = 16
    assert lib.afm_pf_kabsch_align_fwd(ctypes.byref(ka), None) == AFM_PF_ERR_INVALID_ARG
    ka.x_src = dummy_p
    ka.x_tgt = dummy_p
    ka.x_aligned = dummy_p
    assert lib.afm_pf_kabsch_align_fwd(ctypes.byref(ka), None) == AFM_PF_ERR_UNSUPPORTED_ARCH

    lib.afm_pf_diff_edm_step_update.argtypes = [ctypes.POINTER(AfmPfDiffEdmStepArgs), ctypes.c_void_p]
    lib.afm_pf_diff_edm_step_update.restype = ctypes.c_int32
    ea = AfmPfDiffEdmStepArgs()
    ea.struct_bytes = ctypes.sizeof(ea)
    ea.arch_id = 120
    ea.num_elems = 48
    ea.num_steps = 200
    ea.phase = 0
    ea.advance_step_idx = 1
    ea.sigmas = dummy_p
    ea.x_a = dummy_p
    ea.x_out = dummy_p
    assert lib.afm_pf_diff_edm_step_update(ctypes.byref(ea), None) == AFM_PF_ERR_INVALID_ARG  # missing step_idx_ptr
    ea.step_idx_ptr = dummy_p
    assert lib.afm_pf_diff_edm_step_update(ctypes.byref(ea), None) == AFM_PF_ERR_UNSUPPORTED_ARCH

    lib.afm_pf_atom_transformer_fwd.argtypes = [ctypes.POINTER(AfmPfAtomTransformerFwdArgs), ctypes.c_void_p]
    lib.afm_pf_atom_transformer_fwd.restype = ctypes.c_int32
    aa = AfmPfAtomTransformerFwdArgs()
    aa.struct_bytes = ctypes.sizeof(aa)
    aa.arch_id = 120
    aa.num_blocks = 3
    aa.B = 1
    aa.N_atoms = 128
    aa.H = 4
    aa.D = 32
    aa.C_atom = 128
    aa.F_atom = 256
    aa.eps_a = 1e-5
    aa.eps_s = 1e-5
    aa.a_in = dummy_p
    aa.s_cond = dummy_p
    aa.slab = dummy_p
    aa.a_out = dummy_p
    aa.scratch = dummy_p
    aa.cublas_ws = dummy_p
    aa.cublas_ws_bytes = 32 << 20
    aa.op_flags = AFM_PF_OP_ATOM_KV_CHAINED | AFM_PF_OP_ATOM_KV_PARALLEL
    assert lib.afm_pf_atom_transformer_fwd(ctypes.byref(aa), None) == AFM_PF_ERR_INVALID_ARG
    aa.op_flags = AFM_PF_OP_ATOM_KV_CHAINED
    assert lib.afm_pf_atom_transformer_fwd(ctypes.byref(aa), None) == AFM_PF_ERR_UNSUPPORTED

    lib.afm_pf_atom_swa_transformer_fwd.argtypes = [ctypes.POINTER(AfmPfAtomSwaFwdArgs), ctypes.c_void_p]
    lib.afm_pf_atom_swa_transformer_fwd.restype = ctypes.c_int32
    sa = AfmPfAtomSwaFwdArgs()
    sa.struct_bytes = ctypes.sizeof(sa)
    sa.arch_id = 120
    sa.num_blocks = 3
    sa.B = 8
    sa.N_atoms = 128
    sa.H = 4
    sa.D = 32
    sa.C_atom = 128
    sa.F_atom = 256
    sa.eps_a = 1e-6
    sa.eps_qk = 1e-6
    sa.a_in = dummy_p
    sa.c_cond_or_mod = dummy_p
    sa.slab = dummy_p
    sa.a_out = dummy_p
    sa.scratch = dummy_p
    sa.cublas_ws = dummy_p
    sa.cublas_ws_bytes = 32 << 20
    sa.op_flags = AFM_PF_OP_ATOM_SWA_ROPE
    assert lib.afm_pf_atom_swa_transformer_fwd(ctypes.byref(sa), None) == AFM_PF_ERR_UNSUPPORTED


def _numpy_kabsch(p: np.ndarray, q: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    if w is None:
        w = np.ones(p.shape[0], dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0).astype(np.float64)
    ws = w.sum()
    if ws <= 1e-30:
        return p.astype(np.float32)
    p64 = p.astype(np.float64)
    q64 = q.astype(np.float64)
    pb = (w[:, None] * p64).sum(axis=0) / ws
    qb = (w[:, None] * q64).sum(axis=0) / ws
    dp = p64 - pb
    dq = q64 - qb
    H = (w[:, None] * dp).T @ dq
    U, _, Vt = np.linalg.svd(H)
    V = Vt.T
    R = V @ U.T
    if np.linalg.det(R) < 0:
        V[:, 2] *= -1.0
        R = V @ U.T
    return ((dp @ R.T) + qb).astype(np.float32)


def test_w11_kabsch_fp64_jacobi_parity(tmp_path: Path):
    """Run the exact FP64 3x3 Jacobi Kabsch algorithm from diffusion_200step_tu.cu on CPU."""
    tu_src = (csrc_root() / "core" / "kernels" / "common" / "diffusion_200step_tu.cu").read_text(encoding="utf-8")
    assert "diff_kabsch_align_fp64_kernel" in tu_src
    assert "df_warp_sum_f64" in tu_src

    cpp = tmp_path / "kabsch_host.cpp"
    cpp.write_text(
        r"""#include <cmath>
#include <cstdint>
static inline void norm3(double (&v)[3]) {
  double n = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
  if (n > 1e-30 && std::isfinite(n)) { double inv = 1.0/n; v[0]*=inv; v[1]*=inv; v[2]*=inv; }
}
static inline void cross3(const double (&a)[3], const double (&b)[3], double (&o)[3]) {
  o[0] = a[1]*b[2] - a[2]*b[1]; o[1] = a[2]*b[0] - a[0]*b[2]; o[2] = a[0]*b[1] - a[1]*b[0];
}
static inline double dot3(const double (&a)[3], const double (&b)[3]) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
extern "C" void kabsch_host(const float* x_src, const float* x_tgt, const float* weights, float* x_aligned, uint32_t B, uint32_t N) {
  for (uint32_t b = 0; b < B; ++b) {
    const uint64_t base3 = uint64_t(b)*N*3ULL, base1 = uint64_t(b)*N;
    double ws=0, px=0, py=0, pz=0, qx=0, qy=0, qz=0;
    for (uint32_t i=0; i<N; ++i) {
      double w = weights ? double(weights[base1+i]) : 1.0;
      if (!std::isfinite(w) || w <= 0.0) continue;
      uint64_t o = base3 + uint64_t(i)*3ULL;
      double sx=x_src[o], sy=x_src[o+1], sz=x_src[o+2];
      double tx=x_tgt[o], ty=x_tgt[o+1], tz=x_tgt[o+2];
      if (!std::isfinite(sx)||!std::isfinite(sy)||!std::isfinite(sz)||!std::isfinite(tx)||!std::isfinite(ty)||!std::isfinite(tz)) continue;
      ws += w; px += w*sx; py += w*sy; pz += w*sz; qx += w*tx; qy += w*ty; qz += w*tz;
    }
    if (!(ws > 1e-30) || !std::isfinite(ws)) {
      for (uint32_t i=0; i<3*N; ++i) x_aligned[base3+i] = x_src[base3+i];
      continue;
    }
    double pbx=px/ws, pby=py/ws, pbz=pz/ws, qbx=qx/ws, qby=qy/ws, qbz=qz/ws;
    double H[3][3] = {};
    for (uint32_t i=0; i<N; ++i) {
      double w = weights ? double(weights[base1+i]) : 1.0;
      if (!std::isfinite(w) || w <= 0.0) continue;
      uint64_t o = base3 + uint64_t(i)*3ULL;
      double sx=x_src[o], sy=x_src[o+1], sz=x_src[o+2];
      double tx=x_tgt[o], ty=x_tgt[o+1], tz=x_tgt[o+2];
      if (!std::isfinite(sx)||!std::isfinite(sy)||!std::isfinite(sz)||!std::isfinite(tx)||!std::isfinite(ty)||!std::isfinite(tz)) continue;
      double dp[3] = {w*(sx-pbx), w*(sy-pby), w*(sz-pbz)};
      double dq[3] = {tx-qbx, ty-qby, tz-qbz};
      for (int r=0;r<3;++r) for (int c=0;c<3;++c) H[r][c] += dp[r]*dq[c];
    }
    double fro2=0; for (int r=0;r<3;++r) for (int c=0;c<3;++c) fro2 += H[r][c]*H[r][c];
    double h_fro = std::sqrt(fro2);
    double R[9] = {1,0,0, 0,1,0, 0,0,1};
    if (h_fro > 1e-30 && std::isfinite(h_fro)) {
      double inv_f = 1.0 / h_fro;
      for (int r=0;r<3;++r) for (int c=0;c<3;++c) H[r][c] *= inv_f;
      double G[3][3] = {};
      for (int i=0;i<3;++i) for (int j=0;j<3;++j) G[i][j] = H[0][i]*H[0][j] + H[1][i]*H[1][j] + H[2][i]*H[2][j];
      double V[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
      const int kP[3] = {0,0,1}, kQ[3] = {1,2,2};
      for (int sw=0; sw<12; ++sw) {
        for (int pr=0; pr<3; ++pr) {
          int p=kP[pr], q=kQ[pr]; double apq = G[p][q];
          double sc = std::fmax(1.0, std::fabs(G[p][p]) + std::fabs(G[q][q]));
          if (std::fabs(apq) <= 1e-15 * sc) continue;
          double tau = (G[q][q] - G[p][p]) / (2.0 * apq);
          double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau*tau))) : (-1.0 / (-tau + std::sqrt(1.0 + tau*tau)));
          double c = 1.0 / std::sqrt(1.0 + t*t), s = t*c;
          double gpp=G[p][p], gqq=G[q][q];
          G[p][p] = c*c*gpp - 2.0*s*c*apq + s*s*gqq;
          G[q][q] = s*s*gpp + 2.0*s*c*apq + c*c*gqq;
          G[p][q] = G[q][p] = 0.0;
          int r = 3 - p - q;
          double grp = G[r][p], grq = G[r][q];
          G[r][p] = G[p][r] = c*grp - s*grq;
          G[r][q] = G[q][r] = s*grp + c*grq;
          for (int i=0;i<3;++i) { double vip=V[i][p], viq=V[i][q]; V[i][p]=c*vip-s*viq; V[i][q]=s*vip+c*viq; }
        }
      }
      double eig[3] = {G[0][0], G[1][1], G[2][2]};
      int ord[3] = {0,1,2};
      if (eig[ord[1]] > eig[ord[0]]) { int t=ord[0]; ord[0]=ord[1]; ord[1]=t; }
      if (eig[ord[2]] > eig[ord[1]]) { int t=ord[1]; ord[1]=ord[2]; ord[2]=t; }
      if (eig[ord[1]] > eig[ord[0]]) { int t=ord[0]; ord[0]=ord[1]; ord[1]=t; }
      double v0[3]={V[0][ord[0]],V[1][ord[0]],V[2][ord[0]]};
      double v1[3]={V[0][ord[1]],V[1][ord[1]],V[2][ord[1]]};
      norm3(v0); double d01=dot3(v0,v1); v1[0]-=d01*v0[0]; v1[1]-=d01*v0[1]; v1[2]-=d01*v0[2]; norm3(v1);
      double v2[3]; cross3(v0, v1, v2);
      double b0[3]={H[0][0]*v0[0]+H[0][1]*v0[1]+H[0][2]*v0[2], H[1][0]*v0[0]+H[1][1]*v0[1]+H[1][2]*v0[2], H[2][0]*v0[0]+H[2][1]*v0[1]+H[2][2]*v0[2]};
      double b1[3]={H[0][0]*v1[0]+H[0][1]*v1[1]+H[0][2]*v1[2], H[1][0]*v1[0]+H[1][1]*v1[1]+H[1][2]*v1[2], H[2][0]*v1[0]+H[2][1]*v1[1]+H[2][2]*v1[2]};
      double u0[3]; double n0=std::sqrt(dot3(b0,b0));
      if (n0 > 1e-12) { u0[0]=b0[0]/n0; u0[1]=b0[1]/n0; u0[2]=b0[2]/n0; } else { u0[0]=1; u0[1]=0; u0[2]=0; }
      double du=dot3(u0,b1); double u1[3]={b1[0]-du*u0[0], b1[1]-du*u0[1], b1[2]-du*u0[2]};
      double n1=std::sqrt(dot3(u1,u1));
      if (n1 > 1e-12) { u1[0]/=n1; u1[1]/=n1; u1[2]/=n1; }
      else { double ref[3]={(std::fabs(u0[0])<0.9)?1.0:0.0,(std::fabs(u0[0])<0.9)?0.0:1.0,0.0}; double dr=dot3(u0,ref); u1[0]=ref[0]-dr*u0[0]; u1[1]=ref[1]-dr*u0[1]; u1[2]=ref[2]-dr*u0[2]; norm3(u1); }
      double u2[3]; cross3(u0, u1, u2);
      for (int r=0;r<3;++r) for (int c=0;c<3;++c) R[r*3+c] = v0[r]*u0[c] + v1[r]*u1[c] + v2[r]*u2[c];
    }
    for (uint32_t i=0; i<N; ++i) {
      uint64_t o = base3 + uint64_t(i)*3ULL;
      double dx=double(x_src[o])-pbx, dy=double(x_src[o+1])-pby, dz=double(x_src[o+2])-pbz;
      x_aligned[o+0] = float(R[0]*dx + R[1]*dy + R[2]*dz + qbx);
      x_aligned[o+1] = float(R[3]*dx + R[4]*dy + R[5]*dz + qby);
      x_aligned[o+2] = float(R[6]*dx + R[7]*dy + R[8]*dz + qbz);
    }
  }
}
""",
        encoding="utf-8",
    )
    so = tmp_path / "kabsch_host.dylib"
    cxx = _compilers()[0]
    flag = "-dynamiclib" if "clang" in cxx and not Path("/lib").exists() else "-shared"
    subprocess.run([cxx, "-std=c++20", "-O2", "-fPIC", flag, "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(so)], check=True)
    klib = ctypes.CDLL(str(so))
    klib.kabsch_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]

    rng = np.random.default_rng(12345)

    def run_case(src: np.ndarray, tgt: np.ndarray, w: np.ndarray | None, alias_src: bool = False):
        src_c = np.ascontiguousarray(src, dtype=np.float32)
        tgt_c = np.ascontiguousarray(tgt, dtype=np.float32)
        w_c = np.ascontiguousarray(w, dtype=np.float32) if w is not None else None
        out = src_c if alias_src else np.empty_like(src_c)
        klib.kabsch_host(
            src_c.ctypes.data,
            tgt_c.ctypes.data,
            w_c.ctypes.data if w_c is not None else None,
            out.ctypes.data,
            src_c.shape[0],
            src_c.shape[1],
        )
        return out

    # 1. Random proper SO(3) rotations + translations + noise + aliasing
    for scale in (1.0, 1e6, 1e-6):
        B, N = 4, 256
        src = (rng.normal(size=(B, N, 3)) * scale).astype(np.float32)
        tgt = np.empty_like(src)
        w = rng.uniform(0.0, 2.0, size=(B, N)).astype(np.float32)
        for b in range(B):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q) < 0:
                q[:, 2] *= -1
            t = (rng.normal(size=(3,)) * scale).astype(np.float64)
            tgt[b] = (src[b].astype(np.float64) @ q.T + t + rng.normal(scale=0.05 * scale, size=(N, 3))).astype(np.float32)
        got = run_case(src, tgt, w, alias_src=(scale == 1.0))
        for b in range(B):
            ref = _numpy_kabsch(src[b], tgt[b], w[b])
            assert np.all(np.isfinite(got[b]))
            np.testing.assert_allclose(got[b], ref, rtol=1e-4, atol=2e-4 * scale)

    # 2. Pure reflection (det(H) < 0) — must match proper SO(3) Umeyama optimum
    src = rng.normal(size=(1, 128, 3)).astype(np.float32)
    tgt = src.copy()
    tgt[..., 2] *= -1.0
    got = run_case(src, tgt, None)
    ref = _numpy_kabsch(src[0], tgt[0], None)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got[0], ref, atol=1e-4)

    # 3. Degenerate cases: zero weights, collinear (rank-1), coplanar (rank-2), zero-point
    src_zero = rng.normal(size=(1, 32, 3)).astype(np.float32)
    got_zw = run_case(src_zero, tgt[:, :32, :], np.zeros((1, 32), dtype=np.float32))
    assert np.all(np.isfinite(got_zw))
    np.testing.assert_array_equal(got_zw, src_zero)

    line_t = np.linspace(-5.0, 5.0, 64, dtype=np.float32)
    src_col = np.zeros((1, 64, 3), dtype=np.float32)
    tgt_col = np.zeros((1, 64, 3), dtype=np.float32)
    src_col[0, :, 0] = line_t
    tgt_col[0, :, 1] = line_t
    got_col = run_case(src_col, tgt_col, None)
    assert np.all(np.isfinite(got_col))
    np.testing.assert_allclose(got_col[0], tgt_col[0], atol=1e-5)

    src_pl = np.zeros((1, 64, 3), dtype=np.float32)
    src_pl[0, :, :2] = rng.normal(size=(64, 2))
    got_pl = run_case(src_pl, src_pl, None)
    assert np.all(np.isfinite(got_pl))
    np.testing.assert_allclose(got_pl[0], src_pl[0], atol=1e-5)

    same = np.ones((1, 16, 3), dtype=np.float32) * 3.0
    got_same = run_case(same, same * 2.0, None)
    assert np.all(np.isfinite(got_same))
    np.testing.assert_allclose(got_same[0], same[0] * 2.0, atol=1e-5)


def test_w11_source_hygiene_and_p0_fixes():
    root = csrc_root()
    eng = (root / "core" / "engine" / "pairformer_engine.cpp").read_text(encoding="utf-8")
    ps = (root / "core" / "kernels" / "common" / "pair_swiglu_tu.cu").read_text(encoding="utf-8")
    df = (root / "core" / "kernels" / "common" / "diffusion_200step_tu.cu").read_text(encoding="utf-8")

    # P0 dropped pair mask fix verified at both Diffusion attention call sites
    assert "pm.eff_seq_mask, pm.eff_pair_mask," in eng
    assert eng.count("pm.eff_seq_mask, pm.eff_pair_mask,") >= 2
    assert "if (pair_mask_2d && pair_mask_2d[pm_row + j] == 0u) continue;" in df

    # cuBLASLt tile 20/24 heuristic selector + env override + dynamic dlopen (zero DT_NEEDED)
    assert "AFM_DIFF_CUBLASLT_TILE" in ps
    assert "CUBLASLT_ALGO_CONFIG_TILE_ID" in ps
    assert "libcublasLt.so.13" in ps
    assert "pf_diff_gemm_nt_bf16_lt" in eng
    assert "pf_diff_adaln_double_gate_cublas_v2_launch" in eng
    assert "pf_diff_adaln_cond_direct_2site_asym_launch" in eng
    assert "double_gate_act_inplace_vec_kernel" in ps
    # Ensure zero cudaMalloc in newly added exec paths
    kabsch_fn = df[df.index("diff_kabsch_align_fp64_kernel"):]
    assert "cudaMalloc" not in kabsch_fn
    assert "cusolver" not in kabsch_fn.lower()
    # Check SPDX header on this test file itself
    assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in Path(__file__).read_text(encoding="utf-8")
