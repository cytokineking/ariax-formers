"""Phase 3A Pairformer C-ABI v2.1 core, headers, 6-arch compile, and math checks (CPU-only)."""
from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root

# Constants mirrored from csrc/core/abi/afm_pairformer_v2_api.h.
AFM_PF_API_VERSION = 1
AFM_PF_CUBLAS_WS_BYTES = 32 << 20
AFM_PF_ALIGN = 256

AFM_PF_OK = 0
AFM_PF_ERR_INVALID_ARG = 1
AFM_PF_ERR_UNSUPPORTED_ARCH = 2
AFM_PF_ERR_OOM = 3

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


def _make_cfg(**kw) -> AfmPfConfig:
    cfg = AfmPfConfig()
    cfg.struct_bytes = ctypes.sizeof(AfmPfConfig)
    cfg.arch_id = kw.pop("arch_id", 120)
    cfg.model_kind = kw.pop("model_kind", AFM_PF_MODEL_AF3)
    cfg.num_blocks = kw.pop("num_blocks", 48)
    cfg.L = kw.pop("L", 128)
    cfg.B_samples = kw.pop("B_samples", 1)
    cfg.N_msa = kw.pop("N_msa", 0)
    cfg.C_z = kw.pop("C_z", 128)
    cfg.C_z_mid = kw.pop("C_z_mid", 128)
    cfg.C_s = kw.pop("C_s", 384)
    cfg.C_m = kw.pop("C_m", 0)
    cfg.H_tri = kw.pop("H_tri", 4)
    cfg.D_tri = kw.pop("D_tri", 32)
    cfg.H_s = kw.pop("H_s", 16)
    cfg.D_s = kw.pop("D_s", 24)
    cfg.H_m = kw.pop("H_m", 0)
    cfg.D_m = kw.pop("D_m", 0)
    cfg.trans_factor = kw.pop("trans_factor", 4)
    cfg.op_flags = kw.pop(
        "op_flags",
        AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_Q_BIAS,
    )
    cfg.ln_eps_f32 = kw.pop("ln_eps_f32", 1e-5)
    cfg.norm_pair = kw.pop("norm_pair", AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5))
    cfg.norm_single = kw.pop("norm_single", AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5))
    cfg.norm_msa = kw.pop("norm_msa", AfmPfNormDesc(AFM_PF_NORM_LN, 1, 0, 0, 1e-5))
    assert not kw, f"Unexpected kwargs: {kw}"
    return cfg


from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY, find_cxx_compilers


def _compilers() -> list[str]:
    return find_cxx_compilers()


def test_p3a_header_and_export_hygiene():
    root = csrc_root()
    core_dir = root / "core"
    api_h = (core_dir / "abi" / "afm_pairformer_v2_api.h").read_text(encoding="utf-8")
    pf_abi_h = (core_dir / "abi" / "afm_pairformer_abi.h").read_text(encoding="utf-8")
    api_cpp = (core_dir / "core" / "afm_pairformer_api.cpp").read_text(encoding="utf-8")
    eng_hpp = (core_dir / "engine" / "pairformer_engine.hpp").read_text(encoding="utf-8")
    core_ver = (core_dir / "abi" / "afm_core.ver").read_text(encoding="utf-8")
    doc_md = (root.parent / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")

    # Zero XLA/JAX/Torch/pybind11 headers across ALL of csrc/core/.
    forbidden_fw = re.compile(r'#\s*include\s*[<"](xla/|jax/|torch/|ATen/|c10/|pybind11/)', re.I)
    for path in core_dir.rglob("*"):
        if path.is_file() and path.suffix in {".h", ".hpp", ".cuh", ".c", ".cc", ".cpp", ".cu"}:
            assert not forbidden_fw.search(path.read_text(encoding="utf-8", errors="ignore")), path

    # Zero CUDA headers in public C-ABI header and thin C-ABI wrapper.
    forbidden_cuda = re.compile(r'#\s*include\s*[<"](cuda|cublas)', re.I)
    assert not forbidden_cuda.search(api_h)
    assert not forbidden_cuda.search(pf_abi_h)
    assert not forbidden_cuda.search(api_cpp)
    assert not forbidden_cuda.search(eng_hpp)

    # Zero third_party/foldjet includes in our 4 core kernel pairs.
    for stem in ("pair_swiglu", "single_apb", "msa_pwa", "trimul_c256"):
        for ext in (".cuh", "_tu.cu"):
            p = core_dir / "kernels" / "common" / f"{stem}{ext}"
            text = p.read_text(encoding="utf-8")
            assert "foldjet" not in text.lower(), f"Unexpected foldjet reference in {p}"
            assert "cudaMalloc" not in text, f"Forbidden cudaMalloc in {p}"
            assert "cudaFree" not in text, f"Forbidden cudaFree in {p}"
            assert "pf_acquire_cublas" not in text, f"Racy shared cublas handle helper left in {p}"
            assert "LicenseRef-AriaxBio-SAL-1.2" in text

    # Audit regression invariants in CUDA kernel sources (cannot execute nvcc on macOS host).
    msa_pwa_src = (core_dir / "kernels" / "common" / "msa_pwa_tu.cu").read_text(encoding="utf-8")
    assert "std::max<uint64_t>(w_b, 2ULL * vt_b)" in msa_pwa_src
    apb_src = (core_dir / "kernels" / "common" / "single_apb_tu.cu").read_text(encoding="utf-8")
    assert "qi_valid" not in apb_src
    assert "const bool valid_k = (!seq_mask || seq_mask[j] != 0u);" in apb_src
    tm_src = (core_dir / "kernels" / "common" / "trimul_c256_tu.cu").read_text(encoding="utf-8")
    assert "qi_valid" not in tm_src
    ps_h = (core_dir / "kernels" / "common" / "pair_swiglu.cuh").read_text(encoding="utf-8")
    assert "class PfScopedCublas" in ps_h and "std::map<std::pair<int, uintptr_t>, PfCublasSlot>" in ps_h

    # Version script exports afm_pf_* cleanly without leaking any *_ffi symbol.
    ver_nocomment = re.sub(r"/\*.*?\*/", "", core_ver, flags=re.S)
    assert "afm_core_*;" in ver_nocomment
    assert "afm_pf_*;" in ver_nocomment
    assert "_ffi" not in ver_nocomment
    assert "tc2_trunk_*;" not in ver_nocomment

    # ABI v2.1 doc covers key audit corrections.
    for needle in ("PT_SWIGLU_V1", "ESMFold2", "Protenix v2", "OpenFold3", "W(P/n) + b", "afm_pairformer_v2_api.h"):
        assert needle in doc_md

    # Verify Python ctypes struct sizes match C-ABI header constants.
    assert ctypes.sizeof(AfmPfNormDesc) == 8
    assert ctypes.sizeof(AfmPfConfig) == 144
    assert ctypes.sizeof(AfmPfSizes) == 88


def test_p3a_c99_c11_and_6arch_host_compile(tmp_path):
    root = csrc_root()
    abi_dir = root / "core" / "abi"
    core_dir = root / "core" / "core"
    engine_dir = root / "core" / "engine"

    cc = shutil.which("clang") or shutil.which("gcc")
    assert cc, "Need clang or gcc"

    c_chk = tmp_path / "check_pf_api.c"
    c_chk.write_text(
        '#include "afm_pairformer_v2_api.h"\n'
        '#include "afm_pairformer_abi.h"\n'
        'int main(void) { return (int)AFM_PF_API_VERSION - 1; }\n',
        encoding="utf-8",
    )
    for std in ("-std=c99", "-std=c11"):
        subprocess.run(
            [cc, std, "-Wall", "-Wextra", "-Werror", f"-I{abi_dir}", "-fsyntax-only", str(c_chk)],
            check=True,
        )
    bad_pack = subprocess.run(
        [cc, "-std=c11", "-fpack-struct=4", f"-I{abi_dir}", "-fsyntax-only", str(c_chk)],
        capture_output=True,
        text=True,
    )
    assert bad_pack.returncode != 0, "afm_pairformer_v2_api.h must reject -fpack-struct=4"

    # 6-arch host compile under BOTH clang++ and /opt/homebrew/bin/g++-16!
    compilers = _compilers()
    assert compilers, "Need a C++20 compiler"
    sources = [core_dir / "afm_pairformer_api.cpp", engine_dir / "pairformer_engine.cpp"]
    for cxx in compilers:
        tag = Path(cxx).name
        for aid in (80, 86, 89, 90, 100, 120):
            for src in sources:
                for cuda_flag in ([], ["-DTC2_HAS_CUDA=0"]):
                    out = tmp_path / f"{tag}_{aid}_{src.stem}_{len(cuda_flag)}.o"
                    subprocess.run(
                        [
                            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                            "-Wall", "-Wextra", "-Werror",
                            *cuda_flag, f"-DTC2_ARCH_ID={aid}",
                            f"-I{abi_dir}", f"-I{core_dir}", f"-I{engine_dir}",
                            "-c", str(src), "-o", str(out),
                        ],
                        check=True,
                    )


def test_p3a_cuda_stub_compile_sm90_and_sm120(tmp_path):
    stub_inc = tmp_path / "cuda_stub"
    stub_inc.mkdir()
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

    root = csrc_root()
    cxx = _compilers()[0]
    ps_chk = tmp_path / "check_pf_cublas.cpp"
    ps_chk.write_text(
        '#include "pair_swiglu.cuh"\n'
        'int check_cublas(int dev, cudaStream_t s, void* ws, uint64_t b) {\n'
        '  ariax_formers::pf::PfScopedCublas g(dev, s, ws, b);\n'
        '  return g ? 1 : 0;\n'
        '}\n',
        encoding="utf-8",
    )
    for aid in (90, 120):
        for src in (
            root / "core" / "core" / "afm_pairformer_api.cpp",
            root / "core" / "engine" / "pairformer_engine.cpp",
            ps_chk,
        ):
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={aid}",
                    f"-I{root / 'core' / 'abi'}",
                    f"-I{root / 'core' / 'core'}",
                    f"-I{root / 'core' / 'engine'}",
                    f"-I{root / 'core' / 'kernels' / 'common'}",
                    f"-I{stub_inc}",
                    "-c", str(src),
                    "-o", str(tmp_path / f"cuda_stub_{aid}_{src.stem}.o"),
                ],
                check=True,
            )


def test_p3a_runtime_ctypes_query_sizes_and_exports(tmp_path):
    root = csrc_root()
    cxx = _compilers()[0]
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = tmp_path / f"libafm_pf_cpu{suffix}"
    flag_shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden", flag_shared,
            "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}",
            f"-I{root / 'core' / 'core'}",
            f"-I{root / 'core' / 'engine'}",
            str(root / "core" / "core" / "afm_pairformer_api.cpp"),
            str(root / "core" / "engine" / "pairformer_engine.cpp"),
            "-o", str(lib_path),
        ],
        check=True,
    )

    # Confirm all 7 afm_pf_* symbols are globally exported.
    nm = subprocess.run(["nm", "-gU", str(lib_path)], capture_output=True, text=True, check=True)
    exported = {line.split()[-1].lstrip("_") for line in nm.stdout.splitlines() if line.strip()}
    expected_syms = {
        "afm_pf_api_version",
        "afm_pf_query_sizes",
        "afm_pf_pack_block_weights",
        "afm_pf_pairformer_fwd",
        "afm_pf_msa_module_fwd",
        "afm_pf_diff_transformer_fwd",
        "afm_pf_pairformer_bwd",
    }
    assert expected_syms.issubset(exported), expected_syms - exported

    lib = ctypes.CDLL(str(lib_path))
    lib.afm_pf_api_version.restype = ctypes.c_uint32
    lib.afm_pf_query_sizes.argtypes = [ctypes.POINTER(AfmPfConfig), ctypes.POINTER(AfmPfSizes)]
    lib.afm_pf_query_sizes.restype = ctypes.c_int32
    lib.afm_pf_pack_block_weights.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.afm_pf_pack_block_weights.restype = ctypes.c_int32
    lib.afm_pf_pairformer_fwd.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.afm_pf_pairformer_fwd.restype = ctypes.c_int32
    lib.afm_pf_msa_module_fwd.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.afm_pf_msa_module_fwd.restype = ctypes.c_int32
    lib.afm_pf_diff_transformer_fwd.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.afm_pf_diff_transformer_fwd.restype = ctypes.c_int32
    lib.afm_pf_pairformer_bwd.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.afm_pf_pairformer_bwd.restype = ctypes.c_int32

    assert lib.afm_pf_api_version() == AFM_PF_API_VERSION
    # Null argument rejection across entrypoints.
    assert lib.afm_pf_query_sizes(None, None) == AFM_PF_ERR_INVALID_ARG
    assert lib.afm_pf_pack_block_weights(None, None) == AFM_PF_ERR_INVALID_ARG
    assert lib.afm_pf_pairformer_fwd(None, None) == AFM_PF_ERR_INVALID_ARG
    assert lib.afm_pf_msa_module_fwd(None, None) == AFM_PF_ERR_INVALID_ARG
    assert lib.afm_pf_diff_transformer_fwd(None, None) == AFM_PF_ERR_INVALID_ARG
    assert lib.afm_pf_pairformer_bwd(None, None) == AFM_PF_ERR_INVALID_ARG

    profiles = [
        ("AF3_48xC128", _make_cfg(model_kind=AFM_PF_MODEL_AF3, num_blocks=48, C_z=128, C_z_mid=128), True),
        ("Boltz2_64xC128", _make_cfg(model_kind=AFM_PF_MODEL_BOLTZ2, num_blocks=64, C_z=128, C_z_mid=128), True),
        ("ProtenixV1_48xC128", _make_cfg(model_kind=AFM_PF_MODEL_PROTENIX_V1, num_blocks=48, C_z=128, C_z_mid=128), True),
        (
            "ProtenixV2_48xC256",
            _make_cfg(
                model_kind=AFM_PF_MODEL_PROTENIX_V2, num_blocks=48,
                C_z=256, C_z_mid=256, H_tri=8, D_tri=32,
            ),
            True,
        ),
        (
            "OpenFold3_48xC128",
            _make_cfg(
                model_kind=AFM_PF_MODEL_OPENFOLD3, num_blocks=48, C_z=128, C_z_mid=128,
                op_flags=(
                    AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_Q_BIAS |
                    AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE
                ),
            ),
            True,
        ),
        (
            "ESMFold2_48xC256_SkipTA",
            _make_cfg(
                model_kind=AFM_PF_MODEL_ESMFOLD2, num_blocks=48,
                C_z=256, C_z_mid=256, C_s=0, H_tri=0, D_tri=0, H_s=0, D_s=0,
                op_flags=AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU,
            ),
            True,
        ),
        (
            "BoltzGen_24xC64",
            _make_cfg(
                model_kind=AFM_PF_MODEL_BOLTZGEN, num_blocks=24,
                C_z=64, C_z_mid=64, C_s=0, H_tri=4, D_tri=16, H_s=0, D_s=0,
                op_flags=AFM_PF_OP_TRANS_SWIGLU,
            ),
            True,
        ),
        (
            "Chai1_48xC128",
            _make_cfg(model_kind=AFM_PF_MODEL_CHAI1, num_blocks=48, C_z=128, C_z_mid=128),
            True,
        ),
        (
            "AF3_MSAModule_4xC64",
            _make_cfg(
                model_kind=AFM_PF_MODEL_MSA_PAIRFORMER, num_blocks=4, L=256, N_msa=128,
                C_z=64, C_z_mid=64, C_s=0, C_m=64, H_tri=4, D_tri=16, H_s=0, D_s=0, H_m=8, D_m=8,
                op_flags=(
                    AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_OPM_BIAS_AFTER_MEAN |
                    AFM_PF_OP_OPM_HAS_OUT_BIAS | AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE
                ),
            ),
            False,
        ),
        (
            "AF3_MSAModule_4xC128_N5120",
            _make_cfg(
                model_kind=AFM_PF_MODEL_MSA_PAIRFORMER, num_blocks=4, L=256, N_msa=5120,
                C_z=128, C_z_mid=128, C_s=0, C_m=64, H_tri=4, D_tri=32, H_s=0, D_s=0, H_m=8, D_m=32,
                op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_OPM_BIAS_AFTER_MEAN | AFM_PF_OP_OPM_HAS_OUT_BIAS,
            ),
            False,
        ),
        (
            "Diffusion_24xC768_B5",
            _make_cfg(
                model_kind=AFM_PF_MODEL_DIFFUSION, num_blocks=24, L=256, B_samples=5,
                C_z=0, C_z_mid=0, C_s=768, H_tri=0, D_tri=0, H_s=16, D_s=48, trans_factor=2,
                op_flags=(
                    AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB |
                    AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
                ),
            ),
            False,
        ),
        (
            "Diffusion_24xC768_B5_PerBlockBias",
            _make_cfg(
                model_kind=AFM_PF_MODEL_DIFFUSION, num_blocks=24, L=256, B_samples=5,
                C_z=0, C_z_mid=0, C_s=768, H_tri=0, D_tri=0, H_s=16, D_s=48, trans_factor=2,
                op_flags=(
                    AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                    AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_SINGLE_PER_BLOCK_BIAS
                ),
            ),
            False,
        ),
    ]

    for name, cfg, expect_bwd in profiles:
        sz = AfmPfSizes()
        rc = lib.afm_pf_query_sizes(ctypes.byref(cfg), ctypes.byref(sz))
        assert rc == AFM_PF_OK, f"{name} failed with {rc}"
        assert sz.status == AFM_PF_OK
        assert sz.slab_bytes > 0 and (sz.slab_bytes % AFM_PF_ALIGN) == 0
        assert sz.block_stride_bytes > 0 and (sz.block_stride_bytes % AFM_PF_ALIGN) == 0
        assert sz.fwd_scratch_bytes > 0 and (sz.fwd_scratch_bytes % AFM_PF_ALIGN) == 0
        assert sz.cublas_ws_bytes == AFM_PF_CUBLAS_WS_BYTES
        if expect_bwd:
            assert sz.bwd_tape_bytes > 0 and (sz.bwd_tape_bytes % AFM_PF_ALIGN) == 0
            assert sz.bwd_scratch_bytes > 0 and (sz.bwd_scratch_bytes % AFM_PF_ALIGN) == 0
        else:
            assert sz.bwd_tape_bytes == 0
            assert sz.bwd_scratch_bytes == 0

    # Verify Boltz-2 64-block slab scales linearly over 48-block AF3 slab.
    sz_48, sz_64 = AfmPfSizes(), AfmPfSizes()
    assert lib.afm_pf_query_sizes(ctypes.byref(_make_cfg(num_blocks=48)), ctypes.byref(sz_48)) == AFM_PF_OK
    assert lib.afm_pf_query_sizes(ctypes.byref(_make_cfg(model_kind=AFM_PF_MODEL_BOLTZ2, num_blocks=64)), ctypes.byref(sz_64)) == AFM_PF_OK
    assert sz_64.slab_bytes - AFM_PF_ALIGN == 64 * sz_64.block_stride_bytes
    assert sz_48.block_stride_bytes == sz_64.block_stride_bytes

    # Verify strict validation rejections.
    bad_cases = [
        ("bad_struct_bytes", _make_cfg(), lambda c: setattr(c, "struct_bytes", 16), AFM_PF_ERR_INVALID_ARG),
        ("bad_arch", _make_cfg(arch_id=75), None, AFM_PF_ERR_UNSUPPORTED_ARCH),
        ("zero_blocks", _make_cfg(num_blocks=0), None, AFM_PF_ERR_INVALID_ARG),
        ("65_blocks", _make_cfg(num_blocks=65), None, AFM_PF_ERR_INVALID_ARG),
        ("zero_L", _make_cfg(L=0), None, AFM_PF_ERR_INVALID_ARG),
        ("L_2049", _make_cfg(L=2049), None, AFM_PF_ERR_INVALID_ARG),
        ("zero_batch", _make_cfg(B_samples=0), None, AFM_PF_ERR_INVALID_ARG),
        ("msa_5121", _make_cfg(N_msa=5121), None, AFM_PF_ERR_INVALID_ARG),
        ("bad_cz_96", _make_cfg(C_z=96, C_z_mid=96), None, AFM_PF_ERR_INVALID_ARG),
        ("bad_htri_dtri", _make_cfg(C_z=256, C_z_mid=256, H_tri=17, D_tri=32), None, AFM_PF_ERR_INVALID_ARG),
        ("bad_trans_factor", _make_cfg(trans_factor=3), None, AFM_PF_ERR_INVALID_ARG),
        ("unknown_op_flag", _make_cfg(op_flags=(1 << 29)), None, AFM_PF_ERR_INVALID_ARG),
        ("mxfp8_fp8f16_mutex", _make_cfg(op_flags=(1 << 21) | (1 << 22)), None, AFM_PF_ERR_INVALID_ARG),
        ("mxfp8_pre_sm120", _make_cfg(arch_id=90, op_flags=(1 << 21)), None, AFM_PF_ERR_UNSUPPORTED_ARCH),
        ("fp8f16_pre_sm89", _make_cfg(arch_id=80, op_flags=(1 << 22)), None, AFM_PF_ERR_UNSUPPORTED_ARCH),
        ("comp_hbm_pre_sm89", _make_cfg(arch_id=80, op_flags=(1 << 23)), None, AFM_PF_ERR_UNSUPPORTED_ARCH),
        ("adaln_non_diffusion", _make_cfg(op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN), None, AFM_PF_ERR_INVALID_ARG),
        ("precomp_bias_non_diffusion", _make_cfg(op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS), None, AFM_PF_ERR_INVALID_ARG),
        ("per_blk_bias_non_diffusion", _make_cfg(op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_PER_BLOCK_BIAS), None, AFM_PF_ERR_INVALID_ARG),
        ("adaln_msa", _make_cfg(model_kind=AFM_PF_MODEL_MSA_PAIRFORMER, N_msa=16, C_m=64, H_m=8, D_m=8, op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN), None, AFM_PF_ERR_INVALID_ARG),
        ("rms_with_offset", _make_cfg(norm_pair=AfmPfNormDesc(AFM_PF_NORM_RMS, 1, 1, 0, 1e-5)), None, AFM_PF_ERR_INVALID_ARG),
        ("zero_eps", _make_cfg(ln_eps_f32=0.0), None, AFM_PF_ERR_INVALID_ARG),
        ("nan_eps", _make_cfg(ln_eps_f32=float("nan")), None, AFM_PF_ERR_INVALID_ARG),
        ("nonzero_reserved", _make_cfg(), lambda c: c.reserved.__setitem__(3, 1), AFM_PF_ERR_INVALID_ARG),
    ]
    for label, cfg, mut, expected in bad_cases:
        if mut is not None:
            mut(cfg)
        sz = AfmPfSizes()
        rc = lib.afm_pf_query_sizes(ctypes.byref(cfg), ctypes.byref(sz))
        assert rc == expected, f"{label}: got {rc}, expected {expected}"


def test_p3a_math_contracts_numpy():
    rng = np.random.default_rng(42)

    # 1) Asymmetric TriMul incoming order: AB ('kic,kjc->ijc') vs BA ('kjc,kic->ijc').
    L, C_in, C_mid = 7, 16, 8
    z = rng.standard_normal((L, L, C_in)).astype(np.float32)
    w_lp = rng.standard_normal((C_mid, C_in)).astype(np.float32)
    w_rp = rng.standard_normal((C_mid, C_in)).astype(np.float32)
    a = z @ w_lp.T
    b = z @ w_rp.T
    t_ab = np.einsum("kic,kjc->ijc", a, b)
    t_ba = np.einsum("kjc,kic->ijc", a, b)
    assert np.max(np.abs(t_ab - t_ba)) > 1.0
    # Swapping raw branches once at pack time makes canonical AB kernel match BA verbatim.
    t_swapped_ab = np.einsum("kic,kjc->ijc", b, a)
    assert np.allclose(t_swapped_ab, t_ba, atol=1e-5)

    # 2) TriAttn ending bias orientation: AF3 b[h, k, i] vs OpenFold3 v0.4.5 preview-2 b[h, i, k].
    H, D = 4, 8
    q = rng.standard_normal((L, L, H, D)).astype(np.float32)
    k = rng.standard_normal((L, L, H, D)).astype(np.float32)
    v = rng.standard_normal((L, L, H, D)).astype(np.float32)
    bias = rng.standard_normal((L, L, H)).astype(np.float32)
    mask_2d = (rng.random((L, L)) > 0.25).astype(np.float32)

    def _triattn_end(no_transpose: bool) -> np.ndarray:
        out = np.zeros_like(q)
        scale = 1.0 / np.sqrt(D)
        for i in range(L):
            for j in range(L):
                for h in range(H):
                    logits = np.empty(L, dtype=np.float32)
                    for kk in range(L):
                        bv = bias[i, kk, h] if no_transpose else bias[kk, i, h]
                        logits[kk] = np.dot(q[i, j, h], k[kk, j, h]) * scale + bv
                        if mask_2d[kk, j] == 0.0:
                            logits[kk] += -1e9
                    logits -= logits.max()
                    p = np.exp(logits)
                    p /= p.sum()
                    out[i, j, h] = p @ v[:, j, h]
        return out

    o_af3 = _triattn_end(no_transpose=False)
    o_of3 = _triattn_end(no_transpose=True)
    assert np.max(np.abs(o_af3 - o_of3)) > 0.1

    # 3) AF3 Alg. 9 OPM: W(P/n) + b != (WP + b)/n under unequal counts + nonzero bias.
    P = rng.standard_normal((L, L, 32)).astype(np.float32)
    W = rng.standard_normal((16, 32)).astype(np.float32)
    b = rng.standard_normal((16,)).astype(np.float32) + 2.0
    n = np.linspace(1.0, 17.0, L * L, dtype=np.float32).reshape(L, L, 1)
    y_bias_after_mean = (P / n) @ W.T + b
    y_norm_after_proj = (P @ W.T + b) / n
    expected_diff = b * (1.0 - 1.0 / n)
    assert np.allclose(y_bias_after_mean - y_norm_after_proj, expected_diff, atol=1e-4)
    assert np.max(np.abs(y_bias_after_mean - y_norm_after_proj)) > 1.0

    # 4) PT_SWIGLU_V1 BH=32 hidden-slice streaming matches full SwiGLU.
    T, C, Hm, BH = 16, 128, 512, 32
    x = rng.standard_normal((T, C)).astype(np.float32)
    wa = rng.standard_normal((Hm, C)).astype(np.float32) * 0.1
    wb = rng.standard_normal((Hm, C)).astype(np.float32) * 0.1
    wo = rng.standard_normal((C, Hm)).astype(np.float32) * 0.1
    silu = lambda t: t / (1.0 + np.exp(-t))
    full = (silu(x @ wa.T) * (x @ wb.T)) @ wo.T
    tiled = np.zeros((T, C), dtype=np.float32)
    for h0 in range(0, Hm, BH):
        ys = silu(x @ wa[h0 : h0 + BH].T) * (x @ wb[h0 : h0 + BH].T)
        tiled += ys @ wo[:, h0 : h0 + BH].T
    assert np.allclose(full, tiled, atol=1e-4)


def test_p3a_optaplus_audit_regressions(tmp_path):
    """Compile pairformer_engine.cpp against a recording CUDA stub to verify audit fixes P0#1/#6 and P1#7/#8/#9/#10/#18."""
    stub_inc = tmp_path / "cuda_rec_stub"
    stub_inc.mkdir()
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
#include <stdint.h>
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
struct RecMemcpy { void* dst; const void* src; size_t bytes; cudaMemcpyKind kind; };
struct RecMemset { void* dst; int val; size_t bytes; };
cudaError_t cudaGetDevice(int*);
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return 0; }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t);
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t);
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

    harness = tmp_path / "audit_harness.cpp"
    harness.write_text(
        r"""#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "afm_pairformer_v2_api.h"
#include "tc2_arch_ops.h"
#include "pairformer_engine.hpp"
#include "msa_pwa.cuh"
#include "pair_swiglu.cuh"
#include "single_apb.cuh"
#include "trimul_c256.cuh"
#include "atom_window_attn.cuh"
#include "boltzgen_ops.cuh"
#include "diffusion_200step.cuh"
#include "msa_opm_mxfp8.hpp"
#include "../kernels/sm120a/pairformer_megafuse_sm120a.cuh"
#include "../kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

static std::vector<RecMemcpy> g_copies;
static std::vector<RecMemset> g_memsets;
static std::vector<const void*> g_apb_biases;
static int g_v1_tm_calls = 0;
static int g_v1_ta_calls = 0;
static int g_gen_tm_calls = 0;
static int g_gen_ta_calls = 0;
static int g_v1_null_mask_seen = 0;
static int g_v1_bad_raw_flag = 0;
static int g_v1_tm_oom = 0;
static int g_pwa_tail_ok = 1;
static int g_pwa_calls = 0;
static int g_trans_oom = 0;
static int g_v1_pack_nonnull_opt = 0;

static uint64_t a256(uint64_t n) { return (n + 255ULL) & ~255ULL; }

cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  if (s) *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* dst, int val, size_t bytes, cudaStream_t) {
  g_memsets.push_back({dst, val, bytes});
  return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t) {
  g_copies.push_back({dst, src, bytes, kind});
  return cudaSuccess;
}
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}

static Tc2Status mock_v1_tm_fwd(const Tc2TriMulFwdArgs* a) {
  ++g_v1_tm_calls;
  if (!a->masks || !a->masks->seq_mask_u8 || a->masks->L != a->dims->L) {
    ++g_v1_null_mask_seen;
    return TC2_ERR_INVALID_ARG;
  }
  if (!a->weights || (a->weights->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) == 0u || a->dims->N_blocks != 1u) {
    ++g_v1_bad_raw_flag;
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t L = a->dims->L;
  const uint64_t Lp = (L + 15ULL) & ~15ULL;
  const uint64_t zp = a256(Lp * Lp * 256ULL);
  const uint64_t need = 5ULL * zp + a256(Lp * Lp * 8ULL) + a256(Lp);
  if (a->ctx->scratch_bytes < need) {
    ++g_v1_tm_oom;
    return TC2_ERR_OOM;
  }
  return TC2_OK;
}
static Tc2Status mock_v1_ta_fwd(const Tc2TriAttnFwdArgs* a) {
  ++g_v1_ta_calls;
  if (!a->masks || !a->masks->seq_mask_u8 || a->masks->L != a->dims->L) {
    ++g_v1_null_mask_seen;
    return TC2_ERR_INVALID_ARG;
  }
  if (!a->weights || (a->weights->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) == 0u || a->dims->N_blocks != 1u) {
    ++g_v1_bad_raw_flag;
    return TC2_ERR_INVALID_ARG;
  }
  return TC2_OK;
}

extern "C" Tc2Status tc2_trunk_get_arch_ops(uint32_t arch_id, const Tc2ArchOps** out_ops) {
  static Tc2ArchOps ops{};
  ops.trimul_fwd = &mock_v1_tm_fwd;
  ops.triattn_fwd = &mock_v1_ta_fwd;
  if (arch_id == 80u || arch_id == 86u || arch_id == 89u || arch_id == 90u || arch_id == 120u) {
    *out_ops = &ops;
    return TC2_OK;
  }
  *out_ops = nullptr;
  return TC2_ERR_UNSUPPORTED_ARCH;
}

namespace tc2::trunk {
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}
namespace ariax_formers::pf {

int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_trimul_pack_launch(
    uint32_t, uint32_t, uint8_t, uint8_t,
    const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_triattn_pack_launch(
    uint32_t, uint32_t, uint32_t, uint8_t,
    const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_pack_v1_pair_c128_launch(
    uint32_t, uint8_t,
    const AfmPfTriMulRaw& tmo, const AfmPfTriMulRaw& tmi,
    const AfmPfTriAttnRaw& tas, const AfmPfTriAttnRaw& tae,
    uint8_t*, uint64_t, cudaStream_t) noexcept {
  auto chk_tm = [](const AfmPfTriMulRaw& r) {
    return r.left_p_b || r.left_g_b || r.right_p_b || r.right_g_b || r.out_p_b || r.out_g_b ||
           r.ln_in_offset || r.ln_out_offset;
  };
  auto chk_ta = [](const AfmPfTriAttnRaw& r) {
    return r.g_b || r.o_b || r.ln_offset;
  };
  if (chk_tm(tmo) || chk_tm(tmi) || chk_ta(tas) || chk_ta(tae)) ++g_v1_pack_nonnull_opt;
  return AFM_PF_OK;
}

int32_t pf_trimul_fwd_launch(
    const PfTriMulParams& p, const void*, void*, const uint8_t*, const uint8_t*,
    void*, uint64_t scratch_bytes, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_gen_tm_calls;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t need = 2ULL * a256(L2 * p.C_z * 2ULL) + 3ULL * a256(L2 * p.C_mid * 2ULL);
  return (scratch_bytes >= need) ? AFM_PF_OK : AFM_PF_ERR_OOM;
}

int32_t pf_triattn_fwd_launch(
    const PfTriAttnParams& p, const void*, void*, const uint8_t*, const uint8_t*,
    void*, uint64_t scratch_bytes, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_gen_ta_calls;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_tri * p.D_tri;
  const uint64_t need = 2ULL * a256(L2 * p.C_z * 2ULL) + a256(L2 * 4ULL * HD * 2ULL) + a256(L2 * p.H_tri * 2ULL);
  return (scratch_bytes >= need) ? AFM_PF_OK : AFM_PF_ERR_OOM;
}

int32_t pf_trans_fwd_launch(
    const PfTransParams& p, const void*, const void*, void*, float*,
    void*, uint64_t scratch_bytes, void*, uint64_t, int, cudaStream_t) noexcept {
  const uint64_t T = std::min<uint64_t>(p.num_tokens, 32768ULL);
  const uint64_t xn_b = a256(T * p.C * 2ULL);
  const uint64_t ab_b = a256(T * (p.is_swiglu ? 2ULL : 1ULL) * p.H * 2ULL);
  const uint64_t h_b = a256(T * p.H * 2ULL);
  const uint64_t need = xn_b * (p.has_adaln ? 4ULL : 2ULL) + ab_b + (p.is_swiglu ? h_b : 0ULL);
  if (scratch_bytes < need) { ++g_trans_oom; return AFM_PF_ERR_OOM; }
  return AFM_PF_OK;
}

int32_t pf_trans_bwd_launch(
    const PfTransParams&, const void*, const float*, const void*, void*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_single_apb_fwd_launch(
    const PfSingleApbParams&, const void*, const void*, const void*, const void* pair_bias_in,
    void*, const uint8_t*, const uint8_t*, float*, void*, void*, void*, float*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_apb_biases.push_back(pair_bias_in);
  return AFM_PF_OK;
}

int32_t pf_opm_fwd_launch(
    const PfOpmParams& p, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, const uint8_t*, const float*,
    void*, uint64_t scratch_bytes, void*, uint64_t, int, cudaStream_t) noexcept {
  const uint32_t N16 = (p.N_msa + 15u) & ~15u;
  const uint32_t I = std::min<uint32_t>(p.L, 32u);
  const uint32_t J = std::min<uint32_t>(p.L, 256u);
  const uint64_t need = a256(static_cast<uint64_t>(p.N_msa) * p.L * p.C_m * 2ULL) +
                        2ULL * a256(static_cast<uint64_t>(p.L) * p.C_opm * N16 * 2ULL) +
                        a256(static_cast<uint64_t>(I) * J * 1024ULL * 4ULL) +
                        a256(static_cast<uint64_t>(I) * J * 1024ULL * 2ULL) +
                        a256(static_cast<uint64_t>(p.L) * p.L * 4ULL) +
                        a256(static_cast<uint64_t>(I) * J * p.C_z * 2ULL);
  return (scratch_bytes >= need) ? AFM_PF_OK : AFM_PF_ERR_OOM;
}

int32_t pf_msa_pwa_fwd_launch(
    const PfMsaPwaParams& p, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, void*, uint64_t scratch_bytes,
    void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_pwa_calls;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_m * p.D_m;
  const uint32_t R = static_cast<uint32_t>(
      std::max<uint64_t>(1ULL, std::min<uint64_t>(p.N_msa, std::min<uint64_t>(64ULL, 32768ULL / p.L))));
  const uint64_t w_b = a256(static_cast<uint64_t>(p.H_m) * L2 * 2ULL);
  const uint64_t zn_b = a256(L2 * p.C_z * 2ULL);
  const uint64_t mch_b = a256(static_cast<uint64_t>(R) * p.L * p.C_m * 2ULL);
  const uint64_t vg_b = a256(static_cast<uint64_t>(R) * p.L * HD * 2ULL);
  const uint64_t vt_b = a256(static_cast<uint64_t>(p.H_m) * p.L * R * p.D_m * 2ULL);
  const uint64_t need = w_b + zn_b + mch_b + 3ULL * vg_b + std::max(w_b, 2ULL * vt_b);
  if (scratch_bytes < need) { g_pwa_tail_ok = 0; return AFM_PF_ERR_OOM; }
  return AFM_PF_OK;
}

int32_t pf_msa_pwa_fused_v2_launch(
    const PfMsaPwaParams& p, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, void*, uint64_t scratch_bytes,
    void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_pwa_calls;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_m * p.D_m;
  const uint32_t R = static_cast<uint32_t>(
      std::max<uint64_t>(1ULL, std::min<uint64_t>(p.N_msa, std::min<uint64_t>(64ULL, 32768ULL / p.L))));
  const uint64_t w_b = a256(static_cast<uint64_t>(p.H_m) * L2 * 2ULL);
  const uint64_t mch_b = a256(static_cast<uint64_t>(R) * p.L * p.C_m * 2ULL);
  const uint64_t vg_b = a256(static_cast<uint64_t>(R) * p.L * HD * 2ULL);
  const uint64_t need = w_b + mch_b + 3ULL * vg_b;
  if (scratch_bytes < need) { g_pwa_tail_ok = 0; return AFM_PF_ERR_OOM; }
  return AFM_PF_OK;
}

int32_t pf_trimul_bwd_launch(
    const PfTriMulParams&, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, uint8_t,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_trans_swiglu_bwd_launch(
    const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_triattn_bwd_zero_atomic_launch(
    const PfTriAttnParams&, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_single_apb_bwd_launch(
    const PfSingleApbParams&, const void*, const void*, const void*, const void*,
    const void*, void*, void*, void*, void*,
    const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, uint8_t,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_norm_rows_launch(
    const void*, void*, float*, uint64_t, uint32_t,
    uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_adaln_launch(
    const void*, const void*, void*, void*,
    const float*, const void*, const float*, const void*,
    uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_gated_residual_launch(
    const void*, const void*, const float*, const void*, const float*, void*,
    uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }

int32_t pf_diff_multisample_apb_attn_launch(
    const PfDiffAttnParams&, const void*, const void*, const void*, const void*,
    const void* pair_bias_in, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {
  g_apb_biases.push_back(pair_bias_in);
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { if (out_np) *out_np = p.L; return AFM_PF_OK; }
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(
    const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*,
    const float*, const void* pair_bias_in, const float*, const uint8_t*, const uint8_t*,
    void*, float*, cudaStream_t) noexcept {
  g_apb_biases.push_back(pair_bias_in);
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_window_launch(const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*, const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_fused_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_atom_window_attn_fwd_v2_launch(const PfAtomWindowAttnParams&, uint8_t, uint8_t, const void*, const void*, const void*, const int32_t*, const int32_t*, const uint8_t*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_mini_trimul_fwd_launch(const PfBoltzGenMiniTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_miniformer_stack_fwd_launch(const PfBoltzGenMiniformerLayerParams*, uint32_t, const void*, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_cond_trans_fwd_launch(const PfBoltzGenCondTransParams&, const void*, const void*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
"""
        + ENGINE_FP32_LAUNCHER_STUBS_BODY
        + r"""
void pf_diff_set_cublaslt_tile(int) noexcept { }
int32_t pf_diff_gemm_nt_bf16_lt(cublasHandle_t, int, cudaStream_t, void*, uint64_t, int, int, int, const void*, int, const void*, int, void*, int, float, float) noexcept { return AFM_PF_OK; }
int32_t pf_kabsch_align_fwd_launch(const float*, const float*, const float*, float*, uint32_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_edm_step_update_launch(const PfDiffEdmStepParams&, const float*, const float*, float*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_step_idx_advance_launch(uint32_t*, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_add_q_bias_inplace_launch(void*, const float*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_unpack_llbh_to_bhll_launch(const void*, void*, uint32_t, uint32_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_fold_extra_and_mask_bf16_launch(void*, uint32_t, uint32_t, uint32_t, const void*, uint8_t, const uint8_t*, const uint8_t*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_asym_launch(uint64_t, uint32_t, uint32_t, float, uint8_t, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t, uint32_t, uint32_t, float, float, uint8_t, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept { return AFM_PF_OK; }

namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_seam25_swiglu_dual_emit(
    int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}  // namespace megafuse

namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(
    int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_pair_swiglu(
    int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}  // namespace mxfp8

}  // namespace ariax_formers::pf

static AfmPfConfig base_cfg(uint32_t arch_id, uint32_t kind) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(AfmPfConfig);
  c.arch_id = arch_id;
  c.model_kind = kind;
  c.num_blocks = 1;
  c.L = 128;
  c.B_samples = 1;
  c.C_z = 128;
  c.C_z_mid = 128;
  c.H_tri = 4;
  c.D_tri = 32;
  c.trans_factor = 4;
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  return c;
}

static void* fake_ptr(uintptr_t page) { return reinterpret_cast<void*>(page << 32); }

int main() {
  // P0 #1 + P1 #7: MSA PWA scratch overflow (L=1024, N_msa=64, C_m=64, C_z=128, H_m=8, D_m=8, skip TM/TA).
  {
    AfmPfConfig c = base_cfg(120, AFM_PF_MODEL_MSA_PAIRFORMER);
    c.num_blocks = 4; c.L = 1024; c.N_msa = 64; c.C_m = 64; c.C_z = 128; c.C_z_mid = 0;
    c.H_tri = 0; c.D_tri = 0; c.H_m = 8; c.D_m = 8;
    c.op_flags = AFM_PF_OP_SKIP_TRIMUL | AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    // Exact check: outer (512 + 16) + pair_trans (112) + alias+z_alt (512) = 1152 MiB >= 512+16+304 (832 MiB)
    assert(sz.fwd_scratch_bytes >= (832ULL << 20));
    AfmPfMsaModuleFwdArgs a{};
    a.struct_bytes = sizeof(a); a.cfg = c;
    a.m_in = fake_ptr(1); a.z_in = fake_ptr(2); a.z_out = fake_ptr(3);
    a.slab = fake_ptr(0x10); a.slab_bytes = sz.slab_bytes;
    a.scratch = fake_ptr(0x100); a.scratch_bytes = sz.fwd_scratch_bytes;
    a.cublas_ws = fake_ptr(0x2000); a.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    g_pwa_calls = 0; g_pwa_tail_ok = 1; g_trans_oom = 0;
    assert(afm_pf_msa_module_fwd(&a, nullptr) == AFM_PF_OK);
    assert(g_pwa_calls == 4 && g_pwa_tail_ok == 1 && g_trans_oom == 0);
  }

  // P1 #7: ESMFold2 L in {128, 129, 145, 181, 256, 457}, C_z=256, factor=4, non-alias and in-place alias.
  for (uint32_t L : {128u, 129u, 145u, 181u, 256u, 457u}) {
    for (int inplace : {0, 1}) {
      AfmPfConfig c = base_cfg(120, AFM_PF_MODEL_ESMFOLD2);
      c.num_blocks = inplace ? 1u : 2u; c.L = L; c.C_z = 256; c.C_z_mid = 256;
      c.H_tri = 0; c.D_tri = 0; c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
      AfmPfSizes sz{};
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
      AfmPfPairformerFwdArgs a{};
      a.struct_bytes = sizeof(a); a.cfg = c;
      a.z_in = fake_ptr(1); a.z_out = inplace ? fake_ptr(1) : fake_ptr(200);
      a.slab = fake_ptr(0x400); a.slab_bytes = sz.slab_bytes;
      a.scratch = fake_ptr(0x1000); a.scratch_bytes = sz.fwd_scratch_bytes;
      a.cublas_ws = fake_ptr(0x8000); a.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
      g_trans_oom = 0;
      assert(afm_pf_pairformer_fwd(&a, nullptr) == AFM_PF_OK);
      assert(g_trans_oom == 0);
    }
  }

  // Wave 3 bwd wiring: T0 boundary tape enabled, save_for_bwd=1 and pairformer_bwd succeed.
  {
    AfmPfConfig c = base_cfg(120, AFM_PF_MODEL_AF3);
    c.C_s = 384; c.H_s = 16; c.D_s = 24;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_Q_BIAS;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    assert(sz.bwd_tape_bytes > 0 && sz.bwd_scratch_bytes > 0);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c;
    fa.s_in = fake_ptr(1); fa.s_out = fake_ptr(2); fa.z_in = fake_ptr(3); fa.z_out = fake_ptr(4);
    fa.slab = fake_ptr(0x100); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fake_ptr(0x1000); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fake_ptr(0x8000); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    fa.tape_out = fake_ptr(0x9000); fa.tape_bytes = sz.bwd_tape_bytes; fa.save_for_bwd = 1;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba); ba.cfg = c;
    ba.ds_out = fake_ptr(5); ba.dz_out = fake_ptr(6);
    ba.ds_in = fake_ptr(7); ba.dz_in = fake_ptr(8);
    ba.slab = fake_ptr(0x100); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fake_ptr(0x9000); ba.tape_bytes = sz.bwd_tape_bytes;
    ba.scratch = fake_ptr(0x1000); ba.scratch_bytes = sz.bwd_scratch_bytes;
    ba.cublas_ws = fake_ptr(0x8000); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
  }

  // P1 #9: Hopper/Blackwell/SM100 V1 fast-path gating + null seq_mask synthesis.
  auto run_pf_v1_check = [](uint32_t arch_id, uint32_t L, bool expect_v1) {
    AfmPfConfig c = base_cfg(arch_id, AFM_PF_MODEL_AF3);
    c.L = L;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPairformerFwdArgs a{};
    a.struct_bytes = sizeof(a); a.cfg = c;
    a.z_in = fake_ptr(1); a.z_out = fake_ptr(200);
    a.seq_mask_u8 = nullptr;
    a.slab = fake_ptr(0x400); a.slab_bytes = sz.slab_bytes;
    a.scratch = fake_ptr(0x1000); a.scratch_bytes = sz.fwd_scratch_bytes;
    a.cublas_ws = fake_ptr(0x8000); a.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    g_v1_tm_calls = g_v1_ta_calls = g_gen_tm_calls = g_gen_ta_calls = 0;
    g_v1_null_mask_seen = g_v1_bad_raw_flag = g_v1_tm_oom = 0;
    g_memsets.clear();
    assert(afm_pf_pairformer_fwd(&a, nullptr) == AFM_PF_OK);
    assert(g_v1_null_mask_seen == 0 && g_v1_bad_raw_flag == 0 && g_v1_tm_oom == 0);
    if (expect_v1) {
      assert(g_v1_tm_calls == 2 && g_v1_ta_calls == 2 && g_gen_tm_calls == 0 && g_gen_ta_calls == 0);
      assert(g_memsets.size() == 1 && g_memsets[0].val == 1 && g_memsets[0].bytes == L);
    } else {
      assert(g_v1_tm_calls == 0 && g_v1_ta_calls == 0 && g_gen_tm_calls == 2 && g_gen_ta_calls == 2);
    }
  };
  for (uint32_t L : {64u, 195u, 457u, 1024u}) run_pf_v1_check(90, L, false);
  for (uint32_t L : {128u, 256u, 512u}) run_pf_v1_check(90, L, true);
  for (uint32_t L : {129u, 195u, 256u, 457u, 1024u}) run_pf_v1_check(120, L, true);
  run_pf_v1_check(100, 128, false);
  run_pf_v1_check(100, 256, false);

  // P1 #10: Disabled OPM biases (and disabled V1 TM/TA biases/offsets) must not overwrite offset 0.
  {
    AfmPfConfig c = base_cfg(120, AFM_PF_MODEL_MSA_PAIRFORMER);
    c.N_msa = 16; c.C_m = 64; c.H_m = 8; c.D_m = 8;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU;  // No OPM_HAS_LR_BIAS, no OPM_HAS_OUT_BIAS, no TM/TA bias!
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPackBlockArgs pa{};
    pa.struct_bytes = sizeof(pa); pa.cfg = c; pa.blk_idx = 0;
    pa.out_slab = fake_ptr(0x100); pa.out_slab_bytes = sz.slab_bytes;
    void* w = fake_ptr(0x500);
    const float* sentinel_ln = reinterpret_cast<const float*>(fake_ptr(0x600));
    const float* sentinel_bias = reinterpret_cast<const float*>(fake_ptr(0x700));
    pa.tm_out = {sentinel_ln, sentinel_bias, sentinel_ln, sentinel_bias, w, w, w, w, nullptr, nullptr,
                 sentinel_bias, sentinel_bias, sentinel_bias, sentinel_bias, sentinel_bias, sentinel_bias, w, w};
    pa.tm_in = pa.tm_out;
    pa.ta_start = {sentinel_ln, sentinel_bias, w, w, w, w, w, w, sentinel_bias, sentinel_bias};
    pa.ta_end = pa.ta_start;
    pa.pair_trans = {sentinel_ln, nullptr, w, w, w, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    pa.msa_opm = {sentinel_ln, nullptr, w, w, sentinel_bias, sentinel_bias, w, sentinel_bias};
    pa.msa_pwa = {sentinel_ln, nullptr, sentinel_ln, nullptr, w, w, w, w, nullptr};
    pa.msa_trans = pa.pair_trans;
    g_copies.clear(); g_v1_pack_nonnull_opt = 0;
    assert(afm_pf_pack_block_weights(&pa, nullptr) == AFM_PF_OK);
    assert(g_v1_pack_nonnull_opt == 0);
    for (const auto& cp : g_copies) {
      assert(cp.src != sentinel_bias);
      assert(cp.dst != reinterpret_cast<uint8_t*>(pa.out_slab) + AFM_PF_ALIGN);
    }
  }

  // P1 #18 (core): Diffusion shared vs per-block pair_bias_in pointer advancement.
  for (int per_blk : {0, 1}) {
    AfmPfConfig c = base_cfg(120, AFM_PF_MODEL_DIFFUSION);
    c.num_blocks = 3; c.L = 64; c.B_samples = 2; c.C_z = 0; c.C_z_mid = 0;
    c.C_s = 768; c.H_tri = 0; c.D_tri = 0; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                 AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | (per_blk ? AFM_PF_OP_SINGLE_PER_BLOCK_BIAS : 0ULL);
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fake_ptr(1); da.a_out = fake_ptr(2); da.s_cond = fake_ptr(3);
    da.pair_bias_in = fake_ptr(4);
    da.slab = fake_ptr(0x100); da.slab_bytes = sz.slab_bytes;
    da.scratch = fake_ptr(0x1000); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fake_ptr(0x8000); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    g_apb_biases.clear();
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_apb_biases.size() == 3);
    const uint64_t step = 16ULL * 64ULL * 64ULL * 2ULL;
    for (uint32_t b = 0; b < 3; ++b) {
      const uint8_t* exp = static_cast<const uint8_t*>(da.pair_bias_in) + (per_blk ? b * step : 0ULL);
      assert(g_apb_biases[b] == exp);
    }
  }

  std::puts("OK");
  return 0;
}
""",
        encoding="utf-8",
    )

    root = csrc_root()
    cxx = _compilers()[0]
    exe = tmp_path / "audit_harness"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}",
            f"-I{root / 'core' / 'core'}",
            f"-I{root / 'core' / 'engine'}",
            f"-I{root / 'core' / 'kernels' / 'common'}",
            f"-I{stub_inc}",
            str(root / "core" / "core" / "afm_pairformer_api.cpp"),
            str(root / "core" / "engine" / "pairformer_engine.cpp"),
            str(harness),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"
