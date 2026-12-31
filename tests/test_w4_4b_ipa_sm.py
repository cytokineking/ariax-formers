# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 4B tests: strict IEEE-FP32 Flash-IPA v2 F+B and N-iter StructureModule.

CPU-only tests (`-k cpu`) perform ZERO GPU execution and verify:
  - Pure C99 `-std=c99 -Wall -Wextra -Werror` syntax of `afm_metal_ipa_sm_v1.h`
  - Strict ObjC++ `-Wall -Wextra -Werror` compile+link of all 7 core `.mm` files
    and exact exported symbols via `nm -gU`
  - Static MSL hygiene (`afm_ipa_sm_sg.metal` & `afm_metal_ipa_sm.mm`): zero
    approximate math, zero Metal 4 matrix ops, zero floating-point atomics,
    threadgroup memory <= 28 KiB, `safe_math=true`, `maybe_concurrent_barrier`
  - LP64 ABI struct sizes/offsets & flag parity with `csrc/core/abi/afm_ipa_api.h`
  - `afm_metal_ipa_sizes_v2`, `afm_metal_structure_module_scratch_bytes_v1`,
    and validation diagnostics via `ctypes` (no Metal device initialized)

Live MPS tests (skipped under `-k cpu`, guarded by `_mps_op_available(...)`)
verify strict FP32 Flash-IPA F+B parity (`relL2 <= 5e-6`), BF16_IO, NaN-poisoned
masks, all-masked rows, bitwise backward determinism, and 8-iteration
StructureModule forward parity (`relL2 <= 5e-5`, `det(R) == +1`).
"""
from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL_CORE = REPO_ROOT / "csrc" / "metal_core"
HDR_PATH = METAL_CORE / "afm_metal_ipa_sm_v1.h"
MSL_PATH = METAL_CORE / "kernels" / "afm_ipa_sm_sg.metal"
MM_PATH = METAL_CORE / "engine" / "afm_metal_ipa_sm.mm"
CUDA_IPA_HDR = REPO_ROOT / "csrc" / "core" / "abi" / "afm_ipa_api.h"

ALL_CORE_MM = [
    METAL_CORE / "afm_metal_caps.mm",
    METAL_CORE / "afm_metal_core.mm",
    METAL_CORE / "engine" / "afm_metal_pairformer.mm",
    METAL_CORE / "engine" / "afm_metal_esmc.mm",
    METAL_CORE / "engine" / "afm_metal_msa.mm",
    METAL_CORE / "engine" / "afm_metal_diffusion.mm",
    MM_PATH,
]

EXPORTED_SYMBOLS = [
    "afm_metal_ipa_sm_last_error_v1",
    "afm_metal_ipa_sizes_v2",
    "afm_metal_ipa_fwd_v2",
    "afm_metal_ipa_bwd_v2",
    "afm_metal_structure_module_scratch_bytes_v1",
    "afm_metal_structure_module_fwd_v1",
]

AFM_METAL_VERSION = 1
AFM_METAL_OK = 0
AFM_METAL_ERR_INVALID_ARG = 1
AFM_METAL_DTYPE_FP32 = 0
AFM_METAL_DTYPE_BF16 = 2

FLAG_HAS_PAIR_BIAS = 1 << 0
FLAG_HAS_PAIR_VAL = 1 << 1
FLAG_HAS_MASK = 1 << 2
FLAG_RAW_HEAD_W = 1 << 3
FLAG_BF16_IO = 1 << 4
FLAG_NO_PAIR_TERM_SCALE = 1 << 5

SM_FLAG_HAS_MASK = 1 << 0
SM_FLAG_RAW_HEAD_W = 1 << 1
SM_FLAG_SHARED_WEIGHTS = 1 << 2
SM_FLAG_WRITE_TRAJ = 1 << 3
SM_FLAG_HAS_INIT_FRAME = 1 << 4


class AfmMetalSpanV1(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class AfmMetalIpaConfigV2(ctypes.Structure):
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


class AfmMetalIpaSizesV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("fwd_ws_bytes", ctypes.c_uint64),
        ("bwd_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmMetalIpaFwdDescV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("cfg", AfmMetalIpaConfigV2),
        ("q_scalar", AfmMetalSpanV1),
        ("k_scalar", AfmMetalSpanV1),
        ("v_scalar", AfmMetalSpanV1),
        ("q_pts", AfmMetalSpanV1),
        ("k_pts", AfmMetalSpanV1),
        ("v_pts", AfmMetalSpanV1),
        ("rot", AfmMetalSpanV1),
        ("trans", AfmMetalSpanV1),
        ("head_weights", AfmMetalSpanV1),
        ("pair_bias", AfmMetalSpanV1),
        ("z", AfmMetalSpanV1),
        ("mask", AfmMetalSpanV1),
        ("out_scalar", AfmMetalSpanV1),
        ("out_pts_local", AfmMetalSpanV1),
        ("out_pts_norm", AfmMetalSpanV1),
        ("out_pair", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
        ("ws", AfmMetalSpanV1),
    ]


class AfmMetalIpaBwdDescV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("cfg", AfmMetalIpaConfigV2),
        ("q_scalar", AfmMetalSpanV1),
        ("k_scalar", AfmMetalSpanV1),
        ("v_scalar", AfmMetalSpanV1),
        ("q_pts", AfmMetalSpanV1),
        ("k_pts", AfmMetalSpanV1),
        ("v_pts", AfmMetalSpanV1),
        ("rot", AfmMetalSpanV1),
        ("trans", AfmMetalSpanV1),
        ("head_weights", AfmMetalSpanV1),
        ("pair_bias", AfmMetalSpanV1),
        ("z", AfmMetalSpanV1),
        ("mask", AfmMetalSpanV1),
        ("out_scalar", AfmMetalSpanV1),
        ("out_pts_local", AfmMetalSpanV1),
        ("out_pts_norm", AfmMetalSpanV1),
        ("out_pair", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
        ("d_out_scalar", AfmMetalSpanV1),
        ("d_out_pts_local", AfmMetalSpanV1),
        ("d_out_pts_norm", AfmMetalSpanV1),
        ("d_out_pair", AfmMetalSpanV1),
        ("d_q_scalar", AfmMetalSpanV1),
        ("d_k_scalar", AfmMetalSpanV1),
        ("d_v_scalar", AfmMetalSpanV1),
        ("d_q_pts", AfmMetalSpanV1),
        ("d_k_pts", AfmMetalSpanV1),
        ("d_v_pts", AfmMetalSpanV1),
        ("d_rot", AfmMetalSpanV1),
        ("d_trans", AfmMetalSpanV1),
        ("d_head_weights", AfmMetalSpanV1),
        ("d_pair_bias", AfmMetalSpanV1),
        ("d_z", AfmMetalSpanV1),
        ("ws", AfmMetalSpanV1),
    ]


class AfmMetalStructureModuleLayerWeightsV1(ctypes.Structure):
    _fields_ = [
        ("w_q_s", AfmMetalSpanV1),
        ("b_q_s", AfmMetalSpanV1),
        ("w_k_s", AfmMetalSpanV1),
        ("b_k_s", AfmMetalSpanV1),
        ("w_v_s", AfmMetalSpanV1),
        ("b_v_s", AfmMetalSpanV1),
        ("w_q_pts", AfmMetalSpanV1),
        ("b_q_pts", AfmMetalSpanV1),
        ("w_k_pts", AfmMetalSpanV1),
        ("b_k_pts", AfmMetalSpanV1),
        ("w_v_pts", AfmMetalSpanV1),
        ("b_v_pts", AfmMetalSpanV1),
        ("w_pb", AfmMetalSpanV1),
        ("b_pb", AfmMetalSpanV1),
        ("head_weights", AfmMetalSpanV1),
        ("w_o", AfmMetalSpanV1),
        ("b_o", AfmMetalSpanV1),
        ("ipa_ln_g", AfmMetalSpanV1),
        ("ipa_ln_b", AfmMetalSpanV1),
        ("trans_w1", AfmMetalSpanV1),
        ("trans_b1", AfmMetalSpanV1),
        ("trans_w2", AfmMetalSpanV1),
        ("trans_b2", AfmMetalSpanV1),
        ("trans_w3", AfmMetalSpanV1),
        ("trans_b3", AfmMetalSpanV1),
        ("trans_ln_g", AfmMetalSpanV1),
        ("trans_ln_b", AfmMetalSpanV1),
        ("w_bb", AfmMetalSpanV1),
        ("b_bb", AfmMetalSpanV1),
    ]


class AfmMetalStructureModuleDescV1(ctypes.Structure):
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
        ("layers", ctypes.POINTER(AfmMetalStructureModuleLayerWeightsV1)),
        ("s_in", AfmMetalSpanV1),
        ("z", AfmMetalSpanV1),
        ("rot_in", AfmMetalSpanV1),
        ("trans_in", AfmMetalSpanV1),
        ("mask", AfmMetalSpanV1),
        ("s_out", AfmMetalSpanV1),
        ("rot_out", AfmMetalSpanV1),
        ("trans_out", AfmMetalSpanV1),
        ("traj_rot", AfmMetalSpanV1),
        ("traj_trans", AfmMetalSpanV1),
        ("workspace", AfmMetalSpanV1),
    ]


def _compile_core_dylib(out_path: Path) -> None:
    clangxx = shutil.which("clang++")
    if clangxx is None:
        pytest.skip("clang++ unavailable")
    cmd = [
        clangxx,
        "-std=c++17",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-dynamiclib",
        f"-I{METAL_CORE}",
        *[str(p) for p in ALL_CORE_MM],
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-o",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ObjC++ build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _bind_lib(lib: ctypes.CDLL) -> None:
    lib.afm_metal_ipa_sm_last_error_v1.argtypes = []
    lib.afm_metal_ipa_sm_last_error_v1.restype = ctypes.c_char_p
    lib.afm_metal_ipa_sizes_v2.argtypes = [
        ctypes.POINTER(AfmMetalIpaConfigV2),
        ctypes.POINTER(AfmMetalIpaSizesV2),
    ]
    lib.afm_metal_ipa_sizes_v2.restype = ctypes.c_int32
    lib.afm_metal_ipa_fwd_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(AfmMetalIpaFwdDescV2),
    ]
    lib.afm_metal_ipa_fwd_v2.restype = ctypes.c_int32
    lib.afm_metal_ipa_bwd_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(AfmMetalIpaBwdDescV2),
    ]
    lib.afm_metal_ipa_bwd_v2.restype = ctypes.c_int32
    lib.afm_metal_structure_module_scratch_bytes_v1.argtypes = [
        ctypes.POINTER(AfmMetalStructureModuleDescV1),
    ]
    lib.afm_metal_structure_module_scratch_bytes_v1.restype = ctypes.c_uint64
    lib.afm_metal_structure_module_fwd_v1.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(AfmMetalStructureModuleDescV1),
    ]
    lib.afm_metal_structure_module_fwd_v1.restype = ctypes.c_int32


def _make_cfg(**kwargs: Any) -> AfmMetalIpaConfigV2:
    cfg = AfmMetalIpaConfigV2()
    cfg.struct_bytes = ctypes.sizeof(AfmMetalIpaConfigV2)
    cfg.version = AFM_METAL_VERSION
    cfg.B = kwargs.get("B", 1)
    cfg.N = kwargs.get("N", 16)
    cfg.H = kwargs.get("H", 4)
    cfg.C_h = kwargs.get("C_h", 16)
    cfg.N_qp = kwargs.get("N_qp", 4)
    cfg.N_vp = kwargs.get("N_vp", 8)
    cfg.C_z = kwargs.get("C_z", 0)
    cfg.flags = kwargs.get("flags", 0)
    cfg.logit_scale_scalar = kwargs.get("logit_scale_scalar", 0.0)
    cfg.logit_scale_point = kwargs.get("logit_scale_point", 0.0)
    cfg.logit_scale_pair = kwargs.get("logit_scale_pair", 0.0)
    cfg.eps = kwargs.get("eps", 1e-8)
    return cfg


def _make_sm_desc(**kwargs: Any) -> AfmMetalStructureModuleDescV1:
    d = AfmMetalStructureModuleDescV1()
    d.struct_bytes = ctypes.sizeof(AfmMetalStructureModuleDescV1)
    d.version = AFM_METAL_VERSION
    d.dtype = kwargs.get("dtype", AFM_METAL_DTYPE_FP32)
    d.flags = kwargs.get("flags", SM_FLAG_SHARED_WEIGHTS)
    d.B = kwargs.get("B", 1)
    d.N = kwargs.get("N", 12)
    d.C_s = kwargs.get("C_s", 32)
    d.C_z = kwargs.get("C_z", 16)
    d.C_t = kwargs.get("C_t", 0)
    d.H = kwargs.get("H", 4)
    d.C_h = kwargs.get("C_h", 8)
    d.N_qp = kwargs.get("N_qp", 4)
    d.N_vp = kwargs.get("N_vp", 4)
    d.n_iters = kwargs.get("n_iters", 8)
    d.n_weight_layers = kwargs.get("n_weight_layers", 1 if (d.flags & SM_FLAG_SHARED_WEIGHTS) else d.n_iters)
    d.ln_eps = kwargs.get("ln_eps", 1e-5)
    d.ipa_eps = kwargs.get("ipa_eps", 1e-8)
    return d


def _mps_op_available(op_name: str) -> bool:
    if sys.platform != "darwin" or os.environ.get("AFM_DISABLE_MPS_TESTS") == "1":
        return False
    try:
        import torch

        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return False
        from ariax_formers.metal import _mps_dispatch as md

        ext = md._get_ext(require=False, auto_build=True)
        if ext is None:
            return False
        if op_name in EXPORTED_SYMBOLS:
            return True
        return hasattr(ext, op_name)
    except Exception:
        return False


def _load_ctypes_metal_shims() -> tuple[Any, Any, Any]:
    """Minimal ctypes + libobjc shim for Metal.framework when PyObjC is absent."""
    libobjc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    metal_fw = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")

    libobjc.sel_registerName.argtypes = [ctypes.c_char_p]
    libobjc.sel_registerName.restype = ctypes.c_void_p
    libobjc.objc_release.argtypes = [ctypes.c_void_p]
    libobjc.objc_release.restype = None
    libobjc.objc_autoreleasePoolPush.argtypes = []
    libobjc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
    libobjc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
    libobjc.objc_autoreleasePoolPop.restype = None

    metal_fw.MTLCreateSystemDefaultDevice.argtypes = []
    metal_fw.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p

    msg_addr = ctypes.cast(libobjc.objc_msgSend, ctypes.c_void_p).value
    if not msg_addr:
        raise RuntimeError("Could not resolve objc_msgSend")
    send_obj = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(msg_addr)
    send_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(msg_addr)
    send_buf_bytes = ctypes.CFUNCTYPE(
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
    )(msg_addr)
    send_buf_len = ctypes.CFUNCTYPE(
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
    )(msg_addr)

    sel_cache: dict[bytes, int] = {}
    owned_ptrs: list[int] = []
    pool = libobjc.objc_autoreleasePoolPush()

    def _sel(name: bytes) -> int:
        s = sel_cache.get(name)
        if s is None:
            s = int(libobjc.sel_registerName(name))
            sel_cache[name] = s
        return s

    class _ContentsView:
        def __init__(self, ptr: int) -> None:
            self._ptr = ptr

        def as_buffer(self, nbytes: int) -> Any:
            return (ctypes.c_ubyte * int(nbytes)).from_address(self._ptr)

    class _Obj:
        def __init__(self, ptr: int) -> None:
            self._ptr = int(ptr)

        def newCommandQueue(self) -> "_Obj | None":
            p = send_obj(self._ptr, _sel(b"newCommandQueue"))
            if not p:
                return None
            owned_ptrs.append(int(p))
            return _Obj(int(p))

        def newBufferWithBytes_length_options_(
            self, data: bytes, length: int, options: int
        ) -> "_Obj":
            c_buf = ctypes.create_string_buffer(data, int(length))
            p = send_buf_bytes(
                self._ptr,
                _sel(b"newBufferWithBytes:length:options:"),
                ctypes.byref(c_buf),
                int(length),
                int(options),
            )
            if not p:
                raise RuntimeError("MTLDevice.newBufferWithBytes:length:options: returned NULL")
            owned_ptrs.append(int(p))
            return _Obj(int(p))

        def newBufferWithLength_options_(self, length: int, options: int) -> "_Obj":
            p = send_buf_len(
                self._ptr,
                _sel(b"newBufferWithLength:options:"),
                int(length),
                int(options),
            )
            if not p:
                raise RuntimeError("MTLDevice.newBufferWithLength:options: returned NULL")
            owned_ptrs.append(int(p))
            return _Obj(int(p))

        def contents(self) -> _ContentsView:
            p = send_obj(self._ptr, _sel(b"contents"))
            if not p:
                raise RuntimeError("MTLBuffer.contents returned NULL")
            return _ContentsView(int(p))

        def commandBuffer(self) -> "_Obj":
            p = send_obj(self._ptr, _sel(b"commandBuffer"))
            if not p:
                raise RuntimeError("MTLCommandQueue.commandBuffer returned NULL")
            return _Obj(int(p))

        def computeCommandEncoder(self) -> "_Obj":
            p = send_obj(self._ptr, _sel(b"computeCommandEncoder"))
            if not p:
                raise RuntimeError("MTLCommandBuffer.computeCommandEncoder returned NULL")
            return _Obj(int(p))

        def endEncoding(self) -> None:
            send_void(self._ptr, _sel(b"endEncoding"))

        def commit(self) -> None:
            send_void(self._ptr, _sel(b"commit"))

        def waitUntilCompleted(self) -> None:
            send_void(self._ptr, _sel(b"waitUntilCompleted"))

    class _MetalShim:
        MTLResourceStorageModeShared = 0

        @staticmethod
        def MTLCreateSystemDefaultDevice() -> _Obj | None:
            p = metal_fw.MTLCreateSystemDefaultDevice()
            if not p:
                return None
            owned_ptrs.append(int(p))
            return _Obj(int(p))

    class _ObjcShim:
        @staticmethod
        def pyobjc_id(obj: _Obj) -> int:
            return int(obj._ptr)

    def _cleanup() -> None:
        libobjc.objc_autoreleasePoolPop(pool)
        for ptr in reversed(owned_ptrs):
            libobjc.objc_release(ptr)
        owned_ptrs.clear()

    return _MetalShim, _ObjcShim, _cleanup


# ---------------------------------------------------------------------------
# CPU-ONLY VERIFICATION SUITE (ZERO GPU EXECUTION)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal core")
def test_cpu_c99_header_syntax() -> None:
    clang = shutil.which("clang")
    if clang is None:
        pytest.skip("clang unavailable")
    res = subprocess.run(
        [
            clang,
            "-x",
            "c",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsyntax-only",
            f"-I{METAL_CORE}",
            str(HDR_PATH),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"C99 header check failed:\n{res.stderr}"


def test_cpu_abi_structs_sizes_and_offsets() -> None:
    assert ctypes.sizeof(AfmMetalSpanV1) == 24
    assert ctypes.sizeof(AfmMetalIpaConfigV2) == 64
    assert AfmMetalIpaConfigV2.logit_scale_scalar.offset == 40
    assert AfmMetalIpaConfigV2.reserved.offset == 56
    assert ctypes.sizeof(AfmMetalIpaSizesV2) == 40
    assert AfmMetalIpaSizesV2.fwd_ws_bytes.offset == 8
    assert AfmMetalIpaSizesV2.bwd_ws_bytes.offset == 16
    assert ctypes.sizeof(AfmMetalIpaFwdDescV2) == 504
    assert AfmMetalIpaFwdDescV2.q_scalar.offset == 72
    assert AfmMetalIpaFwdDescV2.out_scalar.offset == 360
    assert AfmMetalIpaFwdDescV2.ws.offset == 480
    assert ctypes.sizeof(AfmMetalIpaBwdDescV2) == 864
    assert AfmMetalIpaBwdDescV2.q_scalar.offset == 72
    assert AfmMetalIpaBwdDescV2.d_out_scalar.offset == 480
    assert AfmMetalIpaBwdDescV2.d_q_scalar.offset == 576
    assert AfmMetalIpaBwdDescV2.ws.offset == 840
    assert ctypes.sizeof(AfmMetalStructureModuleLayerWeightsV1) == 696
    assert AfmMetalStructureModuleLayerWeightsV1.w_o.offset == 360
    assert AfmMetalStructureModuleLayerWeightsV1.w_bb.offset == 648
    assert ctypes.sizeof(AfmMetalStructureModuleDescV1) == 360
    assert AfmMetalStructureModuleDescV1.layers.offset == 88
    assert AfmMetalStructureModuleDescV1.s_in.offset == 96
    assert AfmMetalStructureModuleDescV1.workspace.offset == 336

    # Confirm 1-for-1 flag bit parity with csrc/core/abi/afm_ipa_api.h
    cuda_txt = CUDA_IPA_HDR.read_text(encoding="utf-8")
    metal_txt = HDR_PATH.read_text(encoding="utf-8")
    for name in (
        "HAS_PAIR_BIAS",
        "HAS_PAIR_VAL",
        "HAS_MASK",
        "RAW_HEAD_W",
        "BF16_IO",
        "NO_PAIR_TERM_SCALE",
    ):
        c_match = re.search(rf"#define\s+AFM_IPA_FLAG_{name}\s+\(1u\s*<<\s*(\d+)\)", cuda_txt)
        m_match = re.search(rf"#define\s+AFM_METAL_IPA_V2_FLAG_{name}\s+\(1u\s*<<\s*(\d+)\)", metal_txt)
        assert c_match and m_match, f"Missing flag {name}"
        assert c_match.group(1) == m_match.group(1), f"Flag bit mismatch for {name}"


def test_cpu_msl_static_hygiene() -> None:
    msl = MSL_PATH.read_text(encoding="utf-8")
    mm = MM_PATH.read_text(encoding="utf-8")

    # Zero fast math / Metal 4 matrix ops / float atomics.
    for forbidden in (
        "fast::",
        "metal::tensor",
        "matmul2d",
        "mpp::",
        "metal_tensor",
        "MetalPerformancePrimitives",
        "atomic_fetch_add",
        "atomic_float",
        "atomic<float>",
    ):
        assert forbidden not in msl, f"Forbidden token {forbidden!r} in {MSL_PATH.name}"
        assert forbidden not in mm, f"Forbidden token {forbidden!r} in {MM_PATH.name}"

    # Pure MSL 3.1 header include only.
    includes = re.findall(r"^\s*#include\s+([^\n]+)", msl, flags=re.MULTILINE)
    assert includes == ["<metal_stdlib>"], f"Unexpected MSL includes: {includes}"

    # Verify threadgroup memory per kernel/impl <= 28 KiB.
    type_sizes = {"float": 4, "int": 4, "uint": 4, "half": 2, "bfloat": 2, "bf16": 2}
    func_chunks = re.split(r"\n(?=(?:template\s*<|kernel\s+void\s+))", msl)
    for chunk in func_chunks:
        tg_bytes = 0
        for m in re.finditer(
            r"\bthreadgroup\s+(float|int|uint|half|bfloat|bf16)\s+\w+((?:\[\d+\])+)\s*;",
            chunk,
        ):
            elem_b = type_sizes[m.group(1)]
            dims = [int(d) for d in re.findall(r"\[(\d+)\]", m.group(2))]
            tg_bytes += elem_b * math.prod(dims)
        assert tg_bytes <= 28 * 1024, f"TG allocation {tg_bytes} B exceeds 28 KiB"

    # Strict safe_math MSL 3.1 compile and concurrent encoder barriers.
    assert "/*major=*/3u, /*minor=*/1u, /*safe_math=*/true" in mm
    assert "maybe_concurrent_barrier" in mm
    for forbidden_enc in ("commit]", "endEncoding]", "waitUntilCompleted]"):
        assert forbidden_enc not in mm, f"Forbidden encoder lifecycle call {forbidden_enc!r}"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal core")
def test_cpu_objcxx_compile_link_and_validation_ctypes() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="afm_w4b_cpu_"))
    try:
        dylib_path = tmp_dir / "libafm_w4b_check.dylib"
        _compile_core_dylib(dylib_path)

        nm = subprocess.run(
            ["nm", "-gU", str(dylib_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        for sym in EXPORTED_SYMBOLS:
            assert f"_{sym}" in nm.stdout, f"Missing exported symbol {sym}"

        lib = ctypes.CDLL(str(dylib_path))
        _bind_lib(lib)

        # Valid FP32 sizing (256B aligned).
        sz = AfmMetalIpaSizesV2()
        sz.struct_bytes = ctypes.sizeof(sz)
        cfg = _make_cfg(B=2, N=64, H=12, C_h=16, N_qp=4, N_vp=8, C_z=128, flags=FLAG_HAS_PAIR_VAL | FLAG_HAS_PAIR_BIAS | FLAG_HAS_MASK)
        assert lib.afm_metal_ipa_sizes_v2(ctypes.byref(cfg), ctypes.byref(sz)) == AFM_METAL_OK
        assert sz.fwd_ws_bytes > 0 and sz.fwd_ws_bytes % 256 == 0
        assert sz.bwd_ws_bytes > 0 and sz.bwd_ws_bytes % 256 == 0

        # Zero points => fwd_ws_bytes == 0, bwd_ws_bytes > 0 (delta_row).
        cfg0 = _make_cfg(N_qp=0, N_vp=0, C_z=0, flags=FLAG_BF16_IO)
        assert lib.afm_metal_ipa_sizes_v2(ctypes.byref(cfg0), ctypes.byref(sz)) == AFM_METAL_OK
        assert sz.fwd_ws_bytes == 0
        assert sz.bwd_ws_bytes > 0 and sz.bwd_ws_bytes % 256 == 0

        # Invalid configs rejected with non-empty last_error.
        bad_cases = [
            _make_cfg(C_z=16, flags=0),
            _make_cfg(C_z=0, flags=FLAG_HAS_PAIR_VAL),
            _make_cfg(N=4097),
            _make_cfg(H=33),
            _make_cfg(C_h=65),
            _make_cfg(N_qp=17),
            _make_cfg(N_vp=17),
            _make_cfg(C_z=257, flags=FLAG_HAS_PAIR_VAL),
            _make_cfg(flags=0x80),
            _make_cfg(eps=-1.0),
            _make_cfg(logit_scale_scalar=float("nan")),
        ]
        for bad in bad_cases:
            rc = lib.afm_metal_ipa_sizes_v2(ctypes.byref(bad), ctypes.byref(sz))
            assert rc == AFM_METAL_ERR_INVALID_ARG
            err = lib.afm_metal_ipa_sm_last_error_v1()
            assert err and len(err) > 0

        # Max legal dimensions succeed without overflow.
        cfg_max = _make_cfg(
            B=1, N=4096, H=32, C_h=64, N_qp=16, N_vp=16, C_z=256,
            flags=FLAG_HAS_PAIR_VAL | FLAG_HAS_PAIR_BIAS | FLAG_HAS_MASK | FLAG_RAW_HEAD_W,
        )
        assert lib.afm_metal_ipa_sizes_v2(ctypes.byref(cfg_max), ctypes.byref(sz)) == AFM_METAL_OK
        assert sz.fwd_ws_bytes % 256 == 0 and sz.bwd_ws_bytes % 256 == 0

        # StructureModule scratch sizing & validation.
        sm_shared = _make_sm_desc(flags=SM_FLAG_SHARED_WEIGHTS, n_iters=8, n_weight_layers=1)
        ws_shared = lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(sm_shared))
        assert ws_shared > 0 and ws_shared % 256 == 0

        sm_per_layer = _make_sm_desc(flags=SM_FLAG_WRITE_TRAJ, n_iters=8, n_weight_layers=8)
        ws_per = lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(sm_per_layer))
        assert ws_per == ws_shared

        sm_bad_layers = _make_sm_desc(flags=SM_FLAG_SHARED_WEIGHTS, n_iters=8, n_weight_layers=8)
        assert lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(sm_bad_layers)) == 0
        sm_bad_iters = _make_sm_desc(flags=SM_FLAG_SHARED_WEIGHTS, n_iters=0, n_weight_layers=1)
        assert lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(sm_bad_iters)) == 0
        sm_bad_dtype = _make_sm_desc(dtype=AFM_METAL_DTYPE_BF16)
        assert lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(sm_bad_dtype)) == 0
        sm_bad_cz = _make_sm_desc(C_z=0)
        assert lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(sm_bad_cz)) == 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# LIVE MPS TESTS (SKIPPED UNDER `-k cpu`, GUARDED BY `_mps_op_available`)
# ---------------------------------------------------------------------------
def _rel_l2(got: Any, ref: Any) -> float:
    import torch

    g = got.detach().double()
    r = ref.detach().double()
    num = torch.linalg.vector_norm(g - r).item()
    den = max(torch.linalg.vector_norm(r).item(), 1e-12)
    return float(num / den)


def _quat_update_ref(torch: Any, rot: Any, trans: Any, bb: Any, mask: Any | None) -> tuple[Any, Any]:
    b, c, d, tx, ty, tz = bb.unbind(dim=-1)
    inv_n = 1.0 / torch.sqrt(1.0 + b * b + c * c + d * d)
    q0 = inv_n
    qx = b * inv_n
    qy = c * inv_n
    qz = d * inv_n
    r_d = torch.stack(
        [
            torch.stack([q0 * q0 + qx * qx - qy * qy - qz * qz, 2 * (qx * qy - q0 * qz), 2 * (qx * qz + q0 * qy)], dim=-1),
            torch.stack([2 * (qx * qy + q0 * qz), q0 * q0 - qx * qx + qy * qy - qz * qz, 2 * (qy * qz - q0 * qx)], dim=-1),
            torch.stack([2 * (qx * qz - q0 * qy), 2 * (qy * qz + q0 * qx), q0 * q0 - qx * qx - qy * qy + qz * qz], dim=-1),
        ],
        dim=-2,
    )
    t_d = torch.stack([tx, ty, tz], dim=-1)
    rot_new = torch.matmul(rot, r_d)
    trans_new = torch.einsum("bnij,bnj->bni", rot, t_d) + trans
    if mask is not None:
        m = mask > 0
        rot_new = torch.where(m[..., None, None], rot_new, rot)
        trans_new = torch.where(m[..., None], trans_new, trans)
    return rot_new, trans_new


def _metal_buf_from_tensor(dev: Any, t: Any, Metal: Any, objc: Any) -> tuple[Any, AfmMetalSpanV1]:
    raw = t.detach().cpu().contiguous().view(getattr(__import__("torch"), "uint8")).numpy().tobytes()
    nbytes = max(len(raw), 16)
    buf = dev.newBufferWithBytes_length_options_(
        raw.ljust(nbytes, b"\x00"), nbytes, Metal.MTLResourceStorageModeShared
    )
    ptr = objc.pyobjc_id(buf)
    return buf, AfmMetalSpanV1(ptr, 0, len(raw))


def _metal_empty_buf(dev: Any, nbytes: int, Metal: Any, objc: Any) -> tuple[Any, AfmMetalSpanV1]:
    alloc = max(int(nbytes), 16)
    buf = dev.newBufferWithLength_options_(alloc, Metal.MTLResourceStorageModeShared)
    ptr = objc.pyobjc_id(buf)
    return buf, AfmMetalSpanV1(ptr, 0, int(nbytes))


def _tensor_from_metal_buf(buf: Any, shape: tuple[int, ...], dtype: Any, nbytes: int) -> Any:
    import torch

    mv = buf.contents().as_buffer(nbytes)
    t = torch.frombuffer(bytearray(mv), dtype=torch.uint8).view(dtype).reshape(shape).clone()
    return t


def _random_so3(torch: Any, b: int, n: int, gen: Any) -> Any:
    q = torch.randn((b, n, 4), dtype=torch.float64, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(dim=-1)
    r = torch.stack(
        [
            torch.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1),
            torch.stack([2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)], dim=-1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], dim=-1),
        ],
        dim=-2,
    )
    return r.float()


@pytest.fixture(scope="module")
def _metal_runtime() -> Any:
    if not _mps_op_available("afm_metal_ipa_fwd_v2"):
        pytest.skip("Metal / MPS runtime unavailable")
    cleanup_fn: Any = None
    try:
        import Metal
        import objc
    except ImportError:
        Metal, objc, cleanup_fn = _load_ctypes_metal_shims()

    tmp_dir = Path(tempfile.mkdtemp(prefix="afm_w4b_mps_"))
    try:
        dylib_path = tmp_dir / "libafm_w4b_mps.dylib"
        _compile_core_dylib(dylib_path)
        os.environ["AFM_METAL_KERNELS_DIR"] = str(METAL_CORE / "kernels")
        lib = ctypes.CDLL(str(dylib_path))
        _bind_lib(lib)
        lib.afm_metal_init_v1.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.afm_metal_init_v1.restype = ctypes.c_int32
        dev = Metal.MTLCreateSystemDefaultDevice()
        if dev is None:
            pytest.skip("No Metal device")
        rc = lib.afm_metal_init_v1(
            objc.pyobjc_id(dev),
            None,
            str(METAL_CORE / "afm_metal_kernels.metal").encode("utf-8"),
        )
        assert rc == AFM_METAL_OK
        queue = dev.newCommandQueue()
        yield (lib, dev, queue, Metal, objc)
    finally:
        if cleanup_fn is not None:
            cleanup_fn()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.mark.parametrize(
    "case",
    [
        dict(name="full_fp32", B=2, N=12, H=4, C_h=16, N_qp=4, N_vp=6, C_z=32, flags=FLAG_HAS_PAIR_BIAS | FLAG_HAS_PAIR_VAL | FLAG_HAS_MASK | FLAG_RAW_HEAD_W, poison_mask=True),
        dict(name="no_pair_scale", B=1, N=10, H=3, C_h=12, N_qp=4, N_vp=4, C_z=0, flags=FLAG_HAS_PAIR_BIAS | FLAG_NO_PAIR_TERM_SCALE, poison_mask=False),
        dict(name="no_qp", B=1, N=8, H=4, C_h=8, N_qp=0, N_vp=4, C_z=16, flags=FLAG_HAS_PAIR_VAL, poison_mask=False),
        dict(name="non_ortho_rot", B=1, N=9, H=2, C_h=8, N_qp=3, N_vp=3, C_z=0, flags=FLAG_HAS_PAIR_BIAS, non_ortho=True, drop_opn=True),
        dict(name="bf16_io", B=1, N=10, H=4, C_h=16, N_qp=4, N_vp=4, C_z=16, flags=FLAG_HAS_PAIR_BIAS | FLAG_HAS_PAIR_VAL | FLAG_HAS_MASK | FLAG_RAW_HEAD_W | FLAG_BF16_IO, poison_mask=True),
    ],
)
def test_mps_flash_ipa_v2_fwd_bwd_parity(_metal_runtime: Any, case: dict[str, Any]) -> None:
    if not _mps_op_available("afm_metal_ipa_bwd_v2"):
        pytest.skip("MPS unavailable")
    import torch
    from ariax_formers.torch import ipa_ops

    lib, dev, queue, Metal, objc = _metal_runtime
    gen = torch.Generator().manual_seed(1234)
    B, N, H, C_h = case["B"], case["N"], case["H"], case["C_h"]
    N_qp, N_vp, C_z = case["N_qp"], case["N_vp"], case["C_z"]
    flags = case["flags"]
    has_pb = bool(flags & FLAG_HAS_PAIR_BIAS)
    has_z = bool(flags & FLAG_HAS_PAIR_VAL)
    has_mask = bool(flags & FLAG_HAS_MASK)
    raw_hw = bool(flags & FLAG_RAW_HEAD_W)
    bf16_io = bool(flags & FLAG_BF16_IO)
    s_dtype = torch.bfloat16 if bf16_io else torch.float32
    eps = 1e-8

    q_s = torch.randn((B, N, H, C_h), dtype=torch.float32, generator=gen).to(s_dtype)
    k_s = torch.randn((B, N, H, C_h), dtype=torch.float32, generator=gen).to(s_dtype)
    v_s = torch.randn((B, N, H, C_h), dtype=torch.float32, generator=gen).to(s_dtype)
    q_p = torch.randn((B, N, H, N_qp, 3), dtype=torch.float32, generator=gen) if N_qp > 0 else None
    k_p = torch.randn((B, N, H, N_qp, 3), dtype=torch.float32, generator=gen) if N_qp > 0 else None
    v_p = torch.randn((B, N, H, N_vp, 3), dtype=torch.float32, generator=gen) if N_vp > 0 else None
    rot = torch.randn((B, N, 3, 3), dtype=torch.float32, generator=gen) if case.get("non_ortho") else _random_so3(torch, B, N, gen)
    trans = torch.randn((B, N, 3), dtype=torch.float32, generator=gen)
    hw = torch.randn((H,), dtype=torch.float32, generator=gen) if raw_hw else torch.rand((H,), dtype=torch.float32, generator=gen) + 0.1
    pb = torch.randn((B, N, N, H), dtype=torch.float32, generator=gen).to(s_dtype) if has_pb else None
    z = torch.randn((B, N, N, C_z), dtype=torch.float32, generator=gen).to(s_dtype) if has_z else None
    mask = None
    if has_mask:
        mask = torch.ones((B, N), dtype=torch.float32)
        mask[:, -2:] = 0.0
        if case.get("poison_mask"):
            q_s[:, -1] = float("nan")
            k_s[:, -2:] = float("nan")
            v_s[:, -2:] = float("nan")
            if pb is not None:
                pb[:, :, -2:, :] = float("nan")
            if z is not None:
                z[:, :, -2:, :] = float("nan")

    # FP64 PyTorch autograd reference.
    w_l = 1.0 if (flags & FLAG_NO_PAIR_TERM_SCALE) else (math.sqrt(1.0 / 3.0) if has_pb else math.sqrt(1.0 / 2.0))
    s_sc = w_l / math.sqrt(float(C_h))
    s_pt = (w_l * math.sqrt(2.0 / (9.0 * float(N_qp)))) if N_qp > 0 else 0.0
    s_pr = w_l if has_pb else 0.0

    def _ref_t(t: Any | None, req: bool = True) -> Any:
        if t is None:
            return None
        return t.double().detach().clone().requires_grad_(req)

    rq, rk, rv = _ref_t(q_s), _ref_t(k_s), _ref_t(v_s)
    rqp = _ref_t(q_p) if N_qp > 0 else torch.zeros((B, N, H, 0, 3), dtype=torch.float64)
    rkp = _ref_t(k_p) if N_qp > 0 else torch.zeros((B, N, H, 0, 3), dtype=torch.float64)
    rvp = _ref_t(v_p) if N_vp > 0 else torch.zeros((B, N, H, 0, 3), dtype=torch.float64)
    rr, rt, rhw = _ref_t(rot), _ref_t(trans), _ref_t(hw)
    rpb = _ref_t(pb)
    rz = _ref_t(z)
    rm = ipa_ops._normalize_mask_bool(torch, mask, (B,), N, B) if mask is not None else None
    ref_os, ref_opl, ref_opn, ref_op, ref_cache = ipa_ops._ipa_ref_fwd_core(
        torch, rq, rk, rv, rqp, rkp, rvp, rr, rt, rhw, rpb, rz, rm,
        s_scalar=s_sc, s_point=s_pt, s_pair=s_pr, raw_head_weights=raw_hw, eps=eps,
    )
    dos = torch.randn((B, N, H, C_h), dtype=torch.float32, generator=gen).to(s_dtype)
    dopl = torch.randn((B, N, H, N_vp, 3), dtype=torch.float32, generator=gen) if N_vp > 0 else None
    dopn = torch.randn((B, N, H, N_vp), dtype=torch.float32, generator=gen) if N_vp > 0 else None
    dop = torch.randn((B, N, H, C_z), dtype=torch.float32, generator=gen).to(s_dtype) if has_z else None
    loss = (ref_os * dos.double()).sum()
    if N_vp > 0:
        loss = loss + (ref_opl * dopl.double()).sum() + (ref_opn * dopn.double()).sum()
    if has_z:
        loss = loss + (ref_op * dop.double()).sum()
    loss.backward()

    # Build Metal buffers.
    cfg = _make_cfg(B=B, N=N, H=H, C_h=C_h, N_qp=N_qp, N_vp=N_vp, C_z=C_z, flags=flags, eps=eps)
    sz = AfmMetalIpaSizesV2()
    sz.struct_bytes = ctypes.sizeof(sz)
    assert lib.afm_metal_ipa_sizes_v2(ctypes.byref(cfg), ctypes.byref(sz)) == AFM_METAL_OK

    keep: list[Any] = []

    def _in(t: Any | None) -> AfmMetalSpanV1:
        if t is None:
            return AfmMetalSpanV1(None, 0, 0)
        b, sp = _metal_buf_from_tensor(dev, t, Metal, objc)
        keep.append(b)
        return sp

    def _out(n_elems: int, dt: Any) -> tuple[Any, AfmMetalSpanV1, int]:
        nb = n_elems * (2 if dt == torch.bfloat16 else 4)
        b, sp = _metal_empty_buf(dev, nb, Metal, objc)
        keep.append(b)
        return b, sp, nb

    b_os, sp_os, nb_os = _out(B * N * H * C_h, s_dtype)
    b_opl, sp_opl, nb_opl = _out(B * N * H * N_vp * 3, torch.float32) if N_vp > 0 else (None, AfmMetalSpanV1(), 0)
    b_opn, sp_opn, nb_opn = _out(B * N * H * N_vp, torch.float32) if N_vp > 0 else (None, AfmMetalSpanV1(), 0)
    b_op, sp_op, nb_op = _out(B * N * H * C_z, s_dtype) if has_z else (None, AfmMetalSpanV1(), 0)
    b_lse, sp_lse, nb_lse = _out(B * H * N, torch.float32)
    b_fws, sp_fws = _metal_empty_buf(dev, sz.fwd_ws_bytes, Metal, objc) if sz.fwd_ws_bytes > 0 else (None, AfmMetalSpanV1())
    if b_fws is not None:
        keep.append(b_fws)

    fwd = AfmMetalIpaFwdDescV2()
    fwd.struct_bytes = ctypes.sizeof(fwd)
    fwd.cfg = cfg
    fwd.q_scalar, fwd.k_scalar, fwd.v_scalar = _in(q_s), _in(k_s), _in(v_s)
    fwd.q_pts, fwd.k_pts, fwd.v_pts = _in(q_p), _in(k_p), _in(v_p)
    fwd.rot, fwd.trans, fwd.head_weights = _in(rot), _in(trans), _in(hw)
    fwd.pair_bias, fwd.z, fwd.mask = _in(pb), _in(z), _in(mask)
    fwd.out_scalar, fwd.out_pts_local, fwd.out_pts_norm, fwd.out_pair, fwd.lse = sp_os, sp_opl, sp_opn, sp_op, sp_lse
    fwd.ws = sp_fws

    cb = queue.commandBuffer()
    enc = cb.computeCommandEncoder()
    assert lib.afm_metal_ipa_fwd_v2(objc.pyobjc_id(enc), ctypes.byref(fwd)) == AFM_METAL_OK
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    got_os = _tensor_from_metal_buf(b_os, (B, N, H, C_h), s_dtype, nb_os)
    tol = 1.5e-2 if bf16_io else 5e-6
    assert _rel_l2(got_os, ref_os) <= tol
    if N_vp > 0:
        got_opl = _tensor_from_metal_buf(b_opl, (B, N, H, N_vp, 3), torch.float32, nb_opl)
        got_opn = _tensor_from_metal_buf(b_opn, (B, N, H, N_vp), torch.float32, nb_opn)
        assert _rel_l2(got_opl, ref_opl) <= (2e-2 if bf16_io else 5e-6)
        assert _rel_l2(got_opn, ref_opn) <= (2e-2 if bf16_io else 5e-6)
    if has_z:
        got_op = _tensor_from_metal_buf(b_op, (B, N, H, C_z), s_dtype, nb_op)
        assert _rel_l2(got_op, ref_op) <= tol
    if has_mask:
        got_lse = _tensor_from_metal_buf(b_lse, (B, H, N), torch.float32, nb_lse)
        assert torch.all(torch.isneginf(got_lse[:, :, -2:]))
        assert torch.all(got_os[:, -2:] == 0)

    def _run_bwd() -> dict[str, Any]:
        b_dqs, sp_dqs, nb_dqs = _out(B * N * H * C_h, s_dtype)
        b_dks, sp_dks, nb_dks = _out(B * N * H * C_h, s_dtype)
        b_dvs, sp_dvs, nb_dvs = _out(B * N * H * C_h, s_dtype)
        b_dqp, sp_dqp, nb_dqp = _out(B * N * H * N_qp * 3, torch.float32) if N_qp > 0 else (None, AfmMetalSpanV1(), 0)
        b_dkp, sp_dkp, nb_dkp = _out(B * N * H * N_qp * 3, torch.float32) if N_qp > 0 else (None, AfmMetalSpanV1(), 0)
        b_dvp, sp_dvp, nb_dvp = _out(B * N * H * N_vp * 3, torch.float32) if N_vp > 0 else (None, AfmMetalSpanV1(), 0)
        b_drot, sp_drot, nb_drot = _out(B * N * 9, torch.float32)
        b_dtr, sp_dtr, nb_dtr = _out(B * N * 3, torch.float32)
        b_dhw, sp_dhw, nb_dhw = _out(H, torch.float32)
        b_dpb, sp_dpb, nb_dpb = _out(B * N * N * H, s_dtype) if has_pb else (None, AfmMetalSpanV1(), 0)
        b_dz, sp_dz, nb_dz = _out(B * N * N * C_z, s_dtype) if has_z else (None, AfmMetalSpanV1(), 0)
        b_bws, sp_bws = _metal_empty_buf(dev, sz.bwd_ws_bytes, Metal, objc)
        keep.append(b_bws)

        bwd = AfmMetalIpaBwdDescV2()
        bwd.struct_bytes = ctypes.sizeof(bwd)
        bwd.cfg = cfg
        bwd.q_scalar, bwd.k_scalar, bwd.v_scalar = fwd.q_scalar, fwd.k_scalar, fwd.v_scalar
        bwd.q_pts, bwd.k_pts, bwd.v_pts = fwd.q_pts, fwd.k_pts, fwd.v_pts
        bwd.rot, bwd.trans, bwd.head_weights = fwd.rot, fwd.trans, fwd.head_weights
        bwd.pair_bias, bwd.z, bwd.mask = fwd.pair_bias, fwd.z, fwd.mask
        bwd.out_scalar, bwd.out_pts_local = sp_os, sp_opl
        bwd.out_pts_norm = AfmMetalSpanV1() if case.get("drop_opn") else sp_opn
        bwd.out_pair, bwd.lse = sp_op, sp_lse
        bwd.d_out_scalar, bwd.d_out_pts_local, bwd.d_out_pts_norm, bwd.d_out_pair = _in(dos), _in(dopl), _in(dopn), _in(dop)
        bwd.d_q_scalar, bwd.d_k_scalar, bwd.d_v_scalar = sp_dqs, sp_dks, sp_dvs
        bwd.d_q_pts, bwd.d_k_pts, bwd.d_v_pts = sp_dqp, sp_dkp, sp_dvp
        bwd.d_rot, bwd.d_trans, bwd.d_head_weights = sp_drot, sp_dtr, sp_dhw
        bwd.d_pair_bias, bwd.d_z = sp_dpb, sp_dz
        bwd.ws = sp_bws

        cb2 = queue.commandBuffer()
        enc2 = cb2.computeCommandEncoder()
        assert lib.afm_metal_ipa_bwd_v2(objc.pyobjc_id(enc2), ctypes.byref(bwd)) == AFM_METAL_OK
        enc2.endEncoding()
        cb2.commit()
        cb2.waitUntilCompleted()
        out = {
            "d_q_scalar": _tensor_from_metal_buf(b_dqs, (B, N, H, C_h), s_dtype, nb_dqs),
            "d_k_scalar": _tensor_from_metal_buf(b_dks, (B, N, H, C_h), s_dtype, nb_dks),
            "d_v_scalar": _tensor_from_metal_buf(b_dvs, (B, N, H, C_h), s_dtype, nb_dvs),
            "d_rot": _tensor_from_metal_buf(b_drot, (B, N, 3, 3), torch.float32, nb_drot),
            "d_trans": _tensor_from_metal_buf(b_dtr, (B, N, 3), torch.float32, nb_dtr),
            "d_head_weights": _tensor_from_metal_buf(b_dhw, (H,), torch.float32, nb_dhw),
        }
        if N_qp > 0:
            out["d_q_pts"] = _tensor_from_metal_buf(b_dqp, (B, N, H, N_qp, 3), torch.float32, nb_dqp)
            out["d_k_pts"] = _tensor_from_metal_buf(b_dkp, (B, N, H, N_qp, 3), torch.float32, nb_dkp)
        if N_vp > 0:
            out["d_v_pts"] = _tensor_from_metal_buf(b_dvp, (B, N, H, N_vp, 3), torch.float32, nb_dvp)
        if has_pb:
            out["d_pair_bias"] = _tensor_from_metal_buf(b_dpb, (B, N, N, H), s_dtype, nb_dpb)
        if has_z:
            out["d_z"] = _tensor_from_metal_buf(b_dz, (B, N, N, C_z), s_dtype, nb_dz)
        return out

    g1 = _run_bwd()
    g2 = _run_bwd()
    for name in g1:
        assert torch.equal(g1[name], g2[name]), f"Non-deterministic gradient {name}"

    btol = 2e-2 if bf16_io else 5e-6
    assert _rel_l2(g1["d_q_scalar"], rq.grad) <= btol
    assert _rel_l2(g1["d_k_scalar"], rk.grad) <= btol
    assert _rel_l2(g1["d_v_scalar"], rv.grad) <= btol
    assert _rel_l2(g1["d_rot"], rr.grad) <= btol
    assert _rel_l2(g1["d_trans"], rt.grad) <= btol
    if N_qp > 0:
        assert _rel_l2(g1["d_head_weights"], rhw.grad) <= btol
    else:
        assert rhw.grad is None
        assert torch.all(g1["d_head_weights"] == 0)
    if N_qp > 0:
        assert _rel_l2(g1["d_q_pts"], rqp.grad) <= btol
        assert _rel_l2(g1["d_k_pts"], rkp.grad) <= btol
    if N_vp > 0:
        assert _rel_l2(g1["d_v_pts"], rvp.grad) <= btol
    if has_pb:
        assert _rel_l2(g1["d_pair_bias"], rpb.grad) <= btol
    if has_z:
        assert _rel_l2(g1["d_z"], rz.grad) <= btol


def test_mps_structure_module_8iter_fwd_parity(_metal_runtime: Any) -> None:
    if not _mps_op_available("afm_metal_structure_module_fwd_v1"):
        pytest.skip("MPS unavailable")
    import torch
    import torch.nn.functional as F
    from ariax_formers.torch import ipa_ops

    lib, dev, queue, Metal, objc = _metal_runtime
    gen = torch.Generator().manual_seed(99)
    B, N, C_s, C_z, C_t, H, C_h, N_qp, N_vp, n_iters = 1, 10, 32, 16, 48, 4, 8, 4, 4, 8
    c_out_ipa = H * (C_h + 4 * N_vp + C_z)

    s_in = torch.randn((B, N, C_s), dtype=torch.float32, generator=gen)
    z = torch.randn((B, N, N, C_z), dtype=torch.float32, generator=gen)
    mask = torch.ones((B, N), dtype=torch.float32)
    mask[:, -1] = 0.0

    def _lin(o: int, i: int) -> tuple[Any, Any]:
        return (
            torch.randn((o, i), dtype=torch.float32, generator=gen) * 0.1,
            torch.randn((o,), dtype=torch.float32, generator=gen) * 0.05,
        )

    w = {
        "q_s": _lin(H * C_h, C_s),
        "k_s": _lin(H * C_h, C_s),
        "v_s": _lin(H * C_h, C_s),
        "q_p": _lin(H * N_qp * 3, C_s),
        "k_p": _lin(H * N_qp * 3, C_s),
        "v_p": _lin(H * N_vp * 3, C_s),
        "pb": _lin(H, C_z),
        "hw": torch.randn((H,), dtype=torch.float32, generator=gen),
        "o": _lin(C_s, c_out_ipa),
        "ipa_ln": (torch.ones(C_s), torch.zeros(C_s)),
        "t1": _lin(C_t, C_s),
        "t2": _lin(C_t, C_t),
        "t3": _lin(C_s, C_t),
        "trans_ln": (torch.ones(C_s), torch.zeros(C_s)),
        "bb": _lin(6, C_s),
    }

    # Reference FP32 8-iteration forward.
    s_ref = s_in.clone()
    r_ref = torch.eye(3).view(1, 1, 3, 3).expand(B, N, 3, 3).clone()
    t_ref = torch.zeros((B, N, 3), dtype=torch.float32)
    rm = ipa_ops._normalize_mask_bool(torch, mask, (B,), N, B)
    w_l = math.sqrt(1.0 / 3.0)
    s_sc, s_pt, s_pr = w_l / math.sqrt(float(C_h)), w_l * math.sqrt(2.0 / (9.0 * float(N_qp))), w_l
    pb = F.linear(z, w["pb"][0], w["pb"][1])
    for _ in range(n_iters):
        qs = F.linear(s_ref, *w["q_s"]).view(B, N, H, C_h)
        ks = F.linear(s_ref, *w["k_s"]).view(B, N, H, C_h)
        vs = F.linear(s_ref, *w["v_s"]).view(B, N, H, C_h)
        qp = F.linear(s_ref, *w["q_p"]).view(B, N, H, N_qp, 3)
        kp = F.linear(s_ref, *w["k_p"]).view(B, N, H, N_qp, 3)
        vp = F.linear(s_ref, *w["v_p"]).view(B, N, H, N_vp, 3)
        os_, opl_, opn_, op_, _ = ipa_ops._ipa_ref_fwd_core(
            torch, qs, ks, vs, qp, kp, vp, r_ref, t_ref, w["hw"], pb, z, rm,
            s_scalar=s_sc, s_point=s_pt, s_pair=s_pr, raw_head_weights=True, eps=1e-8,
        )
        cat = torch.cat([os_.flatten(2), opl_.flatten(2), opn_.flatten(2), op_.flatten(2)], dim=-1)
        s_ref = F.layer_norm(s_ref + F.linear(cat, *w["o"]), (C_s,), *w["ipa_ln"], eps=1e-5)
        h1 = F.relu(F.linear(s_ref, *w["t1"]))
        h2 = F.relu(F.linear(h1, *w["t2"]))
        s_ref = F.layer_norm(s_ref + F.linear(h2, *w["t3"]), (C_s,), *w["trans_ln"], eps=1e-5)
        bb = F.linear(s_ref, *w["bb"])
        r_ref, t_ref = _quat_update_ref(torch, r_ref, t_ref, bb, mask)

    keep: list[Any] = []

    def _in(t: Any) -> AfmMetalSpanV1:
        b, sp = _metal_buf_from_tensor(dev, t, Metal, objc)
        keep.append(b)
        return sp

    def _out(shape: tuple[int, ...]) -> tuple[Any, AfmMetalSpanV1, int]:
        nb = math.prod(shape) * 4
        b, sp = _metal_empty_buf(dev, nb, Metal, objc)
        keep.append(b)
        return b, sp, nb

    lw = AfmMetalStructureModuleLayerWeightsV1()
    lw.w_q_s, lw.b_q_s = _in(w["q_s"][0]), _in(w["q_s"][1])
    lw.w_k_s, lw.b_k_s = _in(w["k_s"][0]), _in(w["k_s"][1])
    lw.w_v_s, lw.b_v_s = _in(w["v_s"][0]), _in(w["v_s"][1])
    lw.w_q_pts, lw.b_q_pts = _in(w["q_p"][0]), _in(w["q_p"][1])
    lw.w_k_pts, lw.b_k_pts = _in(w["k_p"][0]), _in(w["k_p"][1])
    lw.w_v_pts, lw.b_v_pts = _in(w["v_p"][0]), _in(w["v_p"][1])
    lw.w_pb, lw.b_pb = _in(w["pb"][0]), _in(w["pb"][1])
    lw.head_weights = _in(w["hw"])
    lw.w_o, lw.b_o = _in(w["o"][0]), _in(w["o"][1])
    lw.ipa_ln_g, lw.ipa_ln_b = _in(w["ipa_ln"][0]), _in(w["ipa_ln"][1])
    lw.trans_w1, lw.trans_b1 = _in(w["t1"][0]), _in(w["t1"][1])
    lw.trans_w2, lw.trans_b2 = _in(w["t2"][0]), _in(w["t2"][1])
    lw.trans_w3, lw.trans_b3 = _in(w["t3"][0]), _in(w["t3"][1])
    lw.trans_ln_g, lw.trans_ln_b = _in(w["trans_ln"][0]), _in(w["trans_ln"][1])
    lw.w_bb, lw.b_bb = _in(w["bb"][0]), _in(w["bb"][1])

    desc = _make_sm_desc(
        flags=SM_FLAG_HAS_MASK | SM_FLAG_RAW_HEAD_W | SM_FLAG_SHARED_WEIGHTS | SM_FLAG_WRITE_TRAJ,
        B=B, N=N, C_s=C_s, C_z=C_z, C_t=C_t, H=H, C_h=C_h, N_qp=N_qp, N_vp=N_vp,
        n_iters=n_iters, n_weight_layers=1,
    )
    ws_bytes = lib.afm_metal_structure_module_scratch_bytes_v1(ctypes.byref(desc))
    assert ws_bytes > 0
    b_ws, sp_ws = _metal_empty_buf(dev, ws_bytes, Metal, objc)
    keep.append(b_ws)

    b_so, sp_so, nb_so = _out((B, N, C_s))
    b_ro, sp_ro, nb_ro = _out((B, N, 3, 3))
    b_to, sp_to, nb_to = _out((B, N, 3))
    b_tr, sp_tr, nb_tr = _out((n_iters, B, N, 3, 3))
    b_tt, sp_tt, nb_tt = _out((n_iters, B, N, 3))

    desc.layers = ctypes.pointer(lw)
    desc.s_in, desc.z, desc.mask = _in(s_in), _in(z), _in(mask)
    desc.s_out, desc.rot_out, desc.trans_out = sp_so, sp_ro, sp_to
    desc.traj_rot, desc.traj_trans = sp_tr, sp_tt
    desc.workspace = sp_ws

    cb = queue.commandBuffer()
    enc = cb.computeCommandEncoder()
    assert lib.afm_metal_structure_module_fwd_v1(objc.pyobjc_id(enc), ctypes.byref(desc)) == AFM_METAL_OK
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    s_got = _tensor_from_metal_buf(b_so, (B, N, C_s), torch.float32, nb_so)
    r_got = _tensor_from_metal_buf(b_ro, (B, N, 3, 3), torch.float32, nb_ro)
    t_got = _tensor_from_metal_buf(b_to, (B, N, 3), torch.float32, nb_to)
    tr_got = _tensor_from_metal_buf(b_tr, (n_iters, B, N, 3, 3), torch.float32, nb_tr)
    tt_got = _tensor_from_metal_buf(b_tt, (n_iters, B, N, 3), torch.float32, nb_tt)

    assert _rel_l2(s_got, s_ref) <= 5e-5
    assert _rel_l2(r_got, r_ref) <= 5e-5
    assert _rel_l2(t_got, t_ref) <= 5e-5
    assert torch.allclose(tr_got[-1], r_got, atol=0.0, rtol=0.0)
    assert torch.allclose(tt_got[-1], t_got, atol=0.0, rtol=0.0)
    dets = torch.linalg.det(r_got)
    assert torch.allclose(dets, torch.ones_like(dets), atol=1e-5)


@pytest.mark.gpu
def test_mps_bridge_ipa_v2_and_structure_module_fwd() -> None:
    if not (
        _mps_op_available("ipa_fwd_v2")
        and _mps_op_available("ipa_bwd_v2")
        and _mps_op_available("structure_module_fwd")
    ):
        pytest.skip("MPS bridge IPA v2 / StructureModule ops unavailable")
    import torch
    import torch.nn.functional as F
    from ariax_formers.metal import _mps_dispatch as md
    from ariax_formers.torch import ipa_ops

    torch.manual_seed(2026)
    B, N, H, C_h, N_qp, N_vp, C_z = 1, 8, 4, 16, 4, 4, 16
    qs = torch.randn(B, N, H, C_h, device="mps", dtype=torch.float32, requires_grad=True)
    ks = torch.randn(B, N, H, C_h, device="mps", dtype=torch.float32, requires_grad=True)
    vs = torch.randn(B, N, H, C_h, device="mps", dtype=torch.float32, requires_grad=True)
    qp = torch.randn(B, N, H, N_qp, 3, device="mps", dtype=torch.float32, requires_grad=True)
    kp = torch.randn(B, N, H, N_qp, 3, device="mps", dtype=torch.float32, requires_grad=True)
    vp = torch.randn(B, N, H, N_vp, 3, device="mps", dtype=torch.float32, requires_grad=True)
    rot = _random_so3(torch, B, N, torch.Generator().manual_seed(7)).to("mps").requires_grad_(True)
    trans = torch.randn(B, N, 3, device="mps", dtype=torch.float32, requires_grad=True)
    hw = torch.randn(H, device="mps", dtype=torch.float32, requires_grad=True)
    pb = torch.randn(B, N, N, H, device="mps", dtype=torch.float32, requires_grad=True)
    z = torch.randn(B, N, N, C_z, device="mps", dtype=torch.float32, requires_grad=True)
    mask = torch.ones(B, N, device="mps", dtype=torch.float32)
    mask[:, -1] = 0.0

    out_s, out_pl, out_pn, out_z = ipa_ops.invariant_point_attention(
        qs, ks, vs, qp, kp, vp, rot, trans, hw, pair_bias=pb, z=z, mask=mask, raw_head_weights=True, eps=1e-8
    )
    loss = out_s.sum() + out_pl.sum() + out_pn.sum() + out_z.sum()
    loss.backward()
    assert torch.isfinite(out_s).all() and torch.isfinite(qs.grad).all() and torch.isfinite(z.grad).all()

    C_s, C_t, n_iters = 32, 48, 4
    c_out_ipa = H * (C_h + 4 * N_vp + C_z)
    s_in = torch.randn(B, N, C_s, device="mps", dtype=torch.float32)
    z_sm = torch.randn(B, N, N, C_z, device="mps", dtype=torch.float32)
    def _lin(o: int, i: int) -> tuple[Any, Any]:
        return (
            torch.randn(o, i, device="mps", dtype=torch.float32) * 0.05,
            torch.randn(o, device="mps", dtype=torch.float32) * 0.01,
        )
    w_qs, b_qs = _lin(H * C_h, C_s)
    w_ks, b_ks = _lin(H * C_h, C_s)
    w_vs, b_vs = _lin(H * C_h, C_s)
    w_qp, b_qp = _lin(H * N_qp * 3, C_s)
    w_kp, b_kp = _lin(H * N_qp * 3, C_s)
    w_vp, b_vp = _lin(H * N_vp * 3, C_s)
    w_pb, b_pb = _lin(H, C_z)
    hw_sm = torch.randn(H, device="mps", dtype=torch.float32)
    w_o, b_o = _lin(C_s, c_out_ipa)
    il_g, il_b = torch.ones(C_s, device="mps"), torch.zeros(C_s, device="mps")
    t1_w, t1_b = _lin(C_t, C_s)
    t2_w, t2_b = _lin(C_t, C_t)
    t3_w, t3_b = _lin(C_s, C_t)
    tl_g, tl_b = torch.ones(C_s, device="mps"), torch.zeros(C_s, device="mps")
    bb_w, bb_b = _lin(6, C_s)
    flat_weights = [
        w_qs, b_qs, w_ks, b_ks, w_vs, b_vs,
        w_qp, b_qp, w_kp, b_kp, w_vp, b_vp,
        w_pb, b_pb, hw_sm, w_o, b_o, il_g, il_b,
        t1_w, t1_b, t2_w, t2_b, t3_w, t3_b, tl_g, tl_b, bb_w, bb_b,
    ]
    assert len(flat_weights) == 29
    s_out, r_out, t_out, tr_r, tr_t = md.structure_module_fwd(
        s_in, z_sm, flat_weights, mask=mask, n_iters=n_iters,
        h_ipa=H, c_h=C_h, n_qp=N_qp, n_vp=N_vp,
        flags=md.SM_FLAG_RAW_HEAD_W | md.SM_FLAG_SHARED_WEIGHTS | md.SM_FLAG_WRITE_TRAJ,
    )
    assert s_out.shape == (B, N, C_s) and torch.isfinite(s_out).all()
    assert tr_r.shape == (n_iters, B, N, 3, 3) and tr_t.shape == (n_iters, B, N, 3)
    assert torch.equal(tr_r[-1], r_out) and torch.equal(tr_t[-1], t_out)
    assert torch.allclose(torch.linalg.det(r_out.cpu()), torch.ones(B, N), atol=1e-5)
    del F
