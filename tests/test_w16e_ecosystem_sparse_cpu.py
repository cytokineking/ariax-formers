# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU mathematical parity & C-ABI verification suite for Track W16-E.

Covers:
  1. ecosystem_ext.{cuh,_tu.cu} strict C11/C++20/CUDA-stub builds & forbidden-op audit.
  2. 3D Axial RoPE (D=36, D=36->48 pad, D=48; split-half & interleaved; F+B & d_coords).
  3. RFD4-Proteina asymmetric RMS-AdaLN, full-width C=768 QK-RMSNorm, swapped SwiGLU,
     and dual-layer shared pair-bias read.
  4. Chai-1 parallel pair residual merge (mask, scalar/vector gates, alias-safe in-place).
  5. ESM3 Block-0 GeometricAttention (SO(3) invariance, dist/dir/v_pts, masks, BF16/FP32).
  6. Scalar-gate edge_message_reduce ([B,N,K] & [B,N,K,1], linear & sigmoid, SUM/MEAN/MAX,
     FP32 & BF16, F+B, kEdgeFlagGateScalar & *_ex ABI validation).
  7. All 6 ecosystem plugins: mol1 8xC448->40xC320 split trunk + 300,000 FP32 range guard,
     bioemu2 130,000 guard + B=5..16, chai1_eager state_dict + F+B without torch.jit,
     promera2 RoPE + ckpt wrapper, rf3_rfd3 noResidual/sparse, rfd4_proteina epoch cache.
"""
from __future__ import annotations

import ctypes
import math
import pathlib
import re
import shutil
import subprocess
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers import plugins as afm_plugins
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats

from ariax_formers.plugins import (
    bioemu2,
    chai1_eager,
    mol1,
    promera2,
    rf3_rfd3,
    rfd4_proteina,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ECO_CUH = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "ecosystem_ext.cuh"
ECO_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "ecosystem_ext_tu.cu"
EDGE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "sparse_edge_engine.cpp"
EDGE_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "sparse_edge_tu.cu"

# Constants mirroring ecosystem_ext.cuh
AFM_ECO_OK = 0
AFM_ECO_ERR_INVALID_ARG = 1
AFM_ECO_FLAG_BF16_IO = 1 << 0
AFM_ECO_ROPE_INTERLEAVED = 1 << 1
AFM_ECO_RFD4_QK_PER_HEAD = 1 << 1
AFM_ECO_CHAI1_HAS_MASK = 1 << 1
AFM_ECO_CHAI1_GATE_SCALAR = 1 << 2
AFM_ECO_ESM3_HAS_MASK_1D = 1 << 1
AFM_ECO_ESM3_HAS_MASK_2D = 1 << 2
AFM_ECO_ESM3_RAW_WEIGHTS = 1 << 3
AFM_ECO_ESM3_ORIGIN_DIST = 1 << 4

# Constants mirroring afm_sparse_edge_api.h + sparse_edge_engine.hpp
AFM_EDGE_OK = 0
AFM_EDGE_ERR_INVALID_ARG = 1
AFM_EDGE_REDUCE_SUM = 0
AFM_EDGE_REDUCE_MEAN = 1
AFM_EDGE_REDUCE_MAX = 2
AFM_EDGE_FLAG_BF16_IO = 1 << 0
AFM_EDGE_FLAG_HAS_MASK = 1 << 2
AFM_EDGE_FLAG_HAS_EDGE_FEAT = 1 << 3
AFM_EDGE_FLAG_HAS_GATE = 1 << 4
AFM_EDGE_FLAG_GATE_SIGMOID = 1 << 5
AFM_EDGE_FLAG_GATE_SCALAR = 1 << 6


class AfmEcoRope3dArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D_in", ctypes.c_uint32),
        ("D_out", ctypes.c_uint32),
        ("rope_base", ctypes.c_float),
        ("x", ctypes.c_void_p),
        ("coords", ctypes.c_void_p),
        ("inv_freq", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("d_x", ctypes.c_void_p),
        ("d_coords", ctypes.c_void_p),
    ]


class AfmEcoRfd4RmsAdaLnArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("C_ff", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("_pad0", ctypes.c_uint32),
        ("a", ctypes.c_void_p),
        ("gamma_a", ctypes.c_void_p),
        ("scale_raw", ctypes.c_void_p),
        ("shift", ctypes.c_void_p),
        ("out_a", ctypes.c_void_p),
        ("q_in", ctypes.c_void_p),
        ("k_in", ctypes.c_void_p),
        ("gamma_q", ctypes.c_void_p),
        ("gamma_k", ctypes.c_void_p),
        ("q_out", ctypes.c_void_p),
        ("k_out", ctypes.c_void_p),
        ("swiglu_ab", ctypes.c_void_p),
        ("swiglu_out", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("gamma_z", ctypes.c_void_p),
        ("w_pair_2h", ctypes.c_void_p),
        ("bias_0", ctypes.c_void_p),
        ("bias_1", ctypes.c_void_p),
    ]


class AfmEcoChai1PairMergeArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("z_in", ctypes.c_void_p),
        ("tri_mul_out", ctypes.c_void_p),
        ("tri_attn_out", ctypes.c_void_p),
        ("gate_mul", ctypes.c_void_p),
        ("gate_attn", ctypes.c_void_p),
        ("pair_mask", ctypes.c_void_p),
        ("z_out", ctypes.c_void_p),
    ]


class AfmEcoEsm3GeomAttnArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("num_dist_pts", ctypes.c_uint32),
        ("num_dir_vecs", ctypes.c_uint32),
        ("num_v_pts", ctypes.c_uint32),
        ("scale_scalar", ctypes.c_float),
        ("scale_dist", ctypes.c_float),
        ("scale_dir", ctypes.c_float),
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("trans", ctypes.c_void_p),
        ("q_dist_pts", ctypes.c_void_p),
        ("k_dist_pts", ctypes.c_void_p),
        ("q_dir_vecs", ctypes.c_void_p),
        ("k_dir_vecs", ctypes.c_void_p),
        ("v_pts", ctypes.c_void_p),
        ("dist_w", ctypes.c_void_p),
        ("dir_w", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("out_s", ctypes.c_void_p),
        ("out_v_pts", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
    ]


class AfmEdgeReduceFwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reduce_op", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("src_nodes", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("edge_feat", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("argmax_idx", ctypes.c_void_p),
    ]


class AfmEdgeReduceBwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reduce_op", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("d_out", ctypes.c_void_p),
        ("src_nodes", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("edge_feat", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("argmax_idx", ctypes.c_void_p),
        ("d_src_nodes", ctypes.c_void_p),
        ("d_edge_feat", ctypes.c_void_p),
        ("d_gate", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_uint64),
    ]


@pytest.fixture(scope="module")
def eco_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    cxx = shutil.which("clang++")
    assert cxx is not None
    out_so = tmp_path_factory.mktemp("afm_eco") / "libafm_eco_cpu.so"
    proc = subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-shared",
            "-Wall", "-Wextra", "-Werror", "-x", "c++",
            "-DAFM_ECO_HAS_CUDA=0", str(ECO_CU), "-o", str(out_so),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"ecosystem_ext compile failed:\n{proc.stderr}"
    lib = ctypes.CDLL(str(out_so))
    lib.afm_eco_api_version.restype = ctypes.c_uint32
    lib.afm_eco_axial_rope3d_fwd.argtypes = [ctypes.POINTER(AfmEcoRope3dArgsV1), ctypes.c_void_p]
    lib.afm_eco_axial_rope3d_fwd.restype = ctypes.c_int32
    lib.afm_eco_axial_rope3d_bwd.argtypes = [ctypes.POINTER(AfmEcoRope3dArgsV1), ctypes.c_void_p]
    lib.afm_eco_axial_rope3d_bwd.restype = ctypes.c_int32
    lib.afm_eco_rfd4_rms_adaln_fwd.argtypes = [ctypes.POINTER(AfmEcoRfd4RmsAdaLnArgsV1), ctypes.c_void_p]
    lib.afm_eco_rfd4_rms_adaln_fwd.restype = ctypes.c_int32
    lib.afm_eco_chai1_parallel_pair_merge.argtypes = [ctypes.POINTER(AfmEcoChai1PairMergeArgsV1), ctypes.c_void_p]
    lib.afm_eco_chai1_parallel_pair_merge.restype = ctypes.c_int32
    lib.afm_eco_esm3_geom_attn_fwd.argtypes = [ctypes.POINTER(AfmEcoEsm3GeomAttnArgsV1), ctypes.c_void_p]
    lib.afm_eco_esm3_geom_attn_fwd.restype = ctypes.c_int32
    return lib


@pytest.fixture(scope="module")
def edge_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    cxx = shutil.which("clang++")
    assert cxx is not None
    out_so = tmp_path_factory.mktemp("afm_edge_w16e") / "libafm_edge_cpu.so"
    proc = subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-shared",
            "-Wall", "-Wextra", "-Werror", str(EDGE_CPP), "-o", str(out_so),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"sparse_edge compile failed:\n{proc.stderr}"
    lib = ctypes.CDLL(str(out_so))
    lib.afm_edge_message_reduce_fwd.argtypes = [ctypes.POINTER(AfmEdgeReduceFwdArgsV1), ctypes.c_void_p]
    lib.afm_edge_message_reduce_fwd.restype = ctypes.c_int32
    lib.afm_edge_message_reduce_bwd.argtypes = [ctypes.POINTER(AfmEdgeReduceBwdArgsV1), ctypes.c_void_p]
    lib.afm_edge_message_reduce_bwd.restype = ctypes.c_int32
    lib.afm_edge_message_reduce_fwd_ex.argtypes = [
        ctypes.POINTER(AfmEdgeReduceFwdArgsV1), ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.afm_edge_message_reduce_fwd_ex.restype = ctypes.c_int32
    lib.afm_edge_message_reduce_bwd_ex.argtypes = [
        ctypes.POINTER(AfmEdgeReduceBwdArgsV1), ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.afm_edge_message_reduce_bwd_ex.restype = ctypes.c_int32
    return lib


def _random_so3(shape: tuple[int, ...], *, dtype: torch.dtype, gen: torch.Generator) -> torch.Tensor:
    mat = torch.randn((*shape, 3, 3), dtype=dtype, generator=gen)
    q, r = torch.linalg.qr(mat)
    sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    q = q * sign.unsqueeze(-2)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q_fixed = q.clone()
    q_fixed[..., :, 0] = q_fixed[..., :, 0] * flip.unsqueeze(-1)
    return q_fixed


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    denom = float(bf.norm().item())
    diff = float((af - bf).norm().item())
    return diff / denom if denom > 0.0 else diff


# ---------------------------------------------------------------------------
# 1. Static hygiene & forbidden-instruction audit
# ---------------------------------------------------------------------------


def test_common_cuda_tus_forbidden_op_audit() -> None:
    for path in (ECO_CUH, ECO_CU, EDGE_CU):
        text = path.read_text(encoding="utf-8")
        assert "Copyright (c) 2026 Ariax Bio, LLC." in text
        assert "LicenseRef-AriaxBio-SAL-1.2" in text
        code_only = re.sub(r"//.*", "", text)
        for bad in ("wgmma", "tcgen05", "cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize("):
            assert bad not in code_only, f"Forbidden token {bad!r} in {path.name}"


def test_eco_struct_sizes_and_api_version(eco_lib: ctypes.CDLL) -> None:
    assert eco_lib.afm_eco_api_version() == 1
    assert ctypes.sizeof(AfmEcoRope3dArgsV1) == 80
    assert ctypes.sizeof(AfmEcoRfd4RmsAdaLnArgsV1) == 184
    assert ctypes.sizeof(AfmEcoChai1PairMergeArgsV1) == 80
    assert ctypes.sizeof(AfmEcoEsm3GeomAttnArgsV1) == 176


# ---------------------------------------------------------------------------
# 2. 3D Axial RoPE (D=36, D=36->48 pad, D=48; split-half & interleaved; F+B)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_in,d_out", [(36, 36), (36, 48), (48, 48)])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("use_bf16", [False, True])
@pytest.mark.parametrize("custom_freq", [False, True])
def test_axial_rope3d_fwd_bwd_parity(
    eco_lib: ctypes.CDLL,
    d_in: int,
    d_out: int,
    interleaved: bool,
    use_bf16: bool,
    custom_freq: bool,
) -> None:
    g = torch.Generator().manual_seed(1601 + d_in + d_out + int(interleaved) * 7)
    b, n, h = 2, 7, 4
    dt = torch.bfloat16 if use_bf16 else torch.float32
    x = torch.randn(b, n, h, d_in, dtype=dt, generator=g).contiguous()
    coords = (torch.randn(b, n, 3, dtype=torch.float32, generator=g) * 5.0).contiguous()
    inv_freq = (torch.rand(d_in // 6, dtype=torch.float32, generator=g) * 0.5 + 0.05).contiguous() if custom_freq else None
    dout = torch.randn(b, n, h, d_out, dtype=dt, generator=g).contiguous()

    # PyTorch reference (exact FP32 math matching C kernel).
    x_ref = x.float().detach().clone().requires_grad_(True)
    c_ref = coords.detach().clone().requires_grad_(True)
    y_ref = promera2.axial_rope3d_apply(
        x_ref, c_ref, inv_freq, rope_base=10000.0, pad_to_48=(d_in == 36 and d_out == 48), interleaved=interleaved
    )
    (y_ref * dout.float()).sum().backward()

    out_c = torch.empty(b, n, h, d_out, dtype=dt).contiguous()
    dx_c = torch.empty_like(x)
    dc_c = torch.empty_like(coords)
    flags = (AFM_ECO_FLAG_BF16_IO if use_bf16 else 0) | (AFM_ECO_ROPE_INTERLEAVED if interleaved else 0)
    args_f = AfmEcoRope3dArgsV1(
        struct_bytes=ctypes.sizeof(AfmEcoRope3dArgsV1),
        flags=flags, B=b, N=n, H=h, D_in=d_in, D_out=d_out, rope_base=10000.0,
        x=x.data_ptr(), coords=coords.data_ptr(),
        inv_freq=inv_freq.data_ptr() if inv_freq is not None else None,
        out=out_c.data_ptr(), d_x=None, d_coords=None,
    )
    assert eco_lib.afm_eco_axial_rope3d_fwd(ctypes.byref(args_f), None) == AFM_ECO_OK
    tol = 1.5e-2 if use_bf16 else 1e-6
    assert _rel_l2(out_c, y_ref) <= tol
    if d_in == 36 and d_out == 48:
        assert torch.equal(out_c[..., 36:], torch.zeros_like(out_c[..., 36:]))

    args_b = AfmEcoRope3dArgsV1(
        struct_bytes=ctypes.sizeof(AfmEcoRope3dArgsV1),
        flags=flags, B=b, N=n, H=h, D_in=d_in, D_out=d_out, rope_base=10000.0,
        x=x.data_ptr(), coords=coords.data_ptr(),
        inv_freq=inv_freq.data_ptr() if inv_freq is not None else None,
        out=dout.data_ptr(), d_x=dx_c.data_ptr(), d_coords=dc_c.data_ptr(),
    )
    assert eco_lib.afm_eco_axial_rope3d_bwd(ctypes.byref(args_b), None) == AFM_ECO_OK
    assert _rel_l2(dx_c, x_ref.grad) <= tol
    assert _rel_l2(dc_c, c_ref.grad) <= (2.5e-2 if use_bf16 else 2e-6)


def test_axial_rope3d_gradcheck_fp64() -> None:
    g = torch.Generator().manual_seed(1609)
    x = torch.randn(1, 3, 2, 36, dtype=torch.float64, generator=g, requires_grad=True)
    coords = torch.randn(1, 3, 3, dtype=torch.float64, generator=g, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x_, c_: promera2.axial_rope3d_apply(x_, c_, pad_to_48=True),
        (x, coords), eps=1e-6, atol=1e-5, rtol=1e-4,
    )


# ---------------------------------------------------------------------------
# 3. RFD4-Proteina asymmetric RMS-AdaLN + full-width C=768 QK-RMSNorm + SwiGLU + dual bias
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_bf16", [False, True])
def test_rfd4_rms_adaln_fullwidth_qk_swiglu_dual_bias(eco_lib: ctypes.CDLL, use_bf16: bool) -> None:
    g = torch.Generator().manual_seed(1620)
    b, l, c, h, c_ff, c_z = 2, 4, 768, 12, 128, 64
    dt = torch.bfloat16 if use_bf16 else torch.float32
    a = torch.randn(b * l, c, dtype=dt, generator=g).contiguous()
    gamma_a = (torch.randn(c, dtype=torch.float32, generator=g) * 0.2 + 1.0).contiguous()
    scale_raw = torch.randn(b * l, c, dtype=dt, generator=g).contiguous()
    shift = torch.randn(b * l, c, dtype=dt, generator=g).contiguous()
    q_in = torch.randn(b * l, c, dtype=dt, generator=g).contiguous()
    k_in = torch.randn(b * l, c, dtype=dt, generator=g).contiguous()
    # Scale head 0 wildly larger than head 1 to verify FULL-WIDTH C=768 != per-head D=64!
    q_in[:, :64] *= 10.0
    gamma_q = (torch.randn(c, dtype=torch.float32, generator=g) * 0.1 + 1.0).contiguous()
    gamma_k = (torch.randn(c, dtype=torch.float32, generator=g) * 0.1 + 1.0).contiguous()
    ab = torch.randn(b * l, 2 * c_ff, dtype=dt, generator=g).contiguous()
    z = torch.randn(b * l * l, c_z, dtype=dt, generator=g).contiguous()
    gamma_z = (torch.randn(c_z, dtype=torch.float32, generator=g) * 0.1 + 1.0).contiguous()
    w_pair_2h = torch.randn(2 * h, c_z, dtype=dt, generator=g).contiguous()

    out_a = torch.empty_like(a)
    q_out = torch.empty_like(q_in)
    k_out = torch.empty_like(k_in)
    swiglu_out = torch.empty(b * l, c_ff, dtype=dt).contiguous()
    bias_0 = torch.empty(b * l * l, h, dtype=dt).contiguous()
    bias_1 = torch.empty(b * l * l, h, dtype=dt).contiguous()

    args = AfmEcoRfd4RmsAdaLnArgsV1(
        struct_bytes=ctypes.sizeof(AfmEcoRfd4RmsAdaLnArgsV1),
        flags=AFM_ECO_FLAG_BF16_IO if use_bf16 else 0,
        B=b, L=l, C=c, H=h, C_ff=c_ff, C_z=c_z, eps=1e-5, _pad0=0,
        a=a.data_ptr(), gamma_a=gamma_a.data_ptr(), scale_raw=scale_raw.data_ptr(),
        shift=shift.data_ptr(), out_a=out_a.data_ptr(),
        q_in=q_in.data_ptr(), k_in=k_in.data_ptr(), gamma_q=gamma_q.data_ptr(),
        gamma_k=gamma_k.data_ptr(), q_out=q_out.data_ptr(), k_out=k_out.data_ptr(),
        swiglu_ab=ab.data_ptr(), swiglu_out=swiglu_out.data_ptr(),
        z=z.data_ptr(), gamma_z=gamma_z.data_ptr(), w_pair_2h=w_pair_2h.data_ptr(),
        bias_0=bias_0.data_ptr(), bias_1=bias_1.data_ptr(),
    )
    assert eco_lib.afm_eco_rfd4_rms_adaln_fwd(ctypes.byref(args), None) == AFM_ECO_OK

    ref_a = rfd4_proteina.rfd4_rms_adaln_forward(a.float(), scale_raw.float(), shift.float(), gamma_a, eps=1e-5)
    # Explicitly verify it does NOT add +1 or apply SiLU to scale_raw!
    bad_plus1 = F.rms_norm(a.float(), (c,), gamma_a, 1e-5) * (1.0 + scale_raw.float()) + shift.float()
    assert _rel_l2(ref_a, bad_plus1) > 0.3

    ref_q, ref_k = rfd4_proteina.rfd4_fullwidth_qk_rmsnorm(
        q_in.float().view(b * l, h, c // h),
        k_in.float().view(b * l, h, c // h),
        gamma_q, gamma_k, eps=1e-5, per_head=False,
    )
    per_head_q, _ = rfd4_proteina.rfd4_fullwidth_qk_rmsnorm(
        q_in.float().view(b * l, h, c // h),
        k_in.float().view(b * l, h, c // h),
        gamma_q[: c // h], gamma_k[: c // h], eps=1e-5, per_head=True,
    )
    assert _rel_l2(ref_q, per_head_q) > 0.3

    ref_ff = rfd4_proteina.rfd4_swapped_swiglu(ab.float())
    ref_b0, ref_b1 = rfd4_proteina.rfd4_shared_pair_bias_pair(z.float(), w_pair_2h.float(), gamma_z, eps=1e-5)

    tol = 1.5e-2 if use_bf16 else 1e-6
    assert _rel_l2(out_a, ref_a) <= tol
    assert _rel_l2(q_out, ref_q.view(b * l, c)) <= tol
    assert _rel_l2(k_out, ref_k.view(b * l, c)) <= tol
    assert _rel_l2(swiglu_out, ref_ff) <= tol
    assert _rel_l2(bias_0, ref_b0) <= tol
    assert _rel_l2(bias_1, ref_b1) <= tol


# ---------------------------------------------------------------------------
# 4. Chai-1 parallel pair residual merge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_bf16", [False, True])
@pytest.mark.parametrize("scalar_gate", [False, True])
@pytest.mark.parametrize("in_place", [False, True])
def test_chai1_parallel_pair_merge_parity(
    eco_lib: ctypes.CDLL, use_bf16: bool, scalar_gate: bool, in_place: bool
) -> None:
    g = torch.Generator().manual_seed(1630)
    b, l, c_z = 2, 6, 32
    dt = torch.bfloat16 if use_bf16 else torch.float32
    z_in = torch.randn(b, l, l, c_z, dtype=dt, generator=g).contiguous()
    tm = torch.randn(b, l, l, c_z, dtype=dt, generator=g).contiguous()
    ta = torch.randn(b, l, l, c_z, dtype=dt, generator=g).contiguous()
    pm = (torch.rand(b, l, l, dtype=torch.float32, generator=g) > 0.25).float().contiguous()
    gm = (torch.randn(1 if scalar_gate else c_z, dtype=torch.float32, generator=g)).contiguous()
    ga = (torch.randn(1 if scalar_gate else c_z, dtype=torch.float32, generator=g)).contiguous()

    ref = chai1_eager.chai1_parallel_pair_merge(z_in, tm, ta, pair_mask=pm, gate_mul=gm, gate_attn=ga)
    z_out = z_in.clone() if in_place else torch.empty_like(z_in)
    z_src = z_out if in_place else z_in
    flags = (
        (AFM_ECO_FLAG_BF16_IO if use_bf16 else 0)
        | AFM_ECO_CHAI1_HAS_MASK
        | (AFM_ECO_CHAI1_GATE_SCALAR if scalar_gate else 0)
    )
    args = AfmEcoChai1PairMergeArgsV1(
        struct_bytes=ctypes.sizeof(AfmEcoChai1PairMergeArgsV1),
        flags=flags, B=b, L=l, C_z=c_z, _pad0=0,
        z_in=z_src.data_ptr(), tri_mul_out=tm.data_ptr(), tri_attn_out=ta.data_ptr(),
        gate_mul=gm.data_ptr(), gate_attn=ga.data_ptr(), pair_mask=pm.data_ptr(),
        z_out=z_out.data_ptr(),
    )
    assert eco_lib.afm_eco_chai1_parallel_pair_merge(ctypes.byref(args), None) == AFM_ECO_OK
    assert _rel_l2(z_out, ref) <= (1.5e-2 if use_bf16 else 1e-6)


# ---------------------------------------------------------------------------
# 5. ESM3 Block-0 GeometricAttention (SO(3) invariance + masks + BF16/FP32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_bf16", [False, True])
@pytest.mark.parametrize("mask_mode", ["none", "1d", "2d_all_masked"])
def test_esm3_geom_attn_fwd_parity_and_se3_invariance(
    eco_lib: ctypes.CDLL, use_bf16: bool, mask_mode: str
) -> None:
    g = torch.Generator().manual_seed(1640)
    b, l, h, d, np_, nd_, nvp_ = 2, 5, 3, 8, 2, 2, 2
    dt = torch.bfloat16 if use_bf16 else torch.float32
    q = torch.randn(b, l, h, d, dtype=dt, generator=g).contiguous()
    k = torch.randn(b, l, h, d, dtype=dt, generator=g).contiguous()
    v = torch.randn(b, l, h, d, dtype=dt, generator=g).contiguous()
    rot = _random_so3((b, l), dtype=torch.float32, gen=g).contiguous()
    trans = (torch.randn(b, l, 3, dtype=torch.float32, generator=g) * 3.0).contiguous()
    qdp = torch.randn(b, l, h, np_, 3, dtype=torch.float32, generator=g).contiguous()
    kdp = torch.randn(b, l, h, np_, 3, dtype=torch.float32, generator=g).contiguous()
    qdv = torch.randn(b, l, h, nd_, 3, dtype=torch.float32, generator=g).contiguous()
    kdv = torch.randn(b, l, h, nd_, 3, dtype=torch.float32, generator=g).contiguous()
    vpts = torch.randn(b, l, h, nvp_, 3, dtype=torch.float32, generator=g).contiguous()
    dist_w = torch.randn(h, dtype=torch.float32, generator=g).contiguous()
    dir_w = torch.randn(h, dtype=torch.float32, generator=g).contiguous()
    mask = None
    flags = (AFM_ECO_FLAG_BF16_IO if use_bf16 else 0) | AFM_ECO_ESM3_RAW_WEIGHTS
    if mask_mode == "1d":
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0, 1.0]]).contiguous()
        flags |= AFM_ECO_ESM3_HAS_MASK_1D
    elif mask_mode == "2d_all_masked":
        mask = torch.ones(b, l, l, dtype=torch.float32).contiguous()
        mask[0, 2, :] = 0.0
        flags |= AFM_ECO_ESM3_HAS_MASK_2D

    # Exact FP32 reference.
    scale_s = 1.0 / math.sqrt(d)
    wd = F.softplus(dist_w).view(1, 1, 1, h)
    wdir = F.softplus(dir_w).view(1, 1, 1, h)
    logits = scale_s * torch.einsum("bihd,bjhd->bijh", q.float(), k.float())
    qg = torch.einsum("bide,bihpe->bihpd", rot, qdp) + trans[:, :, None, None, :]
    kg = torch.einsum("bide,bihpe->bihpd", rot, kdp) + trans[:, :, None, None, :]
    vg = torch.einsum("bide,bihpe->bihpd", rot, vpts) + trans[:, :, None, None, :]
    dq = qg.unsqueeze(2) - kg.unsqueeze(1)
    logits = logits - 0.5 * wd * (dq * dq).sum(dim=(-1, -2))
    qdg = torch.einsum("bide,bihpe->bihpd", rot, qdv)
    kdg = torch.einsum("bide,bihpe->bihpd", rot, kdv)
    logits = logits + wdir * torch.einsum("bihpd,bjhpd->bijh", qdg, kdg)
    if mask_mode == "1d":
        mb = mask > 0
        pm = (mb.unsqueeze(2) & mb.unsqueeze(1)).unsqueeze(-1)
    elif mask_mode == "2d_all_masked":
        pm = (mask > 0).unsqueeze(-1)
    else:
        pm = None
    if pm is not None:
        rv = pm.any(dim=2, keepdim=True)
        sl = torch.where(pm, logits, torch.full_like(logits, float("-inf")))
        sl = torch.where(rv, sl, torch.zeros_like(logits))
        attn = torch.softmax(sl, dim=2)
        attn = torch.where(pm & rv, attn, torch.zeros_like(logits))
    else:
        attn = torch.softmax(logits, dim=2)
    ref_s = torch.einsum("bijh,bjhd->bihd", attn, v.float())
    ref_vg = torch.einsum("bijh,bjhpd->bihpd", attn, vg)
    ref_vp = torch.einsum("bide,bihpd->bihpe", rot, ref_vg - trans[:, :, None, None, :])
    if pm is not None:
        rq = pm.any(dim=2)
        ref_vp = torch.where(rq.unsqueeze(-1).unsqueeze(-1), ref_vp, torch.zeros_like(ref_vp))

    out_s = torch.empty_like(q)
    out_vp = torch.empty_like(vpts)
    lse = torch.empty(b, l, h, dtype=torch.float32).contiguous()
    args = AfmEcoEsm3GeomAttnArgsV1(
        struct_bytes=ctypes.sizeof(AfmEcoEsm3GeomAttnArgsV1),
        flags=flags, B=b, L=l, H=h, D=d, num_dist_pts=np_, num_dir_vecs=nd_, num_v_pts=nvp_,
        scale_scalar=0.0, scale_dist=0.0, scale_dir=0.0,
        q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(),
        rot=rot.data_ptr(), trans=trans.data_ptr(),
        q_dist_pts=qdp.data_ptr(), k_dist_pts=kdp.data_ptr(),
        q_dir_vecs=qdv.data_ptr(), k_dir_vecs=kdv.data_ptr(),
        v_pts=vpts.data_ptr(), dist_w=dist_w.data_ptr(), dir_w=dir_w.data_ptr(),
        mask=mask.data_ptr() if mask is not None else None,
        out_s=out_s.data_ptr(), out_v_pts=out_vp.data_ptr(), lse=lse.data_ptr(),
    )
    assert eco_lib.afm_eco_esm3_geom_attn_fwd(ctypes.byref(args), None) == AFM_ECO_OK
    tol = 1.5e-2 if use_bf16 else 1e-6
    assert torch.isfinite(out_s).all() and torch.isfinite(out_vp).all()
    assert _rel_l2(out_s, ref_s) <= tol
    assert _rel_l2(out_vp, ref_vp) <= tol
    if mask_mode == "2d_all_masked":
        assert torch.equal(out_s[0, 2], torch.zeros_like(out_s[0, 2]))
        assert torch.equal(out_vp[0, 2], torch.zeros_like(out_vp[0, 2]))

    # SE(3) invariance under rigid rotation + large translation (FP32 run).
    if not use_bf16 and mask_mode == "none":
        r0 = _random_so3((1, 1), dtype=torch.float32, gen=g)
        t0 = torch.tensor([[[120.0, -75.0, 40.0]]], dtype=torch.float32)
        rot_tf = torch.matmul(r0, rot).contiguous()
        trans_tf = (torch.einsum("bij,bnj->bni", r0.squeeze(1).expand(b, 3, 3), trans) + t0).contiguous()
        out_s_tf = torch.empty_like(q)
        out_vp_tf = torch.empty_like(vpts)
        args_tf = args
        args_tf.rot = rot_tf.data_ptr()
        args_tf.trans = trans_tf.data_ptr()
        args_tf.out_s = out_s_tf.data_ptr()
        args_tf.out_v_pts = out_vp_tf.data_ptr()
        assert eco_lib.afm_eco_esm3_geom_attn_fwd(ctypes.byref(args_tf), None) == AFM_ECO_OK
        assert _rel_l2(out_s_tf, out_s) <= 1e-4
        assert _rel_l2(out_vp_tf, out_vp) <= 1e-4


# ---------------------------------------------------------------------------
# 6. Scalar-gate edge_message_reduce ([B,N,K] and [B,N,K,1], F+B, C-ABI *_ex)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reduce_op,op_name", [
    (AFM_EDGE_REDUCE_SUM, "sum"),
    (AFM_EDGE_REDUCE_MEAN, "mean"),
    (AFM_EDGE_REDUCE_MAX, "max"),
])
@pytest.mark.parametrize("gate_sig", [False, True])
@pytest.mark.parametrize("gate_4d", [False, True])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_scalar_gate_edge_message_reduce_parity(
    edge_lib: ctypes.CDLL,
    reduce_op: int,
    op_name: str,
    gate_sig: bool,
    gate_4d: bool,
    use_bf16: bool,
) -> None:
    g = torch.Generator().manual_seed(1650 + reduce_op)
    b, n_q, n_k, k, c = 2, 5, 6, 4, 16
    dt = torch.bfloat16 if use_bf16 else torch.float32
    src = torch.randn(b, n_k, c, dtype=dt, generator=g).contiguous()
    ef = torch.randn(b, n_q, k, c, dtype=dt, generator=g).contiguous()
    nbr_idx = torch.randint(0, n_k, (b, n_q, k), dtype=torch.int32, generator=g).contiguous()
    nbr_idx[0, 1, 2] = -1
    nbr_mask = (torch.rand(b, n_q, k, dtype=torch.float32, generator=g) > 0.25).float().contiguous()
    nbr_mask[0, 3, :] = 0.0
    gate = torch.randn((b, n_q, k, 1) if gate_4d else (b, n_q, k), dtype=dt, generator=g).contiguous()
    dout = torch.randn(b, n_q, c, dtype=dt, generator=g).contiguous()

    # Exact FP32 PyTorch reference
    src_r = src.float().detach().clone().requires_grad_(True)
    ef_r = ef.float().detach().clone().requires_grad_(True)
    g_r = gate.float().detach().clone().requires_grad_(True)
    idx_l = nbr_idx.long()
    valid = (idx_l >= 0) & (idx_l < n_k) & (nbr_mask > 0)
    safe_idx = idx_l.clamp(0, n_k - 1)
    gathered = torch.gather(src_r, 1, safe_idx.view(b, n_q * k, 1).expand(b, n_q * k, c)).view(b, n_q, k, c)
    base = gathered + ef_r
    gv = g_r if gate_4d else g_r.unsqueeze(-1)
    g_eff = torch.sigmoid(gv) if gate_sig else gv
    msg = torch.where(valid.unsqueeze(-1), base * g_eff, torch.zeros_like(base))
    if op_name == "sum":
        y_ref = msg.sum(dim=2)
    elif op_name == "mean":
        ws = nbr_mask.masked_fill(~valid, 0.0).sum(dim=2, keepdim=True).clamp_min(1.0)
        y_ref = msg.sum(dim=2) / ws
    else:
        masked = torch.where(valid.unsqueeze(-1), base * g_eff, torch.full_like(msg, float("-inf")))
        mx, _ = masked.max(dim=2)
        y_ref = torch.where(valid.any(dim=2, keepdim=True), mx, torch.zeros_like(mx))
    (y_ref * dout.float()).sum().backward()

    out_c = torch.empty(b, n_q, c, dtype=dt).contiguous()
    dsrc_c = torch.empty_like(src)
    def_c = torch.empty_like(ef)
    dgate_c = torch.empty_like(gate)
    scratch = torch.zeros(((b * n_k * c * 4 + 255) // 256) * 256, dtype=torch.uint8)

    flags = (
        (AFM_EDGE_FLAG_BF16_IO if use_bf16 else 0)
        | AFM_EDGE_FLAG_HAS_MASK
        | AFM_EDGE_FLAG_HAS_EDGE_FEAT
        | AFM_EDGE_FLAG_HAS_GATE
        | (AFM_EDGE_FLAG_GATE_SIGMOID if gate_sig else 0)
    )
    rf = AfmEdgeReduceFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceFwdArgsV1),
        flags=flags, reduce_op=reduce_op, B=b, N_q=n_q, N_k=n_k, K=k, C=c,
        src_nodes=src.data_ptr(), nbr_idx=nbr_idx.data_ptr(), edge_feat=ef.data_ptr(),
        gate=gate.data_ptr(), nbr_mask=nbr_mask.data_ptr(), out=out_c.data_ptr(), argmax_idx=None,
    )
    # Test *_ex wrapper with gate_channels=1 AND direct kEdgeFlagGateScalar path.
    assert edge_lib.afm_edge_message_reduce_fwd_ex(ctypes.byref(rf), 1, None) == AFM_EDGE_OK
    tol = 2e-2 if use_bf16 else 1e-6
    assert _rel_l2(out_c, y_ref) <= tol

    rf_flag = rf
    rf_flag.flags = flags | AFM_EDGE_FLAG_GATE_SCALAR
    out_flag = torch.empty_like(out_c)
    rf_flag.out = out_flag.data_ptr()
    assert edge_lib.afm_edge_message_reduce_fwd(ctypes.byref(rf_flag), None) == AFM_EDGE_OK
    assert torch.equal(out_flag, out_c)

    rb = AfmEdgeReduceBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceBwdArgsV1),
        flags=flags, reduce_op=reduce_op, B=b, N_q=n_q, N_k=n_k, K=k, C=c,
        d_out=dout.data_ptr(), src_nodes=src.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
        edge_feat=ef.data_ptr(), gate=gate.data_ptr(), nbr_mask=nbr_mask.data_ptr(),
        argmax_idx=None, d_src_nodes=dsrc_c.data_ptr(), d_edge_feat=def_c.data_ptr(),
        d_gate=dgate_c.data_ptr(), scratch=scratch.data_ptr(), scratch_bytes=scratch.numel(),
    )
    assert edge_lib.afm_edge_message_reduce_bwd_ex(ctypes.byref(rb), 1, None) == AFM_EDGE_OK
    assert _rel_l2(dsrc_c, src_r.grad) <= tol
    assert _rel_l2(def_c, ef_r.grad) <= tol
    assert _rel_l2(dgate_c, g_r.grad) <= tol

    # Invalid flag/gate_channels validation checks.
    assert edge_lib.afm_edge_message_reduce_fwd_ex(ctypes.byref(rf), 3, None) == AFM_EDGE_ERR_INVALID_ARG
    rf_bad = rf
    rf_bad.flags = AFM_EDGE_FLAG_GATE_SCALAR  # missing HAS_GATE
    assert edge_lib.afm_edge_message_reduce_fwd(ctypes.byref(rf_bad), None) == AFM_EDGE_ERR_INVALID_ARG


# ---------------------------------------------------------------------------
# 7. Ecosystem plugin behavioral tests (mol1, bioemu2, chai1_eager, promera2, rf3_rfd3, rfd4_proteina)
# ---------------------------------------------------------------------------


class _Mol1PairMixerBlock(nn.Module):
    def __init__(self, c_z: int = 448) -> None:
        super().__init__()
        self.c_z = c_z
        self.tri_mul_out = nn.Linear(c_z, c_z)
        self.tri_mul_in = nn.Linear(c_z, c_z)

    def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None = None):
        return s, z + 0.01 * self.tri_mul_out(z)


class _Mol1PairformerBlock(nn.Module):
    def __init__(self, c_z: int = 320, c_s: int = 16) -> None:
        super().__init__()
        self.c_z = c_z
        self.tri_mul_out = nn.Linear(c_z, c_z)
        self.tri_att_start = nn.Linear(c_z, c_z)
        self.s_proj = nn.Linear(c_s, c_s)

    def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None = None):
        # Single-track transform stays FP32 even with magnitude ~300,000!
        s_next = s + 1e-4 * self.s_proj(s)
        return s_next, z + 0.01 * self.tri_mul_out(z)


class _Mol1MockTrunk(nn.Module):
    def __init__(self, n1: int = 8, n2: int = 40, bad_adapter: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_Mol1PairMixerBlock(448) for _ in range(n1)] + [_Mol1PairformerBlock(320, 16) for _ in range(n2)]
        )
        adapters = {
            str(n1): nn.Linear(448, 320),
            str(n1 + n2): nn.Linear(320, 448),
        }
        if bad_adapter:
            adapters["3"] = nn.Linear(448, 448)
        self.adapters = nn.ModuleDict(adapters)

    def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None = None):
        for idx, blk in enumerate(self.layers):
            s, z = blk(s, z, pair_mask=pair_mask)
            if str(idx + 1) in self.adapters:
                z = self.adapters[str(idx + 1)](z)
        return s, z


def test_mol1_heterogeneous_split_trunk_and_300k_fp32_guard() -> None:
    reset_dispatch_stats()
    trunk = _Mol1MockTrunk(n1=8, n2=40).eval()
    plan, reason = mol1.detect_mol1_split_trunk(trunk)
    assert plan is not None and reason == "ok"
    assert plan.is_canonical_mol1 is True
    assert plan.stage1_indices == tuple(range(8))
    assert plan.stage2_indices == tuple(range(8, 48))
    assert plan.stage1_c_z == 448 and plan.stage1_skip_triattn is True
    assert plan.stage2_c_z == 320 and plan.stage2_single_trans_fp32 is True

    # Unknown mid-stack adapter MUST be rejected cleanly.
    bad_trunk = _Mol1MockTrunk(n1=8, n2=40, bad_adapter=True).eval()
    bad_plan, bad_reason = mol1.detect_mol1_split_trunk(bad_trunk)
    assert bad_plan is None and "unknown_mid_stack_adapter" in bad_reason

    # Verify FP32 dynamic range near 300,000 is preserved cleanly, and BF16 fails guard.
    s_big_f32 = torch.full((1, 3, 16), 300000.0, dtype=torch.float32)
    z = torch.randn(1, 3, 3, 448, dtype=torch.float32)
    ref_s, ref_z = trunk(s_big_f32, z)
    res = mol1.convert_mol1_split_trunk(trunk)
    assert res.active is True
    with torch.no_grad():
        out_s, out_z = trunk(s_big_f32, z)
    assert out_s.dtype == torch.float32 and torch.isfinite(out_s).all()
    assert torch.allclose(out_s, ref_s, atol=1e-2, rtol=1e-5)
    assert torch.allclose(out_z, ref_z, atol=1e-4, rtol=1e-5)

    ok_bf16, bf16_reason = mol1.check_fp32_dynamic_range(s_big_f32.bfloat16())
    assert not ok_bf16 and "fp32_range_guard" in bf16_reason
    mol1.unpatch_mol1()


def test_bioemu2_130k_guard_and_batch_sampling_range() -> None:
    assert bioemu2.is_supported_bioemu2_batch(1)
    for b in range(5, 17):
        assert bioemu2.is_supported_bioemu2_batch(b)
    assert not bioemu2.is_supported_bioemu2_batch(0)
    assert not bioemu2.is_supported_bioemu2_batch(32)

    ok_big, reason = bioemu2.check_bioemu2_range_guard(torch.tensor([130000.0], dtype=torch.float32))
    assert not ok_big and "range_guard_fp32_required" in reason
    ok_small, reason_s = bioemu2.check_bioemu2_range_guard(torch.tensor([12.5], dtype=torch.bfloat16))
    assert ok_small and reason_s == "ok"


def test_chai1_eager_state_dict_bridge_and_autograd_without_jit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even if torch.jit is disabled/unusable, eager state-dict bridge works with full F+B!
    def _forbid_jit(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("chai1_eager must never invoke torch.jit")

    monkeypatch.setattr(torch.jit, "script", _forbid_jit, raising=False)
    monkeypatch.setattr(torch.jit, "trace", _forbid_jit, raising=False)
    monkeypatch.setattr(torch.jit, "load", _forbid_jit, raising=False)

    c_z = 32
    sd = {
        "trunk.layers.0.tri_mul_proj.weight": torch.randn(c_z, c_z) * 0.1,
        "trunk.layers.0.tri_mul_proj.bias": torch.zeros(c_z),
        "trunk.layers.0.tri_mul_out.weight": torch.randn(c_z, c_z) * 0.1,
        "trunk.layers.0.tri_mul_out.bias": torch.zeros(c_z),
        "trunk.layers.0.tri_attn_proj.weight": torch.randn(c_z, c_z) * 0.1,
        "trunk.layers.0.tri_attn_proj.bias": torch.zeros(c_z),
        "trunk.layers.0.tri_attn_out.weight": torch.randn(c_z, c_z) * 0.1,
        "trunk.layers.0.tri_attn_out.bias": torch.zeros(c_z),
        "trunk.layers.0.gate_mul": torch.ones(c_z) * 0.5,
        "trunk.layers.0.gate_attn": torch.ones(c_z) * 0.75,
        "esm2.proj.weight": torch.randn(16, 24) * 0.1,
        "esm2.proj.bias": torch.zeros(16),
    }
    trunk = chai1_eager.build_eager_chai1_trunk_from_state_dict(sd, config={"c_z": c_z})
    assert chai1_eager.detect_chai1_dialect(trunk) == "parallel_pair_c256"
    assert torch.allclose(trunk.pair_blocks[0].gate_mul, torch.full((c_z,), 0.5))

    z = torch.randn(1, 4, 4, c_z, requires_grad=True)
    esm_emb = torch.randn(1, 4, 24, requires_grad=True)
    pm = torch.ones(1, 4, 4)
    s_out, z_out = trunk(z, pair_mask=pm, esm2_emb=esm_emb)
    (s_out.sum() + z_out.sum()).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert esm_emb.grad is not None and torch.isfinite(esm_emb.grad).all()


def test_rfd4_epoch_cache_and_rf3_nores_sparse_and_promera2_ckpt() -> None:
    # RFD4 alternating pair-epoch cache hits on unchanged z and invalidates on mutation.
    cache = rfd4_proteina.PairEpochBiasCache(max_entries=4)
    z = torch.randn(2, 4, 4, 16)
    w = torch.randn(8, 16)
    owner_a = object()
    b0, b1 = cache.get_or_compute(owner_a, 0, z, w)
    assert cache.misses == 1 and cache.hits == 0
    owner = object()
    c0, c1 = cache.get_or_compute(owner, 0, z, w)
    c0_hit, c1_hit = cache.get_or_compute(owner, 0, z, w)
    assert cache.hits == 1
    assert torch.equal(c0, c0_hit) and torch.equal(c1, c1_hit)
    z.add_(1.0)  # increments z._version -> cache miss!
    d0, _ = cache.get_or_compute(owner, 0, z, w)
    assert cache.hits == 1 and not torch.equal(d0, c0)

    # RF3 sparse atom attention routing & noResidual decline.
    class _SparseAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 2
            self.q_proj = nn.Linear(8, 8)
            self.k_proj = nn.Linear(8, 8)
            self.v_proj = nn.Linear(8, 8)
            self.out_proj = nn.Linear(8, 8)

        def forward(self, x, nbr_idx, edge_bias=None, nbr_mask=None):
            raise AssertionError("Should be intercepted by sparse_atom_attn")

    sa = _SparseAttn().eval()
    assert rf3_rfd3.detect_rf3_dialect(sa) == "sparse_atom_attn"
    reset_dispatch_stats()
    assert rf3_rfd3.convert_rf3_module(sa).active is True
    out = sa(torch.randn(1, 4, 8), torch.randint(0, 4, (1, 4, 2)))
    assert out.shape == (1, 4, 8) and torch.isfinite(out).all()
    assert get_dispatch_stats()["total_dispatches"] == 1
    rf3_rfd3.unpatch_rf3_rfd3()

    # ProMera-2 checkpoint-wrapped block dialect detection.
    inner = nn.Module()
    inner.packed_projection = nn.Linear(16, 32)
    inner.head_dim = 48
    wrap = nn.Module()
    wrap._checkpoint_wrapped_module = inner
    pm2 = nn.Module()
    pm2.layers = nn.ModuleList([wrap])
    assert promera2.detect_promera2_dialect(pm2) == "token_dit_rope48"
    ok_p, reason_p = promera2.verify_rope3d_bias_parity(b0, b0)
    assert ok_p and reason_p == "ok"
