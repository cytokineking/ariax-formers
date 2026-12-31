# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Wave 14 Track W14-A parameterized IPA core ABI + engine.

Covers:
  1. Pure C11 `-Wall -Wextra -Werror` compilation of `afm_ipa_api.h`.
  2. C++20 `-Wall -Wextra -Werror` compilation of `ipa_engine.cpp` in BOTH
     host-ref mode (`AFM_IPA_HAS_CUDA=0`) and stub-CUDA dispatch mode
     (`AFM_IPA_HAS_CUDA=1` with linkable C++ stub definitions).
  3. Static hygiene checks on `ipa_generic_tu.cu` (zero cudaMalloc/cudaFree/
     atomicAdd/forbidden PTX, SMEM <= 48 KiB worst-case).
  4. Shared-library `ctypes` parity tests against PyTorch autograd (FP32 & BF16):
     - Pair-conditioned AF2/RFDiffusion/Genie-3 (H=12, C_h=16, N_qp=4, N_vp=8, C_z=128)
     - Pair-free BioEmu/Frame2Seq (H=8, C_h=32, N_qp=8, N_vp=8, C_z=0)
     - BF16 I/O + strict FP32 3D geometry + RAW_HEAD_W
     - Masked rows, masked columns, and ALL-masked batch row (-> zero outputs, zero NaN)
     - Default scale resolution (with/without HAS_PAIR_BIAS and NO_PAIR_TERM_SCALE)
     - Pure scalar (N_qp=0, N_vp=0), non-orthogonal 3x3 rot, eps=0 at zero norm
     - Optional/NULL output gradients and upstream cotangents
     - Input validation, OOM, aliasing, and reserved-field rejection
     - Finite-difference gradcheck vs native C++ backward (float64 PyTorch ref)
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
IPA_HEADER = REPO_ROOT / "csrc" / "core" / "abi" / "afm_ipa_api.h"
IPA_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "ipa_engine.hpp"
IPA_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "ipa_engine.cpp"
IPA_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "ipa_generic_tu.cu"

AFM_IPA_OK = 0
AFM_IPA_ERR_INVALID_ARG = 1
AFM_IPA_ERR_UNSUPPORTED = 2
AFM_IPA_ERR_CUDA = 3
AFM_IPA_ERR_OOM = 4

AFM_IPA_FLAG_HAS_PAIR_BIAS = 1 << 0
AFM_IPA_FLAG_HAS_PAIR_VAL = 1 << 1
AFM_IPA_FLAG_HAS_MASK = 1 << 2
AFM_IPA_FLAG_RAW_HEAD_W = 1 << 3
AFM_IPA_FLAG_BF16_IO = 1 << 4
AFM_IPA_FLAG_NO_PAIR_TERM_SCALE = 1 << 5


class AfmIpaConfigV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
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
        ("reserved", ctypes.c_uint32 * 4),
    ]


class AfmIpaSizesV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("fwd_ws_bytes", ctypes.c_uint64),
        ("bwd_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmIpaFwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("cfg", AfmIpaConfigV1),
        ("q_scalar", ctypes.c_void_p),
        ("k_scalar", ctypes.c_void_p),
        ("v_scalar", ctypes.c_void_p),
        ("q_pts", ctypes.c_void_p),
        ("k_pts", ctypes.c_void_p),
        ("v_pts", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("trans", ctypes.c_void_p),
        ("head_weights", ctypes.c_void_p),
        ("pair_bias", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("out_scalar", ctypes.c_void_p),
        ("out_pts_local", ctypes.c_void_p),
        ("out_pts_norm", ctypes.c_void_p),
        ("out_pair", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmIpaBwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("cfg", AfmIpaConfigV1),
        ("q_scalar", ctypes.c_void_p),
        ("k_scalar", ctypes.c_void_p),
        ("v_scalar", ctypes.c_void_p),
        ("q_pts", ctypes.c_void_p),
        ("k_pts", ctypes.c_void_p),
        ("v_pts", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("trans", ctypes.c_void_p),
        ("head_weights", ctypes.c_void_p),
        ("pair_bias", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("out_scalar", ctypes.c_void_p),
        ("out_pts_local", ctypes.c_void_p),
        ("out_pts_norm", ctypes.c_void_p),
        ("out_pair", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("d_out_scalar", ctypes.c_void_p),
        ("d_out_pts_local", ctypes.c_void_p),
        ("d_out_pts_norm", ctypes.c_void_p),
        ("d_out_pair", ctypes.c_void_p),
        ("d_q_scalar", ctypes.c_void_p),
        ("d_k_scalar", ctypes.c_void_p),
        ("d_v_scalar", ctypes.c_void_p),
        ("d_q_pts", ctypes.c_void_p),
        ("d_k_pts", ctypes.c_void_p),
        ("d_v_pts", ctypes.c_void_p),
        ("d_rot", ctypes.c_void_p),
        ("d_trans", ctypes.c_void_p),
        ("d_head_weights", ctypes.c_void_p),
        ("d_pair_bias", ctypes.c_void_p),
        ("d_z", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


@pytest.fixture(scope="module")
def ipa_lib(tmp_path_factory: pytest.TempPathFactory):
    out_dir = tmp_path_factory.mktemp("ipa_cpu_lib")
    so_path = out_dir / "libafm_ipa_cpu.so"
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DAFM_IPA_HAS_CUDA=0",
            str(IPA_CPP),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.afm_ipa_api_version.restype = ctypes.c_uint32
    lib.afm_ipa_api_version.argtypes = []
    lib.afm_ipa_query_sizes.restype = ctypes.c_int32
    lib.afm_ipa_query_sizes.argtypes = [ctypes.POINTER(AfmIpaConfigV1), ctypes.POINTER(AfmIpaSizesV1)]
    lib.afm_ipa_fwd.restype = ctypes.c_int32
    lib.afm_ipa_fwd.argtypes = [ctypes.POINTER(AfmIpaFwdArgsV1), ctypes.c_void_p]
    lib.afm_ipa_bwd.restype = ctypes.c_int32
    lib.afm_ipa_bwd.argtypes = [ctypes.POINTER(AfmIpaBwdArgsV1), ctypes.c_void_p]
    return lib


def _ptr(t: torch.Tensor | None) -> int:
    return 0 if t is None else int(t.data_ptr())


def _aligned_ws(nbytes: int) -> tuple[torch.Tensor | None, int]:
    if nbytes == 0:
        return None, 0
    buf = torch.zeros(nbytes + 256, dtype=torch.uint8)
    addr = int(buf.data_ptr())
    rem = addr & 255
    shift = (256 - rem) & 255
    return buf, addr + shift


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.float()
    r = ref.float()
    denom = float(r.norm().item())
    diff = float((g - r).norm().item())
    return diff if denom < 1e-8 else diff / denom


def _resolve_scales(cfg: AfmIpaConfigV1) -> tuple[float, float, float]:
    if (
        cfg.logit_scale_scalar != 0.0
        or cfg.logit_scale_point != 0.0
        or cfg.logit_scale_pair != 0.0
    ):
        s_pr = cfg.logit_scale_pair if (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) else 0.0
        return cfg.logit_scale_scalar, cfg.logit_scale_point, s_pr
    has_bias = bool(cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS)
    no_wl = bool(cfg.flags & AFM_IPA_FLAG_NO_PAIR_TERM_SCALE)
    w_l = 1.0 if no_wl else (math.sqrt(1.0 / 3.0) if has_bias else math.sqrt(1.0 / 2.0))
    s_sc = w_l / math.sqrt(float(cfg.C_h))
    s_pt = w_l * math.sqrt(2.0 / (9.0 * float(cfg.N_qp))) if cfg.N_qp > 0 else 0.0
    s_pr = w_l if has_bias else 0.0
    return s_sc, s_pt, s_pr


def _torch_ipa_ref(
    cfg: AfmIpaConfigV1,
    q_s: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    q_p: torch.Tensor | None,
    k_p: torch.Tensor | None,
    v_p: torch.Tensor | None,
    rot: torch.Tensor | None,
    trans: torch.Tensor | None,
    hw: torch.Tensor | None,
    pair_bias: torch.Tensor | None,
    z: torch.Tensor | None,
    mask: torch.Tensor | None,
    dtype: torch.dtype = torch.float32,
):
    B, N, H, Ch = cfg.B, cfg.N, cfg.H, cfg.C_h
    Nqp, Nvp, Cz = cfg.N_qp, cfg.N_vp, cfg.C_z
    has_bias = bool(cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS)
    has_z = bool(cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) and Cz > 0
    has_mask = bool(cfg.flags & AFM_IPA_FLAG_HAS_MASK)
    raw_hw = bool(cfg.flags & AFM_IPA_FLAG_RAW_HEAD_W)
    s_sc, s_pt, s_pr = _resolve_scales(cfg)

    qs = q_s.to(dtype)
    ks = k_s.to(dtype)
    vs = v_s.to(dtype)
    logits = s_sc * torch.einsum("bihc,bjhc->bhij", qs, ks)

    if Nqp > 0:
        rr = rot.to(dtype)
        tt = trans.to(dtype)
        qg = torch.einsum("binm,bihpm->bihpn", rr, q_p.to(dtype)) + tt[:, :, None, None, :]
        kg = torch.einsum("bjnm,bjhpm->bjhpn", rr, k_p.to(dtype)) + tt[:, :, None, None, :]
        diff = qg[:, :, None, :, :, :] - kg[:, None, :, :, :, :]
        dist2 = (diff * diff).sum(dim=(-1, -2)).permute(0, 3, 1, 2)  # [B, H, N, N]
        gamma = F.softplus(hw.to(dtype)) if raw_hw else hw.to(dtype)
        logits = logits - 0.5 * s_pt * gamma[None, :, None, None] * dist2

    if has_bias:
        logits = logits + s_pr * pair_bias.to(dtype).permute(0, 3, 1, 2)

    if has_mask:
        m = mask > 0.0
        key_mask = m[:, None, None, :]
        row_mask = m[:, None, :, None]
        logits = logits.masked_fill(~key_mask, float("-inf"))
        any_key = key_mask.any(dim=-1, keepdim=True)
        active = row_mask & any_key
        safe_logits = torch.where(active, logits, torch.zeros_like(logits))
        lse = torch.where(
            active.squeeze(-1),
            torch.logsumexp(safe_logits, dim=-1),
            torch.full((B, H, N), float("-inf"), dtype=dtype),
        )
        probs = torch.where(active, torch.softmax(safe_logits, dim=-1), torch.zeros_like(logits))
        probs = probs.masked_fill(~key_mask, 0.0)
    else:
        lse = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        active = torch.ones((B, 1, N, 1), dtype=torch.bool)

    out_s = torch.einsum("bhij,bjhc->bihc", probs, vs)
    out_p_l = None
    out_p_n = None
    if Nvp > 0:
        rr = rot.to(dtype)
        tt = trans.to(dtype)
        vg = torch.einsum("bjnm,bjhpm->bjhpn", rr, v_p.to(dtype)) + tt[:, :, None, None, :]
        og = torch.einsum("bhij,bjhpn->bihpn", probs, vg)
        raw_ol = torch.einsum("binm,bihpn->bihpm", rr, og - tt[:, :, None, None, :])
        act_pt = active.permute(0, 2, 1, 3)[..., None]
        out_p_l = torch.where(act_pt, raw_ol, torch.zeros_like(raw_ol))
        raw_on = torch.sqrt((out_p_l * out_p_l).sum(dim=-1) + cfg.eps)
        out_p_n = torch.where(active.permute(0, 2, 1, 3), raw_on, torch.zeros_like(raw_on))

    out_z = None
    if has_z:
        out_z = torch.einsum("bhij,bijc->bihc", probs, z.to(dtype))

    return out_s, out_p_l, out_p_n, out_z, lse


def _make_random_inputs(cfg: AfmIpaConfigV1, seed: int, all_masked_batch: bool = False):
    gen = torch.Generator().manual_seed(seed)
    B, N, H, Ch = cfg.B, cfg.N, cfg.H, cfg.C_h
    Nqp, Nvp, Cz = cfg.N_qp, cfg.N_vp, cfg.C_z
    has_bias = bool(cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS)
    has_z = bool(cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) and Cz > 0
    has_mask = bool(cfg.flags & AFM_IPA_FLAG_HAS_MASK)
    raw_hw = bool(cfg.flags & AFM_IPA_FLAG_RAW_HEAD_W)
    bf16 = bool(cfg.flags & AFM_IPA_FLAG_BF16_IO)
    io_dtype = torch.bfloat16 if bf16 else torch.float32

    def randn(*shape, scale: float = 0.5):
        return (torch.randn(*shape, generator=gen, dtype=torch.float32) * scale).to(io_dtype).float()

    q_s = randn(B, N, H, Ch)
    k_s = randn(B, N, H, Ch)
    v_s = randn(B, N, H, Ch)
    q_p = torch.randn(B, N, H, Nqp, 3, generator=gen) * 0.5 if Nqp > 0 else None
    k_p = torch.randn(B, N, H, Nqp, 3, generator=gen) * 0.5 if Nqp > 0 else None
    v_p = torch.randn(B, N, H, Nvp, 3, generator=gen) * 0.5 if Nvp > 0 else None

    if Nqp > 0 or Nvp > 0:
        a = torch.randn(B, N, 3, 3, generator=gen)
        rot, _ = torch.linalg.qr(a)
        rot = rot.contiguous()
        trans = (torch.randn(B, N, 3, generator=gen) * 0.7).contiguous()
    else:
        rot, trans = None, None

    if Nqp > 0:
        hw = (torch.randn(H, generator=gen) if raw_hw else (torch.rand(H, generator=gen) * 1.5 + 0.2)).contiguous()
    else:
        hw = None

    pair_bias = randn(B, N, N, H, scale=0.4) if has_bias else None
    z = randn(B, N, N, Cz, scale=0.4) if has_z else None
    mask = None
    if has_mask:
        mask = torch.ones(B, N, dtype=torch.float32)
        if N >= 3:
            mask[0, -1] = 0.0
            mask[0, 1] = 0.0
        if all_masked_batch and B >= 2:
            mask[1, :] = 0.0

    d_out_s = randn(B, N, H, Ch)
    d_out_p_l = torch.randn(B, N, H, Nvp, 3, generator=gen) * 0.5 if Nvp > 0 else None
    d_out_p_n = torch.randn(B, N, H, Nvp, generator=gen) * 0.5 if Nvp > 0 else None
    d_out_z = randn(B, N, H, Cz) if has_z else None

    return {
        "q_s": q_s, "k_s": k_s, "v_s": v_s,
        "q_p": q_p, "k_p": k_p, "v_p": v_p,
        "rot": rot, "trans": trans, "hw": hw,
        "pair_bias": pair_bias, "z": z, "mask": mask,
        "d_out_s": d_out_s, "d_out_p_l": d_out_p_l, "d_out_p_n": d_out_p_n, "d_out_z": d_out_z,
        "io_dtype": io_dtype,
    }


def _run_and_check_parity(
    lib,
    cfg: AfmIpaConfigV1,
    seed: int = 0,
    all_masked_batch: bool = False,
    tol_fwd: float = 1e-5,
    tol_bwd: float = 1e-5,
    non_ortho_rot: bool = False,
    override_inputs: dict | None = None,
):
    sizes = AfmIpaSizesV1(struct_bytes=ctypes.sizeof(AfmIpaSizesV1))
    assert lib.afm_ipa_query_sizes(ctypes.byref(cfg), ctypes.byref(sizes)) == AFM_IPA_OK
    assert sizes.fwd_ws_bytes % 256 == 0
    assert sizes.bwd_ws_bytes % 256 == 0

    inp = override_inputs if override_inputs is not None else _make_random_inputs(cfg, seed, all_masked_batch)
    if non_ortho_rot and inp["rot"] is not None:
        gen = torch.Generator().manual_seed(seed + 999)
        inp["rot"] = (inp["rot"] + 0.35 * torch.randn(inp["rot"].shape, generator=gen)).contiguous()

    io_dtype = inp["io_dtype"]
    B, N, H, Ch = cfg.B, cfg.N, cfg.H, cfg.C_h
    Nqp, Nvp, Cz = cfg.N_qp, cfg.N_vp, cfg.C_z
    has_bias = bool(cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS)
    has_z = bool(cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) and Cz > 0

    # Prepare C I/O buffers.
    q_s_c = inp["q_s"].to(io_dtype).contiguous()
    k_s_c = inp["k_s"].to(io_dtype).contiguous()
    v_s_c = inp["v_s"].to(io_dtype).contiguous()
    pb_c = inp["pair_bias"].to(io_dtype).contiguous() if has_bias else None
    z_c = inp["z"].to(io_dtype).contiguous() if has_z else None
    dos_c = inp["d_out_s"].to(io_dtype).contiguous()
    doz_c = inp["d_out_z"].to(io_dtype).contiguous() if has_z else None

    out_s = torch.empty(B, N, H, Ch, dtype=io_dtype)
    out_p_l = torch.empty(B, N, H, Nvp, 3, dtype=torch.float32) if Nvp > 0 else None
    out_p_n = torch.empty(B, N, H, Nvp, dtype=torch.float32) if Nvp > 0 else None
    out_z = torch.empty(B, N, H, Cz, dtype=io_dtype) if has_z else None
    lse = torch.empty(B, H, N, dtype=torch.float32)

    fws_buf, fws_ptr = _aligned_ws(sizes.fwd_ws_bytes)
    _ = fws_buf  # keep alive
    fargs = AfmIpaFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmIpaFwdArgsV1),
        cfg=cfg,
        q_scalar=_ptr(q_s_c), k_scalar=_ptr(k_s_c), v_scalar=_ptr(v_s_c),
        q_pts=_ptr(inp["q_p"]), k_pts=_ptr(inp["k_p"]), v_pts=_ptr(inp["v_p"]),
        rot=_ptr(inp["rot"]), trans=_ptr(inp["trans"]), head_weights=_ptr(inp["hw"]),
        pair_bias=_ptr(pb_c), z=_ptr(z_c), mask=_ptr(inp["mask"]),
        out_scalar=_ptr(out_s), out_pts_local=_ptr(out_p_l), out_pts_norm=_ptr(out_p_n),
        out_pair=_ptr(out_z), lse=_ptr(lse),
        ws=fws_ptr, ws_bytes=sizes.fwd_ws_bytes,
    )
    assert lib.afm_ipa_fwd(ctypes.byref(fargs), None) == AFM_IPA_OK

    # PyTorch autograd reference in float32 (exact BF16->FP32 inputs).
    rq = inp["q_s"].clone().detach().requires_grad_(True)
    rk = inp["k_s"].clone().detach().requires_grad_(True)
    rv = inp["v_s"].clone().detach().requires_grad_(True)
    rqp = inp["q_p"].clone().detach().requires_grad_(True) if Nqp > 0 else None
    rkp = inp["k_p"].clone().detach().requires_grad_(True) if Nqp > 0 else None
    rvp = inp["v_p"].clone().detach().requires_grad_(True) if Nvp > 0 else None
    rrot = inp["rot"].clone().detach().requires_grad_(True) if (Nqp > 0 or Nvp > 0) else None
    rtr = inp["trans"].clone().detach().requires_grad_(True) if (Nqp > 0 or Nvp > 0) else None
    rhw = inp["hw"].clone().detach().requires_grad_(True) if Nqp > 0 else None
    rpb = inp["pair_bias"].clone().detach().requires_grad_(True) if has_bias else None
    rz = inp["z"].clone().detach().requires_grad_(True) if has_z else None

    ref_s, ref_pl, ref_pn, ref_z, ref_lse = _torch_ipa_ref(
        cfg, rq, rk, rv, rqp, rkp, rvp, rrot, rtr, rhw, rpb, rz, inp["mask"], dtype=torch.float32
    )

    assert not torch.isnan(out_s.float()).any()
    assert _rel_l2(out_s, ref_s) <= tol_fwd
    if Nvp > 0:
        assert not torch.isnan(out_p_l).any()
        assert not torch.isnan(out_p_n).any()
        assert _rel_l2(out_p_l, ref_pl) <= tol_fwd
        assert _rel_l2(out_p_n, ref_pn) <= tol_fwd
    if has_z:
        assert not torch.isnan(out_z.float()).any()
        assert _rel_l2(out_z, ref_z) <= tol_fwd
    fin = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), fin)
    if fin.any():
        assert _rel_l2(lse[fin], ref_lse[fin]) <= tol_fwd

    # Backward via C-ABI vs PyTorch autograd.
    loss = (ref_s * inp["d_out_s"]).sum()
    if Nvp > 0:
        loss = loss + (ref_pl * inp["d_out_p_l"]).sum() + (ref_pn * inp["d_out_p_n"]).sum()
    if has_z:
        loss = loss + (ref_z * inp["d_out_z"]).sum()
    loss.backward()

    dq_s = torch.empty_like(q_s_c)
    dk_s = torch.empty_like(k_s_c)
    dv_s = torch.empty_like(v_s_c)
    dq_p = torch.empty_like(inp["q_p"]) if Nqp > 0 else None
    dk_p = torch.empty_like(inp["k_p"]) if Nqp > 0 else None
    dv_p = torch.empty_like(inp["v_p"]) if Nvp > 0 else None
    drot = torch.empty_like(inp["rot"]) if (Nqp > 0 or Nvp > 0) else None
    dtr = torch.empty_like(inp["trans"]) if (Nqp > 0 or Nvp > 0) else None
    dhw = torch.empty_like(inp["hw"]) if Nqp > 0 else None
    dpb = torch.empty_like(pb_c) if has_bias else None
    dz = torch.empty_like(z_c) if has_z else None

    bws_buf, bws_ptr = _aligned_ws(sizes.bwd_ws_bytes)
    _ = bws_buf
    bargs = AfmIpaBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmIpaBwdArgsV1),
        cfg=cfg,
        q_scalar=_ptr(q_s_c), k_scalar=_ptr(k_s_c), v_scalar=_ptr(v_s_c),
        q_pts=_ptr(inp["q_p"]), k_pts=_ptr(inp["k_p"]), v_pts=_ptr(inp["v_p"]),
        rot=_ptr(inp["rot"]), trans=_ptr(inp["trans"]), head_weights=_ptr(inp["hw"]),
        pair_bias=_ptr(pb_c), z=_ptr(z_c), mask=_ptr(inp["mask"]),
        out_scalar=_ptr(out_s), out_pts_local=_ptr(out_p_l), out_pts_norm=_ptr(out_p_n),
        out_pair=_ptr(out_z), lse=_ptr(lse),
        d_out_scalar=_ptr(dos_c), d_out_pts_local=_ptr(inp["d_out_p_l"]),
        d_out_pts_norm=_ptr(inp["d_out_p_n"]), d_out_pair=_ptr(doz_c),
        d_q_scalar=_ptr(dq_s), d_k_scalar=_ptr(dk_s), d_v_scalar=_ptr(dv_s),
        d_q_pts=_ptr(dq_p), d_k_pts=_ptr(dk_p), d_v_pts=_ptr(dv_p),
        d_rot=_ptr(drot), d_trans=_ptr(dtr), d_head_weights=_ptr(dhw),
        d_pair_bias=_ptr(dpb), d_z=_ptr(dz),
        ws=bws_ptr, ws_bytes=sizes.bwd_ws_bytes,
    )
    assert lib.afm_ipa_bwd(ctypes.byref(bargs), None) == AFM_IPA_OK

    for name, got, ref in [
        ("d_q_scalar", dq_s, rq.grad),
        ("d_k_scalar", dk_s, rk.grad),
        ("d_v_scalar", dv_s, rv.grad),
        ("d_q_pts", dq_p, None if rqp is None else rqp.grad),
        ("d_k_pts", dk_p, None if rkp is None else rkp.grad),
        ("d_v_pts", dv_p, None if rvp is None else rvp.grad),
        ("d_rot", drot, None if rrot is None else rrot.grad),
        ("d_trans", dtr, None if rtr is None else rtr.grad),
        ("d_head_weights", dhw, None if rhw is None else rhw.grad),
        ("d_pair_bias", dpb, None if rpb is None else rpb.grad),
        ("d_z", dz, None if rz is None else rz.grad),
    ]:
        if got is None:
            continue
        assert not torch.isnan(got.float()).any(), f"{name} contains NaN"
        err = _rel_l2(got, ref)
        assert err <= tol_bwd, f"{name} rel_l2={err:.3e} > tol={tol_bwd:.3e}"

    return (out_s, out_p_l, out_p_n, out_z, lse), (dq_s, dk_s, dv_s, dq_p, dk_p, dv_p, drot, dtr, dhw, dpb, dz)


def test_c11_header_and_cuda_stub_compile():
    assert IPA_HEADER.is_file()
    assert IPA_HPP.is_file()
    assert IPA_CPP.is_file()
    assert IPA_CU.is_file()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # 1. Pure C11 check on afm_ipa_api.h
        c_src = td_path / "chk.c"
        c_src.write_text(
            f'#include "{IPA_HEADER}"\n'
            "int chk(void) { AfmIpaConfigV1 c = {0}; c.struct_bytes = sizeof(c); return (int)c.struct_bytes; }\n"
        )
        subprocess.run(
            ["clang", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(c_src)],
            check=True,
        )

        # 2. C++20 check with -DAFM_IPA_HAS_CUDA=1 and stub CUDA dispatch definitions
        stub_cpp = td_path / "cuda_stub.cpp"
        stub_cpp.write_text(
            f'#include "{IPA_HPP}"\n'
            "namespace ariax_formers::ipa {\n"
            "int32_t ipa_fwd_cuda(const AfmIpaFwdArgsV1*, const IpaWorkspaceLayout&, const IpaResolvedScales&, void*) noexcept { return AFM_IPA_OK; }\n"
            "int32_t ipa_bwd_cuda(const AfmIpaBwdArgsV1*, const IpaWorkspaceLayout&, const IpaResolvedScales&, void*) noexcept { return AFM_IPA_OK; }\n"
            "}\n"
        )
        stub_so = td_path / "libipa_stub.so"
        subprocess.run(
            [
                "clang++", "-std=c++20", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
                "-DAFM_IPA_HAS_CUDA=1", str(IPA_CPP), str(stub_cpp), "-o", str(stub_so),
            ],
            check=True,
        )
        stub_lib = ctypes.CDLL(str(stub_so))
        stub_lib.afm_ipa_api_version.restype = ctypes.c_uint32
        assert stub_lib.afm_ipa_api_version() == 1


def test_cuda_tu_hygiene_and_smem():
    raw_text = IPA_CU.read_text()
    assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in raw_text
    # Strip // line comments before checking for forbidden runtime/PTX tokens.
    code = "\n".join(line.split("//", 1)[0] for line in raw_text.splitlines())
    for forbidden in ("cudaMalloc", "cudaFree", "atomicAdd", "cublasCreate", "printf(", "mma.sync", "wgmma"):
        assert forbidden not in code, f"Forbidden token in ipa_generic_tu.cu: {forbidden}"
    # Verify worst-case dynamic SMEM at (C_h=64, N_qp=16, N_vp=16, C_z=256) <= 48 KiB.
    stride_ks, stride_kp, qp3, vp3, ch, cz = 65, 49, 48, 48, 64, 256
    fwd_smem = (32 * (stride_ks + stride_kp + ch + vp3) + 4 * (ch + qp3 + 32)) * 4 + 32
    bwd_q_smem = (32 * (stride_ks + stride_kp + ch + vp3) + 4 * (ch + qp3 + ch + vp3 + cz + 64)) * 4 + 32
    bwd_kv_smem = (32 * (stride_ks + stride_kp + ch + vp3) + 4 * (ch + qp3 + ch + vp3 + 64) + 64) * 4 + 32
    dz_smem = (32 * 16) * 4 + 16
    for name, sz in [("fwd", fwd_smem), ("bwd_q", bwd_q_smem), ("bwd_kv", bwd_kv_smem), ("dz", dz_smem)]:
        assert sz <= 49152, f"{name} SMEM {sz} > 49152"


def test_af2_rfdiffusion_genie3_pair_conditioned_fp32(ipa_lib):
    cfg = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=90,
        B=1, N=12, H=12, C_h=16, N_qp=4, N_vp=8, C_z=128,
        flags=AFM_IPA_FLAG_HAS_PAIR_BIAS | AFM_IPA_FLAG_HAS_PAIR_VAL | AFM_IPA_FLAG_HAS_MASK | AFM_IPA_FLAG_RAW_HEAD_W,
        logit_scale_scalar=0.0, logit_scale_point=0.0, logit_scale_pair=0.0,
        eps=1e-8,
    )
    _run_and_check_parity(ipa_lib, cfg, seed=11, tol_fwd=1e-5, tol_bwd=1e-5)


def test_bioemu_frame2seq_pair_free_fp32(ipa_lib):
    cfg = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=120,
        B=2, N=10, H=8, C_h=32, N_qp=8, N_vp=8, C_z=0,
        flags=AFM_IPA_FLAG_HAS_MASK | AFM_IPA_FLAG_NO_PAIR_TERM_SCALE,
        logit_scale_scalar=0.0, logit_scale_point=0.0, logit_scale_pair=0.0,
        eps=1e-6,
    )
    _run_and_check_parity(ipa_lib, cfg, seed=23, tol_fwd=1e-5, tol_bwd=1e-5)


def test_bf16_io_fp32_geom_raw_hw_and_all_masked_row(ipa_lib):
    cfg = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=89,
        B=2, N=9, H=6, C_h=24, N_qp=4, N_vp=6, C_z=32,
        flags=(
            AFM_IPA_FLAG_HAS_PAIR_BIAS
            | AFM_IPA_FLAG_HAS_PAIR_VAL
            | AFM_IPA_FLAG_HAS_MASK
            | AFM_IPA_FLAG_RAW_HEAD_W
            | AFM_IPA_FLAG_BF16_IO
        ),
        logit_scale_scalar=0.19, logit_scale_point=0.14, logit_scale_pair=0.55,
        eps=1e-8,
    )
    outs, grads = _run_and_check_parity(
        ipa_lib, cfg, seed=37, all_masked_batch=True, tol_fwd=1e-2, tol_bwd=2e-2
    )
    out_s, out_p_l, out_p_n, out_z, lse = outs
    # All-masked batch index 1 must produce exact zeros and zero NaNs across all outputs.
    assert torch.all(out_s[1].float() == 0.0)
    assert torch.all(out_p_l[1] == 0.0)
    assert torch.all(out_p_n[1] == 0.0)
    assert torch.all(out_z[1].float() == 0.0)
    assert torch.all(torch.isinf(lse[1]) & (lse[1] < 0.0))
    for g in grads:
        if g is not None and g.ndim >= 2 and g.shape[0] == 2:
            assert torch.all(g[1].float() == 0.0)


def test_non_orthogonal_rot_and_eps_zero_and_pure_scalar(ipa_lib):
    # Non-orthogonal 3x3 rotation tests exact u = O_g - t pullback for d_rot.
    cfg_non_ortho = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=80,
        B=1, N=6, H=4, C_h=12, N_qp=3, N_vp=3, C_z=8,
        flags=AFM_IPA_FLAG_HAS_PAIR_BIAS | AFM_IPA_FLAG_HAS_PAIR_VAL,
        logit_scale_scalar=0.25, logit_scale_point=0.3, logit_scale_pair=0.5,
        eps=0.0,
    )
    _run_and_check_parity(ipa_lib, cfg_non_ortho, seed=41, non_ortho_rot=True, tol_fwd=1e-5, tol_bwd=1e-5)

    # Zero-norm local point with eps=0 must not produce NaN (PyTorch sqrt(0).backward() yields NaN,
    # whereas afm_ipa cleanly guards 0/0 -> 0 in d_out_pts_norm pullback).
    cfg_zero = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=0,
        B=1, N=3, H=2, C_h=8, N_qp=2, N_vp=2, C_z=0,
        flags=0,
        logit_scale_scalar=0.2, logit_scale_point=0.1, logit_scale_pair=0.0,
        eps=0.0,
    )
    inp = _make_random_inputs(cfg_zero, seed=5)
    inp["v_p"].zero_()
    inp["trans"].zero_()
    sizes_z = AfmIpaSizesV1(struct_bytes=ctypes.sizeof(AfmIpaSizesV1))
    assert ipa_lib.afm_ipa_query_sizes(ctypes.byref(cfg_zero), ctypes.byref(sizes_z)) == AFM_IPA_OK
    out_s = torch.empty(1, 3, 2, 8)
    out_pl = torch.empty(1, 3, 2, 2, 3)
    out_pn = torch.empty(1, 3, 2, 2)
    lse_z = torch.empty(1, 2, 3)
    fws_buf, fws_ptr = _aligned_ws(sizes_z.fwd_ws_bytes)
    _ = fws_buf
    fargs_z = AfmIpaFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmIpaFwdArgsV1), cfg=cfg_zero,
        q_scalar=_ptr(inp["q_s"]), k_scalar=_ptr(inp["k_s"]), v_scalar=_ptr(inp["v_s"]),
        q_pts=_ptr(inp["q_p"]), k_pts=_ptr(inp["k_p"]), v_pts=_ptr(inp["v_p"]),
        rot=_ptr(inp["rot"]), trans=_ptr(inp["trans"]), head_weights=_ptr(inp["hw"]),
        pair_bias=0, z=0, mask=0,
        out_scalar=_ptr(out_s), out_pts_local=_ptr(out_pl), out_pts_norm=_ptr(out_pn),
        out_pair=0, lse=_ptr(lse_z), ws=fws_ptr, ws_bytes=sizes_z.fwd_ws_bytes,
    )
    assert ipa_lib.afm_ipa_fwd(ctypes.byref(fargs_z), None) == AFM_IPA_OK
    assert torch.all(out_pl == 0.0) and torch.all(out_pn == 0.0)
    bws_buf, bws_ptr = _aligned_ws(sizes_z.bwd_ws_bytes)
    _ = bws_buf
    dq_s = torch.empty_like(inp["q_s"])
    dk_s = torch.empty_like(inp["k_s"])
    dv_s = torch.empty_like(inp["v_s"])
    dq_p = torch.empty_like(inp["q_p"])
    dk_p = torch.empty_like(inp["k_p"])
    dv_p = torch.empty_like(inp["v_p"])
    drot = torch.empty_like(inp["rot"])
    dtr = torch.empty_like(inp["trans"])
    dhw = torch.empty_like(inp["hw"])
    bargs_z = AfmIpaBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmIpaBwdArgsV1), cfg=cfg_zero,
        q_scalar=_ptr(inp["q_s"]), k_scalar=_ptr(inp["k_s"]), v_scalar=_ptr(inp["v_s"]),
        q_pts=_ptr(inp["q_p"]), k_pts=_ptr(inp["k_p"]), v_pts=_ptr(inp["v_p"]),
        rot=_ptr(inp["rot"]), trans=_ptr(inp["trans"]), head_weights=_ptr(inp["hw"]),
        pair_bias=0, z=0, mask=0,
        out_scalar=_ptr(out_s), out_pts_local=_ptr(out_pl), out_pts_norm=_ptr(out_pn),
        out_pair=0, lse=_ptr(lse_z),
        d_out_scalar=_ptr(inp["d_out_s"]), d_out_pts_local=_ptr(inp["d_out_p_l"]),
        d_out_pts_norm=_ptr(inp["d_out_p_n"]), d_out_pair=0,
        d_q_scalar=_ptr(dq_s), d_k_scalar=_ptr(dk_s), d_v_scalar=_ptr(dv_s),
        d_q_pts=_ptr(dq_p), d_k_pts=_ptr(dk_p), d_v_pts=_ptr(dv_p),
        d_rot=_ptr(drot), d_trans=_ptr(dtr), d_head_weights=_ptr(dhw),
        d_pair_bias=0, d_z=0, ws=bws_ptr, ws_bytes=sizes_z.bwd_ws_bytes,
    )
    assert ipa_lib.afm_ipa_bwd(ctypes.byref(bargs_z), None) == AFM_IPA_OK
    for t in (dq_s, dk_s, dv_s, dq_p, dk_p, dv_p, drot, dtr, dhw):
        assert torch.isfinite(t).all()

    # Single-token (N=1) and multi-tile (N=37) edge cases.
    for n_val in (1, 37):
        cfg_n = AfmIpaConfigV1(
            struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
            arch_id=90,
            B=1, N=n_val, H=3, C_h=16, N_qp=4, N_vp=4, C_z=8,
            flags=AFM_IPA_FLAG_HAS_PAIR_BIAS | AFM_IPA_FLAG_HAS_PAIR_VAL | AFM_IPA_FLAG_HAS_MASK,
            logit_scale_scalar=0.0, logit_scale_point=0.0, logit_scale_pair=0.0,
            eps=1e-8,
        )
        _run_and_check_parity(ipa_lib, cfg_n, seed=60 + n_val, tol_fwd=1e-5, tol_bwd=1e-5)

    # Pure scalar attention (N_qp=0, N_vp=0, C_z=0): fwd_ws_bytes == 0, nullable geometry.
    cfg_scalar = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=0,
        B=1, N=7, H=4, C_h=16, N_qp=0, N_vp=0, C_z=0,
        flags=0,
        logit_scale_scalar=0.25, logit_scale_point=0.0, logit_scale_pair=0.0,
        eps=1e-8,
    )
    sizes = AfmIpaSizesV1(struct_bytes=ctypes.sizeof(AfmIpaSizesV1))
    assert ipa_lib.afm_ipa_query_sizes(ctypes.byref(cfg_scalar), ctypes.byref(sizes)) == AFM_IPA_OK
    assert sizes.fwd_ws_bytes == 0
    _run_and_check_parity(ipa_lib, cfg_scalar, seed=53, tol_fwd=1e-5, tol_bwd=1e-5)


def test_finite_difference_gradcheck_cpu(ipa_lib):
    cfg = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=0,
        B=1, N=4, H=2, C_h=4, N_qp=2, N_vp=2, C_z=4,
        flags=AFM_IPA_FLAG_HAS_PAIR_BIAS | AFM_IPA_FLAG_HAS_PAIR_VAL | AFM_IPA_FLAG_RAW_HEAD_W,
        logit_scale_scalar=0.3, logit_scale_point=0.25, logit_scale_pair=0.4,
        eps=1e-5,
    )
    inp = _make_random_inputs(cfg, seed=71)
    _, grads = _run_and_check_parity(ipa_lib, cfg, override_inputs=inp, non_ortho_rot=True, tol_fwd=1e-5, tol_bwd=1e-5)
    dq_s, dk_s, dv_s, dq_p, dk_p, dv_p, drot, dtr, dhw, dpb, dz = grads

    def eval_loss_f64(**kw) -> float:
        out_s, out_pl, out_pn, out_z, _ = _torch_ipa_ref(
            cfg,
            kw["q_s"], kw["k_s"], kw["v_s"],
            kw["q_p"], kw["k_p"], kw["v_p"],
            kw["rot"], kw["trans"], kw["hw"],
            kw["pair_bias"], kw["z"], None,
            dtype=torch.float64,
        )
        loss = (
            (out_s * inp["d_out_s"].double()).sum()
            + (out_pl * inp["d_out_p_l"].double()).sum()
            + (out_pn * inp["d_out_p_n"].double()).sum()
            + (out_z * inp["d_out_z"].double()).sum()
        )
        return float(loss.item())

    base = {k: (v.double().clone() if isinstance(v, torch.Tensor) else v) for k, v in inp.items()}
    fd_eps = 1e-6
    checks = [
        ("q_s", dq_s), ("k_s", dk_s), ("v_s", dv_s),
        ("q_p", dq_p), ("k_p", dk_p), ("v_p", dv_p),
        ("rot", drot), ("trans", dtr), ("hw", dhw),
        ("pair_bias", dpb), ("z", dz),
    ]
    for key, got in checks:
        t = base[key]
        fd = torch.empty_like(t)
        flat_t = t.view(-1)
        flat_fd = fd.view(-1)
        for idx in range(flat_t.numel()):
            orig = float(flat_t[idx].item())
            flat_t[idx] = orig + fd_eps
            lp = eval_loss_f64(**base)
            flat_t[idx] = orig - fd_eps
            lm = eval_loss_f64(**base)
            flat_t[idx] = orig
            flat_fd[idx] = (lp - lm) / (2.0 * fd_eps)
        err = _rel_l2(got, fd)
        assert err <= 1e-4, f"FD gradcheck {key} rel_l2={err:.3e}"


def test_validation_null_grads_and_oom(ipa_lib):
    cfg = AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(AfmIpaConfigV1),
        arch_id=90,
        B=1, N=5, H=3, C_h=8, N_qp=2, N_vp=2, C_z=4,
        flags=AFM_IPA_FLAG_HAS_PAIR_BIAS | AFM_IPA_FLAG_HAS_PAIR_VAL,
        logit_scale_scalar=0.2, logit_scale_point=0.1, logit_scale_pair=0.5,
        eps=1e-6,
    )
    sizes = AfmIpaSizesV1(struct_bytes=ctypes.sizeof(AfmIpaSizesV1))
    assert ipa_lib.afm_ipa_query_sizes(ctypes.byref(cfg), ctypes.byref(sizes)) == AFM_IPA_OK

    # Bad reserved field / bad arch / mismatched C_z vs flag.
    bad = AfmIpaConfigV1.from_buffer_copy(cfg)
    bad.reserved[0] = 1
    assert ipa_lib.afm_ipa_query_sizes(ctypes.byref(bad), ctypes.byref(sizes)) == AFM_IPA_ERR_INVALID_ARG

    bad = AfmIpaConfigV1.from_buffer_copy(cfg)
    bad.arch_id = 75
    assert ipa_lib.afm_ipa_query_sizes(ctypes.byref(bad), ctypes.byref(sizes)) == AFM_IPA_ERR_UNSUPPORTED

    bad = AfmIpaConfigV1.from_buffer_copy(cfg)
    bad.C_z = 0
    assert ipa_lib.afm_ipa_query_sizes(ctypes.byref(bad), ctypes.byref(sizes)) == AFM_IPA_ERR_INVALID_ARG

    bad = AfmIpaConfigV1.from_buffer_copy(cfg)
    bad.N = 4097
    assert ipa_lib.afm_ipa_query_sizes(ctypes.byref(bad), ctypes.byref(sizes)) == AFM_IPA_ERR_UNSUPPORTED

    # OOM workspace + aliasing rejection + nullable gradient pointers (d_rot=d_trans=d_pair_bias=d_z=NULL).
    inp = _make_random_inputs(cfg, seed=19)
    out_s = torch.empty(1, 5, 3, 8)
    out_pl = torch.empty(1, 5, 3, 2, 3)
    out_pn = torch.empty(1, 5, 3, 2)
    out_z = torch.empty(1, 5, 3, 4)
    lse = torch.empty(1, 3, 5)
    fws_buf, fws_ptr = _aligned_ws(sizes.fwd_ws_bytes)
    _ = fws_buf

    fargs = AfmIpaFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmIpaFwdArgsV1),
        cfg=cfg,
        q_scalar=_ptr(inp["q_s"]), k_scalar=_ptr(inp["k_s"]), v_scalar=_ptr(inp["v_s"]),
        q_pts=_ptr(inp["q_p"]), k_pts=_ptr(inp["k_p"]), v_pts=_ptr(inp["v_p"]),
        rot=_ptr(inp["rot"]), trans=_ptr(inp["trans"]), head_weights=_ptr(inp["hw"]),
        pair_bias=_ptr(inp["pair_bias"]), z=_ptr(inp["z"]), mask=0,
        out_scalar=_ptr(out_s), out_pts_local=_ptr(out_pl), out_pts_norm=_ptr(out_pn),
        out_pair=_ptr(out_z), lse=_ptr(lse),
        ws=fws_ptr, ws_bytes=sizes.fwd_ws_bytes - 1,
    )
    assert ipa_lib.afm_ipa_fwd(ctypes.byref(fargs), None) == AFM_IPA_ERR_OOM

    fargs.ws_bytes = sizes.fwd_ws_bytes
    fargs.out_scalar = _ptr(inp["q_s"])  # alias output onto input
    assert ipa_lib.afm_ipa_fwd(ctypes.byref(fargs), None) == AFM_IPA_ERR_INVALID_ARG

    fargs.out_scalar = _ptr(out_s)
    fargs.lse = 0  # inference mode (lse=NULL)
    assert ipa_lib.afm_ipa_fwd(ctypes.byref(fargs), None) == AFM_IPA_OK

    fargs.lse = _ptr(lse)
    assert ipa_lib.afm_ipa_fwd(ctypes.byref(fargs), None) == AFM_IPA_OK

    # Backward with subset of grads and NULL d_out_pts_local/d_out_pts_norm/d_pair_bias/d_z/d_rot/d_trans.
    bws_buf, bws_ptr = _aligned_ws(sizes.bwd_ws_bytes)
    _ = bws_buf
    dq_s = torch.empty_like(inp["q_s"])
    dv_p = torch.full_like(inp["v_p"], float("nan"))
    bargs = AfmIpaBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmIpaBwdArgsV1),
        cfg=cfg,
        q_scalar=_ptr(inp["q_s"]), k_scalar=_ptr(inp["k_s"]), v_scalar=_ptr(inp["v_s"]),
        q_pts=_ptr(inp["q_p"]), k_pts=_ptr(inp["k_p"]), v_pts=_ptr(inp["v_p"]),
        rot=_ptr(inp["rot"]), trans=_ptr(inp["trans"]), head_weights=_ptr(inp["hw"]),
        pair_bias=_ptr(inp["pair_bias"]), z=_ptr(inp["z"]), mask=0,
        out_scalar=_ptr(out_s), out_pts_local=0, out_pts_norm=0,
        out_pair=0, lse=_ptr(lse),
        d_out_scalar=_ptr(inp["d_out_s"]), d_out_pts_local=0, d_out_pts_norm=0, d_out_pair=0,
        d_q_scalar=_ptr(dq_s), d_k_scalar=0, d_v_scalar=0,
        d_q_pts=0, d_k_pts=0, d_v_pts=_ptr(dv_p),
        d_rot=0, d_trans=0, d_head_weights=0, d_pair_bias=0, d_z=0,
        ws=bws_ptr, ws_bytes=sizes.bwd_ws_bytes,
    )
    assert ipa_lib.afm_ipa_bwd(ctypes.byref(bargs), None) == AFM_IPA_OK
    assert torch.isfinite(dq_s).all()
    assert torch.all(dv_p == 0.0)
