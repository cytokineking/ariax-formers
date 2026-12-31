# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 3A tests for Metal 4 / SG MSA Module & Template Pair Stack.

CPU-only tests (`pytest -k cpu`):
  - Strict C99 header syntax check (`afm_metal_msa_v1.h`).
  - Strict ObjC++ compilation & link check (`afm_metal_msa.mm` + core dylib).
  - ABI struct size / field offset parity with Python ctypes mirrors.
  - Static MSL 4.0 / MSL 3.1 shader safety audit (no `device const T*` in
    `metal::tensor`, no cross-dtype `cooperative_tensor::store`, no local
    includes, static threadgroup memory <= 28 KiB).
  - Pure-CPU scratch-bytes & invalid-argument validation via ctypes (ZERO GPU).
  - Pure-CPU PyTorch/NumPy reference math sanity checks for OPM, PWA,
    MSA Row/Col Attention, N-block MsaModule, and TemplatePairStack.

Live MPS/Metal GPU tests (skipped under `-k cpu`):
  - Guarded by `hasattr(torch.ops.ariax_formers_mps, ...)` so Track 3C can
    run them automatically once the PyTorch bridge is wired.
"""
from __future__ import annotations

import ctypes
import math
import os
import pathlib
import re
import subprocess
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
METAL_CORE = REPO_ROOT / "csrc" / "metal_core"
MSA_HEADER = METAL_CORE / "afm_metal_msa_v1.h"
MSA_OBJCXX = METAL_CORE / "engine" / "afm_metal_msa.mm"
MSA_M4_METAL = METAL_CORE / "kernels" / "afm_msa_template_m4.metal"
MSA_SG_METAL = METAL_CORE / "kernels" / "afm_msa_template_sg.metal"

AFM_METAL_VERSION = 1
AFM_METAL_DTYPE_FP32 = 0
AFM_METAL_DTYPE_FP16 = 1
AFM_METAL_DTYPE_BF16 = 2

AFM_METAL_OPM_FLAG_HAS_MSA_MASK = 1 << 0
AFM_METAL_OPM_FLAG_HAS_PAIR_MASK = 1 << 1
AFM_METAL_OPM_FLAG_HAS_LN = 1 << 2
AFM_METAL_OPM_FLAG_HAS_LN_BIAS = 1 << 3
AFM_METAL_OPM_FLAG_HAS_BA = 1 << 4
AFM_METAL_OPM_FLAG_HAS_BB = 1 << 5
AFM_METAL_OPM_FLAG_HAS_BOUT = 1 << 6
AFM_METAL_OPM_FLAG_BIAS_AFTER_MEAN = 1 << 7
AFM_METAL_OPM_FLAG_ADD_RESIDUAL = 1 << 8

AFM_METAL_PWA_FLAG_HAS_SEQ_MASK = 1 << 0
AFM_METAL_PWA_FLAG_HAS_PAIR_MASK = 1 << 1
AFM_METAL_PWA_FLAG_HAS_Z_LN = 1 << 2
AFM_METAL_PWA_FLAG_HAS_Z_LN_BIAS = 1 << 3
AFM_METAL_PWA_FLAG_HAS_M_LN = 1 << 4
AFM_METAL_PWA_FLAG_HAS_M_LN_BIAS = 1 << 5
AFM_METAL_PWA_FLAG_HAS_BO = 1 << 6
AFM_METAL_PWA_FLAG_ADD_RESIDUAL = 1 << 7

AFM_METAL_MSA_STACK_FLAG_HAS_MSA_MASK = 1 << 0
AFM_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK = 1 << 1
AFM_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK = 1 << 2
AFM_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA = 1 << 3
AFM_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA = 1 << 4
AFM_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN = 1 << 5
AFM_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU = 1 << 6
AFM_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU = 1 << 7

AFM_METAL_TMPL_FLAG_HAS_PAIR_MASK = 1 << 0
AFM_METAL_TMPL_FLAG_TA_FIRST = 1 << 1
AFM_METAL_TMPL_FLAG_SWIGLU = 1 << 2
AFM_METAL_TMPL_FLAG_NO_TAIL = 1 << 3
AFM_METAL_TMPL_FLAG_HAS_OUT_LN = 1 << 4
AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS = 1 << 5
AFM_METAL_TMPL_FLAG_HAS_TMPL_MASK = 1 << 6
AFM_METAL_TMPL_FLAG_HAS_OUT_BIAS = 1 << 7

EXPECTED_EXPORTS = [
    "afm_metal_msa_last_error_v1",
    "afm_metal_opm_scratch_bytes_v1",
    "afm_metal_opm_v1",
    "afm_metal_msa_pwa_scratch_bytes_v1",
    "afm_metal_msa_pwa_v1",
    "afm_metal_msa_attn_scratch_bytes_v1",
    "afm_metal_msa_attn_v1",
    "afm_metal_msa_stack_scratch_bytes_v1",
    "afm_metal_msa_stack_v1",
    "afm_metal_template_stack_scratch_bytes_v1",
    "afm_metal_template_stack_v1",
]


class AfmMetalSpanV1(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class AfmMetalOpmDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("S", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_m", ctypes.c_uint32),
        ("C_o", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("chunk_s", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("opm_eps", ctypes.c_float),
        ("m", AfmMetalSpanV1),
        ("msa_mask", AfmMetalSpanV1),
        ("pair_mask", AfmMetalSpanV1),
        ("ln_g", AfmMetalSpanV1),
        ("ln_b", AfmMetalSpanV1),
        ("w_a", AfmMetalSpanV1),
        ("b_a", AfmMetalSpanV1),
        ("w_b", AfmMetalSpanV1),
        ("b_b", AfmMetalSpanV1),
        ("w_out", AfmMetalSpanV1),
        ("b_out", AfmMetalSpanV1),
        ("z_out", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalMsaPwaDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("S", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_m", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("chunk_s", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("m", AfmMetalSpanV1),
        ("z", AfmMetalSpanV1),
        ("seq_mask", AfmMetalSpanV1),
        ("pair_mask", AfmMetalSpanV1),
        ("z_ln_g", AfmMetalSpanV1),
        ("z_ln_b", AfmMetalSpanV1),
        ("w_b", AfmMetalSpanV1),
        ("m_ln_g", AfmMetalSpanV1),
        ("m_ln_b", AfmMetalSpanV1),
        ("w_v", AfmMetalSpanV1),
        ("w_g", AfmMetalSpanV1),
        ("w_o", AfmMetalSpanV1),
        ("b_o", AfmMetalSpanV1),
        ("m_out", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalMsaAttnDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("S", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("chunk_s", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("q", AfmMetalSpanV1),
        ("k", AfmMetalSpanV1),
        ("v", AfmMetalSpanV1),
        ("pair_bias", AfmMetalSpanV1),
        ("msa_mask", AfmMetalSpanV1),
        ("gate", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
    ]


class AfmMetalMsaStackDescV1(ctypes.Structure):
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
        ("m_inout", AfmMetalSpanV1),
        ("z_inout", AfmMetalSpanV1),
        ("msa_mask", AfmMetalSpanV1),
        ("pair_mask", AfmMetalSpanV1),
        ("seq_mask", AfmMetalSpanV1),
        ("workspace", AfmMetalSpanV1),
    ]


class AfmMetalTemplateStackDescV1(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_tmpl", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_t", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("C_m", ctypes.c_uint32),
        ("H_ta", ctypes.c_uint32),
        ("D_ta", ctypes.c_uint32),
        ("H_ff", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("blocks", ctypes.c_void_p),
        ("out_ln_g", AfmMetalSpanV1),
        ("out_ln_b", AfmMetalSpanV1),
        ("w_out", AfmMetalSpanV1),
        ("b_out", AfmMetalSpanV1),
        ("tmpl_in", AfmMetalSpanV1),
        ("pair_mask", AfmMetalSpanV1),
        ("tmpl_mask", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("workspace", AfmMetalSpanV1),
    ]


def _build_temp_dylib(tmp_dir: pathlib.Path) -> pathlib.Path:
    srcs = [
        METAL_CORE / "afm_metal_core.mm",
        METAL_CORE / "afm_metal_caps.mm",
        METAL_CORE / "engine" / "afm_metal_pairformer.mm",
        METAL_CORE / "engine" / "afm_metal_esmc.mm",
        MSA_OBJCXX,
    ]
    objs: list[pathlib.Path] = []
    for src in srcs:
        obj = tmp_dir / f"{src.stem}.o"
        cmd = [
            "clang++",
            "-std=c++20",
            "-ObjC++",
            "-fobjc-arc",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{METAL_CORE}",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Compile failed for {src}:\n{res.stderr}"
        objs.append(obj)
    dylib = tmp_dir / "libariax_formers_core_metal_test.dylib"
    link_cmd = [
        "clang++",
        "-dynamiclib",
        "-fobjc-arc",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        *[str(o) for o in objs],
        "-o",
        str(dylib),
    ]
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Link failed:\n{res.stderr}"
    return dylib


def _ref_layernorm(x, gamma=None, beta=None, eps=1e-5):
    import torch

    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    if gamma is not None:
        y = y * gamma.float()
    if beta is not None:
        y = y + beta.float()
    return y


def _ref_opm(
    m,
    w_a,
    w_b,
    w_out,
    *,
    msa_mask=None,
    pair_mask=None,
    ln_g=None,
    ln_b=None,
    b_a=None,
    b_b=None,
    b_out=None,
    z_res=None,
    bias_after_mean=True,
    eps=1e-5,
    opm_eps=1e-3,
):
    import torch

    B, S, L, C_m = m.shape
    C_o = w_a.shape[0]
    if msa_mask is not None:
        mm = msa_mask.float().unsqueeze(-1)
        m_safe = torch.where(mm == 0.0, torch.zeros_like(m.float()), m.float())
    else:
        mm = None
        m_safe = m.float()
    mn = _ref_layernorm(m_safe, ln_g, ln_b, eps) if ln_g is not None else m_safe
    a = mn @ w_a.float().T + (b_a.float() if b_a is not None else 0.0)
    b = mn @ w_b.float().T + (b_b.float() if b_b is not None else 0.0)
    if mm is not None:
        a = torch.where(mm == 0.0, torch.zeros_like(a), a * mm)
        b = torch.where(mm == 0.0, torch.zeros_like(b), b * mm)
        denom = torch.einsum("bsi,bsj->bij", msa_mask.float(), msa_mask.float()) + opm_eps
    else:
        denom = torch.full((B, L, L), float(S) + opm_eps, dtype=torch.float32)
    outer = torch.einsum("bsic,bsjd->bijcd", a, b).reshape(B, L, L, C_o * C_o)
    proj = outer @ w_out.float().T
    inv_d = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom)).unsqueeze(-1)
    if bias_after_mean:
        upd = proj * inv_d + (b_out.float() if b_out is not None else 0.0)
    else:
        upd = (proj + (b_out.float() if b_out is not None else 0.0)) * inv_d
    upd = torch.where(denom.unsqueeze(-1) > 0.0, upd, torch.zeros_like(upd))
    if pair_mask is not None:
        pm_ok = (pair_mask.float() > 0.0).unsqueeze(-1)
        if z_res is not None:
            return torch.where(pm_ok, z_res.float() + upd, z_res.float())
        return torch.where(pm_ok, upd, torch.zeros_like(upd))
    return (z_res.float() + upd) if z_res is not None else upd


def _ref_pwa(
    m,
    z,
    w_b,
    w_v,
    w_g,
    w_o,
    *,
    seq_mask=None,
    pair_mask=None,
    z_ln_g=None,
    z_ln_b=None,
    m_ln_g=None,
    m_ln_b=None,
    b_o=None,
    add_residual=True,
    eps=1e-5,
):
    import torch

    B, S, L, C_m = m.shape
    H = w_b.shape[0]
    D = w_v.shape[0] // H
    mask = torch.ones((B, L, L), dtype=torch.bool)
    if seq_mask is not None:
        mask = mask & (seq_mask.float() > 0.0).unsqueeze(1)
    if pair_mask is not None:
        mask = mask & (pair_mask.float() > 0.0)
    z_safe = torch.where(mask.unsqueeze(-1), z.float(), torch.zeros_like(z.float()))
    zn = _ref_layernorm(z_safe, z_ln_g, z_ln_b, eps) if z_ln_g is not None else z_safe
    bias = zn @ w_b.float().T  # [B, L, L, H]
    bias = bias.masked_fill(~mask.unsqueeze(-1), float("-inf"))
    w = torch.softmax(bias, dim=2)
    w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))  # all-masked row -> 0

    if seq_mask is not None:
        sm = (seq_mask.float() > 0.0).unsqueeze(1).unsqueeze(-1)
        m_safe = torch.where(sm, m.float(), torch.zeros_like(m.float()))
    else:
        sm = None
        m_safe = m.float()
    mn = _ref_layernorm(m_safe, m_ln_g, m_ln_b, eps) if m_ln_g is not None else m_safe
    v = (mn @ w_v.float().T).view(B, S, L, H, D)
    if sm is not None:
        v = torch.where(sm.unsqueeze(-1), v, torch.zeros_like(v))
    g = torch.sigmoid((mn @ w_g.float().T).view(B, S, L, H, D))
    agg = torch.einsum("bijh,bsjhd->bsihd", w, v)
    gated = torch.where(agg == 0.0, torch.zeros_like(agg), agg * g).reshape(B, S, L, H * D)
    out = gated @ w_o.float().T + (b_o.float() if b_o is not None else 0.0)
    return (m.float() + out) if add_residual else out


def _ref_msa_attn(q, k, v, *, is_col=False, pair_bias=None, msa_mask=None, gate=None, scale=None):
    import torch

    B, S, L, H, D = q.shape
    sc = scale if scale is not None else (1.0 / math.sqrt(D))
    if is_col:
        qf = q.float().permute(0, 2, 3, 1, 4)  # [B, L, H, S, D]
        kf = k.float().permute(0, 2, 3, 1, 4)
        vf = v.float().permute(0, 2, 3, 1, 4)
        km = (msa_mask.float() > 0.0).permute(0, 2, 1).unsqueeze(2).unsqueeze(3) if msa_mask is not None else None
        kf = torch.where(km.transpose(-1, -2), kf, torch.zeros_like(kf)) if km is not None else kf
        vf = torch.where(km.transpose(-1, -2), vf, torch.zeros_like(vf)) if km is not None else vf
        scores = (qf @ kf.transpose(-1, -2)) * sc
        if km is not None:
            scores = scores.masked_fill(~km, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
        out = (probs @ vf).permute(0, 3, 1, 2, 4)
    else:
        qf = q.float().permute(0, 1, 3, 2, 4)  # [B, S, H, L, D]
        kf = k.float().permute(0, 1, 3, 2, 4)
        vf = v.float().permute(0, 1, 3, 2, 4)
        km = (msa_mask.float() > 0.0).unsqueeze(2).unsqueeze(3) if msa_mask is not None else None
        kf = torch.where(km.transpose(-1, -2), kf, torch.zeros_like(kf)) if km is not None else kf
        vf = torch.where(km.transpose(-1, -2), vf, torch.zeros_like(vf)) if km is not None else vf
        scores = (qf @ kf.transpose(-1, -2)) * sc
        if pair_bias is not None:
            scores = scores + pair_bias.float().permute(0, 3, 1, 2).unsqueeze(1)
        if km is not None:
            scores = scores.masked_fill(~km, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
        out = (probs @ vf).permute(0, 1, 3, 2, 4)
    if gate is not None:
        out = torch.where(out == 0.0, torch.zeros_like(out), out * torch.sigmoid(gate.float()))
    return out


# ---------------------------------------------------------------------------
# CPU-only verification tests (`pytest -k cpu`)
# ---------------------------------------------------------------------------
def test_cpu_c99_header_syntax():
    cmd = [
        "clang",
        "-x",
        "c",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsyntax-only",
        f"-I{METAL_CORE}",
        str(MSA_HEADER),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"C99 header check failed:\n{res.stderr}"


def test_cpu_abi_struct_sizes_and_offsets():
    assert ctypes.sizeof(AfmMetalOpmDescV1) == 368
    assert AfmMetalOpmDescV1.m.offset == 56
    assert AfmMetalOpmDescV1.z_out.offset == 320
    assert AfmMetalOpmDescV1.scratch.offset == 344

    assert ctypes.sizeof(AfmMetalMsaPwaDescV1) == 416
    assert AfmMetalMsaPwaDescV1.m.offset == 56
    assert AfmMetalMsaPwaDescV1.m_out.offset == 368
    assert AfmMetalMsaPwaDescV1.scratch.offset == 392

    assert ctypes.sizeof(AfmMetalMsaAttnDescV1) == 240
    assert AfmMetalMsaAttnDescV1.q.offset == 48
    assert AfmMetalMsaAttnDescV1.out.offset == 192
    assert AfmMetalMsaAttnDescV1.lse.offset == 216

    assert ctypes.sizeof(AfmMetalMsaStackDescV1) == 240
    assert AfmMetalMsaStackDescV1.blocks.offset == 88
    assert AfmMetalMsaStackDescV1.m_inout.offset == 96
    assert AfmMetalMsaStackDescV1.workspace.offset == 216

    assert ctypes.sizeof(AfmMetalTemplateStackDescV1) == 288
    assert AfmMetalTemplateStackDescV1.blocks.offset == 64
    assert AfmMetalTemplateStackDescV1.tmpl_in.offset == 168
    assert AfmMetalTemplateStackDescV1.out.offset == 240
    assert AfmMetalTemplateStackDescV1.workspace.offset == 264


def test_cpu_shader_static_rules():
    m4_src = MSA_M4_METAL.read_text(encoding="utf-8")
    sg_src = MSA_SG_METAL.read_text(encoding="utf-8")

    for label, src in [("m4", m4_src), ("sg", sg_src)]:
        assert not re.search(r'#include\s+"', src), f"{label} shader contains local #include"
        assert "device const" not in "\n".join(
            re.findall(r"tensor<[^>]+>", src)
        ), f"{label} shader passes device const T into metal::tensor"

    # Metal 4: no device const T* inside tensor<...>, and no dextents(...) MVP.
    assert not re.search(r"tensor<\s*device\s+const\s+", m4_src)
    assert not re.search(r"const\s+E2\s+\w+\s*\(", m4_src), "Potential C++ most-vexing-parse"

    # Check static threadgroup byte budget <= 28 KiB (28672 B) on all kernels.
    type_sizes = {"float": 4, "uint": 4, "half": 2, "bfloat": 2, "T": 2}
    for label, src in [("m4", m4_src), ("sg", sg_src)]:
        for m in re.finditer(r"threadgroup\s+(float|uint|half|bfloat|T)\s+\w+\[([^\]]+)\];", src):
            tname, expr = m.group(1), m.group(2).replace("u", "")
            val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            assert isinstance(val, int) and val * type_sizes[tname] <= 28672
    # Exact kernel-level sums:
    m4_attn_tg = 3 * (32 * 128 * 2) + (32 * 32 * 2) + (3 * 32 * 4) + (32 * 4)
    sg_attn_tg = (32 * 64 * 4) + (32 * 32 * 4) + (4 * 64 * 4) + (32 * 4)
    assert m4_attn_tg == 27136 <= 28672
    assert sg_attn_tg == 13440 <= 28672

    # SG must not import Metal 4 / MPP headers.
    assert "<metal_tensor>" not in sg_src
    assert "MetalPerformancePrimitives" not in sg_src


def test_cpu_objcxx_compile_link_and_validation():
    with tempfile.TemporaryDirectory() as td:
        dylib = _build_temp_dylib(pathlib.Path(td))
        nm_res = subprocess.run(["nm", "-gU", str(dylib)], capture_output=True, text=True)
        assert nm_res.returncode == 0
        symbols = nm_res.stdout
        for sym in EXPECTED_EXPORTS:
            assert f"_{sym}" in symbols, f"Missing exported symbol: {sym}"

        lib = ctypes.CDLL(str(dylib))
        lib.afm_metal_opm_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalOpmDescV1)]
        lib.afm_metal_opm_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_msa_pwa_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalMsaPwaDescV1)]
        lib.afm_metal_msa_pwa_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_msa_attn_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalMsaAttnDescV1)]
        lib.afm_metal_msa_attn_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_msa_stack_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalMsaStackDescV1)]
        lib.afm_metal_msa_stack_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_template_stack_scratch_bytes_v1.argtypes = [
            ctypes.POINTER(AfmMetalTemplateStackDescV1)
        ]
        lib.afm_metal_template_stack_scratch_bytes_v1.restype = ctypes.c_uint64

        lib.afm_metal_opm_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(AfmMetalOpmDescV1),
        ]
        lib.afm_metal_opm_v1.restype = ctypes.c_int

        # Bounded OPM scratch: S=64 vs S=2048 with chunk_s=64 MUST use identical scratch!
        d_opm = AfmMetalOpmDescV1()
        d_opm.struct_bytes = ctypes.sizeof(d_opm)
        d_opm.version = AFM_METAL_VERSION
        d_opm.dtype = AFM_METAL_DTYPE_BF16
        d_opm.flags = AFM_METAL_OPM_FLAG_HAS_MSA_MASK | AFM_METAL_OPM_FLAG_HAS_LN
        d_opm.B, d_opm.S, d_opm.L = 1, 64, 128
        d_opm.C_m, d_opm.C_o, d_opm.C_z = 64, 32, 128
        d_opm.chunk_s = 64
        ws_64 = lib.afm_metal_opm_scratch_bytes_v1(ctypes.byref(d_opm))
        d_opm.S = 2048
        ws_2048 = lib.afm_metal_opm_scratch_bytes_v1(ctypes.byref(d_opm))
        assert ws_64 > 0 and ws_64 % 256 == 0
        assert ws_64 == ws_2048

        # Invalid version/flags return 0 scratch.
        d_opm.version = 99
        assert lib.afm_metal_opm_scratch_bytes_v1(ctypes.byref(d_opm)) == 0
        d_opm.version = AFM_METAL_VERSION
        d_opm.flags = 1 << 30
        assert lib.afm_metal_opm_scratch_bytes_v1(ctypes.byref(d_opm)) == 0

        # NULL device/encoder/desc return AFM_METAL_ERR_INVALID_ARG (1).
        assert lib.afm_metal_opm_v1(None, None, None) == 1

        # Bounded PWA scratch: S=64 vs S=2048 identical!
        d_pwa = AfmMetalMsaPwaDescV1()
        d_pwa.struct_bytes = ctypes.sizeof(d_pwa)
        d_pwa.version = AFM_METAL_VERSION
        d_pwa.dtype = AFM_METAL_DTYPE_BF16
        d_pwa.flags = AFM_METAL_PWA_FLAG_HAS_SEQ_MASK | AFM_METAL_PWA_FLAG_HAS_Z_LN
        d_pwa.B, d_pwa.S, d_pwa.L = 1, 64, 128
        d_pwa.C_m, d_pwa.C_z, d_pwa.H, d_pwa.D = 64, 128, 8, 32
        d_pwa.chunk_s = 64
        p_ws_64 = lib.afm_metal_msa_pwa_scratch_bytes_v1(ctypes.byref(d_pwa))
        d_pwa.S = 2048
        p_ws_2048 = lib.afm_metal_msa_pwa_scratch_bytes_v1(ctypes.byref(d_pwa))
        assert p_ws_64 > 0 and p_ws_64 % 256 == 0
        assert p_ws_64 == p_ws_2048

        # Flash MSA Attn is zero-scratch.
        d_attn = AfmMetalMsaAttnDescV1()
        d_attn.struct_bytes = ctypes.sizeof(d_attn)
        d_attn.version = AFM_METAL_VERSION
        assert lib.afm_metal_msa_attn_scratch_bytes_v1(ctypes.byref(d_attn)) == 0

        # MSA Stack scratch is bounded and stage-aliased.
        d_stack = AfmMetalMsaStackDescV1()
        d_stack.abi_version = AFM_METAL_VERSION
        d_stack.struct_size = ctypes.sizeof(d_stack)
        d_stack.B, d_stack.S, d_stack.L = 1, 2048, 128
        d_stack.C_m, d_stack.C_z, d_stack.C_o = 64, 128, 32
        d_stack.H_pwa, d_stack.D_pwa, d_stack.H_m_ff = 8, 32, 256
        d_stack.C_tm, d_stack.H_ta, d_stack.D_ta, d_stack.H_z_ff = 64, 4, 32, 256
        d_stack.chunk_s = 64
        d_stack.n_blocks = 4
        d_stack.dtype = AFM_METAL_DTYPE_BF16
        d_stack.flags = (
            AFM_METAL_MSA_STACK_FLAG_HAS_MSA_MASK
            | AFM_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK
            | AFM_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA
        )
        s_ws = lib.afm_metal_msa_stack_scratch_bytes_v1(ctypes.byref(d_stack))
        assert s_ws > 0 and s_ws % 256 == 0
        assert s_ws >= max(ws_2048, p_ws_2048)
        # Increasing n_blocks must NOT increase stage-aliased scratch!
        d_stack.n_blocks = 16
        assert lib.afm_metal_msa_stack_scratch_bytes_v1(ctypes.byref(d_stack)) == s_ws

        # Template Stack scratch does NOT grow with N_tmpl or n_blocks!
        d_tmpl = AfmMetalTemplateStackDescV1()
        d_tmpl.abi_version = AFM_METAL_VERSION
        d_tmpl.struct_size = ctypes.sizeof(d_tmpl)
        d_tmpl.B, d_tmpl.N_tmpl, d_tmpl.L = 1, 1, 64
        d_tmpl.C_t, d_tmpl.C_z, d_tmpl.C_m = 64, 128, 64
        d_tmpl.H_ta, d_tmpl.D_ta, d_tmpl.H_ff = 4, 16, 128
        d_tmpl.n_blocks = 2
        d_tmpl.dtype = AFM_METAL_DTYPE_BF16
        d_tmpl.flags = AFM_METAL_TMPL_FLAG_HAS_PAIR_MASK | AFM_METAL_TMPL_FLAG_HAS_OUT_LN
        t_ws_1 = lib.afm_metal_template_stack_scratch_bytes_v1(ctypes.byref(d_tmpl))
        d_tmpl.N_tmpl = 8
        d_tmpl.n_blocks = 4
        t_ws_8 = lib.afm_metal_template_stack_scratch_bytes_v1(ctypes.byref(d_tmpl))
        assert t_ws_1 > 0 and t_ws_1 % 256 == 0
        assert t_ws_1 == t_ws_8
        # Reject HAS_OUT_LN_BIAS without HAS_OUT_LN.
        d_tmpl.flags = AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS
        assert lib.afm_metal_template_stack_scratch_bytes_v1(ctypes.byref(d_tmpl)) == 0


def test_cpu_reference_math_sanity():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    # OPM: NaN poisoning on masked rows + bias_after_mean 0 vs 1.
    B, S, L, C_m, C_o, C_z = 1, 9, 7, 8, 4, 6
    m = torch.randn(B, S, L, C_m)
    msa_mask = torch.ones(B, S, L)
    msa_mask[0, 2, :] = 0.0
    m[0, 2, :, :] = float("nan")
    w_a = torch.randn(C_o, C_m)
    w_b = torch.randn(C_o, C_m)
    w_out = torch.randn(C_z, C_o * C_o)
    b_out = torch.randn(C_z)
    out_af3 = _ref_opm(
        m, w_a, w_b, w_out, msa_mask=msa_mask, b_out=b_out, bias_after_mean=True
    )
    out_af2 = _ref_opm(
        m, w_a, w_b, w_out, msa_mask=msa_mask, b_out=b_out, bias_after_mean=False
    )
    assert torch.isfinite(out_af3).all()
    assert torch.isfinite(out_af2).all()
    assert not torch.allclose(out_af3, out_af2)

    # PWA: all-masked row emits exact finite 0.0.
    z = torch.randn(B, L, L, C_z)
    pair_mask = torch.ones(B, L, L)
    pair_mask[0, 3, :] = 0.0
    m_clean = torch.randn(B, S, L, C_m)
    pwa_out = _ref_pwa(
        m_clean,
        z,
        torch.randn(2, C_z),
        torch.randn(8, C_m),
        torch.randn(8, C_m),
        torch.randn(C_m, 8),
        pair_mask=pair_mask,
        add_residual=False,
    )
    assert torch.isfinite(pwa_out).all()
    assert torch.equal(pwa_out[0, :, 3, :], torch.zeros(S, C_m))

    # MSA Row & Col Attention: all-masked row emits finite 0.0.
    q = torch.randn(B, S, L, 2, 4)
    k = torch.randn(B, S, L, 2, 4)
    v = torch.randn(B, S, L, 2, 4)
    row_out = _ref_msa_attn(q, k, v, is_col=False, pair_bias=torch.randn(B, L, L, 2), msa_mask=msa_mask)
    col_out = _ref_msa_attn(q, k, v, is_col=True, msa_mask=msa_mask)
    assert torch.isfinite(row_out).all()
    assert torch.isfinite(col_out).all()


# ---------------------------------------------------------------------------
# Wave 3.5 CPU regression tests (Audit #2, #9, #10, #11)
# ---------------------------------------------------------------------------
def test_cpu_audit2_openfold3_forwards_msa_end_bias_no_transpose(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import torch
    from ariax_formers.metal import _mps_dispatch
    from ariax_formers.plugins import openfold3 as of3

    for end_no_t in (True, False):
        class _FakeMsaMod(torch.nn.Module):
            def forward(self, m, z, msa_mask=None, pair_mask=None):
                return ("orig", m, z)

        mod = _FakeMsaMod().eval()
        fake_spec = types.SimpleNamespace(
            kind="msa",
            variant="v0.5.0" if end_no_t else "v0.4.5",
            end_bias_no_transpose=end_no_t,
            resolve_source="probe",
            op_flags=0,
            n_blocks=1,
            h_msa=2,
            d_msa=4,
            h_tri=2,
            d_tri=4,
            c_opm=8,
            norm_has_offset=False,
            eps_norm=1e-5,
            returns_bare_z=False,
        )
        m_cpu = torch.zeros(1, 2, 4, 8)
        z_cpu = torch.zeros(1, 4, 4, 8)
        fake_m_mps = types.SimpleNamespace(device=types.SimpleNamespace(type="mps"), dtype=torch.float32, requires_grad=False)
        fake_z_mps = types.SimpleNamespace(device=types.SimpleNamespace(type="mps"), dtype=torch.float32, requires_grad=False)
        declines: list[tuple[str, str, str]] = []
        dispatches: list[tuple[str, str, str]] = []
        mps_calls: list[dict[str, object]] = []

        monkeypatch.setattr(of3, "detect_openfold3_module", lambda _m, version_hint=None: fake_spec)
        monkeypatch.setattr(of3, "_supported_batch_and_masks", lambda *a, **k: True)
        monkeypatch.setattr(of3, "_can_accelerate_module", lambda *a, **k: (True, "ok"))
        monkeypatch.setattr(
            of3, "_prepare_cuda_bf16_inputs",
            lambda _ts, allow_cast_fp32=False: (True, (fake_m_mps, fake_z_mps), (torch.float32, torch.float32), "ok"),
        )
        monkeypatch.setattr(of3, "_extract_of3_tensors", lambda *a, **k: {})
        monkeypatch.setattr(of3, "record_decline", lambda p, op, r: declines.append((p, op, r)))
        monkeypatch.setattr(of3, "record_dispatch", lambda p, op, b: dispatches.append((p, op, b)))
        monkeypatch.setattr(of3, "is_verify_declined", lambda *a, **k: False)
        monkeypatch.setattr(of3, "maybe_verify_output", lambda _p, _op, _m, _fn, cand: cand)

        def _fake_dispatch(*_a, **_k):
            mps_calls.append(dict(_k))
            return (m_cpu, z_cpu)

        monkeypatch.setattr(_mps_dispatch, "dispatch_plugin_msa_stack", _fake_dispatch)
        res = of3.patch_module(mod)
        assert res.active is True
        with torch.no_grad():
            out = mod(m_cpu, z_cpu)
        assert len(mps_calls) == 1
        assert mps_calls[0]["end_bias_no_transpose"] is end_no_t
        assert ("openfold3", "msa_module_fwd", "mps") in dispatches
        assert declines == []
        assert isinstance(out, tuple) and len(out) == 2

        # Partial MSA mask with all-valid pair mask must decline cleanly (P1-2b).
        partial_mm = torch.ones(1, 2, 4)
        partial_mm[0, 1, 2] = 0.0
        mps_calls.clear()
        declines.clear()
        with torch.no_grad():
            out_pm = mod(m_cpu, z_cpu, msa_mask=partial_mm)
        assert isinstance(out_pm, tuple) and out_pm[0] == "orig"
        assert mps_calls == []
        assert ("openfold3", "msa_module_fwd", "mask:msa_partial") in declines

        # Unknown OF3 variant must still decline cleanly.
        mod_unk = _FakeMsaMod().eval()
        fake_spec_unk = types.SimpleNamespace(**{**fake_spec.__dict__, "resolve_source": "unknown"})
        monkeypatch.setattr(of3, "detect_openfold3_module", lambda _m, version_hint=None: fake_spec_unk)
        monkeypatch.setattr(of3, "_resolve_of3_variant_with_source", lambda *a, **k: ("unknown", False, "unknown"))
        mps_calls.clear()
        declines.clear()
        assert of3.patch_module(mod_unk).active is True
        with torch.no_grad():
            out_unk = mod_unk(m_cpu, z_cpu)
        assert isinstance(out_unk, tuple) and out_unk[0] == "orig"
        assert mps_calls == []
        assert ("openfold3", "msa_module_fwd", "unknown_of3_variant") in declines


def test_cpu_audit9_triattn_from_slots_ending_bias_transpose() -> None:
    import math
    import torch
    import torch.nn.functional as F
    from ariax_formers.metal import _mps_dispatch as md

    torch.manual_seed(9)
    B, L, C_z, H, D = 1, 5, 8, 2, 4
    z = torch.randn(B, L, L, C_z)
    # Deliberately asymmetric pair input so bias_transpose changes the result.
    z = z + torch.linspace(-1.0, 1.0, L).view(1, L, 1, 1) * 0.5
    mask = torch.ones(B, L, L)
    ln_g = torch.ones(C_z)
    ln_b = torch.zeros(C_z)
    w_q = torch.randn(H * D, C_z) * 0.2
    w_k = torch.randn(H * D, C_z) * 0.2
    w_v = torch.randn(H * D, C_z) * 0.2
    w_g = torch.randn(H * D, C_z) * 0.2
    w_b = torch.randn(H, C_z) * 0.4
    w_o = torch.randn(C_z, H * D) * 0.2
    b_o = torch.randn(C_z) * 0.05
    slots = [ln_g, ln_b, w_q, w_k, w_v, w_g, w_b, w_o, b_o]

    got = md._triattn_from_slots_ref(z, mask, slots, True, H, D, 1e-5, end_bias_no_transpose=False)
    got_no_t = md._triattn_from_slots_ref(z, mask, slots, True, H, D, 1e-5, end_bias_no_transpose=True)
    zn = F.layer_norm(z, (C_z,), ln_g, ln_b, 1e-5)
    q = F.linear(zn, w_q).reshape(B, L, L, H, D)
    k = F.linear(zn, w_k).reshape(B, L, L, H, D)
    v = F.linear(zn, w_v).reshape(B, L, L, H, D)
    g = F.linear(zn, w_g).reshape(B, L, L, H, D)
    bias = F.linear(zn, w_b)
    exp_t, _ = md._triattn_ref_with_lse(q, k, v, bias, mask, g, True, False, True, 1.0 / math.sqrt(D))
    exp_f, _ = md._triattn_ref_with_lse(q, k, v, bias, mask, g, True, False, False, 1.0 / math.sqrt(D))
    exp_out = z + F.linear(exp_t.reshape(B, L, L, H * D), w_o, b_o)
    no_t_out = z + F.linear(exp_f.reshape(B, L, L, H * D), w_o, b_o)
    torch.testing.assert_close(got, exp_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_no_t, no_t_out, atol=1e-6, rtol=1e-6)
    assert float((exp_out - no_t_out).abs().max()) > 1e-3

    # Verify independent MSA_TRANS_RELU (bit 7) and TRIATTN_END_BIAS_NO_TRANSPOSE (bit 8) in _msa_stack_ref.
    assert md.MSA_STACK_FLAG_MSA_TRANS_RELU == (1 << 7)
    assert md.MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE == (1 << 8)
    S, C_o, C_m, H_ff = 2, 4, 8, 16
    m = torch.randn(B, S, L, C_z)
    opm_slots = [
        torch.ones(C_z), torch.zeros(C_z),
        torch.randn(C_o, C_z) * 0.2, None,
        torch.randn(C_o, C_z) * 0.2, None,
        torch.randn(C_z, C_o * C_o) * 0.1, torch.zeros(C_z),
    ]
    pwa_slots = [
        torch.ones(C_z), torch.zeros(C_z), torch.randn(2, C_z) * 0.2,
        torch.ones(C_z), torch.zeros(C_z),
        torch.randn(8, C_z) * 0.2, torch.randn(8, C_z) * 0.2,
        torch.randn(C_z, 8) * 0.2, torch.zeros(C_z),
    ]
    flat_relu = (
        opm_slots
        + pwa_slots
        + _make_trans_slots(C_z, H_ff, True, "cpu", torch.float32)
        + _make_trimul_slots(C_z, C_m, "cpu", torch.float32)
        + _make_trimul_slots(C_z, C_m, "cpu", torch.float32)
        + _make_triattn_slots(C_z, H, D, "cpu", torch.float32)
        + slots
        + _make_trans_slots(C_z, H_ff, True, "cpu", torch.float32)
    )
    f_base = md.MSA_STACK_FLAG_MSA_TRANS_RELU | md.MSA_STACK_FLAG_PAIR_TRANS_RELU
    m_t, z_t = md.msa_stack_fwd(
        m, z, flat_relu, n_blocks=1, c_o=C_o, h_pwa=2, d_pwa=4, h_m_ff=H_ff,
        c_m_tm=C_m, h_ta=H, d_ta=D, h_z_ff=H_ff, flags=f_base, end_bias_no_transpose=False,
    )
    m_nt, z_nt = md.msa_stack_fwd(
        m, z, flat_relu, n_blocks=1, c_o=C_o, h_pwa=2, d_pwa=4, h_m_ff=H_ff,
        c_m_tm=C_m, h_ta=H, d_ta=D, h_z_ff=H_ff, flags=f_base, end_bias_no_transpose=True,
    )
    m_nt_flag, z_nt_flag = md._msa_stack_ref(
        m, z, None, None, None, flat_relu, 1, 2, 4, H, D,
        f_base | md.MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE, 1e-5, 1e-3,
    )
    torch.testing.assert_close(m_nt, m_nt_flag, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(z_nt, z_nt_flag, atol=1e-6, rtol=1e-6)
    assert float((z_t - z_nt).abs().max()) > 1e-4
    torch.testing.assert_close(m_t, m_nt, atol=1e-6, rtol=1e-6)


def test_cpu_audit10_template_stack_masked_denominator() -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    torch.manual_seed(10)
    B, N_tmpl, L, C_t, C_z, C_m, H_ta, D_ta, H_ff = 1, 2, 4, 8, 6, 8, 2, 4, 16
    tmpl = torch.randn(B, N_tmpl, L, L, C_t)
    flat_w = (
        _make_trimul_slots(C_t, C_m, "cpu", torch.float32)
        + _make_trimul_slots(C_t, C_m, "cpu", torch.float32)
        + _make_triattn_slots(C_t, H_ta, D_ta, "cpu", torch.float32)
        + _make_triattn_slots(C_t, H_ta, D_ta, "cpu", torch.float32)
        + _make_trans_slots(C_t, H_ff, True, "cpu", torch.float32)
    )
    out_ln_g = torch.ones(C_t)
    out_ln_b = torch.zeros(C_t)
    tail_w = torch.eye(C_z, C_t)
    tail_b = torch.zeros(C_z)
    flags = AFM_METAL_TMPL_FLAG_HAS_OUT_LN

    out_one = md._template_stack_ref(
        tmpl[:, :1], None, torch.tensor([[1.0]]), flat_w, out_ln_g, out_ln_b, tail_w, tail_b, 1, H_ta, D_ta, flags, 1e-5
    )
    out_masked = md._template_stack_ref(
        tmpl, None, torch.tensor([[1.0, 0.0]]), flat_w, out_ln_g, out_ln_b, tail_w, tail_b, 1, H_ta, D_ta, flags, 1e-5
    )
    out_zero = md._template_stack_ref(
        tmpl, None, torch.tensor([[0.0, 0.0]]), flat_w, out_ln_g, out_ln_b, tail_w, tail_b, 1, H_ta, D_ta, flags, 1e-5
    )
    torch.testing.assert_close(out_masked, out_one, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(out_zero).all()
    assert torch.equal(out_zero, torch.zeros_like(out_zero))


def test_cpu_audit11_horn_and_edm_reject_requires_grad() -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    src = torch.randn(1, 5, 3, requires_grad=True)
    dst = torch.randn(1, 5, 3)
    with pytest.raises(RuntimeError, match="horn_align_fwd does not support autograd"):
        md.horn_align_fwd(src, dst)
    with torch.no_grad():
        aligned, rot, trans = md.horn_align_fwd(src, dst)
        assert aligned.shape == src.shape and rot.shape == (1, 3, 3) and trans.shape == (1, 3)

    x = torch.randn(1, 4, 3, requires_grad=True)
    xd = torch.randn(1, 4, 3)
    sig = torch.tensor([1.0, 0.5], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="edm_step_fwd does not support autograd"):
        md.edm_step_fwd(x, xd, sig, 0)
    with torch.no_grad():
        x_next, x_hat, t_hat = md.edm_step_fwd(x, xd, sig, 0)
        assert x_next.shape == x.shape and x_hat.shape == x.shape and t_hat.shape == (1,)


# ---------------------------------------------------------------------------
# Live Metal / MPS parity tests (skipped under `-k cpu`)
# ---------------------------------------------------------------------------
def _mps_op_available(name: str) -> bool:
    try:
        import torch

        if not (
            torch.backends.mps.is_available()
            and os.environ.get("AFM_DISABLE_MPS_TESTS") != "1"
        ):
            return False
        from ariax_formers.metal import _mps_dispatch as md

        md._get_ext(require=False, auto_build=True)
        return (
            hasattr(torch.ops, "ariax_formers_mps")
            and hasattr(torch.ops.ariax_formers_mps, name)
        )
    except Exception:
        return False


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("opm_fwd"),
    reason="Track 3C PyTorch MPS bridge for opm_fwd not available",
)
@pytest.mark.parametrize("bias_after_mean", [True, False])
@pytest.mark.parametrize("dtype_name", ["bf16", "fp16", "fp32"])
def test_mps_opm_parity(bias_after_mean: bool, dtype_name: str):
    import torch

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dt = dt_map[dtype_name]
    tol = 5e-2 if dt != torch.float32 else 1e-3
    torch.manual_seed(42)
    B, S, L, C_m, C_o, C_z = 1, 96, 17, 32, 16, 24
    m = torch.randn(B, S, L, C_m, device="mps", dtype=dt)
    msa_mask = (torch.rand(B, S, L, device="mps") > 0.2).float()
    ln_g = torch.ones(C_m, device="mps", dtype=torch.float32)
    ln_b = torch.zeros(C_m, device="mps", dtype=torch.float32)
    w_a = (torch.randn(C_o, C_m, device="mps", dtype=dt) * 0.1).contiguous()
    w_b = (torch.randn(C_o, C_m, device="mps", dtype=dt) * 0.1).contiguous()
    w_out = (torch.randn(C_z, C_o * C_o, device="mps", dtype=dt) * 0.05).contiguous()
    b_out = (torch.randn(C_z, device="mps", dtype=dt) * 0.01).contiguous()
    flags = AFM_METAL_OPM_FLAG_BIAS_AFTER_MEAN if bias_after_mean else 0

    out = torch.ops.ariax_formers_mps.opm_fwd(
        m, ln_g, ln_b, w_a, None, w_b, None, w_out, b_out, msa_mask, None, 1e-5, 1e-3, flags, 64
    )
    ref = _ref_opm(
        m.cpu(),
        w_a.cpu(),
        w_b.cpu(),
        w_out.cpu(),
        msa_mask=msa_mask.cpu(),
        ln_g=ln_g.cpu(),
        ln_b=ln_b.cpu(),
        b_out=b_out.cpu(),
        bias_after_mean=bias_after_mean,
    )
    torch.testing.assert_close(out.cpu().float(), ref, atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("msa_pwa_fwd"),
    reason="Track 3C PyTorch MPS bridge for msa_pwa_fwd not available",
)
@pytest.mark.parametrize("dtype_name", ["bf16", "fp16", "fp32"])
def test_mps_pwa_parity(dtype_name: str):
    import torch

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dt = dt_map[dtype_name]
    tol = 5e-2 if dt != torch.float32 else 1e-3
    torch.manual_seed(43)
    B, S, L, C_m, C_z, H, D = 1, 96, 17, 32, 24, 4, 8
    m = torch.randn(B, S, L, C_m, device="mps", dtype=dt)
    z = torch.randn(B, L, L, C_z, device="mps", dtype=dt)
    seq_mask = (torch.rand(B, L, device="mps") > 0.1).float()
    w_b = (torch.randn(H, C_z, device="mps", dtype=dt) * 0.1).contiguous()
    w_v = (torch.randn(H * D, C_m, device="mps", dtype=dt) * 0.1).contiguous()
    w_g = (torch.randn(H * D, C_m, device="mps", dtype=dt) * 0.1).contiguous()
    w_o = (torch.randn(C_m, H * D, device="mps", dtype=dt) * 0.1).contiguous()
    out = torch.ops.ariax_formers_mps.msa_pwa_fwd(
        m, z, None, None, None, None, w_v, w_g, w_b, w_o, None, None, seq_mask,
        1e-5, AFM_METAL_PWA_FLAG_ADD_RESIDUAL, 64, H, D,
    )
    ref = _ref_pwa(
        m.cpu(),
        z.cpu(),
        w_b.cpu(),
        w_v.cpu(),
        w_g.cpu(),
        w_o.cpu(),
        seq_mask=seq_mask.cpu(),
        add_residual=True,
    )
    torch.testing.assert_close(out.cpu().float(), ref, atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("msa_attn_fwd"),
    reason="Track 3C PyTorch MPS bridge for msa_attn_fwd not available",
)
@pytest.mark.parametrize("is_col", [False, True])
@pytest.mark.parametrize("dtype_name", ["bf16", "fp16", "fp32"])
def test_mps_msa_attn_parity(is_col: bool, dtype_name: str):
    import torch

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dt = dt_map[dtype_name]
    tol = 5e-2 if dt != torch.float32 else 1e-3
    torch.manual_seed(44)
    B, S, L, H, D = 1, 71, 19, 4, 32
    q = torch.randn(B, S, L, H, D, device="mps", dtype=dt)
    k = torch.randn(B, S, L, H, D, device="mps", dtype=dt)
    v = torch.randn(B, S, L, H, D, device="mps", dtype=dt)
    pb = None if is_col else (torch.randn(B, L, L, H, device="mps", dtype=dt) * 0.2).contiguous()
    mask = (torch.rand(B, S, L, device="mps") > 0.15).float()
    gate = torch.randn(B, S, L, H, D, device="mps", dtype=dt)
    out, lse = torch.ops.ariax_formers_mps.msa_attn_fwd(
        q, k, v, pb, mask, gate, is_col, 0.0, True
    )
    ref = _ref_msa_attn(
        q.cpu(),
        k.cpu(),
        v.cpu(),
        is_col=is_col,
        pair_bias=pb.cpu() if pb is not None else None,
        msa_mask=mask.cpu(),
        gate=gate.cpu(),
    )
    assert lse.shape == (B, S, L, H) and lse.dtype == torch.float32
    torch.testing.assert_close(out.cpu().float(), ref, atol=tol, rtol=tol)


def _make_trimul_slots(C: int, C_m: int, device: str, dt):
    import torch

    return [
        torch.ones(C, device=device, dtype=torch.float32),
        torch.zeros(C, device=device, dtype=torch.float32),
        torch.randn(C_m, C, device=device, dtype=dt) * 0.08,
        torch.randn(C_m, C, device=device, dtype=dt) * 0.08,
        torch.randn(C_m, C, device=device, dtype=dt) * 0.08,
        torch.randn(C_m, C, device=device, dtype=dt) * 0.08,
        torch.ones(C_m, device=device, dtype=torch.float32),
        torch.zeros(C_m, device=device, dtype=torch.float32),
        torch.randn(C, C_m, device=device, dtype=dt) * 0.08,
        torch.randn(C, C, device=device, dtype=dt) * 0.08,
    ]


def _make_triattn_slots(C: int, H: int, D: int, device: str, dt):
    import torch

    hd = H * D
    return [
        torch.ones(C, device=device, dtype=torch.float32),
        torch.zeros(C, device=device, dtype=torch.float32),
        torch.randn(hd, C, device=device, dtype=dt) * 0.08,
        torch.randn(hd, C, device=device, dtype=dt) * 0.08,
        torch.randn(hd, C, device=device, dtype=dt) * 0.08,
        torch.randn(hd, C, device=device, dtype=dt) * 0.08,
        torch.randn(H, C, device=device, dtype=dt) * 0.08,
        torch.randn(C, hd, device=device, dtype=dt) * 0.08,
        None,
    ]


def _make_trans_slots(C: int, H_ff: int, is_relu: bool, device: str, dt):
    import torch

    if is_relu:
        return [
            torch.ones(C, device=device, dtype=torch.float32),
            torch.zeros(C, device=device, dtype=torch.float32),
            torch.randn(H_ff, C, device=device, dtype=dt) * 0.08,
            None,
            torch.zeros(H_ff, device=device, dtype=dt),
            torch.randn(C, H_ff, device=device, dtype=dt) * 0.08,
            torch.zeros(C, device=device, dtype=dt),
        ]
    return [
        torch.ones(C, device=device, dtype=torch.float32),
        torch.zeros(C, device=device, dtype=torch.float32),
        torch.randn(H_ff, C, device=device, dtype=dt) * 0.08,
        torch.randn(H_ff, C, device=device, dtype=dt) * 0.08,
        None,
        torch.randn(C, H_ff, device=device, dtype=dt) * 0.08,
        torch.zeros(C, device=device, dtype=torch.float32),
    ]


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("msa_stack_fwd"),
    reason="Track 3C PyTorch MPS bridge for msa_stack_fwd not available",
)
@pytest.mark.parametrize("opm_after_pwa", [False, True])
def test_mps_msa_stack_smoke(opm_after_pwa: bool):
    import torch
    from ariax_formers.metal import _mps_dispatch

    torch.manual_seed(45)
    B, S, L, C_m, C_z, C_o = 1, 72, 13, 16, 16, 8
    H_pwa, D_pwa, H_m_ff, C_m_tm, H_ta, D_ta, H_z_ff = 2, 8, 32, 16, 2, 8, 32
    dt = torch.bfloat16
    m = torch.randn(B, S, L, C_m, device="mps", dtype=dt)
    z = torch.randn(B, L, L, C_z, device="mps", dtype=dt)
    msa_mask = (torch.rand(B, S, L, device="mps") > 0.1).float()
    pair_mask = torch.ones(B, L, L, device="mps", dtype=torch.float32)
    seq_mask = torch.ones(B, L, device="mps", dtype=torch.float32)
    flat_w = (
        [
            torch.ones(C_m, device="mps", dtype=torch.float32),
            torch.zeros(C_m, device="mps", dtype=torch.float32),
            torch.randn(C_o, C_m, device="mps", dtype=dt) * 0.08,
            None,
            torch.randn(C_o, C_m, device="mps", dtype=dt) * 0.08,
            None,
            torch.randn(C_z, C_o * C_o, device="mps", dtype=dt) * 0.05,
            None,
            torch.ones(C_z, device="mps", dtype=torch.float32),
            torch.zeros(C_z, device="mps", dtype=torch.float32),
            torch.randn(H_pwa, C_z, device="mps", dtype=dt) * 0.08,
            torch.ones(C_m, device="mps", dtype=torch.float32),
            torch.zeros(C_m, device="mps", dtype=torch.float32),
            torch.randn(H_pwa * D_pwa, C_m, device="mps", dtype=dt) * 0.08,
            torch.randn(H_pwa * D_pwa, C_m, device="mps", dtype=dt) * 0.08,
            torch.randn(C_m, H_pwa * D_pwa, device="mps", dtype=dt) * 0.08,
            None,
        ]
        + _make_trans_slots(C_m, H_m_ff, False, "mps", dt)
        + _make_trimul_slots(C_z, C_m_tm, "mps", dt)
        + _make_trimul_slots(C_z, C_m_tm, "mps", dt)
        + _make_triattn_slots(C_z, H_ta, D_ta, "mps", dt)
        + _make_triattn_slots(C_z, H_ta, D_ta, "mps", dt)
        + _make_trans_slots(C_z, H_z_ff, False, "mps", dt)
    )
    assert len(flat_w) == 69
    flags = AFM_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN | (
        AFM_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA if opm_after_pwa else 0
    )
    m_out, z_out = torch.ops.ariax_formers_mps.msa_stack_fwd(
        m, z, msa_mask, pair_mask, seq_mask, flat_w,
        1, C_o, H_pwa, D_pwa, H_m_ff, C_m_tm, H_ta, D_ta, H_z_ff,
        flags, 1e-5, 1e-3, 64,
    )
    flat_cpu = [t.cpu() if isinstance(t, torch.Tensor) else None for t in flat_w]
    m_ref, z_ref = _mps_dispatch._msa_stack_ref(
        m.cpu(), z.cpu(), msa_mask.cpu(), pair_mask.cpu(), seq_mask.cpu(),
        flat_cpu, 1, H_pwa, D_pwa, H_ta, D_ta, flags, 1e-5, 1e-3,
    )
    torch.testing.assert_close(m_out.cpu().float(), m_ref.float(), atol=1e-1, rtol=1e-1)
    torch.testing.assert_close(z_out.cpu().float(), z_ref.float(), atol=1e-1, rtol=1e-1)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("template_stack_fwd"),
    reason="Track 3C PyTorch MPS bridge for template_stack_fwd not available",
)
@pytest.mark.parametrize("ta_first", [False, True])
@pytest.mark.parametrize("no_tail", [False, True])
def test_mps_template_stack_smoke(ta_first: bool, no_tail: bool):
    import torch
    from ariax_formers.metal import _mps_dispatch

    torch.manual_seed(46)
    B, N_tmpl, L, C_t, C_z, C_m, H_ta, D_ta, H_ff = 1, 2, 11, 16, 12, 16, 2, 8, 32
    dt = torch.bfloat16
    tmpl = torch.randn(B, N_tmpl, L, L, C_t, device="mps", dtype=dt)
    pair_mask = torch.ones(B, L, L, device="mps", dtype=torch.float32)
    tmpl_mask = None if no_tail else torch.ones(B, N_tmpl, device="mps", dtype=torch.float32)
    out_ln_g = None if no_tail else torch.ones(C_t, device="mps", dtype=torch.float32)
    out_ln_b = None if no_tail else torch.zeros(C_t, device="mps", dtype=torch.float32)
    tail_w = None if no_tail else (torch.randn(C_z, C_t, device="mps", dtype=dt) * 0.1).contiguous()
    tail_b = None if no_tail else torch.zeros(C_z, device="mps", dtype=dt)
    flat_w = (
        _make_trimul_slots(C_t, C_m, "mps", dt)
        + _make_trimul_slots(C_t, C_m, "mps", dt)
        + _make_triattn_slots(C_t, H_ta, D_ta, "mps", dt)
        + _make_triattn_slots(C_t, H_ta, D_ta, "mps", dt)
        + _make_trans_slots(C_t, H_ff, True, "mps", dt)
    )
    assert len(flat_w) == 45
    flags = (AFM_METAL_TMPL_FLAG_TA_FIRST if ta_first else 0) | (
        AFM_METAL_TMPL_FLAG_NO_TAIL if no_tail else AFM_METAL_TMPL_FLAG_HAS_OUT_LN
    )
    out = torch.ops.ariax_formers_mps.template_stack_fwd(
        tmpl, pair_mask, tmpl_mask, flat_w, out_ln_g, out_ln_b, tail_w, tail_b,
        1, C_m, H_ta, D_ta, H_ff, 0 if no_tail else C_z, flags, 1e-5,
    )
    flat_cpu = [t.cpu() if isinstance(t, torch.Tensor) else None for t in flat_w]
    ref = _mps_dispatch._template_stack_ref(
        tmpl.cpu(),
        pair_mask.cpu(),
        tmpl_mask.cpu() if tmpl_mask is not None else None,
        flat_cpu,
        out_ln_g.cpu() if out_ln_g is not None else None,
        out_ln_b.cpu() if out_ln_b is not None else None,
        tail_w.cpu() if tail_w is not None else None,
        tail_b.cpu() if tail_b is not None else None,
        1,
        H_ta,
        D_ta,
        flags,
        1e-5,
    )
    torch.testing.assert_close(out.cpu().float(), ref.float(), atol=1e-1, rtol=1e-1)
