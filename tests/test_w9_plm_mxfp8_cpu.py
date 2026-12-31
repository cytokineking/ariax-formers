# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification for W9-E PLM (ESM2-3B / ESMC-600M) Native cuBLASLt MXFP8 dgrad
and Production BF16 F+B epilogue vectorization/fusion:
  1. 128x4 UE8M0 SfAtom scale-swizzle offset bijection & size helper (C++20 probe).
  2. Single-pass dY E4M3+UE8M0 quantization round-trip & dX = dY @ W parity vs FP64
     (both single-quant prepacked W^T and double-quant zero-extra-VRAM fallback).
  3. BF16 fused LN-bwd+delta, QK-LN+RoPE vec fwd/bwd, attn-delta uint4, SwiGLU/GELU
     2D-grid, and fused entry/exit copy kernels parity vs FP64 reference.
  4. Zero extra VRAM when AFM_PLM_NATIVE_MXFP8_BWD is unset, default-BF16/fallback
     invariants, T1_RESIDENT copy-elimination contract, and license/lazy-import hygiene.
  5. C++20 -Wall -Wextra -Werror 5-arch x 2-compiler syntax check (nocuda + Linux-like
     mock cuBLASLt for both CUDA 12.8+ VEC32_UE8M0 enabled and CUDA 12.4 fallback).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
ESMC_API_H = REPO_ROOT / "csrc" / "core" / "abi" / "afm_esmc_api.h"
ESMC_ENGINE_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.hpp"
ESMC_ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.cpp"
ESMC_CUH = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer.cuh"
ESMC_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer_tu.cu"


def _extract_fn(src: str, marker: str) -> str:
    idx = src.index(marker)
    brace = src.index("{", idx)
    depth = 0
    for pos in range(brace, len(src)):
        if src[pos] == "{":
            depth += 1
        elif src[pos] == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unclosed braces for {marker}")


def _strip_comments(text: str) -> str:
    text = re.sub(r"//.*", "", text)
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _sf_128x4_offset_py(r: int, c: int, c_blocks_pad4: int) -> int:
    return (
        ((r >> 7) * (c_blocks_pad4 >> 2) + (c >> 2)) * 512
        + ((r & 127) & 31) * 16
        + ((r & 127) >> 5) * 4
        + (c & 3)
    )


def _quant_mxfp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    assert cols % 32 == 0
    xb = x.double().view(rows, cols // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    need = amax * (1.0 / 448.0)
    exp = torch.ceil(torch.log2(need.clamp(min=1e-38)))
    e_u8 = torch.where(
        amax > 1e-30, (exp + 127.0).clamp(1.0, 254.0), torch.full_like(exp, 127.0)
    ).to(torch.uint8)
    scale = torch.pow(2.0, e_u8.double() - 127.0)
    inv_s = torch.where(amax > 1e-30, 1.0 / scale, torch.zeros_like(scale))
    q = (xb * inv_s).clamp(-448.0, 448.0).float().to(torch.float8_e4m3fn).view(rows, cols)
    return q, e_u8.squeeze(-1)


def _pack_swz_128x4(sf_lin: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    rows, c_blk = sf_lin.shape
    r_pad = (rows + 127) & ~127
    c_pad4 = (c_blk + 3) & ~3
    out = torch.full((r_pad * c_pad4,), 127, dtype=torch.uint8)
    for r in range(rows):
        row_vals = sf_lin[r]
        for c in range(c_blk):
            out[_sf_128x4_offset_py(r, c, c_pad4)] = row_vals[c]
    return out, r_pad, c_pad4


def _unpack_swz_128x4(sf_swz: torch.Tensor, rows: int, c_blk: int, c_pad4: int) -> torch.Tensor:
    out = torch.empty((rows, c_blk), dtype=torch.uint8)
    for r in range(rows):
        for c in range(c_blk):
            out[r, c] = sf_swz[_sf_128x4_offset_py(r, c, c_pad4)]
    return out


# ---------------------------------------------------------------------------
# 1. W^T UE8M0 128x4 scale-swizzle layout bijection & C++20 probe
# ---------------------------------------------------------------------------


def test_mxfp8_128x4_swizzle_bijection_and_cpp_parity(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    cu = ESMC_CU.read_text(encoding="utf-8")
    cuh = ESMC_CUH.read_text(encoding="utf-8")
    off_fn = _extract_fn(cu, "uint64_t esmc_sf_128x4_offset(").replace(
        "__device__ __forceinline__ ", "inline "
    )
    size_fn = _extract_fn(cuh, "constexpr uint64_t esmc_mxfp8_sf_128x4_bytes(")

    probe = tmp_path / "swz_probe.cpp"
    probe.write_text(
        f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

{off_fn}
{size_fn}

static uint64_t ref_offset(uint32_t r, uint32_t c, uint32_t c_pad4) {{
  return (static_cast<uint64_t>(r / 128u) * (c_pad4 / 4u) + (c / 4u)) * 512ULL +
         static_cast<uint64_t>(r % 32u) * 16ULL +
         static_cast<uint64_t>((r % 128u) / 32u) * 4ULL +
         static_cast<uint64_t>(c % 4u);
}}

static void check_shape(uint32_t rows, uint32_t cols) {{
  const uint32_t r_pad = (rows + 127u) & ~127u;
  const uint32_t c_blk = (cols + 31u) >> 5;
  const uint32_t c_pad4 = (c_blk + 3u) & ~3u;
  const uint64_t total = esmc_mxfp8_sf_128x4_bytes(rows, cols);
  assert(total == static_cast<uint64_t>(r_pad) * c_pad4);
  std::vector<uint8_t> seen(total, 0);
  for (uint32_t r = 0; r < r_pad; ++r) {{
    for (uint32_t c = 0; c < c_pad4; ++c) {{
      const uint64_t o = esmc_sf_128x4_offset(r, c, c_pad4);
      assert(o == ref_offset(r, c, c_pad4));
      assert(o < total);
      assert(seen[o] == 0);
      seen[o] = 1;
    }}
  }}
  for (uint8_t v : seen) assert(v == 1);
}}

int main() {{
  // ESM2-3B / ESMC-600M aligned + unaligned tail shapes.
  check_shape(2560, 2560);
  check_shape(384, 2560);
  check_shape(128, 128);
  check_shape(130, 160);
  check_shape(65, 96);
  check_shape(1, 32);
  // Check exact large-shape corner offset matching ESM2-3B w_12/w_3.
  assert(esmc_mxfp8_sf_128x4_bytes(2560, 10240) == 819200ULL);
  assert(esmc_mxfp8_sf_128x4_bytes(10240, 2560) == 819200ULL);
  assert(esmc_mxfp8_sf_128x4_bytes(2560, 7680) == 614400ULL);
  assert(esmc_mxfp8_sf_128x4_bytes(2560, 2560) == 204800ULL);
  assert(esmc_sf_128x4_offset(2559, 319, 320) == ref_offset(2559, 319, 320));
  std::printf("SWZ_OK\\n");
  return 0;
}}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "swz_probe"
    comp = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(probe), "-o", str(exe)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "SWZ_OK" in run.stdout


# ---------------------------------------------------------------------------
# 2. dY E4M3+UE8M0 round-trip & dX = dY @ W parity vs FP64 (single & double quant)
# ---------------------------------------------------------------------------


def test_mxfp8_quant_encoder_roundtrip_cpp(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    cu = ESMC_CU.read_text(encoding="utf-8")
    snippets = "\n".join(
        _extract_fn(cu, marker).replace("__device__ __forceinline__ ", "inline ")
        for marker in (
            "float e4m3fn_to_f32(uint8_t b)",
            "uint8_t f32_to_e4m3fn(float x)",
            "uint32_t pack_e4m3x4_bits(",
            "uint8_t amax_to_ue8m0(float amax, float& inv_s)",
            "float ue8m0_to_f32(uint8_t e)",
        )
    )
    probe = tmp_path / "mx_enc_probe.cpp"
    probe.write_text(
        f"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

using std::isfinite;
using std::max;
using std::min;
constexpr float kInv448 = 1.0f / 448.0f;
inline float __uint_as_float(uint32_t u) {{ float f; std::memcpy(&f, &u, 4); return f; }}
inline uint32_t __float_as_uint(float f) {{ uint32_t u; std::memcpy(&u, &f, 4); return u; }}
{snippets}

int main() {{
  // Zero & non-finite safety.
  float inv_s = 123.0f;
  assert(amax_to_ue8m0(0.0f, inv_s) == 127u && inv_s == 0.0f);
  assert(amax_to_ue8m0(std::numeric_limits<float>::quiet_NaN(), inv_s) == 127u && inv_s == 0.0f);
  assert(amax_to_ue8m0(std::numeric_limits<float>::infinity(), inv_s) == 127u && inv_s == 0.0f);
  assert(f32_to_e4m3fn(std::numeric_limits<float>::quiet_NaN()) == 0u);
  assert(f32_to_e4m3fn(std::numeric_limits<float>::infinity()) == 0u);
  // Every finite E4M3FN code round-trips cleanly.
  for (uint32_t b = 0; b < 256u; ++b) {{
    if ((b & 0x7Fu) == 0x7Fu) continue;
    float v = e4m3fn_to_f32(static_cast<uint8_t>(b));
    uint8_t enc = f32_to_e4m3fn(v);
    float v2 = e4m3fn_to_f32(enc);
    assert(v == v2);
  }}
  // pack_e4m3x4_bits byte ordering.
  uint32_t pk = pack_e4m3x4_bits(1.0f, -2.0f, 0.5f, 448.0f);
  assert(e4m3fn_to_f32(pk & 0xFFu) == 1.0f);
  assert(e4m3fn_to_f32((pk >> 8) & 0xFFu) == -2.0f);
  assert(e4m3fn_to_f32((pk >> 16) & 0xFFu) == 0.5f);
  assert(e4m3fn_to_f32((pk >> 24) & 0xFFu) == 448.0f);
  // Large-exponent block scaling round-trip.
  float xs[32];
  float am = 0.0f;
  for (int i = 0; i < 32; ++i) {{ xs[i] = (i - 16) * 1.75f; am = std::max(am, std::fabs(xs[i])); }}
  uint8_t e = amax_to_ue8m0(am, inv_s);
  float sc = ue8m0_to_f32(e);
  for (int i = 0; i < 32; ++i) {{
    float q = e4m3fn_to_f32(f32_to_e4m3fn(xs[i] * inv_s)) * sc;
    assert(std::fabs(q - xs[i]) <= std::fabs(xs[i]) * 0.125f + 0.25f);
  }}
  std::printf("ENC_OK\\n");
  return 0;
}}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "mx_enc_probe"
    comp = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(probe), "-o", str(exe)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "ENC_OK" in run.stdout


@pytest.mark.parametrize("shape", [(128, 128, 128), (128, 256, 384), (160, 192, 128)])
@pytest.mark.parametrize("outlier_scale", [1.0, 12.0])
def test_mxfp8_dgrad_swizzled_parity_vs_fp64(
    shape: tuple[int, int, int], outlier_scale: float
) -> None:
    torch.manual_seed(900 + shape[0] + int(outlier_scale))
    m, k_out, n_red = shape
    dy = torch.randn((m, n_red), dtype=torch.bfloat16)
    w = torch.randn((n_red, k_out), dtype=torch.bfloat16) * 0.15
    if outlier_scale > 1.0:
        dy[::17, ::23] *= outlier_scale
        w[::19, ::13] *= outlier_scale

    dx_fp64 = dy.double() @ w.double()

    # Quantize dY along N_red and swizzle scales in 128x4 SfAtom layout.
    dy_q, dy_e_lin = _quant_mxfp8_rows(dy)
    dy_e_swz, _, n_pad4 = _pack_swz_128x4(dy_e_lin)
    dy_e_rt = _unpack_swz_128x4(dy_e_swz, m, n_red // 32, n_pad4)
    assert torch.equal(dy_e_lin, dy_e_rt)
    dy_deq = (
        dy_q.double().view(m, n_red // 32, 32)
        * torch.pow(2.0, dy_e_rt.double() - 127.0).unsqueeze(-1)
    ).view(m, n_red)

    # Path A: Prepacked single-quant W^T (from raw BF16 W[N, K] transposed -> [K, N]).
    wt_q, wt_e_lin = _quant_mxfp8_rows(w.T.contiguous())
    wt_e_swz, _, wt_n_pad4 = _pack_swz_128x4(wt_e_lin)
    wt_e_rt = _unpack_swz_128x4(wt_e_swz, k_out, n_red // 32, wt_n_pad4)
    assert torch.equal(wt_e_lin, wt_e_rt)
    wt_deq = (
        wt_q.double().view(k_out, n_red // 32, 32)
        * torch.pow(2.0, wt_e_rt.double() - 127.0).unsqueeze(-1)
    ).view(k_out, n_red)
    dx_single = (dy_deq @ wt_deq.T).to(torch.bfloat16)
    cos_single = _cos(dx_single, dx_fp64)
    assert torch.isfinite(dx_single).all()
    assert cos_single >= 0.994, f"single-quant cos={cos_single:.6f}"

    # Path B: Zero-extra-VRAM double-quant fallback (W[N, K] quantized along K, then re-quantized along N).
    wk_q, wk_e = _quant_mxfp8_rows(w)
    wk_deq = (
        wk_q.double().view(n_red, k_out // 32, 32)
        * torch.pow(2.0, wk_e.double() - 127.0).unsqueeze(-1)
    ).view(n_red, k_out)
    wt2_q, wt2_e_lin = _quant_mxfp8_rows(wk_deq.T.contiguous())
    wt2_e_swz, _, _ = _pack_swz_128x4(wt2_e_lin)
    wt2_e_rt = _unpack_swz_128x4(wt2_e_swz, k_out, n_red // 32, wt_n_pad4)
    wt2_deq = (
        wt2_q.double().view(k_out, n_red // 32, 32)
        * torch.pow(2.0, wt2_e_rt.double() - 127.0).unsqueeze(-1)
    ).view(k_out, n_red)
    dx_double = (dy_deq @ wt2_deq.T).to(torch.bfloat16)
    cos_double = _cos(dx_double, dx_fp64)
    assert torch.isfinite(dx_double).all()
    assert cos_double >= 0.990, f"double-quant cos={cos_double:.6f}"


# ---------------------------------------------------------------------------
# 3. BF16 fused LN-bwd+delta, QK-LN+RoPE vec, attn-delta, SwiGLU/GELU parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dc_offset", [0.0, 1024.0])
def test_bf16_fused_ln_bwd_and_delta_parity_vs_fp64(dc_offset: float) -> None:
    torch.manual_seed(42 + int(dc_offset))
    m, d = 16, 1152
    eps = 1e-5
    inv_res_scale = 1.0 / math.sqrt(30.0 / 36.0)
    x = torch.randn((m, d), dtype=torch.float32) + dc_offset
    ln_w = torch.randn((d,), dtype=torch.float32) * 0.5 + 1.0
    dy_bf16 = torch.randn((m, d), dtype=torch.bfloat16)
    dx_res_init = torch.randn((m, d), dtype=torch.float32)

    # FP64 autograd ground truth.
    x64 = x.double().requires_grad_(True)
    y64 = F.layer_norm(x64, (d,), weight=ln_w.double(), bias=None, eps=eps)
    (y64 * dy_bf16.double()).sum().backward()
    dx_res_ref = dx_res_init.double() + x64.grad
    delta_ref = (dx_res_ref * inv_res_scale).to(torch.bfloat16)

    # T0_COMPACT centered FP32 kernel math + fused delta.
    inv_d = 1.0 / float(d)
    mean = x.sum(dim=-1, keepdim=True) * inv_d
    var = ((x - mean) ** 2).sum(dim=-1, keepdim=True) * inv_d
    rstd = torch.rsqrt(var + eps)
    xh = (x - mean) * rstd
    g = dy_bf16.float() * ln_w
    c1 = g.sum(dim=-1, keepdim=True) * inv_d
    c2 = (g * xh).sum(dim=-1, keepdim=True) * inv_d
    dx_res_t0 = dx_res_init + rstd * (g - c1 - xh * c2)
    delta_t0 = (dx_res_t0 * inv_res_scale).to(torch.bfloat16)

    assert _cos(dx_res_t0, dx_res_ref) >= 0.999999
    assert _cos(delta_t0, delta_ref) >= 0.9999

    # T1_RESIDENT from saved BF16 xh + exact FP32 rstd + fused delta/dx_in.
    xh_bf16 = xh.to(torch.bfloat16)
    g1 = dy_bf16.float() * ln_w
    c1_t1 = g1.sum(dim=-1, keepdim=True) * inv_d
    c2_t1 = (g1 * xh_bf16.float()).sum(dim=-1, keepdim=True) * inv_d
    dx_res_t1 = dx_res_init + rstd * (g1 - c1_t1 - xh_bf16.float() * c2_t1)
    dx_in_bf16 = dx_res_t1.to(torch.bfloat16)
    assert _cos(dx_res_t1, dx_res_ref) >= 0.9999
    assert _cos(dx_in_bf16, dx_res_ref.to(torch.bfloat16)) >= 0.9999


@pytest.mark.parametrize("n_heads,has_bias", [(15, False), (18, False), (40, True)])
def test_qkln_rope_vec_and_attn_delta_and_act_bwd_vs_fp64(
    n_heads: int, has_bias: bool
) -> None:
    torch.manual_seed(77 + n_heads + int(has_bias))
    b, l, h, hd = 2, 19, n_heads, 64
    d = h * hd
    eps = 1e-5
    inv_log = math.log(10000.0) / 64.0
    inv_freq = torch.exp(-torch.arange(0, 32, dtype=torch.float64) * 2.0 * inv_log)
    pos = torch.arange(0, l, dtype=torch.float64).unsqueeze(1)
    cos_t = torch.cos(pos * inv_freq)
    sin_t = torch.sin(pos * inv_freq)

    qkv = torch.randn((b * l, 3 * d), dtype=torch.bfloat16)
    b_qkv = torch.randn((3 * d,), dtype=torch.float32) * 0.1 if has_bias else None
    q_ln_w = torch.randn((d,), dtype=torch.float32) * 0.2 + 1.0
    k_ln_w = torch.randn((d,), dtype=torch.float32) * 0.2 + 1.0
    dq_out = torch.randn((b, h, l, hd), dtype=torch.bfloat16)
    dk_out = torch.randn((b, h, l, hd), dtype=torch.bfloat16)

    qkv64 = qkv.double().requires_grad_(True)
    qq = qkv64[:, :d] + (b_qkv[:d].double() if b_qkv is not None else 0.0)
    kk = qkv64[:, d : 2 * d] + (b_qkv[d : 2 * d].double() if b_qkv is not None else 0.0)
    qn = F.layer_norm(qq, (d,), weight=q_ln_w.double(), eps=eps).view(b, l, h, 2, 32).transpose(1, 2)
    kn = F.layer_norm(kk, (d,), weight=k_ln_w.double(), eps=eps).view(b, l, h, 2, 32).transpose(1, 2)
    cv = cos_t.view(1, 1, l, 32)
    sv = sin_t.view(1, 1, l, 32)
    rq = torch.cat([qn[..., 0, :] * cv - qn[..., 1, :] * sv, qn[..., 1, :] * cv + qn[..., 0, :] * sv], dim=-1)
    rk = torch.cat([kn[..., 0, :] * cv - kn[..., 1, :] * sv, kn[..., 1, :] * cv + kn[..., 0, :] * sv], dim=-1)
    ((rq * dq_out.double()).sum() + (rk * dk_out.double()).sum()).backward()
    dq_ref = qkv64.grad[:, :d]
    dk_ref = qkv64.grad[:, d : 2 * d]

    # Mirror our vectorized FP32 centered-variance QK-LN + RoPE bwd kernel.
    qq_f = qkv[:, :d].float() + (b_qkv[:d] if b_qkv is not None else 0.0)
    kk_f = qkv[:, d : 2 * d].float() + (b_qkv[d : 2 * d] if b_qkv is not None else 0.0)
    mq = qq_f.mean(dim=-1, keepdim=True)
    rq_std = torch.rsqrt(((qq_f - mq) ** 2).mean(dim=-1, keepdim=True) + eps)
    mk = kk_f.mean(dim=-1, keepdim=True)
    rk_std = torch.rsqrt(((kk_f - mk) ** 2).mean(dim=-1, keepdim=True) + eps)
    dqp = torch.cat(
        [
            dq_out.float()[..., :32] * cv.float() + dq_out.float()[..., 32:] * sv.float(),
            dq_out.float()[..., 32:] * cv.float() - dq_out.float()[..., :32] * sv.float(),
        ],
        dim=-1,
    ).transpose(1, 2).reshape(b * l, d)
    dkp = torch.cat(
        [
            dk_out.float()[..., :32] * cv.float() + dk_out.float()[..., 32:] * sv.float(),
            dk_out.float()[..., 32:] * cv.float() - dk_out.float()[..., :32] * sv.float(),
        ],
        dim=-1,
    ).transpose(1, 2).reshape(b * l, d)
    qxh = (qq_f - mq) * rq_std
    kxh = (kk_f - mk) * rk_std
    qg = dqp * q_ln_w
    kg = dkp * k_ln_w
    dq_got = rq_std * (qg - qg.mean(dim=-1, keepdim=True) - qxh * (qg * qxh).mean(dim=-1, keepdim=True))
    dk_got = rk_std * (kg - kg.mean(dim=-1, keepdim=True) - kxh * (kg * kxh).mean(dim=-1, keepdim=True))
    assert _cos(dq_got, dq_ref) >= 0.99999
    assert _cos(dk_got, dk_ref) >= 0.99999

    # attn_bwd_delta uint4 8-lane reduction parity (BLD layout).
    o_bhl = torch.randn((b, h, l, hd), dtype=torch.bfloat16)
    do_bld = torch.randn((b, l, h * hd), dtype=torch.bfloat16)
    delta_ref = (o_bhl.double() * do_bld.double().view(b, l, h, hd).transpose(1, 2)).sum(dim=-1)
    # Emulate 8 lanes x 8 BF16 elements reduction.
    o_8x8 = o_bhl.float().view(b * h * l, 8, 8)
    do_8x8 = do_bld.float().view(b, l, h, hd).transpose(1, 2).reshape(b * h * l, 8, 8)
    lane_acc = (o_8x8 * do_8x8).sum(dim=-1)
    delta_got = lane_acc.sum(dim=-1).view(b, h, l)
    assert _cos(delta_got, delta_ref) >= 0.999999

    # SwiGLU & exact erf GELU backward parity vs FP64 autograd.
    ff = 256
    ab = torch.randn((b * l, 2 * ff), dtype=torch.bfloat16)
    dh = torch.randn((b * l, ff), dtype=torch.bfloat16)
    bu = torch.randn((2 * ff,), dtype=torch.float32) * 0.1 if has_bias else None

    ab64 = (ab.double() + (bu.double() if bu is not None else 0.0)).detach().requires_grad_(True)
    a64, b64 = ab64.chunk(2, dim=-1)
    (F.silu(a64) * b64 * dh.double()).sum().backward()
    a_f, b_f = (ab.float() + (bu if bu is not None else 0.0)).chunk(2, dim=-1)
    s_f = torch.sigmoid(a_f)
    da_f = dh.float() * b_f * (s_f * (1.0 + a_f * (1.0 - s_f)))
    db_f = dh.float() * (a_f * s_f)
    assert _cos(torch.cat([da_f, db_f], dim=-1), ab64.grad) >= 0.999999

    gx = torch.randn((b * l, ff), dtype=torch.bfloat16)
    gb = torch.randn((ff,), dtype=torch.float32) * 0.1 if has_bias else None
    gx64 = (gx.double() + (gb.double() if gb is not None else 0.0)).detach().requires_grad_(True)
    (F.gelu(gx64, approximate="none") * dh.double()).sum().backward()
    u_f = gx.float() + (gb if gb is not None else 0.0)
    cdf = 0.5 * (1.0 + torch.erf(u_f * (1.0 / math.sqrt(2.0))))
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * u_f * u_f)
    dg_f = dh.float() * (cdf + u_f * pdf)
    assert _cos(dg_f, gx64.grad) >= 0.999999


# ---------------------------------------------------------------------------
# 4. Zero VRAM overhead when unset, T1 copy fusion, hygiene & lazy import
# ---------------------------------------------------------------------------


def test_zero_vram_default_opt_in_contract_and_hygiene() -> None:
    cu_raw = ESMC_CU.read_text(encoding="utf-8")
    cu_code = _strip_comments(cu_raw)
    cuh_raw = ESMC_CUH.read_text(encoding="utf-8")
    cpp_code = _strip_comments(ESMC_ENGINE_CPP.read_text(encoding="utf-8"))

    # Default OFF & zero extra VRAM (esmc_engine.cpp untouched; BF16 slab pays 0 bytes).
    assert "std::atomic<bool> g_native_mxfp8_bwd{false};" in cu_code
    assert 'ariax_formers::afm_env_eq_1("AFM_PLM_NATIVE_MXFP8_BWD")' in cu_code
    assert "g_native_mxfp8_bwd" in cu_code
    assert "esmc_set_native_mxfp8_bwd" in cuh_raw
    assert "esmc_native_mxfp8_bwd_enabled" in cuh_raw
    assert "esmc_prepack_wt_mxfp8_cuda" in cuh_raw
    assert "esmc_wt_mxfp8_layer_bytes" in cuh_raw

    # Env flag is read ONLY inside esmc_pack_layers_v2_cuda, NEVER in fwd/bwd exec paths!
    for exec_fn in ("int32_t esmc_fwd_cuda(", "int32_t esmc_bwd_cuda("):
        body = _extract_fn(cu_code, exec_fn)
        assert "afm_env" not in body, f"Env read leaked into {exec_fn}"

    # Zero forbidden calls in esmc_transformer_tu.cu (even raw text for getenv().
    for bad in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize(", "getenv("):
        assert bad not in cu_raw, f"Forbidden {bad!r} in esmc_transformer_tu.cu"
    for bad in ("w_deq", "TODO", "FIXME", "XXX", "HACK", "esmc_transpose_requant_mxfp8_kernel"):
        assert bad not in cu_code, f"Forbidden {bad!r} in esmc_transformer_tu.cu"
    assert "erff(" in cu_code

    # Zero standalone esmc_copy_f32_to_bf16_scaled_kernel launches in T1_RESIDENT bwd loop!
    bwd_body = _extract_fn(cu_code, "int32_t esmc_bwd_cuda(")
    loop_idx = bwd_body.index("for (int32_t l =")
    loop_body = bwd_body[loop_idx:]
    assert loop_body.count("esmc_copy_f32_to_bf16_scaled_kernel<<<") == 1
    assert "if (!is_t1) {\n      esmc_copy_f32_to_bf16_scaled_kernel<<<" in loop_body
    # Exit BF16 copy fused into l==0 attn_ln_bwd (write_dx = 0u).
    assert "write_dx = 0u;" in loop_body

    # Clean fallback when VEC32_UE8M0 unavailable or unaligned.
    assert "AFM_ESMC_HAS_CUBLASLT_MXFP8" in cu_code
    assert "CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0" in cu_code
    assert "(M & 127u) == 0u && (K & 127u) == 0u && (N & 127u) == 0u" in cu_code
    assert "if (lt_rc == AFM_ESMC_OK) return AFM_ESMC_OK;" in cu_code
    assert "launch_esmc_mxfp8_w8a16_gemm_nn(" in cu_code

    # License headers.
    for path in (ESMC_CUH, ESMC_CU, ESMC_ENGINE_HPP, ESMC_ENGINE_CPP, Path(__file__)):
        assert "LicenseRef-AriaxBio-SAL-1.2" in path.read_text(encoding="utf-8"), path

    # Zero eager torch import on `import ariax_formers`.
    probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; import ariax_formers; "
                "assert 'torch' not in sys.modules; "
                "print('NO_TORCH_OK')"
            ),
        ],
        capture_output=True, text=True, check=False,
        env={"PATH": "", "PYTHONPATH": str(REPO_ROOT / "python")},
    )
    assert probe.returncode == 0, probe.stderr
    assert "NO_TORCH_OK" in probe.stdout
    _ = cpp_code


# ---------------------------------------------------------------------------
# 5. C++20 -Wall -Wextra -Werror syntax check (nocuda + mock cuBLASLt 12.8/12.4)
# ---------------------------------------------------------------------------


def _write_mock_linux_cublaslt_headers(inc: Path, cublas_ver_major: int, cublas_ver_minor: int) -> None:
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "cuda_runtime.h").write_text(
        """
#pragma once
#include <cstddef>
#include <cstdint>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define __align__(x)
#define __launch_bounds__(x)
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
struct __nv_bfloat16 { uint16_t raw = 0; };
struct cudaStream_st;
using cudaStream_t = cudaStream_st*;
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
struct cudaFuncAttributes { int binaryVersion = 120; int ptxVersion = 120; };
extern dim3 threadIdx, blockIdx, gridDim;
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 12; return cudaSuccess; }
template <typename T> inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, T) { a->binaryVersion = 120; a->ptxVersion = 120; return cudaSuccess; }
inline float __bfloat162float(__nv_bfloat16) { return 0.0f; }
inline __nv_bfloat16 __float2bfloat16_rn(float) { return {}; }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; __builtin_memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f = 0; __builtin_memcpy(&f, &u, 4); return f; }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline int64_t __shfl_xor_sync(unsigned, int64_t v, int) { return v; }
inline float __shfl_sync(unsigned, float v, int) { return v; }
inline int __any_sync(unsigned, int p) { return p; }
inline void __syncthreads() {}
inline float rsqrtf(float x) { return 1.0f / x; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline uintptr_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<uintptr_t>(p); }
inline void __trap() {}
""",
        encoding="utf-8",
    )
    (inc / "cuda_bf16.h").write_text("#pragma once\n#include \"cuda_runtime.h\"\n", encoding="utf-8")
    (inc / "cublas_v2.h").write_text(
        """
#pragma once
#include "cuda_runtime.h"
struct cublasContext;
using cublasHandle_t = cublasContext*;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68 };
enum cudaDataType_t { CUDA_R_32F = 0, CUDA_R_16BF = 14, CUDA_R_8F_E4M3 = 28 };
using cudaDataType = cudaDataType_t;
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )
    (inc / "cublasLt.h").write_text(
        f"""
#pragma once
#include "cublas_v2.h"
#define CUBLAS_VER_MAJOR {cublas_ver_major}
#define CUBLAS_VER_MINOR {cublas_ver_minor}
struct cublasLtContext;
using cublasLtHandle_t = cublasLtContext*;
struct cublasLtMatmulDescOpaque_t {{ uint64_t data[1]; }};
struct cublasLtMatrixLayoutOpaque_t {{ uint64_t data[1]; }};
struct cublasLtMatmulPreferenceOpaque_t {{ uint64_t data[1]; }};
using cublasLtMatmulDesc_t = cublasLtMatmulDescOpaque_t*;
using cublasLtMatrixLayout_t = cublasLtMatrixLayoutOpaque_t*;
using cublasLtMatmulPreference_t = cublasLtMatmulPreferenceOpaque_t*;
struct cublasLtMatmulAlgo_t {{ uint64_t data[8]; }};
struct cublasLtMatmulHeuristicResult_t {{ cublasLtMatmulAlgo_t algo; size_t workspaceSize; cublasStatus_t state; float wavesCount; int reserved[4]; }};
enum cublasLtMatmulDescAttributes_t {{
  CUBLASLT_MATMUL_DESC_TRANSA = 3,
  CUBLASLT_MATMUL_DESC_TRANSB = 4,
  CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
  CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
  CUBLASLT_MATMUL_DESC_FAST_ACCUM = 23,
  CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31,
  CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32,
}};
enum cublasLtMatmulMatrixScale_t {{
  CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0,
  CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1,
  CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2,
  CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F = 3,
}};
enum cublasLtMatmulPreferenceAttributes_t {{ CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1 }};
""",
        encoding="utf-8",
    )


def test_w9_five_arch_two_compiler_and_mock_cublaslt_syntax(tmp_path: Path) -> None:
    compilers = [c for c in ("clang++", "g++-16") if shutil.which(c) is not None]
    if not compilers:
        pytest.skip("No C++ compiler available")

    # 1) Standard 5-arch x 2-compiler nocuda -Werror.
    for cxx in compilers:
        for arch in (80, 86, 89, 90, 120):
            out = tmp_path / f"tu_{cxx}_{arch}.o"
            r = subprocess.run(
                [
                    cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=0", f"-DAFM_TEST_ARCH={arch}",
                    f"-I{ESMC_API_H.parent}", "-x", "c++", "-c", str(ESMC_CU), "-o", str(out),
                ],
                capture_output=True, text=True, check=False,
            )
            assert r.returncode == 0, f"{cxx} sm_{arch} failed:\n{r.stderr}"

    # 2) Mock Linux cuBLASLt syntax check for CUDA 12.8 (VEC32_UE8M0 ON) and CUDA 12.4 (fallback OFF).
    #    Transform kernel launch chevron syntax <<<...>>> to dummy C++ calls? Skip if no nvcc;
    #    instead compile extracted CublasLtDynApi + wt registry + quant/pack host wrappers directly!
    cu = ESMC_CU.read_text(encoding="utf-8")
    lt_block = cu[cu.index("#if defined(CUBLAS_VER_MAJOR) && \\") : cu.index("#else\n\ninline int32_t esmc_cublaslt_fp8_tn(")]
    for major, minor in ((12, 8), (12, 4), (13, 0)):
        inc = tmp_path / f"mock_lt_{major}_{minor}"
        _write_mock_linux_cublaslt_headers(inc, major, minor)
        drv = tmp_path / f"lt_check_{major}_{minor}.cpp"
        drv.write_text(
            f"""
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include "cublasLt.h"
#include "afm_esmc_api.h"
using bf = __nv_bfloat16;
{lt_block}
int main() {{
  (void)esmc_cublaslt_mxfp8_tn(0, true, 128, 128, 128, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr);
  return 0;
}}
""",
            encoding="utf-8",
        )
        for cxx in compilers:
            r = subprocess.run(
                [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", f"-I{inc}", f"-I{ESMC_API_H.parent}", str(drv)],
                capture_output=True, text=True, check=False,
            )
            assert r.returncode == 0, f"{cxx} CUDA {major}.{minor} cublasLt check failed:\n{r.stderr}"


def test_mxfp8_plan_resolved_before_dgrad_prep_and_prewarmed(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    cu_raw = ESMC_CU.read_text(encoding="utf-8")
    cu_code = _strip_comments(cu_raw)

    # 1) Static ordering & prewarm site assertions.
    rnn_body = _extract_fn(cu_code, "inline int32_t run_linear_nn(")
    idx_resolve = rnn_body.index("esmc_cublaslt_mxfp8_resolve_plan(")
    idx_pack_wt = rnn_body.index("esmc_pack_wt_mxfp8_swz128x4_kernel")
    idx_quant_dy = rnn_body.index("launch_esmc_quant_bf16_to_mxfp8_vec(")
    idx_exec = rnn_body.index("esmc_cublaslt_mxfp8_exec_plan(")
    assert idx_resolve < idx_pack_wt < idx_quant_dy < idx_exec

    for site in ("int32_t esmc_pack_layers_v2_cuda(", "int32_t esmc_prepack_wt_mxfp8_cuda("):
        site_body = _extract_fn(cu_code, site)
        assert "esmc_cublaslt_prewarm_mxfp8_dgrad_shapes(" in site_body

    # 2) Behavioral probe of extracted run_linear_nn (cold capture miss vs warm hit).
    rnn_cpp = re.sub(
        r"esmc_pack_wt_mxfp8_swz128x4_kernel<<<([^,>]+)[^>]+>>>\(",
        r"mock_pack_wt(\1, ",
        rnn_body,
    )
    rnn_cpp = re.sub(
        r"esmc_quant_rowwise_e4m3_kernel<<<[^>]+>>>\(",
        "mock_noop_quant(",
        rnn_cpp,
    )
    rnn_cpp = re.sub(
        r"esmc_transpose_e4m3_kernel<<<([^,>]+)[^>]+>>>\(",
        r"mock_noop_tr(\1, ",
        rnn_cpp,
    )
    rnn_cpp = re.sub(
        r"esmc_fp8_postscale_kernel<<<([^,>]+)[^>]+>>>\(",
        r"mock_noop_ps(\1, ",
        rnn_cpp,
    )
    rnn_probe = tmp_path / "rnn_order_probe.cpp"
    rnn_probe.write_text(
        f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "afm_esmc_api.h"

struct __nv_bfloat16 {{ uint16_t raw = 0; }};
using bf = __nv_bfloat16;
struct cublasContext;
using cublasHandle_t = cublasContext*;
struct cudaStream_st;
using cudaStream_t = cudaStream_st*;
struct dim3 {{ unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {{}} }};
enum cudaError_t {{ cudaSuccess = 0 }};
struct LtMxfp8Plan {{ int id = 1; }};

static std::vector<std::string> g_trace;
static LtMxfp8Plan g_dummy_plan;
static LtMxfp8Plan* g_resolve_ret = nullptr;
static int32_t g_exec_ret = AFM_ESMC_OK;

inline cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
inline unsigned grid_rows8(uint32_t r) {{ return (r + 7u) >> 3; }}
inline unsigned grid_256(uint64_t n) {{ return static_cast<unsigned>((n + 255ULL) >> 8); }}
inline int32_t pf_rm_gemm_nn_bf16(cublasHandle_t, int, int, int, const bf*, int, const uint8_t*, int, bf*, int) {{ return AFM_ESMC_OK; }}
inline void mock_pack_wt(dim3, const uint8_t*, const uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t) {{ g_trace.push_back("pack_wt"); }}
inline void mock_noop_quant(const bf*, const float*, uint8_t*, float*, uint32_t, uint32_t, uint32_t) {{}}
inline void mock_noop_tr(dim3, const uint8_t*, uint8_t*, uint32_t, uint32_t) {{}}
inline void mock_noop_ps(unsigned, const bf*, const float*, const float*, bf*, uint32_t, uint32_t) {{}}
inline void launch_esmc_quant_bf16_to_mxfp8_vec(const bf*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, bool, cudaStream_t) {{
  g_trace.push_back("quant_dy");
}}
inline void launch_esmc_mxfp8_w8a16_gemm_nn(const bf*, const uint8_t*, const uint8_t*, bf*, uint32_t, uint32_t, uint32_t, cudaStream_t) {{
  g_trace.push_back("w8a16");
}}
inline int32_t esmc_cublaslt_fp8_tn(int, bool, uint32_t, uint32_t, uint32_t, const uint8_t*, const uint8_t*, bf*, void*, uint64_t, cudaStream_t) {{
  return AFM_ESMC_OK;
}}
inline LtMxfp8Plan* esmc_cublaslt_mxfp8_resolve_plan(
    int, bool capturing, uint32_t, uint32_t, uint32_t, const uint8_t* a_sf, const uint8_t* b_sf, bool = true) noexcept {{
  (void)capturing;
  assert(a_sf != nullptr && b_sf != nullptr);
  g_trace.push_back("resolve_plan");
  return g_resolve_ret;
}}
inline int32_t esmc_cublaslt_mxfp8_exec_plan(
    int, LtMxfp8Plan* plan, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, bf*, void*, uint64_t, cudaStream_t) noexcept {{
  assert(plan != nullptr);
  g_trace.push_back("lt_exec");
  return g_exec_ret;
}}

{rnn_cpp}

static void run_case(LtMxfp8Plan* plan_ret, int32_t exec_ret, bool prepacked, const std::vector<std::string>& expect) {{
  g_trace.clear();
  g_resolve_ret = plan_ret;
  g_exec_ret = exec_ret;
  uint8_t dummy = 0;
  bf bdummy{{}};
  int32_t rc = run_linear_nn(
      nullptr, 0, /*capturing=*/true, AFM_ESMC_FP8_MXFP8_BLK32,
      128, 128, 128, 128, &bdummy, &dummy, &dummy, &bdummy,
      &dummy, nullptr, &dummy, &bdummy, &dummy, &dummy, nullptr, 0, nullptr,
      /*use_native_mxfp8_bwd=*/true,
      prepacked ? &dummy : nullptr, prepacked ? &dummy : nullptr);
  assert(rc == AFM_ESMC_OK);
  assert(g_trace == expect);
}}

int main() {{
  // Cold capture miss (non-prepacked & prepacked): ZERO prep launches before W8A16.
  run_case(nullptr, AFM_ESMC_OK, false, {{"resolve_plan", "w8a16"}});
  run_case(nullptr, AFM_ESMC_OK, true, {{"resolve_plan", "w8a16"}});
  // Warm capture hit (non-prepacked & prepacked): resolve precedes prep and exec.
  run_case(&g_dummy_plan, AFM_ESMC_OK, false, {{"resolve_plan", "pack_wt", "quant_dy", "lt_exec"}});
  run_case(&g_dummy_plan, AFM_ESMC_OK, true, {{"resolve_plan", "quant_dy", "lt_exec"}});
  // Exec failure falls back cleanly to W8A16.
  run_case(&g_dummy_plan, AFM_ESMC_ERR_CUDA, true, {{"resolve_plan", "quant_dy", "lt_exec", "w8a16"}});
  std::printf("RNN_ORDER_OK\\n");
  return 0;
}}
""",
        encoding="utf-8",
    )
    rnn_exe = tmp_path / "rnn_order_probe"
    comp = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{ESMC_API_H.parent}", str(rnn_probe), "-o", str(rnn_exe)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(rnn_exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "RNN_ORDER_OK" in run.stdout

    # 3) Behavioral probe of extracted CublasLtDynApi plan caching & prewarm.
    inc = tmp_path / "mock_lt_behav"
    _write_mock_linux_cublaslt_headers(inc, 12, 8)
    lt_block = cu_raw[
        cu_raw.index("#if defined(CUBLAS_VER_MAJOR) && \\") : cu_raw.index("#else\n\ninline int32_t esmc_cublaslt_fp8_tn(")
    ]
    lt_probe = tmp_path / "lt_cache_probe.cpp"
    lt_probe.write_text(
        f"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include "cublasLt.h"
#include "afm_esmc_api.h"

#define RTLD_DEFAULT nullptr
#define RTLD_LAZY 1
#define RTLD_LOCAL 0

using bf = __nv_bfloat16;
static int g_heuristic_calls = 0;
static cublasStatus_t g_heuristic_status = CUBLAS_STATUS_SUCCESS;
static int g_handle_dummy = 0;
static int g_desc_dummy = 0;
static int g_layout_dummy = 0;
static int g_pref_dummy = 0;

static cublasStatus_t mock_create(cublasLtHandle_t* h) {{ *h = reinterpret_cast<cublasLtHandle_t>(&g_handle_dummy); return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_destroy(cublasLtHandle_t) {{ return CUBLAS_STATUS_SUCCESS; }}
static size_t mock_get_version() {{ return 12080u; }}
static cublasStatus_t mock_desc_create(cublasLtMatmulDesc_t* d, cublasComputeType_t, cudaDataType_t) {{ *d = reinterpret_cast<cublasLtMatmulDesc_t>(&g_desc_dummy); return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_desc_destroy(cublasLtMatmulDesc_t) {{ return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_desc_set_attr(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) {{ return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_layout_create(cublasLtMatrixLayout_t* l, cudaDataType, uint64_t, uint64_t, int64_t) {{ *l = reinterpret_cast<cublasLtMatrixLayout_t>(&g_layout_dummy); return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_layout_destroy(cublasLtMatrixLayout_t) {{ return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_pref_create(cublasLtMatmulPreference_t* p) {{ *p = reinterpret_cast<cublasLtMatmulPreference_t>(&g_pref_dummy); return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_pref_destroy(cublasLtMatmulPreference_t) {{ return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_pref_set_attr(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) {{ return CUBLAS_STATUS_SUCCESS; }}
static cublasStatus_t mock_heuristic(
    cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
    cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int,
    cublasLtMatmulHeuristicResult_t results[], int* found) {{
  ++g_heuristic_calls;
  if (g_heuristic_status != CUBLAS_STATUS_SUCCESS) {{ *found = 0; return g_heuristic_status; }}
  results[0] = {{}};
  results[0].state = CUBLAS_STATUS_SUCCESS;
  results[0].workspaceSize = 0;
  *found = 1;
  return CUBLAS_STATUS_SUCCESS;
}}
static cublasStatus_t mock_matmul(
    cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t,
    const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t,
    void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) {{
  return CUBLAS_STATUS_SUCCESS;
}}

static void* dlopen(const char*, int) {{ return nullptr; }}
static void* dlsym(void*, const char* name) {{
  if (std::strcmp(name, "cublasLtCreate") == 0) return reinterpret_cast<void*>(&mock_create);
  if (std::strcmp(name, "cublasLtDestroy") == 0) return reinterpret_cast<void*>(&mock_destroy);
  if (std::strcmp(name, "cublasLtGetVersion") == 0) return reinterpret_cast<void*>(&mock_get_version);
  if (std::strcmp(name, "cublasLtMatmulDescCreate") == 0) return reinterpret_cast<void*>(&mock_desc_create);
  if (std::strcmp(name, "cublasLtMatmulDescDestroy") == 0) return reinterpret_cast<void*>(&mock_desc_destroy);
  if (std::strcmp(name, "cublasLtMatmulDescSetAttribute") == 0) return reinterpret_cast<void*>(&mock_desc_set_attr);
  if (std::strcmp(name, "cublasLtMatrixLayoutCreate") == 0) return reinterpret_cast<void*>(&mock_layout_create);
  if (std::strcmp(name, "cublasLtMatrixLayoutDestroy") == 0) return reinterpret_cast<void*>(&mock_layout_destroy);
  if (std::strcmp(name, "cublasLtMatmulPreferenceCreate") == 0) return reinterpret_cast<void*>(&mock_pref_create);
  if (std::strcmp(name, "cublasLtMatmulPreferenceDestroy") == 0) return reinterpret_cast<void*>(&mock_pref_destroy);
  if (std::strcmp(name, "cublasLtMatmulPreferenceSetAttribute") == 0) return reinterpret_cast<void*>(&mock_pref_set_attr);
  if (std::strcmp(name, "cublasLtMatmulAlgoGetHeuristic") == 0) return reinterpret_cast<void*>(&mock_heuristic);
  if (std::strcmp(name, "cublasLtMatmul") == 0) return reinterpret_cast<void*>(&mock_matmul);
  return nullptr;
}}

{lt_block}

int main() {{
  uint8_t dummy_a = 0, dummy_b = 0;
  // Handle prewarmed; cold capturing resolve returns nullptr without calling heuristic.
  assert(esmc_cublaslt_prewarm(0, false) == AFM_ESMC_OK);
  assert(esmc_cublaslt_mxfp8_resolve_plan(0, true, 128, 256, 768, &dummy_a, &dummy_b) == nullptr);
  assert(g_heuristic_calls == 0);

  // Speculative prewarm failure must NOT poison the cache entry.
  g_heuristic_status = static_cast<cublasStatus_t>(1);
  esmc_cublaslt_prewarm_mxfp8_dgrad_shapes(0, 1, 128, 256, 512, 1024, &dummy_a, &dummy_b);
  assert(g_heuristic_calls == 4);
  g_heuristic_status = CUBLAS_STATUS_SUCCESS;

  // Prewarm caches all 4 dgrad shapes (w_qkv, w_o, w_12, w_3).
  esmc_cublaslt_prewarm_mxfp8_dgrad_shapes(0, 1, 128, 256, 512, 1024, &dummy_a, &dummy_b);
  assert(g_heuristic_calls == 8);

  // Capturing resolve hits all 4 cached plans with ZERO extra heuristic calls.
  assert(esmc_cublaslt_mxfp8_resolve_plan(0, true, 128, 256, 768, &dummy_a, &dummy_b) != nullptr);
  assert(esmc_cublaslt_mxfp8_resolve_plan(0, true, 128, 256, 256, &dummy_a, &dummy_b) != nullptr);
  assert(esmc_cublaslt_mxfp8_resolve_plan(0, true, 128, 256, 1024, &dummy_a, &dummy_b) != nullptr);
  assert(esmc_cublaslt_mxfp8_resolve_plan(0, true, 128, 512, 256, &dummy_a, &dummy_b) != nullptr);
  assert(g_heuristic_calls == 8);

  // Cold capturing resolve on an unseen M_pad returns nullptr with ZERO heuristic calls.
  assert(esmc_cublaslt_mxfp8_resolve_plan(0, true, 256, 256, 256, &dummy_a, &dummy_b) == nullptr);
  assert(g_heuristic_calls == 8);

  std::printf("LT_CACHE_OK\\n");
  return 0;
}}
""",
        encoding="utf-8",
    )
    lt_exe = tmp_path / "lt_cache_probe"
    comp2 = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{inc}", f"-I{ESMC_API_H.parent}", str(lt_probe), "-o", str(lt_exe)],
        capture_output=True, text=True, check=False,
    )
    assert comp2.returncode == 0, comp2.stderr
    run2 = subprocess.run([str(lt_exe)], capture_output=True, text=True, check=False)
    assert run2.returncode == 0, run2.stderr
    assert "LT_CACHE_OK" in run2.stdout


def test_wt_mxfp8_layer_bytes_cpp_probe(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    cu = ESMC_CU.read_text(encoding="utf-8")
    cuh = ESMC_CUH.read_text(encoding="utf-8")
    size_fn = _extract_fn(cuh, "constexpr uint64_t esmc_mxfp8_sf_128x4_bytes(")
    struct_s = cu[cu.index("struct WtMxfp8LayerOffsets {") : cu.index("struct WtSlabEntry {")]
    probe = tmp_path / "wt_bytes_probe.cpp"
    probe.write_text(
        f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "esmc_engine.hpp"
using namespace ariax_formers::esmc;
{size_fn}
{struct_s}
int main() {{
  AfmEsmcConfig cfg{{}};
  EsmcBlockOffsets blk{{}};
  WtMxfp8LayerOffsets off{{}};
  // ESM2-3B (GELU, d=2560, ff=10240)
  cfg.d_model = 2560; cfg.ff_hidden = 10240; blk.act_is_gelu = 1;
  assert(compute_wt_mxfp8_offsets(cfg, blk, &off));
  assert((off.layer_bytes & 255ULL) == 0ULL);
  assert(off.w_qkv_t_sf - off.w_qkv_t >= 2560ULL * 7680ULL);
  assert(off.w_3_t_sf - off.w_3_t >= 10240ULL * 2560ULL);
  assert(off.layer_bytes >= (78643200ULL + 78643200ULL / 32ULL));
  // ESMC-600M (SwiGLU, d=1152, ff=3072, ff_in=6144)
  cfg.d_model = 1152; cfg.ff_hidden = 3072; blk.act_is_gelu = 0;
  assert(compute_wt_mxfp8_offsets(cfg, blk, &off));
  assert((off.layer_bytes & 255ULL) == 0ULL);
  // ESMC-300M (d=960 -> not multiple of 128 -> returns false, clean W8A16 fallback!)
  cfg.d_model = 960; cfg.ff_hidden = 2560; blk.act_is_gelu = 0;
  assert(!compute_wt_mxfp8_offsets(cfg, blk, &off));
  std::printf("WT_BYTES_OK\\n");
  return 0;
}}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "wt_bytes_probe"
    comp = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{ESMC_ENGINE_HPP.parent}", f"-I{ESMC_API_H.parent}", str(probe), "-o", str(exe)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "WT_BYTES_OK" in run.stdout
    _ = json
