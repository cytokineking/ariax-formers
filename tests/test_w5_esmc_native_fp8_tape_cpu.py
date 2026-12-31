# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit & static invariant tests for W5-ESMC (Design Spec P0.4):
  1. T1_RESIDENT & TAPE_AUTO tape sizing, validation, and gradient parity vs T0 & autograd.
  2. Native row-wise E4M3 (weights + dynamic per-row acts, folded bwd scale) and block-32
     MXFP8 (E4M3 + UE8M0) accuracy on high-dynamic-range outlier tensors (cos > 0.996 vs
     broken per-tensor E4M3 ~0.84).
  3. ESM2-3B GELU + LN-bias sizing and forward/backward parity.
  4. Static invariants: zero maybe_dequant_weight, zero cudaMalloc/cudaFree/sync/getenv,
     zero recompute ops in T1_RESIDENT bwd, exact FAST_ACCUM=0, 0 forbidden tokens,
     5-arch x 2-compiler C++20 -Wall -Wextra -Werror nocuda compilation.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
ESMC_HEADER = REPO_ROOT / "csrc" / "core" / "abi" / "afm_esmc_api.h"
ESMC_ENGINE_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.hpp"
ESMC_ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.cpp"
ESMC_CUH = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer.cuh"
ESMC_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer_tu.cu"


# ---------------------------------------------------------------------------
# Pure-math helpers mirroring esmc_transformer_tu.cu kernels exactly
# ---------------------------------------------------------------------------


def _extract_block(src: str, marker: str) -> str:
    idx = src.index(marker)
    brace = src.index("{", idx)
    depth = 0
    for pos in range(brace, len(src)):
        if src[pos] == "{":
            depth += 1
        elif src[pos] == "}":
            depth -= 1
            if depth == 0:
                return src[brace : pos + 1]
    raise AssertionError(f"Unclosed braces for {marker}")


def _quant_e4m3_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    amax = xf.abs().max()
    scale = (amax / 448.0) if amax > 1e-30 else torch.tensor(0.0)
    if scale > 0.0:
        q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        q = torch.zeros_like(xf, dtype=torch.float8_e4m3fn)
    return q, scale


def _quant_e4m3_rowwise(x: torch.Tensor, col_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    xf = torch.where(torch.isfinite(x.float()), x.float(), torch.zeros_like(x.float()))
    if col_scale is not None:
        xf = xf * col_scale.float().unsqueeze(0)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-30, amax * (1.0 / 448.0), torch.zeros_like(amax))
    inv_scale = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))
    q = (xf * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale.squeeze(-1)


def _quant_mxfp8_blk32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    assert cols % 32 == 0
    xf = torch.where(torch.isfinite(x.float()), x.float(), torch.zeros_like(x.float()))
    xb = xf.view(rows, cols // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    need = amax * (1.0 / 448.0)
    # Power-of-two UE8M0 ceiling exponent mirroring amax_to_ue8m0.
    exp = torch.ceil(torch.log2(need.clamp(min=1e-38)))
    scale = torch.where(amax > 1e-30, torch.pow(2.0, exp.clamp(-126.0, 127.0)), torch.ones_like(amax))
    inv_scale = torch.where(amax > 1e-30, 1.0 / scale, torch.zeros_like(scale))
    q = (xb * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(rows, cols)
    return q, scale.squeeze(-1)


def _dequant_mxfp8_blk32(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, cols = q.shape
    return (q.float().view(rows, cols // 32, 32) * scale.unsqueeze(-1)).view(rows, cols)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


# ---------------------------------------------------------------------------
# 1. Native row-wise FP8 & MXFP8 accuracy vs broken per-tensor E4M3
# ---------------------------------------------------------------------------


def test_rowwise_fp8_and_mxfp8_outlier_accuracy_fwd_and_bwd():
    torch.manual_seed(42)
    m, k, n = 508, 2560, 6912  # Exact ESMC-6B B=4, L=127 FFN shape!

    # High-dynamic-range outlier weights & activations modeled after ESMC-6B (>65,504 spikes,
    # where per-tensor E4M3 flushes normal tokens/rows to subnormals/zeros!).
    x = torch.randn(m, k, dtype=torch.bfloat16)
    token_scale = torch.ones(m, 1)
    token_scale[[3, 41, 129, 310, 499]] = torch.tensor([[120000.0], [85000.0], [160000.0], [95000.0], [140000.0]])
    x = (x.float() * token_scale).to(torch.bfloat16)

    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.02
    row_scale = torch.ones(n, 1)
    row_scale[[0, 17, 512, 2048, 6000]] = torch.tensor([[150000.0], [90000.0], [180000.0], [110000.0], [130000.0]])
    w = (w.float() * row_scale).to(torch.bfloat16)

    y_ref = (x.float() @ w.float().T)

    # Old broken per-tensor E4M3 scheme crushes all non-outlier tokens/rows when outliers exist!
    # Check both global cos and non-outlier-channel cos (where per-tensor E4M3 collapses!).
    wq_pt, ws_pt = _quant_e4m3_per_tensor(w)
    xq_pt, xs_pt = _quant_e4m3_per_tensor(x)
    y_pt = (xq_pt.float() @ wq_pt.float().T) * (xs_pt * ws_pt)
    non_out_m = torch.ones(m, dtype=torch.bool)
    non_out_m[[3, 41, 129, 310, 499]] = False
    non_out_n = torch.ones(n, dtype=torch.bool)
    non_out_n[[0, 17, 512, 2048, 6000]] = False
    y_ref_sub = y_ref[non_out_m][:, non_out_n]
    y_pt_sub = y_pt[non_out_m][:, non_out_n]
    cos_pt_sub = _cos(y_pt_sub, y_ref_sub)
    assert cos_pt_sub < 0.99 or (y_pt_sub - y_ref_sub).norm() / y_ref_sub.norm() > 0.15, (
        f"Outlier fixture should expose per-tensor degradation on normal tokens/channels, got cos={cos_pt_sub}"
    )

    # New native row-wise E4M3 weights + dynamic per-row E4M3 activations + BF16 cublasLt out + post-scale.
    wq_rw, ws_rw = _quant_e4m3_rowwise(w)
    xq_rw, xs_rw = _quant_e4m3_rowwise(x)
    raw_lt_bf16 = (xq_rw.float() @ wq_rw.float().T).to(torch.bfloat16)
    y_rw = (raw_lt_bf16.float() * xs_rw.unsqueeze(1) * ws_rw.unsqueeze(0)).to(torch.bfloat16)
    cos_rw = _cos(y_rw, y_ref)
    cos_rw_sub = _cos(y_rw[non_out_m][:, non_out_n], y_ref_sub)
    assert torch.isfinite(y_rw).all()
    assert cos_rw > 0.996 and cos_rw_sub > 0.996, (
        f"Expected row-wise E4M3 fwd cos > 0.996, got global={cos_rw:.6f} sub={cos_rw_sub:.6f} (per-tensor sub={cos_pt_sub:.6f})"
    )

    # Backward NN GEMM with w_row_scale folded into dY BEFORE dynamic per-row E4M3 quant!
    dy = (torch.randn(m, n, dtype=torch.bfloat16).float() * token_scale).to(torch.bfloat16)
    dx_ref = dy.float() @ w.float()
    dyq_rw, dys_rw = _quant_e4m3_rowwise(dy, col_scale=ws_rw)
    raw_dx_bf16 = (dyq_rw.float() @ wq_rw.float()).to(torch.bfloat16)
    dx_rw = (raw_dx_bf16.float() * dys_rw.unsqueeze(1)).to(torch.bfloat16)
    cos_dx_rw = _cos(dx_rw, dx_ref)
    assert torch.isfinite(dx_rw).all()
    assert cos_dx_rw > 0.996, f"Expected row-wise E4M3 bwd cos > 0.996, got {cos_dx_rw:.6f}"

    # Block-32 MXFP8 (E4M3 + UE8M0) on both fwd & bwd (with transpose+requant along N).
    wq_mx, ws_mx = _quant_mxfp8_blk32(w)
    xq_mx, xs_mx = _quant_mxfp8_blk32(x)
    y_mx = (_dequant_mxfp8_blk32(xq_mx, xs_mx) @ _dequant_mxfp8_blk32(wq_mx, ws_mx).T).to(torch.bfloat16)
    cos_mx = _cos(y_mx, y_ref)
    assert torch.isfinite(y_mx).all()
    assert cos_mx > 0.997, f"Expected MXFP8 blk32 fwd cos > 0.997, got {cos_mx:.6f}"

    w_deq_mx = _dequant_mxfp8_blk32(wq_mx, ws_mx)
    wtq_mx, wts_mx = _quant_mxfp8_blk32(w_deq_mx.T.contiguous())
    dyq_mx, dys_mx = _quant_mxfp8_blk32(dy)
    dx_mx = (_dequant_mxfp8_blk32(dyq_mx, dys_mx) @ _dequant_mxfp8_blk32(wtq_mx, wts_mx).T).to(torch.bfloat16)
    cos_dx_mx = _cos(dx_mx, dx_ref)
    assert torch.isfinite(dx_mx).all()
    assert cos_dx_mx > 0.996, f"Expected MXFP8 blk32 bwd cos > 0.996, got {cos_dx_mx:.6f}"

    # Zero-row & NaN sanitization invariants.
    x_edge = torch.zeros(4, 64, dtype=torch.bfloat16)
    x_edge[1] = float("nan")
    x_edge[2] = float("inf")
    x_edge[3] = torch.randn(64, dtype=torch.bfloat16)
    qe, se = _quant_e4m3_rowwise(x_edge)
    assert torch.isfinite(qe.float()).all() and torch.isfinite(se).all()
    assert (qe[:3].float() == 0.0).all() and (se[:3] == 0.0).all()
    qm, sm = _quant_mxfp8_blk32(x_edge)
    assert torch.isfinite(qm.float()).all() and torch.isfinite(sm).all()
    assert (qm[:3].float() == 0.0).all() and (sm[:3] == 1.0).all()


# ---------------------------------------------------------------------------
# 2. T1_RESIDENT & ESM2-3B GELU/LN-bias behavioral gradient parity
# ---------------------------------------------------------------------------


def _unified_block_fwd(
    x_fp32: torch.Tensor,
    params: dict[str, torch.Tensor],
    n_heads: int,
    rsf: float,
    *,
    act_gelu: bool,
    save_bf16_t1: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    bsz, seq_len, d = x_fp32.shape
    hd = d // n_heads
    inv_rsf = 1.0 / rsf
    x_n = F.layer_norm(x_fp32, (d,), params["attn_ln_w"], params["attn_ln_b"], 1e-5).to(torch.bfloat16)
    qkv = (x_n.float() @ params["w_qkv"].float().T).to(torch.bfloat16)
    q, k, v = qkv.split(d, dim=-1)
    q = F.layer_norm(q.float(), (d,), params["q_ln_w"], None, 1e-5).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
    k = F.layer_norm(k.float(), (d,), params["k_ln_w"], None, 1e-5).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
    v = v.float().view(bsz, seq_len, n_heads, hd).transpose(1, 2)
    # Non-interleaved GPT-NeoX RoPE in FP32.
    pos = torch.arange(seq_len, dtype=torch.float32)
    inv_freq = torch.exp(-torch.arange(0, hd, 2, dtype=torch.float32) * (math.log(10000.0) / hd))
    theta = pos[:, None] * inv_freq[None, :]
    cs, sn = theta.cos()[None, None, :, :], theta.sin()[None, None, :, :]
    q0, q1 = q[..., : hd // 2], q[..., hd // 2 :]
    k0, k1 = k[..., : hd // 2], k[..., hd // 2 :]
    qr = torch.cat([q0 * cs - q1 * sn, q1 * cs + q0 * sn], dim=-1).to(torch.bfloat16)
    kr = torch.cat([k0 * cs - k1 * sn, k1 * cs + k0 * sn], dim=-1).to(torch.bfloat16)
    vr = v.to(torch.bfloat16)

    scores = (qr.float() @ kr.float().transpose(-2, -1)) / math.sqrt(hd)
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1)).to(torch.bfloat16)
    o_bhl = (probs.float() @ vr.float()).to(torch.bfloat16)
    o_bld = o_bhl.transpose(1, 2).contiguous().view(bsz, seq_len, d)
    attn_d = (o_bld.float() @ params["w_o"].float().T).to(torch.bfloat16)
    x_mid = x_fp32 + attn_d.float() * inv_rsf

    h_n = F.layer_norm(x_mid, (d,), params["ffn_ln_w"], params["ffn_ln_b"], 1e-5).to(torch.bfloat16)
    ffn_ab = (h_n.float() @ params["w_12"].float().T).to(torch.bfloat16)
    if act_gelu:
        ffn_h = F.gelu(ffn_ab.float(), approximate="none").to(torch.bfloat16)
    else:
        a, b = ffn_ab.float().chunk(2, dim=-1)
        ffn_h = (F.silu(a) * b).to(torch.bfloat16)
    ffn_d = (ffn_h.float() @ params["w_3"].float().T).to(torch.bfloat16)
    x_out = x_mid + ffn_d.float() * inv_rsf

    saved = {"lse": lse}
    if save_bf16_t1:
        saved.update(
            {
                "x_in": x_fp32.to(torch.bfloat16),
                "x_mid": x_mid.to(torch.bfloat16),
                "qkv": qkv,
                "o_bhl": o_bhl,
                "ffn_ab": ffn_ab,
            }
        )
    else:
        saved["x_in"] = x_fp32
    return x_out, saved


@pytest.mark.parametrize("act_gelu", [False, True])
def test_t1_resident_tape_and_esm2_gelu_ln_bias_gradient_parity(act_gelu: bool):
    torch.manual_seed(7 if act_gelu else 13)
    bsz, seq_len, d, n_heads, ff = 2, 16, 128, 2, 256
    ff_in = ff if act_gelu else 2 * ff
    rsf = math.sqrt(36.0 / 36.0) if act_gelu else math.sqrt(80.0 / 36.0)

    def _make_layer():
        return {
            "attn_ln_w": torch.ones(d) + 0.05 * torch.randn(d),
            "attn_ln_b": 0.1 * torch.randn(d),
            "w_qkv": (0.06 * torch.randn(3 * d, d)).to(torch.bfloat16),
            "q_ln_w": torch.ones(d) + 0.05 * torch.randn(d),
            "k_ln_w": torch.ones(d) + 0.05 * torch.randn(d),
            "w_o": (0.06 * torch.randn(d, d)).to(torch.bfloat16),
            "ffn_ln_w": torch.ones(d) + 0.05 * torch.randn(d),
            "ffn_ln_b": 0.1 * torch.randn(d),
            "w_12": (0.06 * torch.randn(ff_in, d)).to(torch.bfloat16),
            "w_3": (0.06 * torch.randn(d, ff)).to(torch.bfloat16),
        }

    layers = [_make_layer(), _make_layer()]
    x0 = torch.randn(bsz, seq_len, d, dtype=torch.float32)
    upstream = torch.randn_like(x0)

    # Exact autograd oracle through T0 (FP32 x_in, full recompute).
    x_ref = x0.clone().requires_grad_(True)
    cur = x_ref
    for lw in layers:
        cur, _ = _unified_block_fwd(cur, lw, n_heads, rsf, act_gelu=act_gelu, save_bf16_t1=False)
    (dx_ref,) = torch.autograd.grad(cur, x_ref, grad_outputs=upstream)

    # T1_RESIDENT simulation: BF16 saved (x_in, x_mid, qkv, o_bhl, ffn_ab) + FP32 LSE.
    # Zero forward GEMMs/attn recompute during backward!
    t1_tape = []
    cur = x0.clone()
    for lw in layers:
        cur, sv = _unified_block_fwd(cur, lw, n_heads, rsf, act_gelu=act_gelu, save_bf16_t1=True)
        t1_tape.append(sv)

    def _ln_bwd_accum(x_bf16: torch.Tensor, dy_bf16: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x_bf16.float()
        mean = xf.mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(((xf - mean) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
        xh = (xf - mean) * rstd
        g = dy_bf16.float() * w
        c1 = g.mean(dim=-1, keepdim=True)
        c2 = (g * xh).mean(dim=-1, keepdim=True)
        return rstd * (g - c1 - xh * c2)

    dx_res = upstream.clone()
    inv_rsf = 1.0 / rsf
    hd = d // n_heads
    pos = torch.arange(seq_len, dtype=torch.float32)
    inv_freq = torch.exp(-torch.arange(0, hd, 2, dtype=torch.float32) * (math.log(10000.0) / hd))
    theta = pos[:, None] * inv_freq[None, :]
    cs, sn = theta.cos()[None, None, :, :], theta.sin()[None, None, :, :]

    for lw, sv in zip(reversed(layers), reversed(t1_tape)):
        # 1) FFN bwd (NO w_12 recompute!).
        delta = (dx_res * inv_rsf).to(torch.bfloat16)
        ffn_h = (delta.float() @ lw["w_3"].float()).to(torch.bfloat16)
        if act_gelu:
            xf = sv["ffn_ab"].float()
            cdf = 0.5 * (1.0 + torch.erf(xf * (1.0 / math.sqrt(2.0))))
            pdf = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * xf * xf)
            ffn_dab = (ffn_h.float() * (cdf + xf * pdf)).to(torch.bfloat16)
        else:
            a, b = sv["ffn_ab"].float().chunk(2, dim=-1)
            s = torch.sigmoid(a)
            da = ffn_h.float() * b * (s * (1.0 + a * (1.0 - s)))
            db = ffn_h.float() * (a * s)
            ffn_dab = torch.cat([da, db], dim=-1).to(torch.bfloat16)
        dx_norm = (ffn_dab.float() @ lw["w_12"].float()).to(torch.bfloat16)
        dx_res = dx_res + _ln_bwd_accum(sv["x_mid"], dx_norm, lw["ffn_ln_w"])

        # 2) Attn bwd (NO w_qkv, NO flash_attn_fwd, NO w_o recompute!).
        delta = (dx_res * inv_rsf).to(torch.bfloat16)
        do_bld = (delta.float() @ lw["w_o"].float()).to(torch.bfloat16)
        do_bhl = do_bld.view(bsz, seq_len, n_heads, hd).transpose(1, 2)
        delta_i = (sv["o_bhl"].float() * do_bhl.float()).sum(dim=-1, keepdim=True)
        q_raw, k_raw, _ = sv["qkv"].float().split(d, dim=-1)
        q_ln = F.layer_norm(q_raw, (d,), lw["q_ln_w"], None, 1e-5).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
        k_ln = F.layer_norm(k_raw, (d,), lw["k_ln_w"], None, 1e-5).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
        q0, q1 = q_ln[..., : hd // 2], q_ln[..., hd // 2 :]
        k0, k1 = k_ln[..., : hd // 2], k_ln[..., hd // 2 :]
        qr = torch.cat([q0 * cs - q1 * sn, q1 * cs + q0 * sn], dim=-1)
        kr = torch.cat([k0 * cs - k1 * sn, k1 * cs + k0 * sn], dim=-1)
        vr = sv["qkv"].float().split(d, dim=-1)[2].view(bsz, seq_len, n_heads, hd).transpose(1, 2)
        probs = torch.exp((qr @ kr.transpose(-2, -1)) / math.sqrt(hd) - sv["lse"].unsqueeze(-1))
        dp = do_bhl.float() @ vr.transpose(-2, -1)
        ds = probs * (dp - delta_i) / math.sqrt(hd)
        dq = (ds @ kr)
        dk = (ds.transpose(-2, -1) @ qr)
        dv = (probs.transpose(-2, -1) @ do_bhl.float())
        # Inverse RoPE + QK-LN bwd.
        dq0, dq1 = dq[..., : hd // 2], dq[..., hd // 2 :]
        dk0, dk1 = dk[..., : hd // 2], dk[..., hd // 2 :]
        dqp = torch.cat([dq0 * cs + dq1 * sn, dq1 * cs - dq0 * sn], dim=-1).transpose(1, 2).contiguous().view(bsz, seq_len, d)
        dkp = torch.cat([dk0 * cs + dk1 * sn, dk1 * cs - dk0 * sn], dim=-1).transpose(1, 2).contiguous().view(bsz, seq_len, d)
        dq_r = _ln_bwd_accum(q_raw.to(torch.bfloat16), dqp.to(torch.bfloat16), lw["q_ln_w"])
        dk_r = _ln_bwd_accum(k_raw.to(torch.bfloat16), dkp.to(torch.bfloat16), lw["k_ln_w"])
        dv_r = dv.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        dqkv = torch.cat([dq_r, dk_r, dv_r], dim=-1).to(torch.bfloat16)
        dx_norm = (dqkv.float() @ lw["w_qkv"].float()).to(torch.bfloat16)
        dx_res = dx_res + _ln_bwd_accum(sv["x_in"], dx_norm, lw["attn_ln_w"])

    cos_dx = _cos(dx_res, dx_ref)
    assert torch.isfinite(dx_res).all()
    assert cos_dx >= 0.997, f"Expected T1_RESIDENT dx_cos >= 0.997 (act_gelu={act_gelu}), got {cos_dx:.6f}"


def test_gelu_exact_fwd_bwd_formula_matches_torch():
    x = torch.linspace(-6.0, 6.0, 4096, dtype=torch.float32, requires_grad=True)
    y_torch = F.gelu(x, approximate="none")
    dy = torch.randn_like(x)
    (dx_torch,) = torch.autograd.grad(y_torch, x, grad_outputs=dy)

    xf = x.detach()
    inv_sqrt2 = 0.7071067811865475244
    inv_sqrt2pi = 0.3989422804014326779
    y_cuda = 0.5 * xf * (1.0 + torch.erf(xf * inv_sqrt2))
    dx_cuda = dy * (0.5 * (1.0 + torch.erf(xf * inv_sqrt2)) + xf * inv_sqrt2pi * torch.exp(-0.5 * xf * xf))
    torch.testing.assert_close(y_cuda, y_torch, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dx_cuda, dx_torch, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 3. C++20 sizing, flag validation, ESM2-3B & 5-arch x 2-compiler checks
# ---------------------------------------------------------------------------


def test_t1_resident_tape_fp8_mxfp8_and_esm2_3b_sizing_cpp_probe(tmp_path: Path):
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    probe = tmp_path / "w5_probe.cpp"
    probe.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include "afm_esmc_api.h"

static AfmEsmcConfig make_6b() {
  AfmEsmcConfig c{};
  c.struct_bytes = sizeof(AfmEsmcConfig);
  c.arch_id = 120u;
  c.n_layers = AFM_ESMC_6B_N_LAYERS;
  c.d_model = AFM_ESMC_6B_D_MODEL;
  c.n_heads = AFM_ESMC_6B_N_HEADS;
  c.head_dim = AFM_ESMC_HEAD_DIM;
  c.ff_hidden = AFM_ESMC_6B_FF_HIDDEN;
  c.batch_size = 4u;
  c.seq_len = 127u;
  c.fp8_weight_mode = AFM_ESMC_FP8_OFF;
  c.seq_id_kind = AFM_ESMC_SEQID_I64;
  c.collect_all_hidden = 1u;
  c.save_for_bwd = 1u;
  c.residue_scaling_factor_f32 = std::sqrt(80.0f / 36.0f);
  c.rope_base_f32 = 10000.0f;
  c.ln_eps_f32 = 1e-5f;
  c.attn_ln_has_bias = 1u;
  c.ffn_ln_has_bias = 1u;
  return c;
}

int main() {
  // 1) T0_COMPACT default vs T1_RESIDENT on ESMC-6B B=4, L=127.
  AfmEsmcConfig c0 = make_6b();
  AfmEsmcSizes s0{};
  assert(afm_esmc_query_sizes(&c0, &s0) == AFM_ESMC_OK);
  assert(s0.reserved[0] == AFM_ESMC_TAPE_T0_COMPACT);
  assert(s0.bwd_tape_bytes > (390ULL << 20) && s0.bwd_tape_bytes < (420ULL << 20));

  AfmEsmcConfig c1 = make_6b();
  c1.op_flags = AFM_ESMC_FLAG_TAPE_RESIDENT;
  AfmEsmcSizes s1{};
  assert(afm_esmc_query_sizes(&c1, &s1) == AFM_ESMC_OK);
  assert(s1.reserved[0] == AFM_ESMC_TAPE_T1_RESIDENT);
  assert(s1.bwd_tape_bytes > (1536ULL << 20) && s1.bwd_tape_bytes < (2400ULL << 20));
  assert(s1.bwd_tape_bytes % AFM_ESMC_ALIGN == 0);
  // T1_RESIDENT omits bwd recompute scratch buffers -> strictly smaller bwd scratch than T0!
  assert(s1.bwd_scratch_bytes < s0.bwd_scratch_bytes);

  // 2) TAPE_AUTO with default 3 GiB budget selects T1_RESIDENT; with 1 GiB cap selects T0_COMPACT.
  AfmEsmcConfig ca = make_6b();
  ca.op_flags = AFM_ESMC_FLAG_TAPE_AUTO;
  AfmEsmcSizes sa{};
  assert(afm_esmc_query_sizes(&ca, &sa) == AFM_ESMC_OK);
  assert(sa.reserved[0] == AFM_ESMC_TAPE_T1_RESIDENT);
  assert(sa.bwd_tape_bytes == s1.bwd_tape_bytes);

  afm_esmc_set_vram_budget_bytes(&ca, 1ULL << 30);
  assert(afm_esmc_get_vram_budget_bytes(&ca) == (1ULL << 30));
  assert(afm_esmc_query_sizes(&ca, &sa) == AFM_ESMC_OK);
  assert(sa.reserved[0] == AFM_ESMC_TAPE_T0_COMPACT);
  assert(sa.bwd_tape_bytes == s0.bwd_tape_bytes);

  // 3) Row-wise FP8 & MXFP8 slab & scratch checks (ZERO 70 MiB BF16 w_deq buffer!).
  AfmEsmcConfig cf = make_6b();
  cf.fp8_weight_mode = AFM_ESMC_FP8_WEIGHT_E4M3;
  AfmEsmcSizes sf{};
  assert(afm_esmc_query_sizes(&cf, &sf) == AFM_ESMC_OK);
  assert(sf.slab_bytes * 2ULL < s0.slab_bytes + (64ULL << 20));
  assert(sf.fwd_scratch_bytes < s0.fwd_scratch_bytes + (32ULL << 20));

  AfmEsmcConfig cmx = make_6b();
  cmx.fp8_weight_mode = AFM_ESMC_FP8_MXFP8_BLK32;
  AfmEsmcSizes smx{};
  assert(afm_esmc_query_sizes(&cmx, &smx) == AFM_ESMC_OK);
  // MXFP8 is 1 + 1/32 = 1.03125 B/wt vs BF16 2 B/wt (2x = 1.03125 * BF16, ~+387 MiB on 12.1 GiB ESMC-6B).
  assert(smx.slab_bytes > sf.slab_bytes);
  assert(smx.slab_bytes * 2ULL < s0.slab_bytes + (512ULL << 20));

  // sm_90 falls back MXFP8 -> row-wise E4M3; sm_80 falls back -> BF16.
  cmx.arch_id = 90u;
  AfmEsmcSizes smx90{};
  assert(afm_esmc_query_sizes(&cmx, &smx90) == AFM_ESMC_OK);
  assert(smx90.slab_bytes == sf.slab_bytes);
  cmx.arch_id = 80u;
  AfmEsmcSizes smx80{};
  assert(afm_esmc_query_sizes(&cmx, &smx80) == AFM_ESMC_OK);
  assert(smx80.slab_bytes == s0.slab_bytes);

  // ff_hidden % 32 == 16 falls back MXFP8 -> row-wise E4M3 on sm_120.
  AfmEsmcConfig c16 = make_6b();
  c16.ff_hidden = 16u;
  c16.fp8_weight_mode = AFM_ESMC_FP8_WEIGHT_E4M3;
  AfmEsmcSizes s16_rw{}, s16_mx{};
  assert(afm_esmc_query_sizes(&c16, &s16_rw) == AFM_ESMC_OK);
  c16.fp8_weight_mode = AFM_ESMC_FP8_MXFP8_BLK32;
  assert(afm_esmc_query_sizes(&c16, &s16_mx) == AFM_ESMC_OK);
  assert(s16_mx.slab_bytes == s16_rw.slab_bytes);

  // 4) Optional FP8 BF16 endpoint guard (n_layers = 1, 2, 80).
  AfmEsmcConfig cep = make_6b();
  cep.fp8_weight_mode = AFM_ESMC_FP8_WEIGHT_E4M3;
  cep.op_flags = AFM_ESMC_FLAG_FP8_BF16_ENDPOINTS;
  AfmEsmcSizes sep{};
  assert(afm_esmc_query_sizes(&cep, &sep) == AFM_ESMC_OK);
  assert(sep.slab_bytes > sf.slab_bytes && sep.slab_bytes < s0.slab_bytes);
  cep.n_layers = 1u;
  AfmEsmcConfig cep1_bf = cep;
  cep1_bf.fp8_weight_mode = AFM_ESMC_FP8_OFF;
  cep1_bf.op_flags = 0ULL;
  AfmEsmcSizes sep1{}, sep1_bf{};
  assert(afm_esmc_query_sizes(&cep, &sep1) == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&cep1_bf, &sep1_bf) == AFM_ESMC_OK);
  assert(sep1.slab_bytes == sep1_bf.slab_bytes);

  // 5) ESM2-3B preset with ACT_GELU | LN_BIAS (w_12 is [ff, d], strictly smaller than SwiGLU [2*ff, d]).
  AfmEsmcConfig esm2{};
  esm2.struct_bytes = sizeof(AfmEsmcConfig);
  esm2.arch_id = 120u;
  esm2.n_layers = AFM_ESM2_3B_N_LAYERS;
  esm2.d_model = AFM_ESM2_3B_D_MODEL;
  esm2.n_heads = AFM_ESM2_3B_N_HEADS;
  esm2.head_dim = AFM_ESMC_HEAD_DIM;
  esm2.ff_hidden = AFM_ESM2_3B_FF_HIDDEN;
  esm2.batch_size = 2u;
  esm2.seq_len = 256u;
  esm2.seq_id_kind = AFM_ESMC_SEQID_NONE;
  esm2.save_for_bwd = 1u;
  esm2.residue_scaling_factor_f32 = 1.0f;
  esm2.rope_base_f32 = 10000.0f;
  esm2.ln_eps_f32 = 1e-5f;
  esm2.op_flags = AFM_ESMC_FLAG_ACT_GELU | AFM_ESMC_FLAG_LN_BIAS | AFM_ESMC_FLAG_TAPE_RESIDENT;
  AfmEsmcSizes sesm2_gelu{}, sesm2_swiglu{};
  assert(afm_esmc_query_sizes(&esm2, &sesm2_gelu) == AFM_ESMC_OK);
  esm2.op_flags = AFM_ESMC_FLAG_LN_BIAS | AFM_ESMC_FLAG_TAPE_RESIDENT;
  assert(afm_esmc_query_sizes(&esm2, &sesm2_swiglu) == AFM_ESMC_OK);
  assert(sesm2_gelu.slab_bytes < sesm2_swiglu.slab_bytes);
  assert(sesm2_gelu.bwd_tape_bytes < sesm2_swiglu.bwd_tape_bytes);

  // 6) Invalid flag & reserved rejections.
  AfmEsmcConfig bad = make_6b();
  bad.op_flags = AFM_ESMC_FLAG_TAPE_RESIDENT | AFM_ESMC_FLAG_TAPE_AUTO;
  assert(afm_esmc_query_sizes(&bad, &s0) == AFM_ESMC_ERR_INVALID_ARG);
  bad = make_6b();
  bad.op_flags = 1ULL << 63;
  assert(afm_esmc_query_sizes(&bad, &s0) == AFM_ESMC_ERR_INVALID_ARG);
  bad = make_6b();
  bad.reserved[0] = 1024ULL;  // Rejected without TAPE_AUTO.
  assert(afm_esmc_query_sizes(&bad, &s0) == AFM_ESMC_ERR_INVALID_ARG);
  bad = make_6b();
  bad.op_flags = AFM_ESMC_FLAG_TAPE_AUTO;
  bad.reserved[1] = 1ULL;
  assert(afm_esmc_query_sizes(&bad, &s0) == AFM_ESMC_ERR_INVALID_ARG);

  std::cout << "T0=" << s0.bwd_tape_bytes << " T1=" << s1.bwd_tape_bytes
            << " FP8_SLAB=" << sf.slab_bytes << " MXFP8_SLAB=" << smx.slab_bytes
            << " ESM2_3B_SLAB=" << sesm2_gelu.slab_bytes << "\n";
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "w5_probe"
    r = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0", f"-I{ESMC_HEADER.parent}", str(ESMC_ENGINE_CPP), str(probe), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"w5_probe compile failed:\n{r.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"w5_probe failed:\n{run.stdout}\n{run.stderr}"
    assert "T1=" in run.stdout and "ESM2_3B_SLAB=" in run.stdout


def test_static_invariants_zero_dequant_zero_malloc_zero_forbidden_tokens():
    cu = ESMC_CU.read_text(encoding="utf-8")
    cpp = ESMC_ENGINE_CPP.read_text(encoding="utf-8")
    hdr = ESMC_HEADER.read_text(encoding="utf-8")
    hpp = ESMC_ENGINE_HPP.read_text(encoding="utf-8")

    def _strip_comments(text: str) -> str:
        text = re.sub(r"//.*", "", text)
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        return text

    # Zero HBM weight dequantization on FP8 path (check code, ignoring comments).
    assert "maybe_dequant_weight" not in cu
    assert "esmc_dequant_e4m3_to_bf16_kernel" not in cu
    for label, txt in (("esmc_engine.hpp", hpp), ("esmc_engine.cpp", cpp), ("esmc_transformer_tu.cu", cu)):
        code = _strip_comments(txt)
        assert "w_deq" not in code, f"Unexpected w_deq in {label}"

    for label, txt in (("esmc_engine.cpp", cpp), ("esmc_transformer_tu.cu", cu)):
        code = _strip_comments(txt)
        for bad in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize(", "getenv(", "cudaGraphExecUpdate(", "cudaAccessPolicyWindow", "torch.compile"):
            assert bad not in code, f"Forbidden token {bad!r} in {label}"

    # Pure C/C++ header invariants.
    for path, txt in ((ESMC_HEADER, hdr), (ESMC_ENGINE_HPP, hpp)):
        for bad in ("#include <cuda", "#include <torch", "#include <pybind11", "#include <xla", "#include <jax", "#include <cublas"):
            assert bad not in txt, f"Forbidden include {bad!r} in {path}"

    # Ensure CUBLASLT_MATMUL_DESC_FAST_ACCUM is NOT gated by #ifdef (it's an enum, not a macro!).
    assert "#ifdef CUBLASLT_MATMUL_DESC_FAST_ACCUM" not in cu
    assert "CUBLASLT_MATMUL_DESC_FAST_ACCUM" in cu
    assert "const int8_t fast_accum = 0;" in cu

    # Ensure dynamic libcublasLt loader checks capturing before dlopen/create/plan allocation.
    lt_block = _extract_block(cu, "struct CublasLtDynApi {")
    assert "if (capturing) return false;" in lt_block
    assert "if (capturing) return nullptr;" in lt_block
    assert "RTLD_DEFAULT" in lt_block

    # Ensure T1_RESIDENT branch in esmc_bwd_cuda executes ZERO forward recompute GEMMs/attn.
    bwd_body = _extract_block(cu, "int32_t esmc_bwd_cuda(")
    t1_if = _extract_block(bwd_body, "if (is_t1) {")
    assert "run_linear_nt(" not in t1_if
    assert "esmc_chain_flash_attn_fwd_kernel" not in t1_if
    assert "esmc_res_scale_preln_kernel" not in t1_if

    # Zero TODO/FIXME/placeholder markers across owned files.
    for path, txt in ((ESMC_HEADER, hdr), (ESMC_ENGINE_HPP, hpp), (ESMC_ENGINE_CPP, cpp), (ESMC_CUH, ESMC_CUH.read_text(encoding="utf-8")), (ESMC_CU, cu)):
        for marker in ("TODO", "FIXME", "XXX", "HACK"):
            assert marker not in txt, f"Forbidden marker {marker!r} in {path}"


def test_five_arch_two_compiler_nocuda_compile(tmp_path: Path):
    compilers = [c for c in ("clang++", "g++-16") if shutil.which(c) is not None]
    if not compilers:
        pytest.skip("No C++ compiler available")
    for cxx in compilers:
        for arch in (80, 86, 89, 90, 120):
            eng_obj = tmp_path / f"eng_{cxx}_{arch}.o"
            tu_obj = tmp_path / f"tu_{cxx}_{arch}.o"
            for src, extra, out in (
                (ESMC_ENGINE_CPP, [], eng_obj),
                (ESMC_CU, ["-x", "c++"], tu_obj),
            ):
                r = subprocess.run(
                    [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0", f"-DAFM_TEST_ARCH={arch}", f"-I{ESMC_HEADER.parent}", *extra, "-c", str(src), "-o", str(out)],
                    capture_output=True,
                    text=True,
                )
                assert r.returncode == 0, f"{cxx} sm_{arch} failed on {src.name}:\n{r.stderr}"
