# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU unit tests for Wave-2/3 ESMC native ABI/engine and math reference oracle."""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from _esmc_ref import (
    EsmcAutogradFunction,
    EsmcConfig,
    EsmcLayerWeights,
    detect_esmc_stack,
    esmc_transformer_stack_ref,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ESMC_HEADER = REPO_ROOT / "csrc" / "core" / "abi" / "afm_esmc_api.h"
ESMC_ENGINE_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.hpp"
ESMC_ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.cpp"
HOOK_DIR = str(REPO_ROOT / "python" / "ariax_formers" / "_hook")


# ---------------------------------------------------------------------------
# Mock upstream modules (exact shapes & math contracts)
# ---------------------------------------------------------------------------


class _SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


def _explicit_gpt_neox_rope(x_bhl64: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Straight-from-definition non-interleaved GPT-NeoX RoPE for oracle checking."""
    bsz, n_heads, seq_len, dim = x_bhl64.shape
    half = dim // 2
    out = torch.empty_like(x_bhl64, dtype=torch.float32)
    xf = x_bhl64.float()
    for t in range(seq_len):
        for k in range(half):
            theta = t / (base ** (2.0 * k / dim))
            c = math.cos(theta)
            s = math.sin(theta)
            x0 = xf[:, :, t, k]
            x1 = xf[:, :, t, k + half]
            out[:, :, t, k] = x0 * c - x1 * s
            out[:, :, t, k + half] = x1 * c + x0 * s
    return out


def _esmc_block_oracle(
    x: torch.Tensor,
    lw: EsmcLayerWeights,
    n_heads: int,
    residue_scaling_factor: float,
    sequence_id: torch.Tensor | None = None,
    eps: float = 1e-5,
    rope_base: float = 10000.0,
    per_head_qkln: bool = False,
) -> torch.Tensor:
    bsz, seq_len, d = x.shape
    hd = d // n_heads
    xf = x.float()
    h = F.layer_norm(xf, (d,), lw.attn_ln_w.float(), None if lw.attn_ln_b is None else lw.attn_ln_b.float(), eps)
    qkv = F.linear(h, lw.w_qkv.float())
    q, k, v = qkv.split(d, dim=-1)
    if per_head_qkln:
        q = F.layer_norm(q.view(bsz, seq_len, n_heads, hd), (hd,), lw.q_ln_w.view(n_heads, hd)[0].float(), None, eps).view(bsz, seq_len, d)
        k = F.layer_norm(k.view(bsz, seq_len, n_heads, hd), (hd,), lw.k_ln_w.view(n_heads, hd)[0].float(), None, eps).view(bsz, seq_len, d)
    else:
        q = F.layer_norm(q, (d,), lw.q_ln_w.float(), None, eps)
        k = F.layer_norm(k, (d,), lw.k_ln_w.float(), None, eps)
    q = _explicit_gpt_neox_rope(q.view(bsz, seq_len, n_heads, hd).transpose(1, 2), rope_base)
    k = _explicit_gpt_neox_rope(k.view(bsz, seq_len, n_heads, hd).transpose(1, 2), rope_base)
    v = v.view(bsz, seq_len, n_heads, hd).transpose(1, 2).float()
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
    if sequence_id is not None:
        sid = sequence_id.long()
        mask = (sid >= 0).unsqueeze(-1) & (sid.unsqueeze(-1) == sid.unsqueeze(-2))
        mask = mask.unsqueeze(1)
        scores = scores.masked_fill(~mask, float("-inf"))
        has_valid = mask.any(dim=-1, keepdim=True)
        probs = torch.where(has_valid, torch.softmax(torch.where(has_valid, scores, torch.zeros_like(scores)), dim=-1), torch.zeros_like(scores))
        probs = torch.where(mask, probs, torch.zeros_like(probs))
    else:
        probs = torch.softmax(scores, dim=-1)
    o = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d)
    xf = xf + F.linear(o, lw.w_o.float()) / residue_scaling_factor
    hf = F.layer_norm(xf, (d,), lw.ffn_ln_w.float(), None if lw.ffn_ln_b is None else lw.ffn_ln_b.float(), eps)
    a, b = F.linear(hf, lw.w_12.float()).chunk(2, dim=-1)
    xf = xf + F.linear(F.silu(a) * b, lw.w_3.float()) / residue_scaling_factor
    return xf


def _make_esmc_weights(n_layers: int, d: int = 128, ff: int = 256, *, dtype: torch.dtype = torch.float32, seed: int = 0) -> list[EsmcLayerWeights]:
    g = torch.Generator().manual_seed(seed)
    layers: list[EsmcLayerWeights] = []
    for _ in range(n_layers):
        layers.append(
            EsmcLayerWeights(
                attn_ln_w=(torch.ones(d) + 0.1 * torch.randn(d, generator=g)).float(),
                attn_ln_b=(0.05 * torch.randn(d, generator=g)).float(),
                w_qkv=(0.1 * torch.randn(3 * d, d, generator=g)).to(dtype),
                q_ln_w=(torch.ones(d) + 0.2 * torch.randn(d, generator=g)).float(),
                k_ln_w=(torch.ones(d) + 0.2 * torch.randn(d, generator=g)).float(),
                w_o=(0.1 * torch.randn(d, d, generator=g)).to(dtype),
                ffn_ln_w=(torch.ones(d) + 0.1 * torch.randn(d, generator=g)).float(),
                ffn_ln_b=(0.05 * torch.randn(d, generator=g)).float(),
                w_12=(0.1 * torch.randn(2 * ff, d, generator=g)).to(dtype),
                w_3=(0.1 * torch.randn(d, ff, generator=g)).to(dtype),
            )
        )
    return layers


class _MockEsmSeqBlock(nn.Module):
    def __init__(self, d: int, ff: int, n_layers: int) -> None:
        super().__init__()
        self.residue_scaling_factor = math.sqrt(n_layers / 36.0)
        self.attn = nn.Module()
        self.attn.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
        self.attn.q_ln = nn.LayerNorm(d, bias=False)
        self.attn.k_ln = nn.LayerNorm(d, bias=False)
        self.attn.out_proj = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * ff, bias=False),
            _SwiGLU(),
            nn.Linear(ff, d, bias=False),
        )
        self.geom_attn = None


class _MockEsmSeqStack(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 128, ff: int = 256) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d
        self.n_heads = d // 64
        self.blocks = nn.ModuleList([_MockEsmSeqBlock(d, ff, n_layers) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d, bias=False)

    def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, **kwargs):
        hiddens = []
        lw_list = [
            EsmcLayerWeights(
                b.attn.layernorm_qkv[0].weight,
                b.attn.layernorm_qkv[0].bias,
                b.attn.layernorm_qkv[1].weight,
                b.attn.q_ln.weight,
                b.attn.k_ln.weight,
                b.attn.out_proj.weight,
                b.ffn[0].weight,
                b.ffn[0].bias,
                b.ffn[1].weight,
                b.ffn[3].weight,
            )
            for b in self.blocks
        ]
        cur = x.float()
        for b, lw in zip(self.blocks, lw_list):
            cur = _esmc_block_oracle(cur, lw, self.n_heads, b.residue_scaling_factor, sequence_id)
            hiddens.append(cur.to(dtype=x.dtype))
        return self.norm(cur).to(dtype=x.dtype), cur.to(dtype=x.dtype), tuple(hiddens), None


class _MockHfEsmcFfn(nn.Module):
    def __init__(self, d: int, ff: int) -> None:
        super().__init__()
        self.layer_norm_weight = nn.Parameter(torch.ones(d))
        self.layer_norm_bias = nn.Parameter(torch.zeros(d))
        self.fc1_weight = nn.Parameter(0.05 * torch.randn(2 * ff, d))
        self.fc2_weight = nn.Parameter(0.05 * torch.randn(d, ff))


class _MockHfEsmcBlock(nn.Module):
    def __init__(self, d: int, ff: int, n_layers: int) -> None:
        super().__init__()
        self.residue_scaling_factor = math.sqrt(n_layers / 36.0)
        self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
        self.q_ln = nn.LayerNorm(d, bias=False)
        self.k_ln = nn.LayerNorm(d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.ffn = _MockHfEsmcFfn(d, ff)


class _MockHfEsmcStack(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 128, ff: int = 256) -> None:
        super().__init__()
        self.n_heads = d // 64
        self.blocks = nn.ModuleList([_MockHfEsmcBlock(d, ff, n_layers) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d, bias=False)

    def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, layers_to_collect=None, **kwargs):
        cur = x.float()
        all_h = [cur.to(dtype=x.dtype)]
        for b in self.blocks:
            lw = EsmcLayerWeights(
                b.layernorm_qkv[0].weight,
                b.layernorm_qkv[0].bias,
                b.layernorm_qkv[1].weight,
                b.q_ln.weight,
                b.k_ln.weight,
                b.out_proj.weight,
                b.ffn.layer_norm_weight,
                b.ffn.layer_norm_bias,
                b.ffn.fc1_weight,
                b.ffn.fc2_weight,
            )
            cur = _esmc_block_oracle(cur, lw, self.n_heads, b.residue_scaling_factor, sequence_id)
            all_h.append(cur.to(dtype=x.dtype))
        norm_x = self.norm(cur).to(dtype=x.dtype)
        # Match real transformers.models.esmc.modeling_esmc.py:952-969:
        # None -> empty (); provided -> deduplicated ascending, out-of-range ignored,
        # and post-norm norm_x appended at index n_layers.
        n_layers = len(self.blocks)
        if layers_to_collect is None:
            collected: tuple[torch.Tensor, ...] = ()
        else:
            wanted = {int(i) for i in layers_to_collect}
            h_out = [all_h[i] for i in range(n_layers) if i in wanted]
            if n_layers in wanted:
                h_out.append(norm_x)
            collected = tuple(h_out)
        return norm_x, cur.to(dtype=x.dtype), collected, None


class _MockTriMul(nn.Module):
    def __init__(self, c_z: int = 256, c_mid: int = 128) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(c_z)
        self.norm_out = nn.LayerNorm(c_mid)
        self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
        self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
        self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
        self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
        self.proj_out = nn.Linear(c_mid, c_z, bias=False)
        self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)


class _MockSwiGLUTrans(nn.Module):
    def __init__(self, c: int = 256, tf: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.fc1 = nn.Linear(c, c * tf, bias=False)
        self.fc2 = nn.Linear(c, c * tf, bias=False)
        self.fc3 = nn.Linear(c * tf, c, bias=False)


class _MockFoldingTrunk(nn.Module):
    def __init__(self, n_blocks: int = 2, c_z: int = 256) -> None:
        super().__init__()
        blk_list = []
        for _ in range(n_blocks):
            blk = nn.Module()
            blk.tri_mul_out = _MockTriMul(c_z, 128)
            blk.tri_mul_in = _MockTriMul(c_z, 128)
            blk.transition_z = _MockSwiGLUTrans(c_z, 4)
            blk_list.append(blk)
        self.layers = nn.ModuleList(blk_list)
        self.orig_called = 0

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.orig_called += 1
        return z


class _MockAdaLN(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.ln_s = nn.LayerNorm(c, bias=False)
        self.gamma = nn.Linear(c, c, bias=True)
        self.beta = nn.Linear(c, c, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s_hat = self.ln_s(s)
        a_hat = F.layer_norm(a, (a.shape[-1],))
        return torch.sigmoid(self.gamma(s_hat)) * a_hat + self.beta(s_hat)


class _MockDiffAttn(nn.Module):
    def __init__(self, c_s: int = 768, h_s: int = 16, d_s: int = 48, c_z: int = 256) -> None:
        super().__init__()
        self.num_heads = h_s
        hd = h_s * d_s
        self.adaln = _MockAdaLN(c_s)
        self.norm_z = nn.LayerNorm(c_z, bias=False)
        self.proj_z = nn.Linear(c_z, h_s, bias=False)
        self.proj_q = nn.Linear(c_s, hd, bias=True)
        self.proj_k = nn.Linear(c_s, hd, bias=False)
        self.proj_v = nn.Linear(c_s, hd, bias=False)
        self.proj_g = nn.Linear(c_s, hd, bias=False)
        self.proj_o = nn.Linear(hd, c_s, bias=False)
        self.og = nn.Linear(c_s, c_s, bias=True)


class _MockDiffTrans(nn.Module):
    def __init__(self, c_s: int = 768, tf: int = 2) -> None:
        super().__init__()
        self.adaln = _MockAdaLN(c_s)
        self.fc1 = nn.Linear(c_s, c_s * tf, bias=False)
        self.fc2 = nn.Linear(c_s, c_s * tf, bias=False)
        self.fc3 = nn.Linear(c_s * tf, c_s, bias=False)
        self.og = nn.Linear(c_s, c_s, bias=True)


class _MockDiffusionTransformer(nn.Module):
    def __init__(self, n_blocks: int = 12, c_s: int = 768, h_s: int = 16, d_s: int = 48, c_z: int = 256) -> None:
        super().__init__()
        blocks = []
        for _ in range(n_blocks):
            blk = nn.Module()
            blk.attention = _MockDiffAttn(c_s, h_s, d_s, c_z)
            blk.transition = _MockDiffTrans(c_s, 2)
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)
        self.orig_called = 0

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor, z: torch.Tensor, seq_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.orig_called += 1
        return a


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch ESMC math contract tests
# ---------------------------------------------------------------------------


def test_esmc_full_dim_qkln_vs_per_head_and_rope_oracle():
    torch.manual_seed(42)
    bsz, seq_len, d, n_heads, ff = 2, 11, 128, 2, 256
    layers = _make_esmc_weights(1, d=d, ff=ff, dtype=torch.float32, seed=7)
    cfg = EsmcConfig(n_layers=1, d_model=d, n_heads=n_heads, ff_hidden=ff, residue_scaling_factor=1.0)
    x = torch.randn(bsz, seq_len, d)

    out_ref, hiddens = esmc_transformer_stack_ref(x, layers, cfg, collect_all_hidden=True)
    oracle_full = _esmc_block_oracle(x, layers[0], n_heads, 1.0, per_head_qkln=False)
    oracle_per_head = _esmc_block_oracle(x, layers[0], n_heads, 1.0, per_head_qkln=True)

    assert hiddens is not None and len(hiddens) == 2
    torch.testing.assert_close(hiddens[0], x, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_ref, oracle_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hiddens[1], oracle_full, atol=1e-5, rtol=1e-5)
    # Verify full-dim QK-LN is genuinely distinct from per-head QK-LN.
    assert (oracle_full - oracle_per_head).abs().max().item() > 1e-3


def test_esmc_multichain_sequence_id_isolation_and_pad_safety():
    torch.manual_seed(123)
    bsz, seq_len, d, n_heads, ff = 2, 12, 128, 2, 256
    layers = _make_esmc_weights(3, d=d, ff=ff, dtype=torch.float32, seed=9)
    cfg = EsmcConfig(n_layers=3, d_model=d, n_heads=n_heads, ff_hidden=ff)
    x_base = torch.randn(bsz, seq_len, d)

    # Batch 0: chain 0 [0..4], chain 1 [5..8], PAD [9..11]
    # Batch 1: chain 0 [0..6], PAD [7..11]
    sid_i64 = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1],
            [0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int64,
    )
    sid_i32 = sid_i64.to(torch.int32)

    out_i64, _ = esmc_transformer_stack_ref(x_base, layers, cfg, sequence_id=sid_i64)
    out_i32, _ = esmc_transformer_stack_ref(x_base, layers, cfg, sequence_id=sid_i32)
    assert torch.isfinite(out_i64).all()
    torch.testing.assert_close(out_i64, out_i32, atol=0.0, rtol=0.0)

    # Perturb chain 1 and PAD tokens in batch 0 -> chain 0 MUST be bit-identical (0.0 diff)!
    x_pert = x_base.clone()
    x_pert[0, 5:12] += 10.0 * torch.randn_like(x_pert[0, 5:12])
    out_pert, _ = esmc_transformer_stack_ref(x_pert, layers, cfg, sequence_id=sid_i64)
    assert torch.isfinite(out_pert).all()
    assert (out_pert[0, :5] - out_i64[0, :5]).abs().max().item() == 0.0
    assert (out_pert[0, 5:9] - out_i64[0, 5:9]).abs().max().item() > 1e-2

    # Unmasked (sequence_id=None): perturbing token 11 MUST affect token 0.
    out_unmasked_a, _ = esmc_transformer_stack_ref(x_base, layers, cfg, sequence_id=None)
    out_unmasked_b, _ = esmc_transformer_stack_ref(x_pert, layers, cfg, sequence_id=None)
    assert (out_unmasked_b[0, :5] - out_unmasked_a[0, :5]).abs().max().item() > 1e-3


def test_esmc_residue_scaling_factor_presets():
    c300 = EsmcConfig(n_layers=30, d_model=960, n_heads=15, ff_hidden=2560)
    c600 = EsmcConfig(n_layers=36, d_model=1152, n_heads=18, ff_hidden=3072)
    c6b = EsmcConfig(n_layers=80, d_model=2560, n_heads=40, ff_hidden=6912)
    assert math.isclose(c300.residue_scaling_factor, math.sqrt(30.0 / 36.0), rel_tol=1e-7)
    assert math.isclose(c600.residue_scaling_factor, 1.0, rel_tol=1e-7)
    assert math.isclose(c6b.residue_scaling_factor, 1.490711985, rel_tol=1e-7)


def test_esmc_frozen_weight_autograd_dx_in_parity_and_bf16_fp32_res():
    torch.manual_seed(2026)
    bsz, seq_len, d, n_heads, ff, n_layers = 2, 10, 128, 2, 256, 4
    cfg = EsmcConfig(n_layers=n_layers, d_model=d, n_heads=n_heads, ff_hidden=ff)
    sid = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, -1, -1], [0, 0, 0, 0, 0, 0, 0, 0, 0, -1]], dtype=torch.int64)
    x0 = torch.randn(bsz, seq_len, d)
    upstream = torch.randn_like(x0)

    # 1) Exact FP32 parity against direct autograd oracle.
    layers_f32 = _make_esmc_weights(n_layers, d=d, ff=ff, dtype=torch.float32, seed=11)
    x_fn = x0.clone().requires_grad_(True)
    y_fn = EsmcAutogradFunction.apply(x_fn, sid, tuple(layers_f32), cfg, True)
    (dx_fn,) = torch.autograd.grad(y_fn, x_fn, grad_outputs=upstream)

    x_ref = x0.clone().requires_grad_(True)
    y_ref, _ = esmc_transformer_stack_ref(x_ref, layers_f32, cfg, sequence_id=sid, fp32_residual=True)
    (dx_ref,) = torch.autograd.grad(y_ref, x_ref, grad_outputs=upstream)

    torch.testing.assert_close(y_fn, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx_fn, dx_ref, atol=1e-5, rtol=1e-5)

    # 2) BF16 weights + FP32 residual stream must preserve dx_in cosine >= 0.995 vs FP32!
    layers_bf16 = [
        EsmcLayerWeights(
            lw.attn_ln_w, lw.attn_ln_b, lw.w_qkv.bfloat16(), lw.q_ln_w, lw.k_ln_w,
            lw.w_o.bfloat16(), lw.ffn_ln_w, lw.ffn_ln_b, lw.w_12.bfloat16(), lw.w_3.bfloat16(),
        )
        for lw in layers_f32
    ]
    x_bf = x0.clone().requires_grad_(True)
    y_bf = EsmcAutogradFunction.apply(x_bf, sid, tuple(layers_bf16), cfg, True)
    (dx_bf,) = torch.autograd.grad(y_bf, x_bf, grad_outputs=upstream)
    cos = F.cosine_similarity(dx_bf.flatten(), dx_ref.flatten(), dim=0).item()
    assert cos >= 0.995, f"Expected BF16-weight/FP32-res dx_in cosine >= 0.995, got {cos}"


# ---------------------------------------------------------------------------
# 2. Full zero-patch / unpatch integration tests across all 4 hooks
# ---------------------------------------------------------------------------


def _install_mock_module(monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict[str, object]) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            pkg = types.ModuleType(parent)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------------------
# 3. Static C-ABI header & CPU engine layout/validation tests
# ---------------------------------------------------------------------------


def test_c_abi_header_pure_c99_c11_cpp20_and_layout_probe(tmp_path: Path):
    # Verify ZERO framework/CUDA headers leaked into pure-C header or engine hpp.
    for path in (ESMC_HEADER, ESMC_ENGINE_HPP):
        txt = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in txt
        for forbidden in ("#include <cuda", "#include <torch", "#include <pybind11", "#include <xla", "#include <jax"):
            assert forbidden not in txt, f"Forbidden include {forbidden!r} in {path}"

    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    cxx = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
    if cc is None or cxx is None:
        pytest.skip("No C/C++ compiler available")

    # C99 and C11 strict compile checks on afm_esmc_api.h.
    c_src = tmp_path / "abi_check.c"
    c_src.write_text('#include "afm_esmc_api.h"\nint main(void){return (int)AFM_ESMC_API_VERSION-1;}\n', encoding="utf-8")
    inc = f"-I{ESMC_HEADER.parent}"
    for std in ("-std=c99", "-std=c11"):
        r = subprocess.run([cc, std, "-Wall", "-Wextra", "-Werror", inc, "-fsyntax-only", str(c_src)], capture_output=True, text=True)
        assert r.returncode == 0, f"{std} compile failed:\n{r.stderr}"

    # C++20 compile + execute probe against esmc_engine.cpp (-DTC2_HAS_CUDA=0).
    cpp_src = tmp_path / "engine_probe.cpp"
    cpp_src.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include "afm_esmc_api.h"

int main() {
  assert(afm_esmc_api_version() == 1u);

  AfmEsmcConfig cfg{};
  cfg.struct_bytes = sizeof(AfmEsmcConfig);
  cfg.arch_id = 120u;
  cfg.n_layers = AFM_ESMC_6B_N_LAYERS;
  cfg.d_model = AFM_ESMC_6B_D_MODEL;
  cfg.n_heads = AFM_ESMC_6B_N_HEADS;
  cfg.head_dim = AFM_ESMC_HEAD_DIM;
  cfg.ff_hidden = AFM_ESMC_6B_FF_HIDDEN;
  cfg.batch_size = 4u;
  cfg.seq_len = 127u;
  cfg.fp8_weight_mode = AFM_ESMC_FP8_OFF;
  cfg.seq_id_kind = AFM_ESMC_SEQID_I64;
  cfg.collect_all_hidden = 1u;
  cfg.save_for_bwd = 1u;
  cfg.residue_scaling_factor_f32 = std::sqrt(80.0f / 36.0f);
  cfg.rope_base_f32 = 10000.0f;
  cfg.ln_eps_f32 = 1e-5f;
  cfg.attn_ln_has_bias = 1u;
  cfg.ffn_ln_has_bias = 1u;

  AfmEsmcSizes sz_bf16{};
  assert(afm_esmc_query_sizes(&cfg, &sz_bf16) == AFM_ESMC_OK);
  assert(sz_bf16.slab_bytes % AFM_ESMC_ALIGN == 0);
  assert(sz_bf16.fwd_scratch_bytes % AFM_ESMC_ALIGN == 0);
  assert(sz_bf16.bwd_scratch_bytes % AFM_ESMC_ALIGN == 0);
  assert(sz_bf16.bwd_tape_bytes > 0);
  // ESMC-6B PLM B=4, L=127 compact boundary tape must be strictly < 2.5 GiB!
  const uint64_t kMaxTape = (25ULL << 30) / 10ULL;
  assert(sz_bf16.bwd_tape_bytes < kMaxTape);

  // FP8 E4M3 weight mode on sm_120a must nearly halve weight slab bytes!
  AfmEsmcConfig cfg_fp8 = cfg;
  cfg_fp8.fp8_weight_mode = AFM_ESMC_FP8_WEIGHT_E4M3;
  AfmEsmcSizes sz_fp8{};
  assert(afm_esmc_query_sizes(&cfg_fp8, &sz_fp8) == AFM_ESMC_OK);
  assert(sz_fp8.slab_bytes * 2ULL < sz_bf16.slab_bytes + (64ULL << 20));

  // FP8 E4M3 weight mode on sm_80 must fall back cleanly to BF16 slab size!
  AfmEsmcConfig cfg_sm80 = cfg_fp8;
  cfg_sm80.arch_id = 80u;
  AfmEsmcSizes sz_sm80{};
  assert(afm_esmc_query_sizes(&cfg_sm80, &sz_sm80) == AFM_ESMC_OK);
  assert(sz_sm80.slab_bytes == sz_bf16.slab_bytes);

  // ESMC-300M & ESMC-600M sizing checks.
  cfg.n_layers = AFM_ESMC_300M_N_LAYERS;
  cfg.d_model = AFM_ESMC_300M_D_MODEL;
  cfg.n_heads = AFM_ESMC_300M_N_HEADS;
  cfg.ff_hidden = AFM_ESMC_300M_FF_HIDDEN;
  cfg.residue_scaling_factor_f32 = std::sqrt(30.0f / 36.0f);
  AfmEsmcSizes sz300{};
  assert(afm_esmc_query_sizes(&cfg, &sz300) == AFM_ESMC_OK);

  cfg.n_layers = AFM_ESMC_600M_N_LAYERS;
  cfg.d_model = AFM_ESMC_600M_D_MODEL;
  cfg.n_heads = AFM_ESMC_600M_N_HEADS;
  cfg.ff_hidden = AFM_ESMC_600M_FF_HIDDEN;
  cfg.residue_scaling_factor_f32 = 1.0f;
  AfmEsmcSizes sz600{};
  assert(afm_esmc_query_sizes(&cfg, &sz600) == AFM_ESMC_OK);
  assert(sz300.slab_bytes < sz600.slab_bytes && sz600.slab_bytes < sz_bf16.slab_bytes);

  // Invalid config rejections.
  AfmEsmcConfig bad = cfg;
  bad.d_model = 961u;
  assert(afm_esmc_query_sizes(&bad, &sz600) == AFM_ESMC_ERR_INVALID_ARG);
  bad = cfg;
  bad.head_dim = 32u;
  assert(afm_esmc_query_sizes(&bad, &sz600) == AFM_ESMC_ERR_INVALID_ARG);
  bad = cfg;
  bad.struct_bytes = 0u;
  assert(afm_esmc_query_sizes(&bad, &sz600) == AFM_ESMC_ERR_INVALID_ARG);
  bad = cfg;
  bad.arch_id = 70u;
  assert(afm_esmc_query_sizes(&bad, &sz600) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);

  std::cout << "ESMC6B_BF16_SLAB=" << sz_bf16.slab_bytes
            << " ESMC6B_FP8_SLAB=" << sz_fp8.slab_bytes
            << " ESMC6B_TAPE_B4L127=" << sz_bf16.bwd_tape_bytes << "\n";
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "engine_probe"
    r = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0", inc, str(ESMC_ENGINE_CPP), str(cpp_src), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"C++20 engine compile failed:\n{r.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"engine_probe failed:\n{run.stdout}\n{run.stderr}"
    assert "ESMC6B_BF16_SLAB=" in run.stdout
