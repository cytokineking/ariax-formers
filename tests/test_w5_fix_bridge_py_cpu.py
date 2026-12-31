# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression suite for W5-FIX-BRIDGE-PY (Wave 5 pre-GPU audit fixes).

Covers every finding assigned to W5-FIX-BRIDGE-PY:
  1. Part 1 P0-04 / Part 2 P0-03 / P0-04: bridge validation contracts (square pair,
     C>0 div-by-0 guard, exact scalar types & shapes, same-device placement),
     BoltzGen BF16 projection / FP32 norm packing under inference_mode(False),
     FP32 Miniformer single-path preservation, and broadcast conditioning expansion.
  2. Part 1 P1-06 / Part 2 P1-07: batched mask inference/canonicalization and
     single-sided LN offset enablement.
  3. Part 1 P1-07: Miniformer h_z_trans/h_s_trans == 0 inference & validation.
  4. Part 1 P1-10 / P1-12 / P1-13: Pairformer vram_budget_bytes wiring, ESMC
     arch_id device validation, and ConditionedTransition 16B alignment/fallback.
  5. Part 2 P1-08: Miniformer Python fallback uses only pair_mask for TriMul and
     upstream additive attention penalty on fully masked rows.
  6. Part 2 P1-09: use_qk_norm=True rejection and first-use verify=True
     auto-reversion across ALL 4 BoltzGen convert() branches.
  7. Part 2 P1-10: extra_attn_bias explicit `is not None` check and
     MiniTriangularUpdate(x=..., mask=...) parameter name preservation.
  8. Part 2 P1-11 / P1-12: capture-mode verification bypass (zero .item() syncs)
     and nonfinite reference/metric rejection in _check_parity_tensor.
  9. Part 2 P1-13: non-InferenceTensor workspace allocation on cold verify=False
     under torch.inference_mode() + safe save_for_backward().
 10. Part 2 P1-14: GC cycle-free weakref collection across convert() and
     boltzgen plugin weak registries.
"""
from __future__ import annotations

import gc
import importlib
import inspect
import math
import weakref

import pytest
import torch
import torch.nn as nn

from ariax_formers.core.paths import csrc_root
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.torch import ops as torch_ops
afm_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch.graphs import capture_guard
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


# ---------------------------------------------------------------------------
# Minimal realistic mock BoltzGen modules (mirrors real upstream signatures)
# ---------------------------------------------------------------------------


class _MockSwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(b) * a


class _MockAdaLN(nn.Module):
    def __init__(self, c_a: int, c_cond: int):
        super().__init__()
        self.a_norm = nn.LayerNorm(c_a, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(c_cond, bias=False)
        self.s_scale = nn.Linear(c_cond, c_a, bias=True)
        self.s_bias = nn.Linear(c_cond, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.s_scale(self.s_norm(s))) * self.a_norm(a) + self.s_bias(self.s_norm(s))


class ConditionedTransitionBlock(nn.Module):
    def __init__(self, c_a: int = 16, c_cond: int = 16, exp: int = 2):
        super().__init__()
        inner = c_a * exp
        self.adaln = _MockAdaLN(c_a, c_cond)
        self.swish_gate = nn.Sequential(nn.Linear(c_a, 2 * inner, bias=False), _MockSwiGLU())
        self.a_to_b = nn.Linear(c_a, inner, bias=False)
        self.b_to_a = nn.Linear(inner, c_a, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(c_cond, c_a, bias=True), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_t = self.adaln(a, s)
        b = self.swish_gate(a_t) * self.a_to_b(a_t)
        return self.output_projection(s) * self.b_to_a(b)


class MiniTriangularUpdate(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.norm_in = nn.LayerNorm(dim)
        self.p_in = nn.Linear(dim, dim, bias=False)
        self.g_in = nn.Linear(dim, dim, bias=False)
        self.norm_out = nn.LayerNorm(dim // 2)
        self.p_out = nn.Linear(dim // 2, dim, bias=False)
        self.g_out = nn.Linear(dim // 2, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm_in(x)
        h = self.p_in(h) * torch.sigmoid(self.g_in(h))
        if mask is not None:
            m = mask.unsqueeze(0) if mask.ndim == 2 else mask
            h = h * m.to(dtype=h.dtype).unsqueeze(-1)
        a1, b1, a2, b2 = torch.chunk(h.float(), 4, dim=-1)
        x1 = torch.einsum("bikd,bjkd->bijd", a1, b1)
        x2 = torch.einsum("bkid,bkjd->bijd", a2, b2)
        y = torch.cat((x1, x2), dim=-1).to(dtype=x.dtype)
        y = self.norm_out(y)
        return self.p_out(y) * torch.sigmoid(self.g_out(y))


class _MockSwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.fc3(torch.nn.functional.silu(self.fc1(h)) * self.fc2(h))


class _MockAPB(nn.Module):
    def __init__(self, c_s: int, c_z: int, num_heads: int, *, use_qk_norm: bool = False):
        super().__init__()
        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.use_qk_norm = use_qk_norm
        self.proj_q = nn.Linear(c_s, c_s, bias=True)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.proj_o = nn.Linear(c_s, c_s, bias=False)
        self.proj_z = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, num_heads, bias=False))
        if use_qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_l, _ = s.shape
        q = self.proj_q(s).view(bsz, seq_l, self.num_heads, self.head_dim)
        k = self.proj_k(s).view(bsz, seq_l, self.num_heads, self.head_dim)
        v = self.proj_v(s).view(bsz, seq_l, self.num_heads, self.head_dim)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        bias = self.proj_z(z).permute(0, 3, 1, 2)
        sc = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5) + bias
        if mask is not None:
            mf = mask.float()
            if mf.ndim == 1:
                mf = mf.unsqueeze(0)
            sc = sc + (1.0 - mf[:, None, None, :]) * (-1e6)
        pr = torch.softmax(sc, dim=-1)
        out = torch.matmul(pr, v).transpose(1, 2).reshape(bsz, seq_l, self.c_s)
        return self.proj_o(out * torch.sigmoid(self.proj_g(s)))


class _MockMiniformerLayer(nn.Module):
    def __init__(self, c_s: int, c_z: int, num_heads: int, *, use_qk_norm: bool = False):
        super().__init__()
        self.triangular = MiniTriangularUpdate(c_z)
        self.transition_z = _MockSwiGLUFFN(c_z, c_z * 2)
        self.pre_norm_s = nn.LayerNorm(c_s)
        self.attention = _MockAPB(c_s, c_z, num_heads, use_qk_norm=use_qk_norm)
        self.transition_s = _MockSwiGLUFFN(c_s, c_s * 2)
        self.s_post_norm = nn.Identity()

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None, pair_mask: torch.Tensor | None = None):
        z = z + self.triangular(z, mask=pair_mask)
        z = z + self.transition_z(z)
        sn = self.pre_norm_s(s.float())
        sf = s.float() + self.attention(sn, z.float(), mask=mask.float() if mask is not None else None)
        sf = sf + self.transition_s(sf)
        sf = self.s_post_norm(sf)
        return sf, z


class MiniformerModule(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 16, num_heads: int = 4, *, use_qk_norm: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([_MockMiniformerLayer(c_s, c_z, num_heads, use_qk_norm=use_qk_norm)])

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None, pair_mask: torch.Tensor | None = None):
        for layer in self.layers:
            s, z = layer(s, z, mask=mask, pair_mask=pair_mask)
        return s, z


class _MockMiniformerNoSeqLayer(nn.Module):
    def __init__(self, c_z: int):
        super().__init__()
        self.triangular = MiniTriangularUpdate(c_z)
        self.transition_z = _MockSwiGLUFFN(c_z, c_z * 2)
        self.z_post_norm = nn.Identity()

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        z = z + self.triangular(z, mask=pair_mask)
        z = z + self.transition_z(z)
        return self.z_post_norm(z)


class MiniformerNoSeqModule(nn.Module):
    def __init__(self, c_z: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([_MockMiniformerNoSeqLayer(c_z)])

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            z = layer(z, pair_mask=pair_mask)
        return z


def _init_frozen(mod: nn.Module, seed: int = 7, scale: float = 0.08) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if p.ndim == 2:
                p.copy_(torch.randn(p.shape, generator=g) * scale)
            elif p.ndim == 1 and "bias" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            elif p.ndim == 1:
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.02)
            p.requires_grad_(False)
    return mod.eval()


# Minimal mock Pairformer (for capture bypass, inference_mode ws, and GC tests)
class _MockTriMul(nn.Module):
    def __init__(self, c_z: int, *, outgoing: bool):
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.LayerNorm(c_z)
        self.norm_out = nn.LayerNorm(c_z)
        self.proj_a_in = nn.Linear(c_z, c_z, bias=False)
        self.proj_a_gate = nn.Linear(c_z, c_z, bias=False)
        self.proj_b_in = nn.Linear(c_z, c_z, bias=False)
        self.proj_b_gate = nn.Linear(c_z, c_z, bias=False)
        self.proj_out = nn.Linear(c_z, c_z, bias=False)
        self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zf = self.norm_in(z.float())
        a = torch.nn.functional.linear(zf, self.proj_a_in.weight.float()) * torch.sigmoid(torch.nn.functional.linear(zf, self.proj_a_gate.weight.float()))
        b = torch.nn.functional.linear(zf, self.proj_b_in.weight.float()) * torch.sigmoid(torch.nn.functional.linear(zf, self.proj_b_gate.weight.float()))
        pm = mask.float().unsqueeze(-1)
        a, b = a * pm, b * pm
        tri = torch.einsum("...ikc,...jkc->...ijc", a, b) if self.outgoing else torch.einsum("...kic,...kjc->...ijc", a, b)
        tri = self.norm_out(tri)
        return (torch.nn.functional.linear(tri, self.proj_out.weight.float()) * torch.sigmoid(torch.nn.functional.linear(zf, self.proj_out_gate.weight.float()))).to(z.dtype)


class _MockTriAttn(nn.Module):
    def __init__(self, c_z: int, h: int, d: int, *, ending: bool):
        super().__init__()
        self.h, self.d, self.ending = h, d, ending
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.linear_g = nn.Linear(c_z, h * d, bias=False)
        self.linear_b = nn.Linear(c_z, h, bias=False)
        self.linear_o = nn.Linear(h * d, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zw = z.transpose(-3, -2) if self.ending else z
        pm = mask.float().transpose(-2, -1) if self.ending else mask.float()
        zf = self.layer_norm(zw.float())
        lead, seq_l = zf.shape[:-3], zf.shape[-2]
        q = torch.nn.functional.linear(zf, self.linear_q.weight.float()).reshape(*lead, seq_l, seq_l, self.h, self.d)
        k = torch.nn.functional.linear(zf, self.linear_k.weight.float()).reshape(*lead, seq_l, seq_l, self.h, self.d)
        v = torch.nn.functional.linear(zf, self.linear_v.weight.float()).reshape(*lead, seq_l, seq_l, self.h, self.d)
        g = torch.sigmoid(torch.nn.functional.linear(zf, self.linear_g.weight.float())).reshape(*lead, seq_l, seq_l, self.h, self.d)
        b = torch.nn.functional.linear(zf, self.linear_b.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        sc = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (self.d ** -0.5) + b.unsqueeze(-4)
        sc = sc.masked_fill((pm == 0).unsqueeze(-2).unsqueeze(-2), -1e9)
        pr = torch.softmax(sc, dim=-1)
        out = torch.einsum("...ihqk,...ikhd->...iqhd", pr, v) * g
        out = torch.nn.functional.linear(out.reshape(*lead, seq_l, seq_l, self.h * self.d), self.linear_o.weight.float())
        return (out.transpose(-3, -2) if self.ending else out).to(z.dtype)


class _MockSwiGLUTrans(nn.Module):
    def __init__(self, c: int, tf: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.fc1 = nn.Linear(c, c * tf, bias=False)
        self.fc2 = nn.Linear(c, c * tf, bias=False)
        self.fc3 = nn.Linear(c * tf, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = self.norm(x.float())
        return torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(xf, self.fc1.weight.float()))
            * torch.nn.functional.linear(xf, self.fc2.weight.float()),
            self.fc3.weight.float(),
        ).to(x.dtype)


class _MockPairOnlyBlock(nn.Module):
    def __init__(self, c_z: int = 64, h: int = 2, d: int = 32):
        super().__init__()
        self.tri_mul_out = _MockTriMul(c_z, outgoing=True)
        self.tri_mul_in = _MockTriMul(c_z, outgoing=False)
        self.tri_att_start = _MockTriAttn(c_z, h, d, ending=False)
        self.tri_att_end = _MockTriAttn(c_z, h, d, ending=True)
        self.pair_transition = _MockSwiGLUTrans(c_z, tf=2)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.tri_att_start(z, pair_mask)
        z = z + self.tri_att_end(z, pair_mask)
        z = z + self.pair_transition(z)
        return z


class _MockPairOnlyStack(nn.Module):
    def __init__(self, c_z: int = 64):
        super().__init__()
        self.layers = nn.ModuleList([_MockPairOnlyBlock(c_z)])

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        if pair_mask is None:
            pair_mask = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device)
        for layer in self.layers:
            z = layer(z, pair_mask)
        return z


# ---------------------------------------------------------------------------
# 1. C++ bridge validation invariants (P0-04, P1-06, P1-07, P1-10, P1-12, P1-13)
# ---------------------------------------------------------------------------


def test_bridge_cpp_validation_and_wiring_invariants():
    src = (csrc_root() / "torch_ext" / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    # P0-04: square pair dims, positive C_a/C_cond/n_tok before div, s_cond token match, strict BF16/FP32.
    assert "seq_len >= 1 && seq_len == seq_len2" in src
    assert "c_a > 0" in src and "c_cond > 0" in src
    assert src.index('TORCH_CHECK(c_a > 0') < src.index("a_in.numel() / c_a")
    assert "s_cond.sizes().slice(0, s_cond.dim() - 1) == a_in.sizes().slice(0, a_in.dim() - 1)" in src
    assert "checked_bf16_2d(w_p_in" in src
    assert "checked_bf16_2d(adaln_scale_w" in src
    assert 'check_cuda_bf16(s_in, "s_in", dev_idx)' in src
    # P1-06: batched masks canonicalization + either LN offset enables has_offset.
    assert "canonicalize_boltzgen_masks(" in src
    assert "cfg.batched_masks = batched_masks;" in src
    assert "cfg.has_offset = (has_ln_in_b || has_ln_out_b) ? 1u : 0u;" in src
    assert "any_offset = any_offset ||" in src
    # P1-07: infer H_z_trans / H_s_trans from output projections & reject zero.
    assert 'tz_w_out_t.size(1)' in src and 'ts_w_out_t.size(1)' in src
    assert "eff_h_z_trans > 0" in src and "!has_single || eff_h_s_trans > 0" in src
    # P1-10: vram_budget_bytes wired via afm_pf_set_vram_budget_bytes.
    assert "afm_pf_set_vram_budget_bytes(&cfg, static_cast<uint64_t>(vram_budget_bytes));" in src
    # P1-12: ESMC arch_id validated against active CUDA device arch.
    assert "resolve_and_validate_esmc_arch_id(" in src
    assert "does not match active CUDA device SM arch" in src
    # P1-13: 16-byte pointer alignment guard / fallback scratch in ConditionedTransition.
    assert "ensure_aligned16_bf16(" in src
    assert "scratch_bytes_need = 3ULL * ca_b + cc_b + 4ULL * h_b;" in src


# ---------------------------------------------------------------------------
# 2. BoltzGen BF16 packing, FP32 single path, and broadcast conditioning
# ---------------------------------------------------------------------------


def test_boltzgen_extractors_pack_bf16_proj_and_preserve_f32_norms_under_inference_mode():
    tm = _init_frozen(MiniTriangularUpdate(16))
    ctb = _init_frozen(ConditionedTransitionBlock(16, 16, exp=2))
    mf = _init_frozen(MiniformerModule(16, 16, 4))

    with torch.inference_mode():
        wt_tm = bg_plugin._extract_boltzgen_mini_trimul_tensors(tm, proj_dtype=torch.bfloat16)
        wt_ctb = bg_plugin._extract_boltzgen_cond_trans_tensors(ctb, proj_dtype=torch.bfloat16)
        _meta, layers_mf = bg_plugin._extract_boltzgen_miniformer_spec_and_layers(mf, proj_dtype=torch.bfloat16)

    for k in ("w_p_in", "w_g_in", "w_p_out", "w_g_out"):
        assert wt_tm[k].dtype == torch.bfloat16 and not wt_tm[k].is_inference()
    for k in ("ln_in_s", "ln_in_b", "ln_out_s", "ln_out_b"):
        assert wt_tm[k].dtype == torch.float32 and not wt_tm[k].is_inference()

    for k in ("adaln_scale_w", "adaln_bias_w", "w_swish", "w_ab", "w_ba", "og_w"):
        assert wt_ctb[k].dtype == torch.bfloat16 and not wt_ctb[k].is_inference()
    for k in ("adaln_s_ln_s", "adaln_scale_b", "og_b"):
        assert wt_ctb[k].dtype == torch.float32 and not wt_ctb[k].is_inference()

    ld0 = layers_mf[0]
    for k in ("tm_w_p_in", "tm_w_g_in", "tm_w_p_out", "tm_w_g_out", "tz_w_ab", "tz_w_out", "apb_z_proj_w", "apb_w_qkvg", "apb_o_w", "ts_w_ab", "ts_w_out"):
        assert ld0[k].dtype == torch.bfloat16 and not ld0[k].is_inference()
    for k in ("tm_ln_in_s", "tm_ln_in_b", "tz_ln_s", "apb_ln_s_s", "apb_ln_z_s", "apb_q_b", "ts_ln_s"):
        assert ld0[k].dtype == torch.float32 and not ld0[k].is_inference()


def test_boltzgen_ops_dtype_gate_non_square_guard_and_broadcast_expansion(monkeypatch: pytest.MonkeyPatch):
    captured: list[tuple[str, tuple]] = []

    class _FakeExt:
        def afm_torch_boltzgen_mini_trimul_fwd(self, *args):
            captured.append(("mtm", args))
            return torch.zeros_like(args[0])

        def afm_torch_boltzgen_cond_trans_fwd(self, *args):
            captured.append(("ct", args))
            return torch.zeros_like(args[0])

        def afm_torch_boltzgen_miniformer_fwd(self, *args):
            captured.append(("mf", args))
            return torch.zeros_like(args[0]), torch.zeros_like(args[1])

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _FakeExt())
    monkeypatch.setattr(torch_ops, "_record_native_pf_hit", lambda *_a, **_k: None)

    ws = torch.empty((256,), dtype=torch.uint8)
    ef = torch.empty((0,), dtype=torch.float32)
    eu8 = torch.empty((0,), dtype=torch.uint8)
    eb = torch.empty((0,), dtype=torch.bfloat16)

    # Non-square MiniTriMul must NOT dispatch to native ext.
    tm = _init_frozen(MiniTriangularUpdate(16))
    wt_tm_bf = bg_plugin._extract_boltzgen_mini_trimul_tensors(tm, proj_dtype=torch.bfloat16)
    wt_tm_f32 = bg_plugin._extract_boltzgen_mini_trimul_tensors(tm, proj_dtype=None)
    z_ns = torch.randn(1, 6, 4, 16, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        torch_ops.boltzgen_mini_trimul_fwd(
            z_ns, wt_tm_bf["ln_in_s"], wt_tm_bf["ln_in_b"], wt_tm_bf["w_p_in"], wt_tm_bf["w_g_in"],
            wt_tm_bf["ln_out_s"], wt_tm_bf["ln_out_b"], wt_tm_bf["w_p_out"], wt_tm_bf["w_g_out"],
            eu8, eu8, ws, 8, False, 1e-5, 1e-5,
        )
    assert len(captured) == 0

    # FP32 projection weights with BF16 activation must NOT dispatch to native BF16 kernel.
    z_sq = torch.randn(1, 4, 4, 16, dtype=torch.bfloat16)
    torch_ops.boltzgen_mini_trimul_fwd(
        z_sq, wt_tm_f32["ln_in_s"], wt_tm_f32["ln_in_b"], wt_tm_f32["w_p_in"], wt_tm_f32["w_g_in"],
        wt_tm_f32["ln_out_s"], wt_tm_f32["ln_out_b"], wt_tm_f32["w_p_out"], wt_tm_f32["w_g_out"],
        eu8, eu8, ws, 8, False, 1e-5, 1e-5,
    )
    assert len(captured) == 0

    # Properly packed BF16 projections + FP32 norms DO dispatch.
    torch_ops.boltzgen_mini_trimul_fwd(
        z_sq, wt_tm_bf["ln_in_s"], wt_tm_bf["ln_in_b"], wt_tm_bf["w_p_in"], wt_tm_bf["w_g_in"],
        wt_tm_bf["ln_out_s"], wt_tm_bf["ln_out_b"], wt_tm_bf["w_p_out"], wt_tm_bf["w_g_out"],
        eu8, eu8, ws, 8, False, 1e-5, 1e-5,
    )
    assert len(captured) == 1 and captured[0][0] == "mtm"
    captured.clear()

    # Broadcast conditioning s=(1, 1, 16) expands explicitly to (1, 12, 16) before native call.
    ctb = _init_frozen(ConditionedTransitionBlock(16, 16, exp=2))
    wt_ct_bf = bg_plugin._extract_boltzgen_cond_trans_tensors(ctb, proj_dtype=torch.bfloat16)
    a = torch.randn(1, 12, 16, dtype=torch.bfloat16)
    s_bc = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    torch_ops.boltzgen_cond_trans_fwd(
        a, s_bc, wt_ct_bf["adaln_s_ln_s"], wt_ct_bf["adaln_scale_w"], wt_ct_bf["adaln_scale_b"],
        wt_ct_bf["adaln_bias_w"], wt_ct_bf["w_swish"], wt_ct_bf["w_ab"], wt_ct_bf["w_ba"],
        wt_ct_bf["og_w"], wt_ct_bf["og_b"], eb, ef, ef, ws, 1e-5, 1e-5, 1e-5,
    )
    assert len(captured) == 1 and captured[0][0] == "ct"
    assert tuple(captured[0][1][1].shape) == (1, 12, 16)
    assert captured[0][1][1].is_contiguous()
    captured.clear()

    # Incompatible conditioning shape falls back cleanly without hitting native ext.
    s_bad = torch.randn(2, 12, 16, dtype=torch.bfloat16)
    assert torch_ops._expand_bg_cond_to_tokens(a, s_bad) is None
    out_bad = torch_ops.boltzgen_cond_trans_fwd(
        a, s_bad, wt_ct_bf["adaln_s_ln_s"], wt_ct_bf["adaln_scale_w"], wt_ct_bf["adaln_scale_b"],
        wt_ct_bf["adaln_bias_w"], wt_ct_bf["w_swish"], wt_ct_bf["w_ab"], wt_ct_bf["w_ba"],
        wt_ct_bf["og_w"], wt_ct_bf["og_b"], eb, ef, ef, ws, 1e-5, 1e-5, 1e-5,
    )
    assert len(captured) == 0 and tuple(out_bad.shape) == (2, 12, 16)

    # Miniformer with BF16 z and FP32 s preserves FP32 s_out and NEVER calls native BF16 kernel!
    mf = _init_frozen(MiniformerModule(16, 16, 4))
    meta, layers_bf = bg_plugin._extract_boltzgen_miniformer_spec_and_layers(mf, proj_dtype=torch.bfloat16)
    s_f32 = torch.randn(1, 4, 16, dtype=torch.float32)
    z_bf16 = torch.randn(1, 4, 4, 16, dtype=torch.bfloat16)
    s_out, z_out = torch_ops.boltzgen_miniformer_fwd(
        s_f32, z_bf16, layers_bf, eu8, eu8, ws,
        c_mid=meta["c_mid"], h_s=meta["h_s"], d_s=meta["d_s"],
        h_z_trans=meta["h_z_trans"], h_s_trans=meta["h_s_trans"],
        has_single=True, has_s_to_z=False, has_s_post_norm=False, has_z_post_norm=False,
        is_swiglu=True, has_q_bias=True, has_go_bias=False, eps=1e-5,
    )
    assert len(captured) == 0
    assert s_out.dtype == torch.float32
    assert z_out.dtype == torch.bfloat16

    # Check patch_boltzgen_miniformer fails open by default on mixed BF16 z / FP32 s to preserve FP32 single precision.
    called_orig = {"n": 0}

    def _spy_fwd(s, z, mask=None, pair_mask=None):
        called_orig["n"] += 1
        return s.float() + 0.0, z.clone()

    mf.forward = _spy_fwd  # type: ignore[method-assign]
    bg_plugin.patch_boltzgen_miniformer(mf)
    try:
        so2, zo2 = mf(s_f32, z_bf16, None, None)
        assert called_orig["n"] == 1 and so2.dtype == torch.float32 and zo2.dtype == torch.bfloat16
    finally:
        bg_plugin.unpatch_module(mf)

    # Check patch_boltzgen_cond_trans handles broadcast s=(1, 1, 16) cleanly.
    ctb_p = _init_frozen(ConditionedTransitionBlock(16, 16, exp=2))
    ref_bc = ctb_p(a.float(), s_bc.float())
    bg_plugin.patch_boltzgen_cond_trans(ctb_p)
    try:
        got_bc = ctb_p(a.float(), s_bc.float())
        assert (got_bc - ref_bc).abs().max().item() < 1e-5
    finally:
        bg_plugin.unpatch_module(ctb_p)


# ---------------------------------------------------------------------------
# 3. Miniformer Python fallback mask semantics (P1-08)
# ---------------------------------------------------------------------------


def test_miniformer_fallback_masks_pair_only_trimul_and_additive_attn_penalty():
    torch.manual_seed(3)
    mf = _init_frozen(MiniformerModule(16, 16, 4))
    meta, layers_d = bg_plugin._extract_boltzgen_miniformer_spec_and_layers(mf)
    ws = torch.empty((256,), dtype=torch.uint8)
    s = torch.randn(2, 4, 16)
    z = torch.randn(2, 4, 4, 16)
    # Different masks per batch item, with row 1 of batch 1 fully masked in seq_mask.
    sm = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    pm = torch.ones(2, 4, 4)
    pm[0, 3, :] = 0.0
    pm[1, :, 2] = 0.0

    # Reference directly runs upstream mock where TriMul sees ONLY pm and APB adds (1-sm)*(-1e6).
    ref_s, ref_z = mf(s, z, sm, pm)
    got_s, got_z = torch_ops.boltzgen_miniformer_fwd(
        s, z, layers_d, sm, pm, ws,
        c_mid=meta["c_mid"], h_s=meta["h_s"], d_s=meta["d_s"],
        h_z_trans=meta["h_z_trans"], h_s_trans=meta["h_s_trans"],
        has_single=True, has_s_to_z=False, has_s_post_norm=False, has_z_post_norm=False,
        is_swiglu=True, has_q_bias=True, has_go_bias=False, eps=1e-5,
    )
    assert (got_z - ref_z).abs().max().item() < 1e-5
    assert (got_s - ref_s).abs().max().item() < 1e-5

    # Specifically confirm seq_mask=[1,0] with empty pair_mask does NOT mask TriMul!
    sm_half = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    eu8 = torch.empty((0,), dtype=torch.uint8)
    ref_s2, ref_z2 = mf(s, z, sm_half, None)
    got_s2, got_z2 = torch_ops.boltzgen_miniformer_fwd(
        s, z, layers_d, sm_half, eu8, ws,
        c_mid=meta["c_mid"], h_s=meta["h_s"], d_s=meta["d_s"],
        h_z_trans=meta["h_z_trans"], h_s_trans=meta["h_s_trans"],
        has_single=True, has_s_to_z=False, has_s_post_norm=False, has_z_post_norm=False,
        is_swiglu=True, has_q_bias=True, has_go_bias=False, eps=1e-5,
    )
    assert (got_z2 - ref_z2).abs().max().item() < 1e-5
    assert (got_s2 - ref_s2).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. use_qk_norm=True rejection + BoltzGen verify=True auto-revert (P1-09)
# ---------------------------------------------------------------------------


def test_boltzgen_qk_norm_rejected_and_all_four_verify_auto_revert(monkeypatch: pytest.MonkeyPatch):
    mf_qk = _init_frozen(MiniformerModule(16, 16, 4, use_qk_norm=True))
    assert not bg_plugin.detect_boltzgen_miniformer_module(mf_qk)
    assert not bg_plugin.patch_boltzgen_miniformer(mf_qk).active
    with pytest.raises(ValueError, match="use_qk_norm"):
        bg_plugin._extract_boltzgen_miniformer_spec_and_layers(mf_qk)
    rep_qk = afm_convert.convert(mf_qk, verify=True, cache=TorchWeightSlabCache())
    assert rep_qk.total_converted == 0 and rep_qk.total_rejected == 1

    # Verify ALL 4 BoltzGen branches honor verify=True and auto-revert on mismatch.
    cases = [
        ("mtm", lambda: _init_frozen(MiniTriangularUpdate(16)), "boltzgen_mini_trimul_fwd",
         lambda m: m(torch.randn(1, 4, 4, 16), mask=torch.ones(1, 4, 4))),
        ("ct", lambda: _init_frozen(ConditionedTransitionBlock(16, 16, 2)), "boltzgen_cond_trans_fwd",
         lambda m: m(torch.randn(1, 6, 16), torch.randn(1, 6, 16))),
        ("mfn", lambda: _init_frozen(MiniformerNoSeqModule(16)), "boltzgen_miniformer_fwd",
         lambda m: m(torch.randn(1, 4, 4, 16), torch.ones(1, 4, 4))),
        ("mf", lambda: _init_frozen(MiniformerModule(16, 16, 4)), "boltzgen_miniformer_fwd",
         lambda m: m(torch.randn(1, 4, 16, dtype=torch.bfloat16), torch.randn(1, 4, 4, 16, dtype=torch.bfloat16), torch.ones(1, 4), torch.ones(1, 4, 4))),
    ]
    for name, ctor, op_name, run in cases:
        mod = ctor()
        if name == "mf":
            # Make mock execute cleanly in BF16 so _bad_op triggers numerical mismatch revert.
            orig_mf_fwd = mod.forward
            mod.forward = lambda s, z, mask=None, pair_mask=None, _o=orig_mf_fwd: (
                lambda res: (res[0].to(s.dtype), res[1].to(z.dtype))
            )(_o(s.float(), z.float(), mask=mask, pair_mask=pair_mask))  # type: ignore[method-assign]
        orig_op = getattr(torch_ops, op_name)

        def _bad_op(*args, _orig=orig_op, **kwargs):
            out = _orig(*args, **kwargs)
            if isinstance(out, tuple):
                return (out[0] + 5.0, out[1] + 5.0)
            return out + 5.0

        monkeypatch.setattr(torch_ops, op_name, _bad_op)
        rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
        assert rep.total_converted == 1, name
        st = afm_convert._CONVERT_STATE[mod]
        assert st.verify is True, f"{name} hardcoded verify=False!"
        _ = run(mod)
        assert len(rep.reverted) == 1, f"{name} did not auto-revert on verify mismatch!"
        assert len(rep.verification_failures) == 1
        assert mod not in afm_convert._CONVERT_STATE
        monkeypatch.setattr(torch_ops, op_name, orig_op)

    # Dtype mismatch in BoltzGen verify=True must also trigger auto-revert.
    tm_dt = _init_frozen(MiniTriangularUpdate(16))
    orig_mtm_op = torch_ops.boltzgen_mini_trimul_fwd
    monkeypatch.setattr(
        torch_ops,
        "boltzgen_mini_trimul_fwd",
        lambda *args, _o=orig_mtm_op, **kwargs: _o(*args, **kwargs).to(torch.float64),
    )
    rep_dt = afm_convert.convert(tm_dt, verify=True, cache=TorchWeightSlabCache())
    assert rep_dt.total_converted == 1
    out_dt = tm_dt(x=torch.randn(1, 4, 4, 16), mask=torch.ones(1, 4, 4))
    assert out_dt.dtype == torch.float32
    assert len(rep_dt.reverted) == 1
    assert rep_dt.reverted[0].reason == "output_dtype_mismatch"
    monkeypatch.setattr(torch_ops, "boltzgen_mini_trimul_fwd", orig_mtm_op)


# ---------------------------------------------------------------------------
# 5. extra_attn_bias tensor & MiniTriangularUpdate(x=..., mask=...) (P1-10)
# ---------------------------------------------------------------------------


def test_extra_attn_bias_tensor_and_mini_trimul_x_kwarg():
    def _opendde_sig(s, z, pair_mask=None, seq_mask=None, extra_attn_bias=None):
        return s, z

    sig = inspect.signature(_opendde_sig)
    s = torch.zeros(1, 4, 8)
    z = torch.zeros(1, 4, 4, 8)
    bias_ok = torch.ones(4, 4)
    bias_ok_3d = torch.ones(1, 4, 4)
    bias_bad_shape = torch.ones(5, 5)
    bias_bad_batch = torch.ones(2, 4, 4)
    # Multi-element tensors MUST NOT raise ambiguous-boolean RuntimeError; check accepted and rejected shapes independently.
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z), {"extra_attn_bias": bias_ok}) is not None
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z, None, None, bias_ok_3d), {}) is not None
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z), {"extra_attn_bias": bias_bad_shape}) is None
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z, None, None, bias_bad_batch), {}) is None
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z), {"extra_attn_bias": None}) is not None

    # MiniTriangularUpdate forward supports x=... and positional; z=... alias works on z-named signatures.
    tm = _init_frozen(MiniTriangularUpdate(16))
    x = torch.randn(1, 4, 4, 16)
    pm = torch.ones(1, 4, 4)
    ref = tm(x=x, mask=pm)

    bg_plugin.patch_boltzgen_mini_trimul(tm)
    try:
        assert (tm(x=x, mask=pm) - ref).abs().max().item() < 1e-5
        assert (tm(x, pm) - ref).abs().max().item() < 1e-5
        with pytest.raises(TypeError):
            tm(z=x, mask=pm)
    finally:
        bg_plugin.unpatch_module(tm)

    rep = afm_convert.convert(tm, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    try:
        assert (tm(x=x, mask=pm) - ref).abs().max().item() < 1e-5
        assert (tm(z=x, mask=pm) - ref).abs().max().item() < 1e-5
    finally:
        afm_convert.unconvert(tm)

    class _MiniTriangularUpdateZ(MiniTriangularUpdate):
        def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            return super().forward(z, mask)

    tm_z = _init_frozen(_MiniTriangularUpdateZ(16))
    ref_z = tm_z(z=x, mask=pm)
    bg_plugin.patch_boltzgen_mini_trimul(tm_z)
    try:
        assert (tm_z(z=x, mask=pm) - ref_z).abs().max().item() < 1e-5
    finally:
        bg_plugin.unpatch_module(tm_z)
    rep_z = afm_convert.convert(tm_z, verify=True, cache=TorchWeightSlabCache())
    assert rep_z.total_converted == 1
    try:
        assert (tm_z(z=x, mask=pm) - ref_z).abs().max().item() < 1e-5
    finally:
        afm_convert.unconvert(tm_z)


# ---------------------------------------------------------------------------
# 6. NaN/Inf reference rejection & capture-mode bypass (P1-11, P1-12)
# ---------------------------------------------------------------------------


def test_parity_rejects_nonfinite_reference_and_metrics():
    ref_nan = torch.tensor([1.0, float("nan"), 2.0])
    got_fin = torch.tensor([1.0, 0.5, 2.0])
    cos, rel, ok = afm_convert._cos_and_rel_l2(ref_nan, got_fin)
    assert not ok and not math.isfinite(rel)
    passed, metrics = afm_convert._check_parity_tensor("z", ref_nan, got_fin, None)
    assert not passed and metrics["reason"] == "z_nonfinite"

    ref_inf = torch.tensor([1.0, float("inf"), 2.0])
    passed_inf, metrics_inf = afm_convert._check_parity_tensor("z", ref_inf, got_fin, None)
    assert not passed_inf and metrics_inf["reason"] == "z_nonfinite"

    # Nonfinite inside masked region also rejected.
    mask = torch.tensor([True, False, True])
    passed_m, metrics_m = afm_convert._check_parity_tensor("z", ref_nan, got_fin, mask)
    assert not passed_m and "nonfinite" in metrics_m["reason"]


def test_capture_mode_bypasses_unverified_shape_regime(monkeypatch: pytest.MonkeyPatch):
    mod = _init_frozen(_MockPairOnlyStack(64))
    rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    z16 = torch.randn(1, 4, 4, 64)
    pm16 = torch.ones(1, 4, 4)
    _ = mod(z16, pm16)  # warm L<=16 regime eagerly

    verify_calls = {"n": 0}
    orig_verify = afm_convert._verify_first_use

    def _spy_verify(*args, **kwargs):
        verify_calls["n"] += 1
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(afm_convert, "_verify_first_use", _spy_verify)
    z20 = torch.randn(1, 20, 20, 64)  # enters 'small' bucket (17..64), unverified!
    pm20 = torch.ones(1, 20, 20)
    with capture_guard():
        out = mod(z20, pm20)
    assert verify_calls["n"] == 0
    assert out.shape == z20.shape

    # Same check for BoltzGen converted module during simulated capture.
    tm = _init_frozen(MiniTriangularUpdate(16))
    rep_tm = afm_convert.convert(tm, verify=True, cache=TorchWeightSlabCache())
    assert rep_tm.total_converted == 1
    bg_ver_calls = {"n": 0}
    orig_bg_ver = afm_convert._verify_boltzgen_first_use

    def _spy_bg_ver(*args, **kwargs):
        bg_ver_calls["n"] += 1
        return orig_bg_ver(*args, **kwargs)

    monkeypatch.setattr(afm_convert, "_verify_boltzgen_first_use", _spy_bg_ver)
    with capture_guard():
        out_tm = tm(x=torch.randn(1, 6, 6, 16), mask=torch.ones(1, 6, 6))
    assert bg_ver_calls["n"] == 0
    assert out_tm.shape == (1, 6, 6, 16)
    afm_convert.unconvert(mod)
    afm_convert.unconvert(tm)


# ---------------------------------------------------------------------------
# 7. inference_mode() workspace safety & save_for_backward() (P1-13)
# ---------------------------------------------------------------------------


def test_cold_verify_false_under_inference_mode_caches_non_inference_workspace():
    with boltz2_plugin._WS_LOCK:
        boltz2_plugin._WS_CACHE.pop(("cpu", 0), None)

    mod = _init_frozen(_MockPairOnlyStack(64))
    cache = TorchWeightSlabCache()
    rep = afm_convert.convert(mod, verify=False, cache=cache)
    assert rep.total_converted == 1
    with torch.inference_mode():
        z_inf = torch.randn(1, 4, 4, 64)
        pm_inf = torch.ones(1, 4, 4)
        _ = mod(z_inf, pm_inf)
    ws = boltz2_plugin._WS_CACHE[("cpu", 0)]
    assert not ws.is_inference()

    # Poison workspace cache externally and verify save_for_backward() still succeeds!
    with torch.inference_mode():
        poison_ws = torch.empty((256,), dtype=torch.uint8)
        assert poison_ws.is_inference()
    with boltz2_plugin._WS_LOCK:
        boltz2_plugin._WS_CACHE[("cpu", 0)] = poison_ws

    z_grad = torch.randn(1, 4, 4, 64, requires_grad=True)
    pm = torch.ones(1, 4, 4)
    out = mod(z_grad, pm)
    out.sum().backward()
    assert z_grad.grad is not None and torch.isfinite(z_grad.grad).all()
    afm_convert.unconvert(mod)


# ---------------------------------------------------------------------------
# 8. Weak registry GC cycle-free collection (P1-14)
# ---------------------------------------------------------------------------


def test_weak_registries_release_converted_and_patched_modules_on_gc():
    def _check_gc(factory, install_fn, registry):
        baseline = len(registry)
        mod = factory()
        install_fn(mod)
        assert mod in registry
        ref = weakref.ref(mod)
        del mod
        gc.collect()
        assert ref() is None, f"Module leaked via {install_fn}"
        assert len(registry) == baseline

    _check_gc(
        lambda: _init_frozen(_MockPairOnlyStack(64)),
        lambda m: afm_convert.convert(m, verify=True, cache=TorchWeightSlabCache()),
        afm_convert._CONVERT_STATE,
    )
    _check_gc(
        lambda: _init_frozen(MiniTriangularUpdate(16)),
        lambda m: afm_convert.convert(m, verify=True, cache=TorchWeightSlabCache()),
        afm_convert._CONVERT_STATE,
    )
    _check_gc(
        lambda: _init_frozen(ConditionedTransitionBlock(16, 16, 2)),
        lambda m: afm_convert.convert(m, verify=True, cache=TorchWeightSlabCache()),
        afm_convert._CONVERT_STATE,
    )
    _check_gc(
        lambda: _init_frozen(MiniformerModule(16, 16, 4)),
        lambda m: afm_convert.convert(m, verify=True, cache=TorchWeightSlabCache()),
        afm_convert._CONVERT_STATE,
    )
    _check_gc(
        lambda: _init_frozen(MiniformerNoSeqModule(16)),
        lambda m: afm_convert.convert(m, verify=True, cache=TorchWeightSlabCache()),
        afm_convert._CONVERT_STATE,
    )
    _check_gc(
        lambda: _init_frozen(MiniTriangularUpdate(16)),
        bg_plugin.patch_boltzgen_mini_trimul,
        bg_plugin._ORIGINAL_INST_FORWARDS,
    )
    _check_gc(
        lambda: _init_frozen(ConditionedTransitionBlock(16, 16, 2)),
        bg_plugin.patch_boltzgen_cond_trans,
        bg_plugin._ORIGINAL_INST_FORWARDS,
    )
    _check_gc(
        lambda: _init_frozen(MiniformerModule(16, 16, 4)),
        bg_plugin.patch_boltzgen_miniformer,
        bg_plugin._ORIGINAL_INST_FORWARDS,
    )
