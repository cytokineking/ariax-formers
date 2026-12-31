# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Wave 13.5 surgical finisher fixes (Track W13.5-A)."""
from __future__ import annotations

import ctypes
import importlib
import os
from pathlib import Path
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.jax import build as jax_build
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, OpFlag

afm_convert = importlib.import_module("ariax_formers.torch.convert")


# ---------------------------------------------------------------------------
# 1. Seam-1 C_z=512 / wide unaligned L gating & H_tri>=10 auto-convert bwd guard
# ---------------------------------------------------------------------------


def test_fix1_seam1_cz512_and_wide_unaligned_dispatch_cuda_stubs(tmp_path: Path) -> None:
    import test_w13_core_wide_diff_cpu as w13c

    lib = w13c._build_cuda_stub_core_so(tmp_path)
    lib.afm_pf_query_sizes.argtypes = [ctypes.POINTER(w13c.AfmPfConfig), ctypes.POINTER(w13c.AfmPfSizes)]
    lib.afm_pf_query_sizes.restype = ctypes.c_int32
    lib.afm_pf_pairformer_fwd.argtypes = [
        ctypes.POINTER(w13c.AfmPfPairformerFwdArgs),
        ctypes.c_void_p,
    ]
    lib.afm_pf_pairformer_fwd.restype = ctypes.c_int32
    lib.w13_reset.argtypes = []
    lib.w13_set_tmin_pt_ret.argtypes = [ctypes.c_int]
    lib.w13_get.argtypes = [ctypes.c_int]
    lib.w13_get.restype = ctypes.c_int

    def _run(L: int, C_z: int, H_tri: int, D_tri: int, op_flags: int | None = None, model_kind: int | None = None) -> list[int]:
        kw: dict[str, Any] = dict(L=L, C_z=C_z, C_z_mid=C_z, H_tri=H_tri, D_tri=D_tri, arch_id=120)
        if op_flags is not None:
            kw["op_flags"] = op_flags
        if model_kind is not None:
            kw["model_kind"] = model_kind
        cfg = w13c._make_pf_cfg(**kw)
        sz = w13c.AfmPfSizes()
        assert lib.afm_pf_query_sizes(ctypes.byref(cfg), ctypes.byref(sz)) == w13c.AFM_PF_OK
        pfa = w13c.AfmPfPairformerFwdArgs(
            struct_bytes=ctypes.sizeof(w13c.AfmPfPairformerFwdArgs),
            cfg=cfg,
            z_in=ctypes.c_void_p(0x10000000),
            z_out=ctypes.c_void_p(0x20000000),
            slab=ctypes.c_void_p(0x100000000),
            slab_bytes=sz.slab_bytes,
            scratch=ctypes.c_void_p(0x40000000),
            scratch_bytes=sz.fwd_scratch_bytes,
            cublas_ws=ctypes.c_void_p(0x90000000),
            cublas_ws_bytes=sz.cublas_ws_bytes,
        )
        lib.w13_reset()
        lib.w13_set_tmin_pt_ret(w13c.AFM_PF_OK)
        assert lib.afm_pf_pairformer_fwd(ctypes.byref(pfa), None) == w13c.AFM_PF_OK
        return [lib.w13_get(i) for i in range(15)]

    # OpenDDE-v2 C_z=512 stays off Seam 1 (both L=233 and L=256).
    r_512_233 = _run(233, 512, 8, 64)
    assert r_512_233[6] == 0
    r_512_256 = _run(256, 512, 8, 64)
    assert r_512_256[6] == 0

    # Wide C_z=384 stays off Seam 1 when L%8 != 0, enabled when L%8 == 0.
    r_384_233 = _run(233, 384, 6, 64)
    assert r_384_233[6] == 0
    r_384_256 = _run(256, 384, 6, 64)
    assert r_384_256[6] == 1 and r_384_256[7] == 384 and r_384_256[8] == 256

    # C_z=256 keeps Seam 1 + TM_in->PT enabled even when L%8 != 0 (e.g. ESMFold2-Fast L=180).
    r_ef2 = _run(
        180,
        256,
        0,
        0,
        op_flags=w13c.AFM_PF_OP_SKIP_TRIATTN | w13c.AFM_PF_OP_TRANS_SWIGLU | w13c.AFM_PF_OP_MASK_ALL_VALID,
        model_kind=w13c.AFM_PF_MODEL_ESMFOLD2,
    )
    assert r_ef2[6] == 1 and r_ef2[8] == 184 and r_ef2[11] == 1


def test_fix1_auto_convert_wide_h_tri_bwd_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_ALLOW_WIDE_H16_BWD", raising=False)
    monkeypatch.delenv("AFM_WIDE_BWD_TC", raising=False)
    # Aligned D_tri=32 TC backward is unlocked for certified C_z widths and H_tri <= 16.
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 12, 0) is True
    assert afm_convert._allow_auto_bwd_for_h_tri(512, 16, 0) is True
    # Non-D32 wide H_tri stays off by default; AFM_WIDE_BWD_TC=off disables wide TC backward.
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 12, 0, d_tri=16) is False
    assert afm_convert._allow_auto_bwd_for_h_tri(512, 16, 0, d_tri=64) is False
    monkeypatch.setenv("AFM_WIDE_BWD_TC", "off")
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 12, 0) is False
    assert afm_convert._allow_auto_bwd_for_h_tri(512, 16, 0) is False
    monkeypatch.delenv("AFM_WIDE_BWD_TC", raising=False)

    assert afm_convert._allow_auto_bwd_for_h_tri(128, 16, 0) is True
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 8, 0) is True
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 16, int(OpFlag.SKIP_TRIATTN)) is True

    # Direct ops/C-ABI capability stays enabled for H_tri <= 16.
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2),
        op_flags=0,
        c_z=256,
        h_tri=16,
        d_tri=16,
    ) is True

    monkeypatch.setenv("AFM_ALLOW_WIDE_H16_BWD", "1")
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 16, 0, d_tri=16) is True


# ---------------------------------------------------------------------------
# 2. OpenDDE OpenFoldLayerNorm classification & DiffusionTransformer parity
# ---------------------------------------------------------------------------


class OpenFoldLayerNorm(nn.Module):
    """Mirror of OpenDDE's LayerNorm(create_scale, create_offset=False): F.layer_norm, non-nn.LayerNorm."""

    def __init__(self, c_in: int, eps: float = 1e-5, create_scale: bool = True, create_offset: bool = False) -> None:
        super().__init__()
        self.c_in = (int(c_in),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(c_in)) if create_scale else None
        self.bias = nn.Parameter(torch.zeros(c_in)) if create_offset else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.c_in, self.weight, self.bias, self.eps)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _OpenDDEAdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int) -> None:
        super().__init__()
        self.layernorm_a = OpenFoldLayerNorm(c_a, create_scale=False, create_offset=False)
        self.layernorm_s = OpenFoldLayerNorm(c_s, create_scale=True, create_offset=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a = self.layernorm_a(a)
        s = self.layernorm_s(s)
        return torch.sigmoid(self.linear_s(s)) * a + self.linear_nobias_s(s)


class _OpenDDEAttention(nn.Module):
    def __init__(self, c_a: int, n_heads: int) -> None:
        super().__init__()
        self.c_a = c_a
        self.n_heads = n_heads
        self.head_dim = c_a // n_heads
        self.linear_q = nn.Linear(c_a, c_a, bias=True)
        self.linear_k = nn.Linear(c_a, c_a, bias=False)
        self.linear_v = nn.Linear(c_a, c_a, bias=False)
        self.linear_g = nn.Linear(c_a, c_a, bias=False)
        self.linear_o = nn.Linear(c_a, c_a, bias=False)


class _OpenDDEAttentionPairBias(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int) -> None:
        super().__init__()
        self.c_a = c_a
        self.n_heads = n_heads
        self.head_dim = c_a // n_heads
        self.layernorm_a = _OpenDDEAdaLN(c_a, c_s)
        self.attention = _OpenDDEAttention(c_a, n_heads)
        self.layernorm_z = OpenFoldLayerNorm(c_z, create_scale=True, create_offset=False)
        self.linear_nobias_z = nn.Linear(c_z, n_heads, bias=False)
        self.linear_a_last = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = self.layernorm_a(a, s)
        b_sz, l_dim, _ = a.shape
        att = self.attention
        q = att.linear_q(a).view(b_sz, l_dim, self.n_heads, self.head_dim).transpose(1, 2)
        k = att.linear_k(a).view(b_sz, l_dim, self.n_heads, self.head_dim).transpose(1, 2)
        v = att.linear_v(a).view(b_sz, l_dim, self.n_heads, self.head_dim).transpose(1, 2)
        g = torch.sigmoid(att.linear_g(a))
        bias = self.linear_nobias_z(self.layernorm_z(z)).permute(0, 3, 1, 2)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5) + bias
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(b_sz, l_dim, self.c_a)
        return torch.sigmoid(self.linear_a_last(s)) * att.linear_o(g * out)


class _OpenDDEConditionedTransition(nn.Module):
    def __init__(self, c_a: int, c_s: int, n: int = 2) -> None:
        super().__init__()
        self.adaln = _OpenDDEAdaLN(c_a, c_s)
        self.linear_nobias_a1 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_a2 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_b = nn.Linear(n * c_a, c_a, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a = self.adaln(a, s)
        b = F.silu(self.linear_nobias_a1(a)) * self.linear_nobias_a2(a)
        return torch.sigmoid(self.linear_s(s)) * self.linear_nobias_b(b)


class _OpenDDEDiffusionBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int, n: int = 2) -> None:
        super().__init__()
        self.attention_pair_bias = _OpenDDEAttentionPairBias(c_a, c_s, c_z, n_heads)
        self.conditioned_transition_block = _OpenDDEConditionedTransition(c_a, c_s, n=n)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = a + self.attention_pair_bias(a, s, z)
        a = a + self.conditioned_transition_block(a, s)
        return a


class _OpenDDEDiffusionTransformer(nn.Module):
    def __init__(self, depth: int = 2, c_a: int = 32, c_s: int = 16, c_z: int = 16, n_heads: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_OpenDDEDiffusionBlock(c_a, c_s, c_z, n_heads, n=2) for _ in range(depth)]
        )

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            a = blk(a, s, z)
        return a


def test_fix2_opendde_openfold_layernorm_classified_as_adaln_not_rmsnorm() -> None:
    torch.manual_seed(7)
    assert afm_convert._is_rms_norm_module(OpenFoldLayerNorm(32, create_offset=False)) is False
    assert afm_convert._is_rms_norm_module(_RMSNorm(32)) is True

    class FusedLayerNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.bias = None

    assert afm_convert._is_rms_norm_module(FusedLayerNorm(32)) is False

    holder = nn.Module()
    holder.norm_in = OpenFoldLayerNorm(32, create_offset=False)
    assert afm_convert._detect_norm_kind(holder) == ("LN", False, 1e-5)

    # Confirm non-zero-mean inputs distinguish LayerNorm vs RMSNorm (the exact a_mismatch cause).
    x_shifted = torch.randn(1, 8, 32) + 5.0
    ln_out = OpenFoldLayerNorm(32, create_offset=False)(x_shifted)
    rms_out = _RMSNorm(32)(x_shifted)
    assert float(((ln_out - rms_out).norm() / ln_out.norm()).detach()) > 0.5

    mod = _OpenDDEDiffusionTransformer(depth=2, c_a=128, c_s=64, c_z=128, n_heads=4).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    cand = afm_convert._build_diffusion_candidate(mod, mod.blocks)
    assert cand.pre_reject_reason == "", cand.pre_reject_reason
    assert cand.arch.norm_kind == "AdaLN"
    assert cand.arch.norm_has_offset is False
    assert cand.arch.op_flags == 540
    assert cand.arch.C_s == 128 and cand.arch.C_s_cond == 64 and cand.arch.C_z == 128

    a = torch.randn(1, 6, 128) + 3.0
    s = torch.randn(1, 6, 64) - 2.0
    z = torch.randn(1, 6, 6, 128) + 4.0
    with torch.no_grad():
        ref_out = mod(a, s, z)

    report = afm_convert.convert(mod, verify=True)
    assert len(report.converted) == 1, report.rejected
    assert report.converted[0].arch.norm_kind == "AdaLN"
    assert report.converted[0].arch.norm_has_offset is False
    assert report.converted[0].arch.op_flags == 540
    with torch.no_grad():
        out = mod(a, s, z)
    assert out.shape == a.shape and torch.isfinite(out).all()
    assert report.fallback_hits == 0
    assert report.module_stats[""]["direct_metrics"]["a_cos"] > 0.9999
    assert report.module_stats[""]["direct_metrics"]["a_rel_l2"] < 1e-4
    assert not any(getattr(r, "status", "") == "reverted" for r in report.converted)
    rel_l2 = float((out - ref_out).norm() / ref_out.norm().clamp_min(1e-6))
    assert rel_l2 < 1e-4, f"rel_l2={rel_l2}"


# ---------------------------------------------------------------------------
# 3a, 3b, 3c. ESMFold2-Fast kwargs, SWA discovery, and ESMC BF16-norm host staging
# ---------------------------------------------------------------------------


def test_fix3a_esmfold2_diff_contract_single_states_and_inert_kwargs() -> None:
    def _hf_ef2_diff_fwd(
        self: Any,
        token_hidden_states: torch.Tensor,
        single_states: torch.Tensor,
        pair_states: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        beta: float = 0.0,
        num_diffusion_samples: int = 1,
        inference_cache: Any = None,
        sequence_id: Any = None,
        pair_mask: Any = None,
        return_intermediates: bool = False,
        use_checkpoint: bool = False,
        activation_checkpointing: bool = False,
        gradient_checkpointing: bool = False,
        causal: bool = False,
        return_attention: bool = False,
    ) -> torch.Tensor:
        _ = (
            self, single_states, pair_states, mask, beta, num_diffusion_samples,
            inference_cache, sequence_id, pair_mask, return_intermediates,
            use_checkpoint, activation_checkpointing, gradient_checkpointing,
            causal, return_attention,
        )
        return token_hidden_states

    dummy = nn.Module().eval()
    c_hf = ef2_plugin._select_ef2_diff_contract(_hf_ef2_diff_fwd)
    assert c_hf is ef2_plugin._EF2_DIFF_TRANSFORMER_TOKEN_A_CONTRACT
    a_t, s_t, z_t = torch.randn(1, 4, 32), torch.randn(1, 4, 16), torch.randn(1, 4, 4, 8)
    bound, reason = afm_contract.bind_strict_reason(
        _hf_ef2_diff_fwd,
        dummy,
        (a_t, s_t, z_t),
        {"beta": 0.0, "num_diffusion_samples": 1, "inference_cache": None, "use_checkpoint": False},
        contract=c_hf,
    )
    assert bound is not None, reason
    assert bound.values["a"] is a_t
    assert bound.values["s_cond"] is s_t
    assert bound.values["z_bias"] is z_t

    # Unsafe overrides still decline cleanly.
    bound_bad, reason_bad = afm_contract.bind_strict_reason(
        _hf_ef2_diff_fwd, dummy, (a_t, s_t, z_t), {"use_checkpoint": True}, contract=c_hf
    )
    assert bound_bad is None and "use_checkpoint" in reason_bad

    # Legacy W13 signature (hidden_states, token_hidden_states, attention_bias) remains intact.
    def _legacy_ef2_diff_fwd(
        self: Any,
        hidden_states: torch.Tensor,
        token_hidden_states: torch.Tensor,
        attention_bias: torch.Tensor,
    ) -> torch.Tensor:
        _ = (self, token_hidden_states, attention_bias)
        return hidden_states

    c_leg = ef2_plugin._select_ef2_diff_contract(_legacy_ef2_diff_fwd)
    assert c_leg is ef2_plugin._EF2_DIFF_TRANSFORMER_CONTRACT
    bl, rl = afm_contract.bind_strict_reason(
        _legacy_ef2_diff_fwd, dummy, (a_t, s_t, z_t), {}, contract=c_leg
    )
    assert bl is not None, rl
    assert bl.values["a"] is a_t and bl.values["s_cond"] is s_t and bl.values["z_bias"] is z_t


def test_fix3b_esmfold2_swa_reexport_window_config_and_verbose_diag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _CfgWindowSwa(nn.Module):
        def __init__(self, c_atom: int = 64, h_s: int = 2) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(sliding_window=128)
            blk = nn.Module()
            blk.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(32, 6 * c_atom, bias=True))
            attn = nn.Module()
            attn.num_heads = h_s
            attn.qkvg_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
            attn.out_proj = nn.Linear(c_atom, c_atom, bias=False)
            blk.self_attn = attn
            mlp = nn.Module()
            mlp.gate_up_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
            mlp.down_proj = nn.Linear(2 * c_atom, c_atom, bias=False)
            blk.mlp = mlp
            self.layers = nn.ModuleList([blk])

        def forward(self, a: torch.Tensor, mod_6way: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
            _ = (mod_6way, rope_cos, rope_sin)
            return a

    # Simulate a re-exported class living in esm.models.esmfold2._atom_impl but exposed on esm.models.esmfold2.
    _CfgWindowSwa.__module__ = "esm.models.esmfold2._atom_impl"
    mod_inst = _CfgWindowSwa().eval()
    spec = ef2_plugin.detect_esmfold2_atom_swa_module(mod_inst)
    assert spec is not None and spec.half_window == 64
    tensors = ef2_plugin._extract_esmfold2_atom_swa_tensors(mod_inst, spec)
    assert "b0.adaln6.w" in tensors

    # Paired left/right window attrs.
    mod_lr = _CfgWindowSwa().eval()
    del mod_lr.config
    mod_lr.left_window = 64
    mod_lr.right_window = 64
    assert ef2_plugin.detect_esmfold2_atom_swa_module(mod_lr) is not None

    fake_pkg = types.ModuleType("esm.models.esmfold2")
    fake_pkg.LocalWindowBlock = _CfgWindowSwa  # type: ignore[attr-defined]
    fake_orig_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None):
        if name == "esm.models.esmfold2":
            return fake_pkg
        if name.startswith("esm.models.esmfold2") or name.startswith("transformers.models.esmfold2"):
            raise ModuleNotFoundError(name)
        return fake_orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    plugin = ef2_plugin.ESMFold2Plugin()
    res = plugin.patch()
    try:
        assert res.active is True
        assert "esm.models.esmfold2.LocalWindowBlock.forward" in res.patched_symbols
    finally:
        plugin.unpatch()

    # AFM_VERBOSE=1 emits 1-line diagnostic when lazy discovery matches 0 child SWA stacks.
    class _MyAtomDummy(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _Outer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.atom_mod = _MyAtomDummy()

    monkeypatch.setenv("AFM_VERBOSE", "1")
    assert ef2_plugin._lazy_patch_child_swa_modules(_Outer()) == 0
    captured = capsys.readouterr()
    assert "unmatched candidates=['_MyAtomDummy']" in captured.err


class _FakeBf16NormHfEsmc(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 64, ff: int = 64, n_heads: int = 2) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type="esmc",
            hidden_size=d,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            intermediate_size=ff,
            layer_norm_eps=1e-5,
            rope_theta=10000.0,
        )
        self.embed_tokens = nn.Embedding(16, d, dtype=torch.bfloat16)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.Module()
            blk.input_layernorm = nn.LayerNorm(d, eps=1e-5, bias=True).to(dtype=torch.bfloat16)
            blk.post_attention_layernorm = nn.LayerNorm(d, eps=1e-5, bias=True).to(dtype=torch.bfloat16)
            attn = nn.Module()
            attn.q_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            attn.k_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            attn.v_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            attn.o_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            attn.q_norm = nn.LayerNorm(d, eps=1e-5, bias=False).to(dtype=torch.bfloat16)
            attn.k_norm = nn.LayerNorm(d, eps=1e-5, bias=False).to(dtype=torch.bfloat16)
            blk.self_attn = attn
            mlp = nn.Module()
            mlp.gate_proj = nn.Linear(d, ff, bias=False, dtype=torch.bfloat16)
            mlp.up_proj = nn.Linear(d, ff, bias=False, dtype=torch.bfloat16)
            mlp.down_proj = nn.Linear(ff, d, bias=False, dtype=torch.bfloat16)
            blk.mlp = mlp
            self.layers.append(blk)


def test_fix3c_esmc_host_staged_handles_bf16_norms_and_req_grad_in_inference_mode() -> None:
    torch.manual_seed(29)
    n_layers, d, ff, n_heads = 2, 64, 64, 2
    mod = _FakeBf16NormHfEsmc(n_layers=n_layers, d=d, ff=ff, n_heads=n_heads).eval()
    # Leave requires_grad=True (matching HF from_pretrained(...).eval()).
    spec = esmc_plugin.EsmcStandaloneSpec(
        kind="hf_esmc_model",
        n_total_layers=n_layers,
        prefix_blocks=0,
        n_native_layers=n_layers,
        d_model=d,
        n_heads=n_heads,
        head_dim=d // n_heads,
        ff_hidden=ff,
        residue_scaling_factor=1.0,
        rope_base=10000.0,
        ln_eps=1e-5,
        attn_ln_has_bias=True,
        ffn_ln_has_bias=True,
        has_final_norm=False,
        return_style="tuple",
        op_flags=0,
        is_hf_esmc=True,
    )
    offs = esmc_plugin._resolve_esmc_slab_layout_offsets(
        d, ff, n_layers=n_layers, n_heads=n_heads,
        attn_ln_has_bias=True, ffn_ln_has_bias=True,
        act_is_gelu=False, no_qk_ln=False, has_proj_bias=False,
    )
    need_bytes = int(offs["data_offset"]) + n_layers * int(offs["block_stride_bytes"])

    # Strict FP32 view plan stays None for BF16 norms + requires_grad=True.
    assert esmc_plugin._collect_hf_esmc_view_plan(mod, spec, offs, expected_device=torch.device("cpu")) is None
    assert (
        esmc_plugin._collect_hf_esmc_host_stage_plan(
            mod, spec, offs, expected_device=torch.device("cpu"),
            allow_bf16_norms=True, allow_req_grad=False,
        )
        is None
    )

    orig_q = [blk.self_attn.q_proj.weight.detach().clone() for blk in mod.layers]
    orig_ln = [blk.input_layernorm.weight.detach().clone() for blk in mod.layers]
    linear_bytes_at_alloc: list[int] = []
    seen_ln_dtypes: list[torch.dtype] = []

    def _alloc_spy(nbytes: int, _dev: torch.device) -> torch.Tensor:
        live_lin = sum(
            int(lin.weight.numel()) * int(lin.weight.element_size())
            for blk in mod.layers
            for lin in (
                blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj, blk.self_attn.o_proj,
                blk.mlp.gate_proj, blk.mlp.up_proj, blk.mlp.down_proj,
            )
        )
        linear_bytes_at_alloc.append(live_lin)
        return esmc_plugin._alloc_aligned_host_u8(nbytes)

    def _pack_layer(ld: dict[str, torch.Tensor], dst: torch.Tensor, idx: int) -> None:
        seen_ln_dtypes.append(ld["attn_ln_w"].dtype)
        assert torch.equal(ld["attn_ln_w"], orig_ln[idx].float())
        base = int(offs["data_offset"]) + idx * int(offs["block_stride_bytes"])
        for fname, dt in (
            ("w_qkv", torch.bfloat16), ("w_o", torch.bfloat16), ("w_12", torch.bfloat16), ("w_3", torch.bfloat16),
            ("attn_ln_w", torch.float32), ("attn_ln_b", torch.float32), ("q_ln_w", torch.float32),
            ("k_ln_w", torch.float32), ("ffn_ln_w", torch.float32), ("ffn_ln_b", torch.float32),
        ):
            rel = int(offs.get(fname, -1))
            if rel < 0 or fname not in ld:
                continue
            tb = ld[fname].to(dtype=dt).contiguous().view(torch.uint8).reshape(-1)
            dst.narrow(0, base + rel, int(tb.numel())).copy_(tb)

    with torch.inference_mode():
        slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
            alloc_slab_fn=_alloc_spy, pack_layer_fn=_pack_layer,
            allow_bf16_norms=True, allow_req_grad=True,
        )
    assert linear_bytes_at_alloc == [0]  # All 7 giant linear weights freed before slab alloc!
    assert seen_ln_dtypes == [torch.float32, torch.float32]
    slab_ptr = int(slab.untyped_storage().data_ptr())
    for i, blk in enumerate(mod.layers):
        assert int(blk.self_attn.q_proj.weight.untyped_storage().data_ptr()) == slab_ptr
        assert blk.self_attn.q_proj.weight.requires_grad is True
        assert torch.equal(blk.self_attn.q_proj.weight.detach(), orig_q[i])
        assert blk.input_layernorm.weight.dtype == torch.bfloat16
        assert torch.equal(blk.input_layernorm.weight.detach(), orig_ln[i])

    # Mid-pack OOM on a fresh BF16-norm model restores every linear weight & leaves BF16 norms untouched.
    assert esmc_plugin._rematerialize_esmfold2_slab_backing(mod) > 0

    def _fail_l1(ld: dict[str, torch.Tensor], dst: torch.Tensor, idx: int) -> None:
        if idx == 1:
            raise RuntimeError("simulated_oom_bf16_norms")
        _pack_layer(ld, dst, idx)

    with pytest.raises(RuntimeError, match="simulated_oom_bf16_norms"):
        esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
            alloc_slab_fn=lambda n, _d: esmc_plugin._alloc_aligned_host_u8(n),
            pack_layer_fn=_fail_l1,
            allow_bf16_norms=True, allow_req_grad=True,
        )
    for i, blk in enumerate(mod.layers):
        assert blk.self_attn.q_proj.weight.requires_grad is True
        assert torch.equal(blk.self_attn.q_proj.weight.detach(), orig_q[i])
        assert blk.input_layernorm.weight.dtype == torch.bfloat16
        assert torch.equal(blk.input_layernorm.weight.detach(), orig_ln[i])


# ---------------------------------------------------------------------------
# 4. Boltz-2 _normalize_diff_precomputed_bias source_layout=1 hoist
# ---------------------------------------------------------------------------


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def test_fix4_boltz2_normalize_packed_bias_uses_source_layout_1_hoist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    return_none = False

    def _spy_try(z: Any, weight_slab: Any, cublas_ws: Any, **kw: Any) -> Any:
        calls.append({"shape": tuple(int(d) for d in z.shape), "ws": weight_slab, "cws": cublas_ws, **kw})
        if return_none:
            return None
        nb, hs = int(kw["n_blocks"]), int(kw["h_s"])
        base = z[0] if z.ndim == 4 else z
        l_dim = int(base.shape[0])
        return base.reshape(l_dim, l_dim, nb, hs).permute(2, 3, 0, 1).contiguous(), torch.empty((0,))

    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: True)
    monkeypatch.setattr(b2_plugin, "_try_diff_precompute_biases", _spy_try)

    spec = types.SimpleNamespace(n_blocks=2, h_s=4, eps_norm=1e-5, attn_mask_bias=-1e6)
    mod = nn.Module()

    # 3D [L, L, T*H]
    z3 = torch.randn(6, 6, 8, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    out3, flags3, reason3 = b2_plugin._normalize_diff_precomputed_bias(mod, z3, spec, 6)
    assert reason3 == "ok" and flags3 == int(OpFlag.SINGLE_PER_BLOCK_BIAS)
    assert tuple(out3.shape) == (2, 4, 6, 6)
    assert calls[-1]["source_layout"] == 1 and calls[-1]["z_channels"] == 0 and calls[-1]["proj_flags"] == 0
    assert calls[-1]["ws"] is None and calls[-1]["cws"] is None

    # 4D [1, L, L, T*H]
    z4 = torch.randn(1, 6, 6, 8, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    out4, _, reason4 = b2_plugin._normalize_diff_precomputed_bias(mod, z4, spec, 6)
    assert reason4 == "ok" and tuple(out4.shape) == (2, 4, 6, 6)
    assert calls[-1]["shape"] == (1, 6, 6, 8) and calls[-1]["source_layout"] == 1

    # Broadcast 4D [3, L, L, T*H] (stride(0)==0) slices to batch 1 for source_layout=1.
    z4b = torch.randn(1, 6, 6, 8, dtype=torch.bfloat16).expand(3, 6, 6, 8).as_subclass(_FakeCudaTensor)
    out4b, _, reason4b = b2_plugin._normalize_diff_precomputed_bias(mod, z4b, spec, 6)
    assert reason4b == "ok" and tuple(out4b.shape) == (2, 4, 6, 6)
    assert calls[-1]["shape"] == (1, 6, 6, 8)

    # Fallback on None return.
    return_none = True
    z3_fb = torch.randn(5, 5, 8, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    out_fb, _, reason_fb = b2_plugin._normalize_diff_precomputed_bias(mod, z3_fb, spec, 5)
    assert reason_fb == "ok" and tuple(out_fb.shape) == (2, 4, 5, 5)


# ---------------------------------------------------------------------------
# 5. jax/build.py CUDA-12 vs CUDA-13 include clash filtering
# ---------------------------------------------------------------------------


def test_fix5_jax_build_filters_mismatched_cuda_major_includes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk = tmp_path / "cuda-13.0"
    (tk / "bin").mkdir(parents=True)
    nvcc_path = tk / "bin" / "nvcc"
    nvcc_path.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.0, V13.0.88'\n")
    nvcc_path.chmod(0o755)
    tk_inc = tk / "include"
    (tk_inc / "crt").mkdir(parents=True)
    (tk_inc / "cuda_runtime.h").write_text("#define CUDART_VERSION 13000\n")
    (tk_inc / "crt" / "host_config.h").write_text("// cuda 13\n")
    # Deliberately omit cublas_v2.h so _cuda_include_dirs scans fallback dirs.

    site = tmp_path / "site-packages"
    nv = site / "nvidia"
    (nv / "cuda_nvcc" / "include").mkdir(parents=True)
    (site / "nvidia_cuda_nvcc_cu12-12.8.0.dist-info").mkdir(parents=True)
    (nv / "cuda_runtime" / "include").mkdir(parents=True)
    (nv / "cuda_runtime" / "include" / "cuda_runtime_api.h").write_text("#define CUDART_VERSION 12080\n")
    (nv / "cu13" / "include").mkdir(parents=True)
    (nv / "cu13" / "include" / "cuda_runtime_api.h").write_text("#define CUDART_VERSION 13000\n")
    (nv / "cu13" / "include" / "cublas_v2.h").write_text("// cublas 13\n")

    fake_cuda12_sys = tmp_path / "cuda-12" / "include"
    fake_cuda12_sys.mkdir(parents=True)
    (fake_cuda12_sys / "cuda.h").write_text("#define CUDA_VERSION 12080\n")

    fake_nv = types.ModuleType("nvidia")
    fake_nv.__path__ = [str(nv)]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nvidia", fake_nv)
    orig_isdir = os.path.isdir
    monkeypatch.setattr(
        os.path,
        "isdir",
        lambda p: False if str(p) in ("/usr/local/cuda/include", "/usr/local/cuda-13/include", "/usr/local/cuda-12/include") else orig_isdir(p),
    )
    jax_build._NVCC_MAJOR_CACHE.pop(str(nvcc_path), None)

    dirs = jax_build._cuda_include_dirs(nvcc=str(nvcc_path))
    assert str(tk_inc) in dirs
    assert str(nv / "cu13" / "include") in dirs
    assert str(nv / "cuda_nvcc" / "include") not in dirs
    assert str(nv / "cuda_runtime" / "include") not in dirs
    assert jax_build._cuda_include_major(fake_cuda12_sys) == 12
    assert jax_build._cuda_include_major(nv / "cuda_nvcc" / "include", is_nvidia_pkg=True) == 12
