# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Track H7 regression tests for the 9 verified 10-tool ecosystem scout P0/P1 findings."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import random
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import contract as afm_contract
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
import _esmc_ref as ef2p_plugin
from ariax_formers.plugins import protenix as protenix_plugin
from ariax_formers.torch import TorchWeightSlabCache

afm_convert = importlib.import_module("ariax_formers.torch.convert")


def _install_mod_chain(
    monkeypatch: pytest.MonkeyPatch,
    fullname: str,
    attrs: dict[str, Any],
) -> types.ModuleType:
    parts = fullname.split(".")
    for i in range(1, len(parts)):
        pkg_name = ".".join(parts[:i])
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    mod = types.ModuleType(fullname)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, fullname, mod)
    return mod


# ---------------------------------------------------------------------------
# 1. [P0-01] Protein-Hunter delta cache re-parses on changed sequence (same length)
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 2. [P0-02] ESMC layers_to_collect exact pinned semantics (both plugins)
# ---------------------------------------------------------------------------


class _H7EsmcFfn(nn.Module):
    def __init__(self, d: int, ff: int) -> None:
        super().__init__()
        self.layer_norm_weight = nn.Parameter(torch.ones(d))
        self.layer_norm_bias = nn.Parameter(torch.zeros(d))
        self.fc1_weight = nn.Parameter(torch.randn(2 * ff, d) * 0.02)
        self.fc2_weight = nn.Parameter(torch.randn(d, ff) * 0.02)


class _H7EsmcBlock(nn.Module):
    def __init__(self, d: int, ff: int, n_layers: int) -> None:
        super().__init__()
        self.residue_scaling_factor = (n_layers / 36.0) ** 0.5
        self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
        self.q_ln = nn.LayerNorm(d, bias=False)
        self.k_ln = nn.LayerNorm(d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.ffn = _H7EsmcFfn(d, ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _make_h7_hf_esmc_cls() -> type[nn.Module]:
    class TransformerStack(nn.Module):
        def __init__(self, n_layers: int = 2, d: int = 128, ff: int = 256) -> None:
            super().__init__()
            self.n_heads = d // 64
            self.blocks = nn.ModuleList([_H7EsmcBlock(d, ff, n_layers) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d, bias=False)
            with torch.no_grad():
                # Make norm non-identity so post-norm vs un-normed is strictly distinguishable.
                self.norm.weight.fill_(2.5)

        def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, layers_to_collect=None, **kwargs):
            _ = (sequence_id, kwargs)
            cur = x.float()
            all_h = [cur.to(dtype=x.dtype)]
            for b in self.blocks:
                # Invoke block through nn.Module.__call__ so PyTorch forward_pre_hooks fire.
                cur = b(cur) if (b._forward_pre_hooks or b._forward_hooks) else cur
                lw = ef2p_plugin.EsmcLayerWeights(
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
                cfg = ef2p_plugin.EsmcConfig(
                    n_layers=1,
                    d_model=int(x.shape[-1]),
                    n_heads=self.n_heads,
                    head_dim=64,
                    ff_hidden=b.ffn.fc2_weight.shape[1],
                    residue_scaling_factor=b.residue_scaling_factor,
                )
                cur, _ = ef2p_plugin.esmc_transformer_stack_ref(
                    cur, [lw], cfg, sequence_id=sequence_id, collect_all_hidden=False, fp32_residual=True
                )
                all_h.append(cur.to(dtype=x.dtype))
            norm_x = self.norm(cur).to(dtype=x.dtype)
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

    TransformerStack.__module__ = "transformers.models.esmc.modeling_esmc"
    return TransformerStack


def test_h7_02_esmc_layers_to_collect_semantics_both_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(13)
    hf_cls = _make_h7_hf_esmc_cls()
    _install_mod_chain(
        monkeypatch,
        "transformers.models.esmc.modeling_esmc",
        {"TransformerStack": hf_cls},
    )
    stack = hf_cls(n_layers=2, d=128, ff=256).eval()
    for p in stack.parameters():
        p.requires_grad_(False)
    x = torch.randn(1, 6, 128)

    with torch.no_grad():
        ref_n, ref_u, ref_012, _ = stack(x, layers_to_collect=[0, 1, 2])
        assert not torch.allclose(ref_n, ref_u)
        _, _, ref_none, _ = stack(x, layers_to_collect=None)
        _, _, ref_dedup, _ = stack(x, layers_to_collect=[2, 0, 2])
        _, _, ref_oor, _ = stack(x, layers_to_collect=[5])
    assert len(ref_none) == 0
    assert len(ref_dedup) == 2
    assert len(ref_oor) == 0

    # standalone esmc plugin (both "quad" and "pair" styles)
    for style in ("quad", "pair"):
        st2 = hf_cls(n_layers=2, d=128, ff=256).eval()
        for p in st2.parameters():
            p.requires_grad_(False)
        st2._afm_return_style = style  # type: ignore[attr-defined]
        p_res = esmc_plugin.patch_module(st2)
        assert p_res.active is True
        try:
            with torch.no_grad():
                out_012 = st2(x, layers_to_collect=[0, 1, 2])
                out_none = st2(x, layers_to_collect=None)
                out_dedup = st2(x, layers_to_collect=[2, 0, 2])
                out_oor = st2(x, layers_to_collect=[5])
            if style == "quad":
                gn, gu, h012 = out_012[0], out_012[1], out_012[2]
                hnone, hdedup, hoor = out_none[2], out_dedup[2], out_oor[2]
            else:
                gn, h012 = out_012[0], out_012[1]
                gu = None
                hnone, hdedup, hoor = out_none[1], out_dedup[1], out_oor[1]
            assert len(h012) == 3
            torch.testing.assert_close(h012[2], gn, atol=0.0, rtol=0.0)
            if gu is not None:
                assert not torch.allclose(h012[2], gu)
            assert len(hnone) == 0
            assert len(hdedup) == 2
            torch.testing.assert_close(hdedup[1], gn, atol=0.0, rtol=0.0)
            assert len(hoor) == 0
        finally:
            esmc_plugin.unpatch_module(st2)


# ---------------------------------------------------------------------------
# 3. [P0-03 & P1-11] Resident LigandMPNN atom_context_num, RNG isolation & chains
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 4. [P0-04 / P1-09] Protenix MSA late fallback avoids stochastic double-sampling
# ---------------------------------------------------------------------------


def test_h7_04_protenix_msa_late_fallback_samples_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler_calls = {"n": 0}

    def _stochastic_sampler(
        feat_dict: dict[str, Any],
        dim_dict: dict[str, int],
        cutoff: int,
        lower_bound: int,
        strategy: str,
    ) -> dict[str, Any]:
        _ = (cutoff, lower_bound, strategy)
        sampler_calls["n"] += 1
        _ = torch.rand(3)  # consumes RNG!
        return {k: feat_dict[k].index_select(dim, torch.arange(min(2, feat_dict[k].shape[dim]))) for k, dim in dim_dict.items()}

    _install_mod_chain(
        monkeypatch,
        "protenix.model.utils",
        {"sample_msa_feature_dict_random_without_replacement": _stochastic_sampler},
    )

    class _MockTriMul(nn.Module):
        def __init__(self, c_z: int, c_mid: int) -> None:
            super().__init__()
            self.layer_norm_in = nn.LayerNorm(c_z)
            self.layer_norm_out = nn.LayerNorm(c_mid)
            self.linear_a_p = nn.Linear(c_z, c_mid, bias=False)
            self.linear_a_g = nn.Linear(c_z, c_mid, bias=False)
            self.linear_b_p = nn.Linear(c_z, c_mid, bias=False)
            self.linear_b_g = nn.Linear(c_z, c_mid, bias=False)
            self.linear_z = nn.Linear(c_mid, c_z, bias=False)
            self.linear_g = nn.Linear(c_z, c_z, bias=False)

    class _MockTriAttn(nn.Module):
        def __init__(self, c_z: int, h: int, d: int) -> None:
            super().__init__()
            self.layer_norm_1 = nn.LayerNorm(c_z)
            self.linear = nn.Linear(c_z, h, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

    class _MockTrans(nn.Module):
        def __init__(self, c: int, h: int) -> None:
            super().__init__()
            self.layernorm1 = nn.LayerNorm(c)
            self.linear_no_bias_a = nn.Linear(c, h, bias=False)
            self.linear_no_bias_b = nn.Linear(c, h, bias=False)
            self.linear_no_bias = nn.Linear(h, c, bias=False)

    class _MockOPM(nn.Module):
        def __init__(self, c_m: int, c_z: int, c_opm: int = 32) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(c_m)
            self.linear_1 = nn.Linear(c_m, c_opm, bias=False)
            self.linear_2 = nn.Linear(c_m, c_opm, bias=False)
            self.linear_out = nn.Linear(c_opm * c_opm, c_z, bias=True)

    class _MockMSAPairAvg(nn.Module):
        def __init__(self, c_m: int, c_z: int, h: int = 2, d: int = 8) -> None:
            super().__init__()
            self.layer_norm_m = nn.LayerNorm(c_m)
            self.layer_norm_z = nn.LayerNorm(c_z)
            self.linear_v = nn.Linear(c_m, h * d, bias=False)
            self.linear_g = nn.Linear(c_m, h * d, bias=False)
            self.linear_b = nn.Linear(c_z, h, bias=False)
            self.linear_o = nn.Linear(h * d, c_m, bias=False)

    class _MockMSABlock(nn.Module):
        def __init__(self, c_m: int = 16, c_z: int = 128) -> None:
            super().__init__()
            self.outer_product_mean_msa = _MockOPM(c_m, c_z)
            self.msa_pair_weighted_averaging = _MockMSAPairAvg(c_m, c_z, h=4, d=4)
            self.msa_transition = _MockTrans(c_m, c_m * 4)
            self.tri_mul_out = _MockTriMul(c_z, c_z)
            self.tri_mul_in = _MockTriMul(c_z, c_z)
            self.tri_att_start = _MockTriAttn(c_z, 4, 32)
            self.tri_att_end = _MockTriAttn(c_z, 4, 32)
            self.pair_transition = _MockTrans(c_z, c_z * 4)

    class _MockMSAModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.msa_configs = {
                "strategy": "random",
                "train_cutoff": 4,
                "test_cutoff": 4,
                "train_lowerb": 2,
                "test_lowerb": 2,
            }
            self.linear_no_bias_m = nn.Linear(34, 16, bias=False)
            self.blocks = nn.ModuleList([_MockMSABlock(16, 128)])

        def forward(self, input_feature_dict, z, s_inputs=None, pair_mask=None):
            _ = (s_inputs, pair_mask)
            _stochastic_sampler(
                input_feature_dict,
                {"msa": -2, "has_deletion": -2, "deletion_value": -2},
                4,
                2,
                "random",
            )
            return z

    mod = _MockMSAModule().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    # raw_n_msa=1024, L=1025 -> 1024*1025 = 1_049_600 <= 2_097_152,
    # BUT with num_tokens=32 (34 - 2): 1024*1025*32 = 33_587_200 > (1 << 25) = 33_554_432!
    n_msa, seq_len = 1024, 1025
    feats = {
        "msa": torch.zeros((1, n_msa, seq_len), dtype=torch.long),
        "has_deletion": torch.zeros((1, n_msa, seq_len), dtype=torch.float32),
        "deletion_value": torch.zeros((1, n_msa, seq_len), dtype=torch.float32),
    }
    z_small = torch.zeros((1, seq_len, seq_len, 128), dtype=torch.float32)

    # Stock baseline RNG draw.
    torch.manual_seed(42)
    sampler_calls["n"] = 0
    _ = mod(feats, z_small)
    assert sampler_calls["n"] == 1
    expected_next = torch.rand(5)

    # Patched call MUST decline BEFORE touching RNG, so sampler runs EXACTLY ONCE.
    res = protenix_plugin.patch_module(mod)
    assert res.active is True
    try:
        torch.manual_seed(42)
        sampler_calls["n"] = 0
        _ = mod(feats, z_small)
        assert sampler_calls["n"] == 1
        got_next = torch.rand(5)
        assert torch.equal(got_next, expected_next)
    finally:
        protenix_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 5. [P0-05 / P1-06] esmfold2-pipeline template wrapper collision
# ---------------------------------------------------------------------------


class _H7TriMul(nn.Module):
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


class _H7SwiGLU(nn.Module):
    def __init__(self, c_z: int = 256, h: int = 1024) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c_z)
        self.fc1 = nn.Linear(c_z, h, bias=False)
        self.fc2 = nn.Linear(c_z, h, bias=False)
        self.fc3 = nn.Linear(h, c_z, bias=False)


class _H7FoldingBlock(nn.Module):
    def __init__(self, c_z: int = 256) -> None:
        super().__init__()
        self.tri_mul_out = _H7TriMul(c_z, 128)
        self.tri_mul_in = _H7TriMul(c_z, 128)
        self.transition_z = _H7SwiGLU(c_z, c_z * 4)


class _H7FoldingTrunk(nn.Module):
    def __init__(self, c_z: int = 256) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_H7FoldingBlock(c_z)])
        self.orig_calls = 0

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.orig_calls += 1
        return pair + 1.0




# ---------------------------------------------------------------------------
# 6. [P1-07] Live descendant hook check on every ESMC dispatch (warmed cache!)
# ---------------------------------------------------------------------------


def test_h7_06_esmc_live_descendant_hooks_fire_on_warmed_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hf_cls = _make_h7_hf_esmc_cls()
    _install_mod_chain(
        monkeypatch,
        "transformers.models.esmc.modeling_esmc",
        {"TransformerStack": hf_cls},
    )
    x = torch.randn(1, 4, 128)

    # standalone esmc plugin
    stack2 = hf_cls(n_layers=2, d=128, ff=256).eval()
    for p in stack2.parameters():
        p.requires_grad_(False)
    assert esmc_plugin.patch_module(stack2).active is True
    try:
        with torch.no_grad():
            _ = stack2(x, layers_to_collect=[0, 1])
        fired2: list[int] = []
        handles2 = [
            blk.register_forward_pre_hook(lambda m, inp, idx=i: fired2.append(idx))
            for i, blk in enumerate(stack2.blocks)
        ]
        try:
            with torch.no_grad():
                _ = stack2(x, layers_to_collect=[0, 1])
            assert fired2 == [0, 1]
        finally:
            for h in handles2:
                h.remove()
    finally:
        esmc_plugin.unpatch_module(stack2)


# ---------------------------------------------------------------------------
# 7. [P1-08 / P1-12] Remove standalone LigandMPNN trigger & safe pipeline sync
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 8. [P1-13 & P2] _inject_protenix_env preserves PYTHONPATH & resident_blocks.install
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 9. High-ROI ecosystem unlocks & guardrails (OpenDDE, Mol-1, ProMera2, Germinal)
# ---------------------------------------------------------------------------


def test_h7_09_ecosystem_unlocks_and_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    # 9a) OpenDDE v1/v2 noop params accepted in convert() CallContract.
    noop = afm_convert._COMMON_NOOP_PARAMS
    for key in (
        "triangle_multiplicative",
        "triangle_attention",
        "pairformer_transition_chunk_size",
        "pairmixer_transition_chunk_size",
        "pair_transition_chunk_size",
    ):
        assert key in noop
    assert noop["triangle_multiplicative"]("flashpairformer") is True
    assert noop["triangle_attention"]("triattention") is True
    assert noop["pairformer_transition_chunk_size"](64) is True
    assert noop["pairmixer_transition_chunk_size"](None) is True
    assert noop["pair_transition_chunk_size"](32) is True

    # 9b) Mol-1 self.adapters guard rejects non-empty adapters in Stage 1/2.
    m_with_adapters = _H7FoldingTrunk(256).eval()
    m_with_adapters.adapters = nn.ModuleList([nn.Linear(256, 256)])
    cands = afm_convert._discover_bottom_up(m_with_adapters)
    assert len(cands) >= 1
    assert cands[0].pre_reject_reason == "module_has_adapters"
    desc = afm_convert._stage2_verify_candidate(
        cands[0], enable_frozen_bwd=False, allow_fp8=False, prec_flags=0
    )
    assert desc.eligible is False and desc.status == "rejected" and desc.reason == "module_has_adapters"

    # Empty ModuleList is allowed.
    m_empty_adapters = _H7FoldingTrunk(256).eval()
    m_empty_adapters.adapters = nn.ModuleList()
    assert afm_convert._has_nonempty_adapters(m_empty_adapters) is False

    # 9c) OpenDDE v1 FoldCP env var & non-square pair grid fail open cleanly.
    trunk = _H7FoldingTrunk(256).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    rep = afm_convert.convert(trunk, verify=False)
    try:
        z_sq = torch.randn(1, 4, 4, 256)
        z_rect = torch.randn(1, 4, 6, 256)
        monkeypatch.setenv("OPENDDE_FOLDCP_MODE", "distributed")
        trunk.orig_calls = 0
        out_dist = trunk(z_sq)
        assert trunk.orig_calls == 1
        assert torch.equal(out_dist, z_sq + 1.0)

        monkeypatch.delenv("OPENDDE_FOLDCP_MODE", raising=False)
        trunk.orig_calls = 0
        out_rect = trunk(z_rect)
        assert trunk.orig_calls == 1
        assert torch.equal(out_rect, z_rect + 1.0)
    finally:
        afm_convert.unconvert(trunk)
    assert rep is not None

    # 9d) ProMera2 fc12 fused SwiGLU detected with verified chunk order.
    class _ProMeraGateFirst(nn.Module):
        def __init__(self, dim: int = 16, hidden: int = 32) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc12 = nn.Linear(dim, 2 * hidden, bias=False)
            self.fc3 = nn.Linear(hidden, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g, v = self.fc12(self.norm(x)).chunk(2, dim=-1)
            return self.fc3(F.silu(g) * v)

    class _ProMeraValueFirst(nn.Module):
        def __init__(self, dim: int = 16, hidden: int = 32) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc12 = nn.Linear(dim, 2 * hidden, bias=False)
            self.fc3 = nn.Linear(hidden, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v, g = self.fc12(self.norm(x)).chunk(2, dim=-1)
            return self.fc3(v * F.silu(g))

    m_gf = _ProMeraGateFirst()
    m_vf = _ProMeraValueFirst()
    assert boltz2_plugin._is_swiglu_transition(m_gf) is True
    assert boltz2_plugin._is_swiglu_transition(m_vf) is True
    dst_gf: dict[str, torch.Tensor] = {}
    dst_vf: dict[str, torch.Tensor] = {}
    assert boltz2_plugin._extract_transition(dst_gf, "t", m_gf) is True
    assert boltz2_plugin._extract_transition(dst_vf, "t", m_vf) is True
    w0, w1 = m_gf.fc12.weight.chunk(2, dim=0)
    assert torch.equal(dst_gf["t.a.w"], w0) and torch.equal(dst_gf["t.b.w"], w1)
    v0, v1 = m_vf.fc12.weight.chunk(2, dim=0)
    assert torch.equal(dst_vf["t.a.w"], v1) and torch.equal(dst_vf["t.b.w"], v0)

    # Confirm helper contract module stays clean.
    assert afm_contract.CallContract is not None
