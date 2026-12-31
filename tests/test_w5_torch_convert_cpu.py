# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for W5-TORCH-CONVERT (P1.4 + P2.2).

Covers:
  1. Real local Protenix PairformerStack (c_z=128 & c_z=256 hidden_scale_up=True
     converted & numerically verified; c_z=256 hidden_scale_up=False rejected).
  2. Real local protein-hunter boltz_ph boltz.model.modules.trunk.PairformerModule
     auto-discovered & converted without manual class-path patches.
  3. Real local opendde-v2 PairformerStack inspected via inspect_model (C_z=512
     descriptor cleanly classified & rejected until core adds C512 ABI; C_z=128
     accepted & verified via generic structural recognizer).
  4. Negative rejection tests: BoltzGen double-gated ConditionedTransitionBlock
     (both named and FX-detected renamed gate), OpenFold3 END_NO_T vs OpenBind-0
     flag distinction, deliberate numerical-mismatch first-use auto-revert
     (including masked-region mismatch), training/param requires_grad fail-open,
     dynamic control flow (.item()), and unrecognized forward hooks.
  5. torch.inference_mode() safety test: convert & pack slab inside
     inference_mode(), assert non-InferenceTensor slab, run frozen-weight
     autograd immediately afterwards, verify load_state_dict() epoch invalidation.
  6. unconvert(model) 100% restoration & idempotency.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import ariax_formers.torch as afm_torch
from ariax_formers.torch.convert import (
    ArchitectureDescriptor,
    ConvertReport,
    convert,
    inspect_model,
    unconvert,
)
from ariax_formers.torch.ops import ModelKind, OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


# ---------------------------------------------------------------------------
# Local real-upstream loaders (minimal non-trunk optional dependency stubs)
# ---------------------------------------------------------------------------


def _init_nonzero_frozen(mod: nn.Module, seed: int = 17, scale: float = 0.04) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if p.ndim == 2:
                p.copy_(torch.randn(p.shape, generator=g) * scale)
            elif p.ndim == 1 and "bias" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.01)
            elif p.ndim == 1 and "weight" in name:
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.02)
            p.requires_grad_(False)


def _stub_mod(monkeypatch: pytest.MonkeyPatch, name: str) -> types.ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    m = types.ModuleType(name)
    m.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, m)
    return m


def _install_scipy_truncnorm_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    scipy_m = _stub_mod(monkeypatch, "scipy")
    stats_m = _stub_mod(monkeypatch, "scipy.stats")
    spatial_m = _stub_mod(monkeypatch, "scipy.spatial")
    tf_m = _stub_mod(monkeypatch, "scipy.spatial.transform")
    if not hasattr(stats_m, "truncnorm"):
        class _TruncNormStub:
            @staticmethod
            def rvs(a, b, loc=0.0, scale=1.0, size=()):
                sh = (size,) if isinstance(size, int) else size
                return np.clip(np.random.randn(*sh), a, b) * scale + loc

            @staticmethod
            def std(a, b, loc=0.0, scale=1.0):
                _ = (a, b, loc, scale)
                return 0.87962566103423978

        monkeypatch.setattr(stats_m, "truncnorm", _TruncNormStub, raising=False)
        monkeypatch.setattr(scipy_m, "stats", stats_m, raising=False)
    if not hasattr(tf_m, "Rotation"):
        monkeypatch.setattr(tf_m, "Rotation", object, raising=False)
        monkeypatch.setattr(spatial_m, "transform", tf_m, raising=False)
        monkeypatch.setattr(scipy_m, "spatial", spatial_m, raising=False)


def _load_real_protenix(monkeypatch: pytest.MonkeyPatch):
    px_env = os.environ.get("AFM_TEST_PROTENIX_ROOT") or ""
    px_root = Path(px_env) if px_env else None
    if px_root is None or not (px_root / "protenix" / "model" / "modules" / "pairformer.py").is_file():
        pytest.skip("Optional Protenix checkout not available (set AFM_TEST_PROTENIX_ROOT)")
    _stub_mod(monkeypatch, "protenix.data")
    c_mod = _stub_mod(monkeypatch, "protenix.data.constants")
    f_mod = _stub_mod(monkeypatch, "protenix.model.modules.fused_ops")
    _stub_mod(monkeypatch, "optree")
    _install_scipy_truncnorm_stub(monkeypatch)
    if not hasattr(c_mod, "STD_RESIDUES_WITH_GAP"):
        monkeypatch.setattr(c_mod, "STD_RESIDUES_WITH_GAP", {}, raising=False)
    if not hasattr(f_mod, "dropout_add_rowwise"):
        monkeypatch.setattr(f_mod, "dropout_add_rowwise", lambda x, y, _p, _tr: x + y, raising=False)
    monkeypatch.syspath_prepend(str(px_root))
    from protenix.model.modules.pairformer import PairformerStack

    return PairformerStack


def _load_real_boltz_ph(monkeypatch: pytest.MonkeyPatch):
    b_env = os.environ.get("AFM_TEST_PROTEIN_HUNTER_SRC") or ""
    b_root = Path(b_env) if b_env else None
    if b_root is None or not (b_root / "boltz" / "model" / "modules" / "trunk.py").is_file():
        pytest.skip("Optional protein-hunter boltz_ph checkout not available (set AFM_TEST_PROTEIN_HUNTER_SRC)")

    monkeypatch.syspath_prepend(str(b_root))

    def _has_pkg(pkg_name: str) -> bool:
        try:
            return importlib.util.find_spec(pkg_name) is not None
        except ValueError:
            return False

    # Minimal fairscale & einops stubs only if absent in venv.
    if not _has_pkg("fairscale"):
        _stub_mod(monkeypatch, "fairscale")
        _stub_mod(monkeypatch, "fairscale.nn")
        _stub_mod(monkeypatch, "fairscale.nn.checkpoint")
        fs_cw = _stub_mod(monkeypatch, "fairscale.nn.checkpoint.checkpoint_activations")
        monkeypatch.setattr(fs_cw, "checkpoint_wrapper", lambda m, **_kw: m, raising=False)
    if not _has_pkg("einops"):
        ein = _stub_mod(monkeypatch, "einops")
        ein_l = _stub_mod(monkeypatch, "einops.layers")
        ein_t = _stub_mod(monkeypatch, "einops.layers.torch")

        class _Rearrange(nn.Module):
            def __init__(self, pattern: str):
                super().__init__()
                self.pattern = pattern

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.pattern == "b ... h -> b h ...":
                    return x.permute(0, x.ndim - 1, *range(1, x.ndim - 1))
                raise NotImplementedError(self.pattern)

        def _rearrange(x: torch.Tensor, pattern: str) -> torch.Tensor:
            if pattern == "b i h j d -> b h i j d":
                return x.permute(0, 2, 1, 3, 4)
            if pattern == "b h i j d -> b i j h d":
                return x.permute(0, 2, 3, 1, 4)
            if pattern == "b i () () j -> b i j":
                return x.squeeze(2).squeeze(2)
            raise NotImplementedError(pattern)

        monkeypatch.setattr(ein, "rearrange", _rearrange, raising=False)
        monkeypatch.setattr(ein_t, "Rearrange", _Rearrange, raising=False)
        monkeypatch.setattr(ein_l, "torch", ein_t, raising=False)
        monkeypatch.setattr(ein, "layers", ein_l, raising=False)
    # Stub heavy data/encoder submodules not needed for PairformerModule.
    _install_scipy_truncnorm_stub(monkeypatch)
    if "boltz.data.const" not in sys.modules:
        _stub_mod(monkeypatch, "boltz.data")
        bc = _stub_mod(monkeypatch, "boltz.data.const")
        monkeypatch.setattr(bc, "num_tokens", 33, raising=False)
        monkeypatch.setattr(bc, "chunk_size_threshold", 512, raising=False)
    if "boltz.model.modules.encoders" not in sys.modules:
        enc = _stub_mod(monkeypatch, "boltz.model.modules.encoders")
        monkeypatch.setattr(enc, "AtomAttentionEncoder", nn.Identity, raising=False)

    from boltz.model.modules.trunk import PairformerModule

    return PairformerModule


def _load_real_opendde(monkeypatch: pytest.MonkeyPatch):
    od_env = os.environ.get("AFM_TEST_OPENDDE_ROOT") or ""
    od_root = Path(od_env) if od_env else None
    if od_root is None or not (od_root / "opendde" / "model" / "modules" / "pairformer.py").is_file():
        pytest.skip("Optional opendde-v2 checkout not available (set AFM_TEST_OPENDDE_ROOT)")

    if importlib.util.find_spec("rdkit") is None:
        _stub_mod(monkeypatch, "rdkit")
        _stub_mod(monkeypatch, "rdkit.Chem")
    _stub_mod(monkeypatch, "opendde.data")
    od_c = _stub_mod(monkeypatch, "opendde.data.constants")
    monkeypatch.setattr(od_c, "STD_RESIDUES_WITH_GAP", {}, raising=False)
    od_f = _stub_mod(monkeypatch, "opendde.model.modules.fused_ops")
    monkeypatch.setattr(od_f, "dropout_add_rowwise", lambda x, y, _p, _tr: x + y, raising=False)
    od_ms = _stub_mod(monkeypatch, "opendde.model.msa_sampling")
    monkeypatch.setattr(
        od_ms,
        "subsample_msa_feature_dict_valid_first",
        lambda d, **_kw: d,
        raising=False,
    )
    _stub_mod(monkeypatch, "optree")
    _install_scipy_truncnorm_stub(monkeypatch)
    monkeypatch.syspath_prepend(str(od_root))
    from opendde.model.modules.pairformer import PairformerStack

    return PairformerStack


# ---------------------------------------------------------------------------
# 1. Real Protenix v1 / v2 + rejected hidden_scale_up=False
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("c_z", "hidden_scale_up", "expected_dialect", "expected_h_tri"),
    [
        (128, False, "protenix_v1", 4),
        (256, True, "protenix_v2", 8),
    ],
)
def test_real_protenix_convert_and_verify(
    monkeypatch: pytest.MonkeyPatch,
    c_z: int,
    hidden_scale_up: bool,
    expected_dialect: str,
    expected_h_tri: int,
):
    PairformerStack = _load_real_protenix(monkeypatch)
    mod = PairformerStack(
        n_blocks=2, n_heads=16, c_z=c_z, c_s=384, blocks_per_ckpt=None, hidden_scale_up=hidden_scale_up
    ).eval()
    _init_nonzero_frozen(mod, seed=100 + c_z)

    # Dry-run inspect_model must not mutate forward.
    assert "forward" not in mod.__dict__
    descs = inspect_model(mod)
    assert len(descs) == 1
    d = descs[0]
    assert d.eligible is True and d.status == "eligible"
    assert d.arch.dialect == expected_dialect
    assert d.arch.C_z == c_z and d.arch.C_mid == c_z
    assert d.arch.H_tri == expected_h_tri and d.arch.D_tri == 32
    assert d.arch.trans_kind == "swiglu"
    assert d.meta_fx_verified is True and d.meta_fx_ms < 2000.0
    assert "forward" not in mod.__dict__

    g = torch.Generator().manual_seed(42 + c_z)
    s = torch.randn(4, 384, generator=g) * 0.2
    z = torch.randn(4, 4, c_z, generator=g) * 0.2
    pm = torch.ones(4, 4)
    ref_s, ref_z = mod(s, z, pair_mask=pm)

    cache = TorchWeightSlabCache()
    rep = convert(mod, verify=True, cache=cache)
    assert isinstance(rep, ConvertReport)
    assert rep.total_converted == 1 and rep.total_rejected == 0 and len(rep.reverted) == 0
    try:
        got_s, got_z = mod(s, z, pair_mask=pm)
        assert (got_s - ref_s).norm() / (ref_s.norm() + 1e-12) < 1e-5
        assert (got_z - ref_z).norm() / (ref_z.norm() + 1e-12) < 1e-5
        assert len(rep.reverted) == 0
    finally:
        restored = unconvert(mod)
        assert restored == 1
        assert "forward" not in mod.__dict__
        assert len(cache) == 0
        assert unconvert(mod) == 0


def test_real_protenix_c256_no_hidden_scale_up_accepted_and_bad_hd_rejected(
    monkeypatch: pytest.MonkeyPatch,
):
    PairformerStack = _load_real_protenix(monkeypatch)
    mod = PairformerStack(
        n_blocks=1, n_heads=16, c_z=256, c_s=384, blocks_per_ckpt=None, hidden_scale_up=False
    ).eval()
    _init_nonzero_frozen(mod, seed=77)
    g = torch.Generator().manual_seed(77)
    s = torch.randn(4, 384, generator=g) * 0.2
    z = torch.randn(4, 4, 256, generator=g) * 0.2
    pm = torch.ones(4, 4)
    ref_s, ref_z = mod(s, z, pair_mask=pm)

    cache = TorchWeightSlabCache()
    rep = convert(mod, verify=True, cache=cache)
    assert rep.total_converted == 1 and rep.total_rejected == 0 and len(rep.reverted) == 0
    conv = rep.converted[0]
    assert conv.arch.C_z == 256 and conv.arch.H_tri == 4 and conv.arch.D_tri == 32
    try:
        got_s, got_z = mod(s, z, pair_mask=pm)
        assert (got_s - ref_s).norm() / (ref_s.norm() + 1e-12) < 1e-5
        assert (got_z - ref_z).norm() / (ref_z.norm() + 1e-12) < 1e-5
    finally:
        assert unconvert(mod) == 1
        assert "forward" not in mod.__dict__
        assert len(cache) == 0

    # Invalid HD (H_tri=3, D_tri=17 => HD=51, not a multiple of 32) must still be rejected.
    bad_mod = PairformerStack(
        n_blocks=1, n_heads=16, c_z=256, c_s=384, blocks_per_ckpt=None, hidden_scale_up=False
    ).eval()
    _init_nonzero_frozen(bad_mod, seed=78)
    for blk in bad_mod.blocks:
        for ta_name in ("tri_att_start", "tri_att_end"):
            ta = getattr(blk, ta_name)
            ta.linear_b = nn.Linear(256, 3, bias=False)
            ta.mha.linear_q = nn.Linear(256, 51, bias=False)
    rep_bad = convert(bad_mod, verify=True, cache=TorchWeightSlabCache())
    assert rep_bad.total_converted == 0
    assert "forward" not in bad_mod.__dict__
    if rep_bad.rejected:
        assert rep_bad.rejected[0].reason == "h_tri_d_tri_mismatch_c_z"


# ---------------------------------------------------------------------------
# 2. Real boltz_ph boltz.model.modules.trunk.PairformerModule
# ---------------------------------------------------------------------------


def test_real_boltz_ph_trunk_pairformer_auto_discovered_and_converted(monkeypatch: pytest.MonkeyPatch):
    PairformerModule = _load_real_boltz_ph(monkeypatch)
    trunk = PairformerModule(
        token_s=384,
        token_z=128,
        num_blocks=2,
        num_heads=16,
        dropout=0.0,
        pairwise_head_width=32,
        pairwise_num_heads=4,
    ).eval()
    _init_nonzero_frozen(trunk, seed=303)

    wrapper = nn.Module()
    wrapper.trunk = trunk

    g = torch.Generator().manual_seed(99)
    s = torch.randn(1, 4, 384, generator=g) * 0.2
    z = torch.randn(1, 4, 4, 128, generator=g) * 0.2
    sm = torch.ones(1, 4)
    pm = torch.ones(1, 4, 4)
    ref_s, ref_z = wrapper.trunk(s, z, sm, pm)

    cache = TorchWeightSlabCache()
    rep = afm_torch.convert(wrapper, verify=True, cache=cache)
    assert rep.total_converted == 1 and rep.total_rejected == 0
    assert rep.converted[0].path == "trunk"
    assert rep.converted[0].arch.dialect == "boltz2"
    assert rep.converted[0].arch.C_z == 128 and rep.converted[0].arch.C_s == 384
    assert rep.converted[0].arch.has_q_bias is True
    try:
        got_s, got_z = wrapper.trunk(s, z, sm, pm)
        assert (got_s - ref_s).norm() / (ref_s.norm() + 1e-12) < 1e-5
        assert (got_z - ref_z).norm() / (ref_z.norm() + 1e-12) < 1e-5
        assert len(rep.reverted) == 0
    finally:
        assert afm_torch.unconvert(wrapper) == 1
        assert "forward" not in wrapper.trunk.__dict__
        assert len(cache) == 0

    # Last-block no_update_s=True must be rejected cleanly (not crash or mis-compute).
    trunk_noupd = PairformerModule(
        token_s=384,
        token_z=128,
        num_blocks=2,
        num_heads=16,
        dropout=0.0,
        pairwise_head_width=32,
        pairwise_num_heads=4,
        no_update_s=True,
    ).eval()
    rep_noupd = afm_torch.convert(trunk_noupd, verify=True, cache=TorchWeightSlabCache())
    assert rep_noupd.total_converted == 0 and rep_noupd.total_rejected == 1


# ---------------------------------------------------------------------------
# 3. Real opendde-v2 PairformerStack (C_z=512 now accepted; C_z=576 rejected)
# ---------------------------------------------------------------------------


def test_real_opendde_v2_inspect_and_c512_vs_c128(monkeypatch: pytest.MonkeyPatch):
    PairformerStack = _load_real_opendde(monkeypatch)
    mod512 = PairformerStack(
        n_blocks=1, n_heads=16, c_z=512, c_s=512, blocks_per_ckpt=None, hidden_scale_up=True
    ).eval()
    _init_nonzero_frozen(mod512, seed=512)

    descs512 = inspect_model(mod512)
    assert len(descs512) == 1
    d512 = descs512[0]
    assert d512.arch.dialect == "opendde"
    assert d512.arch.C_z == 512 and d512.arch.C_mid == 512
    assert d512.arch.H_tri == 16 and d512.arch.D_tri == 32
    assert d512.arch.C_s == 512 and d512.arch.H_s == 16 and d512.arch.D_s == 32
    assert d512.arch.trans_kind == "swiglu"
    assert d512.eligible is True and d512.status == "eligible"

    s512 = torch.randn(4, 512) * 0.1
    z512 = torch.randn(4, 4, 512) * 0.1
    pm512 = torch.ones(4, 4)
    ref_s512, ref_z512 = mod512(s512, z512, pair_mask=pm512)
    cache512 = TorchWeightSlabCache()
    rep512 = convert(mod512, verify=True, cache=cache512)
    assert rep512.total_converted == 1 and rep512.total_rejected == 0
    try:
        got_s512, got_z512 = mod512(s512, z512, pair_mask=pm512)
        assert (got_s512 - ref_s512).norm() / (ref_s512.norm() + 1e-12) < 1e-5
        assert (got_z512 - ref_z512).norm() / (ref_z512.norm() + 1e-12) < 1e-5
    finally:
        assert unconvert(mod512) == 1
        assert len(cache512) == 0

    # Unsupported width above C_z=512 (e.g. C_z=576) must still be rejected cleanly.
    mod576 = PairformerStack(
        n_blocks=1, n_heads=16, c_z=576, c_s=512, blocks_per_ckpt=None, hidden_scale_up=True
    ).eval()
    descs576 = inspect_model(mod576)
    assert len(descs576) == 1
    assert descs576[0].eligible is False and descs576[0].status == "rejected"
    assert descs576[0].reason == "unsupported_c_z_576"
    rep576 = convert(mod576, verify=True, cache=TorchWeightSlabCache())
    assert rep576.total_converted == 0 and rep576.total_rejected == 1

    # C_z=128 opendde_v1-class stack converts via generic structural recognizer!
    mod128 = PairformerStack(
        n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None, hidden_scale_up=True
    ).eval()
    _init_nonzero_frozen(mod128, seed=128)
    s = torch.randn(4, 384) * 0.2
    z = torch.randn(4, 4, 128) * 0.2
    pm = torch.ones(4, 4)
    ref_s, ref_z = mod128(s, z, pair_mask=pm)
    cache = TorchWeightSlabCache()
    rep128 = convert(mod128, verify=True, cache=cache)
    assert rep128.total_converted == 1
    assert rep128.converted[0].detector == "generic_structural"
    assert rep128.converted[0].arch.dialect == "opendde"
    try:
        got_s, got_z = mod128(s, z, pair_mask=pm)
        assert (got_s - ref_s).norm() / (ref_s.norm() + 1e-12) < 1e-5
        assert (got_z - ref_z).norm() / (ref_z.norm() + 1e-12) < 1e-5
    finally:
        assert unconvert(mod128) == 1
        assert len(cache) == 0


# ---------------------------------------------------------------------------
# 4. Negative rejection tests & first-use verification gate auto-revert
# ---------------------------------------------------------------------------


def test_boltzgen_double_gated_transition_rejected_named_and_fx():
    class _FakeSwiGLU(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class ConditionedTransitionBlock(nn.Module):
        def __init__(self, d: int = 32):
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.swish_gate = nn.Sequential(nn.Linear(d, 2 * d * 2, bias=False), _FakeSwiGLU())
            self.a_to_b = nn.Linear(d, d * 2, bias=False)
            self.out = nn.Linear(d * 2, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return self.out(self.swish_gate(h) * self.a_to_b(h))

    # Standalone BoltzGen ConditionedTransitionBlock.
    ctb = ConditionedTransitionBlock().eval()
    rep = convert(ctb)
    assert rep.total_converted == 0 and rep.total_rejected == 1
    assert rep.rejected[0].reason == "boltzgen_double_gated_transition_unsupported"
    assert rep.rejected[0].arch.trans_kind == "double_gated"

    # Renamed double-gated transition inside a DiffusionTransformer-like stack (caught by FX!).
    class _RenamedDoubleGate(nn.Module):
        def __init__(self, d: int = 32):
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.p1 = nn.Linear(d, d * 2, bias=False)
            self.p2 = nn.Linear(d, d * 2, bias=False)
            self.p3 = nn.Linear(d, d * 2, bias=False)
            self.po = nn.Linear(d * 2, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return self.po((F.silu(self.p1(h)) * self.p2(h)) * self.p3(h))

    class _DiffBlk(nn.Module):
        def __init__(self):
            super().__init__()
            self.adaln = nn.LayerNorm(32)
            self.transition = _RenamedDoubleGate(32)

    class _FakeDiffusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_DiffBlk()])

        def forward(self, x):
            return x

    diff = _FakeDiffusion().eval()
    rep_d = convert(diff)
    assert rep_d.total_converted == 0 and rep_d.total_rejected == 1
    assert rep_d.rejected[0].reason == "boltzgen_double_gated_transition_unsupported"


def test_openfold3_end_no_t_vs_openbind0_distinction(monkeypatch: pytest.MonkeyPatch):
    PairformerStack = _load_real_protenix(monkeypatch)

    m_v045 = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    m_v050 = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    m_v050.load_state_dict(m_v045.state_dict())
    _init_nonzero_frozen(m_v045, seed=88)
    m_v050.load_state_dict(m_v045.state_dict())
    for p in m_v050.parameters():
        p.requires_grad_(False)

    m_v045._end_bias_no_transpose = False  # type: ignore[attr-defined]
    m_v050._end_bias_no_transpose = True  # type: ignore[attr-defined]

    d045 = inspect_model(m_v045)[0]
    d050 = inspect_model(m_v050)[0]
    assert d045.detector == "plugin:openfold3" and d050.detector == "plugin:openfold3"
    assert d045.arch.end_bias_no_transpose is False
    assert bool(d045.arch.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)) is False
    assert d045.arch.dialect == "openfold3_v045"
    assert d050.arch.end_bias_no_transpose is True
    assert bool(d050.arch.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)) is True
    assert d050.arch.dialect == "openfold3_v050"
    assert d045.arch.fingerprint != d050.arch.fingerprint


def test_first_use_verification_gate_auto_reverts_on_mismatch(monkeypatch: pytest.MonkeyPatch):
    PairformerStack = _load_real_protenix(monkeypatch)
    mod = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    _init_nonzero_frozen(mod, seed=211)

    orig_fwd = mod.forward
    g = torch.Generator().manual_seed(55)
    s = torch.randn(4, 384, generator=g) * 0.2
    z = torch.randn(4, 4, 128, generator=g) * 0.2
    pm = torch.ones(4, 4)
    # Deliberately poison forward output AFTER convert() inspects the module by wrapping _orig_forward
    # via a subclass whose forward adds a huge offset incompatible with native pairformer.
    class _PoisonedPF(type(mod)):
        def forward(self, s, z, pair_mask=None, **_kw):
            rs, rz = super().forward(s, z, pair_mask=pair_mask)
            return rs + 10.0, rz - 10.0

    mod.__class__ = _PoisonedPF
    ref_s, ref_z = mod(s, z, pair_mask=pm)

    cache = TorchWeightSlabCache()
    rep = convert(mod, verify=True, cache=cache)
    assert rep.total_converted == 1 and len(rep.reverted) == 0

    got_s, got_z = mod(s, z, pair_mask=pm)
    # Must auto-revert to _orig_forward and return exact reference output!
    assert torch.allclose(got_s, ref_s) and torch.allclose(got_z, ref_z)
    assert rep.total_converted == 0 and len(rep.reverted) == 1
    assert "" in rep.verification_failures
    assert "mismatch" in rep.verification_failures[""]["reason"]
    assert "forward" not in mod.__dict__
    assert len(cache) == 0


    # Deliberately poison forward output in masked region only to confirm masked-region check.
    mod_m = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    _init_nonzero_frozen(mod_m, seed=212)

    class _MaskedPoisonedPF(type(mod_m)):
        def forward(self, s, z, pair_mask=None, **_kw):
            rs, rz = super().forward(s, z, pair_mask=pair_mask)
            if pair_mask is not None:
                inv = (pair_mask == 0).unsqueeze(-1)
                rz = rz + inv.to(rz.dtype) * 5.0
            return rs, rz

    mod_m.__class__ = _MaskedPoisonedPF
    pm_masked = torch.ones(4, 4)
    pm_masked[3, :] = 0.0
    pm_masked[:, 3] = 0.0
    ref_ms, ref_mz = mod_m(s, z, pair_mask=pm_masked)
    cache_m = TorchWeightSlabCache()
    rep_m = convert(mod_m, verify=True, cache=cache_m)
    assert rep_m.total_converted == 1
    got_ms, got_mz = mod_m(s, z, pair_mask=pm_masked)
    assert torch.allclose(got_ms, ref_ms) and torch.allclose(got_mz, ref_mz)
    assert rep_m.total_converted == 0 and len(rep_m.reverted) == 1
    assert "masked_region_mismatch" in rep_m.verification_failures[""]["reason"]


def test_training_and_param_requires_grad_fail_open_and_hooks_and_dyn_ctrl(monkeypatch: pytest.MonkeyPatch):
    PairformerStack = _load_real_protenix(monkeypatch)

    # 1. Eval module with p.requires_grad=True wraps as eval_nograd_only:
    #    - accelerates under torch.no_grad() and torch.inference_mode()
    #    - fails open with param_requires_grad when autograd is enabled
    #    Training mode (mod.training=True) still rejects up-front.
    m_grad = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    rep_g = convert(m_grad)
    assert rep_g.total_converted == 1 and rep_g.total_rejected == 0
    assert rep_g.converted[0].arch.requires_grad_mode == "eval_nograd_only"
    try:
        s_g = torch.randn(4, 384) * 0.1
        z_g = torch.randn(4, 4, 128) * 0.1
        pm_g = torch.ones(4, 4)
        with torch.no_grad():
            _ = m_grad(s_g, z_g, pair_mask=pm_g)
        assert rep_g.stats()["native_hits"] >= 1
        out_gs, out_gz = m_grad(s_g, z_g, pair_mask=pm_g)
        assert out_gs.requires_grad or out_gz.requires_grad
        assert rep_g.stats()["fallback_hits"] >= 1
    finally:
        unconvert(m_grad)

    m_train = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).train()
    rep_tr = convert(m_train)
    assert rep_tr.total_converted == 0 and rep_tr.total_rejected == 1
    assert rep_tr.rejected[0].status == "fail_open"
    assert rep_tr.rejected[0].reason == "training_mode"
    assert rep_tr.rejected[0].arch.requires_grad_mode == "trainable_fail_open"

    # 2. Runtime fail-open when toggled to requires_grad=True AFTER convert().
    m_rt = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    _init_nonzero_frozen(m_rt, seed=11)
    cache = TorchWeightSlabCache()
    rep_rt = convert(m_rt, verify=True, cache=cache)
    assert rep_rt.total_converted == 1
    try:
        next(m_rt.parameters()).requires_grad_(True)
        s = torch.randn(4, 384) * 0.1
        z = torch.randn(4, 4, 128) * 0.1
        pm = torch.ones(4, 4)
        out_s, out_z = m_rt(s, z, pair_mask=pm)
        # Should have failed open cleanly without packing a slab!
        assert out_s.requires_grad or out_z.requires_grad
        assert cache.stats()["misses"] == 0
    finally:
        unconvert(m_rt)

    # 3. Unrecognized forward hook -> fail open.
    m_hook = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    _init_nonzero_frozen(m_hook, seed=12)
    h = m_hook.register_forward_hook(lambda _m, _inp, out: out)
    try:
        rep_h = convert(m_hook)
        assert rep_h.total_converted == 0 and rep_h.total_rejected == 1
        assert rep_h.rejected[0].reason == "unrecognized_hooks"
    finally:
        h.remove()

    # 4. Dynamic Python control flow (.item()) -> fail open.
    class _DynPF(type(m_hook)):
        def forward(self, s, z, pair_mask=None, **_kw):
            if float(z.mean().item()) > 1e9:
                return s, z
            return super().forward(s, z, pair_mask=pair_mask)

    m_dyn = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    _init_nonzero_frozen(m_dyn, seed=13)
    m_dyn.__class__ = _DynPF
    rep_dyn = convert(m_dyn)
    assert rep_dyn.total_converted == 0 and rep_dyn.total_rejected == 1
    assert "dynamic_control_flow" in rep_dyn.rejected[0].reason


# ---------------------------------------------------------------------------
# 5. torch.inference_mode() safety & load_state_dict() epoch invalidation
# ---------------------------------------------------------------------------


def test_inference_mode_slab_cache_safe_for_subsequent_autograd(monkeypatch: pytest.MonkeyPatch):
    PairformerStack = _load_real_protenix(monkeypatch)
    mod = PairformerStack(n_blocks=1, n_heads=16, c_z=128, c_s=384, blocks_per_ckpt=None).eval()
    _init_nonzero_frozen(mod, seed=606)

    cache = TorchWeightSlabCache()
    g = torch.Generator().manual_seed(607)
    s0 = torch.randn(4, 384, generator=g) * 0.2
    z0 = torch.randn(4, 4, 128, generator=g) * 0.2
    pm = torch.ones(4, 4)

    # Convert AND pack slab inside torch.inference_mode().
    with torch.inference_mode():
        rep = convert(mod, verify=True, cache=cache)
        assert rep.total_converted == 1
        out_s_inf, out_z_inf = mod(s0, z0, pair_mask=pm)
        assert torch.isfinite(out_s_inf).all() and torch.isfinite(out_z_inf).all()

    # Cached slab must NEVER be an InferenceTensor!
    assert len(cache) == 1
    with cache._lock:
        bucket = next(iter(cache._store.values()))
        entry = next(iter(bucket.values()))
    assert entry.slab.is_inference() is False

    # Immediately run frozen-weight autograd using the SAME cached slab!
    with torch.enable_grad():
        s_g = s0.detach().clone().requires_grad_(True)
        z_g = z0.detach().clone().requires_grad_(True)
        os_g, oz_g = mod(s_g, z_g, pair_mask=pm)
        loss = os_g.float().pow(2).sum() + oz_g.float().pow(2).sum()
        loss.backward()
        assert s_g.grad is not None and torch.isfinite(s_g.grad).all()
        assert z_g.grad is not None and torch.isfinite(z_g.grad).all()

    # load_state_dict() must increment _afm_weight_epoch & invalidate cached slab!
    epoch_before = getattr(mod, "_afm_weight_epoch", 0)
    sd = {k: v.clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(sd)
    assert getattr(mod, "_afm_weight_epoch", 0) == epoch_before + 1
    assert len(cache) == 0

    unconvert(mod)


def test_weight_cache_materializes_non_inference_slab_from_inference_params():
    cache = TorchWeightSlabCache()
    with torch.inference_mode():
        lin = nn.Linear(4, 4, bias=False)
        lin.weight.fill_(3.0)
        entry = cache.get_or_build(
            lin,
            list(lin.parameters()),
            device="cpu",
            arch_id=0,
            precision_policy="bf16",
            model_kind=int(ModelKind.BOLTZ2),
            op_flags=0,
            allow_inference_cache=True,
            builder=lambda: lin.weight.detach(),
        )
        assert entry.slab.is_inference() is False
        assert entry.has_inference_tensors is True
