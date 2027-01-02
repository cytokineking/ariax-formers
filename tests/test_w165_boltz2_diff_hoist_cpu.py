# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Track W165-B:
  1. Boltz-2 Issue 2a: AtomDiffusion.preconditioned_network_forward capture in
     DiffusionGraphRunner (scalar sigma promotion, semi-static conditional copy-in
     across 200 steps & 90 folds with zero stale PairBiasHoistCache bias,
     sample() entry wiring, dedicated runner isolation, unpatch cleanup, fail-open).
  2. Boltz-2 Issue 1 caller: fused pairformer_fwd dispatch with OpFlag.SINGLE_SEQ_FP32
     and clean fallbacks (flag==0, s_post_norm present, unsupported error, CPU, hooks).
  3. OpenDDE-v2 & Protenix v2 parent-scope pair-bias hoist guard fix
     ([L,L,C] vs [1,L,L,C] vs [B,L,L,C]), resolve_parent_hoist_inputs for
     z/z_trunk/pair_z/trunk_embeddings['z']/network_condition_kwargs, convert()
     parent DiffusionModule hoist scope wiring & unconvert(), and 199/200 hits.
"""
from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.plugins import opendde as opendde_plugin
from ariax_formers.plugins import protenix as protenix_plugin
from ariax_formers.torch import diffusion_graph as dg
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

afm_convert = importlib.import_module("ariax_formers.torch.convert")


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return torch.device("cuda", 0)


def _as_fake_cuda(t: torch.Tensor) -> _FakeCudaTensor:
    return t.as_subclass(_FakeCudaTensor)


class _CpuGraphHandle:
    def __init__(self, fn: Any, dyn_bufs: tuple[Any, ...], merged_kw: dict[str, Any]) -> None:
        self._fn = fn
        self._dyn_bufs = dyn_bufs
        self._merged_kw = merged_kw
        self.replays = 0
        self.out = fn(*dyn_bufs, **merged_kw)

    def replay(self) -> None:
        self.replays += 1
        res = self._fn(*self._dyn_bufs, **self._merged_kw)
        self.out.copy_(res)


def _make_cpu_backend(capture_log: list[_CpuGraphHandle], *, warmup: bool = False):
    def _backend(fn: Any, dyn_bufs: tuple[Any, ...], merged_kw: dict[str, Any], warmup_iters: int):
        if warmup:
            for _ in range(max(1, int(warmup_iters))):
                fn(*dyn_bufs, **merged_kw)
        h = _CpuGraphHandle(fn, dyn_bufs, merged_kw)
        capture_log.append(h)
        return h, h.out

    return _backend


# ---------------------------------------------------------------------------
# Deliverable 1: Boltz-2 AtomDiffusion.preconditioned_network_forward capture
# ---------------------------------------------------------------------------


def test_w165_precond_200_steps_scalar_sigma_and_dedicated_runner() -> None:
    torch.manual_seed(0)
    captures: list[_CpuGraphHandle] = []

    class _FakeAtomDiff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.5))

        def forward(self, *, r_noisy: torch.Tensor, times: torch.Tensor, s_trunk: torch.Tensor) -> torch.Tensor:
            return r_noisy + times + s_trunk

        def sample(self, atom_mask: torch.Tensor, **nc: Any) -> torch.Tensor:
            return atom_mask

        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
            training: bool = False,
        ) -> torch.Tensor:
            assert training is False
            batch = noised_atom_coords.shape[0]
            if isinstance(sigma, (float, int)):
                sigma = torch.full((batch,), float(sigma), dtype=torch.float32, device=noised_atom_coords.device)
            sig = sigma.reshape(batch, 1, 1)
            s_trunk = network_condition_kwargs["s_trunk"]
            z_trunk = network_condition_kwargs["z_trunk"]
            s_inputs = network_condition_kwargs["s_inputs"]
            feats_m = network_condition_kwargs["feats"]["atom_mask"]
            rpe = network_condition_kwargs["relative_position_encoding"]
            mult = float(network_condition_kwargs["multiplicity"])
            ttb = network_condition_kwargs["diffusion_conditioning"]["token_trans_bias"]
            bias = (z_trunk.mean(dim=(1, 2), keepdim=False) + ttb.mean(dim=(1, 2), keepdim=False)).mean(dim=-1)
            return (
                noised_atom_coords * (sig * 0.1 + 1.0)
                + s_trunk.mean(dim=1, keepdim=True)
                + s_inputs.mean(dim=1, keepdim=True)
                + rpe.mean(dim=1, keepdim=True)
                + feats_m.unsqueeze(-1)
                + bias.reshape(batch, 1, 1)
                + mult * self.scale
            )

    ad = _FakeAtomDiff().eval()
    for p in ad.parameters():
        p.requires_grad_(False)
    ref_fn = ad.preconditioned_network_forward

    res = b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures)
    )
    assert res.active is True
    assert "_FakeAtomDiff.forward" in res.patched_symbols
    assert "_FakeAtomDiff.sample" in res.patched_symbols
    assert "_FakeAtomDiff.preconditioned_network_forward" in res.patched_symbols

    # Dedicated runner isolated from forward runner.
    assert ad in b2_plugin._DIFF_GRAPH_RUNNERS
    assert ad in b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS
    assert b2_plugin._DIFF_GRAPH_RUNNERS[ad] is not b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS[ad]
    assert b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS[ad].warmup_iters >= 1

    try:
        nc = {
            "s_trunk": torch.randn(1, 4, 3),
            "z_trunk": torch.randn(1, 4, 4, 6),
            "s_inputs": torch.randn(1, 4, 3),
            "relative_position_encoding": torch.randn(1, 4, 3),
            "diffusion_conditioning": {"token_trans_bias": torch.randn(1, 4, 4, 6)},
            "feats": {"atom_mask": torch.ones(1, 5)},
            "multiplicity": 1,
        }
        sigmas = torch.linspace(160.0, 0.0004, 200).tolist()
        with torch.no_grad():
            for i, sig in enumerate(sigmas):
                coords = torch.randn(1, 5, 3)
                out = ad.preconditioned_network_forward(
                    coords, float(sig), network_condition_kwargs=nc
                )
                ref = ref_fn(coords, float(sig), network_condition_kwargs=nc)
                assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), f"mismatch at step {i}"
                # Verify clone_output=True: mutating returned tensor never corrupts static buffer.
                out.zero_()

        st_all = b2_plugin.get_diff_graph_stats(ad)
        assert st_all["forward"]["captures"] == 0
        st = st_all["preconditioned_network_forward"]
        assert st["captures"] == 1
        assert st["replays"] == 199
        assert st["semi_static_copy_calls"] == 0
        assert st["semi_static_skip_hits"] > 0
        assert len(captures) == 1 and captures[0].replays == 199

        # Different multiplicity creates a distinct graph key (no stale replay).
        nc_m2 = dict(nc, multiplicity=2)
        with torch.no_grad():
            c0 = torch.randn(1, 5, 3)
            out_m2 = ad.preconditioned_network_forward(c0, 2.0, network_condition_kwargs=nc_m2)
            assert torch.allclose(out_m2, ref_fn(c0, 2.0, network_condition_kwargs=nc_m2), atol=1e-5)
        assert b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]["captures"] == 2

        # bf16 coords promote float sigma to float32 (avoiding bf16 rounding of sigma_min=0.0004).
        promoted = b2_plugin._promote_sigma_scalar(0.0004, torch.zeros(2, 5, 3, dtype=torch.bfloat16), torch)
        assert promoted.dtype == torch.float32
        assert tuple(promoted.shape) == (2,)
        assert abs(float(promoted[0]) - 0.0004) < 1e-7

        # Fail-open checks: training=True kwarg, module.training, autograd enabled.
        c_fb = torch.randn(1, 5, 3)
        prev_caps = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]["captures"]
        with torch.enable_grad():
            _ = ad.preconditioned_network_forward(c_fb, 1.0, network_condition_kwargs=nc)
        with torch.no_grad():
            with pytest.raises(AssertionError):
                _ = ad.preconditioned_network_forward(c_fb, 1.0, network_condition_kwargs=nc, training=True)
        ad.train()
        with torch.no_grad():
            _ = ad.preconditioned_network_forward(c_fb, 1.0, network_condition_kwargs=nc)
        ad.eval()
        assert b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]["captures"] == prev_caps
    finally:
        u_res = b2_plugin.unpatch_module(ad)
        assert u_res.reason == "unpatched"

    # Verify full cleanup of all 3 methods and both runners.
    assert "forward" not in ad.__dict__
    assert "sample" not in ad.__dict__
    assert "preconditioned_network_forward" not in ad.__dict__
    assert b2_plugin.get_diff_graph_stats(ad) == {}


def test_w165_precond_90_folds_reuse_single_capture_with_hoist_cache_refresh() -> None:
    torch.manual_seed(3)
    captures: list[_CpuGraphHandle] = []
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    bias_builds = {"n": 0}

    class _FakeAtomDiffHoisted(nn.Module):
        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            assert dg.current_parent_hoist_scope() is not None
            batch = noised_atom_coords.shape[0]
            sig = sigma.reshape(batch, 1, 1) if isinstance(sigma, torch.Tensor) else float(sigma)
            z_trunk = network_condition_kwargs["z_trunk"]
            s_trunk = network_condition_kwargs["s_trunk"]
            z_eph = F.layer_norm(z_trunk.float(), (z_trunk.shape[-1],)).permute(0, 3, 1, 2).contiguous()

            def _compute_bias() -> torch.Tensor:
                bias_builds["n"] += 1
                return z_eph.mean(dim=(1, 2, 3), keepdim=False).reshape(batch, 1, 1).clone()

            hoisted_bias = cache.get_or_compute(
                self, "b2_precond_bias", z_eph, _compute_bias, n_blocks=2, h_s=4, allow_inference=True
            )
            return noised_atom_coords + sig * 0.01 + s_trunk.mean(dim=1, keepdim=True) + hoisted_bias

    ad = _FakeAtomDiffHoisted().eval()

    # Exact reference computation (no cache/graph).
    def _ref(coords: torch.Tensor, sig: float, s_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        z_eph = F.layer_norm(z_t.float(), (z_t.shape[-1],)).permute(0, 3, 1, 2).contiguous()
        b = z_eph.mean(dim=(1, 2, 3), keepdim=False).reshape(coords.shape[0], 1, 1)
        return coords + sig * 0.01 + s_t.mean(dim=1, keepdim=True) + b

    res = b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    )
    assert res.active is True
    try:
        # 90 folds x 5 steps = 450 calls -> 1 capture total, zero stale bias!
        n_folds, n_steps = 90, 5
        with torch.no_grad():
            for f_idx in range(n_folds):
                s_t = torch.full((1, 4, 3), float(f_idx + 1) * 0.1)
                z_t = torch.randn(1, 4, 4, 8) + float(f_idx) * 2.0
                nc = {"s_trunk": s_t, "z_trunk": z_t, "multiplicity": 1}
                for s_idx in range(n_steps):
                    sig = 10.0 - s_idx * 1.5
                    coords = torch.randn(1, 5, 3)
                    out = ad.preconditioned_network_forward(
                        coords, sig, network_condition_kwargs=nc
                    )
                    ref = _ref(coords, sig, s_t, z_t)
                    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), (
                        f"stale result on fold {f_idx} step {s_idx}: max={float((out - ref).abs().max())}"
                    )
        st = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st["captures"] == 1
        assert st["hoist_refreshes"] == n_folds - 1
        assert st["replays"] == n_folds * (n_steps - 1)
        # 2 semi-static tensors (s_trunk, z_trunk) copied once per new fold (89 folds * 2 = 178).
        assert st["semi_static_copy_calls"] == (n_folds - 1) * 2
        # Zero copies on steps 1..4 of all 90 folds (90 * 4 * 2 = 720).
        assert st["semi_static_skip_hits"] == n_folds * (n_steps - 1) * 2
        # Bias recomputed once on fold 0 warmup + once per new fold refresh (90 total).
        assert bias_builds["n"] == n_folds
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_sample_entry_patches_preconditioned_and_unpatches(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeBoltzAtomDiff(nn.Module):
        def forward(self, s_inputs, s_trunk, feats, diffusion_conditioning, multiplicity=1):
            return s_trunk

        def preconditioned_network_forward(
            self, noised_atom_coords, sigma, network_condition_kwargs, training=False
        ):
            batch = noised_atom_coords.shape[0]
            sig = sigma.reshape(batch, 1, 1) if isinstance(sigma, torch.Tensor) else float(sigma)
            return noised_atom_coords + sig + network_condition_kwargs["s_trunk"].mean(dim=1, keepdim=True)

        def sample(self, atom_mask, num_sampling_steps=5, **network_condition_kwargs):
            x = torch.zeros(1, atom_mask.shape[-1], 3)
            for i in range(num_sampling_steps):
                x = self.preconditioned_network_forward(
                    x, float(i + 1), network_condition_kwargs=network_condition_kwargs
                )
            return x

    fake_mod = types.ModuleType("boltz.model.modules.diffusionv2")
    fake_mod.AtomDiffusion = _FakeBoltzAtomDiff  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boltz.model.modules.diffusionv2", fake_mod)
    monkeypatch.setenv("AFM_DIFFUSION_GRAPH", "1")

    res = b2_plugin.patch_boltz2()
    assert res.active is True
    ad = _FakeBoltzAtomDiff().eval()
    try:
        with torch.no_grad():
            _ = ad.sample(
                torch.ones(1, 4),
                num_sampling_steps=6,
                s_trunk=torch.ones(1, 4, 3),
                diffusion_conditioning={"token_trans_bias": torch.randn(1, 4, 4, 8)},
            )
        # Calling sample() directly (without forward()) installed the precond wrapper!
        assert "preconditioned_network_forward" in ad.__dict__
        assert ad in b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS
        assert ad in b2_plugin._AUTO_PATCHED_INSTANCES
    finally:
        b2_plugin.unpatch_boltz2()
    assert "forward" not in ad.__dict__
    assert "sample" not in ad.__dict__
    assert "preconditioned_network_forward" not in ad.__dict__
    assert b2_plugin.get_diff_graph_stats(ad) == {}


# ---------------------------------------------------------------------------
# Deliverable 2: Boltz-2 fused pairformer_fwd with OpFlag.SINGLE_SEQ_FP32
# ---------------------------------------------------------------------------


class _MiniSwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


class _MiniTrans(nn.Module):
    def __init__(self, c: int, factor: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c, bias=False)
        self.fc1 = nn.Linear(c, c * factor * 2, bias=False)
        self.act = _MiniSwiGLU()
        self.fc2 = nn.Linear(c * factor, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


class _MiniTriMul(nn.Module):
    def __init__(self, c_z: int, c_mid: int) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(c_z, bias=False)
        self.p_in = nn.Linear(c_z, 2 * c_mid, bias=False)
        self.g_in = nn.Linear(c_z, 2 * c_mid, bias=False)
        self.norm_out = nn.LayerNorm(c_mid, bias=False)
        self.p_out = nn.Linear(c_mid, c_z, bias=False)
        self.g_out = nn.Linear(c_z, c_z, bias=False)


class _MiniTriAttn(nn.Module):
    def __init__(self, c_z: int, h: int, d: int) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(c_z, bias=False)
        self.linear_b = nn.Linear(c_z, h, bias=False)
        self.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.linear_g = nn.Linear(c_z, h * d, bias=False)
        self.linear_o = nn.Linear(h * d, c_z, bias=False)


class _MiniAPB(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int) -> None:
        super().__init__()
        self.proj_q = nn.Linear(c_s, h_s * d_s, bias=True)
        self.proj_k = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_v = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_g = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_o = nn.Linear(h_s * d_s, c_s, bias=False)
        self.norm_z = nn.LayerNorm(c_z, bias=False)
        self.proj_z = nn.Linear(c_z, h_s, bias=False)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return s * 0.5


class _MiniBoltzPFBlock(nn.Module):
    def __init__(self, c_s: int = 32, c_z: int = 128, c_mid: int = 128, h_tri: int = 4, d_tri: int = 32, h_s: int = 4, d_s: int = 8, *, with_s_post_norm: bool = False) -> None:
        super().__init__()
        self.tri_mul_out = _MiniTriMul(c_z, c_mid)
        self.tri_mul_in = _MiniTriMul(c_z, c_mid)
        self.tri_att_start = _MiniTriAttn(c_z, h_tri, d_tri)
        self.tri_att_end = _MiniTriAttn(c_z, h_tri, d_tri)
        self.transition_z = _MiniTrans(c_z, 2)
        self.pre_norm_s = nn.LayerNorm(c_s, bias=False)
        self.attention = _MiniAPB(c_s, c_z, h_s, d_s)
        self.transition_s = _MiniTrans(c_s, 2)
        if with_s_post_norm:
            self.s_post_norm = nn.LayerNorm(c_s, bias=False)


class _MiniBoltzPairformer(nn.Module):
    def __init__(self, n_blocks: int = 2, *, with_s_post_norm: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_MiniBoltzPFBlock(with_s_post_norm=with_s_post_norm) for _ in range(n_blocks)]
        )

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None, pair_mask: torch.Tensor | None = None):
        return s, z


_MiniBoltzPairformer.__module__ = "boltz.model.modules.trunkv2"
_MiniBoltzPFBlock.__module__ = "boltz.model.modules.trunkv2"


def test_w165_boltz2_fused_single_seq_fp32_dispatch_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    single_seq_bit = int(OpFlag.SINGLE_SEQ_FP32)
    assert single_seq_bit == (1 << 38)
    monkeypatch.setenv("AFM_BOLTZ2_FP32_SEQ", "1")
    monkeypatch.setattr(b2_plugin, "_resolve_cuda_arch_for_device", lambda _d: 120)
    monkeypatch.setattr(b2_plugin, "_get_workspace", lambda _d: torch.empty(0, dtype=torch.uint8))
    monkeypatch.setattr(b2_plugin, "_is_capturing_uncached", lambda *a, **kw: (False, ""))
    monkeypatch.setattr(
        b2_plugin, "_get_boltz2_slab", lambda *a, **kw: torch.zeros(16, dtype=torch.uint8)
    )
    monkeypatch.setattr(
        TorchWeightSlabCache,
        "get_or_build",
        lambda self, *a, **kw: types.SimpleNamespace(slab=torch.zeros(16, dtype=torch.uint8)),
    )

    pf_calls: list[dict[str, Any]] = []
    po_calls: list[int] = []

    def _mock_pf_fwd(s_in, z_in, *rest):
        # rest = (seq_mask, pair_mask, slab, ws, model_kind, op_flags, ...)
        op_flags = int(rest[5])
        pf_calls.append({"s_dtype": s_in.dtype, "s_contig": s_in.is_contiguous(), "op_flags": op_flags})
        return s_in.float(), z_in, torch.empty(0, dtype=torch.uint8)

    def _mock_po_fwd(z_in, *rest):
        po_calls.append(int(rest[3]))
        return z_in, torch.empty(0, dtype=torch.uint8)

    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _mock_pf_fwd)
    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", _mock_po_fwd)

    # 1. Happy path: 1 fused pairformer_fwd call with SINGLE_SEQ_FP32, 0 pair_only_fwd calls.
    afm_contract.reset_dispatch_stats()
    mod = _MiniBoltzPairformer(n_blocks=3).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    res = b2_plugin.patch_module(mod)
    assert res.active is True
    try:
        s_bf = _as_fake_cuda(torch.randn(1, 6, 32, dtype=torch.bfloat16))
        z_bf = _as_fake_cuda(torch.randn(1, 6, 6, 128, dtype=torch.bfloat16))
        sm = _as_fake_cuda(torch.ones(1, 6, dtype=torch.bfloat16))
        pm = _as_fake_cuda(torch.ones(1, 6, 6, dtype=torch.bfloat16))
        with torch.no_grad():
            s_out, z_out = mod(s_bf, z_bf, sm, pm)
        assert len(pf_calls) == 1
        assert len(po_calls) == 0
        assert pf_calls[0]["s_dtype"] == torch.float32
        assert pf_calls[0]["s_contig"] is True
        assert bool(pf_calls[0]["op_flags"] & single_seq_bit)
        assert s_out.dtype == torch.float32
        assert z_out.dtype == torch.bfloat16
        assert afm_contract.get_dispatch_stats()["dispatches"].get("boltz2:pairformer_fwd:cuda") == 1
    finally:
        b2_plugin.unpatch_module(mod)

    # 2. Fallback when SINGLE_SEQ_FP32 == 0.
    pf_calls.clear()
    po_calls.clear()
    class _OpFlagNoSingleSeq:
        def __getattr__(self, name: str) -> Any:
            if name == "SINGLE_SEQ_FP32":
                return 0
            return getattr(OpFlag, name)

    import ariax_formers.torch.ops as _torch_ops_mod

    monkeypatch.setattr(_torch_ops_mod, "OpFlag", _OpFlagNoSingleSeq())
    mod2 = _MiniBoltzPairformer(n_blocks=2).eval()
    for p in mod2.parameters():
        p.requires_grad_(False)
    assert b2_plugin.patch_module(mod2).active is True
    try:
        with torch.no_grad():
            _ = mod2(s_bf, z_bf, sm, pm)
        assert len(pf_calls) == 0
        assert len(po_calls) == 2
    finally:
        b2_plugin.unpatch_module(mod2)

    # 3. Fallback when s_post_norm is present on any block at runtime.
    pf_calls.clear()
    po_calls.clear()
    monkeypatch.setattr(_torch_ops_mod, "OpFlag", OpFlag)
    mod3 = _MiniBoltzPairformer(n_blocks=2, with_s_post_norm=False).eval()
    for p in mod3.parameters():
        p.requires_grad_(False)
    assert b2_plugin.patch_module(mod3).active is True
    mod3.layers[1].s_post_norm = nn.LayerNorm(32, bias=False).eval()
    mod3.layers[1].s_post_norm.weight.requires_grad_(False)
    try:
        with torch.no_grad():
            _ = mod3(s_bf, z_bf, sm, pm)
        assert len(pf_calls) == 0
        assert len(po_calls) == 2
    finally:
        b2_plugin.unpatch_module(mod3)

    # 4. Fallback when native pairformer_fwd raises unsupported.
    pf_calls.clear()
    po_calls.clear()

    def _mock_pf_unsupported(*_a, **_kw):
        raise NotImplementedError("SINGLE_SEQ_FP32 unsupported on this build")

    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _mock_pf_unsupported)
    mod4 = _MiniBoltzPairformer(n_blocks=2).eval()
    for p in mod4.parameters():
        p.requires_grad_(False)
    assert b2_plugin.patch_module(mod4).active is True
    try:
        with torch.no_grad():
            s_fb, _ = mod4(s_bf, z_bf, sm, pm)
        assert s_fb.dtype == torch.float32
        assert len(po_calls) == 2
    finally:
        b2_plugin.unpatch_module(mod4)

    # 5. Single-track hook detector catches hooks on pre_norm_s / attention / transition_s.
    mod5 = _MiniBoltzPairformer(n_blocks=1).eval()
    assert b2_plugin._has_live_single_track_hooks(mod5.layers) is False
    hk = mod5.layers[0].pre_norm_s.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert b2_plugin._has_live_single_track_hooks(mod5.layers) is True
    finally:
        hk.remove()
    assert b2_plugin._has_live_single_track_hooks(mod5.layers) is False


# ---------------------------------------------------------------------------
# Deliverable 3: OpenDDE-v2 & Protenix v2 parent-scope pair-bias hoist guard
# ---------------------------------------------------------------------------


def test_w165_is_parent_scope_eligible_broadcast_and_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    l_sz, c_sz = 6, 8
    z_3d = torch.randn(l_sz, l_sz, c_sz)
    z_1_llc = torch.randn(1, l_sz, l_sz, c_sz)
    z_5_llc = torch.randn(5, l_sz, l_sz, c_sz)
    z_5_cll = torch.randn(5, c_sz, l_sz, l_sz)
    z_1_cll = torch.randn(1, c_sz, l_sz, l_sz)
    z_2_llc = torch.randn(2, l_sz, l_sz, c_sz)
    z_2_bcast = z_1_llc.expand(2, -1, -1, -1)

    # Broadcast-compatible leading dims & spatial permutations accepted.
    assert dg._is_parent_scope_eligible("dt", z_1_llc, z_3d, allow_parent_scope=None) is True
    assert dg._is_parent_scope_eligible("dt", z_5_llc, z_3d, allow_parent_scope=None) is True
    assert dg._is_parent_scope_eligible("dt", z_5_llc, z_1_llc, allow_parent_scope=None) is True
    assert dg._is_parent_scope_eligible("dt", z_5_cll, z_1_llc, allow_parent_scope=None) is True
    assert dg._is_parent_scope_eligible("dt", z_5_llc, z_1_cll, allow_parent_scope=None) is True
    assert dg._is_parent_scope_eligible("dt", z_5_cll, z_3d, allow_parent_scope=None) is True
    assert dg._is_parent_scope_eligible("dt", z_1_llc, z_2_bcast, allow_parent_scope=None) is True

    # Unsafe / mismatched cases rejected.
    assert dg._is_parent_scope_eligible("dt", z_1_llc, z_2_llc, allow_parent_scope=None) is False
    assert dg._is_parent_scope_eligible("dt", z_5_llc, z_2_llc, allow_parent_scope=None) is False
    assert dg._is_parent_scope_eligible("dt", torch.randn(1, l_sz, l_sz, c_sz + 1), z_1_llc, allow_parent_scope=None) is False
    assert dg._is_parent_scope_eligible("atom_bias:enc", z_5_llc, z_1_llc, allow_parent_scope=None) is False
    assert dg._is_parent_scope_eligible("dt", z_5_llc, z_1_llc, allow_parent_scope=False) is False
    assert dg._is_parent_scope_eligible("dt", z_5_llc.clone().requires_grad_(True), z_1_llc, allow_parent_scope=None) is False

    # Same-storage version mismatch rejected.
    z_view = z_1_llc.view(1, l_sz, l_sz, c_sz)
    orig_sv = dg._safe_version
    monkeypatch.setattr(
        dg, "_safe_version", lambda t: (False, 1) if t is z_view else (False, 2)
    )
    assert dg._is_parent_scope_eligible("dt", z_view, z_1_llc, allow_parent_scope=None) is False
    monkeypatch.setattr(dg, "_safe_version", orig_sv)


def test_w165_resolve_parent_hoist_inputs_all_dialects() -> None:
    z = torch.randn(1, 4, 4, 8)

    def _f_z(self, x, z=None): ...
    def _f_zt(self, x, z_trunk=None): ...
    def _f_pz(self, x, pair_z=None): ...
    def _f_te(self, x, trunk_embeddings=None): ...
    def _f_nc(self, x, network_condition_kwargs=None): ...

    dummy = object()
    assert dg.resolve_parent_hoist_inputs(_f_z, dummy, (torch.zeros(1),), {"z": z})[0] is z
    assert dg.resolve_parent_hoist_inputs(_f_zt, dummy, (torch.zeros(1), z), {})[0] is z
    assert dg.resolve_parent_hoist_inputs(_f_pz, dummy, (torch.zeros(1),), {"pair_z": z})[0] is z
    assert dg.resolve_parent_hoist_inputs(_f_te, dummy, (torch.zeros(1), {"z": z}), {})[0] is z
    assert dg.resolve_parent_hoist_inputs(_f_te, dummy, (torch.zeros(1),), {"trunk_embeddings": {"pair": z}})[0] is z
    assert dg.resolve_parent_hoist_inputs(
        _f_nc,
        dummy,
        (torch.zeros(1),),
        {"network_condition_kwargs": {"diffusion_conditioning": {"token_trans_bias": z}}},
    )[0] is z


def test_w165_convert_parent_hoist_scope_and_plugins_199_of_200(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_w135_finisher_cpu import _OpenDDEDiffusionTransformer

    torch.manual_seed(11)

    # 1. Standalone convert() on OpenDDE-v2 DiffusionModule with [1,L,L,C] -> [B=5,L,L,C].
    class _OpenDDEDiffusionModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dt = _OpenDDEDiffusionTransformer(depth=1, c_a=128, c_s=64, c_z=128, n_heads=4)

        def forward(self, a: torch.Tensor, z_trunk: torch.Tensor) -> torch.Tensor:
            assert dg.current_parent_hoist_scope() is not None
            z_b = F.layer_norm(z_trunk.float(), (z_trunk.shape[-1],)).expand(a.shape[0], -1, -1, -1).contiguous()
            s = torch.zeros(a.shape[0], a.shape[1], 64)
            return self.dt(a, s, z_b)

    dm = _OpenDDEDiffusionModule().eval()
    for p in dm.parameters():
        p.requires_grad_(False)
    rep = afm_convert.convert(dm, verify=False)
    assert len(rep.converted) == 1
    assert dm in afm_convert._PARENT_HOIST_STATE
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    try:
        z_1 = torch.randn(1, 6, 6, 128)
        with torch.no_grad():
            for _ in range(200):
                a_5 = torch.randn(5, 6, 128)
                with dg.hoist_scope_context(z_1, parent_module=dm):
                    z_eph = F.layer_norm(z_1.float(), (128,)).expand(5, -1, -1, -1).permute(0, 3, 1, 2).contiguous()
                    _ = cache.get_or_compute(dm.dt, "convert_diff_precomp", z_eph, lambda: z_eph.mean(dim=1).clone())
                out = dm(a_5, z_1)
                assert out.shape == (5, 6, 128)
        st = cache.stats()
        assert st["parent_scope_hits"] == 199
        assert st["parent_scope_misses"] == 1
    finally:
        restored = afm_convert.unconvert(dm)
    assert restored >= 2
    assert "forward" not in dm.__dict__
    assert dm not in afm_convert._PARENT_HOIST_STATE

    # 2. OpenDDE plugin & Protenix plugin with trunk_embeddings["z"] [L,L,C] -> [B=5,L,L,C].
    cache_p = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    monkeypatch.setenv("AFM_OPENDDE_DIFF_GRAPH", "0")
    odde_mod = types.ModuleType("opendde.model.modules.diffusion")

    class _ODDiffMod(nn.Module):
        def forward(self, a: torch.Tensor, trunk_embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
            zt = trunk_embeddings["z"]
            ze = F.layer_norm(zt.float(), (zt.shape[-1],)).unsqueeze(0).expand(a.shape[0], -1, -1, -1).permute(0, 3, 1, 2).contiguous()
            return cache_p.get_or_compute(self, "odde_precomp", ze, lambda: ze.mean(dim=1).clone())

    odde_mod.DiffusionModule = _ODDiffMod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opendde.model.modules.diffusion", odde_mod)
    assert opendde_plugin.patch_opendde().active is True
    try:
        m_o = _ODDiffMod().eval()
        with torch.no_grad():
            z3 = torch.randn(6, 6, 8)
            a5 = torch.randn(5, 6, 8)
            for _ in range(200):
                _ = m_o(a5, {"z": z3})
        assert cache_p.stats()["parent_scope_hits"] == 199
        assert cache_p.stats()["parent_scope_misses"] == 1
    finally:
        opendde_plugin.unpatch_opendde()

    cache_px = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    ptx_mod = types.ModuleType("protenix.model.modules.diffusion")

    class _PTXDiffMod(nn.Module):
        def forward(self, a: torch.Tensor, trunk_embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
            zt = trunk_embeddings["z"]
            ze = F.layer_norm(zt.float(), (zt.shape[-1],)).unsqueeze(0).expand(a.shape[0], -1, -1, -1).permute(0, 3, 1, 2).contiguous()
            return cache_px.get_or_compute(self, "ptx_precomp", ze, lambda: ze.mean(dim=1).clone())

    ptx_mod.DiffusionModule = _PTXDiffMod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "protenix.model.modules.diffusion", ptx_mod)
    assert protenix_plugin.patch_protenix().active is True
    try:
        m_p = _PTXDiffMod().eval()
        with torch.no_grad():
            z3 = torch.randn(6, 6, 8)
            a5 = torch.randn(5, 6, 8)
            for _ in range(200):
                _ = m_p(a5, {"z": z3})
        assert cache_px.stats()["parent_scope_hits"] == 199
        assert cache_px.stats()["parent_scope_misses"] == 1
    finally:
        protenix_plugin.unpatch_protenix()

    # Confirm PATCH_MANAGER left no dangling ownership.
    assert PATCH_MANAGER.get_owner(_ODDiffMod, "forward") is None
    assert PATCH_MANAGER.get_owner(_PTXDiffMod, "forward") is None


def test_w165_precond_inference_mode_and_unknown_feats_fail_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures: list[_CpuGraphHandle] = []

    class _FakeInfAtomDiff(nn.Module):
        def preconditioned_network_forward(
            self, noised_atom_coords: torch.Tensor, sigma: Any, network_condition_kwargs: dict[str, Any]
        ) -> torch.Tensor:
            batch = noised_atom_coords.shape[0]
            sig = sigma.reshape(batch, 1, 1) if isinstance(sigma, torch.Tensor) else float(sigma)
            return noised_atom_coords + sig + network_condition_kwargs["s_trunk"].mean(dim=1, keepdim=True)

    ad = _FakeInfAtomDiff().eval()
    res = b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    )
    assert res.active is True
    try:
        # Unread opaque metadata object inside feats (e.g., Boltz 2.2.1 Record) ->
        # projected cleanly so capture succeeds; accessed opaque key falls back eagerly.
        with torch.no_grad():
            o_meta = ad.preconditioned_network_forward(
                torch.zeros(1, 4, 3),
                1.0,
                network_condition_kwargs={
                    "s_trunk": torch.ones(1, 4, 3),
                    "feats": {"atom_mask": torch.ones(1, 4), "record": object()},
                },
            )
            assert torch.allclose(o_meta, torch.full((1, 4, 3), 2.0))
        st_meta = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st_meta["stale_epoch_rejections"] == 0
        assert st_meta["captures"] == 1

        # A module that actually reads the opaque metadata key falls back eagerly safely.
        class _FakeReadsOpaque(_FakeInfAtomDiff):
            def preconditioned_network_forward(
                self, noised_atom_coords: torch.Tensor, sigma: Any, network_condition_kwargs: dict[str, Any]
            ) -> torch.Tensor:
                _ = network_condition_kwargs["feats"]["record"]
                return super().preconditioned_network_forward(noised_atom_coords, sigma, network_condition_kwargs)

        ad_opaque = _FakeReadsOpaque().eval()
        captures_opaque: list[_CpuGraphHandle] = []
        res_opaque = b2_plugin.patch_atom_diffusion_module(
            ad_opaque, capture_backend=_make_cpu_backend(captures_opaque, warmup=True)
        )
        assert res_opaque.active is True
        try:
            with torch.no_grad():
                o_op = ad_opaque.preconditioned_network_forward(
                    torch.zeros(1, 4, 3),
                    1.0,
                    network_condition_kwargs={
                        "s_trunk": torch.ones(1, 4, 3),
                        "feats": {"atom_mask": torch.ones(1, 4), "record": object()},
                    },
                )
            assert torch.allclose(o_op, torch.full((1, 4, 3), 2.0))
            assert b2_plugin.get_diff_graph_stats(ad_opaque)["preconditioned_network_forward"]["captures"] == 0
        finally:
            b2_plugin.unpatch_module(ad_opaque)

        # Reset ad runner stats before inference_mode hoist verification.
        b2_plugin.unpatch_module(ad)
        captures.clear()
        assert b2_plugin.patch_atom_diffusion_module(
            ad, capture_backend=_make_cpu_backend(captures, warmup=True)
        ).active is True

        # inference_mode with AFM_HOIST_INFERENCE_TENSORS=1 skips copies within fold, re-copies on new fold.
        monkeypatch.setenv("AFM_HOIST_INFERENCE_TENSORS", "1")
        with torch.inference_mode():
            s0 = torch.full((1, 4, 3), 2.0)
            nc0 = {"s_trunk": s0}
            o0 = ad.preconditioned_network_forward(torch.zeros(1, 4, 3), 1.0, network_condition_kwargs=nc0)
            o1 = ad.preconditioned_network_forward(torch.zeros(1, 4, 3), 2.0, network_condition_kwargs=nc0)
            assert torch.allclose(o0, torch.full((1, 4, 3), 3.0))
            assert torch.allclose(o1, torch.full((1, 4, 3), 4.0))
            s1 = torch.full((1, 4, 3), 5.0)
            o2 = ad.preconditioned_network_forward(torch.zeros(1, 4, 3), 1.0, network_condition_kwargs={"s_trunk": s1})
            assert torch.allclose(o2, torch.full((1, 4, 3), 6.0))
        st = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st["captures"] == 1
        assert st["replays"] == 2
        assert st["semi_static_skip_hits"] == 1
        assert st["semi_static_copy_calls"] == 1

        # inference_mode with AFM_HOIST_INFERENCE_TENSORS=0 always re-copies.
        monkeypatch.setenv("AFM_HOIST_INFERENCE_TENSORS", "0")
        with torch.inference_mode():
            o3 = ad.preconditioned_network_forward(torch.zeros(1, 4, 3), 3.0, network_condition_kwargs={"s_trunk": s1})
            assert torch.allclose(o3, torch.full((1, 4, 3), 8.0))
        st2 = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st2["semi_static_copy_calls"] == 2
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_convert_skips_parent_hoist_when_plugin_owns_class(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_w135_finisher_cpu import _OpenDDEDiffusionTransformer

    class _PluginOwnedDiffusionModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dt = _OpenDDEDiffusionTransformer(depth=1, c_a=128, c_s=64, c_z=128, n_heads=4)

        def forward(self, a: torch.Tensor, z_trunk: torch.Tensor) -> torch.Tensor:
            return self.dt(a, torch.zeros(a.shape[0], a.shape[1], 64), z_trunk)

    od_mod = types.ModuleType("opendde.model.modules.diffusion")
    od_mod.DiffusionModule = _PluginOwnedDiffusionModule  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opendde.model.modules.diffusion", od_mod)
    assert opendde_plugin.patch_opendde().active is True
    try:
        dm = _PluginOwnedDiffusionModule().eval()
        for p in dm.parameters():
            p.requires_grad_(False)
        rep = afm_convert.convert(dm, verify=False)
        assert len(rep.converted) == 1
        assert dm not in afm_convert._PARENT_HOIST_STATE
        afm_convert.unconvert(dm)
    finally:
        opendde_plugin.unpatch_opendde()


# ---------------------------------------------------------------------------
# Wave 16.5 Audit Fix Lane B regression tests (P0 #3, P1 #8-#18)
# ---------------------------------------------------------------------------


def test_w165_fix_p0_03_weight_uaf_assign_true_and_inplace_mutation() -> None:
    import weakref

    torch.manual_seed(7)
    captures: list[_CpuGraphHandle] = []

    class _SubMod(nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.full((1, 4, 3), val), requires_grad=False)

    class _AtomDiffWeights(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sub = _SubMod(1.0)
            self.register_buffer("buf", torch.full((1, 1, 3), 0.5))

        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            sig = sigma.reshape(1, 1, 1) if isinstance(sigma, torch.Tensor) else float(sigma)
            return noised_atom_coords + self.sub.w + self.buf + sig * 0.01

    ad = _AtomDiffWeights().eval()
    old_w_ref = weakref.ref(ad.sub.w)
    res = b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    )
    assert res.active is True
    try:
        x = torch.zeros(1, 4, 3)
        with torch.no_grad():
            o0 = ad.preconditioned_network_forward(x, 1.0, {})
            assert torch.allclose(o0, torch.full((1, 4, 3), 1.51))
            # Check strong ref held in graph entry before replacement.
            runner = b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS[ad]
            assert len(runner._graphs) == 1
            entry0 = next(iter(runner._graphs.values()))
            assert any(t is ad.sub.w for t in entry0["retained_weights"])

            # Replace parameter storage via load_state_dict(..., assign=True).
            ad.load_state_dict(
                {"sub.w": torch.full((1, 4, 3), 4.0), "buf": torch.full((1, 1, 3), 2.0)},
                assign=True,
            )
            o1 = ad.preconditioned_network_forward(x, 1.0, {})
            assert torch.allclose(o1, torch.full((1, 4, 3), 6.01))
            st = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
            assert st["invalidations"] == 1
            assert st["captures"] == 2
            # Old parameter is released once retired on CPU.
            import gc

            gc.collect()
            assert old_w_ref() is None

            # In-place parameter mutation also invalidates via _version.
            ad.sub.w.add_(3.0)
            o2 = ad.preconditioned_network_forward(x, 1.0, {})
            assert torch.allclose(o2, torch.full((1, 4, 3), 9.01))
            assert b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]["captures"] == 3
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_fix_p1_08_semi_static_alias_independent_slots() -> None:
    captures: list[_CpuGraphHandle] = []

    class _AliasedCondDiff(nn.Module):
        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            return (
                noised_atom_coords
                + network_condition_kwargs["s_trunk"] * 2.0
                + network_condition_kwargs["s_inputs"] * 10.0
            )

    ad = _AliasedCondDiff().eval()
    assert b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    try:
        shared = torch.full((1, 3, 2), 1.0)
        x = torch.zeros(1, 3, 2)
        with torch.no_grad():
            o0 = ad.preconditioned_network_forward(x, 1.0, {"s_trunk": shared, "s_inputs": shared})
            assert torch.allclose(o0, torch.full((1, 3, 2), 12.0))
            # Replace only s_inputs (must NOT stay aliased to s_trunk).
            s_inp_new = torch.full((1, 3, 2), 3.0)
            o1 = ad.preconditioned_network_forward(x, 1.0, {"s_trunk": shared, "s_inputs": s_inp_new})
            assert torch.allclose(o1, torch.full((1, 3, 2), 32.0))
            # Replace only s_trunk (must NOT overwrite s_inputs).
            s_tr_new = torch.full((1, 3, 2), 5.0)
            o2 = ad.preconditioned_network_forward(x, 1.0, {"s_trunk": s_tr_new, "s_inputs": s_inp_new})
            assert torch.allclose(o2, torch.full((1, 3, 2), 40.0))
        assert b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]["captures"] == 1
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_fix_p1_09_partial_bearing_tensors_in_semi_static() -> None:
    import functools

    captures: list[_CpuGraphHandle] = []

    def _to_keys(x: torch.Tensor, scale_arg: torch.Tensor, *, bias_kw: torch.Tensor) -> torch.Tensor:
        return x * scale_arg + bias_kw

    class _PartialCondDiff(nn.Module):
        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            return network_condition_kwargs["to_keys"](noised_atom_coords)

    ad = _PartialCondDiff().eval()
    assert b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    try:
        x = torch.full((1, 3, 2), 2.0)
        p0 = functools.partial(_to_keys, torch.full((1, 3, 2), 3.0), bias_kw=torch.full((1, 3, 2), 1.0))
        p1 = functools.partial(_to_keys, torch.full((1, 3, 2), 5.0), bias_kw=torch.full((1, 3, 2), 4.0))
        assert b2_plugin._contains_tensor(p0, torch) is True
        with torch.no_grad():
            o0 = ad.preconditioned_network_forward(x, 1.0, {"to_keys": p0})
            o1 = ad.preconditioned_network_forward(x, 1.0, {"to_keys": p1})
            assert torch.allclose(o0, torch.full((1, 3, 2), 7.0))
            assert torch.allclose(o1, torch.full((1, 3, 2), 14.0))
        st = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st["captures"] == 1
        assert st["semi_static_copy_calls"] == 2
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_fix_p1_10_versionless_inference_rollout_gen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_HOIST_INFERENCE_TENSORS", "1")
    captures: list[_CpuGraphHandle] = []
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    builds = {"n": 0}

    class _RolloutInfDiff(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            z_t = network_condition_kwargs["z_trunk"]
            z_eph = z_t.permute(0, 3, 1, 2).contiguous()

            def _build() -> torch.Tensor:
                builds["n"] += 1
                return z_eph.mean(dim=(1, 2, 3), keepdim=False).reshape(1, 1, 1).clone()

            b = cache.get_or_compute(self, "inf_rollout_bias", z_eph, _build, allow_inference=True)
            return noised_atom_coords + b

        def sample(self, x: torch.Tensor, z_trunk: torch.Tensor, n_steps: int = 3) -> torch.Tensor:
            out = x
            for i in range(n_steps):
                out = self.preconditioned_network_forward(x, float(i + 1), {"z_trunk": z_trunk})
            return out

    ad = _RolloutInfDiff().eval()
    assert b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    try:
        with torch.inference_mode():
            z_same = torch.full((1, 4, 4, 2), 2.0)
            x = torch.zeros(1, 2, 3)
            o1 = ad.sample(x, z_same, n_steps=3)
            assert torch.allclose(o1, torch.full((1, 2, 3), 2.0))
            # Mutate the exact same versionless inference tensor in-place before next sample().
            z_same.fill_(7.0)
            o2 = ad.sample(x, z_same, n_steps=3)
            assert torch.allclose(o2, torch.full((1, 2, 3), 7.0))
        st = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st["captures"] == 1
        assert st["semi_static_copy_calls"] == 1
        assert st["hoist_refreshes"] == 1
        assert st["semi_static_skip_hits"] == 4
        assert builds["n"] == 2
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_fix_p1_11_hoist_refresh_exception_recovery() -> None:
    captures: list[_CpuGraphHandle] = []
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    boom = {"active": False}

    class _FlakyHoistDiff(nn.Module):
        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            z_t = network_condition_kwargs["z_trunk"]
            z_eph = z_t.permute(0, 3, 1, 2).contiguous()

            def _build() -> torch.Tensor:
                if boom["active"]:
                    raise RuntimeError("injected hoist refresh failure")
                return z_eph.mean(dim=(1, 2, 3), keepdim=False).reshape(1, 1, 1).clone()

            b = cache.get_or_compute(self, "flaky_bias", z_eph, _build, allow_inference=True)
            return noised_atom_coords + b

    ad = _FlakyHoistDiff().eval()
    assert b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    try:
        x = torch.zeros(1, 2, 3)
        with torch.no_grad():
            o0 = ad.preconditioned_network_forward(x, 1.0, {"z_trunk": torch.full((1, 4, 4, 2), 1.0)})
            assert torch.allclose(o0, torch.full((1, 2, 3), 1.0))

            boom["active"] = True
            z_fail = torch.full((1, 4, 4, 2), 5.0)
            with pytest.raises(RuntimeError, match="injected hoist refresh failure"):
                _ = ad.preconditioned_network_forward(x, 1.0, {"z_trunk": z_fail})
            st_after_err = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
            assert st_after_err["entries"] == 0
            assert st_after_err["invalidations"] == 1

            # Recovery call must NOT replay stale bias=1.0; must recapture with z_fail=5.0.
            boom["active"] = False
            o_rec = ad.preconditioned_network_forward(x, 1.0, {"z_trunk": z_fail})
            assert torch.allclose(o_rec, torch.full((1, 2, 3), 5.0))
            assert b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]["captures"] == 2
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_fix_p1_12_mode_and_autocast_cache_key_and_non_inf_buffers() -> None:
    captures: list[_CpuGraphHandle] = []

    class _ModeDiff(nn.Module):
        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            return noised_atom_coords + network_condition_kwargs["s_trunk"]

    ad = _ModeDiff().eval()
    assert b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    try:
        with torch.inference_mode():
            x_inf = torch.zeros(1, 2, 3)
            s_inf = torch.full((1, 2, 3), 2.0)
            o_inf = ad.preconditioned_network_forward(x_inf, 1.0, {"s_trunk": s_inf})
            assert torch.allclose(o_inf, torch.full((1, 2, 3), 2.0))
            runner = b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS[ad]
            entry = next(iter(runner._graphs.values()))
            assert entry["dyn_bufs"] == ()
            assert entry["dyn_kw_bufs"]["noised_atom_coords"].is_inference() is False
            assert entry["semi_kw_bufs"]["__nc_semi__"]["s_trunk"].is_inference() is False

        # Mixing inference_mode -> no_grad hits distinct key and never crashes on dst.copy_(src).
        with torch.no_grad():
            o_ng = ad.preconditioned_network_forward(
                torch.ones(1, 2, 3), 1.0, {"s_trunk": torch.full((1, 2, 3), 4.0)}
            )
            assert torch.allclose(o_ng, torch.full((1, 2, 3), 5.0))

        # Distinct CPU autocast state gets its own key.
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _ = ad.preconditioned_network_forward(
                torch.ones(1, 2, 3), 1.0, {"s_trunk": torch.full((1, 2, 3), 4.0)}
            )
        assert b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]["captures"] == 3
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165_fix_p1_13_opendde_positional_conditioning_refreshes_hoist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures: list[_CpuGraphHandle] = []
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    monkeypatch.setenv("AFM_OPENDDE_DIFF_GRAPH", "1")
    od_mod = types.ModuleType("opendde.model.modules.diffusion")

    class _ODPosDiffMod(nn.Module):
        def forward(self, x_noisy: torch.Tensor, trunk_embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
            zt = trunk_embeddings["z"]
            ze = zt.permute(0, 3, 1, 2).contiguous()
            b = cache.get_or_compute(self, "od_pos_bias", ze, lambda: ze.mean(dim=(1, 2, 3)).reshape(1, 1, 1).clone())
            return x_noisy + b

    od_mod.DiffusionModule = _ODPosDiffMod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opendde.model.modules.diffusion", od_mod)
    assert opendde_plugin.patch_opendde().active is True
    try:
        m = _ODPosDiffMod().eval()
        target = m.forward
        # Directly install CPU capture backend onto the DiffusionModule wrapper.
        opendde_plugin._install_opendde_graph_forward(
            m, target, capture_backend=_make_cpu_backend(captures, warmup=True)
        )
        x = torch.zeros(1, 2, 3)
        z0 = torch.full((1, 4, 4, 2), 1.0)
        z1 = torch.full((1, 4, 4, 2), 9.0)
        with torch.no_grad():
            for _ in range(3):
                o0 = m(x, {"z": z0})
                assert torch.allclose(o0, torch.full((1, 2, 3), 1.0))
            for _ in range(3):
                o1 = m(x, {"z": z1})
                assert torch.allclose(o1, torch.full((1, 2, 3), 9.0))
        st = opendde_plugin._DIFF_GRAPH_RUNNERS[m].stats()
        assert st["captures"] == 1
        assert st["semi_static_copy_calls"] == 1
        assert st["hoist_refreshes"] == 1
        assert st["semi_static_skip_hits"] == 4
    finally:
        opendde_plugin.unpatch_opendde()


def test_w165_fix_p1_14_strict_storage_gate_and_convert_default() -> None:
    z_parent = torch.randn(1, 6, 6, 8)
    z_same_view = z_parent.permute(0, 3, 1, 2)  # shared storage
    z_same_bcast = z_parent.expand(3, -1, -1, -1)  # shared storage
    z_diff_storage = z_parent + 1.0  # different storage

    assert dg._is_parent_scope_eligible(
        "dt", z_same_view, z_parent, allow_parent_scope=None, trusted_passthrough=False
    ) is True
    assert dg._is_parent_scope_eligible(
        "dt", z_same_bcast, z_parent, allow_parent_scope=None, trusted_passthrough=False
    ) is True
    assert dg._is_parent_scope_eligible(
        "dt", z_diff_storage, z_parent, allow_parent_scope=None, trusted_passthrough=False
    ) is False

    # Generic convert.py parent hoist scope passes trusted_passthrough=False.
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    from test_w135_finisher_cpu import _OpenDDEDiffusionTransformer

    class _CustomDiffusionModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dt = _OpenDDEDiffusionTransformer(depth=1, c_a=128, c_s=64, c_z=128, n_heads=4)

        def forward(self, a: torch.Tensor, z_trunk: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            sc = dg.current_parent_hoist_scope()
            assert sc is not None and sc.trusted_passthrough is False
            z_child = z_trunk + delta
            return cache.get_or_compute(self, "custom_dt", z_child, lambda: z_child.mean(dim=(1, 2)).clone())

    dm = _CustomDiffusionModule().eval()
    for p in dm.parameters():
        p.requires_grad_(False)
    afm_convert.convert(dm, verify=False)
    try:
        with torch.no_grad():
            zt = torch.zeros(1, 6, 6, 128)
            o1 = dm(torch.zeros(1, 6, 128), zt, torch.full_like(zt, 1.0))
            o2 = dm(torch.zeros(1, 6, 128), zt, torch.full_like(zt, 5.0))
            assert not torch.allclose(o1, o2)
            assert torch.allclose(o2, torch.full_like(o2, 5.0))
    finally:
        afm_convert.unconvert(dm)


def test_w165_fix_p1_15_16_17_sigma_hooks_and_variadic() -> None:
    # P1 #15: 0-D cross-device sigma moved via .to(device=ref_tensor.device).
    moved_devices: list[Any] = []

    class _MockCpuScalarSigma(torch.Tensor):
        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return torch.device("cpu")

        def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
            moved_devices.append(kwargs.get("device"))
            return torch.tensor(float(self.item()))

    ref_cuda = _as_fake_cuda(torch.zeros(1, 4, 3))
    s0 = torch.tensor(3.5).as_subclass(_MockCpuScalarSigma)
    promoted = b2_plugin._promote_sigma_scalar(s0, ref_cuda, torch)
    assert moved_devices == [torch.device("cuda", 0)]
    assert float(promoted.item()) == pytest.approx(3.5)

    # Non-scalar cross-device dynamic sigma declines capture cleanly.
    def _fn_std(self, noised_atom_coords, sigma, network_condition_kwargs): ...

    part_bad = b2_plugin._partition_preconditioned_inputs(
        _fn_std, object(), (ref_cuda, torch.ones(4), {}), {}, torch
    )
    assert part_bad is None

    # P1 #17: variadic *args/**kwargs preconditioner bypasses cleanly without TypeError.
    class _VariadicAtomDiff(nn.Module):
        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
            **extra: Any,
        ) -> torch.Tensor:
            return noised_atom_coords + float(extra.get("scale", 0.0))

    captures: list[_CpuGraphHandle] = []
    vad = _VariadicAtomDiff().eval()
    assert b2_plugin.patch_atom_diffusion_module(
        vad, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    try:
        with torch.no_grad():
            o = vad.preconditioned_network_forward(torch.zeros(1, 2, 3), 1.0, {}, scale=7.0)
            assert torch.allclose(o, torch.full((1, 2, 3), 7.0))
        assert b2_plugin.get_diff_graph_stats(vad)["preconditioned_network_forward"]["captures"] == 0
    finally:
        b2_plugin.unpatch_module(vad)

    # P1 #16: live root pre-forward and descendant forward hooks bypass capture cleanly.
    class _HookedAtomDiff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 3, bias=False)

        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            return self.lin(noised_atom_coords)

    had = _HookedAtomDiff().eval()
    for p in had.parameters():
        p.requires_grad_(False)
    assert b2_plugin.patch_atom_diffusion_module(
        had, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    seen_hooks: list[str] = []
    try:
        h_desc = had.lin.register_forward_hook(lambda _m, _i, o: (seen_hooks.append("desc"), o)[1])
        with torch.no_grad():
            _ = had.preconditioned_network_forward(torch.ones(1, 2, 3), 1.0, {})
        assert seen_hooks == ["desc"]
        assert b2_plugin.get_diff_graph_stats(had)["preconditioned_network_forward"]["captures"] == 0
        h_desc.remove()

        h_root = had.register_forward_pre_hook(lambda _m, _i: seen_hooks.append("root"))
        with torch.no_grad():
            _ = had.preconditioned_network_forward(torch.ones(1, 2, 3), 1.0, {})
        assert b2_plugin.get_diff_graph_stats(had)["preconditioned_network_forward"]["captures"] == 0
        h_root.remove()

        with torch.no_grad():
            _ = had.preconditioned_network_forward(torch.ones(1, 2, 3), 1.0, {})
        assert b2_plugin.get_diff_graph_stats(had)["preconditioned_network_forward"]["captures"] == 1
    finally:
        b2_plugin.unpatch_module(had)


def test_w165_fix_p1_18_fused_single_seq_fp32_bias_and_ln_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AFM_BOLTZ2_FP32_SEQ", "1")
    monkeypatch.setattr(b2_plugin, "_resolve_cuda_arch_for_device", lambda _d: 120)
    monkeypatch.setattr(b2_plugin, "_get_workspace", lambda _d: torch.empty(0, dtype=torch.uint8))
    monkeypatch.setattr(b2_plugin, "_is_capturing_uncached", lambda *a, **kw: (False, ""))
    monkeypatch.setattr(b2_plugin, "_get_boltz2_slab", lambda *a, **kw: torch.zeros(16, dtype=torch.uint8))
    monkeypatch.setattr(
        TorchWeightSlabCache,
        "get_or_build",
        lambda self, *a, **kw: types.SimpleNamespace(slab=torch.zeros(16, dtype=torch.uint8)),
    )

    pf_calls: list[int] = []
    po_calls: list[int] = []
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pairformer_fwd",
        lambda s_in, z_in, *rest: (pf_calls.append(1), (s_in.float(), z_in, torch.empty(0, dtype=torch.uint8)))[1],
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pair_only_fwd",
        lambda z_in, *rest: (po_calls.append(1), (z_in, torch.empty(0, dtype=torch.uint8)))[1],
    )

    s_bf = _as_fake_cuda(torch.randn(1, 6, 32, dtype=torch.bfloat16))
    z_bf = _as_fake_cuda(torch.randn(1, 6, 6, 128, dtype=torch.bfloat16))
    sm = _as_fake_cuda(torch.ones(1, 6, dtype=torch.bfloat16))
    pm = _as_fake_cuda(torch.ones(1, 6, 6, dtype=torch.bfloat16))

    def _mutate_proj_v_bias(m: _MiniBoltzPairformer) -> None:
        m.layers[0].attention.proj_v = nn.Linear(32, 32, bias=True)

    def _mutate_ts_bias(m: _MiniBoltzPairformer) -> None:
        m.layers[0].transition_s.fc1 = nn.Linear(32, 128, bias=True)

    def _mutate_pre_norm_offset(m: _MiniBoltzPairformer) -> None:
        m.layers[0].pre_norm_s = nn.LayerNorm(32, bias=True)

    def _mutate_ts_norm_eps(m: _MiniBoltzPairformer) -> None:
        m.layers[0].transition_s.norm = nn.LayerNorm(32, bias=False, eps=1e-6)

    for mutator in (_mutate_proj_v_bias, _mutate_ts_bias, _mutate_pre_norm_offset, _mutate_ts_norm_eps):
        pf_calls.clear()
        po_calls.clear()
        mod = _MiniBoltzPairformer(n_blocks=2).eval()
        mutator(mod)
        for p in mod.parameters():
            p.requires_grad_(False)
        assert b2_plugin.patch_module(mod).active is True
        try:
            with torch.no_grad():
                _ = mod(s_bf, z_bf, sm, pm)
            assert len(pf_calls) == 0
            assert len(po_calls) == 2
        finally:
            b2_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# Wave 16.5b Surgical Fix Lane A regression tests (W165-G1 / G2 / G3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inference_mask", [False, True])
def test_w165b_mask_oracle_warmup_capture_hoist_continuity_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
    inference_mask: bool,
) -> None:
    """Fix 1: warmup->capture mask oracle clears capture declines, preserves hoist hits,
    and invalidates cleanly if a future fold flips mask provenance."""
    torch.manual_seed(19)
    capturing_state = {"active": False}
    dt_fwd_calls: list[dict[str, Any]] = []
    precomp_calls = {"n": 0}
    hoist_cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)

    class _MiniDiffAdaLN(nn.Module):
        def __init__(self, c_s: int, c_s_cond: int) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(c_s, elementwise_affine=False)
            self.proj_s = nn.Linear(c_s_cond, c_s, bias=False)
            self.proj_b = nn.Linear(c_s_cond, c_s, bias=False)

    class _MiniDiffAttn(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int) -> None:
            super().__init__()
            self.proj_q = nn.Linear(c_s, h * d, bias=False)
            self.proj_k = nn.Linear(c_s, h * d, bias=False)
            self.proj_v = nn.Linear(c_s, h * d, bias=False)
            self.proj_g = nn.Linear(c_s, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c_s, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)

    class _MiniDiffBlock(nn.Module):
        def __init__(self, c_s: int = 32, c_s_cond: int = 32, c_z: int = 16, h: int = 4, d: int = 8) -> None:
            super().__init__()
            self.adaln = _MiniDiffAdaLN(c_s, c_s_cond)
            self.pair_bias_attn = _MiniDiffAttn(c_s, c_z, h, d)
            self.output_projection = nn.Linear(c_s_cond, c_s, bias=False)
            self.transition = _MiniTrans(c_s, 2)

    class _MiniDT(nn.Module):
        def __init__(self, depth: int = 1) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MiniDiffBlock() for _ in range(depth)])

        def forward(
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None = None,
            multiplicity: int = 1,
        ) -> torch.Tensor:
            if mask is None:
                return a
            return a * mask.unsqueeze(-1)

    class _MiniAtomDiffWithDT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dt = _MiniDT(depth=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            # Derive a fresh mask tensor lacking _afm_mask_kind, matching Boltz-2.
            with torch.inference_mode(inference_mask):
                mask = network_condition_kwargs["token_pad_mask"]
                derived_mask = mask.to(dtype=noised_atom_coords.dtype).clone()
            assert torch.is_inference(derived_mask) == inference_mask
            z_bias = network_condition_kwargs["z_trunk"]
            s_cond = network_condition_kwargs["s_trunk"]
            sig = sigma.reshape(-1, 1, 1) if isinstance(sigma, torch.Tensor) else float(sigma)
            return self.dt(noised_atom_coords + sig * 0.01, s_cond, z_bias, mask=derived_mask)

    monkeypatch.setattr(b2_plugin, "_is_stream_capturing_device", lambda _d: capturing_state["active"])
    monkeypatch.setattr(b2_plugin, "_is_tensor_stream_capturing", lambda _t: capturing_state["active"])
    monkeypatch.setattr(b2_plugin, "_get_pair_bias_hoist_cache", lambda: hoist_cache)
    monkeypatch.setattr(b2_plugin, "_resolve_cuda_arch_for_device", lambda _d: 120)
    monkeypatch.setattr(b2_plugin, "_get_workspace", lambda _d: torch.empty(0, dtype=torch.uint8))
    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: False)
    monkeypatch.setattr(b2_plugin, "_is_capturing_uncached", lambda *a, **kw: (False, ""))
    monkeypatch.setattr(dg, "_is_cuda_stream_capturing", lambda: capturing_state["active"])

    scan = b2_plugin._scan_single_mask_uncached
    scans: list[bool] = []

    def _track_scan(mask: torch.Tensor) -> str | None:
        scans.append(capturing_state["active"])
        return scan(mask)

    monkeypatch.setattr(b2_plugin, "_scan_single_mask_uncached", _track_scan)

    def _mock_diff_fwd(a_in, s_in, z_in, mask_in, *rest):
        # rest = (slab, ws, model_kind, op_flags, ...)
        op_flags = int(rest[3])
        dt_fwd_calls.append(
            {
                "capturing": capturing_state["active"],
                "op_flags": op_flags,
                "mask_shape": tuple(mask_in.shape),
                "mask_sum": float(mask_in.sum().item()),
            }
        )
        out = a_in * mask_in.unsqueeze(-1) + z_in.mean(dim=(1, 2), keepdim=False).mean(dim=-1, keepdim=True).unsqueeze(-1)
        return out, torch.empty(0, dtype=torch.uint8)

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", _mock_diff_fwd)

    # Simulate precomputed bias hoisting path via packed4d (n_blocks*h_s = 1*4 = 4).
    class _MiniPrecompDT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MiniDiffBlock(c_s=32, c_s_cond=32, c_z=4, h=4, d=8)])

        def forward(
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None = None,
            multiplicity: int = 1,
        ) -> torch.Tensor:
            return a

    def _mock_repack(z_t: torch.Tensor, n_blocks: int, h_s: int) -> torch.Tensor:
        precomp_calls["n"] += 1
        return z_t.permute(0, 3, 1, 2).contiguous().reshape(n_blocks, h_s, z_t.shape[1], z_t.shape[2])

    monkeypatch.setattr(b2_plugin, "_repack_boltz2_packed_bias", _mock_repack)
    monkeypatch.setattr(
        b2_plugin,
        "detect_diffusion_transformer_module",
        lambda m, attn_mask_bias=-1e9: b2_plugin.DiffusionTransformerSpec(
            n_blocks=1,
            c_s=32,
            c_s_cond=32,
            c_z=4,
            h_s=4,
            d_s=8,
            single_trans_hidden=64,
            trans_factor=2,
            eps_norm=1e-5,
            attn_mask_bias=attn_mask_bias,
            precomputed_bias=True,
            has_q_bias=False,
            has_go_bias=False,
            is_double_gated=False,
            has_qk_norm=False,
            has_post_lnorm=False,
        )
        if isinstance(m, _MiniPrecompDT)
        else None,
    )
    monkeypatch.setattr(
        TorchWeightSlabCache,
        "get_or_build",
        lambda self, *a, **kw: types.SimpleNamespace(slab=torch.zeros(16, dtype=torch.uint8)),
    )

    captures: list[_CpuGraphHandle] = []

    def _oracle_sim_backend(fn: Any, dyn_bufs: tuple[Any, ...], merged_kw: dict[str, Any], warmup_iters: int):
        # Step 0 warmup: NOT capturing (records mask oracle & populates hoist cache).
        capturing_state["active"] = False
        for _ in range(max(1, int(warmup_iters))):
            fn(*dyn_bufs, **merged_kw)
        # Step 1 capture: capturing IS active (must hit mask oracle & hoist cache!).
        capturing_state["active"] = True
        try:
            h = _CpuGraphHandle(fn, dyn_bufs, merged_kw)
        finally:
            capturing_state["active"] = False
        captures.append(h)
        return h, h.out

    ad = _MiniAtomDiffWithDT().eval()
    ad.dt = _MiniPrecompDT().eval()
    for p in ad.parameters():
        p.requires_grad_(False)
    afm_contract.reset_dispatch_stats()
    b2_plugin.reset_boltz2_receiver_diagnostics()

    orig_dt_reg: weakref.WeakKeyDictionary[Any, Any] = __import__("weakref").WeakKeyDictionary()
    assert b2_plugin.patch_diffusion_transformer_module(
        ad.dt, plugin_name="boltz2", orig_registry=orig_dt_reg
    ).active
    assert b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_oracle_sim_backend
    ).active
    try:
        runner = b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS[ad]
        assert runner.max_graph_shapes == 24

        a = torch.ones(2, 6, 32)
        s = torch.zeros(2, 6, 32)
        z = torch.full((1, 6, 6, 4), 2.0)
        # Case A: all-valid 2D (2, 6) derived mask (no _afm_mask_kind tag!).
        m_all_valid = torch.ones(2, 6, dtype=torch.bool)
        with torch.no_grad():
            o0 = ad.preconditioned_network_forward(
                a, 1.0, {"s_trunk": s, "z_trunk": z, "token_pad_mask": m_all_valid}
            )
        diags = b2_plugin.get_boltz2_receiver_diagnostics()["counts"]
        assert diags.get("boltz2:diff_transformer_fwd:unclassified_mask_during_capture", 0) == 0
        assert diags.get("boltz2:diff_transformer_fwd:multi_sample_mask_during_capture", 0) == 0
        assert torch.allclose(o0, torch.full_like(o0, 3.01))
        # Capture call actually dispatched native diff_transformer_fwd with MASK_ALL_VALID!
        cap_calls = [c for c in dt_fwd_calls if c["capturing"]]
        assert len(cap_calls) == 1
        assert bool(cap_calls[0]["op_flags"] & int(OpFlag.MASK_ALL_VALID))
        # Warmup->capture hoist continuity: 1 miss (warmup) + 1 hit (capture)!
        h_stats = hoist_cache.stats()
        assert h_stats["misses"] == 1
        assert h_stats["hits"] >= 1
        assert precomp_calls["n"] == 1

        # Case C: flip mask from all-valid -> padded (same shape/dtype!) on next fold.
        m_padded = torch.tensor(
            [[True, True, True, True, False, False], [True, True, True, True, False, False]]
        )
        with torch.no_grad():
            o_pad = ad.preconditioned_network_forward(
                a, 1.0, {"s_trunk": s, "z_trunk": z, "token_pad_mask": m_padded}
            )
        # Masked positions [4, 5] must exclude a_in (0.0 + 2.0 bias = 2.0, no stale MASK_ALL_VALID replay!).
        assert torch.allclose(o_pad[:, 4:, :], torch.full((2, 2, 32), 2.0))
        assert torch.allclose(o_pad[:, :4, :], torch.full((2, 4, 32), 3.01))
        assert runner.stats()["invalidations"] == 1

        # Case B: recapture with padded 2D homogeneous mask -> oracle eliminates multi_sample_mask_during_capture!
        dt_fwd_calls.clear()
        with torch.no_grad():
            o_pad2 = ad.preconditioned_network_forward(
                a, 1.0, {"s_trunk": s, "z_trunk": z, "token_pad_mask": m_padded}
            )
        assert torch.allclose(o_pad2[:, 4:, :], torch.full((2, 2, 32), 2.0))
        cap_calls_pad = [c for c in dt_fwd_calls if c["capturing"]]
        assert len(cap_calls_pad) == 1
        assert not bool(cap_calls_pad[0]["op_flags"] & int(OpFlag.MASK_ALL_VALID))
        assert cap_calls_pad[0]["mask_shape"] == (1, 6)
        assert b2_plugin.get_boltz2_receiver_diagnostics()["counts"].get(
            "boltz2:diff_transformer_fwd:multi_sample_mask_during_capture", 0
        ) == 0

        # Case D: heterogeneous 2D mask declines cleanly without illegal capture call.
        m_het = torch.tensor(
            [[True, True, True, False, False, False], [True, True, False, False, False, False]]
        )
        dt_fwd_calls.clear()
        with torch.no_grad():
            _ = ad.preconditioned_network_forward(
                a, 1.0, {"s_trunk": s, "z_trunk": z, "token_pad_mask": m_het}
            )
        assert b2_plugin.get_boltz2_receiver_diagnostics()["counts"].get(
            "boltz2:diff_transformer_fwd:multi_sample_heterogeneous_seq_mask", 0
        ) >= 1
        assert not any(scans), "mask scan during capture"

        # Ordinary eager inference should not pay for graph-only mask scans.
        scans.clear()
        dt_fwd_calls.clear()
        with torch.inference_mode():
            ad.dt(a, s, z, mask=m_all_valid[0].float())
        assert len(dt_fwd_calls) == 1
        assert not scans
    finally:
        b2_plugin.unpatch_module(ad)
        b2_plugin.unpatch_module(ad.dt)


def test_w165b_mask_oracle_non_binary_inference_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed all-valid and non-binary inference masks with identical (mod_id, shape, dtype)
    must poison the oracle entry so capture declines instead of reusing all_valid."""
    capturing_state = {"active": False}
    dt_fwd_calls: list[dict[str, Any]] = []
    hoist_cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)

    class _CollisionDT(nn.Module):
        def forward(
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return a if mask is None else a * mask.unsqueeze(-1)

    dt = _CollisionDT().eval()
    monkeypatch.setattr(b2_plugin, "_is_stream_capturing_device", lambda _d: capturing_state["active"])
    monkeypatch.setattr(b2_plugin, "_is_tensor_stream_capturing", lambda _t: capturing_state["active"])
    monkeypatch.setattr(b2_plugin, "_get_pair_bias_hoist_cache", lambda: hoist_cache)
    monkeypatch.setattr(b2_plugin, "_resolve_cuda_arch_for_device", lambda _d: 120)
    monkeypatch.setattr(b2_plugin, "_get_workspace", lambda _d: torch.empty(0, dtype=torch.uint8))
    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: False)
    monkeypatch.setattr(b2_plugin, "_is_capturing_uncached", lambda *a, **kw: (False, ""))
    monkeypatch.setattr(dg, "_is_cuda_stream_capturing", lambda: capturing_state["active"])
    monkeypatch.setattr(
        b2_plugin,
        "_repack_boltz2_packed_bias",
        lambda z_t, n_blocks, h_s: z_t.permute(0, 3, 1, 2).contiguous().reshape(n_blocks, h_s, z_t.shape[1], z_t.shape[2]),
    )
    monkeypatch.setattr(
        b2_plugin,
        "detect_diffusion_transformer_module",
        lambda m, attn_mask_bias=-1e9: b2_plugin.DiffusionTransformerSpec(
            n_blocks=1,
            c_s=32,
            c_s_cond=32,
            c_z=4,
            h_s=4,
            d_s=8,
            single_trans_hidden=64,
            trans_factor=2,
            eps_norm=1e-5,
            attn_mask_bias=attn_mask_bias,
            precomputed_bias=True,
            has_q_bias=False,
            has_go_bias=False,
            is_double_gated=False,
            has_qk_norm=False,
            has_post_lnorm=False,
        )
        if isinstance(m, _CollisionDT)
        else None,
    )
    monkeypatch.setattr(
        TorchWeightSlabCache,
        "get_or_build",
        lambda self, *a, **kw: types.SimpleNamespace(slab=torch.zeros(16, dtype=torch.uint8)),
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda a_in, s_in, z_in, mask_in, *rest: (
            dt_fwd_calls.append({"capturing": capturing_state["active"], "op_flags": int(rest[3])}),
            (a_in * mask_in.unsqueeze(-1), torch.empty(0, dtype=torch.uint8)),
        )[1],
    )

    orig_dt_reg: Any = __import__("weakref").WeakKeyDictionary()
    assert b2_plugin.patch_diffusion_transformer_module(
        dt, plugin_name="boltz2", orig_registry=orig_dt_reg
    ).active
    b2_plugin.reset_boltz2_receiver_diagnostics()
    try:
        a = torch.ones(2, 6, 32)
        s = torch.zeros(2, 6, 32)
        z = torch.full((1, 6, 6, 4), 2.0)
        with torch.inference_mode():
            m_valid = torch.ones(2, 6, dtype=torch.float32)
            m_frac = torch.full((2, 6), 0.5, dtype=torch.float32)
            oracle = dg._CaptureMaskOracle(mode="record")
            with dg._capture_mask_oracle(oracle, mode="record"):
                _ = dt(a, s, z, mask=m_valid)
                _ = dt(a, s, z, mask=m_frac)
            assert len(dt_fwd_calls) == 1
            assert oracle.lookup(id(dt), tuple(m_valid.shape), m_valid.dtype) is None

            capturing_state["active"] = True
            try:
                with dg._capture_mask_oracle(oracle, mode="lookup"):
                    _ = dt(a, s, z, mask=m_valid)
                    _ = dt(a, s, z, mask=m_frac)
            finally:
                capturing_state["active"] = False
        cap_calls = [c for c in dt_fwd_calls if c["capturing"]]
        assert len(cap_calls) == 0
        assert (
            b2_plugin.get_boltz2_receiver_diagnostics()["counts"].get(
                "boltz2:diff_transformer_fwd:unclassified_mask_during_capture", 0
            )
            == 2
        )
    finally:
        b2_plugin.unpatch_module(dt)


def test_w165b_rollout_fast_path_skips_walks_and_revalidates_new_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 1c: inside sample(), steps 1..199 skip _collect_module_weight_state and
    _sync_semi_static_slots, while Step 0 of every new rollout re-validates."""
    captures: list[_CpuGraphHandle] = []
    counts = {"weight_walks": 0, "semi_syncs": 0}
    orig_collect = dg._collect_module_weight_state
    orig_sync = dg._sync_semi_static_slots

    def _counted_collect(mod: Any):
        counts["weight_walks"] += 1
        return orig_collect(mod)

    def _counted_sync(*a: Any, **kw: Any):
        counts["semi_syncs"] += 1
        return orig_sync(*a, **kw)

    monkeypatch.setattr(dg, "_collect_module_weight_state", _counted_collect)
    monkeypatch.setattr(dg, "_sync_semi_static_slots", _counted_sync)

    class _FastRolloutAtomDiff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor(1.0), requires_grad=False)

        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: Any,
            network_condition_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            sig = sigma.reshape(1, 1, 1) if isinstance(sigma, torch.Tensor) else float(sigma)
            return (
                noised_atom_coords
                + sig * 0.01
                + network_condition_kwargs["s_trunk"].mean(dim=1, keepdim=True)
                + network_condition_kwargs["feats"]["atom_mask"].unsqueeze(-1)
                + self.w
            )

        def sample(self, atom_mask: torch.Tensor, n_steps: int = 200, **nc: Any) -> torch.Tensor:
            x = torch.zeros(1, atom_mask.shape[-1], 3)
            for i in range(n_steps):
                x = self.preconditioned_network_forward(x, float(i + 1), nc)
            return x

    ad = _FastRolloutAtomDiff().eval()
    assert b2_plugin.patch_atom_diffusion_module(
        ad, capture_backend=_make_cpu_backend(captures, warmup=True)
    ).active
    try:
        nc1 = {
            "s_trunk": torch.full((1, 4, 3), 2.0),
            "feats": {"atom_mask": torch.ones(1, 4)},
            "multiplicity": 1,
        }
        with torch.no_grad():
            o1 = ad.sample(nc1["feats"]["atom_mask"], n_steps=200, **nc1)
        st1 = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st1["captures"] == 1
        assert st1["replays"] == 199
        assert st1["rollout_fast_hits"] == 199
        # Capture path checks weights pre+post on Step 0 (2 calls total), ZERO calls on steps 1..199!
        assert counts["weight_walks"] == 2
        assert counts["semi_syncs"] == 0

        # New sample() rollout with mutated s_trunk MUST re-validate on Step 0!
        nc2 = {
            "s_trunk": torch.full((1, 4, 3), 5.0),
            "feats": {"atom_mask": torch.ones(1, 4)},
            "multiplicity": 1,
        }
        with torch.no_grad():
            o2 = ad.sample(nc2["feats"]["atom_mask"], n_steps=200, **nc2)
        st2 = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st2["captures"] == 1
        # Step 0 of rollout 2 re-validates, syncs s_trunk in-place, and replays (200 replays in rollout 2).
        assert st2["replays"] == 399
        assert st2["rollout_fast_hits"] == 398
        assert counts["weight_walks"] == 3  # +1 on Step 0 of rollout 2 only!
        assert counts["semi_syncs"] == 1  # +1 on Step 0 of rollout 2 only!
        # Accumulates over 200 steps: sum_{i=1..200}(0.01*i) + 200*(5+1+1) = 201 + 1400 = 1601.
        expected_o2 = sum(0.01 * (i + 1) for i in range(200)) + 200 * (5.0 + 1.0 + 1.0)
        assert torch.allclose(o2, torch.full_like(o2, expected_o2), atol=1e-3, rtol=1e-5)
        assert not torch.allclose(o1, o2)

        # Outside sample(), calling directly uses full validation (no fast-path).
        with torch.no_grad():
            _ = ad.preconditioned_network_forward(torch.zeros(1, 4, 3), 1.0, nc2)
        st3 = b2_plugin.get_diff_graph_stats(ad)["preconditioned_network_forward"]
        assert st3["rollout_fast_hits"] == 398
        assert counts["weight_walks"] == 4
        assert counts["semi_syncs"] == 2
    finally:
        b2_plugin.unpatch_module(ad)


def test_w165b_boltz2_s_post_norm_identity_dispatches_fused_fp32_seq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 2: real Boltz-2 sets s_post_norm = nn.Identity() when post_layer_norm=False;
    must dispatch fused pairformer_fwd with OpFlag.SINGLE_SEQ_FP32 (pair_only_fwd == 0)."""
    monkeypatch.setenv("AFM_BOLTZ2_FP32_SEQ", "1")
    monkeypatch.setattr(b2_plugin, "_resolve_cuda_arch_for_device", lambda _d: 120)
    monkeypatch.setattr(b2_plugin, "_get_workspace", lambda _d: torch.empty(0, dtype=torch.uint8))
    monkeypatch.setattr(b2_plugin, "_is_capturing_uncached", lambda *a, **kw: (False, ""))
    monkeypatch.setattr(
        b2_plugin, "_get_boltz2_slab", lambda *a, **kw: torch.zeros(16, dtype=torch.uint8)
    )
    monkeypatch.setattr(
        TorchWeightSlabCache,
        "get_or_build",
        lambda self, *a, **kw: types.SimpleNamespace(slab=torch.zeros(16, dtype=torch.uint8)),
    )

    pf_flags: list[int] = []
    po_calls: list[int] = []
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pairformer_fwd",
        lambda s_in, z_in, *rest: (
            pf_flags.append(int(rest[5])),
            (s_in.float(), z_in, torch.empty(0, dtype=torch.uint8)),
        )[1],
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pair_only_fwd",
        lambda z_in, *rest: (po_calls.append(1), (z_in, torch.empty(0, dtype=torch.uint8)))[1],
    )

    mod = _MiniBoltzPairformer(n_blocks=3, with_s_post_norm=False).eval()
    for blk in mod.layers:
        blk.s_post_norm = nn.Identity()
    for p in mod.parameters():
        p.requires_grad_(False)
    assert b2_plugin.patch_module(mod).active is True
    try:
        s_bf = _as_fake_cuda(torch.randn(1, 6, 32, dtype=torch.bfloat16))
        z_bf = _as_fake_cuda(torch.randn(1, 6, 6, 128, dtype=torch.bfloat16))
        sm = _as_fake_cuda(torch.ones(1, 6, dtype=torch.bfloat16))
        pm = _as_fake_cuda(torch.ones(1, 6, 6, dtype=torch.bfloat16))
        with torch.no_grad():
            s_out, z_out = mod(s_bf, z_bf, sm, pm)
        assert len(pf_flags) == 1
        assert len(po_calls) == 0
        assert bool(pf_flags[0] & int(OpFlag.SINGLE_SEQ_FP32))
        assert s_out.dtype == torch.float32
        assert z_out.dtype == torch.bfloat16

        # Replacing one block's Identity with a real LayerNorm still falls back cleanly.
        pf_flags.clear()
        po_calls.clear()
        mod.layers[2].s_post_norm = nn.LayerNorm(32, bias=False).eval()
        mod.layers[2].s_post_norm.weight.requires_grad_(False)
        with torch.no_grad():
            _ = mod(s_bf, z_bf, sm, pm)
        assert len(pf_flags) == 0
        assert len(po_calls) == 3
    finally:
        b2_plugin.unpatch_module(mod)


def test_w165b_convert_trusted_diffusion_ephemeral_permute_199_of_200() -> None:
    """Fix 3: standalone convert() marks recognized OpenDDE/Protenix/Boltz-2/BoltzGen
    diffusion containers trusted_passthrough=True so z.permute(0,3,1,2).contiguous()
    hits 199/200 while unknown custom f(z, delta) modules stay trusted_passthrough=False."""
    from test_w135_finisher_cpu import _OpenDDEDiffusionTransformer

    torch.manual_seed(23)
    for mod_prefix in ("opendde.model.modules.diffusion", "protenix.model.modules.diffusion"):
        class _PkgDiffusionModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dt = _OpenDDEDiffusionTransformer(depth=1, c_a=128, c_s=64, c_z=128, n_heads=4)

            def forward(self, a: torch.Tensor, z_trunk: torch.Tensor, cache: Any) -> torch.Tensor:
                sc = dg.current_parent_hoist_scope()
                assert sc is not None and sc.trusted_passthrough is True
                z_eph = z_trunk.permute(0, 3, 1, 2).contiguous()
                _ = cache.get_or_compute(
                    self.dt, "convert_diff_precomp", z_eph, lambda: z_eph.mean(dim=1).clone()
                )
                return self.dt(a, torch.zeros(a.shape[0], a.shape[1], 64), z_trunk)

        _PkgDiffusionModule.__name__ = "DiffusionModule"
        _PkgDiffusionModule.__module__ = mod_prefix
        dm = _PkgDiffusionModule().eval()
        for p in dm.parameters():
            p.requires_grad_(False)
        rep = afm_convert.convert(dm, verify=False)
        assert len(rep.converted) == 1
        cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
        try:
            z_1 = torch.randn(1, 6, 6, 128)
            with torch.no_grad():
                for _ in range(200):
                    a_1 = torch.randn(1, 6, 128)
                    out = dm(a_1, z_1, cache)
                    assert out.shape == (1, 6, 128)
            st = cache.stats()
            assert st["parent_scope_hits"] == 199
            assert st["parent_scope_misses"] == 1
        finally:
            afm_convert.unconvert(dm)

    # Unknown custom module with f(z, delta) stays trusted_passthrough=False!
    class _UnknownPkgDiffusionModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dt = _OpenDDEDiffusionTransformer(depth=1, c_a=128, c_s=64, c_z=128, n_heads=4)

        def forward(self, a: torch.Tensor, z_trunk: torch.Tensor, delta: torch.Tensor, cache: Any) -> torch.Tensor:
            sc = dg.current_parent_hoist_scope()
            assert sc is not None and sc.trusted_passthrough is False
            z_child = z_trunk + delta
            return cache.get_or_compute(self, "unk_dt", z_child, lambda: z_child.mean(dim=(1, 2)).clone())

    _UnknownPkgDiffusionModule.__module__ = "my_custom_pkg.diff"
    dm_unk = _UnknownPkgDiffusionModule().eval()
    for p in dm_unk.parameters():
        p.requires_grad_(False)
    afm_convert.convert(dm_unk, verify=False)
    cache_u = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    try:
        with torch.no_grad():
            zt = torch.zeros(1, 6, 6, 128)
            o1 = dm_unk(torch.zeros(1, 6, 128), zt, torch.full_like(zt, 1.0), cache_u)
            o2 = dm_unk(torch.zeros(1, 6, 128), zt, torch.full_like(zt, 7.0), cache_u)
            assert torch.allclose(o1, torch.full_like(o1, 1.0))
            assert torch.allclose(o2, torch.full_like(o2, 7.0))
            assert cache_u.stats()["parent_scope_hits"] == 0
    finally:
        afm_convert.unconvert(dm_unk)


def test_w165b_boltz2_plugin_sample_auto_patches_even_if_forward_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 1d: Boltz2Plugin.patch() still attaches sample/precond class hooks when
    forward is already owned, and _cls_adiff_sample ensures precond runner is attached."""
    class _FakeBoltzAD(nn.Module):
        def forward(self, s_inputs, s_trunk, feats, diffusion_conditioning, multiplicity=1):
            return s_trunk

        def preconditioned_network_forward(
            self, noised_atom_coords, sigma, network_condition_kwargs, training=False
        ):
            return noised_atom_coords + float(sigma)

        def sample(self, atom_mask, **nc):
            return self.preconditioned_network_forward(torch.zeros(1, 4, 3), 2.0, nc)

    fake_mod = types.ModuleType("boltz.model.modules.diffusionv2")
    fake_mod.AtomDiffusion = _FakeBoltzAD  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boltz.model.modules.diffusionv2", fake_mod)
    monkeypatch.setenv("AFM_DIFFUSION_GRAPH", "1")
    res = b2_plugin.patch_boltz2()
    assert res.active is True
    assert PATCH_MANAGER.get_owner(_FakeBoltzAD, "forward") == "boltz2"
    assert PATCH_MANAGER.get_owner(_FakeBoltzAD, "sample") == "boltz2"
    assert PATCH_MANAGER.get_owner(_FakeBoltzAD, "preconditioned_network_forward") == "boltz2"
    try:
        ad = _FakeBoltzAD().eval()
        with torch.no_grad():
            _ = ad.sample(torch.ones(1, 4), s_trunk=torch.ones(1, 4, 3))
        assert ad in b2_plugin._DIFF_GRAPH_RUNNERS
        assert ad in b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS
    finally:
        b2_plugin.unpatch_boltz2()



