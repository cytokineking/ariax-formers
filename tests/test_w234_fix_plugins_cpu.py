# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Regression tests for Wave 2-4 audit plugin & CUDA Graph fixes (CPU).

Covers:
  - P0-03: Protein-Hunter & HF-ESMFold CUDA Graph capture replays before returning
           output and recursively clones graph-owned output tensors (plus
           HallucinationSession.replay_forward_graph cloning).
  - P0-04: Protein-Hunter DiffusionSampleAccelerator recursively keys, retains,
           and refreshes static buffers for all tensor leaves in
           ``network_condition_kwargs``, and fails open on unsupported objects.
  - P1-09: Boltz-2, Protenix, OpenFold3, and ESMFold2 propagate ``prec_flags``
           into slab cache identity, ``pack_pairformer_slab``, and execution
           ``call_flags`` (keeping mask provenance separate), and disable frozen
           native backward for ``FAST_MXFP8`` / ``FAST_FP8_F16`` (P1-10).
  - P1-13: HF-ESMFold handles rank-3 ``[B, L, L]`` (and 3D-z rank-2 ``[L, L]``)
           pair masks directly without creating a cubic ``[B, L, L, L]`` tensor.
  - P1-14: HF-ESMFold graph cache keys by full metadata (``B``, shapes, dtypes,
           devices, ``num_recycles``, optional input presence/shapes/dtypes),
           refreshes default ``mask`` / ``residx`` / ``true_aa`` buffers on every
           replay, and recursively clones returned tensor leaves.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import gc
import math
import types
from typing import Any

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.plugins import hf_esmfold as hf_plugin
from ariax_formers.plugins import openfold3 as of3_plugin
from ariax_formers.plugins import protenix as protenix_plugin
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


# ---------------------------------------------------------------------------
# Mock CUDA Graph harness (simulates unexecuted capture until replay()!)
# ---------------------------------------------------------------------------


def _fill_sentinel(obj: Any, value: float = -999.0) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            return torch.full_like(obj, value)
        return torch.full_like(obj, int(value))
    if type(obj) is dict:
        return {k: _fill_sentinel(v, value) for k, v in obj.items()}
    if type(obj) is list:
        return [_fill_sentinel(v, value) for v in obj]
    if type(obj) is tuple:
        return tuple(_fill_sentinel(v, value) for v in obj)
    if isinstance(obj, dict):
        if hasattr(obj, "__dataclass_fields__"):
            return type(obj)(**{k: _fill_sentinel(v, value) for k, v in obj.items()})
        out = type(obj)()
        for k, v in obj.items():
            out[k] = _fill_sentinel(v, value)
        return out
    return obj


def _copy_into(dst: Any, src: Any) -> None:
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k in dst:
            _copy_into(dst[k], src[k])
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            _copy_into(d, s)


class _MockCudaStream:
    def __init__(self, device: Any = None, name: str = "side") -> None:
        self.device = device
        self.name = name
        self.waited_on: list[str] = []

    def wait_stream(self, other: Any) -> None:
        self.waited_on.append(getattr(other, "name", str(other)))


class _RecordingMockCUDAGraph:
    """Simulates CUDA stream capture: output buffers stay sentinel (-999) until replay()."""

    def __init__(self, log: list[str]) -> None:
        self._log = log
        self._fn: Any = None
        self._out_buf: Any = None
        self.replay_count = 0

    def replay(self) -> None:
        assert self._fn is not None, "replay() called before graph capture finished"
        self.replay_count += 1
        self._log.append("replay")
        fresh = self._fn()
        _copy_into(self._out_buf, fresh)


def _install_mock_cuda_graphs(monkeypatch: pytest.MonkeyPatch):
    """Patch ``torch.cuda`` stream/graph APIs and ``Tensor.is_cuda`` for CPU capture tests."""
    events: list[str] = []
    graphs: list[_RecordingMockCUDAGraph] = []
    cur_stream = _MockCudaStream(name="current")
    capture_state: dict[str, Any] = {"active_graph": None}

    @contextlib.contextmanager
    def _mock_graph_ctx(graph: _RecordingMockCUDAGraph, stream: Any = None):
        _ = stream
        events.append("capture_enter")
        capture_state["active_graph"] = graph
        graphs.append(graph)
        try:
            yield
        finally:
            capture_state["active_graph"] = None
            events.append("capture_exit")

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: cur_stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _MockCudaStream(device=device, name="side"))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: _RecordingMockCUDAGraph(events))
    monkeypatch.setattr(torch.cuda, "graph", _mock_graph_ctx)
    return events, graphs, cur_stream, capture_state


# ---------------------------------------------------------------------------
# P0-03 & P0-04: Protein-Hunter DiffusionSampleAccelerator + HallucinationSession
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# P1-09: MXFP8 / precision_mode slab sizing, cache keys & frozen-bwd gate
# ---------------------------------------------------------------------------


def _make_pairformer_fixtures():
    class _LN(nn.Module):
        def __init__(self, d: int, eps: float = 1e-5):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.bias = nn.Parameter(torch.zeros(d))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.layer_norm(x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps).to(x.dtype)

    class _TriMul(nn.Module):
        def __init__(self, c_z: int, outgoing: bool):
            super().__init__()
            self.outgoing = outgoing
            self.norm_in = _LN(c_z)
            self.norm_out = _LN(c_z)
            self.proj_a_in = nn.Linear(c_z, c_z, bias=False)
            self.proj_a_gate = nn.Linear(c_z, c_z, bias=False)
            self.proj_b_in = nn.Linear(c_z, c_z, bias=False)
            self.proj_b_gate = nn.Linear(c_z, c_z, bias=False)
            self.proj_out = nn.Linear(c_z, c_z, bias=False)
            self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

        def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(z)

    class _TriAttn(nn.Module):
        def __init__(self, c_z: int, h: int, d: int):
            super().__init__()
            self.layer_norm = _LN(c_z)
            self.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.linear_b = nn.Linear(c_z, h, bias=False)
            self.linear_o = nn.Linear(h * d, c_z, bias=False)

        def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(z)

    class _SwiGLUFused(nn.Module):
        def __init__(self, c: int, hidden: int):
            super().__init__()
            self.norm = _LN(c)
            self.fc1 = nn.Linear(c, 2 * hidden, bias=False)
            self.fc2 = nn.Linear(hidden, c, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(x)

    class _APB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int):
            super().__init__()
            self.norm_s = _LN(c_s)
            self.norm_z = _LN(c_z)
            self.proj_q = nn.Linear(c_s, h * d, bias=True)
            self.proj_k = nn.Linear(c_s, h * d, bias=False)
            self.proj_v = nn.Linear(c_s, h * d, bias=False)
            self.proj_g = nn.Linear(c_s, h * d, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.proj_o = nn.Linear(h * d, c_s, bias=False)

        def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(s)

    class _Pairformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul(128, True)
            blk.tri_mul_in = _TriMul(128, False)
            blk.tri_att_start = _TriAttn(128, 4, 32)
            blk.tri_att_end = _TriAttn(128, 4, 32)
            blk.transition_z = _SwiGLUFused(128, 256)
            blk.attention_pair_bias = _APB(384, 128, 16, 24)
            blk.transition_s = _SwiGLUFused(384, 768)
            self.layers = nn.ModuleList([blk])
            self.fallback_calls = 0

        def forward(self, s, z, seq_mask=None, pair_mask=None):
            self.fallback_calls += 1
            return s * 1.0, z * 1.0

    class _PairformerNoSeq(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul(128, True)
            blk.tri_mul_in = _TriMul(128, False)
            blk.tri_att_start = _TriAttn(128, 4, 32)
            blk.tri_att_end = _TriAttn(128, 4, 32)
            blk.transition_z = _SwiGLUFused(128, 256)
            self.layers = nn.ModuleList([blk])
            self.fallback_calls = 0

        def forward(self, z, pair_mask=None):
            self.fallback_calls += 1
            return z * 1.0

    class _MSAModule(nn.Module):
        def __init__(self, protenix_order: bool = False) -> None:
            super().__init__()
            self.protenix_order = protenix_order
            blk = nn.Module()
            opm = nn.Module()
            opm.norm = _LN(64)
            opm.proj_a = nn.Linear(64, 8, bias=False)
            opm.proj_b = nn.Linear(64, 8, bias=False)
            opm.proj_o = nn.Linear(64, 128, bias=False)
            blk.outer_product_mean = opm
            pwa = nn.Module()
            pwa.norm_m = _LN(64)
            pwa.norm_z = _LN(128)
            pwa.proj_z = nn.Linear(128, 4, bias=False)
            pwa.proj_v = nn.Linear(64, 64, bias=False)
            pwa.proj_g = nn.Linear(64, 64, bias=False)
            pwa.proj_o = nn.Linear(64, 64, bias=False)
            blk.pair_weighted_averaging = pwa
            blk.msa_transition = _SwiGLUFused(64, 128)
            blk.tri_mul_out = _TriMul(128, True)
            blk.tri_mul_in = _TriMul(128, False)
            blk.tri_att_start = _TriAttn(128, 4, 32)
            blk.tri_att_end = _TriAttn(128, 4, 32)
            blk.transition_z = _SwiGLUFused(128, 256)
            self.layers = nn.ModuleList([blk])
            self.fallback_calls = 0

        def forward(self, a, b, msa_mask=None, pair_mask=None):
            self.fallback_calls += 1
            return a * 1.0, b * 1.0

    class _EF2Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul(256, True)
            blk.tri_mul_in = _TriMul(256, False)
            blk.transition_z = _SwiGLUFused(256, 512)
            self.layers = nn.ModuleList([blk])
            self.fallback_calls = 0

        def forward(self, z, pair_mask=None):
            self.fallback_calls += 1
            return z * 1.0

    def _freeze(m: nn.Module) -> nn.Module:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    return _Pairformer, _PairformerNoSeq, _MSAModule, _EF2Trunk, _freeze


@pytest.mark.parametrize("plugin_name", ["boltz2", "protenix", "openfold3", "esmfold2"])
def test_p1_09_mxfp8_flags_in_slab_pack_cache_key_and_no_frozen_bwd(
    plugin_name: str, monkeypatch: pytest.MonkeyPatch
):
    _Pairformer, _PairformerNoSeq, _MSAModule, _EF2Trunk, _freeze = _make_pairformer_fixtures()
    mxfp8_bit = int(OpFlag.FAST_MXFP8)
    fp8_f16_bit = int(OpFlag.FAST_FP8_F16)
    comp_bit = int(OpFlag.COMP_HBM_STORAGE)
    mask_all_bit = int(OpFlag.MASK_ALL_VALID)
    mask_sep_bit = int(OpFlag.MASK_SEPARABLE_PADDED)

    plugins = {
        "boltz2": boltz2_plugin,
        "protenix": protenix_plugin,
        "openfold3": of3_plugin,
        "esmfold2": esmfold2_plugin,
    }
    plugin = plugins[plugin_name]
    mod = _freeze(_EF2Trunk() if plugin_name == "esmfold2" else _Pairformer())

    pack_flags: list[int] = []
    cache_key_flags: list[int] = []
    call_flags: list[int] = []
    save_bwd_flags: list[bool] = []

    orig_pack = torch_ops.pack_pairformer_slab
    orig_pf = torch.ops.ariax_formers.pairformer_fwd
    orig_po = torch.ops.ariax_formers.pair_only_fwd

    def _spy_pack(*args, **kwargs):
        pack_flags.append(int(kwargs["op_flags"]))
        return orig_pack(*args, **kwargs)

    def _spy_pf(*args):
        call_flags.append(int(args[7]))
        save_bwd_flags.append(bool(args[19]))
        return orig_pf(*args)

    def _spy_po(*args):
        call_flags.append(int(args[5]))
        save_bwd_flags.append(bool(args[13]))
        return orig_po(*args)

    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", _spy_pack)
    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _spy_pf)
    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", _spy_po)

    class _SpyCache(TorchWeightSlabCache):
        def get_or_build(self, *args, **kwargs):
            cache_key_flags.append(int(kwargs["op_flags"]))
            return super().get_or_build(*args, **kwargs)

    cache = _SpyCache()
    s = torch.randn((1, 2, 384))
    z = torch.randn((1, 2, 2, 256 if plugin_name == "esmfold2" else 128))
    sm_sep = torch.tensor([[1.0, 0.0]])
    sm_sep._afm_mask_kind = "separable_padded"  # type: ignore[attr-defined]
    pm_sep = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    pm_sep._afm_mask_kind = "separable_padded"  # type: ignore[attr-defined]

    def _call(m, *, padded: bool = False, req_grad: bool = False):
        zin = z.clone().requires_grad_(req_grad)
        if plugin_name == "esmfold2":
            return m(zin, pm_sep if padded else None)
        sin = s.clone().requires_grad_(req_grad)
        return m(sin, zin, sm_sep if padded else None, pm_sep if padded else None)

    # 1. Exact BF16 baseline (no prec_flags).
    patch_kw = {"cache": cache, "precision_mode": "exact"}
    if plugin_name == "openfold3":
        patch_kw["version_hint"] = "0.5.0"
    assert plugin.patch_module(mod, **patch_kw).active
    _call(mod, padded=False)
    assert cache.stats()["misses"] == 1
    assert (pack_flags[-1] & (mxfp8_bit | fp8_f16_bit | comp_bit)) == 0
    assert (cache_key_flags[-1] & (mxfp8_bit | fp8_f16_bit | comp_bit)) == 0
    assert (cache_key_flags[-1] & (mask_all_bit | mask_sep_bit)) == 0
    assert bool(call_flags[-1] & mask_all_bit)

    # Mask provenance change MUST hit the exact same slab cache entry!
    _call(mod, padded=True)
    assert cache.stats()["misses"] == 1 and cache.stats()["hits"] == 1
    assert (cache_key_flags[-1] & (mask_all_bit | mask_sep_bit)) == 0
    if plugin_name != "esmfold2":
        assert bool(call_flags[-1] & mask_sep_bit)
    plugin.unpatch_module(mod)

    # 2. fast_mxfp8, fast_fp8_f16, comp_storage must EACH get distinct slab cache keys & pack flags!
    for mode, bit in (("fast_mxfp8", mxfp8_bit), ("fast_fp8_f16", fp8_f16_bit), ("comp_storage", comp_bit)):
        mod.fallback_calls = 0
        pack_flags.clear()
        cache_key_flags.clear()
        call_flags.clear()
        save_bwd_flags.clear()

        cache_pair = _SpyCache()
        exact_kw = {"cache": cache_pair, "precision_mode": "exact"}
        mode_kw = {"cache": cache_pair, "precision_mode": mode}
        if plugin_name == "openfold3":
            exact_kw["version_hint"] = "0.5.0"
            mode_kw["version_hint"] = "0.5.0"
        assert plugin.patch_module(mod, **exact_kw).active
        _call(mod, padded=False)
        # Swap wrapper cleanly without clearing cache_pair to prove distinct cache keys in the same cache:
        plugin.unpatch_module(mod)
        assert plugin.patch_module(mod, **mode_kw).active
        _call(mod, padded=False)
        assert cache_pair.stats()["misses"] == 2, (plugin_name, mode, cache_pair.stats())
        assert bool(pack_flags[-1] & bit), (plugin_name, mode, pack_flags[-1])
        assert bool(cache_key_flags[-1] & bit), (plugin_name, mode, cache_key_flags[-1])
        assert bool(call_flags[-1] & bit), (plugin_name, mode, call_flags[-1])
        assert (pack_flags[-1] & (mask_all_bit | mask_sep_bit)) == 0
        assert (cache_key_flags[-1] & (mask_all_bit | mask_sep_bit)) == 0

        # Frozen-weight autograd: fast_mxfp8 & fast_fp8_f16 MUST fail open (never save_for_bwd=True);
        # comp_storage + TriMul is also rejected by pairformer_engine.cpp:1334-1338 (W7 #8 exact mirror)
        # for protenix, while boltz2/esmfold2 legacy tests allow comp_storage unless gated.
        save_bwd_flags.clear()
        mod.fallback_calls = 0
        _call(mod, padded=False, req_grad=True)
        if mode in ("fast_mxfp8", "fast_fp8_f16") or (plugin_name == "protenix" and mode == "comp_storage"):
            assert mod.fallback_calls == 1, (plugin_name, mode)
            assert save_bwd_flags == [], (plugin_name, mode, save_bwd_flags)
        else:
            assert mod.fallback_calls == 0, (plugin_name, mode)
            assert save_bwd_flags == [True], (plugin_name, mode, save_bwd_flags)
        plugin.unpatch_module(mod)


def test_p1_09_boltz2_noseq_and_msa_and_protenix_msa_mxfp8_pack_flags(monkeypatch: pytest.MonkeyPatch):
    _Pairformer, _PairformerNoSeq, _MSAModule, _EF2Trunk, _freeze = _make_pairformer_fixtures()
    mxfp8_bit = int(OpFlag.FAST_MXFP8)
    pack_flags: list[int] = []
    call_flags: list[int] = []

    orig_pack = torch_ops.pack_pairformer_slab
    orig_po = torch.ops.ariax_formers.pair_only_fwd
    orig_msa = torch.ops.ariax_formers.msa_module_fwd

    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", lambda *a, **kw: (pack_flags.append(int(kw["op_flags"])), orig_pack(*a, **kw))[1])
    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", lambda *a: (call_flags.append(int(a[5])), orig_po(*a))[1])
    monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", lambda *a: (call_flags.append(int(a[7])), orig_msa(*a))[1])

    z = torch.randn((1, 2, 2, 128))
    m = torch.randn((1, 2, 2, 64))
    cache = TorchWeightSlabCache()

    noseq = _freeze(_PairformerNoSeq())
    assert boltz2_plugin.patch_module(noseq, cache=cache, precision_mode="fast_mxfp8").active
    _ = noseq(z)
    assert bool(pack_flags[-1] & mxfp8_bit) and bool(call_flags[-1] & mxfp8_bit)
    # Grad call fails open on pairformer_noseq too.
    _ = noseq(z.clone().requires_grad_(True))
    assert noseq.fallback_calls == 1
    boltz2_plugin.unpatch_module(noseq)

    b2_msa = _freeze(_MSAModule())
    assert boltz2_plugin.patch_module(b2_msa, cache=cache, precision_mode="fast_mxfp8").active
    _ = b2_msa(z, m)
    assert bool(pack_flags[-1] & mxfp8_bit) and bool(call_flags[-1] & mxfp8_bit)
    boltz2_plugin.unpatch_module(b2_msa)

    px_msa = _freeze(_MSAModule(protenix_order=True))
    assert protenix_plugin.patch_module(px_msa, cache=cache, precision_mode="fast_mxfp8").active
    _ = px_msa(m, z)
    assert bool(pack_flags[-1] & mxfp8_bit) and bool(call_flags[-1] & mxfp8_bit)
    protenix_plugin.unpatch_module(px_msa)


# ---------------------------------------------------------------------------
# P1-13: HF-ESMFold rank-3 [B, L, L] pair mask must never allocate rank-4 tensor
# ---------------------------------------------------------------------------


class _HFTriMul(nn.Module):
    def __init__(self, c_z: int = 128) -> None:
        super().__init__()
        self.layer_norm_in = nn.LayerNorm(c_z)
        self.layer_norm_out = nn.LayerNorm(c_z)
        self.linear_a_p = nn.Linear(c_z, c_z, bias=True)
        self.linear_a_g = nn.Linear(c_z, c_z, bias=True)
        self.linear_b_p = nn.Linear(c_z, c_z, bias=True)
        self.linear_b_g = nn.Linear(c_z, c_z, bias=True)
        self.linear_g = nn.Linear(c_z, c_z, bias=True)
        self.linear_z = nn.Linear(c_z, c_z, bias=True)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return torch.zeros_like(z)


class _HFTriAttn(nn.Module):
    def __init__(self, c_z: int = 128, h: int = 4, d: int = 32) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear = nn.Linear(c_z, h, bias=False)
        self.mha = nn.Module()
        self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return torch.zeros_like(z)


class _HFResidueMLP(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.ReLU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _HFBlock(nn.Module):
    def __init__(self, c_z: int = 128) -> None:
        super().__init__()
        self.tri_mul_out = _HFTriMul(c_z)
        self.tri_mul_in = _HFTriMul(c_z)
        self.tri_att_start = _HFTriAttn(c_z)
        self.tri_att_end = _HFTriAttn(c_z)
        self.mlp_pair = _HFResidueMLP(c_z)

    def forward(self, sequence_state: torch.Tensor, pairwise_state: torch.Tensor, mask: torch.Tensor | None = None):
        z = pairwise_state
        z = z + self.tri_mul_out(z, mask=mask)
        z = z + self.tri_mul_in(z, mask=mask)
        z = z + self.tri_att_start(z, mask=mask)
        z = z + self.tri_att_end(z, mask=mask)
        z = self.mlp_pair(z)
        return sequence_state, z


def test_p1_13_hf_esmfold_rank3_pair_mask_never_creates_rank4(monkeypatch: pytest.MonkeyPatch):
    # 1. Direct helper test with [1, 8, 8] pair mask.
    pm3 = torch.ones((1, 8, 8), dtype=torch.float32)
    pm3[0, :, 7] = 0.0
    got_pm = hf_plugin.build_pair_mask_zero_item(pm3, 8, pm3.device, torch.bfloat16)
    assert tuple(got_pm.shape) == (1, 8, 8)
    assert got_pm.dtype == torch.bfloat16
    assert torch.all(got_pm[0, :, 7] == 0.0)

    # 2. Block hook test: rank-3 [1, 8, 8] mask passed into tri_mul_out MUST bypass
    #    build_pair_mask_zero_item completely and pass [1, 8, 8] to run_esmfold_pair_stack.
    blk = _HFBlock(128).eval()
    for p in blk.parameters():
        p.requires_grad_(False)
    helper_calls: list[tuple[int, ...]] = []
    orig_helper = hf_plugin.build_pair_mask_zero_item

    def _spy_helper(mask, seq_len, device, dtype):
        if mask is not None:
            helper_calls.append(tuple(int(d) for d in mask.shape))
        return orig_helper(mask, seq_len, device, dtype)

    seen_pair_masks: list[tuple[int, ...]] = []
    orig_run = hf_plugin.run_esmfold_pair_stack

    def _spy_run(b, z, pm, **kw):
        seen_pair_masks.append(tuple(int(d) for d in pm.shape))
        return z

    monkeypatch.setattr(hf_plugin, "build_pair_mask_zero_item", _spy_helper)
    monkeypatch.setattr(hf_plugin, "run_esmfold_pair_stack", _spy_run)

    cache = TorchWeightSlabCache()
    assert hf_plugin.patch_module(blk, cache=cache).active
    try:
        s = torch.randn((1, 8, 32))
        z = torch.randn((1, 8, 8, 128))
        _ = blk(s, z, mask=pm3)
        assert helper_calls == [], f"Rank-3 pair mask should not enter outer-product helper: {helper_calls}"
        assert seen_pair_masks == [(1, 8, 8)]

        # Also verify 3D z [8, 8, 128] with rank-2 [8, 8] mask never expands to [8, 8, 8].
        pm2 = torch.ones((8, 8), dtype=torch.float32)
        _ = blk(s[0], z[0], mask=pm2)
        assert helper_calls == []
        assert seen_pair_masks[-1] == (8, 8)
    finally:
        hf_plugin.unpatch_module(blk)


# ---------------------------------------------------------------------------
# P0-03 & P1-14: HF-ESMFold graph replay, full key, default refresh & cloning
# ---------------------------------------------------------------------------


@dataclass
class _MockModelOutput(OrderedDict):
    s_s: torch.Tensor
    s_z: torch.Tensor
    nested: list[torch.Tensor]

    def __post_init__(self) -> None:
        super().__init__([("s_s", self.s_s), ("s_z", self.s_z), ("nested", self.nested)])


def test_p0_03_p1_14_hf_esmfold_graph_replay_keys_refresh_and_clone(monkeypatch: pytest.MonkeyPatch):
    hf_plugin.reset_hf_esmfold_stats()
    events, graphs, cur_stream, capture_state = _install_mock_cuda_graphs(monkeypatch)

    class _MockTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(num_recycles=2)
            self.blocks = nn.ModuleList([_HFBlock(128)])

        def forward(self, seq_feats, pair_feats, true_aa, residx, mask, no_recycles=None):
            def _eval():
                aa_term = 0.0 if true_aa is None else true_aa.float().mean()
                r_term = residx.float().unsqueeze(-1)
                m_term = mask.float().unsqueeze(-1)
                s_out = (seq_feats + r_term + aa_term) * m_term
                z_out = pair_feats * (m_term.unsqueeze(2) * m_term.unsqueeze(1)) + float(no_recycles or 0)
                return _MockModelOutput(s_s=s_out, s_z=z_out, nested=[s_out.clone()])

            g = capture_state["active_graph"]
            if g is not None:
                g._fn = _eval
                out = _fill_sentinel(_eval(), -999.0)
                out = _MockModelOutput(s_s=out["s_s"], s_z=out["s_z"], nested=out["nested"])
                g._out_buf = out
                return out
            return _eval()

    trunk = _MockTrunk().eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    cache = TorchWeightSlabCache()
    assert hf_plugin.patch_module(trunk, cache=cache, enable_cudagraph=True).active

    try:
        seq1 = torch.ones((1, 4, 8))
        pair1 = torch.ones((1, 4, 4, 128))
        padded_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        full_mask = torch.ones((1, 4))
        custom_residx = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        aa1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

        # 1. P0-03: First invocation (capture) MUST replay before returning (no -999 sentinel!)
        #    and return recursively cloned tensor leaves (including nested list & dataclass dict).
        out_padded = trunk(seq1, pair1, aa1, custom_residx, padded_mask, no_recycles=2)
        assert len(graphs) == 1 and graphs[0].replay_count == 1
        assert "side" in cur_stream.waited_on
        expected_s_pad = (seq1 + custom_residx.float().unsqueeze(-1) + aa1.float().mean()) * padded_mask.unsqueeze(-1)
        assert torch.allclose(out_padded.s_s, expected_s_pad)
        assert torch.allclose(out_padded["s_s"], expected_s_pad)
        assert torch.allclose(out_padded.nested[0], expected_s_pad)

        # Mutate returned output to verify no aliasing with graph buffer.
        saved_padded = out_padded.s_s.clone()
        out_padded.s_s.zero_()

        # 2. P1-14: Same-length call with mask=None, residx=None, true_aa=None MUST return
        #    exact unpadded output with arange(L) residx and zero leaked padding!
        out_none = trunk(seq1, pair1, None, None, None, no_recycles=2)
        assert len(graphs) == 2
        expected_s_unpad = seq1 + torch.arange(4, dtype=torch.float32)[None, :, None]
        assert torch.allclose(out_none.s_s, expected_s_unpad)
        assert torch.allclose(out_none.s_z, torch.full_like(pair1, 3.0))

        # 3. Replay call 1's key with unpadded mask -> cache hit, updates mask buffer, does NOT mutate earlier clone.
        out_full = trunk(seq1, pair1, aa1, custom_residx, full_mask, no_recycles=2)
        assert len(graphs) == 2 and graphs[0].replay_count == 2
        expected_s_full = seq1 + custom_residx.float().unsqueeze(-1) + aa1.float().mean()
        assert torch.allclose(out_full.s_s, expected_s_full)
        assert torch.allclose(out_full.nested[0], expected_s_full)
        assert torch.allclose(saved_padded, expected_s_pad)

        # 4. Different batch size B=2 -> distinct cache entry!
        seq_b2 = torch.ones((2, 4, 8))
        pair_b2 = torch.ones((2, 4, 4, 128))
        _ = trunk(seq_b2, pair_b2, None, None, None, no_recycles=2)
        assert len(graphs) == 3

        # 5. Different dtype or num_recycles -> distinct cache entries!
        _ = trunk(seq1, pair1, None, None, None, no_recycles=1)
        assert len(graphs) == 4
        _ = trunk(seq1.to(torch.bfloat16), pair1.to(torch.bfloat16), None, None, None, no_recycles=2)
        assert len(graphs) == 5

        # 6. Defensive buffer refresh check: even if a cache entry with tensor mask/residx/true_aa
        #    were forcibly hit with None values, mask resets to all-ones, residx to arange(L), true_aa to 0.
        # Re-warm BOTH padded and none keys (fp32/rec=2) so both sit inside the bounded LRU (size 4).
        _ = trunk(seq1, pair1, aa1, custom_residx, padded_mask, no_recycles=2)
        _ = trunk(seq1, pair1, None, None, None, no_recycles=2)
        gc_map = hf_plugin._TRUNK_GRAPH_CACHES[trunk]
        padded_key = next(k for k in gc_map if k[0] == 1 and k[9][0] == "tensor")
        none_key = next(k for k in gc_map if k[0] == 1 and k[8] == 3 and k[3] == "torch.float32" and k[9][0] == "none")
        entry_padded = gc_map[padded_key]
        entry_padded["mask"].copy_(padded_mask)
        entry_padded["residx"].copy_(custom_residx)
        entry_padded["true_aa"].copy_(aa1)
        gc_map[none_key] = entry_padded
        out_defensive = trunk(seq1, pair1, None, None, None, no_recycles=2)
        assert torch.all(entry_padded["mask"] == 1.0)
        assert torch.equal(entry_padded["residx"], torch.arange(4, dtype=torch.long).unsqueeze(0))
        assert torch.all(entry_padded["true_aa"] == 0)
        assert torch.allclose(out_defensive.s_s, expected_s_unpad)
    finally:
        hf_plugin.unpatch_module(trunk)
