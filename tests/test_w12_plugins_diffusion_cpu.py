# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 12 Track D CPU unit tests (plugins, graph runner, bias cache, kabsch, slab views, SWA)."""
from __future__ import annotations

import functools
import gc
import math
import sys
import tempfile
import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn

from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import boltzgen as boltzgen_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.plugins import opendde as opendde_plugin
from ariax_formers.plugins import openfold3 as openfold3_plugin
from ariax_formers.plugins import protenix as protenix_plugin
from ariax_formers.torch import diffusion_adapters as da
from ariax_formers.torch import diffusion_graph as dg
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import OpFlag


def _install_fake_mod(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            m = types.ModuleType(parent)
            m.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent, m)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _freeze(mod: nn.Module, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


class _FakeGraph:
    def __init__(self, fn: Any, dyn_bufs: Any, kw: dict[str, Any], replay_counter: dict[str, int]) -> None:
        self.fn = fn
        self.dyn_bufs = dyn_bufs
        self.kw = kw
        self.counter = replay_counter
        self.out = fn(*dyn_bufs, **kw)

    def replay(self) -> None:
        self.counter["replay"] += 1
        if self.counter.get("raise_cuda_on_replay"):
            raise RuntimeError("CUDA error: unspecified launch failure")
        res = self.fn(*self.dyn_bufs, **self.kw)
        self.out.copy_(res)


# ---------------------------------------------------------------------------
# 1. DiffusionGraphRunner hardening (same-dict mutation, rollout, run_method,
#    kill switch, CUDA replay propagation, global WeakSet cleanup)
# ---------------------------------------------------------------------------


def test_w12_diffusion_graph_runner_nested_mutation_and_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = {"capture": 0, "replay": 0}

    def _backend(fn: Any, dyn_bufs: Any, kw: dict[str, Any], _warmup: int) -> tuple[_FakeGraph, torch.Tensor]:
        counts["capture"] += 1
        g = _FakeGraph(fn, dyn_bufs, kw, counts)
        return g, g.out

    runner = dg.DiffusionGraphRunner(capture_backend=_backend, max_graph_shapes=4)
    cond_dict: dict[str, Any] = {
        "pair": torch.full((4, 3), 1.0),
        "to_keys": functools.partial(lambda x, w=32: x, w=32),
    }
    step_fn = lambda r, pair_cache=None, **_kw: r + pair_cache["pair"]

    with torch.no_grad():
        r0 = torch.zeros(4, 3)
        o1 = runner.run_step(step_fn, (r0,), static_kwargs={"pair_cache": cond_dict})
        o2 = runner.run_step(step_fn, (r0 + 2.0,), static_kwargs={"pair_cache": cond_dict})
        assert torch.allclose(o1, torch.full((4, 3), 1.0))
        assert torch.allclose(o2, torch.full((4, 3), 3.0))
        # Mutating caller's returned clone must NOT corrupt cached graph output buffer!
        o2.fill_(999.0)
        o2b = runner.run_step(step_fn, (r0 + 2.0,), static_kwargs={"pair_cache": cond_dict})
        assert torch.allclose(o2b, torch.full((4, 3), 3.0))
        assert counts["capture"] == 1 and counts["replay"] == 2

        # In-place mutation of tensor inside SAME dict id MUST re-capture (never stale-replay!).
        cond_dict["pair"].add_(5.0)
        o3 = runner.run_step(step_fn, (r0,), static_kwargs={"pair_cache": cond_dict})
        assert torch.allclose(o3, torch.full((4, 3), 6.0))
        assert counts["capture"] == 2

        # Replacing nested tensor inside SAME dict id MUST re-capture!
        cond_dict["pair"] = torch.full((4, 3), 10.0)
        o4 = runner.run_step(step_fn, (r0,), static_kwargs={"pair_cache": cond_dict})
        assert torch.allclose(o4, torch.full((4, 3), 10.0))
        assert counts["capture"] == 3

        # Advancing rollout generation MUST re-capture even with identical tensors!
        runner.bump_rollout()
        o5 = runner.run_step(step_fn, (r0,), static_kwargs={"pair_cache": cond_dict})
        assert torch.allclose(o5, torch.full((4, 3), 10.0))
        assert counts["capture"] == 4

        # Dynamic buffer alias preservation: two identical dynamic tensors share one buffer.
        def _alias_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            assert a.data_ptr() == b.data_ptr()
            return a + b

        x_alias = torch.full((3,), 2.5)
        o_alias = runner.run_step(_alias_fn, (x_alias, x_alias))
        assert torch.allclose(o_alias, torch.full((3,), 5.0))

        # run_method helper + full fallback preservation on decline (None from extractor).
        class _DummyModel:
            def __init__(self) -> None:
                self.bias = 7.0

            def forward(self, x: torch.Tensor, scale: float = 1.0, extra: str = "ok") -> tuple[torch.Tensor, str]:
                return x * scale + self.bias, extra

        dm = _DummyModel()
        out_m, tag_m = runner.run_method(
            dm,
            _DummyModel.forward,
            lambda _inst, x, scale=1.0, extra="ok": ((x,), None, {"scale": scale, "extra": extra}, "ep"),
            torch.full((2,), 3.0),
            scale=2.0,
            extra="cap",
        )
        assert torch.allclose(out_m, torch.full((2,), 13.0)) and tag_m == "cap"
        out_fb, tag_fb = runner.run_method(
            dm,
            _DummyModel.forward,
            lambda *_a, **_kw: None,
            torch.full((2,), 3.0),
            scale=4.0,
            extra="fb",
        )
        assert torch.allclose(out_fb, torch.full((2,), 19.0)) and tag_fb == "fb"

        # Unknown mutable Python object forces eager fallback (no capture).
        class _Opaque:
            pass

        prev_caps = counts["capture"]
        prev_fbs = runner.stats()["fallbacks"]
        _ = runner.run_step(lambda x, obj=None: x + 1.0, (torch.ones(2),), static_kwargs={"obj": _Opaque()})
        assert counts["capture"] == prev_caps
        assert runner.stats()["fallbacks"] == prev_fbs + 1

        # AFM_DIFFUSION_GRAPH=0 kill switch dynamically disables capture/replay.
        monkeypatch.setenv("AFM_DIFFUSION_GRAPH", "0")
        assert dg.diffusion_graph_enabled() is False
        prev_caps = counts["capture"]
        prev_replays = counts["replay"]
        out_off = runner.run_step(step_fn, (torch.ones(4, 3),), static_kwargs={"pair_cache": cond_dict})
        assert torch.allclose(out_off, torch.full((4, 3), 11.0))
        assert counts["capture"] == prev_caps and counts["replay"] == prev_replays
        monkeypatch.delenv("AFM_DIFFUSION_GRAPH", raising=False)

    st = runner.stats()
    for expected_key in (
        "captures", "capture_attempts", "capture_failures", "hits", "replays",
        "misses", "negative_cached", "negative_hits", "invalidations",
        "stale_epoch_rejections", "dynamic_copy_bytes", "output_clone_bytes",
        "retired_entries", "pending_retirements", "fallbacks", "resets",
        "entries", "disabled",
    ):
        assert expected_key in st, f"Missing counter {expected_key}"
    assert st["output_clone_bytes"] > 0 and st["dynamic_copy_bytes"] > 0

    # CUDA execution error on replay MUST propagate rather than silently falling back.
    counts_err = {"capture": 0, "replay": 0, "raise_cuda_on_replay": 1}
    runner_err = dg.DiffusionGraphRunner(
        capture_backend=lambda fn, db, kw, _w: (g := _FakeGraph(fn, db, kw, counts_err), g.out)
    )
    def _err_step(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    with torch.no_grad():
        _ = runner_err.run_step(_err_step, (torch.ones(2),))
        with pytest.raises(RuntimeError, match="CUDA error"):
            _ = runner_err.run_step(_err_step, (torch.ones(2),))

    # Global WeakSet cleanup resets all active runners & bias caches.
    bc = dg.PairBiasHoistCache(max_entries=4)
    z_tmp = torch.randn(1, 2, 2, 4)
    bc.get_or_compute_token_bias(None, z_tmp, lambda: (z_tmp, torch.empty(0)))
    assert bc.stats()["entries"] == 1 and runner.stats()["entries"] > 0
    dg.clear_all_diffusion_graphs()
    assert runner.stats()["entries"] == 0 and bc.stats()["entries"] == 0


# ---------------------------------------------------------------------------
# 2. PairBiasHoistCache byte budget, slab/extra_sources invalidation & owner GC
# ---------------------------------------------------------------------------


def test_w12_pair_bias_hoist_cache_budget_slab_and_generation() -> None:
    class _Owner:
        pass

    owner = _Owner()
    # 1024 B budget: a 512 B tensor fits, two trigger eviction, a 2048 B tensor runs uncached.
    cache = dg.PairBiasHoistCache(max_entries=4, max_bytes=1024)
    calls = {"n": 0}

    def _mk(val: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        return val.clone()

    t1 = torch.ones(128, dtype=torch.float32)  # 512 B
    t2 = torch.full((128,), 2.0, dtype=torch.float32)  # 512 B
    t3 = torch.full((128,), 3.0, dtype=torch.float32)  # 512 B
    slab1 = torch.zeros(16, dtype=torch.uint8)
    slab2 = torch.zeros(16, dtype=torch.uint8)

    v1 = cache.get_or_compute(owner, "k1", t1, lambda: _mk(t1), slab=slab1)
    v1_hit = cache.get_or_compute(owner, "k1", t1, lambda: _mk(t1), slab=slab1)
    assert v1 is v1_hit and calls["n"] == 1

    # Replacing slab invalidates cached bias!
    _ = cache.get_or_compute(owner, "k1", t1, lambda: _mk(t1), slab=slab2)
    assert calls["n"] == 2 and cache.stats()["invalidations"] == 1

    # Adding t2 + t3 forces byte-budget eviction (stays <= 1024 B).
    cache.get_or_compute(owner, "k2", t2, lambda: _mk(t2))
    cache.get_or_compute(owner, "k3", t3, lambda: _mk(t3))
    assert cache.stats()["bytes"] <= 1024
    assert cache.stats()["evictions"] >= 1

    # Oversized tensor (2048 B > 1024 B) runs uncached.
    big = torch.zeros(512, dtype=torch.float32)
    prev_entries = cache.stats()["entries"]
    _ = cache.get_or_compute(owner, "big", big, lambda: _mk(big))
    assert cache.stats()["entries"] == prev_entries

    # Versionless inference tensor: uncached without generation, cached WITH explicit generation.
    with torch.inference_mode():
        z_inf = torch.randn(32, dtype=torch.float32)
    c_inf = {"n": 0}
    cache.get_or_compute(owner, "inf", z_inf, lambda: (c_inf.__setitem__("n", c_inf["n"] + 1), z_inf)[1])
    cache.get_or_compute(owner, "inf", z_inf, lambda: (c_inf.__setitem__("n", c_inf["n"] + 1), z_inf)[1])
    assert c_inf["n"] == 2

    cache.get_or_compute(owner, "inf_gen", z_inf, lambda: (c_inf.__setitem__("n", c_inf["n"] + 1), z_inf)[1], generation=1)
    cache.get_or_compute(owner, "inf_gen", z_inf, lambda: (c_inf.__setitem__("n", c_inf["n"] + 1), z_inf)[1], generation=1)
    assert c_inf["n"] == 3

    wr = weakref.ref(owner)
    del owner
    gc.collect()
    assert wr() is None and cache.stats()["entries"] == 0


# ---------------------------------------------------------------------------
# 3. boltz2.py extra_attn_bias preservation (Astra #4)
# ---------------------------------------------------------------------------


def test_w12_boltz2_extra_attn_bias_never_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = boltz2_plugin.DiffusionTransformerSpec(
        n_blocks=2, c_s=32, c_z=16, h_s=2, d_s=16,
        single_trans_hidden=64, trans_factor=2, eps_norm=1e-5, precomputed_bias=True,
    )
    owner = nn.Module()
    with torch.inference_mode():
        eb = torch.full((4, 4), 3.0)
        z_list = [torch.zeros(1, 2, 4, 4) for _ in range(2)]
        z_packed3 = torch.zeros(4, 4, 4)
        z_packed4 = torch.zeros(1, 4, 4, 4)
        z_dhl = torch.zeros(2, 2, 4, 4)
        z_plain3 = torch.zeros(4, 4, 2)

    for cand in (z_list, z_packed3, z_packed4, z_dhl, z_plain3):
        out, _flags, reason = boltz2_plugin._normalize_diff_precomputed_bias(
            owner, cand, spec, 4, extra_attn_bias=eb
        )
        assert out is not None and reason == "ok"
        assert torch.allclose(out, torch.full_like(out, 3.0))

    # Incompatible extra_attn_bias shape must decline cleanly (never silently drop or crash).
    bad_eb = torch.full((7, 7), 1.0)
    out_bad, _flags, reason_bad = boltz2_plugin._normalize_diff_precomputed_bias(
        owner, z_dhl, spec, 4, extra_attn_bias=bad_eb
    )
    assert out_bad is None and reason_bad == "extra_attn_bias_shape_mismatch"

    # Raw (non-precomputed) DiffusionTransformer MUST decline if diff_precompute_biases returns None
    # when extra_attn_bias is provided (Astra #4)!
    class _RawDiffMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList()
            for _ in range(2):
                blk = nn.Module()
                apb = nn.Module()
                apb.num_heads = 2
                apb.layernorm_a = nn.Module()
                apb.layernorm_a.a_norm = nn.LayerNorm(32, elementwise_affine=False)
                apb.layernorm_a.s_norm = nn.LayerNorm(32, bias=False)
                apb.layernorm_a.s_scale = nn.Linear(32, 32, bias=True)
                apb.layernorm_a.s_bias = nn.Linear(32, 32, bias=False)
                apb.linear_a_last = nn.Linear(32, 32, bias=True)
                apb.layernorm_z = nn.LayerNorm(16, bias=False)
                apb.linear_nobias_z = nn.Linear(16, 2, bias=False)
                attn = nn.Module()
                attn.num_heads = 2
                attn.proj_q = nn.Linear(32, 32, bias=True)
                attn.proj_k = nn.Linear(32, 32, bias=False)
                attn.proj_v = nn.Linear(32, 32, bias=False)
                attn.proj_g = nn.Linear(32, 32, bias=False)
                attn.proj_o = nn.Linear(32, 32, bias=False)
                apb.attention = attn
                blk.attention_pair_bias = apb
                ct = nn.Module()
                ct.adaln = nn.Module()
                ct.adaln.a_norm = nn.LayerNorm(32, elementwise_affine=False)
                ct.adaln.s_norm = nn.LayerNorm(32, bias=False)
                ct.adaln.s_scale = nn.Linear(32, 32, bias=True)
                ct.adaln.s_bias = nn.Linear(32, 32, bias=False)
                ct.og = nn.Linear(32, 32, bias=True)
                ct.fc1 = nn.Linear(32, 64, bias=False)
                ct.fc2 = nn.Linear(32, 64, bias=False)
                ct.fc3 = nn.Linear(64, 32, bias=False)
                blk.conditioned_transition_block = ct
                self.blocks.append(blk)

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, extra_attn_bias: torch.Tensor | None = None) -> torch.Tensor:
            return a + (0.0 if extra_attn_bias is None else 99.0)

    raw_mod = _freeze(_RawDiffMod())
    monkeypatch.setattr(boltz2_plugin, "_has_diff_precompute_op", lambda: True)
    monkeypatch.setattr(boltz2_plugin, "_try_diff_precompute_biases", lambda *a, **kw: None)
    reg: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
    res = boltz2_plugin.patch_diffusion_transformer_module(raw_mod, plugin_name="boltz2", orig_registry=reg)
    assert res.active
    try:
        a = torch.randn(1, 4, 32)
        s = torch.randn(1, 4, 32)
        z = torch.randn(1, 4, 4, 16)
        eb_live = torch.ones(4, 4)
        got = raw_mod(a, s, z, extra_attn_bias=eb_live)
        # Must have fallen back to original forward (a + 99.0), NOT dropped extra_attn_bias!
        assert torch.allclose(got, a + 99.0)
    finally:
        boltz2_plugin.unpatch_module(raw_mod)


# ---------------------------------------------------------------------------
# 4. kabsch_align_fwd wrapper fallback preservation & device validation (Astra #14)
# ---------------------------------------------------------------------------


def test_w12_kabsch_wrapper_preserves_args_kwargs_and_checks_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    fb_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _orig_wra(pred: torch.Tensor, true: torch.Tensor, w: torch.Tensor, mask: torch.Tensor | None = None, **extra: Any) -> torch.Tensor:
        fb_calls.append(((pred, true, w, mask), dict(extra)))
        return pred + 42.0

    kabsch_calls: list[int] = []
    monkeypatch.setattr(
        torch_ops,
        "kabsch_align_fwd",
        lambda xs, xt, w: (kabsch_calls.append(1), xt.clone())[1],
        raising=False,
    )
    wrapped = boltz2_plugin._wrap_weighted_rigid_align(_orig_wra, "boltz2")

    p = torch.randn(1, 8, 3)
    t = torch.randn(1, 8, 3)
    w = torch.ones(1, 8)

    # Extra keyword argument when mask is None MUST preserve all args/kwargs verbatim!
    out_extra = wrapped(p, t, w, mask=None, eps=1e-4)
    assert torch.allclose(out_extra, p + 42.0)
    assert kabsch_calls == []
    assert len(fb_calls) == 1 and fb_calls[-1][1] == {"eps": 1e-4}

    # Negative weights on CPU must fall back cleanly to orig_fn.
    w_neg = w.clone()
    w_neg[0, 0] = -1.0
    out_neg = wrapped(p, t, w_neg)
    assert torch.allclose(out_neg, p + 42.0) and kabsch_calls == []

    # Non-finite coordinates must fall back cleanly to orig_fn.
    p_nan = p.clone()
    p_nan[0, 0, 0] = float("nan")
    out_nan = wrapped(p_nan, t, w)
    assert torch.allclose(out_nan, p_nan + 42.0, equal_nan=True) and kabsch_calls == []

    # Valid call uses kabsch_align_fwd.
    out_ok = wrapped(p, t, w)
    assert torch.equal(out_ok, t) and kabsch_calls == [1]

    # Reflection & zero-weight parity via actual CPU kabsch_align_fwd reference.
    monkeypatch.undo()
    ref_src = torch.randn(2, 16, 3, dtype=torch.float32)
    ref_tgt = ref_src.clone()
    ref_tgt[..., 0] = -ref_tgt[..., 0]  # pure reflection (det = -1)
    weights_zero = torch.zeros(2, 16, dtype=torch.float32)
    weights_zero[0] = 1.0
    aligned = torch_ops.kabsch_align_fwd(ref_src, ref_tgt, weights_zero)
    assert torch.equal(aligned[1], ref_src[1])  # zero weight preserves source exactly
    assert torch.isfinite(aligned[0]).all()

    # Boltz2Plugin patches BOTH boltz.model.loss.diffusionv2 and boltz.model.modules.diffusionv2.
    _install_fake_mod(monkeypatch, "boltz.model.loss.diffusionv2", weighted_rigid_align=_orig_wra)
    _install_fake_mod(monkeypatch, "boltz.model.modules.diffusionv2", weighted_rigid_align=_orig_wra)
    res_b2 = boltz2_plugin.patch_boltz2()
    assert res_b2.active
    try:
        assert "boltz.model.loss.diffusionv2.weighted_rigid_align" in res_b2.patched_symbols
        assert "boltz.model.modules.diffusionv2.weighted_rigid_align" in res_b2.patched_symbols
    finally:
        boltz2_plugin.unpatch_boltz2()


# ---------------------------------------------------------------------------
# 5. OpenDDE working DiffusionModule step runner
# ---------------------------------------------------------------------------


def test_w12_opendde_diffusion_module_graph_runner_installed_and_invoked(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = {"capture": 0, "replay": 0}

    class _FakeDiffMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)

        def forward(self, x_noisy: torch.Tensor, s_trunk: torch.Tensor | None = None) -> torch.Tensor:
            return x_noisy + (0.0 if s_trunk is None else s_trunk)

    _install_fake_mod(monkeypatch, "opendde.model.modules.diffusion", DiffusionModule=_FakeDiffMod)
    def _od_backend(fn: Any, db: Any, kw: dict[str, Any], _w: int) -> tuple[_FakeGraph, torch.Tensor]:
        counts["capture"] += 1
        g = _FakeGraph(fn, db, kw, counts)
        return g, g.out

    monkeypatch.setattr(
        opendde_plugin,
        "_try_get_diff_graph_runner",
        lambda inst, capture_backend=None: opendde_plugin._DIFF_GRAPH_RUNNERS.setdefault(
            inst,
            dg.DiffusionGraphRunner(owner=inst, capture_backend=_od_backend),
        ),
    )

    res = opendde_plugin.patch_opendde()
    assert res.active
    try:
        import opendde.model.modules.diffusion as od_diff

        dm = _freeze(od_diff.DiffusionModule())
        s_t = torch.ones(2, 4)
        with torch.no_grad():
            o1 = dm(torch.zeros(2, 4), s_trunk=s_t)
            o2 = dm(torch.full((2, 4), 2.0), s_trunk=s_t)
        assert torch.allclose(o1, torch.ones(2, 4))
        assert torch.allclose(o2, torch.full((2, 4), 3.0))
        assert counts["capture"] == 1 and counts["replay"] == 1
        assert "forward" in dm.__dict__
    finally:
        opendde_plugin.unpatch_opendde()
    assert "forward" not in dm.__dict__


# ---------------------------------------------------------------------------
# 6. BoltzGen FP32 cond_trans unblock & capture gate
# ---------------------------------------------------------------------------


class _BGSwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v, g = x.chunk(2, dim=-1)
        return v * torch.nn.functional.silu(g)


class _BGAdaLN(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(c, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(c, bias=False)
        self.s_scale = nn.Linear(c, c, bias=True)
        self.s_bias = nn.Linear(c, c, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        sn = self.s_norm(s)
        return torch.sigmoid(self.s_scale(sn)) * self.a_norm(a) + self.s_bias(sn)


class _BGCondTrans(nn.Module):
    def __init__(self, c: int = 64, exp: int = 2) -> None:
        super().__init__()
        h = c * exp
        self.adaln = _BGAdaLN(c)
        self.swish_gate = nn.Sequential(nn.Linear(c, 2 * h, bias=False), _BGSwiGLU())
        self.a_to_b = nn.Linear(c, h, bias=False)
        self.b_to_a = nn.Linear(h, c, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(c, c, bias=True), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        an = self.adaln(a, s)
        return self.output_projection(s) * self.b_to_a(self.swish_gate(an) * self.a_to_b(an))


def test_w12_boltzgen_fp32_cond_trans_unblock_and_capture_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_DIFF_STRICT_FP32", "1")
    monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", raising=False)
    assert boltzgen_plugin._boltzgen_cond_trans_cast_fp32_enabled() is False

    ct = _freeze(_BGCondTrans(64, exp=2))
    res = boltzgen_plugin.patch_boltzgen_cond_trans(ct)
    assert res.active
    try:
        a = torch.randn(1, 4, 64, dtype=torch.float32)
        s = torch.randn(1, 4, 64, dtype=torch.float32)

        # Case A: FP32 op available -> dispatches FP32 inputs & FP32 weights (NO BF16 cast!).
        seen: list[tuple[torch.dtype, torch.dtype]] = []

        def _fake_f32_op(a_in: torch.Tensor, _s: torch.Tensor, _lns: Any, sw: torch.Tensor, *_rest: Any) -> torch.Tensor:
            seen.append((a_in.dtype, sw.dtype))
            return a_in + 5.0

        monkeypatch.setattr(torch_ops, "boltzgen_cond_trans_fwd_f32", _fake_f32_op, raising=False)
        # Also simulate CUDA Graph capture with a non-empty static workspace -> MUST NOT decline!
        monkeypatch.setattr(boltzgen_plugin, "_is_stream_capturing_device", lambda _d: True)
        monkeypatch.setattr(boltzgen_plugin, "_get_non_inference_workspace", lambda d: torch.zeros(64, dtype=torch.uint8, device=d))
        got = ct(a, s)
        assert torch.allclose(got, a + 5.0)
        assert seen == [(torch.float32, torch.float32)]

        # Case B: During capture with empty/no workspace -> declines cleanly!
        monkeypatch.setattr(boltzgen_plugin, "_get_non_inference_workspace", lambda d: torch.empty(0, dtype=torch.uint8, device=d))
        ref = _BGCondTrans.forward(ct, a, s)
        got_no_ws = ct(a, s)
        assert torch.allclose(got_no_ws, ref)
        assert len(seen) == 1

        # Case C: FP32 op absent -> declines cleanly to original FP32 forward.
        monkeypatch.delattr(torch_ops, "boltzgen_cond_trans_fwd_f32", raising=False)
        monkeypatch.setattr(boltzgen_plugin, "_is_stream_capturing_device", lambda _d: False)
        got_fb = ct(a, s)
        assert torch.allclose(got_fb, ref)
    finally:
        boltzgen_plugin.unpatch_module(ct)


# ---------------------------------------------------------------------------
# 7. Protein-Hunter in-memory fix_unk, MPNN lazy seam & rollout graph refresh
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 8. ESMFold2 zero-copy slab views, pre-load rematerialization, DeviceSchedule,
#    strict SWA detection & incremental patch preservation
# ---------------------------------------------------------------------------


class _FakeEsmcBlock(nn.Module):
    def __init__(self, d: int = 16, h: int = 2, ff: int = 32) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.layernorm_qkv = nn.Sequential(
            nn.LayerNorm(d, bias=True),
            nn.Linear(d, 3 * d, bias=False),
        )
        self.attn.q_ln = nn.LayerNorm(d, bias=False)
        self.attn.k_ln = nn.LayerNorm(d, bias=False)
        self.attn.out_proj = nn.Linear(d, d, bias=False)
        self.attn.n_heads = h
        self.ffn = nn.Sequential(
            nn.LayerNorm(d, bias=True),
            nn.Linear(d, 2 * ff, bias=False),
            nn.Identity(),
            nn.Linear(ff, d, bias=False),
        )


class _FakeEsmcStack(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 16, h: int = 2, ff: int = 32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_FakeEsmcBlock(d, h, ff) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d, bias=False)


def _make_aligned_slab(nbytes: int) -> torch.Tensor:
    raw = torch.zeros(nbytes + 256, dtype=torch.uint8)
    mis = int(raw.data_ptr()) % 256
    pad = (256 - mis) % 256
    return raw.narrow(0, pad, nbytes)


def test_w12_esmfold2_zero_copy_slab_views_and_load_state_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    d, h, ff, n_layers = 128, 2, 256, 2
    mod = _FakeEsmcStack(n_layers=n_layers, d=d, h=h, ff=ff)
    with torch.no_grad():
        for blk in mod.blocks:
            blk.attn.layernorm_qkv[1].weight.data = blk.attn.layernorm_qkv[1].weight.data.to(torch.bfloat16)
            blk.attn.out_proj.weight.data = blk.attn.out_proj.weight.data.to(torch.bfloat16)
            blk.ffn[1].weight.data = blk.ffn[1].weight.data.to(torch.bfloat16)
            blk.ffn[3].weight.data = blk.ffn[3].weight.data.to(torch.bfloat16)
    _freeze(mod, seed=7)

    offs = esmc_plugin._resolve_esmc_slab_layout_offsets(
        d, ff, n_layers=n_layers, n_heads=h,
        attn_ln_has_bias=True, ffn_ln_has_bias=True,
        act_is_gelu=False, no_qk_ln=False, has_proj_bias=False,
    )
    slab = _make_aligned_slab(offs["data_offset"] + n_layers * offs["block_stride_bytes"])
    saved_sd = {k: v.clone() for k, v in mod.state_dict().items()}
    # Populate slab with exact layer bytes matching _resolve_esmc_slab_layout_offsets.
    for i, blk in enumerate(mod.blocks):
        base = offs["data_offset"] + i * offs["block_stride_bytes"]
        for name, t in (
            ("attn_ln_w", blk.attn.layernorm_qkv[0].weight),
            ("attn_ln_b", blk.attn.layernorm_qkv[0].bias),
            ("w_qkv", blk.attn.layernorm_qkv[1].weight),
            ("q_ln_w", blk.attn.q_ln.weight),
            ("k_ln_w", blk.attn.k_ln.weight),
            ("w_o", blk.attn.out_proj.weight),
            ("ffn_ln_w", blk.ffn[0].weight),
            ("ffn_ln_b", blk.ffn[0].bias),
            ("w_12", blk.ffn[1].weight),
            ("w_3", blk.ffn[3].weight),
        ):
            raw_b = t.contiguous().view(torch.uint8).reshape(-1)
            slab.narrow(0, base + offs[name], raw_b.numel()).copy_(raw_b)

    # Env kill switch AFM_ZERO_COPY_SLAB_VIEWS=0 disables binding.
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "0")
    assert esmc_plugin._bind_esmfold2_slab_views(mod, slab, offsets=offs) is False
    monkeypatch.delenv("AFM_ZERO_COPY_SLAB_VIEWS", raising=False)

    # FP8 mode rejected cleanly.
    assert esmc_plugin._bind_esmfold2_slab_views(mod, slab, offsets=offs, fp8_mode=1) is False

    # Binding succeeds and points every BF16 matrix & FP32 norm into slab storage!
    assert esmfold2_plugin._bind_esmfold2_slab_views(mod, slab, offsets=offs) is True
    slab_ptr = int(slab.untyped_storage().data_ptr())
    assert int(mod.blocks[0].attn.layernorm_qkv[1].weight.untyped_storage().data_ptr()) == slab_ptr
    assert int(mod.blocks[1].ffn[3].weight.untyped_storage().data_ptr()) == slab_ptr
    for k, v in mod.state_dict().items():
        assert torch.equal(v, saved_sd[k])

    # load_state_dict() pre-hook rematerializes standalone storage BEFORE copying new weights!
    new_sd = {k: (v + 1.0 if k.endswith(".weight") else v.clone()) for k, v in saved_sd.items()}
    mod.load_state_dict(new_sd)
    assert int(mod.blocks[0].attn.layernorm_qkv[1].weight.untyped_storage().data_ptr()) != slab_ptr
    assert not hasattr(mod, "_afm_esmfold2_slab_backing")
    assert torch.allclose(mod.blocks[0].attn.layernorm_qkv[1].weight.float(), new_sd["blocks.0.attn.layernorm_qkv.1.weight"].float())

    # pair_views binding path for EsmFold2PairUpdateStack-style module.
    pair_mod = _freeze(nn.Module())
    pair_mod.w = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16), requires_grad=False)
    p_slab = _make_aligned_slab(1024)
    raw_pw = pair_mod.w.contiguous().view(torch.uint8).reshape(-1)
    p_slab.narrow(0, 0, raw_pw.numel()).copy_(raw_pw)
    assert esmc_plugin._bind_esmfold2_slab_views(pair_mod, p_slab, pair_views=[(pair_mod.w, 0, (16, 16), torch.bfloat16)]) is True
    assert int(pair_mod.w.untyped_storage().data_ptr()) == int(p_slab.untyped_storage().data_ptr())
    assert esmfold2_plugin._rematerialize_esmfold2_slab_backing(pair_mod) == 1
    assert int(pair_mod.w.untyped_storage().data_ptr()) != int(p_slab.untyped_storage().data_ptr())


class _StrictSWABlock(nn.Module):
    def __init__(
        self,
        c_atom: int = 64,
        h_s: int = 2,
        *,
        use_qkvg: bool = False,
        with_qk_norm: bool = True,
        affine_qk_norm: bool = False,
        one_sided_qk: bool = False,
        mod_alias: str = "adaln_modulation",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        setattr(self, mod_alias, nn.Linear(c_atom, 6 * c_atom, bias=False))
        attn = nn.Module()
        attn.num_heads = h_s
        attn.eps = eps
        if use_qkvg:
            attn.qkvg_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
        else:
            attn.q_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.k_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.v_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.gate_proj = nn.Linear(c_atom, c_atom, bias=False)
        attn.out_proj = nn.Linear(c_atom, c_atom, bias=False)
        if with_qk_norm:
            attn.q_norm = nn.RMSNorm(c_atom // h_s, elementwise_affine=affine_qk_norm)
            if not one_sided_qk:
                attn.k_norm = nn.RMSNorm(c_atom // h_s, elementwise_affine=affine_qk_norm)
        self.attn = attn
        ffn = nn.Module()
        ffn.gate_up_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
        ffn.down_proj = nn.Linear(2 * c_atom, c_atom, bias=False)
        self.ffn = ffn


class _StrictSWAMod(nn.Module):
    def __init__(self, blocks: list[nn.Module], *, half_window: int | None = 64, window_size: Any = None, rope_style: str | None = None) -> None:
        super().__init__()
        if half_window is not None:
            self.half_window = half_window
        if window_size is not None:
            self.window_size = window_size
        if rope_style is not None:
            self.rope_style = rope_style
        self.layers = nn.ModuleList(blocks)

    def forward(self, a: torch.Tensor, mod_6way: torch.Tensor, rc: torch.Tensor, rs: torch.Tensor) -> torch.Tensor:
        return a


def test_w12_strict_swa_detector_and_extraction() -> None:
    # Valid: fused qkvg + adaln6 alias + parameterless q_norm/k_norm RMSNorm.
    ok_qkvg = _freeze(_StrictSWAMod([_StrictSWABlock(64, 2, use_qkvg=True, with_qk_norm=True, mod_alias="adaln6") for _ in range(2)]))
    sp_pipe = esmfold2_plugin.detect_esmfold2_atom_swa_module(ok_qkvg)
    sp_da = da.detect_unified_atom_transformer(ok_qkvg)
    assert sp_pipe is not None and sp_pipe.has_qk_norm is True
    assert sp_da is not None and sp_da.has_qk_norm is True and bool(sp_da.op_flags & int(OpFlag.DIFF_QK_NORM))
    w_pipe = esmfold2_plugin._extract_esmfold2_atom_swa_tensors(ok_qkvg, sp_pipe)
    w_da = da.extract_unified_atom_weights(ok_qkvg, sp_da)
    for k in ("b0.apb.q.w", "b0.apb.g.w", "b0.adaln6.w"):
        assert k in w_pipe and k in w_da
    assert "b0.apb.q_norm.w" not in w_pipe and "b0.apb.k_norm.w" not in w_pipe

    # Valid without QK norm -> DIFF_QK_NORM MUST be False / unset!
    ok_no_qk = _freeze(_StrictSWAMod([_StrictSWABlock(64, 2, with_qk_norm=False, mod_alias="mod") for _ in range(2)]))
    sp_no_qk_pipe = esmfold2_plugin.detect_esmfold2_atom_swa_module(ok_no_qk)
    sp_no_qk_da = da.detect_unified_atom_transformer(ok_no_qk)
    assert sp_no_qk_pipe is not None and sp_no_qk_pipe.has_qk_norm is False
    assert sp_no_qk_da is not None and sp_no_qk_da.has_qk_norm is False and not bool(sp_no_qk_da.op_flags & int(OpFlag.DIFF_QK_NORM))

    # Rejections (both detectors must decline cleanly!):
    bad_cases = [
        _StrictSWAMod([_StrictSWABlock(64, 2)], half_window=32),
        _StrictSWAMod([_StrictSWABlock(64, 2)], half_window=None, window_size=(32, 64)),
        _StrictSWAMod([_StrictSWABlock(66, 2)], half_window=64),  # odd D=33
        _StrictSWAMod([_StrictSWABlock(64, 2, one_sided_qk=True)], half_window=64),
        _StrictSWAMod([_StrictSWABlock(64, 2, with_qk_norm=True, affine_qk_norm=True)], half_window=64),  # learned Q/K norm weights
        _StrictSWAMod([_StrictSWABlock(64, 2), _StrictSWABlock(64, 2, eps=1e-5)], half_window=64),  # eps mismatch
        _StrictSWAMod([_StrictSWABlock(64, 2), _StrictSWABlock(64, 4)], half_window=64),  # head mismatch
        _StrictSWAMod([_StrictSWABlock(64, 2)], half_window=64, rope_style="interleaved"),
    ]
    for bad in bad_cases:
        _freeze(bad)
        assert esmfold2_plugin.detect_esmfold2_atom_swa_module(bad) is None
        assert da.detect_unified_atom_transformer(bad) is None


def test_w12_esmfold2_incremental_patch_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ModA(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _ModB(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    _install_fake_mod(monkeypatch, "esm.models.esmfold2.layers", DiffusionTransformer=_ModA)
    r1 = esmfold2_plugin.patch_esmfold2()
    assert r1.active
    try:
        assert PATCH_MANAGER.get_owner(_ModA, "forward") == "esmfold2"
        # Late import of HF module on second patch_esmfold2() MUST still be hooked (fe3f181)!
        _install_fake_mod(monkeypatch, "transformers.models.esmfold2.modeling_esmfold2", EsmFold2DiffusionTransformer=_ModB)
        r2 = esmfold2_plugin.patch_esmfold2()
        assert r2.active
        assert PATCH_MANAGER.get_owner(_ModB, "forward") == "esmfold2"
    finally:
        esmfold2_plugin.unpatch_esmfold2()
