# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Track W14.5-A fixes:
  1. PairBiasHoistCache InferenceTensor keying, weakref GC eviction, detached
     eviction bucket fix, miss_reasons/source_layout counters.
  2. Boltz-2 / OpenDDE (convert.py) 20-step inference_mode + FP32 channels-first
     single stripped slab (no dead raw-Z slab, no InferenceTensor slab poison,
     no 6x/step param walks) and Protenix enable_efficient_fusion LN-skip check.
  3. HF transformers 5.27.1 EsmFold2DiffusionTransformer list[Tensor] unlock
     with pair_bias_proj present + explicit record_decline on every exit.
  4. HF transformers 5.27.1 EsmFold2AtomLayer SWA adapter matching, parity,
     and explicit declines.
  5. esmc.py host-staged packer hardening (per-module lock, MemAvailable guard,
     mid-restore OOM CPU fallback, reload seen_storage, state_dict() clone).
  6. AFM_NO_BANNER=1 decoupled from AFM_VERBOSE=1 dispatch summary & AFM_STRICT_AUDIT.
"""
from __future__ import annotations

import gc
import importlib
import io
import math
import sys
import threading
import time
import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.core import env as afm_env
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.torch import diffusion_graph as dg
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

afm_convert = importlib.import_module("ariax_formers.torch.convert")


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


class _FakeCudaDevice:
    type = "cuda"
    index = 0

    def __str__(self) -> str:
        return "cuda:0"


# ---------------------------------------------------------------------------
# 1. PairBiasHoistCache: InferenceTensor epoch, weakref GC, detached bucket
# ---------------------------------------------------------------------------


def test_pair_bias_hoist_cache_inference_epoch_weakref_gc_and_counters() -> None:
    cache = dg.PairBiasHoistCache(max_entries=4, max_bytes=1024 * 1024)

    class _Owner:
        pass

    owner = _Owner()
    with torch.inference_mode():
        z_inf = torch.randn(1, 4, 4, 8)
        ex_inf = torch.randn(4, 4)

    # Default remains None for backward compatibility with existing tests.
    assert dg.make_pair_epoch(z_inf) is None
    ep = dg.make_pair_epoch(z_inf, allow_inference=True)
    assert ep is not None and ep[-1] == "inference"
    assert ep[0] == id(z_inf) and ep[1] == int(z_inf.data_ptr())

    calls = {"n": 0}

    def _compute() -> torch.Tensor:
        calls["n"] += 1
        return torch.ones((1, 4, 4, 1), dtype=torch.float32)

    for _ in range(20):
        cache.get_or_compute(
            owner,
            "inf_raw",
            z_inf,
            _compute,
            extra_attn_bias=ex_inf,
            allow_inference=True,
            source_layout=0,
        )
    st = cache.stats()
    assert calls["n"] == 1
    assert st["misses"] == 1
    assert st["hits"] == 19
    assert st["invalidations"] == 0
    assert st["miss_reasons"] == {"cold": 1}
    assert st["source_layout"] == {"0": 20}
    assert st["entries"] == 1

    # Freeing z_inf triggers immediate weakref GC eviction (ABA safety).
    del z_inf
    gc.collect()
    assert cache.stats()["entries"] == 0


def test_pair_bias_hoist_cache_detached_eviction_bucket_8b_budget() -> None:
    cache = dg.PairBiasHoistCache(max_entries=4, max_bytes=8)

    class _Owner:
        pass

    owner = _Owner()
    za = torch.zeros(2, dtype=torch.float32)  # 8 B
    zb = torch.ones(2, dtype=torch.float32)  # 8 B
    calls = {"A": 0, "B": 0}

    va = cache.get_or_compute(
        owner, "A", za, lambda: (calls.__setitem__("A", calls["A"] + 1), za.clone())[1]
    )
    assert va is not None and cache.stats()["entries"] == 1
    vb1 = cache.get_or_compute(
        owner, "B", zb, lambda: (calls.__setitem__("B", calls["B"] + 1), zb.clone())[1]
    )
    assert vb1 is not None and cache.stats()["entries"] == 1
    vb2 = cache.get_or_compute(
        owner, "B", zb, lambda: (calls.__setitem__("B", calls["B"] + 1), zb.clone())[1]
    )
    assert vb2 is vb1
    st = cache.stats()
    assert calls == {"A": 1, "B": 1}
    assert st["hits"] == 1
    assert st["misses"] == 2
    assert st["evictions"] >= 1
    assert st["entries"] == 1
    assert st["miss_reasons"] == {"cold": 2}


# ---------------------------------------------------------------------------
# 2. Boltz-2 / convert.py 20-step inference_mode + single stripped slab
# ---------------------------------------------------------------------------


def _make_fake_diff_module(
    *,
    c_a: int = 128,
    c_s: int = 128,
    c_z: int = 64,
    n_heads: int = 4,
    n_blocks: int = 2,
    with_ln_z: bool = True,
) -> nn.Module:
    from test_w12_polish_plugins_cpu import _FakeDiffTransformer

    mod = _FakeDiffTransformer(c_a=c_a, c_s=c_s, c_z=c_z, n_heads=n_heads, n_blocks=n_blocks)
    if not with_ln_z:
        for blk in mod.layers:
            blk.attention.proj_z = nn.Linear(c_z, n_heads, bias=False)
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod.eval()


def test_boltz2_20step_inference_mode_single_stripped_slab_and_norm_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(17)
    mod = _make_fake_diff_module(c_a=128, c_s=128, c_z=64, n_heads=4, n_blocks=2, with_ln_z=True)
    hoist_cache = dg.PairBiasHoistCache(max_entries=16, max_bytes=64 * 1024 * 1024)
    slab_cache = TorchWeightSlabCache()

    packed_cz: list[int] = []
    proj_pack_calls: list[dict[str, Any]] = []
    precomp_calls: list[dict[str, Any]] = []
    param_walks = {"n": 0}
    orig_params = mod.parameters

    def _spy_params(recurse: bool = True):
        param_walks["n"] += 1
        return orig_params(recurse=recurse)

    orig_pack = torch_ops.pack_pairformer_slab

    def _spy_pack(weights: dict[str, Any], **kw: Any) -> torch.Tensor:
        packed_cz.append(int(kw.get("c_z", -1)))
        return orig_pack(weights, **kw)

    def _spy_proj_pack(w_list: Any, **kw: Any) -> torch.Tensor:
        proj_pack_calls.append(dict(kw))
        # Return a deliberate InferenceTensor to prove _ensure_non_inference_slab cleans it.
        with torch.inference_mode():
            return torch.zeros(64, dtype=torch.uint8)

    def _spy_try_precomp(z: Any, w_slab: Any, ws: Any, **kw: Any) -> Any:
        precomp_calls.append({"shape": tuple(int(d) for d in z.shape), **kw})
        b_sz = 1
        l_dim = int(z.shape[1]) if z.ndim == 4 else int(z.shape[0])
        out = torch.zeros((int(kw["n_blocks"]), int(kw["h_s"]), l_dim, l_dim), dtype=torch.bfloat16)
        return out, torch.empty((0,))

    # Exercise the CUDA hoist branch on CPU by stubbing tensor.is_cuda / device.type?
    # Better: use a small monkeypatch on _resolve_cuda_arch_for_device + a CUDA-flagged helper.
    monkeypatch.setattr(b2_plugin, "_get_pair_bias_hoist_cache", lambda: hoist_cache)
    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: True)
    monkeypatch.setattr(b2_plugin, "_try_diff_precompute_biases", _spy_try_precomp)
    monkeypatch.setattr(b2_plugin, "_resolve_cuda_arch_for_device", lambda _d: 120)
    monkeypatch.setattr(b2_plugin, "_prepare_cuda_bf16_inputs", lambda ts, allow_cast_fp32=True: (True, tuple(t.to(torch.bfloat16) if (allow_cast_fp32 and t.dtype == torch.float32) else t for t in ts), tuple(t.dtype for t in ts), "ok"))
    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", _spy_pack)
    monkeypatch.setattr(torch_ops, "bias_projection_pack_v2", _spy_proj_pack, raising=False)
    orig_empty = torch.empty

    def _cpu_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if isinstance(kwargs.get("device"), _FakeCudaDevice):
            kwargs["device"] = torch.device("cpu")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda a_in, *_args, **_kw: (a_in.clone(), torch.empty((0,))),
    )

    # Verify _get_or_build_diff_bias_proj_slab_v2 never returns an InferenceTensor.
    with torch.inference_mode():
        ps = b2_plugin._get_or_build_diff_bias_proj_slab_v2(
            mod,
            lambda: b2_plugin._extract_diff_transformer_tensors(
                mod, b2_plugin.detect_diffusion_transformer_module(mod)  # type: ignore[arg-type]
            ),
            n_blocks=2,
            c_z=64,
            h_s=4,
            norm_kind=0,
            eps_norm=1e-5,
            device=torch.device("cpu"),
            arch_id=120,
        )
    assert ps is not None
    assert ps[0].is_inference() is False

    # Verify _resolve_diff_pair_norm_kind avoids double-LN when ln_z is absent on CUDA.
    spec_with_ln = b2_plugin.detect_diffusion_transformer_module(mod)
    assert spec_with_ln is not None
    assert b2_plugin._resolve_diff_pair_norm_kind(mod, spec_with_ln, is_cuda=True) == 0
    mod_no_ln = _make_fake_diff_module(c_a=128, c_s=128, c_z=64, n_heads=4, n_blocks=2, with_ln_z=False)
    spec_no_ln = b2_plugin.detect_diffusion_transformer_module(mod_no_ln)
    assert spec_no_ln is not None
    assert b2_plugin._resolve_diff_pair_norm_kind(mod_no_ln, spec_no_ln, is_cuda=True) == 2
    assert b2_plugin._resolve_diff_pair_norm_kind(mod_no_ln, spec_no_ln, is_cuda=False) == 0

    # Verify 20-step inference_mode + persistent FP32 channels-first z under enable_efficient_fusion=True.
    # Trigger the CUDA-hoist fast path cleanly by subclassing a_in via _prepare_cuda_bf16_inputs.
    monkeypatch.setattr(
        b2_plugin,
        "_prepare_cuda_bf16_inputs",
        lambda ts, allow_cast_fp32=True: (
            True,
            tuple((t.to(torch.bfloat16) if (allow_cast_fp32 and t.dtype == torch.float32) else t).as_subclass(_FakeCudaTensor) for t in ts),
            tuple(t.dtype for t in ts),
            "ok",
        ),
    )
    proj_pack_calls.clear()
    precomp_calls.clear()
    packed_cz.clear()
    mod2 = _make_fake_diff_module(c_a=128, c_s=128, c_z=64, n_heads=4, n_blocks=2, with_ln_z=True)
    orig_params2 = mod2.parameters
    param_walks["n"] = 0
    mod2.parameters = lambda recurse=True: (param_walks.__setitem__("n", param_walks["n"] + 1), orig_params2(recurse=recurse))[1]  # type: ignore[method-assign]

    orig_reg: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
    res = b2_plugin.patch_diffusion_transformer_module(
        mod2, plugin_name="boltz2_w145", orig_registry=orig_reg, cache=slab_cache
    )
    assert res.active is True
    try:
        with torch.inference_mode():
            z_cf_fp32 = torch.randn(1, 64, 8, 8, dtype=torch.float32)
            a_t = torch.randn(1, 8, 128, dtype=torch.float32)
            s_t = torch.randn(1, 8, 128, dtype=torch.float32)
            for _ in range(20):
                out = mod2(a_t, s_t, z_cf_fp32, enable_efficient_fusion=True)
                assert out.shape == (1, 8, 128)
        st = hoist_cache.stats()
        assert st["misses"] == 1, st
        assert st["hits"] == 19, st
        assert st["invalidations"] == 0, st
        assert len(precomp_calls) == 1
        assert precomp_calls[0]["shape"] == (1, 8, 8, 64)
        assert precomp_calls[0]["source_layout"] == 0
        assert len(proj_pack_calls) == 1
        # Single stripped slab ONLY (c_z == 0) — ZERO dead raw-Z slab!
        assert packed_cz == [0], packed_cz
        # P0 #6 requires freshly verifying current param/buffer bindings each step (1x/step, not 6x/step = 120 walks).
        assert param_walks["n"] <= 21, param_walks["n"]
    finally:
        b2_plugin.unpatch_instance_method(mod2, "forward", "boltz2_w145")


def test_boltz2_precomp_source_layout1_20step_inference_mode_fp32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hoist_cache = dg.PairBiasHoistCache(max_entries=16, max_bytes=64 * 1024 * 1024)
    monkeypatch.setattr(b2_plugin, "_get_pair_bias_hoist_cache", lambda: hoist_cache)
    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: True)
    pre_calls: list[dict[str, Any]] = []

    def _spy_try(z: Any, *_a: Any, **kw: Any) -> Any:
        pre_calls.append({"dtype": z.dtype, "layout": kw.get("source_layout")})
        nb, hs = int(kw["n_blocks"]), int(kw["h_s"])
        base = z[0] if z.ndim == 4 else z
        l_dim = int(base.shape[0])
        return base.reshape(l_dim, l_dim, nb, hs).permute(2, 3, 0, 1).contiguous(), torch.empty((0,))

    monkeypatch.setattr(b2_plugin, "_try_diff_precompute_biases", _spy_try)
    spec = types.SimpleNamespace(n_blocks=2, h_s=4, eps_norm=1e-5, attn_mask_bias=-1e6)
    mod = nn.Module()

    with torch.inference_mode():
        z_fp32 = torch.randn(1, 6, 6, 8, dtype=torch.float32)
        for _ in range(20):
            out, flags, reason = b2_plugin._normalize_diff_precomputed_bias(
                mod,
                z_fp32,
                spec,
                6,
                orig_z_bias=z_fp32,
                target_dtype=torch.bfloat16,
                allow_fp32_cast=True,
                allow_inference=True,
            )
            assert reason == "ok" and flags == int(OpFlag.SINGLE_PER_BLOCK_BIAS)
            assert out.shape == (2, 4, 6, 6) and out.dtype == torch.bfloat16
    st = hoist_cache.stats()
    assert st["misses"] == 1 and st["hits"] == 19 and st["invalidations"] == 0
    assert st["source_layout"] == {"1": 20}


def test_convert_20step_inference_mode_fp32_single_stripped_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_w13_layer2_unlocks_cpu import _DiffTransformer

    torch.manual_seed(23)
    mod = _DiffTransformer(n_blocks=2, c_a=128, c_s=64, c_z=64, h_s=4, precomp=False).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    hoist_cache = dg.PairBiasHoistCache(max_entries=16, max_bytes=64 * 1024 * 1024)
    slab_cache = TorchWeightSlabCache()

    class _CpuShimCache:
        def get_or_build(self, module: Any, params: Any, **kw: Any) -> Any:
            if isinstance(kw.get("device"), _FakeCudaDevice):
                kw["device"] = torch.device("cpu")
            return slab_cache.get_or_build(module, params, **kw)

        def get(self, module: Any, params: Any, **kw: Any) -> Any:
            if isinstance(kw.get("device"), _FakeCudaDevice):
                kw["device"] = torch.device("cpu")
            return slab_cache.get(module, params, **kw)

        def evict_module(self, module: Any, **kw: Any) -> Any:
            return slab_cache.evict_module(module, **kw)

    packed_cz: list[int] = []
    precomp_calls: list[dict[str, Any]] = []
    proj_packs: list[int] = []
    orig_pack = afm_convert.pack_pairformer_slab

    def _spy_pack(weights: dict[str, Any], **kw: Any) -> torch.Tensor:
        packed_cz.append(int(kw.get("c_z", -1)))
        if isinstance(kw.get("device"), _FakeCudaDevice):
            kw["device"] = torch.device("cpu")
        return orig_pack(weights, **kw)

    def _spy_proj_pack(_w_list: Any, **kw: Any) -> torch.Tensor:
        proj_packs.append(int(kw.get("c_z", -1)))
        with torch.inference_mode():
            return torch.zeros(64, dtype=torch.uint8)

    def _spy_try_pre(z: Any, *_a: Any, **kw: Any) -> Any:
        precomp_calls.append({"shape": tuple(int(d) for d in z.shape), "source_layout": kw.get("source_layout")})
        l_dim = int(z.shape[1]) if z.ndim == 4 else int(z.shape[0])
        return torch.zeros((int(kw["n_blocks"]), int(kw["h_s"]), l_dim, l_dim), dtype=z.dtype), torch.empty((0,))

    monkeypatch.setattr(b2_plugin, "_get_pair_bias_hoist_cache", lambda: hoist_cache)
    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: True)
    monkeypatch.setattr(b2_plugin, "_try_diff_precompute_biases", _spy_try_pre)
    monkeypatch.setattr(torch_ops, "bias_projection_pack_v2", _spy_proj_pack, raising=False)
    monkeypatch.setattr(afm_convert, "pack_pairformer_slab", _spy_pack)
    monkeypatch.setattr(afm_convert, "_detect_arch_id_for_device", lambda _d: 120)
    monkeypatch.setattr(afm_convert, "_get_non_inference_workspace", lambda _d: torch.empty((0,)))
    monkeypatch.setattr(afm_convert, "_is_capturing_on_tensor", lambda _t: False)
    orig_empty = torch.empty

    def _cpu_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if isinstance(kwargs.get("device"), _FakeCudaDevice):
            kwargs["device"] = torch.device("cpu")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda a_in, *_args, **_kw: (a_in.clone(), torch.empty((0,))),
    )

    rep = afm_convert.convert(mod, verify=False, cache=slab_cache)
    assert rep.total_converted == 1
    try:
        state = afm_convert._CONVERT_STATE.get(mod)
        assert state is not None
        assert not bool(int(state.slab_op_flags) & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
        state.cache = _CpuShimCache()  # type: ignore[assignment]

        class _FakeCudaWrap:
            def __init__(self, t: torch.Tensor) -> None:
                self._t = t
                self.device = _FakeCudaDevice()
                self.shape = t.shape
                self.ndim = t.ndim
                self.dtype = t.dtype

            def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:
                kwargs.pop("device", None)
                return self._t.to(*args, **kwargs)

        with torch.inference_mode():
            z_cf_fp32 = torch.randn(1, 64, 8, 8, dtype=torch.float32)
            a_t = torch.randn(1, 8, 128, dtype=torch.float32)
            s_t = torch.randn(1, 8, 64, dtype=torch.float32)
            packed_cz.clear()
            proj_packs.clear()
            precomp_calls.clear()
            for _ in range(20):
                out, _ = afm_convert._run_native_dispatch(
                    state,
                    "diffusion",
                    {
                        "a": _FakeCudaWrap(a_t),
                        "s_cond": s_t,
                        "z_bias": z_cf_fp32,
                        "_enable_efficient_fusion": True,
                    },
                    save_for_bwd=False,
                )
                assert out.shape == (1, 8, 128)
        st = hoist_cache.stats()
        assert st["misses"] == 1, st
        assert st["hits"] == 19, st
        assert st["invalidations"] == 0, st
        assert len(precomp_calls) == 1
        assert precomp_calls[0]["shape"] == (1, 8, 8, 64)
        assert precomp_calls[0]["source_layout"] == 0
        assert len(proj_packs) == 1
        assert packed_cz == [0], packed_cz  # Single stripped slab ONLY!
    finally:
        afm_convert.unconvert(mod)


# ---------------------------------------------------------------------------
# 3. HF transformers 5.27.1 EsmFold2DiffusionTransformer unlock + no silent declines
# ---------------------------------------------------------------------------


class _HfEf2AdaLN(nn.Module):
    def __init__(self, c_s: int, c_s_cond: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.layernorm_s = nn.LayerNorm(c_s_cond, eps=eps, bias=False)
        self.gamma = nn.Linear(c_s_cond, c_s, bias=True)
        self.beta = nn.Linear(c_s_cond, c_s, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_n = F.layer_norm(a, (a.shape[-1],), None, None, self.layernorm_s.eps)
        s_n = self.layernorm_s(s)
        return a_n * torch.sigmoid(self.gamma(s_n)) + self.beta(s_n)


class _HfEf2DiffAttn(nn.Module):
    def __init__(self, c_s: int, h_s: int) -> None:
        super().__init__()
        self.num_heads = h_s
        self.head_dim = c_s // h_s
        self.q_proj = nn.Linear(c_s, c_s, bias=True)
        self.k_proj = nn.Linear(c_s, c_s, bias=False)
        self.v_proj = nn.Linear(c_s, c_s, bias=False)
        self.gate_proj = nn.Linear(c_s, c_s, bias=False)
        self.o_proj = nn.Linear(c_s, c_s, bias=False)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        q = self.q_proj(x).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        g = torch.sigmoid(self.gate_proj(x))
        b_use = bias.unsqueeze(0) if bias.ndim == 3 else bias
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5) + b_use
        out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(b, l, -1)
        return self.o_proj(out * g)


class _HfEf2DiffMLP(nn.Module):
    def __init__(self, c_s: int, tf: int = 2) -> None:
        super().__init__()
        h = c_s * tf
        self.gate_up_proj = nn.Linear(c_s, 2 * h, bias=False)
        self.down_proj = nn.Linear(h, c_s, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(a) * b)


class _HfEf2DiffLayer(nn.Module):
    def __init__(self, c_s: int, c_s_cond: int, c_z: int, h_s: int, tf: int = 2) -> None:
        super().__init__()
        # Real HF 5.27.1 EsmFold2DiffusionTransformer retains pair_bias_proj on blocks!
        self.pair_norm = nn.LayerNorm(c_z, bias=False)
        self.pair_bias_proj = nn.Linear(c_z, h_s, bias=False)
        self.input_layernorm = _HfEf2AdaLN(c_s, c_s_cond)
        self.self_attn = _HfEf2DiffAttn(c_s, h_s)
        self.attn_gate = nn.Linear(c_s_cond, c_s, bias=True)
        self.post_attention_layernorm = _HfEf2AdaLN(c_s, c_s_cond)
        self.mlp = _HfEf2DiffMLP(c_s, tf=tf)
        self.mlp_gate = nn.Linear(c_s_cond, c_s, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        a = a + self.self_attn(self.input_layernorm(a, s), bias) * torch.sigmoid(self.attn_gate(s))
        a = a + self.mlp(self.post_attention_layernorm(a, s)) * torch.sigmoid(self.mlp_gate(s))
        return a


class _HfEf2DiffusionTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2, c_s: int = 128, c_s_cond: int = 64, c_z: int = 32, h_s: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_HfEf2DiffLayer(c_s, c_s_cond, c_z, h_s) for _ in range(n_blocks)])

    def forward(
        self,
        token_hidden_states: torch.Tensor,
        single_states: torch.Tensor,
        attention_biases: list[torch.Tensor],
    ) -> torch.Tensor:
        x = token_hidden_states
        for blk, b in zip(self.layers, attention_biases):
            x = blk(x, single_states, b)
        return x


def test_hf_esmfold2_diff_transformer_unlock_and_no_silent_declines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(31)
    mod = _HfEf2DiffusionTransformer(n_blocks=2, c_s=128, c_s_cond=64, c_z=32, h_s=4).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    spec = ef2_plugin.detect_esmfold2_diff_module(mod)
    assert spec is not None and spec.dialect == "hf"
    assert spec.precomputed_bias is False  # pair_bias_proj IS present!

    hoist_cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    packed_cz: list[int] = []
    orig_pack = torch_ops.pack_pairformer_slab

    def _spy_pack(weights: dict[str, Any], **kw: Any) -> torch.Tensor:
        packed_cz.append(int(kw.get("c_z", -1)))
        assert not any(k.endswith(".apb.z.w") for k in weights), "raw pair_bias_proj must be stripped!"
        return orig_pack(weights, **kw)

    monkeypatch.setattr(ef2_plugin, "_get_pair_bias_hoist_cache", lambda: hoist_cache)
    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", _spy_pack)

    a = torch.randn(1, 6, 128) * 0.1
    s = torch.randn(1, 6, 64) * 0.1
    biases = [torch.randn(1, 4, 6, 6) * 0.1 for _ in range(2)]
    with torch.inference_mode():
        ref = mod(a, s, biases)

    afm_contract.reset_dispatch_stats()
    with torch.inference_mode():
        for _ in range(5):
            handled, out = ef2_plugin._dispatch_esmfold2_diff_call(
                mod, _HfEf2DiffusionTransformer.forward, (a, s, biases), {}, plugin_name="ef2_test"
            )
            assert handled is True
            assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
    assert packed_cz == [0]  # Single stripped c_z=0 slab!
    hc_st = hoist_cache.stats()
    assert hc_st["misses"] == 1 and hc_st["hits"] == 4 and hc_st["invalidations"] == 0
    st = afm_contract.get_dispatch_stats()["by_plugin"]["ef2_test"]
    assert st["total_dispatches"] == 5 and st["total_declines"] == 0

    # Verify ALL previously silent exits emit explicit record_decline!
    afm_contract.reset_dispatch_stats()
    # 1. non-matching spec
    ef2_plugin._dispatch_esmfold2_diff_call(nn.Linear(4, 4), nn.Linear.forward, (torch.randn(1, 4),), {}, plugin_name="ef2_decl", _invoke_fallback=False)
    # 2. disabled_by_env
    monkeypatch.setenv("AFM_DISABLE", "1")
    ef2_plugin._dispatch_esmfold2_diff_call(mod, _HfEf2DiffusionTransformer.forward, (a, s, biases), {}, plugin_name="ef2_decl", _invoke_fallback=False)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    # 3. non_tensor_inputs
    ef2_plugin._dispatch_esmfold2_diff_call(mod, _HfEf2DiffusionTransformer.forward, ("bad", s, biases), {}, plugin_name="ef2_decl", _invoke_fallback=False)
    # 4. unsupported_z_bias_type
    ef2_plugin._dispatch_esmfold2_diff_call(mod, _HfEf2DiffusionTransformer.forward, (a, s, "bad"), {}, plugin_name="ef2_decl", _invoke_fallback=False)
    # 5. bias_head_count_mismatch
    ef2_plugin._dispatch_esmfold2_diff_call(mod, _HfEf2DiffusionTransformer.forward, (a, s, [torch.randn(1, 2, 6, 6), torch.randn(1, 2, 6, 6)]), {}, plugin_name="ef2_decl", _invoke_fallback=False)
    # 6. autograd_active
    a_rg = a.detach().clone().requires_grad_(True)
    ef2_plugin._dispatch_esmfold2_diff_call(mod, _HfEf2DiffusionTransformer.forward, (a_rg, s, biases), {}, plugin_name="ef2_decl", _invoke_fallback=False)
    ds = afm_contract.get_dispatch_stats()["by_plugin"]["ef2_decl"]
    assert ds["total_declines"] == 6, ds
    reasons = ds["declines"]
    assert reasons.get("diff_transformer:spec_not_matched") == 1
    assert reasons.get("diff_transformer:disabled_by_env") == 1
    assert reasons.get("diff_transformer:non_tensor_inputs") == 1
    assert reasons.get("diff_transformer:unsupported_z_bias_type") == 1
    assert reasons.get("diff_transformer:bias_head_count_mismatch") == 1
    assert reasons.get("diff_transformer:autograd_active") == 1


# ---------------------------------------------------------------------------
# 4. HF transformers 5.27.1 EsmFold2AtomLayer SWA adapter
# ---------------------------------------------------------------------------


class _ParamlessRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)


class _HfEf2AtomAttention(nn.Module):
    def __init__(self, c_atom: int, h_s: int) -> None:
        super().__init__()
        self.head_dim = c_atom // h_s
        self.q_proj = nn.Linear(c_atom, c_atom, bias=False)
        self.k_proj = nn.Linear(c_atom, c_atom, bias=False)
        self.v_proj = nn.Linear(c_atom, c_atom, bias=False)
        self.o_proj = nn.Linear(c_atom, c_atom, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, None]:
        b, n, c = hidden_states.shape
        d = self.head_dim
        h = c // d
        cos, sin = position_embeddings
        q = self.q_proj(hidden_states).view(b, n, h, d)
        k = self.k_proj(hidden_states).view(b, n, h, d)
        v = self.v_proj(hidden_states).view(b, n, h, d)
        q = torch_ops._apply_rope_ref(q.float(), cos.float(), sin.float())
        k = torch_ops._apply_rope_ref(k.float(), cos.float(), sin.float())
        scores = torch.einsum("bihd,bjhd->bhij", q, k) * (d ** -0.5)
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                scores = scores.masked_fill((attention_mask == 0)[:, None, None, :], float("-inf"))
            elif attention_mask.ndim == 4:
                scores = scores.masked_fill(~attention_mask.bool(), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, 0.0)
        out = torch.einsum("bhij,bjhd->bihd", probs, v.float()).reshape(b, n, c)
        return self.o_proj(out.to(hidden_states.dtype)), None


class _HfEf2AtomLayer(nn.Module):
    def __init__(self, c_atom: int = 64, h_s: int = 4, tf: int = 2) -> None:
        super().__init__()
        self.atom_config = types.SimpleNamespace(
            sliding_window=128,
            num_attention_heads=h_s,
            head_dim=c_atom // h_s,
            rms_norm_eps=1e-6,
        )
        self.input_layernorm = _ParamlessRMSNorm(eps=1e-6)
        self.post_attention_layernorm = _ParamlessRMSNorm(eps=1e-6)
        self.adaln_linear = nn.Linear(32, 6 * c_atom, bias=True)
        self.self_attn = _HfEf2AtomAttention(c_atom, h_s)
        mlp = nn.Module()
        mlp.gate_up_proj = nn.Linear(c_atom, 2 * tf * c_atom, bias=False)
        mlp.down_proj = nn.Linear(tf * c_atom, c_atom, bias=False)
        self.mlp = mlp

    def forward(
        self,
        hidden_states: torch.Tensor,
        atom_conditioning: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.adaln_linear(F.silu(atom_conditioning)).chunk(6, dim=-1)
        h = self.input_layernorm(hidden_states) * (1.0 + scale_a) + shift_a
        attn_out, _ = self.self_attn(h.to(hidden_states.dtype), attention_mask, position_embeddings)
        x = hidden_states + gate_a * attn_out
        hf = self.post_attention_layernorm(x) * (1.0 + scale_f) + shift_f
        a, b = self.mlp.gate_up_proj(hf.to(hidden_states.dtype)).chunk(2, dim=-1)
        return x + gate_f * self.mlp.down_proj(F.silu(a) * b)


class _HfEf2AtomEncoder(nn.Module):
    def __init__(self, c_atom: int = 64, h_s: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_HfEf2AtomLayer(c_atom, h_s), _HfEf2AtomLayer(c_atom, h_s)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        atom_conditioning: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        atom_mask: torch.Tensor,
        atom_to_token: torch.Tensor,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (atom_mask, atom_to_token, num_tokens)
        for layer in self.layers:
            hidden_states = layer(hidden_states, atom_conditioning, attention_mask, position_embeddings)
        return hidden_states, hidden_states


def test_hf_esmfold2_atom_layer_swa_matching_parity_and_declines() -> None:
    torch.manual_seed(41)
    _HfEf2AtomLayer.__module__ = "transformers.models.esmfold2.modeling_esmfold2"
    enc = _HfEf2AtomEncoder(c_atom=64, h_s=4).eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    # Outer EsmFold2AtomEncoder must NOT be replaced directly (preserves atom_to_token scatter/gather).
    assert ef2_plugin.detect_esmfold2_atom_swa_module(enc) is None
    # Child EsmFold2AtomLayer IS detected cleanly via atom_config + adaln_linear + head_dim!
    layer = enc.layers[0]
    spec = ef2_plugin.detect_esmfold2_atom_swa_module(layer)
    assert spec is not None
    assert spec.dialect == "hf" and spec.n_blocks == 1 and spec.half_window == 64
    assert spec.c_atom == 64 and spec.h_s == 4 and spec.d_s == 16

    n = 16
    x = torch.randn(1, n, 64) * 0.1
    cond = torch.randn(1, n, 32) * 0.1
    cos = torch.cos(torch.randn(1, n, 8))
    sin = torch.sin(torch.randn(1, n, 8))
    mask2d = torch.ones(1, n, dtype=torch.uint8)
    mask2d[0, -2:] = 0
    idx = torch.arange(n)
    band = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= 64
    mask4d_swa = (band.unsqueeze(0) & mask2d.bool().unsqueeze(1)).unsqueeze(1)

    with torch.no_grad():
        ref_2d = layer(x, cond, mask2d, (cos, sin))
        ref_4d = layer(x, cond, mask4d_swa, (cos, sin))

    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        h2, out_2d = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            layer, _HfEf2AtomLayer.forward, (x, cond, mask2d, (cos, sin)), {}, plugin_name="ef2_swa"
        )
        h4, out_4d = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            layer, _HfEf2AtomLayer.forward, (x, cond, mask4d_swa, (cos, sin)), {}, plugin_name="ef2_swa"
        )
    assert h2 is True and h4 is True
    assert torch.allclose(out_2d, ref_2d, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_4d, ref_4d, atol=1e-4, rtol=1e-4)

    # Non-SWA 4D mask declines explicitly.
    bad_mask4d = mask4d_swa.clone()
    bad_mask4d[0, 0, 0, 5] = False
    h_bad, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
        layer, _HfEf2AtomLayer.forward, (x, cond, bad_mask4d, (cos, sin)), {}, plugin_name="ef2_swa"
    )
    assert h_bad is False
    # Invalid position_embeddings declines explicitly.
    h_pe, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
        layer, _HfEf2AtomLayer.forward, (x, cond, mask2d, (cos,)), {}, plugin_name="ef2_swa", _invoke_fallback=False
    )
    assert h_pe is False
    ds = afm_contract.get_dispatch_stats()["by_plugin"]["ef2_swa"]
    assert ds["declines"].get("atom_swa_transformer_fwd:non_swa_attention_mask") == 1
    assert ds["declines"].get("atom_swa_transformer_fwd:invalid_position_embeddings") == 1

    # _lazy_patch_child_swa_modules patches both child EsmFold2AtomLayer instances.
    assert ef2_plugin._lazy_patch_child_swa_modules(enc, plugin_name="ef2_swa") == 2


# ---------------------------------------------------------------------------
# 5. esmc.py host-staged packer hardening
# ---------------------------------------------------------------------------


def _make_esmc_fixture(n_layers: int = 2, d: int = 64, ff: int = 64, n_heads: int = 2):
    from test_w135_finisher_cpu import _FakeBf16NormHfEsmc

    mod = _FakeBf16NormHfEsmc(n_layers=n_layers, d=d, ff=ff, n_heads=n_heads).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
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

    def _pack_layer(ld: dict[str, torch.Tensor], dst: torch.Tensor, idx: int) -> None:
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

    return mod, spec, offs, need_bytes, _pack_layer


def test_esmc_hardening_mem_guard_mid_restore_oom_reload_state_dict_and_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(53)
    mod, spec, offs, need_bytes, _pack_layer = _make_esmc_fixture()
    orig_q = [blk.self_attn.q_proj.weight.detach().clone() for blk in mod.layers]

    # 1. MemAvailable guard refuses staging BEFORE touching any parameter.
    monkeypatch.setattr(esmc_plugin, "_available_host_memory_bytes", lambda: need_bytes)
    with pytest.raises(RuntimeError, match="insufficient_host_ram"):
        esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
            alloc_slab_fn=lambda n, _d: esmc_plugin._alloc_aligned_host_u8(n),
            pack_layer_fn=_pack_layer,
        )
    for i, blk in enumerate(mod.layers):
        assert torch.equal(blk.self_attn.q_proj.weight, orig_q[i])

    # Allow staging cleanly for remaining checks.
    monkeypatch.setattr(esmc_plugin, "_available_host_memory_bytes", lambda: need_bytes * 10)

    # 2. Mid-restore OOM falls back to restoring ALL params cleanly on CPU (no 0-element empties!).
    orig_to = torch.Tensor.to
    restore_calls = {"n": 0}

    def _oom_on_second_restore(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self.dtype == torch.bfloat16 and kwargs.get("device") == torch.device("cpu") and kwargs.get("dtype") == torch.bfloat16:
            restore_calls["n"] += 1
            if restore_calls["n"] == 3:
                raise RuntimeError("CUDA out of memory during restore")
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _oom_on_second_restore)
    with pytest.raises(RuntimeError, match="simulated_pack_oom"):
        esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
            alloc_slab_fn=lambda _n, _d: (_ for _ in ()).throw(RuntimeError("simulated_pack_oom")),
            pack_layer_fn=_pack_layer,
        )
    monkeypatch.setattr(torch.Tensor, "to", orig_to)
    for i, blk in enumerate(mod.layers):
        assert blk.self_attn.q_proj.weight.numel() == orig_q[i].numel()
        assert blk.self_attn.q_proj.weight.device.type == "cpu"
        assert torch.equal(blk.self_attn.q_proj.weight, orig_q[i])

    # 3. Successful host-staged pack + _afm_esmc_slab_backing tag + state_dict() independent storage!
    slab1 = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
        alloc_slab_fn=lambda n, _d: esmc_plugin._alloc_aligned_host_u8(n),
        pack_layer_fn=_pack_layer,
    )
    slab1_ptr = int(slab1.untyped_storage().data_ptr())
    assert hasattr(mod, "_afm_esmc_slab_backing")
    assert int(mod.layers[0].self_attn.q_proj.weight.untyped_storage().data_ptr()) == slab1_ptr

    sd = mod.state_dict()
    sd_ptrs = set()
    for name, val in sd.items():
        if "layers." in name and isinstance(val, torch.Tensor) and val.dtype == torch.bfloat16 and "layernorm" not in name and "norm" not in name:
            p_ptr = int(val.untyped_storage().data_ptr())
            assert p_ptr != slab1_ptr, f"{name} still aliases active slab!"
            assert p_ptr not in sd_ptrs, f"{name} shares storage with another state_dict tensor!"
            sd_ptrs.add(p_ptr)

    # 4. Second pack / reload succeeds cleanly with active _afm_esmc_slab_backing (seen_storage fix!).
    plan2 = esmc_plugin._collect_hf_esmc_host_stage_plan(
        mod, spec, offs, expected_device=torch.device("cpu"), allow_bf16_norms=True
    )
    assert plan2 is not None
    slab2 = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod, spec, torch.device("cpu"), offs=offs, slab_bytes=need_bytes,
        alloc_slab_fn=lambda n, _d: esmc_plugin._alloc_aligned_host_u8(n),
        pack_layer_fn=_pack_layer,
    )
    slab2_ptr = int(slab2.untyped_storage().data_ptr())
    for i, blk in enumerate(mod.layers):
        assert int(blk.self_attn.q_proj.weight.untyped_storage().data_ptr()) == slab2_ptr
        assert torch.equal(blk.self_attn.q_proj.weight, orig_q[i])

    # 5. Per-module pack lock serializes concurrent first-use calls cleanly.
    lk = esmc_plugin._get_module_pack_lock(mod)
    assert lk is esmc_plugin._get_module_pack_lock(mod)
    active = {"cnt": 0, "max_cnt": 0}
    guard = threading.Lock()

    def _worker() -> None:
        with esmc_plugin._get_module_pack_lock(mod):
            with guard:
                active["cnt"] += 1
                active["max_cnt"] = max(active["max_cnt"], active["cnt"])
            time.sleep(0.02)
            with guard:
                active["cnt"] -= 1

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert active["max_cnt"] == 1


# ---------------------------------------------------------------------------
# 6. AFM_NO_BANNER=1 decoupled from AFM_VERBOSE=1 summary + AFM_STRICT_AUDIT
# ---------------------------------------------------------------------------


def test_no_banner_decoupled_from_verbose_summary_and_strict_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AFM_NO_BANNER", "1")
    monkeypatch.setenv("AFM_VERBOSE", "1")
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_QUIET", raising=False)
    monkeypatch.delenv("AFM_BANNER", raising=False)

    assert afm_env.no_banner_enabled() is True
    assert afm_env.verbose_summary_enabled() is True
    assert afm_backends.startup_banner_enabled() is False

    afm_contract.reset_dispatch_stats()
    afm_contract.record_dispatch("test_plugin", "diff_transformer_fwd", "cpu")
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stderr", buf)
    afm_hook._emit_verbose_dispatch_summary()
    out = buf.getvalue()
    assert "[ariax-formers] Dispatch summary: 1 dispatched, 0 declined" in out
    assert "test_plugin=1/0" in out

    monkeypatch.delenv("AFM_STRICT_AUDIT", raising=False)
    assert afm_env.strict_audit_enabled() is False
    monkeypatch.setenv("AFM_STRICT_AUDIT", "1")
    assert afm_env.strict_audit_enabled() is True
