# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU-only Tier-1 ``torch.convert()`` tests for Biohub ESMFold2 ``DiffusionTransformer``."""
from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.metal import _mps_dispatch
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.torch import OpFlag
from ariax_formers.torch import ops as afm_ops

conv_mod = importlib.import_module("ariax_formers.torch.convert")


_FAKE_DEVS = {
    "mps": SimpleNamespace(type="mps", index=0),
    "cuda": SimpleNamespace(type="cuda", index=0),
    "cpu": SimpleNamespace(type="cpu", index=0),
}


class _FakeDevTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting a custom ``device.type`` (no GPU)."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, dev_type: str = "cuda") -> "_FakeDevTensor":
        obj = data.as_subclass(cls)
        obj._fake_dev_type = dev_type
        return obj

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FAKE_DEVS[getattr(self, "_fake_dev_type", "cuda")]

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return getattr(self, "_fake_dev_type", "cuda") == "cuda"

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        res = super().__torch_function__(func, types, args, kwargs or {})
        dev_type = None
        for a in args:
            if isinstance(a, _FakeDevTensor):
                dev_type = getattr(a, "_fake_dev_type", None)
                break
        if dev_type is not None:
            if isinstance(res, _FakeDevTensor):
                res._fake_dev_type = dev_type
            elif isinstance(res, tuple):
                for item in res:
                    if isinstance(item, _FakeDevTensor):
                        item._fake_dev_type = dev_type
        return res

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        dev_type = getattr(self, "_fake_dev_type", "cuda")
        dev = kwargs.get("device")
        if dev is not None and getattr(dev, "type", None) == dev_type:
            kw = dict(kwargs)
            kw.pop("device", None)
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeDevTensor(out, dev_type=dev_type)
        return super().to(*args, **kwargs)


class _AdaptiveLayerNorm(nn.Module):
    """Mirror of ``EvolutionaryScale/transformers@ef32577`` ``AdaptiveLayerNorm``."""

    def __init__(self, d_model: int, d_cond: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond
        self.eps = eps
        self.s_scale = nn.Parameter(torch.ones(d_cond))
        self.s_gate = nn.Linear(d_cond, d_model, bias=True)
        self.s_shift = nn.Linear(d_cond, d_model, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_norm = F.layer_norm(a, (self.d_model,), None, None, self.eps)
        s_norm = F.layer_norm(s, (self.d_cond,), self.s_scale, None, self.eps)
        return torch.sigmoid(self.s_gate(s_norm)) * a_norm + self.s_shift(s_norm)


class _AttentionPairBias(nn.Module):
    """Mirror of ``EvolutionaryScale/transformers@ef32577`` ``AttentionPairBias``."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        d_cond: int,
        *,
        pair_norm_bias: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        self.adaln = _AdaptiveLayerNorm(d_model, d_cond, eps=eps)
        self.out_gate = nn.Linear(d_cond, d_model, bias=True)
        nn.init.zeros_(self.out_gate.weight)
        nn.init.constant_(self.out_gate.bias, -2.0)

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.pair_norm = nn.LayerNorm(d_pair, elementwise_affine=True, bias=pair_norm_bias, eps=eps)
        self.pair_bias_proj = nn.Linear(d_pair, num_heads, bias=False)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor | None,
        z: torch.Tensor,
        beta: torch.Tensor | float = 0.0,
        attention_mask: torch.Tensor | None = None,
        num_diffusion_samples: int = 1,
    ) -> torch.Tensor:
        del beta
        bsz, n_queries, d_model = a.shape
        x = self.adaln(a, s) if s is not None else F.layer_norm(a, (d_model,), None, None, 1e-5)
        q = self.q_proj(x).view(bsz, n_queries, self.num_heads, self.head_dim)
        k, v = self.kv_proj(x).chunk(2, dim=-1)
        k = k.view(bsz, n_queries, self.num_heads, self.head_dim)
        v = v.view(bsz, n_queries, self.num_heads, self.head_dim)
        if z.ndim == 4 and z.shape[0] != bsz and num_diffusion_samples > 1:
            z = z.repeat_interleave(num_diffusion_samples, dim=0)
        if attention_mask is not None and attention_mask.shape[0] != bsz and num_diffusion_samples > 1:
            attention_mask = attention_mask.repeat_interleave(num_diffusion_samples, dim=0)
        g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)
        logits = torch.einsum("...ihd,...jhd->...ijh", q, k) * self.scale
        pair_bias = self.pair_bias_proj(self.pair_norm(z))
        logits = logits + pair_bias.to(dtype=logits.dtype)
        if attention_mask is not None:
            min_val = torch.finfo(logits.dtype).min
            mask_bias = torch.where(attention_mask.bool()[:, None, :, None], 0.0, min_val)
            logits = logits + mask_bias.to(dtype=logits.dtype)
        attn = torch.softmax(logits, dim=-2).to(dtype=v.dtype)
        ctx = g * torch.einsum("...ijh,...jhd->...ihd", attn, v)
        out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))
        if s is not None:
            out = torch.sigmoid(self.out_gate(s)) * out
        return out


class _ConditionedTransitionBlock(nn.Module):
    """Mirror of ``EvolutionaryScale/transformers@ef32577`` ``ConditionedTransitionBlock``."""

    def __init__(self, d_model: int, d_cond: int, transition_multiplier: int = 2, eps: float = 1e-5) -> None:
        super().__init__()
        hidden = transition_multiplier * d_model
        self.adaln = _AdaptiveLayerNorm(d_model, d_cond, eps=eps)
        self.output_gate = nn.Linear(d_cond, d_model, bias=True)
        nn.init.zeros_(self.output_gate.weight)
        nn.init.constant_(self.output_gate.bias, -2.0)
        self.lin_swish = nn.Linear(d_model, 2 * hidden, bias=False)
        self.lin_out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        x = self.adaln(a, s) if s is not None else F.layer_norm(a, (a.shape[-1],), None, None, 1e-5)
        u, v = self.lin_swish(x).chunk(2, dim=-1)
        out = self.lin_out(F.silu(u) * v)
        if s is not None:
            out = torch.sigmoid(self.output_gate(s)) * out
        return out


class _BiohubDiffusionTransformer(nn.Module):
    """Faithful pure-PyTorch Biohub ESMFold2 ``DiffusionTransformer`` fixture."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        d_pair: int = 64,
        num_heads: int = 4,
        num_blocks: int = 2,
        d_cond: int = 96,
        transition_multiplier: int = 2,
        pair_norm_bias: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.attn_blocks = nn.ModuleList(
            [
                _AttentionPairBias(
                    d_model=d_model,
                    d_pair=d_pair,
                    num_heads=num_heads,
                    d_cond=d_cond,
                    pair_norm_bias=pair_norm_bias,
                    eps=eps,
                )
                for _ in range(num_blocks)
            ]
        )
        self.transition_blocks = nn.ModuleList(
            [
                _ConditionedTransitionBlock(
                    d_model=d_model,
                    d_cond=d_cond,
                    transition_multiplier=transition_multiplier,
                    eps=eps,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor | None,
        z: torch.Tensor,
        beta: torch.Tensor | float = 0.0,
        attention_mask: torch.Tensor | None = None,
        num_diffusion_samples: int = 1,
        return_intermediates: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        intermediates: list[torch.Tensor] = []
        x = a
        for attn, transition in zip(self.attn_blocks, self.transition_blocks):
            x = x + attn(
                x,
                s,
                z,
                beta=beta,
                attention_mask=attention_mask,
                num_diffusion_samples=num_diffusion_samples,
            )
            x = x + transition(x, s)
            if return_intermediates:
                intermediates.append(x)
        return x, intermediates


def _make_dit(
    *,
    pair_norm_bias: bool = True,
    fill_bias: float = 0.375,
    dtype: torch.dtype = torch.float32,
) -> _BiohubDiffusionTransformer:
    torch.manual_seed(0)
    dit = _BiohubDiffusionTransformer(
        d_model=128,
        d_pair=64,
        num_heads=4,
        num_blocks=2,
        d_cond=96,
        transition_multiplier=2,
        pair_norm_bias=pair_norm_bias,
        eps=1e-5,
    )
    if pair_norm_bias:
        for i, blk in enumerate(dit.attn_blocks):
            blk.pair_norm.bias.data.fill_(fill_bias + 0.1 * i)
    return dit.to(dtype=dtype).eval().requires_grad_(False)


def _patch_fake_cuda_precomp_v2(
    monkeypatch: pytest.MonkeyPatch,
    *,
    proj_slab: torch.Tensor | None = None,
    proj_flags: int = 3,
    hoist_bias: torch.Tensor | None = None,
    stripped_slab: torch.Tensor | None = None,
    seen_calls: list[dict[str, Any]] | None = None,
    ref_fn: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fake_proj_slab = torch.zeros(4, dtype=torch.uint8) if proj_slab is None else proj_slab
    fake_bias = torch.zeros(2, 4, 5, 5, dtype=torch.bfloat16) if hoist_bias is None else hoist_bias
    fake_stripped_slab = torch.zeros(4, dtype=torch.uint8) if stripped_slab is None else stripped_slab
    calls = seen_calls if seen_calls is not None else []
    hits = {"n": 0}

    monkeypatch.setattr(conv_mod, "_detect_arch_id_for_device", lambda _dev: 90)
    monkeypatch.setattr(conv_mod, "_cuda_ext_available", lambda: True)
    monkeypatch.setattr(conv_mod, "get_native_pf_hit_counts", lambda: {"diff": hits["n"]})
    monkeypatch.setattr(conv_mod, "_get_non_inference_workspace", lambda _dev: torch.zeros(1, dtype=torch.uint8))
    monkeypatch.setattr(b2_plugin, "_has_diff_precompute_op", lambda: True)
    monkeypatch.setattr(
        b2_plugin,
        "_get_or_build_diff_bias_proj_slab_v2",
        lambda *_a, **_kw: None if proj_slab is None and proj_flags < 0 else (fake_proj_slab, proj_flags),
    )
    monkeypatch.setattr(
        b2_plugin,
        "_try_diff_precompute_biases",
        lambda *_a, **_kw: (fake_bias,),
    )
    monkeypatch.setattr(
        b2_plugin,
        "_get_or_build_stripped_diff_precomp_slab",
        lambda *_a, **_kw: None if stripped_slab is None and proj_flags == -2 else SimpleNamespace(slab=fake_stripped_slab),
    )
    monkeypatch.setattr(
        b2_plugin,
        "_hoist_cache_get_or_compute",
        lambda _cache, _inst, _key, _z, compute_fn, **_kw: compute_fn(),
    )
    monkeypatch.setattr(
        afm_ops,
        "pack_pairformer_slab",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must use stripped precomp slab")),
    )

    def _fake_diff_fwd(a_arg, s_arg, z_arg, mask_arg, slab_arg, _ws, _mk, flags_arg, *_rest):
        hits["n"] += 1
        calls.append(
            {
                "a_shape": tuple(a_arg.shape),
                "s_shape": tuple(s_arg.shape),
                "z": z_arg,
                "mask": mask_arg,
                "slab": slab_arg,
                "flags": int(flags_arg),
            }
        )
        if ref_fn is not None:
            ref_t = ref_fn(a_arg, s_arg)
            return _FakeDevTensor(ref_t.to(dtype=a_arg.dtype), dev_type="cuda"), None
        return a_arg.clone(), None

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", _fake_diff_fwd)
    return fake_proj_slab, fake_bias, fake_stripped_slab


def test_convert_biohub_dit_discovery_and_descriptor() -> None:
    dit = _make_dit(pair_norm_bias=True)
    report = conv_mod.convert(dit, mode="exact", verify=True, compile_glue=False)
    assert len(report.converted) == 1
    assert report.rejected == []
    assert report.reverted == []
    desc = report.converted[0]
    arch = desc.arch
    assert arch.family == "diffusion_transformer"
    assert arch.dialect == "biohub_esmfold2"
    assert arch.returns_tuple is True
    assert arch.has_pair_norm_bias is True
    assert arch.C_s == 128
    assert arch.C_z == 64
    assert arch.C_s_cond == 96
    assert arch.H_s == 4
    assert arch.D_s == 32
    assert arch.trans_factor == 2
    assert arch.single_trans_hidden == 256
    assert arch.has_q_bias is True
    assert arch.use_bias is False
    assert arch.norm_has_offset is False


def test_convert_biohub_dit_cpu_declines_without_dropping_pair_norm_bias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dit = _make_dit(pair_norm_bias=True, fill_bias=0.5)
    a = torch.randn(1, 5, 128)
    s = torch.randn(1, 5, 96)
    z = torch.randn(1, 5, 5, 64)
    with torch.no_grad():
        ref_out, ref_inter = dit(a, s, z)
    assert ref_inter == []

    def _forbid_sync(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("CPU pair_norm.bias decline must not touch diff_transformer_fwd or .item()")

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", _forbid_sync)
    monkeypatch.setattr(b2_plugin, "_is_nonzero_bias", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)

    report = conv_mod.convert(dit, mode="exact", verify=True, compile_glue=False)
    assert len(report.converted) == 1
    assert report.reverted == []
    state = conv_mod._CONVERT_STATE[dit]

    with torch.no_grad():
        out, inter = dit(a, s, z)
    assert inter == []
    assert torch.equal(out, ref_out)
    assert state.active is True
    assert state.native_hits == 0
    assert state.fallback_hits == 1
    assert state.last_fallback_reason == "pair_norm_bias_requires_precomp"


def test_convert_biohub_dit_simulated_cuda_precomp_v2_and_tuple_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dit = _make_dit(pair_norm_bias=True, fill_bias=0.5, dtype=torch.bfloat16)
    a_cpu = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    s_cpu = torch.randn(1, 5, 96, dtype=torch.bfloat16)
    z_cpu = torch.randn(1, 5, 5, 64, dtype=torch.bfloat16)
    mask_cpu = torch.tensor([[True, True, True, True, False]])

    with torch.no_grad():
        ref_out, ref_inter = dit(a_cpu, s_cpu, z_cpu, beta=0.0, attention_mask=mask_cpu, num_diffusion_samples=2)
    assert ref_inter == []

    seen_calls: list[dict[str, Any]] = []
    _fake_proj, fake_bias, fake_stripped = _patch_fake_cuda_precomp_v2(
        monkeypatch,
        proj_flags=3,  # AFM_PF_ZP_SCALE | AFM_PF_ZP_OFFSET
        seen_calls=seen_calls,
        ref_fn=lambda _a, _s: ref_out,
    )

    report = conv_mod.convert(dit, mode="exact", verify=True, compile_glue=False)
    assert len(report.converted) == 1
    state = conv_mod._CONVERT_STATE[dit]

    a_cu = _FakeDevTensor(a_cpu, dev_type="cuda")
    s_cu = _FakeDevTensor(s_cpu, dev_type="cuda")
    z_cu = _FakeDevTensor(z_cpu, dev_type="cuda")
    mask_cu = _FakeDevTensor(mask_cpu, dev_type="cuda")

    with torch.no_grad():
        out = dit(a_cu, s_cu, z_cu, beta=0.0, attention_mask=mask_cu, num_diffusion_samples=2)
    assert isinstance(out, tuple) and len(out) == 2 and out[1] == []
    assert torch.allclose(out[0].as_subclass(torch.Tensor), ref_out)
    assert state.active is True
    assert state.verify_status == "passed"
    assert state.native_hits >= 1
    assert state.expected_out_dtypes == (torch.bfloat16,)
    assert report.reverted == []
    assert len(seen_calls) >= 1
    assert seen_calls[-1]["slab"] is fake_stripped
    assert seen_calls[-1]["z"] is fake_bias
    assert seen_calls[-1]["flags"] & int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)


def test_convert_biohub_dit_cuda_missing_offset_flag_declines_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dit = _make_dit(pair_norm_bias=True, fill_bias=0.5, dtype=torch.bfloat16)
    a_cpu = torch.randn(1, 5, 128, dtype=torch.bfloat16)
    s_cpu = torch.randn(1, 5, 96, dtype=torch.bfloat16)
    z_cpu = torch.randn(1, 5, 5, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_out, _ = dit(a_cpu, s_cpu, z_cpu)

    seen_calls: list[dict[str, Any]] = []
    # proj_flags=1 drops AFM_PF_ZP_OFFSET (bit 1) -> MUST decline cleanly without calling diff_transformer_fwd.
    _patch_fake_cuda_precomp_v2(monkeypatch, proj_flags=1, seen_calls=seen_calls)
    report = conv_mod.convert(dit, mode="exact", verify=True, compile_glue=False)
    assert len(report.converted) == 1
    state = conv_mod._CONVERT_STATE[dit]

    with torch.no_grad():
        out, inter = dit(
            _FakeDevTensor(a_cpu, dev_type="cuda"),
            _FakeDevTensor(s_cpu, dev_type="cuda"),
            _FakeDevTensor(z_cpu, dev_type="cuda"),
        )
    assert inter == []
    assert torch.equal(out.as_subclass(torch.Tensor), ref_out)
    assert seen_calls == []
    assert state.active is True
    assert state.last_fallback_reason == "pair_norm_bias_requires_precomp"


def test_convert_biohub_dit_runtime_decline_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    dit = _make_dit(pair_norm_bias=True, fill_bias=0.5, dtype=torch.bfloat16)
    a_cpu = torch.randn(1, 5, 128, dtype=torch.bfloat16)
    s_cpu = torch.randn(1, 5, 96, dtype=torch.bfloat16)
    z_cpu = torch.randn(1, 5, 5, 64, dtype=torch.bfloat16)

    with torch.no_grad():
        ref_inter_out, ref_inters = dit(a_cpu, s_cpu, z_cpu, return_intermediates=True)
        ref_beta_out, _ = dit(a_cpu, s_cpu, z_cpu, beta=0.5)
        ref_none_s_out, _ = dit(a_cpu, None, z_cpu)

    seen_calls: list[dict[str, Any]] = []
    _patch_fake_cuda_precomp_v2(monkeypatch, proj_flags=3, seen_calls=seen_calls)
    conv_mod.convert(dit, mode="exact", verify=True, compile_glue=False)
    state = conv_mod._CONVERT_STATE[dit]

    a_cu = _FakeDevTensor(a_cpu, dev_type="cuda")
    s_cu = _FakeDevTensor(s_cpu, dev_type="cuda")
    z_cu = _FakeDevTensor(z_cpu, dev_type="cuda")

    with torch.no_grad():
        out_i, inters = dit(a_cu, s_cu, z_cu, return_intermediates=True)
        out_b, inter_b = dit(a_cu, s_cu, z_cu, beta=0.5)
        out_n, inter_n = dit(a_cu, None, z_cu)
        out_nds, inter_nds = dit(a_cu, s_cu, z_cu, num_diffusion_samples=2)
        # Non-sync guard for CUDA tensor beta=0.0 (must decline without .item()!).
        orig_item = torch.Tensor.item
        monkeypatch.setattr(
            torch.Tensor,
            "item",
            lambda self: (_ for _ in ()).throw(AssertionError("must not call .item() on CUDA beta")),
        )
        out_bt, inter_bt = dit(a_cu, s_cu, z_cu, beta=_FakeDevTensor(torch.tensor(0.0), dev_type="cuda"))
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    assert len(inters) == len(ref_inters) == 2
    assert torch.equal(out_i.as_subclass(torch.Tensor), ref_inter_out)
    assert inter_b == [] and torch.equal(out_b.as_subclass(torch.Tensor), ref_beta_out)
    assert inter_n == [] and torch.equal(out_n.as_subclass(torch.Tensor), ref_none_s_out)
    assert inter_nds == []
    assert inter_bt == []
    assert seen_calls == []
    assert state.native_hits == 0
    assert state.fallback_hits == 5


@pytest.mark.filterwarnings("ignore:.*frobenius_norm is deprecated:UserWarning")
def test_convert_biohub_dit_simulated_mps_dispatch_and_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dit = _make_dit(pair_norm_bias=True, fill_bias=0.5, dtype=torch.bfloat16)
    a_cpu = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    s_cpu = torch.randn(1, 5, 96, dtype=torch.bfloat16)
    z_cpu = torch.randn(1, 5, 5, 64, dtype=torch.bfloat16)
    mask_cpu = torch.tensor([[True, True, True, False, False]])

    with torch.no_grad():
        ref_out, ref_inter = dit(a_cpu, s_cpu, z_cpu, beta=0.0, attention_mask=mask_cpu, num_diffusion_samples=2)
    assert ref_inter == []

    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    monkeypatch.setattr(_mps_dispatch, "check_memory_fit", lambda _b: {"fits": True})
    mps_calls: list[dict[str, Any]] = []

    def _fake_mps_diff(cur_mod, a_m, s_m, *, weights, n_blocks, n_heads, head_dim, z, hoisted_bias, seq_mask, eps, **_kw):
        mps_calls.append(
            {
                "mod": cur_mod,
                "weights": weights,
                "n_blocks": n_blocks,
                "n_heads": n_heads,
                "head_dim": head_dim,
                "z": z,
                "hoisted_bias": hoisted_bias,
                "seq_mask": seq_mask,
                "eps": eps,
                "a_shape": tuple(a_m.shape),
                "s_shape": tuple(s_m.shape),
            }
        )
        return _FakeDevTensor(ref_out.clone(), dev_type="mps")

    monkeypatch.setattr(_mps_dispatch, "dispatch_plugin_diff_transformer", _fake_mps_diff)

    report = conv_mod.convert(dit, mode="exact", verify=True, compile_glue=False)
    assert len(report.converted) == 1
    state = conv_mod._CONVERT_STATE[dit]

    with torch.no_grad():
        out = dit(
            _FakeDevTensor(a_cpu, dev_type="mps"),
            _FakeDevTensor(s_cpu, dev_type="mps"),
            _FakeDevTensor(z_cpu, dev_type="mps"),
            beta=torch.tensor(0.0),
            attention_mask=_FakeDevTensor(mask_cpu, dev_type="mps"),
            num_diffusion_samples=2,
        )
    assert isinstance(out, tuple) and len(out) == 2 and out[1] == []
    assert torch.allclose(out[0].as_subclass(torch.Tensor), ref_out)
    assert state.active is True
    assert state.verify_status == "passed"
    assert state.native_hits == 1
    assert report.reverted == []
    assert len(mps_calls) == 1
    call = mps_calls[0]
    assert call["n_blocks"] == 2
    assert call["n_heads"] == 4
    assert call["head_dim"] == 32
    assert call["hoisted_bias"] is None
    assert call["z"] is not None
    assert call["seq_mask"].dtype == torch.float32
    assert "b0.apb.ln_z.b" in call["weights"]
    assert "b1.apb.ln_z.b" in call["weights"]
    assert torch.equal(call["weights"]["b0.apb.ln_z.b"], dit.attn_blocks[0].pair_norm.bias)
