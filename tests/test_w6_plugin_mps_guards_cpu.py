# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 6 Track C CPU-only regression tests for plugin MPS guards & hygiene.

Performs ZERO Metal/MPS/GPU initialization. All MPS paths are exercised via
CPU-backed tensor subclasses reporting ``device.type == "mps"`` with mocked
``_mps_dispatch`` entrypoints.
"""
from __future__ import annotations

import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn

from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.plugins import mpnn as mpnn_plugin
from ariax_formers.plugins import protenix as px_plugin


_FAKE_MPS_DEV = types.SimpleNamespace(type="mps", index=0)


class _FakeMpsTensor(torch.Tensor):
    """CPU-backed Tensor subclass presenting ``device.type == 'mps'``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, fail_on_cpu: bool = False) -> _FakeMpsTensor:
        obj = data.as_subclass(cls)
        obj._fail_on_cpu = fail_on_cpu
        return obj

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FAKE_MPS_DEV

    def cpu(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        if getattr(self, "_fail_on_cpu", False):
            raise AssertionError("unexpected GPU->CPU synchronization")
        return super().cpu(*args, **kwargs)

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        dev = kwargs.get("device")
        if dev is _FAKE_MPS_DEV or getattr(dev, "type", None) == "mps":
            kw = dict(kwargs)
            kw.pop("device", None)
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeMpsTensor(out, fail_on_cpu=getattr(self, "_fail_on_cpu", False))
        return super().to(*args, **kwargs)

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types_: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs
        fail_flag = any(
            isinstance(a, _FakeMpsTensor) and getattr(a, "_fail_on_cpu", False)
            for a in args
        )
        res = super().__torch_function__(func, types_, args, kw)
        if isinstance(res, _FakeMpsTensor):
            res._fail_on_cpu = fail_flag
        return res


def _fake_mps(t: torch.Tensor, *, fail_on_cpu: bool = False) -> _FakeMpsTensor:
    return _FakeMpsTensor(t, fail_on_cpu=fail_on_cpu)


def _enable_plugin_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    afm_contract.reset_dispatch_stats()


def _decline_reasons(plugin: str, op_name: str | None = None) -> list[str]:
    snap = afm_contract.get_dispatch_stats()
    declines = snap.get("declines", {})
    out: list[str] = []
    for key, count in declines.items():
        parts = key.split(":", 2)
        if len(parts) == 3 and parts[0] == plugin and (op_name is None or parts[1] == op_name):
            out.extend([parts[2]] * int(count))
    return out


class _FakeSwiGLU(nn.Module):
    def __init__(self, c: int, factor: int = 2) -> None:
        super().__init__()
        h = c * factor
        self.norm = nn.LayerNorm(c)
        self.fc1 = nn.Linear(c, h, bias=False)
        self.fc2 = nn.Linear(c, h, bias=False)
        self.fc3 = nn.Linear(h, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.fc3(torch.nn.functional.silu(self.fc1(h)) * self.fc2(h))


class _FakeAdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int, *, affine_ln: bool = True) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(c_a, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(c_s, elementwise_affine=affine_ln)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_no_bias_s = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        sn = self.s_norm(s)
        return torch.sigmoid(self.linear_s(sn)) * self.a_norm(a) + self.linear_no_bias_s(sn)


class _FakeDiffAttn(nn.Module):
    def __init__(self, c_a: int, c_z: int, n_heads: int, *, precomputed: bool, affine_ln: bool = True) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.c_qkv = c_a
        self.proj_q = nn.Linear(c_a, c_a, bias=True)
        self.proj_k = nn.Linear(c_a, c_a, bias=False)
        self.proj_v = nn.Linear(c_a, c_a, bias=False)
        self.proj_g = nn.Linear(c_a, c_a, bias=False)
        self.proj_o = nn.Linear(c_a, c_a, bias=False)
        if not precomputed:
            self.norm_z = nn.LayerNorm(c_z, elementwise_affine=affine_ln)
            self.proj_z = nn.Linear(c_z, n_heads, bias=False)
        self.adaln = _FakeAdaLN(c_a, c_a, affine_ln=affine_ln)
        self.output_gate = nn.Linear(c_a, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: Any, mask: Any = None) -> torch.Tensor:
        return a


class _FakeDiffCondTrans(nn.Module):
    def __init__(self, c_a: int, c_s: int, factor: int = 2, *, affine_ln: bool = True) -> None:
        super().__init__()
        h = c_a * factor
        self.adaln = _FakeAdaLN(c_a, c_s, affine_ln=affine_ln)
        self.fc1 = nn.Linear(c_a, h, bias=False)
        self.fc2 = nn.Linear(c_a, h, bias=False)
        self.fc3 = nn.Linear(h, c_a, bias=False)
        self.output_gate = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return a


class _FakeDiffBlock(nn.Module):
    def __init__(self, c_a: int, c_z: int, n_heads: int, *, precomputed: bool, affine_ln: bool = True) -> None:
        super().__init__()
        self.attention = _FakeDiffAttn(c_a, c_z, n_heads, precomputed=precomputed, affine_ln=affine_ln)
        self.transition = _FakeDiffCondTrans(c_a, c_a, 2, affine_ln=affine_ln)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: Any, mask: Any = None) -> torch.Tensor:
        return a


class _FakeDiffTransformer(nn.Module):
    def __init__(
        self,
        n_blocks: int = 2,
        c_a: int = 16,
        c_z: int = 8,
        n_heads: int = 2,
        *,
        precomputed: bool = True,
        affine_ln: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_FakeDiffBlock(c_a, c_z, n_heads, precomputed=precomputed, affine_ln=affine_ln) for _ in range(n_blocks)]
        )
        self.orig_calls = 0

    def forward(self, a: torch.Tensor, s: torch.Tensor, z_bias: Any, mask: Any = None) -> torch.Tensor:
        self.orig_calls += 1
        return a.clone()


class _FakeTriMul(nn.Module):
    def __init__(self, c_z: int) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(c_z)
        self.norm_out = nn.LayerNorm(c_z)
        self.proj_a_in = nn.Linear(c_z, c_z, bias=False)
        self.proj_b_in = nn.Linear(c_z, c_z, bias=False)
        self.proj_a_gate = nn.Linear(c_z, c_z, bias=False)
        self.proj_b_gate = nn.Linear(c_z, c_z, bias=False)
        self.proj_out = nn.Linear(c_z, c_z, bias=False)
        self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)


class _FakeTriAttn(nn.Module):
    def __init__(self, c_z: int, n_heads: int = 2) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear_q = nn.Linear(c_z, c_z, bias=False)
        self.linear_k = nn.Linear(c_z, c_z, bias=False)
        self.linear_v = nn.Linear(c_z, c_z, bias=False)
        self.linear_b = nn.Linear(c_z, n_heads, bias=False)
        self.linear_g = nn.Linear(c_z, c_z, bias=False)
        self.linear_o = nn.Linear(c_z, c_z, bias=False)


class _FakeSeqAttn(nn.Module):
    def __init__(self, c_s: int, c_z: int, n_heads: int = 2) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.norm_s = nn.LayerNorm(c_s)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_q = nn.Linear(c_s, c_s, bias=True)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_z = nn.Linear(c_z, n_heads, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.proj_o = nn.Linear(c_s, c_s, bias=False)


class _FakePairformer(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 16, n_heads: int = 2, *, with_seq: bool = True) -> None:
        super().__init__()
        blk = nn.Module()
        blk.tri_mul_out = _FakeTriMul(c_z)
        blk.tri_mul_in = _FakeTriMul(c_z)
        blk.tri_att_start = _FakeTriAttn(c_z, n_heads)
        blk.tri_att_end = _FakeTriAttn(c_z, n_heads)
        blk.transition_z = _FakeSwiGLU(c_z, 2)
        if with_seq:
            blk.attention = _FakeSeqAttn(c_s, c_z, n_heads)
            blk.transition_s = _FakeSwiGLU(c_s, 2)
        self.layers = nn.ModuleList([blk])
        self.with_seq = with_seq
        self.orig_calls = 0

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.orig_calls += 1
        return s.clone(), z.clone()


class _FakePairOnly(nn.Module):
    def __init__(self, c_z: int = 16, n_heads: int = 2) -> None:
        super().__init__()
        blk = nn.Module()
        blk.tri_mul_out = _FakeTriMul(c_z)
        blk.tri_mul_in = _FakeTriMul(c_z)
        blk.tri_att_start = _FakeTriAttn(c_z, n_heads)
        blk.tri_att_end = _FakeTriAttn(c_z, n_heads)
        blk.transition_z = _FakeSwiGLU(c_z, 2)
        self.layers = nn.ModuleList([blk])
        self.orig_calls = 0

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.orig_calls += 1
        return z.clone()


class _FakeOPM(nn.Module):
    def __init__(self, c_m: int, c_z: int, c_h: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c_m)
        self.proj_a = nn.Linear(c_m, c_h, bias=False)
        self.proj_b = nn.Linear(c_m, c_h, bias=False)
        self.proj_o = nn.Linear(c_h * c_h, c_z, bias=True)


class _FakePWA(nn.Module):
    def __init__(self, c_m: int, c_z: int, n_heads: int = 2) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_v = nn.Linear(c_m, c_m, bias=False)
        self.proj_g = nn.Linear(c_m, c_m, bias=False)
        self.proj_z = nn.Linear(c_z, n_heads, bias=False)
        self.proj_o = nn.Linear(c_m, c_m, bias=False)


class _FakeBoltz2Msa(nn.Module):
    def __init__(self, c_m: int = 16, c_z: int = 16, n_heads: int = 2) -> None:
        super().__init__()
        blk = nn.Module()
        blk.outer_product_mean = _FakeOPM(c_m, c_z, 8)
        blk.pair_weighted_averaging = _FakePWA(c_m, c_z, n_heads)
        blk.msa_transition = _FakeSwiGLU(c_m, 2)
        blk.tri_mul_out = _FakeTriMul(c_z)
        blk.tri_mul_in = _FakeTriMul(c_z)
        blk.tri_att_start = _FakeTriAttn(c_z, n_heads)
        blk.tri_att_end = _FakeTriAttn(c_z, n_heads)
        blk.pair_transition = _FakeSwiGLU(c_z, 2)
        self.layers = nn.ModuleList([blk])
        self.orig_calls = 0

    def forward(
        self,
        z: torch.Tensor,
        m: torch.Tensor,
        msa_mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.orig_calls += 1
        return z.clone(), m.clone()


class _FakeProtenixMsa(nn.Module):
    def __init__(self, c_m: int = 16, c_z: int = 16, n_heads: int = 2, feat_dim: int = 4) -> None:
        super().__init__()
        blk = nn.Module()
        blk.outer_product_mean = _FakeOPM(c_m, c_z, 8)
        blk.pair_weighted_averaging = _FakePWA(c_m, c_z, n_heads)
        blk.msa_transition = _FakeSwiGLU(c_m, 2)
        blk.tri_mul_out = _FakeTriMul(c_z)
        blk.tri_mul_in = _FakeTriMul(c_z)
        blk.tri_att_start = _FakeTriAttn(c_z, n_heads)
        blk.tri_att_end = _FakeTriAttn(c_z, n_heads)
        blk.pair_transition = _FakeSwiGLU(c_z, 2)
        self.blocks = nn.ModuleList([blk])
        self.linear_no_bias_m = nn.Linear(feat_dim, c_m, bias=False)
        self.linear_no_bias_s = nn.Linear(c_m, c_m, bias=False)
        self.msa_configs: dict[str, Any] | None = None
        self.orig_calls = 0

    def forward(
        self,
        input_feature_dict: Any,
        z: torch.Tensor,
        s_inputs: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
    ) -> Any:
        self.orig_calls += 1
        if isinstance(input_feature_dict, dict):
            return z.clone()
        return input_feature_dict.clone(), z.clone()


def _freeze(mod: nn.Module) -> nn.Module:
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def test_cpu_boltz2_diff_precomputed_bias_normalization_and_decline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    mod = _freeze(_FakeDiffTransformer(n_blocks=2, c_a=16, c_z=8, n_heads=2, precomputed=True))
    res = b2_plugin.patch_diffusion_transformer_module(
        mod, plugin_name="boltz2", orig_registry=weakref.WeakKeyDictionary()
    )
    assert res.active

    seen_biases: list[torch.Tensor] = []

    def _fake_diff(
        _mod: Any,
        a: torch.Tensor,
        _s: torch.Tensor,
        *,
        hoisted_bias: torch.Tensor | None = None,
        **_kw: Any,
    ) -> torch.Tensor:
        assert hoisted_bias is not None
        seen_biases.append(hoisted_bias)
        return a.clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_diff_transformer", _fake_diff)

    n_blk, h_s, seq_len, bsz = 2, 2, 4, 3
    a_1 = _fake_mps(torch.randn(1, seq_len, 16))
    s_1 = _fake_mps(torch.randn(1, seq_len, 16))
    sm_1 = _fake_mps(torch.ones(1, seq_len))

    # 1. Packed [1, L, L, N*H] normalized to [N, H, L, L].
    packed = _fake_mps(torch.randn(1, seq_len, seq_len, n_blk * h_s))
    with torch.no_grad():
        mod(a_1, s_1, packed, sm_1)
    assert len(seen_biases) == 1
    assert tuple(seen_biases[-1].shape) == (n_blk, h_s, seq_len, seq_len)
    assert seen_biases[-1].is_contiguous()

    # 2. Shared [H, L, L] expanded to [N, H, L, L].
    shared = _fake_mps(torch.randn(h_s, seq_len, seq_len))
    with torch.no_grad():
        mod(a_1, s_1, shared, sm_1)
    assert len(seen_biases) == 2
    assert tuple(seen_biases[-1].shape) == (n_blk, h_s, seq_len, seq_len)
    assert torch.equal(seen_biases[-1][0], seen_biases[-1][1])

    # 3. Stacked list of [B, H, L, L] (B > 1) explicitly permuted to [B, N, H, L, L].
    a_b = _fake_mps(torch.randn(bsz, seq_len, 16))
    s_b = _fake_mps(torch.randn(bsz, seq_len, 16))
    sm_b = _fake_mps(torch.ones(1, seq_len))
    list_b = [_fake_mps(torch.randn(bsz, h_s, seq_len, seq_len)) for _ in range(n_blk)]
    with torch.no_grad():
        mod(a_b, s_b, list_b, sm_b)
    assert len(seen_biases) == 3
    assert tuple(seen_biases[-1].shape) == (bsz, n_blk, h_s, seq_len, seq_len)
    assert torch.equal(seen_biases[-1][2, 1], list_b[1][2])

    # 4. Ambiguous raw 5D tensor [N, B, H, L, L] (not from a list) declines cleanly.
    seen_before = len(seen_biases)
    orig_norm = b2_plugin._normalize_diff_precomputed_bias
    monkeypatch.setattr(
        b2_plugin,
        "_normalize_diff_precomputed_bias",
        lambda *_a, **_kw: (_fake_mps(torch.randn(n_blk, bsz, h_s, seq_len, seq_len)), 0, "ok"),
    )
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        mod(a_b, s_b, _fake_mps(torch.randn(n_blk, bsz, h_s, seq_len, seq_len)), sm_b)
    assert len(seen_biases) == seen_before
    assert "mps_unsupported_bias_format" in _decline_reasons("boltz2", "diff_transformer_fwd")

    # 5. Invalid normalized shape (N, H, L, L+1) declines cleanly with mps_unsupported_bias_format.
    monkeypatch.setattr(
        b2_plugin,
        "_normalize_diff_precomputed_bias",
        lambda *_a, **_kw: (_fake_mps(torch.randn(n_blk, h_s, seq_len, seq_len + 1)), 0, "ok"),
    )
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        mod(a_1, s_1, _fake_mps(torch.randn(n_blk, h_s, seq_len, seq_len)), sm_1)
    assert len(seen_biases) == seen_before
    assert "mps_unsupported_bias_format" in _decline_reasons("boltz2", "diff_transformer_fwd")

    # 6. Dtype mismatch between activation and bias declines cleanly.
    monkeypatch.setattr(
        b2_plugin,
        "_normalize_diff_precomputed_bias",
        lambda *_a, **_kw: (_fake_mps(torch.randn(n_blk, h_s, seq_len, seq_len, dtype=torch.bfloat16)), 0, "ok"),
    )
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        mod(a_1, s_1, _fake_mps(torch.randn(n_blk, h_s, seq_len, seq_len)), sm_1)
    assert len(seen_biases) == seen_before
    assert "mps_unsupported_bias_format" in _decline_reasons("boltz2", "diff_transformer_fwd")
    monkeypatch.setattr(b2_plugin, "_normalize_diff_precomputed_bias", orig_norm)


def test_cpu_boltz2_diff_parameterless_ln_synthesizes_unit_gamma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    mod = _freeze(_FakeDiffTransformer(n_blocks=1, c_a=16, c_z=8, n_heads=2, precomputed=False, affine_ln=False))
    spec = b2_plugin.detect_diffusion_transformer_module(mod)
    assert spec is not None

    # Default CUDA/CPU extraction leaves parameterless LN weights absent.
    w_default = b2_plugin._extract_diff_transformer_tensors(mod, spec)
    assert "b0.apb.ln_z.w" not in w_default
    assert "b0.apb.adaln.ln_s.w" not in w_default
    assert "b0.ct.adaln.ln_s.w" not in w_default

    # MPS extraction synthesizes FP32 unit gamma tensors.
    w_mps = b2_plugin._extract_diff_transformer_tensors(mod, spec, synthesize_parameterless_ln=True)
    for key, dim in (
        ("b0.apb.ln_z.w", 8),
        ("b0.apb.adaln.ln_s.w", 16),
        ("b0.ct.adaln.ln_s.w", 16),
    ):
        assert key in w_mps
        assert tuple(w_mps[key].shape) == (dim,)
        assert w_mps[key].dtype == torch.float32
        assert torch.equal(w_mps[key], torch.ones((dim,), dtype=torch.float32))

    # End-to-end patched MPS call delivers synthesized unit gamma to dispatch_plugin_diff_transformer.
    captured_weights: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mps_dispatch,
        "dispatch_plugin_diff_transformer",
        lambda _m, a, _s, *, weights, **_kw: (captured_weights.append(weights), a.clone())[1],
    )
    res = b2_plugin.patch_diffusion_transformer_module(
        mod, plugin_name="boltz2", orig_registry=weakref.WeakKeyDictionary()
    )
    assert res.active
    with torch.no_grad():
        mod(
            _fake_mps(torch.randn(1, 4, 16)),
            _fake_mps(torch.randn(1, 4, 16)),
            _fake_mps(torch.randn(1, 4, 4, 8)),
            _fake_mps(torch.ones(1, 4)),
        )
    assert len(captured_weights) == 1
    assert torch.equal(captured_weights[0]["b0.apb.ln_z.w"], torch.ones((8,), dtype=torch.float32))
    assert torch.equal(captured_weights[0]["b0.apb.adaln.ln_s.w"], torch.ones((16,), dtype=torch.float32))
    assert torch.equal(captured_weights[0]["b0.ct.adaln.ln_s.w"], torch.ones((16,), dtype=torch.float32))


def test_cpu_boltz2_msa_partial_mask_and_pf_fully_masked_row_declined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    # Verify helper distinguishes combined all-valid vs pair-only all-valid.
    pm_all = torch.ones(1, 4, 4)
    mm_partial = torch.ones(1, 3, 4)
    mm_partial[0, 1, 2] = 0.0
    flags_partial, cls_partial = b2_plugin._resolve_op_mask_flags_and_class(
        pair_mask=pm_all,
        msa_mask=mm_partial,
        has_msa_mask=True,
        allow_separable_padded=False,
        allow_uncached_inference_scan=True,
    )
    assert cls_partial == "all_valid"  # CUDA compatibility preserved.
    assert not b2_plugin._is_combined_all_valid_mask_flags(flags_partial, cls_partial)

    flags_all, cls_all = b2_plugin._resolve_op_mask_flags_and_class(
        pair_mask=pm_all,
        msa_mask=torch.ones(1, 3, 4),
        has_msa_mask=True,
        allow_separable_padded=False,
        allow_uncached_inference_scan=True,
    )
    assert b2_plugin._is_combined_all_valid_mask_flags(flags_all, cls_all)

    # Boltz-2 MSA MPS rejects partial MSA mask even with all-valid pair mask.
    msa_mod = _freeze(_FakeBoltz2Msa())
    assert b2_plugin.patch_module(msa_mod).active
    msa_calls = 0

    def _fake_msa(*_a: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal msa_calls
        msa_calls += 1
        return _a[1].clone(), _a[2].clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_msa_stack", _fake_msa)
    z = _fake_mps(torch.randn(1, 4, 4, 16))
    m = _fake_mps(torch.randn(1, 3, 4, 16))
    with torch.no_grad():
        msa_mod(z, m, _fake_mps(mm_partial), _fake_mps(pm_all))
    assert msa_calls == 0
    assert "mask:msa_not_all_valid" in _decline_reasons("boltz2", "msa_module_fwd")

    with torch.no_grad():
        msa_mod(z, m, _fake_mps(torch.ones(1, 3, 4)), _fake_mps(pm_all))
    assert msa_calls == 1

    # Boltz-2 PF & pair-only MPS reject separable padded masks with fully-masked rows (N8).
    pair_calls = 0

    def _fake_pair(kind: str, _mod: Any, tensors: dict[str, Any], **_kw: Any) -> Any:
        nonlocal pair_calls
        pair_calls += 1
        return (tensors["s"].clone(), tensors["z"].clone()) if kind == "pairformer" else tensors["z"].clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_pair_stack", _fake_pair)
    sm_pad = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    pm_pad = sm_pad.unsqueeze(-1) * sm_pad.unsqueeze(-2)

    pf_mod = _freeze(_FakePairformer(with_seq=True))
    assert b2_plugin.patch_module(pf_mod).active
    s = _fake_mps(torch.randn(1, 4, 16))
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        pf_mod(s, z, _fake_mps(sm_pad), _fake_mps(pm_pad))
    assert pair_calls == 0
    assert "mask:fully_masked_row" in _decline_reasons("boltz2", "pairformer_fwd")

    po_mod = _freeze(_FakePairOnly())
    assert b2_plugin.patch_module(po_mod).active
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        po_mod(z, _fake_mps(pm_pad))
    assert pair_calls == 0
    assert "mask:fully_masked_row" in _decline_reasons("boltz2", "pair_only_fwd")

    # All-valid masks still dispatch cleanly.
    with torch.no_grad():
        pf_mod(s, z, _fake_mps(torch.ones(1, 4)), _fake_mps(pm_all))
        po_mod(z, _fake_mps(pm_all))
    assert pair_calls == 2


@pytest.mark.parametrize("plugin_name", ["opendde", "protenix"])
def test_cpu_boltz2_horn_align_no_cpu_sync_when_mps_routing_disabled(
    monkeypatch: pytest.MonkeyPatch,
    plugin_name: str,
) -> None:
    _enable_plugin_env(monkeypatch)
    def _orig_align(pred: Any, target: Any, weights: Any, mask: Any = None, stop_gradient: bool = True) -> Any:
        return pred

    wrapped_align = b2_plugin._wrap_weighted_rigid_align(_orig_align, plugin_name)

    pred = _fake_mps(torch.randn(1, 5, 3))
    target = _fake_mps(torch.randn(1, 5, 3))
    weights_no_sync = _fake_mps(torch.ones(1, 5), fail_on_cpu=True)

    # 1. Routing disabled -> zero CPU sync.
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: False)
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        out = wrapped_align(pred, target, weights_no_sync)
    assert out is pred
    assert "mps_horn_ineligible" in _decline_reasons(plugin_name)

    # 2. Routing enabled, ext lacks horn_align_fwd -> zero CPU sync.
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **_kw: types.SimpleNamespace())
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        out = wrapped_align(pred, target, weights_no_sync)
    assert out is pred
    assert "mps_horn_ineligible" in _decline_reasons(plugin_name)

    # 3. Routing enabled, invalid shape -> zero CPU sync.
    monkeypatch.setattr(
        mps_dispatch,
        "_get_ext",
        lambda **_kw: types.SimpleNamespace(horn_align_fwd=lambda *_a, **_kw: None),
    )
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        out = wrapped_align(_fake_mps(torch.randn(1, 5, 2)), target, weights_no_sync)
    assert "mps_horn_ineligible" in _decline_reasons(plugin_name)

    # 4. Eligible call DOES run FP64 small-weight / NaN validation and rejects bad weights.
    horn_calls = 0

    def _fake_horn(src: torch.Tensor, _dst: torch.Tensor, *, weights: torch.Tensor | None = None) -> Any:
        nonlocal horn_calls
        horn_calls += 1
        return src.clone(), None, None

    monkeypatch.setattr(mps_dispatch, "horn_align_fwd", _fake_horn)
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        wrapped_align(pred, target, _fake_mps(torch.full((1, 5), 1e-8)))
    assert horn_calls == 0
    assert "small_weight_range" in _decline_reasons(plugin_name)

    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        wrapped_align(pred, target, _fake_mps(torch.full((1, 5), float("nan"))))
    assert horn_calls == 0
    assert "unsupported_weight_values" in _decline_reasons(plugin_name)

    # 5. Valid eligible call dispatches to horn_align_fwd.
    with torch.no_grad():
        wrapped_align(pred, target, _fake_mps(torch.ones(1, 5)))
    assert horn_calls == 1


def test_cpu_boltzgen_pf_pair_only_mask_guards_and_msa_early_decline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    pair_calls = 0

    def _fake_pair(kind: str, _mod: Any, tensors: dict[str, Any], **_kw: Any) -> Any:
        nonlocal pair_calls
        pair_calls += 1
        return (tensors["s"].clone(), tensors["z"].clone()) if kind == "pairformer" else tensors["z"].clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_pair_stack", _fake_pair)

    z = _fake_mps(torch.randn(1, 4, 4, 16))
    s = _fake_mps(torch.randn(1, 4, 16))
    pm_all = torch.ones(1, 4, 4)
    pm_hole = pm_all.clone()
    pm_hole[0, 1, 2] = 0.0
    sm_pad = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    pm_pad = sm_pad.unsqueeze(-1) * sm_pad.unsqueeze(-2)

    # BoltzGen Pairformer MPS mirrors mask provenance guard.
    pf_mod = _freeze(_FakePairformer(with_seq=True))
    assert bg_plugin.patch_module(pf_mod).active
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        pf_mod(s, z, _fake_mps(torch.ones(1, 4)), _fake_mps(pm_hole))
    assert pair_calls == 0
    assert "mask:non_separable" in _decline_reasons("boltzgen", "pairformer_fwd")

    with torch.no_grad():
        pf_mod(s, z, _fake_mps(torch.ones(1, 4)), _fake_mps(pm_all))
    assert pair_calls == 1

    # BoltzGen pair-only MPS enforces allow_separable_padded=False (mirrors CPU/CUDA L1238-1246):
    # non-separable hole masks are rejected, while separable 2D masks keep mask_class="separable_2d".
    po_mod = _freeze(_FakePairOnly())
    assert bg_plugin.patch_module(po_mod).active
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        po_mod(z, _fake_mps(pm_hole))
    assert pair_calls == 1
    assert "mask:non_separable" in _decline_reasons("boltzgen", "pair_only_fwd")

    with torch.no_grad():
        po_mod(z, _fake_mps(pm_pad))
    assert pair_calls == 1
    assert "mask:fully_masked_row" in _decline_reasons("boltzgen", "pair_only_fwd")
    assert bg_plugin._resolve_op_mask_flags_and_class(
        pair_mask=pm_pad, pair_mask_was_none=False, has_seq_mask=False, allow_separable_padded=False, allow_uncached_inference_scan=True
    ) == (0, "separable_2d")

    with torch.no_grad():
        po_mod(z, _fake_mps(pm_all))
    assert pair_calls == 2

    # BoltzGen Pairformer MPS rejects padded masks with fully-masked rows.
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        pf_mod(s, z, _fake_mps(sm_pad), _fake_mps(pm_pad))
    assert pair_calls == 2
    assert "mask:fully_masked_row" in _decline_reasons("boltzgen", "pairformer_fwd")

    # BoltzGen MSAModule declines early on MPS before _prepare_dict_msa_inputs.
    prep_called = False

    def _fail_prep(*_a: Any, **_kw: Any) -> Any:
        nonlocal prep_called
        prep_called = True
        return None

    monkeypatch.setattr(bg_plugin, "_prepare_dict_msa_inputs", _fail_prep)
    class _FakeBoltzGenMsa(nn.Module):
        def __init__(self, c_m: int = 16, c_z: int = 16, n_heads: int = 2) -> None:
            super().__init__()
            blk = nn.Module()
            blk.outer_product_mean = _FakeOPM(c_m, c_z, 8)
            blk.pair_weighted_averaging = _FakePWA(c_m, c_z, n_heads)
            blk.msa_transition = _FakeSwiGLU(c_m, 2)
            blk.tri_mul_out = _FakeTriMul(c_z)
            blk.tri_mul_in = _FakeTriMul(c_z)
            blk.tri_att_start = _FakeTriAttn(c_z, n_heads)
            blk.tri_att_end = _FakeTriAttn(c_z, n_heads)
            blk.pair_transition = _FakeSwiGLU(c_z, 2)
            self.layers = nn.ModuleList([blk])
            self.msa_proj = nn.Linear(4, c_m, bias=False)
            self.s_proj = nn.Linear(c_m, c_m, bias=False)

        def forward(
            self,
            z: torch.Tensor,
            emb: torch.Tensor,
            feats: dict[str, Any],
            precomputed: Any = None,
        ) -> torch.Tensor:
            return z.clone()

    msa_mod = _freeze(_FakeBoltzGenMsa())
    assert bg_plugin.patch_boltzgen_msa(msa_mod).active
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        msa_mod(z, _fake_mps(torch.randn(1, 4, 16)), {"msa": _fake_mps(torch.randn(1, 3, 4, 4))})
    assert prep_called is False
    assert "mps_unsupported_exact_opm_denom" in _decline_reasons("boltzgen", "msa_module_fwd")


def test_cpu_protenix_msa_sampling_and_mask_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    msa_calls = 0

    def _fake_msa(*_a: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal msa_calls
        msa_calls += 1
        return _a[1].clone(), _a[2].clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_msa_stack", _fake_msa)

    msa_mod = _freeze(_FakeProtenixMsa(c_m=16, c_z=128, n_heads=4, feat_dim=4))
    assert px_plugin.patch_module(msa_mod).active

    z = _fake_mps(torch.randn(1, 4, 4, 128))
    s_in = _fake_mps(torch.randn(1, 4, 16))
    feats_all = {
        "msa": _fake_mps(torch.randn(1, 3, 4, 4)),
        "msa_mask": _fake_mps(torch.ones(1, 3, 4)),
        "pair_mask": _fake_mps(torch.ones(1, 4, 4)),
    }

    # N3: nontrivial random sampling declines before _prepare_dict_msa_inputs and without consuming RNG.
    prep_called = False
    orig_prep = px_plugin._prepare_dict_msa_inputs

    def _spy_prep(*a: Any, **kw: Any) -> Any:
        nonlocal prep_called
        prep_called = True
        return orig_prep(*a, **kw)

    monkeypatch.setattr(px_plugin, "_prepare_dict_msa_inputs", _spy_prep)
    msa_mod.msa_configs = {"strategy": "random", "test_cutoff": 2, "test_lowerb": 1}
    rng_before = torch.get_rng_state().clone()
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        msa_mod(feats_all, z, s_in)
    assert prep_called is False
    assert msa_calls == 0
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert "mps_msa_sampling_unsupported" in _decline_reasons("protenix", "msa_module_fwd")

    # Identity topk no-op passes sampling check, but partial MSA mask is declined (P1-2b).
    monkeypatch.setattr(px_plugin, "_prepare_dict_msa_inputs", orig_prep)
    msa_mod.msa_configs = {"strategy": "topk", "test_cutoff": 10, "test_lowerb": 10}
    mm_partial = torch.ones(1, 3, 4)
    mm_partial[0, 0, 1] = 0.0
    feats_partial = dict(feats_all, msa_mask=_fake_mps(mm_partial))
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        msa_mod(feats_partial, z, s_in)
    assert msa_calls == 0
    assert "mask:msa_not_all_valid" in _decline_reasons("protenix", "msa_module_fwd")

    # Direct MSA path declines partial MSA mask, accepts all-valid masks.
    m = _fake_mps(torch.randn(1, 3, 4, 16))
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        msa_mod(m, z, _fake_mps(mm_partial), _fake_mps(torch.ones(1, 4, 4)))
    assert msa_calls == 0
    assert "mask:msa_not_all_valid" in _decline_reasons("protenix", "msa_module_fwd")

    with torch.no_grad():
        msa_mod(m, z, _fake_mps(torch.ones(1, 3, 4)), _fake_mps(torch.ones(1, 4, 4)))
    assert msa_calls == 1


def test_cpu_mpnn_malformed_feature_dict_and_none_decoding_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    monkeypatch.setattr(mpnn_plugin, "_mpnn_mps_ready", lambda _op: True)

    orig_calls = 0

    def _orig_sample(_self: Any, fd: Any) -> dict[str, Any]:
        nonlocal orig_calls
        orig_calls += 1
        return {"fallback": True, "fd": fd}

    wrapped = mpnn_plugin._ligand_mpnn_sample_wrapper(_orig_sample)
    fake_self = nn.Module()
    fake_self.eval()
    fake_self.features = types.SimpleNamespace(augment_eps=0.0)  # type: ignore[attr-defined]
    fake_self.ca_only = False  # type: ignore[attr-defined]

    bad_inputs: list[tuple[Any, str]] = [
        (None, "invalid_feature_dict"),
        ({}, "missing_or_invalid_S"),
        ({"S": "not_a_tensor"}, "missing_or_invalid_S"),
        ({"S": _fake_mps(torch.zeros(6, dtype=torch.long))}, "shape_out_of_bounds"),
        ({"S": _fake_mps(torch.zeros(1, 6, dtype=torch.long))}, "missing_or_invalid_batch_size"),
        ({"S": _fake_mps(torch.zeros(1, 6, dtype=torch.long)), "batch_size": True}, "missing_or_invalid_batch_size"),
        ({"S": _fake_mps(torch.zeros(1, 6, dtype=torch.long)), "batch_size": 0}, "shape_out_of_bounds"),
    ]
    for bad_fd, expected_reason in bad_inputs:
        afm_contract.reset_dispatch_stats()
        out = wrapped(fake_self, bad_fd)
        assert out["fallback"] is True
        assert expected_reason in _decline_reasons("mpnn", "ligand_mpnn_sample")
    assert orig_calls == len(bad_inputs)

    # sample_mpnn with decoding_order=None & tie_groups=False declines cleanly before dispatch.
    plan = mpnn_plugin.MpnnPlan(
        slab=_fake_mps(torch.zeros(256, dtype=torch.uint8)),
        offsets={},
        is_bf16=False,
        k_neighbors=4,
        model_type="protein_mpnn",
        device=_FAKE_MPS_DEV,  # type: ignore[arg-type]
    )
    feats = {
        "S": _fake_mps(torch.zeros(1, 4, dtype=torch.int64)),
        "mask": _fake_mps(torch.ones(1, 4, dtype=torch.float32)),
        "chain_mask": _fake_mps(torch.ones(1, 4, dtype=torch.float32)),
        "X": _fake_mps(torch.randn(1, 4, 4, 3, dtype=torch.float32)),
        "R_idx": _fake_mps(torch.arange(4, dtype=torch.int64).unsqueeze(0)),
        "chain_labels": _fake_mps(torch.zeros(1, 4, dtype=torch.int64)),
    }
    mpnn_calls = 0

    def _fake_mpnn_full(*_a: Any, **_kw: Any) -> Any:
        nonlocal mpnn_calls
        mpnn_calls += 1
        return (
            torch.zeros(1, 4, dtype=torch.int32),
            torch.full((1, 4, 21), 1.0 / 21.0),
            torch.zeros(1, 4, 21),
            None,
            None,
            None,
            None,
        )

    monkeypatch.setattr(mps_dispatch, "mpnn_full", _fake_mpnn_full)
    afm_contract.reset_dispatch_stats()
    temp_t = _fake_mps(torch.ones(1, 4, dtype=torch.float32))
    res_none = mpnn_plugin.sample_mpnn(plan, feats, decoding_order=None, temperature=temp_t, tie_groups=False)  # type: ignore[arg-type]
    assert res_none is None
    assert mpnn_calls == 0
    assert "missing_decoding_order" in _decline_reasons("mpnn", "mpnn_full_fwd")
    assert afm_contract.get_dispatch_stats().get("dispatches", {}) == {}

    # tie_groups=True with decoding_order=None returns decoding_order=None without AttributeError.
    afm_contract.reset_dispatch_stats()
    res_tied = mpnn_plugin.sample_mpnn(plan, feats, decoding_order=None, temperature=temp_t, tie_groups=True)  # type: ignore[arg-type]
    assert res_tied is not None and res_tied["decoding_order"] is None
    assert mpnn_calls == 1
    assert afm_contract.get_dispatch_stats().get("dispatches", {}).get("mpnn:mpnn_full_fwd:mps") == 1

    # Result construction error must NOT record a false dispatch hit.
    class _BrokenS:
        def long(self) -> Any:
            raise RuntimeError("boom")

    monkeypatch.setattr(
        mps_dispatch,
        "mpnn_full",
        lambda *_a, **_kw: (_BrokenS(), torch.zeros(1, 4, 21), torch.zeros(1, 4, 21), None, None, None, None),
    )
    afm_contract.reset_dispatch_stats()
    res_err = mpnn_plugin.sample_mpnn(plan, feats, decoding_order=None, temperature=temp_t, tie_groups=True)  # type: ignore[arg-type]
    assert res_err is None
    assert "mps_dispatch_error" in _decline_reasons("mpnn", "mpnn_full_fwd")
    assert afm_contract.get_dispatch_stats().get("dispatches", {}) == {}


def test_cpu_w65_protenix_and_openfold3_dict_pair_mask_and_1d_msa_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.plugins import openfold3 as of3_plugin

    _enable_plugin_env(monkeypatch)
    msa_calls = 0

    def _fake_msa(*_a: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal msa_calls
        msa_calls += 1
        return _a[1].clone(), _a[2].clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_msa_stack", _fake_msa)

    z = _fake_mps(torch.randn(1, 4, 4, 128))
    s_in = _fake_mps(torch.randn(1, 4, 16))
    pm_hole = torch.ones(1, 4, 4)
    pm_hole[0, 1, 2] = 0.0

    # Protenix: dict contains "pair_mask": None while caller supplies explicit partial pair_mask.
    px_mod = _freeze(_FakeProtenixMsa(c_m=16, c_z=128, n_heads=4, feat_dim=4))
    assert px_plugin.patch_module(px_mod).active
    feats_none_pm = {
        "msa": _fake_mps(torch.randn(1, 3, 4, 4)),
        "msa_mask": _fake_mps(torch.ones(1, 3, 4)),
        "pair_mask": None,
    }
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        px_mod(feats_none_pm, z, s_in, _fake_mps(pm_hole))
    assert msa_calls == 0
    assert "mask:non_separable" in _decline_reasons("protenix", "msa_module_fwd")

    # Protenix: 0D and 1D malformed msa_mask decline cleanly instead of raising IndexError.
    for bad_mm in (torch.tensor(1.0), torch.ones(4)):
        feats_bad_mm = {
            "msa": _fake_mps(torch.randn(1, 3, 4, 4)),
            "msa_mask": _fake_mps(bad_mm),
            "pair_mask": _fake_mps(torch.ones(1, 4, 4)),
        }
        afm_contract.reset_dispatch_stats()
        with torch.no_grad():
            px_mod(feats_bad_mm, z, s_in)
        assert msa_calls == 0
        assert "unsupported_batch_or_mask_shape" in _decline_reasons("protenix", "msa_module_fwd")
        assert b2_plugin._supported_batch_and_masks(z, msa_mask=_fake_mps(bad_mm)) is False

    # OpenFold3 dict MSA: dict "pair_mask": None must NOT shadow explicit partial pair_mask.
    of3_msa = _freeze(_FakeProtenixMsa(c_m=16, c_z=128, n_heads=4, feat_dim=4))
    assert of3_plugin.patch_module(of3_msa, version_hint="v0.4.5").active
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        of3_msa(feats_none_pm, z, s_in, _fake_mps(pm_hole))
    assert msa_calls == 0
    assert "mask:non_separable" in _decline_reasons("openfold3", "msa_module_fwd")

    # OpenFold3 Pairformer MPS rejects padded masks with fully-masked rows.
    pair_calls = 0

    def _fake_pair(_kind: str, _mod: Any, tensors: dict[str, Any], **_kw: Any) -> Any:
        nonlocal pair_calls
        pair_calls += 1
        return tensors["s"].clone(), tensors["z"].clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_pair_stack", _fake_pair)
    of3_pf = _freeze(_FakePairformer(with_seq=True))
    assert of3_plugin.patch_module(of3_pf, version_hint="v0.4.5").active
    sm_pad = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    pm_pad = sm_pad.unsqueeze(-1) * sm_pad.unsqueeze(-2)
    z16 = _fake_mps(torch.randn(1, 4, 4, 16))
    s16 = _fake_mps(torch.randn(1, 4, 16))
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        of3_pf(s16, z16, _fake_mps(sm_pad), _fake_mps(pm_pad))
    assert pair_calls == 0
    assert "mask:fully_masked_row" in _decline_reasons("openfold3", "pairformer_fwd")
    with torch.no_grad():
        of3_pf(s16, z16, _fake_mps(torch.ones(1, 4)), _fake_mps(torch.ones(1, 4, 4)))
    assert pair_calls == 1


def test_cpu_w65_boltz2_bias_list_ambiguous_3d_rmsnorm_and_single_orig_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    dispatch_calls = 0

    def _fake_diff(_m: Any, a: torch.Tensor, _s: torch.Tensor, **_kw: Any) -> torch.Tensor:
        nonlocal dispatch_calls
        dispatch_calls += 1
        return a.clone()

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_diff_transformer", _fake_diff)

    # 1. Malformed bias lists (mismatched shapes, dtypes, and invalid rank) decline cleanly.
    mod2 = _freeze(_FakeDiffTransformer(n_blocks=2, c_a=16, c_z=8, n_heads=2, precomputed=True))
    assert b2_plugin.patch_diffusion_transformer_module(
        mod2, plugin_name="boltz2", orig_registry=weakref.WeakKeyDictionary()
    ).active
    a_1 = _fake_mps(torch.randn(1, 4, 16))
    s_1 = _fake_mps(torch.randn(1, 4, 16))
    sm_1 = _fake_mps(torch.ones(1, 4))
    bad_lists = [
        [_fake_mps(torch.randn(2, 4, 4)), _fake_mps(torch.randn(2, 4, 5))],
        [_fake_mps(torch.randn(2, 4, 4, dtype=torch.float32)), _fake_mps(torch.randn(2, 4, 4, dtype=torch.bfloat16))],
        [_fake_mps(torch.randn(4, 4)), _fake_mps(torch.randn(4, 4))],
    ]
    for bl in bad_lists:
        afm_contract.reset_dispatch_stats()
        with torch.no_grad():
            mod2(a_1, s_1, bl, sm_1)
        assert dispatch_calls == 0
        assert "mps_unsupported_bias_format" in _decline_reasons("boltz2", "diff_transformer_fwd")

    # 2. Ambiguous n_blocks == 1, H == L 3D bias (H, L, L) == (L, L, H) declines cleanly.
    mod1 = _freeze(_FakeDiffTransformer(n_blocks=1, c_a=16, c_z=8, n_heads=4, precomputed=True))
    assert b2_plugin.patch_diffusion_transformer_module(
        mod1, plugin_name="boltz2", orig_registry=weakref.WeakKeyDictionary()
    ).active
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        mod1(a_1, s_1, _fake_mps(torch.randn(4, 4, 4)), sm_1)
    assert dispatch_calls == 0
    assert "mps_unsupported_bias_format" in _decline_reasons("boltz2", "diff_transformer_fwd")

    # 3. orig_fn raising on decline inside MPS diff path must be invoked ONCE and propagate untouched.
    raise_calls = 0

    def _boom_fwd(_self: Any, *_a: Any, **_kw: Any) -> Any:
        nonlocal raise_calls
        raise_calls += 1
        raise RuntimeError("diff_orig_boom")

    mod_err = _freeze(_FakeDiffTransformer(n_blocks=2, c_a=16, c_z=8, n_heads=2, precomputed=True))
    mod_err.forward = types.MethodType(_boom_fwd, mod_err)  # type: ignore[method-assign]
    assert b2_plugin.patch_diffusion_transformer_module(
        mod_err, plugin_name="boltz2", orig_registry=weakref.WeakKeyDictionary()
    ).active
    orig_norm = b2_plugin._normalize_diff_precomputed_bias
    monkeypatch.setattr(
        b2_plugin,
        "_normalize_diff_precomputed_bias",
        lambda *_a, **_kw: (_fake_mps(torch.randn(2, 2, 4, 5)), 0, "ok"),
    )
    afm_contract.reset_dispatch_stats()
    with torch.no_grad(), pytest.raises(RuntimeError, match="diff_orig_boom"):
        mod_err(a_1, s_1, _fake_mps(torch.randn(2, 2, 4, 4)), sm_1)
    assert raise_calls == 1
    assert _decline_reasons("boltz2", "diff_transformer_fwd") == ["mps_unsupported_bias_format"]
    monkeypatch.setattr(b2_plugin, "_normalize_diff_precomputed_bias", orig_norm)

    # 4. Parameterless RMSNorm must NEVER be synthesized as unit-gamma LayerNorm.
    rms = nn.RMSNorm(16, elementwise_affine=False)
    dst_rms: dict[str, Any] = {}
    b2_plugin._put_norm(dst_rms, "x", rms, synthesize_unit_weight=True, fallback_dim=16, fallback_device="cpu")
    assert "x.w" not in dst_rms

    ln = nn.LayerNorm(16, elementwise_affine=False)
    dst_ln: dict[str, Any] = {}
    b2_plugin._put_norm(dst_ln, "x", ln, synthesize_unit_weight=True, fallback_dim=16, fallback_device="cpu")
    assert "x.w" in dst_ln and torch.equal(dst_ln["x.w"], torch.ones(16))

    mod_rms = _freeze(_FakeDiffTransformer(n_blocks=1, c_a=16, c_z=8, n_heads=2, precomputed=False, affine_ln=False))
    mod_rms.layers[0].attention.norm_z = nn.RMSNorm(8, elementwise_affine=False)
    assert b2_plugin.detect_diffusion_transformer_module(mod_rms) is None

    mod_swap = _freeze(_FakeDiffTransformer(n_blocks=1, c_a=16, c_z=8, n_heads=2, precomputed=False, affine_ln=False))
    assert b2_plugin.patch_diffusion_transformer_module(
        mod_swap, plugin_name="boltz2", orig_registry=weakref.WeakKeyDictionary()
    ).active
    mod_swap.layers[0].attention.adaln.s_norm = nn.RMSNorm(16, elementwise_affine=False)
    afm_contract.reset_dispatch_stats()
    with torch.no_grad():
        mod_swap(a_1, s_1, _fake_mps(torch.randn(1, 4, 4, 8)), sm_1)
    assert dispatch_calls == 0
    assert "mps_unsupported_norm" in _decline_reasons("boltz2", "diff_transformer_fwd")


def test_cpu_w65_mpnn_validates_all_required_feature_dict_keys_before_prepare_and_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_plugin_env(monkeypatch)
    monkeypatch.setattr(mpnn_plugin, "_mpnn_mps_ready", lambda _op: True)
    prepare_calls = 0

    def _boom_prepare(*_a: Any, **_kw: Any) -> Any:
        nonlocal prepare_calls
        prepare_calls += 1
        raise AssertionError("prepare_mpnn must not run when feature_dict is incomplete")

    monkeypatch.setattr(mpnn_plugin, "prepare_mpnn", _boom_prepare)

    orig_calls = 0

    def _orig_sample(_self: Any, fd: Any) -> dict[str, Any]:
        nonlocal orig_calls
        orig_calls += 1
        return {"fallback": True, "fd": fd}

    wrapped = mpnn_plugin._ligand_mpnn_sample_wrapper(_orig_sample)
    fake_self = nn.Module()
    fake_self.eval()
    fake_self.features = types.SimpleNamespace(augment_eps=0.0)  # type: ignore[attr-defined]
    fake_self.ca_only = False  # type: ignore[attr-defined]
    monkeypatch.setattr(mpnn_plugin, "_infer_model_type", lambda _m: "protein_mpnn")

    base_fd: dict[str, Any] = {
        "S": _fake_mps(torch.zeros(1, 4, dtype=torch.int64)),
        "batch_size": 1,
        "mask": _fake_mps(torch.ones(1, 4, dtype=torch.float32)),
        "chain_mask": _fake_mps(torch.ones(1, 4, dtype=torch.float32)),
        "randn": _fake_mps(torch.randn(1, 4)),
        "temperature": 0.1,
        "bias": _fake_mps(torch.zeros(1, 4, 21)),
        "X": _fake_mps(torch.randn(1, 4, 4, 3)),
        "R_idx": _fake_mps(torch.arange(4, dtype=torch.int64).unsqueeze(0)),
        "chain_labels": _fake_mps(torch.zeros(1, 4, dtype=torch.int64)),
    }
    rng_before = torch.get_rng_state().clone()
    for missing_k in ("mask", "chain_mask", "randn", "bias", "temperature", "X", "R_idx", "chain_labels"):
        fd = dict(base_fd)
        fd.pop(missing_k)
        afm_contract.reset_dispatch_stats()
        out = wrapped(fake_self, fd)
        assert out["fallback"] is True
        assert f"missing_or_invalid_{missing_k}" in _decline_reasons("mpnn", "ligand_mpnn_sample")
    # Invalid temperature_per_residue and bias rank also decline cleanly before prepare/RNG.
    fd_bad_tr = dict(base_fd, temperature_per_residue=_fake_mps(torch.ones(4)))
    afm_contract.reset_dispatch_stats()
    assert wrapped(fake_self, fd_bad_tr)["fallback"] is True
    assert "invalid_temperature_per_residue" in _decline_reasons("mpnn", "ligand_mpnn_sample")
    fd_bad_bias = dict(base_fd, bias=_fake_mps(torch.zeros(4, 21)))
    afm_contract.reset_dispatch_stats()
    assert wrapped(fake_self, fd_bad_bias)["fallback"] is True
    assert "missing_or_invalid_bias" in _decline_reasons("mpnn", "ligand_mpnn_sample")

    assert prepare_calls == 0
    assert orig_calls == 10
    assert torch.equal(torch.get_rng_state(), rng_before)
