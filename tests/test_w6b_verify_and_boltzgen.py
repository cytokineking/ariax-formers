# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU unit tests for W6B-Worker-2:
  1. P0.2: 3-way FP32-calibrated ``verify=True`` + OOM-safe cropped verification
     + global checkpoint-keyed verification cache + ``conversion_stats(model)``.
  2. P0.3: BoltzGen ``MiniTriangularUpdate`` benign kwargs dispatch (no silent
     fail-open) + version-keyed zero-allocation weight caching for ``CondTrans``
     and ``MiniTriangularUpdate`` (in both ``convert.py`` and ``plugins/boltzgen.py``)
     + ``CondTrans`` ``B=1`` / ``B>1`` shape fast paths and ``Miniformer`` telemetry.
"""
from __future__ import annotations

import gc
import importlib
import sys
import types
import weakref

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import boltzgen as bg_plugin
afm_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.convert import (
    ArchitectureDescriptor,
    ConvertedModuleDescriptor,
    ConvertReport,
    _ConvertedModuleState,
    _check_3way_non_inferiority,
    _clone_module_fp32_non_mutating,
    _verify_first_use,
    conversion_stats,
    convert,
    unconvert,
)
from ariax_formers.torch.weight_cache import (
    GLOBAL_BOLTZGEN_TENSOR_CACHE,
    TorchTensorDictCache,
    TorchWeightSlabCache,
    _fast_raw_tensor_versions,
    _param_signature,
)


# ---------------------------------------------------------------------------
# Lightweight standalone structural modules matching BoltzGen / Pairformer
# ---------------------------------------------------------------------------


class SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = x.chunk(2, dim=-1)
        return F.silu(g) * u


class _AdaLN(nn.Module):
    def __init__(self, dim: int, dim_cond: int) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(dim_cond, bias=False)
        self.s_scale = nn.Linear(dim_cond, dim, bias=True)
        self.s_bias = nn.Linear(dim_cond, dim, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_n = self.a_norm(a)
        s_n = self.s_norm(s)
        return torch.sigmoid(self.s_scale(s_n)) * a_n + self.s_bias(s_n)


class _ExactCondTrans(nn.Module):
    """Exact structural match for BoltzGen ConditionedTransitionBlock."""

    def __init__(self, dim_a: int = 16, dim_s: int = 16, mult: int = 2) -> None:
        super().__init__()
        inner = dim_a * mult
        self.adaln = _AdaLN(dim_a, dim_s)
        self.swish_gate = nn.Sequential(nn.Linear(dim_a, 2 * inner, bias=False), SwiGLU())
        self.a_to_b = nn.Linear(dim_a, inner, bias=False)
        self.b_to_a = nn.Linear(inner, dim_a, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(dim_s, dim_a, bias=True), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s: torch.Tensor, **_kw) -> torch.Tensor:
        h = self.adaln(a, s)
        b = self.swish_gate(h) * self.a_to_b(h)
        return self.output_projection(s) * self.b_to_a(b)


class _ExactMiniTriMul(nn.Module):
    """Exact structural match for BoltzGen MiniTriangularUpdate."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(dim)
        self.p_in = nn.Linear(dim, dim, bias=False)
        self.g_in = nn.Linear(dim, dim, bias=False)
        self.norm_out = nn.LayerNorm(dim // 2)
        self.p_out = nn.Linear(dim // 2, dim, bias=False)
        self.g_out = nn.Linear(dim // 2, dim, bias=False)
        self.orig_calls = 0
        self.last_kwargs: dict = {}

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        use_kernels: bool = False,
        chunk_size: int | None = None,
        use_cuequiv_mul: bool = False,
        use_triton_kernel: bool = False,
        **extra_kw,
    ) -> torch.Tensor:
        self.orig_calls += 1
        self.last_kwargs = {
            "use_kernels": use_kernels,
            "chunk_size": chunk_size,
            "use_cuequiv_mul": use_cuequiv_mul,
            "use_triton_kernel": use_triton_kernel,
            **extra_kw,
        }
        xn = self.norm_in(x)
        px = self.p_in(xn) * torch.sigmoid(self.g_in(xn))
        if mask is not None:
            px = px * mask.unsqueeze(-1).to(px.dtype)
        a1, b1, a2, b2 = px.chunk(4, dim=-1)
        x1 = torch.einsum("bikd,bjkd->bijd", a1, b1)
        x2 = torch.einsum("bkid,bkjd->bijd", a2, b2)
        y = self.norm_out(torch.cat((x1, x2), dim=-1))
        return self.p_out(y) * torch.sigmoid(self.g_out(y))


class _MockTransition(nn.Module):
    def __init__(self, dim: int, mult: int = 2) -> None:
        super().__init__()
        h = dim * mult
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, h, bias=False)
        self.fc2 = nn.Linear(dim, h, bias=False)
        self.fc3 = nn.Linear(h, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        return self.fc3(F.silu(self.fc1(xn)) * self.fc2(xn))


class _MockAPB(nn.Module):
    def __init__(self, c_s: int, c_z: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.use_qk_norm = False
        self.proj_q = nn.Linear(c_s, c_s, bias=True)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.proj_z = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, num_heads, bias=False))
        self.proj_o = nn.Linear(c_s, c_s, bias=False)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = s.shape
        h = self.num_heads
        d = c // h
        q = self.proj_q(s).view(b, n, h, d).transpose(1, 2)
        k = self.proj_k(s).view(b, n, h, d).transpose(1, 2)
        v = self.proj_v(s).view(b, n, h, d).transpose(1, 2)
        bias = self.proj_z(z).permute(0, 3, 1, 2)
        attn = (q @ k.transpose(-2, -1)) * (d ** -0.5) + bias
        if mask is not None:
            attn = attn.masked_fill(mask[:, None, None, :] == 0, -1e9)
        p = torch.softmax(attn, dim=-1)
        out = (p @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_o(torch.sigmoid(self.proj_g(s)) * out)


class _MockMiniformerNoSeqLayer(nn.Module):
    def __init__(self, c_z: int) -> None:
        super().__init__()
        self.triangular = _ExactMiniTriMul(c_z)
        self.transition_z = _MockTransition(c_z)
        self.z_post_norm = nn.Identity()

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        z = z + self.triangular(z, mask=pair_mask)
        z = z + self.transition_z(z)
        return self.z_post_norm(z)


class MiniformerNoSeqModule(nn.Module):
    def __init__(self, c_z: int = 16, n_layers: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockMiniformerNoSeqLayer(c_z) for _ in range(n_layers)])

    def forward(
        self,
        z: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
        use_kernels: bool = False,
        **_extra,
    ) -> torch.Tensor:
        del use_kernels
        for layer in self.layers:
            z = layer(z, pair_mask=pair_mask)
        return z


class _MockMiniformerLayer(nn.Module):
    def __init__(self, c_s: int, c_z: int, num_heads: int) -> None:
        super().__init__()
        self.triangular = _ExactMiniTriMul(c_z)
        self.transition_z = _MockTransition(c_z)
        self.pre_norm_s = nn.LayerNorm(c_s)
        self.attention = _MockAPB(c_s, c_z, num_heads)
        self.transition_s = _MockTransition(c_s)
        self.s_post_norm = nn.Identity()

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.triangular(z, mask=pair_mask)
        z = z + self.transition_z(z)
        s = s + self.attention(self.pre_norm_s(s), z, mask=mask)
        s = s + self.transition_s(s)
        return self.s_post_norm(s), z


class MiniformerModule(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 16, num_heads: int = 4, n_layers: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockMiniformerLayer(c_s, c_z, num_heads) for _ in range(n_layers)])

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
        use_kernels: bool = False,
        **_extra,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_kernels
        for layer in self.layers:
            s, z = layer(s, z, mask=mask, pair_mask=pair_mask)
        return s, z


def _init_frozen(mod: nn.Module, seed: int = 7) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32).to(p.dtype) * 0.1)
    return mod.eval().requires_grad_(False)


class _DummyPairformer(nn.Module):
    """Minimal module used to test _verify_first_use 3-way FP32 logic deterministically."""

    def __init__(self, n_blocks: int = 64, c_s: int = 8, c_z: int = 8, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(c_z, dtype=dtype), requires_grad=False)
        self.bias_s = nn.Parameter(torch.zeros(c_s, dtype=dtype), requires_grad=False)
        self.buf = nn.Buffer(torch.ones(1, dtype=dtype)) if hasattr(nn, "Buffer") else None
        if self.buf is None:
            self.register_buffer("buf", torch.ones(1, dtype=dtype))
        self.n_blocks = n_blocks
        self.seen_lengths: list[tuple[int, bool]] = []
        self.orig_fwd_calls = 0

    def forward(self, s: torch.Tensor, z: torch.Tensor, seq_mask=None, pair_mask=None):
        self.orig_fwd_calls += 1
        self.seen_lengths.append((int(z.shape[-2]), bool(torch.is_grad_enabled() and (s.requires_grad or z.requires_grad))))
        s_out = s + self.bias_s.to(s.dtype)
        z_out = z * self.scale.to(z.dtype) * self.buf.to(z.dtype)
        if seq_mask is not None:
            s_out = s_out * seq_mask.unsqueeze(-1).to(s_out.dtype)
        if pair_mask is not None:
            z_out = z_out * pair_mask.unsqueeze(-1).to(z_out.dtype)
        return s_out, z_out


def _make_dummy_state(
    mod: nn.Module,
    *,
    n_blocks: int = 64,
    c_s: int = 8,
    c_z: int = 8,
    path: str = "trunk",
) -> tuple[_ConvertedModuleState, ConvertReport]:
    arch = ArchitectureDescriptor(
        family="pairformer",
        dialect="boltz2",
        model_kind=1,
        n_blocks=n_blocks,
        C_z=c_z,
        C_mid=c_z,
        C_s=c_s,
    ).with_fingerprint()
    desc = ConvertedModuleDescriptor(
        path=path,
        module_type=f"{type(mod).__module__}.{type(mod).__qualname__}",
        arch=arch,
        eligible=True,
        status="converted",
        reason="ok",
        detector="test",
    )
    report = ConvertReport(mode="bf16", verify=True)
    report.converted.append(desc)
    saved = afm_convert._boltz2_plugin._capture_orig_forward(mod)
    orig_ref = afm_convert._make_non_retaining_forward_ref(mod, mod.forward)
    state = _ConvertedModuleState(
        path=path,
        mod_ref=weakref.ref(mod),
        saved_orig_forward=saved,
        orig_forward_ref=orig_ref,
        desc=desc,
        extractor=lambda _m: {},
        arg_style="boltz2_pf",
        slab_op_flags=0,
        cache=TorchWeightSlabCache(),
        report_ref=weakref.ref(report),
        verify=True,
        enable_frozen_bwd=True,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=None,
    )
    return state, report


# ---------------------------------------------------------------------------
# 1. P0.2: 3-Way FP32-Calibrated Verification Tests
# ---------------------------------------------------------------------------


def test_3way_non_inferiority_unit_thresholds():
    g = torch.Generator().manual_seed(0)
    fp32 = torch.randn(1, 16, 16, 8, generator=g)

    # Case 1: Boltz-2 gateF4-like noisy Stock vs closer AFM -> PASS.
    noise_stk = torch.randn_like(fp32)
    noise_stk = noise_stk / noise_stk.norm() * fp32.norm() * 0.45
    noise_afm = torch.randn_like(fp32)
    noise_afm = noise_afm / noise_afm.norm() * fp32.norm() * 0.30
    ok, metrics, rsn = _check_3way_non_inferiority([("z", fp32, fp32 + noise_stk, fp32 + noise_afm, None)])
    assert ok and rsn == ""
    assert metrics["rel_l2_afm"] < metrics["rel_l2_stock"]
    assert metrics["cos_afm"] > metrics["cos_stock"]

    # Case 2: Accurate Stock (e_stk < 0.01) with buggy AFM (e_afm = 0.08 > 0.05) -> FAIL.
    tiny = torch.randn_like(fp32)
    tiny = tiny / tiny.norm() * fp32.norm() * 0.002
    bad = torch.randn_like(fp32)
    bad = bad / bad.norm() * fp32.norm() * 0.08
    ok2, m2, rsn2 = _check_3way_non_inferiority([("z", fp32, fp32 + tiny, fp32 + bad, None)])
    assert not ok2 and "fp32_3way_inferior" in rsn2
    assert m2["rel_l2_stock"] < 0.01 and m2["rel_l2_afm"] > 0.05

    # Case 3: Noisy Stock (e_stk=0.20) with much worse AFM (e_afm=0.45) -> FAIL.
    stk20 = noise_stk / noise_stk.norm() * fp32.norm() * 0.20
    afm45 = noise_afm / noise_afm.norm() * fp32.norm() * 0.45
    ok3, _, rsn3 = _check_3way_non_inferiority([("z", fp32, fp32 + stk20, fp32 + afm45, None)])
    assert not ok3 and "inferior" in rsn3

    # Case 4: NaN / Inf in AFM -> ALWAYS FAIL.
    afm_nan = fp32.clone()
    afm_nan[0, 0, 0, 0] = float("nan")
    ok4, _, rsn4 = _check_3way_non_inferiority([("z", fp32, fp32 + noise_stk, afm_nan, None)])
    assert not ok4 and rsn4.endswith("_nonfinite")

    afm_inf = fp32.clone()
    afm_inf[0, 0, 0, 0] = float("inf")
    ok5, _, rsn5 = _check_3way_non_inferiority([("z", fp32, fp32 + noise_stk, afm_inf, None)])
    assert not ok5 and rsn5.endswith("_nonfinite")

    # Case 5: Masked-region leak (FP32=0, Stock=0, AFM=1.0 on masked entries) -> FAIL.
    mask = torch.ones(1, 16, 16)
    mask[:, 15, :] = 0.0
    mask[:, :, 15] = 0.0
    f32_m = fp32 * mask.unsqueeze(-1)
    stk_m = (fp32 + noise_stk) * mask.unsqueeze(-1)
    afm_m = (fp32 + noise_afm) * mask.unsqueeze(-1)
    afm_m[:, 15, :, :] = 1.0
    ok6, _, rsn6 = _check_3way_non_inferiority([("z", f32_m, stk_m, afm_m, mask)])
    assert not ok6 and "z_masked" in rsn6


def test_verify_first_use_3way_fp32_passes_noisy_stock_and_crops_deep_stack(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _DummyPairformer(n_blocks=64, c_s=8, c_z=8, dtype=torch.float32)
    state, _ = _make_dummy_state(mod, n_blocks=64, c_s=8, c_z=8)

    # Simulate real Boltz-2 gateF4 scenario:
    # - Stock(bf16) drifts wildly (rel_l2 ~ 0.60, cos ~ 0.85) relative to Stock(fp32)
    # - AFM(bf16) is much closer to Stock(fp32) (rel_l2 ~ 0.12)
    # - Direct AFM vs Stock(bf16) fails badly -> triggers 3-way FP32 check on L_crop=32!
    def _mock_orig_for_verify(_st, _kind, v_in):
        s_in, z_in = v_in["s"], v_in["z"]
        mod.seen_lengths.append((int(z_in.shape[-2]), bool(torch.is_grad_enabled() and z_in.requires_grad)))
        is_autocast = torch.is_autocast_enabled("cpu")
        g = torch.Generator().manual_seed(1234 + int(z_in.shape[-2]))
        if is_autocast:
            # Noisy Stock BF16 drift
            drift_z = torch.randn(z_in.shape, generator=g, dtype=torch.float32)
            drift_z = drift_z / drift_z.norm() * z_in.float().norm() * 0.60
            return (s_in, z_in + drift_z.to(z_in.dtype))
        return (s_in, z_in)

    def _mock_native(_st, _kind, v_in, *, save_for_bwd):
        s_in, z_in = v_in["s"], v_in["z"]
        g = torch.Generator().manual_seed(5678 + int(z_in.shape[-2]))
        drift_z = torch.randn(z_in.shape, generator=g, dtype=torch.float32)
        drift_z = drift_z / drift_z.norm() * z_in.float().norm() * 0.12
        return (s_in, z_in + drift_z.to(z_in.dtype)), 1

    monkeypatch.setattr(afm_convert, "_call_orig_for_verify", _mock_orig_for_verify)
    monkeypatch.setattr(afm_convert, "_run_native_dispatch", _mock_native)

    g = torch.Generator().manual_seed(99)
    # Full L=96 > 64 with requires_grad=True! Must NEVER run Stock F+B at L=96!
    s = torch.randn(1, 96, 8, generator=g, requires_grad=True)
    z = torch.randn(1, 96, 96, 8, generator=g, requires_grad=True)
    pm = torch.ones(1, 96, 96)
    sm = torch.ones(1, 96)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ok, metrics, hit_delta = _verify_first_use(
            state,
            "pairformer",
            {"s": s, "z": z, "seq_mask": sm, "pair_mask": pm},
            verify_bwd=True,
        )

    assert ok is True, metrics
    assert hit_delta > 0
    assert metrics["verify_mode"] == "fp32_3way"
    assert metrics["verify_status"] == "passed"
    assert metrics["was_sliced"] is True
    assert metrics["verify_seq_len"] == 64
    assert metrics["fp32_verify_seq_len"] == 64
    assert metrics["verify_bwd_seq_len"] == 32
    assert metrics["fp32_metrics"]["rel_l2_afm"] < metrics["fp32_metrics"]["rel_l2_stock"]
    assert metrics["fp32_metrics"]["cos_afm"] > metrics["fp32_metrics"]["cos_stock"]
    # Confirm Stock was NEVER invoked at full L=96 (neither fwd nor bwd)!
    assert all(length <= 64 for length, _ in mod.seen_lengths), mod.seen_lengths
    assert all(length <= 32 for length, is_bwd in mod.seen_lengths if is_bwd), mod.seen_lengths


def test_verify_first_use_3way_reverts_when_afm_worse_or_nonfinite(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _DummyPairformer(n_blocks=64, c_s=8, c_z=8, dtype=torch.float32)
    state, _ = _make_dummy_state(mod, n_blocks=64, c_s=8, c_z=8)

    def _mock_orig(_st, _kind, v_in):
        s_in, z_in = v_in["s"], v_in["z"]
        g = torch.Generator().manual_seed(111)
        if torch.is_autocast_enabled("cpu"):
            drift = torch.randn(z_in.shape, generator=g)
            drift = drift / drift.norm() * z_in.float().norm() * 0.20
            return (s_in, z_in + drift.to(z_in.dtype))
        return (s_in, z_in)

    def _mock_native_worse(_st, _kind, v_in, *, save_for_bwd):
        s_in, z_in = v_in["s"], v_in["z"]
        g = torch.Generator().manual_seed(222)
        drift = torch.randn(z_in.shape, generator=g)
        drift = drift / drift.norm() * z_in.float().norm() * 0.55
        return (s_in, z_in + drift.to(z_in.dtype)), 1

    monkeypatch.setattr(afm_convert, "_call_orig_for_verify", _mock_orig)
    monkeypatch.setattr(afm_convert, "_run_native_dispatch", _mock_native_worse)

    s = torch.randn(1, 16, 8)
    z = torch.randn(1, 16, 16, 8)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ok, metrics, _ = _verify_first_use(
            state, "pairformer", {"s": s, "z": z}, verify_bwd=False
        )
    assert ok is False
    assert metrics["verify_mode"] == "fp32_3way"
    assert metrics["verify_status"] == "failed"
    assert "mismatch" in metrics["reason"]
    assert "inferior" in metrics["fp32_3way_fail_reason"]
    assert metrics["fp32_metrics"]["rel_l2_afm"] > metrics["fp32_metrics"]["rel_l2_stock"]

    # NaN output must ALWAYS revert immediately without running 3-way rescue.
    def _mock_native_nan(_st, _kind, v_in, *, save_for_bwd):
        z_bad = v_in["z"].clone()
        z_bad[0, 0, 0, 0] = float("nan")
        return (v_in["s"], z_bad), 1

    monkeypatch.setattr(afm_convert, "_run_native_dispatch", _mock_native_nan)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ok_n, m_n, _ = _verify_first_use(
            state, "pairformer", {"s": s, "z": z}, verify_bwd=False
        )
    assert ok_n is False
    assert m_n["reason"] == "z_nonfinite"
    assert m_n["verify_mode"] == "direct"
    assert m_n["verify_status"] == "failed"


def test_clone_module_fp32_non_mutating_preserves_bf16_weights():
    mod = _DummyPairformer(n_blocks=2, c_s=8, c_z=8, dtype=torch.bfloat16)
    orig_scale_ptr = mod.scale.data_ptr()
    orig_scale_ver = mod.scale._version
    orig_buf_ptr = mod.buf.data_ptr()
    orig_scale_vals = mod.scale.clone()
    saved = afm_convert._boltz2_plugin._capture_orig_forward(mod)

    # Wrap mod.forward with a closure holding an unpicklable lock (like real convert()).
    import threading
    lock = threading.RLock()
    mod.forward = lambda s, z, *a, **kw: (_ for _ in ()).throw(RuntimeError(f"wrapped {lock}"))  # type: ignore[method-assign]

    mod_fp32, is_cloned = _clone_module_fp32_non_mutating(mod, saved)
    assert is_cloned is True
    assert mod_fp32 is not mod
    assert mod_fp32.scale.dtype == torch.float32
    assert mod_fp32.buf.dtype == torch.float32

    s_f32 = torch.randn(1, 4, 8, dtype=torch.float32)
    z_f32 = torch.randn(1, 4, 4, 8, dtype=torch.float32)
    so, zo = mod_fp32(s_f32, z_f32)
    assert so.dtype == torch.float32 and zo.dtype == torch.float32

    # User's original module is 100% untouched.
    assert mod.scale.dtype == torch.bfloat16
    assert mod.buf.dtype == torch.bfloat16
    assert mod.scale.data_ptr() == orig_scale_ptr
    assert mod.scale._version == orig_scale_ver
    assert mod.buf.data_ptr() == orig_buf_ptr
    assert torch.equal(mod.scale, orig_scale_vals)


# ---------------------------------------------------------------------------
# 2. P0.3: BoltzGen MiniTriangularUpdate Benign Kwargs & Zero Silent Fallbacks
# ---------------------------------------------------------------------------


def test_boltzgen_mini_trimul_benign_kwargs_dispatch_native_and_reject_unknown():
    GLOBAL_BOLTZGEN_TENSOR_CACHE.clear()
    mod = _init_frozen(_ExactMiniTriMul(dim=16), seed=31)
    z = torch.randn(1, 6, 6, 16) * 0.2
    pm = torch.ones(1, 6, 6)
    pm[0, 5, :] = 0.0
    pm[0, :, 5] = 0.0
    ref = mod(z, mask=pm)
    assert mod.orig_calls == 1

    rep = convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    try:
        # First call verifies once (1 orig_call), then dispatches native.
        calls_before = mod.orig_calls
        out_f = mod(z, pm, use_kernels=False)
        assert torch.allclose(out_f, ref, atol=1e-5)
        verify_orig_calls = mod.orig_calls - calls_before
        assert verify_orig_calls == 1

        # Subsequent calls with benign kwargs must hit native, NEVER _call_orig!
        calls_steady = mod.orig_calls
        out_t = mod(z, pm, use_kernels=True)
        out_cs = mod(z, pm, chunk_size=None)
        out_cs128 = mod(z, pm, chunk_size=128)
        out_cueq = mod(z, pm, use_cuequiv_mul=True, use_triton_kernel=True)
        assert mod.orig_calls == calls_steady
        for got in (out_t, out_cs, out_cs128, out_cueq):
            assert torch.allclose(got, ref, atol=1e-5)

        st = conversion_stats(mod)
        assert st["native_hits"] >= 5
        assert st["fallback_hits"] == 0
        m_st = st["modules"][""]
        assert m_st["verify_status"] == "passed"
        assert m_st["verify_mode"] == "direct"
        assert m_st["last_fallback_reason"] == ""

        # Unexpected semantic kwarg MUST fail open and record explicit reason!
        out_unk = mod(z, pm, unexpected_semantic_flag=42)
        assert torch.allclose(out_unk, ref, atol=1e-5)
        assert mod.orig_calls == calls_steady + 1
        assert mod.last_kwargs["unexpected_semantic_flag"] == 42
        st2 = conversion_stats(mod)
        assert st2["fallback_hits"] == 1
        assert st2["modules"][""]["last_fallback_reason"] == "unexpected_kwargs:unexpected_semantic_flag"
    finally:
        assert unconvert(mod) == 1


def test_boltzgen_plugin_patch_mini_trimul_benign_kwargs_and_cache():
    GLOBAL_BOLTZGEN_TENSOR_CACHE.clear()
    mod = _init_frozen(_ExactMiniTriMul(dim=16), seed=41)
    z = torch.randn(1, 5, 5, 16) * 0.2
    pm = torch.ones(1, 5, 5)
    ref = mod(z, mask=pm)
    assert mod.orig_calls == 1

    res = bg_plugin.patch_boltzgen_mini_trimul(mod)
    assert res.active is True
    try:
        m0 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        out1 = mod(z, pm, use_kernels=False)
        out2 = mod(z, pm, use_kernels=True, chunk_size=128)
        out3 = mod(z, pm, use_kernels=True)
        assert mod.orig_calls == 1  # zero fallbacks!
        assert torch.allclose(out1, ref, atol=1e-5)
        assert torch.allclose(out2, ref, atol=1e-5)
        assert torch.allclose(out3, ref, atol=1e-5)
        m1 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        assert m1["misses"] - m0["misses"] == 1
        assert m1["hits"] - m0["hits"] == 2
    finally:
        bg_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 3. P0.3: CondTrans & MiniTriMul Zero-Allocation Version-Keyed Weight Cache
# ---------------------------------------------------------------------------


def test_cond_trans_and_mini_trimul_weight_cache_hits_and_invalidates_on_mutation():
    GLOBAL_BOLTZGEN_TENSOR_CACHE.clear()
    ct = _init_frozen(_ExactCondTrans(dim_a=16, dim_s=16, mult=2), seed=51)
    # Test B=1 and B>1 equal shape (zero-copy fast path) + broadcast shape.
    a_b1 = torch.randn(1, 5, 16) * 0.2
    s_b1 = torch.randn(1, 5, 16) * 0.2
    a_b3 = torch.randn(3, 5, 16) * 0.2
    s_b3 = torch.randn(3, 5, 16) * 0.2
    s_bc = torch.randn(3, 1, 16) * 0.2
    s_1d = torch.randn(16) * 0.2

    ref_b1 = ct(a_b1, s_b1)
    ref_b3 = ct(a_b3, s_b3)
    ref_bc = ct(a_b3, s_bc)
    ref_1d = ct(a_b3, s_1d)

    rep = convert(ct, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    try:
        s0 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        got_b1 = ct(a_b1, s_b1)
        got_b3 = ct(a_b3, s_b3)
        got_b3_again = ct(a_b3, s_b3)
        got_bc = ct(a_b3, s_bc)
        got_1d = ct(a_b3, s_1d)
        assert torch.allclose(got_b1, ref_b1, atol=1e-5)
        assert torch.allclose(got_b3, ref_b3, atol=1e-5)
        assert torch.allclose(got_b3_again, ref_b3, atol=1e-5)
        assert torch.allclose(got_bc, ref_bc, atol=1e-5)
        assert torch.allclose(got_1d, ref_1d, atol=1e-5)
        s1 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        # Only 1 extraction across ALL verify + steady-state calls!
        assert len(rep.reverted) == 0, rep.verification_failures
        assert s1["misses"] - s0["misses"] == 1
        assert s1["hits"] - s0["hits"] >= 5

        # In-place mutation MUST immediately invalidate cache and update output!
        with torch.no_grad():
            ct.a_to_b.weight.add_(1.0)
        got_mut = ct(a_b3, s_b3)
        s2 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        assert s2["misses"] - s1["misses"] == 1
        assert not torch.allclose(got_mut, got_b3, atol=1e-3)

        # Verify against freshly evaluated original forward after unconvert.
        assert unconvert(ct) == 1
        ref_mut = ct(a_b3, s_b3)
        assert torch.allclose(got_mut, ref_mut, atol=1e-5)
        assert len(GLOBAL_BOLTZGEN_TENSOR_CACHE) == 0
    finally:
        unconvert(ct)


def test_boltzgen_tensor_cache_load_state_dict_and_gc_eviction():
    cache = TorchTensorDictCache()
    mod = _init_frozen(_ExactCondTrans(dim_a=16, dim_s=16, mult=2), seed=61)
    wt1 = bg_plugin._extract_boltzgen_cond_trans_tensors(mod, cache=cache)
    wt2 = bg_plugin._extract_boltzgen_cond_trans_tensors(mod, cache=cache)
    assert wt1 is wt2
    assert cache.stats()["misses"] == 1 and cache.stats()["hits"] == 1

    # load_state_dict post-hook bumps epoch and invalidates immediately.
    sd = {k: v + 0.1 for k, v in mod.state_dict().items()}
    mod.load_state_dict(sd)
    assert cache.stats()["invalidations"] == 1
    wt3 = bg_plugin._extract_boltzgen_cond_trans_tensors(mod, cache=cache)
    assert wt3 is not wt1
    assert cache.stats()["misses"] == 2

    # Weak-keyed GC eviction.
    mod_ref = weakref.ref(mod)
    del mod, wt1, wt2, wt3
    gc.collect()
    assert mod_ref() is None
    assert len(cache) == 0
    assert cache.stats()["evictions"] >= 1


def test_miniformer_and_noseq_verify_and_telemetry():
    mf = _init_frozen(MiniformerModule(c_s=16, c_z=16, num_heads=4, n_layers=1), seed=71).to(dtype=torch.bfloat16)
    mfn = _init_frozen(MiniformerNoSeqModule(c_z=16, n_layers=1), seed=72).to(dtype=torch.bfloat16)
    s = torch.randn(1, 5, 16, dtype=torch.bfloat16) * 0.2
    z = torch.randn(1, 5, 5, 16, dtype=torch.bfloat16) * 0.2
    sm = torch.ones(1, 5)
    pm = torch.ones(1, 5, 5)

    rep_mf = convert(mf, verify=True, cache=TorchWeightSlabCache())
    rep_mfn = convert(mfn, verify=True, cache=TorchWeightSlabCache())
    assert rep_mf.total_converted == 1
    assert rep_mfn.total_converted == 1
    try:
        _ = mf(s, z, sm, pm, use_kernels=False)
        _ = mfn(z, pm, use_kernels=False)
        st_mf = conversion_stats(mf)
        st_mfn = conversion_stats(mfn)
        assert st_mf["native_hits"] >= 1 and st_mf["fallback_hits"] == 0
        assert st_mf["modules"][""]["verify_status"] == "passed"
        assert st_mfn["native_hits"] >= 1 and st_mfn["fallback_hits"] == 0
        assert st_mfn["modules"][""]["verify_status"] == "passed"

        # Disallowed kwarg fails open with recorded reason.
        _ = mfn(z, pm, bogus_kw=1)
        st_mfn2 = conversion_stats(mfn)
        assert st_mfn2["fallback_hits"] == 1
        assert st_mfn2["modules"][""]["last_fallback_reason"] == "unexpected_kwargs:bogus_kw"
    finally:
        unconvert(mf)
        unconvert(mfn)


def test_global_verification_cache_reuses_identical_checkpoint_and_catches_bad_op(
    monkeypatch: pytest.MonkeyPatch,
):
    afm_convert._GLOBAL_VERIFIED_KEYS.clear()
    ct1 = _init_frozen(_ExactCondTrans(dim_a=16, dim_s=16, mult=2), seed=81)
    ct2 = _init_frozen(_ExactCondTrans(dim_a=16, dim_s=16, mult=2), seed=81)
    ct3 = _init_frozen(_ExactCondTrans(dim_a=16, dim_s=16, mult=2), seed=81)
    a = torch.randn(1, 4, 16) * 0.2
    s = torch.randn(1, 4, 16) * 0.2

    verify_calls = 0
    orig_verify = afm_convert._verify_boltzgen_first_use

    def _counting_verify(*args, **kwargs):
        nonlocal verify_calls
        verify_calls += 1
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(afm_convert, "_verify_boltzgen_first_use", _counting_verify)

    rep1 = convert(ct1, verify=True, cache=TorchWeightSlabCache())
    rep2 = convert(ct2, verify=True, cache=TorchWeightSlabCache())
    assert rep1.total_converted == 1 and rep2.total_converted == 1
    try:
        _ = ct1(a, s)
        _ = ct1(a, s)
        assert verify_calls == 1
        # Distinct instances verify independently (no cross-instance trust bypass).
        _ = ct2(a, s)
        _ = ct2(a, s)
        assert verify_calls == 2
        assert conversion_stats(ct2)["modules"][""]["verify_status"] == "passed"

        # Monkeypatching the underlying op MUST invalidate cache match and catch mismatch!
        orig_op = torch_ops.boltzgen_cond_trans_fwd
        monkeypatch.setattr(torch_ops, "boltzgen_cond_trans_fwd", lambda *ar, _o=orig_op, **kw: _o(*ar, **kw) + 5.0)
        rep3 = convert(ct3, verify=True, cache=TorchWeightSlabCache())
        _ = ct3(a, s)
        assert verify_calls == 3
        assert len(rep3.reverted) == 1
        st3 = conversion_stats(ct3)
        assert st3["modules"][""]["status"] == "reverted"
        assert st3["modules"][""]["verify_status"] == "failed"
        assert st3["fallback_hits"] >= 1
        assert "mismatch" in st3["modules"][""]["last_fallback_reason"]
    finally:
        unconvert(ct1)
        unconvert(ct2)
        unconvert(ct3)


def test_real_boltzgen_mini_trimul_use_kernels_if_available(monkeypatch: pytest.MonkeyPatch):
    """Also verify optional BoltzGen MiniTriangularUpdate when AFM_TEST_BOLTZGEN_SRC is set."""
    import os
    from pathlib import Path

    bg_src_env = os.environ.get("AFM_TEST_BOLTZGEN_SRC") or ""
    bg_src = Path(bg_src_env) if bg_src_env else None
    if bg_src is None or not bg_src.is_dir():
        pytest.skip("Optional BoltzGen source not present (set AFM_TEST_BOLTZGEN_SRC)")
    if "scipy.stats" not in sys.modules:
        sc = types.ModuleType("scipy")
        sc_stats = types.ModuleType("scipy.stats")

        class _TruncNorm:
            @staticmethod
            def ppf(q, a: float, b: float):
                return np.zeros_like(np.asarray(q, dtype=np.float64))

            @staticmethod
            def std(a: float, b: float, loc: float = 0.0, scale: float = 1.0) -> float:
                return 0.87962566103423978 * scale

            @staticmethod
            def rvs(a, b, loc=0.0, scale=1.0, size=1):
                return np.random.default_rng(0).normal(loc, scale, size=size)

        sc_stats.truncnorm = _TruncNorm()  # type: ignore[attr-defined]
        sc.stats = sc_stats  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "scipy", sc)
        monkeypatch.setitem(sys.modules, "scipy.stats", sc_stats)
    monkeypatch.syspath_prepend(str(bg_src))
    from boltzgen.model.layers.triangular import MiniTriangularUpdate

    tm = _init_frozen(MiniTriangularUpdate(dim=16), seed=91)
    z = torch.randn(1, 5, 5, 16) * 0.2
    pm = torch.ones(1, 5, 5)
    ref = tm(z, mask=pm, use_kernels=False)
    rep = convert(tm, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    try:
        got = tm(z, mask=pm, use_kernels=False)
        assert torch.allclose(got, ref, atol=1e-5)
        st = conversion_stats(tm)
        assert st["native_hits"] >= 1
        assert st["fallback_hits"] == 0
    finally:
        assert unconvert(tm) == 1


# ---------------------------------------------------------------------------
# 4. W6B Audit Closure Regression Tests (P0 #5, P1 #1, P1 #2)
# ---------------------------------------------------------------------------


def test_p0_5_transposed_square_weight_misses_caches_and_verify_keys():
    """Replacing a square weight with .t() keeps data_ptr/_version/shape/dtype."""
    torch.manual_seed(123)
    w_base = torch.randn(128, 128, dtype=torch.float32)
    assert not torch.equal(w_base, w_base.t())

    # 1) _fast_raw_tensor_versions + TorchTensorDictCache must miss on .t().
    class _SquareMod(nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.w = nn.Parameter(weight, requires_grad=False)

    mod = _SquareMod(w_base)
    w_orig = mod.w
    w_t = nn.Parameter(w_orig.data.t(), requires_grad=False)
    assert w_t.data_ptr() == w_orig.data_ptr()
    assert w_t._version == w_orig._version
    assert w_t.shape == w_orig.shape
    assert w_t.dtype == w_orig.dtype
    assert w_t.stride() != w_orig.stride()

    sig_orig, _ = _fast_raw_tensor_versions((w_orig,))
    sig_t, _ = _fast_raw_tensor_versions((w_t,))
    assert sig_orig != sig_t

    dict_cache = TorchTensorDictCache()
    builds = 0

    def _build_dict():
        nonlocal builds
        builds += 1
        return {"w": mod.w.detach().contiguous().clone()}

    d1 = dict_cache.get_or_build(mod, (mod.w,), ("k",), _build_dict)
    d2 = dict_cache.get_or_build(mod, (mod.w,), ("k",), _build_dict)
    assert d1 is d2 and builds == 1

    mod._parameters["w"] = w_t
    d3 = dict_cache.get_or_build(mod, (mod.w,), ("k",), _build_dict)
    assert builds == 2
    assert d3 is not d1
    assert torch.equal(d3["w"], w_base.t())

    # 2) _param_signature + TorchWeightSlabCache must miss on .t().
    mod._parameters["w"] = w_orig
    psig_orig, _ = _param_signature((w_orig,), weight_epoch=0)
    psig_t, _ = _param_signature((w_t,), weight_epoch=0)
    assert psig_orig != psig_t

    slab_cache = TorchWeightSlabCache()
    slab_builds = 0

    def _build_slab():
        nonlocal slab_builds
        slab_builds += 1
        return mod.w.detach().contiguous().clone()

    e1 = slab_cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0,
        precision_policy="fp32", model_kind=1, op_flags=0, builder=_build_slab,
    )
    e2 = slab_cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0,
        precision_policy="fp32", model_kind=1, op_flags=0, builder=_build_slab,
    )
    assert e1 is e2 and slab_builds == 1

    mod._parameters["w"] = w_t
    e3 = slab_cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0,
        precision_policy="fp32", model_kind=1, op_flags=0, builder=_build_slab,
    )
    assert slab_builds == 2
    assert e3 is not e1
    assert torch.equal(e3.slab, w_base.t())

    # 3) Verify keys (_param_version_tuple + _checkpoint_param_fingerprint) must change.
    state, _ = _make_dummy_state(mod, n_blocks=1, c_s=8, c_z=8)
    mod._parameters["w"] = w_orig
    vt_orig = afm_convert._param_version_tuple(mod)
    fp_orig = afm_convert._checkpoint_param_fingerprint(state, mod, vt_orig)
    mod._parameters["w"] = w_t
    vt_t = afm_convert._param_version_tuple(mod)
    fp_t = afm_convert._checkpoint_param_fingerprint(state, mod, vt_t)
    assert vt_orig != vt_t
    assert fp_orig is not None and fp_t is not None and fp_orig != fp_t

    # 4) End-to-end BoltzGen MiniTriangularUpdate square p_in.weight replaced with .t().
    GLOBAL_BOLTZGEN_TENSOR_CACHE.clear()
    afm_convert._GLOBAL_VERIFIED_KEYS.clear()
    mtm = _init_frozen(_ExactMiniTriMul(dim=16), seed=127)
    asym = torch.randn(16, 16) * 0.2
    asym[0, 1] += 1.0
    mtm.p_in._parameters["weight"] = nn.Parameter(asym.clone(), requires_grad=False)
    z = torch.randn(1, 5, 5, 16) * 0.2
    pm = torch.ones(1, 5, 5)
    out_before_ref = mtm(z, mask=pm)

    rep = convert(mtm, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    try:
        c0 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        out_before = mtm(z, pm, use_kernels=True)
        assert torch.allclose(out_before, out_before_ref, atol=1e-5)

        p_orig = mtm.p_in.weight
        p_t = nn.Parameter(p_orig.data.t(), requires_grad=False)
        assert p_t.data_ptr() == p_orig.data_ptr()
        assert p_t._version == p_orig._version
        assert p_t.shape == p_orig.shape
        assert p_t.stride() != p_orig.stride()
        mtm.p_in._parameters["weight"] = p_t

        c1 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        out_after = mtm(z, pm, use_kernels=True)
        c2 = GLOBAL_BOLTZGEN_TENSOR_CACHE.stats()
        assert c2["misses"] > c1["misses"] >= c0["misses"]
        assert not torch.allclose(out_after, out_before, atol=1e-3)
        assert unconvert(mtm) == 1
        out_after_ref = mtm(z, mask=pm)
        assert torch.allclose(out_after, out_after_ref, atol=1e-5)
    finally:
        unconvert(mtm)


def test_p1_1_verify_never_rescues_nan_in_later_output_via_3way_fp32(
    monkeypatch: pytest.MonkeyPatch,
):
    """If output 0 mismatches at L=64 and output 1 is all-NaN, 3-way L=32 MUST NOT run."""
    mod = _DummyPairformer(n_blocks=64, c_s=8, c_z=8, dtype=torch.float32).eval()
    state, report = _make_dummy_state(mod, n_blocks=64, c_s=8, c_z=8)
    afm_convert._install_wrapper(state)
    afm_convert._GLOBAL_VERIFIED_KEYS.clear()

    fp32_oracle_calls = 0

    def _mock_orig(_st, _kind, v_in):
        return (v_in["s"], v_in["z"])

    def _mock_native(_st, _kind, v_in, *, save_for_bwd):
        del save_for_bwd
        s_in, z_in = v_in["s"], v_in["z"]
        if int(z_in.shape[-2]) >= 64:
            # Output 0 (s) mismatches numerically; output 1 (z) is ALL NaN!
            return (s_in + 10.0, torch.full_like(z_in, float("nan"))), 1
        # At L=32 crop, native is completely clean and would pass 3-way FP32!
        return (s_in, z_in), 1

    def _forbid_fp32(*_a, **_kw):
        nonlocal fp32_oracle_calls
        fp32_oracle_calls += 1
        raise AssertionError("3-way FP32 oracle MUST NOT run when any output is non-finite")

    monkeypatch.setattr(afm_convert, "_call_orig_for_verify", _mock_orig)
    monkeypatch.setattr(afm_convert, "_run_native_dispatch", _mock_native)
    monkeypatch.setattr(afm_convert, "_run_fp32_oracle_context", _forbid_fp32)

    s = torch.randn(1, 64, 8)
    z = torch.randn(1, 64, 64, 8)
    sm = torch.ones(1, 64)
    pm = torch.ones(1, 64, 64)

    # Full wrapper path: must revert cleanly and report verify_status != "passed".
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_s, out_z = mod(s, z, sm, pm)
    assert torch.isfinite(out_s).all() and torch.isfinite(out_z).all()
    assert fp32_oracle_calls == 0
    assert len(report.reverted) == 1
    assert report.verification_failures["trunk"]["reason"] == "z_nonfinite"
    assert report.verification_failures["trunk"]["verify_mode"] == "direct"
    assert report.verification_failures["trunk"]["verify_status"] == "failed"
    assert state.verify_status != "passed"

    # BoltzGen tuple helper: out0 mismatches, out1 is all-NaN -> MUST reject directly.
    mod_bg = _DummyPairformer(n_blocks=2, c_s=8, c_z=8, dtype=torch.float32)
    state_bg, _ = _make_dummy_state(mod_bg, n_blocks=2, c_s=8, c_z=8, path="bg")
    bg_fp32_calls = 0

    def _bg_fp32(_m, _cloned):
        nonlocal bg_fp32_calls
        bg_fp32_calls += 1
        raise AssertionError("BoltzGen 3-way FP32 oracle MUST NOT run on non-finite out1")

    ok_bg, m_bg, _ = afm_convert._verify_boltzgen_first_use(
        state_bg,
        mod_bg.forward,
        lambda: (s[:, :8], z[:, :8, :8]),
        lambda: ((s[:, :8] + 10.0, torch.full_like(z[:, :8, :8], float("nan"))), 1),
        z[:, :8, :8],
        call_orig_fp32_fn=_bg_fp32,
    )
    assert ok_bg is False
    assert bg_fp32_calls == 0
    assert m_bg["reason"] == "out1_nonfinite"
    assert m_bg["verify_mode"] == "direct"
    assert m_bg["verify_status"] == "failed"

    # Backward verify: grad_s mismatches numerically, grad_z is all-NaN -> MUST reject directly.
    mod_bwd = _DummyPairformer(n_blocks=2, c_s=8, c_z=8, dtype=torch.float32)
    state_bwd, _ = _make_dummy_state(mod_bwd, n_blocks=2, c_s=8, c_z=8, path="bwd")

    def _mock_orig_bwd(_st, _kind, v_in):
        return (v_in["s"], v_in["z"])

    def _mock_native_bwd(_st, _kind, v_in, *, save_for_bwd):
        if not save_for_bwd:
            return (v_in["s"], v_in["z"]), 1
        # Forward outputs are finite; grad_s mismatches; grad_z is NaN via custom autograd fn!
        class _BadGrad(torch.autograd.Function):
            @staticmethod
            def forward(ctx, s_t, z_t):
                return s_t.clone(), z_t.clone()

            @staticmethod
            def backward(ctx, gs, gz):
                return gs + 10.0, torch.full_like(gz, float("nan"))

        return _BadGrad.apply(v_in["s"], v_in["z"]), 1

    monkeypatch.setattr(afm_convert, "_call_orig_for_verify", _mock_orig_bwd)
    monkeypatch.setattr(afm_convert, "_run_native_dispatch", _mock_native_bwd)
    s_req = torch.randn(1, 8, 8, requires_grad=True)
    z_req = torch.randn(1, 8, 8, 8, requires_grad=True)
    ok_b, m_b, _ = _verify_first_use(
        state_bwd, "pairformer", {"s": s_req, "z": z_req}, verify_bwd=True
    )
    assert ok_b is False
    assert fp32_oracle_calls == 0
    assert m_b["reason"] == "grad_z_nonfinite"
    assert m_b["verify_mode"] == "direct"
    assert m_b["verify_status"] == "failed"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_p1_2_clone_module_fp32_non_mutating_isolates_buffers_and_state(dtype: torch.dtype):
    """Oracle forward on cloned module MUST leave int/bool/fp32 buffers untouched."""

    class _CountingPairformer(nn.Module):
        def __init__(self, dt: torch.dtype) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.ones(8, dtype=dt), requires_grad=False)
            self.register_buffer("count", torch.zeros(1, dtype=torch.int64))
            self.register_buffer("flag", torch.zeros(1, dtype=torch.bool))
            self.register_buffer("running_sum", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("bf_buf", torch.ones(1, dtype=dt))

        def forward(self, s: torch.Tensor, z: torch.Tensor, seq_mask=None, pair_mask=None):
            del seq_mask, pair_mask
            self.count.add_(1)
            self.flag.fill_(True)
            self.running_sum.add_(1.5)
            self.bf_buf.add_(0.25)
            self.last_called = True
            return s, z * self.scale.to(z.dtype)

    mod = _CountingPairformer(dtype)
    saved = afm_convert._boltz2_plugin._capture_orig_forward(mod)
    orig_scale_ptr = mod.scale.data_ptr()
    orig_scale_ver = mod.scale._version
    orig_count_ptr = mod.count.data_ptr()
    orig_count_ver = mod.count._version
    orig_flag_ptr = mod.flag.data_ptr()
    orig_sum_ptr = mod.running_sum.data_ptr()
    orig_sum_ver = mod.running_sum._version
    orig_bf_ptr = mod.bf_buf.data_ptr()
    orig_bf_ver = mod.bf_buf._version
    orig_bufs_dict = mod._buffers
    orig_params_dict = mod._parameters

    mod_fp32, is_cloned = _clone_module_fp32_non_mutating(mod, saved)
    assert is_cloned is True
    assert mod_fp32 is not mod
    assert mod_fp32._buffers is not orig_bufs_dict
    assert mod_fp32._parameters is not orig_params_dict
    assert mod_fp32.count.data_ptr() != orig_count_ptr
    assert mod_fp32.flag.data_ptr() != orig_flag_ptr
    assert mod_fp32.running_sum.data_ptr() != orig_sum_ptr
    assert mod_fp32.bf_buf.data_ptr() != orig_bf_ptr
    assert mod_fp32.scale.dtype == torch.float32
    assert mod_fp32.bf_buf.dtype == torch.float32

    s_f32 = torch.randn(1, 4, 8, dtype=torch.float32)
    z_f32 = torch.randn(1, 4, 4, 8, dtype=torch.float32)
    mod_fp32(s_f32, z_f32)
    assert mod_fp32.count.item() == 1
    assert bool(mod_fp32.flag.item()) is True
    assert mod_fp32.running_sum.item() == pytest.approx(1.5)
    assert mod_fp32.last_called is True

    # Original module MUST be 100% unchanged across params, buffers, dicts, and attrs.
    assert mod.count.item() == 0
    assert mod.count.data_ptr() == orig_count_ptr
    assert mod.count._version == orig_count_ver
    assert bool(mod.flag.item()) is False
    assert mod.flag.data_ptr() == orig_flag_ptr
    assert mod.running_sum.item() == 0.0
    assert mod.running_sum.data_ptr() == orig_sum_ptr
    assert mod.running_sum._version == orig_sum_ver
    assert mod.bf_buf.data_ptr() == orig_bf_ptr
    assert mod.bf_buf._version == orig_bf_ver
    assert mod.bf_buf.item() == pytest.approx(1.0)
    assert mod.scale.dtype == dtype
    assert mod.scale.data_ptr() == orig_scale_ptr
    assert mod.scale._version == orig_scale_ver
    assert mod._buffers is orig_bufs_dict
    assert mod._parameters is orig_params_dict
    assert not hasattr(mod, "last_called")
