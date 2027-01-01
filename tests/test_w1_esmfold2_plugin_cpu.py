# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 1 Phase 2 CPU unit tests for ``plugins/esmfold2.py``.

Covers:
  1. Gap 1A: Frozen-weight MPS ``F+B`` routing (``allow_frozen_input_grad=True``,
     ``pairformer_fwd`` dispatch, autograd graph preservation including under
     ``AFM_VERIFY=1``, guard declines, and fail-open fallback on ``None``).
  2. Gap 2A: ``B > 1`` batching + CUDA FP32->BF16->FP32 reconciliation,
     ``MASK_PRESERVE_INVALID_RESIDUAL``, ``b_samples`` T0 budget resolution,
     1D ``[L]`` / 2D ``[B, L]`` / 3D ``[B, L, L]`` mask handling, zero cross-lane
     leakage, and ``z_cos`` / ``dz_cos`` parity on CPU reference.
  3. Gap 2B: ``DiffusionStructureHead._weighted_rigid_align`` ``@staticmethod``
     patching, class + instance dispatch, Kabsch parity (normal, reflected,
     masked), ownership/idempotency, and exact descriptor restoration on unpatch.

Pure CPU / offline only (ZERO Metal/MPS/CUDA runtime initialization).
"""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


_FAKE_MPS_DEV = torch.device("mps", 0)


class _FakeMpsTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting ``device.type == 'mps'``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, requires_grad: bool | None = None) -> _FakeMpsTensor:
        obj = data.as_subclass(cls)
        if requires_grad is not None:
            obj.requires_grad_(requires_grad)
        return obj

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FAKE_MPS_DEV

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        dev = kwargs.get("device")
        if dev is _FAKE_MPS_DEV or getattr(dev, "type", None) == "mps":
            kw = dict(kwargs)
            kw.pop("device", None)
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeMpsTensor(out)
        return super().to(*args, **kwargs)


def _fake_mps(t: torch.Tensor, *, requires_grad: bool = False) -> _FakeMpsTensor:
    return _FakeMpsTensor(t, requires_grad=requires_grad)


def _install_fake_module(
    monkeypatch: pytest.MonkeyPatch,
    fullname: str,
    attrs: dict[str, Any],
) -> types.ModuleType:
    parts = fullname.split(".")
    for i in range(1, len(parts)):
        prefix = ".".join(parts[:i])
        if prefix not in sys.modules:
            pkg = types.ModuleType(prefix)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, prefix, pkg)
    mod = types.ModuleType(fullname)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, fullname, mod)
    return mod


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _decline_reasons(plugin: str, op_name: str | None = None) -> list[str]:
    snap = afm_contract.get_dispatch_stats()
    out: list[str] = []
    for key, count in snap.get("declines", {}).items():
        parts = key.split(":", 2)
        if len(parts) == 3 and parts[0] == plugin and (op_name is None or parts[1] == op_name):
            out.extend([parts[2]] * int(count))
    return out


class _TriMul(nn.Module):
    def __init__(self, dim: int = 256, outgoing: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.outgoing = outgoing
        self.norm_start = nn.LayerNorm(dim)
        self.norm_mix = nn.LayerNorm(dim)
        self.proj_bundle = nn.Linear(dim, 4 * dim, bias=False)
        self.proj_emit = nn.Linear(dim, dim, bias=False)
        self.proj_gate = nn.Linear(dim, dim, bias=False)

    def forward(self, pair_grid: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        if visibility is None:
            visibility = pair_grid.new_ones(pair_grid.shape[:-1])
        n = self.norm_start(pair_grid.float())
        sig, gate = self.proj_bundle(n).split(2 * self.dim, dim=-1)
        routed = sig * torch.sigmoid(gate) * visibility.float().unsqueeze(-1)
        left, right = routed.chunk(2, dim=-1)
        eq = "bikd,bjkd->bijd" if self.outgoing else "bkid,bkjd->bijd"
        mixed = self.proj_emit(self.norm_mix(torch.einsum(eq, left, right)))
        return (mixed * torch.sigmoid(self.proj_gate(n))).to(pair_grid.dtype)


class _SwiGLU(nn.Module):
    def __init__(self, dim: int = 256, inter: int = 512) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(dim, 2 * inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(up * F.silu(gate))


class _Transition(nn.Module):
    def __init__(self, dim: int = 256, inter: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = _SwiGLU(dim, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() + self.mlp(self.norm(x.float()))).to(x.dtype)


class _PairUpdateLayer(nn.Module):
    def __init__(self, dim: int = 256, inter: int = 512) -> None:
        super().__init__()
        self.tri_mul_out = _TriMul(dim, outgoing=True)
        self.tri_mul_in = _TriMul(dim, outgoing=False)
        self.pair_transition = _Transition(dim, inter)

    def forward(self, pair_states: torch.Tensor, pair_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        pair_states = pair_states + self.tri_mul_out(pair_states, visibility=pair_attention_mask)
        pair_states = pair_states + self.tri_mul_in(pair_states, visibility=pair_attention_mask)
        return self.pair_transition(pair_states)


class _FakeESMFold2Trunk(nn.Module):
    def __init__(self, num_layers: int = 2, dim: int = 256, inter: int = 512) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_PairUpdateLayer(dim, inter) for _ in range(num_layers)])
        self.stock_calls = 0

    def forward(self, pair_states: torch.Tensor, pair_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.stock_calls += 1
        pm = pair_attention_mask
        if pm is not None:
            if pm.ndim == pair_states.ndim - 2:
                rm = pm.float()
                pm = rm.unsqueeze(-1) * rm.unsqueeze(-2)
            elif pair_states.ndim == 4 and pm.ndim == 1:
                rm = pm.float()
                pm = (rm.unsqueeze(-1) * rm.unsqueeze(-2)).unsqueeze(0).expand(pair_states.shape[0], -1, -1)
            elif pair_states.ndim == 4 and pm.ndim == 2:
                pm = pm.unsqueeze(0).expand(pair_states.shape[0], -1, -1)
        for layer in self.layers:
            pair_states = layer(pair_states, pair_attention_mask=pm)
        return pair_states


def _init_frozen(mod: nn.Module, seed: int = 11, scale: float = 0.06) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.02)
            elif "norm" in name.lower():
                p.copy_(1.0 + torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)
            p.requires_grad_(False)
    return mod.eval()


def _ref_weighted_rigid_align(
    x: torch.Tensor,
    x_gt: torch.Tensor,
    w: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    eff_w = w.float() if mask is None else (w.float() * mask.float())
    w_sum = eff_w.sum(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-12)
    x_mu = (x.float() * eff_w.unsqueeze(-1)).sum(dim=-2, keepdim=True) / w_sum
    gt_mu = (x_gt.float() * eff_w.unsqueeze(-1)).sum(dim=-2, keepdim=True) / w_sum
    x_c = x.float() - x_mu
    gt_c = x_gt.float() - gt_mu
    h = torch.einsum("...ni,...nj->...ij", gt_c * eff_w.unsqueeze(-1), x_c)
    u, _s, vh = torch.linalg.svd(h)
    r = torch.matmul(u, vh)
    det = torch.linalg.det(r)
    sign = torch.ones_like(u[..., 0, :])
    sign[..., -1] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    r = torch.matmul(u * sign.unsqueeze(-2), vh)
    return torch.matmul(x_c, r.transpose(-1, -2)) + gt_mu


# ---------------------------------------------------------------------------
# Gap 1A: MPS frozen-weight F+B routing & guards
# ---------------------------------------------------------------------------


def test_gap1a_mps_frozen_bwd_routing_guards_and_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(101)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_VERIFY", raising=False)
    afm_contract.reset_dispatch_stats()
    afm_contract.reset_verify_cache()

    trunk = _init_frozen(_FakeESMFold2Trunk(num_layers=2, dim=256, inter=512))
    calls: list[dict[str, Any]] = []
    mode: dict[str, Any] = {"return_none": False, "bad_shape": False}

    def _fake_dispatch(
        kind: str,
        cur_mod: Any,
        inputs: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        calls.append({"kind": kind, "mod": cur_mod, "inputs": inputs, "kwargs": kwargs})
        if mode["return_none"]:
            return None
        z_in = inputs["z"]
        if mode["bad_shape"]:
            return z_in[..., :-1]
        return z_in * 2.0 + 1.0

    orig_ones = torch.ones
    monkeypatch.setattr(
        torch,
        "ones",
        lambda *a, **kw: (
            _FakeMpsTensor(orig_ones(*a, **{**kw, "device": torch.device("cpu")}))
            if kw.get("device") == _FAKE_MPS_DEV
            else orig_ones(*a, **kw)
        ),
    )
    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_pair_stack", _fake_dispatch)

    assert esmfold2_plugin.patch_module(trunk, enable_frozen_bwd=True).active
    try:
        # 1. save_for_bwd=True routes with allow_frozen_input_grad=True & keeps autograd graph.
        z_grad = _fake_mps(torch.randn(1, 4, 4, 256), requires_grad=True)
        out = trunk(z_grad, pair_attention_mask=None)
        assert len(calls) == 1
        assert calls[-1]["kind"] == "esmfold2"
        assert calls[-1]["kwargs"]["allow_frozen_input_grad"] is True
        assert out.requires_grad
        out.sum().backward()
        assert z_grad.grad is not None
        torch.testing.assert_close(z_grad.grad, torch.full_like(z_grad.grad, 2.0))
        assert all(p.grad is None for p in trunk.parameters())
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pairformer_fwd:mps") == 1
        assert trunk.stock_calls == 0

        # 2. AFM_VERIFY=1 on save_for_bwd=True preserves autograd graph and runs fallback under no_grad.
        monkeypatch.setenv("AFM_VERIFY", "1")
        afm_contract.reset_verify_cache()
        afm_contract.reset_dispatch_stats()
        z_v = _fake_mps(torch.randn(1, 4, 4, 256), requires_grad=True)
        grad_states_in_fallback: list[bool] = []
        orig_fb = trunk.layers[0].forward

        def _spy_layer(x: torch.Tensor, pair_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            grad_states_in_fallback.append(torch.is_grad_enabled())
            return orig_fb(x, pair_attention_mask=pair_attention_mask)

        monkeypatch.setattr(trunk.layers[0], "forward", _spy_layer)
        out_v = trunk(z_v, pair_attention_mask=None)
        assert grad_states_in_fallback == [False]
        assert out_v.requires_grad
        out_v.sum().backward()
        assert z_v.grad is not None
        torch.testing.assert_close(z_v.grad, torch.full_like(z_v.grad, 2.0))
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pairformer_fwd:mps") == 1

        # 2b. AFM_VERIFY=1 mismatch still returns a differentiable fallback output.
        afm_contract.reset_verify_cache()
        afm_contract.reset_dispatch_stats()
        mode["bad_shape"] = True
        z_bad = _fake_mps(torch.randn(1, 4, 4, 256), requires_grad=True)
        out_bad = trunk(z_bad, pair_attention_mask=None)
        assert out_bad.shape == z_bad.shape
        assert out_bad.requires_grad
        assert grad_states_in_fallback == [False, False, True]
        assert any(r.startswith("verify_mismatch:") for r in _decline_reasons("esmfold2", "pairformer_fwd"))
        mode["bad_shape"] = False
        monkeypatch.setattr(trunk.layers[0], "forward", orig_fb)
        monkeypatch.delenv("AFM_VERIFY", raising=False)
        afm_contract.reset_verify_cache()

        # 3. z.requires_grad=False under grad declines mps_training_or_grad_disabled.
        calls.clear()
        afm_contract.reset_dispatch_stats()
        trunk.stock_calls = 0
        z_nograd = _fake_mps(torch.randn(1, 4, 4, 256), requires_grad=False)
        _ = trunk(z_nograd, pair_attention_mask=None)
        assert len(calls) == 0
        assert trunk.stock_calls == 1
        assert "mps_training_or_grad_disabled" in _decline_reasons("esmfold2", "trunk")

        # 4. dispatch_plugin_pair_stack returning None records mps_frozen_bwd_unsupported on save_for_bwd
        #    and mps_unsupported on inference, falling back cleanly in both cases.
        mode["return_none"] = True
        afm_contract.reset_dispatch_stats()
        trunk.stock_calls = 0
        z_fb = _fake_mps(torch.randn(1, 4, 4, 256), requires_grad=True)
        out_fb = trunk(z_fb, pair_attention_mask=None)
        assert out_fb.requires_grad
        assert trunk.stock_calls == 1
        assert "mps_frozen_bwd_unsupported" in _decline_reasons("esmfold2", "trunk")

        afm_contract.reset_dispatch_stats()
        trunk.stock_calls = 0
        with torch.no_grad():
            _ = trunk(_fake_mps(torch.randn(2, 4, 4, 256)), pair_attention_mask=_fake_mps(torch.ones(2, 4, 4)))
        assert trunk.stock_calls == 1
        assert "mps_unsupported" in _decline_reasons("esmfold2", "trunk")

        # 5. B > 1 inference dispatches pair_only_fwd with allow_frozen_input_grad=False.
        mode["return_none"] = False
        calls.clear()
        afm_contract.reset_dispatch_stats()
        with torch.no_grad():
            _ = trunk(_fake_mps(torch.randn(2, 4, 4, 256)), pair_attention_mask=_fake_mps(torch.ones(2, 4, 4)))
        assert len(calls) == 1
        assert calls[0]["kwargs"]["allow_frozen_input_grad"] is False
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pair_only_fwd:mps") == 1

        # 6. training=True declines cleanly without calling dispatch_plugin_pair_stack.
        calls.clear()
        afm_contract.reset_dispatch_stats()
        trunk.train()
        _ = trunk(_fake_mps(torch.randn(1, 4, 4, 256), requires_grad=True), pair_attention_mask=None)
        assert len(calls) == 0
        trunk.eval()
    finally:
        esmfold2_plugin.unpatch_module(trunk)

    # 7. enable_frozen_bwd=False under grad declines cleanly:
    #    - z.requires_grad=True is declined early by _can_accelerate_module ("input_requires_grad")
    #    - z.requires_grad=False is declined by the MPS guard ("mps_training_or_grad_disabled")
    calls.clear()
    trunk.stock_calls = 0
    assert esmfold2_plugin.patch_module(trunk, enable_frozen_bwd=False).active
    try:
        afm_contract.reset_dispatch_stats()
        z_dis = _fake_mps(torch.randn(1, 4, 4, 256), requires_grad=True)
        _ = trunk(z_dis, pair_attention_mask=None)
        assert len(calls) == 0
        assert trunk.stock_calls == 1
        assert "input_requires_grad" in _decline_reasons("esmfold2", "trunk")

        afm_contract.reset_dispatch_stats()
        z_dis_ng = _fake_mps(torch.randn(1, 4, 4, 256), requires_grad=False)
        _ = trunk(z_dis_ng, pair_attention_mask=None)
        assert len(calls) == 0
        assert trunk.stock_calls == 2
        assert "mps_training_or_grad_disabled" in _decline_reasons("esmfold2", "trunk")
    finally:
        esmfold2_plugin.unpatch_module(trunk)


# ---------------------------------------------------------------------------
# Gap 2A: B > 1 batching, mask promotion, cross-lane isolation, CUDA contract
# ---------------------------------------------------------------------------


def test_gap2a_supported_batch_and_masks_helper() -> None:
    ok = esmfold2_plugin._supported_esmfold2_batch_and_masks
    assert ok(torch.empty(4, 4, 256), pair_mask=torch.empty(4, 4))
    assert ok(torch.empty(4, 4, 256), pair_mask=torch.empty(1, 4, 4))
    assert not ok(torch.empty(4, 4, 256), pair_mask=torch.empty(2, 4, 4))
    assert ok(torch.empty(1, 4, 4, 256), pair_mask=torch.empty(1, 4, 4))
    assert ok(torch.empty(4, 4, 4, 256), pair_mask=torch.empty(4, 4, 4))
    assert ok(torch.empty(4, 4, 4, 256), pair_mask=torch.empty(1, 4, 4))
    assert ok(torch.empty(4, 4, 4, 256), pair_mask=torch.empty(4, 4))
    assert ok(torch.empty(64, 4, 4, 256), pair_mask=torch.empty(64, 4, 4))
    assert not ok(torch.empty(0, 4, 4, 256), pair_mask=torch.empty(1, 4, 4))
    assert not ok(torch.empty(65, 4, 4, 256), pair_mask=torch.empty(65, 4, 4))
    assert not ok(torch.empty(4, 4, 4, 256), pair_mask=torch.empty(2, 4, 4))
    assert not ok(torch.empty(2, 4, 5, 256), pair_mask=torch.empty(2, 4, 5))
    assert not ok(torch.empty(2, 0, 0, 256), pair_mask=torch.empty(2, 0, 0))


@pytest.mark.parametrize("bsz", [1, 2, 4])
@pytest.mark.parametrize("mask_kind", ["none", "2d_distinct", "3d_distinct", "1d_shared"])
def test_gap2a_batched_inference_and_frozen_bwd_cpu_ref(bsz: int, mask_kind: str) -> None:
    if mask_kind == "1d_shared" and bsz == 1:
        pytest.skip("1d_shared specifically tests [B, L, L, C] with [L] broadcast")
    torch.manual_seed(202 + bsz * 17)
    afm_contract.reset_dispatch_stats()

    trunk = _init_frozen(_FakeESMFold2Trunk(num_layers=2, dim=256, inter=512))
    z_base = torch.randn(bsz, 4, 4, 256)
    g_out = torch.randn_like(z_base)

    if mask_kind == "none":
        mask: torch.Tensor | None = None
    elif mask_kind == "2d_distinct":
        mask = torch.ones(bsz, 4, 4)[:, :, 0]
        if bsz >= 2:
            mask[1, 3] = 0.0
        if bsz >= 4:
            mask[2, 2:] = 0.0
    elif mask_kind == "3d_distinct":
        rm = torch.ones(bsz, 4)
        if bsz >= 2:
            rm[1, 3] = 0.0
        if bsz >= 4:
            rm[3, 2:] = 0.0
        mask = rm.unsqueeze(-1) * rm.unsqueeze(-2)
    else:
        mask = torch.tensor([1.0, 1.0, 1.0, 0.0])

    # Unpatched reference (inference & gradient w.r.t. z)
    z_ref = z_base.clone().requires_grad_(True)
    ref_out = trunk(z_ref, pair_attention_mask=mask)
    (ref_out * g_out).sum().backward()
    ref_grad = z_ref.grad.clone()  # type: ignore[union-attr]
    trunk.stock_calls = 0

    cache = TorchWeightSlabCache()
    assert esmfold2_plugin.patch_module(trunk, cache=cache, enable_frozen_bwd=True).active
    try:
        # Inference (pair_only_fwd)
        with torch.no_grad():
            got_inf = trunk(z_base.clone(), pair_attention_mask=mask)
        assert trunk.stock_calls == 0
        assert _cos_sim(got_inf, ref_out) >= 0.9999
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pair_only_fwd:cpu") == 1

        # Frozen-weight F+B (pairformer_fwd)
        z_cand = z_base.clone().requires_grad_(True)
        got_fwd = trunk(z_cand, pair_attention_mask=mask)
        (got_fwd * g_out).sum().backward()
        assert trunk.stock_calls == 0
        assert _cos_sim(got_fwd, ref_out) >= 0.9999
        assert z_cand.grad is not None
        assert _cos_sim(z_cand.grad, ref_grad) >= 0.9995
        assert all(p.grad is None for p in trunk.parameters())
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pairformer_fwd:cpu") == 1

        # Cross-lane isolation check on B >= 2 with distinct masks.
        if bsz >= 2 and mask_kind in ("2d_distinct", "3d_distinct"):
            z_mut = z_base.clone()
            z_mut[1].add_(3.5)
            z_mut.requires_grad_(True)
            mask_mut = mask.clone()  # type: ignore[union-attr]
            if mask_kind == "2d_distinct":
                mask_mut[1, 2] = 0.0
            else:
                mask_mut[1, 2, :] = 0.0
                mask_mut[1, :, 2] = 0.0
            got_mut = trunk(z_mut, pair_attention_mask=mask_mut)
            (got_mut * g_out).sum().backward()
            torch.testing.assert_close(got_mut[0], got_fwd[0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(z_mut.grad[0], z_cand.grad[0], atol=0.0, rtol=0.0)  # type: ignore[index]
    finally:
        esmfold2_plugin.unpatch_module(trunk)


def test_gap2a_cuda_fp32_bf16_cast_preserve_flag_and_t0_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(303)
    afm_contract.reset_dispatch_stats()

    trunk = _init_frozen(_FakeESMFold2Trunk(num_layers=2, dim=256, inter=512))
    fake_cuda_dev = torch.device("cuda", 0)
    fake_cpu_dev = torch.device("cpu")

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor, *, requires_grad: bool | None = None) -> _FakeCudaTensor:
            obj = data.as_subclass(cls)
            if requires_grad is not None:
                obj.requires_grad_(requires_grad)
            return obj

        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_cuda_dev

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            dt = kwargs.get("dtype")
            if dt is None and args and isinstance(args[0], torch.dtype):
                dt = args[0]
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeCudaTensor(out)

    orig_empty = torch.empty
    orig_ones = torch.ones
    orig_compute_t0 = torch_ops._compute_pf_t0_tape_bytes
    orig_resolve_budget = torch_ops.resolve_pf_vram_budget_bytes

    recorded_pf: list[dict[str, Any]] = []
    recorded_po: list[dict[str, Any]] = []
    recorded_t0: list[dict[str, Any]] = []
    recorded_budget: list[dict[str, Any]] = []

    def _fake_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("device") == fake_cuda_dev:
            kw = dict(kwargs)
            kw["device"] = fake_cpu_dev
            return _FakeCudaTensor(orig_empty(*args, **kw))
        return orig_empty(*args, **kwargs)

    def _fake_ones(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("device") == fake_cuda_dev:
            kw = dict(kwargs)
            kw["device"] = fake_cpu_dev
            return _FakeCudaTensor(orig_ones(*args, **kw))
        return orig_ones(*args, **kwargs)

    def _fake_pf_op(*args: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recorded_pf.append(
            {
                "z_dtype": args[1].dtype,
                "pm_dtype": args[3].dtype,
                "flags": int(args[7]),
                "budget_b": int(args[20]),
            }
        )
        z_out = args[1] * 2.0
        return args[0], z_out, orig_empty((0,), dtype=torch.uint8)

    def _fake_po_op(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        recorded_po.append(
            {
                "z_dtype": args[0].dtype,
                "pm_dtype": args[1].dtype,
                "flags": int(args[5]),
            }
        )
        return args[0] * 1.5, orig_empty((0,), dtype=torch.uint8)

    def _spy_t0(**kwargs: Any) -> int:
        val = orig_compute_t0(**kwargs)
        recorded_t0.append({"kwargs": kwargs, "val": val})
        return val

    def _spy_budget(budget_gb: Any = "auto", device: Any = None, **kwargs: Any) -> int:
        val = orig_resolve_budget(budget_gb, None, **kwargs)
        recorded_budget.append({"budget_gb": budget_gb, "device": device, "kwargs": kwargs, "val": val})
        return 4096 if val == 0 else val

    class _FakeCache:
        def get_or_build(self, *_a: Any, **_kw: Any) -> Any:
            return types.SimpleNamespace(slab=orig_empty((16,), dtype=torch.uint8))

        def evict_module(self, *_a: Any, **_kw: Any) -> None:
            pass

    monkeypatch.setattr(torch_build, "detect_cuda_arch_id", lambda _dev: 90)
    monkeypatch.setattr(esmfold2_plugin, "_get_workspace", lambda _dev: orig_empty((16,), dtype=torch.uint8))
    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch, "ones", _fake_ones)
    monkeypatch.setattr(torch_ops, "_compute_pf_t0_tape_bytes", _spy_t0)
    monkeypatch.setattr(torch_ops, "resolve_pf_vram_budget_bytes", _spy_budget)
    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _fake_pf_op)
    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", _fake_po_op)

    assert esmfold2_plugin.patch_module(trunk, cache=_FakeCache(), enable_frozen_bwd=True).active
    try:
        pm_pad = torch.ones(3, 4, 4, dtype=torch.float32)
        pm_pad[1, 3, :] = 0.0
        pm_pad[1, :, 3] = 0.0
        z_pad = _FakeCudaTensor(torch.randn(3, 4, 4, 256, dtype=torch.float32), requires_grad=True)

        # Padded CUDA FP32 frozen-bwd -> casts z/pm to BF16, sets PRESERVE flag, passes T0 budget, restores FP32.
        out_pf = trunk(z_pad, pair_attention_mask=_FakeCudaTensor(pm_pad))
        assert out_pf.dtype == torch.float32
        assert len(recorded_pf) == 1
        assert recorded_pf[0]["z_dtype"] == torch.bfloat16
        assert recorded_pf[0]["pm_dtype"] == torch.bfloat16
        assert recorded_pf[0]["flags"] & int(torch_ops.OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)
        assert recorded_t0[0]["kwargs"]["b_samples"] == 3
        assert recorded_t0[0]["kwargs"]["num_blocks"] == 2
        assert recorded_t0[0]["kwargs"]["seq_len"] == 4
        assert recorded_t0[0]["kwargs"]["c_z"] == 256
        assert recorded_budget[0]["budget_gb"] == "auto"
        assert recorded_budget[0]["device"] == fake_cuda_dev
        assert recorded_budget[0]["kwargs"]["min_t0_bytes"] == recorded_t0[0]["val"]
        assert recorded_pf[0]["budget_b"] == recorded_budget[0]["val"]
        out_pf.sum().backward()
        assert z_pad.grad is not None and z_pad.grad.dtype == torch.float32

        # Padded CUDA FP32 inference -> casts z/pm to BF16, sets PRESERVE flag, restores FP32.
        with torch.no_grad():
            out_po = trunk(
                _FakeCudaTensor(torch.randn(3, 4, 4, 256, dtype=torch.float32)),
                pair_attention_mask=_FakeCudaTensor(pm_pad),
            )
        assert out_po.dtype == torch.float32
        assert len(recorded_po) == 1
        assert recorded_po[0]["z_dtype"] == torch.bfloat16
        assert recorded_po[0]["pm_dtype"] == torch.bfloat16
        assert recorded_po[0]["flags"] & int(torch_ops.OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)

        # All-valid CUDA mask must NOT set MASK_PRESERVE_INVALID_RESIDUAL.
        with torch.no_grad():
            out_av = trunk(
                _FakeCudaTensor(torch.randn(2, 4, 4, 256, dtype=torch.float32)),
                pair_attention_mask=None,
            )
        assert out_av.dtype == torch.float32
        assert len(recorded_po) == 2
        assert not (recorded_po[1]["flags"] & int(torch_ops.OpFlag.MASK_PRESERVE_INVALID_RESIDUAL))
    finally:
        esmfold2_plugin.unpatch_module(trunk)


def test_gap2a_cuda_multipass_tape_budget_split(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(304)
    afm_contract.reset_dispatch_stats()

    class _RecycledESMFold2Trunk(_FakeESMFold2Trunk):
        def forward(
            self,
            pair_states: torch.Tensor,
            pair_attention_mask: torch.Tensor | None = None,
            no_recycles: int | None = None,
        ) -> torch.Tensor:
            del no_recycles
            return super().forward(pair_states, pair_attention_mask=pair_attention_mask)

    trunk = _init_frozen(_RecycledESMFold2Trunk(num_layers=2, dim=256, inter=512))
    fake_cuda_dev = torch.device("cuda", 0)
    fake_cpu_dev = torch.device("cpu")

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor, *, requires_grad: bool | None = None) -> _FakeCudaTensor:
            obj = data.as_subclass(cls)
            if requires_grad is not None:
                obj.requires_grad_(requires_grad)
            return obj

        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_cuda_dev

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            dt = kwargs.get("dtype")
            if dt is None and args and isinstance(args[0], torch.dtype):
                dt = args[0]
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeCudaTensor(out)

    orig_empty = torch.empty
    orig_ones = torch.ones
    recorded_budgets: list[int] = []
    recorded_min_t0: list[int] = []

    monkeypatch.setattr(torch_build, "detect_cuda_arch_id", lambda _dev: 90)
    monkeypatch.setattr(esmfold2_plugin, "_get_workspace", lambda _dev: orig_empty((16,), dtype=torch.uint8))
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, **kw: (
            _FakeCudaTensor(orig_empty(*a, **{**kw, "device": fake_cpu_dev}))
            if kw.get("device") == fake_cuda_dev
            else orig_empty(*a, **kw)
        ),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda *a, **kw: (
            _FakeCudaTensor(orig_ones(*a, **{**kw, "device": fake_cpu_dev}))
            if kw.get("device") == fake_cuda_dev
            else orig_ones(*a, **kw)
        ),
    )

    def _spy_budget(_budget_gb: Any = "auto", _device: Any = None, **kwargs: Any) -> int:
        recorded_min_t0.append(int(kwargs["min_t0_bytes"]))
        return 4097

    def _fake_pf_op(*args: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recorded_budgets.append(int(args[20]))
        return args[0], args[1] * 2.0, orig_empty((0,), dtype=torch.uint8)

    class _FakeCache:
        def get_or_build(self, *_a: Any, **_kw: Any) -> Any:
            return types.SimpleNamespace(slab=orig_empty((16,), dtype=torch.uint8))

        def evict_module(self, *_a: Any, **_kw: Any) -> None:
            pass

    monkeypatch.setattr(torch_ops, "resolve_pf_vram_budget_bytes", _spy_budget)
    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _fake_pf_op)

    assert esmfold2_plugin.patch_module(trunk, cache=_FakeCache(), enable_frozen_bwd=True).active
    try:
        expected_single_t0 = torch_ops._compute_pf_t0_tape_bytes(
            num_blocks=2, seq_len=4, c_z=256, b_samples=2
        )
        z = _FakeCudaTensor(torch.randn(2, 4, 4, 256, dtype=torch.bfloat16), requires_grad=True)
        # no_recycles=1 -> n_passes=2
        _ = trunk(z, pair_attention_mask=None, no_recycles=1)
        assert recorded_min_t0 == [expected_single_t0 * 2]
        assert recorded_budgets == [4097 // 2, 4097 // 2]
    finally:
        esmfold2_plugin.unpatch_module(trunk)


# ---------------------------------------------------------------------------
# Gap 2B: DiffusionStructureHead._weighted_rigid_align staticmethod hook
# ---------------------------------------------------------------------------


def test_gap2b_diffusion_structure_head_weighted_rigid_align(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(404)
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    class DiffusionStructureHead:
        @staticmethod
        def _weighted_rigid_align(
            x: torch.Tensor,
            x_gt: torch.Tensor,
            w: torch.Tensor,
            mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return _ref_weighted_rigid_align(x, x_gt, w, mask)

    orig_desc = DiffusionStructureHead.__dict__["_weighted_rigid_align"]
    _install_fake_module(
        monkeypatch,
        "transformers.models.esmfold2.modeling_esmfold2_common",
        {"DiffusionStructureHead": DiffusionStructureHead},
    )

    plugin = esmfold2_plugin.ESMFold2Plugin()
    sym = "transformers.models.esmfold2.modeling_esmfold2_common.DiffusionStructureHead._weighted_rigid_align"
    try:
        res = plugin.patch()
        assert res.active and sym in res.patched_symbols
        assert isinstance(DiffusionStructureHead.__dict__["_weighted_rigid_align"], staticmethod)
        assert DiffusionStructureHead.__dict__["_weighted_rigid_align"] is not orig_desc

        # Idempotent re-patch does not double-wrap or duplicate symbol entries.
        patched_desc = DiffusionStructureHead.__dict__["_weighted_rigid_align"]
        res2 = plugin.patch()
        assert res2.active
        assert DiffusionStructureHead.__dict__["_weighted_rigid_align"] is patched_desc
        assert plugin._patched_symbols.count(sym) == 1

        # Normal, reflected, and masked coords parity for BOTH class and instance calls.
        base = torch.randn(2, 12, 3, dtype=torch.float32)
        q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float32))
        if torch.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        target_norm = base @ q.T + torch.tensor([1.5, -2.0, 0.7])
        q_ref = q.clone()
        q_ref[:, 0] = -q_ref[:, 0]  # det = -1 reflection
        target_ref = base @ q_ref.T + torch.tensor([-1.0, 3.0, 0.2])
        weights = torch.rand(2, 12, dtype=torch.float32) + 0.1
        mask = torch.ones(2, 12, dtype=torch.float32)
        mask[1, 8:] = 0.0

        inst = DiffusionStructureHead()
        cases = [
            ("class_normal", DiffusionStructureHead._weighted_rigid_align, base, target_norm, weights, None),
            ("inst_normal", inst._weighted_rigid_align, base, target_norm, weights, None),
            ("class_reflected", DiffusionStructureHead._weighted_rigid_align, base, target_ref, weights, None),
            ("inst_masked", inst._weighted_rigid_align, base, target_norm, weights, mask),
        ]
        for label, fn, x, x_gt, w, m in cases:
            afm_contract.reset_dispatch_stats()
            ref = _ref_weighted_rigid_align(x, x_gt, w, m)
            with torch.no_grad():
                got = fn(x, x_gt, w, m)
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4, msg=label)
            assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:kabsch_align_fwd:cpu") == 1, label
    finally:
        plugin.unpatch()

    assert DiffusionStructureHead.__dict__["_weighted_rigid_align"] is orig_desc
    assert PATCH_MANAGER.get_owner(DiffusionStructureHead, "_weighted_rigid_align") is None


def test_gap2b_weighted_rigid_align_owner_conflict_and_plain_callable(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other plugin owns attribute -> skipped cleanly.
    class _OwnedHead:
        @staticmethod
        def _weighted_rigid_align(x: torch.Tensor, x_gt: torch.Tensor, w: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            return x

    orig_owned = _OwnedHead.__dict__["_weighted_rigid_align"]
    _install_fake_module(
        monkeypatch,
        "transformers.models.esmfold2.modeling_esmfold2_common",
        {"DiffusionStructureHead": _OwnedHead},
    )
    PATCH_MANAGER.patch_attr(_OwnedHead, "_weighted_rigid_align", orig_owned, owner_plugin="other_plugin")
    plugin = esmfold2_plugin.ESMFold2Plugin()
    try:
        res = plugin.patch()
        assert not res.active
        assert PATCH_MANAGER.get_owner(_OwnedHead, "_weighted_rigid_align") == "other_plugin"
    finally:
        PATCH_MANAGER.unpatch_plugin("other_plugin")
        plugin.unpatch()

    # Plain callable attribute (not staticmethod) is wrapped directly and restored cleanly.
    def _plain_fn(x: torch.Tensor, x_gt: torch.Tensor, w: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return _ref_weighted_rigid_align(x, x_gt, w, mask)

    class _PlainHead:
        _weighted_rigid_align = _plain_fn

    _install_fake_module(
        monkeypatch,
        "transformers.models.esmfold2.modeling_esmfold2_common",
        {"DiffusionStructureHead": _PlainHead},
    )
    try:
        res = plugin.patch()
        assert res.active
        assert not isinstance(_PlainHead.__dict__["_weighted_rigid_align"], staticmethod)
        assert _PlainHead.__dict__["_weighted_rigid_align"] is not _plain_fn
    finally:
        plugin.unpatch()
    assert _PlainHead.__dict__["_weighted_rigid_align"] is _plain_fn
