# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 1 Phase 2 CPU-only tests for ``ariax_formers.torch.convert``:
  - Gap 1A: Frozen-weight MPS F+B routing in ``_try_non_cuda_device_dispatch``
    and non-CUDA verification graph isolation.
  - Gap 2A: CUDA/CPU ``B > 1`` batching, mask promotion, batched extra-bias
    decline, ``B``-scaled tape budgeting, and end-to-end CPU ``convert()``
    parity for frozen ``ESMFold2`` ``C_z=256`` at ``B=1, 2, 4``.
"""
from __future__ import annotations

from collections.abc import Mapping
import importlib
import inspect
import threading
import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import backends as afm_backends
from ariax_formers.metal import _mps_dispatch
from ariax_formers.torch import ModelKind, OpFlag
from ariax_formers.torch import ops as torch_ops

conv_mod = importlib.import_module("ariax_formers.torch.convert")


_FAKE_DEVS = {
    "mps": types.SimpleNamespace(type="mps", index=0),
    "cuda": types.SimpleNamespace(type="cuda", index=0),
    "cpu": types.SimpleNamespace(type="cpu", index=0),
}


class _FakeDevTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting a custom ``device.type`` (no GPU)."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, dev_type: str = "mps") -> _FakeDevTensor:
        obj = data.as_subclass(cls)
        obj._fake_dev_type = dev_type
        return obj

    @property
    def device(self) -> Any:  # type: ignore[override]
        dev_type = getattr(self, "_fake_dev_type", "mps")
        return _FAKE_DEVS[dev_type]

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return getattr(self, "_fake_dev_type", "mps") == "cuda"

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        dev_type = getattr(self, "_fake_dev_type", "mps")
        dev = kwargs.get("device")
        if dev is not None and getattr(dev, "type", None) == dev_type:
            kw = dict(kwargs)
            kw.pop("device", None)
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeDevTensor(out, dev_type=dev_type)
        return super().to(*args, **kwargs)


def _fake_mps(t: torch.Tensor) -> _FakeDevTensor:
    return _FakeDevTensor(t, dev_type="mps")


def _fake_cuda(t: torch.Tensor) -> _FakeDevTensor:
    return _FakeDevTensor(t, dev_type="cuda")


def _make_state(
    *,
    family: str = "esmfold2",
    n_blocks: int = 2,
    enable_frozen_bwd: bool = True,
    extractor: Any = None,
) -> Any:
    desc = types.SimpleNamespace(
        module_type="mock",
        resolve_source="mock",
        arch=types.SimpleNamespace(
            family=family,
            fingerprint=f"fp_{family}_{n_blocks}",
            n_blocks=n_blocks,
        ),
    )
    return types.SimpleNamespace(
        desc=desc,
        extractor=(lambda _m: {"w": 1}) if extractor is None else extractor,
        enable_frozen_bwd=enable_frozen_bwd,
    )


def _mock_mps_env(monkeypatch: pytest.MonkeyPatch, seen_mem: list[int] | None = None) -> None:
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)

    def _mem(n_bytes: int) -> dict[str, Any]:
        if seen_mem is not None:
            seen_mem.append(int(n_bytes))
        return {"fits": True}

    monkeypatch.setattr(_mps_dispatch, "check_memory_fit", _mem)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


# ---------------------------------------------------------------------------
# Gap 1A: MPS frozen-weight F+B convert dispatch & verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["esmfold2", "pair_only"])
@pytest.mark.parametrize(
    ("n_blocks", "n_passes", "expected_mult"),
    [(1, 1, 8), (4, 2, 14)],
)
def test_mps_frozen_bwd_dispatch_routes_and_scales_memory_estimate(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    n_blocks: int,
    n_passes: int,
    expected_mult: int,
) -> None:
    seen_mem: list[int] = []
    _mock_mps_env(monkeypatch, seen_mem=seen_mem)

    mod = nn.Linear(4, 4)
    for p in mod.parameters():
        p.requires_grad_(False)
    mod.eval()

    state = _make_state(family=kind, n_blocks=n_blocks, enable_frozen_bwd=True)
    calls: list[dict[str, Any]] = []

    def _runner(_desc: Any, got_kind: str, _cur_mod: Any, inp: dict[str, Any], **kw: Any) -> torch.Tensor:
        calls.append({"kind": got_kind, "n_passes": inp.get("_n_passes", 1), "kw": kw})
        return inp["z"] * 2.0

    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _runner)

    z_base = torch.randn((1, 4, 4, 2), dtype=torch.float32, requires_grad=True)
    z_mps = _fake_mps(z_base)
    inputs: dict[str, Any] = {"z": z_mps}
    if kind == "esmfold2":
        inputs["_n_passes"] = n_passes

    ok, out, reason = conv_mod._try_non_cuda_device_dispatch(
        state, kind, mod, inputs, primary_t=z_mps, grad_on=True
    )
    assert ok is True and reason == "ok"
    assert isinstance(out, torch.Tensor)
    expected_mult = max(8, n_blocks * (n_passes if kind == "esmfold2" else 1) + 6)
    expected_bytes = z_base.numel() * z_base.element_size() * expected_mult
    assert seen_mem == [expected_bytes]

    exp_calls = n_passes if kind == "esmfold2" else 1
    assert len(calls) == exp_calls
    for c in calls:
        assert c["kind"] == kind
        assert c["kw"] == {"state": state, "allow_frozen_input_grad": True}


@pytest.mark.parametrize(
    ("kind", "enable_frozen_bwd", "training", "z_req_grad", "trainable_param"),
    [
        ("esmfold2", False, False, True, False),
        ("pair_only", False, False, True, False),
        ("esmfold2", True, True, True, False),
        ("esmfold2", True, False, False, False),
        ("esmfold2", True, False, True, True),
        ("pairformer", True, False, True, False),
        ("msa_module", True, False, True, False),
    ],
)
def test_mps_frozen_bwd_declines_invalid_modes(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    enable_frozen_bwd: bool,
    training: bool,
    z_req_grad: bool,
    trainable_param: bool,
) -> None:
    _mock_mps_env(monkeypatch)
    mod = nn.Linear(4, 4)
    for p in mod.parameters():
        p.requires_grad_(trainable_param)
    mod.train(training)

    called = False

    def _runner(*_a: Any, **_kw: Any) -> torch.Tensor:
        nonlocal called
        called = True
        return torch.zeros(1)

    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _runner)
    state = _make_state(family=kind, n_blocks=1, enable_frozen_bwd=enable_frozen_bwd)
    z_mps = _fake_mps(torch.randn((1, 4, 4, 2), dtype=torch.float32, requires_grad=z_req_grad))

    ok, out, reason = conv_mod._try_non_cuda_device_dispatch(
        state, kind, mod, {"z": z_mps}, primary_t=z_mps, grad_on=True
    )
    assert ok is False and out is None
    assert reason == "mps_training_or_grad_disabled"
    assert called is False


def test_mps_inference_runner_backcompat_without_bwd_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_mps_env(monkeypatch)
    mod = nn.Identity().eval()
    state = _make_state(family="pair_only", n_blocks=1, enable_frozen_bwd=True)

    # Legacy 4-positional-arg stub without state/allow_frozen_input_grad.
    def _legacy_runner(_desc: Any, _kind: str, _cur_mod: Any, inp: dict[str, Any]) -> torch.Tensor:
        return inp["z"] + 1.0

    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _legacy_runner)
    z_mps = _fake_mps(torch.zeros((1, 4, 4, 2), dtype=torch.float32))
    ok, out, reason = conv_mod._try_non_cuda_device_dispatch(
        state, "pair_only", mod, {"z": z_mps}, primary_t=z_mps, grad_on=False
    )
    assert ok is True and reason == "ok"
    assert torch.allclose(out.as_subclass(torch.Tensor), torch.ones((1, 4, 4, 2)))


def test_mps_frozen_bwd_verify_preserves_grad_and_separates_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_mps_env(monkeypatch)

    orig_grad_states: list[bool] = []

    class _FakeEsmFold2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(2.0), requires_grad=False)

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            orig_grad_states.append(torch.is_grad_enabled())
            return z.as_subclass(torch.Tensor) * self.scale

    mod = _FakeEsmFold2().eval()
    st = conv_mod._ConvertedModuleState(
        path="trunk",
        mod_ref=weakref.ref(mod),
        saved_orig_forward=("cls", _FakeEsmFold2.forward),
        orig_forward_ref=lambda: _FakeEsmFold2.forward,
        desc=types.SimpleNamespace(
            module_type="mock",
            resolve_source="mock",
            arch=types.SimpleNamespace(family="esmfold2", fingerprint="fp_ef2_bwd", n_blocks=1),
        ),
        extractor=lambda m: {"scale": m.scale},
        arg_style="esmfold2",
        slab_op_flags=0,
        cache=None,  # type: ignore[arg-type]
        report_ref=None,
        verify=True,
        enable_frozen_bwd=True,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=inspect.signature(mod.forward),
    )
    assert conv_mod._install_wrapper(st) is True

    runner_kwargs: list[dict[str, Any]] = []

    def _runner(_desc: Any, _kind: str, cur_mod: nn.Module, inp: dict[str, Any], **kw: Any) -> torch.Tensor:
        runner_kwargs.append(dict(kw))
        return inp["z"].as_subclass(torch.Tensor) * cur_mod.scale

    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _runner)
    monkeypatch.setattr(conv_mod, "_record_native_hit", lambda *_a, **_kw: None)

    # 1. Inference call caches non_cuda_fwd.
    z_inf = _fake_mps(torch.randn((1, 4, 4, 2), dtype=torch.float32))
    with torch.no_grad():
        out_inf = mod.forward(z_inf)
    assert out_inf.requires_grad is False
    assert runner_kwargs[-1] == {}
    assert any(k[-1] == "non_cuda_fwd" for k in st.verified_keys)
    assert not any(k[-1] == "non_cuda_bwd" for k in st.verified_keys)

    # 2. Frozen-weight F+B call verifies separately under no_grad(), preserves grad_fn, leaves param.grad None.
    z_bwd = torch.randn((1, 4, 4, 2), dtype=torch.float32, requires_grad=True)
    out_bwd = mod.forward(_fake_mps(z_bwd))
    assert runner_kwargs[-1] == {"state": st, "allow_frozen_input_grad": True}
    assert orig_grad_states[-1] is False
    assert out_bwd.requires_grad is True
    assert out_bwd.grad_fn is not None
    assert any(k[-1] == "non_cuda_bwd" for k in st.verified_keys)
    assert mod.scale.grad is None

    loss = out_bwd.sum()
    loss.backward()
    assert z_bwd.grad is not None
    assert torch.allclose(z_bwd.grad, torch.full_like(z_bwd, 2.0))
    assert mod.scale.grad is None

    # 3. Second F+B call hits verified_keys cache (no extra orig_caller invocation).
    prev_orig_calls = len(orig_grad_states)
    z_bwd2 = torch.randn((1, 4, 4, 2), dtype=torch.float32, requires_grad=True)
    out_bwd2 = mod.forward(_fake_mps(z_bwd2))
    assert out_bwd2.requires_grad is True
    assert len(orig_grad_states) == prev_orig_calls


# ---------------------------------------------------------------------------
# Gap 2A: CUDA/CPU B > 1 batching, masks, extra bias decline, B-scaled tape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_type", ["cpu", "cuda", "mps"])
@pytest.mark.parametrize("kind", ["pairformer", "pair_only", "esmfold2"])
@pytest.mark.parametrize("pm_shape", [(4, 4, 4), (1, 4, 4), (4, 4)])
def test_supported_batch_and_masks_accepts_b4_all_devices(
    dev_type: str,
    kind: str,
    pm_shape: tuple[int, ...],
) -> None:
    z = _FakeDevTensor(torch.zeros((4, 4, 4, 8)), dev_type=dev_type)
    s = _FakeDevTensor(torch.zeros((4, 4, 8)), dev_type=dev_type) if kind == "pairformer" else None
    sm = _FakeDevTensor(torch.ones((4, 4)), dev_type=dev_type) if kind == "pairformer" else None
    pm = _FakeDevTensor(torch.ones(pm_shape), dev_type=dev_type)
    assert conv_mod._supported_batch_and_masks_for_call(kind, z, s=s, seq_mask=sm, pair_mask=pm) is True


def test_supported_batch_and_masks_rejects_invalid_cases() -> None:
    z_b4 = torch.zeros((4, 4, 4, 8))
    assert conv_mod._supported_batch_and_masks_for_call(
        "pair_only", torch.zeros((64, 4, 4, 8))
    ) is True
    assert conv_mod._supported_batch_and_masks_for_call("msa_module", z_b4) is False
    assert conv_mod._supported_batch_and_masks_for_call(
        "pair_only", torch.zeros((65, 4, 4, 8))
    ) is False
    assert conv_mod._supported_batch_and_masks_for_call(
        "pairformer", z_b4, s=torch.zeros((2, 4, 8))
    ) is False
    assert conv_mod._supported_batch_and_masks_for_call(
        "pair_only", z_b4, pair_mask=torch.ones((2, 4, 4))
    ) is False
    assert conv_mod._supported_batch_and_masks_for_call(
        "pair_only", z_b4, m=torch.zeros((4, 2, 4, 8))
    ) is False
    assert conv_mod._supported_batch_and_masks_for_call(
        "pair_only", z_b4, msa_mask=torch.ones((4, 2, 4))
    ) is False


def test_promote_pair_only_mask_batched_and_1d() -> None:
    z = torch.zeros((4, 5, 5, 8), dtype=torch.float32)
    pm_bl = torch.tensor([[1, 1, 1, 0, 0]] * 4, dtype=torch.bool)
    out_bl = conv_mod._promote_pair_only_mask(pm_bl, z, target_dtype=z.dtype)
    assert tuple(out_bl.shape) == (4, 5, 5)
    assert out_bl.dtype == z.dtype
    assert bool(out_bl[0, 0, 2].item() == 1.0 and out_bl[0, 0, 3].item() == 0.0)

    pm_l = torch.tensor([1, 1, 0, 0, 0], dtype=torch.bool)
    out_l = conv_mod._promote_pair_only_mask(pm_l, z, target_dtype=z.dtype)
    assert tuple(out_l.shape) == (1, 5, 5)
    assert out_l.dtype == z.dtype
    assert bool(out_l[0, 0, 1].item() == 1.0 and out_l[0, 0, 2].item() == 0.0)
    # Idempotency even when B == L (no double promotion of [1, L, L]).
    z_eq = torch.zeros((4, 4, 4, 8), dtype=torch.float32)
    out_eq1 = conv_mod._promote_pair_only_mask(torch.tensor([1, 1, 1, 0], dtype=torch.float32), z_eq, target_dtype=z_eq.dtype)
    out_eq2 = conv_mod._promote_pair_only_mask(out_eq1, z_eq, target_dtype=z_eq.dtype)
    assert tuple(out_eq1.shape) == (1, 4, 4) and torch.equal(out_eq1, out_eq2)


def test_cuda_wrapper_declines_batched_extra_single_attn_bias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeProtenixPf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(
            self,
            s: torch.Tensor,
            z: torch.Tensor,
            seq_mask: torch.Tensor | None = None,
            pair_mask: torch.Tensor | None = None,
            extra_attn_bias: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return s, z

    monkeypatch.setattr(conv_mod, "_pairformer_extra_attn_bias_kwarg", lambda: "extra_single_attn_bias")
    monkeypatch.setattr(conv_mod, "_detect_arch_id_for_device", lambda _d: 89)

    mod = _FakeProtenixPf().eval()
    st = conv_mod._ConvertedModuleState(
        path="pf",
        mod_ref=weakref.ref(mod),
        saved_orig_forward=("cls", _FakeProtenixPf.forward),
        orig_forward_ref=lambda: _FakeProtenixPf.forward,
        desc=types.SimpleNamespace(
            module_type="mock",
            resolve_source="mock",
            arch=types.SimpleNamespace(family="pairformer", fingerprint="fp_pf_eb", n_blocks=1),
        ),
        extractor=lambda _m: {},
        arg_style="protenix_pf",
        slab_op_flags=0,
        cache=None,  # type: ignore[arg-type]
        report_ref=None,
        verify=False,
        enable_frozen_bwd=True,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=inspect.signature(mod.forward),
    )
    assert conv_mod._install_wrapper(st) is True

    s_b2 = _fake_cuda(torch.zeros((2, 4, 8), dtype=torch.bfloat16))
    z_b2 = _fake_cuda(torch.zeros((2, 4, 4, 8), dtype=torch.bfloat16))
    eb_b2 = _fake_cuda(torch.zeros((4, 4), dtype=torch.bfloat16))
    _ = mod.forward(s_b2, z_b2, extra_attn_bias=eb_b2)
    assert st.last_fallback_reason == "extra_single_attn_bias_batched_unsupported"


def test_estimate_tape_bytes_and_budget_scale_with_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arch = conv_mod.ArchitectureDescriptor(
        family="esmfold2",
        dialect="esmfold2",
        model_kind=int(torch_ops.ModelKind.ESMFOLD2),
        n_blocks=4,
        C_z=256,
        C_mid=256,
        C_s=0,
        op_flags=int(torch_ops.OpFlag.SKIP_TRIATTN | torch_ops.OpFlag.TRANS_SWIGLU),
    )
    z1 = torch.zeros((1, 16, 16, 256), dtype=torch.float32)
    z2 = torch.zeros((2, 16, 16, 256), dtype=torch.float32)
    z4 = torch.zeros((4, 16, 16, 256), dtype=torch.float32)

    t1 = conv_mod._estimate_tape_bytes(arch, {"z": z1})
    t2 = conv_mod._estimate_tape_bytes(arch, {"z": z2})
    t4 = conv_mod._estimate_tape_bytes(arch, {"z": z4})
    assert t1 > 0 and t1 % 256 == 0
    assert t2 == 2 * t1
    assert t4 == 4 * t1

    # Explicit budget fits B=1 but rejects B=4.
    budget_gb = (2.0 * t1) / (1024.0 ** 3)
    assert conv_mod._tape_fits_budget(arch, {"z": z1}, budget_gb) is True
    assert conv_mod._tape_fits_budget(arch, {"z": z4}, budget_gb) is False

    # Verify _run_native_dispatch passes B-scaled min_t0_bytes (no double division).
    seen_min_t0: list[int] = []
    orig_resolve = torch_ops.resolve_pf_vram_budget_bytes

    def _spy_resolve(budget: Any, dev: Any, **kw: Any) -> int:
        seen_min_t0.append(int(kw.get("min_t0_bytes", 0)))
        return orig_resolve(budget, dev, **kw)

    monkeypatch.setattr(conv_mod, "resolve_pf_vram_budget_bytes", _spy_resolve)
    mod = _SyntheticEsmFold2(c_z=256, n_blocks=1).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    rep = conv_mod.convert(mod, mode="exact", verify=False)
    assert len(rep.converted) == 1
    z_run = torch.randn((4, 4, 4, 256), dtype=torch.float32, requires_grad=True)
    _ = mod(z_run)
    expected_t0_b4 = torch_ops._compute_pf_t0_tape_bytes(
        num_blocks=1, seq_len=4, c_z=256, c_s=0, has_single=False, b_samples=4
    )
    assert seen_min_t0[-1] == expected_t0_b4


# ---------------------------------------------------------------------------
# End-to-end CPU convert() parity on synthetic frozen ESMFold2 C_z=256
# ---------------------------------------------------------------------------


class _SynthTriMul(nn.Module):
    def __init__(self, c_z: int, *, outgoing: bool) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.LayerNorm(c_z)
        self.norm_out = nn.LayerNorm(c_z)
        self.proj_a_in = nn.Linear(c_z, c_z, bias=False)
        self.proj_b_in = nn.Linear(c_z, c_z, bias=False)
        self.proj_a_gate = nn.Linear(c_z, c_z, bias=False)
        self.proj_b_gate = nn.Linear(c_z, c_z, bias=False)
        self.proj_out = nn.Linear(c_z, c_z, bias=False)
        self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        zf = self.norm_in(z.float())
        a = self.proj_a_in(zf) * torch.sigmoid(self.proj_a_gate(zf))
        b = self.proj_b_in(zf) * torch.sigmoid(self.proj_b_gate(zf))
        if pair_mask is not None:
            pm = pair_mask.float()
            if pm.ndim == 1:
                pm = pm.unsqueeze(-1) * pm.unsqueeze(-2)
            elif pm.ndim == 2 and zf.ndim == 4 and tuple(pm.shape) == (int(zf.shape[0]), int(zf.shape[-2])):
                pm = pm.unsqueeze(-1) * pm.unsqueeze(-2)
            if pm.ndim == zf.ndim - 2:
                pm = pm.unsqueeze(0)
            pm = pm.unsqueeze(-1)
            a = a * pm
            b = b * pm
        if self.outgoing:
            tri = torch.einsum("...ikc,...jkc->...ijc", a, b)
        else:
            tri = torch.einsum("...kic,...kjc->...ijc", a, b)
        tri = self.norm_out(tri)
        return self.proj_out(tri) * torch.sigmoid(self.proj_out_gate(zf))


class _SynthSwiGLU(nn.Module):
    def __init__(self, c_z: int, factor: int = 2) -> None:
        super().__init__()
        h = c_z * factor
        self.norm = nn.LayerNorm(c_z)
        self.fc1 = nn.Linear(c_z, h, bias=False)
        self.fc2 = nn.Linear(c_z, h, bias=False)
        self.fc3 = nn.Linear(h, c_z, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zf = self.norm(z.float())
        return self.fc3(F.silu(self.fc1(zf)) * self.fc2(zf))


class _SyntheticEsmFold2Block(nn.Module):
    def __init__(self, c_z: int = 256) -> None:
        super().__init__()
        self.tri_mul_out = _SynthTriMul(c_z, outgoing=True)
        self.tri_mul_in = _SynthTriMul(c_z, outgoing=False)
        self.transition_z = _SynthSwiGLU(c_z, factor=2)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        zf = z.float()
        zf = zf + self.tri_mul_out(zf, pair_mask)
        zf = zf + self.tri_mul_in(zf, pair_mask)
        zf = zf + self.transition_z(zf)
        return zf.to(dtype=z.dtype)


class _SyntheticEsmFold2(nn.Module):
    def __init__(self, c_z: int = 256, n_blocks: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_SyntheticEsmFold2Block(c_z) for _ in range(n_blocks)])

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        cur = z
        for blk in self.layers:
            cur = blk(cur, pair_mask)
        return cur


@pytest.mark.parametrize("bsz", [1, 2, 4])
def test_convert_esmfold2_cpu_batched_inference_and_frozen_bwd_parity(bsz: int) -> None:
    torch.manual_seed(42 + bsz)
    ref_mod = _SyntheticEsmFold2(c_z=256, n_blocks=1).eval()
    for p in ref_mod.parameters():
        p.requires_grad_(False)

    conv_mod_inst = _SyntheticEsmFold2(c_z=256, n_blocks=1).eval()
    conv_mod_inst.load_state_dict(ref_mod.state_dict())
    for p in conv_mod_inst.parameters():
        p.requires_grad_(False)

    rep = conv_mod.convert(conv_mod_inst, mode="exact", verify=True)
    assert len(rep.converted) == 1
    assert rep.converted[0].arch.family == "esmfold2"

    # 1. Inference parity (no_grad) + dispatch hit counter delta (zero CUDA hits on CPU).
    z0 = torch.randn((bsz, 4, 4, 256), dtype=torch.float32) * 0.1
    pm = torch.ones((bsz, 4, 4), dtype=torch.float32)
    hits_before = rep.stats()["native_hits"]
    with torch.no_grad():
        ref_out = ref_mod(z0, pm)
        got_out = conv_mod_inst(z0, pm)
    assert rep.stats()["native_hits"] == hits_before + 1
    assert rep.cuda_dispatch_hits == 0
    assert rep.fallback_hits == 0
    assert rep.stats()["modules"][""]["verify_status"] == "passed"
    assert _cos_sim(ref_out, got_out) >= 0.9999

    # 2. Frozen-weight F+B parity (z.requires_grad=True) + zero param.grad.
    z_ref = z0.clone().requires_grad_(True)
    z_got = z0.clone().requires_grad_(True)
    dz_seed = torch.randn_like(z0)
    hits_before_bwd = rep.stats()["native_hits"]
    ref_bwd_out = ref_mod(z_ref, pm)
    got_bwd_out = conv_mod_inst(z_got, pm)
    assert rep.stats()["native_hits"] == hits_before_bwd + 1
    assert rep.fallback_hits == 0
    assert _cos_sim(ref_bwd_out, got_bwd_out) >= 0.9999

    (ref_bwd_out * dz_seed).sum().backward()
    (got_bwd_out * dz_seed).sum().backward()
    assert z_ref.grad is not None and z_got.grad is not None
    assert _cos_sim(z_ref.grad, z_got.grad) >= 0.9995
    assert all(p.grad is None for p in conv_mod_inst.parameters())


# ---------------------------------------------------------------------------
# Wave 1.5 surgical audit regressions (Audits #1, #3, #5, #6, #8, #9, #10)
# ---------------------------------------------------------------------------


def test_single_apb_ref_batched_extra_attn_bias_no_cross_lane_leak() -> None:
    torch.manual_seed(7)
    bsz, seq_len, h_s, d_s = 2, 4, 2, 4
    c_s, c_z = h_s * d_s, 8
    prefix = "b0.apb"
    weights = {
        f"{prefix}.ln_s.w": torch.ones(c_s),
        f"{prefix}.ln_s.b": torch.zeros(c_s),
        f"{prefix}.ln_z.w": torch.ones(c_z),
        f"{prefix}.ln_z.b": torch.zeros(c_z),
        f"{prefix}.q.w": torch.randn(c_s, c_s) * 0.2,
        f"{prefix}.k.w": torch.randn(c_s, c_s) * 0.2,
        f"{prefix}.v.w": torch.randn(c_s, c_s) * 0.2,
        f"{prefix}.g.w": torch.randn(c_s, c_s) * 0.2,
        f"{prefix}.o.w": torch.randn(c_s, c_s) * 0.2,
        f"{prefix}.z.w": torch.randn(h_s, c_z) * 0.2,
    }
    s = torch.randn((bsz, seq_len, c_s))
    z = torch.randn((bsz, seq_len, seq_len, c_z))
    sm = torch.ones((bsz, seq_len))
    eb = torch.randn((bsz, seq_len, seq_len)) * 1.5
    eb_pert = eb.clone()
    eb_pert[1] = eb_pert[1] + 5.0

    kw = dict(h_s=h_s, d_s=d_s, eps=1e-5, has_offset=False, attn_mask_bias=-1e9, precomputed_bias=False, use_adaln=False)
    out_batched = torch_ops._apb_ref(s, z, sm, weights, prefix, extra_single_attn_bias=eb, **kw)
    out_pert = torch_ops._apb_ref(s, z, sm, weights, prefix, extra_single_attn_bias=eb_pert, **kw)
    assert torch.allclose(out_batched[0], out_pert[0], atol=1e-6, rtol=1e-6)

    for b in range(bsz):
        out_3d = torch_ops._apb_ref(
            s[b : b + 1], z[b : b + 1], sm[b : b + 1], weights, prefix,
            extra_single_attn_bias=eb[b : b + 1], **kw,
        )
        out_2d = torch_ops._apb_ref(
            s[b : b + 1], z[b : b + 1], sm[b : b + 1], weights, prefix,
            extra_single_attn_bias=eb[b], **kw,
        )
        assert torch.allclose(out_batched[b], out_3d[0], atol=1e-6, rtol=1e-6)
        assert torch.allclose(out_batched[b], out_2d[0], atol=1e-6, rtol=1e-6)


def test_slice_verify_inputs_and_verify_true_1d_mask_b2_l65() -> None:
    z = torch.zeros((2, 65, 65, 8))
    pm_1d = torch.arange(65, dtype=torch.float32)
    pm_bl = torch.arange(2 * 65, dtype=torch.float32).reshape(2, 65)
    pm_2d = torch.arange(65 * 65, dtype=torch.float32).reshape(65, 65)
    pm_3d = torch.arange(2 * 65 * 65, dtype=torch.float32).reshape(2, 65, 65)

    s1, flag1 = conv_mod._slice_verify_inputs("pair_only", {"z": z, "pair_mask": pm_1d}, start_offset=5, slice_seq_len=32)
    assert flag1 is True and tuple(s1["pair_mask"].shape) == (32,)
    assert torch.equal(s1["pair_mask"], pm_1d[5:37])

    sbl, flag_bl = conv_mod._slice_verify_inputs("pair_only", {"z": z, "pair_mask": pm_bl}, start_offset=5, slice_seq_len=32)
    assert flag_bl is True and tuple(sbl["pair_mask"].shape) == (2, 32)
    assert torch.equal(sbl["pair_mask"], pm_bl[:, 5:37])

    s2, flag2 = conv_mod._slice_verify_inputs("pair_only", {"z": z, "pair_mask": pm_2d}, start_offset=5, slice_seq_len=32)
    assert flag2 is True and tuple(s2["pair_mask"].shape) == (32, 32)
    assert torch.equal(s2["pair_mask"], pm_2d[5:37, 5:37])

    s3, flag3 = conv_mod._slice_verify_inputs("pair_only", {"z": z, "pair_mask": pm_3d}, start_offset=5, slice_seq_len=32)
    assert flag3 is True and tuple(s3["pair_mask"].shape) == (2, 32, 32)
    assert torch.equal(s3["pair_mask"], pm_3d[:, 5:37, 5:37])

    torch.manual_seed(123)
    mod = _SyntheticEsmFold2(c_z=256, n_blocks=1).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    rep = conv_mod.convert(mod, mode="exact", verify=True)
    assert len(rep.converted) == 1
    z_l65 = torch.randn((2, 65, 65, 256), dtype=torch.float32) * 0.05
    pm_shared = torch.ones((65,), dtype=torch.float32)
    pm_shared[60:] = 0.0
    with torch.no_grad():
        out = mod(z_l65, pm_shared)
    assert tuple(out.shape) == (2, 65, 65, 256)
    assert rep.fallback_hits == 0
    assert rep.stats()["modules"][""]["verify_status"] == "passed"


def test_estimate_tape_bytes_and_dispatch_budget_multipass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arch = conv_mod.ArchitectureDescriptor(
        family="esmfold2",
        dialect="esmfold2",
        model_kind=int(torch_ops.ModelKind.ESMFOLD2),
        n_blocks=2,
        C_z=256,
        C_mid=256,
        C_s=0,
        op_flags=int(torch_ops.OpFlag.SKIP_TRIATTN | torch_ops.OpFlag.TRANS_SWIGLU),
    )
    z = torch.zeros((2, 16, 16, 256), dtype=torch.float32)
    t1 = conv_mod._estimate_tape_bytes(arch, {"z": z, "_n_passes": 1})
    t2 = conv_mod._estimate_tape_bytes(arch, {"z": z, "_n_passes": 2})
    assert t2 == 2 * t1

    budget_gb = (1.5 * t1) / (1024.0 ** 3)
    assert conv_mod._tape_fits_budget(arch, {"z": z, "_n_passes": 1}, budget_gb) is True
    assert conv_mod._tape_fits_budget(arch, {"z": z, "_n_passes": 2}, budget_gb) is False

    seen_min_t0: list[int] = []
    seen_pass_budgets: list[int] = []
    orig_resolve = torch_ops.resolve_pf_vram_budget_bytes
    fixed_total_budget = 2 * t1 + 4096

    def _spy_resolve(budget: Any, dev: Any, **kw: Any) -> int:
        seen_min_t0.append(int(kw.get("min_t0_bytes", 0)))
        _ = orig_resolve(budget, dev, **kw)
        return fixed_total_budget

    orig_pf_fwd = torch.ops.ariax_formers.pairformer_fwd

    def _spy_pf_fwd(*a: Any, **kw: Any) -> Any:
        seen_pass_budgets.append(int(a[-1]))
        return orig_pf_fwd(*a, **kw)

    monkeypatch.setattr(conv_mod, "resolve_pf_vram_budget_bytes", _spy_resolve)
    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _spy_pf_fwd)

    class _RecycledEsmFold2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_SyntheticEsmFold2Block(256)])

        def forward(
            self,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None = None,
            no_recycles: int | None = None,
        ) -> torch.Tensor:
            cur = z
            for _ in range((no_recycles or 0) + 1):
                for blk in self.layers:
                    cur = blk(cur, pair_mask)
            return cur

    mod = _RecycledEsmFold2().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    rep = conv_mod.convert(mod, mode="exact", verify=False)
    assert len(rep.converted) == 1
    z_run = torch.randn((1, 4, 4, 256), dtype=torch.float32, requires_grad=True)
    _ = mod(z_run, no_recycles=1)
    assert rep.fallback_hits == 0

    expected_single_t0 = torch_ops._compute_pf_t0_tape_bytes(
        num_blocks=1, seq_len=4, c_z=256, c_s=0, has_single=False, b_samples=1
    )
    assert seen_min_t0[-1] == 2 * expected_single_t0
    assert seen_pass_budgets == [fixed_total_budget // 2, fixed_total_budget // 2]


def test_estimate_pf_scratch_bytes_scales_out_bytes_with_batch() -> None:
    arch_pf = conv_mod.ArchitectureDescriptor(
        family="pairformer",
        dialect="boltz2",
        model_kind=int(torch_ops.ModelKind.BOLTZ2),
        n_blocks=2,
        C_z=256,
        C_mid=256,
        C_s=128,
        H_tri=8,
        D_tri=32,
        H_s=4,
        D_s=32,
        op_flags=int(torch_ops.OpFlag.SINGLE_APB),
    )
    z1 = torch.zeros((1, 16, 16, 256), dtype=torch.float32)
    z4 = torch.zeros((4, 16, 16, 256), dtype=torch.float32)
    s1 = torch.zeros((1, 16, 128), dtype=torch.float32)
    s4 = torch.zeros((4, 16, 128), dtype=torch.float32)
    out1, fwd1, bwd1 = conv_mod._estimate_pf_scratch_bytes(arch_pf, {"z": z1, "s": s1})
    out4, fwd4, bwd4 = conv_mod._estimate_pf_scratch_bytes(arch_pf, {"z": z4, "s": s4})
    assert out4 == 4 * out1
    assert fwd4 == fwd1
    assert bwd4 == bwd1


def test_convert_esmfold2_cpu_padded_seq_mask_no_decline() -> None:
    torch.manual_seed(99)
    ref_mod = _SyntheticEsmFold2(c_z=256, n_blocks=1).eval()
    for p in ref_mod.parameters():
        p.requires_grad_(False)
    conv_inst = _SyntheticEsmFold2(c_z=256, n_blocks=1).eval()
    conv_inst.load_state_dict(ref_mod.state_dict())
    for p in conv_inst.parameters():
        p.requires_grad_(False)

    rep = conv_mod.convert(conv_inst, mode="exact", verify=False)
    z0 = torch.randn((2, 5, 5, 256), dtype=torch.float32) * 0.1
    pm_bl = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.float32)
    pm_l = torch.tensor([1, 1, 1, 0, 0], dtype=torch.float32)

    with torch.no_grad():
        for pm in (pm_bl, pm_l):
            hits_before = rep.stats()["native_hits"]
            ref_out = ref_mod(z0, pm)
            got_out = conv_inst(z0, pm)
            assert rep.stats()["native_hits"] == hits_before + 1
            assert rep.fallback_hits == 0
            assert _cos_sim(ref_out, got_out) >= 0.9999

    # Non-separable 2D hole mask still declines.
    pm_hole = torch.ones((2, 5, 5), dtype=torch.float32)
    pm_hole[0, 1, 2] = 0.0
    with torch.no_grad():
        _ = conv_inst(z0, pm_hole)
    assert rep.fallback_hits == 1
    assert rep.stats()["modules"][""]["last_fallback_reason"] == "non_separable_2d_mask"


def test_convert_esmfold2_pair_states_kwarg_dispatch() -> None:
    class _PairStatesTrunk(nn.Module):
        def __init__(self, c_z: int = 256) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_SyntheticEsmFold2Block(c_z)])

        def forward(self, pair_states: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            cur = pair_states
            for blk in self.layers:
                cur = blk(cur, pair_mask)
            return cur

    torch.manual_seed(77)
    ref_mod = _PairStatesTrunk().eval()
    for p in ref_mod.parameters():
        p.requires_grad_(False)
    conv_inst = _PairStatesTrunk().eval()
    conv_inst.load_state_dict(ref_mod.state_dict())
    for p in conv_inst.parameters():
        p.requires_grad_(False)

    rep = conv_mod.convert(conv_inst, mode="exact", verify=True)
    assert len(rep.converted) == 1
    z0 = torch.randn((2, 4, 4, 256), dtype=torch.float32) * 0.1
    pm = torch.ones((2, 4, 4), dtype=torch.float32)
    with torch.no_grad():
        ref_out = ref_mod(pair_states=z0, pair_mask=pm)
        got_out = conv_inst(pair_states=z0, pair_mask=pm)
    assert rep.stats()["native_hits"] == 1
    assert rep.fallback_hits == 0
    assert rep.stats()["modules"][""]["verify_status"] == "passed"
    assert _cos_sim(ref_out, got_out) >= 0.9999


def test_multipass_cuda_tape_preflight_divides_budget_and_scales_retained_tapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_tape_fits_budget queries per-pass budget and multiplies retained bwd_tape_bytes by n_passes."""
    class _FakeCudaTensor:
        dtype = torch.bfloat16
        shape = (1, 128, 128, 256)
        ndim = 4
        device = torch.device("cuda", 0)

        def numel(self) -> int:
            return 128 * 128 * 256

    arch = conv_mod.ArchitectureDescriptor(
        family="esmfold2",
        dialect="esmfold2",
        model_kind=int(ModelKind.ESMFOLD2),
        n_blocks=1,
        C_z=256,
        C_mid=256,
        C_s=0,
        C_m=0,
        H_tri=0,
        D_tri=0,
        H_s=0,
        D_s=0,
        pair_trans_hidden=1024,
        single_trans_hidden=0,
        trans_factor=4,
        eps=1e-5,
        attn_mask_bias=-1e6,
        norm_has_offset=True,
        op_flags=int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU),
        fingerprint="test_multipass",
    )
    queried_budgets: list[int] = []
    # Available VRAM = 90 MiB; per-pass tape = 40 MiB -> 2 passes retain 80 MiB + ~20 MiB scratch > 90 MiB!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 20, 1024 << 20))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)
    monkeypatch.setattr(conv_mod, "_detect_arch_id_for_device", lambda _dev: 120)
    monkeypatch.setattr(conv_mod._torch_ops, "_maybe_cuda_ext", lambda _t: object())
    monkeypatch.setattr(conv_mod, "resolve_pf_vram_budget_bytes", lambda *_a, **_k: 200 << 20)

    def _fake_query(*_a: Any, **kw: Any) -> dict[str, int]:
        queried_budgets.append(int(kw["vram_budget_bytes"]))
        return {
            "bwd_tape_bytes": 40 << 20,
            "fwd_scratch_bytes": 10 << 20,
            "cublas_ws_bytes": 8 << 20,
        }

    monkeypatch.setattr(conv_mod._torch_ops, "query_pairformer_sizes", _fake_query)
    monkeypatch.setattr(conv_mod, "_estimate_pf_scratch_bytes", lambda *_a, **_k: (4 << 20, 10 << 20, 10 << 20))

    # 1 pass: 40 + 4 + 10 + 32 = 86 MiB <= 90 MiB -> fits.
    assert conv_mod._tape_fits_budget(arch, {"z": _FakeCudaTensor(), "_n_passes": 1}, "auto") is True
    assert queried_budgets[-1] == (200 << 20)

    # 2 passes: queries budget // 2 (= 100 MiB) and accounts for 2 * 40 MiB = 80 MiB retained tape -> 126 MiB > 90 MiB!
    assert conv_mod._tape_fits_budget(arch, {"z": _FakeCudaTensor(), "_n_passes": 2}, "auto") is False
    assert queried_budgets[-1] == (100 << 20)


def test_convert_mps_batched_shared_1d_mask_promoted_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared [L] residue mask on batched [B, L, L, C] MPS call reaches dispatch_converted_module as [1, L, L] without B == L double-promotion."""
    mod = _SyntheticEsmFold2(c_z=256, n_blocks=1).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    rep = conv_mod.convert(mod, mode="exact", verify=False)
    assert len(rep.converted) == 1

    seen_masks: list[tuple[tuple[int, ...], list[int]]] = []

    def _fake_runner(_desc: Any, _kind: str, _mod: Any, mps_inputs: Mapping[str, Any], **_kw: Any):
        pm = mps_inputs.get("pair_mask")
        z_in = mps_inputs["z"]
        assert isinstance(pm, torch.Tensor)
        bsz = int(z_in.shape[0])
        pm_exp = pm.expand(bsz, -1, -1) if (pm.ndim == 3 and int(pm.shape[0]) == 1) else pm
        lane_sums = [int(pm_exp[b].sum().item()) for b in range(bsz)]
        seen_masks.append((tuple(pm.shape), lane_sums))
        return z_in

    monkeypatch.setattr(_mps_dispatch, "mps_enabled", lambda: True)
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    monkeypatch.setattr(_mps_dispatch, "check_memory_fit", lambda *_a, **_kw: {"fits": True})
    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _fake_runner)

    mask_1d = _FakeDevTensor(torch.tensor([1, 1, 1, 0], dtype=torch.float32), dev_type="mps")
    for bsz in (2, 4):  # Includes ambiguous B == L == 4 case!
        z = _FakeDevTensor(torch.randn((bsz, 4, 4, 256), dtype=torch.float32), dev_type="mps")
        with torch.no_grad():
            out = mod(z, mask_1d)
        assert tuple(out.shape) == (bsz, 4, 4, 256)
    assert seen_masks == [((1, 4, 4), [9, 9]), ((1, 4, 4), [9, 9, 9, 9])]
    assert rep.fallback_hits == 0
