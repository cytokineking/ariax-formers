# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU-only regression tests for Wave 6 Track B: MPS reference-slab escape prevention.

Verifies without touching any GPU / Metal device:
  1. ``torch/ops.py`` defensive MPS firewall rejects ref-slab pack/unpack and
     Python reference fallbacks on MPS while keeping CPU reference paths intact.
  2. N2: ``torch/convert.py`` specialized BoltzGen wrappers decline MPS before
     verification or reference execution.
  3. P0-1a/b/c: ``mol1``, ``bioemu2``, ``promera2`` route eligible MPS calls
     natively via ``_mps_dispatch.dispatch_plugin_pair_stack`` and decline
     ineligible calls once with zero ref-slab escape.
  4. P0-1d/e & P2-1: ``esmfold2`` routes eligible DiffusionTransformer calls
     via ``dispatch_plugin_diff_transformer``, declines AtomSWA before mask
     conversion/modulation/slab packing, and emits P2-1 early decline telemetry.
  5. N1: ``hf_esmfold.accelerate_hf_esm2`` gates MPS before fast-plan/slab
     lookup, routes exact GELU+bias+no-QK-LN stacks via ``esmc_stack_fwd``,
     and declines unsupported requests cleanly.
"""
from __future__ import annotations

import importlib
import inspect
import threading
import types
import weakref
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import backends as afm_backends
from ariax_formers.core.contract import (
    get_dispatch_stats,
    reset_dispatch_stats,
)
from ariax_formers.metal import _mps_dispatch
from ariax_formers.plugins import (
    bioemu2 as bioemu2_plugin,
    esmfold2 as ef2_plugin,
    hf_esmfold as hf_esmfold_plugin,
    mol1 as mol1_plugin,
    promera2 as promera2_plugin,
)
from ariax_formers.torch import ops as torch_ops

torch_convert = importlib.import_module("ariax_formers.torch.convert")


class _MockMpsTensor(torch.Tensor):
    """CPU-backed Tensor subclass advertising ``device.type == 'mps'`` without GPU."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> "_MockMpsTensor":
        return data.as_subclass(cls)

    @property
    def device(self) -> Any:  # type: ignore[override]
        return types.SimpleNamespace(type="mps")

    @property
    def is_mps(self) -> bool:  # type: ignore[override]
        return True

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return False

    @classmethod
    def __torch_function__(cls, func: Any, types_arg: Any, args: Any = (), kwargs: Any = None) -> Any:
        # Unwrap to CPU tensor for safe local CPU ops inside mocks while preserving
        # _MockMpsTensor when explicitly passed into plugin guards.
        def _unwrap(x: Any) -> Any:
            if isinstance(x, _MockMpsTensor):
                return x.as_subclass(torch.Tensor)
            if isinstance(x, list):
                return [_unwrap(v) for v in x]
            if isinstance(x, tuple):
                return tuple(_unwrap(v) for v in x)
            return x

        if kwargs is None:
            kwargs = {}
        out = super().__torch_function__(func, tuple(torch.Tensor if t is cls else t for t in types_arg), _unwrap(args), _unwrap(kwargs))
        if isinstance(out, torch.Tensor) and (
            func in (
                torch.Tensor.contiguous,
                torch.Tensor.unsqueeze,
                torch.Tensor.squeeze,
                torch.Tensor.expand,
                torch.Tensor.to,
                torch.stack,
                torch.Tensor.detach,
                F.linear,
                torch._C._nn.linear,
            )
            or getattr(func, "__name__", "") in ("linear", "addmm", "matmul")
        ):
            # Preserve float32 mask/tensor simulation on MPS for ops we pass down.
            return _MockMpsTensor(out)
        return out


def _mps(t: torch.Tensor) -> _MockMpsTensor:
    return _MockMpsTensor(t)


def _forbid_ref_slab(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    hits: list[str] = []

    def _boom(name: str):
        def _fn(*_a: Any, **_kw: Any) -> Any:
            hits.append(name)
            raise AssertionError(f"Unexpected reference-slab call: {name}")

        return _fn

    for name in (
        "pack_pairformer_slab",
        "pack_esmc_slab",
        "pack_ref_slab",
        "unpack_ref_slab",
        "_run_pairformer_ref",
        "_run_diff_transformer_ref",
        "_run_esmc_ref",
        "_atom_transformer_ref",
        "_atom_swa_transformer_ref",
    ):
        if hasattr(torch_ops, name):
            monkeypatch.setattr(torch_ops, name, _boom(name))
    return hits


def _set_mps_auto_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "auto")
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "0")


def _set_mps_metal_on(monkeypatch: pytest.MonkeyPatch, *, with_esmc_ext: bool = False) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "0")
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    if with_esmc_ext:
        stub = types.SimpleNamespace(esmc_stack_fwd=object())
        monkeypatch.setattr(_mps_dispatch, "_get_ext", lambda **_kw: stub)


@pytest.fixture(autouse=True)
def _clean_telemetry() -> Any:
    reset_dispatch_stats()
    yield
    reset_dispatch_stats()


# ---------------------------------------------------------------------------
# 1. torch/ops.py defensive MPS firewall
# ---------------------------------------------------------------------------


def test_ops_mps_ref_slab_firewall_and_cpu_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mps_dev = types.SimpleNamespace(type="mps")
    cpu_slab = torch_ops.pack_ref_slab({"w": torch.ones(2, 2)}, model_kind=1, op_flags=0, n_blocks=1, device="cpu")
    _, unpacked = torch_ops.unpack_ref_slab(cpu_slab, device=torch.device("cpu"))
    assert torch.equal(unpacked["w"], torch.ones(2, 2))

    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pack_ref_slab({"w": torch.ones(2, 2)}, model_kind=1, op_flags=0, n_blocks=1, device=fake_mps_dev)
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.unpack_ref_slab(_mps(cpu_slab))
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.unpack_ref_slab(cpu_slab, device=fake_mps_dev)

    # Guard each op's direct fallback entry (without touching _maybe_cuda_ext).
    monkeypatch.setattr(torch_ops, "unpack_ref_slab", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unpack_ref_slab called")))
    monkeypatch.setattr(torch_ops, "_run_pairformer_ref", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_run_pairformer_ref called")))
    monkeypatch.setattr(torch_ops, "_run_diff_transformer_ref", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_run_diff_transformer_ref called")))
    monkeypatch.setattr(torch_ops, "_run_esmc_ref", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_run_esmc_ref called")))
    monkeypatch.setattr(torch_ops, "_atom_transformer_ref", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_atom_transformer_ref called")))
    monkeypatch.setattr(torch_ops, "_atom_swa_transformer_ref", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_atom_swa_transformer_ref called")))

    z = _mps(torch.zeros((1, 2, 2, 4), dtype=torch.float32))
    s = _mps(torch.zeros((1, 2, 4), dtype=torch.float32))
    m = _mps(torch.zeros((1, 2, 2, 4), dtype=torch.float32))
    empty = _mps(torch.empty((0,), dtype=torch.float32))
    ws = _mps(torch.zeros((16,), dtype=torch.uint8))
    slab_m = _mps(cpu_slab)

    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pairformer_fwd._init_fn(
            s, z, empty, empty, slab_m, ws, 0, 0, 1, 4, 1, 4, 1, 4, 8, 8, 1e-5, -1e9, True, False
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pair_only_fwd._init_fn(
            z, empty, slab_m, ws, 0, 0, 1, 4, 1, 4, 8, 1e-5, True, False
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.msa_module_fwd._init_fn(
            m, z, empty, empty, slab_m, ws, 0, 0, 1, 4, 4, 1, 4, 1, 4, 8, 8, 1e-5, 1e-3, True, False
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.diff_transformer_fwd._init_fn(
            s, s, z, empty, slab_m, ws, 0, 0, 1, 1, 4, 8, 1e-5, -1e9, False
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.esmc_fwd._init_fn(
            s, _mps(torch.zeros((1, 2), dtype=torch.int32)), slab_m, ws, 1, 1, 8, 0, 0, False, False, 1.0, 10000.0, 1e-5, True, True, True
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops._atom_transformer_fwd_op._init_fn(
            s, s, z, empty, slab_m, ws, 0, 1, 1, 4
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops._atom_swa_transformer_fwd_op._init_fn(
            s, _mps(torch.zeros((1, 2, 24), dtype=torch.float32)), empty, empty, empty, slab_m, ws, 0, 1, 1, 4
        )


def test_ops_pack_helpers_reject_mps_before_packing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_ops, "pack_ref_slab", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("pack_ref_slab called")))
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pack_pairformer_slab(
            {},
            device=torch.device("mps"),
            model_kind=int(torch_ops.ModelKind.ESMFOLD2),
            op_flags=0,
            n_blocks=1,
            c_z=16,
            c_z_mid=8,
            c_s=0,
            c_m=0,
            h_tri=0,
            d_tri=0,
            h_s=0,
            d_s=0,
            h_m=0,
            d_m=0,
            trans_factor=2,
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pack_esmc_slab([{"w_qkv": torch.zeros(12, 4)}], device=torch.device("mps"), d_model=4, n_heads=1, ff_hidden=8)
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.bias_projection_pack_v2([{"z_proj_w": torch.zeros(2, 4)}], num_blocks=1, c_z=4, h_s=2, device=torch.device("mps"))


def test_ops_pack_helpers_reject_mps_input_weights_before_cpu_transfer() -> None:
    class _NoCpuMpsTensor(_MockMpsTensor):
        def cpu(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
            raise AssertionError("MPS weight copied to CPU before firewall check")

    mps_w = _NoCpuMpsTensor(torch.ones(2, 2))
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pack_ref_slab({"w": mps_w}, model_kind=1, op_flags=0, n_blocks=1, device="cpu")
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pack_ref_slab({"a": torch.ones(2, 2), "b": mps_w}, model_kind=1, op_flags=0, n_blocks=1)
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.pack_esmc_slab(
            [{"w_qkv": _NoCpuMpsTensor(torch.zeros(12, 4))}],
            device="cpu",
            d_model=4,
            n_heads=1,
            ff_hidden=8,
        )
    with pytest.raises(RuntimeError, match="reference slab fallback is disabled on MPS"):
        torch_ops.bias_projection_pack_v2(
            [{"z_proj_w": _NoCpuMpsTensor(torch.zeros(2, 4))}],
            num_blocks=1,
            c_z=4,
            h_s=2,
            device="cpu",
        )
    # CPU reference packing remains intact.
    ok_slab = torch_ops.pack_esmc_slab(
        [{"w_qkv": torch.zeros(12, 4)}], device="cpu", d_model=4, n_heads=1, ff_hidden=8
    )
    assert ok_slab.device.type == "cpu"


# ---------------------------------------------------------------------------
# 2. N2 — torch/convert.py specialized BoltzGen wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arg_style",
    ["bg_mini_trimul", "bg_cond_trans", "bg_miniformer", "bg_miniformer_noseq"],
)
def test_convert_boltzgen_specialized_wrappers_decline_mps(
    monkeypatch: pytest.MonkeyPatch,
    arg_style: str,
) -> None:
    orig_calls: list[str] = []

    class _DummyBG(nn.Module):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            orig_calls.append(arg_style)
            return ("orig_sentinel", len(args))

    mod = _DummyBG().eval()
    class _Report:
        native_dispatch_hits = 0
        cuda_dispatch_hits = 0
        mps_dispatch_hits = 0
        cpu_dispatch_hits = 0
        fallback_hits = 0

        def __init__(self) -> None:
            self.module_stats: dict[str, Any] = {}

    report = _Report()
    desc = types.SimpleNamespace(
        module_type="_DummyBG",
        resolve_source="mock",
        arch=types.SimpleNamespace(family=arg_style, fingerprint=f"fp_{arg_style}", n_blocks=1),
    )
    state = torch_convert._ConvertedModuleState(
        path="bg_mod",
        mod_ref=weakref.ref(mod),
        saved_orig_forward=("cls", _DummyBG.forward),
        orig_forward_ref=weakref.ref(_DummyBG.forward),
        desc=desc,
        extractor=lambda _m: {},
        arg_style=arg_style,
        slab_op_flags=0,
        cache=types.SimpleNamespace(),
        report_ref=weakref.ref(report),
        verify=True,
        enable_frozen_bwd=False,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=inspect.signature(mod.forward),
    )
    assert torch_convert._install_boltzgen_wrapper(state) is True

    for fn_name in (
        "_verify_boltzgen_first_use",
    ):
        monkeypatch.setattr(torch_convert, fn_name, lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError(f"{fn_name} called")))
    for op_name in (
        "boltzgen_mini_trimul_fwd",
        "boltzgen_cond_trans_fwd",
        "boltzgen_miniformer_fwd",
    ):
        monkeypatch.setattr(torch_ops, op_name, lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError(f"{op_name} called")))

    with torch.no_grad():
        if arg_style == "bg_mini_trimul":
            out = mod.forward(_mps(torch.zeros(1, 4, 4, 8)), _mps(torch.ones(1, 4, 4)))
        elif arg_style == "bg_cond_trans":
            out = mod.forward(_mps(torch.zeros(1, 4, 8)), _mps(torch.zeros(1, 4, 8)))
        elif arg_style == "bg_miniformer":
            out = mod.forward(
                _mps(torch.zeros(1, 4, 8)),
                _mps(torch.zeros(1, 4, 4, 8)),
                _mps(torch.ones(1, 4)),
                _mps(torch.ones(1, 4, 4)),
            )
        else:
            out = mod.forward(_mps(torch.zeros(1, 4, 4, 8)), _mps(torch.ones(1, 4, 4)))

    assert out[0] == "orig_sentinel"
    assert orig_calls == [arg_style]
    assert state.last_fallback_reason == "mps_unsupported"
    assert report.fallback_hits == 1
    assert report.native_dispatch_hits == 0
    stats = get_dispatch_stats()
    assert stats["total_dispatches"] == 0
    assert stats["declines"][f"torch.convert:{arg_style}:mps_unsupported"] == 1


# ---------------------------------------------------------------------------
# Minimal faithful module builders for plugins
# ---------------------------------------------------------------------------


class _FusedTriMul(nn.Module):
    def __init__(self, c_z: int, c_mid: int, direction: str) -> None:
        super().__init__()
        self.direction = direction
        self.mode = direction
        self.norm_in = nn.LayerNorm(c_z, bias=True, eps=1e-5)
        self.norm_out = nn.LayerNorm(c_mid, bias=True, eps=1e-5)
        self.p_in = nn.Linear(c_z, 2 * c_mid, bias=False)
        self.g_in = nn.Linear(c_z, 2 * c_mid, bias=False)
        self.p_out = nn.Linear(c_mid, c_z, bias=False)
        self.g_out = nn.Linear(c_z, c_z, bias=False)


class _TriAttn(nn.Module):
    def __init__(self, c_z: int, h_tri: int, d_tri: int, is_starting: bool) -> None:
        super().__init__()
        self.is_starting = is_starting
        self.no_heads = h_tri
        self.c_hidden = d_tri
        self.layer_norm = nn.LayerNorm(c_z, bias=True, eps=1e-5)
        self.linear_q = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_k = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_v = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_g = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_b = nn.Linear(c_z, h_tri, bias=False)
        self.linear_o = nn.Linear(h_tri * d_tri, c_z, bias=False)


class _SplitSwiGLU(nn.Module):
    def __init__(self, c_in: int, h_dim: int, *, use_norm: bool = True) -> None:
        super().__init__()
        self.use_norm = use_norm
        self.norm = nn.LayerNorm(c_in, bias=True, eps=1e-5)
        self.fc1 = nn.Linear(c_in, h_dim, bias=False)
        self.fc2 = nn.Linear(c_in, h_dim, bias=False)
        self.fc3 = nn.Linear(h_dim, c_in, bias=False)


class _PackedSwiGLU(nn.Module):
    def __init__(self, c_in: int, h_dim: int) -> None:
        super().__init__()
        self.packed_projection = True
        self.norm = nn.LayerNorm(c_in, bias=True, eps=1e-5)
        self.fc12 = nn.Linear(c_in, 2 * h_dim, bias=False)
        self.fc3 = nn.Linear(h_dim, c_in, bias=False)


class _SingleAPB(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int) -> None:
        super().__init__()
        self.no_heads = h_s
        self.c_hidden = d_s
        self.layernorm_a = nn.LayerNorm(c_s, bias=True, eps=1e-5)
        self.layernorm_z = nn.LayerNorm(c_z, bias=True, eps=1e-5)
        self.linear_q = nn.Linear(c_s, h_s * d_s, bias=False)
        self.linear_k = nn.Linear(c_s, h_s * d_s, bias=False)
        self.linear_v = nn.Linear(c_s, h_s * d_s, bias=False)
        self.linear_g = nn.Linear(c_s, h_s * d_s, bias=False)
        self.linear_z = nn.Linear(c_z, h_s, bias=False)
        self.linear_o = nn.Linear(h_s * d_s, c_s, bias=False)


class _Mol1Block(nn.Module):
    def __init__(self, c_z: int, c_mid: int, c_s: int = 0, h_tri: int = 0, d_tri: int = 0, h_s: int = 0, d_s: int = 0) -> None:
        super().__init__()
        self.c_z = c_z
        self.c_s = c_s
        self.tri_mul_out = _FusedTriMul(c_z, c_mid, "outgoing")
        self.tri_mul_in = _FusedTriMul(c_z, c_mid, "incoming")
        self.transition_z = _SplitSwiGLU(c_z, 2 * c_z)
        if h_tri > 0:
            self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, True)
            self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, False)
        if c_s > 0:
            self.attention_pair_bias = _SingleAPB(c_s, c_z, h_s, d_s)
            self.single_transition = _SplitSwiGLU(c_s, 2 * c_s)

    def forward(self, s: Any, z: Any, pair_mask: Any = None, **_kw: Any) -> tuple[Any, Any]:
        return s, z


class _MpsLinear(nn.Linear):
    def forward(self, x: Any) -> Any:
        if isinstance(x, _MockMpsTensor):
            return _mps(super().forward(x.as_subclass(torch.Tensor)))
        return super().forward(x)


class _Mol1Stack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pairmixer_blocks = nn.ModuleList([_Mol1Block(32, 16)])
        self.pairformer_width_down = _MpsLinear(32, 16, bias=False)
        self.pairformer_blocks = nn.ModuleList([_Mol1Block(16, 8, c_s=16, h_tri=2, d_tri=16, h_s=2, d_s=8)])
        self.pairformer_width_up = _MpsLinear(16, 32, bias=False)
        self.orig_calls = 0

    def forward(self, s: Any, z: Any, pair_mask: Any = None, **_kw: Any) -> tuple[Any, Any]:
        self.orig_calls += 1
        return s, z


class _BioEmu2PairMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        blk = nn.Module()
        blk.tri_mul_out = _FusedTriMul(16, 8, "outgoing")
        blk.tri_mul_in = _FusedTriMul(16, 8, "incoming")
        blk.transition_z = _SplitSwiGLU(16, 32, use_norm=True)
        self.layers = nn.ModuleList([blk])
        self.orig_calls = 0

    def forward(self, s: Any, z: Any, pair_mask: Any) -> tuple[Any, Any]:
        self.orig_calls += 1
        return s, z


class _ProMera2Pairformer(nn.Module):
    def __init__(self, *, bf16_state: bool | None, fused_residual: bool) -> None:
        super().__init__()
        self.bf16_state = bf16_state
        blk = nn.Module()
        blk.fused_residual = fused_residual
        blk.tri_mul_out = _FusedTriMul(16, 8, "outgoing")
        blk.tri_mul_in = _FusedTriMul(16, 8, "incoming")
        blk.transition_z = _PackedSwiGLU(16, 32)
        self.layers = nn.ModuleList([blk])
        self.orig_calls = 0

    def forward(self, z: Any, pair_mask: Any) -> Any:
        self.orig_calls += 1
        return z


class _Ef2AdaLN(nn.Module):
    def __init__(self, c_s: int, c_cond: int) -> None:
        super().__init__()
        self.norm_a = nn.LayerNorm(c_s, elementwise_affine=False, eps=1e-5)
        self.norm_s = nn.LayerNorm(c_cond, bias=True, eps=1e-5)
        self.gamma = nn.Linear(c_cond, c_s, bias=False)
        self.beta = nn.Linear(c_cond, c_s, bias=False)


class _Ef2HFDiffLayer(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int) -> None:
        super().__init__()
        self.input_layernorm = _Ef2AdaLN(c_s, c_s)
        self.post_attention_layernorm = _Ef2AdaLN(c_s, c_s)
        self.pair_norm = nn.LayerNorm(c_z, bias=False, eps=1e-5)
        self.pair_bias_proj = nn.Linear(c_z, h_s, bias=False)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(c_s, h_s * d_s, bias=False)
        self.self_attn.k_proj = nn.Linear(c_s, h_s * d_s, bias=False)
        self.self_attn.v_proj = nn.Linear(c_s, h_s * d_s, bias=False)
        self.self_attn.gate_proj = nn.Linear(c_s, h_s * d_s, bias=False)
        self.self_attn.o_proj = nn.Linear(h_s * d_s, c_s, bias=False)
        self.attn_gate = nn.Linear(c_s, c_s, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(c_s, 4 * c_s, bias=False)
        self.mlp.down_proj = nn.Linear(2 * c_s, c_s, bias=False)
        self.mlp_gate = nn.Linear(c_s, c_s, bias=False)


class _Ef2HFDiff(nn.Module):
    def __init__(self, n_blocks: int = 2, c_s: int = 16, c_z: int = 8, h_s: int = 2, d_s: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Ef2HFDiffLayer(c_s, c_z, h_s, d_s) for _ in range(n_blocks)])
        self.orig_calls = 0

    def forward(
        self,
        hidden_states: Any,
        conditioning: Any,
        attention_biases: Any,
        attention_mask: Any = None,
    ) -> tuple[Any, list[Any]]:
        self.orig_calls += 1
        return hidden_states, []


class _Ef2HFAtomSwaLayer(nn.Module):
    def __init__(self, c_atom: int = 16, h_s: int = 2, d_s: int = 8) -> None:
        super().__init__()
        self.sliding_window = 64
        self.window_size = 128
        self.num_attention_heads = h_s
        self.adaln_modulation = nn.Linear(c_atom, 6 * c_atom, bias=False)
        self.input_layernorm = nn.RMSNorm(c_atom, elementwise_affine=False, eps=1e-5)
        self.post_attention_layernorm = nn.RMSNorm(c_atom, elementwise_affine=False, eps=1e-5)
        self.self_attn = nn.Module()
        self.self_attn.num_heads = h_s
        self.self_attn.head_dim = d_s
        self.self_attn.q_proj = nn.Linear(c_atom, h_s * d_s, bias=False)
        self.self_attn.k_proj = nn.Linear(c_atom, h_s * d_s, bias=False)
        self.self_attn.v_proj = nn.Linear(c_atom, h_s * d_s, bias=False)
        self.self_attn.o_proj = nn.Linear(h_s * d_s, c_atom, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
        self.mlp.down_proj = nn.Linear(2 * c_atom, c_atom, bias=False)


class _Ef2HFAtomSwa(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Ef2HFAtomSwaLayer()])
        self.orig_calls = 0

    def forward(
        self,
        hidden_states: Any,
        atom_conditioning: Any,
        position_embeddings: Any,
        attention_mask: Any = None,
    ) -> Any:
        self.orig_calls += 1
        return hidden_states


class _FakeEsm2Layer(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 2, ff_hidden: int = 256) -> None:
        super().__init__()
        self.attention = nn.Module()
        self.attention.LayerNorm = nn.LayerNorm(d_model, eps=1e-5)
        self.attention.self = nn.Module()
        self.attention.self.num_attention_heads = n_heads
        self.attention.self.attention_head_size = d_model // n_heads
        self.attention.self.rotary_embeddings = types.SimpleNamespace(base=10000.0)
        self.attention.self.query = nn.Linear(d_model, d_model, bias=True)
        self.attention.self.key = nn.Linear(d_model, d_model, bias=True)
        self.attention.self.value = nn.Linear(d_model, d_model, bias=True)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(d_model, d_model, bias=True)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-5)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(d_model, ff_hidden, bias=True)
        self.output = nn.Module()
        self.output.dense = nn.Linear(ff_hidden, d_model, bias=True)


class _FakeEsm2Encoder(nn.Module):
    def __init__(self, n_layers: int = 1, d_model: int = 128, n_heads: int = 2, ff_hidden: int = 256) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            num_attention_heads=n_heads,
            layer_norm_eps=1e-5,
            emb_layer_norm_before=False,
            position_embedding_type="rotary",
            hidden_act="gelu",
            is_decoder=False,
        )
        self.layer = nn.ModuleList([_FakeEsm2Layer(d_model, n_heads, ff_hidden) for _ in range(n_layers)])
        self.emb_layer_norm_after = nn.LayerNorm(d_model, eps=1e-5)
        self.orig_calls = 0

    def forward(
        self,
        hidden_states: Any,
        attention_mask: Any = None,
        head_mask: Any = None,
        encoder_hidden_states: Any = None,
        encoder_attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: Any = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> Any:
        self.orig_calls += 1
        return hf_esmfold_plugin._wrap_esm2_encoder_output(hidden_states + 1.0, None, bool(return_dict))


# ---------------------------------------------------------------------------
# 3. P0-1a — Mol-1
# ---------------------------------------------------------------------------


def test_mol1_mps_decline_and_native_stage_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = _forbid_ref_slab(monkeypatch)
    mod = _Mol1Stack().eval().requires_grad_(False)
    monkeypatch.setattr(mol1_plugin, "split_mol1_submodules", lambda m: ({
        "stage1_blocks": list(m.pairmixer_blocks),
        "down_adapter": m.pairformer_width_down,
        "stage2_blocks": list(m.pairformer_blocks),
        "up_adapter": m.pairformer_width_up,
    }, "ok"))

    s_f32 = _mps(torch.zeros((1, 4, 16), dtype=torch.float32))
    z_f32 = _mps(torch.zeros((1, 4, 4, 32), dtype=torch.float32))
    pm_ones = _mps(torch.ones((1, 4, 4), dtype=torch.float32))

    # Case A: AFM_BACKEND=auto + AFM_MPS_EXPERIMENTAL=0 -> single orig_fn fallback, zero ref slab.
    _set_mps_auto_off(monkeypatch)
    with torch.no_grad():
        mode, _ = mol1_plugin._run_mol1_split_forward(
            mod,
            {
                "stage1_blocks": list(mod.pairmixer_blocks),
                "down_adapter": mod.pairformer_width_down,
                "stage2_blocks": list(mod.pairformer_blocks),
                "up_adapter": mod.pairformer_width_up,
            },
            s_f32,
            z_f32,
            pm_ones,
            orig_fn=mod.forward,
            orig_args=(s_f32, z_f32, pm_ones),
        )
    assert mode == "fallback_orig"
    assert mod.orig_calls == 1
    assert hits == []
    stats = get_dispatch_stats()
    assert stats["total_dispatches"] == 0
    assert stats["declines"]["mol1:pair_only_fwd:stage1:mps_unsupported"] == 1

    # Case B: AFM_BACKEND=metal -> Stage 1 (pair_only, SKIP_TRIATTN) + Stage 2 (pairformer) native.
    reset_dispatch_stats()
    _set_mps_metal_on(monkeypatch)
    seen: list[tuple[str, int, tuple[str, ...]]] = []

    def _fake_pair_stack(kind: str, _owner: Any, inp: dict[str, Any], **kw: Any) -> Any:
        seen.append((kind, int(kw["op_flags"]), tuple(sorted(inp.keys()))))
        if kind == "pair_only":
            return inp["z"]
        return inp["s"], inp["z"]

    monkeypatch.setattr(_mps_dispatch, "dispatch_plugin_pair_stack", _fake_pair_stack)
    with torch.no_grad():
        mode, (s_out, z_out) = mol1_plugin._run_mol1_split_forward(
            mod,
            {
                "stage1_blocks": list(mod.pairmixer_blocks),
                "down_adapter": mod.pairformer_width_down,
                "stage2_blocks": list(mod.pairformer_blocks),
                "up_adapter": mod.pairformer_width_up,
            },
            s_f32,
            z_f32,
            pm_ones,
            orig_fn=mod.forward,
            orig_args=(s_f32, z_f32, pm_ones),
        )
    assert mode == "pairformer_fwd"
    assert s_out.shape == (1, 4, 16)
    assert z_out.shape == (1, 4, 4, 32)
    assert len(seen) == 2
    assert seen[0][0] == "pair_only" and (seen[0][1] & int(torch_ops.OpFlag.SKIP_TRIATTN))
    assert seen[1][0] == "pairformer" and not (seen[1][1] & int(torch_ops.OpFlag.SKIP_TRIATTN))
    assert hits == []

    # Case C: Stage 2 BF16 single semantics must be rejected on MPS.
    s2_spec = mol1_plugin._inspect_mol1_stage_spec(list(mod.pairformer_blocks), skip_triattn=False)
    assert s2_spec is not None
    with torch.no_grad():
        assert mol1_plugin._stage_definitely_cannot_run_native(
            list(mod.pairformer_blocks),
            s2_spec,
            _mps(torch.zeros((1, 4, 16), dtype=torch.bfloat16)),
            _mps(torch.zeros((1, 4, 4, 16), dtype=torch.bfloat16)),
            stage_name="stage2",
        ) is True
        # Mixed precision rejected too.
        assert mol1_plugin._stage_definitely_cannot_run_native(
            list(mod.pairformer_blocks),
            s2_spec,
            _mps(torch.zeros((1, 4, 16), dtype=torch.float32)),
            _mps(torch.zeros((1, 4, 4, 16), dtype=torch.bfloat16)),
            stage_name="stage2",
        ) is True


# ---------------------------------------------------------------------------
# 4. P0-1b — BioEmu2
# ---------------------------------------------------------------------------


def test_bioemu2_mps_decline_and_native_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = _forbid_ref_slab(monkeypatch)
    mod = _BioEmu2PairMixer().eval().requires_grad_(False)
    s = _mps(torch.zeros((1, 4, 8), dtype=torch.float32))
    z = _mps(torch.zeros((1, 4, 4, 16), dtype=torch.float32))
    pm = _mps(torch.ones((1, 4, 4), dtype=torch.float32))

    _set_mps_auto_off(monkeypatch)
    with torch.no_grad():
        out = bioemu2_plugin._dispatch_bioemu2_pairmixer(
            mod, mod.forward, (s, z, pm), {}, "pairmixer_c256_skip_triattn"
        )
    assert out[0] is s
    assert mod.orig_calls == 1
    assert hits == []
    stats = get_dispatch_stats()
    assert stats["total_dispatches"] == 0
    assert stats["declines"]["bioemu2:pairmixer_c256_skip_triattn:mps_unsupported"] == 1

    reset_dispatch_stats()
    _set_mps_metal_on(monkeypatch)
    seen: list[tuple[str, int]] = []

    def _fake_pair_stack(kind: str, _owner: Any, inp: dict[str, Any], **kw: Any) -> Any:
        seen.append((kind, int(kw["op_flags"])))
        return inp["z"] + 2.0

    monkeypatch.setattr(_mps_dispatch, "dispatch_plugin_pair_stack", _fake_pair_stack)
    with torch.no_grad():
        out2 = bioemu2_plugin._dispatch_bioemu2_pairmixer(
            mod, mod.forward, (s, z, pm), {}, "pairmixer_c256_skip_triattn"
        )
    assert out2[0] is s
    assert seen and seen[0][0] == "pair_only"
    assert seen[0][1] & int(torch_ops.OpFlag.SKIP_TRIATTN)
    assert get_dispatch_stats()["dispatches"]["bioemu2:pair_only_fwd:mps"] == 1
    assert hits == []

    # Per-batch mask provenance check rejects partial hole mask on B=5.
    reset_dispatch_stats()
    seen.clear()
    s5 = _mps(torch.zeros((5, 4, 8), dtype=torch.float32))
    z5 = _mps(torch.zeros((5, 4, 4, 16), dtype=torch.float32))
    pm5 = torch.ones((5, 4, 4), dtype=torch.float32)
    pm5[3, 0, 2] = 0.0
    pm5_m = _mps(pm5)
    with torch.no_grad():
        bioemu2_plugin._dispatch_bioemu2_pairmixer(
            mod, mod.forward, (s5, z5, pm5_m), {}, "pairmixer_c256_skip_triattn"
        )
    assert seen == []
    assert mod.orig_calls == 2
    assert get_dispatch_stats()["declines"]["bioemu2:pairmixer_c256_skip_triattn:unsupported_pair_mask:non_separable"] == 1
    assert hits == []


# ---------------------------------------------------------------------------
# 5. P0-1c — ProMera2
# ---------------------------------------------------------------------------


def test_promera2_mps_decline_precision_and_native_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = _forbid_ref_slab(monkeypatch)
    mod_ok = _ProMera2Pairformer(bf16_state=True, fused_residual=True).eval().requires_grad_(False)
    z_bf16 = _mps(torch.zeros((1, 4, 4, 16), dtype=torch.bfloat16))
    pm_bf16 = _mps(torch.ones((1, 4, 4), dtype=torch.bfloat16))

    _set_mps_auto_off(monkeypatch)
    with torch.no_grad():
        promera2_plugin._dispatch_promera2_pairformer(
            mod_ok, mod_ok.forward, (z_bf16, pm_bf16), {}, "promera2_skip_triattn_pairformer"
        )
    assert mod_ok.orig_calls == 1
    assert hits == []
    assert get_dispatch_stats()["total_dispatches"] == 0
    assert get_dispatch_stats()["declines"]["promera2:promera2_skip_triattn_pairformer:mps_unsupported"] == 1

    # Eligible BF16 fused-residual routes natively with split fc12 -> tz.a.w / tz.b.w.
    reset_dispatch_stats()
    _set_mps_metal_on(monkeypatch)
    seen: list[tuple[str, tuple[str, ...]]] = []

    def _fake_pair_stack(kind: str, _owner: Any, inp: dict[str, Any], **kw: Any) -> Any:
        seen.append((kind, tuple(sorted(kw["weights"].keys()))))
        return inp["z"] + 1.0

    monkeypatch.setattr(_mps_dispatch, "dispatch_plugin_pair_stack", _fake_pair_stack)
    with torch.no_grad():
        promera2_plugin._dispatch_promera2_pairformer(
            mod_ok, mod_ok.forward, (z_bf16, pm_bf16), {}, "promera2_skip_triattn_pairformer"
        )
    assert len(seen) == 1 and seen[0][0] == "pair_only"
    assert "b0.tz.a.w" in seen[0][1] and "b0.tz.b.w" in seen[0][1]
    assert get_dispatch_stats()["dispatches"]["promera2:pair_only_fwd:mps"] == 1
    assert hits == []

    # Ineligible precision contracts decline cleanly without calling dispatch_plugin_pair_stack.
    for bf16_st, fused in ((True, False), (False, True)):
        reset_dispatch_stats()
        seen.clear()
        mod_bad = _ProMera2Pairformer(bf16_state=bf16_st, fused_residual=fused).eval().requires_grad_(False)
        with torch.no_grad():
            promera2_plugin._dispatch_promera2_pairformer(
                mod_bad, mod_bad.forward, (z_bf16, pm_bf16), {}, "promera2_skip_triattn_pairformer"
            )
        assert seen == []
        assert mod_bad.orig_calls == 1
        assert get_dispatch_stats()["total_dispatches"] == 0
        assert get_dispatch_stats()["declines"]["promera2:promera2_skip_triattn_pairformer:mps_unsupported"] == 1
    assert hits == []


# ---------------------------------------------------------------------------
# 6. P0-1d, P0-1e & P2-1 — ESMFold2
# ---------------------------------------------------------------------------


def test_esmfold2_diff_transformer_mps_decline_and_native_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = _forbid_ref_slab(monkeypatch)
    monkeypatch.setattr(
        ef2_plugin,
        "_hoist_cache_get_or_compute",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_hoist_cache_get_or_compute called")),
    )
    mod = _Ef2HFDiff(n_blocks=2, c_s=16, c_z=8, h_s=2, d_s=8).eval().requires_grad_(False)
    a = _mps(torch.zeros((1, 4, 16), dtype=torch.float32))
    s_cond = _mps(torch.zeros((1, 4, 16), dtype=torch.float32))
    bias_list = [_mps(torch.zeros((1, 2, 4, 4), dtype=torch.float32)) for _ in range(2)]

    _set_mps_auto_off(monkeypatch)
    with torch.no_grad():
        ok, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            mod, _Ef2HFDiff.forward, (a, s_cond, bias_list), {}
        )
    assert ok is False
    assert mod.orig_calls == 1
    assert hits == []
    assert get_dispatch_stats()["total_dispatches"] == 0
    assert get_dispatch_stats()["declines"]["esmfold2:diff_transformer:mps_unsupported"] == 1

    # AFM_BACKEND=metal -> routes via dispatch_plugin_diff_transformer with [N, H, L, L] hoisted_bias.
    reset_dispatch_stats()
    _set_mps_metal_on(monkeypatch)
    seen: list[tuple[Any, tuple[int, ...] | None]] = []

    def _fake_diff(_inst: Any, a_in: Any, _s: Any, **kw: Any) -> Any:
        hb = kw.get("hoisted_bias")
        seen.append((kw.get("z"), tuple(hb.shape) if hb is not None else None))
        return a_in + 3.0

    monkeypatch.setattr(_mps_dispatch, "dispatch_plugin_diff_transformer", _fake_diff)
    orig_spec = ef2_plugin.detect_esmfold2_diff_module(mod)
    assert orig_spec is not None
    import dataclasses as _dc

    monkeypatch.setattr(ef2_plugin, "detect_esmfold2_diff_module", lambda _m: _dc.replace(orig_spec, returns_tuple=True))
    with torch.no_grad():
        ok2, out2 = ef2_plugin._dispatch_esmfold2_diff_call(
            mod, _Ef2HFDiff.forward, (a, s_cond, bias_list), {}
        )
    assert ok2 is True
    assert isinstance(out2, tuple) and out2[1] == []
    assert seen == [(None, (2, 2, 4, 4))]
    assert get_dispatch_stats()["dispatches"]["esmfold2:diff_transformer_fwd:mps"] == 1
    assert hits == []

    # Mixed precision declines cleanly.
    reset_dispatch_stats()
    seen.clear()
    s_bad = _mps(torch.zeros((1, 4, 16), dtype=torch.bfloat16))
    with torch.no_grad():
        ok3, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            mod, _Ef2HFDiff.forward, (a, s_bad, bias_list), {}
        )
    assert ok3 is False
    assert seen == []
    assert mod.orig_calls == 2
    assert get_dispatch_stats()["declines"]["esmfold2:diff_transformer:mps_unsupported"] == 1
    assert hits == []


def test_esmfold2_atom_swa_declines_mps_before_mask_and_modulation(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = _forbid_ref_slab(monkeypatch)
    monkeypatch.setattr(
        ef2_plugin,
        "_validate_4d_swa_mask",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_validate_4d_swa_mask called")),
    )
    monkeypatch.setattr(
        ef2_plugin,
        "_get_swa_mod_module",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_get_swa_mod_module called")),
    )
    _set_mps_metal_on(monkeypatch)
    mod = _Ef2HFAtomSwa().eval().requires_grad_(False)
    a = _mps(torch.zeros((1, 4, 16), dtype=torch.float32))
    cond = _mps(torch.zeros((1, 4, 16), dtype=torch.float32))
    pos = (_mps(torch.zeros((1, 4, 4), dtype=torch.float32)), _mps(torch.zeros((1, 4, 4), dtype=torch.float32)))
    mask_4d = _mps(torch.ones((1, 1, 4, 4), dtype=torch.float32))

    with torch.no_grad():
        ok, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            mod, _Ef2HFAtomSwa.forward, (a, cond, pos, mask_4d), {}
        )
    assert ok is False
    assert mod.orig_calls == 1
    assert hits == []
    assert get_dispatch_stats()["total_dispatches"] == 0
    assert get_dispatch_stats()["declines"]["esmfold2:atom_swa_transformer_fwd:mps_unsupported_atom_swa"] == 1

    # If orig_fn raises on decline, it must be called exactly ONCE and propagate untouched.
    reset_dispatch_stats()
    raise_calls = 0

    def _raising_orig(
        self: Any,
        hidden_states: Any,
        atom_conditioning: Any,
        position_embeddings: Any,
        attention_mask: Any = None,
    ) -> Any:
        del self, hidden_states, atom_conditioning, position_embeddings, attention_mask
        nonlocal raise_calls
        raise_calls += 1
        raise RuntimeError("orig_swa_boom")

    with torch.no_grad(), pytest.raises(RuntimeError, match="orig_swa_boom"):
        ef2_plugin._dispatch_esmfold2_atom_swa_call(
            mod, _raising_orig, (a, cond, pos, mask_4d), {}
        )
    assert raise_calls == 1
    assert get_dispatch_stats()["declines"] == {
        "esmfold2:atom_swa_transformer_fwd:mps_unsupported_atom_swa": 1
    }


def test_esmfold2_p2_1_early_mps_decline_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, z: Any, pair_mask: Any = None, no_recycles: Any = None) -> Any:
            return z

    spec = ef2_plugin.ESMFold2ModuleSpec(
        variant="custom",
        n_blocks=1,
        c_z=16,
        c_z_mid=8,
        pair_trans_hidden=32,
        trans_factor=2,
        op_flags=int(torch_ops.OpFlag.SKIP_TRIATTN | torch_ops.OpFlag.TRANS_SWIGLU),
        norm_has_offset=True,
        eps_norm=1e-5,
    )
    monkeypatch.setattr(ef2_plugin, "_extract_esmfold2_tensors", lambda _m: {})
    monkeypatch.setattr(
        _mps_dispatch,
        "dispatch_plugin_pair_stack",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not dispatch")),
    )
    mod = _StubTrunk().eval()
    z = _mps(torch.zeros((1, 4, 4, 16), dtype=torch.float32))
    pm = _mps(torch.ones((1, 4, 4), dtype=torch.float32))

    # Case 1: autograd/grad enabled -> mps_training_or_grad_disabled.
    with torch.enable_grad():
        ok, _ = ef2_plugin._dispatch_esmfold2_trunk_call(
            mod,
            spec,
            (z, pm),
            {},
            bind_fn=_StubTrunk.forward,
            wants_self=True,
            fallback=lambda: z,
            active_cache=None,
            slab_op_flags=spec.op_flags,
        )
    assert ok is False
    assert get_dispatch_stats()["declines"]["esmfold2:trunk:mps_training_or_grad_disabled"] == 1

    # Case 2: verify_mismatch_cached -> verify_mismatch_cached.
    reset_dispatch_stats()
    monkeypatch.setattr(ef2_plugin, "is_verify_declined", lambda *_a, **_kw: True)
    with torch.no_grad():
        ok2, _ = ef2_plugin._dispatch_esmfold2_trunk_call(
            mod,
            spec,
            (z, pm),
            {},
            bind_fn=_StubTrunk.forward,
            wants_self=True,
            fallback=lambda: z,
            active_cache=None,
            slab_op_flags=spec.op_flags,
        )
    assert ok2 is False
    assert get_dispatch_stats()["declines"]["esmfold2:trunk:verify_mismatch_cached"] == 1


# ---------------------------------------------------------------------------
# 7. N1 — HF ESM2 (accelerate_hf_esm2)
# ---------------------------------------------------------------------------


def test_hf_esm2_mps_decline_and_native_gelu_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = _forbid_ref_slab(monkeypatch)
    enc = _FakeEsm2Encoder(n_layers=1, d_model=128, n_heads=2, ff_hidden=256).eval().requires_grad_(False)
    monkeypatch.setenv("AFM_BACKEND", "auto")
    res = hf_esmfold_plugin.accelerate_hf_esm2(enc)
    assert res.active is True

    x = _mps(torch.zeros((1, 4, 128), dtype=torch.float32))
    am = _mps(torch.ones((1, 4), dtype=torch.int64))

    # Case A: auto + experimental=0 -> declines cleanly before fast-plan/slab lookup.
    _set_mps_auto_off(monkeypatch)
    with torch.no_grad():
        out = enc.forward(x, attention_mask=am)
    assert out.last_hidden_state.shape == (1, 4, 128)
    assert enc.orig_calls == 1
    assert hits == []
    assert get_dispatch_stats()["total_dispatches"] == 0
    assert get_dispatch_stats()["declines"]["hf_esm2:esm2_forward:mps_unsupported"] == 1

    # Case B: AFM_BACKEND=metal with native esmc_stack_fwd -> routes exact GELU + NORM_NONE.
    reset_dispatch_stats()
    _set_mps_metal_on(monkeypatch, with_esmc_ext=True)
    seen: list[dict[str, Any]] = []

    def _fake_esmc_stack(x_in: Any, layers: list[dict[str, Any]], **kw: Any) -> tuple[Any, None]:
        seen.append({"n_layers": len(layers), **kw})
        return x_in + 2.0, None

    monkeypatch.setattr(_mps_dispatch, "esmc_stack_fwd", _fake_esmc_stack)
    with torch.no_grad():
        out2 = enc.forward(x, attention_mask=am)
    assert out2.last_hidden_state.shape == (1, 4, 128)
    assert len(seen) == 1
    assert seen[0]["ffn_gelu"] is True
    assert seen[0]["norm_kind"] == _mps_dispatch.NORM_NONE
    assert seen[0]["rope_interleaved"] is False
    assert seen[0]["causal"] is False
    assert get_dispatch_stats()["dispatches"]["hf_esm2:esm2_forward:mps"] == 1
    assert hits == []

    # Case C: output_hidden_states=True declined cleanly.
    reset_dispatch_stats()
    seen.clear()
    with torch.no_grad():
        enc.forward(x, attention_mask=am, output_hidden_states=True)
    assert seen == []
    assert enc.orig_calls == 2
    assert get_dispatch_stats()["declines"]["hf_esm2:esm2_forward:mps_unsupported"] == 1

    # Case D: missing native ext.esmc_stack_fwd declines cleanly without _esmc_stack_ref.
    reset_dispatch_stats()
    monkeypatch.setattr(_mps_dispatch, "_get_ext", lambda **_kw: types.SimpleNamespace())
    monkeypatch.setattr(
        _mps_dispatch,
        "_esmc_stack_ref",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_esmc_stack_ref called")),
    )
    with torch.no_grad():
        enc.forward(x, attention_mask=am)
    assert enc.orig_calls == 3
    assert get_dispatch_stats()["declines"]["hf_esm2:esm2_forward:mps_unsupported"] == 1

    # Case E: partial attention mask declined cleanly.
    reset_dispatch_stats()
    _set_mps_metal_on(monkeypatch, with_esmc_ext=True)
    am_bad = torch.ones((1, 4), dtype=torch.int64)
    am_bad[0, 3] = 0
    with torch.no_grad():
        enc.forward(x, attention_mask=_mps(am_bad))
    assert seen == []
    assert enc.orig_calls == 4
    assert get_dispatch_stats()["declines"]["hf_esm2:esm2_forward:unsupported_attention_mask"] == 1
    assert hits == []
