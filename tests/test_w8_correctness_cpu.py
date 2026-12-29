# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU unit tests for Wave 8 correctness, VRAM tape fixes, OF3 variant probe & MSA mask stripping."""
from __future__ import annotations

import importlib
import importlib.metadata
import math
import sys
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import openfold3 as of3_plugin
from ariax_formers.torch import ops as torch_ops
torch_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch.ops import (
    EsmcSeqIdKind,
    ModelKind,
    OpFlag,
    RouteKind,
    clear_last_pf_route_stats,
    get_last_pf_route_stats,
    pack_ref_slab,
)


# ---------------------------------------------------------------------------
# Minimal standalone mocks (no external repos required)
# ---------------------------------------------------------------------------


def _make_pf_weights(
    *,
    c_z: int = 16,
    c_z_mid: int = 8,
    c_s: int = 16,
    h_tri: int = 2,
    d_tri: int = 8,
    h_s: int = 2,
    d_s: int = 8,
    with_single: bool = True,
    swiglu: bool = True,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(17)
    def _w(out_d: int, in_d: int) -> torch.Tensor:
        return torch.randn((out_d, in_d), generator=g) * (0.2 / math.sqrt(in_d))

    w: dict[str, torch.Tensor] = {}
    for tm_name in ("b0.tm_out", "b0.tm_in"):
        w[f"{tm_name}.ln_in.w"] = torch.ones(c_z)
        w[f"{tm_name}.ln_in.b"] = torch.zeros(c_z)
        w[f"{tm_name}.ln_out.w"] = torch.ones(c_z_mid)
        w[f"{tm_name}.ln_out.b"] = torch.zeros(c_z_mid)
        for p in ("pa", "pb", "ga", "gb"):
            w[f"{tm_name}.{p}.w"] = _w(c_z_mid, c_z)
        w[f"{tm_name}.o.w"] = _w(c_z, c_z_mid)
        w[f"{tm_name}.go.w"] = _w(c_z, c_z)
    for ta_name in ("b0.ta_start", "b0.ta_end"):
        w[f"{ta_name}.ln.w"] = torch.ones(c_z)
        w[f"{ta_name}.ln.b"] = torch.zeros(c_z)
        for p in ("q", "k", "v", "g"):
            w[f"{ta_name}.{p}.w"] = _w(h_tri * d_tri, c_z)
        w[f"{ta_name}.b.w"] = _w(h_tri, c_z)
        w[f"{ta_name}.o.w"] = _w(c_z, h_tri * d_tri)
    w["b0.tz.ln.w"] = torch.ones(c_z)
    w["b0.tz.ln.b"] = torch.zeros(c_z)
    if swiglu:
        w["b0.tz.a.w"] = _w(c_z * 2, c_z)
        w["b0.tz.b.w"] = _w(c_z * 2, c_z)
        w["b0.tz.o.w"] = _w(c_z, c_z * 2)
    else:
        w["b0.tz.w1.w"] = _w(c_z * 2, c_z)
        w["b0.tz.w2.w"] = _w(c_z, c_z * 2)
    if with_single:
        w["b0.apb.ln_s.w"] = torch.ones(c_s)
        w["b0.apb.ln_s.b"] = torch.zeros(c_s)
        w["b0.apb.ln_z.w"] = torch.ones(c_z)
        w["b0.apb.ln_z.b"] = torch.zeros(c_z)
        for p in ("q", "k", "v", "g"):
            w[f"b0.apb.{p}.w"] = _w(h_s * d_s, c_s)
        w["b0.apb.q.b"] = torch.zeros(h_s * d_s)
        w["b0.apb.z.w"] = _w(h_s, c_z)
        w["b0.apb.o.w"] = _w(c_s, h_s * d_s)
        w["b0.ts.ln.w"] = torch.ones(c_s)
        w["b0.ts.ln.b"] = torch.zeros(c_s)
        if swiglu:
            w["b0.ts.a.w"] = _w(c_s * 2, c_s)
            w["b0.ts.b.w"] = _w(c_s * 2, c_s)
            w["b0.ts.o.w"] = _w(c_s, c_s * 2)
        else:
            w["b0.ts.w1.w"] = _w(c_s * 2, c_s)
            w["b0.ts.w2.w"] = _w(c_s, c_s * 2)
    return w


def _make_esmc_weights(*, d_model: int = 16, n_heads: int = 2, ff_hidden: int = 32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(23)
    def _w(o: int, i: int) -> torch.Tensor:
        return torch.randn((o, i), generator=g) * (0.2 / math.sqrt(i))

    _ = n_heads
    return {
        "b0.attn_ln_w": torch.ones(d_model),
        "b0.w_qkv": _w(3 * d_model, d_model),
        "b0.q_ln_w": torch.ones(d_model),
        "b0.k_ln_w": torch.ones(d_model),
        "b0.w_o": _w(d_model, d_model),
        "b0.ffn_ln_w": torch.ones(d_model),
        "b0.w_12": _w(2 * ff_hidden, d_model),
        "b0.w_3": _w(d_model, ff_hidden),
    }


def _make_msa_weights(*, c_m: int = 8, c_z: int = 8, c_opm: int = 4, h_tri: int = 2, d_tri: int = 4, h_msa: int = 2, d_msa: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(31)
    def _w(o: int, i: int) -> torch.Tensor:
        return torch.randn((o, i), generator=g) * (0.2 / math.sqrt(i))

    w: dict[str, torch.Tensor] = {
        "b0.opm.ln.w": torch.ones(c_m),
        "b0.opm.ln.b": torch.zeros(c_m),
        "b0.opm.a.w": _w(c_opm, c_m),
        "b0.opm.b.w": _w(c_opm, c_m),
        "b0.opm.o.w": _w(c_z, c_opm * c_opm),
        "b0.pwa.ln_m.w": torch.ones(c_m),
        "b0.pwa.ln_m.b": torch.zeros(c_m),
        "b0.pwa.ln_z.w": torch.ones(c_z),
        "b0.pwa.ln_z.b": torch.zeros(c_z),
        "b0.pwa.b.w": _w(h_msa, c_z),
        "b0.pwa.v.w": _w(h_msa * d_msa, c_m),
        "b0.pwa.g.w": _w(h_msa * d_msa, c_m),
        "b0.pwa.o.w": _w(c_m, h_msa * d_msa),
        "b0.tm.ln.w": torch.ones(c_m),
        "b0.tm.ln.b": torch.zeros(c_m),
        "b0.tm.a.w": _w(c_m * 2, c_m),
        "b0.tm.b.w": _w(c_m * 2, c_m),
        "b0.tm.o.w": _w(c_m, c_m * 2),
        "b0.tz.ln.w": torch.ones(c_z),
        "b0.tz.ln.b": torch.zeros(c_z),
        "b0.tz.a.w": _w(c_z * 2, c_z),
        "b0.tz.b.w": _w(c_z * 2, c_z),
        "b0.tz.o.w": _w(c_z, c_z * 2),
    }
    for tm_name in ("b0.tm_out", "b0.tm_in"):
        w[f"{tm_name}.ln_in.w"] = torch.ones(c_z)
        w[f"{tm_name}.ln_in.b"] = torch.zeros(c_z)
        w[f"{tm_name}.ln_out.w"] = torch.ones(c_z)
        w[f"{tm_name}.ln_out.b"] = torch.zeros(c_z)
        for p in ("pa", "pb", "ga", "gb"):
            w[f"{tm_name}.{p}.w"] = _w(c_z, c_z)
        w[f"{tm_name}.o.w"] = _w(c_z, c_z)
        w[f"{tm_name}.go.w"] = _w(c_z, c_z)
    for ta_name in ("b0.ta_start", "b0.ta_end"):
        w[f"{ta_name}.ln.w"] = torch.ones(c_z)
        w[f"{ta_name}.ln.b"] = torch.zeros(c_z)
        for p in ("q", "k", "v", "g"):
            w[f"{ta_name}.{p}.w"] = _w(h_tri * d_tri, c_z)
        w[f"{ta_name}.b.w"] = _w(h_tri, c_z)
        w[f"{ta_name}.o.w"] = _w(c_z, h_tri * d_tri)
    return w


# ---------------------------------------------------------------------------
# 1. ctx.set_materialize_grads(False) verified via autograd spy
# ---------------------------------------------------------------------------


def test_autograd_set_materialize_grads_false_no_tape_grad_materialized():
    torch.manual_seed(7)
    ws = torch.zeros((256,), dtype=torch.uint8)

    # pairformer_fwd: verify tape grad is None AND partial output grads work cleanly.
    pf_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB | OpFlag.SINGLE_Q_BIAS)
    pf_slab = pack_ref_slab(_make_pf_weights(), model_kind=int(ModelKind.BOLTZ2), op_flags=pf_flags, n_blocks=1)
    s = torch.randn((1, 4, 16), requires_grad=True)
    z = torch.randn((1, 4, 4, 16), requires_grad=True)
    sm = torch.ones((1, 4))
    pm = torch.ones((1, 4, 4))

    seen_pf_bwd: list[tuple[bool, bool, bool]] = []
    orig_pf_bwd = torch_ops._pf_backward

    def _spy_pf_bwd(ctx: Any, ds_out: Any, dz_out: Any, dtape: Any) -> Any:
        seen_pf_bwd.append((ds_out is None, dz_out is None, dtape is None))
        return orig_pf_bwd(ctx, ds_out, dz_out, dtape)

    seen_setup_flags: list[bool] = []
    orig_pf_setup = torch_ops._pf_setup_context

    def _spy_pf_setup(ctx: Any, inputs: Any, output: Any) -> None:
        orig_set = ctx.set_materialize_grads

        def _rec(val: bool) -> Any:
            seen_setup_flags.append(bool(val))
            return orig_set(val)

        ctx.set_materialize_grads = _rec
        orig_pf_setup(ctx, inputs, output)

    torch.library.register_autograd(
        "ariax_formers::pairformer_fwd", _spy_pf_bwd, setup_context=_spy_pf_setup
    )
    try:
        # Only z_out contributes to loss -> ds_out MUST be None AND dtape MUST be None.
        _s_out, z_out, tape = torch.ops.ariax_formers.pairformer_fwd(
            s, z, sm, pm, pf_slab, ws, int(ModelKind.BOLTZ2), pf_flags, 1, 8, 2, 8, 2, 8, 32, 32, 1e-5, -1e6, True, True
        )
        assert not tape.requires_grad
        z_out.pow(2).sum().backward()
        assert seen_setup_flags == [False]
        assert seen_pf_bwd == [(True, False, True)]
        assert z.grad is not None and torch.isfinite(z.grad).all()
        assert s.grad is not None and torch.isfinite(s.grad).all()

        # Verify early-exit when both outputs unused (via grad_fn directly? Check with only s_out).
        s.grad = None
        z.grad = None
        s_out2, _z_out2, _tape2 = torch.ops.ariax_formers.pairformer_fwd(
            s, z, sm, pm, pf_slab, ws, int(ModelKind.BOLTZ2), pf_flags, 1, 8, 2, 8, 2, 8, 32, 32, 1e-5, -1e6, True, True
        )
        s_out2.pow(2).sum().backward()
        assert seen_pf_bwd[-1] == (False, True, True)
        assert s.grad is not None and torch.isfinite(s.grad).all()
    finally:
        torch.library.register_autograd(
            "ariax_formers::pairformer_fwd", orig_pf_bwd, setup_context=orig_pf_setup
        )

    # pair_only_fwd
    po_flags = int(OpFlag.TRANS_SWIGLU)
    po_slab = pack_ref_slab(
        _make_pf_weights(with_single=False), model_kind=int(ModelKind.BOLTZ2), op_flags=po_flags, n_blocks=1
    )
    z_po = torch.randn((1, 4, 4, 16), requires_grad=True)
    seen_po_bwd: list[tuple[bool, bool]] = []
    seen_po_setup: list[bool] = []
    orig_po_bwd = torch_ops._po_backward
    orig_po_setup = torch_ops._po_setup_context

    def _spy_po_bwd(ctx: Any, dz_out: Any, dtape: Any) -> Any:
        seen_po_bwd.append((dz_out is None, dtape is None))
        return orig_po_bwd(ctx, dz_out, dtape)

    def _spy_po_setup(ctx: Any, inputs: Any, output: Any) -> None:
        orig_set = ctx.set_materialize_grads

        def _rec(val: bool) -> Any:
            seen_po_setup.append(bool(val))
            return orig_set(val)

        ctx.set_materialize_grads = _rec
        orig_po_setup(ctx, inputs, output)

    torch.library.register_autograd(
        "ariax_formers::pair_only_fwd", _spy_po_bwd, setup_context=_spy_po_setup
    )
    try:
        z_out_po, tape_po = torch.ops.ariax_formers.pair_only_fwd(
            z_po, pm, po_slab, ws, int(ModelKind.BOLTZ2), po_flags, 1, 8, 2, 8, 32, 1e-5, True, True
        )
        assert not tape_po.requires_grad
        z_out_po.pow(2).sum().backward()
        assert seen_po_setup == [False]
        assert seen_po_bwd == [(False, True)]
        assert z_po.grad is not None and torch.isfinite(z_po.grad).all()
    finally:
        torch.library.register_autograd(
            "ariax_formers::pair_only_fwd", orig_po_bwd, setup_context=orig_po_setup
        )

    # esmc_fwd
    esmc_slab = pack_ref_slab(_make_esmc_weights(), model_kind=0, op_flags=0, n_blocks=1)
    x = torch.randn((1, 4, 16), requires_grad=True)
    seq_id = torch.empty((0,), dtype=torch.int32)
    seen_esmc_bwd: list[tuple[bool, bool, bool]] = []
    seen_esmc_setup: list[bool] = []
    orig_esmc_bwd = torch_ops._esmc_backward
    orig_esmc_setup = torch_ops._esmc_setup_context

    def _spy_esmc_bwd(ctx: Any, dx_out: Any, d_all: Any, dtape: Any) -> Any:
        seen_esmc_bwd.append((dx_out is None, d_all is None, dtape is None))
        return orig_esmc_bwd(ctx, dx_out, d_all, dtape)

    def _spy_esmc_setup(ctx: Any, inputs: Any, output: Any) -> None:
        orig_set = ctx.set_materialize_grads

        def _rec(val: bool) -> Any:
            seen_esmc_setup.append(bool(val))
            return orig_set(val)

        ctx.set_materialize_grads = _rec
        orig_esmc_setup(ctx, inputs, output)

    torch.library.register_autograd(
        "ariax_formers::esmc_fwd", _spy_esmc_bwd, setup_context=_spy_esmc_setup
    )
    try:
        x_out, all_h, tape_e = torch.ops.ariax_formers.esmc_fwd(
            x, seq_id, esmc_slab, ws, 1, 2, 32, 0, int(EsmcSeqIdKind.NONE),
            True, True, 1.0, 10000.0, 1e-5, False, False, False, 0, 0,
        )
        assert not all_h.requires_grad and not tape_e.requires_grad
        x_out.pow(2).sum().backward()
        assert seen_esmc_setup == [False]
        assert seen_esmc_bwd == [(False, True, True)]
        assert x.grad is not None and torch.isfinite(x.grad).all()
    finally:
        torch.library.register_autograd(
            "ariax_formers::esmc_fwd", orig_esmc_bwd, setup_context=orig_esmc_setup
        )


# ---------------------------------------------------------------------------
# 2. Exact T0 tape budget check + clear route stats on fallback
# ---------------------------------------------------------------------------


def test_tape_fits_budget_exact_t0_and_clear_route_stats(monkeypatch: pytest.MonkeyPatch):
    arch = torch_convert.ArchitectureDescriptor(
        family="pairformer",
        dialect="boltz2",
        model_kind=int(ModelKind.BOLTZ2),
        n_blocks=64,
        C_z=128,
        C_mid=128,
        H_tri=4,
        D_tri=32,
        C_s=384,
        H_s=16,
        D_s=24,
        trans_factor=4,
        pair_trans_hidden=512,
        single_trans_hidden=1536,
        norm_kind="LN",
        norm_has_offset=True,
        eps=1e-5,
        use_bias=False,
        tri_in_swap_ab=False,
        end_bias_no_transpose=False,
        trans_kind="swiglu",
        has_q_bias=False,
        mask_convention="pair_2d",
        attn_mask_bias=-1e6,
        requires_grad_mode="frozen_dgrad",
        op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
    ).with_fingerprint()

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        inp_256 = {
            "z": torch.empty((1, 256, 256, 128), dtype=torch.bfloat16, device="cuda:0"),
            "s": torch.empty((1, 256, 384), dtype=torch.bfloat16, device="cuda:0"),
        }
        inp_384 = {
            "z": torch.empty((1, 384, 384, 128), dtype=torch.bfloat16, device="cuda:0"),
            "s": torch.empty((1, 384, 384), dtype=torch.bfloat16, device="cuda:0"),
        }
    t0_256 = torch_convert._estimate_tape_bytes(arch, inp_256)
    t0_384 = torch_convert._estimate_tape_bytes(arch, inp_384)
    assert t0_256 == torch_ops._compute_pf_t0_tape_bytes(
        num_blocks=64, seq_len=256, c_z=128, c_s=384, has_single=True
    )
    assert t0_384 == torch_ops._compute_pf_t0_tape_bytes(
        num_blocks=64, seq_len=384, c_z=128, c_s=384, has_single=True
    )
    assert 1.00 < t0_256 / (1024 ** 3) < 1.05
    assert 2.25 < t0_384 / (1024 ** 3) < 2.30

    free_box = {"free": 10 << 30}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (free_box["free"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)

    # budget_gb=0.0 means minimal T0 -> allowed when T0 + scratch fits free VRAM.
    assert torch_convert._tape_fits_budget(arch, inp_384, 0.0) is True
    assert torch_convert._tape_fits_budget(arch, inp_384, 4.0) is True
    assert torch_convert._tape_fits_budget(arch, inp_256, 0.0) is True
    assert torch_convert._tape_fits_budget(arch, inp_256, 4.0) is True
    assert torch_convert._tape_fits_budget(arch, inp_384, "auto") is True

    # 0 < budget_gb < T0 rejected cleanly.
    assert torch_convert._tape_fits_budget(arch, inp_384, 1.5) is False
    # Negative budget rejected.
    assert torch_convert._tape_fits_budget(arch, inp_384, -1.0) is False

    # Insufficient free VRAM rejects budget_gb=0.0, 4.0, and "auto".
    free_box["free"] = 2 << 30  # < 2.27 GiB T0 + 256 MiB headroom
    assert torch_convert._tape_fits_budget(arch, inp_384, 0.0) is False
    assert torch_convert._tape_fits_budget(arch, inp_384, 4.0) is False
    assert torch_convert._tape_fits_budget(arch, inp_384, "auto") is False
    # L=256 (1.01 GiB + 256 MiB headroom) still fits 2 GiB free!
    assert torch_convert._tape_fits_budget(arch, inp_256, 0.0) is True

    # CPU budget_gb=0.0 allowed (minimal T0).
    inp_cpu = {"z": torch.empty((1, 16, 16, 128)), "s": torch.empty((1, 16, 384))}
    assert torch_convert._tape_fits_budget(arch, inp_cpu, 0.0) is True
    assert torch_convert._tape_fits_budget(arch, inp_cpu, -0.1) is False

    # Fallback clears stale route telemetry.
    class _StaleExt:
        @staticmethod
        def afm_torch_get_last_route_stats() -> dict[str, Any]:
            return {
                "struct_bytes": 56,
                "route_kind": int(RouteKind.V1_SM120A),
                "route_name": RouteKind.V1_SM120A.name,
                "v1_pair_blocks": 64,
                "generic_pair_blocks": 0,
                "v1_trimul_blocks": 64,
                "v1_triattn_blocks": 64,
                "seam1_blocks": 0,
                "seam25_blocks": 0,
                "pairtrans_bf16_blocks": 64,
                "pairtrans_mxfp8_blocks": 0,
                "trimul_mxfp8_blocks": 0,
                "tape_tier": 1,
                "tape_bytes": 3 << 30,
                "fallback_reason": 0,
                "model_kind": int(ModelKind.BOLTZ2),
                "L": 384,
                "C_z": 128,
                "num_blocks": 64,
                "is_capturing": False,
                "op_flags": 0,
            }

    prev_ext = torch_ops._LAST_CUDA_EXT
    try:
        torch_ops._record_native_pf_hit("pairformer_fwd", _StaleExt())
        assert get_last_pf_route_stats()["route_name"] == "V1_SM120A"

        dummy_mod = nn.Linear(4, 4)
        desc = torch_convert.ConvertedModuleDescriptor(
            path="trunk", module_type="Linear", arch=arch, eligible=True,
            status="converted", reason="ok", detector="plugin:boltz2",
        )
        state = torch_convert._ConvertedModuleState(
            path="trunk",
            mod_ref=weakref.ref(dummy_mod),
            saved_orig_forward=("del", None),
            orig_forward_ref=lambda: dummy_mod.forward,
            desc=desc,
            extractor=lambda _m: {},
            arg_style="generic",
            slab_op_flags=int(arch.op_flags),
            cache=torch_convert.TorchWeightSlabCache(),
            report_ref=None,
            verify=False,
            enable_frozen_bwd=True,
            vram_tape_budget_gb=0.0,
            compile_glue=False,
            verbose=False,
            orig_sig=None,
        )
        torch_convert._record_fallback(state, "tape_exceeds_vram_budget")
        cleared = get_last_pf_route_stats()
        assert cleared["route_name"] == "NONE"
        assert cleared["v1_pair_blocks"] == 0
        assert cleared["tape_bytes"] == 0

        # Next native hit restores live stats cleanly.
        torch_ops._record_native_pf_hit("pairformer_fwd", _StaleExt())
        assert get_last_pf_route_stats()["route_name"] == "V1_SM120A"
        clear_last_pf_route_stats()
        assert get_last_pf_route_stats()["route_name"] == "NONE"
    finally:
        with torch_ops._NATIVE_PF_LOCK:
            torch_ops._LAST_CUDA_EXT = prev_ext
        torch_ops._ROUTE_STATE.cleared = False


# ---------------------------------------------------------------------------
# 3. MASK_PRESERVE_INVALID_RESIDUAL attached in convert.py & openfold3.py
# ---------------------------------------------------------------------------


def _make_mock_of3_block(
    *,
    c_z: int = 16,
    c_s: int = 16,
    h_tri: int = 2,
    d_tri: int = 8,
    h_s: int = 2,
    d_s: int = 8,
    end_mode: str = "no_transpose",
    expose_attr: bool = False,
    zero_init: bool = False,
) -> nn.Module:
    class _TM(nn.Module):
        def __init__(self, outgoing: bool) -> None:
            super().__init__()
            self.outgoing = outgoing
            self.layer_norm_in = nn.LayerNorm(c_z)
            self.layer_norm_out = nn.LayerNorm(c_z)
            self.linear_a_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_a_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_z = nn.Linear(c_z, c_z, bias=False)
            self.linear_g = nn.Linear(c_z, c_z, bias=False)

        def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            zn = self.layer_norm_in(z)
            a = self.linear_a_p(zn) * torch.sigmoid(self.linear_a_g(zn)) * mask.unsqueeze(-1)
            b = self.linear_b_p(zn) * torch.sigmoid(self.linear_b_g(zn)) * mask.unsqueeze(-1)
            eq = "...ikc,...jkc->...ijc" if self.outgoing else "...kic,...kjc->...ijc"
            out = torch.einsum(eq, a, b)
            return self.linear_z(self.layer_norm_out(out)) * torch.sigmoid(self.linear_g(zn))

    class _TAUntransposed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(c_z)
            self.linear_q = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_k = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_v = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_g = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_b = nn.Linear(c_z, h_tri, bias=False)
            self.linear_o = nn.Linear(h_tri * d_tri, c_z, bias=False)
            if zero_init:
                nn.init.zeros_(self.linear_b.weight)
                nn.init.zeros_(self.linear_o.weight)

        def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if mask is None else mask
            zn_orig = self.layer_norm(z)
            bias = self.linear_b(zn_orig)
            zt = z.transpose(-3, -2)
            pmt = pm.transpose(-2, -1)
            zf = self.layer_norm(zt)
            lead, seq_len = zf.shape[:-3], zf.shape[-2]
            q = self.linear_q(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            k = self.linear_k(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            v = self.linear_v(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            g = torch.sigmoid(self.linear_g(zf)).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            b = bias.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (1.0 / math.sqrt(float(d_tri)))
            logits = logits + b.unsqueeze(-4) + (1.0 - pmt.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g).reshape(*lead, seq_len, seq_len, h_tri * d_tri)
            return self.linear_o(out).transpose(-3, -2)

    class _TATransposed(nn.Module):
        def __init__(self, ending: bool) -> None:
            super().__init__()
            self.ending = ending
            self.layer_norm = nn.LayerNorm(c_z)
            self.linear_q = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_k = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_v = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_g = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_b = nn.Linear(c_z, h_tri, bias=False)
            self.linear_o = nn.Linear(h_tri * d_tri, c_z, bias=False)
            if zero_init and ending:
                nn.init.zeros_(self.linear_b.weight)
                nn.init.zeros_(self.linear_o.weight)

        def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if mask is None else mask
            z_work = z.transpose(-3, -2) if self.ending else z
            pm_work = pm.transpose(-2, -1) if self.ending else pm
            zf = self.layer_norm(z_work)
            lead, seq_len = zf.shape[:-3], zf.shape[-2]
            q = self.linear_q(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            k = self.linear_k(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            v = self.linear_v(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            g = torch.sigmoid(self.linear_g(zf)).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            b = self.linear_b(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (1.0 / math.sqrt(float(d_tri)))
            logits = logits + b.unsqueeze(-4) + (1.0 - pm_work.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g).reshape(*lead, seq_len, seq_len, h_tri * d_tri)
            out = self.linear_o(out)
            return out.transpose(-3, -2) if self.ending else out

    class _SwiGLU(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(c)
            self.linear_1 = nn.Linear(c, c * 2, bias=False)
            self.linear_2 = nn.Linear(c, c * 2, bias=False)
            self.linear_3 = nn.Linear(c * 2, c, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = self.layer_norm(x)
            return self.linear_3(F.silu(self.linear_1(xf)) * self.linear_2(xf))

    class _APB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm_s = nn.LayerNorm(c_s)
            self.layer_norm_z = nn.LayerNorm(c_z)
            self.linear_q = nn.Linear(c_s, h_s * d_s, bias=True)
            self.linear_k = nn.Linear(c_s, h_s * d_s, bias=False)
            self.linear_v = nn.Linear(c_s, h_s * d_s, bias=False)
            self.linear_g = nn.Linear(c_s, h_s * d_s, bias=False)
            self.linear_z = nn.Linear(c_z, h_s, bias=False)
            self.linear_o = nn.Linear(h_s * d_s, c_s, bias=False)

        def forward(self, s: torch.Tensor, z: torch.Tensor, sm: torch.Tensor) -> torch.Tensor:
            sf = self.layer_norm_s(s)
            zf = self.layer_norm_z(z)
            lead, seq_len = sf.shape[:-2], sf.shape[-2]
            q = self.linear_q(sf).reshape(*lead, seq_len, h_s, d_s)
            k = self.linear_k(sf).reshape(*lead, seq_len, h_s, d_s)
            v = self.linear_v(sf).reshape(*lead, seq_len, h_s, d_s)
            g = torch.sigmoid(self.linear_g(sf)).reshape(*lead, seq_len, h_s, d_s)
            b = self.linear_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (1.0 / math.sqrt(float(d_s))) + b
            logits = logits + (1.0 - sm.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, seq_len, h_s * d_s)
            return self.linear_o(out)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _TM(True)
            self.tri_mul_in = _TM(False)
            self.tri_att_start = _TATransposed(ending=False)
            self.tri_att_end = _TAUntransposed() if end_mode == "no_transpose" else _TATransposed(ending=True)
            if expose_attr:
                self.tri_att_end.end_bias_no_transpose = (end_mode == "no_transpose")  # type: ignore[attr-defined]
            self.pair_transition = _SwiGLU(c_z)
            self.attention_pair_bias = _APB()
            self.single_transition = _SwiGLU(c_s)

        def forward(self, s: torch.Tensor, z: torch.Tensor, sm: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            z = z + self.tri_att_start(z, pm)
            z = z + self.tri_att_end(z, pm)
            z = z + self.pair_transition(z)
            s = s + self.attention_pair_bias(s, z, sm)
            s = s + self.single_transition(s)
            return s, z

    class _Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_Block()])

        def forward(self, si: torch.Tensor, zij: torch.Tensor, si_mask: torch.Tensor | None = None, zij_mask: torch.Tensor | None = None):
            sm = torch.ones(si.shape[:-1], dtype=si.dtype, device=si.device) if si_mask is None else si_mask
            pm = torch.ones(zij.shape[:-1], dtype=zij.dtype, device=zij.device) if zij_mask is None else zij_mask
            for b in self.blocks:
                si, zij = b(si, zij, sm, pm)
            return si, zij

    m = _Stack().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_mask_preserve_invalid_residual_convert_and_openfold3(monkeypatch: pytest.MonkeyPatch):
    captured_pf_flags: list[int] = []
    captured_po_flags: list[int] = []
    orig_pf_op = torch.ops.ariax_formers.pairformer_fwd
    orig_po_op = torch.ops.ariax_formers.pair_only_fwd

    def _spy_pf(*args: Any) -> Any:
        captured_pf_flags.append(int(args[7]))
        return args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)

    def _spy_po(*args: Any) -> Any:
        captured_po_flags.append(int(args[5]))
        return args[0].clone(), torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _spy_pf)
    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", _spy_po)

    bit_all = int(OpFlag.MASK_ALL_VALID)
    bit_sep = int(OpFlag.MASK_SEPARABLE_PADDED)
    bit_pres = int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)

    s = torch.randn((1, 4, 16))
    z = torch.randn((1, 4, 4, 16))
    sm_all = torch.ones((1, 4))
    pm_all = torch.ones((1, 4, 4))
    sm_pad = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    pm_sep = sm_pad.unsqueeze(-1) * sm_pad.unsqueeze(-2)
    pm_hole = torch.ones((1, 4, 4))
    pm_hole[0, 1, 2] = 0.0

    # 1. openfold3.patch_module
    of3_mod = _make_mock_of3_block(end_mode="transpose", expose_attr=True)
    ref_s_hole, ref_z_hole = of3_mod(s, z, sm_all, pm_hole)
    assert of3_plugin.patch_module(of3_mod).active
    try:
        of3_mod(s, z, sm_all, pm_all)
        assert (captured_pf_flags[-1] & bit_all) and not (captured_pf_flags[-1] & bit_pres)
        of3_mod(s, z, sm_pad, pm_sep)
        assert (captured_pf_flags[-1] & bit_sep) and (captured_pf_flags[-1] & bit_pres)
        n_before_hole = len(captured_pf_flags)
        got_s_hole, got_z_hole = of3_mod(s, z, sm_all, pm_hole)
        assert len(captured_pf_flags) == n_before_hole  # failed open to stock
        assert float((got_s_hole - ref_s_hole).abs().max().item()) == 0.0
        assert float((got_z_hole - ref_z_hole).abs().max().item()) == 0.0
    finally:
        of3_plugin.unpatch_module(of3_mod)

    # 2. convert._run_native_dispatch (pairformer & pair_only)
    arch_pf = torch_convert.ArchitectureDescriptor(
        family="pairformer", dialect="boltz2", model_kind=int(ModelKind.BOLTZ2),
        n_blocks=1, C_z=16, C_mid=8, H_tri=2, D_tri=8, C_s=16, H_s=2, D_s=8,
        trans_factor=2, pair_trans_hidden=32, single_trans_hidden=32,
        norm_kind="LN", norm_has_offset=True, eps=1e-5, use_bias=False,
        tri_in_swap_ab=False, end_bias_no_transpose=False, trans_kind="swiglu",
        has_q_bias=True, mask_convention="pair_2d", attn_mask_bias=-1e6,
        requires_grad_mode="frozen_dgrad",
        op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB | OpFlag.SINGLE_Q_BIAS),
    ).with_fingerprint()
    desc_pf = torch_convert.ConvertedModuleDescriptor(
        path="pf", module_type="PF", arch=arch_pf, eligible=True,
        status="converted", reason="ok", detector="plugin:boltz2",
    )
    st_pf = torch_convert._ConvertedModuleState(
        path="pf",
        mod_ref=weakref.ref(of3_mod),
        saved_orig_forward=("del", None),
        orig_forward_ref=lambda: of3_mod.forward,
        desc=desc_pf,
        extractor=lambda _m: _make_pf_weights(),
        arg_style="generic",
        slab_op_flags=int(arch_pf.op_flags),
        cache=torch_convert.TorchWeightSlabCache(),
        report_ref=None,
        verify=False,
        enable_frozen_bwd=True,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=None,
    )
    torch_convert._run_native_dispatch(st_pf, "pairformer", {"s": s, "z": z, "seq_mask": sm_all, "pair_mask": pm_all}, save_for_bwd=False)
    assert (captured_pf_flags[-1] & bit_all) and not (captured_pf_flags[-1] & bit_pres)
    torch_convert._run_native_dispatch(st_pf, "pairformer", {"s": s, "z": z, "seq_mask": sm_pad, "pair_mask": pm_sep}, save_for_bwd=False)
    assert (captured_pf_flags[-1] & bit_sep) and (captured_pf_flags[-1] & bit_pres)
    n_pf_before_hole = len(captured_pf_flags)
    with pytest.raises(torch_convert._UnsupportedPairMaskError):
        torch_convert._run_native_dispatch(st_pf, "pairformer", {"s": s, "z": z, "seq_mask": sm_all, "pair_mask": pm_hole}, save_for_bwd=False)
    assert len(captured_pf_flags) == n_pf_before_hole

    arch_po = torch_convert.ArchitectureDescriptor(
        family="pair_only", dialect="boltz2", model_kind=int(ModelKind.BOLTZ2),
        n_blocks=1, C_z=16, C_mid=8, H_tri=2, D_tri=8, C_s=0, H_s=0, D_s=0,
        trans_factor=2, pair_trans_hidden=32, single_trans_hidden=0,
        norm_kind="LN", norm_has_offset=True, eps=1e-5, use_bias=False,
        tri_in_swap_ab=False, end_bias_no_transpose=False, trans_kind="swiglu",
        has_q_bias=False, mask_convention="pair_2d", attn_mask_bias=-1e6,
        requires_grad_mode="frozen_dgrad",
        op_flags=int(OpFlag.TRANS_SWIGLU),
    ).with_fingerprint()
    desc_po = torch_convert.ConvertedModuleDescriptor(
        path="po", module_type="PO", arch=arch_po, eligible=True,
        status="converted", reason="ok", detector="plugin:boltz2",
    )
    st_po = torch_convert._ConvertedModuleState(
        path="po",
        mod_ref=weakref.ref(of3_mod),
        saved_orig_forward=("del", None),
        orig_forward_ref=lambda: of3_mod.forward,
        desc=desc_po,
        extractor=lambda _m: _make_pf_weights(with_single=False),
        arg_style="pair_only",
        slab_op_flags=int(arch_po.op_flags),
        cache=torch_convert.TorchWeightSlabCache(),
        report_ref=None,
        verify=False,
        enable_frozen_bwd=True,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=None,
    )
    torch_convert._run_native_dispatch(st_po, "pair_only", {"z": z, "pair_mask": pm_all}, save_for_bwd=False)
    assert (captured_po_flags[-1] & bit_all) and not (captured_po_flags[-1] & bit_pres)
    n_po_before_hole = len(captured_po_flags)
    with pytest.raises(torch_convert._UnsupportedPairMaskError):
        torch_convert._run_native_dispatch(st_po, "pair_only", {"z": z, "pair_mask": pm_hole}, save_for_bwd=False)
    assert len(captured_po_flags) == n_po_before_hole
    _ = (orig_pf_op, orig_po_op)


# ---------------------------------------------------------------------------
# 4. OpenFold3 variant detection (probe + source + no dist metadata + lazy re-probe)
# ---------------------------------------------------------------------------


def test_openfold3_variant_autodetect_without_metadata(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AFM_OPENFOLD3_VERSION", raising=False)
    monkeypatch.delitem(sys.modules, "openfold3", raising=False)

    def _missing_pkg(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("openfold3")

    monkeypatch.setattr(importlib.metadata, "version", _missing_pkg)

    # A: No attributes, no package metadata, untransposed ending bias (v0.5.0 / v0.5.1).
    torch.manual_seed(101)
    m_050_nt = _make_mock_of3_block(end_mode="no_transpose", expose_attr=False)
    spec_050_nt = of3_plugin.detect_openfold3_module(m_050_nt)
    assert spec_050_nt is not None
    assert spec_050_nt.variant == "v0.5.0"
    assert spec_050_nt.end_bias_no_transpose is True
    assert spec_050_nt.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)

    # B: No attributes, no package metadata, transposed ending bias (v0.4.5).
    torch.manual_seed(102)
    m_045_tr = _make_mock_of3_block(end_mode="transpose", expose_attr=False)
    spec_045_tr = of3_plugin.detect_openfold3_module(m_045_tr)
    assert spec_045_tr is not None
    assert spec_045_tr.variant == "v0.4.5"
    assert spec_045_tr.end_bias_no_transpose is False
    assert not (spec_045_tr.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE))

    # C: Even when metadata falsely reports "0.4.5", orientation probe resolves v0.5.0 & gives exact parity!
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.4.5")
    spec_override = of3_plugin.detect_openfold3_module(m_050_nt)
    assert spec_override is not None and spec_override.variant == "v0.5.0"
    assert spec_override.end_bias_no_transpose is True

    s = torch.randn((1, 8, 16))
    z = torch.randn((1, 8, 8, 16))
    ref_s, ref_z = m_050_nt(s, z)
    assert of3_plugin.patch_module(m_050_nt).active
    try:
        got_s, got_z = m_050_nt(s, z)
        torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_z, ref_z, atol=1e-4, rtol=1e-4)
    finally:
        of3_plugin.unpatch_module(m_050_nt)

    # D: Zero-init weights at detect/patch time -> source inspection resolves orientation,
    #    and lazy re-probe updates cleanly once non-zero weights are loaded.
    monkeypatch.setattr(importlib.metadata, "version", _missing_pkg)
    m_zero = _make_mock_of3_block(end_mode="no_transpose", expose_attr=False, zero_init=True)
    # Source inspection sees linear_b(zn_orig) before z.transpose(-3, -2).
    assert of3_plugin._infer_of3_variant_from_source(m_zero.blocks[0].tri_att_end) is True
    assert of3_plugin._infer_of3_variant_from_source(m_045_tr.blocks[0].tri_att_end) is False

    # Force probe path by mocking source inspector to None during patch_module on zero-init weights.
    # Track H4 removed the silent ambiguous v0.5.0 guess: patch_module must fail closed without version_hint.
    monkeypatch.setattr(of3_plugin, "_infer_of3_variant_from_source", lambda _ta: None)
    assert not of3_plugin.patch_module(m_zero).active
    orig_fwd_zero = m_zero.forward
    assert of3_plugin.patch_module(m_zero, version_hint="0.5.0").active
    try:
        # Reinitialize with non-zero weights before first forward call.
        nn.init.normal_(m_zero.blocks[0].tri_att_end.linear_b.weight, std=0.2)
        nn.init.normal_(m_zero.blocks[0].tri_att_end.linear_o.weight, std=0.2)
        ref_s0, ref_z0 = orig_fwd_zero(s, z)
        got_s0, got_z0 = m_zero(s, z)
        torch.testing.assert_close(got_s0, ref_s0, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_z0, ref_z0, atol=1e-4, rtol=1e-4)
    finally:
        of3_plugin.unpatch_module(m_zero)


# ---------------------------------------------------------------------------
# 5. msa_module_fwd strips ONLY proven all-valid msa_mask (never inferred from pair_mask)
# ---------------------------------------------------------------------------


def test_msa_module_strips_only_proven_all_valid_msa_mask(monkeypatch: pytest.MonkeyPatch):
    captured: list[tuple[torch.Tensor, torch.Tensor, int]] = []

    class _MockExt:
        @staticmethod
        def afm_torch_has_cuda() -> int:
            return 1

        @staticmethod
        def afm_torch_msa_module_fwd(*args: Any) -> Any:
            # (m, z, msa_mask, pair_mask, slab, ws, model_kind, op_flags, ...)
            captured.append((args[2], args[3], int(args[7])))
            return args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _MockExt())
    monkeypatch.setattr(boltz2_plugin, "_is_tensor_stream_capturing", lambda _t: False)

    m = torch.randn((1, 4, 4, 8))
    z = torch.randn((1, 4, 4, 8))
    pm_all = torch.ones((1, 4, 4))
    pm_all._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    slab = torch.zeros((256,), dtype=torch.uint8)
    ws = torch.zeros((256,), dtype=torch.uint8)

    # 1. Explicitly tagged all_valid msa_mask -> stripped to empty u8.
    mm_tagged = torch.ones((1, 4, 4))
    mm_tagged._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    torch.ops.ariax_formers.msa_module_fwd(
        m, z, mm_tagged, pm_all, slab, ws, int(ModelKind.MSA_PAIRFORMER),
        int(OpFlag.TRANS_SWIGLU), 1, 8, 32, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, False,
    )
    assert captured[-1][0].numel() == 0 and captured[-1][0].dtype == torch.uint8

    # 2. Untagged all-ones msa_mask -> proven via cache & stripped even when pair_mask is opaque.
    pm_hole = torch.ones((1, 4, 4))
    pm_hole[0, 0, 1] = 0.0
    mm_ones = torch.ones((1, 4, 4))
    torch.ops.ariax_formers.msa_module_fwd(
        m, z, mm_ones, pm_hole, slab, ws, int(ModelKind.MSA_PAIRFORMER),
        int(OpFlag.TRANS_SWIGLU), 1, 8, 32, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, False,
    )
    assert captured[-1][0].numel() == 0 and captured[-1][1].numel() == 16

    # 3. Padded msa_mask MUST be preserved EVEN IF caller set MASK_ALL_VALID from pair_mask!
    mm_pad = torch.ones((1, 4, 4))
    mm_pad[0, 2, 3] = 0.0
    torch.ops.ariax_formers.msa_module_fwd(
        m, z, mm_pad, pm_all, slab, ws, int(ModelKind.MSA_PAIRFORMER),
        int(OpFlag.TRANS_SWIGLU | OpFlag.MASK_ALL_VALID), 1, 8, 32, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, False,
    )
    assert captured[-1][0].numel() == 16
    assert captured[-1][1].numel() == 0  # pair_mask stripped under MASK_ALL_VALID
    assert float(captured[-1][0][0, 2, 3].item()) == 0.0

    # 4. Tagged opaque msa_mask -> preserved verbatim.
    mm_opaque = torch.ones((1, 4, 4))
    mm_opaque._afm_mask_kind = "opaque"  # type: ignore[attr-defined]
    torch.ops.ariax_formers.msa_module_fwd(
        m, z, mm_opaque, pm_all, slab, ws, int(ModelKind.MSA_PAIRFORMER),
        int(OpFlag.TRANS_SWIGLU | OpFlag.MASK_ALL_VALID), 1, 8, 32, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, False,
    )
    assert captured[-1][0].numel() == 16

    # 5. boltz2.py MSAModule wrapper with msa_mask=None tags all_valid and passes stripped tensor.
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: None)
    seen_msa_op: list[torch.Tensor] = []
    orig_msa_op = torch.ops.ariax_formers.msa_module_fwd

    def _spy_msa_op(*args: Any) -> Any:
        seen_msa_op.append(args[2])
        return args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", _spy_msa_op)
    try:
        # Build minimal Boltz-2 MSAModule-like wrapper spec check via boltz2_plugin.patch_module.
        class _FakeMSA(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])

            def forward(self, z: torch.Tensor, m: torch.Tensor, msa_mask: Any = None, pair_mask: Any = None):
                return z, m

        fake_spec = boltz2_plugin.Boltz2ModuleSpec(
            kind="msa", n_blocks=1, c_z=8, c_z_mid=8, c_s=0, c_m=8, c_opm=32,
            h_tri=2, d_tri=4, h_s=0, d_s=0, h_msa=2, d_msa=4,
            pair_trans_hidden=16, single_trans_hidden=0, msa_trans_hidden=16,
            trans_factor=2, op_flags=int(OpFlag.TRANS_SWIGLU), norm_has_offset=True, eps_norm=1e-5,
            is_canonical_depth=False,
        )
        msa_mod = _FakeMSA().eval()
        monkeypatch.setattr(boltz2_plugin, "detect_boltz2_module", lambda _m: fake_spec)
        monkeypatch.setattr(boltz2_plugin, "_get_boltz2_slab", lambda *_a, **_kw: slab)
        assert boltz2_plugin.patch_module(msa_mod).active
        try:
            msa_mod(z, m, None, None)
            assert len(seen_msa_op) == 1
            assert getattr(seen_msa_op[-1], "_afm_mask_kind", None) == "all_valid"
        finally:
            boltz2_plugin.unpatch_module(msa_mod)
    finally:
        _ = orig_msa_op


# ---------------------------------------------------------------------------
# 6. D_tri <= 64 in _is_native_pf_bwd_supported + direct fwd BWD guards
# ---------------------------------------------------------------------------


def test_is_native_pf_bwd_supported_dtri64_and_direct_fwd_guards(monkeypatch: pytest.MonkeyPatch):
    base = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    # D_tri=64 accepted for H_tri <= 8.
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2), op_flags=base, c_z=256, h_tri=4, d_tri=64
    ) is True
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.PROTENIX_V2), op_flags=base, c_z=256, h_tri=8, d_tri=64
    ) is True
    # D_tri=128 and H_tri=16 rejected cleanly.
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2), op_flags=base, c_z=256, h_tri=4, d_tri=128
    ) is False
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2), op_flags=base, c_z=256, h_tri=16, d_tri=16
    ) is False
    # Precision / storage / model kind guards remain exact.
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2), op_flags=base | int(OpFlag.FAST_MXFP8), c_z=256, h_tri=4, d_tri=64
    ) is False
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2), op_flags=base | int(OpFlag.FAST_FP8_F16), c_z=256, h_tri=4, d_tri=64
    ) is False
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2), op_flags=base | int(OpFlag.COMP_HBM_STORAGE), c_z=256, h_tri=4, d_tri=64
    ) is False
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.BOLTZ2),
        op_flags=base | int(OpFlag.COMP_HBM_STORAGE | OpFlag.SKIP_TRIMUL),
        c_z=256, h_tri=4, d_tri=64,
    ) is True
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.MSA_PAIRFORMER), op_flags=base, c_z=256, h_tri=4, d_tri=64
    ) is False
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(ModelKind.DIFFUSION), op_flags=base, c_z=256, h_tri=4, d_tri=64
    ) is False

    # Direct pairformer_fwd / pair_only_fwd reject unsupported save_for_bwd=True on CUDA cleanly.
    class _MockExt:
        @staticmethod
        def afm_torch_has_cuda() -> int:
            return 1

        @staticmethod
        def afm_torch_pairformer_fwd(*args: Any) -> Any:
            return args[0].clone(), args[1].clone(), torch.empty((256,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_pair_only_fwd(*args: Any) -> Any:
            return args[0].clone(), torch.empty((256,), dtype=torch.uint8)

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _MockExt())
    s = torch.randn((1, 4, 16))
    z = torch.randn((1, 4, 4, 256))
    sm = torch.ones((1, 4))
    pm = torch.ones((1, 4, 4))
    slab = torch.zeros((256,), dtype=torch.uint8)
    ws = torch.zeros((256,), dtype=torch.uint8)

    with pytest.raises(NotImplementedError, match="pairformer_fwd backward unsupported"):
        torch.ops.ariax_formers.pairformer_fwd(
            s, z, sm, pm, slab, ws, int(ModelKind.BOLTZ2), base, 1, 128, 4, 128, 2, 8, 512, 32, 1e-5, -1e6, True, True
        )
    with pytest.raises(NotImplementedError, match="pair_only_fwd backward unsupported"):
        torch.ops.ariax_formers.pair_only_fwd(
            z, pm, slab, ws, int(ModelKind.BOLTZ2), int(OpFlag.TRANS_SWIGLU), 1, 128, 4, 128, 512, 1e-5, True, True
        )
    # D_tri=64 succeeds cleanly!
    _so, _zo, _t = torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm, pm, slab, ws, int(ModelKind.BOLTZ2), base, 1, 128, 4, 64, 2, 8, 512, 32, 1e-5, -1e6, True, True
    )
    assert _t.numel() == 256
    _zpo, _tpo = torch.ops.ariax_formers.pair_only_fwd(
        z, pm, slab, ws, int(ModelKind.BOLTZ2), int(OpFlag.TRANS_SWIGLU), 1, 128, 4, 64, 512, 1e-5, True, True
    )
    assert _tpo.numel() == 256


def test_pairformer_bwd_cuda_branch_no_nameerror(monkeypatch: pytest.MonkeyPatch):
    bwd_calls: list[tuple[int, int, int]] = []
    fwd_calls: list[bool] = []

    class _MockExt:
        @staticmethod
        def afm_torch_has_cuda() -> int:
            return 1

        @staticmethod
        def afm_torch_pairformer_fwd(*args: Any) -> Any:
            fwd_calls.append(bool(args[19]))
            return args[0].clone(), args[1].clone(), torch.empty((256,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_pairformer_bwd(*args: Any) -> Any:
            # (ds_out, dz_out, s, z, sm, pm, slab, ws, tape, model_kind, op_flags, n_blocks, c_z_mid, h_tri, d_tri, ...)
            bwd_calls.append((int(args[13]), int(args[14]), int(args[22])))
            return args[0].clone(), args[1].clone()

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _MockExt())
    base = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    s = torch.randn((1, 4, 16))
    z = torch.randn((1, 4, 4, 256))
    ds = torch.randn_like(s)
    dz = torch.randn_like(z)
    sm = torch.ones((1, 4))
    pm = torch.ones((1, 4, 4))
    slab = torch.zeros((256,), dtype=torch.uint8)
    ws = torch.zeros((256,), dtype=torch.uint8)
    tape = torch.zeros((256,), dtype=torch.uint8)

    # Forward with save_for_bwd=False keeps its forward guard intact on unsupported D_tri=128.
    torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm, pm, slab, ws, int(ModelKind.BOLTZ2), base, 1, 128, 4, 128, 2, 8, 512, 32, 1e-5, -1e6, True, False
    )
    assert fwd_calls == [False]

    # Backward on supported D_tri=64 calls native CUDA bwd cleanly with zero NameError.
    hits_before = torch_ops.get_native_pf_hit_counts().get("pairformer_bwd", 0)
    ds_in, dz_in = torch.ops.ariax_formers.pairformer_bwd(
        ds, dz, s, z, sm, pm, slab, ws, tape,
        int(ModelKind.BOLTZ2), base, 1, 128, 4, 64, 2, 8, 512, 32, 1e-5, -1e6, True, 0,
    )
    assert ds_in.shape == s.shape and dz_in.shape == z.shape
    assert bwd_calls == [(4, 64, 0)]
    assert torch_ops.get_native_pf_hit_counts().get("pairformer_bwd", 0) == hits_before + 1

    # Backward on unsupported D_tri=128 raises NotImplementedError (not NameError).
    with pytest.raises(NotImplementedError, match="backward unsupported"):
        torch.ops.ariax_formers.pairformer_bwd(
            ds, dz, s, z, sm, pm, slab, ws, tape,
            int(ModelKind.BOLTZ2), base, 1, 128, 4, 128, 2, 8, 512, 32, 1e-5, -1e6, True, 0,
        )


def test_tape_fits_budget_peak_scratch_8x1024_and_64x384(monkeypatch: pytest.MonkeyPatch):
    def _make_arch(n_blocks: int) -> Any:
        return torch_convert.ArchitectureDescriptor(
            family="pairformer",
            dialect="boltz2",
            model_kind=int(ModelKind.BOLTZ2),
            n_blocks=n_blocks,
            C_z=128,
            C_mid=128,
            H_tri=4,
            D_tri=32,
            C_s=384,
            H_s=16,
            D_s=24,
            trans_factor=4,
            pair_trans_hidden=512,
            single_trans_hidden=1536,
            norm_kind="LN",
            norm_has_offset=True,
            eps=1e-5,
            use_bias=False,
            tri_in_swap_ab=False,
            end_bias_no_transpose=False,
            trans_kind="swiglu",
            has_q_bias=False,
            mask_convention="pair_2d",
            attn_mask_bias=-1e6,
            requires_grad_mode="frozen_dgrad",
            op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
        ).with_fingerprint()

    arch_8 = _make_arch(8)
    arch_64 = _make_arch(64)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        inp_1024 = {
            "z": torch.empty((1, 1024, 1024, 128), dtype=torch.bfloat16, device="cuda:0"),
            "s": torch.empty((1, 1024, 384), dtype=torch.bfloat16, device="cuda:0"),
        }
        inp_1024_po = {
            "z": torch.empty((1, 1024, 1024, 128), dtype=torch.bfloat16, device="cuda:0"),
        }
        inp_256 = {
            "z": torch.empty((1, 256, 256, 128), dtype=torch.bfloat16, device="cuda:0"),
            "s": torch.empty((1, 256, 384), dtype=torch.bfloat16, device="cuda:0"),
        }
        inp_384 = {
            "z": torch.empty((1, 384, 384, 128), dtype=torch.bfloat16, device="cuda:0"),
            "s": torch.empty((1, 384, 384), dtype=torch.bfloat16, device="cuda:0"),
        }

    t0_1024 = torch_convert._estimate_tape_bytes(arch_8, inp_1024)
    out_1024, fwd_ws_1024, bwd_ws_1024 = torch_convert._estimate_pf_scratch_bytes(arch_8, inp_1024)
    fwd_peak_1024 = t0_1024 + out_1024 + fwd_ws_1024 + (32 << 20)
    full_peak_1024 = t0_1024 + out_1024 + max(fwd_ws_1024, bwd_ws_1024) + (32 << 20)
    assert fwd_peak_1024 > int(4.75 * (1024 ** 3))
    assert full_peak_1024 > fwd_peak_1024

    avail_box = {"free": int(3.5 * (1024 ** 3))}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (avail_box["free"], 96 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)

    # Analytical path: 8xC128 L=1024 MUST be rejected at 3.5 GiB AND 5.0 GiB free.
    assert torch_convert._tape_fits_budget(arch_8, inp_1024, 0.0) is False
    assert torch_convert._tape_fits_budget(arch_8, inp_1024_po, 0.0) is False
    avail_box["free"] = int(5.0 * (1024 ** 3))
    assert torch_convert._tape_fits_budget(arch_8, inp_1024, 0.0) is False

    # Native query_pairformer_sizes path: mocked CUDA ext is queried and respected.
    query_calls: list[dict[str, Any]] = []

    class _MockExtSizes:
        @staticmethod
        def afm_torch_has_cuda() -> int:
            return 1

        @staticmethod
        def afm_torch_query_sizes(*args: Any) -> list[int]:
            query_calls.append({"seq_len": args[2], "vram_budget_bytes": args[28]})
            return [256, 256, 2600 << 20, t0_1024, 32 << 20, 256]

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _MockExtSizes())
    monkeypatch.setattr(torch_ops, "detect_cuda_arch_id", lambda: 120)
    monkeypatch.setattr(torch_convert, "detect_cuda_arch_id", lambda: 120)
    avail_box["free"] = int(3.5 * (1024 ** 3))
    assert torch_convert._tape_fits_budget(arch_8, inp_1024, 0.0) is False
    assert query_calls == [{"seq_len": 1024, "vram_budget_bytes": 0}]

    # Plenty of VRAM (96 GiB GPU, ~90 GiB free): 64xC128 L=256/384 and 8xC128 L=1024 pass.
    avail_box["free"] = 90 << 30
    assert torch_convert._tape_fits_budget(arch_8, inp_1024, 0.0) is True
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: None)
    assert torch_convert._tape_fits_budget(arch_64, inp_256, 0.0) is True
    assert torch_convert._tape_fits_budget(arch_64, inp_256, 4.0) is True
    assert torch_convert._tape_fits_budget(arch_64, inp_384, 0.0) is True
    assert torch_convert._tape_fits_budget(arch_64, inp_384, 4.0) is True
    # Explicit budget_gb > 0 below T0 is still rejected even on a 96 GiB GPU.
    assert torch_convert._tape_fits_budget(arch_64, inp_384, 1.5) is False
