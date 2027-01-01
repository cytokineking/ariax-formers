# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 1 Track 2A CPU tests: batched B > 1 Pairformer/pair-only reference & tape sizing."""
from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from ariax_formers.torch import ModelKind, OpFlag, pack_ref_slab
from ariax_formers.torch import ops as torch_ops


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    if float(af.norm()) == 0.0 and float(bf.norm()) == 0.0:
        return 1.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


def _make_esmfold2_weights(
    c_z: int,
    *,
    c_s: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    seed: int = 123,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden_z = 2 * c_z
    params: dict[str, nn.Parameter] = {
        "b0.tm_out.ln_in.w": nn.Parameter(torch.ones(c_z)),
        "b0.tm_out.ln_in.b": nn.Parameter(torch.zeros(c_z)),
        "b0.tm_out.ln_out.w": nn.Parameter(torch.ones(c_z)),
        "b0.tm_out.ln_out.b": nn.Parameter(torch.zeros(c_z)),
        "b0.tm_out.pa.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_out.ga.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_out.pb.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_out.gb.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_out.o.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_out.go.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_in.ln_in.w": nn.Parameter(torch.ones(c_z)),
        "b0.tm_in.ln_in.b": nn.Parameter(torch.zeros(c_z)),
        "b0.tm_in.ln_out.w": nn.Parameter(torch.ones(c_z)),
        "b0.tm_in.ln_out.b": nn.Parameter(torch.zeros(c_z)),
        "b0.tm_in.pa.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_in.ga.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_in.pb.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_in.gb.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_in.o.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tm_in.go.w": nn.Parameter(torch.randn(c_z, c_z, generator=gen) * 0.08),
        "b0.tz.ln.w": nn.Parameter(torch.ones(c_z)),
        "b0.tz.ln.b": nn.Parameter(torch.zeros(c_z)),
        "b0.tz.a.w": nn.Parameter(torch.randn(hidden_z, c_z, generator=gen) * 0.08),
        "b0.tz.b.w": nn.Parameter(torch.randn(hidden_z, c_z, generator=gen) * 0.08),
        "b0.tz.o.w": nn.Parameter(torch.randn(c_z, hidden_z, generator=gen) * 0.08),
    }
    if c_s > 0:
        assert h_s * d_s == c_s
        hidden_s = 2 * c_s
        params.update({
            "b0.apb.ln_s.w": nn.Parameter(torch.ones(c_s)),
            "b0.apb.ln_s.b": nn.Parameter(torch.zeros(c_s)),
            "b0.apb.ln_z.w": nn.Parameter(torch.ones(c_z)),
            "b0.apb.ln_z.b": nn.Parameter(torch.zeros(c_z)),
            "b0.apb.q.w": nn.Parameter(torch.randn(c_s, c_s, generator=gen) * 0.08),
            "b0.apb.k.w": nn.Parameter(torch.randn(c_s, c_s, generator=gen) * 0.08),
            "b0.apb.v.w": nn.Parameter(torch.randn(c_s, c_s, generator=gen) * 0.08),
            "b0.apb.g.w": nn.Parameter(torch.randn(c_s, c_s, generator=gen) * 0.08),
            "b0.apb.z.w": nn.Parameter(torch.randn(h_s, c_z, generator=gen) * 0.08),
            "b0.apb.o.w": nn.Parameter(torch.randn(c_s, c_s, generator=gen) * 0.08),
            "b0.ts.ln.w": nn.Parameter(torch.ones(c_s)),
            "b0.ts.ln.b": nn.Parameter(torch.zeros(c_s)),
            "b0.ts.a.w": nn.Parameter(torch.randn(hidden_s, c_s, generator=gen) * 0.08),
            "b0.ts.b.w": nn.Parameter(torch.randn(hidden_s, c_s, generator=gen) * 0.08),
            "b0.ts.o.w": nn.Parameter(torch.randn(c_s, hidden_s, generator=gen) * 0.08),
        })
    raw = {k: v.detach().clone() for k, v in params.items()}
    return params, raw


def _make_prefix_masks(valid_lens: list[int], seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(valid_lens)
    sm = torch.zeros((bsz, seq_len), dtype=torch.float32)
    for b, vlen in enumerate(valid_lens):
        sm[b, :vlen] = 1.0
    pm = sm.unsqueeze(-1) * sm.unsqueeze(-2)
    return sm, pm


@pytest.mark.parametrize("c_z", [16, 256])
@pytest.mark.parametrize("bsz", [1, 2, 4])
def test_esmfold2_pair_only_batched_parity_and_no_param_grad(c_z: int, bsz: int) -> None:
    torch.manual_seed(7 + c_z + bsz)
    seq_len = 6
    flags = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU)
    params, raw = _make_esmfold2_weights(c_z, seed=11 + c_z)
    slab = pack_ref_slab(raw, model_kind=int(ModelKind.ESMFOLD2), op_flags=flags, n_blocks=1)
    ws = torch.empty((0,), dtype=torch.uint8)

    valid_lens = [seq_len - (b % 4) for b in range(bsz)]
    _, pm = _make_prefix_masks(valid_lens, seq_len)
    z0 = torch.randn((bsz, seq_len, seq_len, c_z), dtype=torch.float32)
    dz_target = torch.randn_like(z0)

    # Inference (save_for_bwd=False).
    with torch.no_grad():
        z_out_inf, tape_inf = torch.ops.ariax_formers.pair_only_fwd(
            z0, pm, slab, ws, int(ModelKind.ESMFOLD2), flags,
            1, c_z, 0, 0, 2 * c_z, 1e-5, True, False,
        )
    assert z_out_inf.shape == z0.shape
    assert tape_inf.numel() == 0

    # Training/autograd (save_for_bwd=True).
    z_bat = z0.clone().requires_grad_(True)
    z_out_bat, tape_bat = torch.ops.ariax_formers.pair_only_fwd(
        z_bat, pm, slab, ws, int(ModelKind.ESMFOLD2), flags,
        1, c_z, 0, 0, 2 * c_z, 1e-5, True, True,
    )
    assert tape_bat.numel() > 0
    assert (z_out_bat.detach() - z_out_inf).abs().max().item() <= 1e-6
    (z_out_bat * dz_target).sum().backward()
    assert z_bat.grad is not None and torch.isfinite(z_bat.grad).all()

    # Zero param.grad creation.
    for p in params.values():
        assert p.grad is None

    # Compare each lane against independent B=1 execution.
    for b in range(bsz):
        z_lane = z0[b : b + 1].clone().requires_grad_(True)
        pm_lane = pm[b : b + 1]
        z_out_lane, _ = torch.ops.ariax_formers.pair_only_fwd(
            z_lane, pm_lane, slab, ws, int(ModelKind.ESMFOLD2), flags,
            1, c_z, 0, 0, 2 * c_z, 1e-5, True, True,
        )
        (z_out_lane * dz_target[b : b + 1]).sum().backward()
        assert z_lane.grad is not None
        assert _cosine(z_out_bat[b], z_out_lane[0]) >= 0.99999
        assert _cosine(z_bat.grad[b], z_lane.grad[0]) >= 0.9999
        assert (z_out_bat[b] - z_out_lane[0]).abs().max().item() <= 1e-5
        assert (z_bat.grad[b] - z_lane.grad[0]).abs().max().item() <= 5e-5


@pytest.mark.parametrize("bsz", [1, 2, 4])
def test_esmfold2_pairformer_with_single_batched_parity(bsz: int) -> None:
    torch.manual_seed(42 + bsz)
    seq_len, c_z, c_s, h_s, d_s = 6, 16, 16, 2, 8
    flags = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    params, raw = _make_esmfold2_weights(c_z, c_s=c_s, h_s=h_s, d_s=d_s, seed=29)
    slab = pack_ref_slab(raw, model_kind=int(ModelKind.ESMFOLD2), op_flags=flags, n_blocks=1)
    ws = torch.empty((0,), dtype=torch.uint8)

    valid_lens = [seq_len - (b % 4) for b in range(bsz)]
    sm, pm = _make_prefix_masks(valid_lens, seq_len)
    s0 = torch.randn((bsz, seq_len, c_s), dtype=torch.float32)
    z0 = torch.randn((bsz, seq_len, seq_len, c_z), dtype=torch.float32)
    ds_t = torch.randn_like(s0)
    dz_t = torch.randn_like(z0)

    s_bat = s0.clone().requires_grad_(True)
    z_bat = z0.clone().requires_grad_(True)
    s_out_bat, z_out_bat, tape_bat = torch.ops.ariax_formers.pairformer_fwd(
        s_bat, z_bat, sm, pm, slab, ws, int(ModelKind.ESMFOLD2), flags,
        1, c_z, 0, 0, h_s, d_s, 2 * c_z, 2 * c_s, 1e-5, -1e6, True, True,
    )
    assert s_out_bat.shape == s0.shape and z_out_bat.shape == z0.shape
    assert tape_bat.numel() > 0
    ((s_out_bat * ds_t).sum() + (z_out_bat * dz_t).sum()).backward()
    assert s_bat.grad is not None and z_bat.grad is not None
    for p in params.values():
        assert p.grad is None

    for b in range(bsz):
        s_lane = s0[b : b + 1].clone().requires_grad_(True)
        z_lane = z0[b : b + 1].clone().requires_grad_(True)
        s_out_lane, z_out_lane, _ = torch.ops.ariax_formers.pairformer_fwd(
            s_lane, z_lane, sm[b : b + 1], pm[b : b + 1], slab, ws,
            int(ModelKind.ESMFOLD2), flags,
            1, c_z, 0, 0, h_s, d_s, 2 * c_z, 2 * c_s, 1e-5, -1e6, True, True,
        )
        ((s_out_lane * ds_t[b : b + 1]).sum() + (z_out_lane * dz_t[b : b + 1]).sum()).backward()
        assert s_lane.grad is not None and z_lane.grad is not None
        assert _cosine(s_out_bat[b], s_out_lane[0]) >= 0.99999
        assert _cosine(z_out_bat[b], z_out_lane[0]) >= 0.99999
        assert _cosine(s_bat.grad[b], s_lane.grad[0]) >= 0.9999
        assert _cosine(z_bat.grad[b], z_lane.grad[0]) >= 0.9999
        assert (s_out_bat[b] - s_out_lane[0]).abs().max().item() <= 1e-5
        assert (z_out_bat[b] - z_out_lane[0]).abs().max().item() <= 1e-5
        assert (s_bat.grad[b] - s_lane.grad[0]).abs().max().item() <= 1e-5
        assert (z_bat.grad[b] - z_lane.grad[0]).abs().max().item() <= 1e-5


@pytest.mark.parametrize("with_single", [False, True])
def test_distinct_per_lane_masks_zero_cross_lane_leakage(with_single: bool) -> None:
    torch.manual_seed(99)
    bsz, seq_len, c_z = 4, 6, 16
    c_s, h_s, d_s = (16, 2, 8) if with_single else (0, 0, 0)
    flags = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU)
    if with_single:
        flags |= int(OpFlag.SINGLE_APB)
    params, raw = _make_esmfold2_weights(c_z, c_s=c_s, h_s=h_s, d_s=d_s, seed=55)
    slab = pack_ref_slab(raw, model_kind=int(ModelKind.ESMFOLD2), op_flags=flags, n_blocks=1)
    ws = torch.empty((0,), dtype=torch.uint8)

    valid_lens = [6, 4, 3, 2]
    sm, pm = _make_prefix_masks(valid_lens, seq_len)
    z_base = torch.randn((bsz, seq_len, seq_len, c_z), dtype=torch.float32)
    s_base = (
        torch.randn((bsz, seq_len, c_s), dtype=torch.float32)
        if with_single
        else torch.empty((0,), dtype=torch.float32)
    )
    sm_arg = sm if with_single else torch.empty((0,), dtype=torch.float32)

    def _run(s_in: torch.Tensor, z_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_req = z_in.clone().requires_grad_(True)
        if with_single:
            s_req = s_in.clone().requires_grad_(True)
            s_out, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                s_req, z_req, sm_arg, pm, slab, ws, int(ModelKind.ESMFOLD2), flags,
                1, c_z, 0, 0, h_s, d_s, 2 * c_z, 2 * c_s, 1e-5, -1e6, True, True,
            )
            loss = (z_out * pm.unsqueeze(-1)).sum() + (s_out * sm.unsqueeze(-1)).sum()
            loss.backward()
            assert s_req.grad is not None and z_req.grad is not None
            return s_out.detach(), z_out.detach(), s_req.grad.detach(), z_req.grad.detach()
        z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
            z_req, pm, slab, ws, int(ModelKind.ESMFOLD2), flags,
            1, c_z, 0, 0, 2 * c_z, 1e-5, True, True,
        )
        loss = (z_out * pm.unsqueeze(-1)).sum()
        loss.backward()
        assert z_req.grad is not None
        empty = torch.empty((0,), dtype=torch.float32)
        return empty, z_out.detach(), empty, z_req.grad.detach()

    s_out0, z_out0, ds0, dz0 = _run(s_base, z_base)

    # Valid-only loss MUST produce exactly 0.0 gradient on masked tail positions.
    for b, vlen in enumerate(valid_lens):
        if vlen < seq_len:
            tail_pm = pm[b] == 0
            assert float(dz0[b][tail_pm].abs().max().item()) == 0.0
            if with_single:
                tail_sm = sm[b] == 0
                assert float(ds0[b][tail_sm].abs().max().item()) == 0.0

    # Perturbing lane b's entire input and padded tail has EXACTLY 0.0 effect on lanes b' != b.
    z_pert = z_base.clone()
    z_pert[1] += 37.5
    s_pert = s_base.clone()
    if with_single:
        s_pert[1] -= 21.25
    s_out1, z_out1, ds1, dz1 = _run(s_pert, z_pert)
    for b in (0, 2, 3):
        assert float((z_out1[b] - z_out0[b]).abs().max().item()) == 0.0
        assert float((dz1[b] - dz0[b]).abs().max().item()) == 0.0
        if with_single:
            assert float((s_out1[b] - s_out0[b]).abs().max().item()) == 0.0
            assert float((ds1[b] - ds0[b]).abs().max().item()) == 0.0

    # Perturbing masked tail inside lane 2 has EXACTLY 0.0 effect on valid outputs/grads of lane 2.
    z_tail = z_base.clone()
    z_tail[2, 3:, :, :] += 99.0
    z_tail[2, :, 3:, :] -= 88.0
    s_tail = s_base.clone()
    if with_single:
        s_tail[2, 3:, :] += 55.0
    s_out2, z_out2, ds2, dz2 = _run(s_tail, z_tail)
    assert float((z_out2[2, :3, :3, :] - z_out0[2, :3, :3, :]).abs().max().item()) == 0.0
    assert float((dz2[2, :3, :3, :] - dz0[2, :3, :3, :]).abs().max().item()) == 0.0
    if with_single:
        assert float((s_out2[2, :3, :] - s_out0[2, :3, :]).abs().max().item()) == 0.0
        assert float((ds2[2, :3, :] - ds0[2, :3, :]).abs().max().item()) == 0.0

    for p in params.values():
        assert p.grad is None


def test_broadcast_masks_match_expanded_masks() -> None:
    torch.manual_seed(314)
    bsz, seq_len, c_z, c_s, h_s, d_s = 3, 6, 16, 16, 2, 8
    flags_po = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU)
    flags_pf = flags_po | int(OpFlag.SINGLE_APB)
    _, raw = _make_esmfold2_weights(c_z, c_s=c_s, h_s=h_s, d_s=d_s, seed=71)
    slab_po = pack_ref_slab(raw, model_kind=int(ModelKind.ESMFOLD2), op_flags=flags_po, n_blocks=1)
    slab_pf = pack_ref_slab(raw, model_kind=int(ModelKind.ESMFOLD2), op_flags=flags_pf, n_blocks=1)
    ws = torch.empty((0,), dtype=torch.uint8)

    sm_1d = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    pm_2d = sm_1d.unsqueeze(-1) * sm_1d.unsqueeze(-2)
    sm_1b = sm_1d.unsqueeze(0)
    pm_1b = pm_2d.unsqueeze(0)
    sm_exp = sm_1b.expand(bsz, seq_len).contiguous()
    pm_exp = pm_1b.expand(bsz, seq_len, seq_len).contiguous()

    z0 = torch.randn((bsz, seq_len, seq_len, c_z))
    s0 = torch.randn((bsz, seq_len, c_s))
    dz_t = torch.randn_like(z0)
    ds_t = torch.randn_like(s0)

    def _run_po(pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zr = z0.clone().requires_grad_(True)
        zo, _ = torch.ops.ariax_formers.pair_only_fwd(
            zr, pm, slab_po, ws, int(ModelKind.ESMFOLD2), flags_po,
            1, c_z, 0, 0, 2 * c_z, 1e-5, True, True,
        )
        (zo * dz_t).sum().backward()
        assert zr.grad is not None
        return zo.detach(), zr.grad.detach()

    z_exp, dz_exp = _run_po(pm_exp)
    for pm_bcast in (pm_1b, pm_2d):
        z_bc, dz_bc = _run_po(pm_bcast)
        assert float((z_bc - z_exp).abs().max().item()) == 0.0
        assert float((dz_bc - dz_exp).abs().max().item()) == 0.0

    def _run_pf(sm: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sr = s0.clone().requires_grad_(True)
        zr = z0.clone().requires_grad_(True)
        so, zo, _ = torch.ops.ariax_formers.pairformer_fwd(
            sr, zr, sm, pm, slab_pf, ws, int(ModelKind.ESMFOLD2), flags_pf,
            1, c_z, 0, 0, h_s, d_s, 2 * c_z, 2 * c_s, 1e-5, -1e6, True, True,
        )
        ((so * ds_t).sum() + (zo * dz_t).sum()).backward()
        assert sr.grad is not None and zr.grad is not None
        return so.detach(), zo.detach(), sr.grad.detach(), zr.grad.detach()

    so_exp, zo_exp, ds_exp, dz_exp_pf = _run_pf(sm_exp, pm_exp)
    for sm_bcast, pm_bcast in ((sm_1b, pm_1b), (sm_1d, pm_2d)):
        so_bc, zo_bc, ds_bc, dz_bc = _run_pf(sm_bcast, pm_bcast)
        assert float((so_bc - so_exp).abs().max().item()) == 0.0
        assert float((zo_bc - zo_exp).abs().max().item()) == 0.0
        assert float((ds_bc - ds_exp).abs().max().item()) == 0.0
        assert float((dz_bc - dz_exp_pf).abs().max().item()) == 0.0

    # Rank-3 z with [1, L, L] pair_mask and [1, L] seq_mask preserves rank-3 output shape.
    so3, zo3, _ = torch.ops.ariax_formers.pairformer_fwd(
        s0[0], z0[0], sm_1b, pm_1b, slab_pf, ws, int(ModelKind.ESMFOLD2), flags_pf,
        1, c_z, 0, 0, h_s, d_s, 2 * c_z, 2 * c_s, 1e-5, -1e6, True, False,
    )
    assert so3.shape == (seq_len, c_s)
    assert zo3.shape == (seq_len, seq_len, c_z)


def test_batched_tape_sizing_meta_and_fake_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    align = 256
    def _a256(x: int) -> int:
        return (x + align - 1) & ~(align - 1)

    # 1. _compute_pf_t0_tape_bytes scales by B with 256B lane alignment.
    t0_b1 = torch_ops._compute_pf_t0_tape_bytes(
        num_blocks=8, seq_len=64, c_z=256, c_s=128, has_single=True, b_samples=1
    )
    t0_default = torch_ops._compute_pf_t0_tape_bytes(
        num_blocks=8, seq_len=64, c_z=256, c_s=128, has_single=True
    )
    assert t0_b1 == t0_default and t0_b1 > 0
    for bsz in (2, 4):
        assert torch_ops._compute_pf_t0_tape_bytes(
            num_blocks=8, seq_len=64, c_z=256, c_s=128, has_single=True, b_samples=bsz
        ) == bsz * _a256(t0_b1)

    # 2. _query_pf_bwd_tape_bytes_meta with fake CUDA tensors (including objects without .ndim).
    class _FakeCudaT:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.is_cuda = True
            self.shape = shape

        def numel(self) -> int:
            return math.prod(self.shape)

    flags_pf = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    flags_po = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU)

    # T0 (budget=0)
    z3 = _FakeCudaT((64, 64, 256))
    z1 = _FakeCudaT((1, 64, 64, 256))
    s2 = _FakeCudaT((64, 128))
    s1 = _FakeCudaT((1, 64, 128))
    lane_t0_pf = torch_ops._query_pf_bwd_tape_bytes_meta(
        z3, s2, flags_pf, 4, True, c_z_mid=0, h_s=4, d_s=32, vram_budget_bytes=0, model_kind=int(ModelKind.ESMFOLD2)
    )
    assert lane_t0_pf == torch_ops._query_pf_bwd_tape_bytes_meta(
        z1, s1, flags_pf, 4, True, c_z_mid=0, h_s=4, d_s=32, vram_budget_bytes=0, model_kind=int(ModelKind.ESMFOLD2)
    )
    for bsz in (2, 4):
        zb = _FakeCudaT((bsz, 64, 64, 256))
        sb = _FakeCudaT((bsz, 64, 128))
        assert torch_ops._query_pf_bwd_tape_bytes_meta(
            zb, sb, flags_pf, 4, True, c_z_mid=0, h_s=4, d_s=32, vram_budget_bytes=0, model_kind=int(ModelKind.ESMFOLD2)
        ) == bsz * _a256(lane_t0_pf)

    # Graded budget splits budget // B per lane.
    total_budget = 64 << 20
    for bsz in (2, 4):
        zb = _FakeCudaT((bsz, 64, 64, 256))
        sb = _FakeCudaT((bsz, 64, 128))
        expected_lane = torch_ops._query_pf_bwd_tape_bytes_meta(
            z1, s1, flags_pf, 4, True, c_z_mid=0, h_s=4, d_s=32,
            vram_budget_bytes=total_budget // bsz, model_kind=int(ModelKind.ESMFOLD2),
        )
        got = torch_ops._query_pf_bwd_tape_bytes_meta(
            zb, sb, flags_pf, 4, True, c_z_mid=0, h_s=4, d_s=32,
            vram_budget_bytes=total_budget, model_kind=int(ModelKind.ESMFOLD2),
        )
        assert got == bsz * _a256(expected_lane)

    # 3. _pairformer_fwd_fake / _pair_only_fwd_fake scale tape bytes by B on CUDA FakeTensors.
    with FakeTensorMode():
        for bsz in (1, 2, 4):
            fz = torch.empty((bsz, 32, 32, 128), dtype=torch.bfloat16, device="cuda")
            fs = torch.empty((bsz, 32, 64), dtype=torch.bfloat16, device="cuda")
            fsm = torch.ones((bsz, 32), dtype=torch.uint8, device="cuda")
            fpm = torch.ones((bsz, 32, 32), dtype=torch.uint8, device="cuda")
            fslab = torch.empty((256,), dtype=torch.uint8, device="cuda")
            fws = torch.empty((256,), dtype=torch.uint8, device="cuda")
            so_f, zo_f, tp_pf = torch_ops._pairformer_fwd_fake(
                fs, fz, fsm, fpm, fslab, fws,
                int(ModelKind.ESMFOLD2), flags_pf, 2, 0, 0, 0, 2, 32, 256, 128,
                1e-5, -1e6, True, True, total_budget, None,
            )
            zo_po, tp_po = torch_ops._pair_only_fwd_fake(
                fz, fpm, fslab, fws,
                int(ModelKind.ESMFOLD2), flags_po, 2, 0, 0, 0, 256,
                1e-5, True, True, total_budget,
            )
            assert so_f.shape == fs.shape and zo_f.shape == fz.shape and zo_po.shape == fz.shape
            fz_1 = torch.empty((1, 32, 32, 128), dtype=torch.bfloat16, device="cuda")
            fs_1 = torch.empty((1, 32, 64), dtype=torch.bfloat16, device="cuda")
            lane_pf = torch_ops._query_pf_bwd_tape_bytes_meta(
                fz_1, fs_1, flags_pf, 2, True, c_z_mid=0, h_s=2, d_s=32,
                vram_budget_bytes=total_budget // bsz, model_kind=int(ModelKind.ESMFOLD2),
            )
            lane_po = torch_ops._query_pf_bwd_tape_bytes_meta(
                fz_1, None, flags_po, 2, True, c_z_mid=0,
                vram_budget_bytes=total_budget // bsz, model_kind=int(ModelKind.ESMFOLD2),
            )
            assert tp_pf.numel() == (lane_pf if bsz == 1 else bsz * _a256(lane_pf))
            assert tp_po.numel() == (lane_po if bsz == 1 else bsz * _a256(lane_po))

    # 4. query_pairformer_sizes scales bwd_tape_bytes by B (256B-aligned per lane) and keeps scratch single-lane.
    calls: list[dict[str, Any]] = []
    unaligned_lane_tape = 1000  # deliberately not 256B-aligned

    class _MockExt:
        @staticmethod
        def afm_torch_has_cuda() -> int:
            return 1

        @staticmethod
        def afm_torch_query_sizes(*args: Any) -> list[int]:
            calls.append({"b_samples": args[25], "vram_budget_bytes": args[28]})
            return [256, 4096, 8192, unaligned_lane_tape, 32 << 20, 256]

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _MockExt())
    monkeypatch.setattr(torch_ops, "detect_cuda_arch_id", lambda *_a, **_k: 120)
    for bsz in (1, 2, 4):
        calls.clear()
        sz = torch_ops.query_pairformer_sizes(
            torch.empty((bsz, 32, 32, 128), dtype=torch.bfloat16),
            model_kind=int(ModelKind.ESMFOLD2),
            op_flags=flags_po,
            n_blocks=2,
            c_z_mid=0,
            save_for_bwd=True,
            vram_budget_bytes=total_budget,
        )
        assert sz is not None
        assert calls == [{"b_samples": 1, "vram_budget_bytes": total_budget // bsz}]
        assert sz["fwd_scratch_bytes"] == 8192
        assert sz["bwd_tape_bytes"] == (unaligned_lane_tape if bsz == 1 else bsz * _a256(unaligned_lane_tape))


def test_strip_redundant_masks_preserves_batched_shapes() -> None:
    dev = torch.device("cpu")
    sm = torch.ones((4, 6), dtype=torch.uint8)
    pm = torch.ones((4, 6, 6), dtype=torch.uint8)

    sm_out, pm_out = torch_ops._strip_redundant_masks_for_cuda(sm, pm, 0, dev)
    assert sm_out is sm and pm_out is pm

    sm_sep, pm_sep = torch_ops._strip_redundant_masks_for_cuda(
        sm, pm, int(OpFlag.MASK_SEPARABLE_PADDED), dev
    )
    assert sm_sep is sm and pm_sep is not None and pm_sep.numel() == 0

    sm_av, pm_av = torch_ops._strip_redundant_masks_for_cuda(
        sm, pm, int(OpFlag.MASK_ALL_VALID), dev
    )
    assert sm_av is not None and sm_av.numel() == 0
    assert pm_av is not None and pm_av.numel() == 0


def test_fake_tensor_tape_sizing_includes_single_apb_olse_caches() -> None:
    """FakeTensor tape sizing matches native pf_bwd_plan_tape_from_cfg save_apb_olse=True."""
    a256 = lambda n: (n + 255) & ~255
    bsz, seq_len, c_z, c_s, h_s, d_s = 2, 64, 256, 128, 4, 32
    flags = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    z = torch.empty((bsz, seq_len, seq_len, c_z), dtype=torch.bfloat16)
    s = torch.empty((bsz, seq_len, c_s), dtype=torch.bfloat16)
    # T1A + T1B + T2 for 1 block under 64 MiB total budget (32 MiB per lane):
    # z_in + s_in + apb_o + apb_lse + apb_bias + s_post + 2*tm_cll + 2*z_tm
    z_b = seq_len * seq_len * c_z * 2
    s_b = seq_len * c_s * 2
    apb_o_b = seq_len * h_s * d_s * 2
    apb_lse_b = h_s * seq_len * 4
    apb_bias_b = h_s * seq_len * seq_len * 2
    lane_expected = a256(
        a256(z_b)
        + a256(s_b)
        + a256(apb_o_b)
        + a256(apb_lse_b)
        + a256(apb_bias_b)
        + a256(s_b)
        + 2 * a256(z_b)
        + 2 * a256(z_b)
    )
    with FakeTensorMode():
        fz = torch.empty((bsz, seq_len, seq_len, c_z), dtype=torch.bfloat16, device="cuda")
        fs = torch.empty((bsz, seq_len, c_s), dtype=torch.bfloat16, device="cuda")
        got = torch_ops._query_pf_bwd_tape_bytes_meta(
            fz,
            fs,
            flags,
            n_blocks=1,
            save_for_bwd=True,
            c_z_mid=c_z,
            h_tri=0,
            d_tri=0,
            h_s=h_s,
            d_s=d_s,
            vram_budget_bytes=64 << 20,
            model_kind=int(ModelKind.ESMFOLD2),
        )
    assert got == bsz * lane_expected
    # Spot check exact SingleAPB O + LSE contribution across B=2 lanes: 2 * (16384 + 1024) = 34816 B.
    assert bsz * (a256(apb_o_b) + a256(apb_lse_b)) == 34816
