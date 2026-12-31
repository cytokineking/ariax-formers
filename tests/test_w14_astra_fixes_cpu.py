# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Targeted CPU regression tests for Wave 14 Astra post-audit fixes."""
from __future__ import annotations

import ctypes
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ariax_formers.plugins import esmfold2, ipa_models, sparse_models
from ariax_formers.torch import ipa_ops, ops as afm_ops, sparse_edge_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_CORE = REPO_ROOT / "csrc" / "core"


class _AfmEdgeAttnBwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
        ("d_out", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("edge_bias", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("d_q", ctypes.c_void_p),
        ("d_k", ctypes.c_void_p),
        ("d_v", ctypes.c_void_p),
        ("d_edge_bias", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_uint64),
    ]


class _AfmEdgeQueryArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("op_kind", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D_or_C", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class _AfmEdgeSizesV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("scratch_bytes", ctypes.c_uint64),
    ]


def test_sparse_edge_engine_extreme_neg_logits_bwd(tmp_path: Path) -> None:
    """P0 #7: Two equal logits of -1e9f must produce dV = [0.5, 0.5], never [1.0, 1.0]."""
    so_path = tmp_path / "libafm_edge_test.so"
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{CSRC_CORE}",
            str(CSRC_CORE / "engine" / "sparse_edge_engine.cpp"),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.afm_edge_query_sizes.argtypes = [ctypes.POINTER(_AfmEdgeQueryArgsV1), ctypes.POINTER(_AfmEdgeSizesV1)]
    lib.afm_edge_query_sizes.restype = ctypes.c_int32
    lib.afm_edge_attn_bwd.argtypes = [ctypes.POINTER(_AfmEdgeAttnBwdArgsV1), ctypes.c_void_p]
    lib.afm_edge_attn_bwd.restype = ctypes.c_int32

    qa = _AfmEdgeQueryArgsV1(
        struct_bytes=ctypes.sizeof(_AfmEdgeQueryArgsV1),
        op_kind=2,  # AFM_EDGE_OP_ATTN_BWD
        B=1, N_q=1, N_k=2, K=2, H=1, D_or_C=1, flags=2,  # HAS_EDGE_BIAS
    )
    sz = _AfmEdgeSizesV1(struct_bytes=ctypes.sizeof(_AfmEdgeSizesV1))
    assert lib.afm_edge_query_sizes(ctypes.byref(qa), ctypes.byref(sz)) == 0

    q = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
    k = torch.zeros(1, 2, 1, 1, dtype=torch.float32)
    v = torch.tensor([[[[1.0]], [[3.0]]]], dtype=torch.float32)
    nbr_idx = torch.tensor([[[0, 1]]], dtype=torch.int32)
    bias = torch.tensor([[[[-1e9], [-1e9]]]], dtype=torch.float32)
    # Deliberately poisoned FP32 LSE (-1e9 loses log(2)) matching forward output.
    lse = torch.tensor([[[-1e9]]], dtype=torch.float32)
    d_out = torch.ones(1, 1, 1, 1, dtype=torch.float32)
    d_q = torch.empty_like(q)
    d_k = torch.empty_like(k)
    d_v = torch.empty_like(v)
    d_bias = torch.empty_like(bias)
    scratch = torch.zeros(max(1, int(sz.scratch_bytes)), dtype=torch.uint8)

    args = _AfmEdgeAttnBwdArgsV1(
        struct_bytes=ctypes.sizeof(_AfmEdgeAttnBwdArgsV1),
        flags=2,
        B=1, N_q=1, N_k=2, K=2, H=1, D=1,
        scale=1.0,
        d_out=d_out.data_ptr(), q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(),
        nbr_idx=nbr_idx.data_ptr(), edge_bias=bias.data_ptr(), nbr_mask=None, lse=lse.data_ptr(),
        d_q=d_q.data_ptr(), d_k=d_k.data_ptr(), d_v=d_v.data_ptr(), d_edge_bias=d_bias.data_ptr(),
        scratch=scratch.data_ptr() if sz.scratch_bytes > 0 else None,
        scratch_bytes=int(sz.scratch_bytes),
    )
    assert lib.afm_edge_attn_bwd(ctypes.byref(args), None) == 0
    assert torch.allclose(d_v.reshape(-1), torch.tensor([0.5, 0.5]), atol=1e-6)


def test_sparse_edge_attn_masked_nan_and_all_neginf_bias() -> None:
    """P0 #5: Invalid indices clamped onto NaN K/V and all -inf biases produce zero NaNs."""
    q = torch.randn(1, 2, 1, 4, dtype=torch.float32, requires_grad=True)
    k = torch.randn(1, 3, 1, 4, dtype=torch.float32)
    v = torch.randn(1, 3, 1, 4, dtype=torch.float32)
    k_nan = k.clone()
    v_nan = v.clone()
    # Index 0 holds NaN; row 0 only references it via masked sentinel -1.
    k_nan[0, 0] = float("nan")
    v_nan[0, 0] = float("nan")
    k_nan.requires_grad_(True)
    v_nan.requires_grad_(True)

    nbr_idx = torch.tensor([[[1, -1], [1, 2]]], dtype=torch.int64)
    bias = torch.tensor([[[[0.0], [0.0]], [[float("-inf")], [float("-inf")]]]], dtype=torch.float32, requires_grad=True)

    out = sparse_edge_ops.edge_attention(q, k_nan, v_nan, nbr_idx, edge_bias=bias)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[0, 0], v[0, 1], atol=1e-6)
    assert torch.equal(out[0, 1], torch.zeros_like(out[0, 1]))
    out.sum().backward()
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k_nan.grad).all()
    assert torch.isfinite(v_nan.grad).all()
    assert torch.isfinite(bias.grad).all()
    assert torch.equal(v_nan.grad[0, 0], torch.zeros_like(v_nan.grad[0, 0]))

    # Direct custom_op fwd/bwd path.
    out_op, lse_op = torch.ops.ariax_formers.edge_attn_fwd(q.detach(), k_nan.detach(), v_nan.detach(), nbr_idx, bias.detach(), None, 0.5)
    assert torch.isfinite(out_op).all() and torch.isfinite(lse_op).all()
    assert torch.equal(out_op[0, 1], torch.zeros_like(out_op[0, 1]))
    dq, dk, dv, db = torch.ops.ariax_formers.edge_attn_bwd(
        torch.ones_like(out_op), q.detach(), k_nan.detach(), v_nan.detach(), nbr_idx, bias.detach(), None, out_op, lse_op, 0.5
    )
    assert all(torch.isfinite(t).all() for t in (dq, dk, dv, db))


def test_ipa_masked_nan_values_and_pair_features() -> None:
    """P0 #6: Masked NaN v_scalar, v_pts, and z must not poison unmasked queries."""
    gen = torch.Generator().manual_seed(3)
    b, n, h, c_h, p, c_z = 1, 3, 2, 4, 2, 3
    q_s = torch.randn(b, n, h, c_h, generator=gen, requires_grad=True)
    k_s = torch.randn(b, n, h, c_h, generator=gen, requires_grad=True)
    v_s_clean = torch.randn(b, n, h, c_h, generator=gen)
    v_s_nan = v_s_clean.clone()
    v_s_nan[0, 2] = float("nan")
    v_s_nan.requires_grad_(True)
    q_p = torch.randn(b, n, h, p, 3, generator=gen)
    k_p = torch.randn(b, n, h, p, 3, generator=gen)
    v_p_nan = torch.randn(b, n, h, p, 3, generator=gen)
    v_p_nan[0, 2] = float("nan")
    rot = torch.eye(3).view(1, 1, 3, 3).expand(b, n, 3, 3).contiguous()
    trans = torch.zeros(b, n, 3)
    hw = torch.ones(h)
    z_clean = torch.randn(b, n, n, c_z, generator=gen)
    z_nan = z_clean.clone()
    z_nan[0, 0, 2] = float("nan")
    z_nan[0, 2, :] = float("nan")
    z_nan[0, :, 2] = float("nan")
    z_nan.requires_grad_(True)
    mask = torch.tensor([[True, True, False]])

    o_s, o_pl, o_pn, o_p = ipa_ops.invariant_point_attention(
        q_s, k_s, v_s_nan, q_p, k_p, v_p_nan, rot, trans, hw, z=z_nan, mask=mask
    )
    assert torch.isfinite(o_s[0, :2]).all()
    assert torch.isfinite(o_pl[0, :2]).all()
    assert torch.isfinite(o_pn[0, :2]).all()
    assert torch.isfinite(o_p[0, :2]).all()

    loss = o_s[0, :2].sum() + o_pl[0, :2].sum() + o_pn[0, :2].sum() + o_p[0, :2].sum()
    loss.backward()
    assert torch.isfinite(q_s.grad[0, :2]).all()
    assert torch.isfinite(k_s.grad[0, :2]).all()
    assert torch.isfinite(v_s_nan.grad[0, :2]).all()
    assert torch.isfinite(z_nan.grad[0, :2, :2]).all()


def test_ipa_bf16_scalar_preserves_fp32_geometry_and_autocast() -> None:
    """P1 #2: BF16 scalars keep FP32 point outputs and autocast does not downcast rigid math."""
    gen = torch.Generator().manual_seed(11)
    b, n, h, c_h, p = 1, 4, 2, 4, 2
    q_s = torch.randn(b, n, h, c_h, dtype=torch.bfloat16, generator=gen)
    k_s = torch.randn(b, n, h, c_h, dtype=torch.bfloat16, generator=gen)
    v_s = torch.randn(b, n, h, c_h, dtype=torch.bfloat16, generator=gen)
    q_p = torch.randn(b, n, h, p, 3, dtype=torch.float32, generator=gen)
    k_p = torch.randn(b, n, h, p, 3, dtype=torch.float32, generator=gen)
    v_p = torch.randn(b, n, h, p, 3, dtype=torch.float32, generator=gen)
    rot = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3).expand(b, n, 3, 3).contiguous()
    trans = torch.tensor([[[100.0, 0.0, 0.0]]] * n, dtype=torch.float32).transpose(0, 1).contiguous()
    hw = torch.ones(h, dtype=torch.float32)

    o_s, o_pl, o_pn, _ = ipa_ops.invariant_point_attention(q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw)
    assert o_s.dtype == torch.bfloat16
    assert o_pl.dtype == torch.float32
    assert o_pn.dtype == torch.float32

    o_s_ng, o_pl_ng, o_pn_ng, _ = ipa_ops.ipa_fwd(
        q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw
    )
    assert o_s_ng.dtype == torch.bfloat16
    assert o_pl_ng.dtype == torch.float32
    assert o_pn_ng.dtype == torch.float32

    # Rigid transform helper stays FP32 even under BF16 CPU autocast.
    pts_exact = ipa_ops._apply_rigid(torch, rot, trans, q_p)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        pts_ac = ipa_ops._apply_rigid(torch, rot, trans, q_p)
        inv_ac = ipa_ops._apply_rigid_inv(torch, rot, trans, pts_ac)
    assert pts_ac.dtype == torch.float32 and inv_ac.dtype == torch.float32
    assert torch.equal(pts_ac, pts_exact)
    assert torch.allclose(inv_ac, q_p, atol=1e-4)


def test_explicit_zero_ipa_scales_and_nonpositive_edge_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #3: Native bypass guards trigger on all-zero IPA scales and nonpositive edge scales."""
    monkeypatch.setattr(ipa_ops, "_get_native_op", lambda name: (_ for _ in ()).throw(AssertionError(f"should not call {name}")))
    # All-zero scales explicitly passed -> _try_native_ipa_fwd returns None even for a CUDA-like check.
    fake_t = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), dtype=torch.float32)
    assert (
        ipa_ops._try_native_ipa_fwd(
            fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t, fake_t,
            None, None, None,
            logit_scale_scalar=0.0, logit_scale_point=0.0, logit_scale_pair=0.0,
            raw_head_weights=False, eps=1e-8,
        )
        is None
    )

    # Explicit edge_attention scale=0.0 produces uniform attention (ignores logits).
    q = torch.randn(1, 2, 1, 4)
    k = torch.randn(1, 2, 1, 4)
    v = torch.tensor([[[[2.0, 0.0, 0.0, 0.0]], [[6.0, 0.0, 0.0, 0.0]]]])
    idx = torch.tensor([[[0, 1], [0, 1]]])
    out = sparse_edge_ops.edge_attention(q, k, v, idx, scale=0.0)
    assert torch.allclose(out[..., 0], torch.full((1, 2, 1), 4.0), atol=1e-6)


def test_knn_autograd_dist_formula_and_equal_length_cross_knn(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #4, #5, #6: kNN grad works, distance uses sqrt(d^2+eps), cross-kNN keeps diagonal."""
    cq = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]], requires_grad=True)
    ck = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]], requires_grad=True)
    idx, dist, nm, _, _ = sparse_edge_ops.edge_knn_build(cq, ck, k=2, exclude_self=True, num_rbf=0, eps=1e-2)
    # Equal-length cross-kNN keeps diagonal (0 -> 0 at distance sqrt(0 + 1e-2) = 0.1).
    assert nm.all()
    assert int(idx[0, 0, 0]) == 0
    assert math.isclose(float(dist[0, 0, 0].detach()), math.sqrt(1e-2), rel_tol=1e-6)
    dist.sum().backward()
    assert cq.grad is not None and ck.grad is not None
    assert torch.isfinite(cq.grad).all() and torch.isfinite(ck.grad).all()

    # Verify dispatch boundary sends exclude_self=False for equal-length cross-kNN.
    seen: list[bool] = []
    monkeypatch.setattr(sparse_edge_ops, "_same_cuda_device", lambda *a: True)
    def _fake_op(*args):
        seen.append(args[5])
        return (idx, dist, nm, None, None)
    monkeypatch.setattr(sparse_edge_ops, "_get_native_op", lambda _name: _fake_op)
    sparse_edge_ops.edge_knn_build(cq.detach(), ck.detach(), k=2, exclude_self=True, num_rbf=0, eps=1e-2)
    assert seen == [False]

    # LigandMPNN _dist wrapper returns sqrt(d^2 + eps) directly without double correction.
    class _Feat:
        top_k = 2
        def _dist(self, X, mask, eps=1e-6):
            raise AssertionError("fallback not expected")
    monkeypatch.setattr(sparse_models, "native_trunk_enabled", lambda: True)
    monkeypatch.setattr(sparse_models, "_get_native_op", lambda _n: None, raising=False)
    monkeypatch.setattr(sparse_edge_ops, "_same_cuda_device", lambda *a: False)
    feat = _Feat()
    wrapped = sparse_models._make_dist_wrapper(feat._dist)
    x = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]])
    d_out, _ = wrapped(feat, x, torch.ones(1, 2), eps=1e-2)
    assert math.isclose(float(d_out[0, 0, 0]), math.sqrt(1e-2), rel_tol=1e-6)
    assert math.isclose(float(d_out[0, 0, 1]), math.sqrt(25.0 + 1e-2), rel_tol=1e-6)


def test_edge_reduce_mean_fractional_weights_and_max_lowest_slot() -> None:
    """P1 #7, #8: MEAN sums finite positive mask weights; MAX bwd uses saved lowest-slot argmax."""
    src = torch.tensor([[[2.0], [4.0]]], requires_grad=True)
    idx = torch.tensor([[[0, 1]]])
    mask = torch.tensor([[[0.5, 0.5]]])
    out = sparse_edge_ops.edge_message_reduce(src, idx, nbr_mask=mask, reduce_op="mean")
    # sum = 6, weight_sum = 1.0, denom = max(1.0, 1.0) = 1.0 -> 6.0 (matches CUDA).
    assert torch.allclose(out, torch.tensor([[[6.0]]]))
    out.sum().backward()
    assert torch.allclose(src.grad, torch.tensor([[[1.0], [1.0]]]))

    out_op, am_op = torch.ops.ariax_formers.edge_message_reduce_fwd(src.detach(), idx, None, None, False, mask, "mean")
    assert torch.allclose(out_op, torch.tensor([[[6.0]]]))
    d_src_op, _, _ = torch.ops.ariax_formers.edge_message_reduce_bwd(
        torch.ones_like(out_op), src.detach(), idx, None, None, False, mask, "mean", out_op, am_op
    )
    assert torch.allclose(d_src_op, torch.tensor([[[1.0], [1.0]]]))

    # MAX tie routes gradient solely to lowest slot (0) in both sparse_edge_ops and custom_op.
    src_m = torch.tensor([[[3.0], [3.0]]], requires_grad=True)
    out_m = sparse_edge_ops.edge_message_reduce(src_m, idx, reduce_op="max")
    out_m.sum().backward()
    assert torch.allclose(src_m.grad, torch.tensor([[[1.0], [0.0]]]))

    out_mop, am_mop = torch.ops.ariax_formers.edge_message_reduce_fwd(src_m.detach(), idx, None, None, False, None, "max")
    assert int(am_mop[0, 0, 0]) == 0
    d_src_mop, _, _ = torch.ops.ariax_formers.edge_message_reduce_bwd(
        torch.ones_like(out_mop), src_m.detach(), idx, None, None, False, None, "max", out_mop, am_mop
    )
    assert torch.allclose(d_src_mop, torch.tensor([[[1.0], [0.0]]]))


def test_empty_tensors_and_wrapped_ipa_n0() -> None:
    """P1 #9: B=0, K=0 backward, and wrapped IPA N=0 succeed cleanly."""
    # B=0 edge attention & reduce
    q0 = torch.empty(0, 3, 2, 4)
    k0 = torch.empty(0, 5, 2, 4)
    v0 = torch.empty(0, 5, 2, 4)
    i0 = torch.empty(0, 3, 2, dtype=torch.int64)
    out_a = sparse_edge_ops.edge_attention(q0, k0, v0, i0)
    assert out_a.shape == (0, 3, 2, 4)
    s0 = torch.empty(0, 5, 4)
    out_r = sparse_edge_ops.edge_message_reduce(s0, i0, reduce_op="mean")
    assert out_r.shape == (0, 3, 4)

    # K=0 direct custom_op backward
    qk = torch.randn(1, 2, 1, 4)
    ik = torch.empty(1, 2, 0, dtype=torch.int64)
    ok, lsek = torch.ops.ariax_formers.edge_attn_fwd(qk, qk, qk, ik)
    dq, dk, dv, _ = torch.ops.ariax_formers.edge_attn_bwd(torch.zeros_like(ok), qk, qk, qk, ik, None, None, ok, lsek)
    assert dq.shape == qk.shape and dk.shape == qk.shape and dv.shape == qk.shape
    sk = torch.randn(1, 2, 4)
    ork, amk = torch.ops.ariax_formers.edge_message_reduce_fwd(sk, ik, None, None, False, None, "max")
    dsk, _, _ = torch.ops.ariax_formers.edge_message_reduce_bwd(torch.zeros_like(ork), sk, ik, None, None, False, None, "max", ork, amk)
    assert dsk.shape == sk.shape

    # N=0 wrapped BioEmu-style IPA
    class _EmptyIPA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.no_heads = 2
            self.c_hidden = 4
            self.no_qk_points = 1
            self.no_v_points = 1
            self.linear_q = nn.Linear(8, 8)
            self.linear_k = nn.Linear(8, 8)
            self.linear_v = nn.Linear(8, 8)
            self.linear_q_points = nn.Linear(8, 6)
            self.linear_k_points = nn.Linear(8, 6)
            self.linear_v_points = nn.Linear(8, 6)
            self.head_weights = nn.Parameter(torch.zeros(2))
            self.linear_out = nn.Linear(2 * (4 + 4), 8)
        def forward(self, s, r, mask=None):
            return torch.zeros_like(s)

    m = _EmptyIPA()
    ipa_models.patch_ipa_module(m)
    s = torch.empty(1, 0, 8)
    r = (torch.empty(1, 0, 3, 3), torch.empty(1, 0, 3))
    plan = ipa_models._prepare_ipa_dispatch(m, "bioemu", "auto", True, (s, r), {})
    assert plan is not None
    assert ipa_models._run_ipa_plan(m, plan).shape == (1, 0, 8)
    assert m(s, r).shape == (1, 0, 8)


def test_sparse_models_decoder_bool_mask_single_fallback_and_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #10 & #11: bool [B,N] mask binds to mask_V; orig_fn called once; graph capture skips .item()."""
    monkeypatch.setattr(sparse_models, "native_trunk_enabled", lambda: True)

    class _Dec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c = 8
            self.scale = 1.0
            self.W1 = nn.Linear(2 * c, c)
            self.W2 = nn.Linear(c, c)
            self.W3 = nn.Linear(c, c)
            self.act = nn.GELU()
            self.norm1 = nn.LayerNorm(c)
            self.norm2 = nn.LayerNorm(c)
            self.dense = nn.Linear(c, c)
        def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
            raise AssertionError("native path should handle bool mask_V")

    dec = _Dec()
    hv = torch.randn(1, 3, 8)
    he = torch.randn(1, 3, 2, 8)
    mv_bool = torch.tensor([[True, False, True]])
    plan = sparse_models._prepare_mpnn_layer(dec, is_enc=False, args=(hv, he, mv_bool), kwargs={})
    assert plan is not None and plan["E_idx"] is None and plan["mask_V"] is mv_bool
    out = sparse_models._run_mpnn_layer(dec, plan)
    assert out.shape == (1, 3, 8)
    assert torch.equal(out[0, 1], torch.zeros_like(out[0, 1]))

    # Single execution of orig_fn on exception in both wrappers.
    for make_wrap in (sparse_models._make_dist_wrapper, sparse_models._make_cross_knn_wrapper):
        calls = 0
        def _boom(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            raise RuntimeError("boom")
        wrapped = make_wrap(_boom)
        with pytest.raises(RuntimeError, match="boom"):
            wrapped(SimpleNamespace(), torch.zeros(2))
        assert calls == 1

    # Graph capture check skips .item().
    class _NoItemMask:
        shape = (1, 2)
        def __ne__(self, _other):
            return self
        def all(self):
            return self
        def item(self):
            raise AssertionError(".item() must not be called during CUDA graph capture")
    class _FakeCudaX:
        ndim = 3
        shape = (1, 2, 3)
        is_cuda = True
        def is_floating_point(self):
            return True
    orig_calls = 0
    def _orig(self, *args, **kwargs):
        nonlocal orig_calls
        orig_calls += 1
        return "fallback"
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    wrapped_dist = sparse_models._make_dist_wrapper(_orig)
    assert wrapped_dist(SimpleNamespace(top_k=1), _FakeCudaX(), _NoItemMask()) == "fallback"
    assert orig_calls == 1


def test_ipa_models_two_arg_point_proj_declines_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #12: Nested .linear wrapper requiring (s, r) declines native IPA dispatch cleanly."""
    monkeypatch.setattr(ipa_models, "native_trunk_enabled", lambda: True)

    class _FramePtsProj(nn.Module):
        def __init__(self, c_s: int, out_f: int) -> None:
            super().__init__()
            self.linear = nn.Linear(c_s, out_f)
        def forward(self, s, r):
            return self.linear(s)

    class _OpenFoldWithFramePts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.no_heads = 2
            self.c_hidden = 4
            self.no_qk_points = 1
            self.no_v_points = 1
            self.linear_q = nn.Linear(8, 8)
            self.linear_kv = nn.Linear(8, 16)
            self.linear_q_points = _FramePtsProj(8, 6)
            self.linear_kv_points = _FramePtsProj(8, 12)
            self.linear_b = nn.Linear(4, 2)
            self.head_weights = nn.Parameter(torch.zeros(2))
            self.linear_out = nn.Linear(2 * (4 + 4 + 4), 8)
        def forward(self, s, z, r, mask=None):
            return torch.full_like(s, 7.0)

    m = _OpenFoldWithFramePts()
    s = torch.randn(1, 3, 8)
    z = torch.randn(1, 3, 3, 4)
    r = (torch.eye(3).view(1, 1, 3, 3).expand(1, 3, 3, 3), torch.zeros(1, 3, 3))
    assert ipa_models._prepare_ipa_dispatch(m, "openfold", "auto", True, (s, z, r), {}) is None
    ipa_models.patch_ipa_module(m)
    assert torch.all(m(s, z, r) == 7.0)


def test_esmfold2_swa_rejects_conflicting_windows() -> None:
    """P1 #13: Parent config.half_window=64 must not mask block half_window=32."""
    mod = SimpleNamespace(config=SimpleNamespace(half_window=64))
    blk_conflict = SimpleNamespace(half_window=32)
    assert esmfold2._swa_resolve_half_window(mod, blk_conflict, None) == -1
    blk_consistent = SimpleNamespace(window_size=128)
    assert esmfold2._swa_resolve_half_window(mod, blk_consistent, None) == 64


def test_ops_eligibility_guards_and_lse_sq_dist_reuse() -> None:
    """P0 #4 & P1 #1: Python eligibility rejects N_q > INT32_MAX-1 and LSE reuses sq_dist."""
    huge_q = SimpleNamespace(
        is_cuda=True, device=torch.device("cpu"), dtype=torch.float32, ndim=4, shape=(1, (1 << 32) + 1, 1, 4)
    )
    ok_k = SimpleNamespace(
        is_cuda=True, device=torch.device("cpu"), dtype=torch.float32, ndim=4, shape=(1, 4, 1, 4)
    )
    ok_idx = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), ndim=3, shape=(1, 4, 2))
    assert not afm_ops._edge_attn_native_eligible(huge_q, ok_k, ok_k, ok_idx, None, None)

    huge_idx = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), ndim=3, shape=(1, (1 << 32) + 1, 2))
    ok_src = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), dtype=torch.float32, ndim=3, shape=(1, 4, 8))
    assert not afm_ops._edge_reduce_native_eligible(ok_src, huge_idx, None, None, None, "sum")

    q_s = torch.randn(1, 3, 2, 4)
    k_s = torch.randn(1, 3, 2, 4)
    sq_dist = torch.rand(1, 3, 3, 2)
    w_h = torch.ones(2)
    lse = afm_ops._ipa_ref_lse_from_inputs(
        q_s, k_s, sq_dist, w_h, None, None, n_qp=2, s_scalar=0.5, s_point=0.25, s_pair=0.0
    )
    assert lse.shape == (1, 2, 3) and torch.isfinite(lse).all()
