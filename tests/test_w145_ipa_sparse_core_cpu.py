# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification tests for Wave 14.5-B / Wave 15.3 IPA & Sparse-Edge core fixes."""
from __future__ import annotations

import ctypes
import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ariax_formers.plugins import ipa_models, sparse_models
from ariax_formers.torch import ipa_ops, ops as afm_ops, sparse_edge_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_CORE = REPO_ROOT / "csrc" / "core"


class _AfmIpaConfigV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("C_h", ctypes.c_uint32),
        ("N_qp", ctypes.c_uint32),
        ("N_vp", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("logit_scale_scalar", ctypes.c_float),
        ("logit_scale_point", ctypes.c_float),
        ("logit_scale_pair", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class _AfmIpaSizesV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("fwd_ws_bytes", ctypes.c_uint64),
        ("bwd_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class _AfmIpaFwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("cfg", _AfmIpaConfigV1),
        ("q_scalar", ctypes.c_void_p),
        ("k_scalar", ctypes.c_void_p),
        ("v_scalar", ctypes.c_void_p),
        ("q_pts", ctypes.c_void_p),
        ("k_pts", ctypes.c_void_p),
        ("v_pts", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("trans", ctypes.c_void_p),
        ("head_weights", ctypes.c_void_p),
        ("pair_bias", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("out_scalar", ctypes.c_void_p),
        ("out_pts_local", ctypes.c_void_p),
        ("out_pts_norm", ctypes.c_void_p),
        ("out_pair", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class _AfmIpaBwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("cfg", _AfmIpaConfigV1),
        ("q_scalar", ctypes.c_void_p),
        ("k_scalar", ctypes.c_void_p),
        ("v_scalar", ctypes.c_void_p),
        ("q_pts", ctypes.c_void_p),
        ("k_pts", ctypes.c_void_p),
        ("v_pts", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("trans", ctypes.c_void_p),
        ("head_weights", ctypes.c_void_p),
        ("pair_bias", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("out_scalar", ctypes.c_void_p),
        ("out_pts_local", ctypes.c_void_p),
        ("out_pts_norm", ctypes.c_void_p),
        ("out_pair", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("d_out_scalar", ctypes.c_void_p),
        ("d_out_pts_local", ctypes.c_void_p),
        ("d_out_pts_norm", ctypes.c_void_p),
        ("d_out_pair", ctypes.c_void_p),
        ("d_q_scalar", ctypes.c_void_p),
        ("d_k_scalar", ctypes.c_void_p),
        ("d_v_scalar", ctypes.c_void_p),
        ("d_q_pts", ctypes.c_void_p),
        ("d_k_pts", ctypes.c_void_p),
        ("d_v_pts", ctypes.c_void_p),
        ("d_rot", ctypes.c_void_p),
        ("d_trans", ctypes.c_void_p),
        ("d_head_weights", ctypes.c_void_p),
        ("d_pair_bias", ctypes.c_void_p),
        ("d_z", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


def test_opt_mask_and_weight_mask_to_f32() -> None:
    """Binary masks map NaN/Inf/-1/0 -> 0 and >0 -> 1; weight masks preserve BF16 [0.5, 0.5]."""
    assert afm_ops._opt_mask_to_f32(None) is None
    assert afm_ops._opt_weight_mask_to_f32(None) is None

    vals = [float("nan"), float("inf"), float("-inf"), -1.0, 0.0, 0.5, 1.0, 2.5]
    expected_bin = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    expected_wt = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 2.5], dtype=torch.float32)

    for dt in (torch.float32, torch.float16, torch.bfloat16):
        m = torch.tensor(vals, dtype=dt)
        bm = afm_ops._opt_mask_to_f32(m)
        wm = afm_ops._opt_weight_mask_to_f32(m)
        assert bm is not None and bm.dtype == torch.float32
        assert wm is not None and wm.dtype == torch.float32
        assert torch.equal(bm, expected_bin)
        assert torch.equal(wm, expected_wt)

    mi = torch.tensor([-2, -1, 0, 1, 3], dtype=torch.int64)
    assert torch.equal(afm_ops._opt_mask_to_f32(mi), torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0]))
    assert torch.equal(afm_ops._opt_weight_mask_to_f32(mi), torch.tensor([0.0, 0.0, 0.0, 1.0, 3.0]))

    mb = torch.tensor([False, True, False])
    assert torch.equal(afm_ops._opt_mask_to_f32(mb), torch.tensor([0.0, 1.0, 0.0]))
    assert torch.equal(afm_ops._opt_weight_mask_to_f32(mb), torch.tensor([0.0, 1.0, 0.0]))

    # End-to-end BF16 REDUCE_MEAN weight preservation: [0.5, 0.5] -> sum=6.0, w_sum=1.0 -> exact 6.0.
    src = torch.tensor([[[2.0], [4.0]]], dtype=torch.bfloat16)
    idx = torch.tensor([[[0, 1]]], dtype=torch.int64)
    w_bf16 = torch.tensor([[[0.5, 0.5]]], dtype=torch.bfloat16)
    w_f32 = afm_ops._opt_weight_mask_to_f32(w_bf16)
    out_op, am_op = torch.ops.ariax_formers.edge_message_reduce_fwd(src, idx, None, None, False, w_f32, "mean")
    assert torch.allclose(out_op.float(), torch.tensor([[[6.0]]]))
    d_src, _, _ = torch.ops.ariax_formers.edge_message_reduce_bwd(
        torch.ones_like(out_op), src, idx, None, None, False, w_f32, "mean", out_op, am_op
    )
    assert torch.allclose(d_src.float(), torch.tensor([[[1.0], [1.0]]]))


def test_ipa_fwd_skips_out_pair_clone_without_grad() -> None:
    """ipa_fwd custom_op returns out_p_saved=None in no_grad/inference_mode and clones when grad needed."""
    b, n, h, c_h, p, c_z = 1, 3, 2, 4, 1, 4
    qs = torch.randn(b, n, h, c_h)
    ks = torch.randn(b, n, h, c_h)
    vs = torch.randn(b, n, h, c_h)
    qp = torch.randn(b, n, h, p, 3)
    kp = torch.randn(b, n, h, p, 3)
    vp = torch.randn(b, n, h, p, 3)
    rot = torch.eye(3).view(1, 1, 3, 3).expand(b, n, 3, 3).contiguous()
    tr = torch.zeros(b, n, 3)
    hw = torch.ones(h)
    z = torch.randn(b, n, n, c_z)

    with torch.no_grad():
        res_ng = torch.ops.ariax_formers.ipa_fwd(
            qs, ks, vs, qp, kp, vp, rot, tr, hw, None, z, None, 0.0, 0.0, 0.0, False, 1e-8
        )
        assert res_ng[3] is not None
        assert res_ng[4] is None

    with torch.inference_mode():
        res_inf = torch.ops.ariax_formers.ipa_fwd(
            qs, ks, vs, qp, kp, vp, rot, tr, hw, None, z, None, 0.0, 0.0, 0.0, False, 1e-8
        )
        assert res_inf[3] is not None
        assert res_inf[4] is None

    qs_g = qs.clone().requires_grad_(True)
    res_g = torch.ops.ariax_formers.ipa_fwd(
        qs_g, ks, vs, qp, kp, vp, rot, tr, hw, None, z, None, 0.0, 0.0, 0.0, False, 1e-8
    )
    assert res_g[3] is not None and res_g[4] is not None
    assert res_g[3].data_ptr() != res_g[4].data_ptr()
    assert torch.equal(res_g[3], res_g[4])


def test_ipa_engine_extreme_neg_logits_bwd(tmp_path: Path) -> None:
    """Two equal logits of -1e9f in ipa_engine.cpp must give dV = [0.5, 0.5] and dZ = [0.5, 0.5]."""
    so_path = tmp_path / "libafm_ipa_test.so"
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{CSRC_CORE}",
            "-DAFM_IPA_HAS_CUDA=0",
            str(CSRC_CORE / "engine" / "ipa_engine.cpp"),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.afm_ipa_query_sizes.argtypes = [ctypes.POINTER(_AfmIpaConfigV1), ctypes.POINTER(_AfmIpaSizesV1)]
    lib.afm_ipa_query_sizes.restype = ctypes.c_int32
    lib.afm_ipa_fwd.argtypes = [ctypes.POINTER(_AfmIpaFwdArgsV1), ctypes.c_void_p]
    lib.afm_ipa_fwd.restype = ctypes.c_int32
    lib.afm_ipa_bwd.argtypes = [ctypes.POINTER(_AfmIpaBwdArgsV1), ctypes.c_void_p]
    lib.afm_ipa_bwd.restype = ctypes.c_int32

    flags = (1 << 0) | (1 << 1) | (1 << 2)  # HAS_PAIR_BIAS | HAS_PAIR_VAL | HAS_MASK
    cfg = _AfmIpaConfigV1(
        struct_bytes=ctypes.sizeof(_AfmIpaConfigV1),
        arch_id=0,
        B=1,
        N=2,
        H=1,
        C_h=1,
        N_qp=0,
        N_vp=1,
        C_z=1,
        flags=flags,
        logit_scale_scalar=1.0,
        logit_scale_point=0.0,
        logit_scale_pair=1.0,
        eps=1e-8,
    )
    sz = _AfmIpaSizesV1(struct_bytes=ctypes.sizeof(_AfmIpaSizesV1))
    assert lib.afm_ipa_query_sizes(ctypes.byref(cfg), ctypes.byref(sz)) == 0

    q_s = torch.zeros(1, 2, 1, 1, dtype=torch.float32)
    k_s = torch.zeros(1, 2, 1, 1, dtype=torch.float32)
    v_s = torch.tensor([[[[1.0]], [[3.0]]]], dtype=torch.float32)
    v_p = torch.tensor([[[[[1.0, 0.0, 0.0]]]], [[[[3.0, 0.0, 0.0]]]]], dtype=torch.float32)
    rot = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3).expand(1, 2, 3, 3).contiguous()
    tr = torch.zeros(1, 2, 3, dtype=torch.float32)
    pb = torch.tensor([[[[-1e9], [-1e9]], [[-1e9], [-1e9]]]], dtype=torch.float32)
    z = torch.tensor([[[[1.0], [3.0]], [[1.0], [3.0]]]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0]], dtype=torch.float32)

    out_s = torch.empty_like(v_s)
    out_pl = torch.empty_like(v_p)
    out_pn = torch.empty(1, 2, 1, 1, dtype=torch.float32)
    out_p = torch.empty(1, 2, 1, 1, dtype=torch.float32)
    lse = torch.empty(1, 1, 2, dtype=torch.float32)
    fws = torch.zeros(max(1, int(sz.fwd_ws_bytes)), dtype=torch.uint8)
    bws = torch.zeros(max(1, int(sz.bwd_ws_bytes)), dtype=torch.uint8)

    fargs = _AfmIpaFwdArgsV1(
        struct_bytes=ctypes.sizeof(_AfmIpaFwdArgsV1),
        cfg=cfg,
        q_scalar=q_s.data_ptr(), k_scalar=k_s.data_ptr(), v_scalar=v_s.data_ptr(),
        q_pts=None, k_pts=None, v_pts=v_p.data_ptr(),
        rot=rot.data_ptr(), trans=tr.data_ptr(), head_weights=None,
        pair_bias=pb.data_ptr(), z=z.data_ptr(), mask=mask.data_ptr(),
        out_scalar=out_s.data_ptr(), out_pts_local=out_pl.data_ptr(),
        out_pts_norm=out_pn.data_ptr(), out_pair=out_p.data_ptr(),
        lse=lse.data_ptr(), ws=fws.data_ptr(), ws_bytes=int(sz.fwd_ws_bytes),
    )
    assert lib.afm_ipa_fwd(ctypes.byref(fargs), None) == 0
    assert torch.allclose(out_s, torch.full_like(out_s, 2.0), atol=1e-6)
    assert torch.allclose(out_p, torch.full_like(out_p, 2.0), atol=1e-6)
    # Forward FP32 LSE indeed loses log(2) at -1e9f.
    assert torch.all(lse == -1e9)

    d_os = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float32)
    d_op = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float32)
    d_opl = torch.tensor([[[[[1.0, 0.0, 0.0]]]], [[[[0.0, 0.0, 0.0]]]]], dtype=torch.float32)
    d_qs = torch.empty_like(q_s)
    d_ks = torch.empty_like(k_s)
    d_vs = torch.empty_like(v_s)
    d_vp = torch.empty_like(v_p)
    d_pb = torch.empty_like(pb)
    d_z = torch.empty_like(z)

    bargs = _AfmIpaBwdArgsV1(
        struct_bytes=ctypes.sizeof(_AfmIpaBwdArgsV1),
        cfg=cfg,
        q_scalar=q_s.data_ptr(), k_scalar=k_s.data_ptr(), v_scalar=v_s.data_ptr(),
        q_pts=None, k_pts=None, v_pts=v_p.data_ptr(),
        rot=rot.data_ptr(), trans=tr.data_ptr(), head_weights=None,
        pair_bias=pb.data_ptr(), z=z.data_ptr(), mask=mask.data_ptr(),
        out_scalar=out_s.data_ptr(), out_pts_local=out_pl.data_ptr(),
        out_pts_norm=out_pn.data_ptr(), out_pair=out_p.data_ptr(), lse=lse.data_ptr(),
        d_out_scalar=d_os.data_ptr(), d_out_pts_local=d_opl.data_ptr(),
        d_out_pts_norm=None, d_out_pair=d_op.data_ptr(),
        d_q_scalar=d_qs.data_ptr(), d_k_scalar=d_ks.data_ptr(), d_v_scalar=d_vs.data_ptr(),
        d_q_pts=None, d_k_pts=None, d_v_pts=d_vp.data_ptr(),
        d_rot=None, d_trans=None, d_head_weights=None,
        d_pair_bias=d_pb.data_ptr(), d_z=d_z.data_ptr(),
        ws=bws.data_ptr(), ws_bytes=int(sz.bwd_ws_bytes),
    )
    assert lib.afm_ipa_bwd(ctypes.byref(bargs), None) == 0
    assert torch.allclose(d_vs.reshape(-1), torch.tensor([0.5, 0.5]), atol=1e-6)
    assert torch.allclose(d_vp[..., 0].reshape(-1), torch.tensor([0.5, 0.5]), atol=1e-6)
    assert torch.allclose(d_z[0, 0, :, 0], torch.tensor([0.5, 0.5]), atol=1e-6)
    assert torch.allclose(d_z[0, 1, :, 0], torch.tensor([0.0, 0.0]), atol=1e-6)
    assert torch.isfinite(d_pb).all()

    # Also verify non-finite masks (NaN, +inf, -1.0) are treated as inactive in C++ engine.
    bad_mask = torch.tensor([[1.0, float("nan")]], dtype=torch.float32)
    fargs.mask = bad_mask.data_ptr()
    assert lib.afm_ipa_fwd(ctypes.byref(fargs), None) == 0
    assert torch.allclose(out_s[0, 0], torch.tensor([[1.0]]), atol=1e-6)
    assert torch.allclose(out_s[0, 1], torch.tensor([[0.0]]), atol=1e-6)

    inf_mask = torch.tensor([[1.0, float("inf")]], dtype=torch.float32)
    fargs.mask = inf_mask.data_ptr()
    assert lib.afm_ipa_fwd(ctypes.byref(fargs), None) == 0
    assert torch.allclose(out_s[0, 0], torch.tensor([[1.0]]), atol=1e-6)
    assert torch.allclose(out_s[0, 1], torch.tensor([[0.0]]), atol=1e-6)

    neg_mask = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    fargs.mask = neg_mask.data_ptr()
    assert lib.afm_ipa_fwd(ctypes.byref(fargs), None) == 0
    assert torch.allclose(out_s[0, 0], torch.tensor([[1.0]]), atol=1e-6)
    assert torch.allclose(out_s[0, 1], torch.tensor([[0.0]]), atol=1e-6)

    # All -inf live pair bias produces exact zeros and -inf LSE, zero NaNs in bwd.
    pb_all_neginf = torch.full_like(pb, float("-inf"))
    fargs.mask = mask.data_ptr()
    fargs.pair_bias = pb_all_neginf.data_ptr()
    bargs.pair_bias = pb_all_neginf.data_ptr()
    assert lib.afm_ipa_fwd(ctypes.byref(fargs), None) == 0
    assert torch.equal(out_s, torch.zeros_like(out_s))
    assert torch.equal(out_p, torch.zeros_like(out_p))
    assert torch.equal(out_pl, torch.zeros_like(out_pl))
    assert torch.all(torch.isneginf(lse))
    assert lib.afm_ipa_bwd(ctypes.byref(bargs), None) == 0
    assert all(torch.isfinite(t).all() for t in (d_qs, d_ks, d_vs, d_vp, d_pb, d_z))


def test_ipa_key_side_nan_per_head_neginf_and_mask_semantics() -> None:
    """Masked key-side NaNs and per-head all -inf pair bias produce zero NaNs in F+B."""
    gen = torch.Generator().manual_seed(17)
    b, n, h, c_h, p, c_z = 1, 3, 2, 4, 2, 3
    q_s = torch.randn(b, n, h, c_h, generator=gen, requires_grad=True)
    k_s = torch.randn(b, n, h, c_h, generator=gen)
    k_s_nan = k_s.clone()
    k_s_nan[0, 2] = float("nan")
    k_s_nan.requires_grad_(True)
    v_s = torch.randn(b, n, h, c_h, generator=gen, requires_grad=True)
    q_p = torch.randn(b, n, h, p, 3, generator=gen)
    q_p_nan = q_p.clone()
    q_p_nan[0, 2] = float("nan")
    q_p_nan.requires_grad_(True)
    k_p = torch.randn(b, n, h, p, 3, generator=gen)
    k_p_nan = k_p.clone()
    k_p_nan[0, 2] = float("nan")
    k_p_nan.requires_grad_(True)
    v_p = torch.randn(b, n, h, p, 3, generator=gen, requires_grad=True)
    rot = torch.eye(3).view(1, 1, 3, 3).expand(b, n, 3, 3).clone()
    rot[0, 2] = float("nan")
    rot.requires_grad_(True)
    tr = torch.ones(b, n, 3)
    tr[0, 2] = float("nan")
    tr.requires_grad_(True)
    hw = torch.ones(h, requires_grad=True)
    pb = torch.randn(b, n, n, h, generator=gen)
    # Head 0 row 0 has ALL -inf live pair bias; head 1 row 0 stays finite.
    pb[0, 0, :, 0] = float("-inf")
    pb[0, 2, :, :] = float("nan")
    pb.requires_grad_(True)
    z = torch.randn(b, n, n, c_z, generator=gen, requires_grad=True)
    # Include NaN / -1.0 / +inf in float mask -> all treated as inactive.
    mask_nan = torch.tensor([[1.0, 1.0, float("nan")]])
    mask_neg = torch.tensor([[1.0, 1.0, -1.0]])
    mask_inf = torch.tensor([[1.0, 1.0, float("inf")]])

    for m in (mask_nan, mask_neg, mask_inf):
        o_s, o_pl, o_pn, o_p = ipa_ops.invariant_point_attention(
            q_s, k_s_nan, v_s, q_p_nan, k_p_nan, v_p, rot, tr, hw, pair_bias=pb, z=z, mask=m
        )
        assert all(torch.isfinite(t).all() for t in (o_s, o_pl, o_pn, o_p))
        # Head 0 row 0 is all -inf -> exact zeros on scalar, pts, norm, pair.
        assert torch.equal(o_s[0, 0, 0], torch.zeros_like(o_s[0, 0, 0]))
        assert torch.equal(o_pl[0, 0, 0], torch.zeros_like(o_pl[0, 0, 0]))
        assert torch.equal(o_pn[0, 0, 0], torch.zeros_like(o_pn[0, 0, 0]))
        assert torch.equal(o_p[0, 0, 0], torch.zeros_like(o_p[0, 0, 0]))
        # Head 1 row 0 remains active and nonzero.
        assert o_s[0, 0, 1].abs().sum() > 0

        loss = o_s.sum() + o_pl.sum() + o_pn.sum() + o_p.sum()
        loss.backward()
        for t in (q_s, k_s_nan, v_s, q_p_nan, k_p_nan, v_p, rot, tr, hw, pb, z):
            assert t.grad is not None and torch.isfinite(t.grad).all()
            t.grad = None


def test_sparse_reduce_padded_nan_gate_and_edge_bwd_and_mask_semantics() -> None:
    """Padded idx=-1 NaN gate/edge/src must never poison valid source node backward grads."""
    for reduce_op in ("sum", "mean", "max"):
        for gate_sigmoid in (False, True):
            src = torch.tensor([[[2.0, -1.0], [3.0, 4.0], [float("nan"), float("nan")]]], requires_grad=True)
            nbr_idx = torch.tensor([[[0, -1, 1]]], dtype=torch.int64)
            ef = torch.tensor([[[[0.5, 0.25], [float("nan"), float("nan")], [-0.2, 0.1]]]], requires_grad=True)
            gate = torch.tensor([[[[1.2, 0.7], [float("nan"), float("nan")], [0.8, 0.4]]]], requires_grad=True)
            nm = torch.tensor([[[1.0, 0.0, 1.0]]], dtype=torch.float32)

            out = sparse_edge_ops.edge_message_reduce(
                src, nbr_idx, edge_feat=ef, gate=gate, gate_sigmoid=gate_sigmoid, nbr_mask=nm, reduce_op=reduce_op
            )
            assert torch.isfinite(out).all()
            out.sum().backward()
            assert torch.isfinite(src.grad[0, :2]).all()
            assert torch.isfinite(ef.grad[0, 0, 0]).all() and torch.isfinite(ef.grad[0, 0, 2]).all()
            assert torch.equal(ef.grad[0, 0, 1], torch.zeros_like(ef.grad[0, 0, 1]))
            assert torch.isfinite(gate.grad[0, 0, 0]).all() and torch.isfinite(gate.grad[0, 0, 2]).all()
            assert torch.equal(gate.grad[0, 0, 1], torch.zeros_like(gate.grad[0, 0, 1]))

            # Direct custom_op CPU path.
            out_op, am_op = torch.ops.ariax_formers.edge_message_reduce_fwd(
                src.detach(), nbr_idx, ef.detach(), gate.detach(), gate_sigmoid, nm, reduce_op
            )
            assert torch.isfinite(out_op).all()
            d_s, d_e, d_g = torch.ops.ariax_formers.edge_message_reduce_bwd(
                torch.ones_like(out_op), src.detach(), nbr_idx, ef.detach(), gate.detach(),
                gate_sigmoid, nm, reduce_op, out_op, am_op
            )
            assert torch.isfinite(d_s[0, :2]).all()
            assert torch.isfinite(d_e[0, 0, 0]).all() and torch.equal(d_e[0, 0, 1], torch.zeros_like(d_e[0, 0, 1]))
            assert torch.isfinite(d_g[0, 0, 0]).all() and torch.equal(d_g[0, 0, 1], torch.zeros_like(d_g[0, 0, 1]))

    # Finite-positive mask semantics for sparse edge_attention & edge_knn_build.
    q = torch.randn(1, 2, 1, 4)
    k = torch.randn(1, 3, 1, 4)
    v = torch.tensor([[[[10.0, 0.0, 0.0, 0.0]], [[20.0, 0.0, 0.0, 0.0]], [[30.0, 0.0, 0.0, 0.0]]]])
    idx = torch.tensor([[[0, 1, 2], [0, 1, 2]]])
    bad_mask = torch.tensor([[[1.0, float("nan"), -1.0], [1.0, float("inf"), 0.0]]])
    out_a = sparse_edge_ops.edge_attention(q, k, v, idx, nbr_mask=bad_mask)
    assert torch.allclose(out_a[:, :, 0, 0], torch.full((1, 2), 10.0))
    out_aop, _ = torch.ops.ariax_formers.edge_attn_fwd(q, k, v, idx, None, bad_mask, 0.5)
    assert torch.allclose(out_aop[:, :, 0, 0], torch.full((1, 2), 10.0))


def test_bwd_removes_broken_silent_fallthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """When used_native=True, missing/failing bwd_op raises instead of unpacking mismatched saved_tensors."""
    b, n, h, c_h, p = 1, 2, 1, 4, 1
    qs = torch.randn(b, n, h, c_h, requires_grad=True)
    qp = torch.randn(b, n, h, p, 3)
    rot = torch.eye(3).view(1, 1, 3, 3).expand(b, n, 3, 3).contiguous()
    tr = torch.zeros(b, n, 3)
    hw = torch.ones(h)

    def _fake_ipa_fwd(*args):
        return (
            torch.zeros(b, n, h, c_h),
            torch.zeros(b, n, h, p, 3),
            torch.zeros(b, n, h, p),
            None,
            None,
            torch.zeros(b, h, n),
        )

    def _boom(*args):
        raise NotImplementedError("native bwd boom")

    monkeypatch.setattr(ipa_ops, "_try_native_ipa_fwd", lambda *a, **kw: _fake_ipa_fwd())
    monkeypatch.setattr(ipa_ops, "_get_native_op", lambda name: _boom if name == "ipa_bwd" else _fake_ipa_fwd)
    with pytest.raises(NotImplementedError, match="native bwd boom"):
        ipa_ops.invariant_point_attention(qs, qs, qs, qp, qp, qp, rot, tr, hw)[0].sum().backward()


def test_real_openfold_point_projection_and_bf16_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real 2-arg OpenFold PointProjection(s, r) matches stock F+B and casts geometry to FP32 under BF16 autocast."""
    from ariax_formers.torch import ipa_ops

    monkeypatch.setattr(ipa_models, "native_trunk_enabled", lambda: True)

    class PointProjection(nn.Module):
        def __init__(self, c_s: int, no_heads: int, no_points: int) -> None:
            super().__init__()
            self.no_heads = no_heads
            self.no_points = no_points
            self.linear = nn.Linear(c_s, no_heads * no_points * 3)

        def forward(self, activations, rigids):
            raw = self.linear(activations)
            xs, ys, zs = torch.split(raw, raw.shape[-1] // 3, dim=-1)
            pts_l = torch.stack((xs, ys, zs), dim=-1).reshape(*activations.shape[:-1], self.no_heads, self.no_points, 3)
            rot, tr = rigids
            return torch.einsum("bide,bihpe->bihpd", rot, pts_l) + tr.unsqueeze(2).unsqueeze(2)

    class _OpenFoldIPA(nn.Module):
        def __init__(self, c_s: int = 16, c_z: int = 8, h: int = 2, c_h: int = 4, n_qp: int = 2, n_vp: int = 2):
            super().__init__()
            self.no_heads = h
            self.c_hidden = c_h
            self.no_qk_points = n_qp
            self.no_v_points = n_vp
            self.eps = 1e-8
            self.linear_q = nn.Linear(c_s, h * c_h)
            self.linear_kv = nn.Linear(c_s, 2 * h * c_h)
            self.linear_q_points = PointProjection(c_s, h, n_qp)
            self.linear_kv_points = PointProjection(c_s, h, n_qp + n_vp)
            self.linear_b = nn.Linear(c_z, h)
            self.head_weights = nn.Parameter(torch.zeros(h))
            self.linear_out = nn.Linear(h * (c_h + 4 * n_vp + c_z), c_s)
            self.orig_calls = 0

        def forward(self, s, z, r, mask=None):
            self.orig_calls += 1
            b, n, _ = s.shape
            h, c_h, n_qp, n_vp = self.no_heads, self.c_hidden, self.no_qk_points, self.no_v_points
            rot, tr = r
            q_s = self.linear_q(s).reshape(b, n, h, c_h)
            k_s, v_s = torch.split(self.linear_kv(s).reshape(b, n, h, 2 * c_h), c_h, dim=-1)
            q_g = self.linear_q_points(s, r)
            k_g, v_g = torch.split(self.linear_kv_points(s, r), [n_qp, n_vp], dim=-2)
            # Invert apply for direct reference check via invariant_point_attention.
            q_l = torch.einsum("bide,bihpd->bihpe", rot, q_g - tr.unsqueeze(2).unsqueeze(2))
            k_l = torch.einsum("bide,bihpd->bihpe", rot, k_g - tr.unsqueeze(2).unsqueeze(2))
            v_l = torch.einsum("bide,bihpd->bihpe", rot, v_g - tr.unsqueeze(2).unsqueeze(2))
            pb = self.linear_b(z)
            o_s, o_pl, o_pn, o_p = ipa_ops.invariant_point_attention(
                q_s, k_s, v_s, q_l, k_l, v_l, rot, tr, self.head_weights,
                pair_bias=pb, z=z, mask=mask, raw_head_weights=True, eps=self.eps,
            )
            parts = [o_s.flatten(-2), *[x.flatten(-2) for x in torch.unbind(o_pl, dim=-1)], o_pn.flatten(-2), o_p.flatten(-2)]
            return self.linear_out(torch.cat(parts, dim=-1).to(s.dtype))

    torch.manual_seed(42)
    mod = _OpenFoldIPA()
    b, n, c_s, c_z = 1, 5, 16, 8
    s = torch.randn(b, n, c_s, requires_grad=True)
    z = torch.randn(b, n, n, c_z, requires_grad=True)
    q_rand = torch.randn(b, n, 3, 3)
    rot, _ = torch.linalg.qr(q_rand)
    tr = torch.randn(b, n, 3)
    r = (rot, tr)

    out_ref = mod(s, z, r)
    out_ref.sum().backward()
    g_ref_qp = mod.linear_q_points.linear.weight.grad.clone()
    g_ref_kvp = mod.linear_kv_points.linear.weight.grad.clone()
    g_ref_s = s.grad.clone()
    mod.zero_grad()
    s.grad = None
    z.grad = None

    assert mod.orig_calls == 1
    assert ipa_models.patch_ipa_module(mod).active is True
    try:
        out_pat = mod(s, z, r)
        assert mod.orig_calls == 1  # intercepted!
        assert torch.allclose(out_pat, out_ref.detach(), atol=1e-5, rtol=1e-5)
        out_pat.sum().backward()
        assert torch.allclose(mod.linear_q_points.linear.weight.grad, g_ref_qp, atol=1e-5, rtol=1e-5)
        assert torch.allclose(mod.linear_kv_points.linear.weight.grad, g_ref_kvp, atol=1e-5, rtol=1e-5)
        assert torch.allclose(s.grad, g_ref_s, atol=1e-5, rtol=1e-5)

        # BF16 autocast must cast q_pts, k_pts, v_pts, rot, trans, hw to FP32 and align z/pair_bias to BF16.
        captured: dict[str, tuple[torch.dtype, ...]] = {}
        orig_ipa = ipa_ops.invariant_point_attention

        def _spy_ipa(q_s, k_s, v_s, q_pts, k_pts, v_pts, rot_, trans_, hw_, **kw):
            captured["geom"] = (q_pts.dtype, k_pts.dtype, v_pts.dtype, rot_.dtype, trans_.dtype, hw_.dtype)
            captured["io"] = (q_s.dtype, k_s.dtype, v_s.dtype, kw["pair_bias"].dtype, kw["z"].dtype)
            return orig_ipa(q_s, k_s, v_s, q_pts, k_pts, v_pts, rot_, trans_, hw_, **kw)

        monkeypatch.setattr(ipa_ops, "invariant_point_attention", _spy_ipa)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_ac = mod(s.detach(), z.detach(), (rot.to(torch.bfloat16), tr.to(torch.bfloat16)))
        assert torch.isfinite(out_ac).all()
        assert captured["geom"] == (torch.float32,) * 6
        assert captured["io"] == (torch.bfloat16,) * 5
    finally:
        ipa_models.unpatch_ipa_module(mod)


def test_auto_patch_sys_modules_only_no_import_cascade(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default PLUGIN.patch() and patch_*_models() inspect sys.modules ONLY (zero import_module calls)."""
    monkeypatch.setattr(ipa_models, "native_trunk_enabled", lambda: True)
    monkeypatch.setattr(sparse_models, "native_trunk_enabled", lambda: True)

    def _forbid_import(name: str, *args, **kwargs):
        raise AssertionError(f"Speculative import_module({name!r}) must not run during auto-patch")

    monkeypatch.setattr(importlib, "import_module", _forbid_import)
    monkeypatch.setattr(ipa_models.importlib, "import_module", _forbid_import)
    monkeypatch.setattr(sparse_models.importlib, "import_module", _forbid_import)

    r_ipa = ipa_models.patch_ipa_models()
    assert r_ipa.reason in ("ipa_upstream_not_installed", "already_patched", "patched")
    r_sp = sparse_models.patch_sparse_models()
    assert r_sp.reason in ("sparse_upstream_not_installed", "already_patched", "patched")


def test_sparse_models_no_item_sync_and_direct_dec_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """_dist skips .all().item() sync; DecLayer e_idx=None reduces directly without edge_message_reduce."""
    monkeypatch.setattr(sparse_models, "native_trunk_enabled", lambda: True)

    class _NoItemMask(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        def item(self):
            raise AssertionError(".all().item() must not be called in _dist wrapper")

    class _Feat:
        top_k = 2

        def _dist(self, X, mask, eps=1e-6):
            raise AssertionError("orig _dist should not be called")

    feat = _Feat()
    wrapped = sparse_models._make_dist_wrapper(feat._dist)
    x = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [1.0, 0.0, 0.0]]])
    m = _NoItemMask(torch.tensor([[1.0, 1.0, 0.0]]))
    d, idx = wrapped(feat, x, m, eps=1e-6)
    assert d.shape == (1, 3, 2) and idx.shape == (1, 3, 2)
    assert torch.isfinite(d).all()

    class _Dec(nn.Module):
        def __init__(self, c: int = 8) -> None:
            super().__init__()
            self.scale = 4.0
            self.W1 = nn.Linear(2 * c, c)
            self.W2 = nn.Linear(c, c)
            self.W3 = nn.Linear(c, c)
            self.act = nn.GELU()
            self.norm1 = nn.LayerNorm(c)
            self.norm2 = nn.LayerNorm(c)
            self.dense = nn.Linear(c, c)

        def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
            if mask_attend is not None:
                ma_ok = (torch.isfinite(mask_attend) & (mask_attend > 0)).unsqueeze(-1)
                h_E = torch.where(ma_ok, h_E, torch.zeros_like(h_E))
            h_in = torch.cat([h_V.unsqueeze(2).expand(-1, -1, h_E.shape[2], -1), h_E], dim=-1)
            h_msg = self.W3(self.act(self.W2(self.act(self.W1(h_in)))))
            if mask_attend is not None:
                h_msg = torch.where((torch.isfinite(mask_attend) & (mask_attend > 0)).unsqueeze(-1), h_msg, torch.zeros_like(h_msg))
            dh = h_msg.sum(dim=-2) / self.scale
            h_V = self.norm1(h_V + dh)
            h_V = self.norm2(h_V + self.dense(h_V))
            if mask_V is not None:
                h_V = mask_V.unsqueeze(-1).to(h_V.dtype) * h_V
            return h_V

    dec = _Dec()
    hv = torch.randn(1, 3, 8, requires_grad=True)
    he = torch.randn(1, 3, 2, 8)
    he[0, 1, 1] = float("nan")
    he.requires_grad_(True)
    ma = torch.tensor([[[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]])
    mv = torch.tensor([[1.0, 1.0, 1.0]])

    out_ref = dec(hv, he, mask_V=mv, mask_attend=ma)
    out_ref.sum().backward()
    g_ref_hv = hv.grad.clone()
    g_ref_he = he.grad.clone()
    dec.zero_grad()
    hv.grad = None
    he.grad = None

    def _forbid_emr(*args, **kwargs):
        raise AssertionError("DecLayer e_idx=None must use direct masked sum, not edge_message_reduce")

    monkeypatch.setattr(sparse_models, "edge_message_reduce", _forbid_emr)
    assert sparse_models.patch_sparse_module(dec, dialect="ligandmpnn_dec").active is True
    try:
        out_pat = dec(hv, he, mask_V=mv, mask_attend=ma)
        assert torch.allclose(out_pat, out_ref.detach(), atol=1e-5, rtol=1e-5)
        out_pat.sum().backward()
        assert torch.isfinite(hv.grad).all() and torch.isfinite(he.grad).all()
        assert torch.allclose(hv.grad, g_ref_hv, atol=1e-5, rtol=1e-5)
        assert torch.allclose(he.grad, g_ref_he, atol=1e-5, rtol=1e-5)
    finally:
        sparse_models.unpatch_sparse_module(dec)


def test_cuda_tu_static_invariants() -> None:
    """Verify zero atomics, zero exp(logit - lse), shared-z kernel, and no runtime-indexed acc spills."""
    ipa_cu = (CSRC_CORE / "kernels" / "common" / "ipa_generic_tu.cu").read_text()
    ipa_code = "\n".join(line.split("//", 1)[0] for line in ipa_cu.splitlines())
    diff_cu = (CSRC_CORE / "kernels" / "common" / "diffusion_200step_tu.cu").read_text()

    assert "atomicAdd" not in ipa_code
    assert "expf(logit - lse_i)" not in ipa_code
    assert "ipa_fwd_shared_z_kernel" in ipa_code
    assert "ipa_compute_exact_softmax_stats" in ipa_code
    for forbidden in ("acc_s[", "acc_p[", "acc_og[", "acc_dqs[", "acc_dqg[", "acc_dks[", "acc_dvs[", "acc_dkg[", "acc_dvg["):
        assert forbidden not in ipa_code, f"Found runtime-indexed array {forbidden} in ipa_generic_tu.cu"
    # Verify diff_precompute_block_bias_kernel unrolls all dh loops to compile-time 16.
    start = diff_cu.index("diff_precompute_block_bias_kernel(")
    end = diff_cu.index("diff_multisample_apb_attn_kernel(")
    bias_fn = diff_cu[start:end]
    assert "for (uint32_t dh = 0u; dh < nh; ++dh)" not in bias_fn
    assert bias_fn.count("for (uint32_t dh = 0u; dh < 16u; ++dh)") >= 3
