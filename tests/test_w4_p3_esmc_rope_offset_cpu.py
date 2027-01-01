# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU, meta, mock-bridge, and source-contract tests for ESMC RoPE seqlen_offset."""
from __future__ import annotations

import math
from pathlib import Path
import types

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

import ariax_formers.torch as afm_torch
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import EsmcFlag, EsmcSeqIdKind, esm2_forward, esmc_bwd, pack_esmc_slab

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_esmc_layers(
    n_layers: int,
    d_model: int,
    ff_hidden: int,
    *,
    seed: int = 0,
    with_ln_bias: bool = False,
) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    layers: list[dict[str, torch.Tensor]] = []
    for _ in range(n_layers):
        ld: dict[str, torch.Tensor] = {
            "attn_ln_w": torch.randn(d_model, generator=gen, dtype=torch.float32) * 0.2 + 1.0,
            "w_qkv": torch.randn(3 * d_model, d_model, generator=gen, dtype=torch.float32) * 0.05,
            "q_ln_w": torch.randn(d_model, generator=gen, dtype=torch.float32) * 0.2 + 1.0,
            "k_ln_w": torch.randn(d_model, generator=gen, dtype=torch.float32) * 0.2 + 1.0,
            "w_o": torch.randn(d_model, d_model, generator=gen, dtype=torch.float32) * 0.05,
            "ffn_ln_w": torch.randn(d_model, generator=gen, dtype=torch.float32) * 0.2 + 1.0,
            "w_12": torch.randn(2 * ff_hidden, d_model, generator=gen, dtype=torch.float32) * 0.05,
            "w_3": torch.randn(d_model, ff_hidden, generator=gen, dtype=torch.float32) * 0.05,
        }
        if with_ln_bias:
            ld["attn_ln_b"] = torch.randn(d_model, generator=gen, dtype=torch.float32) * 0.05
            ld["ffn_ln_b"] = torch.randn(d_model, generator=gen, dtype=torch.float32) * 0.05
        layers.append(ld)
    return layers


def _stock_rope_neox(t: torch.Tensor, rope_base: float, seqlen_offset: int) -> torch.Tensor:
    seq_len = int(t.shape[2])
    head_dim = int(t.shape[3])
    half = head_dim // 2
    inv_freq = 1.0 / (
        float(rope_base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=t.device) / head_dim)
    )
    pos = torch.arange(seqlen_offset, seqlen_offset + seq_len, dtype=torch.float32, device=t.device)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _stock_esmc_forward(
    x: torch.Tensor,
    layers: list[dict[str, torch.Tensor]],
    *,
    n_heads: int,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    seqlen_offset: int,
    collect_all_hidden: bool,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    bsz, seq_len, d_model = x.shape
    head_dim = d_model // n_heads
    h = x.float()
    hiddens = [h] if collect_all_hidden else []
    inv_scale = 1.0 / residue_scaling_factor
    for ld in layers:
        an = F.layer_norm(h, (d_model,), weight=ld["attn_ln_w"].float(), bias=ld.get("attn_ln_b"), eps=ln_eps)
        qkv = F.linear(an, ld["w_qkv"].float())
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.layer_norm(q, (d_model,), weight=ld["q_ln_w"].float(), bias=None, eps=ln_eps)
        k = F.layer_norm(k, (d_model,), weight=ld["k_ln_w"].float(), bias=None, eps=ln_eps)
        q = q.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        q = _stock_rope_neox(q, rope_base, seqlen_offset)
        k = _stock_rope_neox(k, rope_base, seqlen_offset)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (head_dim ** -0.5)
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, d_model)
        h = h + F.linear(o, ld["w_o"].float()) * inv_scale
        fn = F.layer_norm(h, (d_model,), weight=ld["ffn_ln_w"].float(), bias=ld.get("ffn_ln_b"), eps=ln_eps)
        a, b = F.linear(fn, ld["w_12"].float()).chunk(2, dim=-1)
        h = h + F.linear(F.silu(a) * b, ld["w_3"].float()) * inv_scale
        if collect_all_hidden:
            hiddens.append(h)
    return h, hiddens


@pytest.mark.parametrize("offset", [0, 17, 128])
def test_esmc_rope_offset_inference_and_autograd_parity(offset: int) -> None:
    torch.manual_seed(123)
    n_layers, d_model, n_heads, ff_hidden = 2, 128, 2, 256
    res_scale = math.sqrt(n_layers / 36.0)
    rope_base, ln_eps = 10000.0, 1e-5
    layers = _make_esmc_layers(n_layers, d_model, ff_hidden, seed=7)
    slab = pack_esmc_slab(
        layers,
        device="cpu",
        d_model=d_model,
        n_heads=n_heads,
        ff_hidden=ff_hidden,
        residue_scaling_factor=res_scale,
        rope_base=rope_base,
        ln_eps=ln_eps,
    )
    ws = torch.zeros((256,), dtype=torch.uint8)
    sid = torch.empty((0,), dtype=torch.int64)
    x_base = torch.randn(2, 9, d_model, dtype=torch.float32)

    # Inference with collect_all_hidden=True
    x_out, all_hid, tape = torch.ops.ariax_formers.esmc_fwd(
        x_base, sid, slab, ws,
        n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
        True, False, res_scale, rope_base, ln_eps, False, False, True,
        0, 0, offset,
    )
    ref_out, ref_hids = _stock_esmc_forward(
        x_base, layers, n_heads=n_heads, residue_scaling_factor=res_scale,
        rope_base=rope_base, ln_eps=ln_eps, seqlen_offset=offset, collect_all_hidden=True,
    )
    assert tape.numel() == 0
    assert all_hid.shape == (n_layers + 1, 2, 9, d_model)
    torch.testing.assert_close(x_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(all_hid, torch.stack(ref_hids, dim=0), atol=1e-5, rtol=1e-5)

    # Autograd with save_for_bwd=True: exact input gradient & zero param grads
    param_copy = {k: v.clone().requires_grad_(True) for k, v in layers[0].items()}
    x_op = x_base.clone().requires_grad_(True)
    x_ref = x_base.clone().requires_grad_(True)
    dy = torch.randn_like(x_base)
    out_op, _, _ = torch.ops.ariax_formers.esmc_fwd(
        x_op, sid, slab, ws,
        n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
        False, True, res_scale, rope_base, ln_eps, False, False, True,
        0, 0, offset,
    )
    out_op.backward(dy)
    out_ref, _ = _stock_esmc_forward(
        x_ref, layers, n_heads=n_heads, residue_scaling_factor=res_scale,
        rope_base=rope_base, ln_eps=ln_eps, seqlen_offset=offset, collect_all_hidden=False,
    )
    out_ref.backward(dy)
    torch.testing.assert_close(out_op, out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_op.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for p in param_copy.values():
        assert p.grad is None

    if offset == 17:
        # Uniform RoPE shift K satisfies R_{i+K}^T R_{j+K} = R_{j-i} in unmasked self-attention,
        # so end-to-end self-attention output matches K=0 up to FP32 trig rounding while the
        # applied RoPE positions and rotated Q/K tensors strictly differ by O(1).
        orig_rope = torch_ops._apply_esmc_rope_f32
        captured: dict[int, list[tuple[int, torch.Tensor]]] = {0: [], 17: []}

        def _spy_rope(t: torch.Tensor, base: float, seqlen_offset: int = 0) -> torch.Tensor:
            out = orig_rope(t, base, seqlen_offset=seqlen_offset)
            captured[int(seqlen_offset)].append((int(seqlen_offset), out.detach().clone()))
            return out

        torch_ops._apply_esmc_rope_f32 = _spy_rope
        try:
            out_zero, _, _ = torch.ops.ariax_formers.esmc_fwd(
                x_base, sid, slab, ws,
                n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
                False, False, res_scale, rope_base, ln_eps, False, False, True,
                0, 0, 0,
            )
            out_shifted, _, _ = torch.ops.ariax_formers.esmc_fwd(
                x_base, sid, slab, ws,
                n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
                False, False, res_scale, rope_base, ln_eps, False, False, True,
                0, 0, 17,
            )
        finally:
            torch_ops._apply_esmc_rope_f32 = orig_rope

        assert len(captured[0]) == 2 * n_layers
        assert len(captured[17]) == 2 * n_layers
        q0, k0 = captured[0][0][1], captured[0][1][1]
        q17, k17 = captured[17][0][1], captured[17][1][1]
        assert (q17 - q0).abs().max().item() > 0.1
        assert (k17 - k0).abs().max().item() > 0.1
        # Cross-position attention (query at offset 17 attending to key at offset 0) differs sharply.
        s00 = torch.matmul(q0, k0.transpose(-1, -2))
        s17_0 = torch.matmul(q17, k0.transpose(-1, -2))
        assert (s17_0 - s00).abs().max().item() > 0.1
        # Uniform shift invariance on unmasked self-attention holds within FP32 rounding.
        torch.testing.assert_close(out_shifted, out_zero, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_out, out_shifted, atol=1e-5, rtol=1e-5)


def test_esmc_rope_offset_matches_sliced_concatenated_prefix_query() -> None:
    """TargetBinderESMCEncoderCache invariant: query(L, offset=K) == [prefix(K), query(L)][:, K:]."""
    torch.manual_seed(99)
    prefix_k, query_l = 17, 11
    n_layers, d_model, n_heads, ff_hidden = 2, 128, 2, 256
    res_scale = math.sqrt(n_layers / 36.0)
    layers = _make_esmc_layers(n_layers, d_model, ff_hidden, seed=19)
    slab = pack_esmc_slab(
        layers,
        device="cpu",
        d_model=d_model,
        n_heads=n_heads,
        ff_hidden=ff_hidden,
        residue_scaling_factor=res_scale,
    )
    ws = torch.zeros((256,), dtype=torch.uint8)
    x_prefix = torch.randn(2, prefix_k, d_model, dtype=torch.float32)
    x_query = torch.randn(2, query_l, d_model, dtype=torch.float32)
    x_full = torch.cat([x_prefix, x_query], dim=1).detach().requires_grad_(True)
    seq_id = torch.cat(
        [
            torch.zeros(2, prefix_k, dtype=torch.int32),
            torch.ones(2, query_l, dtype=torch.int32),
        ],
        dim=1,
    )
    full_out, full_hid, _ = torch.ops.ariax_formers.esmc_fwd(
        x_full, seq_id, slab, ws,
        n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.I32),
        True, True, res_scale, 10000.0, 1e-5, False, False, True,
        0, 0, 0,
    )
    x_q_req = x_query.detach().requires_grad_(True)
    empty_sid = torch.empty((0,), dtype=torch.int64)
    q_out, q_hid, _ = torch.ops.ariax_formers.esmc_fwd(
        x_q_req, empty_sid, slab, ws,
        n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
        True, True, res_scale, 10000.0, 1e-5, False, False, True,
        0, 0, prefix_k,
    )
    torch.testing.assert_close(q_out, full_out[:, prefix_k:, :], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q_hid, full_hid[:, :, prefix_k:, :], atol=1e-5, rtol=1e-5)

    dy = torch.randn_like(q_out)
    full_out[:, prefix_k:, :].backward(dy)
    q_out.backward(dy)
    torch.testing.assert_close(x_q_req.grad, x_full.grad[:, prefix_k:, :], atol=1e-5, rtol=1e-5)


def test_esm2_forward_and_fake_tensor_and_validation() -> None:
    torch.manual_seed(42)
    n_layers, d_model, n_heads, ff_hidden = 1, 64, 1, 128
    gen = torch.Generator().manual_seed(5)
    layers = [
        {
            "attn_ln_w": torch.ones(d_model),
            "attn_ln_b": torch.zeros(d_model),
            "w_qkv": torch.randn(3 * d_model, d_model, generator=gen) * 0.05,
            "w_o": torch.randn(d_model, d_model, generator=gen) * 0.05,
            "ffn_ln_w": torch.ones(d_model),
            "ffn_ln_b": torch.zeros(d_model),
            "w_12": torch.randn(ff_hidden, d_model, generator=gen) * 0.05,
            "w_3": torch.randn(d_model, ff_hidden, generator=gen) * 0.05,
            "b_qkv": torch.randn(3 * d_model, generator=gen) * 0.01,
            "b_o": torch.randn(d_model, generator=gen) * 0.01,
            "b_up": torch.randn(ff_hidden, generator=gen) * 0.01,
            "b_down": torch.randn(d_model, generator=gen) * 0.01,
        }
    ]
    slab = pack_esmc_slab(
        layers,
        device="cpu",
        d_model=d_model,
        n_heads=n_heads,
        ff_hidden=ff_hidden,
        attn_ln_has_bias=True,
        ffn_ln_has_bias=True,
        op_flags=int(afm_torch.ESM2_OP_FLAGS),
    )
    ws = torch.zeros((256,), dtype=torch.uint8)
    x = torch.randn(1, 7, d_model, dtype=torch.float32)
    orig_rope = torch_ops._apply_esmc_rope_f32
    seen_esm2_offsets: list[int] = []
    rotated_esm2: list[torch.Tensor] = []

    def _spy_esm2_rope(t: torch.Tensor, base: float, seqlen_offset: int = 0) -> torch.Tensor:
        seen_esm2_offsets.append(int(seqlen_offset))
        out = orig_rope(t, base, seqlen_offset=seqlen_offset)
        rotated_esm2.append(out.detach().clone())
        return out

    torch_ops._apply_esmc_rope_f32 = _spy_esm2_rope
    try:
        out0, _, _ = esm2_forward(
            x, slab, ws, n_layers=n_layers, n_heads=n_heads, ff_hidden=ff_hidden,
            x_out_is_fp32=True, seqlen_offset=0,
        )
        out17, _, _ = esm2_forward(
            x, slab, ws, n_layers=n_layers, n_heads=n_heads, ff_hidden=ff_hidden,
            x_out_is_fp32=True, seqlen_offset=17,
        )
    finally:
        torch_ops._apply_esmc_rope_f32 = orig_rope

    assert seen_esm2_offsets == [0, 0, 17, 17]
    assert (rotated_esm2[2] - rotated_esm2[0]).abs().max().item() > 0.1
    assert (rotated_esm2[3] - rotated_esm2[1]).abs().max().item() > 0.1
    torch.testing.assert_close(out17, out0, atol=1e-4, rtol=1e-4)

    # FakeTensor meta kernel check
    with FakeTensorMode():
        fx = torch.empty(2, 10, d_model, dtype=torch.float32)
        fsid = torch.empty((0,), dtype=torch.int64)
        fslab = torch.empty((1024,), dtype=torch.uint8)
        fws = torch.empty((256,), dtype=torch.uint8)
        fout, fhid, ftape = torch.ops.ariax_formers.esmc_fwd(
            fx, fsid, fslab, fws,
            n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
            True, True, 1.0, 10000.0, 1e-5, True, True, True,
            int(afm_torch.ESM2_OP_FLAGS), 0, 17,
        )
        assert fout.shape == (2, 10, d_model)
        assert fhid.shape == (n_layers + 1, 2, 10, d_model)
        assert ftape.numel() > 0

    # Validation checks
    sid = torch.empty((0,), dtype=torch.int64)
    max_off = 1 << 23
    assert torch_ops.AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET == max_off
    for bad_off in (-1, max_off + 1, 1 << 32):
        with pytest.raises(ValueError, match="seqlen_offset"):
            torch.ops.ariax_formers.esmc_fwd(
                x, sid, slab, ws,
                n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
                False, False, 1.0, 10000.0, 1e-5, True, True, True,
                int(afm_torch.ESM2_OP_FLAGS), 0, bad_off,
            )
    # Note: torch.ops C++ schema dispatcher coerces bool -> int before entering custom_op;
    # Python entrypoints (esmc_bwd, esm2_forward, _validate_esmc_seqlen_offset) reject bool directly.
    for bad_off in (-1, max_off + 1, 1 << 32, True):
        with pytest.raises(ValueError, match="seqlen_offset"):
            esmc_bwd(
                x, x, sid, slab, ws, torch.empty((0,), dtype=torch.uint8),
                n_layers, n_heads, ff_hidden, 0, int(EsmcSeqIdKind.NONE),
                1.0, 10000.0, 1e-5, True, True, True,
                int(afm_torch.ESM2_OP_FLAGS), 0, bad_off,
            )
        with pytest.raises(ValueError, match="seqlen_offset"):
            esm2_forward(
                x, slab, ws, n_layers=n_layers, n_heads=n_heads, ff_hidden=ff_hidden,
                x_out_is_fp32=True, seqlen_offset=bad_off,
            )
    with pytest.raises(ValueError, match="seqlen_offset"):
        torch_ops._validate_esmc_seqlen_offset(True)
    # Exact FP32 boundary offset = 1 << 23 succeeds and produces distinct angles for t = 0..3.
    q_probe = torch.zeros((1, 1, 4, 64), dtype=torch.float32)
    q_probe[..., 0] = 1.0
    q_rot = torch_ops._apply_esmc_rope_f32(q_probe, 10000.0, seqlen_offset=max_off)
    angles = torch.atan2(q_rot[0, 0, :, 32], q_rot[0, 0, :, 0])
    for t in range(3):
        assert float((angles[t + 1] - angles[t]).abs().item()) > 1e-4
    out_max, _, _ = esm2_forward(
        x, slab, ws, n_layers=n_layers, n_heads=n_heads, ff_hidden=ff_hidden,
        x_out_is_fp32=True, seqlen_offset=max_off,
    )
    assert out_max.shape == x.shape and torch.isfinite(out_max).all()


def test_esmc_mock_cuda_ext_forwarding_and_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.randn(1, 5, 64, dtype=torch.float32, requires_grad=True)
    sid = torch.empty((0,), dtype=torch.int64)
    slab = torch.zeros((256,), dtype=torch.uint8)
    ws = torch.zeros((256,), dtype=torch.uint8)
    dy = torch.randn_like(x)

    # 1. Capable bridge forwards seqlen_offset to both fwd and bwd
    seen: list[tuple[str, dict[str, object]]] = []

    class _NewExt:
        @staticmethod
        def afm_torch_esmc_capabilities_v2() -> int:
            return 3

        @staticmethod
        def afm_torch_esmc_fwd(x_in, *args, **kwargs):
            seen.append(("fwd", dict(kwargs)))
            return x_in.clone(), torch.empty((0,), dtype=x_in.dtype), torch.zeros((64,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_esmc_bwd(dx_out, *args, **kwargs):
            seen.append(("bwd", dict(kwargs)))
            return dx_out.clone()

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _NewExt)
    out, _, _ = torch.ops.ariax_formers.esmc_fwd(
        x, sid, slab, ws, 1, 1, 128, 0, 0, False, True, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 17,
    )
    out.backward(dy)
    assert seen == [("fwd", {"seqlen_offset": 17}), ("bwd", {"seqlen_offset": 17})]

    # offset=0 keeps pure positional call (no seqlen_offset kwarg)
    seen.clear()
    out0, _, _ = torch.ops.ariax_formers.esmc_fwd(
        x, sid, slab, ws, 1, 1, 128, 0, 0, False, True, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 0,
    )
    out0.backward(dy)
    assert seen == [("fwd", {}), ("bwd", {})]

    # 2. Old bridge missing AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET raises NotImplementedError
    class _OldCapExt:
        @staticmethod
        def afm_torch_esmc_capabilities_v2() -> int:
            return 1

        @staticmethod
        def afm_torch_esmc_fwd(x_in, *args):
            return x_in.clone(), torch.empty((0,), dtype=x_in.dtype), torch.zeros((64,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_esmc_bwd(dx_out, *args):
            return dx_out.clone()

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _OldCapExt)
    with pytest.raises(NotImplementedError, match="AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET"):
        torch.ops.ariax_formers.esmc_fwd(
            x.detach(), sid, slab, ws, 1, 1, 128, 0, 0, False, False, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 17,
        )
    with pytest.raises(NotImplementedError, match="AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET"):
        esmc_bwd(
            dy, x.detach(), sid, slab, ws, torch.zeros((64,), dtype=torch.uint8),
            1, 1, 128, 0, 0, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 17,
        )
    # offset=0 remains compatible
    out_legacy, _, _ = torch.ops.ariax_formers.esmc_fwd(
        x.detach(), sid, slab, ws, 1, 1, 128, 0, 0, False, False, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 0,
    )
    assert out_legacy.shape == x.shape

    # 3. Legacy bridge without capabilities entrypoint rejects offset > 0
    legacy_ext = types.SimpleNamespace(
        afm_torch_esmc_fwd=lambda x_in, *args: (
            x_in.clone(), torch.empty((0,), dtype=x_in.dtype), torch.zeros((64,), dtype=torch.uint8)
        ),
        afm_torch_esmc_bwd=lambda dx_out, *args: dx_out.clone(),
    )
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: legacy_ext)
    with pytest.raises(NotImplementedError, match="afm_torch_esmc_capabilities_v2"):
        torch.ops.ariax_formers.esmc_fwd(
            x.detach(), sid, slab, ws, 1, 1, 128, 0, 0, False, False, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 17,
        )

    # 4. Bridge claiming cap bit but lacking seqlen_offset parameter rejects cleanly
    class _StaleSigExt:
        @staticmethod
        def afm_torch_esmc_capabilities_v2() -> int:
            return 3

        @staticmethod
        def afm_torch_esmc_fwd(x_in, *args):
            return x_in.clone(), torch.empty((0,), dtype=x_in.dtype), torch.zeros((64,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_esmc_bwd(dx_out, *args):
            return dx_out.clone()

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _StaleSigExt)
    with pytest.raises(NotImplementedError, match="seqlen_offset=17"):
        torch.ops.ariax_formers.esmc_fwd(
            x.detach(), sid, slab, ws, 1, 1, 128, 0, 0, False, False, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 17,
        )
    with pytest.raises(NotImplementedError, match="seqlen_offset=17"):
        esmc_bwd(
            dy, x.detach(), sid, slab, ws, torch.zeros((64,), dtype=torch.uint8),
            1, 1, 128, 0, 0, 1.0, 10000.0, 1e-5, False, False, True, 0, 0, 17,
        )


def test_source_contracts_and_mps_autograd_export() -> None:
    assert afm_torch.MPS_AUTOGRAD_SUPPORTED is True
    assert "MPS_AUTOGRAD_SUPPORTED" in afm_torch.__all__

    api_h = (_REPO_ROOT / "csrc/core/abi/afm_esmc_api.h").read_text(encoding="utf-8")
    assert "#define AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET (1ULL << 1)" in api_h
    assert "#define AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET (1u << 23)" in api_h
    assert "afm_esmc_set_rope_seqlen_offset(" in api_h
    assert "afm_esmc_get_rope_seqlen_offset(" in api_h
    assert "sizeof(AfmEsmcConfig) == 96" in api_h

    engine_cpp = (_REPO_ROOT / "csrc/core/engine/esmc_engine.cpp").read_text(encoding="utf-8")
    assert "AFM_ESMC_CAP_KEY_MASK_U8 | AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET" in engine_cpp
    assert "cfg.reserved[1] > static_cast<uint64_t>(AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET)" in engine_cpp
    assert "cfg.reserved[1] + static_cast<uint64_t>(cfg.seq_len) > 0xFFFFFFFFULL" in engine_cpp
    assert "AFM_ESMC_ERR_OVERFLOW" in engine_cpp
    assert "is_zero_u64_array(cfg.reserved + 2, 2)" in engine_cpp

    tu_cu = (_REPO_ROOT / "csrc/core/kernels/common/esmc_transformer_tu.cu").read_text(encoding="utf-8")
    assert "uint32_t rope_seqlen_offset = 0u" in tu_cu
    assert "static_cast<float>(t + rope_seqlen_offset) * inv_freq" in tu_cu
    assert tu_cu.count("afm_esmc_get_rope_seqlen_offset(&cfg)") == 2

    bridge_cpp = (_REPO_ROOT / "csrc/torch_ext/afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "seqlen_offset <= static_cast<int64_t>(AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET)" in bridge_cpp
    assert "afm_esmc_set_rope_seqlen_offset(&cfg, static_cast<uint32_t>(seqlen_offset))" in bridge_cpp
    assert bridge_cpp.count('py::arg("seqlen_offset") = 0') == 3
