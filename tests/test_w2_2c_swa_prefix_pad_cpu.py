# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 2 Track w2-swa-cuda CPU unit tests (Gap 2C: prefix-valid tail-padded SWA).

Verifies:
  1. Prefix-valid varlen detection & mask synthesis in ``plugins/esmfold2.py``.
  2. Exact ``zero_invalid_attn_only`` semantics across ``atom_swa_transformer_fwd``
     and ``_atom_swa_transformer_ref``: mask invalid keys, zero invalid attention
     output (including post-``o_proj`` bias contribution), preserve residual, and
     run RMSNorm + SwiGLU FFN on all rows.
  3. Zero cross-lane and zero padded-key leakage under large perturbations.
  4. Non-prefix holes, out-of-order indices, bad ``cu_seqlens``, meta tensors, and
     graph-capture guards decline cleanly with exact fallback.
  5. Mutual exclusion between ``zero_invalid_q`` and ``zero_invalid_attn_only``.
"""
from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats, reset_verify_cache
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch import weight_cache as torch_weight_cache
from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab


def _biohub_rot_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _biohub_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    ro_dim = cos.shape[-1] * 2
    c = cos.unsqueeze(2).repeat(1, 1, 1, 2)
    s = sin.unsqueeze(2).repeat(1, 1, 1, 2)
    return torch.cat([x[..., :ro_dim] * c + _biohub_rot_half(x[..., :ro_dim]) * s, x[..., ro_dim:]], dim=-1)


def _build_varlen_params(
    lens: list[int],
    n_atoms: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    idx_dtype: torch.dtype = torch.int64,
    cu_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    parts = [torch.arange(lb, dtype=idx_dtype) + b * n_atoms for b, lb in enumerate(lens) if lb > 0]
    indices = torch.cat(parts, dim=0) if parts else torch.empty((0,), dtype=idx_dtype)
    cu_vals = [0]
    for lb in lens:
        cu_vals.append(cu_vals[-1] + lb)
    cu_seqlens = torch.tensor(cu_vals, dtype=cu_dtype)
    max_seqlen = max(lens) if lens else 0
    return indices, cu_seqlens, max_seqlen


class _BiohubVarlenSWAAtomBlock(nn.Module):
    def __init__(
        self,
        d_atom: int = 128,
        n_heads: int = 4,
        half_window: int = 64,
        st_h: int = 256,
        *,
        out_proj_bias: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        self.ffn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_atom, 6 * d_atom, bias=False))
        attn = nn.Module()
        attn.n_heads = n_heads
        attn.head_dim = d_atom // n_heads
        attn.scale = (d_atom // n_heads) ** -0.5
        attn.half_window = half_window
        attn.Wqkv = nn.Linear(d_atom, 3 * d_atom, bias=False)
        attn.gate_proj = nn.Linear(d_atom, d_atom, bias=False)
        attn.out_proj = nn.Linear(d_atom, d_atom, bias=out_proj_bias)
        self.attn = attn
        ffn = nn.Module()
        ffn.w_up = nn.Linear(d_atom, 2 * st_h, bias=False)
        ffn.w_down = nn.Linear(st_h, d_atom, bias=False)
        self.ffn = ffn

    def forward(self, x: torch.Tensor, c_l: torch.Tensor, attention_params: tuple[Any, ...]) -> torch.Tensor:
        mod = self.adaln_modulation(c_l)
        if mod.ndim == 2:
            mod = mod.unsqueeze(1)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)
        xn = F.rms_norm(x, (x.shape[-1],)) * (1.0 + scale_a) + shift_a
        bsz, n_atoms, _ = xn.shape
        h, d = self.attn.n_heads, self.attn.head_dim
        q, k, v = self.attn.Wqkv(xn).view(bsz, n_atoms, 3, h, d).permute(2, 0, 1, 3, 4).unbind(0)
        q = F.rms_norm(q, (d,))
        k = F.rms_norm(k, (d,))
        cos, sin = attention_params[0], attention_params[1]
        q = _biohub_apply_rope(q, cos, sin)
        k = _biohub_apply_rope(k, cos, sin)

        if len(attention_params) == 5:
            indices, cu_seqlens, _max_seqlen = attention_params[2], attention_params[3], attention_params[4]
            valid_flat = torch.zeros(bsz * n_atoms, dtype=torch.bool, device=x.device)
            valid_flat[indices.long()] = True
            attn_out_flat = torch.zeros((bsz * n_atoms, h, d), dtype=q.dtype, device=x.device)
            q_flat = q.reshape(bsz * n_atoms, h, d)
            k_flat = k.reshape(bsz * n_atoms, h, d)
            v_flat = v.reshape(bsz * n_atoms, h, d)
            cu_list = cu_seqlens.tolist()
            for b in range(bsz):
                lo, hi = int(cu_list[b]), int(cu_list[b + 1])
                if hi <= lo:
                    continue
                seg_idx = indices[lo:hi].long()
                qb = q_flat[seg_idx].transpose(0, 1).unsqueeze(0)
                kb = k_flat[seg_idx].transpose(0, 1).unsqueeze(0)
                vb = v_flat[seg_idx].transpose(0, 1).unsqueeze(0)
                pos = seg_idx - b * n_atoms
                allowed = (pos.unsqueeze(1) - pos.unsqueeze(0)).abs() <= self.attn.half_window
                ob = F.scaled_dot_product_attention(
                    qb, kb, vb, attn_mask=allowed.unsqueeze(0).unsqueeze(1), scale=self.attn.scale
                ).squeeze(0).transpose(0, 1)
                attn_out_flat[seg_idx] = ob.to(q.dtype)
            out = attn_out_flat.reshape(bsz, n_atoms, h * d)
            valid_mask = valid_flat.reshape(bsz, n_atoms, 1)
        else:
            idx = torch.arange(n_atoms, device=x.device)
            allowed = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= self.attn.half_window
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=allowed.unsqueeze(0).unsqueeze(1),
                scale=self.attn.scale,
            ).transpose(1, 2).reshape(bsz, n_atoms, h * d)
            valid_mask = None

        gated = out * torch.sigmoid(self.attn.gate_proj(xn))
        o_proj_out = self.attn.out_proj(gated)
        if valid_mask is not None:
            o_proj_out = torch.where(valid_mask, o_proj_out, torch.zeros_like(o_proj_out))
        x = x + gate_a * o_proj_out
        xn2 = F.rms_norm(x, (x.shape[-1],)) * (1.0 + scale_f) + shift_f
        g, u = self.ffn.w_up(xn2).chunk(2, dim=-1)
        return x + gate_f * self.ffn.w_down(F.silu(g) * u)


class _BiohubVarlenSWAAtomTransformer(nn.Module):
    def __init__(
        self,
        *,
        n_blocks: int = 2,
        d_atom: int = 128,
        n_heads: int = 4,
        half_window: int = 64,
        out_proj_bias: bool = False,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _BiohubVarlenSWAAtomBlock(
                    d_atom=d_atom,
                    n_heads=n_heads,
                    half_window=half_window,
                    st_h=2 * d_atom,
                    out_proj_bias=out_proj_bias,
                )
                for _ in range(n_blocks)
            ]
        )

    def forward(
        self,
        q_l: torch.Tensor,
        c_l: torch.Tensor,
        attention_params: tuple[Any, ...],
        return_intermediates: bool = False,
        inference_cache: dict[str, Any] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        del inference_cache
        for blk in self.blocks:
            q_l = blk(q_l, c_l, attention_params)
        return (q_l, [q_l]) if return_intermediates else q_l


def _init_frozen(mod: nn.Module, *, seed: int, bias_scale: float = 0.0) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                if bias_scale > 0.0:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * bias_scale)
                else:
                    p.zero_()
            else:
                p.copy_((torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.08).to(p.dtype))
            p.requires_grad_(False)
    return mod.eval()


@pytest.mark.parametrize(
    ("bsz", "n_atoms", "lens", "out_proj_bias", "n_blocks"),
    [
        (1, 96, [71], False, 1),
        (1, 50, [37], True, 2),
        (3, 96, [96, 71, 45], False, 2),
        (3, 96, [96, 71, 45], True, 2),
        (3, 50, [50, 33, 19], True, 1),
        (3, 32, [0, 17, 0], True, 1),
    ],
)
def test_biohub_swa_prefix_valid_tail_pad_parity_and_isolation(
    bsz: int,
    n_atoms: int,
    lens: list[int],
    out_proj_bias: bool,
    n_blocks: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_VERIFY", raising=False)
    reset_verify_cache()
    reset_dispatch_stats()

    d_atom, n_heads, head_dim = 128, 4, 32
    model = _init_frozen(
        _BiohubVarlenSWAAtomTransformer(
            n_blocks=n_blocks,
            d_atom=d_atom,
            n_heads=n_heads,
            half_window=64,
            out_proj_bias=out_proj_bias,
        ),
        seed=700 + bsz * 17 + n_atoms + int(out_proj_bias),
        bias_scale=0.35 if out_proj_bias else 0.0,
    ).to(dtype=torch.bfloat16)

    gen = torch.Generator().manual_seed(900 + bsz * 13 + n_atoms)
    q_l = torch.randn((bsz, n_atoms, d_atom), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    c_l = torch.randn((bsz, n_atoms, d_atom), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    theta = torch.randn((bsz, n_atoms, head_dim // 2), generator=gen, dtype=torch.float32)
    cos = theta.cos().to(torch.bfloat16)
    sin = theta.sin().to(torch.bfloat16)
    indices, cu_seqlens, max_seqlen = _build_varlen_params(lens, n_atoms, cos, sin)
    ap = (cos, sin, indices, cu_seqlens, max_seqlen)

    with torch.no_grad():
        ref = model(q_l, c_l, ap)
        handled, out = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            model,
            type(model).forward,
            (q_l, c_l, ap),
            {},
            _invoke_fallback=False,
        )

    stats = get_dispatch_stats()
    assert handled is True, stats
    assert stats["total_declines"] == 0, stats
    assert stats["dispatches"].get("esmfold2:atom_swa_transformer_fwd:cpu", 0) == 1, stats
    assert out.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    valid_mask = torch.zeros((bsz, n_atoms), dtype=torch.bool)
    for b, lb in enumerate(lens):
        if lb > 0:
            valid_mask[b, :lb] = True

    diff_all = out.float() - ref.float()
    max_abs = float(diff_all.abs().max().item())
    rel_l2 = float((diff_all.norm() / ref.float().norm().clamp(min=1e-6)).item())
    assert rel_l2 < 1.5e-2 and max_abs < 1.2e-1, f"all rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}"

    if valid_mask.any():
        dv = (out[valid_mask].float() - ref[valid_mask].float())
        assert float((dv.norm() / ref[valid_mask].float().norm().clamp(min=1e-6)).item()) < 1.5e-2
    if (~valid_mask).any():
        di = (out[~valid_mask].float() - ref[~valid_mask].float())
        assert float((di.norm() / ref[~valid_mask].float().norm().clamp(min=1e-6)).item()) < 1.5e-2
        # Verify residual + FFN actually updated invalid positions (not zeroed out!).
        assert float(out[~valid_mask].float().abs().max().item()) > 1e-2

    # Zero cross-lane and zero padded-key leakage: strongly perturb padded atoms in lane 1.
    if bsz >= 2 and lens[1] < n_atoms:
        q_pert = q_l.clone()
        q_pert[1, lens[1] :, :] = torch.randn(
            (n_atoms - lens[1], d_atom), generator=gen, dtype=torch.float32
        ).to(torch.bfloat16) * 50.0
        with torch.no_grad():
            h_p, out_pert = ef2_plugin._dispatch_esmfold2_atom_swa_call(
                model,
                type(model).forward,
                (q_pert, c_l, ap),
                {},
                _invoke_fallback=False,
            )
        assert h_p is True
        if lens[1] > 0:
            assert float((out_pert[1, : lens[1]] - out[1, : lens[1]]).abs().max().item()) == 0.0
        for other_b in range(bsz):
            if other_b == 1:
                continue
            assert float((out_pert[other_b] - out[other_b]).abs().max().item()) == 0.0


def test_biohub_swa_identity_fastpath_and_nonprefix_declines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_VERIFY", raising=False)
    reset_verify_cache()

    d_atom, n_heads, head_dim = 64, 2, 32
    bsz, n_atoms = 2, 48
    model = _init_frozen(
        _BiohubVarlenSWAAtomTransformer(n_blocks=1, d_atom=d_atom, n_heads=n_heads, half_window=64),
        seed=123,
    ).to(dtype=torch.bfloat16)
    q_l = torch.randn((bsz, n_atoms, d_atom), dtype=torch.bfloat16)
    c_l = torch.randn((bsz, n_atoms, d_atom), dtype=torch.bfloat16)
    cos = torch.ones((bsz, n_atoms, head_dim // 2), dtype=torch.bfloat16)
    sin = torch.zeros((bsz, n_atoms, head_dim // 2), dtype=torch.bfloat16)

    # Full-valid identity 5-tuple stays on existing _try_atom_swa_transformer_fwd fast path.
    idx_id, cu_id, ms_id = _build_varlen_params([n_atoms, n_atoms], n_atoms, cos, sin)
    spy_calls: list[dict[str, Any]] = []
    orig_try = ef2_plugin._try_atom_swa_transformer_fwd

    def _spy(*args: Any, **kwargs: Any) -> Any:
        spy_calls.append(kwargs)
        return orig_try(*args, **kwargs)

    monkeypatch.setattr(ef2_plugin, "_try_atom_swa_transformer_fwd", _spy)
    reset_dispatch_stats()
    with torch.no_grad():
        h_id, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            model,
            type(model).forward,
            (q_l, c_l, (cos, sin, idx_id, cu_id, ms_id)),
            {},
            _invoke_fallback=False,
        )
    assert h_id is True and len(spy_calls) == 1

    # Internal hole (missing atom 5 in lane 0): [0..4, 6..47] + lane 1 [48..95].
    hole_0 = torch.cat([torch.arange(5), torch.arange(6, n_atoms)])
    idx_hole = torch.cat([hole_0, torch.arange(n_atoms) + n_atoms])
    cu_hole = torch.tensor([0, n_atoms - 1, 2 * n_atoms - 1], dtype=torch.int32)

    # Out-of-order prefix indices in lane 0.
    idx_ooo = torch.cat([torch.tensor([1, 0, 2, 3, 4]), torch.arange(n_atoms, n_atoms + 5)])
    cu_ooo = torch.tensor([0, 5, 10], dtype=torch.int32)

    # Negative segment length, overflow segment length, bad cu_seqlens length, wrong end offset.
    cu_neg = torch.tensor([0, 10, 5], dtype=torch.int32)
    idx_neg = torch.arange(5, dtype=torch.int64)
    cu_over = torch.tensor([0, n_atoms + 1, n_atoms + 1], dtype=torch.int32)
    idx_over = torch.arange(n_atoms + 1, dtype=torch.int64)
    cu_badlen = torch.tensor([0, 5], dtype=torch.int32)
    idx_badlen = torch.arange(5, dtype=torch.int64)
    cu_badend = torch.tensor([0, 5, 9], dtype=torch.int32)
    idx_badend = torch.arange(10, dtype=torch.int64)

    for tag, idx_t, cu_t, expect in (
        ("internal_hole", idx_hole, cu_hole, "swa_nonprefix_varlen_unsupported"),
        ("out_of_order", idx_ooo, cu_ooo, "swa_nonprefix_varlen_unsupported"),
        ("negative_len", idx_neg, cu_neg, "swa_nonprefix_varlen_unsupported"),
        ("overflow_len", idx_over, cu_over, "swa_nonprefix_varlen_unsupported"),
        ("bad_cu_len", idx_badlen, cu_badlen, "swa_nonprefix_varlen_unsupported"),
        ("bad_cu_end", idx_badend, cu_badend, "swa_nonprefix_varlen_unsupported"),
        ("2d_indices", idx_id.reshape(1, -1), cu_id, "swa_invalid_varlen_params"),
        ("float_cu", idx_id, cu_id.float(), "swa_invalid_varlen_params"),
    ):
        reset_dispatch_stats()
        ap_bad = (cos, sin, idx_t, cu_t, n_atoms)
        with torch.no_grad():
            h_bad, out_bad = ef2_plugin._dispatch_esmfold2_atom_swa_call(
                model,
                type(model).forward,
                (q_l, c_l, ap_bad),
                {},
                _invoke_fallback=(tag == "internal_hole"),
            )
        stats = get_dispatch_stats()
        assert h_bad is False, (tag, stats)
        assert any(expect in k for k in stats["declines"]), (tag, stats)
        if tag == "internal_hole":
            with torch.no_grad():
                ref_hole = model(q_l, c_l, ap_bad)
            assert torch.equal(out_bad, ref_hole)

    # Meta tensor guard.
    reset_dispatch_stats()
    with torch.no_grad():
        h_meta, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            model,
            type(model).forward,
            (q_l, c_l, (cos, sin, idx_id.to("meta"), cu_id, n_atoms)),
            {},
            _invoke_fallback=False,
        )
    assert h_meta is False
    assert any("swa_varlen_meta_unverified" in k for k in get_dispatch_stats()["declines"])

    # Capture guard (simulate CUDA tensor + active graph capture).
    class _FakeCudaIdx(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> _FakeCudaIdx:
            return data.as_subclass(cls)

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    monkeypatch.setattr(torch_weight_cache, "is_in_graph_capture", lambda: True)
    reset_dispatch_stats()
    with torch.no_grad():
        h_cap, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            model,
            type(model).forward,
            (q_l, c_l, (cos, sin, _FakeCudaIdx(idx_id), cu_id, n_atoms)),
            {},
            _invoke_fallback=False,
        )
    assert h_cap is False
    assert any("swa_varlen_validation_during_capture" in k for k in get_dispatch_stats()["declines"])
    ok_cpu_cap, _, _, _ = ef2_plugin._extract_prefix_valid_varlen_mask(
        idx_id, cu_id, bsz, n_atoms, q_l.device, torch_mod=torch
    )
    assert ok_cpu_cap is True  # CPU indices bypass capture guard.


def test_zero_invalid_flags_conflict_and_o_bias_suppression() -> None:
    torch.manual_seed(321)
    bsz, n_atoms, h_s, d_s = 2, 16, 2, 32
    c_atom = h_s * d_s
    op_flags = int(
        OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_GO_BIAS | OpFlag.DIFF_QK_NORM
    )
    raw = {
        "b0.apb.q.w": torch.randn(c_atom, c_atom) * 0.1,
        "b0.apb.k.w": torch.randn(c_atom, c_atom) * 0.1,
        "b0.apb.v.w": torch.randn(c_atom, c_atom) * 0.1,
        "b0.apb.o.w": torch.randn(c_atom, c_atom) * 0.1,
        "b0.apb.o.b": torch.full((c_atom,), 5.0),
        "b0.ct.a.w": torch.zeros(2 * c_atom, c_atom),
        "b0.ct.b.w": torch.zeros(2 * c_atom, c_atom),
        "b0.ct.o.w": torch.zeros(c_atom, 2 * c_atom),
    }
    slab = pack_pairformer_slab(
        raw,
        device=torch.device("cpu"),
        model_kind=int(ModelKind.DIFFUSION),
        op_flags=op_flags,
        n_blocks=1,
        c_z=0,
        c_z_mid=0,
        c_s=c_atom,
        c_m=0,
        h_tri=0,
        d_tri=0,
        h_s=h_s,
        d_s=d_s,
        h_m=0,
        d_m=0,
        trans_factor=2,
        eps_norm=1e-5,
        norm_has_offset=False,
    )
    a = torch.randn(bsz, n_atoms, c_atom)
    mod_6way = torch.zeros(1, bsz, n_atoms, 6 * c_atom)
    # Enable gate_a=1 so any leaked o_proj bias would shift invalid rows by +5.0!
    mod_6way[..., 2 * c_atom : 3 * c_atom] = 1.0
    cos = torch.ones(bsz, n_atoms, d_s // 2)
    sin = torch.zeros(bsz, n_atoms, d_s // 2)
    mask = torch.zeros((bsz, n_atoms), dtype=torch.uint8)
    mask[0, :10] = 1
    mask[1, :7] = 1
    ws = torch.empty(0, dtype=torch.uint8)

    with pytest.raises(ValueError, match="cannot both be true"):
        torch_ops.atom_swa_transformer_fwd(
            a,
            mod_6way,
            cos,
            sin,
            mask,
            slab,
            ws,
            op_flags=op_flags,
            n_blocks=1,
            h_s=h_s,
            d_s=d_s,
            half_window=64,
            single_trans_hidden=2 * c_atom,
            zero_invalid_q=True,
            zero_invalid_attn_only=True,
        )

    out_ao = torch_ops.atom_swa_transformer_fwd(
        a,
        mod_6way,
        cos,
        sin,
        mask,
        slab,
        ws,
        op_flags=op_flags,
        n_blocks=1,
        h_s=h_s,
        d_s=d_s,
        half_window=64,
        single_trans_hidden=2 * c_atom,
        zero_invalid_attn_only=True,
    )
    # With zero FFN weights, invalid rows must equal residual a[invalid] EXACTLY (no +5.0 o_proj bias leak!).
    assert torch.equal(out_ao[0, 10:], a[0, 10:])
    assert torch.equal(out_ao[1, 7:], a[1, 7:])

    # By contrast, zero_invalid_q=False & zero_invalid_attn_only=False leaks the +5.0 o_proj bias.
    out_key_only = torch_ops.atom_swa_transformer_fwd(
        a,
        mod_6way,
        cos,
        sin,
        mask,
        slab,
        ws,
        op_flags=op_flags,
        n_blocks=1,
        h_s=h_s,
        d_s=d_s,
        half_window=64,
        single_trans_hidden=2 * c_atom,
        zero_invalid_attn_only=False,
    )
    assert float((out_key_only[0, 10:] - a[0, 10:]).abs().min().item()) > 1.0


def test_swa_slab_flags_and_legacy_ext_setter_source_contract() -> None:
    from pathlib import Path
    import re

    root = Path(__file__).resolve().parents[1]
    bridge_src = (root / "csrc" / "torch_ext" / "afm_torch_bridge.cpp").read_text()
    tu_src = (root / "csrc" / "core" / "kernels" / "common" / "atom_window_attn_tu.cu").read_text()
    abi_src = (root / "csrc" / "core" / "abi" / "afm_pairformer_v2_api.h").read_text()

    m_bridge = re.search(r"kKeepSwaSlabFlags\s*=\s*([^;]+);", bridge_src)
    m_tu = re.search(r"kKeepSwaSlabFlags\s*=\s*([^;]+);", tu_src)
    assert m_bridge is not None and m_tu is not None

    def _canon_flags(expr: str) -> list[str]:
        tokens = [tok.strip() for tok in expr.split("|")]
        return [tok.replace("kAfmOpDiffSwigluSwapAb", "AFM_PF_OP_DIFF_SWIGLU_SWAP_AB") for tok in tokens]

    bridge_flags = _canon_flags(m_bridge.group(1))
    tu_flags = _canon_flags(m_tu.group(1))
    assert "kAfmOpDiffQkNorm" not in m_bridge.group(1)
    assert "AFM_PF_OP_DIFF_QK_NORM" not in bridge_flags
    assert bridge_flags == tu_flags

    m_setter = re.search(
        r"afm_pf_swa_set_zero_invalid_attn_only\([^)]*\)\s*\{(.*?)\n\}",
        abi_src,
        re.DOTALL,
    )
    assert m_setter is not None
    body = m_setter.group(1)
    assert "(args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) == 0ULL" in body
    assert "args->cond_broadcast_b" in body
    assert "AFM_PF_SWA_EXT_ROPE_BCAST" in body
    assert "AFM_PF_OP_DIFF_QK_NORM" in body
    assert "AFM_PF_SWA_EXT_QK_NORM" in body
    assert "args->reserved[0] &= ~AFM_PF_SWA_EXT_ZERO_INVALID_ATTN_ONLY;" in body

    # Bridge must reject learned q_norm/k_norm tensors whenever packed slab omits Q/K norm weights.
    for fld in ("q_norm_scale", "k_norm_scale", "q_norm_offset", "k_norm_offset"):
        m_fld = re.search(
            rf'if \(field == "{fld}"\)\s*\{{(.*?)\n  \}}',
            bridge_src,
            re.DOTALL,
        )
        assert m_fld is not None, f"missing handler for {fld}"
        assert "TORCH_CHECK(" in m_fld.group(1) and "acc && acc->has_qk_norm" in m_fld.group(1)


def test_swa_rejects_learned_qk_norm_scales_and_preserves_parameterless_rmsnorm() -> None:
    from ariax_formers.torch import diffusion_adapters as da

    class _NormSwaBlock(nn.Module):
        def __init__(self, q_norm: nn.Module, k_norm: nn.Module) -> None:
            super().__init__()
            self.adaLN_modulation = nn.Linear(64, 384, bias=False)
            self.self_attn = nn.Module()
            self.self_attn.num_heads = 2
            self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.k_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.v_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.out_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.q_norm = q_norm
            self.self_attn.k_norm = k_norm
            self.mlp = nn.Module()
            self.mlp.gate_up_proj = nn.Linear(64, 256, bias=False)
            self.mlp.down_proj = nn.Linear(128, 64, bias=False)

    class _NormSwaMod(nn.Module):
        def __init__(self, q_norm: nn.Module, k_norm: nn.Module) -> None:
            super().__init__()
            self.half_window = 64
            self.layers = nn.ModuleList([_NormSwaBlock(q_norm, k_norm)])

        def forward(self, a: torch.Tensor, mod_6way: torch.Tensor, rc: torch.Tensor, rs: torch.Tensor) -> torch.Tensor:
            _ = (mod_6way, rc, rs)
            # Non-unit learned scale sentinel output when falling back to stock PyTorch.
            qn = self.layers[0].self_attn.q_norm
            return a * 3.0 if getattr(qn, "weight", None) is not None else a

    # Parameterless RMSNorm is accepted.
    ok_mod = _NormSwaMod(
        nn.RMSNorm(32, elementwise_affine=False),
        nn.RMSNorm(32, elementwise_affine=False),
    ).eval()
    sp_ok = ef2_plugin.detect_esmfold2_atom_swa_module(ok_mod)
    da_ok = da.detect_unified_atom_transformer(ok_mod)
    assert sp_ok is not None and sp_ok.has_qk_norm is True
    assert da_ok is not None and da_ok.has_qk_norm is True

    # Learned affine RMSNorm with non-unit weights must be declined by both detectors and fallback cleanly.
    q_aff = nn.RMSNorm(32, elementwise_affine=True)
    k_aff = nn.RMSNorm(32, elementwise_affine=True)
    with torch.no_grad():
        q_aff.weight.fill_(2.5)
        k_aff.weight.fill_(0.25)
    aff_mod = _NormSwaMod(q_aff, k_aff).eval()
    for p in aff_mod.parameters():
        p.requires_grad_(False)
    assert ef2_plugin.detect_esmfold2_atom_swa_module(aff_mod) is None
    assert da.detect_unified_atom_transformer(aff_mod) is None
    a = torch.randn(1, 8, 64)
    m = torch.zeros(1, 8, 384)
    rc = torch.ones(1, 8, 16)
    rs = torch.zeros(1, 8, 16)
    handled, out = ef2_plugin._dispatch_esmfold2_atom_swa_call(
        aff_mod, type(aff_mod).forward, (a, m, rc, rs), {}
    )
    assert handled is False and torch.equal(out, a * 3.0)

    # LayerNorm (mean-centered + bias) must also be declined.
    ln_mod = _NormSwaMod(nn.LayerNorm(32, elementwise_affine=False), nn.LayerNorm(32, elementwise_affine=False)).eval()
    assert ef2_plugin.detect_esmfold2_atom_swa_module(ln_mod) is None
    assert da.detect_unified_atom_transformer(ln_mod) is None
