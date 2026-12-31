# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification for Genie 3 IPA alias/frame/mask parity and boltz-community contracts."""
from __future__ import annotations

import importlib
import math
import sys
import types

import pytest
import torch
import torch.nn as nn

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.plugins import boltz2 as afm_boltz2
from ariax_formers.plugins import ipa_models, ordered_trigger_map

afm_convert = importlib.import_module("ariax_formers.torch.convert")


def _random_so3(shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32, gen: torch.Generator) -> torch.Tensor:
    mat = torch.randn((*shape, 3, 3), dtype=dtype, generator=gen)
    q, r = torch.linalg.qr(mat)
    sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    q = q * sign.unsqueeze(-2)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q_fixed = q.clone()
    q_fixed[..., :, 0] = q_fixed[..., :, 0] * flip.unsqueeze(-1)
    return q_fixed


def _rot_vec_mul(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    x, y, z = t[..., 0], t[..., 1], t[..., 2]
    return torch.stack(
        [
            r[..., 0, 0] * x + r[..., 0, 1] * y + r[..., 0, 2] * z,
            r[..., 1, 0] * x + r[..., 1, 1] * y + r[..., 1, 2] * z,
            r[..., 2, 0] * x + r[..., 2, 1] * y + r[..., 2, 2] * z,
        ],
        dim=-1,
    )


class _Genie3T:
    """Faithful replica of ``genie3.generation.utils.affine_utils.T``."""

    def __init__(self, rots: torch.Tensor, trans: torch.Tensor) -> None:
        self.rots = rots
        self.trans = trans

    def __getitem__(self, index) -> _Genie3T:
        if type(index) is not tuple:
            index = (index,)
        return _Genie3T(
            self.rots[index + (slice(None), slice(None))],
            self.trans[index + (slice(None),)],
        )

    def apply(self, pts: torch.Tensor) -> torch.Tensor:
        return _rot_vec_mul(self.rots, pts) + self.trans

    def invert_apply(self, pts: torch.Tensor) -> torch.Tensor:
        return _rot_vec_mul(self.rots.transpose(-1, -2), pts - self.trans)


class _Genie3InvariantPointAttention(nn.Module):
    """Faithful replica of ``genie3.generation.model.module.invariant_point_attention.InvariantPointAttention``."""

    def __init__(
        self,
        c_s: int = 24,
        c_z: int = 12,
        c_hidden: int = 8,
        no_heads: int = 3,
        no_qk_points: int = 2,
        no_v_points: int = 2,
        inf: float = 1e5,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.inf = inf
        self.eps = eps
        self.orig_calls = 0

        hc = c_hidden * no_heads
        self.linear_q = nn.Linear(c_s, hc)
        self.linear_kv = nn.Linear(c_s, 2 * hc)
        self.linear_q_points = nn.Linear(c_s, no_heads * no_qk_points * 3)
        self.linear_kv_points = nn.Linear(c_s, no_heads * (no_qk_points + no_v_points) * 3)
        self.linear_b = nn.Linear(c_z, no_heads)
        self.head_weights = nn.Parameter(torch.zeros((no_heads,)))
        self.linear_out = nn.Linear(no_heads * (c_z + c_hidden + no_v_points * 4), c_s)
        self.softmax = nn.Softmax(dim=-1)
        self.softplus = nn.Softplus()

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        t: _Genie3T,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        self.orig_calls += 1
        q = self.linear_q(s).view(*s.shape[:-1], self.no_heads, -1)
        kv = self.linear_kv(s).view(*s.shape[:-1], self.no_heads, -1)
        k, v = torch.split(kv, self.c_hidden, dim=-1)

        q_pts = self.linear_q_points(s)
        q_pts = torch.stack(torch.split(q_pts, q_pts.shape[-1] // 3, dim=-1), dim=-1)
        q_pts = t[..., None].apply(q_pts)
        q_pts = q_pts.view(*q_pts.shape[:-2], self.no_heads, self.no_qk_points, 3)

        kv_pts = self.linear_kv_points(s)
        kv_pts = torch.stack(torch.split(kv_pts, kv_pts.shape[-1] // 3, dim=-1), dim=-1)
        kv_pts = t[..., None].apply(kv_pts)
        kv_pts = kv_pts.view(*kv_pts.shape[:-2], self.no_heads, -1, 3)
        k_pts, v_pts = torch.split(kv_pts, [self.no_qk_points, self.no_v_points], dim=-2)

        b = self.linear_b(z)
        a = torch.matmul(q.transpose(-2, -3), k.permute(*range(k.ndim - 3), -2, -1, -3))
        a = a * math.sqrt(1.0 / (3 * self.c_hidden))
        a = a + math.sqrt(1.0 / 3) * b.permute(*range(b.ndim - 3), -1, -3, -2)

        pt_att = (q_pts.unsqueeze(-4) - k_pts.unsqueeze(-5)) ** 2
        pt_att = torch.sum(pt_att, dim=-1)
        hw = self.softplus(self.head_weights).view(*((1,) * len(pt_att.shape[:-2]) + (-1, 1)))
        hw = hw * math.sqrt(1.0 / (3 * (self.no_qk_points * 9.0 / 2)))
        pt_att = torch.sum(pt_att * hw, dim=-1) * (-0.5)

        square_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
        square_mask = self.inf * (square_mask - 1)
        a = a + pt_att.permute(*range(pt_att.ndim - 3), -1, -3, -2) + square_mask.unsqueeze(-3)
        a = self.softmax(a)

        o = torch.matmul(a, v.transpose(-2, -3)).transpose(-2, -3)
        o = o.reshape(*o.shape[:-2], -1)

        v_pts_p = v_pts.permute(*range(v_pts.ndim - 4), -3, -1, -4, -2)
        o_pt = torch.matmul(a.unsqueeze(-3), v_pts_p)
        o_pt = o_pt.permute(*range(o_pt.ndim - 4), -2, -4, -1, -3)
        o_pt = t[..., None, None].invert_apply(o_pt)
        o_pt_norm = torch.sqrt(torch.sum(o_pt**2, dim=-1) + self.eps).reshape(*o_pt.shape[:-3], -1)
        o_pt = o_pt.reshape(*o_pt.shape[:-3], -1, 3)

        o_pair = torch.matmul(a.transpose(-2, -3), z).reshape(*o.shape[:-1], -1)
        return self.linear_out(torch.cat((o, *torch.unbind(o_pt, dim=-1), o_pt_norm, o_pair), dim=-1))


class _Genie3ReducedIPA(nn.Module):
    """Faithful replica of ``ReducedInvariantPointAttention`` (must NOT be patched)."""

    def __init__(self, c_s: int = 24, c_z: int = 12, c_hidden: int = 8, no_heads: int = 3) -> None:
        super().__init__()
        self.linear_q = nn.Linear(c_s, no_heads * c_hidden)
        self.linear_kv = nn.Linear(c_s, 2 * no_heads * c_hidden)
        self.linear_b = nn.Linear(c_z, no_heads)
        self.linear_out = nn.Linear(no_heads * (c_z + c_hidden), c_s)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del z, mask
        return s


def test_genie3_trigger_table_and_ipa_patch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    mod_name = "genie3.generation.model.module.invariant_point_attention"
    assert afm_hook._STATIC_TRIGGER_NAMES[mod_name] == ("ipa_models",)
    live_map = {k: tuple(n for n, _ in v) for k, v in ordered_trigger_map().items()}
    assert afm_hook._STATIC_TRIGGER_NAMES == live_map
    assert live_map[mod_name] == ("ipa_models",)

    # ReducedInvariantPointAttention must never be detected as a supported IPA dialect.
    reduced = _Genie3ReducedIPA()
    assert ipa_models.detect_ipa_dialect(reduced) is None

    # Install synthetic Genie 3 module and patch via IpaModelsPlugin.
    fake_mod = types.ModuleType(mod_name)
    _Genie3InvariantPointAttention.__module__ = mod_name
    _Genie3ReducedIPA.__module__ = mod_name
    fake_mod.InvariantPointAttention = _Genie3InvariantPointAttention
    fake_mod.ReducedInvariantPointAttention = _Genie3ReducedIPA
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)
    monkeypatch.setattr(ipa_models, "native_trunk_enabled", lambda: True)
    monkeypatch.setattr(ipa_models, "check_plugin_backend_eligibility", lambda *a, **kw: None)

    torch.manual_seed(17)
    gen = torch.Generator().manual_seed(17)
    b, n = 2, 6
    rot = _random_so3((b, n), dtype=torch.float32, gen=gen)
    trans = torch.randn(b, n, 3, generator=gen)
    mask_f = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]])
    valid_bool = mask_f.bool()

    mod = _Genie3InvariantPointAttention()
    s0 = torch.randn(b, n, 24, generator=gen, requires_grad=True)
    z0 = torch.randn(b, n, n, 12, generator=gen, requires_grad=True)
    t0 = _Genie3T(rot.clone(), trans.clone())

    y_ref = mod(s0, z0, t0, mask_f)
    (y_ref * mask_f.unsqueeze(-1)).sum().backward()
    ref_s_grad = s0.grad.clone()
    ref_z_grad = z0.grad.clone()
    ref_hw_grad = mod.head_weights.grad.clone()
    ref_out_grad = mod.linear_out.weight.grad.clone()
    assert mod.orig_calls == 1

    reset_dispatch_stats()
    res = ipa_models.patch_ipa_models()
    assert res.active is True
    assert any(mod_name in sym and "InvariantPointAttention" in sym for sym in res.patched_symbols)
    assert not any("ReducedInvariantPointAttention" in sym for sym in res.patched_symbols)

    try:
        # 1) Positional call matching StructureLayer.forward(si, zij, fi, mask)
        mod.zero_grad()
        s1 = s0.detach().clone().requires_grad_(True)
        z1 = z0.detach().clone().requires_grad_(True)
        y_pos = mod(s1, z1, _Genie3T(rot.clone(), trans.clone()), mask_f)
        assert mod.orig_calls == 1  # accelerated path bypassed orig_fn
        assert torch.allclose(y_pos[valid_bool], y_ref.detach()[valid_bool], atol=1e-5, rtol=1e-5)
        assert torch.isfinite(y_pos).all()
        (y_pos * mask_f.unsqueeze(-1)).sum().backward()
        assert torch.allclose(s1.grad[valid_bool], ref_s_grad[valid_bool], atol=1e-4, rtol=1e-4)
        assert torch.allclose(z1.grad, ref_z_grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mod.head_weights.grad, ref_hw_grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mod.linear_out.weight.grad, ref_out_grad, atol=1e-4, rtol=1e-4)

        # 2) Keyword call with Genie 3's ``t=...`` parameter and bool mask
        y_kw = mod(s=s0.detach(), z=z0.detach(), t=_Genie3T(rot, trans), mask=valid_bool)
        assert mod.orig_calls == 1
        assert torch.allclose(y_kw[valid_bool], y_ref.detach()[valid_bool], atol=1e-5, rtol=1e-5)

        stats = get_dispatch_stats()
        assert stats["dispatches"].get("ipa_models:ipa_fwd:cpu", 0) == 2

        # 3) Conflicting duplicate frame kwargs (``r`` and ``t`` together) cleanly decline.
        plan_dup = ipa_models._prepare_ipa_dispatch(
            mod,
            "openfold",
            "auto",
            True,
            (s0.detach(), z0.detach()),
            {"r": _Genie3T(rot, trans), "t": _Genie3T(rot, trans), "mask": mask_f},
        )
        assert plan_dup is None

        # 4) ReducedInvariantPointAttention remains untouched.
        out_red = reduced(s0.detach(), z0.detach(), mask_f)
        assert torch.equal(out_red, s0.detach())
    finally:
        ipa_models.unpatch_ipa_models()


def test_boltz_community_use_flash_attn_and_conditioning_cache_contracts() -> None:
    def _pf_forward(self, s, z, mask, pair_mask, use_kernels=False, use_flash_attn=False):
        del self, s, z, mask, pair_mask, use_kernels, use_flash_attn

    def _pf_noseq_forward(self, z, pair_mask, use_kernels=False, use_flash_attn=False):
        del self, z, pair_mask, use_kernels, use_flash_attn

    def _msa_forward(self, z, emb, feats, use_kernels=False, use_flash_attn=False):
        del self, z, emb, feats, use_kernels, use_flash_attn

    def _varargs_forward(self, *args, **kwargs):
        del self, args, kwargs

    def _dt_forward(self, a, s, bias=None, mask=None, to_keys=None, multiplicity=1, conditioning_cache=None):
        del self, a, s, bias, mask, to_keys, multiplicity, conditioning_cache

    def _atom_forward(self, q, c, bias, to_keys, mask, multiplicity=1, conditioning_cache=None):
        del self, q, c, bias, to_keys, mask, multiplicity, conditioning_cache

    inst = object()
    s, z, m, pm = torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1)

    # PairformerModule: benign use_flash_attn=False/None passes (kwarg, positional, and varargs); True declines.
    vals, reason = afm_boltz2._bind_contract_or_varargs(
        _pf_forward, inst, (s, z), {"mask": m, "pair_mask": pm, "use_kernels": False, "use_flash_attn": False},
        contract=afm_boltz2._BOLTZ2_PAIRFORMER_CONTRACT,
    )
    assert vals is not None and reason == "ok"

    vals_pos, reason_pos = afm_boltz2._bind_contract_or_varargs(
        _pf_forward, inst, (s, z, m, pm, False, False), {},
        contract=afm_boltz2._BOLTZ2_PAIRFORMER_CONTRACT,
    )
    assert vals_pos is not None and reason_pos == "ok"

    vals_va, reason_va = afm_boltz2._bind_contract_or_varargs(
        _varargs_forward, inst, (s, z, m, pm), {"use_kernels": False, "use_flash_attn": False},
        contract=afm_boltz2._BOLTZ2_PAIRFORMER_CONTRACT,
    )
    assert vals_va is not None and reason_va == "ok"

    vals_true, reason_true = afm_boltz2._bind_contract_or_varargs(
        _pf_forward, inst, (s, z), {"mask": m, "pair_mask": pm, "use_kernels": False, "use_flash_attn": True},
        contract=afm_boltz2._BOLTZ2_PAIRFORMER_CONTRACT,
    )
    assert vals_true is None and reason_true == "non_default_param:use_flash_attn"

    # PairformerNoSeqModule: False passes, True declines.
    vals_ns, reason_ns = afm_boltz2._bind_contract_or_varargs(
        _pf_noseq_forward, inst, (z, pm), {"use_kernels": False, "use_flash_attn": False},
        contract=afm_boltz2._BOLTZ2_PAIRFORMER_NOSEQ_CONTRACT,
    )
    assert vals_ns is not None and reason_ns == "ok"
    vals_ns_pos, reason_ns_pos = afm_boltz2._bind_contract_or_varargs(
        _pf_noseq_forward, inst, (z, pm, False, False), {},
        contract=afm_boltz2._BOLTZ2_PAIRFORMER_NOSEQ_CONTRACT,
    )
    assert vals_ns_pos is not None and reason_ns_pos == "ok"
    vals_ns_true, reason_ns_true = afm_boltz2._bind_contract_or_varargs(
        _pf_noseq_forward, inst, (z, pm), {"use_kernels": False, "use_flash_attn": True},
        contract=afm_boltz2._BOLTZ2_PAIRFORMER_NOSEQ_CONTRACT,
    )
    assert vals_ns_true is None and reason_ns_true == "non_default_param:use_flash_attn"

    # MSAModule: False passes (kwarg + positional + varargs), True declines.
    vals_msa, reason_msa = afm_boltz2._bind_contract_or_varargs(
        _msa_forward, inst, (z, s, {}), {"use_kernels": False, "use_flash_attn": False},
        contract=afm_boltz2._BOLTZ2_MSA_DICT_CONTRACT,
    )
    assert vals_msa is not None and reason_msa == "ok"
    vals_msa_pos, reason_msa_pos = afm_boltz2._bind_contract_or_varargs(
        _msa_forward, inst, (z, s, {}, False, False), {},
        contract=afm_boltz2._BOLTZ2_MSA_DICT_CONTRACT,
    )
    assert vals_msa_pos is not None and reason_msa_pos == "ok"
    vals_msa_true, reason_msa_true = afm_boltz2._bind_contract_or_varargs(
        _msa_forward, inst, (z, s, {}), {"use_kernels": False, "use_flash_attn": True},
        contract=afm_boltz2._BOLTZ2_MSA_DICT_CONTRACT,
    )
    assert vals_msa_true is None and reason_msa_true == "non_default_param:use_flash_attn"

    # DiffusionTransformer & AtomTransformer: conditioning_cache=None passes; active cache object declines.
    vals_dt, reason_dt = afm_boltz2._bind_contract_or_varargs(
        _dt_forward, inst, (s, s), {"bias": z, "mask": m, "conditioning_cache": None},
        contract=afm_boltz2._DIFF_TRANSFORMER_CONTRACT,
    )
    assert vals_dt is not None and reason_dt == "ok"
    vals_dt_obj, reason_dt_obj = afm_boltz2._bind_contract_or_varargs(
        _dt_forward, inst, (s, s), {"bias": z, "mask": m, "conditioning_cache": object()},
        contract=afm_boltz2._DIFF_TRANSFORMER_CONTRACT,
    )
    assert vals_dt_obj is None and reason_dt_obj == "non_default_param:conditioning_cache"

    vals_at, reason_at = afm_boltz2._bind_contract_or_varargs(
        _atom_forward, inst, (s, s, z, None, m), {"conditioning_cache": None},
        contract=afm_boltz2._ATOM_TRANSFORMER_CONTRACT,
    )
    assert vals_at is not None and reason_at == "ok"
    vals_at_obj, reason_at_obj = afm_boltz2._bind_contract_or_varargs(
        _atom_forward, inst, (s, s, z, None, m), {"conditioning_cache": object()},
        contract=afm_boltz2._ATOM_TRANSFORMER_CONTRACT,
    )
    assert vals_at_obj is None and reason_at_obj == "non_default_param:conditioning_cache"

    # Tier-1 torch.convert contracts match the same policy.
    pf_c = afm_convert._CALL_CONTRACTS["boltz2_pf"]
    assert pf_c.bind(_pf_forward, inst, (s, z), {"mask": m, "pair_mask": pm, "use_flash_attn": False}) is not None
    assert pf_c.bind(_pf_forward, inst, (s, z), {"mask": m, "pair_mask": pm, "use_flash_attn": True}) is None

    at_c = afm_convert._CALL_CONTRACTS["atom_transformer"]
    assert at_c.bind(_atom_forward, inst, (s, s, z, None, m), {"conditioning_cache": None}) is not None
    assert at_c.bind(_atom_forward, inst, (s, s, z, None, m), {"conditioning_cache": object()}) is None
