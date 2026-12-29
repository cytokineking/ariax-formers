# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave 8.5 CPU regression tests: non-separable 2D mask fail-open & OpenFold3 probe/diag."""
from __future__ import annotations

import copy
import importlib
import importlib.metadata
import math
import subprocess
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import boltzgen as boltzgen_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.plugins import openfold3 as of3_plugin
from ariax_formers.plugins import protenix as protenix_plugin
torch_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch.ops import ModelKind, OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


def _make_mock_of3_stack(
    *,
    c_z: int = 128,
    c_s: int = 384,
    h_tri: int = 4,
    d_tri: int = 32,
    h_s: int = 16,
    d_s: int = 24,
    end_mode: str = "no_transpose",
    swap_ab_in: bool = False,
    expose_attr: bool = False,
    raise_in_ta_end: bool = False,
    use_of3_linear_name: bool = False,
    norm_eps: float = 1e-5,
    attn_mask_bias: float = -1e9,
) -> nn.Module:
    class _TM(nn.Module):
        def __init__(self, outgoing: bool) -> None:
            super().__init__()
            self.outgoing = outgoing
            self.layer_norm_in = nn.LayerNorm(c_z, eps=norm_eps)
            self.layer_norm_out = nn.LayerNorm(c_z, eps=norm_eps)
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
            if self.outgoing:
                eq = "...ikc,...jkc->...ijc"
            elif swap_ab_in:
                eq = "...kjc,...kic->...ijc"
            else:
                eq = "...kic,...kjc->...ijc"
            out = torch.einsum(eq, a, b)
            return self.linear_z(self.layer_norm_out(out)) * torch.sigmoid(self.linear_g(zn))

    class _TA(nn.Module):
        def __init__(self, ending: bool) -> None:
            super().__init__()
            self.ending = ending
            self.layer_norm = nn.LayerNorm(c_z, eps=norm_eps)
            self.linear_q = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_k = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_v = nn.Linear(c_z, h_tri * d_tri, bias=False)
            self.linear_g = nn.Linear(c_z, h_tri * d_tri, bias=False)
            if use_of3_linear_name:
                self.linear = nn.Linear(c_z, h_tri, bias=False)
            else:
                self.linear_b = nn.Linear(c_z, h_tri, bias=False)
            self.linear_o = nn.Linear(h_tri * d_tri, c_z, bias=False)

        def _bias_lin(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x) if use_of3_linear_name else self.linear_b(x)

        def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            if self.ending and raise_in_ta_end:
                raise RuntimeError("boom in tri_att_end")
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if mask is None else mask
            if self.ending and end_mode == "no_transpose":
                zn_orig = self.layer_norm(z)
                bias = self._bias_lin(zn_orig)
                zt = z.transpose(-3, -2)
                pmt = pm.transpose(-2, -1)
                zf = self.layer_norm(zt)
            else:
                zt = z.transpose(-3, -2) if self.ending else z
                pmt = pm.transpose(-2, -1) if self.ending else pm
                zf = self.layer_norm(zt)
                bias = self._bias_lin(zf)
            lead, seq_len = zf.shape[:-3], zf.shape[-2]
            q = self.linear_q(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            k = self.linear_k(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            v = self.linear_v(zf).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            g = torch.sigmoid(self.linear_g(zf)).reshape(*lead, seq_len, seq_len, h_tri, d_tri)
            b = bias.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (1.0 / math.sqrt(float(d_tri)))
            logits = logits + b.unsqueeze(-4) + (1.0 - pmt.unsqueeze(-2).unsqueeze(-2)) * float(attn_mask_bias)
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g).reshape(
                *lead, seq_len, seq_len, h_tri * d_tri
            )
            out = self.linear_o(out)
            return out.transpose(-3, -2) if self.ending else out

    class _SwiGLU(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(c, eps=norm_eps)
            self.linear_1 = nn.Linear(c, c * 2, bias=False)
            self.linear_2 = nn.Linear(c, c * 2, bias=False)
            self.linear_3 = nn.Linear(c * 2, c, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = self.layer_norm(x)
            return self.linear_3(F.silu(self.linear_1(xf)) * self.linear_2(xf))

    class _APB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm_s = nn.LayerNorm(c_s, eps=norm_eps)
            self.layer_norm_z = nn.LayerNorm(c_z, eps=norm_eps)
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
            logits = logits + (1.0 - sm.unsqueeze(-2).unsqueeze(-2)) * float(attn_mask_bias)
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, seq_len, h_s * d_s)
            return self.linear_o(out)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _TM(True)
            self.tri_mul_in = _TM(False)
            self.tri_att_start = _TA(ending=False)
            self.tri_att_end = _TA(ending=True)
            if expose_attr:
                self.tri_att_end.end_bias_no_transpose = (end_mode == "no_transpose")  # type: ignore[attr-defined]
            self.pair_transition = _SwiGLU(c_z)
            self.attention_pair_bias = _APB()
            self.single_transition = _SwiGLU(c_s)

        def forward(
            self, s: torch.Tensor, z: torch.Tensor, sm: torch.Tensor, pm: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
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

        def forward(
            self,
            si: torch.Tensor,
            zij: torch.Tensor,
            si_mask: torch.Tensor | None = None,
            zij_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sm = torch.ones(si.shape[:-1], dtype=si.dtype, device=si.device) if si_mask is None else si_mask
            pm = torch.ones(zij.shape[:-1], dtype=zij.dtype, device=zij.device) if zij_mask is None else zij_mask
            for b in self.blocks:
                si, zij = b(si, zij, sm, pm)
            return si, zij

    m = _Stack().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _make_mock_boltz2_pf_small(c_z: int = 128, c_s: int = 384, h_tri: int = 4, d_tri: int = 32, h_s: int = 16, d_s: int = 24) -> nn.Module:
    m = _make_mock_of3_stack(
        c_z=c_z, c_s=c_s, h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s,
        end_mode="transpose", expose_attr=False, attn_mask_bias=-1e6,
    )
    # Give it a Boltz-style forward(s, z, mask, pair_mask) wrapper.
    class _PF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = m.blocks

        def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None, pair_mask: torch.Tensor | None = None):
            sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if mask is None else mask
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            for blk in self.layers:
                s, z = blk(s, z, sm, pm)
            return s, z

    pf = _PF().eval()
    for p in pf.parameters():
        p.requires_grad_(False)
    return pf


def test_w85_non_separable_mask_fail_open_convert_fwd_and_bwd(monkeypatch: pytest.MonkeyPatch):
    boltz2_plugin.clear_mask_provenance_cache()
    with torch_convert._GLOBAL_VERIFIED_LOCK:
        torch_convert._GLOBAL_VERIFIED_KEYS.clear()
    torch.manual_seed(7)
    mod = _make_mock_boltz2_pf_small()
    s = torch.randn((1, 8, 384))
    z = torch.randn((1, 8, 8, 128))
    sm_all = torch.ones((1, 8))
    pm_all = torch.ones((1, 8, 8))
    sm_pad = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    pm_sep = sm_pad.unsqueeze(-1) * sm_pad.unsqueeze(-2)

    pm_hole = torch.ones((1, 8, 8))
    pm_hole[0, 2, 5] = 0.0
    pm_hole[0, 5, 2] = 0.0
    pm_block = torch.zeros((1, 8, 8))
    pm_block[0, :4, :4] = 1.0
    pm_block[0, 4:, 4:] = 1.0

    # Ground-truth stock outputs.
    ref_s_hole, ref_z_hole = mod(s, z, sm_all, pm_hole)
    ref_s_block, ref_z_block = mod(s, z, sm_all, pm_block)
    with torch.inference_mode():
        pm_inf_hole = torch.ones((1, 8, 8))
        pm_inf_hole[0, 1, 3] = 0.0
        ref_s_inf, ref_z_inf = mod(s, z, sm_all, pm_inf_hole)

    native_calls: list[int] = []
    orig_pf_op = torch.ops.ariax_formers.pairformer_fwd

    def _spy_pf(*args: Any) -> Any:
        native_calls.append(int(args[7]))
        return orig_pf_op(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _spy_pf)

    report = torch_convert.convert(mod, mode="auto", verify=True)
    assert report.total_converted == 1

    # 1. Verify on all_valid -> hits native with MASK_ALL_VALID.
    _s_all, _z_all = mod(s, z, sm_all, pm_all)
    assert len(native_calls) >= 1
    assert native_calls[-1] & int(OpFlag.MASK_ALL_VALID)
    calls_after_all = len(native_calls)

    # 2. Subsequent non-separable hole/block/inference-mode masks MUST NOT bypass via cache!
    got_s_hole, got_z_hole = mod(s, z, sm_all, pm_hole)
    assert len(native_calls) == calls_after_all
    assert float((got_s_hole - ref_s_hole).abs().max().item()) == 0.0
    assert float((got_z_hole - ref_z_hole).abs().max().item()) == 0.0

    got_s_block, got_z_block = mod(s, z, sm_all, pm_block)
    assert len(native_calls) == calls_after_all
    assert float((got_s_block - ref_s_block).abs().max().item()) == 0.0
    assert float((got_z_block - ref_z_block).abs().max().item()) == 0.0

    with torch.inference_mode():
        got_s_inf, got_z_inf = mod(s, z, sm_all, pm_inf_hole)
    assert len(native_calls) == calls_after_all
    assert float((got_s_inf - ref_s_inf).abs().max().item()) == 0.0
    assert float((got_z_inf - ref_z_inf).abs().max().item()) == 0.0

    # All-valid inference_mode() pair_mask stays native without polluting _MASK_PROV_CACHE!
    boltz2_plugin.clear_mask_provenance_cache()
    with torch.inference_mode():
        sm_inf_all = torch.ones((1, 8))
        pm_inf_all = torch.ones((1, 8, 8))
        _si_all, _zi_all = mod(s, z, sm_inf_all, pm_inf_all)
    assert len(native_calls) > calls_after_all
    assert native_calls[-1] & int(OpFlag.MASK_ALL_VALID)
    assert boltz2_plugin.get_mask_provenance_cache_stats()["size"] == 0
    calls_after_all = len(native_calls)

    # 3. Separable padded mask stays native with a DISTINCT verification key!
    state = torch_convert._CONVERT_STATE[mod]
    keys_before_sep = set(state.verified_keys)
    _s_sep, _z_sep = mod(s, z, sm_pad, pm_sep)
    assert len(native_calls) > calls_after_all
    assert native_calls[-1] & int(OpFlag.MASK_SEPARABLE_PADDED)
    assert len(state.verified_keys) == len(keys_before_sep) + 1
    # Verify mask_class distinguishes all_valid vs separable_padded in _shape_regime.
    r_all = torch_convert._shape_regime("pairformer", {"z": z, "seq_mask": sm_all, "pair_mask": pm_all}, mask_class="all_valid")
    r_sep = torch_convert._shape_regime("pairformer", {"z": z, "seq_mask": sm_pad, "pair_mask": pm_sep}, mask_class="separable_padded")
    r_non = torch_convert._shape_regime("pairformer", {"z": z, "seq_mask": sm_all, "pair_mask": pm_hole}, mask_class="non_separable")
    assert len({r_all, r_sep, r_non}) == 3

    # 4. Forward + backward on non-separable mask ALSO fails open cleanly (exact stock grads).
    s_ref_g = s.detach().clone().requires_grad_(True)
    z_ref_g = z.detach().clone().requires_grad_(True)
    orig_fn = state.get_orig_forward()
    assert orig_fn is not None
    rs_b, rz_b = orig_fn(s_ref_g, z_ref_g, sm_all, pm_hole)
    (rs_b.sum() + rz_b.sum()).backward()

    s_g = s.detach().clone().requires_grad_(True)
    z_g = z.detach().clone().requires_grad_(True)
    calls_before_bwd = len(native_calls)
    gs_b, gz_b = mod(s_g, z_g, sm_all, pm_hole)
    (gs_b.sum() + gz_b.sum()).backward()
    assert len(native_calls) == calls_before_bwd
    assert float((gs_b - rs_b).abs().max().item()) == 0.0
    assert float((gz_b - rz_b).abs().max().item()) == 0.0
    assert float((s_g.grad - s_ref_g.grad).abs().max().item()) == 0.0
    assert float((z_g.grad - z_ref_g.grad).abs().max().item()) == 0.0
    assert report.module_stats[""]["last_fallback_reason"] == "non_separable_2d_mask"
    torch_convert.unconvert(mod)


def test_w85_non_separable_mask_fail_open_all_plugins(monkeypatch: pytest.MonkeyPatch):
    boltz2_plugin.clear_mask_provenance_cache()
    slab = torch.zeros((256,), dtype=torch.uint8)
    ws = torch.zeros((256,), dtype=torch.uint8)
    pf_calls: list[int] = []
    po_calls: list[int] = []
    msa_calls: list[int] = []

    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pairformer_fwd",
        lambda *args: (pf_calls.append(int(args[7])), (args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)))[1],
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pair_only_fwd",
        lambda *args: (po_calls.append(int(args[5])), (args[0].clone(), torch.empty((0,), dtype=torch.uint8)))[1],
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "msa_module_fwd",
        lambda *args: (msa_calls.append(int(args[7])), (args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)))[1],
    )

    class _Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
            return ("stock", args, kwargs)

    s = torch.randn((1, 4, 16))
    z = torch.randn((1, 4, 4, 128))
    m = torch.randn((1, 3, 4, 64))
    sm_all = torch.ones((1, 4))
    pm_all = torch.ones((1, 4, 4))
    mm_pad = torch.ones((1, 3, 4))
    mm_pad[0, 2, :] = 0.0
    pm_hole = torch.ones((1, 4, 4))
    pm_hole[0, 0, 2] = 0.0

    # boltz2 (pairformer, pairformer_noseq, msa)
    monkeypatch.setattr(boltz2_plugin, "_get_boltz2_slab", lambda *a, **kw: slab)
    monkeypatch.setattr(boltz2_plugin, "_get_workspace", lambda _d: ws)
    for kind in ("pairformer", "pairformer_noseq", "msa"):
        spec = boltz2_plugin.Boltz2ModuleSpec(
            kind=kind, n_blocks=1, c_z=128, c_z_mid=128, c_s=16, c_m=64, c_opm=32,
            h_tri=4, d_tri=32, h_s=2, d_s=8, h_msa=2, d_msa=4,
            pair_trans_hidden=256, single_trans_hidden=32, msa_trans_hidden=128,
            trans_factor=2, op_flags=int(OpFlag.TRANS_SWIGLU), norm_has_offset=True, eps_norm=1e-5,
            is_canonical_depth=False,
        )
        mod = _Dummy().eval()
        monkeypatch.setattr(boltz2_plugin, "detect_boltz2_module", lambda _m, _sp=spec: _sp)
        assert boltz2_plugin.patch_module(mod).active
        if kind == "pairformer":
            out = mod(s, z, sm_all, pm_hole)
            assert isinstance(out, tuple) and out[0] == "stock" and len(pf_calls) == 0
        elif kind == "pairformer_noseq":
            out = mod(z, pm_hole)
            assert isinstance(out, tuple) and out[0] == "stock" and len(po_calls) == 0
        else:
            out_hole = mod(z, m, mm_pad, pm_hole)
            assert isinstance(out_hole, tuple) and out_hole[0] == "stock" and len(msa_calls) == 0
            # All-valid pair_mask with padded msa_mask stays native!
            _ = mod(z, m, mm_pad, pm_all)
            assert len(msa_calls) == 1
        boltz2_plugin.unpatch_module(mod)

    # protenix (pairformer, msa)
    cache = TorchWeightSlabCache()
    monkeypatch.setattr(protenix_plugin, "_get_workspace", lambda _d: ws)
    monkeypatch.setattr(cache, "get_or_build", lambda *a, **kw: type("E", (), {"slab": slab})())
    for kind, mk in (("pairformer", int(ModelKind.PROTENIX_V1)), ("msa", int(ModelKind.MSA_PAIRFORMER))):
        spec = protenix_plugin.ProtenixModuleSpec(
            kind=kind, variant="v1", model_kind=mk, n_blocks=1, c_z=128, c_z_mid=128, c_s=16, c_m=64, c_opm=32,
            h_tri=4, d_tri=32, h_s=2, d_s=8, h_msa=2, d_msa=4,
            pair_trans_hidden=256, single_trans_hidden=32, msa_trans_hidden=128,
            trans_factor=2, op_flags=int(OpFlag.TRANS_SWIGLU), norm_has_offset=True, eps_norm=1e-5,
        )
        mod = _Dummy().eval()
        monkeypatch.setattr(protenix_plugin, "detect_protenix_module", lambda _m, _sp=spec: _sp)
        assert protenix_plugin.patch_module(mod, cache=cache).active
        if kind == "pairformer":
            n0 = len(pf_calls)
            assert mod(s, z, pm_hole, sm_all)[0] == "stock" and len(pf_calls) == n0
            _ = mod(s, z, pm_all, sm_all)
            assert len(pf_calls) == n0 + 1
        else:
            n0 = len(msa_calls)
            assert mod(m, z, mm_pad, pm_hole)[0] == "stock" and len(msa_calls) == n0
            _ = mod(m, z, mm_pad, pm_all)
            assert len(msa_calls) == n0 + 1
        protenix_plugin.unpatch_module(mod)

    # esmfold2
    esm_spec = esmfold2_plugin.ESMFold2ModuleSpec(
        variant="custom", n_blocks=1, c_z=256, c_z_mid=128, pair_trans_hidden=512,
        trans_factor=2, op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SKIP_TRIATTN), norm_has_offset=True, eps_norm=1e-5,
    )
    class _EF2Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, z: torch.Tensor, pair_mask: Any = None) -> tuple[Any, ...]:
            return ("stock", (z, pair_mask), {})

    esm_mod = _EF2Dummy().eval()
    monkeypatch.setattr(esmfold2_plugin, "detect_esmfold2_module", lambda _m: esm_spec)
    monkeypatch.setattr(esmfold2_plugin, "_get_workspace", lambda _d: ws)
    assert esmfold2_plugin.patch_module(esm_mod, cache=cache).active
    n0 = len(po_calls)
    z256 = torch.randn((1, 4, 4, 256))
    assert esm_mod(z256, pm_hole)[0] == "stock" and len(po_calls) == n0
    _ = esm_mod(z256, pm_all)
    assert len(po_calls) == n0 + 1
    esmfold2_plugin.unpatch_module(esm_mod)

    # boltzgen (pairformer & pairformer_noseq)
    monkeypatch.setattr(boltzgen_plugin, "check_boltzgen_compatibility", lambda _m: (True, "ok"))
    monkeypatch.setattr(boltzgen_plugin, "_get_non_inference_workspace", lambda _d: ws)
    class _BGPFDummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, s: torch.Tensor, z: torch.Tensor, mask: Any = None, pair_mask: Any = None) -> tuple[Any, ...]:
            return ("stock", (s, z, mask, pair_mask), {})

    class _BGPFNoSeqDummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, z: torch.Tensor, pair_mask: Any = None) -> tuple[Any, ...]:
            return ("stock", (z, pair_mask), {})

    for kind in ("pairformer", "pairformer_noseq"):
        bg_spec = boltzgen_plugin.BoltzGenModuleSpec(
            kind=kind, n_blocks=1, c_z=128, c_z_mid=128, c_s=16,
            h_tri=4, d_tri=32, h_s=2, d_s=8, pair_trans_hidden=256, single_trans_hidden=32,
            trans_factor=2, op_flags=int(OpFlag.TRANS_SWIGLU), norm_has_offset=True, eps_norm=1e-5,
            attn_mask_bias=-1e6,
        )
        bg_mod = (_BGPFDummy() if kind == "pairformer" else _BGPFNoSeqDummy()).eval()
        monkeypatch.setattr(boltzgen_plugin, "detect_boltzgen_module", lambda _m, _sp=bg_spec: _sp)
        assert boltzgen_plugin.patch_module(bg_mod, cache=cache).active
        if kind == "pairformer":
            n0 = len(pf_calls)
            assert bg_mod(s, z, sm_all, pm_hole)[0] == "stock" and len(pf_calls) == n0
            _ = bg_mod(s, z, sm_all, pm_all)
            assert len(pf_calls) == n0 + 1
            assert pf_calls[-1] & int(OpFlag.MASK_ALL_VALID)
        else:
            n0 = len(po_calls)
            assert bg_mod(z, pm_hole)[0] == "stock" and len(po_calls) == n0
            _ = bg_mod(z, pm_all)
            assert len(po_calls) == n0 + 1
            assert po_calls[-1] & int(OpFlag.MASK_ALL_VALID)
        boltzgen_plugin.unpatch_module(bg_mod)


def test_w85_of3_native_device_probe_no_deepcopy_and_provenance(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AFM_OPENFOLD3_VERSION", raising=False)
    monkeypatch.delitem(sys.modules, "openfold3", raising=False)
    monkeypatch.setattr(importlib.metadata, "version", lambda _n: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError("openfold3")))
    monkeypatch.setenv("AFM_VERBOSE", "1")

    def _forbid_deepcopy(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("copy.deepcopy must not be called by _probe_of3_end_bias_no_transpose")

    monkeypatch.setattr(copy, "deepcopy", _forbid_deepcopy)

    for end_mode, expected in (("transpose", False), ("no_transpose", True)):
        torch.manual_seed(202 + int(expected))
        m = _make_mock_of3_stack(c_z=16, c_s=16, h_tri=2, d_tri=8, h_s=2, d_s=8, end_mode=end_mode, expose_attr=False, use_of3_linear_name=True)
        ta_end = m.blocks[0].tri_att_end
        ta_end.train()  # Verify probe saves & restores training mode cleanly!
        w_before = ta_end.linear_o.weight.detach().clone()

        diag = of3_plugin._probe_of3_end_bias_no_transpose_diag(ta_end)
        assert diag["result"] is expected
        assert diag["device"] == "cpu"
        assert diag["err_trans"] is not None and diag["err_no_t"] is not None
        assert diag["exc_str"] is None
        assert diag["call_variant"] == "kw_mask"
        assert ta_end.training is True
        assert ta_end.linear_o.training is True
        assert torch.equal(ta_end.linear_o.weight, w_before)

        # Detect & convert.py preserve exact resolve_source provenance string (does not overwrite "probe").
        spec = of3_plugin.detect_openfold3_module(m.eval())
        assert spec is not None
        assert spec.end_bias_no_transpose is expected
        assert spec.resolve_source == "probe"

        cand = torch_convert._spec_from_openfold3(m, spec)
        assert cand.resolve_source == "probe"
        desc = torch_convert._stage2_verify_candidate(cand, enable_frozen_bwd=True, allow_fp8=False, prec_flags=0)
        assert desc.resolve_source == "probe"
        assert desc.detector == "plugin:openfold3"

    # Verify exception handling leaves training mode restored and populates exc_str cleanly.
    m_err = _make_mock_of3_stack(c_z=16, c_s=16, h_tri=2, d_tri=8, h_s=2, d_s=8, end_mode="transpose", raise_in_ta_end=True)
    ta_err = m_err.blocks[0].tri_att_end
    ta_err.train()
    diag_err = of3_plugin._probe_of3_end_bias_no_transpose_diag(ta_err)
    assert diag_err["result"] is None
    assert diag_err["reason"] == "call_failed"
    assert diag_err["exc_str"] is not None and "boom in tri_att_end" in diag_err["exc_str"]
    assert ta_err.training is True
    assert ta_err.linear_o.training is True

    # Verify source regex handles exact OpenFold3 self.linear(x) naming.
    class _FakeOf3End:
        def __init__(self) -> None:
            self.linear = nn.Linear(4, 2, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.transpose(-2, -3)
            return self.linear(x)

    assert of3_plugin._infer_of3_variant_from_source(_FakeOf3End()) is False

    class _FakeOf3EndNoT:
        def __init__(self) -> None:
            self.linear = nn.Linear(4, 2, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b = self.linear(x)
            return x.transpose(-2, -3) + b[..., :1]

    assert of3_plugin._infer_of3_variant_from_source(_FakeOf3EndNoT()) is True


def test_w85_probe_of3_block_parity_all_sublayers():
    for end_mode, swap_ab in (("transpose", False), ("no_transpose", False), ("transpose", True)):
        torch.manual_seed(300 + int(end_mode == "no_transpose") * 10 + int(swap_ab))
        m = _make_mock_of3_stack(
            c_z=16, c_s=16, h_tri=2, d_tri=8, h_s=2, d_s=8,
            end_mode=end_mode, swap_ab_in=swap_ab, expose_attr=False, use_of3_linear_name=True, norm_eps=1e-6,
        )
        blk = m.blocks[0]
        blk.train()
        w_before = {k: v.detach().clone() for k, v in blk.state_dict().items()}

        res = of3_plugin.probe_of3_block_parity(blk)
        assert res["end_bias_probe"]["result"] is (end_mode == "no_transpose")
        assert res["eps_norm"] == pytest.approx(1e-6)
        assert blk.training is True
        for k, v in blk.state_dict().items():
            assert torch.equal(v, w_before[k])

        subs = res["sublayers"]
        for key in ("tri_mul_out", "tri_att_start", "pair_transition", "single_attention", "single_transition"):
            assert subs[key]["rel_l2"] < 1e-4, f"{key}: {subs[key]}"
            assert subs[key]["cos"] > 0.9999, f"{key}: {subs[key]}"
            assert subs[key]["max_abs"] < 1e-4, f"{key}: {subs[key]}"

        exp_tmi = "tri_mul_in_swap_true" if swap_ab else "tri_mul_in_swap_false"
        exp_tae = "tri_att_end_no_trans" if end_mode == "no_transpose" else "tri_att_end_trans"
        assert res["best_tri_mul_in"] == exp_tmi
        assert res["best_tri_att_end"] == exp_tae
        assert subs[exp_tmi]["rel_l2"] < 1e-4
        assert subs[exp_tae]["rel_l2"] < 1e-4

        exp_combo = f"swap_{int(swap_ab)}_end_no_t_{int(end_mode == 'no_transpose')}"
        assert res["full_block"]["best_combo"] == exp_combo
        best = res["full_block"]["combos"][exp_combo]
        assert best["s"]["rel_l2"] < 1e-4 and best["s"]["cos"] > 0.9999
        assert best["z"]["rel_l2"] < 1e-4 and best["z"]["cos"] > 0.9999


def test_w85_of3_051_caller_transposed_pairblock_probe_and_source():
    """Replicate real OpenFold3 0.5.1 PairBlock(z^T + tri_att_end(..., transpose_bias=True))."""
    torch.manual_seed(851)

    class _OF3TriangleAttention(nn.Module):
        def __init__(self, c_z: int, h: int, d: int, starting: bool = True):
            super().__init__()
            self.starting = starting
            self.h, self.d = h, d
            self.layer_norm = nn.LayerNorm(c_z)
            self.linear_z = nn.Linear(c_z, h, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, transpose_bias: bool = False) -> torch.Tensor:
            if not self.starting:
                x = x.transpose(-2, -3)
                if mask is not None:
                    mask = mask.transpose(-1, -2)
            x = self.layer_norm(x)
            b_raw = self.linear_z(x)
            bias = b_raw.permute(0, 3, 2, 1) if transpose_bias else b_raw.permute(0, 3, 1, 2)
            L = x.shape[-2]
            q = self.mha.linear_q(x).reshape(1, L, L, self.h, self.d)
            k = self.mha.linear_k(x).reshape(1, L, L, self.h, self.d)
            v = self.mha.linear_v(x).reshape(1, L, L, self.h, self.d)
            g = torch.sigmoid(self.mha.linear_g(x)).reshape(1, L, L, self.h, self.d)
            logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (1.0 / math.sqrt(self.d)) + bias.unsqueeze(-4)
            if mask is not None:
                logits = logits + (1.0 - mask.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g).reshape(1, L, L, self.h * self.d)
            out = self.mha.linear_o(out)
            if not self.starting:
                out = out.transpose(-2, -3)
            return out

    base_stack = _make_mock_of3_stack(c_z=16, c_s=16, h_tri=2, d_tri=8, h_s=2, d_s=8, expose_attr=False)
    base_blk = base_stack.blocks[0]

    def _make_pairblock_cls(pass_transpose_bias: bool):
        if pass_transpose_bias:
            class _PairBlockTBTrue(nn.Module):
                def __init__(self, b):
                    super().__init__()
                    self.tri_mul_out = b.tri_mul_out
                    self.tri_mul_in = b.tri_mul_in
                    self.tri_att_start = _OF3TriangleAttention(16, 2, 8, starting=True)
                    self.tri_att_end = _OF3TriangleAttention(16, 2, 8, starting=True)
                    self.pair_transition = b.pair_transition

                def tri_att_start_end(self, z, pair_mask):
                    z = z + self.tri_att_start(z, mask=pair_mask)
                    z = z.transpose(-2, -3)
                    z = z + self.tri_att_end(z, mask=pair_mask.transpose(-1, -2), transpose_bias=True)
                    z = z.transpose(-2, -3)
                    return z

                def forward(self, z, pair_mask):
                    z = z + self.tri_mul_out(z, pair_mask)
                    z = z + self.tri_mul_in(z, pair_mask)
                    z = self.tri_att_start_end(z, pair_mask)
                    z = z + self.pair_transition(z)
                    return z
            return _PairBlockTBTrue
        else:
            class _PairBlockTBFalse(nn.Module):
                def __init__(self, b):
                    super().__init__()
                    self.tri_mul_out = b.tri_mul_out
                    self.tri_mul_in = b.tri_mul_in
                    self.tri_att_start = _OF3TriangleAttention(16, 2, 8, starting=True)
                    self.tri_att_end = _OF3TriangleAttention(16, 2, 8, starting=True)
                    self.pair_transition = b.pair_transition

                def tri_att_start_end(self, z, pair_mask):
                    z = z + self.tri_att_start(z, mask=pair_mask)
                    z = z.transpose(-2, -3)
                    z = z + self.tri_att_end(z, mask=pair_mask.transpose(-1, -2), transpose_bias=False)
                    z = z.transpose(-2, -3)
                    return z

                def forward(self, z, pair_mask):
                    z = z + self.tri_mul_out(z, pair_mask)
                    z = z + self.tri_mul_in(z, pair_mask)
                    z = self.tri_att_start_end(z, pair_mask)
                    z = z + self.pair_transition(z)
                    return z
            return _PairBlockTBFalse

    class _OF3Block(nn.Module):
        def __init__(self, pb, apb, ts):
            super().__init__()
            self.pair_stack = pb
            self.attn_pair_bias = apb
            self.single_transition = ts

        def forward(self, s, z, sm, pm):
            z = self.pair_stack(z, pm)
            s = s + self.attn_pair_bias(s, z, sm)
            s = s + self.single_transition(s)
            return s, z

    class _OF3Stack(nn.Module):
        def __init__(self, blk):
            super().__init__()
            self.blocks = nn.ModuleList([blk])

        def forward(self, s, z, sm, pm):
            for b in self.blocks:
                s, z = b(s, z, sm, pm)
            return s, z

    for tb_flag in (True, False):
        pb = _make_pairblock_cls(tb_flag)(copy.deepcopy(base_blk))
        blk = _OF3Block(pb, copy.deepcopy(base_blk.attention_pair_bias), copy.deepcopy(base_blk.single_transition))
        stack = _OF3Stack(blk).eval()
        for p in stack.parameters():
            p.requires_grad_(False)

        # 1. Non-zero weights -> live block probe resolves accurately!
        var, end_no_t, src = of3_plugin._resolve_of3_variant_with_source(stack, allow_probe=True)
        assert end_no_t is tb_flag, (tb_flag, var, end_no_t, src)
        assert src == "probe", (tb_flag, src)

        # 2. Zero-init weights -> PairBlock source inspection resolves accurately!
        with torch.no_grad():
            blk.pair_stack.tri_att_end.linear_z.weight.zero_()
        var_z, end_no_t_z, src_z = of3_plugin._resolve_of3_variant_with_source(stack, allow_probe=True)
        assert end_no_t_z is tb_flag, (tb_flag, var_z, end_no_t_z, src_z)
        assert src_z == "source", (tb_flag, src_z)


def test_w85_zero_eager_torch_import():
    code = (
        "import sys; "
        "import ariax_formers; "
        "import ariax_formers.plugins.openfold3; "
        "import ariax_formers.plugins.boltz2; "
        "import ariax_formers.plugins.protenix; "
        "import ariax_formers.plugins.esmfold2; "
        "import ariax_formers.plugins.boltzgen; "
        "assert 'torch' not in sys.modules and 'jax' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
