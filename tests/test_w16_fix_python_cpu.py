# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression suite verifying all 24 Wave 16 Astra Seat B (python/) fixes."""
from __future__ import annotations

import functools
import gc
import importlib
import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.metal import _mps_dispatch, mps_build
from ariax_formers.plugins import (
    bioemu2,
    boltz2 as boltz2_plugin,
    chai1_eager,
    esmc as esmc_plugin,
    esmfold2 as ef2_plugin,
    mol1,
    ordered_trigger_map,
    promera2,
    rf3_rfd3,
    rfd4_proteina,
)
from ariax_formers.torch import diffusion_graph as dg
from ariax_formers.torch import ops as afm_ops
from ariax_formers.tpu import torch_xla_bridge

afm_convert = importlib.import_module("ariax_formers.torch.convert")


def _fake_esmc_spec(n_layers: int = 2, d_model: int = 16, n_heads: int = 1) -> esmc_plugin.EsmcStandaloneSpec:
    return esmc_plugin.EsmcStandaloneSpec(
        kind="hf_esmc_model",
        n_total_layers=n_layers,
        prefix_blocks=0,
        n_native_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=d_model // n_heads,
        ff_hidden=d_model * 2,
        residue_scaling_factor=1.0,
        rope_base=10000.0,
        ln_eps=1e-5,
        attn_ln_has_bias=False,
        ffn_ln_has_bias=False,
        has_final_norm=True,
        return_style="hf_esmc_base",
        op_flags=0,
    )


# ---------------------------------------------------------------------------
# P0 #1: MultiStepRolloutGraph retains owned_kw strongly
# ---------------------------------------------------------------------------

def test_p0_01_multistep_rollout_graph_retains_owned_kw() -> None:
    captured: dict[str, Any] = {}

    class _FakeGraph:
        def replay(self) -> None:
            pass

    def _fake_capture(body, buf_a, buf_b, sched_buf, unroll_k):
        out = body()
        captured["out_shape"] = tuple(out.shape)
        return _FakeGraph(), out

    runner = dg.MultiStepRolloutGraph(rollout_steps="4", capture_backend=_fake_capture)
    x = torch.randn(1, 4, 8)
    z = torch.randn(1, 4, 4, 8)
    sched = torch.linspace(1.0, 0.25, 4)

    def _step(cur: torch.Tensor, t: torch.Tensor, *, z_pair: torch.Tensor) -> torch.Tensor:
        return cur + t * z_pair.mean(dim=1)

    with torch.no_grad():
        out = runner.run_rollout(_step, x, total_steps=4, schedule=sched, static_kwargs={"z_pair": z})
    assert out.shape == x.shape
    assert len(runner._chunk_graphs) == 1
    entry = next(iter(runner._chunk_graphs.values()))
    assert "owned_kw" in entry
    assert isinstance(entry["owned_kw"]["z_pair"], torch.Tensor)
    assert entry["owned_kw"]["z_pair"] is not z
    assert torch.equal(entry["owned_kw"]["z_pair"], z)
    # Dropping original caller tensor does NOT drop owned_kw clone from entry.
    del z
    gc.collect()
    assert entry["owned_kw"]["z_pair"].numel() == 1 * 4 * 4 * 8
    runner.reset()


# ---------------------------------------------------------------------------
# P0 #2 & P1 #8: PF backward contiguous cotangents, mandatory dx_aux, RoPE grad decline
# ---------------------------------------------------------------------------

def test_p0_02_and_p1_08_pf_grad_contiguous_aux_and_rope_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def _fake_save(spec, cfg, slab, ws, x_p, x_a, x_c, x_b, *_masks):
        y_p = x_p.clone()
        y_a = x_a.clone() if x_a is not None else x_p.new_empty((0,))
        tape = torch.zeros((16,), dtype=torch.uint8)
        return y_p, y_a, tape

    def _fake_bwd(
        spec, cfg, slab, ws, tape, x_p, x_a, x_c, x_b, dy_p, dy_a,
        _sm, _pm, _mm, _sw, need_dx_aux, need_dx_cond, need_dx_bias,
    ):
        seen["dy_p_contig"] = bool(dy_p.is_contiguous())
        seen["dy_a_present"] = dy_a is not None and dy_a.numel() > 0
        seen["dy_a_contig"] = bool(dy_a.is_contiguous()) if dy_a is not None else False
        seen["need_dx_aux"] = bool(need_dx_aux)
        seen["need_dx_cond"] = bool(need_dx_cond)
        seen["need_dx_bias"] = bool(need_dx_bias)
        dx_p = dy_p.clone()
        dx_a = torch.zeros_like(x_a) if (need_dx_aux and x_a is not None) else x_p.new_empty((0,))
        dx_c = torch.zeros_like(x_c) if (need_dx_cond and x_c is not None) else x_p.new_empty((0,))
        dx_b = torch.zeros_like(x_b) if (need_dx_bias and x_b is not None) else x_p.new_empty((0,))
        return dx_p, dx_a, dx_c, dx_b

    fake_ext = types.SimpleNamespace(
        afm_torch_pf_grad_save_v1=_fake_save,
        afm_torch_pf_grad_bwd_v1=_fake_bwd,
    )
    monkeypatch.setenv("AFM_GRAD_MODULES", "all")
    monkeypatch.setattr(afm_ops, "_w16_torch_ext", lambda: fake_ext)

    slab = torch.zeros((16,), dtype=torch.uint8)
    ws = torch.zeros((16,), dtype=torch.uint8)
    x_p = torch.randn(2, 2, 4, requires_grad=True)
    x_a_frozen = torch.randn(2, 4, requires_grad=False)
    # Pairformer-with-single (kind=1): frozen aux STILL allocates mandatory dx_aux/dy_aux,
    # and .sum().backward() produces an expanded noncontiguous dy_primary!
    res = afm_ops.pf_grad_apply_v1(
        "pairformer", {"kind": 1}, {}, slab, ws, x_p, x_aux=x_a_frozen
    )
    assert res is not None
    y_p, _y_a = res
    y_p.sum().backward()
    assert seen["dy_p_contig"] is True
    assert seen["dy_a_present"] is True
    assert seen["dy_a_contig"] is True
    assert seen["need_dx_aux"] is True
    assert x_p.grad is not None

    # MSA (kind=2) also allocates mandatory aux scratch when aux is frozen.
    seen.clear()
    x_p2 = torch.randn(2, 2, 4, requires_grad=True)
    res2 = afm_ops.pf_grad_apply_v1(
        "msa", {"kind": 2}, {}, slab, ws, x_p2, x_aux=x_a_frozen
    )
    assert res2 is not None
    res2[0].sum().backward()
    assert seen["need_dx_aux"] is True and seen["dy_a_present"] is True

    # AtomSWA (kind=5) MUST decline differentiable RoPE cos/sin (x_cond/x_bias).
    rope_cos = torch.ones(1, 4, 8, requires_grad=True)
    rope_sin = torch.zeros(1, 4, 8, requires_grad=False)
    assert afm_ops.pf_grad_apply_v1(
        "atom_swa", {"kind": 5}, {}, slab, ws, torch.randn(1, 4, 8, requires_grad=True),
        x_aux=torch.randn(1, 4, 48), x_cond=rope_cos, x_bias=rope_sin,
    ) is None
    assert afm_ops.pf_grad_apply_v1(
        "atom_swa", {"kind": 5}, {}, slab, ws, torch.randn(1, 4, 8, requires_grad=True),
        x_aux=torch.randn(1, 4, 48), x_cond=rope_cos.detach(), x_bias=rope_sin.detach().requires_grad_(True),
    ) is None

    # 3D Axial RoPE backward materializes contiguous d_out.
    rope_seen: dict[str, Any] = {}
    fake_ext.afm_torch_eco_axial_rope3d_fwd = lambda x, *_a: x.clone()
    fake_ext.afm_torch_eco_axial_rope3d_bwd = lambda d_out, *_a: (
        rope_seen.__setitem__("contig", bool(d_out.is_contiguous()))
        or (d_out.clone(), torch.empty((0,)))
    )
    xr = torch.randn(1, 4, 2, 4, requires_grad=True)
    cr = torch.zeros(1, 4, 3)
    yr = afm_ops.eco_axial_rope3d(xr, cr, out_dim=4)
    yr.sum().backward()
    assert rope_seen["contig"] is True


# ---------------------------------------------------------------------------
# P0 #3: RFD4 bf16_io derived from activation dtype & rejects mismatches
# ---------------------------------------------------------------------------

def test_p0_03_rfd4_bf16_io_derived_and_rejects_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    fake_ext = types.SimpleNamespace(
        afm_torch_eco_rfd4_rms_adaln_fwd=lambda _B, _L, _C, _H, _Cf, _Cz, _eps, bf16_io, *_r: (
            calls.append(bool(bf16_io)) or {"out_a": torch.zeros(1, 2, 4)}
        )
    )
    monkeypatch.setattr(afm_ops, "_w16_torch_ext", lambda: fake_ext)

    a_bf16 = torch.randn(1, 2, 4, dtype=torch.bfloat16)
    afm_ops.eco_rfd4_rms_adaln(1, 2, 4, 1, a=a_bf16)
    assert calls[-1] is True

    a_f32 = torch.randn(1, 2, 4, dtype=torch.float32)
    afm_ops.eco_rfd4_rms_adaln(1, 2, 4, 1, a=a_f32)
    assert calls[-1] is False

    with pytest.raises(ValueError, match="conflicts"):
        afm_ops.eco_rfd4_rms_adaln(1, 2, 4, 1, bf16_io=False, a=a_bf16)
    with pytest.raises(ValueError, match="mismatch"):
        afm_ops.eco_rfd4_rms_adaln(1, 2, 4, 1, a=a_bf16, q_in=torch.randn(1, 2, 4, dtype=torch.float32))
    with pytest.raises(ValueError, match="FP32"):
        afm_ops.eco_rfd4_rms_adaln(1, 2, 4, 1, a=a_bf16, gamma_a=torch.ones(4, dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# P0 #4, P1 #9, P1 #22, P1 #23: Staged ESMC reload, tied state_dict, W8 & early-return parking
# ---------------------------------------------------------------------------

def test_p0_04_and_p1_09_staged_esmc_reload_and_tied_state_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    class _TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 16)
            self.lm_head = nn.Linear(16, 8, bias=False)
            self.lm_head.weight = self.embed_tokens.weight  # tied alias!
            self.norm = nn.LayerNorm(16)

    mod = _TiedModel().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    orig_emb = mod.embed_tokens.weight.detach().clone()
    orig_norm_w = mod.norm.weight.detach().clone()
    spec = _fake_esmc_spec()
    slab = torch.randint(0, 255, (1024,), dtype=torch.uint8)

    esmc_plugin._stage_esmc_module_for_residency(
        mod, spec, torch.device("cpu"), slab=slab, offs=None, w8_enabled=False, w8_format="bf16"
    )
    esmc_plugin._park_esmc_staged_slab(mod)
    assert int(mod.embed_tokens.weight.numel()) == 0
    assert int(mod.lm_head.weight.numel()) == 0
    assert int(mod.norm.weight.numel()) == 0

    # P1 #9: BOTH tied keys in state_dict() must be valid non-empty tensors matching originals.
    sd = mod.state_dict()
    assert int(sd["embed_tokens.weight"].numel()) == orig_emb.numel()
    assert int(sd["lm_head.weight"].numel()) == orig_emb.numel()
    assert torch.equal(sd["embed_tokens.weight"], orig_emb)
    assert torch.equal(sd["lm_head.weight"], orig_emb)
    assert torch.equal(sd["norm.weight"], orig_norm_w)

    # P0 #4: Reload restores host-only embeddings & norms AND keeps weight tying intact!
    reloaded = esmc_plugin._reload_esmc_staged_slab(mod)
    assert reloaded is not None
    assert torch.equal(mod.embed_tokens.weight, orig_emb)
    assert torch.equal(mod.lm_head.weight, orig_emb)
    assert mod.embed_tokens.weight.data_ptr() == mod.lm_head.weight.data_ptr()
    assert torch.equal(mod.norm.weight, orig_norm_w)

    # Verify _get_or_pack_slab_with_reason reloads BEFORE _extract_native_layers!
    monkeypatch.setenv("AFM_ESMC_RESIDENCY", "staged")
    esmc_plugin._park_esmc_staged_slab(mod)
    seen_numels: list[int] = []
    orig_extract = esmc_plugin._extract_native_layers
    try:
        def _spy_extract(m, sp, *, materialize=True):
            seen_numels.append(int(m.embed_tokens.weight.numel()))
            return ([], (0,), False, False)

        esmc_plugin._extract_native_layers = _spy_extract  # type: ignore[assignment]
        with torch.no_grad():
            packed, reason = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, torch.device("cpu"))
        assert seen_numels and seen_numels[0] == orig_emb.numel()
        assert packed is not None and reason == "ok"
    finally:
        esmc_plugin._extract_native_layers = orig_extract  # type: ignore[assignment]
        esmc_plugin._restore_esmc_staged_params(mod)


def test_p1_22_and_p1_23_esmc_w8_decline_stream_combine_and_early_return_parking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _fake_esmc_spec(n_layers=2, d_model=16, n_heads=1)

    class _FakeHfEsmc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 16)
            self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
            self.norm = nn.LayerNorm(16)
            self.config = types.SimpleNamespace(output_hidden_states=False, output_attentions=False, tie_last_hidden_states=True, return_dict=False)

        def forward(self, input_ids, attention_mask=None, position_ids=None, sequence_id=None, output_hidden_states=None, return_dict=None):
            h = self.norm(self.embed_tokens(input_ids))
            return (h, (h,)) if output_hidden_states else (h,)

    mod = _FakeHfEsmc().eval()
    for p in mod.parameters():
        p.requires_grad_(False)

    # P1 #22a: AFM_W8=esmc without W8 bridge declines explicitly (never silently packs BF16).
    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "esmc")
    monkeypatch.setattr(esmc_plugin, "_extract_native_layers", lambda *_a, **_kw: ([], (0,), False, False))
    monkeypatch.setattr(esmc_plugin, "_native_w8_bridge_ready", lambda *_a, **_kw: False)
    with torch.no_grad():
        packed_w8, reason_w8 = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, torch.device("cpu"))
    assert packed_w8 is None and reason_w8 == "w8_bridge_unavailable"

    # Even when W8 bridge reports ready without full-stack W8 ESMC op, decline explicitly.
    monkeypatch.setattr(esmc_plugin, "_native_w8_bridge_ready", lambda *_a, **_kw: True)
    with torch.no_grad():
        packed_w8b, reason_w8b = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, torch.device("cpu"))
    assert packed_w8b is None and reason_w8b == "w8_esmc_stack_unsupported"

    # P1 #23: Early return on unsupported mask AFTER slab acquisition STILL parks staged slab!
    monkeypatch.delenv("AFM_W8", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.setattr(esmc_plugin, "detect_esmc_module", lambda _m: spec)
    monkeypatch.setattr(esmc_plugin, "_esmc_has_live_descendant_hooks", lambda *_a, **_kw: False)
    slab = torch.zeros((512,), dtype=torch.uint8)
    esmc_plugin._stage_esmc_module_for_residency(
        mod, spec, torch.device("cpu"), slab=slab, offs=None, w8_enabled=False, w8_format="bf16"
    )
    esmc_plugin._park_esmc_staged_slab(mod)
    monkeypatch.setattr(
        esmc_plugin,
        "_get_or_pack_slab_with_reason",
        lambda m, sp, dev: (esmc_plugin._reload_esmc_staged_slab(m), False) and ((esmc_plugin._STAGED_RESIDENCY[m].device_slab, False), "ok"),
    )
    res_patch = esmc_plugin.patch_module(mod)
    assert res_patch.active is True
    try:
        ids = torch.tensor([[1, 2, 3]])
        bad_mask = torch.full((1, 3), 0.5)  # ambiguous 2D float mask -> declined after slab acquired!
        with torch.no_grad():
            mod(ids, attention_mask=bad_mask)
        assert esmc_plugin.esmc_residency_stats(mod)["parked"] is True

        # P1 #22b: Active combine context routes hf_esmc_model through _run_esmfold2_esmc_combine!
        called_combine: list[bool] = []

        def _fake_comb(x, sid, sl, sp, cw, **_kw):
            called_combine.append(True)
            return x, x.float()

        monkeypatch.setattr(ef2_plugin, "_run_esmfold2_esmc_combine", _fake_comb)
        cw = torch.tensor([0.2, 0.3, 0.5])
        with torch.no_grad(), ef2_plugin.esmc_combine_context(cw):
            out_c = mod(ids, output_hidden_states=True, return_dict=False)
        assert called_combine == [True]
        assert len(out_c) == 2 and len(out_c[1]) == 1
        assert esmc_plugin.esmc_residency_stats(mod)["parked"] is True
    finally:
        esmc_plugin.unpatch_module(mod)
        esmc_plugin._restore_esmc_staged_params(mod)


# ---------------------------------------------------------------------------
# P1 #5 & P1 #7: ESMFold2 SWA F.silu + canonical additive mask & inference tensor safety
# ---------------------------------------------------------------------------

def test_p1_05_and_p1_07_esmfold2_swa_silu_and_mask_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    # P1 #7: Versionless inference masks are NOT cached; nonzero in-band float biases rejected.
    ef2_plugin.reset_swa_mask_cache()
    n, hw = 8, 2
    idx = torch.arange(n, dtype=torch.long)
    band = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= hw
    add_mask = torch.where(band, 0.0, -1e9).unsqueeze(0).unsqueeze(0)

    with torch.inference_mode():
        m_inf = add_mask.clone()
        ok1, _, _, r1 = ef2_plugin._validate_4d_swa_mask(m_inf, n, hw, torch_mod=torch)
        assert ok1 is True and r1 == ""
        # In-place mutation on versionless inference tensor MUST be detected!
        m_inf[0, 0, 0, 1] = 0.5
        ok2, _, _, r2 = ef2_plugin._validate_4d_swa_mask(m_inf, n, hw, torch_mod=torch)
        assert ok2 is False and r2 == "non_swa_attention_mask"

    # Regular tensor with nonzero finite additive bias inside band is rejected.
    bad_bias = add_mask.clone()
    bad_bias[0, 0, 2, 2] = -5.0
    ok_b, _, _, r_b = ef2_plugin._validate_4d_swa_mask(bad_bias, n, hw, torch_mod=torch)
    assert ok_b is False and r_b == "non_swa_attention_mask"

    bad_nan = add_mask.clone()
    bad_nan[0, 0, 2, 2] = float("nan")
    ok_n, _, _, r_n = ef2_plugin._validate_4d_swa_mask(bad_nan, n, hw, torch_mod=torch)
    assert ok_n is False and r_n == "non_swa_attention_mask"

    # P1 #5: Bare HF nn.Linear adaln_linear receives F.silu(atom_conditioning).
    c_atom = 16
    seen_mod6: list[torch.Tensor] = []

    class _BareAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 2
            self.sliding_window = 64
            self.qkv_proj = nn.Linear(c_atom, 3 * c_atom, bias=False)
            self.out_proj = nn.Linear(c_atom, c_atom, bias=False)

    class _BareMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(c_atom, 2 * c_atom, bias=False)
            self.down_proj = nn.Linear(c_atom, c_atom, bias=False)

    class _FakeHfAtomLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _BareAttn()
            self.mlp = _BareMlp()
            self.adaln_linear = nn.Linear(c_atom, 6 * c_atom, bias=True)

        def forward(self, a, atom_conditioning, attention_mask=None, position_embeddings=None):
            return a

    layer = _FakeHfAtomLayer().eval().requires_grad_(False)
    monkeypatch.setattr(ef2_plugin, "_try_atom_swa_transformer_fwd", lambda a_in, mod_in, *_a, **_kw: (seen_mod6.append(mod_in.clone()) or a_in))
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    monkeypatch.setattr(TorchWeightSlabCache, "get_or_build", lambda *_a, **_kw: types.SimpleNamespace(slab=torch.zeros(16, dtype=torch.uint8)))
    a = torch.randn(1, 4, c_atom)
    cond = torch.randn(1, 4, c_atom)
    pos = (torch.ones(1, 4, c_atom // 2), torch.zeros(1, 4, c_atom // 2))
    with torch.no_grad():
        handled, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            layer, _FakeHfAtomLayer.forward, (a, cond, None, pos), {}
        )
    assert handled is True and len(seen_mod6) == 1
    expected_mod6 = layer.adaln_linear(F.silu(cond))
    assert torch.allclose(seen_mod6[0], expected_mod6, atol=1e-6)


# ---------------------------------------------------------------------------
# P1 #6, P1 #15, P1 #16: Parent hoist isolation, pair_z + bound callable, Boltz-2 sample
# ---------------------------------------------------------------------------

def test_p1_06_p1_15_p1_16_parent_hoist_isolation_pair_z_and_boltz2_sample() -> None:
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    z_parent = torch.randn(1, 4, 4, 8)
    z_child_1 = torch.ones(1, 4, 4, 8)
    z_child_2 = torch.full((1, 4, 4, 8), 7.0)
    owner = object()

    with torch.no_grad():
        with dg.hoist_scope_context(z_parent, parent_module=owner):
            # Atom bias key MUST NOT substitute parent z_pair even with identical shape!
            o1 = cache.get_or_compute(owner, "atom_raw_precomp:1", z_child_1, lambda: z_child_1.clone())
            o2 = cache.get_or_compute(owner, "atom_raw_precomp:1", z_child_2, lambda: z_child_2.clone())
            assert not torch.equal(o1, o2)
            assert torch.equal(o2, z_child_2)

            # Explicit allow_parent_scope=False retains independent child epoch.
            c1 = cache.get_or_compute(owner, "custom", z_child_1, lambda: z_child_1.clone(), allow_parent_scope=False)
            c2 = cache.get_or_compute(owner, "custom", z_child_2, lambda: z_child_2.clone(), allow_parent_scope=False)
            assert not torch.equal(c1, c2)

    # Independent extra_attn_bias tensor must NOT be substituted with scope.extra_bias.
    eb_scope = torch.zeros(4, 4)
    eb_child = torch.ones(4, 4) * 9.0
    with torch.no_grad():
        with dg.hoist_scope_context(z_parent, parent_module=owner, extra_bias=eb_scope):
            e1 = cache.get_or_compute(owner, "eb_iso", z_parent.permute(0, 3, 1, 2).contiguous(), lambda: eb_scope.clone(), extra_attn_bias=eb_scope)
            e2 = cache.get_or_compute(owner, "eb_iso", z_parent.permute(0, 3, 1, 2).contiguous(), lambda: eb_child.clone(), extra_attn_bias=eb_child)
            assert not torch.equal(e1, e2)
            assert torch.equal(e2, eb_child)

    # P1 #15: pair_z prioritized alongside z_trunk=None, and bound methods don't receive extra self.
    class _CachedDenoiser:
        def forward(self, x: torch.Tensor, z_trunk: torch.Tensor | None = None, pair_z: torch.Tensor | None = None) -> None:
            return None

    dn = _CachedDenoiser()
    zp_found, _ = dg.resolve_parent_hoist_inputs(
        dn.forward, dn, (torch.randn(1, 4, 8), None, z_parent), {}
    )
    assert zp_found is z_parent

    # P1 #16: Boltz-2 diffusion_conditioning["token_trans_bias"] resolved, and AtomDiffusion.sample wrapped.
    class _FakeAtomDiff(nn.Module):
        def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return x

        def sample(self, x: torch.Tensor, *, diffusion_conditioning: dict[str, Any]) -> dict[str, Any]:
            sc = dg.current_parent_hoist_scope()
            return {"has_scope": sc is not None, "z_pair": sc.z_pair if sc is not None else None}

    mod_b2 = types.ModuleType("boltz.model.modules.diffusionv2")
    mod_b2.AtomDiffusion = _FakeAtomDiff  # type: ignore[attr-defined]
    old_mod = sys.modules.get("boltz.model.modules.diffusionv2")
    sys.modules["boltz.model.modules.diffusionv2"] = mod_b2
    try:
        res = boltz2_plugin.patch_boltz2()
        assert res.active is True
        ad = _FakeAtomDiff().eval()
        ttb = torch.randn(1, 4, 4, 8)
        with torch.no_grad():
            s_out = ad.sample(torch.randn(1, 4, 8), diffusion_conditioning={"token_trans_bias": ttb})
        assert s_out["has_scope"] is True and s_out["z_pair"] is ttb
    finally:
        boltz2_plugin.unpatch_boltz2()
        if old_mod is None:
            sys.modules.pop("boltz.model.modules.diffusionv2", None)
        else:
            sys.modules["boltz.model.modules.diffusionv2"] = old_mod


# ---------------------------------------------------------------------------
# P1 #10 & P1 #11: W8 strict scope whitelist, bias requires_grad, HAS_BIAS propagation
# ---------------------------------------------------------------------------

def test_p1_10_and_p1_11_w8_firewall_and_has_bias_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_PRECISION", "fast")
    for bad_scope in ("", "0", "off", "false", "bogus", "unknown"):
        monkeypatch.setenv("AFM_W8", bad_scope)
        with pytest.raises(RuntimeError, match="AFM_W8"):
            afm_ops._check_w8_precision_firewall(requires_grad=False, role=0)

    # Role mismatch rejected.
    monkeypatch.setenv("AFM_W8", "diff")
    with pytest.raises(RuntimeError, match="incompatible"):
        afm_ops._check_w8_precision_firewall(requires_grad=False, role=1)  # ESMC_QKV
    monkeypatch.setenv("AFM_W8", "esmc")
    with pytest.raises(RuntimeError, match="incompatible"):
        afm_ops._check_w8_precision_firewall(requires_grad=False, role=5)  # DIFF_QKV

    # src_bias with requires_grad=True MUST be rejected!
    monkeypatch.setenv("AFM_W8", "all")
    with pytest.raises(RuntimeError, match="requires_grad"):
        afm_ops.w8_pack_v1(torch.zeros(4, 32), src_bias=torch.zeros(4, requires_grad=True))

    # P1 #11: HAS_BIAS propagated from w8_pack_v1 -> w8_fwd_v1 and incompatible flags rejected!
    captured_flags: dict[str, int] = {}

    def _fake_pack(w, bias, fmt, flags, role, sd, arch):
        captured_flags["pack"] = int(flags)
        return torch.zeros((1024 if bias is not None else 768,), dtype=torch.uint8)

    def _fake_fwd(x, slab, out_f, in_f, fmt, flags, role, sd, arch):
        captured_flags["fwd"] = int(flags)
        return torch.zeros((*x.shape[:-1], out_f))

    fake_ext = types.SimpleNamespace(
        afm_torch_w8_pack_v1=_fake_pack,
        afm_torch_w8_fwd_v1=_fake_fwd,
        afm_torch_w8_query_v1=lambda *_a: {"slab_bytes": 768},
    )
    monkeypatch.setattr(afm_ops, "_w16_torch_ext", lambda: fake_ext)

    slab_b = afm_ops.w8_pack_v1(torch.zeros(4, 32), src_bias=torch.zeros(4), flags=3)
    assert (captured_flags["pack"] & afm_ops._W8_FLAG_HAS_BIAS) != 0
    afm_ops.w8_fwd_v1(torch.zeros(2, 32), slab_b, 4, 32)
    assert (captured_flags["fwd"] & afm_ops._W8_FLAG_HAS_BIAS) != 0

    with pytest.raises(ValueError, match="HAS_BIAS"):
        afm_ops.w8_fwd_v1(torch.zeros(2, 32), slab_b, 4, 32, flags=3)
    with pytest.raises(ValueError, match="layout mismatch"):
        afm_ops.w8_fwd_v1(torch.zeros(2, 32), slab_b, 8, 32)


# ---------------------------------------------------------------------------
# P1 #12: XLA declines extra_attn_bias and honors verify=True gate
# ---------------------------------------------------------------------------

def test_p1_12_xla_extra_bias_decline_and_verify_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_state = types.SimpleNamespace(
        desc=types.SimpleNamespace(arch=types.SimpleNamespace(fingerprint="fp")),
        extractor=lambda _m: {},
    )
    fake_mod = types.SimpleNamespace(training=False)
    monkeypatch.setattr(torch_xla_bridge, "is_torch_xla_tpu_available", lambda: True)
    ok, out, rsn = afm_convert._try_non_cuda_device_dispatch(
        fake_state, "pairformer", fake_mod,
        {"s": torch.zeros(1, 2, 4), "z": torch.zeros(1, 2, 2, 4), "extra_attn_bias": torch.zeros(1, 1, 2, 2)},
        primary_t=types.SimpleNamespace(device=types.SimpleNamespace(type="xla")),
        grad_on=False,
    )
    assert ok is False and out is None and rsn == "xla_extra_attn_bias_unsupported"

    # Verify helper reverts / rejects mismatched non-CUDA output and accepts matching output.
    import threading

    st_ver = types.SimpleNamespace(
        desc=types.SimpleNamespace(arch=types.SimpleNamespace(fingerprint="fp")),
        lock=threading.RLock(),
        verified_keys=set(),
        verify_status="pending",
        verify_mode="",
    )
    ref = torch.ones(1, 2, 4)
    bad = torch.full((1, 2, 4), -5.0)
    ok_bad, ret_bad, reason_bad, _ = afm_convert._verify_non_cuda_output(
        st_ver, "pair_only", {"z": ref}, ref, bad,
        primary_t=ref, ver_tuple=(0,), args=(), kwargs={},
    )
    assert ok_bad is False and torch.equal(ret_bad, ref) and reason_bad != "ok"
    assert len(st_ver.verified_keys) == 0

    ok_good, ret_good, reason_good, _ = afm_convert._verify_non_cuda_output(
        st_ver, "pair_only", {"z": ref}, ref, ref.clone(),
        primary_t=ref, ver_tuple=(0,), args=(), kwargs={},
    )
    assert ok_good is True and reason_good == "ok" and torch.equal(ret_good, ref)
    assert len(st_ver.verified_keys) == 1


# ---------------------------------------------------------------------------
# P1 #13 & P1 #14: Protenix final-block MSA stacking & TPU DLPack interop probe
# ---------------------------------------------------------------------------

def test_p1_13_and_p1_14_torch_xla_msa_tail_and_interop_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    # P1 #13: Block 1 omits msa_pwa/msa_trans (skip_last_m_update=True); stacking succeeds!
    desc = {"family": "msa_module", "n_blocks": 2, "C_z": 8, "C_mid": 8, "C_m": 4, "C_opm": 4, "H_tri": 2, "D_tri": 4, "H_m": 1, "D_m": 4, "skip_last_m_update": True}
    w: dict[str, torch.Tensor] = {}
    for bi in range(2):
        w[f"b{bi}.msa_opm.ln.w"] = torch.ones(4)
        w[f"b{bi}.msa_opm.a.w"] = torch.randn(4, 4)
        if bi == 0:
            w[f"b{bi}.msa_pwa.ln_m.w"] = torch.ones(4)
            w[f"b{bi}.msa_trans.ln.w"] = torch.ones(4)
    blocks, _cfg = torch_xla_bridge.translate_torch_weights_to_af3_blocks(
        w, desc, single_track=False, zeros_fn=lambda sh, _dt: torch.zeros(sh, dtype=torch.float32)
    )
    assert len(blocks) == 2
    assert set(blocks[0].keys()) == set(blocks[1].keys())
    assert set(blocks[0]["msa_pwa"].keys()) == set(blocks[1]["msa_pwa"].keys())
    assert set(blocks[0]["msa_trans"].keys()) == set(blocks[1]["msa_trans"].keys())
    assert torch.count_nonzero(blocks[1]["msa_pwa"]["ln_m_scale"]) == 0
    assert torch.count_nonzero(blocks[1]["msa_trans"]["ln_scale"]) == 0

    # P1 #14: Bare imports of torch_xla + jax without TPU interop API must return None (False)!
    monkeypatch.setattr(torch_xla_bridge, "_RUNTIME_OVERRIDE", None)
    monkeypatch.setattr(torch_xla_bridge, "_module_spec_exists", lambda name: name in ("jax", "torch_xla"))
    fake_jax = types.ModuleType("jax")
    fake_jax.default_backend = lambda: "tpu"  # type: ignore[attr-defined]
    fake_jax_dlpack = types.ModuleType("jax.dlpack")
    fake_txla = types.ModuleType("torch_xla")
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.dlpack", fake_jax_dlpack)
    monkeypatch.setitem(sys.modules, "torch_xla", fake_txla)
    assert torch_xla_bridge._probe_torch_xla_runtime() is None


# ---------------------------------------------------------------------------
# P1 #17: Metal dispatch_converted_module exists & mps_build loads cached artifact
# ---------------------------------------------------------------------------

def test_p1_17_metal_dispatch_converted_module_and_cached_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert callable(getattr(_mps_dispatch, "dispatch_converted_module", None))
    assert _mps_dispatch.dispatch_converted_module(None, "unsupported_kind", nn.Linear(4, 4), {}) is None

    # mps_build.load_metal_mps_ext(auto_build=False) refuses broad-glob fallback when sources are absent,
    # and loads a digest + ABI verified cached artifact when sources and manifest match.
    monkeypatch.setenv("AFM_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(mps_build, "metal_source_files", lambda: (_ for _ in ()).throw(FileNotFoundError("no src")))
    assert mps_build._find_cached_metal_mps_ext(str(torch.__version__)) is None

    fake_src = tmp_path / "fake_metal_src"
    fake_src.mkdir()
    src_core = fake_src / "afm_metal_core.mm"
    src_msl = fake_src / "afm_metal_kernels.metal"
    src_bridge = fake_src / "afm_torch_mps_bridge.mm"
    for p in (src_core, src_msl, src_bridge):
        p.write_text("// stub\n", encoding="utf-8")
    files_map = {"core_mm": src_core, "kernels_metal": src_msl, "bridge_mm": src_bridge}
    monkeypatch.setattr(mps_build, "metal_source_files", lambda: files_map)
    import platform as _plat

    toolchain = mps_build.probe_metal_toolchain()
    shader_mode = "metallib" if toolchain["aot_metallib_supported"] else "source"
    build_settings = {
        "compiler_path": toolchain["clangxx"] or "",
        "compiler_version": toolchain["clangxx_version"],
        "mac_version": toolchain["mac_version"],
        "sdk_version": toolchain["sdk_version"],
        "compile_flags": list(mps_build._core_compile_flags(werror=True)),
    }
    digest = mps_build._compute_build_digest(
        files_map, str(torch.__version__), shader_mode, **build_settings
    )
    cache_dir = tmp_path / "metal_mps" / f"m{mps_build.AFM_METAL_ABI_VERSION}_{digest}"
    cache_dir.mkdir(parents=True)
    fake_ext_so = cache_dir / mps_build._TORCH_EXT_NAME
    fake_core = cache_dir / mps_build._CORE_DYLIB_NAME
    fake_ext_so.write_bytes(b"fake")
    fake_core.write_bytes(b"fake")

    (cache_dir / mps_build._MANIFEST_NAME).write_text(
        json.dumps(
            {
                "abi_version": mps_build.AFM_METAL_ABI_VERSION,
                "digest": digest,
                "shader_mode": shader_mode,
                "torch_version": str(torch.__version__),
                "machine": _plat.machine(),
                "sys_platform": sys.platform,
                "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
                "os_release": _plat.release(),
                **build_settings,
            }
        ),
        encoding="utf-8",
    )
    loaded_paths: list[str] = []

    class _FakeOps:
        def load_library(self, p: str) -> None:
            loaded_paths.append(p)
            self.ariax_formers_mps = types.SimpleNamespace(api_version=lambda: 1)

    monkeypatch.setattr(torch, "ops", _FakeOps())
    found = mps_build._find_cached_metal_mps_ext(str(torch.__version__))
    assert found == fake_ext_so
    mps_build.load_metal_mps_ext(auto_build=False)
    assert loaded_paths == [str(fake_ext_so)]


# ---------------------------------------------------------------------------
# P1 #18: Mol-1 declines incompatible autocast cleanly (no BF16/FP32 crash)
# ---------------------------------------------------------------------------

def test_p1_18_mol1_declines_incompatible_bf16_autocast() -> None:
    class _PMBlock(nn.Module):
        def __init__(self, c_z: int) -> None:
            super().__init__()
            self.c_z = c_z
            self.skip_triattn = True
            self.tri_mul_out = nn.Linear(c_z, c_z)
            self.tri_mul_in = nn.Linear(c_z, c_z)

        def forward(self, s, z, pair_mask=None):
            return s, z + 0.01 * self.tri_mul_out(z)

    class _PFBlock(nn.Module):
        def __init__(self, c_z: int) -> None:
            super().__init__()
            self.c_z = c_z
            self.skip_triattn = False
            self.tri_mul_out = nn.Linear(c_z, c_z)
            self.tri_mul_in = nn.Linear(c_z, c_z)
            self.tri_att_start = nn.Linear(c_z, c_z)

        def forward(self, s, z, pair_mask=None):
            return s, z + 0.01 * self.tri_mul_out(z)

    class _Mol1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_PMBlock(448), _PFBlock(320)])
            self.adapters = nn.ModuleDict({"1": nn.Linear(448, 320), "2": nn.Linear(320, 448)})

        def forward(self, s, z, pair_mask=None):
            for i, blk in enumerate(self.layers):
                s, z = blk(s, z, pair_mask=pair_mask)
                z = self.adapters[str(i + 1)](z)
            return s, z

    reset_dispatch_stats()
    m = _Mol1().eval()
    res = mol1.convert_mol1_split_trunk(m)
    assert res.active is True
    try:
        s = torch.randn(1, 2, 8)
        z = torch.randn(1, 2, 2, 448)
        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            os_, oz_ = m(s, z)
        assert os_.shape == s.shape and oz_.shape == z.shape
        declines = get_dispatch_stats()["declines"]
        assert any("incompatible_autocast" in k for k in declines)
    finally:
        mol1.unpatch_mol1()


# ---------------------------------------------------------------------------
# P1 #19: Chai-1 eager rejects nn.Linear and incomplete checkpoints
# ---------------------------------------------------------------------------

def test_p1_19_chai1_eager_rejects_unrelated_and_incomplete_modules() -> None:
    lin = nn.Linear(8, 8)
    trunk, reason = chai1_eager.extract_chai1_eager_module(lin)
    assert trunk is None and reason == "no_pair_blocks"

    partial_sd = {"trunk.layers.0.tri_mul_proj.weight": torch.zeros(8, 8)}
    with pytest.raises(ValueError, match="incomplete_pair_block"):
        chai1_eager.build_eager_chai1_trunk_from_state_dict(partial_sd)


# ---------------------------------------------------------------------------
# P1 #20: Real Linux RF3/RFD3/RFD4 targets & trigger sync
# ---------------------------------------------------------------------------

def test_p1_20_upstream_linux_targets_and_trigger_sync() -> None:
    assert ("rf3.model.RF3", "RF3") in rf3_rfd3._TARGET_CLASSES
    assert ("rfd3.model.RFD3", "RFD3") in rf3_rfd3._TARGET_CLASSES
    assert ("rf3.model.layers.pairformer_layers", "PairformerBlock") in rf3_rfd3._TARGET_CLASSES
    assert ("rfd3.model.layers.pairformer_layers", "PairformerBlock") in rf3_rfd3._TARGET_CLASSES
    assert ("rf3.model.layers.af3_diffusion_transformer", "DiffusionTransformer") in rf3_rfd3._TARGET_CLASSES
    assert ("rfproteina.nn.local_latents_transformer", "LocalLatentsTransformer") in rfd4_proteina._TARGET_CLASSES
    assert "rfproteina.nn.local_latents_transformer" in afm_hook._STATIC_TRIGGER_NAMES
    assert "rf3.model.RF3" in ordered_trigger_map()
    assert "rfd3.model.RFD3" in ordered_trigger_map()


# ---------------------------------------------------------------------------
# P1 #21: Explicit-API opt-out honored before patching/importing on all 6 plugins
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("plugin_mod", "mod_name", "cls_name"),
    [
        (promera2, "promera2.model.model", "Promera2"),
        (rf3_rfd3, "rf3.model.RF3", "RF3"),
        (rfd4_proteina, "rfproteina.nn.local_latents_transformer", "LocalLatentsTransformer"),
        (mol1, "mol.model.modules.pairformer", "PairformerStack"),
        (bioemu2, "bioemu2.biomoa.modules.pairmixer", "PairMixerModule"),
        (chai1_eager, "chai_lab.chai1", "ModuleWrapper"),
    ],
)
def test_p1_21_explicit_api_opt_out_on_all_6_ecosystem_plugins(
    plugin_mod: Any, mod_name: str, cls_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mod = types.ModuleType(mod_name)

    class _OptOutCls(nn.Module):
        __ariax_formers_explicit_api__ = 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_fwd = _OptOutCls.forward
    setattr(fake_mod, cls_name, _OptOutCls)
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)
    try:
        res = plugin_mod.PLUGIN.patch()
        assert res.active is False and res.reason == "explicit_api"
        assert _OptOutCls.forward is orig_fwd
        assert PATCH_MANAGER.get_owner(_OptOutCls, "forward") is None
    finally:
        plugin_mod.PLUGIN.unpatch()


# ---------------------------------------------------------------------------
# P1 #24: RFD4 PairEpochBiasCache tracks gamma_z identity/eps/requires_grad
# ---------------------------------------------------------------------------

def test_p1_24_rfd4_pair_epoch_cache_gamma_eps_and_grad() -> None:
    cache = rfd4_proteina.PairEpochBiasCache(max_entries=8)
    owner = object()
    z = torch.randn(1, 3, 3, 8)
    w = torch.randn(4, 8)
    g1 = torch.ones(8)
    g2 = torch.zeros(8)

    b0_a, b1_a = cache.get_or_compute(owner, 0, z, w, gamma_z=g1, eps=1e-5)
    b0_b, b1_b = cache.get_or_compute(owner, 0, z, w, gamma_z=g2, eps=1e-5)
    assert not torch.equal(b0_a, b0_b)
    assert torch.count_nonzero(b0_b) == 0 and torch.count_nonzero(b1_b) == 0

    # Changing eps misses cleanly.
    prev_m = cache.misses
    cache.get_or_compute(owner, 0, z, w, gamma_z=g1, eps=1e-2)
    assert cache.misses == prev_m + 1

    # gamma_z requiring grad bypasses caching entirely.
    g_grad = torch.ones(8, requires_grad=True)
    prev_m2 = cache.misses
    cache.get_or_compute(owner, 0, z, w, gamma_z=g_grad, eps=1e-5)
    cache.get_or_compute(owner, 0, z, w, gamma_z=g_grad, eps=1e-5)
    assert cache.misses == prev_m2 + 2


# ---------------------------------------------------------------------------
# Post-Gate W16-G1/G2/G3 Live Catches: AtomSWA BF16 pack, scalar-gate reduce,
# and staged ESMC residency under eval()+no_grad()
# ---------------------------------------------------------------------------

def test_w16_postgate_swa_mod_w_bf16_and_scalar_gate_reduce_eligibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.torch import ops as afm_ops

    # 1. AtomSWA swa_mod.w must cast to BF16 during slab packing (W16-G1/G3 P0).
    w_f32 = torch.randn(192, 32, dtype=torch.float32)
    b_f32 = torch.randn(192, dtype=torch.float32)
    assert afm_ops._cast_pack_tensor(w_f32, "w", torch.device("cpu")).dtype == torch.bfloat16
    assert afm_ops._cast_pack_tensor(b_f32, "b", torch.device("cpu")).dtype == torch.float32

    # 2. _edge_reduce_native_eligible accepts [B,N,K], [B,N,K,1], and [B,N,K,C] gates (W16-G1/G3 P0).
    monkeypatch.setattr(afm_ops, "_same_cuda_dev", lambda *_args: True)
    src = torch.randn(2, 8, 16, dtype=torch.float32)
    idx = torch.zeros(2, 8, 4, dtype=torch.int64)
    assert afm_ops._edge_reduce_native_eligible(src, idx, None, None, None, "sum") is True
    assert afm_ops._edge_reduce_native_eligible(src, idx, None, torch.ones(2, 8, 4), None, "sum") is True
    assert afm_ops._edge_reduce_native_eligible(src, idx, None, torch.ones(2, 8, 4, 1), None, "mean") is True
    assert afm_ops._edge_reduce_native_eligible(src, idx, None, torch.ones(2, 8, 4, 16), None, "max") is True
    assert afm_ops._edge_reduce_native_eligible(src, idx, None, torch.ones(2, 8, 4, 5), None, "sum") is False


def test_w16_postgate_esmc_staged_residency_eval_no_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    """W16-G2 catch: eval() + torch.no_grad() activates AFM_ESMC_RESIDENCY=staged even if params keep requires_grad=True."""
    monkeypatch.setenv("AFM_ESMC_RESIDENCY", "staged")
    spec = types.SimpleNamespace(
        kind="hf_esmc_model",
        has_lora=False,
        n_native_layers=80,
        d_model=2560,
        n_heads=40,
        ff_hidden=6912,
        op_flags=0,
    )
    mod = nn.Linear(4, 4).eval()
    assert mod.weight.requires_grad is True
    with torch.no_grad():
        grad_active = esmc_plugin._autograd_active(torch)
        eff_req = bool(True and (grad_active or mod.training))
        assert esmc_plugin._resolve_esmc_residency_mode(
            spec, torch.device("cpu"), any_req_grad=eff_req, grad_active=grad_active
        ) == "staged"
    # Active training mode or grad-enabled call stays resident.
    mod.train()
    assert esmc_plugin._resolve_esmc_residency_mode(
        spec, torch.device("cpu"), any_req_grad=True, grad_active=True
    ) == "resident"
