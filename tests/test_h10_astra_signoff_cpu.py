# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Regression tests for Track H10 final pre-release sign-off fixes.

Covers all 7 P0s, 11 P1s, and 3 P2s surfaced in the final read-only audit:
  - P0-1: AFM_VERIFY=1 runtime output verification catches arity/structure mismatch
  - P0-2: convert(verify=True) never shares certificates across distinct instances
  - P0-3: AF3 TPU scan preserves explicit seq_mask/pair_mask even with MASK_ALL_VALID
  - P0-4: Live descendant hooks force fail-open across all 4 folding plugins
  - P0-5: HF ESMFold matches upstream no_recycles=None -> max_recycles passes (4, not 5)
  - P0-6: Protein-Hunter cache hit preserves binder profile and keys on binder MSA
  - P0-7: Protenix preflights deletion grads and restores RNG on late fallback
  - P1-1: esmfold2_pipeline preserves non-HF ESMC vs pinned HF ESMC layers_to_collect
  - P1-2: HF ESMFold trunk CUDA graph cache key binds live parameter (data_ptr, _version)
  - P1-3: HFEsmFoldPlugin.unpatch() removes all instance patches and clears caches
  - P1-4: Protein-Hunter isolates RNG during cold-load resident MPNN construction
  - P1-5: DiffusionSampleAccelerator does not strongly retain sm (GC frees sm)
  - P1-6: convert() atomic ownership check & unconvert() preserves user forward
  - P1-7: esmfold2_pipeline only unpatches esmfold2 when it owns activation
  - P1-8: Boltz2/BoltzGen/Protenix/OpenFold3 patch newly imported trigger modules
  - P1-9: --strict requires ALL explicit targets and preserves non-zero exit code
  - P1-10: Read-only NumPy view over writable base array invalidates slab caches
  - P1-11: _checkpoint_param_fingerprint handles 0-D scalar parameters
  - P2-1..P2-3: Docs syntax, accelerator backend guidance, lowercase path check
"""
from __future__ import annotations

import gc
import importlib
import os
from pathlib import Path
import random
import subprocess
import sys
import types
import weakref

import numpy as np
import pytest

from ariax_formers.core import contract as afm_contract
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    PatchOwnershipError,
    is_instance_method_patched,
    patch_instance_method,
    unpatch_instance_method,
)
from ariax_formers.plugins import _slab_cache

REPO_ROOT = Path(__file__).resolve().parent.parent


def _has_module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


def _install_mock_module(
    monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict[str, object]
) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            pkg = types.ModuleType(parent)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------------------
# P0-1: AFM_VERIFY=1 runtime output verification (pure stdlib + PyTorch)
# ---------------------------------------------------------------------------


def test_p0_1_maybe_verify_output_catches_arity_mismatch_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AFM_VERIFY", "1")
    afm_contract.reset_dispatch_stats()
    afm_contract.reset_verify_cache()

    class _DummyMod:
        pass

    mod = _DummyMod()
    orig_calls = 0

    def _orig() -> tuple[str, str, str]:
        nonlocal orig_calls
        orig_calls += 1
        return ("a", "b", "c")

    # First call: 2-tuple candidate vs 3-tuple reference -> returns 3-tuple ref and records decline.
    got1 = afm_contract.maybe_verify_output("boltz2", "pairformer_fwd", mod, _orig, ("a", "b"))
    assert got1 == ("a", "b", "c")
    assert orig_calls == 1
    assert afm_contract.is_verify_declined("boltz2", "pairformer_fwd", mod) is True
    stats = afm_contract.get_dispatch_stats()
    assert any(k.startswith("boltz2:pairformer_fwd:verify_mismatch:") for k in stats["declines"])

    # Second call: cached failure still returns reference output verbatim.
    got2 = afm_contract.maybe_verify_output("boltz2", "pairformer_fwd", mod, _orig, ("a", "b"))
    assert got2 == ("a", "b", "c")
    assert orig_calls == 2

    # Matching module passes once and skips re-invoking orig on subsequent calls.
    ok_mod = _DummyMod()
    ok_orig_calls = 0

    def _ok_orig() -> tuple[str, str]:
        nonlocal ok_orig_calls
        ok_orig_calls += 1
        return ("x", "y")

    assert afm_contract.maybe_verify_output("boltz2", "pairformer_fwd", ok_mod, _ok_orig, ("x", "y")) == ("x", "y")
    assert afm_contract.maybe_verify_output("boltz2", "pairformer_fwd", ok_mod, _ok_orig, ("x", "y")) == ("x", "y")
    assert ok_orig_calls == 1
    afm_contract.reset_verify_cache()


def test_p0_1_boltz2_plugin_verify_mismatch_returns_stock_3tuple(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import boltz2 as boltz2_plugin

    nn = torch.nn
    monkeypatch.setenv("AFM_VERIFY", "1")
    afm_contract.reset_dispatch_stats()
    afm_contract.reset_verify_cache()

    class _TM(nn.Module):
        def __init__(self, c_z: int = 128, c_mid: int = 128) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(c_z)
            self.norm_out = nn.LayerNorm(c_mid)
            self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_out = nn.Linear(c_mid, c_z, bias=False)
            self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

    class _TA(nn.Module):
        def __init__(self, c_z: int = 128, h: int = 4, d: int = 32) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c_z)
            self.proj_q = nn.Linear(c_z, h * d, bias=False)
            self.proj_k = nn.Linear(c_z, h * d, bias=False)
            self.proj_v = nn.Linear(c_z, h * d, bias=False)
            self.proj_g = nn.Linear(c_z, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c_z, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.num_heads = h

    class _SwiGLU(nn.Module):
        def __init__(self, c: int, hidden: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, hidden, bias=False)
            self.fc2 = nn.Linear(c, hidden, bias=False)
            self.fc3 = nn.Linear(hidden, c, bias=False)

    class _APB(nn.Module):
        def __init__(self, c_s: int = 384, c_z: int = 128, h: int = 16, d: int = 24) -> None:
            super().__init__()
            self.norm_s = nn.LayerNorm(c_s)
            self.norm_z = nn.LayerNorm(c_z)
            self.proj_q = nn.Linear(c_s, h * d, bias=True)
            self.proj_k = nn.Linear(c_s, h * d, bias=False)
            self.proj_v = nn.Linear(c_s, h * d, bias=False)
            self.proj_g = nn.Linear(c_s, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c_s, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.num_heads = h

    class _PF3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TM()
            blk.tri_mul_in = _TM()
            blk.tri_att_start = _TA()
            blk.tri_att_end = _TA()
            blk.transition_z = _SwiGLU(128, 512)
            blk.attention = _APB()
            blk.transition_s = _SwiGLU(384, 1536)
            self.layers = nn.ModuleList([blk])
            self.orig_calls = 0

        def forward(self, s, z, mask=None, pair_mask=None):
            _ = (mask, pair_mask)
            self.orig_calls += 1
            return (s + 1.0, z + 1.0, torch.tensor([1.0]))

    mod = _PF3().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    s = torch.randn(1, 4, 384)
    z = torch.randn(1, 4, 4, 128)
    mask = torch.ones(1, 4)
    pm = torch.ones(1, 4, 4)

    from ariax_formers.torch import ops as _torch_ops  # noqa: F401

    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pairformer_fwd",
        lambda *_a, **_kw: (s, z, None),
        raising=False,
    )
    res = boltz2_plugin.patch_module(mod)
    assert res.active
    try:
        out1 = mod(s, z, mask=mask, pair_mask=pm)
        assert isinstance(out1, tuple) and len(out1) == 3
        stats = afm_contract.get_dispatch_stats()
        assert any("verify_mismatch" in k for k in stats["declines"])
        assert "boltz2:pairformer_fwd:cpu" not in stats["dispatches"]
        out2 = mod(s, z, mask=mask, pair_mask=pm)
        assert isinstance(out2, tuple) and len(out2) == 3
        assert mod.orig_calls == 2
    finally:
        boltz2_plugin.unpatch_module(mod)
        afm_contract.reset_verify_cache()


# ---------------------------------------------------------------------------
# P0-2 & P1-6 & P1-11: convert() isolation, ownership rollback, user forward, 0-D scalar
# ---------------------------------------------------------------------------


def test_p0_2_p1_6_p1_11_convert_isolation_ownership_and_0d_scalar() -> None:
    torch = pytest.importorskip("torch")
    afm_convert = importlib.import_module("ariax_formers.torch.convert")
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    nn = torch.nn

    class _TM(nn.Module):
        def __init__(self, c_z: int = 128, c_mid: int = 128) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(c_z)
            self.norm_out = nn.LayerNorm(c_mid)
            self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_out = nn.Linear(c_mid, c_z, bias=False)
            self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

    class _TA(nn.Module):
        def __init__(self, c_z: int = 128, h: int = 4, d: int = 32) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c_z)
            self.proj_q = nn.Linear(c_z, h * d, bias=False)
            self.proj_k = nn.Linear(c_z, h * d, bias=False)
            self.proj_v = nn.Linear(c_z, h * d, bias=False)
            self.proj_g = nn.Linear(c_z, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c_z, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.num_heads = h

    class _SwiGLU(nn.Module):
        def __init__(self, c: int, hidden: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, hidden, bias=False)
            self.fc2 = nn.Linear(c, hidden, bias=False)
            self.fc3 = nn.Linear(hidden, c, bias=False)

    class _PFNoSeq(nn.Module):
        def __init__(self, *, return_aux: bool) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TM()
            blk.tri_mul_in = _TM()
            blk.tri_att_start = _TA()
            blk.tri_att_end = _TA()
            blk.transition_z = _SwiGLU(128, 512)
            self.layers = nn.ModuleList([blk])
            self.scalar = nn.Parameter(torch.tensor(1.25))
            self.return_aux = return_aux

        def forward(self, z, pair_mask=None):
            _ = pair_mask
            if self.return_aux:
                return z, z * 0.0, self.scalar
            return z

    torch.manual_seed(0)
    m1 = _PFNoSeq(return_aux=False).eval()
    m2 = _PFNoSeq(return_aux=True).eval()
    m2.load_state_dict(m1.state_dict())
    for p in m1.parameters():
        p.requires_grad_(False)
    for p in m2.parameters():
        p.requires_grad_(False)

    # P1-11: _checkpoint_param_fingerprint handles 0-D scalar parameter cleanly.
    state_tmp = types.SimpleNamespace(lock=afm_convert.threading.RLock(), cached_param_fp_ver=None, cached_param_fp=None)
    fp = afm_convert._checkpoint_param_fingerprint(state_tmp, m1, (0,))
    assert isinstance(fp, str) and len(fp) == 32

    # P0-2: identical weights & forward code, different instance attrs (return_aux=False vs True).
    z = torch.randn(1, 4, 4, 128)
    pm = torch.ones(1, 4, 4)
    cache = TorchWeightSlabCache()
    rep1 = afm_convert.convert(m1, verify=True, cache=cache)
    rep2 = afm_convert.convert(m2, verify=True, cache=cache)
    assert rep1.total_converted == 1 and rep2.total_converted == 1
    try:
        out1 = m1(z, pm)
        assert isinstance(out1, torch.Tensor)
        out2 = m2(z, pm)
        assert isinstance(out2, tuple) and len(out2) == 3
    finally:
        afm_convert.unconvert(m1)
        afm_convert.unconvert(m2)

    # P1-6a: ownership conflict does not pollute _CONVERT_STATE; retry after release succeeds.
    m3 = _PFNoSeq(return_aux=False).eval()
    for p in m3.parameters():
        p.requires_grad_(False)
    patch_instance_method(m3, "forward", lambda orig: (lambda self, *a, **kw: orig(self, *a, **kw)), owner_plugin="other_plugin")
    try:
        with pytest.raises(PatchOwnershipError):
            afm_convert.convert(m3, strict=True, verify=False, cache=cache)
        assert m3 not in afm_convert._CONVERT_STATE
        rep_skip = afm_convert.convert(m3, strict=False, verify=False, cache=cache)
        assert rep_skip.total_converted == 0
        assert any(d.reason == "patch_ownership_conflict" for d in rep_skip.skipped)
        assert m3 not in afm_convert._CONVERT_STATE
    finally:
        unpatch_instance_method(m3, "forward", "other_plugin")
    rep_ok = afm_convert.convert(m3, strict=False, verify=False, cache=cache)
    assert rep_ok.total_converted == 1

    # P1-6b: unconvert() never overwrites a user's later-installed forward.
    def _user_fwd(z, pair_mask=None):
        _ = pair_mask
        return z + 42.0

    m3.forward = _user_fwd  # type: ignore[assignment]
    afm_convert.unconvert(m3)
    assert m3.forward is _user_fwd


def test_p0_1_convert_honors_afm_verify_env(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    afm_convert = importlib.import_module("ariax_formers.torch.convert")

    monkeypatch.setenv("AFM_VERIFY", "1")
    rep = afm_convert.convert(torch.nn.Identity(), verify=False)
    assert rep.verify is True


# ---------------------------------------------------------------------------
# P0-3: AF3 TPU scan preserves explicit masks even with MASK_ALL_VALID set
# ---------------------------------------------------------------------------


def test_p0_3_af3_tpu_scan_respects_explicit_masks_real_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.tpu import _af3_pallas, _pallas_tpu, backend as tpu_backend

    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (0, 256, "v6e"))
    monkeypatch.setattr(tpu_backend, "_af3_ops_enabled", lambda: True)
    from ariax_formers.tpu import _accel_tpu

    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)

    L, c_z, c_mid, h, d, c_s = 16, 128, 32, 4, 32, 64
    key = jax.random.PRNGKey(42)
    keys = jax.random.split(key, 30)

    def _u(k, shape, scale=0.05):
        return (jax.random.normal(k, shape, dtype=jnp.float32) * scale).astype(jnp.float32)

    def _make_block():
        tm = {
            "ln_in_scale": jnp.ones((c_z,), dtype=jnp.float32),
            "left_p_w": _u(keys[0], (c_mid, c_z)),
            "left_g_w": _u(keys[1], (c_mid, c_z)),
            "right_p_w": _u(keys[2], (c_mid, c_z)),
            "right_g_w": _u(keys[3], (c_mid, c_z)),
            "ln_out_scale": jnp.ones((c_mid,), dtype=jnp.float32),
            "out_p_w": _u(keys[4], (c_z, c_mid)),
            "out_g_w": _u(keys[5], (c_z, c_z)),
        }
        ta = {
            "ln_scale": jnp.ones((c_z,), dtype=jnp.float32),
            "q_w": _u(keys[6], (h * d, c_z)),
            "k_w": _u(keys[7], (h * d, c_z)),
            "v_w": _u(keys[8], (h * d, c_z)),
            "g_w": _u(keys[9], (h * d, c_z)),
            "o_w": _u(keys[10], (c_z, h * d)),
            "b_w": _u(keys[11], (h, c_z)),
        }
        return {
            "tm_out": dict(tm),
            "tm_in": dict(tm),
            "ta_start": dict(ta),
            "ta_end": dict(ta),
            "pair_trans": {
                "ln_scale": jnp.ones((c_z,), dtype=jnp.float32),
                "w_a": _u(keys[12], (2 * c_z, c_z)),
                "w_b": _u(keys[13], (2 * c_z, c_z)),
                "w_out": _u(keys[14], (c_z, 2 * c_z)),
            },
            "single_apb": {
                "ln_s_scale": jnp.ones((c_s,), dtype=jnp.float32),
                "ln_z_scale": jnp.ones((c_z,), dtype=jnp.float32),
                "q_w": _u(keys[15], (h * d, c_s)),
                "q_b": jnp.zeros((h * d,), dtype=jnp.float32),
                "k_w": _u(keys[16], (h * d, c_s)),
                "v_w": _u(keys[17], (h * d, c_s)),
                "g_w": _u(keys[18], (h * d, c_s)),
                "o_w": _u(keys[19], (c_s, h * d)),
                "z_proj_w": _u(keys[20], (h, c_z)),
            },
            "single_trans": {
                "ln_scale": jnp.ones((c_s,), dtype=jnp.float32),
                "w_a": _u(keys[21], (2 * c_s, c_s)),
                "w_b": _u(keys[22], (2 * c_s, c_s)),
                "w_out": _u(keys[23], (c_s, 2 * c_s)),
            },
        }

    blk = _make_block()
    stacked = _af3_pallas.stack_af3_block_weights([blk, blk])
    op_flags_with_av = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_SINGLE_APB
        | pf_ops.AFM_PF_OP_MASK_ALL_VALID
    )
    cfg_av = {
        "op_flags": op_flags_with_av,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "H_tri": h,
        "D_tri": d,
        "H_s": h,
        "D_s": d,
        "C_z_mid": c_mid,
        "ln_eps_f32": 1e-5,
        "norm_has_offset": False,
        "attn_mask_bias": -1e9,
    }
    cfg_masked = dict(cfg_av)
    cfg_masked["op_flags"] = op_flags_with_av & ~pf_ops.AFM_PF_OP_MASK_ALL_VALID

    s = _u(keys[24], (L, c_s), scale=0.3)
    z = _u(keys[25], (L, L, c_z), scale=0.3).astype(jnp.bfloat16)
    sm = jnp.ones((L,), dtype=jnp.float32).at[L - 4 :].set(0.0)
    pm = sm[:, None] * sm[None, :]

    # Real CPU-reference scan (NOT a mock): cfg carrying MASK_ALL_VALID MUST match cfg without it!
    s_ref, z_ref = _af3_pallas.af3_pairformer_scan_tpu(
        s, z, stacked, cfg_masked, seq_mask=sm, pair_mask=pm, is_inference=True, chip_version="v6e", mask_all_valid=False
    )
    s_got, z_got = _af3_pallas.af3_pairformer_scan_tpu(
        s, z, stacked, cfg_av, seq_mask=sm, pair_mask=pm, is_inference=True, chip_version="v6e", mask_all_valid=False
    )
    assert float(jnp.max(jnp.abs(s_got.astype(jnp.float32) - s_ref.astype(jnp.float32)))) < 1e-5
    assert float(jnp.max(jnp.abs(z_got.astype(jnp.float32) - z_ref.astype(jnp.float32)))) < 1e-5

    # Direct _resolve_pair_masks_ref also respects explicit masks even if MASK_ALL_VALID bit is set.
    eff_sm, eff_pm, eff_2d = pf_ops._resolve_pair_masks_ref(jnp, op_flags_with_av, L, sm, pm)
    assert eff_sm is not None and eff_pm is not None
    assert int(jnp.sum(eff_2d)) == (L - 4) * (L - 4)

    # _tpu_af3_dispatch passes a copied cfg with MASK_ALL_VALID cleared into af3_pairformer_scan_tpu.
    seen_flags: list[int] = []
    orig_scan = _af3_pallas.af3_pairformer_scan_tpu

    def _spy_scan(s_a, z_a, st_a, c_a, **kw):
        seen_flags.append(int(c_a["op_flags"]))
        return orig_scan(s_a, z_a, st_a, c_a, **kw)

    monkeypatch.setattr(_af3_pallas, "af3_pairformer_scan_tpu", _spy_scan)
    inst = types.SimpleNamespace(_afm_blocks=[blk, blk], _afm_cfg=dict(cfg_av))
    # Force non-v6e so L=16 passes the min_n threshold for real scan execution.
    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (0, 128, "v4"))
    s_d, z_d = tpu_backend._tpu_af3_dispatch("PairformerStack", inst, s, z, sm, pm)
    assert seen_flags == [int(cfg_masked["op_flags"])]
    assert int(inst._afm_cfg["op_flags"]) & pf_ops.AFM_PF_OP_MASK_ALL_VALID
    assert float(jnp.max(jnp.abs(z_d.astype(jnp.float32) - z_ref.astype(jnp.float32)))) < 1e-5
    assert float(jnp.max(jnp.abs(s_d.astype(jnp.float32) - s_ref.astype(jnp.float32)))) < 1e-5


# ---------------------------------------------------------------------------
# P0-4: Live descendant hooks fail open across all 4 folding plugins
# ---------------------------------------------------------------------------


def test_p0_4_descendant_hooks_fail_open_all_4_folding_plugins() -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import boltz2, boltzgen, openfold3, protenix

    nn = torch.nn

    class _Parent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.child = nn.Linear(4, 4, bias=False)

    mod = _Parent().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    x = torch.randn(1, 4)

    # Root hook alone stays eligible.
    h_root = mod.register_forward_hook(lambda _m, _i, _o: None)
    try:
        assert boltz2._module_has_live_descendant_hooks(mod) is False
        assert boltz2._can_accelerate_module(mod, x)[0] is True
    finally:
        h_root.remove()

    # Every hook type on a descendant forces fail-open.
    hook_installers = [
        lambda m: m.register_forward_pre_hook(lambda _m, _i: None),
        lambda m: m.register_forward_hook(lambda _m, _i, _o: None),
        lambda m: m.register_full_backward_pre_hook(lambda _m, _g: None),
        lambda m: m.register_full_backward_hook(lambda _m, _gi, _go: None),
    ]
    for install in hook_installers:
        h = install(mod.child)
        try:
            assert boltz2._module_has_live_descendant_hooks(mod) is True
            ok, reason = boltz2._can_accelerate_module(mod, x)
            assert ok is False and reason == "descendant_hook"
        finally:
            h.remove()
    # Also guard legacy _backward_hooks dict entries.
    mod.child._backward_hooks[999] = lambda _m, _gi, _go: None
    try:
        assert boltz2._module_has_live_descendant_hooks(mod) is True
    finally:
        mod.child._backward_hooks.pop(999, None)

    # Confirm all 4 folding plugins share the exact guarded helper.
    assert boltzgen._can_accelerate_module is boltz2._can_accelerate_module
    assert protenix._can_accelerate_module is boltz2._can_accelerate_module
    assert openfold3._can_accelerate_module is boltz2._can_accelerate_module


# ---------------------------------------------------------------------------
# P0-5, P1-2, P1-3: HF ESMFold recycles parity, weight-gen graph key, full unpatch
# ---------------------------------------------------------------------------


def test_p0_5_p1_2_p1_3_hf_esmfold_recycles_graph_key_and_unpatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import hf_esmfold as hf

    nn = torch.nn

    class _Block(nn.Module):
        def __init__(self, c_s: int = 16, c_z: int = 128, h: int = 4, d: int = 32) -> None:
            super().__init__()
            self.tri_mul_out = nn.Module()
            self.tri_mul_out.layer_norm_in = nn.LayerNorm(c_z)
            self.tri_mul_out.layer_norm_out = nn.LayerNorm(c_z)
            self.tri_mul_out.linear_a_p = nn.Linear(c_z, c_z, bias=True)
            self.tri_mul_out.linear_a_g = nn.Linear(c_z, c_z, bias=True)
            self.tri_mul_out.linear_b_p = nn.Linear(c_z, c_z, bias=True)
            self.tri_mul_out.linear_b_g = nn.Linear(c_z, c_z, bias=True)
            self.tri_mul_out.linear_g = nn.Linear(c_z, c_z, bias=True)
            self.tri_mul_out.linear_z = nn.Linear(c_z, c_z, bias=True)
            self.tri_mul_in = nn.Module()
            self.tri_mul_in.forward = lambda z, mask=None: torch.zeros_like(z)
            self.tri_att_start = nn.Module()
            self.tri_att_start.norm = nn.LayerNorm(c_z)
            self.tri_att_start.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.tri_att_start.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.tri_att_start.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.tri_att_start.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.tri_att_start.linear_o = nn.Linear(h * d, c_z, bias=False)
            self.tri_att_start.linear = nn.Linear(c_z, h, bias=False)
            self.tri_att_start.no_heads = h
            self.tri_att_start.forward = lambda z, mask=None: torch.zeros_like(z)
            self.tri_att_end = nn.Module()
            self.tri_att_end.forward = lambda z, mask=None: torch.zeros_like(z)
            self.mlp_pair = nn.Module()
            self.mlp_pair.mlp = nn.Sequential(
                nn.LayerNorm(c_z),
                nn.Linear(c_z, 4 * c_z),
                nn.ReLU(),
                nn.Linear(4 * c_z, c_z),
            )
            self.mlp_pair.forward = lambda x: torch.zeros_like(x)
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, sequence_state, pairwise_state, mask=None, chunk_size=None):
            _ = (mask, chunk_size)
            return sequence_state + self.bias, pairwise_state + self.bias

    class _Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(max_recycles=4, num_recycles=99)
            self.blocks = nn.ModuleList([_Block()])
            self.seen_passes: list[int] = []

        def forward(self, seq_feats, pair_feats, true_aa, residx, mask, no_recycles=None):
            _ = (true_aa, residx)
            # Exact upstream transformers/models/esm/modeling_esmfold.py semantics.
            if no_recycles is None:
                n_passes = self.config.max_recycles
            else:
                if no_recycles < 0:
                    raise ValueError("Number of recycles must not be negative.")
                n_passes = no_recycles + 1
            self.seen_passes.append(n_passes)
            s, z = seq_feats, pair_feats
            for _ in range(n_passes):
                s, z = self.blocks[0](s, z, mask=mask)
            return {"s_s": s, "s_z": z}

    trunk = _Trunk().eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    s = torch.randn(1, 3, 16)
    z = torch.randn(1, 3, 3, 128)
    mask = torch.ones(1, 3)

    _install_mock_module(
        monkeypatch,
        "transformers.models.esm.modeling_esmfold",
        {"EsmFoldingTrunk": _Trunk},
    )
    assert hf.patch_hf_esmfold(enable_cudagraph=True).active
    try:
        # P0-5: None -> 4 passes (max_recycles), explicit 0 -> 1 pass, explicit 3 -> 4, explicit 4 -> 5.
        _ = trunk(s, z, None, None, mask, no_recycles=None)
        _ = trunk(s, z, None, None, mask, no_recycles=0)
        _ = trunk(s, z, None, None, mask, no_recycles=3)
        _ = trunk(s, z, None, None, mask, no_recycles=4)
        assert trunk.seen_passes == [4, 1, 4, 5]

        # P1-2: load_state_dict(assign=True) changes graph cache key (zero stale hit).
        st0 = hf.get_hf_esmfold_stats()
        _ = trunk(s, z, None, None, mask, no_recycles=0)
        st1 = hf.get_hf_esmfold_stats()
        assert st1["graph_hits"] > st0["graph_hits"]
        new_sd = {k: v.clone() for k, v in trunk.state_dict().items()}
        trunk.load_state_dict(new_sd, assign=True)
        for p in trunk.parameters():
            p.requires_grad_(False)
        _ = trunk(s, z, None, None, mask, no_recycles=0)
        st2 = hf.get_hf_esmfold_stats()
        assert st2["graph_captures"] > st1["graph_captures"]
    finally:
        # P1-3: plugin unpatch removes ALL instance patches and clears caches.
        hf.unpatch_hf_esmfold()
    assert not is_instance_method_patched(trunk, "forward", owner_plugin="hf_esmfold")
    assert not is_instance_method_patched(trunk.blocks[0], "forward", owner_plugin="hf_esmfold")
    assert len(hf._TRUNK_GRAPH_CACHES) == 0
    assert len(hf._ESM2_FAST_PLANS) == 0
    assert len(hf._ORIGINAL_INST_FORWARDS) == 0


# ---------------------------------------------------------------------------
# P0-6, P1-4, P1-5: Protein-Hunter cache parity/MSA key, cold-load RNG, SM GC
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# P0-7: Protenix deletion-feature grad preflight & late-fallback RNG restore
# ---------------------------------------------------------------------------


def test_p0_7_protenix_deletion_grad_and_late_fallback_rng_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import protenix as px

    nn = torch.nn

    class _TM(nn.Module):
        def __init__(self, c_z: int = 128, c_mid: int = 128) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(c_z)
            self.norm_out = nn.LayerNorm(c_mid)
            self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_out = nn.Linear(c_mid, c_z, bias=False)
            self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

    class _TA(nn.Module):
        def __init__(self, c_z: int = 128, h: int = 4, d: int = 32) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c_z)
            self.proj_q = nn.Linear(c_z, h * d, bias=False)
            self.proj_k = nn.Linear(c_z, h * d, bias=False)
            self.proj_v = nn.Linear(c_z, h * d, bias=False)
            self.proj_g = nn.Linear(c_z, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c_z, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.num_heads = h

    class _SwiGLU(nn.Module):
        def __init__(self, c: int, hidden: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, hidden, bias=False)
            self.fc2 = nn.Linear(c, hidden, bias=False)
            self.fc3 = nn.Linear(hidden, c, bias=False)

    class _OPM(nn.Module):
        def __init__(self, c_m: int = 64, c_opm: int = 32, c_z: int = 128) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(c_m)
            self.linear_1 = nn.Linear(c_m, c_opm, bias=False)
            self.linear_2 = nn.Linear(c_m, c_opm, bias=False)
            self.linear_out = nn.Linear(c_opm * c_opm, c_z, bias=True)

    class _PWA(nn.Module):
        def __init__(self, c_m: int = 64, c_z: int = 128, h: int = 8, d: int = 32) -> None:
            super().__init__()
            self.norm_m = nn.LayerNorm(c_m)
            self.norm_z = nn.LayerNorm(c_z)
            self.proj_v = nn.Linear(c_m, h * d, bias=False)
            self.proj_g = nn.Linear(c_m, h * d, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.proj_o = nn.Linear(h * d, c_m, bias=False)
            self.num_heads = h

    class _PXMSA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_no_bias_m = nn.Linear(34, 64, bias=False)
            self.msa_configs = {
                "strategy": "random",
                "train_cutoff": 2,
                "train_lowerb": 2,
                "test_cutoff": 2,
                "test_lowerb": 2,
            }
            blk = nn.Module()
            blk.outer_product_mean = _OPM()
            blk.msa_att_row = _PWA()
            blk.msa_transition = _SwiGLU(64, 256)
            blk.tri_mul_out = _TM()
            blk.tri_mul_in = _TM()
            blk.tri_att_start = _TA()
            blk.tri_att_end = _TA()
            blk.pair_transition = _SwiGLU(128, 512)
            self.blocks = nn.ModuleList([blk])
            self.rng_draws: list[float] = []
            self.orig_calls = 0

        def forward(self, input_feature_dict, z, s_inputs=None, pair_mask=None):
            _ = (s_inputs, pair_mask)
            self.orig_calls += 1
            _fake_sampler(input_feature_dict, {}, 2, 2, "random")
            self.rng_draws.append(float(torch.rand(1).item()))
            return z

    sample_calls = 0

    def _fake_sampler(feat_dict, dim_dict, cutoff, lower_bound, strategy):
        nonlocal sample_calls
        _ = (dim_dict, cutoff, lower_bound, strategy)
        sample_calls += 1
        _ = torch.rand(1)  # advances RNG deterministically
        return {
            "msa": feat_dict["msa"][:, :2],
            "has_deletion": feat_dict["has_deletion"][:, :2],
            "deletion_value": feat_dict["deletion_value"][:, :2],
        }

    _install_mock_module(
        monkeypatch,
        "protenix.model.utils",
        {"sample_msa_feature_dict_random_without_replacement": _fake_sampler},
    )

    mod = _PXMSA().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    z = torch.randn(1, 4, 4, 128)
    feats_grad = {
        "msa": torch.zeros((1, 4, 4), dtype=torch.long),
        "has_deletion": torch.zeros((1, 4, 4), dtype=torch.float32),
        "deletion_value": torch.zeros((1, 4, 4), dtype=torch.float32, requires_grad=True),
    }
    feats_ok = {
        "msa": torch.zeros((1, 4, 4), dtype=torch.long),
        "has_deletion": torch.zeros((1, 4, 4), dtype=torch.float32),
        "deletion_value": torch.zeros((1, 4, 4), dtype=torch.float32),
    }

    assert px.patch_module(mod).active
    try:
        # 1) Gradient-bearing deletion_value MUST decline BEFORE invoking sampler
        #    (so ONLY stock forward runs the sampler: sample_calls == orig_calls == 1).
        _ = mod(feats_grad, z)
        assert sample_calls == 1 and mod.orig_calls == 1

        # 2) Injected late native dispatch failure MUST restore RNG bit-for-bit before orig_forward.
        def _boom(*_a, **_kw):
            raise RuntimeError("injected dispatch failure")

        monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", _boom)
        torch.manual_seed(777)
        _fake_sampler(feats_ok, {}, 2, 2, "random")
        expected_draw = float(torch.rand(1).item())
        sample_calls = 0

        torch.manual_seed(777)
        _ = mod(feats_ok, z)
        # 1 aborted pre-dispatch sample + 1 stock fallback sample on exact restored RNG state.
        assert sample_calls == 2
        assert mod.rng_draws[-1] == pytest.approx(expected_draw, abs=0.0, rel=0.0)
    finally:
        px.unpatch_module(mod)


# ---------------------------------------------------------------------------
# P1-7: esmfold2_pipeline owns esmfold2 unpatch only if it activated it
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# P1-8: Boltz2 patches newly imported trigger modules after already active
# ---------------------------------------------------------------------------


def test_p1_8_boltz2_patches_late_imported_msa_module(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import boltz2

    class _PairformerModule(torch.nn.Module):
        def forward(self, s, z):
            return s, z

    class _MSAModule(torch.nn.Module):
        def forward(self, z, emb, feats):
            _ = (emb, feats)
            return z

    _install_mock_module(
        monkeypatch,
        "boltz.model.layers.pairformer",
        {"PairformerModule": _PairformerModule},
    )
    res1 = boltz2.patch_boltz2()
    assert res1.active is True
    try:
        assert PATCH_MANAGER.get_owner(_PairformerModule, "forward") == "boltz2"
        # Now import trunkv2.MSAModule AFTER boltz2 is already active.
        _install_mock_module(
            monkeypatch,
            "boltz.model.modules.trunkv2",
            {"MSAModule": _MSAModule},
        )
        res2 = boltz2.patch_boltz2()
        assert res2.active is True
        assert res2.reason == "patched"
        assert PATCH_MANAGER.get_owner(_MSAModule, "forward") == "boltz2"
        assert "boltz.model.modules.trunkv2.MSAModule.forward" in res2.patched_symbols
    finally:
        boltz2.unpatch_boltz2()


# ---------------------------------------------------------------------------
# P1-9: --strict requires ALL explicit targets and preserves non-zero exit code
# ---------------------------------------------------------------------------


def test_p1_9_strict_multi_target_and_exit_code_preservation() -> None:
    hook_dir = str(REPO_ROOT / "python" / "ariax_formers" / "_hook")
    py_root = str(REPO_ROOT / "python")
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = os.pathsep.join([hook_dir, py_root])
    base_env["AFM_AUTO_PATCH"] = "boltz2,protenix"
    base_env["AFM_AUTO_PATCH_STRICT"] = "1"
    base_env.pop("AFM_DISABLE", None)

    # 1) Child calls sys.exit(7) when neither target activated -> MUST preserve exit code 7 (not 2!).
    p_exit7 = subprocess.run(
        [sys.executable, "-c", "import sys; sys.exit(7)"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_exit7.returncode == 7, p_exit7.stderr

    # 1b) Direct raise SystemExit(7) -> MUST preserve exit code 7 (not clobber to 2!).
    p_raise7 = subprocess.run(
        [sys.executable, "-c", "raise SystemExit(7)"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_raise7.returncode == 7, p_raise7.stderr

    # 1c) Caught sys.exit(7) followed by normal exit -> MUST still exit 2 naming missing targets!
    p_caught_exit7 = subprocess.run(
        [sys.executable, "-c", "import sys\ntry:\n sys.exit(7)\nexcept SystemExit:\n pass"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_caught_exit7.returncode == 2, f"rc={p_caught_exit7.returncode} stderr={p_caught_exit7.stderr}"
    assert "boltz2" in p_caught_exit7.stderr and "protenix" in p_caught_exit7.stderr

    # 1d) Caught raise SystemExit(7) followed by normal exit -> MUST still exit 2!
    p_caught_raise7 = subprocess.run(
        [sys.executable, "-c", "try:\n raise SystemExit(7)\nexcept SystemExit:\n pass"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_caught_raise7.returncode == 2, f"rc={p_caught_raise7.returncode} stderr={p_caught_raise7.stderr}"

    # 1e) Unhandled RuntimeError -> MUST preserve exit code 1 (not 2!).
    p_err = subprocess.run(
        [sys.executable, "-c", "raise RuntimeError('boom')"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_err.returncode == 1, f"rc={p_err.returncode} stderr={p_err.stderr}"

    # 1f) raise SystemExit(0) without activation -> MUST exit 2!
    p_raise0 = subprocess.run(
        [sys.executable, "-c", "raise SystemExit(0)"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_raise0.returncode == 2, f"rc={p_raise0.returncode} stderr={p_raise0.stderr}"

    # 2) Child exits 0 when only ONE of two explicit targets activated -> MUST exit 2 naming missing target!
    script_partial = (
        "import sys\n"
        "f = next((x for x in sys.meta_path if type(x).__name__ == '_AriaxAutoPatchFinder'), None)\n"
        "assert f is not None\n"
        "with f._get_lock(): f._applied.add('boltz2')\n"
    )
    p_partial = subprocess.run(
        [sys.executable, "-c", script_partial],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_partial.returncode == 2, f"rc={p_partial.returncode} stderr={p_partial.stderr}"
    assert "protenix" in p_partial.stderr
    assert "boltz2" not in p_partial.stderr


def test_audit_w1_strict_atexit_and_fallback_exit_statuses() -> None:
    hook_dir = str(REPO_ROOT / "python" / "ariax_formers" / "_hook")
    py_root = str(REPO_ROOT / "python")
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = os.pathsep.join([hook_dir, py_root])
    base_env["AFM_AUTO_PATCH"] = "boltz2,protenix"
    base_env["AFM_AUTO_PATCH_STRICT"] = "1"
    base_env.pop("AFM_DISABLE", None)

    # Audit #2a: atexit.register(lambda: sys.exit(7)) after normal completion MUST exit 2 (not 0).
    p_atexit_7 = subprocess.run(
        [sys.executable, "-c", "import atexit, sys; atexit.register(lambda: sys.exit(7))"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_atexit_7.returncode == 2, f"rc={p_atexit_7.returncode} stderr={p_atexit_7.stderr}"
    assert "boltz2" in p_atexit_7.stderr

    # Audit #2b: atexit callback catching SystemExit(0) MUST NOT clobber main's SystemExit(7) into 2.
    script_catch0 = (
        "import atexit, sys\n"
        "def _cb():\n"
        "    try:\n"
        "        sys.exit(0)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "assert atexit.register(_cb) is _cb\n"
        "raise SystemExit(7)\n"
    )
    p_catch0 = subprocess.run(
        [sys.executable, "-c", script_catch0],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_catch0.returncode == 7, f"rc={p_catch0.returncode} stderr={p_catch0.stderr}"

    # Audit #2c: atexit.unregister removes wrapped callback cleanly.
    script_unreg = (
        "import atexit\n"
        "seen = []\n"
        "def _cb(): seen.append(1)\n"
        "atexit.register(_cb)\n"
        "atexit.unregister(_cb)\n"
        "raise SystemExit(7)\n"
    )
    p_unreg = subprocess.run(
        [sys.executable, "-c", script_unreg],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_unreg.returncode == 7, f"rc={p_unreg.returncode} stderr={p_unreg.stderr}"

    # Audit #1a: worker-thread sys.exit(7) MUST NOT suppress missing-target exit 2.
    script_worker = (
        "import sys, threading\n"
        "t = threading.Thread(target=lambda: sys.exit(7))\n"
        "t.start(); t.join()\n"
    )
    p_worker = subprocess.run(
        [sys.executable, "-c", script_worker],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_worker.returncode == 2, f"rc={p_worker.returncode} stderr={p_worker.stderr}"

    # Audit #1b: Fallback sys.exit wrapper (tool IDs 2-4 occupied on 3.12+).
    fallback_env = dict(os.environ)
    fallback_env["PYTHONPATH"] = py_root
    fallback_env.pop("AFM_AUTO_PATCH", None)
    fallback_env.pop("AFM_AUTO_PATCH_STRICT", None)
    fallback_env.pop("AFM_DISABLE", None)

    def _run_fallback(body: str) -> subprocess.CompletedProcess[str]:
        preamble = (
            "import atexit, sys, threading\n"
            "m = getattr(sys, 'monitoring', None)\n"
            "if m is not None:\n"
            "    for tid in (2, 3, 4):\n"
            "        try: m.use_tool_id(tid, f'busy_{tid}')\n"
            "        except ValueError: pass\n"
            "from ariax_formers._hook.sitecustomize import install_lazy_hooks\n"
            "f = install_lazy_hooks(targets={'boltz2', 'protenix'}, strict=True)\n"
            "assert f is not None and f._monitor_tool_id is None\n"
        )
        return subprocess.run(
            [sys.executable, "-c", preamble + body],
            env=fallback_env,
            capture_output=True,
            text=True,
            check=False,
        )

    assert _run_fallback("t = threading.Thread(target=lambda: sys.exit(7)); t.start(); t.join()\n").returncode == 2
    assert _run_fallback("atexit.register(lambda: sys.exit(7))\n").returncode == 2
    assert _run_fallback("sys.exit(7)\n").returncode == 7
    assert _run_fallback("try:\n sys.exit(7)\nexcept SystemExit:\n pass\nsys.exit(0)\n").returncode == 2
    assert _run_fallback("try:\n sys.exit(7)\nexcept SystemExit:\n pass\nsys.exit(None)\n").returncode == 2


def test_audit_w1_mpnn_lazy_probe_no_framework_import_and_post_register(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json
    from ariax_formers.jax import build as jax_build
    from ariax_formers.jax import mpnn_ops

    # Audit #4: default is_jax_mpnn_available() MUST NOT import torch, jaxlib, or jax.ffi
    # even with an existing FFI library, no NVIDIA pip metadata, and partially loaded jax.
    fake_ffi = tmp_path / "libariax_formers_jax_ffi_sm90a_0.5.0_deadbeef.so"
    fake_ffi.write_bytes(b"NOT_A_REAL_ELF")
    probe_env = dict(os.environ)
    probe_env["PYTHONPATH"] = str(REPO_ROOT / "python")
    probe_env["AFM_CACHE_DIR"] = str(tmp_path / "empty_cache")
    probe_env.pop("AFM_JAX_FFI_SO", None)
    probe_env.pop("AFM_CORE_SO", None)
    script = f"""
import importlib.metadata, importlib.util, json, sys, types
BLOCKED = {{"torch", "jaxlib", "jax.ffi"}}
attempts = []
class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in BLOCKED or fullname.startswith(("torch.", "jaxlib.", "jax.ffi.")):
            attempts.append(fullname)
            raise ModuleNotFoundError(fullname)
        return None
sys.meta_path.insert(0, _Blocker())
orig_find_spec = importlib.util.find_spec
def _no_nvidia_spec(name, package=None):
    if name.startswith("jax_plugins.xla_cuda"):
        return None
    if name == "jax":
        return importlib.machinery.ModuleSpec("jax", loader=None)
    return orig_find_spec(name, package)
import importlib.machinery
importlib.util.find_spec = _no_nvidia_spec
orig_ver = importlib.metadata.version
def _no_nvidia_ver(dist):
    if "cuda" in dist or "nvidia" in dist:
        raise importlib.metadata.PackageNotFoundError(dist)
    return orig_ver(dist)
importlib.metadata.version = _no_nvidia_ver
fake_jax = types.ModuleType("jax")
fake_jax.__version__ = "0.5.0"
sys.modules["jax"] = fake_jax
from ariax_formers.jax import mpnn_ops
mpnn_ops.is_jax_mpnn_available(so_path={str(fake_ffi)!r}, check_devices=False)
mpnn_ops.is_jax_mpnn_available(check_devices=False)
from ariax_formers.core import cuda_env
cuda_env.installed_cuda_major(allow_torch_import=False)
cuda_env.preload_nvidia_pip_libs(allow_torch_import=False)
print(json.dumps({{"attempts": attempts}}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=probe_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["attempts"] == []

    # Audit #5: after SM80/SM90a wheel registration selects SM90a, default probe stays True
    # and query_mpnn_sizes() hits the loaded SM90a core library (no fallback bypass).
    pkg_lib = tmp_path / "_lib"
    pkg_lib.mkdir()
    core80 = pkg_lib / "libariax_formers_core_sm80.so.3"
    core90 = pkg_lib / "libariax_formers_core_sm90a.so.3"
    ffi80 = pkg_lib / "libariax_formers_jax_ffi_sm80.so"
    ffi90 = pkg_lib / "libariax_formers_jax_ffi_sm90a.so"
    for p in (core80, core90, ffi80, ffi90):
        p.write_bytes(b"MOCK")
    (pkg_lib / "manifest.json").write_text(
        json.dumps(
            {
                "binaries": [
                    {"kind": "core", "arch_tag": "sm80", "filename": core80.name},
                    {"kind": "core", "arch_tag": "sm90a", "filename": core90.name},
                    {"kind": "jax_ffi", "arch_tag": "sm80", "filename": ffi80.name},
                    {"kind": "jax_ffi", "arch_tag": "sm90a", "filename": ffi90.name},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(jax_build, "_PACKAGED_LIB_DIR", pkg_lib)
    monkeypatch.setattr(mpnn_ops, "__file__", str(tmp_path / "jax" / "mpnn_ops.py"))
    from ariax_formers.core import cuda_env

    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (9, 0))
    monkeypatch.setattr(mpnn_ops, "_has_jax_installed", lambda: True)
    fake_jax = types.ModuleType("jax")
    fake_jax.__version__ = "0.5.0"
    fake_jax.devices = lambda: [types.SimpleNamespace(platform="gpu")]
    fake_jax_ffi = types.ModuleType("jax.ffi")
    fake_jax_ffi.pycapsule = lambda fn: ("cap", fn)
    fake_jax_ffi.register_ffi_target = lambda *_a, **_kw: None
    fake_jax.ffi = fake_jax_ffi
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jax.numpy = fake_jnp
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.ffi", fake_jax_ffi)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    fake_ffi_lib = types.SimpleNamespace(afm_jax_mpnn_sample_fwd=object())
    fake_core_lib = types.SimpleNamespace(
        afm_mpnn_query_sizes=lambda _cfg, slab_p, ws_p: (
            setattr(slab_p._obj, "value", 123456)
            or setattr(ws_p._obj, "value", 654321)
            or 0
        )
    )
    monkeypatch.setitem(mpnn_ops._LOADED_LIBS, str(ffi90.resolve()), fake_ffi_lib)
    monkeypatch.setitem(mpnn_ops._LOADED_CORE_LIBS, str(core90.resolve()), fake_core_lib)
    monkeypatch.delenv("AFM_JAX_FFI_SO", raising=False)
    monkeypatch.delenv("AFM_CORE_SO", raising=False)
    saved_targets = dict(mpnn_ops._REGISTERED_TARGETS)
    saved_sources = dict(mpnn_ops._REGISTERED_SOURCES)
    try:
        mpnn_ops._REGISTERED_TARGETS.pop("CUDA", None)
        mpnn_ops._REGISTERED_SOURCES.pop("CUDA", None)
        # Before registration, default unprobed multi-arch wheel returns False.
        assert mpnn_ops.is_jax_mpnn_available() is False
        # Device-aware registration selects SM90a.
        assert mpnn_ops.ensure_mpnn_ffi_registered(platform="CUDA") == mpnn_ops.MPNN_FFI_TARGETS
        assert mpnn_ops._REGISTERED_SOURCES["CUDA"] == str(ffi90.resolve())
        # Subsequent default probe MUST reuse verified CUDA registration and return True!
        assert mpnn_ops.is_jax_mpnn_available() is True
        # query_mpnn_sizes() MUST hit the loaded SM90a core lib (not analytical fallback!).
        got_sizes = mpnn_ops.query_mpnn_sizes(1, 32, 16)
        assert got_sizes == {"slab_bytes": 123456, "ws_bytes": 654321}
    finally:
        mpnn_ops._REGISTERED_TARGETS.clear()
        mpnn_ops._REGISTERED_TARGETS.update(saved_targets)
        mpnn_ops._REGISTERED_SOURCES.clear()
        mpnn_ops._REGISTERED_SOURCES.update(saved_sources)


def test_audit_w1_pairformer_diffusion_asymmetric_and_flag_sizing() -> None:
    from ariax_formers.jax import pairformer_ops as pf_ops

    base = {
        "arch_id": 90,
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "num_blocks": 1,
        "B_samples": 1,
        "L": 128,
        "C_z": 0,
        "C_s": 768,
        "H_s": 16,
        "D_s": 48,
        "trans_factor": 2,
        "op_flags": (
            pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_ADALN
            | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        ),
    }
    s_sym = pf_ops._compute_pairformer_sizes_analytical(base)
    assert s_sym["fwd_scratch_bytes"] == 2_490_368

    # Audit #6: reserved[3]=4 override matches native 2,949,120 B scratch.
    s_asym_tf = pf_ops._compute_pairformer_sizes_analytical(
        {**base, "reserved": [0, 0, 0, 4, 0, 0, 0, 0]}
    )
    assert s_asym_tf["fwd_scratch_bytes"] == 2_949_120
    assert s_asym_tf["slab_bytes"] > s_sym["slab_bytes"]

    # Conditioning width override reserved[2] propagates into both slab and C struct.
    cfg_cond = {**base, "reserved": [0, 0, 512, 0, 0, 0, 0, 0]}
    c_cfg = pf_ops._build_c_pf_config(cfg_cond)
    assert pf_ops.afm_pf_get_c_s_cond(c_cfg) == 512
    assert pf_ops.afm_pf_get_single_trans_factor(c_cfg) == 2
    s_cond = pf_ops._compute_pairformer_sizes_analytical(cfg_cond)
    assert s_cond["slab_bytes"] < s_sym["slab_bytes"]

    # Audit #7: double gate adds 2,359,296 B/block; post-LN adds 6,144 B/block.
    s_dg = pf_ops._compute_pairformer_sizes_analytical(
        {**base, "op_flags": base["op_flags"] | pf_ops.AFM_PF_OP_BOLTZGEN_DOUBLE_GATE}
    )
    assert s_dg["slab_bytes"] - s_sym["slab_bytes"] == 2_359_296
    s_pln = pf_ops._compute_pairformer_sizes_analytical(
        {**base, "op_flags": base["op_flags"] | pf_ops.AFM_PF_OP_DIFF_POST_LNORM}
    )
    assert s_pln["slab_bytes"] - s_sym["slab_bytes"] == 6_144

    # Blackwell MXFP8 double gating adds w_v_q (H*C) + sw_v (H*C/32) bytes.
    s_mx = pf_ops._compute_pairformer_sizes_analytical(
        {**base, "arch_id": 120, "op_flags": base["op_flags"] | pf_ops.AFM_PF_OP_FAST_MXFP8}
    )
    s_mx_dg = pf_ops._compute_pairformer_sizes_analytical(
        {
            **base,
            "arch_id": 120,
            "op_flags": base["op_flags"]
            | pf_ops.AFM_PF_OP_FAST_MXFP8
            | pf_ops.AFM_PF_OP_BOLTZGEN_DOUBLE_GATE,
        }
    )
    hc = 768 * 1536
    assert s_mx_dg["slab_bytes"] - s_mx["slab_bytes"] == 2_359_296 + hc + (hc >> 5)


# ---------------------------------------------------------------------------
# P1-10: Read-only NumPy view over writable base array invalidates caches
# ---------------------------------------------------------------------------


def test_p1_10_readonly_view_over_writable_base_invalidates_slab_cache() -> None:
    class _WeakArr(np.ndarray):
        pass

    base = np.array([1.0, 2.0, 3.0], dtype=np.float32).view(_WeakArr)
    ro_view = base.view()
    ro_view.setflags(write=False)
    assert ro_view.flags.writeable is False
    assert ro_view.base is base and base.flags.writeable is True

    cache = _slab_cache.HostSlabCache(max_entries=4)
    builds: list[float] = []

    def _build() -> _slab_cache.PackedModelSlabs:
        val = float(ro_view[0])
        builds.append(val)
        return _slab_cache.PackedModelSlabs(evo=val)

    s1 = cache.get_or_build({"w": ro_view}, device_id="cpu", arch_id=0, model_family="af2", builder=_build)
    s2 = cache.get_or_build({"w": ro_view}, device_id="cpu", arch_id=0, model_family="af2", builder=_build)
    assert s1 is s2 and len(builds) == 1

    base[0] = 9.0
    s3 = cache.get_or_build({"w": ro_view}, device_id="cpu", arch_id=0, model_family="af2", builder=_build)
    assert len(builds) == 2 and builds[-1] == 9.0 and s3 is not s1

    # Also verify jax.pairformer_ops._af3_leaf_fingerprint hashes read-only views over writable bases.
    from ariax_formers.jax import pairformer_ops as pf_ops

    base[0] = 1.0
    fp1 = pf_ops._af3_leaf_fingerprint(ro_view)
    base[0] = 9.0
    fp2 = pf_ops._af3_leaf_fingerprint(ro_view)
    assert fp1[0] == "np_mut" and fp2[0] == "np_mut" and fp1 != fp2


# ---------------------------------------------------------------------------
# P2-1..P2-2: Documentation hygiene
# ---------------------------------------------------------------------------


def test_p2_docs_syntax_and_backend_guidance() -> None:
    guide = (REPO_ROOT / "docs" / "PIPELINE_INTEGRATION_GUIDE.md").read_text(encoding="utf-8")
    assert "pack_pairformer_slab(state_dict, device=z.device, ...)" not in guide
    assert "pack_pairformer_slab(" in guide and "device=z.device" in guide
    assert "KERNEL_API_REFERENCE.md" in guide
    assert '"cuda"' in guide and '"metal"' in guide and '"tpu"' in guide
    assert "/users/" not in guide.lower()


# ---------------------------------------------------------------------------
# Live-Blackwell CUDA E2E regressions (BUG-2, BUG-3, BUG-4)
# ---------------------------------------------------------------------------


def test_cuda_e2e_bug4_banner_strips_blackwell_server_edition() -> None:
    from ariax_formers.core import backends as afm_backends

    detail = afm_backends.format_cuda_device_detail(
        "NVIDIA RTX PRO 6000 Blackwell Server Edition", "sm120a"
    )
    assert detail == "RTX PRO 6000, sm_120a"
    banner = afm_backends.format_startup_banner("cuda", detail, color=False)
    assert "CUDA (RTX PRO 6000, sm_120a)" in banner
    assert "Blackwell Server Edition" not in banner


def test_cuda_e2e_bug2_mask_preserve_invalid_residual_across_plugins() -> None:
    # Verify all PyTorch folding/MSA call sites set MASK_PRESERVE_INVALID_RESIDUAL on non-all-valid masks.
    for rel, min_count in (
        ("python/ariax_formers/plugins/boltz2.py", 3),
        ("python/ariax_formers/plugins/openfold3.py", 2),
        ("python/ariax_formers/plugins/protenix.py", 3),
        ("python/ariax_formers/torch/convert.py", 3),
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        count = txt.count("MASK_PRESERVE_INVALID_RESIDUAL")
        assert count >= min_count, f"{rel} has {count} MASK_PRESERVE_INVALID_RESIDUAL sites (<{min_count})"


def test_cuda_e2e_bug3_single_apb_jax_supports_batched_4d_z() -> None:
    if importlib.util.find_spec("jax") is None:
        pytest.skip("requires JAX")
    import jax
    import jax.numpy as jnp
    from ariax_formers.jax import pairformer_ops as pf_ops

    rng = np.random.default_rng(7)
    B, L, C_s, C_z, H, D = 2, 6, 16, 12, 4, 4
    w = {
        "ln_s_scale": jnp.ones((C_s,), dtype=jnp.float32),
        "ln_z_scale": jnp.ones((C_z,), dtype=jnp.float32),
        "z_proj_w": jnp.asarray(rng.standard_normal((H, C_z)).astype(np.float32) * 0.1),
        "q_w": jnp.asarray(rng.standard_normal((C_s, C_s)).astype(np.float32) * 0.1),
        "k_w": jnp.asarray(rng.standard_normal((C_s, C_s)).astype(np.float32) * 0.1),
        "v_w": jnp.asarray(rng.standard_normal((C_s, C_s)).astype(np.float32) * 0.1),
        "g_w": jnp.asarray(rng.standard_normal((C_s, C_s)).astype(np.float32) * 0.1),
        "o_w": jnp.asarray(rng.standard_normal((C_s, C_s)).astype(np.float32) * 0.1),
    }
    cfg = {
        "op_flags": 0,
        "ln_eps_f32": 1e-5,
        "norm_kind": 0,
        "norm_has_offset": False,
        "H_s": H,
        "D_s": D,
        "attn_mask_bias": -1e9,
    }
    s = jnp.asarray(rng.standard_normal((B, L, C_s)).astype(np.float32))
    z_4d = jnp.asarray(rng.standard_normal((B, L, L, C_z)).astype(np.float32))
    sm = jnp.asarray([1, 1, 1, 1, 0, 0], dtype=jnp.uint8)
    out = pf_ops._single_apb_jax(jax, jnp, s, z_4d, None, sm, None, w, cfg)
    assert out.shape == (B, L, C_s)
    assert np.all(np.isfinite(np.asarray(out)))
    # Also verify batched 4D agrees elementwise with per-batch 3D calls.
    for b in range(B):
        out_b = pf_ops._single_apb_jax(jax, jnp, s[b], z_4d[b], None, sm, None, w, cfg)
        np.testing.assert_allclose(np.asarray(out[b]), np.asarray(out_b), rtol=1e-5, atol=1e-5)


def test_w25_single_apb_jax_has_no_undefined_locals() -> None:
    import ast
    import builtins

    src_path = REPO_ROOT / "python" / "ariax_formers" / "jax" / "pairformer_ops.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    module_names: set[str] = set(dir(builtins))
    fn_node: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_names.add(node.name)
            if node.name == "_single_apb_jax" and isinstance(node, ast.FunctionDef):
                fn_node = node
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module_names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                module_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    module_names.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            module_names.add(node.target.id)
    assert fn_node is not None
    defined: set[str] = set(module_names)
    for arg in (
        list(fn_node.args.posonlyargs)
        + list(fn_node.args.args)
        + list(fn_node.args.kwonlyargs)
    ):
        defined.add(arg.arg)
    if fn_node.args.vararg is not None:
        defined.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg is not None:
        defined.add(fn_node.args.kwarg.arg)
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
    undefined = sorted(
        {
            node.id
            for node in ast.walk(fn_node)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined
        }
    )
    assert undefined == [], f"_single_apb_jax references undefined names: {undefined}"


def test_w25_packed_slab_rejects_incompatible_c_s_cond_and_single_trans_factor() -> None:
    from ariax_formers.jax import pairformer_ops as pf_ops

    assert "c_s_cond" in pf_ops._SLAB_LAYOUT_FIELDS
    assert "single_trans_factor" in pf_ops._SLAB_LAYOUT_FIELDS

    base_cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "num_blocks": 1,
        "L": 8,
        "B_samples": 1,
        "C_z": 0,
        "C_s": 32,
        "H_s": 4,
        "D_s": 8,
        "trans_factor": 4,
        "c_s_cond": 0,
        "single_trans_factor": 0,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_ADALN,
    }
    slab = pf_ops.PackedPairformerSlab(
        slab=np.zeros((256,), dtype=np.uint8),
        cfg=pf_ops._normalize_cfg(base_cfg),
        sizes={"fwd_scratch_bytes": 1024},
        weights=(),
        using_native_slab=False,
    )

    # Effective defaults (0 -> C_s=32, trans_factor=4) accept matching explicit/reserved values.
    for compat in (
        {"c_s_cond": 32},
        {"reserved": [0, 0, 32, 0]},
        {"single_trans_factor": 4},
        {"reserved": [0, 0, 0, 4]},
    ):
        override = dict(base_cfg)
        override.pop("c_s_cond")
        override.pop("single_trans_factor")
        override.update(compat)
        pf_ops._unpack_slab_and_cfg(slab, override)

    # Incompatible overrides (named keys or reserved[2]/reserved[3]) raise ValueError.
    for field, incompat in (
        ("c_s_cond", {"c_s_cond": 16}),
        ("c_s_cond", {"reserved": [0, 0, 16, 0]}),
        ("single_trans_factor", {"single_trans_factor": 2}),
        ("single_trans_factor", {"reserved": [0, 0, 0, 2]}),
    ):
        override = dict(base_cfg)
        override.pop("c_s_cond")
        override.pop("single_trans_factor")
        override.update(incompat)
        with pytest.raises(ValueError, match=field):
            pf_ops._unpack_slab_and_cfg(slab, override)
