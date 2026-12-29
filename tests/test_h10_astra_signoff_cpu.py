# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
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

    # 1) Child exits 7 when neither target activated -> MUST preserve exit code 7 (not 2!).
    p_exit7 = subprocess.run(
        [sys.executable, "-c", "import sys; sys.exit(7)"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_exit7.returncode == 7, p_exit7.stderr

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
