# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Unit tests for Wave 6B Cloud TPU v6e bug fixes and evidence-backed shape gates.

Uses lightweight fake ``jax`` / ``haiku`` stubs when JAX is not installed so
every gate in ``_accel_tpu.py``, ``_tpu_tuning.py``, and ``backend.py`` is
verified deterministically on CPU-only dev environments as well as JAX hosts.
"""
from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest

TPU_ENV_KEYS = (
    "AFM_TPU_TRIATTN_FUSED_V2_MIN_N",
    "TC2_TPU_TRIATTN_FUSED_V2_MIN_N",
    "BC2_TPU_TRIATTN_FUSED_V2_MIN_N",
    "AFM_TPU_TRIATTN_FUSED_V2_C64",
    "TC2_TPU_TRIATTN_FUSED_V2_C64",
    "BC2_TPU_TRIATTN_FUSED_V2_C64",
    "AFM_TPU_TRIMUL_MOSAIC_C64",
    "TC2_TPU_TRIMUL_MOSAIC_C64",
    "BC2_TPU_TRIMUL_MOSAIC_C64",
    "AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FB",
    "AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FWD",
    "AFM_TPU_PAIR_TRANS_RELU_MASK",
    "TC2_TPU_PAIR_TRANS_RELU_MASK",
    "BC2_TPU_PAIR_TRANS_RELU_MASK",
    "AFM_TPU_PAIR_TRANS_RELU_MASK_ALLOW_FB",
    "AFM_TPU_TRIMUL_RESIDENT_ALIGN",
)


class _FakeArray:
    """Minimal stand-in for ``jax.Array`` carrying shape and dtype metadata."""

    def __init__(self, shape: tuple[int, ...], dtype: Any = "bf16") -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype

    def swapaxes(self, a: int, b: int) -> "_FakeArray":
        dims = list(self.shape)
        dims[a], dims[b] = dims[b], dims[a]
        return _FakeArray(tuple(dims), self.dtype)

    def reshape(self, shape: tuple[int, ...]) -> "_FakeArray":
        return _FakeArray(tuple(shape), self.dtype)


def _load_accel_tpu_with_stubs(monkeypatch: pytest.MonkeyPatch):
    """Import ``_accel_tpu`` cleanly, injecting minimal ``jax``/``haiku`` stubs if absent."""
    for key in TPU_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    if "jax" not in sys.modules:
        try:
            import jax  # noqa: F401
        except ModuleNotFoundError:
            fake_jax = types.ModuleType("jax")
            fake_jax.Array = _FakeArray
            fake_jax.default_backend = lambda: "tpu"
            fake_jax.devices = lambda: []
            fake_jax.core = SimpleNamespace(Tracer=type("_Tracer", (), {}))
            fake_jax.nn = SimpleNamespace(relu=lambda x: x, sigmoid=lambda x: x)

            fake_jnp = types.ModuleType("jax.numpy")
            fake_jnp.bfloat16 = "bf16"
            fake_jnp.float16 = "fp16"
            fake_jnp.float32 = "fp32"
            fake_jnp.bool_ = "bool"
            fake_jnp.dtype = lambda x: x
            fake_jnp.issubdtype = lambda a, b: a == b
            fake_jnp.where = lambda c, x, y: x if c else y
            fake_jnp.reciprocal = lambda x: x
            fake_jnp.einsum = lambda *a, **kw: _FakeArray((1, 1), "fp32")
            fake_jnp.dot = lambda *a, **kw: _FakeArray((1, 1), "bf16")
            fake_jnp.ones = lambda s, dtype="fp32": _FakeArray(tuple(s), dtype)
            fake_jnp.zeros = lambda s, dtype="fp32": _FakeArray(tuple(s), dtype)
            fake_jax.numpy = fake_jnp

            monkeypatch.setitem(sys.modules, "jax", fake_jax)
            monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    import contextlib

    fake_hk = types.ModuleType("haiku")
    fake_hk.running_init = lambda: False
    fake_hk.get_parameter = lambda name, shape, dtype=None, init=None: _FakeArray(
        tuple(shape), dtype or "bf16"
    )
    fake_hk.initializers = SimpleNamespace(Constant=lambda v: v)
    fake_hk.experimental = SimpleNamespace(
        name_scope=lambda *a, **kw: contextlib.nullcontext(),
        force_name=lambda n: n,
        current_name=lambda: "",
    )
    monkeypatch.setitem(sys.modules, "haiku", fake_hk)

    # Clear cached stubbed modules if _pallas_tpu failed to import earlier.
    fake_pallas = types.ModuleType("ariax_formers.tpu._pallas_tpu")
    fake_pallas._is_tpu = lambda: True
    fake_pallas._device_identity = lambda: "v6e"
    fake_pallas._core_version_from_env = lambda env: "v1.5"
    fake_pallas._active_mode_override = lambda: None
    fake_pallas._triattn_fused_v2_c64_enabled = lambda: False
    fake_pallas._get_tpu_hw = lambda: (128 * 1024 * 1024, 256, "v6e")
    fake_pallas._get_tpu_num_cores = lambda chip=None: 1
    fake_pallas._classify_drop_scale = lambda ds, n, c: "none"
    fake_pallas.can_use_triattn_fused_v2 = lambda *a, **kw: True
    fake_pallas.select_triattn_fused_v2_c64_plan = lambda *a, **kw: {"eligible": True}
    fake_pallas.pallas_triattn_fused_v2 = lambda *a, **kw: "called_v2"
    fake_pallas.pallas_triattn_fused_v2_c64 = lambda *a, **kw: "called_c64"
    import ariax_formers.tpu as tpu_pkg

    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_tpu", fake_pallas)
    monkeypatch.setattr(tpu_pkg, "_pallas_tpu", fake_pallas, raising=False)

    fake_pallas_ops = types.ModuleType("ariax_formers.tpu._pallas_tpu_ops")
    fake_pallas_ops._normalize_bias_chip_kind = lambda ck: (
        "v6e"
        if "v6" in str(ck).lower()
        else ("v5p" if "v5p" in str(ck).lower() else ("v5e" if "v5e" in str(ck).lower() else str(ck).lower()))
    )
    fake_pallas_ops.pallas_opm_epilogue_bf16 = lambda *a, **kw: ("pallas_opm", a, kw)
    fake_pallas_ops._opm_chunked_factorized_fallback = lambda *a, **kw: ("fallback_opm", a, kw)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_tpu_ops", fake_pallas_ops)
    monkeypatch.setattr(tpu_pkg, "_pallas_tpu_ops", fake_pallas_ops, raising=False)

    fake_compat = types.ModuleType("ariax_formers.tpu._af2_compat")
    fake_compat.accel = SimpleNamespace(fast_kernels_enabled=lambda: True)
    fake_compat.load_prng = lambda: SimpleNamespace(
        should_skip_dropout=lambda rate, gc, use_dropout: True
    )

    def _boom_load_modules():
        raise ImportError(
            "Haiku Triangle/Transition module construction requires 'alphafold' or 'colabdesign' to be installed."
        )

    fake_compat.load_modules = _boom_load_modules
    fake_compat.load_common_modules = lambda: SimpleNamespace(
        get_initializer_scale=lambda *a, **kw: None
    )
    fake_compat.load_utils = lambda: SimpleNamespace(final_init=lambda gc: "zeros")
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._af2_compat", fake_compat)
    monkeypatch.setattr(tpu_pkg, "_af2_compat", fake_compat, raising=False)

    # Load a fresh _accel_tpu bound to our stubs and restore prior module/package state
    # on teardown so subsequent tests (e.g. test_tpu_backend.py) never see stale stubs.
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._accel_tpu", None)
    del sys.modules["ariax_formers.tpu._accel_tpu"]
    monkeypatch.setattr(tpu_pkg, "_accel_tpu", None, raising=False)
    accel_tpu = importlib.import_module("ariax_formers.tpu._accel_tpu")
    monkeypatch.setattr(accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(accel_tpu, "is_tpu_v5p", lambda: False)
    monkeypatch.setattr(accel_tpu, "_resolve_chip_kind", lambda: "v6e")
    return accel_tpu, fake_pallas, fake_pallas_ops


def _make_arr(shape: tuple[int, ...], dtype: str = "bf16") -> Any:
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None and getattr(jax_mod, "Array", None) is _FakeArray:
        return _FakeArray(shape, dtype=dtype)
    try:
        import jax.numpy as jnp

        dt = {"bf16": jnp.bfloat16, "fp32": jnp.float32, "bool": jnp.bool_}[dtype]
        return jnp.zeros(shape, dtype=dt)
    except (ModuleNotFoundError, AttributeError):
        return _FakeArray(shape, dtype=dtype)


def _policy(accel_tpu: Any, **overrides: Any) -> Any:
    pol = accel_tpu.TpuRuntimePolicy(
        tri_attn_impl="auto",
        tri_attn_block_size=None,
        tri_attn_bchunk_block_b=None,
        tri_attn_small_threshold=None,
        ln_impl="pallas",
        ln_fast_variance="centered",
        role="grad",
        chip_version="v6e",
        triattn_fused_v2_min_n=192,
    )
    return pol._replace(**overrides) if overrides else pol


# ---------------------------------------------------------------------------
# Bug 1: _pair_dropout(None, ...) must NOT import alphafold/colabdesign
# ---------------------------------------------------------------------------


def test_pair_dropout_none_skips_load_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    accel_tpu, _, _ = _load_accel_tpu_with_stubs(monkeypatch)
    # _af2_compat.load_modules raises ImportError in our stub; x=None MUST return None first.
    cfg = SimpleNamespace(orientation="per_row", shared_dropout=True, dropout_rate=0.25)
    assert accel_tpu._pair_dropout(None, cfg, None, False) is None
    assert accel_tpu._pair_dropout(None, cfg, None, True) is None


# ---------------------------------------------------------------------------
# Bug 2: C=64 TriAttn flag routing must NOT be inverted
# ---------------------------------------------------------------------------


def test_triattn_c64_flag_routing_not_inverted(monkeypatch: pytest.MonkeyPatch) -> None:
    accel_tpu, fake_pallas, _ = _load_accel_tpu_with_stubs(monkeypatch)
    mod = SimpleNamespace(
        config=SimpleNamespace(num_head=4, orientation="per_row", gating=True, get=lambda k, d=None: 64),
        global_config={"fast_kernels": True, "attention_backend": "auto"},
    )
    x_ln = _make_arr((256, 256, 64), "bf16")
    bias = _make_arr((4, 256, 256), "bf16")
    mask = _make_arr((256, 256), "bool")

    # Policy OFF -> must NOT route to pallas_triattn_fused_v2_c64 even if live env helper is True.
    fake_pallas._triattn_fused_v2_c64_enabled = lambda: True
    with accel_tpu.tpu_runtime_policy_context(_policy(accel_tpu, tpu_triattn_fused_v2_c64=False)):
        out_off = accel_tpu.tpu_triattn_fused_forward(
            mod, x_ln, bias, mask, x_res=x_ln, drop_scale=None
        )
        out_off_direct = accel_tpu.tpu_triattn_fused_forward(
            mod, x_ln, bias, mask, x_res=None, drop_scale=None
        )
    assert out_off == "called_v2"
    assert out_off_direct is None

    # Policy ON with unset env (live env helper False) -> MUST route to pallas_triattn_fused_v2_c64.
    fake_pallas._triattn_fused_v2_c64_enabled = lambda: False
    with accel_tpu.tpu_runtime_policy_context(_policy(accel_tpu, tpu_triattn_fused_v2_c64=True)):
        out_on = accel_tpu.tpu_triattn_fused_forward(
            mod, x_ln, bias, mask, x_res=x_ln, drop_scale=None
        )
        out_on_direct = accel_tpu.tpu_triattn_fused_forward(
            mod, x_ln, bias, mask, x_res=None, drop_scale=None
        )
    assert out_on == "called_c64"
    assert out_on_direct == "called_c64"

    # Explicit policy kwarg overrides live env even without context manager.
    pol_explicit = _policy(accel_tpu, tpu_triattn_fused_v2_c64=True)
    out_kw = accel_tpu.tpu_triattn_fused_forward(
        mod, x_ln, bias, mask, x_res=None, drop_scale=None, policy=pol_explicit
    )
    assert out_kw == "called_c64"


# ---------------------------------------------------------------------------
# Bug 3a: TriAttn Pallas Mosaic gated to L >= 192 on v6e (overridable)
# ---------------------------------------------------------------------------


def test_triattn_v6e_min_n_192_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    accel_tpu, _, _ = _load_accel_tpu_with_stubs(monkeypatch)
    from ariax_formers.tpu import _tpu_tuning, backend as tpu_backend

    assert accel_tpu._triattn_fused_v2_min_n(env={}, chip_version="v6e") == 192
    assert accel_tpu._triattn_fused_v2_min_n(env={}, chip_version="v5p") == 128
    assert accel_tpu._triattn_fused_v2_min_n(env={}, chip_version="v5e") == 256
    assert accel_tpu._triattn_fused_v2_min_n(env={"AFM_TPU_TRIATTN_FUSED_V2_MIN_N": "128"}, chip_version="v6e") == 128

    mod = SimpleNamespace(
        config=SimpleNamespace(num_head=4, orientation="per_row", gating=True, get=lambda k, d=None: 128),
        global_config={"fast_kernels": True, "attention_backend": "auto"},
    )
    pol = _policy(accel_tpu, triattn_fused_v2_min_n=192)
    assert accel_tpu._can_fuse_triattn(mod, _make_arr((128, 128, 128)), pol) is False
    assert accel_tpu._can_fuse_triattn(mod, _make_arr((192, 192, 128)), pol) is True
    assert accel_tpu._can_fuse_triattn(mod, _make_arr((256, 256, 128)), pol) is True
    # Explicit override to 128 re-enables L=128.
    pol_ovr = _policy(accel_tpu, triattn_fused_v2_min_n=128)
    assert accel_tpu._can_fuse_triattn(mod, _make_arr((128, 128, 128)), pol_ovr) is True

    # _tpu_tuning routes v6e val L=128 to stock even with pallas LN, preserving L=192 pallas -> None.
    assert _tpu_tuning.recommended_tpu_attention_route(chip_kind="v6e", role="val", seq_len=128, ln_mode="pallas") == "stock"
    assert _tpu_tuning.recommended_tpu_attention_route(chip_kind="v6e", role="val", seq_len=192, ln_mode="pallas") is None
    assert _tpu_tuning.recommended_tpu_attention_route(chip_kind="v6e", role="val", seq_len=256, ln_mode="pallas") == "stock"

    # backend.describe_hardware() reports truthful v6e default min_n=192.
    hw = tpu_backend.TpuAf2Backend().describe_hardware(env={"TPU_ACCELERATOR_TYPE": "v6e-1", "AFM_BACKEND": "cpu"})
    assert hw["vmem_policy"]["triattn_fused_v2_min_n"] == 192
    assert hw["capabilities"]["v6e_fused_v2_min_n_128"] is False
    assert hw["capabilities"]["v6e_fused_v2_min_n_192"] is True
    assert hw["vmem_policy"]["opm_mosaic_max_n_msa_fb"] == 8
    assert hw["vmem_policy"]["opm_mosaic_max_n_msa_fwd"] == 16
    assert hw["vmem_policy"]["trimul_resident_align"] == 32
    assert hw["vmem_policy"]["pair_transition_relu_mask_allow_fb"] is False


# ---------------------------------------------------------------------------
# Bug 3b: OPM Pallas epilogue N_msa gate (<=8 F+B, <=16 fwd-only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_msa", "exp_fb", "exp_fwd"),
    [
        (2, True, True),
        (8, True, True),
        (16, False, True),
        (128, False, False),
    ],
)
def test_opm_epilogue_n_msa_gates(
    monkeypatch: pytest.MonkeyPatch, n_msa: int, exp_fb: bool, exp_fwd: bool
) -> None:
    accel_tpu, _, _ = _load_accel_tpu_with_stubs(monkeypatch)
    act = _make_arr((n_msa, 256, 64), "bf16")
    mask = _make_arr((n_msa, 256), "bf16")
    gc_fb = {"fast_kernels": True, "is_training": True}
    gc_fwd = {"fast_kernels": True, "is_training": False}

    with accel_tpu.tpu_runtime_policy_context(_policy(accel_tpu, role="grad")):
        assert accel_tpu.can_use_pallas_opm_epilogue(gc_fb, act, mask, 32, 128) is exp_fb
        assert accel_tpu.can_use_pallas_opm_epilogue(gc_fwd, act, mask, 32, 128) is exp_fwd

    with accel_tpu.tpu_runtime_policy_context(_policy(accel_tpu, role="val")):
        assert accel_tpu.can_use_pallas_opm_epilogue(gc_fb, act, mask, 32, 128) is exp_fwd

    # Direct epilogue entrypoint falls back for S=16 on F+B, uses Pallas for S=16 fwd-only.
    left = _make_arr((n_msa, 256, 32), "bf16")
    w_out = _make_arr((1024, 128), "bf16")
    b_out = _make_arr((128,), "bf16")
    inv_norm = _make_arr((256, 256), "fp32")
    res_fb = accel_tpu.tpu_opm_epilogue_forward(
        left, left, w_out, b_out, mask, inv_norm, needs_backward=True
    )
    res_fwd = accel_tpu.tpu_opm_epilogue_forward(
        left, left, w_out, b_out, mask, inv_norm, needs_backward=False
    )
    assert res_fb[0] == ("pallas_opm" if exp_fb else "fallback_opm")
    assert res_fwd[0] == ("pallas_opm" if exp_fwd else "fallback_opm")


def test_opm_epilogue_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    accel_tpu, _, _ = _load_accel_tpu_with_stubs(monkeypatch)
    monkeypatch.setenv("AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FB", "16")
    monkeypatch.setenv("AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FWD", "4")
    act16 = _make_arr((16, 256, 64), "bf16")
    mask16 = _make_arr((16, 256), "bf16")
    with accel_tpu.tpu_runtime_policy_context(_policy(accel_tpu, role="grad")):
        assert accel_tpu.can_use_pallas_opm_epilogue({"fast_kernels": True, "is_training": True}, act16, mask16, 32, 128) is True
        assert accel_tpu.can_use_pallas_opm_epilogue({"fast_kernels": True, "is_training": False}, act16, mask16, 32, 128) is False


# ---------------------------------------------------------------------------
# Bug 3c: TriMul 3-stage Mosaic gated to C >= 128 (C=64 opt-in only)
# ---------------------------------------------------------------------------


def test_trimul_mosaic_c64_declined_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    accel_tpu, _, _ = _load_accel_tpu_with_stubs(monkeypatch)
    fake_tm = types.ModuleType("ariax_formers.tpu._pallas_trimul_mosaic")
    fake_tm.can_use_pallas_trimul_mosaic = lambda *a, **kw: True
    fake_tm.tpu_tri_mul_mosaic_forward = lambda *a, **kw: "called_trimul_mosaic"
    import ariax_formers.tpu as tpu_pkg

    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_trimul_mosaic", fake_tm)
    monkeypatch.setattr(tpu_pkg, "_pallas_trimul_mosaic", fake_tm, raising=False)

    mod = SimpleNamespace(global_config={"fast_kernels": True})
    pair_c64 = _make_arr((256, 256, 64), "bf16")
    pair_c128 = _make_arr((256, 256, 128), "bf16")
    mask = _make_arr((256, 256), "bf16")

    pol_def = _policy(accel_tpu, trimul_mosaic_c64=False)
    assert accel_tpu._trimul_variant(pol_def, pair_c64) is None
    assert accel_tpu._trimul_variant(pol_def, pair_c128) == "3stage"
    with accel_tpu.tpu_runtime_policy_context(pol_def):
        assert accel_tpu.tpu_tri_mul_mosaic_forward(mod, pair_c64, mask) is None
        assert accel_tpu.tpu_tri_mul_mosaic_forward(mod, pair_c128, mask) == "called_trimul_mosaic"

    # Explicit opt-in enables C=64 3-stage.
    pol_opt = _policy(accel_tpu, trimul_mosaic_c64=True)
    assert accel_tpu._trimul_variant(pol_opt, pair_c64) == "3stage"
    with accel_tpu.tpu_runtime_policy_context(pol_opt):
        assert accel_tpu.tpu_tri_mul_mosaic_forward(mod, pair_c64, mask) == "called_trimul_mosaic"


# ---------------------------------------------------------------------------
# Bug 3d: PairTransition Mosaic declines relu_mask=1 on F+B
# ---------------------------------------------------------------------------


def test_pair_transition_declines_relu_mask_on_fb(monkeypatch: pytest.MonkeyPatch) -> None:
    accel_tpu, _, _ = _load_accel_tpu_with_stubs(monkeypatch)
    seen: list[Any] = []
    fake_pt = types.ModuleType("ariax_formers.tpu._pallas_transition_tpu")

    def _fake_pt(*a: Any, **kw: Any) -> str:
        seen.append(kw.get("save_relu_mask"))
        return "pt_ok"

    fake_pt.pallas_pair_transition_bf16 = _fake_pt
    import ariax_formers.tpu as tpu_pkg

    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_transition_tpu", fake_pt)
    monkeypatch.setattr(tpu_pkg, "_pallas_transition_tpu", fake_pt, raising=False)

    monkeypatch.setenv("AFM_TPU_PAIR_TRANS_RELU_MASK", "1")
    pair = _make_arr((256, 256, 128), "bf16")
    ln_s = _make_arr((128,), "fp32")
    w1 = _make_arr((128, 512), "bf16")
    b1 = _make_arr((512,), "bf16")
    w2 = _make_arr((512, 128), "bf16")
    b2 = _make_arr((128,), "bf16")

    # F+B forces save_relu_mask=False even when caller/env requests relu_mask=1.
    accel_tpu.tpu_pair_transition_forward(
        pair, None, w1, b1, w2, b2, ln_params=(ln_s, ln_s), save_relu_mask=True, needs_backward=True
    )
    accel_tpu.tpu_pair_transition_forward(
        pair, None, w1, b1, w2, b2, ln_params=(ln_s, ln_s), save_relu_mask=None, needs_backward=False
    )
    accel_tpu.tpu_pair_transition_forward(
        pair, None, w1, b1, w2, b2, ln_params=(ln_s, ln_s), save_relu_mask=True, needs_backward=False
    )
    assert seen == [False, "auto", True]

    # Explicit override re-enables relu_mask on F+B.
    monkeypatch.setenv("AFM_TPU_PAIR_TRANS_RELU_MASK_ALLOW_FB", "1")
    accel_tpu.tpu_pair_transition_forward(
        pair, None, w1, b1, w2, b2, ln_params=(ln_s, ln_s), save_relu_mask=True, needs_backward=True
    )
    assert seen[-1] is True


# ---------------------------------------------------------------------------
# Bug 3e: trimul_resident gracefully declines unpadded / non-32-aligned lengths
# ---------------------------------------------------------------------------


def test_trimul_resident_declines_unpadded_lengths_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    accel_tpu, _, _ = _load_accel_tpu_with_stubs(monkeypatch)
    fake_res = types.ModuleType("ariax_formers.tpu._tpu_trimul_resident")
    fake_res.RESIDENT_SAVE_MODE_ENV = "AFM_TPU_TRIMUL_RESIDENT_SAVE_MODE"
    fake_res.RESIDENT_SAVE_MODES = ("none", "mid", "ab", "abz")
    fake_res.DEFAULT_RESIDENT_SAVE_MODE = "mid"
    fake_res.can_use_trimul_out_in_resident_n192 = lambda x, **kw: (x.shape[0] % 8 == 0 and x.shape[0] <= 192)
    fake_res.select_trimul_resident_plan = lambda n, c=128, **kw: SimpleNamespace(
        bi_fwd=(32 if n % 32 == 0 else (16 if n % 16 == 0 else 0)),
        bi_bwd=(16 if n % 16 == 0 else 0),
    )
    fake_res.tpu_trimul_out_in_resident_forward = lambda *a, **kw: "resident_ok"
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._tpu_trimul_resident", fake_res)

    cfg = SimpleNamespace(
        triangle_multiplication_outgoing=SimpleNamespace(
            equation="ikc,jkc->ijc", num_intermediate_channel=128, dropout_rate=0.0,
            orientation="per_row", shared_dropout=True,
        ),
        triangle_multiplication_incoming=SimpleNamespace(
            equation="kjc,kic->ijc", num_intermediate_channel=128, dropout_rate=0.0,
            orientation="per_row", shared_dropout=True,
        ),
    )
    gc = {"fast_kernels": True, "is_training": False}
    mask179 = _make_arr((179, 179), "bf16")
    pair179 = _make_arr((179, 179, 128), "bf16")
    mask176 = _make_arr((176, 176), "bf16")
    pair176 = _make_arr((176, 176, 128), "bf16")
    mask192 = _make_arr((192, 192), "bf16")
    pair192 = _make_arr((192, 192, 128), "bf16")

    with accel_tpu.tpu_runtime_policy_context(_policy(accel_tpu)):
        # Default align=32 declines unpadded L=179 and L=176 cleanly (no ValueError!).
        assert accel_tpu.tpu_resident_trimul_inputs(gc, pair179, mask179, cfg, False) is None
        assert accel_tpu.tpu_resident_trimul_forward(gc, pair179, mask179, cfg, ((None, None), "mid", False), iter([]), False) is None
        assert accel_tpu.tpu_resident_trimul_inputs(gc, pair176, mask176, cfg, False) is None
        # Padded L=192 passes cleanly.
        assert accel_tpu.tpu_resident_trimul_inputs(gc, pair192, mask192, cfg, False) == ((None, None), "mid", False)

        # Override align=16 admits L=176 while still declining unpadded L=179.
        monkeypatch.setenv("AFM_TPU_TRIMUL_RESIDENT_ALIGN", "16")
        assert accel_tpu.tpu_resident_trimul_inputs(gc, pair176, mask176, cfg, False) == ((None, None), "mid", False)
        assert accel_tpu.tpu_resident_trimul_inputs(gc, pair179, mask179, cfg, False) is None
