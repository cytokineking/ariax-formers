# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Wave 1-J CPU-only unit tests for fbc8/fbc9 Metal coarse trunk, aux, IPA, and training sublayers.

Runs cleanly without JAX, MetalJAX, ml_dtypes, or live Apple Silicon GPU via
mocked 48-bit capability masks and lightweight fake JAX/NumPy array shims.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

CAPS_PYPI = 0
CAPS_FBC7 = 0x3FF
CAPS_T0_ONLY = 0x4000
CAPS_GRAD_ONLY = 0x8000
CAPS_FLASH_IPA = 0x10000
CAPS_FLASH_IPA_FUSED_LN = 0x100000
CAPS_TMPL = 0x40000000
CAPS_SM_STUB = 0x20000000
CAPS_FBC8_V1 = 0xDFFFFBFF
CAPS_FBC8_V2 = 0xFFFEDFFFFBFF


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class _FakeArray:
    """Minimal array shim supporting shape, ndim, dtype, indexing, and arithmetic."""

    def __init__(self, shape: tuple[int, ...], dtype: str = "bfloat16") -> None:
        self.shape = tuple(int(d) for d in shape)
        self.ndim = len(self.shape)
        self.dtype = dtype

    def __getitem__(self, idx):
        if isinstance(idx, int) and self.ndim >= 1:
            return _FakeArray(self.shape[1:], self.dtype)
        return self

    def __add__(self, other):
        return _FakeArray(self.shape, self.dtype)

    def __truediv__(self, other):
        return _FakeArray(self.shape, self.dtype)

    def __sub__(self, other):
        return self

    def __rmul__(self, other):
        return self

    def __mul__(self, other):
        if isinstance(other, _FakeArray) and self.ndim == 2 and other.ndim == 2:
            if self.shape[1] == 1 and other.shape[0] == 1:
                return _FakeArray((self.shape[0], other.shape[1]), self.dtype)
        return self

    def astype(self, dt):
        return _FakeArray(self.shape, str(dt))


def _patch_fake_jax_globals(monkeypatch: pytest.MonkeyPatch, fake_jax, fake_jnp) -> None:
    """Temporarily bind cached JAX globals on metal modules so fake_jax never leaks across tests."""
    for mod_name in (
        "ariax_formers.metal._metal_trunk",
        "ariax_formers.metal._metal_template_stack",
        "ariax_formers.metal._metal_ipa",
        "ariax_formers.metal._accel_metal",
        "ariax_formers.metal._metal_post_op",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        if hasattr(mod, "jax"):
            monkeypatch.setattr(mod, "jax", fake_jax)
        if hasattr(mod, "jnp"):
            monkeypatch.setattr(mod, "jnp", fake_jnp)
        if hasattr(mod, "lax"):
            monkeypatch.setattr(mod, "lax", fake_jax.lax)
        if hasattr(mod, "_JAX_READY"):
            monkeypatch.setattr(mod, "_JAX_READY", True)


@pytest.fixture(autouse=True)
def _restore_cached_metal_jax_globals():
    """Guard against lazy imports inside a test caching fake_jax on metal module globals."""
    targets = (
        "ariax_formers.metal._metal_trunk",
        "ariax_formers.metal._metal_template_stack",
        "ariax_formers.metal._metal_ipa",
        "ariax_formers.metal._accel_metal",
        "ariax_formers.metal._metal_post_op",
    )
    attrs = ("jax", "jnp", "lax", "_JAX_READY")
    saved: dict[str, dict[str, object]] = {}
    for mod_name in targets:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            saved[mod_name] = {a: getattr(mod, a) for a in attrs if hasattr(mod, a)}
    yield
    for mod_name in targets:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        if mod_name in saved:
            for a, val in saved[mod_name].items():
                setattr(mod, a, val)
        else:
            for a in attrs:
                if hasattr(mod, a):
                    setattr(mod, a, False if a == "_JAX_READY" else None)


def _make_fake_jax_modules():
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float32 = "float32"
    fake_jnp.bfloat16 = "bfloat16"
    fake_jnp.uint32 = "uint32"
    fake_jnp.uint8 = "uint8"
    fake_jnp.bool_ = "bool"
    fake_jnp.asarray = lambda x, dtype=None: x if isinstance(x, _FakeArray) else _FakeArray(np.asarray(x).shape, str(dtype or np.asarray(x).dtype))
    fake_jnp.zeros = lambda shape, dtype="float32": _FakeArray(tuple(shape), str(dtype))
    fake_jnp.maximum = lambda a, b: a
    fake_jnp.einsum = lambda eq, a, b: _FakeArray(a.shape[:-1] + (b.shape[-1],), getattr(a, "dtype", "bfloat16"))

    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp
    fake_jax.core = SimpleNamespace(Tracer=type("Tracer", (), {}))
    fake_jax.interpreters = SimpleNamespace(
        ad=SimpleNamespace(
            JVPTracer=type("JVPTracer", (), {}),
            LinearizeTracer=type("LinearizeTracer", (), {}),
        )
    )

    def _fake_vmap(fn):
        def _run(*xs):
            first = xs[0]
            nt = int(first.shape[0])
            outs = [fn(*(x[i] for x in xs)) for i in range(nt)]
            return _FakeArray((nt,) + outs[0].shape, outs[0].dtype)

        return _run

    def _fake_scan(step, carry, xs=None, length=1):
        items = []
        cur = carry
        for i in range(int(length)):
            cur, y = step(cur, i)
            items.append(y)
        return cur, _FakeArray((int(length),) + items[0].shape, items[0].dtype)

    fake_jax.vmap = _fake_vmap
    fake_jax.lax = SimpleNamespace(scan=_fake_scan)
    fake_jax.random = SimpleNamespace(split=lambda k, n=2: tuple(f"sk_{i}" for i in range(n)))
    return fake_jax, fake_jnp


class _FakeJVPTracer:
    __module__ = "jax._src.interpreters.ad"


_FakeJVPTracer.__name__ = "JVPTracer"


class _FakeDynamicJaxprTracer:
    __module__ = "jax._src.interpreters.partial_eval"

    def __init__(self, shape: tuple[int, ...] | None = None, dtype: str = "bfloat16") -> None:
        if shape is not None:
            self.shape = tuple(int(d) for d in shape)
            self.ndim = len(self.shape)
            self.dtype = dtype

    def astype(self, dt):
        return _FakeDynamicJaxprTracer(getattr(self, "shape", None), str(dt))


_FakeDynamicJaxprTracer.__name__ = "DynamicJaxprTracer"


class _FakeSafeKey:
    def __init__(self, key="root") -> None:
        self._key = key
        self._used = False

    def get(self):
        self._used = True
        return self._key


def _make_evo_cfg(*, opm_first: bool = True, dropout_msa: float = 0.15, dropout_pair: float = 0.25):
    return {
        "outer_product_mean": {"first": opm_first, "num_outer_channel": 32, "dropout_rate": 0.0},
        "msa_row_attention_with_pair_bias": {"num_head": 8, "dropout_rate": dropout_msa},
        "msa_column_attention": {"num_head": 8, "dropout_rate": 0.0},
        "msa_transition": {"num_intermediate_factor": 4, "dropout_rate": 0.0},
        "triangle_multiplication_outgoing": {"dropout_rate": dropout_pair},
        "triangle_multiplication_incoming": {"dropout_rate": dropout_pair},
        "triangle_attention_starting_node": {"num_head": 4, "dropout_rate": dropout_pair},
        "triangle_attention_ending_node": {"num_head": 4, "dropout_rate": dropout_pair},
        "pair_transition": {"num_intermediate_factor": 4, "dropout_rate": 0.0},
    }


def _make_tmpl_cfg(*, num_block: int = 2, dropout_rate: float = 0.25):
    tm_out = SimpleNamespace(num_intermediate_channel=64, orientation="per_row", shared_dropout=True, dropout_rate=dropout_rate)
    tm_in = SimpleNamespace(num_intermediate_channel=64, orientation="per_row", shared_dropout=True, dropout_rate=dropout_rate)
    ta_start = SimpleNamespace(num_head=4, orientation="per_row", shared_dropout=True, gating=True, dropout_rate=dropout_rate)
    ta_end = SimpleNamespace(num_head=4, orientation="per_column", shared_dropout=True, gating=True, dropout_rate=dropout_rate)
    pt = SimpleNamespace(num_intermediate_factor=2, dropout_rate=0.0)
    tps = SimpleNamespace(
        num_block=num_block,
        triangle_multiplication_outgoing=tm_out,
        triangle_multiplication_incoming=tm_in,
        triangle_attention_starting_node=ta_start,
        triangle_attention_ending_node=ta_end,
        pair_transition=pt,
    )
    return SimpleNamespace(template_pair_stack=tps, num_channels=64)


def _make_ipa_args(*, pair_dtype: str = "float32", q_dtype: str = "float32", seq_len: int = 8, num_heads: int = 4, c_s: int = 16, c_v: int = 16, p_qk: int = 4, p_v: int = 8, c_z: int = 32, fused_ln: bool = False):
    kw = {
        "q_scalar": _FakeArray((seq_len, num_heads, c_s), q_dtype),
        "k_scalar": _FakeArray((seq_len, num_heads, c_s), q_dtype),
        "v_scalar": _FakeArray((seq_len, num_heads, c_v), q_dtype),
        "q_point": _FakeArray((seq_len, num_heads, p_qk, 3), q_dtype),
        "k_point": _FakeArray((seq_len, num_heads, p_qk, 3), q_dtype),
        "v_point": _FakeArray((seq_len, num_heads, p_v, 3), q_dtype),
        "pair_act": _FakeArray((seq_len, seq_len, c_z), pair_dtype),
        "pair_bias": _FakeArray((seq_len, seq_len, num_heads), "float32"),
        "mask_2d": _FakeArray((seq_len, seq_len), "float32"),
        "point_weights": _FakeArray((num_heads,), "float32"),
        "w_c": 1.0,
        "w_l": 0.5,
    }
    if fused_ln:
        kw.update({
            "pair_ln_mean": _FakeArray((seq_len, seq_len), "float32"),
            "pair_ln_rstd": _FakeArray((seq_len, seq_len), "float32"),
            "pair_ln_scale": _FakeArray((c_z,), "float32"),
            "pair_ln_offset": _FakeArray((c_z,), "float32"),
        })
    return kw


# ---------------------------------------------------------------------------
# 1. Capability-gated flags & env kill-switches
# ---------------------------------------------------------------------------


def test_capability_gated_coarse_aux_sm_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import backend as mb

    for k in (
        "AFM_DISABLE", "AFM_METAL_DISABLE", "AFM_METAL_DISABLE_COARSE",
        "AFM_BACKEND", "AFM_PRECISION", "AFM_METAL_TRUNK_T0", "TC2_METAL_TRUNK_T0",
        "AFM_METAL_TRUNK_GRAD", "TC2_METAL_TRUNK_GRAD",
        "AFM_METAL_NATIVE_TMPL_STACK", "TC2_METAL_NATIVE_TMPL_STACK",
    ):
        monkeypatch.delenv(k, raising=False)

    b = mb.get_metal_af2_backend()
    with mock.patch("ariax_formers.metal._metal_af3.is_af3_metal_supported", return_value=False):
        assert b.supports_af3_ops is False
    with mock.patch("ariax_formers.metal._metal_af3.is_af3_metal_supported", return_value=True):
        assert b.supports_af3_ops is True

    cases = [
        (CAPS_PYPI, CAPS_PYPI, False, False, False),
        (CAPS_FBC7, CAPS_FBC7, False, False, False),
        (CAPS_T0_ONLY, CAPS_T0_ONLY, True, False, False),
        (CAPS_GRAD_ONLY, CAPS_GRAD_ONLY, True, False, False),
        (CAPS_FBC8_V1, CAPS_FBC8_V1, True, True, False),
        (CAPS_FBC8_V1, CAPS_FBC8_V2, True, True, False),
        (CAPS_FBC8_V1 | CAPS_SM_STUB, CAPS_FBC8_V2 | CAPS_SM_STUB, True, True, True),
    ]
    for v1, v2, exp_coarse, exp_aux, exp_sm in cases:
        with mock.patch("ariax_formers.metal.backend._probe_caps_pair", return_value=(v1, v2, bool(v1), v2 != v1)):
            assert b.supports_coarse_trunk is exp_coarse, hex(v1)
            assert b.is_aux_enabled() is exp_aux, hex(v1)
            assert b.is_sm_enabled() is exp_sm, hex(v1)
            with mock.patch("ariax_formers.metal._metal_af3.is_af3_metal_supported", return_value=False):
                assert b.supports_af3_ops is False
                hw = b.describe_hardware()
                assert hw["supports_af3_ops"] is False
            with mock.patch("ariax_formers.metal._metal_af3.is_af3_metal_supported", return_value=True):
                assert b.supports_af3_ops is True
                hw = b.describe_hardware()
                assert hw["supports_af3_ops"] is True
            assert hw["supports_coarse_trunk"] is exp_coarse
            assert hw["capabilities"]["supports_coarse_trunk"] is exp_coarse
            assert hw["capabilities"]["is_aux_enabled"] is exp_aux
            assert hw["capabilities"]["is_sm_enabled"] is exp_sm

    # Kill-switches disable coarse/aux/sm cleanly even on fbc8/fbc9.
    with mock.patch("ariax_formers.metal.backend._probe_caps_pair", return_value=(CAPS_FBC8_V1 | CAPS_SM_STUB, CAPS_FBC8_V2 | CAPS_SM_STUB, True, True)):
        for env_key, env_val in (
            ("AFM_METAL_DISABLE_COARSE", "1"),
            ("AFM_DISABLE", "1"),
            ("AFM_METAL_DISABLE", "1"),
            ("AFM_PRECISION", "fp32"),
            ("AFM_BACKEND", "cuda"),
        ):
            monkeypatch.setenv(env_key, env_val)
            assert b.supports_coarse_trunk is False, f"{env_key}={env_val}"
            assert b.is_aux_enabled() is False, f"{env_key}={env_val}"
            assert b.is_sm_enabled() is False, f"{env_key}={env_val}"
            monkeypatch.delenv(env_key)

        monkeypatch.setenv("AFM_METAL_TRUNK_T0", "0")
        assert b.supports_coarse_trunk is True  # 0x8000 still enabled
        monkeypatch.setenv("AFM_METAL_TRUNK_GRAD", "0")
        assert b.supports_coarse_trunk is False
        monkeypatch.delenv("AFM_METAL_TRUNK_T0")
        monkeypatch.delenv("AFM_METAL_TRUNK_GRAD")

        monkeypatch.setenv("AFM_METAL_NATIVE_TMPL_STACK", "0")
        assert b.is_aux_enabled() is False
        monkeypatch.delenv("AFM_METAL_NATIVE_TMPL_STACK")

    # Full SM loop stub always returns None even if bit 29 is set.
    assert b.try_run_native_structure_module(caps=CAPS_FBC8_V2) is None
    assert b.try_run_native_structure_module(caps=CAPS_FBC8_V2 | CAPS_SM_STUB) is None


# ---------------------------------------------------------------------------
# 2. Coarse adapters: eligibility, frozen-weight guards, slab caching
# ---------------------------------------------------------------------------


def test_coarse_evo_extra_template_adapters_and_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)

    fake_jax, fake_jnp = _make_fake_jax_modules()
    fake_jnp.reshape = lambda x, shape: _FakeArray(tuple(shape), getattr(x, "dtype", "uint8"))
    _patch_fake_jax_globals(monkeypatch, fake_jax, fake_jnp)
    b = mb.get_metal_af2_backend()
    gc = {"bfloat16": True, "use_cueq": False, "fast_kernels": True}
    evo_cfg = _make_evo_cfg(opm_first=True)
    evo_slab_48 = (
        _FakeArray((48 * trunk.BF16_BLOCK_STRIDE,), "bfloat16"),
        _FakeArray((48 * trunk.F32_BLOCK_STRIDE,), "float32"),
    )
    msa = _FakeArray((4, 16, 256), "bfloat16")
    pair = _FakeArray((16, 16, 128), "bfloat16")
    seq_mask = _FakeArray((16,), "float32")
    msa_mask = _FakeArray((4, 16), "float32")
    calls: list[str] = []

    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(b, "is_available", return_value=True),
        mock.patch("ariax_formers.metal._metal_trunk.pack_evoformer_rng_keys", return_value=(_FakeArray((48, 10, 2), "uint32"), _FakeArray((2,), "uint32"))),
        mock.patch("ariax_formers.metal._metal_trunk.metal_evo_trunk_grad", side_effect=lambda *a, **kw: calls.append("evo_grad") or ("m_grad", "z_grad")),
        mock.patch("ariax_formers.metal._metal_trunk.metal_evo_trunk_t0_fwd", side_effect=lambda *a, **kw: calls.append("evo_t0") or ("m_t0", "z_t0")),
    ):
        sk = _FakeSafeKey()
        out = b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
            safe_subkey=sk, use_dropout=True, skip_all_dropout=False,
            prepacked_slab=evo_slab_48, caps=CAPS_FBC8_V2,
        )
        assert out == ("m_grad", "z_grad") and sk._used is True

        # Non-AD DynamicJaxprTracer slabs are accepted by default (explicit-API / jit callers);
        # staged jax.grad(jax.jit(f))(weights) is caught by _guard_frozen_weight_slab inside custom_jvp.
        dyn_slab = (_FakeDynamicJaxprTracer(), _FakeDynamicJaxprTracer())
        assert b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=dyn_slab, caps=CAPS_FBC8_V2,
        ) == ("m_grad", "z_grad")
        assert b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=dyn_slab, caps=CAPS_FBC8_V2, weights_proven_frozen=False,
        ) == ("m_grad", "z_grad")
        out_dyn = b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=dyn_slab, caps=CAPS_FBC8_V2, weights_proven_frozen=True,
        )
        assert out_dyn == ("m_grad", "z_grad")

        # Legacy fbc7 declines cleanly.
        assert b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=evo_slab_48, caps=CAPS_FBC7,
        ) is None

        # AD-traced weights (LoRA / fine-tuning) decline cleanly!
        assert b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=(_FakeJVPTracer(), evo_slab_48[1]), caps=CAPS_FBC8_V2,
        ) is None

        # Wrong channel dims / deep MSA / wrong dtype / wrong slab stride decline cleanly!
        for bad_msa, bad_pair, bad_slab in (
            (_FakeArray((4, 16, 128), "bfloat16"), pair, evo_slab_48),
            (msa, _FakeArray((16, 16, 64), "bfloat16"), evo_slab_48),
            (_FakeArray((9, 16, 256), "bfloat16"), pair, evo_slab_48),
            (_FakeArray((4, 16, 256), "float32"), pair, evo_slab_48),
            (msa, pair, (_FakeArray((10,), "bfloat16"), evo_slab_48[1])),
        ):
            assert b.try_run_native_evoformer_stack(
                bad_msa, bad_pair, seq_mask, msa_mask,
                evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
                safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
                prepacked_slab=bad_slab, caps=CAPS_FBC8_V2,
            ) is None

        # T0-only (0x4000) works for static non-AD opm_first=True, declines for opm_first=False or AD inputs.
        assert b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=evo_cfg, global_config=gc, num_blocks=48,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=evo_slab_48, caps=CAPS_T0_ONLY,
        ) == ("m_t0", "z_t0")
        assert b.try_run_native_evoformer_stack(
            msa, pair, seq_mask, msa_mask,
            evoformer_config=_make_evo_cfg(opm_first=False), global_config=gc, num_blocks=48,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=evo_slab_48, caps=CAPS_T0_ONLY,
        ) is None

        # ExtraMSA pair-only: accepts empty proven mask on 0x8000+, declines non-empty / 0x4000 / bad blocks.
        extra_slab = (
            _FakeArray((4 * trunk.BF16_BLOCK_STRIDE,), "bfloat16"),
            _FakeArray((4 * trunk.F32_BLOCK_STRIDE,), "float32"),
        )
        ex_out = b.try_run_native_extra_msa_stack(
            pair, seq_mask, np.zeros((4, 16), dtype=np.float32),
            evoformer_config=evo_cfg, global_config=gc, num_blocks=4,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=extra_slab, extra_mask_proven_empty=False, caps=CAPS_FBC8_V2,
        )
        assert ex_out == ("z_grad", None)
        assert b.try_run_native_extra_msa_stack(
            pair, seq_mask, np.ones((4, 16), dtype=np.float32),
            evoformer_config=evo_cfg, global_config=gc, num_blocks=4,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=extra_slab, extra_mask_proven_empty=False, caps=CAPS_FBC8_V2,
        ) is None
        assert b.try_run_native_extra_msa_stack(
            pair, seq_mask, np.zeros((4, 16), dtype=np.float32),
            evoformer_config=evo_cfg, global_config=gc, num_blocks=4,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=extra_slab, extra_mask_proven_empty=True, caps=CAPS_T0_ONLY,
        ) is None

    # TemplatePairStack: accepts multimer N_tmpl=2, L=16, C_t=64, num_blocks=2 -> (L, L, 128); declines monomer / bad C_t / missing LN.
    tmpl_tail = (
        _FakeArray((64, 128), "bfloat16"),
        _FakeArray((128,), "bfloat16"),
    )
    tmpl_slab = (
        _FakeArray((2 * tmpl.BF16_BLOCK_STRIDE,), "bfloat16"),
        _FakeArray((2 * tmpl.F32_BLOCK_STRIDE + 2 * tmpl.C_T,), "float32"),
        tmpl_tail,
    )
    tmpl_acts = _FakeArray((2, 16, 16, 64), "bfloat16")
    pad_2d = _FakeArray((16, 16), "float32")
    tmpl_cfg = _make_tmpl_cfg(num_block=2)
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(b, "is_available", return_value=True),
        mock.patch("ariax_formers.metal._metal_template_stack.metal_template_pair_stack", side_effect=lambda act_i, *a, **kw: act_i),
    ):
        tout = b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pad_2d,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=tmpl_slab, caps=CAPS_FBC8_V2,
        )
        assert tout.shape == (16, 16, 128)
        # Monomer (ta_first=True / has_tail=False) declines.
        assert b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pad_2d,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=tmpl_slab, ta_first=True, has_tail=False, caps=CAPS_FBC8_V2,
        ) is None
        # Wrong C_t declines.
        assert b.try_run_native_template_stack(
            _FakeArray((2, 16, 16, 128), "bfloat16"), seq_mask, pad_2d,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=tmpl_slab, caps=CAPS_FBC8_V2,
        ) is None
        # Missing output LN tail in f32_slab declines.
        assert b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pad_2d,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=(tmpl_slab[0], _FakeArray((2 * tmpl.F32_BLOCK_STRIDE,), "float32"), tmpl_tail),
            caps=CAPS_FBC8_V2,
        ) is None
        # Legacy fbc7 declines.
        assert b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pad_2d,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=tmpl_slab, caps=CAPS_FBC7,
        ) is None
        # Traced weight slab declines.
        assert b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pad_2d,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=(_FakeJVPTracer(), tmpl_slab[1], tmpl_tail), caps=CAPS_FBC8_V2,
        ) is None


def test_metal_weight_slab_cache_and_tracer_rejection() -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk
    from ariax_formers.metal import backend as mb

    b = mb.get_metal_af2_backend()
    b.clear_slab_cache()

    # Plain numpy arrays (5-model ColabFold rotation): same content hits cache; mutated content repacks.
    w1 = np.ones((2, 4), dtype=np.float32)
    params = {f"{trunk.DEFAULT_EVO_PREFIX}/outer_product_mean/layer_norm_input": {"scale": w1}}
    pack_calls = 0

    def _fake_pack(p, **kw):
        nonlocal pack_calls
        pack_calls += 1
        return (f"bf16_{pack_calls}", f"f32_{pack_calls}")

    with mock.patch.object(trunk, "pack_evoformer_weights", side_effect=_fake_pack):
        s1 = b.pack_evo_slab(params, num_blocks=2, as_jax=False)
        s2 = b.pack_evo_slab(params, num_blocks=2, as_jax=False)
        assert s1 == s2 == ("bf16_1", "f32_1")
        assert pack_calls == 1
        w1[0, 0] = 9.0
        s3 = b.pack_evo_slab(params, num_blocks=2, as_jax=False)
        assert s3 == ("bf16_2", "f32_2")
        assert pack_calls == 2

    # Traced parameters return None from backend packers and raise ValueError from low-level packers.
    traced_params = {f"{trunk.DEFAULT_EVO_PREFIX}/x": _FakeDynamicJaxprTracer()}
    assert b.pack_evo_slab(traced_params, num_blocks=2, as_jax=False) is None
    assert b.pack_extra_slab(traced_params, num_blocks=2, as_jax=False) is None
    assert b.pack_tmpl_slab(traced_params, num_blocks=2, as_jax=False) is None
    with pytest.raises(ValueError, match="traced"):
        trunk.pack_evoformer_weights(traced_params, num_blocks=2, as_jax=False)
    with pytest.raises(ValueError, match="traced"):
        trunk.pack_extra_msa_weights(traced_params, num_blocks=2, as_jax=False)
    with pytest.raises(ValueError, match="traced"):
        tmpl.pack_template_stack_weights(traced_params, num_blocks=2, as_jax=False)
    b.clear_slab_cache()

    # Empty ExtraMSA proof tokens work seamlessly with _af2_common._BoolProof.
    from ariax_formers.plugins import _af2_common

    tok = b.issue_extra_mask_proven_empty()
    assert b.is_extra_mask_proven_empty(tok) is True
    assert b.is_extra_mask_proven_empty(_af2_common._BoolProof(True)) is True
    assert b.is_extra_mask_proven_empty(_af2_common._BoolProof(False)) is False
    assert b.is_extra_mask_proven_empty(True) is True
    assert b.is_extra_mask_proven_empty(False) is False
    assert b.is_extra_mask_proven_empty(np.zeros((2, 4), dtype=np.float32)) is True
    assert b.is_extra_mask_proven_empty(np.ones((2, 4), dtype=np.float32)) is False
    assert b.is_extra_mask_proven_empty(_FakeDynamicJaxprTracer()) is False


def test_af2_common_ad_tracer_and_expected_skip_guards() -> None:
    from ariax_formers.metal import backend as mb
    from ariax_formers.plugins import _af2_common

    b = mb.get_metal_af2_backend()
    assert _af2_common._is_expected_coarse_skip("no_coarse_trunk_backend", b) is True
    assert _af2_common._is_expected_coarse_skip("aux_disabled", b) is True
    assert _af2_common._is_expected_coarse_skip("sm_disabled", b) is True

    fake_frame_frozen = SimpleNamespace(params={f"{_af2_common._EVO_SCOPE}/w": _FakeDynamicJaxprTracer()})
    fake_frame_lora = SimpleNamespace(params={f"{_af2_common._EVO_SCOPE}/w": _FakeJVPTracer()})
    assert _af2_common._scope_params_have_ad_tracer(fake_frame_frozen, _af2_common._EVO_SCOPE) is False
    assert _af2_common._scope_params_have_ad_tracer(fake_frame_lora, _af2_common._EVO_SCOPE) is True
    assert _af2_common._tree_has_ad_tracer((_FakeDynamicJaxprTracer(), _FakeDynamicJaxprTracer())) is False
    assert _af2_common._tree_has_ad_tracer((_FakeJVPTracer(), _FakeDynamicJaxprTracer())) is True


# ---------------------------------------------------------------------------
# 3. is_training=True fine sublayers & _metal_sublayer_ipa
# ---------------------------------------------------------------------------


def test_is_training_true_fine_sublayers_route_and_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)

    fake_jax, fake_jnp = _make_fake_jax_modules()
    _patch_fake_jax_globals(monkeypatch, fake_jax, fake_jnp)

    class _FakeMod:
        config = SimpleNamespace(orientation="per_row", num_head=4, key_dim=128, value_dim=128, gating=True, get=lambda k, d=None: d)
        global_config = SimpleNamespace(subbatch_size=None, get=lambda k, d=None: d)

    def _orig_sub(self, act, mask, is_training=False):
        return "orig"

    def _orig_ta(self, pair_act, pair_mask, is_training=False):
        return "orig_ta"

    sub = mb.get_metal_af2_backend().get_sublayer_ops()
    act = _FakeArray((16, 16, 128), "bfloat16")
    mask = _FakeArray((16, 16), "float32")
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch("ariax_formers.metal._apple.is_metal_backend", return_value=True),
        mock.patch("ariax_formers.metal._accel_metal.metal_tri_mul_forward", return_value="tm_ok") as m_tm,
        mock.patch("ariax_formers.metal._accel_metal.metal_transition_forward", return_value="pt_ok") as m_pt,
    ):
        assert sub["triangle_multiplication"](_FakeMod(), _orig_sub, act, mask, is_training=True) == "tm_ok"
        assert sub["triangle_multiplication"](_FakeMod(), _orig_sub, act, mask, is_training=_FakeDynamicJaxprTracer()) == "tm_ok"
        assert sub["triangle_multiplication"](_FakeMod(), _orig_sub, act, mask, is_training="bad") is None
        assert sub["transition"](_FakeMod(), _orig_sub, act, mask, is_training=True) == "pt_ok"
        assert sub["transition"](_FakeMod(), _orig_sub, act, mask, is_training=_FakeDynamicJaxprTracer()) == "pt_ok"
        assert m_tm.call_count == 2 and m_pt.call_count == 2

        # TriangleAttention also passes the is_training=True gate (declining only after pure-admit checks).
        with (
            mock.patch("ariax_formers.metal._accel_metal.metal_plugin_capabilities", return_value=CAPS_FBC8_V1),
            mock.patch("ariax_formers.metal._metal_post_op._flash_attn_pre_bias_eligibility", return_value=None) as m_elig,
        ):
            assert sub["triangle_attention"](_FakeMod(), _orig_ta, act, mask, is_training=True) is None
            assert m_elig.call_count == 1  # reached phase-1 eligibility instead of early is_training decline!


def test_metal_sublayer_ipa_dispatch_and_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_ipa
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("TC2_METAL_FLASH_IPA", raising=False)

    sub = mb.get_metal_af2_backend().get_sublayer_ops()
    ipa_sub = sub["invariant_point_attention"]

    def _orig_preproj(
        self, q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,
        pair_act, pair_bias, mask_2d, point_weights, *, w_c, w_l,
        pair_ln_mean=None, pair_ln_rstd=None, pair_ln_scale=None, pair_ln_offset=None,
    ):
        return "orig"

    def _orig_raw_af2(self, inputs_1d, inputs_2d, mask, affine):
        return "orig_raw"

    inst = object()
    kw_std = _make_ipa_args(pair_dtype="float32")
    kw_fused = _make_ipa_args(pair_dtype="bfloat16", fused_ln=True)

    m_ipa = mock.MagicMock(return_value=("os", "op", "oz"))
    m_ln = mock.MagicMock(return_value=("os_ln", "op_ln", "oz_ln"))
    with (
        mock.patch("ariax_formers.metal._apple.is_metal_backend", return_value=True),
        mock.patch("ariax_formers.metal._accel_metal.metal_plugin_capabilities", return_value=CAPS_FLASH_IPA),
        mock.patch.dict(_metal_ipa._LAZY_OPS, {"metal_flash_ipa": m_ipa, "metal_flash_ipa_fused_ln": m_ln}),
    ):
        assert ipa_sub(inst, _orig_preproj, **kw_std) == ("os", "op", "oz")
        assert m_ipa.call_count == 1
        # Raw AF2 signature declines cleanly.
        assert ipa_sub(inst, _orig_raw_af2, object(), object(), object(), object()) is None
        # Partial LN kwargs decline cleanly.
        kw_partial = dict(kw_std)
        kw_partial["pair_ln_mean"] = _FakeArray((8, 8), "float32")
        assert ipa_sub(inst, _orig_preproj, **kw_partial) is None
        # Non-FP32 q_scalar / unsupported pair_act / NaN w_c / mismatched shape decline cleanly.
        assert ipa_sub(inst, _orig_preproj, **_make_ipa_args(q_dtype="bfloat16")) is None
        assert ipa_sub(inst, _orig_preproj, **_make_ipa_args(pair_dtype="float16")) is None
        kw_nan = dict(kw_std); kw_nan["w_c"] = float("nan")
        assert ipa_sub(inst, _orig_preproj, **kw_nan) is None
        kw_bad_shape = dict(kw_std); kw_bad_shape["mask_2d"] = _FakeArray((7, 7), "float32")
        assert ipa_sub(inst, _orig_preproj, **kw_bad_shape) is None
        # Fused-LN requires bit 0x100000; declines when only 0x10000 is set.
        assert ipa_sub(inst, _orig_preproj, **kw_fused) is None
        assert m_ln.call_count == 0

    m_ln2 = mock.MagicMock(return_value=("os_ln", "op_ln", "oz_ln"))
    with (
        mock.patch("ariax_formers.metal._apple.is_metal_backend", return_value=True),
        mock.patch("ariax_formers.metal._accel_metal.metal_plugin_capabilities", return_value=CAPS_FLASH_IPA | CAPS_FLASH_IPA_FUSED_LN),
        mock.patch.dict(_metal_ipa._LAZY_OPS, {"metal_flash_ipa_fused_ln": m_ln2}),
    ):
        assert ipa_sub(inst, _orig_preproj, **kw_fused) == ("os_ln", "op_ln", "oz_ln")
        assert m_ln2.call_count == 1

    # Fails open when caps lack 0x10000 or env opt-out is set.
    with (
        mock.patch("ariax_formers.metal._apple.is_metal_backend", return_value=True),
        mock.patch("ariax_formers.metal._accel_metal.metal_plugin_capabilities", return_value=CAPS_FBC7),
    ):
        assert ipa_sub(inst, _orig_preproj, **kw_std) is None

    monkeypatch.setenv("TC2_METAL_FLASH_IPA", "0")
    with (
        mock.patch("ariax_formers.metal._apple.is_metal_backend", return_value=True),
        mock.patch("ariax_formers.metal._accel_metal.metal_plugin_capabilities", return_value=CAPS_FBC8_V1),
    ):
        assert ipa_sub(inst, _orig_preproj, **kw_std) is None

    ok_v, _ = _metal_ipa.validate_preprojected_flash_ipa_inputs(
        **{k: v for k, v in kw_std.items()}
    )
    assert ok_v is True


def test_zero_eager_jax_import_with_dynamic_coarse_props() -> None:
    code = r"""
import pathlib, sys, types
root = pathlib.Path(sys.argv[1]) / "python" / "ariax_formers"
pkg = types.ModuleType("ariax_formers"); pkg.__path__ = [str(root)]; sys.modules["ariax_formers"] = pkg
core = types.ModuleType("ariax_formers.core"); core.__path__ = [str(root / "core")]; sys.modules["ariax_formers.core"] = core

from ariax_formers.metal import get_metal_af2_backend
b = get_metal_af2_backend()
_ = b.supports_coarse_trunk
_ = b.is_aux_enabled()
_ = b.is_sm_enabled()
_ = b.describe_hardware()
_ = b.get_sublayer_ops()
for mod in ("jax", "jaxlib", "metaljax", "ml_dtypes"):
    assert mod not in sys.modules, f"{mod} eagerly imported!"
print("W1_1J_ZERO_JAX_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT / "python"), "PATH": ""},
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "W1_1J_ZERO_JAX_OK" in res.stdout


@pytest.mark.skipif(not _has_module("jax"), reason="JAX not installed in this environment")
def test_live_jax_metal_coarse_ad_tracer_guard() -> None:
    import jax
    import jax.numpy as jnp

    from ariax_formers.metal import _metal_trunk as trunk
    from ariax_formers.metal import backend as mb

    b = mb.get_metal_af2_backend()
    bf16_slab = jnp.zeros((trunk.BF16_BLOCK_STRIDE,), dtype=jnp.bfloat16)
    f32_slab = jnp.zeros((trunk.F32_BLOCK_STRIDE,), dtype=jnp.float32)

    def _loss(s16):
        assert b.try_run_native_evoformer_stack(
            jnp.zeros((2, 4, 256), dtype=jnp.bfloat16),
            jnp.zeros((4, 4, 128), dtype=jnp.bfloat16),
            jnp.ones((4,), dtype=jnp.float32),
            jnp.ones((2, 4), dtype=jnp.float32),
            evoformer_config=None,
            global_config={"bfloat16": True},
            num_blocks=1,
            safe_subkey=None,
            use_dropout=False,
            skip_all_dropout=True,
            prepacked_slab=(s16, f32_slab),
            caps=CAPS_FBC8_V2,
        ) is None
        return jnp.sum(s16.astype(jnp.float32))

    _ = jax.grad(_loss)(bf16_slab)


# ---------------------------------------------------------------------------
# 4. Wave 1.5 Audit #9, #10, #11, #12 & P2 regression tests
# ---------------------------------------------------------------------------


def test_audit9_empty_extra_proof_pytree_and_jit_wrap(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import backend as mb
    from ariax_formers.plugins import _af2_common

    b = mb.get_metal_af2_backend()

    # Construct BEFORE fake_jax is present — must not eagerly import jax.
    with mock.patch.dict(sys.modules, {"jax": None}):
        tok_pre = b.issue_extra_mask_proven_empty()
    assert b.is_extra_mask_proven_empty(tok_pre) is True

    # Zero-child PyTree flatten/unflatten round-trip preserves proof; forged tokens rejected.
    children, aux = tok_pre.tree_flatten()
    assert children == ()
    roundtrip = mb._MetalExtraMaskProvenEmpty.tree_unflatten(aux, children)
    assert b.is_extra_mask_proven_empty(roundtrip) is True
    with pytest.raises(ValueError, match="Unverified"):
        mb._MetalExtraMaskProvenEmpty.tree_unflatten((object(),), ())
    with pytest.raises(ValueError, match="Cannot construct"):
        mb._MetalExtraMaskProvenEmpty(_token=object())

    # Lazy registration via _wrap_extra_empty_for_jit registers once per jax module.
    registry: dict[type, tuple] = {}
    reg_calls = 0

    def _register(cls, flatten_fn, unflatten_fn):
        nonlocal reg_calls
        reg_calls += 1
        assert cls not in registry, "Duplicate custom PyTreeDef type registration"
        registry[cls] = (flatten_fn, unflatten_fn)

    fake_jax, fake_jnp = _make_fake_jax_modules()
    fake_jax.tree_util = SimpleNamespace(register_pytree_node=_register)
    _patch_fake_jax_globals(monkeypatch, fake_jax, fake_jnp)

    def _fake_jit(fn):
        def _run(*args):
            for arg in args:
                if arg is None or isinstance(arg, _FakeArray):
                    continue
                assert type(arg) in registry, f"Non-array unregistered JIT arg: {type(arg)}"
                fl, ufl = registry[type(arg)]
                c, a = fl(arg)
                assert c == ()
                arg = ufl(a, c)
                assert b.is_extra_mask_proven_empty(arg) is True
            return fn(*args)

        return _run

    with mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        wrapped = _af2_common._wrap_extra_empty_for_jit(tok_pre)
        assert wrapped is tok_pre
        assert mb._MetalExtraMaskProvenEmpty in registry
        assert reg_calls == 1
        # Calling again (or issuing a fresh token while jax is loaded) stays idempotent.
        assert _af2_common._wrap_extra_empty_for_jit(tok_pre) is tok_pre
        tok_live = b.issue_extra_mask_proven_empty()
        assert b.is_extra_mask_proven_empty(tok_live) is True
        assert reg_calls == 1
        assert _fake_jit(lambda p: b.is_extra_mask_proven_empty(p))(wrapped) is True


def test_audit10_slab_cache_never_stores_traced_outputs() -> None:
    from ariax_formers.metal import backend as mb

    class _WeakLeaf:
        def __init__(self) -> None:
            self.flags = SimpleNamespace(writeable=False)

    cache = mb._MetalWeightSlabCache(max_entries=8)

    # 1. Weakref path (simulating concrete jax.Array weights whose builder returns tracers inside JIT).
    weak_params = {"w": _WeakLeaf()}
    weak_calls = 0

    def _build_weak_traced():
        nonlocal weak_calls
        weak_calls += 1
        return (_FakeDynamicJaxprTracer(), _FakeDynamicJaxprTracer())

    out1 = cache.get_or_build(weak_params, meta_key=("evo", 1), builder=_build_weak_traced)
    out2 = cache.get_or_build(weak_params, meta_key=("evo", 1), builder=_build_weak_traced)
    assert out1 is not None and out2 is not None
    assert weak_calls == 2
    assert len(cache) == 0

    def _build_weak_concrete():
        nonlocal weak_calls
        weak_calls += 1
        return ("bf16_ok", "f32_ok")

    assert cache.get_or_build(weak_params, meta_key=("evo", 1), builder=_build_weak_concrete) == ("bf16_ok", "f32_ok")
    assert cache.get_or_build(weak_params, meta_key=("evo", 1), builder=_build_weak_concrete) == ("bf16_ok", "f32_ok")
    assert weak_calls == 3
    assert len(cache) == 1
    cache.clear()

    # 2. Hash path (plain numpy arrays whose builder calls jnp.asarray inside JIT returning tracers).
    np_params = {"w": np.ones((2, 2), dtype=np.float32)}
    hash_calls = 0

    def _build_hash_traced():
        nonlocal hash_calls
        hash_calls += 1
        return (_FakeDynamicJaxprTracer(), _FakeDynamicJaxprTracer())

    _ = cache.get_or_build(np_params, meta_key=("tmpl", 2), builder=_build_hash_traced)
    _ = cache.get_or_build(np_params, meta_key=("tmpl", 2), builder=_build_hash_traced)
    assert hash_calls == 2
    assert len(cache) == 0

    def _build_hash_concrete():
        nonlocal hash_calls
        hash_calls += 1
        return ("bf16_np", "f32_np")

    assert cache.get_or_build(np_params, meta_key=("tmpl", 2), builder=_build_hash_concrete) == ("bf16_np", "f32_np")
    assert cache.get_or_build(np_params, meta_key=("tmpl", 2), builder=_build_hash_concrete) == ("bf16_np", "f32_np")
    assert hash_calls == 3
    assert len(cache) == 1
    cache.clear()

    # 3. Traced params bypass cache directly.
    traced_params = {"w": _FakeDynamicJaxprTracer()}
    _ = cache.get_or_build(traced_params, meta_key=("evo", 1), builder=lambda: ("bf16", "f32"))
    assert len(cache) == 0


def test_audit11_staged_grad_jit_guards_and_extra_scope_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk
    from ariax_formers.metal import backend as mb
    from ariax_formers.plugins import _af2_common
    from ariax_formers.plugins._slab_cache import PackedModelSlabs, trace_slab_scope

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)

    fake_jax, fake_jnp = _make_fake_jax_modules()
    fake_jnp.reshape = lambda x, shape: _FakeArray(tuple(shape), getattr(x, "dtype", "uint8"))
    _patch_fake_jax_globals(monkeypatch, fake_jax, fake_jnp)
    b = mb.get_metal_af2_backend()
    gc = {"bfloat16": True, "use_cueq": False, "fast_kernels": True}
    evo_cfg = _make_evo_cfg(opm_first=True)
    tmpl_cfg = _make_tmpl_cfg(num_block=2)

    concrete_evo_slab = (
        _FakeArray((48 * trunk.BF16_BLOCK_STRIDE,), "bfloat16"),
        _FakeArray((48 * trunk.F32_BLOCK_STRIDE,), "float32"),
    )
    concrete_extra_slab = (
        _FakeArray((4 * trunk.BF16_BLOCK_STRIDE,), "bfloat16"),
        _FakeArray((4 * trunk.F32_BLOCK_STRIDE,), "float32"),
    )
    concrete_tmpl_slab = (
        _FakeArray((2 * tmpl.BF16_BLOCK_STRIDE,), "bfloat16"),
        _FakeArray((2 * tmpl.F32_BLOCK_STRIDE + 2 * tmpl.C_T,), "float32"),
    )
    dyn_slab = (_FakeDynamicJaxprTracer(), _FakeDynamicJaxprTracer())
    jvp_slab = (_FakeJVPTracer(), concrete_evo_slab[1])
    msa = _FakeArray((4, 16, 256), "bfloat16")
    pair = _FakeArray((16, 16, 128), "bfloat16")
    seq_mask = _FakeArray((16,), "float32")
    msa_mask = _FakeArray((4, 16), "float32")
    pair_mask = _FakeArray((16, 16), "float32")
    rng_evo = _FakeArray((48, 10, 2), "uint32")
    tmpl_acts = _FakeArray((2, 16, 16, 64), "bfloat16")
    rng_tmpl = _FakeArray((2, 20, 2), "uint32")

    # 1. Direct metal_evo_trunk_grad & metal_template_pair_stack accept non-AD DynamicJaxprTracer
    #    slabs by default (and when weights_proven_frozen=False, matching _af2_common + explicit-API
    #    callers), always reject AD tracers, and keep traced activations (ColabDesign/BindCraft2) working!
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(trunk, "jax", fake_jax),
        mock.patch.object(trunk, "jnp", fake_jnp),
        mock.patch.object(trunk, "_JAX_READY", True),
        mock.patch.object(trunk, "_make_evo_trunk_grad_vjp", return_value=lambda *a: ("m_ok", "z_ok")),
        mock.patch.object(tmpl, "jax", fake_jax),
        mock.patch.object(tmpl, "jnp", fake_jnp),
        mock.patch.object(tmpl, "_JAX_READY", True),
        mock.patch.object(tmpl, "_make_template_stack_vjp", return_value=lambda *a: "t_ok"),
    ):
        assert trunk.metal_evo_trunk_grad(
            msa, pair, msa_mask, pair_mask, dyn_slab[0], dyn_slab[1], rng_evo, False, num_blocks=48
        ) == ("m_ok", "z_ok")
        assert trunk.metal_evo_trunk_grad(
            msa, pair, msa_mask, pair_mask, dyn_slab[0], dyn_slab[1], rng_evo, False,
            num_blocks=48, weights_proven_frozen=False,
        ) == ("m_ok", "z_ok")
        with pytest.raises(ValueError, match="AD tracers"):
            trunk.metal_evo_trunk_grad(msa, pair, msa_mask, pair_mask, jvp_slab[0], jvp_slab[1], rng_evo, False, num_blocks=48, weights_proven_frozen=True)
        # Concrete closed-over weights + traced activations (ColabDesign/BindCraft2) succeed!
        assert trunk.metal_evo_trunk_grad(
            _FakeDynamicJaxprTracer(), _FakeJVPTracer(), msa_mask, pair_mask,
            concrete_evo_slab[0], concrete_evo_slab[1], rng_evo, False, num_blocks=48,
        ) == ("m_ok", "z_ok")
        # Tier-1 concrete-packed frozen slab proof allows DynamicJaxprTracer slab.
        assert trunk.metal_evo_trunk_grad(
            msa, pair, msa_mask, pair_mask, dyn_slab[0], dyn_slab[1], rng_evo, False,
            num_blocks=48, weights_proven_frozen=True,
        ) == ("m_ok", "z_ok")

        assert tmpl.metal_template_pair_stack(
            tmpl_acts[0], pair_mask, dyn_slab[0], dyn_slab[1], rng_tmpl, False, num_blocks=2
        ) == "t_ok"
        assert tmpl.metal_template_pair_stack(
            tmpl_acts[0], pair_mask, dyn_slab[0], dyn_slab[1], rng_tmpl, False,
            num_blocks=2, weights_proven_frozen=False,
        ) == "t_ok"
        with pytest.raises(ValueError, match="AD tracers"):
            tmpl.metal_template_pair_stack(tmpl_acts[0], pair_mask, jvp_slab[0], jvp_slab[1], rng_tmpl, False, num_blocks=2, weights_proven_frozen=True)
        assert tmpl.metal_template_pair_stack(
            _FakeJVPTracer(), pair_mask, concrete_tmpl_slab[0], concrete_tmpl_slab[1], rng_tmpl, False, num_blocks=2
        ) == "t_ok"
        assert tmpl.metal_template_pair_stack(
            tmpl_acts[0], pair_mask, dyn_slab[0], dyn_slab[1], rng_tmpl, False, num_blocks=2, weights_proven_frozen=True
        ) == "t_ok"

    # 2. Backend methods accept non-AD DynamicJaxprTracer slabs by default and still reject AD tracers.
    _patch_fake_jax_globals(monkeypatch, fake_jax, fake_jnp)
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(b, "is_available", return_value=True),
        mock.patch("ariax_formers.metal._metal_trunk.pack_evoformer_rng_keys", return_value=(rng_evo, _FakeArray((2,), "uint32"))),
        mock.patch("ariax_formers.metal._metal_trunk.metal_evo_trunk_grad", return_value=("m_g", "z_g")),
        mock.patch("ariax_formers.metal._metal_trunk.metal_evo_trunk_t0", return_value=("m_t0", "z_t0")),
        mock.patch("ariax_formers.metal._metal_template_stack.metal_template_pair_stack", side_effect=lambda act_i, *a, **kw: act_i),
    ):
        assert b.evo_trunk(msa, pair, msa_mask, pair_mask, dyn_slab[0], dyn_slab[1], rng_evo, False, num_blocks=48, require_grad=True, caps=CAPS_FBC8_V2) == ("m_g", "z_g")
        assert b.evo_trunk(msa, pair, msa_mask, pair_mask, jvp_slab[0], jvp_slab[1], rng_evo, False, num_blocks=48, require_grad=True, caps=CAPS_FBC8_V2) is None
        assert b.evo_trunk(msa, pair, msa_mask, pair_mask, dyn_slab[0], dyn_slab[1], rng_evo, False, num_blocks=48, require_grad=True, caps=CAPS_FBC8_V2, weights_proven_frozen=True) == ("m_g", "z_g")
        # Pure forward T0 (no custom_vjp) also accepts non-AD DynamicJaxprTracer slab, declines JVPTracer.
        assert b.evo_trunk(msa, pair, msa_mask, pair_mask, dyn_slab[0], dyn_slab[1], rng_evo, False, num_blocks=48, require_grad=False, caps=CAPS_FBC8_V2) == ("m_t0", "z_t0")
        assert b.evo_trunk(msa, pair, msa_mask, pair_mask, jvp_slab[0], jvp_slab[1], rng_evo, False, num_blocks=48, require_grad=False, caps=CAPS_FBC8_V2) is None

        assert b.extra_msa(msa, pair, np.zeros((4, 16), dtype=np.float32), pair_mask, dyn_slab[0], dyn_slab[1], rng_evo, False, num_blocks=4, require_grad=True, caps=CAPS_FBC8_V2) == ("m_g", "z_g")
        assert b.extra_msa(msa, pair, np.zeros((4, 16), dtype=np.float32), pair_mask, jvp_slab[0], jvp_slab[1], rng_evo, False, num_blocks=4, require_grad=True, caps=CAPS_FBC8_V2) is None
        assert b.try_run_native_extra_msa_stack(
            pair, seq_mask, np.zeros((4, 16), dtype=np.float32),
            evoformer_config=evo_cfg, global_config=gc, num_blocks=4,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=dyn_slab, caps=CAPS_FBC8_V2,
        ) == ("z_g", None)
        assert b.try_run_native_extra_msa_stack(
            pair, seq_mask, np.zeros((4, 16), dtype=np.float32),
            evoformer_config=evo_cfg, global_config=gc, num_blocks=4,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=jvp_slab, caps=CAPS_FBC8_V2,
        ) is None
        assert b.try_run_native_extra_msa_stack(
            pair, seq_mask, np.zeros((4, 16), dtype=np.float32),
            evoformer_config=evo_cfg, global_config=gc, num_blocks=4,
            safe_subkey=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=dyn_slab, caps=CAPS_FBC8_V2, weights_proven_frozen=True,
        ) == ("z_g", None)

        tmpl_act0 = tmpl_acts[0]
        dyn_tmpl_slab = (
            dyn_slab[0],
            dyn_slab[1],
            (_FakeDynamicJaxprTracer((64, 128)), _FakeDynamicJaxprTracer((128,))),
        )
        jvp_tmpl_slab = (
            jvp_slab[0],
            jvp_slab[1],
            (_FakeArray((64, 128), "bfloat16"), _FakeArray((128,), "bfloat16")),
        )
        assert b.template_stack(tmpl_act0, pair_mask, dyn_slab[0], dyn_slab[1], rng_tmpl, False, num_blocks=2, caps=CAPS_FBC8_V2) is tmpl_act0
        assert b.template_stack(tmpl_act0, pair_mask, jvp_slab[0], jvp_slab[1], rng_tmpl, False, num_blocks=2, caps=CAPS_FBC8_V2) is None
        assert b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pair_mask,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=dyn_tmpl_slab, caps=CAPS_FBC8_V2,
        ).shape == (16, 16, 128)
        assert b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pair_mask,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=jvp_tmpl_slab, caps=CAPS_FBC8_V2,
        ) is None
        assert b.try_run_native_template_stack(
            tmpl_acts, seq_mask, pair_mask,
            template_config=tmpl_cfg, global_config=gc,
            safe_key=_FakeSafeKey(), use_dropout=False, skip_all_dropout=True,
            prepacked_slab=dyn_tmpl_slab, caps=CAPS_FBC8_V2, weights_proven_frozen=True,
        ).shape == (16, 16, 128)

    # 3. _af2_common._TraceMeta.slabs_proven_frozen helper.
    assert _af2_common._current_slabs_proven_frozen() is False
    with _af2_common._trace_meta_scope(_af2_common._TraceMeta(slabs_proven_frozen=True)):
        assert _af2_common._current_slabs_proven_frozen() is True

    # 4. _af2_common.py:~4694 ExtraMSA scope AD-tracer guard mirrors line 4128 before consuming slabs.extra.
    def _orig_emb(self, msa_act, pair_act, seq_mask, msa_mask, extra_msa_mask=None, is_training=False, safe_key=None):
        return "orig_emb"

    wrapped_emb = _af2_common._wrap_embeddings_and_evoformer_call(_orig_emb, plugin_name="af2", strict=False)
    fake_emb_self = SimpleNamespace(
        global_config=gc,
        config={"evoformer": evo_cfg, "evoformer_num_block": 48, "extra_msa_stack_num_block": 4},
    )
    fake_frame_extra_ad = SimpleNamespace(
        params={
            f"{_af2_common._EVO_SCOPE}/w": concrete_evo_slab[0],
            f"{_af2_common._EXTRA_SCOPE}/w": _FakeJVPTracer(),
        }
    )
    slabs_obj = PackedModelSlabs(evo=concrete_evo_slab, extra=concrete_extra_slab)
    extra_calls = 0

    def _spy_extra(*a, **kw):
        nonlocal extra_calls
        extra_calls += 1
        return (pair, None)

    fake_backend = SimpleNamespace(
        is_native_enabled=lambda: True,
        supports_coarse_trunk=True,
        supported_precisions=("exact",),
        is_device_supported=lambda: (True, "ok"),
        try_run_native_extra_msa_stack=_spy_extra,
        try_run_native_evoformer_stack=lambda *a, **kw: pytest.fail("Should have declined before Evoformer"),
        is_extra_mask_proven_empty=lambda tok: bool(tok),
    )
    with (
        mock.patch.object(_af2_common, "default_af2_backend", return_value=fake_backend),
        mock.patch.object(_af2_common, "get_current_haiku_frame", return_value=fake_frame_extra_ad),
        mock.patch.object(_af2_common, "_is_haiku_running_init", return_value=False),
        mock.patch.object(_af2_common, "_check_base_eligibility", return_value=(True, "ok", fake_frame_extra_ad)),
        mock.patch.object(_af2_common, "_check_evo_config", return_value=(True, "ok")),
        mock.patch.object(_af2_common, "_check_extra_msa_config", return_value=(True, "ok")),
        trace_slab_scope((None, _af2_common._current_trace_token()), slabs_obj),
    ):
        res = wrapped_emb(
            fake_emb_self,
            msa,
            pair,
            seq_mask,
            msa_mask,
            extra_msa_mask=np.zeros((4, 16), dtype=np.float32),
            is_training=False,
            safe_key=_FakeSafeKey(),
        )
    assert res == "orig_emb"
    assert extra_calls == 0


def test_audit12_template_rng_key_derivation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)

    def _det_split(key, num=2):
        raw = np.asarray(key, dtype=np.uint32).reshape((2,))
        out = np.empty((int(num), 2), dtype=np.uint32)
        for i in range(int(num)):
            h = hashlib.blake2b(raw.tobytes() + int(i).to_bytes(4, "little") + int(num).to_bytes(4, "little"), digest_size=8).digest()
            out[i] = np.frombuffer(h, dtype=np.uint32)
        return out

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float32 = np.float32
    fake_jnp.bfloat16 = "bfloat16"
    fake_jnp.uint32 = np.uint32
    fake_jnp.uint8 = np.uint8
    fake_jnp.bool_ = np.bool_
    fake_jnp.asarray = (
        lambda x, dtype=None: x
        if isinstance(x, _FakeArray)
        else (_FakeArray(np.asarray(x).shape, "bfloat16") if dtype == "bfloat16" else np.asarray(x, dtype=dtype))
    )
    fake_jnp.zeros = (
        lambda shape, dtype=np.float32: _FakeArray(tuple(shape), "bfloat16")
        if dtype == "bfloat16"
        else np.zeros(shape, dtype=dtype)
    )
    fake_jnp.maximum = lambda a, b: a
    fake_jnp.einsum = lambda eq, a, b: _FakeArray(a.shape[:-1] + (b.shape[-1],), getattr(a, "dtype", "bfloat16"))
    fake_jnp.stack = lambda xs, axis=0: np.stack(xs, axis=axis)

    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp
    fake_jax.core = SimpleNamespace(Tracer=type("Tracer", (), {}))
    fake_jax.interpreters = SimpleNamespace(
        ad=SimpleNamespace(JVPTracer=type("JVPTracer", (), {}), LinearizeTracer=type("LinearizeTracer", (), {}))
    )

    def _np_vmap(fn):
        def _run(*xs):
            n = int(xs[0].shape[0])
            outs = [fn(*(x[i] for x in xs)) for i in range(n)]
            if isinstance(outs[0], _FakeArray):
                return _FakeArray((n,) + outs[0].shape, outs[0].dtype)
            return np.stack(outs, axis=0)

        return _run

    def _np_scan(step, carry, xs=None, length=1):
        cur = carry
        ys = []
        for i in range(int(length)):
            cur, y = step(cur, i)
            ys.append(y)
        return cur, np.stack(ys, axis=0)

    def _noop_custom_vjp(fn, nondiff_argnums=()):
        fn.defvjp = lambda fwd, bwd: fn
        return fn

    fake_jax.vmap = _np_vmap
    fake_jax.custom_vjp = _noop_custom_vjp
    fake_jax.tree_util = SimpleNamespace(register_pytree_node_class=lambda cls: cls)
    fake_jax.lax = SimpleNamespace(scan=_np_scan)
    fake_jax.random = SimpleNamespace(split=_det_split, key_data=lambda k: np.asarray(k, dtype=np.uint32).reshape((2,)))

    b = mb.get_metal_af2_backend()
    gc = {"bfloat16": True, "use_cueq": False, "fast_kernels": True}
    tmpl_cfg = _make_tmpl_cfg(num_block=2)
    tmpl_slab = (
        _FakeArray((2 * tmpl.BF16_BLOCK_STRIDE,), "bfloat16"),
        _FakeArray((2 * tmpl.F32_BLOCK_STRIDE + 2 * tmpl.C_T,), "float32"),
        (_FakeArray((64, 128), "bfloat16"), _FakeArray((128,), "bfloat16")),
    )
    seq_mask = _FakeArray((8,), "float32")
    pad_2d = _FakeArray((8, 8), "float32")
    root_key = np.array([0x12345678, 0x9ABCDEF0], dtype=np.uint32)

    had_prng_pack = "ariax_formers.jax.prng_pack" in sys.modules
    orig_prng_pack = sys.modules.get("ariax_formers.jax.prng_pack")
    try:
        with mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
            sys.modules.pop("ariax_formers.jax.prng_pack", None)
            from ariax_formers.jax import prng_pack

            for nt in (1, 4):
                captured_keys: list[np.ndarray] = []
                with (
                    mock.patch.object(tmpl, "jax", fake_jax),
                    mock.patch.object(tmpl, "jnp", fake_jnp),
                    mock.patch.object(tmpl, "_JAX_READY", True),
                    mock.patch.object(prng_pack, "jax", fake_jax),
                    mock.patch.object(prng_pack, "jnp", fake_jnp),
                    mock.patch.object(b, "is_available", return_value=True),
                    mock.patch("ariax_formers.metal._metal_template_stack.metal_template_pair_stack", side_effect=lambda act_i, pm, s16, s32, rk, *a, **kw: (captured_keys.append(np.asarray(rk)), act_i)[1]),
                ):
                    expected = prng_pack._pack_template_stack_keys(root_key, nt, 2, multimer_mode=True)
                    acts = _FakeArray((nt, 8, 8, 64), "bfloat16")
                    out = b.try_run_native_template_stack(
                        acts, seq_mask, pad_2d,
                        template_config=tmpl_cfg, global_config=gc,
                        safe_key=_FakeSafeKey(root_key), use_dropout=True, skip_all_dropout=False,
                        prepacked_slab=tmpl_slab, caps=CAPS_FBC8_V2,
                    )
                    assert out.shape == (8, 8, 128)
                    got = np.stack(captured_keys, axis=0)
                    assert got.shape == (nt, 2, 20, 2)
                    assert np.array_equal(got[:, :, 1:5, :], expected), f"RNG mismatch for T={nt}"
    finally:
        jax_pkg = sys.modules.get("ariax_formers.jax")
        if had_prng_pack:
            sys.modules["ariax_formers.jax.prng_pack"] = orig_prng_pack
            if jax_pkg is not None:
                setattr(jax_pkg, "prng_pack", orig_prng_pack)
        else:
            sys.modules.pop("ariax_formers.jax.prng_pack", None)
            if jax_pkg is not None and hasattr(jax_pkg, "prng_pack"):
                delattr(jax_pkg, "prng_pack")


def test_p2_structure_module_fused_ln_declines_without_cap_bit(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_ipa
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("TC2_METAL_FLASH_IPA", raising=False)
    monkeypatch.delenv("TC2_METAL_FLASH_IPA_FUSED_LN", raising=False)

    b = mb.get_metal_af2_backend()
    kw_fused = _make_ipa_args(pair_dtype="bfloat16", fused_ln=True)
    m_plain = mock.MagicMock(return_value=("os", "op", "oz"))
    m_fused = mock.MagicMock(return_value=("os_ln", "op_ln", "oz_ln"))
    m_ref_fused = mock.MagicMock(return_value=("ref_s", "ref_p", "ref_z"))
    m_ref_plain = mock.MagicMock(return_value=("ref_ps", "ref_pp", "ref_pz"))

    with (
        mock.patch("ariax_formers.metal._apple.is_metal_backend", return_value=True),
        mock.patch.dict(_metal_ipa._LAZY_OPS, {"metal_flash_ipa": m_plain, "metal_flash_ipa_fused_ln": m_fused}),
        mock.patch.object(_metal_ipa, "reference_flash_ipa_fused_ln", m_ref_fused),
        mock.patch.object(_metal_ipa, "reference_flash_ipa", m_ref_plain),
    ):
        # Only 0x10000 set (missing 0x100000): MUST decline cleanly, never fall back to plain IPA!
        assert b.structure_module(**kw_fused, caps=CAPS_FLASH_IPA) is None
        assert m_plain.call_count == 0
        assert m_fused.call_count == 0

        # With allow_reference_fallback=True, uses exact fused-LN reference (still NOT plain IPA).
        assert b.structure_module(**kw_fused, caps=CAPS_FLASH_IPA, allow_reference_fallback=True) == ("ref_s", "ref_p", "ref_z")
        assert m_plain.call_count == 0
        assert m_ref_fused.call_count == 1

        # Partial LN kwargs with allow_reference_fallback=True must also NOT call plain metal_flash_ipa.
        kw_partial = _make_ipa_args(pair_dtype="float32", fused_ln=False)
        kw_partial["pair_ln_mean"] = _FakeArray((8, 8), "float32")
        assert b.structure_module(**kw_partial, caps=CAPS_FLASH_IPA, allow_reference_fallback=True) == ("ref_ps", "ref_pp", "ref_pz")
        assert m_plain.call_count == 0
        assert m_ref_plain.call_count == 1

        # Both 0x10000 and 0x100000 set: dispatches fused-LN kernel.
        assert b.structure_module(**kw_fused, caps=CAPS_FLASH_IPA | CAPS_FLASH_IPA_FUSED_LN) == ("os_ln", "op_ln", "oz_ln")
        assert m_fused.call_count == 1
        assert m_plain.call_count == 0


def test_metal_frozen_weight_slab_guard_staged_grad_real_jax(monkeypatch: pytest.MonkeyPatch) -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)

    @jax.custom_vjp
    def _stub_evo(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, ud_u8):
        return msa * 2.0, pair * 3.0

    def _stub_evo_fwd(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, ud_u8):
        return (msa * 2.0, pair * 3.0), ()

    def _stub_evo_bwd(_res, ct):
        return (ct[0] * 2.0, ct[1] * 3.0, None, None, None, None, None, None)

    _stub_evo.defvjp(_stub_evo_fwd, _stub_evo_bwd)

    @jax.custom_vjp
    def _stub_tmpl(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, ud_u8):
        return pair_act * 5.0

    def _stub_tmpl_fwd(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, ud_u8):
        return pair_act * 5.0, ()

    def _stub_tmpl_bwd(_res, ct):
        return (ct * 5.0, None, None, None, None, None)

    _stub_tmpl.defvjp(_stub_tmpl_fwd, _stub_tmpl_bwd)

    msa = jnp.ones((2, 4, 256), dtype=jnp.bfloat16)
    pair = jnp.ones((4, 4, 128), dtype=jnp.bfloat16)
    msa_mask = jnp.ones((2, 4), dtype=jnp.float32)
    pair_mask = jnp.ones((4, 4), dtype=jnp.float32)
    bf16_slab = jnp.ones((8,), dtype=jnp.bfloat16)
    f32_slab = jnp.ones((8,), dtype=jnp.float32)
    rng_evo = jnp.zeros((4, 10, 2), dtype=jnp.uint32)
    tmpl_act = jnp.ones((4, 4, 64), dtype=jnp.bfloat16)
    rng_tmpl = jnp.zeros((2, 20, 2), dtype=jnp.uint32)

    with (
        mock.patch.object(trunk, "_make_evo_trunk_grad_vjp", return_value=_stub_evo),
        mock.patch.object(tmpl, "_make_template_stack_vjp", return_value=_stub_tmpl),
    ):
        def _evo_loss(m, weights):
            m_out, p_out = trunk.metal_evo_trunk_grad(
                m, pair, msa_mask, pair_mask, weights[0], weights[1], rng_evo, False, num_blocks=4
            )
            return jnp.sum(m_out.astype(jnp.float32)) + jnp.sum(p_out.astype(jnp.float32))

        val, grad_m = jax.jit(jax.value_and_grad(_evo_loss, argnums=0))(msa, (bf16_slab, f32_slab))
        assert float(val) > 0.0
        assert jnp.allclose(grad_m.astype(jnp.float32), 2.0)

        with pytest.raises(ValueError, match="requires frozen weight slabs"):
            jax.grad(jax.jit(lambda w: _evo_loss(msa, w)))((bf16_slab, f32_slab))

        with pytest.raises(ValueError, match="AD tracers"):
            jax.grad(lambda w: _evo_loss(msa, w))((bf16_slab, f32_slab))

        def _tmpl_loss(p, weights):
            out = tmpl.metal_template_pair_stack(
                p, pair_mask, weights[0], weights[1], rng_tmpl, False, num_blocks=2
            )
            return jnp.sum(out.astype(jnp.float32))

        t_val, grad_p = jax.jit(jax.value_and_grad(_tmpl_loss, argnums=0))(tmpl_act, (bf16_slab, f32_slab))
        assert float(t_val) > 0.0
        assert jnp.allclose(grad_p.astype(jnp.float32), 5.0)

        with pytest.raises(ValueError, match="requires frozen weight slabs"):
            jax.grad(jax.jit(lambda w: _tmpl_loss(tmpl_act, w)))((bf16_slab, f32_slab))

        with pytest.raises(ValueError, match="requires frozen weight slabs"):
            jax.grad(jax.jit(lambda w_f32: _tmpl_loss(tmpl_act, (bf16_slab, w_f32))))(f32_slab)

        with pytest.raises(ValueError, match="AD tracers"):
            jax.grad(lambda w: _tmpl_loss(tmpl_act, w))((bf16_slab, f32_slab))
