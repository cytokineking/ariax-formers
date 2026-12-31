# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Hardening tests for JAX / Metal / TPU backends, AF2 common, AF3, and explicit-API opt-out."""
from __future__ import annotations

import sys
import types
from typing import Any
from unittest import mock

import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
import jax.numpy as jnp

import ariax_formers as afm
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.core import patch_manager as afm_pm
from ariax_formers.jax import pairformer_ops as pf_ops
from ariax_formers.jax import prng_compat
from ariax_formers.metal import _accel_metal
from ariax_formers.metal import _apple as metal_apple
from ariax_formers.metal import _metal_dispatch_policy as metal_policy
from ariax_formers.metal import _metal_post_op
from ariax_formers.metal import backend as metal_backend
from ariax_formers.plugins import _af2_common as af2c
from ariax_formers.plugins import _slab_cache
from ariax_formers.plugins import alphafold3 as af3_plugin
from ariax_formers.plugins import get_plugin, unpatch_all
from ariax_formers.tpu import _accel_tpu
from ariax_formers.tpu import _af2_compat
from ariax_formers.tpu import backend as tpu_backend


def _make_cfg(d: dict[str, Any]) -> Any:
    ns = types.SimpleNamespace(**d)
    ns.get = lambda k, default=None: getattr(ns, k, default)
    return ns


@pytest.fixture(autouse=True)
def _clean_afm_state():
    afm_contract.reset_dispatch_stats()
    yield
    unpatch_all()
    afm_pm.PATCH_MANAGER.unpatch_all()
    af3_plugin._AF3_FFI_EXPLICIT = False
    af3_plugin._AF3_FFI_BACKEND = af3_plugin._lazy_af3_ffi_backend
    afm_contract.reset_dispatch_stats()


# ---------------------------------------------------------------------------
# 1. P0-7: Metal _Af2LayerNorm keeps FP32 weights + BF16 activation dtype
# ---------------------------------------------------------------------------


def test_p0_7_af2_layernorm_fp32_params_bf16_output_parity():
    def _ref_common_ln(x, scale, offset, eps=1e-5):
        orig_dtype = x.dtype
        xf = x.astype(jnp.float32)
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.var(xf, axis=-1, keepdims=True)
        inv = scale.astype(jnp.float32) * jax.lax.rsqrt(var + jnp.asarray(eps, dtype=jnp.float32))
        return (inv * (xf - mean) + offset.astype(jnp.float32)).astype(orig_dtype)

    def _fn(x):
        return _accel_metal._layer_norm(axis=[-1], name="query_norm")(x)

    t = hk.transform(_fn)
    x_bf16 = jax.random.normal(jax.random.PRNGKey(0), (4, 16, 32), dtype=jnp.bfloat16)
    params = t.init(jax.random.PRNGKey(1), x_bf16)

    assert params["query_norm"]["scale"].dtype == jnp.float32
    assert params["query_norm"]["offset"].dtype == jnp.float32

    # Non-trivial FP32 AF2 checkpoint weights (would promote bare hk.LayerNorm to fp32!).
    fp32_params = {
        "query_norm": {
            "scale": jnp.linspace(0.5, 2.0, 32, dtype=jnp.float32),
            "offset": jnp.linspace(-0.3, 0.4, 32, dtype=jnp.float32),
        }
    }
    out = t.apply(fp32_params, None, x_bf16)
    assert out.dtype == jnp.bfloat16

    ref = _ref_common_ln(x_bf16, fp32_params["query_norm"]["scale"], fp32_params["query_norm"]["offset"])
    assert ref.dtype == jnp.bfloat16
    max_diff = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref.astype(jnp.float32))))
    assert max_diff < 1e-3, f"max_diff={max_diff}"


def test_p0_7_metal_transition_forward_stays_bf16_with_fp32_ln_weights(monkeypatch):
    monkeypatch.setattr(_accel_metal, "is_metal_backend", lambda: True)
    monkeypatch.setattr(_accel_metal, "_ensure_lazy_ops", lambda: None)
    monkeypatch.setattr(_accel_metal, "metal_plugin_capabilities", lambda: 0x3FF)
    monkeypatch.setattr(_accel_metal, "evo_post_op_enabled", lambda caps=None: False)
    monkeypatch.setattr(_accel_metal, "native_batched_ffi_available", lambda _k: False)
    monkeypatch.setattr(_accel_metal, "record_kernel_dispatch", lambda *_a, **_kw: None)

    seen_dtypes: list[Any] = []

    def _fake_pt(x, w1, b1, w2, b2):
        seen_dtypes.append((x.dtype, w1.dtype, b1.dtype, w2.dtype, b2.dtype))
        return x

    monkeypatch.setitem(_accel_metal.__dict__, "_metal_pair_transition_seq", _fake_pt)
    trans_mod = _make_cfg({
        "config": _make_cfg({"num_intermediate_factor": 2}),
        "global_config": _make_cfg({"subbatch_size": None, "zero_init": False}),
    })

    def _fn(x, m):
        return _accel_metal.metal_transition_forward(trans_mod, x, m)

    t = hk.transform(_fn)
    x = jnp.ones((4, 8, 64), dtype=jnp.bfloat16)
    m = jnp.ones((4, 8), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x, m)
    assert params["input_layer_norm"]["scale"].dtype == jnp.float32
    assert params["input_layer_norm"]["offset"].dtype == jnp.float32
    out = t.apply(params, None, x, m)
    assert out.dtype == jnp.bfloat16
    assert seen_dtypes and all(all(dt == jnp.bfloat16 for dt in tup) for tup in seen_dtypes)


# ---------------------------------------------------------------------------
# 2. P0-8: Metal TriMul V2 c_mid=64 applies center LayerNorm EXACTLY ONCE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "c_mid,use_v2,expected_fused_ln_calls,expected_py_ln_calls",
    [
        (64, True, 1, 0),    # V2 fuses center LN on c_mid=64 -> MUST NOT apply a second Python LN.
        (64, False, 0, 1),   # metal_pg4 on c_mid=64 -> Python center LN applied exactly once.
        (128, False, 1, 0),  # metal_pg4_ln on c_mid=128 -> fused center LN applied once.
    ],
)
def test_p0_8_metal_trimul_center_ln_applied_exactly_once(
    monkeypatch,
    c_mid: int,
    use_v2: bool,
    expected_fused_ln_calls: int,
    expected_py_ln_calls: int,
):
    n = 64
    c_in = 64 if c_mid == 64 else 128
    monkeypatch.setattr(_accel_metal, "is_metal_backend", lambda: True)
    monkeypatch.setattr(_accel_metal, "_ensure_lazy_ops", lambda: None)
    monkeypatch.setattr(_accel_metal, "metal_plugin_capabilities", lambda: 0x3FFF)
    monkeypatch.setattr(_accel_metal, "evo_post_op_enabled", lambda caps=None: False)
    monkeypatch.setattr(_accel_metal, "native_batched_ffi_available", lambda _k: False)
    monkeypatch.setattr(_accel_metal, "record_kernel_dispatch", lambda *_a, **_kw: None)
    monkeypatch.setattr(_accel_metal, "tri_mul_v2_enabled", lambda **_kw: use_v2)

    fused_ln_calls = 0
    py_center_ln_calls = 0
    raw_layer_norm = _accel_metal._layer_norm

    def _apply_ln_once(y, s, o):
        yf = y.astype(jnp.float32)
        mean = jnp.mean(yf, axis=-1, keepdims=True)
        var = jnp.var(yf, axis=-1, keepdims=True)
        return ((yf - mean) * jax.lax.rsqrt(var + 1e-5) * s + o).astype(jnp.bfloat16)

    def _tracking_layer_norm(axis=-1, name="layer_norm"):
        nonlocal py_center_ln_calls
        if name in ("center_norm", "center_layer_norm"):
            py_center_ln_calls += 1
        return raw_layer_norm(axis=axis, name=name)

    def _fake_v2(norm_act, mask_bf16, w_pg4, b_pg4, ln_scale, ln_offset):
        nonlocal fused_ln_calls
        fused_ln_calls += 1
        raw = jnp.ones((n, n, c_mid), dtype=jnp.bfloat16) * jnp.linspace(-1.0, 1.0, c_mid, dtype=jnp.bfloat16)
        return _apply_ln_once(raw, ln_scale, ln_offset)

    def _fake_pg4_ln(pg4, b_pg4, mask_bf16, ln_scale, ln_offset, eps):
        nonlocal fused_ln_calls
        fused_ln_calls += 1
        raw = jnp.ones((n, n, c_mid), dtype=jnp.bfloat16) * jnp.linspace(-1.0, 1.0, c_mid, dtype=jnp.bfloat16)
        return _apply_ln_once(raw, ln_scale, ln_offset)

    def _fake_pg4(pg4, b_pg4, mask_f32):
        return jnp.ones((n, n, c_mid), dtype=jnp.bfloat16) * jnp.linspace(-1.0, 1.0, c_mid, dtype=jnp.bfloat16)

    monkeypatch.setattr(_accel_metal, "_layer_norm", _tracking_layer_norm)
    monkeypatch.setitem(_accel_metal.__dict__, "_metal_tri_mul_v2_out_batched", _fake_v2)
    monkeypatch.setitem(_accel_metal.__dict__, "_metal_tri_mul_pg4_ln_out", _fake_pg4_ln)
    monkeypatch.setitem(_accel_metal.__dict__, "_metal_tri_mul_pg4_out", _fake_pg4)

    tm_mod = _make_cfg({
        "config": _make_cfg({
            "equation": "ikc,jkc->ijc",
            "num_intermediate_channel": c_mid,
            "fuse_projection_weights": False,
        }),
        "global_config": _make_cfg({"zero_init": False}),
    })

    def _fn(x, m):
        return _accel_metal.metal_tri_mul_forward(tm_mod, x, m)

    t = hk.transform(_fn)
    x = jnp.ones((n, n, c_in), dtype=jnp.bfloat16)
    m = jnp.ones((n, n), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x, m)
    # Use nonuniform center LN weights so a second application measurably changes output.
    params = dict(params)
    params["center_layer_norm"] = {
        "scale": jnp.linspace(0.25, 3.0, c_mid, dtype=jnp.float32),
        "offset": jnp.linspace(-1.5, 2.0, c_mid, dtype=jnp.float32),
    }
    params["output_projection"] = {
        "weights": jnp.eye(c_mid, c_in, dtype=jnp.bfloat16),
        "bias": jnp.zeros((c_in,), dtype=jnp.bfloat16),
    }
    params["gating_linear"] = {
        "weights": jnp.zeros((c_in, c_in), dtype=jnp.bfloat16),
        "bias": jnp.full((c_in,), 100.0, dtype=jnp.bfloat16),  # sigmoid ~= 1
    }

    fused_ln_calls = 0
    py_center_ln_calls = 0
    out = t.apply(params, None, x, m)
    assert out.dtype == jnp.bfloat16
    assert fused_ln_calls == expected_fused_ln_calls
    assert py_center_ln_calls == expected_py_ln_calls

    raw_ref = jnp.ones((n, n, c_mid), dtype=jnp.bfloat16) * jnp.linspace(-1.0, 1.0, c_mid, dtype=jnp.bfloat16)
    exp_center = _apply_ln_once(
        raw_ref, params["center_layer_norm"]["scale"], params["center_layer_norm"]["offset"]
    )
    exp_out = jnp.matmul(exp_center.reshape((n * n, c_mid)), params["output_projection"]["weights"]).reshape(
        (n, n, c_in)
    )
    assert jnp.max(jnp.abs(out.astype(jnp.float32) - exp_out.astype(jnp.float32))) < 2e-2


# ---------------------------------------------------------------------------
# 3. P0-9: Real Haiku atomicity / fault injection & sibling module resolution
# ---------------------------------------------------------------------------


def test_p0_9_real_haiku_triattn_atomicity_metal_and_tpu(monkeypatch):
    class _StockAttn(hk.Module):
        def __init__(self, config, global_config, output_dim, name="attention"):
            super().__init__(name=name)
            self.config = config
            self.global_config = global_config
            self.output_dim = output_dim

        def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
            c = q_data.shape[-1]
            wq = hk.get_parameter("query_w", (c, 2, c // 2), jnp.bfloat16, init=hk.initializers.Constant(0.1))
            return q_data + jnp.mean(wq)

    class _StockTriAttn(hk.Module):
        def __init__(self, config, global_config, name="triangle_attention"):
            super().__init__(name=name)
            self.config = config
            self.global_config = global_config

        def __call__(self, pair_act, pair_mask, is_training=False):
            normed = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True, name="query_norm")(pair_act)
            c = normed.shape[-1]
            w = hk.get_parameter("feat_2d_weights", (c, 2), jnp.bfloat16, init=hk.initializers.Constant(0.05))
            bias = (1e9 * (pair_mask - 1.0))[:, None, None, :]
            nb = jnp.einsum("qkc,ch->hqk", normed, w)
            return _StockAttn(self.config, self.global_config, c)(normed, normed, bias, nb)

    cfg = _make_cfg({"orientation": "per_row", "num_head": 2, "key_dim": 16, "value_dim": 16, "gating": True})
    gc = _make_cfg({"subbatch_size": None, "zero_init": False, "attention_backend": "flash"})
    x = jnp.ones((16, 16, 16), dtype=jnp.bfloat16)
    m = jnp.ones((16, 16), dtype=jnp.float32)

    def _run_stock(xa, ma):
        return _StockTriAttn(cfg, gc)(xa, ma, is_training=False)

    t = hk.transform(_run_stock)
    params = t.init(jax.random.PRNGKey(0), x, m)
    ref = t.apply(params, None, x, m)

    # Inject a fake Metal backend whose fine op touches query_norm and then returns None (fault!).
    class _DirtyMetalBackend:
        name = "metal"
        backend_name = "metal"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supported_precisions = ("exact",)

        def is_available(self):
            return True

        def is_native_enabled(self):
            return True

        def describe_hardware(self):
            return {"backend": "metal", "available": True, "eligible": True}

        def get_sublayer_ops(self):
            def _bad_triattn(inst, orig_fn, *args, **kwargs):
                _ = _accel_metal._layer_norm(axis=[-1], name="query_norm")(args[0])
                return None

            return {"triangle_attention": _bad_triattn}

    def _run_patched(xa, ma):
        mod = _StockTriAttn(cfg, gc)
        orig_call = _StockTriAttn.__call__
        with af2c.override_af2_backend(_DirtyMetalBackend()):
            handled, out = af2c.dispatch_af2_sublayer_op(
                "triangle_attention", mod, orig_call, xa, ma, plugin_name="af2", strict=False
            )
        if handled:
            return out
        return orig_call(mod, xa, ma, is_training=False)

    tp = hk.transform(_run_patched)
    out = tp.apply(params, None, x, m)
    assert jnp.allclose(out, ref)

    # Verify Metal Pure-Admit declines when selftest fails BEFORE entering query_norm scope.
    monkeypatch.setattr(metal_apple, "is_metal_backend", lambda: True)
    monkeypatch.setattr(metal_backend, "_precision_ok_for_bf16", lambda: True)
    monkeypatch.setattr(metal_policy, "is_metal_disabled", lambda: False)
    monkeypatch.setattr(metal_policy, "requested_backend", lambda: "metal")
    monkeypatch.setattr(_accel_metal, "metal_plugin_capabilities", lambda: 0x3FF)
    monkeypatch.setattr(
        metal_policy,
        "select_flash_attention_policy",
        lambda **_kw: types.SimpleNamespace(enabled=True, family="nax", use_qkvg=False, reason="ok"),
    )
    monkeypatch.setattr(_metal_post_op, "_flash_attn_pre_bias_eligibility", lambda *a, **kw: None)

    def _run_metal_decline(xa, ma):
        mod = _StockTriAttn(cfg, gc)
        res = metal_backend._metal_sublayer_triattn(mod, _StockTriAttn.__call__, xa, ma)
        assert res is None
        return _StockTriAttn.__call__(mod, xa, ma, is_training=False)

    assert jnp.allclose(hk.transform(_run_metal_decline).apply(params, None, x, m), ref)

    # Verify TPU Pure-Admit declines BEFORE entering query_norm scope.
    monkeypatch.setattr(tpu_backend, "_tpu_backend_env_eligible", lambda: True)
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_accel_tpu, "_mosaic_policy", lambda _gc: object())
    monkeypatch.setattr(_accel_tpu, "_can_fuse_triattn", lambda *_a, **_kw: False)

    def _run_tpu_decline(xa, ma):
        mod = _StockTriAttn(cfg, gc)
        res = tpu_backend._tpu_sublayer_triattn(mod, _StockTriAttn.__call__, xa, ma)
        assert res is None
        return _StockTriAttn.__call__(mod, xa, ma, is_training=False)

    assert jnp.allclose(hk.transform(_run_tpu_decline).apply(params, None, x, m), ref)

    # Verify unfrozen param mutation raises _HaikuFrameDirtyError rather than query_norm_1!
    class _MutatingBackend(_DirtyMetalBackend):
        def get_sublayer_ops(self):
            def _mut(inst, orig_fn, *args, **kwargs):
                hk.get_parameter("phantom_param", (2,), jnp.float32, init=jnp.ones)
                return None

            return {"triangle_attention": _mut}

    def _run_dirty_init(xa, ma):
        mod = _StockTriAttn(cfg, gc)
        with af2c.override_af2_backend(_MutatingBackend()):
            af2c.dispatch_af2_sublayer_op(
                "triangle_attention", mod, _StockTriAttn.__call__, xa, ma, plugin_name="af2", strict=False
            )
        return xa

    with pytest.raises(af2c._HaikuFrameDirtyError):
        hk.transform(_run_dirty_init).init(jax.random.PRNGKey(2), x, m)


def test_p0_9_sibling_module_resolution_metal_and_tpu(monkeypatch):
    bc_mapping = types.ModuleType("bindcraft.af.alphafold.model.mapping")
    fork_mapping = types.ModuleType("my_vendored_fork.model.mapping")
    af_mapping = types.ModuleType("alphafold.model.mapping")
    monkeypatch.setitem(sys.modules, "bindcraft.af.alphafold.model.mapping", bc_mapping)
    monkeypatch.setitem(sys.modules, "my_vendored_fork.model.mapping", fork_mapping)
    monkeypatch.setitem(sys.modules, "alphafold.model.mapping", af_mapping)

    class _BcMod:
        __module__ = "bindcraft.af.alphafold.model.modules"

    class _ForkMod:
        __module__ = "my_vendored_fork.model.modules"

    assert _metal_post_op._resolve_af2_model_module(_BcMod(), "mapping") is bc_mapping
    assert _metal_post_op._resolve_af2_model_module(_ForkMod(), "mapping") is fork_mapping
    assert _af2_compat._import_af2_module("mapping", owner_module=_BcMod()) is bc_mapping
    assert _af2_compat._import_af2_module("mapping", owner_module=_ForkMod()) is fork_mapping


def test_p0_9_structure_module_preserves_safekey_on_decline(monkeypatch):
    class _FakeSm:
        config = _make_cfg({"num_layer": 8, "position_scale": 10.0, "dropout": 0.1})
        global_config = _make_cfg({"bfloat16": True, "deterministic": False, "use_cueq": False})

        def __call__(self, representations, batch, is_training=False, safe_key=None):
            return {"fallback": True, "sk_used": getattr(safe_key, "_used", None)}

    class _DecliningBackend:
        name = "cuda"
        supports_coarse_trunk = True
        supported_precisions = ("exact",)

        def is_available(self):
            return True

        def is_native_enabled(self):
            return True

        def is_sm_enabled(self):
            return True

        def try_run_native_structure_module(self, *args, safe_key=None, **kwargs):
            # Simulate consuming safe_key right before returning incomplete monomer result.
            if safe_key is not None:
                safe_key.split()
            return (
                jnp.zeros((8, 4, 3, 4), dtype=jnp.float32),
                jnp.zeros((4, 14, 3), dtype=jnp.float32),
                jnp.zeros((4, 37, 3), dtype=jnp.float32),
                jnp.zeros((4, 7, 2), dtype=jnp.float32),
                jnp.zeros((4, 384), dtype=jnp.float32),
            )

    wrapped = af2c._wrap_structure_module_call(_FakeSm.__call__, plugin_name="af2", strict=False)
    sk = prng_compat.SafeKey(jax.random.PRNGKey(0))
    slabs = _slab_cache.PackedModelSlabs(sm=object(), model_family="monomer")
    sm = _FakeSm()
    fake_frame = types.SimpleNamespace(params={}, params_frozen=True, rng_stack=None, counter_stack=None, used_names_stack=None)

    monkeypatch.setattr(af2c, "_check_base_eligibility", lambda **_kw: (True, "ok", fake_frame))
    monkeypatch.setattr(af2c, "_check_sm_eligibility", lambda **_kw: (True, "ok"))
    monkeypatch.setattr(af2c, "_infer_model_family", lambda *_a, **_kw: "monomer")
    mod_name = _FakeSm.__module__
    fake_mod = sys.modules[mod_name]
    monkeypatch.setattr(fake_mod, "quat_affine", types.SimpleNamespace(), raising=False)
    monkeypatch.setattr(fake_mod, "all_atom", None, raising=False)

    with af2c.override_af2_backend(_DecliningBackend()), _slab_cache.trace_slab_scope((None, 0), slabs):
        out = wrapped(
            sm,
            {"single": jnp.zeros((4, 384), jnp.bfloat16), "pair": jnp.zeros((4, 4, 128), jnp.bfloat16)},
            {"aatype": jnp.zeros((4,), jnp.int32), "seq_mask": jnp.ones((4,), jnp.float32), "use_dropout": True},
            safe_key=sk,
        )
    assert out == {"fallback": True, "sk_used": False}
    assert sk._used is False


# ---------------------------------------------------------------------------
# 4. P0-10 & P0-11: Positional kv_perm, traced is_training, _tpu_sublayer_opm
# ---------------------------------------------------------------------------


def test_p0_10_p0_11_kv_perm_traced_bool_and_opm_signature_guard(monkeypatch):
    monkeypatch.setattr(metal_apple, "is_metal_backend", lambda: True)
    monkeypatch.setattr(metal_backend, "_precision_ok_for_bf16", lambda: True)
    monkeypatch.setattr(metal_policy, "is_metal_disabled", lambda: False)
    monkeypatch.setattr(metal_policy, "requested_backend", lambda: "metal")
    monkeypatch.setattr(tpu_backend, "_tpu_backend_env_eligible", lambda: True)
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)

    class _Tc2TriAttn:
        config = _make_cfg({"orientation": "per_row", "num_head": 4, "key_dim": 64, "value_dim": 64})
        global_config = _make_cfg({"subbatch_size": None, "attention_backend": "flash"})

        def __call__(self, pair_act, pair_mask, kv_perm=None, is_training=False):
            return pair_act

    inst = _Tc2TriAttn()
    act = jnp.ones((16, 16, 64), dtype=jnp.bfloat16)
    mask = jnp.ones((16, 16), dtype=jnp.float32)
    kv_perm = jnp.arange(16, dtype=jnp.int32)

    # Positional kv_perm at args[2] MUST NOT be treated as is_training!
    # 4 positional args MUST NOT misroute TriangleAttention into metal_attention_forward!
    with mock.patch.object(_accel_metal, "metal_attention_forward", side_effect=AssertionError("misrouted!")):
        assert metal_backend._metal_sublayer_triattn(inst, _Tc2TriAttn.__call__, act, mask, kv_perm) is None
        assert metal_backend._metal_sublayer_triattn(inst, _Tc2TriAttn.__call__, act, mask, kv_perm, False) is None
    assert tpu_backend._tpu_sublayer_triattn(inst, _Tc2TriAttn.__call__, act, mask, kv_perm) is None

    # Traced JAX bool is_training MUST NOT raise TracerBoolConversionError!
    @jax.jit
    def _jit_probe(a, m, is_tr):
        r1 = metal_backend._metal_sublayer_trimul(inst, _Tc2TriAttn.__call__, a, m, is_training=is_tr)
        r2 = tpu_backend._tpu_sublayer_trimul(inst, _Tc2TriAttn.__call__, a, m, is_training=is_tr)
        r3 = metal_backend._metal_sublayer_transition(inst, _Tc2TriAttn.__call__, a, m, is_training=is_tr)
        r4 = tpu_backend._tpu_sublayer_transition(inst, _Tc2TriAttn.__call__, a, m, is_training=is_tr)
        assert r1 is None and r2 is None and r3 is None and r4 is None
        return a

    _ = _jit_probe(act, mask, jnp.array(True))

    # _tpu_sublayer_triattn direct x_ln + bias path is reachable (no pair_act needed).
    class _PreNormTriAttn:
        config = _make_cfg({"orientation": "per_row", "num_head": 4, "key_dim": 64, "value_dim": 64})
        global_config = _make_cfg({"subbatch_size": None})

        def __call__(self, x_ln, bias, pair_mask, is_training=False):
            return x_ln

    sentinel = jnp.zeros((16, 16, 64), dtype=jnp.bfloat16)
    monkeypatch.setattr(_accel_tpu, "_mosaic_policy", lambda _gc: object())
    monkeypatch.setattr(_accel_tpu, "_can_fuse_triattn", lambda *_a, **_kw: True)
    monkeypatch.setattr(_accel_tpu, "tpu_triattn_fused_forward", lambda *_a, **_kw: sentinel)
    assert (
        tpu_backend._tpu_sublayer_triattn(
            _PreNormTriAttn(),
            _PreNormTriAttn.__call__,
            x_ln=act,
            bias=jnp.zeros((4, 16, 16), dtype=jnp.bfloat16),
            pair_mask=mask,
        )
        is sentinel
    )

    # _tpu_sublayer_opm MUST decline cleanly without touching safe_key when orig_fn lacks tpu_residual/tpu_drop_scale.
    class _StockOpm:
        config = _make_cfg({"num_outer_channel": 32})
        global_config = _make_cfg({})

        def __call__(self, msa, mask, pair=None, safe_key=None, use_dropout=False, is_training=False):
            return pair

    sk = prng_compat.SafeKey(jax.random.PRNGKey(3))
    with mock.patch.object(_accel_tpu, "tpu_outer_product_mean_forward", side_effect=AssertionError("must not call")):
        res = tpu_backend._tpu_sublayer_opm(
            _StockOpm(),
            _StockOpm.__call__,
            jnp.ones((4, 16, 64), dtype=jnp.bfloat16),
            jnp.ones((4, 16), dtype=jnp.float32),
            pair=jnp.ones((16, 16, 128), dtype=jnp.bfloat16),
            safe_key=sk,
            use_dropout=True,
        )
    assert res is None
    assert sk._used is False


# ---------------------------------------------------------------------------
# 5. P0-12: AF3 positional/alias masks, hk.wrap_method, & mutable slab cache
# ---------------------------------------------------------------------------


def test_p0_12_af3_masks_not_dropped_and_wrap_method(monkeypatch):
    captured: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _Af3PairFormerIteration(hk.Module):
        with_single = True

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None, is_training=False):
            return act, single_act

    fake_modules = types.ModuleType("alphafold3.model.network.modules")
    fake_modules.PairFormerIteration = _Af3PairFormerIteration
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", fake_modules)
    monkeypatch.setenv("AFM_BACKEND", "tpu")

    class _FakeTpuBackend:
        name = "tpu"
        backend_name = "tpu"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supports_af3_ops = True
        supported_precisions = ("exact",)

        def is_available(self):
            return True

        def device_summary(self):
            return "v6e"

        def get_af3_ops(self):
            def _dispatch(cname, inst, *args, **kwargs):
                captured.append((cname, args, dict(kwargs)))
                return args[0], args[1]

            return {"dispatch": _dispatch}

    monkeypatch.setattr(afm_backends, "select_af2_backend", lambda **_kw: _FakeTpuBackend())
    res = af3_plugin.patch_alphafold3()
    assert res.active is True

    s = jnp.ones((8, 16), dtype=jnp.bfloat16)
    z = jnp.ones((8, 8, 16), dtype=jnp.bfloat16)
    sm = jnp.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=jnp.float32)
    pm = sm[:, None] * sm[None, :]

    def _run_pos():
        return _Af3PairFormerIteration()(z, pm, s, sm)

    def _run_kw():
        return _Af3PairFormerIteration()(act=z, pair_mask=pm, single_act=s, seq_mask=sm)

    tp = hk.transform(_run_pos)
    _ = tp.apply(tp.init(jax.random.PRNGKey(0)), None)
    tk = hk.transform(_run_kw)
    _ = tk.apply(tk.init(jax.random.PRNGKey(0)), None)

    assert len(captured) == 2
    assert captured[0][2]["seq_mask"] is sm
    assert captured[0][2]["pair_mask"] is pm
    assert captured[1][2]["seq_mask"] is sm
    assert captured[1][2]["pair_mask"] is pm
    stats = afm_contract.get_dispatch_stats()
    assert stats["dispatches"]["alphafold3:PairFormerIteration:tpu"] == 2

    # Also verify TPU _tpu_af3_dispatch NEVER sets mask_all_valid=True when mask is passed positionally
    # even if AFM_PF_OP_MASK_ALL_VALID bit is set in op_flags!
    seen_mask_all_valid: list[Any] = []
    monkeypatch.setattr(tpu_backend, "_af3_ops_enabled", lambda: True)
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    from ariax_formers.tpu import _af3_pallas, _pallas_tpu

    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (0, 256, "v6e"))
    monkeypatch.setattr(_af3_pallas, "stack_af3_block_weights", lambda blks: blks)

    def _fake_scan(*_a, mask_all_valid=None, seq_mask=None, pair_mask=None, **_kw):
        seen_mask_all_valid.append((mask_all_valid, seq_mask, pair_mask))
        return s, z

    monkeypatch.setattr(_af3_pallas, "af3_pairformer_scan_tpu", _fake_scan)
    b_dummy = {"tm_out": {}, "tm_in": {}, "ta_start": {}, "ta_end": {}, "pair_trans": {}, "single_apb": {}, "single_trans": {}}
    inst_tpu = _make_cfg({
        "_afm_blocks": [b_dummy, b_dummy],
        "_afm_cfg": {
            "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_MASK_ALL_VALID,
            "norm_kind": pf_ops.AFM_PF_NORM_LN,
            "H_tri": 4,
            "D_tri": 32,
            "ln_eps_f32": 1e-5,
            "norm_has_offset": False,
        },
    })
    z_big = jnp.ones((256, 256, 128), dtype=jnp.bfloat16)
    sm_big = jnp.ones((256,), dtype=jnp.float32).at[-1].set(0.0)
    pm_big = sm_big[:, None] * sm_big[None, :]
    tpu_backend._tpu_af3_dispatch("PairformerStack", inst_tpu, None, z_big, sm_big, pm_big)
    assert len(seen_mask_all_valid) == 1
    assert seen_mask_all_valid[0][0] is not True
    assert seen_mask_all_valid[0][1] is sm_big
    assert seen_mask_all_valid[0][2] is pm_big


def test_p0_12_mutable_numpy_slab_invalidation_and_explicit_override(monkeypatch):
    # 1. HostSlabCache invalidates when writable NumPy subclass buffer mutates in place.
    class _WeakNdarray(np.ndarray):
        pass

    arr = np.array([1.0, 2.0], dtype=np.float32).view(_WeakNdarray)
    cache = _slab_cache.HostSlabCache(max_entries=4)
    builds: list[float] = []

    def _build():
        val = float(arr[0])
        builds.append(val)
        return _slab_cache.PackedModelSlabs(evo=val)

    s1 = cache.get_or_build({"w": arr}, device_id="cpu", arch_id=0, model_family="af3", builder=_build)
    s2 = cache.get_or_build({"w": arr}, device_id="cpu", arch_id=0, model_family="af3", builder=_build)
    assert s1.evo == 1.0 and s2.evo == 1.0 and builds == [1.0]

    arr[:] = 9.0
    s3 = cache.get_or_build({"w": arr}, device_id="cpu", arch_id=0, model_family="af3", builder=_build)
    assert s3.evo == 9.0 and builds == [1.0, 9.0]

    # 2. build_af3_packed_slab invalidates on arr[:] = 9 AND prefers explicit weights= over stale inst!
    packed_vals: list[float] = []

    def _fake_pack(blocks, cfg, **_kw):
        v = float(blocks[0]["sub"]["w"][0])
        packed_vals.append(v)
        return types.SimpleNamespace(val=v)

    monkeypatch.setattr(pf_ops, "pack_pairformer_slab_jax", _fake_pack)
    w_mut = np.array([1.0, 1.0], dtype=np.float32)
    w_exp = np.array([42.0, 42.0], dtype=np.float32)
    inst = types.SimpleNamespace(
        _afm_blocks=[{"sub": {"w": w_mut}}],
        _afm_cfg={"num_blocks": 1},
    )
    slab1 = pf_ops.build_af3_packed_slab("PairformerStack", inst)
    assert slab1.val == 1.0
    w_mut[:] = 9.0
    slab2 = pf_ops.build_af3_packed_slab("PairformerStack", inst)
    assert slab2.val == 9.0
    slab_exp = pf_ops.build_af3_packed_slab(
        "PairformerStack", inst, kwargs={"weights": {"blocks": [{"sub": {"w": w_exp}}], "cfg": {"num_blocks": 1}}}
    )
    assert slab_exp.val == 42.0
    assert packed_vals == [1.0, 9.0, 42.0]


# ---------------------------------------------------------------------------
# 6. P0-13 & P0-14: Coarse _af2_common regressions & host_native_accel_detected
# ---------------------------------------------------------------------------


def test_p0_14_coarse_af2_common_regressions():
    # _build_initial_prev with [num_ensemble=2, L=16] aatype.
    feat = {"aatype": jnp.zeros((2, 16), dtype=jnp.int32)}
    prev = af2c._build_initial_prev(None, None, feat)
    assert prev["prev_msa_first_row"].shape == (16, 256)
    assert prev["prev_pair"].shape == (16, 16, 128)
    assert prev["prev_pos"].shape == (16, 37, 3)

    # _repack_stack_output preserves 1-arg carry vs 2-arg vs packed 2-tuple.
    act = {"msa": jnp.zeros((1,)), "pair": jnp.zeros((1,))}
    assert af2c._repack_stack_output(act, None, False, single_carry=True) is act
    assert af2c._repack_stack_output(act, None, False) is act
    sk = object()
    assert af2c._repack_stack_output(act, sk, False) == (act, sk)
    assert af2c._repack_stack_output(act, sk, True) == (act, sk)


def test_p0_13_empty_extra_msa_sentinel_declines_stage15(monkeypatch):
    stage1_called = []

    class _FakeEvoIter:
        is_extra_msa = True
        config = _make_cfg({"outer_product_mean": _make_cfg({"first": True})})

    class _FakeBackend:
        name = "cuda"
        supports_coarse_trunk = True
        supported_precisions = ("exact",)

        def is_available(self):
            return True

        def is_native_enabled(self):
            return True

        def supports_zero_copy_pair_step(self):
            return True

        def slice_evo_slab_blocks(self, *_a):
            stage1_called.append(True)
            return jnp.zeros((4, 16), dtype=jnp.uint8)

    def _orig_ls(n, *a, **kw):
        def _iter(fn):
            def _call(act, sk):
                return ("orig_fallback", act, sk)

            return _call

        return _iter

    fake_frame = types.SimpleNamespace(params={}, params_frozen=True, rng_stack=None, counter_stack=None, used_names_stack=None)
    monkeypatch.setattr(af2c, "_check_base_eligibility", lambda **_kw: (True, "ok", fake_frame))
    monkeypatch.setattr(af2c, "_infer_model_family", lambda *_a, **_kw: "multimer")
    monkeypatch.setattr(af2c, "_check_extra_msa_config", lambda *_a, **_kw: (True, "ok"))

    gc = _make_cfg({"empty_extra_msa": True, "bfloat16": True, "use_cueq": False})
    ctx = af2c._TraceMeta(
        embed_ctx=af2c._EmbedCallCtx(
            evo_module=None,
            frame=fake_frame,
            module_obj=None,
            batch={"extra_msa_mask": jnp.ones((1, 8), dtype=jnp.float32)},
            seq_mask=jnp.ones((8,), dtype=jnp.float32),
            config=_make_cfg({}),
            global_config=gc,
            is_training=False,
            plugin_name="bindcraft2",
            strict=False,
            extra_empty_token=None,
            prepacked_hk_consumed=False,
        )
    )
    evo_iter = _FakeEvoIter()
    masks = {"msa": jnp.ones((1, 8), dtype=jnp.float32), "pair": jnp.ones((8, 8), dtype=jnp.float32)}

    def _closure():
        return (evo_iter, masks)

    slabs = _slab_cache.PackedModelSlabs(extra=object())
    wrapped_ls = af2c._wrap_layer_stack(_orig_ls, plugin_name="bindcraft2", strict=False)
    with af2c.override_af2_backend(_FakeBackend()), af2c._trace_meta_scope(ctx), _slab_cache.trace_slab_scope((None, 0), slabs):
        out = wrapped_ls(4)(_closure)(
            {"msa": jnp.zeros((1, 1, 1), dtype=jnp.bfloat16), "pair": jnp.zeros((8, 8, 128), dtype=jnp.bfloat16)},
            prng_compat.SafeKey(jax.random.PRNGKey(0)),
        )
    assert out[0] == "orig_fallback"
    assert stage1_called == []


def test_p0_14_stopped_recycle_passes_is_training_and_tier1_static_kwargs(monkeypatch):
    seen_ee_kw: list[dict[str, Any]] = []
    seen_sm_kw: list[dict[str, Any]] = []

    class _Ee:
        def __init__(self, cfg, gc):
            pass

        def __call__(self, batch, *, is_training, safe_key=None):
            seen_ee_kw.append({"is_training": is_training, "has_sk": safe_key is not None})
            return {"single": jnp.zeros((4, 32)), "pair": jnp.zeros((4, 4, 16))}

    class _Sm:
        def __init__(self, cfg, gc):
            pass

        def __call__(self, reps, batch, *, is_training):
            seen_sm_kw.append({"is_training": is_training})
            return {"act": jnp.zeros((4, 32))}

    fake_mod = types.ModuleType("fake_af2_sr_mod")
    fake_mod.EmbeddingsAndEvoformer = _Ee
    fake_mod.folding_multimer = types.SimpleNamespace(StructureModule=_Sm)
    monkeypatch.setitem(sys.modules, "fake_af2_sr_mod", fake_mod)

    class _FakeIter:
        __module__ = "fake_af2_sr_mod"
        config = _make_cfg({
            "embeddings_and_evoformer": _make_cfg({}),
            "heads": _make_cfg({"structure_module": _make_cfg({"weight": 1.0})}),
        })
        global_config = _make_cfg({"use_dgram": False})

    monkeypatch.setattr(af2c, "_infer_model_family", lambda *_a, **_kw: "multimer")
    sk = prng_compat.SafeKey(jax.random.PRNGKey(0))
    ret = af2c._run_stopped_recycle_af_iteration(
        _FakeIter(),
        {"entity_id": jnp.ones((4,)), "all_atom_positions": jnp.zeros((4, 37, 3)), "use_dropout": True},
        sk,
    )
    assert ret is not None
    assert seen_ee_kw == [{"is_training": True, "has_sk": True}]
    assert seen_sm_kw == [{"is_training": True}]

    # _tier1_apply must decline bare jax.jit when static kwargs like is_training are passed.
    jit_calls = []

    class _RunModel:
        def __init__(self):
            self.config = _make_cfg({"model": _make_cfg({"global_config": _make_cfg({"bfloat16": True, "use_cueq": False})})})

        def apply(self, params, rng, feat, is_training=False):
            jit_calls.append(("orig_apply", is_training))
            return {"ok": True}

    rm = _RunModel()
    af2c._ensure_run_model_apply_wrapped(rm, plugin_name="af2", strict=False)
    monkeypatch.setattr(af2c, "_backend_coarse", lambda _b: True)
    monkeypatch.setattr(af2c, "_safe_is_native_enabled", lambda _b: True)
    monkeypatch.setattr(af2c, "get_or_pack_model_slabs", lambda *_a, **_kw: _slab_cache.PackedModelSlabs())
    monkeypatch.setattr(afm_backends, "backend_supports_precision", lambda _b: (True, "ok"))
    with mock.patch.object(jax, "jit", side_effect=AssertionError("must not bare-jit static kwargs")):
        out = rm.apply({"p": jnp.ones((1,))}, jax.random.PRNGKey(0), {"aatype": jnp.zeros((4,))}, is_training=True)
    assert out == {"ok": True}
    assert jit_calls == [("orig_apply", True)]


def test_host_native_accel_detected_explicit_api_and_override(monkeypatch):
    # Generic tool-agnostic __ariax_formers_explicit_api__ = 1 opt-out + AFM_FORCE_OVERRIDE=1.
    bc_root = types.ModuleType("bindcraft")
    bc_root.__ariax_formers_explicit_api__ = 1
    monkeypatch.setitem(sys.modules, "bindcraft", bc_root)
    custom_root = types.ModuleType("custom_native_pkg")
    custom_root.__ariax_formers_explicit_api__ = 1
    monkeypatch.setitem(sys.modules, "custom_native_pkg", custom_root)

    monkeypatch.delenv("AFM_FORCE_OVERRIDE", raising=False)
    assert afm_backends.host_native_accel_detected("bindcraft2", "metal") == (True, "explicit_api")
    assert afm_backends.host_native_accel_detected("custom_native_pkg", "tpu") == (True, "explicit_api")

    monkeypatch.setenv("AFM_FORCE_OVERRIDE", "1")
    assert afm_backends.host_native_accel_detected("bindcraft2", "metal") == (False, "force_override")
    assert afm_backends.host_native_accel_detected("custom_native_pkg", "tpu") == (False, "force_override")


def test_bindcraft2_plugin_yields_to_explicit_api_unless_forced(monkeypatch):
    """BindCraft2Plugin yields to packages declaring __ariax_formers_explicit_api__ = 1."""
    from ariax_formers.plugins import get_plugin

    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.delenv("AFM_FORCE_OVERRIDE", raising=False)

    bc_pkg = types.ModuleType("bindcraft")
    bc_pkg.__path__ = []
    bc_pkg.__ariax_formers_explicit_api__ = 1
    bc_mm = types.ModuleType("bindcraft.af.alphafold.model.modules_multimer")

    class _DummyEe:
        def __call__(self, *a, **kw):
            return None

    bc_mm.EmbeddingsAndEvoformer = _DummyEe
    monkeypatch.setitem(sys.modules, "bindcraft", bc_pkg)
    monkeypatch.setitem(sys.modules, "bindcraft.af.alphafold.model.modules_multimer", bc_mm)

    bc_plugin = get_plugin("bindcraft2")
    bc_plugin.unpatch()

    res_yield = bc_plugin.patch()
    assert res_yield.active is False
    assert res_yield.reason == "explicit_api"

    # Without explicit_api flag, stock BindCraft2 patches cleanly.
    bc_pkg.__ariax_formers_explicit_api__ = 0
    res_ok = bc_plugin.patch()
    try:
        assert res_ok.active is True
    finally:
        bc_plugin.unpatch()
