# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Wave 3 CPU-only unit tests for Metal AF2 TemplateEmbedding tail, ExtraMSA decoupling,
prepare_host_slabs unification, and Stage-1 align-pad fail-open guard.

Runs fully offline on CPU without JAX, MetalJAX, ml_dtypes, or live Metal GPU.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

CAPS_FBC8_V2 = 0xFFFEDFFFFBFF
CAPS_GRAD_ONLY = 0x8000


def _to_bf16_f32(x: object) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 quantization stored as float32."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


class _Bf16Array:
    """Minimal exact-BF16 array shim for offline numerical parity tests."""

    def __init__(self, data: np.ndarray, dtype: str = "bfloat16") -> None:
        arr = np.asarray(data, dtype=np.float32 if dtype == "bfloat16" else dtype)
        self.data = _to_bf16_f32(arr) if dtype == "bfloat16" else arr
        self.shape = tuple(int(d) for d in self.data.shape)
        self.ndim = int(self.data.ndim)
        self.dtype = dtype

    def __getitem__(self, idx):
        return _Bf16Array(self.data[idx], self.dtype)

    def __add__(self, other):
        rhs = other.data if isinstance(other, _Bf16Array) else np.asarray(other, dtype=np.float32)
        out = self.data.astype(np.float32) + rhs.astype(np.float32)
        return _Bf16Array(out, self.dtype)

    def __truediv__(self, other):
        rhs = other.data if isinstance(other, _Bf16Array) else np.asarray(other, dtype=np.float32)
        out = self.data.astype(np.float32) / rhs.astype(np.float32)
        return _Bf16Array(out, self.dtype)

    def astype(self, dt):
        dt_str = str(dt)
        if "bfloat16" in dt_str:
            return _Bf16Array(self.data, "bfloat16")
        return _Bf16Array(self.data.astype(dt), dt_str)


class _SpySafeKey:
    def __init__(self, key: np.ndarray | None = None) -> None:
        self._key = np.array([0x12345678, 0x9ABCDEF0], dtype=np.uint32) if key is None else key
        self._used = False
        self.calls = 0

    def get(self):
        self.calls += 1
        self._used = True
        return self._key


class _FakeJVPTracer:
    __module__ = "jax._src.interpreters.ad"

    def __init__(self, shape: tuple[int, ...] | None = None, dtype: str = "bfloat16") -> None:
        if shape is not None:
            self.shape = tuple(int(d) for d in shape)
            self.ndim = len(self.shape)
            self.dtype = dtype


_FakeJVPTracer.__name__ = "JVPTracer"


class _FakeLinearizeTracer:
    __module__ = "jax._src.interpreters.ad"

    def __init__(self, shape: tuple[int, ...] | None = None, dtype: str = "bfloat16") -> None:
        if shape is not None:
            self.shape = tuple(int(d) for d in shape)
            self.ndim = len(self.shape)
            self.dtype = dtype


_FakeLinearizeTracer.__name__ = "LinearizeTracer"


def _make_tmpl_cfg(*, num_block: int = 2, dropout_rate: float = 0.25):
    tm_out = SimpleNamespace(
        num_intermediate_channel=64, orientation="per_row", shared_dropout=True, dropout_rate=dropout_rate
    )
    tm_in = SimpleNamespace(
        num_intermediate_channel=64, orientation="per_row", shared_dropout=True, dropout_rate=dropout_rate
    )
    ta_start = SimpleNamespace(
        num_head=4, orientation="per_row", shared_dropout=True, gating=True, dropout_rate=dropout_rate
    )
    ta_end = SimpleNamespace(
        num_head=4, orientation="per_column", shared_dropout=True, gating=True, dropout_rate=dropout_rate
    )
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


def _make_numeric_fake_jax(*, with_nn_relu: bool = True):
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float32 = np.float32
    fake_jnp.bfloat16 = "bfloat16"
    fake_jnp.uint32 = np.uint32
    fake_jnp.uint8 = np.uint8
    fake_jnp.bool_ = np.bool_

    def _asarray(x, dtype=None):
        if isinstance(x, _Bf16Array):
            if dtype is not None and str(dtype) != x.dtype:
                return x.astype(dtype)
            return x
        if dtype == "bfloat16":
            return _Bf16Array(np.asarray(x, dtype=np.float32), "bfloat16")
        return np.asarray(x, dtype=dtype)

    def _zeros(shape, dtype=np.float32):
        if dtype == "bfloat16":
            return _Bf16Array(np.zeros(shape, dtype=np.float32), "bfloat16")
        return np.zeros(shape, dtype=dtype)

    def _maximum(a, b):
        ad = a.data if isinstance(a, _Bf16Array) else np.asarray(a, dtype=np.float32)
        bd = b.data if isinstance(b, _Bf16Array) else np.asarray(b, dtype=np.float32)
        dt = a.dtype if isinstance(a, _Bf16Array) else "bfloat16"
        return _Bf16Array(np.maximum(ad, bd), dt)

    def _einsum(eq, a, b):
        ad = a.data if isinstance(a, _Bf16Array) else np.asarray(a, dtype=np.float32)
        bd = b.data if isinstance(b, _Bf16Array) else np.asarray(b, dtype=np.float32)
        res = np.einsum(eq, ad.astype(np.float32), bd.astype(np.float32))
        return _Bf16Array(res, "bfloat16")

    fake_jnp.asarray = _asarray
    fake_jnp.zeros = _zeros
    fake_jnp.maximum = _maximum
    fake_jnp.einsum = _einsum
    fake_jnp.stack = lambda xs, axis=0: np.stack(xs, axis=axis)

    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp
    fake_jax.core = SimpleNamespace(Tracer=type("Tracer", (), {}))
    fake_jax.interpreters = SimpleNamespace(
        ad=SimpleNamespace(JVPTracer=_FakeJVPTracer, LinearizeTracer=_FakeLinearizeTracer)
    )
    if with_nn_relu:
        fake_jax.nn = SimpleNamespace(
            relu=lambda x: _Bf16Array(np.maximum(x.data, np.float32(0.0)), x.dtype)
        )

    def _vmap(fn):
        def _run(*xs):
            n = int(xs[0].shape[0])
            outs = [fn(*(x[i] for x in xs)) for i in range(n)]
            if isinstance(outs[0], _Bf16Array):
                return _Bf16Array(np.stack([o.data for o in outs], axis=0), outs[0].dtype)
            return np.stack(outs, axis=0)

        return _run

    def _split(key, num=2):
        base = np.asarray(key, dtype=np.uint32).reshape((2,))
        return np.stack([base + np.uint32(i + 1) for i in range(int(num))], axis=0)

    fake_jax.vmap = _vmap
    fake_jax.random = SimpleNamespace(split=_split, key_data=lambda k: np.asarray(k, dtype=np.uint32).reshape((2,)))
    return fake_jax, fake_jnp


def _reference_multimer_template_tail(tmpl_out_f32: np.ndarray, out_w_f32: np.ndarray, out_b_f32: np.ndarray) -> np.ndarray:
    """Exact ColabDesign modules_multimer.py:515-528 + common_modules.py:112-125 BF16 math."""
    nt = tmpl_out_f32.shape[0]
    acc = np.zeros(tmpl_out_f32.shape[1:], dtype=np.float32)
    for i in range(nt):
        acc = _to_bf16_f32(acc + _to_bf16_f32(tmpl_out_f32[i]))
    act = _to_bf16_f32(acc / _to_bf16_f32(np.float32(nt)))
    act = _to_bf16_f32(np.maximum(act, np.float32(0.0)))
    w_bf16 = _to_bf16_f32(out_w_f32)
    b_bf16 = _to_bf16_f32(out_b_f32)
    proj = _to_bf16_f32(np.einsum("ijc,cd->ijd", act, w_bf16))
    return _to_bf16_f32(proj + b_bf16)


@pytest.fixture(autouse=True)
def _restore_metal_globals_and_clear_cache():
    from ariax_formers.metal import backend as mb

    targets = (
        "ariax_formers.metal._metal_trunk",
        "ariax_formers.metal._metal_template_stack",
        "ariax_formers.metal._metal_ipa",
    )
    attrs = ("jax", "jnp", "lax", "_JAX_READY")
    saved = {}
    for mod_name in targets:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            saved[mod_name] = {a: getattr(mod, a) for a in attrs if hasattr(mod, a)}
    mb.get_metal_af2_backend().clear_slab_cache()
    yield
    mb.get_metal_af2_backend().clear_slab_cache()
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


# ---------------------------------------------------------------------------
# (a) Exact BF16 tail numerical parity (NT=1 & NT=4, unmasked, both dropout modes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nt", [1, 4])
@pytest.mark.parametrize("skip_all_dropout", [True, False])
@pytest.mark.parametrize("with_nn_relu", [True, False])
def test_multimer_template_tail_exact_bf16_parity(
    monkeypatch: pytest.MonkeyPatch,
    nt: int,
    skip_all_dropout: bool,
    with_nn_relu: bool,
) -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("TC2_METAL_NATIVE_TMPL_STACK", raising=False)

    fake_jax, fake_jnp = _make_numeric_fake_jax(with_nn_relu=with_nn_relu)
    rng = np.random.default_rng(100 + nt * 17 + (1 if skip_all_dropout else 0))
    l_dim = 6
    # Mix positive and negative activations to exercise ReLU, plus non-zero weights and bias.
    raw_acts = rng.normal(loc=0.1, scale=1.5, size=(nt, l_dim, l_dim, 64)).astype(np.float32)
    raw_w = rng.normal(loc=0.0, scale=0.25, size=(64, 128)).astype(np.float32)
    raw_b = rng.normal(loc=0.2, scale=0.5, size=(128,)).astype(np.float32)

    # Deliberately zero out padding_mask_2d on half the residues to prove output stays UNMASKED.
    pad_2d = np.ones((l_dim, l_dim), dtype=np.float32)
    pad_2d[3:, :] = 0.0
    pad_2d[:, 3:] = 0.0
    seq_mask = np.array([1, 1, 1, 0, 0, 0], dtype=np.float32)

    tmpl_acts = _Bf16Array(raw_acts, "bfloat16")
    out_w = _Bf16Array(raw_w, "bfloat16")
    out_b = _Bf16Array(raw_b, "bfloat16")
    tmpl_slab = (
        _Bf16Array(np.zeros((2 * tmpl.BF16_BLOCK_STRIDE,), dtype=np.float32), "bfloat16"),
        np.zeros((2 * tmpl.F32_BLOCK_STRIDE + 2 * tmpl.C_T,), dtype=np.float32),
        (out_w, out_b),
    )

    b = mb.get_metal_af2_backend()
    gc = {"bfloat16": True, "use_cueq": False}
    tmpl_cfg = _make_tmpl_cfg(num_block=2)
    sk = _SpySafeKey()

    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(b, "is_available", return_value=True),
        mock.patch.object(tmpl, "pack_template_rng_keys", return_value=(np.zeros((2, 20, 2), dtype=np.uint32), None)),
        mock.patch.object(tmpl, "metal_template_pair_stack", side_effect=lambda act_i, *a, **kw: act_i),
    ):
        out = b.try_run_native_template_stack(
            tmpl_acts,
            seq_mask,
            pad_2d,
            template_config=tmpl_cfg,
            global_config=gc,
            safe_key=sk,
            use_dropout=not skip_all_dropout,
            skip_all_dropout=skip_all_dropout,
            prepacked_slab=tmpl_slab,
            caps=CAPS_FBC8_V2,
        )

    assert isinstance(out, _Bf16Array)
    assert out.shape == (l_dim, l_dim, 128)
    assert out.dtype == "bfloat16"
    expected = _reference_multimer_template_tail(raw_acts, raw_w, raw_b)
    np.testing.assert_array_equal(out.data, expected)
    # Masked coordinates (i>=3 or j>=3) remain unmasked and non-zero.
    assert np.any(out.data[3:, 3:, :] != 0.0)
    assert sk.calls == (0 if skip_all_dropout else 1)


def test_multimer_template_tail_sequential_bf16_sum_differs_from_fp32_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sequential BF16 accumulation matches modules_multimer.py rather than FP32 mean."""
    from ariax_formers.metal import backend as mb

    fake_jax, fake_jnp = _make_numeric_fake_jax(with_nn_relu=True)
    # At 256.0, BF16 ULP is 2.0, so adding 0.75 three times sequentially stays 256.0 -> /4 = 64.0.
    # FP32 mean would compute (256.0 + 2.25) / 4 = 64.5625 -> 64.5 in BF16.
    arr = np.zeros((4, 2, 2, 64), dtype=np.float32)
    arr[0] = 256.0
    arr[1:] = 0.75
    w = np.zeros((64, 128), dtype=np.float32)
    w[0, 0] = 1.0
    bias = np.zeros((128,), dtype=np.float32)

    with mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        out = mb._apply_multimer_template_tail(
            _Bf16Array(arr, "bfloat16"),
            _Bf16Array(w, "bfloat16"),
            _Bf16Array(bias, "bfloat16"),
        )
    expected = _reference_multimer_template_tail(arr, w, bias)
    fp32_mean_val = _to_bf16_f32(np.mean(arr, axis=0))[0, 0, 0]
    assert out.data[0, 0, 0] == 64.0
    assert fp32_mean_val == 64.5
    np.testing.assert_array_equal(out.data, expected)


# ---------------------------------------------------------------------------
# (b) Extraction formats, pack_tmpl_slab 3-tuple/2-tuple, and decline BEFORE safe_key.get()
# ---------------------------------------------------------------------------


def test_extract_tmpl_output_linear_all_formats_and_pack_tmpl_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import backend as mb

    w = np.arange(64 * 128, dtype=np.float32).reshape(64, 128) * 0.001
    b_vec = np.arange(128, dtype=np.float32) * 0.01

    # 1. Flat '//' NPZ dict (full prefix and suffix)
    flat_full = {
        "alphafold/alphafold_iteration/evoformer/template_embedding/output_linear//weights": w,
        "alphafold/alphafold_iteration/evoformer/template_embedding/output_linear//bias": b_vec,
    }
    flat_suffix = {
        "custom_root/template_embedding/output_linear//weights": w,
        "custom_root/template_embedding/output_linear//bias": b_vec,
    }
    # 2. Haiku flat slash-delimited scope dict
    haiku_flat = {
        "alphafold/alphafold_iteration/evoformer/template_embedding/output_linear": {
            "weights": w,
            "bias": b_vec,
        }
    }
    # 3. Nested Haiku dict
    nested = {
        "alphafold": {
            "alphafold_iteration": {
                "evoformer": {
                    "template_embedding": {
                        "output_linear": {"weights": w, "bias": b_vec}
                    }
                }
            }
        }
    }

    for params in (flat_full, flat_suffix, haiku_flat, nested):
        ext = mb._extract_tmpl_output_linear_np(params, as_jax=False)
        assert ext is not None
        ew, eb = ext
        assert ew.shape == (64, 128)
        assert eb.shape == (128,)
        np.testing.assert_allclose(ew.astype(np.float32), w, rtol=1e-2, atol=1e-3)
        np.testing.assert_allclose(eb.astype(np.float32), b_vec, rtol=1e-2, atol=1e-3)

    # Missing or bad-shape output_linear returns None (never fabricates weights)
    assert mb._extract_tmpl_output_linear_np({}, as_jax=False) is None
    assert mb._extract_tmpl_output_linear_np(
        {"alphafold/alphafold_iteration/evoformer/template_embedding/output_linear": {"weights": np.ones((32, 128)), "bias": b_vec}},
        as_jax=False,
    ) is None
    assert mb._extract_tmpl_output_linear_np(
        {"alphafold/alphafold_iteration/evoformer/template_embedding/output_linear": {"weights": w, "bias": np.ones((64,))}},
        as_jax=False,
    ) is None

    # pack_tmpl_slab returns 3-tuple when output_linear is present, 2-tuple when absent.
    be = mb.get_metal_af2_backend()
    with mock.patch.object(tmpl, "pack_template_stack_weights", return_value=("s16", "s32")):
        res3 = be.pack_tmpl_slab(haiku_flat, num_blocks=2, as_jax=False)
        assert isinstance(res3, tuple) and len(res3) == 3
        assert res3[0] == "s16" and res3[1] == "s32"
        assert res3[2][0].shape == (64, 128) and res3[2][1].shape == (128,)

        res2 = be.pack_tmpl_slab(
            {"alphafold/alphafold_iteration/evoformer/template_embedding/other": {"x": np.ones((2,))}},
            num_blocks=2,
            as_jax=False,
        )
        assert res2 == ("s16", "s32")


def test_try_run_native_template_stack_declines_before_safe_key_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("TC2_METAL_NATIVE_TMPL_STACK", raising=False)

    fake_jax, fake_jnp = _make_numeric_fake_jax(with_nn_relu=True)
    b = mb.get_metal_af2_backend()
    gc = {"bfloat16": True, "use_cueq": False}
    tmpl_cfg = _make_tmpl_cfg(num_block=2)
    bf16_slab = _Bf16Array(np.zeros((2 * tmpl.BF16_BLOCK_STRIDE,), dtype=np.float32), "bfloat16")
    f32_slab = np.zeros((2 * tmpl.F32_BLOCK_STRIDE + 2 * tmpl.C_T,), dtype=np.float32)
    valid_w = _Bf16Array(np.zeros((64, 128), dtype=np.float32), "bfloat16")
    valid_b = _Bf16Array(np.zeros((128,), dtype=np.float32), "bfloat16")
    acts = _Bf16Array(np.zeros((2, 4, 4, 64), dtype=np.float32), "bfloat16")
    seq_mask = np.ones((4,), dtype=np.float32)
    pad_2d = np.ones((4, 4), dtype=np.float32)

    bad_slabs = [
        (bf16_slab, f32_slab),  # legacy 2-tuple
        (bf16_slab, f32_slab, None),  # missing tail_proj
        (bf16_slab, f32_slab, (valid_w,)),  # wrong tail_proj arity
        (bf16_slab, f32_slab, (valid_w, None)),  # missing bias
        (bf16_slab, f32_slab, (None, valid_b)),  # missing weights
        (bf16_slab, f32_slab, (_Bf16Array(np.zeros((64, 64)), "bfloat16"), valid_b)),  # bad weight shape
        (bf16_slab, f32_slab, (valid_w, _Bf16Array(np.zeros((64,)), "bfloat16"))),  # bad bias shape
        (bf16_slab, f32_slab, (_FakeJVPTracer((64, 128)), valid_b)),  # AD-traced weight
        (bf16_slab, f32_slab, (valid_w, _FakeJVPTracer((128,)))),  # AD-traced bias
        (bf16_slab, f32_slab, (_FakeLinearizeTracer((64, 128)), valid_b)),  # Linearize-traced weight
    ]

    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(b, "is_available", return_value=True),
    ):
        for slab in bad_slabs:
            sk = _SpySafeKey()
            out = b.try_run_native_template_stack(
                acts,
                seq_mask,
                pad_2d,
                template_config=tmpl_cfg,
                global_config=gc,
                safe_key=sk,
                use_dropout=True,
                skip_all_dropout=False,
                prepacked_slab=slab,
                caps=CAPS_FBC8_V2,
            )
            assert out is None
            assert sk.calls == 0 and sk._used is False


# ---------------------------------------------------------------------------
# (c) TC2_METAL_NATIVE_TMPL_STACK=0 disables tmpl while extra stays enabled; CUDA unchanged
# ---------------------------------------------------------------------------


def test_metal_extra_decoupled_from_tmpl_env_and_cuda_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.metal import backend as mb
    from ariax_formers.plugins import _af2_common as common

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("TC2_METAL_TRUNK_GRAD", raising=False)
    monkeypatch.delenv("AFM_METAL_TRUNK_GRAD", raising=False)
    monkeypatch.delenv("TC2_METAL_NATIVE_TMPL_STACK", raising=False)
    monkeypatch.delenv("AFM_METAL_NATIVE_TMPL_STACK", raising=False)

    metal_b = mb.get_metal_af2_backend()
    fake_frame = SimpleNamespace(params_frozen=True, params={})
    gc = {"bfloat16": True, "use_cueq": False}

    with (
        mock.patch.object(common, "_is_haiku_running_init", return_value=False),
        mock.patch.object(common, "get_current_haiku_frame", return_value=fake_frame),
        mock.patch.object(metal_b, "is_available", return_value=True),
        mock.patch.object(metal_b, "is_device_supported", return_value=(True, "ok")),
        mock.patch.object(metal_b, "_probe_caps_v1", return_value=CAPS_FBC8_V2),
    ):
        assert metal_b.is_aux_enabled() is True
        assert metal_b.is_extra_enabled() is True
        assert common._check_base_eligibility(global_config=gc, backend=metal_b, stage="tmpl")[0] is True
        assert common._check_base_eligibility(global_config=gc, backend=metal_b, stage="extra")[0] is True

        # Disabling TemplatePairStack via TC2_METAL_NATIVE_TMPL_STACK=0 MUST NOT disable ExtraMSA!
        monkeypatch.setenv("TC2_METAL_NATIVE_TMPL_STACK", "0")
        assert metal_b.is_aux_enabled() is False
        assert metal_b.is_extra_enabled() is True
        ok_tmpl, reason_tmpl, _ = common._check_base_eligibility(global_config=gc, backend=metal_b, stage="tmpl")
        ok_extra, reason_extra, _ = common._check_base_eligibility(global_config=gc, backend=metal_b, stage="extra")
        assert (ok_tmpl, reason_tmpl) == (False, "aux_disabled")
        assert (ok_extra, reason_extra) == (True, "ok")

        # Also decoupled when plugin caps only have evo_trunk_grad (0x8000) without CAP_M7_TEMPLATE_STACK.
        monkeypatch.delenv("TC2_METAL_NATIVE_TMPL_STACK", raising=False)
        with mock.patch.object(metal_b, "_probe_caps_v1", return_value=CAPS_GRAD_ONLY):
            assert metal_b.is_aux_enabled() is False
            assert metal_b.is_extra_enabled() is True
            assert common._check_base_eligibility(global_config=gc, backend=metal_b, stage="tmpl")[:2] == (False, "aux_disabled")
            assert common._check_base_eligibility(global_config=gc, backend=metal_b, stage="extra")[:2] == (True, "ok")

        # Disabling coarse trunk disables extra too.
        monkeypatch.setenv("AFM_METAL_DISABLE_COARSE", "1")
        assert metal_b.is_extra_enabled() is False
        monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)

    # CUDA Af2NativeBackend has no is_extra_enabled and still routes stage="extra" through is_aux_enabled().
    cuda_b = common.Af2NativeBackend()
    assert not hasattr(cuda_b, "is_extra_enabled")
    with (
        mock.patch.object(common, "_is_haiku_running_init", return_value=False),
        mock.patch.object(common, "get_current_haiku_frame", return_value=fake_frame),
        mock.patch.object(cuda_b, "is_available", return_value=True),
        mock.patch.object(cuda_b, "is_device_supported", return_value=(True, "ok")),
        mock.patch.object(cuda_b, "is_aux_enabled", return_value=False),
    ):
        assert common._check_base_eligibility(global_config=gc, backend=cuda_b, stage="extra")[:2] == (False, "aux_disabled")
    with (
        mock.patch.object(common, "_is_haiku_running_init", return_value=False),
        mock.patch.object(common, "get_current_haiku_frame", return_value=fake_frame),
        mock.patch.object(cuda_b, "is_available", return_value=True),
        mock.patch.object(cuda_b, "is_device_supported", return_value=(True, "ok")),
        mock.patch.object(cuda_b, "is_aux_enabled", return_value=True),
    ):
        assert common._check_base_eligibility(global_config=gc, backend=cuda_b, stage="extra")[:2] == (True, "ok")


# ---------------------------------------------------------------------------
# (d) af2.prepare_host_slabs unified Metal path & safeguards
# ---------------------------------------------------------------------------


def _make_metal_ready_context(metal_b):
    return (
        mock.patch.object(metal_b, "is_available", return_value=True),
        mock.patch.object(metal_b, "is_device_supported", return_value=(True, "ok")),
        mock.patch.object(metal_b, "_probe_caps_v1", return_value=CAPS_FBC8_V2),
        mock.patch.object(metal_b, "device_id", return_value="metal:0"),
    )


def test_prepare_host_slabs_metal_monomer_multimer_inference_config_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers import af2
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk
    from ariax_formers.metal import backend as mb
    from ariax_formers.plugins import _af2_common as common

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)

    b = mb.get_metal_af2_backend()
    b.clear_slab_cache()
    common.clear_af2_slab_caches()

    # 1. Monomer params (model_1_ptm layout: template_pair_stack/__layer_stack_no_state, no template_embedding_iteration)
    monomer_params = {
        f"{common._EVO_SCOPE}/outer_product_mean/layer_norm_input": {"scale": np.ones((12, 256), dtype=np.float32)},
        f"{common._EXTRA_SCOPE}/outer_product_mean/layer_norm_input": {"scale": np.ones((4, 256), dtype=np.float32)},
        (
            f"{common._TMPL_SCOPE}/single_template_embedding/"
            "template_pair_stack/__layer_stack_no_state/triangle_multiplication_outgoing"
        ): {"weights": np.ones((2, 64, 64), dtype=np.float32)},
    }
    p_avail, p_dev, p_caps, p_devid = _make_metal_ready_context(b)
    with (
        p_avail,
        p_dev,
        p_caps,
        p_devid,
        mock.patch.object(trunk, "pack_evoformer_weights", return_value=("evo16", "evo32")),
        mock.patch.object(trunk, "pack_extra_msa_weights", return_value=("ext16", "ext32")),
        mock.patch.object(tmpl, "pack_template_stack_weights", side_effect=AssertionError("monomer must not pack tmpl")),
    ):
        ok, slabs, pair_steps, extra_empty = af2.prepare_host_slabs(monomer_params, backend=b, strict=True)
    assert ok is True
    assert slabs is not None
    assert slabs.evo == ("evo16", "evo32")
    assert slabs.extra == ("ext16", "ext32")
    assert slabs.tmpl is None
    assert slabs.model_family == "monomer"
    assert pair_steps is None
    assert extra_empty is None

    # 2. Multimer params + empty extra_msa_mask inputs -> non-None extra_empty proof token + 3-tuple tmpl slab
    fake_jax, fake_jnp = _make_numeric_fake_jax(with_nn_relu=True)
    fake_jax.tree_util = SimpleNamespace(register_pytree_node=lambda *a, **kw: None)
    multimer_params = {
        f"{common._EVO_SCOPE}/outer_product_mean/layer_norm_input": {"scale": np.ones((12, 256), dtype=np.float32)},
        f"{common._EXTRA_SCOPE}/outer_product_mean/layer_norm_input": {"scale": np.ones((6, 256), dtype=np.float32)},
        f"{tmpl.DEFAULT_TMPL_PREFIX}/pair_transition/input_layer_norm": {"scale": np.ones((2, 64), dtype=np.float32)},
        f"{common._TMPL_SCOPE}/output_linear": {
            "weights": np.ones((64, 128), dtype=np.float32),
            "bias": np.zeros((128,), dtype=np.float32),
        },
    }
    inputs_empty = {"extra_msa_mask": np.zeros((4, 16), dtype=np.float32)}
    seen_num_blocks: list[tuple[str, int]] = []
    b.clear_slab_cache()
    p_avail, p_dev, p_caps, p_devid = _make_metal_ready_context(b)
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        p_avail,
        p_dev,
        p_caps,
        p_devid,
        mock.patch.object(
            trunk,
            "pack_evoformer_weights",
            side_effect=lambda p, **kw: seen_num_blocks.append(("evo", kw["num_blocks"])) or ("evo16", "evo32"),
        ),
        mock.patch.object(
            trunk,
            "pack_extra_msa_weights",
            side_effect=lambda p, **kw: seen_num_blocks.append(("extra", kw["num_blocks"])) or ("ext16", "ext32"),
        ),
        mock.patch.object(
            tmpl,
            "pack_template_stack_weights",
            side_effect=lambda p, **kw: seen_num_blocks.append(("tmpl", kw["num_blocks"])) or ("t16", "t32"),
        ),
    ):
        # 3. cfg=None with 12-block evo / 6-block extra / 2-block tmpl preserves Metal checkpoint inference (NOT 48/4/2).
        ok, slabs, pair_steps, extra_empty = af2.prepare_host_slabs(
            multimer_params, inputs_empty, cfg=None, backend=b
        )
        assert ok is True
        assert slabs is not None
        assert slabs.evo == ("evo16", "evo32")
        assert slabs.extra == ("ext16", "ext32")
        assert isinstance(slabs.tmpl, tuple) and len(slabs.tmpl) == 3
        assert pair_steps is None
        assert extra_empty is not None
        assert b.is_extra_mask_proven_empty(extra_empty) is True
        assert seen_num_blocks == [("evo", 12), ("tmpl", 2), ("extra", 6)]

        # 6. Cache hit on second call, and MetalAf2Backend.clear_slab_cache() invalidates cached Metal slabs!
        ok2, slabs2, _, _ = af2.prepare_host_slabs(multimer_params, inputs_empty, cfg=None, backend=b)
        assert ok2 is True and slabs2.evo == slabs.evo
        assert len(seen_num_blocks) == 3  # no repack on cache hit

        b.clear_slab_cache()
        ok3, slabs3, _, _ = af2.prepare_host_slabs(multimer_params, inputs_empty, cfg=None, backend=b)
        assert ok3 is True and slabs3 is not None
        assert len(seen_num_blocks) == 6  # repacked after clear_slab_cache()

        # 4. Full cfg.model config unwraps block counts properly (both dict and attribute style).
        seen_num_blocks.clear()
        b.clear_slab_cache()
        full_cfg = SimpleNamespace(
            model=SimpleNamespace(
                embeddings_and_evoformer=SimpleNamespace(
                    evoformer_num_block=10,
                    extra_msa_stack_num_block=3,
                    template=SimpleNamespace(
                        template_pair_stack=SimpleNamespace(num_block=1),
                    ),
                )
            )
        )
        assert common._extract_num_evo_blocks(full_cfg) == 10
        assert common._extract_num_extra_blocks(full_cfg) == 3
        assert common._extract_num_tmpl_blocks(full_cfg) == 1
        ok4, slabs4, _, _ = af2.prepare_host_slabs(multimer_params, cfg=full_cfg, backend=b)
        assert ok4 is True and slabs4 is not None
        assert seen_num_blocks == [("evo", 10), ("tmpl", 1), ("extra", 3)]

        # 5. All stages missing or failing (all slabs None) -> returns (False, None, None, None).
        res_empty = af2.prepare_host_slabs({"unrelated/scope": {"w": np.ones((2,))}}, backend=b)
        assert res_empty == (False, None, None, None)

        with mock.patch.object(b, "pack_evo_slab", return_value=None):
            res_failed = af2.prepare_host_slabs(
                {f"{common._EVO_SCOPE}/outer_product_mean/layer_norm_input": {"scale": np.ones((2, 256), dtype=np.float32)}},
                backend=b,
            )
            assert res_failed == (False, None, None, None)


# ---------------------------------------------------------------------------
# (e) Traced Af2NativeBackend.pack_pair_step_slabs fails open when _jaxlib_needs_align_pad()
# ---------------------------------------------------------------------------


def test_pack_pair_step_slabs_traced_align_pad_fails_open() -> None:
    from ariax_formers.plugins import _af2_common as common

    class _Tracer:
        def __init__(self, shape=(2, 4)):
            self.shape = shape

        def __getitem__(self, idx):
            return _Tracer(self.shape[1:])

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.stack = lambda xs, axis=0: ("stacked", list(xs), axis)
    fake_jax = types.ModuleType("jax")
    fake_jax.core = SimpleNamespace(Tracer=_Tracer)
    fake_jax.numpy = fake_jnp

    def _make_pair_params(leaf_factory):
        return {
            f"{common._EVO_SCOPE}/triangle_multiplication_outgoing/w": leaf_factory(),
            f"{common._EVO_SCOPE}/triangle_multiplication_incoming/w": leaf_factory(),
            f"{common._EVO_SCOPE}/triangle_attention_starting_node/w": leaf_factory(),
            f"{common._EVO_SCOPE}/triangle_attention_ending_node/w": leaf_factory(),
        }

    traced_params = _make_pair_params(lambda: _Tracer((2, 4)))
    concrete_params = _make_pair_params(lambda: np.ones((2, 4), dtype=np.float32))
    cuda_b = common.Af2NativeBackend()

    # When params contain a tracer and _jaxlib_needs_align_pad() is True -> fail open (None) without packing.
    ops_pad = SimpleNamespace(
        _jaxlib_needs_align_pad=lambda: True,
        pack_evoformer_weight_slab=mock.MagicMock(side_effect=AssertionError("must not pack misaligned traced slabs")),
    )
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(cuda_b, "_trunk_ops", return_value=ops_pad),
    ):
        assert cuda_b.pack_pair_step_slabs(traced_params, num_blocks=2) is None
        assert ops_pad.pack_evoformer_weight_slab.call_count == 0

    # When _jaxlib_needs_align_pad() is False -> traced params still pack normally.
    ops_nopad = SimpleNamespace(
        _jaxlib_needs_align_pad=lambda: False,
        pack_evoformer_weight_slab=mock.MagicMock(side_effect=["blk0", "blk1"]),
    )
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(cuda_b, "_trunk_ops", return_value=ops_nopad),
    ):
        res = cuda_b.pack_pair_step_slabs(traced_params, num_blocks=2)
        assert res == ("stacked", ["blk0", "blk1"], 0)
        assert ops_nopad.pack_evoformer_weight_slab.call_count == 2

    # When params are concrete (non-traced) and _jaxlib_needs_align_pad() is True -> still packs normally.
    ops_concrete = SimpleNamespace(
        _jaxlib_needs_align_pad=lambda: True,
        pack_evoformer_weight_slab=mock.MagicMock(side_effect=["c0", "c1"]),
    )
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(cuda_b, "_trunk_ops", return_value=ops_concrete),
    ):
        res_c = cuda_b.pack_pair_step_slabs(concrete_params, num_blocks=2)
        assert res_c == ("stacked", ["c0", "c1"], 0)
        assert ops_concrete.pack_evoformer_weight_slab.call_count == 2

    # Closed-over concrete weights inside an active JIT trace fail open on jaxlib < 0.6.2 (Audit #1).
    ops_trace_pad = SimpleNamespace(
        _jaxlib_needs_align_pad=lambda: True,
        pack_evoformer_weight_slab=mock.MagicMock(
            side_effect=AssertionError("must not pack closed-over slabs in active JIT trace on jaxlib < 0.6.2")
        ),
    )
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(common, "_in_active_jax_trace", return_value=True),
        mock.patch.object(cuda_b, "_trunk_ops", return_value=ops_trace_pad),
    ):
        assert cuda_b.pack_pair_step_slabs(concrete_params, num_blocks=2) is None
        assert ops_trace_pad.pack_evoformer_weight_slab.call_count == 0

    ops_trace_nopad = SimpleNamespace(
        _jaxlib_needs_align_pad=lambda: False,
        pack_evoformer_weight_slab=mock.MagicMock(side_effect=["t0", "t1"]),
    )
    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(common, "_in_active_jax_trace", return_value=True),
        mock.patch.object(cuda_b, "_trunk_ops", return_value=ops_trace_nopad),
    ):
        res_t = cuda_b.pack_pair_step_slabs(concrete_params, num_blocks=2)
        assert res_t == ("stacked", ["t0", "t1"], 0)
        assert ops_trace_nopad.pack_evoformer_weight_slab.call_count == 2


# ---------------------------------------------------------------------------
# (f) Staged frozen-weight guard on Metal multimer template tail projections (Audit #3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skip_all_dropout", [True, False])
def test_multimer_template_tail_frozen_weight_guard_cpu_spy(
    monkeypatch: pytest.MonkeyPatch,
    skip_all_dropout: bool,
) -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("TC2_METAL_NATIVE_TMPL_STACK", raising=False)

    fake_jax, fake_jnp = _make_numeric_fake_jax(with_nn_relu=True)
    rng = np.random.default_rng(350 + int(skip_all_dropout))
    raw_acts = rng.normal(size=(2, 4, 4, 64)).astype(np.float32)
    raw_w = rng.normal(scale=0.2, size=(64, 128)).astype(np.float32)
    raw_b = rng.normal(scale=0.2, size=(128,)).astype(np.float32)

    tmpl_acts = _Bf16Array(raw_acts, "bfloat16")
    out_w = _Bf16Array(raw_w, "bfloat16")
    out_b = _Bf16Array(raw_b, "bfloat16")
    bf16_slab = _Bf16Array(np.zeros((2 * tmpl.BF16_BLOCK_STRIDE,), dtype=np.float32), "bfloat16")
    f32_slab = np.zeros((2 * tmpl.F32_BLOCK_STRIDE + 2 * tmpl.C_T,), dtype=np.float32)
    tmpl_slab = (bf16_slab, f32_slab, (out_w, out_b))

    b = mb.get_metal_af2_backend()
    gc = {"bfloat16": True, "use_cueq": False}
    tmpl_cfg = _make_tmpl_cfg(num_block=2)
    pad_2d = np.ones((4, 4), dtype=np.float32)
    seq_mask = np.ones((4,), dtype=np.float32)
    expected = _reference_multimer_template_tail(raw_acts, raw_w, raw_b)

    with (
        mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        mock.patch.object(b, "is_available", return_value=True),
        mock.patch.object(tmpl, "pack_template_rng_keys", return_value=(np.zeros((2, 20, 2), dtype=np.uint32), None)),
        mock.patch.object(tmpl, "metal_template_pair_stack", side_effect=lambda act_i, *a, **kw: act_i),
        mock.patch.object(trunk, "_guard_frozen_weight_slab", wraps=trunk._guard_frozen_weight_slab) as spy_guard,
    ):
        out_unproven = b.try_run_native_template_stack(
            tmpl_acts,
            seq_mask,
            pad_2d,
            template_config=tmpl_cfg,
            global_config=gc,
            safe_key=_SpySafeKey(),
            use_dropout=not skip_all_dropout,
            skip_all_dropout=skip_all_dropout,
            prepacked_slab=tmpl_slab,
            caps=CAPS_FBC8_V2,
            weights_proven_frozen=False,
        )
        assert isinstance(out_unproven, _Bf16Array)
        np.testing.assert_array_equal(out_unproven.data, expected)
        guarded_objs = [call.args[0] for call in spy_guard.call_args_list]
        assert guarded_objs == [out_w, out_b]

        spy_guard.reset_mock()
        out_proven = b.try_run_native_template_stack(
            tmpl_acts,
            seq_mask,
            pad_2d,
            template_config=tmpl_cfg,
            global_config=gc,
            safe_key=_SpySafeKey(),
            use_dropout=not skip_all_dropout,
            skip_all_dropout=skip_all_dropout,
            prepacked_slab=tmpl_slab,
            caps=CAPS_FBC8_V2,
            weights_proven_frozen=True,
        )
        assert isinstance(out_proven, _Bf16Array)
        np.testing.assert_array_equal(out_proven.data, expected)
        assert spy_guard.call_count == 0


def test_multimer_template_tail_frozen_weight_guard_staged_jax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import backend as mb

    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_METAL_DISABLE_COARSE", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("TC2_METAL_NATIVE_TMPL_STACK", raising=False)

    rng = np.random.default_rng(355)
    acts = jnp.asarray(rng.normal(size=(2, 4, 4, 64)).astype(np.float32), dtype=jnp.bfloat16)
    out_w = jnp.asarray(rng.normal(scale=0.2, size=(64, 128)).astype(np.float32), dtype=jnp.bfloat16)
    out_b = jnp.asarray(rng.normal(scale=0.2, size=(128,)).astype(np.float32), dtype=jnp.bfloat16)
    bf16_slab = jnp.zeros((2 * tmpl.BF16_BLOCK_STRIDE,), dtype=jnp.bfloat16)
    f32_slab = jnp.zeros((2 * tmpl.F32_BLOCK_STRIDE + 2 * tmpl.C_T,), dtype=jnp.float32)
    pad_2d = jnp.ones((4, 4), dtype=jnp.float32)
    seq_mask = jnp.ones((4,), dtype=jnp.float32)

    b = mb.get_metal_af2_backend()
    gc = {"bfloat16": True, "use_cueq": False}
    tmpl_cfg = _make_tmpl_cfg(num_block=2)

    def _run_loss(a, w, bias, *, frozen: bool):
        res = b.try_run_native_template_stack(
            a,
            seq_mask,
            pad_2d,
            template_config=tmpl_cfg,
            global_config=gc,
            safe_key=None,
            use_dropout=False,
            skip_all_dropout=True,
            prepacked_slab=(bf16_slab, f32_slab, (w, bias)),
            caps=CAPS_FBC8_V2,
            weights_proven_frozen=frozen,
        )
        assert res is not None
        return jnp.sum(res.astype(jnp.float32))

    with (
        mock.patch.object(b, "is_available", return_value=True),
        mock.patch.object(b, "template_stack", side_effect=lambda act_i, *a, **kw: act_i),
    ):
        with pytest.raises(ValueError, match="frozen weight slabs"):
            jax.grad(jax.jit(lambda w: _run_loss(acts, w, out_b, frozen=False)))(out_w)

        with pytest.raises(ValueError, match="frozen weight slabs"):
            jax.grad(jax.jit(lambda bias: _run_loss(acts, out_w, bias, frozen=False)))(out_b)

        val, grad_acts = jax.jit(
            jax.value_and_grad(lambda a, w, bias: _run_loss(a, w, bias, frozen=False), argnums=0)
        )(acts, out_w, out_b)
        assert np.isfinite(float(val))
        assert tuple(grad_acts.shape) == (2, 4, 4, 64)

        grad_w, grad_b = jax.grad(
            jax.jit(lambda w, bias: _run_loss(acts, w, bias, frozen=True)),
            argnums=(0, 1),
        )(out_w, out_b)
        assert tuple(grad_w.shape) == (64, 128)
        assert tuple(grad_b.shape) == (128,)
