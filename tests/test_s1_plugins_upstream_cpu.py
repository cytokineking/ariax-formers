# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for Sprint-1 S1-D plugin fixes (zero GPU required)."""
from __future__ import annotations

import enum
import math
import sys
import types
from typing import Any

import numpy as np
import pytest

from ariax_formers.plugins import (
    boltz2 as boltz2_plugin,
    esmfold2 as esmfold2_plugin,
    openfold3 as of3_plugin,
    protenix as protenix_plugin,
)
from ariax_formers.plugins._af2_common import (
    Af2NativeBackend,
    _detect_host_extra_mask_empty,
    _ensure_run_model_apply_wrapped,
    _is_concrete_all_zero,
    get_af2_native_dims_telemetry,
    override_af2_backend,
    reset_af2_native_dims_telemetry,
)


def _require_torch():
    torch = pytest.importorskip("torch")
    from ariax_formers.torch import ops as torch_ops
    from ariax_formers.torch.ops import OpFlag
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    return torch, torch.nn, torch.nn.functional, torch_ops, OpFlag, TorchWeightSlabCache


# ---------------------------------------------------------------------------
# 1. Sequential while_loop PRNG parity (+ flat scan compatibility) in JAX
# ---------------------------------------------------------------------------


class _DummyAf2Backend(Af2NativeBackend):
    def is_native_enabled(self) -> bool:
        return True

    def is_cuda_backend(self) -> bool:
        return True

    def arch_id(self) -> int:
        return 90

    def device_id(self) -> int:
        return 0

    def pack_evo_slab(self, params, *, num_blocks: int):
        import jax.numpy as jnp

        return jnp.zeros((1,), dtype=jnp.uint8)

    def pack_tmpl_slab(self, params, *, num_blocks: int, model_family=None):
        return None

    def pack_extra_slab(self, params, *, num_blocks: int):
        return None

    def pack_sm_slab(self, params, *, model_family=None):
        return None

    def issue_extra_mask_proven_empty(self):
        return True

    def is_extra_mask_proven_empty(self, token):
        return bool(token)


def _make_key_capture_runner(num_recycle: int, *, sequential_while: bool, record_cb: list[np.ndarray] | None = None):
    import jax
    import jax.numpy as jnp

    class _Cfg:
        class model:
            pass

    _Cfg.model.num_recycle = num_recycle
    _Cfg.model.global_config = {"bfloat16": True}
    _Cfg.global_config = {"use_dgram": False}

    class _Runner:
        def __init__(self) -> None:
            self.config = _Cfg()
            self.mode: tuple[str, ...] = ()

            def _apply_fn(params, key, feat):
                del params
                kd = jax.random.key_data(key) if hasattr(jax.random, "key_data") else key
                if record_cb is not None:
                    jax.debug.callback(lambda x: record_cb.append(np.asarray(x, dtype=np.uint32)), kd)
                k_val = kd.astype(jnp.float32)
                return {
                    "prev": {
                        "prev_msa_first_row": feat["prev"]["prev_msa_first_row"],
                        "prev_pair": feat["prev"]["prev_pair"] + jnp.mean(k_val),
                        "prev_pos": feat["prev"]["prev_pos"],
                    },
                    "key_data": kd,
                }

            self.apply_fn = jax.jit(_apply_fn)

            if sequential_while:
                def _apply(params, key, feat):
                    prev = feat["prev"]
                    n_rec = self.config.model.num_recycle
                    if n_rec:
                        def body(carry):
                            i, pv, k, ks = carry
                            k, sk = jax.random.split(k)
                            out = self.apply_fn(params, sk, {**feat, "prev": pv})
                            return i + 1, jax.lax.stop_gradient(out["prev"]), k, ks.at[i].set(out["key_data"])

                        init_ks = jnp.zeros((n_rec, 2), dtype=jnp.uint32)
                        _, prev_f, k_f, ks_f = jax.lax.while_loop(
                            lambda c: c[0] < n_rec,
                            body,
                            (0, prev, key, init_ks),
                        )
                        out_f = self.apply_fn(params, k_f, {**feat, "prev": prev_f})
                        return {**out_f, "all_keys": jnp.concatenate([ks_f, out_f["key_data"][None]], axis=0)}
                    out_f = self.apply_fn(params, key, feat)
                    return {**out_f, "all_keys": out_f["key_data"][None]}
            else:
                def _apply(params, key, feat):
                    prev = feat["prev"]
                    if self.config.model.num_recycle:
                        def loop(pv, sub_key):
                            out = self.apply_fn(params, sub_key, {**feat, "prev": pv})
                            return jax.lax.stop_gradient(out["prev"]), out

                        keys = jax.random.split(key, self.config.model.num_recycle + 1)
                        _, o = jax.lax.scan(loop, prev, keys)
                        res = jax.tree_util.tree_map(lambda x: x[-1], o)
                        return {**res, "all_keys": o["key_data"]}
                    out_f = self.apply_fn(params, key, feat)
                    return {**out_f, "all_keys": out_f["key_data"][None]}

            self.apply = jax.jit(_apply)

    return _Runner()


def _make_jax_dummy_inputs(jnp):
    params = {"alphafold/alphafold_iteration/evoformer/evoformer_iteration/triangle_multiplication_outgoing": {"w": jnp.ones((1,))}}
    feat = {
        "aatype": jnp.zeros((4,), dtype=jnp.int32),
        "msa_feat": jnp.zeros((2, 4, 49), dtype=jnp.float32),
        "prev": {
            "prev_msa_first_row": jnp.zeros((4, 256), dtype=jnp.float32),
            "prev_pair": jnp.zeros((4, 4, 128), dtype=jnp.float32),
            "prev_pos": jnp.zeros((4, 37, 3), dtype=jnp.float32),
        },
    }
    return params, feat


@pytest.mark.parametrize("num_recycle", [0, 1, 2, 3])
def test_stopped_recycle_unroll_matches_while_loop_sequential_prng_bitwise(num_recycle: int):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    stock_runner = _make_key_capture_runner(num_recycle, sequential_while=True)
    seen_keys: list[np.ndarray] = []
    patched_runner = _make_key_capture_runner(num_recycle, sequential_while=True, record_cb=seen_keys)
    params, feat = _make_jax_dummy_inputs(jnp)
    root_key = jax.random.PRNGKey(12345)

    ref_keys = np.asarray(stock_runner.apply(params, root_key, feat)["all_keys"], dtype=np.uint32)
    cur = root_key
    expected_seq: list[np.ndarray] = []
    for _ in range(num_recycle):
        cur, sub = jax.random.split(cur)
        expected_seq.append(np.asarray(jax.random.key_data(sub), dtype=np.uint32))
    expected_seq.append(np.asarray(jax.random.key_data(cur), dtype=np.uint32))
    assert np.array_equal(ref_keys, np.stack(expected_seq, axis=0))

    with override_af2_backend(_DummyAf2Backend()):
        _ensure_run_model_apply_wrapped(patched_runner, plugin_name="bindcraft2", strict=False)
        out = patched_runner.apply(params, root_key, feat)
        jax.block_until_ready(out)
        jax.effects_barrier()
    assert len(seen_keys) == num_recycle + 1
    assert np.array_equal(np.stack(seen_keys, axis=0), ref_keys)


@pytest.mark.parametrize("num_recycle", [0, 1, 2, 3])
def test_stopped_recycle_unroll_preserves_flat_scan_bc2_v1_keys(num_recycle: int):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    stock_runner = _make_key_capture_runner(num_recycle, sequential_while=False)
    seen_keys: list[np.ndarray] = []
    patched_runner = _make_key_capture_runner(num_recycle, sequential_while=False, record_cb=seen_keys)
    params, feat = _make_jax_dummy_inputs(jnp)
    root_key = jax.random.PRNGKey(999)

    ref_keys = np.asarray(stock_runner.apply(params, root_key, feat)["all_keys"], dtype=np.uint32)
    with override_af2_backend(_DummyAf2Backend()):
        _ensure_run_model_apply_wrapped(patched_runner, plugin_name="bindcraft2", strict=False)
        out = patched_runner.apply(params, root_key, feat)
        jax.block_until_ready(out)
        jax.effects_barrier()
    assert len(seen_keys) == num_recycle + 1
    assert np.array_equal(np.stack(seen_keys, axis=0), ref_keys)


# ---------------------------------------------------------------------------
# 2. af2mono rank-3 extra_msa_mask empty detection + realized dims telemetry
# ---------------------------------------------------------------------------


def test_detect_host_extra_mask_empty_rank2_rank3_rank4_and_traced():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    be = _DummyAf2Backend()

    # Rank-2 (E, L)
    assert _detect_host_extra_mask_empty({"extra_msa_mask": np.zeros((0, 16), np.float32)}, None, be) is True
    assert _detect_host_extra_mask_empty({"extra_msa_mask": np.zeros((4, 16), np.float32)}, None, be) is True
    em_r2_tail = np.zeros((4, 16), np.float32)
    em_r2_tail[3, 0] = 1.0
    assert _detect_host_extra_mask_empty(
        {"extra_msa_mask": em_r2_tail}, {"embeddings_and_evoformer": {"num_extra_msa": 2}}, be
    ) is True
    assert _detect_host_extra_mask_empty(
        {"extra_msa_mask": em_r2_tail}, {"embeddings_and_evoformer": {"num_extra_msa": 4}}, be
    ) is None

    # Rank-3 (R, 1, L) monomer empty detection
    assert _detect_host_extra_mask_empty({"extra_msa_mask": np.zeros((4, 1, 16), np.float32)}, None, be) is True
    assert _detect_host_extra_mask_empty({"extra_msa_mask": np.zeros((4, 0, 16), np.float32)}, None, be) is True
    assert _is_concrete_all_zero(np.zeros((4, 0, 16), np.float32)) is True

    # Regression: num_extra=2 < R=4 with recycle 3 nonzero MUST NOT false-positive!
    em_r3_rec3 = np.zeros((4, 1, 16), np.float32)
    em_r3_rec3[3, 0, 5] = 1.0
    assert _detect_host_extra_mask_empty(
        {"extra_msa_mask": em_r3_rec3}, {"embeddings_and_evoformer": {"num_extra_msa": 2}}, be
    ) is None

    # Rank-3 (R, 4, L) with num_extra=2 slicing axis -2 (NOT axis 0!)
    em_r3_tail = np.zeros((4, 4, 16), np.float32)
    em_r3_tail[:, 2:, :] = 1.0
    assert _detect_host_extra_mask_empty(
        {"extra_msa_mask": em_r3_tail}, {"embeddings_and_evoformer": {"num_extra_msa": 2}}, be
    ) is True
    assert _detect_host_extra_mask_empty(
        {"extra_msa_mask": em_r3_tail}, {"embeddings_and_evoformer": {"num_extra_msa": 3}}, be
    ) is None

    # Rank-4 (B, R, E, L)
    em_r4 = np.zeros((2, 3, 4, 8), np.float32)
    em_r4[:, :, 3, :] = 1.0
    assert _detect_host_extra_mask_empty(
        {"extra_msa_mask": em_r4}, {"embeddings_and_evoformer": {"num_extra_msa": 3}}, be
    ) is True
    assert _detect_host_extra_mask_empty({"extra_msa_mask": np.zeros((2, 3, 0, 8), np.float32)}, None, be) is True

    # Inside jax.jit: static zero-length (R, 0, L) returns True; nonzero-size tracer returns None (zero host sync!)
    out_empty_tr: list[Any] = []
    out_live_tr: list[Any] = []
    jax.jit(lambda x: out_empty_tr.append(_detect_host_extra_mask_empty({"extra_msa_mask": x}, None, be)) or x)(
        jnp.zeros((4, 0, 8), dtype=jnp.float32)
    )
    jax.jit(lambda x: out_live_tr.append(_detect_host_extra_mask_empty({"extra_msa_mask": x}, None, be)) or x)(
        jnp.zeros((4, 1, 8), dtype=jnp.float32)
    )
    assert out_empty_tr == [True]
    assert out_live_tr == [None]


def test_af2_native_dims_telemetry_tracks_monomer_template_row():
    from ariax_formers.plugins._af2_common import _record_af2_native_dims

    reset_af2_native_dims_telemetry()
    _record_af2_native_dims("evo", n_msa=129, l_dim=457, n_extra=0)
    _record_af2_native_dims("extra", n_msa=0, l_dim=457, n_extra=1)
    snap = get_af2_native_dims_telemetry()
    assert snap["last"]["evo"] == (129, 457, 0)
    assert snap["last"]["extra"] == (0, 457, 1)
    assert snap["counts"]["evo"] == 1
    assert snap["unique"]["evo"] == [(129, 457, 0)]
    reset_af2_native_dims_telemetry()
    assert get_af2_native_dims_telemetry()["counts"] == {}


# ---------------------------------------------------------------------------
# PyTorch fixture builder (lazy import so JAX-only venv collects cleanly)
# ---------------------------------------------------------------------------


def _build_torch_fixtures():
    torch, nn, F, torch_ops, OpFlag, TorchWeightSlabCache = _require_torch()

    class _LN(nn.Module):
        def __init__(self, c: int, offset: bool = True, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(c))
            self.bias = nn.Parameter(torch.zeros(c)) if offset else None

        def forward(self, x):
            return F.layer_norm(
                x.float(),
                (x.shape[-1],),
                self.weight.float(),
                None if self.bias is None else self.bias.float(),
                self.eps,
            ).to(x.dtype)

    class _TriMulStd(nn.Module):
        def __init__(self, c_z: int, outgoing: bool):
            super().__init__()
            self.outgoing = outgoing
            self.layer_norm_in = _LN(c_z)
            self.layer_norm_out = _LN(c_z)
            self.linear_a_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_a_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_z = nn.Linear(c_z, c_z, bias=False)
            self.linear_g = nn.Linear(c_z, c_z, bias=False)

        def forward(self, z, mask):
            zf = self.layer_norm_in(z).float()
            pm = mask.float().unsqueeze(-1)
            a = F.linear(zf, self.linear_a_p.weight.float()) * torch.sigmoid(F.linear(zf, self.linear_a_g.weight.float())) * pm
            b = F.linear(zf, self.linear_b_p.weight.float()) * torch.sigmoid(F.linear(zf, self.linear_b_g.weight.float())) * pm
            tri = torch.einsum("...ikc,...jkc->...ijc", a, b) if self.outgoing else torch.einsum("...kic,...kjc->...ijc", a, b)
            tri = self.layer_norm_out(tri).float()
            return (F.linear(tri, self.linear_z.weight.float()) * torch.sigmoid(F.linear(zf, self.linear_g.weight.float()))).to(z.dtype)

    class _TriAttnProtenix(nn.Module):
        def __init__(self, c_z: int, h: int, d: int, ending: bool):
            super().__init__()
            self.ending = ending
            self.h = h
            self.d = d
            self.layer_norm = _LN(c_z)
            self.linear = nn.Linear(c_z, h, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

        def forward(self, z, mask):
            zw = z.transpose(-3, -2) if self.ending else z
            pm = mask.float().transpose(-2, -1) if self.ending else mask.float()
            zf = self.layer_norm(zw).float()
            lead = zf.shape[:-3]
            L = zf.shape[-2]
            q = F.linear(zf, self.mha.linear_q.weight.float()).reshape(*lead, L, L, self.h, self.d)
            k = F.linear(zf, self.mha.linear_k.weight.float()).reshape(*lead, L, L, self.h, self.d)
            v = F.linear(zf, self.mha.linear_v.weight.float()).reshape(*lead, L, L, self.h, self.d)
            g = torch.sigmoid(F.linear(zf, self.mha.linear_g.weight.float())).reshape(*lead, L, L, self.h, self.d)
            b = F.linear(zf, self.linear.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (1.0 / math.sqrt(self.d)) + b.unsqueeze(-4)
            logits = logits + (1.0 - pm.unsqueeze(-2).unsqueeze(-2)) * -1e9
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g).reshape(*lead, L, L, self.h * self.d)
            out = F.linear(out, self.mha.linear_o.weight.float())
            return (out.transpose(-3, -2) if self.ending else out).to(z.dtype)

    class _APBProtenix(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int):
            super().__init__()
            self.h = h
            self.d = d
            self.layernorm_a = _LN(c_s)
            self.layernorm_z = _LN(c_z)
            self.linear_nobias_z = nn.Linear(c_z, h, bias=False)
            self.attention = nn.Module()
            self.attention.linear_q = nn.Linear(c_s, h * d, bias=True)
            self.attention.linear_k = nn.Linear(c_s, h * d, bias=False)
            self.attention.linear_v = nn.Linear(c_s, h * d, bias=False)
            self.attention.linear_g = nn.Linear(c_s, h * d, bias=False)
            self.attention.linear_o = nn.Linear(h * d, c_s, bias=False)

        def forward(self, s, z, seq_mask):
            sf = self.layernorm_a(s).float()
            zf = self.layernorm_z(z).float()
            lead = sf.shape[:-2]
            L = sf.shape[-2]
            q = F.linear(sf, self.attention.linear_q.weight.float(), self.attention.linear_q.bias.float()).reshape(*lead, L, self.h, self.d)
            k = F.linear(sf, self.attention.linear_k.weight.float()).reshape(*lead, L, self.h, self.d)
            v = F.linear(sf, self.attention.linear_v.weight.float()).reshape(*lead, L, self.h, self.d)
            g = torch.sigmoid(F.linear(sf, self.attention.linear_g.weight.float())).reshape(*lead, L, self.h, self.d)
            b = F.linear(zf, self.linear_nobias_z.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (1.0 / math.sqrt(self.d)) + b
            logits = logits + (1.0 - seq_mask.float().unsqueeze(-2).unsqueeze(-2)) * -1e9
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, L, self.h * self.d)
            return F.linear(out, self.attention.linear_o.weight.float()).to(s.dtype)

    class _ProtenixTransition(nn.Module):
        def __init__(self, c: int, n: int = 2):
            super().__init__()
            self.layernorm1 = _LN(c)
            self.linear_no_bias_a = nn.Linear(c, n * c, bias=False)
            self.linear_no_bias_b = nn.Linear(c, n * c, bias=False)
            self.linear_no_bias = nn.Linear(n * c, c, bias=False)

        def forward(self, x):
            xf = self.layernorm1(x).float()
            return F.linear(
                F.silu(F.linear(xf, self.linear_no_bias_a.weight.float())) * F.linear(xf, self.linear_no_bias_b.weight.float()),
                self.linear_no_bias.weight.float(),
            ).to(x.dtype)

    class _Linear123SwiGLU(nn.Module):
        def __init__(self, c: int, h: int):
            super().__init__()
            self.norm = _LN(c)
            self.linear_1 = nn.Linear(c, h, bias=False)
            self.linear_2 = nn.Linear(c, h, bias=False)
            self.linear_3 = nn.Linear(h, c, bias=False)

        def forward(self, x):
            xf = self.norm(x).float()
            return F.linear(
                F.silu(F.linear(xf, self.linear_1.weight.float())) * F.linear(xf, self.linear_2.weight.float()),
                self.linear_3.weight.float(),
            ).to(x.dtype)

    class _OF3SwiGLUTransition(nn.Module):
        def __init__(self, c: int, h: int):
            super().__init__()
            self.layer_norm = _LN(c)
            self.swiglu = nn.Module()
            self.swiglu.linear_a = nn.Linear(c, h, bias=False)
            self.swiglu.linear_b = nn.Linear(c, h, bias=False)
            self.linear_out = nn.Linear(h, c, bias=False)

        def forward(self, x):
            xf = self.layer_norm(x).float()
            return F.linear(
                F.silu(F.linear(xf, self.swiglu.linear_a.weight.float())) * F.linear(xf, self.swiglu.linear_b.weight.float()),
                self.linear_out.weight.float(),
            ).to(x.dtype)

    class _BoltzFusedFc1Transition(nn.Module):
        def __init__(self, c: int, h: int):
            super().__init__()
            self.norm = _LN(c)
            self.fc1 = nn.Linear(c, 2 * h, bias=False)
            self.fc2 = nn.Linear(h, c, bias=False)

        def forward(self, x):
            xf = self.norm(x).float()
            a, b = F.linear(xf, self.fc1.weight.float()).chunk(2, dim=-1)
            return F.linear(F.silu(a) * b, self.fc2.weight.float()).to(x.dtype)

    class _LlamaW123Transition(nn.Module):
        def __init__(self, c: int, h: int):
            super().__init__()
            self.norm = _LN(c)
            self.w1 = nn.Linear(c, h, bias=False)
            self.w2 = nn.Linear(h, c, bias=False)
            self.w3 = nn.Linear(c, h, bias=False)

    class _ESMFold2FFNTransition(nn.Module):
        def __init__(self, c: int, h: int):
            super().__init__()
            self.norm = _LN(c)
            self.ffn = nn.Module()
            self.ffn.w12 = nn.Linear(c, 2 * h, bias=False)
            self.ffn.w3 = nn.Linear(h, c, bias=False)

        def forward(self, x):
            xf = self.norm(x).float()
            a, b = F.linear(xf, self.ffn.w12.weight.float()).chunk(2, dim=-1)
            return F.linear(F.silu(a) * b, self.ffn.w3.weight.float()).to(x.dtype)

    class _ReLULinear12(nn.Module):
        def __init__(self, c: int, h: int):
            super().__init__()
            self.norm = _LN(c)
            self.linear_1 = nn.Linear(c, h, bias=False)
            self.linear_2 = nn.Linear(h, c, bias=False)

    class _ESMFold2TriMulWrapper(nn.Module):
        def __init__(self, c_z: int, outgoing: bool):
            super().__init__()
            eng = nn.Module()
            eng.outgoing = outgoing
            eng.norm_start = _LN(c_z)
            eng.norm_mix = _LN(c_z)
            eng.proj_bundle = nn.Linear(c_z, 4 * c_z, bias=False)
            eng.proj_emit = nn.Linear(c_z, c_z, bias=False)
            eng.proj_gate = nn.Linear(c_z, c_z, bias=False)
            self._engine = eng

        def forward(self, z, mask):
            e = self._engine
            zf = e.norm_start(z).float()
            pm = mask.float().unsqueeze(-1)
            pa, pb, ga, gb = F.linear(zf, e.proj_bundle.weight.float()).chunk(4, dim=-1)
            a = pa * torch.sigmoid(ga) * pm
            b = pb * torch.sigmoid(gb) * pm
            tri = torch.einsum("...ikc,...jkc->...ijc", a, b) if e.outgoing else torch.einsum("...kic,...kjc->...ijc", a, b)
            tri = e.norm_mix(tri).float()
            return (F.linear(tri, e.proj_emit.weight.float()) * torch.sigmoid(F.linear(zf, e.proj_gate.weight.float()))).to(z.dtype)

    class _RealProtenixBlock(nn.Module):
        def __init__(self, c_z: int = 128, c_s: int = 384, h_tri: int = 4, d_tri: int = 32, h_s: int = 16, d_s: int = 24):
            super().__init__()
            self.tri_mul_out = _TriMulStd(c_z, outgoing=True)
            self.tri_mul_in = _TriMulStd(c_z, outgoing=False)
            self.tri_att_start = _TriAttnProtenix(c_z, h_tri, d_tri, ending=False)
            self.tri_att_end = _TriAttnProtenix(c_z, h_tri, d_tri, ending=True)
            self.pair_transition = _ProtenixTransition(c_z, n=2)
            self.c_s = c_s
            if c_s > 0:
                self.attention_pair_bias = _APBProtenix(c_s, c_z, h_s, d_s)
                self.single_transition = _ProtenixTransition(c_s, n=2)

        def forward(self, s, z, pair_mask, **kwargs):
            del kwargs
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            z = z + self.tri_att_start(z, pm)
            z = z + self.tri_att_end(z, pm)
            z = z + self.pair_transition(z)
            if self.c_s > 0:
                sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device)
                s = s + self.attention_pair_bias(s, z, sm)
                s = s + self.single_transition(s)
            return s, z

    class _RealProtenixPairformerStack(nn.Module):
        def __init__(self, n_blocks: int = 1, c_z: int = 128, c_s: int = 384, h_tri: int = 4, d_tri: int = 32):
            super().__init__()
            self.blocks = nn.ModuleList([_RealProtenixBlock(c_z, c_s, h_tri, d_tri) for _ in range(n_blocks)])

        def forward(self, s, z, pair_mask, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None):
            del triangle_multiplicative, triangle_attention, inplace_safe, chunk_size
            if s is None:
                return None, z + 1.0
            for blk in self.blocks:
                s, z = blk(s, z, pair_mask)
            return s, z

    class _RealProtenixMSAModule(nn.Module):
        def __init__(self, n_blocks: int = 2):
            super().__init__()
            blks = []
            for i in range(n_blocks):
                is_last = i + 1 == n_blocks
                b = nn.Module()
                b.is_last_block = is_last
                opm = nn.Module()
                opm.layer_norm = _LN(64)
                opm.linear_1 = nn.Linear(64, 8, bias=False)
                opm.linear_2 = nn.Linear(64, 8, bias=False)
                opm.linear_out = nn.Linear(64, 128, bias=True)
                nn.init.normal_(opm.linear_out.bias, std=0.1)
                b.outer_product_mean_msa = opm
                if not is_last:
                    ms = nn.Module()
                    pwa = nn.Module()
                    pwa.layernorm_m = _LN(64)
                    pwa.layernorm_z = _LN(128)
                    pwa.linear_no_bias_z = nn.Linear(128, 8, bias=False)
                    pwa.linear_no_bias_mv = nn.Linear(64, 64, bias=False)
                    pwa.linear_no_bias_mg = nn.Linear(64, 64, bias=False)
                    pwa.linear_no_bias_out = nn.Linear(64, 64, bias=False)
                    ms.msa_pair_weighted_averaging = pwa
                    ms.transition_m = _ProtenixTransition(64, n=2)
                    b.msa_stack = ms
                b.pair_stack = _RealProtenixBlock(c_z=128, c_s=0)
                blks.append(b)
            self.blocks = nn.ModuleList(blks)

        def forward(self, input_feature_dict, z, s_inputs=None, pair_mask=None):
            del input_feature_dict, s_inputs, pair_mask
            return z + 2.0

    class _RealESMFold2FoldingTrunk(nn.Module):
        def __init__(self, n_blocks: int = 1, max_recycles: int = 1):
            super().__init__()
            self.config = types.SimpleNamespace(max_recycles=max_recycles)
            blks = []
            for _ in range(n_blocks):
                b = nn.Module()
                b.tri_mul_out = _ESMFold2TriMulWrapper(256, outgoing=True)
                b.tri_mul_in = _ESMFold2TriMulWrapper(256, outgoing=False)
                b.pair_transition = _ESMFold2FFNTransition(256, 512)
                blks.append(b)
            self.blocks = nn.ModuleList(blks)

        def forward(self, pair, pair_attention_mask=None, no_recycles=None):
            n_rec = self.config.max_recycles if no_recycles is None else no_recycles
            pm = torch.ones(pair.shape[:-1], dtype=pair.dtype, device=pair.device) if pair_attention_mask is None else pair_attention_mask.to(pair.dtype)
            z = pair
            for _ in range(n_rec + 1):
                for blk in self.blocks:
                    z = z + blk.tri_mul_out(z, pm)
                    z = z + blk.tri_mul_in(z, pm)
                    z = z + blk.pair_transition(z)
            return z

    return locals()


def test_extract_transition_all_upstream_swiglu_layouts_and_relu_fallback():
    fx = _build_torch_fixtures()
    torch, torch_ops = fx["torch"], fx["torch_ops"]
    torch.manual_seed(0)
    c, h = 16, 32
    x = torch.randn(2, 3, c)

    # 1. OpenFold3 / linear_1, linear_2, linear_3 MUST be SwiGLU (never drop linear_3!)
    m_l123 = fx["_Linear123SwiGLU"](c, h)
    assert boltz2_plugin._is_swiglu_transition(m_l123) is True
    assert boltz2_plugin._transition_hidden_dim(m_l123) == h
    d123: dict[str, Any] = {}
    assert boltz2_plugin._extract_transition(d123, "t", m_l123) is True
    assert torch.equal(d123["t.a.w"], m_l123.linear_1.weight)
    assert torch.equal(d123["t.b.w"], m_l123.linear_2.weight)
    assert torch.equal(d123["t.o.w"], m_l123.linear_3.weight)
    torch.testing.assert_close(torch_ops._transition_ref(x, d123, "t", swiglu=True, eps=1e-5, has_offset=True), m_l123(x), atol=1e-5, rtol=1e-5)

    # 2. Protenix layernorm1 + linear_no_bias_a/b/""
    m_px = fx["_ProtenixTransition"](c, n=2)
    dpx: dict[str, Any] = {}
    assert boltz2_plugin._is_swiglu_transition(m_px) is True
    assert boltz2_plugin._extract_transition(dpx, "t", m_px) is True
    torch.testing.assert_close(torch_ops._transition_ref(x, dpx, "t", swiglu=True, eps=1e-5, has_offset=True), m_px(x), atol=1e-5, rtol=1e-5)

    # 3. OpenFold3 swiglu.linear_a / swiglu.linear_b / linear_out
    m_of3 = fx["_OF3SwiGLUTransition"](c, h)
    dof3: dict[str, Any] = {}
    assert boltz2_plugin._is_swiglu_transition(m_of3) is True
    assert boltz2_plugin._extract_transition(dof3, "t", m_of3) is True
    torch.testing.assert_close(torch_ops._transition_ref(x, dof3, "t", swiglu=True, eps=1e-5, has_offset=True), m_of3(x), atol=1e-5, rtol=1e-5)

    # 4. Boltz-2 fused fc1 (2*H) + fc2 (H -> C)
    m_b2 = fx["_BoltzFusedFc1Transition"](c, h)
    db2: dict[str, Any] = {}
    assert boltz2_plugin._is_swiglu_transition(m_b2) is True
    assert boltz2_plugin._transition_hidden_dim(m_b2) == h
    assert boltz2_plugin._extract_transition(db2, "t", m_b2) is True
    torch.testing.assert_close(torch_ops._transition_ref(x, db2, "t", swiglu=True, eps=1e-5, has_offset=True), m_b2(x), atol=1e-5, rtol=1e-5)

    # 5. Llama w1 (gate), w3 (value), w2 (down)
    m_ll = fx["_LlamaW123Transition"](c, h)
    dll: dict[str, Any] = {}
    assert boltz2_plugin._is_swiglu_transition(m_ll) is True
    assert boltz2_plugin._extract_transition(dll, "t", m_ll) is True
    assert torch.equal(dll["t.a.w"], m_ll.w1.weight)
    assert torch.equal(dll["t.b.w"], m_ll.w3.weight)
    assert torch.equal(dll["t.o.w"], m_ll.w2.weight)

    # 6. ESMFold2 ffn.w12 (chunk 2) + ffn.w3
    m_e2 = fx["_ESMFold2FFNTransition"](c, h)
    de2: dict[str, Any] = {}
    assert boltz2_plugin._is_swiglu_transition(m_e2) is True
    assert boltz2_plugin._extract_transition(de2, "t", m_e2) is True
    torch.testing.assert_close(torch_ops._transition_ref(x, de2, "t", swiglu=True, eps=1e-5, has_offset=True), m_e2(x), atol=1e-5, rtol=1e-5)

    # 7. Genuine 2-layer ReLU (linear_1/linear_2, no linear_3) stays ReLU
    m_relu = fx["_ReLULinear12"](c, h)
    dr: dict[str, Any] = {}
    assert boltz2_plugin._is_swiglu_transition(m_relu) is False
    assert boltz2_plugin._extract_transition(dr, "t", m_relu) is False
    assert "t.w1.w" in dr and "t.w2.w" in dr


def test_real_upstream_protenix_pairformer_signature_and_msa_flags():
    fx = _build_torch_fixtures()
    torch, OpFlag, TorchWeightSlabCache = fx["torch"], fx["OpFlag"], fx["TorchWeightSlabCache"]
    torch.manual_seed(7)

    pf = fx["_RealProtenixPairformerStack"](1, 128, 384, 4, 32).eval()
    for p in pf.parameters():
        p.requires_grad_(False)
    spec = protenix_plugin.detect_protenix_module(pf)
    assert spec is not None and spec.kind == "pairformer" and spec.variant == "v1"

    s = torch.randn(3, 384)
    z = torch.randn(3, 3, 128)
    pm = torch.ones(3, 3)
    ref_s, ref_z = pf(s, z, pm, "cuequivariance")

    cache = TorchWeightSlabCache()
    assert protenix_plugin.patch_module(pf, cache=cache).active
    got_s, got_z = pf(s, z, pm, "cuequivariance")
    torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_z, ref_z, atol=1e-4, rtol=1e-4)
    ref_s_none, ref_z_none = pf.forward.__wrapped__(s, z, None)
    got_s_none, got_z_none = pf(s, z, None)
    torch.testing.assert_close(got_s_none, ref_s_none, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_z_none, ref_z_none, atol=1e-4, rtol=1e-4)
    assert pf(None, z, pm)[0] is None
    protenix_plugin.unpatch_module(pf)

    msa = fx["_RealProtenixMSAModule"](n_blocks=2).eval()
    for p in msa.parameters():
        p.requires_grad_(False)
    mspec = protenix_plugin.detect_protenix_module(msa)
    assert mspec is not None and mspec.kind == "msa"
    assert (mspec.op_flags & int(OpFlag.OPM_BIAS_AFTER_MEAN)) == 0
    assert bool(mspec.op_flags & int(OpFlag.OPM_HAS_OUT_BIAS))
    assert bool(mspec.op_flags & int(OpFlag.MSA_SKIP_LAST_M_UPDATE))
    tensors = protenix_plugin._extract_protenix_tensors(msa, mspec)
    assert "b0.pwa.v.w" in tensors and "b1.pwa.v.w" not in tensors
    assert protenix_plugin.patch_module(msa, cache=cache).active
    torch.testing.assert_close(msa({"msa": torch.zeros(1, 3)}, z), z + 2.0)
    protenix_plugin.unpatch_module(msa)


def test_real_upstream_protenix_msa_module_import_path(monkeypatch):
    _require_torch()
    fake_pf_mod = types.ModuleType("protenix.model.modules.pairformer")

    class PairformerStack:
        def forward(self, s, z, pair_mask, triangle_multiplicative="torch"):
            return s, z

    class MSAModule:
        def forward(self, input_feature_dict, z, s_inputs, pair_mask):
            return z

    fake_pf_mod.PairformerStack = PairformerStack
    fake_pf_mod.MSAModule = MSAModule
    monkeypatch.setitem(sys.modules, "protenix.model.modules.pairformer", fake_pf_mod)
    protenix_plugin.unpatch_protenix()
    res = protenix_plugin.patch_protenix()
    assert res.active
    assert "protenix.model.modules.pairformer.PairformerStack.forward" in res.patched_symbols
    assert "protenix.model.modules.pairformer.MSAModule.forward" in res.patched_symbols
    protenix_plugin.unpatch_protenix()


def test_real_esmfold2_folding_trunk_and_hf_wrapper_parity(monkeypatch):
    fx = _build_torch_fixtures()
    torch, nn, TorchWeightSlabCache = fx["torch"], fx["nn"], fx["TorchWeightSlabCache"]
    torch.manual_seed(11)

    trunk = fx["_RealESMFold2FoldingTrunk"](n_blocks=1, max_recycles=1).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    wrapper = nn.Module()
    wrapper.trunk = trunk

    pair = torch.randn(1, 3, 3, 256)
    pm_bool = torch.ones(1, 3, 3, dtype=torch.bool)
    pm_bool[0, 2, :] = False
    pm_bool[0, :, 2] = False
    ref_out = trunk(pair, pm_bool, no_recycles=1)
    ref_none = trunk(pair, None, no_recycles=0)

    cache = TorchWeightSlabCache()
    assert esmfold2_plugin.patch_module(wrapper, cache=cache).active
    torch.testing.assert_close(wrapper.trunk(pair, pair_attention_mask=pm_bool, no_recycles=1), ref_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(wrapper.trunk(pair, None, no_recycles=0), ref_none, atol=1e-4, rtol=1e-4)
    esmfold2_plugin.unpatch_module(wrapper)

    fake_mod = types.ModuleType("transformers.models.esmfold2.modeling_esmfold2_common")
    fake_mod.FoldingTrunk = fx["_RealESMFold2FoldingTrunk"]
    monkeypatch.setitem(sys.modules, "transformers.models.esmfold2.modeling_esmfold2_common", fake_mod)
    esmfold2_plugin.unpatch_esmfold2()
    pres = esmfold2_plugin.patch_esmfold2()
    assert pres.active
    assert "transformers.models.esmfold2.modeling_esmfold2_common.FoldingTrunk.forward" in pres.patched_symbols
    esmfold2_plugin.unpatch_esmfold2()


def test_inference_mode_caches_packed_slab_once_across_all_4_plugins():
    fx = _build_torch_fixtures()
    torch, nn, TorchWeightSlabCache = fx["torch"], fx["nn"], fx["TorchWeightSlabCache"]

    class _B2SeqMaskPairformer(fx["_RealProtenixPairformerStack"]):
        def forward(self, s, z, seq_mask, pair_mask):
            return super().forward(s, z, pair_mask)

    with torch.inference_mode():
        cases = (
            (
                "boltz2",
                _B2SeqMaskPairformer(1, 128, 384, 4, 32).eval(),
                boltz2_plugin.patch_module,
                boltz2_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 3, 384), torch.randn(1, 3, 3, 128), torch.ones(1, 3), torch.ones(1, 3, 3)),
            ),
            (
                "protenix",
                fx["_RealProtenixPairformerStack"](1, 128, 384, 4, 32).eval(),
                protenix_plugin.patch_module,
                protenix_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 3, 384), torch.randn(1, 3, 3, 128), torch.ones(1, 3, 3), "torch"),
            ),
            (
                "openfold3",
                _B2SeqMaskPairformer(1, 128, 384, 4, 32).eval(),
                lambda m, **kw: of3_plugin.patch_module(m, version_hint="0.5.0", **kw),
                of3_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 3, 384), torch.randn(1, 3, 3, 128), torch.ones(1, 3), torch.ones(1, 3, 3)),
            ),
            (
                "esmfold2",
                fx["_RealESMFold2FoldingTrunk"](1, max_recycles=0).eval(),
                esmfold2_plugin.patch_module,
                esmfold2_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 3, 3, 256), None),
            ),
        )
        for name, mod, patch_fn, unpatch_fn, call_fn in cases:
            for p in mod.parameters():
                p.requires_grad_(False)
            assert any(p.is_inference() for p in mod.parameters()), f"{name} params not inference tensors"
            cache = TorchWeightSlabCache()
            assert patch_fn(mod, cache=cache, allow_inference_cache=True).active, f"{name} failed to patch"
            for _ in range(3):
                _ = call_fn(mod)
            st = cache.stats()
            assert st["misses"] == 1 and st["hits"] == 2, f"{name} cache stats unexpected: {st}"
            assert st["inference_entries"] == 1, f"{name} inference tensor entry not cached: {st}"
            unpatch_fn(mod)


def test_static_mask_provenance_zero_item_sync_and_opflag_gating(monkeypatch):
    fx = _build_torch_fixtures()
    torch, torch_ops, OpFlag, TorchWeightSlabCache = (
        fx["torch"],
        fx["torch_ops"],
        fx["OpFlag"],
        fx["TorchWeightSlabCache"],
    )

    class _NoItemTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, mask_kind: str | None = None):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
            if mask_kind is not None:
                obj._afm_mask_kind = mask_kind
            return obj

        def item(self):
            raise AssertionError("Forbidden .item() host sync on mask tensor!")

    # Real OpFlag now includes S1-C mask provenance bits 17..19.
    assert hasattr(OpFlag, "MASK_ALL_VALID")
    assert hasattr(OpFlag, "MASK_SEPARABLE_PADDED")
    assert hasattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL")

    # Legacy OpFlag without bits 17..19: fail-closed (bits NOT emitted).
    legacy_members = {
        m.name: int(m.value)
        for m in OpFlag
        if m.name not in {"MASK_ALL_VALID", "MASK_SEPARABLE_PADDED", "MASK_PRESERVE_INVALID_RESIDUAL"}
    }
    _LegacyOpFlag = enum.IntFlag("_LegacyOpFlag", legacy_members)
    with monkeypatch.context() as mp:
        mp.setattr(torch_ops, "OpFlag", _LegacyOpFlag)
        assert boltz2_plugin._resolve_op_mask_flags(pair_mask=None, pair_mask_was_none=True) == 0

    # With real S1-C OpFlag: exact provenance bits emitted with zero .item() sync.
    _ExtOpFlag = OpFlag
    pm_all = _NoItemTensor(torch.ones(1, 3, 3), mask_kind="all_valid")
    pm_sep = _NoItemTensor(torch.ones(1, 3, 3), mask_kind="separable_padded")
    pm_opaque = _NoItemTensor(torch.ones(1, 3, 3))
    sm_all = _NoItemTensor(torch.ones(1, 3), mask_kind="all_valid")
    sm_sep = _NoItemTensor(torch.ones(1, 3), mask_kind="separable_padded")
    sm_opaque = _NoItemTensor(torch.ones(1, 3))
    # Bind separable pair mask to its originating seq_mask (W7 contract #4).
    boltz2_plugin._bind_separable_mask_tag(pm_sep, sm_sep)

    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=None, seq_mask=None, pair_mask_was_none=True, seq_mask_was_none=True, has_seq_mask=True) == int(_ExtOpFlag.MASK_ALL_VALID)
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_all, seq_mask=sm_all, has_seq_mask=True) == int(_ExtOpFlag.MASK_ALL_VALID)
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_sep, seq_mask=sm_sep, has_seq_mask=True) == int(_ExtOpFlag.MASK_SEPARABLE_PADDED)
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_opaque, seq_mask=sm_all, has_seq_mask=True) == 0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_all, seq_mask=sm_opaque, has_seq_mask=True) == 0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_opaque, assume_all_valid_mask=True) == int(_ExtOpFlag.MASK_ALL_VALID)

    seen_flags: list[int] = []
    orig_op = torch.ops.ariax_formers.pair_only_fwd
    in_spy = False

    def _spy_pair_only(*args):
        nonlocal in_spy
        if not in_spy:
            seen_flags.append(int(args[5]))
            in_spy = True
            try:
                return orig_op(*args)
            finally:
                in_spy = False
        return orig_op(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", _spy_pair_only)
    trunk = fx["_RealESMFold2FoldingTrunk"](1, max_recycles=0).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    cache = TorchWeightSlabCache()
    assert esmfold2_plugin.patch_module(trunk, cache=cache).active
    z = torch.randn(1, 3, 3, 256)
    _ = trunk(z, None)
    _ = trunk(z, pm_opaque)
    _ = trunk(z, pm_sep)
    assert bool(seen_flags[0] & int(_ExtOpFlag.MASK_ALL_VALID))
    # Untagged _NoItemTensor and seq_mask-bound pm_sep (pair_only_fwd has no seq_mask)
    # both fail closed cleanly with zero .item() syncs.
    assert len(seen_flags) == 1
    pm_sep_2d = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    _ = trunk(z, pm_sep_2d)
    assert len(seen_flags) == 2
    # P1-02: pair_only_fwd has no seq_mask parameter, so MASK_SEPARABLE_PADDED MUST NOT be set.
    assert (seen_flags[1] & int(_ExtOpFlag.MASK_ALL_VALID | _ExtOpFlag.MASK_SEPARABLE_PADDED)) == 0
    assert cache.stats()["misses"] == 1 and cache.stats()["hits"] == 1
    esmfold2_plugin.unpatch_module(trunk)


def test_real_boltz2_layout_and_trunkv2_msa_gate():
    fx = _build_torch_fixtures()
    nn = fx["nn"]

    class _B2TriMul(nn.Module):
        def __init__(self, c_z: int):
            super().__init__()
            self.norm_in = fx["_LN"](c_z)
            self.norm_out = fx["_LN"](c_z)
            self.p_in = nn.Linear(c_z, 2 * c_z, bias=False)
            self.g_in = nn.Linear(c_z, 2 * c_z, bias=False)
            self.p_out = nn.Linear(c_z, c_z, bias=False)
            self.g_out = nn.Linear(c_z, c_z, bias=False)

    class _B2APB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int):
            super().__init__()
            self.proj_q = nn.Linear(c_s, h_s * d_s, bias=True)
            self.proj_k = nn.Linear(c_s, h_s * d_s, bias=False)
            self.proj_v = nn.Linear(c_s, h_s * d_s, bias=False)
            self.proj_g = nn.Linear(c_s, h_s * d_s, bias=False)
            self.proj_o = nn.Linear(h_s * d_s, c_s, bias=False)
            self.proj_z = nn.Sequential(fx["_LN"](c_z), nn.Linear(c_z, h_s, bias=False))

    class _B2Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.tri_mul_out = _B2TriMul(128)
            self.tri_mul_in = _B2TriMul(128)
            self.tri_att_start = fx["_TriAttnProtenix"](128, 4, 32, ending=False)
            self.tri_att_end = fx["_TriAttnProtenix"](128, 4, 32, ending=True)
            self.transition_z = fx["_BoltzFusedFc1Transition"](128, 256)
            self.pre_norm_s = fx["_LN"](384)
            self.attention = _B2APB(384, 128, 16, 24)
            self.transition_s = fx["_BoltzFusedFc1Transition"](384, 768)

    pf = nn.Module()
    pf.layers = nn.ModuleList([_B2Layer()])
    spec = boltz2_plugin.detect_boltz2_module(pf)
    assert spec is not None and spec.kind == "pairformer" and spec.c_z == 128 and spec.c_s == 384
    tensors = boltz2_plugin._extract_boltz2_tensors(pf, spec)
    assert "b0.apb.ln_s.w" in tensors and "b0.apb.ln_z.w" in tensors and "b0.apb.z.w" in tensors
    assert "b0.tm_out.o.w" in tensors and "b0.tm_out.go.w" in tensors

    class _B2Opm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = fx["_LN"](64)
            self.proj_a = nn.Linear(64, 32, bias=False)
            self.proj_b = nn.Linear(64, 32, bias=False)
            self.proj_o = nn.Linear(1024, 128, bias=True)

    class _B2Pwa(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_m = fx["_LN"](64)
            self.norm_z = fx["_LN"](128)
            self.proj_v = nn.Linear(64, 64, bias=False)
            self.proj_g = nn.Linear(64, 64, bias=False)
            self.proj_z = nn.Linear(128, 8, bias=False)
            self.proj_o = nn.Linear(64, 64, bias=False)

    class _B2MsaLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.outer_product_mean = _B2Opm()
            self.pair_weighted_averaging = _B2Pwa()
            self.msa_transition = fx["_BoltzFusedFc1Transition"](64, 128)
            self.tri_mul_out = _B2TriMul(128)
            self.tri_mul_in = _B2TriMul(128)
            self.tri_att_start = fx["_TriAttnProtenix"](128, 4, 32, ending=False)
            self.tri_att_end = fx["_TriAttnProtenix"](128, 4, 32, ending=True)
            self.transition_z = fx["_BoltzFusedFc1Transition"](128, 256)

    msa_v2 = nn.Module()
    msa_v2.layers = nn.ModuleList([_B2MsaLayer(), _B2MsaLayer()])
    msa_v2._opm_after_pwa = True
    spec_v2 = boltz2_plugin.detect_boltz2_module(msa_v2)
    assert spec_v2 is not None and spec_v2.kind == "msa"
    assert bool(spec_v2.op_flags & int(fx["OpFlag"].MSA_OPM_AFTER_PWA))


def test_real_openfold3_latent_pairformer_structure_and_import_path(monkeypatch):
    fx = _build_torch_fixtures()
    nn, OpFlag = fx["nn"], fx["OpFlag"]

    class _OF3TriAttn(nn.Module):
        def __init__(self, c_z: int, h: int, d: int):
            super().__init__()
            self.layer_norm = fx["_LN"](c_z)
            self.linear_z = nn.Linear(c_z, h, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

    class _OF3APB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int):
            super().__init__()
            self.layer_norm_a = fx["_LN"](c_s)
            self.layer_norm_z = fx["_LN"](c_z)
            self.linear_z = nn.Linear(c_z, h, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_s, h * d, bias=True)
            self.mha.linear_k = nn.Linear(c_s, h * d, bias=False)
            self.mha.linear_v = nn.Linear(c_s, h * d, bias=False)
            self.mha.linear_g = nn.Linear(c_s, h * d, bias=False)
            self.mha.linear_o = nn.Linear(h * d, c_s, bias=False)

    class _OF3Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.pair_stack = nn.Module()
            self.pair_stack.tri_mul_out = fx["_TriMulStd"](128, outgoing=True)
            self.pair_stack.tri_mul_in = fx["_TriMulStd"](128, outgoing=False)
            self.pair_stack.tri_att_start = _OF3TriAttn(128, 4, 32)
            self.pair_stack.tri_att_end = _OF3TriAttn(128, 4, 32)
            self.pair_stack.pair_transition = fx["_OF3SwiGLUTransition"](128, 256)
            self.attn_pair_bias = _OF3APB(384, 128, 16, 24)
            self.single_transition = fx["_OF3SwiGLUTransition"](384, 768)

    mod = nn.Module()
    mod.blocks = nn.ModuleList([_OF3Block()])
    spec = of3_plugin.detect_openfold3_module(mod, version_hint="0.5.0")
    assert spec is not None and spec.c_z == 128 and spec.c_s == 384 and spec.h_tri == 4 and spec.h_s == 16
    assert (spec.op_flags & int(OpFlag.OPM_BIAS_AFTER_MEAN)) == 0
    tensors = of3_plugin._extract_of3_tensors(mod)
    assert "b0.apb.q.w" in tensors and "b0.tz.a.w" in tensors and "b0.ta_start.b.w" in tensors

    fake_of3_mod = types.ModuleType("openfold3.core.model.latent.pairformer")

    class PairFormerStack:
        def forward(self, si, zij, si_mask=None, zij_mask=None):
            return si, zij

    fake_of3_mod.PairFormerStack = PairFormerStack
    monkeypatch.setitem(sys.modules, "openfold3.core.model.latent.pairformer", fake_of3_mod)
    of3_plugin.unpatch_openfold3()
    res = of3_plugin.patch_openfold3()
    assert res.active
    assert "openfold3.core.model.latent.pairformer.PairFormerStack.forward" in res.patched_symbols
    of3_plugin.unpatch_openfold3()
