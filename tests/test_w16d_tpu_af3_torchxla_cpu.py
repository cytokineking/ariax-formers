# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""CPU verification for W16-D Cloud TPU polish: MSAModule L>=512 fwd, v6e 256x256
MXU tiling, B=5 Diffusion sharing, plugins/alphafold3.py, and torch_xla_bridge.py.

Runs purely on CPU with PyTorch + NumPy (no live JAX/TPU/torch_xla required) using
a faithful NumPy-backed JAX shim for numerical verification of OPM, streaming
S-chunked OPM, MSAModule routing/custom_vjp split, B=5 Diffusion, and Stage-2
256x256 tile index-map correctness.
"""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from ariax_formers.core import backends as afm_backends
from ariax_formers.plugins import alphafold3 as af3_plugin
from ariax_formers.tpu import _af3_pallas, torch_xla_bridge as txla_bridge

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHONPATH_ROOT = str(REPO_ROOT / "python")


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed JAX shim (for CPU verification without jax wheel)
# ---------------------------------------------------------------------------


def _round_bf16_np(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-style round-to-nearest-even float32 -> bfloat16 -> float32."""
    f32 = np.asarray(x, dtype=np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


class _FakeBf16Dtype:
    itemsize = 2

    def __repr__(self) -> str:
        return "bfloat16"

    def __eq__(self, other: Any) -> bool:
        return other is self or str(other) == "bfloat16"

    def __hash__(self) -> int:
        return hash("fake_bfloat16")


_FAKE_BF16 = _FakeBf16Dtype()


class _FakeArr:
    def __init__(self, data: Any, dtype: Any = None) -> None:
        if isinstance(data, _FakeArr):
            arr = data._data.copy()
            dt = data.dtype if dtype is None else dtype
        else:
            dt = dtype
            if dt is _FAKE_BF16:
                arr = _round_bf16_np(np.asarray(data, dtype=np.float32))
            elif dt is not None:
                arr = np.asarray(data, dtype=dt)
            else:
                arr = np.asarray(data)
                dt = arr.dtype
        if dt is _FAKE_BF16:
            arr = _round_bf16_np(arr)
            self.dtype = _FAKE_BF16
        else:
            self.dtype = np.dtype(dt)
            arr = arr.astype(self.dtype, copy=False)
        self._data = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def T(self) -> _FakeArr:
        return _FakeArr(self._data.T, dtype=self.dtype)

    def astype(self, dt: Any) -> _FakeArr:
        return _FakeArr(self._data, dtype=dt)

    def reshape(self, *shape: Any) -> _FakeArr:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeArr(self._data.reshape(shape), dtype=self.dtype)

    def __getitem__(self, key: Any) -> _FakeArr:
        return _FakeArr(self._data[key], dtype=self.dtype)

    def _bin(self, other: Any, op: Any, out_bool: bool = False) -> _FakeArr:
        rhs = other._data if isinstance(other, _FakeArr) else np.asarray(other)
        res = op(self._data, rhs)
        if out_bool:
            return _FakeArr(res, dtype=np.bool_)
        lhs_f = self.dtype == _FAKE_BF16
        rhs_f = isinstance(other, _FakeArr) and other.dtype == _FAKE_BF16
        if lhs_f and (rhs_f or not isinstance(other, _FakeArr)):
            return _FakeArr(res, dtype=_FAKE_BF16)
        return _FakeArr(res)

    def __add__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.add)

    def __radd__(self, o: Any) -> _FakeArr:
        return self._bin(o, lambda a, b: np.add(b, a))

    def __sub__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.subtract)

    def __mul__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.multiply)

    def __rmul__(self, o: Any) -> _FakeArr:
        return self._bin(o, lambda a, b: np.multiply(b, a))

    def __truediv__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.divide)

    def __pow__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.power)

    def __neg__(self) -> _FakeArr:
        return _FakeArr(-self._data, dtype=self.dtype)

    def __gt__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.greater, out_bool=True)

    def __ge__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.greater_equal, out_bool=True)

    def __lt__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.less, out_bool=True)

    def __le__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.less_equal, out_bool=True)

    def __and__(self, o: Any) -> _FakeArr:
        return self._bin(o, np.logical_and, out_bool=True)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._data, dtype=dtype)


class _FakeSymZero:
    def __init__(self, aval: Any) -> None:
        self.aval = aval


class _FakePrimal:
    def __init__(self, value: Any, perturbed: bool = False) -> None:
        self.value = value
        self.perturbed = perturbed


def _install_fake_jax(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_tpu: bool = False,
    hw_info: tuple[int, int, str] = (128 * 1024 * 1024, 256, "v6e"),
) -> dict[str, Any]:
    """Install a minimal NumPy-backed ``jax`` module tree into ``sys.modules``."""
    trace: dict[str, Any] = {
        "dot_input_dtypes": [],
        "einsum_input_dtypes": [],
        "scan_calls": 0,
        "opm_epilogue_calls": 0,
        "custom_vjp_defs": 0,
        "custom_vjp_fwd_calls": 0,
        "custom_vjp_primal_calls": 0,
        "pallas_calls": [],
    }

    jnp = types.ModuleType("jax.numpy")
    jnp.bfloat16 = _FAKE_BF16
    jnp.float32 = np.dtype(np.float32)
    jnp.uint8 = np.dtype(np.uint8)
    jnp.bool_ = np.dtype(np.bool_)
    jnp.inf = np.inf
    jnp.dtype = lambda dt: _FAKE_BF16 if dt is _FAKE_BF16 else np.dtype(dt)
    jnp.issubdtype = lambda a, b: (a is _FAKE_BF16 and b is np.inexact) or (
        a is not _FAKE_BF16 and np.issubdtype(a, b)
    )
    jnp.asarray = lambda x, dtype=None: _FakeArr(x, dtype=dtype)
    jnp.array = lambda x, dtype=None: _FakeArr(x, dtype=dtype)
    jnp.zeros = lambda shape, dtype=None: _FakeArr(np.zeros(shape, dtype=np.float32 if dtype is _FAKE_BF16 else (dtype or np.float32)), dtype=dtype or np.float32)
    jnp.zeros_like = lambda x, dtype=None: jnp.zeros(x.shape, dtype=(x.dtype if dtype is None else dtype))
    jnp.ones = lambda shape, dtype=None: _FakeArr(np.ones(shape, dtype=np.float32 if dtype is _FAKE_BF16 else (dtype or np.float32)), dtype=dtype or np.float32)
    jnp.ones_like = lambda x, dtype=None: jnp.ones(x.shape, dtype=(x.dtype if dtype is None else dtype))
    jnp.full = lambda shape, val, dtype=None: _FakeArr(np.full(shape, val, dtype=np.float32 if dtype is _FAKE_BF16 else (dtype or np.float32)), dtype=dtype or np.float32)
    jnp.mean = lambda x, axis=None, keepdims=False: _FakeArr(np.mean(x._data, axis=axis, keepdims=keepdims), dtype=np.float32)
    jnp.sum = lambda x, axis=None, keepdims=False: _FakeArr(np.sum(x._data, axis=axis, keepdims=keepdims), dtype=np.float32)
    jnp.max = lambda x, axis=None, keepdims=False: _FakeArr(np.max(x._data, axis=axis, keepdims=keepdims), dtype=np.float32)
    jnp.any = lambda x, axis=None, keepdims=False: _FakeArr(np.any(x._data, axis=axis, keepdims=keepdims), dtype=np.bool_)
    jnp.all = lambda x, axis=None, keepdims=False: _FakeArr(np.all(x._data, axis=axis, keepdims=keepdims), dtype=np.bool_)
    jnp.isfinite = lambda x: _FakeArr(np.isfinite(x._data), dtype=np.bool_)
    jnp.sqrt = lambda x: _FakeArr(np.sqrt(x._data), dtype=np.float32)
    jnp.exp = lambda x: _FakeArr(np.exp(x._data), dtype=np.float32)
    jnp.reciprocal = lambda x: _FakeArr(1.0 / np.asarray(x._data, dtype=np.float32), dtype=np.float32)
    jnp.maximum = lambda a, b: _FakeArr(np.maximum(np.asarray(a), np.asarray(b)), dtype=np.float32)
    jnp.where = lambda c, x, y: _FakeArr(
        np.where(np.asarray(c), np.asarray(x), np.asarray(y)),
        dtype=(x.dtype if isinstance(x, _FakeArr) else (y.dtype if isinstance(y, _FakeArr) else np.float32)),
    )
    jnp.transpose = lambda x, axes=None: _FakeArr(np.transpose(x._data, axes), dtype=x.dtype)
    jnp.swapaxes = lambda x, a1, a2: _FakeArr(np.swapaxes(x._data, a1, a2), dtype=x.dtype)
    jnp.pad = lambda x, pad_width, constant_values=0: _FakeArr(
        np.pad(x._data, pad_width, constant_values=constant_values), dtype=x.dtype
    )
    jnp.concatenate = lambda xs, axis=0: _FakeArr(
        np.concatenate([x._data for x in xs], axis=axis), dtype=xs[0].dtype
    )
    jnp.stack = lambda xs, axis=0: _FakeArr(
        np.stack([x._data for x in xs], axis=axis), dtype=xs[0].dtype
    )
    jnp.broadcast_shapes = np.broadcast_shapes

    def _dot(a: Any, b: Any, precision: Any = None, preferred_element_type: Any = None) -> _FakeArr:
        trace["dot_input_dtypes"].append((a.dtype, b.dtype, preferred_element_type))
        out_dt = preferred_element_type if preferred_element_type is not None else a.dtype
        return _FakeArr(np.matmul(a._data, b._data), dtype=out_dt)

    def _einsum(sub: str, *ops: Any, precision: Any = None, preferred_element_type: Any = None) -> _FakeArr:
        trace["einsum_input_dtypes"].append((sub, tuple(o.dtype for o in ops), preferred_element_type))
        out_dt = preferred_element_type if preferred_element_type is not None else np.float32
        return _FakeArr(np.einsum(sub, *[o._data for o in ops]), dtype=out_dt)

    jnp.dot = _dot
    jnp.einsum = _einsum

    def _tree_flatten(tree: Any) -> tuple[list[Any], tuple[str, Any]]:
        if isinstance(tree, dict):
            keys = sorted(tree.keys())
            leaves: list[Any] = []
            child_defs: list[Any] = []
            for k in keys:
                lv, cd = _tree_flatten(tree[k])
                leaves.extend(lv)
                child_defs.append((k, cd, len(lv)))
            return leaves, ("dict", child_defs)
        if isinstance(tree, tuple):
            leaves = []
            child_defs = []
            for item in tree:
                lv, cd = _tree_flatten(item)
                leaves.extend(lv)
                child_defs.append((cd, len(lv)))
            return leaves, ("tuple", child_defs)
        return [tree], ("leaf", None)

    def _tree_unflatten(tdef: Any, leaves: Any) -> Any:
        kind, payload = tdef
        if kind == "leaf":
            return leaves[0]
        if kind == "tuple":
            items: list[Any] = []
            pos = 0
            for cd, count in payload:
                items.append(_tree_unflatten(cd, leaves[pos : pos + count]))
                pos += count
            return tuple(items)
        out: dict[str, Any] = {}
        pos = 0
        for k, cd, count in payload:
            out[k] = _tree_unflatten(cd, leaves[pos : pos + count])
            pos += count
        return out

    def _tree_map(fn: Any, *trees: Any) -> Any:
        t0 = trees[0]
        if isinstance(t0, dict):
            return {k: _tree_map(fn, *[t[k] for t in trees]) for k in t0}
        if isinstance(t0, tuple):
            return tuple(_tree_map(fn, *[t[i] for t in trees]) for i in range(len(t0)))
        return fn(*trees)

    def _tree_leaves(tree: Any) -> list[Any]:
        return _tree_flatten(tree)[0]

    def _broadcast_in_dim(x: Any, shape: tuple[int, ...], dims: tuple[int, ...]) -> _FakeArr:
        expand = [1] * len(shape)
        for src_i, dst_i in enumerate(dims):
            expand[dst_i] = x.shape[src_i]
        return _FakeArr(np.broadcast_to(x._data.reshape(expand), shape).copy(), dtype=x.dtype)

    def _slice_axis0(tree: Any, idx: int) -> Any:
        return _tree_map(lambda x: x[idx], tree)

    def _scan(fn: Any, init: Any, xs: Any, unroll: int = 1) -> tuple[Any, Any]:
        _ = unroll
        trace["scan_calls"] += 1
        leaves = _tree_leaves(xs)
        n = int(leaves[0].shape[0])
        carry = init
        ys: list[Any] = []
        for i in range(n):
            item = _slice_axis0(xs, i)
            carry, y = fn(carry, item)
            ys.append(y)
        if all(y is None for y in ys):
            return carry, None
        return carry, _tree_map(lambda *arrs: jnp.stack(arrs, axis=0), *ys)

    def _dot_general(a: Any, b: Any, dim_nums: Any, precision: Any = None, preferred_element_type: Any = None) -> _FakeArr:
        _ = precision
        (lhs_c, rhs_c), (lhs_b, rhs_b) = dim_nums
        assert lhs_b == (0,) and rhs_b == (0,)
        res = []
        for i in range(a.shape[0]):
            res.append(np.tensordot(a._data[i], b._data[i], axes=([d - 1 for d in lhs_c], [d - 1 for d in rhs_c])))
        return _FakeArr(np.stack(res, axis=0), dtype=preferred_element_type or a.dtype)

    lax = types.ModuleType("jax.lax")
    lax.rsqrt = lambda x: _FakeArr(1.0 / np.sqrt(np.asarray(x._data, dtype=np.float32)), dtype=np.float32)
    lax.broadcast_in_dim = _broadcast_in_dim
    lax.scan = _scan
    lax.stop_gradient = lambda x: x
    lax.dot_general = _dot_general

    nn = types.ModuleType("jax.nn")
    nn.sigmoid = lambda x: _FakeArr(1.0 / (1.0 + np.exp(-np.clip(x._data.astype(np.float32), -40.0, 40.0))), dtype=np.float32)
    nn.relu = lambda x: _FakeArr(np.maximum(x._data, 0.0), dtype=x.dtype)

    def _softmax(x: Any, axis: int = -1) -> _FakeArr:
        xd = x._data.astype(np.float32)
        xm = np.max(xd, axis=axis, keepdims=True)
        ex = np.exp(xd - xm)
        return _FakeArr(ex / np.sum(ex, axis=axis, keepdims=True), dtype=np.float32)

    nn.softmax = _softmax

    class _CustomVjp:
        def __init__(self, fn: Any) -> None:
            self._fn = fn
            self._fwd: Any = None
            self._bwd: Any = None
            self._symbolic = False
            trace["custom_vjp_defs"] += 1
            trace["last_custom_vjp"] = self

        def defvjp(self, fwd: Any, bwd: Any, symbolic_zeros: bool = False) -> None:
            self._fwd = fwd
            self._bwd = bwd
            self._symbolic = symbolic_zeros

        def __call__(self, *args: Any) -> Any:
            trace["custom_vjp_primal_calls"] += 1
            return self._fn(*args)

        def call_fwd_for_test(self, *args: Any, perturbed_mask: tuple[bool, ...] | None = None) -> Any:
            trace["custom_vjp_fwd_calls"] += 1
            assert self._fwd is not None
            if self._symbolic:
                pm = perturbed_mask or tuple(False for _ in args)
                primals = tuple(_FakePrimal(a, p) for a, p in zip(args, pm))
                return self._fwd(*primals)
            return self._fwd(*args)

    def _custom_vjp(fn: Any = None, nondiff_argnums: tuple[int, ...] = ()) -> Any:
        _ = nondiff_argnums
        if fn is None:
            return lambda f: _CustomVjp(f)
        return _CustomVjp(fn)

    def _vjp_stub(fn: Any, *args: Any) -> tuple[Any, Any]:
        return fn(*args), lambda ct: tuple(jnp.zeros_like(a) for a in args)

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = jnp
    jax_mod.lax = lax
    jax_mod.nn = nn
    jax_mod.custom_vjp = _custom_vjp
    jax_mod.vjp = _vjp_stub
    jax_mod.checkpoint = lambda fn, policy=None, prevent_cse=True: fn
    jax_mod.default_backend = lambda: "tpu" if is_tpu else "cpu"
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: types.SimpleNamespace(shape=shape, dtype=dtype)
    jax_mod.dtypes = types.SimpleNamespace(float0=np.dtype(np.bool_))
    jax_mod.core = types.SimpleNamespace(
        ShapedArray=lambda shape, dtype: types.SimpleNamespace(shape=shape, dtype=dtype),
        Tracer=type("_FakeTracer", (), {}),
    )
    jax_mod.custom_derivatives = types.SimpleNamespace(SymbolicZero=_FakeSymZero)
    jax_mod.tree_util = types.SimpleNamespace(
        tree_flatten=_tree_flatten,
        tree_unflatten=_tree_unflatten,
        tree_map=_tree_map,
        tree_leaves=_tree_leaves,
    )
    ad_ckpt = types.ModuleType("jax.ad_checkpoint")
    ad_ckpt.checkpoint_name = lambda x, name: x

    pl_mod = types.ModuleType("jax.experimental.pallas")
    pl_mod.BlockSpec = lambda block_shape, index_map: types.SimpleNamespace(block_shape=block_shape, index_map=index_map)
    pl_mod.program_id = lambda axis: 0
    pl_mod.when = lambda cond: (lambda fn: fn() if cond else None)

    def _pallas_call(kernel: Any, **kw: Any) -> Any:
        trace["pallas_calls"].append(kw)
        return lambda *args: kw["out_shape"]

    pl_mod.pallas_call = _pallas_call
    pltpu_mod = types.ModuleType("jax.experimental.pallas.tpu")
    pltpu_mod.VMEM = lambda shape, dtype: ("VMEM", shape, dtype)
    pltpu_mod.CompilerParams = lambda **kw: kw
    pltpu_mod.get_tpu_info = lambda: types.SimpleNamespace(
        vmem_capacity_bytes=hw_info[0],
        num_cores=1,
        mxu_column_size=hw_info[1],
        chip_version=hw_info[2],
    )
    exp_mod = types.ModuleType("jax.experimental")
    exp_mod.pallas = pl_mod
    pl_mod.tpu = pltpu_mod

    # Stub sibling TPU modules imported lazily inside _af3_pallas functions.
    fake_pallas_tpu = types.ModuleType("ariax_formers.tpu._pallas_tpu")
    fake_pallas_tpu._is_tpu = lambda: is_tpu
    fake_pallas_tpu._get_tpu_hw = lambda: hw_info
    fake_pallas_tpu._cos_sim_np = lambda a, b: 1.0
    fake_pallas_tpu._device_identity = lambda: "fake_tpu"
    fake_pallas_tpu._in_non_eval_trace = lambda: False
    fake_pallas_tpu._pkg_version = lambda name: "0.0.0"
    fake_pallas_tpu._round_pair_delta = lambda x, dt: x.astype(dt).astype(jnp.float32)
    fake_pallas_tpu._top_level_eval_ctx = lambda: None

    fake_pallas_tpu_ops = types.ModuleType("ariax_formers.tpu._pallas_tpu_ops")
    fake_pallas_tpu_ops._has_pltpu = lambda: is_tpu
    fake_pallas_tpu_ops.resolve_interpret_mode = lambda interp=None: bool(interp)

    def _fake_opm_epilogue(left: Any, right: Any, w_out: Any, b_out: Any, inv_norm: Any, **kw: Any) -> _FakeArr:
        trace["opm_epilogue_calls"] += 1
        l_dim = int(left.shape[1])
        c_opm = int(left.shape[2])
        outer = np.einsum("sia,sjb->ijab", left._data.astype(np.float32), right._data.astype(np.float32))
        flat = outer.reshape((l_dim, l_dim, c_opm * c_opm))
        proj = np.matmul(flat, w_out._data.astype(np.float32))
        if b_out is not None:
            proj = proj + b_out._data.astype(np.float32)
        delta = proj * inv_norm._data[:, :, None]
        if kw.get("residual_add") and kw.get("x_res") is not None:
            out = kw["x_res"]._data.astype(np.float32) + delta
            return _FakeArr(out, dtype=kw["x_res"].dtype)
        return _FakeArr(delta, dtype=left.dtype)

    fake_pallas_tpu_ops.pallas_opm_epilogue_bf16 = _fake_opm_epilogue

    monkeypatch.setitem(sys.modules, "jax", jax_mod)
    monkeypatch.setitem(sys.modules, "jax.numpy", jnp)
    monkeypatch.setitem(sys.modules, "jax.lax", lax)
    monkeypatch.setitem(sys.modules, "jax.nn", nn)
    monkeypatch.setitem(sys.modules, "jax.ad_checkpoint", ad_ckpt)
    monkeypatch.setitem(sys.modules, "jax.experimental", exp_mod)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", pl_mod)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas.tpu", pltpu_mod)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_tpu", fake_pallas_tpu)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_tpu_ops", fake_pallas_tpu_ops)

    return {"jax": jax_mod, "jnp": jnp, "trace": trace}


# ---------------------------------------------------------------------------
# 1. Zero-heavy-import hygiene, SPDX headers, and static AST safety checks
# ---------------------------------------------------------------------------


def test_zero_eager_heavy_imports_and_headers() -> None:
    code = (
        "import sys, traceback\n"
        "bad = []\n"
        "class _W:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        root = name.split('.')[0]\n"
        "        if root in ('jax', 'torch', 'torch_xla', 'libtpu', 'numpy'):\n"
        "            for fr in traceback.extract_stack():\n"
        "                if '/ariax_formers/' in fr.filename:\n"
        "                    bad.append((name, fr.filename, fr.lineno))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _W())\n"
        "from ariax_formers.tpu import _af3_pallas, torch_xla_bridge\n"
        "sub = _af3_pallas.make_af3_sublayer_ops()\n"
        "assert set(sub) == {\n"
        "    'triattn_start', 'triattn_end', 'trimul_out', 'trimul_in',\n"
        "    'pair_transition', 'single_transition', 'msa_opm', 'pairformer_scan',\n"
        "    'msa_module_scan', 'diffusion_transformer_scan',\n"
        "}\n"
        "assert not bad, bad\n"
        "assert torch_xla_bridge.is_torch_xla_tpu_available() is False\n"
        "for mod in ('jax', 'torch', 'torch_xla', 'libtpu', 'numpy'):\n"
        "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = PYTHONPATH_ROOT
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"

    # Separate check for plugins.alphafold3 (no jax / torch / torch_xla / libtpu).
    code_af3 = (
        "import sys, traceback\n"
        "bad = []\n"
        "class _W:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in ('jax', 'torch', 'torch_xla', 'libtpu'):\n"
        "            for fr in traceback.extract_stack():\n"
        "                if '/ariax_formers/' in fr.filename:\n"
        "                    bad.append((name, fr.filename, fr.lineno))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _W())\n"
        "from ariax_formers.plugins import alphafold3\n"
        "assert not bad, bad\n"
        "print('OK')\n"
    )
    res2 = subprocess.run([sys.executable, "-c", code_af3], env=env, capture_output=True, text=True, check=False)
    assert res2.returncode == 0, res2.stderr
    assert res2.stdout.strip() == "OK"

    for rel in (
        "python/ariax_formers/tpu/_af3_pallas.py",
        "python/ariax_formers/tpu/_pallas_trimul_mosaic.py",
        "python/ariax_formers/tpu/torch_xla_bridge.py",
        "python/ariax_formers/plugins/alphafold3.py",
        "tests/test_w16d_tpu_af3_torchxla_cpu.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(text, filename=rel)
        assert "Copyright (c) 2026 Ariax Bio, LLC. All rights reserved." in text[:300]
        assert "LicenseRef-AriaxBio-SAL-1.2" in text[:300]


def test_opm_functions_use_bf16_mxu_and_zero_singleton_broadcasts() -> None:
    for fn in (
        _af3_pallas.af3_msa_opm_bf16,
        _af3_pallas.af3_msa_opm_xla_bf16,
        _af3_pallas.af3_msa_opm_stream_bf16,
    ):
        src = "\n".join(line.split("#", 1)[0] for line in inspect.getsource(fn).splitlines())
        assert "[:, None]" not in src, fn.__name__
        assert "[None, :]" not in src, fn.__name__
        assert "[:, :, None]" not in src, fn.__name__
        assert "reshape((-1, 1, 1))" not in src, fn.__name__
        assert "preferred_element_type=jnp.float32" in src, fn.__name__
        assert "dot_dt = jnp.bfloat16 if _pallas_tpu._is_tpu() else jnp.float32" in src, fn.__name__


# ---------------------------------------------------------------------------
# 2. AFM_TPU_MSA_FWD routing policy, pwa_chunk_size lift & OPM parity
# ---------------------------------------------------------------------------


def test_msa_fwd_routing_policy_and_pwa_chunk_lift() -> None:
    assert _af3_pallas.resolve_af3_msa_fwd_mode(env={}) == "auto"
    assert _af3_pallas.resolve_af3_msa_fwd_mode(env={"AFM_TPU_MSA_FWD": "STREAM"}) == "stream"
    assert _af3_pallas.resolve_af3_msa_fwd_mode(env={"AFM_TPU_MSA_FWD": "xla"}) == "xla"
    assert _af3_pallas.resolve_af3_msa_fwd_mode(env={"AFM_TPU_MSA_FWD": "pallas"}) == "pallas"
    assert _af3_pallas.resolve_af3_msa_fwd_mode(env={"AFM_TPU_MSA_FWD": "bogus"}) == "auto"

    # Lift pwa_chunk_size -> None whenever S * L <= 131_072.
    assert _af3_pallas.resolve_af3_msa_pwa_chunk_size(64, 512, 16) is None
    assert _af3_pallas.resolve_af3_msa_pwa_chunk_size(64, 640, 32) is None
    assert _af3_pallas.resolve_af3_msa_pwa_chunk_size(256, 512, 16) is None
    # Above threshold, chunking engages.
    assert _af3_pallas.resolve_af3_msa_pwa_chunk_size(512, 512, None) == 64
    assert _af3_pallas.resolve_af3_msa_pwa_chunk_size(512, 512, 32) == 32

    # auto mode splits L>=512, S>=32 fwd-only vs differentiated F+B.
    p_fwd_512 = _af3_pallas.select_af3_msa_fwd_plan(64, 512, mode="auto", for_backward=False, pwa_chunk_size=16)
    p_bwd_512 = _af3_pallas.select_af3_msa_fwd_plan(64, 512, mode="auto", for_backward=True, pwa_chunk_size=16)
    assert p_fwd_512["opm_impl"] == "xla"
    assert p_fwd_512["pair_use_pallas"] is True
    assert p_fwd_512["pwa_chunk_size"] is None
    assert p_bwd_512["opm_impl"] == "pallas"
    assert p_bwd_512["pair_use_pallas"] is True
    assert p_bwd_512["pwa_chunk_size"] is None

    # L=384 and S=16 stay on certified Pallas path.
    assert _af3_pallas.select_af3_msa_fwd_plan(64, 384, mode="auto", is_inference=True)["opm_impl"] == "pallas"
    assert _af3_pallas.select_af3_msa_fwd_plan(16, 512, mode="auto", is_inference=True)["opm_impl"] == "pallas"

    # Explicit overrides.
    p_xla = _af3_pallas.select_af3_msa_fwd_plan(64, 640, mode="xla", is_inference=True)
    assert p_xla["opm_impl"] == "xla" and p_xla["pair_use_pallas"] is False
    p_pal = _af3_pallas.select_af3_msa_fwd_plan(64, 640, mode="pallas", is_inference=True)
    assert p_pal["opm_impl"] == "pallas" and p_pal["pair_use_pallas"] is True
    p_str = _af3_pallas.select_af3_msa_fwd_plan(64, 640, mode="stream", is_inference=True)
    assert p_str["opm_impl"] == "stream" and p_str["pair_use_pallas"] is True


@pytest.mark.parametrize(("n_msa", "l_dim"), [(16, 64), (17, 64), (64, 128)])
@pytest.mark.parametrize("bias_after_mean", [True, False])
@pytest.mark.parametrize("sim_tpu_bf16", [False, True])
def test_opm_pallas_xla_stream_numerical_parity(
    monkeypatch: pytest.MonkeyPatch,
    n_msa: int,
    l_dim: int,
    bias_after_mean: bool,
    sim_tpu_bf16: bool,
) -> None:
    env = _install_fake_jax(monkeypatch, is_tpu=sim_tpu_bf16)
    jnp = env["jnp"]
    trace = env["trace"]

    rng = np.random.default_rng(1600 + n_msa * 7 + l_dim + int(bias_after_mean) * 3)
    c_m, c_opm, c_z = 24, 8, 16
    m_np = rng.standard_normal((n_msa, l_dim, c_m)).astype(np.float32) * 0.25
    z_np = rng.standard_normal((l_dim, l_dim, c_z)).astype(np.float32) * 0.2
    mm_np = np.ones((n_msa, l_dim), dtype=np.uint8)
    mm_np[-1, :] = 0
    mm_np[0, -1] = 0
    m_np[-1, :, :] = np.nan
    sm_np = np.ones((l_dim,), dtype=np.uint8)
    sm_np[-1] = 0
    sw_np = rng.uniform(0.3, 1.8, (n_msa,)).astype(np.float32)
    sw_np[1] = 0.0
    sw_np[2] = -0.5
    if n_msa >= 4:
        sw_np[3] = np.nan
        m_np[3, :, :] = np.nan

    ln_s_np = (1.0 + rng.standard_normal((c_m,)) * 0.05).astype(np.float32)
    ln_o_np = (rng.standard_normal((c_m,)) * 0.05).astype(np.float32)
    lw_np = (rng.standard_normal((c_m, c_opm)) * 0.1).astype(np.float32)
    rw_np = (rng.standard_normal((c_m, c_opm)) * 0.1).astype(np.float32)
    lb_np = (rng.standard_normal((c_opm,)) * 0.02).astype(np.float32)
    rb_np = (rng.standard_normal((c_opm,)) * 0.02).astype(np.float32)
    ow_np = (rng.standard_normal((c_opm * c_opm, c_z)) * 0.08).astype(np.float32)
    ob_np = (rng.standard_normal((c_z,)) * 0.03).astype(np.float32)

    # Pure FP32 NumPy golden reference.
    mv = (mm_np > 0) & (sm_np[None, :] > 0) & (np.isfinite(sw_np) & (sw_np > 0.0))[:, None]
    m_clean = np.where(mv[:, :, None], m_np, 0.0)
    mean = m_clean.mean(axis=-1, keepdims=True)
    var = ((m_clean - mean) ** 2).mean(axis=-1, keepdims=True)
    h = (m_clean - mean) / np.sqrt(var + 1e-5) * ln_s_np + ln_o_np
    sw_safe = np.where(np.isfinite(sw_np) & (sw_np > 0.0), sw_np, 0.0)
    sw_sqrt = np.sqrt(sw_safe)
    left_ref = (h @ lw_np + lb_np) * mv[:, :, None] * sw_sqrt[:, None, None]
    right_ref = (h @ rw_np + rb_np) * mv[:, :, None] * sw_sqrt[:, None, None]
    mm_bin = mv.astype(np.float32)
    mm_den = sw_safe[:, None] * mm_bin
    inv_norm_ref = 1.0 / (1e-3 + np.einsum("si,sj->ij", mm_den, mm_bin))
    outer_ref = np.einsum("sia,sjb->ijab", left_ref, right_ref).reshape(l_dim, l_dim, c_opm * c_opm)
    if bias_after_mean:
        delta_ref = (outer_ref * inv_norm_ref[:, :, None]) @ ow_np + ob_np
    else:
        delta_ref = (outer_ref @ ow_np + ob_np) * inv_norm_ref[:, :, None]
    z_valid = (sm_np[:, None] > 0) & (sm_np[None, :] > 0)
    y_ref = np.where(z_valid[:, :, None], z_np, 0.0) + delta_ref

    in_dt = jnp.bfloat16 if sim_tpu_bf16 else jnp.float32
    common_args = (
        jnp.asarray(m_np, in_dt),
        jnp.asarray(z_np, in_dt),
        jnp.asarray(ln_s_np, jnp.float32),
        jnp.asarray(lw_np, in_dt),
        jnp.asarray(rw_np, in_dt),
        jnp.asarray(ow_np, in_dt),
    )
    common_kw = dict(
        ln_offset=jnp.asarray(ln_o_np, jnp.float32),
        left_b=jnp.asarray(lb_np, jnp.float32),
        right_b=jnp.asarray(rb_np, jnp.float32),
        out_b=jnp.asarray(ob_np, jnp.float32),
        msa_mask=jnp.asarray(mm_np, jnp.uint8),
        seq_weights=jnp.asarray(sw_np, jnp.float32),
        seq_mask=jnp.asarray(sm_np, jnp.uint8),
        bias_after_mean=bias_after_mean,
        residual_add=True,
    )

    trace["dot_input_dtypes"].clear()
    y_pal = np.asarray(_af3_pallas.af3_msa_opm_bf16(*common_args, **common_kw, interpret=True))
    if sim_tpu_bf16:
        assert all(dt_a == _FAKE_BF16 and dt_b == _FAKE_BF16 and pref == jnp.float32 for dt_a, dt_b, pref in trace["dot_input_dtypes"])
    assert len(trace["dot_input_dtypes"]) >= 2

    trace["dot_input_dtypes"].clear()
    y_xla = np.asarray(_af3_pallas.af3_msa_opm_xla_bf16(*common_args, **common_kw))
    if sim_tpu_bf16:
        assert all(dt_a == _FAKE_BF16 and dt_b == _FAKE_BF16 and pref == jnp.float32 for dt_a, dt_b, pref in trace["dot_input_dtypes"])

    y_str8 = np.asarray(_af3_pallas.af3_msa_opm_stream_bf16(*common_args, **common_kw, s_chunk=8))
    y_str16 = np.asarray(_af3_pallas.af3_msa_opm_stream_bf16(*common_args, **common_kw, s_chunk=16))

    tol_xla = 3e-2 if sim_tpu_bf16 else 1e-4
    tol_pal = 3e-2 if sim_tpu_bf16 else 2e-3  # af3_msa_opm_bf16 casts L/R/W to BF16 before epilogue
    for name, out, tol in (
        ("pallas", y_pal, tol_pal),
        ("xla", y_xla, tol_xla),
        ("stream8", y_str8, tol_xla),
        ("stream16", y_str16, tol_xla),
    ):
        assert np.all(np.isfinite(out)), f"{name} produced non-finite values"
        np.testing.assert_allclose(out, y_ref, rtol=tol, atol=tol, err_msg=f"{name} mismatch")
    # Streaming s_chunk=8 vs s_chunk=16 must match tightly.
    np.testing.assert_allclose(y_str8, y_str16, rtol=(1e-2 if sim_tpu_bf16 else 1e-5), atol=(1e-2 if sim_tpu_bf16 else 1e-5))


@pytest.mark.parametrize("opm_after_pwa", [False, True])
def test_msa_scan_custom_vjp_split_and_ordering(
    monkeypatch: pytest.MonkeyPatch,
    opm_after_pwa: bool,
) -> None:
    env = _install_fake_jax(monkeypatch, is_tpu=True, hw_info=(128 * 1024 * 1024, 256, "v6e"))
    jnp = env["jnp"]
    trace = env["trace"]

    # Stub pairformer_ops + tpu_backend + _tpu_remat for scan dispatch verification.
    fake_pf = types.ModuleType("ariax_formers.jax.pairformer_ops")
    fake_pf.AFM_PF_OP_MASK_ALL_VALID = 1 << 17
    fake_pf.AFM_PF_OP_SKIP_TRIMUL = 1 << 1
    fake_pf.AFM_PF_OP_SKIP_TRIATTN = 1 << 0
    fake_pf.AFM_PF_OP_TRANS_SWIGLU = 1 << 2
    fake_pf.AFM_PF_OP_MSA_OPM_AFTER_PWA = 1 << 20
    fake_pf.AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE = 1 << 15
    fake_pf.AFM_PF_OP_OPM_BIAS_AFTER_MEAN = 1 << 8
    fake_pf.AFM_PF_OP_OPM_HAS_LR_BIAS = 1 << 13
    fake_pf.AFM_PF_OP_OPM_HAS_OUT_BIAS = 1 << 14
    fake_pf.AFM_PF_NORM_LN = 0
    fake_pf._resolve_pair_masks_ref = lambda jnp_m, flags, l_dim, sm, pm: (sm, pm, pm if pm is not None else jnp_m.ones((l_dim, l_dim), jnp_m.uint8))
    fake_pf._opm_jax = lambda jnp_m, m, mm, sw, ow, cfg, seq_mask=None: jnp_m.zeros((int(m.shape[1]), int(m.shape[1]), int(ow["out_w"].shape[0])), jnp_m.float32)
    fake_pf._msa_pwa_jax = lambda jax_m, jnp_m, m, z, sm, pw, cfg, pair_mask=None, msa_mask=None: jnp_m.zeros_like(m)
    fake_pf._transition_jax = lambda jax_m, jnp_m, x, tw, cfg, s_cond=None: jnp_m.zeros_like(x)

    fake_backend = types.ModuleType("ariax_formers.tpu.backend")
    fake_backend._static_mask_is_all_valid = lambda *a, **kw: True
    fake_backend._static_triattn_mask_semantics_ok = lambda *a, **kw: True
    fake_backend._af3_dispatch_trimul_block = lambda jnp_m, jax_m, pf, tm, z, *a, **kw: (z, True)
    fake_backend._af3_dispatch_triattn_block = lambda jnp_m, jax_m, pf, pt, z, *a, **kw: (z, True)
    fake_backend._af3_dispatch_pair_transition = lambda jnp_m, jax_m, pf, ptr, z, *a, **kw: (z, True)

    fake_remat = types.ModuleType("ariax_formers.tpu._tpu_remat")
    fake_remat._SINGLE_BLOCK_POLICIES = {"save_tri_stat_msa": lambda *a: True, "block": None}

    fake_tr = types.ModuleType("ariax_formers.tpu._pallas_transition_tpu")
    fake_tm = types.ModuleType("ariax_formers.tpu._pallas_trimul_mosaic")

    import ariax_formers.tpu as tpu_pkg

    monkeypatch.setitem(sys.modules, "ariax_formers.jax.pairformer_ops", fake_pf)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", fake_backend)
    monkeypatch.setattr(tpu_pkg, "backend", fake_backend, raising=False)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._tpu_remat", fake_remat)
    monkeypatch.setattr(tpu_pkg, "_tpu_remat", fake_remat, raising=False)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_transition_tpu", fake_tr)
    monkeypatch.setattr(tpu_pkg, "_pallas_transition_tpu", fake_tr, raising=False)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_trimul_mosaic", fake_tm)
    monkeypatch.setattr(tpu_pkg, "_pallas_trimul_mosaic", fake_tm, raising=False)

    call_log: list[str] = []
    monkeypatch.setattr(_af3_pallas, "af3_msa_opm_xla_bf16", lambda m, z, *a, **kw: (call_log.append("xla"), z)[1])
    monkeypatch.setattr(_af3_pallas, "af3_msa_opm_bf16", lambda m, z, *a, **kw: (call_log.append("pallas"), z)[1])
    monkeypatch.setattr(_af3_pallas, "af3_msa_opm_stream_bf16", lambda m, z, *a, **kw: (call_log.append("stream"), z)[1])
    monkeypatch.setattr(_af3_pallas, "af3_msa_pair_weighted_averaging_bf16", lambda m, z, *a, **kw: (call_log.append(f"pwa:{kw.get('chunk_size')}"), m)[1])
    monkeypatch.setattr(_af3_pallas, "af3_msa_transition_bf16", lambda m, *a, **kw: m)

    def _mk_blk() -> dict[str, dict[str, Any]]:
        return {
            "msa_opm": {"ln_scale": jnp.ones((8,), jnp.float32), "left_w": jnp.ones((4, 8), jnp.bfloat16), "right_w": jnp.ones((4, 8), jnp.bfloat16), "out_w": jnp.ones((8, 16), jnp.bfloat16)},
            "msa_pwa": {"ln_m_scale": jnp.ones((8,), jnp.float32), "ln_z_scale": jnp.ones((8,), jnp.float32), "z_proj_w": jnp.ones((2, 8), jnp.bfloat16), "v_w": jnp.ones((8, 8), jnp.bfloat16), "g_w": jnp.ones((8, 8), jnp.bfloat16), "o_w": jnp.ones((8, 8), jnp.bfloat16)},
            "msa_trans": {"ln_scale": jnp.ones((8,), jnp.float32), "w_a": jnp.ones((16, 8), jnp.bfloat16), "w_b": jnp.ones((16, 8), jnp.bfloat16), "w_out": jnp.ones((8, 16), jnp.bfloat16)},
            "tm_out": {}, "tm_in": {}, "ta_start": {}, "ta_end": {}, "pair_trans": {},
        }

    stacked = _af3_pallas.stack_af3_block_weights([_mk_blk(), _mk_blk()])
    cfg = {
        "op_flags": fake_pf.AFM_PF_OP_TRANS_SWIGLU | (fake_pf.AFM_PF_OP_MSA_OPM_AFTER_PWA if opm_after_pwa else 0),
        "norm_kind": fake_pf.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "opm_eps": 1e-3,
        "attn_mask_bias": -1e9,
        "H_m": 2, "D_m": 4, "H_tri": 2, "D_tri": 4,
    }
    # Pretend L=512, S=32 to trigger auto forward-inference split without allocating 512x512.
    m_small = jnp.zeros((32, 512, 8), jnp.bfloat16)
    z_small = jnp.zeros((512, 512, 8), jnp.bfloat16)
    m_out, z_out = _af3_pallas.af3_msa_module_scan_tpu(
        m_small, z_small, stacked, cfg, pwa_chunk_size=16, is_inference=True, chip_version="v6e"
    )
    assert m_out.shape == m_small.shape and z_out.shape == z_small.shape
    assert trace["custom_vjp_defs"] == 1
    assert call_log[:2] == (["pwa:None", "xla"] if opm_after_pwa else ["xla", "pwa:None"])

    # Active VJP (_fwd) must stay on proven Pallas OPM path (never regress F+B).
    cvjp = trace["last_custom_vjp"]
    w_leaves = env["jax"].tree_util.tree_leaves(stacked)
    call_log.clear()
    cvjp.call_fwd_for_test(
        m_small, z_small, jnp.zeros((), jnp.uint8), jnp.zeros((), jnp.uint8),
        jnp.zeros((), jnp.uint8), jnp.zeros((), jnp.uint8), jnp.zeros((), jnp.float32),
        *w_leaves,
        perturbed_mask=(True, True, False, False, False, False, False, *([False] * len(w_leaves))),
    )
    assert call_log[:2] == (["pwa:None", "pallas"] if opm_after_pwa else ["pallas", "pwa:None"])

    # stream mode invokes streaming OPM directly (no split).
    call_log.clear()
    _af3_pallas.af3_msa_module_scan_tpu(
        m_small, z_small, stacked, cfg, msa_fwd_mode="stream", pwa_chunk_size=16, chip_version="v6e"
    )
    assert call_log[:2] == (["pwa:None", "stream"] if opm_after_pwa else ["stream", "pwa:None"])


# ---------------------------------------------------------------------------
# 3. v6e 256x256 MXU tiling & VMEM guard checks + B=5 Diffusion sharing
# ---------------------------------------------------------------------------


def test_v6e_256x256_tile_selection_and_vmem_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _install_fake_jax(monkeypatch, is_tpu=True, hw_info=(128 * 1024 * 1024, 256, "v6e"))
    import ariax_formers.tpu as tpu_pkg

    sys.modules.pop("ariax_formers.tpu._pallas_trimul_mosaic", None)
    if hasattr(tpu_pkg, "_pallas_trimul_mosaic"):
        monkeypatch.delattr(tpu_pkg, "_pallas_trimul_mosaic", raising=False)
    from ariax_formers.tpu import _pallas_trimul_mosaic as tm

    for l_dim in (512, 768, 1024):
        cfg = tm.select_mxu_tile_config(l_dim, 128, chip_version="v6e", mxu_column_size=256, vmem_bytes=128 * 1024 * 1024)
        assert cfg["use_mxu256"] is True
        assert (cfg["bm"], cfg["bn"], cfg["bk"]) == (256, 256, 256)
        assert cfg["est_tile_bytes"] <= 96 * 1024 * 1024

    # Non-256-divisible L=640 and small L=384 fall back cleanly to 128.
    assert tm.select_mxu_tile_config(640, 128, chip_version="v6e", mxu_column_size=256)["use_mxu256"] is False
    assert tm.select_mxu_tile_config(384, 128, chip_version="v6e", mxu_column_size=256)["use_mxu256"] is False

    # Tight VMEM budget (< tile bytes) blocks 256 tiles.
    tight = tm.select_mxu_tile_config(1024, 128, chip_version="v6e", mxu_column_size=256, vmem_bytes=4 * 1024 * 1024)
    assert tight["use_mxu256"] is False

    # v5e / v5p strictly preserve 128-tile fallback.
    for chip, mxu, vmem in (("v5e", 128, 128 * 1024 * 1024), ("v5p", 128, 64 * 1024 * 1024)):
        cfg_old = tm.select_mxu_tile_config(1024, 128, chip_version=chip, mxu_column_size=mxu, vmem_bytes=vmem)
        assert cfg_old["use_mxu256"] is False
        assert (cfg_old["bm"], cfg_old["bn"], cfg_old["bk"]) == (128, 128, 128)

    # s2_pad_n aligns 736->768 and 992->1024 on v6e, skips 480, keeps 608->640.
    assert tm._select_trimul_s2_pad_n(736, enabled=True, chip_version="v6e") == 768
    assert tm._select_trimul_s2_pad_n(992, enabled=True, chip_version="v6e") == 1024
    assert tm._select_trimul_s2_pad_n(608, enabled=True, chip_version="v6e") == 640
    assert tm._select_trimul_s2_pad_n(480, enabled=True, chip_version="v6e") == 480

    # TriMulMosaicPlan populates mxu_tile_* fields for v6e L=1024.
    plan = tm.select_trimul_mosaic_tiles(1024, 128, vmem_bytes=128 * 1024 * 1024, num_cores=1)
    assert plan.use_mxu256 is True
    assert (plan.mxu_tile_m, plan.mxu_tile_n, plan.mxu_tile_k) == (256, 256, 256)

    # Verify tiled Stage-2 Mosaic kernel registration & grid geometry for all 3 equations.
    trace = env["trace"]
    for eq in ("ikc,jkc->ijc", "kjc,kic->ijc", "kic,kjc->ijc"):
        tm._cached_stage2_fwd_tiled_mosaic_call(1024, 128, 4, 256, 256, 256, 96 * 1024 * 1024, env["jnp"].bfloat16, eq, False)
    assert len(trace["pallas_calls"]) == 3
    for kw in trace["pallas_calls"]:
        assert kw["grid"] == (32, 4, 4, 4)
        assert kw["compiler_params"]["dimension_semantics"] == ("parallel", "parallel", "parallel", "arbitrary")


def test_diffusion_b5_shared_adaln_and_bias_sample_loop_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _install_fake_jax(monkeypatch, is_tpu=False)
    jnp = env["jnp"]
    trace = env["trace"]

    fake_pf = types.ModuleType("ariax_formers.jax.pairformer_ops")
    fake_pf.AFM_PF_OP_SINGLE_Q_BIAS = 1 << 9
    fake_pf.AFM_PF_OP_SINGLE_GO_BIAS = 1 << 10
    fake_pf.AFM_PF_OP_TRANS_SWIGLU = 1 << 2
    fake_pf.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS = 1 << 5
    fake_pf.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS = 1 << 16
    fake_pf._resolve_pair_masks_ref = lambda jnp_m, flags, l_dim, sm, pm: (sm, pm, None)
    monkeypatch.setitem(sys.modules, "ariax_formers.jax.pairformer_ops", fake_pf)

    rng = np.random.default_rng(777)
    b_sz, l_dim, c_s, h_s, d_s, h_tr = 5, 8, 16, 4, 4, 32
    a_np = rng.standard_normal((b_sz, l_dim, c_s)).astype(np.float32) * 0.2
    sc_np = rng.standard_normal((1, l_dim, c_s)).astype(np.float32) * 0.2
    pb_np = rng.standard_normal((h_s, l_dim, l_dim)).astype(np.float32) * 0.15
    sm_np = np.ones((l_dim,), dtype=np.uint8)
    sm_np[-1] = 0
    a_np[:, -1, :] = np.nan
    sc_np[:, -1, :] = np.nan
    pb_np[:, -1, :] = np.nan
    pb_np[:, :, -1] = np.nan

    def _w(o: int, i: int) -> Any:
        return jnp.asarray(rng.standard_normal((o, i)).astype(np.float32) * 0.1, jnp.float32)

    def _ones(d: int) -> Any:
        return jnp.asarray(np.ones((d,), np.float32), jnp.float32)

    def _b(d: int) -> Any:
        return jnp.asarray(rng.standard_normal((d,)).astype(np.float32) * 0.05, jnp.float32)

    blk = {
        "single_apb": {
            "adaln_s_ln_scale": _ones(c_s), "adaln_gamma_w": _w(c_s, c_s), "adaln_gamma_b": _b(c_s),
            "adaln_beta_w": _w(c_s, c_s), "og_w": _w(c_s, c_s), "og_b": _b(c_s),
            "q_w": _w(h_s * d_s, c_s), "q_b": _b(h_s * d_s),
            "k_w": _w(h_s * d_s, c_s), "v_w": _w(h_s * d_s, c_s),
            "g_w": _w(h_s * d_s, c_s), "g_b": _b(h_s * d_s),
            "o_w": _w(c_s, h_s * d_s), "o_b": _b(c_s),
        },
        "single_trans": {
            "adaln_s_ln_scale": _ones(c_s), "adaln_gamma_w": _w(c_s, c_s), "adaln_gamma_b": _b(c_s),
            "adaln_beta_w": _w(c_s, c_s), "og_w": _w(c_s, c_s), "og_b": _b(c_s),
            "w_a": _w(h_tr, c_s), "w_b": _w(h_tr, c_s), "w_out": _w(c_s, h_tr),
        },
    }
    stacked = _af3_pallas.stack_af3_block_weights([blk, blk])
    cfg = {
        "op_flags": (
            fake_pf.AFM_PF_OP_TRANS_SWIGLU
            | fake_pf.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
            | fake_pf.AFM_PF_OP_SINGLE_Q_BIAS
            | fake_pf.AFM_PF_OP_SINGLE_GO_BIAS
        ),
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_s": h_s,
        "D_s": d_s,
    }
    a_j = jnp.asarray(a_np, jnp.float32)
    sc_j = jnp.asarray(sc_np, jnp.float32)
    pb_j = jnp.asarray(pb_np, jnp.float32)
    sm_j = jnp.asarray(sm_np, jnp.uint8)

    trace["scan_calls"] = 0
    y_batched = np.asarray(
        _af3_pallas.af3_diffusion_transformer_scan_tpu(
            a_j, sc_j, stacked, cfg, pair_bias_in=pb_j, seq_mask=sm_j, sample_loop_min_l=10_000
        )
    )
    assert trace["scan_calls"] == 1  # only outer block scan

    trace["scan_calls"] = 0
    y_looped = np.asarray(
        _af3_pallas.af3_diffusion_transformer_scan_tpu(
            a_j, sc_j, stacked, cfg, pair_bias_in=pb_j, seq_mask=sm_j, sample_loop_min_l=8
        )
    )
    assert trace["scan_calls"] == 3  # 1 outer block scan + 2 inner B-sample scans
    assert np.all(np.isfinite(y_batched[:, :-1]))
    assert np.all(np.isfinite(y_looped[:, :-1]))
    np.testing.assert_allclose(y_looped[:, :-1], y_batched[:, :-1], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. plugins/alphafold3.py TPU + CUDA dispatch, explicit_api & unpatch
# ---------------------------------------------------------------------------


def test_alphafold3_plugin_tpu_cuda_explicit_api_and_unpatch(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakePFI:
        with_single = True

        def __call__(self, act: Any, pair_mask: Any, single_act: Any = None, seq_mask: Any = None, is_training: Any = False, is_inference: Any = False) -> Any:
            return ("stock_pf", act, single_act, pair_mask, seq_mask, is_training, is_inference)

    class _FakeEvoIter:
        def __call__(self, activations: Any, masks: Any, is_training: Any = False, is_inference: Any = False) -> Any:
            return {"msa": ("stock_msa", activations["msa"]), "pair": ("stock_pair", activations["pair"])}

    class _FakeTransformer:
        def __call__(self, act: Any, mask: Any, single_cond: Any, pair_cond: Any, is_training: Any = False, is_inference: Any = False) -> Any:
            return ("stock_diff", act, mask, single_cond, pair_cond)

    root = types.ModuleType("alphafold3")
    mod_modules = types.ModuleType("alphafold3.model.network.modules")
    mod_modules.PairFormerIteration = _FakePFI
    mod_modules.EvoformerIteration = _FakeEvoIter
    mod_diff = types.ModuleType("alphafold3.model.network.diffusion_transformer")
    mod_diff.Transformer = _FakeTransformer
    monkeypatch.setitem(sys.modules, "alphafold3", root)
    monkeypatch.setitem(sys.modules, "alphafold3.model", types.ModuleType("alphafold3.model"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network", types.ModuleType("alphafold3.model.network"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", mod_modules)
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.diffusion_transformer", mod_diff)

    orig_pf_call = _FakePFI.__call__
    orig_evo_call = _FakeEvoIter.__call__
    orig_diff_call = _FakeTransformer.__call__

    saved = (af3_plugin._AF3_FFI_EXPLICIT, af3_plugin._AF3_FFI_BACKEND, af3_plugin._AF3_FFI_REGISTERED)
    af3_plugin.unpatch_alphafold3()
    try:
        # 1) __ariax_formers_explicit_api__ = 1 opts out at patch time.
        root.__ariax_formers_explicit_api__ = 1
        assert af3_plugin.patch_alphafold3().reason == "explicit_api"
        del root.__ariax_formers_explicit_api__

        # 2) TPU dispatch handles PairFormerIteration, EvoformerIteration, and Transformer.
        tpu_seen: list[tuple[str, dict[str, Any]]] = []

        class _MockTpuBackend:
            name = "tpu"
            backend_name = "tpu"
            supports_coarse_trunk = False
            supports_fine_ops = True
            supported_precisions = ("exact",)

            def is_available(self) -> bool:
                return True

            def get_af3_ops(self) -> dict[str, Any]:
                def _disp(cname: str, inst: Any, *args: Any, **kw: Any) -> Any:
                    tpu_seen.append((cname, dict(kw)))
                    if cname == "PairformerIteration":
                        return (("tpu_s", cname, kw.get("is_inference")), ("tpu_z", cname))
                    if cname == "MsaModule":
                        return (("tpu_m", cname, kw.get("is_inference")), ("tpu_z", cname))
                    return f"tpu_ok:{cname}:{kw.get('is_inference')}"

                return {
                    "PairformerIteration": _disp,
                    "MsaModule": _disp,
                    "DiffusionTransformer": _disp,
                }

        tpu_mod = types.ModuleType("ariax_formers.tpu.backend")
        tpu_mod.get_tpu_af2_backend = lambda: _MockTpuBackend()
        monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", tpu_mod)
        monkeypatch.setenv("AFM_BACKEND", "tpu")
        af3_plugin._AF3_FFI_EXPLICIT = False
        af3_plugin._AF3_FFI_BACKEND = af3_plugin._lazy_af3_ffi_backend

        res = af3_plugin.patch_alphafold3()
        assert res.active is True
        assert "alphafold3.model.network.modules.PairFormerIteration.__call__" in res.patched_symbols
        assert "alphafold3.model.network.modules.EvoformerIteration.__call__" in res.patched_symbols
        assert "alphafold3.model.network.diffusion_transformer.Transformer.__call__" in res.patched_symbols
        # Pair-first return (z_out, s_out) for PairFormerIteration(with_single=True).
        assert _FakePFI()("z", "pm", "s", "sm", is_inference=True) == (("tpu_z", "PairformerIteration"), ("tpu_s", "PairformerIteration", True))
        # Dict return {'msa', 'pair'} for EvoformerIteration.
        assert _FakeEvoIter()({"msa": "m", "pair": "z"}, {"msa": "mm", "pair": "pm"}, is_inference=True) == {
            "msa": ("tpu_m", "MsaModule", True),
            "pair": ("tpu_z", "MsaModule"),
        }
        assert _FakeTransformer()("a", "sm", "sc", "pc", is_inference=True) == "tpu_ok:DiffusionTransformer:True"
        assert tpu_seen[2][1]["seq_mask"] == "sm"
        assert tpu_seen[2][1]["z_in"] == "pc"

        # Training mode passes through cleanly.
        assert _FakePFI()("z", "pm", "s", "sm", is_training=True)[0] == "stock_pf"
        # Runtime __ariax_formers_explicit_api__ opt-out passes through cleanly.
        root.__ariax_formers_explicit_api__ = 1
        assert _FakePFI()("z", "pm", "s", "sm")[0] == "stock_pf"
        del root.__ariax_formers_explicit_api__

        # Explicit CUDA backend blocked under AFM_BACKEND=tpu, metal, cpu and AFM_DISABLE=1.
        cuda_calls: list[str] = []
        af3_plugin.set_af3_ffi_backend(
            lambda cname, *a, **kw: (cuda_calls.append(cname), (("cuda_s", cname), ("cuda_z", cname)))[1]
        )
        for blocked in ("tpu", "metal", "cpu"):
            monkeypatch.setenv("AFM_BACKEND", blocked)
            assert af3_plugin._explicit_af3_backend_allowed() is False
        monkeypatch.setenv("AFM_BACKEND", "cuda")
        monkeypatch.setenv("AFM_DISABLE", "1")
        assert af3_plugin._explicit_af3_backend_allowed() is False
        monkeypatch.delenv("AFM_DISABLE", raising=False)
        assert af3_plugin._explicit_af3_backend_allowed() is True

        # CUDA dispatch fires on bf16 activations when allowed (pair-first return).
        bf16_s = types.SimpleNamespace(shape=(16, 16), ndim=2, dtype=_FAKE_BF16)
        bf16_z = types.SimpleNamespace(shape=(16, 16, 16), ndim=3, dtype=_FAKE_BF16)
        assert _FakePFI()(bf16_z, "pm", bf16_s, "sm") == (("cuda_z", "PairformerIteration"), ("cuda_s", "PairformerIteration"))
        assert cuda_calls == ["PairformerIteration"]

        # Clean unpatch restores original __call__ methods.
        u = af3_plugin.unpatch_alphafold3()
        assert u.active is False and u.reason == "unpatched"
        assert _FakePFI.__call__ is orig_pf_call
        assert _FakeEvoIter.__call__ is orig_evo_call
        assert _FakeTransformer.__call__ is orig_diff_call
    finally:
        af3_plugin.unpatch_alphafold3()
        af3_plugin._AF3_FFI_EXPLICIT, af3_plugin._AF3_FFI_BACKEND, af3_plugin._AF3_FFI_REGISTERED = saved


# ---------------------------------------------------------------------------
# 5. Scoped torch_xla / TorchTPU bridge tests
# ---------------------------------------------------------------------------


def _xla_stub(shape: tuple[int, ...], dtype: str = "torch.bfloat16", device: str = "xla:0") -> Any:
    return types.SimpleNamespace(shape=shape, dtype=dtype, device=types.SimpleNamespace(type=device.split(":")[0]))


def test_torch_xla_bridge_eligibility_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    txla_bridge._set_torch_xla_runtime_override({"mode": "jax_op", "jax_op_fn": lambda fn, *a: fn(*a)})
    try:
        z = _xla_stub((256, 256, 128))
        s = _xla_stub((256, 384))
        m = _xla_stub((32, 256, 64))

        pf_desc = {"family": "pairformer", "n_blocks": 4, "C_z": 128, "H_tri": 4, "D_tri": 32, "C_s": 384, "H_s": 16, "D_s": 24}
        noseq_desc = {"family": "pairformer_noseq", "n_blocks": 2, "C_z": 128, "H_tri": 4, "D_tri": 32}
        msa_desc = {"family": "msa_module", "n_blocks": 4, "C_z": 128, "H_tri": 4, "D_tri": 32, "C_m": 64, "H_m": 4, "D_m": 16, "C_opm": 32}

        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, z, s=s) == (True, "ok")
        assert txla_bridge.can_dispatch_torch_xla_trunk(noseq_desc, z) == (True, "ok")
        assert txla_bridge.can_dispatch_torch_xla_trunk(msa_desc, z, m=m) == (True, "ok")

        # Reject out-of-scope families cleanly.
        for bad_fam in ("diffusion_transformer", "atom_transformer", "atom_swa_transformer", "mpnn", "kabsch_svd", "esmfold2", "esmc"):
            ok, reason = txla_bridge.can_dispatch_torch_xla_trunk({"family": bad_fam, "n_blocks": 1, "C_z": 128}, z)
            assert not ok and reason == f"unsupported_family:{bad_fam}"

        # Reject non-xla devices, training mode, dynamic shapes, RMSNorm, double_gated, env kills.
        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, _xla_stub((256, 256, 128), device="cpu"), s=s)[0] is False
        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, _xla_stub((256, 256, 128), device="cuda:0"), s=s)[0] is False
        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, z, s=s, is_training=True)[1] == "training_mode_fail_open"
        sym_z = _xla_stub((object(), 256, 128))
        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, sym_z)[1] == "non_static_or_non_square_z"
        assert txla_bridge.can_dispatch_torch_xla_trunk(dict(pf_desc, norm_kind="RMSNorm"), z, s=s)[0] is False
        assert txla_bridge.can_dispatch_torch_xla_trunk(dict(pf_desc, trans_kind="double_gated"), z, s=s)[0] is False
        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, z, s=s, env={"AFM_DISABLE": "1"})[1] == "disabled_by_env"
        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, z, s=s, env={"AFM_TPU_TORCH_XLA": "0"})[1] == "torch_xla_disabled_by_env"
        assert txla_bridge.can_dispatch_torch_xla_trunk(pf_desc, z, s=s, env={"AFM_BACKEND": "cuda"})[0] is False
    finally:
        txla_bridge._set_torch_xla_runtime_override(None)


def test_torch_xla_bridge_weight_translation_and_mock_jax_op_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _install_fake_jax(monkeypatch, is_tpu=True)
    jnp = env["jnp"]

    # Translate full PyTorch dict with fused TriMul projections + exact flag mapping.
    w_dict = {
        "b0.tm_out.ln_in.w": torch.ones(16),
        "b0.tm_out.ln_out.w": torch.ones(16),
        "b0.tm_out.fused_p_w": torch.randn(32, 16),
        "b0.tm_out.fused_g_w": torch.randn(32, 16),
        "b0.tm_out.o.w": torch.randn(16, 16),
        "b0.tm_out.go.w": torch.randn(16, 16),
        "b0.tz.ln.w": torch.ones(16),
        "b0.tz.a.w": torch.randn(32, 16),
        "b0.tz.b.w": torch.randn(32, 16),
        "b0.tz.o.w": torch.randn(16, 32),
        "b0.opm.ln.w": torch.ones(8),
        "b0.opm.a.w": torch.randn(4, 8),
        "b0.opm.b.w": torch.randn(4, 8),
        "b0.opm.o.w": torch.randn(16, 16),
        "b0.opm.o.b": torch.randn(16),
        "b0.pwa.ln_m.w": torch.ones(8),
        "b0.pwa.ln_z.w": torch.ones(16),
        "b0.pwa.b.w": torch.randn(2, 16),
        "b0.pwa.v.w": torch.randn(8, 8),
        "b0.pwa.g.w": torch.randn(8, 8),
        "b0.pwa.o.w": torch.randn(8, 8),
        "b0.tm.ln.w": torch.ones(8),
        "b0.tm.a.w": torch.randn(16, 8),
        "b0.tm.b.w": torch.randn(16, 8),
        "b0.tm.o.w": torch.randn(8, 16),
    }
    msa_desc = {
        "family": "msa_module",
        "n_blocks": 1,
        "C_z": 16,
        "H_tri": 4,
        "D_tri": 4,
        "C_m": 8,
        "H_m": 2,
        "D_m": 4,
        "C_opm": 4,
        "use_swiglu": True,
        "opm_after_pwa": True,
        "use_bias": True,
        "skip_triattn": True,
        "single_track": False,
    }
    blocks, cfg = txla_bridge.translate_torch_weights_to_af3_blocks(
        w_dict, msa_desc, zeros_fn=lambda sh, dt: torch.zeros(sh)
    )
    assert len(blocks) == 1
    assert "ta_start" not in blocks[0] and "single_apb" not in blocks[0]
    assert torch.allclose(blocks[0]["tm_out"]["left_p_w"], w_dict["b0.tm_out.fused_p_w"][:16])
    assert torch.allclose(blocks[0]["tm_out"]["right_p_w"], w_dict["b0.tm_out.fused_p_w"][16:])
    assert blocks[0]["tm_out"]["out_p_b"].shape == (16,)
    assert cfg["op_flags"] & (1 << 2)   # use_swiglu
    assert cfg["op_flags"] & (1 << 20)  # opm_after_pwa
    assert cfg["op_flags"] & (1 << 11)  # trimul use_bias
    assert cfg["op_flags"] & (1 << 0)   # skip_triattn
    assert not (cfg["op_flags"] & (1 << 3))  # single_track=False

    # Mock jax_op round-trip for both Pairformer and MSAModule (ensures zero None args!).
    seen_calls: list[tuple[str, int, bool]] = []

    def _mock_jax_op(fn: Any, *args: Any) -> Any:
        assert all(a is not None for a in args), "jax_op must receive only non-None tensor args"
        jax_args = [jnp.asarray(np.asarray(a, dtype=np.float32), jnp.bfloat16) if isinstance(a, torch.Tensor) else jnp.zeros(a.shape, jnp.bfloat16) for a in args]
        return fn(*jax_args)

    monkeypatch.setattr(
        _af3_pallas,
        "af3_pairformer_scan_tpu",
        lambda s_a, z_a, st, c, **kw: (seen_calls.append(("pf", int(c["op_flags"]), bool(kw.get("is_inference")))), (s_a, z_a))[1],
    )
    monkeypatch.setattr(
        _af3_pallas,
        "af3_msa_module_scan_tpu",
        lambda m_a, z_a, st, c, **kw: (seen_calls.append(("msa", int(c["op_flags"]), bool(kw.get("is_inference")))), (m_a, z_a))[1],
    )

    txla_bridge._set_torch_xla_runtime_override({"mode": "jax_op", "jax_op_fn": _mock_jax_op})
    try:
        z_xla = _xla_stub((16, 16, 16))
        s_xla = _xla_stub((16, 16))
        m_xla = _xla_stub((4, 16, 8))
        pf_desc = {"family": "pairformer", "n_blocks": 1, "C_z": 16, "H_tri": 4, "D_tri": 4, "C_s": 16, "use_swiglu": True, "single_track": True}
        pf_res = txla_bridge.run_torch_xla_pairformer(pf_desc, s_xla, z_xla, w_dict, is_inference=True)
        assert pf_res is not None and pf_res[0].shape == (16, 16) and pf_res[1].shape == (16, 16, 16)

        noseq_res = txla_bridge.run_torch_xla_pairformer(dict(pf_desc, family="pairformer_noseq", single_track=False), None, z_xla, w_dict)
        assert noseq_res is not None and noseq_res[0] is None and noseq_res[1].shape == (16, 16, 16)

        msa_res = txla_bridge.run_torch_xla_msa_module(msa_desc, m_xla, z_xla, w_dict, is_inference=True, msa_fwd_mode="stream")
        assert msa_res is not None and msa_res[0].shape == (4, 16, 8) and msa_res[1].shape == (16, 16, 16)
        assert [c[0] for c in seen_calls] == ["pf", "pf", "msa"]
        assert seen_calls[0][2] is True and seen_calls[1][2] is False and seen_calls[2][2] is True

        # Fail-open when jax_op raises.
        txla_bridge._set_torch_xla_runtime_override({"mode": "jax_op", "jax_op_fn": lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))})
        assert txla_bridge.run_torch_xla_msa_module(msa_desc, m_xla, z_xla, w_dict) is None
    finally:
        txla_bridge._set_torch_xla_runtime_override(None)
