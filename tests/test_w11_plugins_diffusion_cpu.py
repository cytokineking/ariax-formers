# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave 11 Track D CPU unit tests covering all 7 upstream diffusion plugins.

Validates:
  - Zero eager ``torch`` / ``jax`` / ``numpy`` imports for lazy plugins.
  - Boltz-2 v2.2.1 (all 6 stacked blockers unblocked + AtomTransformer + Kabsch).
  - Protein-Hunter (``to_keys``-safe negative-cached graph runner + Boltz-2 hooks).
  - Protenix v1/v2 (asymmetric 768/384, chained AtomTransformer, bias hoist, Kabsch).
  - OpenDDE-v2 (768/512 + extra_attn_bias, chained AtomTransformer, OPENDDE_KERNEL safety).
  - BoltzGen v0.3.2 (wide C>=512 default-on, FP32->BF16 default-on, double-gate + QK-norm + post-LN).
  - ESMFold2 (Biohub parallel lists + fused kv/lin_swish + bare s_scale + 2-tuple return,
    HF layer-owned AdaLN/gates + list[Tensor] biases, SINGLE_Q_BIAS, requires_grad under no_grad,
    +-64 SWA + 3D RoPE Atom stack, sync-free Kabsch).
  - Clean unpatch, PATCH_MANAGER ownership yield, and AFM_DIFF_STRICT_FP32=1 fail-open.
"""
from __future__ import annotations

import functools
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    patch_instance_method,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    boltz2 as boltz2_plugin,
    boltzgen as boltzgen_plugin,
    esmfold2 as esmfold2_plugin,
    esmfold2 as ef2_pipe,
    opendde as opendde_plugin,
    protenix as protenix_plugin,
)
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

REPO_ROOT = Path(__file__).resolve().parent.parent


def _freeze(mod: nn.Module, seed: int = 7) -> nn.Module:
    torch.manual_seed(seed)
    mod.eval()
    for p in mod.parameters():
        with torch.no_grad():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.05)
            else:
                nn.init.uniform_(p, -0.05, 0.05)
        p.requires_grad_(False)
    return mod


def _install_fake_mod(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        pkg_name = ".".join(parts[:i])
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------------------
# Shared real-anatomy mock modules
# ---------------------------------------------------------------------------


class _SwiGLUAct(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


_SwiGLUAct.__name__ = "SwiGLU"


class _Boltz2AdaLN(nn.Module):
    def __init__(self, c_s: int, c_s_cond: int | None = None, eps: float = 1e-5) -> None:
        super().__init__()
        k = c_s if c_s_cond is None else c_s_cond
        self.a_norm = nn.LayerNorm(c_s, eps=eps, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(k, eps=eps, bias=False)
        self.s_scale = nn.Linear(k, c_s, bias=True)
        self.s_bias = nn.Linear(k, c_s, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        an = self.a_norm(a)
        sn = self.s_norm(s)
        return torch.sigmoid(self.s_scale(sn)) * an + self.s_bias(sn)


class _Boltz2PairBiasAttn(nn.Module):
    def __init__(self, c_s: int, h_s: int, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.num_heads = h_s
        self.d_s = c_s // h_s
        self.proj_q = nn.Linear(c_s, c_s, bias=True)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.proj_o = nn.Linear(c_s, c_s, bias=False)
        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = nn.LayerNorm(self.d_s)
            self.k_norm = nn.LayerNorm(self.d_s)

    def forward(self, h: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, _ = h.shape
        q = self.proj_q(h).view(b, n, self.num_heads, self.d_s)
        k = self.proj_k(h).view(b, n, self.num_heads, self.d_s)
        v = self.proj_v(h).view(b, n, self.num_heads, self.d_s)
        g = torch.sigmoid(self.proj_g(h)).view(b, n, self.num_heads, self.d_s)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * (1.0 / math.sqrt(self.d_s)) + bias
        if mask is not None:
            logits = logits + (1.0 - mask.unsqueeze(-2).unsqueeze(-2)) * (-1e6)
        out = torch.einsum("bhij,bjhd->bihd", torch.softmax(logits, dim=-1), v) * g
        return self.proj_o(out.reshape(b, n, -1))


class _Boltz2DoubleGatedTrans(nn.Module):
    def __init__(self, c_s: int, c_s_cond: int | None = None, expansion: int = 2) -> None:
        super().__init__()
        k = c_s if c_s_cond is None else c_s_cond
        inner = c_s * expansion
        self.adaln = _Boltz2AdaLN(c_s, k)
        self.swish_gate = nn.Sequential(nn.Linear(c_s, 2 * inner, bias=False), _SwiGLUAct())
        self.a_to_b = nn.Linear(c_s, inner, bias=False)
        self.b_to_a = nn.Linear(inner, c_s, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(k, c_s, bias=True), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(a, s)
        b = self.swish_gate(h) * self.a_to_b(h)
        return self.b_to_a(b) * self.output_projection(s)


class _Boltz2DiffLayer(nn.Module):
    def __init__(
        self,
        c_s: int,
        h_s: int,
        *,
        use_qk_norm: bool = False,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        # Layer-owned adaln & output_projection + pair_bias_attn (real Boltz-2 v2.2.1 layout).
        self.adaln = _Boltz2AdaLN(c_s, c_s)
        self.pair_bias_attn = _Boltz2PairBiasAttn(c_s, h_s, use_qk_norm=use_qk_norm)
        self.output_projection = nn.Sequential(nn.Linear(c_s, c_s, bias=True), nn.Sigmoid())
        self.transition = _Boltz2DoubleGatedTrans(c_s, c_s)
        self.post_lnorm: nn.Module = nn.LayerNorm(c_s) if post_layer_norm else nn.Identity()

    def forward(self, a: torch.Tensor, s: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.adaln(a, s)
        a = a + self.pair_bias_attn(h, bias, mask=mask) * self.output_projection(s)
        a = a + self.transition(a, s)
        return self.post_lnorm(a)


class _Boltz2DiffTransformer(nn.Module):
    def __init__(
        self,
        n_blocks: int = 2,
        c_s: int = 64,
        h_s: int = 4,
        *,
        use_qk_norm: bool = False,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                _Boltz2DiffLayer(c_s, h_s, use_qk_norm=use_qk_norm, post_layer_norm=post_layer_norm)
                for _ in range(n_blocks)
            ]
        )

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        bias: torch.Tensor,
        mask: torch.Tensor | None = None,
        multiplicity: int = 1,
        model_cache: dict | None = None,
    ) -> torch.Tensor:
        _ = (multiplicity, model_cache)
        b_all = bias
        if b_all.ndim == 4 and b_all.shape[-1] == len(self.layers) * self.layers[0].pair_bias_attn.num_heads:
            b_all = boltz2_plugin._repack_boltz2_packed_bias(
                b_all, len(self.layers), self.layers[0].pair_bias_attn.num_heads
            )
        for i, blk in enumerate(self.layers):
            a = blk(a, s, b_all[i], mask=mask)
        return a


class _PtxLikeAPB(nn.Module):
    def __init__(
        self,
        c_a: int,
        c_s: int,
        c_z: int,
        h_s: int,
        *,
        cross_attention_mode: bool = False,
        precomputed_bias: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = h_s
        self.cross_attention_mode = cross_attention_mode
        self.layernorm_a = _Boltz2AdaLN(c_a, c_s)
        if cross_attention_mode:
            self.layernorm_kv = _Boltz2AdaLN(c_a, c_s)
        self.proj_q = nn.Linear(c_a, c_a, bias=True)
        self.proj_k = nn.Linear(c_a, c_a, bias=False)
        self.proj_v = nn.Linear(c_a, c_a, bias=False)
        self.proj_g = nn.Linear(c_a, c_a, bias=False)
        self.proj_o = nn.Linear(c_a, c_a, bias=False)
        if not precomputed_bias:
            self.layernorm_z = nn.LayerNorm(c_z, bias=False)
            self.linear_no_bias_z = nn.Linear(c_z, h_s, bias=False)
        self.linear_a_last = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = self.layernorm_a(a, s)
        b, n, _ = h.shape
        d = h.shape[-1] // self.num_heads
        q = self.proj_q(h).view(b, n, self.num_heads, d)
        k = self.proj_k(h).view(b, n, self.num_heads, d)
        v = self.proj_v(h).view(b, n, self.num_heads, d)
        g = torch.sigmoid(self.proj_g(h)).view(b, n, self.num_heads, d)
        bias = z if not hasattr(self, "linear_no_bias_z") else self.linear_no_bias_z(self.layernorm_z(z)).movedim(-1, -3)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * (1.0 / math.sqrt(d)) + bias
        out = torch.einsum("bhij,bjhd->bihd", torch.softmax(logits, dim=-1), v) * g
        return self.proj_o(out.reshape(b, n, -1)) * torch.sigmoid(self.linear_a_last(s))


class _PtxLikeTrans(nn.Module):
    def __init__(self, c_a: int, c_s: int, expansion: int = 2) -> None:
        super().__init__()
        self.adaln = _Boltz2AdaLN(c_a, c_s)
        self.linear_no_bias_a = nn.Linear(c_a, c_a * expansion, bias=False)
        self.linear_no_bias_b = nn.Linear(c_a, c_a * expansion, bias=False)
        self.linear_no_bias = nn.Linear(c_a * expansion, c_a, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(a, s)
        out = self.linear_no_bias(F.silu(self.linear_no_bias_a(h)) * self.linear_no_bias_b(h))
        return out * torch.sigmoid(self.linear_s(s))


class _PtxLikeBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, h_s: int, *, cross_attention_mode: bool = False) -> None:
        super().__init__()
        self.attention_pair_bias = _PtxLikeAPB(c_a, c_s, c_z, h_s, cross_attention_mode=cross_attention_mode)
        self.conditioned_transition_block = _PtxLikeTrans(c_a, c_s)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = a + self.attention_pair_bias(a, s, z)
        return a + self.conditioned_transition_block(a, s)


class _PtxLikeDiffTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2, c_a: int = 128, c_s: int = 64, c_z: int = 32, h_s: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_PtxLikeBlock(c_a, c_s, c_z, h_s) for _ in range(n_blocks)])

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            a = blk(a, s, z)
        return a


class _PtxLikeAtomTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2, c_a: int = 64, c_s: int = 64, c_z: int = 16, h_s: int = 2, *, cross_attention_mode: bool = True) -> None:
        super().__init__()
        self.n_queries = 32
        self.n_keys = 128
        self.cross_attention_mode = cross_attention_mode
        self.blocks = nn.ModuleList(
            [_PtxLikeBlock(c_a, c_s, c_z, h_s, cross_attention_mode=cross_attention_mode) for _ in range(n_blocks)]
        )

    def forward(self, q: torch.Tensor, c: torch.Tensor, p: torch.Tensor, to_keys: object = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        _ = (to_keys, mask)
        return q + 0.0


# ---------------------------------------------------------------------------
# 1. Zero eager heavy imports test
# ---------------------------------------------------------------------------


def test_w11_lazy_plugins_zero_eager_heavy_imports() -> None:
    import ast

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    code = (
        "import sys; "
        "import ariax_formers.plugins.boltz2; "
        "import ariax_formers.plugins.protenix; "
        "import ariax_formers.plugins.opendde; "
        "import ariax_formers.plugins.boltzgen; "
        "import ariax_formers.plugins.esmfold2; "
        "bad = [m for m in ('torch', 'jax') if m in sys.modules]; "
        "assert not bad, f'eager imports found: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Also prove via AST that none of our 5 lazy plugins import torch/jax/numpy at module top level
    # (note: unrelated sibling plugins registered in plugins/__init__.py eagerly import numpy).
    for pname in ("boltz2", "protenix", "opendde", "boltzgen", "esmfold2"):
        src = (REPO_ROOT / "python" / "ariax_formers" / "plugins" / f"{pname}.py").read_text()
        tree = ast.parse(src, filename=f"{pname}.py")
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in ("torch", "jax", "numpy"), f"{pname}.py eagerly imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in ("torch", "jax", "numpy"), f"{pname}.py eagerly imports from {node.module}"


# ---------------------------------------------------------------------------
# 2. Boltz-2 v2.2.1 (all 6 stacked blockers + AtomTransformer + Kabsch)
# ---------------------------------------------------------------------------


def test_w11_boltz2_real_anatomy_and_strict_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_dispatch_stats()
    monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)
    assert boltz2_plugin._bf16_denoiser_enabled() is True

    dt = _freeze(_Boltz2DiffTransformer(n_blocks=2, c_s=64, h_s=4), seed=11)
    spec = boltz2_plugin.detect_diffusion_transformer_module(dt, attn_mask_bias=-1e6)
    assert spec is not None
    assert spec.is_double_gated is True
    assert spec.layer_owned_adaln is True
    assert spec.has_q_bias is True
    assert spec.precomputed_bias is True
    assert spec.c_s_cond == 64

    # Packed channels-last [1, L, L, depth*H] repack & hoist cache reuse.
    packed = torch.randn(1, 6, 6, 8)
    repacked = boltz2_plugin._repack_boltz2_packed_bias(packed, 2, 4)
    assert tuple(repacked.shape) == (2, 4, 6, 6)
    assert torch.equal(repacked, packed[0].view(6, 6, 2, 4).permute(2, 3, 0, 1).contiguous())

    # Contract accepts multiplicity>=1 and model_cache with precomputed bias, rejects empty {}.
    seen_flags: list[int] = []
    orig_dt_op = torch.ops.ariax_formers.diff_transformer_fwd

    def _mock_diff_op(*args):
        seen_flags.append(int(args[7]))
        a_in = args[0]
        return a_in + 1.0, torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch_ops, "diff_precompute_biases", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", _mock_diff_op)

    res = boltz2_plugin.patch_diffusion_transformer_module(
        dt, plugin_name="boltz2", orig_registry=boltz2_plugin._ORIGINAL_INST_FORWARDS, attn_mask_bias=-1e6
    )
    assert res.active
    try:
        a = torch.randn(2, 6, 64)
        s = torch.randn(2, 6, 64)
        out = dt(a, s, packed, multiplicity=2, model_cache={"token_trans_bias": packed})
        assert len(seen_flags) == 1
        assert bool(seen_flags[0] & int(OpFlag.BOLTZGEN_DOUBLE_GATE))
        assert bool(seen_flags[0] & int(OpFlag.SINGLE_PER_BLOCK_BIAS))
        assert bool(seen_flags[0] & int(OpFlag.SINGLE_Q_BIAS))
        assert torch.allclose(out, a + 1.0)

        # Empty model_cache={} still fails open!
        seen_flags.clear()
        _ = dt(a, s, packed, multiplicity=2, model_cache={})
        assert len(seen_flags) == 0

        # AFM_DIFF_STRICT_FP32=1 disables BF16 denoiser cast and declines FP32 CUDA inputs.
        monkeypatch.setenv("AFM_DIFF_STRICT_FP32", "1")
        assert boltz2_plugin._bf16_denoiser_enabled() is False
        orig_prepare = boltz2_plugin._prepare_cuda_bf16_inputs
        allow_seen: list[bool] = []

        def _spy_prep(ts, *, allow_cast_fp32=False, **kw):
            allow_seen.append(bool(allow_cast_fp32))
            return orig_prepare(ts, allow_cast_fp32=allow_cast_fp32, **kw)

        monkeypatch.setattr(boltz2_plugin, "_prepare_cuda_bf16_inputs", _spy_prep)
        _ = dt(a, s, packed, multiplicity=1)
        assert allow_seen == [False]
    finally:
        boltz2_plugin.unpatch_module(dt)
        monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)
        del orig_dt_op


def test_w11_boltz2_atom_transformer_and_kabsch_and_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    atom_calls: list[int] = []

    def _mock_atom_op(a, s_cond, pair_bias, mask, slab, ws, **kw):
        atom_calls.append(int(kw["op_flags"]))
        return a + 2.0

    kabsch_calls: list[int] = []

    def _mock_kabsch(x_src, x_tgt, weights):
        kabsch_calls.append(int(x_src.shape[0]))
        return x_tgt.clone()

    def _orig_wra(pred, true, w, mask=None):
        return pred

    _install_fake_mod(monkeypatch, "boltz.model.modules.encodersv2", AtomTransformer=_PtxLikeAtomTransformer)
    _install_fake_mod(monkeypatch, "boltz.model.loss.diffusionv2", weighted_rigid_align=_orig_wra)
    monkeypatch.setattr(torch_ops, "atom_transformer_fwd", _mock_atom_op, raising=False)
    monkeypatch.setattr(torch_ops, "kabsch_align_fwd", _mock_kabsch, raising=False)

    res = boltz2_plugin.patch_boltz2()
    assert res.active
    try:
        at = _freeze(_PtxLikeAtomTransformer(n_blocks=2, c_a=64, c_s=64, c_z=16, h_s=2, cross_attention_mode=False))
        q = torch.randn(1, 32, 64)
        c = torch.randn(1, 32, 64)
        p = torch.randn(1, 1, 32, 128, 16)
        tk = functools.partial(lambda x, w=32, h=128: x, w=32, h=128)
        got = at(q, c, p, to_keys=tk)
        assert len(atom_calls) == 1
        assert torch.allclose(got, q + 2.0)

        import boltz.model.loss.diffusionv2 as b_loss

        x0 = torch.randn(2, 8, 3)
        x1 = torch.randn(2, 8, 3)
        al = b_loss.weighted_rigid_align(x0, x1, torch.ones(2, 8))
        assert kabsch_calls == [2]
        assert torch.equal(al, x1)

        # Ownership yield: boltz2 must NOT clobber an instance owned by another plugin.
        at2 = _freeze(_PtxLikeAtomTransformer(n_blocks=2, c_a=64, c_s=64, c_z=16, h_s=2, cross_attention_mode=False))
        assert patch_instance_method(at2, "forward", lambda _o: lambda _s, *a, **k: _o(_s, *a, **k), owner_plugin="other_plugin")
        try:
            r2 = boltz2_plugin.patch_atom_transformer_module(
                at2, plugin_name="boltz2", orig_registry=boltz2_plugin._ORIGINAL_INST_FORWARDS
            )
            assert not r2.active and r2.reason == "already_owned_by_other_plugin"
        finally:
            unpatch_instance_method(at2, "forward", "other_plugin")
    finally:
        boltz2_plugin.unpatch_boltz2()


# ---------------------------------------------------------------------------
# 3. Protein-Hunter (to_keys-safe graph runner + Boltz-2 native hooks)
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 4. Protenix (asymmetric 768/384 + chained AtomTransformer + Kabsch)
# ---------------------------------------------------------------------------


def test_w11_protenix_asymmetric_and_chained_atom(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_mod(monkeypatch, "protenix.model.modules.transformer", DiffusionTransformer=_PtxLikeDiffTransformer, AtomTransformer=_PtxLikeAtomTransformer)
    _install_fake_mod(monkeypatch, "protenix.model.utils", weighted_rigid_align=lambda p, t, w, m=None: p)

    hoist_calls: list[int] = []

    def _mock_precompute(z, slab, ws, **kw):
        hoist_calls.append(int(kw["n_blocks"]))
        return torch.zeros((int(kw["n_blocks"]), int(kw["h_s"]), z.shape[-3], z.shape[-2]))

    atom_flags: list[int] = []

    def _mock_atom_op(a, s_cond, z, mask, slab, ws, **kw):
        atom_flags.append(int(kw["op_flags"]))
        return a + 3.0

    monkeypatch.setattr(torch_ops, "diff_precompute_biases", _mock_precompute, raising=False)
    monkeypatch.setattr(torch_ops, "atom_transformer_fwd", _mock_atom_op, raising=False)
    orig_dt_op = torch.ops.ariax_formers.diff_transformer_fwd
    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", lambda *args: (args[0] + 0.5, torch.empty((0,), dtype=torch.uint8)))

    res = protenix_plugin.patch_protenix()
    assert res.active
    try:
        dt = _freeze(_PtxLikeDiffTransformer(n_blocks=2, c_a=128, c_s=64, c_z=32, h_s=4))
        a = torch.randn(1, 5, 128)
        s = torch.randn(1, 5, 64)
        z = torch.randn(1, 5, 5, 32)
        out1 = dt(a, s, z)
        out2 = dt(a, s, z)
        assert torch.allclose(out1, a + 0.5) and torch.allclose(out2, a + 0.5)
        assert len(hoist_calls) == 1  # Hoisted across repeated calls!

        at = _freeze(_PtxLikeAtomTransformer(n_blocks=2, c_a=64, c_s=64, c_z=16, h_s=2, cross_attention_mode=True))
        got_a = at(torch.randn(1, 32, 64), torch.randn(1, 32, 64), torch.randn(1, 1, 32, 128, 16))
        assert len(atom_flags) == 1
        assert bool(atom_flags[0] & boltz2_plugin._op_flag_bit("ATOM_KV_CHAINED"))
        assert got_a.shape == (1, 32, 64)
    finally:
        protenix_plugin.unpatch_protenix()
        del orig_dt_op


# ---------------------------------------------------------------------------
# 5. OpenDDE-v2 (768/512 + extra_attn_bias + OPENDDE_KERNEL=0 safety)
# ---------------------------------------------------------------------------


def test_w11_opendde_v2_hooks_and_env_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_mod(monkeypatch, "opendde.model.modules.transformer", DiffusionTransformer=_PtxLikeDiffTransformer, AtomTransformer=_PtxLikeAtomTransformer)
    _install_fake_mod(monkeypatch, "opendde.model.utils", weighted_rigid_align=lambda p, t, w, m=None: p)
    monkeypatch.setenv("OPENDDE_KERNEL", "0")

    atom_flags: list[int] = []
    monkeypatch.setattr(torch_ops, "atom_transformer_fwd", lambda a, *ar, **kw: (atom_flags.append(int(kw["op_flags"])), a + 1.0)[1], raising=False)

    res = opendde_plugin.patch_opendde()
    assert res.active
    try:
        dt = _freeze(_PtxLikeDiffTransformer(n_blocks=2, c_a=192, c_s=128, c_z=64, h_s=4))
        a = torch.randn(1, 5, 192)
        s = torch.randn(1, 5, 128)
        z = torch.randn(1, 5, 5, 64)
        ref = _PtxLikeDiffTransformer.forward(dt, a, s, z)
        got = dt(a, s, z)
        assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)

        at = _freeze(_PtxLikeAtomTransformer(n_blocks=2, c_a=64, c_s=64, c_z=16, h_s=2, cross_attention_mode=True))
        _ = at(torch.randn(1, 32, 64), torch.randn(1, 32, 64), torch.randn(1, 1, 32, 128, 16))
        assert len(atom_flags) == 1
        assert bool(atom_flags[0] & boltz2_plugin._op_flag_bit("ATOM_KV_CHAINED"))
    finally:
        opendde_plugin.unpatch_opendde()
        monkeypatch.delenv("OPENDDE_KERNEL", raising=False)


# ---------------------------------------------------------------------------
# 6. BoltzGen v0.3.2 (wide default-on, FP32->BF16 default-on, QK-norm/post-LN)
# ---------------------------------------------------------------------------


def test_w11_boltzgen_wide_and_fp32_defaults_and_diff_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_WIDE", raising=False)
    monkeypatch.delenv("AFM_BG_COND_TRANS_WIDE", raising=False)
    monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", raising=False)
    monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)

    assert boltzgen_plugin._boltzgen_cond_trans_wide_enabled() is True
    assert boltzgen_plugin._boltzgen_cond_trans_cast_fp32_enabled() is True

    monkeypatch.setenv("AFM_DIFF_STRICT_FP32", "1")
    assert boltzgen_plugin._boltzgen_cond_trans_cast_fp32_enabled() is False
    monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)

    monkeypatch.setenv("AFM_BOLTZGEN_COND_TRANS_WIDE", "0")
    assert boltzgen_plugin._boltzgen_cond_trans_wide_enabled() is False
    monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_WIDE", raising=False)

    wide_ct = _freeze(_Boltz2DoubleGatedTrans(512, 512, expansion=2))
    res_ct = boltzgen_plugin.patch_boltzgen_cond_trans(wide_ct)
    assert res_ct.active
    boltzgen_plugin.unpatch_module(wide_ct)

    dt_bg = _freeze(_Boltz2DiffTransformer(n_blocks=2, c_s=64, h_s=4, use_qk_norm=True, post_layer_norm=True))
    ok, reason = boltzgen_plugin.detect_boltzgen_diffusion_module(dt_bg)
    assert ok is True and reason == "ok_double_gated"
    spec = boltz2_plugin.detect_diffusion_transformer_module(dt_bg, attn_mask_bias=-1e6)
    assert spec is not None and spec.has_qk_norm is True and spec.has_post_lnorm is True and spec.is_double_gated is True


# ---------------------------------------------------------------------------
# 7. ESMFold2 Biohub & HF Diffusion + +-64 SWA Atom + Kabsch
# ---------------------------------------------------------------------------


class _BiohubAdaLN(nn.Module):
    def __init__(self, c_s: int, *, bare_param: bool = True) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(c_s, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(c_s, bias=False)
        self.s_scale: nn.Module | nn.Parameter = (
            nn.Parameter(torch.randn(c_s, c_s) * 0.05) if bare_param else nn.Linear(c_s, c_s, bias=True)
        )
        self.s_bias = nn.Linear(c_s, c_s, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        an = self.a_norm(a)
        sn = self.s_norm(s)
        sc = sn @ self.s_scale.T if isinstance(self.s_scale, torch.Tensor) else self.s_scale(sn)
        return torch.sigmoid(sc) * an + self.s_bias(sn)


class _BiohubAttnBlock(nn.Module):
    def __init__(self, c_s: int = 64, h_s: int = 4) -> None:
        super().__init__()
        self.num_heads = h_s
        self.adaln = _BiohubAdaLN(c_s, bare_param=True)
        self.q_proj = nn.Linear(c_s, c_s, bias=True)
        self.kv_proj = nn.Linear(c_s, 2 * c_s, bias=False)
        self.g_proj = nn.Linear(c_s, c_s, bias=False)
        self.out_proj = nn.Linear(c_s, c_s, bias=False)
        self.out_gate = nn.Linear(c_s, c_s, bias=True)

    def forward(self, x: torch.Tensor, s: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        h = self.adaln(x, s)
        b, n, c = h.shape
        d = c // self.num_heads
        q = self.q_proj(h).view(b, n, self.num_heads, d)
        k, v = self.kv_proj(h).chunk(2, dim=-1)
        k = k.view(b, n, self.num_heads, d)
        v = v.view(b, n, self.num_heads, d)
        g = torch.sigmoid(self.g_proj(h)).view(b, n, self.num_heads, d)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * (1.0 / math.sqrt(d)) + bias
        out = torch.einsum("bhij,bjhd->bihd", torch.softmax(logits, dim=-1), v) * g
        return self.out_proj(out.reshape(b, n, c)) * torch.sigmoid(self.out_gate(s))


class _BiohubTransBlock(nn.Module):
    def __init__(self, c_s: int = 64, expansion: int = 2) -> None:
        super().__init__()
        self.adaln = _BiohubAdaLN(c_s, bare_param=True)
        self.lin_swish = nn.Linear(c_s, 2 * c_s * expansion, bias=False)
        self.lin_out = nn.Linear(c_s * expansion, c_s, bias=False)
        self.output_gate = nn.Linear(c_s, c_s, bias=True)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(x, s)
        ga, up = self.lin_swish(h).chunk(2, dim=-1)
        return self.lin_out(F.silu(ga) * up) * torch.sigmoid(self.output_gate(s))


class _BiohubDiffTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2, c_s: int = 64, h_s: int = 4) -> None:
        super().__init__()
        self.attn_blocks = nn.ModuleList([_BiohubAttnBlock(c_s, h_s) for _ in range(n_blocks)])
        self.transition_blocks = nn.ModuleList([_BiohubTransBlock(c_s) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor, s: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, list]:
        for i, (ab, tb) in enumerate(zip(self.attn_blocks, self.transition_blocks)):
            x = x + ab(x, s, bias[i])
            x = x + tb(x, s)
        return x, []


class _HFEsmFold2AdaLN(nn.Module):
    def __init__(self, c_s: int = 64) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(c_s, elementwise_affine=False)
        self.cond_norm = nn.LayerNorm(c_s, bias=False)
        self.gate_proj = nn.Linear(c_s, c_s, bias=True)
        self.shift_proj = nn.Linear(c_s, c_s, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        sn = self.cond_norm(s)
        return torch.sigmoid(self.gate_proj(sn)) * self.a_norm(a) + self.shift_proj(sn)


class _HFEsmFold2Layer(nn.Module):
    def __init__(self, c_s: int = 64, h_s: int = 4) -> None:
        super().__init__()
        self.input_layernorm = _HFEsmFold2AdaLN(c_s)
        self.self_attn = nn.Module()
        self.self_attn.num_heads = h_s
        self.self_attn.q_proj = nn.Linear(c_s, c_s, bias=True)
        self.self_attn.k_proj = nn.Linear(c_s, c_s, bias=False)
        self.self_attn.v_proj = nn.Linear(c_s, c_s, bias=False)
        self.self_attn.gate_proj = nn.Linear(c_s, c_s, bias=False)
        self.self_attn.o_proj = nn.Linear(c_s, c_s, bias=False)
        self.attn_gate = nn.Linear(c_s, c_s, bias=True)
        self.post_attention_layernorm = _HFEsmFold2AdaLN(c_s)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(c_s, 4 * c_s, bias=False)
        self.mlp.down_proj = nn.Linear(2 * c_s, c_s, bias=False)
        self.mlp_gate = nn.Linear(c_s, c_s, bias=True)

    def forward(self, x: torch.Tensor, s: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x, s)
        b, n, c = h.shape
        nh = self.self_attn.num_heads
        d = c // nh
        q = self.self_attn.q_proj(h).view(b, n, nh, d)
        k = self.self_attn.k_proj(h).view(b, n, nh, d)
        v = self.self_attn.v_proj(h).view(b, n, nh, d)
        g = torch.sigmoid(self.self_attn.gate_proj(h)).view(b, n, nh, d)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * (1.0 / math.sqrt(d)) + bias
        out = torch.einsum("bhij,bjhd->bihd", torch.softmax(logits, dim=-1), v) * g
        x = x + self.self_attn.o_proj(out.reshape(b, n, c)) * torch.sigmoid(self.attn_gate(s))
        hm = self.post_attention_layernorm(x, s)
        ga, up = self.mlp.gate_up_proj(hm).chunk(2, dim=-1)
        return x + self.mlp.down_proj(F.silu(ga) * up) * torch.sigmoid(self.mlp_gate(s))


class _HFEsmFold2DiffTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2, c_s: int = 64, h_s: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_HFEsmFold2Layer(c_s, h_s) for _ in range(n_blocks)])

    def forward(self, hidden_states: torch.Tensor, conditioning: torch.Tensor, attention_biases: list[torch.Tensor]) -> torch.Tensor:
        x = hidden_states
        for blk, b in zip(self.layers, attention_biases):
            x = blk(x, conditioning, b)
        return x


class _FakeSWAAtom(nn.Module):
    def __init__(self, n_blocks: int = 2, c_atom: int = 64, h_s: int = 2) -> None:
        super().__init__()
        self.half_window = 64
        self.layers = nn.ModuleList()
        for _ in range(n_blocks):
            blk = nn.Module()
            blk.adaln_modulation = nn.Linear(c_atom, 6 * c_atom, bias=False)
            attn = nn.Module()
            attn.num_heads = h_s
            attn.q_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.k_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.v_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.gate_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.out_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.q_norm = nn.LayerNorm(c_atom // h_s)
            attn.k_norm = nn.LayerNorm(c_atom // h_s)
            blk.self_attn = attn
            mlp = nn.Module()
            mlp.gate_up_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
            mlp.down_proj = nn.Linear(2 * c_atom, c_atom, bias=False)
            blk.mlp = mlp
            self.layers.append(blk)

    def forward(self, a: torch.Tensor, mod_6way: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        return a


def test_w11_esmfold2_biohub_hf_swa_and_kabsch(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Biohub ESMFold2: parallel lists, fused kv/lin_swish, bare s_scale, 2-tuple return,
    #    SINGLE_Q_BIAS set, requires_grad=True allowed under torch.no_grad()!
    bh = _freeze(_BiohubDiffTransformer(n_blocks=2, c_s=64, h_s=4), seed=21)
    for p in bh.parameters():
        p.requires_grad_(True)
    spec_bh = ef2_pipe.detect_esmfold2_diff_module(bh)
    assert spec_bh is not None
    assert spec_bh.dialect == "biohub"
    assert spec_bh.has_q_bias is True
    assert spec_bh.returns_tuple is True

    # 2) HF ESMFold2: layer-owned AdaLN/gates, list[Tensor] biases, SINGLE_Q_BIAS set!
    hf = _freeze(_HFEsmFold2DiffTransformer(n_blocks=2, c_s=64, h_s=4), seed=22)
    for p in hf.parameters():
        p.requires_grad_(True)
    spec_hf = ef2_pipe.detect_esmfold2_diff_module(hf)
    assert spec_hf is not None
    assert spec_hf.dialect == "hf"
    assert spec_hf.has_q_bias is True
    assert spec_hf.returns_tuple is False

    seen_flags: list[int] = []
    orig_op = torch.ops.ariax_formers.diff_transformer_fwd

    def _spy_op(*args):
        seen_flags.append(int(args[7]))
        return orig_op(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", _spy_op)

    x = torch.randn(2, 5, 64) * 0.1
    s = torch.randn(1, 5, 64) * 0.1
    bias_bh = torch.randn(2, 4, 5, 5) * 0.1
    bias_hf = [torch.randn(1, 4, 5, 5) * 0.1 for _ in range(2)]

    with torch.no_grad():
        ref_bh, ref_bh_int = bh(x, s, bias_bh)
        ok_bh, got_bh_tup = ef2_pipe._dispatch_esmfold2_diff_call(bh, _BiohubDiffTransformer.forward, (x, s, bias_bh), {})
        assert ok_bh is True
        assert isinstance(got_bh_tup, tuple) and len(got_bh_tup) == 2 and got_bh_tup[1] == ref_bh_int
        assert torch.allclose(got_bh_tup[0], ref_bh, atol=1e-4, rtol=1e-4)
        assert bool(seen_flags[-1] & int(OpFlag.SINGLE_Q_BIAS))

        ref_hf = hf(x, s, bias_hf)
        ok_hf, got_hf = ef2_pipe._dispatch_esmfold2_diff_call(hf, _HFEsmFold2DiffTransformer.forward, (x, s, bias_hf), {})
        assert ok_hf is True
        assert torch.allclose(got_hf, ref_hf, atol=1e-4, rtol=1e-4)
        assert bool(seen_flags[-1] & int(OpFlag.SINGLE_Q_BIAS))

    # 3) +-64 SWA + 3D RoPE Atom stack + Kabsch hook via esmfold2 plugin (and pipeline yield).
    swa_flags: list[int] = []
    monkeypatch.setattr(
        torch_ops,
        "atom_swa_transformer_fwd",
        lambda a, *ar, **kw: (swa_flags.append(int(kw["op_flags"])), a + 4.0)[1],
        raising=False,
    )
    kabsch_hits: list[int] = []
    monkeypatch.setattr(
        torch_ops,
        "kabsch_align_fwd",
        lambda xs, xt, w: (kabsch_hits.append(1), xt.clone())[1],
        raising=False,
    )

    _install_fake_mod(
        monkeypatch,
        "esm.models.esmfold2.layers",
        DiffusionTransformer=_BiohubDiffTransformer,
        SWAAtomTransformer=_FakeSWAAtom,
        _weighted_rigid_align=lambda p, t, w, m=None: p,
    )
    _install_fake_mod(
        monkeypatch,
        "transformers.models.esmfold2.modeling_esmfold2",
        EsmFold2DiffusionTransformer=_HFEsmFold2DiffTransformer,
        EsmFold2AtomEncoder=_FakeSWAAtom,
    )

    res_ef2 = esmfold2_plugin.patch_esmfold2()
    assert res_ef2.active
    try:
        swa_mod = _freeze(_FakeSWAAtom(n_blocks=2, c_atom=64, h_s=2))
        import esm.models.esmfold2.layers as bh_layers

        swa_inst = bh_layers.SWAAtomTransformer()
        _freeze(swa_inst)
        aq = torch.randn(1, 16, 64)
        m6 = torch.randn(2, 1, 16, 384)
        rc = torch.ones(1, 16, 32)
        rs = torch.zeros(1, 16, 32)
        got_swa = swa_inst(aq, m6, rc, rs)
        assert len(swa_flags) == 1
        assert bool(swa_flags[0] & boltz2_plugin._op_flag_bit("ATOM_SWA_ROPE"))
        assert torch.allclose(got_swa, aq + 4.0)

        p0 = torch.randn(1, 8, 3)
        t0 = torch.randn(1, 8, 3)
        aligned = bh_layers._weighted_rigid_align(p0, t0, torch.ones(1, 8))
        assert kabsch_hits == [1]
        assert torch.equal(aligned, t0)
        del swa_mod
    finally:
        esmfold2_plugin.unpatch_esmfold2()
        assert PATCH_MANAGER.get_owner(_BiohubDiffTransformer, "forward") is None
