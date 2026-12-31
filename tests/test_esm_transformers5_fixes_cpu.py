# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression tests for Fix Track F2 (ESMC / ESM2 / HF ESMFold / ESMFold2 on transformers 5.27.1 & esm 3.5.1).

Covers all 5 live RTX 5090 Lane 4 bugs:
  1. ``esmc.py`` fails open with ``native_build_unavailable`` (and memoizes failure per device)
     when ``load_torch_ext()`` / ``pack_esmc_slab()`` fails (e.g., missing ``Python.h`` or compiler).
  2. ``esmc.py`` accelerates padded 2D ``bool`` ``sequence_id`` matching ``esm 3.5.1``
     ``MultiHeadAttention`` equality semantics on BOTH valid and pad positions (zero ``.item()`` syncs).
  3. ``hf_esmfold.py`` binds ``transformers 5.27.1`` ``EsmFoldTriangularSelfAttentionBlock.forward``
     with name-mangled ``**_EsmFoldTriangularSelfAttentionBlock__kwargs`` receiving ``residue_index``
     (plus ``(*args, **kwargs)`` decorator shims) while still rejecting genuinely unknown kwargs.
  4. ``esmc.py`` skips benign inactive ``transformers.utils.output_capturing`` ``OutputRecorder`` hooks
     for default inference (``output_hidden_states=False, output_attentions=False``) and validates
     ``transformers 5.x`` ``position_embeddings=(cos, sin)``. Hidden-state recording preserves raw
     block outputs, while attention collectors and genuine user hooks still trigger fallback.
  5. ``esmfold2.py`` & ``esmc.py`` detect and accelerate ``transformers 5.27.1`` ``biohub/ESMFold2-Fast``
     (``transformers.models.esmfold2.modeling_esmfold2.EsmFold2PairUpdateStack`` + ``folding_trunk``
     + ``EsmFold2Transition.mlp.{gate_up_proj,down_proj}``, and ``EsmcModel`` with ``.layers``).
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import math
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.plugins import hf_esmfold as hf_esmfold_plugin
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


def _install_fake_module(
    monkeypatch: pytest.MonkeyPatch,
    fullname: str,
    attrs: dict[str, Any],
) -> types.ModuleType:
    parts = fullname.split(".")
    for i in range(1, len(parts)):
        prefix = ".".join(parts[:i])
        if prefix not in sys.modules:
            pkg = types.ModuleType(prefix)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, prefix, pkg)
    mod = types.ModuleType(fullname)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, fullname, mod)
    return mod


def _rope_neox_f32(t: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    seq_len, head_dim = int(t.shape[2]), int(t.shape[3])
    half = head_dim // 2
    dev = t.device if (t.device.type == "cpu" or torch.cuda.is_available()) else torch.device("cpu")
    inv_freq = 1.0 / (float(base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=dev) / float(head_dim)))
    pos = torch.arange(seq_len, dtype=torch.float32, device=dev)
    freqs = pos[:, None] * inv_freq[None, :]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _default_hf_pos_emb(seq_len: int, head_dim: int, base: float = 10000.0, bsz: int = 1, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (float(base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0)
    freqs = pos[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype=dtype).expand(bsz, -1, -1).clone()
    sin = emb.sin().to(dtype=dtype).expand(bsz, -1, -1).clone()
    return cos, sin


def _init_frozen(mod: nn.Module, seed: int = 7, scale: float = 0.08) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.02)
            elif "norm" in name.lower() or "layernorm" in name.lower() or "ln" in name.lower():
                p.copy_(1.0 + torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)
            p.requires_grad_(False)
    return mod.eval()


# ---------------------------------------------------------------------------
# Helpers mirroring upstream esm 3.5.1 TransformerStack & MultiHeadAttention
# ---------------------------------------------------------------------------


class _SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


class _Esm351Block(nn.Module):
    def __init__(self, d: int = 64, ff: int = 128, n_layers: int = 2, *, with_geom: bool = False) -> None:
        super().__init__()
        self.residue_scaling_factor = math.sqrt(n_layers / 36.0)
        self.attn = nn.Module()
        self.attn.layernorm_qkv = nn.Sequential(nn.LayerNorm(d, bias=False), nn.Linear(d, 3 * d, bias=False))
        self.attn.q_ln = nn.LayerNorm(d, bias=False)
        self.attn.k_ln = nn.LayerNorm(d, bias=False)
        self.attn.out_proj = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d, bias=False),
            nn.Linear(d, 2 * ff, bias=False),
            _SwiGLU(),
            nn.Linear(ff, d, bias=False),
        )
        self.geom_attn = nn.Linear(d, d, bias=False) if with_geom else None
        self.seen_sequence_id: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        self.seen_sequence_id = sequence_id
        bsz, seq_len, d = x.shape
        n_heads = d // 64
        if self.geom_attn is not None:
            x = x + 0.05 * self.geom_attn(x)
        qkv = self.attn.layernorm_qkv(x.float())
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.attn.q_ln(q).reshape(bsz, seq_len, n_heads, 64).transpose(1, 2)
        k = self.attn.k_ln(k).reshape(bsz, seq_len, n_heads, 64).transpose(1, 2)
        v = v.reshape(bsz, seq_len, n_heads, 64).transpose(1, 2)
        q, k = _rope_neox_f32(q), _rope_neox_f32(k)
        if sequence_id is not None:
            # Exact esm/layers/attention.py:69 semantics for bool sequence_id:
            # mask_BLL = seq_id.unsqueeze(-1) == seq_id.unsqueeze(-2)
            if sequence_id.dtype == torch.bool:
                mask_bhll = (sequence_id.unsqueeze(-1) == sequence_id.unsqueeze(-2)).unsqueeze(1)
            else:
                valid = sequence_id >= 0
                mask_bhll = (
                    (sequence_id.unsqueeze(-1) == sequence_id.unsqueeze(-2))
                    & valid.unsqueeze(-1)
                    & valid.unsqueeze(-2)
                ).unsqueeze(1)
            scores = torch.matmul(q, k.transpose(-1, -2)) * (64.0 ** -0.5)
            scores = scores.masked_fill(~mask_bhll, -1e9)
            probs = torch.softmax(scores, dim=-1)
            if sequence_id.dtype != torch.bool:
                probs = probs * (sequence_id >= 0)[:, None, :, None].float()
            ao = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, d)
        else:
            ao = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, seq_len, d)
        xf = x.float() + self.attn.out_proj(ao) / self.residue_scaling_factor
        xf = xf + self.ffn(xf) / self.residue_scaling_factor
        return xf.to(dtype=x.dtype)


class _Esm351TransformerStack(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 64, ff: int = 128, *, geom_prefix: int = 0) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_Esm351Block(d, ff, n_layers, with_geom=(i < geom_prefix)) for i in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d, bias=False)
        self.stock_calls = 0

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        affine: Any = None,
        affine_mask: Any = None,
        chain_id: Any = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], None]:
        _ = (affine, affine_mask, chain_id, output_attentions)
        self.stock_calls += 1
        h = x
        hiddens: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h, sequence_id=sequence_id)
            hiddens.append(h)
        return self.norm(h), h, tuple(hiddens), None


# ---------------------------------------------------------------------------
# Fix 1: esmc.py fails open (native_build_unavailable) & memoizes per device
# ---------------------------------------------------------------------------


def test_fix1_esmc_native_build_failure_fails_open_and_memoizes(monkeypatch: pytest.MonkeyPatch) -> None:
    afm_contract.reset_dispatch_stats()
    esmc_plugin._NATIVE_BUILD_UNAVAILABLE_KEYS.clear()
    stack = _init_frozen(_Esm351TransformerStack(n_layers=2, d=64, ff=128))
    x = torch.randn(1, 5, 64, dtype=torch.bfloat16)
    ref_out = stack(x)[0].clone()
    stack.stock_calls = 0

    fake_cuda_dev = torch.device("cuda", 0)
    orig_device_prop = torch.Tensor.device
    orig_is_cuda_prop = torch.Tensor.is_cuda
    load_attempts = {"n": 0}

    def _fail_load_ext(*, allow_build: bool = False, **_kw: Any) -> Any:
        assert allow_build is True
        load_attempts["n"] += 1
        raise RuntimeError(
            "PyTorch bridge compile failed: fatal error: Python.h: No such file or directory"
        )

    monkeypatch.setattr(torch_build, "get_loaded_torch_ext", lambda: None)
    monkeypatch.setattr(torch_build, "load_torch_ext", _fail_load_ext)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _s: fake_cuda_dev))

    assert esmc_plugin.patch_module(stack).active
    try:
        with torch.no_grad():
            y1 = stack(x)[0]
            y2 = stack(x)[0]
            y3 = stack(x)[0]
        assert torch.equal(y1, ref_out)
        assert torch.equal(y2, ref_out)
        assert torch.equal(y3, ref_out)
        assert stack.stock_calls == 3
        assert load_attempts["n"] == 1, "Build failure must be memoized per process/device"
        declines = afm_contract.get_dispatch_stats()["declines"]
        assert declines.get("esmc:esmc:native_build_unavailable") == 3
    finally:
        monkeypatch.setattr(torch.Tensor, "device", orig_device_prop)
        monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda_prop)
        esmc_plugin.unpatch_module(stack)
        esmc_plugin._NATIVE_BUILD_UNAVAILABLE_KEYS.clear()

    # Transient OOM must NOT be memoized as native_build_unavailable.
    oom_attempts = {"n": 0}

    def _oom_load_ext(*, allow_build: bool = False, **_kw: Any) -> Any:
        _ = allow_build
        oom_attempts["n"] += 1
        raise RuntimeError("CUDA out of memory while compiling helper")

    monkeypatch.setattr(torch_build, "load_torch_ext", _oom_load_ext)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _s: fake_cuda_dev))
    afm_contract.reset_dispatch_stats()
    assert esmc_plugin.patch_module(stack).active
    try:
        with torch.no_grad():
            _ = stack(x)
            _ = stack(x)
        assert oom_attempts["n"] == 2
        assert not esmc_plugin._NATIVE_BUILD_UNAVAILABLE_KEYS
        assert afm_contract.get_dispatch_stats()["declines"].get("esmc:esmc:slab_unavailable") == 2
    finally:
        monkeypatch.setattr(torch.Tensor, "device", orig_device_prop)
        monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda_prop)
        esmc_plugin.unpatch_module(stack)
        esmc_plugin._NATIVE_BUILD_UNAVAILABLE_KEYS.clear()

    # Also confirm pack_esmc_slab raising a compiler error triggers memoized fail-open.
    pack_attempts = {"n": 0}

    def _fail_pack(*_a: Any, **_kw: Any) -> Any:
        pack_attempts["n"] += 1
        raise RuntimeError("No C++20 host compiler (g++/clang++) found on PATH.")

    monkeypatch.setattr(torch_build, "get_loaded_torch_ext", lambda: object())
    monkeypatch.setattr(torch_build, "detect_cuda_arch_id", lambda _dev=None: 120)
    monkeypatch.setattr(torch_ops, "pack_esmc_slab", _fail_pack)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _s: fake_cuda_dev))
    afm_contract.reset_dispatch_stats()
    assert esmc_plugin.patch_module(stack).active
    try:
        with torch.no_grad():
            _ = stack(x)
            _ = stack(x)
        assert pack_attempts["n"] == 1
        assert afm_contract.get_dispatch_stats()["declines"].get("esmc:esmc:native_build_unavailable") == 2
    finally:
        monkeypatch.setattr(torch.Tensor, "device", orig_device_prop)
        monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda_prop)
        esmc_plugin.unpatch_module(stack)
        esmc_plugin._NATIVE_BUILD_UNAVAILABLE_KEYS.clear()


# ---------------------------------------------------------------------------
# Fix 2: esmc.py padded bool sequence_id parity (valid AND pad positions)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lengths", [[3, 7], [2, 5, 9], [1, 4, 6, 8], [0, 4, 6]])
def test_fix2_esmc_padded_bool_sequence_id_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
    lengths: list[int],
) -> None:
    torch.manual_seed(101 + len(lengths))
    afm_contract.reset_dispatch_stats()
    bsz = len(lengths)
    max_len = max(lengths)
    stack = _init_frozen(_Esm351TransformerStack(n_layers=2, d=64, ff=128))
    x = torch.randn(bsz, max_len, 64, dtype=torch.float32)
    seq_id = torch.zeros((bsz, max_len), dtype=torch.bool)
    for b, n_valid in enumerate(lengths):
        seq_id[b, :n_valid] = True

    with torch.no_grad():
        ref_norm, ref_unnorm, ref_hiddens, ref_attn = stack(x, sequence_id=seq_id)
    assert ref_attn is None
    stack.stock_calls = 0

    seen_sid_kinds: list[int] = []
    orig_op = torch.ops.ariax_formers.esmc_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "esmc_fwd",
        lambda *args: (seen_sid_kinds.append(int(args[8])), orig_op(*args))[1],
    )

    assert esmc_plugin.patch_module(stack).active
    try:
        def _forbid_item(self: torch.Tensor) -> Any:
            raise AssertionError("Unexpected host-sync .item() on bool sequence_id")

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid_item)
            with torch.no_grad():
                got_norm, got_unnorm, got_hiddens, got_attn = stack(x, sequence_id=seq_id)

        assert stack.stock_calls == 0
        assert seen_sid_kinds == [int(torch_ops.EsmcSeqIdKind.I32)]
        assert got_attn is None
        stats = afm_contract.get_dispatch_stats()
        assert stats["dispatches"].get("esmc:esmc:cpu") == 1
        assert stats["declines"] == {}

        # Verify BOTH valid AND pad positions match stock esm 3.5.1 MultiHeadAttention verbatim.
        torch.testing.assert_close(got_norm, ref_norm, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_unnorm, ref_unnorm, atol=1e-4, rtol=1e-4)
        assert len(got_hiddens) == len(ref_hiddens)
        for gh, rh in zip(got_hiddens, ref_hiddens):
            torch.testing.assert_close(gh, rh, atol=1e-4, rtol=1e-4)
        for b, n_valid in enumerate(lengths):
            if n_valid > 0:
                torch.testing.assert_close(got_norm[b, :n_valid], ref_norm[b, :n_valid], atol=1e-4, rtol=1e-4)
            if n_valid < max_len:
                torch.testing.assert_close(got_norm[b, n_valid:], ref_norm[b, n_valid:], atol=1e-4, rtol=1e-4)
    finally:
        esmc_plugin.unpatch_module(stack)


def test_fix2_esm3_partial_preserves_bool_sequence_id_for_prefix_block() -> None:
    torch.manual_seed(211)
    stack = _init_frozen(_Esm351TransformerStack(n_layers=3, d=64, ff=128, geom_prefix=1))
    x = torch.randn(2, 6, 64)
    seq_id = torch.tensor(
        [[True, True, True, True, False, False], [True, True, False, False, False, False]],
        dtype=torch.bool,
    )
    with torch.no_grad():
        ref_n, ref_u, ref_h, _ = stack(x, sequence_id=seq_id)
    stack.stock_calls = 0
    assert esmc_plugin.patch_module(stack).active
    try:
        with torch.no_grad():
            got_n, got_u, got_h, _ = stack(x, sequence_id=seq_id)
        assert stack.stock_calls == 0
        assert stack.blocks[0].seen_sequence_id is not None
        assert stack.blocks[0].seen_sequence_id.dtype == torch.bool
        torch.testing.assert_close(got_n, ref_n, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_u, ref_u, atol=1e-4, rtol=1e-4)
        for gh, rh in zip(got_h, ref_h):
            torch.testing.assert_close(gh, rh, atol=1e-4, rtol=1e-4)
    finally:
        esmc_plugin.unpatch_module(stack)


# ---------------------------------------------------------------------------
# Fix 3: hf_esmfold.py transformers 5.27.1 EsmFoldTriangularSelfAttentionBlock
# ---------------------------------------------------------------------------


class _HFEsmFoldTriMul(nn.Module):
    def __init__(self, c_z: int = 128, c_mid: int = 128) -> None:
        super().__init__()
        self.layer_norm_in = nn.LayerNorm(c_z)
        self.layer_norm_out = nn.LayerNorm(c_mid)
        self.linear_a_p = nn.Linear(c_z, c_mid)
        self.linear_a_g = nn.Linear(c_z, c_mid)
        self.linear_b_p = nn.Linear(c_z, c_mid)
        self.linear_b_g = nn.Linear(c_z, c_mid)
        self.linear_z = nn.Linear(c_mid, c_z)
        self.linear_g = nn.Linear(c_z, c_z)
        self.outgoing = True

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        zf = self.layer_norm_in(z.float())
        m = (torch.ones(z.shape[:-1], device=z.device) if mask is None else mask.float()).unsqueeze(-1)
        a = self.linear_a_p(zf) * torch.sigmoid(self.linear_a_g(zf)) * m
        b = self.linear_b_p(zf) * torch.sigmoid(self.linear_b_g(zf)) * m
        eq = "...ikc,...jkc->...ijc" if self.outgoing else "...kic,...kjc->...ijc"
        out = torch.einsum(eq, a, b)
        return (self.linear_z(self.layer_norm_out(out)) * torch.sigmoid(self.linear_g(zf))).to(z.dtype)


class _HFEsmFoldTriAttn(nn.Module):
    def __init__(self, c_z: int = 128, h: int = 4, d: int = 32, *, starting: bool = True) -> None:
        super().__init__()
        self.starting = starting
        self.h, self.d = h, d
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear = nn.Linear(c_z, h, bias=False)
        self.mha = nn.Module()
        self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_g = nn.Linear(c_z, h * d, bias=True)
        self.mha.linear_o = nn.Linear(h * d, c_z, bias=True)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None, chunk_size: Any = None) -> torch.Tensor:
        _ = chunk_size
        zw = z.float() if self.starting else z.float().transpose(-3, -2)
        m_raw = torch.ones(z.shape[:-1], device=z.device) if mask is None else mask.float()
        mw = m_raw if self.starting else m_raw.transpose(-2, -1)
        zf = self.layer_norm(zw)
        lead, L = zf.shape[:-3], zf.shape[-2]
        q = self.mha.linear_q(zf).reshape(*lead, L, L, self.h, self.d)
        k = self.mha.linear_k(zf).reshape(*lead, L, L, self.h, self.d)
        v = self.mha.linear_v(zf).reshape(*lead, L, L, self.h, self.d)
        g = torch.sigmoid(self.mha.linear_g(zf)).reshape(*lead, L, L, self.h, self.d)
        bias = self.linear(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (self.d ** -0.5)
        logits = logits + bias.unsqueeze(-4) + (1.0 - mw.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
        ao = torch.einsum("...ihqk,...ikhd->...iqhd", torch.softmax(logits, dim=-1), v) * g
        out = self.mha.linear_o(ao.reshape(*lead, L, L, self.h * self.d))
        return (out if self.starting else out.transpose(-3, -2)).to(z.dtype)


class _HFEsmFoldResidueMLP(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class EsmFoldTriangularSelfAttentionBlock(nn.Module):
    """Exact transformers 5.27.1 signature with name-mangled **__kwargs."""

    def __init__(self, c_s: int = 64, c_z: int = 128) -> None:
        super().__init__()
        self.tri_mul_out = _HFEsmFoldTriMul(c_z, c_z)
        self.tri_mul_out.outgoing = True
        self.tri_mul_in = _HFEsmFoldTriMul(c_z, c_z)
        self.tri_mul_in.outgoing = False
        self.tri_att_start = _HFEsmFoldTriAttn(c_z, 4, 32, starting=True)
        self.tri_att_end = _HFEsmFoldTriAttn(c_z, 4, 32, starting=False)
        self.mlp_pair = _HFEsmFoldResidueMLP(c_z, 4 * c_z)

    def forward(self, sequence_state, pairwise_state, mask=None, chunk_size=None, **__kwargs):
        _ = __kwargs
        tri_mask = mask.unsqueeze(2) * mask.unsqueeze(1) if mask is not None else None
        pairwise_state = pairwise_state + self.tri_mul_out(pairwise_state, mask=tri_mask)
        pairwise_state = pairwise_state + self.tri_mul_in(pairwise_state, mask=tri_mask)
        pairwise_state = pairwise_state + self.tri_att_start(pairwise_state, mask=tri_mask, chunk_size=chunk_size)
        pairwise_state = pairwise_state + self.tri_att_end(pairwise_state, mask=tri_mask, chunk_size=chunk_size)
        pairwise_state = self.mlp_pair(pairwise_state)
        return sequence_state, pairwise_state


class _HFEsmFoldingTrunk527(nn.Module):
    def __init__(self, n_blocks: int = 2, max_recycles: int = 1) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(max_recycles=max_recycles)
        self.blocks = nn.ModuleList([EsmFoldTriangularSelfAttentionBlock() for _ in range(n_blocks)])
        self.chunk_size = 64

    def forward(self, seq_feats, pair_feats, true_aa, residx, mask, no_recycles):
        n_passes = self.config.max_recycles if no_recycles is None else (no_recycles + 1)
        s, z = seq_feats, pair_feats
        for _ in range(n_passes):
            for blk in self.blocks:
                # Exact modeling_esmfold.py:1892 call passing residue_index into **__kwargs!
                s, z = blk(s, z, mask=mask, residue_index=residx, chunk_size=self.chunk_size)
        return {"s_s": s, "s_z": z}


def test_fix3_hf_esmfold_transformers527_mangled_kwargs_and_varargs_shim() -> None:
    import inspect

    sig = inspect.signature(EsmFoldTriangularSelfAttentionBlock.forward)
    assert "_EsmFoldTriangularSelfAttentionBlock__kwargs" in sig.parameters

    torch.manual_seed(303)
    afm_contract.reset_dispatch_stats()
    trunk = _init_frozen(_HFEsmFoldingTrunk527(n_blocks=2, max_recycles=1))
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 128)
    true_aa = torch.zeros(1, 4, dtype=torch.long)
    residx = torch.arange(4, dtype=torch.long).unsqueeze(0)
    mask = torch.ones(1, 4, dtype=torch.float32)

    with torch.no_grad():
        ref = trunk(s, z, true_aa, residx, mask, no_recycles=1)

    cache = TorchWeightSlabCache()
    assert hf_esmfold_plugin.patch_module(trunk, cache=cache, enable_cudagraph=False).active
    try:
        with torch.no_grad():
            got = trunk(s, z, true_aa, residx, mask, no_recycles=1)
        torch.testing.assert_close(got["s_z"], ref["s_z"], atol=1e-4, rtol=1e-4)
        stats = afm_contract.get_dispatch_stats()
        assert stats["dispatches"].get("hf_esmfold:pair_only_fwd:cpu") == 4
        assert stats["declines"].get("hf_esmfold:block:contract_mismatch", 0) == 0

        # Unknown kwargs MUST still decline with contract_mismatch.
        with torch.no_grad():
            _ = trunk.blocks[0](s, z, mask=mask, bogus_flag=123)
        assert afm_contract.get_dispatch_stats()["declines"].get("hf_esmfold:block:contract_mismatch") == 1

        # Also test a pure (*args, **kwargs) decorator shim (no __wrapped__).
        class _ShimmedBlock(EsmFoldTriangularSelfAttentionBlock):
            def forward(self, *a: Any, **kw: Any) -> Any:
                return super().forward(*a, **kw)

        blk_shim = _init_frozen(_ShimmedBlock())
        afm_contract.reset_dispatch_stats()
        assert hf_esmfold_plugin.patch_module(blk_shim, cache=cache).active
        try:
            with torch.no_grad():
                _, z_got = blk_shim(s, z, mask=mask, residue_index=residx, chunk_size=64)
                _, z_ref = EsmFoldTriangularSelfAttentionBlock.forward(
                    blk_shim, s, z, mask=mask, residue_index=residx, chunk_size=64
                )
            torch.testing.assert_close(z_got, z_ref, atol=1e-4, rtol=1e-4)
            assert afm_contract.get_dispatch_stats()["dispatches"].get("hf_esmfold:pair_only_fwd:cpu") == 1
        finally:
            hf_esmfold_plugin.unpatch_module(blk_shim)
    finally:
        hf_esmfold_plugin.unpatch_module(trunk)


# ---------------------------------------------------------------------------
# Fix 4: esmc.py transformers 5.27.1 OutputRecorder hooks & position_embeddings
# ---------------------------------------------------------------------------


def _make_fake_tf_output_capturing_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    active_var: ContextVar[dict[str, list[Any]] | None] = ContextVar("output_collector", default=None)

    def install_output_capuring_hook(module: nn.Module, key: str, index: int = 0) -> Any:
        def output_capturing_hook(_mod: nn.Module, _args: Any, output: Any) -> None:
            collected = active_var.get()
            if collected is None or key not in collected:
                return
            val = output if not isinstance(output, tuple) else output[index]
            if val is not None:
                collected[key].append(val)

        # Match exact transformers.utils.output_capturing provenance verbatim!
        output_capturing_hook.__module__ = "transformers.utils.output_capturing"
        output_capturing_hook.__name__ = "output_capturing_hook"
        output_capturing_hook.__qualname__ = "install_output_capuring_hook.<locals>.output_capturing_hook"
        return module.register_forward_hook(output_capturing_hook)

    return _install_fake_module(
        monkeypatch,
        "transformers.utils.output_capturing",
        {
            "_active_collector": active_var,
            "install_output_capuring_hook": install_output_capuring_hook,
        },
    )


class _MockHF527EsmSelfAttention(nn.Module):
    def __init__(self, d: int = 64, h: int = 1) -> None:
        super().__init__()
        self.num_attention_heads = h
        self.position_embedding_type = "rotary"
        self.LayerNorm = nn.LayerNorm(d)
        self.query = nn.Linear(d, d, bias=True)
        self.key = nn.Linear(d, d, bias=True)
        self.value = nn.Linear(d, d, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: Any = None,
    ) -> tuple[torch.Tensor, None]:
        bsz, seq_len, d = x.shape
        n_h = self.num_attention_heads
        h_d = d // n_h
        xn = self.LayerNorm(x)
        q = self.query(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
        k = self.key(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
        v = self.value(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)

            def _rot(t: torch.Tensor) -> torch.Tensor:
                t1, t2 = t[..., : h_d // 2], t[..., h_d // 2 :]
                return torch.cat((-t2, t1), dim=-1)

            q = q * cos_u + _rot(q) * sin_u
            k = k * cos_u + _rot(k) * sin_u
        else:
            q, k = _rope_neox_f32(q), _rope_neox_f32(k)
        sc = torch.matmul(q, k.transpose(-1, -2)) * (h_d ** -0.5)
        if attention_mask is not None:
            sc = sc + attention_mask
        ao = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).reshape(bsz, seq_len, d)
        return ao, None


class _MockHF527EsmLayer(nn.Module):
    def __init__(self, d: int = 64, h: int = 1, ff: int = 128) -> None:
        super().__init__()
        self.is_decoder = False
        self.attention = nn.Module()
        self.attention.self = _MockHF527EsmSelfAttention(d, h)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(d, d, bias=True)
        self.LayerNorm = nn.LayerNorm(d)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(d, ff, bias=True)
        self.output = nn.Module()
        self.output.dense = nn.Linear(ff, d, bias=True)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None, position_embeddings: Any = None) -> torch.Tensor:
        ao, _ = self.attention.self(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        x = x + self.attention.output.dense(ao)
        return x + self.output.dense(F.gelu(self.intermediate.dense(self.LayerNorm(x)), approximate="none"))


class _MockHF527EsmEncoder(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 64, h: int = 1, ff: int = 128) -> None:
        super().__init__()
        self.layer = nn.ModuleList([_MockHF527EsmLayer(d, h, ff) for _ in range(n_layers)])
        self.emb_layer_norm_after = nn.LayerNorm(d)
        self.stock_calls = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: Any = None,
        encoder_hidden_states: Any = None,
        encoder_attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: Any = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        position_embeddings: Any = None,
        return_dict: bool = False,
    ) -> Any:
        _ = (head_mask, encoder_hidden_states, encoder_attention_mask, past_key_values, use_cache, output_attentions)
        self.stock_calls += 1
        h = hidden_states
        hs = [h] if output_hidden_states else None
        for blk in self.layer:
            h = blk(h, attention_mask=attention_mask, position_embeddings=position_embeddings)
            if hs is not None:
                hs.append(h)
        h = self.emb_layer_norm_after(h)
        if hs is not None:
            hs[-1] = h
            return (h, tuple(hs)) if not return_dict else esmc_plugin._FallbackBaseModelOutput(h, tuple(hs))
        return (h,) if not return_dict else esmc_plugin._FallbackBaseModelOutput(h, None)


def test_fix4_esmc_ignores_inactive_transformers_output_recorder_hooks_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(404)
    oc_mod = _make_fake_tf_output_capturing_module(monkeypatch)
    enc = _init_frozen(_MockHF527EsmEncoder(n_layers=2, d=64, h=1, ff=128))
    for blk in enc.layer:
        oc_mod.install_output_capuring_hook(blk, "hidden_states", 0)
        oc_mod.install_output_capuring_hook(blk.attention.self, "attentions", 1)

    x = torch.randn(1, 5, 64)
    pos_emb = _default_hf_pos_emb(5, 64, 10000.0, bsz=1, dtype=x.dtype)

    def record_hidden_states() -> list[torch.Tensor]:
        collector: dict[str, list[torch.Tensor]] = {"hidden_states": []}
        tok = oc_mod._active_collector.set(collector)
        try:
            with torch.no_grad():
                enc(x, position_embeddings=pos_emb, output_hidden_states=True, return_dict=False)
        finally:
            oc_mod._active_collector.reset(tok)
        return collector["hidden_states"]

    with torch.no_grad():
        (ref_out,) = enc(x, position_embeddings=pos_emb, output_hidden_states=False, return_dict=False)
    ref_states = record_hidden_states()
    enc.stock_calls = 0

    afm_contract.reset_dispatch_stats()
    assert esmc_plugin.patch_module(enc).active
    try:
        # 1) Default inference (output_hidden_states=False, _active_collector=None OR empty {}):
        #    MUST accelerate cleanly despite permanent OutputRecorder hooks!
        with torch.no_grad():
            (got1,) = enc(x, position_embeddings=pos_emb, output_hidden_states=False, return_dict=False)
        tok = oc_mod._active_collector.set({})  # exact @capture_outputs inactive dict
        try:
            with torch.no_grad():
                (got2,) = enc(x, position_embeddings=pos_emb, output_hidden_states=False, return_dict=False)
        finally:
            oc_mod._active_collector.reset(tok)
        assert enc.stock_calls == 0
        torch.testing.assert_close(got1, ref_out, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got2, ref_out, atol=1e-4, rtol=1e-4)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:esm2_hf:cpu") == 2

        # 2) OutputRecorder sees each raw block output before the encoder's final norm.
        states = record_hidden_states()
        assert enc.stock_calls == 0
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:esm2_hf:cpu") == 3
        assert len(states) == len(ref_states) == len(enc.layer)
        torch.testing.assert_close(states, ref_states, atol=1e-4, rtol=1e-4)

        # 3) An active attention collector still requires the stock encoder.
        tok = oc_mod._active_collector.set({"attentions": []})
        try:
            with torch.no_grad():
                _ = enc(x, position_embeddings=pos_emb, return_dict=False)
        finally:
            oc_mod._active_collector.reset(tok)
        assert enc.stock_calls == 1
        assert afm_contract.get_dispatch_stats()["declines"].get("esmc:esm2_hf:descendant_hook") == 1

        # 4) Custom shifted position_embeddings MUST decline cleanly.
        shifted_pos = (pos_emb[0].roll(1, dims=1), pos_emb[1].roll(1, dims=1))
        with torch.no_grad():
            _ = enc(x, position_embeddings=shifted_pos, return_dict=False)
        assert enc.stock_calls == 2
        assert afm_contract.get_dispatch_stats()["declines"].get("esmc:esm2_hf:custom_position_embeddings") == 1

        # 5) Genuine user forward hook (or pre/backward hook) on layer OR attention.self MUST decline!
        user_fired: list[int] = []
        uh = enc.layer[0].register_forward_hook(lambda _m, _i, _o: user_fired.append(1))
        try:
            with torch.no_grad():
                _ = enc(x, position_embeddings=pos_emb, return_dict=False)
            assert user_fired == [1]
            assert enc.stock_calls == 3
        finally:
            uh.remove()

        attn_fired: list[int] = []
        ah = enc.layer[0].attention.self.register_forward_pre_hook(lambda _m, _i: attn_fired.append(1))
        try:
            with torch.no_grad():
                _ = enc(x, position_embeddings=pos_emb, return_dict=False)
            assert attn_fired == [1]
            assert enc.stock_calls == 4
        finally:
            ah.remove()

        # 6) output_attentions=True falls back to the stock encoder.
        with torch.no_grad():
            _ = enc(x, position_embeddings=pos_emb, output_attentions=True, return_dict=False)
        assert enc.stock_calls == 5
    finally:
        esmc_plugin.unpatch_module(enc)


# ---------------------------------------------------------------------------
# Fix 5: biohub/ESMFold2-Fast (modeling_esmfold2 + folding_trunk + EsmcModel)
# ---------------------------------------------------------------------------


class _HF2TriMul(nn.Module):
    def __init__(self, dim: int = 256, outgoing: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.outgoing = outgoing
        self.norm_start = nn.LayerNorm(dim)
        self.norm_mix = nn.LayerNorm(dim)
        self.proj_bundle = nn.Linear(dim, 4 * dim, bias=False)
        self.proj_emit = nn.Linear(dim, dim, bias=False)
        self.proj_gate = nn.Linear(dim, dim, bias=False)

    def forward(self, pair_grid: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        if visibility is None:
            visibility = pair_grid.new_ones(pair_grid.shape[:-1])
        n = self.norm_start(pair_grid.float())
        sig, gate = self.proj_bundle(n).split(2 * self.dim, dim=-1)
        routed = sig * torch.sigmoid(gate) * visibility.float().unsqueeze(-1)
        left, right = routed.chunk(2, dim=-1)
        eq = "bikd,bjkd->bijd" if self.outgoing else "bkid,bkjd->bijd"
        mixed = self.proj_emit(self.norm_mix(torch.einsum(eq, left, right)))
        return (mixed * torch.sigmoid(self.proj_gate(n))).to(pair_grid.dtype)


class _HF2SwiGLU(nn.Module):
    def __init__(self, dim: int = 256, inter: int = 1024) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(dim, 2 * inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(up * F.silu(gate))


class _HF2Transition(nn.Module):
    def __init__(self, dim: int = 256, inter: int = 1024) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = _HF2SwiGLU(dim, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() + self.mlp(self.norm(x.float()))).to(x.dtype)


class _HF2PairUpdateLayer(nn.Module):
    def __init__(self, dim: int = 256, inter: int = 1024) -> None:
        super().__init__()
        self.tri_mul_out = _HF2TriMul(dim, outgoing=True)
        self.tri_mul_in = _HF2TriMul(dim, outgoing=False)
        self.pair_transition = _HF2Transition(dim, inter)

    def forward(self, pair_states: torch.Tensor, pair_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        pair_states = pair_states + self.tri_mul_out(pair_states, visibility=pair_attention_mask)
        pair_states = pair_states + self.tri_mul_in(pair_states, visibility=pair_attention_mask)
        pair_states = self.pair_transition(pair_states)
        return pair_states


class EsmFold2PairUpdateStack(nn.Module):
    """Exact transformers.models.esmfold2.modeling_esmfold2.EsmFold2PairUpdateStack replica."""

    def __init__(self, num_layers: int = 2, dim: int = 256, inter: int = 1024) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_HF2PairUpdateLayer(dim, inter) for _ in range(num_layers)])
        self.stock_calls = 0

    def forward(self, pair_states: torch.Tensor, pair_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.stock_calls += 1
        for layer in self.layers:
            pair_states = layer(pair_states, pair_attention_mask=pair_attention_mask)
        return pair_states


class _HF527EsmcAttention(nn.Module):
    def __init__(self, d: int = 128, n_heads: int = 2, k_heads: int | None = None, bias: bool = False) -> None:
        super().__init__()
        kh = n_heads if k_heads is None else k_heads
        self.head_dim = d // n_heads
        self.q_proj = nn.Linear(d, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d, kh * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d, kh * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d, bias=bias)
        self.q_norm = nn.LayerNorm(d, bias=False)
        self.k_norm = nn.LayerNorm(d, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        valid_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, d = hidden_states.shape
        n_heads = d // self.head_dim
        q = self.q_norm(self.q_proj(hidden_states.float())).reshape(bsz, seq_len, n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states.float())).reshape(bsz, seq_len, n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states.float()).reshape(bsz, seq_len, n_heads, self.head_dim).transpose(1, 2)
        q, k = _rope_neox_f32(q), _rope_neox_f32(k)
        sc = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        if attention_mask is not None:
            sc = sc.masked_fill(~attention_mask[:, None], -1e9)
        probs = torch.softmax(sc, dim=-1)
        if valid_q is not None:
            probs = probs * valid_q[:, None, :, None].float()
        ao = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, d)
        return self.o_proj(ao).to(dtype=hidden_states.dtype)


class _HF527EsmcMLP(nn.Module):
    def __init__(self, d: int = 128, ff: int = 256, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=bias)
        self.up_proj = nn.Linear(d, ff, bias=bias)
        self.down_proj = nn.Linear(ff, d, bias=bias)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _HF527EsmcLayer(nn.Module):
    def __init__(self, d: int = 128, n_heads: int = 2, ff: int = 256, n_layers: int = 2, *, k_heads: int | None = None, bias: bool = False) -> None:
        super().__init__()
        self.self_attn = _HF527EsmcAttention(d, n_heads, k_heads=k_heads, bias=bias)
        self.mlp = _HF527EsmcMLP(d, ff, bias=bias)
        self.input_layernorm = nn.LayerNorm(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.scaling_factor = math.sqrt(n_layers / 36.0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        valid_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xf = hidden_states.float()
        xf = xf + self.self_attn(self.input_layernorm(xf), attention_mask=attention_mask, valid_q=valid_q).float() / self.scaling_factor
        xf = xf + self.mlp(self.post_attention_layernorm(xf)).float() / self.scaling_factor
        return xf.to(dtype=hidden_states.dtype)


class EsmcModel(nn.Module):
    """Exact transformers.models.esmc.modeling_esmc.EsmcModel replica."""

    def __init__(
        self,
        n_layers: int = 2,
        d: int = 128,
        n_heads: int = 2,
        ff: int = 256,
        *,
        hidden_act: str = "silu",
        rope_type: str = "default",
        k_heads: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            hidden_size=d,
            intermediate_size=ff,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            hidden_act=hidden_act,
            rope_parameters={"rope_theta": 10000.0, "rope_type": rope_type},
            output_hidden_states=False,
            output_attentions=False,
            return_dict=True,
        )
        self.embed_tokens = nn.Embedding(64, d)
        self.rotary_emb = nn.Module()
        self.layers = nn.ModuleList(
            [_HF527EsmcLayer(d, n_heads, ff, n_layers, k_heads=k_heads, bias=bias) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d, bias=False)
        self.stock_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        sequence_id: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = position_ids
        self.stock_calls += 1
        assert input_ids is not None
        h = self.embed_tokens(input_ids)
        bsz, seq_len = input_ids.shape
        if sequence_id is not None:
            valid = sequence_id >= 0
            mask_bll = (sequence_id[:, :, None] == sequence_id[:, None, :]) & valid[:, :, None] & valid[:, None, :]
            valid_q: torch.Tensor | None = valid
        elif attention_mask is not None:
            valid_k = attention_mask.bool() if attention_mask.dtype == torch.bool else (attention_mask != 0)
            mask_bll = valid_k[:, None, :].expand(bsz, seq_len, seq_len)
            valid_q = None
        else:
            mask_bll = None
            valid_q = None
        ohs = bool(kwargs.get("output_hidden_states", self.config.output_hidden_states))
        hs = [h] if ohs else None
        for layer in self.layers:
            h = layer(h, attention_mask=mask_bll, valid_q=valid_q)
            if hs is not None:
                hs.append(h)
        out = self.norm(h)
        all_h = None
        if hs is not None:
            hs[-1] = out
            all_h = tuple(hs)
        if kwargs.get("return_dict", True) is False:
            return (out, all_h) if all_h is not None else (out,)
        return esmc_plugin._FallbackBaseModelOutput(last_hidden_state=out, hidden_states=all_h)


def test_fix5_esmfold2_transformers527_pair_stack_and_folding_trunk(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(505)
    afm_contract.reset_dispatch_stats()
    _install_fake_module(
        monkeypatch,
        "transformers.models.esmfold2.modeling_esmfold2",
        {"EsmFold2PairUpdateStack": EsmFold2PairUpdateStack},
    )
    assert "transformers.models.esmfold2.modeling_esmfold2" in esmfold2_plugin.PLUGIN.trigger_modules

    ft = _init_frozen(EsmFold2PairUpdateStack(num_layers=2, dim=256, inter=1024))
    wrapper = nn.Module()
    wrapper.folding_trunk = ft
    assert esmfold2_plugin._unwrap_esmfold2_target(wrapper) is ft
    spec = esmfold2_plugin.detect_esmfold2_module(wrapper)
    assert spec is not None and spec.c_z == 256 and spec.c_z_mid == 256 and spec.trans_factor == 4

    z = torch.randn(1, 5, 5, 256)
    pm = torch.ones(1, 5, 5, dtype=torch.float32)
    pm[0, 4, :] = 0.0
    pm[0, :, 4] = 0.0
    with torch.no_grad():
        ref_none = ft(z, pair_attention_mask=None)
        ref_mask = ft(z, pair_attention_mask=pm)
    ft.stock_calls = 0

    res = esmfold2_plugin.patch_esmfold2()
    assert res.active
    assert "transformers.models.esmfold2.modeling_esmfold2.EsmFold2PairUpdateStack.forward" in res.patched_symbols
    try:
        with torch.no_grad():
            got_none = wrapper.folding_trunk(z, pair_attention_mask=None)
            got_mask = wrapper.folding_trunk(z, pair_attention_mask=pm)
        assert ft.stock_calls == 0
        torch.testing.assert_close(got_none, ref_none, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_mask, ref_mask, atol=1e-4, rtol=1e-4)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pair_only_fwd:cpu") == 2
    finally:
        esmfold2_plugin.unpatch_esmfold2()

    # Check 97a6cab active-autograd consistency: trainable param still accelerates under no_grad!
    ft_grad = _init_frozen(EsmFold2PairUpdateStack(num_layers=1, dim=256, inter=1024))
    next(ft_grad.parameters()).requires_grad_(True)
    cache = TorchWeightSlabCache()
    assert esmfold2_plugin.patch_module(ft_grad, cache=cache).active
    try:
        afm_contract.reset_dispatch_stats()
        with torch.no_grad():
            _ = ft_grad(z, pair_attention_mask=None)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pair_only_fwd:cpu") == 1
        with torch.enable_grad():
            _ = ft_grad(z, pair_attention_mask=None)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmfold2:pair_only_fwd:cpu") == 1
    finally:
        esmfold2_plugin.unpatch_module(ft_grad)


def test_fix5_hf_esmc_model_detection_dispatch_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(606)
    afm_contract.reset_dispatch_stats()
    oc_mod = _make_fake_tf_output_capturing_module(monkeypatch)
    _install_fake_module(
        monkeypatch,
        "transformers.models.esmc.modeling_esmc",
        {"EsmcModel": EsmcModel},
    )

    # Reject incompatible EsmcModel variants.
    assert esmc_plugin.detect_esmc_module(EsmcModel(hidden_act="gelu")) is None
    assert esmc_plugin.detect_esmc_module(EsmcModel(rope_type="yarn")) is None
    assert esmc_plugin.detect_esmc_module(EsmcModel(k_heads=1)) is None
    assert esmc_plugin.detect_esmc_module(EsmcModel(bias=True)) is None

    m = _init_frozen(EsmcModel(n_layers=2, d=128, n_heads=2, ff=256))
    for blk in m.layers:
        oc_mod.install_output_capuring_hook(blk, "hidden_states", 0)
        oc_mod.install_output_capuring_hook(blk.self_attn, "attentions", 1)
    spec = esmc_plugin.detect_esmc_module(m)
    assert spec is not None and spec.kind == "hf_esmc_model"
    assert spec.d_model == 128 and spec.n_heads == 2 and spec.ff_hidden == 256

    ids = torch.tensor([[0, 4, 7, 2, 1, 1], [0, 8, 9, 10, 11, 2]], dtype=torch.long)
    attn_mask = torch.tensor([[True, True, True, True, False, False], [True, True, True, True, True, True]])
    sid_multi = torch.tensor([[0, 0, 2, 1, 1, -1], [0, 0, 0, 0, 0, 0]], dtype=torch.int64)

    with torch.no_grad():
        ref_am = m(input_ids=ids, attention_mask=attn_mask, output_hidden_states=True)
        ref_sid = m(input_ids=ids, sequence_id=sid_multi, attention_mask=torch.zeros_like(attn_mask), output_hidden_states=True)
        ref_plain = m(input_ids=ids, output_hidden_states=False, return_dict=False)
    m.stock_calls = 0

    res = esmc_plugin.patch_esmc()
    assert res.active and "transformers.models.esmc.modeling_esmc.EsmcModel.forward" in res.patched_symbols
    try:
        with torch.no_grad():
            got_am = m(input_ids=ids, attention_mask=attn_mask, output_hidden_states=True)
            got_sid = m(input_ids=ids, sequence_id=sid_multi, attention_mask=torch.zeros_like(attn_mask), output_hidden_states=True)
            got_plain = m(input_ids=ids, output_hidden_states=False, return_dict=False)
        assert m.stock_calls == 0
        # Valid positions match exactly for single-chain attention_mask; pad row excluded.
        torch.testing.assert_close(got_am.last_hidden_state[0, :4], ref_am.last_hidden_state[0, :4], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_am.last_hidden_state[1], ref_am.last_hidden_state[1], atol=1e-4, rtol=1e-4)
        assert len(got_am.hidden_states) == 3
        torch.testing.assert_close(got_am.hidden_states[0], m.embed_tokens(ids), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(got_am.hidden_states[-1], got_am.last_hidden_state, atol=1e-6, rtol=1e-6)
        # Multi-chain sequence_id matches on ALL positions (including pad -1), ignoring attention_mask.
        torch.testing.assert_close(got_sid.last_hidden_state, ref_sid.last_hidden_state, atol=1e-4, rtol=1e-4)
        for gh, rh in zip(got_sid.hidden_states, ref_sid.hidden_states):
            torch.testing.assert_close(gh, rh, atol=1e-4, rtol=1e-4)
        # return_dict=False returns 1-tuple.
        assert isinstance(got_plain, tuple) and len(got_plain) == 1
        torch.testing.assert_close(got_plain[0], ref_plain[0], atol=1e-4, rtol=1e-4)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:hf_esmc_model:cpu") == 3

        # Guard checks: outer active collector, custom position_ids, output_attentions=True, tie_last=False.
        tok = oc_mod._active_collector.set({"hidden_states": []})
        try:
            with torch.no_grad():
                _ = m(input_ids=ids, output_hidden_states=True)
        finally:
            oc_mod._active_collector.reset(tok)
        assert m.stock_calls == 1

        with torch.no_grad():
            _ = m(input_ids=ids, position_ids=torch.arange(6).unsqueeze(0))
            _ = m(input_ids=ids, output_attentions=True)
            _ = m(input_ids=ids, tie_last_hidden_states=False)
        assert m.stock_calls == 4

        # Trainable weight still accelerates under torch.no_grad() (97a6cab parity).
        next(m.layers[0].parameters()).requires_grad_(True)
        with torch.no_grad():
            _ = m(input_ids=ids, output_hidden_states=False)
        assert m.stock_calls == 4
        with torch.enable_grad():
            _ = m(input_ids=ids, output_hidden_states=False)
        assert m.stock_calls == 5
    finally:
        esmc_plugin.unpatch_esmc()


# ---------------------------------------------------------------------------
# Wave 12 Track B: EsmModel.forward output_hidden_states=True (tf 5.x) &
# incremental multi-module esmc.patch()
# ---------------------------------------------------------------------------


class _MockHF527EsmEmbeddings(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 64) -> None:
        super().__init__()
        self.position_embedding_type = "rotary"
        self.word_embeddings = nn.Embedding(vocab, d, padding_idx=1)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (position_ids,)
        x = inputs_embeds if inputs_embeds is not None else self.word_embeddings(input_ids)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class _MockHF527EsmModel(nn.Module):
    """Mirrors transformers 5.x EsmModel (@capture_outputs wrapping encoder)."""

    def __init__(self, oc_mod: types.ModuleType, n_layers: int = 3, d: int = 64, h: int = 1, ff: int = 128, *, with_pooler: bool = True) -> None:
        super().__init__()
        self._oc_mod = oc_mod
        self.config = types.SimpleNamespace(
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            is_decoder=False,
            add_cross_attention=False,
            position_embedding_type="rotary",
        )
        self.embeddings = _MockHF527EsmEmbeddings(vocab=32, d=d)
        self.encoder = _MockHF527EsmEncoder(n_layers=n_layers, d=d, h=h, ff=ff)
        self.pooler = nn.Sequential(nn.Linear(d, d), nn.Tanh()) if with_pooler else None
        self.stock_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
    ) -> Any:
        self.stock_calls += 1
        use_hs = bool(self.config.output_hidden_states if output_hidden_states is None else output_hidden_states)
        use_rd = bool(self.config.return_dict if return_dict is None else return_dict)
        collector: dict[str, list[Any]] = {}
        if use_hs:
            collector["hidden_states"] = []
        tok = self._oc_mod._active_collector.set(collector)
        try:
            x = self.embeddings(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds)
            enc_mask = None
            if attention_mask is not None:
                enc_mask = (1.0 - attention_mask[:, None, None, :].to(dtype=x.dtype)) * -1e9
            enc_out = self.encoder(
                x,
                attention_mask=enc_mask,
                output_attentions=bool(output_attentions),
                output_hidden_states=use_hs,
                return_dict=False,
            )
            last_h = enc_out[0]
            hs = enc_out[1] if use_hs else None
            pooled = self.pooler(last_h) if self.pooler is not None else None
            if not use_rd:
                return (last_h, pooled, hs) if use_hs else (last_h, pooled)
            return esmc_plugin._FallbackBaseModelOutputWithPooling(
                last_hidden_state=last_h,
                pooler_output=pooled,
                hidden_states=hs,
            )
        finally:
            self._oc_mod._active_collector.reset(tok)


def test_w12_esm_model_tf5_output_hidden_states_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(707)
    afm_contract.reset_dispatch_stats()
    oc_mod = _make_fake_tf_output_capturing_module(monkeypatch)
    _install_fake_module(
        monkeypatch,
        "transformers.modeling_outputs",
        {"BaseModelOutputWithPoolingAndCrossAttentions": esmc_plugin._FallbackBaseModelOutputWithPooling},
    )
    model = _init_frozen(_MockHF527EsmModel(oc_mod, n_layers=3, d=64, h=1, ff=128, with_pooler=True))
    for blk in model.encoder.layer:
        oc_mod.install_output_capuring_hook(blk, "hidden_states", 0)
        oc_mod.install_output_capuring_hook(blk.attention.self, "attentions", 1)

    ids = torch.tensor([[0, 4, 7, 2, 5]], dtype=torch.long)
    with torch.no_grad():
        ref_hs = model(input_ids=ids, output_hidden_states=True, return_dict=True)
        ref_tuple = model(input_ids=ids, output_hidden_states=True, return_dict=False)
        ref_plain = model(input_ids=ids, output_hidden_states=False, return_dict=True)
    model.stock_calls = 0
    model.encoder.stock_calls = 0

    spec = esmc_plugin.detect_esmc_module(model)
    assert spec is not None and spec.kind == "esm2_hf_model"
    assert esmc_plugin.patch_module(model).active
    try:
        with torch.no_grad():
            got_hs = model(input_ids=ids, output_hidden_states=True, return_dict=True)
            got_tuple = model(input_ids=ids, output_hidden_states=True, return_dict=False)
            got_plain = model(input_ids=ids, output_hidden_states=False, return_dict=True)

        assert model.stock_calls == 0
        assert model.encoder.stock_calls == 0
        assert got_hs.hidden_states is not None and len(got_hs.hidden_states) == 4  # n_layers + 1
        torch.testing.assert_close(got_hs.last_hidden_state, ref_hs.last_hidden_state, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_hs.pooler_output, ref_hs.pooler_output, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_hs.hidden_states[-1], got_hs.last_hidden_state, atol=1e-6, rtol=1e-6)
        for gh, rh in zip(got_hs.hidden_states, ref_hs.hidden_states):
            torch.testing.assert_close(gh, rh, atol=1e-4, rtol=1e-4)

        # return_dict=False tuple parity: (last_hidden_state, pooler_output, hidden_states)
        assert isinstance(got_tuple, tuple) and len(got_tuple) == 3
        torch.testing.assert_close(got_tuple[0], ref_tuple[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_tuple[1], ref_tuple[1], atol=1e-4, rtol=1e-4)
        assert len(got_tuple[2]) == 4
        assert got_plain.hidden_states is None
        torch.testing.assert_close(got_plain.last_hidden_state, ref_plain.last_hidden_state, atol=1e-4, rtol=1e-4)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:esm2_hf_model:cpu") == 3

        # Outer active collector MUST decline.
        tok = oc_mod._active_collector.set({"hidden_states": []})
        try:
            with torch.no_grad():
                _ = model(input_ids=ids, output_hidden_states=True)
        finally:
            oc_mod._active_collector.reset(tok)
        assert model.stock_calls == 1

        # output_attentions=True MUST decline.
        with torch.no_grad():
            _ = model(input_ids=ids, output_attentions=True)
        assert model.stock_calls == 2

        # Genuine user hook on encoder.layer[0] MUST decline.
        fired: list[int] = []
        uh = model.encoder.layer[0].register_forward_hook(lambda _m, _i, _o: fired.append(1))
        try:
            with torch.no_grad():
                _ = model(input_ids=ids, output_hidden_states=True)
            assert fired == [1]
            assert model.stock_calls == 3
        finally:
            uh.remove()
    finally:
        esmc_plugin.unpatch_module(model)


def test_w12_esmc_incremental_multi_module_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure clean plugin state and simulate importing esm.models.esmc.layers first,
    # calling patch_esmc(), THEN importing transformers.models.esm.modeling_esm and calling patch_esmc().
    esmc_plugin.unpatch_esmc()
    real_import = esmc_plugin.importlib.import_module
    loaded: dict[str, types.ModuleType] = {}

    class _DummyEsmcStack(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _DummyEsmEncoder(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _DummyEsmModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    esmc_mod = types.ModuleType("esm.models.esmc.layers")
    esmc_mod.EsmcTransformerStack = _DummyEsmcStack  # type: ignore[attr-defined]
    esm_mod = types.ModuleType("transformers.models.esm.modeling_esm")
    esm_mod.EsmEncoder = _DummyEsmEncoder  # type: ignore[attr-defined]
    esm_mod.EsmModel = _DummyEsmModel  # type: ignore[attr-defined]

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name in (
            "esm.models.esmc.layers",
            "esm.layers.transformer_stack",
            "transformers.models.esmc.modeling_esmc",
            "transformers.models.esm.modeling_esm",
            "esm.model.esm2",
            "esm.models.esm3",
        ):
            if name in loaded:
                return loaded[name]
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    monkeypatch.setattr(esmc_plugin.importlib, "import_module", _fake_import)
    try:
        loaded["esm.models.esmc.layers"] = esmc_mod
        r1 = esmc_plugin.patch_esmc()
        assert r1.active and r1.reason == "patched"
        assert r1.patched_symbols == ("esm.models.esmc.layers.EsmcTransformerStack.forward",)

        # Import transformers.models.esm.modeling_esm AFTER first patch_esmc() call.
        loaded["transformers.models.esm.modeling_esm"] = esm_mod
        r2 = esmc_plugin.patch_esmc()
        assert r2.active and r2.reason == "patched"
        assert "esm.models.esmc.layers.EsmcTransformerStack.forward" in r2.patched_symbols
        assert "transformers.models.esm.modeling_esm.EsmEncoder.forward" in r2.patched_symbols
        assert "transformers.models.esm.modeling_esm.EsmModel.forward" in r2.patched_symbols

        # Third call with no new modules returns already_patched.
        r3 = esmc_plugin.patch_esmc()
        assert r3.active and r3.reason == "already_patched"
        assert r3.patched_symbols == r2.patched_symbols
    finally:
        esmc_plugin.unpatch_esmc()
        assert not esmc_plugin.PLUGIN._active
        assert esmc_plugin.PLUGIN._patched_symbols == []
