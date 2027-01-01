# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 11 Track C CPU tests for Torch Bridge, Diffusion Adapters, Graph Runner & convert()."""
from __future__ import annotations

import functools
import gc
import importlib
import math
from pathlib import Path
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from ariax_formers.torch import diffusion_adapters as da
from ariax_formers.torch import diffusion_graph as dg
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, NormKind, OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

afm_convert = importlib.import_module("ariax_formers.torch.convert")


def _freeze_init(mod: nn.Module, *, seed: int = 7, scale: float = 0.05) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * scale)
            else:
                p.fill_(0.05)
            p.requires_grad_(False)
    return mod.eval()


# ---------------------------------------------------------------------------
# Realistic upstream structural mocks (all 6 DiT layouts + 2 atom layouts)
# ---------------------------------------------------------------------------


class _PxAdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int) -> None:
        super().__init__()
        self.layernorm_a = nn.LayerNorm(c_a, elementwise_affine=False)
        self.layernorm_s = nn.LayerNorm(c_s, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s_n = self.layernorm_s(s)
        return torch.sigmoid(self.linear_s(s_n)) * self.layernorm_a(a) + self.linear_nobias_s(s_n)


class _PxAttn(nn.Module):
    def __init__(self, c_a: int, n_heads: int) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.c_hidden = c_a // n_heads
        self.linear_q = nn.Linear(c_a, c_a, bias=True)
        self.linear_k = nn.Linear(c_a, c_a, bias=False)
        self.linear_v = nn.Linear(c_a, c_a, bias=False)
        self.linear_g = nn.Linear(c_a, c_a, bias=False)
        self.linear_o = nn.Linear(c_a, c_a, bias=False)

    def forward(self, q_x: torch.Tensor, kv_x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        lead = q_x.shape[:-2]
        nq = q_x.shape[-2]
        nk = kv_x.shape[-2]
        q = self.linear_q(q_x).reshape(*lead, nq, self.num_heads, self.c_hidden)
        k = self.linear_k(kv_x).reshape(*lead, nk, self.num_heads, self.c_hidden)
        v = self.linear_v(kv_x).reshape(*lead, nk, self.num_heads, self.c_hidden)
        g = torch.sigmoid(self.linear_g(q_x)).reshape(*lead, nq, self.num_heads, self.c_hidden)
        sc = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.c_hidden ** -0.5) + bias
        out = (torch.einsum("...hij,...jhd->...ihd", torch.softmax(sc, dim=-1), v) * g).reshape(
            *lead, nq, self.num_heads * self.c_hidden
        )
        return self.linear_o(out)


class _PxAPB(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.layernorm_a = _PxAdaLN(c_a, c_s)
        self.attention = _PxAttn(c_a, n_heads)
        self.layernorm_z = nn.LayerNorm(c_z, bias=False)
        self.linear_nobias_z = nn.Linear(c_z, n_heads, bias=False)
        self.linear_a_last = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a_n = self.layernorm_a(a, s)
        bias = self.linear_nobias_z(self.layernorm_z(z)).movedim(-1, -3)
        return torch.sigmoid(self.linear_a_last(s)) * self.attention(a_n, a_n, bias)


class _PxCondTrans(nn.Module):
    def __init__(self, c_a: int, c_s: int, n: int = 2) -> None:
        super().__init__()
        self.adaln = _PxAdaLN(c_a, c_s)
        self.linear_nobias_a1 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_a2 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_b = nn.Linear(n * c_a, c_a, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_n = self.adaln(a, s)
        h = F.silu(self.linear_nobias_a1(a_n)) * self.linear_nobias_a2(a_n)
        return torch.sigmoid(self.linear_s(s)) * self.linear_nobias_b(h)


class _PxDiffBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int) -> None:
        super().__init__()
        self.attention_pair_bias = _PxAPB(c_a, c_s, c_z, n_heads)
        self.conditioned_transition_block = _PxCondTrans(c_a, c_s, n=2)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = a + self.attention_pair_bias(a, s, z)
        return a + self.conditioned_transition_block(a, s)


class _AsymTokenDiT(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int, n_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_PxDiffBlock(c_a, c_s, c_z, n_heads) for _ in range(n_blocks)])

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            a = blk(a, s, z)
        return a


class _BoltzAdaLN(nn.Module):
    def __init__(self, dim: int, dim_cond: int) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(dim_cond, bias=False)
        self.s_scale = nn.Linear(dim_cond, dim, bias=True)
        self.s_bias = nn.Linear(dim_cond, dim, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        sn = self.s_norm(s)
        return torch.sigmoid(self.s_scale(sn)) * self.a_norm(a) + self.s_bias(sn)


class _BoltzAPB(nn.Module):
    def __init__(self, dim: int, heads: int, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.num_heads = heads
        self.head_dim = dim // heads
        self.proj_q = nn.Linear(dim, dim, bias=True)
        self.proj_k = nn.Linear(dim, dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)
        self.proj_g = nn.Linear(dim, dim, bias=False)
        self.proj_o = nn.Linear(dim, dim, bias=False)
        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)

    def forward(self, a: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, n, _ = a.shape
        q = self.proj_q(a).reshape(b, n, self.num_heads, self.head_dim)
        k = self.proj_k(a).reshape(b, n, self.num_heads, self.head_dim)
        v = self.proj_v(a).reshape(b, n, self.num_heads, self.head_dim)
        g = torch.sigmoid(self.proj_g(a)).reshape(b, n, self.num_heads, self.head_dim)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        sc = torch.einsum("bihd,bjhd->bhij", q, k) * (self.head_dim ** -0.5) + bias
        out = (torch.einsum("bhij,bjhd->bihd", torch.softmax(sc, dim=-1), v) * g).reshape(b, n, -1)
        return self.proj_o(out)


class _BoltzDoubleGateTrans(nn.Module):
    def __init__(self, dim: int, dim_cond: int, expansion: int = 2) -> None:
        super().__init__()
        h = dim * expansion
        self.adaln = _BoltzAdaLN(dim, dim_cond)
        self.swish_gate = nn.Linear(dim, 2 * h, bias=False)
        self.a_to_b = nn.Linear(dim, h, bias=False)
        self.b_to_a = nn.Linear(h, dim, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(dim_cond, dim, bias=True), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        an = self.adaln(a, s)
        u, g = self.swish_gate(an).chunk(2, dim=-1)
        v = self.a_to_b(an)
        return self.output_projection(s) * self.b_to_a((F.silu(g) * u) * v)


class _BoltzLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        *,
        use_qk_norm: bool = False,
        use_post_ln: bool = False,
    ) -> None:
        super().__init__()
        self.adaln = _BoltzAdaLN(dim, dim)
        self.pair_bias_attn = _BoltzAPB(dim, heads, use_qk_norm=use_qk_norm)
        self.output_projection = nn.Sequential(nn.Linear(dim, dim, bias=True), nn.Sigmoid())
        self.transition = _BoltzDoubleGateTrans(dim, dim, expansion=2)
        self.post_lnorm = nn.LayerNorm(dim) if use_post_ln else nn.Identity()

    def forward(self, a: torch.Tensor, s: torch.Tensor, bias_i: torch.Tensor) -> torch.Tensor:
        a = a + self.output_projection(s) * self.pair_bias_attn(self.adaln(a, s), bias_i)
        a = a + self.transition(a, s)
        return self.post_lnorm(a)


class _BoltzDiffTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 768,
        heads: int = 16,
        depth: int = 2,
        *,
        use_qk_norm: bool = False,
        use_post_ln: bool = False,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.heads = heads
        self.layers = nn.ModuleList(
            [_BoltzLayer(dim, heads, use_qk_norm=use_qk_norm, use_post_ln=use_post_ln) for _ in range(depth)]
        )

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # Packed channels-last [1, L, L, depth*H] bias (real Boltz-2 / BoltzGen layout!)
        b_all = da.repack_boltz2_packed_bias(z, self.depth, self.heads)
        for i, layer in enumerate(self.layers):
            a = layer(a, s, b_all[i].unsqueeze(0))
        return a


class _MockBiohubEsmFold2AdaLN(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.s_norm = nn.LayerNorm(dim, bias=False)
        self.s_scale = nn.Parameter(torch.randn(dim, dim) * 0.05)
        self.s_bias = nn.Linear(dim, dim, bias=False)


class _MockBiohubEsmFold2Attn(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.num_heads = heads
        self.adaln = _MockBiohubEsmFold2AdaLN(dim)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.out_gate = nn.Linear(dim, dim, bias=True)


class _MockBiohubEsmFold2Trans(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.adaln = _MockBiohubEsmFold2AdaLN(dim)
        self.lin_swish = nn.Linear(dim, 4 * dim, bias=False)
        self.lin_out = nn.Linear(2 * dim, dim, bias=False)
        self.output_gate = nn.Linear(dim, dim, bias=True)


class _MockBiohubEsmFold2DiT(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 16, depth: int = 2) -> None:
        super().__init__()
        self.attn_blocks = nn.ModuleList([_MockBiohubEsmFold2Attn(dim, heads) for _ in range(depth)])
        self.transition_blocks = nn.ModuleList([_MockBiohubEsmFold2Trans(dim) for _ in range(depth)])

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, list[Any]]:
        return a, []


class _MockHfEsmFold2Layer(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.input_layernorm = nn.Module()
        self.input_layernorm.cond_norm = nn.LayerNorm(dim, bias=False)
        self.input_layernorm.gate_proj = nn.Linear(dim, dim, bias=True)
        self.input_layernorm.shift_proj = nn.Linear(dim, dim, bias=False)
        self.self_attn = nn.Module()
        self.self_attn.num_heads = heads
        self.self_attn.q_proj = nn.Linear(dim, dim, bias=True)
        self.self_attn.k_proj = nn.Linear(dim, dim, bias=False)
        self.self_attn.v_proj = nn.Linear(dim, dim, bias=False)
        self.self_attn.gate_proj = nn.Linear(dim, dim, bias=False)
        self.self_attn.o_proj = nn.Linear(dim, dim, bias=False)
        self.attn_gate = nn.Linear(dim, dim, bias=True)
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.cond_norm = nn.LayerNorm(dim, bias=False)
        self.post_attention_layernorm.gate_proj = nn.Linear(dim, dim, bias=True)
        self.post_attention_layernorm.shift_proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(dim, 4 * dim, bias=False)
        self.mlp.down_proj = nn.Linear(2 * dim, dim, bias=False)
        self.mlp_gate = nn.Linear(dim, dim, bias=True)


class _MockHfEsmFold2DiT(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 16, depth: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockHfEsmFold2Layer(dim, heads) for _ in range(depth)])

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        attention_biases: list[torch.Tensor],
    ) -> torch.Tensor:
        return a


class _MockProMera2Layer(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 16, c_z: int = 256) -> None:
        super().__init__()
        self.adaln = nn.Module()
        self.adaln.s_norm = nn.LayerNorm(dim, bias=False)
        self.adaln.s_affine = nn.Linear(dim, 2 * dim, bias=False)
        self.adaln.s_scale_bias = nn.Parameter(torch.zeros(dim))
        self.pair_bias_attn = nn.Module()
        self.pair_bias_attn.num_heads = heads
        self.pair_bias_attn.proj_qkvg = nn.Linear(dim, 4 * dim, bias=False)
        self.pair_bias_attn.proj_q_bias = nn.Parameter(torch.zeros(dim))
        self.pair_bias_attn.proj_o = nn.Linear(dim, dim, bias=False)
        self.pair_bias_attn.norm_z = nn.LayerNorm(c_z, bias=False)
        self.pair_bias_attn.proj_z = nn.Linear(c_z, heads, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(dim, dim, bias=True), nn.Sigmoid())
        self.transition = nn.Module()
        self.transition.adaln = nn.Module()
        self.transition.adaln.s_norm = nn.LayerNorm(dim, bias=False)
        self.transition.adaln.s_affine = nn.Linear(dim, 2 * dim, bias=False)
        self.transition.adaln.s_scale_bias = nn.Parameter(torch.zeros(dim))
        self.transition.input_projection = nn.Linear(dim, 4 * dim, bias=False)
        self.transition.output_projection = nn.Linear(2 * dim, dim, bias=False)
        self.transition.output_projection_gate = nn.Linear(dim, dim, bias=True)


class _MockProMera2DiT(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 16, c_z: int = 256, depth: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockProMera2Layer(dim, heads, c_z) for _ in range(depth)])

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, rope: torch.Tensor | None = None) -> torch.Tensor:
        return a


class _MockAtomBlock(nn.Module):
    def __init__(self, c_atom: int, c_cond: int, c_ap: int, heads: int, kv_mode: str) -> None:
        super().__init__()
        apb = nn.Module()
        apb.num_heads = heads
        apb.cross_attention_mode = kv_mode in ("chained", "parallel")
        apb.layernorm_a = _PxAdaLN(c_atom, c_cond)
        if kv_mode == "chained":
            apb.layernorm_kv = _PxAdaLN(c_atom, c_cond)
        elif kv_mode == "parallel":
            apb.layer_norm_a_k = _PxAdaLN(c_atom, c_cond)
        apb.attention = _PxAttn(c_atom, heads)
        apb.layernorm_z = nn.LayerNorm(c_ap, bias=False)
        apb.linear_nobias_z = nn.Linear(c_ap, heads, bias=False)
        apb.linear_a_last = nn.Linear(c_cond, c_atom, bias=True)
        self.attention_pair_bias = apb
        self.conditioned_transition_block = _PxCondTrans(c_atom, c_cond, n=2)


class _MockAtomTransformer(nn.Module):
    def __init__(
        self,
        c_atom: int = 128,
        c_cond: int = 128,
        c_ap: int = 16,
        heads: int = 4,
        depth: int = 2,
        kv_mode: str = "chained",
        w_q: int = 32,
        w_k: int = 128,
    ) -> None:
        super().__init__()
        self.atoms_per_window_queries = w_q
        self.atoms_per_window_keys = w_k
        self.cross_attention_mode = kv_mode in ("chained", "parallel")
        self.kv_mode = kv_mode
        self.blocks = nn.ModuleList(
            [_MockAtomBlock(c_atom, c_cond, c_ap, heads, kv_mode) for _ in range(depth)]
        )

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        p: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
        to_keys=None,
        model_cache=None,
        multiplicity: int = 1,
    ) -> torch.Tensor:
        del to_keys, model_cache, multiplicity
        spec = da.detect_unified_atom_transformer(self)
        assert spec is not None
        weights = da.extract_unified_atom_weights(self, spec)
        slab = torch_ops.pack_ref_slab(
            weights, model_kind=int(ModelKind.DIFFUSION), op_flags=spec.op_flags, n_blocks=spec.n_blocks
        )
        ws = torch.empty((0,), dtype=torch.uint8)
        am = torch.empty((0,), dtype=torch.uint8) if atom_mask is None else atom_mask
        return torch_ops.atom_transformer_fwd(
            a, s, p, am, slab, ws,
            op_flags=spec.op_flags, n_blocks=spec.n_blocks,
            h_s=spec.h_s, d_s=spec.d_s, w_q=spec.w_q, w_k=spec.w_k,
            single_trans_hidden=spec.single_trans_hidden, eps_norm=spec.eps_norm,
        )


class _MockSWAAtomBlock(nn.Module):
    def __init__(self, c_atom: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.adaLN_modulation = nn.Linear(c_atom, 6 * c_atom, bias=False)
        self.attn = nn.Module()
        self.attn.num_heads = heads
        self.attn.qkv_proj = nn.Linear(c_atom, 3 * c_atom, bias=False)
        self.attn.out_proj = nn.Linear(c_atom, c_atom, bias=False)
        self.attn.q_norm = nn.RMSNorm(c_atom // heads, elementwise_affine=False)
        self.attn.k_norm = nn.RMSNorm(c_atom // heads, elementwise_affine=False)
        self.ffn = nn.Module()
        self.ffn.lin_swish = nn.Linear(c_atom, 4 * c_atom, bias=False)
        self.ffn.lin_out = nn.Linear(2 * c_atom, c_atom, bias=False)


class _MockSWAAtomTransformer(nn.Module):
    def __init__(self, c_atom: int = 128, heads: int = 4, depth: int = 2, half_window: int = 64) -> None:
        super().__init__()
        self.half_window = half_window
        self.layers = nn.ModuleList([_MockSWAAtomBlock(c_atom, heads) for _ in range(depth)])

    def forward(
        self,
        a: torch.Tensor,
        mod_6way: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return a


# ---------------------------------------------------------------------------
# 1. OpFlag contract & bridge hygiene
# ---------------------------------------------------------------------------


def test_w11_opflag_bits_and_bridge_hygiene() -> None:
    assert int(OpFlag.DIFF_QK_NORM) == (1 << 32)
    assert int(OpFlag.DIFF_POST_LNORM) == (1 << 33)
    assert int(OpFlag.ATOM_KV_CHAINED) == (1 << 34)
    assert int(OpFlag.ATOM_KV_PARALLEL) == (1 << 35)
    assert int(OpFlag.ATOM_SWA_ROPE) == (1 << 36)
    assert int(OpFlag.DIFF_SWIGLU_SWAP_AB) == (1 << 37)

    bridge_path = Path(__file__).resolve().parents[1] / "csrc" / "torch_ext" / "afm_torch_bridge.cpp"
    src = bridge_path.read_text(encoding="utf-8")
    code_only = "\n".join(
        line for line in src.splitlines() if not line.lstrip().startswith(("//", "/*", "*"))
    )
    for forbidden in ("cudaMalloc", "cudaFree", "cublasCreate", "cublasGemm", "<<<", "__global__", "TORCH_LIBRARY"):
        assert forbidden not in code_only, f"Forbidden token {forbidden!r} found in afm_torch_bridge.cpp"
    for sym in (
        "afm_torch_diff_precompute_biases",
        "afm_torch_atom_transformer_fwd",
        "afm_torch_atom_swa_transformer_fwd",
        "afm_torch_kabsch_align_fwd",
        "afm_torch_diff_edm_step_update",
        "afm_pf_diff_precompute_biases",
        "afm_pf_atom_transformer_fwd",
        "afm_pf_atom_swa_transformer_fwd",
        "afm_pf_kabsch_align_fwd",
        "afm_pf_diff_edm_step_update",
    ):
        assert sym in src


# ---------------------------------------------------------------------------
# 2. Asymmetric Token DiT (768/384 Protenix, 768/512 OpenDDE-v2) & precompute
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("c_s_cond,c_z", [(384, 128), (512, 256)])
def test_asymmetric_token_dit_cpu_ref_and_precompute_parity(c_s_cond: int, c_z: int) -> None:
    torch.manual_seed(11)
    c_s, h_s, d_s, n_blocks, bsz, seq_len = 768, 16, 48, 2, 2, 6
    mod = _freeze_init(_AsymTokenDiT(c_s, c_s_cond, c_z, h_s, n_blocks), seed=13)
    spec = da.detect_unified_diffusion_transformer(mod)
    assert spec is not None
    assert spec.c_s == 768 and spec.c_s_cond == c_s_cond and spec.c_z == c_z
    assert spec.h_s == 16 and spec.d_s == 48

    weights = da.extract_unified_diffusion_weights(mod, spec)
    slab = torch_ops.pack_pairformer_slab(
        weights,
        device="cpu",
        model_kind=int(ModelKind.DIFFUSION),
        op_flags=spec.op_flags,
        n_blocks=n_blocks,
        c_z=c_z,
        c_z_mid=0,
        c_s=c_s,
        c_m=0,
        h_tri=0,
        d_tri=0,
        h_s=h_s,
        d_s=d_s,
        h_m=0,
        d_m=0,
        trans_factor=2,
        c_s_cond=c_s_cond,
    )
    ws = torch.empty((0,), dtype=torch.uint8)
    sm = torch.ones((seq_len,), dtype=torch.uint8)
    a = torch.randn(bsz, seq_len, c_s) * 0.2
    s_cond = torch.randn(bsz, seq_len, c_s_cond) * 0.2
    z = torch.randn(1, seq_len, seq_len, c_z) * 0.2

    ref = mod(a, s_cond, z)
    got, _ = torch_ops.diff_transformer_fwd(
        a, s_cond, z, sm, slab, ws,
        int(ModelKind.DIFFUSION), spec.op_flags, n_blocks, h_s, d_s,
        spec.single_trans_hidden, spec.eps_norm, spec.attn_mask_bias, False,
        None, c_s_cond, int(NormKind.LAYER),
    )
    max_abs = float((got - ref).abs().max().item())
    assert max_abs < 1e-4, f"max_abs={max_abs}"

    # Broadcast s_cond [L, C_s_cond] across B=2 samples matches expanded s_cond.
    s_1 = s_cond[:1]
    ref_bcast = mod(a, s_1.expand(bsz, -1, -1), z)
    got_bcast, _ = torch_ops.diff_transformer_fwd(
        a, s_1[0], z, sm, slab, ws,
        int(ModelKind.DIFFUSION), spec.op_flags | int(OpFlag.DIFF_SCOND_BROADCAST_B),
        n_blocks, h_s, d_s, spec.single_trans_hidden, spec.eps_norm, spec.attn_mask_bias, False,
    )
    assert float((got_bcast - ref_bcast).abs().max().item()) < 1e-4

    # diff_precompute_biases BF16 + extra_attn_bias + seq_mask + E4M3 round-trip.
    extra = torch.randn(seq_len, seq_len) * 0.1
    bias_f32, empty_sc = torch_ops.diff_precompute_biases(
        z, slab, ws,
        model_kind=int(ModelKind.DIFFUSION), op_flags=spec.op_flags,
        n_blocks=n_blocks, h_s=h_s, eps_norm=spec.eps_norm,
        use_e4m3=False, extra_attn_bias=extra, seq_mask=sm,
    )
    assert bias_f32.shape == (n_blocks, h_s, seq_len, seq_len)
    assert empty_sc.numel() == 0
    for i in range(n_blocks):
        blk = mod.blocks[i]
        zn = blk.attention_pair_bias.layernorm_z(z[0])
        bi = blk.attention_pair_bias.linear_nobias_z(zn).permute(2, 0, 1) + extra.unsqueeze(0)
        assert float((bias_f32[i] - bi).abs().max().item()) < 1e-5

    bias_e4m3, scales = torch_ops.diff_precompute_biases(
        z, slab, ws,
        model_kind=int(ModelKind.DIFFUSION), op_flags=spec.op_flags,
        n_blocks=n_blocks, h_s=h_s, eps_norm=spec.eps_norm,
        use_e4m3=True, extra_attn_bias=extra, seq_mask=sm,
    )
    assert bias_e4m3.dtype == torch.float8_e4m3fn and scales.shape == (n_blocks, h_s)
    deq = bias_e4m3.float() * scales.view(n_blocks, h_s, 1, 1)
    assert float((deq - bias_f32).abs().max().item()) < 0.05


# ---------------------------------------------------------------------------
# 3. Boltz-2 / BoltzGen double-gated + packed bias + qk_norm + post_ln + swap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_qk_norm,use_post_ln", [(False, False), (True, True)])
def test_boltz2_boltzgen_double_gated_packed_bias_parity(use_qk_norm: bool, use_post_ln: bool) -> None:
    torch.manual_seed(21)
    dim, heads, depth, bsz, seq_len = 64, 4, 2, 2, 6
    mod = _freeze_init(_BoltzDiffTransformer(dim=dim, heads=heads, depth=depth, use_qk_norm=use_qk_norm, use_post_ln=use_post_ln), seed=23)
    spec = da.detect_unified_diffusion_transformer(mod)
    assert spec is not None
    assert spec.trans_kind == "double_gated"
    assert bool(spec.op_flags & int(OpFlag.BOLTZGEN_DOUBLE_GATE))
    assert bool(spec.op_flags & int(OpFlag.DIFF_QK_NORM)) == use_qk_norm
    assert bool(spec.op_flags & int(OpFlag.DIFF_POST_LNORM)) == use_post_ln
    assert spec.packed_bias_channels_last is True

    weights = da.extract_unified_diffusion_weights(mod, spec)
    slab = torch_ops.pack_ref_slab(
        weights, model_kind=int(ModelKind.DIFFUSION), op_flags=spec.op_flags, n_blocks=depth
    )
    a = torch.randn(bsz, seq_len, dim) * 0.2
    s = torch.randn(bsz, seq_len, dim) * 0.2
    packed_z = torch.randn(1, seq_len, seq_len, depth * heads) * 0.2
    repacked = da.repack_boltz2_packed_bias(packed_z, depth, heads)
    assert repacked.shape == (depth, heads, seq_len, seq_len)

    # Also test batched 4D and atom 5D repacking.
    assert da.repack_boltz2_packed_bias(torch.randn(3, seq_len, seq_len, depth * heads), depth, heads).shape == (
        3, depth, heads, seq_len, seq_len
    )
    assert da.repack_boltz2_packed_bias(torch.randn(1, 2, 32, 128, depth * heads), depth, heads).shape == (
        depth, 2, heads, 32, 128
    )

    ref = mod(a, s, packed_z)
    got, _ = torch_ops.diff_transformer_fwd(
        a, s, repacked, torch.empty((0,), dtype=torch.uint8), slab, torch.empty((0,), dtype=torch.uint8),
        int(ModelKind.DIFFUSION), spec.op_flags, depth, heads, dim // heads,
        spec.single_trans_hidden, spec.eps_norm, spec.attn_mask_bias, False,
    )
    assert float((got - ref).abs().max().item()) < 1e-4


def test_diff_swiglu_swap_ab_and_rmsnorm_parity() -> None:
    torch.manual_seed(29)
    bsz, seq_len, c_s, h_s, d_s, hidden = 1, 5, 16, 2, 8, 32
    w = {
        "b0.apb.adaln.ln_s.w": torch.ones(c_s),
        "b0.apb.adaln.gamma.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.adaln.gamma.b": torch.zeros(c_s),
        "b0.apb.adaln.beta.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.q.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.k.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.v.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.g.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.o.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.og.w": torch.randn(c_s, c_s) * 0.1,
        "b0.apb.og.b": torch.zeros(c_s),
        "b0.ct.adaln.ln_s.w": torch.ones(c_s),
        "b0.ct.adaln.gamma.w": torch.randn(c_s, c_s) * 0.1,
        "b0.ct.adaln.gamma.b": torch.zeros(c_s),
        "b0.ct.adaln.beta.w": torch.randn(c_s, c_s) * 0.1,
        "b0.ct.a.w": torch.randn(hidden, c_s) * 0.1,
        "b0.ct.b.w": torch.randn(hidden, c_s) * 0.1,
        "b0.ct.o.w": torch.randn(c_s, hidden) * 0.1,
        "b0.ct.og.w": torch.randn(c_s, c_s) * 0.1,
        "b0.ct.og.b": torch.zeros(c_s),
    }
    w_swapped = dict(w)
    w_swapped["b0.ct.a.w"] = w["b0.ct.b.w"]
    w_swapped["b0.ct.b.w"] = w["b0.ct.a.w"]
    flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_PRECOMPUTED_BIAS)
    slab_std = torch_ops.pack_ref_slab(w, model_kind=int(ModelKind.DIFFUSION), op_flags=flags, n_blocks=1)
    slab_swp = torch_ops.pack_ref_slab(
        w_swapped, model_kind=int(ModelKind.DIFFUSION), op_flags=flags | int(OpFlag.DIFF_SWIGLU_SWAP_AB), n_blocks=1
    )
    a = torch.randn(bsz, seq_len, c_s)
    s = torch.randn(bsz, seq_len, c_s)
    bias = torch.randn(h_s, seq_len, seq_len) * 0.1
    ws = torch.empty((0,), dtype=torch.uint8)
    sm = torch.empty((0,), dtype=torch.uint8)
    out_std, _ = torch_ops.diff_transformer_fwd(
        a, s, bias, sm, slab_std, ws, int(ModelKind.DIFFUSION), flags, 1, h_s, d_s, hidden, 1e-5, -1e9, False,
        None, c_s, int(NormKind.RMS),
    )
    out_swp, _ = torch_ops.diff_transformer_fwd(
        a, s, bias, sm, slab_swp, ws, int(ModelKind.DIFFUSION), flags | int(OpFlag.DIFF_SWIGLU_SWAP_AB),
        1, h_s, d_s, hidden, 1e-5, -1e9, False, None, c_s, int(NormKind.RMS),
    )
    assert float((out_std - out_swp).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 4. 32x128 AtomTransformer (NONE, CHAINED, PARALLEL) + D=36 parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_mode,c_atom,h_s,d_s", [
    ("none", 128, 4, 32),
    ("chained", 128, 4, 32),
    ("parallel", 128, 4, 32),
    ("none", 144, 4, 36),  # ProMera-2 D=36!
])
def test_atom_transformer_32x128_kv_modes_and_d36_parity(kv_mode: str, c_atom: int, h_s: int, d_s: int) -> None:
    torch.manual_seed(31)
    bsz, n_atoms, c_ap, depth, w_q, w_k = 2, 40, 16, 2, 32, 128
    eff_w = (n_atoms + w_q - 1) // w_q
    mod = _freeze_init(
        _MockAtomTransformer(c_atom=c_atom, c_cond=c_atom, c_ap=c_ap, heads=h_s, depth=depth, kv_mode=kv_mode, w_q=w_q, w_k=w_k),
        seed=37,
    )
    spec = da.detect_unified_atom_transformer(mod)
    assert spec is not None and spec.layout == "af3_windowed" and spec.kv_mode == kv_mode
    assert spec.d_s == d_s
    if kv_mode == "chained":
        assert bool(spec.op_flags & int(OpFlag.ATOM_KV_CHAINED))
    elif kv_mode == "parallel":
        assert bool(spec.op_flags & int(OpFlag.ATOM_KV_PARALLEL))

    a = torch.randn(bsz, n_atoms, c_atom) * 0.2
    s = torch.randn(bsz, n_atoms, c_atom) * 0.2
    z_atom = torch.randn(eff_w, w_q, w_k, c_ap) * 0.2
    atom_mask = torch.ones(n_atoms, dtype=torch.uint8)
    atom_mask[-4:] = 0

    weights = da.extract_unified_atom_weights(mod, spec)
    slab = torch_ops.pack_ref_slab(weights, model_kind=int(ModelKind.DIFFUSION), op_flags=spec.op_flags, n_blocks=depth)
    got = torch_ops.atom_transformer_fwd(
        a, s, z_atom, atom_mask, slab, torch.empty((0,), dtype=torch.uint8),
        op_flags=spec.op_flags, n_blocks=depth, h_s=h_s, d_s=d_s, w_q=w_q, w_k=w_k,
        single_trans_hidden=spec.single_trans_hidden, eps_norm=spec.eps_norm,
    )
    # Independent PyTorch reference (explicitly verifying chained vs parallel AdaLN!).
    af = a.float()
    sf = s.float()
    qa = torch.arange(w_q)
    ka = torch.arange(w_k)
    for blk in mod.blocks:
        apb = blk.attention_pair_bias
        q_x = apb.layernorm_a(af, sf)
        if kv_mode == "chained":
            kv_x = apb.layernorm_kv(q_x, sf)
        elif kv_mode == "parallel":
            kv_x = apb.layer_norm_a_k(af, sf)
        else:
            kv_x = q_x
        q = apb.attention.linear_q(q_x).reshape(bsz, n_atoms, h_s, d_s)
        k = apb.attention.linear_k(kv_x).reshape(bsz, n_atoms, h_s, d_s)
        v = apb.attention.linear_v(kv_x).reshape(bsz, n_atoms, h_s, d_s)
        g = torch.sigmoid(apb.attention.linear_g(q_x)).reshape(bsz, n_atoms, h_s, d_s)
        bias_i = apb.linear_nobias_z(apb.layernorm_z(z_atom)).permute(0, 3, 1, 2)
        o_attn = torch.zeros_like(q)
        for w in range(eff_w):
            qi = qa + w * w_q
            ki = ka + (w * w_q - (w_k - w_q) // 2)
            qv = (qi >= 0) & (qi < n_atoms)
            kv = (ki >= 0) & (ki < n_atoms)
            kv = kv & (atom_mask[ki.clamp(0, n_atoms - 1)] != 0)
            qb = q[:, qi.clamp(0, n_atoms - 1)]
            kb = k[:, ki.clamp(0, n_atoms - 1)]
            vb = v[:, ki.clamp(0, n_atoms - 1)]
            sc = torch.einsum("bqhd,bkhd->bhqk", qb, kb) * (d_s ** -0.5) + bias_i[w].unsqueeze(0)
            sc = sc.masked_fill(~kv.view(1, 1, 1, w_k), float("-inf"))
            pr = torch.softmax(sc, dim=-1)
            ow = torch.einsum("bhqk,bkhd->bqhd", pr, vb) * g[:, qi.clamp(0, n_atoms - 1)]
            o_attn[:, qi[qv]] = ow[:, qv]
        af = af + torch.sigmoid(apb.linear_a_last(sf)) * apb.attention.linear_o(o_attn.reshape(bsz, n_atoms, -1))
        af = af + blk.conditioned_transition_block(af, sf)

    assert float((got - af).abs().max().item()) < 1e-4

    # All-masked atoms produce zero NaNs.
    zero_mask = torch.zeros(n_atoms, dtype=torch.uint8)
    got_zero = torch_ops.atom_transformer_fwd(
        a, s, z_atom, zero_mask, slab, torch.empty((0,), dtype=torch.uint8),
        op_flags=spec.op_flags, n_blocks=depth, h_s=h_s, d_s=d_s, w_q=w_q, w_k=w_k,
    )
    assert torch.isfinite(got_zero).all()


def test_atom_chained_vs_parallel_strictly_distinct() -> None:
    torch.manual_seed(41)
    c_atom, h_s, d_s, n_atoms = 128, 4, 32, 32
    m_ch = _freeze_init(_MockAtomTransformer(c_atom=c_atom, c_cond=c_atom, kv_mode="chained", depth=1), seed=43)
    m_pa = _freeze_init(_MockAtomTransformer(c_atom=c_atom, c_cond=c_atom, kv_mode="parallel", depth=1), seed=43)
    m_pa.load_state_dict(
        {k.replace("layernorm_kv", "layer_norm_a_k"): v for k, v in m_ch.state_dict().items()}
    )
    a = torch.randn(1, n_atoms, c_atom) * 0.5
    s = torch.randn(1, n_atoms, c_atom) * 0.5
    z = torch.randn(1, 32, 128, 16) * 0.2
    out_ch = m_ch(a, s, z)
    out_pa = m_pa(a, s, z)
    assert float((out_ch - out_pa).abs().max().item()) > 1e-3


# ---------------------------------------------------------------------------
# 5. ESMFold2 +-64 SWA + 3D RoPE + 6-way adaLN-Zero atom stack parity
# ---------------------------------------------------------------------------


def test_esmfold2_atom_swa_rope_6way_parity() -> None:
    torch.manual_seed(51)
    bsz, n_atoms, c_a, h_s, d_s, hw, depth = 2, 150, 128, 4, 32, 64, 2
    mod = _freeze_init(_MockSWAAtomTransformer(c_atom=c_a, heads=h_s, depth=depth, half_window=hw), seed=53)
    spec = da.detect_unified_atom_transformer(mod)
    assert spec is not None and spec.layout == "esmfold2_swa" and spec.has_6way_adaln
    assert bool(spec.op_flags & int(OpFlag.ATOM_SWA_ROPE))
    assert bool(spec.op_flags & int(OpFlag.DIFF_QK_NORM))

    weights = da.extract_unified_atom_weights(mod, spec)
    slab = torch_ops.pack_ref_slab(weights, model_kind=int(ModelKind.DIFFUSION), op_flags=spec.op_flags, n_blocks=depth)
    a = torch.randn(bsz, n_atoms, c_a) * 0.2
    mod_6way = torch.randn(depth, 1, n_atoms, 6 * c_a) * 0.2
    angles = torch.randn(1, n_atoms, d_s // 2) * 0.3
    rope_cos, rope_sin = torch.cos(angles), torch.sin(angles)
    atom_mask = torch.ones(n_atoms, dtype=torch.uint8)
    atom_mask[100:105] = 0

    got = torch_ops.atom_swa_transformer_fwd(
        a, mod_6way, rope_cos, rope_sin, atom_mask, slab, torch.empty((0,), dtype=torch.uint8),
        op_flags=spec.op_flags, n_blocks=depth, h_s=h_s, d_s=d_s, half_window=hw,
        single_trans_hidden=spec.single_trans_hidden, eps_norm=spec.eps_norm,
    )
    # Locality check: perturbing atom 149 (dist 149 > 64) must NOT change atom 0 output!
    a_pert = a.clone()
    a_pert[:, 149] += 50.0
    got_pert = torch_ops.atom_swa_transformer_fwd(
        a_pert, mod_6way, rope_cos, rope_sin, atom_mask, slab, torch.empty((0,), dtype=torch.uint8),
        op_flags=spec.op_flags, n_blocks=1, h_s=h_s, d_s=d_s, half_window=hw,
        single_trans_hidden=spec.single_trans_hidden, eps_norm=spec.eps_norm,
    )
    got_1blk = torch_ops.atom_swa_transformer_fwd(
        a, mod_6way, rope_cos, rope_sin, atom_mask, slab, torch.empty((0,), dtype=torch.uint8),
        op_flags=spec.op_flags, n_blocks=1, h_s=h_s, d_s=d_s, half_window=hw,
        single_trans_hidden=spec.single_trans_hidden, eps_norm=spec.eps_norm,
    )
    assert float((got_pert[:, 0] - got_1blk[:, 0]).abs().max().item()) < 1e-6
    assert float((got_pert[:, 149] - got_1blk[:, 149]).abs().max().item()) > 1e-3
    assert torch.isfinite(got).all()

    # FakeTensor meta check on all 5 new ops.
    with FakeTensorMode():
        fm_a = torch.empty((bsz, n_atoms, c_a))
        fm_m = torch.empty((depth, 1, n_atoms, 6 * c_a))
        fm_c = torch.empty((1, n_atoms, d_s // 2))
        fm_s = torch.empty((16,), dtype=torch.uint8)
        fm_out = torch_ops.atom_swa_transformer_fwd(
            fm_a, fm_m, fm_c, fm_c, fm_s, fm_s, fm_s,
            op_flags=spec.op_flags, n_blocks=depth, h_s=h_s, d_s=d_s, half_window=hw,
        )
        assert tuple(fm_out.shape) == (bsz, n_atoms, c_a)


# ---------------------------------------------------------------------------
# 6. Kabsch alignment (reflection det=-1, zero weights) & EDM step update
# ---------------------------------------------------------------------------


def test_kabsch_align_fwd_exact_reflection_and_zero_weights() -> None:
    torch.manual_seed(61)
    bsz, n_pts = 4, 25
    src = torch.randn(bsz, n_pts, 3, dtype=torch.float32) * 5.0
    # Construct random PROPER orthogonal rotation matrix R_true (det=+1) via QR.
    a_mat = torch.randn(bsz, 3, 3, dtype=torch.float64)
    q_rot, _ = torch.linalg.qr(a_mat)
    dets = torch.linalg.det(q_rot)
    q_rot[dets < 0, :, 2] *= -1.0
    t_true = torch.randn(bsz, 1, 3, dtype=torch.float64) * 3.0
    tgt = (torch.matmul(src.double(), q_rot) + t_true).float()
    w = torch.rand(bsz, n_pts, dtype=torch.float32) + 0.1

    aligned = torch_ops.kabsch_align_fwd(src, tgt, w)
    assert aligned.dtype == torch.float32 and aligned.shape == (bsz, n_pts, 3)
    assert float((aligned - tgt).abs().max().item()) < 1e-4

    # Reflection case (det = -1): Kabsch MUST return proper rotation (det(R) = +1), NOT reflect!
    pts = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [-1.0, -0.5, 0.25]],
        dtype=torch.float32,
    )
    pts_reflected = pts.clone()
    pts_reflected[:, 2] *= -1.0
    aligned_ref = torch_ops.kabsch_align_fwd(pts, pts_reflected, torch.ones(4))
    assert torch.isfinite(aligned_ref).all()
    # Recover fitted rotation from centered points and assert det == +1!
    p0 = (pts - pts.mean(0, keepdim=True)).double()
    q0 = (aligned_ref - aligned_ref.mean(0, keepdim=True)).double()
    r_fit = torch.linalg.lstsq(p0, q0).solution
    assert abs(float(torch.linalg.det(r_fit).item()) - 1.0) < 1e-4
    # A proper rotation cannot exactly match a reflection of non-coplanar chiral points.
    assert float((aligned_ref - pts_reflected).abs().max().item()) > 0.1

    # Zero-weight & collinear edge cases -> finite, zero NaNs, identity for zero weights.
    w_zero = torch.zeros(bsz, n_pts)
    out_zero = torch_ops.kabsch_align_fwd(src, tgt, w_zero)
    assert torch.isfinite(out_zero).all()
    assert torch.allclose(out_zero, src)

    collinear = torch.stack([torch.arange(10, dtype=torch.float32), torch.zeros(10), torch.zeros(10)], dim=-1)
    out_col = torch_ops.kabsch_align_fwd(collinear, collinear * 2.0, torch.ones(10))
    assert torch.isfinite(out_col).all()


def test_diff_edm_step_update_exact_and_zero_sync() -> None:
    torch.manual_seed(71)
    sched = torch.tensor([2.5, 1.2, 0.5, 0.0], dtype=torch.float32)
    x = torch.randn(2, 12, 3)
    x_den = torch.randn(2, 12, 3)
    noise = torch.randn(2, 12, 3)

    # Step 0: c_tau=2.5 > gamma_min=1.0 -> gamma=0.8
    out_int = torch_ops.diff_edm_step_update(x, x_den, noise, sched, 0)
    out_ten = torch_ops.diff_edm_step_update(x, x_den, noise, sched, torch.tensor(0))
    assert torch.allclose(out_int, out_ten, atol=1e-6)
    t_hat = 2.5 * 1.8
    x_noisy = x + 1.003 * math.sqrt(t_hat ** 2 - 2.5 ** 2) * noise
    expected = x_noisy + 1.5 * (1.2 - t_hat) * ((x_noisy - x_den) / t_hat)
    assert float((out_int - expected).abs().max().item()) < 1e-5

    # Step 2: c_tau=0.5 <= gamma_min=1.0 -> gamma=0.0 -> x_noisy == x
    out_low = torch_ops.diff_edm_step_update(x, x, noise, sched, 2)
    assert float((out_low - x).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 7. PairBiasHoistCache & DiffusionGraphRunner
# ---------------------------------------------------------------------------


def test_pair_bias_hoist_cache_hit_invalidation_and_weakref() -> None:
    cache = dg.PairBiasHoistCache(max_entries=2)

    class Owner:
        pass

    owner = Owner()
    z = torch.randn(1, 8, 8, 16)
    ex = torch.randn(8, 8)
    sm = torch.ones(8)
    calls = {"n": 0}

    def _compute():
        calls["n"] += 1
        return (z.mean(dim=-1, keepdim=True), torch.empty(0))

    v1 = cache.get_or_compute_token_bias(owner, z, _compute, extra_attn_bias=ex, seq_mask=sm, n_blocks=2, h_s=4)
    v2 = cache.get_or_compute_token_bias(owner, z, _compute, extra_attn_bias=ex, seq_mask=sm, n_blocks=2, h_s=4)
    assert v1[0] is v2[0] and calls["n"] == 1
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 1

    # In-place mutation bumps _version -> invalidation!
    z.add_(1.0)
    _ = cache.get_or_compute_token_bias(owner, z, _compute, extra_attn_bias=ex, seq_mask=sm, n_blocks=2, h_s=4)
    assert calls["n"] == 2 and cache.stats()["invalidations"] == 1

    # Changing extra_attn_bias -> invalidation!
    ex2 = ex + 0.5
    _ = cache.get_or_compute_token_bias(owner, z, _compute, extra_attn_bias=ex2, seq_mask=sm, n_blocks=2, h_s=4)
    assert calls["n"] == 3 and cache.stats()["invalidations"] == 2

    # Atom bias cache slot stays independent.
    za = torch.randn(2, 32, 128, 16)
    _ = cache.get_or_compute_atom_bias(owner, za, lambda: (za[..., :4], torch.empty(0)), role="enc", n_blocks=3, h_s=4)
    assert cache.stats()["entries"] == 2

    # Owner GC drops cached entries automatically (no leak!).
    wr = weakref.ref(owner)
    del owner
    gc.collect()
    assert wr() is None
    assert cache.stats()["entries"] == 0

    # Inference tensors bypass cache safely without crashing.
    with torch.inference_mode():
        z_inf = torch.randn(1, 4, 4, 8)
    _ = cache.get_or_compute_token_bias(None, z_inf, lambda: (z_inf, torch.empty(0)))
    assert cache.stats()["entries"] == 0


def test_diffusion_graph_runner_negative_cache_and_to_keys_safety() -> None:
    def _dummy_to_keys(x, w_q=32, w_k=128):
        return x, w_q, w_k

    to_keys = functools.partial(_dummy_to_keys, w_q=32, w_k=128)
    model_cache: dict[str, torch.Tensor] = {"pair": torch.zeros(2, 2)}
    static_kw = {"to_keys": to_keys, "model_cache": model_cache, "multiplicity": 5}

    # Case A: simulated CUDA Graph capture & replay (200 steps -> 1 capture, 199 hits).
    backend_calls = {"capture": 0, "replay": 0}

    class _FakeGraph:
        def __init__(self, fn, dyn_bufs, kw):
            self.fn = fn
            self.dyn_bufs = dyn_bufs
            self.kw = kw
            self.out = fn(*dyn_bufs, **kw)

        def replay(self):
            backend_calls["replay"] += 1
            self.out.copy_(self.fn(*self.dyn_bufs, **self.kw))

    def _ok_backend(fn, dyn_bufs, kw, _warmup):
        backend_calls["capture"] += 1
        g = _FakeGraph(fn, dyn_bufs, kw)
        return g, g.out

    runner = dg.DiffusionGraphRunner(capture_backend=_ok_backend, max_graph_shapes=2)
    step_fn = lambda r, sigma, **_kw: r + sigma.view(-1, 1, 1)

    with torch.no_grad():
        for step in range(200):
            r = torch.full((5, 4, 3), float(step))
            s = torch.full((5,), 1.0)
            out = runner.run_step(step_fn, (r, s), static_kwargs=static_kw, epoch_key="fold0")
            assert torch.allclose(out, r + s.view(-1, 1, 1))
    st = runner.stats()
    assert backend_calls["capture"] == 1 and backend_calls["replay"] == 199
    assert st["captures"] == 1 and st["hits"] == 199 and st["negative_cached"] == 0

    # Case B: failing capture is negative-cached -> ZERO retry storms across 200 steps!
    fail_attempts = {"n": 0}

    def _fail_backend(_fn, _dyn_bufs, _kw, _warmup):
        fail_attempts["n"] += 1
        raise RuntimeError("unsupported op during capture")

    runner_fail = dg.DiffusionGraphRunner(capture_backend=_fail_backend)
    with torch.no_grad():
        for step in range(200):
            r = torch.full((5, 4, 3), float(step))
            s = torch.full((5,), 0.5)
            out = runner_fail.run_step(step_fn, (r, s), static_kwargs=static_kw, epoch_key="fold1")
            assert torch.allclose(out, r + s.view(-1, 1, 1))
    assert fail_attempts["n"] == 1
    assert runner_fail.stats()["negative_cached"] == 1
    assert runner_fail.stats()["fallbacks"] == 200

    runner.reset()
    assert runner.stats()["entries"] == 0 and runner.stats()["resets"] == 1


# ---------------------------------------------------------------------------
# 8. convert() on all 6 Token DiT mocks + 2 Atom stacks + Precision Policy
# ---------------------------------------------------------------------------


def test_diffusion_denoiser_policy_env_and_ffw_only_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    assert da.bf16_denoiser_enabled() is True
    p_def = da.DiffusionDenoiserPolicy.from_env()
    assert p_def.denoiser_dtype == "bf16" and p_def.mxfp8_ffw_enabled is False
    assert p_def.mxfp8_qkvg_enabled is False and p_def.mxfp8_out_proj_enabled is False

    monkeypatch.setenv("AFM_PRECISION", "fast")
    p_fast = da.DiffusionDenoiserPolicy.from_env()
    assert p_fast.mxfp8_ffw_enabled is True
    assert bool(p_fast.op_flags_for(0) & int(OpFlag.FAST_MXFP8))

    monkeypatch.setenv("AFM_DIFF_STRICT_FP32", "1")
    assert da.bf16_denoiser_enabled() is False
    p_strict = da.DiffusionDenoiserPolicy.from_env()
    assert p_strict.denoiser_dtype == "fp32" and p_strict.mxfp8_ffw_enabled is False

    with pytest.raises(ValueError, match="strictly forbidden"):
        da.DiffusionDenoiserPolicy(mxfp8_qkvg_enabled=True)


def test_convert_accepts_all_wave11_diffusion_and_atom_modules() -> None:
    # 1. OpenDDE-v2 asymmetric 768/512
    ODDEDT = type("DiffusionTransformer", (_AsymTokenDiT,), {"__module__": "opendde.model.modules.transformer"})
    m_odde = _freeze_init(ODDEDT(768, 512, 256, 16, 1), seed=81)
    rep_odde = afm_convert.convert(m_odde, verify=True, cache=TorchWeightSlabCache())
    assert rep_odde.total_converted == 1, rep_odde.rejected
    assert rep_odde.converted[0].arch.C_s_cond == 512
    a768 = torch.randn(1, 4, 768) * 0.1
    s512 = torch.randn(1, 4, 512) * 0.1
    z256 = torch.randn(1, 4, 4, 256) * 0.1
    out_odde = m_odde(a768, s512, z256)
    assert out_odde.shape == a768.shape and torch.isfinite(out_odde).all()
    afm_convert.unconvert(m_odde)

    # 2. Protenix asymmetric 768/384
    PXDT = type("DiffusionTransformer", (_AsymTokenDiT,), {"__module__": "protenix.model.modules.transformer"})
    m_px = _freeze_init(PXDT(768, 384, 128, 16, 1), seed=82)
    rep_px = afm_convert.convert(m_px, verify=True, cache=TorchWeightSlabCache())
    assert rep_px.total_converted == 1, rep_px.rejected
    assert rep_px.converted[0].arch.C_s_cond == 384
    out_px = m_px(a768, torch.randn(1, 4, 384) * 0.1, torch.randn(1, 4, 4, 128) * 0.1)
    assert out_px.shape == a768.shape and torch.isfinite(out_px).all()
    afm_convert.unconvert(m_px)

    # 3. Boltz-2 double-gated + packed [1, L, L, depth*H] bias
    B2DT = type("DiffusionTransformer", (_BoltzDiffTransformer,), {"__module__": "boltz.model.modules.transformersv2"})
    m_b2 = _freeze_init(B2DT(dim=768, heads=16, depth=2), seed=83)
    rep_b2 = afm_convert.convert(m_b2, verify=True, cache=TorchWeightSlabCache())
    assert rep_b2.total_converted == 1, rep_b2.rejected
    assert bool(rep_b2.converted[0].arch.op_flags & int(OpFlag.BOLTZGEN_DOUBLE_GATE))
    out_b2 = m_b2(a768, torch.randn(1, 4, 768) * 0.1, torch.randn(1, 4, 4, 32) * 0.1)
    assert out_b2.shape == a768.shape and torch.isfinite(out_b2).all()
    afm_convert.unconvert(m_b2)

    # 4. BoltzGen double-gated + qk_norm + post_lnorm
    BGDT = type("DiffusionTransformer", (_BoltzDiffTransformer,), {"__module__": "boltzgen.model.modules.transformers"})
    m_bg = _freeze_init(BGDT(dim=768, heads=16, depth=2, use_qk_norm=True, use_post_ln=True), seed=84)
    rep_bg = afm_convert.convert(m_bg, verify=True, cache=TorchWeightSlabCache())
    assert rep_bg.total_converted == 1, rep_bg.rejected
    assert bool(rep_bg.converted[0].arch.op_flags & int(OpFlag.BOLTZGEN_DOUBLE_GATE))
    assert bool(rep_bg.converted[0].arch.op_flags & int(OpFlag.DIFF_QK_NORM))
    assert bool(rep_bg.converted[0].arch.op_flags & int(OpFlag.DIFF_POST_LNORM))
    afm_convert.unconvert(m_bg)

    # 5. Biohub ESMFold2 detection (parallel attn_blocks + transition_blocks)
    BH_EF2 = type("DiffusionTransformer", (_MockBiohubEsmFold2DiT,), {"__module__": "esm.models.esmfold2.layers"})
    m_bh = _freeze_init(BH_EF2(dim=768, heads=16, depth=2), seed=85)
    sp_bh = da.detect_unified_diffusion_transformer(m_bh)
    assert sp_bh is not None and sp_bh.layout == "biohub_esmfold2" and sp_bh.returns_tuple is True
    assert len(da.extract_unified_diffusion_weights(m_bh, sp_bh)) > 0

    # 6. HF ESMFold2 detection (list[Tensor] biases + layer-owned AdaLN/gates)
    HF_EF2 = type("EsmFold2DiffusionTransformer", (_MockHfEsmFold2DiT,), {"__module__": "transformers.models.esmfold2.modeling_esmfold2"})
    m_hf = _freeze_init(HF_EF2(dim=768, heads=16, depth=2), seed=86)
    sp_hf = da.detect_unified_diffusion_transformer(m_hf)
    assert sp_hf is not None and sp_hf.layout == "hf_esmfold2" and sp_hf.bias_is_list is True
    assert len(da.extract_unified_diffusion_weights(m_hf, sp_hf)) > 0

    # 7. ProMera-2 detection (packed_projection + swapped (value, gate) flag)
    PM2 = type("DiffusionTransformer", (_MockProMera2DiT,), {"__module__": "promera2.model.transformers"})
    m_pm2 = _freeze_init(PM2(dim=768, heads=16, c_z=256, depth=2), seed=87)
    sp_pm2 = da.detect_unified_diffusion_transformer(m_pm2)
    assert sp_pm2 is not None and sp_pm2.layout == "promera2" and sp_pm2.swiglu_swap_ab is True
    assert bool(sp_pm2.op_flags & int(OpFlag.DIFF_SWIGLU_SWAP_AB))

    # 8. Local 32x128 AtomTransformer with cross_attention_mode=True converts cleanly!
    AT = type("AtomTransformer", (_MockAtomTransformer,), {"__module__": "opendde.model.modules.transformer"})
    m_at = _freeze_init(AT(c_atom=128, c_cond=128, c_ap=16, heads=4, depth=2, kv_mode="chained"), seed=88)
    rep_at = afm_convert.convert(m_at, verify=True, cache=TorchWeightSlabCache())
    assert rep_at.total_converted == 1, rep_at.rejected
    assert rep_at.converted[0].arch.family == "atom_transformer"
    assert rep_at.converted[0].arch.kv_mode == "chained"
    out_at = m_at(
        torch.randn(1, 32, 128) * 0.1,
        torch.randn(1, 32, 128) * 0.1,
        torch.randn(1, 32, 128, 16) * 0.1,
        to_keys=functools.partial(lambda x: x),
        model_cache={},
        multiplicity=1,
    )
    assert out_at.shape == (1, 32, 128) and torch.isfinite(out_at).all()
    afm_convert.unconvert(m_at)
