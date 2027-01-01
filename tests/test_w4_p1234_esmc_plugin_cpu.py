# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 4 Phase 2 CPU tests for ESMC plugin Priorities 1-4.

Covers:
  1. Zero-spike host-staged packing + zero-copy slab view binding for ``spec.kind == "esmc"``
     (including 80-layer scaling, ``grad_active=True`` with frozen weights, ``state_dict()``,
     ``load_state_dict()``, ``unpatch_module()``, and rejection guards).
  2. Unwrapping ``ESMCModel`` and ``ESMCForMaskedLM`` wrappers in ``patch_module`` /
     ``unpatch_module`` (idempotency, dispatch telemetry, full unpatch restoration).
  3. ``seqlen_offset`` forwarding through ``TransformerStack`` for ``collect_all=True`` and
     ``save_for_bwd=True`` (parity vs stock PyTorch RoPE, invalid-offset decline, CUDA
     capability-bit guard, and ``afm_torch_esmc_fwd_combine`` forwarding/fallback).
  4. Frozen-weight MPS ``ESMC`` ``F+B`` routing through
     ``_mps_dispatch.esmc_stack_frozen_bwd_fwd`` (with ``seqlen_offset`` and multi-chain
     ``sequence_id``, exact ``dx`` parity, zero ``param.grad``, trainable final-norm decline,
     and ``AFM_VERIFY=1`` ``torch.no_grad()`` verification).

Offline CPU only — zero real Metal/MPS/CUDA GPU allocation or live builds.
"""
from __future__ import annotations

import io
import math
import pickle
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ops as torch_ops


_FAKE_MPS_DEV = types.SimpleNamespace(type="mps", index=0)


class _FakeMpsTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting ``device.type == 'mps'``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, requires_grad: bool | None = None) -> _FakeMpsTensor:
        out = data.as_subclass(cls)
        if requires_grad is not None:
            out.requires_grad_(requires_grad)
        return out

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FAKE_MPS_DEV

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        dev = kwargs.get("device")
        if dev is _FAKE_MPS_DEV or getattr(dev, "type", None) == "mps":
            kw = dict(kwargs)
            kw.pop("device", None)
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeMpsTensor(out)
        if args and (args[0] is _FAKE_MPS_DEV or getattr(args[0], "type", None) == "mps"):
            dt = args[1] if len(args) > 1 else kwargs.get("dtype")
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeMpsTensor(out)
        return super().to(*args, **kwargs)


def _apply_neox_rope_f32(t: torch.Tensor, rope_base: float, seqlen_offset: int = 0) -> torch.Tensor:
    seq_len = int(t.shape[2])
    head_dim = int(t.shape[3])
    half = head_dim // 2
    base_dev = t.as_subclass(torch.Tensor).device if isinstance(t, _FakeMpsTensor) else t.device
    inv_freq = torch.pow(
        torch.tensor(float(rope_base), dtype=torch.float32, device=base_dev),
        -torch.arange(0, half, dtype=torch.float32, device=base_dev) * (2.0 / float(head_dim)),
    )
    pos = torch.arange(int(seqlen_offset), int(seqlen_offset) + seq_len, dtype=torch.float32, device=base_dev)
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class _SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


class _NoBiasLN(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), (x.shape[-1],), self.weight.float(), None, self.eps).to(x.dtype)


class _FakeRotary:
    def __init__(self, base: float = 10000.0) -> None:
        self.base = float(base)


class _SyntheticAttn(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        linear_dtype: torch.dtype = torch.bfloat16,
        norm_dtype: torch.dtype = torch.float32,
        attn_ln_bias: bool = True,
        linear_bias: bool = False,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = float(rope_base)
        self.rotary = _FakeRotary(rope_base)
        self.layernorm_qkv = nn.Sequential(
            nn.LayerNorm(d_model, eps=1e-5, bias=attn_ln_bias, dtype=norm_dtype),
            nn.Linear(d_model, 3 * d_model, bias=linear_bias, dtype=linear_dtype),
        )
        self.q_ln = _NoBiasLN(d_model, eps=1e-5, dtype=norm_dtype)
        self.k_ln = _NoBiasLN(d_model, eps=1e-5, dtype=norm_dtype)
        self.out_proj = nn.Linear(d_model, d_model, bias=linear_bias, dtype=linear_dtype)

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        seqlen_offset: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        ln0 = self.layernorm_qkv[0]
        h = F.layer_norm(
            x.float(),
            (d,),
            ln0.weight.float(),
            ln0.bias.float() if ln0.bias is not None else None,
            ln0.eps,
        )
        qkv_lin = self.layernorm_qkv[1]
        qkv = F.linear(
            h,
            qkv_lin.weight.float(),
            qkv_lin.bias.float() if qkv_lin.bias is not None else None,
        )
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.q_ln(q)
        k = self.k_ln(k)
        q = q.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_neox_rope_f32(q, self.rope_base, seqlen_offset=seqlen_offset)
        k = _apply_neox_rope_f32(k, self.rope_base, seqlen_offset=seqlen_offset)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
        valid_q: torch.Tensor | None = None
        if sequence_id is not None and sequence_id.numel() > 0:
            sid = sequence_id.reshape(bsz, seq_len)
            valid_q = sid >= 0
            mask = (sid[:, :, None] == sid[:, None, :]) & valid_q[:, :, None] & valid_q[:, None, :]
            scores = scores.masked_fill(~mask[:, None, :, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        if valid_q is not None:
            attn = torch.where(valid_q[:, None, :, None], attn, torch.zeros_like(attn))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, d)
        return F.linear(
            ctx,
            self.out_proj.weight.float(),
            self.out_proj.bias.float() if self.out_proj.bias is not None else None,
        ).to(x.dtype)


class _SyntheticBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_hidden: int,
        *,
        linear_dtype: torch.dtype = torch.bfloat16,
        norm_dtype: torch.dtype = torch.float32,
        attn_ln_bias: bool = True,
        ffn_ln_bias: bool = True,
        linear_bias: bool = False,
        residue_scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.residue_scaling_factor = float(residue_scaling_factor)
        self.attn = _SyntheticAttn(
            d_model,
            n_heads,
            linear_dtype=linear_dtype,
            norm_dtype=norm_dtype,
            attn_ln_bias=attn_ln_bias,
            linear_bias=linear_bias,
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model, eps=1e-5, bias=ffn_ln_bias, dtype=norm_dtype),
            nn.Linear(d_model, 2 * ff_hidden, bias=linear_bias, dtype=linear_dtype),
            _SwiGLU(),
            nn.Linear(ff_hidden, d_model, bias=linear_bias, dtype=linear_dtype),
        )

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        seqlen_offset: int = 0,
    ) -> torch.Tensor:
        inv_rs = 1.0 / self.residue_scaling_factor
        xf = x.float()
        xf = xf + inv_rs * self.attn(xf, sequence_id=sequence_id, seqlen_offset=seqlen_offset)
        ln_f = self.ffn[0]
        h = F.layer_norm(
            xf,
            (xf.shape[-1],),
            ln_f.weight.float(),
            ln_f.bias.float() if ln_f.bias is not None else None,
            ln_f.eps,
        )
        w12 = self.ffn[1]
        h12 = F.linear(h, w12.weight.float(), w12.bias.float() if w12.bias is not None else None)
        h_act = self.ffn[2](h12)
        w3 = self.ffn[3]
        h_out = F.linear(h_act, w3.weight.float(), w3.bias.float() if w3.bias is not None else None)
        return (xf + inv_rs * h_out).to(x.dtype)


class TransformerStack(nn.Module):
    """Minimal synthetic ESMC ``TransformerStack`` matching upstream contract."""

    def __init__(
        self,
        n_layers: int = 2,
        d_model: int = 64,
        ff_hidden: int = 128,
        *,
        linear_dtype: torch.dtype = torch.bfloat16,
        norm_dtype: torch.dtype = torch.float32,
        attn_ln_bias: bool = True,
        ffn_ln_bias: bool = True,
        linear_bias: bool = False,
        residue_scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        n_heads = d_model // 64
        self.blocks = nn.ModuleList([
            _SyntheticBlock(
                d_model,
                n_heads,
                ff_hidden,
                linear_dtype=linear_dtype,
                norm_dtype=norm_dtype,
                attn_ln_bias=attn_ln_bias,
                ffn_ln_bias=ffn_ln_bias,
                linear_bias=linear_bias,
                residue_scaling_factor=residue_scaling_factor,
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model, eps=1e-5, dtype=norm_dtype)

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        layers_to_collect: Any | None = None,
        seqlen_offset: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
        _ = attention_mask
        off = 0 if seqlen_offset is None else int(seqlen_offset)
        h = x
        hiddens: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h, sequence_id=sequence_id, seqlen_offset=off)
            hiddens.append(h)
        h_unnormed = h
        nf = self.norm
        h_normed = F.layer_norm(
            h_unnormed.float(),
            (h_unnormed.shape[-1],),
            nf.weight.float(),
            nf.bias.float() if nf.bias is not None else None,
            nf.eps,
        ).to(x.dtype)
        if layers_to_collect is not None:
            keep = set(int(i) for i in layers_to_collect)
            out_h = tuple(t for idx, t in enumerate(hiddens) if idx in keep)
        elif output_hidden_states is False:
            out_h = ()
        else:
            out_h = tuple(hiddens)
        return h_normed, h_unnormed, out_h, None


class ESMCModel(nn.Module):
    def __init__(self, transformer: TransformerStack) -> None:
        super().__init__()
        self.transformer = transformer

    def forward(self, x: torch.Tensor, **kwargs: Any) -> Any:
        return self.transformer(x, **kwargs)


class ESMCForMaskedLM(nn.Module):
    def __init__(self, esmc: ESMCModel) -> None:
        super().__init__()
        self.esmc = esmc

    def forward(self, x: torch.Tensor, **kwargs: Any) -> Any:
        return self.esmc(x, **kwargs)


def _init_random_stack(
    *,
    n_layers: int = 2,
    d_model: int = 64,
    ff_hidden: int = 128,
    linear_dtype: torch.dtype = torch.bfloat16,
    norm_dtype: torch.dtype = torch.float32,
    attn_ln_bias: bool = True,
    ffn_ln_bias: bool = True,
    linear_bias: bool = False,
    seed: int = 123,
) -> TransformerStack:
    torch.manual_seed(seed)
    mod = TransformerStack(
        n_layers=n_layers,
        d_model=d_model,
        ff_hidden=ff_hidden,
        linear_dtype=linear_dtype,
        norm_dtype=norm_dtype,
        attn_ln_bias=attn_ln_bias,
        ffn_ln_bias=ffn_ln_bias,
        linear_bias=linear_bias,
        residue_scaling_factor=1.0,
    )
    with torch.no_grad():
        for p in mod.parameters():
            if p.ndim >= 2:
                p.copy_((0.08 * torch.randn(p.shape, dtype=torch.float32)).to(p.dtype))
            elif p.ndim == 1:
                p.copy_((0.9 + 0.2 * torch.rand(p.shape, dtype=torch.float32)).to(p.dtype))
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def _make_esmc_offsets(spec: esmc_plugin.EsmcStandaloneSpec) -> tuple[dict[str, int], int]:
    offs = esmc_plugin._resolve_esmc_slab_layout_offsets(
        int(spec.d_model),
        int(spec.ff_hidden),
        n_layers=int(spec.n_native_layers),
        n_heads=int(spec.n_heads),
        attn_ln_has_bias=bool(spec.attn_ln_has_bias),
        ffn_ln_has_bias=bool(spec.ffn_ln_has_bias),
        act_is_gelu=False,
        no_qk_ln=False,
        has_proj_bias=False,
        device=None,
    )
    need_bytes = int(offs["data_offset"]) + int(spec.n_native_layers) * int(offs["block_stride_bytes"])
    return offs, need_bytes


def _recording_host_pack_layer(
    offs: dict[str, int],
    captured: list[dict[str, torch.Tensor]],
) -> Any:
    def _pack_layer(ld_dev: dict[str, torch.Tensor], gpu_slab: torch.Tensor, layer_idx: int) -> None:
        captured.append({k: v.detach().clone() for k, v in ld_dev.items()})
        base = int(offs["data_offset"]) + int(layer_idx) * int(offs["block_stride_bytes"])
        for fname, tensor in ld_dev.items():
            rel = int(offs.get(fname, -1))
            assert rel >= 0
            raw = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
            gpu_slab.narrow(0, base + rel, int(raw.numel())).copy_(raw)

    return _pack_layer


# ---------------------------------------------------------------------------
# Priority 1: Zero-spike host-staged packing + zero-copy view binding
# ---------------------------------------------------------------------------


def test_p1_esmc_host_staged_pack_zero_copy_bind_lifecycle_and_fb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")

    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=7)
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None and spec.kind == "esmc"
    assert not spec.has_lora and spec.prefix_blocks == 0

    orig_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    x_ref = torch.randn(2, 5, 64, dtype=torch.float32, requires_grad=True)
    y_ref, _, _, _ = mod(x_ref, output_hidden_states=False)
    y_ref.sum().backward()
    dx_ref = x_ref.grad.detach().clone()

    offs, need_bytes = _make_esmc_offsets(spec)
    captured: list[dict[str, torch.Tensor]] = []
    # Run host-staged pack while autograd is enabled and weights are frozen.
    with torch.enable_grad():
        slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod,
            spec,
            torch.device("cpu"),
            offs=offs,
            slab_bytes=need_bytes,
            alloc_slab_fn=lambda nbytes, _dev: esmc_plugin._alloc_aligned_host_u8(nbytes),
            pack_layer_fn=_recording_host_pack_layer(offs, captured),
            allow_bf16_norms=True,
            allow_req_grad=False,
        )

    assert len(captured) == 2
    for i, blk in enumerate(mod.blocks):
        assert torch.equal(captured[i]["w_qkv"], orig_sd[f"blocks.{i}.attn.layernorm_qkv.1.weight"])
        assert torch.equal(captured[i]["w_o"], orig_sd[f"blocks.{i}.attn.out_proj.weight"])
        assert torch.equal(captured[i]["w_12"], orig_sd[f"blocks.{i}.ffn.1.weight"])
        assert torch.equal(captured[i]["w_3"], orig_sd[f"blocks.{i}.ffn.3.weight"])
        assert torch.equal(captured[i]["attn_ln_w"], orig_sd[f"blocks.{i}.attn.layernorm_qkv.0.weight"])
        assert torch.equal(captured[i]["q_ln_w"], orig_sd[f"blocks.{i}.attn.q_ln.weight"])
        assert torch.equal(captured[i]["k_ln_w"], orig_sd[f"blocks.{i}.attn.k_ln.weight"])
        assert torch.equal(captured[i]["ffn_ln_w"], orig_sd[f"blocks.{i}.ffn.0.weight"])

    slab_base = int(slab.data_ptr())
    slab_end = slab_base + int(slab.numel())
    assert slab_base % 256 == 0
    for blk in mod.blocks:
        for p in (
            blk.attn.layernorm_qkv[1].weight,
            blk.attn.out_proj.weight,
            blk.ffn[1].weight,
            blk.ffn[3].weight,
            blk.attn.layernorm_qkv[0].weight,
            blk.attn.q_ln.weight,
            blk.attn.k_ln.weight,
            blk.ffn[0].weight,
        ):
            ptr = int(p.data_ptr())
            assert slab_base <= ptr < slab_end
            assert int(p.untyped_storage().data_ptr()) == int(slab.untyped_storage().data_ptr())

    # Patch and verify F+B input-gradient parity with zero param.grad.
    res = esmc_plugin.patch_module(mod)
    assert res.active
    try:
        x_got = x_ref.detach().clone().requires_grad_(True)
        y_got, _, _, _ = mod(x_got, output_hidden_states=False)
        y_got.sum().backward()
        assert torch.allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(x_got.grad, dx_ref, atol=1e-4, rtol=1e-4)
        assert all(p.grad is None for p in mod.parameters())
        assert afm_contract.get_dispatch_stats()["dispatches"]["esmc:esmc:cpu"] >= 1

        # state_dict() must clone slab-backed tensors onto independent storages.
        sd = mod.state_dict()
        slab_storage_ptr = int(slab.untyped_storage().data_ptr())
        for k in (
            "blocks.0.attn.layernorm_qkv.1.weight",
            "blocks.0.attn.out_proj.weight",
            "blocks.0.ffn.1.weight",
            "blocks.0.ffn.3.weight",
        ):
            assert torch.equal(sd[k], orig_sd[k])
            assert int(sd[k].untyped_storage().data_ptr()) != slab_storage_ptr

        # load_state_dict() triggers pre-load rematerialization off the slab cleanly.
        mod.load_state_dict(orig_sd)
        for blk in mod.blocks:
            for p in (
                blk.attn.layernorm_qkv[1].weight,
                blk.attn.out_proj.weight,
                blk.ffn[1].weight,
                blk.ffn[3].weight,
            ):
                assert int(p.untyped_storage().data_ptr()) != slab_storage_ptr

        # Rebind via _bind_hf_esmc_slab_views, then verify unpatch_module restores independent storages.
        assert esmc_plugin._bind_hf_esmc_slab_views(mod, spec, slab)
        assert int(mod.blocks[0].attn.layernorm_qkv[1].weight.untyped_storage().data_ptr()) == slab_storage_ptr
    finally:
        ures = esmc_plugin.unpatch_module(mod)
        assert not ures.active and ures.reason == "unpatched"

    slab_storage_ptr = int(slab.untyped_storage().data_ptr())
    for k, p in mod.named_parameters():
        assert int(p.untyped_storage().data_ptr()) != slab_storage_ptr
        assert torch.equal(p, orig_sd[k])


def test_p1_esmc_host_staged_bf16_norms_and_80_layer_plan() -> None:
    # 80-layer view-plan + host-stage plan collection (ESMC-6B layer count).
    mod80 = _init_random_stack(n_layers=80, d_model=64, ff_hidden=128, seed=19)
    spec80 = esmc_plugin.detect_esmc_module(mod80)
    assert spec80 is not None and spec80.kind == "esmc" and spec80.n_native_layers == 80
    offs80, _need80 = _make_esmc_offsets(spec80)
    plan80 = esmc_plugin._collect_hf_esmc_view_plan(mod80, spec80, offs80, expected_device=torch.device("cpu"))
    assert plan80 is not None
    flat80, per_layer80 = plan80
    assert len(per_layer80) == 80
    assert len(flat80) == 80 * 10  # 4 linears + 6 norms (attn_ln w/b, q_ln w, k_ln w, ffn_ln w/b)
    stage80 = esmc_plugin._collect_hf_esmc_host_stage_plan(
        mod80, spec80, offs80, expected_device=torch.device("cpu"), allow_bf16_norms=True, allow_req_grad=False
    )
    assert stage80 is not None and len(stage80[0]) == 80 * 10

    # BF16 norms: view plan rejects, host-stage plan accepts with allow_bf16_norms=True and casts into slab.
    mod_bf = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, norm_dtype=torch.bfloat16, seed=23)
    spec_bf = esmc_plugin.detect_esmc_module(mod_bf)
    assert spec_bf is not None and spec_bf.kind == "esmc"
    offs_bf, need_bf = _make_esmc_offsets(spec_bf)
    assert esmc_plugin._collect_hf_esmc_view_plan(mod_bf, spec_bf, offs_bf) is None
    stage_bf = esmc_plugin._collect_hf_esmc_host_stage_plan(
        mod_bf, spec_bf, offs_bf, allow_bf16_norms=True, allow_req_grad=False
    )
    assert stage_bf is not None
    captured_bf: list[dict[str, torch.Tensor]] = []
    slab_bf = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod_bf,
        spec_bf,
        torch.device("cpu"),
        offs=offs_bf,
        slab_bytes=need_bf,
        alloc_slab_fn=lambda nbytes, _dev: esmc_plugin._alloc_aligned_host_u8(nbytes),
        pack_layer_fn=_recording_host_pack_layer(offs_bf, captured_bf),
        allow_bf16_norms=True,
        allow_req_grad=False,
    )
    # Linear weights rebound onto slab; BF16 norms preserved in-place as BF16.
    s_ptr = int(slab_bf.untyped_storage().data_ptr())
    assert int(mod_bf.blocks[0].attn.layernorm_qkv[1].weight.untyped_storage().data_ptr()) == s_ptr
    assert mod_bf.blocks[0].attn.layernorm_qkv[0].weight.dtype == torch.bfloat16
    assert captured_bf[0]["attn_ln_w"].dtype == torch.float32


def test_p1_esmc_view_plan_rejections() -> None:
    # Linear bias must be rejected.
    mod_bias = _init_random_stack(n_layers=2, linear_bias=True, seed=31)
    spec_bias = esmc_plugin.detect_esmc_module(mod_bias)
    if spec_bias is not None:
        offs, _ = _make_esmc_offsets(spec_bias)
        assert esmc_plugin._collect_hf_esmc_view_plan(mod_bias, spec_bias, offs) is None
        assert esmc_plugin._collect_hf_esmc_host_stage_plan(mod_bias, spec_bias, offs, allow_bf16_norms=True) is None

    # Shared storage across layers must be rejected.
    mod_shared = _init_random_stack(n_layers=2, seed=37)
    spec_shared = esmc_plugin.detect_esmc_module(mod_shared)
    assert spec_shared is not None
    offs, _ = _make_esmc_offsets(spec_shared)
    mod_shared.blocks[1].attn.out_proj.weight = mod_shared.blocks[0].attn.out_proj.weight
    assert esmc_plugin._collect_hf_esmc_view_plan(mod_shared, spec_shared, offs) is None
    assert esmc_plugin._collect_hf_esmc_host_stage_plan(mod_shared, spec_shared, offs, allow_bf16_norms=True) is None

    # Non-contiguous weight must be rejected.
    mod_nc = _init_random_stack(n_layers=2, seed=41)
    spec_nc = esmc_plugin.detect_esmc_module(mod_nc)
    assert spec_nc is not None
    offs, _ = _make_esmc_offsets(spec_nc)
    with torch.no_grad():
        w = mod_nc.blocks[0].attn.out_proj.weight
        mod_nc.blocks[0].attn.out_proj.weight = nn.Parameter(w.detach().clone().t().contiguous().t(), requires_grad=False)
    assert not mod_nc.blocks[0].attn.out_proj.weight.is_contiguous()
    assert esmc_plugin._collect_hf_esmc_view_plan(mod_nc, spec_nc, offs) is None

    # Disallowed op_flags / LoRA / prefix_blocks must be rejected.
    mod_ok = _init_random_stack(n_layers=2, seed=43)
    spec_ok = esmc_plugin.detect_esmc_module(mod_ok)
    assert spec_ok is not None
    offs, _ = _make_esmc_offsets(spec_ok)
    for bad_spec in (
        esmc_plugin.EsmcStandaloneSpec(**{**spec_ok.__dict__, "has_lora": True}),
        esmc_plugin.EsmcStandaloneSpec(**{**spec_ok.__dict__, "prefix_blocks": 1}),
        esmc_plugin.EsmcStandaloneSpec(**{**spec_ok.__dict__, "op_flags": int(torch_ops.EsmcFlag.NO_QK_LN)}),
        esmc_plugin.EsmcStandaloneSpec(**{**spec_ok.__dict__, "op_flags": int(torch_ops.EsmcFlag.PROJ_BIAS)}),
        esmc_plugin.EsmcStandaloneSpec(**{**spec_ok.__dict__, "op_flags": int(torch_ops.EsmcFlag.ACT_GELU)}),
    ):
        assert esmc_plugin._collect_hf_esmc_view_plan(mod_ok, bad_spec, offs) is None
        assert esmc_plugin._collect_hf_esmc_host_stage_plan(mod_ok, bad_spec, offs, allow_bf16_norms=True) is None


# ---------------------------------------------------------------------------
# Priority 2: Unwrap ESMCModel and ESMCForMaskedLM wrappers
# ---------------------------------------------------------------------------


def test_p2_unwrap_esmc_model_and_masked_lm_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")

    stack = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=53)
    orig_fwd = stack.forward
    esmc_model = ESMCModel(stack)
    masked_lm = ESMCForMaskedLM(esmc_model)

    # Patch via ESMCForMaskedLM -> unwraps esmc.transformer.
    r1 = esmc_plugin.patch_module(masked_lm)
    assert r1.active and r1.reason == "patched_esmc"
    assert r1.patched_symbols == ("TransformerStack.forward",)

    # Repeated patch via either wrapper returns already_patched.
    r2 = esmc_plugin.patch_module(masked_lm)
    assert r2.active and r2.reason == "already_patched"
    r3 = esmc_plugin.patch_module(esmc_model)
    assert r3.active and r3.reason == "already_patched"

    x = torch.randn(1, 6, 64, dtype=torch.float32)
    with torch.no_grad():
        y, _, _, _ = esmc_model.transformer(x, output_hidden_states=False)
    assert y.shape == (1, 6, 64)
    assert afm_contract.get_dispatch_stats()["dispatches"]["esmc:esmc:cpu"] == 1

    # Unpatch via ESMCForMaskedLM restores stack.forward cleanly.
    u1 = esmc_plugin.unpatch_module(masked_lm)
    assert not u1.active and u1.reason == "unpatched"
    assert stack.forward.__func__ is orig_fwd.__func__

    # Patch & unpatch via ESMCModel directly.
    r4 = esmc_plugin.patch_module(esmc_model)
    assert r4.active and r4.reason == "patched_esmc"
    u2 = esmc_plugin.unpatch_module(esmc_model)
    assert not u2.active and u2.reason == "unpatched"
    assert stack.forward.__func__ is orig_fwd.__func__

    # Non-matching module returns mismatch / not_patched.
    plain = nn.Linear(8, 8)
    assert not esmc_plugin.patch_module(plain).active
    assert esmc_plugin.patch_module(plain).reason == "structural_signature_mismatch"
    assert esmc_plugin.unpatch_module(plain).reason == "not_patched"


# ---------------------------------------------------------------------------
# Priority 3: seqlen_offset forwarding, validation, and CUDA capability guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seqlen_offset", [0, 17, 128])
def test_p3_seqlen_offset_forwarding_parity_collect_and_bwd(
    monkeypatch: pytest.MonkeyPatch,
    seqlen_offset: int,
) -> None:
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")

    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=61)
    x_base = torch.randn(2, 6, 64, dtype=torch.float32)

    with torch.no_grad():
        y_ref, u_ref, h_ref, _ = mod(x_base, output_hidden_states=True, seqlen_offset=seqlen_offset)
    x_ref_bwd = x_base.detach().clone().requires_grad_(True)
    y_ref_bwd, _, _, _ = mod(x_ref_bwd, output_hidden_states=False, seqlen_offset=seqlen_offset)
    y_ref_bwd.sum().backward()
    dx_ref = x_ref_bwd.grad.detach().clone()

    res = esmc_plugin.patch_module(mod)
    assert res.active
    try:
        # collect_all=True
        with torch.no_grad():
            y_got, u_got, h_got, _ = mod(x_base, output_hidden_states=True, seqlen_offset=seqlen_offset)
        assert torch.allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(u_got, u_ref, atol=1e-4, rtol=1e-4)
        assert len(h_got) == len(h_ref)
        for hg, hr in zip(h_got, h_ref):
            assert torch.allclose(hg, hr, atol=1e-4, rtol=1e-4)

        # save_for_bwd=True
        x_got_bwd = x_base.detach().clone().requires_grad_(True)
        y_got_bwd, _, _, _ = mod(x_got_bwd, output_hidden_states=False, seqlen_offset=seqlen_offset)
        y_got_bwd.sum().backward()
        assert torch.allclose(y_got_bwd, y_ref_bwd, atol=1e-4, rtol=1e-4)
        assert torch.allclose(x_got_bwd.grad, dx_ref, atol=1e-4, rtol=1e-4)
        assert all(p.grad is None for p in mod.parameters())
        stats = afm_contract.get_dispatch_stats()
        assert stats["dispatches"]["esmc:esmc:cpu"] == 2
        assert not stats["declines"]
    finally:
        esmc_plugin.unpatch_module(mod)


@pytest.mark.parametrize("bad_offset", [-1, True, False, 1.5, 0x100000000, 0xFFFFFFFC])
def test_p3_invalid_seqlen_offset_declines_to_stock(
    monkeypatch: pytest.MonkeyPatch,
    bad_offset: Any,
) -> None:
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=67)
    assert esmc_plugin.patch_module(mod).active
    try:
        x = torch.randn(1, 5, 64, dtype=torch.float32)
        with torch.no_grad():
            _ = mod(x, output_hidden_states=False, seqlen_offset=bad_offset)
        declines = afm_contract.get_dispatch_stats()["declines"]
        assert declines["esmc:esmc:invalid_seqlen_offset"] == 1
    finally:
        esmc_plugin.unpatch_module(mod)


def test_p3_cuda_rope_seqlen_offset_capability_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")

    fake_cuda_dev = types.SimpleNamespace(type="cuda", index=0)
    monkeypatch.setattr(
        torch_build,
        "get_loaded_torch_ext",
        lambda: types.SimpleNamespace(afm_torch_esmc_capabilities_v2=lambda: 1),
    )
    assert not esmc_plugin._esmc_rope_seqlen_offset_supported(fake_cuda_dev)

    monkeypatch.setattr(
        torch_build,
        "get_loaded_torch_ext",
        lambda: types.SimpleNamespace(afm_torch_esmc_capabilities_v2=lambda: (1 | (1 << 1))),
    )
    assert esmc_plugin._esmc_rope_seqlen_offset_supported(fake_cuda_dev)

    # Full wrapper path: mocked is_cuda tensor with seqlen_offset > 0 declines when bit 1<<1 missing.
    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> _FakeCudaTensor:
            return data.as_subclass(cls)

        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_cuda_dev

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            return self.as_subclass(torch.Tensor)

    monkeypatch.setattr(
        torch_build,
        "get_loaded_torch_ext",
        lambda: types.SimpleNamespace(afm_torch_esmc_capabilities_v2=lambda: 1),
    )
    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=71)
    assert esmc_plugin.patch_module(mod).active
    try:
        x_cuda = _FakeCudaTensor(torch.randn(1, 4, 64, dtype=torch.float32))
        with torch.no_grad():
            out, _, _, _ = mod(x_cuda, output_hidden_states=False, seqlen_offset=17)
        assert out.shape == (1, 4, 64)
        assert afm_contract.get_dispatch_stats()["declines"]["esmc:esmc:rope_seqlen_offset_unsupported"] == 1
    finally:
        esmc_plugin.unpatch_module(mod)


def test_p3_run_esmc_stack_op_combine_seqlen_offset_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=73)
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None
    orig_out_ptr = int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr())
    packed = esmc_plugin._get_or_pack_slab(mod, spec, torch.device("cpu"))
    assert packed is not None
    slab, _ = packed
    # CPU pack_ref_slab must NEVER be zero-copy bound onto live module parameters.
    assert int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr()) == orig_out_ptr
    assert not hasattr(mod, "_afm_esmc_slab_backing")
    x = torch.randn(1, 4, 64, dtype=torch.float32)
    cw = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)

    seen: list[int] = []

    def _comb_with_offset(*args: Any, seqlen_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(int(seqlen_offset))
        return args[0].clone(), args[0].clone()

    monkeypatch.setattr(
        torch_build,
        "get_loaded_torch_ext",
        lambda: types.SimpleNamespace(afm_torch_esmc_fwd_combine=_comb_with_offset),
    )
    esmc_plugin._run_esmc_stack_op(
        x, None, slab, spec,
        collect_all=False, save_for_bwd=False, x_out_is_fp32=True,
        combine_weights=cw, seqlen_offset=17,
    )
    assert seen == [17]

    # Older signature raising TypeError on seqlen_offset falls back to esmc_fwd with seqlen_offset=17.
    def _comb_old(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return args[0].clone(), args[0].clone()

    monkeypatch.setattr(
        torch_build,
        "get_loaded_torch_ext",
        lambda: types.SimpleNamespace(afm_torch_esmc_fwd_combine=_comb_old),
    )
    x_comb, s_comb = esmc_plugin._run_esmc_stack_op(
        x, None, slab, spec,
        collect_all=False, save_for_bwd=False, x_out_is_fp32=True,
        combine_weights=cw, seqlen_offset=17,
    )
    with torch.no_grad():
        _x_ref, u_ref, h_ref, _ = mod(x, output_hidden_states=True, seqlen_offset=17)
    s_ref = sum(float(w) * h.float() for w, h in zip(cw.tolist(), [x, *h_ref]))
    assert torch.allclose(x_comb, u_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_comb, s_ref, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Priority 4: Frozen-weight MPS ESMC F+B wiring
# ---------------------------------------------------------------------------


def test_p4_mps_esmc_frozen_bwd_routing_and_dx_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
    monkeypatch.setenv("AFM_VERIFY", "1")
    monkeypatch.setattr(esmc_plugin, "_esmc_mps_routing_active", lambda _dev: True)

    # Match the FP32 reference projections because backward replay uses the weight dtype.
    mod = _init_random_stack(
        n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, seed=79
    )
    # Multi-chain sequence_id with two chains (0, 0, 0, 1, 1, 1).
    seq_id = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64)
    x_cpu = torch.randn(1, 6, 64, dtype=torch.float32)

    # Stock PyTorch reference forward + dx.
    x_ref = x_cpu.detach().clone().requires_grad_(True)
    y_ref, _, _, _ = mod(x_ref, sequence_id=seq_id, output_hidden_states=False, seqlen_offset=17)
    y_ref.sum().backward()
    dx_ref = x_ref.grad.detach().clone()

    bwd_calls: list[dict[str, Any]] = []
    real_frozen_bwd = mps_dispatch.esmc_stack_frozen_bwd_fwd

    def _spy_frozen_bwd_unwrap(x_in: Any, layers: list[dict[str, Any]], **kw: Any) -> Any:
        bwd_calls.append({"n_layers": len(layers), **kw})

        class _CpuBridge(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, x_arg: torch.Tensor) -> torch.Tensor:
                x_leaf = x_arg.as_subclass(torch.Tensor).detach().requires_grad_(True)
                with torch.enable_grad():
                    y_cpu = real_frozen_bwd(x_leaf, layers, **kw)
                assert y_cpu is not None
                ctx.x_leaf = x_leaf
                ctx.y_cpu = y_cpu
                return _FakeMpsTensor(y_cpu.detach())

            @staticmethod
            def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
                g_cpu = grad_out.as_subclass(torch.Tensor) if isinstance(grad_out, _FakeMpsTensor) else grad_out
                ctx.y_cpu.backward(g_cpu)
                assert ctx.x_leaf.grad is not None
                return _FakeMpsTensor(ctx.x_leaf.grad.detach())

        return _CpuBridge.apply(x_in)

    monkeypatch.setattr(mps_dispatch, "esmc_stack_frozen_bwd_fwd", _spy_frozen_bwd_unwrap)

    assert esmc_plugin.patch_module(mod).active
    try:
        x_mps = _FakeMpsTensor(x_cpu.detach().clone(), requires_grad=True)
        y_got, _, _, _ = mod(x_mps, sequence_id=seq_id, output_hidden_states=False, seqlen_offset=17)
        assert len(bwd_calls) == 1
        assert bwd_calls[0]["seqlen_offset"] == 17
        assert bwd_calls[0]["seq_id_i32"] is not None
        assert bwd_calls[0]["seq_id_i32"].dtype == torch.int32

        y_got.sum().backward()
        assert torch.allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(x_mps.grad, dx_ref, atol=1e-4, rtol=1e-4)
        assert all(p.grad is None for p in mod.parameters())

        stats = afm_contract.get_dispatch_stats()
        assert stats["dispatches"]["esmc:esmc:mps"] == 1
        assert not stats["declines"]
    finally:
        esmc_plugin.unpatch_module(mod)


def test_p4_mps_esmc_trainable_final_norm_and_collect_all_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
    monkeypatch.setattr(esmc_plugin, "_esmc_mps_routing_active", lambda _dev: True)

    bwd_calls: list[int] = []
    monkeypatch.setattr(
        mps_dispatch,
        "esmc_stack_frozen_bwd_fwd",
        lambda *_a, **_kw: bwd_calls.append(1) or None,
    )

    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=83)
    assert esmc_plugin.patch_module(mod).active
    try:
        # collect_all=True under autograd falls back to stock PyTorch.
        x_mps = _FakeMpsTensor(torch.randn(1, 4, 64, dtype=torch.float32), requires_grad=True)
        y_all, _, h_all, _ = mod(x_mps, output_hidden_states=True)
        assert len(h_all) == 2 and y_all.shape == (1, 4, 64)
        assert len(bwd_calls) == 0

        # Trainable final norm declines cleanly with mps_trainable_final_norm.
        mod.norm.weight.requires_grad_(True)
        x_mps2 = _FakeMpsTensor(torch.randn(1, 4, 64, dtype=torch.float32), requires_grad=True)
        y2, _, _, _ = mod(x_mps2, output_hidden_states=False)
        assert y2.shape == (1, 4, 64)
        assert len(bwd_calls) == 0
        assert afm_contract.get_dispatch_stats()["declines"]["esmc:esmc:mps_trainable_final_norm"] == 1
    finally:
        esmc_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# Wave 4.5 surgical fixup regressions (P0 #1, #2, #4; P1 #3, #5, #6, #8, #9)
# ---------------------------------------------------------------------------


def test_w45_p0_4_biasless_ln_native_layout_offsets_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native afm_torch_esmc_slab_layout returning 0 for absent biases must normalize to -1."""
    mod = _init_random_stack(
        n_layers=2,
        d_model=64,
        ff_hidden=128,
        attn_ln_bias=False,
        ffn_ln_bias=False,
        seed=101,
    )
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None and spec.kind == "esmc"
    assert not spec.attn_ln_has_bias and not spec.ffn_ln_has_bias

    # Simulate native C++ returning 0 (instead of -1) for absent attn_ln_b / ffn_ln_b.
    base_offs = esmc_plugin._resolve_esmc_slab_layout_offsets(
        int(spec.d_model),
        int(spec.ff_hidden),
        n_layers=int(spec.n_native_layers),
        n_heads=int(spec.n_heads),
        attn_ln_has_bias=False,
        ffn_ln_has_bias=False,
        device=None,
    )
    assert base_offs["attn_ln_b"] == -1
    assert base_offs["ffn_ln_b"] == -1

    fake_ext = types.SimpleNamespace(
        afm_torch_esmc_slab_layout=lambda _cfg: (
            int(base_offs["data_offset"]),
            int(base_offs["block_stride_bytes"]),
            [
                int(base_offs["attn_ln_w"]),
                0,  # native returns 0 for absent attn_ln_b
                int(base_offs["w_qkv"]),
                int(base_offs["q_ln_w"]),
                int(base_offs["k_ln_w"]),
                int(base_offs["w_o"]),
                int(base_offs["ffn_ln_w"]),
                0,  # native returns 0 for absent ffn_ln_b
                int(base_offs["w_12"]),
                int(base_offs["w_3"]),
            ],
        ),
    )
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: fake_ext)

    offs = esmc_plugin._resolve_esmc_slab_layout_offsets(
        int(spec.d_model),
        int(spec.ff_hidden),
        n_layers=int(spec.n_native_layers),
        n_heads=int(spec.n_heads),
        attn_ln_has_bias=False,
        ffn_ln_has_bias=False,
        device=torch.device("cpu"),
    )
    assert offs["attn_ln_b"] == -1
    assert offs["ffn_ln_b"] == -1

    # Host-staged plan and zero-copy view plan must both accept the biasless ESMC stack.
    view_plan = esmc_plugin._collect_hf_esmc_view_plan(mod, spec, offs, expected_device=torch.device("cpu"))
    assert view_plan is not None and len(view_plan[0]) == 2 * 8  # 4 linears + 4 biasless norms
    stage_plan = esmc_plugin._collect_hf_esmc_host_stage_plan(
        mod, spec, offs, expected_device=torch.device("cpu"), allow_bf16_norms=True
    )
    assert stage_plan is not None and len(stage_plan[0]) == 2 * 8

    captured: list[dict[str, torch.Tensor]] = []
    need_bytes = int(offs["data_offset"]) + int(spec.n_native_layers) * int(offs["block_stride_bytes"])
    slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod,
        spec,
        torch.device("cpu"),
        offs=offs,
        slab_bytes=need_bytes,
        alloc_slab_fn=lambda nbytes, _dev: esmc_plugin._alloc_aligned_host_u8(nbytes),
        pack_layer_fn=_recording_host_pack_layer(offs, captured),
        allow_bf16_norms=True,
        allow_req_grad=False,
    )
    assert len(captured) == 2
    assert "attn_ln_b" not in captured[0] and "ffn_ln_b" not in captured[0]
    assert int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr()) == int(
        slab.untyped_storage().data_ptr()
    )


def test_w45_p0_1_ref_slab_on_cuda_never_bound_to_live_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU-only bridge or pack_ref_slab bytes returned on CUDA must never rebind live params."""
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=103)
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None
    orig_w = mod.blocks[0].attn.out_proj.weight.detach().clone()
    orig_ptr = int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr())

    fake_cuda_dev = types.SimpleNamespace(type="cuda", index=0)
    # Build an aligned ref slab carrying pack_ref_slab magic b"AFMPFS01".
    offs, need_bytes = _make_esmc_offsets(spec)
    ref_buf = esmc_plugin._alloc_aligned_host_u8(need_bytes)
    magic = torch_ops._REF_SLAB_MAGIC
    ref_buf.narrow(0, 0, len(magic)).copy_(torch.tensor(list(magic), dtype=torch.uint8))

    class _FakeCudaU8(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> _FakeCudaU8:
            return data.as_subclass(cls)

        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_cuda_dev

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            return self.as_subclass(torch.Tensor)

    ref_cuda_slab = _FakeCudaU8(ref_buf)

    # Case A: CPU-only bridge (afm_torch_has_cuda() == 0).
    monkeypatch.setattr(
        torch_build,
        "get_loaded_torch_ext",
        lambda: types.SimpleNamespace(afm_torch_has_cuda=lambda: 0),
    )
    monkeypatch.setattr(torch_ops, "pack_esmc_slab", lambda *_a, **_kw: ref_cuda_slab)
    assert not esmc_plugin._bind_hf_esmc_slab_views(mod, spec, ref_cuda_slab)
    assert int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr()) == orig_ptr
    assert torch.equal(mod.blocks[0].attn.out_proj.weight, orig_w)

    bind_calls: list[int] = []
    real_bind = esmc_plugin._bind_hf_esmc_slab_views
    monkeypatch.setattr(
        esmc_plugin,
        "_bind_hf_esmc_slab_views",
        lambda *a, **kw: bind_calls.append(1) or real_bind(*a, **kw),
    )
    monkeypatch.setattr(esmc_plugin, "_native_build_cache_key", lambda _d: ("fake_cuda", 0))
    monkeypatch.setattr(torch_build, "detect_cuda_arch_id", lambda _d: 90)
    monkeypatch.setattr(esmc_plugin, "_extract_native_layers", lambda *_a, **_kw: ([{}], (1, 1), False, False))

    packed_a, reason_a = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, fake_cuda_dev)
    assert packed_a is not None and reason_a == "ok"
    assert bind_calls == []
    assert int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr()) == orig_ptr

    # Case B: Even if afm_torch_has_cuda() == 1, magic-tagged ref slab is rejected.
    monkeypatch.setattr(
        torch_build,
        "get_loaded_torch_ext",
        lambda: types.SimpleNamespace(afm_torch_has_cuda=lambda: 1),
    )
    esmc_plugin._SLAB_CACHE.pop(mod, None)
    assert not real_bind(mod, spec, ref_cuda_slab)
    packed_b, reason_b = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, fake_cuda_dev)
    assert packed_b is not None and reason_b == "ok"
    assert bind_calls == []
    assert int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr()) == orig_ptr
    assert torch.equal(mod.blocks[0].attn.out_proj.weight, orig_w)


def test_w45_p0_2_oom_during_unpatch_preserves_recovery_state_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-restore OOM in unpatch_module / _restore_esmc_staged_params keeps backup & patch intact."""
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=107)
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None
    orig_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    offs, need_bytes = _make_esmc_offsets(spec)
    captured: list[dict[str, torch.Tensor]] = []
    slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod,
        spec,
        torch.device("cpu"),
        offs=offs,
        slab_bytes=need_bytes,
        alloc_slab_fn=lambda nbytes, _dev: esmc_plugin._alloc_aligned_host_u8(nbytes),
        pack_layer_fn=_recording_host_pack_layer(offs, captured),
        allow_bf16_norms=True,
        allow_req_grad=False,
    )
    esmc_plugin._stage_esmc_module_for_residency(
        mod, spec, torch.device("cpu"), slab=slab, offs=offs, w8_enabled=False
    )
    assert esmc_plugin.patch_module(mod).active
    esmc_plugin._park_esmc_staged_slab(mod)

    real_clone = torch.Tensor.clone
    calls = {"n": 0}

    def _oom_on_third_clone(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("CUDA out of memory (injected)")
        return real_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", _oom_on_third_clone)
    with pytest.raises(RuntimeError, match="out of memory"):
        esmc_plugin.unpatch_module(mod)

    # Recovery state, patch forward, and staged hooks must ALL still be intact.
    assert mod in esmc_plugin._STAGED_RESIDENCY
    assert mod in esmc_plugin._ORIGINAL_INST_FORWARDS
    assert mod in esmc_plugin._STAGED_PRE_LOAD_HOOKS
    assert mod in esmc_plugin._STAGED_STATE_DICT_HOOKS
    assert mod.blocks[0].attn.out_proj.weight.numel() == 0

    # Retry succeeds cleanly and restores every parameter and unpatches forward/hooks.
    monkeypatch.setattr(torch.Tensor, "clone", real_clone)
    ures = esmc_plugin.unpatch_module(mod)
    assert not ures.active and ures.reason == "unpatched"
    assert mod not in esmc_plugin._STAGED_RESIDENCY
    assert mod not in esmc_plugin._ORIGINAL_INST_FORWARDS
    assert mod not in esmc_plugin._STAGED_PRE_LOAD_HOOKS
    assert mod not in esmc_plugin._STAGED_STATE_DICT_HOOKS
    for k, p in mod.named_parameters():
        assert torch.equal(p, orig_sd[k])


def test_w45_p1_3_and_5_bf16_norm_staged_reload_zero_copy_and_torch_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BF16 norms keep projections zero-copy staged; reloaded stacks support torch.save(state_dict())."""
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    for norm_dt in (torch.bfloat16, torch.float32):
        mod = _init_random_stack(
            n_layers=2, d_model=64, ff_hidden=128, norm_dtype=norm_dt, seed=109
        )
        spec = esmc_plugin.detect_esmc_module(mod)
        assert spec is not None
        orig_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
        offs, need_bytes = _make_esmc_offsets(spec)
        captured: list[dict[str, torch.Tensor]] = []
        slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod,
            spec,
            torch.device("cpu"),
            offs=offs,
            slab_bytes=need_bytes,
            alloc_slab_fn=lambda nbytes, _dev: esmc_plugin._alloc_aligned_host_u8(nbytes),
            pack_layer_fn=_recording_host_pack_layer(offs, captured),
            allow_bf16_norms=True,
            allow_req_grad=False,
        )
        state = esmc_plugin._stage_esmc_module_for_residency(
            mod, spec, torch.device("cpu"), slab=slab, offs=offs, w8_enabled=False
        )
        rec_by_name = {rec[0]: rec for rec in state.param_records}
        # All 4 giant BF16 linear projections must have slab offsets and NO duplicate host_orig!
        for i in range(2):
            for suffix in (
                "attn.layernorm_qkv.1.weight",
                "attn.out_proj.weight",
                "ffn.1.weight",
                "ffn.3.weight",
            ):
                _nm, _pr, _dt, _sh, _st, _rg, bf16_off, host_orig = rec_by_name[f"blocks.{i}.{suffix}"]
                assert bf16_off is not None
                assert host_orig is None
        if norm_dt == torch.bfloat16:
            _nm, _pr, _dt, _sh, _st, _rg, bf16_off, host_orig = rec_by_name["blocks.0.attn.layernorm_qkv.0.weight"]
            assert bf16_off is None and host_orig is not None and host_orig.dtype == torch.bfloat16

        # Park and reload, then verify zero-copy projection views + torch.save(state_dict()).
        assert esmc_plugin._park_esmc_staged_slab(mod) == int(slab.numel())
        reloaded = esmc_plugin._reload_esmc_staged_slab(mod)
        assert reloaded is not None
        r_ptr = int(reloaded.untyped_storage().data_ptr())
        assert int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr()) == r_ptr
        assert mod in esmc_plugin._SLAB_STATE_DICT_HOOKS
        assert hasattr(mod, "_afm_esmc_slab_backing")

        buf = io.BytesIO()
        torch.save(mod.state_dict(), buf)
        buf.seek(0)
        loaded_sd = torch.load(buf, weights_only=True)
        for k, v in orig_sd.items():
            assert torch.equal(loaded_sd[k], v)

        esmc_plugin._restore_esmc_staged_params(mod)
        esmc_plugin._rematerialize_esmfold2_slab_backing(mod)
        for hook_map in (
            esmc_plugin._SLAB_PRE_LOAD_HOOKS,
            esmc_plugin._SLAB_STATE_DICT_HOOKS,
        ):
            h = hook_map.pop(mod, None)
            if h is not None:
                h.remove()


def test_w45_p1_6_unpatch_removes_slab_state_dict_hook_and_restores_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """unpatch_module must remove both _SLAB_PRE_LOAD_HOOKS and _SLAB_STATE_DICT_HOOKS so pickle works."""
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    stack = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=113)
    spec = esmc_plugin.detect_esmc_module(stack)
    assert spec is not None
    offs, need_bytes = _make_esmc_offsets(spec)
    captured: list[dict[str, torch.Tensor]] = []
    esmc_plugin._pack_hf_esmc_host_staged_slab(
        stack,
        spec,
        torch.device("cpu"),
        offs=offs,
        slab_bytes=need_bytes,
        alloc_slab_fn=lambda nbytes, _dev: esmc_plugin._alloc_aligned_host_u8(nbytes),
        pack_layer_fn=_recording_host_pack_layer(offs, captured),
        allow_bf16_norms=True,
        allow_req_grad=False,
    )
    wrapper = ESMCForMaskedLM(ESMCModel(stack))
    assert esmc_plugin.patch_module(wrapper).active
    assert stack in esmc_plugin._SLAB_STATE_DICT_HOOKS
    assert stack in esmc_plugin._SLAB_PRE_LOAD_HOOKS

    ures = esmc_plugin.unpatch_module(wrapper)
    assert not ures.active and ures.reason == "unpatched"
    assert stack not in esmc_plugin._SLAB_STATE_DICT_HOOKS
    assert stack not in esmc_plugin._SLAB_PRE_LOAD_HOOKS
    assert len(stack._state_dict_hooks) == 0
    assert len(stack._load_state_dict_pre_hooks) == 0

    blob = pickle.dumps(wrapper)
    restored = pickle.loads(blob)
    assert isinstance(restored, ESMCForMaskedLM)


def test_w45_p1_8_esm3_partial_declines_seqlen_offset_and_fp32_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """esm3_partial must decline seqlen_offset cleanly; esmc caps seqlen_offset at 1<<23."""
    afm_contract.reset_dispatch_stats()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")

    class _PrefixBlock(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.geom_attn = nn.Linear(d_model, d_model, bias=False)

        def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, **_kw: Any) -> torch.Tensor:
            if "seqlen_offset" in _kw:
                raise TypeError("unexpected seqlen_offset")
            return x

    class _PartialStack(TransformerStack):
        def __init__(self) -> None:
            super().__init__(n_layers=2, d_model=64, ff_hidden=128)
            self.blocks = nn.ModuleList([_PrefixBlock(64), *list(self.blocks)])

        def forward(  # type: ignore[override]
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool | None = None,
            layers_to_collect: Any | None = None,
            seqlen_offset: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
            # Stock fallback returns sentinel tagged output proving prefix block 0 didn't crash.
            _ = (sequence_id, attention_mask, output_hidden_states, layers_to_collect, seqlen_offset)
            return x + 1.0, x + 1.0, (), None

    p_mod = _PartialStack()
    p_mod.eval()
    for p in p_mod.parameters():
        p.requires_grad_(False)
    spec = esmc_plugin.detect_esmc_module(p_mod)
    assert spec is not None and spec.kind == "esm3_partial"
    assert esmc_plugin.patch_module(p_mod).active
    try:
        x = torch.zeros(1, 4, 64, dtype=torch.float32)
        with torch.no_grad():
            y, _, _, _ = p_mod(x, seqlen_offset=5)
        assert torch.allclose(y, x + 1.0)
        assert afm_contract.get_dispatch_stats()["declines"]["esmc:esm3_partial:contract_mismatch"] == 1
    finally:
        esmc_plugin.unpatch_module(p_mod)

    # Exact-FP32 bound (1 << 23 = 8388608) enforced on _ESMC_CONTRACT.
    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=127)
    assert esmc_plugin.patch_module(mod).active
    try:
        x = torch.randn(1, 4, 64, dtype=torch.float32)
        for bad_off in ((1 << 23) + 1, (1 << 23) - 2):
            with torch.no_grad():
                _ = mod(x, output_hidden_states=False, seqlen_offset=bad_off)
        assert afm_contract.get_dispatch_stats()["declines"]["esmc:esmc:invalid_seqlen_offset"] == 2
    finally:
        esmc_plugin.unpatch_module(mod)


def test_w45_p1_9_mps_verify_mismatch_preserves_autograd_first_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MPS AFM_VERIFY=1 mismatch must return grad-connected stock output on first and cached calls."""
    afm_contract.reset_dispatch_stats()
    afm_contract.reset_verify_cache()
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
    monkeypatch.setenv("AFM_VERIFY", "1")
    monkeypatch.setattr(esmc_plugin, "_esmc_mps_routing_active", lambda _dev: True)

    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=131)
    x_cpu = torch.randn(1, 5, 64, dtype=torch.float32)

    x_ref = x_cpu.detach().clone().requires_grad_(True)
    y_ref, _, _, _ = mod(x_ref, output_hidden_states=False)
    y_ref.sum().backward()
    dx_ref = x_ref.grad.detach().clone()

    mps_calls = {"n": 0}

    def _mismatch_frozen_bwd(x_in: Any, _layers: list[dict[str, Any]], **_kw: Any) -> Any:
        mps_calls["n"] += 1
        # Wrong shape forces deterministic verify_mismatch failure!
        return _FakeMpsTensor(torch.zeros(1, 1, 64, dtype=torch.float32))

    monkeypatch.setattr(mps_dispatch, "esmc_stack_frozen_bwd_fwd", _mismatch_frozen_bwd)

    assert esmc_plugin.patch_module(mod).active
    try:
        # Call 1: first mismatch -> re-executes stock forward with autograd enabled.
        x1 = _FakeMpsTensor(x_cpu.detach().clone(), requires_grad=True)
        y1, _, _, _ = mod(x1, output_hidden_states=False)
        assert y1.requires_grad
        y1.sum().backward()
        assert x1.grad is not None
        assert torch.allclose(y1, y_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x1.grad, dx_ref, atol=1e-5, rtol=1e-5)
        assert mps_calls["n"] == 1
        assert afm_contract.is_verify_declined("esmc", "esmc", mod)

        # Call 2: cached decline -> skips MPS and returns grad-connected stock output.
        x2 = _FakeMpsTensor(x_cpu.detach().clone(), requires_grad=True)
        y2, _, _, _ = mod(x2, output_hidden_states=False)
        assert y2.requires_grad
        y2.sum().backward()
        assert x2.grad is not None
        assert torch.allclose(y2, y_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x2.grad, dx_ref, atol=1e-5, rtol=1e-5)
        assert mps_calls["n"] == 1
        assert afm_contract.get_dispatch_stats()["declines"]["esmc:esmc:verify_mismatch_cached"] == 1
    finally:
        afm_contract.reset_verify_cache()
        esmc_plugin.unpatch_module(mod)


def test_w45_r3_staged_to_grad_reuses_reloaded_slab_without_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transitioning from parked staged inference to frozen grad_active=True must reuse the reloaded slab."""
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    monkeypatch.setenv("AFM_ESMC_RESIDENCY", "staged")

    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=137)
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None
    offs, need_bytes = _make_esmc_offsets(spec)
    captured: list[dict[str, torch.Tensor]] = []
    dev = torch.device("cpu")

    slab0 = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod,
        spec,
        dev,
        offs=offs,
        slab_bytes=need_bytes,
        alloc_slab_fn=lambda nbytes, _d: esmc_plugin._alloc_aligned_host_u8(nbytes),
        pack_layer_fn=_recording_host_pack_layer(offs, captured),
        allow_bf16_norms=True,
        allow_req_grad=False,
    )
    esmc_plugin._stage_esmc_module_for_residency(
        mod, spec, dev, slab=slab0, offs=offs, w8_enabled=False
    )
    assert esmc_plugin._park_esmc_staged_slab(mod) == int(slab0.numel())

    # Fail loudly if _get_or_pack_slab_with_reason attempts a second pack!
    def _no_repack(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("duplicate slab pack triggered on staged -> grad transition")

    from ariax_formers.torch import ops as afm_ops

    monkeypatch.setattr(esmc_plugin, "_pack_hf_esmc_host_staged_slab", _no_repack)
    monkeypatch.setattr(afm_ops, "pack_esmc_slab", _no_repack)

    try:
        with torch.enable_grad():
            res, reason = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, dev)
        assert reason == "ok" and res is not None
        slab_grad, any_rg = res
        assert any_rg is False
        st = esmc_plugin._STAGED_RESIDENCY[mod]
        assert st.parked is False
        assert slab_grad is st.device_slab
        assert int(mod.blocks[0].attn.out_proj.weight.untyped_storage().data_ptr()) == int(
            slab_grad.untyped_storage().data_ptr()
        )
        # Subsequent grad_active=True call hits _SLAB_CACHE / staged state and returns the exact same slab.
        with torch.enable_grad():
            res2, reason2 = esmc_plugin._get_or_pack_slab_with_reason(mod, spec, dev)
        assert reason2 == "ok" and res2 is not None and res2[0] is slab_grad
    finally:
        esmc_plugin._restore_esmc_staged_params(mod)
        esmc_plugin._rematerialize_esmfold2_slab_backing(mod)
        with esmc_plugin._STATE_LOCK:
            esmc_plugin._SLAB_CACHE.pop(mod, None)
        for hook_map in (
            esmc_plugin._SLAB_PRE_LOAD_HOOKS,
            esmc_plugin._SLAB_STATE_DICT_HOOKS,
        ):
            h = hook_map.pop(mod, None)
            if h is not None:
                h.remove()


def test_w45_r3_plugin_unpatch_oom_preserves_auto_patched_instance_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EsmcPlugin.unpatch() must retain auto-patched instances when unpatch_module raises OOM."""
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    mod = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, seed=139)
    orig_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None
    offs, need_bytes = _make_esmc_offsets(spec)
    captured: list[dict[str, torch.Tensor]] = []
    slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod,
        spec,
        torch.device("cpu"),
        offs=offs,
        slab_bytes=need_bytes,
        alloc_slab_fn=lambda nbytes, _d: esmc_plugin._alloc_aligned_host_u8(nbytes),
        pack_layer_fn=_recording_host_pack_layer(offs, captured),
        allow_bf16_norms=True,
        allow_req_grad=False,
    )
    esmc_plugin._stage_esmc_module_for_residency(
        mod, spec, torch.device("cpu"), slab=slab, offs=offs, w8_enabled=False
    )
    assert esmc_plugin.patch_module(mod).active
    with esmc_plugin._STATE_LOCK:
        esmc_plugin._AUTO_PATCHED_INSTANCES.add(mod)
    esmc_plugin._park_esmc_staged_slab(mod)

    real_clone = torch.Tensor.clone
    calls = {"n": 0}

    def _oom_on_second_clone(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("CUDA out of memory (injected)")
        return real_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", _oom_on_second_clone)
    try:
        with pytest.raises(RuntimeError, match="out of memory"):
            esmc_plugin.unpatch_esmc()

        # Instance must remain tracked so retry actually restores and unpatches it!
        assert mod in esmc_plugin._AUTO_PATCHED_INSTANCES
        assert mod in esmc_plugin._STAGED_RESIDENCY
        assert mod in esmc_plugin._ORIGINAL_INST_FORWARDS
        assert mod.blocks[0].attn.out_proj.weight.numel() == 0

        monkeypatch.setattr(torch.Tensor, "clone", real_clone)
        res = esmc_plugin.unpatch_esmc()
        assert not res.active and res.reason == "unpatched"
        assert mod not in esmc_plugin._AUTO_PATCHED_INSTANCES
        assert mod not in esmc_plugin._STAGED_RESIDENCY
        assert mod not in esmc_plugin._ORIGINAL_INST_FORWARDS
        for k, p in mod.named_parameters():
            assert torch.equal(p, orig_sd[k])
    finally:
        monkeypatch.setattr(torch.Tensor, "clone", real_clone)
        with esmc_plugin._STATE_LOCK:
            esmc_plugin._AUTO_PATCHED_INSTANCES.discard(mod)
        if mod in esmc_plugin._ORIGINAL_INST_FORWARDS:
            esmc_plugin.unpatch_module(mod)


def test_w45_wrapper_exposes_seqlen_offset_signature_and_forwards_to_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patching an upstream-faithful ESMCModel (no seqlen_offset param) exposes seqlen_offset and forwards it natively."""
    import inspect

    afm_contract.reset_dispatch_stats()
    recorded_offsets: list[int] = []
    real_run_stack_op = esmc_plugin._run_esmc_stack_op

    def _spy_run_stack_op(*args: Any, **kwargs: Any) -> Any:
        recorded_offsets.append(int(kwargs.get("seqlen_offset", 0)))
        return real_run_stack_op(*args, **kwargs)

    monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", _spy_run_stack_op)

    class _NoOffsetStack(TransformerStack):
        # Upstream EvolutionaryScale/transformers TransformerStack.forward has NO seqlen_offset parameter.
        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            affine: Any = None,
            affine_mask: Any = None,
            chain_id: Any = None,
            output_hidden_states: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
            return super().forward(
                x,
                sequence_id=sequence_id,
                affine=affine,
                affine_mask=affine_mask,
                chain_id=chain_id,
                output_hidden_states=output_hidden_states,
                seqlen_offset=0,
            )

    class _UpstreamESMCModel(nn.Module):
        __module__ = "transformers.models.esmc.modeling_esmc"

        def __init__(self, stack: nn.Module) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 64)
            self.transformer = stack

        def forward(
            self,
            input_ids: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            output_hidden_states: bool = False,
        ) -> Any:
            x = self.embed(input_ids).to(torch.float32)
            out, _un, hs, _ = self.transformer(
                x, sequence_id=sequence_id, output_hidden_states=output_hidden_states
            )
            return types.SimpleNamespace(last_hidden_state=out, hidden_states=hs)

    torch.manual_seed(149)
    raw_stack = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, seed=149)
    stack = _NoOffsetStack(
        n_layers=2,
        d_model=64,
        ff_hidden=128,
        linear_dtype=torch.float32,
        norm_dtype=torch.float32,
    )
    stack.load_state_dict(raw_stack.state_dict())
    stack.eval()
    for p in stack.parameters():
        p.requires_grad_(False)
    esmc_model = _UpstreamESMCModel(stack).eval()
    for p in esmc_model.parameters():
        p.requires_grad_(False)

    assert "seqlen_offset" not in inspect.signature(esmc_model.forward).parameters
    assert "seqlen_offset" not in inspect.signature(stack.forward).parameters

    ids = torch.randint(0, 32, (1, 10))
    sid = torch.zeros(1, 10, dtype=torch.int32)
    with torch.no_grad():
        x_emb = esmc_model.embed(ids).to(torch.float32)
        y_ref_17, _, hs_ref_17, _ = raw_stack(x_emb, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)

    res = esmc_plugin.patch_module(esmc_model)
    assert res.active
    try:
        assert "seqlen_offset" in inspect.signature(esmc_model.forward).parameters
        assert "seqlen_offset" in inspect.signature(stack.forward).parameters
        with torch.inference_mode():
            out_17 = esmc_model(ids, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)
        assert recorded_offsets == [17]
        assert torch.allclose(out_17.last_hidden_state, y_ref_17, atol=1e-4, rtol=1e-4)
        assert len(out_17.hidden_states) == len(hs_ref_17)
        assert torch.allclose(out_17.hidden_states[-1], hs_ref_17[-1], atol=1e-4, rtol=1e-4)
        stats = afm_contract.get_dispatch_stats()
        assert stats["dispatches"].get("esmc:esmc:cpu", 0) == 1
        assert stats["total_declines"] == 0
    finally:
        ures = esmc_plugin.unpatch_module(esmc_model)
        assert not ures.active and ures.reason == "unpatched"
        assert "seqlen_offset" not in inspect.signature(esmc_model.forward).parameters
        assert "seqlen_offset" not in inspect.signature(stack.forward).parameters


def test_w45_fused_layernorm_linear_and_mlp_zero_copy_host_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EvolutionaryScale/transformers _PyTorchLayerNormLinear/_PyTorchLayerNormMLP ESMC-6B blocks bind zero-copy."""
    monkeypatch.setenv("AFM_ZERO_COPY_SLAB_VIEWS", "1")
    d, ff = 64, 128

    class _FusedLNLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.bfloat16), requires_grad=False)
            self.layer_norm_bias = nn.Parameter(torch.zeros(d, dtype=torch.bfloat16), requires_grad=False)
            self.weight = nn.Parameter(torch.randn(3 * d, d, dtype=torch.bfloat16) * 0.02, requires_grad=False)
            self.bias = None

    class _FusedLNMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.bfloat16), requires_grad=False)
            self.layer_norm_bias = nn.Parameter(torch.zeros(d, dtype=torch.bfloat16), requires_grad=False)
            self.fc1_weight = nn.Parameter(torch.randn(2 * ff, d, dtype=torch.bfloat16) * 0.02, requires_grad=False)
            self.fc2_weight = nn.Parameter(torch.randn(d, ff, dtype=torch.bfloat16) * 0.02, requires_grad=False)
            self.fc1_bias = None
            self.fc2_bias = None

    class _FusedAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layernorm_qkv = _FusedLNLinear()
            self.q_ln = nn.LayerNorm(d, bias=False, dtype=torch.bfloat16)
            self.k_ln = nn.LayerNorm(d, bias=False, dtype=torch.bfloat16)
            self.out_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            self.rotary = _FakeRotary(10000.0)
            self.d_model = d
            self.n_heads = 1

    class _FusedBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_plain_attn = True
            self.attn = _FusedAttn()
            self.ffn = _FusedLNMLP()
            self.scaling_factor = 1.0

    class _FusedStack(nn.Module):
        __module__ = "transformers.models.esmc.modeling_esmc"

        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_FusedBlock(), _FusedBlock()])
            self.norm = nn.LayerNorm(d, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, output_hidden_states: bool = False):
            return x, x, (), None

    mod = _FusedStack().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    orig_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None and spec.kind == "esmc"
    assert esmc_plugin._is_zero_copy_esmc_spec(spec)
    offs, need_bytes = _make_esmc_offsets(spec)
    captured: list[dict[str, torch.Tensor]] = []
    slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
        mod,
        spec,
        torch.device("cpu"),
        offs=offs,
        slab_bytes=need_bytes,
        alloc_slab_fn=lambda nbytes, _dev: esmc_plugin._alloc_aligned_host_u8(nbytes),
        pack_layer_fn=_recording_host_pack_layer(offs, captured),
        allow_bf16_norms=True,
        allow_req_grad=False,
    )
    slab_ptr = int(slab.untyped_storage().data_ptr())
    for blk in mod.blocks:
        for p in (blk.attn.layernorm_qkv.weight, blk.attn.out_proj.weight, blk.ffn.fc1_weight, blk.ffn.fc2_weight):
            assert int(p.untyped_storage().data_ptr()) == slab_ptr
    for k, v in mod.state_dict().items():
        assert torch.equal(v, orig_sd[k])
    esmc_plugin._rematerialize_esmfold2_slab_backing(mod)
    for hook_map in (esmc_plugin._SLAB_PRE_LOAD_HOOKS, esmc_plugin._SLAB_STATE_DICT_HOOKS):
        h = hook_map.pop(mod, None)
        if h is not None:
            h.remove()


def test_w5_p1_outer_kwargs_wrapper_forwards_seqlen_offset_to_hooked_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outer wrappers using **kwargs still advertise seqlen_offset and propagate it to inner stacks."""
    import inspect

    class _KwargsESMCModel(nn.Module):
        __module__ = "transformers.models.esmc.modeling_esmc"

        def __init__(self, stack: nn.Module) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 64)
            self.transformer = stack

        def forward(self, input_ids: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            x = self.embed(input_ids).to(torch.float32)
            # Intentionally does NOT forward seqlen_offset from **kwargs.
            out, _un, hs, _ = self.transformer(
                x,
                sequence_id=kwargs.get("sequence_id"),
                output_hidden_states=kwargs.get("output_hidden_states", False),
            )
            return types.SimpleNamespace(last_hidden_state=out, hidden_states=hs)

    class _KwargsESMCForMaskedLM(nn.Module):
        __module__ = "transformers.models.esmc.modeling_esmc"

        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.esmc = inner

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self.esmc(
                args[0],
                sequence_id=kwargs.get("sequence_id"),
                output_hidden_states=kwargs.get("output_hidden_states", False),
            )

    ids = torch.randint(0, 32, (1, 10))
    sid = torch.zeros(1, 10, dtype=torch.int32)

    # Case A: Outer ESMCForMaskedLM + ESMCModel with **kwargs, inner stack declaring seqlen_offset.
    seen_explicit: list[Any] = []

    class _ExplicitSpyStack(TransformerStack):
        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool | None = None,
            layers_to_collect: Any | None = None,
            seqlen_offset: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
            seen_explicit.append(seqlen_offset)
            return super().forward(
                x,
                sequence_id=sequence_id,
                attention_mask=attention_mask,
                output_hidden_states=output_hidden_states,
                layers_to_collect=layers_to_collect,
                seqlen_offset=seqlen_offset,
            )

    raw_a = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, seed=151)
    stack_a = _ExplicitSpyStack(
        n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, norm_dtype=torch.float32
    ).eval()
    stack_a.load_state_dict(raw_a.state_dict())
    for p in stack_a.parameters():
        p.requires_grad_(False)
    esmc_a = _KwargsESMCModel(stack_a).eval()
    mlm_a = _KwargsESMCForMaskedLM(esmc_a).eval()
    assert "seqlen_offset" not in inspect.signature(esmc_a.forward).parameters
    assert "seqlen_offset" not in inspect.signature(mlm_a.forward).parameters

    assert esmc_plugin.patch_module(mlm_a).active
    try:
        assert "seqlen_offset" in inspect.signature(esmc_a.forward).parameters
        assert "seqlen_offset" in inspect.signature(mlm_a.forward).parameters
        with torch.no_grad():
            x_emb_a = esmc_a.embed(ids).to(torch.float32)
            y_ref_a, _, _, _ = raw_a(x_emb_a, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)
        monkeypatch.setenv("AFM_NATIVE_TRUNK", "0")
        with torch.no_grad():
            out_a_fb = mlm_a(ids, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)
        assert seen_explicit == [17]
        assert torch.allclose(out_a_fb.last_hidden_state, y_ref_a, atol=1e-4, rtol=1e-4)

        monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
        native_offsets: list[int] = []
        real_run = esmc_plugin._run_esmc_stack_op

        def _spy_run(*args: Any, **kwargs: Any) -> Any:
            native_offsets.append(int(kwargs.get("seqlen_offset", 0)))
            return real_run(*args, **kwargs)

        monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", _spy_run)
        with torch.inference_mode():
            out_a_nat = mlm_a(ids, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)
        assert native_offsets == [17]
        assert torch.allclose(out_a_nat.last_hidden_state, y_ref_a, atol=1e-4, rtol=1e-4)
        monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", real_run)
    finally:
        esmc_plugin.unpatch_module(mlm_a)
        assert "seqlen_offset" not in inspect.signature(esmc_a.forward).parameters
        assert "seqlen_offset" not in inspect.signature(mlm_a.forward).parameters

    # Case B: Outer ESMCModel with **kwargs + hooked inner stack using (*args, **kwargs).
    seen_hooked: list[Any] = []

    class _HookedKwargsStack(TransformerStack):
        def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
            seen_hooked.append(kwargs.get("seqlen_offset"))
            return super().forward(x, *args, **kwargs)

    raw_b = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, seed=157)
    stack_b = _HookedKwargsStack(
        n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, norm_dtype=torch.float32
    ).eval()
    stack_b.load_state_dict(raw_b.state_dict())
    for p in stack_b.parameters():
        p.requires_grad_(False)
    esmc_b = _KwargsESMCModel(stack_b).eval()
    assert "seqlen_offset" not in inspect.signature(esmc_b.forward).parameters
    assert "seqlen_offset" not in inspect.signature(stack_b.forward).parameters

    monkeypatch.setenv("AFM_NATIVE_TRUNK", "0")
    assert esmc_plugin.patch_module(esmc_b).active
    try:
        assert "seqlen_offset" in inspect.signature(esmc_b.forward).parameters
        assert "seqlen_offset" in inspect.signature(stack_b.forward).parameters
        with torch.no_grad():
            x_emb_b = esmc_b.embed(ids).to(torch.float32)
            y_ref_b, _, _, _ = raw_b(x_emb_b, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)
            out_b_fb = esmc_b(ids, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)
        assert seen_hooked == [17]
        assert torch.allclose(out_b_fb.last_hidden_state, y_ref_b, atol=1e-4, rtol=1e-4)

        monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
        native_offsets_b: list[int] = []
        real_run_b = esmc_plugin._run_esmc_stack_op

        def _spy_run_b(*args: Any, **kwargs: Any) -> Any:
            native_offsets_b.append(int(kwargs.get("seqlen_offset", 0)))
            return real_run_b(*args, **kwargs)

        monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", _spy_run_b)
        with torch.inference_mode():
            out_b_nat = esmc_b(ids, sequence_id=sid, output_hidden_states=True, seqlen_offset=17)
        assert native_offsets_b == [17]
        assert torch.allclose(out_b_nat.last_hidden_state, y_ref_b, atol=1e-4, rtol=1e-4)
        monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", real_run_b)
    finally:
        esmc_plugin.unpatch_module(esmc_b)
        assert "seqlen_offset" not in inspect.signature(esmc_b.forward).parameters
        assert "seqlen_offset" not in inspect.signature(stack_b.forward).parameters


def test_w5_p1_hf_esmc_model_streaming_combine_forwards_seqlen_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """hf_esmc_model keeps 1-element combined hidden_states and forwards seqlen_offset to combine."""
    from ariax_formers.plugins import esmfold2 as ef2_plugin

    d, ff, n_layers = 64, 64, 2

    class _FakeHfLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d)
            self.post_attention_layernorm = nn.LayerNorm(d)
            self.self_attn = nn.Module()
            self.self_attn.q_norm = nn.LayerNorm(d, bias=False)
            self.self_attn.k_norm = nn.LayerNorm(d, bias=False)
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, ff, bias=False)
            self.mlp.up_proj = nn.Linear(d, ff, bias=False)
            self.mlp.down_proj = nn.Linear(ff, d, bias=False)
            for lin in (
                self.self_attn.q_proj,
                self.self_attn.k_proj,
                self.self_attn.v_proj,
                self.self_attn.o_proj,
                self.mlp.gate_proj,
                self.mlp.up_proj,
                self.mlp.down_proj,
            ):
                lin.weight.data = lin.weight.data.to(torch.bfloat16)

    class _FakeHfModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, d)
            self.layers = nn.ModuleList([_FakeHfLayer() for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d)
            self.rotary_emb = _FakeRotary(10000.0)
            self.config = types.SimpleNamespace(
                hidden_act="silu",
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
                tie_last_hidden_states=True,
                is_decoder=False,
            )

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            sequence_id: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            output_hidden_states: bool | None = None,
            output_attentions: bool | None = None,
            return_dict: bool | None = None,
            tie_last_hidden_states: bool | None = None,
            use_cache: bool | None = None,
        ) -> Any:
            raise AssertionError("stock fallback should not be called in this unit test")

    torch.manual_seed(163)
    mod = _FakeHfModel().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None and spec.kind == "hf_esmc_model"

    seen_offsets: list[int] = []
    s_comb_sentinel = torch.full((1, 6, d), 3.25, dtype=torch.float32)

    def _fake_combine(
        x: torch.Tensor,
        _sid: Any,
        _slab: Any,
        _spec: Any,
        _cw: Any,
        *,
        save_for_bwd: bool = False,
        x_out_is_fp32: bool = False,
        apply_softmax: bool = False,
        seqlen_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not save_for_bwd
        seen_offsets.append(int(seqlen_offset))
        return x.clone(), s_comb_sentinel.clone()

    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
    monkeypatch.setattr(ef2_plugin, "_run_esmfold2_esmc_combine", _fake_combine)
    monkeypatch.setattr(
        esmc_plugin,
        "_get_or_pack_slab_with_reason",
        lambda _m, _s, _d: ((torch.empty(16, dtype=torch.uint8), False), ""),
    )

    assert esmc_plugin.patch_module(mod).active
    try:
        ids = torch.randint(0, 32, (1, 6))
        cw = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)
        with ef2_plugin.esmc_combine_context(cw, apply_softmax=False):
            for ohs in (True, False):
                with torch.inference_mode():
                    out = mod(ids, output_hidden_states=ohs, seqlen_offset=17)
                assert isinstance(out.hidden_states, tuple) and len(out.hidden_states) == 1
                assert torch.equal(out.hidden_states[0], s_comb_sentinel)
        assert seen_offsets == [17, 17]
    finally:
        esmc_plugin.unpatch_module(mod)


def test_w5_p1_concurrent_rotary_fallback_isolation_and_unpatch_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent fallback calls isolate monkey-patched rotary offsets and synchronize with unpatch."""
    import threading

    class _SpyRotary(nn.Module):
        def __init__(self, base: float = 10000.0) -> None:
            super().__init__()
            self.base = float(base)
            self.tls = threading.local()
            self.on_call: Any = None

        def forward(self, q: torch.Tensor, k: torch.Tensor, seqlen_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
            seen = getattr(self.tls, "seen", None)
            if seen is not None:
                seen.append(int(seqlen_offset))
            cb = self.on_call
            if cb is not None:
                cb()
            return q, k

    class _NoOffsetRotaryStack(TransformerStack):
        def __init__(self) -> None:
            super().__init__(
                n_layers=2,
                d_model=64,
                ff_hidden=128,
                linear_dtype=torch.float32,
                norm_dtype=torch.float32,
            )
            for blk in self.blocks:
                blk.attn.rotary = _SpyRotary(10000.0)

        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            affine: Any = None,
            affine_mask: Any = None,
            chain_id: Any = None,
            output_hidden_states: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
            # Call the first block's rotary module directly so monkey-patch stacking is observable.
            q_out, k_out = self.blocks[0].attn.rotary(x, x, seqlen_offset=0)
            return q_out, k_out, [q_out], None

    m = _NoOffsetRotaryStack().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "0")
    assert esmc_plugin.patch_module(m).active
    x = torch.randn(1, 4, 64, dtype=torch.float32)

    try:
        rot = m.blocks[0].attn.rotary
        errors: list[str] = []
        barrier = threading.Barrier(3)

        def _worker(off: int) -> None:
            rot.tls.seen = []
            try:
                barrier.wait(timeout=5.0)
                for _ in range(15):
                    with torch.no_grad():
                        m(x, seqlen_offset=off)
                    if rot.tls.seen[-1] != off:
                        errors.append(f"expected {off}, got {rot.tls.seen[-1]}")
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=_worker, args=(off,)) for off in (17, 23, 0)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errors, f"concurrent rotary fallback errors: {errors}"

        # Verify unpatch_module waits for an in-flight fallback call to finish restoring rotary.forward.
        entered = threading.Event()
        release = threading.Event()
        unpatch_done = threading.Event()
        saw_during_unpatch: list[bool] = []

        def _hold_once() -> None:
            if not entered.is_set():
                entered.set()
                release.wait(timeout=5.0)

        rot.on_call = _hold_once
        inflight_seen: list[int] = []

        def _inflight_call() -> None:
            rot.tls.seen = inflight_seen
            with torch.no_grad():
                m(x, seqlen_offset=17)

        def _do_unpatch() -> None:
            esmc_plugin.unpatch_module(m)
            saw_during_unpatch.append("forward" in vars(rot))
            unpatch_done.set()

        t_call = threading.Thread(target=_inflight_call)
        t_call.start()
        assert entered.wait(timeout=5.0)

        t_unpatch = threading.Thread(target=_do_unpatch)
        t_unpatch.start()
        assert not unpatch_done.wait(timeout=0.15)

        release.set()
        t_call.join(timeout=5.0)
        t_unpatch.join(timeout=5.0)
        assert unpatch_done.is_set()
        assert saw_during_unpatch == [False]
        assert "forward" not in vars(rot)
        assert inflight_seen == [17]

        rot.on_call = None
        rot.tls.seen = []
        with torch.no_grad():
            m(x)
        assert rot.tls.seen == [0]
    finally:
        if m in esmc_plugin._ORIGINAL_INST_FORWARDS:
            esmc_plugin.unpatch_module(m)


def test_w55_plain_instance_callable_outer_wrapper_seqlen_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain instance-callable outer wrappers (e.g. Accelerate hooks) preserve args and forward seqlen_offset."""
    import inspect

    afm_contract.reset_dispatch_stats()
    recorded_offsets: list[int] = []
    real_run_stack_op = esmc_plugin._run_esmc_stack_op

    def _spy_run_stack_op(*args: Any, **kwargs: Any) -> Any:
        recorded_offsets.append(int(kwargs.get("seqlen_offset", 0)))
        return real_run_stack_op(*args, **kwargs)

    monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", _spy_run_stack_op)

    class _NoOffsetStack(TransformerStack):
        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            affine: Any = None,
            affine_mask: Any = None,
            chain_id: Any = None,
            output_hidden_states: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
            return super().forward(
                x,
                sequence_id=sequence_id,
                affine=affine,
                affine_mask=affine_mask,
                chain_id=chain_id,
                output_hidden_states=output_hidden_states,
                seqlen_offset=0,
            )

    class _Wrapper(nn.Module):
        __module__ = "transformers.models.esmc.modeling_esmc"

        def __init__(self, stack: nn.Module) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 64)
            self.transformer = stack

        def forward(self, input_ids: torch.Tensor, sequence_id: torch.Tensor | None = None) -> Any:
            x = self.embed(input_ids).to(torch.float32)
            out, _un, hs, _ = self.transformer(x, sequence_id=sequence_id)
            return types.SimpleNamespace(last_hidden_state=out, hidden_states=hs)

    torch.manual_seed(211)
    raw_stack = _init_random_stack(n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, seed=211)
    ids = torch.randint(0, 32, (1, 8))
    sid = torch.zeros(1, 8, dtype=torch.int32)

    # Case 1: plain closure function assigned directly onto wrapper.__dict__["forward"].
    # Case 2: bound method on an external hook object (Accelerate AlignDevicesHook style).
    for mode in ("closure", "external_bound"):
        stack = _NoOffsetStack(
            n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, norm_dtype=torch.float32
        )
        stack.load_state_dict(raw_stack.state_dict())
        stack.eval()
        for p in stack.parameters():
            p.requires_grad_(False)
        wrap = _Wrapper(stack).eval()
        for p in wrap.parameters():
            p.requires_grad_(False)
        orig_cls_fwd = wrap.forward

        if mode == "closure":
            def _hooked_fwd(input_ids: torch.Tensor, sequence_id: torch.Tensor | None = None, **kw: Any) -> Any:
                return orig_cls_fwd(input_ids, sequence_id=sequence_id)

            wrap.forward = _hooked_fwd  # type: ignore[method-assign]
        else:
            class _ExternalHook:
                def __init__(self, fn: Any) -> None:
                    self._fn = fn

                def __call__(self, input_ids: torch.Tensor, sequence_id: torch.Tensor | None = None, **kw: Any) -> Any:
                    return self._fn(input_ids, sequence_id=sequence_id)

            wrap.forward = _ExternalHook(orig_cls_fwd).__call__  # type: ignore[method-assign]

        recorded_offsets.clear()
        with torch.no_grad():
            x_emb = wrap.embed(ids).to(torch.float32)
            y_ref_0, _, _, _ = raw_stack(x_emb, sequence_id=sid, seqlen_offset=0)
            y_ref_17, _, _, _ = raw_stack(x_emb, sequence_id=sid, seqlen_offset=17)

        res = esmc_plugin.patch_module(wrap)
        assert res.active
        try:
            params = inspect.signature(wrap.forward).parameters
            assert "input_ids" in params
            assert "seqlen_offset" in params
            assert params["seqlen_offset"].kind == inspect.Parameter.KEYWORD_ONLY
            assert params["seqlen_offset"].default == 0
            with torch.inference_mode():
                out_default = wrap(ids, sequence_id=sid)
                out_0 = wrap(ids, sequence_id=sid, seqlen_offset=0)
                out_17 = wrap(ids, sequence_id=sid, seqlen_offset=17)
            assert torch.allclose(out_default.last_hidden_state, y_ref_0, atol=1e-4, rtol=1e-4)
            assert torch.allclose(out_0.last_hidden_state, y_ref_0, atol=1e-4, rtol=1e-4)
            assert torch.allclose(out_17.last_hidden_state, y_ref_17, atol=1e-4, rtol=1e-4)
            assert recorded_offsets == [0, 0, 17]
        finally:
            esmc_plugin.unpatch_module(wrap)
            assert "seqlen_offset" not in inspect.signature(wrap.forward).parameters


def test_w55_patch_and_unpatch_wrapper_after_staged_park() -> None:
    """Explicit patch_module(wrapper) and unpatch_module(wrapper) work even when target weights are 0-numel parked."""
    import inspect

    class _NoOffsetStack(TransformerStack):
        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            affine: Any = None,
            affine_mask: Any = None,
            chain_id: Any = None,
            output_hidden_states: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], None]:
            return super().forward(
                x,
                sequence_id=sequence_id,
                affine=affine,
                affine_mask=affine_mask,
                chain_id=chain_id,
                output_hidden_states=output_hidden_states,
                seqlen_offset=0,
            )

    class _Wrapper(nn.Module):
        __module__ = "transformers.models.esmc.modeling_esmc"

        def __init__(self, stack: nn.Module) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 64)
            self.transformer = stack

        def forward(self, input_ids: torch.Tensor, sequence_id: torch.Tensor | None = None) -> Any:
            x = self.embed(input_ids).to(torch.float32)
            out, _un, hs, _ = self.transformer(x, sequence_id=sequence_id)
            return types.SimpleNamespace(last_hidden_state=out, hidden_states=hs)

    torch.manual_seed(223)
    stack = _NoOffsetStack(
        n_layers=2, d_model=64, ff_hidden=128, linear_dtype=torch.float32, norm_dtype=torch.float32
    ).eval()
    for p in stack.parameters():
        p.requires_grad_(False)
    wrap = _Wrapper(stack).eval()
    for p in wrap.parameters():
        p.requires_grad_(False)

    # First patch the stack directly (as auto-patch does).
    assert esmc_plugin.patch_module(stack).active
    saved_data = [(p, p.data) for p in stack.parameters()]
    try:
        # Simulate staged residency having parked all stack weights to 0-numel.
        for p, _orig in saved_data:
            p.data = torch.empty(0, dtype=p.dtype)
        assert esmc_plugin.detect_esmc_module(stack) is None
        assert "seqlen_offset" not in inspect.signature(wrap.forward).parameters

        res = esmc_plugin.patch_module(wrap)
        assert res.active and res.reason == "already_patched"
        assert "seqlen_offset" in inspect.signature(wrap.forward).parameters

        ures = esmc_plugin.unpatch_module(wrap)
        assert not ures.active and ures.reason == "unpatched"
        assert "seqlen_offset" not in inspect.signature(wrap.forward).parameters
        assert "seqlen_offset" not in inspect.signature(stack.forward).parameters
    finally:
        for p, orig in saved_data:
            p.data = orig
        if stack in esmc_plugin._ORIGINAL_INST_FORWARDS:
            esmc_plugin.unpatch_module(stack)


def test_w55_hf_esmc_model_fallback_shifts_position_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HF EsmcModel fallback injects or shifts position_ids for non-zero seqlen_offset without mutating caller input."""
    d, ff, n_layers = 64, 64, 2
    seen_calls: list[tuple[torch.Tensor | None, dict[str, Any]]] = []

    class _FakeHfLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d)
            self.post_attention_layernorm = nn.LayerNorm(d)
            self.self_attn = nn.Module()
            self.self_attn.q_norm = nn.LayerNorm(d, bias=False)
            self.self_attn.k_norm = nn.LayerNorm(d, bias=False)
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, ff, bias=False)
            self.mlp.up_proj = nn.Linear(d, ff, bias=False)
            self.mlp.down_proj = nn.Linear(ff, d, bias=False)
            for lin in (
                self.self_attn.q_proj,
                self.self_attn.k_proj,
                self.self_attn.v_proj,
                self.self_attn.o_proj,
                self.mlp.gate_proj,
                self.mlp.up_proj,
                self.mlp.down_proj,
            ):
                lin.weight.data = lin.weight.data.to(torch.bfloat16)

    class _FakeHfModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, d)
            self.layers = nn.ModuleList([_FakeHfLayer() for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d)
            self.rotary_emb = _FakeRotary(10000.0)
            self.config = types.SimpleNamespace(
                hidden_act="silu",
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
                tie_last_hidden_states=True,
                is_decoder=False,
            )

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            sequence_id: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            output_hidden_states: bool | None = None,
            output_attentions: bool | None = None,
            return_dict: bool | None = None,
            tie_last_hidden_states: bool | None = None,
            use_cache: bool | None = None,
            **kwargs: Any,
        ) -> Any:
            seen_calls.append((position_ids, dict(kwargs)))
            return types.SimpleNamespace(last_hidden_state=self.embed_tokens(input_ids))

    mod = _FakeHfModel().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    monkeypatch.setenv("AFM_NATIVE_TRUNK", "1")
    assert esmc_plugin.patch_module(mod).active
    try:
        ids = torch.randint(0, 32, (1, 4))
        with torch.inference_mode():
            mod(ids, output_attentions=True, seqlen_offset=17)
            orig_pos = torch.tensor([[2, 3, 4, 5]], dtype=torch.long)
            mod(ids, position_ids=orig_pos, output_attentions=True, seqlen_offset=17)
            mod(ids, None, None, orig_pos, output_attentions=True, seqlen_offset=17)
            mod(ids, output_attentions=True, seqlen_offset=0)
        assert torch.equal(seen_calls[0][0], torch.tensor([[17, 18, 19, 20]], dtype=torch.long))
        assert "seqlen_offset" not in seen_calls[0][1]
        assert torch.equal(seen_calls[1][0], torch.tensor([[19, 20, 21, 22]], dtype=torch.long))
        assert torch.equal(seen_calls[2][0], torch.tensor([[19, 20, 21, 22]], dtype=torch.long))
        assert torch.equal(orig_pos, torch.tensor([[2, 3, 4, 5]], dtype=torch.long))
        assert seen_calls[3][0] is None
        with pytest.raises(ValueError, match="seqlen_offset"):
            mod(ids, output_attentions=True, seqlen_offset=-1)
        with pytest.raises(TypeError, match="seqlen_offset"):
            mod(ids, output_attentions=True, seqlen_offset=True)
    finally:
        esmc_plugin.unpatch_module(mod)
