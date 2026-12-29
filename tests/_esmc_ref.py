# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Test-only pure-PyTorch ESMC math & autograd reference oracle.

Extracted from the deleted Layer-3 ``esmfold2_pipeline.py`` plugin so ESMC
numerical parity tests retain an independent reference implementation without
keeping Layer-3 pipeline hijacks in production code.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins.boltz2 import _get_norm

ESMC_HEAD_DIM = 64

@dataclass(frozen=True)
class EsmcConfig:
    """Exact math & geometry contract mirroring ``AfmEsmcConfig``."""

    n_layers: int
    d_model: int
    n_heads: int
    head_dim: int = ESMC_HEAD_DIM
    ff_hidden: int = 0
    residue_scaling_factor: float | None = None
    rope_base: float = 10000.0
    ln_eps: float = 1e-5
    fp8_weight_mode: bool = False
    fp8_mode: int | None = None
    op_flags: int = 0
    vram_budget_bytes: int = 0

    def __post_init__(self) -> None:
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, got {self.n_layers}")
        if self.head_dim != ESMC_HEAD_DIM:
            raise ValueError(f"head_dim must be {ESMC_HEAD_DIM}, got {self.head_dim}")
        if self.d_model < ESMC_HEAD_DIM or (self.d_model % ESMC_HEAD_DIM) != 0:
            raise ValueError(f"d_model must be a positive multiple of 64, got {self.d_model}")
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads * self.head_dim}) != d_model ({self.d_model})"
            )
        if self.ff_hidden <= 0 or (self.ff_hidden % 16) != 0:
            raise ValueError(f"ff_hidden must be a positive multiple of 16, got {self.ff_hidden}")
        rs = (
            math.sqrt(float(self.n_layers) / 36.0)
            if self.residue_scaling_factor is None
            else float(self.residue_scaling_factor)
        )
        if not (math.isfinite(rs) and rs > 0.0):
            raise ValueError(f"residue_scaling_factor must be finite > 0, got {rs}")
        if self.fp8_mode is not None and int(self.fp8_mode) not in (0, 1, 2):
            raise ValueError(f"fp8_mode must be 0, 1, or 2, got {self.fp8_mode}")
        if int(self.vram_budget_bytes) < 0:
            raise ValueError(f"vram_budget_bytes must be >= 0, got {self.vram_budget_bytes}")
        object.__setattr__(self, "op_flags", int(self.op_flags))
        object.__setattr__(self, "vram_budget_bytes", int(self.vram_budget_bytes))
        object.__setattr__(self, "residue_scaling_factor", rs)


@dataclass(frozen=True)
class EsmcLayerWeights:
    """Extracted parameter references for one ESMC Transformer block."""

    attn_ln_w: torch.Tensor
    attn_ln_b: torch.Tensor | None
    w_qkv: torch.Tensor
    q_ln_w: torch.Tensor
    k_ln_w: torch.Tensor
    w_o: torch.Tensor
    ffn_ln_w: torch.Tensor
    ffn_ln_b: torch.Tensor | None
    w_12: torch.Tensor
    w_3: torch.Tensor


@dataclass(frozen=True)
class EsmcModuleSpec:
    """Detected structural signature for an ESMC ``TransformerStack``."""

    config: EsmcConfig
    layout: str  # "esm_seq" | "hf_esmc"
    has_final_norm: bool
    return_style: str  # "triple" | "pair" | "tensor"
    attn_ln_has_bias: bool
    ffn_ln_has_bias: bool


def _as_tensor_weight(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, nn.Linear):
        return obj.weight
    if isinstance(obj, torch.Tensor):
        return obj
    return None


def _record_attr_ref(
    refs_out: list[tuple[weakref.ReferenceType[Any], str | int, bool, torch.Tensor]] | None,
    owner: Any,
    key: str | int,
    tensor: torch.Tensor | None,
    *,
    is_seq_idx: bool = False,
) -> None:
    if refs_out is None or owner is None or tensor is None:
        return
    try:
        refs_out.append((weakref.ref(owner), key, is_seq_idx, tensor))
    except TypeError:
        pass


def _record_child_ref(
    child_refs_out: list[tuple[Any, str, Any]] | None,
    parent: Any,
    key: str,
    child: Any,
) -> None:
    if child_refs_out is None or parent is None or child is None:
        return
    child_refs_out.append((parent, key, child))


def _record_seq_child_ref(
    seq_child_refs_out: list[tuple[Any, int, Any]] | None,
    seq: Any,
    idx: int,
    child: Any,
) -> None:
    if seq_child_refs_out is None or seq is None or child is None:
        return
    seq_child_refs_out.append((seq, int(idx), child))


def _find_norm_attr_name(mod: Any, names: tuple[str, ...], norm_obj: Any) -> str | None:
    for name in names:
        if getattr(mod, name, None) is norm_obj:
            return name
    return None


def _extract_esmc_block_weights(
    blk: nn.Module,
    *,
    refs_out: list[tuple[weakref.ReferenceType[Any], str | int, bool, torch.Tensor]] | None = None,
    child_refs_out: list[tuple[Any, str, Any]] | None = None,
    seq_child_refs_out: list[tuple[Any, int, Any]] | None = None,
) -> EsmcLayerWeights | None:
    """Extract weights from either ``esm`` or ``transformers.models.esmc`` block layout."""
    # Reject ESM3 blocks carrying geometric attention.
    if getattr(blk, "geom_attn", None) is not None:
        return None

    attn = getattr(blk, "attn", None)
    if isinstance(attn, nn.Module):
        _record_child_ref(child_refs_out, blk, "attn", attn)
    else:
        attn = blk

    # Attention pre-LN + QKV weight.
    attn_ln_w: torch.Tensor | None = None
    attn_ln_b: torch.Tensor | None = None
    w_qkv: torch.Tensor | None = None

    ln_qkv = getattr(attn, "layernorm_qkv", None)
    if isinstance(ln_qkv, nn.Sequential) and len(ln_qkv) >= 2:
        ln0, lin1 = ln_qkv[0], ln_qkv[1]
        if hasattr(ln0, "weight") and isinstance(lin1, nn.Linear):
            attn_ln_w = ln0.weight
            attn_ln_b = getattr(ln0, "bias", None)
            w_qkv = lin1.weight
            _record_child_ref(child_refs_out, attn, "layernorm_qkv", ln_qkv)
            _record_seq_child_ref(seq_child_refs_out, ln_qkv, 0, ln0)
            _record_seq_child_ref(seq_child_refs_out, ln_qkv, 1, lin1)
            _record_attr_ref(refs_out, ln0, "weight", attn_ln_w)
            _record_attr_ref(refs_out, ln0, "bias", attn_ln_b)
            _record_attr_ref(refs_out, lin1, "weight", w_qkv)
    elif (
        isinstance(ln_qkv, nn.Module)
        and isinstance(getattr(ln_qkv, "layer_norm_weight", None), torch.Tensor)
        and isinstance(getattr(ln_qkv, "weight", None), torch.Tensor)
    ):
        # esm 3.5+ EsmcLayerNormLinear (fused layer_norm_weight/bias + QKV weight).
        attn_ln_w = ln_qkv.layer_norm_weight
        b = getattr(ln_qkv, "layer_norm_bias", None)
        attn_ln_b = b if isinstance(b, torch.Tensor) else None
        w_qkv = ln_qkv.weight
        _record_child_ref(child_refs_out, attn, "layernorm_qkv", ln_qkv)
        _record_attr_ref(refs_out, ln_qkv, "layer_norm_weight", attn_ln_w)
        _record_attr_ref(refs_out, ln_qkv, "layer_norm_bias", attn_ln_b)
        _record_attr_ref(refs_out, ln_qkv, "weight", w_qkv)
    elif isinstance(ln_qkv, nn.Module) and hasattr(ln_qkv, "weight"):
        attn_ln_w = ln_qkv.weight
        attn_ln_b = getattr(ln_qkv, "bias", None)
        _record_child_ref(child_refs_out, attn, "layernorm_qkv", ln_qkv)
        _record_attr_ref(refs_out, ln_qkv, "weight", attn_ln_w)
        _record_attr_ref(refs_out, ln_qkv, "bias", attn_ln_b)
        for qk_name in ("qkv_proj", "w_qkv"):
            cand = getattr(attn, qk_name, None)
            w_qkv = _as_tensor_weight(cand)
            if w_qkv is not None:
                if isinstance(cand, nn.Linear):
                    _record_child_ref(child_refs_out, attn, qk_name, cand)
                    _record_attr_ref(refs_out, cand, "weight", w_qkv)
                else:
                    _record_attr_ref(refs_out, attn, qk_name, w_qkv)
                break
    else:
        ln_names_attn = ("attn_ln", "norm1", "input_layernorm", "layer_norm", "pre_norm", "norm")
        ln_names_blk = ("attn_ln", "norm1", "input_layernorm", "layer_norm")
        ln0 = _get_norm(attn, ln_names_attn)
        ln0_parent, ln0_names = attn, ln_names_attn
        if ln0 is None:
            ln0 = _get_norm(blk, ln_names_blk)
            ln0_parent, ln0_names = blk, ln_names_blk
        if ln0 is not None:
            attn_ln_w = ln0.weight
            attn_ln_b = getattr(ln0, "bias", None)
            ln0_name = _find_norm_attr_name(ln0_parent, ln0_names, ln0)
            if ln0_name is not None:
                _record_child_ref(child_refs_out, ln0_parent, ln0_name, ln0)
            _record_attr_ref(refs_out, ln0, "weight", attn_ln_w)
            _record_attr_ref(refs_out, ln0, "bias", attn_ln_b)
        for qk_name in ("qkv_proj", "w_qkv", "wqkv", "qkv"):
            cand = getattr(attn, qk_name, None)
            w_qkv = _as_tensor_weight(cand)
            if w_qkv is not None:
                if isinstance(cand, nn.Linear):
                    _record_child_ref(child_refs_out, attn, qk_name, cand)
                    _record_attr_ref(refs_out, cand, "weight", w_qkv)
                else:
                    _record_attr_ref(refs_out, attn, qk_name, w_qkv)
                break

    q_ln_name = "q_ln" if getattr(attn, "q_ln", None) is not None else (
        "norm_q" if getattr(attn, "norm_q", None) is not None else "ln_q"
    )
    k_ln_name = "k_ln" if getattr(attn, "k_ln", None) is not None else (
        "norm_k" if getattr(attn, "norm_k", None) is not None else "ln_k"
    )
    q_ln = getattr(attn, q_ln_name, None)
    k_ln = getattr(attn, k_ln_name, None)
    q_ln_w = getattr(q_ln, "weight", None) if isinstance(q_ln, nn.Module) else q_ln
    k_ln_w = getattr(k_ln, "weight", None) if isinstance(k_ln, nn.Module) else k_ln
    if isinstance(q_ln, nn.Module):
        _record_child_ref(child_refs_out, attn, q_ln_name, q_ln)
        _record_attr_ref(refs_out, q_ln, "weight", q_ln_w if isinstance(q_ln_w, torch.Tensor) else None)
    elif isinstance(q_ln_w, torch.Tensor):
        _record_attr_ref(refs_out, attn, q_ln_name, q_ln_w)
    if isinstance(k_ln, nn.Module):
        _record_child_ref(child_refs_out, attn, k_ln_name, k_ln)
        _record_attr_ref(refs_out, k_ln, "weight", k_ln_w if isinstance(k_ln_w, torch.Tensor) else None)
    elif isinstance(k_ln_w, torch.Tensor):
        _record_attr_ref(refs_out, attn, k_ln_name, k_ln_w)
    # ESMC QK-LayerNorm is strictly bias-free full-dim LayerNorm.
    if isinstance(q_ln, nn.Module) and getattr(q_ln, "bias", None) is not None:
        return None
    if isinstance(k_ln, nn.Module) and getattr(k_ln, "bias", None) is not None:
        return None

    w_o: torch.Tensor | None = None
    for o_name in ("out_proj", "o_proj", "proj"):
        cand = getattr(attn, o_name, None)
        w_o = _as_tensor_weight(cand)
        if w_o is not None:
            if isinstance(cand, nn.Linear):
                _record_child_ref(child_refs_out, attn, o_name, cand)
                _record_attr_ref(refs_out, cand, "weight", w_o)
            else:
                _record_attr_ref(refs_out, attn, o_name, w_o)
            break

    # FFN pre-LN + w12 + w3 (supports both Sequential and HF/esm 3.5+ flat parameters).
    ffn_name = "ffn"
    ffn = getattr(blk, "ffn", None)
    if not isinstance(ffn, nn.Module):
        ffn_name = "mlp"
        ffn = getattr(blk, "mlp", None)
    if not isinstance(ffn, nn.Module):
        return None
    _record_child_ref(child_refs_out, blk, ffn_name, ffn)

    ffn_ln_w: torch.Tensor | None = None
    ffn_ln_b: torch.Tensor | None = None
    w_12: torch.Tensor | None = None
    w_3: torch.Tensor | None = None

    if isinstance(ffn, nn.Sequential) and len(ffn) >= 4:
        fln, lin12, lin3 = ffn[0], ffn[1], ffn[3]
        if hasattr(fln, "weight") and isinstance(lin12, nn.Linear) and isinstance(lin3, nn.Linear):
            ffn_ln_w = fln.weight
            ffn_ln_b = getattr(fln, "bias", None)
            w_12 = lin12.weight
            w_3 = lin3.weight
            _record_seq_child_ref(seq_child_refs_out, ffn, 0, fln)
            _record_seq_child_ref(seq_child_refs_out, ffn, 1, lin12)
            _record_seq_child_ref(seq_child_refs_out, ffn, 3, lin3)
            _record_attr_ref(refs_out, fln, "weight", ffn_ln_w)
            _record_attr_ref(refs_out, fln, "bias", ffn_ln_b)
            _record_attr_ref(refs_out, lin12, "weight", w_12)
            _record_attr_ref(refs_out, lin3, "weight", w_3)
    else:
        if isinstance(getattr(ffn, "layer_norm_weight", None), torch.Tensor):
            ffn_ln_w = ffn.layer_norm_weight
            b = getattr(ffn, "layer_norm_bias", None)
            ffn_ln_b = b if isinstance(b, torch.Tensor) else None
            _record_attr_ref(refs_out, ffn, "layer_norm_weight", ffn_ln_w)
            _record_attr_ref(refs_out, ffn, "layer_norm_bias", ffn_ln_b)
        else:
            fln_names = ("layer_norm", "layernorm", "norm", "ln")
            fln = _get_norm(ffn, fln_names)
            if fln is not None:
                ffn_ln_w = fln.weight
                ffn_ln_b = getattr(fln, "bias", None)
                fln_name = _find_norm_attr_name(ffn, fln_names, fln)
                if fln_name is not None:
                    _record_child_ref(child_refs_out, ffn, fln_name, fln)
                _record_attr_ref(refs_out, fln, "weight", ffn_ln_w)
                _record_attr_ref(refs_out, fln, "bias", ffn_ln_b)

        for n12 in ("fc1_weight", "w12", "fc1", "gate_up_proj", "w1"):
            cand = getattr(ffn, n12, None)
            w_12 = _as_tensor_weight(cand)
            if w_12 is not None:
                if isinstance(cand, nn.Linear):
                    _record_child_ref(child_refs_out, ffn, n12, cand)
                    _record_attr_ref(refs_out, cand, "weight", w_12)
                else:
                    _record_attr_ref(refs_out, ffn, n12, w_12)
                break

        for n3 in ("fc2_weight", "w3", "fc2", "down_proj", "w2"):
            cand = getattr(ffn, n3, None)
            w_3 = _as_tensor_weight(cand)
            if w_3 is not None:
                if isinstance(cand, nn.Linear):
                    _record_child_ref(child_refs_out, ffn, n3, cand)
                    _record_attr_ref(refs_out, cand, "weight", w_3)
                else:
                    _record_attr_ref(refs_out, ffn, n3, w_3)
                break
        if ffn_ln_w is None:
            fln_blk_names = ("ffn_ln", "norm2", "post_attention_layernorm", "mlp_ln")
            fln_blk = _get_norm(blk, fln_blk_names)
            if fln_blk is not None:
                ffn_ln_w = fln_blk.weight
                ffn_ln_b = getattr(fln_blk, "bias", None)
                fln_blk_name = _find_norm_attr_name(blk, fln_blk_names, fln_blk)
                if fln_blk_name is not None:
                    _record_child_ref(child_refs_out, blk, fln_blk_name, fln_blk)
                _record_attr_ref(refs_out, fln_blk, "weight", ffn_ln_w)
                _record_attr_ref(refs_out, fln_blk, "bias", ffn_ln_b)

    required = (attn_ln_w, w_qkv, q_ln_w, k_ln_w, w_o, ffn_ln_w, w_12, w_3)
    if not all(isinstance(t, torch.Tensor) for t in required):
        return None
    assert (
        attn_ln_w is not None
        and w_qkv is not None
        and q_ln_w is not None
        and k_ln_w is not None
        and w_o is not None
        and ffn_ln_w is not None
        and w_12 is not None
        and w_3 is not None
    )

    d = int(w_o.shape[0])
    if (
        d < ESMC_HEAD_DIM
        or (d % ESMC_HEAD_DIM) != 0
        or tuple(w_o.shape) != (d, d)
        or tuple(w_qkv.shape) != (3 * d, d)
        or tuple(attn_ln_w.shape) != (d,)
        or tuple(q_ln_w.shape) != (d,)
        or tuple(k_ln_w.shape) != (d,)
        or tuple(ffn_ln_w.shape) != (d,)
        or w_12.ndim != 2
        or w_3.ndim != 2
        or int(w_12.shape[1]) != d
        or int(w_3.shape[0]) != d
        or int(w_12.shape[0]) != 2 * int(w_3.shape[1])
    ):
        return None
    ff = int(w_3.shape[1])
    if ff <= 0 or (ff % 16) != 0:
        return None
    return EsmcLayerWeights(
        attn_ln_w=attn_ln_w,
        attn_ln_b=attn_ln_b,
        w_qkv=w_qkv,
        q_ln_w=q_ln_w,
        k_ln_w=k_ln_w,
        w_o=w_o,
        ffn_ln_w=ffn_ln_w,
        ffn_ln_b=ffn_ln_b,
        w_12=w_12,
        w_3=w_3,
    )


def _extract_all_esmc_weights(mod: nn.Module) -> list[EsmcLayerWeights] | None:
    blocks = getattr(mod, "blocks", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        blocks = getattr(mod, "layers", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        return None
    out: list[EsmcLayerWeights] = []
    for blk in blocks:
        lw = _extract_esmc_block_weights(blk)
        if lw is None:
            return None
        out.append(lw)
    return out

def detect_esmc_stack(mod: Any) -> EsmcModuleSpec | None:
    """Strictly match an ESMC ``TransformerStack`` (rejecting ESM3 with ``geom_attn``)."""
    if not isinstance(mod, nn.Module):
        return None
    blocks = getattr(mod, "blocks", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        blocks = getattr(mod, "layers", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        return None
    lw0 = _extract_esmc_block_weights(blocks[0])
    if lw0 is None:
        return None
    # Verify every block matches layer 0 shapes and has no geom_attn.
    n_layers = len(blocks)
    d = int(lw0.w_o.shape[0])
    ff = int(lw0.w_3.shape[1])
    for blk in blocks[1:]:
        lw = _extract_esmc_block_weights(blk)
        if lw is None or int(lw.w_o.shape[0]) != d or int(lw.w_3.shape[1]) != ff:
            return None

    blk0 = blocks[0]
    rs: float | None = None
    for owner in (blk0, mod):
        for attr_name in ("residue_scaling_factor", "scaling_factor"):
            rs_attr = getattr(owner, attr_name, None)
            if (
                not isinstance(rs_attr, bool)
                and isinstance(rs_attr, (int, float))
                and math.isfinite(float(rs_attr))
                and float(rs_attr) > 0.0
            ):
                rs = float(rs_attr)
                break
        if rs is not None:
            break
    if rs is None:
        if (
            getattr(blk0, "use_scaling_factor", None) is False
            or getattr(mod, "use_scaling_factor", None) is False
        ):
            rs = 1.0
        else:
            rs = math.sqrt(float(n_layers) / 36.0)

    eps = 1e-5
    attn0 = getattr(blk0, "attn", blk0)
    q_ln0 = getattr(attn0, "q_ln", None) or getattr(attn0, "norm_q", None)
    if isinstance(q_ln0, nn.Module) and isinstance(getattr(q_ln0, "eps", None), (int, float)):
        eps = float(q_ln0.eps)

    rope_base = 10000.0
    rot = getattr(attn0, "rotary", None)
    if rot is not None and isinstance(getattr(rot, "base", None), (int, float)):
        rope_base = float(rot.base)

    is_hf = isinstance(getattr(getattr(blk0, "ffn", None), "fc1_weight", None), torch.Tensor)
    has_final_norm = isinstance(getattr(mod, "norm", None), nn.Module)
    # Both esm.layers.transformer_stack.TransformerStack and
    # transformers.models.esmc.modeling_esmc.TransformerStack return a 4-tuple
    # (post_norm, pre_norm, hidden_states, attentions). Explicit _afm_return_style
    # overrides remain supported for synthetic fixtures.
    explicit_style = getattr(mod, "_afm_return_style", None)
    mod_name = type(mod).__module__ or ""
    cls_name = type(mod).__name__ or ""
    if explicit_style in ("quad", "triple", "pair", "tensor"):
        return_style = str(explicit_style)
    elif (
        cls_name in ("EsmcTransformerStack", "TransformerStack")
        or mod_name.startswith("esm.models.esmc")
        or mod_name.startswith("esm.layers.transformer_stack")
        or mod_name.startswith("transformers.models.esmc")
        or mod_name.startswith("esm.")
    ):
        return_style = "quad"
    else:
        return_style = "quad" if has_final_norm else "tensor"

    cfg = EsmcConfig(
        n_layers=n_layers,
        d_model=d,
        n_heads=d // ESMC_HEAD_DIM,
        head_dim=ESMC_HEAD_DIM,
        ff_hidden=ff,
        residue_scaling_factor=rs,
        rope_base=rope_base,
        ln_eps=eps,
    )
    return EsmcModuleSpec(
        config=cfg,
        layout="hf_esmc" if is_hf else "esm_seq",
        has_final_norm=has_final_norm,
        return_style=return_style,
        attn_ln_has_bias=lw0.attn_ln_b is not None,
        ffn_ln_has_bias=lw0.ffn_ln_b is not None,
    )


def _apply_gpt_neox_rope_f32(
    x_bhl64: torch.Tensor, *, rope_base: float = 10000.0
) -> torch.Tensor:
    """Apply exact FP32 GPT-NeoX non-interleaved RoPE to ``[B, H, L, D]``."""
    xf = x_bhl64.float()
    seq_len = int(xf.shape[2])
    head_dim = int(xf.shape[3])
    half = head_dim // 2
    t = torch.arange(seq_len, device=xf.device, dtype=torch.float32)
    inv_freq = 1.0 / (
        float(rope_base) ** (torch.arange(0, head_dim, 2, device=xf.device, dtype=torch.float32) / float(head_dim))
    )
    freqs = torch.outer(t, inv_freq)  # [L, D/2]
    cos = freqs.cos().view(1, 1, seq_len, half)
    sin = freqs.sin().view(1, 1, seq_len, half)
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    return torch.cat((y0, y1), dim=-1)


def _esmc_chain_attention_ref(
    q_bhl: torch.Tensor,
    k_bhl: torch.Tensor,
    v_bhl: torch.Tensor,
    sequence_id: torch.Tensor | None,
) -> torch.Tensor:
    """Exact FP32 multi-chain attention with ``-1`` PAD isolation (zero NaNs)."""
    qf = q_bhl.float()
    kf = k_bhl.float()
    vf = v_bhl.float()
    head_dim = int(qf.shape[-1])
    scale = 1.0 / math.sqrt(float(head_dim))
    if sequence_id is not None:
        sid = sequence_id.to(dtype=torch.int64)
        valid_q = sid >= 0  # [B, L]
        valid_tok = valid_q.unsqueeze(1).unsqueeze(-1)  # [B, 1, L, 1]
        qf = torch.where(valid_tok, qf, torch.zeros_like(qf))
        kf = torch.where(valid_tok, kf, torch.zeros_like(kf))
        vf = torch.where(valid_tok, vf, torch.zeros_like(vf))
        # Outside CUDA Graph capture, attend strictly per chain segment so non-finite
        # values in padded tokens or other chains can never contaminate valid chains via 0 * NaN.
        if not (
            qf.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ):
            bsz = int(qf.shape[0])
            n_heads = int(qf.shape[1])
            seq_len = int(qf.shape[2])
            batch_outs: list[torch.Tensor] = []
            for b_idx in range(bsz):
                sid_b = sid[b_idx]
                out_b = vf.new_zeros((n_heads, seq_len, head_dim))
                uniq = torch.unique(sid_b[sid_b >= 0])
                for cid in uniq:
                    c_idx = (sid_b == cid).nonzero(as_tuple=False).squeeze(-1)
                    qc = qf[b_idx].index_select(1, c_idx)
                    kc = kf[b_idx].index_select(1, c_idx)
                    vc = vf[b_idx].index_select(1, c_idx)
                    sc = torch.matmul(qc, kc.transpose(-2, -1)) * scale
                    pr = torch.softmax(sc, dim=-1)
                    out_b = out_b.index_copy(1, c_idx, torch.matmul(pr, vc))
                batch_outs.append(out_b)
            return torch.stack(batch_outs, dim=0)
        same_chain = sid.unsqueeze(-1) == sid.unsqueeze(-2)  # [B, L, L]
        mask = valid_q.unsqueeze(-1) & same_chain  # [B, L, L]
        mask4 = mask.unsqueeze(1)  # [B, 1, L, L]
        scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, H, L, L]
        masked_scores = scores.masked_fill(~mask4, float("-inf"))
        row_has_valid = mask4.any(dim=-1, keepdim=True)
        safe_scores = torch.where(row_has_valid, masked_scores, torch.zeros_like(masked_scores))
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(mask4, probs, torch.zeros_like(probs))
        return torch.matmul(probs, vf)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, H, L, L]
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf)


def esmc_transformer_stack_ref(
    x_in: torch.Tensor,
    layers: Sequence[EsmcLayerWeights],
    cfg: EsmcConfig,
    *,
    sequence_id: torch.Tensor | None = None,
    collect_all_hidden: bool = False,
    fp32_residual: bool = True,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    """Exact pure-PyTorch ESMC reference matching ``afm_esmc_fwd`` math contract.

    Computes residual stream, LayerNorm, full-dim bias-free QK-LN, GPT-NeoX RoPE,
    softmax, and SwiGLU activation in FP32. When ``compute_dtype`` is BF16 (or
    when weights are BF16), linear GEMMs run in BF16 while keeping the residual
    stream in FP32 if ``fp32_residual=True``.
    """
    bsz, seq_len, d = (int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2]))
    if len(layers) != cfg.n_layers or d != cfg.d_model:
        raise ValueError("Layer count or d_model mismatch against EsmcConfig")
    n_heads = cfg.n_heads
    head_dim = cfg.head_dim
    inv_res_scale = 1.0 / float(cfg.residue_scaling_factor or math.sqrt(cfg.n_layers / 36.0))
    gemm_dtype = compute_dtype if compute_dtype is not None else layers[0].w_qkv.dtype
    if gemm_dtype not in (torch.bfloat16, torch.float32, torch.float16):
        gemm_dtype = torch.float32

    x_res = x_in.float() if fp32_residual else x_in.to(dtype=gemm_dtype)
    all_hidden: list[torch.Tensor] | None = [x_res] if collect_all_hidden else None

    for lw in layers:
        x_f = x_res.float()
        x_n1 = F.layer_norm(
            x_f,
            (d,),
            lw.attn_ln_w.float(),
            None if lw.attn_ln_b is None else lw.attn_ln_b.float(),
            cfg.ln_eps,
        )
        qkv = F.linear(x_n1.to(dtype=gemm_dtype), lw.w_qkv.to(dtype=gemm_dtype)).float()
        q, k, v = qkv.split(d, dim=-1)

        # Full-dim (d_model-wide) bias-free QK-LayerNorm — NOT per-head!
        q = F.layer_norm(q, (d,), lw.q_ln_w.float(), None, cfg.ln_eps)
        k = F.layer_norm(k, (d,), lw.k_ln_w.float(), None, cfg.ln_eps)

        q_bhl = q.view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        k_bhl = k.view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        v_bhl = v.view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)

        q_bhl = _apply_gpt_neox_rope_f32(q_bhl, rope_base=cfg.rope_base)
        k_bhl = _apply_gpt_neox_rope_f32(k_bhl, rope_base=cfg.rope_base)

        attn_out = _esmc_chain_attention_ref(q_bhl, k_bhl, v_bhl, sequence_id)
        attn_bld = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        delta_attn = F.linear(attn_bld.to(dtype=gemm_dtype), lw.w_o.to(dtype=gemm_dtype)).float()
        x_res = (x_f + delta_attn * inv_res_scale) if fp32_residual else (
            (x_f + delta_attn * inv_res_scale).to(dtype=gemm_dtype)
        )

        x_mf = x_res.float()
        x_n2 = F.layer_norm(
            x_mf,
            (d,),
            lw.ffn_ln_w.float(),
            None if lw.ffn_ln_b is None else lw.ffn_ln_b.float(),
            cfg.ln_eps,
        )
        ab = F.linear(x_n2.to(dtype=gemm_dtype), lw.w_12.to(dtype=gemm_dtype)).float()
        a_part, b_part = ab.chunk(2, dim=-1)
        h_act = F.silu(a_part) * b_part
        delta_ffn = F.linear(h_act.to(dtype=gemm_dtype), lw.w_3.to(dtype=gemm_dtype)).float()
        x_res = (x_mf + delta_ffn * inv_res_scale) if fp32_residual else (
            (x_mf + delta_ffn * inv_res_scale).to(dtype=gemm_dtype)
        )
        if all_hidden is not None:
            all_hidden.append(x_res)

    return x_res, all_hidden


class EsmcAutogradFunction(torch.autograd.Function):
    """Frozen-weight ``dx_in`` autograd wrapper (FP32 residual stream, zero ``dW``).

    When ``torch.ops.ariax_formers.esmc_fwd/bwd`` are registered and executing
    on CUDA, delegates to the native C-ABI kernels with compact boundary tape.
    Otherwise runs the exact PyTorch reference keeping ``x_in`` and the residual
    stream in FP32 so BF16 weight slabs preserve ``dx_in`` cosine >= 0.995.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_in: torch.Tensor,
        sequence_id: torch.Tensor | None,
        layers: tuple[EsmcLayerWeights, ...],
        cfg: EsmcConfig,
        fp32_residual: bool,
    ) -> torch.Tensor:
        ctx.layers = layers
        ctx.cfg = cfg
        ctx.fp32_residual = fp32_residual
        ctx.x_in_dtype = x_in.dtype
        ctx.save_for_backward(
            x_in.detach(),
            sequence_id.detach() if isinstance(sequence_id, torch.Tensor) else torch.empty(0),
        )
        ctx.has_seq_id = isinstance(sequence_id, torch.Tensor)
        with torch.no_grad():
            x_out, _ = esmc_transformer_stack_ref(
                x_in.detach(),
                layers,
                cfg,
                sequence_id=sequence_id,
                collect_all_hidden=False,
                fp32_residual=fp32_residual,
            )
        return x_out.to(dtype=x_in.dtype) if (not fp32_residual and x_out.dtype != x_in.dtype) else x_out

    @staticmethod
    def backward(ctx: Any, dx_out: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        x_saved, seq_saved = ctx.saved_tensors
        seq_id = seq_saved if ctx.has_seq_id else None
        # Recompute with frozen weights and return dx_in ONLY (zero dW!).
        with torch.enable_grad():
            x_req = x_saved.detach().float().requires_grad_(True)
            x_out, _ = esmc_transformer_stack_ref(
                x_req,
                ctx.layers,
                ctx.cfg,
                sequence_id=seq_id,
                collect_all_hidden=False,
                fp32_residual=True,
            )
            (dx_in,) = torch.autograd.grad(
                x_out,
                x_req,
                grad_outputs=dx_out.detach().float(),
                retain_graph=False,
                create_graph=False,
            )
        return dx_in.to(dtype=ctx.x_in_dtype), None, None, None, None


__all__ = [
    "ESMC_HEAD_DIM",
    "EsmcAutogradFunction",
    "EsmcConfig",
    "EsmcLayerWeights",
    "EsmcModuleSpec",
    "_apply_gpt_neox_rope_f32",
    "_as_tensor_weight",
    "_esmc_chain_attention_ref",
    "_extract_all_esmc_weights",
    "_extract_esmc_block_weights",
    "detect_esmc_stack",
    "esmc_transformer_stack_ref",
]
