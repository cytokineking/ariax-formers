# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Unified declarative diffusion & atom-stack adapters for ``ariax-formers``.

Single source of truth shared by ``ariax_formers.torch.convert`` and all
upstream framework plugins (Boltz-2 / Protein-Hunter, Protenix v1/v2,
OpenDDE v1/v2, BoltzGen, Biohub & HuggingFace ESMFold2, OpenFold-3, ProMera-2).

Supported token ``DiffusionTransformer`` layouts:
  - Layout A (**Boltz-2 / Protein-Hunter**): ``layers[*].{adaln, pair_bias_attn,
    output_projection, transition(double-gate)}``, packed ``[1, L, L, depth*H]``
    channels-last precomputed bias, ``multiplicity >= 1``.
  - Layout B (**Protenix v1/v2, OpenDDE v1/v2, OpenFold-3**): asymmetric
    ``C_s=768, C_s_cond=384|512``, ``blocks[*].attention_pair_bias`` with
    ``layernorm_a``/``layernorm_s``, ``conditioned_transition_block``, optional
    stack-level ``layer_norm_z`` (OpenFold-3), optional ``extra_attn_bias``
    (OpenDDE-v2 ``structural_pair_attn_bias``).
  - Layout C (**BoltzGen**): Boltz-2 backbone + double-gated transition +
    optional ``qk_norm`` + optional non-Identity ``post_layer_norm``.
  - Layout D (**Biohub & HF ESMFold2**): ``12x768, C_z=256``; Biohub parallel
    ``attn_blocks`` / ``transition_blocks`` (fused ``kv_proj`` / ``lin_swish``,
    bare ``s_scale`` Parameter, tuple return) AND HF ``layers`` with
    layer-owned AdaLN/gates and ``list[Tensor]`` biases.
  - Layout E (**ProMera-2**): ``12x768``, ``_checkpoint_wrapped_module``,
    ``packed_projection`` (``s_affine``, ``proj_qkvg`` + ``proj_q_bias``,
    swapped ``(value, gate)`` ``input_projection``), optional 3D RoPE.

Supported local atom-stack layouts:
  - **AF3 ``32x128`` windowed ``AtomTransformer``**:
    ``ATOM_KV_NONE`` (Boltz-2 / BoltzGen / ProMera-2),
    ``ATOM_KV_CHAINED`` (Protenix / OpenDDE ``layernorm_kv(layernorm_a(a, s), s)``),
    ``ATOM_KV_PARALLEL`` (OpenFold-3 ``layer_norm_a_q(a, s)`` / ``layer_norm_a_k(a, s)``).
  - **ESMFold2 ``+-64`` SWA + 3D RoPE + 6-way adaLN-Zero atom stack** (Biohub & HF).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
import os
from typing import Any, Mapping

import torch
import torch.nn as nn

from ariax_formers.torch.ops import ModelKind, NormKind, OpFlag

_FALSE_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off", ""})
_TRUE_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def bf16_denoiser_enabled() -> bool:
    """Return ``True`` unless ``AFM_DIFF_STRICT_FP32`` is explicitly truthy."""
    raw = os.environ.get("AFM_DIFF_STRICT_FP32", "").strip().lower()
    return raw not in _TRUE_ENV_VALUES


@dataclass(frozen=True)
class DiffusionDenoiserPolicy:
    """Canonical precision policy for biomolecular diffusion rollouts.

    Invariants:
      - Coordinates, Fourier/noise schedule math, and Kabsch rigid alignment
        remain strictly high-precision (FP32 coords/schedule, FP64 Kabsch SVD).
      - Heavy neural denoiser activations default to BF16 unless
        ``AFM_DIFF_STRICT_FP32=1``.
      - Opt-in ``AFM_PRECISION=fast`` enables MXFP8 strictly on Diffusion FFW
        (``W_up`` / ``W_down``); ``QKVg`` and ``OutProj`` stay BF16 ALWAYS.
    """

    denoiser_dtype: str = "bf16"
    coord_dtype: str = "fp32"
    kabsch_dtype: str = "fp64"
    schedule_dtype: str = "fp32"
    mxfp8_ffw_enabled: bool = False
    mxfp8_qkvg_enabled: bool = False
    mxfp8_out_proj_enabled: bool = False

    def __post_init__(self) -> None:
        if self.denoiser_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported denoiser_dtype={self.denoiser_dtype!r}")
        if self.coord_dtype != "fp32":
            raise ValueError("Diffusion coordinates must remain FP32")
        if self.kabsch_dtype != "fp64":
            raise ValueError("Kabsch 3x3 SVD alignment must remain FP64")
        if self.schedule_dtype != "fp32":
            raise ValueError("EDM noise schedule must remain FP32")
        if self.mxfp8_qkvg_enabled or self.mxfp8_out_proj_enabled:
            raise ValueError(
                "MXFP8 is strictly forbidden on diffusion QKVg and OutProj projections "
                "(FFW-only precision rule)"
            )

    @classmethod
    def from_env(
        cls,
        *,
        mode: str = "auto",
        allow_fp8: bool = False,
    ) -> "DiffusionDenoiserPolicy":
        strict_fp32 = not bf16_denoiser_enabled()
        denoiser_dtype = "fp32" if strict_fp32 else "bf16"
        env_prec = os.environ.get("AFM_PRECISION", "").strip().lower()
        mode_norm = str(mode or "auto").strip().lower()
        want_fast_ffw = (
            (env_prec == "fast" or allow_fp8 or mode_norm in ("fast_mxfp8", "mxfp8"))
            and mode_norm not in ("exact", "strict", "fp32")
            and not strict_fp32
        )
        return cls(
            denoiser_dtype=denoiser_dtype,
            coord_dtype="fp32",
            kabsch_dtype="fp64",
            schedule_dtype="fp32",
            mxfp8_ffw_enabled=bool(want_fast_ffw),
            mxfp8_qkvg_enabled=False,
            mxfp8_out_proj_enabled=False,
        )

    @property
    def target_torch_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.denoiser_dtype == "bf16" else torch.float32

    def op_flags_for(self, base_flags: int = 0) -> int:
        flags = int(base_flags)
        if self.mxfp8_ffw_enabled:
            flags |= int(OpFlag.FAST_MXFP8)
        else:
            flags &= ~int(OpFlag.FAST_MXFP8)
        return flags

    def cast_denoiser_inputs(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.denoiser_dtype != "bf16":
            return tensors
        out: list[torch.Tensor] = []
        for t in tensors:
            if isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.float32:
                out.append(t.to(dtype=torch.bfloat16))
            else:
                out.append(t)
        return tuple(out)


@dataclass(frozen=True)
class UnifiedDiffusionSpec:
    """Normalized structural descriptor for any supported token ``DiffusionTransformer``."""

    layout: str
    n_blocks: int
    c_s: int
    c_s_cond: int
    c_z: int
    h_s: int
    d_s: int
    single_trans_hidden: int
    trans_factor: int
    trans_kind: str
    precomputed_bias: bool
    packed_bias_channels_last: bool
    bias_is_list: bool
    has_q_bias: bool
    has_go_bias: bool
    has_qk_norm: bool
    has_post_lnorm: bool
    has_extra_attn_bias: bool
    has_rope_3d: bool
    swiglu_swap_ab: bool
    stack_level_ln_z: bool
    returns_tuple: bool
    norm_kind: int
    eps_norm: float
    attn_mask_bias: float
    op_flags: int
    layers_attr: str = "layers"
    model_kind: int = int(ModelKind.DIFFUSION)
    extra_meta: dict[str, Any] = field(default_factory=dict)
    has_pair_norm_bias: bool = False


@dataclass(frozen=True)
class UnifiedAtomSpec:
    """Normalized structural descriptor for AF3 ``32x128`` or ESMFold2 ``+-64`` SWA atom stacks."""

    layout: str  # "af3_windowed" | "esmfold2_swa"
    dialect: str
    n_blocks: int
    c_atom: int
    c_atom_cond: int
    c_atompair: int
    h_s: int
    d_s: int
    w_q: int
    w_k: int
    half_window: int
    kv_mode: str  # "none" | "chained" | "parallel" | "swa_self"
    trans_kind: str  # "swiglu" | "double_gated"
    single_trans_hidden: int
    precomputed_bias: bool
    packed_bias_channels_last: bool
    has_qk_norm: bool
    has_post_lnorm: bool
    has_rope_3d: bool
    has_6way_adaln: bool
    has_q_bias: bool
    has_go_bias: bool
    norm_kind: int
    eps_norm: float
    op_flags: int
    attn_mask_bias: float = -1e9
    layers_attr: str = "layers"
    swiglu_swap_ab: bool = False


def repack_boltz2_packed_bias(
    packed_z: torch.Tensor,
    n_blocks: int,
    h_s: int,
    *,
    contiguous: bool = True,
) -> torch.Tensor:
    """Repack channels-last packed pair bias into head-major ``[depth, H, L, L]``.

    Supported input layouts:
      - Token 4D: ``[1, L, L, depth*H]`` -> ``[depth, H, L, L]``
      - Token 4D batched (``B > 1``): ``[B, L, L, depth*H]`` -> ``[B, depth, H, L, L]``
      - Token 3D: ``[L, L, depth*H]`` -> ``[depth, H, L, L]``
      - Atom 5D: ``[1, W, W_q, W_k, depth*H]`` -> ``[depth, W, H, W_q, W_k]``
      - Atom 4D: ``[W, W_q, W_k, depth*H]`` -> ``[depth, W, H, W_q, W_k]``
    """
    nb = int(n_blocks)
    hs = int(h_s)
    expected = nb * hs
    if nb <= 0 or hs <= 0:
        raise ValueError(f"n_blocks and h_s must be positive, got n_blocks={nb}, h_s={hs}")
    if packed_z.shape[-1] != expected:
        raise ValueError(
            f"Expected packed bias last dim == n_blocks * h_s ({expected}), "
            f"got shape {tuple(packed_z.shape)}"
        )

    if packed_z.ndim == 3:
        seq_i, seq_j = int(packed_z.shape[0]), int(packed_z.shape[1])
        out = packed_z.reshape(seq_i, seq_j, nb, hs).permute(2, 3, 0, 1)
    elif packed_z.ndim == 4:
        d0, d1, d2 = int(packed_z.shape[0]), int(packed_z.shape[1]), int(packed_z.shape[2])
        if d1 == d2:
            # Token bias: [B, L, L, depth*H]
            if d0 == 1:
                out = packed_z[0].reshape(d1, d2, nb, hs).permute(2, 3, 0, 1)
            else:
                out = packed_z.reshape(d0, d1, d2, nb, hs).permute(0, 3, 4, 1, 2)
        else:
            # Atom bias: [W, W_q, W_k, depth*H]
            out = packed_z.reshape(d0, d1, d2, nb, hs).permute(3, 0, 4, 1, 2)
    elif packed_z.ndim == 5:
        bsz, nw, wq, wk = (
            int(packed_z.shape[0]),
            int(packed_z.shape[1]),
            int(packed_z.shape[2]),
            int(packed_z.shape[3]),
        )
        if bsz == 1:
            out = packed_z[0].reshape(nw, wq, wk, nb, hs).permute(3, 0, 4, 1, 2)
        else:
            out = packed_z.reshape(bsz, nw, wq, wk, nb, hs).permute(0, 4, 1, 5, 2, 3)
    else:
        raise ValueError(f"Unsupported packed bias rank {packed_z.ndim}, shape={tuple(packed_z.shape)}")

    return out.contiguous() if contiguous else out


# ---------------------------------------------------------------------------
# Internal structural lookup helpers
# ---------------------------------------------------------------------------


def _unwrap_ckpt(mod: nn.Module) -> nn.Module:
    inner = getattr(mod, "_checkpoint_wrapped_module", None)
    return inner if isinstance(inner, nn.Module) else mod


def _get_attr(obj: Any, names: tuple[str, ...]) -> Any:
    if obj is None:
        return None
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _get_sub(obj: Any, names: tuple[str, ...]) -> nn.Module | None:
    if obj is None:
        return None
    for name in names:
        val = getattr(obj, name, None)
        if isinstance(val, nn.Module):
            return val
    return None


def _get_linear(obj: Any, names: tuple[str, ...]) -> nn.Linear | None:
    if obj is None:
        return None
    for name in names:
        val = getattr(obj, name, None)
        if isinstance(val, nn.Linear):
            return val
        if isinstance(val, nn.Sequential) and len(val) >= 1:
            if isinstance(val[0], nn.Linear) and (len(val) == 1 or isinstance(val[1], nn.Sigmoid)):
                return val[0]
    return None


def _get_linear_weight_bias(
    obj: Any,
    names: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    lin = _get_linear(obj, names)
    if lin is not None:
        return lin.weight, lin.bias
    for name in names:
        val = getattr(obj, name, None)
        if isinstance(val, nn.Parameter) and val.ndim == 2:
            return val, None
    return None


def _get_norm(obj: Any, names: tuple[str, ...]) -> nn.Module | None:
    if obj is None:
        return None
    for name in names:
        val = getattr(obj, name, None)
        if isinstance(val, nn.Module) and not isinstance(val, nn.Identity):
            return val
    return None


def _is_rms_norm_mod(norm: nn.Module | None) -> bool:
    if norm is None:
        return False
    cls_low = type(norm).__name__.lower()
    if "rms" in cls_low:
        return True
    if isinstance(norm, nn.LayerNorm) or "layernorm" in cls_low or "layer_norm" in cls_low:
        return False
    if hasattr(norm, "weight") and getattr(norm, "bias", None) is None:
        return True
    return False


def _norm_eps(norm: Any, default: float = 1e-5) -> float:
    if norm is None:
        return float(default)
    for attr in ("eps", "epsilon", "variance_epsilon"):
        val = getattr(norm, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return float(val)
    return float(default)


def _get_norm_weight(norm: nn.Module | None, fallback_dim: int = 0) -> torch.Tensor | None:
    if norm is None:
        return None
    w = getattr(norm, "weight", None)
    if isinstance(w, torch.Tensor):
        return w
    if fallback_dim > 0:
        return None
    return None


def _get_module_layers(mod: nn.Module) -> tuple[str, nn.ModuleList] | None:
    for attr in ("layers", "blocks", "transformer_blocks", "encoder_layers"):
        sub = getattr(mod, attr, None)
        if isinstance(sub, nn.ModuleList) and len(sub) > 0:
            return attr, sub
    return None


def _forward_param_names(mod: nn.Module) -> set[str]:
    try:
        return set(inspect.signature(mod.forward).parameters.keys())
    except (TypeError, ValueError):
        return set()


def _infer_declared_heads(obj: Any, fallback_objs: tuple[Any, ...] = ()) -> int:
    for cur in (obj, *fallback_objs):
        if cur is None:
            continue
        for attr in ("num_heads", "heads", "n_heads", "no_heads", "num_attention_heads"):
            val = getattr(cur, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    return 0


def _is_double_gated_trans(tr: nn.Module | None) -> bool:
    if tr is None:
        return False
    swish_gate = _get_linear(tr, ("swish_gate", "w_swish"))
    a_to_b = _get_linear(tr, ("a_to_b", "w_ab"))
    b_to_a = _get_linear(tr, ("b_to_a", "w_ba"))
    if swish_gate is not None and a_to_b is not None and b_to_a is not None:
        if int(swish_gate.out_features) == 2 * int(a_to_b.out_features):
            return True
    # Also handle nested Sequential(Linear, SwiGLU) pattern used in boltz / boltzgen.
    sg_mod = getattr(tr, "swish_gate", None)
    if isinstance(sg_mod, nn.Sequential) and a_to_b is not None and b_to_a is not None:
        for ch in sg_mod:
            if isinstance(ch, nn.Linear) and int(ch.out_features) == 2 * int(a_to_b.out_features):
                return True
    return False


def _extract_swish_gate_linear(tr: nn.Module) -> nn.Linear | None:
    lin = _get_linear(tr, ("swish_gate", "w_swish"))
    if lin is not None:
        return lin
    sg_mod = getattr(tr, "swish_gate", None)
    if isinstance(sg_mod, nn.Sequential):
        for ch in sg_mod:
            if isinstance(ch, nn.Linear):
                return ch
    return None


def _get_post_lnorm(blk: nn.Module, tr: nn.Module | None = None) -> nn.Module | None:
    for obj in (blk, tr):
        if obj is None:
            continue
        for attr in ("post_lnorm", "post_layer_norm", "s_post_norm", "post_norm"):
            cand = getattr(obj, attr, None)
            if isinstance(cand, nn.Module) and not isinstance(cand, nn.Identity):
                return cand
    return None


def _get_qk_norms(apb: nn.Module) -> tuple[nn.Module | None, nn.Module | None, bool]:
    """Return ``(q_norm, k_norm, has_qk_norm)`` from attention module or nested child."""
    for obj in (apb, getattr(apb, "attention", None), getattr(apb, "self_attn", None), getattr(apb, "mha", None)):
        if obj is None:
            continue
        qn = getattr(obj, "q_norm", None)
        kn = getattr(obj, "k_norm", None)
        use_qk = bool(getattr(obj, "use_qk_norm", False))
        if isinstance(qn, nn.Module) and isinstance(kn, nn.Module):
            return qn, kn, True
        if use_qk:
            return (qn if isinstance(qn, nn.Module) else None), (kn if isinstance(kn, nn.Module) else None), True
    return None, None, False


def _has_rope_3d(mod: nn.Module, blk0: nn.Module | None = None, apb: nn.Module | None = None) -> bool:
    fwd_params = _forward_param_names(mod)
    if any(p in fwd_params for p in ("rope", "rope_cos", "rope_sin", "position_embeddings", "rotary_emb", "cos_sin")):
        return True
    for obj in (mod, blk0, apb):
        if obj is None:
            continue
        if bool(getattr(obj, "use_rope", False)) or bool(getattr(obj, "use_3d_rope", False)):
            return True
        for attr in ("rope", "rotary", "rotary_emb", "rope_3d"):
            if getattr(obj, attr, None) is not None:
                return True
    return False


def _resolve_adaln_generic(
    sub: nn.Module,
    blk: nn.Module | None,
    slot: str,
) -> dict[str, Any] | None:
    """Resolve AF3/Boltz-2/BoltzGen/Protenix/OpenDDE/OpenFold-3/ProMera-2/ESMFold2 AdaLN."""
    adaln_names = (
        ("adaln", "ada_ln", "a_ada_ln", "input_layernorm", "layernorm_a", "norm_a", "condition_norm")
        if slot == "attn"
        else ("adaln", "ada_ln", "c_ada_ln", "post_attention_layernorm", "layernorm_a", "norm_a", "condition_norm")
    )
    blk_adaln_names = (
        ("adaln_1", "adaln_attn", "a_ada_ln", "input_layernorm", "adaln", "ada_ln")
        if slot == "attn"
        else ("adaln_2", "adaln_trans", "adaln_ff", "c_ada_ln", "post_attention_layernorm", "adaln", "ada_ln")
    )
    adaln = _get_sub(sub, adaln_names)
    if adaln is None and blk is not None:
        adaln = _get_sub(blk, blk_adaln_names)
    if adaln is None:
        return None

    og_sub_names = (
        ("output_projection_gate", "output_projection", "output_projection_linear", "out_gate", "output_gate", "og", "proj_og", "linear_og", "linear_a_last", "linear_s", "attn_gate")
        if slot == "attn"
        else ("output_projection_gate", "output_gate", "out_gate", "og", "proj_og", "linear_og", "linear_s", "mlp_gate", "output_projection", "output_projection_linear")
    )
    og_blk_names = (
        ("output_projection", "output_projection_linear", "attn_gate", "out_gate", "og_attn", "attn_og", "attn_out_gate", "output_proj_1", "proj_og_attn", "gate_attn")
        if slot == "attn"
        else ("output_projection_transition", "mlp_gate", "output_gate", "og_trans", "trans_og", "trans_out_gate", "output_proj_2", "proj_og_trans", "gate_trans")
    )

    def _find_og() -> nn.Linear | None:
        lin = _get_linear(sub, og_sub_names)
        if lin is None and blk is not None:
            lin = _get_linear(blk, og_blk_names)
        return lin

    ln_s = _get_norm(
        adaln, ("s_norm", "ln_s", "norm_s", "layer_norm_s", "layernorm_s", "cond_norm", "norm")
    )
    if ln_s is None:
        # Biohub ESMFold2 functional AdaptiveLayerNorm: 1D s_scale + s_gate + s_shift (no ln_s child).
        raw_s_scale = getattr(adaln, "s_scale", None)
        s_gate = _get_linear(adaln, ("s_gate", "gamma", "proj_gamma", "linear_gamma"))
        s_shift = _get_linear(adaln, ("s_shift", "s_bias", "beta", "proj_beta", "linear_beta"))
        if (
            isinstance(raw_s_scale, torch.Tensor)
            and raw_s_scale.ndim == 1
            and getattr(adaln, "s_scale_bias", None) is None
            and s_gate is not None
            and s_shift is not None
            and s_shift.bias is None
            and int(raw_s_scale.numel()) == int(s_gate.in_features) == int(s_shift.in_features)
            and int(s_gate.out_features) == int(s_shift.out_features)
        ):
            og_lin = _find_og()
            if og_lin is None:
                return None
            return {
                "adaln": adaln,
                "ln_s": None,
                "ln_s_w": raw_s_scale,
                "eps": _norm_eps(adaln, 1e-5),
                "gamma_w": s_gate.weight,
                "gamma_b": s_gate.bias,
                "beta_w": s_shift.weight,
                "og": og_lin,
                "packed_s_affine": False,
                "bare_s_scale": True,
            }
        return None
    ln_s_w = getattr(ln_s, "weight", None)
    if not isinstance(ln_s_w, torch.Tensor):
        return None

    packed_s_affine = _get_linear(adaln, ("s_affine",))
    if packed_s_affine is not None:
        # ProMera-2 packed_projection: s_affine(c_s_cond -> 2 * c_s) + optional s_scale_bias[c_s]
        s_scale_bias = getattr(adaln, "s_scale_bias", None)
        gamma_w, beta_w = packed_s_affine.weight.chunk(2, dim=0)
        gamma_b = s_scale_bias if isinstance(s_scale_bias, torch.Tensor) else None
        if gamma_b is None and packed_s_affine.bias is not None:
            gamma_b, _ = packed_s_affine.bias.chunk(2, dim=0)
        og_lin = _find_og()
        if og_lin is None:
            return None
        return {
            "adaln": adaln,
            "ln_s": ln_s,
            "ln_s_w": ln_s_w,
            "eps": _norm_eps(ln_s, 1e-5),
            "gamma_w": gamma_w,
            "gamma_b": gamma_b,
            "beta_w": beta_w,
            "og": og_lin,
            "packed_s_affine": True,
            "bare_s_scale": False,
        }

    # Biohub ESMFold2: bare nn.Parameter s_scale OR standard Linear gamma/s_scale/s_gate/gate_proj
    gamma_lin = _get_linear(
        adaln, ("s_scale", "s_gate", "gamma", "proj_gamma", "linear_gamma", "linear_s", "gate_proj")
    )
    beta_lin = _get_linear(
        adaln,
        ("s_bias", "s_shift", "beta", "proj_beta", "linear_beta", "linear_s_nobias", "linear_nobias_s", "shift_proj"),
    )
    bare_s_scale = False
    gamma_w: torch.Tensor | None = None
    gamma_b: torch.Tensor | None = None
    if gamma_lin is not None:
        gamma_w = gamma_lin.weight
        gamma_b = gamma_lin.bias
    else:
        raw_ss = getattr(adaln, "s_scale", None)
        if isinstance(raw_ss, nn.Parameter) and raw_ss.ndim == 2:
            gamma_w = raw_ss
            raw_sb = getattr(adaln, "s_scale_bias", getattr(adaln, "s_bias_gate", None))
            gamma_b = raw_sb if isinstance(raw_sb, torch.Tensor) else None
            bare_s_scale = True
    if gamma_w is None or beta_lin is None:
        return None
    if beta_lin.bias is not None:
        return None

    og_lin = _find_og()
    if og_lin is None:
        return None
    return {
        "adaln": adaln,
        "ln_s": ln_s,
        "ln_s_w": ln_s_w,
        "eps": _norm_eps(ln_s, 1e-5),
        "gamma_w": gamma_w,
        "gamma_b": gamma_b,
        "beta_w": beta_lin.weight,
        "og": og_lin,
        "packed_s_affine": False,
        "bare_s_scale": bare_s_scale,
    }


def _resolve_apb_qkvgo(apb: nn.Module) -> dict[str, Any] | None:
    """Resolve Q/K/V/G/O weights supporting fused ``kv_proj`` and packed ``proj_qkvg``."""
    attn_inner = _get_sub(apb, ("attention", "self_attn", "mha"))
    search_objs = (apb, attn_inner) if attn_inner is not None else (apb,)

    # Packed QKVG (ProMera-2)
    for obj in search_objs:
        qkvg = _get_linear(obj, ("proj_qkvg", "qkvg_proj"))
        o_lin = _get_linear(obj, ("proj_o", "linear_o", "o_proj", "out_proj", "o"))
        if qkvg is not None and o_lin is not None:
            q_bias = getattr(obj, "proj_q_bias", getattr(obj, "q_bias", None))
            qw, kw, vw, gw = qkvg.weight.chunk(4, dim=0)
            qb = q_bias if isinstance(q_bias, torch.Tensor) else None
            if qb is None and qkvg.bias is not None:
                qb = qkvg.bias.chunk(4, dim=0)[0]
            return {
                "kind": "packed_qkvg",
                "q_w": qw, "q_b": qb,
                "k_w": kw, "k_b": None,
                "v_w": vw, "v_b": None,
                "g_w": gw, "g_b": None,
                "o_w": o_lin.weight, "o_b": o_lin.bias,
                "attn_obj": obj,
            }

    # Fused KV (Biohub ESMFold2)
    for obj in search_objs:
        q_lin = _get_linear(obj, ("q_proj", "proj_q", "linear_q", "q"))
        kv_lin = _get_linear(obj, ("kv_proj", "proj_kv"))
        g_lin = _get_linear(obj, ("g_proj", "proj_g", "linear_g", "gate_proj", "g"))
        o_lin = _get_linear(obj, ("out_proj", "proj_o", "linear_o", "o_proj", "o"))
        if q_lin is not None and kv_lin is not None and g_lin is not None and o_lin is not None:
            kw, vw = kv_lin.weight.chunk(2, dim=0)
            kb, vb = (kv_lin.bias.chunk(2, dim=0) if kv_lin.bias is not None else (None, None))
            return {
                "kind": "fused_kv",
                "q_w": q_lin.weight, "q_b": q_lin.bias,
                "k_w": kw, "k_b": kb,
                "v_w": vw, "v_b": vb,
                "g_w": g_lin.weight, "g_b": g_lin.bias,
                "o_w": o_lin.weight, "o_b": o_lin.bias,
                "attn_obj": obj,
            }

    # Separate Q/K/V/G/O (Boltz-2, BoltzGen, Protenix, OpenDDE, OpenFold-3, HF ESMFold2)
    for obj in search_objs:
        q_lin = _get_linear(obj, ("proj_q", "linear_q", "q_proj", "q"))
        k_lin = _get_linear(obj, ("proj_k", "linear_k", "k_proj", "k"))
        v_lin = _get_linear(obj, ("proj_v", "linear_v", "v_proj", "v"))
        g_lin = _get_linear(obj, ("proj_g", "linear_g", "g_proj", "gate_proj", "g"))
        o_lin = _get_linear(obj, ("proj_o", "linear_o", "o_proj", "out_proj", "o"))
        if None not in (q_lin, k_lin, v_lin, g_lin, o_lin):
            assert q_lin is not None and k_lin is not None and v_lin is not None and g_lin is not None and o_lin is not None
            return {
                "kind": "separate",
                "q_w": q_lin.weight, "q_b": q_lin.bias,
                "k_w": k_lin.weight, "k_b": k_lin.bias,
                "v_w": v_lin.weight, "v_b": v_lin.bias,
                "g_w": g_lin.weight, "g_b": g_lin.bias,
                "o_w": o_lin.weight, "o_b": o_lin.bias,
                "attn_obj": obj,
            }
    return None


def _resolve_trans_weights(tr: nn.Module) -> dict[str, Any] | None:
    """Resolve transition weights across single SwiGLU, fused SwiGLU, ProMera-2, and double-gated."""
    if _is_double_gated_trans(tr):
        sg = _extract_swish_gate_linear(tr)
        ab = _get_linear(tr, ("a_to_b", "w_ab"))
        ba = _get_linear(tr, ("b_to_a", "w_ba"))
        if sg is None or ab is None or ba is None:
            return None
        return {
            "trans_kind": "double_gated",
            "swish_w": sg.weight, "swish_b": sg.bias,
            "ab_w": ab.weight, "ab_b": ab.bias,
            "ba_w": ba.weight, "ba_b": ba.bias,
            "hidden": int(ab.out_features),
            "c_s": int(ab.in_features),
            "swap_ab": False,
        }

    # Separate 3-linear SwiGLU (Protenix, OpenDDE, OpenFold-3)
    wa = _get_linear(tr, ("fc1", "w_a", "linear_a", "proj_a", "linear_nobias_a1", "a1", "a"))
    wb = _get_linear(tr, ("fc2", "w_b", "linear_b", "proj_b", "linear_nobias_a2", "a2", "b"))
    wo = _get_linear(tr, ("fc3", "w_out", "linear_o", "proj_out", "linear_nobias_b", "down_proj", "lin_out", "o", "out"))
    if wa is not None and wb is not None and wo is not None:
        return {
            "trans_kind": "swiglu",
            "a_w": wa.weight, "a_b": wa.bias,
            "b_w": wb.weight, "b_b": wb.bias,
            "o_w": wo.weight, "o_b": wo.bias,
            "hidden": int(wa.out_features),
            "c_s": int(wa.in_features),
            "swap_ab": False,
        }

    # Fused 2-linear SwiGLU (Biohub lin_swish, HF gate_up_proj, ProMera-2 input_projection)
    fused_promera = _get_linear(tr, ("input_projection",))
    fused_std = _get_linear(tr, ("lin_swish", "gate_up_proj", "fc12", "w_ab", "swish_gate"))
    out_lin = _get_linear(tr, ("output_projection", "lin_out", "down_proj", "fc3", "w_out", "linear_o", "proj_out", "b_to_a", "linear_nobias_b", "o", "out"))
    if fused_promera is not None and out_lin is not None:
        a_w, b_w = fused_promera.weight.chunk(2, dim=0)
        a_b, b_b = (fused_promera.bias.chunk(2, dim=0) if fused_promera.bias is not None else (None, None))
        # ProMera-2 input_projection outputs (value, gate) -> set DIFF_SWIGLU_SWAP_AB!
        return {
            "trans_kind": "swiglu",
            "a_w": a_w, "a_b": a_b,
            "b_w": b_w, "b_b": b_b,
            "o_w": out_lin.weight, "o_b": out_lin.bias,
            "hidden": int(fused_promera.out_features) // 2,
            "c_s": int(fused_promera.in_features),
            "swap_ab": True,
        }
    if fused_std is not None and out_lin is not None:
        a_w, b_w = fused_std.weight.chunk(2, dim=0)
        a_b, b_b = (fused_std.bias.chunk(2, dim=0) if fused_std.bias is not None else (None, None))
        return {
            "trans_kind": "swiglu",
            "a_w": a_w, "a_b": a_b,
            "b_w": b_w, "b_b": b_b,
            "o_w": out_lin.weight, "o_b": out_lin.bias,
            "hidden": int(fused_std.out_features) // 2,
            "c_s": int(fused_std.in_features),
            "swap_ab": False,
        }
    return None


def _get_pair_norm_and_proj(
    apb: nn.Module,
    blk: nn.Module | None,
    stack_ln_z: nn.Module | None,
) -> tuple[nn.Module | None, nn.Linear | None]:
    names_ln = ("layernorm_z", "norm_z", "ln_z", "layer_norm_z", "pair_norm")
    names_lin = ("linear_nobias_z", "linear_z", "proj_z", "pair_bias_proj", "z", "b_proj")
    for obj in (apb, getattr(apb, "attention", None), blk):
        if obj is None:
            continue
        z_lin = _get_linear(obj, names_lin)
        ln_z = _get_norm(obj, names_ln)
        if z_lin is not None:
            return (ln_z if ln_z is not None else stack_ln_z), z_lin
    return stack_ln_z, None


# ---------------------------------------------------------------------------
# Public unified detectors
# ---------------------------------------------------------------------------


def detect_unified_diffusion_transformer(mod: nn.Module) -> UnifiedDiffusionSpec | None:
    """Detect all 6 real token ``DiffusionTransformer`` layouts cleanly."""
    if not isinstance(mod, nn.Module):
        return None
    mod_module = str(getattr(type(mod), "__module__", "") or "").lower()
    mod_cls = type(mod).__name__.lower()

    # Layout D1: Biohub ESMFold2 parallel attn_blocks + transition_blocks
    attn_blocks = getattr(mod, "attn_blocks", None)
    trans_blocks = getattr(mod, "transition_blocks", None)
    if (
        isinstance(attn_blocks, nn.ModuleList)
        and isinstance(trans_blocks, nn.ModuleList)
        and len(attn_blocks) > 0
        and len(attn_blocks) == len(trans_blocks)
    ):
        stack_ln_z = _get_norm(mod, ("layer_norm_z", "norm_z", "ln_z", "layernorm_z"))
        c_s = c_z = h_s = d_s = c_s_cond = hidden = 0
        eps_norm = 1e-5
        precomp = has_q_bias = has_go_bias = has_qk_norm = has_post_ln = has_rope = False
        has_pair_norm_bias = False
        norm_kind = int(NormKind.LAYER)
        trans_kind = "swiglu"
        swap_ab = False

        for blk_idx, (raw_a, raw_t) in enumerate(zip(attn_blocks, trans_blocks)):
            apb_i = _unwrap_ckpt(raw_a)
            tr_i = _unwrap_ckpt(raw_t)
            qkvgo_i = _resolve_apb_qkvgo(apb_i)
            a_ad_i = _resolve_adaln_generic(apb_i, None, "attn")
            t_ad_i = _resolve_adaln_generic(tr_i, None, "trans")
            t_w_i = _resolve_trans_weights(tr_i)
            if qkvgo_i is None or a_ad_i is None or t_ad_i is None or t_w_i is None:
                return None
            b_cs = int(qkvgo_i["q_w"].shape[1])
            b_hd = int(qkvgo_i["q_w"].shape[0])
            if b_cs <= 0 or b_hd <= 0 or tuple(qkvgo_i["o_w"].shape) != (b_cs, b_hd):
                return None
            if qkvgo_i["k_b"] is not None or qkvgo_i["v_b"] is not None:
                return None
            b_cond = int(a_ad_i["ln_s_w"].numel())
            if b_cond <= 0 or int(t_ad_i["ln_s_w"].numel()) != b_cond:
                return None
            for ad_i in (a_ad_i, t_ad_i):
                if (
                    tuple(ad_i["gamma_w"].shape) != (b_cs, b_cond)
                    or tuple(ad_i["beta_w"].shape) != (b_cs, b_cond)
                    or tuple(ad_i["og"].weight.shape) != (b_cs, b_cond)
                ):
                    return None
            b_hidden = int(t_w_i["hidden"])
            if b_hidden <= 0 or b_hidden % b_cs != 0:
                return None
            b_eps = float(a_ad_i["eps"])
            if not math.isclose(float(t_ad_i["eps"]), b_eps, rel_tol=1e-6, abs_tol=1e-12):
                return None
            ln_z_i, z_lin_i = _get_pair_norm_and_proj(apb_i, None, stack_ln_z)
            b_precomp = z_lin_i is None
            if not b_precomp:
                assert z_lin_i is not None
                if z_lin_i.bias is not None or int(z_lin_i.in_features) <= 0 or int(z_lin_i.out_features) <= 0:
                    return None
                b_hs = int(z_lin_i.out_features)
                b_cz = int(z_lin_i.in_features)
                if ln_z_i is not None and not math.isclose(_norm_eps(ln_z_i, b_eps), b_eps, rel_tol=1e-6, abs_tol=1e-12):
                    return None
                if ln_z_i is not None and getattr(ln_z_i, "bias", None) is not None:
                    has_pair_norm_bias = True
            else:
                b_cz = 0
                b_hs = _infer_declared_heads(apb_i, (qkvgo_i["attn_obj"],))
                if b_hs <= 0:
                    b_hs = b_hd // 48 if b_hd % 48 == 0 else (b_hd // 32 if b_hd % 32 == 0 else 1)
            if b_hs <= 0 or b_hd % b_hs != 0:
                return None
            b_ds = b_hd // b_hs
            b_q_bias = qkvgo_i["q_b"] is not None
            b_go_bias = (qkvgo_i["g_b"] is not None) or (qkvgo_i["o_b"] is not None)
            if blk_idx == 0:
                c_s, c_z, h_s, d_s, c_s_cond, hidden = b_cs, b_cz, b_hs, b_ds, b_cond, b_hidden
                eps_norm = b_eps
                precomp = b_precomp
                has_q_bias = b_q_bias
                has_go_bias = b_go_bias
                norm_kind = (
                    int(NormKind.RMS)
                    if (a_ad_i["ln_s"] is not None and _is_rms_norm_mod(a_ad_i["ln_s"]))
                    else int(NormKind.LAYER)
                )
                trans_kind = str(t_w_i["trans_kind"])
                swap_ab = bool(t_w_i["swap_ab"])
                _, _, has_qk_norm = _get_qk_norms(apb_i)
                has_post_ln = _get_post_lnorm(tr_i) is not None
                has_rope = _has_rope_3d(mod, None, apb_i)
            elif (
                b_cs != c_s
                or b_cz != c_z
                or b_hs != h_s
                or b_ds != d_s
                or b_cond != c_s_cond
                or b_hidden != hidden
                or b_precomp != precomp
                or b_q_bias != has_q_bias
                or b_go_bias != has_go_bias
                or not math.isclose(b_eps, eps_norm, rel_tol=1e-6, abs_tol=1e-12)
            ):
                return None

        flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
        if precomp:
            flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
        if has_q_bias:
            flags |= int(OpFlag.SINGLE_Q_BIAS)
        if has_go_bias:
            flags |= int(OpFlag.SINGLE_GO_BIAS)
        if has_qk_norm:
            flags |= int(OpFlag.DIFF_QK_NORM)
        if has_post_ln:
            flags |= int(OpFlag.DIFF_POST_LNORM)
        if swap_ab:
            flags |= int(OpFlag.DIFF_SWIGLU_SWAP_AB)
        return UnifiedDiffusionSpec(
            layout="biohub_esmfold2",
            n_blocks=len(attn_blocks),
            c_s=c_s,
            c_s_cond=c_s_cond,
            c_z=c_z,
            h_s=h_s,
            d_s=d_s,
            single_trans_hidden=hidden,
            trans_factor=max(1, hidden // c_s),
            trans_kind=trans_kind,
            precomputed_bias=precomp,
            packed_bias_channels_last=False,
            bias_is_list=precomp,
            has_q_bias=has_q_bias,
            has_go_bias=has_go_bias,
            has_qk_norm=has_qk_norm,
            has_post_lnorm=has_post_ln,
            has_extra_attn_bias=False,
            has_rope_3d=has_rope,
            swiglu_swap_ab=swap_ab,
            stack_level_ln_z=False,
            returns_tuple=True,
            norm_kind=norm_kind,
            eps_norm=eps_norm,
            attn_mask_bias=-1e9,
            op_flags=flags,
            layers_attr="attn_blocks",
            has_pair_norm_bias=has_pair_norm_bias,
        )

    found = _get_module_layers(mod)
    if found is None:
        return None
    layers_attr, layers = found
    blk0 = _unwrap_ckpt(layers[0])

    # Explicitly exclude cross-attention AtomTransformers (handled by detect_unified_atom_transformer).
    apb_probe = _get_sub(blk0, ("attention_pair_bias", "pair_bias_attn", "self_attn", "attn", "attention"))
    if (
        bool(getattr(mod, "cross_attention_mode", False))
        or bool(getattr(blk0, "cross_attention_mode", False))
        or (apb_probe is not None and bool(getattr(apb_probe, "cross_attention_mode", False)))
        or (apb_probe is not None and _get_sub(apb_probe, ("layernorm_kv", "layer_norm_a_k")) is not None)
    ):
        return None

    # Exclude 6-way DiT ESMFold2 SWA atom stacks.
    if _get_linear(blk0, ("adaLN_modulation", "adaln_modulation")) is not None:
        return None

    # Locate attention and transition submodules across Layouts A, B, C, D2 (HF ESMFold2), E (ProMera-2).
    apb = _get_sub(blk0, ("attention_pair_bias", "pair_bias_attn", "self_attn", "attention", "attn"))
    tr = _get_sub(blk0, ("conditioned_transition_block", "conditioned_transition", "transition", "mlp", "ffn", "ff"))
    if apb is None or tr is None:
        return None

    # Reject non-diffusion Pairformer/MSA blocks (which have triangle updates).
    if _get_sub(blk0, ("tri_mul_out", "triangle_multiplication_outgoing", "tm_out", "opm")) is not None:
        return None

    qkvgo = _resolve_apb_qkvgo(apb)
    if qkvgo is None:
        return None
    a_ad = _resolve_adaln_generic(apb, blk0, "attn")
    t_ad = _resolve_adaln_generic(tr, blk0, "trans")
    if a_ad is None or t_ad is None:
        return None
    t_w = _resolve_trans_weights(tr)
    if t_w is None:
        return None

    c_s = int(qkvgo["q_w"].shape[1])
    hd = int(qkvgo["q_w"].shape[0])
    if c_s <= 0 or hd <= 0 or tuple(qkvgo["o_w"].shape) != (c_s, hd):
        return None
    if qkvgo["k_b"] is not None or qkvgo["v_b"] is not None:
        return None

    c_s_cond = int(a_ad["ln_s_w"].numel())
    if c_s_cond <= 0 or int(t_ad["ln_s_w"].numel()) != c_s_cond:
        return None
    for ad in (a_ad, t_ad):
        if tuple(ad["gamma_w"].shape) != (c_s, c_s_cond):
            return None
        if tuple(ad["beta_w"].shape) != (c_s, c_s_cond):
            return None
        if tuple(ad["og"].weight.shape) != (c_s, c_s_cond):
            return None

    stack_ln_z = _get_norm(mod, ("layer_norm_z", "norm_z", "ln_z", "layernorm_z"))
    ln_z, z_lin = _get_pair_norm_and_proj(apb, blk0, stack_ln_z)
    stack_level_ln_z = (z_lin is not None) and (stack_ln_z is not None) and (_get_norm(apb, ("layernorm_z", "norm_z", "ln_z", "layer_norm_z", "pair_norm")) is None)
    precomp = z_lin is None
    declared_h = _infer_declared_heads(apb, (qkvgo["attn_obj"], mod))
    if not precomp and z_lin is not None:
        c_z = int(z_lin.in_features)
        h_s = int(z_lin.out_features)
    else:
        c_z = 0
        h_s = declared_h if declared_h > 0 else (hd // 48 if hd % 48 == 0 else (hd // 32 if hd % 32 == 0 else 1))
    if h_s <= 0 or hd % h_s != 0:
        return None
    d_s = hd // h_s

    trans_kind = str(t_w["trans_kind"])
    hidden = int(t_w["hidden"])
    if hidden <= 0 or hidden % c_s != 0:
        return None
    tf = hidden // c_s

    _, _, has_qk_norm = _get_qk_norms(apb)
    post_ln = _get_post_lnorm(blk0, tr)
    has_post_ln = post_ln is not None
    has_rope = _has_rope_3d(mod, blk0, apb)
    fwd_params = _forward_param_names(mod)
    has_extra_bias = (
        "extra_attn_bias" in fwd_params
        or hasattr(mod, "structural_pair_attn_bias")
        or hasattr(blk0, "structural_pair_attn_bias")
        or "opendde" in mod_module
    )
    bias_is_list = "attention_biases" in fwd_params
    is_hf_ef2 = (
        ("esmfold2" in mod_module or "esmfold2" in mod_cls)
        and (hasattr(blk0, "input_layernorm") or hasattr(blk0, "mlp_gate") or bias_is_list)
    )
    is_promera = (
        "promera" in mod_module
        or bool(a_ad["packed_s_affine"])
        or qkvgo["kind"] == "packed_qkvg"
        or bool(t_w["swap_ab"])
    )
    is_boltz_family = hasattr(blk0, "pair_bias_attn") and not is_promera
    is_boltzgen = (
        "boltzgen" in mod_module
        or (is_boltz_family and (has_qk_norm or has_post_ln))
    )
    packed_bias_cl = bool(precomp and is_boltz_family and not bias_is_list)
    if is_hf_ef2:
        layout = "hf_esmfold2"
        model_kind = int(ModelKind.DIFFUSION)
        attn_mask_bias = -1e9
    elif is_promera:
        layout = "promera2"
        model_kind = int(ModelKind.DIFFUSION)
        attn_mask_bias = -1e9
    elif is_boltzgen:
        layout = "boltzgen"
        model_kind = int(ModelKind.DIFFUSION)
        attn_mask_bias = -1e6
    elif is_boltz_family or "boltz" in mod_module:
        layout = "boltz2"
        model_kind = int(ModelKind.DIFFUSION)
        attn_mask_bias = -1e6
    else:
        layout = "protenix_opendde"
        model_kind = int(ModelKind.DIFFUSION)
        attn_mask_bias = -1e9

    has_q_bias = qkvgo["q_b"] is not None
    has_go_bias = (qkvgo["g_b"] is not None) or (qkvgo["o_b"] is not None)
    norm_kind = int(NormKind.RMS) if _is_rms_norm_mod(a_ad["ln_s"]) else int(NormKind.LAYER)
    flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
    if precomp:
        flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
    if has_q_bias:
        flags |= int(OpFlag.SINGLE_Q_BIAS)
    if has_go_bias:
        flags |= int(OpFlag.SINGLE_GO_BIAS)
    if trans_kind == "double_gated":
        flags |= int(OpFlag.BOLTZGEN_DOUBLE_GATE)
    if has_qk_norm:
        flags |= int(OpFlag.DIFF_QK_NORM)
    if has_post_ln:
        flags |= int(OpFlag.DIFF_POST_LNORM)
    if t_w["swap_ab"]:
        flags |= int(OpFlag.DIFF_SWIGLU_SWAP_AB)

    has_pair_norm_bias = False
    if not precomp:
        for raw_blk in layers:
            blk_i = _unwrap_ckpt(raw_blk)
            apb_i = _get_sub(blk_i, ("attention_pair_bias", "pair_bias_attn", "self_attn", "attention", "attn"))
            if apb_i is None:
                continue
            ln_z_i, _ = _get_pair_norm_and_proj(apb_i, blk_i, stack_ln_z)
            if ln_z_i is not None and getattr(ln_z_i, "bias", None) is not None:
                has_pair_norm_bias = True
                break

    extra_meta: dict[str, Any] = {}
    if packed_bias_cl:
        extra_meta["packed_depth_heads"] = len(layers) * h_s
    if stack_level_ln_z:
        extra_meta["stack_level_ln_z"] = True
    if ln_z is not None:
        extra_meta["ln_z_has_offset"] = getattr(ln_z, "bias", None) is not None

    return UnifiedDiffusionSpec(
        layout=layout,
        n_blocks=len(layers),
        c_s=c_s,
        c_s_cond=c_s_cond,
        c_z=c_z,
        h_s=h_s,
        d_s=d_s,
        single_trans_hidden=hidden,
        trans_factor=tf,
        trans_kind=trans_kind,
        precomputed_bias=precomp,
        packed_bias_channels_last=packed_bias_cl,
        bias_is_list=bias_is_list,
        has_q_bias=has_q_bias,
        has_go_bias=has_go_bias,
        has_qk_norm=has_qk_norm,
        has_post_lnorm=has_post_ln,
        has_extra_attn_bias=has_extra_bias,
        has_rope_3d=has_rope,
        swiglu_swap_ab=bool(t_w["swap_ab"]),
        stack_level_ln_z=stack_level_ln_z,
        returns_tuple=False,
        norm_kind=norm_kind,
        eps_norm=float(a_ad["eps"]),
        attn_mask_bias=attn_mask_bias,
        op_flags=flags,
        layers_attr=layers_attr,
        model_kind=model_kind,
        extra_meta=extra_meta,
        has_pair_norm_bias=has_pair_norm_bias,
    )


def detect_unified_atom_transformer(mod: nn.Module) -> UnifiedAtomSpec | None:
    """Detect AF3 ``32x128`` windowed ``AtomTransformer`` and ESMFold2 ``+-64`` SWA atom stacks."""
    if not isinstance(mod, nn.Module):
        return None
    mod_module = str(getattr(type(mod), "__module__", "") or "").lower()
    mod_cls = type(mod).__name__.lower()

    # Check if module wraps an inner diffusion_transformer (Boltz-2 / BoltzGen / ProMera-2 / Protenix AtomTransformer).
    inner_dt = getattr(mod, "diffusion_transformer", None)
    found = _get_module_layers(mod)
    layers_owner: nn.Module = mod
    if found is None and isinstance(inner_dt, nn.Module):
        found = _get_module_layers(inner_dt)
        layers_owner = inner_dt
    if found is None:
        return None
    layers_attr, layers = found
    blk0 = _unwrap_ckpt(layers[0])

    # ------------------------------------------------------------------
    # Variant 1: ESMFold2 +-64 SWA + 3D RoPE + 6-way DiT adaLN-Zero
    # ------------------------------------------------------------------
    _ADALN6_ATTRS = ("adaLN_modulation", "adaln_modulation", "adaln6", "mod_proj", "mod")
    _UNSUPPORTED_ROPE_STYLES = frozenset({"interleaved", "complex", "alibi", "xpos", "yarn", "sinusoidal"})
    _SUPPORTED_ROPE_STYLES = frozenset({"", "none", "rot_half", "half_d", "full_d", "3d", "neox", "esmfold2", "rope3d"})
    _SUPPORTED_SWIGLU_ORDERS = frozenset({"", "none", "gate_first", "value_first"})

    def _swa_half_window(owner_mod: Any, blk_obj: Any, attn_obj: Any | None) -> int | None:
        win_attr = getattr(owner_mod, "half_window", getattr(blk_obj, "half_window", getattr(attn_obj, "half_window", None)))
        if win_attr is not None:
            if isinstance(win_attr, bool) or not isinstance(win_attr, int) or win_attr <= 0:
                return -1
            return int(win_attr)
        win_size = getattr(owner_mod, "window_size", getattr(blk_obj, "window_size", getattr(attn_obj, "window_size", None)))
        if win_size is not None:
            if isinstance(win_size, (tuple, list)) and len(win_size) == 2:
                lw, rw = win_size
                if (
                    isinstance(lw, bool) or isinstance(rw, bool)
                    or not isinstance(lw, int) or not isinstance(rw, int)
                    or lw != rw
                ):
                    return -1
                return int(lw)
            if isinstance(win_size, bool) or not isinstance(win_size, int) or win_size <= 0:
                return -1
            return int(win_size) // 2 if int(win_size) >= 128 else int(win_size)
        return None

    def _swa_rope_supported(owner_mod: Any, blk_obj: Any, attn_obj: Any) -> bool:
        for obj in (owner_mod, blk_obj, attn_obj):
            for attr in ("rope_style", "rope_convention", "rope_layout", "rope_type"):
                val = getattr(obj, attr, None)
                if val is None:
                    continue
                s_val = str(val).strip().lower()
                if s_val in _UNSUPPORTED_ROPE_STYLES or (s_val and s_val not in _SUPPORTED_ROPE_STYLES):
                    return False
            if bool(getattr(obj, "rope_interleaved", False)):
                return False
        return True

    def _swa_block_spec(blk_obj: nn.Module) -> dict[str, Any] | None:
        mod6_lin = _get_linear(blk_obj, _ADALN6_ATTRS)
        if mod6_lin is None:
            # Accept precomputed 6-way flag when explicitly declared on module/block.
            if not (bool(getattr(blk_obj, "use_ada_ln_zero", False)) or bool(getattr(mod, "use_ada_ln_zero", False))):
                return None
        attn = _get_sub(blk_obj, ("attn", "self_attn", "attention"))
        ffn = _get_sub(blk_obj, ("ffn", "mlp", "transition"))
        if attn is None or ffn is None:
            return None
        if not _swa_rope_supported(mod, blk_obj, attn):
            return None

        qkvg_lin = _get_linear(attn, ("qkvg_proj", "proj_qkvg", "qkvg"))
        qkv_lin = _get_linear(attn, ("qkv_proj", "qkv", "proj_qkv"))
        q_lin = _get_linear(attn, ("q_proj", "proj_q", "linear_q", "q"))
        k_lin = _get_linear(attn, ("k_proj", "proj_k", "linear_k", "k"))
        v_lin = _get_linear(attn, ("v_proj", "proj_v", "linear_v", "v"))
        g_lin = _get_linear(attn, ("g_proj", "proj_g", "linear_g", "gate_proj", "g"))
        o_lin = _get_linear(attn, ("out_proj", "proj_o", "linear_o", "o_proj", "o"))
        if o_lin is None:
            return None
        if qkvg_lin is not None:
            c_atom = int(qkvg_lin.in_features)
            if int(qkvg_lin.out_features) % 4 != 0:
                return None
            hd = int(qkvg_lin.out_features) // 4
            has_q_bias = qkvg_lin.bias is not None
            has_go_bias = (qkvg_lin.bias is not None) or (o_lin.bias is not None)
        elif qkv_lin is not None:
            c_atom = int(qkv_lin.in_features)
            if int(qkv_lin.out_features) % 3 != 0:
                return None
            hd = int(qkv_lin.out_features) // 3
            has_q_bias = qkv_lin.bias is not None
            has_go_bias = (g_lin is not None and g_lin.bias is not None) or (o_lin.bias is not None)
        elif q_lin is not None and k_lin is not None and v_lin is not None:
            c_atom = int(q_lin.in_features)
            hd = int(q_lin.out_features)
            if (
                int(k_lin.in_features) != c_atom or int(k_lin.out_features) != hd
                or int(v_lin.in_features) != c_atom or int(v_lin.out_features) != hd
            ):
                return None
            has_q_bias = q_lin.bias is not None
            has_go_bias = (g_lin is not None and g_lin.bias is not None) or (o_lin.bias is not None)
        else:
            return None
        if c_atom <= 0 or hd <= 0 or int(o_lin.in_features) != hd or int(o_lin.out_features) != c_atom:
            return None
        if g_lin is not None and (int(g_lin.in_features) != c_atom or int(g_lin.out_features) != hd):
            return None
        if mod6_lin is not None and int(mod6_lin.out_features) != 6 * c_atom:
            return None
        if c_atom != hd:
            return None

        h_s = _infer_declared_heads(attn, (mod, blk_obj))
        if h_s <= 0:
            return None
        if hd % h_s != 0:
            return None
        d_s = hd // h_s
        if d_s <= 0 or (d_s % 2) != 0:
            return None

        # Verify gate/up ordering & activation representability.
        act_name = str(getattr(ffn, "activation_name", getattr(ffn, "act_name", getattr(ffn, "swiglu_order", ""))) or "").strip().lower()
        if act_name and act_name not in _SUPPORTED_SWIGLU_ORDERS and act_name not in ("swiglu", "silu", "swish"):
            return None
        t_w = _resolve_trans_weights(ffn)
        if t_w is None or int(t_w["c_s"]) != c_atom or int(t_w["hidden"]) <= 0:
            return None
        if str(t_w["trans_kind"]) not in ("swiglu", "double_gated"):
            return None
        if t_w.get("swap_ab") and getattr(ffn, "_swiglu_order", None) == "ambiguous":
            return None

        # Verify QK-norm convention strictly (both present w/ shape [D], or both absent).
        qn_raw = None
        kn_raw = None
        qk_flag = False
        for qk_obj in (attn, getattr(attn, "attention", None), getattr(attn, "self_attn", None), getattr(attn, "mha", None)):
            if qk_obj is None:
                continue
            cand_q = getattr(qk_obj, "q_norm", None)
            cand_k = getattr(qk_obj, "k_norm", None)
            if cand_q is not None or cand_k is not None:
                qn_raw, kn_raw = cand_q, cand_k
                qk_flag = True
                break
            if bool(getattr(qk_obj, "use_qk_norm", False)) or bool(getattr(qk_obj, "use_qk_rmsnorm", False)):
                qk_flag = True
        if (qn_raw is None) != (kn_raw is None):
            return None
        if qn_raw is not None and kn_raw is not None:
            # Compact CUDA SWA runs parameterless Q/K RMSNorm (no learned scale/bias).
            if not (isinstance(qn_raw, nn.Module) and isinstance(kn_raw, nn.Module)):
                return None
            for nm in (qn_raw, kn_raw):
                nm_cls = type(nm).__name__.lower()
                if isinstance(nm, nn.LayerNorm) or ("layernorm" in nm_cls and "rms" not in nm_cls):
                    return None
                if getattr(nm, "weight", None) is not None or getattr(nm, "bias", None) is not None:
                    return None
                if any(True for _ in nm.parameters()):
                    return None
            has_qk_norm = True
        else:
            has_qk_norm = bool(qk_flag)

        norm_a = _get_norm(blk_obj, ("norm1", "norm_a", "input_layernorm", "ln1"))
        eps = _norm_eps(norm_a if norm_a is not None else attn, 1e-6)
        return {
            "c_atom": c_atom,
            "c_atom_cond": int(mod6_lin.in_features) if mod6_lin is not None else 0,
            "h_s": h_s,
            "d_s": d_s,
            "trans_kind": str(t_w["trans_kind"]),
            "hidden": int(t_w["hidden"]),
            "swap_ab": bool(t_w["swap_ab"]),
            "has_qk_norm": has_qk_norm,
            "has_post_lnorm": _get_post_lnorm(blk_obj, ffn) is not None,
            "has_rope": _has_rope_3d(mod, blk_obj, attn),
            "has_q_bias": has_q_bias,
            "has_go_bias": has_go_bias,
            "eps": eps,
        }

    mod6_lin0 = _get_linear(blk0, _ADALN6_ATTRS)
    win_probe0 = _swa_half_window(mod, blk0, _get_sub(blk0, ("attn", "self_attn", "attention")))
    is_swa_hint = (
        "swa" in mod_cls
        or "swa" in type(blk0).__name__.lower()
        or win_probe0 is not None
        or mod6_lin0 is not None
    )
    if (mod6_lin0 is not None or bool(getattr(blk0, "use_ada_ln_zero", False))) and (
        is_swa_hint or "esmfold2" in mod_module or "esm." in mod_module
    ):
        if win_probe0 != 64:
            return None
        b0 = _swa_block_spec(blk0)
        if b0 is None:
            return None
        for raw_blk in layers[1:]:
            blk_i = _unwrap_ckpt(raw_blk)
            win_i = _swa_half_window(mod, blk_i, _get_sub(blk_i, ("attn", "self_attn", "attention")))
            if win_i is not None and win_i != 64:
                return None
            bi = _swa_block_spec(blk_i)
            if bi is None:
                return None
            if (
                bi["c_atom"] != b0["c_atom"]
                or bi["c_atom_cond"] != b0["c_atom_cond"]
                or bi["h_s"] != b0["h_s"]
                or bi["d_s"] != b0["d_s"]
                or bi["trans_kind"] != b0["trans_kind"]
                or bi["hidden"] != b0["hidden"]
                or bi["swap_ab"] != b0["swap_ab"]
                or bi["has_qk_norm"] != b0["has_qk_norm"]
                or bi["has_q_bias"] != b0["has_q_bias"]
                or bi["has_go_bias"] != b0["has_go_bias"]
                or not math.isclose(bi["eps"], b0["eps"], rel_tol=1e-6, abs_tol=1e-12)
            ):
                return None
        flags = int(OpFlag.ATOM_SWA_ROPE | OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
        if b0["has_qk_norm"]:
            flags |= int(OpFlag.DIFF_QK_NORM)
        if b0["swap_ab"]:
            flags |= int(OpFlag.DIFF_SWIGLU_SWAP_AB)
        dialect = "hf_esmfold2" if ("transformers" in mod_module or hasattr(blk0, "self_attn")) else "biohub_esmfold2"
        return UnifiedAtomSpec(
            layout="esmfold2_swa",
            dialect=dialect,
            n_blocks=len(layers),
            c_atom=b0["c_atom"],
            c_atom_cond=b0["c_atom_cond"],
            c_atompair=0,
            h_s=b0["h_s"],
            d_s=b0["d_s"],
            w_q=0,
            w_k=0,
            half_window=64,
            kv_mode="swa_self",
            trans_kind=b0["trans_kind"],
            single_trans_hidden=b0["hidden"],
            precomputed_bias=False,
            packed_bias_channels_last=False,
            has_qk_norm=bool(b0["has_qk_norm"]),
            has_post_lnorm=bool(b0["has_post_lnorm"]),
            has_rope_3d=bool(b0["has_rope"]),
            has_6way_adaln=True,
            has_q_bias=bool(b0["has_q_bias"]),
            has_go_bias=bool(b0["has_go_bias"]),
            norm_kind=int(NormKind.RMS),
            eps_norm=b0["eps"],
            op_flags=flags,
            attn_mask_bias=-1e9,
            layers_attr=layers_attr,
            swiglu_swap_ab=bool(b0["swap_ab"]),
        )

    # ------------------------------------------------------------------
    # Variant 2: AF3 32x128 windowed AtomTransformer
    # ------------------------------------------------------------------
    apb = _get_sub(blk0, ("attention_pair_bias", "pair_bias_attn", "attention", "attn"))
    tr = _get_sub(blk0, ("conditioned_transition_block", "conditioned_transition", "transition"))
    if apb is None or tr is None:
        return None
    if _get_sub(blk0, ("tri_mul_out", "triangle_multiplication_outgoing", "tm_out", "opm")) is not None:
        return None

    w_q = int(
        getattr(
            mod,
            "atoms_per_window_queries",
            getattr(mod, "n_queries", getattr(mod, "w_q", getattr(layers_owner, "n_queries", 0))),
        )
        or 0
    )
    w_k = int(
        getattr(
            mod,
            "atoms_per_window_keys",
            getattr(mod, "n_keys", getattr(mod, "w_k", getattr(layers_owner, "n_keys", 0))),
        )
        or 0
    )
    has_kv_chained = _get_sub(apb, ("layernorm_kv",)) is not None
    has_kv_parallel = _get_sub(apb, ("layer_norm_a_k", "layernorm_a_k")) is not None
    has_cross_flag = (
        bool(getattr(mod, "cross_attention_mode", False))
        or bool(getattr(layers_owner, "cross_attention_mode", False))
        or bool(getattr(blk0, "cross_attention_mode", False))
        or bool(getattr(apb, "cross_attention_mode", False))
        or bool(getattr(mod, "use_cross_attention", False))
    )
    is_atom_named = "atomtransformer" in mod_cls or "atom_transformer" in mod_cls or "atomencoder" in mod_cls or "atomdecoder" in mod_cls

    # Strict verification: require either explicit window config (w_q, w_k),
    # explicit dual-AdaLN KV module (layernorm_kv / layer_norm_a_k), OR AtomTransformer class name.
    if not (
        (w_q > 0 and w_k > 0)
        or has_kv_chained
        or has_kv_parallel
        or is_atom_named
    ):
        return None
    if has_cross_flag and not (has_kv_chained or has_kv_parallel or (w_q > 0 and w_k > 0)):
        return None

    if w_q <= 0:
        w_q = 32
    if w_k <= 0:
        w_k = 128

    qkvgo = _resolve_apb_qkvgo(apb)
    a_ad = _resolve_adaln_generic(apb, blk0, "attn")
    t_ad = _resolve_adaln_generic(tr, blk0, "trans")
    t_w = _resolve_trans_weights(tr)
    if qkvgo is None or a_ad is None or t_ad is None or t_w is None:
        return None

    c_atom = int(qkvgo["q_w"].shape[1])
    hd = int(qkvgo["q_w"].shape[0])
    c_atom_cond = int(a_ad["ln_s_w"].numel())
    if hd <= 0 or c_atom <= 0 or tuple(qkvgo["o_w"].shape) != (c_atom, hd):
        return None

    ln_z, z_lin = _get_pair_norm_and_proj(apb, blk0, _get_norm(layers_owner, ("layer_norm_z", "norm_z", "ln_z")))
    precomp = z_lin is None
    declared_h = _infer_declared_heads(apb, (qkvgo["attn_obj"], layers_owner, mod))
    if not precomp and z_lin is not None:
        c_ap = int(z_lin.in_features)
        h_s = int(z_lin.out_features)
    else:
        c_ap = 0
        h_s = declared_h if declared_h > 0 else (hd // 36 if hd % 36 == 0 else (hd // 32 if hd % 32 == 0 else 4))
    if h_s <= 0 or hd % h_s != 0:
        return None
    d_s = hd // h_s

    if has_kv_parallel or "openfold3" in mod_module:
        kv_mode = "parallel"
        dialect = "openfold3"
    elif has_kv_chained or ("protenix" in mod_module or "opendde" in mod_module):
        kv_mode = "chained"
        dialect = "protenix_opendde"
    else:
        kv_mode = "none"
        if "promera" in mod_module or d_s == 36:
            dialect = "promera2"
        elif "boltzgen" in mod_module:
            dialect = "boltzgen"
        else:
            dialect = "boltz2"

    trans_kind = str(t_w["trans_kind"])
    _, _, has_qk_norm = _get_qk_norms(apb)
    has_post_ln = _get_post_lnorm(blk0, tr) is not None
    has_rope = _has_rope_3d(mod, blk0, apb)
    has_q_bias = qkvgo["q_b"] is not None
    has_go_bias = (qkvgo["g_b"] is not None) or (qkvgo["o_b"] is not None)
    norm_kind = int(NormKind.RMS) if _is_rms_norm_mod(a_ad["ln_s"]) else int(NormKind.LAYER)
    flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
    if precomp:
        flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
    if has_q_bias:
        flags |= int(OpFlag.SINGLE_Q_BIAS)
    if has_go_bias:
        flags |= int(OpFlag.SINGLE_GO_BIAS)
    if trans_kind == "double_gated":
        flags |= int(OpFlag.BOLTZGEN_DOUBLE_GATE)
    if has_qk_norm:
        flags |= int(OpFlag.DIFF_QK_NORM)
    if has_post_ln:
        flags |= int(OpFlag.DIFF_POST_LNORM)
    if kv_mode == "chained":
        flags |= int(OpFlag.ATOM_KV_CHAINED)
    elif kv_mode == "parallel":
        flags |= int(OpFlag.ATOM_KV_PARALLEL)
    if t_w["swap_ab"]:
        flags |= int(OpFlag.DIFF_SWIGLU_SWAP_AB)

    return UnifiedAtomSpec(
        layout="af3_windowed",
        dialect=dialect,
        n_blocks=len(layers),
        c_atom=c_atom,
        c_atom_cond=c_atom_cond,
        c_atompair=c_ap,
        h_s=h_s,
        d_s=d_s,
        w_q=w_q,
        w_k=w_k,
        half_window=0,
        kv_mode=kv_mode,
        trans_kind=trans_kind,
        single_trans_hidden=int(t_w["hidden"]),
        precomputed_bias=precomp,
        packed_bias_channels_last=bool(precomp and hasattr(blk0, "pair_bias_attn") and dialect in ("boltz2", "boltzgen")),
        has_qk_norm=has_qk_norm,
        has_post_lnorm=has_post_ln,
        has_rope_3d=has_rope,
        has_6way_adaln=False,
        has_q_bias=has_q_bias,
        has_go_bias=has_go_bias,
        norm_kind=norm_kind,
        eps_norm=_norm_eps(a_ad["ln_s"], 1e-5),
        op_flags=flags,
        attn_mask_bias=-1e6 if dialect in ("boltz2", "boltzgen") else -1e9,
        layers_attr=layers_attr,
        swiglu_swap_ab=bool(t_w["swap_ab"]),
    )


# ---------------------------------------------------------------------------
# Unified weight extractors (canonical slab dict format)
# ---------------------------------------------------------------------------


def _put_wb(out: dict[str, torch.Tensor], key: str, w: torch.Tensor, b: torch.Tensor | None) -> None:
    out[f"{key}.w"] = w.detach()
    if b is not None:
        out[f"{key}.b"] = b.detach()


def _put_norm_wb(out: dict[str, torch.Tensor], key: str, norm: nn.Module | None) -> None:
    if norm is None:
        return
    w = getattr(norm, "weight", None)
    b = getattr(norm, "bias", None)
    if isinstance(w, torch.Tensor):
        out[f"{key}.w"] = w.detach()
    if isinstance(b, torch.Tensor):
        out[f"{key}.b"] = b.detach()


def extract_unified_diffusion_weights(
    mod: nn.Module,
    spec: UnifiedDiffusionSpec | None = None,
) -> dict[str, torch.Tensor]:
    """Extract canonical slab weight dict for any of the 6 token DiT layouts."""
    if spec is None:
        spec = detect_unified_diffusion_transformer(mod)
    if spec is None:
        raise ValueError(f"Module {type(mod).__name__} is not a recognized DiffusionTransformer")

    out: dict[str, torch.Tensor] = {}
    if spec.layout == "biohub_esmfold2":
        attn_blocks = getattr(mod, "attn_blocks")
        trans_blocks = getattr(mod, "transition_blocks")
        stack_ln_z = _get_norm(mod, ("layer_norm_z", "norm_z", "ln_z", "layernorm_z"))
        for i, (raw_a, raw_t) in enumerate(zip(attn_blocks, trans_blocks)):
            apb = _unwrap_ckpt(raw_a)
            tr = _unwrap_ckpt(raw_t)
            p = f"b{i}"
            _extract_one_apb_and_trans(out, p, apb, tr, None, stack_ln_z, spec.precomputed_bias)
        return out

    layers = getattr(mod, spec.layers_attr)
    stack_ln_z = None if spec.precomputed_bias else _get_norm(mod, ("layer_norm_z", "norm_z", "ln_z", "layernorm_z"))
    for i, raw_blk in enumerate(layers):
        blk = _unwrap_ckpt(raw_blk)
        apb = _get_sub(blk, ("attention_pair_bias", "pair_bias_attn", "self_attn", "attention", "attn"))
        tr = _get_sub(blk, ("conditioned_transition_block", "conditioned_transition", "transition", "mlp", "ffn", "ff"))
        assert apb is not None and tr is not None
        _extract_one_apb_and_trans(out, f"b{i}", apb, tr, blk, stack_ln_z, spec.precomputed_bias)
    return out


def _extract_one_apb_and_trans(
    out: dict[str, torch.Tensor],
    p: str,
    apb: nn.Module,
    tr: nn.Module,
    blk: nn.Module | None,
    stack_ln_z: nn.Module | None,
    precomputed_bias: bool,
) -> None:
    if not precomputed_bias:
        ln_z, z_lin = _get_pair_norm_and_proj(apb, blk, stack_ln_z)
        _put_norm_wb(out, f"{p}.apb.ln_z", ln_z)
        if z_lin is not None:
            _put_wb(out, f"{p}.apb.z", z_lin.weight, z_lin.bias)

    qkvgo = _resolve_apb_qkvgo(apb)
    assert qkvgo is not None
    _put_wb(out, f"{p}.apb.q", qkvgo["q_w"], qkvgo["q_b"])
    _put_wb(out, f"{p}.apb.k", qkvgo["k_w"], qkvgo["k_b"])
    _put_wb(out, f"{p}.apb.v", qkvgo["v_w"], qkvgo["v_b"])
    _put_wb(out, f"{p}.apb.g", qkvgo["g_w"], qkvgo["g_b"])
    _put_wb(out, f"{p}.apb.o", qkvgo["o_w"], qkvgo["o_b"])

    qn, kn, has_qk = _get_qk_norms(apb)
    if has_qk:
        _put_norm_wb(out, f"{p}.apb.q_norm", qn)
        _put_norm_wb(out, f"{p}.apb.k_norm", kn)

    a_ad = _resolve_adaln_generic(apb, blk, "attn")
    assert a_ad is not None
    out[f"{p}.apb.adaln.ln_s.w"] = a_ad["ln_s_w"].detach()
    _put_wb(out, f"{p}.apb.adaln.gamma", a_ad["gamma_w"], a_ad["gamma_b"])
    out[f"{p}.apb.adaln.beta.w"] = a_ad["beta_w"].detach()
    _put_wb(out, f"{p}.apb.og", a_ad["og"].weight, a_ad["og"].bias)

    t_w = _resolve_trans_weights(tr)
    assert t_w is not None
    if t_w["trans_kind"] == "double_gated":
        _put_wb(out, f"{p}.ct.swish", t_w["swish_w"], t_w["swish_b"])
        _put_wb(out, f"{p}.ct.ab", t_w["ab_w"], t_w["ab_b"])
        _put_wb(out, f"{p}.ct.ba", t_w["ba_w"], t_w["ba_b"])
    else:
        _put_wb(out, f"{p}.ct.a", t_w["a_w"], t_w["a_b"])
        _put_wb(out, f"{p}.ct.b", t_w["b_w"], t_w["b_b"])
        _put_wb(out, f"{p}.ct.o", t_w["o_w"], t_w["o_b"])

    t_ad = _resolve_adaln_generic(tr, blk, "trans")
    assert t_ad is not None
    out[f"{p}.ct.adaln.ln_s.w"] = t_ad["ln_s_w"].detach()
    _put_wb(out, f"{p}.ct.adaln.gamma", t_ad["gamma_w"], t_ad["gamma_b"])
    out[f"{p}.ct.adaln.beta.w"] = t_ad["beta_w"].detach()
    _put_wb(out, f"{p}.ct.og", t_ad["og"].weight, t_ad["og"].bias)

    post_ln = _get_post_lnorm(blk if blk is not None else tr, tr)
    if post_ln is not None:
        _put_norm_wb(out, f"{p}.ct.post_ln", post_ln)


def extract_unified_atom_weights(
    mod: nn.Module,
    spec: UnifiedAtomSpec | None = None,
) -> dict[str, torch.Tensor]:
    """Extract canonical slab weight dict for AF3 ``32x128`` or ESMFold2 ``+-64`` SWA atom stacks."""
    if spec is None:
        spec = detect_unified_atom_transformer(mod)
    if spec is None:
        raise ValueError(f"Module {type(mod).__name__} is not a recognized AtomTransformer")

    inner_dt = getattr(mod, "diffusion_transformer", None)
    owner = inner_dt if (getattr(mod, spec.layers_attr, None) is None and isinstance(inner_dt, nn.Module)) else mod
    layers = getattr(owner, spec.layers_attr)
    out: dict[str, torch.Tensor] = {}

    if spec.layout == "esmfold2_swa":
        for i, raw_blk in enumerate(layers):
            blk = _unwrap_ckpt(raw_blk)
            p = f"b{i}"
            mod6 = _get_linear(blk, ("adaLN_modulation", "adaln_modulation", "adaln6", "mod_proj", "mod"))
            if mod6 is not None:
                _put_wb(out, f"{p}.adaln6", mod6.weight, mod6.bias)
            attn = _get_sub(blk, ("attn", "self_attn", "attention"))
            ffn = _get_sub(blk, ("ffn", "mlp", "transition"))
            assert attn is not None and ffn is not None
            qkvg = _get_linear(attn, ("qkvg_proj", "proj_qkvg", "qkvg"))
            qkv = _get_linear(attn, ("qkv_proj", "qkv", "proj_qkv"))
            if qkvg is not None:
                qw, kw, vw, gw = qkvg.weight.chunk(4, dim=0)
                qb, kb, vb, gb = (qkvg.bias.chunk(4, dim=0) if qkvg.bias is not None else (None, None, None, None))
                _put_wb(out, f"{p}.apb.q", qw, qb)
                _put_wb(out, f"{p}.apb.k", kw, kb)
                _put_wb(out, f"{p}.apb.v", vw, vb)
                _put_wb(out, f"{p}.apb.g", gw, gb)
            elif qkv is not None:
                qw, kw, vw = qkv.weight.chunk(3, dim=0)
                qb, kb, vb = (qkv.bias.chunk(3, dim=0) if qkv.bias is not None else (None, None, None))
                _put_wb(out, f"{p}.apb.q", qw, qb)
                _put_wb(out, f"{p}.apb.k", kw, kb)
                _put_wb(out, f"{p}.apb.v", vw, vb)
            else:
                q_lin = _get_linear(attn, ("q_proj", "proj_q", "linear_q", "q"))
                k_lin = _get_linear(attn, ("k_proj", "proj_k", "linear_k", "k"))
                v_lin = _get_linear(attn, ("v_proj", "proj_v", "linear_v", "v"))
                assert q_lin is not None and k_lin is not None and v_lin is not None
                _put_wb(out, f"{p}.apb.q", q_lin.weight, q_lin.bias)
                _put_wb(out, f"{p}.apb.k", k_lin.weight, k_lin.bias)
                _put_wb(out, f"{p}.apb.v", v_lin.weight, v_lin.bias)
            g_lin = _get_linear(attn, ("g_proj", "proj_g", "linear_g", "gate_proj", "g"))
            if qkvg is None and g_lin is not None:
                _put_wb(out, f"{p}.apb.g", g_lin.weight, g_lin.bias)
            o_lin = _get_linear(attn, ("out_proj", "proj_o", "linear_o", "o_proj", "o"))
            assert o_lin is not None
            _put_wb(out, f"{p}.apb.o", o_lin.weight, o_lin.bias)
            qn, kn, has_qk = _get_qk_norms(attn)
            if has_qk:
                _put_norm_wb(out, f"{p}.apb.q_norm", qn)
                _put_norm_wb(out, f"{p}.apb.k_norm", kn)
            t_w = _resolve_trans_weights(ffn)
            assert t_w is not None
            if t_w["trans_kind"] == "double_gated":
                _put_wb(out, f"{p}.ct.swish", t_w["swish_w"], t_w["swish_b"])
                _put_wb(out, f"{p}.ct.ab", t_w["ab_w"], t_w["ab_b"])
                _put_wb(out, f"{p}.ct.ba", t_w["ba_w"], t_w["ba_b"])
            else:
                _put_wb(out, f"{p}.ct.a", t_w["a_w"], t_w["a_b"])
                _put_wb(out, f"{p}.ct.b", t_w["b_w"], t_w["b_b"])
                _put_wb(out, f"{p}.ct.o", t_w["o_w"], t_w["o_b"])
        return out

    stack_ln_z = None if spec.precomputed_bias else _get_norm(owner, ("layer_norm_z", "norm_z", "ln_z", "layernorm_z"))
    for i, raw_blk in enumerate(layers):
        blk = _unwrap_ckpt(raw_blk)
        p = f"b{i}"
        apb = _get_sub(blk, ("attention_pair_bias", "pair_bias_attn", "attention", "attn"))
        tr = _get_sub(blk, ("conditioned_transition_block", "conditioned_transition", "transition"))
        assert apb is not None and tr is not None
        _extract_one_apb_and_trans(out, p, apb, tr, blk, stack_ln_z, spec.precomputed_bias)
        kv_ad = _get_sub(apb, ("layernorm_kv", "layer_norm_a_k", "layernorm_a_k"))
        if kv_ad is not None:
            kv_ln_s = _get_norm(kv_ad, ("s_norm", "ln_s", "norm_s", "layer_norm_s", "layernorm_s", "norm"))
            kv_g = _get_linear(kv_ad, ("s_scale", "gamma", "proj_gamma", "linear_gamma", "linear_s"))
            kv_b = _get_linear(kv_ad, ("s_bias", "beta", "proj_beta", "linear_beta", "linear_s_nobias", "linear_nobias_s"))
            if kv_ln_s is not None and getattr(kv_ln_s, "weight", None) is not None:
                out[f"{p}.apb.adaln_kv.ln_s.w"] = kv_ln_s.weight.detach()
            if kv_g is not None:
                _put_wb(out, f"{p}.apb.adaln_kv.gamma", kv_g.weight, kv_g.bias)
            if kv_b is not None:
                out[f"{p}.apb.adaln_kv.beta.w"] = kv_b.weight.detach()
    return out


__all__ = [
    "DiffusionDenoiserPolicy",
    "UnifiedAtomSpec",
    "UnifiedDiffusionSpec",
    "bf16_denoiser_enabled",
    "detect_unified_atom_transformer",
    "detect_unified_diffusion_transformer",
    "extract_unified_atom_weights",
    "extract_unified_diffusion_weights",
    "repack_boltz2_packed_bias",
]
