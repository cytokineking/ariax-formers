# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Reversible Layer-2 neural-network plugin for **ProMera-2**.

Covers ProMera-2 components:
  - ``ESMC-6B`` language-model trunk (delegated to ``ariax_formers.plugins.esmc``).
  - ``promera2.model.trunk:PairformerModule`` (Layer-2 ``pair_only_fwd`` adapter,
    ``SKIP_TRIATTN | TRANS_SWIGLU``, gate-first ``fc12``/``fc3`` packed SwiGLU).
  - ``TokenDiT`` (``D=48`` 3D Axial RoPE, 8 pairs/axis, swapped SwiGLU — declined).
  - ``AtomWindowAttn`` (``D=36`` 3D Axial RoPE, 6 pairs/axis — declined).
  - ``MSAModule`` (checkpoint-wrapped ``SKIP_TRIATTN`` MSA — declined).
  - All ``promera`` v1 modules (declined).

Provides exact FP32 autograd-differentiable :func:`axial_rope3d_apply` matching
``afm_eco_axial_rope3d_{fwd,bwd}`` and :func:`verify_rope3d_bias_parity`.
Zero eager ``torch`` / ``jax`` / ``numpy`` imports at module load time.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib
import sys
import threading
from typing import Any
import weakref

from ariax_formers.core.contract import (
    is_verify_declined,
    maybe_verify_output,
    record_decline,
    record_dispatch,
)
from ariax_formers.core.env import native_trunk_enabled, package_uses_explicit_api
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    patch_instance_method,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    check_plugin_backend_eligibility,
    register_plugin,
)

PLUGIN_NAME = "promera2"
_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("promera2.model.model", "Promera2"),
    ("promera2.model.trunk", "PairformerModule"),
    ("promera2.model.trunk", "MSAModule"),
    ("promera2.model.transformers", "DiffusionTransformer"),
    ("promera2.model.transformers", "AtomTransformer"),
    ("promera.model.trunk", "PairformerModule"),
    ("promera.model.trunk", "MSAModule"),
    ("promera.model.transformers", "DiffusionTransformer"),
    ("promera.model.transformers", "AtomTransformer"),
)

_STATE_LOCK = threading.RLock()
_SEEN_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_CONVERTED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SHIMMED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SLAB_OWNERS: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass(frozen=True)
class _ProMera2PairformerSpec:
    """Verified structural spec for ``promera2.model.trunk:PairformerModule``."""

    n_blocks: int
    c_z: int
    c_z_mid: int
    pair_trans_hidden: int
    trans_factor: int
    op_flags: int
    norm_has_offset: bool
    eps_norm: float
    bf16_state: bool | None
    all_fused_residual: bool


def _explicit_api_opted_out(target: Any) -> bool:
    if bool(getattr(target, "__ariax_formers_explicit_api__", False)):
        return True
    cls = target if isinstance(target, type) else type(target)
    if bool(getattr(cls, "__ariax_formers_explicit_api__", False)):
        return True
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls_mod and package_uses_explicit_api(cls_mod):
        return True
    for pkg in ("promera2", "promera"):
        if package_uses_explicit_api(pkg):
            return True
    return False


def _backend_ok(strict: bool = False) -> PatchResult | None:
    return check_plugin_backend_eligibility(PLUGIN_NAME, strict=strict)


def _has_live_hooks(mod: Any) -> bool:
    modules_fn = getattr(mod, "modules", None)
    seq = modules_fn() if callable(modules_fn) else (mod,)
    for sub in seq:
        for attr in (
            "_forward_hooks",
            "_forward_pre_hooks",
            "_backward_hooks",
            "_full_backward_hooks",
            "_full_backward_pre_hooks",
        ):
            if getattr(sub, attr, None):
                return True
    return False


def _requires_grad_active(mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    torch = sys.modules.get("torch")
    if torch is not None and not torch.is_grad_enabled():
        return False
    params_fn = getattr(mod, "parameters", None)
    if callable(params_fn):
        for p in params_fn():
            if getattr(p, "requires_grad", False):
                return True
    for v in (*args, *kwargs.values()):
        if getattr(v, "requires_grad", False):
            return True
    return False


def _unwrap_ckpt(blk: Any) -> Any:
    return getattr(blk, "_checkpoint_wrapped_module", blk)


def _get_layers(mod: Any) -> Any | None:
    for attr in ("layers", "blocks", "transformer_blocks"):
        seq = getattr(mod, attr, None)
        if seq is not None and hasattr(seq, "__len__") and len(seq) > 0:
            return seq
    return None


def axial_rope3d_apply(
    x: Any,
    coords: Any,
    inv_freq: Any | None = None,
    *,
    rope_base: float = 10000.0,
    pad_to_48: bool = False,
    interleaved: bool = False,
) -> Any:
    """Apply exact FP32 3D Axial RoPE for ``D=36`` (optionally padded to ``48``) or ``D=48``."""
    import torch

    if x.ndim != 4 or coords.ndim != 3 or int(coords.shape[-1]) != 3:
        raise ValueError(f"Expected x [B,N,H,D] and coords [B,N,3], got {tuple(x.shape)} / {tuple(coords.shape)}")
    d_in = int(x.shape[-1])
    if d_in not in (36, 48):
        raise ValueError(f"Unsupported 3D Axial RoPE head_dim={d_in}; expected 36 or 48")
    if pad_to_48 and d_in not in (36, 48):
        raise ValueError(f"pad_to_48 only supported for head_dim=36/48, got {d_in}")

    pairs = d_in // 6
    axis_dim = 2 * pairs
    orig_dtype = x.dtype
    cdtype = torch.float64 if (x.dtype == torch.float64 or coords.dtype == torch.float64) else torch.float32
    xf = x.to(cdtype)
    cf = coords.to(cdtype)
    if inv_freq is None:
        exp = torch.arange(pairs, device=x.device, dtype=cdtype) * (2.0 / float(axis_dim))
        freqs = 1.0 / (float(rope_base) ** exp)
    else:
        freqs = inv_freq.to(cdtype).reshape(pairs)

    axis_chunks = []
    for ax in range(3):
        sl = xf[..., ax * axis_dim : (ax + 1) * axis_dim]
        theta = cf[..., ax : ax + 1].unsqueeze(-1) * freqs.view(1, 1, 1, pairs)
        co = torch.cos(theta)
        si = torch.sin(theta)
        if interleaved:
            x0 = sl[..., 0::2]
            x1 = sl[..., 1::2]
            y0 = x0 * co - x1 * si
            y1 = x0 * si + x1 * co
            axis_chunks.append(torch.stack((y0, y1), dim=-1).reshape(*x.shape[:-1], axis_dim))
        else:
            x0 = sl[..., :pairs]
            x1 = sl[..., pairs:]
            y0 = x0 * co - x1 * si
            y1 = x0 * si + x1 * co
            axis_chunks.append(torch.cat((y0, y1), dim=-1))

    out = torch.cat(axis_chunks, dim=-1)
    if pad_to_48 and d_in == 36:
        pad = torch.zeros((*x.shape[:-1], 12), dtype=out.dtype, device=out.device)
        out = torch.cat((out, pad), dim=-1)
    return out.to(orig_dtype)


def verify_rope3d_bias_parity(
    ref_out: Any,
    cand_out: Any,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> tuple[bool, str]:
    """Verify finite exact parity between reference and candidate 3D Axial RoPE outputs."""
    import torch

    if tuple(ref_out.shape) != tuple(cand_out.shape):
        return False, f"shape_mismatch:{tuple(ref_out.shape)}!={tuple(cand_out.shape)}"
    rf = ref_out.detach().float()
    cf = cand_out.detach().float()
    if not bool(torch.isfinite(rf).all().item()) or not bool(torch.isfinite(cf).all().item()):
        return False, "non_finite"
    diff = (rf - cf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = float(rf.norm().item())
    rel_l2 = float(diff.norm().item()) / denom if denom > 0.0 else max_abs
    if max_abs <= atol or rel_l2 <= rtol:
        return True, "ok"
    return False, f"parity_fail:max_abs={max_abs:.3e},rel_l2={rel_l2:.3e}"


def detect_promera2_dialect(mod: Any) -> str | None:
    """Structurally detect a ProMera-2 / ProMera v1 module dialect."""
    layers = _get_layers(mod)
    if layers is None:
        return None
    blk0 = _unwrap_ckpt(layers[0])
    cls_mod = getattr(type(mod), "__module__", "") or ""
    if any(hasattr(blk0, a) for a in ("outer_product_mean", "opm")) and any(
        hasattr(blk0, a) for a in ("pair_weighted_averaging", "msa_att_row", "pwa")
    ):
        if cls_mod.startswith("promera."):
            return "promera_v1_msa"
        return "msa_module"
    if hasattr(blk0, "tri_mul_out") and hasattr(blk0, "tri_mul_in"):
        if cls_mod.startswith("promera.") or hasattr(blk0, "no_update_s"):
            return "promera_v1_pairformer"
        if (
            (not hasattr(blk0, "tri_att_start") and not hasattr(blk0, "tri_att_end"))
            or getattr(blk0, "fused_residual", False)
            or getattr(blk0, "fused_triangle_epilogue", False)
            or getattr(mod, "bf16_state", None) is not None
        ):
            return "promera2_skip_triattn_pairformer"
        return "pairformer"
    head_dim = getattr(mod, "head_dim", getattr(blk0, "head_dim", None))
    if getattr(mod, "use_rope_3d", False) or getattr(blk0, "use_rope_3d", False):
        if head_dim == 36:
            return "atom_window_rope36"
        if head_dim == 48:
            return "token_dit_rope48"
    if head_dim == 36 and (hasattr(mod, "w_q") or hasattr(blk0, "window_attn")):
        return "atom_window_rope36"
    if hasattr(blk0, "packed_projection") or hasattr(getattr(blk0, "transition", None), "input_projection"):
        if head_dim == 36:
            return "atom_window_rope36"
        return "token_dit_rope48"
    if hasattr(getattr(blk0, "transition", None), "swish_gate"):
        return "promera_v1_double_gated_dit"
    if hasattr(blk0, "attn") and hasattr(blk0, "ffn") and getattr(mod, "embed_dim", 0) >= 2048:
        return "esmc_6b"
    return None


def _norm_eps_and_offset(ln: Any) -> tuple[float, bool] | None:
    if ln is None or getattr(ln, "weight", None) is None:
        return None
    eps_raw = getattr(ln, "eps", 1e-5)
    if not isinstance(eps_raw, (int, float)) or isinstance(eps_raw, bool) or float(eps_raw) <= 0.0:
        return None
    return float(eps_raw), getattr(ln, "bias", None) is not None


def _resolve_promera2_transition(tz: Any) -> tuple[str, dict[str, Any], int, float, bool] | None:
    """Resolve upstream ProMera-2 ``Transition`` (handles ``fused_silu_mul``)."""
    from ariax_formers.plugins.boltz2 import _get_linear, _get_norm

    if tz is None:
        return None
    ln = _get_norm(tz, ("norm", "layer_norm", "ln"))
    n_info = _norm_eps_and_offset(ln)
    if n_info is None:
        return None
    packed_flag = getattr(tz, "packed_projection", None)
    fc12 = _get_linear(tz, ("fc12",))
    fc1 = _get_linear(tz, ("fc1",))
    fc2 = _get_linear(tz, ("fc2",))
    fc3 = _get_linear(tz, ("fc3",))
    if fc3 is None or getattr(fc3, "bias", None) is not None:
        return None

    # Upstream ProMera-2 Transition: activation, multiplier = self.fc12(x).chunk(2, dim=-1);
    # hidden = fused_silu_mul(activation, multiplier) -> gate-first.
    if packed_flag is True or (packed_flag is None and fc12 is not None):
        if fc12 is None or fc1 is not None or fc2 is not None:
            return None
        if getattr(fc12, "bias", None) is not None:
            return None
        h = int(fc3.in_features)
        c = int(fc3.out_features)
        if int(fc12.in_features) != c or int(fc12.out_features) != 2 * h:
            return None
        return "packed", {"ln": ln, "fc12": fc12, "fc3": fc3}, h, n_info[0], n_info[1]

    if packed_flag is False or (packed_flag is None and fc1 is not None and fc2 is not None):
        if fc1 is None or fc2 is None or fc12 is not None:
            return None
        if getattr(fc1, "bias", None) is not None or getattr(fc2, "bias", None) is not None:
            return None
        h = int(fc3.in_features)
        c = int(fc3.out_features)
        if int(fc1.in_features) != c or int(fc2.in_features) != c:
            return None
        if int(fc1.out_features) != h or int(fc2.out_features) != h:
            return None
        return "split", {"ln": ln, "fc1": fc1, "fc2": fc2, "fc3": fc3}, h, n_info[0], n_info[1]

    return None


def _inspect_promera2_trimul(tm: Any, *, expected_dir: str) -> tuple[int, int, float, bool] | None:
    from ariax_formers.plugins.boltz2 import _get_linear, _get_norm

    if tm is None:
        return None
    d_attr = getattr(tm, "direction", None)
    if d_attr is not None and str(d_attr) != expected_dir:
        return None
    ln_in = _get_norm(tm, ("norm_in", "layer_norm_in", "ln_in"))
    ln_out = _get_norm(tm, ("norm_out", "layer_norm_out", "ln_out"))
    ni = _norm_eps_and_offset(ln_in)
    no = _norm_eps_and_offset(ln_out)
    if ni is None or no is None or ni != no:
        return None

    p_in = _get_linear(tm, ("p_in", "proj_p", "linear_ab_p"))
    g_in = _get_linear(tm, ("g_in", "proj_g", "linear_ab_g"))
    if p_in is not None and g_in is not None:
        c_in = int(p_in.in_features)
        if int(p_in.out_features) % 2 != 0:
            return None
        c_mid = int(p_in.out_features) // 2
        if int(g_in.in_features) != c_in or int(g_in.out_features) != 2 * c_mid:
            return None
    else:
        pa = _get_linear(tm, ("proj_a_in", "linear_a_p", "a_proj", "pa"))
        pb = _get_linear(tm, ("proj_b_in", "linear_b_p", "b_proj", "pb"))
        ga = _get_linear(tm, ("proj_a_gate", "linear_a_g", "a_gate", "ga"))
        gb = _get_linear(tm, ("proj_b_gate", "linear_b_g", "b_gate", "gb"))
        if any(x is None for x in (pa, pb, ga, gb)):
            return None
        c_in = int(pa.in_features)
        c_mid = int(pa.out_features)
        if any(int(x.in_features) != c_in or int(x.out_features) != c_mid for x in (pb, ga, gb)):
            return None

    p_out = _get_linear(tm, ("p_out", "proj_out", "linear_z", "proj_emit", "o"))
    g_out = _get_linear(tm, ("g_out", "proj_out_gate", "linear_g", "proj_gate", "go"))
    if p_out is None or g_out is None:
        return None
    if int(p_out.in_features) != c_mid or int(p_out.out_features) != c_in:
        return None
    if int(g_out.in_features) != c_in or int(g_out.out_features) != c_in:
        return None
    return c_in, c_mid, ni[0], ni[1]


def _inspect_promera2_pairformer(mod: Any) -> tuple[_ProMera2PairformerSpec | None, str]:
    from ariax_formers.plugins.boltz2 import _detect_bias_flags, _infer_trans_factor
    from ariax_formers.torch.ops import OpFlag

    cls_mod = getattr(type(mod), "__module__", "") or ""
    if cls_mod.startswith("promera."):
        return None, "promera_v1_awaiting_wave2_adapter"
    if bool(getattr(mod, "post_layer_norm", False)):
        return None, "post_layer_norm_unsupported"
    layers = _get_layers(mod)
    if layers is None:
        return None, "missing_layers"

    spec0: tuple[int, int, int, float, bool] | None = None
    all_fused_residual = True
    for idx, raw_blk in enumerate(layers):
        blk = _unwrap_ckpt(raw_blk)
        if getattr(raw_blk, "training", False) or getattr(blk, "training", False):
            return None, "training_mode"
        if hasattr(blk, "no_update_s"):
            return None, "promera_v1_awaiting_wave2_adapter"
        if any(
            getattr(blk, a, None) is not None
            for a in (
                "tri_att_start",
                "tri_att_end",
                "attention_pair_bias",
                "single_transition",
                "outer_product_mean",
                "pair_weighted_averaging",
            )
        ):
            return None, f"unsupported_pairformer_submodule:{idx}"
        if not (bool(getattr(blk, "fused_residual", False)) or bool(getattr(blk, "fused_triangle_epilogue", False))):
            all_fused_residual = False
        tm_o = _inspect_promera2_trimul(getattr(blk, "tri_mul_out", None), expected_dir="outgoing")
        tm_i = _inspect_promera2_trimul(getattr(blk, "tri_mul_in", None), expected_dir="incoming")
        if tm_o is None or tm_i is None or tm_o != tm_i:
            return None, f"unsupported_trimul_layout:{idx}"
        tz = _resolve_promera2_transition(getattr(blk, "transition_z", None))
        if tz is None:
            return None, f"unsupported_transition_layout:{idx}"
        c_z, c_z_mid, eps_n, has_off = tm_o
        _, _, pt_h, tz_eps, tz_off = tz
        if tz_eps != eps_n or tz_off != has_off:
            return None, f"mismatched_norm_spec:{idx}"
        if c_z <= 0 or c_z_mid <= 0 or _infer_trans_factor(pt_h, c_z) is None:
            return None, f"unsupported_dims:{idx}"
        cur = (c_z, c_z_mid, pt_h, eps_n, has_off)
        if spec0 is None:
            spec0 = cur
        elif cur != spec0:
            return None, f"non_uniform_block_spec:{idx}"

    assert spec0 is not None
    c_z, c_z_mid, pt_h, eps_n, has_off = spec0
    tf = _infer_trans_factor(pt_h, c_z)
    assert tf is not None
    op_flags = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU)
    op_flags |= _detect_bias_flags(
        [_unwrap_ckpt(b) for b in layers], has_tm=True, has_ta=False, has_opm=False, has_apb=False
    )
    raw_bf16 = getattr(mod, "bf16_state", None)
    bf16_state = bool(raw_bf16) if raw_bf16 is not None else None
    return (
        _ProMera2PairformerSpec(
            n_blocks=len(layers),
            c_z=c_z,
            c_z_mid=c_z_mid,
            pair_trans_hidden=pt_h,
            trans_factor=tf,
            op_flags=op_flags,
            norm_has_offset=has_off,
            eps_norm=eps_n,
            bf16_state=bf16_state,
            all_fused_residual=all_fused_residual,
        ),
        "ok",
    )


def _extract_promera2_pairformer_tensors(mod: Any) -> dict[str, Any]:
    from ariax_formers.plugins.boltz2 import _extract_trimul, _put_linear, _put_norm

    layers = _get_layers(mod)
    assert layers is not None
    tensors: dict[str, Any] = {}
    for i, raw_blk in enumerate(layers):
        blk = _unwrap_ckpt(raw_blk)
        p = f"b{i}"
        _extract_trimul(tensors, f"{p}.tm_out", blk.tri_mul_out)
        _extract_trimul(tensors, f"{p}.tm_in", blk.tri_mul_in)
        tz_res = _resolve_promera2_transition(blk.transition_z)
        if tz_res is None:
            raise ValueError(f"Unsupported ProMera-2 Transition at block {i}")
        kind, parts, _, _, _ = tz_res
        _put_norm(tensors, f"{p}.tz.ln", parts["ln"])
        if kind == "packed":
            # Gate-first: activation, multiplier = fc12(x).chunk(2, dim=-1); silu(activation) * multiplier.
            w_a, w_b = parts["fc12"].weight.chunk(2, dim=0)
            tensors[f"{p}.tz.a.w"] = w_a
            tensors[f"{p}.tz.b.w"] = w_b
        else:
            _put_linear(tensors, f"{p}.tz.a", parts["fc1"])
            _put_linear(tensors, f"{p}.tz.b", parts["fc2"])
        _put_linear(tensors, f"{p}.tz.o", parts["fc3"])
    return tensors


def _mps_routing_active() -> bool:
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.core import env as afm_env

    if afm_env.is_disabled() or afm_env.mps_explicitly_disabled():
        return False
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return False
    mps_opt_in = afm_backend == "metal" or afm_env.mps_enabled()
    return bool(afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in))


def _dispatch_promera2_pairformer(
    inst: Any,
    orig_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    dialect: str,
) -> Any:
    if _requires_grad_active(inst, args, kwargs):
        record_decline(PLUGIN_NAME, dialect, "requires_grad_active")
        return orig_fn(*args, **kwargs)
    spec, reason = _inspect_promera2_pairformer(inst)
    if spec is None:
        record_decline(PLUGIN_NAME, dialect, reason)
        return orig_fn(*args, **kwargs)

    allowed = frozenset({"z", "pair_mask"})
    if len(args) > 2 or not set(kwargs.keys()).issubset(allowed):
        record_decline(PLUGIN_NAME, dialect, "unsupported_signature")
        return orig_fn(*args, **kwargs)
    bound: dict[str, Any] = {}
    for name, val in zip(("z", "pair_mask"), args):
        bound[name] = val
    for k, v in kwargs.items():
        if k in bound:
            record_decline(PLUGIN_NAME, dialect, "duplicate_arg")
            return orig_fn(*args, **kwargs)
        bound[k] = v

    import torch

    from ariax_formers.plugins.boltz2 import (
        _can_accelerate_module,
        _get_workspace,
        _is_pair_mask_supported_for_native,
        _prepare_cuda_bf16_inputs,
        _resolve_op_mask_flags_and_class,
        _restore_tensor_dtype,
        _supported_batch_and_masks,
    )
    from ariax_formers.torch.build import detect_cuda_arch_id
    from ariax_formers.torch.ops import ModelKind, pack_pairformer_slab
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    z = bound.get("z")
    raw_pm = bound.get("pair_mask")
    if not isinstance(z, torch.Tensor) or not isinstance(raw_pm, torch.Tensor):
        record_decline(PLUGIN_NAME, dialect, "non_tensor_inputs")
        return orig_fn(*args, **kwargs)
    if z.is_meta or raw_pm.is_meta:
        record_decline(PLUGIN_NAME, dialect, "meta_tensor_unsupported")
        return orig_fn(*args, **kwargs)

    pair_mask = raw_pm.to(dtype=z.dtype) if raw_pm.dtype == torch.bool else raw_pm
    if not _supported_batch_and_masks(z, pair_mask=pair_mask):
        record_decline(PLUGIN_NAME, dialect, "unsupported_batch_or_mask_shape")
        return orig_fn(*args, **kwargs)
    if int(z.shape[-1]) != spec.c_z:
        record_decline(PLUGIN_NAME, dialect, "cz_mismatch")
        return orig_fn(*args, **kwargs)
    ok_acc, acc_reason = _can_accelerate_module(inst, z, pair_mask, allow_frozen_input_grad=False)
    if not ok_acc:
        record_decline(PLUGIN_NAME, dialect, acc_reason or "module_ineligible")
        return orig_fn(*args, **kwargs)

    orig_z_dtype = z.dtype
    z_in = z
    restore_dtype = False
    if z.device.type == "cuda":
        if spec.c_z not in (64, 128, 192, 256, 320, 384, 448, 512) or spec.c_z_mid not in (64, 128, 192, 256, 320, 384, 448, 512):
            record_decline(PLUGIN_NAME, dialect, f"cuda_unsupported_cz:{spec.c_z}")
            return orig_fn(*args, **kwargs)
        if spec.bf16_state is False:
            record_decline(PLUGIN_NAME, dialect, "cuda_fp32_residual_state")
            return orig_fn(*args, **kwargs)
        if spec.bf16_state is True and not spec.all_fused_residual:
            record_decline(PLUGIN_NAME, dialect, "cuda_fp32_promoted_residual")
            return orig_fn(*args, **kwargs)
        dt_ok, (z_in,), (orig_z_dtype,), dt_reason = _prepare_cuda_bf16_inputs(
            (z,), allow_cast_fp32=(spec.bf16_state is True)
        )
        if not dt_ok:
            record_decline(PLUGIN_NAME, dialect, dt_reason)
            return orig_fn(*args, **kwargs)
        restore_dtype = spec.bf16_state is None
        arch_raw = detect_cuda_arch_id(z.device)
        if arch_raw is None:
            record_decline(PLUGIN_NAME, dialect, "unsupported_cuda_arch")
            return orig_fn(*args, **kwargs)
        eff_arch = int(arch_raw)
    elif z.device.type == "mps":
        if torch.is_grad_enabled() or not _mps_routing_active():
            record_decline(PLUGIN_NAME, dialect, "mps_unsupported")
            return orig_fn(*args, **kwargs)
        if z.dtype not in (torch.float32, torch.bfloat16):
            record_decline(PLUGIN_NAME, dialect, "mps_unsupported")
            return orig_fn(*args, **kwargs)
        if spec.bf16_state is False and z.dtype != torch.float32:
            record_decline(PLUGIN_NAME, dialect, "mps_unsupported")
            return orig_fn(*args, **kwargs)
        if spec.bf16_state is True and not spec.all_fused_residual:
            record_decline(PLUGIN_NAME, dialect, "mps_unsupported")
            return orig_fn(*args, **kwargs)
        eff_arch = 0
    else:
        if z.dtype not in (torch.float32, torch.bfloat16):
            record_decline(PLUGIN_NAME, dialect, f"unsupported_dtype:{z.dtype}")
            return orig_fn(*args, **kwargs)
        eff_arch = 0

    mask_flags, mask_class = _resolve_op_mask_flags_and_class(
        pair_mask=pair_mask,
        pair_mask_was_none=False,
        has_seq_mask=False,
        allow_separable_padded=False,
        allow_uncached_inference_scan=True,
    )
    if not _is_pair_mask_supported_for_native(mask_class):
        record_decline(PLUGIN_NAME, dialect, f"unsupported_pair_mask:{mask_class}")
        return orig_fn(*args, **kwargs)

    if is_verify_declined(PLUGIN_NAME, "pair_only_fwd", inst):
        record_decline(PLUGIN_NAME, dialect, "verify_mismatch_cached")
        return orig_fn(*args, **kwargs)

    if z.device.type == "mps":
        try:
            from ariax_formers.metal import _mps_dispatch

            mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                "pair_only",
                inst,
                {"z": z_in, "pair_mask": pair_mask},
                weights=_extract_promera2_pairformer_tensors(inst),
                n_blocks=spec.n_blocks,
                op_flags=spec.op_flags,
                eps=spec.eps_norm,
                norm_has_offset=spec.norm_has_offset,
                attn_mask_bias=-1e9,
            )
        except Exception:
            mps_res = None
        if mps_res is None:
            record_decline(PLUGIN_NAME, dialect, "mps_unsupported")
            return orig_fn(*args, **kwargs)
        z_out = _restore_tensor_dtype(mps_res, orig_z_dtype)
        verified = maybe_verify_output(
            PLUGIN_NAME, "pair_only_fwd", inst, lambda: orig_fn(*args, **kwargs), z_out
        )
        if is_verify_declined(PLUGIN_NAME, "pair_only_fwd", inst):
            return verified
        record_dispatch(PLUGIN_NAME, "pair_only_fwd", "mps")
        return verified

    call_flags = spec.op_flags | mask_flags
    try:
        with _STATE_LOCK:
            _SLAB_OWNERS.add(inst)
        entry = GLOBAL_TORCH_SLAB_CACHE.get_or_build(
            inst,
            list(inst.parameters()),
            device=z.device,
            arch_id=eff_arch,
            precision_policy="bf16_ref" if z.device.type == "cpu" else "bf16",
            model_kind=int(ModelKind.ESMFOLD2),
            op_flags=spec.op_flags,
            allow_inference_cache=False,
            builder=lambda: pack_pairformer_slab(
                _extract_promera2_pairformer_tensors(inst),
                device=z.device,
                model_kind=int(ModelKind.ESMFOLD2),
                op_flags=spec.op_flags,
                n_blocks=spec.n_blocks,
                c_z=spec.c_z,
                c_z_mid=spec.c_z_mid,
                c_s=0,
                c_m=0,
                h_tri=0,
                d_tri=0,
                h_s=0,
                d_s=0,
                h_m=0,
                d_m=0,
                trans_factor=spec.trans_factor,
                eps_norm=spec.eps_norm,
                norm_has_offset=spec.norm_has_offset,
                arch_id=eff_arch,
                attn_mask_bias=-1e9,
            ),
        )
        ws = _get_workspace(z.device)
        z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
            z_in,
            pair_mask,
            entry.slab,
            ws,
            int(ModelKind.ESMFOLD2),
            call_flags,
            spec.n_blocks,
            spec.c_z_mid,
            0,
            0,
            spec.pair_trans_hidden,
            spec.eps_norm,
            spec.norm_has_offset,
            False,
        )
        if restore_dtype:
            z_out = _restore_tensor_dtype(z_out, orig_z_dtype)
        verified = maybe_verify_output(
            PLUGIN_NAME, "pair_only_fwd", inst, lambda: orig_fn(*args, **kwargs), z_out
        )
        if is_verify_declined(PLUGIN_NAME, "pair_only_fwd", inst):
            return verified
        record_dispatch(PLUGIN_NAME, dialect, "pair_only_fwd")
        return verified
    except (RuntimeError, NotImplementedError, ValueError, TypeError) as exc:
        record_decline(PLUGIN_NAME, dialect, f"native_op_error:{type(exc).__name__}")
        return orig_fn(*args, **kwargs)


def _dispatch_promera2_call(
    inst: Any,
    orig_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    if not native_trunk_enabled():
        record_decline(PLUGIN_NAME, "forward", "disabled_by_env")
        return orig_fn(*args, **kwargs)
    if _explicit_api_opted_out(inst):
        record_decline(PLUGIN_NAME, "forward", "explicit_api")
        return orig_fn(*args, **kwargs)
    if getattr(inst, "training", False):
        record_decline(PLUGIN_NAME, "forward", "training_mode")
        return orig_fn(*args, **kwargs)
    if _has_live_hooks(inst):
        record_decline(PLUGIN_NAME, "forward", "live_hooks")
        return orig_fn(*args, **kwargs)
    dialect = detect_promera2_dialect(inst)
    if dialect is None:
        record_decline(PLUGIN_NAME, "forward", "unknown_promera2_dialect")
        return orig_fn(*args, **kwargs)
    if dialect in ("token_dit_rope48", "atom_window_rope36"):
        record_decline(PLUGIN_NAME, dialect, "rope3d_awaiting_wave2_adapter")
        return orig_fn(*args, **kwargs)
    if dialect == "msa_module":
        record_decline(PLUGIN_NAME, dialect, "promera2_awaiting_wave2_adapter")
        return orig_fn(*args, **kwargs)
    if dialect in ("promera_v1_msa", "promera_v1_pairformer", "promera_v1_double_gated_dit"):
        record_decline(PLUGIN_NAME, dialect, "promera_v1_awaiting_wave2_adapter")
        return orig_fn(*args, **kwargs)
    if dialect == "promera2_skip_triattn_pairformer":
        return _dispatch_promera2_pairformer(inst, orig_fn, args, kwargs, dialect)
    if _requires_grad_active(inst, args, kwargs):
        record_decline(PLUGIN_NAME, dialect, "requires_grad_active")
        return orig_fn(*args, **kwargs)
    try:
        from ariax_formers.torch.convert import convert

        inst_dict = getattr(inst, "__dict__", None)
        before_fwd = inst_dict.get("forward") if isinstance(inst_dict, dict) else None
        rep = convert(inst, verify=False, verbose=False)
        if getattr(rep, "total_converted", 0) > 0:
            with _STATE_LOCK:
                _CONVERTED_INSTANCES.add(inst)
            record_dispatch(PLUGIN_NAME, dialect, "torch_convert")
            after_fwd = inst_dict.get("forward") if isinstance(inst_dict, dict) else None
            if after_fwd is not None and after_fwd is not before_fwd and callable(after_fwd):
                return after_fwd(*args, **kwargs)
            return orig_fn(*args, **kwargs)
    except Exception as exc:
        record_decline(PLUGIN_NAME, dialect, f"convert_error:{type(exc).__name__}")
        return orig_fn(*args, **kwargs)
    record_decline(PLUGIN_NAME, dialect, "convert_zero_modules")
    return orig_fn(*args, **kwargs)


def convert_promera2_module(mod: Any) -> PatchResult:
    """Reversibly shim a ProMera-2 ``nn.Module`` instance."""
    if not native_trunk_enabled():
        record_decline(PLUGIN_NAME, "convert", "disabled_by_env")
        return PatchResult(PLUGIN_NAME, active=False, reason="disabled_by_env")
    inelig = _backend_ok(strict=False)
    if inelig is not None:
        record_decline(PLUGIN_NAME, "convert", inelig.reason)
        return inelig
    if _explicit_api_opted_out(mod):
        record_decline(PLUGIN_NAME, "convert", "explicit_api")
        return PatchResult(PLUGIN_NAME, active=False, reason="explicit_api")
    if _has_live_hooks(mod):
        record_decline(PLUGIN_NAME, "convert", "live_hooks")
        return PatchResult(PLUGIN_NAME, active=False, reason="live_hooks")
    dialect = detect_promera2_dialect(mod)
    if dialect is None:
        record_decline(PLUGIN_NAME, "convert", "unknown_promera2_dialect")
        return PatchResult(PLUGIN_NAME, active=False, reason="unknown_promera2_dialect")

    def _factory(orig_attr: Any) -> Any:
        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            target = (
                orig_attr
                if not hasattr(orig_attr, "__get__")
                else functools.partial(orig_attr, self_mod)
            )
            return _dispatch_promera2_call(self_mod, target, args, kwargs)

        try:
            functools.update_wrapper(_wrapped, orig_attr)
        except Exception:
            pass
        return _wrapped

    if patch_instance_method(mod, "forward", _factory, owner_plugin=PLUGIN_NAME, strict=False):
        with _STATE_LOCK:
            _SHIMMED_INSTANCES.add(mod)
        return PatchResult(
            PLUGIN_NAME,
            active=True,
            reason=f"shimmed:{dialect}",
            patched_symbols=(f"{type(mod).__module__}.{type(mod).__qualname__}.forward",),
        )
    return PatchResult(PLUGIN_NAME, active=False, reason="already_patched")


class ProMera2Plugin(UpstreamPlugin):
    """Reversible Layer-2 plugin for **ProMera-2**."""

    name = PLUGIN_NAME
    layer = 2
    trigger_modules = (
        "promera2.model.model",
        "promera2.model.trunk",
        "promera2.model.transformers",
        "promera.model.trunk",
        "promera.model.transformers",
    )

    def patch(self, *, strict: bool = False) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        inelig = _backend_ok(strict=strict)
        if inelig is not None:
            return inelig

        patched: list[str] = []
        seen_classes: set[int] = set()
        found_any = False

        with PATCH_MANAGER.transaction(self.name):
            opted_out_any = False
            for mod_name, cls_name in _TARGET_CLASSES:
                if package_uses_explicit_api(mod_name):
                    opted_out_any = True
                    continue
                try:
                    mod = sys.modules.get(mod_name)
                    if mod is None and mod_name in sys.modules:
                        continue
                    if mod is None:
                        mod = importlib.import_module(mod_name)
                except (ImportError, ModuleNotFoundError):
                    continue
                cls = getattr(mod, cls_name, None)
                if not isinstance(cls, type) or not hasattr(cls, "forward"):
                    continue
                if _explicit_api_opted_out(cls):
                    opted_out_any = True
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                if PATCH_MANAGER.get_owner(cls, "forward") is not None:
                    continue

                def _make_wrapper(orig_fn: Any) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        with _STATE_LOCK:
                            _SEEN_INSTANCES.add(inst)
                        return _dispatch_promera2_call(inst, functools.partial(orig_fn, inst), args, kwargs)

                    return _cls_forward

                PATCH_MANAGER.patch_attr(
                    cls, "forward", _make_wrapper(cls.forward), owner_plugin=self.name, allow_same_owner=True
                )
                patched.append(f"{mod_name}.{cls_name}.forward")

        if patched:
            self._patched_symbols.extend(s for s in patched if s not in self._patched_symbols)
            self._active = True
            return PatchResult(self.name, active=True, reason="patched", patched_symbols=tuple(self._patched_symbols))
        if self._active:
            return PatchResult(self.name, active=True, reason="already_patched", patched_symbols=tuple(self._patched_symbols))
        if found_any:
            return PatchResult(self.name, active=False, reason="already_owned")
        if opted_out_any:
            return PatchResult(self.name, active=False, reason="explicit_api")
        reason = "promera2_not_installed"
        if strict:
            raise RuntimeError(f"ProMera-2 plugin unavailable: {reason}")
        return PatchResult(self.name, active=False, reason=reason)

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            to_unconvert = list(_CONVERTED_INSTANCES)
            to_unshim = list(_SHIMMED_INSTANCES)
            slab_owners = list(_SLAB_OWNERS)
            seen_instances = list(_SEEN_INSTANCES)
            _CONVERTED_INSTANCES.clear()
            _SHIMMED_INSTANCES.clear()
            _SLAB_OWNERS.clear()
            _SEEN_INSTANCES.clear()
        for inst in to_unshim:
            unpatch_instance_method(inst, "forward", self.name)
        evict_map: dict[int, Any] = {}
        for obj in (*slab_owners, *to_unshim, *to_unconvert, *seen_instances):
            evict_map[id(obj)] = obj
        if evict_map and "ariax_formers.torch.weight_cache" in sys.modules:
            try:
                from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

                for owner in evict_map.values():
                    try:
                        GLOBAL_TORCH_SLAB_CACHE.evict_module(owner, remove_hook=True)
                    except Exception:
                        pass
            except Exception:
                pass
        if to_unconvert:
            try:
                from ariax_formers.torch.convert import unconvert

                for inst in to_unconvert:
                    try:
                        unconvert(inst)
                    except Exception:
                        pass
            except Exception:
                pass
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(ProMera2Plugin())


def patch_promera2(*, strict: bool = False) -> PatchResult:
    """Install reversible Layer-2 hooks for **ProMera-2**."""
    return PLUGIN.patch(strict=strict)


def unpatch_promera2() -> PatchResult:
    """Restore all patched **ProMera-2** classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "PLUGIN",
    "ProMera2Plugin",
    "axial_rope3d_apply",
    "convert_promera2_module",
    "detect_promera2_dialect",
    "patch_promera2",
    "unpatch_promera2",
    "verify_rope3d_bias_parity",
]
