# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Reversible Layer-2 neural-network plugin for **BioEmu2**.

Covers BioEmu2's architectural components:
  - ``bioemu2.biomoa.modules.pairmixer:PairMixerModule`` (``48L C_z=256 SKIP_TRIATTN``
    Layer-2 ``pair_only_fwd`` adapter; returns ``(s, z_out)`` with ``s`` unchanged).
  - ``PairMixerMSAModule`` (declined).
  - 16-layer dual-stream atom/token coupling stack (declined).
  - ``B=5..16`` batched sampling (and ``B=1``) with strict BF16/FP32 dynamic range
    guard against ``130,000`` overflow (forcing FP32 / fail-open before any BF16/FP16
    cast whenever activations approach or exceed ``65,536``).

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

PLUGIN_NAME = "bioemu2"
BIOEMU2_MIN_BATCH = 5
BIOEMU2_MAX_BATCH = 16
BIOEMU2_FP16_LIMIT = 32768.0
BIOEMU2_BF16_RANGE_LIMIT = 65536.0

_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("bioemu2.biomoa.modules.pairmixer", "PairMixerModule"),
    ("bioemu2.biomoa.modules.pairmixer", "PairMixerMSAModule"),
    ("bioemu2.biomoa.modules.diffusion", "DualStreamDiffusionModule"),
    ("bioemu2.biomoa.modules.transformer", "ConditionedTransformerLayer"),
    ("bioemu2.biomoa.modules.transformer", "ConditionedSlidingWindowTransformerLayer"),
)
_ALLOWED_TRIMUL_VARIANTS: frozenset[str] = frozenset({"full", "cueq", "cueq_tiled"})

_STATE_LOCK = threading.RLock()
_SEEN_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_CONVERTED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SHIMMED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SLAB_OWNERS: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass(frozen=True)
class _BioEmu2PairMixerSpec:
    """Verified structural spec for ``bioemu2.biomoa.modules.pairmixer:PairMixerModule``."""

    n_blocks: int
    c_z: int
    c_z_mid: int
    pair_trans_hidden: int
    trans_factor: int
    op_flags: int
    norm_has_offset: bool
    eps_norm: float


def _explicit_api_opted_out(target: Any) -> bool:
    if bool(getattr(target, "__ariax_formers_explicit_api__", False)):
        return True
    cls = target if isinstance(target, type) else type(target)
    if bool(getattr(cls, "__ariax_formers_explicit_api__", False)):
        return True
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls_mod and package_uses_explicit_api(cls_mod):
        return True
    return package_uses_explicit_api("bioemu2")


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


def _get_layers(mod: Any) -> Any | None:
    for attr in ("layers", "blocks"):
        seq = getattr(mod, attr, None)
        if seq is not None and hasattr(seq, "__len__") and len(seq) > 0:
            return seq
    return None


def check_bioemu2_range_guard(
    *tensors: Any,
    fp16_limit: float = BIOEMU2_FP16_LIMIT,
    bf16_precision_limit: float = BIOEMU2_BF16_RANGE_LIMIT,
) -> tuple[bool, str]:
    """Guard against FP16 overflow and BF16 coarse precision loss near ``130,000``."""
    torch = sys.modules.get("torch")
    if torch is None:
        return True, "ok"
    for t in tensors:
        if t is None or getattr(t, "is_meta", False) or not isinstance(t, torch.Tensor):
            continue
        if not t.is_floating_point() or t.numel() == 0:
            continue
        det = t.detach()
        if not bool(torch.isfinite(det).all().item()):
            return False, "range_guard_non_finite"
        max_abs = float(det.abs().max().item())
        if max_abs >= float(bf16_precision_limit):
            return False, f"range_guard_fp32_required:{max_abs:.1f}"
        if t.dtype == torch.float16 and max_abs >= float(fp16_limit):
            return False, f"range_guard_fp16_overflow:{max_abs:.1f}"
    return True, "ok"


def is_supported_bioemu2_batch(batch_size: int) -> bool:
    """Return True for BioEmu2 batched sampling sizes ``B=5..16`` (and ``B=1`` single)."""
    b = int(batch_size)
    return b == 1 or (BIOEMU2_MIN_BATCH <= b <= BIOEMU2_MAX_BATCH)


def detect_bioemu2_dialect(mod: Any) -> str | None:
    """Structurally detect a BioEmu2 module dialect."""
    if hasattr(mod, "atom_stream") and hasattr(mod, "token_stream"):
        return "dual_stream_coupling"
    if hasattr(mod, "atom_blocks") and hasattr(mod, "token_blocks"):
        return "dual_stream_coupling"
    layers = _get_layers(mod)
    if layers is None:
        return None
    blk0 = layers[0]
    if any(hasattr(blk0, a) for a in ("outer_product_mean", "opm")) and any(
        hasattr(blk0, a) for a in ("pair_weighted_averaging", "msa_att_row", "pwa")
    ):
        return "msa_module"
    has_tm = hasattr(blk0, "tri_mul_out") and hasattr(blk0, "tri_mul_in")
    has_ta = hasattr(blk0, "tri_att_start") or hasattr(blk0, "tri_att_end")
    if has_tm and not has_ta:
        return "pairmixer_c256_skip_triattn"
    return None


def _norm_eps_and_offset(ln: Any) -> tuple[float, bool] | None:
    if ln is None or getattr(ln, "weight", None) is None:
        return None
    eps_raw = getattr(ln, "eps", 1e-5)
    if not isinstance(eps_raw, (int, float)) or isinstance(eps_raw, bool) or float(eps_raw) <= 0.0:
        return None
    return float(eps_raw), getattr(ln, "bias", None) is not None


def _check_trimul_variant_and_precision(tm: Any) -> tuple[bool, str]:
    variant = getattr(tm, "trimul_variant", None)
    v_str: str | None = None
    if variant is not None:
        v_str = str(getattr(variant, "value", variant))
        if v_str not in _ALLOWED_TRIMUL_VARIANTS:
            return False, f"unsupported_trimul_variant:{v_str}"
    cls_name = type(tm).__name__
    is_cueq_tiled = (v_str == "cueq_tiled") or ("Tiled" in cls_name)
    is_cueq = (v_str == "cueq") or ("Cueq" in cls_name and not is_cueq_tiled)
    is_full = (v_str == "full") or (
        v_str is None and cls_name in ("FullTriangleMultiplication", "TriangleMultiplicationFull")
    )
    if is_cueq and not any(hasattr(tm, a) for a in ("_matmul_precision", "matmul_precision")):
        return False, "unsupported_trimul_matmul_precision:cueq_missing_precision"
    for prec_attr in ("_matmul_precision", "matmul_precision"):
        if hasattr(tm, prec_attr):
            mp = getattr(tm, prec_attr)
            if isinstance(mp, bool):
                return False, f"unsupported_trimul_matmul_precision:{mp}"
            if mp is None:
                if is_cueq:
                    return False, "unsupported_trimul_matmul_precision:cueq_default_tf32"
                if not is_full:
                    return False, "unsupported_trimul_matmul_precision:None"
                continue
            if isinstance(mp, str):
                if mp != "ieee":
                    return False, f"unsupported_trimul_matmul_precision:{mp}"
            elif isinstance(mp, int):
                # cuequivariance_ops.triton.utils.Precision.IEEE.value == 3
                if mp != 3:
                    return False, f"unsupported_trimul_matmul_precision:{mp}"
            else:
                return False, f"unsupported_trimul_matmul_precision:{mp}"
    return True, "ok"


def _inspect_bioemu2_trimul(tm: Any, *, expected_mode: str) -> tuple[tuple[int, int, float, bool] | None, str]:
    from ariax_formers.plugins.boltz2 import _get_linear, _get_norm

    if tm is None:
        return None, "missing_trimul"
    ok_v, v_reason = _check_trimul_variant_and_precision(tm)
    if not ok_v:
        return None, v_reason
    mode_attr = getattr(tm, "mode", None)
    if mode_attr is not None and str(mode_attr) != expected_mode:
        return None, f"unexpected_trimul_mode:{mode_attr}"
    ln_in = _get_norm(tm, ("norm_in", "layer_norm_in", "ln_in"))
    ln_out = _get_norm(tm, ("norm_out", "layer_norm_out", "ln_out"))
    ni = _norm_eps_and_offset(ln_in)
    no = _norm_eps_and_offset(ln_out)
    if ni is None or no is None or ni != no:
        return None, "unsupported_trimul_norm"

    p_in = _get_linear(tm, ("p_in", "proj_p", "linear_ab_p"))
    g_in = _get_linear(tm, ("g_in", "proj_g", "linear_ab_g"))
    if p_in is not None and g_in is not None:
        c_in = int(p_in.in_features)
        if int(p_in.out_features) % 2 != 0:
            return None, "invalid_trimul_p_in"
        c_mid = int(p_in.out_features) // 2
        if int(g_in.in_features) != c_in or int(g_in.out_features) != 2 * c_mid:
            return None, "invalid_trimul_g_in"
    else:
        return None, "unsupported_trimul_layout"

    p_out = _get_linear(tm, ("p_out", "proj_out", "linear_z", "o"))
    g_out = _get_linear(tm, ("g_out", "proj_out_gate", "linear_g", "go"))
    if p_out is None or g_out is None:
        return None, "missing_trimul_out"
    if int(p_out.in_features) != c_mid or int(p_out.out_features) != c_in:
        return None, "invalid_trimul_p_out"
    if int(g_out.in_features) != c_in or int(g_out.out_features) != c_in:
        return None, "invalid_trimul_g_out"
    return (c_in, c_mid, ni[0], ni[1]), "ok"


def _resolve_bioemu2_transition(tz: Any) -> tuple[str, dict[str, Any], int, float, bool] | None:
    """Resolve upstream BioEmu2 ``Transition`` (``use_norm=True``, ``fc1/fc2/fc3``)."""
    from ariax_formers.plugins.boltz2 import _get_linear, _get_norm

    if tz is None:
        return None
    if getattr(tz, "use_norm", True) is not True:
        return None
    ln = _get_norm(tz, ("norm", "layer_norm", "ln"))
    n_info = _norm_eps_and_offset(ln)
    if n_info is None:
        return None
    fc1 = _get_linear(tz, ("fc1",))
    fc2 = _get_linear(tz, ("fc2",))
    fc3 = _get_linear(tz, ("fc3",))
    if fc1 is not None and fc2 is not None and fc3 is not None:
        if any(getattr(x, "bias", None) is not None for x in (fc1, fc2, fc3)):
            return None
        h = int(fc3.in_features)
        c = int(fc3.out_features)
        if int(fc1.in_features) != c or int(fc2.in_features) != c:
            return None
        if int(fc1.out_features) != h or int(fc2.out_features) != h:
            return None
        return "split", {"ln": ln, "fc1": fc1, "fc2": fc2, "fc3": fc3}, h, n_info[0], n_info[1]
    return None


def _inspect_bioemu2_pairmixer(mod: Any) -> tuple[_BioEmu2PairMixerSpec | None, str]:
    from ariax_formers.plugins.boltz2 import _detect_bias_flags, _infer_trans_factor
    from ariax_formers.torch.ops import OpFlag

    layers = _get_layers(mod)
    if layers is None:
        return None, "missing_layers"

    spec0: tuple[int, int, int, float, bool] | None = None
    for idx, blk in enumerate(layers):
        if getattr(blk, "training", False):
            return None, "training_mode"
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
            return None, f"unsupported_pairmixer_submodule:{idx}"
        tm_o, r_o = _inspect_bioemu2_trimul(getattr(blk, "tri_mul_out", None), expected_mode="outgoing")
        if tm_o is None:
            return None, f"{r_o}:{idx}"
        tm_i, r_i = _inspect_bioemu2_trimul(getattr(blk, "tri_mul_in", None), expected_mode="incoming")
        if tm_i is None:
            return None, f"{r_i}:{idx}"
        if tm_o != tm_i:
            return None, f"mismatched_trimul_spec:{idx}"
        tz = _resolve_bioemu2_transition(getattr(blk, "transition_z", None))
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
    op_flags |= _detect_bias_flags(layers, has_tm=True, has_ta=False, has_opm=False, has_apb=False)
    return (
        _BioEmu2PairMixerSpec(
            n_blocks=len(layers),
            c_z=c_z,
            c_z_mid=c_z_mid,
            pair_trans_hidden=pt_h,
            trans_factor=tf,
            op_flags=op_flags,
            norm_has_offset=has_off,
            eps_norm=eps_n,
        ),
        "ok",
    )


def _extract_bioemu2_pairmixer_tensors(mod: Any) -> dict[str, Any]:
    from ariax_formers.plugins.boltz2 import _extract_trimul, _put_linear, _put_norm

    layers = _get_layers(mod)
    assert layers is not None
    tensors: dict[str, Any] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        _extract_trimul(tensors, f"{p}.tm_out", blk.tri_mul_out)
        _extract_trimul(tensors, f"{p}.tm_in", blk.tri_mul_in)
        tz_res = _resolve_bioemu2_transition(blk.transition_z)
        if tz_res is None:
            raise ValueError(f"Unsupported BioEmu2 Transition at block {i}")
        _, parts, _, _, _ = tz_res
        _put_norm(tensors, f"{p}.tz.ln", parts["ln"])
        # BioEmu2 Transition: fc3(silu(fc1(norm(x))) * fc2(norm(x))) -> fc1 is gate (a), fc2 is value (b).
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


def _dispatch_bioemu2_pairmixer(
    inst: Any,
    orig_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    dialect: str,
) -> Any:
    allowed = frozenset({"s", "z", "pair_mask"})
    if len(args) > 3 or not set(kwargs.keys()).issubset(allowed):
        record_decline(PLUGIN_NAME, dialect, "unsupported_signature")
        return orig_fn(*args, **kwargs)
    bound: dict[str, Any] = {}
    for name, val in zip(("s", "z", "pair_mask"), args):
        bound[name] = val
    for k, v in kwargs.items():
        if k in bound:
            record_decline(PLUGIN_NAME, dialect, "duplicate_arg")
            return orig_fn(*args, **kwargs)
        bound[k] = v

    import torch

    s = bound.get("s")
    z = bound.get("z")
    raw_pm = bound.get("pair_mask")
    if not isinstance(z, torch.Tensor) or not isinstance(raw_pm, torch.Tensor):
        record_decline(PLUGIN_NAME, dialect, "non_tensor_inputs")
        return orig_fn(*args, **kwargs)
    if z.is_meta or raw_pm.is_meta or (isinstance(s, torch.Tensor) and s.is_meta):
        record_decline(PLUGIN_NAME, dialect, "meta_tensor_unsupported")
        return orig_fn(*args, **kwargs)
    if z.ndim not in (3, 4) or int(z.shape[-3]) != int(z.shape[-2]) or int(z.shape[-2]) <= 0:
        record_decline(PLUGIN_NAME, dialect, "unsupported_z_shape")
        return orig_fn(*args, **kwargs)
    batch_sz = int(z.shape[0]) if z.ndim == 4 else 1
    if not is_supported_bioemu2_batch(batch_sz):
        record_decline(PLUGIN_NAME, dialect, f"unsupported_batch_size:{batch_sz}")
        return orig_fn(*args, **kwargs)
    seq_len = int(z.shape[-2])
    expected_pm_shape = (batch_sz, seq_len, seq_len) if z.ndim == 4 else (seq_len, seq_len)
    if tuple(raw_pm.shape) != expected_pm_shape:
        record_decline(PLUGIN_NAME, dialect, "unsupported_pair_mask_shape")
        return orig_fn(*args, **kwargs)
    if s is not None:
        if not isinstance(s, torch.Tensor) or s.device != z.device:
            record_decline(PLUGIN_NAME, dialect, "invalid_s_tensor")
            return orig_fn(*args, **kwargs)
        if s.ndim != z.ndim - 1 or int(s.shape[-2]) != seq_len or (z.ndim == 4 and int(s.shape[0]) != batch_sz):
            record_decline(PLUGIN_NAME, dialect, "unsupported_s_shape")
            return orig_fn(*args, **kwargs)

    ok_range, range_reason = check_bioemu2_range_guard(s, z, raw_pm)
    if not ok_range:
        record_decline(PLUGIN_NAME, dialect, range_reason)
        return orig_fn(*args, **kwargs)
    if _requires_grad_active(inst, args, kwargs):
        record_decline(PLUGIN_NAME, dialect, "requires_grad_active")
        return orig_fn(*args, **kwargs)

    spec, reason = _inspect_bioemu2_pairmixer(inst)
    if spec is None:
        record_decline(PLUGIN_NAME, dialect, reason)
        return orig_fn(*args, **kwargs)
    if int(z.shape[-1]) != spec.c_z:
        record_decline(PLUGIN_NAME, dialect, "cz_mismatch")
        return orig_fn(*args, **kwargs)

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

    pair_mask = raw_pm.to(dtype=z.dtype) if raw_pm.dtype == torch.bool else raw_pm
    if pair_mask.device != z.device:
        record_decline(PLUGIN_NAME, dialect, "pair_mask_device_mismatch")
        return orig_fn(*args, **kwargs)
    ok_acc, acc_reason = _can_accelerate_module(inst, z, pair_mask, allow_frozen_input_grad=False)
    if not ok_acc:
        record_decline(PLUGIN_NAME, dialect, acc_reason or "module_ineligible")
        return orig_fn(*args, **kwargs)

    orig_z_dtype = z.dtype
    z_in = z
    if z.is_cuda and z.dtype == torch.float32:
        record_decline(PLUGIN_NAME, dialect, "cuda_fp32_residual_unsupported")
        return orig_fn(*args, **kwargs)
    if z.device.type == "cuda":
        if spec.c_z not in (64, 128, 192, 256, 320, 384, 448, 512) or spec.c_z_mid not in (64, 128, 192, 256, 320, 384, 448, 512):
            record_decline(PLUGIN_NAME, dialect, f"cuda_unsupported_cz:{spec.c_z}")
            return orig_fn(*args, **kwargs)
        dt_ok, (z_in,), (orig_z_dtype,), dt_reason = _prepare_cuda_bf16_inputs(
            (z,), allow_cast_fp32=False
        )
        if not dt_ok:
            record_decline(PLUGIN_NAME, dialect, dt_reason)
            return orig_fn(*args, **kwargs)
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
        eff_arch = 0
    else:
        if z.dtype not in (torch.float32, torch.bfloat16):
            record_decline(PLUGIN_NAME, dialect, f"unsupported_dtype:{z.dtype}")
            return orig_fn(*args, **kwargs)
        eff_arch = 0

    # Pre-validate mask provenance per batch item so B>1 slices match CUDA's B=1 contract.
    slice_mask_flags: list[int] = []
    if z_in.ndim == 4 and batch_sz > 1:
        for b in range(batch_sz):
            zb = z_in[b : b + 1]
            pmb = pair_mask[b : b + 1]
            if not _supported_batch_and_masks(zb, pair_mask=pmb):
                record_decline(PLUGIN_NAME, dialect, "unsupported_batch_or_mask_shape")
                return orig_fn(*args, **kwargs)
            m_flags, m_class = _resolve_op_mask_flags_and_class(
                pair_mask=pmb,
                pair_mask_was_none=False,
                has_seq_mask=False,
                allow_separable_padded=False,
                allow_uncached_inference_scan=True,
            )
            if not _is_pair_mask_supported_for_native(m_class):
                record_decline(PLUGIN_NAME, dialect, f"unsupported_pair_mask:{m_class}")
                return orig_fn(*args, **kwargs)
            slice_mask_flags.append(m_flags)
    else:
        if not _supported_batch_and_masks(z_in, pair_mask=pair_mask):
            record_decline(PLUGIN_NAME, dialect, "unsupported_batch_or_mask_shape")
            return orig_fn(*args, **kwargs)
        m_flags, m_class = _resolve_op_mask_flags_and_class(
            pair_mask=pair_mask,
            pair_mask_was_none=False,
            has_seq_mask=False,
            allow_separable_padded=False,
            allow_uncached_inference_scan=True,
        )
        if not _is_pair_mask_supported_for_native(m_class):
            record_decline(PLUGIN_NAME, dialect, f"unsupported_pair_mask:{m_class}")
            return orig_fn(*args, **kwargs)
        slice_mask_flags.append(m_flags)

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
                weights=_extract_bioemu2_pairmixer_tensors(inst),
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
            PLUGIN_NAME, "pair_only_fwd", inst, lambda: orig_fn(*args, **kwargs), (s, z_out)
        )
        if is_verify_declined(PLUGIN_NAME, "pair_only_fwd", inst):
            return verified
        record_dispatch(PLUGIN_NAME, "pair_only_fwd", "mps")
        return verified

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
                _extract_bioemu2_pairmixer_tensors(inst),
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
        if z_in.ndim == 4 and batch_sz > 1:
            outs = []
            for b in range(batch_sz):
                z_b, _ = torch.ops.ariax_formers.pair_only_fwd(
                    z_in[b : b + 1].contiguous(),
                    pair_mask[b : b + 1].contiguous(),
                    entry.slab,
                    ws,
                    int(ModelKind.ESMFOLD2),
                    spec.op_flags | slice_mask_flags[b],
                    spec.n_blocks,
                    spec.c_z_mid,
                    0,
                    0,
                    spec.pair_trans_hidden,
                    spec.eps_norm,
                    spec.norm_has_offset,
                    False,
                )
                outs.append(z_b)
            z_out = torch.cat(outs, dim=0)
        else:
            z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
                z_in,
                pair_mask,
                entry.slab,
                ws,
                int(ModelKind.ESMFOLD2),
                spec.op_flags | slice_mask_flags[0],
                spec.n_blocks,
                spec.c_z_mid,
                0,
                0,
                spec.pair_trans_hidden,
                spec.eps_norm,
                spec.norm_has_offset,
                False,
            )
        z_out = _restore_tensor_dtype(z_out, orig_z_dtype)
        verified = maybe_verify_output(
            PLUGIN_NAME, "pair_only_fwd", inst, lambda: orig_fn(*args, **kwargs), (s, z_out)
        )
        if is_verify_declined(PLUGIN_NAME, "pair_only_fwd", inst):
            return verified
        record_dispatch(PLUGIN_NAME, dialect, "pair_only_fwd")
        return verified
    except (RuntimeError, NotImplementedError, ValueError, TypeError) as exc:
        record_decline(PLUGIN_NAME, dialect, f"native_op_error:{type(exc).__name__}")
        return orig_fn(*args, **kwargs)


def _dispatch_bioemu2_call(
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

    dialect = detect_bioemu2_dialect(inst)
    if dialect is None:
        record_decline(PLUGIN_NAME, "forward", "unknown_bioemu2_dialect")
        return orig_fn(*args, **kwargs)

    if dialect == "pairmixer_c256_skip_triattn":
        return _dispatch_bioemu2_pairmixer(inst, orig_fn, args, kwargs, dialect)

    tensors = [v for v in (*args, *kwargs.values()) if hasattr(v, "ndim") and hasattr(v, "dtype")]
    if tensors:
        batch_sz = int(tensors[0].shape[0]) if int(tensors[0].ndim) >= 1 else 1
        if not is_supported_bioemu2_batch(batch_sz):
            record_decline(PLUGIN_NAME, dialect, f"unsupported_batch_size:{batch_sz}")
            return orig_fn(*args, **kwargs)
    ok_range, range_reason = check_bioemu2_range_guard(*tensors)
    if not ok_range:
        record_decline(PLUGIN_NAME, dialect, range_reason)
        return orig_fn(*args, **kwargs)
    if _requires_grad_active(inst, args, kwargs):
        record_decline(PLUGIN_NAME, dialect, "requires_grad_active")
        return orig_fn(*args, **kwargs)

    # Decline verified for MSA and dual-stream diffusion stacks.
    if dialect in ("msa_module", "dual_stream_coupling"):
        record_decline(PLUGIN_NAME, dialect, "awaiting_wave2_adapter")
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


def convert_bioemu2_module(mod: Any) -> PatchResult:
    """Reversibly shim a BioEmu2 ``nn.Module`` instance."""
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
    dialect = detect_bioemu2_dialect(mod)
    if dialect is None:
        record_decline(PLUGIN_NAME, "convert", "unknown_bioemu2_dialect")
        return PatchResult(PLUGIN_NAME, active=False, reason="unknown_bioemu2_dialect")

    def _factory(orig_attr: Any) -> Any:
        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            target = (
                orig_attr
                if not hasattr(orig_attr, "__get__")
                else functools.partial(orig_attr, self_mod)
            )
            return _dispatch_bioemu2_call(self_mod, target, args, kwargs)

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


class BioEmu2Plugin(UpstreamPlugin):
    """Reversible Layer-2 plugin for **BioEmu2**."""

    name = PLUGIN_NAME
    layer = 2
    trigger_modules = (
        "bioemu2.biomoa.modules.pairmixer",
        "bioemu2.biomoa.modules.diffusion",
        "bioemu2.biomoa.modules.transformer",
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
                        return _dispatch_bioemu2_call(inst, functools.partial(orig_fn, inst), args, kwargs)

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
        reason = "bioemu2_not_installed"
        if strict:
            raise RuntimeError(f"BioEmu2 plugin unavailable: {reason}")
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


PLUGIN = register_plugin(BioEmu2Plugin())


def patch_bioemu2(*, strict: bool = False) -> PatchResult:
    """Install reversible Layer-2 hooks for **BioEmu2**."""
    return PLUGIN.patch(strict=strict)


def unpatch_bioemu2() -> PatchResult:
    """Restore all patched **BioEmu2** classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "BIOEMU2_BF16_RANGE_LIMIT",
    "BIOEMU2_FP16_LIMIT",
    "BIOEMU2_MAX_BATCH",
    "BIOEMU2_MIN_BATCH",
    "BioEmu2Plugin",
    "PLUGIN",
    "check_bioemu2_range_guard",
    "convert_bioemu2_module",
    "detect_bioemu2_dialect",
    "is_supported_bioemu2_batch",
    "patch_bioemu2",
    "unpatch_bioemu2",
]
