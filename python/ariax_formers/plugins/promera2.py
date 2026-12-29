# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Reversible Layer-2 neural-network plugin for **ProMera-2**.

Covers ProMera-2 components:
  - ``ESMC-6B`` language-model trunk (delegated to ``ariax_formers.plugins.esmc``).
  - Pairformer trunk (via ``convert()``).
  - ``TokenDiT`` (``D=48`` 3D Axial RoPE, 8 pairs/axis, swapped SwiGLU).
  - ``AtomWindowAttn`` (``D=36`` 3D Axial RoPE, 6 pairs/axis, optional pad-to-48).

Provides exact FP32 autograd-differentiable :func:`axial_rope3d_apply` matching
``afm_eco_axial_rope3d_{fwd,bwd}`` and :func:`verify_rope3d_bias_parity`.
Zero eager ``torch`` / ``jax`` / ``numpy`` imports at module load time.
"""
from __future__ import annotations

import functools
import importlib
import sys
import threading
from typing import Any
import weakref

from ariax_formers.core.contract import record_decline, record_dispatch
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
    ("promera2.model.promera2", "ProMera2"),
    ("promera2.model.transformers", "DiffusionTransformer"),
    ("promera2.model.pairformer", "PairformerStack"),
    ("promera2.model.atom_attention", "AtomWindowAttention"),
    ("promera.model.transformers", "DiffusionTransformer"),
)

_STATE_LOCK = threading.RLock()
_SEEN_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_CONVERTED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SHIMMED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()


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
    inelig = check_plugin_backend_eligibility(PLUGIN_NAME, strict=strict)
    if inelig is not None:
        return inelig
    from ariax_formers.core import backends as afm_backends

    req = afm_backends.configured_backend()
    if req in ("metal", "tpu"):
        reason = f"cuda_only_plugin_on_{req}"
        if strict:
            raise RuntimeError(f"{PLUGIN_NAME} ineligible: {reason}")
        return PatchResult(PLUGIN_NAME, active=False, reason=reason)
    return None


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
    """Structurally detect a ProMera-2 module dialect."""
    layers = _get_layers(mod)
    if layers is None:
        return None
    blk0 = _unwrap_ckpt(layers[0])
    if hasattr(blk0, "tri_mul_out") and hasattr(blk0, "tri_mul_in"):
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
    if hasattr(blk0, "attn") and hasattr(blk0, "ffn") and getattr(mod, "embed_dim", 0) >= 2048:
        return "esmc_6b"
    return None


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
        "promera2.model.promera2",
        "promera2.model.transformers",
        "promera2.model.pairformer",
        "promera2.model.atom_attention",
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
            _CONVERTED_INSTANCES.clear()
            _SHIMMED_INSTANCES.clear()
            _SEEN_INSTANCES.clear()
        for inst in to_unshim:
            unpatch_instance_method(inst, "forward", self.name)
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
