# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Reversible Layer-2 neural-network plugin for **BioEmu2**.

Covers BioEmu2's architectural components:
  - ``48L C_z=256 SKIP_TRIATTN`` PairMixer trunk.
  - ``MSAModule``.
  - 16-layer dual-stream atom/token coupling stack.
  - ``B=5..16`` batched sampling with strict BF16/FP32 dynamic range guard
    against ``130,000`` overflow (forcing FP32 / fail-open before any BF16/FP16
    cast whenever activations approach or exceed ``65,536``).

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

PLUGIN_NAME = "bioemu2"
BIOEMU2_MIN_BATCH = 5
BIOEMU2_MAX_BATCH = 16
BIOEMU2_FP16_LIMIT = 32768.0
BIOEMU2_BF16_RANGE_LIMIT = 65536.0

_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("bioemu2.model.bioemu2", "BioEmu2"),
    ("bioemu2.model.pairmixer", "PairMixerStack"),
    ("bioemu2.model.msa", "MSAModule"),
    ("bioemu2.model.denoiser", "BioEmu2Denoiser"),
    ("bioemu2.model.dual_stream", "DualStreamCoupling"),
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
    return package_uses_explicit_api("bioemu2")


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
        "bioemu2.model.bioemu2",
        "bioemu2.model.pairmixer",
        "bioemu2.model.msa",
        "bioemu2.model.denoiser",
        "bioemu2.model.dual_stream",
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
