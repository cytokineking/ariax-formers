# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Reversible Layer-2 neural-network plugin for **RFD4-Proteina / Proteina-Complexa**.

Supports verified RFD4-Proteina architectural semantics:
  - ``7xC384->256`` pair/trunk projection stage.
  - Asymmetric **RMS-AdaLN**: direct ``sigmoid(scale)`` (NO ``+1`` / NO SiLU)
    applied to RMS-normalized activations.
  - Full-width ``C=768`` **QK-RMSNorm** (normalizing over full width ``H*D``,
    NOT per-head ``D``).
  - Swapped SwiGLU gating: ``silu(b) * a``.
  - Alternating pair-epoch 2-layer shared pair-bias read cache
    (:class:`PairEpochBiasCache`), reading ``z`` once per 2 consecutive blocks
    and invalidating deterministically whenever ``z`` mutates.

Zero eager ``torch`` / ``jax`` / ``numpy`` imports at module load time.
"""
from __future__ import annotations

from collections import OrderedDict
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

PLUGIN_NAME = "rfd4_proteina"
_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("rfd4.model.trunk", "RFD4Trunk"),
    ("rfd4.model.dit", "RFD4DiT"),
    ("rfproteina.nn.local_latents_transformer", "LocalLatentsTransformer"),
    ("proteina.models.proteina", "Proteina"),
    ("proteina.models.transformer", "ProteinaTransformer"),
    ("proteina_complexa.models.transformer", "ComplexaTransformer"),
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
    for pkg in ("rfd4", "rfproteina", "proteina", "proteina_complexa"):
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


def _get_layers(mod: Any) -> Any | None:
    for attr in ("layers", "blocks", "transformer_blocks"):
        seq = getattr(mod, attr, None)
        if seq is not None and hasattr(seq, "__len__") and len(seq) > 0:
            return seq
    return None


def rfd4_rms_adaln_forward(
    a: Any,
    scale_raw: Any,
    shift: Any | None = None,
    gamma_a: Any | None = None,
    *,
    eps: float = 1e-5,
) -> Any:
    """Exact RFD4 asymmetric RMS-AdaLN: ``rms_norm(a) * sigmoid(scale_raw) + shift``."""
    import torch

    orig_dtype = a.dtype
    af = a.float()
    inv_rms = torch.rsqrt((af * af).mean(dim=-1, keepdim=True) + float(eps))
    y = af * inv_rms
    if gamma_a is not None:
        y = y * gamma_a.float()
    y = y * torch.sigmoid(scale_raw.float())
    if shift is not None:
        y = y + shift.float()
    return y.to(orig_dtype)


def rfd4_fullwidth_qk_rmsnorm(
    q: Any,
    k: Any,
    gamma_q: Any | None = None,
    gamma_k: Any | None = None,
    *,
    eps: float = 1e-5,
    per_head: bool = False,
) -> tuple[Any, Any]:
    """Exact RFD4 full-width ``C`` (default) or per-head ``D`` QK-RMSNorm."""
    import torch

    def _norm(x: Any, g: Any | None) -> Any:
        orig_dtype = x.dtype
        orig_shape = x.shape
        xf = x.float()
        if not per_head and xf.ndim >= 3:
            xf = xf.reshape(*orig_shape[:-2], orig_shape[-2] * orig_shape[-1])
        inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
        y = xf * inv_rms
        if g is not None:
            y = y * g.float()
        return y.reshape(orig_shape).to(orig_dtype)

    return _norm(q, gamma_q), _norm(k, gamma_k)


def rfd4_swapped_swiglu(ab: Any) -> Any:
    """Exact RFD4 swapped SwiGLU gating: ``silu(b) * a`` where ``ab = [a, b]``."""
    import torch.nn.functional as F

    a, b = ab.chunk(2, dim=-1)
    return (F.silu(b.float()) * a.float()).to(ab.dtype)


def rfd4_shared_pair_bias_pair(
    z: Any,
    w_pair_2h: Any,
    gamma_z: Any | None = None,
    *,
    eps: float = 1e-5,
) -> tuple[Any, Any]:
    """Read ``z`` once and emit two alternating-block pair biases ``(bias_0, bias_1)``."""
    import torch
    import torch.nn.functional as F

    orig_dtype = z.dtype
    zf = z.float()
    if gamma_z is not None:
        inv_rms = torch.rsqrt((zf * zf).mean(dim=-1, keepdim=True) + float(eps))
        zf = zf * inv_rms * gamma_z.float()
    both = F.linear(zf, w_pair_2h.float())
    b0, b1 = both.chunk(2, dim=-1)
    return b0.to(orig_dtype), b1.to(orig_dtype)


class PairEpochBiasCache:
    """Bounded cache storing shared pair-bias tensors across alternating 2-block epochs."""

    def __init__(self, max_entries: int = 16) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _version_of(t: Any) -> int:
        try:
            return int(getattr(t, "_version", -1))
        except RuntimeError:
            return -1

    def get_or_compute(
        self,
        owner: Any,
        epoch_idx: int,
        z: Any,
        w_pair_2h: Any,
        gamma_z: Any | None = None,
        *,
        eps: float = 1e-5,
    ) -> tuple[Any, Any]:
        z_ver = self._version_of(z)
        w_ver = self._version_of(w_pair_2h)
        g_id = id(gamma_z) if gamma_z is not None else None
        g_ver = self._version_of(gamma_z) if gamma_z is not None else -2
        key = (
            id(owner),
            int(epoch_idx),
            id(z),
            z_ver,
            tuple(z.shape),
            id(w_pair_2h),
            w_ver,
            g_id,
            g_ver,
            float(eps),
            str(z.device),
            str(z.dtype),
        )
        any_req_grad = (
            bool(getattr(z, "requires_grad", False))
            or bool(getattr(w_pair_2h, "requires_grad", False))
            or (gamma_z is not None and bool(getattr(gamma_z, "requires_grad", False)))
        )
        can_cache = (
            (z_ver >= 0)
            and (w_ver >= 0)
            and (gamma_z is None or g_ver >= 0)
            and (not any_req_grad)
        )
        if can_cache:
            with self._lock:
                hit = self._entries.get(key)
                if hit is not None:
                    self._entries.move_to_end(key)
                    self.hits += 1
                    return hit
        pair = rfd4_shared_pair_bias_pair(z, w_pair_2h, gamma_z=gamma_z, eps=eps)
        if can_cache:
            with self._lock:
                self._entries[key] = pair
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
                self.misses += 1
        else:
            with self._lock:
                self.misses += 1
        return pair

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


GLOBAL_PAIR_EPOCH_BIAS_CACHE = PairEpochBiasCache()


def detect_rfd4_dialect(mod: Any) -> str | None:
    """Structurally detect an RFD4-Proteina / Proteina-Complexa module dialect."""
    layers = _get_layers(mod)
    if layers is None:
        return None
    blk0 = layers[0]
    proj_out = getattr(mod, "pair_proj_out", getattr(mod, "z_out_proj", getattr(mod, "proj_384_to_256", None)))
    if proj_out is not None:
        in_f = getattr(proj_out, "in_features", None)
        out_f = getattr(proj_out, "out_features", None)
        if in_f == 384 and out_f == 256:
            return "trunk_384_256"
    if getattr(mod, "pair_bias_share_every", None) == 2 or getattr(mod, "alternating_pair_epoch", False):
        return "alternating_pair_epoch_dit"
    if (
        getattr(mod, "rms_adaln", False)
        or getattr(blk0, "rms_adaln", False)
        or getattr(blk0, "adaln_mode", "") == "rms_sigmoid"
        or getattr(mod, "adaln_mode", "") == "rms_sigmoid"
    ):
        return "rms_adaln_dit_768"
    if getattr(blk0, "fullwidth_qk_norm", False) or getattr(mod, "fullwidth_qk_norm", False):
        return "rms_adaln_dit_768"
    return None


def _dispatch_rfd4_call(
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
    dialect = detect_rfd4_dialect(inst)
    if dialect is None:
        record_decline(PLUGIN_NAME, "forward", "unknown_rfd4_dialect")
        return orig_fn(*args, **kwargs)
    if _requires_grad_active(inst, args, kwargs):
        record_decline(PLUGIN_NAME, dialect, "requires_grad_active")
        return orig_fn(*args, **kwargs)
    if dialect in ("rms_adaln_dit_768", "alternating_pair_epoch_dit"):
        # Asymmetric sigmoid(scale) RMS-AdaLN requires ecosystem_ext kernel binding (W16-I);
        # never misroute into standard (1+scale) AdaLN in convert().
        record_decline(PLUGIN_NAME, dialect, "awaiting_ecosystem_ext_binding")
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


def convert_rfd4_module(mod: Any) -> PatchResult:
    """Reversibly shim an RFD4-Proteina / Proteina-Complexa ``nn.Module`` instance."""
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
    dialect = detect_rfd4_dialect(mod)
    if dialect is None:
        record_decline(PLUGIN_NAME, "convert", "unknown_rfd4_dialect")
        return PatchResult(PLUGIN_NAME, active=False, reason="unknown_rfd4_dialect")

    def _factory(orig_attr: Any) -> Any:
        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            target = (
                orig_attr
                if not hasattr(orig_attr, "__get__")
                else functools.partial(orig_attr, self_mod)
            )
            return _dispatch_rfd4_call(self_mod, target, args, kwargs)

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


class Rfd4ProteinaPlugin(UpstreamPlugin):
    """Reversible Layer-2 plugin for **RFD4-Proteina / Proteina-Complexa**."""

    name = PLUGIN_NAME
    layer = 2
    trigger_modules = (
        "rfd4.model.trunk",
        "rfd4.model.dit",
        "rfproteina.nn.local_latents_transformer",
        "proteina.models.proteina",
        "proteina.models.transformer",
        "proteina_complexa.models.transformer",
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
                        return _dispatch_rfd4_call(inst, functools.partial(orig_fn, inst), args, kwargs)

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
        reason = "rfd4_proteina_not_installed"
        if strict:
            raise RuntimeError(f"RFD4-Proteina plugin unavailable: {reason}")
        return PatchResult(self.name, active=False, reason=reason)

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            to_unconvert = list(_CONVERTED_INSTANCES)
            to_unshim = list(_SHIMMED_INSTANCES)
            _CONVERTED_INSTANCES.clear()
            _SHIMMED_INSTANCES.clear()
            _SEEN_INSTANCES.clear()
        GLOBAL_PAIR_EPOCH_BIAS_CACHE.clear()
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


PLUGIN = register_plugin(Rfd4ProteinaPlugin())


def patch_rfd4_proteina(*, strict: bool = False) -> PatchResult:
    """Install reversible Layer-2 hooks for **RFD4-Proteina / Proteina-Complexa**."""
    return PLUGIN.patch(strict=strict)


def unpatch_rfd4_proteina() -> PatchResult:
    """Restore all patched **RFD4-Proteina / Proteina-Complexa** classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "GLOBAL_PAIR_EPOCH_BIAS_CACHE",
    "PLUGIN",
    "PairEpochBiasCache",
    "Rfd4ProteinaPlugin",
    "convert_rfd4_module",
    "detect_rfd4_dialect",
    "patch_rfd4_proteina",
    "rfd4_fullwidth_qk_rmsnorm",
    "rfd4_rms_adaln_forward",
    "rfd4_shared_pair_bias_pair",
    "rfd4_swapped_swiglu",
    "unpatch_rfd4_proteina",
]
