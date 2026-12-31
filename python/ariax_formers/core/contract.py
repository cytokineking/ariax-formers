# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Strict call-contract binding, output-structure checks, and dispatch telemetry.

Pure standard-library at import time: ZERO eager ``jax``, ``torch``, or ``numpy``
imports. Shared across JAX plugins, PyTorch plugins, Metal/TPU fine sublayers,
and ``ariax_formers.torch.convert()`` so any signature drift, positional extra,
pass-through ``**kwargs`` key, traced boolean, or extended upstream parameter
fails closed cleanly to the unmodified upstream callable.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
import inspect
import logging
import sys
import threading
from typing import Any
import weakref

from ariax_formers.core import env as afm_env

logger = logging.getLogger("ariax_formers.core.contract")

_VERIFY_DISABLE_KERNEL_KWARGS: dict[str, Any] = {
    "use_kernels": False,
    "use_cuequiv_mul": False,
    "use_cuequiv_attn": False,
    "use_cuequivariance_attention": False,
    "use_cuequivariance_multiplicative_update": False,
    "use_cuequivariance_triangle_multiplicative_update": False,
    "use_cuequivariance_triangle_attention": False,
    "use_cueq_triangle_attn": False,
    "use_cueq_triangle_kernels": False,
    "use_triton_triangle_kernels": False,
    "use_triton": False,
    "use_triton_kernel": False,
    "use_trifast": False,
    "use_deepspeed_evo_attention": False,
    "triangle_multiplicative": "torch",
    "triangle_attention": "torch",
}


def sanitize_verify_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of *kwargs* forcing present optional third-party kernel selectors off."""
    out = dict(kwargs)
    for key, safe_val in _VERIFY_DISABLE_KERNEL_KWARGS.items():
        if key in out:
            out[key] = safe_val
    return out

_MISSING = object()
_INERT_UNKNOWN_DEFAULTS = (None, False)

_SIG_CACHE_LOCK = threading.Lock()
_SIG_CACHE: weakref.WeakKeyDictionary[Any, inspect.Signature] = weakref.WeakKeyDictionary()

_STATS_LOCK = threading.Lock()
_DISPATCH_COUNTS: dict[tuple[str, str, str], int] = {}
_DECLINE_COUNTS: dict[tuple[str, str, str], int] = {}

_VERIFY_CACHE_LOCK = threading.Lock()
_VERIFY_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple[str, str], tuple[str, Any]]] = (
    weakref.WeakKeyDictionary()
)


# ---------------------------------------------------------------------------
# Environment flags & global dispatch telemetry
# ---------------------------------------------------------------------------


def verify_enabled() -> bool:
    """Return True when ``AFM_VERIFY=1`` is set."""
    return afm_env.verify_enabled()


def force_override_enabled() -> bool:
    """Return True when ``AFM_FORCE_OVERRIDE=1`` is set."""
    return afm_env.force_override_enabled()


def record_dispatch(plugin: str, op: str, backend: str) -> None:
    """Record a positive native dispatch event for ``(plugin, op, backend)``."""
    key = (str(plugin), str(op), str(backend))
    with _STATS_LOCK:
        _DISPATCH_COUNTS[key] = _DISPATCH_COUNTS.get(key, 0) + 1


def record_decline(plugin: str, op: str, reason: str) -> None:
    """Record a fail-open decline event with machine-readable *reason*."""
    key = (str(plugin), str(op), str(reason))
    with _STATS_LOCK:
        _DECLINE_COUNTS[key] = _DECLINE_COUNTS.get(key, 0) + 1


def get_dispatch_stats() -> dict[str, Any]:
    """Return a snapshot copy of global dispatch and decline telemetry."""
    with _STATS_LOCK:
        dispatches_raw = dict(_DISPATCH_COUNTS)
        declines_raw = dict(_DECLINE_COUNTS)

    dispatches: dict[str, int] = {}
    declines: dict[str, int] = {}
    by_plugin: dict[str, dict[str, Any]] = {}
    total_dispatches = 0
    total_declines = 0

    for (plugin, op, backend), count in sorted(dispatches_raw.items()):
        dispatches[f"{plugin}:{op}:{backend}"] = count
        total_dispatches += count
        slot = by_plugin.setdefault(
            plugin,
            {"dispatches": {}, "declines": {}, "total_dispatches": 0, "total_declines": 0},
        )
        slot["dispatches"][f"{op}:{backend}"] = count
        slot["total_dispatches"] += count

    for (plugin, op, reason), count in sorted(declines_raw.items()):
        declines[f"{plugin}:{op}:{reason}"] = count
        total_declines += count
        slot = by_plugin.setdefault(
            plugin,
            {"dispatches": {}, "declines": {}, "total_dispatches": 0, "total_declines": 0},
        )
        slot["declines"][f"{op}:{reason}"] = count
        slot["total_declines"] += count

    return {
        "dispatches": dispatches,
        "declines": declines,
        "total_dispatches": total_dispatches,
        "total_declines": total_declines,
        "by_plugin": by_plugin,
    }


def reset_dispatch_stats() -> None:
    """Clear all recorded dispatch and decline counters."""
    with _STATS_LOCK:
        _DISPATCH_COUNTS.clear()
        _DECLINE_COUNTS.clear()


# ---------------------------------------------------------------------------
# Zero-heavy-import scalar/tracer guards
# ---------------------------------------------------------------------------


def is_jax_tracer(val: Any) -> bool:
    """Return True if *val* is a JAX tracer without importing ``jax``."""
    if val is None:
        return False
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        core_mod = getattr(jax_mod, "core", None)
        tracer_cls = getattr(core_mod, "Tracer", None)
        if isinstance(tracer_cls, type):
            try:
                if isinstance(val, tracer_cls):
                    return True
            except Exception:
                pass
    cls = type(val)
    mod_name = getattr(cls, "__module__", "") or ""
    cls_name = getattr(cls, "__name__", "") or ""
    if (mod_name == "jax" or mod_name.startswith("jax.")) and "Tracer" in cls_name:
        return True
    return False


def static_bool_or_none(val: Any) -> bool | None:
    """Return a concrete Python ``bool`` for scalar bools, else ``None``.

    Accepts Python ``bool`` and NumPy scalar ``bool``/``bool_`` (0-d only).
    Never calls ``bool(val)`` on JAX tracers, PyTorch tensors, or arrays.
    """
    if isinstance(val, bool):
        return val
    if val is None or is_jax_tracer(val):
        return None
    cls = type(val)
    cls_name = getattr(cls, "__name__", "")
    if cls_name not in ("bool", "bool_"):
        return None
    mod_name = getattr(cls, "__module__", "") or ""
    top_mod = mod_name.split(".", 1)[0]
    if top_mod in ("torch", "jax"):
        return None
    ndim = getattr(val, "ndim", None)
    if ndim is not None and ndim != 0:
        return None
    shape = getattr(val, "shape", None)
    if shape is not None and tuple(shape) != ():
        return None
    try:
        return bool(val)
    except Exception:
        return None


def any_value(val: Any) -> bool:
    """Predicate accepting any value (use sparingly in ``noop_params``)."""
    del val
    return True


def one_of(*allowed: Any) -> Callable[[Any], bool]:
    """Build a type-safe predicate matching any entry in *allowed*."""
    options = tuple(allowed)

    def _pred(val: Any) -> bool:
        return any(_safe_matches(val, opt) for opt in options)

    return _pred


def _safe_matches(val: Any, spec: Any) -> bool:
    """Match *val* against *spec* without invoking ``bool(tensor)`` or ``tensor == x``."""
    if callable(spec):
        try:
            return bool(spec(val))
        except Exception:
            return False
    if spec is None:
        return val is None
    if isinstance(spec, bool):
        sb = static_bool_or_none(val)
        return sb is spec
    if is_jax_tracer(val):
        return False
    if isinstance(spec, (int, float, str, bytes)):
        if isinstance(val, bool):
            return False
        if type(val) is type(spec):
            return bool(val == spec)
        cls = type(val)
        top_mod = (getattr(cls, "__module__", "") or "").split(".", 1)[0]
        if top_mod == "numpy" and getattr(val, "ndim", None) == 0:
            item_fn = getattr(val, "item", None)
            if callable(item_fn):
                try:
                    item = item_fn()
                except Exception:
                    return False
                if not isinstance(item, bool) and type(item) is type(spec):
                    return bool(item == spec)
        return False
    if type(spec) is tuple:
        return (
            type(val) is tuple
            and len(val) == len(spec)
            and all(_safe_matches(a, b) for a, b in zip(val, spec))
        )
    if type(spec) is list:
        return (
            type(val) is list
            and len(val) == len(spec)
            and all(_safe_matches(a, b) for a, b in zip(val, spec))
        )
    if type(spec) is dict:
        return (
            type(val) is dict
            and set(val.keys()) == set(spec.keys())
            and all(_safe_matches(val[k], spec[k]) for k in spec)
        )
    if type(spec) is frozenset:
        return type(val) is frozenset and len(val) == len(spec) and val == spec
    return val is spec


def _is_inert_unknown_default(default: Any) -> bool:
    if default is inspect.Parameter.empty:
        return False
    return any(default is inert for inert in _INERT_UNKNOWN_DEFAULTS)


# ---------------------------------------------------------------------------
# Signature cache & CallContract
# ---------------------------------------------------------------------------


def _get_signature(fn: Any) -> inspect.Signature | None:
    if fn is None or not callable(fn):
        return None
    with _SIG_CACHE_LOCK:
        try:
            cached = _SIG_CACHE.get(fn)
        except TypeError:
            cached = None
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return None
    with _SIG_CACHE_LOCK:
        try:
            _SIG_CACHE[fn] = sig
        except TypeError:
            pass
    return sig


@dataclass(frozen=True)
class CallContract:
    """Declarative strict argument contract for a patched upstream callable."""

    name: str
    accepted_params: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    noop_params: Mapping[str, Any] = field(default_factory=dict)
    default_only_params: Mapping[str, Any] = field(default_factory=dict)
    allow_unknown_kwargs: bool = False
    max_positional: int | None = None
    _alias_to_canonical: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        alias_map: dict[str, str] = {}
        for canonical, aliases in self.accepted_params.items():
            for alias in aliases:
                alias_map[alias] = canonical
        object.__setattr__(self, "_alias_to_canonical", alias_map)

    def bind(
        self,
        orig_fn: Any,
        inst_or_none: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> BoundContract | None:
        """Convenience wrapper around :func:`bind_strict`."""
        return bind_strict(orig_fn, inst_or_none, args, kwargs, contract=self)


@dataclass(frozen=True)
class BoundContract:
    """Result of a successful strict contract bind."""

    values: dict[str, Any]
    explicit_names: frozenset[str]
    orig_args: tuple[Any, ...]
    orig_kwargs: dict[str, Any]
    signature: inspect.Signature
    noop_values: dict[str, Any] = field(default_factory=dict)
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


def _bind_strict_with_reason(
    orig_fn: Any,
    inst_or_none: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    contract: CallContract,
) -> tuple[BoundContract | None, str]:
    sig = _get_signature(orig_fn)
    if sig is None:
        return None, "signature_unavailable"

    if contract.max_positional is not None and len(args) > contract.max_positional:
        return None, "too_many_positional_args"

    kw_dict = dict(kwargs)
    try:
        if inst_or_none is None:
            ba = sig.bind(*args, **kw_dict)
        else:
            ba = sig.bind(inst_or_none, *args, **kw_dict)
    except TypeError:
        return None, "bind_type_error"

    params = list(sig.parameters.values())
    self_param_name: str | None = None
    if inst_or_none is not None and params:
        first = params[0]
        if first.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            self_param_name = first.name

    explicit_set: set[str] = set(ba.arguments.keys())
    for param in params:
        if param.kind == inspect.Parameter.VAR_KEYWORD and param.name in ba.arguments:
            explicit_set.update(ba.arguments[param.name].keys())
    if self_param_name is not None:
        explicit_set.discard(self_param_name)

    ba.apply_defaults()

    alias_map = contract._alias_to_canonical
    noop_params = contract.noop_params
    default_only = contract.default_only_params

    values: dict[str, Any] = {}
    values_explicit: set[str] = set()
    noop_values: dict[str, Any] = {}
    extra_kwargs: dict[str, Any] = {}

    for param in params:
        pname = param.name
        if pname == self_param_name:
            continue
        pval = ba.arguments.get(pname, _MISSING)

        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            if pval is not _MISSING and pval:
                return None, f"extra_varargs:{pname}"
            continue

        if param.kind == inspect.Parameter.VAR_KEYWORD:
            if pval is _MISSING or not pval:
                continue
            for ek, ev in pval.items():
                if ek in alias_map:
                    canon = alias_map[ek]
                    if canon in values_explicit:
                        return None, f"duplicate_alias:{canon}"
                    values[canon] = ev
                    values_explicit.add(canon)
                elif ek in noop_params:
                    if not _safe_matches(ev, noop_params[ek]):
                        return None, f"disallowed_noop_kwarg:{ek}"
                    noop_values[ek] = ev
                elif ek in default_only:
                    if not _safe_matches(ev, default_only[ek]):
                        return None, f"non_default_kwarg:{ek}"
                elif contract.allow_unknown_kwargs:
                    extra_kwargs[ek] = ev
                else:
                    return None, f"unknown_kwarg:{ek}"
            continue

        if pname in alias_map:
            canon = alias_map[pname]
            is_exp = pname in explicit_set
            if canon in values_explicit and is_exp:
                return None, f"duplicate_alias:{canon}"
            if canon not in values_explicit:
                values[canon] = pval
                if is_exp:
                    values_explicit.add(canon)
        elif pname in noop_params:
            if not _safe_matches(pval, noop_params[pname]):
                return None, f"disallowed_noop_param:{pname}"
            noop_values[pname] = pval
        elif pname in default_only:
            if not _safe_matches(pval, default_only[pname]):
                return None, f"non_default_param:{pname}"
        else:
            if not _is_inert_unknown_default(param.default):
                return None, f"unknown_param_non_inert_default:{pname}"
            if not _safe_matches(pval, param.default):
                return None, f"unknown_param_overridden:{pname}"

    return (
        BoundContract(
            values=values,
            explicit_names=frozenset(explicit_set),
            orig_args=tuple(args),
            orig_kwargs=kw_dict,
            signature=sig,
            noop_values=noop_values,
            extra_kwargs=extra_kwargs,
        ),
        "ok",
    )


def bind_strict(
    orig_fn: Any,
    inst_or_none: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    contract: CallContract,
) -> BoundContract | None:
    """Strictly bind ``(args, kwargs)`` to *orig_fn* under *contract*, or return ``None``.

    Never raises on signature mismatch, unknown kwargs, extra positional args,
    or traced/tensor predicates — always fails closed by returning ``None``.
    """
    bound, _ = _bind_strict_with_reason(
        orig_fn,
        inst_or_none,
        args,
        kwargs,
        contract=contract,
    )
    return bound


def bind_strict_reason(
    orig_fn: Any,
    inst_or_none: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    contract: CallContract,
) -> tuple[BoundContract | None, str]:
    """Like :func:`bind_strict`, also returning a machine-readable status/decline reason."""
    return _bind_strict_with_reason(
        orig_fn,
        inst_or_none,
        args,
        kwargs,
        contract=contract,
    )


# ---------------------------------------------------------------------------
# Output structure verifier (for convert(verify=True) and AFM_VERIFY=1)
# ---------------------------------------------------------------------------


def _is_tensor_like(val: Any) -> bool:
    return hasattr(val, "shape") and hasattr(val, "dtype")


def _leaf_device_str(val: Any) -> str | None:
    if not hasattr(val, "device"):
        return None
    try:
        dev = getattr(val, "device")
        if callable(dev):
            dev = dev()
        return None if dev is None else str(dev)
    except Exception:
        return None


def _verify_output_rec(ref_out: Any, cand_out: Any, path: str) -> tuple[bool, str]:
    if ref_out is None or cand_out is None:
        if ref_out is cand_out:
            return True, "ok"
        return False, f"{path}: none_mismatch ({type(ref_out).__name__} vs {type(cand_out).__name__})"

    if type(ref_out) is not type(cand_out):
        return (
            False,
            f"{path}: type_mismatch ({type(ref_out).__name__} vs {type(cand_out).__name__})",
        )

    if isinstance(ref_out, dict):
        ref_keys = set(ref_out.keys())
        cand_keys = set(cand_out.keys())
        if ref_keys != cand_keys:
            missing = sorted(map(str, ref_keys - cand_keys))
            extra = sorted(map(str, cand_keys - ref_keys))
            return False, f"{path}: dict_keys_mismatch (missing={missing}, extra={extra})"
        for key in sorted(ref_out.keys(), key=repr):
            ok, reason = _verify_output_rec(ref_out[key], cand_out[key], f"{path}[{key!r}]")
            if not ok:
                return False, reason
        return True, "ok"

    if isinstance(ref_out, (tuple, list)):
        if len(ref_out) != len(cand_out):
            return False, f"{path}: seq_len_mismatch ({len(ref_out)} vs {len(cand_out)})"
        for idx, (r_item, c_item) in enumerate(zip(ref_out, cand_out)):
            ok, reason = _verify_output_rec(r_item, c_item, f"{path}[{idx}]")
            if not ok:
                return False, reason
        return True, "ok"

    ref_tensor = _is_tensor_like(ref_out)
    cand_tensor = _is_tensor_like(cand_out)
    if ref_tensor or cand_tensor:
        if not (ref_tensor and cand_tensor):
            return False, f"{path}: tensor_kind_mismatch"
        try:
            ref_shape = tuple(ref_out.shape)
            cand_shape = tuple(cand_out.shape)
        except Exception:
            return False, f"{path}: shape_access_error"
        if ref_shape != cand_shape:
            return False, f"{path}: shape_mismatch ({ref_shape} vs {cand_shape})"
        if str(ref_out.dtype) != str(cand_out.dtype):
            return False, f"{path}: dtype_mismatch ({ref_out.dtype} vs {cand_out.dtype})"
        ref_dev = _leaf_device_str(ref_out)
        cand_dev = _leaf_device_str(cand_out)
        if ref_dev != cand_dev:
            return False, f"{path}: device_mismatch ({ref_dev!r} vs {cand_dev!r})"
        return True, "ok"

    if is_dataclass(ref_out) and not isinstance(ref_out, type):
        for f in fields(ref_out):
            ok, reason = _verify_output_rec(
                getattr(ref_out, f.name),
                getattr(cand_out, f.name),
                f"{path}.{f.name}",
            )
            if not ok:
                return False, reason
        return True, "ok"

    return True, "ok"


def verify_output_structure(ref_out: Any, cand_out: Any) -> tuple[bool, str]:
    """Verify exact container types, tuple arity, dict keys, and tensor ``(shape, dtype, device)``."""
    return _verify_output_rec(ref_out, cand_out, "$")


def _verify_cache_get(plugin: str, op: str, mod: Any, gen_key: Any) -> str | None:
    if mod is None:
        return None
    key = (str(plugin), str(op))
    with _VERIFY_CACHE_LOCK:
        try:
            slot = _VERIFY_CACHE.get(mod)
        except TypeError:
            return None
        if slot is None:
            return None
        entry = slot.get(key)
    if entry is None:
        return None
    status, cached_gen = entry
    if cached_gen != gen_key:
        return None
    return status


def _verify_cache_set(plugin: str, op: str, mod: Any, status: str, gen_key: Any) -> None:
    if mod is None:
        return
    key = (str(plugin), str(op))
    with _VERIFY_CACHE_LOCK:
        try:
            slot = _VERIFY_CACHE.get(mod)
            if slot is None:
                slot = {}
                _VERIFY_CACHE[mod] = slot
        except TypeError:
            return
        slot[key] = (status, gen_key)


def is_verify_declined(plugin: str, op: str, mod: Any, *, gen_key: Any = None) -> bool:
    """Return True if ``AFM_VERIFY=1`` previously failed structure verification for *(plugin, op, mod)*."""
    if not verify_enabled():
        return False
    return _verify_cache_get(plugin, op, mod, gen_key) == "failed"


def maybe_verify_output(
    plugin: str,
    op: str,
    mod: Any,
    orig_call: Callable[[], Any],
    cand_out: Any,
    *,
    gen_key: Any = None,
) -> Any:
    """Verify *cand_out* against *orig_call()* once per ``(plugin, op, mod, gen_key)`` when ``AFM_VERIFY=1``.

    On mismatch, records a ``verify_mismatch:<reason>`` decline, caches failure
    for future calls on that module/generation, and returns ``ref_out``.
    """
    if not verify_enabled():
        return cand_out
    cached = _verify_cache_get(plugin, op, mod, gen_key)
    if cached in ("passed", "ref_error"):
        return cand_out
    if cached == "failed":
        return orig_call()
    try:
        ref_out = orig_call()
    except (ModuleNotFoundError, ImportError, RuntimeError, ValueError, NotImplementedError, TypeError) as exc:
        _verify_cache_set(plugin, op, mod, "ref_error", gen_key)
        logger.warning(
            "AFM_VERIFY=1 skipped for %s.%s: reference call raised %s: %s",
            plugin,
            op,
            type(exc).__name__,
            exc,
        )
        return cand_out
    ok, reason = verify_output_structure(ref_out, cand_out)
    if ok:
        _verify_cache_set(plugin, op, mod, "passed", gen_key)
        return cand_out
    _verify_cache_set(plugin, op, mod, "failed", gen_key)
    record_decline(plugin, op, f"verify_mismatch:{reason}")
    return ref_out


def reset_verify_cache() -> None:
    """Clear all cached ``AFM_VERIFY=1`` per-instance verification outcomes."""
    with _VERIFY_CACHE_LOCK:
        _VERIFY_CACHE.clear()


__all__ = [
    "BoundContract",
    "CallContract",
    "any_value",
    "bind_strict",
    "bind_strict_reason",
    "force_override_enabled",
    "get_dispatch_stats",
    "is_jax_tracer",
    "is_verify_declined",
    "maybe_verify_output",
    "one_of",
    "record_decline",
    "record_dispatch",
    "reset_dispatch_stats",
    "reset_verify_cache",
    "sanitize_verify_kwargs",
    "static_bool_or_none",
    "verify_enabled",
    "verify_output_structure",
]
