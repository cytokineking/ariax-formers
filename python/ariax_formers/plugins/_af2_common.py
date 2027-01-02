# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Shared zero-patch harness for the AF2 JAX ecosystem.

Implements the seam specification in ``docs/ARCHITECTURE.md`` across
ColabDesign, ColabFold, AlphaFold 2, and BindCraft2:
  1. Reversible, idempotent patch registry with descriptor-preserving restore
     and per-wrapper re-entrancy guards.
  2. Injectable ``Af2NativeBackend`` wrapping ``ariax_formers.jax.trunk_ops``
     so CPU/JAX/Haiku tests can verify routing, slab caching, RNG alignment,
     and fail-open fallback without requiring a live GPU.
  3. Strict fail-open eligibility predicate evaluated BEFORE any Haiku RNG or
     ``SafeKey`` mutation, with atomic ``PRNGSequence`` snapshot/rollback on
     unexpected backend decline.
  4. Two-tier hybrid weight-slab caching backed by ``GLOBAL_HOST_SLAB_CACHE``:
       - Tier 1 (Outer AOT host seam): prepacks concrete host ``params`` into
         ``PackedModelSlabs`` and passes them as traced PyTree inputs (zero
         repack, zero XLA recompile across ColabFold model 1..5 rotation).
       - Tier 2 (Trace-time hoisted fallback at ``AlphaFold.__call__``):
         packs once strictly outside ``hk.while_loop`` / ``hk.fori_loop`` and
         cleans up in ``finally``.
  5. Exact Haiku RNG advancement on native paths and Stage 1 high-``N_msa``
     pair-only dispatch via per-block 1-block pair slabs over ``jax.lax.scan``.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
import functools
import importlib
import importlib.util
import inspect
import logging
import os
import sys
import threading
import types
from typing import Any, Callable, Iterator, Mapping, Sequence
import weakref

from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.core import env as afm_env
from ariax_formers.core.patch_manager import PATCH_MANAGER, current_patch_source
from ariax_formers.jax import prng_compat
from ariax_formers.plugins import PatchResult, UpstreamPlugin, should_skip_candidate_module
from ariax_formers.plugins._slab_cache import (
    GLOBAL_HOST_SLAB_CACHE,
    HostSlabCache,
    PackedModelSlabs,
    _is_array_or_base_writeable,
    current_trace_slabs,
    trace_slab_scope,
)

logger = logging.getLogger("ariax_formers.plugins.af2")

# Internal keys injected temporarily at Tier-1 host seam and stripped before
# calling upstream AlphaFold code so callers/ensemble slicing never see them.
SLABS_BATCH_KEY = "_afm_slabs"
PAIR_STEPS_BATCH_KEY = "_afm_pair_steps"
EXTRA_EMPTY_BATCH_KEY = "_afm_extra_mask_proven_empty"
LEGACY_EXTRA_EMPTY_BATCH_KEY = "_tc2_extra_mask_proven_empty"

_EVO_SCOPE = "alphafold/alphafold_iteration/evoformer/evoformer_iteration"
_TMPL_SCOPE = "alphafold/alphafold_iteration/evoformer/template_embedding"
_EXTRA_SCOPE = "alphafold/alphafold_iteration/evoformer/extra_msa_stack"
_SM_SCOPE = "alphafold/alphafold_iteration/structure_module"

_RATE_MSA_ROW = 0.15
_RATE_PAIR = 0.25
_RATE_SM = 0.10
_MAX_L = 2048
_MAX_NATIVE_S = 8
_MAX_DEEP_MSA_S = 512
_MAX_EVO_BLOCKS = 48
_MAX_EXTRA_BLOCKS = 4
_MAX_TMPL_BLOCKS = 2
_MAX_SM_LAYERS = 8

# Secondary host cache for Stage-1 per-block stacked pair slabs ([N, blk_bytes]).
_PAIR_STEP_SLAB_CACHE = HostSlabCache(max_entries=16)

_LOG_LOCK = threading.Lock()
_LOGGED_REASONS: set[tuple[str, str]] = set()
_REENTRANCY_LOCAL = threading.local()
_TRACE_META_LOCAL = threading.local()

_NATIVE_DIMS_LOCK = threading.RLock()
_NATIVE_DIMS_LAST: dict[str, tuple[int, int, int]] = {}
_NATIVE_DIMS_UNIQUE: dict[str, set[tuple[int, int, int]]] = {}
_NATIVE_DIMS_COUNTS: dict[str, int] = {}
_RUN_MODEL_FLAT_SCAN_CACHE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _record_af2_native_dims(stage: str, *, n_msa: int, l_dim: int, n_extra: int) -> None:
    """Record realized ``(N_msa, L, N_extra)`` dimensions at native dispatch time."""
    dims = (int(n_msa), int(l_dim), int(n_extra))
    with _NATIVE_DIMS_LOCK:
        _NATIVE_DIMS_LAST[stage] = dims
        _NATIVE_DIMS_UNIQUE.setdefault(stage, set()).add(dims)
        _NATIVE_DIMS_COUNTS[stage] = _NATIVE_DIMS_COUNTS.get(stage, 0) + 1


def get_af2_native_dims_telemetry() -> dict[str, Any]:
    """Return a snapshot of realized ``(N_msa, L, N_extra)`` native dispatch dims."""
    with _NATIVE_DIMS_LOCK:
        return {
            "last": dict(_NATIVE_DIMS_LAST),
            "unique": {k: sorted(v) for k, v in _NATIVE_DIMS_UNIQUE.items()},
            "counts": dict(_NATIVE_DIMS_COUNTS),
        }


def reset_af2_native_dims_telemetry() -> None:
    """Clear realized native dispatch dimension telemetry."""
    with _NATIVE_DIMS_LOCK:
        _NATIVE_DIMS_LAST.clear()
        _NATIVE_DIMS_UNIQUE.clear()
        _NATIVE_DIMS_COUNTS.clear()


def _run_model_uses_flat_scan_keys(raw_apply: Callable[..., Any]) -> bool:
    """Return True iff *raw_apply* explicitly uses flat ``split(key, num_recycle + 1)`` + ``lax.scan``.

    Stock ``while_loop`` ``RunModel.apply`` (and any un-inspectable callable)
    defaults to sequential ``k, sk = jax.random.split(k)`` splitting.
    """
    code = getattr(raw_apply, "__code__", None)
    key_obj = code if code is not None else raw_apply
    try:
        cached = _RUN_MODEL_FLAT_SCAN_CACHE.get(key_obj)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    is_flat_scan = False
    try:
        src = inspect.getsource(raw_apply)
        norm = "".join(src.split())
        has_while = "while_loop" in src
        has_scan = "lax.scan(" in norm
        has_flat_split = "random.split(" in norm and "num_recycle+1)" in norm
        is_flat_scan = bool(has_scan and has_flat_split and not has_while)
    except (OSError, TypeError):
        is_flat_scan = False
    try:
        _RUN_MODEL_FLAT_SCAN_CACHE[key_obj] = is_flat_scan
    except TypeError:
        pass
    return is_flat_scan


def _split_recycle_keys(key_arg: Any, num_recycle: int, *, sequential: bool) -> list[Any]:
    """Generate per-recycle PRNG keys matching either ``while_loop`` or flat ``scan``."""
    import jax  # type: ignore

    n_rec = int(num_recycle)
    if n_rec <= 0:
        return [key_arg]
    if not sequential:
        return list(jax.random.split(key_arg, n_rec + 1))
    cur = key_arg
    keys: list[Any] = []
    for _ in range(n_rec):
        cur, sub = jax.random.split(cur)
        keys.append(sub)
    keys.append(cur)
    return keys


# ---------------------------------------------------------------------------
# Environment / strictness / fail-open helpers
# ---------------------------------------------------------------------------


def strict_mode(explicit_strict: bool = False) -> bool:
    """Return True if strict error propagation is requested."""
    return bool(explicit_strict or afm_env.get_env_bool("AFM_AUTO_PATCH_STRICT", default=False))


def force_bf16_enabled() -> bool:
    """Strict opt-in for running native BF16 trunk when ``gc.bfloat16`` is False."""
    return afm_env.get_env_raw("AFM_FORCE_BF16", default="0") == "1"


def stage1_pair_only_enabled() -> bool:
    """Return True when Stage-1 high-``N_msa`` pair-only acceleration is enabled."""
    return afm_env.get_env_bool("AFM_STAGE1_PAIR_ONLY", default=True)


def deep_msa_t0_enabled() -> bool:
    """Return True when Phase 2A deep-MSA T0 forward inference (9 <= S <= 512) is enabled."""
    return afm_env.get_env_bool("AFM_DEEP_MSA_T0", default=True)


def _can_route_deep_msa_t0(
    backend: Any,
    n_msa: int,
    is_training: Any,
    skip_all_dropout: bool,
    *ad_objs: Any,
) -> bool:
    if n_msa <= _MAX_NATIVE_S or n_msa > _MAX_DEEP_MSA_S:
        return False
    if not deep_msa_t0_enabled():
        return False
    if _is_deep_msa_t0_suppressed():
        return False
    sup_fn = getattr(backend, "supports_deep_msa_t0", None)
    if not (callable(sup_fn) and sup_fn()):
        return False
    if not skip_all_dropout:
        return False
    if _is_jax_tracer(is_training) or is_training is not False:
        return False
    if _is_ad_tracer_or_trace(*ad_objs):
        return False
    return True


class _DeepT0Declined(Exception):
    """Raised inside a deep-MSA T0 custom_vjp primal when the backend declines."""


def _zero_cotangent_like(leaf: Any) -> Any:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore

    if leaf is None or not hasattr(leaf, "shape") or not hasattr(leaf, "dtype"):
        return None
    try:
        if jnp.issubdtype(leaf.dtype, jnp.inexact):
            return jnp.zeros_like(leaf)
    except Exception:
        pass
    return jnp.zeros(leaf.shape, dtype=jax.dtypes.float0)


def _replace_stack_acts(
    stack_args: tuple[Any, ...], m_in: Any, z_in: Any, packed_tuple: bool
) -> tuple[Any, ...]:
    if not stack_args:
        return stack_args
    first = stack_args[0]
    if packed_tuple and isinstance(first, tuple) and len(first) >= 1 and isinstance(first[0], Mapping):
        new_acts = dict(first[0])
        new_acts["msa"] = m_in
        new_acts["pair"] = z_in
        return ((new_acts, *first[1:]), *stack_args[1:])
    if isinstance(first, Mapping):
        new_acts = dict(first)
        new_acts["msa"] = m_in
        new_acts["pair"] = z_in
        return (new_acts, *stack_args[1:])
    return stack_args


def _extract_stack_msa_pair(out: Any) -> tuple[Any, Any]:
    cur = out
    while isinstance(cur, tuple) and cur:
        cur = cur[0]
    if isinstance(cur, Mapping):
        return cur["msa"], cur["pair"]
    raise TypeError(f"Unexpected Evoformer stack fallback output: {type(out).__name__}")


def _call_deep_t0_with_custom_vjp(
    *,
    msa_call: Any,
    pair_call: Any,
    seq_mask: Any,
    msa_mask: Any,
    evo_slab: Any,
    params_obj: Any,
    frame: Any,
    primal_fn: Callable[[Any, Any, Any, Any, Any], tuple[Any, Any]],
    fallback_fn: Callable[[Any, Any, Any, Any], tuple[Any, Any]],
) -> tuple[Any, Any]:
    """Wrap forward-only deep-MSA T0 ``nosave`` calls so cached JITs remain AD-safe."""
    import jax  # type: ignore

    def _primal(m_: Any, z_: Any, sm_: Any, mm_: Any, slab_: Any, p_: Any) -> tuple[Any, Any]:
        del p_
        return primal_fn(m_, z_, sm_, mm_, slab_)

    def _fwd(m_: Any, z_: Any, sm_: Any, mm_: Any, slab_: Any, p_: Any) -> tuple[tuple[Any, Any], Any]:
        def _fb(m_in: Any, z_in: Any, sm_in: Any, mm_in: Any, p_in: Any) -> tuple[Any, Any]:
            swapped = False
            old_p = None
            if frame is not None and p_in is not None:
                try:
                    old_p = frame.params
                    frame.params = p_in
                    swapped = True
                except Exception:
                    swapped = False
            try:
                with _trace_meta_scope(_TraceMeta(suppress_deep_msa_t0=True)):
                    return fallback_fn(m_in, z_in, sm_in, mm_in)
            finally:
                if swapped:
                    frame.params = old_p

        out, vjp_fn = jax.vjp(_fb, m_, z_, sm_, mm_, p_)
        return out, (vjp_fn, slab_)

    def _bwd(res: Any, g: Any) -> tuple[Any, ...]:
        vjp_fn, slab_ = res
        dm, dz, dsm, dmm, dp = vjp_fn(g)
        dslab = jax.tree_util.tree_map(_zero_cotangent_like, slab_)
        return dm, dz, dsm, dmm, dslab, dp

    shim = jax.custom_vjp(_primal)
    shim.defvjp(_fwd, _bwd)
    return shim(msa_call, pair_call, seq_mask, msa_mask, evo_slab, params_obj)


def _log_once(plugin_name: str, reason: str) -> None:
    key = (str(plugin_name), str(reason))
    with _LOG_LOCK:
        if key in _LOGGED_REASONS:
            return
        _LOGGED_REASONS.add(key)
    logger.info("ariax-formers[%s] fail-open: %s", plugin_name, reason)


def _reset_logged_reasons() -> None:
    with _LOG_LOCK:
        _LOGGED_REASONS.clear()


def _fail_open(
    plugin_name: str,
    reason: str,
    *,
    strict: bool = False,
    soft: bool = False,
    exc: BaseException | None = None,
) -> None:
    if not soft and strict_mode(strict):
        if exc is not None:
            raise exc
        raise RuntimeError(f"ariax-formers[{plugin_name}] strict failure: {reason}")
    _log_once(plugin_name, reason)


def is_module_available(pkg_name: str) -> bool:
    """Check module availability without forcing an import of *pkg_name*."""
    if pkg_name in sys.modules:
        return sys.modules[pkg_name] is not None
    try:
        return importlib.util.find_spec(pkg_name) is not None
    except (ImportError, ValueError):
        return False


def safe_import_module(mod_name: str, *, allow_bindcraft: bool = False) -> Any | None:
    """Return loaded or importable module object, or ``None`` if absent.

    Refuses dynamic ``bindcraft.*`` imports unless already present in
    ``sys.modules`` or explicitly opted in via ``allow_bindcraft=True``.
    """
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    if (mod_name == "bindcraft" or mod_name.startswith("bindcraft.")) and not allow_bindcraft:
        return None
    try:
        return importlib.import_module(mod_name)
    except (ModuleNotFoundError, ImportError):
        return None


# ---------------------------------------------------------------------------
# Config / array / JAX / Haiku helpers
# ---------------------------------------------------------------------------


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    getter = getattr(cfg, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            try:
                val = getter(key)
                return default if val is None else val
            except Exception:
                return default
    return getattr(cfg, key, default)


def _cfg_bool(cfg: Any, key: str, default: bool = False) -> bool:
    val = _cfg_get(cfg, key, default)
    try:
        return bool(val)
    except Exception:
        return default


def _is_jax_tracer(x: Any) -> bool:
    if x is None:
        return False
    try:
        import jax  # type: ignore
    except Exception:
        return False
    for mod in (getattr(jax, "core", None), getattr(getattr(jax, "extend", None), "core", None)):
        tracer_cls = getattr(mod, "Tracer", None) if mod is not None else None
        if tracer_cls is not None and isinstance(x, tracer_cls):
            return True
    return False


def _tree_has_tracer(tree: Any) -> bool:
    if tree is None:
        return False
    if isinstance(tree, Mapping):
        return any(_tree_has_tracer(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return any(_tree_has_tracer(v) for v in tree)
    return _is_jax_tracer(tree)


def _is_tensor_like(x: Any) -> bool:
    return x is not None and hasattr(x, "shape") and hasattr(x, "dtype") and hasattr(x, "ndim")


_FP16_HALF_DTYPES: frozenset[str] = frozenset({"float16", "fp16", "f16"})


def _is_half_dtype_float16(global_config: Any) -> bool:
    """Return True when ``global_config.half_dtype`` explicitly selects FP16."""
    if global_config is None:
        return False
    val = _cfg_get(global_config, "half_dtype", None)
    if val is None:
        return False
    name = getattr(val, "name", None)
    text = str(val if name is None else name).strip().lower()
    return text in _FP16_HALF_DTYPES


def _is_bfloat16(x: Any) -> bool:
    if not _is_tensor_like(x):
        return False
    dt = getattr(x, "dtype", None)
    name = getattr(dt, "name", None)
    if name is not None:
        return str(name).lower() == "bfloat16"
    return "bfloat16" in str(dt).lower()


def _is_concrete_all_zero(arr: Any) -> bool:
    if arr is None:
        return False
    if _is_tensor_like(arr) and int(getattr(arr, "ndim", 0)) >= 1 and any(int(d) == 0 for d in arr.shape):
        return True
    if _is_jax_tracer(arr):
        return False
    try:
        import numpy as np

        np_arr = np.asarray(arr)
        return not bool(np.any(np_arr != 0))
    except Exception:
        return False


def _resolve_dropout_flags(is_training: Any, global_config: Any) -> tuple[Any, bool]:
    """Return ``(use_dropout_val, skip_all_dropout)`` safely for traced or concrete bools."""
    if _cfg_bool(global_config, "deterministic", False):
        return False, True
    if _cfg_bool(global_config, "eval_dropout", False):
        return True, False
    if is_training is None:
        return False, True
    if _is_jax_tracer(is_training):
        return is_training, False
    if isinstance(is_training, (bool, int)):
        active = bool(is_training)
        return active, not active
    try:
        import numpy as np

        if isinstance(is_training, (np.bool_, np.integer)):
            active = bool(is_training)
            return active, not active
        if _is_tensor_like(is_training) and int(getattr(is_training, "ndim", -1)) == 0:
            active = bool(np.asarray(is_training).item())
            return active, not active
    except Exception:
        if _is_tensor_like(is_training) and int(getattr(is_training, "ndim", -1)) == 0:
            return is_training, False
    return False, True


def _resolve_sm_dropout_flags(is_training: Any, global_config: Any) -> tuple[Any, bool]:
    """Resolve StructureModule dropout strictly from ``(is_training, deterministic)``.

    Upstream monomer and multimer StructureModule ignore ``global_config.eval_dropout``.
    """
    if _cfg_bool(global_config, "deterministic", False):
        return False, True
    if is_training is None:
        return False, True
    if _is_jax_tracer(is_training):
        return is_training, False
    if isinstance(is_training, (bool, int)):
        active = bool(is_training)
        return active, not active
    try:
        import numpy as np

        if isinstance(is_training, (np.bool_, np.integer)):
            active = bool(is_training)
            return active, not active
        if _is_tensor_like(is_training) and int(getattr(is_training, "ndim", -1)) == 0:
            active = bool(np.asarray(is_training).item())
            return active, not active
    except Exception:
        if _is_tensor_like(is_training) and int(getattr(is_training, "ndim", -1)) == 0:
            return is_training, False
    return False, True


def _resolve_promoted_subbatch_size(
    gc: Any,
    *,
    plugin_name: str,
    total_len: int = 0,
    msa_len: int = 0,
    is_training: bool = False,
) -> tuple[bool, Any]:
    """Return ``(should_update, promoted_value)`` for stock ``subbatch_size=4`` cliffs."""
    if gc is None:
        return False, None
    raw_override = str(os.environ.get("AFM_SUBBATCH_SIZE", "") or "").strip()
    cur_sb = _cfg_get(gc, "subbatch_size", None)
    if raw_override.lower() == "keep":
        return False, cur_sb
    if raw_override:
        if raw_override.lower() == "none":
            return (cur_sb is not None), None
        try:
            val = int(raw_override)
        except ValueError:
            return False, cur_sb
        return (cur_sb != val), val
    if cur_sb != 4:
        return False, cur_sb
    if plugin_name == "colabfold":
        if is_training or total_len > 1024:
            return False, cur_sb
        return True, int(max(total_len, msa_len, 1024))
    return False, cur_sb


def _set_subbatch_size(gc: Any, value: Any) -> tuple[bool, Any]:
    """Mutate ``gc.subbatch_size`` (unlocking ConfigDict if needed) and return ``(changed, prev)``."""
    if gc is None:
        return False, None
    prev = _cfg_get(gc, "subbatch_size", None)
    if prev == value:
        return False, prev
    unlocked = getattr(gc, "unlocked", None)
    is_locked = bool(getattr(gc, "is_locked", False))
    try:
        if is_locked and callable(unlocked):
            with unlocked():
                gc["subbatch_size"] = value
        elif isinstance(gc, Mapping) and hasattr(gc, "__setitem__"):
            gc["subbatch_size"] = value
        else:
            setattr(gc, "subbatch_size", value)
        return True, prev
    except Exception:
        return False, prev


def _call_with_supported_kwargs(
    fn: Callable[..., Any],
    *args: Any,
    optional_kwargs: Mapping[str, Any] | None = None,
    **required_kwargs: Any,
) -> Any:
    """Invoke *fn* forwarding only optional kwargs accepted by its signature."""
    kw = dict(required_kwargs)
    if optional_kwargs:
        sig = _make_sig_binder(fn)
        has_var_kw = sig is not None and any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        for k, v in optional_kwargs.items():
            if v is None:
                continue
            if has_var_kw or (sig is not None and k in sig.parameters):
                kw[k] = v
    return fn(*args, **kw)


def _sig_accepts(fn: Callable[..., Any], *names: str) -> bool:
    sig = _make_sig_binder(fn)
    if sig is None:
        return False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return True
    return all(n in sig.parameters for n in names)


def _draw_single_block_pair_masks(
    k_tm_out: Any,
    k_tm_in: Any,
    k_ta_start: Any,
    k_ta_end: Any,
    l_dim: int,
    use_dropout: Any,
    *,
    tm_rate: float = _RATE_PAIR,
    ta_rate: float = _RATE_PAIR,
) -> tuple[Any, Any]:
    """Exact 4-key block dropout masks via Track-1 helper or bit-identical JAX fallback."""
    import jax.numpy as jnp  # type: ignore
    from ariax_formers.jax import prng_pack

    helper = getattr(prng_pack, "draw_single_block_pair_masks", None)
    if callable(helper):
        kp, kr = helper(
            k_tm_out,
            k_tm_in,
            k_ta_start,
            k_ta_end,
            int(l_dim),
            use_dropout,
            tm_rate=float(tm_rate),
            ta_rate=float(ta_rate),
        )
        if int(getattr(kp, "ndim", 0)) == 3:
            kp = kp[None]
        return kp, jnp.asarray(kr, dtype=jnp.float32).reshape((-1,))[:1]

    tm_kr = prng_pack._weak_keep_rate(float(tm_rate), use_dropout)
    ta_kr = prng_pack._weak_keep_rate(float(ta_rate), use_dropout)
    k0 = prng_pack._draw_u8(k_tm_out, tm_kr, (1, int(l_dim), 128))[0]
    k1 = prng_pack._draw_u8(k_tm_in, tm_kr, (1, int(l_dim), 128))[0]
    k2 = prng_pack._draw_u8(k_ta_start, ta_kr, (1, int(l_dim), 128))[0]
    k3 = prng_pack._draw_u8(k_ta_end, ta_kr, (int(l_dim), 1, 128))[:, 0, :]
    keep_pair = jnp.stack([k0, k1, k2, k3], axis=0)[None]
    pair_kr = jnp.asarray(ta_kr, jnp.bfloat16).astype(jnp.float32).reshape((1,))
    return keep_pair, pair_kr


def _normalize_empty_extra_mask(extra_msa_mask: Any, l_dim: int) -> Any:
    """Normalize ``(0, L)`` or ``(N, L)`` all-zero mask to ``(1, L)`` uint8/same shape."""
    import jax.numpy as jnp  # type: ignore

    if not _is_tensor_like(extra_msa_mask) or int(extra_msa_mask.ndim) != 2:
        return extra_msa_mask
    n_rows = int(extra_msa_mask.shape[0])
    if n_rows == 0:
        return jnp.zeros((1, int(l_dim)), dtype=jnp.uint8)
    if n_rows > 1:
        return extra_msa_mask[:1]
    return extra_msa_mask


def _stop_grad_tree(tree: Any) -> Any:
    import jax  # type: ignore

    return jax.tree_util.tree_map(
        lambda x: jax.lax.stop_gradient(x) if _is_tensor_like(x) else x,
        tree,
    )


def _import_haiku_base() -> tuple[Any | None, Any | None]:
    try:
        import haiku as hk  # type: ignore
        import haiku._src.base as hk_base  # type: ignore

        return hk, hk_base
    except Exception:
        return None, None


def get_current_haiku_frame() -> Any | None:
    """Safely return active Haiku ``Frame``, or ``None`` outside ``hk.transform``."""
    _, hk_base = _import_haiku_base()
    if hk_base is None:
        return None
    stack = getattr(hk_base, "frame_stack", None)
    if stack is not None and len(stack) == 0:
        return None
    try:
        return hk_base.current_frame()
    except (IndexError, ValueError, RuntimeError):
        return None


def _is_haiku_running_init() -> bool:
    hk, _ = _import_haiku_base()
    if hk is None:
        return False
    try:
        return bool(hk.running_init())
    except (IndexError, ValueError, RuntimeError):
        return False


def _current_trace_token() -> object:
    try:
        import jax._src.core as jcore  # type: ignore

        tc = getattr(jcore, "trace_ctx", None)
        if tc is not None:
            return id(getattr(tc, "trace", None))
    except Exception:
        pass
    return 0


def _in_active_jax_trace() -> bool:
    """Return True inside jax.jit / jax.grad / jax.make_jaxpr (non-EvalTrace)."""
    try:
        import jax._src.core as jcore  # type: ignore

        tc = getattr(jcore, "trace_ctx", None)
        eval_t = getattr(jcore, "eval_trace", None)
        if tc is not None and eval_t is not None:
            return getattr(tc, "trace", eval_t) is not eval_t
    except Exception:
        pass
    return False


def _active_rng_seq(frame: Any | None) -> Any | None:
    if frame is None:
        return None
    rng_stack = getattr(frame, "rng_stack", None)
    if rng_stack is None:
        return None
    try:
        if len(rng_stack) == 0:
            return None
        return rng_stack.peek()
    except (IndexError, ValueError, AttributeError):
        return None


def _snapshot_rng_state(frame: Any | None) -> tuple[Any | None, Any]:
    seq = _active_rng_seq(frame)
    if seq is None or not hasattr(seq, "internal_state"):
        return None, None
    return seq, seq.internal_state


def _restore_rng_state(snapshot: tuple[Any | None, Any]) -> None:
    seq, state = snapshot
    if seq is not None and state is not None and hasattr(seq, "replace_internal_state"):
        seq.replace_internal_state(state)


class _HaikuFrameDirtyError(RuntimeError):
    """Raised when a speculative adapter mutated Haiku params before declining/failing."""


def _snapshot_haiku_frame_state(frame: Any | None) -> tuple[Any, ...] | None:
    """Snapshot mutable Haiku frame counters, used names, RNG state, and param keys."""
    if frame is None:
        return None
    rng_snap = _snapshot_rng_state(frame)
    c_saved: dict[Any, int] | None = None
    u_saved: set[Any] | None = None
    try:
        c_stack = getattr(frame, "counter_stack", None)
        if c_stack is not None and len(c_stack) > 0:
            c_saved = dict(c_stack.peek())
    except Exception:
        c_saved = None
    try:
        u_stack = getattr(frame, "used_names_stack", None)
        if u_stack is not None and len(u_stack) > 0:
            u_saved = set(u_stack.peek())
    except Exception:
        u_saved = None
    params = getattr(frame, "params", None)
    param_keys = frozenset(params.keys()) if isinstance(params, Mapping) else None
    return (frame, rng_snap, c_saved, u_saved, param_keys)


def _restore_haiku_frame_state(snapshot: tuple[Any, ...] | None) -> bool:
    """Restore Haiku frame counters/used_names/RNG iff no new parameter keys were created.

    Returns ``True`` when the frame is clean (safe to fall back to ``orig_fn``),
    or ``False`` if new parameters were created on an unfrozen frame.
    """
    if snapshot is None:
        return True
    frame, rng_snap, c_saved, u_saved, param_keys = snapshot
    params = getattr(frame, "params", None)
    if param_keys is not None and isinstance(params, Mapping):
        if frozenset(params.keys()) != param_keys:
            return False
    _restore_rng_state(rng_snap)
    if c_saved is not None:
        try:
            c_top = frame.counter_stack.peek()
            c_top.clear()
            c_top.update(c_saved)
        except Exception:
            return False
    if u_saved is not None:
        try:
            u_top = frame.used_names_stack.peek()
            u_top.clear()
            u_top.update(u_saved)
        except Exception:
            return False
    return True


def _has_non_inert_unknown_kwargs(
    kwargs: Mapping[str, Any],
    allowed: frozenset[str],
) -> bool:
    """Return True if *kwargs* contains any key outside *allowed* with a non-inert value."""
    for k, v in kwargs.items():
        if k in allowed:
            continue
        if v is not None and v is not False:
            return True
    return False


def _advance_maybe_rng_key(count: int) -> None:
    if count <= 0:
        return
    hk, _ = _import_haiku_base()
    if hk is None:
        return
    for _ in range(int(count)):
        hk.maybe_next_rng_key()


def _clone_safekey_if_unused(safe_key: Any) -> Any:
    if safe_key is None:
        return None
    if getattr(safe_key, "_used", False):
        return None
    raw_key = getattr(safe_key, "_key", None)
    if raw_key is None:
        return None
    return prng_compat.wrap_like_safekey(safe_key, raw_key)


def _raw_key_from_safekey(safe_key: Any) -> Any:
    if safe_key is None:
        return None
    return getattr(safe_key, "_key", safe_key)


def _advance_extra_carry_safekey(like_safe_key: Any, subkey: Any, num_blocks: int) -> Any:
    """Advance an ExtraMSA root key by ``num_blocks`` ``split(k, 2)[0]`` carry steps."""
    import jax  # type: ignore

    raw_k = _raw_key_from_safekey(subkey if subkey is not None else like_safe_key)
    if raw_k is None:
        return like_safe_key
    k = raw_k
    for _ in range(max(0, int(num_blocks))):
        k = jax.random.split(k, 2)[0]
    if like_safe_key is not None:
        return prng_compat.wrap_like_safekey(like_safe_key, k)
    return prng_compat.SafeKey(k)


def _stable_rot_to_quat(rot: Any) -> Any:
    """Numerically stable SO(3) ``[..., 3, 3]`` -> unit ``[w, x, y, z]`` quaternion.

    Uses Shepperd's 4-branch largest-component formula with double-where-safe
    square roots so gradients are finite everywhere (including at ``I_3`` and
    180-degree rotations) and aligns signs across leading iterations.
    Matches ``quat_affine.QUAT_TO_ROT`` convention identically.
    """
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore

    r = jnp.asarray(rot)
    r00, r01, r02 = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    r10, r11, r12 = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    r20, r21, r22 = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]

    # Diagonal traces: t0 = 4w^2, t1 = 4x^2, t2 = 4y^2, t3 = 4z^2 (sum == 4).
    t0 = 1.0 + r00 + r11 + r22
    t1 = 1.0 + r00 - r11 - r22
    t2 = 1.0 - r00 + r11 - r22
    t3 = 1.0 - r00 - r11 + r22

    # Clamp inside sqrt so unselected branches never produce NaN gradients.
    eps = jnp.asarray(1e-12, dtype=r.dtype)
    s0 = jnp.sqrt(jnp.maximum(t0, eps))
    s1 = jnp.sqrt(jnp.maximum(t1, eps))
    s2 = jnp.sqrt(jnp.maximum(t2, eps))
    s3 = jnp.sqrt(jnp.maximum(t3, eps))

    inv0 = 0.5 / s0
    inv1 = 0.5 / s1
    inv2 = 0.5 / s2
    inv3 = 0.5 / s3

    q0 = jnp.stack([0.5 * s0, (r21 - r12) * inv0, (r02 - r20) * inv0, (r10 - r01) * inv0], axis=-1)
    q1 = jnp.stack([(r21 - r12) * inv1, 0.5 * s1, (r01 + r10) * inv1, (r02 + r20) * inv1], axis=-1)
    q2 = jnp.stack([(r02 - r20) * inv2, (r01 + r10) * inv2, 0.5 * s2, (r12 + r21) * inv2], axis=-1)
    q3 = jnp.stack([(r10 - r01) * inv3, (r02 + r20) * inv3, (r12 + r21) * inv3, 0.5 * s3], axis=-1)

    use0 = (t0 >= t1) & (t0 >= t2) & (t0 >= t3)
    use1 = (t1 >= t2) & (t1 >= t3)
    use2 = t2 >= t3
    q = jnp.where(
        use0[..., None],
        q0,
        jnp.where(use1[..., None], q1, jnp.where(use2[..., None], q2, q3)),
    )
    q = q / jnp.maximum(jnp.linalg.norm(q, axis=-1, keepdims=True), eps)

    if int(q.ndim) >= 2 and int(q.shape[0]) > 1:
        def _align_step(q_prev: Any, q_cur: Any) -> tuple[Any, Any]:
            dot = jnp.sum(q_prev * q_cur, axis=-1, keepdims=True)
            q_aligned = jnp.where(dot < 0.0, -q_cur, q_cur)
            return q_aligned, q_aligned

        _, q_rest = jax.lax.scan(_align_step, q[0], q[1:])
        q = jnp.concatenate([q[:1], q_rest], axis=0)
    return q


def _infer_model_family(config: Any, global_config: Any = None, params: Any = None) -> str:
    explicit = _cfg_get(global_config, "model_family", None)
    if isinstance(explicit, str) and explicit:
        return explicit.lower()
    model_cfg = _cfg_get(config, "model", None)
    if (
        _cfg_bool(config, "multimer_mode", False)
        or _cfg_bool(model_cfg, "multimer_mode", False)
        or _cfg_bool(global_config, "multimer_mode", False)
    ):
        return "multimer"
    emb_cfg = _cfg_get(config, "embeddings_and_evoformer", None)
    if emb_cfg is None and model_cfg is not None:
        emb_cfg = _cfg_get(model_cfg, "embeddings_and_evoformer", None)
    evo_cfg = (
        _cfg_get(emb_cfg, "evoformer", None)
        if emb_cfg is not None
        else (_cfg_get(config, "evoformer", None) or _cfg_get(model_cfg, "evoformer", None))
    )
    opm_cfg = _cfg_get(evo_cfg, "outer_product_mean", None)
    if opm_cfg is not None and _cfg_get(opm_cfg, "first", None) is not None:
        return "multimer" if bool(_cfg_get(opm_cfg, "first", False)) else "monomer"
    if isinstance(params, Mapping):
        if any(str(k).startswith(f"{_SM_SCOPE}/fold_iteration/affine_update") for k in params.keys()):
            return "monomer"
        if any(str(k).startswith(f"{_SM_SCOPE}/fold_iteration/quat_rigid") for k in params.keys()):
            return "multimer"
        if any("template_pair_stack/__layer_stack_no_state" in str(k) for k in params.keys()):
            return "monomer"
    return "multimer"


def _extract_evo_config(config: Any) -> Any:
    if config is None:
        return None
    if _cfg_get(config, "outer_product_mean", None) is not None:
        return config
    evo = _cfg_get(config, "evoformer", None)
    if evo is not None:
        return evo
    emb = _cfg_get(config, "embeddings_and_evoformer", None)
    if emb is not None:
        return _cfg_get(emb, "evoformer", None)
    return None


def _extract_num_evo_blocks(config: Any, default: int | None = 48) -> int | None:
    model_cfg = _cfg_get(config, "model", None)
    for owner in (
        config,
        _cfg_get(config, "embeddings_and_evoformer", None),
        model_cfg,
        _cfg_get(model_cfg, "embeddings_and_evoformer", None),
    ):
        if owner is None:
            continue
        for attr in ("evoformer_num_block", "num_block", "num_blocks"):
            val = _cfg_get(owner, attr, None)
            if val is not None:
                return int(val)
    return None if default is None else int(default)


def _extract_num_extra_blocks(config: Any, default: int | None = 4) -> int | None:
    model_cfg = _cfg_get(config, "model", None)
    for owner in (
        config,
        _cfg_get(config, "embeddings_and_evoformer", None),
        model_cfg,
        _cfg_get(model_cfg, "embeddings_and_evoformer", None),
    ):
        if owner is None:
            continue
        for attr in ("extra_msa_stack_num_block", "num_extra_block", "extra_num_block"):
            val = _cfg_get(owner, attr, None)
            if val is not None:
                return int(val)
    return None if default is None else int(default)


def _extract_num_tmpl_blocks(config: Any, default: int | None = 2) -> int | None:
    model_cfg = _cfg_get(config, "model", None)
    for owner in (config, model_cfg):
        if owner is None:
            continue
        tps = _cfg_get(owner, "template_pair_stack", None)
        if tps is not None:
            val = _cfg_get(tps, "num_block", None)
            if val is not None:
                return int(val)
        emb = _cfg_get(owner, "embeddings_and_evoformer", None)
        tmpl = _cfg_get(emb, "template", None) if emb is not None else _cfg_get(owner, "template", None)
        if tmpl is not None:
            tps2 = _cfg_get(tmpl, "template_pair_stack", None)
            val = _cfg_get(tps2, "num_block", None) if tps2 is not None else None
            if val is not None:
                return int(val)
    return None if default is None else int(default)


def _extract_sm_config(config: Any) -> Any:
    if config is None:
        return None
    if _cfg_get(config, "num_layer", None) is not None and _cfg_get(config, "num_channel", None) is not None:
        return config
    heads = _cfg_get(config, "heads", None)
    if heads is not None:
        sm = _cfg_get(heads, "structure_module", None)
        if sm is not None:
            return sm
    return _cfg_get(config, "structure_module", None)


def _has_scope_prefix(params: Any, prefix: str) -> bool:
    if not isinstance(params, Mapping) or not params:
        return False
    return any(str(k) == prefix or str(k).startswith(prefix + "/") for k in params.keys())


def _extract_evo_pair_block_dicts(model_parameters: Mapping[str, Any], num_blocks: int) -> list[dict[str, Any]] | None:
    """Slice stacked Haiku Evoformer params into per-block pair-only dicts for Stage 1."""
    required = (
        "triangle_multiplication_outgoing",
        "triangle_multiplication_incoming",
        "triangle_attention_starting_node",
        "triangle_attention_ending_node",
    )
    if not all(_has_scope_prefix(model_parameters, f"{_EVO_SCOPE}/{sub}") for sub in required):
        return None

    def _slice_tree(node: Any, idx: int) -> Any:
        if isinstance(node, Mapping):
            return {k: _slice_tree(v, idx) for k, v in node.items()}
        return node[idx]

    def _collect(sub: str, idx: int) -> dict[str, Any]:
        base = f"{_EVO_SCOPE}/{sub}"
        out: dict[str, Any] = {}
        for k, v in model_parameters.items():
            ks = str(k)
            if ks == base:
                out.update(_slice_tree(v, idx))
            elif ks.startswith(base + "/"):
                rel = ks[len(base) + 1 :]
                parts = rel.split("/")
                cur = out
                for part in parts[:-1]:
                    cur = cur.setdefault(part, {})
                cur[parts[-1]] = _slice_tree(v, idx)
        return out

    key_map = (
        ("tm_out", "triangle_multiplication_outgoing"),
        ("tm_in", "triangle_multiplication_incoming"),
        ("ta_start", "triangle_attention_starting_node"),
        ("ta_end", "triangle_attention_ending_node"),
    )
    return [{dst: _collect(src, i) for dst, src in key_map} for i in range(int(num_blocks))]


# ---------------------------------------------------------------------------
# Thread-local trace metadata scope (paired with _slab_cache.trace_slab_scope)
# ---------------------------------------------------------------------------


_BOOL_PROOF_PYTREE_LOCK = threading.Lock()
_BOOL_PROOF_PYTREE_REGISTERED = False


class _BoolProof:
    """Zero-leaf JAX PyTree carrying a concrete bool proof through jax.jit."""

    __slots__ = ("value",)

    def __init__(self, value: bool) -> None:
        _register_bool_proof_pytree()
        self.value = bool(value)


def _register_bool_proof_pytree() -> None:
    """Lazily register ``_BoolProof`` as a JAX PyTree on first instantiation."""
    global _BOOL_PROOF_PYTREE_REGISTERED
    if _BOOL_PROOF_PYTREE_REGISTERED:
        return
    with _BOOL_PROOF_PYTREE_LOCK:
        if _BOOL_PROOF_PYTREE_REGISTERED:
            return
        try:
            import jax  # type: ignore

            jax.tree_util.register_pytree_node(
                _BoolProof,
                lambda x: ((), (x.value,)),
                lambda aux, _c: _BoolProof(aux[0]),
            )
            _BOOL_PROOF_PYTREE_REGISTERED = True
        except Exception:
            pass


def _wrap_extra_empty_for_jit(token: Any) -> Any:
    if isinstance(token, bool):
        return _BoolProof(token)
    if token is None:
        return None
    ensure_pytree = getattr(token, "_ensure_pytree_registered", None)
    if callable(ensure_pytree):
        ensure_pytree()
        return token
    if type(token).__name__ == "_MetalExtraMaskProvenEmpty":
        from ariax_formers.metal import backend as _mb

        if _mb.get_metal_af2_backend().is_extra_mask_proven_empty(token):
            return _BoolProof(True)
    return token


def _inspect_fn_closure_objects(fn: Any, *, max_depth: int = 5) -> tuple[Any | None, Mapping[str, Any] | None]:
    """Unwrap hk.remat / closures to locate (evo_iter_module, masks_dict)."""
    visited: set[int] = set()
    evo_iter: Any | None = None
    masks_dict: Mapping[str, Any] | None = None

    def _walk(obj: Any, depth: int) -> None:
        nonlocal evo_iter, masks_dict
        if obj is None or depth > max_depth or id(obj) in visited:
            return
        if isinstance(obj, (type, types.ModuleType, str, bytes, int, float, bool)):
            return
        visited.add(id(obj))
        if evo_iter is None and hasattr(obj, "is_extra_msa") and hasattr(obj, "config"):
            evo_iter = obj
        if (
            masks_dict is None
            and isinstance(obj, Mapping)
            and "msa" in obj
            and "pair" in obj
            and _is_tensor_like(obj.get("msa"))
            and _is_tensor_like(obj.get("pair"))
        ):
            masks_dict = obj
        if evo_iter is not None and masks_dict is not None:
            return
        if callable(obj):
            wrapped = getattr(obj, "__wrapped__", None)
            if wrapped is not None:
                _walk(wrapped, depth + 1)
            closure = getattr(obj, "__closure__", None)
            if closure:
                for cell in closure:
                    try:
                        val = cell.cell_contents
                    except ValueError:
                        continue
                    _walk(val, depth + 1)
        elif isinstance(obj, tuple) and len(obj) <= 16:
            for item in obj:
                _walk(item, depth + 1)

    _walk(fn, 0)
    return evo_iter, masks_dict


def _extract_stack_input_and_key(stack_args: tuple[Any, ...]) -> tuple[Any, Any, bool]:
    """Return (act, safe_key, packed_as_single_tuple) for layer_stack calls."""
    if len(stack_args) == 1 and isinstance(stack_args[0], tuple) and len(stack_args[0]) == 2:
        return stack_args[0][0], stack_args[0][1], True
    if len(stack_args) >= 2:
        return stack_args[0], stack_args[1], False
    if len(stack_args) == 1:
        return stack_args[0], None, False
    return None, None, False


def _repack_stack_output(
    act: Any,
    safe_key: Any,
    packed_as_single_tuple: bool,
    *,
    single_carry: bool = False,
) -> Any:
    if packed_as_single_tuple:
        return (act, safe_key)
    if single_carry or safe_key is None:
        return act
    return (act, safe_key)


def _should_skip_rng_advance(plugin_name: str, skip_all_dropout: bool, prepacked_hk_consumed: bool) -> bool:
    # BindCraft2's layer_stack skips hk.maybe_next_rng_key() when skip_all_dropout or prepacked_hk_consumed;
    # stock ColabDesign / AF2 / ColabFold layer_stack always invokes hk.maybe_next_rng_key() once.
    if plugin_name == "bindcraft2":
        return bool(skip_all_dropout or prepacked_hk_consumed)
    return bool(prepacked_hk_consumed)


def _is_jvp_tracer(x: Any) -> bool:
    if x is None:
        return False
    try:
        from jax.interpreters import ad  # type: ignore

        for cls_name in ("JVPTracer", "LinearizeTracer"):
            cls = getattr(ad, cls_name, None)
            if cls is not None and isinstance(x, cls):
                return True
    except Exception:
        pass
    cls = type(x)
    mod_name = getattr(cls, "__module__", "") or ""
    cls_name = getattr(cls, "__name__", "") or ""
    return (mod_name == "jax" or mod_name.startswith("jax.")) and (
        "JVPTracer" in cls_name or "LinearizeTracer" in cls_name
    )


def _tree_has_ad_tracer(tree: Any) -> bool:
    if tree is None:
        return False
    if isinstance(tree, Mapping):
        return any(_tree_has_ad_tracer(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return any(_tree_has_ad_tracer(v) for v in tree)
    return _is_jvp_tracer(tree)


def _scope_params_have_ad_tracer(frame: Any, scope_prefix: str) -> bool:
    params = getattr(frame, "params", None) if frame is not None else None
    if not isinstance(params, Mapping) or not params:
        return False
    pref = scope_prefix.rstrip("/")
    for k, v in params.items():
        ks = str(k)
        if ks == pref or ks.startswith(pref + "/"):
            if _tree_has_ad_tracer(v):
                return True
    return False


def _is_ad_tracer_or_trace(*objs: Any) -> bool:
    """Return True only when real JAX AD tracing (JVP/Linearize) is active."""
    if any(_is_jvp_tracer(x) for x in objs):
        return True
    try:
        import jax._src.core as jcore  # type: ignore
        from jax.interpreters import ad  # type: ignore

        ad_trace_types = tuple(
            cls
            for cls in (getattr(ad, "JVPTrace", None), getattr(ad, "LinearizeTrace", None))
            if cls is not None
        )
        tc = getattr(jcore, "trace_ctx", None)
        cur = getattr(tc, "trace", None) if tc is not None else None
        while cur is not None:
            if ad_trace_types and isinstance(cur, ad_trace_types):
                return True
            tname = type(cur).__name__
            if "JVP" in tname or "Linearize" in tname:
                return True
            cur = getattr(cur, "parent_trace", None)
    except Exception:
        pass
    return False


def _is_hk_module_class(target: Any) -> bool:
    hk, _ = _import_haiku_base()
    if hk is None or not isinstance(target, type):
        return False
    try:
        return issubclass(target, hk.Module)
    except TypeError:
        return False


def _wrap_hk_module_method(cls: Any, attr_name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    try:
        import haiku._src.module as hk_mod  # type: ignore

        return hk_mod.wrap_method(attr_name, fn, lambda c=cls: c)
    except Exception:
        return fn


def _call_dropout_wrapper(dw_fn: Callable[..., Any], sig: inspect.Signature | None, module: Any, input_act: Any, mask: Any, *, safe_key: Any, global_config: Any, use_dropout: Any, **extra: Any) -> Any:
    kw: dict[str, Any] = {
        "safe_key": safe_key,
        "global_config": global_config,
        **extra,
    }
    if sig is not None and "is_training" in sig.parameters and "use_dropout" not in sig.parameters:
        kw["is_training"] = use_dropout
    else:
        kw["use_dropout"] = use_dropout
    return dw_fn(module, input_act, mask, **kw)


def _call_with_dropout_kw(fn: Callable[..., Any], sig: inspect.Signature | None, dropout_val: Any, *args: Any, **kwargs: Any) -> Any:
    if sig is not None and "use_dropout" in sig.parameters:
        return fn(*args, use_dropout=dropout_val, **kwargs)
    if sig is not None and "is_training" in sig.parameters:
        return fn(*args, is_training=dropout_val, **kwargs)
    return fn(*args, use_dropout=dropout_val, **kwargs)


def _make_dummy_safe_key(mod: Any, like_safe_key: Any) -> Any:
    import jax.numpy as jnp  # type: ignore

    zero_key = jnp.zeros((2,), dtype=jnp.uint32)
    if like_safe_key is not None:
        return prng_compat.wrap_like_safekey(like_safe_key, zero_key)
    prng_mod = getattr(mod, "prng", None)
    sk_cls = getattr(prng_mod, "SafeKey", None) if prng_mod is not None else None
    if callable(sk_cls):
        return sk_cls(zero_key)
    return prng_compat.SafeKey(zero_key)


class _CapturedTemplateActs(Exception):
    """Control-flow signal carrying pre-stack [L, L, 64] acts out of SingleTemplateEmbedding."""

    def __init__(self, acts: Any) -> None:
        super().__init__("captured_template_acts")
        self.acts = acts


@dataclass(frozen=True)
class _EmbedCallCtx:
    plugin_name: str
    strict: bool
    evo_module: Any
    batch: Mapping[str, Any]
    config: Any
    global_config: Any
    seq_mask: Any
    is_training: Any
    extra_empty_token: Any
    frame: Any
    module_obj: Any
    prepacked_hk_consumed: bool = False


@dataclass(frozen=True)
class _TraceMeta:
    in_alphafold: bool = False
    pair_steps: Any = None
    extra_mask_proven_empty: Any = None
    inside_native_evo: bool = False
    stage1_seq_mask: Any = None
    stage1_evo_cfg: Any = None
    stage1_global_cfg: Any = None
    stage1_is_training: Any = None
    stage1_safe_key: Any = None
    stage1_block_cursor: list[int] | None = None
    stage1_active_blk_slab: Any = None
    stage1_zero_copy: bool = False
    stage1_include_pt: bool = False
    stage1_active_keep_pair: Any = None
    stage1_pair_kr: Any = None
    embed_ctx: _EmbedCallCtx | None = None
    tmpl_capture: bool = False
    in_run_model_predict: bool = False
    in_stopped_recycle: bool = False
    prepacked_dropouts: Any = None
    suppress_deep_msa_t0: bool = False
    slabs_proven_frozen: bool = False


def _meta_stack() -> list[_TraceMeta]:
    stack = getattr(_TRACE_META_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _TRACE_META_LOCAL.stack = stack
    return stack


@contextlib.contextmanager
def _trace_meta_scope(meta: _TraceMeta) -> Iterator[_TraceMeta]:
    stack = _meta_stack()
    stack.append(meta)
    try:
        yield meta
    finally:
        stack.pop()


def _current_trace_meta() -> _TraceMeta | None:
    stack = _meta_stack()
    return stack[-1] if stack else None


def _in_outer_alphafold_scope() -> bool:
    return any(m.in_alphafold for m in _meta_stack())


def _current_pair_steps() -> Any:
    for m in reversed(_meta_stack()):
        if m.pair_steps is not None:
            return m.pair_steps
    return None


def _current_extra_empty_token() -> Any:
    for m in reversed(_meta_stack()):
        if m.extra_mask_proven_empty is not None:
            return m.extra_mask_proven_empty
    return None


def _current_stage1_meta() -> _TraceMeta | None:
    for m in reversed(_meta_stack()):
        if m.stage1_active_blk_slab is not None or m.stage1_block_cursor is not None:
            return m
    return None


def _current_embed_ctx() -> _EmbedCallCtx | None:
    for m in reversed(_meta_stack()):
        if m.embed_ctx is not None:
            return m.embed_ctx
    return None


def _in_tmpl_capture() -> bool:
    for m in reversed(_meta_stack()):
        if m.tmpl_capture:
            return True
    return False


def _in_run_model_predict() -> bool:
    return any(m.in_run_model_predict for m in _meta_stack())


def _is_deep_msa_t0_suppressed() -> bool:
    return any(m.suppress_deep_msa_t0 for m in _meta_stack())


def _current_slabs_proven_frozen() -> bool:
    return any(m.slabs_proven_frozen for m in _meta_stack())


def _in_stopped_recycle() -> bool:
    return any(m.in_stopped_recycle for m in _meta_stack())


def _current_prepacked_dropouts() -> Any:
    for m in reversed(_meta_stack()):
        if m.prepacked_dropouts is not None:
            return m.prepacked_dropouts
    return None


def _in_native_evo_scope() -> bool:
    return any(m.inside_native_evo for m in _meta_stack())


# ---------------------------------------------------------------------------
# Injectable native backend (wraps ariax_formers.jax.trunk_ops)
# ---------------------------------------------------------------------------


def _default_is_sm_config_eligible(sm_config: Any, global_config: Any, single_in: Any, pair_in: Any) -> bool:
    if _cfg_bool(global_config, "use_cueq", False):
        return False
    if _is_half_dtype_float16(global_config):
        return False
    if sm_config is None:
        return False
    try:
        nl = int(_cfg_get(sm_config, "num_layer", 0))
        l_dim = int(single_in.shape[0])
        side = _cfg_get(sm_config, "sidechain", None)
        return not (
            nl < 1
            or nl > _MAX_SM_LAYERS
            or l_dim <= 0
            or l_dim > _MAX_L
            or int(single_in.shape[1]) != 384
            or int(pair_in.shape[0]) != l_dim
            or int(pair_in.shape[1]) != l_dim
            or int(pair_in.shape[2]) != 128
            or int(_cfg_get(sm_config, "num_channel", 0)) != 384
            or int(_cfg_get(sm_config, "num_head", 0)) != 12
            or int(_cfg_get(sm_config, "num_scalar_qk", 0)) != 16
            or int(_cfg_get(sm_config, "num_scalar_v", 0)) != 16
            or int(_cfg_get(sm_config, "num_point_qk", 0)) != 4
            or int(_cfg_get(sm_config, "num_point_v", 0)) != 8
            or int(_cfg_get(sm_config, "num_layer_in_transition", 0)) != 3
            or side is None
            or int(_cfg_get(side, "num_channel", 0)) != 128
            or int(_cfg_get(side, "num_residual_block", 0)) != 2
            or float(_cfg_get(sm_config, "dropout", -1.0)) != _RATE_SM
        )
    except Exception:
        return False


class Af2NativeBackend:
    """Default CUDA backend delegating lazily to ``ariax_formers.jax.trunk_ops``."""

    name: str = "cuda"
    backend_name: str = "cuda"
    supports_coarse_trunk: bool = True
    supports_fine_ops: bool = False
    supported_precisions: tuple[str, ...] = ("exact", "fast", "big")

    def _trunk_ops(self):
        from ariax_formers.jax import trunk_ops

        return trunk_ops

    def _cuda_env(self):
        from ariax_formers.core import cuda_env

        return cuda_env

    def _trunk_build(self):
        from ariax_formers.jax import build

        return build

    def is_available(self) -> bool:
        return self.is_cuda_backend()

    def is_device_supported(self) -> tuple[bool, str]:
        try:
            cc = tuple(self.compute_capability())
        except Exception:
            cc = (0, 0)
        try:
            if not self.is_supported_cc(cc):
                return False, f"unsupported_cc_{cc[0]}_{cc[1]}"
        except Exception:
            return False, f"unsupported_cc_{cc[0]}_{cc[1]}"
        return True, "ok"

    def device_summary(self) -> str:
        cc = self.compute_capability()
        arch = f"sm_{cc[0]}{cc[1]}" if cc != (0, 0) else ""
        gpu_name = ""
        if sys.modules.get("jax") is not None:
            try:
                import jax  # noqa: PLC0415

                devs = [d for d in jax.devices() if str(getattr(d, "platform", "")).lower() in ("gpu", "cuda")]
                if devs:
                    gpu_name = str(getattr(devs[0], "device_kind", "") or "").strip()
            except Exception:
                pass
        return afm_backends.format_cuda_device_detail(gpu_name, arch) or self.name

    def describe_hardware(self) -> dict[str, Any]:
        avail = False
        try:
            avail = bool(self.is_available())
        except Exception:
            avail = False
        cc = (0, 0)
        try:
            cc = tuple(self.compute_capability())
        except Exception:
            cc = (0, 0)
        elig, reason = self.is_device_supported() if avail else (False, "cuda_unavailable")
        arch_tag = ""
        if cc != (0, 0):
            arch_tag = f"sm_{cc[0]}{cc[1]}a" if cc in ((9, 0), (10, 0), (12, 0)) else f"sm_{cc[0]}{cc[1]}"
        gpu_name = ""
        if avail and sys.modules.get("jax") is not None:
            try:
                import jax  # noqa: PLC0415

                devs = [d for d in jax.devices() if str(getattr(d, "platform", "")).lower() in ("gpu", "cuda")]
                if devs:
                    gpu_name = str(getattr(devs[0], "device_kind", "") or "").strip()
            except Exception:
                pass
        dev = gpu_name or arch_tag or ("cuda" if avail else "none")
        missing = [] if avail else ["jax[cuda12]"]
        eff_arch_id = int(self.arch_id()) if avail else 0
        if eff_arch_id <= 0 and cc != (0, 0):
            eff_arch_id = int(cc[0]) * 10 + int(cc[1])
        sup_precs = ["exact", "fast", "big"] if eff_arch_id >= 89 else ["exact"]
        if avail and elig:
            details = f"{arch_tag or dev} ready"
        elif avail:
            details = f"{arch_tag or dev} ineligible ({reason})"
        else:
            details = "no active CUDA GPU detected"
        return {
            "backend": self.backend_name,
            "available": avail,
            "eligible": bool(elig),
            "device": dev,
            "arch": arch_tag or None,
            "details": details,
            "reason": reason,
            "missing_extras": missing,
            "capabilities": {
                "supports_coarse_trunk": self.supports_coarse_trunk,
                "supports_fine_ops": self.supports_fine_ops,
                "arch_id": eff_arch_id,
            },
            "supported_precisions": sup_precs,
        }

    def get_sublayer_ops(self) -> Mapping[str, Any] | None:
        return None

    def get_af3_ops(self) -> Any | None:
        return None

    def is_native_enabled(self) -> bool:
        try:
            return bool(self._trunk_ops().native_trunk_enabled())
        except Exception:
            return False

    def is_aux_enabled(self) -> bool:
        try:
            return bool(self._trunk_ops().native_aux_enabled())
        except Exception:
            return False

    def is_sm_enabled(self) -> bool:
        try:
            return bool(self._trunk_ops().native_sm_enabled())
        except Exception:
            return False

    def is_cuda_backend(self) -> bool:
        try:
            return bool(self._cuda_env().is_cuda_backend())
        except Exception:
            return False

    def compute_capability(self) -> tuple[int, int]:
        try:
            return tuple(self._cuda_env().cuda_compute_capability())  # type: ignore[return-value]
        except Exception:
            return (0, 0)

    def is_supported_cc(self, cc: tuple[int, int]) -> bool:
        try:
            self._trunk_build().arch_flags(cc)
            return True
        except Exception:
            return False

    def arch_id(self) -> int:
        cc = self.compute_capability()
        try:
            build = self._trunk_build()
            arch_tag, _ = build.arch_flags(cc)
            return int(build.ARCH_IDS[arch_tag])
        except Exception:
            return 0

    def device_id(self) -> object:
        try:
            import jax  # type: ignore

            default_dev = getattr(jax.config, "jax_default_device", None)
            if default_dev is not None:
                return str(default_dev)
            devs = jax.devices()
            return str(devs[0]) if devs else jax.default_backend()
        except Exception:
            return "unknown"

    def issue_extra_mask_proven_empty(self) -> Any:
        return self._trunk_ops().issue_extra_mask_proven_empty()

    def is_extra_mask_proven_empty(self, token: Any) -> bool:
        if token is None or _is_jax_tracer(token):
            return False
        if isinstance(token, _BoolProof):
            return bool(token.value)
        if isinstance(token, bool):
            return token
        try:
            ops = self._trunk_ops()
            if (
                isinstance(token, ops._ExtraMaskProvenEmpty)
                and getattr(token, "_verified_token", None) is ops._SLAB_PROVENANCE_TOKEN
            ):
                return True
        except Exception:
            pass
        return False

    def pack_evo_slab(self, model_parameters: Mapping[str, Any], *, num_blocks: int = 48) -> Any:
        return self._trunk_ops().pack_model_evoformer_slab(
            model_parameters, num_blocks=int(num_blocks), cmdbuf=afm_env.cmdbuf_enabled()
        )

    def pack_pair_step_slabs(self, model_parameters: Mapping[str, Any], *, num_blocks: int = 48) -> Any:
        if _tree_has_tracer(model_parameters) or _in_active_jax_trace():
            ops = self._trunk_ops()
            if callable(getattr(ops, "_jaxlib_needs_align_pad", None)) and ops._jaxlib_needs_align_pad():
                return None
        import jax.numpy as jnp  # type: ignore

        blks = _extract_evo_pair_block_dicts(model_parameters, int(num_blocks))
        if not blks:
            return None
        ops = self._trunk_ops()
        per_blk = [
            ops.pack_evoformer_weight_slab([blk], cmdbuf=afm_env.cmdbuf_enabled())
            for blk in blks
        ]
        return jnp.stack(per_blk, axis=0)

    def pack_tmpl_slab(
        self,
        model_parameters: Mapping[str, Any],
        *,
        num_blocks: int = 2,
        model_family: str = "multimer",
    ) -> Any:
        fn = self._trunk_ops().pack_model_tmpl64_slab
        if model_family != "multimer" and not _sig_accepts(fn, "model_family"):
            return None
        return _call_with_supported_kwargs(
            fn,
            model_parameters,
            optional_kwargs={"model_family": model_family},
            num_blocks=int(num_blocks),
            cmdbuf=afm_env.cmdbuf_enabled(),
        )

    def pack_extra_slab(self, model_parameters: Mapping[str, Any], *, num_blocks: int = 4) -> Any:
        return self._trunk_ops().pack_model_extra_msa_slab(
            model_parameters, num_blocks=int(num_blocks), cmdbuf=afm_env.cmdbuf_enabled()
        )

    def pack_sm_slab(
        self,
        model_parameters: Mapping[str, Any],
        *,
        model_family: str = "multimer",
    ) -> Any:
        fn = self._trunk_ops().pack_model_sm_slab
        if model_family != "multimer" and not _sig_accepts(fn, "model_family"):
            return None
        return _call_with_supported_kwargs(
            fn,
            model_parameters,
            optional_kwargs={"model_family": model_family},
            cmdbuf=afm_env.cmdbuf_enabled(),
        )

    def supports_zero_copy_pair_step(self) -> bool:
        try:
            ops = self._trunk_ops()
            return callable(getattr(ops, "slice_evo_slab_blocks", None)) and callable(
                getattr(ops, "trunk_pair_step_from_evo_slab", None)
            )
        except Exception:
            return False

    def supports_deep_msa_t0(self) -> bool:
        try:
            if not deep_msa_t0_enabled():
                return False
            self_fn = getattr(self, "try_run_native_evoformer_stack", None)
            if not callable(self_fn) or "allow_deep_msa_t0" not in inspect.signature(self_fn).parameters:
                return False
            ops = self._trunk_ops()
            ops_fn = getattr(ops, "try_run_native_evoformer_stack", None)
            return callable(ops_fn) and "allow_deep_msa_t0" in inspect.signature(ops_fn).parameters
        except Exception:
            return False

    def slice_evo_slab_blocks(self, slab: Any, num_blocks: int) -> Any | None:
        if slab is None:
            return None
        try:
            slicer = getattr(self._trunk_ops(), "slice_evo_slab_blocks", None)
            if not callable(slicer):
                return None
            return slicer(slab, int(num_blocks))
        except Exception:
            return None

    def supports_prepacked_dropouts(self) -> bool:
        try:
            from ariax_formers.jax import prng_pack

            return bool(self.is_cuda_backend() and prng_pack.gpu_threefry_enabled())
        except Exception:
            return False

    def run_pair_step_from_evo_slab(
        self,
        pair_in: Any,
        seq_mask: Any,
        block_payload_1d: Any,
        *,
        evoformer_config: Any,
        global_config: Any,
        include_pair_trans: bool = True,
        pair_sub_keys: tuple[Any, Any, Any, Any] | None = None,
        safe_subkey: Any = None,
        use_dropout: Any = False,
        skip_all_dropout: bool = True,
        require_grad: bool = False,
        keep_pair_u8: Any = None,
        pair_kr_f32: Any = None,
    ) -> Any | None:
        if block_payload_1d is None or not self.is_native_enabled() or not _backend_coarse(self):
            return None
        if _cfg_bool(global_config, "use_cueq", False):
            return None
        if _is_half_dtype_float16(global_config):
            return None
        if not (_cfg_bool(global_config, "bfloat16", False) or force_bf16_enabled()):
            return None
        ops = self._trunk_ops()
        runner = getattr(ops, "trunk_pair_step_from_evo_slab", None)
        if not callable(runner):
            return None
        import jax.numpy as jnp  # type: ignore

        cmdbuf = afm_env.cmdbuf_enabled()
        eff_pt = bool(include_pair_trans)
        pt_cfg = _cfg_get(evoformer_config, "pair_transition", None)
        if eff_pt and pt_cfg is not None:
            if int(_cfg_get(pt_cfg, "num_intermediate_factor", 4)) != 4 or float(_cfg_get(pt_cfg, "dropout_rate", 0.0)) != 0.0:
                return None

        kp = None
        kr = None
        if not skip_all_dropout:
            tm_rate = float(_cfg_get(_cfg_get(evoformer_config, "triangle_multiplication_outgoing", None), "dropout_rate", _RATE_PAIR))
            ta_rate = float(_cfg_get(_cfg_get(evoformer_config, "triangle_attention_starting_node", None), "dropout_rate", _RATE_PAIR))
            if abs(tm_rate - ta_rate) > 1e-6:
                return None
            if keep_pair_u8 is not None:
                kp = keep_pair_u8[None] if int(getattr(keep_pair_u8, "ndim", 0)) == 3 else keep_pair_u8
                if pair_kr_f32 is not None:
                    kr = jnp.asarray(pair_kr_f32, dtype=jnp.float32).reshape((-1,))[:1]
                else:
                    from ariax_formers.jax import prng_pack

                    kr = jnp.asarray(prng_pack._weak_keep_rate(ta_rate, use_dropout), jnp.bfloat16).astype(jnp.float32).reshape((1,))
            elif pair_sub_keys is not None and len(pair_sub_keys) == 4:
                raw4 = tuple(k.get() if hasattr(k, "get") else k for k in pair_sub_keys)
                kp, kr = _draw_single_block_pair_masks(
                    raw4[0], raw4[1], raw4[2], raw4[3], int(pair_in.shape[0]), use_dropout,
                    tm_rate=tm_rate, ta_rate=ta_rate,
                )
            elif safe_subkey is not None:
                raw_k = safe_subkey.get() if hasattr(safe_subkey, "get") else safe_subkey
                import jax  # type: ignore

                k4 = jax.random.split(raw_k, 4)
                kp, kr = _draw_single_block_pair_masks(
                    k4[0], k4[1], k4[2], k4[3], int(pair_in.shape[0]), use_dropout,
                )

        seq_mask_u8 = (seq_mask > 0.5).astype(jnp.uint8)
        eff_rg = not _in_stopped_recycle()
        return runner(
            pair_in,
            seq_mask_u8,
            block_payload_1d,
            include_pair_trans=eff_pt,
            keep_pair_u8=kp,
            pair_kr_f32=kr,
            save_for_bwd=eff_rg,
            require_grad=eff_rg,
            cmdbuf=cmdbuf,
        )

    def try_run_native_evoformer_stack(
        self,
        msa_in: Any,
        pair_in: Any,
        seq_mask: Any,
        msa_mask: Any,
        *,
        evoformer_config: Any,
        global_config: Any,
        num_blocks: int,
        safe_subkey: Any,
        use_dropout: Any,
        skip_all_dropout: bool,
        prepacked_slab: Any = None,
        prepacked_keep_msa: Any = None,
        prepacked_keep_pair: Any = None,
        prepacked_msa_kr: Any = None,
        prepacked_pair_kr: Any = None,
        model_family: str | None = None,
        allow_deep_msa_t0: bool = False,
    ) -> tuple[Any, Any] | None:
        fn = self._trunk_ops().try_run_native_evoformer_stack
        return _call_with_supported_kwargs(
            fn,
            msa_in,
            pair_in,
            seq_mask,
            msa_mask,
            optional_kwargs={
                "prepacked_keep_msa": prepacked_keep_msa,
                "prepacked_keep_pair": prepacked_keep_pair,
                "prepacked_msa_kr": prepacked_msa_kr,
                "prepacked_pair_kr": prepacked_pair_kr,
                "model_family": model_family,
                "allow_deep_msa_t0": bool(allow_deep_msa_t0),
            },
            evoformer_config=evoformer_config,
            global_config=global_config,
            num_blocks=int(num_blocks),
            safe_subkey=safe_subkey,
            use_dropout=use_dropout,
            skip_all_dropout=bool(skip_all_dropout),
            prepacked_slab=prepacked_slab,
        )

    def try_run_native_pair_stack(
        self,
        pair_in: Any,
        seq_mask: Any,
        *,
        evoformer_config: Any,
        global_config: Any,
        block_idx: Any = 0,
        pair_step_slabs: Any = None,
        safe_subkey: Any = None,
        pair_sub_keys: tuple[Any, Any, Any, Any] | None = None,
        keep_pair_u8: Any = None,
        pair_kr_f32: Any = None,
        use_dropout: Any = False,
        skip_all_dropout: bool = True,
        require_grad: bool = False,
    ) -> Any | None:
        if pair_step_slabs is None or not self.is_native_enabled() or not _backend_coarse(self):
            return None
        if _cfg_bool(global_config, "use_cueq", False):
            return None
        if _is_half_dtype_float16(global_config):
            return None
        if not (_cfg_bool(global_config, "bfloat16", False) or force_bf16_enabled()):
            return None
        import jax.numpy as jnp  # type: ignore

        ops = self._trunk_ops()
        if block_idx is None or int(getattr(pair_step_slabs, "ndim", 2)) == 1:
            blk_slab = pair_step_slabs
        else:
            blk_slab = pair_step_slabs[block_idx]
        cmdbuf = afm_env.cmdbuf_enabled()
        keep_pair = None
        pair_kr = None
        use_drop = False
        if not skip_all_dropout:
            tm_rate = float(_cfg_get(_cfg_get(evoformer_config, "triangle_multiplication_outgoing", None), "dropout_rate", _RATE_PAIR))
            ta_rate = float(_cfg_get(_cfg_get(evoformer_config, "triangle_attention_starting_node", None), "dropout_rate", _RATE_PAIR))
            if abs(tm_rate - ta_rate) > 1e-6:
                return None
            l_dim = int(pair_in.shape[0])
            if keep_pair_u8 is not None:
                keep_pair = keep_pair_u8[None] if int(getattr(keep_pair_u8, "ndim", 0)) == 3 else keep_pair_u8
                if pair_kr_f32 is not None:
                    pair_kr = jnp.asarray(pair_kr_f32, dtype=jnp.float32).reshape((-1,))[:1]
                else:
                    from ariax_formers.jax import prng_pack

                    pair_kr = jnp.asarray(prng_pack._weak_keep_rate(ta_rate, use_dropout), jnp.bfloat16).astype(jnp.float32).reshape((1,))
                use_drop = True
            elif pair_sub_keys is not None and len(pair_sub_keys) == 4:
                raw4 = tuple(k.get() if hasattr(k, "get") else k for k in pair_sub_keys)
                keep_pair, pair_kr = _draw_single_block_pair_masks(
                    raw4[0], raw4[1], raw4[2], raw4[3], l_dim, use_dropout,
                    tm_rate=tm_rate, ta_rate=ta_rate,
                )
                use_drop = True
            elif safe_subkey is not None:
                import jax  # type: ignore

                raw_k = safe_subkey.get() if hasattr(safe_subkey, "get") else safe_subkey
                k4 = jax.random.split(raw_k, 4)
                keep_pair, pair_kr = _draw_single_block_pair_masks(k4[0], k4[1], k4[2], k4[3], l_dim, use_dropout)
                use_drop = True
        seq_mask_u8 = (seq_mask > 0.5).astype(jnp.uint8)
        opm_first = _cfg_bool(_cfg_get(evoformer_config, "outer_product_mean", None), "first", True)
        eff_rg = not _in_stopped_recycle()
        use_nosave = not eff_rg
        runner = ops.trunk_pair_stack_nosave if use_nosave else ops.trunk_pair_stack
        return runner(
            pair_in,
            seq_mask_u8,
            blk_slab,
            num_blocks=1,
            keep_pair_u8=keep_pair,
            pair_kr_f32=pair_kr,
            use_dropout=use_drop,
            opm_first=opm_first,
            cmdbuf=cmdbuf,
        )

    def try_run_native_template_stack(
        self,
        acts_in: Any,
        seq_mask: Any,
        padding_mask_2d: Any,
        *,
        template_config: Any,
        global_config: Any,
        safe_key: Any,
        use_dropout: Any,
        skip_all_dropout: bool,
        prepacked_slab: Any = None,
        prepacked_keep_tmpl: Any = None,
        prepacked_pair_kr: Any = None,
        ta_first: bool | None = None,
        has_tail: bool | None = None,
    ) -> Any | None:
        fn = self._trunk_ops().try_run_native_template_stack
        if (ta_first is True or has_tail is False) and not _sig_accepts(fn, "ta_first", "has_tail"):
            return None
        return _call_with_supported_kwargs(
            fn,
            acts_in,
            seq_mask,
            padding_mask_2d,
            optional_kwargs={
                "prepacked_keep_tmpl": prepacked_keep_tmpl,
                "prepacked_pair_kr": prepacked_pair_kr,
                "ta_first": ta_first,
                "has_tail": has_tail,
            },
            template_config=template_config,
            global_config=global_config,
            safe_key=safe_key,
            use_dropout=use_dropout,
            skip_all_dropout=bool(skip_all_dropout),
            prepacked_slab=prepacked_slab,
        )

    def try_run_native_extra_msa_stack(
        self,
        pair_in: Any,
        seq_mask: Any,
        extra_msa_mask: Any,
        *,
        evoformer_config: Any,
        global_config: Any,
        num_blocks: int,
        safe_subkey: Any,
        use_dropout: Any,
        skip_all_dropout: bool,
        prepacked_slab: Any = None,
        extra_mask_proven_empty: bool = False,
        prepacked_keep_extra_pair: Any = None,
        prepacked_pair_kr: Any = None,
        model_family: str | None = None,
    ) -> tuple[Any, Any] | None:
        fn = self._trunk_ops().try_run_native_extra_msa_stack
        l_dim = int(pair_in.shape[0])
        norm_mask = extra_msa_mask
        if _is_tensor_like(extra_msa_mask) and int(extra_msa_mask.ndim) == 2:
            if int(extra_msa_mask.shape[0]) == 0 or (
                int(extra_msa_mask.shape[0]) > 1 and (extra_mask_proven_empty or _is_concrete_all_zero(extra_msa_mask))
            ):
                norm_mask = _normalize_empty_extra_mask(extra_msa_mask, l_dim)
        res = _call_with_supported_kwargs(
            fn,
            pair_in,
            seq_mask,
            norm_mask,
            optional_kwargs={
                "prepacked_keep_extra_pair": prepacked_keep_extra_pair,
                "prepacked_pair_kr": prepacked_pair_kr,
                "model_family": model_family,
            },
            evoformer_config=evoformer_config,
            global_config=global_config,
            num_blocks=int(num_blocks),
            safe_subkey=safe_subkey,
            use_dropout=use_dropout,
            skip_all_dropout=bool(skip_all_dropout),
            prepacked_slab=prepacked_slab,
            extra_mask_proven_empty=bool(extra_mask_proven_empty),
        )
        if res is None:
            return None
        z_out, carry_out = res
        if carry_out is None and not skip_all_dropout and safe_subkey is not None:
            carry_out = _advance_extra_carry_safekey(safe_subkey, safe_subkey, int(num_blocks))
        return z_out, carry_out

    def try_run_native_structure_module(
        self,
        single_in: Any,
        pair_in: Any,
        aatype: Any,
        seq_mask: Any,
        *,
        sm_config: Any,
        global_config: Any,
        safe_key: Any,
        use_dropout: Any,
        skip_all_dropout: bool,
        rec0_bb_only: bool,
        stop_rot_gradient: bool = False,
        init_rigid_in: Any = None,
        prepacked_slab: Any = None,
        prepacked_keep_sm: Any = None,
        prepacked_sm_kr: Any = None,
        model_family: str | None = None,
    ) -> tuple[Any, Any, Any, Any, Any] | None:
        if prepacked_slab is None or init_rigid_in is not None:
            return None
        fn = self._trunk_ops().try_run_native_structure_module
        if model_family == "monomer" and not _sig_accepts(fn, "model_family"):
            return None
        if (not bool(stop_rot_gradient)) or _sig_accepts(fn, "stop_rot_gradient"):
            return _call_with_supported_kwargs(
                fn,
                single_in,
                pair_in,
                aatype,
                seq_mask,
                optional_kwargs={
                    "model_family": model_family,
                    "stop_rot_gradient": bool(stop_rot_gradient),
                },
                sm_config=sm_config,
                global_config=global_config,
                safe_key=safe_key,
                use_dropout=use_dropout,
                skip_all_dropout=bool(skip_all_dropout),
                rec0_bb_only=bool(rec0_bb_only),
                init_rigid_in=init_rigid_in,
                prepacked_slab=prepacked_slab,
                prepacked_keep_sm=prepacked_keep_sm,
                prepacked_sm_kr=prepacked_sm_kr,
            )
        # Fallback for older trunk_ops without stop_rot_gradient kwarg.
        if model_family == "monomer":
            return None
        if not self.is_sm_enabled() or not _backend_coarse(self):
            return None
        if not _default_is_sm_config_eligible(sm_config, global_config, single_in, pair_in):
            return None
        import jax.numpy as jnp  # type: ignore
        from ariax_formers.jax import prng_pack

        ops = self._trunk_ops()
        cmdbuf = afm_env.cmdbuf_enabled()
        nl = int(sm_config.num_layer)
        l_dim = int(single_in.shape[0])
        if not skip_all_dropout and prepacked_keep_sm is not None:
            keep_sm = prepacked_keep_sm
            sm_kr_f32 = (
                prepacked_sm_kr
                if prepacked_sm_kr is not None
                else jnp.asarray(prng_pack._weak_keep_rate(_RATE_SM, use_dropout), jnp.float32).reshape((1,))
            )
            use_drop = True
        elif not skip_all_dropout and safe_key is not None:
            sm_kr = prng_pack._weak_keep_rate(_RATE_SM, use_dropout)
            keep_sm = prng_pack.draw_sm_masks(
                safe_key.get(),
                L=l_dim,
                num_sm_layers=nl,
                c_s=384,
                sm_kr=sm_kr,
                cmdbuf=cmdbuf,
            )
            sm_kr_f32 = jnp.asarray(sm_kr, jnp.float32).reshape((1,))
            use_drop = True
        else:
            keep_sm, sm_kr_f32, use_drop = None, None, False
        return ops.trunk_structure_module(
            single_in,
            pair_in,
            aatype.astype(jnp.int32),
            (seq_mask > 0.5).astype(jnp.uint8),
            prepacked_slab,
            num_layers=nl,
            init_rigid_in=None,
            keep_sm_u8=keep_sm,
            sm_kr_f32=sm_kr_f32,
            use_dropout=use_drop,
            stop_rot_gradient=True,
            rec0_bb_only=bool(rec0_bb_only),
            position_scale=float(_cfg_get(sm_config, "position_scale", 20.0)),
            cmdbuf=cmdbuf,
        )


_DEFAULT_BACKEND = Af2NativeBackend()
afm_backends.register_cuda_backend_factory(lambda: _DEFAULT_BACKEND)
_BACKEND_OVERRIDE: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "afm_af2_backend_override",
    default=None,
)


def _backend_coarse(backend: Any) -> bool:
    return afm_backends.backend_is_available(backend) and afm_backends.backend_supports_coarse_trunk(backend)


def _safe_arch_id(backend: Any) -> int:
    fn = getattr(backend, "arch_id", None)
    if not callable(fn):
        return 0
    try:
        return int(fn())
    except Exception:
        return 0


def _safe_is_native_enabled(backend: Any) -> bool:
    fn = getattr(backend, "is_native_enabled", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _safe_is_extra_mask_proven_empty(backend: Any, token: Any) -> bool:
    fn = getattr(backend, "is_extra_mask_proven_empty", None)
    if not callable(fn):
        return False
    try:
        return bool(fn(token))
    except Exception:
        return False


def _emit_af2_banner(plugin_name: str, backend: Any, stage: str = "") -> None:
    bname = afm_backends.backend_name(backend)
    det = afm_backends.backend_details(backend)
    if stage and det:
        detail = f"{det}, {stage}"
    else:
        detail = det or stage
    afm_backends.emit_startup_banner(bname, det)
    afm_backends.emit_activation_banner(plugin_name, bname, detail)
    afm_contract.record_dispatch(plugin_name, stage or "trunk", bname)


def default_af2_backend() -> Any:
    """Return the active AF2 backend via lazy auto-routing (respecting test override)."""
    override = _BACKEND_OVERRIDE.get()
    if override is not None:
        return override
    selected = afm_backends.select_af2_backend(cuda_fallback=_DEFAULT_BACKEND)
    if selected is None:
        return afm_backends.DISABLED_BACKEND
    return selected


@contextlib.contextmanager
def override_af2_backend(backend: Any | None) -> Iterator[Any]:
    """Temporarily inject a custom/mock AF2 backend in the current context."""
    tok = _BACKEND_OVERRIDE.set(backend)
    try:
        yield default_af2_backend()
    finally:
        _BACKEND_OVERRIDE.reset(tok)


# ---------------------------------------------------------------------------
# Strict fail-open eligibility predicates (pure; zero RNG mutation!)
# ---------------------------------------------------------------------------


def _is_expected_coarse_skip(reason: str, backend: Any) -> bool:
    """Return True when declining coarse-trunk dispatch is expected (not a strict error).

    Fine-only adapters (Metal, TPU) deliberately disable coarse full-trunk
    execution (``supports_coarse_trunk=False``) while enabling fine sublayer
    adapters (``supports_fine_ops=True``); declining coarse dispatch hands off
    execution cleanly to ``TriangleMultiplication``/``TriangleAttention``/``Transition``.
    """
    if reason in ("running_init", "no_haiku_frame", "params_not_frozen"):
        return True
    if reason in ("no_coarse_trunk_backend", "aux_disabled", "sm_disabled") and afm_backends.backend_supports_fine_ops(backend):
        return True
    return False


def _check_base_eligibility(
    *,
    global_config: Any,
    backend: Any,
    stage: str,
    plugin_name: str = "af2",
) -> tuple[bool, str, Any | None]:
    if _is_haiku_running_init():
        return False, "running_init", None
    frame = get_current_haiku_frame()
    if frame is None:
        return False, "no_haiku_frame", None
    if not bool(getattr(frame, "params_frozen", False)):
        return False, "params_not_frozen", frame
    # Check backend availability & coarse-trunk capability BEFORE calling coarse-specific methods.
    if not afm_backends.backend_is_available(backend):
        bname = afm_backends.backend_name(backend)
        reason = "non_cuda_backend" if bname in ("cuda", "cpu") else f"{bname}_unavailable"
        return False, reason, frame
    if not afm_backends.backend_supports_coarse_trunk(backend):
        return False, "no_coarse_trunk_backend", frame
    ok_dev, dev_reason = afm_backends.backend_device_supported(backend)
    if not ok_dev:
        return False, dev_reason, frame
    ok_prec, prec_reason = afm_backends.backend_supports_precision(backend)
    if not ok_prec:
        return False, prec_reason, frame
    try:
        if stage == "extra":
            extra_fn = getattr(backend, "is_extra_enabled", None)
            if callable(extra_fn):
                if not extra_fn():
                    return False, "aux_disabled", frame
            else:
                aux_fn = getattr(backend, "is_aux_enabled", None)
                if not (callable(aux_fn) and aux_fn()):
                    return False, "aux_disabled", frame
        elif stage == "tmpl":
            aux_fn = getattr(backend, "is_aux_enabled", None)
            if not (callable(aux_fn) and aux_fn()):
                return False, "aux_disabled", frame
        elif stage == "sm":
            sm_fn = getattr(backend, "is_sm_enabled", None)
            if not (callable(sm_fn) and sm_fn()):
                return False, "sm_disabled", frame
        else:
            nat_fn = getattr(backend, "is_native_enabled", None)
            if not (callable(nat_fn) and nat_fn()):
                return False, "native_trunk_disabled", frame
    except Exception:
        return False, f"{stage}_enable_check_error", frame
    if _cfg_bool(global_config, "use_cueq", False):
        return False, "use_cueq_enabled", frame
    if _is_half_dtype_float16(global_config):
        afm_contract.record_decline(plugin_name, stage, "half_dtype_float16")
        return False, "half_dtype_float16", frame
    if not (_cfg_bool(global_config, "bfloat16", False) or force_bf16_enabled()):
        return False, "not_bfloat16", frame
    return True, "ok", frame


def _check_evo_config(evo_cfg: Any, *, num_blocks: int) -> tuple[bool, str]:
    nb = int(num_blocks)
    if nb < 1 or nb > _MAX_EVO_BLOCKS:
        return False, f"num_blocks={nb}"
    if evo_cfg is None:
        return True, "ok"
    opm = _cfg_get(evo_cfg, "outer_product_mean", None)
    if opm is not None:
        val = _cfg_get(opm, "num_outer_channel", 32)
        if int(val) != 32:
            return False, "opm_num_outer_channel!=32"
        if float(_cfg_get(opm, "dropout_rate", 0.0)) != 0.0:
            return False, "opm_dropout_rate!=0.0"
    for name, expected_heads in (
        ("msa_row_attention_with_pair_bias", 8),
        ("msa_column_attention", 8),
        ("triangle_attention_starting_node", 4),
        ("triangle_attention_ending_node", 4),
    ):
        sub = _cfg_get(evo_cfg, name, None)
        if sub is not None and int(_cfg_get(sub, "num_head", expected_heads)) != expected_heads:
            return False, f"{name}.num_head!={expected_heads}"
    for name in ("msa_transition", "pair_transition"):
        sub = _cfg_get(evo_cfg, name, None)
        if sub is not None:
            if int(_cfg_get(sub, "num_intermediate_factor", 4)) != 4:
                return False, f"{name}.num_intermediate_factor!=4"
            if float(_cfg_get(sub, "dropout_rate", 0.0)) != 0.0:
                return False, f"{name}.dropout_rate!=0.0"
    mr = _cfg_get(evo_cfg, "msa_row_attention_with_pair_bias", None)
    if mr is not None and float(_cfg_get(mr, "dropout_rate", _RATE_MSA_ROW)) != _RATE_MSA_ROW:
        return False, "dropout_rate_mismatch"
    mc = _cfg_get(evo_cfg, "msa_column_attention", None)
    if mc is not None and float(_cfg_get(mc, "dropout_rate", 0.0)) != 0.0:
        return False, "dropout_rate_mismatch"
    for name in (
        "triangle_multiplication_outgoing",
        "triangle_multiplication_incoming",
        "triangle_attention_starting_node",
        "triangle_attention_ending_node",
    ):
        sub = _cfg_get(evo_cfg, name, None)
        if sub is not None and float(_cfg_get(sub, "dropout_rate", _RATE_PAIR)) != _RATE_PAIR:
            return False, "dropout_rate_mismatch"
    return True, "ok"


def _check_tmpl_config(tmpl_cfg: Any) -> tuple[bool, str]:
    if tmpl_cfg is None:
        return False, "missing_template_config"
    tps = _cfg_get(tmpl_cfg, "template_pair_stack", None)
    if tps is None and _cfg_get(tmpl_cfg, "triangle_attention_ending_node", None) is not None:
        tps = tmpl_cfg
    if tps is None:
        return False, "missing_template_pair_stack"
    num_channels = _cfg_get(tmpl_cfg, "num_channels", None)
    if num_channels is None:
        ta_end = _cfg_get(tps, "triangle_attention_ending_node", None)
        num_channels = _cfg_get(ta_end, "value_dim", 0)
    if int(num_channels) != 64:
        return False, "tmpl_num_channels!=64"
    nb = int(_cfg_get(tps, "num_block", 0))
    if nb < 1 or nb > _MAX_TMPL_BLOCKS:
        return False, f"tmpl_num_block={nb}"
    for name in ("triangle_attention_starting_node", "triangle_attention_ending_node"):
        sub = _cfg_get(tps, name, None)
        if sub is None or int(_cfg_get(sub, "num_head", 0)) != 4:
            return False, f"tmpl.{name}.num_head!=4"
    pt = _cfg_get(tps, "pair_transition", None)
    if pt is None or int(_cfg_get(pt, "num_intermediate_factor", 0)) != 2 or float(_cfg_get(pt, "dropout_rate", -1.0)) != 0.0:
        return False, "tmpl.pair_transition_mismatch"
    orient_expect = (
        ("triangle_multiplication_outgoing", "per_row"),
        ("triangle_multiplication_incoming", "per_row"),
        ("triangle_attention_starting_node", "per_row"),
        ("triangle_attention_ending_node", "per_column"),
    )
    for name, orient in orient_expect:
        sub = _cfg_get(tps, name, None)
        if sub is None:
            return False, f"missing_tmpl.{name}"
        if float(_cfg_get(sub, "dropout_rate", -1.0)) != _RATE_PAIR:
            return False, "tmpl_dropout_rate_mismatch"
        if not bool(_cfg_get(sub, "shared_dropout", True)):
            return False, "tmpl_shared_dropout_false"
        if str(_cfg_get(sub, "orientation", orient)) != orient:
            return False, "tmpl_orientation_mismatch"
    return True, "ok"


def _check_extra_msa_config(
    evo_cfg: Any,
    *,
    num_extra_blocks: int,
    model_family: str = "multimer",
) -> tuple[bool, str]:
    nb = int(num_extra_blocks)
    if nb < 1 or nb > _MAX_EXTRA_BLOCKS:
        return False, f"extra_num_blocks={nb}"
    if evo_cfg is None:
        return True, "ok"
    opm = _cfg_get(evo_cfg, "outer_product_mean", None)
    if model_family == "multimer" and opm is not None and not _cfg_bool(opm, "first", True):
        return False, "extra_opm_first_false"
    for name in (
        "triangle_multiplication_outgoing",
        "triangle_multiplication_incoming",
        "triangle_attention_starting_node",
        "triangle_attention_ending_node",
    ):
        sub = _cfg_get(evo_cfg, name, None)
        if sub is not None and float(_cfg_get(sub, "dropout_rate", _RATE_PAIR)) != _RATE_PAIR:
            return False, "extra_dropout_rate_mismatch"
    pt = _cfg_get(evo_cfg, "pair_transition", None)
    if pt is not None:
        if float(_cfg_get(pt, "dropout_rate", 0.0)) != 0.0:
            return False, "extra_pt_dropout!=0.0"
        if int(_cfg_get(pt, "num_intermediate_factor", 4)) != 4:
            return False, "extra_pt_factor!=4"
    return True, "ok"


def _check_sm_eligibility(
    *,
    sm_config: Any,
    global_config: Any,
    single_in: Any,
    pair_in: Any,
    compute_loss: Any,
    init_rigid_in: Any,
    model_family: str,
    frame: Any,
) -> tuple[bool, str]:
    if model_family not in ("multimer", "monomer"):
        return False, f"sm_model_family={model_family}"
    if compute_loss is not None and not _is_jax_tracer(compute_loss) and bool(compute_loss):
        return False, "compute_loss_true"
    if _is_jax_tracer(compute_loss):
        return False, "compute_loss_traced"
    if init_rigid_in is not None:
        return False, "init_rigid_in_present"
    params = getattr(frame, "params", None)
    if (
        model_family == "multimer"
        and isinstance(params, Mapping)
        and _has_scope_prefix(params, f"{_SM_SCOPE}/fold_iteration/affine_update")
    ):
        return False, "sm_monomer_affine_update"
    if not _is_tensor_like(single_in) or int(single_in.ndim) != 2:
        return False, "invalid_single_rank"
    if not _is_tensor_like(pair_in) or int(pair_in.ndim) != 3:
        return False, "invalid_pair_rank"
    l_dim = int(single_in.shape[0])
    if l_dim < 1 or l_dim > _MAX_L:
        return False, f"l_dim={l_dim}"
    if int(single_in.shape[1]) != 384:
        return False, f"c_s={single_in.shape[1]}"
    if int(pair_in.shape[0]) != l_dim or int(pair_in.shape[1]) != l_dim or int(pair_in.shape[2]) != 128:
        return False, f"pair_shape={tuple(pair_in.shape)}"
    if sm_config is not None:
        if not _default_is_sm_config_eligible(sm_config, global_config, single_in, pair_in):
            return False, "sm_config_ineligible"
        expected_scale = 10.0 if model_family == "monomer" else 20.0
        pos_scale = _cfg_get(sm_config, "position_scale", expected_scale)
        if float(pos_scale) != expected_scale:
            return False, f"sm_position_scale={pos_scale}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Slab packing (Tier 1 host cached vs Tier 2 trace-time non-cached)
# ---------------------------------------------------------------------------


def _pack_slabs_uncached(
    params: Mapping[str, Any],
    *,
    config: Any = None,
    global_config: Any = None,
    backend: Any,
    strict: bool = False,
    plugin_name: str = "af2",
) -> PackedModelSlabs:
    model_family = _infer_model_family(config, global_config, params)
    arch_id = _safe_arch_id(backend)
    is_metal = afm_backends.backend_name(backend) == "metal"
    num_evo = _extract_num_evo_blocks(config, default=None if is_metal else 48)
    num_tmpl = _extract_num_tmpl_blocks(config, default=None if is_metal else 2)
    num_extra = _extract_num_extra_blocks(config, default=None if is_metal else 4)

    def _try_pack(stage: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            _fail_open(plugin_name, f"pack_{stage}_failed:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
            return None

    pack_evo_fn = getattr(backend, "pack_evo_slab", None)
    pack_tmpl_fn = getattr(backend, "pack_tmpl_slab", None)
    pack_extra_fn = getattr(backend, "pack_extra_slab", None)
    pack_sm_fn = getattr(backend, "pack_sm_slab", None)

    evo_slab = (
        _try_pack("evo", lambda: pack_evo_fn(params, num_blocks=num_evo))
        if callable(pack_evo_fn) and _has_scope_prefix(params, _EVO_SCOPE)
        else None
    )
    tmpl_slab = (
        _try_pack(
            "tmpl",
            lambda: _call_with_supported_kwargs(
                pack_tmpl_fn,
                params,
                optional_kwargs={"model_family": model_family if model_family != "multimer" else None},
                num_blocks=num_tmpl,
            ),
        )
        if callable(pack_tmpl_fn) and _has_scope_prefix(params, _TMPL_SCOPE)
        else None
    )
    extra_slab = (
        _try_pack("extra", lambda: pack_extra_fn(params, num_blocks=num_extra))
        if callable(pack_extra_fn) and _has_scope_prefix(params, _EXTRA_SCOPE)
        else None
    )
    sm_slab = (
        _try_pack(
            "sm",
            lambda: _call_with_supported_kwargs(
                pack_sm_fn,
                params,
                optional_kwargs={"model_family": model_family if model_family != "multimer" else None},
            ),
        )
        if callable(pack_sm_fn) and _has_scope_prefix(params, _SM_SCOPE)
        else None
    )
    return PackedModelSlabs(
        evo=evo_slab,
        tmpl=tmpl_slab,
        extra=extra_slab,
        sm=sm_slab,
        arch_id=arch_id,
        model_family=model_family,
    )


def get_or_pack_model_slabs(
    params: Any,
    *,
    config: Any = None,
    global_config: Any = None,
    backend: Any | None = None,
    precision: str | None = None,
    strict: bool = False,
    plugin_name: str = "af2",
    weakref_owner: Any = None,
) -> PackedModelSlabs | None:
    """Tier-1 host-cached packing for concrete ``params`` (bypasses cache on tracers)."""
    if not isinstance(params, Mapping) or not params:
        return None
    eff_gc = (
        global_config
        if global_config is not None
        else (
            _cfg_get(_cfg_get(config, "model", None), "global_config", None)
            if _cfg_get(config, "model", None) is not None
            else _cfg_get(config, "global_config", None)
        )
    )
    if _is_half_dtype_float16(eff_gc):
        afm_contract.record_decline(plugin_name, "preload", "half_dtype_float16")
        _log_once(plugin_name, "preload:half_dtype_float16")
        return None
    eff_backend = default_af2_backend() if backend is None else backend
    if not _backend_coarse(eff_backend):
        return None
    ok_prec, _ = afm_backends.backend_supports_precision(eff_backend, precision)
    if not ok_prec:
        return None
    if not _safe_is_native_enabled(eff_backend):
        return None
    ok_dev, _ = afm_backends.backend_device_supported(eff_backend)
    if not ok_dev:
        return None
    if _tree_has_tracer(params) or _in_active_jax_trace() or afm_backends.backend_name(eff_backend) == "metal":
        return _pack_slabs_uncached(
            params,
            config=config,
            global_config=global_config,
            backend=eff_backend,
            strict=strict,
            plugin_name=plugin_name,
        )
    model_family = _infer_model_family(config, global_config, params)
    arch_id = _safe_arch_id(eff_backend)
    device_id = getattr(eff_backend, "device_id", lambda: "unknown")()
    return GLOBAL_HOST_SLAB_CACHE.get_or_build(
        params,
        device_id=device_id,
        arch_id=arch_id,
        model_family=model_family,
        builder=lambda: _pack_slabs_uncached(
            params,
            config=config,
            global_config=global_config,
            backend=eff_backend,
            strict=strict,
            plugin_name=plugin_name,
        ),
        weakref_owner=weakref_owner,
    )


def get_or_pack_pair_step_slabs(
    params: Any,
    *,
    config: Any = None,
    global_config: Any = None,
    backend: Any | None = None,
    strict: bool = False,
    plugin_name: str = "af2",
) -> Any | None:
    """Host-cached Stage-1 per-block pair slabs stacked ``[num_blocks, blk_bytes]``."""
    if not stage1_pair_only_enabled():
        return None
    eff_gc = (
        global_config
        if global_config is not None
        else (
            _cfg_get(_cfg_get(config, "model", None), "global_config", None)
            if _cfg_get(config, "model", None) is not None
            else _cfg_get(config, "global_config", None)
        )
    )
    if _is_half_dtype_float16(eff_gc):
        afm_contract.record_decline(plugin_name, "pair_steps_preload", "half_dtype_float16")
        _log_once(plugin_name, "pair_steps_preload:half_dtype_float16")
        return None
    if not isinstance(params, Mapping) or not _has_scope_prefix(params, _EVO_SCOPE):
        return None
    eff_backend = default_af2_backend() if backend is None else backend
    if not _backend_coarse(eff_backend):
        return None
    ok_prec, _ = afm_backends.backend_supports_precision(eff_backend)
    if not ok_prec:
        return None
    if not _safe_is_native_enabled(eff_backend):
        return None
    ok_dev, _ = afm_backends.backend_device_supported(eff_backend)
    if not ok_dev:
        return None
    pack_ps_fn = getattr(eff_backend, "pack_pair_step_slabs", None)
    if not callable(pack_ps_fn):
        return None
    num_evo = _extract_num_evo_blocks(config, default=48)
    arch_id = _safe_arch_id(eff_backend)

    def _build() -> PackedModelSlabs:
        try:
            ps = pack_ps_fn(params, num_blocks=num_evo)
        except Exception as exc:
            _fail_open(plugin_name, f"pack_pair_steps_failed:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
            ps = None
        return PackedModelSlabs(
            evo=ps,
            arch_id=arch_id,
            model_family=_infer_model_family(config, global_config, params),
        )

    if _tree_has_tracer(params) or _in_active_jax_trace():
        return _build().evo
    wrapped = _PAIR_STEP_SLAB_CACHE.get_or_build(
        params,
        device_id=getattr(eff_backend, "device_id", lambda: "unknown")(),
        arch_id=arch_id,
        model_family=f"pair_steps_{num_evo}",
        builder=_build,
    )
    return wrapped.evo


def _extract_num_msa_cfg(config: Any) -> Any:
    if config is None:
        return None
    val = _cfg_get(config, "num_msa", None)
    if val is not None:
        return val
    emb_cfg = _cfg_get(config, "embeddings_and_evoformer", None)
    if emb_cfg is None:
        model_cfg = _cfg_get(config, "model", None)
        if model_cfg is not None:
            emb_cfg = _cfg_get(model_cfg, "embeddings_and_evoformer", None)
    return _cfg_get(emb_cfg, "num_msa", None) if emb_cfg is not None else None


def _sample_msa_may_create_extra(batch: Mapping[str, Any] | None, config: Any) -> bool:
    """Return True if ``sample_msa`` may populate ``extra_msa`` from raw ``batch['msa']``."""
    if not isinstance(batch, Mapping):
        return False
    raw_msa = batch.get("msa")
    if raw_msa is None or not _is_tensor_like(raw_msa) or int(getattr(raw_msa, "ndim", 0)) < 1:
        return False
    num_msa_cfg = _extract_num_msa_cfg(config)
    if num_msa_cfg is None:
        return True
    return int(raw_msa.shape[0]) > int(num_msa_cfg)


def _detect_host_extra_mask_empty(batch: Mapping[str, Any], config: Any, backend: Af2NativeBackend) -> Any | None:
    emb_cfg = _cfg_get(config, "embeddings_and_evoformer", None)
    if emb_cfg is None:
        model_cfg = _cfg_get(config, "model", None)
        if model_cfg is not None:
            emb_cfg = _cfg_get(model_cfg, "embeddings_and_evoformer", None)

    def _issue() -> Any:
        try:
            return backend.issue_extra_mask_proven_empty()
        except Exception:
            return True

    # Guard sample_msa models (alphafold2/colabfold multimer): sample_msa resamples
    # batch["msa"] into extra_msa, so unknown num_msa or N_msa > num_msa is NEVER provably empty!
    if _sample_msa_may_create_extra(batch, config):
        return None
    raw_msa = batch.get("msa")
    if raw_msa is not None and _is_tensor_like(raw_msa) and int(getattr(raw_msa, "ndim", 0)) >= 1:
        if batch.get("extra_msa_mask") is None:
            return _issue()

    raw_em = batch.get("extra_msa_mask")
    if raw_em is None:
        return None
    ndim = int(getattr(raw_em, "ndim", 0)) if _is_tensor_like(raw_em) else 0
    if _is_tensor_like(raw_em):
        # Static zero-length extra axis: rank-2 (E, L), rank-3 (R, E, L), rank-4+ (B, R, E, L).
        if (ndim == 2 and int(raw_em.shape[0]) == 0) or (ndim >= 3 and int(raw_em.shape[-2]) == 0):
            return _issue()
    if _is_jax_tracer(raw_em):
        return None
    num_extra = _cfg_get(emb_cfg, "num_extra_msa", None) if emb_cfg is not None else None
    if num_extra is not None and ndim >= 2:
        n_ext = int(num_extra)
        if n_ext <= 0:
            return _issue()
        axis = 0 if ndim == 2 else -2
        if n_ext >= int(raw_em.shape[axis]):
            em_slice = raw_em
        elif ndim == 2:
            em_slice = raw_em[:n_ext]
        elif ndim == 3:
            em_slice = raw_em[:, :n_ext, :]
        else:
            em_slice = raw_em[..., :n_ext, :]
    elif num_extra is not None:
        n_ext = int(num_extra)
        if n_ext <= 0:
            return _issue()
        if _is_tensor_like(raw_em) and ndim >= 1 and n_ext >= int(raw_em.shape[0]):
            em_slice = raw_em
        else:
            em_slice = raw_em[:n_ext]
    else:
        em_slice = raw_em
    if _is_concrete_all_zero(em_slice):
        return _issue()
    return None


def _batch_needs_pair_steps(batch: Any, config: Any = None) -> bool:
    if not isinstance(batch, Mapping):
        return False
    emb_cfg = _cfg_get(config, "embeddings_and_evoformer", None)
    tmpl_cfg = _cfg_get(emb_cfg, "template", None) if emb_cfg is not None else _cfg_get(config, "template", None)
    tmpl_enabled = _cfg_bool(tmpl_cfg, "enabled", True) if tmpl_cfg is not None else True
    n_tmpl = 0
    if tmpl_enabled:
        t_aa = batch.get("template_aatype")
        if _is_tensor_like(t_aa) and int(getattr(t_aa, "ndim", 0)) >= 1:
            n_tmpl = int(t_aa.shape[0])
    for key in ("msa_feat", "msa", "msa_act"):
        val = batch.get(key)
        if _is_tensor_like(val) and int(getattr(val, "ndim", 0)) >= 1:
            n_rows = int(val.shape[0])
            # Account for raw 3D msa_feat [N_msa, L, C] plus appended template 1D rows.
            if int(getattr(val, "ndim", 0)) == 3 and n_rows + n_tmpl > _MAX_NATIVE_S:
                return True
            if int(getattr(val, "ndim", 0)) == 4 and int(val.shape[1]) + n_tmpl > _MAX_NATIVE_S:
                return True
    return False


def _inject_tier1_batch_keys(
    batch: Any,
    params: Any,
    *,
    config: Any = None,
    global_config: Any = None,
    backend: Af2NativeBackend | None = None,
    strict: bool = False,
    plugin_name: str = "af2",
) -> Any:
    if not isinstance(batch, Mapping) or SLABS_BATCH_KEY in batch:
        return batch
    eff_backend = default_af2_backend() if backend is None else backend
    if not _backend_coarse(eff_backend):
        return batch
    ok_prec, _ = afm_backends.backend_supports_precision(eff_backend)
    if not ok_prec or not _safe_is_native_enabled(eff_backend):
        return batch
    if _cfg_bool(global_config, "use_cueq", False):
        return batch
    if _is_half_dtype_float16(global_config):
        afm_contract.record_decline(plugin_name, "tier1_inject", "half_dtype_float16")
        _log_once(plugin_name, "tier1_inject:half_dtype_float16")
        return batch
    if global_config is not None and not (_cfg_bool(global_config, "bfloat16", False) or force_bf16_enabled()):
        return batch
    slabs = get_or_pack_model_slabs(
        params,
        config=config,
        global_config=global_config,
        backend=eff_backend,
        strict=strict,
        plugin_name=plugin_name,
    )
    if slabs is None:
        return batch
    updated = dict(batch)
    updated[SLABS_BATCH_KEY] = slabs
    if _batch_needs_pair_steps(batch, config) and not (
        slabs.evo is not None
        and callable(getattr(eff_backend, "supports_zero_copy_pair_step", None))
        and eff_backend.supports_zero_copy_pair_step()
    ):
        pair_steps = get_or_pack_pair_step_slabs(
            params,
            config=config,
            global_config=global_config,
            backend=eff_backend,
            strict=strict,
            plugin_name=plugin_name,
        )
        if pair_steps is not None:
            updated[PAIR_STEPS_BATCH_KEY] = pair_steps
    if EXTRA_EMPTY_BATCH_KEY not in updated:
        token = _detect_host_extra_mask_empty(batch, config, eff_backend)
        if token is not None:
            updated[EXTRA_EMPTY_BATCH_KEY] = token
    return updated


def clear_af2_slab_caches() -> None:
    """Clear Tier-1 global and Stage-1 pair-step host slab caches."""
    GLOBAL_HOST_SLAB_CACHE.clear()
    _PAIR_STEP_SLAB_CACHE.clear()


# ---------------------------------------------------------------------------
# Re-entrancy guard & signature-aware argument extraction
# ---------------------------------------------------------------------------


def _reentrancy_set() -> set[int]:
    s = getattr(_REENTRANCY_LOCAL, "active", None)
    if s is None:
        s = set()
        _REENTRANCY_LOCAL.active = s
    return s


def _make_sig_binder(fn: Callable[..., Any]) -> inspect.Signature | None:
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _get_bound_arg(
    sig: inspect.Signature | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    name: str,
    default: Any = None,
) -> Any:
    if name in kwargs:
        return kwargs[name]
    if sig is None:
        return default
    try:
        ba = sig.bind_partial(*args, **kwargs)
    except TypeError:
        return default
    return ba.arguments.get(name, default)


def _strip_batch_arg(
    sig: inspect.Signature | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    batch_name: str = "batch",
) -> tuple[tuple[Any, ...], dict[str, Any], Any, Any, Any]:
    """Extract and shallow-strip internal ``_afm_*`` keys from *batch* without mutating caller dict."""
    slabs = None
    pair_steps = None
    extra_empty = None

    def _strip_dict(d: Any) -> Any:
        nonlocal slabs, pair_steps, extra_empty
        if not isinstance(d, Mapping):
            return d
        # Read (do NOT pop!) BindCraft2's legacy _tc2_extra_mask_proven_empty token
        # so BindCraft2 fallback paths retain it verbatim.
        if LEGACY_EXTRA_EMPTY_BATCH_KEY in d:
            extra_empty = d.get(LEGACY_EXTRA_EMPTY_BATCH_KEY)
        has_afm = any(
            k in d
            for k in (
                SLABS_BATCH_KEY,
                PAIR_STEPS_BATCH_KEY,
                EXTRA_EMPTY_BATCH_KEY,
            )
        )
        if not has_afm:
            return d
        copy_d = dict(d)
        slabs = copy_d.pop(SLABS_BATCH_KEY, None)
        pair_steps = copy_d.pop(PAIR_STEPS_BATCH_KEY, None)
        afm_extra_empty = copy_d.pop(EXTRA_EMPTY_BATCH_KEY, None)
        if afm_extra_empty is not None:
            extra_empty = afm_extra_empty
        return copy_d

    if batch_name in kwargs and isinstance(kwargs[batch_name], Mapping):
        new_b = _strip_dict(kwargs[batch_name])
        if new_b is not kwargs[batch_name]:
            new_kw = dict(kwargs)
            new_kw[batch_name] = new_b
            return args, new_kw, slabs, pair_steps, extra_empty
        return args, kwargs, slabs, pair_steps, extra_empty

    if sig is not None:
        params_list = list(sig.parameters.keys())
        if batch_name in params_list:
            idx = params_list.index(batch_name)
            if idx < len(args) and isinstance(args[idx], Mapping):
                new_b = _strip_dict(args[idx])
                if new_b is not args[idx]:
                    new_args = list(args)
                    new_args[idx] = new_b
                    return tuple(new_args), kwargs, slabs, pair_steps, extra_empty

    return args, kwargs, slabs, pair_steps, extra_empty


def _stage1_public_step(
    pair_in: Any,
    seq_mask: Any,
    *,
    block_idx: Any = 0,
    pair_step_slab: Any = None,
    evoformer_config: Any,
    global_config: Any,
    is_training: Any,
    safe_key: Any = None,
    pair_sub_keys: tuple[Any, Any, Any, Any] | None = None,
    keep_pair_u8: Any = None,
    pair_kr_f32: Any = None,
    require_grad: bool = False,
) -> Any | None:
    """Internal helper invoked by patched ``EvoformerIteration`` during Stage 1."""
    backend = default_af2_backend()
    if not _backend_coarse(backend):
        return None
    pair_fn = getattr(backend, "try_run_native_pair_stack", None)
    if not callable(pair_fn):
        return None
    eff_slab = pair_step_slab if pair_step_slab is not None else _current_pair_steps()
    if eff_slab is None:
        return None
    use_dropout_val, skip_all_dropout = _resolve_dropout_flags(is_training, global_config)
    subkey = _clone_safekey_if_unused(safe_key)
    sub_pair_keys = (
        tuple(_clone_safekey_if_unused(k) for k in pair_sub_keys)
        if pair_sub_keys is not None and not skip_all_dropout and keep_pair_u8 is None
        else None
    )
    if sub_pair_keys is not None and any(k is None for k in sub_pair_keys):
        sub_pair_keys = None
    res = _call_with_supported_kwargs(
        pair_fn,
        pair_in,
        seq_mask,
        optional_kwargs={
            "require_grad": bool(require_grad),
            "pair_sub_keys": sub_pair_keys,
            "keep_pair_u8": keep_pair_u8,
            "pair_kr_f32": pair_kr_f32,
        },
        evoformer_config=evoformer_config,
        global_config=global_config,
        block_idx=block_idx,
        pair_step_slabs=eff_slab,
        safe_subkey=subkey,
        use_dropout=use_dropout_val,
        skip_all_dropout=skip_all_dropout,
    )
    if res is not None:
        if safe_key is not None and subkey is not None and getattr(subkey, "_used", False):
            safe_key._used = True
        if pair_sub_keys is not None and sub_pair_keys is not None:
            for orig_k in pair_sub_keys:
                if orig_k is not None:
                    orig_k._used = True
    return res


# ---------------------------------------------------------------------------
# Wrapper factories for outer Tier-1 & inner hk.Module.__call__ seams
# ---------------------------------------------------------------------------


def _wrap_alphafold_call(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        active = _reentrancy_set()
        guard_id = guard_key if guard_key is not None else id(_wrapped)
        if guard_id in active:
            return orig_fn(self, *args, **kwargs)
        active.add(guard_id)
        try:
            full_args = (self, *args)
            new_full_args, new_kwargs, tier1_slabs, tier1_pair_steps, tier1_extra_empty = _strip_batch_arg(
                sig, full_args, kwargs, "batch"
            )
            call_args = new_full_args[1:]
            gc = getattr(self, "global_config", None)
            cfg = getattr(self, "config", None)
            backend = default_af2_backend()
            scope_key = None
            slabs = tier1_slabs
            pair_steps = tier1_pair_steps
            extra_empty = tier1_extra_empty

            batch_obj = _get_bound_arg(sig, full_args, kwargs, "batch", None)
            if isinstance(batch_obj, Mapping):
                if _sample_msa_may_create_extra(batch_obj, cfg):
                    extra_empty = False
                elif extra_empty is None:
                    extra_empty = _detect_host_extra_mask_empty(batch_obj, cfg, backend)

            if slabs is not None:
                frame = get_current_haiku_frame()
                fid = getattr(frame, "frame_id", None) if frame is not None else None
                scope_key = (fid, _current_trace_token())
            elif not _in_outer_alphafold_scope():
                # Tier-2 hoisted fallback: strictly outside hk.while_loop / hk.fori_loop.
                ok, reason, frame = _check_base_eligibility(
                    global_config=gc, backend=backend, stage="evo", plugin_name=plugin_name
                )
                if ok and frame is not None:
                    params = getattr(frame, "params", None)
                    if isinstance(params, Mapping) and params:
                        scope_key = (getattr(frame, "frame_id", None), _current_trace_token())
                        slabs = _pack_slabs_uncached(
                            params,
                            config=cfg,
                            global_config=gc,
                            backend=backend,
                            strict=strict,
                            plugin_name=plugin_name,
                        )
                        if (
                            stage1_pair_only_enabled()
                            and _batch_needs_pair_steps(batch_obj, cfg)
                            and _has_scope_prefix(params, _EVO_SCOPE)
                            and not (
                                slabs.evo is not None
                                and callable(getattr(backend, "supports_zero_copy_pair_step", None))
                                and backend.supports_zero_copy_pair_step()
                            )
                        ):
                            try:
                                pair_steps = backend.pack_pair_step_slabs(
                                    params, num_blocks=_extract_num_evo_blocks(cfg, default=48)
                                )
                            except Exception as exc:
                                _fail_open(
                                    plugin_name,
                                    f"tier2_pack_pair_steps_failed:{type(exc).__name__}:{exc}",
                                    strict=strict,
                                    exc=exc,
                                )
                                pair_steps = None
                    else:
                        _fail_open(plugin_name, "tier2_missing_frame_params", strict=False, soft=True)
                else:
                    if not _is_expected_coarse_skip(reason, backend):
                        _fail_open(plugin_name, f"tier2_skip:{reason}", strict=False)

            meta = _TraceMeta(
                in_alphafold=True,
                pair_steps=pair_steps,
                extra_mask_proven_empty=extra_empty,
            )
            with _trace_meta_scope(meta):
                if slabs is not None:
                    with trace_slab_scope(scope_key, slabs):
                        return orig_fn(self, *call_args, **new_kwargs)
                return orig_fn(self, *call_args, **new_kwargs)
        finally:
            active.discard(guard_id)

    return _wrapped


def _run_stopped_recycle_af_iteration(
    self_iter: Any,
    batch: Mapping[str, Any],
    safe_key: Any,
) -> dict[str, Any] | None:
    """Run stopped recycle iteration skipping dead confidence/aux heads."""
    mod = sys.modules.get(self_iter.__class__.__module__)
    if mod is None:
        return None
    ee_cls = getattr(mod, "EmbeddingsAndEvoformer", None)
    if ee_cls is None:
        return None
    c = getattr(self_iter, "config", None)
    gc = getattr(self_iter, "global_config", None)
    heads_cfg = _cfg_get(c, "heads", None)
    if c is None or gc is None or heads_cfg is None:
        return None

    model_family = _infer_model_family(c, gc, getattr(get_current_haiku_frame(), "params", None))
    is_training = batch.get("use_dropout", False) if isinstance(batch, Mapping) else False
    ee_mod = ee_cls(_cfg_get(c, "embeddings_and_evoformer", None), gc)
    ee_sig = _make_sig_binder(ee_mod.__call__)
    ee_kw: dict[str, Any] = {}
    if ee_sig is not None:
        if "is_training" in ee_sig.parameters:
            ee_kw["is_training"] = is_training
        elif "use_dropout" in ee_sig.parameters and ee_sig.parameters["use_dropout"].default is inspect.Parameter.empty:
            ee_kw["use_dropout"] = is_training
    if model_family == "multimer" and hasattr(mod, "folding_multimer"):
        if safe_key is None:
            hk, _ = _import_haiku_base()
            prng_mod = getattr(mod, "prng", None)
            sk_cls = getattr(prng_mod, "SafeKey", prng_compat.SafeKey) if prng_mod is not None else prng_compat.SafeKey
            safe_key = sk_cls(hk.next_rng_key()) if hk is not None else _make_dummy_safe_key(mod, None)
        safe_key, safe_subkey = safe_key.split()
        if ee_sig is None or "safe_key" in ee_sig.parameters:
            ee_kw["safe_key"] = safe_subkey
        representations = ee_mod(batch, **ee_kw)
        ret: dict[str, Any] = {"representations": representations}
        sm_cfg = _cfg_get(heads_cfg, "structure_module", None)
        if sm_cfg is not None and _cfg_get(sm_cfg, "weight", 0) and "entity_id" in batch and "all_atom_positions" in batch:
            fm_mod = getattr(mod, "folding_multimer", None)
            sm_cls = getattr(fm_mod, "StructureModule", None) if fm_mod is not None else None
            if sm_cls is not None:
                sm_mod = sm_cls(sm_cfg, gc)
                sm_sig = _make_sig_binder(sm_mod.__call__)
                sm_kw: dict[str, Any] = {}
                if sm_sig is not None and "is_training" in sm_sig.parameters:
                    sm_kw["is_training"] = is_training
                sm_out = sm_mod(representations, batch, **sm_kw)
                ret["structure_module"] = sm_out
                if isinstance(sm_out, dict) and "act" in sm_out:
                    representations["structure_module"] = sm_out.pop("act")
        if _cfg_bool(gc, "use_dgram", False):
            dg_cfg = _cfg_get(heads_cfg, "distogram", None)
            dg_cls = getattr(getattr(mod, "modules", mod), "DistogramHead", None)
            if dg_cfg is not None and _cfg_get(dg_cfg, "weight", 0) and dg_cls is not None:
                ret["distogram"] = dg_cls(dg_cfg, gc)(representations, batch)
        return ret

    if model_family == "monomer" and hasattr(mod, "folding"):
        representations = ee_mod(batch, **ee_kw)
        ret = {"representations": representations}
        sm_cfg = _cfg_get(heads_cfg, "structure_module", None)
        if sm_cfg is not None and _cfg_get(sm_cfg, "weight", 0):
            f_mod = getattr(mod, "folding", None)
            sm_cls = getattr(f_mod, "StructureModule", None) if f_mod is not None else None
            if sm_cls is not None:
                sm_mod = sm_cls(sm_cfg, gc)
                sm_sig = _make_sig_binder(sm_mod.__call__)
                sm_kw = {}
                if sm_sig is not None and "is_training" in sm_sig.parameters:
                    sm_kw["is_training"] = is_training
                sm_out = sm_mod(representations, batch, **sm_kw)
                ret["structure_module"] = sm_out
                if isinstance(sm_out, dict) and "representations" in sm_out:
                    representations.update(sm_out.pop("representations"))
        if _cfg_bool(gc, "use_dgram", False):
            dg_cfg = _cfg_get(heads_cfg, "distogram", None)
            dg_cls = getattr(mod, "DistogramHead", None)
            if dg_cfg is not None and _cfg_get(dg_cfg, "weight", 0) and dg_cls is not None:
                ret["distogram"] = dg_cls(dg_cfg, gc)(representations, batch)
        return ret

    return None


def _simulate_hk_sm_root_key(frame: Any, advance_steps: int) -> Any | None:
    """Peek Haiku ``PRNGSequence`` and return the key that ``StructureModule`` will draw."""
    hk, _ = _import_haiku_base()
    seq = _active_rng_seq(frame)
    if hk is None or seq is None or not hasattr(seq, "internal_state"):
        return None
    try:
        state = seq.internal_state
        probe_key = state[0] if isinstance(state, tuple) and len(state) >= 1 else state
        temp_seq = hk.PRNGSequence(probe_key)
        if hasattr(temp_seq, "replace_internal_state"):
            temp_seq.replace_internal_state(state)
        for _ in range(int(advance_steps)):
            next(temp_seq)
        return next(temp_seq)
    except Exception:
        return None


def _maybe_build_prepacked_dropouts(
    self_iter: Any,
    batch: Mapping[str, Any],
    safe_key: Any,
    slabs: PackedModelSlabs | None,
    backend: Af2NativeBackend,
) -> tuple[Any | None, Any]:
    """Invoke single-launch ``pack_pass_dropouts`` once per pass when all 4 multimer stages qualify."""
    if _current_prepacked_dropouts() is not None or slabs is None:
        return None, safe_key
    if slabs.evo is None or slabs.tmpl is None or slabs.extra is None or slabs.sm is None:
        return None, safe_key
    supports_pd = getattr(backend, "supports_prepacked_dropouts", None)
    if not callable(supports_pd) or not supports_pd():
        return None, safe_key
    gc = getattr(self_iter, "global_config", None)
    cfg = getattr(self_iter, "config", None)
    if gc is None or cfg is None or _cfg_bool(gc, "use_cueq", False) or _is_half_dtype_float16(gc):
        return None, safe_key
    if not (_cfg_bool(gc, "bfloat16", False) or force_bf16_enabled()):
        return None, safe_key
    frame = get_current_haiku_frame()
    if frame is None or not bool(getattr(frame, "params_frozen", False)):
        return None, safe_key
    model_family = _infer_model_family(cfg, gc, getattr(frame, "params", None))
    if model_family != "multimer":
        return None, safe_key
    is_training = batch.get("use_dropout", False) if isinstance(batch, Mapping) else False
    use_dropout_val, skip_all_dropout = _resolve_dropout_flags(is_training, gc)
    if skip_all_dropout:
        return None, safe_key
    t_aa = batch.get("template_aatype")
    msa_feat = batch.get("msa_feat")
    if not _is_tensor_like(t_aa) or not _is_tensor_like(msa_feat):
        return None, safe_key
    emb_cfg = _cfg_get(cfg, "embeddings_and_evoformer", None)
    tmpl_cfg = _cfg_get(emb_cfg, "template", None) if emb_cfg is not None else None
    if tmpl_cfg is None or not _cfg_bool(tmpl_cfg, "enabled", False):
        return None, safe_key
    l_dim = int(msa_feat.shape[1]) if int(msa_feat.ndim) >= 2 else 0
    if l_dim < 1 or l_dim > _MAX_L:
        return None, safe_key
    nt = int(t_aa.shape[0])
    num_tmpl_blocks = _extract_num_tmpl_blocks(cfg, default=2)
    num_extra_blocks = _extract_num_extra_blocks(cfg, default=4)
    num_main_blocks = _extract_num_evo_blocks(cfg, default=48)
    sm_cfg = _extract_sm_config(cfg)
    num_sm_layers = int(_cfg_get(sm_cfg, "num_layer", 8)) if sm_cfg is not None else 8
    evo_cfg = _extract_evo_config(cfg)
    opm_first = _cfg_bool(_cfg_get(evo_cfg, "outer_product_mean", None), "first", True)
    extra_token = _current_extra_empty_token()
    if extra_token is None and LEGACY_EXTRA_EMPTY_BATCH_KEY in batch:
        extra_token = batch.get(LEGACY_EXTRA_EMPTY_BATCH_KEY)
    raw_em = batch.get("extra_msa_mask")
    if _sample_msa_may_create_extra(batch, cfg):
        empty_extra = False
    else:
        empty_extra = bool(
            _safe_is_extra_mask_proven_empty(backend, extra_token)
            or _is_concrete_all_zero(raw_em)
        )
    if safe_key is None:
        return None, safe_key
    try:
        import jax  # type: ignore
        from ariax_formers.jax import prng_pack

        pack_fn = getattr(prng_pack, "pack_pass_dropouts", None)
        if not callable(pack_fn):
            return None, safe_key
        raw_iter_key = _raw_key_from_safekey(safe_key)
        if raw_iter_key is None:
            return None, safe_key
        _, evo_root_key = jax.random.split(raw_iter_key, 2)
        sm_root_key = _simulate_hk_sm_root_key(frame, nt + 2)
        dpack = pack_fn(
            evo_root_key,
            L=l_dim,
            use_dropout=use_dropout_val,
            sm_root_key=sm_root_key,
            opm_first=opm_first,
            multimer_mode=True,
            include_alphafold_iteration_split=False,
            template_enabled=True,
            num_templates=nt,
            num_tmpl_blocks=num_tmpl_blocks,
            num_extra_blocks=num_extra_blocks,
            num_main_blocks=num_main_blocks,
            num_sm_layers=num_sm_layers,
            empty_extra_msa=empty_extra,
        )
        return dpack, safe_key
    except Exception:
        return None, safe_key


def _wrap_alphafold_iteration_call(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        active = _reentrancy_set()
        guard_id = guard_key if guard_key is not None else id(_wrapped)
        if guard_id in active:
            return orig_fn(self, *args, **kwargs)
        active.add(guard_id)
        try:
            full_args = (self, *args)
            batch_obj = _get_bound_arg(sig, full_args, kwargs, "batch", None)
            safe_key_arg = _get_bound_arg(sig, full_args, kwargs, "safe_key", None)
            backend = default_af2_backend()

            # Inside an active AlphaFold scope: handle stopped-recycle head skipping & single-launch dropout pack.
            if _in_outer_alphafold_scope() or current_trace_slabs() is not None:
                if _is_haiku_running_init():
                    return orig_fn(self, *args, **kwargs)
                slabs = current_trace_slabs()
                dpack = None
                if isinstance(batch_obj, Mapping):
                    dpack, safe_key_arg = _maybe_build_prepacked_dropouts(
                        self, batch_obj, safe_key_arg, slabs, backend
                    )
                if _in_stopped_recycle() and isinstance(batch_obj, Mapping):
                    sr_snap = _snapshot_haiku_frame_state(get_current_haiku_frame())
                    try:
                        with _trace_meta_scope(_TraceMeta(prepacked_dropouts=dpack)):
                            fast_ret = _run_stopped_recycle_af_iteration(self, batch_obj, safe_key_arg)
                    except Exception as exc:
                        if not _restore_haiku_frame_state(sr_snap):
                            raise _HaikuFrameDirtyError(
                                f"stopped_recycle mutated Haiku params before error: {exc}"
                            ) from exc
                        _fail_open(plugin_name, f"stopped_recycle:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                        fast_ret = None
                    if fast_ret is not None:
                        return fast_ret
                    _restore_haiku_frame_state(sr_snap)
                if dpack is not None:
                    with _trace_meta_scope(_TraceMeta(prepacked_dropouts=dpack)):
                        return orig_fn(self, *args, **kwargs)
                return orig_fn(self, *args, **kwargs)

            new_full_args, new_kwargs, tier1_slabs, tier1_pair_steps, tier1_extra_empty = _strip_batch_arg(
                sig, full_args, kwargs, "batch"
            )
            call_args = new_full_args[1:]
            gc = getattr(self, "global_config", None)
            cfg = getattr(self, "config", None)
            slabs = tier1_slabs
            pair_steps = tier1_pair_steps
            extra_empty = tier1_extra_empty
            scope_key = (None, _current_trace_token())
            if slabs is None:
                ok, reason, frame = _check_base_eligibility(
                    global_config=gc, backend=backend, stage="evo", plugin_name=plugin_name
                )
                if ok and frame is not None and isinstance(getattr(frame, "params", None), Mapping) and frame.params:
                    scope_key = (getattr(frame, "frame_id", None), _current_trace_token())
                    slabs = _pack_slabs_uncached(
                        frame.params,
                        config=cfg,
                        global_config=gc,
                        backend=backend,
                        strict=strict,
                        plugin_name=plugin_name,
                    )
                elif not _is_expected_coarse_skip(reason, backend):
                    _fail_open(plugin_name, f"iter_skip:{reason}", strict=False)
            dpack = None
            if isinstance(batch_obj, Mapping) and _sample_msa_may_create_extra(batch_obj, cfg):
                extra_empty = False
            if isinstance(batch_obj, Mapping) and not _is_haiku_running_init():
                dpack, _ = _maybe_build_prepacked_dropouts(self, batch_obj, safe_key_arg, slabs, backend)
            meta = _TraceMeta(
                in_alphafold=True,
                pair_steps=pair_steps,
                extra_mask_proven_empty=extra_empty,
                prepacked_dropouts=dpack,
            )
            with _trace_meta_scope(meta):
                if slabs is not None:
                    with trace_slab_scope(scope_key, slabs):
                        return orig_fn(self, *call_args, **new_kwargs)
                return orig_fn(self, *call_args, **new_kwargs)
        finally:
            active.discard(guard_id)

    return _wrapped


def _wrap_template_embedding_call(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_haiku_running_init():
            return orig_fn(self, *args, **kwargs)
        active = _reentrancy_set()
        gk = guard_key if guard_key is not None else id(_wrapped)
        if gk in active:
            return orig_fn(self, *args, **kwargs)
        active.add(gk)
        try:
            if _has_non_inert_unknown_kwargs(
                kwargs,
                frozenset({
                    "acts_in",
                    "query_embedding",
                    "template_batch",
                    "batch",
                    "seq_mask",
                    "padding_mask_2d",
                    "mask_2d",
                    "multichain_mask_2d",
                    "precomputed_pair_0_7",
                    "prepacked_keep_tmpl",
                    "prepacked_pair_kr",
                    "prepacked_hk_consumed",
                    "safe_key",
                    "use_dropout",
                    "is_training",
                }),
            ):
                return orig_fn(self, *args, **kwargs)
            full_args = (self, *args)
            acts_in = _get_bound_arg(sig, full_args, kwargs, "acts_in", None)
            query_embedding = _get_bound_arg(sig, full_args, kwargs, "query_embedding", None)
            template_batch = _get_bound_arg(sig, full_args, kwargs, "template_batch", None)
            if template_batch is None:
                template_batch = _get_bound_arg(sig, full_args, kwargs, "batch", None)
            seq_mask = _get_bound_arg(sig, full_args, kwargs, "seq_mask", None)
            padding_mask_2d = _get_bound_arg(sig, full_args, kwargs, "padding_mask_2d", None)
            if padding_mask_2d is None:
                padding_mask_2d = _get_bound_arg(sig, full_args, kwargs, "mask_2d", None)
            multichain_mask_2d = _get_bound_arg(sig, full_args, kwargs, "multichain_mask_2d", None)
            precomputed_pair_0_7 = _get_bound_arg(sig, full_args, kwargs, "precomputed_pair_0_7", None)
            prepacked_keep_tmpl = _get_bound_arg(sig, full_args, kwargs, "prepacked_keep_tmpl", None)
            prepacked_pair_kr = _get_bound_arg(sig, full_args, kwargs, "prepacked_pair_kr", None)
            if prepacked_keep_tmpl is None:
                dpack = _current_prepacked_dropouts()
                if dpack is not None and getattr(dpack, "keep_tmpl_u8", None) is not None:
                    prepacked_keep_tmpl = dpack.keep_tmpl_u8
                    if prepacked_pair_kr is None and getattr(dpack, "pair_kr_bf16", None) is not None:
                        import jax.numpy as jnp  # type: ignore

                        prepacked_pair_kr = dpack.pair_kr_bf16.astype(jnp.float32).reshape((1,))
            prepacked_hk_consumed = bool(_get_bound_arg(sig, full_args, kwargs, "prepacked_hk_consumed", False))
            safe_key = _get_bound_arg(sig, full_args, kwargs, "safe_key", None)

            # Resolve active dropout across ColabDesign (use_dropout), AF2/ColabFold (is_training), and BindCraft2.
            use_dropout_arg = _get_bound_arg(sig, full_args, kwargs, "use_dropout", None)
            if use_dropout_arg is not None:
                is_training = use_dropout_arg
            else:
                is_training = _get_bound_arg(sig, full_args, kwargs, "is_training", None)
                if is_training is None and isinstance(template_batch, Mapping) and "use_dropout" in template_batch:
                    is_training = template_batch["use_dropout"]
                if is_training is None:
                    embed_ctx = _current_embed_ctx()
                    is_training = embed_ctx.is_training if embed_ctx is not None else False

            # Legacy/direct rank-4 acts_in path (synthetic tests & direct callers).
            is_rank4_direct = _is_tensor_like(acts_in) and int(acts_in.ndim) == 4
            if not is_rank4_direct and _is_tensor_like(query_embedding) and int(query_embedding.ndim) == 4:
                acts_in = query_embedding
                is_rank4_direct = True

            # Real upstream rank-3 query_embedding + template_batch path.
            is_upstream_rank3 = (
                (not is_rank4_direct)
                and _is_tensor_like(query_embedding)
                and int(query_embedding.ndim) == 3
                and isinstance(template_batch, Mapping)
                and "template_aatype" in template_batch
                and _is_tensor_like(padding_mask_2d)
            )
            if not is_rank4_direct and not is_upstream_rank3:
                return orig_fn(self, *args, **kwargs)
            if is_rank4_direct and (not _is_tensor_like(seq_mask) or not _is_tensor_like(padding_mask_2d)):
                return orig_fn(self, *args, **kwargs)

            gc = getattr(self, "global_config", None)
            tmpl_cfg = getattr(self, "config", None)
            backend = default_af2_backend()
            ok, reason, frame = _check_base_eligibility(
                global_config=gc, backend=backend, stage="tmpl", plugin_name=plugin_name
            )
            if not ok:
                if not _is_expected_coarse_skip(reason, backend):
                    _fail_open(plugin_name, f"tmpl:{reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            is_mono_module = self.__class__.__module__.endswith(".modules") and not _cfg_bool(gc, "multimer_mode", False)
            model_family = _infer_model_family(tmpl_cfg, gc, getattr(frame, "params", None))
            if is_mono_module or model_family == "monomer":
                # Monomer TemplateEmbedding delegates per-template stacks to TemplatePairStack.__call__.
                return orig_fn(self, *args, **kwargs)
            if model_family != "multimer":
                _fail_open(plugin_name, f"tmpl:model_family={model_family}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            slabs = current_trace_slabs()
            if slabs is None or slabs.tmpl is None:
                _fail_open(plugin_name, "tmpl:missing_slab", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)
            if _tree_has_ad_tracer(slabs.tmpl) or _scope_params_have_ad_tracer(frame, _TMPL_SCOPE):
                _fail_open(plugin_name, "tmpl:weights_traced_non_frozen", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)

            cfg_ok, cfg_reason = _check_tmpl_config(tmpl_cfg)
            if not cfg_ok:
                _fail_open(plugin_name, f"tmpl:{cfg_reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            if is_upstream_rank3:
                if not (_is_bfloat16(query_embedding) or force_bf16_enabled()):
                    _fail_open(plugin_name, f"tmpl:query_dtype={query_embedding.dtype}", strict=strict)
                    return orig_fn(self, *args, **kwargs)
                nt = int(template_batch["template_aatype"].shape[0])
                l_dim, l2_dim, _c_q = (int(d) for d in query_embedding.shape)
                if nt < 1 or l_dim < 1 or l_dim > _MAX_L or l2_dim != l_dim:
                    _fail_open(plugin_name, f"tmpl:query_shape={tuple(query_embedding.shape)}_nt={nt}", strict=strict)
                    return orig_fn(self, *args, **kwargs)
                mod = sys.modules.get(self.__class__.__module__)
                ste_cls = getattr(mod, "SingleTemplateEmbedding", None) if mod is not None else None
                if ste_cls is None:
                    _fail_open(plugin_name, "tmpl:missing_SingleTemplateEmbedding", strict=strict)
                    return orig_fn(self, *args, **kwargs)

                # Resolve outer seq_mask from explicit arg, EmbeddingsAndEvoformer ctx, or mask_2d diagonal.
                if seq_mask is None:
                    embed_ctx = _current_embed_ctx()
                    if embed_ctx is not None and _is_tensor_like(embed_ctx.seq_mask):
                        seq_mask = embed_ctx.seq_mask
                    else:
                        import jax.numpy as jnp  # type: ignore

                        seq_mask = jnp.diag(padding_mask_2d)

                # Check dropout/RNG preconditions BEFORE consuming any key or building acts_in.
                use_dropout_val, skip_all_dropout = _resolve_dropout_flags(is_training, gc)
                if not skip_all_dropout and safe_key is None and _active_rng_seq(frame) is None:
                    _fail_open(plugin_name, "tmpl:missing_rng_key", strict=strict)
                    return orig_fn(self, *args, **kwargs)

                # Construct [N_tmpl, L, L, 64] pair activations via unmodified upstream SingleTemplateEmbedding!
                capture_snap = _snapshot_haiku_frame_state(frame)
                try:
                    import jax  # type: ignore

                    template_embedder = ste_cls(tmpl_cfg, gc)
                    ste_sig = _make_sig_binder(template_embedder.__call__)
                    dummy_sk = _make_dummy_safe_key(mod, safe_key)

                    def _extract_single_act(tb_i: Any, pre_i: Any = None) -> Any:
                        extra_kw: dict[str, Any] = {"safe_key": dummy_sk}
                        if (
                            pre_i is not None
                            and ste_sig is not None
                            and "precomputed_pair_0_7" in ste_sig.parameters
                        ):
                            extra_kw["precomputed_pair_0_7"] = pre_i
                        with _trace_meta_scope(_TraceMeta(tmpl_capture=True)):
                            try:
                                if (
                                    ste_sig is not None
                                    and "template_batch" not in ste_sig.parameters
                                    and "template_aatype" in ste_sig.parameters
                                    and "template_all_atom_positions" in ste_sig.parameters
                                    and "template_all_atom_mask" in ste_sig.parameters
                                ):
                                    # Unmodified DeepMind AF2 / ColabFold unpack template_batch tensors.
                                    ste_args: tuple[Any, ...] = (
                                        query_embedding,
                                        tb_i["template_aatype"],
                                        tb_i["template_all_atom_positions"],
                                        tb_i["template_all_atom_mask"],
                                        padding_mask_2d,
                                        multichain_mask_2d,
                                    )
                                else:
                                    # ColabDesign / BindCraft2 accept template_batch mapping directly.
                                    ste_args = (
                                        query_embedding,
                                        tb_i,
                                        padding_mask_2d,
                                        multichain_mask_2d,
                                    )
                                _call_with_dropout_kw(
                                    template_embedder,
                                    ste_sig,
                                    use_dropout_val,
                                    *ste_args,
                                    **extra_kw,
                                )
                            except _CapturedTemplateActs as cap:
                                return cap.acts
                        raise RuntimeError("SingleTemplateEmbedding did not reach layer_stack capture seam")

                    # Keep only keys that SingleTemplateEmbedding uses (aligned with upstream template_batch).
                    tb_keys = (
                        "template_aatype",
                        "template_all_atom_positions",
                        "template_all_atom_mask",
                        "template_dgram",
                    )
                    filtered_tb = {k: template_batch[k] for k in tb_keys if k in template_batch}
                    if len(filtered_tb) == 0:
                        filtered_tb = dict(template_batch)

                    if precomputed_pair_0_7 is not None:
                        if (
                            nt != 1
                            or int(getattr(precomputed_pair_0_7, "ndim", 0)) != 4
                            or int(precomputed_pair_0_7.shape[0]) != 1
                        ):
                            if not _restore_haiku_frame_state(capture_snap):
                                raise _HaikuFrameDirtyError("TemplateEmbedding capture mutated unfrozen Haiku params")
                            _fail_open(plugin_name, "tmpl:multi_template_precomputed_pair", strict=False, soft=True)
                            return orig_fn(self, *args, **kwargs)
                        q_proj = _extract_single_act(
                            jax.tree_util.tree_map(lambda x: x[0], filtered_tb),
                            pre_i=precomputed_pair_0_7[0],
                        )
                        acts_in = q_proj[None]
                    elif nt == 1:
                        tb0 = jax.tree_util.tree_map(lambda x: x[0], filtered_tb)
                        acts_in = _extract_single_act(tb0)[None]
                    else:
                        def _build_one(_carry: Any, tb_i: Any) -> tuple[None, Any]:
                            return None, _extract_single_act(tb_i)

                        _, acts_in = jax.lax.scan(_build_one, None, filtered_tb)
                except _HaikuFrameDirtyError:
                    raise
                except Exception as exc:
                    if not _restore_haiku_frame_state(capture_snap):
                        raise _HaikuFrameDirtyError(
                            f"TemplateEmbedding capture mutated Haiku params before error: {exc}"
                        ) from exc
                    _fail_open(plugin_name, f"tmpl:capture:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                    return orig_fn(self, *args, **kwargs)
                else:
                    if not _restore_haiku_frame_state(capture_snap):
                        raise _HaikuFrameDirtyError("TemplateEmbedding capture unexpectedly mutated Haiku params")
            else:
                use_dropout_val, skip_all_dropout = _resolve_dropout_flags(is_training, gc)
                if not skip_all_dropout and safe_key is None and _active_rng_seq(frame) is None:
                    _fail_open(plugin_name, "tmpl:missing_rng_key", strict=strict)
                    return orig_fn(self, *args, **kwargs)

            nt, l_dim, l2_dim, c_t = (int(d) for d in acts_in.shape)
            if nt < 1 or l_dim < 1 or l_dim > _MAX_L or l2_dim != l_dim or c_t != 64:
                _fail_open(plugin_name, f"tmpl:shape={tuple(acts_in.shape)}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            if not (_is_bfloat16(acts_in) or force_bf16_enabled()):
                _fail_open(plugin_name, f"tmpl:dtype={acts_in.dtype}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            orig_out_dtype = query_embedding.dtype if is_upstream_rank3 and _is_tensor_like(query_embedding) else acts_in.dtype
            acts_call = acts_in
            if not _is_bfloat16(acts_in) and force_bf16_enabled():
                import jax.numpy as jnp  # type: ignore

                acts_call = acts_in.astype(jnp.bfloat16)

            rng_snap = _snapshot_rng_state(frame)
            created_safe_key = False
            sub_safe_key = None
            if safe_key is not None:
                sub_safe_key = _clone_safekey_if_unused(safe_key)
            elif not skip_all_dropout and _active_rng_seq(frame) is not None:
                hk, _ = _import_haiku_base()
                if hk is not None:
                    sub_safe_key = prng_compat.SafeKey(hk.next_rng_key())
                    created_safe_key = True
            tmpl_fn = getattr(backend, "try_run_native_template_stack", None)
            if not callable(tmpl_fn):
                _restore_rng_state(rng_snap)
                _fail_open(plugin_name, "tmpl:missing_coarse_adapter", strict=strict)
                return orig_fn(self, *args, **kwargs)
            try:
                out = _call_with_supported_kwargs(
                    tmpl_fn,
                    acts_call,
                    seq_mask,
                    padding_mask_2d,
                    optional_kwargs={
                        "prepacked_keep_tmpl": prepacked_keep_tmpl,
                        "prepacked_pair_kr": prepacked_pair_kr,
                        "weights_proven_frozen": _current_slabs_proven_frozen(),
                    },
                    template_config=tmpl_cfg,
                    global_config=gc,
                    safe_key=sub_safe_key,
                    use_dropout=use_dropout_val,
                    skip_all_dropout=skip_all_dropout,
                    prepacked_slab=slabs.tmpl,
                )
            except Exception as exc:
                _restore_rng_state(rng_snap)
                _fail_open(plugin_name, f"tmpl:runtime:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                return orig_fn(self, *args, **kwargs)
            if out is None:
                _restore_rng_state(rng_snap)
                _fail_open(plugin_name, "tmpl:backend_declined", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)
            _emit_af2_banner(plugin_name, backend, "template_stack")

            # Commit SafeKey consumption + exact N_tmpl Haiku RNG steps ONLY after native success.
            if safe_key is not None and sub_safe_key is not None and getattr(sub_safe_key, "_used", False):
                safe_key._used = True
            if not _should_skip_rng_advance(plugin_name, skip_all_dropout, prepacked_hk_consumed):
                if not created_safe_key and safe_key is None and plugin_name != "bindcraft2":
                    hk, _ = _import_haiku_base()
                    if hk is not None and _active_rng_seq(frame) is not None:
                        hk.next_rng_key()
                _advance_maybe_rng_key(nt)
            if _is_tensor_like(out) and out.dtype != orig_out_dtype:
                out = out.astype(orig_out_dtype)
            return out
        finally:
            active.discard(gk)

    return _wrapped


def _wrap_template_pair_stack_call(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    """AF2-Monomer ``TemplatePairStack.__call__`` seam (``ta_first=True, has_tail=False``)."""
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_haiku_running_init():
            return orig_fn(self, *args, **kwargs)
        active = _reentrancy_set()
        gk = guard_key if guard_key is not None else id(_wrapped)
        if gk in active:
            return orig_fn(self, *args, **kwargs)
        active.add(gk)
        try:
            if _has_non_inert_unknown_kwargs(
                kwargs,
                frozenset({"pair_act", "pair_mask", "use_dropout", "is_training", "safe_key"}),
            ):
                return orig_fn(self, *args, **kwargs)
            full_args = (self, *args)
            pair_act = _get_bound_arg(sig, full_args, kwargs, "pair_act", None)
            pair_mask = _get_bound_arg(sig, full_args, kwargs, "pair_mask", None)
            use_dropout = _get_bound_arg(sig, full_args, kwargs, "use_dropout", False)
            safe_key = _get_bound_arg(sig, full_args, kwargs, "safe_key", None)
            if not _is_tensor_like(pair_act) or int(pair_act.ndim) != 3 or not _is_tensor_like(pair_mask):
                return orig_fn(self, *args, **kwargs)
            gc = getattr(self, "global_config", None)
            tps_cfg = getattr(self, "config", None)
            backend = default_af2_backend()
            ok, reason, frame = _check_base_eligibility(
                global_config=gc, backend=backend, stage="tmpl", plugin_name=plugin_name
            )
            if not ok or frame is None:
                if not _is_expected_coarse_skip(reason, backend):
                    _fail_open(plugin_name, f"tmpl_mono:{reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            slabs = current_trace_slabs()
            if slabs is None or slabs.tmpl is None:
                _fail_open(plugin_name, "tmpl_mono:missing_slab", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)
            if _tree_has_ad_tracer(slabs.tmpl) or _scope_params_have_ad_tracer(frame, _TMPL_SCOPE):
                _fail_open(plugin_name, "tmpl_mono:weights_traced_non_frozen", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)
            cfg_ok, cfg_reason = _check_tmpl_config(tps_cfg)
            if not cfg_ok:
                _fail_open(plugin_name, f"tmpl_mono:{cfg_reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            l_dim, l2_dim, c_t = (int(d) for d in pair_act.shape)
            if l_dim < 1 or l_dim > _MAX_L or l2_dim != l_dim or c_t != 64:
                _fail_open(plugin_name, f"tmpl_mono:shape={tuple(pair_act.shape)}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            if not (_is_bfloat16(pair_act) or force_bf16_enabled()):
                _fail_open(plugin_name, f"tmpl_mono:dtype={pair_act.dtype}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            tmpl_fn = getattr(backend, "try_run_native_template_stack", None)
            if not callable(tmpl_fn) or not _sig_accepts(tmpl_fn, "ta_first", "has_tail"):
                _fail_open(plugin_name, "tmpl_mono:backend_no_ta_first", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)

            use_dropout_val, skip_all_dropout = _resolve_dropout_flags(use_dropout, gc)
            if not skip_all_dropout and safe_key is None and _active_rng_seq(frame) is None:
                _fail_open(plugin_name, "tmpl_mono:missing_rng_key", strict=strict)
                return orig_fn(self, *args, **kwargs)

            embed_ctx = _current_embed_ctx()
            if embed_ctx is not None and _is_tensor_like(embed_ctx.seq_mask):
                seq_mask = embed_ctx.seq_mask
            else:
                import jax.numpy as jnp  # type: ignore

                seq_mask = jnp.diag(pair_mask)

            rng_snap = _snapshot_rng_state(frame)
            created_safe_key = False
            sub_safe_key = None
            if safe_key is not None:
                sub_safe_key = _clone_safekey_if_unused(safe_key)
            elif not skip_all_dropout and _active_rng_seq(frame) is not None:
                hk, _ = _import_haiku_base()
                if hk is not None:
                    sub_safe_key = prng_compat.SafeKey(hk.next_rng_key())
                    created_safe_key = True
            orig_pair_dtype = pair_act.dtype
            pair_act_call = pair_act
            if not _is_bfloat16(pair_act) and force_bf16_enabled():
                import jax.numpy as jnp  # type: ignore

                pair_act_call = pair_act.astype(jnp.bfloat16)
            wrapped_tmpl_cfg = tps_cfg
            if _cfg_get(tps_cfg, "template_pair_stack", None) is None:
                ta_end = _cfg_get(tps_cfg, "triangle_attention_ending_node", None)
                wrapped_tmpl_cfg = types.SimpleNamespace(
                    num_channels=int(_cfg_get(ta_end, "value_dim", 64)),
                    template_pair_stack=tps_cfg,
                )
            try:
                out = tmpl_fn(
                    pair_act_call[None],
                    seq_mask,
                    pair_mask,
                    template_config=wrapped_tmpl_cfg,
                    global_config=gc,
                    safe_key=sub_safe_key,
                    use_dropout=use_dropout_val,
                    skip_all_dropout=skip_all_dropout,
                    prepacked_slab=slabs.tmpl,
                    ta_first=True,
                    has_tail=False,
                )
            except Exception as exc:
                _restore_rng_state(rng_snap)
                _fail_open(plugin_name, f"tmpl_mono:runtime:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                return orig_fn(self, *args, **kwargs)
            if out is None:
                _restore_rng_state(rng_snap)
                _fail_open(plugin_name, "tmpl_mono:backend_declined", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)
            _emit_af2_banner(plugin_name, backend, "template_stack")

            if safe_key is not None and sub_safe_key is not None and getattr(sub_safe_key, "_used", False):
                safe_key._used = True
            if not created_safe_key and safe_key is None and plugin_name != "bindcraft2":
                hk, _ = _import_haiku_base()
                if hk is not None and _active_rng_seq(frame) is not None:
                    hk.next_rng_key()
            _advance_maybe_rng_key(1)
            res_out = out[0] if int(getattr(out, "ndim", 0)) == 4 and int(out.shape[0]) == 1 else out
            if _is_tensor_like(res_out) and res_out.dtype != orig_pair_dtype:
                res_out = res_out.astype(orig_pair_dtype)
            return res_out
        finally:
            active.discard(gk)

    return _wrapped


def _wrap_layer_stack(
    orig_layer_stack: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    """Thread-local-scoped proxy over ``layer_stack.layer_stack``.

    Intercepts:
      1. ``SingleTemplateEmbedding`` pre-stack act capture (Fix #7).
      2. ``extra_msa_stack`` inside unmodified ``EmbeddingsAndEvoformer.__call__`` (Fix #2).
      3. ``evoformer_stack`` (both ``N_msa <= 8`` native and ``N_msa > 8`` Stage-1 scan, Fixes #2/#6).
    """

    @functools.wraps(orig_layer_stack)
    def _proxy_layer_stack(*ls_args: Any, **ls_kwargs: Any) -> Any:
        if _in_tmpl_capture():
            def _capture_iterate(_fn: Callable[..., Any]) -> Callable[..., Any]:
                def _capture_call(*stack_args: Any, **_stack_kwargs: Any) -> Any:
                    act, _sk, _ = _extract_stack_input_and_key(stack_args)
                    raise _CapturedTemplateActs(act)

                return _capture_call

            return _capture_iterate

        embed_ctx = _current_embed_ctx()
        if embed_ctx is None or _is_haiku_running_init():
            return orig_layer_stack(*ls_args, **ls_kwargs)
        # Do not intercept nested layer_stacks inside Stage-1 fallback or with_state=True scans.
        if ls_kwargs.get("with_state", False) or _current_stage1_meta() is not None or _in_native_evo_scope():
            return orig_layer_stack(*ls_args, **ls_kwargs)

        orig_iterate = orig_layer_stack(*ls_args, **ls_kwargs)
        num_blocks = int(ls_args[0]) if ls_args else 0

        def _intercept_iterate(fn: Callable[..., Any]) -> Callable[..., Any]:
            evo_iter_mod, masks_dict = _inspect_fn_closure_objects(fn)
            if evo_iter_mod is None:
                return orig_iterate(fn)

            is_extra = bool(getattr(evo_iter_mod, "is_extra_msa", False))
            synthesized_masks = False
            if masks_dict is None:
                # Monomer modules.py:1494 constructs extra_msa masks inline inside closure body.
                if (
                    is_extra
                    and isinstance(embed_ctx.batch, Mapping)
                    and "extra_msa_mask" in embed_ctx.batch
                    and _is_tensor_like(embed_ctx.seq_mask)
                ):
                    sm_raw = embed_ctx.seq_mask
                    masks_dict = {
                        "msa": embed_ctx.batch["extra_msa_mask"],
                        "pair": sm_raw[:, None] * sm_raw[None, :],
                    }
                    synthesized_masks = True
                else:
                    return orig_iterate(fn)

            def _intercept_call(*stack_args: Any, **stack_kwargs: Any) -> Any:
                if _has_non_inert_unknown_kwargs(stack_kwargs, frozenset()):
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                act_in, stack_safe_key, packed_tuple = _extract_stack_input_and_key(stack_args)
                single_carry = len(stack_args) == 1 and not packed_tuple
                if not isinstance(act_in, Mapping) or "msa" not in act_in or "pair" not in act_in:
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                msa_in = act_in["msa"]
                pair_in = act_in["pair"]
                eff_masks = masks_dict
                if synthesized_masks and _is_tensor_like(pair_in):
                    eff_masks = {
                        "msa": masks_dict["msa"].astype(pair_in.dtype),
                        "pair": masks_dict["pair"].astype(pair_in.dtype),
                    }
                msa_mask = eff_masks.get("msa")
                seq_mask = embed_ctx.seq_mask
                gc = embed_ctx.global_config
                evo_cfg = getattr(evo_iter_mod, "config", None) or _extract_evo_config(embed_ctx.config)
                backend = default_af2_backend()
                eff_plugin = embed_ctx.plugin_name or plugin_name
                eff_strict = embed_ctx.strict or strict
                stage = "extra" if is_extra else "evo"

                ok, reason, frame = _check_base_eligibility(
                    global_config=gc, backend=backend, stage=stage, plugin_name=eff_plugin
                )
                if not ok or frame is None:
                    if not _is_expected_coarse_skip(reason, backend):
                        _fail_open(eff_plugin, f"{stage}:{reason}", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                if not _is_tensor_like(msa_in) or not _is_tensor_like(pair_in) or not _is_tensor_like(seq_mask):
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                if not _is_tensor_like(msa_mask):
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                model_family = _infer_model_family(embed_ctx.config, gc, getattr(frame, "params", None))
                if model_family not in ("multimer", "monomer"):
                    _fail_open(eff_plugin, f"{stage}:model_family={model_family}", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                l_dim = int(pair_in.shape[0])
                p_l2 = int(pair_in.shape[1])
                c_z = int(pair_in.shape[2])
                if l_dim < 1 or l_dim > _MAX_L or p_l2 != l_dim or c_z != 128:
                    _fail_open(eff_plugin, f"{stage}:pair_shape={tuple(pair_in.shape)}", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                if not (_is_bfloat16(pair_in) or force_bf16_enabled()):
                    _fail_open(eff_plugin, f"{stage}:pair_dtype={pair_in.dtype}", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                slabs = current_trace_slabs()
                dpack = _current_prepacked_dropouts()
                use_dropout_val, skip_all_dropout = _resolve_dropout_flags(embed_ctx.is_training, gc)
                rng_snap = _snapshot_rng_state(frame)
                supports_zc = (
                    callable(getattr(backend, "supports_zero_copy_pair_step", None))
                    and backend.supports_zero_copy_pair_step()
                )

                def _run_stage1_scan(
                    scan_blocks: Any,
                    *,
                    zero_copy: bool,
                    include_pt: bool,
                    keep_pair_stack: Any = None,
                    pair_kr_val: Any = None,
                    tag: str = "evo",
                ) -> Any | None:
                    evo_iter_sig = _make_sig_binder(evo_iter_mod.__call__)
                    hk, _ = _import_haiku_base()
                    use_remat = _cfg_bool(gc, "use_remat", False) and hk is not None
                    use_kp_scan = keep_pair_stack is not None and not skip_all_dropout

                    def _stage1_body(x: Any, blk_slab: Any, kp_blk: Any) -> Any:
                        act, sk = x
                        sk_next, sk_sub = sk.split() if sk is not None else (None, None)
                        s1_meta = _TraceMeta(
                            pair_steps=None if zero_copy else scan_blocks,
                            stage1_seq_mask=seq_mask,
                            stage1_evo_cfg=evo_cfg,
                            stage1_global_cfg=gc,
                            stage1_is_training=embed_ctx.is_training,
                            stage1_safe_key=sk_sub,
                            stage1_active_blk_slab=blk_slab,
                            stage1_zero_copy=zero_copy,
                            stage1_include_pt=include_pt,
                            stage1_active_keep_pair=kp_blk,
                            stage1_pair_kr=pair_kr_val,
                        )
                        with _trace_meta_scope(s1_meta):
                            evo_out = _call_with_dropout_kw(
                                evo_iter_mod,
                                evo_iter_sig,
                                embed_ctx.is_training,
                                activations=act,
                                masks=eff_masks,
                                safe_key=sk_sub,
                            )
                        return (evo_out, sk_next), None

                    if use_kp_scan:
                        def _stage1_fn(x: Any, blk_slab: Any, kp_blk: Any) -> Any:
                            return _stage1_body(x, blk_slab, kp_blk)
                        scan_xs: tuple[Any, ...] = (scan_blocks, keep_pair_stack)
                    else:
                        def _stage1_fn(x: Any, blk_slab: Any) -> Any:
                            return _stage1_body(x, blk_slab, None)
                        scan_xs = (scan_blocks,)

                    step_fn = hk.remat(_stage1_fn) if use_remat else _stage1_fn
                    _log_once(eff_plugin, f"{tag}:{'stage15_zero_copy' if zero_copy else 'stage1_pair_only'}")
                    s1_snap = _snapshot_haiku_frame_state(frame)
                    try:
                        ws_kw = dict(ls_kwargs)
                        ws_kw["with_state"] = True
                        stage1_carry, _zs = orig_layer_stack(num_blocks, *ls_args[1:], **ws_kw)(step_fn)(
                            (act_in, stack_safe_key), *scan_xs
                        )
                        return stage1_carry
                    except _Stage1PairDeclined:
                        if not _restore_haiku_frame_state(s1_snap):
                            raise _HaikuFrameDirtyError(f"{tag}:stage1_pair_declined after mutating Haiku params")
                        _fail_open(eff_plugin, f"{tag}:stage1_pair_declined", strict=False, soft=True)
                        return None
                    except Exception as exc:
                        if not _restore_haiku_frame_state(s1_snap):
                            raise _HaikuFrameDirtyError(
                                f"{tag}:stage1_runtime mutated Haiku params before error: {exc}"
                            ) from exc
                        _fail_open(
                            eff_plugin,
                            f"{tag}:stage1_runtime:{type(exc).__name__}:{exc}",
                            strict=eff_strict,
                            exc=exc,
                        )
                        return None

                def _pt_eligible(cfg_obj: Any) -> bool:
                    pt_cfg = _cfg_get(cfg_obj, "pair_transition", None)
                    if pt_cfg is None:
                        return True
                    return (
                        int(_cfg_get(pt_cfg, "num_intermediate_factor", 4)) == 4
                        and float(_cfg_get(pt_cfg, "dropout_rate", 0.0)) == 0.0
                    )

                # ---- Extra MSA Stack ----
                if is_extra:
                    ext_cfg_ok, ext_reason = _check_extra_msa_config(
                        evo_cfg, num_extra_blocks=num_blocks, model_family=model_family
                    )
                    proven_empty = (
                        False
                        if _sample_msa_may_create_extra(embed_ctx.batch, embed_ctx.config)
                        else _safe_is_extra_mask_proven_empty(backend, embed_ctx.extra_empty_token)
                    )
                    em_shape_ok = int(msa_mask.ndim) == 2 and int(msa_mask.shape[1]) == l_dim
                    em_is_empty_static = em_shape_ok and int(msa_mask.shape[0]) == 0
                    em_is_zero_concrete = em_shape_ok and int(msa_mask.shape[0]) >= 1 and _is_concrete_all_zero(msa_mask)
                    em_ok = em_is_empty_static or em_is_zero_concrete or (em_shape_ok and proven_empty)

                    # Non-empty ExtraMsaStack (N_extra > 0): Stage-1.5 zero-copy pair+PT scan!
                    # Guard against empty_extra_msa sentinel (e.g. (1, 1, 1) with c_m=1 != 64).
                    gc_empty_extra = _cfg_bool(gc, "empty_extra_msa", False)
                    extra_cm_sentinel = int(getattr(msa_in, "ndim", 0)) >= 1 and int(msa_in.shape[-1]) == 1
                    if not em_ok:
                        if gc_empty_extra or extra_cm_sentinel:
                            _fail_open(eff_plugin, "extra:empty_extra_msa_sentinel", strict=False, soft=True)
                            return orig_iterate(fn)(*stack_args, **stack_kwargs)
                        if (
                            stage1_pair_only_enabled()
                            and supports_zc
                            and slabs is not None
                            and slabs.extra is not None
                            and 1 <= num_blocks <= _MAX_EXTRA_BLOCKS
                        ):
                            extra_blocks = backend.slice_evo_slab_blocks(slabs.extra, num_blocks)
                            if extra_blocks is not None and int(getattr(extra_blocks, "shape", (0,))[0]) == num_blocks:
                                import jax.numpy as jnp  # type: ignore

                                kp_extra = getattr(dpack, "keep_extra_pair_u8", None) if dpack is not None else None
                                pkr_extra = (
                                    dpack.pair_kr_bf16.astype(jnp.float32).reshape((1,))
                                    if (dpack is not None and getattr(dpack, "pair_kr_bf16", None) is not None)
                                    else None
                                )
                                s15_out = _run_stage1_scan(
                                    extra_blocks,
                                    zero_copy=True,
                                    include_pt=_pt_eligible(evo_cfg),
                                    keep_pair_stack=kp_extra,
                                    pair_kr_val=pkr_extra,
                                    tag="extra",
                                )
                                if s15_out is not None:
                                    _record_af2_native_dims(
                                        "extra_stage15",
                                        n_msa=0,
                                        l_dim=l_dim,
                                        n_extra=int(msa_mask.shape[-2]) if int(msa_mask.ndim) >= 2 else 0,
                                    )
                                    return s15_out
                        _fail_open(eff_plugin, "extra:mask_not_proven_empty", strict=False, soft=True)
                        return orig_iterate(fn)(*stack_args, **stack_kwargs)

                    if not ext_cfg_ok:
                        _fail_open(eff_plugin, f"extra:{ext_reason}", strict=eff_strict)
                        return orig_iterate(fn)(*stack_args, **stack_kwargs)
                    if slabs is None or slabs.extra is None:
                        _fail_open(eff_plugin, "extra:missing_slab", strict=False, soft=True)
                        return orig_iterate(fn)(*stack_args, **stack_kwargs)
                    if _tree_has_ad_tracer(slabs.extra) or _scope_params_have_ad_tracer(frame, _EXTRA_SCOPE):
                        _fail_open(eff_plugin, "extra:weights_traced_non_frozen", strict=False, soft=True)
                        return orig_iterate(fn)(*stack_args, **stack_kwargs)

                    norm_extra_mask = _normalize_empty_extra_mask(msa_mask, l_dim)
                    extra_subkey = _clone_safekey_if_unused(stack_safe_key)
                    extra_kp = getattr(dpack, "keep_extra_pair_u8", None) if dpack is not None else None
                    extra_pkr = None
                    if dpack is not None and getattr(dpack, "pair_kr_bf16", None) is not None:
                        import jax.numpy as jnp  # type: ignore

                        extra_pkr = dpack.pair_kr_bf16.astype(jnp.float32).reshape((1,))
                    orig_pair_dtype = pair_in.dtype
                    pair_call = pair_in
                    if not _is_bfloat16(pair_in) and force_bf16_enabled():
                        import jax.numpy as jnp  # type: ignore

                        pair_call = pair_in.astype(jnp.bfloat16)
                    extra_fn = getattr(backend, "try_run_native_extra_msa_stack", None)
                    if not callable(extra_fn):
                        _restore_rng_state(rng_snap)
                        _fail_open(eff_plugin, "extra:missing_coarse_adapter", strict=eff_strict)
                        return orig_iterate(fn)(*stack_args, **stack_kwargs)
                    try:
                        extra_res = _call_with_supported_kwargs(
                            extra_fn,
                            pair_call,
                            seq_mask,
                            norm_extra_mask,
                            optional_kwargs={
                                "prepacked_keep_extra_pair": extra_kp,
                                "prepacked_pair_kr": extra_pkr,
                                "model_family": model_family if model_family != "multimer" else None,
                                "weights_proven_frozen": _current_slabs_proven_frozen(),
                            },
                            evoformer_config=evo_cfg,
                            global_config=gc,
                            num_blocks=num_blocks,
                            safe_subkey=extra_subkey,
                            use_dropout=use_dropout_val,
                            skip_all_dropout=skip_all_dropout,
                            prepacked_slab=slabs.extra,
                            extra_mask_proven_empty=bool(em_is_empty_static or em_is_zero_concrete or proven_empty),
                        )
                    except Exception as exc:
                        _restore_rng_state(rng_snap)
                        _fail_open(eff_plugin, f"extra:runtime:{type(exc).__name__}:{exc}", strict=eff_strict, exc=exc)
                        return orig_iterate(fn)(*stack_args, **stack_kwargs)
                    if extra_res is None:
                        _restore_rng_state(rng_snap)
                        _fail_open(eff_plugin, "extra:backend_declined", strict=False, soft=True)
                        return orig_iterate(fn)(*stack_args, **stack_kwargs)

                    z_after_extra, carry_out = extra_res
                    _emit_af2_banner(eff_plugin, backend, "extra_msa")
                    _record_af2_native_dims(
                        "extra",
                        n_msa=0,
                        l_dim=l_dim,
                        n_extra=int(msa_mask.shape[-2]) if int(msa_mask.ndim) >= 2 else 0,
                    )
                    if _is_tensor_like(z_after_extra) and z_after_extra.dtype != orig_pair_dtype:
                        z_after_extra = z_after_extra.astype(orig_pair_dtype)
                    if stack_safe_key is not None and extra_subkey is not None and getattr(extra_subkey, "_used", False):
                        stack_safe_key._used = True
                    # Preserve non-None SafeKey for upstream `safe_key, safe_subkey = safe_key.split()`.
                    if carry_out is not None:
                        next_sk = (
                            prng_compat.wrap_like_safekey(stack_safe_key, _raw_key_from_safekey(carry_out))
                            if stack_safe_key is not None
                            else carry_out
                        )
                    elif not skip_all_dropout and extra_subkey is not None:
                        next_sk = _advance_extra_carry_safekey(stack_safe_key, extra_subkey, num_blocks)
                    else:
                        next_sk = stack_safe_key
                    if not _should_skip_rng_advance(eff_plugin, skip_all_dropout, embed_ctx.prepacked_hk_consumed):
                        _advance_maybe_rng_key(1)
                    return _repack_stack_output({"msa": msa_in, "pair": z_after_extra}, next_sk, packed_tuple, single_carry=single_carry)

                # ---- Main Evoformer Stack (post-template 1D concat!) ----
                n_msa = int(msa_in.shape[0])
                c_m = int(msa_in.shape[2])

                def _try_stage1_main() -> Any | None:
                    if not stage1_pair_only_enabled():
                        _fail_open(eff_plugin, f"evo:n_msa={n_msa}_stage1_disabled", strict=eff_strict)
                        return None
                    if num_blocks < 1 or num_blocks > _MAX_EVO_BLOCKS:
                        _fail_open(eff_plugin, f"evo:num_blocks={num_blocks}", strict=eff_strict)
                        return None

                    kp_main = getattr(dpack, "keep_main_pair_u8", None) if dpack is not None else None
                    pkr_main = None
                    if dpack is not None and getattr(dpack, "pair_kr_bf16", None) is not None:
                        import jax.numpy as jnp  # type: ignore

                        pkr_main = dpack.pair_kr_bf16.astype(jnp.float32).reshape((1,))

                    # Prefer Stage-1.5 zero-copy slice from slabs.evo (0 pack_pair_step_slabs calls!).
                    if supports_zc and slabs is not None and slabs.evo is not None:
                        zc_blocks = backend.slice_evo_slab_blocks(slabs.evo, num_blocks)
                        if zc_blocks is not None and int(getattr(zc_blocks, "shape", (0,))[0]) == num_blocks:
                            return _run_stage1_scan(
                                zc_blocks,
                                zero_copy=True,
                                include_pt=_pt_eligible(evo_cfg),
                                keep_pair_stack=kp_main,
                                pair_kr_val=pkr_main,
                                tag="evo",
                            )

                    # Legacy Stage-1 fallback when zero-copy pair-step isn't available yet.
                    pair_steps = _current_pair_steps()
                    if pair_steps is None and isinstance(getattr(frame, "params", None), Mapping) and _has_scope_prefix(frame.params, _EVO_SCOPE):
                        try:
                            if _tree_has_tracer(frame.params):
                                pair_steps = backend.pack_pair_step_slabs(frame.params, num_blocks=num_blocks)
                            else:
                                pair_steps = get_or_pack_pair_step_slabs(
                                    frame.params,
                                    config=embed_ctx.config,
                                    global_config=gc,
                                    backend=backend,
                                    strict=eff_strict,
                                    plugin_name=eff_plugin,
                                )
                        except Exception as exc:
                            _fail_open(eff_plugin, f"evo:stage1_pack:{type(exc).__name__}:{exc}", strict=eff_strict, exc=exc)
                            pair_steps = None
                    if pair_steps is None or int(getattr(pair_steps, "shape", (0,))[0]) != num_blocks:
                        _fail_open(eff_plugin, f"evo:n_msa={n_msa}_missing_pair_step_slabs", strict=False, soft=True)
                        return None

                    return _run_stage1_scan(
                        pair_steps,
                        zero_copy=False,
                        include_pt=False,
                        keep_pair_stack=kp_main,
                        pair_kr_val=pkr_main,
                        tag="evo",
                    )

                deep_t0_route = _can_route_deep_msa_t0(
                    backend, n_msa, embed_ctx.is_training, skip_all_dropout, msa_in, pair_in
                )
                # Stage 1.5 (zero-copy) / Stage 1 (legacy pair_steps) High-N_msa (N_msa > 8).
                if n_msa > _MAX_NATIVE_S and not deep_t0_route:
                    s1_res = _try_stage1_main()
                    if s1_res is not None:
                        return s1_res
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                # Full Native Main Evoformer (1 <= N_msa <= 8, or deep-MSA T0 9 <= N_msa <= 512).
                if c_m != 256:
                    if deep_t0_route:
                        s1_res = _try_stage1_main()
                        if s1_res is not None:
                            return s1_res
                    _fail_open(eff_plugin, f"evo:c_m={c_m}", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                if not (_is_bfloat16(msa_in) or force_bf16_enabled()):
                    if deep_t0_route:
                        s1_res = _try_stage1_main()
                        if s1_res is not None:
                            return s1_res
                    _fail_open(eff_plugin, f"evo:msa_dtype={msa_in.dtype}", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                if slabs is None or slabs.evo is None:
                    if deep_t0_route:
                        s1_res = _try_stage1_main()
                        if s1_res is not None:
                            return s1_res
                    _fail_open(eff_plugin, "evo:missing_slab", strict=False, soft=True)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                if _tree_has_ad_tracer(slabs.evo) or _scope_params_have_ad_tracer(frame, _EVO_SCOPE):
                    _fail_open(eff_plugin, "evo:weights_traced_non_frozen", strict=False, soft=True)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                cfg_ok, cfg_reason = _check_evo_config(evo_cfg, num_blocks=num_blocks)
                if not cfg_ok:
                    if deep_t0_route:
                        s1_res = _try_stage1_main()
                        if s1_res is not None:
                            return s1_res
                    _fail_open(eff_plugin, f"evo:{cfg_reason}", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                main_subkey = _clone_safekey_if_unused(stack_safe_key)
                main_km = getattr(dpack, "keep_main_msa_u8", None) if dpack is not None else None
                main_kp = getattr(dpack, "keep_main_pair_u8", None) if dpack is not None else None
                main_mkr = None
                main_pkr = None
                if dpack is not None:
                    import jax.numpy as jnp  # type: ignore

                    if getattr(dpack, "main_msa_kr_bf16", None) is not None:
                        main_mkr = dpack.main_msa_kr_bf16.astype(jnp.float32).reshape((1,))
                    if getattr(dpack, "pair_kr_bf16", None) is not None:
                        main_pkr = dpack.pair_kr_bf16.astype(jnp.float32).reshape((1,))
                orig_msa_dtype = msa_in.dtype
                orig_pair_dtype = pair_in.dtype
                msa_call = msa_in
                pair_call = pair_in
                if force_bf16_enabled() and (not _is_bfloat16(msa_in) or not _is_bfloat16(pair_in)):
                    import jax.numpy as jnp  # type: ignore

                    if not _is_bfloat16(msa_in):
                        msa_call = msa_in.astype(jnp.bfloat16)
                    if not _is_bfloat16(pair_in):
                        pair_call = pair_in.astype(jnp.bfloat16)
                evo_fn = getattr(backend, "try_run_native_evoformer_stack", None)
                if not callable(evo_fn):
                    _restore_rng_state(rng_snap)
                    _fail_open(eff_plugin, "evo:missing_coarse_adapter", strict=eff_strict)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                try:
                    if deep_t0_route:
                        params_obj = (
                            frame.params
                            if frame is not None and isinstance(getattr(frame, "params", None), Mapping)
                            else None
                        )

                        def _deep_primal(m_: Any, z_: Any, sm_: Any, mm_: Any, slab_: Any) -> tuple[Any, Any]:
                            with _trace_meta_scope(_TraceMeta(inside_native_evo=True)):
                                res = _call_with_supported_kwargs(
                                    evo_fn,
                                    m_,
                                    z_,
                                    sm_,
                                    mm_,
                                    optional_kwargs={
                                        "prepacked_keep_msa": main_km,
                                        "prepacked_keep_pair": main_kp,
                                        "prepacked_msa_kr": main_mkr,
                                        "prepacked_pair_kr": main_pkr,
                                        "model_family": model_family if model_family != "multimer" else None,
                                        "allow_deep_msa_t0": True,
                                        "weights_proven_frozen": _current_slabs_proven_frozen(),
                                    },
                                    evoformer_config=evo_cfg,
                                    global_config=gc,
                                    num_blocks=num_blocks,
                                    safe_subkey=main_subkey,
                                    use_dropout=use_dropout_val,
                                    skip_all_dropout=skip_all_dropout,
                                    prepacked_slab=slab_,
                                )
                            if res is None:
                                raise _DeepT0Declined()
                            mo, zo = res
                            if _is_tensor_like(mo) and mo.dtype != orig_msa_dtype:
                                mo = mo.astype(orig_msa_dtype)
                            if _is_tensor_like(zo) and zo.dtype != orig_pair_dtype:
                                zo = zo.astype(orig_pair_dtype)
                            return mo, zo

                        def _deep_fallback(m_in: Any, z_in: Any, sm_in: Any, mm_in: Any) -> tuple[Any, Any]:
                            del sm_in, mm_in
                            m_fb = m_in.astype(orig_msa_dtype) if _is_tensor_like(m_in) and m_in.dtype != orig_msa_dtype else m_in
                            z_fb = z_in.astype(orig_pair_dtype) if _is_tensor_like(z_in) and z_in.dtype != orig_pair_dtype else z_in
                            fb_args = _replace_stack_acts(stack_args, m_fb, z_fb, packed_tuple)
                            fb_out = orig_iterate(fn)(*fb_args, **stack_kwargs)
                            return _extract_stack_msa_pair(fb_out)

                        evo_res = _call_deep_t0_with_custom_vjp(
                            msa_call=msa_call,
                            pair_call=pair_call,
                            seq_mask=seq_mask,
                            msa_mask=msa_mask,
                            evo_slab=slabs.evo,
                            params_obj=params_obj,
                            frame=frame,
                            primal_fn=_deep_primal,
                            fallback_fn=_deep_fallback,
                        )
                    else:
                        with _trace_meta_scope(_TraceMeta(inside_native_evo=True)):
                            evo_res = _call_with_supported_kwargs(
                                evo_fn,
                                msa_call,
                                pair_call,
                                seq_mask,
                                msa_mask,
                                optional_kwargs={
                                    "prepacked_keep_msa": main_km,
                                    "prepacked_keep_pair": main_kp,
                                    "prepacked_msa_kr": main_mkr,
                                    "prepacked_pair_kr": main_pkr,
                                    "model_family": model_family if model_family != "multimer" else None,
                                    "allow_deep_msa_t0": None,
                                    "weights_proven_frozen": _current_slabs_proven_frozen(),
                                },
                                evoformer_config=evo_cfg,
                                global_config=gc,
                                num_blocks=num_blocks,
                                safe_subkey=main_subkey,
                                use_dropout=use_dropout_val,
                                skip_all_dropout=skip_all_dropout,
                                prepacked_slab=slabs.evo,
                            )
                except _DeepT0Declined:
                    evo_res = None
                except Exception as exc:
                    _restore_rng_state(rng_snap)
                    if deep_t0_route:
                        s1_res = _try_stage1_main()
                        if s1_res is not None:
                            return s1_res
                    _fail_open(eff_plugin, f"evo:runtime:{type(exc).__name__}:{exc}", strict=eff_strict, exc=exc)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)
                if evo_res is None:
                    _restore_rng_state(rng_snap)
                    if deep_t0_route:
                        s1_res = _try_stage1_main()
                        if s1_res is not None:
                            return s1_res
                    _fail_open(eff_plugin, "evo:main_backend_declined", strict=False, soft=True)
                    return orig_iterate(fn)(*stack_args, **stack_kwargs)

                m_out, z_out = evo_res
                _emit_af2_banner(eff_plugin, backend, "evo_trunk")
                _ext_raw = embed_ctx.batch.get("extra_msa_mask") if isinstance(embed_ctx.batch, Mapping) else None
                _ext_rows = (
                    int(_ext_raw.shape[-2])
                    if (_is_tensor_like(_ext_raw) and int(getattr(_ext_raw, "ndim", 0)) >= 2)
                    else 0
                )
                _record_af2_native_dims(
                    "evo",
                    n_msa=int(msa_in.shape[0]),
                    l_dim=l_dim,
                    n_extra=_ext_rows,
                )
                if _is_tensor_like(m_out) and m_out.dtype != orig_msa_dtype:
                    m_out = m_out.astype(orig_msa_dtype)
                if _is_tensor_like(z_out) and z_out.dtype != orig_pair_dtype:
                    z_out = z_out.astype(orig_pair_dtype)
                if stack_safe_key is not None and main_subkey is not None and getattr(main_subkey, "_used", False):
                    stack_safe_key._used = True
                if not _should_skip_rng_advance(eff_plugin, skip_all_dropout, embed_ctx.prepacked_hk_consumed):
                    _advance_maybe_rng_key(1)
                return _repack_stack_output({"msa": m_out, "pair": z_out}, stack_safe_key, packed_tuple, single_carry=single_carry)

            return _intercept_call

        return _intercept_iterate

    return _proxy_layer_stack


def _wrap_embeddings_and_evoformer_call(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_haiku_running_init():
            return orig_fn(self, *args, **kwargs)
        active = _reentrancy_set()
        gk = guard_key if guard_key is not None else id(_wrapped)
        if gk in active:
            return orig_fn(self, *args, **kwargs)
        active.add(gk)
        try:
            full_args = (self, *args)
            batch = _get_bound_arg(sig, full_args, kwargs, "batch", None)

            # ---- Real upstream EmbeddingsAndEvoformer(self, batch, is_training=..., safe_key=None) ----
            if isinstance(batch, Mapping):
                gc = getattr(self, "global_config", None)
                cfg = getattr(self, "config", None)
                if "use_dropout" in batch:
                    is_training = batch["use_dropout"]
                else:
                    is_training = _get_bound_arg(sig, full_args, kwargs, "is_training", False)
                extra_empty = _current_extra_empty_token()
                if _sample_msa_may_create_extra(batch, cfg):
                    extra_empty = False
                elif extra_empty is None and LEGACY_EXTRA_EMPTY_BATCH_KEY in batch:
                    extra_empty = batch.get(LEGACY_EXTRA_EMPTY_BATCH_KEY)
                frame = get_current_haiku_frame()
                prepacked_hk_consumed = bool(_get_bound_arg(sig, full_args, kwargs, "prepacked_hk_consumed", False))
                embed_ctx = _EmbedCallCtx(
                    plugin_name=plugin_name,
                    strict=strict,
                    evo_module=self,
                    batch=batch,
                    config=cfg,
                    global_config=gc,
                    seq_mask=batch.get("seq_mask"),
                    is_training=is_training,
                    extra_empty_token=extra_empty,
                    frame=frame,
                    module_obj=sys.modules.get(self.__class__.__module__),
                    prepacked_hk_consumed=prepacked_hk_consumed,
                )
                with _trace_meta_scope(_TraceMeta(embed_ctx=embed_ctx)):
                    return orig_fn(self, *args, **kwargs)

            # ---- Legacy direct tensor path (synthetic harness tests) ----
            msa_act = _get_bound_arg(sig, full_args, kwargs, "msa_act", None)
            pair_act = _get_bound_arg(sig, full_args, kwargs, "pair_act", None)
            seq_mask = _get_bound_arg(sig, full_args, kwargs, "seq_mask", None)
            msa_mask = _get_bound_arg(sig, full_args, kwargs, "msa_mask", None)
            extra_msa_mask = _get_bound_arg(sig, full_args, kwargs, "extra_msa_mask", None)
            is_training = _get_bound_arg(sig, full_args, kwargs, "is_training", False)
            safe_key = _get_bound_arg(sig, full_args, kwargs, "safe_key", None)

            if not _is_tensor_like(msa_act) or int(msa_act.ndim) != 3:
                return orig_fn(self, *args, **kwargs)
            if not _is_tensor_like(pair_act) or int(pair_act.ndim) != 3:
                return orig_fn(self, *args, **kwargs)
            if not _is_tensor_like(seq_mask) or not _is_tensor_like(msa_mask):
                return orig_fn(self, *args, **kwargs)

            gc = getattr(self, "global_config", None)
            cfg = getattr(self, "config", None)
            evo_cfg = _extract_evo_config(cfg)
            num_blocks = _extract_num_evo_blocks(cfg, default=48)
            num_extra_blocks = _extract_num_extra_blocks(cfg, default=4)
            backend = default_af2_backend()

            # Pure eligibility check BEFORE any RNG mutation!
            ok, reason, frame = _check_base_eligibility(
                global_config=gc, backend=backend, stage="evo", plugin_name=plugin_name
            )
            if not ok:
                if not _is_expected_coarse_skip(reason, backend):
                    _fail_open(plugin_name, f"evo:{reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            n_msa, l_dim, c_m = (int(d) for d in msa_act.shape)
            p_l1, p_l2, c_z = (int(d) for d in pair_act.shape)
            if l_dim < 1 or l_dim > _MAX_L or p_l1 != l_dim or p_l2 != l_dim or c_z != 128:
                _fail_open(plugin_name, f"evo:shape_msa={tuple(msa_act.shape)}_pair={tuple(pair_act.shape)}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            if num_blocks < 1 or num_blocks > _MAX_EVO_BLOCKS:
                _fail_open(plugin_name, f"evo:num_blocks={num_blocks}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            if not (_is_bfloat16(pair_act) or force_bf16_enabled()):
                _fail_open(plugin_name, f"evo:pair_dtype={pair_act.dtype}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            slabs = current_trace_slabs()
            pair_steps = _current_pair_steps()
            model_family = _infer_model_family(cfg, gc, getattr(frame, "params", None))
            use_dropout_val, skip_all_dropout = _resolve_dropout_flags(is_training, gc)

            deep_t0_route = _can_route_deep_msa_t0(
                backend, n_msa, is_training, skip_all_dropout, msa_act, pair_act
            )
            # ---- Stage 1 High-N_msa ColabFold Seam (N_msa > 8) ----
            if n_msa > _MAX_NATIVE_S and not deep_t0_route:
                if not stage1_pair_only_enabled():
                    _fail_open(plugin_name, f"evo:n_msa={n_msa}_stage1_disabled", strict=strict)
                    return orig_fn(self, *args, **kwargs)
                if pair_steps is None:
                    _fail_open(plugin_name, f"evo:n_msa={n_msa}_missing_pair_step_slabs", strict=False, soft=True)
                    return orig_fn(self, *args, **kwargs)

                # Explicit JAX scan path when caller exposes a per-block MSA+PairTransition hook.
                msa_pt_fn = getattr(self, "_msa_and_pair_transition_step", None)
                if callable(msa_pt_fn):
                    import jax  # type: ignore
                    import jax.numpy as jnp  # type: ignore

                    def _scan_body(carry, idx):
                        m_cur, z_cur = carry
                        m_next, z_mid = msa_pt_fn(m_cur, z_cur, seq_mask, msa_mask, idx, is_training)
                        pair_fn = getattr(backend, "try_run_native_pair_stack", None)
                        if not callable(pair_fn):
                            raise _Stage1PairDeclined("missing_coarse_adapter")
                        z_native = pair_fn(
                            z_mid,
                            seq_mask,
                            evoformer_config=evo_cfg,
                            global_config=gc,
                            block_idx=idx,
                            pair_step_slabs=pair_steps,
                            safe_subkey=None,
                            use_dropout=use_dropout_val,
                            skip_all_dropout=skip_all_dropout,
                        )
                        if z_native is None:
                            raise _Stage1PairDeclined("pair_stack_returned_none")
                        return (m_next, z_native), None

                    try:
                        (m_out, z_out), _ = jax.lax.scan(
                            _scan_body,
                            (msa_act, pair_act),
                            jnp.arange(num_blocks, dtype=jnp.int32),
                        )
                        return (m_out, z_out)
                    except _Stage1PairDeclined:
                        _fail_open(plugin_name, "evo:stage1_pair_declined", strict=False, soft=True)
                    except Exception as exc:
                        _fail_open(
                            plugin_name,
                            f"evo:stage1_runtime:{type(exc).__name__}:{exc}",
                            strict=strict,
                            exc=exc,
                        )
                    return orig_fn(self, *args, **kwargs)

                # Transparent delegation path: run upstream JAX MSA/PT while patched
                # EvoformerIteration intercepts TriMul/TriAttn via Stage-1 pair_steps.
                s1_meta = _TraceMeta(
                    pair_steps=pair_steps,
                    stage1_seq_mask=seq_mask,
                    stage1_evo_cfg=evo_cfg,
                    stage1_global_cfg=gc,
                    stage1_is_training=is_training,
                    stage1_safe_key=safe_key,
                    stage1_block_cursor=[0],
                )
                _log_once(plugin_name, f"evo:stage1_pair_only_n_msa={n_msa}")
                with _trace_meta_scope(s1_meta):
                    return orig_fn(self, *args, **kwargs)

            # ---- Full Native Evoformer Path (1 <= N_msa <= 8, multimer or monomer) ----
            if model_family not in ("multimer", "monomer"):
                _fail_open(plugin_name, f"evo:model_family={model_family}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            if c_m != 256:
                _fail_open(plugin_name, f"evo:c_m={c_m}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            if not (_is_bfloat16(msa_act) or force_bf16_enabled()):
                _fail_open(plugin_name, f"evo:msa_dtype={msa_act.dtype}", strict=strict)
                return orig_fn(self, *args, **kwargs)
            if slabs is None or slabs.evo is None:
                _fail_open(plugin_name, "evo:missing_slab", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)
            if _tree_has_ad_tracer(slabs.evo) or _scope_params_have_ad_tracer(frame, _EVO_SCOPE):
                _fail_open(plugin_name, "evo:weights_traced_non_frozen", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)

            cfg_ok, cfg_reason = _check_evo_config(evo_cfg, num_blocks=num_blocks)
            if not cfg_ok:
                _fail_open(plugin_name, f"evo:{cfg_reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            # Snapshot Haiku RNG & SafeKey state for atomic rollback on backend decline.
            rng_snap = _snapshot_rng_state(frame)
            cur_pair = pair_act
            cur_safe_key = safe_key
            ran_extra = False
            extra_token = _current_extra_empty_token()
            proven_empty = _safe_is_extra_mask_proven_empty(backend, extra_token)

            try:
                if extra_msa_mask is not None:
                    em_shape_ok = (
                        _is_tensor_like(extra_msa_mask)
                        and int(extra_msa_mask.ndim) == 2
                        and int(extra_msa_mask.shape[1]) == l_dim
                    )
                    em_empty_static = em_shape_ok and int(extra_msa_mask.shape[0]) == 0
                    em_zero_concrete = em_shape_ok and int(extra_msa_mask.shape[0]) >= 1 and _is_concrete_all_zero(extra_msa_mask)
                    em_ok = em_empty_static or em_zero_concrete or (em_shape_ok and proven_empty)
                    ext_cfg_ok, _ = _check_extra_msa_config(
                        evo_cfg, num_extra_blocks=num_extra_blocks, model_family=model_family
                    )
                    extra_fn = getattr(backend, "try_run_native_extra_msa_stack", None)
                    if not (em_ok and ext_cfg_ok and slabs.extra is not None and callable(extra_fn)):
                        _fail_open(plugin_name, "evo:extra_msa_ineligible", strict=strict)
                        return orig_fn(self, *args, **kwargs)
                    if _tree_has_ad_tracer(slabs.extra) or _scope_params_have_ad_tracer(frame, _EXTRA_SCOPE):
                        _fail_open(plugin_name, "extra:weights_traced_non_frozen", strict=False, soft=True)
                        return orig_fn(self, *args, **kwargs)

                    norm_extra_mask = _normalize_empty_extra_mask(extra_msa_mask, l_dim)
                    extra_subkey = _clone_safekey_if_unused(cur_safe_key)
                    extra_res = _call_with_supported_kwargs(
                        extra_fn,
                        cur_pair,
                        seq_mask,
                        norm_extra_mask,
                        optional_kwargs={
                            "model_family": model_family if model_family != "multimer" else None,
                            "weights_proven_frozen": _current_slabs_proven_frozen(),
                        },
                        evoformer_config=evo_cfg,
                        global_config=gc,
                        num_blocks=num_extra_blocks,
                        safe_subkey=extra_subkey,
                        use_dropout=use_dropout_val,
                        skip_all_dropout=skip_all_dropout,
                        prepacked_slab=slabs.extra,
                        extra_mask_proven_empty=bool(em_empty_static or em_zero_concrete or proven_empty),
                    )
                    if extra_res is None:
                        _restore_rng_state(rng_snap)
                        _fail_open(plugin_name, "evo:extra_backend_declined", strict=False, soft=True)
                        return orig_fn(self, *args, **kwargs)
                    z_after_extra, carry_out = extra_res
                    _emit_af2_banner(plugin_name, backend, "extra_msa")
                    _record_af2_native_dims(
                        "extra",
                        n_msa=0,
                        l_dim=l_dim,
                        n_extra=int(msa_mask.shape[-2]) if int(msa_mask.ndim) >= 2 else 0,
                    )
                    cur_pair = z_after_extra
                    if carry_out is not None and cur_safe_key is not None:
                        cur_safe_key = prng_compat.wrap_like_safekey(
                            cur_safe_key, _raw_key_from_safekey(carry_out)
                        )
                    elif not skip_all_dropout and extra_subkey is not None and cur_safe_key is not None:
                        cur_safe_key = _advance_extra_carry_safekey(cur_safe_key, extra_subkey, num_extra_blocks)
                    elif cur_safe_key is not None and extra_subkey is not None and getattr(extra_subkey, "_used", False):
                        cur_safe_key = prng_compat.wrap_like_safekey(
                            cur_safe_key, _raw_key_from_safekey(cur_safe_key)
                        )
                    ran_extra = True

                evo_fn = getattr(backend, "try_run_native_evoformer_stack", None)
                if not callable(evo_fn):
                    _restore_rng_state(rng_snap)
                    _fail_open(plugin_name, "evo:missing_coarse_adapter", strict=strict)
                    return orig_fn(self, *args, **kwargs)
                main_subkey = _clone_safekey_if_unused(cur_safe_key)
                if deep_t0_route:
                    params_obj = (
                        frame.params
                        if frame is not None and isinstance(getattr(frame, "params", None), Mapping)
                        else None
                    )
                    orig_m_dtype = msa_act.dtype
                    orig_p_dtype = cur_pair.dtype

                    def _emb_deep_primal(m_: Any, z_: Any, sm_: Any, mm_: Any, slab_: Any) -> tuple[Any, Any]:
                        with _trace_meta_scope(_TraceMeta(inside_native_evo=True)):
                            res = _call_with_supported_kwargs(
                                evo_fn,
                                m_,
                                z_,
                                sm_,
                                mm_,
                                optional_kwargs={"allow_deep_msa_t0": True},
                                evoformer_config=evo_cfg,
                                global_config=gc,
                                num_blocks=num_blocks,
                                safe_subkey=main_subkey,
                                use_dropout=use_dropout_val,
                                skip_all_dropout=skip_all_dropout,
                                prepacked_slab=slab_,
                            )
                        if res is None:
                            raise _DeepT0Declined()
                        mo, zo = res
                        if _is_tensor_like(mo) and mo.dtype != orig_m_dtype:
                            mo = mo.astype(orig_m_dtype)
                        if _is_tensor_like(zo) and zo.dtype != orig_p_dtype:
                            zo = zo.astype(orig_p_dtype)
                        return mo, zo

                    def _emb_deep_fallback(m_in: Any, z_in: Any, sm_in: Any, mm_in: Any) -> tuple[Any, Any]:
                        fb_kw = dict(kwargs)
                        fb_args = list(args)
                        if "msa_act" in fb_kw:
                            fb_kw["msa_act"] = m_in
                        elif len(fb_args) >= 1:
                            fb_args[0] = m_in
                        if "pair_act" in fb_kw:
                            fb_kw["pair_act"] = z_in
                        elif len(fb_args) >= 2:
                            fb_args[1] = z_in
                        if "seq_mask" in fb_kw:
                            fb_kw["seq_mask"] = sm_in
                        elif len(fb_args) >= 3:
                            fb_args[2] = sm_in
                        if "msa_mask" in fb_kw:
                            fb_kw["msa_mask"] = mm_in
                        elif len(fb_args) >= 4:
                            fb_args[3] = mm_in
                        return orig_fn(self, *fb_args, **fb_kw)

                    try:
                        evo_res = _call_deep_t0_with_custom_vjp(
                            msa_call=msa_act,
                            pair_call=cur_pair,
                            seq_mask=seq_mask,
                            msa_mask=msa_mask,
                            evo_slab=slabs.evo,
                            params_obj=params_obj,
                            frame=frame,
                            primal_fn=_emb_deep_primal,
                            fallback_fn=_emb_deep_fallback,
                        )
                    except _DeepT0Declined:
                        evo_res = None
                else:
                    with _trace_meta_scope(_TraceMeta(inside_native_evo=True)):
                        evo_res = _call_with_supported_kwargs(
                            evo_fn,
                            msa_act,
                            cur_pair,
                            seq_mask,
                            msa_mask,
                            optional_kwargs={
                                "allow_deep_msa_t0": None,
                                "weights_proven_frozen": _current_slabs_proven_frozen(),
                            },
                            evoformer_config=evo_cfg,
                            global_config=gc,
                            num_blocks=num_blocks,
                            safe_subkey=main_subkey,
                            use_dropout=use_dropout_val,
                            skip_all_dropout=skip_all_dropout,
                            prepacked_slab=slabs.evo,
                        )
                if evo_res is None:
                    _restore_rng_state(rng_snap)
                    if deep_t0_route and stage1_pair_only_enabled() and pair_steps is not None:
                        s1_meta = _TraceMeta(
                            pair_steps=pair_steps,
                            stage1_seq_mask=seq_mask,
                            stage1_evo_cfg=evo_cfg,
                            stage1_global_cfg=gc,
                            stage1_is_training=is_training,
                            stage1_safe_key=safe_key,
                            stage1_block_cursor=[0],
                        )
                        _log_once(plugin_name, f"evo:stage1_pair_only_n_msa={n_msa}")
                        with _trace_meta_scope(s1_meta):
                            return orig_fn(self, *args, **kwargs)
                    _fail_open(plugin_name, "evo:main_backend_declined", strict=False, soft=True)
                    return orig_fn(self, *args, **kwargs)

                # Commit exact Haiku RNG advancement ONLY after native execution succeeds.
                _emit_af2_banner(plugin_name, backend, "evo_trunk")
                if ran_extra:
                    _advance_maybe_rng_key(1)
                _advance_maybe_rng_key(1)
                if safe_key is not None and cur_safe_key is not None and (
                    ran_extra or (main_subkey is not None and getattr(main_subkey, "_used", False))
                ):
                    safe_key._used = True
                return evo_res
            except Exception as exc:
                _restore_rng_state(rng_snap)
                _fail_open(plugin_name, f"evo:runtime:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                return orig_fn(self, *args, **kwargs)
        finally:
            active.discard(gk)

    return _wrapped


class _Stage1PairDeclined(Exception):
    """Internal control-flow signal when Stage 1 native pair call returns None."""


def _wrap_evoformer_iteration_call(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _in_native_evo_scope() or _is_haiku_running_init():
            return orig_fn(self, *args, **kwargs)
        s1_meta = _current_stage1_meta()
        if s1_meta is None:
            return orig_fn(self, *args, **kwargs)
        active = _reentrancy_set()
        gk = guard_key if guard_key is not None else id(_wrapped)
        if gk in active:
            return orig_fn(self, *args, **kwargs)
        active.add(gk)
        try:
            full_args = (self, *args)
            activations = _get_bound_arg(sig, full_args, kwargs, "activations", None)
            if not isinstance(activations, Mapping):
                return orig_fn(self, *args, **kwargs)

            # Synthetic test hook path.
            pair_hook = getattr(self, "_msa_and_pair_transition", None)
            if callable(pair_hook) and s1_meta.stage1_block_cursor is not None:
                idx = s1_meta.stage1_block_cursor[0]
                s1_meta.stage1_block_cursor[0] = idx + 1
                m_next, z_mid = pair_hook(*args, **kwargs)
                z_native = _stage1_public_step(
                    z_mid,
                    s1_meta.stage1_seq_mask,
                    block_idx=idx,
                    evoformer_config=s1_meta.stage1_evo_cfg,
                    global_config=s1_meta.stage1_global_cfg,
                    is_training=s1_meta.stage1_is_training,
                    safe_key=s1_meta.stage1_safe_key,
                )
                if z_native is None:
                    _fail_open(plugin_name, "evo_iter:stage1_pair_declined", strict=strict)
                    return orig_fn(self, *args, **kwargs)
                return {"msa": m_next, "pair": z_native}

            # Real upstream Stage-1 / Stage-1.5 jax.lax.scan path with per-block slab slice.
            blk_slab = s1_meta.stage1_active_blk_slab
            if blk_slab is None:
                return orig_fn(self, *args, **kwargs)
            is_extra = bool(getattr(self, "is_extra_msa", False))
            masks = _get_bound_arg(sig, full_args, kwargs, "masks", None)
            if not isinstance(masks, Mapping) or "msa" not in masks or "pair" not in masks:
                return orig_fn(self, *args, **kwargs)
            mod = sys.modules.get(self.__class__.__module__)
            if mod is None:
                return orig_fn(self, *args, **kwargs)
            dw_fn = getattr(mod, "dropout_wrapper", None)
            opm_cls = getattr(mod, "OuterProductMean", None)
            row_cls = getattr(mod, "MSARowAttentionWithPairBias", None)
            col_cls = getattr(mod, "MSAColumnGlobalAttention" if is_extra else "MSAColumnAttention", None)
            col_name = "msa_column_global_attention" if is_extra else "msa_column_attention"
            trans_cls = getattr(mod, "Transition", None)
            if not all((dw_fn, opm_cls, row_cls, col_cls, trans_cls)):
                return orig_fn(self, *args, **kwargs)

            c = self.config
            gc = self.global_config
            msa_act, pair_act = activations["msa"], activations["pair"]
            msa_mask, pair_mask = masks["msa"], masks["pair"]
            use_dropout = _get_bound_arg(sig, full_args, kwargs, "use_dropout", None)
            if use_dropout is None:
                use_dropout = _get_bound_arg(sig, full_args, kwargs, "is_training", s1_meta.stage1_is_training)
            use_dropout_val, skip_all_dropout = _resolve_dropout_flags(use_dropout, gc)
            safe_key = _get_bound_arg(sig, full_args, kwargs, "safe_key", None)
            if safe_key is None:
                hk, _ = _import_haiku_base()
                prng_mod = getattr(mod, "prng", None)
                sk_cls = getattr(prng_mod, "SafeKey", prng_compat.SafeKey) if prng_mod is not None else prng_compat.SafeKey
                safe_key = sk_cls(hk.next_rng_key()) if hk is not None else _make_dummy_safe_key(mod, None)

            safe_key, *sub_keys = safe_key.split(10)
            sk_iter = iter(sub_keys)
            dw_sig = _make_sig_binder(dw_fn)

            outer_module = opm_cls(
                config=c.outer_product_mean,
                global_config=gc,
                num_output_channel=int(pair_act.shape[-1]),
                name="outer_product_mean",
            )
            if bool(c.outer_product_mean.first):
                pair_act = _call_dropout_wrapper(
                    dw_fn, dw_sig, outer_module, msa_act, msa_mask,
                    safe_key=next(sk_iter), global_config=gc, use_dropout=use_dropout_val,
                    output_act=pair_act,
                )
            msa_act = _call_dropout_wrapper(
                dw_fn, dw_sig,
                row_cls(c.msa_row_attention_with_pair_bias, gc, name="msa_row_attention_with_pair_bias"),
                msa_act, msa_mask,
                safe_key=next(sk_iter), global_config=gc, use_dropout=use_dropout_val,
                pair_act=pair_act,
            )
            msa_act = _call_dropout_wrapper(
                dw_fn, dw_sig,
                col_cls(c.msa_column_attention, gc, name=col_name),
                msa_act, msa_mask,
                safe_key=next(sk_iter), global_config=gc, use_dropout=use_dropout_val,
            )
            msa_act = _call_dropout_wrapper(
                dw_fn, dw_sig,
                trans_cls(c.msa_transition, gc, name="msa_transition"),
                msa_act, msa_mask,
                safe_key=next(sk_iter), global_config=gc, use_dropout=use_dropout_val,
            )
            if not bool(c.outer_product_mean.first):
                pair_act = _call_dropout_wrapper(
                    dw_fn, dw_sig, outer_module, msa_act, msa_mask,
                    safe_key=next(sk_iter), global_config=gc, use_dropout=use_dropout_val,
                    output_act=pair_act,
                )

            # Capture ALL 4 exact triangle SafeKeys (tm_out, tm_in, ta_start, ta_end)!
            pair_sub_keys = (next(sk_iter), next(sk_iter), next(sk_iter), next(sk_iter))
            pt_safe_key = next(sk_iter)
            # Always enter custom_vjp outside explicitly stopped recycles so JIT-before-grad stays differentiable.
            require_grad = not _in_stopped_recycle()
            orig_pair_dtype = pair_act.dtype
            kp_blk = s1_meta.stage1_active_keep_pair
            kr_blk = s1_meta.stage1_pair_kr

            if s1_meta.stage1_zero_copy:
                backend = default_af2_backend()
                z_native = backend.run_pair_step_from_evo_slab(
                    pair_act,
                    s1_meta.stage1_seq_mask,
                    blk_slab,
                    evoformer_config=c,
                    global_config=gc,
                    include_pair_trans=bool(s1_meta.stage1_include_pt),
                    pair_sub_keys=None if (skip_all_dropout or kp_blk is not None) else pair_sub_keys,
                    use_dropout=use_dropout_val,
                    skip_all_dropout=skip_all_dropout,
                    require_grad=require_grad,
                    keep_pair_u8=kp_blk,
                    pair_kr_f32=kr_blk,
                )
                if z_native is None:
                    raise _Stage1PairDeclined("stage15_native_pair_returned_none")
                if _is_tensor_like(z_native) and z_native.dtype != orig_pair_dtype:
                    z_native = z_native.astype(orig_pair_dtype)
                if bool(s1_meta.stage1_include_pt):
                    return {"msa": msa_act, "pair": z_native}
            else:
                z_native = _stage1_public_step(
                    pair_act,
                    s1_meta.stage1_seq_mask,
                    block_idx=None,
                    pair_step_slab=blk_slab,
                    evoformer_config=c,
                    global_config=gc,
                    is_training=use_dropout_val,
                    safe_key=None,
                    pair_sub_keys=None if (skip_all_dropout or kp_blk is not None) else pair_sub_keys,
                    keep_pair_u8=kp_blk,
                    pair_kr_f32=kr_blk,
                    require_grad=require_grad,
                )
                if z_native is None:
                    raise _Stage1PairDeclined("stage1_native_pair_returned_none")
                if _is_tensor_like(z_native) and z_native.dtype != orig_pair_dtype:
                    z_native = z_native.astype(orig_pair_dtype)

            pair_act = _call_dropout_wrapper(
                dw_fn, dw_sig,
                trans_cls(c.pair_transition, gc, name="pair_transition"),
                z_native, pair_mask,
                safe_key=pt_safe_key, global_config=gc, use_dropout=use_dropout_val,
            )
            return {"msa": msa_act, "pair": pair_act}
        finally:
            active.discard(gk)

    return _wrapped


def _wrap_structure_module_call(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_haiku_running_init():
            return orig_fn(self, *args, **kwargs)
        active = _reentrancy_set()
        gk = guard_key if guard_key is not None else id(_wrapped)
        if gk in active:
            return orig_fn(self, *args, **kwargs)
        active.add(gk)
        try:
            if _has_non_inert_unknown_kwargs(
                kwargs,
                frozenset({
                    "representations",
                    "batch",
                    "compute_loss",
                    "safe_key",
                    "init_rigid_in",
                    "prepacked_keep_sm",
                    "prepacked_sm_kr",
                    "is_training",
                    "use_dropout",
                }),
            ):
                return orig_fn(self, *args, **kwargs)
            full_args = (self, *args)
            representations = _get_bound_arg(sig, full_args, kwargs, "representations", None)
            batch = _get_bound_arg(sig, full_args, kwargs, "batch", None)
            inst_compute_loss = getattr(self, "compute_loss", False)
            call_compute_loss = _get_bound_arg(sig, full_args, kwargs, "compute_loss", False)
            if _is_jax_tracer(inst_compute_loss) or _is_jax_tracer(call_compute_loss):
                return orig_fn(self, *args, **kwargs)
            compute_loss = bool(inst_compute_loss) or bool(call_compute_loss)
            if compute_loss:
                return orig_fn(self, *args, **kwargs)
            safe_key = _get_bound_arg(sig, full_args, kwargs, "safe_key", None)
            init_rigid_in = _get_bound_arg(sig, full_args, kwargs, "init_rigid_in", None)
            prepacked_keep_sm = _get_bound_arg(sig, full_args, kwargs, "prepacked_keep_sm", None)
            prepacked_sm_kr = _get_bound_arg(sig, full_args, kwargs, "prepacked_sm_kr", None)
            if prepacked_keep_sm is None:
                dpack = _current_prepacked_dropouts()
                if dpack is not None and getattr(dpack, "keep_sm_u8", None) is not None:
                    prepacked_keep_sm = dpack.keep_sm_u8
                    if prepacked_sm_kr is None and getattr(dpack, "sm_kr_bf16", None) is not None:
                        import jax.numpy as jnp  # type: ignore

                        prepacked_sm_kr = dpack.sm_kr_bf16.astype(jnp.float32).reshape((1,))

            if not isinstance(representations, Mapping) or not isinstance(batch, Mapping):
                return orig_fn(self, *args, **kwargs)
            # Read active dropout from batch["use_dropout"] when present (ColabDesign / BindCraft2).
            if "use_dropout" in batch:
                is_training = batch["use_dropout"]
            else:
                is_training = _get_bound_arg(sig, full_args, kwargs, "is_training", False)

            single_in = representations.get("single")
            pair_in = representations.get("pair")
            aatype = batch.get("aatype")
            seq_mask = batch.get("seq_mask")
            if init_rigid_in is None and "initial_atom_pos" in batch:
                init_rigid_in = batch.get("initial_atom_pos")
            if single_in is None or pair_in is None or aatype is None or seq_mask is None:
                return orig_fn(self, *args, **kwargs)

            gc = getattr(self, "global_config", None)
            sm_cfg = _extract_sm_config(getattr(self, "config", None))
            backend = default_af2_backend()

            # Pure eligibility check BEFORE any RNG mutation!
            ok, reason, frame = _check_base_eligibility(
                global_config=gc, backend=backend, stage="sm", plugin_name=plugin_name
            )
            if not ok:
                if not _is_expected_coarse_skip(reason, backend):
                    _fail_open(plugin_name, f"sm:{reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            model_family = _infer_model_family(sm_cfg, gc, getattr(frame, "params", None))
            sm_ok, sm_reason = _check_sm_eligibility(
                sm_config=sm_cfg,
                global_config=gc,
                single_in=single_in,
                pair_in=pair_in,
                compute_loss=compute_loss,
                init_rigid_in=init_rigid_in,
                model_family=model_family,
                frame=frame,
            )
            if not sm_ok:
                _fail_open(plugin_name, f"sm:{sm_reason}", strict=strict)
                return orig_fn(self, *args, **kwargs)

            slabs = current_trace_slabs()
            if slabs is None or slabs.sm is None:
                _fail_open(plugin_name, "sm:missing_slab", strict=False, soft=True)
                return orig_fn(self, *args, **kwargs)

            use_dropout_val, skip_all_dropout = _resolve_sm_dropout_flags(is_training, gc)
            if _cfg_get(sm_cfg, "dropout", None) is not None and float(_cfg_get(sm_cfg, "dropout", 0.0)) == 0.0:
                skip_all_dropout = True
            default_stop_rot = plugin_name not in ("colabdesign", "bindcraft2")
            stop_rot_grad = _cfg_bool(sm_cfg, "stop_rot_gradient", default_stop_rot)
            rec0_bb_only = _cfg_bool(sm_cfg, "rec0_bb_only", False) or _in_stopped_recycle()

            hk_snap = _snapshot_haiku_frame_state(frame)
            orig_sk_used = bool(getattr(safe_key, "_used", False)) if safe_key is not None else False
            hk, _ = _import_haiku_base()
            try:
                if safe_key is None:
                    # ColabDesign / AF2 / ColabFold always call hk.next_rng_key() when safe_key is None;
                    # BindCraft2 skips it when skip_all_dropout is True.
                    need_next_key = (not skip_all_dropout) or (plugin_name != "bindcraft2")
                    if need_next_key and hk is not None and _active_rng_seq(frame) is not None:
                        sm_root = hk.next_rng_key()
                        sm_safe_key = prng_compat.SafeKey(sm_root)
                    elif not skip_all_dropout:
                        _fail_open(plugin_name, "sm:missing_rng_key", strict=strict)
                        return orig_fn(self, *args, **kwargs)
                    else:
                        sm_safe_key = None
                else:
                    sm_safe_key = _clone_safekey_if_unused(safe_key)

                sm_fn = getattr(backend, "try_run_native_structure_module", None)
                if not callable(sm_fn):
                    _restore_haiku_frame_state(hk_snap)
                    _fail_open(plugin_name, "sm:missing_coarse_adapter", strict=strict)
                    return orig_fn(self, *args, **kwargs)
                res = _call_with_supported_kwargs(
                    sm_fn,
                    single_in,
                    pair_in,
                    aatype,
                    seq_mask,
                    optional_kwargs={
                        "prepacked_keep_sm": prepacked_keep_sm,
                        "prepacked_sm_kr": prepacked_sm_kr,
                        "model_family": model_family if model_family != "multimer" else None,
                    },
                    sm_config=sm_cfg,
                    global_config=gc,
                    safe_key=sm_safe_key,
                    use_dropout=use_dropout_val,
                    skip_all_dropout=skip_all_dropout,
                    rec0_bb_only=rec0_bb_only,
                    stop_rot_gradient=stop_rot_grad,
                    init_rigid_in=None,
                    prepacked_slab=slabs.sm,
                )
                if res is None:
                    _restore_haiku_frame_state(hk_snap)
                    if safe_key is not None:
                        safe_key._used = orig_sk_used
                    _fail_open(plugin_name, "sm:backend_declined", strict=False, soft=True)
                    return orig_fn(self, *args, **kwargs)

                # Reconstruct & validate full upstream StructureModule dict BEFORE committing safe_key._used!
                final_out: Any = res
                mod = sys.modules.get(self.__class__.__module__)
                all_atom_mm = getattr(mod, "all_atom_multimer", None) if mod is not None else None
                qa_mod = getattr(mod, "quat_affine", None) if mod is not None else None
                if isinstance(res, tuple) and len(res) == 5:
                    traj, atom14_pos, atom37_pos, _angles, act_out = res
                    if model_family == "monomer" and qa_mod is not None:
                        import jax.numpy as jnp  # type: ignore

                        rot = traj[..., :3, :3]
                        trans = traj[..., :3, 3]
                        quat = _stable_rot_to_quat(rot)
                        traj_7 = jnp.concatenate([quat, trans], axis=-1)
                        all_atom_mod = getattr(mod, "all_atom", None)
                        a14_mask = batch.get("atom14_atom_exists")
                        if a14_mask is None and all_atom_mod is not None and hasattr(all_atom_mod, "get_atom14_mask"):
                            a14_mask = all_atom_mod.get_atom14_mask(aatype) * seq_mask[:, None]
                        a37_mask = batch.get("atom37_atom_exists")
                        if a37_mask is None and all_atom_mod is not None and hasattr(all_atom_mod, "get_atom37_mask"):
                            a37_mask = all_atom_mod.get_atom37_mask(aatype) * seq_mask[:, None]
                        if a14_mask is None or a37_mask is None:
                            _restore_haiku_frame_state(hk_snap)
                            if safe_key is not None:
                                safe_key._used = orig_sk_used
                            _fail_open(plugin_name, "sm:monomer_missing_atom_masks", strict=False, soft=True)
                            return orig_fn(self, *args, **kwargs)
                        final_out = {
                            "representations": {"structure_module": act_out},
                            "traj": traj_7,
                            "final_atom14_positions": atom14_pos,
                            "final_atom14_mask": a14_mask,
                            "final_atom_positions": atom37_pos,
                            "final_atom_mask": a37_mask,
                            "final_affines": traj_7[-1],
                        }
                    elif (
                        all_atom_mm is not None
                        and hasattr(all_atom_mm, "get_atom14_mask")
                        and hasattr(all_atom_mm, "get_atom37_mask")
                    ):
                        final_out = {
                            "traj": traj,
                            "final_atom14_positions": atom14_pos,
                            "final_atom14_mask": all_atom_mm.get_atom14_mask(aatype) * seq_mask[:, None],
                            "final_atom_positions": atom37_pos,
                            "final_atom_mask": all_atom_mm.get_atom37_mask(aatype) * seq_mask[:, None],
                            "final_rigids": traj[-1],
                            "act": act_out,
                        }
                _emit_af2_banner(plugin_name, backend, "structure_module")
                if safe_key is not None and sm_safe_key is not None and getattr(sm_safe_key, "_used", False):
                    safe_key._used = True
                return final_out
            except Exception as exc:
                _restore_haiku_frame_state(hk_snap)
                if safe_key is not None:
                    safe_key._used = orig_sk_used
                _fail_open(plugin_name, f"sm:runtime:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                return orig_fn(self, *args, **kwargs)
        finally:
            active.discard(gk)

    return _wrapped


def _find_feat_arg_readonly(apply_args: tuple[Any, ...], apply_kwargs: dict[str, Any]) -> Mapping[str, Any] | None:
    """Locate feat/batch mapping read-only without mutating caller dicts."""
    for kw_name in ("feat", "batch"):
        val = apply_kwargs.get(kw_name)
        if isinstance(val, Mapping):
            return val
    # Scan from the right so 4-arg (params, prev, key, feat) and 3-arg (params, key, feat) both match feat.
    for val in reversed(apply_args[1:]):
        if isinstance(val, Mapping):
            return val
    return None


def _infer_feat_dims(feat: Mapping[str, Any] | None) -> tuple[int, int]:
    """Return ``(L, N_msa)`` from a raw AF2/ColabFold/ColabDesign feature dict."""
    if not isinstance(feat, Mapping):
        return 0, 0
    l_dim = 0
    s_dim = 0
    aa = feat.get("aatype")
    if _is_tensor_like(aa) and int(getattr(aa, "ndim", 0)) >= 1:
        l_dim = int(aa.shape[-1]) if int(aa.ndim) == 2 and int(aa.shape[0]) <= 8 else int(aa.shape[0])
    ri = feat.get("residue_index")
    if l_dim == 0 and _is_tensor_like(ri) and int(getattr(ri, "ndim", 0)) >= 1:
        l_dim = int(ri.shape[-1])
    for key in ("msa_feat", "msa", "msa_act"):
        val = feat.get(key)
        if _is_tensor_like(val) and int(getattr(val, "ndim", 0)) >= 2:
            if int(val.ndim) == 3:
                s_dim = int(val.shape[0])
                if l_dim == 0:
                    l_dim = int(val.shape[1])
            elif int(val.ndim) == 4:
                s_dim = int(val.shape[1])
                if l_dim == 0:
                    l_dim = int(val.shape[2])
            elif int(val.ndim) == 2:
                s_dim = int(val.shape[0])
                if l_dim == 0:
                    l_dim = int(val.shape[1])
            break
    return l_dim, s_dim


def _build_initial_prev(cfg: Any, gc: Any, feat: Mapping[str, Any]) -> dict[str, Any]:
    import jax.numpy as jnp  # type: ignore

    if "prev" in feat and isinstance(feat["prev"], Mapping):
        return dict(feat["prev"])
    l_dim = int(feat["aatype"].shape[-1])
    prev: dict[str, Any] = {
        "prev_msa_first_row": jnp.zeros((l_dim, 256), dtype=jnp.float32),
        "prev_pair": jnp.zeros((l_dim, l_dim, 128), dtype=jnp.float32),
        "prev_pos": jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
    }
    gc_top = _cfg_get(cfg, "global_config", None) or gc
    if _cfg_bool(gc_top, "use_dgram", False):
        prev["prev_dgram"] = jnp.zeros((l_dim, l_dim, 64), dtype=jnp.float32)
    return prev


def _extract_run_model_3arg(
    rest_args: tuple[Any, ...],
    rest_kwargs: dict[str, Any],
) -> tuple[Any, Mapping[str, Any]] | None:
    if len(rest_args) == 2 and isinstance(rest_args[1], Mapping) and not rest_kwargs:
        return rest_args[0], rest_args[1]
    if len(rest_args) == 0 and "key" in rest_kwargs and isinstance(rest_kwargs.get("feat"), Mapping) and len(rest_kwargs) == 2:
        return rest_kwargs["key"], rest_kwargs["feat"]
    return None


_WRAPPED_RUN_MODELS_LOCK = threading.RLock()
# Keyed by id(inst) so unhashable model instances (e.g. __eq__ without __hash__)
# are tracked cleanly. Values hold only weak references to inst, installed wrapper,
# and original instance attribute (or unbound __func__ for bound methods) so zero
# strong references ever keep a patched model alive past deletion.
_WRAPPED_RUN_MODELS: dict[
    int, tuple[weakref.ReferenceType[Any], str, dict[str, tuple[str, Any, Any]]]
] = {}


def _encode_orig_attr(inst: Any, had_own: bool, orig_val: Any) -> tuple[str, Any]:
    if not had_own:
        return ("del", None)
    if isinstance(orig_val, types.MethodType) and orig_val.__self__ is inst:
        func = orig_val.__func__
        try:
            return ("bound_method_weak", weakref.ref(func))
        except TypeError:
            return ("bound_method", func)
    try:
        return ("weak", weakref.ref(orig_val))
    except TypeError:
        return ("strong", orig_val)


def _record_run_model_instance_attr(
    inst: Any,
    plugin_name: str,
    attr_name: str,
    had_own: bool,
    orig_val: Any,
    installed_val: Any,
) -> None:
    inst_id = id(inst)

    def _cleanup(dead_ref: weakref.ReferenceType[Any], key: int = inst_id) -> None:
        with _WRAPPED_RUN_MODELS_LOCK:
            cur = _WRAPPED_RUN_MODELS.get(key)
            if cur is not None and cur[0] is dead_ref:
                _WRAPPED_RUN_MODELS.pop(key, None)

    try:
        inst_ref = weakref.ref(inst, _cleanup)
    except TypeError:
        # Non-weakrefable instance (e.g. __slots__ without __weakref__); skip tracking.
        return
    try:
        installed_tok: Any = weakref.ref(installed_val)
    except TypeError:
        installed_tok = installed_val
    orig_kind, orig_payload = _encode_orig_attr(inst, had_own, orig_val)
    with _WRAPPED_RUN_MODELS_LOCK:
        entry = _WRAPPED_RUN_MODELS.get(inst_id)
        if entry is None or entry[0]() is not inst:
            _WRAPPED_RUN_MODELS[inst_id] = (
                inst_ref,
                plugin_name,
                {attr_name: (f"{orig_kind}", orig_payload, installed_tok)},
            )
        else:
            existing_ref, owner, saved_attrs = entry
            if attr_name not in saved_attrs:
                saved_attrs[attr_name] = (f"{orig_kind}", orig_payload, installed_tok)
            _WRAPPED_RUN_MODELS[inst_id] = (existing_ref, owner, saved_attrs)


def restore_run_model_instances(plugin_name: str | None = None) -> int:
    """Restore instance-level ``RunModel.apply`` / ``apply_fn`` wrappers via weakrefs."""
    restored = 0
    with _WRAPPED_RUN_MODELS_LOCK:
        for key, (inst_ref, owner, saved_attrs) in list(_WRAPPED_RUN_MODELS.items()):
            inst = inst_ref()
            if inst is None:
                cur = _WRAPPED_RUN_MODELS.get(key)
                if cur is not None and cur[0] is inst_ref:
                    _WRAPPED_RUN_MODELS.pop(key, None)
                continue
            if plugin_name is not None and owner != plugin_name:
                continue
            own_dict = getattr(inst, "__dict__", {})
            for attr_name, (orig_kind, orig_payload, installed_tok) in reversed(list(saved_attrs.items())):
                try:
                    if isinstance(installed_tok, weakref.ReferenceType):
                        installed_val = installed_tok()
                        if installed_val is None:
                            continue
                    else:
                        installed_val = installed_tok
                    if own_dict.get(attr_name, _MISSING) is not installed_val:
                        continue
                    if orig_kind == "del":
                        if attr_name in own_dict:
                            delattr(inst, attr_name)
                    elif orig_kind == "bound_method_weak":
                        func = orig_payload()
                        if func is not None:
                            setattr(inst, attr_name, types.MethodType(func, inst))
                    elif orig_kind == "bound_method":
                        setattr(inst, attr_name, types.MethodType(orig_payload, inst))
                    elif orig_kind == "weak":
                        orig_val = orig_payload()
                        if orig_val is not None:
                            setattr(inst, attr_name, orig_val)
                    else:
                        setattr(inst, attr_name, orig_payload)
                except Exception:
                    pass
            cur = _WRAPPED_RUN_MODELS.get(key)
            if cur is not None and cur[0] is inst_ref:
                _WRAPPED_RUN_MODELS.pop(key, None)
            restored += 1
    return restored


def _ensure_run_model_apply_wrapped(self: Any, *, plugin_name: str, strict: bool) -> None:
    # Unwrap nested self.apply_fn (e.g. ColabDesign / BindCraft2) ONLY while inside _apply_with_scope
    # so standalone apply_fn calls keep their JIT while outer apply avoids stale nested-JIT cache.
    own_dict = getattr(self, "__dict__", {})
    orig_apply_fn = getattr(self, "apply_fn", None)
    raw_apply_fn = None
    if callable(orig_apply_fn):
        if getattr(orig_apply_fn, "_afm_apply_fn_wrapped", False):
            raw_apply_fn = getattr(orig_apply_fn, "_afm_raw_apply_fn", None)
        else:
            cand = getattr(orig_apply_fn, "__wrapped__", None)
            if callable(cand):
                raw_apply_fn = cand
                had_own_afn = "apply_fn" in own_dict
                raw_own_afn = own_dict.get("apply_fn") if had_own_afn else None

                @functools.wraps(orig_apply_fn)
                def _scoped_apply_fn(*afn_args: Any, **afn_kwargs: Any) -> Any:
                    if _current_trace_meta() is not None:
                        return cand(*afn_args, **afn_kwargs)
                    return orig_apply_fn(*afn_args, **afn_kwargs)

                _scoped_apply_fn._afm_apply_fn_wrapped = True  # type: ignore[attr-defined]
                _scoped_apply_fn._afm_raw_apply_fn = cand  # type: ignore[attr-defined]
                self.apply_fn = _scoped_apply_fn
                _record_run_model_instance_attr(
                    self, plugin_name, "apply_fn", had_own_afn, raw_own_afn, _scoped_apply_fn
                )

    orig_apply = getattr(self, "apply", None)
    if not callable(orig_apply) or getattr(orig_apply, "_afm_tier1_wrapped", False):
        return
    had_own_apply = "apply" in own_dict
    raw_own_apply = own_dict.get("apply") if had_own_apply else None

    raw_apply = getattr(orig_apply, "__wrapped__", orig_apply)

    def _maybe_unroll_stopped_recycles(
        params: Any,
        slabs: Any,
        pair_steps: Any,
        extra_empty: Any,
        rest_args: tuple[Any, ...],
        rest_kwargs: dict[str, Any],
        *,
        slabs_proven_frozen: bool = False,
    ) -> tuple[bool, Any]:
        cfg = getattr(self, "config", None)
        model_cfg = _cfg_get(cfg, "model", None)
        num_recycle = int(_cfg_get(model_cfg, "num_recycle", 0) or 0) if model_cfg is not None else 0
        mode = getattr(self, "mode", ()) or ()
        if (
            num_recycle <= 0
            or "backprop" in mode
            or "add_prev" in mode
            or not callable(raw_apply_fn)
        ):
            return False, None
        extracted = _extract_run_model_3arg(rest_args, rest_kwargs)
        if extracted is None:
            return False, None
        key_arg, feat_arg = extracted
        gc = _cfg_get(model_cfg, "global_config", None) if model_cfg is not None else _cfg_get(cfg, "global_config", None)
        import jax  # type: ignore

        scope_key = (None, _current_trace_token())
        prev_sg = _stop_grad_tree(_build_initial_prev(cfg, gc, feat_arg))
        params_sg = _stop_grad_tree(params)
        slabs_sg = _stop_grad_tree(slabs) if slabs is not None else None
        pair_steps_sg = _stop_grad_tree(pair_steps) if pair_steps is not None else None
        feat_sg = _stop_grad_tree({k: v for k, v in feat_arg.items() if k != "prev"})
        keys = _split_recycle_keys(
            key_arg,
            num_recycle,
            sequential=not _run_model_uses_flat_scan_keys(raw_apply),
        )

        stopped_meta = _TraceMeta(
            in_alphafold=True,
            pair_steps=pair_steps_sg,
            extra_mask_proven_empty=extra_empty,
            in_run_model_predict=False,
            in_stopped_recycle=True,
            slabs_proven_frozen=slabs_proven_frozen,
        )
        for r in range(num_recycle):
            rec_feat = {**feat_sg, "prev": prev_sg}
            with _trace_meta_scope(stopped_meta):
                if slabs_sg is not None:
                    with trace_slab_scope(scope_key, slabs_sg):
                        rec_out = raw_apply_fn(params_sg, keys[r], rec_feat)
                else:
                    rec_out = raw_apply_fn(params_sg, keys[r], rec_feat)
            prev_sg = _stop_grad_tree(rec_out["prev"])

        final_meta = _TraceMeta(
            in_alphafold=True,
            pair_steps=pair_steps,
            extra_mask_proven_empty=extra_empty,
            in_run_model_predict=False,
            in_stopped_recycle=False,
            slabs_proven_frozen=slabs_proven_frozen,
        )
        final_feat = {**feat_arg, "prev": prev_sg}
        with _trace_meta_scope(final_meta):
            if slabs is not None:
                with trace_slab_scope(scope_key, slabs):
                    return True, raw_apply_fn(params, keys[-1], final_feat)
            return True, raw_apply_fn(params, keys[-1], final_feat)

    def _make_apply_with_scope(*, is_pred: bool, slabs_proven_frozen: bool) -> Callable[..., Any]:
        def _fn(
            params: Any,
            slabs: Any,
            pair_steps: Any,
            extra_empty: Any,
            *rest_args: Any,
            **rest_kwargs: Any,
        ) -> Any:
            if not is_pred:
                handled, out = _maybe_unroll_stopped_recycles(
                    params,
                    slabs,
                    pair_steps,
                    extra_empty,
                    rest_args,
                    rest_kwargs,
                    slabs_proven_frozen=slabs_proven_frozen,
                )
                if handled:
                    return out
            meta = _TraceMeta(
                in_alphafold=True,
                pair_steps=pair_steps,
                extra_mask_proven_empty=extra_empty,
                in_run_model_predict=is_pred,
                slabs_proven_frozen=slabs_proven_frozen,
            )
            scope_key = (None, _current_trace_token())
            with _trace_meta_scope(meta):
                if slabs is not None:
                    with trace_slab_scope(scope_key, slabs):
                        return raw_apply(params, *rest_args, **rest_kwargs)
                return raw_apply(params, *rest_args, **rest_kwargs)

        return _fn

    _apply_with_scope_frozen = _make_apply_with_scope(is_pred=False, slabs_proven_frozen=True)
    _apply_with_scope_pred_frozen = _make_apply_with_scope(is_pred=True, slabs_proven_frozen=True)

    jitted_holder: list[Any] = [None, None]

    def _get_jitted(is_pred: bool) -> Any:
        import jax  # type: ignore

        idx = 1 if is_pred else 0
        if jitted_holder[idx] is None:
            jitted_holder[idx] = jax.jit(
                _apply_with_scope_pred_frozen if is_pred else _apply_with_scope_frozen
            )
        return jitted_holder[idx]

    @functools.wraps(orig_apply)
    def _tier1_apply(*apply_args: Any, **apply_kwargs: Any) -> Any:
        # Already inside an outer Tier-1 host scope (e.g. ColabDesign _host_fn / wrap_jitted_apply):
        # never repack traced params! Delegate straight to raw_apply preserving outer scope.
        if current_trace_slabs() is not None:
            return raw_apply(*apply_args, **apply_kwargs)

        # Handle 3-arg (params, key, feat), 4-arg (params, half/prev, key, feat), and kwargs.
        params_arg = None
        rest_args: tuple[Any, ...] = ()
        rest_kwargs = apply_kwargs
        if len(apply_args) >= 1 and isinstance(apply_args[0], Mapping):
            params_arg = apply_args[0]
            rest_args = apply_args[1:]
        elif isinstance(apply_kwargs.get("params"), Mapping):
            params_arg = apply_kwargs["params"]
            rest_args = apply_args
            rest_kwargs = {k: v for k, v in apply_kwargs.items() if k != "params"}

        if params_arg is not None and params_arg:
            # Preserve orig_apply's PjitFunction boundary when params_arg is traced (e.g.
            # BindCraft2 calling runner.apply inside an outer jax.jit); stripping it into
            # raw_apply merges recycles into one DynamicJaxprTrace and triggers duplicate tapes.
            if _tree_has_tracer(params_arg):
                return orig_apply(*apply_args, **apply_kwargs)
            cfg = getattr(self, "config", None)
            model_cfg = _cfg_get(cfg, "model", None)
            gc = _cfg_get(model_cfg, "global_config", None) if model_cfg is not None else _cfg_get(cfg, "global_config", None)
            try:
                backend = default_af2_backend()
                half_fp16 = _is_half_dtype_float16(gc)
                if half_fp16:
                    afm_contract.record_decline(plugin_name, "apply", "half_dtype_float16")
                    _log_once(plugin_name, "apply:half_dtype_float16")
                coarse_ok = (
                    not half_fp16
                    and _backend_coarse(backend)
                    and afm_backends.backend_supports_precision(backend)[0]
                    and _safe_is_native_enabled(backend)
                    and not _cfg_bool(gc, "use_cueq", False)
                    and (gc is None or _cfg_bool(gc, "bfloat16", False) or force_bf16_enabled())
                )
            except Exception as exc:
                _fail_open(plugin_name, f"apply:eligibility:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                coarse_ok = False
            if coarse_ok:
                feat_obj = _find_feat_arg_readonly(apply_args, apply_kwargs)
                sb_changed = False
                sb_prev = None
                if plugin_name == "colabfold":
                    l_dim, s_dim = _infer_feat_dims(feat_obj)
                    do_sb, new_sb = _resolve_promoted_subbatch_size(
                        gc, plugin_name=plugin_name, total_len=l_dim, msa_len=s_dim, is_training=False
                    )
                    if do_sb:
                        sb_changed, sb_prev = _set_subbatch_size(gc, new_sb)
                try:
                    slabs = get_or_pack_model_slabs(
                        params_arg,
                        config=cfg,
                        global_config=gc,
                        backend=backend,
                        strict=strict,
                        plugin_name=plugin_name,
                    )
                    if slabs is not None:
                        pair_steps = None
                        extra_empty = None
                        supports_zc = (
                            callable(getattr(backend, "supports_zero_copy_pair_step", None))
                            and backend.supports_zero_copy_pair_step()
                        )
                        if feat_obj is not None:
                            if _batch_needs_pair_steps(feat_obj, cfg) and not (slabs.evo is not None and supports_zc):
                                pair_steps = get_or_pack_pair_step_slabs(
                                    params_arg,
                                    config=cfg,
                                    global_config=gc,
                                    backend=backend,
                                    strict=strict,
                                    plugin_name=plugin_name,
                                )
                            extra_empty = _detect_host_extra_mask_empty(feat_obj, cfg, backend)
                            if extra_empty is None and LEGACY_EXTRA_EMPTY_BATCH_KEY in feat_obj:
                                extra_empty = feat_obj.get(LEGACY_EXTRA_EMPTY_BATCH_KEY)
                            extra_empty = _wrap_extra_empty_for_jit(extra_empty)
                        is_pred = _in_run_model_predict()
                        # Preserve static kwargs (e.g. is_training / return_representations) — never strip
                        # static_argnums/static_argnames under bare jax.jit.
                        has_static_kw = any(
                            k in ("is_training", "return_representations", "compute_loss", "use_dropout")
                            or isinstance(v, (bool, str))
                            or v is None
                            for k, v in rest_kwargs.items()
                        )
                        if has_static_kw:
                            _fail_open(plugin_name, "apply:static_kwargs_present", strict=False, soft=True)
                            return orig_apply(*apply_args, **apply_kwargs)
                        # NEVER mutate feat! Pass slabs/pair_steps/extra_empty as separate traced PyTree args.
                        return _get_jitted(is_pred)(params_arg, slabs, pair_steps, extra_empty, *rest_args, **rest_kwargs)
                except Exception as exc:
                    _fail_open(plugin_name, f"apply:runtime:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                finally:
                    if sb_changed:
                        _set_subbatch_size(gc, sb_prev)
        return orig_apply(*apply_args, **apply_kwargs)

    _tier1_apply._afm_tier1_wrapped = True  # type: ignore[attr-defined]
    self.apply = _tier1_apply
    _record_run_model_instance_attr(
        self, plugin_name, "apply", had_own_apply, raw_own_apply, _tier1_apply
    )


def wrap_jitted_apply(
    apply_fn: Callable[..., Any],
    *,
    config: Any = None,
    global_config: Any = None,
    plugin_name: str = "af2",
    strict: bool = False,
    inference_only: bool = False,
) -> Callable[..., Any]:
    """Wrap a direct ``hk.transform(...).apply`` (or jitted apply) for 100% Tier-1 slab caching."""
    import jax  # type: ignore

    raw_apply = getattr(apply_fn, "__wrapped__", apply_fn)
    model_cfg = _cfg_get(config, "model", None)
    eff_gc = (
        global_config
        if global_config is not None
        else (_cfg_get(model_cfg, "global_config", None) if model_cfg is not None else _cfg_get(config, "global_config", None))
    )

    def _run_scoped(
        suppress_deep_t0: bool,
        slabs_proven_frozen: bool,
        params: Any,
        slabs: Any,
        pair_steps: Any,
        extra_empty: Any,
        *rest_args: Any,
        **rest_kwargs: Any,
    ) -> Any:
        meta = _TraceMeta(
            in_alphafold=True,
            pair_steps=pair_steps,
            extra_mask_proven_empty=extra_empty,
            suppress_deep_msa_t0=suppress_deep_t0,
            slabs_proven_frozen=slabs_proven_frozen,
        )
        scope_key = (None, _current_trace_token())
        with _trace_meta_scope(meta):
            if slabs is not None:
                with trace_slab_scope(scope_key, slabs):
                    return raw_apply(params, *rest_args, **rest_kwargs)
            return raw_apply(params, *rest_args, **rest_kwargs)

    def _scoped_infer(params: Any, slabs: Any, pair_steps: Any, extra_empty: Any, *rest_args: Any, **rest_kwargs: Any) -> Any:
        return _run_scoped(False, False, params, slabs, pair_steps, extra_empty, *rest_args, **rest_kwargs)

    def _scoped_diff(params: Any, slabs: Any, pair_steps: Any, extra_empty: Any, *rest_args: Any, **rest_kwargs: Any) -> Any:
        return _run_scoped(True, False, params, slabs, pair_steps, extra_empty, *rest_args, **rest_kwargs)

    def _scoped_infer_frozen(params: Any, slabs: Any, pair_steps: Any, extra_empty: Any, *rest_args: Any, **rest_kwargs: Any) -> Any:
        return _run_scoped(False, True, params, slabs, pair_steps, extra_empty, *rest_args, **rest_kwargs)

    def _scoped_diff_frozen(params: Any, slabs: Any, pair_steps: Any, extra_empty: Any, *rest_args: Any, **rest_kwargs: Any) -> Any:
        return _run_scoped(True, True, params, slabs, pair_steps, extra_empty, *rest_args, **rest_kwargs)

    # Separate inference and differentiable JIT cache entries so a warmed
    # inference compile never leaks forward-only nosave deep-MSA FFI into AD.
    jitted_infer = jax.jit(_scoped_infer_frozen)
    jitted_diff = jax.jit(_scoped_diff_frozen)

    @functools.wraps(apply_fn)
    def _wrapped(params: Any, *rest_args: Any, **rest_kwargs: Any) -> Any:
        if current_trace_slabs() is not None or not isinstance(params, Mapping) or not params:
            return apply_fn(params, *rest_args, **rest_kwargs)
        if _is_half_dtype_float16(eff_gc):
            afm_contract.record_decline(plugin_name, "jitted_apply", "half_dtype_float16")
            _log_once(plugin_name, "jitted_apply:half_dtype_float16")
            return apply_fn(params, *rest_args, **rest_kwargs)
        backend = default_af2_backend()
        if not (
            _backend_coarse(backend)
            and afm_backends.backend_supports_precision(backend)[0]
            and _safe_is_native_enabled(backend)
        ):
            return apply_fn(params, *rest_args, **rest_kwargs)
        slabs = get_or_pack_model_slabs(
            params, config=config, global_config=eff_gc, backend=backend, strict=strict, plugin_name=plugin_name
        )
        if slabs is None:
            return apply_fn(params, *rest_args, **rest_kwargs)
        feat_obj = _find_feat_arg_readonly((params, *rest_args), rest_kwargs)
        pair_steps = None
        extra_empty = None
        supports_zc = (
            callable(getattr(backend, "supports_zero_copy_pair_step", None))
            and backend.supports_zero_copy_pair_step()
        )
        if feat_obj is not None:
            if _batch_needs_pair_steps(feat_obj, config) and not (slabs.evo is not None and supports_zc):
                pair_steps = get_or_pack_pair_step_slabs(
                    params, config=config, global_config=eff_gc, backend=backend, strict=strict, plugin_name=plugin_name
                )
            extra_empty = _wrap_extra_empty_for_jit(_detect_host_extra_mask_empty(feat_obj, config, backend))
        allow_infer = bool(inference_only or _in_run_model_predict())
        if _tree_has_tracer(params):
            fn = _scoped_infer if allow_infer else _scoped_diff
            return fn(params, slabs, pair_steps, extra_empty, *rest_args, **rest_kwargs)
        jfn = jitted_infer if (allow_infer or not _is_ad_tracer_or_trace(params)) else jitted_diff
        return jfn(params, slabs, pair_steps, extra_empty, *rest_args, **rest_kwargs)

    _wrapped._afm_tier1_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _wrap_run_model_init(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    del guard_key

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig_fn(self, *args, **kwargs)
        _ensure_run_model_apply_wrapped(self, plugin_name=plugin_name, strict=strict)
        try:
            init_params = getattr(self, "params", None)
            if isinstance(init_params, Mapping) and init_params and not _tree_has_tracer(init_params):
                cfg = getattr(self, "config", None)
                model_cfg = _cfg_get(cfg, "model", None)
                gc = _cfg_get(model_cfg, "global_config", None) if model_cfg is not None else _cfg_get(cfg, "global_config", None)
                slabs = get_or_pack_model_slabs(
                    init_params, config=cfg, global_config=gc, strict=False, plugin_name=plugin_name
                )
                if slabs is not None:
                    self._afm_init_slabs = slabs
        except Exception as exc:
            _fail_open(plugin_name, f"rm_init_prepack:{type(exc).__name__}:{exc}", strict=False, soft=True, exc=exc)
        return out

    return _wrapped


def _wrap_run_model_predict(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    del guard_key

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        # NEVER mutate feat passed to RunModel.predict() (alphafold-colabfold calls tree.map_structure(lambda x: x.shape, feat)!).
        _ensure_run_model_apply_wrapped(self, plugin_name=plugin_name, strict=strict)
        sb_changed = False
        sb_prev = None
        gc = None
        if plugin_name == "colabfold":
            cfg = getattr(self, "config", None)
            model_cfg = _cfg_get(cfg, "model", None)
            gc = _cfg_get(model_cfg, "global_config", None) if model_cfg is not None else _cfg_get(cfg, "global_config", None)
            if _is_half_dtype_float16(gc):
                afm_contract.record_decline(plugin_name, "predict", "half_dtype_float16")
                _log_once(plugin_name, "predict:half_dtype_float16")
                return orig_fn(self, *args, **kwargs)
            backend = default_af2_backend()
            if _backend_coarse(backend):
                feat_obj = _find_feat_arg_readonly((self, *args), kwargs)
                l_dim, s_dim = _infer_feat_dims(feat_obj)
                do_sb, new_sb = _resolve_promoted_subbatch_size(
                    gc, plugin_name=plugin_name, total_len=l_dim, msa_len=s_dim, is_training=False
                )
                if do_sb:
                    sb_changed, sb_prev = _set_subbatch_size(gc, new_sb)
        try:
            with _trace_meta_scope(_TraceMeta(in_run_model_predict=True)):
                return orig_fn(self, *args, **kwargs)
        finally:
            if sb_changed:
                _set_subbatch_size(gc, sb_prev)

    return _wrapped


def _wrap_load_models_and_params(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    del guard_key
    @functools.wraps(orig_fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        result = orig_fn(*args, **kwargs)
        try:
            if isinstance(result, (list, tuple)):
                for item in result:
                    if not isinstance(item, tuple):
                        continue
                    if len(item) >= 3 and isinstance(item[2], Mapping):
                        runner = item[1]
                        cfg = getattr(runner, "config", None)
                        model_cfg = _cfg_get(cfg, "model", None)
                        gc = (
                            _cfg_get(model_cfg, "global_config", None)
                            if model_cfg is not None
                            else _cfg_get(cfg, "global_config", None)
                        )
                        get_or_pack_model_slabs(
                            item[2],
                            config=cfg,
                            global_config=gc,
                            strict=False,
                            plugin_name=plugin_name,
                        )
                    elif len(item) >= 2 and isinstance(item[1], Mapping):
                        get_or_pack_model_slabs(
                            item[1],
                            strict=False,
                            plugin_name=plugin_name,
                        )
        except Exception as exc:
            _fail_open(plugin_name, f"preload_slabs_failed:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
        return result

    return _wrapped


def _prepack_colabdesign_model_params(
    owner: Any,
    cfg: Any,
    gc: Any,
    *,
    explicit_params: Any = None,
    plugin_name: str,
    strict: bool,
) -> None:
    def _warm_one(mp: Any) -> None:
        if isinstance(mp, Mapping) and mp and not _tree_has_tracer(mp):
            get_or_pack_model_slabs(
                mp, config=cfg, global_config=gc, strict=False, plugin_name=plugin_name
            )

    if isinstance(explicit_params, Mapping) and explicit_params:
        _warm_one(explicit_params)
    # ColabDesign stores loaded AlphaFold checkpoint dicts in self._model_params (NOT self._params logits!).
    mp_obj = getattr(owner, "_model_params", None)
    if isinstance(mp_obj, (list, tuple)):
        for mp in mp_obj:
            _warm_one(mp)
    elif isinstance(mp_obj, Mapping) and mp_obj:
        if _has_scope_prefix(mp_obj, _EVO_SCOPE) or _has_scope_prefix(mp_obj, _SM_SCOPE):
            _warm_one(mp_obj)
        else:
            for mp in mp_obj.values():
                _warm_one(mp)
    else:
        fallback_p = getattr(owner, "_params", None)
        if isinstance(fallback_p, Mapping) and (
            _has_scope_prefix(fallback_p, _EVO_SCOPE) or _has_scope_prefix(fallback_p, _SM_SCOPE)
        ):
            _warm_one(fallback_p)


def _wrap_colabdesign_get_model(
    orig_fn: Callable[..., Any],
    *,
    plugin_name: str,
    strict: bool,
    guard_key: Any = None,
) -> Callable[..., Any]:
    del guard_key
    sig = _make_sig_binder(orig_fn)

    @functools.wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        full_args = (self, *args)
        cfg = _get_bound_arg(sig, full_args, kwargs, "cfg", None) or getattr(self, "_cfg", None)
        model_cfg = _cfg_get(cfg, "model", None)
        gc = _cfg_get(model_cfg, "global_config", None) if model_cfg is not None else _cfg_get(cfg, "global_config", None)
        backend = default_af2_backend()
        yield_host, _ = afm_backends.host_native_accel_detected(
            plugin_name, afm_backends.backend_name(backend)
        )
        if yield_host:
            return orig_fn(self, *args, **kwargs)
        lengths = getattr(self, "_lengths", ()) or ()
        total_len = int(sum(lengths)) if lengths else 0
        if _backend_coarse(backend) and gc is not None and not _is_half_dtype_float16(gc):
            do_sb, new_sb = _resolve_promoted_subbatch_size(
                gc, plugin_name=plugin_name, total_len=total_len, is_training=False
            )
            if do_sb:
                _set_subbatch_size(gc, new_sb)

        res = orig_fn(self, *args, **kwargs)
        try:
            explicit_mp = _get_bound_arg(sig, full_args, kwargs, "model_params", None)
            _prepack_colabdesign_model_params(
                self, cfg, gc, explicit_params=explicit_mp, plugin_name=plugin_name, strict=strict
            )
        except Exception as exc:
            _fail_open(plugin_name, f"cd_get_model_warm:{type(exc).__name__}:{exc}", strict=strict, exc=exc)

        if not isinstance(res, dict):
            return res
        orig_fn_jit = res.get("fn")
        orig_grad_jit = res.get("grad_fn")
        orig_prev_jit = res.get("prev_fn")
        model_raw = getattr(orig_fn_jit, "__wrapped__", None) if callable(orig_fn_jit) else None
        prev_raw = getattr(orig_prev_jit, "__wrapped__", None) if callable(orig_prev_jit) else None
        if not callable(model_raw):
            return res

        import jax  # type: ignore

        def _make_scoped(
            inner_fn: Callable[..., Any],
            *,
            in_stopped_recycle: bool = False,
        ) -> Callable[..., Any]:
            def _scoped(
                params: Any,
                model_params: Any,
                inputs: Any,
                key: Any,
                slabs: Any,
                pair_steps: Any,
                extra_empty: Any,
            ) -> Any:
                meta = _TraceMeta(
                    in_alphafold=True,
                    pair_steps=pair_steps,
                    extra_mask_proven_empty=extra_empty,
                    in_stopped_recycle=in_stopped_recycle,
                    slabs_proven_frozen=True,
                )
                scope_key = (None, _current_trace_token())
                with _trace_meta_scope(meta):
                    if slabs is not None:
                        with trace_slab_scope(scope_key, slabs):
                            return inner_fn(params, model_params, inputs, key)
                    return inner_fn(params, model_params, inputs, key)

            return _scoped

        scoped_full = _make_scoped(model_raw, in_stopped_recycle=False)
        scoped_prev = _make_scoped(prev_raw, in_stopped_recycle=True) if callable(prev_raw) else None
        jit_holder: dict[str, Any] = {"fn": None, "grad_fn": None, "prev_fn": None}
        # Small bounded identity cache for concrete immutable extra_msa_mask arrays (zero repeat D2H syncs).
        extra_empty_cache: list[tuple[Any, bool, Any, bool, int | None, Any]] = []

        def _maybe_weakref(obj: Any) -> tuple[Any, bool]:
            try:
                return weakref.ref(obj), True
            except TypeError:
                return obj, False

        def _extract_num_extra_msa() -> int | None:
            emb_cfg = _cfg_get(cfg, "embeddings_and_evoformer", None)
            if emb_cfg is None:
                model_cfg = _cfg_get(cfg, "model", None)
                if model_cfg is not None:
                    emb_cfg = _cfg_get(model_cfg, "embeddings_and_evoformer", None)
            raw = _cfg_get(emb_cfg, "num_extra_msa", None) if emb_cfg is not None else None
            return int(raw) if raw is not None else None

        def _is_immutable_jax_array(obj: Any) -> bool:
            jax_mod = sys.modules.get("jax")
            if jax_mod is not None:
                try:
                    jax_array = object.__getattribute__(jax_mod, "__dict__").get("Array")
                except Exception:
                    jax_array = None
                if isinstance(jax_array, type) and isinstance(obj, jax_array):
                    return True
            mod_name = getattr(type(obj), "__module__", "")
            return mod_name == "jax" or mod_name.startswith("jax.") or mod_name.startswith("jaxlib.")

        def _cached_extra_empty(inputs: Mapping[str, Any], eff_backend: Any) -> Any:
            raw_em = inputs.get("extra_msa_mask")
            cacheable = (
                raw_em is not None
                and not _sample_msa_may_create_extra(inputs, cfg)
                and _is_tensor_like(raw_em)
                and not _is_jax_tracer(raw_em)
                and _is_immutable_jax_array(raw_em)
                and not _is_array_or_base_writeable(raw_em)
            )
            if not cacheable:
                return _wrap_extra_empty_for_jit(_detect_host_extra_mask_empty(inputs, cfg, eff_backend))
            n_ext = _extract_num_extra_msa()
            alive: list[tuple[Any, bool, Any, bool, int | None, Any]] = []
            hit_found = False
            hit_val: Any = None
            for entry in extra_empty_cache:
                em_ref, em_weak, be_ref, be_weak, c_next, c_val = entry
                c_em = em_ref() if em_weak else em_ref
                c_be = be_ref() if be_weak else be_ref
                if c_em is None or c_be is None:
                    continue
                alive.append(entry)
                if not hit_found and c_em is raw_em and c_be is eff_backend and c_next == n_ext:
                    hit_found = True
                    hit_val = c_val
            extra_empty_cache[:] = alive
            if hit_found:
                return hit_val
            wrapped = _wrap_extra_empty_for_jit(_detect_host_extra_mask_empty(inputs, cfg, eff_backend))
            em_ref, em_weak = _maybe_weakref(raw_em)
            if not em_weak:
                nbytes = getattr(raw_em, "nbytes", None)
                if nbytes is None or int(nbytes) > (1 << 20):
                    return wrapped
            be_ref, be_weak = _maybe_weakref(eff_backend)
            if len(extra_empty_cache) >= 4:
                extra_empty_cache.pop(0)
            extra_empty_cache.append((em_ref, em_weak, be_ref, be_weak, n_ext, wrapped))
            return wrapped

        def _host_prepare(model_params: Any, inputs: Any) -> tuple[bool, Any, Any, Any]:
            if _is_half_dtype_float16(gc):
                afm_contract.record_decline(plugin_name, "colabdesign_host_prepare", "half_dtype_float16")
                _log_once(plugin_name, "colabdesign_host_prepare:half_dtype_float16")
                return False, None, None, None
            eff_backend = default_af2_backend()
            if not (
                _backend_coarse(eff_backend)
                and afm_backends.backend_supports_precision(eff_backend)[0]
                and _safe_is_native_enabled(eff_backend)
            ):
                return False, None, None, None
            if not isinstance(model_params, Mapping) or not model_params:
                return False, None, None, None
            if (_in_active_jax_trace() and _tree_has_tracer(model_params)) or current_trace_slabs() is not None:
                return False, None, None, None
            slabs = get_or_pack_model_slabs(
                model_params,
                config=cfg,
                global_config=gc,
                backend=eff_backend,
                strict=strict,
                plugin_name=plugin_name,
            )
            if slabs is None:
                return False, None, None, None
            pair_steps = None
            extra_empty = None
            supports_zc = (
                callable(getattr(eff_backend, "supports_zero_copy_pair_step", None))
                and eff_backend.supports_zero_copy_pair_step()
            )
            if isinstance(inputs, Mapping):
                if _batch_needs_pair_steps(inputs, cfg) and not (slabs.evo is not None and supports_zc):
                    pair_steps = get_or_pack_pair_step_slabs(
                        model_params,
                        config=cfg,
                        global_config=gc,
                        backend=eff_backend,
                        strict=strict,
                        plugin_name=plugin_name,
                    )
                extra_empty = _cached_extra_empty(inputs, eff_backend)
            return True, slabs, pair_steps, extra_empty

        @functools.wraps(orig_fn_jit)
        def _host_fn(params: Any, model_params: Any, inputs: Any, key: Any) -> Any:
            try:
                ok, slabs, pair_steps, extra_empty = _host_prepare(model_params, inputs)
                if not ok:
                    return orig_fn_jit(params, model_params, inputs, key)
                if jit_holder["fn"] is None:
                    jit_holder["fn"] = jax.jit(scoped_full)
                return jit_holder["fn"](params, model_params, inputs, key, slabs, pair_steps, extra_empty)
            except Exception as exc:
                _fail_open(plugin_name, f"cd_host_fn:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                return orig_fn_jit(params, model_params, inputs, key)

        res["fn"] = _host_fn
        if callable(orig_grad_jit):
            @functools.wraps(orig_grad_jit)
            def _host_grad_fn(params: Any, model_params: Any, inputs: Any, key: Any) -> Any:
                try:
                    ok, slabs, pair_steps, extra_empty = _host_prepare(model_params, inputs)
                    if not ok:
                        return orig_grad_jit(params, model_params, inputs, key)
                    if jit_holder["grad_fn"] is None:
                        jit_holder["grad_fn"] = jax.jit(
                            jax.value_and_grad(scoped_full, has_aux=True, argnums=0)
                        )
                    return jit_holder["grad_fn"](params, model_params, inputs, key, slabs, pair_steps, extra_empty)
                except Exception as exc:
                    _fail_open(plugin_name, f"cd_host_grad_fn:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                    return orig_grad_jit(params, model_params, inputs, key)

            res["grad_fn"] = _host_grad_fn
        if callable(orig_prev_jit) and callable(scoped_prev):
            @functools.wraps(orig_prev_jit)
            def _host_prev_fn(params: Any, model_params: Any, inputs: Any, key: Any) -> Any:
                try:
                    ok, slabs, pair_steps, extra_empty = _host_prepare(model_params, inputs)
                    if not ok:
                        return orig_prev_jit(params, model_params, inputs, key)
                    if jit_holder["prev_fn"] is None:
                        jit_holder["prev_fn"] = jax.jit(scoped_prev)
                    return jit_holder["prev_fn"](params, model_params, inputs, key, slabs, pair_steps, extra_empty)
                except Exception as exc:
                    _fail_open(plugin_name, f"cd_host_prev_fn:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
                    return orig_prev_jit(params, model_params, inputs, key)

            res["prev_fn"] = _host_prev_fn
        return res

    return _wrapped


# ---------------------------------------------------------------------------
# Fine sublayer/op dispatch (TPU Pallas Mosaic & Metal per-op fallback)
# ---------------------------------------------------------------------------

_FINE_SUBLAYER_SPECS: tuple[tuple[str, str], ...] = (
    ("TriangleMultiplication", "triangle_multiplication"),
    ("TriangleAttention", "triangle_attention"),
    ("Transition", "transition"),
    ("OuterProductMean", "outer_product_mean"),
)
_FINE_FOLDING_SPECS: tuple[tuple[str, str], ...] = (
    ("InvariantPointAttention", "invariant_point_attention"),
)


def resolve_af2_sublayer_remat(backend: Any | None = None) -> Callable[..., Any] | None:
    """Return optional backend-supplied selective ``remat`` helper (e.g. TPU/Metal)."""
    eff = default_af2_backend() if backend is None else backend
    ops = afm_backends.get_sublayer_ops(eff)
    if not ops:
        return None
    remat_fn = ops.get("remat")
    return remat_fn if callable(remat_fn) else None


def dispatch_af2_sublayer_op(
    op_name: str,
    inst: Any,
    orig_fn: Callable[..., Any],
    *args: Any,
    backend: Any | None = None,
    plugin_name: str = "af2",
    strict: bool = False,
    **kwargs: Any,
) -> tuple[bool, Any]:
    """Dispatch a fine AF2 sublayer op via ``backend.get_sublayer_ops()``.

    Returns ``(handled, result)`` and fails open cleanly if unavailable or declined.
    """
    if afm_env.is_disabled():
        return False, None
    try:
        eff = default_af2_backend() if backend is None else backend
        if not afm_backends.backend_is_available(eff) or not afm_backends.backend_supports_fine_ops(eff):
            return False, None
        yield_host, yield_reason = afm_backends.host_native_accel_detected(
            plugin_name, afm_backends.backend_name(eff)
        )
        if yield_host:
            afm_contract.record_decline(plugin_name, f"fine:{op_name}", f"yielded_to_host:{yield_reason}")
            return False, None
        ok_prec, prec_reason = afm_backends.backend_supports_precision(eff)
        if not ok_prec:
            if strict:
                afm_backends.validate_backend_precision(eff, strict=True)
            _fail_open(plugin_name, f"fine:{op_name}:{prec_reason}", strict=False)
            return False, None
        native_fn = getattr(eff, "is_native_enabled", None)
        if callable(native_fn) and not native_fn():
            return False, None
        ops = afm_backends.get_sublayer_ops(eff)
        if not ops:
            return False, None
        op_fn = ops.get(op_name)
        if not callable(op_fn):
            return False, None
        hk_snap = _snapshot_haiku_frame_state(get_current_haiku_frame())
        try:
            out = op_fn(inst, orig_fn, *args, **kwargs)
        except Exception as exc:
            if not _restore_haiku_frame_state(hk_snap):
                raise _HaikuFrameDirtyError(
                    f"Fine sublayer adapter {op_name!r} mutated Haiku params before error: {exc}"
                ) from exc
            raise
        if out is None:
            if not _restore_haiku_frame_state(hk_snap):
                raise _HaikuFrameDirtyError(
                    f"Fine sublayer adapter {op_name!r} declined after mutating Haiku params"
                )
            return False, None
    except _HaikuFrameDirtyError:
        raise
    except ValueError:
        if strict:
            raise
        return False, None
    except Exception as exc:
        _fail_open(plugin_name, f"fine:{op_name}:{type(exc).__name__}:{exc}", strict=strict, exc=exc)
        return False, None
    _emit_af2_banner(plugin_name, eff, f"fine:{op_name}")
    return True, out


def _make_fine_sublayer_factory(op_name: str) -> Callable[..., Callable[..., Any]]:
    def _factory(
        orig_fn: Callable[..., Any],
        *,
        plugin_name: str,
        strict: bool,
        guard_key: Any = None,
    ) -> Callable[..., Any]:
        @functools.wraps(orig_fn)
        def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            if afm_env.is_disabled() or _is_haiku_running_init():
                return orig_fn(self, *args, **kwargs)
            active = _reentrancy_set()
            gk = guard_key if guard_key is not None else id(_wrapped)
            if gk in active:
                return orig_fn(self, *args, **kwargs)
            active.add(gk)
            try:
                handled, out = dispatch_af2_sublayer_op(
                    op_name,
                    self,
                    orig_fn,
                    *args,
                    plugin_name=plugin_name,
                    strict=strict,
                    **kwargs,
                )
                if handled:
                    return out
                return orig_fn(self, *args, **kwargs)
            finally:
                active.discard(gk)

        return _wrapped

    return _factory


# ---------------------------------------------------------------------------
# Reversible, idempotent patch registry & base AF2 plugin class
# ---------------------------------------------------------------------------


_MISSING = object()


def _live_static_attr(target: Any, attr_name: str) -> Any:
    own_dict = getattr(target, "__dict__", None)
    if isinstance(own_dict, Mapping):
        return own_dict.get(attr_name, _MISSING)
    return inspect.getattr_static(target, attr_name, _MISSING)


def _resolve_mro_base_attr(target: Any, attr_name: str) -> Any:
    if not isinstance(target, type):
        return _MISSING
    for base in target.__mro__[1:]:
        if attr_name in base.__dict__:
            raw = base.__dict__[attr_name]
            if isinstance(raw, (classmethod, staticmethod)):
                return raw.__get__(None, target)
            return raw
    return _MISSING


@dataclass
class _SavedAttr:
    target: Any
    attr_name: str
    had_own_attr: bool
    raw_value: Any
    installed_value: Any
    symbol: str
    wrapper_factory: Callable[..., Callable[..., Any]] | None = None
    strict: bool = False


@dataclass
class _SharedSymbolEntry:
    owner: str
    target: Any
    attr_name: str
    had_own_attr: bool
    raw_value: Any
    installed_value: Any
    symbol: str
    owner_plugin: Any | None = None
    wrapper_factory: Callable[..., Callable[..., Any]] | None = None
    strict: bool = False


_SHARED_SYMBOL_LOCK = threading.RLock()
_SHARED_SYMBOL_STACKS: dict[tuple[int, str], list[_SharedSymbolEntry]] = {}


class Af2PatchPlugin(UpstreamPlugin):
    """Shared reversible, thread-safe, idempotent plugin base for AF2 ecosystems."""

    root_package: str = ""
    sibling_roots: tuple[str, ...] = ()
    outer_model_module: str = ""
    module_names: tuple[str, ...] = ()
    folding_module_names: tuple[str, ...] = ()
    extra_outer_hooks: tuple[tuple[str, str, str, str], ...] = ()
    # tuple of (mod_name, cls_or_none, attr_name, wrapper_kind)

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.RLock()
        self._saved: dict[tuple[int, str], _SavedAttr] = {}
        self._saw_explicit_api: bool = False

    def _record_and_set(
        self,
        target: Any,
        attr_name: str,
        new_value: Any,
        symbol: str,
        *,
        wrapper_factory: Callable[..., Callable[..., Any]] | None = None,
        strict: bool = False,
    ) -> None:
        key = (id(target), attr_name)
        if key in self._saved:
            return
        with _SHARED_SYMBOL_LOCK:
            own_dict = getattr(target, "__dict__", {})
            had_own = attr_name in own_dict
            raw_val = inspect.getattr_static(target, attr_name) if had_own else None
            self._saved[key] = _SavedAttr(
                target=target,
                attr_name=attr_name,
                had_own_attr=had_own,
                raw_value=raw_val,
                installed_value=new_value,
                symbol=symbol,
                wrapper_factory=wrapper_factory,
                strict=strict,
            )
            stack = _SHARED_SYMBOL_STACKS.setdefault(key, [])
            stack.append(
                _SharedSymbolEntry(
                    owner=self.name,
                    target=target,
                    attr_name=attr_name,
                    had_own_attr=had_own,
                    raw_value=raw_val,
                    installed_value=new_value,
                    symbol=symbol,
                    owner_plugin=self,
                    wrapper_factory=wrapper_factory,
                    strict=strict,
                )
            )
            setattr(target, attr_name, new_value)
            self._patched_symbols.append(symbol)

    def _build_wrapped_attr(
        self,
        target: Any,
        attr_name: str,
        orig_attr: Callable[..., Any],
        wrapper_factory: Callable[..., Callable[..., Any]],
        *,
        strict: bool,
    ) -> Callable[..., Any]:
        is_hk = attr_name == "__call__" and _is_hk_module_class(target)
        unwrap_target = getattr(orig_attr, "__wrapped__", orig_attr) if is_hk else orig_attr
        gk = (self.name, id(target), attr_name)
        wrapped = wrapper_factory(unwrap_target, plugin_name=self.name, strict=strict, guard_key=gk)
        if is_hk:
            wrapped = _wrap_hk_module_method(target, attr_name, wrapped)
        return wrapped

    def _patch_method(
        self,
        target: Any,
        attr_name: str,
        wrapper_factory: Callable[..., Callable[..., Any]],
        *,
        symbol: str,
        strict: bool,
    ) -> bool:
        if target is None or not hasattr(target, attr_name):
            return False
        # A permitted package can re-export a class from an opted-out sibling.
        # Also recheck the candidate after import, when its flags are available.
        target_cls = target if isinstance(target, type) else None
        module_name = symbol.rsplit(".", 2 if target_cls is not None else 1)[0]
        if should_skip_candidate_module(module_name, target_cls=target_cls):
            self._saw_explicit_api = True
            return False
        key = (id(target), attr_name)
        if key in self._saved:
            return False
        orig_attr = getattr(target, attr_name)
        if not callable(orig_attr):
            return False
        wrapped = self._build_wrapped_attr(target, attr_name, orig_attr, wrapper_factory, strict=strict)
        self._record_and_set(
            target,
            attr_name,
            wrapped,
            symbol,
            wrapper_factory=wrapper_factory,
            strict=strict,
        )
        return True

    def _precheck_available(self, *, strict: bool) -> PatchResult | None:
        if not afm_env.native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        if self.sibling_roots:
            roots = tuple(r for r in (self.root_package, *self.sibling_roots) if r)
            any_available = False
            any_skipped = False
            any_usable = False
            for root in roots:
                avail = is_module_available(root)
                skipped = should_skip_candidate_module(root)
                if avail:
                    any_available = True
                if skipped:
                    any_skipped = True
                if avail and not skipped:
                    any_usable = True
            if any_usable:
                return None
            if any_skipped:
                return PatchResult(self.name, active=False, reason="explicit_api")
            if not any_available:
                msg = "package_not_installed"
                if strict_mode(strict):
                    raise RuntimeError(f"ariax-formers[{self.name}] unavailable: {msg}")
                return PatchResult(self.name, active=False, reason=msg)
            return None
        if should_skip_candidate_module(self.root_package):
            return PatchResult(self.name, active=False, reason="explicit_api")
        if self.root_package and not is_module_available(self.root_package):
            msg = "package_not_installed"
            if strict_mode(strict):
                raise RuntimeError(f"ariax-formers[{self.name}] unavailable: {msg}")
            return PatchResult(self.name, active=False, reason=msg)
        return None

    def _apply_seams(self, *, strict: bool, allow_bindcraft: bool = False) -> bool:
        return self._apply_seams_for(
            outer_model_module=self.outer_model_module,
            extra_outer_hooks=self.extra_outer_hooks,
            module_names=self.module_names,
            folding_module_names=self.folding_module_names,
            strict=strict,
            allow_bindcraft=allow_bindcraft,
        )

    def _apply_seams_for(
        self,
        *,
        outer_model_module: str = "",
        extra_outer_hooks: tuple[tuple[str, str, str, str], ...] = (),
        module_names: tuple[str, ...] = (),
        folding_module_names: tuple[str, ...] = (),
        strict: bool,
        allow_bindcraft: bool = False,
    ) -> bool:
        saw_explicit_api = False
        # Outer AOT RunModel seam.
        if outer_model_module:
            if should_skip_candidate_module(outer_model_module):
                saw_explicit_api = True
            else:
                rm_mod = safe_import_module(outer_model_module, allow_bindcraft=allow_bindcraft)
                rm_cls = getattr(rm_mod, "RunModel", None) if rm_mod is not None else None
                if rm_cls is not None:
                    self._patch_method(
                        rm_cls,
                        "__init__",
                        _wrap_run_model_init,
                        symbol=f"{outer_model_module}.RunModel.__init__",
                        strict=strict,
                    )
                    self._patch_method(
                        rm_cls,
                        "predict",
                        _wrap_run_model_predict,
                        symbol=f"{outer_model_module}.RunModel.predict",
                        strict=strict,
                    )

        # Extra ecosystem-specific outer hooks.
        wrapper_map = {
            "load_models_and_params": _wrap_load_models_and_params,
            "colabdesign_get_model": _wrap_colabdesign_get_model,
            "run_model_init": _wrap_run_model_init,
            "run_model_predict": _wrap_run_model_predict,
        }
        for mod_name, cls_name, attr_name, kind in extra_outer_hooks:
            if should_skip_candidate_module(mod_name):
                saw_explicit_api = True
                continue
            mod = safe_import_module(mod_name, allow_bindcraft=allow_bindcraft)
            if mod is None:
                continue
            target = getattr(mod, cls_name, None) if cls_name else mod
            if target is None:
                continue
            sym = f"{mod_name}.{cls_name}.{attr_name}" if cls_name else f"{mod_name}.{attr_name}"
            self._patch_method(target, attr_name, wrapper_map[kind], symbol=sym, strict=strict)

        # Inner hk.Module.__call__ seams (modules_multimer / modules).
        inner_specs = (
            ("AlphaFold", _wrap_alphafold_call),
            ("AlphaFoldIteration", _wrap_alphafold_iteration_call),
            ("TemplateEmbedding", _wrap_template_embedding_call),
            ("TemplatePairStack", _wrap_template_pair_stack_call),
            ("EmbeddingsAndEvoformer", _wrap_embeddings_and_evoformer_call),
            ("EvoformerIteration", _wrap_evoformer_iteration_call),
        )
        for mod_name in module_names:
            if should_skip_candidate_module(mod_name):
                saw_explicit_api = True
                continue
            mod = safe_import_module(mod_name, allow_bindcraft=allow_bindcraft)
            if mod is None:
                continue
            ls_mod = getattr(mod, "layer_stack", None)
            if ls_mod is not None and hasattr(ls_mod, "layer_stack"):
                ls_name = getattr(ls_mod, "__name__", f"{mod_name}.layer_stack")
                self._patch_method(
                    ls_mod,
                    "layer_stack",
                    _wrap_layer_stack,
                    symbol=f"{ls_name}.layer_stack",
                    strict=strict,
                )
            for cls_name, factory in inner_specs:
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    continue
                self._patch_method(
                    cls,
                    "__call__",
                    factory,
                    symbol=f"{mod_name}.{cls_name}.__call__",
                    strict=strict,
                )
            for cls_name, op_name in _FINE_SUBLAYER_SPECS:
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    continue
                self._patch_method(
                    cls,
                    "__call__",
                    _make_fine_sublayer_factory(op_name),
                    symbol=f"{mod_name}.{cls_name}.__call__",
                    strict=strict,
                )

        # StructureModule & fine IPA seams (folding_multimer / folding).
        for mod_name in folding_module_names:
            if should_skip_candidate_module(mod_name):
                saw_explicit_api = True
                continue
            mod = safe_import_module(mod_name, allow_bindcraft=allow_bindcraft)
            if mod is None:
                continue
            sm_cls = getattr(mod, "StructureModule", None)
            if sm_cls is not None:
                self._patch_method(
                    sm_cls,
                    "__call__",
                    _wrap_structure_module_call,
                    symbol=f"{mod_name}.StructureModule.__call__",
                    strict=strict,
                )
            for cls_name, op_name in _FINE_FOLDING_SPECS:
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    continue
                self._patch_method(
                    cls,
                    "__call__",
                    _make_fine_sublayer_factory(op_name),
                    symbol=f"{mod_name}.{cls_name}.__call__",
                    strict=strict,
                )
        if saw_explicit_api:
            self._saw_explicit_api = True
        return saw_explicit_api

    def _patch_inner(self, *, strict: bool = False, allow_bindcraft: bool = False) -> PatchResult:
        with self._lock:
            already_active = self._active
            early = self._precheck_available(strict=strict)
            if early is not None:
                if already_active:
                    eff_src = current_patch_source()
                    self._mark_patch_source(eff_src)
                    PATCH_MANAGER.upgrade_plugin_source(self.name, eff_src)
                    return PatchResult(
                        self.name,
                        active=True,
                        reason="already_patched",
                        patched_symbols=tuple(self._patched_symbols),
                    )
                return early

            prev_count = len(self._patched_symbols)
            self._saw_explicit_api = False
            try:
                saw_explicit_api = bool(
                    self._apply_seams(strict=strict, allow_bindcraft=allow_bindcraft)
                ) or bool(self._saw_explicit_api)
            except Exception:
                if not already_active:
                    self.unpatch()
                raise
            if not self._patched_symbols:
                if saw_explicit_api:
                    return PatchResult(self.name, active=False, reason="explicit_api")
                msg = "no_target_symbols_found"
                if strict_mode(strict):
                    raise RuntimeError(f"ariax-formers[{self.name}] unavailable: {msg}")
                return PatchResult(self.name, active=False, reason=msg)
            self._active = True
            eff_src = current_patch_source()
            self._mark_patch_source(eff_src)
            PATCH_MANAGER.upgrade_plugin_source(self.name, eff_src)
            newly_patched = len(self._patched_symbols) > prev_count
            return PatchResult(
                self.name,
                active=True,
                reason="patched" if (not already_active or newly_patched) else "already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )

    def patch(self, *, strict: bool = False, allow_bindcraft: bool = False) -> PatchResult:
        with PATCH_MANAGER.install_guard(self.name) as entered:
            if not entered:
                return PatchResult(
                    self.name,
                    active=bool(self._active),
                    reason="already_patched" if self._active else "installing",
                    patched_symbols=tuple(self._patched_symbols),
                )
            return self._patch_inner(strict=strict, allow_bindcraft=allow_bindcraft)

    def unpatch(self) -> PatchResult:
        with self._lock:
            with _SHARED_SYMBOL_LOCK:
                for key, saved in reversed(list(self._saved.items())):
                    stack = _SHARED_SYMBOL_STACKS.get(key)
                    if not stack:
                        try:
                            if _live_static_attr(saved.target, saved.attr_name) is saved.installed_value:
                                if saved.had_own_attr:
                                    setattr(saved.target, saved.attr_name, saved.raw_value)
                                else:
                                    delattr(saved.target, saved.attr_name)
                        except Exception:
                            pass
                        continue
                    idx = None
                    for i in range(len(stack) - 1, -1, -1):
                        if stack[i].owner == self.name:
                            idx = i
                            break
                    if idx is None:
                        continue
                    if idx == len(stack) - 1:
                        entry = stack.pop()
                        try:
                            if _live_static_attr(entry.target, entry.attr_name) is entry.installed_value:
                                if entry.had_own_attr:
                                    setattr(entry.target, entry.attr_name, entry.raw_value)
                                else:
                                    delattr(entry.target, entry.attr_name)
                        except Exception:
                            pass
                        if not stack:
                            _SHARED_SYMBOL_STACKS.pop(key, None)
                    else:
                        # Out-of-order unpatch: transfer original pre-wrap value upward
                        # and rebuild surviving outer wrappers so the removed wrapper
                        # is never left captured in the live call chain.
                        removed = stack.pop(idx)
                        if stack[idx].raw_value is not removed.installed_value:
                            continue
                        stack[idx].had_own_attr = removed.had_own_attr
                        stack[idx].raw_value = removed.raw_value
                        next_saved = getattr(stack[idx].owner_plugin, "_saved", None)
                        if isinstance(next_saved, dict) and key in next_saved:
                            next_saved[key].had_own_attr = removed.had_own_attr
                            next_saved[key].raw_value = removed.raw_value
                        surviving = stack[idx:]
                        # An external replacement can also separate two surviving
                        # wrappers. Rebuilding across that gap would erase it.
                        if any(
                            outer.raw_value is not inner.installed_value
                            for inner, outer in zip(surviving, surviving[1:])
                        ):
                            continue
                        live = _live_static_attr(removed.target, removed.attr_name)
                        if (
                            live is stack[-1].installed_value
                            and all(
                                e.owner_plugin is not None and e.wrapper_factory is not None
                                for e in surviving
                            )
                        ):
                            rebuilt: list[tuple[_SharedSymbolEntry, bool, Any, Any]] = []
                            can_rebuild = True
                            prev_wrapped: Any = None
                            for step_i, e in enumerate(surviving):
                                if step_i == 0:
                                    step_had_own = removed.had_own_attr
                                    step_raw_val = removed.raw_value
                                    orig_callable = (
                                        (
                                            step_raw_val.__get__(None, removed.target)
                                            if isinstance(step_raw_val, (classmethod, staticmethod))
                                            else step_raw_val
                                        )
                                        if step_had_own
                                        else _resolve_mro_base_attr(removed.target, removed.attr_name)
                                    )
                                else:
                                    step_had_own = True
                                    step_raw_val = prev_wrapped
                                    orig_callable = prev_wrapped
                                if orig_callable is _MISSING or not callable(orig_callable):
                                    can_rebuild = False
                                    break
                                try:
                                    new_wrapped = e.owner_plugin._build_wrapped_attr(
                                        removed.target,
                                        removed.attr_name,
                                        orig_callable,
                                        e.wrapper_factory,
                                        strict=e.strict,
                                    )
                                except Exception:
                                    can_rebuild = False
                                    break
                                rebuilt.append((e, step_had_own, step_raw_val, new_wrapped))
                                prev_wrapped = new_wrapped
                            if can_rebuild and rebuilt:
                                for e, step_had_own, step_raw_val, new_wrapped in rebuilt:
                                    e.had_own_attr = step_had_own
                                    e.raw_value = step_raw_val
                                    e.installed_value = new_wrapped
                                    owner_saved = getattr(e.owner_plugin, "_saved", None)
                                    if isinstance(owner_saved, dict) and key in owner_saved:
                                        owner_saved[key].had_own_attr = step_had_own
                                        owner_saved[key].raw_value = step_raw_val
                                        owner_saved[key].installed_value = new_wrapped
                                try:
                                    setattr(removed.target, removed.attr_name, rebuilt[-1][3])
                                except Exception:
                                    pass
            self._saved.clear()
            self._patched_symbols.clear()
            self._active = False
            self._saw_explicit_api = False
            self._clear_patch_source()
        restore_run_model_instances(self.name)
        clear_af2_slab_caches()
        _reset_logged_reasons()
        return PatchResult(self.name, active=False, reason="unpatched")


__all__ = [
    "EXTRA_EMPTY_BATCH_KEY",
    "PAIR_STEPS_BATCH_KEY",
    "SLABS_BATCH_KEY",
    "Af2NativeBackend",
    "Af2PatchPlugin",
    "clear_af2_slab_caches",
    "default_af2_backend",
    "dispatch_af2_sublayer_op",
    "get_af2_native_dims_telemetry",
    "get_or_pack_model_slabs",
    "get_or_pack_pair_step_slabs",
    "is_module_available",
    "override_af2_backend",
    "reset_af2_native_dims_telemetry",
    "resolve_af2_sublayer_remat",
    "restore_run_model_instances",
    "safe_import_module",
    "wrap_jitted_apply",
]
