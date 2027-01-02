# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Per-fold bias hoisting cache & leak-free, negative-cached CUDA Graph runner.

Fixes the two core runtime issues behind slow eager denoising loops:
  1. :class:`PairBiasHoistCache`: caches hoisted ``[n_blocks, H, L, L]`` token
     pair biases (and optional E4M3 scales) AND ``[n_blocks, W, H, 32, 128]``
     atom pair biases across all 200 denoising steps using zero-sync
     ``(id, storage_ptr, data_ptr, _version, shape, stride, storage_offset,
     dtype, device, storage_nbytes)`` epoch keys paired with weakref liveness
     guards, owner-aware LRU eviction, and a configurable byte budget (zero ABA
     staleness, zero host syncs, zero graph-pool leaks).
  2. :class:`DiffusionGraphRunner`: replaces per-step recursive walks with a
     hardened capture/replay runner supporting ``run_method(...)``, explicit
     dynamic/static separation, nested conditioning tensor epoch tracking (never
     stale-replays when the same dict ``id`` replaces nested tensors or the
     allocator reuses a pointer), rollout generation invalidation, owned
     capture streams, completion-event / CUDA-sync retirement before destroying
     or evicting graphs, global ``WeakSet`` cleanup via
     :func:`clear_all_diffusion_graphs`, ``AFM_DIFFUSION_GRAPH=0`` kill switch,
     and O(1) negative caching.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
import functools
import inspect
import os
import sys
import threading
import types
from typing import Any, Callable, Iterator, Mapping, Sequence
import weakref

import torch

from ariax_formers.torch.weight_cache import _safe_version

_FALSE_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})
_DEFAULT_BIAS_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB cap
_VALID_ROLLOUT_MODES: frozenset[str] = frozenset({"1", "4", "8", "while"})

_CAPTURE_TLS = threading.local()
_HOIST_SCOPE_TLS = threading.local()
_HOIST_COLLECTOR_TLS = threading.local()
_MASK_ORACLE_TLS = threading.local()
_AMBIGUOUS_MASK = object()
_GLOBAL_REGISTRY_LOCK = threading.RLock()
_LIVE_DIFFUSION_GRAPH_RUNNERS: weakref.WeakSet["DiffusionGraphRunner"] = weakref.WeakSet()
_LIVE_BIAS_CACHES: weakref.WeakSet["PairBiasHoistCache"] = weakref.WeakSet()
_LIVE_ROLLOUT_GRAPHS: weakref.WeakSet["MultiStepRolloutGraph"] = weakref.WeakSet()
_GRAPH_CLEAR_HOOKS: list[Callable[[], None]] = []
_PARENT_SIG_CACHE_LOCK = threading.Lock()
_PARENT_SIG_CACHE: weakref.WeakKeyDictionary[Any, inspect.Signature] = weakref.WeakKeyDictionary()


def register_graph_clear_hook(fn: Callable[[], None]) -> Callable[[], None]:
    """Register a cleanup callback invoked by :func:`clear_all_diffusion_graphs`."""
    with _GLOBAL_REGISTRY_LOCK:
        if fn not in _GRAPH_CLEAR_HOOKS:
            _GRAPH_CLEAR_HOOKS.append(fn)
    return fn


def _step_fn_identity(step_fn: Callable[..., Any]) -> tuple[Any, ...]:
    if isinstance(step_fn, functools.partial):
        arg_ids = tuple(id(a) for a in step_fn.args[:1])
        fn_func = step_fn.func
        return (
            "partial",
            type(fn_func),
            getattr(fn_func, "__code__", None),
            getattr(fn_func, "__qualname__", None),
            arg_ids,
            len(step_fn.args),
            tuple(sorted(step_fn.keywords.keys())),
        )
    fn_self = getattr(step_fn, "__self__", None)
    fn_func = getattr(step_fn, "__func__", step_fn)
    return (
        "fn",
        type(step_fn),
        getattr(fn_func, "__code__", None),
        getattr(fn_func, "__qualname__", None),
        id(fn_self) if fn_self is not None else 0,
    )


def _finalize_retired_entry(entry: dict[str, Any]) -> None:
    """Explicitly reset a captured graph object and drop every owned buffer reference."""
    graph_obj = entry.get("graph")
    if graph_obj is not None:
        reset_fn = getattr(graph_obj, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass
    entry.clear()

_PARENT_Z_PARAM_NAMES: tuple[str, ...] = (
    "z_pair",
    "pair_z",
    "z_trunk",
    "z_inputs",
    "pair_rep",
    "pair_states",
    "z",
    "token_trans_bias",
)
_PARENT_EXTRA_BIAS_PARAM_NAMES: tuple[str, ...] = (
    "extra_attn_bias",
    "extra_bias",
    "attn_bias",
)


def _hoist_inference_env_enabled() -> bool:
    raw = os.environ.get("AFM_HOIST_INFERENCE_TENSORS", "1").strip().lower()
    return raw not in _FALSE_ENV_VALUES


def resolve_rollout_steps(raw: str | int | None = None) -> str:
    """Parse ``AFM_ROLLOUT_STEPS`` defensively into ``'1'``, ``'4'``, ``'8'``, or ``'while'``."""
    val = os.environ.get("AFM_ROLLOUT_STEPS", "1") if raw is None else str(raw)
    norm = val.strip().lower()
    if norm in _VALID_ROLLOUT_MODES:
        return norm
    return "1"


def _tensor_layout_contract(t: torch.Tensor) -> tuple[Any, ...]:
    return (
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        str(t.dtype),
        str(t.device),
    )


def _extra_bias_key_for_tensor(t: Any, *, allow_inference: bool) -> tuple[Any, ...] | None:
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return make_pair_epoch(t, allow_inference=allow_inference)
    if isinstance(t, (bool, int, float, str, bytes)):
        return ("scalar", type(t).__name__, t)
    return ("obj", id(t))


class ParentBiasHoistScope:
    """Thread-local parent ``DiffusionModule`` / ``AtomDiffusion`` hoist scope.

    Holds a strong reference to the persistent ``z_pair`` (and optional
    ``extra_bias``) ONLY for the duration of the parent call so inner
    ``DiffusionTransformer`` calls that rebuild ephemeral normalized/permuted
    ``z`` every step key :class:`PairBiasHoistCache` on ``z_pair`` instead of
    the dying ephemeral tensor. Strong references are cleared unconditionally
    on scope exit so zero memory is retained after the call returns.
    """

    __slots__ = (
        "parent_module_id",
        "z_pair",
        "z_pair_ref",
        "z_pair_data_ptr",
        "z_pair_storage_ptr",
        "z_pair_storage_nbytes",
        "z_pair_version",
        "z_pair_is_inference",
        "z_pair_shape",
        "z_pair_stride",
        "z_pair_dtype",
        "z_pair_device",
        "z_pair_storage_offset",
        "extra_bias",
        "extra_bias_epoch",
        "extra_bias_key",
        "allow_inference",
        "trusted_passthrough",
        "active",
        "z_pair_epoch",
        "scope_key",
    )

    def __init__(
        self,
        z_pair: torch.Tensor,
        *,
        parent_module_id: int,
        extra_bias: torch.Tensor | None = None,
        extra_bias_key: Any = None,
        allow_inference: bool = True,
        trusted_passthrough: bool | None = None,
    ) -> None:
        is_inf, ver = _safe_version(z_pair)
        s_ptr, s_nbytes = _tensor_storage_info(z_pair)
        self.parent_module_id = int(parent_module_id)
        self.z_pair: torch.Tensor | None = z_pair
        self.z_pair_ref = _tensor_alive_ref(z_pair)
        self.z_pair_data_ptr = int(z_pair.data_ptr())
        self.z_pair_storage_ptr = int(s_ptr)
        self.z_pair_storage_nbytes = int(s_nbytes)
        self.z_pair_version = None if (is_inf or ver is None) else int(ver)
        self.z_pair_is_inference = bool(is_inf)
        self.z_pair_shape = tuple(int(d) for d in z_pair.shape)
        self.z_pair_stride = tuple(int(s) for s in z_pair.stride())
        self.z_pair_dtype = str(z_pair.dtype)
        self.z_pair_device = str(z_pair.device)
        self.z_pair_storage_offset = int(z_pair.storage_offset())
        self.allow_inference = bool(allow_inference)
        self.trusted_passthrough: bool | None = (
            None if trusted_passthrough is None else bool(trusted_passthrough)
        )
        self.extra_bias: torch.Tensor | None = extra_bias if isinstance(extra_bias, torch.Tensor) else None
        self.extra_bias_epoch = (
            make_pair_epoch(self.extra_bias, allow_inference=self.allow_inference)
            if self.extra_bias is not None
            else None
        )
        if extra_bias_key is not None:
            self.extra_bias_key: Any = extra_bias_key
        elif self.extra_bias is not None:
            self.extra_bias_key = self.extra_bias_epoch
        else:
            self.extra_bias_key = None
        self.z_pair_epoch = make_pair_epoch(z_pair, allow_inference=self.allow_inference)
        ver_or_inf: Any = (
            ("inf", id(z_pair)) if self.z_pair_is_inference else self.z_pair_version
        )
        self.scope_key = (
            self.parent_module_id,
            self.z_pair_data_ptr,
            ver_or_inf,
            self.z_pair_shape,
            self.z_pair_dtype,
            self.z_pair_storage_offset,
            self.extra_bias_key,
        )
        self.active = self.z_pair_epoch is not None

    def is_valid(self) -> bool:
        if not self.active or self.z_pair is None:
            return False
        if torch.is_grad_enabled() or bool(self.z_pair.requires_grad):
            return False
        is_inf, ver = _safe_version(self.z_pair)
        if is_inf != self.z_pair_is_inference:
            return False
        if is_inf:
            if not self.allow_inference:
                return False
        elif self.z_pair_version is None or ver is None or int(ver) != self.z_pair_version:
            return False
        s_ptr, s_nbytes = _tensor_storage_info(self.z_pair)
        if (
            int(self.z_pair.data_ptr()) != self.z_pair_data_ptr
            or int(s_ptr) != self.z_pair_storage_ptr
            or int(s_nbytes) != self.z_pair_storage_nbytes
            or tuple(int(d) for d in self.z_pair.shape) != self.z_pair_shape
            or tuple(int(s) for s in self.z_pair.stride()) != self.z_pair_stride
            or str(self.z_pair.dtype) != self.z_pair_dtype
            or str(self.z_pair.device) != self.z_pair_device
            or int(self.z_pair.storage_offset()) != self.z_pair_storage_offset
        ):
            return False
        if self.extra_bias is not None:
            if bool(self.extra_bias.requires_grad):
                return False
            cur_eb_ep = make_pair_epoch(self.extra_bias, allow_inference=self.allow_inference)
            if cur_eb_ep is None or cur_eb_ep != self.extra_bias_epoch:
                return False
        return True

    def close(self) -> None:
        self.active = False
        self.z_pair = None
        self.extra_bias = None


def current_parent_hoist_scope() -> ParentBiasHoistScope | None:
    """Return the innermost active :class:`ParentBiasHoistScope` on this thread, if any."""
    stack = getattr(_HOIST_SCOPE_TLS, "stack", None)
    if not stack:
        return None
    return stack[-1]


@contextlib.contextmanager
def hoist_scope_context(
    z_pair: torch.Tensor | None,
    *,
    parent_module: Any | None = None,
    parent_module_id: int | None = None,
    extra_bias: torch.Tensor | None = None,
    extra_bias_key: Any = None,
    allow_inference: bool | None = None,
    trusted_passthrough: bool | None = None,
) -> Iterator[ParentBiasHoistScope | None]:
    """Push a parent-scope pair-bias hoist context for persistent ``z_pair``.

    Safely yields ``None`` (no scope pushed) when ``z_pair`` is missing,
    non-tensor, requires gradients, autograd is enabled, or ``z_pair`` is a
    versionless inference tensor while inference hoisting is disabled.
    """
    eff_allow_inf = _hoist_inference_env_enabled() if allow_inference is None else bool(allow_inference)
    if (
        not isinstance(z_pair, torch.Tensor)
        or torch.is_grad_enabled()
        or bool(z_pair.requires_grad)
    ):
        yield None
        return
    if isinstance(extra_bias, torch.Tensor) and bool(extra_bias.requires_grad):
        yield None
        return
    is_inf, ver = _safe_version(z_pair)
    if (is_inf and not eff_allow_inf) or (not is_inf and ver is None):
        yield None
        return
    eff_eb: torch.Tensor | None = extra_bias if isinstance(extra_bias, torch.Tensor) else None
    if eff_eb is not None and _extra_bias_key_for_tensor(eff_eb, allow_inference=eff_allow_inf) is None:
        yield None
        return
    pid = int(parent_module_id) if parent_module_id is not None else (id(parent_module) if parent_module is not None else 0)
    scope = ParentBiasHoistScope(
        z_pair,
        parent_module_id=pid,
        extra_bias=eff_eb,
        extra_bias_key=extra_bias_key,
        allow_inference=eff_allow_inf,
        trusted_passthrough=trusted_passthrough,
    )
    if not scope.active:
        scope.close()
        yield None
        return
    stack = getattr(_HOIST_SCOPE_TLS, "stack", None)
    if stack is None:
        stack = []
        _HOIST_SCOPE_TLS.stack = stack
    stack.append(scope)
    try:
        yield scope
    finally:
        try:
            if stack and stack[-1] is scope:
                stack.pop()
            elif scope in stack:
                stack.remove(scope)
        finally:
            scope.close()


def _get_cached_sig(fn: Any) -> inspect.Signature | None:
    if not callable(fn):
        return None
    with _PARENT_SIG_CACHE_LOCK:
        sig = _PARENT_SIG_CACHE.get(fn)
    if sig is not None:
        return sig
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    try:
        with _PARENT_SIG_CACHE_LOCK:
            _PARENT_SIG_CACHE[fn] = sig
    except TypeError:
        pass
    return sig


def resolve_parent_hoist_inputs(
    fn: Any,
    inst: Any | None,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Extract persistent ``(z_pair, extra_bias)`` from parent denoiser call args/kwargs.

    Uses cached signature binding so both keyword and positional calls work with
    zero tensor operations and zero mutations of ``args``/``kwargs``.
    """
    z_pair: torch.Tensor | None = None
    extra_bias: torch.Tensor | None = None

    def _from_mapping(mp: Mapping[str, Any], *, _depth: int = 0) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        zp: torch.Tensor | None = None
        eb: torch.Tensor | None = None
        for name in _PARENT_Z_PARAM_NAMES:
            cand = mp.get(name)
            if isinstance(cand, torch.Tensor) and cand.ndim >= 3:
                zp = cand
                break
        if zp is None:
            dc = mp.get("diffusion_conditioning")
            if isinstance(dc, Mapping):
                for key in ("token_trans_bias", *_PARENT_Z_PARAM_NAMES):
                    cand = dc.get(key)
                    if isinstance(cand, torch.Tensor) and cand.ndim >= 3:
                        zp = cand
                        break
        if zp is None:
            te = mp.get("trunk_embeddings")
            if isinstance(te, Mapping):
                for key in (*_PARENT_Z_PARAM_NAMES, "pair"):
                    cand = te.get(key)
                    if isinstance(cand, torch.Tensor) and cand.ndim >= 3:
                        zp = cand
                        break
        for name in _PARENT_EXTRA_BIAS_PARAM_NAMES:
            cand = mp.get(name)
            if isinstance(cand, torch.Tensor):
                eb = cand
                break
        if (zp is None or eb is None) and _depth == 0:
            nc = mp.get("network_condition_kwargs")
            if isinstance(nc, Mapping):
                zp_nc, eb_nc = _from_mapping(nc, _depth=1)
                if zp is None:
                    zp = zp_nc
                if eb is None:
                    eb = eb_nc
        return zp, eb

    z_pair, extra_bias = _from_mapping(kwargs)
    if z_pair is not None:
        return z_pair, extra_bias
    if args:
        sig = _get_cached_sig(fn)
        if sig is not None:
            if isinstance(fn, types.MethodType):
                wants_self = False
            elif (
                isinstance(fn, functools.partial)
                and inst is not None
                and fn.args
                and fn.args[0] is inst
            ):
                wants_self = False
            elif inst is not None:
                params = list(sig.parameters.values())
                wants_self = bool(
                    params
                    and params[0].kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                    and params[0].name in ("self", "cls")
                )
            else:
                wants_self = False
            try:
                bound = (
                    sig.bind_partial(inst, *args, **kwargs)
                    if wants_self
                    else sig.bind_partial(*args, **kwargs)
                )
                zp_b, eb_b = _from_mapping(bound.arguments)
                if z_pair is None:
                    z_pair = zp_b
                if extra_bias is None:
                    extra_bias = eb_b
            except TypeError:
                pass
    return z_pair, extra_bias


def _is_parent_scope_eligible(
    cache_key: str,
    z: torch.Tensor,
    scope_z_pair: torch.Tensor,
    *,
    allow_parent_scope: bool | None,
    trusted_passthrough: bool | None = None,
) -> bool:
    if allow_parent_scope is False:
        return False
    if str(cache_key).startswith(("atom_", "convert_atom_")):
        return False
    if not isinstance(z, torch.Tensor) or not isinstance(scope_z_pair, torch.Tensor):
        return False
    if z.ndim < 3 or scope_z_pair.ndim < 3:
        return False
    if bool(z.requires_grad) or bool(scope_z_pair.requires_grad):
        return False
    if z.device != scope_z_pair.device:
        return False
    z_sptr, _ = _tensor_storage_info(z)
    p_sptr, _ = _tensor_storage_info(scope_z_pair)
    same_storage = z_sptr != 0 and z_sptr == p_sptr
    if same_storage:
        z_inf, z_ver = _safe_version(z)
        p_inf, p_ver = _safe_version(scope_z_pair)
        if z_inf != p_inf:
            return False
        if not z_inf and (z_ver is None or p_ver is None or int(z_ver) != int(p_ver)):
            return False
    if allow_parent_scope is True:
        return True
    if trusted_passthrough is False and not same_storage:
        return False
    if z.ndim not in (3, 4) or scope_z_pair.ndim not in (3, 4):
        return False
    # Allow [L, L, C] vs [1, L, L, C] vs [B, L, L, C] broadcast-compatible leading dims.
    # Reject slicing a non-broadcast [B_p>1, L, L, C] parent down to [1, L, L, C].
    z_b = int(z.shape[0]) if z.ndim == 4 else 1
    p_b = int(scope_z_pair.shape[0]) if scope_z_pair.ndim == 4 else 1
    if p_b != z_b and p_b != 1:
        if not (z_b == 1 and scope_z_pair.ndim == 4 and int(scope_z_pair.stride(0)) == 0):
            return False
    z_tail = [int(d) for d in z.shape[-3:]]
    p_tail = [int(d) for d in scope_z_pair.shape[-3:]]
    # Allow exact [L, L, C] or channel-first [C, L, L] permutation of parent token pair.
    if z_tail == p_tail:
        return True
    if len(p_tail) == 3 and p_tail[0] == p_tail[1] and z_tail == [p_tail[2], p_tail[0], p_tail[1]]:
        return True
    if len(p_tail) == 3 and p_tail[1] == p_tail[2] and z_tail == [p_tail[1], p_tail[2], p_tail[0]]:
        return True
    return False


def can_share_batch_bias(
    bias: torch.Tensor | None,
    *,
    batch_size: int,
    timestep_keys: Sequence[Any] | None = None,
    mask_keys: Sequence[Any] | None = None,
    cond_keys: Sequence[Any] | None = None,
    max_bytes: int = _DEFAULT_BIAS_CACHE_MAX_BYTES,
) -> bool:
    """Return ``True`` when a single shared bias can broadcast across ``B=batch_size`` samples.

    Enforces the byte budget cap and verifies identical per-sample timestep,
    mask, and conditioning keys before permitting zero-replication broadcast.
    """
    if not isinstance(bias, torch.Tensor) or batch_size <= 1 or bias.ndim < 3:
        return False
    if _tensor_nbytes(bias) > max_bytes:
        return False
    if bias.ndim == 4:
        b0 = int(bias.shape[0])
        if b0 != 1 and not (b0 == int(batch_size) and int(bias.stride(0)) == 0):
            return False
    for seq in (timestep_keys, mask_keys, cond_keys):
        if seq is not None and len(seq) > 1:
            first = seq[0]
            if any(item != first for item in seq[1:]):
                return False
    return True


def diffusion_graph_enabled() -> bool:
    """Return ``True`` unless ``AFM_DIFFUSION_GRAPH`` is explicitly disabled."""
    raw = os.environ.get("AFM_DIFFUSION_GRAPH", "1").strip().lower()
    return raw not in _FALSE_ENV_VALUES


def is_in_diffusion_capture() -> bool:
    """Return ``True`` when the current thread is inside an outer graph capture/replay."""
    return int(getattr(_CAPTURE_TLS, "depth", 0)) > 0


@contextlib.contextmanager
def _diffusion_capture_guard() -> Iterator[None]:
    prev = int(getattr(_CAPTURE_TLS, "depth", 0))
    _CAPTURE_TLS.depth = prev + 1
    try:
        yield
    finally:
        _CAPTURE_TLS.depth = prev


class _CaptureMaskOracle:
    """Thread-local warmup->capture mask classification oracle for CUDA Graph capture.

    During eager Step 0 warmup (``mode='record'``), ops classify mask tensors
    normally and record ``(mod_id, shape, dtype) -> (sm_cls, all_same)``. During
    Step 1 CUDA Graph capture (``mode='lookup'``), ops reuse the recorded
    classification without calling ``.item()`` on stream-captured derived masks.
    Conflicting observations for the same key mark the entry ambiguous so lookup
    declines safely instead of guessing.
    """

    __slots__ = ("mode", "entries")

    def __init__(self, *, mode: str = "record") -> None:
        self.mode = mode
        self.entries: dict[tuple[int, tuple[int, ...], str], Any] = {}

    def record(
        self,
        mod_id: int,
        shape: Sequence[int],
        dtype: Any,
        sm_cls: str,
        all_same: bool | None = None,
    ) -> None:
        key = (int(mod_id), tuple(int(d) for d in shape), str(dtype))
        if sm_cls == "ambiguous":
            self.entries[key] = _AMBIGUOUS_MASK
            return
        val = (str(sm_cls), None if all_same is None else bool(all_same))
        prev = self.entries.get(key)
        if prev is None:
            self.entries[key] = val
        elif prev is not _AMBIGUOUS_MASK and prev != val:
            self.entries[key] = _AMBIGUOUS_MASK

    def lookup(
        self,
        mod_id: int,
        shape: Sequence[int],
        dtype: Any,
    ) -> tuple[str, bool | None] | None:
        key = (int(mod_id), tuple(int(d) for d in shape), str(dtype))
        val = self.entries.get(key)
        if val is None or val is _AMBIGUOUS_MASK:
            return None
        return val


@contextlib.contextmanager
def _capture_mask_oracle(
    oracle: _CaptureMaskOracle | None = None,
    *,
    mode: str = "record",
) -> Iterator[_CaptureMaskOracle]:
    cur = _CaptureMaskOracle(mode=mode) if oracle is None else oracle
    prev_oracle = getattr(_MASK_ORACLE_TLS, "oracle", None)
    prev_mode = cur.mode
    cur.mode = mode
    _MASK_ORACLE_TLS.oracle = cur
    try:
        yield cur
    finally:
        cur.mode = prev_mode
        _MASK_ORACLE_TLS.oracle = prev_oracle


def is_recording_capture_masks() -> bool:
    """Return whether this thread is recording masks for warmup or refresh."""
    oracle = getattr(_MASK_ORACLE_TLS, "oracle", None)
    return oracle is not None and oracle.mode == "record"


def record_capture_mask_classification(
    mod_id: int,
    shape: Sequence[int],
    dtype: Any,
    sm_cls: str,
    all_same: bool | None = None,
) -> None:
    """Record a mask classification into the active warmup oracle, if any."""
    oracle = getattr(_MASK_ORACLE_TLS, "oracle", None)
    if oracle is not None and oracle.mode == "record":
        oracle.record(mod_id, shape, dtype, sm_cls, all_same)


def lookup_capture_mask_classification(
    mod_id: int,
    shape: Sequence[int],
    dtype: Any,
) -> tuple[str, bool | None] | None:
    """Consult the active capture mask oracle during CUDA Graph capture."""
    oracle = getattr(_MASK_ORACLE_TLS, "oracle", None)
    if oracle is None:
        return None
    return oracle.lookup(mod_id, shape, dtype)


def _extract_fast_dyn_layout(
    dyn_tuple: tuple[Any, ...],
    dyn_kw_dict: dict[str, Any],
) -> tuple[Any, ...] | None:
    alias_slots: dict[tuple[Any, ...], int] = {}

    def _one(val: Any) -> tuple[Any, ...] | None:
        if isinstance(val, torch.Tensor):
            layout = (
                tuple(int(d) for d in val.shape),
                tuple(int(s) for s in val.stride()),
                int(val.storage_offset()),
                str(val.dtype),
                str(val.device),
                bool(val.requires_grad),
            )
            s_ptr, _ = _tensor_storage_info(val)
            akey = (s_ptr if s_ptr != 0 else id(val), int(val.storage_offset()), layout)
            slot = alias_slots.get(akey)
            if slot is None:
                slot = len(alias_slots)
                alias_slots[akey] = slot
            return ("t", layout, slot)
        if val is None or isinstance(val, (bool, int, float, str, bytes)):
            return ("s", type(val).__name__, val)
        return None

    a_sig: list[tuple[Any, ...]] = []
    for a in dyn_tuple:
        item = _one(a)
        if item is None:
            return None
        a_sig.append(item)
    kw_sig: list[tuple[str, tuple[Any, ...]]] = []
    for k, v in dyn_kw_dict.items():
        item = _one(v)
        if item is None:
            return None
        kw_sig.append((k, item))
    return (tuple(a_sig), tuple(kw_sig))


def _build_fast_ident_tree(obj: Any, *, _depth: int = 0) -> Any | None:
    if _depth > 4:
        return None
    if isinstance(obj, torch.Tensor):
        ref = _tensor_alive_ref(obj)
        if ref is None:
            return None
        return ("t", ref, int(obj.data_ptr()))
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return ("s", type(obj), obj)
    if isinstance(obj, dict):
        items: list[tuple[Any, Any]] = []
        for k, v in obj.items():
            sub = _build_fast_ident_tree(v, _depth=_depth + 1)
            if sub is None:
                return None
            items.append((k, sub))
        return ("d", len(items), tuple(items))
    if isinstance(obj, (list, tuple)):
        items_seq: list[Any] = []
        for v in obj:
            sub = _build_fast_ident_tree(v, _depth=_depth + 1)
            if sub is None:
                return None
            items_seq.append(sub)
        return ("seq", type(obj), len(items_seq), tuple(items_seq))
    return None


def _match_fast_ident_tree(obj: Any, spec: Any) -> bool:
    if spec is None:
        return False
    kind = spec[0]
    if kind == "t":
        if not isinstance(obj, torch.Tensor):
            return False
        return spec[1]() is obj and int(obj.data_ptr()) == spec[2]
    if kind == "s":
        return type(obj) is spec[1] and obj == spec[2]
    if kind == "d":
        if not isinstance(obj, dict) or len(obj) != spec[1]:
            return False
        for k, sub in spec[2]:
            if k not in obj or not _match_fast_ident_tree(obj[k], sub):
                return False
        return True
    if kind == "seq":
        if type(obj) is not spec[1] or len(obj) != spec[2]:
            return False
        for v, sub in zip(obj, spec[3]):
            if not _match_fast_ident_tree(v, sub):
                return False
        return True
    return False


def _current_exec_mode_key() -> tuple[Any, ...]:
    """Capture inference-mode and autocast state for CUDA Graph cache keys (zero sync)."""
    try:
        cuda_ac = bool(torch.is_autocast_enabled("cuda"))
    except TypeError:
        cuda_ac = bool(torch.is_autocast_enabled())
    try:
        cuda_dt: Any = str(torch.get_autocast_dtype("cuda"))
    except Exception:
        try:
            cuda_dt = str(torch.get_autocast_gpu_dtype())
        except Exception:
            cuda_dt = None
    try:
        cpu_ac = bool(torch.is_autocast_enabled("cpu"))
    except TypeError:
        cpu_ac = bool(torch.is_autocast_cpu_enabled())
    try:
        cpu_dt: Any = str(torch.get_autocast_dtype("cpu"))
    except Exception:
        try:
            cpu_dt = str(torch.get_autocast_cpu_dtype())
        except Exception:
            cpu_dt = None
    return (
        bool(torch.is_inference_mode_enabled()),
        cuda_ac,
        cuda_dt,
        cpu_ac,
        cpu_dt,
    )


def _collect_module_weight_state(
    module: Any,
) -> tuple[tuple[tuple[int, int, int, int | None, bool], ...] | None, tuple[torch.Tensor, ...]]:
    """Build a zero-sync descendant parameter/buffer signature and strong-ref tuple."""
    if module is None:
        return None, ()
    params_fn = getattr(module, "parameters", None)
    buffers_fn = getattr(module, "buffers", None)
    if not callable(params_fn) and not callable(buffers_fn):
        return None, ()
    sig: list[tuple[int, int, int, int | None, bool]] = []
    tensors: list[torch.Tensor] = []
    seen_ids: set[int] = set()
    try:
        if callable(params_fn):
            for p in params_fn():
                if not isinstance(p, torch.Tensor):
                    continue
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                is_inf, ver = _safe_version(p)
                s_ptr, _ = _tensor_storage_info(p)
                sig.append((pid, int(p.data_ptr()), int(s_ptr), None if (is_inf or ver is None) else int(ver), bool(is_inf)))
                tensors.append(p)
        if callable(buffers_fn):
            for b in buffers_fn():
                if not isinstance(b, torch.Tensor):
                    continue
                bid = id(b)
                if bid in seen_ids:
                    continue
                seen_ids.add(bid)
                is_inf, ver = _safe_version(b)
                s_ptr, _ = _tensor_storage_info(b)
                sig.append((bid, int(b.data_ptr()), int(s_ptr), None if (is_inf or ver is None) else int(ver), bool(is_inf)))
                tensors.append(b)
    except Exception:
        return None, ()
    return tuple(sig), tuple(tensors)


def _collect_cached_slabs_for_module(module: Any) -> tuple[torch.Tensor, ...]:
    """Collect strong refs to cached slab tensors owned by *module* or its descendants."""
    if module is None:
        return ()
    modules_fn = getattr(module, "modules", None)
    if not callable(modules_fn):
        return ()
    try:
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE
    except Exception:
        return ()
    try:
        descendants = list(modules_fn())
    except Exception:
        return ()
    slabs: list[torch.Tensor] = []
    seen_ids: set[int] = set()
    try:
        with GLOBAL_TORCH_SLAB_CACHE._lock:
            store = GLOBAL_TORCH_SLAB_CACHE._store
            for sub in descendants:
                bucket = store.get(sub)
                if not bucket:
                    continue
                for cached_entry in bucket.values():
                    sl = getattr(cached_entry, "slab", None)
                    if isinstance(sl, torch.Tensor) and id(sl) not in seen_ids:
                        seen_ids.add(id(sl))
                        slabs.append(sl)
    except Exception:
        return tuple(slabs)
    return tuple(slabs)


def _tensor_storage_info(t: torch.Tensor) -> tuple[int, int]:
    try:
        st = t.untyped_storage()
        return int(st.data_ptr()), int(st.nbytes())
    except Exception:
        try:
            return int(t.data_ptr()), int(t.numel() * t.element_size())
        except Exception:
            return 0, 0


def make_pair_epoch(
    t: torch.Tensor | None,
    *,
    allow_inference: bool = False,
) -> tuple[Any, ...] | None:
    """Build a zero-sync immutable version epoch key for *t*.

    Returns ``None`` if *t* is ``None`` or is a versionless non-inference tensor.
    When *allow_inference* is ``True``, callers assert the ``InferenceTensor`` is
    immutable for its lifetime within a rollout (because inference tensors are
    versionless and do not increment ``_version`` on in-place mutation). Keys on
    ``(id(t), data_ptr, storage_ptr, storage_nbytes, shape, stride, storage_offset,
    dtype, device, "inference")`` paired with weakref GC eviction for ABA safety.
    Diffusion conditioning call sites gate this via ``AFM_HOIST_INFERENCE_TENSORS``
    (default ``1``; set ``0`` to force bypass).
    """
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor or None for pair epoch, got {type(t).__name__}")
    is_inf, ver = _safe_version(t)
    if is_inf:
        if not allow_inference:
            return None
        s_ptr, s_nbytes = _tensor_storage_info(t)
        return (
            id(t),
            int(t.data_ptr()),
            s_ptr,
            s_nbytes,
            tuple(int(d) for d in t.shape),
            tuple(int(s) for s in t.stride()),
            int(t.storage_offset()),
            str(t.dtype),
            str(t.device),
            "inference",
        )
    if ver is None:
        return None
    s_ptr, s_nbytes = _tensor_storage_info(t)
    return (
        int(t.data_ptr()),
        int(ver),
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        int(t.storage_offset()),
        str(t.dtype),
        str(t.device),
        s_ptr,
        s_nbytes,
        id(t),
    )


def _make_generation_epoch(t: torch.Tensor, generation: Any) -> tuple[Any, ...]:
    """Build a pointer/storage/layout epoch paired with an explicit immutable *generation*."""
    s_ptr, s_nbytes = _tensor_storage_info(t)
    is_inf, ver = _safe_version(t)
    return (
        "gen",
        generation,
        int(t.data_ptr()),
        None if (is_inf or ver is None) else int(ver),
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        int(t.storage_offset()),
        str(t.dtype),
        str(t.device),
        s_ptr,
        s_nbytes,
        id(t),
    )


def _tensor_alive_ref(
    t: torch.Tensor | None,
    callback: Callable[[weakref.ReferenceType[Any]], Any] | None = None,
) -> weakref.ReferenceType[Any] | None:
    if t is None:
        return None
    try:
        return weakref.ref(t, callback) if callback is not None else weakref.ref(t)
    except TypeError:
        base = getattr(t, "_base", None)
        if isinstance(base, torch.Tensor):
            try:
                return weakref.ref(base, callback) if callback is not None else weakref.ref(base)
            except TypeError:
                return None
        return None


def _tensor_nbytes(t: torch.Tensor) -> int:
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


def _entry_nbytes(obj: Any) -> int:
    """Sum unique ``untyped_storage().nbytes()`` across all tensor leaves in *obj*."""
    seen: set[int] = set()
    total = 0

    def _walk(x: Any) -> None:
        nonlocal total
        if isinstance(x, torch.Tensor):
            s_ptr, s_nb = _tensor_storage_info(x)
            key = s_ptr if s_ptr != 0 else id(x)
            if key not in seen:
                seen.add(key)
                total += max(0, int(s_nb))
        elif isinstance(x, (tuple, list)):
            for item in x:
                _walk(item)
        elif isinstance(x, dict):
            for v in x.values():
                _walk(v)

    _walk(obj)
    return total


def _tree_tensor_bytes(obj: Any) -> int:
    total = 0
    if isinstance(obj, torch.Tensor):
        return _tensor_nbytes(obj)
    if isinstance(obj, (tuple, list)):
        for x in obj:
            total += _tree_tensor_bytes(x)
    elif isinstance(obj, dict):
        for v in obj.values():
            total += _tree_tensor_bytes(v)
    return total


def _is_cuda_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _sync_cuda_device(dev: Any | None = None) -> None:
    try:
        if torch.cuda.is_available():
            if dev is not None:
                torch.cuda.synchronize(dev)
            else:
                torch.cuda.synchronize()
    except Exception:
        pass


def _is_cuda_runtime_error(exc: BaseException) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    return (
        "cuda error" in msg
        or "device-side assert" in msg
        or "illegal memory access" in msg
        or "cublas" in msg
        or "unspecified launch failure" in msg
    )


def _kw_value_sig(val: Any) -> tuple[Any, ...]:
    """Produce a hashable, non-failing signature for static kwargs including ``to_keys``."""
    sig, _, _, _ = _inspect_tree(val, is_static=True, rollout_gen=0)
    return sig


class _HoistAccessCollector:
    """Collects ``PairBiasHoistCache`` lookups during graph capture or refresh."""

    __slots__ = ("records", "by_match", "_counts", "_seen_val_ids")

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.by_match: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._counts: dict[tuple[Any, ...], int] = {}
        self._seen_val_ids: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def record(
        self,
        cache: "PairBiasHoistCache",
        owner_key: Any,
        slot_key: tuple[Any, ...],
        base_match_key: tuple[Any, ...],
        value: Any,
        *,
        is_hit: bool,
    ) -> None:
        dedup_key = (base_match_key, id(value))
        match_key = self._seen_val_ids.get(dedup_key)
        if match_key is None:
            occ = self._counts.get(base_match_key, 0)
            self._counts[base_match_key] = occ + 1
            match_key = (*base_match_key, occ)
            self._seen_val_ids[dedup_key] = match_key
        try:
            cache_ref: weakref.ReferenceType[Any] | None = weakref.ref(cache)
        except TypeError:
            cache_ref = None
        try:
            owner_ref: weakref.ReferenceType[Any] | None = weakref.ref(owner_key)
        except TypeError:
            owner_ref = None
        rec = {
            "cache_ref": cache_ref,
            "owner_ref": owner_ref,
            "slot_key": slot_key,
            "match_key": match_key,
            "value": value,
            "is_hit": bool(is_hit),
        }
        prev = self.by_match.get(match_key)
        if prev is not None:
            prev.update(rec)
        else:
            self.by_match[match_key] = rec
            self.records.append(rec)


@contextlib.contextmanager
def _hoist_access_collector() -> Iterator[_HoistAccessCollector]:
    collector = _HoistAccessCollector()
    prev = getattr(_HOIST_COLLECTOR_TLS, "collector", None)
    _HOIST_COLLECTOR_TLS.collector = collector
    try:
        yield collector
    finally:
        _HOIST_COLLECTOR_TLS.collector = prev


def _inspect_tree(
    val: Any,
    *,
    is_static: bool,
    rollout_gen: int,
    allow_versionless_static: bool = False,
    semi_static: bool = False,
    alias_slots: dict[tuple[Any, ...], int] | None = None,
    bad_leaf_out: list[tuple[str, str]] | None = None,
    root_path: str = "",
) -> tuple[tuple[Any, ...], list[tuple[weakref.ReferenceType[Any] | None, tuple[Any, ...]]], list[torch.Tensor], bool]:
    """Recursively encode args/kwargs/dicts/partials and collect static tensor epochs.

    Returns ``(signature, static_ref_epochs, static_tensors, ok)``.
    Setting ``ok=False`` signals cycles or unknown mutable Python objects (caller
    must fall back to eager execution rather than risking stale capture replay).
    """
    static_ref_epochs: list[tuple[weakref.ReferenceType[Any] | None, tuple[Any, ...]]] = []
    static_tensors: list[torch.Tensor] = []
    active_ids: set[int] = set()
    dyn_aliases = alias_slots if alias_slots is not None else {}
    ok = True

    def _record_bad(path: str, tname: str) -> None:
        nonlocal ok
        ok = False
        if bad_leaf_out is not None and len(bad_leaf_out) < 8:
            bad_leaf_out.append((path or "<root>", tname))

    def _walk(node: Any, path: str) -> tuple[Any, ...]:
        if node is None or isinstance(node, (bool, int, float, str, bytes)):
            return ("scalar", type(node).__name__, node)
        if isinstance(node, torch.Tensor):
            if semi_static:
                return (
                    "semi_static_tensor",
                    (
                        tuple(int(d) for d in node.shape),
                        tuple(int(s) for s in node.stride()),
                        str(node.dtype),
                        str(node.device),
                        bool(node.requires_grad),
                    ),
                )
            layout = (
                tuple(int(d) for d in node.shape),
                tuple(int(s) for s in node.stride()),
                int(node.storage_offset()),
                str(node.dtype),
                str(node.device),
                bool(node.requires_grad),
            )
            if not is_static:
                s_ptr, _ = _tensor_storage_info(node)
                akey = (s_ptr if s_ptr != 0 else id(node), int(node.storage_offset()), layout)
                slot = dyn_aliases.get(akey)
                if slot is None:
                    slot = len(dyn_aliases)
                    dyn_aliases[akey] = slot
                return ("dyn_tensor", layout, slot)
            is_inf, ver = _safe_version(node)
            if (is_inf or ver is None) and not allow_versionless_static:
                _record_bad(path, "InferenceTensor")
                return ("inf_tensor", layout, id(node))
            s_ptr, s_nb = _tensor_storage_info(node)
            epoch = (
                "static_tensor",
                layout,
                int(node.data_ptr()),
                s_ptr,
                s_nb,
                id(node),
                None if (is_inf or ver is None) else int(ver),
                int(rollout_gen),
            )
            static_ref_epochs.append((_tensor_alive_ref(node), epoch))
            static_tensors.append(node)
            return epoch
        oid = id(node)
        if isinstance(node, functools.partial):
            if oid in active_ids:
                _record_bad(path, "cycle:partial")
                return ("cycle", "partial")
            active_ids.add(oid)
            try:
                kw_items = tuple(
                    (str(k), _walk(node.keywords[k], f"{path}.kw[{k!r}]" if path else f"kw[{k!r}]"))
                    for k in sorted(node.keywords.keys())
                )
                arg_items = tuple(
                    _walk(a, f"{path}.args[{idx}]" if path else f"args[{idx}]")
                    for idx, a in enumerate(node.args)
                )
                fn_id = (getattr(node.func, "__qualname__", ""), id(node.func))
                return ("partial", fn_id, arg_items, kw_items)
            finally:
                active_ids.remove(oid)
        if isinstance(node, dict):
            if oid in active_ids:
                _record_bad(path, "cycle:dict")
                return ("cycle", "dict")
            active_ids.add(oid)
            try:
                # Recursively encode keys and values so mutating/replacing a nested
                # tensor inside the SAME dict id ALWAYS changes the capture key!
                items: list[tuple[Any, Any]] = []
                for k in sorted(node.keys(), key=lambda x: (type(x).__name__, str(x))):
                    child_path = f"{path}[{k!r}]" if path else f"[{k!r}]"
                    if not isinstance(k, (str, int, float, bool, type(None), tuple)):
                        _record_bad(child_path, f"dict_key:{type(k).__name__}")
                        return ("unknown_dict_key", type(k).__name__)
                    items.append((k, _walk(node[k], child_path)))
                return ("dict", tuple(items))
            finally:
                active_ids.remove(oid)
        if isinstance(node, (list, tuple)):
            if oid in active_ids:
                _record_bad(path, f"cycle:{type(node).__name__}")
                return ("cycle", type(node).__name__)
            active_ids.add(oid)
            try:
                return (
                    type(node).__name__,
                    tuple(
                        _walk(x, f"{path}[{idx}]" if path else f"[{idx}]")
                        for idx, x in enumerate(node)
                    ),
                )
            finally:
                active_ids.remove(oid)
        if callable(node):
            return ("callable", type(node).__name__, getattr(node, "__qualname__", ""), id(node))
        # Unknown mutable Python object -> force safe eager fallback.
        _record_bad(path, type(node).__name__)
        return ("unknown_obj", type(node).__name__, id(node))

    sig = _walk(val, root_path)
    return sig, static_ref_epochs, static_tensors, ok


def _clone_tree(obj: Any) -> tuple[Any, int]:
    """Deep-clone tensor leaves in *obj*, returning ``(cloned_obj, cloned_bytes)``."""
    cloned_bytes = 0

    def _walk(x: Any) -> Any:
        nonlocal cloned_bytes
        if isinstance(x, torch.Tensor):
            cloned_bytes += _tensor_nbytes(x)
            return x.clone()
        if isinstance(x, tuple):
            return tuple(_walk(i) for i in x)
        if isinstance(x, list):
            return [_walk(i) for i in x]
        if isinstance(x, dict):
            return {k: _walk(v) for k, v in x.items()}
        return x

    return _walk(obj), cloned_bytes


def _clone_owned_static_tree(obj: Any, memo: dict[int, torch.Tensor] | None = None) -> Any:
    """Clone static tensor leaves into owned contiguous buffers (preserving aliases & partials)."""
    if memo is None:
        memo = {}
    if isinstance(obj, torch.Tensor):
        oid = id(obj)
        existing = memo.get(oid)
        if existing is not None:
            return existing
        buf = obj.detach().clone()
        memo[oid] = buf
        return buf
    if isinstance(obj, functools.partial):
        new_args = tuple(_clone_owned_static_tree(a, memo) for a in obj.args)
        new_kw = {k: _clone_owned_static_tree(v, memo) for k, v in obj.keywords.items()}
        return functools.partial(obj.func, *new_args, **new_kw)
    if isinstance(obj, tuple):
        return tuple(_clone_owned_static_tree(x, memo) for x in obj)
    if isinstance(obj, list):
        return [_clone_owned_static_tree(x, memo) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_owned_static_tree(v, memo) for k, v in obj.items()}
    return obj


def _alloc_dynamic_buffers(
    dyn_args: tuple[Any, ...],
    dyn_kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any], list[tuple[torch.Tensor, Any]], bool]:
    """Allocate owned static-address buffers for dynamic leaves, preserving exact aliases.

    Returns ``(buf_args, buf_kwargs, copy_pairs, ok)``. Each element of
    ``copy_pairs`` is ``(dst_buf, path)`` where ``path`` locates the source leaf
    in ``(dyn_args, dyn_kwargs)`` for zero-walk copy on replay.
    """
    alias_by_key: dict[tuple[Any, ...], torch.Tensor] = {}
    copy_pairs: list[tuple[torch.Tensor, tuple[Any, ...]]] = []
    ok = True

    def _alias_key(t: torch.Tensor) -> tuple[Any, ...]:
        s_ptr, _ = _tensor_storage_info(t)
        return (
            s_ptr if s_ptr != 0 else id(t),
            int(t.storage_offset()),
            tuple(int(d) for d in t.shape),
            tuple(int(s) for s in t.stride()),
            str(t.dtype),
            str(t.device),
        )

    def _walk(node: Any, path: tuple[Any, ...]) -> Any:
        nonlocal ok
        if isinstance(node, torch.Tensor):
            akey = _alias_key(node)
            existing = alias_by_key.get(akey)
            if existing is not None:
                return existing
            buf = node.detach().clone().contiguous() if not node.is_contiguous() else node.detach().clone()
            alias_by_key[akey] = buf
            copy_pairs.append((buf, path))
            return buf
        if isinstance(node, functools.partial):
            new_args = tuple(_walk(x, (*path, ("pa", idx))) for idx, x in enumerate(node.args))
            new_kw = {
                k: _walk(node.keywords[k], (*path, ("pk", k)))
                for k in sorted(node.keywords.keys(), key=lambda x: (type(x).__name__, str(x)))
            }
            return functools.partial(node.func, *new_args, **new_kw)
        if isinstance(node, tuple):
            return tuple(_walk(x, (*path, ("i", idx))) for idx, x in enumerate(node))
        if isinstance(node, list):
            return [_walk(x, (*path, ("i", idx))) for idx, x in enumerate(node)]
        if isinstance(node, dict):
            return {k: _walk(node[k], (*path, ("k", k))) for k in sorted(node.keys(), key=lambda x: str(x))}
        return node

    buf_args = _walk(dyn_args, ("a",))
    buf_kw = _walk(dyn_kwargs, ("kw",))
    return buf_args, buf_kw, copy_pairs, ok


def _resolve_path(root_args: tuple[Any, ...], root_kw: dict[str, Any], path: tuple[Any, ...]) -> Any:
    cur: Any = root_args if path[0] == "a" else root_kw
    for kind, key in path[1:]:
        if kind in ("i", "k"):
            cur = cur[key]
        elif kind == "pa":
            cur = cur.args[key]
        elif kind == "pk":
            cur = cur.keywords[key]
    return cur


def _copy_dynamic_pairs(
    copy_pairs: Sequence[tuple[torch.Tensor, tuple[Any, ...]]],
    dyn_args: tuple[Any, ...],
    dyn_kwargs: dict[str, Any],
) -> int:
    total = 0
    for dst, path in copy_pairs:
        src = _resolve_path(dyn_args, dyn_kwargs, path)
        if isinstance(src, torch.Tensor):
            dst.copy_(src)
            total += _tensor_nbytes(dst)
    return total


def _copy_tensor_leaves(dst: Any, src: Any) -> None:
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, (tuple, list)) and isinstance(src, (tuple, list)):
        for d_i, s_i in zip(dst, src):
            _copy_tensor_leaves(d_i, s_i)
    elif isinstance(dst, dict) and isinstance(src, dict):
        for k in dst.keys():
            if k in src:
                _copy_tensor_leaves(dst[k], src[k])


def _tensor_leaves_compatible(dst: Any, src: Any) -> bool:
    if isinstance(dst, torch.Tensor) or isinstance(src, torch.Tensor):
        return (
            isinstance(dst, torch.Tensor)
            and isinstance(src, torch.Tensor)
            and dst.shape == src.shape
            and dst.dtype == src.dtype
            and dst.device == src.device
        )
    if isinstance(dst, (tuple, list)) and type(dst) is type(src):
        return len(dst) == len(src) and all(_tensor_leaves_compatible(d, s) for d, s in zip(dst, src))
    if isinstance(dst, dict) and isinstance(src, dict):
        return set(dst.keys()) == set(src.keys()) and all(
            _tensor_leaves_compatible(dst[k], src[k]) for k in dst.keys()
        )
    return dst == src


def _copy_tensor_leaves_checked(dst: Any, src: Any) -> bool:
    if not _tensor_leaves_compatible(dst, src):
        return False
    _copy_tensor_leaves(dst, src)
    return True


def _alloc_semi_static_buffers(
    semi_kwargs: dict[str, Any],
    *,
    rollout_gen: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Allocate independent static-address buffers for every semi-static tensor leaf."""
    slots: list[dict[str, Any]] = []

    def _walk(node: Any, path: tuple[Any, ...]) -> Any:
        if isinstance(node, torch.Tensor):
            buf = node.detach().clone().contiguous() if not node.is_contiguous() else node.detach().clone()
            is_inf, ver = _safe_version(node)
            s_ptr, _ = _tensor_storage_info(node)
            slots.append(
                {
                    "dst": buf,
                    "path": path,
                    "last_ref": _tensor_alive_ref(node),
                    "last_data_ptr": int(node.data_ptr()),
                    "last_storage_ptr": int(s_ptr),
                    "last_ver": None if (is_inf or ver is None) else int(ver),
                    "is_inf": bool(is_inf),
                    "last_rollout_gen": int(rollout_gen),
                }
            )
            return buf
        if isinstance(node, functools.partial):
            new_args = tuple(_walk(x, (*path, ("pa", idx))) for idx, x in enumerate(node.args))
            new_kw = {
                k: _walk(node.keywords[k], (*path, ("pk", k)))
                for k in sorted(node.keywords.keys(), key=lambda x: (type(x).__name__, str(x)))
            }
            return functools.partial(node.func, *new_args, **new_kw)
        if isinstance(node, tuple):
            return tuple(_walk(x, (*path, ("i", idx))) for idx, x in enumerate(node))
        if isinstance(node, list):
            return [_walk(x, (*path, ("i", idx))) for idx, x in enumerate(node)]
        if isinstance(node, dict):
            return {k: _walk(node[k], (*path, ("k", k))) for k in sorted(node.keys(), key=lambda x: (type(x).__name__, str(x)))}
        return node

    with torch.inference_mode(False), torch.no_grad():
        buf_kw = _walk(semi_kwargs, ("kw",))
    return buf_kw, slots


def _sync_semi_static_slots(
    slots: Sequence[dict[str, Any]],
    semi_kwargs: dict[str, Any],
    *,
    allow_inference_semi_static: bool = True,
    rollout_gen: int = 0,
) -> tuple[int, int, int]:
    """Conditionally copy changed semi-static leaves; returns ``(copy_calls, copy_bytes, skip_hits)``."""
    copy_calls = 0
    copy_bytes = 0
    skip_hits = 0
    empty_args: tuple[Any, ...] = ()
    for slot in slots:
        src = _resolve_path(empty_args, semi_kwargs, slot["path"])
        if not isinstance(src, torch.Tensor):
            continue
        is_inf, ver = _safe_version(src)
        cur_ptr = int(src.data_ptr())
        cur_sptr, _ = _tensor_storage_info(src)
        last_ref = slot["last_ref"]
        same_obj = last_ref is not None and last_ref() is src
        cur_ver = None if (is_inf or ver is None) else int(ver)
        unchanged = (
            same_obj
            and cur_ptr == slot["last_data_ptr"]
            and cur_sptr == slot["last_storage_ptr"]
            and bool(is_inf) == bool(slot["is_inf"])
            and (
                (allow_inference_semi_static and int(rollout_gen) == int(slot.get("last_rollout_gen", 0)))
                if is_inf
                else (cur_ver is not None and cur_ver == slot["last_ver"])
            )
        )
        if unchanged:
            skip_hits += 1
            continue
        dst: torch.Tensor = slot["dst"]
        dst.copy_(src)
        slot["last_ref"] = _tensor_alive_ref(src)
        slot["last_data_ptr"] = cur_ptr
        slot["last_storage_ptr"] = cur_sptr
        slot["last_ver"] = cur_ver
        slot["is_inf"] = bool(is_inf)
        slot["last_rollout_gen"] = int(rollout_gen)
        copy_calls += 1
        copy_bytes += _tensor_nbytes(dst)
    return copy_calls, copy_bytes, skip_hits


class _FallbackOwner:
    """Placeholder weakref anchor when caller passes ``owner=None``."""


class _BiasCacheEntry:
    __slots__ = ("value", "src_refs", "epochs", "nbytes", "owner_ref", "slot_key", "seq", "uid")

    def __init__(
        self,
        value: Any,
        src_refs: tuple[weakref.ReferenceType[Any] | None, ...],
        epochs: tuple[tuple[Any, ...] | None, ...],
        nbytes: int,
        owner_ref: weakref.ReferenceType[Any] | None,
        slot_key: tuple[Any, ...],
        seq: int,
        uid: int,
    ) -> None:
        self.value = value
        self.src_refs = src_refs
        self.epochs = epochs
        self.nbytes = max(0, int(nbytes))
        self.owner_ref = owner_ref
        self.slot_key = slot_key
        self.seq = int(seq)
        self.uid = int(uid)

    def matches(self, epochs: tuple[tuple[Any, ...] | None, ...]) -> bool:
        if self.epochs != epochs:
            return False
        for ref, ep in zip(self.src_refs, epochs):
            if ep is not None:
                if ref is None or ref() is None:
                    return False
        return True


class PairBiasHoistCache:
    """Weakref/version-keyed per-fold cache for token & atom pair biases.

    Zero host syncs (never calls ``.item()``, ``.cpu()``, or tensor hashing).
    Enforces both per-owner LRU entry count and a configurable byte budget
    (default 512 MiB; entries exceeding the budget run uncached) so large
    ``[D, H, L, L]`` bias tensors cannot exhaust VRAM.
    """

    def __init__(
        self,
        *,
        max_entries: int = 16,
        max_bytes: int = _DEFAULT_BIAS_CACHE_MAX_BYTES,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = max(0, int(max_bytes))
        self._lock = threading.RLock()
        self._by_owner: weakref.WeakKeyDictionary[Any, OrderedDict[tuple[Any, ...], _BiasCacheEntry]] = (
            weakref.WeakKeyDictionary()
        )
        self._keyed_entries: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()
        self._default_owner = _FallbackOwner()
        self._seq = 0
        self._hits = 0
        self._misses = 0
        self._parent_scope_hits = 0
        self._parent_scope_misses = 0
        self._invalidations = 0
        self._evictions = 0
        self._miss_reasons: dict[str, int] = {}
        self._source_layout_counts: dict[str, int] = {}
        with _GLOBAL_REGISTRY_LOCK:
            _LIVE_BIAS_CACHES.add(self)

    def _record_miss_locked(self, reason: str) -> None:
        self._misses += 1
        self._miss_reasons[reason] = self._miss_reasons.get(reason, 0) + 1

    def _record_source_layout_locked(self, source_layout: int | None) -> None:
        if source_layout is None:
            return
        k = str(int(source_layout))
        self._source_layout_counts[k] = self._source_layout_counts.get(k, 0) + 1

    def _evict_on_src_gc(
        self,
        owner_ref: weakref.ReferenceType[Any] | None,
        slot_key: tuple[Any, ...],
        entry_uid: int,
    ) -> None:
        if owner_ref is None:
            return
        owner_obj = owner_ref()
        if owner_obj is None:
            return
        with self._lock:
            bucket = self._by_owner.get(owner_obj)
            if bucket is None:
                return
            cur = bucket.get(slot_key)
            if cur is not None and cur.uid == entry_uid:
                bucket.pop(slot_key, None)
                self._evictions += 1
                if not bucket:
                    self._by_owner.pop(owner_obj, None)

    def _resolve_owner(self, owner: Any | None) -> Any:
        if owner is None:
            return self._default_owner
        try:
            weakref.ref(owner)
            return owner
        except TypeError:
            return self._default_owner

    def _live_bytes_locked(self) -> int:
        total = 0
        for bucket in self._by_owner.values():
            for entry in bucket.values():
                total += entry.nbytes
        for _, nb in self._keyed_entries.values():
            total += nb
        return total

    def _evict_to_budget_locked(self, *, extra_bytes: int = 0) -> None:
        if self._max_bytes <= 0:
            self._by_owner.clear()
            self._keyed_entries.clear()
            return
        while self._live_bytes_locked() + extra_bytes > self._max_bytes:
            # Find globally oldest entry across owner buckets & keyed entries.
            oldest_seq: int | None = None
            oldest_owner: Any = None
            oldest_slot: tuple[Any, ...] | None = None
            for owner_obj, bucket in list(self._by_owner.items()):
                if not bucket:
                    self._by_owner.pop(owner_obj, None)
                    continue
                slot_k, entry = next(iter(bucket.items()))
                if oldest_seq is None or entry.seq < oldest_seq:
                    oldest_seq = entry.seq
                    oldest_owner = owner_obj
                    oldest_slot = slot_k
            if oldest_owner is not None and oldest_slot is not None:
                bucket = self._by_owner.get(oldest_owner)
                if bucket is not None:
                    bucket.pop(oldest_slot, None)
                    self._evictions += 1
                    if not bucket:
                        self._by_owner.pop(oldest_owner, None)
                continue
            if self._keyed_entries:
                self._keyed_entries.popitem(last=False)
                self._evictions += 1
                continue
            break

    def get_or_compute(
        self,
        owner: Any | None,
        cache_key: str,
        z: torch.Tensor,
        compute_fn: Callable[[], Any],
        *,
        extra_attn_bias: torch.Tensor | None = None,
        seq_mask: torch.Tensor | None = None,
        slab: torch.Tensor | None = None,
        extra_sources: Sequence[torch.Tensor] | None = None,
        use_e4m3: bool = False,
        n_blocks: int = 0,
        h_s: int = 0,
        generation: Any = None,
        allow_inference: bool = False,
        source_layout: int | None = None,
        allow_parent_scope: bool | None = None,
    ) -> Any:
        """Return cached hoisted bias tuple/tensor if source epochs match; else compute once."""

        def _epoch(t: torch.Tensor | None) -> tuple[tuple[Any, ...] | None, str | None]:
            if t is None:
                return None, None
            is_inf, ver = _safe_version(t)
            ep = make_pair_epoch(t, allow_inference=allow_inference)
            if ep is not None:
                return ep, None
            if generation is not None:
                return _make_generation_epoch(t, generation), None
            if is_inf:
                return None, "inference_tensor_versionless"
            if ver is None:
                return None, "versionless_tensor"
            return None, "epoch_unavailable"

        # Check active parent-scope hoist context so ephemeral per-step transforms
        # (e.g. normalize(z_pair.float()).permute().contiguous()) key on the
        # persistent parent z_pair rather than dying at step exit.
        scope = current_parent_hoist_scope()
        use_parent_scope = False
        scope_slot: tuple[Any, ...] | None = None
        eff_allow_inf = allow_inference
        src_z: torch.Tensor = z
        src_extra_bias: torch.Tensor | None = extra_attn_bias
        if (
            scope is not None
            and scope.is_valid()
            and not torch.is_grad_enabled()
            and not (isinstance(z, torch.Tensor) and bool(z.requires_grad))
            and not (isinstance(extra_attn_bias, torch.Tensor) and bool(extra_attn_bias.requires_grad))
            and isinstance(scope.z_pair, torch.Tensor)
            and _is_parent_scope_eligible(
                cache_key,
                z,
                scope.z_pair,
                allow_parent_scope=allow_parent_scope,
                trusted_passthrough=scope.trusted_passthrough,
            )
        ):
            eff_allow_inf = bool(allow_inference and scope.allow_inference)
            scope_ep = make_pair_epoch(scope.z_pair, allow_inference=eff_allow_inf)
            if scope_ep is not None:
                use_parent_scope = True
                src_z = scope.z_pair
                z_contract = _tensor_layout_contract(z) if isinstance(z, torch.Tensor) else ("non_tensor", type(z).__name__)
                eb_contract: tuple[Any, ...] | None = None
                eb_scope_key: Any = None
                if scope.extra_bias is not None and extra_attn_bias is scope.extra_bias:
                    src_extra_bias = scope.extra_bias
                    eb_scope_key = scope.extra_bias_key
                    eb_contract = _tensor_layout_contract(extra_attn_bias)
                scope_slot = (
                    "parent_scope",
                    scope.parent_module_id,
                    scope.z_pair_storage_offset,
                    eb_scope_key,
                    z_contract,
                    eb_contract,
                )

        src_tensors: list[torch.Tensor | None] = [src_z, src_extra_bias, seq_mask, slab]
        if extra_sources:
            src_tensors.extend(extra_sources)

        epochs_list: list[tuple[Any, ...] | None] = []
        uncacheable = False
        uncacheable_reason = ""
        for t in src_tensors:
            if t is None:
                epochs_list.append(None)
                continue
            if not isinstance(t, torch.Tensor):
                uncacheable = True
                uncacheable_reason = "non_tensor_source"
                break
            ep, miss_r = _epoch(t)
            if ep is None:
                uncacheable = True
                uncacheable_reason = miss_r or "epoch_unavailable"
                break
            epochs_list.append(ep)

        # Never cache if any live source tensor is uncacheable (e.g. versionless
        # inference tensor without allow_inference or explicit generation token).
        if uncacheable:
            with self._lock:
                self._record_miss_locked(uncacheable_reason)
                if use_parent_scope:
                    self._parent_scope_misses += 1
                self._record_source_layout_locked(source_layout)
            return compute_fn()

        owner_key = self._resolve_owner(owner)
        slot_key = (
            str(cache_key),
            bool(use_e4m3),
            int(n_blocks),
            int(h_s),
            generation,
            scope_slot,
        )
        epochs = tuple(epochs_list)

        with self._lock:
            self._record_source_layout_locked(source_layout)
            bucket = self._by_owner.get(owner_key)
            miss_reason = "cold"
            if bucket is not None:
                entry = bucket.get(slot_key)
                if entry is not None:
                    if entry.matches(epochs):
                        self._seq += 1
                        entry.seq = self._seq
                        bucket.move_to_end(slot_key)
                        self._hits += 1
                        if use_parent_scope:
                            self._parent_scope_hits += 1
                        collector = getattr(_HOIST_COLLECTOR_TLS, "collector", None)
                        if collector is not None:
                            collector.record(
                                self,
                                owner_key,
                                slot_key,
                                (id(self), id(owner_key), str(cache_key), bool(use_e4m3), int(n_blocks), int(h_s)),
                                entry.value,
                                is_hit=True,
                            )
                        return entry.value
                    # Version/pointer/shape/mask/slab changed or old tensor was freed.
                    bucket.pop(slot_key, None)
                    if not bucket:
                        self._by_owner.pop(owner_key, None)
                    self._invalidations += 1
                    miss_reason = "epoch_changed"
            self._record_miss_locked(miss_reason)
            if use_parent_scope:
                self._parent_scope_misses += 1

        # Compute outside lock so concurrent owners do not block each other.
        val = compute_fn()
        if val is None:
            return None
        # Never cache tensors allocated during CUDA Graph capture (they belong to a
        # graph-private memory pool and become dangling pointers once the graph is freed).
        if _is_cuda_stream_capturing():
            return val
        nbytes = _entry_nbytes(val)
        if self._max_bytes <= 0 or nbytes > self._max_bytes:
            return val

        try:
            owner_ref: weakref.ReferenceType[Any] | None = weakref.ref(owner_key)
        except TypeError:
            owner_ref = None
        cache_ref = weakref.ref(self)
        with self._lock:
            self._seq += 1
            entry_seq = self._seq
            entry_uid = entry_seq

            def _on_src_gc(_ref: weakref.ReferenceType[Any]) -> None:
                c_obj = cache_ref()
                if c_obj is not None:
                    c_obj._evict_on_src_gc(owner_ref, slot_key, entry_uid)

            refs = tuple(
                _tensor_alive_ref(t, _on_src_gc) if isinstance(t, torch.Tensor) else None
                for t in src_tensors
            )
            # If any required source already died before insert, skip caching to avoid ABA staleness.
            for r_obj, ep_obj in zip(refs, epochs):
                if ep_obj is not None and (r_obj is None or r_obj() is None):
                    return val
            new_entry = _BiasCacheEntry(
                value=val,
                src_refs=refs,
                epochs=epochs,
                nbytes=nbytes,
                owner_ref=owner_ref,
                slot_key=slot_key,
                seq=entry_seq,
                uid=entry_uid,
            )
            # Remove existing slot before checking budget so replacement counts accurately.
            existing_bucket = self._by_owner.get(owner_key)
            if existing_bucket is not None and slot_key in existing_bucket:
                existing_bucket.pop(slot_key, None)
                if not existing_bucket:
                    self._by_owner.pop(owner_key, None)
            self._evict_to_budget_locked(extra_bytes=nbytes)
            # Reacquire bucket AFTER budget eviction (eviction may drop an emptied owner bucket).
            bucket = self._by_owner.setdefault(owner_key, OrderedDict())
            while len(bucket) >= self._max_entries:
                bucket.popitem(last=False)
                self._evictions += 1
            bucket[slot_key] = new_entry
            bucket.move_to_end(slot_key)
        collector = getattr(_HOIST_COLLECTOR_TLS, "collector", None)
        if collector is not None:
            collector.record(
                self,
                owner_key,
                slot_key,
                (id(self), id(owner_key), str(cache_key), bool(use_e4m3), int(n_blocks), int(h_s)),
                val,
                is_hit=False,
            )
        return val

    def get_or_compute_token_bias(
        self,
        owner: Any | None,
        z: torch.Tensor,
        compute_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
        *,
        extra_attn_bias: torch.Tensor | None = None,
        seq_mask: torch.Tensor | None = None,
        slab: torch.Tensor | None = None,
        use_e4m3: bool = False,
        n_blocks: int = 0,
        h_s: int = 0,
        generation: Any = None,
        allow_inference: bool = False,
        source_layout: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cache ``[n_blocks, H, L, L]`` token pair bias (+ optional E4M3 scales)."""
        return self.get_or_compute(
            owner,
            "token_bias",
            z,
            compute_fn,
            extra_attn_bias=extra_attn_bias,
            seq_mask=seq_mask,
            slab=slab,
            use_e4m3=use_e4m3,
            n_blocks=n_blocks,
            h_s=h_s,
            generation=generation,
            allow_inference=allow_inference,
            source_layout=source_layout,
        )

    def get_or_compute_atom_bias(
        self,
        owner: Any | None,
        z_atom: torch.Tensor,
        compute_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
        *,
        role: str = "enc",
        atom_mask: torch.Tensor | None = None,
        slab: torch.Tensor | None = None,
        use_e4m3: bool = False,
        n_blocks: int = 0,
        h_s: int = 0,
        generation: Any = None,
        allow_inference: bool = False,
        source_layout: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cache ``[n_blocks, n_win, H, 32, 128]`` atom pair bias across 200 steps."""
        return self.get_or_compute(
            owner,
            f"atom_bias:{role}",
            z_atom,
            compute_fn,
            seq_mask=atom_mask,
            slab=slab,
            use_e4m3=use_e4m3,
            n_blocks=n_blocks,
            h_s=h_s,
            generation=generation,
            allow_inference=allow_inference,
            source_layout=source_layout,
        )

    def should_broadcast_shared_bias(
        self,
        bias: torch.Tensor | None,
        *,
        batch_size: int,
        timestep_keys: Sequence[Any] | None = None,
        mask_keys: Sequence[Any] | None = None,
        cond_keys: Sequence[Any] | None = None,
    ) -> bool:
        """Check whether *bias* may be broadcast across ``batch_size`` under cache budget."""
        return can_share_batch_bias(
            bias,
            batch_size=batch_size,
            timestep_keys=timestep_keys,
            mask_keys=mask_keys,
            cond_keys=cond_keys,
            max_bytes=self._max_bytes,
        )

    def get_or_build(
        self,
        key: tuple[Any, ...],
        builder: Callable[[], Any],
        *,
        owner: Any | None = None,
        z: torch.Tensor | None = None,
        extra_attn_bias: torch.Tensor | None = None,
        seq_mask: torch.Tensor | None = None,
        slab: torch.Tensor | None = None,
        allow_inference: bool = False,
    ) -> Any:
        """Keyed bounded-LRU cache API (routes through parent hoist scope when *z* is provided)."""
        if z is not None:
            return self.get_or_compute(
                owner,
                f"build:{key!r}",
                z,
                builder,
                extra_attn_bias=extra_attn_bias,
                seq_mask=seq_mask,
                slab=slab,
                allow_inference=allow_inference,
            )
        scope = current_parent_hoist_scope()
        use_scope = bool(scope is not None and scope.is_valid())
        with self._lock:
            hit = self._keyed_entries.get(key)
            if hit is not None:
                self._keyed_entries.move_to_end(key)
                self._hits += 1
                if use_scope:
                    self._parent_scope_hits += 1
                return hit[0]
            self._record_miss_locked("keyed_cold")
            if use_scope:
                self._parent_scope_misses += 1
        val = builder()
        if val is None:
            return None
        if _is_cuda_stream_capturing():
            return val
        nbytes = _entry_nbytes(val)
        if self._max_bytes <= 0 or nbytes > self._max_bytes:
            return val
        with self._lock:
            if key in self._keyed_entries:
                self._keyed_entries.pop(key, None)
            while len(self._keyed_entries) >= self._max_entries:
                self._keyed_entries.popitem(last=False)
                self._evictions += 1
            self._evict_to_budget_locked(extra_bytes=nbytes)
            self._keyed_entries[key] = (val, nbytes)
            self._keyed_entries.move_to_end(key)
        return val

    def invalidate_slot(self, owner_key: Any, slot_key: tuple[Any, ...]) -> None:
        with self._lock:
            bucket = self._by_owner.get(owner_key)
            if bucket is not None and slot_key in bucket:
                bucket.pop(slot_key, None)
                self._invalidations += 1
                if not bucket:
                    self._by_owner.pop(owner_key, None)

    def replace_slot_value(self, owner_key: Any, slot_key: tuple[Any, ...], value: Any) -> None:
        with self._lock:
            bucket = self._by_owner.get(owner_key)
            if bucket is not None:
                entry = bucket.get(slot_key)
                if entry is not None:
                    entry.value = value
                    entry.nbytes = _entry_nbytes(value)

    def reset(self, owner: Any | None = None) -> None:
        with self._lock:
            if owner is None:
                self._by_owner.clear()
                self._keyed_entries.clear()
            else:
                owner_key = self._resolve_owner(owner)
                self._by_owner.pop(owner_key, None)

    def clear(self) -> None:
        self.reset(None)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_entries = sum(len(b) for b in self._by_owner.values()) + len(self._keyed_entries)
            return {
                "hits": self._hits,
                "misses": self._misses,
                "parent_scope_hits": self._parent_scope_hits,
                "parent_scope_misses": self._parent_scope_misses,
                "invalidations": self._invalidations,
                "evictions": self._evictions,
                "entries": total_entries,
                "bytes": self._live_bytes_locked(),
                "miss_reasons": dict(self._miss_reasons),
                "source_layout": dict(self._source_layout_counts),
            }


class DiffusionGraphRunner:
    """Leak-free, negative-cached 1-step CUDA Graph capture wrapper for denoisers.

    Design guarantees:
      - Honors ``AFM_DIFFUSION_GRAPH=0`` kill switch dynamically.
      - Recursively encodes nested ``dict``/``list``/``tuple``/``functools.partial``
        static conditioning with full tensor pointer/storage/version epochs and
        weakref liveness guards (never stale-replays when the same dict ``id``
        replaces nested tensors or the allocator reuses a pointer).
      - Tracks ``rollout_generation`` via :meth:`bump_rollout` (or caller
        ``rollout_epoch``).
      - Retains capture ``stream`` and records CUDA completion events; drains or
        synchronizes CUDA before destroying/evicting any graph entry.
      - **Negative-caches** failing capture keys on the first capture error so
        steps ``1..199`` skip capture immediately in O(1); propagates runtime
        CUDA errors occurring during replay.
      - Registers in a module-level ``WeakSet`` cleared by
        :func:`clear_all_diffusion_graphs`.
    """

    def __init__(
        self,
        *,
        owner: Any | None = None,
        warmup_iters: int = 2,
        max_graph_shapes: int = 24,
        max_negative_entries: int = 64,
        max_failures: int = 8,
        use_cuda_graph: bool = True,
        capture_backend: Callable[..., Any] | None = None,
    ) -> None:
        self._owner_ref: weakref.ReferenceType[Any] | None = None
        if owner is not None:
            runner_ref = weakref.ref(self)

            def _owner_gc_cb(_ref: Any) -> None:
                if sys.is_finalizing():
                    return
                runner = runner_ref()
                if runner is not None:
                    runner.reset()

            try:
                self._owner_ref = weakref.ref(owner, _owner_gc_cb)
            except TypeError:
                self._owner_ref = None
        self.warmup_iters = max(1, int(warmup_iters))
        self.max_graph_shapes = max(1, int(max_graph_shapes))
        self.max_negative_entries = max(1, int(max_negative_entries))
        self.max_failures = max(1, int(max_failures))
        self.use_cuda_graph = bool(use_cuda_graph)
        self._capture_backend = capture_backend

        self._lock = threading.RLock()
        self._graphs: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._negative_cache: OrderedDict[tuple[Any, ...], None] = OrderedDict()
        self._pending_retirements: list[dict[str, Any]] = []
        self._capture_streams: dict[tuple[str, int], Any] = {}
        self._clear_generation = 0
        self._disabled = False
        self._rollout_generation = 0
        self._sample_rollout_gen = 0
        self._in_sample_rollout = 0
        self._fast_last_entry: dict[str, Any] | None = None
        self._fast_last_stamp: tuple[Any, ...] | None = None

        self._captures = 0
        self._capture_attempts = 0
        self._capture_failures = 0
        self._hits = 0
        self._replays = 0
        self._rollout_fast_hits = 0
        self._misses = 0
        self._negative_hits = 0
        self._invalidations = 0
        self._stale_epoch_rejections = 0
        self._uncacheable_tree_rejections = 0
        self._last_uncacheable_leaf: tuple[str, str] | None = None
        self._last_fallback_reason: str | None = None
        self._dynamic_copy_bytes = 0
        self._semi_static_copy_calls = 0
        self._semi_static_copy_bytes = 0
        self._semi_static_skip_hits = 0
        self._hoist_refreshes = 0
        self._output_clone_bytes = 0
        self._retired_entries = 0
        self._fallbacks = 0
        self._resets = 0
        self._consecutive_failures = 0

        with _GLOBAL_REGISTRY_LOCK:
            _LIVE_DIFFUSION_GRAPH_RUNNERS.add(self)

    def _get_capture_stream(self, dev: torch.device, replay_stream_id: int) -> Any:
        key = (str(dev), int(replay_stream_id))
        with self._lock:
            stream = self._capture_streams.get(key)
            if stream is None:
                stream = torch.cuda.Stream(device=dev)
                self._capture_streams[key] = stream
            return stream

    def bump_rollout(self) -> int:
        """Advance rollout generation to force refresh against allocator pointer reuse."""
        with self._lock:
            self._rollout_generation += 1
            self._fast_last_entry = None
            self._fast_last_stamp = None
            return self._rollout_generation

    def mark_new_rollout(self) -> int:
        """Advance sample rollout generation without invalidating captured graph keys."""
        with self._lock:
            self._sample_rollout_gen += 1
            self._fast_last_entry = None
            self._fast_last_stamp = None
            return self._sample_rollout_gen

    def begin_sample_rollout(self) -> int:
        """Enter an active ``sample()`` rollout enabling Step 1..N fast-path replays."""
        with self._lock:
            self._in_sample_rollout += 1
            return self._in_sample_rollout

    def end_sample_rollout(self) -> int:
        """Exit an active ``sample()`` rollout and clear the fast-path stamp."""
        with self._lock:
            if self._in_sample_rollout > 0:
                self._in_sample_rollout -= 1
            if self._in_sample_rollout == 0:
                self._fast_last_entry = None
                self._fast_last_stamp = None
            return self._in_sample_rollout

    def _clear_fast_entry_locked(self, entry: dict[str, Any] | None = None) -> None:
        if entry is None or self._fast_last_entry is entry:
            self._fast_last_entry = None
            self._fast_last_stamp = None

    def _remember_fast_entry_locked(
        self,
        entry: dict[str, Any],
        *,
        sample_gen: int,
        rollout_gen: int,
        rollout_epoch: Any,
        epoch_key: Any,
        weight_mod_id: int,
        stream_id: int,
        mode_key: tuple[Any, ...],
        step_id: tuple[Any, ...],
        dyn_tuple: tuple[Any, ...],
        dyn_kw_dict: dict[str, Any],
        semi_kw_dict: dict[str, Any],
        kw_dict: dict[str, Any],
    ) -> None:
        dyn_layout = _extract_fast_dyn_layout(dyn_tuple, dyn_kw_dict)
        if dyn_layout is None:
            self._clear_fast_entry_locked()
            return
        semi_ident = _build_fast_ident_tree(semi_kw_dict) if semi_kw_dict else ("d", 0, ())
        static_ident = _build_fast_ident_tree(kw_dict) if kw_dict else ("d", 0, ())
        if semi_ident is None or static_ident is None:
            self._clear_fast_entry_locked()
            return
        self._fast_last_entry = entry
        self._fast_last_stamp = (
            int(sample_gen),
            int(rollout_gen),
            rollout_epoch,
            epoch_key,
            int(weight_mod_id),
            int(stream_id),
            mode_key,
            dyn_layout,
            semi_ident,
            static_ident,
            step_id,
        )

    def _entry_epochs_valid(self, entry: dict[str, Any], *, weight_sig: Any = None) -> bool:
        saved_wsig = entry.get("weight_sig")
        if saved_wsig is not None or weight_sig is not None:
            if saved_wsig != weight_sig:
                return False
        static_refs = entry.get("static_refs") or ()
        static_epochs = entry.get("static_epochs") or ()
        if len(static_refs) != len(static_epochs):
            return False
        for ref, saved_ep in zip(static_refs, static_epochs):
            if ref is None:
                return False
            t = ref()
            if t is None:
                return False
            is_inf, ver = _safe_version(t)
            saved_ver = saved_ep[6]
            if saved_ver is not None and (is_inf or ver is None or int(ver) != int(saved_ver)):
                return False
            if int(t.data_ptr()) != int(saved_ep[2]):
                return False
            s_ptr, _ = _tensor_storage_info(t)
            if s_ptr != int(saved_ep[3]):
                return False
        return True

    def _drain_retired_locked(self, *, force_sync: bool = False) -> None:
        if not self._pending_retirements:
            return
        keep: list[dict[str, Any]] = []
        for entry in self._pending_retirements:
            ev = entry.get("completion")
            dev = entry.get("device")
            is_cuda = bool(entry.get("is_cuda", False))
            ready = not is_cuda
            if is_cuda and ev is not None and torch.cuda.is_available():
                try:
                    if force_sync:
                        ev.synchronize()
                        ready = True
                    else:
                        ready = bool(ev.query())
                except Exception:
                    if force_sync:
                        _sync_cuda_device(dev)
                    ready = force_sync
            elif is_cuda and force_sync:
                _sync_cuda_device(dev)
                ready = True
            if ready:
                _finalize_retired_entry(entry)
                self._retired_entries += 1
            else:
                keep.append(entry)
        self._pending_retirements = keep

    def _retire_entry_locked(self, entry: dict[str, Any], *, force_sync: bool = False) -> None:
        ev = entry.get("completion")
        dev = entry.get("device")
        is_cuda = bool(entry.get("is_cuda", False))
        if not is_cuda:
            _finalize_retired_entry(entry)
            self._retired_entries += 1
            return
        if force_sync:
            if ev is not None and torch.cuda.is_available():
                try:
                    ev.synchronize()
                except Exception:
                    _sync_cuda_device(dev)
            else:
                _sync_cuda_device(dev)
            _finalize_retired_entry(entry)
            self._retired_entries += 1
            return
        if ev is not None and torch.cuda.is_available():
            try:
                if ev.query():
                    _finalize_retired_entry(entry)
                    self._retired_entries += 1
                    return
            except Exception:
                pass
        self._pending_retirements.append(entry)

    def build_key(
        self,
        dynamic_args: Sequence[Any],
        static_kwargs: Mapping[str, Any] | None = None,
        epoch_key: Any = None,
        *,
        dynamic_kwargs: Mapping[str, Any] | None = None,
        semi_static_kwargs: Mapping[str, Any] | None = None,
        rollout_epoch: Any = None,
        step_fn: Callable[..., Any] | None = None,
    ) -> tuple[Any, ...]:
        """Construct a lightweight, zero-sync capture cache key."""
        key, _, _ = self._build_key_and_static_state(
            dynamic_args,
            dynamic_kwargs=dynamic_kwargs,
            semi_static_kwargs=semi_static_kwargs,
            static_kwargs=static_kwargs,
            epoch_key=epoch_key,
            rollout_epoch=rollout_epoch,
            step_id=_step_fn_identity(step_fn) if step_fn is not None else None,
        )
        return key

    def _build_key_and_static_state(
        self,
        dynamic_args: Sequence[Any],
        *,
        dynamic_kwargs: Mapping[str, Any] | None = None,
        semi_static_kwargs: Mapping[str, Any] | None = None,
        static_kwargs: Mapping[str, Any] | None = None,
        epoch_key: Any = None,
        rollout_epoch: Any = None,
        step_id: tuple[Any, ...] | None = None,
        bad_leaf_out: list[tuple[str, str]] | None = None,
    ) -> tuple[
        tuple[Any, ...],
        list[tuple[weakref.ReferenceType[Any] | None, tuple[Any, ...]]],
        bool,
    ]:
        eff_rollout = self._rollout_generation if rollout_epoch is None else (self._rollout_generation, rollout_epoch)
        dyn_aliases: dict[tuple[Any, ...], int] = {}
        dyn_sig, _, _, dyn_ok = _inspect_tree(
            tuple(dynamic_args),
            is_static=False,
            rollout_gen=self._rollout_generation,
            alias_slots=dyn_aliases,
            bad_leaf_out=bad_leaf_out,
            root_path="dynamic_args",
        )
        dyn_kw_sig: tuple[Any, ...] = ()
        dyn_kw_ok = True
        if dynamic_kwargs:
            dyn_kw_sig, _, _, dyn_kw_ok = _inspect_tree(
                dict(dynamic_kwargs),
                is_static=False,
                rollout_gen=self._rollout_generation,
                alias_slots=dyn_aliases,
                bad_leaf_out=bad_leaf_out,
                root_path="dynamic_kwargs",
            )
        semi_kw_sig: tuple[Any, ...] = ()
        semi_kw_ok = True
        if semi_static_kwargs:
            semi_kw_sig, _, _, semi_kw_ok = _inspect_tree(
                dict(semi_static_kwargs),
                is_static=False,
                rollout_gen=self._rollout_generation,
                semi_static=True,
                bad_leaf_out=bad_leaf_out,
                root_path="semi_static_kwargs",
            )
        kw_sig: tuple[Any, ...] = ()
        static_refs_epochs: list[tuple[weakref.ReferenceType[Any] | None, tuple[Any, ...]]] = []
        st_ok = True
        if static_kwargs:
            allow_verless = epoch_key is not None or rollout_epoch is not None
            kw_sig, static_refs_epochs, _, st_ok = _inspect_tree(
                dict(static_kwargs),
                is_static=True,
                rollout_gen=self._rollout_generation,
                allow_versionless_static=allow_verless,
                bad_leaf_out=bad_leaf_out,
                root_path="static_kwargs",
            )
        stream_id = 0
        first_cuda = next((a for a in dynamic_args if isinstance(a, torch.Tensor) and a.is_cuda), None)
        if first_cuda is None and dynamic_kwargs:
            first_cuda = next(
                (v for v in dynamic_kwargs.values() if isinstance(v, torch.Tensor) and v.is_cuda),
                None,
            )
        if first_cuda is not None and torch.cuda.is_available():
            try:
                stream_id = int(torch.cuda.current_stream(first_cuda.device).cuda_stream)
            except Exception:
                stream_id = 0
        mode_key = _current_exec_mode_key()
        if semi_static_kwargs:
            key = (3, step_id, eff_rollout, dyn_sig, dyn_kw_sig, semi_kw_sig, kw_sig, epoch_key, stream_id, mode_key)
        else:
            key = (2, step_id, eff_rollout, dyn_sig, dyn_kw_sig, kw_sig, epoch_key, stream_id, mode_key)
        return key, static_refs_epochs, bool(dyn_ok and dyn_kw_ok and semi_kw_ok and st_ok)

    def is_negative_cached(self, key: tuple[Any, ...]) -> bool:
        with self._lock:
            return key in self._negative_cache

    def _mark_negative(self, key: tuple[Any, ...]) -> None:
        self._negative_cache[key] = None
        self._negative_cache.move_to_end(key)
        while len(self._negative_cache) > self.max_negative_entries:
            self._negative_cache.popitem(last=False)
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.max_failures:
            self._disabled = True

    def _run_eager(
        self,
        step_fn: Callable[..., Any],
        dynamic_args: tuple[Any, ...],
        dynamic_kwargs: dict[str, Any],
        static_kwargs: dict[str, Any],
        semi_static_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if semi_static_kwargs:
            merged_kw = {**static_kwargs, **semi_static_kwargs, **dynamic_kwargs}
        elif dynamic_kwargs:
            merged_kw = {**static_kwargs, **dynamic_kwargs}
        else:
            merged_kw = static_kwargs
        return step_fn(*dynamic_args, **merged_kw)

    def run_method(
        self,
        inst: Any,
        orig_fn: Callable[..., Any],
        dynamic_extractor: Callable[..., tuple[Sequence[Any], Mapping[str, Any] | None, Mapping[str, Any] | None, Any] | None],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute an instance method via :meth:`run_step`, preserving full fallback args/kwargs."""
        fb_reason: str | None = None
        if not self.use_cuda_graph:
            fb_reason = "use_cuda_graph_false"
        elif not diffusion_graph_enabled():
            fb_reason = "disabled_by_env"
        elif self._disabled:
            fb_reason = "disabled_after_failures"
        elif torch.is_grad_enabled():
            fb_reason = "grad_enabled"
        elif is_in_diffusion_capture():
            fb_reason = "nested_capture"
        if fb_reason is not None:
            with self._lock:
                self._fallbacks += 1
                self._last_fallback_reason = fb_reason
            return orig_fn(inst, *args, **kwargs)
        extracted = dynamic_extractor(inst, *args, **kwargs)
        if extracted is None:
            with self._lock:
                self._fallbacks += 1
            return orig_fn(inst, *args, **kwargs)
        dyn_args, dyn_kw, static_kw, epoch_key = extracted
        return self.run_step(
            functools.partial(orig_fn, inst),
            dyn_args,
            dynamic_kwargs=dyn_kw,
            static_kwargs=static_kw,
            epoch_key=epoch_key,
            clone_output=True,
        )

    def run_step(
        self,
        step_fn: Callable[..., Any],
        dynamic_args: Sequence[Any],
        *,
        dynamic_kwargs: Mapping[str, Any] | None = None,
        semi_static_kwargs: Mapping[str, Any] | None = None,
        static_kwargs: Mapping[str, Any] | None = None,
        epoch_key: Any = None,
        rollout_epoch: Any = None,
        clone_output: bool = True,
        allow_inference_semi_static: bool = True,
        weight_module: Any | None = None,
    ) -> Any:
        """Execute one denoiser step via cached CUDA Graph (or O(1) negative-cached fallback)."""
        dyn_tuple = tuple(dynamic_args)
        dyn_kw_dict = dict(dynamic_kwargs) if dynamic_kwargs is not None else {}
        semi_kw_dict = dict(semi_static_kwargs) if semi_static_kwargs is not None else {}
        kw_dict = dict(static_kwargs) if static_kwargs is not None else {}

        # Fast bypass when graphs are disabled, grad is enabled, nested capture active, or no backend applies.
        first_tensor = next((a for a in dyn_tuple if isinstance(a, torch.Tensor)), None)
        if first_tensor is None and dyn_kw_dict:
            first_tensor = next((v for v in dyn_kw_dict.values() if isinstance(v, torch.Tensor)), None)
        can_use_cuda = (
            first_tensor is not None
            and first_tensor.is_cuda
            and torch.cuda.is_available()
        )
        can_use_backend = self._capture_backend is not None
        fb_reason: str | None = None
        if not self.use_cuda_graph:
            fb_reason = "use_cuda_graph_false"
        elif not diffusion_graph_enabled():
            fb_reason = "disabled_by_env"
        elif self._disabled:
            fb_reason = "disabled_after_failures"
        elif torch.is_grad_enabled():
            fb_reason = "grad_enabled"
        elif is_in_diffusion_capture():
            fb_reason = "nested_capture"
        elif not can_use_cuda and not can_use_backend:
            fb_reason = "no_cuda_backend"
        if fb_reason is not None:
            with self._lock:
                self._fallbacks += 1
                self._last_fallback_reason = fb_reason
            return self._run_eager(step_fn, dyn_tuple, dyn_kw_dict, kw_dict, semi_kw_dict)

        eff_weight_mod = weight_module if weight_module is not None else (
            self._owner_ref() if self._owner_ref is not None else None
        )
        eff_weight_mod_id = id(eff_weight_mod) if eff_weight_mod is not None else 0
        cur_stream_id = 0
        if can_use_cuda and first_tensor is not None:
            try:
                cur_stream_id = int(torch.cuda.current_stream(first_tensor.device).cuda_stream)
            except Exception:
                cur_stream_id = 0
        cur_mode_key = _current_exec_mode_key()
        step_id = _step_fn_identity(step_fn)

        # Rollout fast-path: after Step 0 of the active sample() rollout has validated
        # weight_sig and synced all semi-static slots, steps 1..N with identical
        # conditioning object identities skip _inspect_tree, _collect_module_weight_state,
        # and _sync_semi_static_slots completely.
        if self._in_sample_rollout > 0 and self._fast_last_entry is not None:
            with self._lock:
                fast_entry = self._fast_last_entry
                fast_stamp = self._fast_last_stamp
                if (
                    self._in_sample_rollout > 0
                    and fast_entry is not None
                    and fast_stamp is not None
                    and fast_stamp[0] == self._sample_rollout_gen
                    and fast_stamp[1] == self._rollout_generation
                    and fast_stamp[2] == rollout_epoch
                    and fast_stamp[3] == epoch_key
                    and fast_stamp[4] == eff_weight_mod_id
                    and fast_stamp[5] == cur_stream_id
                    and fast_stamp[6] == cur_mode_key
                    and fast_stamp[10] == step_id
                    and fast_entry.get("graph") is not None
                    and _extract_fast_dyn_layout(dyn_tuple, dyn_kw_dict) == fast_stamp[7]
                    and (
                        _match_fast_ident_tree(semi_kw_dict, fast_stamp[8])
                        if semi_kw_dict
                        else fast_stamp[8] == ("d", 0, ())
                    )
                    and (
                        _match_fast_ident_tree(kw_dict, fast_stamp[9])
                        if kw_dict
                        else fast_stamp[9] == ("d", 0, ())
                    )
                ):
                    ev_f = fast_entry.get("completion")
                    if ev_f is not None and fast_entry.get("is_cuda") and torch.cuda.is_available():
                        torch.cuda.current_stream(fast_entry["device"]).wait_event(ev_f)
                    copied_f = _copy_dynamic_pairs(fast_entry["copy_pairs"], dyn_tuple, dyn_kw_dict)
                    self._dynamic_copy_bytes += copied_f
                    self._semi_static_skip_hits += len(fast_entry.get("semi_slots") or ())
                    self._hits += 1
                    self._replays += 1
                    self._rollout_fast_hits += 1
                    try:
                        with _diffusion_capture_guard():
                            fast_entry["graph"].replay()
                    except Exception as exc:
                        if _is_cuda_runtime_error(exc):
                            raise
                        self._clear_fast_entry_locked(fast_entry)
                        # Fall through to full validation/recovery below on non-CUDA errors.
                    else:
                        out_f = fast_entry["out"]
                        if clone_output:
                            cloned_f, cbytes_f = _clone_tree(out_f)
                            self._output_clone_bytes += cbytes_f
                            if ev_f is not None and fast_entry.get("is_cuda") and torch.cuda.is_available():
                                ev_f.record(torch.cuda.current_stream(fast_entry["device"]))
                            return cloned_f
                        if ev_f is not None and fast_entry.get("is_cuda") and torch.cuda.is_available():
                            ev_f.record(torch.cuda.current_stream(fast_entry["device"]))
                        return out_f

        bad_leaves: list[tuple[str, str]] = []
        key, static_refs_epochs, tree_ok = self._build_key_and_static_state(
            dyn_tuple,
            dynamic_kwargs=dyn_kw_dict,
            semi_static_kwargs=semi_kw_dict,
            static_kwargs=kw_dict,
            epoch_key=epoch_key,
            rollout_epoch=rollout_epoch,
            step_id=step_id,
            bad_leaf_out=bad_leaves,
        )
        if not tree_ok:
            with self._lock:
                self._fallbacks += 1
                self._uncacheable_tree_rejections += 1
                self._last_uncacheable_leaf = bad_leaves[0] if bad_leaves else ("<unknown>", "unknown")
                leaf_path, leaf_type = self._last_uncacheable_leaf
                self._last_fallback_reason = f"uncacheable_tree:{leaf_path}:{leaf_type}"
            return self._run_eager(step_fn, dyn_tuple, dyn_kw_dict, kw_dict, semi_kw_dict)

        cur_weight_sig, cur_weight_tensors = _collect_module_weight_state(eff_weight_mod)

        with self._lock:
            self._drain_retired_locked(force_sync=False)
            cur_sample_gen = self._sample_rollout_gen
            cur_clear_gen = self._clear_generation
            if key in self._negative_cache:
                self._negative_cache.move_to_end(key)
                self._negative_hits += 1
                self._fallbacks += 1
                self._last_fallback_reason = "negative_cache_hit"
                return self._run_eager(step_fn, dyn_tuple, dyn_kw_dict, kw_dict, semi_kw_dict)
            entry = self._graphs.get(key)
            if entry is not None:
                if not self._entry_epochs_valid(entry, weight_sig=cur_weight_sig):
                    self._graphs.pop(key, None)
                    self._clear_fast_entry_locked(entry)
                    self._invalidations += 1
                    self._stale_epoch_rejections += 1
                    self._retire_entry_locked(entry, force_sync=False)
                else:
                    self._graphs.move_to_end(key)
                    ev = entry.get("completion")
                    if ev is not None and entry.get("is_cuda") and torch.cuda.is_available():
                        torch.cuda.current_stream(entry["device"]).wait_event(ev)
                    try:
                        ss_copies = 0
                        ss_slots = entry.get("semi_slots") or ()
                        if ss_slots:
                            ss_copies, ss_bytes, ss_skips = _sync_semi_static_slots(
                                ss_slots,
                                semi_kw_dict,
                                allow_inference_semi_static=allow_inference_semi_static,
                                rollout_gen=cur_sample_gen,
                            )
                            self._semi_static_copy_calls += ss_copies
                            self._semi_static_copy_bytes += ss_bytes
                            self._semi_static_skip_hits += ss_skips
                        copied = _copy_dynamic_pairs(entry["copy_pairs"], dyn_tuple, dyn_kw_dict)
                        self._dynamic_copy_bytes += copied
                        hoist_slots = entry.get("hoist_slots") or ()
                        saved_mask_oracle = entry.get("mask_oracle") or {}
                        if ss_copies > 0 and (hoist_slots or saved_mask_oracle):
                            # Refresh any captured PairBiasHoistCache buffers in-place and
                            # re-verify any recorded mask oracle classifications against the
                            # updated semi-static buffers before allowing future graph replays.
                            for hrec in hoist_slots:
                                c_obj = hrec["cache_ref"]() if hrec["cache_ref"] is not None else None
                                o_obj = hrec["owner_ref"]() if hrec["owner_ref"] is not None else None
                                if c_obj is not None and o_obj is not None:
                                    c_obj.invalidate_slot(o_obj, hrec["slot_key"])
                            refresh_oracle = _CaptureMaskOracle(mode="record")
                            with (
                                _hoist_access_collector() as refresh_col,
                                _capture_mask_oracle(refresh_oracle, mode="record"),
                            ):
                                refresh_out = self._run_eager(
                                    step_fn,
                                    entry["dyn_bufs"],
                                    entry["dyn_kw_bufs"],
                                    entry["static_kw_owned"],
                                    entry["semi_kw_bufs"],
                                )
                            refresh_ok = (
                                (refresh_oracle.entries == saved_mask_oracle)
                                if saved_mask_oracle
                                else True
                            )
                            if refresh_ok:
                                for hrec in hoist_slots:
                                    new_rec = refresh_col.by_match.get(hrec["match_key"])
                                    if new_rec is None:
                                        refresh_ok = False
                                        break
                                    if not _copy_tensor_leaves_checked(hrec["value"], new_rec["value"]):
                                        refresh_ok = False
                                        break
                                    c_obj = new_rec["cache_ref"]() if new_rec["cache_ref"] is not None else None
                                    o_obj = new_rec["owner_ref"]() if new_rec["owner_ref"] is not None else None
                                    if c_obj is not None and o_obj is not None:
                                        c_obj.replace_slot_value(o_obj, new_rec["slot_key"], hrec["value"])
                            if refresh_ok:
                                if hoist_slots:
                                    self._hoist_refreshes += 1
                                self._hits += 1
                                if self._in_sample_rollout > 0:
                                    self._remember_fast_entry_locked(
                                        entry,
                                        sample_gen=cur_sample_gen,
                                        rollout_gen=self._rollout_generation,
                                        rollout_epoch=rollout_epoch,
                                        epoch_key=epoch_key,
                                        weight_mod_id=eff_weight_mod_id,
                                        stream_id=cur_stream_id,
                                        mode_key=cur_mode_key,
                                        step_id=step_id,
                                        dyn_tuple=dyn_tuple,
                                        dyn_kw_dict=dyn_kw_dict,
                                        semi_kw_dict=semi_kw_dict,
                                        kw_dict=kw_dict,
                                    )
                                if ev is not None and entry.get("is_cuda") and torch.cuda.is_available():
                                    ev.record(torch.cuda.current_stream(entry["device"]))
                                if clone_output:
                                    cloned_out, cbytes = _clone_tree(refresh_out)
                                    self._output_clone_bytes += cbytes
                                    return cloned_out
                                return refresh_out
                            self._graphs.pop(key, None)
                            self._clear_fast_entry_locked(entry)
                            self._invalidations += 1
                            self._retire_entry_locked(entry, force_sync=True)
                            return refresh_out
                    except Exception:
                        self._graphs.pop(key, None)
                        self._clear_fast_entry_locked(entry)
                        self._invalidations += 1
                        self._retire_entry_locked(entry, force_sync=True)
                        raise
                    self._hits += 1
                    self._replays += 1
                    try:
                        with _diffusion_capture_guard():
                            entry["graph"].replay()
                    except Exception as exc:
                        if _is_cuda_runtime_error(exc):
                            raise
                        self._graphs.pop(key, None)
                        self._clear_fast_entry_locked(entry)
                        self._invalidations += 1
                        self._retire_entry_locked(entry, force_sync=True)
                        self._mark_negative(key)
                        self._fallbacks += 1
                        return self._run_eager(step_fn, dyn_tuple, dyn_kw_dict, kw_dict, semi_kw_dict)
                    if self._in_sample_rollout > 0:
                        self._remember_fast_entry_locked(
                            entry,
                            sample_gen=cur_sample_gen,
                            rollout_gen=self._rollout_generation,
                            rollout_epoch=rollout_epoch,
                            epoch_key=epoch_key,
                            weight_mod_id=eff_weight_mod_id,
                            stream_id=cur_stream_id,
                            mode_key=cur_mode_key,
                            step_id=step_id,
                            dyn_tuple=dyn_tuple,
                            dyn_kw_dict=dyn_kw_dict,
                            semi_kw_dict=semi_kw_dict,
                            kw_dict=kw_dict,
                        )
                    out = entry["out"]
                    if clone_output:
                        cloned_out, cbytes = _clone_tree(out)
                        self._output_clone_bytes += cbytes
                        if ev is not None and entry.get("is_cuda") and torch.cuda.is_available():
                            ev.record(torch.cuda.current_stream(entry["device"]))
                        return cloned_out
                    if ev is not None and entry.get("is_cuda") and torch.cuda.is_available():
                        ev.record(torch.cuda.current_stream(entry["device"]))
                    return out
            self._misses += 1
            self._capture_attempts += 1

        # Capture path (outside lock during warmup/capture).
        side_stream: Any = None
        completion_ev: Any = None
        graph_obj: Any = None
        is_cuda_entry = bool(can_use_cuda and self._capture_backend is None)
        entry_dev = first_tensor.device if first_tensor is not None else None
        hoist_records: list[dict[str, Any]] = []
        mask_oracle = _CaptureMaskOracle(mode="record")
        try:
            with torch.inference_mode(False), torch.no_grad():
                dyn_bufs, dyn_kw_bufs, copy_pairs, dyn_ok = _alloc_dynamic_buffers(dyn_tuple, dyn_kw_dict)
                if not dyn_ok:
                    raise RuntimeError("unsupported dynamic buffer layout")
                semi_kw_bufs: dict[str, Any] = {}
                semi_slots: list[dict[str, Any]] = []
                if semi_kw_dict:
                    semi_kw_bufs, semi_slots = _alloc_semi_static_buffers(
                        semi_kw_dict, rollout_gen=cur_sample_gen
                    )
                static_kw_owned = _clone_owned_static_tree(kw_dict)
            merged_static_kw = (
                {**static_kw_owned, **semi_kw_bufs, **dyn_kw_bufs}
                if (semi_kw_bufs or dyn_kw_bufs)
                else static_kw_owned
            )

            with _diffusion_capture_guard():
                if self._capture_backend is not None:
                    # Injectable backend hook for unit testing capture/replay/failure on CPU.
                    with (
                        _hoist_access_collector() as cap_col,
                        _capture_mask_oracle(mask_oracle, mode="record"),
                    ):
                        graph_obj, static_out = self._capture_backend(
                            step_fn, dyn_bufs, merged_static_kw, self.warmup_iters
                        )
                    hoist_records = cap_col.records
                else:
                    assert first_tensor is not None
                    dev = first_tensor.device
                    cur_stream = torch.cuda.current_stream(dev)
                    side_stream = self._get_capture_stream(dev, int(cur_stream.cuda_stream))
                    completion_ev = torch.cuda.Event()
                    side_stream.wait_stream(cur_stream)
                    with _capture_mask_oracle(mask_oracle, mode="record"):
                        with torch.cuda.stream(side_stream):
                            for _ in range(self.warmup_iters):
                                self._run_eager(step_fn, dyn_bufs, dyn_kw_bufs, static_kw_owned, semi_kw_bufs)
                    cur_stream.wait_stream(side_stream)
                    graph_obj = torch.cuda.CUDAGraph()
                    with (
                        _hoist_access_collector() as cap_col,
                        _capture_mask_oracle(mask_oracle, mode="lookup"),
                    ):
                        with torch.cuda.graph(graph_obj, stream=side_stream):
                            static_out = self._run_eager(step_fn, dyn_bufs, dyn_kw_bufs, static_kw_owned, semi_kw_bufs)
                    hoist_records = cap_col.records
                    cur_stream.wait_stream(side_stream)
                    graph_obj.replay()
                    completion_ev.record(cur_stream)
        except Exception as exc:
            if graph_obj is not None:
                _finalize_retired_entry({"graph": graph_obj})
            with self._lock:
                self._capture_failures += 1
                self._mark_negative(key)
                self._fallbacks += 1
                self._last_fallback_reason = f"capture_exception:{type(exc).__name__}"
            return self._run_eager(step_fn, dyn_tuple, dyn_kw_dict, kw_dict, semi_kw_dict)

        post_weight_sig, post_weight_tensors = _collect_module_weight_state(eff_weight_mod)
        if post_weight_sig != cur_weight_sig:
            with self._lock:
                self._stale_epoch_rejections += 1
                self._last_fallback_reason = "weight_mutated_during_capture"
                if clone_output:
                    cloned_out, cbytes = _clone_tree(static_out)
                    self._output_clone_bytes += cbytes
                    if completion_ev is not None and is_cuda_entry and torch.cuda.is_available():
                        completion_ev.record(torch.cuda.current_stream(entry_dev))
                    self._retire_entry_locked(
                        {"graph": graph_obj, "completion": completion_ev, "is_cuda": is_cuda_entry, "device": entry_dev},
                        force_sync=False,
                    )
                    return cloned_out
                if completion_ev is not None and is_cuda_entry and torch.cuda.is_available():
                    completion_ev.record(torch.cuda.current_stream(entry_dev))
                return static_out
        retained_slabs = _collect_cached_slabs_for_module(eff_weight_mod)
        retained_weights = (
            (*cur_weight_tensors, *retained_slabs)
            if retained_slabs
            else (cur_weight_tensors or post_weight_tensors)
        )

        static_refs = tuple(r for r, _ in static_refs_epochs)
        static_epochs = tuple(ep for _, ep in static_refs_epochs)
        new_entry = {
            "graph": graph_obj,
            "stream": side_stream,
            "completion": completion_ev,
            "is_cuda": is_cuda_entry,
            "device": entry_dev,
            "dyn_bufs": dyn_bufs,
            "dyn_kw_bufs": dyn_kw_bufs,
            "semi_kw_bufs": semi_kw_bufs,
            "semi_slots": semi_slots,
            "hoist_slots": hoist_records,
            "mask_oracle": dict(mask_oracle.entries),
            "copy_pairs": copy_pairs,
            "static_kw_owned": static_kw_owned,
            "static_refs": static_refs,
            "static_epochs": static_epochs,
            "weight_sig": cur_weight_sig,
            "retained_weights": retained_weights,
            "out": static_out,
        }
        with self._lock:
            if self._clear_generation != cur_clear_gen:
                if clone_output:
                    cloned_out, cbytes = _clone_tree(static_out)
                    self._output_clone_bytes += cbytes
                    if completion_ev is not None and is_cuda_entry and torch.cuda.is_available():
                        completion_ev.record(torch.cuda.current_stream(entry_dev))
                    self._retire_entry_locked(new_entry, force_sync=False)
                    return cloned_out
                if completion_ev is not None and is_cuda_entry and torch.cuda.is_available():
                    completion_ev.record(torch.cuda.current_stream(entry_dev))
                self._retire_entry_locked(new_entry, force_sync=False)
                return static_out
            self._consecutive_failures = 0
            self._captures += 1
            old_same = self._graphs.pop(key, None)
            if old_same is not None:
                self._clear_fast_entry_locked(old_same)
                self._retire_entry_locked(old_same, force_sync=True)
            self._graphs[key] = new_entry
            self._graphs.move_to_end(key)
            while len(self._graphs) > self.max_graph_shapes:
                _, old_e = self._graphs.popitem(last=False)
                self._clear_fast_entry_locked(old_e)
                self._retire_entry_locked(old_e, force_sync=True)
            if self._in_sample_rollout > 0:
                self._remember_fast_entry_locked(
                    new_entry,
                    sample_gen=cur_sample_gen,
                    rollout_gen=self._rollout_generation,
                    rollout_epoch=rollout_epoch,
                    epoch_key=epoch_key,
                    weight_mod_id=eff_weight_mod_id,
                    stream_id=cur_stream_id,
                    mode_key=cur_mode_key,
                    step_id=step_id,
                    dyn_tuple=dyn_tuple,
                    dyn_kw_dict=dyn_kw_dict,
                    semi_kw_dict=semi_kw_dict,
                    kw_dict=kw_dict,
                )
            if clone_output:
                cloned_out, cbytes = _clone_tree(static_out)
                self._output_clone_bytes += cbytes
                if completion_ev is not None and is_cuda_entry and torch.cuda.is_available():
                    completion_ev.record(torch.cuda.current_stream(entry_dev))
                return cloned_out
            if completion_ev is not None and is_cuda_entry and torch.cuda.is_available():
                completion_ev.record(torch.cuda.current_stream(entry_dev))
            return static_out

    def reset(self) -> None:
        """Synchronize and release all captured graphs, static buffers, and negative-cache entries."""
        with self._lock:
            self._clear_generation += 1
            has_cuda_entries = (
                any(bool(e.get("is_cuda")) for e in self._graphs.values())
                or any(bool(e.get("is_cuda")) for e in self._pending_retirements)
                or bool(self._capture_streams)
            )
            if has_cuda_entries:
                _sync_cuda_device()
            for entry in self._graphs.values():
                self._retire_entry_locked(entry, force_sync=True)
            self._graphs.clear()
            self._clear_fast_entry_locked()
            self._drain_retired_locked(force_sync=True)
            self._capture_streams.clear()
            self._negative_cache.clear()
            self._disabled = False
            self._consecutive_failures = 0
            self._resets += 1

    def clear(self) -> None:
        self.reset()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "captures": self._captures,
                "capture_attempts": self._capture_attempts,
                "capture_failures": self._capture_failures,
                "hits": self._hits,
                "replays": self._replays,
                "rollout_fast_hits": self._rollout_fast_hits,
                "misses": self._misses,
                "negative_cached": len(self._negative_cache),
                "negative_hits": self._negative_hits,
                "invalidations": self._invalidations,
                "stale_epoch_rejections": self._stale_epoch_rejections,
                "uncacheable_tree_rejections": self._uncacheable_tree_rejections,
                "last_uncacheable_leaf": self._last_uncacheable_leaf,
                "last_fallback_reason": self._last_fallback_reason,
                "dynamic_copy_bytes": self._dynamic_copy_bytes,
                "semi_static_copy_calls": self._semi_static_copy_calls,
                "semi_static_copy_bytes": self._semi_static_copy_bytes,
                "semi_static_skip_hits": self._semi_static_skip_hits,
                "hoist_refreshes": self._hoist_refreshes,
                "output_clone_bytes": self._output_clone_bytes,
                "retired_entries": self._retired_entries,
                "pending_retirements": len(self._pending_retirements),
                "fallbacks": self._fallbacks,
                "resets": self._resets,
                "entries": len(self._graphs),
                "disabled": int(self._disabled),
            }

    def __del__(self) -> None:
        try:
            self.reset()
        except Exception:
            pass


class MultiStepRolloutGraph:
    """Whole-denoiser multi-step CUDA Graph rollout wrapper (``CG4``/``CG8``/``WHILE``).

    Controlled by ``AFM_ROLLOUT_STEPS=1|4|8|while`` (default ``"1"``):
      - ``"4"`` / ``"8"`` unrolls 4 or 8 static-schedule steps into a single captured
        CUDA Graph with ping-pong buffers (200 host launches -> 50 / 25!).
      - ``"while"`` delegates to *while_backend* when available (e.g. CUDA 12.4+
        conditional ``WHILE`` graph), else falls back cleanly to eager/single-step.
      - Any callback, autograd, dynamic control flow, non-tensor schedule, or
        mutated conditioning invalidates or falls back cleanly with zero stale replay.
      - Tail steps (``total_steps % unroll_k``) execute cleanly without losing steps.
    """

    def __init__(
        self,
        *,
        owner: Any | None = None,
        rollout_steps: str | int | None = None,
        warmup_iters: int = 1,
        use_cuda_graph: bool = True,
        capture_backend: Callable[..., Any] | None = None,
        while_backend: Callable[..., Any] | None = None,
    ) -> None:
        self._owner_ref = _tensor_alive_ref(owner) if isinstance(owner, torch.Tensor) else None
        self._rollout_override = rollout_steps
        self.warmup_iters = max(1, int(warmup_iters))
        self.use_cuda_graph = bool(use_cuda_graph)
        self._capture_backend = capture_backend
        self._while_backend = while_backend
        self._lock = threading.RLock()
        self._chunk_graphs: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._captures = 0
        self._chunk_replays = 0
        self._graph_launches = 0
        self._while_launches = 0
        self._tail_steps = 0
        self._eager_steps = 0
        self._invalidations = 0
        self._fallbacks = 0
        self._fallback_reasons: dict[str, int] = {}
        with _GLOBAL_REGISTRY_LOCK:
            _LIVE_ROLLOUT_GRAPHS.add(self)

    def _record_fallback_locked(self, reason: str) -> None:
        self._fallbacks += 1
        self._fallback_reasons[reason] = self._fallback_reasons.get(reason, 0) + 1

    def effective_mode(self) -> str:
        return resolve_rollout_steps(self._rollout_override)

    def _normalize_schedule(
        self,
        schedule: Sequence[Any] | torch.Tensor | None,
        total_steps: int,
        device: Any,
    ) -> tuple[torch.Tensor | None, bool]:
        if schedule is None:
            return None, True
        if isinstance(schedule, torch.Tensor):
            if int(schedule.shape[0]) < total_steps:
                return None, False
            return schedule, True
        items = list(schedule)
        if len(items) < total_steps:
            return None, False
        if all(isinstance(v, (int, float, bool)) for v in items[:total_steps]):
            return torch.tensor(items[:total_steps], device=device), True
        if all(isinstance(v, torch.Tensor) for v in items[:total_steps]):
            try:
                return torch.stack(items[:total_steps], dim=0), True
            except Exception:
                return None, False
        return None, False

    def _run_eager_rollout(
        self,
        step_fn: Callable[..., Any],
        x_init: torch.Tensor,
        total_steps: int,
        schedule: Sequence[Any] | torch.Tensor | None,
        static_kw: Mapping[str, Any],
        callback: Callable[..., Any] | None,
    ) -> torch.Tensor:
        cur = x_init
        for i in range(total_steps):
            if schedule is not None:
                cur = step_fn(cur, schedule[i], **static_kw)
            else:
                cur = step_fn(cur, **static_kw)
            if callback is not None:
                callback(i, cur)
        with self._lock:
            self._eager_steps += total_steps
        return cur

    def _retire_rollout_entry_locked(self, entry: dict[str, Any]) -> None:
        ev = entry.get("completion")
        is_cuda = bool(entry.get("is_cuda", False))
        if is_cuda and torch.cuda.is_available():
            if ev is not None:
                try:
                    ev.synchronize()
                except Exception:
                    _sync_cuda_device(entry.get("device"))
            else:
                _sync_cuda_device(entry.get("device"))
        _finalize_retired_entry(entry)

    def run_rollout(
        self,
        step_fn: Callable[..., Any],
        x_init: torch.Tensor,
        *,
        total_steps: int,
        schedule: Sequence[Any] | torch.Tensor | None = None,
        static_kwargs: Mapping[str, Any] | None = None,
        callback: Callable[..., Any] | None = None,
        has_dynamic_control_flow: bool = False,
        cond_epoch: Any = None,
        clone_output: bool = True,
    ) -> torch.Tensor:
        n_steps = int(total_steps)
        if n_steps <= 0:
            return x_init.clone() if clone_output else x_init
        static_kw = dict(static_kwargs) if static_kwargs is not None else {}
        mode = self.effective_mode()

        # Mandatory safety fallbacks.
        fallback_reason: str | None = None
        if not self.use_cuda_graph or not diffusion_graph_enabled():
            fallback_reason = "disabled_by_env"
        elif callback is not None:
            fallback_reason = "callback_present"
        elif has_dynamic_control_flow:
            fallback_reason = "dynamic_control_flow"
        elif torch.is_grad_enabled() or bool(x_init.requires_grad):
            fallback_reason = "autograd_active"
        elif is_in_diffusion_capture():
            fallback_reason = "nested_capture"
        if fallback_reason is not None:
            with self._lock:
                self._record_fallback_locked(fallback_reason)
            return self._run_eager_rollout(step_fn, x_init, n_steps, schedule, static_kw, callback)

        sched_tensor, sched_ok = self._normalize_schedule(schedule, n_steps, x_init.device)
        if not sched_ok:
            with self._lock:
                self._record_fallback_locked("non_tensor_schedule")
            return self._run_eager_rollout(step_fn, x_init, n_steps, schedule, static_kw, callback)

        # Conditional WHILE graph mode (CUDA 12.4+/13.0 hook via while_backend).
        if mode == "while":
            if self._while_backend is not None:
                with self._lock:
                    self._while_launches += 1
                    self._graph_launches += 1
                with _diffusion_capture_guard():
                    out_w = self._while_backend(step_fn, x_init, n_steps, sched_tensor, static_kw)
                return out_w.clone() if clone_output else out_w
            with self._lock:
                self._record_fallback_locked("while_backend_unavailable")
            return self._run_eager_rollout(step_fn, x_init, n_steps, schedule, static_kw, callback)

        unroll_k = int(mode)  # 1, 4, or 8
        can_use_cuda = bool(x_init.is_cuda and torch.cuda.is_available())
        if not can_use_cuda and self._capture_backend is None:
            with self._lock:
                self._record_fallback_locked("no_cuda_backend")
            return self._run_eager_rollout(step_fn, x_init, n_steps, schedule, static_kw, callback)

        st_sig, st_refs_eps, _, st_ok = _inspect_tree(
            static_kw,
            is_static=True,
            rollout_gen=0,
            allow_versionless_static=(cond_epoch is not None),
        )
        if not st_ok:
            with self._lock:
                self._record_fallback_locked("uncacheable_conditioning")
            return self._run_eager_rollout(step_fn, x_init, n_steps, schedule, static_kw, callback)

        n_chunks = n_steps // unroll_k
        tail = n_steps - n_chunks * unroll_k
        x_layout = _tensor_layout_contract(x_init)
        s_layout = _tensor_layout_contract(sched_tensor) if sched_tensor is not None else None
        stream_id = 0
        if can_use_cuda:
            try:
                stream_id = int(torch.cuda.current_stream(x_init.device).cuda_stream)
            except Exception:
                stream_id = 0
        key = (unroll_k, x_layout, s_layout, st_sig, cond_epoch, stream_id, id(step_fn))

        def _entry_valid(entry: dict[str, Any]) -> bool:
            if entry.get("cond_epoch") != cond_epoch:
                return False
            for ref, saved_ep in zip(entry["static_refs"], entry["static_epochs"]):
                t = ref() if ref is not None else None
                if t is None:
                    return False
                is_inf, ver = _safe_version(t)
                saved_ver = saved_ep[6]
                if saved_ver is not None and (is_inf or ver is None or int(ver) != int(saved_ver)):
                    return False
                if int(t.data_ptr()) != int(saved_ep[2]):
                    return False
            return True

        cur = x_init
        if n_chunks > 0:
            with self._lock:
                entry = self._chunk_graphs.get(key)
                if entry is not None and not _entry_valid(entry):
                    self._chunk_graphs.pop(key, None)
                    self._retire_rollout_entry_locked(entry)
                    self._invalidations += 1
                    entry = None
                if entry is None:
                    # Allocate ping-pong buffers (buf_a holds input + final output after even k).
                    buf_a = x_init.detach().clone()
                    buf_b = x_init.detach().clone()
                    sched_buf = (
                        sched_tensor[:unroll_k].detach().clone()
                        if sched_tensor is not None
                        else None
                    )
                    owned_kw = _clone_owned_static_tree(static_kw)

                    def _chunk_body() -> torch.Tensor:
                        c = buf_a
                        for j in range(unroll_k):
                            nxt = step_fn(c, sched_buf[j], **owned_kw) if sched_buf is not None else step_fn(c, **owned_kw)
                            dst = buf_b if (j & 1) == 0 else buf_a
                            dst.copy_(nxt)
                            c = dst
                        return c

                    try:
                        with _diffusion_capture_guard():
                            if self._capture_backend is not None:
                                graph_obj, out_ref = self._capture_backend(
                                    _chunk_body, buf_a, buf_b, sched_buf, unroll_k
                                )
                            else:
                                dev = x_init.device
                                cur_s = torch.cuda.current_stream(dev)
                                side_s = torch.cuda.Stream(device=dev)
                                side_s.wait_stream(cur_s)
                                with torch.cuda.stream(side_s):
                                    for _ in range(self.warmup_iters):
                                        _chunk_body()
                                cur_s.wait_stream(side_s)
                                graph_obj = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(graph_obj, stream=side_s):
                                    out_ref = _chunk_body()
                                cur_s.wait_stream(side_s)
                    except Exception:
                        self._record_fallback_locked("capture_failed")
                        return self._run_eager_rollout(step_fn, x_init, n_steps, schedule, static_kw, callback)

                    completion_ev = None
                    if can_use_cuda:
                        try:
                            completion_ev = torch.cuda.Event()
                        except Exception:
                            completion_ev = None
                    entry = {
                        "graph": graph_obj,
                        "buf_a": buf_a,
                        "buf_b": buf_b,
                        "sched_buf": sched_buf,
                        "owned_kw": owned_kw,
                        "out_ref": out_ref,
                        "static_refs": tuple(r for r, _ in st_refs_eps),
                        "static_epochs": tuple(ep for _, ep in st_refs_eps),
                        "cond_epoch": cond_epoch,
                        "completion": completion_ev,
                        "device": x_init.device,
                        "is_cuda": can_use_cuda,
                    }
                    self._chunk_graphs[key] = entry
                    self._captures += 1
                    while len(self._chunk_graphs) > 4:
                        _, evicted = self._chunk_graphs.popitem(last=False)
                        self._retire_rollout_entry_locked(evicted)

                ev = entry.get("completion")
                if ev is not None and entry.get("is_cuda") and torch.cuda.is_available():
                    torch.cuda.current_stream(entry["device"]).wait_event(ev)
                try:
                    entry["buf_a"].copy_(cur)
                    for ci in range(n_chunks):
                        off = ci * unroll_k
                        if entry["sched_buf"] is not None and sched_tensor is not None:
                            entry["sched_buf"].copy_(sched_tensor[off : off + unroll_k])
                        with _diffusion_capture_guard():
                            entry["graph"].replay()
                        self._chunk_replays += 1
                        self._graph_launches += 1
                        if entry["out_ref"] is not entry["buf_a"]:
                            entry["buf_a"].copy_(entry["out_ref"])
                    cur = entry["buf_a"].clone() if (clone_output or tail > 0) else entry["buf_a"]
                finally:
                    if ev is not None and entry.get("is_cuda") and torch.cuda.is_available():
                        ev.record(torch.cuda.current_stream(entry["device"]))

        if tail > 0:
            off_tail = n_chunks * unroll_k
            for j in range(tail):
                step_i = off_tail + j
                if sched_tensor is not None:
                    cur = step_fn(cur, sched_tensor[step_i], **static_kw)
                else:
                    cur = step_fn(cur, **static_kw)
            with self._lock:
                self._tail_steps += tail

        return cur

    def reset(self) -> None:
        with self._lock:
            for entry in self._chunk_graphs.values():
                self._retire_rollout_entry_locked(entry)
            self._chunk_graphs.clear()

    def clear(self) -> None:
        self.reset()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.effective_mode(),
                "captures": self._captures,
                "chunk_replays": self._chunk_replays,
                "graph_launches": self._graph_launches,
                "while_launches": self._while_launches,
                "tail_steps": self._tail_steps,
                "eager_steps": self._eager_steps,
                "invalidations": self._invalidations,
                "fallbacks": self._fallbacks,
                "fallback_reasons": dict(self._fallback_reasons),
                "entries": len(self._chunk_graphs),
            }


def clear_all_diffusion_graphs() -> None:
    """Synchronize CUDA and release all active :class:`DiffusionGraphRunner` and bias caches."""
    _sync_cuda_device()
    with _GLOBAL_REGISTRY_LOCK:
        runners = list(_LIVE_DIFFUSION_GRAPH_RUNNERS)
        caches = list(_LIVE_BIAS_CACHES)
        rollouts = list(_LIVE_ROLLOUT_GRAPHS)
        hooks = list(_GRAPH_CLEAR_HOOKS)
    for runner in runners:
        try:
            runner.reset()
        except Exception:
            pass
    for cache in caches:
        try:
            cache.reset()
        except Exception:
            pass
    for rg in rollouts:
        try:
            rg.reset()
        except Exception:
            pass
    for hook in hooks:
        try:
            hook()
        except Exception:
            pass


__all__ = [
    "DiffusionGraphRunner",
    "MultiStepRolloutGraph",
    "PairBiasHoistCache",
    "ParentBiasHoistScope",
    "can_share_batch_bias",
    "clear_all_diffusion_graphs",
    "current_parent_hoist_scope",
    "diffusion_graph_enabled",
    "hoist_scope_context",
    "is_in_diffusion_capture",
    "is_recording_capture_masks",
    "lookup_capture_mask_classification",
    "make_pair_epoch",
    "record_capture_mask_classification",
    "register_graph_clear_hook",
    "resolve_parent_hoist_inputs",
    "resolve_rollout_steps",
]
