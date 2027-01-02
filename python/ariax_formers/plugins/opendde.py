# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Lightweight Layer-2 zero-patch plugin for **OpenDDE**.

Hooks OpenDDE's ``PairformerStack``, ``MSAModule``, ``TemplateEmbedder``,
``DiffusionTransformer``, and ``OpenDDE`` classes lazily on first forward by
delegating directly to :func:`ariax_formers.torch.convert.convert` with
``verify=False`` (automatically honoring ``AFM_VERIFY=1`` when set).

Zero eager ``torch`` / ``jax`` / ``numpy`` imports at module import time.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import os
import sys
import threading
import types
from typing import Any, Mapping
import weakref

from ariax_formers.core.env import (
    hoist_inference_tensors_enabled,
    native_trunk_enabled,
    package_uses_explicit_api,
)
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    current_patch_source,
    is_instance_method_patched,
    patch_instance_method,
    patch_source_scope,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    check_plugin_backend_eligibility,
    register_plugin,
)
from ariax_formers.plugins._patch_helpers import should_skip_lazy_autopatch

_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("opendde.model.modules.pairformer", "PairformerStack"),
    ("opendde.model.modules.pairformer", "MSAModule"),
    ("opendde.model.modules.pairformer", "TemplateEmbedder"),
    ("opendde.model.modules.transformer", "DiffusionTransformer"),
    ("opendde.model.modules.transformer", "AtomTransformer"),
    ("opendde.model.modules.diffusion", "DiffusionModule"),
    ("opendde.model.opendde", "OpenDDE"),
)

_STATE_LOCK = threading.RLock()
_SEEN_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_CONVERTED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_DIFF_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_DIFF_GRAPH_RUNNERS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_KABSCH_ALIAS_MODULES: tuple[str, ...] = ("opendde.runner.finetune", "runner.finetune")
_KABSCH_WRAPPED_PAIRS: list[tuple[Any, Any]] = []


def _opendde_diff_graph_enabled() -> bool:
    raw = os.environ.get("AFM_OPENDDE_DIFF_GRAPH", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    try:
        from ariax_formers.torch.diffusion_graph import diffusion_graph_enabled

        return diffusion_graph_enabled()
    except ImportError:
        return True


def _try_get_diff_graph_runner(inst: Any, *, capture_backend: Any = None) -> Any | None:
    if not _opendde_diff_graph_enabled():
        return None
    with _STATE_LOCK:
        existing = _DIFF_GRAPH_RUNNERS.get(inst)
        if existing is not None:
            return existing
    try:
        from ariax_formers.torch.diffusion_graph import DiffusionGraphRunner

        runner = DiffusionGraphRunner(owner=inst, capture_backend=capture_backend)
        with _STATE_LOCK:
            _DIFF_GRAPH_RUNNERS[inst] = runner
        return runner
    except ImportError:
        return None


_OPENDDE_DYNAMIC_KWARGS: frozenset[str] = frozenset({
    "x_noisy",
    "r_noisy",
    "noised_atom_coords",
    "t_hat_noise_level",
    "sigma",
    "times",
    "timestep",
})


def _contains_tensor(val: Any, torch_mod: Any, _seen: set[int] | None = None) -> bool:
    if isinstance(val, torch_mod.Tensor):
        return True
    if isinstance(val, functools.partial):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            return any(_contains_tensor(x, torch_mod, seen) for x in val.args) or any(
                _contains_tensor(v, torch_mod, seen) for v in val.keywords.values()
            )
        finally:
            seen.remove(oid)
    if isinstance(val, (tuple, list, dict)):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            items = val.values() if isinstance(val, dict) else val
            return any(_contains_tensor(x, torch_mod, seen) for x in items)
        finally:
            seen.remove(oid)
    return False


def _partition_opendde_inputs(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any], dict[str, Any]]:
    """Split ``DiffusionModule`` inputs into dynamic step tensors vs static conditioning."""
    dyn_kw: dict[str, Any] = {}
    static_kw: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in _OPENDDE_DYNAMIC_KWARGS:
            dyn_kw[k] = v
        else:
            static_kw[k] = v
    return args, dyn_kw, static_kw


def _partition_opendde_call(
    fn: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    torch_mod: Any,
    *,
    opaque_out: dict[str, frozenset[Any]] | None = None,
) -> tuple[
    tuple[Any, ...],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    list[tuple[str, bool]],
] | None:
    """Bind OpenDDE ``DiffusionModule`` positional & keyword args cleanly by signature.

    Routes tensor-bearing non-dynamic conditioning (e.g. ``trunk_embeddings``,
    ``z_trunk``, ``z``, ``s_trunk``) through ``semi_static_kwargs`` even when passed
    positionally so fold changes trigger ``ss_copies > 0`` and hoist bias refresh.
    """
    sig = None
    try:
        from ariax_formers.torch.diffusion_graph import _get_cached_sig

        sig = _get_cached_sig(fn)
    except Exception:
        sig = None
    if sig is None:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return None

    params = list(sig.parameters.values())
    wants_self = bool(
        not isinstance(fn, types.MethodType)
        and not (isinstance(fn, functools.partial) and fn.args and fn.args[0] is inst)
        and params
        and params[0].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and params[0].name in ("self", "cls")
    )
    try:
        bound = sig.bind_partial(inst, *args, **kwargs) if wants_self else sig.bind_partial(*args, **kwargs)
    except TypeError:
        return None
    items: dict[str, Any] = dict(bound.arguments)
    if wants_self and params:
        items.pop(params[0].name, None)
    if any(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) and p.name in items
        for p in params
    ):
        return None

    pos_only_names = [
        p.name
        for p in params
        if p.kind == inspect.Parameter.POSITIONAL_ONLY and (not wants_self or p.name != params[0].name)
    ]
    dyn_args: list[Any] = []
    dyn_kw: dict[str, Any] = {}
    semi_kw: dict[str, Any] = {}
    static_kw: dict[str, Any] = {}
    pos_order: list[tuple[str, bool]] = []
    for name, val in items.items():
        if name in _OPENDDE_DYNAMIC_KWARGS:
            if name in pos_only_names:
                dyn_args.append(val)
                pos_order.append((name, True))
            elif isinstance(val, torch_mod.Tensor):
                dyn_kw[name] = val
            else:
                static_kw[name] = val
                if name in pos_only_names:
                    pos_order.append((name, True))
            continue
        if opaque_out is not None and isinstance(val, dict) and name == "input_feature_dict":
            from ariax_formers.plugins.boltz2 import _split_mixed_mapping_for_graph

            sub_semi, sub_static, sub_op = _split_mixed_mapping_for_graph(val, torch_mod)
            if sub_op:
                opaque_out[name] = sub_op
                if sub_semi:
                    semi_kw[f"__mixed_semi__{name}"] = sub_semi
                static_kw[f"__mixed_static__{name}"] = sub_static
                static_kw[f"__mixed_opaque__{name}"] = tuple(sorted(str(x) for x in sub_op))
                if name in pos_only_names:
                    pos_order.append((name, True))
                continue
        if _contains_tensor(val, torch_mod):
            semi_kw[name] = val
        else:
            static_kw[name] = val
        if name in pos_only_names:
            pos_order.append((name, True))
    return tuple(dyn_args), dyn_kw, semi_kw, static_kw, pos_order


def _build_opendde_call(
    d_args: tuple[Any, ...],
    all_kw: Mapping[str, Any],
    pos_order: list[tuple[str, bool]],
    *,
    opaque_map: Mapping[str, frozenset[Any]] | None = None,
    read_log: list[Any] | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if opaque_map:
        from ariax_formers.plugins.boltz2 import _reconstruct_mixed_kwargs

        call_kw = _reconstruct_mixed_kwargs(
            all_kw, opaque_map, read_log if read_log is not None else []
        )
    else:
        call_kw = dict(all_kw)
    if not pos_order:
        return d_args, call_kw
    call_args: list[Any] = []
    pos_idx = 0
    for pname, _ in pos_order:
        if pname in call_kw:
            call_args.append(call_kw.pop(pname))
        elif pos_idx < len(d_args):
            call_args.append(d_args[pos_idx])
            pos_idx += 1
    while pos_idx < len(d_args):
        call_args.append(d_args[pos_idx])
        pos_idx += 1
    return tuple(call_args), call_kw


def _opendde_diffusion_epoch(inst: Any) -> tuple[Any, ...]:
    try:
        from ariax_formers.torch.weight_cache import _module_weight_epoch

        return (id(inst), _module_weight_epoch(inst))
    except Exception:
        return (id(inst), 0)


def _enter_opendde_hoist_scope(inst: Any, fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Enter a parent-scope pair-bias hoist context for persistent ``z_pair`` (lazy import)."""
    try:
        from ariax_formers.torch.diffusion_graph import (
            hoist_scope_context,
            resolve_parent_hoist_inputs,
        )

        z_pair, extra_bias = resolve_parent_hoist_inputs(fn, inst, args, kwargs)
        if z_pair is None:
            return contextlib.nullcontext()
        return hoist_scope_context(
            z_pair, parent_module=inst, extra_bias=extra_bias, trusted_passthrough=True
        )
    except Exception:
        return contextlib.nullcontext()


def _install_opendde_graph_forward(
    inst: Any,
    resolved_forward: Any,
    *,
    plugin_name: str = "opendde",
    capture_backend: Any = None,
) -> Any:
    """Install a stable instance-level ``DiffusionGraphRunner`` wrapper on ``DiffusionModule``."""
    runner = _try_get_diff_graph_runner(inst, capture_backend=capture_backend)
    if runner is None or not callable(resolved_forward):
        return resolved_forward
    if is_instance_method_patched(inst, "forward", owner_plugin=plugin_name):
        return getattr(inst, "forward", resolved_forward)

    def _wrapper_factory(orig_attr: Any) -> Any:
        target = resolved_forward if callable(resolved_forward) else orig_attr

        def _graph_forward(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            import torch as _torch

            grad_on = bool(_torch.is_grad_enabled() and not _torch.is_inference_mode_enabled())
            if (
                not native_trunk_enabled()
                or not _opendde_diff_graph_enabled()
                or getattr(self_mod, "training", False)
                or grad_on
            ):
                if native_trunk_enabled() and not getattr(self_mod, "training", False) and not grad_on:
                    with _enter_opendde_hoist_scope(self_mod, target, args, kwargs):
                        return target(*args, **kwargs)
                return target(*args, **kwargs)
            opaque_map: dict[str, frozenset[Any]] = {}
            part = _partition_opendde_call(
                target, self_mod, args, kwargs, _torch, opaque_out=opaque_map
            )
            if part is None:
                with _enter_opendde_hoist_scope(self_mod, target, args, kwargs):
                    return target(*args, **kwargs)
            dyn_args, dyn_kw, semi_kw, static_kw, pos_order = part
            read_log: list[Any] = []

            def _opendde_step(*d_args: Any, **all_kw: Any) -> Any:
                call_args, call_kw = _build_opendde_call(
                    d_args, all_kw, pos_order, opaque_map=opaque_map, read_log=read_log
                )
                with _enter_opendde_hoist_scope(self_mod, target, call_args, call_kw):
                    return target(*call_args, **call_kw)

            from ariax_formers.plugins.boltz2 import _OpaqueMetadataRead

            try:
                step_out = runner.run_step(
                    _opendde_step,
                    dyn_args,
                    dynamic_kwargs=dyn_kw,
                    semi_static_kwargs=semi_kw,
                    static_kwargs=static_kw,
                    epoch_key=_opendde_diffusion_epoch(self_mod),
                    clone_output=True,
                    allow_inference_semi_static=hoist_inference_tensors_enabled(),
                    weight_module=self_mod,
                )
            except _OpaqueMetadataRead:
                with _enter_opendde_hoist_scope(self_mod, target, args, kwargs):
                    return target(*args, **kwargs)
            if read_log:
                with _enter_opendde_hoist_scope(self_mod, target, args, kwargs):
                    return target(*args, **kwargs)
            return step_out

        try:
            functools.update_wrapper(_graph_forward, target)
        except Exception:
            pass
        return _graph_forward

    if patch_instance_method(inst, "forward", _wrapper_factory, owner_plugin=plugin_name, strict=False):
        with _STATE_LOCK:
            _DIFF_PATCHED_INSTANCES.add(inst)
        return getattr(inst, "forward", resolved_forward)
    return resolved_forward


def _explicit_api_opted_out(inst: Any) -> bool:
    cls_mod = getattr(type(inst), "__module__", "") or ""
    if cls_mod and package_uses_explicit_api(cls_mod):
        return True
    return package_uses_explicit_api("opendde")


class OpenDDEPlugin(UpstreamPlugin):
    """Reversible zero-patch Layer-2 plugin delegating OpenDDE modules to ``convert()``."""

    name = "opendde"
    layer = 2
    trigger_modules = (
        "opendde.model.modules.pairformer",
        "opendde.model.modules.transformer",
        "opendde.model.modules.diffusion",
        "opendde.model.opendde",
        "opendde.model.utils",
        "opendde.metrics.rmsd",
    )

    def patch(self, *, strict: bool = False) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig

        patched: list[str] = []
        new_kabsch_pairs: list[tuple[Any, Any]] = []
        seen_classes: set[int] = set()
        found_any = False

        with PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in _TARGET_CLASSES:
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
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_wrapper(
                    orig_fn: Any,
                    _cls_name: str = cls_name,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        if not native_trunk_enabled() or _explicit_api_opted_out(inst):
                            return orig_fn(inst, *args, **kwargs)
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if getattr(inst, "training", False):
                            return orig_fn(inst, *args, **kwargs)
                        # Note: OPENDDE_KERNEL=0 and OPENDDE_KERNEL=auto are both safe here because
                        # native dispatch fails open cleanly whenever an op or layout is unsupported.
                        with _STATE_LOCK:
                            already_seen = inst in _SEEN_INSTANCES
                            if not already_seen:
                                _SEEN_INSTANCES.add(inst)
                        if not already_seen:
                            inst_dict = getattr(inst, "__dict__", None)
                            before_fwd = inst_dict.get("forward") if isinstance(inst_dict, dict) else None
                            if _cls_name == "DiffusionTransformer" and not is_instance_method_patched(inst, "forward"):
                                try:
                                    from ariax_formers.plugins import boltz2 as _b2

                                    if _b2.detect_diffusion_transformer_module(inst, attn_mask_bias=-1e9) is not None:
                                        with patch_source_scope(cls_src):
                                            res = _b2.patch_diffusion_transformer_module(
                                                inst,
                                                plugin_name=self.name,
                                                orig_registry=_ORIGINAL_INST_FORWARDS,
                                                attn_mask_bias=-1e9,
                                            )
                                        if res.active:
                                            with _STATE_LOCK:
                                                _DIFF_PATCHED_INSTANCES.add(inst)
                                            return inst.forward(*args, **kwargs)
                                except Exception:
                                    pass
                            elif _cls_name == "AtomTransformer" and not is_instance_method_patched(inst, "forward"):
                                try:
                                    from ariax_formers.plugins import boltz2 as _b2

                                    if _b2.detect_atom_transformer_module(
                                        inst, default_kv_mode="chained", attn_mask_bias=-1e9
                                    ) is not None:
                                        with patch_source_scope(cls_src):
                                            res = _b2.patch_atom_transformer_module(
                                                inst,
                                                plugin_name=self.name,
                                                orig_registry=_ORIGINAL_INST_FORWARDS,
                                                default_kv_mode="chained",
                                                attn_mask_bias=-1e9,
                                            )
                                        if res.active:
                                            with _STATE_LOCK:
                                                _DIFF_PATCHED_INSTANCES.add(inst)
                                            return inst.forward(*args, **kwargs)
                                except Exception:
                                    pass
                            try:
                                from ariax_formers.torch.convert import convert

                                with patch_source_scope(cls_src):
                                    rep = convert(inst, verify=False, verbose=False)
                                if getattr(rep, "total_converted", 0) > 0:
                                    with _STATE_LOCK:
                                        _CONVERTED_INSTANCES.add(inst)
                            except Exception:
                                return orig_fn(inst, *args, **kwargs)
                            after_fwd = inst_dict.get("forward") if isinstance(inst_dict, dict) else None
                            resolved_fwd = (
                                after_fwd
                                if (after_fwd is not None and after_fwd is not before_fwd and callable(after_fwd))
                                else None
                            )
                            if _cls_name == "DiffusionModule":
                                target_fwd = (
                                    resolved_fwd
                                    if resolved_fwd is not None
                                    else functools.partial(orig_fn, inst)
                                )
                                with patch_source_scope(cls_src):
                                    wrapped_fwd = _install_opendde_graph_forward(
                                        inst, target_fwd, plugin_name=self.name
                                    )
                                with _enter_opendde_hoist_scope(inst, orig_fn, args, kwargs):
                                    if callable(wrapped_fwd):
                                        return wrapped_fwd(*args, **kwargs)
                                    return target_fwd(*args, **kwargs)
                            if resolved_fwd is not None:
                                return resolved_fwd(*args, **kwargs)
                        if _cls_name == "DiffusionModule":
                            with _enter_opendde_hoist_scope(inst, orig_fn, args, kwargs):
                                return orig_fn(inst, *args, **kwargs)
                        return orig_fn(inst, *args, **kwargs)

                    return _cls_forward

                orig_forward = cls.forward
                PATCH_MANAGER.patch_attr(
                    cls,
                    "forward",
                    _make_wrapper(orig_forward),
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                patched.append(f"{mod_name}.{cls_name}.forward")

            try:
                from ariax_formers.plugins import boltz2 as _b2

                pre_rmsd_mod = sys.modules.get("opendde.metrics.rmsd")
                pre_rmsd_wra = (
                    getattr(pre_rmsd_mod, "weighted_rigid_align", None)
                    if pre_rmsd_mod is not None
                    else None
                )
                kabsch_added = _b2._patch_weighted_rigid_align_symbols(
                    self.name,
                    (("opendde.metrics.rmsd", "weighted_rigid_align"),),
                    self._patched_symbols,
                )
                rmsd_mod = sys.modules.get("opendde.metrics.rmsd")
                rmsd_wra = getattr(rmsd_mod, "weighted_rigid_align", None) if rmsd_mod is not None else None
                if (
                    "opendde.metrics.rmsd.weighted_rigid_align" in kabsch_added
                    and callable(rmsd_wra)
                ):
                    orig_rmsd_wra = (
                        pre_rmsd_wra if callable(pre_rmsd_wra) else getattr(rmsd_wra, "__wrapped__", None)
                    )
                    if callable(orig_rmsd_wra) and orig_rmsd_wra is not rmsd_wra:
                        new_kabsch_pairs.append((orig_rmsd_wra, rmsd_wra))
                if kabsch_added:
                    found_any = True
                    patched.extend(kabsch_added)
            except Exception:
                pass

        if new_kabsch_pairs:
            with _STATE_LOCK:
                _KABSCH_WRAPPED_PAIRS.extend(new_kabsch_pairs)

        if patched:
            self._patched_symbols.extend(s for s in patched if s not in self._patched_symbols)
            self._active = True
            self._mark_patch_source(current_patch_source())
            return PatchResult(
                self.name,
                active=True,
                reason="patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        if self._active:
            return PatchResult(
                self.name,
                active=True,
                reason="already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        if found_any:
            return PatchResult(self.name, active=False, reason="already_owned")
        reason = "opendde_not_installed"
        if strict:
            raise RuntimeError(f"OpenDDE plugin unavailable: {reason}")
        return PatchResult(self.name, active=False, reason=reason)

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            to_unconvert = list(_CONVERTED_INSTANCES)
            to_unpatch_diff = list(_DIFF_PATCHED_INSTANCES)
            runners = list(_DIFF_GRAPH_RUNNERS.values())
            _CONVERTED_INSTANCES.clear()
            _DIFF_PATCHED_INSTANCES.clear()
            _SEEN_INSTANCES.clear()
            _DIFF_GRAPH_RUNNERS.clear()
        for runner in runners:
            try:
                runner.reset()
            except Exception:
                pass
        for inst in to_unpatch_diff:
            unpatch_instance_method(inst, "forward", self.name)
            _ORIGINAL_INST_FORWARDS.pop(inst, None)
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
        with _STATE_LOCK:
            kabsch_pairs = list(_KABSCH_WRAPPED_PAIRS)
            _KABSCH_WRAPPED_PAIRS.clear()
        for alias_mod_name in _KABSCH_ALIAS_MODULES:
            alias_mod = sys.modules.get(alias_mod_name)
            if alias_mod is None:
                continue
            cur_wra = getattr(alias_mod, "weighted_rigid_align", None)
            for orig_fn, wrapper_fn in reversed(kabsch_pairs):
                if cur_wra is wrapper_fn:
                    setattr(alias_mod, "weighted_rigid_align", orig_fn)
                    break
        self._patched_symbols.clear()
        self._active = False
        self._clear_patch_source()
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(OpenDDEPlugin())


def patch_opendde(*, strict: bool = False) -> PatchResult:
    """Install reversible zero-patch Layer-2 hooks for **OpenDDE**."""
    from ariax_formers.plugins import patch_target

    return patch_target("opendde", strict=strict)


def unpatch_opendde() -> PatchResult:
    """Restore all patched **OpenDDE** classes and converted module instances."""
    return PLUGIN.unpatch()


__all__ = [
    "OpenDDEPlugin",
    "PLUGIN",
    "patch_opendde",
    "unpatch_opendde",
]
