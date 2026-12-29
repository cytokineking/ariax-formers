# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Reversible Layer-2 neural-network plugin for **RF3 / RFD3 / RFD3-NA**.

Covers Foundry / AtomWorks structural modules:
  - Pairformer trunks (``48xC128`` RF3 and ``2L`` RFD3 Pairformer) via ``convert()``.
  - ``24xC768`` DiT (``QK-Norm`` / ``noResidual`` dialect) with exact PyTorch
    QK-RMSNorm/LayerNorm attention fallback when ``no_residual=True``.
  - ``AtomWindowAttn`` / ``AtomTransformer`` via ``convert()``.
  - Sparse atomic kNN attention routing cleanly to
    :func:`ariax_formers.torch.sparse_edge_ops.edge_attention`.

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
    is_instance_method_patched,
    patch_instance_method,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    check_plugin_backend_eligibility,
    register_plugin,
)

PLUGIN_NAME = "rf3_rfd3"
_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("rf3.model.rf3", "RF3"),
    ("rf3.model.RF3", "RF3"),
    ("rf3.model.layers.pairformer_layers", "PairformerStack"),
    ("rf3.model.layers.pairformer_layers", "PairformerBlock"),
    ("rf3.model.layers.diffusion_module", "DiffusionTransformer"),
    ("rf3.model.layers.diffusion_module", "AtomWindowAttention"),
    ("rf3.model.layers.diffusion_module", "SparseAtomAttention"),
    ("rf3.model.layers.af3_diffusion_transformer", "AF3DiffusionTransformer"),
    ("rf3.model.layers.af3_diffusion_transformer", "DiffusionTransformer"),
    ("rfd3.model.rfd3", "RFD3"),
    ("rfd3.model.RFD3", "RFD3"),
    ("rfd3.model.layers.pairformer_layers", "PairformerStack"),
    ("rfd3.model.layers.pairformer_layers", "PairformerBlock"),
    ("rfd3.model.layers.diffusion_module", "DiffusionTransformer"),
    ("rfd3.model.layers.diffusion_module", "AtomWindowAttention"),
    ("rfd3.model.layers.af3_diffusion_transformer", "AF3DiffusionTransformer"),
    ("rfd3.model.layers.af3_diffusion_transformer", "DiffusionTransformer"),
    ("rfd3na.model.rfd3na", "RFD3NA"),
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
    for pkg in ("rf3", "rfd3", "rfd3na"):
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
            hooks = getattr(sub, attr, None)
            if hooks:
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


def detect_rf3_dialect(mod: Any) -> str | None:
    """Structurally detect an RF3 / RFD3 / RFD3-NA module dialect."""
    layers = _get_layers(mod)
    if layers is not None:
        blk0 = layers[0]
        has_tri = (
            hasattr(blk0, "tri_mul_out")
            and hasattr(blk0, "tri_mul_in")
            and (hasattr(blk0, "tri_att_start") or hasattr(blk0, "triangle_attention_starting_node"))
        )
        if has_tri:
            if len(layers) == 2:
                return "rfd3_pairformer_2l"
            return "pairformer_c128"
        has_qk_norm = bool(
            getattr(blk0, "use_qk_norm", False)
            or getattr(mod, "use_qk_norm", False)
            or hasattr(blk0, "q_norm")
            or hasattr(blk0, "k_norm")
        )
        no_res = bool(
            getattr(blk0, "no_residual", False)
            or getattr(mod, "no_residual", False)
            or getattr(blk0, "use_residual", True) is False
            or getattr(mod, "use_residual", True) is False
        )
        if has_qk_norm or no_res:
            return "dit_qknorm_nores"
        if hasattr(mod, "w_q") and hasattr(mod, "w_k"):
            return "atom_window_attn"
        if hasattr(blk0, "q_proj") and hasattr(blk0, "k_proj") and hasattr(blk0, "v_proj"):
            return "atom_window_attn"
    if (
        hasattr(mod, "tri_mul_out")
        and hasattr(mod, "tri_mul_in")
        and (hasattr(mod, "tri_att_start") or hasattr(mod, "triangle_attention_starting_node"))
    ):
        return "pairformer_c128"
    if (
        all(hasattr(mod, attr) for attr in ("q_proj", "k_proj", "v_proj", "out_proj"))
        and any(hasattr(mod, h) for h in ("num_heads", "n_heads", "no_heads"))
    ):
        return "sparse_atom_attn"
    if hasattr(mod, "w_q") and hasattr(mod, "w_k"):
        return "atom_window_attn"
    return None


def _run_sparse_atom_attention(
    mod: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[bool, Any, str]:
    allowed = frozenset({"x", "nbr_idx", "edge_bias", "nbr_mask"})
    if not set(kwargs.keys()).issubset(allowed) or len(args) > 4:
        return False, None, "sparse_unknown_signature"
    bound: dict[str, Any] = {}
    for name, val in zip(("x", "nbr_idx", "edge_bias", "nbr_mask"), args):
        bound[name] = val
    for k, v in kwargs.items():
        if k in bound:
            return False, None, "sparse_duplicate_arg"
        bound[k] = v
    x = bound.get("x")
    nbr_idx = bound.get("nbr_idx")
    if x is None or nbr_idx is None:
        return False, None, "sparse_missing_inputs"
    if not (hasattr(x, "shape") and x.ndim >= 2 and x.is_floating_point()):
        return False, None, "sparse_invalid_x"
    if not (hasattr(nbr_idx, "shape") and nbr_idx.ndim == x.ndim):
        return False, None, "sparse_invalid_nbr_idx"
    h = getattr(mod, "num_heads", getattr(mod, "n_heads", getattr(mod, "no_heads", None)))
    if not isinstance(h, int) or h < 1:
        return False, None, "sparse_missing_heads"
    q_proj = getattr(mod, "q_proj", None)
    k_proj = getattr(mod, "k_proj", None)
    v_proj = getattr(mod, "v_proj", None)
    out_proj = getattr(mod, "out_proj", None)
    if None in (q_proj, k_proj, v_proj, out_proj):
        return False, None, "sparse_missing_projs"
    q_out = int(q_proj.out_features)
    v_out = int(v_proj.out_features)
    if q_out % h != 0 or v_out % h != 0:
        return False, None, "sparse_head_divisibility"
    from ariax_formers.torch.sparse_edge_ops import edge_attention

    lead = tuple(x.shape[:-2])
    n = int(x.shape[-2])
    q = q_proj(x).reshape(*lead, n, h, q_out // h)
    k = k_proj(x).reshape(*lead, n, h, q_out // h)
    v = v_proj(x).reshape(*lead, n, h, v_out // h)
    out = edge_attention(
        q,
        k,
        v,
        nbr_idx,
        edge_bias=bound.get("edge_bias"),
        nbr_mask=bound.get("nbr_mask"),
        scale=getattr(mod, "scale", None),
    )
    return True, out_proj(out.reshape(*lead, n, v_out)), "ok"


def _dispatch_rf3_call(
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

    dialect = detect_rf3_dialect(inst)
    if dialect is None:
        record_decline(PLUGIN_NAME, "forward", "unknown_rf3_dialect")
        return orig_fn(*args, **kwargs)

    if dialect == "sparse_atom_attn":
        ok, out, reason = _run_sparse_atom_attention(inst, args, kwargs)
        if ok:
            record_dispatch(PLUGIN_NAME, "sparse_atom_attn", "sparse_edge")
            return out
        record_decline(PLUGIN_NAME, "sparse_atom_attn", reason)
        return orig_fn(*args, **kwargs)

    if dialect == "dit_qknorm_nores":
        if any(
            bool(getattr(blk, "no_residual", False)) or getattr(blk, "use_residual", True) is False
            for blk in (_get_layers(inst) or ())
        ) or bool(getattr(inst, "no_residual", False)) or getattr(inst, "use_residual", True) is False:
            record_decline(PLUGIN_NAME, "dit_qknorm_nores", "dit_no_residual_fallback")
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


def convert_rf3_module(mod: Any) -> PatchResult:
    """Reversibly shim a single RF3 / RFD3 / RFD3-NA ``nn.Module`` instance."""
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
    dialect = detect_rf3_dialect(mod)
    if dialect is None:
        record_decline(PLUGIN_NAME, "convert", "unknown_rf3_dialect")
        return PatchResult(PLUGIN_NAME, active=False, reason="unknown_rf3_dialect")

    def _factory(orig_attr: Any) -> Any:
        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            target = (
                orig_attr
                if not hasattr(orig_attr, "__get__")
                else functools.partial(orig_attr, self_mod)
            )
            return _dispatch_rf3_call(self_mod, target, args, kwargs)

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
    if is_instance_method_patched(mod, "forward", owner_plugin=PLUGIN_NAME):
        return PatchResult(PLUGIN_NAME, active=True, reason="already_patched")
    return PatchResult(PLUGIN_NAME, active=False, reason="patch_failed")


class Rf3Rfd3Plugin(UpstreamPlugin):
    """Reversible Layer-2 plugin for **RF3 / RFD3 / RFD3-NA**."""

    name = PLUGIN_NAME
    layer = 2
    trigger_modules = (
        "rf3.model.rf3",
        "rf3.model.RF3",
        "rf3.model.layers.pairformer_layers",
        "rf3.model.layers.diffusion_module",
        "rf3.model.layers.af3_diffusion_transformer",
        "rfd3.model.rfd3",
        "rfd3.model.RFD3",
        "rfd3.model.layers.pairformer_layers",
        "rfd3.model.layers.diffusion_module",
        "rfd3.model.layers.af3_diffusion_transformer",
        "rfd3na.model.rfd3na",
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
                        return _dispatch_rf3_call(
                            inst,
                            functools.partial(orig_fn, inst),
                            args,
                            kwargs,
                        )

                    return _cls_forward

                PATCH_MANAGER.patch_attr(
                    cls,
                    "forward",
                    _make_wrapper(cls.forward),
                    owner_plugin=self.name,
                    allow_same_owner=True,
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
        reason = "rf3_rfd3_not_installed"
        if strict:
            raise RuntimeError(f"RF3/RFD3 plugin unavailable: {reason}")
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


PLUGIN = register_plugin(Rf3Rfd3Plugin())


def patch_rf3_rfd3(*, strict: bool = False) -> PatchResult:
    """Install reversible Layer-2 hooks for **RF3 / RFD3 / RFD3-NA**."""
    return PLUGIN.patch(strict=strict)


def unpatch_rf3_rfd3() -> PatchResult:
    """Restore all patched **RF3 / RFD3 / RFD3-NA** classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "PLUGIN",
    "Rf3Rfd3Plugin",
    "convert_rf3_module",
    "detect_rf3_dialect",
    "patch_rf3_rfd3",
    "unpatch_rf3_rfd3",
]
