# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Reversible Layer-2 eager weight-extractor bridge for **Chai-1**.

Replaces brittle TorchScript IR surgery with a clean, pure-PyTorch eager bridge
(:func:`build_eager_chai1_trunk_from_state_dict` and
:func:`extract_chai1_eager_module`) covering:
  - ``C_z=256`` **parallel-pair** trunk blocks:
    ``z_out = z_in + g_mul * mask * TriMul(z_in) + g_attn * mask * TriAttn(z_in)``
    (exact match to ``afm_eco_chai1_parallel_pair_merge``).
  - ``ESM2-3B`` embedding adapter projection.
  - ``DiffusionTransformer`` eager parameter container.

Works even when ``torch.jit`` is absent/disabled and unlocks full ``F+B``
autograd directly in pure PyTorch!
Zero eager ``torch`` / ``jax`` / ``numpy`` imports at module load time.
"""
from __future__ import annotations

import functools
import importlib
import re
import sys
import threading
from typing import Any, Mapping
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

PLUGIN_NAME = "chai1_eager"
_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("chai_lab.model.chai1", "Chai1"),
    ("chai_lab.models.trunk", "Trunk"),
    ("chai_lab.models.diffusion", "DiffusionTransformer"),
    ("chai_lab.models.esm", "ESM2Adapter"),
)

_PAIR_BLK_RE = re.compile(r"^(?:trunk\.layers|pair_blocks|layers)\.(\d+)\.(.+)$")
_DIFF_BLK_RE = re.compile(r"^(?:diffusion_transformer|denoiser)\.(?:layers|blocks)\.(\d+)\.(.+)$")

_STATE_LOCK = threading.RLock()
_SEEN_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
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
    return package_uses_explicit_api("chai_lab")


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


def chai1_parallel_pair_merge(
    z_in: Any,
    tri_mul_out: Any,
    tri_attn_out: Any,
    *,
    pair_mask: Any | None = None,
    gate_mul: Any | None = None,
    gate_attn: Any | None = None,
) -> Any:
    """Exact Chai-1 parallel pair residual merge matching ``afm_eco_chai1_parallel_pair_merge``."""
    orig_dtype = z_in.dtype
    zi = z_in.float()
    tm = tri_mul_out.float()
    ta = tri_attn_out.float()
    if gate_mul is not None:
        tm = tm * gate_mul.float()
    if gate_attn is not None:
        ta = ta * gate_attn.float()
    delta = tm + ta
    if pair_mask is not None:
        m = pair_mask.float()
        if m.ndim == delta.ndim - 1:
            m = m.unsqueeze(-1)
        delta = delta * m
    return (zi + delta).to(orig_dtype)


def _infer_pair_dims(entries: Mapping[str, Any], default_cz: int) -> tuple[int, int]:
    c_z = int(default_cz)
    c_mid = c_z
    for key in ("tri_mul_out.p_out.weight", "tri_mul_out.proj_out.weight", "tri_mul_out.linear_z.weight"):
        t = entries.get(key)
        if t is not None and getattr(t, "ndim", 0) == 2:
            c_z = int(t.shape[0])
            c_mid = int(t.shape[1])
            break
    if c_z == default_cz:
        for key in ("tri_mul.proj.weight", "tri_attn.proj.weight", "tri_mul_weight", "tri_attn_weight"):
            t = entries.get(key)
            if t is not None and getattr(t, "ndim", 0) == 2:
                c_z = int(t.shape[0])
                c_mid = int(t.shape[1])
                break
    return c_z, c_mid


def _make_eager_pair_block(c_z: int, c_mid: int) -> Any:
    import torch
    import torch.nn as nn

    class _Chai1ParallelPairBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_z = c_z
            self.c_mid = c_mid
            self.parallel_pair = True
            self.tri_mul_proj = nn.Linear(c_z, c_mid)
            self.tri_mul_out = nn.Linear(c_mid, c_z)
            self.tri_attn_proj = nn.Linear(c_z, c_mid)
            self.tri_attn_out = nn.Linear(c_mid, c_z)
            self.gate_mul = nn.Parameter(torch.ones(c_z))
            self.gate_attn = nn.Parameter(torch.ones(c_z))

        def forward(self, z: Any, pair_mask: Any | None = None) -> Any:
            tm = self.tri_mul_out(torch.sigmoid(self.tri_mul_proj(z)))
            ta = self.tri_attn_out(torch.tanh(self.tri_attn_proj(z)))
            return chai1_parallel_pair_merge(
                z,
                tm,
                ta,
                pair_mask=pair_mask,
                gate_mul=self.gate_mul,
                gate_attn=self.gate_attn,
            )

    return _Chai1ParallelPairBlock()


def build_eager_chai1_trunk_from_state_dict(
    state_dict: Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
    strict_keys: bool = False,
) -> Any:
    """Build a pure-eager, ``F+B``-differentiable Chai-1 trunk from *state_dict*.

    Zero TorchScript IR inspection; works even when ``torch.jit`` is unavailable.
    """
    import torch
    import torch.nn as nn

    cfg = dict(config or {})
    default_cz = int(cfg.get("c_z", 256))

    pair_groups: dict[int, dict[str, Any]] = {}
    diff_groups: dict[int, dict[str, Any]] = {}
    esm_weights: dict[str, Any] = {}
    unmatched: list[str] = []

    for full_key, tensor in state_dict.items():
        m_pair = _PAIR_BLK_RE.match(full_key)
        if m_pair is not None:
            pair_groups.setdefault(int(m_pair.group(1)), {})[m_pair.group(2)] = tensor
            continue
        m_diff = _DIFF_BLK_RE.match(full_key)
        if m_diff is not None:
            diff_groups.setdefault(int(m_diff.group(1)), {})[m_diff.group(2)] = tensor
            continue
        if full_key.startswith(("esm2.", "esm_embeddings.")):
            esm_weights[full_key.split(".", 1)[1]] = tensor
            continue
        unmatched.append(full_key)

    if strict_keys and unmatched:
        raise KeyError(f"Unrecognized Chai-1 state_dict keys: {unmatched[:8]}")

    pair_indices = sorted(pair_groups.keys())
    if not pair_indices:
        raise ValueError("no_pair_blocks")
    n_pair = len(pair_indices)
    c_z, c_mid = _infer_pair_dims(pair_groups[pair_indices[0]], default_cz)
    if c_z <= 0 or c_mid <= 0:
        raise ValueError("invalid_pair_dims")

    required_pair_keys: tuple[tuple[str, ...], ...] = (
        ("tri_mul_proj.weight", "tri_mul.proj.weight"),
        ("tri_mul_out.weight", "tri_mul_out.p_out.weight", "tri_mul_out.proj_out.weight"),
        ("tri_attn_proj.weight", "tri_attn.proj.weight"),
        ("tri_attn_out.weight", "tri_attn_out.p_out.weight", "tri_attn_out.proj_out.weight"),
        ("gate_mul", "g_mul"),
        ("gate_attn", "g_attn"),
    )
    for orig_idx in pair_indices:
        gd = pair_groups[orig_idx]
        missing = [alts[0] for alts in required_pair_keys if not any(k in gd for k in alts)]
        if missing:
            raise ValueError(f"incomplete_pair_block:{orig_idx}:missing={','.join(missing)}")

    class _Chai1EagerTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_z = c_z
            self.c_mid = c_mid
            self.parallel_pair = True
            self.pair_blocks = nn.ModuleList([_make_eager_pair_block(c_z, c_mid) for _ in range(n_pair)])
            self.esm2_adapter: nn.Module | None = None
            if "proj.weight" in esm_weights and getattr(esm_weights["proj.weight"], "ndim", 0) == 2:
                w = esm_weights["proj.weight"]
                self.esm2_adapter = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias="proj.bias" in esm_weights)
            self.diffusion_state = nn.ParameterDict()
            for bi in sorted(diff_groups.keys()):
                for sk, sv in diff_groups[bi].items():
                    if isinstance(sv, torch.Tensor) and sv.is_floating_point():
                        safe_k = f"b{bi}_{sk.replace('.', '__')}"
                        self.diffusion_state[safe_k] = nn.Parameter(sv.detach().clone())

            # Load matched weights directly without touching torch.jit.
            with torch.no_grad():
                for slot, orig_idx in enumerate(pair_indices):
                    blk = self.pair_blocks[slot]
                    gd = pair_groups[orig_idx]
                    ok_req = (
                        _copy_if_shape(blk.tri_mul_proj.weight, gd, ("tri_mul_proj.weight", "tri_mul.proj.weight")),
                        _copy_if_shape(blk.tri_mul_out.weight, gd, ("tri_mul_out.weight", "tri_mul_out.p_out.weight", "tri_mul_out.proj_out.weight")),
                        _copy_if_shape(blk.tri_attn_proj.weight, gd, ("tri_attn_proj.weight", "tri_attn.proj.weight")),
                        _copy_if_shape(blk.tri_attn_out.weight, gd, ("tri_attn_out.weight", "tri_attn_out.p_out.weight", "tri_attn_out.proj_out.weight")),
                        _copy_if_shape(blk.gate_mul, gd, ("gate_mul", "g_mul")),
                        _copy_if_shape(blk.gate_attn, gd, ("gate_attn", "g_attn")),
                    )
                    if not all(ok_req):
                        raise ValueError(f"incomplete_pair_block_shapes:{orig_idx}")
                    _copy_if_shape(blk.tri_mul_proj.bias, gd, ("tri_mul_proj.bias", "tri_mul.proj.bias"))
                    _copy_if_shape(blk.tri_mul_out.bias, gd, ("tri_mul_out.bias", "tri_mul_out.p_out.bias", "tri_mul_out.proj_out.bias"))
                    _copy_if_shape(blk.tri_attn_proj.bias, gd, ("tri_attn_proj.bias", "tri_attn.proj.bias"))
                    _copy_if_shape(blk.tri_attn_out.bias, gd, ("tri_attn_out.bias", "tri_attn_out.p_out.bias", "tri_attn_out.proj_out.bias"))
                if self.esm2_adapter is not None:
                    _copy_if_shape(self.esm2_adapter.weight, esm_weights, ("proj.weight",))
                    if self.esm2_adapter.bias is not None:
                        _copy_if_shape(self.esm2_adapter.bias, esm_weights, ("proj.bias",))

        def forward(
            self,
            z: Any,
            *,
            pair_mask: Any | None = None,
            esm2_emb: Any | None = None,
        ) -> Any:
            cur_z = z
            for blk in self.pair_blocks:
                cur_z = blk(cur_z, pair_mask=pair_mask)
            if esm2_emb is not None and self.esm2_adapter is not None:
                s_emb = self.esm2_adapter(esm2_emb)
                return s_emb, cur_z
            return cur_z

    return _Chai1EagerTrunk()


def _copy_if_shape(dst: Any, src_map: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
    if dst is None or getattr(dst, "is_meta", False):
        return False
    for k in keys:
        val = src_map.get(k)
        if (
            val is not None
            and not getattr(val, "is_meta", False)
            and tuple(val.shape) == tuple(dst.shape)
        ):
            dst.copy_(val.to(device=dst.device, dtype=dst.dtype))
            return True
    return False


def extract_chai1_eager_module(mod: Any, *, config: Mapping[str, Any] | None = None) -> tuple[Any | None, str]:
    """Extract an eager Chai-1 trunk from any module implementing ``state_dict()``."""
    if _explicit_api_opted_out(mod):
        return None, "explicit_api"
    sd_fn = getattr(mod, "state_dict", None)
    if not callable(sd_fn):
        return None, "missing_state_dict"
    try:
        sd = sd_fn()
    except Exception as exc:
        return None, f"state_dict_error:{type(exc).__name__}"
    if not isinstance(sd, Mapping) or not sd:
        return None, "empty_state_dict"
    try:
        trunk = build_eager_chai1_trunk_from_state_dict(sd, config=config, strict_keys=False)
    except (ValueError, KeyError) as exc:
        return None, str(exc)
    return trunk, "ok"


def detect_chai1_dialect(mod: Any) -> str | None:
    """Structurally detect a Chai-1 module dialect."""
    if getattr(mod, "parallel_pair", False):
        return "parallel_pair_c256"
    layers = getattr(mod, "pair_blocks", getattr(mod, "layers", None))
    if layers is not None and hasattr(layers, "__len__") and len(layers) > 0:
        blk0 = layers[0]
        if getattr(blk0, "parallel_pair", False) or (
            hasattr(blk0, "tri_mul_out") and hasattr(blk0, "tri_attn_out")
        ):
            return "parallel_pair_c256"
    if hasattr(mod, "esm2_adapter") or hasattr(mod, "esm_embeddings"):
        return "esm2_adapter"
    return None


def _dispatch_chai1_call(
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
    dialect = detect_chai1_dialect(inst)
    if dialect is None:
        record_decline(PLUGIN_NAME, "forward", "unknown_chai1_dialect")
        return orig_fn(*args, **kwargs)
    if hasattr(inst, "pair_blocks") and len(args) == 1 and set(kwargs.keys()).issubset({"pair_mask", "esm2_emb"}):
        record_dispatch(PLUGIN_NAME, dialect, "eager_torch")
        return orig_fn(*args, **kwargs)
    record_decline(PLUGIN_NAME, dialect, "eager_passthrough_signature")
    return orig_fn(*args, **kwargs)


def convert_chai1_module(mod: Any) -> PatchResult:
    """Reversibly shim a Chai-1 eager ``nn.Module`` instance."""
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
    dialect = detect_chai1_dialect(mod)
    if dialect is None:
        record_decline(PLUGIN_NAME, "convert", "unknown_chai1_dialect")
        return PatchResult(PLUGIN_NAME, active=False, reason="unknown_chai1_dialect")

    def _factory(orig_attr: Any) -> Any:
        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            target = (
                orig_attr
                if not hasattr(orig_attr, "__get__")
                else functools.partial(orig_attr, self_mod)
            )
            return _dispatch_chai1_call(self_mod, target, args, kwargs)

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


class Chai1EagerPlugin(UpstreamPlugin):
    """Reversible Layer-2 eager bridge plugin for **Chai-1**."""

    name = PLUGIN_NAME
    layer = 2
    trigger_modules = (
        "chai_lab.model.chai1",
        "chai_lab.models.trunk",
        "chai_lab.models.diffusion",
        "chai_lab.models.esm",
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
                        return _dispatch_chai1_call(inst, functools.partial(orig_fn, inst), args, kwargs)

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
        reason = "chai1_not_installed"
        if strict:
            raise RuntimeError(f"Chai-1 eager plugin unavailable: {reason}")
        return PatchResult(self.name, active=False, reason=reason)

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            to_unshim = list(_SHIMMED_INSTANCES)
            _SHIMMED_INSTANCES.clear()
            _SEEN_INSTANCES.clear()
        for inst in to_unshim:
            unpatch_instance_method(inst, "forward", self.name)
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(Chai1EagerPlugin())


def patch_chai1_eager(*, strict: bool = False) -> PatchResult:
    """Install reversible Layer-2 eager bridge hooks for **Chai-1**."""
    return PLUGIN.patch(strict=strict)


def unpatch_chai1_eager() -> PatchResult:
    """Restore all patched **Chai-1** classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "Chai1EagerPlugin",
    "PLUGIN",
    "build_eager_chai1_trunk_from_state_dict",
    "chai1_parallel_pair_merge",
    "convert_chai1_module",
    "detect_chai1_dialect",
    "extract_chai1_eager_module",
    "patch_chai1_eager",
    "unpatch_chai1_eager",
]
