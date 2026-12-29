# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Reversible Layer-2 heterogeneous split-trunk converter for **Mol-1** (Molence Bio).

Decomposes Mol-1's verified heterogeneous pair trunk cleanly into:
  ``[8xC448 PairMixer (SKIP_TRIATTN)]``
    -> external ``448 -> 320`` projection adapter (kept in unmodified PyTorch)
    -> ``[40xC320 Pairformer (SINGLE_TRANS_FP32)]``
    -> external ``320 -> 448`` replacement adapter (kept in unmodified PyTorch)

Safety invariants:
  - Preserves strict **FP32 dynamic range near ``300,000``** (never downcasts
    single-track transitions or high-magnitude activations to FP16/BF16).
  - Explicitly rejects unknown mid-stack adapters, mismatched adapter widths,
    or extra width segments with non-empty decline reasons.
  - Zero eager ``torch`` / ``jax`` / ``numpy`` imports at module load time.
"""
from __future__ import annotations

from dataclasses import dataclass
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

PLUGIN_NAME = "mol1"
_MOL1_SINGLE_FP32_THRESHOLD = 32768.0
_TARGET_CLASSES: tuple[tuple[str, str], ...] = (
    ("mol1.model.trunk", "Mol1Trunk"),
    ("mol1.model.pairformer", "Mol1Pairformer"),
    ("molence.model.mol1", "Mol1Trunk"),
)

_STATE_LOCK = threading.RLock()
_SEEN_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_CONVERTED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SHIMMED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass(frozen=True)
class Mol1SplitPlan:
    """Verified heterogeneous split-trunk plan for a Mol-1 pair stack."""

    stage1_indices: tuple[int, ...]
    stage1_c_z: int
    stage1_skip_triattn: bool
    stage2_indices: tuple[int, ...]
    stage2_c_z: int
    stage2_single_trans_fp32: bool
    down_adapter_key: str | None
    up_adapter_key: str | None
    is_canonical_mol1: bool


def _explicit_api_opted_out(target: Any) -> bool:
    if bool(getattr(target, "__ariax_formers_explicit_api__", False)):
        return True
    cls = target if isinstance(target, type) else type(target)
    if bool(getattr(cls, "__ariax_formers_explicit_api__", False)):
        return True
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls_mod and package_uses_explicit_api(cls_mod):
        return True
    for pkg in ("mol1", "molence"):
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


def _get_layers(mod: Any) -> Any | None:
    for attr in ("layers", "blocks", "pairformer_blocks"):
        seq = getattr(mod, attr, None)
        if seq is not None and hasattr(seq, "__len__") and len(seq) > 0:
            return seq
    return None


def _block_cz(blk: Any) -> int | None:
    for attr in ("c_z", "pair_dim", "dim_z"):
        val = getattr(blk, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    for tm_attr in ("tri_mul_out", "triangle_multiplication_outgoing", "tri_mul_outgoing"):
        tm = getattr(blk, tm_attr, None)
        if tm is None:
            continue
        for o_attr in ("p_out", "proj_out", "linear_z", "o"):
            lin = getattr(tm, o_attr, None)
            out_f = getattr(lin, "out_features", None)
            if isinstance(out_f, int) and out_f > 0:
                return out_f
    for tz_attr in ("transition_z", "pair_transition", "z_transition"):
        tz = getattr(blk, tz_attr, None)
        if tz is None:
            continue
        for o_attr in ("fc3", "w_out", "linear_o", "proj_out", "o"):
            lin = getattr(tz, o_attr, None)
            out_f = getattr(lin, "out_features", None)
            if isinstance(out_f, int) and out_f > 0:
                return out_f
    return None


def _block_has_triattn(blk: Any) -> bool:
    return any(
        getattr(blk, attr, None) is not None
        for attr in (
            "tri_att_start",
            "tri_att_end",
            "triangle_attention_starting_node",
            "triangle_attention_ending_node",
        )
    )


def _extract_adapter_dims(adapter: Any) -> tuple[int, int] | None:
    in_f = getattr(adapter, "in_features", None)
    out_f = getattr(adapter, "out_features", None)
    if isinstance(in_f, int) and isinstance(out_f, int):
        return in_f, out_f
    w = getattr(adapter, "weight", None)
    if w is not None and getattr(w, "ndim", 0) == 2:
        return int(w.shape[1]), int(w.shape[0])
    return None


def detect_mol1_split_trunk(mod: Any) -> tuple[Mol1SplitPlan | None, str]:
    """Validate and build a :class:`Mol1SplitPlan` for *mod* (or return explicit reason)."""
    layers = _get_layers(mod)
    if layers is None:
        return None, "missing_layers"

    widths: list[int] = []
    has_ta: list[bool] = []
    for idx, blk in enumerate(layers):
        cz = _block_cz(blk)
        if cz is None:
            return None, f"unknown_block_cz:{idx}"
        widths.append(cz)
        has_ta.append(_block_has_triattn(blk))

    # Segment contiguous runs of (c_z, has_triattn).
    runs: list[tuple[int, bool, list[int]]] = []
    for idx, (cz, ta) in enumerate(zip(widths, has_ta)):
        if runs and runs[-1][0] == cz and runs[-1][1] == ta:
            runs[-1][2].append(idx)
        else:
            runs.append((cz, ta, [idx]))

    if len(runs) != 2:
        return None, f"unsupported_mol1_segments:{len(runs)}"

    (cz1, ta1, idxs1), (cz2, ta2, idxs2) = runs
    if cz1 != 448 or cz2 != 320:
        return None, f"unsupported_mol1_widths:{cz1}->{cz2}"
    if ta1:
        return None, "stage1_expected_skip_triattn"

    adapters = getattr(mod, "adapters", None)
    down_key: str | None = None
    up_key: str | None = None
    if adapters is not None:
        if not hasattr(adapters, "items"):
            return None, "unknown_mid_stack_adapter"
        expected_down_key = str(len(idxs1))
        expected_up_key = str(len(idxs1) + len(idxs2))
        for k, adapter in adapters.items():
            sk = str(k)
            dims = _extract_adapter_dims(adapter)
            if dims is None:
                return None, f"unknown_mid_stack_adapter:{sk}"
            if sk in (expected_down_key, "down", "proj_448_320", "stage1_to_stage2"):
                if dims != (448, 320):
                    return None, f"unexpected_adapter_dims:{sk}:{dims[0]}->{dims[1]}"
                down_key = sk
            elif sk in (expected_up_key, "up", "proj_320_448", "stage2_to_out"):
                if dims != (320, 448):
                    return None, f"unexpected_adapter_dims:{sk}:{dims[0]}->{dims[1]}"
                up_key = sk
            else:
                return None, f"unknown_mid_stack_adapter:{sk}"
    else:
        down_mod = getattr(mod, "proj_448_to_320", getattr(mod, "down_proj", None))
        up_mod = getattr(mod, "proj_320_to_448", getattr(mod, "up_proj", None))
        if down_mod is not None:
            dims = _extract_adapter_dims(down_mod)
            if dims != (448, 320):
                return None, f"unexpected_adapter_dims:down:{dims}"
            down_key = "down"
        if up_mod is not None:
            dims = _extract_adapter_dims(up_mod)
            if dims != (320, 448):
                return None, f"unexpected_adapter_dims:up:{dims}"
            up_key = "up"

    if down_key is None or up_key is None:
        return None, "missing_mol1_width_adapters"

    is_canonical = (len(idxs1) == 8 and len(idxs2) == 40 and (not ta1) and ta2)
    return (
        Mol1SplitPlan(
            stage1_indices=tuple(idxs1),
            stage1_c_z=448,
            stage1_skip_triattn=True,
            stage2_indices=tuple(idxs2),
            stage2_c_z=320,
            stage2_single_trans_fp32=True,
            down_adapter_key=down_key,
            up_adapter_key=up_key,
            is_canonical_mol1=is_canonical,
        ),
        "ok",
    )


def detect_mol1_dialect(mod: Any) -> str | None:
    """Return ``'heterogeneous_448_320'`` when *mod* is a valid Mol-1 split trunk."""
    plan, _ = detect_mol1_split_trunk(mod)
    if plan is None:
        return None
    return "heterogeneous_448_320_canonical" if plan.is_canonical_mol1 else "heterogeneous_448_320"


def check_fp32_dynamic_range(t: Any, *, threshold: float = _MOL1_SINGLE_FP32_THRESHOLD) -> tuple[bool, str]:
    """Return ``(safe_for_low_precision, reason)`` guarding values near ``300,000``."""
    if t is None or getattr(t, "is_meta", False):
        return True, "ok"
    import torch

    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.numel() == 0:
        return True, "ok"
    det = t.detach()
    if not bool(torch.isfinite(det).all().item()):
        return False, "non_finite_activation"
    max_abs = float(det.abs().max().item())
    if max_abs >= float(threshold):
        return False, f"fp32_range_guard:{max_abs:.1f}"
    return True, "ok"


def split_mol1_submodules(mod: Any) -> tuple[dict[str, Any] | None, str]:
    """Return unmodified segment lists & external width adapters for a Mol-1 trunk."""
    plan, reason = detect_mol1_split_trunk(mod)
    if plan is None:
        return None, reason
    layers = _get_layers(mod)
    assert layers is not None
    adapters = getattr(mod, "adapters", None)
    if adapters is not None and hasattr(adapters, "__getitem__"):
        down_adapter = adapters[plan.down_adapter_key]
        up_adapter = adapters[plan.up_adapter_key]
    else:
        down_adapter = getattr(mod, "proj_448_to_320", getattr(mod, "down_proj", None))
        up_adapter = getattr(mod, "proj_320_to_448", getattr(mod, "up_proj", None))
    return (
        {
            "plan": plan,
            "stage1_blocks": [layers[i] for i in plan.stage1_indices],
            "down_adapter": down_adapter,
            "stage2_blocks": [layers[i] for i in plan.stage2_indices],
            "up_adapter": up_adapter,
        },
        "ok",
    )


def _run_mol1_split_forward(
    mod: Any,
    parts: dict[str, Any],
    s: Any,
    z: Any,
    pair_mask: Any | None = None,
) -> tuple[Any, Any]:
    """Execute split Mol-1 forward keeping ``SINGLE_TRANS_FP32`` and external adapters exact."""
    import torch

    orig_s_dtype = s.dtype if s is not None else None
    orig_z_dtype = z.dtype
    cur_s = s.float() if (s is not None and s.is_floating_point()) else s
    cur_z = z

    for blk in parts["stage1_blocks"]:
        out = blk(cur_s, cur_z, pair_mask=pair_mask) if pair_mask is not None else blk(cur_s, cur_z)
        cur_s, cur_z = out if isinstance(out, tuple) else (cur_s, out)

    cur_z = parts["down_adapter"](cur_z)

    # Stage 2: preserve strict FP32 single-track dynamics (handles magnitudes near 300,000!).
    amp_dev = cur_z.device.type if cur_z.device.type in ("cpu", "cuda") else "cpu"
    for blk in parts["stage2_blocks"]:
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            out = blk(cur_s, cur_z, pair_mask=pair_mask) if pair_mask is not None else blk(cur_s, cur_z)
        cur_s, cur_z = out if isinstance(out, tuple) else (cur_s, out)

    cur_z = parts["up_adapter"](cur_z)
    if cur_s is not None and orig_s_dtype is not None:
        cur_s = cur_s.to(orig_s_dtype)
    return cur_s, cur_z.to(orig_z_dtype)


def _dispatch_mol1_call(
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

    parts, reason = split_mol1_submodules(inst)
    if parts is None:
        record_decline(PLUGIN_NAME, "split_trunk", reason)
        return orig_fn(*args, **kwargs)

    allowed = frozenset({"s", "z", "pair_mask"})
    if not set(kwargs.keys()).issubset(allowed) or len(args) > 3:
        record_decline(PLUGIN_NAME, "split_trunk", "unsupported_signature")
        return orig_fn(*args, **kwargs)
    bound: dict[str, Any] = {}
    for name, val in zip(("s", "z", "pair_mask"), args):
        bound[name] = val
    for k, v in kwargs.items():
        if k in bound:
            record_decline(PLUGIN_NAME, "split_trunk", "duplicate_arg")
            return orig_fn(*args, **kwargs)
        bound[k] = v
    s = bound.get("s")
    z = bound.get("z")
    if z is None:
        record_decline(PLUGIN_NAME, "split_trunk", "missing_z")
        return orig_fn(*args, **kwargs)

    # Decline split dispatch under incompatible autocast (e.g. BF16/FP16) so
    # down_adapter BF16 output never collides with stage-2 FP32 disabled autocast.
    import torch

    amp_dev = z.device.type if z.device.type in ("cpu", "cuda") else "cpu"
    try:
        amp_on = bool(torch.is_autocast_enabled(amp_dev))
    except TypeError:
        amp_on = bool(
            torch.is_autocast_cpu_enabled() if amp_dev == "cpu" else torch.is_autocast_enabled()
        )
    if amp_on:
        try:
            amp_dt = torch.get_autocast_dtype(amp_dev)
        except (AttributeError, TypeError):
            amp_dt = (
                torch.get_autocast_cpu_dtype()
                if amp_dev == "cpu" and hasattr(torch, "get_autocast_cpu_dtype")
                else torch.get_autocast_gpu_dtype()
            )
        if amp_dt != torch.float32:
            record_decline(PLUGIN_NAME, "split_trunk", f"incompatible_autocast:{amp_dt}")
            return orig_fn(*args, **kwargs)

    # Guard against FP16/BF16 overflow near 300,000.
    ok_s, s_reason = check_fp32_dynamic_range(s)
    if not ok_s and s is not None and str(s.dtype) != "torch.float32":
        record_decline(PLUGIN_NAME, "split_trunk", s_reason)
        return orig_fn(*args, **kwargs)

    record_dispatch(PLUGIN_NAME, "heterogeneous_448_320", "split_trunk_fp32")
    return _run_mol1_split_forward(inst, parts, s, z, pair_mask=bound.get("pair_mask"))


def convert_mol1_split_trunk(mod: Any) -> PatchResult:
    """Reversibly install Mol-1 heterogeneous split-trunk shim on *mod*."""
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
    plan, reason = detect_mol1_split_trunk(mod)
    if plan is None:
        record_decline(PLUGIN_NAME, "convert", reason)
        return PatchResult(PLUGIN_NAME, active=False, reason=reason)

    def _factory(orig_attr: Any) -> Any:
        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            target = (
                orig_attr
                if not hasattr(orig_attr, "__get__")
                else functools.partial(orig_attr, self_mod)
            )
            return _dispatch_mol1_call(self_mod, target, args, kwargs)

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
            reason="shimmed:heterogeneous_448_320",
            patched_symbols=(f"{type(mod).__module__}.{type(mod).__qualname__}.forward",),
        )
    return PatchResult(PLUGIN_NAME, active=False, reason="already_patched")


class Mol1Plugin(UpstreamPlugin):
    """Reversible Layer-2 heterogeneous split-trunk plugin for **Mol-1**."""

    name = PLUGIN_NAME
    layer = 2
    trigger_modules = (
        "mol1.model.trunk",
        "mol1.model.pairformer",
        "molence.model.mol1",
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
                        return _dispatch_mol1_call(inst, functools.partial(orig_fn, inst), args, kwargs)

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
        reason = "mol1_not_installed"
        if strict:
            raise RuntimeError(f"Mol-1 plugin unavailable: {reason}")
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


PLUGIN = register_plugin(Mol1Plugin())


def patch_mol1(*, strict: bool = False) -> PatchResult:
    """Install reversible Layer-2 hooks for **Mol-1**."""
    return PLUGIN.patch(strict=strict)


def unpatch_mol1() -> PatchResult:
    """Restore all patched **Mol-1** classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "Mol1Plugin",
    "Mol1SplitPlan",
    "PLUGIN",
    "check_fp32_dynamic_range",
    "convert_mol1_split_trunk",
    "detect_mol1_dialect",
    "detect_mol1_split_trunk",
    "patch_mol1",
    "split_mol1_submodules",
    "unpatch_mol1",
]
