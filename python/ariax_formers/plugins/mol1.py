# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Reversible Layer-2 heterogeneous split-trunk converter for **Mol-1** (Molence Bio).

Decomposes Mol-1's verified heterogeneous pair trunk cleanly into:
  ``[8xC448 PairMixer (SKIP_TRIATTN)]``
    -> external ``448 -> 320`` width adapter (``PairformerWidthAdapter``, unmodified PyTorch)
    -> ``[40xC320 Pairformer (SINGLE_TRANS_FP32 / SINGLE_SEQ_FP32)]``
    -> external ``320 -> 448`` replacement adapter (``PairformerWidthAdapter``, unmodified PyTorch)

When each stage contains full Protenix-style submodules, dispatches native
``torch.ops.ariax_formers.pairformer_fwd`` (or ``pair_only_fwd`` when ``c_s == 0``)
per stage via ``GLOBAL_TORCH_SLAB_CACHE``; otherwise falls back cleanly per stage
to exact FP32 split-trunk PyTorch execution.

Safety invariants:
  - Preserves strict **FP32 dynamic range near ``300,000``** (never downcasts
    single-track transitions or high-magnitude FP32 activations to FP16/BF16).
  - Explicitly rejects unknown mid-stack adapters, mismatched adapter widths,
    extra width segments, and non-standard triangle kernel selectors.
  - Zero eager ``torch`` / ``jax`` / ``numpy`` imports at module load time.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib
import inspect
import sys
import threading
from typing import Any
import weakref

from ariax_formers.core.contract import (
    is_verify_declined,
    maybe_verify_output,
    record_decline,
    record_dispatch,
)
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
    ("mol.model.modules.pairformer", "PairformerStack"),
    ("mol.model.mol", "Mol"),
)
_MOL1_PARAM_ORDER: tuple[str, ...] = (
    "s",
    "z",
    "pair_mask",
    "triangle_multiplicative",
    "triangle_attention",
    "inplace_safe",
    "chunk_size",
    "pairmixer_transition_chunk_size",
    "pairformer_transition_chunk_size",
)
_MOL1_ALLOWED_KWARGS: frozenset[str] = frozenset(_MOL1_PARAM_ORDER)
_MOL1_ALLOWED_TM_SELECTORS: tuple[Any, ...] = ("torch", "cuequivariance", None)
_MOL1_ALLOWED_TA_SELECTORS: tuple[Any, ...] = ("torch", "cuequivariance", "triattention", None)

_STATE_LOCK = threading.RLock()
_SEEN_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_CONVERTED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SHIMMED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SLAB_OWNERS: weakref.WeakSet[Any] = weakref.WeakSet()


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


@dataclass(frozen=True)
class _Mol1StageSpec:
    """Verified Protenix-style structural spec for one Mol-1 stage."""

    n_blocks: int
    c_z: int
    c_z_mid: int
    c_s: int
    h_tri: int
    d_tri: int
    h_s: int
    d_s: int
    pair_trans_hidden: int
    single_trans_hidden: int
    trans_factor: int
    op_flags: int
    norm_has_offset: bool
    eps_norm: float
    skip_triattn: bool


def _explicit_api_opted_out(target: Any) -> bool:
    if bool(getattr(target, "__ariax_formers_explicit_api__", False)):
        return True
    cls = target if isinstance(target, type) else type(target)
    if bool(getattr(cls, "__ariax_formers_explicit_api__", False)):
        return True
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls_mod and package_uses_explicit_api(cls_mod):
        return True
    for pkg in ("mol", "mol1", "molence"):
        if package_uses_explicit_api(pkg):
            return True
    return False


def _backend_ok(strict: bool = False) -> PatchResult | None:
    return check_plugin_backend_eligibility(PLUGIN_NAME, strict=strict)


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
        for o_attr in ("fc3", "w_out", "linear_o", "proj_out", "o", "linear_no_bias"):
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
    inner = getattr(adapter, "pair_adapter", adapter)
    in_f = getattr(inner, "in_features", None)
    out_f = getattr(inner, "out_features", None)
    if isinstance(in_f, int) and isinstance(out_f, int):
        return in_f, out_f
    w = getattr(inner, "weight", None)
    if w is not None and getattr(w, "ndim", 0) == 2:
        return int(w.shape[1]), int(w.shape[0])
    return None


def _apply_mol1_adapter(adapter: Any, s: Any, z: Any) -> tuple[Any, Any]:
    """Invoke either upstream ``PairformerWidthAdapter(s, z)`` or raw ``nn.Linear(z)``."""
    if getattr(adapter, "pair_adapter", None) is not None:
        out = adapter(s, z)
        if isinstance(out, tuple) and len(out) == 2:
            return out[0], out[1]
        return s, out
    return s, adapter(z)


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
        expected_down_keys = (
            str(len(idxs1)),
            f"before_block_{len(idxs1)}",
            "down",
            "proj_448_320",
            "stage1_to_stage2",
        )
        expected_up_keys = (
            str(len(idxs1) + len(idxs2)),
            "after_blocks",
            "up",
            "proj_320_448",
            "stage2_to_out",
        )
        for k, adapter in adapters.items():
            sk = str(k)
            dims = _extract_adapter_dims(adapter)
            if dims is None:
                return None, f"unknown_mid_stack_adapter:{sk}"
            if sk in expected_down_keys:
                if dims != (448, 320):
                    return None, f"unexpected_adapter_dims:{sk}:{dims[0]}->{dims[1]}"
                if down_key is not None:
                    return None, f"duplicate_adapter:{sk}"
                down_key = sk
            elif sk in expected_up_keys:
                if dims != (320, 448):
                    return None, f"unexpected_adapter_dims:{sk}:{dims[0]}->{dims[1]}"
                if up_key is not None:
                    return None, f"duplicate_adapter:{sk}"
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


def _is_mol1_graph_capture(tensor: Any = None) -> bool:
    """Return True when executing inside a capture guard or active CUDA graph capture."""
    try:
        from ariax_formers.torch.weight_cache import is_in_graph_capture

        if is_in_graph_capture():
            return True
    except Exception:
        pass
    if tensor is not None and getattr(tensor, "is_cuda", False):
        import torch

        fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        if callable(fn):
            try:
                if bool(fn()):
                    return True
            except (RuntimeError, AssertionError):
                pass
    return False


def _invoke_mol1_block(
    blk: Any,
    cs: Any,
    cz: Any,
    pair_mask: Any | None,
    *,
    block_kwargs: dict[str, Any] | None = None,
    transition_chunk_size: Any = None,
) -> tuple[Any, Any]:
    """Invoke a Mol-1 block preserving ``pair_mask`` and supported kernel/chunk kwargs."""
    call_kw: dict[str, Any] = {}
    param_names: set[str] | None = None
    has_var_kw = False
    try:
        sig = inspect.signature(getattr(blk, "forward", blk))
        param_names = set(sig.parameters.keys())
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        pass

    if param_names is None or "pair_mask" in param_names or has_var_kw:
        call_kw["pair_mask"] = pair_mask
    if block_kwargs:
        for k, v in block_kwargs.items():
            if k == "pair_mask":
                continue
            if param_names is not None and (k in param_names or has_var_kw):
                call_kw[k] = v
    if transition_chunk_size is not None and (
        param_names is not None and ("pair_transition_chunk_size" in param_names or has_var_kw)
    ):
        call_kw["pair_transition_chunk_size"] = transition_chunk_size
    out = blk(cs, cz, **call_kw)
    return out if isinstance(out, tuple) else (cs, out)


def check_fp32_dynamic_range(t: Any, *, threshold: float = _MOL1_SINGLE_FP32_THRESHOLD) -> tuple[bool, str]:
    """Return ``(safe_for_low_precision, reason)`` guarding values near ``300,000``."""
    if t is None or getattr(t, "is_meta", False):
        return True, "ok"
    import torch

    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.numel() == 0:
        return True, "ok"
    if _is_mol1_graph_capture(t):
        return False, "cuda_graph_capture"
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


def _autocast_device_type(t: Any) -> str:
    dev_type = getattr(getattr(t, "device", None), "type", "cpu")
    return dev_type if dev_type in ("cpu", "cuda", "mps") else "cpu"


def _norm_eps_and_offset(ln: Any) -> tuple[float, bool] | None:
    if ln is None or getattr(ln, "weight", None) is None:
        return None
    eps_raw = getattr(ln, "eps", 1e-5)
    if not isinstance(eps_raw, (int, float)) or isinstance(eps_raw, bool) or float(eps_raw) <= 0.0:
        return None
    return float(eps_raw), getattr(ln, "bias", None) is not None


def _lin_has_custom_precision(lin: Any) -> bool:
    return getattr(lin, "precision", None) is not None


def _inspect_mol1_stage_spec(blocks: list[Any], *, skip_triattn: bool) -> _Mol1StageSpec | None:
    """Strictly verify whether *blocks* match native Protenix-style Mol-1 layout."""
    if not blocks:
        return None
    import torch.nn as nn

    from ariax_formers.plugins.boltz2 import (
        _APB_ATTRS,
        _TA_END_ATTRS,
        _TA_START_ATTRS,
        _TM_IN_ATTRS,
        _TM_OUT_ATTRS,
        _TS_ATTRS,
        _TZ_ATTRS,
        _check_block_unsupported_flags,
        _detect_bias_flags,
        _get_apb_z_norm_and_linear,
        _get_blk_sub,
        _get_linear,
        _get_linear_with_sub,
        _get_norm,
        _get_sub,
        _infer_trans_factor,
        _is_swiglu_transition,
        _transition_hidden_dim,
        _validate_trans_factor,
    )
    from ariax_formers.torch.ops import OpFlag

    flags_ok, _ = _check_block_unsupported_flags(None, blocks, is_pairformer=True)
    if not flags_ok:
        return None

    def _check_trimul(tm: Any) -> tuple[int, int, float, bool] | None:
        if tm is None:
            return None
        ln_in = _get_norm(tm, ("layer_norm_in", "norm_in", "ln_in", "norm_start"))
        ln_out = _get_norm(tm, ("layer_norm_out", "norm_out", "ln_out", "norm_mix"))
        ni = _norm_eps_and_offset(ln_in)
        no = _norm_eps_and_offset(ln_out)
        if ni is None or no is None or ni != no:
            return None
        pa = _get_linear(tm, ("linear_a_p", "proj_a_in", "a_proj", "pa"))
        pb = _get_linear(tm, ("linear_b_p", "proj_b_in", "b_proj", "pb"))
        ga = _get_linear(tm, ("linear_a_g", "proj_a_gate", "a_gate", "ga"))
        gb = _get_linear(tm, ("linear_b_g", "proj_b_gate", "b_gate", "gb"))
        if pa is None or pb is None:
            p_in = _get_linear(tm, ("p_in", "proj_p", "linear_ab_p"))
            if p_in is None or _lin_has_custom_precision(p_in):
                return None
            c_in = int(p_in.in_features)
            if int(p_in.out_features) % 2 != 0:
                return None
            c_mid = int(p_in.out_features) // 2
        else:
            if any(_lin_has_custom_precision(x) for x in (pa, pb)):
                return None
            c_in = int(pa.in_features)
            c_mid = int(pa.out_features)
            if int(pb.in_features) != c_in or int(pb.out_features) != c_mid:
                return None
        if ga is None or gb is None:
            g_in = _get_linear(tm, ("g_in", "proj_g", "linear_ab_g"))
            if g_in is None or _lin_has_custom_precision(g_in):
                return None
            if int(g_in.in_features) != c_in or int(g_in.out_features) != 2 * c_mid:
                return None
        else:
            if any(_lin_has_custom_precision(x) for x in (ga, gb)):
                return None
            if int(ga.in_features) != c_in or int(ga.out_features) != c_mid:
                return None
            if int(gb.in_features) != c_in or int(gb.out_features) != c_mid:
                return None
        o_lin = _get_linear(tm, ("linear_z", "proj_out", "proj_emit", "p_out", "o"))
        go_lin = _get_linear(tm, ("linear_g", "proj_out_gate", "proj_gate", "g_out", "go"))
        if o_lin is None or go_lin is None:
            return None
        if _lin_has_custom_precision(o_lin) or _lin_has_custom_precision(go_lin):
            return None
        if int(o_lin.in_features) != c_mid or int(o_lin.out_features) != c_in:
            return None
        if int(go_lin.in_features) != c_in or int(go_lin.out_features) != c_in:
            return None
        return c_in, c_mid, ni[0], ni[1]

    def _check_triattn(ta: Any, *, expected_starting: bool | None, c_z: int) -> tuple[int, int, float, bool] | None:
        if ta is None:
            return None
        starting_attr = getattr(ta, "starting", None)
        if expected_starting is not None and starting_attr is not None and bool(starting_attr) != expected_starting:
            return None
        ln = _get_norm(ta, ("layer_norm", "norm", "ln"))
        n_info = _norm_eps_and_offset(ln)
        if n_info is None:
            return None
        q = _get_linear_with_sub(ta, ("linear_q", "proj_q", "q"), ("mha",))
        k = _get_linear_with_sub(ta, ("linear_k", "proj_k", "k"), ("mha",))
        v = _get_linear_with_sub(ta, ("linear_v", "proj_v", "v"), ("mha",))
        g = _get_linear_with_sub(ta, ("linear_g", "proj_g", "g"), ("mha",))
        b = _get_linear(ta, ("linear", "linear_b", "proj_z", "b", "linear_z"))
        o = _get_linear_with_sub(ta, ("linear_o", "proj_o", "o"), ("mha",))
        if any(x is None for x in (q, k, v, g, b, o)):
            return None
        if any(_lin_has_custom_precision(x) for x in (q, k, v, g, b, o)):
            return None
        if getattr(b, "bias", None) is not None:
            return None
        if getattr(q, "bias", None) is not None or getattr(k, "bias", None) is not None or getattr(v, "bias", None) is not None:
            return None
        h_tri = int(b.out_features)
        if h_tri <= 0 or int(b.in_features) != c_z:
            return None
        hd = int(q.out_features)
        if hd <= 0 or hd % h_tri != 0 or (hd & 31) != 0:
            return None
        d_tri = hd // h_tri
        if d_tri not in (16, 32, 64) or h_tri > 16:
            return None
        if int(k.out_features) != hd or int(v.out_features) != hd or int(g.out_features) != hd:
            return None
        if int(o.in_features) != hd or int(o.out_features) != c_z:
            return None
        return h_tri, d_tri, n_info[0], n_info[1]

    def _check_swiglu_trans(tr: Any, expected_c: int) -> tuple[int, float, bool] | None:
        if tr is None or not _is_swiglu_transition(tr):
            return None
        ln = _get_norm(tr, ("layernorm1", "norm", "layer_norm", "ln", "layer_norm_1", "norm1"))
        n_info = _norm_eps_and_offset(ln)
        if n_info is None:
            return None
        for attr in ("linear_no_bias_a", "linear_no_bias_b", "linear_no_bias", "fc1", "fc2", "fc3", "fc12", "w1", "w2", "w3"):
            lin = getattr(tr, attr, None)
            if isinstance(lin, nn.Linear):
                if getattr(lin, "bias", None) is not None or _lin_has_custom_precision(lin):
                    return None
        h = _transition_hidden_dim(tr)
        if h is None or h <= 0 or _infer_trans_factor(int(h), expected_c) is None:
            return None
        return int(h), n_info[0], n_info[1]

    def _check_apb(apb: Any, c_z: int) -> tuple[int, int, int, bool, float, bool] | None:
        if apb is None or bool(getattr(apb, "has_s", False)) or bool(getattr(apb, "cross_attention_mode", False)):
            return None
        ln_s = _get_norm(apb, ("layernorm_a", "norm_s", "layer_norm_s", "ln_s", "layer_norm_a", "norm"))
        ln_z, lin_z = _get_apb_z_norm_and_linear(apb)
        ns = _norm_eps_and_offset(ln_s)
        nz = _norm_eps_and_offset(ln_z)
        if ns is None or nz is None or ns != nz or lin_z is None:
            return None
        q = _get_linear_with_sub(apb, ("linear_q", "proj_q", "q"), ("attention", "mha"))
        k = _get_linear_with_sub(apb, ("linear_k", "proj_k", "k"), ("attention", "mha"))
        v = _get_linear_with_sub(apb, ("linear_v", "proj_v", "v"), ("attention", "mha"))
        g = _get_linear_with_sub(apb, ("linear_g", "proj_g", "g"), ("attention", "mha"))
        o = _get_linear_with_sub(apb, ("linear_o", "proj_o", "o"), ("attention", "mha"))
        if any(x is None for x in (q, k, v, g, o)):
            return None
        if any(_lin_has_custom_precision(x) for x in (q, k, v, g, o, lin_z)):
            return None
        if getattr(lin_z, "bias", None) is not None or getattr(k, "bias", None) is not None or getattr(v, "bias", None) is not None:
            return None
        c_s = int(q.in_features)
        h_s = int(lin_z.out_features)
        if c_s <= 0 or h_s <= 0 or int(lin_z.in_features) != c_z:
            return None
        if int(q.out_features) != c_s or c_s % h_s != 0:
            return None
        d_s = c_s // h_s
        if int(k.out_features) != c_s or int(v.out_features) != c_s or int(g.out_features) != c_s or int(o.in_features) != c_s or int(o.out_features) != c_s:
            return None
        return c_s, h_s, d_s, getattr(q, "bias", None) is not None, ns[0], ns[1]

    blk0 = blocks[0]
    if getattr(blk0, "training", False):
        return None
    tm0 = _check_trimul(_get_blk_sub(blk0, _TM_OUT_ATTRS))
    ti0 = _check_trimul(_get_blk_sub(blk0, _TM_IN_ATTRS))
    if tm0 is None or ti0 is None or tm0 != ti0:
        return None
    c_z, c_z_mid, eps_norm, norm_has_offset = tm0
    tz0 = _check_swiglu_trans(_get_blk_sub(blk0, _TZ_ATTRS), c_z)
    if tz0 is None or tz0[1] != eps_norm or tz0[2] != norm_has_offset:
        return None
    pt_hidden = tz0[0]
    tf = _infer_trans_factor(pt_hidden, c_z)
    if tf is None:
        return None

    h_tri = 0
    d_tri = 0
    if skip_triattn:
        if _block_has_triattn(blk0):
            return None
    else:
        ts0 = _check_triattn(_get_blk_sub(blk0, _TA_START_ATTRS), expected_starting=True, c_z=c_z)
        te0 = _check_triattn(_get_blk_sub(blk0, _TA_END_ATTRS), expected_starting=None, c_z=c_z)
        if ts0 is None or te0 is None or ts0 != te0 or ts0[2] != eps_norm or ts0[3] != norm_has_offset:
            return None
        h_tri, d_tri = ts0[0], ts0[1]

    apb_sub0 = _get_sub(blk0, _APB_ATTRS)
    ts_sub0 = _get_sub(blk0, _TS_ATTRS)
    if (apb_sub0 is None) != (ts_sub0 is None):
        return None
    has_single = apb_sub0 is not None
    c_s = h_s = d_s = st_hidden = 0
    q_has_bias = False
    if has_single:
        apb0 = _check_apb(apb_sub0, c_z)
        st0 = _check_swiglu_trans(ts_sub0, apb0[0]) if apb0 is not None else None
        if apb0 is None or st0 is None:
            return None
        if apb0[4] != eps_norm or apb0[5] != norm_has_offset or st0[1] != eps_norm or st0[2] != norm_has_offset:
            return None
        c_s, h_s, d_s, q_has_bias = apb0[0], apb0[1], apb0[2], apb0[3]
        st_hidden = st0[0]
        if _validate_trans_factor(c_s, st_hidden) is None:
            return None

    for blk in blocks[1:]:
        if getattr(blk, "training", False):
            return None
        tm_o = _check_trimul(_get_blk_sub(blk, _TM_OUT_ATTRS))
        tm_i = _check_trimul(_get_blk_sub(blk, _TM_IN_ATTRS))
        tz = _check_swiglu_trans(_get_blk_sub(blk, _TZ_ATTRS), c_z)
        if tm_o != tm0 or tm_i != tm0 or tz != tz0:
            return None
        if skip_triattn:
            if _block_has_triattn(blk):
                return None
        else:
            ta_s = _check_triattn(_get_blk_sub(blk, _TA_START_ATTRS), expected_starting=True, c_z=c_z)
            ta_e = _check_triattn(_get_blk_sub(blk, _TA_END_ATTRS), expected_starting=None, c_z=c_z)
            if ta_s is None or ta_e is None or ta_s != ta_e or ta_s[:4] != (h_tri, d_tri, eps_norm, norm_has_offset):
                return None
        apb_sub = _get_sub(blk, _APB_ATTRS)
        ts_sub = _get_sub(blk, _TS_ATTRS)
        if (apb_sub is not None) != has_single or (ts_sub is not None) != has_single:
            return None
        if has_single:
            apb = _check_apb(apb_sub, c_z)
            st = _check_swiglu_trans(ts_sub, c_s)
            if apb is None or st is None or apb[:6] != (c_s, h_s, d_s, q_has_bias, eps_norm, norm_has_offset) or st != (st_hidden, eps_norm, norm_has_offset):
                return None

    op_flags = int(OpFlag.TRANS_SWIGLU)
    if skip_triattn:
        op_flags |= int(OpFlag.SKIP_TRIATTN)
    if has_single:
        op_flags |= int(OpFlag.SINGLE_APB)
        if q_has_bias:
            op_flags |= int(OpFlag.SINGLE_Q_BIAS)
    op_flags |= _detect_bias_flags(
        blocks,
        has_tm=True,
        has_ta=not skip_triattn,
        has_opm=False,
        has_apb=has_single,
    )
    return _Mol1StageSpec(
        n_blocks=len(blocks),
        c_z=c_z,
        c_z_mid=c_z_mid,
        c_s=c_s,
        h_tri=h_tri,
        d_tri=d_tri,
        h_s=h_s,
        d_s=d_s,
        pair_trans_hidden=pt_hidden,
        single_trans_hidden=st_hidden,
        trans_factor=tf,
        op_flags=op_flags,
        norm_has_offset=norm_has_offset,
        eps_norm=eps_norm,
        skip_triattn=skip_triattn,
    )


def _extract_mol1_stage_tensors(blocks: list[Any], spec: _Mol1StageSpec) -> dict[str, Any]:
    from ariax_formers.plugins.boltz2 import (
        _APB_ATTRS,
        _TA_END_ATTRS,
        _TA_START_ATTRS,
        _TM_IN_ATTRS,
        _TM_OUT_ATTRS,
        _TS_ATTRS,
        _TZ_ATTRS,
        _extract_apb,
        _extract_transition,
        _extract_triattn,
        _extract_trimul,
        _get_blk_sub,
        _get_sub,
    )

    tensors: dict[str, Any] = {}
    for i, blk in enumerate(blocks):
        p = f"b{i}"
        _extract_trimul(tensors, f"{p}.tm_out", _get_blk_sub(blk, _TM_OUT_ATTRS))  # type: ignore[arg-type]
        _extract_trimul(tensors, f"{p}.tm_in", _get_blk_sub(blk, _TM_IN_ATTRS))  # type: ignore[arg-type]
        if not spec.skip_triattn:
            _extract_triattn(tensors, f"{p}.ta_start", _get_blk_sub(blk, _TA_START_ATTRS))  # type: ignore[arg-type]
            _extract_triattn(tensors, f"{p}.ta_end", _get_blk_sub(blk, _TA_END_ATTRS))  # type: ignore[arg-type]
        _extract_transition(tensors, f"{p}.tz", _get_blk_sub(blk, _TZ_ATTRS))  # type: ignore[arg-type]
        if spec.c_s > 0:
            _extract_apb(tensors, f"{p}.apb", _get_sub(blk, _APB_ATTRS), blk=blk)  # type: ignore[arg-type]
            _extract_transition(tensors, f"{p}.ts", _get_sub(blk, _TS_ATTRS))  # type: ignore[arg-type]
    return tensors


def _cuda_dims_supported(spec: _Mol1StageSpec) -> bool:
    if spec.c_z not in (64, 128, 192, 256, 320, 384, 448, 512):
        return False
    if spec.c_z_mid not in (64, 128, 192, 256, 320, 384, 448, 512):
        return False
    if spec.c_s > 0:
        if spec.c_s not in (128, 256, 384, 512, 768, 1024):
            return False
        if spec.h_s not in (4, 8, 16, 32) or spec.d_s not in (16, 24, 32, 48, 64):
            return False
        if spec.h_s * spec.d_s != spec.c_s:
            return False
    return True


def _mps_routing_active() -> bool:
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.core import env as afm_env

    if afm_env.is_disabled() or afm_env.mps_explicitly_disabled():
        return False
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return False
    mps_opt_in = afm_backend == "metal" or afm_env.mps_enabled()
    return bool(afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in))


def _try_run_mol1_stage_native(
    blocks: list[Any],
    spec: _Mol1StageSpec,
    s: Any,
    z: Any,
    pair_mask: Any | None,
    *,
    stage_name: str,
    is_stage2: bool,
    block_kwargs: dict[str, Any] | None = None,
    transition_chunk_size: Any = None,
) -> tuple[str, Any, Any]:
    """Run one Mol-1 stage via ``pairformer_fwd`` / ``pair_only_fwd`` if safe & exact.

    Returns ``(status, s_out, z_out)`` where ``status`` is one of:
      - ``"native"``: native op ran and passed (or verification disabled/passed).
      - ``"verify_fallback"``: ``maybe_verify_output`` detected a mismatch, already
        computed and returned ``ref_out``, and the caller MUST NOT re-run the stage.
      - ``"not_run"``: native op was declined or raised before returning a verified output.
    """
    import torch

    from ariax_formers.plugins.boltz2 import (
        _autograd_active,
        _get_workspace,
        _is_pair_mask_supported_for_native,
        _resolve_op_mask_flags_and_class,
        _supported_batch_and_masks,
        _tag_all_valid_mask,
    )
    from ariax_formers.torch.build import detect_cuda_arch_id
    from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    if not isinstance(z, torch.Tensor) or z.is_meta:
        return "not_run", s, z
    if spec.c_s > 0 and (not isinstance(s, torch.Tensor) or s.is_meta):
        return "not_run", s, z
    if _autograd_active(torch):
        if z.requires_grad or (isinstance(s, torch.Tensor) and s.requires_grad):
            return "not_run", s, z
        for blk in blocks:
            for p in blk.parameters():
                if p.requires_grad:
                    return "not_run", s, z
    if pair_mask is not None and not isinstance(pair_mask, torch.Tensor):
        return "not_run", s, z

    owner = blocks[0]
    op_key = f"pairformer_fwd:{stage_name}" if spec.c_s > 0 else f"pair_only_fwd:{stage_name}"
    if is_verify_declined(PLUGIN_NAME, op_key, owner):
        record_decline(PLUGIN_NAME, op_key, "verify_mismatch_cached")
        return "not_run", s, z

    if z.device.type == "mps":
        if any(getattr(blk, "training", False) for blk in blocks) or torch.is_grad_enabled():
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
            return "not_run", s, z
        if not _mps_routing_active():
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
            return "not_run", s, z
        if z.dtype not in (torch.float32, torch.bfloat16):
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
            return "not_run", s, z
        if not spec.skip_triattn and (
            spec.h_tri <= 0 or spec.h_tri > 32 or spec.d_tri <= 0 or spec.d_tri > 64
        ):
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
            return "not_run", s, z
        if spec.c_s > 0:
            if s.device != z.device or s.dtype != z.dtype:
                record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
                return "not_run", s, z
            # Stage 2 single-track requires FP32 transition semantics (SINGLE_TRANS_FP32).
            if is_stage2 and s.dtype == torch.bfloat16:
                record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
                return "not_run", s, z
            if spec.h_s <= 0 or spec.h_s > 32 or spec.d_s <= 0 or spec.d_s > 128:
                record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
                return "not_run", s, z

    pm_was_none = pair_mask is None
    if pair_mask is None:
        eff_pm = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
    elif pair_mask.dtype == torch.bool:
        eff_pm = pair_mask.to(dtype=z.dtype)
    else:
        eff_pm = pair_mask

    if not _supported_batch_and_masks(z, s=s if spec.c_s > 0 else None, pair_mask=eff_pm):
        if z.device.type == "mps":
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
        return "not_run", s, z
    if spec.c_s > 0 and int(s.shape[-1]) != spec.c_s:
        if z.device.type == "mps":
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
        return "not_run", s, z
    if int(z.shape[-1]) != spec.c_z:
        if z.device.type == "mps":
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
        return "not_run", s, z
    if z.device.type == "cuda":
        if z.dtype != torch.bfloat16 or not _cuda_dims_supported(spec):
            return "not_run", s, z
        if spec.c_s > 0 and s.dtype not in (torch.float32, torch.bfloat16):
            return "not_run", s, z
        if spec.c_s > 0 and s.dtype == torch.bfloat16:
            ok_s, _ = check_fp32_dynamic_range(s)
            if not ok_s:
                return "not_run", s, z
        arch_raw = detect_cuda_arch_id(z.device)
        if arch_raw is None:
            return "not_run", s, z
        eff_arch = int(arch_raw)
    elif z.device.type == "mps":
        eff_arch = 0
    else:
        if z.dtype not in (torch.float32, torch.bfloat16):
            return "not_run", s, z
        if spec.c_s > 0 and s.dtype not in (torch.float32, torch.bfloat16):
            return "not_run", s, z
        eff_arch = 0

    mask_flags, mask_class = _resolve_op_mask_flags_and_class(
        pair_mask=eff_pm,
        pair_mask_was_none=pm_was_none,
        has_seq_mask=False,
        allow_separable_padded=False,
        allow_uncached_inference_scan=True,
    )
    if spec.c_s > 0:
        # Upstream Mol-1 AttentionPairBias ignores pair_mask, so require all_valid for exact parity.
        if mask_class != "all_valid":
            if z.device.type == "mps":
                record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
            return "not_run", s, z
    elif not _is_pair_mask_supported_for_native(mask_class):
        if z.device.type == "mps":
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
        return "not_run", s, z

    slab_flags = spec.op_flags
    if spec.c_s > 0:
        if z.device.type == "cuda" and s.dtype == torch.float32:
            slab_flags |= int(OpFlag.SINGLE_SEQ_FP32)
        elif is_stage2 or s.dtype == torch.float32:
            slab_flags |= int(OpFlag.SINGLE_TRANS_FP32)

    def _stage_fallback() -> Any:
        cs, cz = s, z
        amp_dev = _autocast_device_type(cz)
        for blk in blocks:
            if is_stage2:
                with torch.amp.autocast(device_type=amp_dev, enabled=False):
                    cs, cz = _invoke_mol1_block(
                        blk,
                        cs,
                        cz,
                        pair_mask,
                        block_kwargs=block_kwargs,
                        transition_chunk_size=transition_chunk_size,
                    )
            else:
                cs, cz = _invoke_mol1_block(
                    blk,
                    cs,
                    cz,
                    pair_mask,
                    block_kwargs=block_kwargs,
                    transition_chunk_size=transition_chunk_size,
                )
        return (cs, cz) if spec.c_s > 0 else cz

    if z.device.type == "mps":
        try:
            from ariax_formers.metal import _mps_dispatch

            mps_inputs: dict[str, Any] = {
                "z": z,
                "pair_mask": None if pm_was_none else eff_pm,
            }
            if spec.c_s > 0:
                mps_inputs["s"] = s
            mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                "pairformer" if spec.c_s > 0 else "pair_only",
                owner,
                mps_inputs,
                weights=_extract_mol1_stage_tensors(blocks, spec),
                n_blocks=spec.n_blocks,
                op_flags=spec.op_flags,
                h_tri=spec.h_tri,
                d_tri=spec.d_tri,
                h_s=spec.h_s,
                d_s=spec.d_s,
                eps=spec.eps_norm,
                norm_has_offset=spec.norm_has_offset,
                attn_mask_bias=-1e9,
            )
        except Exception:
            mps_res = None
        if mps_res is None:
            record_decline(PLUGIN_NAME, op_key, "mps_unsupported")
            return "not_run", s, z
        if spec.c_s > 0:
            s_out_m, z_out_m = mps_res
            verified_m = maybe_verify_output(PLUGIN_NAME, op_key, owner, _stage_fallback, (s_out_m, z_out_m))
            if is_verify_declined(PLUGIN_NAME, op_key, owner):
                return "verify_fallback", verified_m[0], verified_m[1]
            record_dispatch(PLUGIN_NAME, op_key, "mps")
            return "native", verified_m[0], verified_m[1]
        verified_zm = maybe_verify_output(PLUGIN_NAME, op_key, owner, _stage_fallback, mps_res)
        if is_verify_declined(PLUGIN_NAME, op_key, owner):
            return "verify_fallback", s, verified_zm
        record_dispatch(PLUGIN_NAME, op_key, "mps")
        return "native", s, verified_zm

    params = [p for blk in blocks for p in blk.parameters()]
    call_flags = slab_flags | mask_flags
    try:
        with _STATE_LOCK:
            _SLAB_OWNERS.add(owner)
        entry = GLOBAL_TORCH_SLAB_CACHE.get_or_build(
            owner,
            params,
            device=z.device,
            arch_id=eff_arch,
            precision_policy="bf16_ref" if z.device.type == "cpu" else (
                "single_seq_fp32" if (slab_flags & int(OpFlag.SINGLE_SEQ_FP32)) else "single_trans_fp32"
            ),
            model_kind=int(ModelKind.PROTENIX_V2),
            op_flags=slab_flags,
            allow_inference_cache=False,
            builder=lambda: pack_pairformer_slab(
                _extract_mol1_stage_tensors(blocks, spec),
                device=z.device,
                model_kind=int(ModelKind.PROTENIX_V2),
                op_flags=slab_flags,
                n_blocks=spec.n_blocks,
                c_z=spec.c_z,
                c_z_mid=spec.c_z_mid,
                c_s=spec.c_s,
                c_m=0,
                h_tri=spec.h_tri,
                d_tri=spec.d_tri,
                h_s=spec.h_s,
                d_s=spec.d_s,
                h_m=0,
                d_m=0,
                trans_factor=spec.trans_factor,
                eps_norm=spec.eps_norm,
                norm_has_offset=spec.norm_has_offset,
                arch_id=eff_arch,
                attn_mask_bias=-1e9,
                single_trans_hidden=spec.single_trans_hidden,
            ),
        )
        ws = _get_workspace(z.device)
        if spec.c_s > 0:
            seq_mask = _tag_all_valid_mask(torch.ones(s.shape[:-1], dtype=z.dtype, device=z.device))
            s_out, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                s,
                z,
                seq_mask,
                eff_pm,
                entry.slab,
                ws,
                int(ModelKind.PROTENIX_V2),
                call_flags,
                spec.n_blocks,
                spec.c_z_mid,
                spec.h_tri,
                spec.d_tri,
                spec.h_s,
                spec.d_s,
                spec.pair_trans_hidden,
                spec.single_trans_hidden,
                spec.eps_norm,
                -1e9,
                spec.norm_has_offset,
                False,
            )
            verified = maybe_verify_output(PLUGIN_NAME, op_key, owner, _stage_fallback, (s_out, z_out))
            if is_verify_declined(PLUGIN_NAME, op_key, owner):
                return "verify_fallback", verified[0], verified[1]
            return "native", verified[0], verified[1]
        z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
            z,
            eff_pm,
            entry.slab,
            ws,
            int(ModelKind.PROTENIX_V2),
            call_flags,
            spec.n_blocks,
            spec.c_z_mid,
            spec.h_tri,
            spec.d_tri,
            spec.pair_trans_hidden,
            spec.eps_norm,
            spec.norm_has_offset,
            False,
        )
        verified_z = maybe_verify_output(PLUGIN_NAME, op_key, owner, _stage_fallback, z_out)
        if is_verify_declined(PLUGIN_NAME, op_key, owner):
            return "verify_fallback", s, verified_z
        return "native", s, verified_z
    except (RuntimeError, NotImplementedError, ValueError, TypeError):
        return "not_run", s, z


def _stage_definitely_cannot_run_native(
    blocks: list[Any],
    spec: _Mol1StageSpec | None,
    s: Any,
    z: Any,
    *,
    stage_name: str,
) -> bool:
    """Return True if *blocks* definitely cannot run natively without running stage 1 first."""
    if spec is None or not blocks:
        return True
    import torch

    from ariax_formers.plugins.boltz2 import _autograd_active

    op_key = f"pairformer_fwd:{stage_name}" if spec.c_s > 0 else f"pair_only_fwd:{stage_name}"
    if is_verify_declined(PLUGIN_NAME, op_key, blocks[0]):
        return True
    if not isinstance(z, torch.Tensor) or z.is_meta:
        return True
    if spec.c_s > 0 and (not isinstance(s, torch.Tensor) or s.is_meta):
        return True
    if _autograd_active(torch):
        if z.requires_grad or (isinstance(s, torch.Tensor) and s.requires_grad):
            return True
        for blk in blocks:
            for p in blk.parameters():
                if p.requires_grad:
                    return True
    if z.device.type == "cuda":
        if z.dtype != torch.bfloat16 or not _cuda_dims_supported(spec):
            return True
        if spec.c_s > 0 and s.dtype not in (torch.float32, torch.bfloat16):
            return True
    elif z.device.type == "mps":
        if any(getattr(blk, "training", False) for blk in blocks) or torch.is_grad_enabled():
            return True
        if not _mps_routing_active():
            return True
        if z.dtype not in (torch.float32, torch.bfloat16):
            return True
        if not spec.skip_triattn and (
            spec.h_tri <= 0 or spec.h_tri > 32 or spec.d_tri <= 0 or spec.d_tri > 64
        ):
            return True
        if spec.c_s > 0:
            if s.device != z.device or s.dtype != z.dtype:
                return True
            if stage_name == "stage2" and s.dtype == torch.bfloat16:
                return True
            if spec.h_s <= 0 or spec.h_s > 32 or spec.d_s <= 0 or spec.d_s > 128:
                return True
    else:
        if z.dtype not in (torch.float32, torch.bfloat16):
            return True
        if spec.c_s > 0 and s.dtype not in (torch.float32, torch.bfloat16):
            return True
    return False


def _run_mol1_split_forward(
    mod: Any,
    parts: dict[str, Any],
    s: Any,
    z: Any,
    pair_mask: Any | None = None,
    *,
    orig_fn: Any = None,
    orig_args: tuple[Any, ...] | None = None,
    orig_kwargs: dict[str, Any] | None = None,
    block_kwargs: dict[str, Any] | None = None,
    stage1_trans_chunk_size: Any = None,
    stage2_trans_chunk_size: Any = None,
) -> tuple[str, tuple[Any, Any]]:
    """Execute split Mol-1 forward using native stage ops when eligible, else exact PyTorch."""
    del mod
    import torch

    orig_s_dtype = s.dtype if s is not None else None
    orig_z_dtype = z.dtype
    cur_s = s
    cur_z = z

    s1_blocks = parts["stage1_blocks"]
    s2_blocks = parts["stage2_blocks"]

    s1_status = "not_run"
    s1_spec = _inspect_mol1_stage_spec(s1_blocks, skip_triattn=True)
    if s1_spec is not None:
        s1_status, cur_s, cur_z = _try_run_mol1_stage_native(
            s1_blocks,
            s1_spec,
            cur_s,
            cur_z,
            pair_mask,
            stage_name="stage1",
            is_stage2=False,
            block_kwargs=block_kwargs,
            transition_chunk_size=stage1_trans_chunk_size,
        )

    s2_spec: _Mol1StageSpec | None = None
    if s1_status == "not_run":
        s2_spec = _inspect_mol1_stage_spec(s2_blocks, skip_triattn=False)
        if orig_fn is not None and _stage_definitely_cannot_run_native(
            s2_blocks, s2_spec, cur_s, cur_z, stage_name="stage2"
        ):
            return "fallback_orig", orig_fn(*(orig_args or ()), **(orig_kwargs or {}))
        for blk in s1_blocks:
            cur_s, cur_z = _invoke_mol1_block(
                blk,
                cur_s,
                cur_z,
                pair_mask,
                block_kwargs=block_kwargs,
                transition_chunk_size=stage1_trans_chunk_size,
            )

    cur_s, cur_z = _apply_mol1_adapter(parts["down_adapter"], cur_s, cur_z)

    # Stage 2: preserve strict FP32 single-track dynamics when inputs are FP32
    # while leaving original dtype intact on stock fallback (e.g. BF16 weights).
    s2_status = "not_run"
    if s2_spec is None:
        s2_spec = _inspect_mol1_stage_spec(s2_blocks, skip_triattn=False)
    if s2_spec is not None:
        s2_status, cur_s, cur_z = _try_run_mol1_stage_native(
            s2_blocks,
            s2_spec,
            cur_s,
            cur_z,
            pair_mask,
            stage_name="stage2",
            is_stage2=True,
            block_kwargs=block_kwargs,
            transition_chunk_size=stage2_trans_chunk_size,
        )
    if s2_status == "not_run":
        amp_dev = _autocast_device_type(cur_z)
        for blk in s2_blocks:
            with torch.amp.autocast(device_type=amp_dev, enabled=False):
                cur_s, cur_z = _invoke_mol1_block(
                    blk,
                    cur_s,
                    cur_z,
                    pair_mask,
                    block_kwargs=block_kwargs,
                    transition_chunk_size=stage2_trans_chunk_size,
                )

    cur_s, cur_z = _apply_mol1_adapter(parts["up_adapter"], cur_s, cur_z)
    if cur_s is not None and orig_s_dtype is not None and cur_s.dtype != orig_s_dtype:
        cur_s = cur_s.to(orig_s_dtype)
    if cur_z.dtype != orig_z_dtype:
        cur_z = cur_z.to(orig_z_dtype)
    if s1_status == "native" and s2_status == "native":
        mode = "pairformer_fwd"
    elif s1_status == "native" or s2_status == "native":
        mode = "stage_native_plus_fp32"
    elif s1_status == "verify_fallback" or s2_status == "verify_fallback":
        mode = "verify_fallback"
    else:
        mode = "split_trunk_fp32"
    return mode, (cur_s, cur_z)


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

    if not set(kwargs.keys()).issubset(_MOL1_ALLOWED_KWARGS) or len(args) > len(_MOL1_PARAM_ORDER):
        record_decline(PLUGIN_NAME, "split_trunk", "unsupported_signature")
        return orig_fn(*args, **kwargs)
    bound: dict[str, Any] = {}
    for name, val in zip(_MOL1_PARAM_ORDER, args):
        bound[name] = val
    for k, v in kwargs.items():
        if k in bound:
            record_decline(PLUGIN_NAME, "split_trunk", "duplicate_arg")
            return orig_fn(*args, **kwargs)
        bound[k] = v

    tm_sel = bound.get("triangle_multiplicative", "torch")
    if tm_sel not in _MOL1_ALLOWED_TM_SELECTORS:
        record_decline(PLUGIN_NAME, "split_trunk", f"unsupported_triangle_multiplicative:{tm_sel}")
        return orig_fn(*args, **kwargs)
    ta_sel = bound.get("triangle_attention", "torch")
    if ta_sel not in _MOL1_ALLOWED_TA_SELECTORS:
        record_decline(PLUGIN_NAME, "split_trunk", f"unsupported_triangle_attention:{ta_sel}")
        return orig_fn(*args, **kwargs)
    inplace_safe = bound.get("inplace_safe", False)
    if inplace_safe is not None and not isinstance(inplace_safe, bool):
        record_decline(PLUGIN_NAME, "split_trunk", f"unsupported_inplace_safe:{type(inplace_safe).__name__}")
        return orig_fn(*args, **kwargs)

    s = bound.get("s")
    z = bound.get("z")
    if z is None:
        record_decline(PLUGIN_NAME, "split_trunk", "missing_z")
        return orig_fn(*args, **kwargs)
    if (
        ta_sel == "cuequivariance"
        and hasattr(z, "shape")
        and len(z.shape) >= 3
        and (int(z.shape[-2]) <= 16 or int(z.shape[-3]) <= 16)
    ):
        record_decline(PLUGIN_NAME, "split_trunk", "cueq_triattn_short_seq_unscaled_q")
        return orig_fn(*args, **kwargs)

    # Decline split dispatch under incompatible autocast (e.g. BF16/FP16) so
    # down_adapter BF16 output never collides with stage-2 FP32 disabled autocast.
    import torch

    amp_dev = _autocast_device_type(z)
    try:
        amp_on = bool(torch.is_autocast_enabled(amp_dev))
    except TypeError:
        if amp_dev == "cpu":
            amp_on = bool(torch.is_autocast_cpu_enabled())
        elif amp_dev == "mps":
            amp_on = bool(getattr(torch, "is_autocast_mps_enabled", lambda: False)())
        else:
            amp_on = bool(torch.is_autocast_enabled())
    if amp_on:
        try:
            amp_dt = torch.get_autocast_dtype(amp_dev)
        except (AttributeError, TypeError):
            if amp_dev == "cpu" and hasattr(torch, "get_autocast_cpu_dtype"):
                amp_dt = torch.get_autocast_cpu_dtype()
            elif amp_dev == "mps" and hasattr(torch, "get_autocast_mps_dtype"):
                amp_dt = torch.get_autocast_mps_dtype()
            elif hasattr(torch, "get_autocast_gpu_dtype"):
                amp_dt = torch.get_autocast_gpu_dtype()
            else:
                amp_dt = None
        if amp_dt != torch.float32:
            record_decline(PLUGIN_NAME, "split_trunk", f"incompatible_autocast:{amp_dt}")
            return orig_fn(*args, **kwargs)

    if _is_mol1_graph_capture(z) or _is_mol1_graph_capture(s):
        record_decline(PLUGIN_NAME, "split_trunk", "cuda_graph_capture")
        return orig_fn(*args, **kwargs)

    # Guard against FP16/BF16 overflow near 300,000.
    if s is not None and getattr(s, "dtype", None) != torch.float32:
        ok_s, s_reason = check_fp32_dynamic_range(s)
        if not ok_s:
            record_decline(PLUGIN_NAME, "split_trunk", s_reason)
            return orig_fn(*args, **kwargs)

    block_kwargs: dict[str, Any] = {}
    for k in ("triangle_multiplicative", "triangle_attention", "inplace_safe", "chunk_size"):
        if k in bound:
            block_kwargs[k] = bound[k]
    mode, out = _run_mol1_split_forward(
        inst,
        parts,
        s,
        z,
        pair_mask=bound.get("pair_mask"),
        orig_fn=orig_fn,
        orig_args=args,
        orig_kwargs=kwargs,
        block_kwargs=block_kwargs or None,
        stage1_trans_chunk_size=bound.get("pairmixer_transition_chunk_size"),
        stage2_trans_chunk_size=bound.get("pairformer_transition_chunk_size"),
    )
    if mode == "fallback_orig":
        record_decline(PLUGIN_NAME, "split_trunk", "no_native_stage")
        return out
    if mode == "verify_fallback":
        return out
    record_dispatch(PLUGIN_NAME, "heterogeneous_448_320", mode)
    return out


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
        "mol.model.modules.pairformer",
        "mol.model.mol",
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
            slab_owners = list(_SLAB_OWNERS)
            seen_instances = list(_SEEN_INSTANCES)
            _CONVERTED_INSTANCES.clear()
            _SHIMMED_INSTANCES.clear()
            _SLAB_OWNERS.clear()
            _SEEN_INSTANCES.clear()
        for inst in to_unshim:
            unpatch_instance_method(inst, "forward", self.name)
        evict_map: dict[int, Any] = {}
        for obj in (*slab_owners, *to_unshim, *to_unconvert, *seen_instances):
            evict_map[id(obj)] = obj
        if evict_map and "ariax_formers.torch.weight_cache" in sys.modules:
            try:
                from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

                for owner in evict_map.values():
                    try:
                        GLOBAL_TORCH_SLAB_CACHE.evict_module(owner, remove_hook=True)
                    except Exception:
                        pass
            except Exception:
                pass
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
