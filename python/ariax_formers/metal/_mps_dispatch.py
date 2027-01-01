# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""PyTorch MPS native Metal dispatch wrappers, memory governor, and autograd hooks.

Strict lazy-import invariant: importing this module NEVER imports ``torch``,
``jax``, or ``numpy``, and NEVER initializes a Metal or MPS device.

Fail-open invariant: when running on non-macOS, missing MPS, disabled via
``AFM_DISABLE=1`` / ``AFM_MPS=0`` / ``AFM_MPS_EXPERIMENTAL=0`` /
``AFM_BACKEND=cpu``, or when a shape/dtype exceeds supported Metal limits,
callers can cleanly detect availability via :func:`is_mps_native_available`
or fall back to stock PyTorch MPS ops.
"""
from __future__ import annotations

import struct
import sys
import threading
from typing import Any

from ariax_formers.core import env as afm_env
from . import _mps_autograd
from . import mps_build
from ._mps_weight_cache import GLOBAL_MPS_WEIGHT_CACHE, MpsWeightCache

ENV_MPS = "AFM_MPS"
ENV_MPS_EXPERIMENTAL = "AFM_MPS_EXPERIMENTAL"

NORM_NONE = 0
NORM_HEAD_RMS = 1
NORM_FULL_DIM_LN = 2
NORM_HEAD_LN = 3

MPNN_ACT_GELU_TANH = 0
MPNN_ACT_RELU = 1
MPNN_ACT_GELU_EXACT = 2

MOD_STATUS_GEMM_SG = 1 << 0
MOD_STATUS_ATTN_SG = 1 << 1
MOD_STATUS_TRIMUL_SG = 1 << 2
MOD_STATUS_GEMM_M4 = 1 << 3
MOD_STATUS_ATTN_M4 = 1 << 4
MOD_STATUS_TRIMUL_M4 = 1 << 5

_LOAD_LOCK = threading.Lock()
_CACHED_EXT: Any | None = None
_LOAD_ERROR: str | None = None

_FROZEN_BWD_STATS_LOCK = threading.Lock()
_FROZEN_BWD_STATS: dict[str, Any] = {
    "stacks_dispatched": 0,
    "declines": {},
}

get_mps_autograd_stats = _mps_autograd.get_mps_autograd_stats
reset_mps_autograd_stats = _mps_autograd.reset_mps_autograd_stats


def _record_frozen_bwd_decline(reason: str) -> None:
    key = str(reason)
    with _FROZEN_BWD_STATS_LOCK:
        declines = _FROZEN_BWD_STATS["declines"]
        declines[key] = int(declines.get(key, 0)) + 1


def _record_frozen_bwd_dispatch() -> None:
    with _FROZEN_BWD_STATS_LOCK:
        _FROZEN_BWD_STATS["stacks_dispatched"] = int(_FROZEN_BWD_STATS["stacks_dispatched"]) + 1


def get_mps_frozen_bwd_stats() -> dict[str, Any]:
    """Return a snapshot of frozen-weight differentiable MPS pair-stack telemetry."""
    with _FROZEN_BWD_STATS_LOCK:
        return {
            "stacks_dispatched": int(_FROZEN_BWD_STATS["stacks_dispatched"]),
            "declines": dict(_FROZEN_BWD_STATS["declines"]),
        }


def reset_mps_frozen_bwd_stats() -> None:
    """Reset frozen-weight differentiable MPS pair-stack telemetry counters."""
    with _FROZEN_BWD_STATS_LOCK:
        _FROZEN_BWD_STATS["stacks_dispatched"] = 0
        _FROZEN_BWD_STATS["declines"] = {}


def _can_use_mps_frozen_bwd_pair_stack(
    *,
    allow_frozen_input_grad: bool,
    cur_mod: Any,
    kind: str,
    z: Any,
    pair_mask: Any | None,
    ext: Any | None,
    skip_ta: bool,
    skip_tm: bool,
    swiglu: bool,
    has_single: bool,
    swap_ab_in: bool,
    n_blocks: int,
    weights: dict[str, Any],
) -> bool:
    """Strict native preflight for frozen-weight differentiable MPS pair/ESMFold2 stacks."""
    if not allow_frozen_input_grad:
        return False
    import torch

    if not torch.is_grad_enabled():
        return False
    if getattr(cur_mod, "training", False):
        _record_frozen_bwd_decline("training_mode")
        return False
    if has_single:
        _record_frozen_bwd_decline("has_single")
        return False
    if kind not in ("esmfold2", "pair_only"):
        _record_frozen_bwd_decline("unsupported_kind")
        return False
    if not isinstance(z, torch.Tensor) or not z.requires_grad:
        _record_frozen_bwd_decline("z_no_grad")
        return False
    if pair_mask is not None and isinstance(pair_mask, torch.Tensor) and pair_mask.requires_grad:
        _record_frozen_bwd_decline("pair_mask_requires_grad")
        return False
    if isinstance(cur_mod, torch.nn.Module):
        for param in cur_mod.parameters():
            if getattr(param, "requires_grad", False):
                _record_frozen_bwd_decline("trainable_param")
                return False
    for val in weights.values():
        if isinstance(val, torch.Tensor) and val.requires_grad:
            _record_frozen_bwd_decline("trainable_weight")
            return False
    if ext is None:
        _record_frozen_bwd_decline("ext_missing")
        return False
    for sym in ("trimul_full", "trimul_bwd", "pair_swiglu", "pair_swiglu_bwd"):
        if not hasattr(ext, sym):
            _record_frozen_bwd_decline(f"missing_{sym}")
            return False
    if not skip_ta:
        _record_frozen_bwd_decline("triattn_not_skipped")
        return False
    if skip_tm:
        _record_frozen_bwd_decline("trimul_skipped")
        return False
    if not swiglu:
        _record_frozen_bwd_decline("non_swiglu")
        return False
    if swap_ab_in:
        _record_frozen_bwd_decline("swap_ab_in")
        return False
    if n_blocks <= 0:
        _record_frozen_bwd_decline("invalid_n_blocks")
        return False
    if int(z.shape[-1]) > 4096:
        _record_frozen_bwd_decline("c_z_too_large")
        return False
    for idx in range(n_blocks):
        p = f"b{idx}"
        for tm_name in ("tm_out", "tm_in"):
            tp = f"{p}.{tm_name}"
            for w_name in ("pa.w", "ga.w", "pb.w", "gb.w", "o.w", "go.w"):
                if not isinstance(weights.get(f"{tp}.{w_name}"), torch.Tensor):
                    _record_frozen_bwd_decline("missing_trimul_weight")
                    return False
            for b_name in ("pa.b", "ga.b", "pb.b", "gb.b", "o.b", "go.b"):
                if weights.get(f"{tp}.{b_name}") is not None:
                    _record_frozen_bwd_decline("trimul_bias_unsupported")
                    return False
        tz_p = f"{p}.tz"
        tz_aw = weights.get(f"{tz_p}.a.w")
        tz_bw = weights.get(f"{tz_p}.b.w")
        tz_ow = weights.get(f"{tz_p}.o.w")
        if not (
            isinstance(tz_aw, torch.Tensor)
            and isinstance(tz_bw, torch.Tensor)
            and isinstance(tz_ow, torch.Tensor)
        ):
            _record_frozen_bwd_decline("missing_swiglu_weight")
            return False
        if weights.get(f"{tz_p}.a.b") is not None or weights.get(f"{tz_p}.b.b") is not None:
            _record_frozen_bwd_decline("swiglu_up_bias_unsupported")
            return False
        if int(tz_aw.shape[0]) > 16384:
            _record_frozen_bwd_decline("swiglu_hidden_too_large")
            return False
    return True


def mps_enabled(*, default: bool = True) -> bool:
    """Return True if Apple Silicon PyTorch MPS routing is permitted by env."""
    if afm_env.is_disabled():
        return False
    return afm_env.get_env_bool(
        ENV_MPS,
        aliases=(ENV_MPS_EXPERIMENTAL,),
        default=default,
    )


def mps_experimental_enabled(*, default: bool = True) -> bool:
    """Backwards-compatible alias for :func:`mps_enabled` (default ``True``)."""
    return mps_enabled(default=default)


def _mps_auto_build_allowed(afm_backend: str) -> bool:
    """Return True when env allows on-demand MPS bridge compilation."""
    if afm_env.is_disabled() or afm_env.mps_explicitly_disabled():
        return False
    if afm_backend in ("cuda", "tpu", "cpu"):
        return False
    if afm_backend == "metal":
        return True
    return afm_env.mps_enabled()


def _get_ext(*, require: bool = False, auto_build: bool = True) -> Any | None:
    global _CACHED_EXT, _LOAD_ERROR
    if (
        afm_env.is_disabled()
        or afm_env.mps_explicitly_disabled()
        or not mps_build.is_macos_arm64()
    ):
        if require:
            raise RuntimeError("Native Metal MPS backend is unavailable on this host/env.")
        return None
    with _LOAD_LOCK:
        if _CACHED_EXT is not None:
            return _CACHED_EXT
        if _LOAD_ERROR is not None and not auto_build:
            if require:
                raise RuntimeError(_LOAD_ERROR)
            return None
        if not auto_build and "torch" not in sys.modules:
            if not mps_build.has_any_cached_torch_ext():
                if require:
                    raise RuntimeError("ariax_formers_mps extension is not loaded and auto_build=False.")
                return None
        try:
            import torch

            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                _LOAD_ERROR = "PyTorch MPS backend is not available."
                if require:
                    raise RuntimeError(_LOAD_ERROR)
                return None
            ext = mps_build.load_metal_mps_ext(auto_build=auto_build)
            _CACHED_EXT = ext
            _LOAD_ERROR = None
            return ext
        except Exception as exc:  # pragma: no cover - fail-open path
            _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
            if require:
                raise
            return None


def _is_mps_opted_in() -> bool:
    """Return True when env permits default-on or explicit native Metal MPS routing."""
    if afm_env.is_disabled() or afm_env.mps_explicitly_disabled():
        return False
    raw_backend = (afm_env.get_env_str("AFM_BACKEND", default="auto") or "auto").strip().lower()
    if raw_backend in ("cuda", "tpu", "cpu"):
        return False
    if raw_backend == "metal":
        return True
    return mps_enabled(default=True)


def is_mps_native_available(*, auto_build: bool = False, require_experimental_flag: bool = True) -> bool:
    """Probe whether the native Metal PyTorch MPS backend can be used.

    Default-ON on Apple Silicon (``darwin`` / ``arm64``) unless disabled via
    ``AFM_DISABLE=1``, ``AFM_MPS=0``, or (when ``require_experimental_flag=True``)
    legacy ``AFM_MPS_EXPERIMENTAL=0``. Checks env flags and ``is_macos_arm64()``
    BEFORE importing ``torch``, so disabled or non-macOS callers pay zero eager
    ``torch`` import.
    """
    if afm_env.is_disabled() or afm_env.mps_explicitly_disabled():
        return False
    if require_experimental_flag and not mps_enabled(default=True):
        return False
    if not mps_build.is_macos_arm64():
        return False
    return _get_ext(require=False, auto_build=auto_build) is not None


def last_load_error() -> str | None:
    """Return the most recent non-fatal load/build error string, if any."""
    return _LOAD_ERROR


def modular_status() -> int:
    """Return bitmask of loaded modular Metal shader libraries (SG/M4)."""
    ext = _get_ext(require=True, auto_build=True)
    return int(ext.modular_status())


def query_unified_memory() -> dict[str, int | bool]:
    """Query Apple Silicon Metal unified-memory stats via the core C-ABI."""
    ext = _get_ext(require=True, auto_build=True)
    has_unified, rec_max, cur_alloc, max_buf = ext.query_memory()
    return {
        "has_unified_memory": bool(has_unified),
        "recommended_max_working_set_bytes": int(rec_max),
        "current_allocated_bytes": int(cur_alloc),
        "max_buffer_length_bytes": int(max_buf),
    }


def check_memory_fit(requested_bytes: int, headroom_bytes: int = 0) -> dict[str, int | bool]:
    """Preflight check against ``recommendedMaxWorkingSetSize`` before allocation."""
    ext = _get_ext(require=True, auto_build=True)
    fits, recommend_chunked, status = ext.check_memory_fit(int(requested_bytes), int(headroom_bytes))
    return {
        "fits": bool(fits),
        "recommend_chunked": bool(recommend_chunked),
        "status": int(status),
    }


def _to_f32_opt(t: Any | None) -> Any | None:
    if t is None:
        return None
    import torch

    return t if t.dtype == torch.float32 else t.to(torch.float32)


def _pair_swiglu_ref(
    x: Any,
    ln_gamma: Any | None,
    ln_beta: Any | None,
    w_gate: Any,
    w_value: Any,
    w_down: Any,
    b_down: Any | None,
    residual: Any | None,
    eps: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    if ln_beta is not None and ln_gamma is None:
        raise ValueError("ln_beta cannot be provided without ln_gamma")
    orig_dt = x.dtype
    xf = x.float()
    if ln_gamma is not None:
        xf = F.layer_norm(
            xf,
            (xf.shape[-1],),
            ln_gamma.float(),
            ln_beta.float() if ln_beta is not None else None,
            eps,
        )
    g = F.linear(xf, w_gate.float())
    v = F.linear(xf, w_value.float())
    h = F.silu(g) * v
    out = F.linear(h, w_down.float(), b_down.float() if b_down is not None else None)
    if residual is not None:
        out = out + residual.float()
    return out.to(orig_dt)


def pair_swiglu(
    x: Any,
    w_gate: Any,
    w_value: Any,
    w_down: Any,
    *,
    ln_gamma: Any | None = None,
    ln_beta: Any | None = None,
    b_down: Any | None = None,
    residual: Any | None = None,
    eps: float = 1e-5,
) -> Any:
    """Fused LayerNorm + SwiGLU PairTransition on Apple Silicon MPS (autograd-safe)."""
    import torch

    if ln_beta is not None and ln_gamma is None:
        raise ValueError("ln_beta cannot be provided without ln_gamma")
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False)
        for t in (x, ln_gamma, ln_beta, w_gate, w_value, w_down, b_down, residual)
    )
    use_native = (
        x.device.type == "mps"
        and x.shape[-1] <= 4096
        and w_gate.shape[0] <= 16384
        and _get_ext(require=False, auto_build=True) is not None
    )
    if not use_native:
        return _pair_swiglu_ref(x, ln_gamma, ln_beta, w_gate, w_value, w_down, b_down, residual, eps)

    ext = _get_ext(require=True, auto_build=True)
    lg_f = _to_f32_opt(ln_gamma)
    lb_f = _to_f32_opt(ln_beta)
    bd_f = _to_f32_opt(b_down)

    if not need_grad:
        return ext.pair_swiglu(x, lg_f, lb_f, w_gate, w_value, w_down, bd_f, residual, float(eps))

    if hasattr(ext, "pair_swiglu_bwd"):
        return _mps_autograd.make_pair_swiglu_fn(ext).apply(
            x, w_gate, w_value, w_down, ln_gamma, ln_beta, b_down, residual, float(eps)
        )

    class _PairSwigluFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, _x: Any, _wg: Any, _wv: Any, _wd: Any, _lg: Any, _lb: Any, _bd: Any, _res: Any) -> Any:
            ctx.save_for_backward(_x, _wg, _wv, _wd, _lg, _lb, _bd, _res)
            ctx.eps = float(eps)
            return ext.pair_swiglu(_x.detach(), _to_f32_opt(_lg), _to_f32_opt(_lb), _wg.detach(), _wv.detach(), _wd.detach(), _to_f32_opt(_bd), _res.detach() if _res is not None else None, ctx.eps)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            _x, _wg, _wv, _wd, _lg, _lb, _bd, _res = ctx.saved_tensors
            inputs = [_x, _wg, _wv, _wd, _lg, _lb, _bd, _res]
            with torch.enable_grad():
                detached = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in inputs]
                ref = _pair_swiglu_ref(detached[0], detached[4], detached[5], detached[1], detached[2], detached[3], detached[6], detached[7], ctx.eps)
                req = [t for t in detached if t is not None and t.requires_grad]
                grads_req = torch.autograd.grad(ref, req, grad_out, allow_unused=True) if req else ()
            out_grads: list[Any] = []
            gi = 0
            for t in detached:
                if t is not None and t.requires_grad:
                    out_grads.append(grads_req[gi])
                    gi += 1
                else:
                    out_grads.append(None)
            return tuple(out_grads)

    return _PairSwigluFn.apply(x, w_gate, w_value, w_down, ln_gamma, ln_beta, b_down, residual)


def _triattn_ref_with_lse(
    q: Any,
    k: Any,
    v: Any,
    pair_bias: Any | None,
    mask: Any | None,
    gate: Any | None,
    is_ending: bool,
    bias_bhlh: bool,
    bias_transpose: bool,
    scale: float,
    write_lse: bool = False,
) -> tuple[Any, Any]:
    import math
    import torch

    orig_dt = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    if is_ending:
        qf = qf.permute(0, 2, 3, 1, 4)
        kf = kf.permute(0, 2, 3, 1, 4)
        vf = vf.permute(0, 2, 3, 1, 4)
        mf = mask.float().transpose(-1, -2) if mask is not None else None
    else:
        qf = qf.permute(0, 1, 3, 2, 4)
        kf = kf.permute(0, 1, 3, 2, 4)
        vf = vf.permute(0, 1, 3, 2, 4)
        mf = mask.float() if mask is not None else None
    if mf is not None:
        valid_k = (mf != 0.0).unsqueeze(2).unsqueeze(-1)
        kf = torch.where(valid_k, kf, torch.zeros_like(kf))
        vf = torch.where(valid_k, vf, torch.zeros_like(vf))
    eff_scale = scale if scale != 0.0 else (1.0 / math.sqrt(q.shape[-1]))
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * eff_scale
    if pair_bias is not None:
        bf = pair_bias.float()
        if not bias_bhlh:
            bf = bf.permute(0, 3, 1, 2)
        if bias_transpose:
            bf = bf.transpose(-1, -2)
        scores = scores + bf.unsqueeze(1)
    if mf is not None:
        scores = scores.masked_fill((mf == 0.0).unsqueeze(2).unsqueeze(2), float("-inf"))
    masked_k = torch.isinf(scores) & (scores < 0)
    row_all_masked = masked_k.all(dim=-1)
    safe_scores = torch.where(row_all_masked.unsqueeze(-1), torch.zeros_like(scores), scores)
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(masked_k | row_all_masked.unsqueeze(-1), torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vf)
    # [B, i, H, j] (starting) or [B, j, H, i] (ending) -> [B, L, L, H]
    row_all_masked_out = (
        row_all_masked.permute(0, 3, 1, 2) if is_ending else row_all_masked.permute(0, 1, 3, 2)
    )
    lse_out: Any
    if write_lse:
        lse = torch.logsumexp(safe_scores, dim=-1)
        lse = torch.where(row_all_masked, torch.full_like(lse, float("-inf")), lse)
        lse_out = (
            lse.permute(0, 3, 1, 2).contiguous()
            if is_ending
            else lse.permute(0, 1, 3, 2).contiguous()
        )
    else:
        lse_out = torch.empty((0,), device=q.device, dtype=torch.float32)
    if is_ending:
        out = out.permute(0, 3, 1, 2, 4)
    else:
        out = out.permute(0, 1, 3, 2, 4)
    if gate is not None:
        gf = gate.float()
        safe_gate = torch.where(row_all_masked_out.unsqueeze(-1), torch.zeros_like(gf), gf)
        out = out * torch.sigmoid(safe_gate)
    return out.to(orig_dt), lse_out


def triattn_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    pair_bias: Any | None = None,
    mask: Any | None = None,
    gate: Any | None = None,
    is_ending: bool = False,
    bias_bhlh: bool = False,
    bias_transpose: bool = False,
    write_lse: bool = False,
    scale: float = 0.0,
) -> tuple[Any, Any]:
    """Online-softmax Flash Triangle Attention (`starting` / `ending`) on MPS."""
    import torch

    B, L, L2, H, D = q.shape
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False) for t in (q, k, v, pair_bias, gate)
    )
    use_native = (
        q.device.type == "mps"
        and L == L2
        and 1 <= H <= 32
        and 1 <= D <= 64
        and _get_ext(require=False, auto_build=True) is not None
    )
    if not use_native:
        return _triattn_ref_with_lse(
            q, k, v, pair_bias, mask, gate, is_ending, bias_bhlh, bias_transpose, scale, write_lse=write_lse
        )

    ext = _get_ext(require=True, auto_build=True)
    mf = _to_f32_opt(mask)
    if not need_grad:
        return ext.triattn_fwd(q, k, v, pair_bias, mf, gate, is_ending, bias_bhlh, bias_transpose, write_lse, float(scale))

    if hasattr(ext, "triattn_bwd"):
        return _mps_autograd.make_triattn_fn(ext, _triattn_ref_with_lse).apply(
            q, k, v, pair_bias, mask, gate,
            bool(is_ending), bool(bias_bhlh), bool(bias_transpose), bool(write_lse), float(scale),
        )

    class _TriAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, _q: Any, _k: Any, _v: Any, _pb: Any, _m: Any, _g: Any) -> tuple[Any, Any]:
            ctx.save_for_backward(_q, _k, _v, _pb, _m, _g)
            ctx.cfg = (is_ending, bias_bhlh, bias_transpose, float(scale), bool(write_lse))
            out, lse = ext.triattn_fwd(
                _q.detach(), _k.detach(), _v.detach(),
                _pb.detach() if _pb is not None else None,
                _to_f32_opt(_m),
                _g.detach() if _g is not None else None,
                is_ending, bias_bhlh, bias_transpose, bool(write_lse), float(scale),
            )
            if not write_lse:
                ctx.mark_non_differentiable(lse)
            return out, lse

        @staticmethod
        def backward(ctx: Any, grad_out: Any, grad_lse: Any) -> tuple[Any, ...]:
            _q, _k, _v, _pb, _m, _g = ctx.saved_tensors
            ie, bhlh, btr, sc, wl = ctx.cfg
            inputs = [_q, _k, _v, _pb, _m, _g]
            with torch.enable_grad():
                det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in inputs]
                ref_out, ref_lse = _triattn_ref_with_lse(
                    det[0], det[1], det[2], det[3], det[4], det[5], ie, bhlh, btr, sc, write_lse=wl
                )
                req = [t for t in det if t is not None and t.requires_grad]
                if not req:
                    return (None,) * len(det)
                outputs: list[Any] = []
                grad_outputs: list[Any] = []
                if grad_out is not None and ref_out.requires_grad:
                    outputs.append(ref_out)
                    grad_outputs.append(grad_out)
                if wl and grad_lse is not None and ref_lse.requires_grad:
                    outputs.append(ref_lse)
                    grad_outputs.append(grad_lse)
                grads = (
                    torch.autograd.grad(outputs, req, grad_outputs, allow_unused=True)
                    if outputs
                    else (None,) * len(req)
                )
            out_g: list[Any] = []
            gi = 0
            for t in det:
                if t is not None and t.requires_grad:
                    out_g.append(grads[gi])
                    gi += 1
                else:
                    out_g.append(None)
            return tuple(out_g)

    return _TriAttnFn.apply(q, k, v, pair_bias, mask, gate)


def trimul_in_gate(
    *,
    z: Any | None = None,
    ln_gamma: Any | None = None,
    ln_beta: Any | None = None,
    w_a: Any | None = None,
    b_a: Any | None = None,
    w_ga: Any | None = None,
    b_ga: Any | None = None,
    w_b: Any | None = None,
    b_b: Any | None = None,
    w_gb: Any | None = None,
    b_gb: Any | None = None,
    a_proj: Any | None = None,
    ga_proj: Any | None = None,
    b_proj: Any | None = None,
    gb_proj: Any | None = None,
    mask: Any | None = None,
    write_xnorm: bool = False,
    eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Fused TriMul input LayerNorm + gating (supports preprojected or fused mode)."""
    ext = _get_ext(require=True, auto_build=True)
    mf = _to_f32_opt(mask)
    if a_proj is not None:
        return ext.trimul_in_pre(a_proj, ga_proj, b_proj, gb_proj, mf)
    return ext.trimul_in_fused(
        z,
        mf,
        _to_f32_opt(ln_gamma),
        _to_f32_opt(ln_beta),
        w_a,
        _to_f32_opt(b_a),
        w_ga,
        _to_f32_opt(b_ga),
        w_b,
        _to_f32_opt(b_b),
        w_gb,
        _to_f32_opt(b_gb),
        write_xnorm,
        float(eps),
    )


def trimul_out_gate(
    c_in: Any,
    ln_gamma: Any,
    ln_beta: Any,
    g_out: Any,
    *,
    w_out: Any | None = None,
    b_out: Any | None = None,
    residual: Any | None = None,
    eps: float = 1e-5,
) -> Any:
    """Fused TriMul output center-LayerNorm + projection + sigmoid gating."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.trimul_out_gate(
        c_in,
        _to_f32_opt(ln_gamma),
        _to_f32_opt(ln_beta),
        w_out,
        _to_f32_opt(b_out),
        g_out,
        residual,
        float(eps),
    )


def esmc_attn(
    q: Any,
    k: Any,
    v: Any,
    *,
    q_norm_gamma: Any | None = None,
    k_norm_gamma: Any | None = None,
    q_norm_beta: Any | None = None,
    k_norm_beta: Any | None = None,
    key_mask_u8: Any | None = None,
    seq_id_i32: Any | None = None,
    norm_kind: int = NORM_NONE,
    use_rope: bool = False,
    rope_interleaved: bool = False,
    causal: bool = False,
    write_lse: bool = False,
    scale: float = 0.0,
    rope_base: float = 10000.0,
    eps: float = 1e-5,
) -> tuple[Any, Any]:
    """Flash self-attention with fused RoPE + QK-RMSNorm/LN + key/seq_id mask."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.esmc_attn(
        q,
        k,
        v,
        _to_f32_opt(q_norm_gamma),
        _to_f32_opt(k_norm_gamma),
        _to_f32_opt(q_norm_beta),
        _to_f32_opt(k_norm_beta),
        key_mask_u8,
        seq_id_i32,
        int(norm_kind),
        bool(use_rope),
        bool(rope_interleaved),
        bool(causal),
        bool(write_lse),
        float(scale),
        float(rope_base),
        float(eps),
    )


def mpnn_decode(
    h_V: Any,
    h_E: Any,
    E_idx: Any,
    h_S: Any,
    decided: Any,
    order: Any,
    w1: Any,
    b1: Any,
    w2: Any,
    b2: Any,
    w3: Any,
    b3: Any,
    ln1_g: Any,
    ln1_b: Any,
    w_ff1: Any,
    b_ff1: Any,
    w_ff2: Any,
    b_ff2: Any,
    ln2_g: Any,
    ln2_b: Any,
    w_out: Any,
    b_out: Any,
    *,
    w_s: Any | None = None,
    bias: Any | None = None,
    gumbel: Any | None = None,
    omit_mask: Any | None = None,
    sample_vocab: int = 20,
    step_start: int = 0,
    num_steps: int | None = None,
    act_kind: int = MPNN_ACT_GELU_TANH,
    write_logits: bool = True,
    msg_scale: float = 0.0,
    temp: float = 1.0,
    eps: float = 1e-5,
) -> tuple[Any, Any]:
    """Single-command-buffer autoregressive ProteinMPNN edge-gather + decode loop."""
    ext = _get_ext(require=True, auto_build=True)
    steps = int(h_V.shape[1] - step_start) if num_steps is None else int(num_steps)
    return ext.mpnn_decode(
        h_V,
        h_E,
        E_idx,
        h_S,
        decided,
        order,
        w1,
        _to_f32_opt(b1),
        w2,
        _to_f32_opt(b2),
        w3,
        _to_f32_opt(b3),
        _to_f32_opt(ln1_g),
        _to_f32_opt(ln1_b),
        w_ff1,
        _to_f32_opt(b_ff1),
        w_ff2,
        _to_f32_opt(b_ff2),
        _to_f32_opt(ln2_g),
        _to_f32_opt(ln2_b),
        w_out,
        _to_f32_opt(b_out),
        w_s,
        _to_f32_opt(bias),
        _to_f32_opt(gumbel),
        omit_mask,
        int(sample_vocab),
        int(step_start),
        steps,
        int(act_kind),
        bool(write_logits),
        float(msg_scale),
        float(temp),
        float(eps),
    )


def flash_ipa_fwd(
    q_scalar: Any,
    k_scalar: Any,
    v_scalar: Any,
    v_pts: Any,
    rot: Any,
    trans: Any,
    head_weights: Any,
    *,
    q_pts: Any | None = None,
    k_pts: Any | None = None,
    pair_bias: Any | None = None,
    z: Any | None = None,
    mask: Any | None = None,
    raw_head_weights: bool = False,
    no_pair_term_scale: bool = False,
    write_pts_norm: bool = True,
    write_lse: bool = False,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    norm_eps: float = 1e-8,
    eps: float | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Strict IEEE-FP32 Flash Invariant Point Attention (`pair` & `pair-free`)."""
    eff_eps = float(norm_eps if eps is None else eps)
    ext = _get_ext(require=True, auto_build=True)
    return ext.flash_ipa_fwd(
        q_scalar,
        k_scalar,
        v_scalar,
        q_pts,
        k_pts,
        v_pts,
        rot,
        trans,
        head_weights,
        pair_bias,
        z,
        mask,
        bool(raw_head_weights),
        bool(no_pair_term_scale),
        bool(write_pts_norm),
        bool(write_lse),
        float(logit_scale_scalar),
        float(logit_scale_point),
        float(logit_scale_pair),
        eff_eps,
    )


# OpFlag bit mirrors (kept local so _mps_dispatch never eagerly imports torch/ops.py).
_OP_SKIP_TRIATTN = 1 << 0
_OP_SKIP_TRIMUL = 1 << 1
_OP_TRANS_SWIGLU = 1 << 2
_OP_SINGLE_ADALN = 1 << 4
_OP_SINGLE_PRECOMPUTED_BIAS = 1 << 5
_OP_TRIMUL_IN_SWAP_AB = 1 << 6
_OP_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7

# Native Metal whole-stack engine flag mirrors (matching AFM_METAL_PF_FLAG_*
# in csrc/metal_core/afm_metal_pairformer_v1.h and AFM_METAL_ESMC_STACK_FLAG_*
# in csrc/metal_core/afm_metal_esmc_v1.h).
PF_FLAG_HAS_SINGLE = 1 << 0
PF_FLAG_HAS_PAIR_MASK = 1 << 1
PF_FLAG_HAS_SEQ_MASK = 1 << 2
PF_FLAG_TRANS_IS_RELU = 1 << 3
PF_FLAG_SINGLE_IS_RELU = 1 << 4
PF_FLAG_HAS_TA_BIAS_BHLH = 1 << 5
PF_FLAG_PAIR_LN_HAS_BIAS = 1 << 6
PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7
_PF_WEIGHTS_PER_BLOCK = 64

ESMC_STACK_FLAG_HAS_KEY_MASK = 1 << 0
ESMC_STACK_FLAG_HAS_SEQ_ID = 1 << 1
ESMC_STACK_FLAG_CAUSAL = 1 << 2
ESMC_STACK_FLAG_ROPE_INTERL = 1 << 3
ESMC_STACK_FLAG_FFN_GELU = 1 << 4
ESMC_STACK_FLAG_HAS_FINAL_LN = 1 << 5
ESMC_STACK_FLAG_HAS_S_COMBINE = 1 << 6
_ESMC_WEIGHTS_PER_BLOCK = 17


def _gemm_ref(
    x: Any,
    w: Any,
    bias: Any | None,
    residual: Any | None,
    gate: Any | None,
    ln_gamma: Any | None,
    ln_beta: Any | None,
    gate_silu: bool,
    act_relu: bool,
    act_silu: bool,
    eps: float,
    alpha: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    if ln_beta is not None and ln_gamma is None:
        raise ValueError("ln_beta cannot be provided without ln_gamma")
    if act_relu and act_silu:
        raise ValueError("act_relu and act_silu are mutually exclusive")
    orig_dt = x.dtype
    xf = x.float()
    if ln_gamma is not None:
        xf = F.layer_norm(
            xf,
            (xf.shape[-1],),
            ln_gamma.float(),
            ln_beta.float() if ln_beta is not None else None,
            eps,
        )
    out = F.linear(xf, w.float(), bias.float() if bias is not None else None)
    if act_relu:
        out = F.relu(out)
    elif act_silu:
        out = F.silu(out)
    if gate is not None:
        gf = gate.float().reshape(out.shape)
        out = out * (F.silu(gf) if gate_silu else torch.sigmoid(gf))
    eff_alpha = alpha if alpha != 0.0 else 1.0
    if residual is not None:
        out = out * eff_alpha + residual.float().reshape(out.shape)
    elif eff_alpha != 1.0:
        out = out * eff_alpha
    return out.to(orig_dt)


def gemm(
    x: Any,
    w: Any,
    *,
    bias: Any | None = None,
    residual: Any | None = None,
    gate: Any | None = None,
    ln_gamma: Any | None = None,
    ln_beta: Any | None = None,
    gate_silu: bool = False,
    act_relu: bool = False,
    act_silu: bool = False,
    eps: float = 1e-5,
    alpha: float = 1.0,
) -> Any:
    """Fused wide GEMM (+ optional LN/bias/act/gate/residual) on MPS (Metal 4 / SG)."""
    import torch

    if ln_beta is not None and ln_gamma is None:
        raise ValueError("ln_beta cannot be provided without ln_gamma")
    if act_relu and act_silu:
        raise ValueError("act_relu and act_silu are mutually exclusive")
    for name, t in (("w", w), ("bias", bias), ("residual", residual), ("gate", gate)):
        if t is not None and t.dtype != x.dtype:
            raise ValueError(f"gemm: {name} dtype ({t.dtype}) must match x dtype ({x.dtype})")
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False)
        for t in (x, w, bias, residual, gate, ln_gamma, ln_beta)
    )
    use_native = (
        x.device.type == "mps"
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and _get_ext(require=False, auto_build=True) is not None
        and hasattr(_get_ext(require=False, auto_build=False), "gemm")
    )
    if not use_native:
        return _gemm_ref(
            x, w, bias, residual, gate, ln_gamma, ln_beta,
            gate_silu, act_relu, act_silu, eps, alpha,
        )
    ext = _get_ext(require=True, auto_build=True)
    lg_f = _to_f32_opt(ln_gamma)
    lb_f = _to_f32_opt(ln_beta)
    if not need_grad:
        return ext.gemm(
            x, w, bias, residual, gate, lg_f, lb_f,
            bool(gate_silu), bool(act_relu), bool(act_silu), float(eps), float(alpha),
        )

    class _GemmFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, _x: Any, _w: Any, _b: Any, _res: Any, _g: Any, _lg: Any, _lb: Any) -> Any:
            ctx.save_for_backward(_x, _w, _b, _res, _g, _lg, _lb)
            ctx.cfg = (bool(gate_silu), bool(act_relu), bool(act_silu), float(eps), float(alpha))
            return ext.gemm(
                _x.detach(), _w.detach(),
                _b.detach() if _b is not None else None,
                _res.detach() if _res is not None else None,
                _g.detach() if _g is not None else None,
                _to_f32_opt(_lg), _to_f32_opt(_lb),
                *ctx.cfg,
            )

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            saved = list(ctx.saved_tensors)
            gs, ar, asl, e, al = ctx.cfg
            with torch.enable_grad():
                det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in saved]
                ref = _gemm_ref(det[0], det[1], det[2], det[3], det[4], det[5], det[6], gs, ar, asl, e, al)
                req = [t for t in det if t is not None and t.requires_grad]
                grads = torch.autograd.grad(ref, req, grad_out, allow_unused=True) if req else ()
            out_g: list[Any] = []
            gi = 0
            for t in det:
                if t is not None and t.requires_grad:
                    out_g.append(grads[gi])
                    gi += 1
                else:
                    out_g.append(None)
            return tuple(out_g)

    return _GemmFn.apply(x, w, bias, residual, gate, ln_gamma, ln_beta)


def _pair_relu_ref(
    x: Any,
    ln_gamma: Any | None,
    ln_beta: Any | None,
    w1: Any,
    b1: Any | None,
    w2: Any,
    b2: Any | None,
    residual: Any | None,
    eps: float,
) -> Any:
    import torch.nn.functional as F

    if ln_beta is not None and ln_gamma is None:
        raise ValueError("ln_beta cannot be provided without ln_gamma")
    orig_dt = x.dtype
    xf = x.float()
    if ln_gamma is not None:
        xf = F.layer_norm(
            xf,
            (xf.shape[-1],),
            ln_gamma.float(),
            ln_beta.float() if ln_beta is not None else None,
            eps,
        )
    h = F.relu(F.linear(xf, w1.float(), b1.float() if b1 is not None else None))
    out = F.linear(h, w2.float(), b2.float() if b2 is not None else None)
    if residual is not None:
        out = out + residual.float().reshape(out.shape)
    return out.to(orig_dt)


def pair_relu(
    x: Any,
    w1: Any,
    w2: Any,
    *,
    ln_gamma: Any | None = None,
    ln_beta: Any | None = None,
    b1: Any | None = None,
    b2: Any | None = None,
    residual: Any | None = None,
    eps: float = 1e-5,
) -> Any:
    """Fused LayerNorm + ReLU transition MLP on MPS (Metal 4 / SG)."""
    import torch

    if ln_beta is not None and ln_gamma is None:
        raise ValueError("ln_beta cannot be provided without ln_gamma")
    for name, t in (("w1", w1), ("w2", w2), ("b1", b1), ("b2", b2), ("residual", residual)):
        if t is not None and t.dtype != x.dtype:
            raise ValueError(f"pair_relu: {name} dtype ({t.dtype}) must match x dtype ({x.dtype})")
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False)
        for t in (x, ln_gamma, ln_beta, w1, b1, w2, b2, residual)
    )
    use_native = (
        x.device.type == "mps"
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and _get_ext(require=False, auto_build=True) is not None
        and hasattr(_get_ext(require=False, auto_build=False), "pair_relu")
    )
    if not use_native:
        return _pair_relu_ref(x, ln_gamma, ln_beta, w1, b1, w2, b2, residual, eps)
    ext = _get_ext(require=True, auto_build=True)
    lg_f = _to_f32_opt(ln_gamma)
    lb_f = _to_f32_opt(ln_beta)
    if not need_grad:
        return ext.pair_relu(x, lg_f, lb_f, w1, b1, w2, b2, residual, float(eps))

    class _PairReluFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, _x: Any, _lg: Any, _lb: Any, _w1: Any, _b1: Any, _w2: Any, _b2: Any, _res: Any) -> Any:
            ctx.save_for_backward(_x, _lg, _lb, _w1, _b1, _w2, _b2, _res)
            ctx.eps = float(eps)
            return ext.pair_relu(
                _x.detach(), _to_f32_opt(_lg), _to_f32_opt(_lb),
                _w1.detach(), _b1.detach() if _b1 is not None else None,
                _w2.detach(), _b2.detach() if _b2 is not None else None,
                _res.detach() if _res is not None else None,
                ctx.eps,
            )

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            saved = list(ctx.saved_tensors)
            with torch.enable_grad():
                det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in saved]
                ref = _pair_relu_ref(det[0], det[1], det[2], det[3], det[4], det[5], det[6], det[7], ctx.eps)
                req = [t for t in det if t is not None and t.requires_grad]
                grads = torch.autograd.grad(ref, req, grad_out, allow_unused=True) if req else ()
            out_g: list[Any] = []
            gi = 0
            for t in det:
                if t is not None and t.requires_grad:
                    out_g.append(grads[gi])
                    gi += 1
                else:
                    out_g.append(None)
            return tuple(out_g)

    return _PairReluFn.apply(x, ln_gamma, ln_beta, w1, b1, w2, b2, residual)


def _single_apb_ref(
    q: Any,
    k: Any,
    v: Any,
    pair_bias: Any | None,
    seq_mask: Any | None,
    gate: Any | None,
    bias_bhlh: bool,
    write_lse: bool,
    scale: float,
) -> tuple[Any, Any]:
    import math
    import torch

    orig_dt = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    # [B, L, H, D] -> [B, H, L, D]
    qt = qf.permute(0, 2, 1, 3)
    kt = kf.permute(0, 2, 1, 3)
    vt = vf.permute(0, 2, 1, 3)
    mf = seq_mask.float() if seq_mask is not None else None
    if mf is not None:
        valid_k = (mf > 0.0).unsqueeze(1).unsqueeze(-1)
        kt = torch.where(valid_k, kt, torch.zeros_like(kt))
        vt = torch.where(valid_k, vt, torch.zeros_like(vt))
    eff_scale = scale if scale != 0.0 else (1.0 / math.sqrt(q.shape[-1]))
    scores = torch.matmul(qt, kt.transpose(-1, -2)) * eff_scale
    if pair_bias is not None:
        bf = pair_bias.float()
        if not bias_bhlh:
            bf = bf.permute(0, 3, 1, 2)
        scores = scores + bf
    if mf is not None:
        scores = scores.masked_fill((mf <= 0.0).unsqueeze(1).unsqueeze(2), float("-inf"))
    masked_k = torch.isinf(scores) & (scores < 0)
    row_all_masked = masked_k.all(dim=-1)
    safe_scores = torch.where(row_all_masked.unsqueeze(-1), torch.zeros_like(scores), scores)
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(masked_k | row_all_masked.unsqueeze(-1), torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vt).permute(0, 2, 1, 3)
    row_all_masked_out = row_all_masked.permute(0, 2, 1)
    if gate is not None:
        gf = gate.float()
        safe_gate = torch.where(row_all_masked_out.unsqueeze(-1), torch.zeros_like(gf), gf)
        out = out * torch.sigmoid(safe_gate)
    if write_lse:
        lse = torch.logsumexp(safe_scores, dim=-1)
        lse = torch.where(row_all_masked, torch.full_like(lse, float("-inf")), lse)
        lse_out = lse.permute(0, 2, 1).contiguous()
    else:
        lse_out = torch.empty((0,), device=q.device, dtype=torch.float32)
    return out.to(orig_dt), lse_out


def _triattn_ref(
    q: Any,
    k: Any,
    v: Any,
    pair_bias: Any | None,
    mask: Any | None,
    gate: Any | None,
    is_ending: bool,
    bias_bhlh: bool,
    bias_transpose: bool,
    scale: float,
) -> Any:
    """Backward-compatible FP32 reference returning output tensor only."""
    out, _lse = _triattn_ref_with_lse(
        q, k, v, pair_bias, mask, gate, is_ending, bias_bhlh, bias_transpose, scale, write_lse=False
    )
    return out


def single_apb_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    pair_bias: Any | None = None,
    seq_mask: Any | None = None,
    gate: Any | None = None,
    bias_bhlh: bool = False,
    write_lse: bool = False,
    scale: float = 0.0,
) -> tuple[Any, Any]:
    """Flash single-track AttentionPairBias on MPS (Metal 4 / SG)."""
    import torch

    _b, _l, H, D = q.shape
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False) for t in (q, k, v, pair_bias, gate)
    )
    use_native = (
        q.device.type == "mps"
        and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and 1 <= H <= 32
        and 1 <= D <= 128
        and _get_ext(require=False, auto_build=True) is not None
        and hasattr(_get_ext(require=False, auto_build=False), "single_apb_fwd")
    )
    if not use_native:
        return _single_apb_ref(q, k, v, pair_bias, seq_mask, gate, bias_bhlh, write_lse, scale)
    ext = _get_ext(require=True, auto_build=True)
    sm_f = _to_f32_opt(seq_mask)
    if not need_grad:
        return ext.single_apb_fwd(q, k, v, pair_bias, sm_f, gate, bool(bias_bhlh), bool(write_lse), float(scale))

    if hasattr(ext, "single_apb_bwd"):
        return _mps_autograd.make_single_apb_fn(ext, _single_apb_ref).apply(
            q, k, v, pair_bias, seq_mask, gate,
            bool(bias_bhlh), bool(write_lse), float(scale),
        )

    class _SingleApbFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, _q: Any, _k: Any, _v: Any, _pb: Any, _sm: Any, _g: Any) -> tuple[Any, Any]:
            ctx.save_for_backward(_q, _k, _v, _pb, _sm, _g)
            ctx.cfg = (bool(bias_bhlh), float(scale), bool(write_lse))
            out, lse = ext.single_apb_fwd(
                _q.detach(), _k.detach(), _v.detach(),
                _pb.detach() if _pb is not None else None,
                _to_f32_opt(_sm),
                _g.detach() if _g is not None else None,
                bool(bias_bhlh), bool(write_lse), float(scale),
            )
            if not write_lse:
                ctx.mark_non_differentiable(lse)
            return out, lse

        @staticmethod
        def backward(ctx: Any, grad_out: Any, grad_lse: Any) -> tuple[Any, ...]:
            saved = list(ctx.saved_tensors)
            bhlh, sc, wl = ctx.cfg
            with torch.enable_grad():
                det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in saved]
                ref_out, ref_lse = _single_apb_ref(det[0], det[1], det[2], det[3], det[4], det[5], bhlh, wl, sc)
                req = [t for t in det if t is not None and t.requires_grad]
                if not req:
                    return (None,) * len(det)
                outputs: list[Any] = []
                grad_outputs: list[Any] = []
                if grad_out is not None and ref_out.requires_grad:
                    outputs.append(ref_out)
                    grad_outputs.append(grad_out)
                if wl and grad_lse is not None and ref_lse.requires_grad:
                    outputs.append(ref_lse)
                    grad_outputs.append(grad_lse)
                grads = (
                    torch.autograd.grad(outputs, req, grad_outputs, allow_unused=True)
                    if outputs
                    else (None,) * len(req)
                )
            out_g: list[Any] = []
            gi = 0
            for t in det:
                if t is not None and t.requires_grad:
                    out_g.append(grads[gi])
                    gi += 1
                else:
                    out_g.append(None)
            return tuple(out_g)

    return _SingleApbFn.apply(q, k, v, pair_bias, seq_mask, gate)


def _trimul_full_ref(
    z: Any,
    mask: Any | None,
    ln_in_g: Any | None,
    ln_in_b: Any | None,
    w_a: Any,
    w_ga: Any,
    w_b: Any,
    w_gb: Any,
    ln_out_g: Any | None,
    ln_out_b: Any | None,
    w_out: Any,
    w_g: Any,
    residual: Any | None,
    is_incoming: bool,
    eps_in: float,
    eps_out: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    if ln_in_b is not None and ln_in_g is None:
        raise ValueError("ln_in_b cannot be provided without ln_in_g")
    if ln_out_b is not None and ln_out_g is None:
        raise ValueError("ln_out_b cannot be provided without ln_out_g")
    orig_dt = z.dtype
    zf = z.float()
    if mask is not None:
        mf = (mask.float() != 0.0).unsqueeze(-1)
        zf = torch.where(mf, zf, torch.zeros_like(zf))
    if ln_in_g is not None:
        xn = F.layer_norm(
            zf,
            (zf.shape[-1],),
            ln_in_g.float(),
            ln_in_b.float() if ln_in_b is not None else None,
            eps_in,
        )
    else:
        xn = zf
    a = F.linear(xn, w_a.float()) * torch.sigmoid(F.linear(xn, w_ga.float()))
    b = F.linear(xn, w_b.float()) * torch.sigmoid(F.linear(xn, w_gb.float()))
    if mask is not None:
        m_val = mask.float().unsqueeze(-1)
        m_zero = m_val == 0.0
        a = torch.where(m_zero, torch.zeros_like(a), a) * m_val
        b = torch.where(m_zero, torch.zeros_like(b), b) * m_val
    if is_incoming:
        y = torch.einsum("bkic,bkjc->bijc", a, b)
    else:
        y = torch.einsum("bikc,bjkc->bijc", a, b)
    if ln_out_g is not None:
        y = F.layer_norm(
            y,
            (y.shape[-1],),
            ln_out_g.float(),
            ln_out_b.float() if ln_out_b is not None else None,
            eps_out,
        )
    out = F.linear(y, w_out.float()) * torch.sigmoid(F.linear(xn, w_g.float()))
    if residual is not None:
        out = out + residual.float()
    return out.to(orig_dt)


def trimul_full(
    z: Any,
    w_a: Any,
    w_ga: Any,
    w_b: Any,
    w_gb: Any,
    w_out: Any,
    w_g: Any,
    *,
    mask: Any | None = None,
    ln_in_g: Any | None = None,
    ln_in_b: Any | None = None,
    ln_out_g: Any | None = None,
    ln_out_b: Any | None = None,
    residual: Any | None = None,
    is_incoming: bool = False,
    c_chunk: int = 0,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
) -> Any:
    """Full 3-stage quarter-blocked TriMul on MPS (zero einsum, zero host sync)."""
    import torch

    if ln_in_b is not None and ln_in_g is None:
        raise ValueError("ln_in_b cannot be provided without ln_in_g")
    if ln_out_b is not None and ln_out_g is None:
        raise ValueError("ln_out_b cannot be provided without ln_out_g")
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False)
        for t in (z, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb, ln_out_g, ln_out_b, w_out, w_g, residual)
    )
    use_native = (
        z.device.type == "mps"
        and z.ndim == 4
        and z.shape[1] == z.shape[2]
        and z.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and _get_ext(require=False, auto_build=True) is not None
        and hasattr(_get_ext(require=False, auto_build=False), "trimul_full")
    )
    if not use_native:
        return _trimul_full_ref(
            z, mask, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb,
            ln_out_g, ln_out_b, w_out, w_g, residual, is_incoming, eps_in, eps_out,
        )
    ext = _get_ext(require=True, auto_build=True)
    mf = _to_f32_opt(mask)
    lig_f = _to_f32_opt(ln_in_g)
    lib_f = _to_f32_opt(ln_in_b)
    log_f = _to_f32_opt(ln_out_g)
    lob_f = _to_f32_opt(ln_out_b)
    if not need_grad:
        return ext.trimul_full(
            z, mf, lig_f, lib_f, w_a, w_ga, w_b, w_gb, log_f, lob_f,
            w_out, w_g, residual, bool(is_incoming), int(c_chunk), float(eps_in), float(eps_out),
        )

    if hasattr(ext, "trimul_bwd"):
        return _mps_autograd.make_trimul_full_fn(ext).apply(
            z, mask, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb,
            ln_out_g, ln_out_b, w_out, w_g, residual,
            bool(is_incoming), int(c_chunk), float(eps_in), float(eps_out),
        )

    class _TriMulFullFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any, _z: Any, _m: Any, _lig: Any, _lib: Any,
            _wa: Any, _wga: Any, _wb: Any, _wgb: Any,
            _log: Any, _lob: Any, _wo: Any, _wg: Any, _res: Any,
        ) -> Any:
            ctx.save_for_backward(_z, _m, _lig, _lib, _wa, _wga, _wb, _wgb, _log, _lob, _wo, _wg, _res)
            ctx.cfg = (bool(is_incoming), int(c_chunk), float(eps_in), float(eps_out))
            return ext.trimul_full(
                _z.detach(), _to_f32_opt(_m), _to_f32_opt(_lig), _to_f32_opt(_lib),
                _wa.detach(), _wga.detach(), _wb.detach(), _wgb.detach(),
                _to_f32_opt(_log), _to_f32_opt(_lob),
                _wo.detach(), _wg.detach(),
                _res.detach() if _res is not None else None,
                *ctx.cfg,
            )

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            saved = list(ctx.saved_tensors)
            inc, _cc, ei, eo = ctx.cfg
            with torch.enable_grad():
                det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in saved]
                ref = _trimul_full_ref(
                    det[0], det[1], det[2], det[3], det[4], det[5], det[6], det[7],
                    det[8], det[9], det[10], det[11], det[12], inc, ei, eo,
                )
                req = [t for t in det if t is not None and t.requires_grad]
                grads = torch.autograd.grad(ref, req, grad_out, allow_unused=True) if req else ()
            out_g: list[Any] = []
            gi = 0
            for t in det:
                if t is not None and t.requires_grad:
                    out_g.append(grads[gi])
                    gi += 1
                else:
                    out_g.append(None)
            return tuple(out_g)

    return _TriMulFullFn.apply(
        z, mask, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb,
        ln_out_g, ln_out_b, w_out, w_g, residual,
    )


def _mps_ln_params(
    weights: dict[str, Any],
    prefix: str,
    width: int,
    device: Any,
    has_offset: bool,
    *,
    owner: Any | None = None,
    cache: MpsWeightCache | None = None,
) -> tuple[Any, Any]:
    if cache is not None and owner is not None:
        return cache.get_ln_params(owner, weights, prefix, width, device, has_offset)
    import torch

    w = weights.get(f"{prefix}.w")
    b = weights.get(f"{prefix}.b") if has_offset else None
    gamma = (
        w.to(device=device, dtype=torch.float32)
        if isinstance(w, torch.Tensor)
        else torch.ones((width,), device=device, dtype=torch.float32)
    )
    beta = (
        b.to(device=device, dtype=torch.float32)
        if isinstance(b, torch.Tensor)
        else torch.zeros((width,), device=device, dtype=torch.float32)
    )
    return gamma, beta


def _mps_opt_bias_f32(
    t: Any | None,
    device: Any,
    *,
    owner: Any | None = None,
    name: str | None = None,
    cache: MpsWeightCache | None = None,
) -> Any | None:
    import torch

    if not isinstance(t, torch.Tensor):
        return None
    if cache is not None and owner is not None and name is not None:
        return cache.get_or_cast(owner, name, t, device, torch.float32)
    return t.to(device=device, dtype=torch.float32)


def _mps_cast_w(
    t: Any | None,
    device: Any,
    dtype: Any,
    *,
    owner: Any | None = None,
    name: str | None = None,
    cache: MpsWeightCache | None = None,
) -> Any | None:
    import torch

    if not isinstance(t, torch.Tensor):
        return None
    if cache is not None and owner is not None and name is not None:
        return cache.get_or_cast(owner, name, t, device, dtype)
    if t.device == device and t.dtype == dtype:
        return t
    return t.to(device=device, dtype=dtype)


def _mps_norm_f32(x: Any, gamma: Any | None, beta: Any | None, eps: float, has_offset: bool) -> Any:
    import torch.nn.functional as F

    xf = x.float()
    gf = gamma.float() if gamma is not None else None
    bf = beta.float() if (has_offset and beta is not None) else None
    return F.layer_norm(xf, (xf.shape[-1],), gf, bf, eps)


def _mps_linear_f32(x: Any, w: Any, b: Any | None = None) -> Any:
    import torch.nn.functional as F

    return F.linear(x.float(), w.float(), b.float() if b is not None else None)


def _mps_trimul_block(
    z_cur: Any,
    pair_mask_3d: Any | None,
    pair_mask_flat: Any | None,
    weights: dict[str, Any],
    prefix: str,
    *,
    outgoing: bool,
    swap_ab_in: bool,
    eps: float,
    has_offset: bool,
    owner: Any | None = None,
    cache: MpsWeightCache | None = None,
) -> Any:
    """Run one TriangleMultiplication sublayer + residual using fused native trimul_full."""
    import torch
    import torch.nn.functional as F

    dev = z_cur.device
    dt = z_cur.dtype
    c_z = int(z_cur.shape[-1])
    w_pa = _mps_cast_w(weights[f"{prefix}.pa.w"], dev, dt, owner=owner, name=f"{prefix}.pa.w", cache=cache)
    w_ga = _mps_cast_w(weights[f"{prefix}.ga.w"], dev, dt, owner=owner, name=f"{prefix}.ga.w", cache=cache)
    w_pb = _mps_cast_w(weights[f"{prefix}.pb.w"], dev, dt, owner=owner, name=f"{prefix}.pb.w", cache=cache)
    w_gb = _mps_cast_w(weights[f"{prefix}.gb.w"], dev, dt, owner=owner, name=f"{prefix}.gb.w", cache=cache)
    w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt, owner=owner, name=f"{prefix}.o.w", cache=cache)
    w_go = _mps_cast_w(weights[f"{prefix}.go.w"], dev, dt, owner=owner, name=f"{prefix}.go.w", cache=cache)
    c_mid = int(w_pa.shape[0])

    ln_in_g, ln_in_b = _mps_ln_params(
        weights, f"{prefix}.ln_in", c_z, dev, has_offset, owner=owner, cache=cache
    )
    ln_out_g, ln_out_b = _mps_ln_params(
        weights, f"{prefix}.ln_out", c_mid, dev, has_offset, owner=owner, cache=cache
    )

    bias_names = (f"{prefix}.pa.b", f"{prefix}.ga.b", f"{prefix}.pb.b", f"{prefix}.gb.b")
    raw_biases = tuple(weights.get(bn) for bn in bias_names)
    has_in_biases = any(isinstance(b, torch.Tensor) for b in raw_biases)
    if has_in_biases:
        b_pa, b_ga, b_pb, b_gb = (
            _mps_opt_bias_f32(b, dev, owner=owner, name=bn, cache=cache)
            if isinstance(b, torch.Tensor)
            else (
                cache.get_zero_bias(owner, bn, c_mid, dev, torch.float32)
                if cache is not None and owner is not None
                else torch.zeros((c_mid,), device=dev, dtype=torch.float32)
            )
            for bn, b in zip(bias_names, raw_biases)
        )
    else:
        b_pa = b_ga = b_pb = b_gb = None

    b_o = _mps_opt_bias_f32(weights.get(f"{prefix}.o.b"), dev, owner=owner, name=f"{prefix}.o.b", cache=cache)
    b_go = _mps_opt_bias_f32(weights.get(f"{prefix}.go.b"), dev, owner=owner, name=f"{prefix}.go.b", cache=cache)

    ext = _get_ext(require=False, auto_build=False)
    if (
        not has_in_biases
        and b_o is None
        and b_go is None
        and not swap_ab_in
        and ext is not None
        and hasattr(ext, "trimul_full")
    ):
        return trimul_full(
            z_cur,
            w_pa,
            w_ga,
            w_pb,
            w_gb,
            w_o,
            w_go,
            mask=pair_mask_3d,
            ln_in_g=ln_in_g,
            ln_in_b=ln_in_b if has_offset else None,
            ln_out_g=ln_out_g,
            ln_out_b=ln_out_b if has_offset else None,
            residual=z_cur,
            is_incoming=not outgoing,
            eps_in=eps,
            eps_out=eps,
        )

    a, b, xnorm = trimul_in_gate(
        z=z_cur,
        ln_gamma=ln_in_g,
        ln_beta=ln_in_b,
        w_a=w_pa,
        b_a=b_pa,
        w_ga=w_ga,
        b_ga=b_ga,
        w_b=w_pb,
        b_b=b_pb,
        w_gb=w_gb,
        b_gb=b_gb,
        mask=pair_mask_flat,
        write_xnorm=True,
        eps=eps,
    )
    if outgoing:
        tri = torch.einsum("bikc,bjkc->bijc", a, b)
    elif swap_ab_in:
        tri = torch.einsum("bkjc,bkic->bijc", a, b)
    else:
        tri = torch.einsum("bkic,bkjc->bijc", a, b)
    b_go_dt = _mps_cast_w(weights.get(f"{prefix}.go.b"), dev, dt, owner=owner, name=f"{prefix}.go.b", cache=cache)
    g_out = F.linear(xnorm, w_go, b_go_dt)
    return trimul_out_gate(
        tri,
        ln_out_g,
        ln_out_b,
        g_out,
        w_out=w_o,
        b_out=b_o,
        residual=z_cur,
        eps=eps,
    )


def _mps_triattn_block(
    z_cur: Any,
    pair_mask_3d: Any | None,
    weights: dict[str, Any],
    prefix: str,
    *,
    ending: bool,
    end_bias_no_transpose: bool,
    h_tri: int,
    d_tri: int,
    eps: float,
    has_offset: bool,
    owner: Any | None = None,
    cache: MpsWeightCache | None = None,
) -> Any:
    """Run one TriangleAttention sublayer + residual on MPS using native Metal triattn_fwd."""
    import torch.nn.functional as F

    dev = z_cur.device
    dt = z_cur.dtype
    bsz, seq_len, _l2, c_z = z_cur.shape
    ln_g, ln_b = _mps_ln_params(
        weights, f"{prefix}.ln", c_z, dev, has_offset, owner=owner, cache=cache
    )
    # Match torch/ops.py:_triattn_ref: native triattn_fwd(is_ending=True) internally
    # transposes (i, j) on q/k/v/gate/mask and transposes out back. For pair_bias,
    # bias_transpose=True maps untransposed ln(z) onto the transposed ending frame.
    zf = _mps_norm_f32(z_cur, ln_g, ln_b, eps, has_offset).to(dt)

    def _proj(name: str) -> Any:
        wk = f"{prefix}.{name}.w"
        bk = f"{prefix}.{name}.b"
        w = _mps_cast_w(weights[wk], dev, dt, owner=owner, name=wk, cache=cache)
        b = _mps_cast_w(weights.get(bk), dev, dt, owner=owner, name=bk, cache=cache)
        return F.linear(zf, w, b)

    q = _proj("q").reshape(bsz, seq_len, seq_len, h_tri, d_tri)
    k_t = _proj("k").reshape(bsz, seq_len, seq_len, h_tri, d_tri)
    v = _proj("v").reshape(bsz, seq_len, seq_len, h_tri, d_tri)
    gate = _proj("g").reshape(bsz, seq_len, seq_len, h_tri, d_tri)
    pair_bias = _proj("b")
    out, _lse = triattn_fwd(
        q,
        k_t,
        v,
        pair_bias=pair_bias,
        mask=pair_mask_3d,
        gate=gate,
        is_ending=ending,
        bias_bhlh=False,
        bias_transpose=bool(ending and not end_bias_no_transpose),
    )
    w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt, owner=owner, name=f"{prefix}.o.w", cache=cache)
    b_o = _mps_cast_w(weights.get(f"{prefix}.o.b"), dev, dt, owner=owner, name=f"{prefix}.o.b", cache=cache)
    return z_cur + F.linear(out.reshape(bsz, seq_len, seq_len, h_tri * d_tri), w_o, b_o)


def _mps_transition_block(
    x_cur: Any,
    weights: dict[str, Any],
    prefix: str,
    *,
    swiglu: bool,
    eps: float,
    has_offset: bool,
    owner: Any | None = None,
    cache: MpsWeightCache | None = None,
) -> Any:
    """Run one Transition sublayer + residual on MPS (native pair_swiglu / pair_relu)."""
    import torch.nn.functional as F

    dev = x_cur.device
    dt = x_cur.dtype
    c_in = int(x_cur.shape[-1])
    ln_g, ln_b = _mps_ln_params(
        weights, f"{prefix}.ln", c_in, dev, has_offset, owner=owner, cache=cache
    )
    if swiglu:
        b_a = weights.get(f"{prefix}.a.b")
        b_b = weights.get(f"{prefix}.b.b")
        if b_a is None and b_b is None and c_in <= 4096:
            w_a = _mps_cast_w(weights[f"{prefix}.a.w"], dev, dt, owner=owner, name=f"{prefix}.a.w", cache=cache)
            w_b = _mps_cast_w(weights[f"{prefix}.b.w"], dev, dt, owner=owner, name=f"{prefix}.b.w", cache=cache)
            w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt, owner=owner, name=f"{prefix}.o.w", cache=cache)
            b_o = _mps_opt_bias_f32(weights.get(f"{prefix}.o.b"), dev, owner=owner, name=f"{prefix}.o.b", cache=cache)
            return pair_swiglu(
                x_cur,
                w_a,
                w_b,
                w_o,
                ln_gamma=ln_g,
                ln_beta=ln_b if has_offset else None,
                b_down=b_o,
                residual=x_cur,
                eps=eps,
            )
        xf = _mps_norm_f32(x_cur, ln_g, ln_b, eps, has_offset)
        w_a = _mps_cast_w(weights[f"{prefix}.a.w"], dev, dt, owner=owner, name=f"{prefix}.a.w", cache=cache)
        w_b = _mps_cast_w(weights[f"{prefix}.b.w"], dev, dt, owner=owner, name=f"{prefix}.b.w", cache=cache)
        w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt, owner=owner, name=f"{prefix}.o.w", cache=cache)
        b_a_c = _mps_cast_w(b_a, dev, dt, owner=owner, name=f"{prefix}.a.b", cache=cache)
        b_b_c = _mps_cast_w(b_b, dev, dt, owner=owner, name=f"{prefix}.b.b", cache=cache)
        b_o_c = _mps_cast_w(weights.get(f"{prefix}.o.b"), dev, dt, owner=owner, name=f"{prefix}.o.b", cache=cache)
        a = _mps_linear_f32(xf, w_a, b_a_c)
        b = _mps_linear_f32(xf, w_b, b_b_c)
        out = _mps_linear_f32(F.silu(a) * b, w_o, b_o_c)
        return (x_cur.float() + out).to(dt)

    w1 = _mps_cast_w(weights[f"{prefix}.w1.w"], dev, dt, owner=owner, name=f"{prefix}.w1.w", cache=cache)
    w2 = _mps_cast_w(weights[f"{prefix}.w2.w"], dev, dt, owner=owner, name=f"{prefix}.w2.w", cache=cache)
    b1 = _mps_cast_w(weights.get(f"{prefix}.w1.b"), dev, dt, owner=owner, name=f"{prefix}.w1.b", cache=cache)
    b2 = _mps_cast_w(weights.get(f"{prefix}.w2.b"), dev, dt, owner=owner, name=f"{prefix}.w2.b", cache=cache)
    ext = _get_ext(require=False, auto_build=False)
    if ext is not None and hasattr(ext, "pair_relu"):
        return pair_relu(
            x_cur,
            w1,
            w2,
            ln_gamma=ln_g,
            ln_beta=ln_b if has_offset else None,
            b1=b1,
            b2=b2,
            residual=x_cur,
            eps=eps,
        )
    xf = _mps_norm_f32(x_cur, ln_g, ln_b, eps, has_offset)
    h = F.relu(_mps_linear_f32(xf, w1, b1))
    out = _mps_linear_f32(h, w2, b2)
    return (x_cur.float() + out).to(dt)


def _mps_apb_block(
    s_cur: Any,
    z_cur: Any,
    seq_mask_2d: Any | None,
    weights: dict[str, Any],
    prefix: str,
    *,
    h_s: int,
    d_s: int,
    eps: float,
    has_offset: bool,
    attn_mask_bias: float,
    precomputed_bias: bool,
    extra_single_attn_bias: Any | None = None,
    owner: Any | None = None,
    cache: MpsWeightCache | None = None,
) -> Any:
    """Single-track AttentionPairBias + residual on MPS using native single_apb_fwd."""
    import math
    import torch
    import torch.nn.functional as F

    dev = s_cur.device
    dt = s_cur.dtype
    bsz, seq_len, c_s = s_cur.shape
    c_z = int(z_cur.shape[-1])
    ln_s_g, ln_s_b = _mps_ln_params(
        weights, f"{prefix}.ln_s", c_s, dev, has_offset, owner=owner, cache=cache
    )
    w_q = _mps_cast_w(weights[f"{prefix}.q.w"], dev, dt, owner=owner, name=f"{prefix}.q.w", cache=cache)
    b_q = _mps_cast_w(weights.get(f"{prefix}.q.b"), dev, dt, owner=owner, name=f"{prefix}.q.b", cache=cache)
    w_k = _mps_cast_w(weights[f"{prefix}.k.w"], dev, dt, owner=owner, name=f"{prefix}.k.w", cache=cache)
    b_k = _mps_cast_w(weights.get(f"{prefix}.k.b"), dev, dt, owner=owner, name=f"{prefix}.k.b", cache=cache)
    w_v = _mps_cast_w(weights[f"{prefix}.v.w"], dev, dt, owner=owner, name=f"{prefix}.v.w", cache=cache)
    b_v = _mps_cast_w(weights.get(f"{prefix}.v.b"), dev, dt, owner=owner, name=f"{prefix}.v.b", cache=cache)
    w_g = _mps_cast_w(weights[f"{prefix}.g.w"], dev, dt, owner=owner, name=f"{prefix}.g.w", cache=cache)
    b_g = _mps_cast_w(weights.get(f"{prefix}.g.b"), dev, dt, owner=owner, name=f"{prefix}.g.b", cache=cache)
    w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt, owner=owner, name=f"{prefix}.o.w", cache=cache)
    b_o = _mps_cast_w(weights.get(f"{prefix}.o.b"), dev, dt, owner=owner, name=f"{prefix}.o.b", cache=cache)

    ext = _get_ext(require=False, auto_build=False)
    use_native_sapb = (
        extra_single_attn_bias is None
        and 1 <= h_s <= 32
        and 1 <= d_s <= 128
        and s_cur.device.type == "mps"
        and ext is not None
        and hasattr(ext, "single_apb_fwd")
    )
    if use_native_sapb:
        sf = _mps_norm_f32(s_cur, ln_s_g, ln_s_b, eps, has_offset).to(dt)
        q = F.linear(sf, w_q, b_q).reshape(bsz, seq_len, h_s, d_s)
        k_t = F.linear(sf, w_k, b_k).reshape(bsz, seq_len, h_s, d_s)
        v = F.linear(sf, w_v, b_v).reshape(bsz, seq_len, h_s, d_s)
        g_raw = F.linear(sf, w_g, b_g).reshape(bsz, seq_len, h_s, d_s)
        if precomputed_bias:
            bias_b = z_cur if z_cur.dtype == dt else z_cur.to(dt)
            bias_bhlh = not (
                bias_b.ndim >= 3
                and bias_b.shape[-1] == h_s
                and bias_b.shape[-2] == seq_len
                and bias_b.shape[-3] == seq_len
                and bias_b.shape[-3] != h_s
            )
        else:
            ln_z_g, ln_z_b = _mps_ln_params(
                weights, f"{prefix}.ln_z", c_z, dev, has_offset, owner=owner, cache=cache
            )
            w_z = _mps_cast_w(weights[f"{prefix}.z.w"], dev, dt, owner=owner, name=f"{prefix}.z.w", cache=cache)
            b_z = _mps_cast_w(weights.get(f"{prefix}.z.b"), dev, dt, owner=owner, name=f"{prefix}.z.b", cache=cache)
            zf = _mps_norm_f32(z_cur, ln_z_g, ln_z_b, eps, has_offset).to(dt)
            bias_b = F.linear(zf, w_z, b_z)
            bias_bhlh = False
        attn_out, _lse = single_apb_fwd(
            q,
            k_t,
            v,
            pair_bias=bias_b,
            seq_mask=seq_mask_2d,
            gate=g_raw,
            bias_bhlh=bias_bhlh,
        )
        proj_out = F.linear(attn_out.reshape(bsz, seq_len, h_s * d_s), w_o, b_o)
        return s_cur + proj_out

    sf = _mps_norm_f32(s_cur, ln_s_g, ln_s_b, eps, has_offset)
    q = _mps_linear_f32(sf, w_q, b_q).reshape(bsz, seq_len, h_s, d_s)
    k_t = _mps_linear_f32(sf, w_k, b_k).reshape(bsz, seq_len, h_s, d_s)
    v = _mps_linear_f32(sf, w_v, b_v).reshape(bsz, seq_len, h_s, d_s)
    g = torch.sigmoid(_mps_linear_f32(sf, w_g, b_g)).reshape(bsz, seq_len, h_s, d_s)
    if precomputed_bias:
        bias = z_cur.float()
        if (
            bias.ndim >= 3
            and bias.shape[-1] == h_s
            and bias.shape[-2] == seq_len
            and bias.shape[-3] == seq_len
            and bias.shape[-3] != h_s
        ):
            bias = bias.movedim(-1, -3)
    else:
        ln_z_g, ln_z_b = _mps_ln_params(
            weights, f"{prefix}.ln_z", c_z, dev, has_offset, owner=owner, cache=cache
        )
        w_z = _mps_cast_w(weights[f"{prefix}.z.w"], dev, dt, owner=owner, name=f"{prefix}.z.w", cache=cache)
        b_z = _mps_cast_w(weights.get(f"{prefix}.z.b"), dev, dt, owner=owner, name=f"{prefix}.z.b", cache=cache)
        zf = _mps_norm_f32(z_cur, ln_z_g, ln_z_b, eps, has_offset)
        bias = _mps_linear_f32(zf, w_z, b_z).movedim(-1, -3)
    logits = torch.einsum("bihd,bjhd->bhij", q, k_t) * (1.0 / math.sqrt(float(d_s))) + bias
    if extra_single_attn_bias is not None and extra_single_attn_bias.numel() > 0:
        ex_b = extra_single_attn_bias.to(device=dev, dtype=torch.float32)
        if ex_b.ndim == 2:
            ex_b = ex_b.view(1, 1, seq_len, seq_len)
        elif ex_b.ndim == 3 and int(ex_b.shape[0]) == 1:
            ex_b = ex_b.unsqueeze(1)
        elif ex_b.ndim == 3:
            ex_b = ex_b.unsqueeze(0)
        logits = logits + ex_b
    if seq_mask_2d is not None:
        mask_bias = (1.0 - seq_mask_2d.float().unsqueeze(-2).unsqueeze(-2)) * float(attn_mask_bias)
        logits = logits + mask_bias
    attn = torch.softmax(logits, dim=-1)
    out = (torch.einsum("bhij,bjhd->bihd", attn, v) * g).reshape(bsz, seq_len, h_s * d_s)
    out = _mps_linear_f32(out, w_o, b_o)
    return (s_cur.float() + out).to(dt)


def _extract_stack_weights(state: Any | None, cur_mod: Any, inputs: dict[str, Any], weights: dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(weights, dict):
        return weights
    in_w = inputs.get("weights")
    if isinstance(in_w, dict):
        return in_w
    extractor = getattr(state, "extractor", None) if state is not None else None
    if callable(extractor):
        extracted = extractor(cur_mod)
        if isinstance(extracted, dict):
            return extracted
    return None


def _inspect_owner_apb_has_z_ln(owner: Any | None, idx: int) -> bool | None:
    """Return True if ``owner`` block ``idx`` APB owns a ``ln_z`` norm, False if absent, None if ambiguous."""
    if owner is None:
        return None
    try:
        from ariax_formers.plugins import boltz2 as _b2

        layers = _b2._get_layers(owner)
        if layers is None or idx >= len(layers):
            return None
        apb = _b2._get_blk_sub(layers[idx], _b2._APB_ATTRS)
        if apb is None:
            return None
        ln_z, lin_z = _b2._get_apb_z_norm_and_linear(apb)
        if lin_z is None:
            return None
        return ln_z is not None
    except Exception:
        return None


def _is_binary_mask_tensor(t: Any) -> bool:
    """Return True iff *t* is a Tensor whose elements are strictly binary ``{0, 1}``."""
    import torch

    if not isinstance(t, torch.Tensor):
        return False
    if t.numel() == 0 or t.dtype == torch.bool:
        return True
    if t.is_complex():
        return False
    if t.is_floating_point():
        return bool(((t == 0.0) | (t == 1.0)).all().item())
    return bool(((t == 0) | (t == 1)).all().item())


def _any_esmc_requires_grad(
    x: Any,
    layers: list[dict[str, Any]],
    final_ln_g: Any | None,
    final_ln_b: Any | None,
    s_combine_weights: Any | None,
) -> bool:
    """Return True iff autograd is enabled and any ESM-C input/weight requires grad."""
    import torch

    if not torch.is_grad_enabled():
        return False
    for t in (x, final_ln_g, final_ln_b, s_combine_weights):
        if isinstance(t, torch.Tensor) and bool(t.requires_grad):
            return True
    for raw_layer in layers:
        if isinstance(raw_layer, dict):
            for v in raw_layer.values():
                if isinstance(v, torch.Tensor) and bool(v.requires_grad):
                    return True
    return False


def _try_pack_pairformer_stack_weights(
    w: dict[str, Any],
    *,
    n_blocks: int,
    c_z: int,
    c_s: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    skip_tm: bool,
    skip_ta: bool,
    has_single: bool,
    swiglu: bool,
    has_offset: bool,
    precomp_bias: bool,
    swap_ab_in: bool,
    end_no_t: bool,
    device: Any,
    dtype: Any,
    owner: Any | None,
    cache: MpsWeightCache,
) -> tuple[list[Any | None], int, int, int] | None:
    """Pack uniform-block weights for single-call ``pairformer_stack_fwd``, or return ``None``."""
    import torch

    if skip_tm or swap_ab_in:
        return None
    if has_single and (precomp_bias or h_s <= 0 or h_s > 32 or d_s <= 0 or d_s > 128 or c_s <= 0):
        return None
    if not skip_ta and (h_tri <= 0 or h_tri > 32 or d_tri <= 0 or d_tri > 64):
        return None

    def _has_t(key: str) -> bool:
        return isinstance(w.get(key), torch.Tensor)

    def _get_req(key: str, target_dt: Any) -> Any | None:
        t = w.get(key)
        if not isinstance(t, torch.Tensor):
            return None
        return _mps_cast_w(t, device, target_dt, owner=owner, name=key, cache=cache)

    def _get_opt(key: str, target_dt: Any) -> Any | None:
        t = w.get(key)
        if not isinstance(t, torch.Tensor):
            return None
        return _mps_cast_w(t, device, target_dt, owner=owner, name=key, cache=cache)

    def _ln_pair(prefix: str, width: int) -> tuple[Any, Any | None] | None:
        g_key = f"{prefix}.w"
        b_key = f"{prefix}.b"
        g_t = w.get(g_key)
        if isinstance(g_t, torch.Tensor):
            g = _mps_cast_w(g_t, device, torch.float32, owner=owner, name=g_key, cache=cache)
        else:
            g, _ = _mps_ln_params(w, prefix, width, device, False, owner=owner, cache=cache)
        if has_offset:
            b_t = w.get(b_key)
            if isinstance(b_t, torch.Tensor):
                b = _mps_cast_w(b_t, device, torch.float32, owner=owner, name=b_key, cache=cache)
            else:
                b = cache.get_zero_bias(owner, b_key, width, device, torch.float32) if owner is not None else torch.zeros((width,), device=device, dtype=torch.float32)
        else:
            b = None
        return g, b

    flat: list[Any | None] = []
    c_m_ref: int | None = None
    h_z_ff_ref: int | None = None
    h_s_ff_ref: int | None = None

    for idx in range(n_blocks):
        p = f"b{idx}"
        blk_slots: list[Any | None] = [None] * _PF_WEIGHTS_PER_BLOCK

        # tm_out (0..9) and tm_in (10..19)
        for tm_off, tm_name in ((0, "tm_out"), (10, "tm_in")):
            tp = f"{p}.{tm_name}"
            for bkey in ("pa.b", "ga.b", "pb.b", "gb.b", "o.b", "go.b"):
                if _has_t(f"{tp}.{bkey}"):
                    return None
            ln_in = _ln_pair(f"{tp}.ln_in", c_z)
            if ln_in is None:
                return None
            w_a = _get_req(f"{tp}.pa.w", dtype)
            w_ga = _get_req(f"{tp}.ga.w", dtype)
            w_b = _get_req(f"{tp}.pb.w", dtype)
            w_gb = _get_req(f"{tp}.gb.w", dtype)
            w_out = _get_req(f"{tp}.o.w", dtype)
            w_g = _get_req(f"{tp}.go.w", dtype)
            if any(t is None for t in (w_a, w_ga, w_b, w_gb, w_out, w_g)):
                return None
            cur_cm = int(w_a.shape[0])
            if c_m_ref is None:
                c_m_ref = cur_cm
            elif cur_cm != c_m_ref:
                return None
            ln_out = _ln_pair(f"{tp}.ln_out", cur_cm)
            if ln_out is None:
                return None
            blk_slots[tm_off + 0] = ln_in[0]
            blk_slots[tm_off + 1] = ln_in[1]
            blk_slots[tm_off + 2] = w_a
            blk_slots[tm_off + 3] = w_ga
            blk_slots[tm_off + 4] = w_b
            blk_slots[tm_off + 5] = w_gb
            blk_slots[tm_off + 6] = ln_out[0]
            blk_slots[tm_off + 7] = ln_out[1]
            blk_slots[tm_off + 8] = w_out
            blk_slots[tm_off + 9] = w_g

        # ta_start (20..28) and ta_end (29..37)
        if not skip_ta:
            for ta_off, ta_name in ((20, "ta_start"), (29, "ta_end")):
                tp = f"{p}.{ta_name}"
                for bkey in ("q.b", "k.b", "v.b", "g.b", "b.b"):
                    if _has_t(f"{tp}.{bkey}"):
                        return None
                ln_t = _ln_pair(f"{tp}.ln", c_z)
                w_q = _get_req(f"{tp}.q.w", dtype)
                w_k = _get_req(f"{tp}.k.w", dtype)
                w_v = _get_req(f"{tp}.v.w", dtype)
                w_g = _get_req(f"{tp}.g.w", dtype)
                w_b = _get_req(f"{tp}.b.w", dtype)
                w_o = _get_req(f"{tp}.o.w", dtype)
                b_o = _get_opt(f"{tp}.o.b", dtype)
                if ln_t is None or any(t is None for t in (w_q, w_k, w_v, w_g, w_b, w_o)):
                    return None
                blk_slots[ta_off + 0] = ln_t[0]
                blk_slots[ta_off + 1] = ln_t[1]
                blk_slots[ta_off + 2] = w_q
                blk_slots[ta_off + 3] = w_k
                blk_slots[ta_off + 4] = w_v
                blk_slots[ta_off + 5] = w_g
                blk_slots[ta_off + 6] = w_b
                blk_slots[ta_off + 7] = w_o
                blk_slots[ta_off + 8] = b_o

        # pair_trans (38..44)
        tzp = f"{p}.tz"
        ln_z = _ln_pair(f"{tzp}.ln", c_z)
        if ln_z is None:
            return None
        if swiglu:
            if _has_t(f"{tzp}.a.b") or _has_t(f"{tzp}.b.b"):
                return None
            wg = _get_req(f"{tzp}.a.w", dtype)
            wv = _get_req(f"{tzp}.b.w", dtype)
            wd = _get_req(f"{tzp}.o.w", dtype)
            bd = _mps_opt_bias_f32(w.get(f"{tzp}.o.b"), device, owner=owner, name=f"{tzp}.o.b", cache=cache)
            if any(t is None for t in (wg, wv, wd)):
                return None
            cur_hz = int(wg.shape[0])
            blk_slots[38:45] = [ln_z[0], ln_z[1], wg, wv, None, wd, bd]
        else:
            w1 = _get_req(f"{tzp}.w1.w", dtype)
            b1 = _get_opt(f"{tzp}.w1.b", dtype)
            w2 = _get_req(f"{tzp}.w2.w", dtype)
            b2 = _get_opt(f"{tzp}.w2.b", dtype)
            if any(t is None for t in (w1, w2)):
                return None
            cur_hz = int(w1.shape[0])
            blk_slots[38:45] = [ln_z[0], ln_z[1], w1, None, b1, w2, b2]
        if h_z_ff_ref is None:
            h_z_ff_ref = cur_hz
        elif cur_hz != h_z_ff_ref:
            return None

        # single_apb (45..56) and single_trans (57..63)
        if has_single:
            ap = f"{p}.apb"
            for bkey in ("k.b", "v.b", "g.b", "z.b"):
                if _has_t(f"{ap}.{bkey}"):
                    return None
            s_ln = _ln_pair(f"{ap}.ln_s", c_s)
            if _has_t(f"{ap}.ln_z.w") or _has_t(f"{ap}.ln_z.b"):
                z_ln = _ln_pair(f"{ap}.ln_z", c_z)
            else:
                owner_has_z_ln = _inspect_owner_apb_has_z_ln(owner, idx)
                if owner_has_z_ln is True:
                    # Parameterless nn.LayerNorm(elementwise_affine=False): synthesize unit gamma / zero beta.
                    z_ln = _ln_pair(f"{ap}.ln_z", c_z)
                elif owner_has_z_ln is False:
                    z_ln = (None, None)
                else:
                    return None
            w_q = _get_req(f"{ap}.q.w", dtype)
            w_k = _get_req(f"{ap}.k.w", dtype)
            w_v = _get_req(f"{ap}.v.w", dtype)
            w_g = _get_req(f"{ap}.g.w", dtype)
            b_q = _get_opt(f"{ap}.q.b", dtype)
            w_b = _get_req(f"{ap}.z.w", dtype)
            w_o = _get_req(f"{ap}.o.w", dtype)
            b_o = _get_opt(f"{ap}.o.b", dtype)
            if s_ln is None or any(t is None for t in (w_q, w_k, w_v, w_g, w_b, w_o)):
                return None
            blk_slots[45:57] = [
                s_ln[0], s_ln[1],
                z_ln[0] if z_ln is not None else None,
                z_ln[1] if z_ln is not None else None,
                w_q, w_k, w_v, w_g, b_q, w_b, w_o, b_o,
            ]

            tsp = f"{p}.ts"
            ln_s = _ln_pair(f"{tsp}.ln", c_s)
            if ln_s is None:
                return None
            if swiglu:
                if _has_t(f"{tsp}.a.b") or _has_t(f"{tsp}.b.b"):
                    return None
                wg_s = _get_req(f"{tsp}.a.w", dtype)
                wv_s = _get_req(f"{tsp}.b.w", dtype)
                wd_s = _get_req(f"{tsp}.o.w", dtype)
                bd_s = _mps_opt_bias_f32(w.get(f"{tsp}.o.b"), device, owner=owner, name=f"{tsp}.o.b", cache=cache)
                if any(t is None for t in (wg_s, wv_s, wd_s)):
                    return None
                cur_hs = int(wg_s.shape[0])
                blk_slots[57:64] = [ln_s[0], ln_s[1], wg_s, wv_s, None, wd_s, bd_s]
            else:
                w1_s = _get_req(f"{tsp}.w1.w", dtype)
                b1_s = _get_opt(f"{tsp}.w1.b", dtype)
                w2_s = _get_req(f"{tsp}.w2.w", dtype)
                b2_s = _get_opt(f"{tsp}.w2.b", dtype)
                if any(t is None for t in (w1_s, w2_s)):
                    return None
                cur_hs = int(w1_s.shape[0])
                blk_slots[57:64] = [ln_s[0], ln_s[1], w1_s, None, b1_s, w2_s, b2_s]
            if h_s_ff_ref is None:
                h_s_ff_ref = cur_hs
            elif cur_hs != h_s_ff_ref:
                return None

        flat.extend(blk_slots)

    if c_m_ref is None or h_z_ff_ref is None:
        return None
    return flat, c_m_ref, h_z_ff_ref, (h_s_ff_ref or 0)


MAX_ROPE_SEQLEN_OFFSET = 1 << 23


def _validate_seqlen_offset(seqlen_offset: int, *, name: str = "seqlen_offset") -> int:
    """Validate that *seqlen_offset* is an integer in ``[0, 1 << 23]`` (rejecting ``bool``)."""
    if isinstance(seqlen_offset, bool):
        raise ValueError(f"{name} must be an int in [0, {MAX_ROPE_SEQLEN_OFFSET}], got bool {seqlen_offset!r}")
    try:
        off = int(seqlen_offset)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an int in [0, {MAX_ROPE_SEQLEN_OFFSET}], got {seqlen_offset!r}") from exc
    if off != seqlen_offset:
        raise ValueError(f"{name} must be an integer, got {seqlen_offset!r}")
    if off < 0 or off > MAX_ROPE_SEQLEN_OFFSET:
        raise ValueError(f"{name} must be in [0, {MAX_ROPE_SEQLEN_OFFSET}], got {off}")
    return off


def _build_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    rope_base: float,
    device: Any,
    *,
    seqlen_offset: int = 0,
) -> tuple[Any, Any]:
    """Compute FP32 ``(cos, sin)`` tables of shape ``[L, D/2]`` for RoPE."""
    import torch

    off = _validate_seqlen_offset(seqlen_offset)
    half_d = head_dim // 2
    base = float(rope_base) if float(rope_base) > 0.0 else 10000.0
    inv_freq = 1.0 / (base ** (torch.arange(0, half_d, dtype=torch.float32, device=device) * (2.0 / float(head_dim))))
    pos = torch.arange(off, off + seq_len, dtype=torch.float32, device=device)
    freqs = pos.unsqueeze(-1) * inv_freq.unsqueeze(0)
    return torch.cos(freqs).contiguous(), torch.sin(freqs).contiguous()


def _apply_rope_ref(x: Any, cos_buf: Any, sin_buf: Any, interleaved: bool) -> Any:
    """Apply FP32 RoPE to ``x`` of shape ``[B, L, H, D]``."""
    import torch

    cos = cos_buf.float().unsqueeze(0).unsqueeze(2)
    sin = sin_buf.float().unsqueeze(0).unsqueeze(2)
    if interleaved:
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        return torch.stack((y0, y1), dim=-1).flatten(-2)
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)


def _apply_qk_norm_ref(
    t: Any,
    gamma: Any | None,
    beta: Any | None,
    norm_kind: int,
    eps: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    if norm_kind == NORM_NONE or gamma is None:
        return t
    if norm_kind == NORM_FULL_DIM_LN:
        orig_sh = t.shape
        flat = t.reshape(*orig_sh[:-2], -1)
        out = F.layer_norm(
            flat,
            (flat.shape[-1],),
            gamma.float(),
            beta.float() if beta is not None else None,
            eps,
        )
        return out.reshape(orig_sh)
    if norm_kind == NORM_HEAD_LN:
        return F.layer_norm(
            t,
            (t.shape[-1],),
            gamma.float(),
            beta.float() if beta is not None else None,
            eps,
        )
    # NORM_HEAD_RMS
    rms = torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = t * rms * gamma.float()
    if beta is not None:
        out = out + beta.float()
    return out


def _extract_esmc_layer_weights(layer: dict[str, Any], ffn_gelu: bool) -> dict[str, Any | None]:
    """Normalize ESM-C / ESM2 layer dict keys into canonical engine weight names."""
    w_gate = layer.get("w_gate")
    w_val = layer.get("w_val")
    w_1 = layer.get("w_1")
    if w_1 is None:
        w_1 = layer.get("w_gate_or_1")
    w_12 = layer.get("w_12")
    if ffn_gelu:
        w_gate_or_1 = w_1 if w_1 is not None else w_12
        w_val_eff = None
    else:
        if w_gate is not None and w_val is not None:
            w_gate_or_1 = w_gate
            w_val_eff = w_val
        elif w_12 is not None:
            h_ff = int(w_12.shape[0]) // 2
            w_gate_or_1 = w_12[:h_ff].contiguous()
            w_val_eff = w_12[h_ff:].contiguous()
        else:
            w_gate_or_1 = w_gate if w_gate is not None else w_1
            w_val_eff = w_val

    w_down = layer.get("w_down")
    if w_down is None:
        w_down = layer.get("w_down_or_2")
    if w_down is None:
        w_down = layer.get("w_3")
    if w_down is None:
        w_down = layer.get("w_2")

    return {
        "attn_ln_g": layer.get("attn_ln_g") if layer.get("attn_ln_g") is not None else layer.get("attn_ln_w"),
        "attn_ln_b": layer.get("attn_ln_b"),
        "w_qkv": layer.get("w_qkv"),
        "b_qkv": layer.get("b_qkv"),
        "q_norm_g": layer.get("q_norm_g") if layer.get("q_norm_g") is not None else layer.get("q_ln_w"),
        "q_norm_b": layer.get("q_norm_b") if layer.get("q_norm_b") is not None else layer.get("q_ln_b"),
        "k_norm_g": layer.get("k_norm_g") if layer.get("k_norm_g") is not None else layer.get("k_ln_w"),
        "k_norm_b": layer.get("k_norm_b") if layer.get("k_norm_b") is not None else layer.get("k_ln_b"),
        "w_o": layer.get("w_o"),
        "b_o": layer.get("b_o"),
        "ffn_ln_g": layer.get("ffn_ln_g") if layer.get("ffn_ln_g") is not None else layer.get("ffn_ln_w"),
        "ffn_ln_b": layer.get("ffn_ln_b"),
        "w_gate_or_1": w_gate_or_1,
        "w_val": w_val_eff,
        "b_1": layer.get("b_1") if layer.get("b_1") is not None else layer.get("b_up"),
        "w_down_or_2": w_down,
        "b_down_or_2": layer.get("b_down_or_2") if layer.get("b_down_or_2") is not None else layer.get("b_down"),
        "attn_res_scale": layer.get("attn_res_scale", 1.0),
        "ffn_res_scale": layer.get("ffn_res_scale", 1.0),
    }


def _ext_supports_esmc_combine_ln(ext: Any | None) -> bool:
    """Return True iff *ext.esmc_stack_fwd* accepts the 4 trailing combine-LN args."""
    if ext is None or not hasattr(ext, "esmc_stack_fwd"):
        return False
    op = ext.esmc_stack_fwd
    default_ovl = getattr(op, "default", op)
    schema = getattr(default_ovl, "_schema", None)
    if schema is not None:
        arg_names = {getattr(a, "name", "") for a in getattr(schema, "arguments", ())}
        return {
            "combine_ln_g",
            "combine_ln_b",
            "combine_ln_eps",
            "combine_post_final_ln",
        }.issubset(arg_names)
    import inspect

    try:
        params = inspect.signature(op).parameters
    except (TypeError, ValueError):
        return False
    if any(
        p.kind == inspect.Parameter.VAR_POSITIONAL
        for p in params.values()
    ):
        return True
    pos_count = sum(
        1
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    return pos_count >= 23 or {
        "combine_ln_g",
        "combine_ln_b",
        "combine_ln_eps",
        "combine_post_final_ln",
    }.issubset(params.keys())


def esmc_stack_supports_combine_ln() -> bool:
    """Return True when the loaded native MPS extension supports combine-LN options."""
    return _ext_supports_esmc_combine_ln(_get_ext(require=False, auto_build=False))


def _esmc_stack_ref(
    x: Any,
    layers: list[dict[str, Any]],
    *,
    cos_buf: Any | None = None,
    sin_buf: Any | None = None,
    key_mask_u8: Any | None = None,
    seq_id_i32: Any | None = None,
    final_ln_g: Any | None = None,
    final_ln_b: Any | None = None,
    n_heads: int,
    head_dim: int,
    norm_kind: int = NORM_FULL_DIM_LN,
    rope_interleaved: bool = False,
    causal: bool = False,
    ffn_gelu: bool = False,
    rope_base: float = 10000.0,
    eps: float = 1e-5,
    scale: float = 0.0,
    seqlen_offset: int = 0,
    s_combine_weights: Any | None = None,
    combine_ln_g: Any | None = None,
    combine_ln_b: Any | None = None,
    combine_ln_eps: float = 1e-5,
    combine_post_final_ln: bool = False,
) -> tuple[Any, Any | None]:
    """Pure-PyTorch FP32 reference for N-layer ESM-C / ESM2 / ESM3 transformer stacks."""
    import math
    import torch
    import torch.nn.functional as F

    off = _validate_seqlen_offset(seqlen_offset)
    if combine_ln_b is not None and combine_ln_g is None:
        raise ValueError("combine_ln_b requires combine_ln_g")

    orig_dt = x.dtype
    dev = x.device
    bsz, seq_len, c_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    eff_scale = float(scale) if float(scale) != 0.0 else (1.0 / math.sqrt(float(head_dim)))
    eff_comb_ln_eps = float(combine_ln_eps) if float(combine_ln_eps) > 0.0 else float(eps)
    comb_ln_g_f = combine_ln_g.to(device=dev, dtype=torch.float32) if combine_ln_g is not None else None
    comb_ln_b_f = combine_ln_b.to(device=dev, dtype=torch.float32) if combine_ln_b is not None else None
    if comb_ln_g_f is not None and (comb_ln_g_f.ndim != 1 or int(comb_ln_g_f.shape[0]) != c_dim):
        raise ValueError(f"combine_ln_g must have shape ({c_dim},), got {tuple(int(s) for s in comb_ln_g_f.shape)}")
    if comb_ln_b_f is not None and (comb_ln_b_f.ndim != 1 or int(comb_ln_b_f.shape[0]) != c_dim):
        raise ValueError(f"combine_ln_b must have shape ({c_dim},), got {tuple(int(s) for s in comb_ln_b_f.shape)}")

    def _apply_comb_ln(h: Any) -> Any:
        if comb_ln_g_f is None:
            return h
        return F.layer_norm(h.float(), (c_dim,), comb_ln_g_f, comb_ln_b_f, eff_comb_ln_eps)

    if cos_buf is None or sin_buf is None:
        cos_buf, sin_buf = _build_rope_cos_sin(seq_len, head_dim, rope_base, dev, seqlen_offset=off)

    s_comb_acc: Any | None = None
    cw_t: Any | None = None
    cw_req_grad = False
    if s_combine_weights is not None:
        cw_t = (
            s_combine_weights.to(device=dev, dtype=torch.float32)
            if isinstance(s_combine_weights, torch.Tensor)
            else torch.tensor(s_combine_weights, dtype=torch.float32, device=dev)
        )
        if cw_t.ndim != 1 or int(cw_t.shape[0]) != len(layers) + 1:
            raise ValueError(
                f"s_combine_weights must have length {len(layers) + 1}, got {tuple(int(s) for s in cw_t.shape)}"
            )
        cw_req_grad = bool(cw_t.requires_grad)
        s_comb_acc = (
            _apply_comb_ln(x.float()) * cw_t[0]
            if (cw_req_grad or bool(cw_t[0] != 0))
            else torch.zeros_like(x, dtype=torch.float32)
        )

    defer_last_comb = bool(combine_post_final_ln and final_ln_g is not None)
    x_cur = x.float()
    hd = n_heads * head_dim

    for li, raw_layer in enumerate(layers):
        lw = _extract_esmc_layer_weights(raw_layer, ffn_gelu)
        attn_ln_g = lw["attn_ln_g"].float()
        attn_ln_b = lw["attn_ln_b"].float() if lw["attn_ln_b"] is not None else None
        xn = F.layer_norm(x_cur, (c_dim,), attn_ln_g, attn_ln_b, eps)
        b_qkv = lw["b_qkv"].float() if lw["b_qkv"] is not None else None
        qkv = F.linear(xn, lw["w_qkv"].float(), b_qkv)
        q, k, v = torch.split(qkv, hd, dim=-1)
        q = q.reshape(bsz, seq_len, n_heads, head_dim)
        k = k.reshape(bsz, seq_len, n_heads, head_dim)
        v = v.reshape(bsz, seq_len, n_heads, head_dim)
        q = _apply_qk_norm_ref(q, lw["q_norm_g"], lw["q_norm_b"], norm_kind, eps)
        k = _apply_qk_norm_ref(k, lw["k_norm_g"], lw["k_norm_b"], norm_kind, eps)
        q = _apply_rope_ref(q, cos_buf, sin_buf, rope_interleaved)
        k = _apply_rope_ref(k, cos_buf, sin_buf, rope_interleaved)

        scores = torch.matmul(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3).transpose(-1, -2)) * eff_scale
        if causal:
            cm = torch.triu(torch.ones((seq_len, seq_len), device=dev, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(cm.unsqueeze(0).unsqueeze(0), float("-inf"))
        if key_mask_u8 is not None:
            km_bad = (key_mask_u8 == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(km_bad, float("-inf"))
        elif seq_id_i32 is not None:
            sid = seq_id_i32.to(device=dev)
            q_id = sid.unsqueeze(2)
            k_id = sid.unsqueeze(1)
            valid_pair = (q_id >= 0) & (k_id >= 0) & (q_id == k_id)
            scores = scores.masked_fill((~valid_pair).unsqueeze(1), float("-inf"))
        all_masked = (torch.isinf(scores) & (scores < 0)).all(dim=-1, keepdim=True)
        safe_scores = torch.where(all_masked, torch.zeros_like(scores), scores)
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(all_masked, torch.zeros_like(probs), probs)
        attn_out = torch.matmul(probs, v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(bsz, seq_len, hd)
        b_o = lw["b_o"].float() if lw["b_o"] is not None else None
        o = F.linear(attn_out, lw["w_o"].float(), b_o)
        ar = float(lw["attn_res_scale"])
        x_cur = x_cur + (1.0 if ar == 0.0 else ar) * o

        ffn_ln_g = lw["ffn_ln_g"].float()
        ffn_ln_b = lw["ffn_ln_b"].float() if lw["ffn_ln_b"] is not None else None
        fn = F.layer_norm(x_cur, (c_dim,), ffn_ln_g, ffn_ln_b, eps)
        if ffn_gelu:
            b1 = lw["b_1"].float() if lw["b_1"] is not None else None
            h_act = F.gelu(F.linear(fn, lw["w_gate_or_1"].float(), b1))
        else:
            g_t = F.linear(fn, lw["w_gate_or_1"].float())
            v_t = F.linear(fn, lw["w_val"].float())
            h_act = F.silu(g_t) * v_t
        b_dn = lw["b_down_or_2"].float() if lw["b_down_or_2"] is not None else None
        f_out = F.linear(h_act, lw["w_down_or_2"].float(), b_dn)
        fr = float(lw["ffn_res_scale"])
        x_cur = x_cur + (1.0 if fr == 0.0 else fr) * f_out

        if s_comb_acc is not None and cw_t is not None:
            if not (defer_last_comb and li == len(layers) - 1):
                w_li = cw_t[li + 1]
                if cw_req_grad or bool(w_li != 0):
                    s_comb_acc = s_comb_acc + _apply_comb_ln(x_cur) * w_li

    if final_ln_g is not None:
        x_cur = F.layer_norm(
            x_cur,
            (c_dim,),
            final_ln_g.float(),
            final_ln_b.float() if final_ln_b is not None else None,
            eps,
        )
        if s_comb_acc is not None and cw_t is not None and defer_last_comb:
            w_last = cw_t[len(layers)]
            if cw_req_grad or bool(w_last != 0):
                s_comb_acc = s_comb_acc + _apply_comb_ln(x_cur) * w_last
    return x_cur.to(orig_dt), s_comb_acc


def esmc_stack_fwd(
    x: Any,
    layers: list[dict[str, Any]],
    *,
    n_heads: int,
    head_dim: int,
    cos_buf: Any | None = None,
    sin_buf: Any | None = None,
    key_mask_u8: Any | None = None,
    seq_id_i32: Any | None = None,
    final_ln_g: Any | None = None,
    final_ln_b: Any | None = None,
    norm_kind: int = NORM_FULL_DIM_LN,
    rope_interleaved: bool = False,
    causal: bool = False,
    ffn_gelu: bool = False,
    rope_base: float = 10000.0,
    eps: float = 1e-5,
    scale: float = 0.0,
    seqlen_offset: int = 0,
    s_combine_weights: Any | None = None,
    combine_ln_g: Any | None = None,
    combine_ln_b: Any | None = None,
    combine_ln_eps: float = 1e-5,
    combine_post_final_ln: bool = False,
    owner: Any | None = None,
    weight_cache: MpsWeightCache | None = None,
) -> tuple[Any, Any | None]:
    """Single-command-encoder N-layer ESM-C / ESM2 / ESM3 forward pass on MPS.

    Falls back cleanly to :func:`_esmc_stack_ref` on CPU, when gradients are
    active, when the native ``esmc_stack_fwd`` op is absent, or when shapes
    fall outside the native engine envelope (``D in {64, 128}``).
    """
    import torch

    off = _validate_seqlen_offset(seqlen_offset, name="esmc_stack_fwd: seqlen_offset")
    if not layers:
        raise ValueError("esmc_stack_fwd: layers must be non-empty")
    if key_mask_u8 is not None and seq_id_i32 is not None:
        raise ValueError("esmc_stack_fwd: key_mask_u8 and seq_id_i32 are mutually exclusive")
    if combine_ln_b is not None and combine_ln_g is None:
        raise ValueError("esmc_stack_fwd: combine_ln_b requires combine_ln_g")

    want_combine_ln_opt = (combine_ln_g is not None) or bool(combine_post_final_ln)
    need_grad = _any_esmc_requires_grad(x, layers, final_ln_g, final_ln_b, s_combine_weights)
    if not need_grad and torch.is_grad_enabled():
        for t in (combine_ln_g, combine_ln_b):
            if isinstance(t, torch.Tensor) and bool(t.requires_grad):
                need_grad = True
                break
    ext = _get_ext(require=False, auto_build=False) if x.device.type == "mps" else None
    use_native = (
        x.device.type == "mps"
        and not need_grad
        and x.ndim == 3
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and head_dim in (64, 128)
        and ext is not None
        and hasattr(ext, "esmc_stack_fwd")
        and (not want_combine_ln_opt or _ext_supports_esmc_combine_ln(ext))
    )
    if not use_native:
        return _esmc_stack_ref(
            x, layers,
            cos_buf=cos_buf, sin_buf=sin_buf,
            key_mask_u8=key_mask_u8, seq_id_i32=seq_id_i32,
            final_ln_g=final_ln_g, final_ln_b=final_ln_b,
            n_heads=n_heads, head_dim=head_dim,
            norm_kind=norm_kind, rope_interleaved=rope_interleaved,
            causal=causal, ffn_gelu=ffn_gelu,
            rope_base=rope_base, eps=eps, scale=scale,
            seqlen_offset=off,
            s_combine_weights=s_combine_weights,
            combine_ln_g=combine_ln_g, combine_ln_b=combine_ln_b,
            combine_ln_eps=combine_ln_eps, combine_post_final_ln=combine_post_final_ln,
        )

    dev = x.device
    dt = x.dtype
    seq_len = int(x.shape[1])
    wcache = GLOBAL_MPS_WEIGHT_CACHE if weight_cache is None else weight_cache

    if cos_buf is None or sin_buf is None:
        cos_t, sin_t = _build_rope_cos_sin(seq_len, head_dim, rope_base, dev, seqlen_offset=off)
    else:
        cos_t = cos_buf.to(device=dev, dtype=torch.float32).contiguous()
        sin_t = sin_buf.to(device=dev, dtype=torch.float32).contiguous()

    flags = 0
    mask_or_sid: Any | None = None
    if key_mask_u8 is not None:
        flags |= ESMC_STACK_FLAG_HAS_KEY_MASK
        mask_or_sid = key_mask_u8.to(device=dev, dtype=torch.uint8).contiguous()
    elif seq_id_i32 is not None:
        flags |= ESMC_STACK_FLAG_HAS_SEQ_ID
        mask_or_sid = seq_id_i32.to(device=dev, dtype=torch.int32).contiguous()
    if causal:
        flags |= ESMC_STACK_FLAG_CAUSAL
    if rope_interleaved:
        flags |= ESMC_STACK_FLAG_ROPE_INTERL
    if ffn_gelu:
        flags |= ESMC_STACK_FLAG_FFN_GELU

    fln_g_c: Any | None = None
    fln_b_c: Any | None = None
    if final_ln_g is not None:
        flags |= ESMC_STACK_FLAG_HAS_FINAL_LN
        fln_g_c = _mps_cast_w(final_ln_g, dev, torch.float32, owner=owner, name="final_ln.w", cache=wcache)
        fln_b_c = _mps_cast_w(final_ln_b, dev, torch.float32, owner=owner, name="final_ln.b", cache=wcache) if final_ln_b is not None else None

    s_comb_w0 = 0.0
    s_comb_ws: list[float] = []
    if s_combine_weights is not None:
        flags |= ESMC_STACK_FLAG_HAS_S_COMBINE
        cw_t = s_combine_weights if isinstance(s_combine_weights, torch.Tensor) else torch.tensor(s_combine_weights, dtype=torch.float32)
        cw_list = [float(v) for v in cw_t.detach().cpu().tolist()]
        if len(cw_list) != len(layers) + 1:
            raise ValueError(f"s_combine_weights must have length {len(layers) + 1}, got {len(cw_list)}")
        s_comb_w0 = cw_list[0]
        s_comb_ws = cw_list[1:]

    flat_weights: list[Any | None] = []
    attn_res_scales: list[float] = []
    ffn_res_scales: list[float] = []
    h_ff_ref: int | None = None

    def _cw(name: str, t: Any | None, target_dt: Any) -> Any | None:
        if t is None:
            return None
        return _mps_cast_w(t, dev, target_dt, owner=owner, name=name, cache=wcache)

    for li, raw_layer in enumerate(layers):
        lw = _extract_esmc_layer_weights(raw_layer, ffn_gelu)
        pfx = f"esmc.l{li}"
        wg1 = lw["w_gate_or_1"]
        # Native normalization requires both scales and only LayerNorm accepts beta.
        missing_qk_scale = norm_kind != NORM_NONE and (
            lw["q_norm_g"] is None or lw["k_norm_g"] is None
        )
        rms_has_bias = norm_kind == NORM_HEAD_RMS and (
            lw["q_norm_b"] is not None or lw["k_norm_b"] is not None
        )
        if (
            missing_qk_scale
            or rms_has_bias
            or wg1 is None
            or lw["w_qkv"] is None
            or lw["w_o"] is None
            or lw["attn_ln_g"] is None
            or lw["ffn_ln_g"] is None
            or lw["w_down_or_2"] is None
        ):
            return _esmc_stack_ref(
                x, layers,
                cos_buf=cos_t, sin_buf=sin_t,
                key_mask_u8=key_mask_u8, seq_id_i32=seq_id_i32,
                final_ln_g=final_ln_g, final_ln_b=final_ln_b,
                n_heads=n_heads, head_dim=head_dim,
                norm_kind=norm_kind, rope_interleaved=rope_interleaved,
                causal=causal, ffn_gelu=ffn_gelu,
                rope_base=rope_base, eps=eps, scale=scale,
                seqlen_offset=off,
                s_combine_weights=s_combine_weights,
                combine_ln_g=combine_ln_g, combine_ln_b=combine_ln_b,
                combine_ln_eps=combine_ln_eps, combine_post_final_ln=combine_post_final_ln,
            )
        cur_hff = int(wg1.shape[0])
        if h_ff_ref is None:
            h_ff_ref = cur_hff
        elif cur_hff != h_ff_ref:
            return _esmc_stack_ref(
                x, layers,
                cos_buf=cos_t, sin_buf=sin_t,
                key_mask_u8=key_mask_u8, seq_id_i32=seq_id_i32,
                final_ln_g=final_ln_g, final_ln_b=final_ln_b,
                n_heads=n_heads, head_dim=head_dim,
                norm_kind=norm_kind, rope_interleaved=rope_interleaved,
                causal=causal, ffn_gelu=ffn_gelu,
                rope_base=rope_base, eps=eps, scale=scale,
                seqlen_offset=off,
                s_combine_weights=s_combine_weights,
                combine_ln_g=combine_ln_g, combine_ln_b=combine_ln_b,
                combine_ln_eps=combine_ln_eps, combine_post_final_ln=combine_post_final_ln,
            )
        flat_weights.extend([
            _cw(f"{pfx}.attn_ln_g", lw["attn_ln_g"], torch.float32),
            _cw(f"{pfx}.attn_ln_b", lw["attn_ln_b"], torch.float32),
            _cw(f"{pfx}.w_qkv", lw["w_qkv"], dt),
            _cw(f"{pfx}.b_qkv", lw["b_qkv"], dt),
            _cw(f"{pfx}.q_norm_g", lw["q_norm_g"], torch.float32),
            _cw(f"{pfx}.q_norm_b", lw["q_norm_b"], torch.float32),
            _cw(f"{pfx}.k_norm_g", lw["k_norm_g"], torch.float32),
            _cw(f"{pfx}.k_norm_b", lw["k_norm_b"], torch.float32),
            _cw(f"{pfx}.w_o", lw["w_o"], dt),
            _cw(f"{pfx}.b_o", lw["b_o"], dt),
            _cw(f"{pfx}.ffn_ln_g", lw["ffn_ln_g"], torch.float32),
            _cw(f"{pfx}.ffn_ln_b", lw["ffn_ln_b"], torch.float32),
            _cw(f"{pfx}.w_gate_or_1", wg1, dt),
            _cw(f"{pfx}.w_val", lw["w_val"], dt) if not ffn_gelu else None,
            _cw(f"{pfx}.b_1", lw["b_1"], dt),
            _cw(f"{pfx}.w_down_or_2", lw["w_down_or_2"], dt),
            _cw(f"{pfx}.b_down_or_2", lw["b_down_or_2"], dt if ffn_gelu else torch.float32),
        ])
        attn_res_scales.append(float(lw["attn_res_scale"]))
        ffn_res_scales.append(float(lw["ffn_res_scale"]))

    assert h_ff_ref is not None
    if want_combine_ln_opt:
        cln_g_c = (
            _mps_cast_w(combine_ln_g, dev, torch.float32, owner=owner, name="combine_ln.w", cache=wcache)
            if combine_ln_g is not None
            else None
        )
        cln_b_c = (
            _mps_cast_w(combine_ln_b, dev, torch.float32, owner=owner, name="combine_ln.b", cache=wcache)
            if combine_ln_b is not None
            else None
        )
        eff_cln_eps = float(combine_ln_eps) if float(combine_ln_eps) > 0.0 else 0.0
        x_out, s_comb_out = ext.esmc_stack_fwd(
            x,
            cos_t,
            sin_t,
            mask_or_sid,
            fln_g_c,
            fln_b_c,
            flat_weights,
            attn_res_scales,
            ffn_res_scales,
            s_comb_ws,
            len(layers),
            int(n_heads),
            int(head_dim),
            int(h_ff_ref),
            int(norm_kind),
            int(flags),
            float(eps),
            float(scale),
            float(s_comb_w0),
            cln_g_c,
            cln_b_c,
            eff_cln_eps,
            bool(combine_post_final_ln),
        )
    else:
        x_out, s_comb_out = ext.esmc_stack_fwd(
            x,
            cos_t,
            sin_t,
            mask_or_sid,
            fln_g_c,
            fln_b_c,
            flat_weights,
            attn_res_scales,
            ffn_res_scales,
            s_comb_ws,
            len(layers),
            int(n_heads),
            int(head_dim),
            int(h_ff_ref),
            int(norm_kind),
            int(flags),
            float(eps),
            float(scale),
            float(s_comb_w0),
        )
    return x_out, s_comb_out


def esmc_stack_frozen_bwd_fwd(
    x: Any,
    layers: list[dict[str, Any]],
    *,
    n_heads: int,
    head_dim: int,
    cos_buf: Any | None = None,
    sin_buf: Any | None = None,
    key_mask_u8: Any | None = None,
    seq_id_i32: Any | None = None,
    final_ln_g: Any | None = None,
    final_ln_b: Any | None = None,
    norm_kind: int = NORM_FULL_DIM_LN,
    rope_interleaved: bool = False,
    causal: bool = False,
    ffn_gelu: bool = False,
    rope_base: float = 10000.0,
    eps: float = 1e-5,
    scale: float = 0.0,
    seqlen_offset: int = 0,
    chunk_layers: int = 4,
    owner: Any | None = None,
    weight_cache: MpsWeightCache | None = None,
) -> Any:
    """Chunk-checkpointed frozen-weight ESM-C / ESM2 / ESM3 forward+input-grad pass.

    Fail-open contract: returns ``None`` cleanly if *x* is not a 3D floating
    tensor, if any layer weight / ``final_ln_g`` / ``final_ln_b`` has
    ``requires_grad=True``, or if any required layer weight is missing.

    Forward runs contiguous chunks of size *chunk_layers* through
    :func:`esmc_stack_fwd` under ``torch.no_grad()`` (native Metal on MPS,
    :func:`_esmc_stack_ref` on CPU) and saves only the chunk boundary inputs.
    Backward replays chunks in reverse via
    :func:`_mps_autograd.make_esmc_frozen_bwd_fn` with detached weights (zero
    ``param.grad`` creation) and NaN-safe masked SDPA.
    """
    import torch

    if not layers:
        raise ValueError("esmc_stack_frozen_bwd_fwd: layers must be non-empty")
    if key_mask_u8 is not None and seq_id_i32 is not None:
        raise ValueError("esmc_stack_frozen_bwd_fwd: key_mask_u8 and seq_id_i32 are mutually exclusive")
    off = _validate_seqlen_offset(seqlen_offset, name="esmc_stack_frozen_bwd_fwd: seqlen_offset")
    if isinstance(chunk_layers, bool):
        raise ValueError(f"esmc_stack_frozen_bwd_fwd: chunk_layers must be an int >= 1, got bool {chunk_layers!r}")
    try:
        eff_chunk_layers = int(chunk_layers)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"esmc_stack_frozen_bwd_fwd: chunk_layers must be an int >= 1, got {chunk_layers!r}") from exc
    if eff_chunk_layers != chunk_layers or eff_chunk_layers < 1:
        raise ValueError(f"esmc_stack_frozen_bwd_fwd: chunk_layers must be an int >= 1, got {chunk_layers!r}")

    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 3
        or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return None
    for t in (final_ln_g, final_ln_b):
        if isinstance(t, torch.Tensor) and bool(t.requires_grad):
            return None
    for raw_layer in layers:
        if not isinstance(raw_layer, dict):
            return None
        for v in raw_layer.values():
            if isinstance(v, torch.Tensor) and bool(v.requires_grad):
                return None
        lw = _extract_esmc_layer_weights(raw_layer, ffn_gelu)
        if (
            lw["attn_ln_g"] is None
            or lw["w_qkv"] is None
            or lw["w_o"] is None
            or lw["ffn_ln_g"] is None
            or lw["w_gate_or_1"] is None
            or lw["w_down_or_2"] is None
            or (not ffn_gelu and lw["w_val"] is None)
        ):
            return None

    dev = x.device
    seq_len = int(x.shape[1])
    if cos_buf is None or sin_buf is None:
        cos_t, sin_t = _build_rope_cos_sin(seq_len, head_dim, rope_base, dev, seqlen_offset=off)
    else:
        cos_t = cos_buf.to(device=dev, dtype=torch.float32).contiguous()
        sin_t = sin_buf.to(device=dev, dtype=torch.float32).contiguous()

    def _chunk_fwd(x_in: Any, chunk: list[dict[str, Any]], *, apply_final_ln: bool) -> Any:
        y_chunk, _ = esmc_stack_fwd(
            x_in,
            chunk,
            n_heads=n_heads,
            head_dim=head_dim,
            cos_buf=cos_t,
            sin_buf=sin_t,
            key_mask_u8=key_mask_u8,
            seq_id_i32=seq_id_i32,
            final_ln_g=final_ln_g if apply_final_ln else None,
            final_ln_b=final_ln_b if apply_final_ln else None,
            norm_kind=norm_kind,
            rope_interleaved=rope_interleaved,
            causal=causal,
            ffn_gelu=ffn_gelu,
            rope_base=rope_base,
            eps=eps,
            scale=scale,
            seqlen_offset=off,
            owner=owner,
            weight_cache=weight_cache,
        )
        return y_chunk

    if not (torch.is_grad_enabled() and bool(x.requires_grad)):
        y_out, _ = esmc_stack_fwd(
            x,
            layers,
            n_heads=n_heads,
            head_dim=head_dim,
            cos_buf=cos_t,
            sin_buf=sin_t,
            key_mask_u8=key_mask_u8,
            seq_id_i32=seq_id_i32,
            final_ln_g=final_ln_g,
            final_ln_b=final_ln_b,
            norm_kind=norm_kind,
            rope_interleaved=rope_interleaved,
            causal=causal,
            ffn_gelu=ffn_gelu,
            rope_base=rope_base,
            eps=eps,
            scale=scale,
            seqlen_offset=off,
            owner=owner,
            weight_cache=weight_cache,
        )
        return y_out

    fn_cls = _mps_autograd.make_esmc_frozen_bwd_fn(
        _chunk_fwd,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        cos_t=cos_t,
        sin_t=sin_t,
        key_mask_u8=key_mask_u8,
        seq_id_i32=seq_id_i32,
        final_ln_g=final_ln_g,
        final_ln_b=final_ln_b,
        norm_kind=norm_kind,
        rope_interleaved=rope_interleaved,
        causal=causal,
        ffn_gelu=ffn_gelu,
        eps=eps,
        scale=scale,
        chunk_layers=eff_chunk_layers,
        extract_layer_fn=_extract_esmc_layer_weights,
    )
    return fn_cls.apply(x)


def _dispatch_coarse_stack(
    desc: Any,
    kind: str,
    cur_mod: Any,
    inputs: dict[str, Any],
    *,
    state: Any | None,
    weights: dict[str, Any] | None,
    weight_cache: MpsWeightCache | None = None,
    _masks_validated: bool = False,
    allow_frozen_input_grad: bool = False,
) -> Any | None:
    """Execute ``pairformer``, ``pair_only``, or ``esmfold2`` stacks via native MPS pair kernels."""
    import torch

    grad_enabled = torch.is_grad_enabled()
    if grad_enabled and not allow_frozen_input_grad:
        if any(
            isinstance(t, torch.Tensor) and t.requires_grad
            for t in (inputs.get("z"), inputs.get("s"), inputs.get("pair_mask"), inputs.get("seq_mask"))
        ):
            return None
    frozen_req = bool(grad_enabled and allow_frozen_input_grad)
    if inputs.get("is_opendde_dict_msa", False):
        if frozen_req:
            _record_frozen_bwd_decline("unsupported_inputs")
        return None
    if inputs.get("extra_attn_bias") is not None or inputs.get("extra_single_attn_bias") is not None:
        if frozen_req:
            _record_frozen_bwd_decline("unsupported_inputs")
        return None
    n_passes = max(1, int(inputs.get("_n_passes", 1))) if kind == "esmfold2" else 1
    z = inputs.get("z")
    if not isinstance(z, torch.Tensor) or z.device.type != "mps":
        return None
    if z.dtype not in (torch.float32, torch.float16, torch.bfloat16) or z.ndim not in (3, 4):
        return None
    if int(z.shape[-3]) != int(z.shape[-2]):
        return None
    has_single = kind == "pairformer"
    if frozen_req:
        if has_single:
            _record_frozen_bwd_decline("has_single")
            return None
        if kind not in ("esmfold2", "pair_only"):
            _record_frozen_bwd_decline("unsupported_kind")
            return None
    s = inputs.get("s") if has_single else None
    if has_single and (
        not isinstance(s, torch.Tensor)
        or s.device.type != "mps"
        or s.ndim not in (2, 3)
        or s.dtype != z.dtype
    ):
        return None
    w = _extract_stack_weights(state, cur_mod, inputs, weights)
    if not w:
        if frozen_req:
            _record_frozen_bwd_decline("missing_weights")
        return None

    arch = getattr(desc, "arch", None)
    if arch is None:
        return None
    op_flags = int(getattr(arch, "op_flags", 0))
    if has_single and (op_flags & _OP_SINGLE_ADALN):
        return None
    skip_tm = bool(op_flags & _OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & _OP_SKIP_TRIATTN)
    swiglu = bool(op_flags & _OP_TRANS_SWIGLU) or str(getattr(arch, "trans_kind", "")).lower() == "swiglu"
    swap_ab_in = bool(op_flags & _OP_TRIMUL_IN_SWAP_AB) or bool(getattr(arch, "tri_in_swap_ab", False))
    end_no_t = bool(op_flags & _OP_TRIATTN_END_BIAS_NO_TRANSPOSE) or bool(
        getattr(arch, "end_bias_no_transpose", False)
    )
    precomp_bias = bool(op_flags & _OP_SINGLE_PRECOMPUTED_BIAS)
    n_blocks = int(getattr(arch, "n_blocks", 0))
    if n_blocks <= 0:
        if frozen_req:
            _record_frozen_bwd_decline("invalid_n_blocks")
        return None
    h_tri = int(getattr(arch, "H_tri", 0))
    d_tri = int(getattr(arch, "D_tri", 0))
    h_s = int(getattr(arch, "H_s", 0))
    d_s = int(getattr(arch, "D_s", 0))
    eps = float(getattr(arch, "eps", 1e-5))
    has_offset = bool(getattr(arch, "norm_has_offset", True))
    attn_mask_bias = float(getattr(arch, "attn_mask_bias", -1e9))

    if not frozen_req and not skip_ta and (h_tri <= 0 or h_tri > 32 or d_tri <= 0 or d_tri > 64):
        return None
    if has_single and (h_s <= 0 or d_s <= 0):
        return None
    if not skip_tm and int(z.shape[-1]) <= 0:
        return None

    z_sq = z.ndim == 3
    z_cur = z.unsqueeze(0) if z_sq else z
    bsz, seq_len, _l2, _cz = z_cur.shape
    s_sq = has_single and s.ndim == 2
    s_cur = (s.unsqueeze(0) if s_sq else s) if has_single else None

    pair_mask = inputs.get("pair_mask")
    ext = _get_ext(require=False, auto_build=False)
    frozen_bwd_active = False
    if frozen_req:
        frozen_bwd_active = _can_use_mps_frozen_bwd_pair_stack(
            allow_frozen_input_grad=True,
            cur_mod=cur_mod,
            kind=kind,
            z=z,
            pair_mask=pair_mask,
            ext=ext,
            skip_ta=skip_ta,
            skip_tm=skip_tm,
            swiglu=swiglu,
            has_single=has_single,
            swap_ab_in=swap_ab_in,
            n_blocks=n_blocks,
            weights=w,
        )
        if not frozen_bwd_active:
            return None

    pm3: Any | None = None
    pm_flat: Any | None = None
    if pair_mask is not None:
        if not isinstance(pair_mask, torch.Tensor):
            return None
        if not _masks_validated and not _is_binary_mask_tensor(pair_mask):
            return None
        pm3 = pair_mask.to(device=z_cur.device, dtype=torch.float32)
        if pm3.ndim == 2:
            pm3 = pm3.unsqueeze(0)
        if pm3.shape[0] == 1 and bsz > 1:
            pm3 = pm3.expand(bsz, -1, -1)
        if tuple(pm3.shape) != (bsz, seq_len, seq_len):
            return None
        pm_flat = pm3.reshape(-1)

    seq_mask = inputs.get("seq_mask")
    sm2: Any | None = None
    if seq_mask is not None:
        if not isinstance(seq_mask, torch.Tensor):
            return None
        if not _masks_validated and not _is_binary_mask_tensor(seq_mask):
            return None
        sm2 = seq_mask.to(device=z_cur.device, dtype=torch.float32)
        if sm2.ndim == 1:
            sm2 = sm2.unsqueeze(0)
        if sm2.shape[0] == 1 and bsz > 1:
            sm2 = sm2.expand(bsz, -1)
        if tuple(sm2.shape) != (bsz, seq_len):
            return None

    extra_bias = inputs.get("extra_single_attn_bias")
    wcache = GLOBAL_MPS_WEIGHT_CACHE if weight_cache is None else weight_cache

    if frozen_bwd_active:
        from torch.utils.checkpoint import checkpoint as _torch_checkpoint

        if pm3 is not None:
            pm3 = pm3.clone()
            pm_flat = pm3.reshape(-1)

        def _make_frozen_bwd_block(blk_idx: int) -> Any:
            blk_prefix = f"b{blk_idx}"

            def _run_block(z_in: Any) -> Any:
                z_mid = _mps_trimul_block(
                    z_in, pm3, pm_flat, w, f"{blk_prefix}.tm_out",
                    outgoing=True, swap_ab_in=False, eps=eps, has_offset=has_offset,
                    owner=cur_mod, cache=wcache,
                )
                z_mid = _mps_trimul_block(
                    z_mid, pm3, pm_flat, w, f"{blk_prefix}.tm_in",
                    outgoing=False, swap_ab_in=False, eps=eps, has_offset=has_offset,
                    owner=cur_mod, cache=wcache,
                )
                return _mps_transition_block(
                    z_mid, w, f"{blk_prefix}.tz",
                    swiglu=True, eps=eps, has_offset=has_offset,
                    owner=cur_mod, cache=wcache,
                )

            return _run_block

        for _pass in range(n_passes):
            for idx in range(n_blocks):
                z_cur = _torch_checkpoint(
                    _make_frozen_bwd_block(idx),
                    z_cur,
                    use_reentrant=False,
                )
        _record_frozen_bwd_dispatch()
        z_out = z_cur.squeeze(0) if z_sq else z_cur
        if bool(inputs.get("return_none_s_tuple", False)):
            return None, z_out
        return z_out

    # Wave 2 fast path: execute the entire N-block (x n_passes) stack inside
    # ONE borrowed MTLComputeCommandEncoder via pairformer_stack_fwd.
    if ext is not None and hasattr(ext, "pairformer_stack_fwd"):
        packed = _try_pack_pairformer_stack_weights(
            w,
            n_blocks=n_blocks,
            c_z=int(z_cur.shape[-1]),
            c_s=int(s_cur.shape[-1]) if (has_single and s_cur is not None) else 0,
            h_tri=0 if skip_ta else h_tri,
            d_tri=0 if skip_ta else d_tri,
            h_s=h_s if has_single else 0,
            d_s=d_s if has_single else 0,
            skip_tm=skip_tm,
            skip_ta=skip_ta,
            has_single=has_single,
            swiglu=swiglu,
            has_offset=has_offset,
            precomp_bias=precomp_bias,
            swap_ab_in=swap_ab_in,
            end_no_t=end_no_t,
            device=z_cur.device,
            dtype=z_cur.dtype,
            owner=cur_mod,
            cache=wcache,
        )
        if packed is not None:
            flat_weights, c_m_val, h_z_ff_val, h_s_ff_val = packed
            pf_flags = 0
            if has_single:
                pf_flags |= PF_FLAG_HAS_SINGLE
            if pm3 is not None:
                pf_flags |= PF_FLAG_HAS_PAIR_MASK
            if sm2 is not None:
                pf_flags |= PF_FLAG_HAS_SEQ_MASK
            if not swiglu:
                pf_flags |= PF_FLAG_TRANS_IS_RELU | PF_FLAG_SINGLE_IS_RELU
            if has_offset:
                pf_flags |= PF_FLAG_PAIR_LN_HAS_BIAS
            if not skip_ta and end_no_t:
                pf_flags |= PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE
            z_res, s_res = ext.pairformer_stack_fwd(
                z_cur,
                s_cur if has_single else None,
                pm3.contiguous() if pm3 is not None else None,
                sm2.contiguous() if sm2 is not None else None,
                flat_weights,
                n_blocks,
                n_passes,
                c_m_val,
                0 if skip_ta else h_tri,
                0 if skip_ta else d_tri,
                h_z_ff_val,
                h_s if has_single else 0,
                d_s if has_single else 0,
                h_s_ff_val if has_single else 0,
                pf_flags,
                eps,
            )
            z_out = z_res.squeeze(0) if z_sq else z_res
            if has_single and s_res is not None:
                s_out = s_res.squeeze(0) if s_sq else s_res
                return s_out, z_out
            if bool(inputs.get("return_none_s_tuple", False)):
                return None, z_out
            return z_out

    # Per-op fallback does not handle multi-pass esmfold2 directly.
    if kind == "esmfold2" and n_passes > 1:
        return None
    if has_single and not precomp_bias:
        for idx in range(n_blocks):
            ap_k = f"b{idx}.apb"
            has_ln_z_t = isinstance(w.get(f"{ap_k}.ln_z.w"), torch.Tensor) or isinstance(
                w.get(f"{ap_k}.ln_z.b"), torch.Tensor
            )
            if not has_ln_z_t and _inspect_owner_apb_has_z_ln(cur_mod, idx) is not True:
                return None

    for idx in range(n_blocks):
        p = f"b{idx}"
        if not skip_tm:
            z_cur = _mps_trimul_block(
                z_cur, pm3, pm_flat, w, f"{p}.tm_out",
                outgoing=True, swap_ab_in=False, eps=eps, has_offset=has_offset,
                owner=cur_mod, cache=wcache,
            )
            z_cur = _mps_trimul_block(
                z_cur, pm3, pm_flat, w, f"{p}.tm_in",
                outgoing=False, swap_ab_in=swap_ab_in, eps=eps, has_offset=has_offset,
                owner=cur_mod, cache=wcache,
            )
        if not skip_ta:
            z_cur = _mps_triattn_block(
                z_cur, pm3, w, f"{p}.ta_start",
                ending=False, end_bias_no_transpose=False,
                h_tri=h_tri, d_tri=d_tri, eps=eps, has_offset=has_offset,
                owner=cur_mod, cache=wcache,
            )
            z_cur = _mps_triattn_block(
                z_cur, pm3, w, f"{p}.ta_end",
                ending=True, end_bias_no_transpose=end_no_t,
                h_tri=h_tri, d_tri=d_tri, eps=eps, has_offset=has_offset,
                owner=cur_mod, cache=wcache,
            )
        z_cur = _mps_transition_block(
            z_cur, w, f"{p}.tz", swiglu=swiglu, eps=eps, has_offset=has_offset,
            owner=cur_mod, cache=wcache,
        )
        if has_single and s_cur is not None:
            s_cur = _mps_apb_block(
                s_cur, z_cur, sm2, w, f"{p}.apb",
                h_s=h_s, d_s=d_s, eps=eps, has_offset=has_offset,
                attn_mask_bias=attn_mask_bias, precomputed_bias=precomp_bias,
                extra_single_attn_bias=extra_bias,
                owner=cur_mod, cache=wcache,
            )
            s_cur = _mps_transition_block(
                s_cur, w, f"{p}.ts", swiglu=swiglu, eps=eps, has_offset=has_offset,
                owner=cur_mod, cache=wcache,
            )

    z_out = z_cur.squeeze(0) if z_sq else z_cur
    if has_single and s_cur is not None:
        s_out = s_cur.squeeze(0) if s_sq else s_cur
        return s_out, z_out
    if bool(inputs.get("return_none_s_tuple", False)):
        return None, z_out
    return z_out


def dispatch_plugin_pair_stack(
    kind: str,
    cur_mod: Any,
    inputs: dict[str, Any],
    *,
    weights: dict[str, Any] | None,
    n_blocks: int,
    op_flags: int = 0,
    h_tri: int = 0,
    d_tri: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    eps: float = 1e-5,
    norm_has_offset: bool = True,
    attn_mask_bias: float = -1e9,
    trans_kind: str = "",
    tri_in_swap_ab: bool = False,
    end_bias_no_transpose: bool = False,
    weight_cache: MpsWeightCache | None = None,
    allow_frozen_input_grad: bool = False,
) -> Any | None:
    """Shared fail-open MPS dispatch helper for structure plugins (Pairformer / Pair-Only / ESMFold2).

    Returns ``None`` cleanly on non-MPS, disabled env, training/grad, ineligible
    backend, memory limit exceeded, or unsupported dialect/op. When
    ``allow_frozen_input_grad=True``, permits frozen-weight ``esmfold2`` and
    ``pair_only`` stacks with ``z.requires_grad=True`` strictly through native
    ``trimul_full``/``trimul_bwd`` + ``pair_swiglu``/``pair_swiglu_bwd``
    wrapped in activation checkpointing.
    """
    import types
    import torch
    from ariax_formers.core import backends as afm_backends

    if afm_env.is_disabled():
        return None
    grad_enabled = torch.is_grad_enabled()
    if getattr(cur_mod, "training", False):
        if allow_frozen_input_grad and grad_enabled:
            _record_frozen_bwd_decline("training_mode")
        return None
    if grad_enabled and not allow_frozen_input_grad:
        return None
    z = inputs.get("z")
    if not isinstance(z, torch.Tensor) or z.device.type != "mps":
        return None
    if z.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return None
    mps_opt_in = _mps_auto_build_allowed(afm_backend)
    if not afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in):
        return None
    pair_mask_in = inputs.get("pair_mask")
    if pair_mask_in is not None and not _is_binary_mask_tensor(pair_mask_in):
        return None
    seq_mask_in = inputs.get("seq_mask")
    if seq_mask_in is not None and not _is_binary_mask_tensor(seq_mask_in):
        return None
    k = str(kind).strip().lower()
    ext = _get_ext(require=False, auto_build=mps_opt_in)
    frozen_bwd_active = False
    if grad_enabled and allow_frozen_input_grad:
        skip_tm = bool(int(op_flags) & _OP_SKIP_TRIMUL)
        skip_ta = bool(int(op_flags) & _OP_SKIP_TRIATTN)
        swiglu = bool(int(op_flags) & _OP_TRANS_SWIGLU) or str(trans_kind).lower() == "swiglu"
        swap_ab_in = bool(int(op_flags) & _OP_TRIMUL_IN_SWAP_AB) or bool(tri_in_swap_ab)
        w_chk = _extract_stack_weights(None, cur_mod, inputs, weights)
        if not w_chk:
            _record_frozen_bwd_decline("missing_weights")
            return None
        frozen_bwd_active = _can_use_mps_frozen_bwd_pair_stack(
            allow_frozen_input_grad=True,
            cur_mod=cur_mod,
            kind=k,
            z=z,
            pair_mask=pair_mask_in,
            ext=ext,
            skip_ta=skip_ta,
            skip_tm=skip_tm,
            swiglu=swiglu,
            has_single=(k == "pairformer"),
            swap_ab_in=swap_ab_in,
            n_blocks=int(n_blocks),
            weights=w_chk,
        )
        if not frozen_bwd_active:
            return None
    if ext is not None:
        z_bytes = int(z.numel()) * max(int(z.element_size()), 2)
        if frozen_bwd_active:
            n_passes = max(1, int(inputs.get("_n_passes", 1))) if k == "esmfold2" else 1
            est_bytes = max(z_bytes * 8, z_bytes * (int(n_blocks) * n_passes + 6))
        else:
            est_bytes = z_bytes * 8
        try:
            mem = check_memory_fit(est_bytes)
            if isinstance(mem, dict) and not bool(mem.get("fits", True)):
                if frozen_bwd_active:
                    _record_frozen_bwd_decline("memory_limit")
                return None
        except Exception:
            if frozen_bwd_active:
                _record_frozen_bwd_decline("memory_check_failed")
            return None
    fake_desc = types.SimpleNamespace(
        arch=types.SimpleNamespace(
            op_flags=int(op_flags),
            n_blocks=int(n_blocks),
            H_tri=int(h_tri),
            D_tri=int(d_tri),
            H_s=int(h_s),
            D_s=int(d_s),
            eps=float(eps),
            norm_has_offset=bool(norm_has_offset),
            attn_mask_bias=float(attn_mask_bias),
            trans_kind=str(trans_kind),
            tri_in_swap_ab=bool(tri_in_swap_ab),
            end_bias_no_transpose=bool(end_bias_no_transpose),
        )
    )
    try:
        return _dispatch_coarse_stack(
            fake_desc,
            k,
            cur_mod,
            inputs,
            state=None,
            weights=weights,
            weight_cache=weight_cache,
            _masks_validated=True,
            allow_frozen_input_grad=allow_frozen_input_grad,
        )
    except Exception:
        return None


def dispatch_converted_module(
    desc: Any,
    kind: str,
    cur_mod: Any,
    inputs: dict[str, Any],
    *,
    state: Any | None = None,
    weights: dict[str, Any] | None = None,
    auto_build: bool | None = None,
    allow_frozen_input_grad: bool = False,
) -> Any | None:
    """Route supported converted inference modules to verified Metal MPS kernels.

    Supports leaf ops (``trimul_in``, ``trimul_out``, ``triattn``, ``pair_swiglu``,
    ``esmc_attn``) as well as coarse converted stacks (``pairformer``, ``pair_only``,
    ``esmfold2``) when canonical block weights are provided via *state* or *weights*.

    Returns ``None`` (clean fail-open to stock PyTorch MPS) whenever the module
    kind/dialect/inputs are not directly matched by a verified native Metal op.
    """
    if afm_env.is_disabled():
        return None
    if getattr(cur_mod, "training", False):
        if allow_frozen_input_grad:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.is_grad_enabled():
                _record_frozen_bwd_decline("training_mode")
        return None
    eff_auto_build = _is_mps_opted_in() if auto_build is None else bool(auto_build)
    if _get_ext(require=False, auto_build=eff_auto_build) is None:
        if allow_frozen_input_grad:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.is_grad_enabled():
                _record_frozen_bwd_decline("ext_missing")
        return None
    import torch

    k = str(kind or "").strip().lower()
    if torch.is_grad_enabled() and not (allow_frozen_input_grad and k in ("pairformer", "pair_only", "esmfold2")):
        if allow_frozen_input_grad:
            _record_frozen_bwd_decline("unsupported_kind")
        return None

    if k in ("pairformer", "pair_only", "esmfold2"):
        return _dispatch_coarse_stack(
            desc,
            k,
            cur_mod,
            inputs,
            state=state,
            weights=weights,
            allow_frozen_input_grad=allow_frozen_input_grad,
        )
    if k in ("pair_swiglu", "pair_transition", "swiglu"):
        x = inputs.get("x") if inputs.get("x") is not None else inputs.get("z")
        w_gate = inputs.get("w_gate", getattr(getattr(cur_mod, "w_gate", None), "weight", None))
        w_value = inputs.get("w_value", getattr(getattr(cur_mod, "w_value", None), "weight", None))
        w_down = inputs.get("w_down", getattr(getattr(cur_mod, "w_down", None), "weight", None))
        if (
            isinstance(x, torch.Tensor)
            and x.device.type == "mps"
            and x.shape[-1] <= 4096
            and all(isinstance(w, torch.Tensor) for w in (w_gate, w_value, w_down))
            and w_gate.shape[0] <= 16384
        ):
            return pair_swiglu(
                x,
                w_gate,
                w_value,
                w_down,
                ln_gamma=inputs.get("ln_gamma"),
                ln_beta=inputs.get("ln_beta"),
                b_down=inputs.get("b_down"),
                residual=inputs.get("residual"),
                eps=float(inputs.get("eps", 1e-5)),
            )
        return None

    if k in ("triattn", "triangle_attention"):
        q, k_t, v = inputs.get("q"), inputs.get("k"), inputs.get("v")
        if all(isinstance(t, torch.Tensor) and t.device.type == "mps" for t in (q, k_t, v)):
            out, _lse = triattn_fwd(
                q,
                k_t,
                v,
                pair_bias=inputs.get("pair_bias"),
                mask=inputs.get("mask"),
                gate=inputs.get("gate"),
                is_ending=bool(inputs.get("is_ending", False)),
                bias_bhlh=bool(inputs.get("bias_bhlh", False)),
                bias_transpose=bool(inputs.get("bias_transpose", False)),
                scale=float(inputs.get("scale", 0.0)),
            )
            return out
        return None

    if k == "esmc_attn":
        q, k_t, v = inputs.get("q"), inputs.get("k"), inputs.get("v")
        if all(isinstance(t, torch.Tensor) and t.device.type == "mps" for t in (q, k_t, v)):
            out, _lse = esmc_attn(
                q,
                k_t,
                v,
                q_norm_gamma=inputs.get("q_norm_gamma"),
                k_norm_gamma=inputs.get("k_norm_gamma"),
                q_norm_beta=inputs.get("q_norm_beta"),
                k_norm_beta=inputs.get("k_norm_beta"),
                key_mask_u8=inputs.get("key_mask_u8"),
                seq_id_i32=inputs.get("seq_id_i32"),
                norm_kind=int(inputs.get("norm_kind", NORM_NONE)),
                use_rope=bool(inputs.get("use_rope", False)),
                rope_interleaved=bool(inputs.get("rope_interleaved", False)),
                causal=bool(inputs.get("causal", False)),
                scale=float(inputs.get("scale", 0.0)),
                rope_base=float(inputs.get("rope_base", 10000.0)),
                eps=float(inputs.get("eps", 1e-5)),
            )
            return out
        return None

    if k == "trimul_in":
        return trimul_in_gate(**{key: val for key, val in inputs.items() if key in (
            "z", "ln_gamma", "ln_beta", "w_a", "b_a", "w_ga", "b_ga",
            "w_b", "b_b", "w_gb", "b_gb", "a_proj", "ga_proj", "b_proj",
            "gb_proj", "mask", "write_xnorm", "eps",
        )})

    if k == "trimul_out":
        if all(inputs.get(req) is not None for req in ("c_in", "ln_gamma", "ln_beta", "g_out")):
            return trimul_out_gate(
                inputs["c_in"],
                inputs["ln_gamma"],
                inputs["ln_beta"],
                inputs["g_out"],
                w_out=inputs.get("w_out"),
                b_out=inputs.get("b_out"),
                residual=inputs.get("residual"),
                eps=float(inputs.get("eps", 1e-5)),
            )
        return None

    return None


# ---------------------------------------------------------------------------
# Wave 3C: MSA Module, Template Pair Stack, Diffusion, Atom Window, Horn, EDM
# ---------------------------------------------------------------------------

OPM_FLAG_HAS_MSA_MASK = 1 << 0
OPM_FLAG_HAS_PAIR_MASK = 1 << 1
OPM_FLAG_HAS_LN = 1 << 2
OPM_FLAG_HAS_LN_BIAS = 1 << 3
OPM_FLAG_HAS_BA = 1 << 4
OPM_FLAG_HAS_BB = 1 << 5
OPM_FLAG_HAS_BOUT = 1 << 6
OPM_FLAG_BIAS_AFTER_MEAN = 1 << 7
OPM_FLAG_ADD_RESIDUAL = 1 << 8

PWA_FLAG_HAS_SEQ_MASK = 1 << 0
PWA_FLAG_HAS_PAIR_MASK = 1 << 1
PWA_FLAG_HAS_Z_LN = 1 << 2
PWA_FLAG_HAS_Z_LN_BIAS = 1 << 3
PWA_FLAG_HAS_M_LN = 1 << 4
PWA_FLAG_HAS_M_LN_BIAS = 1 << 5
PWA_FLAG_HAS_BO = 1 << 6
PWA_FLAG_ADD_RESIDUAL = 1 << 7

MSA_STACK_FLAG_HAS_MSA_MASK = 1 << 0
MSA_STACK_FLAG_HAS_PAIR_MASK = 1 << 1
MSA_STACK_FLAG_HAS_SEQ_MASK = 1 << 2
MSA_STACK_FLAG_OPM_AFTER_PWA = 1 << 3
MSA_STACK_FLAG_SKIP_LAST_MSA = 1 << 4
MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN = 1 << 5
MSA_STACK_FLAG_PAIR_TRANS_RELU = 1 << 6
MSA_STACK_FLAG_MSA_TRANS_RELU = 1 << 7
MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 8

TMPL_FLAG_HAS_PAIR_MASK = 1 << 0
TMPL_FLAG_TA_FIRST = 1 << 1
TMPL_FLAG_SWIGLU = 1 << 2
TMPL_FLAG_NO_TAIL = 1 << 3
TMPL_FLAG_HAS_OUT_LN = 1 << 4
TMPL_FLAG_HAS_OUT_LN_BIAS = 1 << 5
TMPL_FLAG_HAS_TMPL_MASK = 1 << 6
TMPL_FLAG_HAS_OUT_BIAS = 1 << 7

ADALN_FLAG_PREPROJECTED = 1 << 0
ADALN_FLAG_HAS_S_LN = 1 << 1
ADALN_FLAG_HAS_S_LN_BIAS = 1 << 2
ADALN_FLAG_HAS_B_S = 1 << 3
ADALN_FLAG_HAS_B_B = 1 << 4
ADALN_FLAG_SCALE_SIGMOID = 1 << 5

CTRANS_FLAG_ADD_RESIDUAL = 1 << 0
CTRANS_FLAG_HAS_S_LN = 1 << 1
CTRANS_FLAG_HAS_S_LN_BIAS = 1 << 2
CTRANS_FLAG_HAS_B_S = 1 << 3
CTRANS_FLAG_HAS_B_B = 1 << 4
CTRANS_FLAG_HAS_B_OUT_GATE = 1 << 5
CTRANS_FLAG_HAS_B_DOWN = 1 << 6

AWATTN_FLAG_SLIDING_WINDOW = 1 << 0
AWATTN_FLAG_HAS_BIAS = 1 << 1
AWATTN_FLAG_BIAS_BHQK = 1 << 2
AWATTN_FLAG_HAS_MASK = 1 << 3
AWATTN_FLAG_HAS_GATE = 1 << 4
AWATTN_FLAG_WRITE_LSE = 1 << 5

DTRANS_FLAG_HAS_Z = 1 << 0
DTRANS_FLAG_HAS_HOISTED_BIAS = 1 << 1
DTRANS_FLAG_BIAS_BHLL = 1 << 2
DTRANS_FLAG_HAS_SEQ_MASK = 1 << 3

EDM_FLAG_HAS_SCHED_BUF = 1 << 0
EDM_FLAG_USE_THREEFRY = 1 << 1
EDM_FLAG_DO_PRE_SCALE = 1 << 2
EDM_FLAG_DO_POST_SCALE = 1 << 3
EDM_FLAG_DO_EULER_STEP = 1 << 4
EDM_FLAG_HEUN_CORRECT = 1 << 5
EDM_FLAG_GAMMA_ON_NEXT = 1 << 6
EDM_FLAG_WRITE_T_HAT = 1 << 7

_MSA_WEIGHTS_PER_BLOCK = 69
_TMPL_WEIGHTS_PER_BLOCK = 45
_DIFF_WEIGHTS_PER_BLOCK = 30


def _any_tensor_requires_grad(*items: Any) -> bool:
    import torch

    if not torch.is_grad_enabled():
        return False
    for item in items:
        if isinstance(item, torch.Tensor):
            if bool(item.requires_grad):
                return True
        elif isinstance(item, (list, tuple)):
            for sub in item:
                if isinstance(sub, torch.Tensor) and bool(sub.requires_grad):
                    return True
        elif isinstance(item, dict):
            for sub in item.values():
                if isinstance(sub, torch.Tensor) and bool(sub.requires_grad):
                    return True
    return False


def _mod_has_trainable_params(mod: Any) -> bool:
    import torch

    if mod is None or not torch.is_grad_enabled():
        return False
    params_fn = getattr(mod, "parameters", None)
    if not callable(params_fn):
        return False
    try:
        return any(bool(getattr(p, "requires_grad", False)) for p in params_fn())
    except Exception:
        return True


def _check_mps_mem_fit(est_bytes: int) -> bool:
    if est_bytes <= 0:
        return True
    try:
        mem = check_memory_fit(est_bytes)
        if isinstance(mem, dict) and not bool(mem.get("fits", True)):
            return False
    except Exception:
        return False
    return True


def _opm_ref(
    m: Any,
    ln_g: Any | None,
    ln_b: Any | None,
    w_a: Any,
    b_a: Any | None,
    w_b: Any,
    b_b: Any | None,
    w_out: Any,
    b_out: Any | None,
    msa_mask: Any | None,
    z_in: Any | None,
    eps: float,
    opm_eps: float,
    flags: int,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dt = m.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    eff_opm_eps = opm_eps if opm_eps > 0.0 else 1e-3
    bias_after_mean = bool(flags & OPM_FLAG_BIAS_AFTER_MEAN)
    add_res = bool(flags & OPM_FLAG_ADD_RESIDUAL) or (z_in is not None)

    mf = m.float()
    if msa_mask is not None:
        mm = msa_mask.float()
        valid = mm > 0.0
        mf = torch.where(valid.unsqueeze(-1), mf, torch.zeros_like(mf))
        mm_bin = mm
    else:
        mm_bin = None

    if ln_g is not None:
        mf = F.layer_norm(
            mf,
            (mf.shape[-1],),
            ln_g.float(),
            ln_b.float() if ln_b is not None else None,
            eff_eps,
        )
    a = F.linear(mf, w_a.float(), b_a.float() if b_a is not None else None)
    b = F.linear(mf, w_b.float(), b_b.float() if b_b is not None else None)
    if mm_bin is not None:
        valid_u = (mm_bin > 0.0).unsqueeze(-1)
        a = torch.where(valid_u, a * mm_bin.unsqueeze(-1), torch.zeros_like(a))
        b = torch.where(valid_u, b * mm_bin.unsqueeze(-1), torch.zeros_like(b))
        denom = torch.einsum("bsi,bsj->bij", mm_bin, mm_bin) + eff_opm_eps
    else:
        bsz, s_dim, l_dim, _ = m.shape
        denom = torch.full(
            (bsz, l_dim, l_dim), float(s_dim) + eff_opm_eps, device=m.device, dtype=torch.float32
        )

    outer = torch.einsum("bsic,bsjd->bijcd", a, b).reshape(
        m.shape[0], m.shape[2], m.shape[2], -1
    )
    if bias_after_mean:
        mean_outer = outer / denom.unsqueeze(-1)
        out = F.linear(mean_outer, w_out.float(), b_out.float() if b_out is not None else None)
    else:
        proj = F.linear(outer, w_out.float(), b_out.float() if b_out is not None else None)
        out = proj / denom.unsqueeze(-1)
    if add_res and z_in is not None:
        out = z_in.float() + out
    return out.to(orig_dt)


def opm_fwd(
    m: Any,
    w_a: Any,
    w_b: Any,
    w_out: Any,
    *,
    ln_g: Any | None = None,
    ln_b: Any | None = None,
    b_a: Any | None = None,
    b_b: Any | None = None,
    b_out: Any | None = None,
    msa_mask: Any | None = None,
    z_in: Any | None = None,
    eps: float = 1e-5,
    opm_eps: float = 1e-3,
    flags: int = OPM_FLAG_BIAS_AFTER_MEAN,
    chunk_s: int = 0,
) -> Any:
    """OuterProductMean on Apple Silicon MPS with exact FP32 CPU/autograd fallback."""
    import torch

    if ln_b is not None and ln_g is None:
        raise ValueError("opm_fwd: ln_b requires ln_g")
    need_grad = _any_tensor_requires_grad(m, ln_g, ln_b, w_a, b_a, w_b, b_b, w_out, b_out, z_in)
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and m.device.type == "mps"
        and m.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and (msa_mask is None or _is_binary_mask_tensor(msa_mask))
        and ext is not None
        and hasattr(ext, "opm_fwd")
    )
    if not use_native:
        return _opm_ref(
            m, ln_g, ln_b, w_a, b_a, w_b, b_b, w_out, b_out, msa_mask, z_in,
            float(eps), float(opm_eps), int(flags),
        )
    return ext.opm_fwd(
        m,
        _to_f32_opt(ln_g),
        _to_f32_opt(ln_b),
        w_a,
        b_a,
        w_b,
        b_b,
        w_out,
        b_out,
        _to_f32_opt(msa_mask),
        z_in,
        float(eps),
        float(opm_eps),
        int(flags),
        int(chunk_s),
    )


def _msa_pwa_ref(
    m: Any,
    z: Any,
    m_ln_g: Any | None,
    m_ln_b: Any | None,
    z_ln_g: Any | None,
    z_ln_b: Any | None,
    w_v: Any,
    w_g: Any,
    w_b: Any,
    w_o: Any,
    b_o: Any | None,
    pair_mask: Any | None,
    seq_mask: Any | None,
    eps: float,
    flags: int,
    n_heads: int,
    head_dim: int,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dt = m.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    bsz, s_dim, l_dim, _c_m = (int(x) for x in m.shape)

    zf = z.float()
    if pair_mask is not None:
        zf = torch.where((pair_mask.float() > 0.0).unsqueeze(-1), zf, torch.zeros_like(zf))
    if z_ln_g is not None:
        zf = F.layer_norm(
            zf, (zf.shape[-1],), z_ln_g.float(), z_ln_b.float() if z_ln_b is not None else None, eff_eps
        )
    logits = F.linear(zf, w_b.float()).permute(0, 3, 1, 2)  # [B, H, L, L]
    if seq_mask is not None:
        valid_k = (seq_mask.float() > 0.0).unsqueeze(1).unsqueeze(2)
        logits = logits.masked_fill(~valid_k, float("-inf"))
    if pair_mask is not None:
        valid_p = (pair_mask.float() > 0.0).unsqueeze(1)
        logits = logits.masked_fill(~valid_p, float("-inf"))
    masked_k = torch.isinf(logits) & (logits < 0)
    row_all_masked = masked_k.all(dim=-1)
    safe_logits = torch.where(row_all_masked.unsqueeze(-1), torch.zeros_like(logits), logits)
    attn = torch.softmax(safe_logits, dim=-1)
    attn = torch.where(masked_k | row_all_masked.unsqueeze(-1), torch.zeros_like(attn), attn)

    mf = m.float()
    if seq_mask is not None:
        mf = torch.where((seq_mask.float() > 0.0).unsqueeze(1).unsqueeze(-1), mf, torch.zeros_like(mf))
    if m_ln_g is not None:
        mf = F.layer_norm(
            mf, (mf.shape[-1],), m_ln_g.float(), m_ln_b.float() if m_ln_b is not None else None, eff_eps
        )
    v = F.linear(mf, w_v.float()).reshape(bsz, s_dim, l_dim, n_heads, head_dim)
    g = torch.sigmoid(F.linear(mf, w_g.float()).reshape(bsz, s_dim, l_dim, n_heads, head_dim))
    if seq_mask is not None:
        vk = (seq_mask.float() > 0.0).unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        v = torch.where(vk, v, torch.zeros_like(v))
    out = torch.einsum("bhij,bsjhd->bsihd", attn, v)
    row_all_m = row_all_masked.permute(0, 2, 1).unsqueeze(1).unsqueeze(-1)
    out = torch.where(row_all_m, torch.zeros_like(out), out * g).reshape(bsz, s_dim, l_dim, n_heads * head_dim)
    out = F.linear(out, w_o.float(), b_o.float() if b_o is not None else None)
    if flags & PWA_FLAG_ADD_RESIDUAL:
        out = m.float() + out
    return out.to(orig_dt)


def msa_pwa_fwd(
    m: Any,
    z: Any,
    w_v: Any,
    w_g: Any,
    w_b: Any,
    w_o: Any,
    *,
    m_ln_g: Any | None = None,
    m_ln_b: Any | None = None,
    z_ln_g: Any | None = None,
    z_ln_b: Any | None = None,
    b_o: Any | None = None,
    pair_mask: Any | None = None,
    seq_mask: Any | None = None,
    eps: float = 1e-5,
    flags: int = 0,
    chunk_s: int = 0,
    n_heads: int | None = None,
    head_dim: int | None = None,
) -> Any:
    """AF3 MSA Pair-Weighted Averaging on Apple Silicon MPS with FP32 fallback."""
    import torch

    h_val = int(w_b.shape[0]) if n_heads is None else int(n_heads)
    d_val = (int(w_v.shape[0]) // h_val) if head_dim is None else int(head_dim)
    need_grad = _any_tensor_requires_grad(
        m, z, m_ln_g, m_ln_b, z_ln_g, z_ln_b, w_v, w_g, w_b, w_o, b_o
    )
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and m.device.type == "mps"
        and m.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and (pair_mask is None or _is_binary_mask_tensor(pair_mask))
        and (seq_mask is None or _is_binary_mask_tensor(seq_mask))
        and ext is not None
        and hasattr(ext, "msa_pwa_fwd")
    )
    if not use_native:
        return _msa_pwa_ref(
            m, z, m_ln_g, m_ln_b, z_ln_g, z_ln_b, w_v, w_g, w_b, w_o, b_o,
            pair_mask, seq_mask, float(eps), int(flags), h_val, d_val,
        )
    return ext.msa_pwa_fwd(
        m, z, _to_f32_opt(m_ln_g), _to_f32_opt(m_ln_b), _to_f32_opt(z_ln_g), _to_f32_opt(z_ln_b),
        w_v, w_g, w_b, w_o, b_o, _to_f32_opt(pair_mask), _to_f32_opt(seq_mask),
        float(eps), int(flags), int(chunk_s), h_val, d_val,
    )


def _msa_attn_ref(
    q: Any,
    k: Any,
    v: Any,
    pair_bias: Any | None,
    mask: Any | None,
    gate: Any | None,
    is_col: bool,
    scale: float,
    write_lse: bool,
) -> tuple[Any, Any]:
    import math
    import torch

    orig_dt = q.dtype
    _b, _s, l_dim, h_dim, d_dim = (int(x) for x in q.shape)
    eff_scale = float(scale) if float(scale) != 0.0 else (1.0 / math.sqrt(float(d_dim)))
    qf, kf, vf = q.float(), k.float(), v.float()
    if is_col:
        qt = qf.permute(0, 2, 3, 1, 4)
        kt = kf.permute(0, 2, 3, 1, 4)
        vt = vf.permute(0, 2, 3, 1, 4)
        if mask is not None:
            mk = (mask.float() > 0.0).permute(0, 2, 1).unsqueeze(2)
            kt = torch.where(mk.unsqueeze(-1), kt, torch.zeros_like(kt))
            vt = torch.where(mk.unsqueeze(-1), vt, torch.zeros_like(vt))
        scores = torch.matmul(qt, kt.transpose(-1, -2)) * eff_scale
        if mask is not None:
            mk = (mask.float() > 0.0).permute(0, 2, 1).unsqueeze(2).unsqueeze(-2)
            scores = scores.masked_fill(~mk, float("-inf"))
    else:
        qt = qf.permute(0, 1, 3, 2, 4)
        kt = kf.permute(0, 1, 3, 2, 4)
        vt = vf.permute(0, 1, 3, 2, 4)
        if mask is not None:
            mk = (mask.float() > 0.0).unsqueeze(2)
            kt = torch.where(mk.unsqueeze(-1), kt, torch.zeros_like(kt))
            vt = torch.where(mk.unsqueeze(-1), vt, torch.zeros_like(vt))
        scores = torch.matmul(qt, kt.transpose(-1, -2)) * eff_scale
        if pair_bias is not None:
            pb = pair_bias.float()
            if pb.shape[1] == l_dim and pb.shape[2] == l_dim and pb.shape[3] == h_dim:
                pb = pb.permute(0, 3, 1, 2)
            scores = scores + pb.unsqueeze(1)
        if mask is not None:
            mk = (mask.float() > 0.0).unsqueeze(2).unsqueeze(-2)
            scores = scores.masked_fill(~mk, float("-inf"))
    masked_k = torch.isinf(scores) & (scores < 0)
    row_all_masked = masked_k.all(dim=-1)
    safe_scores = torch.where(row_all_masked.unsqueeze(-1), torch.zeros_like(scores), scores)
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(masked_k | row_all_masked.unsqueeze(-1), torch.zeros_like(probs), probs)
    out_t = torch.matmul(probs, vt)
    if is_col:
        out = out_t.permute(0, 3, 1, 2, 4)
        ram_out = row_all_masked.permute(0, 3, 1, 2)
    else:
        out = out_t.permute(0, 1, 3, 2, 4)
        ram_out = row_all_masked.permute(0, 1, 3, 2)
    out = torch.where(ram_out.unsqueeze(-1), torch.zeros_like(out), out)
    if gate is not None:
        safe_g = torch.where(ram_out.unsqueeze(-1), torch.zeros_like(gate.float()), gate.float())
        out = out * torch.sigmoid(safe_g)
    if write_lse:
        lse = torch.logsumexp(safe_scores, dim=-1)
        lse = torch.where(row_all_masked, torch.full_like(lse, float("-inf")), lse)
        lse_out = (lse.permute(0, 3, 1, 2) if is_col else lse.permute(0, 1, 3, 2)).contiguous()
    else:
        lse_out = torch.empty((0,), device=q.device, dtype=torch.float32)
    return out.to(orig_dt), lse_out


def msa_attn_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    pair_bias: Any | None = None,
    mask: Any | None = None,
    gate: Any | None = None,
    is_col: bool = False,
    scale: float = 0.0,
    write_lse: bool = False,
) -> tuple[Any, Any]:
    """AF2 MSA Row/Column Flash attention on Apple Silicon MPS with FP32 fallback."""
    import torch

    h_dim, d_dim = int(q.shape[-2]), int(q.shape[-1])
    need_grad = _any_tensor_requires_grad(q, k, v, pair_bias, gate)
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and q.device.type == "mps"
        and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and 1 <= h_dim <= 32
        and 1 <= d_dim <= 128
        and (mask is None or _is_binary_mask_tensor(mask))
        and not (is_col and pair_bias is not None)
        and ext is not None
        and hasattr(ext, "msa_attn_fwd")
    )
    if not use_native:
        return _msa_attn_ref(q, k, v, pair_bias, mask, gate, bool(is_col), float(scale), bool(write_lse))
    return ext.msa_attn_fwd(
        q, k, v, pair_bias, _to_f32_opt(mask), gate, bool(is_col), float(scale), bool(write_lse)
    )


def _trimul_from_slots_ref(
    z: Any, mask: Any | None, slots: list[Any | None], is_incoming: bool, eps: float
) -> Any:
    ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb, ln_out_g, ln_out_b, w_out, w_g = slots
    return _trimul_full_ref(
        z, mask, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb,
        ln_out_g, ln_out_b, w_out, w_g, z, is_incoming, eps, eps,
    )


def _triattn_from_slots_ref(
    z: Any, mask: Any | None, slots: list[Any | None], is_ending: bool,
    h_ta: int, d_ta: int, eps: float,
    *,
    end_bias_no_transpose: bool = False,
) -> Any:
    import math
    import torch.nn.functional as F

    ln_g, ln_b, w_q, w_k, w_v, w_g, w_b, w_o, b_o = slots
    orig_dt = z.dtype
    bsz, l_dim, _l2, c_z = (int(x) for x in z.shape)
    zf = z.float()
    zn = F.layer_norm(zf, (c_z,), ln_g.float(), ln_b.float() if ln_b is not None else None, eps)
    q = F.linear(zn, w_q.float()).reshape(bsz, l_dim, l_dim, h_ta, d_ta)
    k = F.linear(zn, w_k.float()).reshape(bsz, l_dim, l_dim, h_ta, d_ta)
    v = F.linear(zn, w_v.float()).reshape(bsz, l_dim, l_dim, h_ta, d_ta)
    g = F.linear(zn, w_g.float()).reshape(bsz, l_dim, l_dim, h_ta, d_ta)
    bias = F.linear(zn, w_b.float())
    attn_out, _ = _triattn_ref_with_lse(
        q, k, v, bias, mask, g, is_ending, False,
        bool(is_ending and not end_bias_no_transpose),
        1.0 / math.sqrt(float(d_ta)), write_lse=False,
    )
    proj = F.linear(
        attn_out.float().reshape(bsz, l_dim, l_dim, h_ta * d_ta),
        w_o.float(),
        b_o.float() if b_o is not None else None,
    )
    return (zf + proj).to(orig_dt)


def _transition_from_slots_ref(x: Any, slots: list[Any | None], is_relu: bool, eps: float) -> Any:
    ln_g, ln_b, wg_or_1, w_val, b_1, wd_or_2, bd_or_2 = slots
    if is_relu:
        return _pair_relu_ref(x, ln_g, ln_b, wg_or_1, b_1, wd_or_2, bd_or_2, x, eps)
    return _pair_swiglu_ref(x, ln_g, ln_b, wg_or_1, w_val, wd_or_2, bd_or_2, x, eps)


def _msa_stack_ref(
    m: Any,
    z: Any,
    msa_mask: Any | None,
    pair_mask: Any | None,
    seq_mask: Any | None,
    flat_weights: list[Any | None],
    n_blocks: int,
    h_pwa: int,
    d_pwa: int,
    h_ta: int,
    d_ta: int,
    flags: int,
    eps: float,
    opm_eps: float,
) -> tuple[Any, Any]:
    eff_eps = eps if eps > 0.0 else 1e-5
    eff_opm_eps = opm_eps if opm_eps > 0.0 else 1e-3
    opm_after_pwa = bool(flags & MSA_STACK_FLAG_OPM_AFTER_PWA)
    skip_last_msa = bool(flags & MSA_STACK_FLAG_SKIP_LAST_MSA)
    opm_flags = OPM_FLAG_ADD_RESIDUAL | (
        OPM_FLAG_BIAS_AFTER_MEAN if (flags & MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN) else 0
    )
    pair_relu = bool(flags & MSA_STACK_FLAG_PAIR_TRANS_RELU)
    msa_relu = bool(flags & MSA_STACK_FLAG_MSA_TRANS_RELU)
    end_no_t = bool(flags & MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE)

    m_cur, z_cur = m, z
    for bi in range(n_blocks):
        base = bi * _MSA_WEIGHTS_PER_BLOCK
        opm_s = flat_weights[base : base + 8]
        pwa_s = flat_weights[base + 8 : base + 17]
        mt_s = flat_weights[base + 17 : base + 24]
        tm_out_s = flat_weights[base + 24 : base + 34]
        tm_in_s = flat_weights[base + 34 : base + 44]
        ta_st_s = flat_weights[base + 44 : base + 53]
        ta_en_s = flat_weights[base + 53 : base + 62]
        pt_s = flat_weights[base + 62 : base + 69]

        def _do_opm() -> None:
            nonlocal z_cur
            z_cur = _opm_ref(
                m_cur, opm_s[0], opm_s[1], opm_s[2], opm_s[3], opm_s[4], opm_s[5],
                opm_s[6], opm_s[7], msa_mask, z_cur, eff_eps, eff_opm_eps, opm_flags,
            )

        def _do_msa() -> None:
            nonlocal m_cur
            m_cur = _msa_pwa_ref(
                m_cur, z_cur, pwa_s[3], pwa_s[4], pwa_s[0], pwa_s[1],
                pwa_s[5], pwa_s[6], pwa_s[2], pwa_s[7], pwa_s[8],
                pair_mask, seq_mask, eff_eps, PWA_FLAG_ADD_RESIDUAL, h_pwa, d_pwa,
            )
            m_cur = _transition_from_slots_ref(m_cur, mt_s, msa_relu, eff_eps)

        if skip_last_msa and (bi + 1 == n_blocks):
            _do_opm()
        elif opm_after_pwa:
            _do_msa()
            _do_opm()
        else:
            _do_opm()
            _do_msa()

        z_cur = _trimul_from_slots_ref(z_cur, pair_mask, tm_out_s, False, eff_eps)
        z_cur = _trimul_from_slots_ref(z_cur, pair_mask, tm_in_s, True, eff_eps)
        if h_ta > 0 and d_ta > 0:
            z_cur = _triattn_from_slots_ref(
                z_cur, pair_mask, ta_st_s, False, h_ta, d_ta, eff_eps,
                end_bias_no_transpose=False,
            )
            z_cur = _triattn_from_slots_ref(
                z_cur, pair_mask, ta_en_s, True, h_ta, d_ta, eff_eps,
                end_bias_no_transpose=end_no_t,
            )
        z_cur = _transition_from_slots_ref(z_cur, pt_s, pair_relu, eff_eps)
    return m_cur, z_cur


def msa_stack_fwd(
    m: Any,
    z: Any,
    flat_weights: list[Any | None],
    *,
    msa_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_mask: Any | None = None,
    n_blocks: int,
    c_o: int,
    h_pwa: int,
    d_pwa: int,
    h_m_ff: int,
    c_m_tm: int,
    h_ta: int,
    d_ta: int,
    h_z_ff: int,
    flags: int = 0,
    end_bias_no_transpose: bool = False,
    eps: float = 1e-5,
    opm_eps: float = 1e-3,
    chunk_s: int = 0,
) -> tuple[Any, Any]:
    """Single-encoder N-block AF3 MsaModule stack on MPS with FP32 fallback."""
    import torch

    eff_flags = int(flags)
    if end_bias_no_transpose and int(h_ta) > 0 and int(d_ta) > 0:
        eff_flags |= MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE
    need_grad = _any_tensor_requires_grad(m, z, flat_weights)
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and m.device.type == "mps"
        and m.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and (msa_mask is None or _is_binary_mask_tensor(msa_mask))
        and (pair_mask is None or _is_binary_mask_tensor(pair_mask))
        and (seq_mask is None or _is_binary_mask_tensor(seq_mask))
        and ext is not None
        and hasattr(ext, "msa_stack_fwd")
    )
    if not use_native:
        return _msa_stack_ref(
            m, z, msa_mask, pair_mask, seq_mask, list(flat_weights),
            int(n_blocks), int(h_pwa), int(d_pwa), int(h_ta), int(d_ta),
            eff_flags, float(eps), float(opm_eps),
        )
    return ext.msa_stack_fwd(
        m, z, _to_f32_opt(msa_mask), _to_f32_opt(pair_mask), _to_f32_opt(seq_mask),
        list(flat_weights), int(n_blocks), int(c_o), int(h_pwa), int(d_pwa),
        int(h_m_ff), int(c_m_tm), int(h_ta), int(d_ta), int(h_z_ff),
        eff_flags, float(eps), float(opm_eps), int(chunk_s),
    )


def _template_stack_ref(
    tmpl: Any,
    pair_mask: Any | None,
    tmpl_mask: Any | None,
    flat_weights: list[Any | None],
    out_ln_g: Any | None,
    out_ln_b: Any | None,
    tail_w: Any | None,
    tail_b: Any | None,
    n_blocks: int,
    h_ta: int,
    d_ta: int,
    flags: int,
    eps: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dt = tmpl.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    ta_first = bool(flags & TMPL_FLAG_TA_FIRST)
    is_swiglu = bool(flags & TMPL_FLAG_SWIGLU)
    no_tail = bool(flags & TMPL_FLAG_NO_TAIL)
    bsz, n_tmpl, l_dim, _l2, c_t = (int(x) for x in tmpl.shape)

    outs_per_t = []
    for b in range(bsz):
        pm_b = pair_mask[b : b + 1] if pair_mask is not None else None
        t_list = []
        for t_idx in range(n_tmpl):
            cur = tmpl[b : b + 1, t_idx]
            for bi in range(n_blocks):
                base = bi * _TMPL_WEIGHTS_PER_BLOCK
                tm_out_s = flat_weights[base : base + 10]
                tm_in_s = flat_weights[base + 10 : base + 20]
                ta_st_s = flat_weights[base + 20 : base + 29]
                ta_en_s = flat_weights[base + 29 : base + 38]
                pt_s = flat_weights[base + 38 : base + 45]

                def _tms() -> None:
                    nonlocal cur
                    cur = _trimul_from_slots_ref(cur, pm_b, tm_out_s, False, eff_eps)
                    cur = _trimul_from_slots_ref(cur, pm_b, tm_in_s, True, eff_eps)

                def _tas() -> None:
                    nonlocal cur
                    if h_ta > 0 and d_ta > 0:
                        cur = _triattn_from_slots_ref(cur, pm_b, ta_st_s, False, h_ta, d_ta, eff_eps)
                        cur = _triattn_from_slots_ref(cur, pm_b, ta_en_s, True, h_ta, d_ta, eff_eps)

                if ta_first:
                    _tas()
                    _tms()
                else:
                    _tms()
                    _tas()
                cur = _transition_from_slots_ref(cur, pt_s, not is_swiglu, eff_eps)
            t_list.append(cur[0])
        stacked = torch.stack(t_list, dim=0)
        if no_tail:
            outs_per_t.append(stacked)
        else:
            st_f = stacked.float()
            if out_ln_g is not None:
                st_f = F.layer_norm(
                    st_f, (c_t,), out_ln_g.float(), out_ln_b.float() if out_ln_b is not None else None, eff_eps
                )
            if tmpl_mask is not None:
                tm_b = (tmpl_mask[b].float() > 0.0).view(n_tmpl, 1, 1, 1)
                st_f = torch.where(tm_b, st_f, torch.zeros_like(st_f))
                valid_sum = tm_b.float().sum(dim=0)
            else:
                valid_sum = None
            if pm_b is not None:
                pm_v = (pm_b[0].float() > 0.0).view(1, l_dim, l_dim, 1)
                st_f = torch.where(pm_v, st_f, torch.zeros_like(st_f))
            acc = st_f.sum(dim=0)
            if valid_sum is not None:
                avg = torch.where(
                    valid_sum > 0.0,
                    acc / valid_sum.clamp_min(1e-12),
                    torch.zeros_like(acc),
                )
            else:
                avg = acc / float(max(n_tmpl, 1))
            avg_relu = F.relu(avg)
            z_b = F.linear(avg_relu, tail_w.float(), tail_b.float() if tail_b is not None else None)
            outs_per_t.append(z_b)
    return torch.stack(outs_per_t, dim=0).to(orig_dt)


def template_stack_fwd(
    tmpl: Any,
    flat_weights: list[Any | None],
    *,
    pair_mask: Any | None = None,
    tmpl_mask: Any | None = None,
    out_ln_g: Any | None = None,
    out_ln_b: Any | None = None,
    tail_w: Any | None = None,
    tail_b: Any | None = None,
    n_blocks: int,
    c_m_tm: int,
    h_ta: int,
    d_ta: int,
    h_pt_ff: int,
    c_z_out: int = 0,
    flags: int = 0,
    eps: float = 1e-5,
) -> Any:
    """Single-encoder TemplatePairStack on Apple Silicon MPS with FP32 fallback."""
    import torch

    need_grad = _any_tensor_requires_grad(tmpl, flat_weights, out_ln_g, out_ln_b, tail_w, tail_b)
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and tmpl.device.type == "mps"
        and tmpl.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and (pair_mask is None or _is_binary_mask_tensor(pair_mask))
        and (tmpl_mask is None or _is_binary_mask_tensor(tmpl_mask))
        and ext is not None
        and hasattr(ext, "template_stack_fwd")
    )
    if not use_native:
        return _template_stack_ref(
            tmpl, pair_mask, tmpl_mask, list(flat_weights), out_ln_g, out_ln_b,
            tail_w, tail_b, int(n_blocks), int(h_ta), int(d_ta), int(flags), float(eps),
        )
    return ext.template_stack_fwd(
        tmpl, _to_f32_opt(pair_mask), _to_f32_opt(tmpl_mask), list(flat_weights),
        _to_f32_opt(out_ln_g), _to_f32_opt(out_ln_b), tail_w, tail_b,
        int(n_blocks), int(c_m_tm), int(h_ta), int(d_ta), int(h_pt_ff),
        int(c_z_out), int(flags), float(eps),
    )


def _adaln_ref(
    x: Any,
    s_cond: Any | None,
    s_ln_g: Any | None,
    s_ln_b: Any | None,
    w_s: Any | None,
    b_s: Any | None,
    w_b: Any | None,
    b_b: Any | None,
    scale_in: Any | None,
    shift_in: Any | None,
    eps: float,
    flags: int,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dt = x.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    x_norm = F.layer_norm(x.float(), (x.shape[-1],), None, None, eff_eps)
    if flags & ADALN_FLAG_PREPROJECTED:
        sc = scale_in.float()
        if flags & ADALN_FLAG_SCALE_SIGMOID:
            sc = torch.sigmoid(sc)
        sh = shift_in.float()
    else:
        sf = s_cond.float()
        if s_ln_g is not None:
            sf = F.layer_norm(
                sf, (sf.shape[-1],), s_ln_g.float(), s_ln_b.float() if s_ln_b is not None else None, eff_eps
            )
        sc = F.linear(sf, w_s.float(), b_s.float() if b_s is not None else None)
        if flags & ADALN_FLAG_SCALE_SIGMOID:
            sc = torch.sigmoid(sc)
        sh = F.linear(sf, w_b.float(), b_b.float() if b_b is not None else None)
    return (sc * x_norm + sh).to(orig_dt)


def adaln_fwd(
    x: Any,
    *,
    s_cond: Any | None = None,
    s_ln_g: Any | None = None,
    s_ln_b: Any | None = None,
    w_s: Any | None = None,
    b_s: Any | None = None,
    w_b: Any | None = None,
    b_b: Any | None = None,
    scale_in: Any | None = None,
    shift_in: Any | None = None,
    eps: float = 1e-5,
    flags: int = ADALN_FLAG_SCALE_SIGMOID,
) -> Any:
    """Fused Adaptive LayerNorm on Apple Silicon MPS with exact FP32 fallback."""
    import torch

    need_grad = _any_tensor_requires_grad(
        x, s_cond, s_ln_g, s_ln_b, w_s, b_s, w_b, b_b, scale_in, shift_in
    )
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and x.device.type == "mps"
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and ext is not None
        and hasattr(ext, "adaln_fwd")
    )
    if not use_native:
        return _adaln_ref(
            x, s_cond, s_ln_g, s_ln_b, w_s, b_s, w_b, b_b, scale_in, shift_in, float(eps), int(flags)
        )
    return ext.adaln_fwd(
        x, s_cond, _to_f32_opt(s_ln_g), _to_f32_opt(s_ln_b),
        w_s, b_s, w_b, b_b, scale_in, shift_in, float(eps), int(flags),
    )


def _cond_trans_ref(
    a: Any,
    s_cond: Any,
    s_ln_g: Any | None,
    s_ln_b: Any | None,
    w_s: Any,
    b_s: Any | None,
    w_b: Any,
    b_b: Any | None,
    w_gate: Any,
    w_val: Any,
    w_down: Any,
    w_out_gate: Any,
    b_out_gate: Any | None,
    eps: float,
    flags: int,
) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dt = a.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    a_adaln = _adaln_ref(
        a, s_cond, s_ln_g, s_ln_b, w_s, b_s, w_b, b_b, None, None, eff_eps, ADALN_FLAG_SCALE_SIGMOID
    ).float()
    h = F.silu(F.linear(a_adaln, w_gate.float())) * F.linear(a_adaln, w_val.float())
    out_proj = F.linear(h, w_down.float())
    gate = torch.sigmoid(
        F.linear(s_cond.float(), w_out_gate.float(), b_out_gate.float() if b_out_gate is not None else None)
    )
    out = gate * out_proj
    if flags & CTRANS_FLAG_ADD_RESIDUAL:
        out = a.float() + out
    return out.to(orig_dt)


def cond_trans_fwd(
    a: Any,
    s_cond: Any,
    w_s: Any,
    w_b: Any,
    w_gate: Any,
    w_val: Any,
    w_down: Any,
    w_out_gate: Any,
    *,
    s_ln_g: Any | None = None,
    s_ln_b: Any | None = None,
    b_s: Any | None = None,
    b_b: Any | None = None,
    b_out_gate: Any | None = None,
    eps: float = 1e-5,
    flags: int = CTRANS_FLAG_ADD_RESIDUAL,
) -> Any:
    """AF3 SwiGLU ConditionedTransitionBlock on MPS with exact FP32 fallback."""
    import torch

    if flags & CTRANS_FLAG_HAS_B_DOWN:
        raise ValueError("cond_trans_fwd: HAS_B_DOWN is unsupported in this signature")
    need_grad = _any_tensor_requires_grad(
        a, s_cond, s_ln_g, s_ln_b, w_s, b_s, w_b, b_b, w_gate, w_val, w_down, w_out_gate, b_out_gate
    )
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and a.device.type == "mps"
        and a.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and ext is not None
        and hasattr(ext, "cond_trans_fwd")
    )
    if not use_native:
        return _cond_trans_ref(
            a, s_cond, s_ln_g, s_ln_b, w_s, b_s, w_b, b_b,
            w_gate, w_val, w_down, w_out_gate, b_out_gate, float(eps), int(flags),
        )
    return ext.cond_trans_fwd(
        a, s_cond, _to_f32_opt(s_ln_g), _to_f32_opt(s_ln_b),
        w_s, b_s, w_b, b_b, w_gate, w_val, w_down, w_out_gate, b_out_gate,
        float(eps), int(flags),
    )


def _atom_window_attn_ref(
    q: Any,
    k: Any,
    v: Any,
    pair_bias: Any | None,
    mask: Any | None,
    gate: Any | None,
    window_radius: int,
    flags: int,
    scale: float,
    write_lse: bool,
) -> tuple[Any, Any]:
    import math
    import torch

    orig_dt = q.dtype
    is_swa = bool(flags & AWATTN_FLAG_SLIDING_WINDOW)
    d_dim = int(q.shape[-1])
    h_dim = int(q.shape[-2])
    eff_scale = float(scale) if float(scale) != 0.0 else (1.0 / math.sqrt(float(d_dim)))
    qf, kf, vf = q.float(), k.float(), v.float()

    if is_swa:
        _bsz, l_dim = int(q.shape[0]), int(q.shape[1])
        qt = qf.permute(0, 2, 1, 3)
        kt = kf.permute(0, 2, 1, 3)
        vt = vf.permute(0, 2, 1, 3)
        if mask is not None:
            mk = (mask.float() > 0.0).unsqueeze(1).unsqueeze(-1)
            kt = torch.where(mk, kt, torch.zeros_like(kt))
            vt = torch.where(mk, vt, torch.zeros_like(vt))
        scores = torch.matmul(qt, kt.transpose(-1, -2)) * eff_scale
        if pair_bias is not None:
            pb = pair_bias.float()
            if pb.shape[1] == l_dim and pb.shape[2] == l_dim and pb.shape[3] == h_dim:
                pb = pb.permute(0, 3, 1, 2)
            scores = scores + pb
        idx = torch.arange(l_dim, device=q.device)
        in_win = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= int(window_radius)
        scores = scores.masked_fill(~in_win.view(1, 1, l_dim, l_dim), float("-inf"))
        if mask is not None:
            scores = scores.masked_fill((mask.float() <= 0.0).unsqueeze(1).unsqueeze(2), float("-inf"))
        masked_k = torch.isinf(scores) & (scores < 0)
        ram = masked_k.all(dim=-1)
        safe = torch.where(ram.unsqueeze(-1), torch.zeros_like(scores), scores)
        probs = torch.softmax(safe, dim=-1)
        probs = torch.where(masked_k | ram.unsqueeze(-1), torch.zeros_like(probs), probs)
        out = torch.matmul(probs, vt).permute(0, 2, 1, 3)
        ram_out = ram.permute(0, 2, 1)
        out = torch.where(ram_out.unsqueeze(-1), torch.zeros_like(out), out)
        if gate is not None:
            safe_g = torch.where(ram_out.unsqueeze(-1), torch.zeros_like(gate.float()), gate.float())
            out = out * torch.sigmoid(safe_g)
        if write_lse:
            lse = torch.logsumexp(safe, dim=-1)
            lse = torch.where(ram, torch.full_like(lse, float("-inf")), lse).permute(0, 2, 1).contiguous()
        else:
            lse = torch.empty((0,), device=q.device, dtype=torch.float32)
        return out.to(orig_dt), lse

    _bsz, _n_win, w_q = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    w_k = int(k.shape[2])
    qt = qf.permute(0, 1, 3, 2, 4)
    kt = kf.permute(0, 1, 3, 2, 4)
    vt = vf.permute(0, 1, 3, 2, 4)
    if mask is not None:
        mk = (mask.float() > 0.0).unsqueeze(2).unsqueeze(-1)
        kt = torch.where(mk, kt, torch.zeros_like(kt))
        vt = torch.where(mk, vt, torch.zeros_like(vt))
    scores = torch.matmul(qt, kt.transpose(-1, -2)) * eff_scale
    if pair_bias is not None:
        pb = pair_bias.float()
        if pb.shape[2] == w_q and pb.shape[3] == w_k and pb.shape[4] == h_dim:
            pb = pb.permute(0, 1, 4, 2, 3)
        scores = scores + pb
    if mask is not None:
        scores = scores.masked_fill((mask.float() <= 0.0).unsqueeze(2).unsqueeze(3), float("-inf"))
    masked_k = torch.isinf(scores) & (scores < 0)
    ram = masked_k.all(dim=-1)
    safe = torch.where(ram.unsqueeze(-1), torch.zeros_like(scores), scores)
    probs = torch.softmax(safe, dim=-1)
    probs = torch.where(masked_k | ram.unsqueeze(-1), torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vt).permute(0, 1, 3, 2, 4)
    ram_out = ram.permute(0, 1, 3, 2)
    out = torch.where(ram_out.unsqueeze(-1), torch.zeros_like(out), out)
    if gate is not None:
        safe_g = torch.where(ram_out.unsqueeze(-1), torch.zeros_like(gate.float()), gate.float())
        out = out * torch.sigmoid(safe_g)
    if write_lse:
        lse = torch.logsumexp(safe, dim=-1)
        lse = torch.where(ram, torch.full_like(lse, float("-inf")), lse).permute(0, 1, 3, 2).contiguous()
    else:
        lse = torch.empty((0,), device=q.device, dtype=torch.float32)
    return out.to(orig_dt), lse


def atom_window_attn_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    pair_bias: Any | None = None,
    mask: Any | None = None,
    gate: Any | None = None,
    window_radius: int = 0,
    flags: int = 0,
    scale: float = 0.0,
    write_lse: bool = False,
) -> tuple[Any, Any]:
    """Block-local atom attention or sliding-window attention on MPS with FP32 fallback."""
    import torch

    h_dim, d_dim = int(q.shape[-2]), int(q.shape[-1])
    need_grad = _any_tensor_requires_grad(q, k, v, pair_bias, gate)
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and q.device.type == "mps"
        and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and 1 <= h_dim <= 32
        and 1 <= d_dim <= 128
        and (mask is None or _is_binary_mask_tensor(mask))
        and ext is not None
        and hasattr(ext, "atom_window_attn_fwd")
    )
    if not use_native:
        return _atom_window_attn_ref(
            q, k, v, pair_bias, mask, gate, int(window_radius), int(flags), float(scale), bool(write_lse)
        )
    return ext.atom_window_attn_fwd(
        q, k, v, pair_bias, _to_f32_opt(mask), gate, int(window_radius), int(flags), float(scale), bool(write_lse)
    )


def _diff_transformer_ref(
    a: Any,
    s_cond: Any,
    z: Any | None,
    hoisted_bias: Any | None,
    seq_mask: Any | None,
    flat_weights: list[Any | None],
    n_blocks: int,
    n_heads: int,
    head_dim: int,
    eps: float,
    scale: float,
) -> Any:
    import math
    import torch
    import torch.nn.functional as F

    orig_dt = a.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    eff_scale = float(scale) if float(scale) != 0.0 else (1.0 / math.sqrt(float(head_dim)))
    bsz, l_dim, _c_a = (int(x) for x in a.shape)
    a_cur = a.float()
    sf = s_cond.float()
    for bi in range(n_blocks):
        base = bi * _DIFF_WEIGHTS_PER_BLOCK
        sl = flat_weights[base : base + _DIFF_WEIGHTS_PER_BLOCK]
        a_norm = _adaln_ref(
            a_cur, sf, sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], None, None, eff_eps, ADALN_FLAG_SCALE_SIGMOID
        ).float()
        q = F.linear(a_norm, sl[9].float(), sl[10].float() if sl[10] is not None else None).reshape(bsz, l_dim, n_heads, head_dim)
        k = F.linear(a_norm, sl[11].float()).reshape(bsz, l_dim, n_heads, head_dim)
        v = F.linear(a_norm, sl[12].float()).reshape(bsz, l_dim, n_heads, head_dim)
        g = F.linear(a_norm, sl[13].float()).reshape(bsz, l_dim, n_heads, head_dim) if sl[13] is not None else None
        bias_bhlh = False
        pb = None
        if z is not None:
            zf = z.float()
            if sl[6] is not None:
                zf = F.layer_norm(
                    zf, (zf.shape[-1],), sl[6].float(), sl[7].float() if sl[7] is not None else None, eff_eps
                )
            pb = F.linear(zf, sl[8].float())
        elif hoisted_bias is not None:
            pb = hoisted_bias[:, bi]
            bias_bhlh = bool(pb.shape[1] == n_heads and pb.shape[2] == l_dim and pb.shape[3] == l_dim)
        attn_out, _ = _single_apb_ref(q, k, v, pb, seq_mask, g, bias_bhlh, False, eff_scale)
        o_proj = F.linear(
            attn_out.float().reshape(bsz, l_dim, n_heads * head_dim),
            sl[14].float(),
            sl[15].float() if sl[15] is not None else None,
        )
        o_gate = torch.sigmoid(F.linear(sf, sl[16].float(), sl[17].float() if sl[17] is not None else None))
        a_cur = a_cur + o_gate * o_proj
        a_ffn_in = _adaln_ref(
            a_cur, sf, sl[18], sl[19], sl[20], sl[21], sl[22], sl[23], None, None, eff_eps, ADALN_FLAG_SCALE_SIGMOID
        ).float()
        h = F.silu(F.linear(a_ffn_in, sl[24].float())) * F.linear(a_ffn_in, sl[25].float())
        down = F.linear(h, sl[26].float(), sl[27].float() if sl[27] is not None else None)
        tg = torch.sigmoid(F.linear(sf, sl[28].float(), sl[29].float() if sl[29] is not None else None))
        a_cur = a_cur + tg * down
    return a_cur.to(orig_dt)


def diff_transformer_fwd(
    a: Any,
    s_cond: Any,
    flat_weights: list[Any | None],
    *,
    z: Any | None = None,
    hoisted_bias: Any | None = None,
    seq_mask: Any | None = None,
    n_blocks: int,
    n_heads: int,
    head_dim: int,
    h_ff: int,
    flags: int = 0,
    eps: float = 1e-5,
    scale: float = 0.0,
) -> Any:
    """Single-encoder N-block DiffusionTransformer on MPS with exact FP32 fallback."""
    import torch

    need_grad = _any_tensor_requires_grad(a, s_cond, z, hoisted_bias, flat_weights)
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and a.device.type == "mps"
        and a.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and 1 <= int(n_heads) <= 32
        and 1 <= int(head_dim) <= 128
        and not (z is not None and hoisted_bias is not None)
        and (seq_mask is None or _is_binary_mask_tensor(seq_mask))
        and ext is not None
        and hasattr(ext, "diff_transformer_fwd")
    )
    if not use_native:
        return _diff_transformer_ref(
            a, s_cond, z, hoisted_bias, seq_mask, list(flat_weights),
            int(n_blocks), int(n_heads), int(head_dim), float(eps), float(scale),
        )
    return ext.diff_transformer_fwd(
        a, s_cond, z, hoisted_bias, _to_f32_opt(seq_mask), list(flat_weights),
        int(n_blocks), int(n_heads), int(head_dim), int(h_ff),
        int(flags), float(eps), float(scale),
    )


def _horn_align_ref(
    x_src: Any,
    x_dst: Any,
    weights: Any | None,
) -> tuple[Any, Any, Any]:
    import numpy as np
    import torch

    src_np = x_src.detach().cpu().to(torch.float64).numpy()
    dst_np = x_dst.detach().cpu().to(torch.float64).numpy()
    w_np = (
        weights.detach().cpu().to(torch.float64).numpy()
        if weights is not None
        else np.ones(src_np.shape[:2], dtype=np.float64)
    )
    bsz = src_np.shape[0]
    aligned = np.zeros_like(src_np)
    rots = np.zeros((bsz, 3, 3), dtype=np.float64)
    trans = np.zeros((bsz, 3), dtype=np.float64)
    for b in range(bsz):
        wb = np.maximum(w_np[b], 0.0)
        pos = wb > 0.0
        w_sum = float(wb[pos].sum())
        if w_sum <= 0.0:
            aligned[b] = src_np[b]
            rots[b] = np.eye(3, dtype=np.float64)
            trans[b] = 0.0
            continue
        p_valid = src_np[b, pos]
        q_valid = dst_np[b, pos]
        w_valid = wb[pos]
        mu_p = (w_valid[:, None] * p_valid).sum(axis=0) / w_sum
        mu_q = (w_valid[:, None] * q_valid).sum(axis=0) / w_sum
        pc = p_valid - mu_p
        qc = q_valid - mu_q
        cov = (w_valid[:, None] * pc).T @ qc
        u, _s, vt = np.linalg.svd(cov)
        d_sign = np.sign(np.linalg.det(vt.T @ u.T))
        if d_sign == 0.0:
            d_sign = 1.0
        diag = np.diag([1.0, 1.0, d_sign])
        r_mat = vt.T @ diag @ u.T
        t_vec = mu_q - r_mat @ mu_p
        rots[b] = r_mat
        trans[b] = t_vec
        aligned[b] = (src_np[b] - mu_p) @ r_mat.T + mu_q
    dev = x_src.device
    return (
        torch.from_numpy(aligned.astype(np.float32)).to(device=dev),
        torch.from_numpy(rots.astype(np.float32)).to(device=dev),
        torch.from_numpy(trans.astype(np.float32)).to(device=dev),
    )


def horn_align_fwd(
    x_src: Any,
    x_dst: Any,
    *,
    weights: Any | None = None,
    eps: float = 1e-8,
) -> tuple[Any, Any, Any]:
    """Strict IEEE-FP32 Horn 4x4 quaternion Jacobi alignment on MPS with SVD fallback."""
    import torch

    need_grad = _any_tensor_requires_grad(x_src, x_dst, weights)
    if need_grad:
        raise RuntimeError("horn_align_fwd does not support autograd / requires_grad inputs")
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and x_src.device.type == "mps"
        and x_src.dtype == torch.float32
        and x_dst.dtype == torch.float32
        and (weights is None or weights.dtype == torch.float32)
        and 1 <= int(x_src.shape[0]) <= 65535
        and ext is not None
        and hasattr(ext, "horn_align_fwd")
    )
    if not use_native:
        return _horn_align_ref(x_src, x_dst, weights)
    return ext.horn_align_fwd(x_src, x_dst, weights, float(eps))


def _rotl32(x: int, n: int) -> int:
    x &= 0xFFFFFFFF
    return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF


def _threefry4x32_10_cpu(
    key: tuple[int, int, int, int], ctr: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    k0, k1, k2, k3 = (v & 0xFFFFFFFF for v in key)
    ks = (k0, k1, k2, k3, (k0 ^ k1 ^ k2 ^ k3 ^ 0x1BD11BDA) & 0xFFFFFFFF)
    x0 = (ctr[0] + ks[0]) & 0xFFFFFFFF
    x1 = (ctr[1] + ks[1]) & 0xFFFFFFFF
    x2 = (ctr[2] + ks[2]) & 0xFFFFFFFF
    x3 = (ctr[3] + ks[3]) & 0xFFFFFFFF

    def _mix(a: int, b: int, r: int) -> tuple[int, int]:
        a = (a + b) & 0xFFFFFFFF
        b = _rotl32(b, r) ^ a
        return a, b

    for r0, r1, r2, r3 in ((10, 26, 11, 21), (13, 27, 23, 5)):
        x0, x1 = _mix(x0, x1, r0); x2, x3 = _mix(x2, x3, r1)
        x0, x3 = _mix(x0, x3, r2); x2, x1 = _mix(x2, x1, r3)
    x0 = (x0 + ks[1]) & 0xFFFFFFFF; x1 = (x1 + ks[2]) & 0xFFFFFFFF
    x2 = (x2 + ks[3]) & 0xFFFFFFFF; x3 = (x3 + ks[4] + 1) & 0xFFFFFFFF
    for r0, r1, r2, r3 in ((6, 20, 17, 11), (25, 10, 18, 20)):
        x0, x1 = _mix(x0, x1, r0); x2, x3 = _mix(x2, x3, r1)
        x0, x3 = _mix(x0, x3, r2); x2, x1 = _mix(x2, x1, r3)
    x0 = (x0 + ks[2]) & 0xFFFFFFFF; x1 = (x1 + ks[3]) & 0xFFFFFFFF
    x2 = (x2 + ks[4]) & 0xFFFFFFFF; x3 = (x3 + ks[0] + 2) & 0xFFFFFFFF
    x0, x1 = _mix(x0, x1, 10); x2, x3 = _mix(x2, x3, 26)
    x0, x3 = _mix(x0, x3, 11); x2, x1 = _mix(x2, x1, 21)
    x0 = (x0 + ks[3]) & 0xFFFFFFFF; x1 = (x1 + ks[4]) & 0xFFFFFFFF
    x2 = (x2 + ks[0]) & 0xFFFFFFFF; x3 = (x3 + ks[1] + 3) & 0xFFFFFFFF
    return x0, x1, x2, x3


def _edm_step_ref(
    x: Any,
    x_denoised: Any,
    sigma_sched: Any,
    step_idx: int,
    key0: int,
    key1: int,
    key2: int,
    key3: int,
    gamma: float,
    noise_scale: float,
    step_scale: float,
    sigma_data: float,
    flags: int,
) -> tuple[Any, Any, Any]:
    import math
    import numpy as np
    import torch

    if flags & EDM_FLAG_HEUN_CORRECT:
        raise ValueError("edm_step_fwd: HEUN_CORRECT is unsupported in this signature")
    t = float(sigma_sched[step_idx].item())
    t_next = float(sigma_sched[step_idx + 1].item())
    use_tf = bool(flags & EDM_FLAG_USE_THREEFRY)
    do_pre = bool(flags & EDM_FLAG_DO_PRE_SCALE)
    do_post = bool(flags & EDM_FLAG_DO_POST_SCALE)
    do_euler = bool(flags & EDM_FLAG_DO_EULER_STEP)
    gamma_on_next = bool(flags & EDM_FLAG_GAMMA_ON_NEXT)

    g_ref = t_next if gamma_on_next else t
    g_val = float(gamma) if g_ref > 0.0 else 0.0
    t_hat = t * (1.0 + g_val)
    noise_std = math.sqrt(max(t_hat * t_hat - t * t, 0.0))

    has_sd = sigma_data > 0.0
    sd2 = sigma_data * sigma_data
    denom2 = t_hat * t_hat + sd2
    denom = math.sqrt(denom2) if has_sd else 1.0
    c_in = (1.0 / denom) if has_sd else 1.0
    c_skip = (sd2 / denom2) if has_sd else 0.0
    c_out = ((t_hat * sigma_data) / denom) if has_sd else 1.0
    inv_t_hat = (1.0 / t_hat) if t_hat > 0.0 else 0.0
    dt = t_next - t_hat

    x_flat = x.detach().cpu().float().numpy().reshape(-1)
    xd_flat = x_denoised.detach().cpu().float().numpy().reshape(-1)
    n_elems = x_flat.size
    eff_ns = (noise_scale * noise_std) if use_tf else 0.0

    k0 = int(key0) & 0xFFFFFFFF
    k1 = int(key1) & 0xFFFFFFFF
    rng_stream = (int(key2) ^ ((int(key3) * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
    eff_step = int(step_idx) & 0xFFFFFFFF
    key_t = (k0, k1, eff_step, rng_stream)

    inv24 = np.float32(1.0 / 16777216.0)
    two_pi = np.float32(2.0 * math.pi)
    eps_arr = np.zeros(n_elems, dtype=np.float32)
    if use_tf:
        n_pairs = (n_elems + 1) >> 1
        for pi in range(n_pairs):
            r0, r1, _, _ = _threefry4x32_10_cpu(key_t, (pi, eff_step, rng_stream, 0))
            u1 = (np.float32(r0 >> 8) + np.float32(0.5)) * inv24
            u2 = (np.float32(r1 >> 8) + np.float32(0.5)) * inv24
            rad = math.sqrt(-2.0 * math.log(float(u1)))
            ang = float(two_pi) * float(u2)
            eps_arr[pi * 2] = np.float32(rad * math.cos(ang))
            if pi * 2 + 1 < n_elems:
                eps_arr[pi * 2 + 1] = np.float32(rad * math.sin(ang))

    x_hat = (x_flat + np.float32(eff_ns) * eps_arr).astype(np.float32)
    if do_euler:
        xd = (np.float32(c_skip) * x_hat + np.float32(c_out) * xd_flat) if do_post else xd_flat
        d_cur = (x_hat - xd) * np.float32(inv_t_hat)
        x_next = (x_hat + np.float32(step_scale * dt) * d_cur).astype(np.float32)
    elif do_post:
        x_next = (np.float32(c_skip) * x_hat + np.float32(c_out) * xd_flat).astype(np.float32)
    elif do_pre:
        x_next = (np.float32(c_in) * x_hat).astype(np.float32)
    else:
        x_next = x_hat.copy()

    dev = x.device
    return (
        torch.from_numpy(x_next.reshape(x.shape)).to(device=dev),
        torch.from_numpy(x_hat.reshape(x.shape)).to(device=dev),
        torch.tensor([t_hat], dtype=torch.float32, device=dev),
    )


def edm_step_fwd(
    x: Any,
    x_denoised: Any,
    sigma_sched: Any,
    step_idx: int,
    *,
    key0: int = 0,
    key1: int = 0,
    key2: int = 0,
    key3: int = 0,
    gamma: float = 0.0,
    noise_scale: float = 1.0,
    step_scale: float = 1.0,
    sigma_data: float = 0.0,
    flags: int = EDM_FLAG_USE_THREEFRY | EDM_FLAG_DO_EULER_STEP | EDM_FLAG_WRITE_T_HAT,
) -> tuple[Any, Any, Any]:
    """Strict IEEE-FP32 ThreeFry4x32-10 + Box-Muller + EDM step on MPS with CPU fallback."""
    import torch

    if flags & EDM_FLAG_HEUN_CORRECT:
        raise ValueError("edm_step_fwd: HEUN_CORRECT is unsupported in this signature")
    need_grad = _any_tensor_requires_grad(x, x_denoised, sigma_sched)
    if need_grad:
        raise RuntimeError("edm_step_fwd does not support autograd / requires_grad inputs")
    ext = _get_ext(require=False, auto_build=False)
    use_native = (
        not need_grad
        and x.device.type == "mps"
        and x.dtype == torch.float32
        and x_denoised.dtype == torch.float32
        and sigma_sched.dtype == torch.float32
        and ext is not None
        and hasattr(ext, "edm_step_fwd")
    )
    if not use_native:
        return _edm_step_ref(
            x, x_denoised, sigma_sched, int(step_idx),
            int(key0), int(key1), int(key2), int(key3),
            float(gamma), float(noise_scale), float(step_scale), float(sigma_data), int(flags),
        )
    return ext.edm_step_fwd(
        x, x_denoised, sigma_sched, int(step_idx),
        int(key0), int(key1), int(key2), int(key3),
        float(gamma), float(noise_scale), float(step_scale), float(sigma_data), int(flags),
    )


def _pack_trimul_slots(
    w: dict[str, Any], tp: str, c_in: int, device: Any, dtype: Any,
    has_offset: bool, owner: Any, cache: MpsWeightCache,
) -> tuple[list[Any | None], int] | None:
    import torch

    for bkey in ("pa.b", "ga.b", "pb.b", "gb.b", "o.b", "go.b"):
        if isinstance(w.get(f"{tp}.{bkey}"), torch.Tensor):
            return None

    def _req(k: str, dt: Any) -> Any | None:
        t = w.get(k)
        return _mps_cast_w(t, device, dt, owner=owner, name=k, cache=cache) if isinstance(t, torch.Tensor) else None

    def _ln(p: str, width: int) -> tuple[Any, Any | None]:
        gt = w.get(f"{p}.w")
        if isinstance(gt, torch.Tensor):
            g = _mps_cast_w(gt, device, torch.float32, owner=owner, name=f"{p}.w", cache=cache)
        else:
            g, _ = _mps_ln_params(w, p, width, device, False, owner=owner, cache=cache)
        if has_offset:
            bt = w.get(f"{p}.b")
            if isinstance(bt, torch.Tensor):
                b = _mps_cast_w(bt, device, torch.float32, owner=owner, name=f"{p}.b", cache=cache)
            else:
                b = (
                    cache.get_zero_bias(owner, f"{p}.b", width, device, torch.float32)
                    if owner is not None
                    else torch.zeros((width,), device=device, dtype=torch.float32)
                )
        else:
            b = None
        return g, b

    ln_in = _ln(f"{tp}.ln_in", c_in)
    w_a = _req(f"{tp}.pa.w", dtype)
    w_ga = _req(f"{tp}.ga.w", dtype)
    w_b = _req(f"{tp}.pb.w", dtype)
    w_gb = _req(f"{tp}.gb.w", dtype)
    w_out = _req(f"{tp}.o.w", dtype)
    w_g = _req(f"{tp}.go.w", dtype)
    if any(t is None for t in (w_a, w_ga, w_b, w_gb, w_out, w_g)):
        return None
    c_m = int(w_a.shape[0])
    ln_out = _ln(f"{tp}.ln_out", c_m)
    return [ln_in[0], ln_in[1], w_a, w_ga, w_b, w_gb, ln_out[0], ln_out[1], w_out, w_g], c_m


def _pack_triattn_slots(
    w: dict[str, Any], tp: str, c_in: int, device: Any, dtype: Any,
    has_offset: bool, owner: Any, cache: MpsWeightCache,
) -> list[Any | None] | None:
    import torch

    for bkey in ("q.b", "k.b", "v.b", "g.b", "b.b"):
        if isinstance(w.get(f"{tp}.{bkey}"), torch.Tensor):
            return None

    def _req(k: str, dt: Any) -> Any | None:
        t = w.get(k)
        return _mps_cast_w(t, device, dt, owner=owner, name=k, cache=cache) if isinstance(t, torch.Tensor) else None

    def _opt(k: str, dt: Any) -> Any | None:
        t = w.get(k)
        return _mps_cast_w(t, device, dt, owner=owner, name=k, cache=cache) if isinstance(t, torch.Tensor) else None

    gt = w.get(f"{tp}.ln.w")
    ln_g = (
        _mps_cast_w(gt, device, torch.float32, owner=owner, name=f"{tp}.ln.w", cache=cache)
        if isinstance(gt, torch.Tensor)
        else _mps_ln_params(w, f"{tp}.ln", c_in, device, False, owner=owner, cache=cache)[0]
    )
    if has_offset:
        bt = w.get(f"{tp}.ln.b")
        ln_b = (
            _mps_cast_w(bt, device, torch.float32, owner=owner, name=f"{tp}.ln.b", cache=cache)
            if isinstance(bt, torch.Tensor)
            else (
                cache.get_zero_bias(owner, f"{tp}.ln.b", c_in, device, torch.float32)
                if owner is not None
                else torch.zeros((c_in,), device=device, dtype=torch.float32)
            )
        )
    else:
        ln_b = None
    w_q = _req(f"{tp}.q.w", dtype)
    w_k = _req(f"{tp}.k.w", dtype)
    w_v = _req(f"{tp}.v.w", dtype)
    w_g = _req(f"{tp}.g.w", dtype)
    w_b = _req(f"{tp}.b.w", dtype)
    w_o = _req(f"{tp}.o.w", dtype)
    b_o = _opt(f"{tp}.o.b", dtype)
    if any(t is None for t in (w_q, w_k, w_v, w_g, w_b, w_o)):
        return None
    return [ln_g, ln_b, w_q, w_k, w_v, w_g, w_b, w_o, b_o]


def _pack_transition_slots(
    w: dict[str, Any], tp: str, c_in: int, is_relu: bool, device: Any, dtype: Any,
    has_offset: bool, owner: Any, cache: MpsWeightCache,
) -> tuple[list[Any | None], int] | None:
    import torch

    def _req(k: str, dt: Any) -> Any | None:
        t = w.get(k)
        return _mps_cast_w(t, device, dt, owner=owner, name=k, cache=cache) if isinstance(t, torch.Tensor) else None

    def _opt(k: str, dt: Any) -> Any | None:
        t = w.get(k)
        return _mps_cast_w(t, device, dt, owner=owner, name=k, cache=cache) if isinstance(t, torch.Tensor) else None

    gt = w.get(f"{tp}.ln.w")
    ln_g = (
        _mps_cast_w(gt, device, torch.float32, owner=owner, name=f"{tp}.ln.w", cache=cache)
        if isinstance(gt, torch.Tensor)
        else _mps_ln_params(w, f"{tp}.ln", c_in, device, False, owner=owner, cache=cache)[0]
    )
    if has_offset:
        bt = w.get(f"{tp}.ln.b")
        ln_b = (
            _mps_cast_w(bt, device, torch.float32, owner=owner, name=f"{tp}.ln.b", cache=cache)
            if isinstance(bt, torch.Tensor)
            else (
                cache.get_zero_bias(owner, f"{tp}.ln.b", c_in, device, torch.float32)
                if owner is not None
                else torch.zeros((c_in,), device=device, dtype=torch.float32)
            )
        )
    else:
        ln_b = None

    if is_relu:
        w1 = _req(f"{tp}.w1.w", dtype)
        b1 = _opt(f"{tp}.w1.b", dtype)
        w2 = _req(f"{tp}.w2.w", dtype)
        b2 = _opt(f"{tp}.w2.b", dtype)
        if any(t is None for t in (w1, w2)):
            return None
        return [ln_g, ln_b, w1, None, b1, w2, b2], int(w1.shape[0])

    if isinstance(w.get(f"{tp}.a.b"), torch.Tensor) or isinstance(w.get(f"{tp}.b.b"), torch.Tensor):
        return None
    wg = _req(f"{tp}.a.w", dtype)
    wv = _req(f"{tp}.b.w", dtype)
    wd = _req(f"{tp}.o.w", dtype)
    bd = _mps_opt_bias_f32(w.get(f"{tp}.o.b"), device, owner=owner, name=f"{tp}.o.b", cache=cache)
    if any(t is None for t in (wg, wv, wd)):
        return None
    return [ln_g, ln_b, wg, wv, None, wd, bd], int(wg.shape[0])


def dispatch_plugin_msa_stack(
    cur_mod: Any,
    m: Any,
    z: Any,
    *,
    weights: dict[str, Any] | None,
    n_blocks: int,
    h_pwa: int,
    d_pwa: int,
    h_tri: int = 0,
    d_tri: int = 0,
    msa_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_mask: Any | None = None,
    opm_after_pwa: bool = False,
    skip_last_msa: bool = False,
    opm_bias_after_mean: bool = True,
    pair_is_relu: bool = False,
    msa_is_relu: bool = False,
    end_bias_no_transpose: bool = False,
    norm_has_offset: bool = True,
    eps: float = 1e-5,
    opm_eps: float = 1e-3,
    chunk_s: int = 0,
    weight_cache: MpsWeightCache | None = None,
) -> tuple[Any, Any] | None:
    """Fail-open MPS dispatch helper for Boltz-2 / Protenix / OpenFold3 ``MsaModule``."""
    import torch
    from ariax_formers.core import backends as afm_backends

    if afm_env.is_disabled() or getattr(cur_mod, "training", False) or torch.is_grad_enabled():
        return None
    if not (isinstance(m, torch.Tensor) and isinstance(z, torch.Tensor) and isinstance(weights, dict)):
        return None
    if m.device.type != "mps" or z.device != m.device:
        return None
    if m.dtype not in (torch.float32, torch.float16, torch.bfloat16) or z.dtype != m.dtype:
        return None
    if _any_tensor_requires_grad(m, z, msa_mask, pair_mask, seq_mask, weights) or _mod_has_trainable_params(cur_mod):
        return None
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return None
    mps_opt_in = _mps_auto_build_allowed(afm_backend)
    if not afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in):
        return None
    ext = _get_ext(require=False, auto_build=mps_opt_in)
    if ext is None or not hasattr(ext, "msa_stack_fwd"):
        return None
    if m.ndim not in (3, 4) or z.ndim not in (3, 4):
        return None
    m_unbatched = m.ndim == 3
    z_unbatched = z.ndim == 3
    m_eff = m.unsqueeze(0) if m_unbatched else m
    z_eff = z.unsqueeze(0) if z_unbatched else z
    if (
        int(z_eff.shape[1]) != int(z_eff.shape[2])
        or int(m_eff.shape[0]) != int(z_eff.shape[0])
        or int(m_eff.shape[2]) != int(z_eff.shape[1])
    ):
        return None
    for mk in (msa_mask, pair_mask, seq_mask):
        if mk is not None and not _is_binary_mask_tensor(mk):
            return None
    est_bytes = (int(m_eff.numel()) + int(z_eff.numel())) * max(int(z_eff.element_size()), 2) * 8
    if not _check_mps_mem_fit(est_bytes):
        return None

    try:
        bsz, _s_dim, l_dim, c_m = (int(x) for x in m_eff.shape)
        c_z = int(z_eff.shape[3])
        dt = m_eff.dtype
        dev = m_eff.device
        wcache = GLOBAL_MPS_WEIGHT_CACHE if weight_cache is None else weight_cache

        pm3 = pair_mask.to(device=dev, dtype=torch.float32).contiguous() if pair_mask is not None else None
        if pm3 is not None and pm3.ndim == 2:
            pm3 = pm3.unsqueeze(0)
        if pm3 is not None and pm3.shape[0] == 1 and bsz > 1:
            pm3 = pm3.expand(bsz, -1, -1).contiguous()
        if pm3 is not None and tuple(int(x) for x in pm3.shape) != (bsz, l_dim, l_dim):
            return None

        mm3 = msa_mask.to(device=dev, dtype=torch.float32).contiguous() if msa_mask is not None else None
        if mm3 is not None and mm3.ndim == 2:
            mm3 = mm3.unsqueeze(0)
        if mm3 is not None and mm3.shape[0] == 1 and bsz > 1:
            mm3 = mm3.expand(bsz, -1, -1).contiguous()
        if mm3 is not None and tuple(int(x) for x in mm3.shape) != (bsz, int(m_eff.shape[1]), l_dim):
            return None

        sm2 = seq_mask.to(device=dev, dtype=torch.float32).contiguous() if seq_mask is not None else None
        if sm2 is not None and sm2.ndim == 1:
            sm2 = sm2.unsqueeze(0)
        if sm2 is not None and sm2.shape[0] == 1 and bsz > 1:
            sm2 = sm2.expand(bsz, -1).contiguous()
        if sm2 is not None and tuple(int(x) for x in sm2.shape) != (bsz, l_dim):
            return None

        def _req(k: str, target_dt: Any) -> Any | None:
            t = weights.get(k)
            return _mps_cast_w(t, dev, target_dt, owner=cur_mod, name=k, cache=wcache) if isinstance(t, torch.Tensor) else None

        def _opt(k: str, target_dt: Any) -> Any | None:
            t = weights.get(k)
            return _mps_cast_w(t, dev, target_dt, owner=cur_mod, name=k, cache=wcache) if isinstance(t, torch.Tensor) else None

        flat: list[Any | None] = []
        c_o_ref = h_m_ff_ref = c_m_tm_ref = h_z_ff_ref = None
        for bi in range(int(n_blocks)):
            p = f"b{bi}"
            opm_ln_g = _opt(f"{p}.opm.ln.w", torch.float32)
            opm_ln_b = _opt(f"{p}.opm.ln.b", torch.float32)
            if opm_ln_b is not None and opm_ln_g is None:
                return None
            opm_wa = _req(f"{p}.opm.a.w", dt)
            opm_ba = _opt(f"{p}.opm.a.b", dt)
            opm_wb = _req(f"{p}.opm.b.w", dt)
            opm_bb = _opt(f"{p}.opm.b.b", dt)
            opm_wo = _req(f"{p}.opm.o.w", dt)
            opm_bo = _opt(f"{p}.opm.o.b", dt)
            if any(t is None for t in (opm_wa, opm_wb, opm_wo)):
                return None
            cur_co = int(opm_wa.shape[0])
            if c_o_ref is None:
                c_o_ref = cur_co
            elif cur_co != c_o_ref:
                return None
            blk_slots: list[Any | None] = [
                opm_ln_g, opm_ln_b, opm_wa, opm_ba, opm_wb, opm_bb, opm_wo, opm_bo,
            ]

            skip_msa = bool(skip_last_msa and bi + 1 == int(n_blocks))
            if skip_msa:
                blk_slots.extend([None] * 16)
            else:
                for bkey in ("b.b", "v.b", "g.b"):
                    if isinstance(weights.get(f"{p}.pwa.{bkey}"), torch.Tensor):
                        return None
                pz_lg = _opt(f"{p}.pwa.ln_z.w", torch.float32)
                pz_lb = _opt(f"{p}.pwa.ln_z.b", torch.float32)
                pm_lg = _opt(f"{p}.pwa.ln_m.w", torch.float32)
                pm_lb = _opt(f"{p}.pwa.ln_m.b", torch.float32)
                if (pz_lb is not None and pz_lg is None) or (pm_lb is not None and pm_lg is None):
                    return None
                pw_b = _req(f"{p}.pwa.b.w", dt)
                pw_v = _req(f"{p}.pwa.v.w", dt)
                pw_g = _req(f"{p}.pwa.g.w", dt)
                pw_o = _req(f"{p}.pwa.o.w", dt)
                pb_o = _opt(f"{p}.pwa.o.b", dt)
                if any(t is None for t in (pw_b, pw_v, pw_g, pw_o)):
                    return None
                blk_slots.extend([pz_lg, pz_lb, pw_b, pm_lg, pm_lb, pw_v, pw_g, pw_o, pb_o])

                mt_res = _pack_transition_slots(
                    weights, f"{p}.tm", c_m, msa_is_relu, dev, dt, norm_has_offset, cur_mod, wcache
                )
                if mt_res is None:
                    return None
                mt_slots, cur_hm = mt_res
                if h_m_ff_ref is None:
                    h_m_ff_ref = cur_hm
                elif cur_hm != h_m_ff_ref:
                    return None
                blk_slots.extend(mt_slots)

            tm_out_res = _pack_trimul_slots(
                weights, f"{p}.tm_out", c_z, dev, dt, norm_has_offset, cur_mod, wcache
            )
            tm_in_res = _pack_trimul_slots(
                weights, f"{p}.tm_in", c_z, dev, dt, norm_has_offset, cur_mod, wcache
            )
            if tm_out_res is None or tm_in_res is None or tm_out_res[1] != tm_in_res[1]:
                return None
            if c_m_tm_ref is None:
                c_m_tm_ref = tm_out_res[1]
            elif tm_out_res[1] != c_m_tm_ref:
                return None
            blk_slots.extend(tm_out_res[0])
            blk_slots.extend(tm_in_res[0])

            if h_tri > 0 and d_tri > 0:
                ta_s = _pack_triattn_slots(
                    weights, f"{p}.ta_start", c_z, dev, dt, norm_has_offset, cur_mod, wcache
                )
                ta_e = _pack_triattn_slots(
                    weights, f"{p}.ta_end", c_z, dev, dt, norm_has_offset, cur_mod, wcache
                )
                if ta_s is None or ta_e is None:
                    return None
                blk_slots.extend(ta_s)
                blk_slots.extend(ta_e)
            else:
                blk_slots.extend([None] * 18)

            pt_res = _pack_transition_slots(
                weights, f"{p}.tz", c_z, pair_is_relu, dev, dt, norm_has_offset, cur_mod, wcache
            )
            if pt_res is None:
                return None
            pt_slots, cur_hz = pt_res
            if h_z_ff_ref is None:
                h_z_ff_ref = cur_hz
            elif cur_hz != h_z_ff_ref:
                return None
            blk_slots.extend(pt_slots)
            assert len(blk_slots) == _MSA_WEIGHTS_PER_BLOCK
            flat.extend(blk_slots)

        if c_o_ref is None or c_m_tm_ref is None or h_z_ff_ref is None:
            return None
        if h_m_ff_ref is None:
            if not (skip_last_msa and int(n_blocks) == 1):
                return None
            h_m_ff_ref = 1

        flags = 0
        if mm3 is not None:
            flags |= MSA_STACK_FLAG_HAS_MSA_MASK
        if pm3 is not None:
            flags |= MSA_STACK_FLAG_HAS_PAIR_MASK
        if sm2 is not None:
            flags |= MSA_STACK_FLAG_HAS_SEQ_MASK
        if opm_after_pwa:
            flags |= MSA_STACK_FLAG_OPM_AFTER_PWA
        if skip_last_msa:
            flags |= MSA_STACK_FLAG_SKIP_LAST_MSA
        if opm_bias_after_mean:
            flags |= MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN
        if pair_is_relu:
            flags |= MSA_STACK_FLAG_PAIR_TRANS_RELU
        if msa_is_relu:
            flags |= MSA_STACK_FLAG_MSA_TRANS_RELU
        if end_bias_no_transpose and int(h_tri) > 0 and int(d_tri) > 0:
            flags |= MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE

        m_res, z_res = ext.msa_stack_fwd(
            m_eff, z_eff, mm3, pm3, sm2, flat, int(n_blocks), int(c_o_ref),
            int(h_pwa), int(d_pwa), int(h_m_ff_ref), int(c_m_tm_ref),
            int(h_tri), int(d_tri), int(h_z_ff_ref), int(flags),
            float(eps), float(opm_eps), int(chunk_s),
        )
        m_out = m_res.squeeze(0) if m_unbatched else m_res
        z_out = z_res.squeeze(0) if z_unbatched else z_res
        return m_out, z_out
    except Exception:
        return None


def dispatch_plugin_template_stack(
    cur_mod: Any,
    tmpl: Any,
    *,
    weights: dict[str, Any] | None,
    n_blocks: int,
    h_tri: int = 0,
    d_tri: int = 0,
    pair_mask: Any | None = None,
    tmpl_mask: Any | None = None,
    out_ln_g: Any | None = None,
    out_ln_b: Any | None = None,
    tail_w: Any | None = None,
    tail_b: Any | None = None,
    c_z_out: int = 0,
    ta_first: bool = False,
    is_swiglu: bool = False,
    no_tail: bool = False,
    norm_has_offset: bool = True,
    eps: float = 1e-5,
    weight_cache: MpsWeightCache | None = None,
) -> Any | None:
    """Fail-open MPS dispatch helper for Boltz-2 / Protenix / OpenFold3 ``TemplatePairStack``."""
    import torch
    from ariax_formers.core import backends as afm_backends

    if afm_env.is_disabled() or getattr(cur_mod, "training", False) or torch.is_grad_enabled():
        return None
    if not (isinstance(tmpl, torch.Tensor) and isinstance(weights, dict)):
        return None
    if tmpl.device.type != "mps" or tmpl.ndim != 5 or int(tmpl.shape[2]) != int(tmpl.shape[3]):
        return None
    if tmpl.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if _any_tensor_requires_grad(tmpl, pair_mask, tmpl_mask, out_ln_g, out_ln_b, tail_w, tail_b, weights) or _mod_has_trainable_params(cur_mod):
        return None
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return None
    mps_opt_in = _mps_auto_build_allowed(afm_backend)
    if not afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in):
        return None
    ext = _get_ext(require=False, auto_build=mps_opt_in)
    if ext is None or not hasattr(ext, "template_stack_fwd"):
        return None
    for mk in (pair_mask, tmpl_mask):
        if mk is not None and not _is_binary_mask_tensor(mk):
            return None
    if not _check_mps_mem_fit(int(tmpl.numel()) * max(int(tmpl.element_size()), 2) * 8):
        return None

    try:
        c_t = int(tmpl.shape[4])
        dt = tmpl.dtype
        dev = tmpl.device
        wcache = GLOBAL_MPS_WEIGHT_CACHE if weight_cache is None else weight_cache
        pm3 = pair_mask.to(device=dev, dtype=torch.float32).contiguous() if pair_mask is not None else None
        tm2 = tmpl_mask.to(device=dev, dtype=torch.float32).contiguous() if tmpl_mask is not None else None
        flat: list[Any | None] = []
        c_m_ref = h_ff_ref = None
        for bi in range(int(n_blocks)):
            p = f"b{bi}"
            tm_out_r = _pack_trimul_slots(weights, f"{p}.tm_out", c_t, dev, dt, norm_has_offset, cur_mod, wcache)
            tm_in_r = _pack_trimul_slots(weights, f"{p}.tm_in", c_t, dev, dt, norm_has_offset, cur_mod, wcache)
            if tm_out_r is None or tm_in_r is None or tm_out_r[1] != tm_in_r[1]:
                return None
            if c_m_ref is None:
                c_m_ref = tm_out_r[1]
            elif tm_out_r[1] != c_m_ref:
                return None
            blk_slots = list(tm_out_r[0]) + list(tm_in_r[0])
            if h_tri > 0 and d_tri > 0:
                ta_s = _pack_triattn_slots(weights, f"{p}.ta_start", c_t, dev, dt, norm_has_offset, cur_mod, wcache)
                ta_e = _pack_triattn_slots(weights, f"{p}.ta_end", c_t, dev, dt, norm_has_offset, cur_mod, wcache)
                if ta_s is None or ta_e is None:
                    return None
                blk_slots.extend(ta_s)
                blk_slots.extend(ta_e)
            else:
                blk_slots.extend([None] * 18)
            pt_r = _pack_transition_slots(weights, f"{p}.tz", c_t, not is_swiglu, dev, dt, norm_has_offset, cur_mod, wcache)
            if pt_r is None:
                return None
            if h_ff_ref is None:
                h_ff_ref = pt_r[1]
            elif pt_r[1] != h_ff_ref:
                return None
            blk_slots.extend(pt_r[0])
            assert len(blk_slots) == _TMPL_WEIGHTS_PER_BLOCK
            flat.extend(blk_slots)

        if c_m_ref is None or h_ff_ref is None:
            return None
        flags = 0
        if pm3 is not None:
            flags |= TMPL_FLAG_HAS_PAIR_MASK
        if ta_first:
            flags |= TMPL_FLAG_TA_FIRST
        if is_swiglu:
            flags |= TMPL_FLAG_SWIGLU
        if no_tail:
            flags |= TMPL_FLAG_NO_TAIL
            lg_c = lb_c = tw_c = tb_c = None
            eff_cz = 0
        else:
            if not isinstance(tail_w, torch.Tensor):
                return None
            tw_c = _mps_cast_w(tail_w, dev, dt, owner=cur_mod, name="tail.w", cache=wcache)
            tb_c = _mps_cast_w(tail_b, dev, dt, owner=cur_mod, name="tail.b", cache=wcache) if isinstance(tail_b, torch.Tensor) else None
            lg_c = _to_f32_opt(out_ln_g)
            lb_c = _to_f32_opt(out_ln_b)
            if lb_c is not None and lg_c is None:
                return None
            if lg_c is not None:
                flags |= TMPL_FLAG_HAS_OUT_LN
            if lb_c is not None:
                flags |= TMPL_FLAG_HAS_OUT_LN_BIAS
            if tm2 is not None:
                flags |= TMPL_FLAG_HAS_TMPL_MASK
            if tb_c is not None:
                flags |= TMPL_FLAG_HAS_OUT_BIAS
            eff_cz = int(c_z_out) if c_z_out > 0 else int(tw_c.shape[0])
        return ext.template_stack_fwd(
            tmpl, pm3, tm2, flat, lg_c, lb_c, tw_c, tb_c,
            int(n_blocks), int(c_m_ref), int(h_tri), int(d_tri),
            int(h_ff_ref), int(eff_cz), int(flags), float(eps),
        )
    except Exception:
        return None


def dispatch_plugin_diff_transformer(
    cur_mod: Any,
    a: Any,
    s_cond: Any,
    *,
    weights: dict[str, Any] | None,
    n_blocks: int,
    n_heads: int,
    head_dim: int,
    z: Any | None = None,
    hoisted_bias: Any | None = None,
    seq_mask: Any | None = None,
    is_double_gated: bool = False,
    has_qk_norm: bool = False,
    has_post_lnorm: bool = False,
    eps: float = 1e-5,
    scale: float = 0.0,
    weight_cache: MpsWeightCache | None = None,
) -> Any | None:
    """Fail-open MPS dispatch helper for AF3/Boltz-2/Protenix/OpenFold3 ``DiffusionTransformer``."""
    import torch
    from ariax_formers.core import backends as afm_backends

    if is_double_gated or has_qk_norm or has_post_lnorm:
        return None
    if z is not None and hoisted_bias is not None:
        return None
    if afm_env.is_disabled() or getattr(cur_mod, "training", False) or torch.is_grad_enabled():
        return None
    if not (isinstance(a, torch.Tensor) and isinstance(s_cond, torch.Tensor) and isinstance(weights, dict)):
        return None
    if a.device.type != "mps" or s_cond.device != a.device:
        return None
    if a.dtype not in (torch.float32, torch.float16, torch.bfloat16) or s_cond.dtype != a.dtype:
        return None
    if a.ndim != 3 or int(n_heads) < 1 or int(n_heads) > 32 or int(head_dim) < 1 or int(head_dim) > 128:
        return None
    if _any_tensor_requires_grad(a, s_cond, z, hoisted_bias, seq_mask, weights) or _mod_has_trainable_params(cur_mod):
        return None
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return None
    mps_opt_in = _mps_auto_build_allowed(afm_backend)
    if not afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in):
        return None
    ext = _get_ext(require=False, auto_build=mps_opt_in)
    if ext is None or not hasattr(ext, "diff_transformer_fwd"):
        return None
    if seq_mask is not None and not _is_binary_mask_tensor(seq_mask):
        return None
    if not _check_mps_mem_fit(int(a.numel()) * max(int(a.element_size()), 2) * 16):
        return None

    try:
        bsz, l_dim, _c_a = (int(x) for x in a.shape)
        dt = a.dtype
        dev = a.device
        wcache = GLOBAL_MPS_WEIGHT_CACHE if weight_cache is None else weight_cache

        s_eff = s_cond
        if s_eff.ndim == 2:
            s_eff = s_eff.unsqueeze(0).expand(bsz, -1, -1).contiguous()
        elif s_eff.ndim == 3 and int(s_eff.shape[0]) == 1 and bsz > 1:
            s_eff = s_eff.expand(bsz, -1, -1).contiguous()
        if s_eff.ndim != 3 or int(s_eff.shape[0]) != bsz or int(s_eff.shape[1]) != l_dim:
            return None

        sm2 = seq_mask.to(device=dev, dtype=torch.float32).contiguous() if seq_mask is not None else None
        if sm2 is not None and sm2.ndim == 1:
            sm2 = sm2.unsqueeze(0)
        if sm2 is not None and int(sm2.shape[0]) == 1 and bsz > 1:
            sm2 = sm2.expand(bsz, -1).contiguous()
        if sm2 is not None and tuple(int(x) for x in sm2.shape) != (bsz, l_dim):
            return None

        z_eff = z
        if z_eff is not None:
            if z_eff.dtype != dt or z_eff.device != dev:
                return None
            if z_eff.ndim == 3:
                z_eff = z_eff.unsqueeze(0).expand(bsz, -1, -1, -1).contiguous()
            elif z_eff.ndim == 4 and int(z_eff.shape[0]) == 1 and bsz > 1:
                z_eff = z_eff.expand(bsz, -1, -1, -1).contiguous()

        hb_eff = hoisted_bias
        if hb_eff is not None:
            if hb_eff.dtype != dt or hb_eff.device != dev:
                return None
            if hb_eff.ndim == 4:
                hb_eff = hb_eff.unsqueeze(0).expand(bsz, -1, -1, -1, -1).contiguous()
            elif hb_eff.ndim == 5 and int(hb_eff.shape[0]) == 1 and bsz > 1:
                hb_eff = hb_eff.expand(bsz, -1, -1, -1, -1).contiguous()

        def _req(k: str, target_dt: Any) -> Any | None:
            t = weights.get(k)
            return _mps_cast_w(t, dev, target_dt, owner=cur_mod, name=k, cache=wcache) if isinstance(t, torch.Tensor) else None

        def _opt(k: str, target_dt: Any) -> Any | None:
            t = weights.get(k)
            return _mps_cast_w(t, dev, target_dt, owner=cur_mod, name=k, cache=wcache) if isinstance(t, torch.Tensor) else None

        flat: list[Any | None] = []
        h_ff_ref = None
        for bi in range(int(n_blocks)):
            p = f"b{bi}"
            for bad_b in (f"{p}.apb.z.b", f"{p}.apb.k.b", f"{p}.apb.v.b", f"{p}.apb.g.b", f"{p}.ct.a.b", f"{p}.ct.b.b"):
                if isinstance(weights.get(bad_b), torch.Tensor):
                    return None
            a_lg = _opt(f"{p}.apb.adaln.ln_s.w", torch.float32)
            a_lb = _opt(f"{p}.apb.adaln.ln_s.b", torch.float32)
            a_ws = _req(f"{p}.apb.adaln.gamma.w", dt)
            a_bs = _opt(f"{p}.apb.adaln.gamma.b", dt)
            a_wb = _req(f"{p}.apb.adaln.beta.w", dt)
            a_bb = _opt(f"{p}.apb.adaln.beta.b", dt)
            z_lg = _opt(f"{p}.apb.ln_z.w", torch.float32) if z_eff is not None else None
            z_lb = _opt(f"{p}.apb.ln_z.b", torch.float32) if z_eff is not None else None
            w_pb = _req(f"{p}.apb.z.w", dt) if z_eff is not None else None
            w_q = _req(f"{p}.apb.q.w", dt)
            b_q = _opt(f"{p}.apb.q.b", dt)
            w_k = _req(f"{p}.apb.k.w", dt)
            w_v = _req(f"{p}.apb.v.w", dt)
            w_g = _opt(f"{p}.apb.g.w", dt)
            w_o = _req(f"{p}.apb.o.w", dt)
            b_o = _opt(f"{p}.apb.o.b", dt)
            w_ag = _req(f"{p}.apb.og.w", dt)
            b_ag = _opt(f"{p}.apb.og.b", dt)
            f_lg = _opt(f"{p}.ct.adaln.ln_s.w", torch.float32)
            f_lb = _opt(f"{p}.ct.adaln.ln_s.b", torch.float32)
            f_ws = _req(f"{p}.ct.adaln.gamma.w", dt)
            f_bs = _opt(f"{p}.ct.adaln.gamma.b", dt)
            f_wb = _req(f"{p}.ct.adaln.beta.w", dt)
            f_bb = _opt(f"{p}.ct.adaln.beta.b", dt)
            f_wg = _req(f"{p}.ct.a.w", dt)
            f_wv = _req(f"{p}.ct.b.w", dt)
            f_wd = _req(f"{p}.ct.o.w", dt)
            f_bd = _opt(f"{p}.ct.o.b", dt)
            f_wtg = _req(f"{p}.ct.og.w", dt)
            f_btg = _opt(f"{p}.ct.og.b", dt)
            if a_lg is None or f_lg is None:
                return None
            if z_eff is not None and z_lg is None:
                return None
            if (a_lb is not None and a_lg is None) or (z_lb is not None and z_lg is None) or (f_lb is not None and f_lg is None):
                return None
            req_list = [a_ws, a_wb, w_q, w_k, w_v, w_o, w_ag, f_ws, f_wb, f_wg, f_wv, f_wd, f_wtg]
            if z_eff is not None:
                req_list.append(w_pb)
            if any(t is None for t in req_list):
                return None
            cur_hff = int(f_wg.shape[0])
            if h_ff_ref is None:
                h_ff_ref = cur_hff
            elif cur_hff != h_ff_ref:
                return None
            blk_slots = [
                a_lg, a_lb, a_ws, a_bs, a_wb, a_bb,
                z_lg, z_lb, w_pb,
                w_q, b_q, w_k, w_v, w_g, w_o, b_o, w_ag, b_ag,
                f_lg, f_lb, f_ws, f_bs, f_wb, f_bb,
                f_wg, f_wv, f_wd, f_bd, f_wtg, f_btg,
            ]
            assert len(blk_slots) == _DIFF_WEIGHTS_PER_BLOCK
            flat.extend(blk_slots)

        if h_ff_ref is None:
            return None
        flags = 0
        if z_eff is not None:
            flags |= DTRANS_FLAG_HAS_Z
        elif hb_eff is not None:
            flags |= DTRANS_FLAG_HAS_HOISTED_BIAS
            if int(hb_eff.shape[2]) == int(n_heads) and int(hb_eff.shape[3]) == l_dim and int(hb_eff.shape[4]) == l_dim:
                flags |= DTRANS_FLAG_BIAS_BHLL
        if sm2 is not None:
            flags |= DTRANS_FLAG_HAS_SEQ_MASK
        w8_scope = afm_env.w8_scope()
        if (
            afm_backends.configured_precision() == "fast"
            and w8_scope in ("diff", "all")
            and w8_bridge_ready(dev)
        ):
            w8_out = diff_transformer_w8_fwd(
                a, s_eff, flat,
                z=z_eff, hoisted_bias=hb_eff, seq_mask=sm2,
                n_blocks=int(n_blocks), n_heads=int(n_heads), head_dim=int(head_dim),
                h_ff=int(h_ff_ref), flags=int(flags), eps=float(eps), scale=float(scale),
                owner=cur_mod,
            )
            if w8_out is not None:
                return w8_out
        return ext.diff_transformer_fwd(
            a, s_eff, z_eff, hb_eff, sm2, flat,
            int(n_blocks), int(n_heads), int(head_dim), int(h_ff_ref),
            int(flags), float(eps), float(scale),
        )
    except Exception:
        return None


def dispatch_plugin_cond_trans(
    cur_mod: Any,
    a: Any,
    s_cond: Any,
    *,
    w_s: Any,
    w_b: Any,
    w_gate: Any,
    w_val: Any,
    w_down: Any,
    w_out_gate: Any,
    s_ln_g: Any | None = None,
    s_ln_b: Any | None = None,
    b_s: Any | None = None,
    b_b: Any | None = None,
    b_out_gate: Any | None = None,
    is_double_gated: bool = False,
    add_residual: bool = True,
    eps: float = 1e-5,
) -> Any | None:
    """Fail-open MPS dispatch helper for standard AF3 SwiGLU ``ConditionedTransitionBlock``.

    Explicitly declines BoltzGen double-gated ``ConditionedTransitionBlock`` variants
    (``is_double_gated=True``) because ``afm_metal_cond_trans_v1`` implements standard SwiGLU.
    """
    import torch
    from ariax_formers.core import backends as afm_backends

    if is_double_gated:
        return None
    if afm_env.is_disabled() or getattr(cur_mod, "training", False) or torch.is_grad_enabled():
        return None
    if not (isinstance(a, torch.Tensor) and isinstance(s_cond, torch.Tensor)):
        return None
    if a.device.type != "mps" or s_cond.device != a.device:
        return None
    if a.dtype not in (torch.float32, torch.float16, torch.bfloat16) or s_cond.dtype != a.dtype:
        return None
    if _any_tensor_requires_grad(
        a, s_cond, s_ln_g, s_ln_b, w_s, b_s, w_b, b_b, w_gate, w_val, w_down, w_out_gate, b_out_gate
    ) or _mod_has_trainable_params(cur_mod):
        return None
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return None
    mps_opt_in = _mps_auto_build_allowed(afm_backend)
    if not afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in):
        return None
    ext = _get_ext(require=False, auto_build=mps_opt_in)
    if ext is None or not hasattr(ext, "cond_trans_fwd"):
        return None
    try:
        flags = CTRANS_FLAG_ADD_RESIDUAL if add_residual else 0
        if s_ln_g is not None:
            flags |= CTRANS_FLAG_HAS_S_LN
            if s_ln_b is not None:
                flags |= CTRANS_FLAG_HAS_S_LN_BIAS
        if b_s is not None:
            flags |= CTRANS_FLAG_HAS_B_S
        if b_b is not None:
            flags |= CTRANS_FLAG_HAS_B_B
        if b_out_gate is not None:
            flags |= CTRANS_FLAG_HAS_B_OUT_GATE
        w8_scope = afm_env.w8_scope()
        if (
            afm_backends.configured_precision() == "fast"
            and w8_scope in ("diff", "all")
            and w8_bridge_ready(a.device)
        ):
            w8_out = cond_trans_w8_fwd(
                a, s_cond, w_s, w_b, w_gate, w_val, w_down, w_out_gate,
                s_ln_g=s_ln_g, s_ln_b=s_ln_b, b_s=b_s, b_b=b_b, b_out_gate=b_out_gate,
                eps=float(eps), flags=int(flags), owner=cur_mod,
            )
            if w8_out is not None:
                return w8_out
        return ext.cond_trans_fwd(
            a, s_cond, _to_f32_opt(s_ln_g), _to_f32_opt(s_ln_b),
            w_s, b_s, w_b, b_b, w_gate, w_val, w_down, w_out_gate, b_out_gate,
            float(eps), int(flags),
        )
    except Exception:
        return None


def dispatch_plugin_atom_window_attn(
    cur_mod: Any,
    q: Any,
    k: Any,
    v: Any,
    *,
    pair_bias: Any | None = None,
    mask: Any | None = None,
    gate: Any | None = None,
    sliding_window: bool = False,
    window_radius: int = 0,
    scale: float = 0.0,
    write_lse: bool = False,
) -> tuple[Any, Any] | None:
    """Fail-open MPS dispatch helper for AtomWindowAttention and BioEmu2 SWA."""
    import torch
    from ariax_formers.core import backends as afm_backends

    if afm_env.is_disabled() or getattr(cur_mod, "training", False) or torch.is_grad_enabled():
        return None
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        return None
    if q.device.type != "mps" or k.device != q.device or v.device != q.device:
        return None
    if q.dtype not in (torch.float32, torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    if _any_tensor_requires_grad(q, k, v, pair_bias, mask, gate) or _mod_has_trainable_params(cur_mod):
        return None
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return None
    mps_opt_in = _mps_auto_build_allowed(afm_backend)
    if not afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in):
        return None
    ext = _get_ext(require=False, auto_build=mps_opt_in)
    if ext is None or not hasattr(ext, "atom_window_attn_fwd"):
        return None
    if mask is not None and not _is_binary_mask_tensor(mask):
        return None
    try:
        flags = AWATTN_FLAG_SLIDING_WINDOW if sliding_window else 0
        if pair_bias is not None:
            flags |= AWATTN_FLAG_HAS_BIAS
        if mask is not None:
            flags |= AWATTN_FLAG_HAS_MASK
        if gate is not None:
            flags |= AWATTN_FLAG_HAS_GATE
        if write_lse:
            flags |= AWATTN_FLAG_WRITE_LSE
        return ext.atom_window_attn_fwd(
            q, k, v, pair_bias, _to_f32_opt(mask), gate,
            int(window_radius), int(flags), float(scale), bool(write_lse),
        )
    except Exception:
        return None


# ============================================================================
# Wave 4 Flag Constants & Python Wrappers (4A/4B/4C/4D)
# ============================================================================

IPA_V2_FLAG_HAS_PAIR_BIAS = 1 << 0
IPA_V2_FLAG_HAS_PAIR_VAL = 1 << 1
IPA_V2_FLAG_HAS_MASK = 1 << 2
IPA_V2_FLAG_RAW_HEAD_W = 1 << 3
IPA_V2_FLAG_BF16_IO = 1 << 4
IPA_V2_FLAG_NO_PAIR_TERM_SCALE = 1 << 5

SM_FLAG_HAS_MASK = 1 << 0
SM_FLAG_RAW_HEAD_W = 1 << 1
SM_FLAG_SHARED_WEIGHTS = 1 << 2
SM_FLAG_WRITE_TRAJ = 1 << 3
SM_FLAG_HAS_INIT_FRAME = 1 << 4

MPNN_FLAG_SHARED_GRAPH = 1 << 0
MPNN_FLAG_TIE_GROUPS = 1 << 1
MPNN_FLAG_SIMULTANEOUS_GROUPS = 1 << 2
MPNN_FLAG_EXTERNAL_NOISE = 1 << 3
MPNN_FLAG_LIGAND_MODE = 1 << 4
MPNN_FLAG_RETURN_LOG_PROBS = 1 << 5
MPNN_FLAG_RETURN_PROBS = 1 << 6
MPNN_FLAG_FAST_BF16 = 1 << 7
MPNN_FLAG_RETURN_LOGITS = 1 << 8

EDGE_KNN_FLAG_EXCLUDE_SELF = 1 << 0
EDGE_KNN_FLAG_COMPUTE_RBF = 1 << 1
EDGE_KNN_FLAG_COMPUTE_UNIT = 1 << 2

EDGE_FLAG_BF16_IO = 1 << 0
EDGE_FLAG_HAS_EDGE_BIAS = 1 << 1
EDGE_FLAG_HAS_MASK = 1 << 2
EDGE_FLAG_HAS_EDGE_FEAT = 1 << 3
EDGE_FLAG_HAS_GATE = 1 << 4
EDGE_FLAG_GATE_SIGMOID = 1 << 5

EDGE_REDUCE_SUM = 0
EDGE_REDUCE_MEAN = 1
EDGE_REDUCE_MAX = 2


def _pack_u64_to_i64(val: int) -> int:
    u = int(val) & 0xFFFFFFFFFFFFFFFF
    return struct.unpack("<q", struct.pack("<Q", u))[0]


def ipa_fwd_v2_native(
    q_s: Any,
    k_s: Any,
    v_s: Any,
    *,
    q_pts: Any | None = None,
    k_pts: Any | None = None,
    v_pts: Any | None = None,
    rot: Any | None = None,
    trans: Any | None = None,
    head_w: Any | None = None,
    pair_bias: Any | None = None,
    z: Any | None = None,
    mask: Any | None = None,
    flags: int = 0,
    s_sc: float = 0.0,
    s_pt: float = 0.0,
    s_pr: float = 0.0,
    eps: float = 1e-8,
    write_lse: bool = False,
) -> tuple[Any, Any, Any, Any, Any]:
    """Direct strict-FP32 (or BF16_IO) Flash-IPA v2 forward on MPS."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.ipa_fwd_v2(
        q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, _to_f32_opt(mask),
        int(flags), float(s_sc), float(s_pt), float(s_pr), float(eps), bool(write_lse),
    )


def ipa_bwd_v2_native(
    q_s: Any,
    k_s: Any,
    v_s: Any,
    lse: Any,
    *,
    q_pts: Any | None = None,
    k_pts: Any | None = None,
    v_pts: Any | None = None,
    rot: Any | None = None,
    trans: Any | None = None,
    head_w: Any | None = None,
    pair_bias: Any | None = None,
    z: Any | None = None,
    mask: Any | None = None,
    out_s: Any | None = None,
    out_pts_l: Any | None = None,
    out_pts_n: Any | None = None,
    d_out_s: Any | None = None,
    d_out_pts_l: Any | None = None,
    d_out_pts_n: Any | None = None,
    d_out_z: Any | None = None,
    flags: int = 0,
    s_sc: float = 0.0,
    s_pt: float = 0.0,
    s_pr: float = 0.0,
    eps: float = 1e-8,
    need_mask: int = 0x7FF,
) -> list[Any]:
    """Direct deterministic Flash-IPA v2 backward on MPS."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.ipa_bwd_v2(
        q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, _to_f32_opt(mask),
        out_s, out_pts_l, out_pts_n, lse, d_out_s, d_out_pts_l, d_out_pts_n, d_out_z,
        int(flags), float(s_sc), float(s_pt), float(s_pr), float(eps), int(need_mask),
    )


def ipa_v2(
    q_s: Any,
    k_s: Any,
    v_s: Any,
    *,
    q_pts: Any | None = None,
    k_pts: Any | None = None,
    v_pts: Any | None = None,
    rot: Any | None = None,
    trans: Any | None = None,
    head_w: Any | None = None,
    pair_bias: Any | None = None,
    z: Any | None = None,
    mask: Any | None = None,
    raw_head_weights: bool = False,
    no_pair_term_scale: bool = False,
    logit_scale_scalar: float = 0.0,
    logit_scale_point: float = 0.0,
    logit_scale_pair: float = 0.0,
    eps: float = 1e-8,
) -> tuple[Any, Any, Any, Any]:
    """Autograd-enabled strict-FP32 / BF16_IO Flash-IPA v2 on MPS."""
    import torch

    ext = _get_ext(require=True, auto_build=True)
    flags = 0
    if q_s.dtype == torch.bfloat16:
        flags |= IPA_V2_FLAG_BF16_IO
    if pair_bias is not None:
        flags |= IPA_V2_FLAG_HAS_PAIR_BIAS
    if z is not None and int(z.shape[-1]) > 0:
        flags |= IPA_V2_FLAG_HAS_PAIR_VAL
    if mask is not None:
        flags |= IPA_V2_FLAG_HAS_MASK
    if raw_head_weights:
        flags |= IPA_V2_FLAG_RAW_HEAD_W
    if no_pair_term_scale:
        flags |= IPA_V2_FLAG_NO_PAIR_TERM_SCALE
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False)
        for t in (q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z)
    )
    if not need_grad:
        out_s, out_pl, out_pn, out_z, _lse = ext.ipa_fwd_v2(
            q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, _to_f32_opt(mask),
            flags, float(logit_scale_scalar), float(logit_scale_point), float(logit_scale_pair), float(eps), False,
        )
        return out_s, out_pl, out_pn, out_z
    return _mps_autograd.make_ipa_v2_fn(ext).apply(
        q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, mask,
        flags, float(logit_scale_scalar), float(logit_scale_point), float(logit_scale_pair), float(eps),
    )


def structure_module_fwd(
    s: Any,
    z: Any,
    flat_weights: list[Any | None],
    *,
    rot: Any | None = None,
    trans: Any | None = None,
    mask: Any | None = None,
    n_iters: int = 8,
    n_weight_layers: int | None = None,
    h_ipa: int,
    c_h: int,
    n_qp: int,
    n_vp: int,
    flags: int = 0,
    eps: float = 1e-5,
    ipa_eps: float = 1e-8,
) -> tuple[Any, Any, Any, Any, Any]:
    """Single-encoder N-iteration AlphaFold2/OpenFold StructureModule forward on MPS."""
    ext = _get_ext(require=True, auto_build=True)
    eff_layers = 1 if (flags & SM_FLAG_SHARED_WEIGHTS) else int(n_iters)
    if n_weight_layers is not None:
        eff_layers = int(n_weight_layers)
    eff_flags = int(flags)
    if rot is not None or trans is not None:
        eff_flags |= SM_FLAG_HAS_INIT_FRAME
    if mask is not None:
        eff_flags |= SM_FLAG_HAS_MASK
    return ext.structure_module_fwd(
        s, z, rot, trans, _to_f32_opt(mask), flat_weights,
        int(n_iters), eff_layers, int(h_ipa), int(c_h), int(n_qp), int(n_vp),
        eff_flags, float(eps), float(ipa_eps),
    )


def mpnn_encode(
    slab: Any,
    mask: Any,
    *,
    X_backbone: Any | None = None,
    residue_idx: Any | None = None,
    chain_labels: Any | None = None,
    h_V_in: Any | None = None,
    h_E_in: Any | None = None,
    E_idx_in: Any | None = None,
    B: int,
    L: int,
    K: int,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Full 3-layer MPNN encoder on MPS."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.mpnn_encode_fwd(
        slab, X_backbone, _to_f32_opt(mask), residue_idx, chain_labels,
        h_V_in, h_E_in, E_idx_in,
        int(B), int(L), int(K), int(flags), float(scale), float(eps),
    )


def mpnn_decode_sample(
    slab: Any,
    h_V_enc: Any,
    h_E_enc: Any,
    E_idx: Any,
    mask: Any,
    chain_mask: Any,
    S_in: Any,
    *,
    decoding_order: Any | None = None,
    bias: Any | None = None,
    temperature: Any | None = None,
    omit_aa_mask: Any | None = None,
    group_offsets: Any | None = None,
    group_nodes: Any | None = None,
    group_weights: Any | None = None,
    u_or_gumbel: Any | None = None,
    seed: int = 0,
    rng_offset: int = 0,
    sample_mode: int = 0,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> tuple[Any, Any, Any, Any]:
    """Full 3-layer W1-factorized autoregressive MPNN decoder + sampler on MPS."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.mpnn_decode_sample_fwd(
        slab, h_V_enc, h_E_enc, E_idx, _to_f32_opt(mask), _to_f32_opt(chain_mask), S_in,
        decoding_order, _to_f32_opt(bias), _to_f32_opt(temperature), omit_aa_mask,
        group_offsets, group_nodes, _to_f32_opt(group_weights), _to_f32_opt(u_or_gumbel),
        _pack_u64_to_i64(seed), _pack_u64_to_i64(rng_offset),
        int(sample_mode), int(flags), float(scale), float(eps),
    )


def mpnn_full(
    slab: Any,
    mask: Any,
    chain_mask: Any,
    S_in: Any,
    *,
    X_backbone: Any | None = None,
    residue_idx: Any | None = None,
    chain_labels: Any | None = None,
    h_V_in: Any | None = None,
    h_E_in: Any | None = None,
    E_idx_in: Any | None = None,
    decoding_order: Any | None = None,
    bias: Any | None = None,
    temperature: Any | None = None,
    omit_aa_mask: Any | None = None,
    group_offsets: Any | None = None,
    group_nodes: Any | None = None,
    group_weights: Any | None = None,
    u_or_gumbel: Any | None = None,
    K: int,
    seed: int = 0,
    rng_offset: int = 0,
    sample_mode: int = 0,
    flags: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Single-encoder full 3-Enc + 3-Dec MPNN encode+decode+sample on MPS."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.mpnn_full_fwd(
        slab, X_backbone, _to_f32_opt(mask), residue_idx, chain_labels,
        h_V_in, h_E_in, E_idx_in, _to_f32_opt(chain_mask), S_in,
        decoding_order, _to_f32_opt(bias), _to_f32_opt(temperature), omit_aa_mask,
        group_offsets, group_nodes, _to_f32_opt(group_weights), _to_f32_opt(u_or_gumbel),
        int(K), _pack_u64_to_i64(seed), _pack_u64_to_i64(rng_offset),
        int(sample_mode), int(flags), float(scale), float(eps),
    )


def edge_knn_build(
    coords_q: Any,
    coords_k: Any,
    *,
    mask_q: Any | None = None,
    mask_k: Any | None = None,
    K: int,
    num_rbf: int = 0,
    rbf_min: float = 2.0,
    rbf_max: float = 22.0,
    rbf_sigma: float = 0.0,
    eps: float = 1e-6,
    flags: int = 0,
) -> tuple[Any, Any, Any, Any, Any]:
    """Native Metal sparse kNN + RBF + unit-vector builder on MPS (returns i32/f32 tensors)."""
    ext = _get_ext(require=True, auto_build=True)
    return ext.edge_knn_build(
        coords_q, coords_k, _to_f32_opt(mask_q), _to_f32_opt(mask_k),
        int(K), int(num_rbf), float(rbf_min), float(rbf_max), float(rbf_sigma), float(eps), int(flags),
    )


def edge_attn(
    q: Any,
    k: Any,
    v: Any,
    nbr_idx: Any,
    *,
    edge_bias: Any | None = None,
    nbr_mask: Any | None = None,
    scale: float = 0.0,
    flags: int | None = None,
) -> Any:
    """Autograd-enabled native deterministic sparse edge multi-head attention on MPS."""
    import torch

    ext = _get_ext(require=True, auto_build=True)
    eff_flags = 0 if flags is None else int(flags)
    if flags is None:
        if q.dtype == torch.bfloat16:
            eff_flags |= EDGE_FLAG_BF16_IO
        if edge_bias is not None:
            eff_flags |= EDGE_FLAG_HAS_EDGE_BIAS
        if nbr_mask is not None:
            eff_flags |= EDGE_FLAG_HAS_MASK
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False) for t in (q, k, v, edge_bias)
    )
    if not need_grad:
        out, _lse = ext.edge_attn_fwd(
            q, k, v, nbr_idx, edge_bias, _to_f32_opt(nbr_mask), float(scale), eff_flags
        )
        return out
    return _mps_autograd.make_edge_attn_fn(ext).apply(
        q, k, v, nbr_idx, edge_bias, nbr_mask, float(scale), eff_flags
    )


def edge_reduce(
    src: Any,
    nbr_idx: Any,
    *,
    edge_feat: Any | None = None,
    gate: Any | None = None,
    gate_sigmoid: bool = False,
    nbr_mask: Any | None = None,
    reduce_op: int = EDGE_REDUCE_SUM,
    flags: int | None = None,
) -> Any:
    """Autograd-enabled native deterministic sparse edge message reduce on MPS."""
    import torch

    ext = _get_ext(require=True, auto_build=True)
    eff_flags = 0 if flags is None else int(flags)
    if flags is None and src.dtype == torch.bfloat16:
        eff_flags |= EDGE_FLAG_BF16_IO
    if edge_feat is not None:
        eff_flags |= EDGE_FLAG_HAS_EDGE_FEAT
    if gate is not None:
        eff_flags |= EDGE_FLAG_HAS_GATE
        if gate_sigmoid:
            eff_flags |= EDGE_FLAG_GATE_SIGMOID
    if nbr_mask is not None:
        eff_flags |= EDGE_FLAG_HAS_MASK
    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False) for t in (src, edge_feat, gate)
    )
    if not need_grad:
        out, _am = ext.edge_reduce_fwd(
            src, nbr_idx, edge_feat, gate, _to_f32_opt(nbr_mask), int(reduce_op), eff_flags
        )
        return out
    return _mps_autograd.make_edge_reduce_fn(ext).apply(
        src, nbr_idx, edge_feat, gate, nbr_mask, int(reduce_op), eff_flags
    )


# ============================================================================
# Wave 5A: Opt-In Metal W8A16 Quantization, Slab Cache & Fused GEMM / SwiGLU
# ============================================================================

W8_FMT_NONE = 0
W8_FMT_INT8_G128 = 1
W8_FMT_E4M3_G32 = 2

W8_SCALE_BF16 = 0
W8_SCALE_UE8M0 = 1

W8_ROLE_NONE = 0
W8_ROLE_ESMC_QKV = 1
W8_ROLE_ESMC_O = 2
W8_ROLE_ESMC_FFN_UP = 3
W8_ROLE_ESMC_FFN_DOWN = 4
W8_ROLE_DIFF_QKV = 5
W8_ROLE_DIFF_O = 6
W8_ROLE_DIFF_FFN_UP = 7
W8_ROLE_DIFF_FFN_DOWN = 8
W8_ROLE_DIFF_COND = 9
W8_ROLE_GENERIC = 10

W8_FLAG_FAST_MODE = 1 << 0
W8_FLAG_OPT_IN = 1 << 1
W8_FLAG_REQUIRES_GRAD = 1 << 2
W8_FLAG_SWIGLU = 1 << 3
W8_FLAG_HAS_BIAS = 1 << 4
W8_FLAG_OUT_FP32 = 1 << 5
W8_FLAG_X_IN_FP32 = 1 << 6
W8_FLAG_OUT_FP16 = 1 << 7
W8_FLAG_X_IN_FP16 = 1 << 8

W8_CAP_BIT_INT8_G128 = 1 << 11
W8_CAP_BIT_E4M3_G32 = 1 << 12

_W8_VALID_SCOPES: frozenset[str] = frozenset({"esmc", "diff", "all"})
_W8_ESMC_ROLES: frozenset[int] = frozenset({1, 2, 3, 4})
_W8_DIFF_ROLES: frozenset[int] = frozenset({5, 6, 7, 8, 9})
_W8_FORBIDDEN_SUB8_TOKENS: tuple[str, ...] = ("e4m0", "e4m2", "int4", "fp4", "nf4", "mxfp4", "sub8")
_W8_QUERY_KEYS: tuple[str, ...] = (
    "padded_in",
    "n_groups",
    "weight_off",
    "scale_off",
    "bias_off",
    "weight_bytes",
    "scale_bytes",
    "slab_bytes",
)

_W8_CACHE_LOCK = threading.RLock()
_W8_SLAB_CACHE: dict[tuple[Any, ...], tuple[Any, tuple[Any, ...]]] = {}
_W8_SLAB_META_LOCK = threading.Lock()
_W8_SLAB_META: dict[int, tuple[Any | None, tuple[int, int, int, int, int, int, int]]] = {}
_W8_STATS: dict[str, int] = {
    "hits": 0,
    "misses": 0,
    "packs": 0,
    "fwds": 0,
    "mps_kernel_hits": 0,
}
_W8_MAX_CACHE_ENTRIES = 1024


def _w8_cleanup_slab_meta(slab_id: int, ref: Any) -> None:
    with _W8_SLAB_META_LOCK:
        cur = _W8_SLAB_META.get(slab_id)
        if cur is not None and cur[0] is ref:
            _W8_SLAB_META.pop(slab_id, None)


def _w8_record_slab_meta(
    slab: Any,
    meta: tuple[int, int, int, int, int, int, int],
) -> None:
    import weakref

    slab_id = id(slab)
    try:
        ref: Any | None = weakref.ref(slab)
    except TypeError:
        ref = None
    with _W8_SLAB_META_LOCK:
        _W8_SLAB_META[slab_id] = (ref, meta)
    if ref is not None:
        try:
            weakref.finalize(slab, _w8_cleanup_slab_meta, slab_id, ref)
        except TypeError:
            pass
    try:
        setattr(slab, "_afm_w8_meta", meta)
    except Exception:
        pass


def _w8_lookup_slab_meta(slab: Any) -> tuple[int, int, int, int, int, int, int] | None:
    attr_meta = getattr(slab, "_afm_w8_meta", None)
    if isinstance(attr_meta, tuple) and len(attr_meta) == 7:
        return attr_meta
    with _W8_SLAB_META_LOCK:
        rec = _W8_SLAB_META.get(id(slab))
        if rec is None:
            return None
        ref, meta = rec
        if ref is not None and ref() is not slab:
            _W8_SLAB_META.pop(id(slab), None)
            return None
        return meta


def _any_w8_tensor_has_grad(*items: Any) -> bool:
    """Unconditionally check ``requires_grad`` / ``grad_fn`` even under ``no_grad()``."""
    import torch

    for item in items:
        if isinstance(item, torch.Tensor):
            if bool(item.requires_grad) or getattr(item, "grad_fn", None) is not None:
                return True
        elif isinstance(item, (list, tuple)):
            if _any_w8_tensor_has_grad(*item):
                return True
        elif isinstance(item, dict):
            if _any_w8_tensor_has_grad(*item.values()):
                return True
    return False


def _w8_validate_swiglu_bias(bias: Any | None, h_dim: int, name: str, torch_mod: Any) -> bool:
    """Validate optional SwiGLU bias independently; returns True iff non-empty bias present."""
    if bias is None or int(bias.numel()) == 0:
        return False
    if (
        not isinstance(bias, torch_mod.Tensor)
        or bias.ndim != 1
        or int(bias.shape[0]) != h_dim
        or bias.dtype not in (torch_mod.bfloat16, torch_mod.float16, torch_mod.float32)
    ):
        raise ValueError(
            f"w8_swiglu_mps: {name} must be 1D bfloat16/float16/float32 of length {h_dim}, "
            f"got shape={tuple(int(d) for d in getattr(bias, 'shape', ()))}, "
            f"dtype={getattr(bias, 'dtype', None)}"
        )
    return True


def _w8_sweep_dead_cache_entries_locked() -> None:
    dead_keys = [
        k
        for k, (_slab, saved_refs) in _W8_SLAB_CACHE.items()
        if any(r is not None and r() is None for r in saved_refs)
    ]
    for k in dead_keys:
        _W8_SLAB_CACHE.pop(k, None)


def parse_w8_format(fmt: str | None = None) -> tuple[int, int, str]:
    """Parse ``AFM_W8_FORMAT`` into ``(format_id, scale_dtype, canonical_name)``."""
    raw = (afm_env.w8_format() if fmt is None else str(fmt)).strip().lower() or "e4m3_g32"
    if any(tok in raw for tok in _W8_FORBIDDEN_SUB8_TOKENS):
        raise ValueError(f"Sub-8-bit quantization format rejected: {raw!r}")
    if raw == "int8_g128":
        return (W8_FMT_INT8_G128, W8_SCALE_BF16, "int8_g128")
    if raw in ("e4m3_g32", "e4m3_g32_ue8m0"):
        return (W8_FMT_E4M3_G32, W8_SCALE_UE8M0, "e4m3_g32_ue8m0")
    if raw == "e4m3_g32_bf16":
        return (W8_FMT_E4M3_G32, W8_SCALE_BF16, "e4m3_g32_bf16")
    raise ValueError(
        f"Unsupported AFM_W8_FORMAT={raw!r}; expected one of "
        "'e4m3_g32', 'e4m3_g32_ue8m0', 'e4m3_g32_bf16', or 'int8_g128'."
    )


def _check_w8_firewall(*, requires_grad: bool = False, role: int = 0) -> None:
    if afm_env.is_disabled():
        raise RuntimeError("W8A16 precision firewall: disabled by AFM_DISABLE=1")
    if requires_grad:
        raise RuntimeError("W8A16 precision firewall: forbidden when requires_grad=True")
    prec = (afm_env.get_env_str("AFM_PRECISION", default="exact") or "exact").lower()
    if prec != "fast":
        raise RuntimeError("W8A16 precision firewall: requires AFM_PRECISION=fast")
    scope = afm_env.w8_scope()
    if scope not in _W8_VALID_SCOPES:
        raise RuntimeError(
            f"W8A16 precision firewall: requires explicit AFM_W8 in {sorted(_W8_VALID_SCOPES)}, got {scope!r}"
        )
    role_i = int(role)
    if role_i in _W8_ESMC_ROLES and scope not in ("esmc", "all"):
        raise RuntimeError(f"W8A16 precision firewall: role={role_i} incompatible with AFM_W8={scope!r}")
    if role_i in _W8_DIFF_ROLES and scope not in ("diff", "all"):
        raise RuntimeError(f"W8A16 precision firewall: role={role_i} incompatible with AFM_W8={scope!r}")


def w8_enabled_for_role(
    role: int = W8_ROLE_GENERIC,
    *,
    requires_grad: bool = False,
    training: bool = False,
    check_grad_mode: bool = False,
) -> bool:
    """Return True iff the W8A16 precision firewall permits *role* right now."""
    if training:
        return False
    if check_grad_mode:
        import torch

        if torch.is_grad_enabled():
            return False
    try:
        _check_w8_firewall(requires_grad=requires_grad, role=role)
        return True
    except RuntimeError:
        return False


def w8_capabilities() -> int:
    """Return native Metal W8A16 capability bitmask (0 if unavailable)."""
    ext = _get_ext(require=False, auto_build=False)
    if ext is None or not hasattr(ext, "w8_capabilities"):
        return 0
    try:
        return int(ext.w8_capabilities())
    except Exception:
        return 0


def w8_bridge_ready(device: Any, fmt: str | None = None) -> bool:
    """Return True iff MPS bridge exports ``w8_*`` ops and advertises *fmt* cap bit."""
    if getattr(device, "type", None) != "mps":
        return False
    ext = _get_ext(require=False, auto_build=False)
    if ext is None or not all(hasattr(ext, name) for name in ("w8_capabilities", "w8_query", "w8_pack", "w8_fwd")):
        return False
    try:
        fmt_id, _sd, _canon = parse_w8_format(fmt)
        need_bit = W8_CAP_BIT_INT8_G128 if fmt_id == W8_FMT_INT8_G128 else W8_CAP_BIT_E4M3_G32
        return bool(int(ext.w8_capabilities()) & need_bit)
    except Exception:
        return False


def w8_query(
    out_features: int,
    in_features: int,
    format_id: int,
    scale_dtype: int,
    flags: int,
    role: int = W8_ROLE_NONE,
) -> dict[str, int] | None:
    """Query 256B-aligned Metal W8A16 slab layout (returns None if bridge absent)."""
    ext = _get_ext(require=False, auto_build=False)
    if ext is None or not hasattr(ext, "w8_query"):
        return None
    vec = ext.w8_query(
        int(out_features),
        int(in_features),
        int(format_id),
        int(scale_dtype),
        int(flags),
        int(role),
    )
    vals = [int(v) for v in vec.tolist()]
    res = dict(zip(_W8_QUERY_KEYS, vals))
    res["status"] = 0
    return res


def w8_pack(
    src_w: Any,
    *,
    src_bias: Any | None = None,
    format_id: int = W8_FMT_E4M3_G32,
    scale_dtype: int = W8_SCALE_UE8M0,
    flags: int = W8_FLAG_FAST_MODE | W8_FLAG_OPT_IN,
    role: int = W8_ROLE_NONE,
) -> Any:
    """Pack a raw 2D MPS weight matrix into an opt-in 256B-aligned W8A16 slab."""
    bias_present = src_bias is not None and int(src_bias.numel()) > 0
    _check_w8_firewall(
        requires_grad=_any_w8_tensor_has_grad(src_w, src_bias),
        role=role,
    )
    if int(flags) & W8_FLAG_REQUIRES_GRAD:
        raise RuntimeError("W8A16 precision firewall: AFM_METAL_W8_FLAG_REQUIRES_GRAD rejected")
    eff_flags = (int(flags) | W8_FLAG_HAS_BIAS) if bias_present else (int(flags) & ~W8_FLAG_HAS_BIAS)
    ext = _get_ext(require=True, auto_build=True)
    if not hasattr(ext, "w8_pack"):
        raise RuntimeError("ariax_formers_mps.w8_pack unavailable in active MPS bridge")
    bias_arg = src_bias if bias_present else None
    if bias_arg is not None:
        import torch

        if bias_arg.dtype != torch.float32:
            bias_arg = bias_arg.to(dtype=torch.float32)
    slab = ext.w8_pack(src_w, bias_arg, int(format_id), int(scale_dtype), eff_flags, int(role))
    _w8_record_slab_meta(
        slab,
        (
            int(format_id),
            int(eff_flags),
            int(src_w.shape[0]),
            int(src_w.shape[1]),
            int(role),
            int(scale_dtype),
            int(slab.numel()),
        ),
    )
    with _W8_CACHE_LOCK:
        _W8_STATS["packs"] += 1
    return slab


def w8_fwd(
    x: Any,
    slab: Any,
    out_features: int,
    in_features: int,
    *,
    format_id: int = W8_FMT_E4M3_G32,
    scale_dtype: int = W8_SCALE_UE8M0,
    flags: int | None = None,
    role: int = W8_ROLE_NONE,
) -> Any:
    """Execute opt-in Metal W8A16 linear / fused-SwiGLU forward GEMM."""
    _check_w8_firewall(
        requires_grad=_any_w8_tensor_has_grad(x, slab),
        role=role,
    )
    meta = _w8_lookup_slab_meta(slab)
    if meta is not None:
        m_fmt, m_flags, m_out, m_in, m_role, m_sd, m_nbytes = meta
        if (
            int(format_id) != m_fmt
            or int(out_features) != m_out
            or int(in_features) != m_in
            or int(role) != m_role
            or int(scale_dtype) != m_sd
            or int(slab.numel()) != m_nbytes
        ):
            raise ValueError(
                f"W8 slab layout mismatch: packed={(m_fmt, m_out, m_in, m_role, m_sd, m_nbytes)} "
                f"vs fwd={(int(format_id), int(out_features), int(in_features), int(role), int(scale_dtype), int(slab.numel()))}"
            )
        if flags is None:
            eff_flags = int(m_flags)
        else:
            eff_flags = int(flags)
            if bool(eff_flags & W8_FLAG_HAS_BIAS) != bool(m_flags & W8_FLAG_HAS_BIAS):
                raise ValueError(
                    f"W8 slab HAS_BIAS flag mismatch: packed flags={m_flags}, fwd flags={eff_flags}"
                )
    else:
        eff_flags = (W8_FLAG_FAST_MODE | W8_FLAG_OPT_IN) if flags is None else int(flags)
    if eff_flags & W8_FLAG_REQUIRES_GRAD:
        raise RuntimeError("W8A16 precision firewall: AFM_METAL_W8_FLAG_REQUIRES_GRAD rejected")
    ext = _get_ext(require=True, auto_build=True)
    if not hasattr(ext, "w8_fwd"):
        raise RuntimeError("ariax_formers_mps.w8_fwd unavailable in active MPS bridge")
    out = ext.w8_fwd(
        x,
        slab,
        int(out_features),
        int(in_features),
        int(format_id),
        int(scale_dtype),
        int(eff_flags),
        int(role),
    )
    if int(x.numel()) > 0:
        with _W8_CACHE_LOCK:
            _W8_STATS["fwds"] += 1
            _W8_STATS["mps_kernel_hits"] += 1
        try:
            from ariax_formers.core.contract import record_dispatch

            op_label = "swiglu" if (int(eff_flags) & W8_FLAG_SWIGLU) else "linear"
            record_dispatch("metal.w8", op_label, "mps")
        except Exception:
            pass
    return out


def w8_cache_stats() -> dict[str, int]:
    """Return thread-safe snapshot of Metal W8A16 slab cache and kernel-hit counters."""
    with _W8_CACHE_LOCK:
        _w8_sweep_dead_cache_entries_locked()
        out = dict(_W8_STATS)
        out["cached_entries"] = len(_W8_SLAB_CACHE)
        return out


def reset_w8_cache_stats(*, clear_cache: bool = False) -> None:
    """Reset W8A16 telemetry counters (optionally clearing cached slabs)."""
    with _W8_CACHE_LOCK:
        for k in _W8_STATS:
            _W8_STATS[k] = 0
        if clear_cache:
            _W8_SLAB_CACHE.clear()


def _w8_tensor_key_part(t: Any | None) -> tuple[Any, ...] | None:
    if t is None:
        return ("none",)
    try:
        ver = int(getattr(t, "_version", -1))
    except RuntimeError:
        # Tensors created in torch.inference_mode() have no version counter.
        return None
    if ver < 0:
        return None
    data_ptr = int(t.data_ptr())
    shape = tuple(int(d) for d in t.shape)
    stride = tuple(int(s) for s in t.stride())
    return (data_ptr, ver, shape, stride, str(t.dtype), str(t.device))


def _w8_weakref_safe(t: Any | None) -> Any | None:
    if t is None:
        return None
    import weakref

    try:
        return weakref.ref(t)
    except TypeError:
        return None


def _w8_refs_match(refs: tuple[Any, ...], objs: tuple[Any, ...]) -> bool:
    for ref, obj in zip(refs, objs):
        if obj is None:
            if ref is not None:
                return False
        elif ref is None or ref() is not obj:
            return False
    return True


def _w8_out_dtype_flag(out_dtype: Any) -> int:
    import torch

    if out_dtype == torch.float32:
        return W8_FLAG_OUT_FP32
    if out_dtype == torch.float16:
        return W8_FLAG_OUT_FP16
    return 0


def _w8_in_dtype_flag(in_dtype: Any) -> int:
    import torch

    if in_dtype == torch.float32:
        return W8_FLAG_X_IN_FP32
    if in_dtype == torch.float16:
        return W8_FLAG_X_IN_FP16
    return 0


def _w8_get_or_pack_slab(
    key: tuple[Any, ...] | None,
    refs_objs: tuple[Any, ...],
    pack_fn: Any,
) -> Any:
    if key is not None:
        refs = tuple(_w8_weakref_safe(o) for o in refs_objs)
        cacheable = all((o is None) or (r is not None) for o, r in zip(refs_objs, refs))
        if cacheable:
            with _W8_CACHE_LOCK:
                entry = _W8_SLAB_CACHE.get(key)
                if entry is not None:
                    slab_cached, saved_refs = entry
                    if _w8_refs_match(saved_refs, refs_objs):
                        _W8_STATS["hits"] += 1
                        return slab_cached
                    _W8_SLAB_CACHE.pop(key, None)
                _w8_sweep_dead_cache_entries_locked()
                _W8_STATS["misses"] += 1
            slab = pack_fn()
            with _W8_CACHE_LOCK:
                _w8_sweep_dead_cache_entries_locked()
                if len(_W8_SLAB_CACHE) >= _W8_MAX_CACHE_ENTRIES:
                    # Drop oldest inserted entry (dict preserves insertion order).
                    _W8_SLAB_CACHE.pop(next(iter(_W8_SLAB_CACHE)))
                _W8_SLAB_CACHE[key] = (slab, refs)
            return slab
    with _W8_CACHE_LOCK:
        _W8_STATS["misses"] += 1
    return pack_fn()


def w8_linear_mps(
    x: Any,
    weight: Any,
    *,
    bias: Any | None = None,
    role: int = W8_ROLE_GENERIC,
    fmt: str | None = None,
    out_dtype: Any | None = None,
    owner: Any | None = None,
    training: bool = False,
    fallback: bool = True,
) -> Any | None:
    """Opt-in cached Metal W8A16 linear projection with strict precision firewall."""
    import torch
    import torch.nn.functional as F

    _ = owner
    act_rg = _any_w8_tensor_has_grad(x)
    wt_rg = _any_w8_tensor_has_grad(weight, bias)
    block_rg = act_rg or (torch.is_grad_enabled() and wt_rg)
    eff_out_dt = x.dtype if out_dtype is None else out_dtype
    can_w8 = (
        not training
        and not block_rg
        and isinstance(x, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and x.device.type == "mps"
        and weight.device == x.device
        and weight.ndim == 2
        and x.ndim >= 2
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and eff_out_dt in (torch.bfloat16, torch.float16, torch.float32)
        and (bias is None or (isinstance(bias, torch.Tensor) and bias.device == x.device and bias.ndim == 1))
        and w8_enabled_for_role(role, requires_grad=block_rg, training=training)
        and w8_bridge_ready(x.device, fmt)
    )
    if not can_w8:
        if fallback:
            return F.linear(x, weight, bias)
        return None

    fmt_id, scale_dtype, _canon = parse_w8_format(fmt)
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    has_bias = bias is not None and int(bias.numel()) > 0
    w_key = _w8_tensor_key_part(weight)
    b_key = _w8_tensor_key_part(bias if has_bias else None)
    cache_key: tuple[Any, ...] | None = None
    if w_key is not None and b_key is not None:
        cache_key = ("lin", w_key, b_key, int(fmt_id), int(scale_dtype), int(role), has_bias)

    pack_flags = W8_FLAG_FAST_MODE | W8_FLAG_OPT_IN | _w8_in_dtype_flag(weight.dtype)
    if has_bias:
        pack_flags |= W8_FLAG_HAS_BIAS

    def _do_pack() -> Any:
        b_arg = None
        if has_bias:
            b_det = bias.detach()
            b_arg = b_det.to(dtype=torch.float32) if b_det.dtype != torch.float32 else b_det
        return w8_pack(
            weight.detach(),
            src_bias=b_arg,
            format_id=fmt_id,
            scale_dtype=scale_dtype,
            flags=pack_flags,
            role=role,
        )

    slab = _w8_get_or_pack_slab(cache_key, (weight, bias if has_bias else None), _do_pack)
    fwd_flags = W8_FLAG_FAST_MODE | W8_FLAG_OPT_IN | _w8_in_dtype_flag(x.dtype) | _w8_out_dtype_flag(eff_out_dt)
    if has_bias:
        fwd_flags |= W8_FLAG_HAS_BIAS
    return w8_fwd(
        x,
        slab,
        out_f,
        in_f,
        format_id=fmt_id,
        scale_dtype=scale_dtype,
        flags=fwd_flags,
        role=role,
    )


def w8_swiglu_mps(
    x: Any,
    w_gate: Any,
    w_up: Any,
    *,
    b_gate: Any | None = None,
    b_up: Any | None = None,
    role: int = W8_ROLE_GENERIC,
    fmt: str | None = None,
    out_dtype: Any | None = None,
    owner: Any | None = None,
    training: bool = False,
    fallback: bool = True,
) -> Any | None:
    """Opt-in cached Metal W8A16 fused SwiGLU (``silu(gate) * up``)."""
    import torch
    import torch.nn.functional as F

    _ = owner
    act_rg = _any_w8_tensor_has_grad(x)
    wt_rg = _any_w8_tensor_has_grad(w_gate, w_up, b_gate, b_up)
    block_rg = act_rg or (torch.is_grad_enabled() and wt_rg)
    eff_out_dt = x.dtype if out_dtype is None else out_dtype
    can_w8 = (
        not training
        and not block_rg
        and isinstance(x, torch.Tensor)
        and isinstance(w_gate, torch.Tensor)
        and isinstance(w_up, torch.Tensor)
        and x.device.type == "mps"
        and w_gate.device == x.device
        and w_up.device == x.device
        and w_gate.ndim == 2
        and w_up.shape == w_gate.shape
        and w_gate.dtype == w_up.dtype
        and x.ndim >= 2
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and w_gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and eff_out_dt in (torch.bfloat16, torch.float16, torch.float32)
        and (b_gate is None or (isinstance(b_gate, torch.Tensor) and b_gate.device == x.device))
        and (b_up is None or (isinstance(b_up, torch.Tensor) and b_up.device == x.device))
        and w8_enabled_for_role(role, requires_grad=block_rg, training=training)
        and w8_bridge_ready(x.device, fmt)
    )
    if not can_w8:
        if fallback:
            return F.silu(F.linear(x, w_gate, b_gate)) * F.linear(x, w_up, b_up)
        return None

    fmt_id, scale_dtype, _canon = parse_w8_format(fmt)
    h_dim, in_f = int(w_gate.shape[0]), int(w_gate.shape[1])
    out_f = 2 * h_dim
    has_bg = _w8_validate_swiglu_bias(b_gate, h_dim, "bias_gate", torch)
    has_bu = _w8_validate_swiglu_bias(b_up, h_dim, "bias_up", torch)
    has_bias = has_bg or has_bu

    wg_key = _w8_tensor_key_part(w_gate)
    wu_key = _w8_tensor_key_part(w_up)
    bg_key = _w8_tensor_key_part(b_gate if has_bg else None)
    bu_key = _w8_tensor_key_part(b_up if has_bu else None)
    cache_key: tuple[Any, ...] | None = None
    if wg_key is not None and wu_key is not None and bg_key is not None and bu_key is not None:
        cache_key = ("swiglu", wg_key, wu_key, bg_key, bu_key, int(fmt_id), int(scale_dtype), int(role), has_bias)

    pack_flags = W8_FLAG_FAST_MODE | W8_FLAG_OPT_IN | W8_FLAG_SWIGLU | _w8_in_dtype_flag(w_gate.dtype)
    if has_bias:
        pack_flags |= W8_FLAG_HAS_BIAS

    def _do_pack() -> Any:
        w_cat = torch.cat((w_gate.detach(), w_up.detach()), dim=0).contiguous()
        b_cat = None
        if has_bias:
            bg_f = (
                b_gate.detach().to(dtype=torch.float32)
                if has_bg
                else torch.zeros((h_dim,), device=x.device, dtype=torch.float32)
            )
            bu_f = (
                b_up.detach().to(dtype=torch.float32)
                if has_bu
                else torch.zeros((h_dim,), device=x.device, dtype=torch.float32)
            )
            b_cat = torch.cat((bg_f, bu_f), dim=0).contiguous()
        return w8_pack(
            w_cat,
            src_bias=b_cat,
            format_id=fmt_id,
            scale_dtype=scale_dtype,
            flags=pack_flags,
            role=role,
        )

    slab = _w8_get_or_pack_slab(
        cache_key,
        (w_gate, w_up, b_gate if has_bg else None, b_up if has_bu else None),
        _do_pack,
    )
    fwd_flags = (
        W8_FLAG_FAST_MODE
        | W8_FLAG_OPT_IN
        | W8_FLAG_SWIGLU
        | _w8_in_dtype_flag(x.dtype)
        | _w8_out_dtype_flag(eff_out_dt)
    )
    if has_bias:
        fwd_flags |= W8_FLAG_HAS_BIAS
    return w8_fwd(
        x,
        slab,
        out_f,
        in_f,
        format_id=fmt_id,
        scale_dtype=scale_dtype,
        flags=fwd_flags,
        role=role,
    )


def esmc_stack_w8_fwd(
    x: Any,
    layers: list[dict[str, Any]],
    *,
    n_heads: int,
    head_dim: int,
    cos_buf: Any | None = None,
    sin_buf: Any | None = None,
    key_mask_u8: Any | None = None,
    seq_id_i32: Any | None = None,
    final_ln_g: Any | None = None,
    final_ln_b: Any | None = None,
    norm_kind: int = NORM_FULL_DIM_LN,
    rope_interleaved: bool = False,
    causal: bool = False,
    ffn_gelu: bool = False,
    rope_base: float = 10000.0,
    eps: float = 1e-5,
    scale: float = 0.0,
    seqlen_offset: int = 0,
    s_combine_weights: Any | None = None,
    fmt: str | None = None,
    owner: Any | None = None,
) -> tuple[Any, Any | None] | None:
    """Opt-in W8A16 ESM-C / ESM2 / ESM3 stack on MPS (returns None to decline)."""
    import math
    import torch
    import torch.nn.functional as F

    off = _validate_seqlen_offset(seqlen_offset, name="esmc_stack_w8_fwd: seqlen_offset")
    if (
        not layers
        or x.device.type != "mps"
        or x.ndim != 3
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or (key_mask_u8 is not None and seq_id_i32 is not None)
        or _any_w8_tensor_has_grad(x)
        or (torch.is_grad_enabled() and _any_w8_tensor_has_grad(layers, final_ln_g, final_ln_b, s_combine_weights))
        or not w8_enabled_for_role(W8_ROLE_ESMC_QKV)
        or not w8_bridge_ready(x.device, fmt)
    ):
        return None

    dev = x.device
    orig_dt = x.dtype
    bsz, seq_len, c_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    hd = int(n_heads) * int(head_dim)
    eff_scale = float(scale) if float(scale) != 0.0 else (1.0 / math.sqrt(float(head_dim)))
    ext = _get_ext(require=False, auto_build=False)
    use_native_attn = (
        cos_buf is None
        and sin_buf is None
        and off == 0
        and ext is not None
        and hasattr(ext, "esmc_attn")
        and head_dim in (64, 128)
    )
    eff_cos, eff_sin = (cos_buf, sin_buf)
    if not use_native_attn and (eff_cos is None or eff_sin is None):
        eff_cos, eff_sin = _build_rope_cos_sin(seq_len, head_dim, rope_base, dev, seqlen_offset=off)

    s_comb_acc: Any | None = None
    cw_t: Any | None = None
    if s_combine_weights is not None:
        cw_t = (
            s_combine_weights.to(device=dev, dtype=torch.float32)
            if isinstance(s_combine_weights, torch.Tensor)
            else torch.tensor(s_combine_weights, dtype=torch.float32, device=dev)
        )
        if cw_t.ndim != 1 or int(cw_t.shape[0]) != len(layers) + 1:
            return None
        s_comb_acc = x.float() * cw_t[0]

    km_u8_c = key_mask_u8.to(device=dev, dtype=torch.uint8).contiguous() if key_mask_u8 is not None else None
    sid_i32_c = seq_id_i32.to(device=dev, dtype=torch.int32).contiguous() if seq_id_i32 is not None else None

    x_cur = x.float()
    for li, raw_layer in enumerate(layers):
        lw = _extract_esmc_layer_weights(raw_layer, ffn_gelu)
        missing_qk_scale = norm_kind != NORM_NONE and (
            lw["q_norm_g"] is None or lw["k_norm_g"] is None
        )
        rms_has_bias = norm_kind == NORM_HEAD_RMS and (
            lw["q_norm_b"] is not None or lw["k_norm_b"] is not None
        )
        if (
            missing_qk_scale
            or rms_has_bias
            or lw["w_qkv"] is None
            or lw["w_o"] is None
            or lw["attn_ln_g"] is None
            or lw["ffn_ln_g"] is None
            or lw["w_gate_or_1"] is None
            or lw["w_down_or_2"] is None
            or (not ffn_gelu and lw["w_val"] is None)
        ):
            return None
        xn = F.layer_norm(
            x_cur,
            (c_dim,),
            lw["attn_ln_g"].float(),
            lw["attn_ln_b"].float() if lw["attn_ln_b"] is not None else None,
            eps,
        ).to(orig_dt)
        qkv = w8_linear_mps(
            xn, lw["w_qkv"], bias=lw["b_qkv"], role=W8_ROLE_ESMC_QKV, fmt=fmt, out_dtype=orig_dt, owner=owner, fallback=False
        )
        if qkv is None:
            return None
        q, k, v = torch.split(qkv, hd, dim=-1)
        q = q.reshape(bsz, seq_len, n_heads, head_dim).contiguous()
        k = k.reshape(bsz, seq_len, n_heads, head_dim).contiguous()
        v = v.reshape(bsz, seq_len, n_heads, head_dim).contiguous()
        if use_native_attn:
            attn_out, _lse = ext.esmc_attn(
                q, k, v,
                _to_f32_opt(lw["q_norm_g"]),
                _to_f32_opt(lw["k_norm_g"]),
                _to_f32_opt(lw["q_norm_b"]),
                _to_f32_opt(lw["k_norm_b"]),
                km_u8_c,
                sid_i32_c,
                int(norm_kind),
                True,
                bool(rope_interleaved),
                bool(causal),
                False,
                float(scale),
                float(rope_base),
                float(eps),
            )
            attn_out = attn_out.reshape(bsz, seq_len, hd)
        else:
            qf = _apply_rope_ref(_apply_qk_norm_ref(q.float(), lw["q_norm_g"], lw["q_norm_b"], norm_kind, eps), eff_cos, eff_sin, rope_interleaved)
            kf = _apply_rope_ref(_apply_qk_norm_ref(k.float(), lw["k_norm_g"], lw["k_norm_b"], norm_kind, eps), eff_cos, eff_sin, rope_interleaved)
            vf = v.float()
            scores = torch.matmul(qf.permute(0, 2, 1, 3), kf.permute(0, 2, 1, 3).transpose(-1, -2)) * eff_scale
            if causal:
                cm = torch.triu(torch.ones((seq_len, seq_len), device=dev, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(cm.unsqueeze(0).unsqueeze(0), float("-inf"))
            if km_u8_c is not None:
                scores = scores.masked_fill((km_u8_c == 0).unsqueeze(1).unsqueeze(2), float("-inf"))
            elif sid_i32_c is not None:
                valid_pair = (sid_i32_c.unsqueeze(2) >= 0) & (sid_i32_c.unsqueeze(1) >= 0) & (sid_i32_c.unsqueeze(2) == sid_i32_c.unsqueeze(1))
                scores = scores.masked_fill((~valid_pair).unsqueeze(1), float("-inf"))
            all_masked = (torch.isinf(scores) & (scores < 0)).all(dim=-1, keepdim=True)
            probs = torch.softmax(torch.where(all_masked, torch.zeros_like(scores), scores), dim=-1)
            probs = torch.where(all_masked, torch.zeros_like(probs), probs)
            attn_out = torch.matmul(probs, vf.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(bsz, seq_len, hd).to(orig_dt)
        o = w8_linear_mps(
            attn_out, lw["w_o"], bias=lw["b_o"], role=W8_ROLE_ESMC_O, fmt=fmt, out_dtype=orig_dt, owner=owner, fallback=False
        )
        if o is None:
            return None
        ar = float(lw["attn_res_scale"])
        x_cur = (x_cur + (1.0 if ar == 0.0 else ar) * o.float()).to(orig_dt).float()

        fn = F.layer_norm(
            x_cur,
            (c_dim,),
            lw["ffn_ln_g"].float(),
            lw["ffn_ln_b"].float() if lw["ffn_ln_b"] is not None else None,
            eps,
        ).to(orig_dt)
        if ffn_gelu:
            h_lin = w8_linear_mps(
                fn, lw["w_gate_or_1"], bias=lw["b_1"], role=W8_ROLE_ESMC_FFN_UP, fmt=fmt, out_dtype=orig_dt, owner=owner, fallback=False
            )
            if h_lin is None:
                return None
            h_act = F.gelu(h_lin.float()).to(orig_dt)
        else:
            raw_w_12 = raw_layer.get("w_12")
            use_fused_w12 = (
                isinstance(raw_w_12, torch.Tensor)
                and not (raw_layer.get("w_gate") is not None and raw_layer.get("w_val") is not None)
                and raw_w_12.device == dev
                and raw_w_12.ndim == 2
                and raw_w_12.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and int(raw_w_12.shape[0]) >= 2
                and (int(raw_w_12.shape[0]) % 2) == 0
                and w8_enabled_for_role(W8_ROLE_ESMC_FFN_UP)
            )
            if use_fused_w12:
                fmt_id_12, sd_12, _canon_12 = parse_w8_format(fmt)
                w12_key = _w8_tensor_key_part(raw_w_12)
                ck_12 = (
                    ("swiglu_w12", w12_key, int(fmt_id_12), int(sd_12), int(W8_ROLE_ESMC_FFN_UP))
                    if w12_key is not None
                    else None
                )
                pf_12 = W8_FLAG_FAST_MODE | W8_FLAG_OPT_IN | W8_FLAG_SWIGLU | _w8_in_dtype_flag(raw_w_12.dtype)
                slab_12 = _w8_get_or_pack_slab(
                    ck_12,
                    (raw_w_12,),
                    lambda: w8_pack(
                        raw_w_12.detach(),
                        format_id=fmt_id_12,
                        scale_dtype=sd_12,
                        flags=pf_12,
                        role=W8_ROLE_ESMC_FFN_UP,
                    ),
                )
                ff_12 = (
                    W8_FLAG_FAST_MODE
                    | W8_FLAG_OPT_IN
                    | W8_FLAG_SWIGLU
                    | _w8_in_dtype_flag(fn.dtype)
                    | _w8_out_dtype_flag(orig_dt)
                )
                h_act = w8_fwd(
                    fn,
                    slab_12,
                    int(raw_w_12.shape[0]),
                    int(raw_w_12.shape[1]),
                    format_id=fmt_id_12,
                    scale_dtype=sd_12,
                    flags=ff_12,
                    role=W8_ROLE_ESMC_FFN_UP,
                )
            else:
                h_act = w8_swiglu_mps(
                    fn, lw["w_gate_or_1"], lw["w_val"], role=W8_ROLE_ESMC_FFN_UP, fmt=fmt, out_dtype=orig_dt, owner=owner, fallback=False
                )
            if h_act is None:
                return None
        f_out = w8_linear_mps(
            h_act, lw["w_down_or_2"], bias=lw["b_down_or_2"], role=W8_ROLE_ESMC_FFN_DOWN, fmt=fmt, out_dtype=orig_dt, owner=owner, fallback=False
        )
        if f_out is None:
            return None
        fr = float(lw["ffn_res_scale"])
        x_cur = (x_cur + (1.0 if fr == 0.0 else fr) * f_out.float()).to(orig_dt).float()
        if s_comb_acc is not None and cw_t is not None:
            s_comb_acc = s_comb_acc + x_cur * cw_t[li + 1]

    if final_ln_g is not None:
        x_cur = F.layer_norm(
            x_cur,
            (c_dim,),
            final_ln_g.float(),
            final_ln_b.float() if final_ln_b is not None else None,
            eps,
        )
    return x_cur.to(orig_dt), s_comb_acc


def _w8_adaln_mps(
    x: Any,
    s_cond: Any,
    s_ln_g: Any | None,
    s_ln_b: Any | None,
    w_s: Any,
    b_s: Any | None,
    w_b: Any,
    b_b: Any | None,
    eps: float,
    *,
    fmt: str | None = None,
    owner: Any | None = None,
) -> Any | None:
    import torch
    import torch.nn.functional as F

    dt = x.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    x_ln = F.layer_norm(x.float(), (x.shape[-1],), None, None, eff_eps)
    sf = s_cond.float()
    if s_ln_g is not None:
        sf = F.layer_norm(
            sf, (sf.shape[-1],), s_ln_g.float(), s_ln_b.float() if s_ln_b is not None else None, eff_eps
        )
    sf_dt = sf.to(dt)
    sc_lin = w8_linear_mps(sf_dt, w_s, bias=b_s, role=W8_ROLE_DIFF_COND, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
    sh_lin = w8_linear_mps(sf_dt, w_b, bias=b_b, role=W8_ROLE_DIFF_COND, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
    if sc_lin is None or sh_lin is None:
        return None
    return (torch.sigmoid(sc_lin.float()) * x_ln + sh_lin.float()).to(dt)


def cond_trans_w8_fwd(
    a: Any,
    s_cond: Any,
    w_s: Any,
    w_b: Any,
    w_gate: Any,
    w_val: Any,
    w_down: Any,
    w_out_gate: Any,
    *,
    s_ln_g: Any | None = None,
    s_ln_b: Any | None = None,
    b_s: Any | None = None,
    b_b: Any | None = None,
    b_out_gate: Any | None = None,
    eps: float = 1e-5,
    flags: int = CTRANS_FLAG_ADD_RESIDUAL,
    fmt: str | None = None,
    owner: Any | None = None,
) -> Any | None:
    """Opt-in W8A16 AF3 ConditionedTransitionBlock on MPS (returns None to decline)."""
    import torch

    if (
        a.device.type != "mps"
        or s_cond.device != a.device
        or a.ndim < 2
        or s_cond.ndim < 2
        or a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or s_cond.dtype != a.dtype
        or _any_w8_tensor_has_grad(a, s_cond)
        or (
            torch.is_grad_enabled()
            and _any_w8_tensor_has_grad(
                s_ln_g, s_ln_b, w_s, b_s, w_b, b_b, w_gate, w_val, w_down, w_out_gate, b_out_gate
            )
        )
        or not w8_enabled_for_role(W8_ROLE_DIFF_FFN_UP)
        or not w8_bridge_ready(a.device, fmt)
    ):
        return None
    c_dim = int(a.shape[-1])
    cs_dim = int(s_cond.shape[-1])
    if c_dim <= 0 or cs_dim <= 0 or int(a.numel()) <= 0 or int(s_cond.numel()) <= 0:
        return None
    m_rows = int(a.numel()) // c_dim
    if int(s_cond.numel()) != m_rows * cs_dim:
        return None
    orig_shape = a.shape
    a_2d = a.reshape(m_rows, c_dim)
    s_2d = s_cond.reshape(m_rows, cs_dim)
    dt = a.dtype
    a_adaln = _w8_adaln_mps(a_2d, s_2d, s_ln_g, s_ln_b, w_s, b_s, w_b, b_b, eps, fmt=fmt, owner=owner)
    if a_adaln is None:
        return None
    h = w8_swiglu_mps(a_adaln, w_gate, w_val, role=W8_ROLE_DIFF_FFN_UP, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
    if h is None:
        return None
    down = w8_linear_mps(h, w_down, role=W8_ROLE_DIFF_FFN_DOWN, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
    og_lin = w8_linear_mps(s_2d, w_out_gate, bias=b_out_gate, role=W8_ROLE_DIFF_COND, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
    if down is None or og_lin is None:
        return None
    out = torch.sigmoid(og_lin.float()) * down.float()
    if flags & CTRANS_FLAG_ADD_RESIDUAL:
        out = a_2d.float() + out
    return out.to(dt).reshape(orig_shape)


def diff_transformer_w8_fwd(
    a: Any,
    s_cond: Any,
    flat_weights: list[Any | None],
    *,
    z: Any | None = None,
    hoisted_bias: Any | None = None,
    seq_mask: Any | None = None,
    n_blocks: int,
    n_heads: int,
    head_dim: int,
    h_ff: int,
    flags: int = 0,
    eps: float = 1e-5,
    scale: float = 0.0,
    fmt: str | None = None,
    owner: Any | None = None,
) -> Any | None:
    """Opt-in W8A16 DiffusionTransformer on MPS (returns None to decline)."""
    import math
    import torch
    import torch.nn.functional as F

    _ = (h_ff, flags)
    if (
        a.device.type != "mps"
        or _any_w8_tensor_has_grad(a, s_cond, z, hoisted_bias)
        or (torch.is_grad_enabled() and _any_w8_tensor_has_grad(flat_weights))
        or not w8_enabled_for_role(W8_ROLE_DIFF_QKV)
        or not w8_bridge_ready(a.device, fmt)
    ):
        return None

    dt = a.dtype
    eff_eps = eps if eps > 0.0 else 1e-5
    eff_scale = float(scale) if float(scale) != 0.0 else (1.0 / math.sqrt(float(head_dim)))
    bsz, l_dim, _c_a = (int(x) for x in a.shape)
    a_cur = a.float()
    for bi in range(n_blocks):
        base = bi * _DIFF_WEIGHTS_PER_BLOCK
        sl = flat_weights[base : base + _DIFF_WEIGHTS_PER_BLOCK]
        a_norm = _w8_adaln_mps(
            a_cur.to(dt), s_cond, sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], eff_eps, fmt=fmt, owner=owner
        )
        if a_norm is None:
            return None
        q = w8_linear_mps(a_norm, sl[9], bias=sl[10], role=W8_ROLE_DIFF_QKV, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
        k = w8_linear_mps(a_norm, sl[11], role=W8_ROLE_DIFF_QKV, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
        v = w8_linear_mps(a_norm, sl[12], role=W8_ROLE_DIFF_QKV, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
        g = (
            w8_linear_mps(a_norm, sl[13], role=W8_ROLE_DIFF_QKV, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
            if sl[13] is not None
            else None
        )
        if q is None or k is None or v is None or (sl[13] is not None and g is None):
            return None
        q = q.reshape(bsz, l_dim, n_heads, head_dim)
        k = k.reshape(bsz, l_dim, n_heads, head_dim)
        v = v.reshape(bsz, l_dim, n_heads, head_dim)
        if g is not None:
            g = g.reshape(bsz, l_dim, n_heads, head_dim)
        bias_bhlh = False
        pb = None
        if z is not None:
            zf = z.float()
            if sl[6] is not None:
                zf = F.layer_norm(
                    zf, (zf.shape[-1],), sl[6].float(), sl[7].float() if sl[7] is not None else None, eff_eps
                )
            pb = w8_linear_mps(zf.to(dt), sl[8], role=W8_ROLE_DIFF_COND, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
            if pb is None:
                return None
        elif hoisted_bias is not None:
            pb = hoisted_bias[:, bi]
            bias_bhlh = bool(pb.shape[1] == n_heads and pb.shape[2] == l_dim and pb.shape[3] == l_dim)
        attn_out, _ = single_apb_fwd(
            q, k, v,
            pair_bias=pb, seq_mask=seq_mask, gate=g,
            bias_bhlh=bias_bhlh, write_lse=False, scale=eff_scale,
        )
        o_proj = w8_linear_mps(
            attn_out.reshape(bsz, l_dim, n_heads * head_dim),
            sl[14], bias=sl[15], role=W8_ROLE_DIFF_O, fmt=fmt, out_dtype=dt, owner=owner, fallback=False,
        )
        og_lin = w8_linear_mps(s_cond, sl[16], bias=sl[17], role=W8_ROLE_DIFF_COND, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
        if o_proj is None or og_lin is None:
            return None
        a_cur = (a_cur + torch.sigmoid(og_lin.float()) * o_proj.float()).to(dt).float()

        a_ffn_in = _w8_adaln_mps(
            a_cur.to(dt), s_cond, sl[18], sl[19], sl[20], sl[21], sl[22], sl[23], eff_eps, fmt=fmt, owner=owner
        )
        if a_ffn_in is None:
            return None
        h = w8_swiglu_mps(a_ffn_in, sl[24], sl[25], role=W8_ROLE_DIFF_FFN_UP, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
        if h is None:
            return None
        down = w8_linear_mps(h, sl[26], bias=sl[27], role=W8_ROLE_DIFF_FFN_DOWN, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
        tg_lin = w8_linear_mps(s_cond, sl[28], bias=sl[29], role=W8_ROLE_DIFF_COND, fmt=fmt, out_dtype=dt, owner=owner, fallback=False)
        if down is None or tg_lin is None:
            return None
        a_cur = (a_cur + torch.sigmoid(tg_lin.float()) * down.float()).to(dt).float()
    return a_cur.to(dt)
