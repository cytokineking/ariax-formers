# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""PyTorch MPS native Metal dispatch wrappers, memory governor, and autograd hooks.

Strict lazy-import invariant: importing this module NEVER imports ``torch``,
``jax``, or ``numpy``, and NEVER initializes a Metal or MPS device.

Fail-open invariant: when running on non-macOS, missing MPS, disabled via
``AFM_DISABLE=1`` / ``AFM_MPS_EXPERIMENTAL=0``, or when a shape/dtype exceeds
supported Metal limits, callers can cleanly detect availability via
:func:`is_mps_native_available` or fall back to stock PyTorch MPS ops.
"""
from __future__ import annotations

import threading
from typing import Any

from ariax_formers.core import env as afm_env
from . import mps_build

ENV_MPS_EXPERIMENTAL = "AFM_MPS_EXPERIMENTAL"

NORM_NONE = 0
NORM_HEAD_RMS = 1
NORM_FULL_DIM_LN = 2
NORM_HEAD_LN = 3

MPNN_ACT_GELU_TANH = 0
MPNN_ACT_RELU = 1
MPNN_ACT_GELU_EXACT = 2

_LOAD_LOCK = threading.Lock()
_CACHED_EXT: Any | None = None
_LOAD_ERROR: str | None = None


def mps_experimental_enabled(*, default: bool = False) -> bool:
    """Return True if ``AFM_MPS_EXPERIMENTAL`` permits native Metal MPS routing."""
    if afm_env.is_disabled():
        return False
    return afm_env.get_env_bool(ENV_MPS_EXPERIMENTAL, default=default)


def _get_ext(*, require: bool = False, auto_build: bool = True) -> Any | None:
    global _CACHED_EXT, _LOAD_ERROR
    if afm_env.is_disabled() or not mps_build.is_macos_arm64():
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
    """Return True when ``AFM_MPS_EXPERIMENTAL=1`` or ``AFM_BACKEND=metal`` opts into MPS."""
    if afm_env.is_disabled():
        return False
    if mps_experimental_enabled(default=False):
        return True
    raw_backend = afm_env.get_env_str("AFM_BACKEND", default="")
    return (raw_backend or "").strip().lower() == "metal"


def is_mps_native_available(*, auto_build: bool = False, require_experimental_flag: bool = True) -> bool:
    """Probe whether the native Metal PyTorch MPS backend can be used.

    Checks ``AFM_DISABLE``, the opt-in experimental flag (when
    ``require_experimental_flag=True``), and ``is_macos_arm64()`` BEFORE
    importing ``torch``, so default callers pay zero eager ``torch`` import.
    """
    if afm_env.is_disabled():
        return False
    if require_experimental_flag and not mps_experimental_enabled():
        return False
    if not mps_build.is_macos_arm64():
        return False
    return _get_ext(require=False, auto_build=auto_build) is not None


def last_load_error() -> str | None:
    """Return the most recent non-fatal load/build error string, if any."""
    return _LOAD_ERROR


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

    orig_dt = x.dtype
    xf = x.float()
    if ln_gamma is not None and ln_beta is not None:
        xf = F.layer_norm(xf, (xf.shape[-1],), ln_gamma.float(), ln_beta.float(), eps)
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

    need_grad = torch.is_grad_enabled() and any(
        t is not None and getattr(t, "requires_grad", False)
        for t in (x, ln_gamma, ln_beta, w_gate, w_value, w_down, b_down, residual)
    )
    use_native = (
        x.device.type == "mps"
        and x.shape[-1] <= 1024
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
    all_masked = torch.isinf(scores) & (scores < 0)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(all_masked, torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vf)
    if is_ending:
        out = out.permute(0, 3, 1, 2, 4)
    else:
        out = out.permute(0, 1, 3, 2, 4)
    if gate is not None:
        out = out * torch.sigmoid(gate.float())
    return out.to(orig_dt)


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
        out = _triattn_ref(q, k, v, pair_bias, mask, gate, is_ending, bias_bhlh, bias_transpose, scale)
        return out, torch.empty((0,), device=q.device, dtype=torch.float32)

    ext = _get_ext(require=True, auto_build=True)
    mf = _to_f32_opt(mask)
    if not need_grad:
        return ext.triattn_fwd(q, k, v, pair_bias, mf, gate, is_ending, bias_bhlh, bias_transpose, write_lse, float(scale))

    class _TriAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, _q: Any, _k: Any, _v: Any, _pb: Any, _m: Any, _g: Any) -> Any:
            ctx.save_for_backward(_q, _k, _v, _pb, _m, _g)
            ctx.cfg = (is_ending, bias_bhlh, bias_transpose, float(scale))
            out, _ = ext.triattn_fwd(_q.detach(), _k.detach(), _v.detach(), _pb.detach() if _pb is not None else None, _to_f32_opt(_m), _g.detach() if _g is not None else None, is_ending, bias_bhlh, bias_transpose, False, float(scale))
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            _q, _k, _v, _pb, _m, _g = ctx.saved_tensors
            ie, bhlh, btr, sc = ctx.cfg
            inputs = [_q, _k, _v, _pb, _m, _g]
            with torch.enable_grad():
                det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in inputs]
                ref = _triattn_ref(det[0], det[1], det[2], det[3], det[4], det[5], ie, bhlh, btr, sc)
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

    out = _TriAttnFn.apply(q, k, v, pair_bias, mask, gate)
    return out, torch.empty((0,), device=q.device, dtype=torch.float32)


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


def _mps_ln_params(
    weights: dict[str, Any],
    prefix: str,
    width: int,
    device: Any,
    has_offset: bool,
) -> tuple[Any, Any]:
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


def _mps_opt_bias_f32(t: Any | None, device: Any) -> Any | None:
    import torch

    return t.to(device=device, dtype=torch.float32) if isinstance(t, torch.Tensor) else None


def _mps_cast_w(t: Any | None, device: Any, dtype: Any) -> Any | None:
    import torch

    if not isinstance(t, torch.Tensor):
        return None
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
    pair_mask_flat: Any | None,
    weights: dict[str, Any],
    prefix: str,
    *,
    outgoing: bool,
    swap_ab_in: bool,
    eps: float,
    has_offset: bool,
) -> Any:
    """Run one TriangleMultiplication sublayer + residual on MPS using native Metal gate kernels."""
    import torch
    import torch.nn.functional as F

    dev = z_cur.device
    dt = z_cur.dtype
    c_z = int(z_cur.shape[-1])
    w_pa = _mps_cast_w(weights[f"{prefix}.pa.w"], dev, dt)
    w_ga = _mps_cast_w(weights[f"{prefix}.ga.w"], dev, dt)
    w_pb = _mps_cast_w(weights[f"{prefix}.pb.w"], dev, dt)
    w_gb = _mps_cast_w(weights[f"{prefix}.gb.w"], dev, dt)
    w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt)
    w_go = _mps_cast_w(weights[f"{prefix}.go.w"], dev, dt)
    c_mid = int(w_pa.shape[0])

    ln_in_g, ln_in_b = _mps_ln_params(weights, f"{prefix}.ln_in", c_z, dev, has_offset)
    ln_out_g, ln_out_b = _mps_ln_params(weights, f"{prefix}.ln_out", c_mid, dev, has_offset)

    raw_biases = (
        weights.get(f"{prefix}.pa.b"),
        weights.get(f"{prefix}.ga.b"),
        weights.get(f"{prefix}.pb.b"),
        weights.get(f"{prefix}.gb.b"),
    )
    if any(isinstance(b, torch.Tensor) for b in raw_biases):
        b_pa, b_ga, b_pb, b_gb = (
            b.to(device=dev, dtype=torch.float32)
            if isinstance(b, torch.Tensor)
            else torch.zeros((c_mid,), device=dev, dtype=torch.float32)
            for b in raw_biases
        )
    else:
        b_pa = b_ga = b_pb = b_gb = None

    b_o = _mps_opt_bias_f32(weights.get(f"{prefix}.o.b"), dev)
    b_go = _mps_opt_bias_f32(weights.get(f"{prefix}.go.b"), dev)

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
    g_out = F.linear(
        xnorm,
        w_go,
        b_go.to(dtype=dt) if b_go is not None else None,
    )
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
) -> Any:
    """Run one TriangleAttention sublayer + residual on MPS using native Metal triattn_fwd."""
    import torch
    import torch.nn.functional as F

    dev = z_cur.device
    dt = z_cur.dtype
    bsz, seq_len, _l2, c_z = z_cur.shape
    ln_g, ln_b = _mps_ln_params(weights, f"{prefix}.ln", c_z, dev, has_offset)
    # Match torch/ops.py:_triattn_ref: native triattn_fwd(is_ending=True) internally
    # transposes (i, j) on q/k/v/gate/mask and transposes out back. For pair_bias,
    # bias_transpose=True maps untransposed ln(z) onto the transposed ending frame.
    zf = _mps_norm_f32(z_cur, ln_g, ln_b, eps, has_offset).to(dt)

    def _proj(name: str) -> Any:
        w = _mps_cast_w(weights[f"{prefix}.{name}.w"], dev, dt)
        b = _mps_cast_w(weights.get(f"{prefix}.{name}.b"), dev, dt)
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
    w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt)
    b_o = _mps_cast_w(weights.get(f"{prefix}.o.b"), dev, dt)
    return z_cur + F.linear(out.reshape(bsz, seq_len, seq_len, h_tri * d_tri), w_o, b_o)


def _mps_transition_block(
    x_cur: Any,
    weights: dict[str, Any],
    prefix: str,
    *,
    swiglu: bool,
    eps: float,
    has_offset: bool,
) -> Any:
    """Run one Transition sublayer + residual on MPS (native pair_swiglu when compatible)."""
    import torch.nn.functional as F

    dev = x_cur.device
    dt = x_cur.dtype
    c_in = int(x_cur.shape[-1])
    ln_g, ln_b = _mps_ln_params(weights, f"{prefix}.ln", c_in, dev, has_offset)
    if swiglu:
        b_a = weights.get(f"{prefix}.a.b")
        b_b = weights.get(f"{prefix}.b.b")
        if b_a is None and b_b is None and c_in <= 1024:
            w_a = _mps_cast_w(weights[f"{prefix}.a.w"], dev, dt)
            w_b = _mps_cast_w(weights[f"{prefix}.b.w"], dev, dt)
            w_o = _mps_cast_w(weights[f"{prefix}.o.w"], dev, dt)
            b_o = _mps_opt_bias_f32(weights.get(f"{prefix}.o.b"), dev)
            return pair_swiglu(
                x_cur,
                w_a,
                w_b,
                w_o,
                ln_gamma=ln_g,
                ln_beta=ln_b,
                b_down=b_o,
                residual=x_cur,
                eps=eps,
            )
        xf = _mps_norm_f32(x_cur, ln_g, ln_b, eps, has_offset)
        a = _mps_linear_f32(xf, weights[f"{prefix}.a.w"], b_a)
        b = _mps_linear_f32(xf, weights[f"{prefix}.b.w"], b_b)
        out = _mps_linear_f32(F.silu(a) * b, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))
        return (x_cur.float() + out).to(dt)
    xf = _mps_norm_f32(x_cur, ln_g, ln_b, eps, has_offset)
    h = F.relu(_mps_linear_f32(xf, weights[f"{prefix}.w1.w"], weights.get(f"{prefix}.w1.b")))
    out = _mps_linear_f32(h, weights[f"{prefix}.w2.w"], weights.get(f"{prefix}.w2.b"))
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
) -> Any:
    """Stock MPS PyTorch single-track AttentionPairBias + residual matching ``torch/ops.py``."""
    import math
    import torch

    dev = s_cur.device
    dt = s_cur.dtype
    bsz, seq_len, c_s = s_cur.shape
    c_z = int(z_cur.shape[-1])
    ln_s_g, ln_s_b = _mps_ln_params(weights, f"{prefix}.ln_s", c_s, dev, has_offset)
    sf = _mps_norm_f32(s_cur, ln_s_g, ln_s_b, eps, has_offset)
    q = _mps_linear_f32(sf, weights[f"{prefix}.q.w"], weights.get(f"{prefix}.q.b")).reshape(bsz, seq_len, h_s, d_s)
    k_t = _mps_linear_f32(sf, weights[f"{prefix}.k.w"], weights.get(f"{prefix}.k.b")).reshape(bsz, seq_len, h_s, d_s)
    v = _mps_linear_f32(sf, weights[f"{prefix}.v.w"], weights.get(f"{prefix}.v.b")).reshape(bsz, seq_len, h_s, d_s)
    g = torch.sigmoid(
        _mps_linear_f32(sf, weights[f"{prefix}.g.w"], weights.get(f"{prefix}.g.b"))
    ).reshape(bsz, seq_len, h_s, d_s)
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
        ln_z_g, ln_z_b = _mps_ln_params(weights, f"{prefix}.ln_z", c_z, dev, has_offset)
        zf = _mps_norm_f32(z_cur, ln_z_g, ln_z_b, eps, has_offset)
        bias = _mps_linear_f32(zf, weights[f"{prefix}.z.w"], weights.get(f"{prefix}.z.b")).movedim(-1, -3)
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
    out = _mps_linear_f32(out, weights[f"{prefix}.o.w"], weights.get(f"{prefix}.o.b"))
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


def _dispatch_coarse_stack(
    desc: Any,
    kind: str,
    cur_mod: Any,
    inputs: dict[str, Any],
    *,
    state: Any | None,
    weights: dict[str, Any] | None,
) -> Any | None:
    """Execute ``pairformer``, ``pair_only``, or ``esmfold2`` stacks via native MPS pair kernels."""
    import torch

    if inputs.get("is_opendde_dict_msa", False):
        return None
    if inputs.get("extra_attn_bias") is not None or inputs.get("extra_single_attn_bias") is not None:
        return None
    if kind == "esmfold2" and int(inputs.get("_n_passes", 1)) > 1:
        return None
    z = inputs.get("z")
    if not isinstance(z, torch.Tensor) or z.device.type != "mps":
        return None
    if z.dtype not in (torch.float32, torch.float16, torch.bfloat16) or z.ndim not in (3, 4):
        return None
    if int(z.shape[-3]) != int(z.shape[-2]):
        return None
    has_single = kind == "pairformer"
    s = inputs.get("s") if has_single else None
    if has_single and (not isinstance(s, torch.Tensor) or s.device.type != "mps" or s.ndim not in (2, 3)):
        return None
    w = _extract_stack_weights(state, cur_mod, inputs, weights)
    if not w:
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
        return None
    h_tri = int(getattr(arch, "H_tri", 0))
    d_tri = int(getattr(arch, "D_tri", 0))
    h_s = int(getattr(arch, "H_s", 0))
    d_s = int(getattr(arch, "D_s", 0))
    eps = float(getattr(arch, "eps", 1e-5))
    has_offset = bool(getattr(arch, "norm_has_offset", True))
    attn_mask_bias = float(getattr(arch, "attn_mask_bias", -1e9))

    if not skip_ta and (h_tri <= 0 or h_tri > 32 or d_tri <= 0 or d_tri > 64):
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
    pm3: Any | None = None
    pm_flat: Any | None = None
    if isinstance(pair_mask, torch.Tensor):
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
    if isinstance(seq_mask, torch.Tensor):
        sm2 = seq_mask.to(device=z_cur.device, dtype=torch.float32)
        if sm2.ndim == 1:
            sm2 = sm2.unsqueeze(0)
        if sm2.shape[0] == 1 and bsz > 1:
            sm2 = sm2.expand(bsz, -1)
        if tuple(sm2.shape) != (bsz, seq_len):
            return None

    extra_bias = inputs.get("extra_single_attn_bias")
    for idx in range(n_blocks):
        p = f"b{idx}"
        if not skip_tm:
            z_cur = _mps_trimul_block(
                z_cur, pm_flat, w, f"{p}.tm_out",
                outgoing=True, swap_ab_in=False, eps=eps, has_offset=has_offset,
            )
            z_cur = _mps_trimul_block(
                z_cur, pm_flat, w, f"{p}.tm_in",
                outgoing=False, swap_ab_in=swap_ab_in, eps=eps, has_offset=has_offset,
            )
        if not skip_ta:
            z_cur = _mps_triattn_block(
                z_cur, pm3, w, f"{p}.ta_start",
                ending=False, end_bias_no_transpose=False,
                h_tri=h_tri, d_tri=d_tri, eps=eps, has_offset=has_offset,
            )
            z_cur = _mps_triattn_block(
                z_cur, pm3, w, f"{p}.ta_end",
                ending=True, end_bias_no_transpose=end_no_t,
                h_tri=h_tri, d_tri=d_tri, eps=eps, has_offset=has_offset,
            )
        z_cur = _mps_transition_block(
            z_cur, w, f"{p}.tz", swiglu=swiglu, eps=eps, has_offset=has_offset,
        )
        if has_single and s_cur is not None:
            s_cur = _mps_apb_block(
                s_cur, z_cur, sm2, w, f"{p}.apb",
                h_s=h_s, d_s=d_s, eps=eps, has_offset=has_offset,
                attn_mask_bias=attn_mask_bias, precomputed_bias=precomp_bias,
                extra_single_attn_bias=extra_bias,
            )
            s_cur = _mps_transition_block(
                s_cur, w, f"{p}.ts", swiglu=swiglu, eps=eps, has_offset=has_offset,
            )

    z_out = z_cur.squeeze(0) if z_sq else z_cur
    if has_single and s_cur is not None:
        s_out = s_cur.squeeze(0) if s_sq else s_cur
        return s_out, z_out
    if bool(inputs.get("return_none_s_tuple", False)):
        return None, z_out
    return z_out


def dispatch_converted_module(
    desc: Any,
    kind: str,
    cur_mod: Any,
    inputs: dict[str, Any],
    *,
    state: Any | None = None,
    weights: dict[str, Any] | None = None,
    auto_build: bool | None = None,
) -> Any | None:
    """Route supported converted inference modules to verified Metal MPS kernels.

    Supports leaf ops (``trimul_in``, ``trimul_out``, ``triattn``, ``pair_swiglu``,
    ``esmc_attn``) as well as coarse converted stacks (``pairformer``, ``pair_only``,
    ``esmfold2``) when canonical block weights are provided via *state* or *weights*.

    Returns ``None`` (clean fail-open to stock PyTorch MPS) whenever the module
    kind/dialect/inputs are not directly matched by a verified native Metal op.
    """
    if afm_env.is_disabled() or getattr(cur_mod, "training", False):
        return None
    eff_auto_build = _is_mps_opted_in() if auto_build is None else bool(auto_build)
    if _get_ext(require=False, auto_build=eff_auto_build) is None:
        return None
    import torch

    if torch.is_grad_enabled():
        return None

    k = str(kind or "").strip().lower()
    if k in ("pairformer", "pair_only", "esmfold2"):
        return _dispatch_coarse_stack(desc, k, cur_mod, inputs, state=state, weights=weights)
    if k in ("pair_swiglu", "pair_transition", "swiglu"):
        x = inputs.get("x") if inputs.get("x") is not None else inputs.get("z")
        w_gate = inputs.get("w_gate", getattr(getattr(cur_mod, "w_gate", None), "weight", None))
        w_value = inputs.get("w_value", getattr(getattr(cur_mod, "w_value", None), "weight", None))
        w_down = inputs.get("w_down", getattr(getattr(cur_mod, "w_down", None), "weight", None))
        if (
            isinstance(x, torch.Tensor)
            and x.device.type == "mps"
            and x.shape[-1] <= 1024
            and all(isinstance(w, torch.Tensor) for w in (w_gate, w_value, w_down))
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
