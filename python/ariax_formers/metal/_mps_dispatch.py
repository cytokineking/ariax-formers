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


def is_mps_native_available(*, auto_build: bool = False, require_experimental_flag: bool = False) -> bool:
    """Probe whether the native Metal PyTorch MPS backend can be used.

    Does NOT eagerly import ``torch`` unless ``is_macos_arm64()`` holds and
    ``AFM_DISABLE`` is unset.
    """
    if afm_env.is_disabled() or not mps_build.is_macos_arm64():
        return False
    if require_experimental_flag and not mps_experimental_enabled():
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
) -> tuple[Any, Any, Any, Any, Any]:
    """Strict IEEE-FP32 Flash Invariant Point Attention (`pair` & `pair-free`)."""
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
        float(norm_eps),
    )


def dispatch_converted_module(
    desc: Any,
    kind: str,
    cur_mod: Any,
    inputs: dict[str, Any],
) -> Any | None:
    """Route supported converted inference modules to verified Metal MPS kernels.

    Returns ``None`` (clean fail-open to stock PyTorch MPS) whenever the module
    kind/dialect/inputs are not directly matched by a verified native Metal op.
    """
    _ = desc
    if afm_env.is_disabled() or getattr(cur_mod, "training", False):
        return None
    if _get_ext(require=False, auto_build=False) is None:
        return None
    import torch

    if torch.is_grad_enabled():
        return None

    k = str(kind or "").strip().lower()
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
