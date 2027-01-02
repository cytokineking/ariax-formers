# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch PyTorch plugin for **OpenFold3** (v0.4.5 preview-2 & v0.5.0/v0.5.1 OpenBind-0).

Distinguishes **v0.4.5 preview-2** (standard transposed ending TriAttn pair bias,
``END_BIAS_NO_TRANSPOSE = False``) from **v0.5.0 / v0.5.1 OpenBind-0** (sets
``OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE = True``) via behavioral block probing
first, with explicit ``version_hint``, ``AFM_OPENFOLD3_VERSION``, module attribute
markers, source inspection, or installed package metadata as fallbacks.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib.metadata
import inspect
import logging
import os
import re
import sys
import threading
import types
from typing import Any, Mapping
import weakref

from ariax_formers.core.contract import (
    CallContract,
    any_value,
    bind_strict_reason,
    is_verify_declined,
    maybe_verify_output,
    one_of,
    record_decline,
    record_dispatch,
    sanitize_verify_kwargs,
)
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    current_patch_source,
    higher_patch_source,
    is_instance_method_patched,
    patch_instance_method,
    patch_source_scope,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    register_plugin,
)
from ariax_formers.plugins._patch_helpers import (
    begin_plugin_config_upgrade,
    can_fallback_restore_forward,
    finalize_plugin_provenance,
    guarded_plugin_patch,
    promote_autopth_instance,
    refresh_lazy_plugin_instances,
    resolve_candidate_class,
    should_skip_lazy_autopatch,
)
from ariax_formers.plugins.boltz2 import (
    _APB_ATTRS,
    _OPM_ATTRS,
    _PWA_ATTRS,
    _TA_END_ATTRS,
    _TA_START_ATTRS,
    _TM_ATTRS,
    _TM_IN_ATTRS,
    _TM_OUT_ATTRS,
    _TS_ATTRS,
    _TZ_ATTRS,
    _attach_weak_wrapped,
    _autograd_active,
    _bind_contract_or_varargs,
    _can_accelerate_module,
    _capture_orig_forward,
    _capture_orig_kind,
    _check_block_unsupported_flags,
    _classify_single_mask_all_valid,
    _detect_bias_flags,
    _extract_apb,
    _extract_opm,
    _extract_pwa,
    _extract_transition,
    _extract_triattn,
    _extract_trimul,
    _get_apb_z_norm_and_linear,
    _get_blk_sub,
    _get_layers,
    _get_linear,
    _get_linear_with_sub,
    _get_norm,
    _get_orig_sig_target,
    _get_sub,
    _get_workspace,
    _has_fully_masked_attention_row,
    _infer_norm_eps,
    _infer_trans_factor,
    _invoke_orig_attr,
    _is_capturing_uncached,
    _is_pair_mask_supported_for_native,
    _is_swiglu_transition,
    _norm_has_offset,
    _prec_forbids_frozen_bwd,
    _prepare_cuda_bf16_inputs,
    _prepare_dict_msa_inputs,
    _resolve_cuda_arch_for_device,
    _resolve_op_mask_flags,
    _resolve_op_mask_flags_and_class,
    _resolve_precision_mode_flags,
    _resolve_torch_plugin_precision_mode,
    _resolve_transition_linears,
    _PRECISION_MODE_ATTRS,
    _restore_orig_forward,
    _restore_tensor_dtype,
    _supported_batch_and_masks,
    _tag_all_valid_mask,
    _transition_hidden_dim,
    _validate_trans_factor,
    detect_diffusion_transformer_module,
    patch_diffusion_transformer_module,
)

logger = logging.getLogger("ariax_formers.plugins.openfold3")

_OF3_NOOP_PARAMS: dict[str, Any] = {
    "chunk_size": any_value,
    "inplace_safe": one_of(False, True, None),
    "use_cuequivariance_triangle_multiplicative_update": one_of(False, True, None),
    "use_cuequivariance_triangle_attention": one_of(False, True, None),
    "use_cueq_triangle_attn": one_of(False, True, None),
    "use_triton_kernel": one_of(False, True, None),
    "use_memory_efficient_kernel": one_of(False, True, None),
    "use_kernels": one_of(False, True, None),
    "use_opm_chunk_size": any_value,
    "use_triatt_chunk_size": any_value,
    "transition_ckpt_chunk_size": any_value,
}
_OF3_DEFAULT_ONLY_PARAMS: dict[str, Any] = {
    "_mask_trans": one_of(True, None),
    "use_cueq_triangle_kernels": one_of(False, None),
    "use_triton_triangle_kernels": one_of(False, None),
    "use_high_precision_attention": one_of(False, None),
    "use_deepspeed_evo_attention": one_of(False, None),
    "use_lma": one_of(False, None),
}

_OF3_PAIRFORMER_CONTRACT = CallContract(
    name="openfold3.PairFormerStack.forward",
    accepted_params={
        "s": ("si", "s"),
        "z": ("zij", "z"),
        "seq_mask": ("single_mask", "si_mask", "seq_mask", "mask"),
        "pair_mask": ("zij_mask", "pair_mask"),
    },
    noop_params=_OF3_NOOP_PARAMS,
    default_only_params=_OF3_DEFAULT_ONLY_PARAMS,
    max_positional=5,
)

_OF3_MSA_DICT_CONTRACT = CallContract(
    name="openfold3.MSAModuleStack.forward[dict]",
    accepted_params={
        "feats": ("feats", "input_feature_dict", "batch"),
        "z": ("z", "zij"),
        "s_inputs": ("s_inputs", "emb", "si"),
        "pair_mask": ("pair_mask", "zij_mask"),
    },
    noop_params=_OF3_NOOP_PARAMS,
    default_only_params=_OF3_DEFAULT_ONLY_PARAMS,
    max_positional=4,
)

_OF3_MSA_DIRECT_CONTRACT = CallContract(
    name="openfold3.MSAModuleStack.forward[direct]",
    accepted_params={
        "m": ("m", "msa", "m_or_feats"),
        "z": ("z", "zij"),
        "msa_mask": ("msa_mask", "m_mask"),
        "pair_mask": ("pair_mask", "zij_mask", "z_mask"),
    },
    noop_params=_OF3_NOOP_PARAMS,
    default_only_params=_OF3_DEFAULT_ONLY_PARAMS,
    max_positional=4,
)

_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_STATE_LOCK = threading.RLock()


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", ver)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def _infer_of3_variant_from_block_source(blk: Any) -> bool | None:
    """Inspect ``PairBlock`` / ``PairFormerBlock`` caller source for ``tri_att_end``.

    Real OpenFold3 (including v0.5.1) instantiates ``tri_att_end`` as
    ``TriangleAttention(starting=True)`` and has ``PairBlock.tri_att_start_end``
    transpose ``z`` before calling ``self.tri_att_end(z, ..., transpose_bias=True)``.
    Transposing the bias back on pre-transposed ``z`` matches untransposed pair
    bias (``OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE = True``).
    """
    if blk is None:
        return None
    ta_end = _get_blk_sub(blk, _TA_END_ATTRS)
    ta_starting = getattr(ta_end, "starting", None) if ta_end is not None else None
    candidates: list[Any] = []
    pair_stack = getattr(blk, "pair_stack", None)
    for host in (pair_stack, blk):
        if host is None:
            continue
        for mname in ("tri_att_start_end", "forward"):
            fn = getattr(host, mname, None)
            if fn is not None:
                candidates.append(fn)
    for fn in candidates:
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            continue
        code = "\n".join(
            line.split("#", 1)[0]
            for line in src.splitlines()
            if not line.lstrip().startswith("#")
        )
        m_call = re.search(r"self\.tri_att_end\s*\(", code)
        if m_call is None:
            continue
        # Extract balanced argument list so nested calls like pair_mask.transpose(-1, -2)
        # do not prematurely terminate the match before transpose_bias=True.
        depth = 1
        pos = m_call.end()
        while pos < len(code) and depth > 0:
            ch = code[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            pos += 1
        call_args = code[m_call.end() : max(m_call.end(), pos - 1)]
        pre_code = code[: m_call.start()]
        pre_transposed = bool(
            re.search(r"\.transpose\(\s*-?[23]\s*,\s*-?[23]\s*\)", pre_code)
            or ta_starting is True
        )
        if not pre_transposed:
            continue
        if re.search(r"\btranspose_bias\s*=\s*True\b", call_args):
            return True
        if re.search(r"\btranspose_bias\s*=\s*False\b", call_args):
            return False
        if ta_starting is True:
            return False
    return None


def _infer_of3_variant_from_source(ta_end: Any, blk: Any | None = None) -> bool | None:
    """Inspect ``blk`` / ``ta_end`` source code for ending TriAttn bias orientation.

    Returns ``True`` when bias matches untransposed ``z`` (v0.5.0 / v0.5.1
    ``PairBlock`` calling ``tri_att_end(z^T, transpose_bias=True)``), ``False``
    when ``z`` is transposed before computing bias (v0.4.5), or ``None`` if unclear.
    """
    blk_flag = _infer_of3_variant_from_block_source(blk)
    if blk_flag is not None:
        return blk_flag
    if ta_end is None:
        return None
    fn = getattr(ta_end, "forward", None)
    if fn is None:
        return None
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return None
    code_lines = [
        line.split("#", 1)[0]
        for line in src.splitlines()
        if not line.lstrip().startswith("#")
    ]
    code = "\n".join(code_lines)
    # Ignore branchy mock implementations that reference both orientations dynamically.
    if re.search(r"\bself\._?end_bias_no_transpose\b", code):
        return None
    if re.search(r"\bend_bias_no_transpose\s*=\s*True\b", code) or re.search(
        r"\btranspose_bias\s*=\s*False\b", code
    ):
        return True
    if re.search(r"\bend_bias_no_transpose\s*=\s*False\b", code) or re.search(
        r"\btranspose_bias\s*=\s*True\b", code
    ):
        return False
    # If TriangleAttention.forward branches on ``self.starting`` and ``starting=True``,
    # bias orientation is governed by the parent block (handled above), not ta_end alone.
    if getattr(ta_end, "starting", None) is True and re.search(r"\bself\.starting\b", code):
        return None
    m_tr = re.search(r"\.transpose\(\s*-?[23]\s*,\s*-?[23]\s*\)", code)
    m_b = re.search(r"\bself\.(?:linear_b|proj_z|linear_z|linear|b)\s*\(", code)
    if m_tr is not None and m_b is not None:
        return m_b.start() < m_tr.start()
    return None


def _infer_of3_norm_eps(
    mod: Any,
    norm_names: tuple[str, ...] = ("norm_in", "layer_norm_in", "ln_in", "norm_start", "layer_norm", "norm", "ln"),
    default: float = 1e-5,
) -> float:
    eps = getattr(mod, "eps", None)
    if isinstance(eps, (float, int)):
        return float(eps)
    ln = _get_norm(mod, norm_names)
    if ln is not None:
        ln_eps = getattr(ln, "eps", None)
        if isinstance(ln_eps, (float, int)):
            return float(ln_eps)
    return _infer_norm_eps(mod, default)


def _rel_l2_err(got: Any, ref: Any) -> float:
    import torch

    gf = got.detach().float().reshape(-1)
    rf = ref.detach().float().reshape(-1)
    if gf.shape != rf.shape or not bool(torch.isfinite(gf).all().item()):
        return float("inf")
    denom = float(rf.norm().item()) + 1e-12
    return float((gf - rf).norm().item()) / denom


def _parity_metrics(got: Any, ref: Any) -> dict[str, float]:
    import torch

    gf = got.detach().float().reshape(-1)
    rf = ref.detach().float().reshape(-1)
    if gf.shape != rf.shape:
        return {"rel_l2": float("inf"), "cos": 0.0, "max_abs": float("inf"), "ref_norm": float("nan"), "got_norm": float("nan")}
    if not bool(torch.isfinite(gf).all().item()) or not bool(torch.isfinite(rf).all().item()):
        return {"rel_l2": float("inf"), "cos": 0.0, "max_abs": float("inf"), "ref_norm": float("nan"), "got_norm": float("nan")}
    diff = gf - rf
    r_norm = float(rf.norm().item())
    g_norm = float(gf.norm().item())
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    rel_l2 = float(diff.norm().item()) / (r_norm + 1e-12)
    if r_norm < 1e-12 and g_norm < 1e-12:
        cos = 1.0
    elif r_norm < 1e-12 or g_norm < 1e-12:
        cos = 0.0
    else:
        cos = float(torch.dot(gf, rf).item() / (g_norm * r_norm + 1e-12))
    return {
        "rel_l2": rel_l2,
        "cos": cos,
        "max_abs": max_abs,
        "ref_norm": r_norm,
        "got_norm": g_norm,
    }


def _call_module_eval_no_grad(
    mod: Any,
    call_variants: tuple[tuple[str, Any], ...],
) -> tuple[Any | None, str | None, str | None]:
    """Call *mod* directly in eval+no_grad mode without mutating weights/buffers."""
    import torch

    prev_modes = [(m, bool(m.training)) for m in mod.modules()]
    out: Any = None
    used_variant: str | None = None
    last_exc: str | None = None
    try:
        for m, _ in prev_modes:
            m.training = False
        with torch.inference_mode(False), torch.no_grad():
            for name, fn in call_variants:
                try:
                    out = fn()
                    used_variant = name
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = f"{name}:{type(exc).__name__}:{exc}"
                    continue
    finally:
        for m, was_train in prev_modes:
            m.training = was_train
    return out, used_variant, last_exc


def _log_probe_diag(diag: dict[str, Any]) -> None:
    if os.environ.get("AFM_VERBOSE") == "1":
        logger.info("openfold3 end_bias probe diag: %s", diag)
    else:
        logger.debug("openfold3 end_bias probe diag: %s", diag)


def _probe_of3_block_end_bias_diag(blk: Any) -> dict[str, Any]:
    """Probe full ``blk`` (``PairFormerBlock``) at L=8 on native device to settle bias orientation.

    Required for real OpenFold3 (e.g. v0.5.1) where ``tri_att_end`` is instantiated
    with ``starting=True`` and ``PairBlock`` performs the outer ``z.transpose(-2,-3)``
    and passes ``transpose_bias=True`` at the block call site.
    """
    diag: dict[str, Any] = {
        "result": None,
        "err_trans": None,
        "err_no_t": None,
        "sep": None,
        "device": None,
        "dtype": None,
        "call_variant": None,
        "exc_str": None,
        "reason": "block_none",
    }
    if blk is None:
        return diag

    import torch
    from ariax_formers.torch.ops import OpFlag, _run_pairformer_ref

    params = list(blk.parameters())
    if not params or any(p.device.type == "meta" for p in params):
        diag["reason"] = "block_meta_or_empty"
        return diag

    tm_out = _get_blk_sub(blk, _TM_OUT_ATTRS)
    tm_in = _get_blk_sub(blk, _TM_IN_ATTRS)
    ta_start = _get_blk_sub(blk, _TA_START_ATTRS)
    ta_end = _get_blk_sub(blk, _TA_END_ATTRS)
    tz = _get_blk_sub(blk, _TZ_ATTRS)
    apb = _get_blk_sub(blk, _APB_ATTRS)
    ts = _get_blk_sub(blk, _TS_ATTRS)
    if not (tm_out and tm_in and ta_start and ta_end and tz and apb and ts):
        diag["reason"] = "block_missing_sublayers"
        return diag

    o_lin = _get_linear(tm_out, ("proj_out", "linear_z", "o"))
    ta_b = _get_linear(ta_start, ("linear_b", "proj_z", "b", "linear", "linear_z"))
    ta_q = _get_linear_with_sub(ta_start, ("linear_q", "proj_q", "q"), ("mha",))
    apb_q = _get_linear_with_sub(apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
    _, apb_z = _get_apb_z_norm_and_linear(apb)
    if not (o_lin and ta_b and ta_q and apb_q and apb_z):
        diag["reason"] = "block_missing_linears"
        return diag

    c_z = int(o_lin.out_features)
    h_tri = int(ta_b.out_features)
    d_tri = int(ta_q.out_features) // max(1, h_tri)
    c_s = int(apb_q.in_features)
    h_s = int(apb_z.out_features)
    d_s = int(apb_q.out_features) // max(1, h_s)
    if h_tri <= 0 or d_tri <= 0 or h_s <= 0 or d_s <= 0:
        diag["reason"] = "block_invalid_dims"
        return diag

    raw_w: dict[str, torch.Tensor] = {}
    try:
        _extract_trimul(raw_w, "b0.tm_out", tm_out)
        _extract_trimul(raw_w, "b0.tm_in", tm_in)
        _extract_triattn(raw_w, "b0.ta_start", ta_start)
        _extract_triattn(raw_w, "b0.ta_end", ta_end)
        _extract_transition(raw_w, "b0.tz", tz)
        _extract_apb(raw_w, "b0.apb", apb, blk=blk)
        _extract_transition(raw_w, "b0.ts", ts)
    except Exception as exc:
        diag["exc_str"] = f"block_extract:{type(exc).__name__}:{exc}"
        diag["reason"] = "block_extract_failed"
        return diag

    if (
        "b0.ta_end.b.w" not in raw_w
        or "b0.ta_end.o.w" not in raw_w
        or float(raw_w["b0.ta_end.b.w"].detach().float().abs().max().item()) == 0.0
        or float(raw_w["b0.ta_end.o.w"].detach().float().abs().max().item()) == 0.0
    ):
        diag["reason"] = "block_zero_weights"
        return diag

    probe_dev = raw_w["b0.ta_end.q.w"].device
    probe_dtype = next((p.dtype for p in params if p.is_floating_point()), torch.float32)
    diag["device"] = str(probe_dev)
    diag["dtype"] = str(probe_dtype)

    w_f32 = {k: v.detach().to(device=probe_dev, dtype=torch.float32) for k, v in raw_w.items()}
    eps = _infer_of3_norm_eps(tm_out, ("norm_in", "layer_norm_in", "ln_in", "norm_start"), 1e-5)
    has_off = _norm_has_offset(tm_out)

    gen = torch.Generator(device="cpu").manual_seed(17)
    z_f32 = torch.randn((1, 8, 8, c_z), generator=gen, dtype=torch.float32).to(device=probe_dev)
    s_f32 = torch.randn((1, 8, c_s), generator=gen, dtype=torch.float32).to(device=probe_dev)
    pm_f32 = torch.ones((1, 8, 8), dtype=torch.float32, device=probe_dev)
    sm_f32 = torch.ones((1, 8), dtype=torch.float32, device=probe_dev)

    base_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    try:
        _, ref_z_trans = _run_pairformer_ref(
            s_f32, z_f32, sm_f32, pm_f32, w_f32,
            op_flags=base_flags, n_blocks=1, h_tri=h_tri, d_tri=d_tri,
            h_s=h_s, d_s=d_s, eps_norm=eps, attn_mask_bias=-1e9, norm_has_offset=has_off,
        )
        _, ref_z_no_t = _run_pairformer_ref(
            s_f32, z_f32, sm_f32, pm_f32, w_f32,
            op_flags=base_flags | int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE),
            n_blocks=1, h_tri=h_tri, d_tri=d_tri,
            h_s=h_s, d_s=d_s, eps_norm=eps, attn_mask_bias=-1e9, norm_has_offset=has_off,
        )
    except Exception as exc:
        diag["exc_str"] = f"block_ref:{type(exc).__name__}:{exc}"
        diag["reason"] = "block_ref_failed"
        return diag

    sep = float((ref_z_trans - ref_z_no_t).norm().item()) / (
        max(float(ref_z_trans.norm().item()), float(ref_z_no_t.norm().item())) + 1e-12
    )
    diag["sep"] = sep
    if sep < 1e-3:
        diag["reason"] = "block_low_sep"
        return diag

    z_in = z_f32.to(dtype=probe_dtype)
    s_in = s_f32.to(dtype=probe_dtype)
    pm_in = pm_f32.to(dtype=probe_dtype)
    sm_in = sm_f32.to(dtype=probe_dtype)
    pm_b = pm_f32.bool()
    sm_b = sm_f32.bool()
    blk_out, blk_var, blk_exc = _call_module_eval_no_grad(
        blk,
        (
            ("pos_s_z_sm_pm", lambda: blk(s_in, z_in, sm_in, pm_in)),
            ("kw_of3", lambda: blk(s_in, z_in, si_mask=sm_in, zij_mask=pm_in)),
            ("kw_all_of3", lambda: blk(si=s_in, zij=z_in, si_mask=sm_in, zij_mask=pm_in)),
            ("kw_generic", lambda: blk(s_in, z_in, mask=sm_in, pair_mask=pm_in)),
            ("kw_seq_pair", lambda: blk(s_in, z_in, seq_mask=sm_in, pair_mask=pm_in)),
            ("pos_bool_masks", lambda: blk(s_in, z_in, sm_b, pm_b)),
            ("kw_of3_bool", lambda: blk(s_in, z_in, si_mask=sm_b, zij_mask=pm_b)),
            ("s_z_only", lambda: blk(s_in, z_in)),
        ),
    )
    diag["call_variant"] = blk_var
    diag["exc_str"] = blk_exc
    if blk_out is None or not (isinstance(blk_out, tuple) and len(blk_out) >= 2):
        diag["reason"] = "block_call_failed"
        return diag
    got_z = blk_out[1]
    if not isinstance(got_z, torch.Tensor) or tuple(got_z.shape) != tuple(z_f32.shape):
        diag["reason"] = "block_bad_output"
        return diag

    err_trans = _rel_l2_err(got_z, ref_z_trans)
    err_no_t = _rel_l2_err(got_z, ref_z_no_t)
    diag["err_trans"] = err_trans
    diag["err_no_t"] = err_no_t
    if err_no_t < 0.02 and err_no_t < 0.2 * err_trans:
        diag["result"] = True
        diag["reason"] = "ok_block_no_transpose"
    elif err_trans < 0.02 and err_trans < 0.2 * err_no_t:
        diag["result"] = False
        diag["reason"] = "ok_block_transpose"
    else:
        diag["reason"] = "block_inconclusive"
    return diag


def _probe_of3_end_bias_no_transpose_diag(ta_end: Any, blk: Any | None = None) -> dict[str, Any]:
    """Probe ``ta_end`` (and parent ``blk`` when caller-transposed) on native device.

    Returns a structured diagnostic dict containing ``result`` (``True`` for
    untransposed bias, ``False`` for transposed bias, or ``None`` if inconclusive),
    ``err_trans``, ``err_no_t``, ``sep``, ``device``, ``dtype``, ``call_variant``,
    ``exc_str``, and ``reason``.
    """
    # When ta_end is instantiated with starting=True (real OpenFold3 PairBlock),
    # the parent block performs z.transpose(-2,-3) and passes transpose_bias=True,
    # so probe the parent block directly first.
    if blk is not None and getattr(ta_end, "starting", None) is True:
        blk_diag = _probe_of3_block_end_bias_diag(blk)
        if blk_diag["result"] is not None:
            _log_probe_diag(blk_diag)
            return blk_diag
    diag: dict[str, Any] = {
        "result": None,
        "err_trans": None,
        "err_no_t": None,
        "sep": None,
        "device": None,
        "dtype": None,
        "call_variant": None,
        "exc_str": None,
        "reason": "none",
    }
    if ta_end is None:
        diag["reason"] = "missing_ta_end"
        _log_probe_diag(diag)
        return diag

    import torch
    from ariax_formers.torch.ops import _triattn_ref

    params = list(ta_end.parameters())
    if not params or any(p.device.type == "meta" for p in params):
        diag["reason"] = "meta_or_empty"
        _log_probe_diag(diag)
        return diag

    ta_w: dict[str, torch.Tensor] = {}
    try:
        _extract_triattn(ta_w, "ta", ta_end)
    except Exception as exc:
        diag["exc_str"] = f"extract:{type(exc).__name__}:{exc}"
        diag["reason"] = "extract_failed"
        _log_probe_diag(diag)
        return diag

    req = ("ta.q.w", "ta.k.w", "ta.v.w", "ta.g.w", "ta.b.w", "ta.o.w")
    if not all(k in ta_w for k in req):
        diag["reason"] = "missing_weights"
        _log_probe_diag(diag)
        return diag

    probe_dev = ta_w["ta.q.w"].device
    ln_w = ta_w.get("ta.ln.w")
    cand_dtypes: list[torch.dtype] = []
    for t in (ln_w, ta_w["ta.q.w"]):
        if t is not None and t.is_floating_point() and t.dtype not in cand_dtypes:
            cand_dtypes.append(t.dtype)
    if not cand_dtypes:
        cand_dtypes.append(torch.float32)
    probe_dtype = cand_dtypes[0]
    diag["device"] = str(probe_dev)
    diag["dtype"] = str(probe_dtype)

    ta_w_f32 = {k: v.detach().to(device=probe_dev, dtype=torch.float32) for k, v in ta_w.items()}
    if (
        float(ta_w_f32["ta.b.w"].abs().max().item()) == 0.0
        or float(ta_w_f32["ta.o.w"].abs().max().item()) == 0.0
    ):
        diag["reason"] = "zero_weights"
        _log_probe_diag(diag)
        return diag

    h_tri = int(ta_w_f32["ta.b.w"].shape[0])
    c_z = int(ta_w_f32["ta.q.w"].shape[1])
    q_out = int(ta_w_f32["ta.q.w"].shape[0])
    if h_tri <= 0 or c_z <= 0 or (q_out % h_tri) != 0:
        diag["reason"] = "invalid_dims"
        _log_probe_diag(diag)
        return diag
    d_tri = q_out // h_tri
    eps = _infer_of3_norm_eps(ta_end, ("layer_norm", "norm", "ln"), 1e-5)
    has_off = _norm_has_offset(ta_end)

    gen = torch.Generator(device="cpu").manual_seed(0)
    z_p_f32 = torch.randn((1, 8, 8, c_z), generator=gen, dtype=torch.float32).to(device=probe_dev)
    pm_p_f32 = torch.ones((1, 8, 8), dtype=torch.float32, device=probe_dev)

    try:
        ref_trans = _triattn_ref(
            z_p_f32, pm_p_f32, ta_w_f32, "ta",
            ending=True, end_bias_no_transpose=False,
            h_tri=h_tri, d_tri=d_tri, eps=eps, has_offset=has_off, attn_mask_bias=-1e9,
        )
        ref_no_t = _triattn_ref(
            z_p_f32, pm_p_f32, ta_w_f32, "ta",
            ending=True, end_bias_no_transpose=True,
            h_tri=h_tri, d_tri=d_tri, eps=eps, has_offset=has_off, attn_mask_bias=-1e9,
        )
    except Exception as exc:
        diag["exc_str"] = f"ref:{type(exc).__name__}:{exc}"
        diag["reason"] = "ref_failed"
        _log_probe_diag(diag)
        return diag

    sep = float((ref_trans - ref_no_t).norm().item()) / (
        max(float(ref_trans.norm().item()), float(ref_no_t.norm().item())) + 1e-12
    )
    diag["sep"] = sep
    if sep < 1e-2:
        diag["reason"] = "low_sep"
        _log_probe_diag(diag)
        return diag

    out: Any = None
    used_variant: str | None = None
    last_exc: str | None = None
    used_dtype = probe_dtype
    for dt in cand_dtypes:
        z_p = z_p_f32.to(dtype=dt)
        pm_p = pm_p_f32.to(dtype=dt)
        pm_b = pm_p_f32.bool()
        variants = (
            ("kw_mask", lambda _z=z_p, _m=pm_p: ta_end(_z, mask=_m)),
            ("pos_mask", lambda _z=z_p, _m=pm_p: ta_end(_z, _m)),
            ("kw_mask_bool", lambda _z=z_p, _m=pm_b: ta_end(_z, mask=_m)),
            ("pos_mask_bool", lambda _z=z_p, _m=pm_b: ta_end(_z, _m)),
            ("kw_mask_no_memeff", lambda _z=z_p, _m=pm_p: ta_end(_z, mask=_m, use_memory_efficient_kernel=False)),
            ("kw_mask_no_cueq", lambda _z=z_p, _m=pm_p: ta_end(_z, mask=_m, use_cueq_triangle_attn=False)),
            ("z_only", lambda _z=z_p: ta_end(_z)),
        )
        out, used_variant, last_exc = _call_module_eval_no_grad(ta_end, variants)
        if out is not None:
            used_dtype = dt
            break

    diag["dtype"] = str(used_dtype)
    diag["call_variant"] = used_variant
    diag["exc_str"] = last_exc
    if out is None:
        diag["reason"] = "call_failed"
        _log_probe_diag(diag)
        return diag
    if isinstance(out, tuple) and len(out) > 0:
        out = out[0]
    if not isinstance(out, torch.Tensor) or tuple(out.shape) != tuple(z_p_f32.shape):
        diag["reason"] = "bad_output"
        _log_probe_diag(diag)
        return diag

    err_trans = min(
        _rel_l2_err(out, ref_trans),
        _rel_l2_err(out, z_p_f32 + ref_trans),
        _rel_l2_err(out, ref_trans - z_p_f32),
    )
    err_no_t = min(
        _rel_l2_err(out, ref_no_t),
        _rel_l2_err(out, z_p_f32 + ref_no_t),
        _rel_l2_err(out, ref_no_t - z_p_f32),
    )
    diag["err_trans"] = err_trans
    diag["err_no_t"] = err_no_t
    if err_no_t < 0.05 and err_no_t < 0.2 * err_trans:
        diag["result"] = True
        diag["reason"] = "ok_no_transpose"
    elif err_trans < 0.05 and err_trans < 0.2 * err_no_t:
        diag["result"] = False
        diag["reason"] = "ok_transpose"
    elif blk is not None:
        blk_diag = _probe_of3_block_end_bias_diag(blk)
        if blk_diag["result"] is not None:
            _log_probe_diag(blk_diag)
            return blk_diag
        diag["reason"] = "inconclusive"
    else:
        diag["reason"] = "inconclusive"
    _log_probe_diag(diag)
    return diag


def _probe_of3_end_bias_no_transpose(ta_end: Any, blk: Any | None = None) -> bool | None:
    """Run a tiny detached native-device L=8 probe on ``ta_end``/``blk`` to settle bias orientation.

    Returns ``True`` (untransposed bias), ``False`` (transposed bias),
    or ``None`` when weights are meta/zero/degenerate or the module cannot be probed.
    """
    return _probe_of3_end_bias_no_transpose_diag(ta_end, blk=blk)["result"]


def _resolve_of3_variant_with_source(
    mod: nn.Module,
    *,
    version_hint: str | None = None,
    allow_probe: bool = True,
) -> tuple[str, bool, str]:
    """Return ``(variant, end_bias_no_transpose, source)`` for OpenFold3 v0.4.5 vs v0.5.0+."""
    # 1. Explicit argument / environment override.
    raw = (version_hint or os.environ.get("AFM_OPENFOLD3_VERSION", "")).strip()
    if raw:
        v = _parse_version_tuple(raw)
        return ("v0.4.5", False, "explicit_hint") if v < (0, 5, 0) else ("v0.5.0", True, "explicit_hint")

    layers = _get_layers(mod)
    blk0 = layers[0] if layers else None

    # 2. Direct module / block attribute markers.
    for target in (mod, blk0):
        if target is None:
            continue
        if hasattr(target, "_end_bias_no_transpose"):
            flag = bool(getattr(target, "_end_bias_no_transpose"))
            return ("v0.5.0" if flag else "v0.4.5"), flag, "attr"
        if hasattr(target, "end_bias_no_transpose"):
            flag = bool(getattr(target, "end_bias_no_transpose"))
            return ("v0.5.0" if flag else "v0.4.5"), flag, "attr"
        if hasattr(target, "end_attn_transpose_bias"):
            flag = not bool(getattr(target, "end_attn_transpose_bias"))
            return ("v0.5.0" if flag else "v0.4.5"), flag, "attr"
        of3_ver = getattr(target, "openfold3_version", None)
        if isinstance(of3_ver, str) and of3_ver.strip():
            v = _parse_version_tuple(of3_ver)
            return ("v0.4.5", False, "attr") if v < (0, 5, 0) else ("v0.5.0", True, "attr")

    # 3. Direct tri_att_end attribute markers.
    ta_end = _get_blk_sub(blk0, _TA_END_ATTRS) if blk0 is not None else None
    if ta_end is not None:
        if hasattr(ta_end, "_end_bias_no_transpose"):
            flag = bool(getattr(ta_end, "_end_bias_no_transpose"))
            return ("v0.5.0" if flag else "v0.4.5"), flag, "ta_end_attr"
        if hasattr(ta_end, "end_bias_no_transpose"):
            flag = bool(getattr(ta_end, "end_bias_no_transpose"))
            return ("v0.5.0" if flag else "v0.4.5"), flag, "ta_end_attr"
        if hasattr(ta_end, "end_attn_transpose_bias"):
            flag = not bool(getattr(ta_end, "end_attn_transpose_bias"))
            return ("v0.5.0" if flag else "v0.4.5"), flag, "ta_end_attr"
        if hasattr(ta_end, "transpose_bias"):
            flag = not bool(getattr(ta_end, "transpose_bias"))
            return ("v0.5.0" if flag else "v0.4.5"), flag, "ta_end_attr"

    # 4. Tiny native-device L=8 orientation probe on parent block / tri_att_end.
    if allow_probe and ta_end is not None:
        probed: bool | None = None
        if blk0 is not None and getattr(ta_end, "starting", None) is True:
            blk_diag = _probe_of3_block_end_bias_diag(blk0)
            probed = blk_diag["result"]
            if probed is not None:
                _log_probe_diag(blk_diag)
        if probed is None:
            probed = _probe_of3_end_bias_no_transpose(ta_end)
        if probed is None and blk0 is not None:
            blk_diag = _probe_of3_block_end_bias_diag(blk0)
            probed = blk_diag["result"]
            if probed is not None:
                _log_probe_diag(blk_diag)
        if probed is not None:
            return ("v0.5.0" if probed else "v0.4.5"), probed, "probe"

    # 5. Source inspection fallback (e.g. zero-init weights or meta tensors).
    if blk0 is not None:
        blk_src_flag = _infer_of3_variant_from_block_source(blk0)
        if blk_src_flag is not None:
            return ("v0.5.0" if blk_src_flag else "v0.4.5"), blk_src_flag, "source"
    if ta_end is not None:
        src_flag = _infer_of3_variant_from_source(ta_end)
        if src_flag is not None:
            return ("v0.5.0" if src_flag else "v0.4.5"), src_flag, "source"

    # 6. Installed package metadata / module __version__.
    try:
        pkg_ver = importlib.metadata.version("openfold3")
        v = _parse_version_tuple(pkg_ver)
        return ("v0.4.5", False, "metadata") if v < (0, 5, 0) else ("v0.5.0", True, "metadata")
    except importlib.metadata.PackageNotFoundError:
        pass
    of3_mod = sys.modules.get("openfold3")
    mod_ver = getattr(of3_mod, "__version__", None) if of3_mod is not None else None
    if isinstance(mod_ver, str) and mod_ver.strip():
        v = _parse_version_tuple(mod_ver)
        return ("v0.4.5", False, "metadata") if v < (0, 5, 0) else ("v0.5.0", True, "metadata")

    return "unknown", False, "unknown"


def _resolve_of3_variant(mod: nn.Module, *, version_hint: str | None = None) -> tuple[str, bool]:
    """Return ``(variant, end_bias_no_transpose)`` for OpenFold3 v0.4.5 vs v0.5.0+."""
    variant, flag, _src = _resolve_of3_variant_with_source(mod, version_hint=version_hint)
    return variant, flag


@dataclass(frozen=True)
class OpenFold3ModuleSpec:
    """Detected structural spec for an OpenFold3 PairformerStack or MSAModule."""

    variant: str  # "v0.4.5" | "v0.5.0"
    end_bias_no_transpose: bool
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
    resolve_source: str = "default"
    kind: str = "pairformer"  # "pairformer" | "msa"
    c_m: int = 0
    c_opm: int = 0
    h_msa: int = 0
    d_msa: int = 0
    msa_trans_hidden: int = 0
    returns_bare_z: bool = False


def detect_openfold3_module(
    mod: Any,
    *,
    version_hint: str | None = None,
) -> OpenFold3ModuleSpec | None:
    """Detect OpenFold3 PairformerStack or MSAModuleStack and distinguish v0.4.5 vs v0.5.0."""
    from ariax_formers.torch.ops import OpFlag

    layers = _get_layers(mod)
    if layers is None:
        return None
    blk = layers[0]
    tm_out = _get_blk_sub(blk, _TM_OUT_ATTRS)
    tm_in = _get_blk_sub(blk, _TM_IN_ATTRS)
    ta_start = _get_blk_sub(blk, _TA_START_ATTRS)
    ta_end = _get_blk_sub(blk, _TA_END_ATTRS)
    tz = _get_blk_sub(blk, _TZ_ATTRS)
    if not (tm_out and tm_in and ta_start and ta_end and tz and _is_swiglu_transition(tz)):
        return None

    o_lin = _get_linear(tm_out, ("proj_out", "linear_z", "o"))
    ta_b = _get_linear(ta_start, ("linear_b", "proj_z", "b", "linear", "linear_z"))
    ta_q = _get_linear_with_sub(ta_start, ("linear_q", "proj_q", "q"), ("mha",))
    if not (o_lin and ta_b and ta_q):
        return None

    c_z = int(o_lin.out_features)
    c_z_mid = int(o_lin.in_features)
    h_tri = int(ta_b.out_features)
    d_tri = int(ta_q.out_features) // max(1, h_tri)
    pt_h = _transition_hidden_dim(tz)
    pt_hidden = int(pt_h) if pt_h is not None else 0
    if h_tri <= 0 or d_tri <= 0 or int(ta_q.out_features) != h_tri * d_tri or pt_hidden <= 0:
        return None
    tf = _infer_trans_factor(pt_hidden, c_z)
    if tf is None:
        return None
    has_off = _norm_has_offset(tm_out)
    eps = _infer_of3_norm_eps(tm_out, ("norm_in", "layer_norm_in", "ln_in", "norm_start"), 1e-5)
    n_blocks = len(layers)

    opm = _get_blk_sub(blk, _OPM_ATTRS)
    pwa = _get_blk_sub(blk, _PWA_ATTRS)
    apb = _get_blk_sub(blk, _APB_ATTRS)
    ts = _get_blk_sub(blk, _TS_ATTRS)

    flags_ok, _ = _check_block_unsupported_flags(
        mod,
        layers,
        is_pairformer=(opm is None and pwa is None and (apb is not None or ts is not None)),
    )
    if not flags_ok:
        return None

    # Validate pair stack uniformity across ALL blocks.
    for b_i in layers[1:]:
        b_tmo = _get_blk_sub(b_i, _TM_OUT_ATTRS)
        b_tmi = _get_blk_sub(b_i, _TM_IN_ATTRS)
        b_tas = _get_blk_sub(b_i, _TA_START_ATTRS)
        b_tae = _get_blk_sub(b_i, _TA_END_ATTRS)
        b_tz = _get_blk_sub(b_i, _TZ_ATTRS)
        if not (b_tmo and b_tmi and b_tas and b_tae and b_tz and _is_swiglu_transition(b_tz)):
            return None
        bo = _get_linear(b_tmo, ("proj_out", "linear_z", "o"))
        bb = _get_linear(b_tas, ("linear_b", "proj_z", "b", "linear", "linear_z"))
        bq = _get_linear_with_sub(b_tas, ("linear_q", "proj_q", "q"), ("mha",))
        if bo is None or bb is None or bq is None:
            return None
        if (
            int(bo.out_features) != c_z
            or int(bo.in_features) != c_z_mid
            or int(bb.out_features) != h_tri
            or int(bq.out_features) != h_tri * d_tri
            or _transition_hidden_dim(b_tz) != pt_hidden
            or _norm_has_offset(b_tmo) != has_off
            or _infer_of3_norm_eps(b_tmo, ("norm_in", "layer_norm_in", "ln_in", "norm_start"), 1e-5) != eps
        ):
            return None

    if opm is not None or pwa is not None:
        if opm is None or pwa is None:
            return None
        if bool(getattr(mod, "use_paired_msa", False)):
            return None
        opm_after_pwa = (
            bool(getattr(mod, "opm_after_pwa", False))
            or bool(getattr(mod, "_opm_after_pwa", False))
            or bool(getattr(blk, "opm_after_pwa", False))
            or getattr(mod, "opm_first", None) is False
            or getattr(blk, "opm_first", None) is False
            or getattr(mod, "msa_order", None) == "pwa_first"
        )
        msa_opm_after_pwa_flag = getattr(OpFlag, "MSA_OPM_AFTER_PWA", None)
        if opm_after_pwa and msa_opm_after_pwa_flag is None:
            return None
        opm_a = _get_linear(opm, ("proj_a", "linear_a", "linear_1", "a"))
        opm_b = _get_linear(opm, ("proj_b", "linear_b", "linear_2", "b"))
        opm_o = _get_linear(opm, ("proj_o", "linear_o", "linear_out", "o"))
        pwa_v = _get_linear(pwa, ("proj_v", "linear_v", "linear_no_bias_mv", "v"))
        pwa_b = _get_linear(pwa, ("proj_z", "linear_b", "linear_no_bias_z", "b"))
        if None in (opm_a, opm_b, opm_o, pwa_v, pwa_b):
            return None
        assert opm_a is not None and opm_b is not None and opm_o is not None and pwa_v is not None and pwa_b is not None
        c_m = int(opm_a.in_features)
        c_opm = int(opm_a.out_features)
        if c_opm <= 0 or int(opm_b.out_features) != c_opm or int(opm_o.in_features) != c_opm * c_opm:
            return None
        h_msa = int(pwa_b.out_features)
        d_msa = int(pwa_v.out_features) // max(1, h_msa)
        if h_msa <= 0 or d_msa <= 0 or int(pwa_v.out_features) != h_msa * d_msa:
            return None
        tm = _get_blk_sub(blk, _TM_ATTRS)
        mt_hidden = 0
        if tm is not None:
            if not _is_swiglu_transition(tm):
                return None
            mt_h = _transition_hidden_dim(tm)
            mt_hidden = int(mt_h) if mt_h is not None else 0
            if _validate_trans_factor(c_m, mt_hidden, tf) is None:
                return None
        # Inspect ALL blocks: reject paired/col attention, opm_first mismatch, or partial missing sublayers.
        for i, b_i in enumerate(layers):
            if (
                bool(getattr(b_i, "use_paired_msa", False))
                or getattr(b_i, "msa_att_col", None) is not None
                or getattr(b_i, "col_att", None) is not None
            ):
                return None
            b_opm_after = (
                bool(getattr(b_i, "opm_after_pwa", False))
                or getattr(b_i, "opm_first", None) is False
            )
            if getattr(b_i, "opm_first", None) is not None and b_opm_after != opm_after_pwa:
                return None
            if i == 0:
                continue
            b_opm = _get_blk_sub(b_i, _OPM_ATTRS)
            b_pwa = _get_blk_sub(b_i, _PWA_ATTRS)
            b_tm = _get_blk_sub(b_i, _TM_ATTRS)
            if b_opm is None:
                return None
            boa = _get_linear(b_opm, ("proj_a", "linear_a", "linear_1", "a"))
            bob = _get_linear(b_opm, ("proj_b", "linear_b", "linear_2", "b"))
            boo = _get_linear(b_opm, ("proj_o", "linear_o", "linear_out", "o"))
            if (
                boa is None
                or bob is None
                or boo is None
                or int(boa.in_features) != c_m
                or int(boa.out_features) != c_opm
                or int(bob.out_features) != c_opm
                or int(boo.in_features) != c_opm * c_opm
            ):
                return None
            # Real OpenFold3 MSAModuleStack sets msa_att_row=None and msa_transition=None on layers[-1].
            if i == n_blocks - 1 and b_pwa is None and b_tm is None:
                continue
            if b_pwa is None:
                return None
            bpv = _get_linear(b_pwa, ("proj_v", "linear_v", "linear_no_bias_mv", "v"))
            bpb = _get_linear(b_pwa, ("proj_z", "linear_b", "linear_no_bias_z", "b"))
            if bpv is None or bpb is None or int(bpb.out_features) != h_msa or int(bpv.out_features) != h_msa * d_msa:
                return None
            if tm is not None:
                if b_tm is None or not _is_swiglu_transition(b_tm) or _transition_hidden_dim(b_tm) != mt_hidden:
                    return None
            elif b_tm is not None:
                return None

        variant, end_no_t, resolve_src = _resolve_of3_variant_with_source(
            mod, version_hint=version_hint
        )
        if resolve_src == "unknown":
            return None
        msa_flags = int(OpFlag.TRANS_SWIGLU)
        if opm_after_pwa and msa_opm_after_pwa_flag is not None:
            msa_flags |= int(msa_opm_after_pwa_flag)
        if end_no_t:
            msa_flags |= int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
        last_blk = layers[-1]
        if bool(
            getattr(mod, "skip_last_m_update", False)
            or getattr(last_blk, "is_last_block", False)
            or (_get_blk_sub(last_blk, _PWA_ATTRS) is None and _get_blk_sub(last_blk, _TM_ATTRS) is None)
        ):
            msa_flags |= int(OpFlag.MSA_SKIP_LAST_M_UPDATE)
        msa_flags |= _detect_bias_flags(layers, has_tm=True, has_ta=True, has_opm=True, has_apb=False)
        mod_module = str(getattr(type(mod), "__module__", "") or "")
        returns_bare_z = (
            type(mod).__name__ == "MSAModuleStack"
            or mod_module.startswith("openfold3.core.model.latent.msa_module")
        )
        return OpenFold3ModuleSpec(
            variant=variant,
            end_bias_no_transpose=end_no_t,
            n_blocks=n_blocks,
            c_z=c_z,
            c_z_mid=c_z_mid,
            c_s=0,
            h_tri=h_tri,
            d_tri=d_tri,
            h_s=0,
            d_s=0,
            pair_trans_hidden=pt_hidden,
            single_trans_hidden=0,
            trans_factor=tf,
            op_flags=msa_flags,
            norm_has_offset=has_off,
            eps_norm=eps,
            resolve_source=resolve_src,
            kind="msa",
            c_m=c_m,
            c_opm=c_opm,
            h_msa=h_msa,
            d_msa=d_msa,
            msa_trans_hidden=mt_hidden,
            returns_bare_z=returns_bare_z,
        )

    if not (apb and ts and _is_swiglu_transition(ts)):
        return None
    apb_q = _get_linear_with_sub(apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
    _, apb_z = _get_apb_z_norm_and_linear(apb)
    if not (apb_q and apb_z):
        return None

    c_s = int(apb_q.in_features)
    h_s = int(apb_z.out_features)
    d_s = int(apb_q.out_features) // max(1, h_s)
    st_h = _transition_hidden_dim(ts)
    st_hidden = int(st_h) if st_h is not None else 0
    if h_s <= 0 or d_s <= 0 or int(apb_q.out_features) != h_s * d_s:
        return None
    if st_hidden <= 0 or _validate_trans_factor(c_s, st_hidden, tf) is None:
        return None
    q_has_bias = apb_q.bias is not None
    for b_i in layers[1:]:
        b_apb = _get_blk_sub(b_i, _APB_ATTRS)
        b_ts = _get_blk_sub(b_i, _TS_ATTRS)
        if b_apb is None or b_ts is None or not _is_swiglu_transition(b_ts):
            return None
        bq = _get_linear_with_sub(b_apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
        _, bz = _get_apb_z_norm_and_linear(b_apb)
        if (
            bq is None
            or bz is None
            or int(bq.in_features) != c_s
            or int(bz.out_features) != h_s
            or int(bq.out_features) != h_s * d_s
            or (bq.bias is not None) != q_has_bias
            or _transition_hidden_dim(b_ts) != st_hidden
        ):
            return None

    variant, end_no_t, resolve_src = _resolve_of3_variant_with_source(mod, version_hint=version_hint)
    if resolve_src == "unknown":
        return None
    flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    if q_has_bias:
        flags |= int(OpFlag.SINGLE_Q_BIAS)
    if end_no_t:
        flags |= int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
    flags |= _detect_bias_flags(layers, has_tm=True, has_ta=True, has_opm=False, has_apb=True)

    return OpenFold3ModuleSpec(
        variant=variant,
        end_bias_no_transpose=end_no_t,
        n_blocks=n_blocks,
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
        op_flags=flags,
        norm_has_offset=has_off,
        eps_norm=eps,
        resolve_source=resolve_src,
        kind="pairformer",
    )


def _extract_of3_tensors(
    mod: nn.Module,
    spec: OpenFold3ModuleSpec | None = None,
) -> dict[str, torch.Tensor]:
    layers = _get_layers(mod)
    assert layers is not None
    is_msa = spec is not None and spec.kind == "msa"
    tensors: dict[str, torch.Tensor] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        if is_msa:
            opm = _get_blk_sub(blk, _OPM_ATTRS)
            if opm is not None:
                _extract_opm(tensors, f"{p}.opm", opm)
            pwa = _get_blk_sub(blk, _PWA_ATTRS)
            if pwa is not None:
                _extract_pwa(tensors, f"{p}.pwa", pwa)
            tm = _get_blk_sub(blk, _TM_ATTRS)
            if tm is not None:
                _extract_transition(tensors, f"{p}.tm", tm)
        _extract_trimul(tensors, f"{p}.tm_out", _get_blk_sub(blk, _TM_OUT_ATTRS))  # type: ignore[arg-type]
        _extract_trimul(tensors, f"{p}.tm_in", _get_blk_sub(blk, _TM_IN_ATTRS))  # type: ignore[arg-type]
        _extract_triattn(tensors, f"{p}.ta_start", _get_blk_sub(blk, _TA_START_ATTRS))  # type: ignore[arg-type]
        _extract_triattn(tensors, f"{p}.ta_end", _get_blk_sub(blk, _TA_END_ATTRS))  # type: ignore[arg-type]
        _extract_transition(tensors, f"{p}.tz", _get_blk_sub(blk, _TZ_ATTRS))  # type: ignore[arg-type]
        if not is_msa:
            _extract_apb(tensors, f"{p}.apb", _get_blk_sub(blk, _APB_ATTRS), blk=blk)  # type: ignore[arg-type]
            _extract_transition(tensors, f"{p}.ts", _get_blk_sub(blk, _TS_ATTRS))  # type: ignore[arg-type]
    return tensors


def probe_of3_block_parity(
    stock_block: Any,
    z: Any | None = None,
    s: Any | None = None,
    pair_mask: Any | None = None,
    single_mask: Any | None = None,
    block_idx: int = 0,
) -> dict[str, Any]:
    """Compare one OpenFold3 Pairformer block sublayer-by-sublayer against references.

    Tests ``tri_mul_out``, ``tri_mul_in`` (both ``swap_ab=False`` and ``True``),
    ``tri_att_start``, ``tri_att_end`` (both ``end_bias_no_transpose=False`` and
    ``True``), ``pair_transition``, ``single_attention``, ``single_transition``,
    the native-device ending-bias orientation probe, and full-block outputs for
    all four ``(swap_ab_in, end_bias_no_transpose)`` combinations without
    mutating ``stock_block``.
    """
    import torch
    from ariax_formers.torch.ops import (
        OpFlag,
        _apb_ref,
        _run_pairformer_ref,
        _transition_ref,
        _triattn_ref,
        _trimul_ref,
    )

    tm_out = _get_blk_sub(stock_block, _TM_OUT_ATTRS)
    tm_in = _get_blk_sub(stock_block, _TM_IN_ATTRS)
    ta_start = _get_blk_sub(stock_block, _TA_START_ATTRS)
    ta_end = _get_blk_sub(stock_block, _TA_END_ATTRS)
    tz = _get_blk_sub(stock_block, _TZ_ATTRS)
    apb = _get_blk_sub(stock_block, _APB_ATTRS)
    ts = _get_blk_sub(stock_block, _TS_ATTRS)

    missing_subs = [
        name
        for name, sub in (
            ("tri_mul_out", tm_out),
            ("tri_mul_in", tm_in),
            ("tri_att_start", ta_start),
            ("tri_att_end", ta_end),
            ("pair_transition", tz),
            ("single_attention", apb),
            ("single_transition", ts),
        )
        if sub is None
    ]

    block_children = {name: type(child).__name__ for name, child in stock_block.named_children()}
    end_bias_probe = _probe_of3_end_bias_no_transpose_diag(ta_end, blk=stock_block)
    result: dict[str, Any] = {
        "block_idx": int(block_idx),
        "block_type": type(stock_block).__name__,
        "block_children": block_children,
        "missing_sublayers": missing_subs,
        "end_bias_probe": end_bias_probe,
        "sublayers": {},
        "full_block": {},
    }
    if missing_subs:
        result["error"] = f"missing_sublayers:{','.join(missing_subs)}"
        return result

    o_lin = _get_linear(tm_out, ("proj_out", "linear_z", "o"))
    ta_b = _get_linear(ta_start, ("linear_b", "proj_z", "b", "linear", "linear_z"))
    ta_q = _get_linear_with_sub(ta_start, ("linear_q", "proj_q", "q"), ("mha",))
    apb_q = _get_linear_with_sub(apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
    _, apb_z = _get_apb_z_norm_and_linear(apb)
    if not (o_lin and ta_b and ta_q and apb_q and apb_z):
        result["error"] = "missing_required_linear_projections"
        return result

    c_z = int(o_lin.out_features)
    c_z_mid = int(o_lin.in_features)
    h_tri = int(ta_b.out_features)
    d_tri = int(ta_q.out_features) // max(1, h_tri)
    c_s = int(apb_q.in_features)
    h_s = int(apb_z.out_features)
    d_s = int(apb_q.out_features) // max(1, h_s)

    params = list(stock_block.parameters())
    if z is not None:
        device = z.device
        dtype = z.dtype if z.is_floating_point() else torch.float32
    elif s is not None:
        device = s.device
        dtype = s.dtype if s.is_floating_point() else torch.float32
    elif params:
        device = params[0].device
        dtype = next((p.dtype for p in params if p.is_floating_point()), torch.float32)
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    gen = torch.Generator(device="cpu").manual_seed(17 + int(block_idx))
    if z is None:
        z_in = torch.randn((1, 8, 8, c_z), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    else:
        z_in = z.detach().to(device=device)
    seq_len = int(z_in.shape[-2])
    lead_z = tuple(int(d) for d in z_in.shape[:-3])
    if s is None:
        s_in = torch.randn((*lead_z, seq_len, c_s), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    else:
        s_in = s.detach().to(device=device)
    pm_in = (
        torch.ones((*lead_z, seq_len, seq_len), dtype=z_in.dtype, device=device)
        if pair_mask is None
        else pair_mask.detach().to(device=device)
    )
    sm_in = (
        torch.ones((*lead_z, seq_len), dtype=s_in.dtype, device=device)
        if single_mask is None
        else single_mask.detach().to(device=device)
    )

    p = f"b{int(block_idx)}"
    raw_w: dict[str, torch.Tensor] = {}
    extract_errors: dict[str, str] = {}
    for label, fn in (
        ("tm_out", lambda: _extract_trimul(raw_w, f"{p}.tm_out", tm_out)),
        ("tm_in", lambda: _extract_trimul(raw_w, f"{p}.tm_in", tm_in)),
        ("ta_start", lambda: _extract_triattn(raw_w, f"{p}.ta_start", ta_start)),
        ("ta_end", lambda: _extract_triattn(raw_w, f"{p}.ta_end", ta_end)),
        ("tz", lambda: _extract_transition(raw_w, f"{p}.tz", tz)),
        ("apb", lambda: _extract_apb(raw_w, f"{p}.apb", apb, blk=stock_block)),
        ("ts", lambda: _extract_transition(raw_w, f"{p}.ts", ts)),
    ):
        try:
            fn()
        except Exception as exc:
            extract_errors[label] = f"{type(exc).__name__}:{exc}"

    weights = {k: v.detach().to(device=device, dtype=torch.float32) for k, v in raw_w.items()}
    eps_tm_out = _infer_of3_norm_eps(tm_out, ("norm_in", "layer_norm_in", "ln_in", "norm_start"), 1e-5)
    eps_tm_in = _infer_of3_norm_eps(tm_in, ("norm_in", "layer_norm_in", "ln_in", "norm_start"), 1e-5)
    eps_ta_start = _infer_of3_norm_eps(ta_start, ("layer_norm", "norm", "ln"), 1e-5)
    eps_ta_end = _infer_of3_norm_eps(ta_end, ("layer_norm", "norm", "ln"), 1e-5)
    eps_tz = _infer_of3_norm_eps(tz, ("norm", "layer_norm", "ln", "layernorm1", "layer_norm_1", "norm1"), 1e-5)
    eps_apb = _infer_of3_norm_eps(apb, ("norm_s", "layer_norm_s", "ln_s", "layernorm_a", "layer_norm_a", "norm"), 1e-5)
    eps_ts = _infer_of3_norm_eps(ts, ("norm", "layer_norm", "ln", "layernorm1", "layer_norm_1", "norm1"), 1e-5)
    has_off = _norm_has_offset(tm_out)

    tz_res = _resolve_transition_linears(tz)
    ts_res = _resolve_transition_linears(ts)
    tz_kind = tz_res[0] if tz_res is not None else "unknown"
    ts_kind = ts_res[0] if ts_res is not None else "unknown"

    bias_flags = _detect_bias_flags([stock_block], has_tm=True, has_ta=True, has_opm=False, has_apb=True)
    if apb_q.bias is not None:
        bias_flags |= int(OpFlag.SINGLE_Q_BIAS)

    result.update(
        {
            "device": str(device),
            "dtype": str(dtype),
            "seq_len": seq_len,
            "dims": {
                "c_z": c_z,
                "c_z_mid": c_z_mid,
                "c_s": c_s,
                "h_tri": h_tri,
                "d_tri": d_tri,
                "h_s": h_s,
                "d_s": d_s,
            },
            "norm_has_offset": has_off,
            "eps_norm": eps_tm_out,
            "eps_per_sublayer": {
                "tri_mul_out": eps_tm_out,
                "tri_mul_in": eps_tm_in,
                "tri_att_start": eps_ta_start,
                "tri_att_end": eps_ta_end,
                "pair_transition": eps_tz,
                "single_attention": eps_apb,
                "single_transition": eps_ts,
            },
            "bias_flags": int(bias_flags),
            "bias_flag_names": [
                f.name
                for f in (OpFlag.TRIMUL_HAS_BIAS, OpFlag.TRIATTN_HAS_BIAS, OpFlag.SINGLE_Q_BIAS, OpFlag.SINGLE_GO_BIAS)
                if bias_flags & int(f)
            ],
            "transition_kinds": {"pair_transition": tz_kind, "single_transition": ts_kind},
            "extracted_keys": sorted(weights.keys()),
            "extract_errors": extract_errors,
        }
    )

    z_f32 = z_in.float()
    s_f32 = s_in.float()
    pm_f32 = pm_in.float()
    sm_f32 = sm_in.float()

    def _cmp_sub(
        stock_out: Any | None,
        call_variant: str | None,
        exc_str: str | None,
        ref_delta: torch.Tensor,
        base_in: torch.Tensor,
    ) -> dict[str, Any]:
        if stock_out is None:
            return {"error": exc_str or "call_failed", "call_variant": call_variant}
        got = stock_out[0] if isinstance(stock_out, tuple) and len(stock_out) > 0 else stock_out
        if not isinstance(got, torch.Tensor):
            return {"error": f"non_tensor_output:{type(got).__name__}", "call_variant": call_variant}
        m_delta = _parity_metrics(got, ref_delta)
        m_res = _parity_metrics(got, base_in + ref_delta)
        if m_res["rel_l2"] < m_delta["rel_l2"]:
            return {**m_res, "output_mode": "residual", "call_variant": call_variant}
        return {**m_delta, "output_mode": "delta", "call_variant": call_variant}

    def _run_pair_sub(sub_mod: Any) -> tuple[Any | None, str | None, str | None]:
        pm_b = pm_in.bool()
        return _call_module_eval_no_grad(
            sub_mod,
            (
                ("kw_mask", lambda: sub_mod(z_in, mask=pm_in)),
                ("pos_mask", lambda: sub_mod(z_in, pm_in)),
                ("kw_mask_bool", lambda: sub_mod(z_in, mask=pm_b)),
                ("pos_mask_bool", lambda: sub_mod(z_in, pm_b)),
                ("z_only", lambda: sub_mod(z_in)),
            ),
        )

    def _run_trans_sub(sub_mod: Any, x_in: torch.Tensor, m_in: torch.Tensor) -> tuple[Any | None, str | None, str | None]:
        return _call_module_eval_no_grad(
            sub_mod,
            (
                ("x_only", lambda: sub_mod(x_in)),
                ("kw_mask", lambda: sub_mod(x_in, mask=m_in)),
                ("pos_mask", lambda: sub_mod(x_in, m_in)),
            ),
        )

    sublayers: dict[str, dict[str, Any]] = {}

    # 1. tri_mul_out
    if "tm_out" not in extract_errors:
        out_tmo, var_tmo, exc_tmo = _run_pair_sub(tm_out)
        ref_tmo = _trimul_ref(
            z_f32, pm_f32, weights, f"{p}.tm_out",
            outgoing=True, swap_ab_in=False, eps=eps_tm_out, has_offset=has_off,
        )
        sublayers["tri_mul_out"] = _cmp_sub(out_tmo, var_tmo, exc_tmo, ref_tmo, z_f32)
    else:
        sublayers["tri_mul_out"] = {"error": extract_errors["tm_out"]}

    # 2. tri_mul_in (swap_ab=False & swap_ab=True)
    if "tm_in" not in extract_errors:
        out_tmi, var_tmi, exc_tmi = _run_pair_sub(tm_in)
        ref_tmi_f = _trimul_ref(
            z_f32, pm_f32, weights, f"{p}.tm_in",
            outgoing=False, swap_ab_in=False, eps=eps_tm_in, has_offset=has_off,
        )
        ref_tmi_t = _trimul_ref(
            z_f32, pm_f32, weights, f"{p}.tm_in",
            outgoing=False, swap_ab_in=True, eps=eps_tm_in, has_offset=has_off,
        )
        sublayers["tri_mul_in_swap_false"] = _cmp_sub(out_tmi, var_tmi, exc_tmi, ref_tmi_f, z_f32)
        sublayers["tri_mul_in_swap_true"] = _cmp_sub(out_tmi, var_tmi, exc_tmi, ref_tmi_t, z_f32)
    else:
        sublayers["tri_mul_in_swap_false"] = {"error": extract_errors["tm_in"]}
        sublayers["tri_mul_in_swap_true"] = {"error": extract_errors["tm_in"]}

    # 3. tri_att_start
    if "ta_start" not in extract_errors:
        out_tas, var_tas, exc_tas = _run_pair_sub(ta_start)
        ref_tas = _triattn_ref(
            z_f32, pm_f32, weights, f"{p}.ta_start",
            ending=False, end_bias_no_transpose=False, h_tri=h_tri, d_tri=d_tri,
            eps=eps_ta_start, has_offset=has_off, attn_mask_bias=-1e9,
        )
        sublayers["tri_att_start"] = _cmp_sub(out_tas, var_tas, exc_tas, ref_tas, z_f32)
    else:
        sublayers["tri_att_start"] = {"error": extract_errors["ta_start"]}

    # 4. tri_att_end (end_bias_no_transpose=False & True)
    if "ta_end" not in extract_errors:
        out_tae, var_tae, exc_tae = _run_pair_sub(ta_end)
        ref_tae_f = _triattn_ref(
            z_f32, pm_f32, weights, f"{p}.ta_end",
            ending=True, end_bias_no_transpose=False, h_tri=h_tri, d_tri=d_tri,
            eps=eps_ta_end, has_offset=has_off, attn_mask_bias=-1e9,
        )
        ref_tae_t = _triattn_ref(
            z_f32, pm_f32, weights, f"{p}.ta_end",
            ending=True, end_bias_no_transpose=True, h_tri=h_tri, d_tri=d_tri,
            eps=eps_ta_end, has_offset=has_off, attn_mask_bias=-1e9,
        )
        sublayers["tri_att_end_trans"] = _cmp_sub(out_tae, var_tae, exc_tae, ref_tae_f, z_f32)
        sublayers["tri_att_end_no_trans"] = _cmp_sub(out_tae, var_tae, exc_tae, ref_tae_t, z_f32)
    else:
        sublayers["tri_att_end_trans"] = {"error": extract_errors["ta_end"]}
        sublayers["tri_att_end_no_trans"] = {"error": extract_errors["ta_end"]}

    # 5. pair_transition
    if "tz" not in extract_errors:
        out_tz, var_tz, exc_tz = _run_trans_sub(tz, z_in, pm_in)
        ref_tz = _transition_ref(
            z_f32, weights, f"{p}.tz", swiglu=(tz_kind != "relu_2"), eps=eps_tz, has_offset=has_off,
        )
        sublayers["pair_transition"] = _cmp_sub(out_tz, var_tz, exc_tz, ref_tz, z_f32)
    else:
        sublayers["pair_transition"] = {"error": extract_errors["tz"]}

    # 6. single_attention (AttentionPairBias)
    if "apb" not in extract_errors:
        sm_b = sm_in.bool()
        out_apb, var_apb, exc_apb = _call_module_eval_no_grad(
            apb,
            (
                ("pos_s_z_sm", lambda: apb(s_in, z_in, sm_in)),
                ("kw_mask", lambda: apb(s_in, z_in, mask=sm_in)),
                ("kw_a_z_mask", lambda: apb(a=s_in, z=z_in, mask=sm_in)),
                ("pos_s_z_sm_bool", lambda: apb(s_in, z_in, sm_b)),
                ("kw_mask_bool", lambda: apb(s_in, z_in, mask=sm_b)),
                ("kw_a_z_mask_bool", lambda: apb(a=s_in, z=z_in, mask=sm_b)),
                ("s_z_only", lambda: apb(s_in, z_in)),
            ),
        )
        ref_apb = _apb_ref(
            s_f32, z_f32, sm_f32, weights, f"{p}.apb",
            h_s=h_s, d_s=d_s, eps=eps_apb, has_offset=has_off,
            attn_mask_bias=-1e9, precomputed_bias=False, use_adaln=False,
        )
        sublayers["single_attention"] = _cmp_sub(out_apb, var_apb, exc_apb, ref_apb, s_f32)
    else:
        sublayers["single_attention"] = {"error": extract_errors["apb"]}

    # 7. single_transition
    if "ts" not in extract_errors:
        out_ts, var_ts, exc_ts = _run_trans_sub(ts, s_in, sm_in)
        ref_ts = _transition_ref(
            s_f32, weights, f"{p}.ts", swiglu=(ts_kind != "relu_2"), eps=eps_ts, has_offset=has_off,
        )
        sublayers["single_transition"] = _cmp_sub(out_ts, var_ts, exc_ts, ref_ts, s_f32)
    else:
        sublayers["single_transition"] = {"error": extract_errors["ts"]}

    result["sublayers"] = sublayers

    def _pick_best(k_false: str, k_true: str) -> str | None:
        m_f = sublayers.get(k_false, {})
        m_t = sublayers.get(k_true, {})
        if "rel_l2" not in m_f or "rel_l2" not in m_t:
            return None
        return k_false if m_f["rel_l2"] <= m_t["rel_l2"] else k_true

    result["best_tri_mul_in"] = _pick_best("tri_mul_in_swap_false", "tri_mul_in_swap_true")
    result["best_tri_att_end"] = _pick_best("tri_att_end_trans", "tri_att_end_no_trans")

    # Full-block comparison across all 4 (swap_ab_in, end_bias_no_transpose) combos.
    if not extract_errors:
        sm_b = sm_in.bool()
        pm_b = pm_in.bool()
        blk_out, blk_var, blk_exc = _call_module_eval_no_grad(
            stock_block,
            (
                ("pos_s_z_sm_pm", lambda: stock_block(s_in, z_in, sm_in, pm_in)),
                ("kw_of3", lambda: stock_block(s_in, z_in, si_mask=sm_in, zij_mask=pm_in)),
                ("kw_all_of3", lambda: stock_block(si=s_in, zij=z_in, si_mask=sm_in, zij_mask=pm_in)),
                ("kw_generic", lambda: stock_block(s_in, z_in, mask=sm_in, pair_mask=pm_in)),
                ("kw_seq_pair", lambda: stock_block(s_in, z_in, seq_mask=sm_in, pair_mask=pm_in)),
                ("pos_bool_masks", lambda: stock_block(s_in, z_in, sm_b, pm_b)),
                ("kw_of3_bool", lambda: stock_block(s_in, z_in, si_mask=sm_b, zij_mask=pm_b)),
                ("s_z_only", lambda: stock_block(s_in, z_in)),
            ),
        )
        if blk_out is None or not (isinstance(blk_out, tuple) and len(blk_out) >= 2):
            result["full_block"] = {"error": blk_exc or f"unexpected_output:{type(blk_out).__name__}", "call_variant": blk_var}
        else:
            got_s, got_z = blk_out[0], blk_out[1]
            # Normalize single-block weights to b0.* for _run_pairformer_ref.
            b0_weights = (
                {k.replace(f"{p}.", "b0.", 1): v for k, v in weights.items()}
                if p != "b0"
                else weights
            )
            combos: dict[str, dict[str, Any]] = {}
            best_combo: str | None = None
            best_z_err = float("inf")
            for swap_ab in (False, True):
                for end_no_t in (False, True):
                    fl = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
                    if swap_ab:
                        fl |= int(OpFlag.TRIMUL_IN_SWAP_AB)
                    if end_no_t:
                        fl |= int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
                    ref_s, ref_z = _run_pairformer_ref(
                        s_f32, z_f32, sm_f32, pm_f32, b0_weights,
                        op_flags=fl, n_blocks=1, h_tri=h_tri, d_tri=d_tri,
                        h_s=h_s, d_s=d_s, eps_norm=eps_tm_out,
                        attn_mask_bias=-1e9, norm_has_offset=has_off,
                    )
                    key = f"swap_{int(swap_ab)}_end_no_t_{int(end_no_t)}"
                    ms = _parity_metrics(got_s, ref_s)
                    mz = _parity_metrics(got_z, ref_z)
                    combos[key] = {"s": ms, "z": mz}
                    if mz["rel_l2"] < best_z_err:
                        best_z_err = mz["rel_l2"]
                        best_combo = key
            result["full_block"] = {
                "call_variant": blk_var,
                "combos": combos,
                "best_combo": best_combo,
            }
    else:
        result["full_block"] = {"error": f"extract_errors:{sorted(extract_errors.keys())}"}
    return result


def patch_module(
    mod: Any,
    *,
    version_hint: str | None = None,
    strict: bool = False,
    cache: Any | None = None,
    assume_all_valid_mask: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str = "exact",
    allow_inference_cache: bool = False,
    vram_tape_budget_gb: float | str = "auto",
) -> PatchResult:
    """Attach a deepcopy-safe, reversible zero-patch wrapper onto an OpenFold3 stack."""
    import torch
    from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab, resolve_pf_vram_budget_bytes
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    prec_flags = _resolve_precision_mode_flags(precision_mode, strict=True)
    eff_enable_frozen_bwd = bool(enable_frozen_bwd) and not _prec_forbids_frozen_bwd(prec_flags)
    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    if is_instance_method_patched(mod, "forward", owner_plugin="openfold3") and not promote_autopth_instance(
        mod, "openfold3", auto_instances=_AUTO_PATCHED_INSTANCES, lock=_STATE_LOCK, unpatch_fn=unpatch_module
    ):
        return PatchResult("openfold3", active=True, reason="already_patched", patched_symbols=(f"{type(mod).__name__}.forward",))
    spec = detect_openfold3_module(mod, version_hint=version_hint)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match OpenFold3 PairformerStack signature")
        return PatchResult("openfold3", active=False, reason="structural_signature_mismatch")
    variant, end_no_t, resolve_src = spec.variant, spec.end_bias_no_transpose, spec.resolve_source
    variant_ambiguous = resolve_src in ("default", "metadata", "source", "unknown")
    slab_op_flags = spec.op_flags | prec_flags
    if end_no_t:
        slab_op_flags |= int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
    else:
        slab_op_flags &= ~int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
    probe_state = {"done": not variant_ambiguous, "slab_op_flags": slab_op_flags, "resolve_source": resolve_src}

    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _maybe_reprobe_variant(self_mod: Any) -> int | None:
        if not probe_state["done"]:
            _var, p_no_t, p_src = _resolve_of3_variant_with_source(
                self_mod, version_hint=version_hint, allow_probe=True
            )
            if p_src in ("probe", "explicit_hint", "attr", "ta_end_attr"):
                flags_eff = int(probe_state["slab_op_flags"])
                if p_no_t:
                    flags_eff |= int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
                else:
                    flags_eff &= ~int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)
                probe_state["slab_op_flags"] = flags_eff
                probe_state["resolve_source"] = p_src
                probe_state["done"] = True
        if probe_state["resolve_source"] == "unknown":
            return None
        return int(probe_state["slab_op_flags"])

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)

            def _decline(op_name: str, reason: str) -> Any:
                record_decline("openfold3", op_name, reason)
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if spec.kind == "msa":
                op_name = "msa_module_fwd"
                if is_verify_declined("openfold3", op_name, self_mod):
                    return _decline(op_name, "verify_mismatch_cached")
                first_probe = (
                    args[0]
                    if len(args) > 0
                    else kwargs.get("feats", kwargs.get("input_feature_dict", kwargs.get("batch", kwargs.get("m"))))
                )
                dict_call = isinstance(first_probe, Mapping)
                if dict_call:
                    bound_vals, bind_reason = _bind_contract_or_varargs(
                        bind_fn, bind_inst, args, kwargs, contract=_OF3_MSA_DICT_CONTRACT
                    )
                    if bound_vals is None:
                        return _decline(op_name, f"contract:{bind_reason}")
                    first = bound_vals.get("feats")
                    z = bound_vals.get("z")
                    emb = bound_vals.get("s_inputs")
                    raw_pm = bound_vals.get("pair_mask")
                    if not isinstance(first, Mapping) or not isinstance(z, torch.Tensor):
                        return _decline(op_name, "non_tensor_inputs")
                    if self_mod.training:
                        return _decline(op_name, "training_or_trainable")
                    if _autograd_active(torch):
                        if any(p.requires_grad for p in self_mod.parameters()):
                            return _decline(op_name, "param_requires_grad")
                        if z.requires_grad or (isinstance(emb, torch.Tensor) and emb.requires_grad):
                            return _decline(op_name, "input_requires_grad")
                    feats_eff = dict(first)
                    if raw_pm is not None and feats_eff.get("pair_mask") is None:
                        feats_eff["pair_mask"] = raw_pm
                    prep = _prepare_dict_msa_inputs(
                        self_mod,
                        feats_eff,
                        z,
                        emb,
                        msa_proj_names=("linear_no_bias_m", "msa_proj", "linear_m"),
                        s_proj_names=("linear_no_bias_s", "s_proj", "linear_s"),
                        subsample_flag_attr="subsample_msa",
                        subsample_size_attr="num_subsampled_msa",
                    )
                    if prep is None:
                        return _decline(op_name, "msa_dict_prep_declined")
                    m, msa_mask, pair_mask, mm_was_none, pm_was_none = prep
                else:
                    bound_vals, bind_reason = _bind_contract_or_varargs(
                        bind_fn, bind_inst, args, kwargs, contract=_OF3_MSA_DIRECT_CONTRACT
                    )
                    if bound_vals is None:
                        return _decline(op_name, f"contract:{bind_reason}")
                    m = bound_vals.get("m")
                    z = bound_vals.get("z")
                    msa_mask = bound_vals.get("msa_mask")
                    pair_mask = bound_vals.get("pair_mask")
                    if not (isinstance(m, torch.Tensor) and isinstance(z, torch.Tensor)):
                        return _decline(op_name, "non_tensor_inputs")
                    if (msa_mask is not None and not isinstance(msa_mask, torch.Tensor)) or (
                        pair_mask is not None and not isinstance(pair_mask, torch.Tensor)
                    ):
                        return _decline(op_name, "non_tensor_masks")
                    mm_was_none = msa_mask is None
                    pm_was_none = pair_mask is None
                    if msa_mask is None:
                        msa_mask = _tag_all_valid_mask(torch.ones(m.shape[:-1], dtype=m.dtype, device=m.device))
                    elif msa_mask.dtype == torch.bool:
                        msa_mask = msa_mask.to(dtype=z.dtype)
                    if pair_mask is None:
                        pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
                    elif pair_mask.dtype == torch.bool:
                        pair_mask = pair_mask.to(dtype=z.dtype)
                if not _supported_batch_and_masks(z, m=m, msa_mask=msa_mask, pair_mask=pair_mask):
                    return _decline(op_name, "unsupported_batch_or_mask_shape")
                if z.is_cuda and spec.c_opm != 32:
                    return _decline(op_name, "cuda_opm_dim_unsupported")
                ok, acc_reason = _can_accelerate_module(self_mod, m, z, msa_mask, pair_mask)
                if not ok:
                    return _decline(op_name, acc_reason)
                dtype_ok, (m_in, z_in), (orig_m_dt, orig_z_dt), dt_reason = _prepare_cuda_bf16_inputs(
                    (m, z), allow_cast_fp32=False
                )
                if not dtype_ok:
                    return _decline(op_name, dt_reason)
                if z_in.device.type == "mps":
                    if (
                        self_mod.training
                        or _autograd_active(torch)
                        or (bool(torch.is_grad_enabled()) and (z_in.requires_grad or m_in.requires_grad))
                    ):
                        return _decline(op_name, "mps_training_or_grad_disabled")
                    if m_in.dtype != z_in.dtype or z_in.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                        return _decline(op_name, "mps_dtype_mismatch")
                    _bit_all_valid = int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17))
                    _mps_mask_flags, mps_mask_class = _resolve_op_mask_flags_and_class(
                        pair_mask=pair_mask,
                        msa_mask=msa_mask,
                        pair_mask_was_none=pm_was_none,
                        msa_mask_was_none=mm_was_none,
                        assume_all_valid_mask=assume_all_valid_mask,
                        has_msa_mask=True,
                        allow_separable_padded=False,
                        allow_uncached_inference_scan=True,
                    )
                    if mps_mask_class != "all_valid" or (_mps_mask_flags & _bit_all_valid) == 0:
                        return _decline(
                            op_name,
                            "mask:msa_partial" if mps_mask_class == "all_valid" else f"mask:{mps_mask_class}",
                        )
                    cur_slab_flags_m = _maybe_reprobe_variant(self_mod)
                    if cur_slab_flags_m is None:
                        return _decline(op_name, "unknown_of3_variant")
                    try:
                        from ariax_formers.metal import _mps_dispatch

                        is_swiglu_m = bool(cur_slab_flags_m & int(getattr(OpFlag, "TRANS_SWIGLU", 0)))
                        end_no_t_m = bool(
                            cur_slab_flags_m & int(getattr(OpFlag, "TRIATTN_END_BIAS_NO_TRANSPOSE", 0))
                        )
                        mps_res = _mps_dispatch.dispatch_plugin_msa_stack(
                            self_mod,
                            m_in,
                            z_in,
                            weights=_extract_of3_tensors(self_mod, spec),
                            n_blocks=spec.n_blocks,
                            h_pwa=spec.h_msa,
                            d_pwa=spec.d_msa,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            msa_mask=None if mm_was_none else msa_mask,
                            pair_mask=None if pm_was_none else pair_mask,
                            opm_after_pwa=bool(cur_slab_flags_m & int(getattr(OpFlag, "MSA_OPM_AFTER_PWA", 0))),
                            skip_last_msa=bool(cur_slab_flags_m & int(getattr(OpFlag, "MSA_SKIP_LAST_M_UPDATE", 0))),
                            opm_bias_after_mean=bool(cur_slab_flags_m & int(getattr(OpFlag, "OPM_BIAS_AFTER_MEAN", 0))),
                            pair_is_relu=not is_swiglu_m,
                            msa_is_relu=not is_swiglu_m,
                            end_bias_no_transpose=end_no_t_m,
                            norm_has_offset=spec.norm_has_offset,
                            eps=spec.eps_norm,
                            opm_eps=1e-3,
                        )
                    except Exception:
                        mps_res = None
                    if mps_res is None:
                        return _decline(op_name, "mps_unsupported")
                    m_out_m, z_out_m = mps_res
                    z_out_m = _restore_tensor_dtype(z_out_m, orig_z_dt)
                    m_out_m = _restore_tensor_dtype(m_out_m, orig_m_dt)
                    cand_out_m = z_out_m if (dict_call or spec.returns_bare_z) else (m_out_m, z_out_m)
                    out_m = maybe_verify_output(
                        "openfold3",
                        op_name,
                        self_mod,
                        lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                        cand_out_m,
                    )
                    if not is_verify_declined("openfold3", op_name, self_mod):
                        record_dispatch("openfold3", op_name, "mps")
                    return out_m
                eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                if eff_arch is None:
                    return _decline(op_name, "unsupported_cuda_arch")
                cur_slab_flags = _maybe_reprobe_variant(self_mod)
                if cur_slab_flags is None:
                    return _decline(op_name, "unknown_of3_variant")
                mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                    pair_mask=pair_mask,
                    msa_mask=msa_mask,
                    pair_mask_was_none=pm_was_none,
                    msa_mask_was_none=mm_was_none,
                    assume_all_valid_mask=assume_all_valid_mask,
                    has_msa_mask=True,
                    allow_separable_padded=False,
                    allow_uncached_inference_scan=True,
                )
                if not _is_pair_mask_supported_for_native(mask_class):
                    return _decline(op_name, f"mask:{mask_class}")
                call_flags = cur_slab_flags | mask_flags
                if mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                    call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
                msa_mask_arg = msa_mask
                if z_in.is_cuda and (
                    mm_was_none or _classify_single_mask_all_valid(msa_mask) == "all_valid"
                ):
                    msa_mask_arg = torch.empty((0,), dtype=torch.uint8, device=z_in.device)
                prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
                params = list(self_mod.parameters())
                blocked, cap_reason = _is_capturing_uncached(
                    self_mod,
                    params,
                    device=z_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(ModelKind.MSA_PAIRFORMER),
                    op_flags=cur_slab_flags,
                    cache=active_cache,
                )
                if blocked:
                    return _decline(op_name, cap_reason)
                try:
                    entry = active_cache.get_or_build(
                        self_mod,
                        params,
                        device=z_in.device,
                        arch_id=eff_arch,
                        precision_policy=prec_pol,
                        model_kind=int(ModelKind.MSA_PAIRFORMER),
                        op_flags=cur_slab_flags,
                        allow_inference_cache=bool(allow_inference_cache),
                        builder=lambda: pack_pairformer_slab(
                            _extract_of3_tensors(self_mod, spec),
                            device=z_in.device,
                            model_kind=int(ModelKind.MSA_PAIRFORMER),
                            op_flags=cur_slab_flags,
                            n_blocks=spec.n_blocks,
                            c_z=spec.c_z,
                            c_z_mid=spec.c_z_mid,
                            c_s=0,
                            c_m=spec.c_m,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            h_s=0,
                            d_s=0,
                            h_m=spec.h_msa,
                            d_m=spec.d_msa,
                            trans_factor=spec.trans_factor,
                            eps_norm=spec.eps_norm,
                            norm_has_offset=spec.norm_has_offset,
                            arch_id=eff_arch,
                            c_opm=spec.c_opm,
                            opm_eps=1e-3,
                            attn_mask_bias=-1e9,
                        ),
                    )
                    ws = _get_workspace(z_in.device)
                    m_out, z_out, _ = torch.ops.ariax_formers.msa_module_fwd(
                        m_in, z_in, msa_mask_arg, pair_mask, entry.slab, ws,
                        int(ModelKind.MSA_PAIRFORMER), call_flags, spec.n_blocks, spec.c_z_mid,
                        spec.c_opm, spec.h_tri, spec.d_tri, spec.h_msa, spec.d_msa,
                        spec.pair_trans_hidden, spec.msa_trans_hidden,
                        spec.eps_norm, 1e-3, spec.norm_has_offset, False,
                    )
                    z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                    m_out = _restore_tensor_dtype(m_out, orig_m_dt)
                except Exception as exc:
                    logger.debug("openfold3 %s native dispatch failed, falling back: %s", op_name, exc)
                    return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
                cand_out = z_out if (dict_call or spec.returns_bare_z) else (m_out, z_out)
                out = maybe_verify_output(
                    "openfold3",
                    op_name,
                    self_mod,
                    lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                    cand_out,
                )
                if not is_verify_declined("openfold3", op_name, self_mod):
                    record_dispatch("openfold3", op_name, "cuda" if z_in.is_cuda else "cpu")
                return out

            op_name = "pairformer_fwd"
            if is_verify_declined("openfold3", op_name, self_mod):
                return _decline(op_name, "verify_mismatch_cached")
            bound_vals, bind_reason = _bind_contract_or_varargs(
                bind_fn, bind_inst, args, kwargs, contract=_OF3_PAIRFORMER_CONTRACT
            )
            if bound_vals is None:
                return _decline(op_name, f"contract:{bind_reason}")
            s = bound_vals.get("s")
            z = bound_vals.get("z")
            seq_mask = bound_vals.get("seq_mask")
            pair_mask = bound_vals.get("pair_mask")
            if not (isinstance(s, torch.Tensor) and isinstance(z, torch.Tensor)):
                return _decline(op_name, "non_tensor_inputs")
            if (seq_mask is not None and not isinstance(seq_mask, torch.Tensor)) or (
                pair_mask is not None and not isinstance(pair_mask, torch.Tensor)
            ):
                return _decline(op_name, "non_tensor_masks")
            sm_was_none = seq_mask is None
            pm_was_none = pair_mask is None
            if seq_mask is None:
                seq_mask = _tag_all_valid_mask(torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device))
            if pair_mask is None:
                pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
            if not _supported_batch_and_masks(z, s=s, seq_mask=seq_mask, pair_mask=pair_mask):
                return _decline(op_name, "unsupported_batch_or_mask_shape")
            if _autograd_active(torch) and (seq_mask.requires_grad or pair_mask.requires_grad):
                return _decline(op_name, "mask_requires_grad")
            ok, acc_reason = _can_accelerate_module(self_mod, s, z, allow_frozen_input_grad=eff_enable_frozen_bwd)
            if not ok:
                return _decline(op_name, acc_reason)
            dtype_ok, (s_in, z_in), (orig_s_dt, orig_z_dt), dt_reason = _prepare_cuda_bf16_inputs(
                (s, z), allow_cast_fp32=False
            )
            if not dtype_ok:
                return _decline(op_name, dt_reason)
            if z_in.device.type == "mps":
                if self_mod.training or _autograd_active(torch):
                    return _decline(op_name, "mps_training_or_grad_disabled")
                _mps_mask_flags, mps_mask_class = _resolve_op_mask_flags_and_class(
                    pair_mask=pair_mask,
                    seq_mask=seq_mask,
                    pair_mask_was_none=pm_was_none,
                    seq_mask_was_none=sm_was_none,
                    assume_all_valid_mask=assume_all_valid_mask,
                    has_seq_mask=True,
                    allow_uncached_inference_scan=True,
                )
                if not _is_pair_mask_supported_for_native(mps_mask_class):
                    return _decline(op_name, f"mask:{mps_mask_class}")
                if mps_mask_class != "all_valid" and _has_fully_masked_attention_row(
                    pair_mask, None if sm_was_none else seq_mask
                ):
                    return _decline(op_name, "mask:fully_masked_row")
                cur_slab_flags_m = _maybe_reprobe_variant(self_mod)
                if cur_slab_flags_m is None:
                    return _decline(op_name, "unknown_of3_variant")
                try:
                    from ariax_formers.metal import _mps_dispatch

                    mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                        "pairformer",
                        self_mod,
                        {"s": s_in, "z": z_in, "pair_mask": pair_mask, "seq_mask": seq_mask},
                        weights=_extract_of3_tensors(self_mod),
                        n_blocks=spec.n_blocks,
                        op_flags=cur_slab_flags_m,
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
                    return _decline(op_name, "mps_unsupported")
                s_out_m = _restore_tensor_dtype(mps_res[0], orig_s_dt)
                z_out_m = _restore_tensor_dtype(mps_res[1], orig_z_dt)
                out_m = maybe_verify_output(
                    "openfold3",
                    op_name,
                    self_mod,
                    lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                    (s_out_m, z_out_m),
                )
                if not is_verify_declined("openfold3", op_name, self_mod):
                    record_dispatch("openfold3", op_name, "mps")
                return out_m
            eff_arch = _resolve_cuda_arch_for_device(z_in.device)
            if eff_arch is None:
                return _decline(op_name, "unsupported_cuda_arch")
            cur_slab_flags = _maybe_reprobe_variant(self_mod)
            if cur_slab_flags is None:
                return _decline(op_name, "unknown_of3_variant")
            save_for_bwd = bool(
                eff_enable_frozen_bwd
                and torch.is_grad_enabled()
                and not torch.is_inference_mode_enabled()
                and (z_in.requires_grad or s_in.requires_grad)
            )
            mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                pair_mask=pair_mask,
                seq_mask=seq_mask,
                pair_mask_was_none=pm_was_none,
                seq_mask_was_none=sm_was_none,
                assume_all_valid_mask=assume_all_valid_mask,
                has_seq_mask=True,
                allow_uncached_inference_scan=True,
            )
            if not _is_pair_mask_supported_for_native(mask_class):
                return _decline(op_name, f"mask:{mask_class}")
            call_flags = cur_slab_flags | mask_flags
            if mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
            prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
            params = list(self_mod.parameters())
            blocked, cap_reason = _is_capturing_uncached(
                self_mod,
                params,
                device=z_in.device,
                arch_id=eff_arch,
                precision_policy=prec_pol,
                model_kind=int(ModelKind.OPENFOLD3),
                op_flags=cur_slab_flags,
                cache=active_cache,
            )
            if blocked:
                return _decline(op_name, cap_reason)
            try:
                entry = active_cache.get_or_build(
                    self_mod,
                    params,
                    device=z_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(ModelKind.OPENFOLD3),
                    op_flags=cur_slab_flags,
                    allow_inference_cache=bool(allow_inference_cache),
                    builder=lambda: pack_pairformer_slab(
                        _extract_of3_tensors(self_mod),
                        device=z_in.device,
                        model_kind=int(ModelKind.OPENFOLD3),
                        op_flags=cur_slab_flags,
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
                    ),
                )
                ws = _get_workspace(z_in.device)
                budget_b = (
                    resolve_pf_vram_budget_bytes(
                        vram_tape_budget_gb,
                        z_in.device,
                        num_blocks=spec.n_blocks,
                        seq_len=int(z_in.shape[-2]),
                        c_z=spec.c_z,
                        c_s=spec.c_s,
                        has_single=bool(call_flags & int(OpFlag.SINGLE_APB)),
                    )
                    if save_for_bwd
                    else 0
                )
                s_out, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                    s_in, z_in, seq_mask, pair_mask, entry.slab, ws,
                    int(ModelKind.OPENFOLD3), call_flags, spec.n_blocks, spec.c_z_mid,
                    spec.h_tri, spec.d_tri, spec.h_s, spec.d_s,
                    spec.pair_trans_hidden, spec.single_trans_hidden,
                    spec.eps_norm, -1e9, spec.norm_has_offset, save_for_bwd, budget_b,
                )
                s_out = _restore_tensor_dtype(s_out, orig_s_dt)
                z_out = _restore_tensor_dtype(z_out, orig_z_dt)
            except Exception as exc:
                logger.debug("openfold3 %s native dispatch failed, falling back: %s", op_name, exc)
                return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
            out = maybe_verify_output(
                "openfold3",
                op_name,
                self_mod,
                lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                (s_out, z_out),
            )
            if not is_verify_declined("openfold3", op_name, self_mod):
                record_dispatch("openfold3", op_name, "cuda" if z_in.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not is_instance_method_patched(mod, "forward", owner_plugin="openfold3"):
        unpatch_instance_method(mod, "forward", "openfold3")
    installed = patch_instance_method(
        mod, "forward", _wrapper_factory, owner_plugin="openfold3", strict=strict
    )
    if not installed:
        return PatchResult("openfold3", active=False, reason="patch_ownership_conflict")
    if captured_orig:
        _attach_weak_wrapped(mod, "forward", captured_orig[0], orig_kind)
    _ORIGINAL_INST_FORWARDS[mod] = orig_token
    return PatchResult(
        "openfold3",
        active=True,
        reason=f"patched_{spec.variant}_{spec.kind}" if spec.kind == "msa" else f"patched_{spec.variant}",
        patched_symbols=(f"{type(mod).__name__}.forward",),
    )


def unpatch_module(mod: Any) -> PatchResult:
    removed_pm = unpatch_instance_method(mod, "forward", "openfold3")
    orig = _ORIGINAL_INST_FORWARDS.pop(mod, None)
    if not removed_pm and orig is None:
        return PatchResult("openfold3", active=False, reason="not_patched")
    fwd_still_patched = is_instance_method_patched(mod, "forward")
    if (
        not removed_pm
        and orig is not None
        and not fwd_still_patched
        and can_fallback_restore_forward(mod, "openfold3")
    ):
        _restore_orig_forward(mod, orig)
    if not removed_pm and fwd_still_patched:
        return PatchResult("openfold3", active=False, reason="owned_by_other_plugin")
    try:
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE
        GLOBAL_TORCH_SLAB_CACHE.invalidate(mod)
    except ImportError:
        pass
    return PatchResult("openfold3", active=False, reason="unpatched")


class OpenFold3Plugin(UpstreamPlugin):
    name = "openfold3"
    trigger_modules = (
        "openfold3.core.model.latent.pairformer",
        "openfold3.core.model.layers.msa",
        "openfold3.core.model.latent.msa_module",
        "openfold3.core.model.layers.diffusion_transformer",
    )

    def __init__(self) -> None:
        super().__init__()
        self._enable_frozen_bwd = True
        self._precision_mode = "exact"
        self._allow_inference_cache = False

    @guarded_plugin_patch
    def patch(
        self,
        *,
        strict: bool = False,
        enable_frozen_bwd: bool = True,
        precision_mode: str | None = None,
        allow_inference_cache: bool = False,
    ) -> PatchResult:
        eff_precision_mode = _resolve_torch_plugin_precision_mode(precision_mode, strict=strict)
        eff_source = current_patch_source()
        already_active = self._active
        prev_source, upgrading_source, should_apply_config = begin_plugin_config_upgrade(
            self, eff_source=eff_source, already_active=already_active
        )

        prev_cfg = (self._enable_frozen_bwd, self._precision_mode, self._allow_inference_cache)
        if should_apply_config:
            self._enable_frozen_bwd = bool(enable_frozen_bwd)
            self._precision_mode = eff_precision_mode
            self._allow_inference_cache = bool(allow_inference_cache)
        config_changed = already_active and should_apply_config and (
            (self._enable_frozen_bwd, self._precision_mode, self._allow_inference_cache) != prev_cfg
        )
        patched: list[str] = []
        seen_classes: set[int] = set()
        found_any = False
        saw_explicit_api = False
        # A later import can reveal new classes after an explicit install.
        install_source = higher_patch_source(prev_source, eff_source)
        with patch_source_scope(install_source), PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in (
                ("openfold3.core.model.latent.pairformer", "PairFormerStack"),
                ("openfold3.core.model.layers.msa", "MSAModule"),
                ("openfold3.core.model.layers.msa", "MSAModuleStack"),
                ("openfold3.core.model.latent.msa_module", "MSAModuleStack"),
            ):
                cls, opted_out = resolve_candidate_class(mod_name, cls_name)
                saw_explicit_api = saw_explicit_api or opted_out
                if cls is None:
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
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if detect_openfold3_module(inst) is not None and not is_instance_method_patched(inst, "forward"):
                            with patch_source_scope(cls_src):
                                res = patch_module(
                                    inst,
                                    enable_frozen_bwd=self._enable_frozen_bwd,
                                    precision_mode=self._precision_mode,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                with _STATE_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
                        return orig_fn(inst, *args, **kwargs)
                    return _cls_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

            for mod_name, cls_name in (
                ("openfold3.core.model.layers.diffusion_transformer", "DiffusionTransformer"),
            ):
                cls, opted_out = resolve_candidate_class(mod_name, cls_name)
                saw_explicit_api = saw_explicit_api or opted_out
                if cls is None:
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_diff_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_diff_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if (
                            detect_diffusion_transformer_module(inst, attn_mask_bias=-1e9) is not None
                            and not is_instance_method_patched(inst, "forward")
                        ):
                            with patch_source_scope(cls_src):
                                res = patch_diffusion_transformer_module(
                                    inst,
                                    plugin_name=self.name,
                                    orig_registry=_ORIGINAL_INST_FORWARDS,
                                    attn_mask_bias=-1e9,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                with _STATE_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
                        return orig_fn(inst, *args, **kwargs)
                    return _cls_diff_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_diff_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

        if not found_any and not already_active:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            reason = "openfold3_not_installed"
            if strict:
                raise RuntimeError(f"OpenFold3 plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)

        def _reset_graph(inst: Any) -> None:
            try:
                from ariax_formers.plugins import boltz2 as _b2

                _b2._reset_diff_graph_runner(inst)
            except Exception:
                pass

        def _unpatch_lazy(inst: Any) -> None:
            unpatch_module(inst)
            _reset_graph(inst)

        def _cleanup(inst: Any) -> None:
            _ORIGINAL_INST_FORWARDS.pop(inst, None)
            _reset_graph(inst)
            try:
                from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

                GLOBAL_TORCH_SLAB_CACHE.invalidate(inst)
            except ImportError:
                pass

        self._active = True
        finalize_plugin_provenance(
            self,
            eff_source=eff_source,
            prev_source=prev_source,
            upgrading_source=upgrading_source,
            config_changed=config_changed,
            refresh_fn=lambda **kw: refresh_lazy_plugin_instances(
                self.name,
                auto_instances=_AUTO_PATCHED_INSTANCES,
                lock=_STATE_LOCK,
                extra_registries=(_ORIGINAL_INST_FORWARDS,),
                unpatch_fn=_unpatch_lazy,
                cleanup_autopth=_cleanup,
                **kw,
            ),
            detail=(
                f"precision_mode={self._precision_mode}, enable_frozen_bwd={self._enable_frozen_bwd}, "
                f"allow_inference_cache={self._allow_inference_cache}"
            ),
        )
        if already_active:
            return PatchResult(
                self.name,
                active=True,
                reason="patched" if (patched or upgrading_source or config_changed) else "already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        return PatchResult(self.name, active=True, reason="patched", patched_symbols=tuple(patched))

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            insts = list(_AUTO_PATCHED_INSTANCES)
            _AUTO_PATCHED_INSTANCES.clear()
        for inst in insts:
            unpatch_module(inst)
        try:
            from ariax_formers.plugins import boltz2 as _b2

            for inst in insts:
                if not is_instance_method_patched(inst, "forward") or is_instance_method_patched(
                    inst, "forward", owner_plugin=self.name
                ):
                    _b2._reset_diff_graph_runner(inst)
        except Exception:
            pass
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        self._clear_patch_source()
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(OpenFold3Plugin())


def patch_openfold3(
    *,
    strict: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str | None = None,
    allow_inference_cache: bool = False,
) -> PatchResult:
    return PLUGIN.patch(
        strict=strict,
        enable_frozen_bwd=enable_frozen_bwd,
        precision_mode=precision_mode,
        allow_inference_cache=allow_inference_cache,
    )


def unpatch_openfold3() -> PatchResult:
    return PLUGIN.unpatch()
