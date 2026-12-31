# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Native deterministic Metal 4 / MSL 3.1 ``torch.autograd.Function`` wrappers.

Strict lazy-import invariant: importing this module NEVER imports ``torch``,
``jax``, or ``numpy``, and NEVER initializes a Metal or MPS device.

All backward passes execute directly through ``torch.ops.ariax_formers_mps.*``
with zero floating-point atomics (bitwise deterministic gradients):
  - ``triattn_bwd``
  - ``single_apb_bwd``
  - ``pair_swiglu_bwd``
  - ``trimul_bwd``
  - ``ipa_bwd_v2``
  - ``edge_attn_bwd``
  - ``edge_reduce_bwd``
"""
from __future__ import annotations

from typing import Any, Callable


def _to_f32_opt(torch: Any, t: Any | None) -> Any | None:
    if t is None:
        return None
    return t if t.dtype == torch.float32 else t.to(torch.float32)


def _cast_opt(t: Any | None, dtype: Any | None) -> Any | None:
    if t is None or dtype is None or int(t.numel()) == 0:
        return None
    return t if t.dtype == dtype else t.to(dtype)


def _nonempty_or_none(t: Any | None) -> Any | None:
    if t is None or int(t.numel()) == 0:
        return None
    return t


def _opt_detach(t: Any | None) -> Any | None:
    return t.detach() if t is not None else None


def _opt_cast_detach(t: Any | None, dtype: Any) -> Any | None:
    if t is None:
        return None
    d = t.detach()
    return d if d.dtype == dtype else d.to(dtype)


def make_triattn_fn(ext: Any, ref_with_lse: Callable[..., tuple[Any, Any]]) -> type:
    """Build native F+B ``torch.autograd.Function`` for Triangle Attention."""
    import torch

    class _TriAttnNativeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: Any,
            k: Any,
            v: Any,
            pair_bias: Any | None,
            mask: Any | None,
            gate: Any | None,
            is_ending: bool,
            bias_bhlh: bool,
            bias_transpose: bool,
            caller_write_lse: bool,
            scale: float,
        ) -> tuple[Any, Any]:
            mf = _to_f32_opt(torch, _opt_detach(mask))
            out, lse = ext.triattn_fwd(
                q.detach(),
                k.detach(),
                v.detach(),
                _opt_detach(pair_bias),
                mf,
                _opt_detach(gate),
                bool(is_ending),
                bool(bias_bhlh),
                bool(bias_transpose),
                True,  # always write LSE for native backward
                float(scale),
            )
            ctx.save_for_backward(q, k, v, pair_bias, mf, gate, out, lse)
            ctx.cfg = (bool(is_ending), bool(bias_bhlh), bool(bias_transpose), float(scale), bool(caller_write_lse))
            if caller_write_lse:
                return out, lse
            empty_lse = torch.empty((0,), device=q.device, dtype=torch.float32)
            ctx.mark_non_differentiable(empty_lse)
            return out, empty_lse

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None, grad_lse: Any | None) -> tuple[Any, ...]:
            q, k, v, pb, mf, gate, out, lse = ctx.saved_tensors
            ie, bhlh, btr, sc, caller_wl = ctx.cfg
            need_dq = bool(ctx.needs_input_grad[0])
            need_dk = bool(ctx.needs_input_grad[1])
            need_dv = bool(ctx.needs_input_grad[2])
            need_db = bool(pb is not None and ctx.needs_input_grad[3])
            need_dg = bool(gate is not None and ctx.needs_input_grad[5])
            if not (need_dq or need_dk or need_dv or need_db or need_dg):
                return (None,) * 11
            if caller_wl and grad_lse is not None:
                # Rare path: caller requested gradient w.r.t. LSE itself.
                inputs = [q, k, v, pb, mf, gate]
                with torch.enable_grad():
                    det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in inputs]
                    ref_out, ref_lse = ref_with_lse(
                        det[0], det[1], det[2], det[3], det[4], det[5], ie, bhlh, btr, sc, write_lse=True
                    )
                    req = [t for t in det if t is not None and t.requires_grad]
                    outs = []
                    gouts = []
                    if grad_out is not None and ref_out.requires_grad:
                        outs.append(ref_out)
                        gouts.append(grad_out)
                    if grad_lse is not None and ref_lse.requires_grad:
                        outs.append(ref_lse)
                        gouts.append(grad_lse)
                    grads = torch.autograd.grad(outs, req, gouts, allow_unused=True) if (req and outs) else ()
                out_g: list[Any] = []
                gi = 0
                for t in det:
                    if t is not None and t.requires_grad and grads:
                        out_g.append(grads[gi])
                        gi += 1
                    else:
                        out_g.append(None)
                return (*out_g, None, None, None, None, None)

            if grad_out is None:
                return (None,) * 11
            d_out = grad_out.detach()
            if d_out.dtype != q.dtype:
                d_out = d_out.to(q.dtype)
            dq, dk, dv, db, dg = ext.triattn_bwd(
                q.detach(),
                k.detach(),
                v.detach(),
                out.detach(),
                lse.detach(),
                d_out,
                _opt_detach(pb),
                mf,
                _opt_detach(gate),
                ie,
                bhlh,
                btr,
                sc,
                need_dq,
                need_dk,
                need_dv,
                need_db,
                need_dg,
            )
            return (
                dq if need_dq else None,
                dk if need_dk else None,
                dv if need_dv else None,
                _nonempty_or_none(db) if need_db else None,
                None,
                _nonempty_or_none(dg) if need_dg else None,
                None,
                None,
                None,
                None,
                None,
            )

    return _TriAttnNativeFn


def make_single_apb_fn(ext: Any, ref_fn: Callable[..., tuple[Any, Any]]) -> type:
    """Build native F+B ``torch.autograd.Function`` for Single-Track AttentionPairBias."""
    import torch

    class _SingleApbNativeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: Any,
            k: Any,
            v: Any,
            pair_bias: Any | None,
            seq_mask: Any | None,
            gate: Any | None,
            bias_bhlh: bool,
            caller_write_lse: bool,
            scale: float,
        ) -> tuple[Any, Any]:
            sm_f = _to_f32_opt(torch, _opt_detach(seq_mask))
            out, lse = ext.single_apb_fwd(
                q.detach(),
                k.detach(),
                v.detach(),
                _opt_detach(pair_bias),
                sm_f,
                _opt_detach(gate),
                bool(bias_bhlh),
                True,  # always write LSE for native backward
                float(scale),
            )
            ctx.save_for_backward(q, k, v, pair_bias, sm_f, gate, out, lse)
            ctx.cfg = (bool(bias_bhlh), float(scale), bool(caller_write_lse))
            if caller_write_lse:
                return out, lse
            empty_lse = torch.empty((0,), device=q.device, dtype=torch.float32)
            ctx.mark_non_differentiable(empty_lse)
            return out, empty_lse

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None, grad_lse: Any | None) -> tuple[Any, ...]:
            q, k, v, pb, sm_f, gate, out, lse = ctx.saved_tensors
            bhlh, sc, caller_wl = ctx.cfg
            need_dq = bool(ctx.needs_input_grad[0])
            need_dk = bool(ctx.needs_input_grad[1])
            need_dv = bool(ctx.needs_input_grad[2])
            need_db = bool(pb is not None and ctx.needs_input_grad[3])
            need_dg = bool(gate is not None and ctx.needs_input_grad[5])
            if not (need_dq or need_dk or need_dv or need_db or need_dg):
                return (None,) * 9
            if caller_wl and grad_lse is not None:
                inputs = [q, k, v, pb, sm_f, gate]
                with torch.enable_grad():
                    det = [t.detach().requires_grad_(t.requires_grad) if t is not None else None for t in inputs]
                    ref_out, ref_lse = ref_fn(det[0], det[1], det[2], det[3], det[4], det[5], bhlh, True, sc)
                    req = [t for t in det if t is not None and t.requires_grad]
                    outs = []
                    gouts = []
                    if grad_out is not None and ref_out.requires_grad:
                        outs.append(ref_out)
                        gouts.append(grad_out)
                    if grad_lse is not None and ref_lse.requires_grad:
                        outs.append(ref_lse)
                        gouts.append(grad_lse)
                    grads = torch.autograd.grad(outs, req, gouts, allow_unused=True) if (req and outs) else ()
                out_g: list[Any] = []
                gi = 0
                for t in det:
                    if t is not None and t.requires_grad and grads:
                        out_g.append(grads[gi])
                        gi += 1
                    else:
                        out_g.append(None)
                return (*out_g, None, None, None)

            if grad_out is None:
                return (None,) * 9
            d_out = grad_out.detach()
            if d_out.dtype != q.dtype:
                d_out = d_out.to(q.dtype)
            dq, dk, dv, db, dg = ext.single_apb_bwd(
                q.detach(),
                k.detach(),
                v.detach(),
                out.detach(),
                lse.detach(),
                d_out,
                _opt_detach(pb),
                sm_f,
                _opt_detach(gate),
                bhlh,
                sc,
                need_dq,
                need_dk,
                need_dv,
                need_db,
                need_dg,
            )
            return (
                dq if need_dq else None,
                dk if need_dk else None,
                dv if need_dv else None,
                _nonempty_or_none(db) if need_db else None,
                None,
                _nonempty_or_none(dg) if need_dg else None,
                None,
                None,
                None,
            )

    return _SingleApbNativeFn


def make_pair_swiglu_fn(ext: Any) -> type:
    """Build native F+B ``torch.autograd.Function`` for fused LN + SwiGLU."""
    import torch

    class _PairSwigluNativeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            w_gate: Any,
            w_value: Any,
            w_down: Any,
            ln_gamma: Any | None,
            ln_beta: Any | None,
            b_down: Any | None,
            residual: Any | None,
            eps: float,
        ) -> Any:
            lg_f = _to_f32_opt(torch, _opt_detach(ln_gamma))
            lb_f = _to_f32_opt(torch, _opt_detach(ln_beta))
            bd_f = _to_f32_opt(torch, _opt_detach(b_down))
            out = ext.pair_swiglu(
                x.detach(),
                lg_f,
                lb_f,
                w_gate.detach(),
                w_value.detach(),
                w_down.detach(),
                bd_f,
                _opt_detach(residual),
                float(eps),
            )
            ctx.save_for_backward(x, w_gate, w_value, w_down, lg_f, lb_f, b_down, residual)
            ctx.eps = float(eps)
            ctx.orig_dtypes = (
                ln_gamma.dtype if ln_gamma is not None else None,
                ln_beta.dtype if ln_beta is not None else None,
                b_down.dtype if b_down is not None else None,
                residual.dtype if residual is not None else None,
            )
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None) -> tuple[Any, ...]:
            if grad_out is None:
                return (None,) * 9
            x, wg, wv, wd, lg_f, lb_f, bd, res = ctx.saved_tensors
            dt_lg, dt_lb, dt_bd, dt_res = ctx.orig_dtypes
            has_ln = lg_f is not None
            has_ln_bias = lb_f is not None
            need_dx = bool(ctx.needs_input_grad[0])
            need_dwg = bool(ctx.needs_input_grad[1])
            need_dwv = bool(ctx.needs_input_grad[2])
            need_dwd = bool(ctx.needs_input_grad[3])
            need_dlng = bool(has_ln and ctx.needs_input_grad[4])
            need_dlnb = bool(has_ln_bias and ctx.needs_input_grad[5])
            need_dbd = bool(bd is not None and ctx.needs_input_grad[6])
            need_res = bool(res is not None and ctx.needs_input_grad[7])
            if not (need_dx or need_dwg or need_dwv or need_dwd or need_dlng or need_dlnb):
                d_bd = None
                if need_dbd:
                    _, _, _, _, dbd_t, _, _ = ext.pair_swiglu_bwd(
                        x.detach(), wg.detach(), wv.detach(), wd.detach(),
                        lg_f, lb_f, grad_out.detach().to(x.dtype),
                        ctx.eps, has_ln, has_ln_bias,
                        False, False, False, False, True, False, False,
                    )
                    d_bd = _cast_opt(dbd_t, dt_bd)
                d_res = _opt_cast_detach(grad_out, dt_res) if (need_res and dt_res is not None) else None
                return (None, None, None, None, None, None, d_bd, d_res, None)

            d_out = grad_out.detach()
            if d_out.dtype != x.dtype:
                d_out = d_out.to(x.dtype)
            dx, dwg, dwv, dwd, dbd, dlng, dlnb = ext.pair_swiglu_bwd(
                x.detach(),
                wg.detach(),
                wv.detach(),
                wd.detach(),
                lg_f,
                lb_f,
                d_out,
                ctx.eps,
                has_ln,
                has_ln_bias,
                need_dx,
                need_dwg,
                need_dwv,
                need_dwd,
                need_dbd,
                need_dlng,
                need_dlnb,
            )
            # Bridge dx excludes external residual skip path; returning d_res
            # lets PyTorch autograd sum both contributions when residual is x.
            d_res = _opt_cast_detach(grad_out, dt_res) if (need_res and dt_res is not None) else None
            return (
                dx if need_dx else None,
                dwg if need_dwg else None,
                dwv if need_dwv else None,
                dwd if need_dwd else None,
                _cast_opt(dlng, dt_lg) if need_dlng else None,
                _cast_opt(dlnb, dt_lb) if need_dlnb else None,
                _cast_opt(dbd, dt_bd) if need_dbd else None,
                d_res,
                None,
            )

    return _PairSwigluNativeFn


def make_trimul_full_fn(ext: Any) -> type:
    """Build native F+B ``torch.autograd.Function`` for full TriMul."""
    import torch

    class _TriMulFullNativeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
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
            c_chunk: int,
            eps_in: float,
            eps_out: float,
        ) -> Any:
            mf = _to_f32_opt(torch, _opt_detach(mask))
            lig_f = _to_f32_opt(torch, _opt_detach(ln_in_g))
            lib_f = _to_f32_opt(torch, _opt_detach(ln_in_b))
            log_f = _to_f32_opt(torch, _opt_detach(ln_out_g))
            lob_f = _to_f32_opt(torch, _opt_detach(ln_out_b))
            out = ext.trimul_full(
                z.detach(),
                mf,
                lig_f,
                lib_f,
                w_a.detach(),
                w_ga.detach(),
                w_b.detach(),
                w_gb.detach(),
                log_f,
                lob_f,
                w_out.detach(),
                w_g.detach(),
                _opt_detach(residual),
                bool(is_incoming),
                int(c_chunk),
                float(eps_in),
                float(eps_out),
            )
            ctx.save_for_backward(
                z, mf, lig_f, lib_f, w_a, w_ga, w_b, w_gb, log_f, lob_f, w_out, w_g, residual
            )
            ctx.cfg = (bool(is_incoming), float(eps_in), float(eps_out), residual is z)
            ctx.ln_dtypes = (
                ln_in_g.dtype if ln_in_g is not None else None,
                ln_in_b.dtype if ln_in_b is not None else None,
                ln_out_g.dtype if ln_out_g is not None else None,
                ln_out_b.dtype if ln_out_b is not None else None,
                residual.dtype if residual is not None else None,
            )
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None) -> tuple[Any, ...]:
            if grad_out is None:
                return (None,) * 17
            z, mf, lig_f, lib_f, wa, wga, wb, wgb, log_f, lob_f, wo, wg, res = ctx.saved_tensors
            inc, eps_in, eps_out, res_is_z = ctx.cfg
            dt_lig, dt_lib, dt_log, dt_lob, dt_res = ctx.ln_dtypes
            need_dz = bool(ctx.needs_input_grad[0])
            need_dw = any(bool(ctx.needs_input_grad[i]) for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11))
            need_res = bool(res is not None and ctx.needs_input_grad[12])
            if not (need_dz or need_dw):
                d_res = _opt_cast_detach(grad_out, dt_res) if (need_res and dt_res is not None) else None
                return (None,) * 12 + (d_res, None, None, None, None)

            # When residual IS the exact same tensor z, fold skip grad into dz
            # and return None for residual slot so autograd does not double-count.
            fold_res = bool(res_is_z and need_dz)
            d_out = grad_out.detach()
            if d_out.dtype != z.dtype:
                d_out = d_out.to(z.dtype)
            grads = ext.trimul_bwd(
                z.detach(),
                lig_f,
                lib_f,
                wa.detach(),
                wga.detach(),
                wb.detach(),
                wgb.detach(),
                log_f,
                lob_f,
                wo.detach(),
                wg.detach(),
                mf,
                d_out,
                inc,
                fold_res,
                eps_in,
                eps_out,
                need_dz,
                need_dw,
            )
            # [dz, d_ln_in_g, d_ln_in_b, d_w_a, d_w_ga, d_w_b, d_w_gb, d_ln_out_g, d_ln_out_b, d_w_out, d_w_g]
            d_res = None if fold_res else (
                _opt_cast_detach(grad_out, dt_res) if (need_res and dt_res is not None) else None
            )
            return (
                _nonempty_or_none(grads[0]) if need_dz else None,
                None,
                _cast_opt(grads[1], dt_lig) if (lig_f is not None and ctx.needs_input_grad[2]) else None,
                _cast_opt(grads[2], dt_lib) if (lib_f is not None and ctx.needs_input_grad[3]) else None,
                _nonempty_or_none(grads[3]) if ctx.needs_input_grad[4] else None,
                _nonempty_or_none(grads[4]) if ctx.needs_input_grad[5] else None,
                _nonempty_or_none(grads[5]) if ctx.needs_input_grad[6] else None,
                _nonempty_or_none(grads[6]) if ctx.needs_input_grad[7] else None,
                _cast_opt(grads[7], dt_log) if (log_f is not None and ctx.needs_input_grad[8]) else None,
                _cast_opt(grads[8], dt_lob) if (lob_f is not None and ctx.needs_input_grad[9]) else None,
                _nonempty_or_none(grads[9]) if ctx.needs_input_grad[10] else None,
                _nonempty_or_none(grads[10]) if ctx.needs_input_grad[11] else None,
                d_res,
                None,
                None,
                None,
                None,
            )

    return _TriMulFullNativeFn


def make_ipa_v2_fn(ext: Any) -> type:
    """Build native strict-FP32 F+B ``torch.autograd.Function`` for Flash-IPA v2."""
    import torch

    class _IpaV2NativeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q_s: Any,
            k_s: Any,
            v_s: Any,
            q_pts: Any | None,
            k_pts: Any | None,
            v_pts: Any | None,
            rot: Any | None,
            trans: Any | None,
            head_w: Any | None,
            pair_bias: Any | None,
            z: Any | None,
            mask: Any | None,
            flags: int,
            s_sc: float,
            s_pt: float,
            s_pr: float,
            eps: float,
        ) -> tuple[Any, Any, Any, Any]:
            mf = _to_f32_opt(torch, _opt_detach(mask))
            out_s, out_pl, out_pn, out_z, lse = ext.ipa_fwd_v2(
                q_s.detach(),
                k_s.detach(),
                v_s.detach(),
                _opt_detach(q_pts),
                _opt_detach(k_pts),
                _opt_detach(v_pts),
                _opt_detach(rot),
                _opt_detach(trans),
                _opt_detach(head_w),
                _opt_detach(pair_bias),
                _opt_detach(z),
                mf,
                int(flags),
                float(s_sc),
                float(s_pt),
                float(s_pr),
                float(eps),
                True,
            )
            has_vp = v_pts is not None and int(v_pts.shape[-2]) > 0
            has_z = z is not None and int(z.shape[-1]) > 0
            if not has_vp:
                ctx.mark_non_differentiable(out_pl, out_pn)
            if not has_z:
                ctx.mark_non_differentiable(out_z)
            ctx.save_for_backward(
                q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w,
                pair_bias, z, mf, out_s, out_pl, out_pn, lse,
            )
            ctx.cfg = (int(flags), float(s_sc), float(s_pt), float(s_pr), float(eps), has_vp, has_z)
            return out_s, out_pl, out_pn, out_z

        @staticmethod
        def backward(
            ctx: Any,
            g_os: Any | None,
            g_opl: Any | None,
            g_opn: Any | None,
            g_oz: Any | None,
        ) -> tuple[Any, ...]:
            (
                q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w,
                pair_bias, z, mf, out_s, out_pl, out_pn, lse,
            ) = ctx.saved_tensors
            flags, s_sc, s_pt, s_pr, eps, has_vp, has_z = ctx.cfg
            need_mask = 0
            for i in range(11):
                if ctx.needs_input_grad[i]:
                    need_mask |= 1 << i
            if need_mask == 0:
                return (None,) * 17
            s_dt = q_s.dtype
            d_os = _opt_cast_detach(g_os, s_dt)
            d_opl = _opt_cast_detach(g_opl, torch.float32) if has_vp else None
            d_opn = _opt_cast_detach(g_opn, torch.float32) if has_vp else None
            d_oz = _opt_cast_detach(g_oz, s_dt) if has_z else None
            grads = ext.ipa_bwd_v2(
                q_s.detach(),
                k_s.detach(),
                v_s.detach(),
                _opt_detach(q_pts),
                _opt_detach(k_pts),
                _opt_detach(v_pts),
                _opt_detach(rot),
                _opt_detach(trans),
                _opt_detach(head_w),
                _opt_detach(pair_bias),
                _opt_detach(z),
                mf,
                out_s.detach(),
                out_pl.detach() if has_vp else None,
                out_pn.detach() if has_vp else None,
                lse.detach(),
                d_os,
                d_opl,
                d_opn,
                d_oz,
                flags,
                s_sc,
                s_pt,
                s_pr,
                eps,
                need_mask,
            )
            out_g = [
                _nonempty_or_none(grads[i]) if (need_mask & (1 << i)) else None
                for i in range(11)
            ]
            return (*out_g, None, None, None, None, None, None)

    return _IpaV2NativeFn


def make_edge_attn_fn(ext: Any) -> type:
    """Build native deterministic F+B ``torch.autograd.Function`` for edge attention."""
    import torch

    class _EdgeAttnNativeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: Any,
            k: Any,
            v: Any,
            nbr_idx: Any,
            edge_bias: Any | None,
            nbr_mask: Any | None,
            scale: float,
            flags: int,
        ) -> Any:
            nm_f = _to_f32_opt(torch, _opt_detach(nbr_mask))
            out, lse = ext.edge_attn_fwd(
                q.detach(),
                k.detach(),
                v.detach(),
                nbr_idx.detach(),
                _opt_detach(edge_bias),
                nm_f,
                float(scale),
                int(flags),
            )
            ctx.save_for_backward(q, k, v, nbr_idx, edge_bias, nm_f, out, lse)
            ctx.cfg = (float(scale), int(flags))
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None) -> tuple[Any, ...]:
            if grad_out is None:
                return (None,) * 8
            q, k, v, nbr_idx, edge_bias, nm_f, out, lse = ctx.saved_tensors
            scale, flags = ctx.cfg
            need_dq = bool(ctx.needs_input_grad[0])
            need_dk = bool(ctx.needs_input_grad[1])
            need_dv = bool(ctx.needs_input_grad[2])
            need_db = bool(edge_bias is not None and ctx.needs_input_grad[4])
            if not (need_dq or need_dk or need_dv or need_db):
                return (None,) * 8
            d_out = grad_out.detach()
            if d_out.dtype != q.dtype:
                d_out = d_out.to(q.dtype)
            dq, dk, dv, db = ext.edge_attn_bwd(
                q.detach(),
                k.detach(),
                v.detach(),
                nbr_idx.detach(),
                _opt_detach(edge_bias),
                nm_f,
                out.detach(),
                lse.detach(),
                d_out,
                scale,
                flags,
                need_db,
            )
            return (
                dq if need_dq else None,
                dk if need_dk else None,
                dv if need_dv else None,
                None,
                _nonempty_or_none(db) if need_db else None,
                None,
                None,
                None,
            )

    return _EdgeAttnNativeFn


def make_edge_reduce_fn(ext: Any) -> type:
    """Build native deterministic F+B ``torch.autograd.Function`` for edge message reduce."""
    import torch

    class _EdgeReduceNativeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            src: Any,
            nbr_idx: Any,
            edge_feat: Any | None,
            gate: Any | None,
            nbr_mask: Any | None,
            reduce_op: int,
            flags: int,
        ) -> Any:
            nm_f = _to_f32_opt(torch, _opt_detach(nbr_mask))
            out, argmax_idx = ext.edge_reduce_fwd(
                src.detach(),
                nbr_idx.detach(),
                _opt_detach(edge_feat),
                _opt_detach(gate),
                nm_f,
                int(reduce_op),
                int(flags),
            )
            am_saved = argmax_idx if (int(reduce_op) == 2 and int(argmax_idx.numel()) > 0) else None
            ctx.save_for_backward(src, nbr_idx, edge_feat, gate, nm_f, am_saved)
            ctx.cfg = (int(reduce_op), int(flags))
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None) -> tuple[Any, ...]:
            if grad_out is None:
                return (None,) * 7
            src, nbr_idx, edge_feat, gate, nm_f, am_saved = ctx.saved_tensors
            reduce_op, flags = ctx.cfg
            need_ds = bool(ctx.needs_input_grad[0])
            need_de = bool(edge_feat is not None and ctx.needs_input_grad[2])
            need_dg = bool(gate is not None and ctx.needs_input_grad[3])
            if not (need_ds or need_de or need_dg):
                return (None,) * 7
            d_out = grad_out.detach()
            if d_out.dtype != src.dtype:
                d_out = d_out.to(src.dtype)
            dsrc, dedge, dgate = ext.edge_reduce_bwd(
                src.detach(),
                nbr_idx.detach(),
                _opt_detach(edge_feat),
                _opt_detach(gate),
                nm_f,
                _opt_detach(am_saved),
                d_out,
                reduce_op,
                flags,
                need_de,
                need_dg,
            )
            return (
                dsrc if need_ds else None,
                None,
                _nonempty_or_none(dedge) if need_de else None,
                _nonempty_or_none(dgate) if need_dg else None,
                None,
                None,
                None,
            )

    return _EdgeReduceNativeFn


__all__ = [
    "make_edge_attn_fn",
    "make_edge_reduce_fn",
    "make_ipa_v2_fn",
    "make_pair_swiglu_fn",
    "make_single_apb_fn",
    "make_triattn_fn",
    "make_trimul_full_fn",
]
