# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 3B tests: AdaLN, ConditionedTransitionBlock, AtomWindowAttn/SWA,
single-encoder DiffusionTransformer, strict IEEE-FP32 Horn Jacobi alignment,
ThreeFry4x32-10 EDM step, and Wide-N Metal 4 GEMM (`afm_gemm_m4_wide_*`).

CPU tests (`-k cpu`) NEVER initialize Metal/MPS or touch the GPU.
GPU tests (`@pytest.mark.gpu`) are executed live on Apple M5 Max.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _metal_core_dir() -> Path:
    return _repo_root() / "csrc" / "metal_core"


def _has_live_mps() -> bool:
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# ctypes mirror of csrc/metal_core/afm_metal_diffusion_v1.h
# ---------------------------------------------------------------------------
AFM_METAL_VERSION = 1
AFM_METAL_DTYPE_FP32 = 0
AFM_METAL_DTYPE_FP16 = 1
AFM_METAL_DTYPE_BF16 = 2

AFM_METAL_OK = 0
AFM_METAL_ERR_INVALID_ARG = 1
AFM_METAL_ERR_UNSUPPORTED = 2

AFM_METAL_ADALN_FLAG_PREPROJECTED = 1 << 0
AFM_METAL_ADALN_FLAG_HAS_S_LN = 1 << 1
AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS = 1 << 2
AFM_METAL_ADALN_FLAG_HAS_B_S = 1 << 3
AFM_METAL_ADALN_FLAG_HAS_B_B = 1 << 4
AFM_METAL_ADALN_FLAG_SCALE_SIGMOID = 1 << 5

AFM_METAL_CTRANS_FLAG_ADD_RESIDUAL = 1 << 0
AFM_METAL_CTRANS_FLAG_HAS_S_LN = 1 << 1
AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS = 1 << 2

AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW = 1 << 0
AFM_METAL_AWATTN_FLAG_HAS_BIAS = 1 << 1
AFM_METAL_AWATTN_FLAG_BIAS_BHQK = 1 << 2
AFM_METAL_AWATTN_FLAG_HAS_MASK = 1 << 3
AFM_METAL_AWATTN_FLAG_HAS_GATE = 1 << 4
AFM_METAL_AWATTN_FLAG_WRITE_LSE = 1 << 5

AFM_METAL_DTRANS_FLAG_HAS_Z = 1 << 0
AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS = 1 << 1
AFM_METAL_DTRANS_FLAG_BIAS_BHLL = 1 << 2
AFM_METAL_DTRANS_FLAG_HAS_SEQ_MASK = 1 << 3


class AfmMetalSpanV1(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class AfmMetalAdaLnDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("M", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("eps_x", ctypes.c_float),
        ("eps_s", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("x", AfmMetalSpanV1),
        ("s_cond", AfmMetalSpanV1),
        ("s_ln_g", AfmMetalSpanV1),
        ("s_ln_b", AfmMetalSpanV1),
        ("w_s", AfmMetalSpanV1),
        ("b_s", AfmMetalSpanV1),
        ("w_b", AfmMetalSpanV1),
        ("b_b", AfmMetalSpanV1),
        ("scale", AfmMetalSpanV1),
        ("shift", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalCondTransDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("M", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("eps_a", ctypes.c_float),
        ("eps_s", ctypes.c_float),
        ("a", AfmMetalSpanV1),
        ("s_cond", AfmMetalSpanV1),
        ("s_ln_g", AfmMetalSpanV1),
        ("s_ln_b", AfmMetalSpanV1),
        ("w_s", AfmMetalSpanV1),
        ("b_s", AfmMetalSpanV1),
        ("w_b", AfmMetalSpanV1),
        ("b_b", AfmMetalSpanV1),
        ("w_gate", AfmMetalSpanV1),
        ("w_val", AfmMetalSpanV1),
        ("w_down", AfmMetalSpanV1),
        ("b_down", AfmMetalSpanV1),
        ("w_out_gate", AfmMetalSpanV1),
        ("b_out_gate", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalAtomWindowAttnDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_win", ctypes.c_uint32),
        ("W_q", ctypes.c_uint32),
        ("W_k", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("window_radius", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("q", AfmMetalSpanV1),
        ("k", AfmMetalSpanV1),
        ("v", AfmMetalSpanV1),
        ("pair_bias", AfmMetalSpanV1),
        ("mask", AfmMetalSpanV1),
        ("gate", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
    ]


class AfmMetalDiffTransformerBlockV1(ctypes.Structure):
    _fields_ = [
        ("attn_s_ln_g", AfmMetalSpanV1),
        ("attn_s_ln_b", AfmMetalSpanV1),
        ("attn_w_s", AfmMetalSpanV1),
        ("attn_b_s", AfmMetalSpanV1),
        ("attn_w_b", AfmMetalSpanV1),
        ("attn_b_b", AfmMetalSpanV1),
        ("z_ln_g", AfmMetalSpanV1),
        ("z_ln_b", AfmMetalSpanV1),
        ("w_pb", AfmMetalSpanV1),
        ("w_q", AfmMetalSpanV1),
        ("b_q", AfmMetalSpanV1),
        ("w_k", AfmMetalSpanV1),
        ("w_v", AfmMetalSpanV1),
        ("w_g", AfmMetalSpanV1),
        ("w_o", AfmMetalSpanV1),
        ("b_o", AfmMetalSpanV1),
        ("w_ag", AfmMetalSpanV1),
        ("b_ag", AfmMetalSpanV1),
        ("ffn_s_ln_g", AfmMetalSpanV1),
        ("ffn_s_ln_b", AfmMetalSpanV1),
        ("ffn_w_s", AfmMetalSpanV1),
        ("ffn_b_s", AfmMetalSpanV1),
        ("ffn_w_b", AfmMetalSpanV1),
        ("ffn_b_b", AfmMetalSpanV1),
        ("ffn_w_gate", AfmMetalSpanV1),
        ("ffn_w_val", AfmMetalSpanV1),
        ("ffn_w_down", AfmMetalSpanV1),
        ("ffn_b_down", AfmMetalSpanV1),
        ("ffn_w_tg", AfmMetalSpanV1),
        ("ffn_b_tg", AfmMetalSpanV1),
    ]


class AfmMetalDiffTransformerDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C_a", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("H_ff", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("eps_a", ctypes.c_float),
        ("eps_s", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("reserved1", ctypes.c_uint32),
        ("blocks", ctypes.POINTER(AfmMetalDiffTransformerBlockV1)),
        ("a_inout", AfmMetalSpanV1),
        ("s_cond", AfmMetalSpanV1),
        ("z_or_bias", AfmMetalSpanV1),
        ("seq_mask", AfmMetalSpanV1),
        ("workspace", AfmMetalSpanV1),
    ]


class AfmMetalHornAlignDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
        ("x_src", AfmMetalSpanV1),
        ("x_dst", AfmMetalSpanV1),
        ("weights", AfmMetalSpanV1),
        ("x_aligned", AfmMetalSpanV1),
        ("rot_out", AfmMetalSpanV1),
        ("trans_out", AfmMetalSpanV1),
    ]


class AfmMetalEdmStepDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_elems", ctypes.c_uint32),
        ("step_idx", ctypes.c_uint32),
        ("seed_k0", ctypes.c_uint32),
        ("seed_k1", ctypes.c_uint32),
        ("rng_stream", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("t", ctypes.c_float),
        ("t_next", ctypes.c_float),
        ("gamma0", ctypes.c_float),
        ("gamma_min", ctypes.c_float),
        ("noise_scale", ctypes.c_float),
        ("step_scale", ctypes.c_float),
        ("sigma_data", ctypes.c_float),
        ("reserved1", ctypes.c_uint32),
        ("x", AfmMetalSpanV1),
        ("x_denoised", AfmMetalSpanV1),
        ("x_euler", AfmMetalSpanV1),
        ("x_denoised_next", AfmMetalSpanV1),
        ("noise", AfmMetalSpanV1),
        ("sigma_sched", AfmMetalSpanV1),
        ("step_idx_buf", AfmMetalSpanV1),
        ("x_hat_out", AfmMetalSpanV1),
        ("x_out", AfmMetalSpanV1),
        ("t_hat_out", AfmMetalSpanV1),
    ]


# ---------------------------------------------------------------------------
# Exact CPU reference implementations mirroring the Metal kernels
# ---------------------------------------------------------------------------
def _align256(n: int) -> int:
    return (n + 255) & ~255


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    pos = xf >= 0.0
    out = np.empty_like(xf, dtype=np.float32)
    out[pos] = 1.0 / (1.0 + np.exp(-xf[pos]))
    ex = np.exp(xf[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _ln_f32(
    x: np.ndarray,
    gamma: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    eps: float = 1e-5,
) -> np.ndarray:
    xf = x.astype(np.float32)
    mean = xf.mean(axis=-1, keepdims=True)
    var = ((xf - mean) ** 2).mean(axis=-1, keepdims=True)
    out = (xf - mean) / np.sqrt(var + np.float32(eps))
    if gamma is not None:
        out = out * gamma.astype(np.float32)
    if beta is not None:
        out = out + beta.astype(np.float32)
    return out


def _horn_jacobi_f32(
    x_src: np.ndarray,
    x_dst: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Line-for-line FP32 mirror of afm_horn_align_sg_f32 (16 cyclic Jacobi sweeps)."""
    w = np.ones(x_src.shape[0], dtype=np.float32) if weights is None else np.maximum(weights.astype(np.float32), np.float32(0.0))
    valid = w > np.float32(0.0)
    w_sum = np.float32(w[valid].sum(dtype=np.float32))
    if not (w_sum > np.float32(1e-12) and math.isfinite(float(w_sum))):
        return x_src.astype(np.float32).copy(), np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    wv = w[valid, None]
    sv = x_src[valid].astype(np.float32)
    dv = x_dst[valid].astype(np.float32)
    mu_s = (wv * sv).sum(axis=0, dtype=np.float32) / w_sum
    mu_d = (wv * dv).sum(axis=0, dtype=np.float32) / w_sum
    ps = wv * (sv - mu_s)
    qd = dv - mu_d
    S = (ps.T @ qd).astype(np.float32)
    sc = np.float32(np.max(np.abs(S)))
    if not (sc > np.float32(0.0) and math.isfinite(float(sc))):
        R = np.eye(3, dtype=np.float32)
    else:
        Sn = S / sc
        Sxx, Sxy, Sxz = float(Sn[0, 0]), float(Sn[0, 1]), float(Sn[0, 2])
        Syx, Syy, Syz = float(Sn[1, 0]), float(Sn[1, 1]), float(Sn[1, 2])
        Szx, Szy, Szz = float(Sn[2, 0]), float(Sn[2, 1]), float(Sn[2, 2])
        m = np.array([
            [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
            [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
            [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
            [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz],
        ], dtype=np.float32)
        v = np.eye(4, dtype=np.float32)
        for _ in range(16):
            for p in range(3):
                for q in range(p + 1, 4):
                    apq = np.float32(m[p, q])
                    if abs(float(apq)) <= 1e-30:
                        continue
                    theta = np.float32((m[q, q] - m[p, p]) / (np.float32(2.0) * apq))
                    if abs(float(theta)) > 1e18:
                        t = np.float32(np.float32(0.5) / theta)
                    else:
                        sgn = np.float32(1.0) if theta >= 0.0 else np.float32(-1.0)
                        t = np.float32(sgn / (abs(theta) + np.sqrt(theta * theta + np.float32(1.0))))
                    c = np.float32(np.float32(1.0) / np.sqrt(t * t + np.float32(1.0)))
                    s = np.float32(t * c)
                    for k in range(4):
                        akp, akq = m[k, p], m[k, q]
                        m[k, p] = np.float32(c * akp - s * akq)
                        m[k, q] = np.float32(s * akp + c * akq)
                    for k in range(4):
                        apk, aqk = m[p, k], m[q, k]
                        m[p, k] = np.float32(c * apk - s * aqk)
                        m[q, k] = np.float32(s * apk + c * aqk)
                    m[p, q] = np.float32(0.0)
                    m[q, p] = np.float32(0.0)
                    for k in range(4):
                        vkp, vkq = v[k, p], v[k, q]
                        v[k, p] = np.float32(c * vkp - s * vkq)
                        v[k, q] = np.float32(s * vkp + c * vkq)
        best = int(np.argmax(np.diag(m)))
        quat = v[:, best].astype(np.float32)
        nq = np.sqrt(np.float32(np.dot(quat, quat)))
        q0, qx, qy, qz = (quat / nq).astype(np.float32)
        R = np.array([
            [q0*q0 + qx*qx - qy*qy - qz*qz, 2*(qx*qy - q0*qz), 2*(qx*qz + q0*qy)],
            [2*(qy*qx + q0*qz), q0*q0 - qx*qx + qy*qy - qz*qz, 2*(qy*qz - q0*qx)],
            [2*(qz*qx - q0*qy), 2*(qz*qy + q0*qx), q0*q0 - qx*qx - qy*qy + qz*qz],
        ], dtype=np.float32)
    trans = (mu_d - R @ mu_s).astype(np.float32)
    aligned = ((x_src.astype(np.float32) - mu_s) @ R.T + mu_d).astype(np.float32)
    return aligned, R, trans


def _kabsch_f64(
    x_src: np.ndarray,
    x_dst: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FP64 SVD Kabsch reference (column-vector R, det(R) == +1)."""
    w = np.ones(x_src.shape[0], dtype=np.float64) if weights is None else np.maximum(weights.astype(np.float64), 0.0)
    valid = w > 0.0
    w_sum = w[valid].sum()
    if w_sum <= 1e-12:
        return x_src.astype(np.float64).copy(), np.eye(3), np.zeros(3)
    mu_s = (w[valid, None] * x_src[valid].astype(np.float64)).sum(axis=0) / w_sum
    mu_d = (w[valid, None] * x_dst[valid].astype(np.float64)).sum(axis=0) / w_sum
    S = (w[valid, None] * (x_src[valid].astype(np.float64) - mu_s)).T @ (x_dst[valid].astype(np.float64) - mu_d)
    u, _s, vt = np.linalg.svd(S, full_matrices=True)
    r_raw = vt.T @ u.T
    d = np.array([1.0, 1.0, -1.0 if np.linalg.det(r_raw) < 0.0 else 1.0])
    R = (vt.T * d[None, :]) @ u.T
    trans = mu_d - R @ mu_s
    aligned = (x_src.astype(np.float64) - mu_s) @ R.T + mu_d
    return aligned, R, trans


def _threefry4x32_10(key: tuple[int, int, int, int], ctr: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    mask = 0xFFFFFFFF

    def rotl(x: int, n: int) -> int:
        return ((x << n) | (x >> (32 - n))) & mask

    def mix(a: int, b: int, r: int) -> tuple[int, int]:
        a = (a + b) & mask
        b = (rotl(b, r) ^ a) & mask
        return a, b

    ks = [key[0] & mask, key[1] & mask, key[2] & mask, key[3] & mask]
    ks.append((ks[0] ^ ks[1] ^ ks[2] ^ ks[3] ^ 0x1BD11BDA) & mask)
    x0 = (ctr[0] + ks[0]) & mask
    x1 = (ctr[1] + ks[1]) & mask
    x2 = (ctr[2] + ks[2]) & mask
    x3 = (ctr[3] + ks[3]) & mask

    x0, x1 = mix(x0, x1, 10); x2, x3 = mix(x2, x3, 26)
    x0, x3 = mix(x0, x3, 11); x2, x1 = mix(x2, x1, 21)
    x0, x1 = mix(x0, x1, 13); x2, x3 = mix(x2, x3, 27)
    x0, x3 = mix(x0, x3, 23); x2, x1 = mix(x2, x1, 5)
    x0 = (x0 + ks[1]) & mask; x1 = (x1 + ks[2]) & mask; x2 = (x2 + ks[3]) & mask; x3 = (x3 + ks[4] + 1) & mask

    x0, x1 = mix(x0, x1, 6);  x2, x3 = mix(x2, x3, 20)
    x0, x3 = mix(x0, x3, 17); x2, x1 = mix(x2, x1, 11)
    x0, x1 = mix(x0, x1, 25); x2, x3 = mix(x2, x3, 10)
    x0, x3 = mix(x0, x3, 18); x2, x1 = mix(x2, x1, 20)
    x0 = (x0 + ks[2]) & mask; x1 = (x1 + ks[3]) & mask; x2 = (x2 + ks[4]) & mask; x3 = (x3 + ks[0] + 2) & mask

    x0, x1 = mix(x0, x1, 10); x2, x3 = mix(x2, x3, 26)
    x0, x3 = mix(x0, x3, 11); x2, x1 = mix(x2, x1, 21)
    x0 = (x0 + ks[3]) & mask; x1 = (x1 + ks[4]) & mask; x2 = (x2 + ks[0]) & mask; x3 = (x3 + ks[1] + 3) & mask
    return x0, x1, x2, x3


def _box_muller_pair(r0: int, r1: int) -> tuple[float, float]:
    inv24 = 1.0 / 16777216.0
    u1 = ((r0 >> 8) + 0.5) * inv24
    u2 = ((r1 >> 8) + 0.5) * inv24
    rad = math.sqrt(-2.0 * math.log(u1))
    ang = 2.0 * math.pi * u2
    return rad * math.cos(ang), rad * math.sin(ang)


def _atom_window_attn_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    pair_bias: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    gate: np.ndarray | None = None,
    bias_bhqk: bool = False,
    sliding_window: bool = False,
    window_radius: int = 0,
    scale: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    D = q.shape[-1]
    eff_scale = scale if scale != 0.0 else (1.0 / math.sqrt(D))
    if sliding_window:
        B, L, H, _ = q.shape
        out = np.zeros_like(q, dtype=np.float32)
        lse = np.full((B, L, H), -np.inf, dtype=np.float32)
        for b in range(B):
            for h in range(H):
                for i in range(L):
                    lo = max(0, i - window_radius)
                    hi = min(L, i + window_radius + 1)
                    js = [j for j in range(lo, hi) if (mask is None or mask[b, j] > 0.0)]
                    if not js:
                        continue
                    logits = np.array([
                        float(np.dot(q[b, i, h].astype(np.float32), k[b, j, h].astype(np.float32))) * eff_scale
                        + (
                            float(pair_bias[b, h, i, j] if bias_bhqk else pair_bias[b, i, j, h])
                            if pair_bias is not None
                            else 0.0
                        )
                        for j in js
                    ], dtype=np.float32)
                    m = float(np.max(logits))
                    ex = np.exp(logits - m)
                    s = float(np.sum(ex))
                    w = ex / s
                    acc = sum(w[idx] * v[b, j, h].astype(np.float32) for idx, j in enumerate(js))
                    if gate is not None:
                        acc = acc * _sigmoid_f32(gate[b, i, h])
                    out[b, i, h] = acc
                    lse[b, i, h] = m + math.log(s)
        return out, lse

    B, N_win, W_q, H, _ = q.shape
    W_k = k.shape[2]
    out = np.zeros_like(q, dtype=np.float32)
    lse = np.full((B, N_win, W_q, H), -np.inf, dtype=np.float32)
    for b in range(B):
        for nw in range(N_win):
            for h in range(H):
                for i in range(W_q):
                    js = [j for j in range(W_k) if (mask is None or mask[b, nw, j] > 0.0)]
                    if not js:
                        continue
                    logits = np.array([
                        float(np.dot(q[b, nw, i, h].astype(np.float32), k[b, nw, j, h].astype(np.float32))) * eff_scale
                        + (
                            float(pair_bias[b, nw, h, i, j] if bias_bhqk else pair_bias[b, nw, i, j, h])
                            if pair_bias is not None
                            else 0.0
                        )
                        for j in js
                    ], dtype=np.float32)
                    m = float(np.max(logits))
                    ex = np.exp(logits - m)
                    s = float(np.sum(ex))
                    w = ex / s
                    acc = sum(w[idx] * v[b, nw, j, h].astype(np.float32) for idx, j in enumerate(js))
                    if gate is not None:
                        acc = acc * _sigmoid_f32(gate[b, nw, i, h])
                    out[b, nw, i, h] = acc
                    lse[b, nw, i, h] = m + math.log(s)
    return out, lse


# ---------------------------------------------------------------------------
# CPU-only tests (ZERO GPU / Metal initialization)
# ---------------------------------------------------------------------------
def test_cpu_c99_and_cpp_header_compile() -> None:
    core = _metal_core_dir()
    hdr = core / "afm_metal_diffusion_v1.h"
    assert hdr.is_file()
    res_c = subprocess.run(
        ["clang", "-x", "c", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", f"-I{core}", str(hdr)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_c.returncode == 0, f"C99 header compile failed:\n{res_c.stderr}"

    res_cpp = subprocess.run(
        ["clang++", "-x", "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", f"-I{core}", str(hdr)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_cpp.returncode == 0, f"C++17 header compile failed:\n{res_cpp.stderr}"


def test_cpu_abi_sizes_and_offsets() -> None:
    assert ctypes.sizeof(AfmMetalSpanV1) == 24
    assert ctypes.sizeof(AfmMetalAdaLnDescV1) == 328
    assert AfmMetalAdaLnDescV1.x.offset == 40
    assert AfmMetalAdaLnDescV1.scale.offset == 232
    assert AfmMetalAdaLnDescV1.out.offset == 280
    assert AfmMetalAdaLnDescV1.scratch.offset == 304

    assert ctypes.sizeof(AfmMetalCondTransDescV1) == 424
    assert AfmMetalCondTransDescV1.a.offset == 40
    assert AfmMetalCondTransDescV1.w_gate.offset == 232
    assert AfmMetalCondTransDescV1.out.offset == 376
    assert AfmMetalCondTransDescV1.scratch.offset == 400

    assert ctypes.sizeof(AfmMetalAtomWindowAttnDescV1) == 248
    assert AfmMetalAtomWindowAttnDescV1.q.offset == 56
    assert AfmMetalAtomWindowAttnDescV1.out.offset == 200
    assert AfmMetalAtomWindowAttnDescV1.lse.offset == 224

    assert ctypes.sizeof(AfmMetalDiffTransformerBlockV1) == 720
    assert AfmMetalDiffTransformerBlockV1.z_ln_g.offset == 144
    assert AfmMetalDiffTransformerBlockV1.w_q.offset == 216
    assert AfmMetalDiffTransformerBlockV1.ffn_s_ln_g.offset == 432
    assert AfmMetalDiffTransformerBlockV1.ffn_b_tg.offset == 696

    assert ctypes.sizeof(AfmMetalDiffTransformerDescV1) == 200
    assert AfmMetalDiffTransformerDescV1.blocks.offset == 72
    assert AfmMetalDiffTransformerDescV1.a_inout.offset == 80
    assert AfmMetalDiffTransformerDescV1.workspace.offset == 176

    assert ctypes.sizeof(AfmMetalHornAlignDescV1) == 176
    assert AfmMetalHornAlignDescV1.x_src.offset == 32
    assert AfmMetalHornAlignDescV1.x_aligned.offset == 104
    assert AfmMetalHornAlignDescV1.trans_out.offset == 152

    assert ctypes.sizeof(AfmMetalEdmStepDescV1) == 312
    assert AfmMetalEdmStepDescV1.x.offset == 72
    assert AfmMetalEdmStepDescV1.x_out.offset == 264
    assert AfmMetalEdmStepDescV1.t_hat_out.offset == 288


def test_cpu_objc_compile_link_and_abi_validation() -> None:
    core = _metal_core_dir()
    with tempfile.TemporaryDirectory(prefix="afm_w3_3b_") as td:
        dylib = Path(td) / "libafm_diff_test.dylib"
        diff_obj = Path(td) / "afm_metal_diffusion.o"
        core_obj = Path(td) / "afm_metal_core.o"
        caps_obj = Path(td) / "afm_metal_caps.o"

        common = ["-std=c++17", "-fobjc-arc", "-fPIC", "-O2", f"-I{core}"]
        # Compile afm_metal_diffusion.mm strictly with -Wall -Wextra -Werror.
        res = subprocess.run(
            ["clang++", *common, "-Wall", "-Wextra", "-Werror", "-c", str(core / "engine" / "afm_metal_diffusion.mm"), "-o", str(diff_obj)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"afm_metal_diffusion.mm compile failed:\n{res.stderr}"

        for src, obj in (
            (core / "afm_metal_core.mm", core_obj),
            (core / "afm_metal_caps.mm", caps_obj),
        ):
            r = subprocess.run(
                ["clang++", *common, "-c", str(src), "-o", str(obj)],
                capture_output=True, text=True, check=False,
            )
            assert r.returncode == 0, f"{src.name} compile failed:\n{r.stderr}"

        r_link = subprocess.run(
            [
                "clang++", "-dynamiclib", str(diff_obj), str(core_obj), str(caps_obj),
                "-framework", "Foundation", "-framework", "Metal", "-o", str(dylib),
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_link.returncode == 0, f"dylib link failed:\n{r_link.stderr}"

        nm = subprocess.run(["nm", "-gU", str(dylib)], capture_output=True, text=True, check=True)
        expected_syms = [
            "afm_metal_diffusion_last_error_v1",
            "afm_metal_adaln_scratch_bytes_v1",
            "afm_metal_adaln_v1",
            "afm_metal_cond_trans_scratch_bytes_v1",
            "afm_metal_cond_trans_v1",
            "afm_metal_atom_window_attn_scratch_bytes_v1",
            "afm_metal_atom_window_attn_v1",
            "afm_metal_diff_transformer_scratch_bytes_v1",
            "afm_metal_diff_transformer_v1",
            "afm_metal_horn_align_v1",
            "afm_metal_edm_step_v1",
        ]
        for sym in expected_syms:
            assert f"_{sym}" in nm.stdout, f"Missing exported symbol: {sym}"

        # Pure CPU ABI validation & scratch sizing (NO Metal device touched).
        lib = ctypes.CDLL(str(dylib))
        lib.afm_metal_adaln_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalAdaLnDescV1)]
        lib.afm_metal_adaln_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_cond_trans_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalCondTransDescV1)]
        lib.afm_metal_cond_trans_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_atom_window_attn_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalAtomWindowAttnDescV1)]
        lib.afm_metal_atom_window_attn_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_diff_transformer_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalDiffTransformerDescV1)]
        lib.afm_metal_diff_transformer_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_horn_align_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(AfmMetalHornAlignDescV1)]
        lib.afm_metal_horn_align_v1.restype = ctypes.c_int
        lib.afm_metal_edm_step_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(AfmMetalEdmStepDescV1)]
        lib.afm_metal_edm_step_v1.restype = ctypes.c_int

        adaln = AfmMetalAdaLnDescV1(
            struct_bytes=ctypes.sizeof(AfmMetalAdaLnDescV1),
            version=AFM_METAL_VERSION,
            dtype=AFM_METAL_DTYPE_BF16,
            flags=AFM_METAL_ADALN_FLAG_HAS_S_LN,
            M=128, C=256, C_s=128, eps_x=1e-5, eps_s=1e-5,
        )
        assert lib.afm_metal_adaln_scratch_bytes_v1(ctypes.byref(adaln)) == _align256(128 * 128 * 2) + 2 * _align256(128 * 256 * 2)
        adaln.flags = AFM_METAL_ADALN_FLAG_PREPROJECTED
        assert lib.afm_metal_adaln_scratch_bytes_v1(ctypes.byref(adaln)) == 0
        adaln.flags = 0x8000
        assert lib.afm_metal_adaln_scratch_bytes_v1(ctypes.byref(adaln)) == 0

        ct = AfmMetalCondTransDescV1(
            struct_bytes=ctypes.sizeof(AfmMetalCondTransDescV1),
            version=AFM_METAL_VERSION,
            dtype=AFM_METAL_DTYPE_BF16,
            flags=AFM_METAL_CTRANS_FLAG_ADD_RESIDUAL | AFM_METAL_CTRANS_FLAG_HAS_S_LN,
            M=64, C=256, C_s=128, H=1024, eps_a=1e-5, eps_s=1e-5,
        )
        mc = _align256(64 * 256 * 2)
        mcs = _align256(64 * 128 * 2)
        mh = _align256(64 * 1024 * 2)
        assert lib.afm_metal_cond_trans_scratch_bytes_v1(ctypes.byref(ct)) == max(3 * mc + mcs, mc + 2 * mh, 3 * mc + mh)

        dt = AfmMetalDiffTransformerDescV1(
            struct_bytes=ctypes.sizeof(AfmMetalDiffTransformerDescV1),
            version=AFM_METAL_VERSION,
            dtype=AFM_METAL_DTYPE_BF16,
            flags=AFM_METAL_DTRANS_FLAG_HAS_Z,
            B=2, L=64, C_a=256, C_s=128, C_z=64, H=8, D=32, H_ff=512, n_blocks=3,
            eps_a=1e-5, eps_s=1e-5, scale=0.0,
        )
        ws_z = lib.afm_metal_diff_transformer_scratch_bytes_v1(ctypes.byref(dt))
        dt.flags = AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS | AFM_METAL_DTRANS_FLAG_BIAS_BHLL
        ws_h = lib.afm_metal_diff_transformer_scratch_bytes_v1(ctypes.byref(dt))
        assert ws_z > ws_h > 0 and ws_z % 256 == 0 and ws_h % 256 == 0

        # Mutually exclusive flags rejected cleanly.
        dt.flags = AFM_METAL_DTRANS_FLAG_HAS_Z | AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS
        assert lib.afm_metal_diff_transformer_scratch_bytes_v1(ctypes.byref(dt)) == 0

        # NULL encoder / bad dtype rejected cleanly.
        horn = AfmMetalHornAlignDescV1(
            struct_bytes=ctypes.sizeof(AfmMetalHornAlignDescV1),
            version=AFM_METAL_VERSION,
            dtype=AFM_METAL_DTYPE_BF16,
            B=1, N=16,
        )
        assert lib.afm_metal_horn_align_v1(None, ctypes.byref(horn)) == AFM_METAL_ERR_INVALID_ARG
        assert lib.afm_metal_horn_align_v1(ctypes.c_void_p(1), ctypes.byref(horn)) == AFM_METAL_ERR_UNSUPPORTED

        edm = AfmMetalEdmStepDescV1(
            struct_bytes=ctypes.sizeof(AfmMetalEdmStepDescV1),
            version=AFM_METAL_VERSION,
            dtype=AFM_METAL_DTYPE_FP32,
            flags=(1 << 5),  # HEUN_CORRECT without DO_EULER_STEP
            n_elems=12, t=1.0, t_next=0.5,
        )
        assert lib.afm_metal_edm_step_v1(ctypes.c_void_p(1), ctypes.byref(edm)) == AFM_METAL_ERR_INVALID_ARG


def test_cpu_wide_gemm_and_metal_shader_hygiene() -> None:
    core = _metal_core_dir()
    gemm_m4 = (core / "kernels" / "afm_gemm_m4.metal").read_text(encoding="utf-8")
    diff_m4 = (core / "kernels" / "afm_diffusion_atom_m4.metal").read_text(encoding="utf-8")
    diff_sg = (core / "kernels" / "afm_diffusion_atom_sg.metal").read_text(encoding="utf-8")
    diff_mm = (core / "engine" / "afm_metal_diffusion.mm").read_text(encoding="utf-8")

    # Existing GEMM kernel signatures preserved verbatim.
    for sig in (
        "kernel void afm_gemm_m4_bf16(",
        "kernel void afm_gemm_m4_f16(",
        "kernel void afm_swiglu_up_m4_bf16(",
        "kernel void afm_swiglu_up_m4_f16(",
        "kernel void afm_pair_swiglu_fused_m4_bf16(",
        "kernel void afm_pair_swiglu_fused_c128_m4_f16(",
        "kernel void afm_gemm_m4_wide_bf16(",
        "kernel void afm_gemm_m4_wide_f16(",
    ):
        assert sig in gemm_m4, f"Missing kernel signature {sig}"

    def _strip_comments(text: str) -> str:
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r"//[^\n]*", "", text)
        return text

    gemm_m4_code = _strip_comments(gemm_m4)
    diff_m4_code = _strip_comments(diff_m4)
    diff_sg_code = _strip_comments(diff_sg)
    diff_mm_code = _strip_comments(diff_mm)

    # Verify wide-N GEMM uses 0 B TG mem (no threadgroup array in afm_gemm_m4_wide_impl).
    wide_start = gemm_m4_code.index("inline void afm_gemm_m4_wide_impl")
    wide_body = gemm_m4_code[wide_start:]
    assert "threadgroup " not in wide_body
    assert "afm_m4_swizzle_tile" in wide_body
    assert re.search(r"matmul2d_descriptor\(\s*32,\s*64,\s*32,", wide_body)

    # Zero `device const` in metal::tensor<...>, zero fast:: math, zero local includes.
    for name, src in (("afm_gemm_m4.metal", gemm_m4_code), ("afm_diffusion_atom_m4.metal", diff_m4_code)):
        assert re.search(r"tensor\s*<\s*device\s+const\b", src) is None, f"Forbidden device const tensor in {name}"
        assert '#include "' not in src, f"Local include in {name}"
    assert "fast::" not in diff_m4_code
    assert "fast::" not in diff_sg_code
    assert "metal_tensor" not in diff_sg_code
    assert "MetalPerformancePrimitives" not in diff_sg_code
    assert '#include "' not in diff_sg_code

    # ObjC++ hygiene: safe_math=true for SG library, own shared_mutex, no commit/endEncoding/wait.
    assert "std::shared_mutex" in diff_mm_code
    assert "afm_diffusion_atom_sg.metal" in diff_mm_code
    assert "afm_diffusion_atom_m4.metal" in diff_mm_code
    assert "safe_math=*/true" in diff_mm
    assert "endEncoding" not in diff_mm_code
    assert "waitUntilCompleted" not in diff_mm_code
    assert " commit]" not in diff_mm_code
    assert "afm_metal_single_apb_fwd_v1" in diff_mm_code


def test_cpu_horn_jacobi_reference_and_reflection_free() -> None:
    rng = np.random.default_rng(20261230)
    for scale in (1e-2, 1.0, 50.0, 1e3):
        for n_pts in (3, 12, 128):
            pts = (rng.standard_normal((n_pts, 3)) * scale).astype(np.float32)
            # Random proper rotation via QR with det=+1.
            q_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)))
            if np.linalg.det(q_mat) < 0:
                q_mat[:, 0] *= -1.0
            t_vec = rng.standard_normal(3) * scale
            noise = rng.standard_normal((n_pts, 3)) * (0.05 * scale)
            dst = (pts @ q_mat.T + t_vec + noise).astype(np.float32)
            weights = rng.uniform(0.1, 2.0, size=n_pts).astype(np.float32)

            al_h, R_h, t_h = _horn_jacobi_f32(pts, dst, weights)
            al_k, R_k, _t_k = _kabsch_f64(pts, dst, weights)
            det_h = float(np.linalg.det(R_h.astype(np.float64)))
            assert abs(det_h - 1.0) <= 1e-5, f"det(R)={det_h}"
            assert np.max(np.abs(R_h.T @ R_h - np.eye(3))) <= 1e-5
            rel_err = float(np.max(np.abs(al_h - al_k))) / scale
            assert rel_err <= 1e-4, f"Horn vs FP64 Kabsch rel_err={rel_err} (scale={scale}, N={n_pts})"
            assert np.max(np.abs((pts @ R_h.T + t_h) - al_h)) <= 1e-4 * scale

    # Exact reflection cloud: Horn MUST return proper rotation det(R)==+1 matching Kabsch.
    src = rng.standard_normal((32, 3)).astype(np.float32)
    dst_ref = src.copy()
    dst_ref[:, 0] *= -1.0
    al_h, R_h, _ = _horn_jacobi_f32(src, dst_ref)
    al_k, R_k, _ = _kabsch_f64(src, dst_ref)
    assert abs(float(np.linalg.det(R_h.astype(np.float64))) - 1.0) <= 1e-5
    assert np.max(np.abs(al_h - al_k)) <= 1e-4
    assert np.max(np.abs(R_h - R_k)) <= 1e-4

    # Zero-weight NaN-padded atoms must not poison result.
    src_nan = np.vstack([src, [[np.nan, np.nan, np.nan]]]).astype(np.float32)
    dst_nan = np.vstack([dst_ref, [[np.nan, np.nan, np.nan]]]).astype(np.float32)
    w_nan = np.concatenate([np.ones(32, dtype=np.float32), [0.0]]).astype(np.float32)
    al_nan, R_nan, _ = _horn_jacobi_f32(src_nan, dst_nan, w_nan)
    assert np.all(np.isfinite(al_nan[:32]))
    assert np.max(np.abs(al_nan[:32] - al_h)) <= 1e-6
    assert abs(float(np.linalg.det(R_nan.astype(np.float64))) - 1.0) <= 1e-5


def test_cpu_threefry_edm_and_attention_references() -> None:
    # Determinism & distribution check for ThreeFry4x32-10 + Box-Muller.
    samples = []
    for pair_idx in range(2000):
        r0, r1, _, _ = _threefry4x32_10((42, 7, 3, 0), (pair_idx, 3, 0, 0))
        z0, z1 = _box_muller_pair(r0, r1)
        samples.extend((z0, z1))
    arr = np.array(samples, dtype=np.float64)
    assert np.all(np.isfinite(arr))
    assert abs(arr.mean()) < 0.08
    assert abs(arr.std() - 1.0) < 0.08
    assert _threefry4x32_10((42, 7, 3, 0), (0, 3, 0, 0)) != _threefry4x32_10((42, 7, 4, 0), (0, 4, 0, 0))

    # Block-local 32x128 with masked NaN K/V and all-masked window row.
    rng = np.random.default_rng(7)
    q = rng.standard_normal((1, 2, 32, 4, 16)).astype(np.float32)
    k = rng.standard_normal((1, 2, 128, 4, 16)).astype(np.float32)
    v = rng.standard_normal((1, 2, 128, 4, 16)).astype(np.float32)
    bias = rng.standard_normal((1, 2, 32, 128, 4)).astype(np.float32)
    gate = rng.standard_normal((1, 2, 32, 4, 16)).astype(np.float32)
    mask = np.ones((1, 2, 128), dtype=np.float32)
    mask[0, 0, 96:] = 0.0
    k[0, 0, 96:] = np.nan
    v[0, 0, 96:] = np.nan
    mask[0, 1, :] = 0.0
    gate[0, 1, :] = np.nan
    out, lse = _atom_window_attn_ref(q, k, v, pair_bias=bias, mask=mask, gate=gate)
    assert np.all(np.isfinite(out[0, 0]))
    assert np.all(out[0, 1] == 0.0)
    assert np.all(lse[0, 1] == -np.inf)

    # Sliding-window +/-64 sanity check.
    q_s = rng.standard_normal((1, 160, 2, 16)).astype(np.float32)
    k_s = rng.standard_normal((1, 160, 2, 16)).astype(np.float32)
    v_s = rng.standard_normal((1, 160, 2, 16)).astype(np.float32)
    out_s, lse_s = _atom_window_attn_ref(q_s, k_s, v_s, sliding_window=True, window_radius=64)
    assert out_s.shape == q_s.shape and np.all(np.isfinite(out_s)) and np.all(np.isfinite(lse_s))

    # AdaLN reference check.
    x = rng.standard_normal((8, 16)).astype(np.float32)
    s = rng.standard_normal((8, 12)).astype(np.float32)
    w_s = rng.standard_normal((16, 12)).astype(np.float32)
    w_b = rng.standard_normal((16, 12)).astype(np.float32)
    s_n = _ln_f32(s, np.ones(12, dtype=np.float32))
    adaln = _sigmoid_f32(s_n @ w_s.T) * _ln_f32(x) + (s_n @ w_b.T)
    assert np.all(np.isfinite(adaln))


# ---------------------------------------------------------------------------
# Live M5 Max Metal/MPS parity tests (skipped under `-k cpu`)
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not _has_live_mps(), reason="Requires live Apple Silicon MPS/Metal GPU")
def test_gpu_w3_3b_diffusion_atom_parity() -> None:
    """Live M5 Max parity check across all 6 Wave 3B ops via torch.ops.ariax_formers_mps."""
    import torch
    from ariax_formers.metal import _mps_dispatch

    ext = _mps_dispatch._get_ext(require=True, auto_build=True)
    torch.manual_seed(20261230)

    # 1. AdaLN (fused + preprojected)
    M, C, C_s, H_ff = 17, 32, 24, 64
    x = torch.randn(M, C, device="mps", dtype=torch.bfloat16)
    s = torch.randn(M, C_s, device="mps", dtype=torch.bfloat16)
    s_lg = torch.ones(C_s, device="mps", dtype=torch.float32)
    s_lb = torch.zeros(C_s, device="mps", dtype=torch.float32)
    w_s = (torch.randn(C, C_s, device="mps", dtype=torch.bfloat16) * 0.1).contiguous()
    w_b = (torch.randn(C, C_s, device="mps", dtype=torch.bfloat16) * 0.1).contiguous()
    ad_flags = AFM_METAL_ADALN_FLAG_HAS_S_LN | AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS | AFM_METAL_ADALN_FLAG_SCALE_SIGMOID
    ad_out = ext.adaln_fwd(x, s, s_lg, s_lb, w_s, None, w_b, None, None, None, 1e-5, ad_flags)
    ad_ref = _mps_dispatch._adaln_ref(
        x.cpu(), s.cpu(), s_lg.cpu(), s_lb.cpu(), w_s.cpu(), None, w_b.cpu(), None, None, None, 1e-5, ad_flags
    )
    torch.testing.assert_close(ad_out.cpu().float(), ad_ref.float(), atol=5e-2, rtol=5e-2)

    # 2. ConditionedTransitionBlock (SwiGLU)
    w_gate = (torch.randn(H_ff, C, device="mps", dtype=torch.bfloat16) * 0.1).contiguous()
    w_val = (torch.randn(H_ff, C, device="mps", dtype=torch.bfloat16) * 0.1).contiguous()
    w_down = (torch.randn(C, H_ff, device="mps", dtype=torch.bfloat16) * 0.1).contiguous()
    w_og = (torch.randn(C, C_s, device="mps", dtype=torch.bfloat16) * 0.1).contiguous()
    ct_flags = AFM_METAL_CTRANS_FLAG_ADD_RESIDUAL | AFM_METAL_CTRANS_FLAG_HAS_S_LN | AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS
    ct_out = ext.cond_trans_fwd(
        x, s, s_lg, s_lb, w_s, None, w_b, None, w_gate, w_val, w_down, w_og, None, 1e-5, ct_flags
    )
    ct_ref = _mps_dispatch._cond_trans_ref(
        x.cpu(), s.cpu(), s_lg.cpu(), s_lb.cpu(), w_s.cpu(), None, w_b.cpu(), None,
        w_gate.cpu(), w_val.cpu(), w_down.cpu(), w_og.cpu(), None, 1e-5, ct_flags,
    )
    torch.testing.assert_close(ct_out.cpu().float(), ct_ref.float(), atol=5e-2, rtol=5e-2)

    # 3. AtomWindowAttn (block-local + sliding window)
    q = torch.randn(1, 2, 19, 4, 16, device="mps", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 41, 4, 16, device="mps", dtype=torch.bfloat16)
    v = torch.randn(1, 2, 41, 4, 16, device="mps", dtype=torch.bfloat16)
    pb = (torch.randn(1, 2, 19, 41, 4, device="mps", dtype=torch.bfloat16) * 0.1).contiguous()
    msk = (torch.rand(1, 2, 41, device="mps") > 0.1).float()
    aw_out, aw_lse = ext.atom_window_attn_fwd(
        q, k, v, pb, msk, None, 0,
        AFM_METAL_AWATTN_FLAG_HAS_BIAS | AFM_METAL_AWATTN_FLAG_HAS_MASK | AFM_METAL_AWATTN_FLAG_WRITE_LSE,
        0.0, True,
    )
    aw_ref, _ = _mps_dispatch._atom_window_attn_ref(
        q.cpu(), k.cpu(), v.cpu(), pb.cpu(), msk.cpu(), None, 0,
        AFM_METAL_AWATTN_FLAG_HAS_BIAS | AFM_METAL_AWATTN_FLAG_HAS_MASK | AFM_METAL_AWATTN_FLAG_WRITE_LSE,
        0.0, True,
    )
    assert aw_lse.shape == (1, 2, 19, 4) and aw_lse.dtype == torch.float32
    torch.testing.assert_close(aw_out.cpu().float(), aw_ref.float(), atol=5e-2, rtol=5e-2)

    qs = torch.randn(1, 83, 2, 16, device="mps", dtype=torch.bfloat16)
    ks = torch.randn(1, 83, 2, 16, device="mps", dtype=torch.bfloat16)
    vs = torch.randn(1, 83, 2, 16, device="mps", dtype=torch.bfloat16)
    swa_out, swa_lse = ext.atom_window_attn_fwd(
        qs, ks, vs, None, None, None, 16, AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW | AFM_METAL_AWATTN_FLAG_WRITE_LSE, 0.0, True
    )
    swa_ref, _ = _mps_dispatch._atom_window_attn_ref(
        qs.cpu(), ks.cpu(), vs.cpu(), None, None, None, 16, AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW, 0.0, False
    )
    assert swa_lse.shape == (1, 83, 2)
    torch.testing.assert_close(swa_out.cpu().float(), swa_ref.float(), atol=5e-2, rtol=5e-2)

    # 4. DiffusionTransformer (single-encoder raw-z)
    B_d, L_d, C_a, C_sd, C_zd, H_d, D_d, H_ffd = 1, 13, 16, 16, 12, 2, 8, 32
    a_d = torch.randn(B_d, L_d, C_a, device="mps", dtype=torch.bfloat16)
    s_d = torch.randn(B_d, L_d, C_sd, device="mps", dtype=torch.bfloat16)
    z_d = torch.randn(B_d, L_d, L_d, C_zd, device="mps", dtype=torch.bfloat16)
    hd_d = H_d * D_d
    flat_d = [
        torch.ones(C_sd, device="mps", dtype=torch.float32), None,
        torch.randn(C_a, C_sd, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.randn(C_a, C_sd, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.ones(C_zd, device="mps", dtype=torch.float32), None,
        torch.randn(H_d, C_zd, device="mps", dtype=torch.bfloat16) * 0.08,
        torch.randn(hd_d, C_a, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.randn(hd_d, C_a, device="mps", dtype=torch.bfloat16) * 0.08,
        torch.randn(hd_d, C_a, device="mps", dtype=torch.bfloat16) * 0.08,
        torch.randn(hd_d, C_a, device="mps", dtype=torch.bfloat16) * 0.08,
        torch.randn(C_a, hd_d, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.randn(C_a, C_sd, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.ones(C_sd, device="mps", dtype=torch.float32), None,
        torch.randn(C_a, C_sd, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.randn(C_a, C_sd, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.randn(H_ffd, C_a, device="mps", dtype=torch.bfloat16) * 0.08,
        torch.randn(H_ffd, C_a, device="mps", dtype=torch.bfloat16) * 0.08,
        torch.randn(C_a, H_ffd, device="mps", dtype=torch.bfloat16) * 0.08, None,
        torch.randn(C_a, C_sd, device="mps", dtype=torch.bfloat16) * 0.08, None,
    ]
    dt_out = ext.diff_transformer_fwd(
        a_d, s_d, z_d, None, None, flat_d, 1, H_d, D_d, H_ffd, AFM_METAL_DTRANS_FLAG_HAS_Z, 1e-5, 0.0
    )
    dt_ref = _mps_dispatch._diff_transformer_ref(
        a_d.cpu(), s_d.cpu(), z_d.cpu(), None, None,
        [t.cpu() if isinstance(t, torch.Tensor) else None for t in flat_d],
        1, H_d, D_d, 1e-5, 0.0,
    )
    torch.testing.assert_close(dt_out.cpu().float(), dt_ref.float(), atol=1e-1, rtol=1e-1)

    # 5. Horn alignment (proper rotation det(R) == +1 vs FP64 SVD)
    src = torch.randn(3, 37, 3, device="mps", dtype=torch.float32)
    dst = src.clone()
    dst[:, :, 0] *= -1.0  # reflection stress test
    w_h = torch.rand(3, 37, device="mps", dtype=torch.float32) + 0.1
    al_m, rot_m, tr_m = ext.horn_align_fwd(src, dst, w_h, 1e-8)
    al_r, rot_r, tr_r = _mps_dispatch._horn_align_ref(src.cpu(), dst.cpu(), w_h.cpu())
    for bi in range(3):
        assert abs(float(np.linalg.det(rot_m[bi].cpu().double().numpy())) - 1.0) <= 1e-5
    torch.testing.assert_close(al_m.cpu(), al_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(rot_m.cpu(), rot_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(tr_m.cpu(), tr_r, atol=1e-4, rtol=1e-4)

    # 6. EDM ThreeFry determinism & CPU reference parity
    x_e = torch.randn(2, 17, 3, device="mps", dtype=torch.float32)
    xd_e = torch.randn(2, 17, 3, device="mps", dtype=torch.float32)
    sched = torch.tensor([10.0, 5.0, 2.0, 0.0], device="mps", dtype=torch.float32)
    eflags = _mps_dispatch.EDM_FLAG_USE_THREEFRY | _mps_dispatch.EDM_FLAG_DO_EULER_STEP | _mps_dispatch.EDM_FLAG_WRITE_T_HAT
    xn1, xh1, th1 = ext.edm_step_fwd(x_e, xd_e, sched, 1, 42, 7, 3, 0, 0.1, 1.0, 1.0, 16.0, eflags)
    xn2, xh2, th2 = ext.edm_step_fwd(x_e, xd_e, sched, 1, 42, 7, 3, 0, 0.1, 1.0, 1.0, 16.0, eflags)
    assert torch.equal(xn1, xn2) and torch.equal(xh1, xh2) and torch.equal(th1, th2)
    xnr, xhr, thr = _mps_dispatch._edm_step_ref(
        x_e.cpu(), xd_e.cpu(), sched.cpu(), 1, 42, 7, 3, 0, 0.1, 1.0, 1.0, 16.0, eflags
    )
    torch.testing.assert_close(xn1.cpu(), xnr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xh1.cpu(), xhr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(th1.cpu(), thr, atol=1e-6, rtol=1e-6)
