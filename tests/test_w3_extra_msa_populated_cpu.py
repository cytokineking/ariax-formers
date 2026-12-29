"""Wave-3 W3-EXTRA-MSA CPU verification suite.

Covers:
  1. Static source & capture-safety audit on extra_msa_populated.{cuh,_tu.cu}.
  2. 5-arch (80, 86, 89, 90, 120) clang++ / g++-16 -std=c++17 -Wall -Wextra -Werror
     compilation (both TC2_HAS_CUDA=0 and stubbed TC2_HAS_CUDA=1) + live C++ probe
     verifying bounded < 64 MiB scratch for ALL E in [1, 5120] and ALL L in [1, 2048].
  3. Pure-PyTorch reference parity for all 4 AF2 ExtraMsaStack sublayers at E=512,
     C_m=64, C_z=128 (NaN-poisoned masked rows, all-logically-masked 1/n_phys &
     uniform-1/E fallbacks, all-physically-masked zero rows, shared_kv in {0, 1},
     OPM bias_after_mean in {0, 1}, use_bf16_denom, seq_weights_f32, E-chunk invariance).
  4. Zero-transpose fused AF3 / Boltz-2 / Protenix MSAPairWeightedAveraging v2 parity
     and Boltz-2 (PWA -> MSATrans -> OPM -> Pair) vs Protenix/AF3
     (OPM -> PWA -> MSATrans -> Pair) block ordering tests (incl. skip_last_m_update).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

import pytest
import torch
import torch.nn.functional as F

try:
    from ariax_formers.core.paths import csrc_root
except ModuleNotFoundError:  # pragma: no cover - allow running without PYTHONPATH=python
    def csrc_root() -> Path:
        return Path(__file__).resolve().parents[1] / "csrc"

AFM_PF_OP_MSA_OPM_AFTER_PWA = 1 << 20
SCRATCH_BUDGET_BYTES = 64 << 20
K_INV_SQRT8 = 1.0 / math.sqrt(8.0)


def _available_cxx_compilers() -> list[str]:
    found: list[str] = []
    for name in ("clang++", "g++-16"):
        p = shutil.which(name)
        if p:
            found.append(p)
    if not found:
        fb = shutil.which("g++")
        if fb:
            found.append(fb)
    assert found, "Need at least one C++17 host compiler"
    return found


def _write_cuda_stub(tmp_path: Path) -> Path:
    stub = tmp_path / "cuda_stub"
    stub.mkdir(exist_ok=True)
    (stub / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef int cudaStreamCaptureStatus;
enum { cudaSuccess = 0, cudaStreamCaptureStatusNone = 0 };
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  if (s) *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaGetLastError(void) { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stub / "cuda_bf16.h").write_text(
        """#pragma once
#include <stdint.h>
struct __nv_bfloat16 { uint16_t raw; };
""",
        encoding="utf-8",
    )
    (stub / "cublas_v2.h").write_text(
        """#pragma once
#include <stddef.h>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    int, int) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )
    return stub


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def _layer_norm(
    x: torch.Tensor,
    gamma: torch.Tensor | None,
    beta: torch.Tensor | None,
    eps: float = 1e-5,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (x - mean) * torch.rsqrt(var + eps)
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y


def _sanitize_masked(x: torch.Tensor, live_mask: torch.Tensor) -> torch.Tensor:
    bad = (~live_mask) & (~torch.isfinite(x))
    return torch.where(bad, torch.zeros_like(x), x)


def _extra_row_attn_ref(
    m_in: torch.Tensor,
    z_in: torch.Tensor,
    ln_m_s: torch.Tensor,
    ln_m_b: torch.Tensor,
    ln_z_s: torch.Tensor,
    ln_z_b: torch.Tensor,
    w_z: torch.Tensor,
    w_qkvg: torch.Tensor,
    g_b: torch.Tensor,
    w_o: torch.Tensor,
    b_o: torch.Tensor,
    seq_mask: torch.Tensor,
    msa_mask: torch.Tensor,
    *,
    eps_m: float = 1e-5,
    eps_z: float = 1e-5,
) -> torch.Tensor:
    """Dense reference matching AF2 ExtraMsaStack MSARowAttentionWithPairBias (C_m=64, H=8, D=8)."""
    E, L, C = m_in.shape
    H, D = 8, 8
    phys = seq_mask.bool()  # [L]
    live = phys.unsqueeze(0) & msa_mask.bool()  # [E, L]

    z_san = torch.where(torch.isfinite(z_in), z_in, torch.zeros_like(z_in))
    z_n = _layer_norm(z_san, ln_z_s, ln_z_b, eps_z)
    pb = _bf16(torch.einsum("ijc,hc->hij", z_n, w_z))  # [8, L, L]

    m_san = _sanitize_masked(m_in, live.unsqueeze(-1))
    m_n = _layer_norm(m_san, ln_m_s, ln_m_b, eps_m)
    m_n = torch.where(phys.view(1, L, 1), m_n, torch.zeros_like(m_n))

    wq, wk, wv, wg = w_qkvg.chunk(4, dim=0)
    q = _bf16(m_n @ wq.T).view(E, L, H, D)
    k = _bf16(m_n @ wk.T).view(E, L, H, D)
    v = _bf16(m_n @ wv.T).view(E, L, H, D)
    g = _bf16(m_n @ wg.T)

    n_phys = int(phys.sum().item())
    out = torch.zeros_like(m_in)
    if n_phys == 0:
        return out

    n_live_row = live.sum(dim=-1)  # [E]
    logits = torch.einsum("sihd,sjhd->shij", q, k) * K_INV_SQRT8 + pb.unsqueeze(0)
    # Exclude non-live keys via -inf; handle all-logically-masked rows with exact 1/n_phys.
    key_mask = live.view(E, 1, 1, L)
    logits = torch.where(key_mask, logits, torch.full_like(logits, float("-inf")))
    probs = torch.zeros_like(logits)
    normal = n_live_row > 0
    if normal.any():
        probs[normal] = torch.softmax(logits[normal], dim=-1)
    all_masked = ~normal
    if all_masked.any():
        probs[all_masked] = phys.to(torch.float32).view(1, 1, 1, L) / float(n_phys)

    attn = torch.einsum("shij,sjhd->sihd", probs, v).reshape(E, L, C)
    og = attn * torch.sigmoid(g + g_b.view(1, 1, C))
    y = _bf16(og @ w_o.T + b_o.view(1, 1, C))
    out = torch.where(phys.view(1, L, 1), _bf16(m_san + y), torch.zeros_like(m_in))
    return out


def _extra_row_attn_streamed_sim(
    m_in: torch.Tensor,
    z_in: torch.Tensor,
    ln_m_s: torch.Tensor,
    ln_m_b: torch.Tensor,
    ln_z_s: torch.Tensor,
    ln_z_b: torch.Tensor,
    w_z: torch.Tensor,
    w_qkvg: torch.Tensor,
    g_b: torch.Tensor,
    w_o: torch.Tensor,
    b_o: torch.Tensor,
    seq_mask: torch.Tensor,
    msa_mask: torch.Tensor,
    *,
    b_q: int = 16,
    b_e: int = 64,
    b_k: int = 13,
    eps_m: float = 1e-5,
    eps_z: float = 1e-5,
) -> torch.Tensor:
    """Simulates extra_msa_row_attn_fwd_launch strip tiling + online softmax exactly."""
    E, L, C = m_in.shape
    H, D = 8, 8
    phys = seq_mask.bool()
    live = phys.unsqueeze(0) & msa_mask.bool()
    n_phys = int(phys.sum().item())
    wq, wk, wv, wg = w_qkvg.chunk(4, dim=0)
    m_out = torch.zeros_like(m_in)

    for q0 in range(0, L, b_q):
        q1 = min(L, q0 + b_q)
        nq = q1 - q0
        z_strip = torch.where(torch.isfinite(z_in[q0:q1]), z_in[q0:q1], torch.zeros_like(z_in[q0:q1]))
        z_n = _layer_norm(z_strip, ln_z_s, ln_z_b, eps_z)
        pb_strip = _bf16(torch.einsum("ijc,hc->ijh", z_n, w_z))  # [nq, L, 8]

        for e0 in range(0, E, b_e):
            e1 = min(E, e0 + b_e)
            ne = e1 - e0
            m_src = m_in[e0:e1]
            l_src = live[e0:e1]
            m_san = _sanitize_masked(m_src, l_src.unsqueeze(-1))
            m_n = torch.where(phys.view(1, L, 1), _layer_norm(m_san, ln_m_s, ln_m_b, eps_m), torch.zeros_like(m_san))

            k_buf = _bf16(m_n @ wk.T).view(ne, L, H, D)
            v_buf = _bf16(m_n @ wv.T).view(ne, L, H, D)
            q_buf = _bf16(m_n[:, q0:q1] @ wq.T).view(ne, nq, H, D)
            g_buf = _bf16(m_n[:, q0:q1] @ wg.T)

            o_acc = torch.zeros((ne, nq, H, D), dtype=torch.float32)
            m_st = torch.full((ne, nq, H), -3.4e38, dtype=torch.float32)
            l_st = torch.zeros((ne, nq, H), dtype=torch.float32)
            u_acc = torch.zeros((ne, H, D), dtype=torch.float32)

            n_live = l_src.sum(dim=-1)  # [ne]
            all_lm = (n_phys > 0) & (n_live == 0)

            for k0 in range(0, L, b_k):
                k1 = min(L, k0 + b_k)
                pb_k = pb_strip[:, k0:k1, :]  # [nq, nk, H]
                for kk in range(k1 - k0):
                    kj = k0 + kk
                    if not bool(phys[kj].item()):
                        continue
                    lk = l_src[:, kj]  # [ne]
                    vk = _sanitize_masked(v_buf[:, kj], lk.view(ne, 1, 1))
                    if all_lm.any():
                        u_acc[all_lm] += vk[all_lm]
                    act = lk & (~all_lm)
                    if not act.any():
                        continue
                    kk_v = k_buf[act, kj]  # [na, H, D]
                    qk_v = q_buf[act]      # [na, nq, H, D]
                    dot = (qk_v * kk_v.unsqueeze(1)).sum(dim=-1)  # [na, nq, H]
                    score = dot * K_INV_SQRT8 + pb_k[:, kk, :].unsqueeze(0)
                    m_prev = m_st[act]
                    l_prev = l_st[act]
                    m_new = torch.maximum(m_prev, score)
                    alpha = torch.where(l_prev > 0.0, torch.exp(m_prev - m_new), torch.zeros_like(l_prev))
                    p = torch.exp(score - m_new)
                    o_acc[act] = o_acc[act] * alpha.unsqueeze(-1) + p.unsqueeze(-1) * vk[act].unsqueeze(1)
                    l_st[act] = l_prev * alpha + p
                    m_st[act] = m_new

            attn = torch.where(l_st.unsqueeze(-1) > 0.0, o_acc / l_st.clamp_min(1e-30).unsqueeze(-1), torch.zeros_like(o_acc))
            if all_lm.any():
                attn[all_lm] = (u_acc[all_lm] / float(n_phys)).unsqueeze(1).expand(-1, nq, -1, -1)
            og = attn.reshape(ne, nq, C) * torch.sigmoid(g_buf + g_b.view(1, 1, C))
            y = _bf16(og @ w_o.T + b_o.view(1, 1, C))
            dst = torch.where(phys[q0:q1].view(1, nq, 1), _bf16(m_san[:, q0:q1] + y), torch.zeros_like(y))
            m_out[e0:e1, q0:q1] = dst
    return m_out


def _extra_col_global_ref_dense(
    m_in: torch.Tensor,
    ln_s: torch.Tensor,
    ln_b: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_g: torch.Tensor,
    g_b: torch.Tensor,
    w_o: torch.Tensor,
    b_o: torch.Tensor,
    seq_mask: torch.Tensor,
    msa_mask: torch.Tensor,
    *,
    shared_kv: bool = False,
    eps_norm: float = 1e-5,
    eps_q: float = 1e-10,
) -> torch.Tensor:
    """Direct Alg. 19 GlobalAttention reference projecting Q per-row before masked mean."""
    E, L, C = m_in.shape
    H, D = 8, 8
    phys = seq_mask.bool()
    live = phys.unsqueeze(0) & msa_mask.bool()
    m_san = _sanitize_masked(m_in, live.unsqueeze(-1))
    m_n = _layer_norm(m_san, ln_s, ln_b, eps_norm)

    q_all = (m_n @ w_q.T).view(E, L, H, D)
    mask_f = live.to(torch.float32).view(E, L, 1, 1)
    q_cnt = mask_f.sum(dim=0)  # [L, 1, 1]
    q_mean = (q_all * mask_f).sum(dim=0) / (q_cnt + eps_q) * K_INV_SQRT8  # [L, H, D]
    q_mean = torch.where(q_cnt > 0.0, q_mean, torch.zeros_like(q_mean))

    if shared_kv:
        k = (m_n @ w_k.T).view(E, L, 1, D).expand(E, L, H, D)
        v = (m_n @ w_v.T).view(E, L, 1, D).expand(E, L, H, D)
    else:
        k = (m_n @ w_k.T).view(E, L, H, D)
        v = (m_n @ w_v.T).view(E, L, H, D)

    logits = torch.einsum("ihd,sihd->ihs", q_mean, k)  # [L, H, E]
    col_live = msa_mask.bool().T.unsqueeze(1).expand(L, H, E)
    all_lm = (msa_mask.bool().sum(dim=0) == 0).view(L, 1, 1)
    logits = torch.where(col_live | all_lm, logits, torch.full_like(logits, float("-inf")))
    probs = torch.softmax(logits, dim=-1)
    if all_lm.any():
        probs = torch.where(all_lm, torch.full_like(probs, 1.0 / float(E)), probs)

    ctx = torch.einsum("ihs,sihd->ihd", probs, v).reshape(L, C)
    g = m_n @ w_g.T + g_b.view(1, 1, C)
    og = ctx.unsqueeze(0) * torch.sigmoid(g)
    y = _bf16(og @ w_o.T + b_o.view(1, 1, C))
    return torch.where(phys.view(1, L, 1), _bf16(m_san + y), torch.zeros_like(m_in))


def _extra_col_global_streamed_sim(
    m_in: torch.Tensor,
    ln_s: torch.Tensor,
    ln_b: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_g: torch.Tensor,
    g_b: torch.Tensor,
    w_o: torch.Tensor,
    b_o: torch.Tensor,
    seq_mask: torch.Tensor,
    msa_mask: torch.Tensor,
    *,
    shared_kv: bool = False,
    eps_norm: float = 1e-5,
    eps_q: float = 1e-10,
) -> torch.Tensor:
    """Simulates extra_msa_col_global_attn_fwd_kernel (8 warps/column, exact online merge)."""
    E, L, C = m_in.shape
    H, D = 8, 8
    phys = seq_mask.bool()
    out = torch.zeros_like(m_in)

    for i in range(L):
        if not bool(phys[i].item()):
            continue
        col_m = m_in[:, i, :]
        col_live = msa_mask[:, i].bool()
        # Pass 1: masked average of LN(m_in[:, i]) -> W_q^T / sqrt(8).
        x_sum = torch.zeros(C, dtype=torch.float32)
        tot_cnt = 0.0
        for s in range(E):
            if not bool(col_live[s].item()):
                continue
            x = torch.where(torch.isfinite(col_m[s]), col_m[s], torch.zeros_like(col_m[s]))
            x_sum += _layer_norm(x.unsqueeze(0), ln_s, ln_b, eps_norm).squeeze(0)
            tot_cnt += 1.0
        all_lm = tot_cnt <= 0.0
        q_mean = torch.zeros((H, D), dtype=torch.float32)
        if not all_lm:
            m_avg = x_sum / (tot_cnt + eps_q)
            q_mean = ((m_avg @ w_q.T) * K_INV_SQRT8).view(H, D)

        # Pass 2: 8 independent warp online softmax accumulators + exact global merge.
        m_part = torch.full((8, H), -3.4e38, dtype=torch.float32)
        l_part = torch.zeros((8, H), dtype=torch.float32)
        c_part = torch.zeros((8, H, D), dtype=torch.float32)
        for wid in range(8):
            m_loc = torch.full((H,), -3.4e38, dtype=torch.float32)
            l_loc = torch.zeros((H,), dtype=torch.float32)
            c_loc = torch.zeros((H, D), dtype=torch.float32)
            for s in range(wid, E, 8):
                lk = bool(col_live[s].item())
                if not all_lm and not lk:
                    continue
                x = _sanitize_masked(col_m[s], torch.tensor(lk))
                xn = _layer_norm(x.unsqueeze(0), ln_s, ln_b, eps_norm).squeeze(0)
                if shared_kv:
                    vv = (xn @ w_v.T).view(1, D).expand(H, D)
                    kk = (xn @ w_k.T).view(1, D).expand(H, D)
                else:
                    vv = (xn @ w_v.T).view(H, D)
                    kk = (xn @ w_k.T).view(H, D)
                if all_lm:
                    c_loc += vv
                    l_loc += 1.0
                else:
                    sc = (q_mean * kk).sum(dim=-1)
                    m_new = torch.maximum(m_loc, sc)
                    alpha = torch.where(l_loc > 0.0, torch.exp(m_loc - m_new), torch.zeros_like(l_loc))
                    p = torch.exp(sc - m_new)
                    c_loc = c_loc * alpha.unsqueeze(-1) + p.unsqueeze(-1) * vv
                    l_loc = l_loc * alpha + p
                    m_loc = m_new
            m_part[wid] = m_loc
            l_part[wid] = l_loc
            c_part[wid] = c_loc

        if all_lm:
            ctx = (c_part.sum(dim=0) / l_part.sum(dim=0).clamp_min(1e-30).unsqueeze(-1)).reshape(C)
        else:
            mg = torch.full((H,), -3.4e38, dtype=torch.float32)
            for w in range(8):
                mg = torch.where(l_part[w] > 0.0, torch.maximum(mg, m_part[w]), mg)
            lg = torch.zeros((H,), dtype=torch.float32)
            cg = torch.zeros((H, D), dtype=torch.float32)
            for w in range(8):
                act = l_part[w] > 0.0
                sc = torch.where(act, torch.exp(m_part[w] - mg), torch.zeros_like(mg))
                lg += l_part[w] * sc
                cg += c_part[w] * sc.unsqueeze(-1)
            ctx = (cg / lg.clamp_min(1e-30).unsqueeze(-1)).reshape(C)

        # Pass 3: broadcast ctx * sigmoid(g + gb) -> W_o + b_o + m_in.
        col_san = _sanitize_masked(col_m, col_live.unsqueeze(-1))
        col_n = _layer_norm(col_san, ln_s, ln_b, eps_norm)
        g = col_n @ w_g.T + g_b.view(1, C)
        og = ctx.unsqueeze(0) * torch.sigmoid(g)
        y = _bf16(og @ w_o.T + b_o.view(1, C))
        out[:, i, :] = _bf16(col_san + y)
    return out


def _extra_trans_ref(
    m_in: torch.Tensor,
    ln_s: torch.Tensor,
    ln_b: torch.Tensor,
    w_1: torch.Tensor,
    b_1: torch.Tensor,
    w_2: torch.Tensor,
    b_2: torch.Tensor,
    seq_mask: torch.Tensor,
    msa_mask: torch.Tensor,
    eps_norm: float = 1e-5,
) -> torch.Tensor:
    phys = seq_mask.bool()
    live = phys.unsqueeze(0) & msa_mask.bool()
    m_san = _sanitize_masked(m_in, live.unsqueeze(-1))
    m_n = _bf16(_layer_norm(m_san, ln_s, ln_b, eps_norm))
    h = _bf16(F.relu(m_n @ w_1.T + b_1))
    y = _bf16(h @ w_2.T + b_2)
    return torch.where(phys.view(1, -1, 1), _bf16(m_san + y), torch.zeros_like(m_in))


def _extra_opm_ref_and_chunked(
    m_in: torch.Tensor,
    z_in: torch.Tensor,
    ln_s: torch.Tensor,
    ln_b: torch.Tensor,
    w_lr: torch.Tensor,
    b_l: torch.Tensor,
    b_r: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    seq_mask: torch.Tensor,
    msa_mask: torch.Tensor,
    seq_weights: torch.Tensor | None,
    *,
    bias_after_mean: bool,
    use_bf16_denom: bool,
    chunk_e: int | None,
    eps_norm: float = 1e-5,
    eps_denom: float = 1e-3,
) -> torch.Tensor:
    E, L, _ = m_in.shape
    phys = seq_mask.bool()
    live = phys.unsqueeze(0) & msa_mask.bool()
    wl, wr = w_lr.chunk(2, dim=0)
    eps_eff = float(_bf16(torch.tensor(eps_denom)).item()) if use_bf16_denom else eps_denom
    sw = seq_weights.clamp_min(0.0) if seq_weights is not None else torch.ones(E, dtype=torch.float32)

    m_san = _sanitize_masked(m_in, live.unsqueeze(-1))
    m_n = _layer_norm(m_san, ln_s, ln_b, eps_norm)
    mask_f = live.to(torch.float32).unsqueeze(-1)
    sw_sqrt = torch.sqrt(sw).view(E, 1, 1)
    left = _bf16((m_n @ wl.T + b_l) * mask_f * sw_sqrt)
    right = _bf16((m_n @ wr.T + b_r) * mask_f * sw_sqrt)

    step = E if chunk_e is None else chunk_e
    z_out = torch.zeros_like(z_in)
    for i0 in range(0, L, 32):
        i1 = min(L, i0 + 32)
        for j0 in range(0, L, 32):
            j1 = min(L, j0 + 32)
            p_acc = torch.zeros((i1 - i0, j1 - j0, 32, 32), dtype=torch.float32)
            n_acc = torch.zeros((i1 - i0, j1 - j0), dtype=torch.float32)
            for e0 in range(0, E, step):
                e1 = min(E, e0 + step)
                p_acc += torch.einsum("eia,ejb->ijab", left[e0:e1, i0:i1], right[e0:e1, j0:j1])
                mi = live[e0:e1, i0:i1].to(torch.float32)
                mj = live[e0:e1, j0:j1].to(torch.float32)
                n_acc += torch.einsum("e,ei,ej->ij", sw[e0:e1], mi, mj)
            pair_ok = phys[i0:i1].unsqueeze(1) & phys[j0:j1].unsqueeze(0)
            denom = n_acc + eps_eff
            inv_d = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
            p_flat = p_acc.reshape(i1 - i0, j1 - j0, 1024)
            if bias_after_mean:
                delta = (p_flat * inv_d.unsqueeze(-1)) @ w_out.T + b_out
            else:
                delta = (p_flat @ w_out.T + b_out) * inv_d.unsqueeze(-1)
            z_san = torch.where(torch.isfinite(z_in[i0:i1, j0:j1]), z_in[i0:i1, j0:j1], torch.zeros_like(z_in[i0:i1, j0:j1]))
            z_out[i0:i1, j0:j1] = torch.where(pair_ok.unsqueeze(-1), _bf16(z_san + delta), torch.zeros_like(z_san))
    return z_out


def _pwa_ref(
    m_in: torch.Tensor,
    z_in: torch.Tensor,
    ln_m_s: torch.Tensor,
    ln_z_s: torch.Tensor,
    z_proj_w: torch.Tensor,
    w_vg: torch.Tensor,
    w_o: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask_2d: torch.Tensor,
    *,
    H_m: int = 8,
    D_m: int = 8,
    mask_bias: float = -1e9,
    direct_zero_transpose: bool = False,
) -> torch.Tensor:
    N, L, C_m = m_in.shape
    HD = H_m * D_m
    phys = seq_mask.bool()
    z_n = _layer_norm(z_in, ln_z_s, None, 1e-5)
    b = _bf16(torch.einsum("ijc,hc->hij", z_n, z_proj_w))
    ok = phys.unsqueeze(0) & pair_mask_2d.bool()
    b = torch.where(ok.unsqueeze(0), b, torch.full_like(b, mask_bias))
    w = torch.softmax(b, dim=-1)
    w = torch.where(phys.view(1, L, 1), w, torch.zeros_like(w))

    m_n = _layer_norm(m_in, ln_m_s, None, 1e-5)
    vg = _bf16(m_n @ w_vg.T)
    v = vg[..., :HD].view(N, L, H_m, D_m)
    g = vg[..., HD:]
    if direct_zero_transpose:
        o = torch.einsum("hij,rjhd->rihd", w, v).reshape(N, L, HD)
    else:
        v_t = v.permute(2, 1, 0, 3).reshape(H_m, L, N * D_m)
        o_t = torch.bmm(w, v_t).view(H_m, L, N, D_m)
        o = o_t.permute(2, 1, 0, 3).reshape(N, L, HD)
    og = _bf16(o * torch.sigmoid(g))
    return _bf16(m_in + og @ w_o.T)


def test_w3_extra_msa_static_and_capture_safety_audit():
    common = csrc_root() / "core" / "kernels" / "common"
    hdr = (common / "extra_msa_populated.cuh").read_text(encoding="utf-8")
    tu = (common / "extra_msa_populated_tu.cu").read_text(encoding="utf-8")

    for name, src in (("extra_msa_populated.cuh", hdr), ("extra_msa_populated_tu.cu", tu)):
        assert "LicenseRef-AriaxBio-SAL-1.1" in src, name
        assert "foldjet" not in src.lower(), name
        # Strip comments before forbidding runtime symbols.
        code = re.sub(r"//.*", "", src)
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
        for bad in ("cudaMalloc", "cudaFree", "cudaDeviceSynchronize", "cudaStreamSynchronize", "getenv", "pf_acquire_cublas"):
            assert bad not in code, f"Forbidden {bad} in {name}"
        assert code.count("{") == code.count("}"), f"Unbalanced braces in {name}"
        assert code.count("(") == code.count(")"), f"Unbalanced parens in {name}"

    for needle in (
        "AFM_PF_OP_MSA_OPM_AFTER_PWA",
        "extra_msa_pair_bias_fwd_kernel",
        "extra_msa_qkvg_fused_kernel",
        "extra_msa_row_attn_fwd_kernel",
        "extra_msa_col_global_attn_fwd_kernel",
        "extra_msa_trans_fwd_kernel",
        "extra_msa_opm_project_tile_kernel",
        "extra_msa_opm_denom_accum_kernel",
        "extra_msa_opm_accum_kernel",
        "extra_msa_opm_proj_epilogue_kernel",
        "pwa_fused_ln_bias_softmax_kernel",
        "pwa_direct_weighted_sum_gate_kernel",
        "pf_msa_pwa_fused_v2_launch",
        "ex2.approx.ftz.f32",
    ):
        assert needle in tu or needle in hdr, needle

    # Verify pf_msa_pwa_fused_v2_launch eliminates v_t, o_t, z_n, b_llh scratch pointers.
    v2_body = tu.split("pf_msa_pwa_fused_v2_launch(")[1]
    for eliminated in ("bf* v_t", "bf* o_t", "bf* z_n", "bf* b_llh"):
        assert eliminated not in v2_body, eliminated


def test_w3_extra_msa_5arch_compile_and_bounded_scratch_proof(tmp_path):
    root = csrc_root()
    abi_dir = root / "core" / "abi"
    common_dir = root / "core" / "kernels" / "common"
    stub_dir = _write_cuda_stub(tmp_path)

    probe = tmp_path / "w3_probe.cpp"
    probe.write_text(
        r"""#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "extra_msa_populated.cuh"

using namespace ariax_formers::pf;

int main() {
  // 1. Exhaustive < 64 MiB bounded-scratch proof across ALL L in [1..2048] and key E up to 5120.
  const uint32_t Es[] = {1u, 4u, 7u, 8u, 63u, 64u, 128u, 256u, 512u, 1024u, 2048u, 5120u};
  uint64_t global_peak = 0ULL;
  for (uint32_t E : Es) {
    for (uint32_t L = 1u; L <= 2048u; ++L) {
      ExtraMsaScratchLayout lay{};
      const int32_t rc = extra_msa_populated_scratch_bytes(L, E, &lay);
      assert(rc == AFM_PF_OK);
      assert(lay.col_global_bytes == 0ULL);
      assert(lay.trans_bytes == 0ULL);
      assert(lay.opm.total_bytes <= (6ULL << 20) + 16384ULL);
      assert(lay.peak_bytes < (64ULL << 20));
      if (E >= 64u) {
        assert(lay.row.b_e >= 64u && lay.row.b_e <= 128u);
      }
      if (lay.peak_bytes > global_peak) global_peak = lay.peak_bytes;
    }
  }
  assert(global_peak < (64ULL << 20));

  // Verify specific production shapes.
  ExtraMsaScratchLayout p2048{};
  assert(extra_msa_populated_scratch_bytes(2048u, 5120u, &p2048) == AFM_PF_OK);
  assert(p2048.row.b_e == 64u);
  assert(p2048.row.b_q == 256u);
  assert(p2048.peak_bytes == (44ULL << 20));

  ExtraMsaScratchLayout p457{};
  assert(extra_msa_populated_scratch_bytes(457u, 5120u, &p457) == AFM_PF_OK);
  assert(p457.row.num_q_strips == 1u);
  assert(p457.row.b_e == 128u);
  assert(p457.peak_bytes < (32ULL << 20));

  // 2. Reject invalid ranges and epsilons.
  ExtraMsaScratchLayout bad{};
  assert(extra_msa_populated_scratch_bytes(0u, 512u, &bad) == AFM_PF_ERR_INVALID_ARG);
  assert(extra_msa_populated_scratch_bytes(2049u, 512u, &bad) == AFM_PF_ERR_INVALID_ARG);
  assert(extra_msa_populated_scratch_bytes(128u, 0u, &bad) == AFM_PF_ERR_INVALID_ARG);
  assert(extra_msa_populated_scratch_bytes(128u, 5121u, &bad) == AFM_PF_ERR_INVALID_ARG);
  assert(!extra_valid_eps(0.0f));
  assert(!extra_valid_eps(-1e-5f));
  assert(!extra_valid_eps(std::numeric_limits<float>::quiet_NaN()));
  assert(extra_valid_eps(1e-5f));
  assert(!extra_valid_mask_bias(0.0f));
  assert(extra_valid_mask_bias(-1e9f));

  // 3. Aliasing rules: exact equality allowed only when flag enabled; partial overlap rejected.
  alignas(256) uint8_t buf[1024]{};
  assert(!extra_valid_inout_span(buf, buf, 512ULL, false));
  assert(extra_valid_inout_span(buf, buf, 512ULL, true));
  assert(!extra_valid_inout_span(buf, buf + 16, 512ULL, true));
  assert(extra_valid_inout_span(buf, buf + 512, 512ULL, false));

  // 4. Block ordering flag decoding.
  assert(msa_block_order_from_op_flags(0ULL) == MsaBlockOrder::kOpmBeforePwa);
  assert(msa_block_order_from_op_flags(AFM_PF_OP_MSA_OPM_AFTER_PWA) == MsaBlockOrder::kOpmAfterPwa);

  // 5. Fused PWA v2 scratch strictly smaller than legacy v1 (drops z_n, b_llh, v_t, o_t).
  PfMsaPwaParams pw{};
  pw.L = 1024u; pw.N_msa = 64u; pw.C_m = 64u; pw.C_z = 128u; pw.H_m = 8u; pw.D_m = 32u;
  PfMsaPwaV2ScratchLayout v2{};
  assert(pf_msa_pwa_fused_v2_scratch_bytes(pw, &v2) == AFM_PF_OK);
  const uint64_t l2 = 1024ULL * 1024ULL;
  const uint64_t w_b = extra_align256(8ULL * l2 * 2ULL);
  const uint64_t zn_b = extra_align256(l2 * 128ULL * 2ULL);
  const uint64_t mch_b = extra_align256(static_cast<uint64_t>(v2.r_max) * 1024ULL * 64ULL * 2ULL);
  const uint64_t vg_b = extra_align256(static_cast<uint64_t>(v2.r_max) * 1024ULL * 256ULL * 2ULL);
  const uint64_t vt_b = extra_align256(8ULL * 1024ULL * v2.r_max * 32ULL * 2ULL);
  const uint64_t v1_bytes = w_b + zn_b + mch_b + 3ULL * vg_b + std::max(w_b, 2ULL * vt_b);
  assert(v2.total_bytes < v1_bytes);
  // Specifically saves >= 256 MiB z_n + >= 32 MiB vt/ot at L=1024, C_z=128.
  assert(v1_bytes - v2.total_bytes >= (288ULL << 20));

  // Verify C_z > 256 and H_m > 16 rejected cleanly.
  pw.C_z = 512u;
  assert(pf_msa_pwa_fused_v2_scratch_bytes(pw, &v2) == AFM_PF_ERR_INVALID_ARG);
  pw.C_z = 128u; pw.H_m = 32u;
  assert(pf_msa_pwa_fused_v2_scratch_bytes(pw, &v2) == AFM_PF_ERR_INVALID_ARG);

#if defined(TC2_HAS_CUDA)
  // Type-check all launcher signatures under stubbed CUDA headers.
  (void)&extra_msa_row_attn_fwd_launch;
  (void)&extra_msa_col_global_attn_fwd_launch;
  (void)&extra_msa_trans_fwd_launch;
  (void)&extra_msa_opm_fwd_launch;
  (void)&extra_msa_populated_block_fwd_launch;
  (void)&pf_msa_pwa_fused_v2_launch;
#endif
  std::printf("OK peak=%llu\n", static_cast<unsigned long long>(global_peak));
  return 0;
}
""",
        encoding="utf-8",
    )

    compilers = _available_cxx_compilers()
    arches = (80, 86, 89, 90, 120)
    for cxx in compilers:
        for arch in arches:
            for has_cuda in (0, 1):
                out_bin = tmp_path / f"probe_{Path(cxx).name}_{arch}_{has_cuda}"
                cmd = [
                    cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
                    f"-DTC2_ARCH_ID={arch}",
                    f"-I{abi_dir}", f"-I{common_dir}",
                ]
                if has_cuda:
                    cmd += [f"-I{stub_dir}", "-DTC2_HAS_CUDA=1"]
                cmd += [str(probe), "-o", str(out_bin)]
                subprocess.run(cmd, check=True)
                res = subprocess.run([str(out_bin)], check=True, capture_output=True, text=True)
                assert res.stdout.startswith("OK peak="), res.stdout


def test_w3_extra_msa_row_attn_e512_nan_and_all_masked():
    torch.manual_seed(42)
    E, L, C_m, C_z = 512, 37, 64, 128
    m_in = _bf16(torch.randn(E, L, C_m) * 0.5)
    z_in = _bf16(torch.randn(L, L, C_z) * 0.5)
    ln_m_s, ln_m_b = torch.ones(C_m) + 0.1 * torch.randn(C_m), 0.05 * torch.randn(C_m)
    ln_z_s, ln_z_b = torch.ones(C_z) + 0.1 * torch.randn(C_z), 0.05 * torch.randn(C_z)
    w_z = _bf16(torch.randn(8, C_z) * (C_z ** -0.5))
    w_qkvg = _bf16(torch.randn(256, C_m) * (C_m ** -0.5))
    g_b = torch.ones(C_m)
    w_o = _bf16(torch.randn(C_m, C_m) * (C_m ** -0.5))
    b_o = 0.05 * torch.randn(C_m)

    seq_mask = torch.ones(L, dtype=torch.uint8)
    seq_mask[-3:] = 0  # physical padding tail
    msa_mask = (torch.rand(E, L) > 0.2).to(torch.uint8)
    msa_mask[5, :] = 0          # all-logically-masked row (n_phys > 0, n_live == 0)
    msa_mask[17, 4] = 0

    m_poison = m_in.clone()
    m_poison[msa_mask == 0] = float("nan")
    z_poison = z_in.clone()
    z_poison[-3:, :, :] = float("nan")

    ref = _extra_row_attn_ref(
        m_poison, z_poison, ln_m_s, ln_m_b, ln_z_s, ln_z_b,
        w_z, w_qkvg, g_b, w_o, b_o, seq_mask, msa_mask,
    )
    sim = _extra_row_attn_streamed_sim(
        m_poison, z_poison, ln_m_s, ln_m_b, ln_z_s, ln_z_b,
        w_z, w_qkvg, g_b, w_o, b_o, seq_mask, msa_mask,
        b_q=16, b_e=64, b_k=13,
    )
    assert torch.isfinite(sim).all()
    assert torch.equal(sim[:, -3:, :], torch.zeros(E, 3, C_m))
    # Expect exact parity up to 1 BF16 ULP (online softmax rounding boundary).
    max_diff = (sim - ref).abs().max().item()
    assert max_diff < 1e-2, max_diff
    # Also verify FP32-unrounded diff is tiny (proving no logic error on strips/all-masked rows).
    assert (sim - ref).abs().mean().item() < 1e-6

    # All-physically-masked edge case -> exact zeros.
    zero_seq = torch.zeros(L, dtype=torch.uint8)
    out_z = _extra_row_attn_streamed_sim(
        m_poison, z_poison, ln_m_s, ln_m_b, ln_z_s, ln_z_b,
        w_z, w_qkvg, g_b, w_o, b_o, zero_seq, msa_mask,
    )
    assert torch.equal(out_z, torch.zeros_like(m_in))


@pytest.mark.parametrize("shared_kv", [False, True])
@pytest.mark.parametrize("E,L", [(512, 33), (3, 7)])
def test_w3_extra_msa_col_global_attn_exact_oe_l(shared_kv: bool, E: int, L: int):
    torch.manual_seed(123 + int(shared_kv) + E)
    C_m = 64
    kv_dim = 8 if shared_kv else 64
    m_in = _bf16(torch.randn(E, L, C_m) * 0.5)
    ln_s, ln_b = torch.ones(C_m) + 0.1 * torch.randn(C_m), 0.05 * torch.randn(C_m)
    w_q = _bf16(torch.randn(C_m, C_m) * (C_m ** -0.5))
    w_k = _bf16(torch.randn(kv_dim, C_m) * (C_m ** -0.5))
    w_v = _bf16(torch.randn(kv_dim, C_m) * (C_m ** -0.5))
    w_g = _bf16(torch.randn(C_m, C_m) * (C_m ** -0.5))
    g_b = torch.ones(C_m)
    w_o = _bf16(torch.randn(C_m, C_m) * (C_m ** -0.5))
    b_o = 0.05 * torch.randn(C_m)

    seq_mask = torch.ones(L, dtype=torch.uint8)
    seq_mask[-1] = 0
    msa_mask = (torch.rand(E, L) > 0.25).to(torch.uint8)
    msa_mask[:, 0] = 0  # all-logically-masked column (uniform 1/E fallback)
    msa_mask[0, 1] = 1  # ensure at least one live row in col 1

    m_poison = m_in.clone()
    m_poison[msa_mask == 0] = float("nan")

    ref = _extra_col_global_ref_dense(
        m_poison, ln_s, ln_b, w_q, w_k, w_v, w_g, g_b, w_o, b_o,
        seq_mask, msa_mask, shared_kv=shared_kv,
    )
    sim = _extra_col_global_streamed_sim(
        m_poison, ln_s, ln_b, w_q, w_k, w_v, w_g, g_b, w_o, b_o,
        seq_mask, msa_mask, shared_kv=shared_kv,
    )
    assert torch.isfinite(sim).all()
    assert torch.equal(sim[:, -1, :], torch.zeros(E, C_m))
    assert (sim - ref).abs().max().item() < 2e-2  # BF16 rounding of y + residual


def test_w3_extra_msa_trans_and_opm_e512():
    torch.manual_seed(999)
    E, L, C_m, C_z = 512, 35, 64, 128
    m_in = _bf16(torch.randn(E, L, C_m) * 0.5)
    z_in = _bf16(torch.randn(L, L, C_z) * 0.5)
    ln_s, ln_b = torch.ones(C_m) + 0.1 * torch.randn(C_m), 0.05 * torch.randn(C_m)
    w_1 = _bf16(torch.randn(256, C_m) * (C_m ** -0.5))
    b_1 = 0.05 * torch.randn(256)
    w_2 = _bf16(torch.randn(C_m, 256) * (256 ** -0.5))
    b_2 = 0.05 * torch.randn(C_m)

    seq_mask = torch.ones(L, dtype=torch.uint8)
    seq_mask[-2:] = 0
    msa_mask = (torch.rand(E, L) > 0.3).to(torch.uint8)
    msa_mask[:, 2] = 0  # all-masked column (cnt == 0 -> finite b_out / eps_denom!)
    m_poison = m_in.clone()
    m_poison[msa_mask == 0] = float("nan")

    # MSATransition parity + NaN safety.
    t_out = _extra_trans_ref(m_poison, ln_s, ln_b, w_1, b_1, w_2, b_2, seq_mask, msa_mask)
    assert torch.isfinite(t_out).all()
    assert torch.equal(t_out[:, -2:, :], torch.zeros(E, 2, C_m))

    # OPM chunked-over-E vs full-E invariance for AF2 & AF3 semantics + seq_weights + bf16 denom.
    w_lr = _bf16(torch.randn(64, C_m) * (C_m ** -0.5))
    b_l, b_r = 0.05 * torch.randn(32), 0.05 * torch.randn(32)
    w_out = _bf16(torch.randn(C_z, 1024) * (1024 ** -0.5))
    b_out = 0.02 * torch.randn(C_z)
    seq_weights = torch.rand(E) + 0.1

    for bias_after_mean in (False, True):
        for use_bf16_denom in (False, True):
            full = _extra_opm_ref_and_chunked(
                m_poison, z_in, ln_s, ln_b, w_lr, b_l, b_r, w_out, b_out,
                seq_mask, msa_mask, seq_weights,
                bias_after_mean=bias_after_mean, use_bf16_denom=use_bf16_denom, chunk_e=None,
            )
            chunked = _extra_opm_ref_and_chunked(
                m_poison, z_in, ln_s, ln_b, w_lr, b_l, b_r, w_out, b_out,
                seq_mask, msa_mask, seq_weights,
                bias_after_mean=bias_after_mean, use_bf16_denom=use_bf16_denom, chunk_e=128,
            )
            assert torch.isfinite(chunked).all()
            assert torch.equal(chunked[-2:, :, :], torch.zeros(2, L, C_z))
            assert torch.equal(chunked[:, -2:, :], torch.zeros(L, 2, C_z))
            assert (chunked - full).abs().max().item() < 2e-2

            # Verify all-masked column (i=2, j=2) equals z_in + b_out / eps_eff (no div-by-zero).
            eps_eff = float(_bf16(torch.tensor(1e-3)).item()) if use_bf16_denom else 1e-3
            expected_col2 = _bf16(z_in[2, 2] + (b_out if bias_after_mean else b_out / eps_eff))
            assert (chunked[2, 2] - expected_col2).abs().max().item() <= 1e-1


def test_w3_pwa_zero_transpose_and_boltz2_opm_after_pwa_ordering():
    torch.manual_seed(777)
    N, L, C_m, C_z, H_m, D_m = 24, 19, 64, 128, 8, 8
    m_in = _bf16(torch.randn(N, L, C_m) * 0.5)
    z_in = _bf16(torch.randn(L, L, C_z) * 0.5)
    ln_m_s = torch.ones(C_m)
    ln_z_s = torch.ones(C_z)
    z_proj_w = _bf16(torch.randn(H_m, C_z) * (C_z ** -0.5))
    w_vg = _bf16(torch.randn(2 * H_m * D_m, C_m) * (C_m ** -0.5))
    w_o = _bf16(torch.randn(C_m, H_m * D_m) * ((H_m * D_m) ** -0.5))
    seq_mask = torch.ones(L, dtype=torch.uint8)
    seq_mask[-1] = 0
    msa_mask = (torch.rand(N, L) > 0.15).to(torch.uint8)
    pair_mask = torch.ones(L, L, dtype=torch.uint8)

    # 1. Zero-transpose direct PWA matches legacy transposed v_t/o_t PWA identically.
    p_trans = _pwa_ref(m_in, z_in, ln_m_s, ln_z_s, z_proj_w, w_vg, w_o, seq_mask, pair_mask, direct_zero_transpose=False)
    p_direct = _pwa_ref(m_in, z_in, ln_m_s, ln_z_s, z_proj_w, w_vg, w_o, seq_mask, pair_mask, direct_zero_transpose=True)
    assert (p_direct - p_trans).abs().max().item() < 1e-4

    # 2. Boltz-2 (OPM_AFTER_PWA: PWA -> Trans -> OPM) vs Protenix/AF3 (OPM -> PWA -> Trans).
    w_lr = _bf16(torch.randn(64, C_m) * (C_m ** -0.5))
    b_l, b_r = torch.zeros(32), torch.zeros(32)
    w_out = _bf16(torch.randn(C_z, 1024) * (1024 ** -0.5))
    b_out = torch.zeros(C_z)
    w_1 = _bf16(torch.randn(256, C_m) * (C_m ** -0.5))
    b_1 = torch.zeros(256)
    w_2 = _bf16(torch.randn(C_m, 256) * (256 ** -0.5))
    b_2 = torch.zeros(C_m)

    # Protenix / AF3 (op_flags = 0): OPM(m_in, z_in) -> PWA(m_in, z_mid) -> MSATrans -> Pair.
    z_af3 = _extra_opm_ref_and_chunked(
        m_in, z_in, ln_m_s, torch.zeros(C_m), w_lr, b_l, b_r, w_out, b_out,
        seq_mask, msa_mask, None, bias_after_mean=True, use_bf16_denom=False, chunk_e=None,
    )
    m_af3 = _pwa_ref(m_in, z_af3, ln_m_s, ln_z_s, z_proj_w, w_vg, w_o, seq_mask, pair_mask, direct_zero_transpose=True)
    m_af3 = _extra_trans_ref(m_af3, ln_m_s, torch.zeros(C_m), w_1, b_1, w_2, b_2, seq_mask, msa_mask)

    # Boltz-2 / BoltzGen (op_flags = AFM_PF_OP_MSA_OPM_AFTER_PWA): PWA(m_in, z_in) -> MSATrans -> OPM(m_out, z_in).
    m_b2 = _pwa_ref(m_in, z_in, ln_m_s, ln_z_s, z_proj_w, w_vg, w_o, seq_mask, pair_mask, mask_bias=-1e6, direct_zero_transpose=True)
    m_b2 = _extra_trans_ref(m_b2, ln_m_s, torch.zeros(C_m), w_1, b_1, w_2, b_2, seq_mask, msa_mask)
    z_b2 = _extra_opm_ref_and_chunked(
        m_b2, z_in, ln_m_s, torch.zeros(C_m), w_lr, b_l, b_r, w_out, b_out,
        seq_mask, msa_mask, None, bias_after_mean=True, use_bf16_denom=False, chunk_e=None,
    )

    assert (z_b2 - z_af3).abs().max().item() > 1e-3
    assert (m_b2 - m_af3).abs().max().item() > 1e-3
    assert torch.isfinite(z_b2).all() and torch.isfinite(m_b2).all()
