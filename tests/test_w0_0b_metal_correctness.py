# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 0 Track 0B regression tests for native Metal bridge & kernel correctness.

Covers every P0/P1 fix hardened in Track 0B:
  1. Bias-free LayerNorm in pair_swiglu (ln_gamma set, ln_beta=None) across
     fast / simdgroup / generic kernels, plus ln_beta-without-ln_gamma reject.
  2. AFM_METAL_ESMC_NORM_FULL_DIM_LN (norm_kind == 2) applying q_norm_beta /
     k_norm_beta across afm_esmc_attn_fwd_* and afm_esmc_attn_sg64_*.
  3. esmc_attn_sg64 interleaved RoPE (register simd_shuffle_xor, no barrier
     hazard) and register-resident o_mat across multiple K-tiles.
  4. 0 * NaN mask sanitization in triattn_fwd (K, V, pair_bias, gate, all-masked
     rows) and trimul_in_gate (preproj & fused, including write_xnorm=True).
  5. Bridge input validation: TriAttn mixed FP16/BF16 & shape mismatch reject,
     ESM-C simultaneous key_mask_u8 + seq_id_i32 reject, mixed dtype reject.
  6. Partial MPNN decode zero-initialization for unvisited tokens_out/logits_out.
  7. Two-pass LayerNorm precision on shifted-mean (x + 1e4) FP32 inputs across
     pair_swiglu, trimul_in_gate, trimul_out_gate, esmc_attn, and mpnn_decode.
  8. Reusable ESMC FULL_DIM_LN scratch pool across growing/shrinking lengths and
     direct C-ABI checks (HAS_LN_BIAS, dual-mask reject).
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.metal import mps_build


def _has_live_mps() -> bool:
    if not mps_build.is_macos_arm64():
        return False
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def _rel_l2(a, b) -> float:
    import torch

    af = a.detach().float()
    bf = b.detach().float()
    return float((af - bf).norm() / max(float(bf.norm()), 1e-12))


def _cos_sim(a, b) -> float:
    import torch

    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _pair_swiglu_ref_opt_beta(x, ln_gamma, ln_beta, w_gate, w_value, w_down, b_down=None, residual=None, eps=1e-5):
    import torch.nn.functional as F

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
    h = F.silu(F.linear(xf, w_gate.float())) * F.linear(xf, w_value.float())
    out = F.linear(h, w_down.float(), b_down.float() if b_down is not None else None)
    if residual is not None:
        out = out + residual.float()
    return out.to(orig_dt)


def _esmc_attn_ref_full_beta(
    q,
    k,
    v,
    qg,
    kg,
    qb,
    kb,
    key_mask_u8,
    seq_id_i32,
    norm_kind,
    use_rope,
    rope_inter,
    causal,
    rope_base=10000.0,
    eps=1e-5,
):
    import torch
    import torch.nn.functional as F

    orig_dt = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    B, L, H, D = qf.shape
    if norm_kind == mps_dispatch.NORM_HEAD_RMS:
        qf = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps) * qg.float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps) * kg.float()
    elif norm_kind == mps_dispatch.NORM_FULL_DIM_LN:
        qf = F.layer_norm(
            qf.reshape(B, L, H * D),
            (H * D,),
            qg.float(),
            qb.float() if qb is not None else None,
            eps,
        ).reshape(B, L, H, D)
        kf = F.layer_norm(
            kf.reshape(B, L, H * D),
            (H * D,),
            kg.float(),
            kb.float() if kb is not None else None,
            eps,
        ).reshape(B, L, H, D)
    elif norm_kind == mps_dispatch.NORM_HEAD_LN:
        qf = F.layer_norm(qf, (D,), qg.float(), qb.float() if qb is not None else None, eps)
        kf = F.layer_norm(kf, (D,), kg.float(), kb.float() if kb is not None else None, eps)

    if use_rope:
        pos = torch.arange(L, device=q.device, dtype=torch.float32)
        half = D // 2
        idx = torch.arange(half, device=q.device, dtype=torch.float32)
        inv = torch.exp(-math.log(rope_base) * 2.0 * idx / D)
        ang = pos[:, None] * inv[None, :]
        cs = torch.cos(ang)[None, :, None, :]
        sn = torch.sin(ang)[None, :, None, :]
        if not rope_inter:
            q0, q1 = qf[..., :half], qf[..., half:]
            k0, k1 = kf[..., :half], kf[..., half:]
            qf = torch.cat([q0 * cs - q1 * sn, q0 * sn + q1 * cs], dim=-1)
            kf = torch.cat([k0 * cs - k1 * sn, k0 * sn + k1 * cs], dim=-1)
        else:
            q0, q1 = qf[..., 0::2], qf[..., 1::2]
            k0, k1 = kf[..., 0::2], kf[..., 1::2]
            qf = torch.stack([q0 * cs - q1 * sn, q0 * sn + q1 * cs], dim=-1).reshape(B, L, H, D)
            kf = torch.stack([k0 * cs - k1 * sn, k0 * sn + k1 * cs], dim=-1).reshape(B, L, H, D)

    qt = qf.permute(0, 2, 1, 3)
    kt = kf.permute(0, 2, 1, 3)
    vt = vf.permute(0, 2, 1, 3)
    scores = torch.matmul(qt, kt.transpose(-1, -2)) / math.sqrt(D)
    if causal:
        cm = torch.triu(torch.ones(L, L, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(cm[None, None, :, :], float("-inf"))
    if key_mask_u8 is not None:
        scores = scores.masked_fill((key_mask_u8 == 0)[:, None, None, :], float("-inf"))
    if seq_id_i32 is not None:
        valid = (
            (seq_id_i32[:, :, None] >= 0)
            & (seq_id_i32[:, None, :] >= 0)
            & (seq_id_i32[:, :, None] == seq_id_i32[:, None, :])
        )
        scores = scores.masked_fill((~valid)[:, None, :, :], float("-inf"))
    all_m = torch.isinf(scores) & (scores < 0)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(all_m, torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vt).permute(0, 2, 1, 3)
    return out.to(orig_dt)


def _mpnn_ref_partial(
    h_V,
    h_E,
    E_idx,
    h_S,
    decided,
    order,
    weights,
    sample_vocab,
    step_start,
    num_steps,
    msg_scale,
    temp,
    eps=1e-5,
):
    import torch
    import torch.nn.functional as F

    h_V = h_V.clone().float()
    h_S = h_S.clone().float()
    decided = decided.clone()
    B, L, C = h_V.shape
    K = h_E.shape[2]
    w1, b1, w2, b2, w3, b3, ln1_g, ln1_b, wf1, bf1, wf2, bf2, ln2_g, ln2_b, wo, bo, ws = weights
    vocab = wo.shape[0]
    tokens = torch.zeros(B, L, device=h_V.device, dtype=torch.int32)
    logits_all = torch.zeros(B, L, vocab, device=h_V.device, dtype=torch.float32)
    for b in range(B):
        for s in range(step_start, min(L, step_start + num_steps)):
            node = int(order[b, s].item())
            if node < 0 or node >= L:
                continue
            vi = h_V[b, node]
            msg = torch.zeros(C, device=h_V.device, dtype=torch.float32)
            for k in range(K):
                j = int(E_idx[b, node, k].item())
                ek = h_E[b, node, k].float()
                sj = h_S[b, j] if decided[b, j].item() != 0 else torch.zeros(C, device=h_V.device)
                vj = h_V[b, j]
                inp = torch.cat([vi, ek, sj, vj], dim=0)
                h1 = F.gelu(F.linear(inp, w1.float(), b1.float()), approximate="tanh")
                h2 = F.gelu(F.linear(h1, w2.float(), b2.float()), approximate="tanh")
                msg = msg + F.linear(h2, w3.float(), b3.float())
            vm = F.layer_norm(vi + msg_scale * msg, (C,), ln1_g.float(), ln1_b.float(), eps)
            ff = F.linear(F.gelu(F.linear(vm, wf1.float(), bf1.float()), approximate="tanh"), wf2.float(), bf2.float())
            vn = F.layer_norm(vm + ff, (C,), ln2_g.float(), ln2_b.float(), eps)
            h_V[b, node] = vn
            lg = F.linear(vn, wo.float(), bo.float())
            logits_all[b, node] = lg
            tok = int(torch.argmax(lg[:sample_vocab] / temp).item())
            tokens[b, node] = tok
            h_S[b, node] = ws[tok].float()
            decided[b, node] = 1
    return tokens, logits_all, h_V, h_S, decided


requires_live_mps = pytest.mark.skipif(not _has_live_mps(), reason="No live Apple Silicon MPS device")


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(32, 64, 128), (19, 93, 131), (17, 192, 256)])
def test_pair_swiglu_bias_free_layernorm(dtype_name: str, shape: tuple[int, int, int]) -> None:
    import torch

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    M, C, H = shape
    torch.manual_seed(1101)
    # Use a non-zero input mean so skipping LayerNorm would fail dramatically.
    x = torch.randn(M, C, device="mps", dtype=dt) * 0.5 + 3.0
    wg = torch.randn(H, C, device="mps", dtype=dt) * (1.0 / math.sqrt(C))
    wv = torch.randn(H, C, device="mps", dtype=dt) * (1.0 / math.sqrt(C))
    wd = torch.randn(C, H, device="mps", dtype=dt) * (1.0 / math.sqrt(H))
    lg = torch.randn(C, device="mps", dtype=torch.float32) * 0.3 + 1.0

    ext = mps_build.load_metal_mps_ext()
    out = ext.pair_swiglu(x, lg, None, wg, wv, wd, None, None, 1e-5)
    ref = _pair_swiglu_ref_opt_beta(x, lg, None, wg, wv, wd, eps=1e-5)
    out_noln = _pair_swiglu_ref_opt_beta(x, None, None, wg, wv, wd, eps=1e-5)
    torch.mps.synchronize()

    assert torch.isfinite(out).all()
    if dt == torch.float32:
        assert _rel_l2(out, ref) < 1e-4
    else:
        assert _cos_sim(out, ref) >= 0.9995
    # Verify LN was actually applied (not silently dropped).
    assert _rel_l2(out, out_noln) > 0.1

    # ln_beta without ln_gamma must fail explicitly.
    lb = torch.zeros(C, device="mps", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="ln_beta requires ln_gamma"):
        ext.pair_swiglu(x, None, lb, wg, wv, wd, None, None, 1e-5)


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("rope_interleaved", [False, True])
def test_esmc_full_dim_ln_with_beta_and_sg64_rope(dtype_name: str, rope_interleaved: bool) -> None:
    import torch

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    B, L, H, D = 2, 129, 4, 64  # Multi-K-tile (L=129 > 32) hits sg64 for fp16/bf16
    torch.manual_seed(1202)
    q = torch.randn(B, L, H, D, device="mps", dtype=dt) * 0.5
    k = torch.randn(B, L, H, D, device="mps", dtype=dt) * 0.5
    v = torch.randn(B, L, H, D, device="mps", dtype=dt) * 0.5
    qg = torch.randn(H * D, device="mps", dtype=torch.float32) * 0.2 + 1.0
    kg = torch.randn(H * D, device="mps", dtype=torch.float32) * 0.2 + 1.0
    qb = torch.randn(H * D, device="mps", dtype=torch.float32) * 0.7 + 0.3
    kb = torch.randn(H * D, device="mps", dtype=torch.float32) * 0.7 - 0.3
    km = (torch.rand(B, L, device="mps") > 0.15).to(torch.uint8)
    km[:, -5:] = 0
    # Inject NaNs into masked K/V tokens to confirm sanitization in both fwd and sg64.
    k_poison = k.clone()
    v_poison = v.clone()
    k_poison[:, -5:] = float("nan")
    v_poison[:, -5:] = float("nan")

    out, lse = mps_dispatch.esmc_attn(
        q,
        k_poison,
        v_poison,
        q_norm_gamma=qg,
        k_norm_gamma=kg,
        q_norm_beta=qb,
        k_norm_beta=kb,
        key_mask_u8=km,
        norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
        use_rope=True,
        rope_interleaved=rope_interleaved,
        causal=True,
        write_lse=True,
    )
    ref = _esmc_attn_ref_full_beta(
        q, k, v, qg, kg, qb, kb, km, None, mps_dispatch.NORM_FULL_DIM_LN, True, rope_interleaved, True
    )
    ref_no_beta = _esmc_attn_ref_full_beta(
        q, k, v, qg, kg, None, None, km, None, mps_dispatch.NORM_FULL_DIM_LN, True, rope_interleaved, True
    )
    torch.mps.synchronize()

    assert torch.isfinite(out).all()
    if dt == torch.float32:
        assert _rel_l2(out, ref) < 1e-4
    else:
        assert _cos_sim(out, ref) >= 0.9990
    # Confirm beta materially changed the output (was not dropped).
    assert _rel_l2(out, ref_no_beta) > 1e-2
    assert lse.shape == (B, L, H)


@requires_live_mps
def test_esmc_sg64_multi_tile_interleaved_rope_and_scratch_pool_reuse() -> None:
    import torch

    torch.manual_seed(1203)
    for L in (32, 256, 64, 300):
        B, H, D = 1, 4, 64
        q = torch.randn(B, L, H, D, device="mps", dtype=torch.float16) * 0.4
        k = torch.randn(B, L, H, D, device="mps", dtype=torch.float16) * 0.4
        v = torch.randn(B, L, H, D, device="mps", dtype=torch.float16) * 0.4
        qg = torch.ones(H * D, device="mps", dtype=torch.float32)
        kg = torch.ones(H * D, device="mps", dtype=torch.float32)
        qb = torch.randn(H * D, device="mps", dtype=torch.float32) * 0.2
        kb = torch.randn(H * D, device="mps", dtype=torch.float32) * 0.2
        sid = torch.zeros(B, L, device="mps", dtype=torch.int32)
        sid[:, L // 2 :] = 1
        sid[:, 0] = -1  # all-masked query row at index 0

        out, lse = mps_dispatch.esmc_attn(
            q,
            k,
            v,
            q_norm_gamma=qg,
            k_norm_gamma=kg,
            q_norm_beta=qb,
            k_norm_beta=kb,
            seq_id_i32=sid,
            norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
            use_rope=True,
            rope_interleaved=True,
            write_lse=True,
        )
        ref = _esmc_attn_ref_full_beta(
            q, k, v, qg, kg, qb, kb, None, sid, mps_dispatch.NORM_FULL_DIM_LN, True, True, False
        )
        torch.mps.synchronize()
        assert torch.isfinite(out).all()
        assert torch.isneginf(lse[:, 0, :]).all()
        assert float(out[:, 0, :, :].abs().max()) == 0.0
        assert _cos_sim(out, ref) >= 0.9990


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("is_ending", [False, True])
def test_triattn_nan_mask_sanitization(dtype_name: str, is_ending: bool) -> None:
    import torch

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    B, L, H, D = 1, 35, 4, 32
    torch.manual_seed(1301)
    q = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.4
    k = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.4
    v = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.4
    pb = torch.randn(B, L, L, H, device="mps", dtype=dt) * 0.2
    gate = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.5
    m_row = torch.rand(B, L, device="mps") > 0.2
    m_row[:, 0] = False  # Force an all-masked row and col at index 0.
    mask = (m_row[:, :, None] & m_row[:, None, :]).float()

    # Poison every masked position in K and V, all-masked gate rows/cols, and
    # pair_bias strictly on keys masked across ALL fixed rows (starting) or cols (ending).
    k_bad = k.clone()
    v_bad = v.clone()
    pb_bad = pb.clone()
    gate_bad = gate.clone()
    m_bool = mask == 0.0
    pb_key_masked = m_bool.all(dim=2 if is_ending else 1)
    pb_bad_mask = pb_key_masked[:, None, :].expand(B, L, L)
    assert pb_bad_mask.any()
    k_bad[m_bool] = float("nan")
    v_bad[m_bool] = float("nan")
    pb_bad[pb_bad_mask] = float("nan")
    if is_ending:
        gate_bad[:, :, 0] = float("nan")
    else:
        gate_bad[:, 0, :] = float("nan")

    out, lse = mps_dispatch.triattn_fwd(
        q, k_bad, v_bad, pair_bias=pb_bad, mask=mask, gate=gate_bad, is_ending=is_ending, write_lse=True
    )
    # Build clean reference using zeroed masked K/V and globally masked pair_bias keys.
    k_ref = torch.where(m_bool[..., None, None], torch.zeros_like(k), k)
    v_ref = torch.where(m_bool[..., None, None], torch.zeros_like(v), v)
    pb_ref = torch.where(pb_bad_mask[..., None], torch.zeros_like(pb), pb)
    ref = mps_dispatch._triattn_ref(q, k_ref, v_ref, pb_ref, mask, gate, is_ending, False, False, 0.0)
    torch.mps.synchronize()

    assert torch.isfinite(out).all()
    if is_ending:
        assert torch.isneginf(lse[:, :, 0, :]).all()
        assert float(out[:, :, 0, :, :].abs().max()) == 0.0
    else:
        assert torch.isneginf(lse[:, 0, :, :]).all()
        assert float(out[:, 0, :, :, :].abs().max()) == 0.0
    if dt == torch.float32:
        assert _rel_l2(out, ref) < 1e-4
    else:
        assert _cos_sim(out, ref) >= 0.9995


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
def test_trimul_in_nan_mask_sanitization(dtype_name: str) -> None:
    import torch
    import torch.nn.functional as F

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    M, C, Cm = 128, 64, 64
    torch.manual_seed(1401)
    mask = (torch.rand(M, device="mps") > 0.25).float()
    masked = mask == 0.0

    # Preprojected IN_GATE with NaNs in masked entries
    ap = torch.randn(M, Cm, device="mps", dtype=dt)
    gap = torch.randn(M, Cm, device="mps", dtype=dt)
    bp = torch.randn(M, Cm, device="mps", dtype=dt)
    gbp = torch.randn(M, Cm, device="mps", dtype=dt)
    ap_bad, gap_bad, bp_bad, gbp_bad = ap.clone(), gap.clone(), bp.clone(), gbp.clone()
    ap_bad[masked] = float("nan")
    gap_bad[masked] = float("nan")
    bp_bad[masked] = float("nan")
    gbp_bad[masked] = float("nan")
    oa, ob, _ = mps_dispatch.trimul_in_gate(a_proj=ap_bad, ga_proj=gap_bad, b_proj=bp_bad, gb_proj=gbp_bad, mask=mask)
    ra = (ap.float() * torch.sigmoid(gap.float()) * mask.unsqueeze(-1)).to(dt)
    rb = (bp.float() * torch.sigmoid(gbp.float()) * mask.unsqueeze(-1)).to(dt)
    torch.mps.synchronize()
    assert torch.isfinite(oa).all() and torch.isfinite(ob).all()
    assert float(oa[masked].abs().max()) == 0.0
    assert float(ob[masked].abs().max()) == 0.0
    assert _cos_sim(oa, ra) >= 0.9995
    assert _cos_sim(ob, rb) >= 0.9995

    # Fused IN_GATE with NaNs in masked rows of z (both write_xnorm=False and True)
    z = torch.randn(M, C, device="mps", dtype=dt) * 0.5
    z_bad = z.clone()
    z_bad[masked] = float("nan")
    lg = torch.ones(C, device="mps", dtype=torch.float32)
    lb = torch.zeros(C, device="mps", dtype=torch.float32)
    ws = [torch.randn(Cm, C, device="mps", dtype=dt) * (1.0 / math.sqrt(C)) for _ in range(4)]
    bs = [torch.randn(Cm, device="mps", dtype=torch.float32) * 0.1 for _ in range(4)]
    zn = F.layer_norm(z.float(), (C,), lg, lb, 1e-5)
    ra2 = (F.linear(zn, ws[0].float(), bs[0]) * torch.sigmoid(F.linear(zn, ws[1].float(), bs[1])) * mask.unsqueeze(-1)).to(dt)
    rb2 = (F.linear(zn, ws[2].float(), bs[2]) * torch.sigmoid(F.linear(zn, ws[3].float(), bs[3])) * mask.unsqueeze(-1)).to(dt)
    for write_xn in (False, True):
        oa2, ob2, _ = mps_dispatch.trimul_in_gate(
            z=z_bad,
            ln_gamma=lg,
            ln_beta=lb,
            w_a=ws[0],
            b_a=bs[0],
            w_ga=ws[1],
            b_ga=bs[1],
            w_b=ws[2],
            b_b=bs[2],
            w_gb=ws[3],
            b_gb=bs[3],
            mask=mask,
            write_xnorm=write_xn,
        )
        torch.mps.synchronize()
        assert torch.isfinite(oa2).all() and torch.isfinite(ob2).all()
        assert float(oa2[masked].abs().max()) == 0.0
        assert float(ob2[masked].abs().max()) == 0.0
        assert _cos_sim(oa2, ra2) >= 0.9995
        assert _cos_sim(ob2, rb2) >= 0.9995


@requires_live_mps
def test_bridge_input_validation_triattn_and_esmc() -> None:
    import torch

    ext = mps_build.load_metal_mps_ext()

    # TriAttn mixed FP16 / BF16 and shape mismatch rejection
    B, L, H, D = 1, 8, 2, 16
    q16 = torch.randn(B, L, L, H, D, device="mps", dtype=torch.float16)
    kbf = torch.randn(B, L, L, H, D, device="mps", dtype=torch.bfloat16)
    v16 = torch.randn(B, L, L, H, D, device="mps", dtype=torch.float16)
    pb_bf = torch.randn(B, L, L, H, device="mps", dtype=torch.bfloat16)
    gt_bf = torch.randn(B, L, L, H, D, device="mps", dtype=torch.bfloat16)
    k_bad_shape = torch.randn(B, L, L, H, D + 1, device="mps", dtype=torch.float16)
    pb_bad_shape = torch.randn(B, H, L, L, device="mps", dtype=torch.float16)

    with pytest.raises(RuntimeError, match="k dtype must match q dtype"):
        ext.triattn_fwd(q16, kbf, v16, None, None, None, False, False, False, False, 0.0)
    with pytest.raises(RuntimeError, match="v dtype must match q dtype"):
        ext.triattn_fwd(q16, v16, kbf, None, None, None, False, False, False, False, 0.0)
    with pytest.raises(RuntimeError, match="pair_bias dtype must match q dtype"):
        ext.triattn_fwd(q16, v16, v16, pb_bf, None, None, False, False, False, False, 0.0)
    with pytest.raises(RuntimeError, match="gate dtype must match q dtype"):
        ext.triattn_fwd(q16, v16, v16, None, None, gt_bf, False, False, False, False, 0.0)
    with pytest.raises(RuntimeError, match="k shape must match q shape"):
        ext.triattn_fwd(q16, k_bad_shape, v16, None, None, None, False, False, False, False, 0.0)
    with pytest.raises(RuntimeError, match="pair_bias must have shape"):
        ext.triattn_fwd(q16, v16, v16, pb_bad_shape, None, None, False, False, False, False, 0.0)

    # ESM-C dual mask rejection + mixed dtype rejection
    qe = torch.randn(1, 16, 2, 32, device="mps", dtype=torch.float16)
    ke_bf = torch.randn(1, 16, 2, 32, device="mps", dtype=torch.bfloat16)
    km = torch.ones(1, 16, device="mps", dtype=torch.uint8)
    sid = torch.zeros(1, 16, device="mps", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cannot supply both key_mask_u8 and seq_id_i32"):
        ext.esmc_attn(qe, qe, qe, None, None, None, None, km, sid, 0, False, False, False, False, 0.0, 10000.0, 1e-5)
    with pytest.raises(RuntimeError, match="dtypes must match"):
        ext.esmc_attn(qe, ke_bf, qe, None, None, None, None, None, None, 0, False, False, False, False, 0.0, 10000.0, 1e-5)


@requires_live_mps
def test_partial_mpnn_zero_initializes_unvisited_outputs() -> None:
    import torch

    B, L, K, C, FF, vocab = 2, 16, 4, 32, 64, 21
    torch.manual_seed(1501)
    h_V0 = torch.randn(B, L, C, device="mps", dtype=torch.float32) * 0.3
    h_E = torch.randn(B, L, K, C, device="mps", dtype=torch.float32) * 0.3
    E_idx = torch.randint(0, L, (B, L, K), device="mps", dtype=torch.int32)
    h_S0 = torch.zeros(B, L, C, device="mps", dtype=torch.float32)
    dec0 = torch.zeros(B, L, device="mps", dtype=torch.uint8)
    order = torch.stack([torch.randperm(L, dtype=torch.int32) for _ in range(B)]).to("mps")

    s_c = 1.0 / math.sqrt(C)
    w1 = torch.randn(C, 4 * C, device="mps", dtype=torch.float32) * (0.5 * s_c)
    b1 = torch.zeros(C, device="mps", dtype=torch.float32)
    w2 = torch.randn(C, C, device="mps", dtype=torch.float32) * s_c
    b2 = torch.zeros(C, device="mps", dtype=torch.float32)
    w3 = torch.randn(C, C, device="mps", dtype=torch.float32) * s_c
    b3 = torch.zeros(C, device="mps", dtype=torch.float32)
    ln1_g = torch.ones(C, device="mps", dtype=torch.float32)
    ln1_b = torch.zeros(C, device="mps", dtype=torch.float32)
    wf1 = torch.randn(FF, C, device="mps", dtype=torch.float32) * s_c
    bf1 = torch.zeros(FF, device="mps", dtype=torch.float32)
    wf2 = torch.randn(C, FF, device="mps", dtype=torch.float32) * (1.0 / math.sqrt(FF))
    bf2 = torch.zeros(C, device="mps", dtype=torch.float32)
    ln2_g = torch.ones(C, device="mps", dtype=torch.float32)
    ln2_b = torch.zeros(C, device="mps", dtype=torch.float32)
    wo = torch.randn(vocab, C, device="mps", dtype=torch.float32) * s_c
    bo = torch.zeros(vocab, device="mps", dtype=torch.float32)
    ws = torch.randn(vocab, C, device="mps", dtype=torch.float32) * 0.3

    step_start, num_steps = 3, 5
    hv, hs, dec = h_V0.clone(), h_S0.clone(), dec0.clone()
    tok_m, log_m = mps_dispatch.mpnn_decode(
        hv, h_E, E_idx, hs, dec, order,
        w1, b1, w2, b2, w3, b3, ln1_g, ln1_b,
        wf1, bf1, wf2, bf2, ln2_g, ln2_b, wo, bo,
        w_s=ws, sample_vocab=20, step_start=step_start, num_steps=num_steps,
        write_logits=True, msg_scale=1.0 / 30.0, temp=1.0,
    )
    tok_r, log_r, _, _, dec_r = _mpnn_ref_partial(
        h_V0, h_E, E_idx, h_S0, dec0, order,
        (w1, b1, w2, b2, w3, b3, ln1_g, ln1_b, wf1, bf1, wf2, bf2, ln2_g, ln2_b, wo, bo, ws),
        20, step_start, num_steps, 1.0 / 30.0, 1.0,
    )
    torch.mps.synchronize()

    unvisited = dec_r == 0
    assert unvisited.any()
    assert (tok_m[unvisited] == 0).all()
    assert float(log_m[unvisited].abs().max()) == 0.0
    assert (tok_m == tok_r).all()
    assert _rel_l2(log_m, log_r) < 1e-4


@requires_live_mps
def test_two_pass_layernorm_shifted_mean_1e4_precision() -> None:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(1601)
    shift = 1.0e4

    # 1. pair_swiglu (fast C=64, sg C=93, gen C=192)
    for M, C, H in ((32, 64, 128), (16, 93, 128), (8, 192, 256)):
        x = torch.randn(M, C, device="mps", dtype=torch.float32) + shift
        wg = torch.randn(H, C, device="mps", dtype=torch.float32) * (1.0 / math.sqrt(C))
        wv = torch.randn(H, C, device="mps", dtype=torch.float32) * (1.0 / math.sqrt(C))
        wd = torch.randn(C, H, device="mps", dtype=torch.float32) * (1.0 / math.sqrt(H))
        lg = torch.ones(C, device="mps", dtype=torch.float32)
        lb = torch.zeros(C, device="mps", dtype=torch.float32)
        out = mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb, eps=1e-5)
        ref = _pair_swiglu_ref_opt_beta(x, lg, lb, wg, wv, wd, eps=1e-5)
        torch.mps.synchronize()
        assert torch.isfinite(out).all()
        assert _rel_l2(out, ref) < 2.5e-3, f"pair_swiglu shifted LN failed for C={C}"

    # 2. trimul_in_gate fused + trimul_out_gate preproj & fused
    M, C, Cm = 32, 64, 64
    z = torch.randn(M, C, device="mps", dtype=torch.float32) + shift
    lg = torch.ones(C, device="mps", dtype=torch.float32)
    lb = torch.zeros(C, device="mps", dtype=torch.float32)
    ws = [torch.randn(Cm, C, device="mps", dtype=torch.float32) * (1.0 / math.sqrt(C)) for _ in range(4)]
    _, _, xn = mps_dispatch.trimul_in_gate(
        z=z, ln_gamma=lg, ln_beta=lb,
        w_a=ws[0], w_ga=ws[1], w_b=ws[2], w_gb=ws[3],
        write_xnorm=True, eps=1e-5,
    )
    zn = F.layer_norm(z, (C,), lg, lb, 1e-5)
    torch.mps.synchronize()
    assert _rel_l2(xn, zn) < 1e-3

    go = torch.zeros(M, Cm, device="mps", dtype=torch.float32)
    out_pre = mps_dispatch.trimul_out_gate(z, lg, lb, go, eps=1e-5)
    ref_pre = zn * 0.5
    wo = torch.randn(C, Cm, device="mps", dtype=torch.float32) * (1.0 / math.sqrt(Cm))
    out_f = mps_dispatch.trimul_out_gate(z, lg, lb, go, w_out=wo, eps=1e-5)
    ref_f = F.linear(zn, wo) * 0.5
    torch.mps.synchronize()
    assert _rel_l2(out_pre, ref_pre) < 1e-3
    assert _rel_l2(out_f, ref_f) < 1e-3

    # 3. esmc_attn FULL_DIM_LN & HEAD_LN (D=64)
    B, L, H, D = 1, 32, 4, 64
    q = torch.randn(B, L, H, D, device="mps", dtype=torch.float32) + shift
    k = torch.randn(B, L, H, D, device="mps", dtype=torch.float32) + shift
    v = torch.randn(B, L, H, D, device="mps", dtype=torch.float32)
    for norm_kind, nw in (
        (mps_dispatch.NORM_FULL_DIM_LN, H * D),
        (mps_dispatch.NORM_HEAD_LN, D),
    ):
        g = torch.ones(nw, device="mps", dtype=torch.float32)
        b = torch.zeros(nw, device="mps", dtype=torch.float32)
        out_e, _ = mps_dispatch.esmc_attn(
            q, k, v, q_norm_gamma=g, k_norm_gamma=g, q_norm_beta=b, k_norm_beta=b, norm_kind=norm_kind
        )
        ref_e = _esmc_attn_ref_full_beta(q, k, v, g, g, b, b, None, None, norm_kind, False, False, False)
        torch.mps.synchronize()
        assert torch.isfinite(out_e).all()
        assert _rel_l2(out_e, ref_e) < 1e-3

    # 4. mpnn_decode LN1/LN2 on shifted h_V
    Bm, Lm, Km, Cm, FFm, Vm = 1, 4, 2, 32, 64, 21
    h_V0 = torch.randn(Bm, Lm, Cm, device="mps", dtype=torch.float32) + shift
    h_E = torch.randn(Bm, Lm, Km, Cm, device="mps", dtype=torch.float32) * 0.1
    E_idx = torch.randint(0, Lm, (Bm, Lm, Km), device="mps", dtype=torch.int32)
    h_S0 = torch.zeros(Bm, Lm, Cm, device="mps", dtype=torch.float32)
    dec0 = torch.zeros(Bm, Lm, device="mps", dtype=torch.uint8)
    order = torch.arange(Lm, device="mps", dtype=torch.int32).unsqueeze(0)
    s_c = 1.0 / math.sqrt(Cm)
    w1 = torch.randn(Cm, 4 * Cm, device="mps", dtype=torch.float32) * (0.01 * s_c)
    b1 = torch.zeros(Cm, device="mps", dtype=torch.float32)
    w2 = torch.randn(Cm, Cm, device="mps", dtype=torch.float32) * (0.01 * s_c)
    b2 = torch.zeros(Cm, device="mps", dtype=torch.float32)
    w3 = torch.randn(Cm, Cm, device="mps", dtype=torch.float32) * (0.01 * s_c)
    b3 = torch.zeros(Cm, device="mps", dtype=torch.float32)
    lng = torch.ones(Cm, device="mps", dtype=torch.float32)
    lnb = torch.zeros(Cm, device="mps", dtype=torch.float32)
    wf1 = torch.randn(FFm, Cm, device="mps", dtype=torch.float32) * s_c
    bf1 = torch.zeros(FFm, device="mps", dtype=torch.float32)
    wf2 = torch.randn(Cm, FFm, device="mps", dtype=torch.float32) * (1.0 / math.sqrt(FFm))
    bf2 = torch.zeros(Cm, device="mps", dtype=torch.float32)
    wo = torch.randn(Vm, Cm, device="mps", dtype=torch.float32) * s_c
    bo = torch.zeros(Vm, device="mps", dtype=torch.float32)
    ws_m = torch.randn(Vm, Cm, device="mps", dtype=torch.float32) * 0.1
    hv, hs, dec = h_V0.clone(), h_S0.clone(), dec0.clone()
    _, log_m = mps_dispatch.mpnn_decode(
        hv, h_E, E_idx, hs, dec, order,
        w1, b1, w2, b2, w3, b3, lng, lnb,
        wf1, bf1, wf2, bf2, lng, lnb, wo, bo,
        w_s=ws_m, sample_vocab=20, step_start=0, num_steps=Lm, write_logits=True,
    )
    _, log_r, _, _, _ = _mpnn_ref_partial(
        h_V0, h_E, E_idx, h_S0, dec0, order,
        (w1, b1, w2, b2, w3, b3, lng, lnb, wf1, bf1, wf2, bf2, lng, lnb, wo, bo, ws_m),
        20, 0, Lm, 1.0 / 30.0, 1.0,
    )
    torch.mps.synchronize()
    assert _rel_l2(log_m, log_r) < 1e-2


@requires_live_mps
def test_c_abi_psw_ln_bias_and_esmc_dual_mask_reject() -> None:
    res = mps_build.build_metal_mps_backend(werror=True)
    with tempfile.TemporaryDirectory() as td:
        mm_src = Path(td) / "w0_0b_abi.mm"
        mm_bin = Path(td) / "w0_0b_abi"
        mm_src.write_text(
            r"""
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include "afm_metal_v1.h"

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    assert(dev != nil);
    assert(afm_metal_init_v1((__bridge void*)dev, nullptr, nullptr) == AFM_METAL_OK);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLBuffer> ok = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];

    // HAS_LN_BIAS without HAS_LN must be rejected.
    AfmMetalPairSwigluDescV1 pd{};
    pd.struct_bytes = sizeof(pd);
    pd.version = AFM_METAL_VERSION;
    pd.dtype = AFM_METAL_DTYPE_FP32;
    pd.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS;
    pd.M = 1u; pd.C = 4u; pd.H = 4u; pd.eps = 1e-5f;
    pd.x = AfmMetalSpanV1{(__bridge void*)ok, 0u, 16u};
    pd.ln_beta = AfmMetalSpanV1{(__bridge void*)ok, 0u, 16u};
    pd.w_gate = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    pd.w_value = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    pd.w_down = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    pd.out = AfmMetalSpanV1{(__bridge void*)ok, 0u, 16u};
    assert(afm_metal_pair_swiglu_v1((__bridge void*)enc, &pd) == AFM_METAL_ERR_INVALID_ARG);

    // HAS_LN with NULL ln_beta succeeds (bias-free LN).
    pd.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN;
    pd.ln_gamma = AfmMetalSpanV1{(__bridge void*)ok, 0u, 16u};
    pd.ln_beta = AfmMetalSpanV1{nullptr, 0u, 0u};
    assert(afm_metal_pair_swiglu_v1((__bridge void*)enc, &pd) == AFM_METAL_OK);

    // ESM-C combining HAS_KEY_MASK_U8 and HAS_SEQ_ID_I32 must be rejected.
    AfmMetalEsmcAttnDescV1 ed{};
    ed.struct_bytes = sizeof(ed);
    ed.version = AFM_METAL_VERSION;
    ed.dtype = AFM_METAL_DTYPE_FP32;
    ed.flags = AFM_METAL_ESMC_FLAG_HAS_KEY_MASK_U8 | AFM_METAL_ESMC_FLAG_HAS_SEQ_ID_I32;
    ed.B = 1u; ed.L = 4u; ed.H = 1u; ed.D = 4u;
    ed.q = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    ed.k = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    ed.v = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    ed.mask_or_seqid = AfmMetalSpanV1{(__bridge void*)ok, 0u, 16u};
    ed.out = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    assert(afm_metal_esmc_attn_v1((__bridge void*)enc, &ed) == AFM_METAL_ERR_INVALID_ARG);

    [enc endEncoding];
    std::puts("W0_0B_ABI_OK");
  }
  return 0;
}
""",
            encoding="utf-8",
        )
        c_res = subprocess.run(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                f"-I{REPO_ROOT / 'csrc/metal_core'}",
                str(mm_src), str(res.core_dylib),
                f"-Wl,-rpath,{res.core_dylib.parent}",
                "-framework", "Metal", "-framework", "Foundation",
                "-o", str(mm_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert c_res.returncode == 0, f"w0_0b_abi compile failed:\n{c_res.stderr}"
        r_run = subprocess.run([str(mm_bin)], capture_output=True, text=True, check=False)
        assert r_run.returncode == 0 and "W0_0B_ABI_OK" in r_run.stdout, r_run.stderr
