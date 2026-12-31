# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Track W16-C2 tests: Native Apple Silicon Metal backend for PyTorch MPS.

Covers:
  1. Lazy-import hygiene (zero eager torch/jax/numpy imports on import).
  2. Strict C99 ABI header check (sizeof(AfmMetalSpanV1) == 24, version == 1).
  3. Fail-open behavior (non-macOS simulation, AFM_DISABLE=1, AFM_MPS_EXPERIMENTAL).
  4. Live Apple Silicon M5 Max build (-Wall -Wextra -Werror), memory governor,
     all 6 ops (BF16/FP16/FP32 + strict IEEE-FP32 Flash-IPA), odd-L tails
     (L=127, 233), non-zero storage offsets (including unaligned 10B/20B slices
     and 2D tensor[3:, 5:]), consecutive multi-op command-buffer ordering with
     zero syncs, autograd backward checks, and live speedup benchmarks vs warm
     stock PyTorch MPS.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import time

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


def _cos_sim(a, b) -> float:
    import torch

    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _rel_l2(a, b) -> float:
    import torch

    af = a.detach().float()
    bf = b.detach().float()
    return float((af - bf).norm() / max(float(bf.norm()), 1e-12))


def _random_so3(batch: int, n: int, seed: int, device: str):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    m = torch.randn(batch, n, 3, 3, generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(m)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    sign = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
    q = q * sign.unsqueeze(-2)
    det = torch.linalg.det(q)
    neg = det < 0
    if neg.any():
        q[neg, :, 0] = -q[neg, :, 0]
    return q.to(device).contiguous()


# ---------------------------------------------------------------------------
# 1. Pure CPU / Import Hygiene / ABI Header / Fail-Open Checks
# ---------------------------------------------------------------------------


def test_zero_eager_accelerator_imports() -> None:
    code = r"""
import sys

class Blocker:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split('.')[0]
        if top in ('torch', 'jax', 'numpy', 'metaljax'):
            raise AssertionError(f'Forbidden eager import: {fullname}')
        return None

sys.meta_path.insert(0, Blocker())
import ariax_formers.metal.mps_build as mb
import ariax_formers.metal._mps_dispatch as md
assert mb.AFM_METAL_ABI_VERSION == 1
assert md.NORM_FULL_DIM_LN == 2
assert 'torch' not in sys.modules
assert 'jax' not in sys.modules
assert 'numpy' not in sys.modules
print('OK')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PY_ROOT)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip() == "OK"


def test_c99_abi_header_compiles_cleanly() -> None:
    header = REPO_ROOT / "csrc" / "metal_core" / "afm_metal_v1.h"
    assert header.is_file()
    code = f"""
#include <stdio.h>
#include "{header}"
int main(void) {{
    if (AFM_METAL_VERSION != 1u) return 1;
    if (sizeof(AfmMetalSpanV1) != 24u) return 2;
    if (sizeof(AfmMetalMemoryInfoV1) != 48u) return 3;
    return 0;
}}
"""
    proc = subprocess.run(
        ["clang", "-x", "c", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-"],
        input=code,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C99 compile error:\n{proc.stderr}"


def test_non_macos_and_disable_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mps_build, "is_macos_arm64", lambda: False)
    assert not mps_dispatch.is_mps_native_available(auto_build=False)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL", raising=False)
    # Default-ON on Apple Silicon unless explicitly opted out.
    assert mps_dispatch.mps_enabled() is True
    assert mps_dispatch.mps_experimental_enabled() is True
    monkeypatch.setenv("AFM_DISABLE", "1")
    assert not mps_dispatch.mps_enabled(default=True)
    assert not mps_dispatch.mps_experimental_enabled(default=True)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "1")
    assert mps_dispatch.mps_experimental_enabled(default=False)
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "0")
    assert not mps_dispatch.mps_experimental_enabled(default=True)
    assert not mps_dispatch.mps_enabled()
    # Canonical AFM_MPS takes precedence over legacy AFM_MPS_EXPERIMENTAL.
    monkeypatch.setenv("AFM_MPS", "1")
    assert mps_dispatch.mps_enabled() is True
    monkeypatch.setenv("AFM_MPS", "0")
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "1")
    assert mps_dispatch.mps_enabled() is False
    assert mps_dispatch.mps_experimental_enabled() is False


# ---------------------------------------------------------------------------
# 2. Live Apple Silicon MPS Build, Memory Governor & All 6 Ops
# ---------------------------------------------------------------------------

requires_live_mps = pytest.mark.skipif(not _has_live_mps(), reason="No live Apple Silicon MPS device")


@requires_live_mps
def test_live_build_abi_and_memory_governor() -> None:
    res = mps_build.build_metal_mps_backend(werror=True)
    assert res.core_dylib.is_file()
    assert res.torch_ext.is_file()
    assert res.kernel_source.is_file()
    assert res.shader_mode in {"metallib", "source"}

    ext = mps_build.load_metal_mps_ext()
    assert ext.api_version() == 1
    assert ext.shader_mode() in {"metallib", "source"}

    mem = mps_dispatch.query_unified_memory()
    assert mem["has_unified_memory"] is True
    assert mem["recommended_max_working_set_bytes"] > 0
    assert mem["max_buffer_length_bytes"] > 0

    fit_ok = mps_dispatch.check_memory_fit(1024 * 1024)
    assert fit_ok["fits"] is True
    assert fit_ok["status"] == 0

    huge = mem["recommended_max_working_set_bytes"] * 8
    fit_refuse = mps_dispatch.check_memory_fit(huge)
    assert fit_refuse["fits"] is False
    assert fit_refuse["recommend_chunked"] is True
    assert fit_refuse["status"] == 5  # AFM_METAL_ERR_OOM_PREFLIGHT

    print(
        f"\n[W16-C2 Build] mode={res.shader_mode} rec_max={mem['recommended_max_working_set_bytes']/1e9:.2f} GB "
        f"cur_alloc={mem['current_allocated_bytes']/1e6:.2f} MB digest={res.digest}"
    )


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(127, 93, 211), (256, 128, 512), (37, 192, 384)])
def test_op1_pair_swiglu_parity(dtype_name: str, shape: tuple[int, int, int]) -> None:
    import torch

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    M, C, H = shape
    torch.manual_seed(101)
    x = torch.randn(M, C, device="mps", dtype=dt) * 0.5
    wg = torch.randn(H, C, device="mps", dtype=dt) * (1.0 / math.sqrt(C))
    wv = torch.randn(H, C, device="mps", dtype=dt) * (1.0 / math.sqrt(C))
    wd = torch.randn(C, H, device="mps", dtype=dt) * (1.0 / math.sqrt(H))
    lg = torch.randn(C, device="mps", dtype=torch.float32) * 0.2 + 1.0
    lb = torch.randn(C, device="mps", dtype=torch.float32) * 0.1
    bd = torch.randn(C, device="mps", dtype=torch.float32) * 0.1
    res = torch.randn(M, C, device="mps", dtype=dt) * 0.2

    out = mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb, b_down=bd, residual=res, eps=1e-5)
    ref = mps_dispatch._pair_swiglu_ref(x, lg, lb, wg, wv, wd, bd, res, 1e-5)
    torch.mps.synchronize()
    assert out.dtype == dt
    if dt == torch.float32:
        assert _rel_l2(out, ref) < 1e-4
    else:
        assert _cos_sim(out, ref) >= 0.9995


@requires_live_mps
def test_op1_pair_swiglu_autograd() -> None:
    import torch

    torch.manual_seed(7)
    x = (torch.randn(16, 32, device="mps", dtype=torch.float32) * 0.3).requires_grad_(True)
    wg = (torch.randn(64, 32, device="mps", dtype=torch.float32) * 0.1).requires_grad_(True)
    wv = (torch.randn(64, 32, device="mps", dtype=torch.float32) * 0.1).requires_grad_(True)
    wd = (torch.randn(32, 64, device="mps", dtype=torch.float32) * 0.1).requires_grad_(True)
    lg = torch.ones(32, device="mps", dtype=torch.float32, requires_grad=True)
    lb = torch.zeros(32, device="mps", dtype=torch.float32, requires_grad=True)

    y = mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb)
    g = torch.randn_like(y)
    y.backward(g)
    grads_nat = [t.grad.clone() for t in (x, wg, wv, wd, lg, lb)]
    for t in (x, wg, wv, wd, lg, lb):
        t.grad = None

    yr = mps_dispatch._pair_swiglu_ref(x, lg, lb, wg, wv, wd, None, None, 1e-5)
    yr.backward(g)
    for gn, gr in zip(grads_nat, (x.grad, wg.grad, wv.grad, wd.grad, lg.grad, lb.grad)):
        assert _rel_l2(gn, gr) < 1e-4


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("is_ending", [False, True])
@pytest.mark.parametrize("L", [37, 127])
def test_op2_triattn_fwd_parity(dtype_name: str, is_ending: bool, L: int) -> None:
    import torch

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    B, H, D = 1, 4, 32
    torch.manual_seed(202)
    q = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.5
    k = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.5
    v = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.5
    pb = torch.randn(B, L, L, H, device="mps", dtype=dt) * 0.3
    mask = (torch.rand(B, L, L, device="mps") > 0.1).float()
    # Force an all-masked row/col to verify zero NaN handling
    if is_ending:
        mask[:, :, 0] = 0.0
    else:
        mask[:, 0, :] = 0.0
    gate = torch.randn(B, L, L, H, D, device="mps", dtype=dt) * 0.5

    out, lse = mps_dispatch.triattn_fwd(
        q, k, v, pair_bias=pb, mask=mask, gate=gate, is_ending=is_ending, write_lse=True
    )
    ref = mps_dispatch._triattn_ref(q, k, v, pb, mask, gate, is_ending, False, False, 0.0)
    torch.mps.synchronize()
    assert not torch.isnan(out).any()
    if dt == torch.float32:
        assert _rel_l2(out, ref) < 1e-4
    else:
        assert _cos_sim(out, ref) >= 0.9995
    assert lse.shape == (B, L, L, H)
    # All-masked slice should have -inf LSE and 0 output
    if is_ending:
        assert torch.isneginf(lse[:, :, 0, :]).all()
        assert float(out[:, :, 0, :, :].abs().max()) == 0.0
    else:
        assert torch.isneginf(lse[:, 0, :, :]).all()
        assert float(out[:, 0, :, :, :].abs().max()) == 0.0


@requires_live_mps
def test_op2_triattn_bias_variants_and_h8_d64() -> None:
    import torch

    B, L, H, D = 1, 29, 8, 64
    torch.manual_seed(209)
    q = torch.randn(B, L, L, H, D, device="mps", dtype=torch.float32) * 0.4
    k = torch.randn(B, L, L, H, D, device="mps", dtype=torch.float32) * 0.4
    v = torch.randn(B, L, L, H, D, device="mps", dtype=torch.float32) * 0.4
    pb_bhlh = torch.randn(B, H, L, L, device="mps", dtype=torch.float32) * 0.2
    out, _ = mps_dispatch.triattn_fwd(
        q, k, v, pair_bias=pb_bhlh, is_ending=True, bias_bhlh=True, bias_transpose=True
    )
    ref = mps_dispatch._triattn_ref(q, k, v, pb_bhlh, None, None, True, True, True, 0.0)
    assert _rel_l2(out, ref) < 1e-4


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
def test_op3_trimul_gate_all_modes(dtype_name: str) -> None:
    import torch
    import torch.nn.functional as F

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    M, C, Cm = 233, 64, 96
    torch.manual_seed(303)
    mask = (torch.rand(M, device="mps") > 0.1).float()

    # Preprojected IN_GATE
    ap = torch.randn(M, Cm, device="mps", dtype=dt)
    gap = torch.randn(M, Cm, device="mps", dtype=dt)
    bp = torch.randn(M, Cm, device="mps", dtype=dt)
    gbp = torch.randn(M, Cm, device="mps", dtype=dt)
    oa, ob, _ = mps_dispatch.trimul_in_gate(a_proj=ap, ga_proj=gap, b_proj=bp, gb_proj=gbp, mask=mask)
    ra = (ap.float() * torch.sigmoid(gap.float()) * mask.unsqueeze(-1)).to(dt)
    rb = (bp.float() * torch.sigmoid(gbp.float()) * mask.unsqueeze(-1)).to(dt)
    assert _cos_sim(oa, ra) >= 0.9995
    assert _cos_sim(ob, rb) >= 0.9995

    # Full fused IN_GATE
    z = torch.randn(M, C, device="mps", dtype=dt) * 0.5
    lg = torch.randn(C, device="mps", dtype=torch.float32) * 0.2 + 1.0
    lb = torch.randn(C, device="mps", dtype=torch.float32) * 0.1
    ws = [torch.randn(Cm, C, device="mps", dtype=dt) * (1.0 / math.sqrt(C)) for _ in range(4)]
    bs = [torch.randn(Cm, device="mps", dtype=torch.float32) * 0.1 for _ in range(4)]
    oa2, ob2, xn = mps_dispatch.trimul_in_gate(
        z=z, ln_gamma=lg, ln_beta=lb,
        w_a=ws[0], b_a=bs[0], w_ga=ws[1], b_ga=bs[1],
        w_b=ws[2], b_b=bs[2], w_gb=ws[3], b_gb=bs[3],
        mask=mask, write_xnorm=True,
    )
    zn = F.layer_norm(z.float(), (C,), lg, lb, 1e-5)
    ra2 = (F.linear(zn, ws[0].float(), bs[0]) * torch.sigmoid(F.linear(zn, ws[1].float(), bs[1])) * mask.unsqueeze(-1)).to(dt)
    rb2 = (F.linear(zn, ws[2].float(), bs[2]) * torch.sigmoid(F.linear(zn, ws[3].float(), bs[3])) * mask.unsqueeze(-1)).to(dt)
    assert _cos_sim(xn, zn.to(dt)) >= 0.9995
    assert _cos_sim(oa2, ra2) >= 0.9995
    assert _cos_sim(ob2, rb2) >= 0.9995

    # Preprojected OUT_GATE
    cin = torch.randn(M, Cm, device="mps", dtype=dt)
    lgm = torch.randn(Cm, device="mps", dtype=torch.float32) * 0.2 + 1.0
    lbm = torch.randn(Cm, device="mps", dtype=torch.float32) * 0.1
    go_m = torch.randn(M, Cm, device="mps", dtype=dt)
    res_m = torch.randn(M, Cm, device="mps", dtype=dt)
    out_pre = mps_dispatch.trimul_out_gate(cin, lgm, lbm, go_m, residual=res_m)
    ref_pre = (F.layer_norm(cin.float(), (Cm,), lgm, lbm, 1e-5) * torch.sigmoid(go_m.float()) + res_m.float()).to(dt)
    assert _cos_sim(out_pre, ref_pre) >= 0.9995

    # Full fused OUT_GATE
    wo = torch.randn(C, Cm, device="mps", dtype=dt) * (1.0 / math.sqrt(Cm))
    bo = torch.randn(C, device="mps", dtype=torch.float32) * 0.1
    go_c = torch.randn(M, C, device="mps", dtype=dt)
    res_c = torch.randn(M, C, device="mps", dtype=dt)
    out_f = mps_dispatch.trimul_out_gate(cin, lgm, lbm, go_c, w_out=wo, b_out=bo, residual=res_c)
    cn = F.layer_norm(cin.float(), (Cm,), lgm, lbm, 1e-5)
    ref_f = (F.linear(cn, wo.float(), bo) * torch.sigmoid(go_c.float()) + res_c.float()).to(dt)
    assert _cos_sim(out_f, ref_f) >= 0.9995


def _esmc_attn_ref(q, k, v, qg, kg, qb, kb, key_mask_u8, seq_id_i32, norm_kind, use_rope, rope_inter, causal, rope_base=10000.0, eps=1e-5):
    import torch
    import torch.nn.functional as F

    orig_dt = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    B, L, H, D = qf.shape
    if norm_kind == mps_dispatch.NORM_HEAD_RMS:
        qf = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps) * qg.float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps) * kg.float()
    elif norm_kind == mps_dispatch.NORM_FULL_DIM_LN:
        qf = F.layer_norm(qf.reshape(B, L, H * D), (H * D,), qg.float(), None, eps).reshape(B, L, H, D)
        kf = F.layer_norm(kf.reshape(B, L, H * D), (H * D,), kg.float(), None, eps).reshape(B, L, H, D)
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
        valid = (seq_id_i32[:, :, None] >= 0) & (seq_id_i32[:, None, :] >= 0) & (seq_id_i32[:, :, None] == seq_id_i32[:, None, :])
        scores = scores.masked_fill((~valid)[:, None, :, :], float("-inf"))
    all_m = torch.isinf(scores) & (scores < 0)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(all_m, torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vt).permute(0, 2, 1, 3)
    return out.to(orig_dt)


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("norm_kind", [mps_dispatch.NORM_HEAD_RMS, mps_dispatch.NORM_FULL_DIM_LN, mps_dispatch.NORM_HEAD_LN])
def test_op4_esmc_attn_parity(dtype_name: str, norm_kind: int) -> None:
    import torch

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    B, L, H, D = 2, 127, 6, 64
    torch.manual_seed(404)
    q = torch.randn(B, L, H, D, device="mps", dtype=dt) * 0.5
    k = torch.randn(B, L, H, D, device="mps", dtype=dt) * 0.5
    v = torch.randn(B, L, H, D, device="mps", dtype=dt) * 0.5
    nw = H * D if norm_kind == mps_dispatch.NORM_FULL_DIM_LN else D
    qg = torch.randn(nw, device="mps", dtype=torch.float32) * 0.2 + 1.0
    kg = torch.randn(nw, device="mps", dtype=torch.float32) * 0.2 + 1.0
    qb = torch.randn(D, device="mps", dtype=torch.float32) * 0.1 if norm_kind == mps_dispatch.NORM_HEAD_LN else None
    kb = torch.randn(D, device="mps", dtype=torch.float32) * 0.1 if norm_kind == mps_dispatch.NORM_HEAD_LN else None
    seq_id = torch.zeros(B, L, device="mps", dtype=torch.int32)
    seq_id[:, 40:90] = 1
    seq_id[:, 90:100] = -1  # PAD
    seq_id[:, 100:] = 2

    out, lse = mps_dispatch.esmc_attn(
        q, k, v,
        q_norm_gamma=qg, k_norm_gamma=kg, q_norm_beta=qb, k_norm_beta=kb,
        seq_id_i32=seq_id, norm_kind=norm_kind, use_rope=True, write_lse=True,
    )
    ref = _esmc_attn_ref(q, k, v, qg, kg, qb, kb, None, seq_id, norm_kind, True, False, False)
    torch.mps.synchronize()
    assert not torch.isnan(out).any()
    assert torch.isneginf(lse[:, 90:100, :]).all()
    if dt == torch.float32:
        assert _rel_l2(out, ref) < 1e-4
    else:
        assert _cos_sim(out, ref) >= 0.9995


@requires_live_mps
def test_op4_esmc_attn_keymask_causal_interleaved_d128_l233() -> None:
    import torch

    B, L, H, D = 1, 233, 4, 128
    torch.manual_seed(405)
    q = torch.randn(B, L, H, D, device="mps", dtype=torch.float32) * 0.4
    k = torch.randn(B, L, H, D, device="mps", dtype=torch.float32) * 0.4
    v = torch.randn(B, L, H, D, device="mps", dtype=torch.float32) * 0.4
    km = (torch.rand(B, L, device="mps") > 0.15).to(torch.uint8)
    out, _ = mps_dispatch.esmc_attn(
        q, k, v, key_mask_u8=km, norm_kind=mps_dispatch.NORM_NONE,
        use_rope=True, rope_interleaved=True, causal=True,
    )
    ref = _esmc_attn_ref(q, k, v, None, None, None, None, km, None, mps_dispatch.NORM_NONE, True, True, True)
    assert _rel_l2(out, ref) < 1e-4


def _mpnn_ref(h_V, h_E, E_idx, h_S, decided, order, weights, bias, gumbel, omit_mask, sample_vocab, step_start, num_steps, msg_scale, temp, eps=1e-5):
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
            sc = (lg + bias[b, node].float()) / temp + gumbel[b, node].float()
            sc = sc[:sample_vocab].clone()
            if omit_mask is not None:
                sc[omit_mask[:sample_vocab] != 0] = float("-inf")
            tok = int(torch.argmax(sc).item())
            tokens[b, node] = tok
            h_S[b, node] = ws[tok].float()
            decided[b, node] = 1
    return tokens, logits_all, h_V, h_S, decided


@requires_live_mps
@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_op5_mpnn_full_L_step_single_cmdbuf(dtype_name: str) -> None:
    import torch

    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    B, L, K, C, FF, vocab = 2, 24, 8, 64, 256, 21
    torch.manual_seed(505)
    h_V0 = torch.randn(B, L, C, device="mps", dtype=torch.float32) * 0.3
    h_E = torch.randn(B, L, K, C, device="mps", dtype=dt) * 0.3
    E_idx = torch.randint(0, L, (B, L, K), device="mps", dtype=torch.int32)
    h_S0 = torch.zeros(B, L, C, device="mps", dtype=torch.float32)
    dec0 = torch.zeros(B, L, device="mps", dtype=torch.uint8)
    order = torch.stack([torch.randperm(L, dtype=torch.int32) for _ in range(B)]).to("mps")

    s_c = 1.0 / math.sqrt(C)
    w1 = torch.randn(C, 4 * C, device="mps", dtype=dt) * (0.5 * s_c)
    b1 = torch.randn(C, device="mps", dtype=torch.float32) * 0.05
    w2 = torch.randn(C, C, device="mps", dtype=dt) * s_c
    b2 = torch.randn(C, device="mps", dtype=torch.float32) * 0.05
    w3 = torch.randn(C, C, device="mps", dtype=dt) * s_c
    b3 = torch.randn(C, device="mps", dtype=torch.float32) * 0.05
    ln1_g = torch.ones(C, device="mps", dtype=torch.float32)
    ln1_b = torch.zeros(C, device="mps", dtype=torch.float32)
    wf1 = torch.randn(FF, C, device="mps", dtype=dt) * s_c
    bf1 = torch.randn(FF, device="mps", dtype=torch.float32) * 0.05
    wf2 = torch.randn(C, FF, device="mps", dtype=dt) * (1.0 / math.sqrt(FF))
    bf2 = torch.randn(C, device="mps", dtype=torch.float32) * 0.05
    ln2_g = torch.ones(C, device="mps", dtype=torch.float32)
    ln2_b = torch.zeros(C, device="mps", dtype=torch.float32)
    wo = torch.randn(vocab, C, device="mps", dtype=dt) * s_c
    bo = torch.randn(vocab, device="mps", dtype=torch.float32) * 0.1
    ws = torch.randn(vocab, C, device="mps", dtype=dt) * 0.3
    bias = torch.randn(B, L, vocab, device="mps", dtype=torch.float32) * 0.1
    gumbel = -torch.log(-torch.log(torch.rand(B, L, vocab, device="mps").clamp(1e-5, 1.0 - 1e-5)))
    omit = torch.zeros(vocab, device="mps", dtype=torch.uint8)
    omit[2] = 1  # omit Cys

    hv = h_V0.clone()
    hs = h_S0.clone()
    dec = dec0.clone()
    tok_m, log_m = mps_dispatch.mpnn_decode(
        hv, h_E, E_idx, hs, dec, order,
        w1, b1, w2, b2, w3, b3, ln1_g, ln1_b,
        wf1, bf1, wf2, bf2, ln2_g, ln2_b, wo, bo,
        w_s=ws, bias=bias, gumbel=gumbel, omit_mask=omit,
        sample_vocab=20, step_start=0, num_steps=L,
        msg_scale=1.0 / 30.0, temp=0.5,
    )
    tok_r, log_r, hv_r, hs_r, dec_r = _mpnn_ref(
        h_V0, h_E, E_idx, h_S0, dec0, order,
        (w1, b1, w2, b2, w3, b3, ln1_g, ln1_b, wf1, bf1, wf2, bf2, ln2_g, ln2_b, wo, bo, ws),
        bias, gumbel, omit, 20, 0, L, 1.0 / 30.0, 0.5,
    )
    torch.mps.synchronize()
    assert (dec == dec_r).all()
    assert (tok_m != 2).all()
    agree = float((tok_m == tok_r).float().mean().item())
    assert _cos_sim(log_m, log_r) >= 0.9999
    assert agree == 1.0, f"token agreement {agree:.4f} < 1.0000"


def _ipa_ref(qs, ks, vs, qp, kp, vp, rot, trans, hw, pb, z, mask, raw_hw=False, no_pair_scale=False, norm_eps=1e-8):
    import torch
    import torch.nn.functional as F

    B, N, H, C_h = qs.shape
    N_qp = qp.shape[3] if qp is not None else 0
    has_bias = pb is not None
    w_l = 1.0 if no_pair_scale else (math.sqrt(1.0 / 3.0) if has_bias else math.sqrt(1.0 / 2.0))
    s_sc = w_l / math.sqrt(C_h)
    s_pt = (w_l * math.sqrt(2.0 / (9.0 * N_qp))) if N_qp > 0 else 0.0
    s_pr = w_l if has_bias else 0.0
    gamma = F.softplus(hw) if raw_hw else hw

    # a[b, h, i, j]
    sc = s_sc * torch.einsum("bihc,bjhc->bhij", qs, ks)
    if has_bias:
        sc = sc + s_pr * pb.permute(0, 3, 1, 2)
    if N_qp > 0:
        qg = torch.einsum("birc,bihpc->bihpr", rot, qp) + trans[:, :, None, None, :]
        kg = torch.einsum("bjrc,bjhpc->bjhpr", rot, kp) + trans[:, :, None, None, :]
        diff = qg[:, :, None, :, :, :] - kg[:, None, :, :, :, :]
        dist2 = (diff * diff).sum(dim=(-1, -2)).permute(0, 3, 1, 2)
        sc = sc - 0.5 * s_pt * gamma[None, :, None, None] * dist2
    if mask is not None:
        m2 = (mask[:, :, None] != 0.0) & (mask[:, None, :] != 0.0)
        sc = sc.masked_fill(~m2[:, None, :, :], float("-inf"))
    all_m = torch.isinf(sc) & (sc < 0)
    lse = torch.logsumexp(sc, dim=-1).permute(0, 2, 1)
    p = torch.softmax(sc, dim=-1)
    p = torch.where(all_m, torch.zeros_like(p), p)
    out_s = torch.einsum("bhij,bjhc->bihc", p, vs)
    vg = torch.einsum("bjrc,bjhpc->bjhpr", rot, vp) + trans[:, :, None, None, :]
    out_g = torch.einsum("bhij,bjhpr->bihpr", p, vg)
    out_l = torch.einsum("bicr,bihpc->bihpr", rot, out_g - trans[:, :, None, None, :])
    if mask is not None:
        out_l = out_l * (mask[:, :, None, None, None] != 0.0).float()
    out_pn = torch.where(
        (mask[:, :, None, None] != 0.0) if mask is not None else torch.ones(B, N, H, vp.shape[3], device=qs.device, dtype=torch.bool),
        torch.sqrt((out_l * out_l).sum(-1) + norm_eps),
        torch.zeros(B, N, H, vp.shape[3], device=qs.device),
    )
    out_z = torch.einsum("bhij,bijc->bihc", p, z) if z is not None else torch.empty((0,), device=qs.device)
    return out_s, out_l, out_pn, out_z, lse


@requires_live_mps
@pytest.mark.parametrize("pair_mode", [True, False])
@pytest.mark.parametrize("N", [67, 127])
def test_op6_flash_ipa_strict_fp32_parity(pair_mode: bool, N: int) -> None:
    import torch

    B, H, C_h, N_qp, N_vp, C_z = 1, 6, 32, 4, 8, 64
    torch.manual_seed(606)
    qs = torch.randn(B, N, H, C_h, device="mps", dtype=torch.float32) * 0.5
    ks = torch.randn(B, N, H, C_h, device="mps", dtype=torch.float32) * 0.5
    vs = torch.randn(B, N, H, C_h, device="mps", dtype=torch.float32) * 0.5
    qp = torch.randn(B, N, H, N_qp, 3, device="mps", dtype=torch.float32)
    kp = torch.randn(B, N, H, N_qp, 3, device="mps", dtype=torch.float32)
    vp = torch.randn(B, N, H, N_vp, 3, device="mps", dtype=torch.float32)
    rot = _random_so3(B, N, seed=607, device="mps")
    trans = torch.randn(B, N, 3, device="mps", dtype=torch.float32) * 50.0  # large offset tests cancellation safety
    hw = torch.randn(H, device="mps", dtype=torch.float32)
    pb = torch.randn(B, N, N, H, device="mps", dtype=torch.float32) * 0.3 if pair_mode else None
    z = torch.randn(B, N, N, C_z, device="mps", dtype=torch.float32) * 0.3 if pair_mode else None
    mask = (torch.rand(B, N, device="mps") > 0.1).float()
    mask[0, 3] = 0.0

    os_, op_, opn_, oz_, lse_ = mps_dispatch.flash_ipa_fwd(
        qs, ks, vs, vp, rot, trans, hw,
        q_pts=qp, k_pts=kp, pair_bias=pb, z=z, mask=mask,
        raw_head_weights=True, write_pts_norm=True, write_lse=True,
    )
    rs, rp, rpn, rz, rlse = _ipa_ref(qs, ks, vs, qp, kp, vp, rot, trans, hw, pb, z, mask, raw_hw=True)
    torch.mps.synchronize()
    assert _rel_l2(os_, rs) <= 5e-6
    assert _rel_l2(op_, rp) <= 5e-6
    assert _rel_l2(opn_, rpn) <= 5e-6
    if pair_mode:
        assert _rel_l2(oz_, rz) <= 5e-6
    # Compare finite LSE positions
    fin = torch.isfinite(rlse)
    assert torch.isneginf(lse_[~fin]).all()
    assert _rel_l2(lse_[fin], rlse[fin]) <= 5e-6


@requires_live_mps
def test_op6_flash_ipa_rejects_bf16() -> None:
    import torch

    B, N, H, C_h, N_vp = 1, 8, 2, 16, 2
    t = torch.randn(B, N, H, C_h, device="mps", dtype=torch.bfloat16)
    vp = torch.randn(B, N, H, N_vp, 3, device="mps", dtype=torch.float32)
    rot = _random_so3(B, N, seed=1, device="mps")
    tr = torch.zeros(B, N, 3, device="mps", dtype=torch.float32)
    hw = torch.ones(H, device="mps", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="FP32"):
        mps_dispatch.flash_ipa_fwd(t, t, t, vp, rot, tr, hw)


# ---------------------------------------------------------------------------
# 3. Non-Zero Storage Offset + Multi-Op Command-Order Verification
# ---------------------------------------------------------------------------


@requires_live_mps
def test_nonzero_storage_offset_and_2d_slice() -> None:
    import torch

    # (a) Contiguous odd-element storage offset (5 elements = 20 bytes in FP32, NOT 16B aligned!)
    M, C, H = 64, 64, 128
    torch.manual_seed(707)
    base_x = torch.randn(M * C + 17, device="mps", dtype=torch.float32)
    x_off = base_x[5 : 5 + M * C].view(M, C)
    assert x_off.is_contiguous() and x_off.storage_offset() == 5
    wg = torch.randn(H, C, device="mps", dtype=torch.float32) * 0.1
    wv = torch.randn(H, C, device="mps", dtype=torch.float32) * 0.1
    wd = torch.randn(C, H, device="mps", dtype=torch.float32) * 0.1
    out = mps_dispatch.pair_swiglu(x_off, wg, wv, wd)
    ref = mps_dispatch._pair_swiglu_ref(x_off, None, None, wg, wv, wd, None, None, 1e-5)
    assert _rel_l2(out, ref) < 1e-4

    # (b) Odd 2-byte storage offset in BF16 (5 elements = 10 bytes, NOT 16B aligned!)
    base_bf = torch.randn(M * C + 11, device="mps", dtype=torch.bfloat16)
    x_bf = base_bf[5 : 5 + M * C].view(M, C)
    assert x_bf.is_contiguous() and x_bf.storage_offset() == 5
    out_bf = mps_dispatch.pair_swiglu(x_bf, wg.bfloat16(), wv.bfloat16(), wd.bfloat16())
    ref_bf = mps_dispatch._pair_swiglu_ref(x_bf, None, None, wg.bfloat16(), wv.bfloat16(), wd.bfloat16(), None, None, 1e-5)
    assert _cos_sim(out_bf, ref_bf) >= 0.9995

    # (c) 2D sliced tensor[3:, 5:] (non-zero offset AND non-contiguous)
    big_x = torch.randn(M + 3, C + 5, device="mps", dtype=torch.float32)
    x_2d = big_x[3:, 5:]
    assert x_2d.storage_offset() > 0 and not x_2d.is_contiguous()
    out_2d = mps_dispatch.pair_swiglu(x_2d, wg, wv, wd)
    ref_2d = mps_dispatch._pair_swiglu_ref(x_2d.contiguous(), None, None, wg, wv, wd, None, None, 1e-5)
    assert _rel_l2(out_2d, ref_2d) < 1e-4


@requires_live_mps
def test_consecutive_multi_op_command_order_no_sync() -> None:
    import torch

    torch.manual_seed(808)
    B, L, H, D = 1, 33, 4, 32
    C = H * D  # 128
    M = B * L * L
    x = torch.randn(M, C, device="mps", dtype=torch.float32) * 0.3
    wg = torch.randn(2 * C, C, device="mps", dtype=torch.float32) * 0.08
    wv = torch.randn(2 * C, C, device="mps", dtype=torch.float32) * 0.08
    wd = torch.randn(C, 2 * C, device="mps", dtype=torch.float32) * 0.08
    lg = torch.ones(C, device="mps", dtype=torch.float32)
    lb = torch.zeros(C, device="mps", dtype=torch.float32)
    rot = _random_so3(B, L, seed=809, device="mps")
    tr = torch.randn(B, L, 3, device="mps", dtype=torch.float32)
    hw = torch.ones(H, device="mps", dtype=torch.float32)
    vp = torch.randn(B, L, H, 2, 3, device="mps", dtype=torch.float32)

    # Execute 5 dependent native Metal ops + 1 stock PyTorch op with ZERO syncs!
    y1 = mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb)
    a, b, _ = mps_dispatch.trimul_in_gate(a_proj=y1, ga_proj=y1, b_proj=y1, gb_proj=y1)
    qkv = (a + b).view(B, L, L, H, D)
    y2, _ = mps_dispatch.triattn_fwd(qkv, qkv, qkv)
    esmc_in = y2[:, 0, :, :, :]  # [B, L, H, D]
    y3, _ = mps_dispatch.esmc_attn(esmc_in, esmc_in, esmc_in, norm_kind=mps_dispatch.NORM_NONE, use_rope=True)
    y4, _, _, _, _ = mps_dispatch.flash_ipa_fwd(y3, y3, y3, vp, rot, tr, hw)
    final_nat = y4 + 1.0  # stock PyTorch MPS op reading our Metal buffer immediately

    # Reference chain
    r1 = mps_dispatch._pair_swiglu_ref(x, lg, lb, wg, wv, wd, None, None, 1e-5)
    ra = r1 * torch.sigmoid(r1)
    rqkv = (ra + ra).view(B, L, L, H, D)
    r2 = mps_dispatch._triattn_ref(rqkv, rqkv, rqkv, None, None, None, False, False, False, 0.0)
    re_in = r2[:, 0, :, :, :]
    r3 = _esmc_attn_ref(re_in, re_in, re_in, None, None, None, None, None, None, mps_dispatch.NORM_NONE, True, False, False)
    r4, _, _, _, _ = _ipa_ref(r3, r3, r3, None, None, vp, rot, tr, hw, None, None, None)
    final_ref = r4 + 1.0

    torch.mps.synchronize()
    assert _rel_l2(final_nat, final_ref) < 1e-4


# ---------------------------------------------------------------------------
# 4. Live Wall-Clock Speedup Benchmark vs Warm Stock PyTorch MPS
# ---------------------------------------------------------------------------


def _bench_mps(fn, warmup: int = 5, iters: int = 20) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


@requires_live_mps
def test_live_m5_max_speedup_table() -> None:
    import torch

    torch.manual_seed(909)
    rows: list[tuple[str, float, float, float]] = []

    # 1. PairTransition SwiGLU (L=128 => M=16384, C=128, H=512, BF16)
    M, C, H = 16384, 128, 512
    x = torch.randn(M, C, device="mps", dtype=torch.bfloat16) * 0.5
    wg = torch.randn(H, C, device="mps", dtype=torch.bfloat16) * 0.08
    wv = torch.randn(H, C, device="mps", dtype=torch.bfloat16) * 0.08
    wd = torch.randn(C, H, device="mps", dtype=torch.bfloat16) * 0.04
    lg = torch.ones(C, device="mps", dtype=torch.float32)
    lb = torch.zeros(C, device="mps", dtype=torch.float32)
    t_ref = _bench_mps(lambda: mps_dispatch._pair_swiglu_ref(x, lg, lb, wg, wv, wd, None, None, 1e-5))
    t_nat = _bench_mps(lambda: mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb))
    rows.append(("pair_swiglu BF16 (M=16384,C=128,H=512)", t_ref, t_nat, t_ref / t_nat))

    # 2. Flash TriAttn Starting (B=1, L=128, H=4, D=32, BF16)
    B, L, NH, D = 1, 128, 4, 32
    q = torch.randn(B, L, L, NH, D, device="mps", dtype=torch.bfloat16) * 0.4
    k = torch.randn(B, L, L, NH, D, device="mps", dtype=torch.bfloat16) * 0.4
    v = torch.randn(B, L, L, NH, D, device="mps", dtype=torch.bfloat16) * 0.4
    pb = torch.randn(B, L, L, NH, device="mps", dtype=torch.bfloat16) * 0.2
    t_ref = _bench_mps(lambda: mps_dispatch._triattn_ref(q, k, v, pb, None, None, False, False, False, 0.0))
    t_nat = _bench_mps(lambda: mps_dispatch.triattn_fwd(q, k, v, pair_bias=pb))
    rows.append(("triattn_fwd BF16 (L=128,H=4,D=32)", t_ref, t_nat, t_ref / t_nat))

    # 3. TriMul Preproj IN_GATE (M=65536, Cm=128, BF16)
    ap = torch.randn(65536, 128, device="mps", dtype=torch.bfloat16)
    gap = torch.randn(65536, 128, device="mps", dtype=torch.bfloat16)
    bp = torch.randn(65536, 128, device="mps", dtype=torch.bfloat16)
    gbp = torch.randn(65536, 128, device="mps", dtype=torch.bfloat16)
    msk = torch.ones(65536, device="mps", dtype=torch.float32)
    t_ref = _bench_mps(lambda: (ap * torch.sigmoid(gap) * msk.unsqueeze(-1), bp * torch.sigmoid(gbp) * msk.unsqueeze(-1)))
    t_nat = _bench_mps(lambda: mps_dispatch.trimul_in_gate(a_proj=ap, ga_proj=gap, b_proj=bp, gb_proj=gbp, mask=msk))
    rows.append(("trimul_in_pre BF16 (M=65536,Cm=128)", t_ref, t_nat, t_ref / t_nat))

    # 4. ESMC Flash Self-Attn (B=2, L=512, H=18, D=64, FULL_DIM_LN + RoPE, BF16)
    qe = torch.randn(2, 512, 18, 64, device="mps", dtype=torch.bfloat16) * 0.4
    ke = torch.randn(2, 512, 18, 64, device="mps", dtype=torch.bfloat16) * 0.4
    ve = torch.randn(2, 512, 18, 64, device="mps", dtype=torch.bfloat16) * 0.4
    qge = torch.ones(18 * 64, device="mps", dtype=torch.float32)
    kge = torch.ones(18 * 64, device="mps", dtype=torch.float32)
    t_ref = _bench_mps(lambda: _esmc_attn_ref(qe, ke, ve, qge, kge, None, None, None, None, mps_dispatch.NORM_FULL_DIM_LN, True, False, False), warmup=3, iters=10)
    t_nat = _bench_mps(lambda: mps_dispatch.esmc_attn(qe, ke, ve, q_norm_gamma=qge, k_norm_gamma=kge, norm_kind=mps_dispatch.NORM_FULL_DIM_LN, use_rope=True), warmup=3, iters=10)
    rows.append(("esmc_attn BF16 (B=2,L=512,H=18,D=64)", t_ref, t_nat, t_ref / t_nat))

    # 5. ProteinMPNN 32-step AR decode (B=4, L=32, K=16, C=64, FF=256)
    Bm, Lm, Km, Cm, FFm, Vm = 4, 32, 16, 64, 256, 21
    hv0 = torch.randn(Bm, Lm, Cm, device="mps", dtype=torch.float32) * 0.3
    he = torch.randn(Bm, Lm, Km, Cm, device="mps", dtype=torch.float32) * 0.3
    eidx = torch.randint(0, Lm, (Bm, Lm, Km), device="mps", dtype=torch.int32)
    hs0 = torch.zeros(Bm, Lm, Cm, device="mps", dtype=torch.float32)
    dec0 = torch.zeros(Bm, Lm, device="mps", dtype=torch.uint8)
    ordm = torch.arange(Lm, device="mps", dtype=torch.int32).unsqueeze(0).expand(Bm, Lm).contiguous()
    w1m = torch.randn(Cm, 4 * Cm, device="mps", dtype=torch.float32) * 0.05
    b1m = torch.zeros(Cm, device="mps", dtype=torch.float32)
    w2m = torch.randn(Cm, Cm, device="mps", dtype=torch.float32) * 0.05
    b2m = torch.zeros(Cm, device="mps", dtype=torch.float32)
    w3m = torch.randn(Cm, Cm, device="mps", dtype=torch.float32) * 0.05
    b3m = torch.zeros(Cm, device="mps", dtype=torch.float32)
    lng = torch.ones(Cm, device="mps", dtype=torch.float32)
    lnb = torch.zeros(Cm, device="mps", dtype=torch.float32)
    wf1m = torch.randn(FFm, Cm, device="mps", dtype=torch.float32) * 0.05
    bf1m = torch.zeros(FFm, device="mps", dtype=torch.float32)
    wf2m = torch.randn(Cm, FFm, device="mps", dtype=torch.float32) * 0.05
    bf2m = torch.zeros(Cm, device="mps", dtype=torch.float32)
    wom = torch.randn(Vm, Cm, device="mps", dtype=torch.float32) * 0.05
    bom = torch.zeros(Vm, device="mps", dtype=torch.float32)
    wsm = torch.randn(Vm, Cm, device="mps", dtype=torch.float32) * 0.1
    biasm = torch.zeros(Bm, Lm, Vm, device="mps", dtype=torch.float32)
    gmbm = torch.zeros(Bm, Lm, Vm, device="mps", dtype=torch.float32)
    wtuple = (w1m, b1m, w2m, b2m, w3m, b3m, lng, lnb, wf1m, bf1m, wf2m, bf2m, lng, lnb, wom, bom, wsm)
    t_ref = _bench_mps(lambda: _mpnn_ref(hv0, he, eidx, hs0, dec0, ordm, wtuple, biasm, gmbm, None, 20, 0, Lm, 1.0 / 30.0, 1.0), warmup=1, iters=3)
    t_nat = _bench_mps(lambda: mps_dispatch.mpnn_decode(hv0.clone(), he, eidx, hs0.clone(), dec0.clone(), ordm, w1m, b1m, w2m, b2m, w3m, b3m, lng, lnb, wf1m, bf1m, wf2m, bf2m, lng, lnb, wom, bom, w_s=wsm, bias=biasm, gumbel=gmbm, sample_vocab=20, num_steps=Lm), warmup=2, iters=10)
    rows.append(("mpnn_decode 32-step (B=4,K=16,C=64)", t_ref, t_nat, t_ref / t_nat))

    # 6. Flash-IPA strict FP32 (B=1, N=128, H=12, C_h=16, N_qp=4, N_vp=8, C_z=64)
    Bi, Ni, Hi, Chi, Nq, Nv, Czi = 1, 128, 12, 16, 4, 8, 64
    qsi = torch.randn(Bi, Ni, Hi, Chi, device="mps", dtype=torch.float32) * 0.4
    ksi = torch.randn(Bi, Ni, Hi, Chi, device="mps", dtype=torch.float32) * 0.4
    vsi = torch.randn(Bi, Ni, Hi, Chi, device="mps", dtype=torch.float32) * 0.4
    qpi = torch.randn(Bi, Ni, Hi, Nq, 3, device="mps", dtype=torch.float32)
    kpi = torch.randn(Bi, Ni, Hi, Nq, 3, device="mps", dtype=torch.float32)
    vpi = torch.randn(Bi, Ni, Hi, Nv, 3, device="mps", dtype=torch.float32)
    roti = _random_so3(Bi, Ni, seed=910, device="mps")
    tri = torch.randn(Bi, Ni, 3, device="mps", dtype=torch.float32) * 10.0
    hwi = torch.ones(Hi, device="mps", dtype=torch.float32)
    pbi = torch.randn(Bi, Ni, Ni, Hi, device="mps", dtype=torch.float32) * 0.2
    zi = torch.randn(Bi, Ni, Ni, Czi, device="mps", dtype=torch.float32) * 0.2
    t_ref = _bench_mps(lambda: _ipa_ref(qsi, ksi, vsi, qpi, kpi, vpi, roti, tri, hwi, pbi, zi, None), warmup=3, iters=10)
    t_nat = _bench_mps(lambda: mps_dispatch.flash_ipa_fwd(qsi, ksi, vsi, vpi, roti, tri, hwi, q_pts=qpi, k_pts=kpi, pair_bias=pbi, z=zi), warmup=3, iters=10)
    rows.append(("flash_ipa_fwd FP32 (N=128,H=12,Cz=64)", t_ref, t_nat, t_ref / t_nat))

    print("\n=== LIVE M5 MAX MPS BENCHMARK (ms / call) ===")
    print(f"{'Op':<40} {'Ref ms':>10} {'Metal ms':>10} {'Speedup':>9}")
    for name, tr, tn, sp in rows:
        print(f"{name:<40} {tr:>10.3f} {tn:>10.3f} {sp:>8.2f}x")
    assert all(r[2] > 0.0 for r in rows)
