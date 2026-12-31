# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 1 tests: Metal 4 / SG modular kernels, C-ABI ops, weight cache & coarse stack.

Test split:
  - CPU-only tests (`test_cpu_*`): zero Metal/MPS runtime usage; always safe to run
    under ``pytest tests/test_w1_metal4_kernels.py -k cpu``.
  - GPU M5 Max parity tests (`@pytest.mark.gpu`): verify native Metal 4 and portable
    MSL 3.1 SG kernels against FP32 references (WRITE ONLY in Wave 1 Track 1D;
    run during dedicated GPU verification phase).
"""
from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.metal._mps_weight_cache import GLOBAL_MPS_WEIGHT_CACHE, MpsWeightCache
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


def _tol_for_dtype(dtype) -> tuple[float, float]:
    import torch

    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 1.5e-2, 1.5e-2
    return 4e-2, 4e-2


def _make_coarse_weights(
    n_blocks: int,
    c_z: int,
    c_m: int,
    h_tri: int,
    d_tri: int,
    c_s: int | None,
    h_s: int,
    d_s: int,
    *,
    swiglu: bool,
    has_offset: bool,
    device,
    dtype,
    seed: int = 123,
) -> dict[str, object]:
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _w(rows: int, cols: int, scale: float = 0.04):
        return (torch.randn((rows, cols), generator=gen, dtype=torch.float32) * scale).to(
            device=device, dtype=dtype
        )

    def _ln(width: int, is_beta: bool = False):
        t = (
            torch.randn((width,), generator=gen, dtype=torch.float32) * 0.05
            if is_beta
            else 1.0 + torch.randn((width,), generator=gen, dtype=torch.float32) * 0.05
        )
        return t.to(device=device, dtype=torch.float32)

    w: dict[str, object] = {}
    for bi in range(n_blocks):
        p = f"b{bi}"
        for tm_name in ("tm_out", "tm_in"):
            tp = f"{p}.{tm_name}"
            w[f"{tp}.ln_in.w"] = _ln(c_z)
            if has_offset:
                w[f"{tp}.ln_in.b"] = _ln(c_z, is_beta=True)
            w[f"{tp}.pa.w"] = _w(c_m, c_z)
            w[f"{tp}.ga.w"] = _w(c_m, c_z)
            w[f"{tp}.pb.w"] = _w(c_m, c_z)
            w[f"{tp}.gb.w"] = _w(c_m, c_z)
            w[f"{tp}.ln_out.w"] = _ln(c_m)
            if has_offset:
                w[f"{tp}.ln_out.b"] = _ln(c_m, is_beta=True)
            w[f"{tp}.o.w"] = _w(c_z, c_m)
            w[f"{tp}.go.w"] = _w(c_z, c_z)

        for ta_name in ("ta_start", "ta_end"):
            tp = f"{p}.{ta_name}"
            w[f"{tp}.ln.w"] = _ln(c_z)
            if has_offset:
                w[f"{tp}.ln.b"] = _ln(c_z, is_beta=True)
            for proj in ("q", "k", "v", "g"):
                w[f"{tp}.{proj}.w"] = _w(h_tri * d_tri, c_z)
            w[f"{tp}.b.w"] = _w(h_tri, c_z)
            w[f"{tp}.o.w"] = _w(c_z, h_tri * d_tri)

        tz = f"{p}.tz"
        w[f"{tz}.ln.w"] = _ln(c_z)
        if has_offset:
            w[f"{tz}.ln.b"] = _ln(c_z, is_beta=True)
        if swiglu:
            h_ff = c_z * 2
            w[f"{tz}.a.w"] = _w(h_ff, c_z)
            w[f"{tz}.b.w"] = _w(h_ff, c_z)
            w[f"{tz}.o.w"] = _w(c_z, h_ff)
        else:
            h_ff = c_z * 2
            w[f"{tz}.w1.w"] = _w(h_ff, c_z)
            w[f"{tz}.w2.w"] = _w(c_z, h_ff)

        if c_s is not None:
            apb = f"{p}.apb"
            w[f"{apb}.ln_s.w"] = _ln(c_s)
            if has_offset:
                w[f"{apb}.ln_s.b"] = _ln(c_s, is_beta=True)
            w[f"{apb}.ln_z.w"] = _ln(c_z)
            if has_offset:
                w[f"{apb}.ln_z.b"] = _ln(c_z, is_beta=True)
            for proj in ("q", "k", "v", "g"):
                w[f"{apb}.{proj}.w"] = _w(h_s * d_s, c_s)
            w[f"{apb}.z.w"] = _w(h_s, c_z)
            w[f"{apb}.o.w"] = _w(c_s, h_s * d_s)

            ts = f"{p}.ts"
            w[f"{ts}.ln.w"] = _ln(c_s)
            if has_offset:
                w[f"{ts}.ln.b"] = _ln(c_s, is_beta=True)
            if swiglu:
                h_sff = c_s * 2
                w[f"{ts}.a.w"] = _w(h_sff, c_s)
                w[f"{ts}.b.w"] = _w(h_sff, c_s)
                w[f"{ts}.o.w"] = _w(c_s, h_sff)
            else:
                h_sff = c_s * 2
                w[f"{ts}.w1.w"] = _w(h_sff, c_s)
                w[f"{ts}.w2.w"] = _w(c_s, h_sff)
    return w


def _coarse_stack_ref(
    kind: str,
    s,
    z,
    pair_mask,
    seq_mask,
    weights: dict[str, object],
    *,
    n_blocks: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    swiglu: bool,
    has_offset: bool,
    eps: float = 1e-5,
):
    import torch
    import torch.nn.functional as F

    def _ln(x, pfx: str):
        g = weights[f"{pfx}.w"].float()
        b = weights[f"{pfx}.b"].float() if (has_offset and f"{pfx}.b" in weights) else None
        return F.layer_norm(x.float(), (x.shape[-1],), g, b, eps)

    z_cur = z.float()
    s_cur = s.float() if (kind == "pairformer" and s is not None) else None
    bsz, seq_len, _, _ = z_cur.shape
    pm3 = pair_mask.float() if pair_mask is not None else None
    sm2 = seq_mask.float() if seq_mask is not None else None

    for bi in range(n_blocks):
        p = f"b{bi}"
        for tm_name, incoming in (("tm_out", False), ("tm_in", True)):
            tp = f"{p}.{tm_name}"
            z_cur = z_cur + mps_dispatch._trimul_full_ref(
                z_cur,
                pm3,
                weights[f"{tp}.ln_in.w"],
                weights.get(f"{tp}.ln_in.b") if has_offset else None,
                weights[f"{tp}.pa.w"],
                weights[f"{tp}.ga.w"],
                weights[f"{tp}.pb.w"],
                weights[f"{tp}.gb.w"],
                weights[f"{tp}.ln_out.w"],
                weights.get(f"{tp}.ln_out.b") if has_offset else None,
                weights[f"{tp}.o.w"],
                weights[f"{tp}.go.w"],
                None,
                incoming,
                eps,
                eps,
            )
        for ta_name, ending in (("ta_start", False), ("ta_end", True)):
            tp = f"{p}.{ta_name}"
            zf = _ln(z_cur, f"{tp}.ln")
            q = F.linear(zf, weights[f"{tp}.q.w"].float()).reshape(bsz, seq_len, seq_len, h_tri, d_tri)
            k = F.linear(zf, weights[f"{tp}.k.w"].float()).reshape(bsz, seq_len, seq_len, h_tri, d_tri)
            v = F.linear(zf, weights[f"{tp}.v.w"].float()).reshape(bsz, seq_len, seq_len, h_tri, d_tri)
            g = F.linear(zf, weights[f"{tp}.g.w"].float()).reshape(bsz, seq_len, seq_len, h_tri, d_tri)
            pb = F.linear(zf, weights[f"{tp}.b.w"].float())
            ao, _ = mps_dispatch._triattn_ref_with_lse(
                q, k, v, pb, pm3, g, ending, False, ending, 0.0, write_lse=False
            )
            z_cur = z_cur + F.linear(
                ao.reshape(bsz, seq_len, seq_len, h_tri * d_tri), weights[f"{tp}.o.w"].float()
            )
        tz = f"{p}.tz"
        if swiglu:
            z_cur = mps_dispatch._pair_swiglu_ref(
                z_cur,
                weights[f"{tz}.ln.w"],
                weights.get(f"{tz}.ln.b") if has_offset else None,
                weights[f"{tz}.a.w"],
                weights[f"{tz}.b.w"],
                weights[f"{tz}.o.w"],
                None,
                z_cur,
                eps,
            )
        else:
            z_cur = mps_dispatch._pair_relu_ref(
                z_cur,
                weights[f"{tz}.ln.w"],
                weights.get(f"{tz}.ln.b") if has_offset else None,
                weights[f"{tz}.w1.w"],
                weights.get(f"{tz}.w1.b"),
                weights[f"{tz}.w2.w"],
                weights.get(f"{tz}.w2.b"),
                z_cur,
                eps,
            )
        if s_cur is not None:
            apb = f"{p}.apb"
            sf = _ln(s_cur, f"{apb}.ln_s")
            zf = _ln(z_cur, f"{apb}.ln_z")
            q = F.linear(sf, weights[f"{apb}.q.w"].float()).reshape(bsz, seq_len, h_s, d_s)
            k = F.linear(sf, weights[f"{apb}.k.w"].float()).reshape(bsz, seq_len, h_s, d_s)
            v = F.linear(sf, weights[f"{apb}.v.w"].float()).reshape(bsz, seq_len, h_s, d_s)
            g = F.linear(sf, weights[f"{apb}.g.w"].float()).reshape(bsz, seq_len, h_s, d_s)
            pb = F.linear(zf, weights[f"{apb}.z.w"].float())
            ao, _ = mps_dispatch._single_apb_ref(
                q, k, v, pb, sm2, g, False, False, 0.0
            )
            s_cur = s_cur + F.linear(ao.reshape(bsz, seq_len, h_s * d_s), weights[f"{apb}.o.w"].float())
            ts = f"{p}.ts"
            if swiglu:
                s_cur = mps_dispatch._pair_swiglu_ref(
                    s_cur,
                    weights[f"{ts}.ln.w"],
                    weights.get(f"{ts}.ln.b") if has_offset else None,
                    weights[f"{ts}.a.w"],
                    weights[f"{ts}.b.w"],
                    weights[f"{ts}.o.w"],
                    None,
                    s_cur,
                    eps,
                )
            else:
                s_cur = mps_dispatch._pair_relu_ref(
                    s_cur,
                    weights[f"{ts}.ln.w"],
                    weights.get(f"{ts}.ln.b") if has_offset else None,
                    weights[f"{ts}.w1.w"],
                    weights.get(f"{ts}.w1.b"),
                    weights[f"{ts}.w2.w"],
                    weights.get(f"{ts}.w2.b"),
                    s_cur,
                    eps,
                )
    return (s_cur, z_cur) if s_cur is not None else z_cur


# ---------------------------------------------------------------------------
# 1. Pure CPU tests (ZERO Metal / MPS device usage)
# ---------------------------------------------------------------------------


def test_cpu_mps_weight_cache_zero_eager_imports() -> None:
    code = r"""
import sys

class Blocker:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split('.')[0]
        if top in ('torch', 'jax', 'numpy', 'metaljax'):
            raise AssertionError(f'Forbidden eager import: {fullname}')
        return None

sys.meta_path.insert(0, Blocker())
from ariax_formers.metal._mps_weight_cache import GLOBAL_MPS_WEIGHT_CACHE, MpsWeightCache
from ariax_formers.metal import _mps_dispatch as md
assert isinstance(GLOBAL_MPS_WEIGHT_CACHE, MpsWeightCache)
assert callable(md.gemm)
assert callable(md.pair_relu)
assert callable(md.single_apb_fwd)
assert callable(md.trimul_full)
assert 'torch' not in sys.modules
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


def test_cpu_mps_weight_cache_hit_miss_and_invalidation() -> None:
    import torch
    import torch.nn as nn

    cache = MpsWeightCache()
    mod = nn.Linear(16, 8, bias=False)
    cpu = torch.device("cpu")

    # Initial miss -> populates cache.
    w0 = cache.get_or_cast(mod, "w", mod.weight, cpu, torch.bfloat16)
    assert w0.dtype == torch.bfloat16
    st = cache.stats()
    assert st["hits"] == 0 and st["misses"] == 1 and st["hit_rate"] == 0.0

    # Second call hits exact same cached tensor object.
    w1 = cache.get_or_cast(mod, "w", mod.weight, cpu, torch.bfloat16)
    assert w1 is w0
    st = cache.stats()
    assert st["hits"] == 1 and st["misses"] == 1 and st["hit_rate"] == pytest.approx(0.5)

    # Reset stats -> pure hit rate == 1.0 on steady state.
    cache.reset_stats()
    w2 = cache.get_or_cast(mod, "w", mod.weight, cpu, torch.bfloat16)
    assert w2 is w0
    st = cache.stats()
    assert st["hits"] == 1 and st["misses"] == 0 and st["hit_rate"] == 1.0

    # In-place mutation increments _version -> automatic invalidation and refresh.
    with torch.no_grad():
        mod.weight.add_(1.0)
    w3 = cache.get_or_cast(mod, "w", mod.weight, cpu, torch.bfloat16)
    assert w3 is not w0
    assert torch.allclose(w3.float(), mod.weight.detach().float().to(torch.bfloat16).float())
    st = cache.stats()
    assert st["invalidations"] == 1 and st["misses"] == 1

    # Parameter object replacement -> automatic invalidation.
    old_ref = w3
    mod.weight = nn.Parameter(torch.randn(8, 16))
    w4 = cache.get_or_cast(mod, "w", mod.weight, cpu, torch.bfloat16)
    assert w4 is not old_ref
    assert cache.stats()["invalidations"] == 2


def test_cpu_mps_weight_cache_dtype_switch_and_ln_defaults() -> None:
    import torch
    import torch.nn as nn

    cache = MpsWeightCache()
    mod = nn.Module()
    p = nn.Parameter(torch.randn(32, 16, dtype=torch.float32))
    cpu = torch.device("cpu")

    w_bf16 = cache.get_or_cast(mod, "proj.w", p, cpu, torch.bfloat16)
    w_f16 = cache.get_or_cast(mod, "proj.w", p, cpu, torch.float16)
    w_f32 = cache.get_or_cast(mod, "proj.w", p, cpu, torch.float32)
    assert w_bf16.dtype == torch.bfloat16
    assert w_f16.dtype == torch.float16
    assert w_f32.dtype == torch.float32
    assert w_f32 is p

    cache.reset_stats()
    assert cache.get_or_cast(mod, "proj.w", p, cpu, torch.bfloat16) is w_bf16
    assert cache.get_or_cast(mod, "proj.w", p, cpu, torch.float16) is w_f16
    assert cache.get_or_cast(mod, "proj.w", p, cpu, torch.float32) is w_f32
    assert cache.stats()["hit_rate"] == 1.0

    # Missing bias defaults cached cleanly with LN gamma cast to FP32.
    weights = {"ln0.w": p[:16, 0].to(torch.bfloat16)}
    g0, b0 = cache.get_ln_params(mod, weights, "ln0", 16, cpu, has_offset=False)
    assert g0.dtype == torch.float32 and b0.dtype == torch.float32
    assert torch.all(b0 == 0.0)
    z0 = cache.get_zero_bias(mod, "tm.pa.b", 16, cpu, torch.float32)

    cache.reset_stats()
    g1, b1 = cache.get_ln_params(mod, weights, "ln0", 16, cpu, has_offset=False)
    z1 = cache.get_zero_bias(mod, "tm.pa.b", 16, cpu, torch.float32)
    assert g1 is g0 and b1 is b0 and z1 is z0
    assert cache.stats()["hit_rate"] == 1.0


def test_cpu_mps_weight_cache_gc_cleanup() -> None:
    import torch
    import torch.nn as nn

    cache = MpsWeightCache()
    cpu = torch.device("cpu")
    mods = [nn.Linear(8, 8, bias=False) for _ in range(4)]
    for m in mods:
        cache.get_or_cast(m, "w", m.weight, cpu, torch.float16)
        cache.get_zero_bias(m, "b", 8, cpu, torch.float32)
    assert len(cache) == 4
    assert cache.stats()["cached_owners"] == 4

    del m
    mods.clear()
    gc.collect()
    assert len(cache) == 0
    assert cache.stats()["cached_owners"] == 0
    assert cache.stats()["cached_entries"] == 0


def test_cpu_new_ops_fp32_ref_and_write_lse() -> None:
    import torch

    torch.manual_seed(0)
    x = torch.randn(17, 13, dtype=torch.float32)
    w = torch.randn(19, 13, dtype=torch.float32)
    bias = torch.randn(19, dtype=torch.float32)
    res = torch.randn(17, 19, dtype=torch.float32)
    gate = torch.randn(17, 19, dtype=torch.float32)
    lg = torch.randn(13, dtype=torch.float32)
    out = mps_dispatch.gemm(
        x, w, bias=bias, residual=res, gate=gate, ln_gamma=lg,
        gate_silu=True, act_relu=True, alpha=0.5,
    )
    assert out.shape == (17, 19) and torch.isfinite(out).all()

    with pytest.raises(ValueError, match="dtype"):
        mps_dispatch.gemm(x.to(torch.float16), w.to(torch.bfloat16))
    with pytest.raises(ValueError, match="mutually exclusive"):
        mps_dispatch.gemm(x, w, act_relu=True, act_silu=True)

    # pair_relu CPU ref
    w1 = torch.randn(23, 13)
    w2 = torch.randn(13, 23)
    r_out = mps_dispatch.pair_relu(x, w1, w2, ln_gamma=lg, residual=x)
    assert r_out.shape == x.shape and torch.isfinite(r_out).all()

    # single_apb_fwd write_lse=True & all-masked row safety
    q = torch.randn(2, 11, 4, 8)
    k = torch.randn(2, 11, 4, 8)
    v = torch.randn(2, 11, 4, 8)
    k[1, 3:] = float("nan")
    v[1, 3:] = float("nan")
    sm = torch.ones(2, 11)
    sm[1, :] = 0.0
    so, lse = mps_dispatch.single_apb_fwd(q, k, v, seq_mask=sm, write_lse=True)
    assert so.shape == q.shape and lse.shape == (2, 11, 4)
    assert torch.isfinite(so[1]).all() and torch.all(so[1] == 0.0)
    assert torch.all(torch.isinf(lse[1]) & (lse[1] < 0))

    # triattn_fwd write_lse=True & all-masked row safety
    qt = torch.randn(1, 5, 5, 2, 8)
    kt = torch.randn(1, 5, 5, 2, 8)
    vt = torch.randn(1, 5, 5, 2, 8)
    kt[:, :, 2:] = float("nan")
    vt[:, :, 2:] = float("nan")
    tm = torch.ones(1, 5, 5)
    tm[0, 1, :] = 0.0
    tm[0, :, 2:] = 0.0
    to, tlse = mps_dispatch.triattn_fwd(qt, kt, vt, mask=tm, write_lse=True)
    assert to.shape == qt.shape and tlse.shape == (1, 5, 5, 2)
    assert torch.isfinite(to[0, 1]).all() and torch.all(to[0, 1] == 0.0)
    assert torch.all(torch.isinf(tlse[0, 1]) & (tlse[0, 1] < 0))

    # trimul_full CPU ref with NaN poisoning in masked cells
    z = torch.randn(1, 7, 7, 16)
    zm = torch.ones(1, 7, 7)
    zm[0, 5:, :] = 0.0
    zm[0, :, 5:] = 0.0
    z[0, 5:, :] = float("nan")
    z[0, :, 5:] = float("nan")
    wa, wga, wb, wgb = (torch.randn(12, 16) * 0.1 for _ in range(4))
    wo = torch.randn(16, 12) * 0.1
    wg = torch.randn(16, 16) * 0.1
    yout = mps_dispatch.trimul_full(
        z, wa, wga, wb, wgb, wo, wg,
        mask=zm, ln_in_g=torch.ones(16), ln_out_g=torch.ones(12),
    )
    assert yout.shape == z.shape and torch.isfinite(yout).all()


def test_cpu_mps_weight_cache_storage_replace_and_inference_mode() -> None:
    import torch
    import torch.nn as nn

    cache = MpsWeightCache()
    mod = nn.Module()
    cpu = torch.device("cpu")
    p = nn.Parameter(torch.randn(8, 16, dtype=torch.float32))

    w0 = cache.get_or_cast(mod, "w", p, cpu, torch.bfloat16)
    assert cache.get_or_cast(mod, "w", p, cpu, torch.bfloat16) is w0

    # Hold old storage alive so the replacement receives a distinct data_ptr(), keeping _version == 0.
    old_storage = p.data
    new_storage = torch.randn(8, 16, dtype=torch.float32)
    assert new_storage.data_ptr() != old_storage.data_ptr()
    p.data = new_storage
    w1 = cache.get_or_cast(mod, "w", p, cpu, torch.bfloat16)
    assert w1 is not w0
    assert torch.allclose(w1.float(), new_storage.to(torch.bfloat16).float())
    assert cache.stats()["invalidations"] >= 1

    # Shape / stride change on the same Parameter object also invalidates.
    old_storage2 = p.data
    reshaped = torch.randn(16, 8, dtype=torch.float32).t()
    assert reshaped.shape == p.shape and reshaped.stride() != p.stride()
    p.data = reshaped
    w2 = cache.get_or_cast(mod, "w", p, cpu, torch.bfloat16)
    assert w2 is not w1
    assert torch.allclose(w2.float(), reshaped.to(torch.bfloat16).float())
    del old_storage, old_storage2

    # Tensors created inside torch.inference_mode() do not have a version counter: bypass cleanly.
    with torch.inference_mode():
        t_inf_1 = torch.randn(8, 16, dtype=torch.float32)
        c1 = cache.get_or_cast(mod, "inf_w", t_inf_1, cpu, torch.bfloat16)
        assert c1.dtype == torch.bfloat16
        assert torch.allclose(c1.float(), t_inf_1.to(torch.bfloat16).float())

        t_inf_2 = t_inf_1 + 2.0
        c2 = cache.get_or_cast(mod, "inf_w", t_inf_2, cpu, torch.bfloat16)
        assert torch.allclose(c2.float(), t_inf_2.to(torch.bfloat16).float())


def test_cpu_trimul_full_ref_fractional_mask_and_nan() -> None:
    import torch

    torch.manual_seed(13)
    z = torch.randn(1, 6, 6, 16, dtype=torch.float32)
    wa, wga, wb, wgb = (torch.randn(12, 16) * 0.1 for _ in range(4))
    wo = torch.randn(16, 12) * 0.1
    wg = torch.randn(16, 16) * 0.1
    ln_in_g = torch.ones(16)

    m_one = torch.ones(1, 6, 6, dtype=torch.float32)
    m_half = torch.full((1, 6, 6), 0.5, dtype=torch.float32)

    out_one = mps_dispatch._trimul_full_ref(
        z, m_one, ln_in_g, None, wa, wga, wb, wgb, None, None, wo, wg, None, False, 1e-5, 1e-5
    )
    out_half = mps_dispatch._trimul_full_ref(
        z, m_half, ln_in_g, None, wa, wga, wb, wgb, None, None, wo, wg, None, False, 1e-5, 1e-5
    )
    assert torch.isfinite(out_half).all()
    # Without out_ln, multiplying both a and b by 0.5 scales contraction y and output by 0.25.
    assert torch.allclose(out_half, out_one * 0.25, atol=1e-5, rtol=1e-5)

    # Combined 0.0 (NaN-poisoned) and 0.5 fractional mask entries.
    z_p = z.clone()
    m_mix = m_half.clone()
    m_mix[0, 4:, :] = 0.0
    m_mix[0, :, 4:] = 0.0
    z_p[0, 4:, :] = float("nan")
    z_p[0, :, 4:] = float("nan")
    out_mix = mps_dispatch._trimul_full_ref(
        z_p, m_mix, ln_in_g, None, wa, wga, wb, wgb, torch.ones(12), None, wo, wg, None, True, 1e-5, 1e-5
    )
    assert torch.isfinite(out_mix).all()


@pytest.mark.parametrize("is_ending", [False, True])
def test_cpu_triattn_all_masked_nan_gate_and_lse_autograd(is_ending: bool) -> None:
    import torch

    torch.manual_seed(29)
    q = (torch.randn(1, 5, 5, 2, 8) * 0.2).requires_grad_(True)
    k_base = (torch.randn(1, 5, 5, 2, 8) * 0.2)
    v_base = (torch.randn(1, 5, 5, 2, 8) * 0.2)
    pb_base = (torch.randn(1, 5, 5, 2) * 0.2)
    gate_base = (torch.randn(1, 5, 5, 2, 8) * 0.2)
    mask = torch.ones(1, 5, 5, dtype=torch.float32)
    if is_ending:
        mask[0, :, 1] = 0.0
        mask[0, 4, :] = 0.0
        k_base[0, :, 1] = float("nan")
        v_base[0, :, 1] = float("nan")
        k_base[0, 4, :] = float("nan")
        v_base[0, 4, :] = float("nan")
        pb_base[0, :, 4] = float("nan")
        gate_base[0, :, 1] = float("nan")
    else:
        mask[0, 1, :] = 0.0
        mask[0, :, 4] = 0.0
        k_base[0, 1, :] = float("nan")
        v_base[0, 1, :] = float("nan")
        k_base[0, :, 4] = float("nan")
        v_base[0, :, 4] = float("nan")
        pb_base[0, :, 4] = float("nan")
        gate_base[0, 1, :] = float("nan")
    k = k_base.clone().requires_grad_(True)
    v = v_base.clone().requires_grad_(True)
    pb = pb_base.clone().requires_grad_(True)
    gate = gate_base.clone().requires_grad_(True)

    out, lse = mps_dispatch.triattn_fwd(
        q, k, v, pair_bias=pb, mask=mask, gate=gate, is_ending=is_ending, write_lse=True
    )
    assert torch.isfinite(out).all()
    if is_ending:
        assert torch.all(out[0, :, 1] == 0.0)
        assert torch.all(torch.isinf(lse[0, :, 1]) & (lse[0, :, 1] < 0))
    else:
        assert torch.all(out[0, 1, :] == 0.0)
        assert torch.all(torch.isinf(lse[0, 1, :]) & (lse[0, 1, :] < 0))

    finite_lse = torch.isfinite(lse)
    loss = out.sum() + 0.5 * lse[finite_lse].sum()
    loss.backward()
    for name, t in (("q", q), ("k", k), ("v", v), ("pb", pb), ("gate", gate)):
        assert t.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(t.grad).all(), f"Non-finite grad for {name}"

    # Pure LSE autograd check (no out loss).
    for t in (q, k, v, pb, gate):
        t.grad = None
    _out2, lse2 = mps_dispatch.triattn_fwd(
        q, k, v, pair_bias=pb, mask=mask, gate=gate, is_ending=is_ending, write_lse=True
    )
    lse2[torch.isfinite(lse2)].sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and float(q.grad.abs().sum()) > 0.0
    assert k.grad is not None and torch.isfinite(k.grad).all() and float(k.grad.abs().sum()) > 0.0
    assert pb.grad is not None and torch.isfinite(pb.grad).all() and float(pb.grad.abs().sum()) > 0.0


def test_cpu_single_apb_all_masked_nan_gate_and_lse_autograd() -> None:
    import torch

    torch.manual_seed(37)
    q = (torch.randn(2, 7, 3, 8) * 0.2).requires_grad_(True)
    k_base = torch.randn(2, 7, 3, 8) * 0.2
    v_base = torch.randn(2, 7, 3, 8) * 0.2
    pb_base = torch.randn(2, 7, 7, 3) * 0.2
    gate_base = torch.randn(2, 7, 3, 8) * 0.2
    sm = torch.ones(2, 7, dtype=torch.float32)
    sm[1, :] = 0.0
    k_base[1, :] = float("nan")
    v_base[1, :] = float("nan")
    pb_base[1, :] = float("nan")
    gate_base[1, :] = float("nan")
    k = k_base.clone().requires_grad_(True)
    v = v_base.clone().requires_grad_(True)
    pb = pb_base.clone().requires_grad_(True)
    gate = gate_base.clone().requires_grad_(True)

    out, lse = mps_dispatch.single_apb_fwd(
        q, k, v, pair_bias=pb, seq_mask=sm, gate=gate, write_lse=True
    )
    assert torch.isfinite(out).all() and torch.all(out[1] == 0.0)
    assert torch.all(torch.isinf(lse[1]) & (lse[1] < 0))

    loss = out.sum() + 0.5 * lse[torch.isfinite(lse)].sum()
    loss.backward()
    for name, t in (("q", q), ("k", k), ("v", v), ("pb", pb), ("gate", gate)):
        assert t.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(t.grad).all(), f"Non-finite grad for {name}"

    for t in (q, k, v, pb, gate):
        t.grad = None
    _out2, lse2 = mps_dispatch.single_apb_fwd(
        q, k, v, pair_bias=pb, seq_mask=sm, gate=gate, write_lse=True
    )
    lse2[torch.isfinite(lse2)].sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and float(q.grad.abs().sum()) > 0.0
    assert k.grad is not None and torch.isfinite(k.grad).all() and float(k.grad.abs().sum()) > 0.0
    assert pb.grad is not None and torch.isfinite(pb.grad).all() and float(pb.grad.abs().sum()) > 0.0


# ---------------------------------------------------------------------------
# 2. GPU M5 Max parity tests (DO NOT RUN during CPU-only Wave 1 Track 1D!)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16", "f32"])
@pytest.mark.parametrize("m,n,k", [(35, 93, 93), (1024, 1024, 384)])
@pytest.mark.parametrize("mode", ["plain", "bias_relu", "bias_silu_gate_res", "ln_res"])
def test_gpu_gemm_parity(dtype_name: str, m: int, n: int, k: int, mode: str) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dtype_name]
    dev = torch.device("mps")
    torch.manual_seed(42)
    x = (torch.randn(m, k, device="cpu") * 0.2).to(device=dev, dtype=dt)
    w = (torch.randn(n, k, device="cpu") * 0.2).to(device=dev, dtype=dt)
    bias = (torch.randn(n, device="cpu") * 0.1).to(device=dev, dtype=dt) if "bias" in mode else None
    res = (torch.randn(m, n, device="cpu") * 0.1).to(device=dev, dtype=dt) if "res" in mode else None
    gate = (torch.randn(m, n, device="cpu") * 0.3).to(device=dev, dtype=dt) if "gate" in mode else None
    lg = (1.0 + 0.1 * torch.randn(k, device="cpu")).to(device=dev, dtype=torch.float32) if "ln" in mode else None
    lb = (0.1 * torch.randn(k, device="cpu")).to(device=dev, dtype=torch.float32) if "ln" in mode else None

    if "ln" in mode and n != k:
        res = None
    act_relu = mode == "bias_relu"
    act_silu = mode == "bias_silu_gate_res"
    gate_silu = mode == "bias_silu_gate_res"

    out = mps_dispatch.gemm(
        x, w, bias=bias, residual=res, gate=gate, ln_gamma=lg, ln_beta=lb,
        gate_silu=gate_silu, act_relu=act_relu, act_silu=act_silu,
    )
    ref = mps_dispatch._gemm_ref(
        x, w, bias, res, gate, lg, lb, gate_silu, act_relu, act_silu, 1e-5, 1.0
    )
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16"])
@pytest.mark.parametrize("m,c,h", [(37, 93, 197), (64, 128, 256), (64, 256, 512), (48, 384, 768), (32, 768, 1536)])
@pytest.mark.parametrize("with_ln_bias", [False, True])
def test_gpu_pair_swiglu_wide_parity(dtype_name: str, m: int, c: int, h: int, with_ln_bias: bool) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    dev = torch.device("mps")
    torch.manual_seed(7)
    x = (torch.randn(m, c) * 0.25).to(device=dev, dtype=dt)
    wg = (torch.randn(h, c) * 0.1).to(device=dev, dtype=dt)
    wv = (torch.randn(h, c) * 0.1).to(device=dev, dtype=dt)
    wd = (torch.randn(c, h) * 0.1).to(device=dev, dtype=dt)
    lg = (1.0 + 0.1 * torch.randn(c)).to(device=dev, dtype=torch.float32)
    lb = (0.1 * torch.randn(c)).to(device=dev, dtype=torch.float32) if with_ln_bias else None
    bd = (0.05 * torch.randn(c)).to(device=dev, dtype=torch.float32)

    out = mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb, b_down=bd, residual=x)
    ref = mps_dispatch._pair_swiglu_ref(x, lg, lb, wg, wv, wd, bd, x, 1e-5)
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16", "f32"])
@pytest.mark.parametrize("c", [128, 256])
def test_gpu_pair_relu_parity(dtype_name: str, c: int) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dtype_name]
    dev = torch.device("mps")
    torch.manual_seed(11)
    m = 73
    h = c * 2
    x = (torch.randn(m, c) * 0.25).to(device=dev, dtype=dt)
    w1 = (torch.randn(h, c) * 0.1).to(device=dev, dtype=dt)
    b1 = (torch.randn(h) * 0.05).to(device=dev, dtype=dt)
    w2 = (torch.randn(c, h) * 0.1).to(device=dev, dtype=dt)
    b2 = (torch.randn(c) * 0.05).to(device=dev, dtype=dt)
    lg = (1.0 + 0.1 * torch.randn(c)).to(device=dev, dtype=torch.float32)
    lb = (0.1 * torch.randn(c)).to(device=dev, dtype=torch.float32)

    out = mps_dispatch.pair_relu(x, w1, w2, ln_gamma=lg, ln_beta=lb, b1=b1, b2=b2, residual=x)
    ref = mps_dispatch._pair_relu_ref(x, lg, lb, w1, b1, w2, b2, x, 1e-5)
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999


@pytest.mark.gpu
@pytest.mark.parametrize("disable_msl4", ["0", "1"])
@pytest.mark.parametrize("d", [16, 32, 64])
@pytest.mark.parametrize("seq_len", [17, 35, 127, 255])
@pytest.mark.parametrize("is_ending", [False, True])
@pytest.mark.parametrize("bias_bhlh", [False, True])
def test_gpu_triattn_fwd_m4_vs_sg_parity(
    monkeypatch: pytest.MonkeyPatch,
    disable_msl4: str,
    d: int,
    seq_len: int,
    is_ending: bool,
    bias_bhlh: bool,
) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    monkeypatch.setenv("AFM_METAL_DISABLE_MSL4", disable_msl4)
    dev = torch.device("mps")
    dt = torch.bfloat16
    bsz, h = 1, 4
    torch.manual_seed(17)
    q = (torch.randn(bsz, seq_len, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    k = (torch.randn(bsz, seq_len, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    v = (torch.randn(bsz, seq_len, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    pb_shape = (bsz, h, seq_len, seq_len) if bias_bhlh else (bsz, seq_len, seq_len, h)
    pb = (torch.randn(*pb_shape) * 0.2).to(device=dev, dtype=dt)
    gate = (torch.randn(bsz, seq_len, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    mask = torch.ones(bsz, seq_len, seq_len, device=dev, dtype=torch.float32)
    mask[:, -2:, :] = 0.0
    mask[:, :, -2:] = 0.0
    k = k.clone()
    v = v.clone()
    k[:, -2:, :] = float("nan")
    k[:, :, -2:] = float("nan")
    v[:, -2:, :] = float("nan")
    v[:, :, -2:] = float("nan")

    out, lse = mps_dispatch.triattn_fwd(
        q, k, v, pair_bias=pb, mask=mask, gate=gate,
        is_ending=is_ending, bias_bhlh=bias_bhlh, write_lse=True,
    )
    ref, ref_lse = mps_dispatch._triattn_ref_with_lse(
        q, k, v, pb, mask, gate, is_ending, bias_bhlh, False, 0.0, write_lse=True
    )
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999
    valid_lse = torch.isfinite(ref_lse)
    assert torch.allclose(lse[valid_lse], ref_lse[valid_lse], atol=0.15, rtol=0.05)
    all_masked_lse = torch.isinf(ref_lse) & (ref_lse < 0)
    assert torch.all(torch.isinf(lse[all_masked_lse]) & (lse[all_masked_lse] < 0))


@pytest.mark.gpu
@pytest.mark.parametrize("d", [16, 24, 32, 48, 64, 128])
@pytest.mark.parametrize("seq_len", [35, 127, 256])
def test_gpu_single_apb_fwd_parity(d: int, seq_len: int) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dev = torch.device("mps")
    dt = torch.bfloat16
    bsz, h = 2, 4
    torch.manual_seed(23)
    q = (torch.randn(bsz, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    k = (torch.randn(bsz, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    v = (torch.randn(bsz, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    pb = (torch.randn(bsz, seq_len, seq_len, h) * 0.2).to(device=dev, dtype=dt)
    gate = (torch.randn(bsz, seq_len, h, d) * 0.3).to(device=dev, dtype=dt)
    sm = torch.ones(bsz, seq_len, device=dev, dtype=torch.float32)
    sm[1, -3:] = 0.0
    k = k.clone()
    v = v.clone()
    k[1, -3:] = float("nan")
    v[1, -3:] = float("nan")

    out, lse = mps_dispatch.single_apb_fwd(
        q, k, v, pair_bias=pb, seq_mask=sm, gate=gate, bias_bhlh=False, write_lse=True
    )
    ref, ref_lse = mps_dispatch._single_apb_ref(
        q, k, v, pb, sm, gate, False, True, 0.0
    )
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999
    valid = torch.isfinite(ref_lse)
    assert torch.allclose(lse[valid], ref_lse[valid], atol=0.15, rtol=0.05)


@pytest.mark.gpu
@pytest.mark.parametrize("is_incoming", [False, True])
@pytest.mark.parametrize("c,cm", [(128, 64), (256, 128)])
@pytest.mark.parametrize("seq_len", [17, 35, 127, 256])
def test_gpu_trimul_full_parity(is_incoming: bool, c: int, cm: int, seq_len: int) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dev = torch.device("mps")
    dt = torch.bfloat16
    bsz = 1
    torch.manual_seed(31)
    z = (torch.randn(bsz, seq_len, seq_len, c) * 0.2).to(device=dev, dtype=dt)
    mask = torch.ones(bsz, seq_len, seq_len, device=dev, dtype=torch.float32)
    mask[:, -2:, :] = 0.0
    mask[:, :, -2:] = 0.0
    z_poison = z.clone()
    z_poison[:, -2:, :] = float("nan")
    z_poison[:, :, -2:] = float("nan")
    res = (torch.randn(bsz, seq_len, seq_len, c) * 0.1).to(device=dev, dtype=dt)

    wa = (torch.randn(cm, c) * 0.08).to(device=dev, dtype=dt)
    wga = (torch.randn(cm, c) * 0.08).to(device=dev, dtype=dt)
    wb = (torch.randn(cm, c) * 0.08).to(device=dev, dtype=dt)
    wgb = (torch.randn(cm, c) * 0.08).to(device=dev, dtype=dt)
    wo = (torch.randn(c, cm) * 0.08).to(device=dev, dtype=dt)
    wg = (torch.randn(c, c) * 0.08).to(device=dev, dtype=dt)
    lig = (1.0 + 0.05 * torch.randn(c)).to(device=dev, dtype=torch.float32)
    lib = (0.05 * torch.randn(c)).to(device=dev, dtype=torch.float32)
    log_ = (1.0 + 0.05 * torch.randn(cm)).to(device=dev, dtype=torch.float32)
    lob = (0.05 * torch.randn(cm)).to(device=dev, dtype=torch.float32)

    # Exercises both single-chunk (L < 256) and quarter-blocked (L >= 256) paths automatically.
    out = mps_dispatch.trimul_full(
        z_poison, wa, wga, wb, wgb, wo, wg,
        mask=mask, ln_in_g=lig, ln_in_b=lib, ln_out_g=log_, ln_out_b=lob,
        residual=res, is_incoming=is_incoming,
    )
    ref = mps_dispatch._trimul_full_ref(
        z_poison, mask, lig, lib, wa, wga, wb, wgb, log_, lob, wo, wg, res, is_incoming, 1e-5, 1e-5
    )
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999


@pytest.mark.gpu
@pytest.mark.parametrize("kind,swiglu", [("pairformer", True), ("pair_only", True), ("esmfold2", False)])
def test_gpu_coarse_stack_e2e_and_weight_cache_hit_rate(kind: str, swiglu: bool) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch
    import torch.nn as nn

    dev = torch.device("mps")
    dt = torch.bfloat16
    bsz, seq_len = 1, 19
    c_z, c_m = 64, 32
    h_tri, d_tri = 4, 16
    c_s = 64 if kind == "pairformer" else None
    h_s, d_s = 4, 16
    n_blocks = 2
    has_offset = not swiglu

    torch.manual_seed(99)
    z = (torch.randn(bsz, seq_len, seq_len, c_z) * 0.2).to(device=dev, dtype=dt)
    s = (torch.randn(bsz, seq_len, c_s) * 0.2).to(device=dev, dtype=dt) if c_s is not None else None
    pm = torch.ones(bsz, seq_len, seq_len, device=dev, dtype=torch.float32)
    sm = torch.ones(bsz, seq_len, device=dev, dtype=torch.float32)
    w = _make_coarse_weights(
        n_blocks, c_z, c_m, h_tri, d_tri, c_s, h_s, d_s,
        swiglu=swiglu, has_offset=has_offset, device=dev, dtype=torch.float32,
    )
    arch = types.SimpleNamespace(
        op_flags=(mps_dispatch._OP_TRANS_SWIGLU if swiglu else 0),
        trans_kind="swiglu" if swiglu else "relu",
        tri_in_swap_ab=False,
        end_bias_no_transpose=False,
        n_blocks=n_blocks,
        H_tri=h_tri,
        D_tri=d_tri,
        H_s=h_s,
        D_s=d_s,
        eps=1e-5,
        norm_has_offset=has_offset,
        attn_mask_bias=-1e9,
    )
    desc = types.SimpleNamespace(arch=arch)
    mod = nn.Module()
    inputs = {"z": z, "pair_mask": pm}
    if s is not None:
        inputs["s"] = s
        inputs["seq_mask"] = sm

    GLOBAL_MPS_WEIGHT_CACHE.clear()
    GLOBAL_MPS_WEIGHT_CACHE.reset_stats()
    with torch.no_grad():
        out1 = mps_dispatch._dispatch_coarse_stack(desc, kind, mod, inputs, state=None, weights=w)
        st1 = GLOBAL_MPS_WEIGHT_CACHE.stats()
        assert st1["misses"] > 0

        GLOBAL_MPS_WEIGHT_CACHE.reset_stats()
        out2 = mps_dispatch._dispatch_coarse_stack(desc, kind, mod, inputs, state=None, weights=w)
        st2 = GLOBAL_MPS_WEIGHT_CACHE.stats()

    assert st2["hits"] > 0
    assert st2["misses"] == 0
    assert st2["hit_rate"] == 1.0

    ref = _coarse_stack_ref(
        kind, s, z, pm, sm, w,
        n_blocks=n_blocks, h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s,
        swiglu=swiglu, has_offset=has_offset,
    )
    if kind == "pairformer":
        s_out, z_out = out2
        s_ref, z_ref = ref
        assert torch.allclose(out1[0], s_out) and torch.allclose(out1[1], z_out)
        assert _cos_sim(s_out, s_ref) >= 0.999
        assert _cos_sim(z_out, z_ref) >= 0.999
    else:
        assert torch.allclose(out1, out2)
        assert _cos_sim(out2, ref) >= 0.999


@pytest.mark.gpu
def test_gpu_modular_status_m4_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    monkeypatch.delenv("AFM_METAL_DISABLE_MSL4", raising=False)
    caps = mps_build.query_metal_device_caps()
    st = mps_dispatch.modular_status()
    sg_req = (
        mps_dispatch.MOD_STATUS_GEMM_SG
        | mps_dispatch.MOD_STATUS_ATTN_SG
        | mps_dispatch.MOD_STATUS_TRIMUL_SG
    )
    assert (st & sg_req) == sg_req, f"Missing portable SG libs in modular_status={st:#x}"
    is_apple10_m4 = bool(caps.get("gpu_family_apple10")) and bool(
        caps.get("supports_mpp_matmul2d_bf16") or caps.get("supports_mpp_matmul2d_f16")
    )
    if is_apple10_m4:
        m4_req = (
            mps_dispatch.MOD_STATUS_GEMM_M4
            | mps_dispatch.MOD_STATUS_ATTN_M4
            | mps_dispatch.MOD_STATUS_TRIMUL_M4
        )
        assert (st & m4_req) == m4_req, (
            f"Missing Metal 4 libs on Apple10: modular_status={st:#x}, caps={caps}"
        )


@pytest.mark.gpu
@pytest.mark.parametrize("with_in_ln", [False, True])
def test_gpu_trimul_full_direct_cabi_masked_nan_safety(with_in_ln: bool) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dev = torch.device("mps")
    dt = torch.bfloat16
    bsz, seq_len, c, cm = 1, 19, 64, 32
    torch.manual_seed(41)
    z = (torch.randn(bsz, seq_len, seq_len, c) * 0.2).to(device=dev, dtype=dt)
    mask = torch.ones(bsz, seq_len, seq_len, device=dev, dtype=torch.float32)
    mask[:, -3:, :] = 0.0
    mask[:, :, -3:] = 0.0
    # An isolated masked pair can still have a nonzero contraction through other pairs.
    mask[:, 0, 1] = 0.0
    z_poison = z.clone()
    z_poison[:, -3:, :] = float("nan")
    z_poison[:, :, -3:] = float("nan")
    z_poison[:, 0, 1] = float("nan")
    clean_res = (torch.randn(bsz, seq_len, seq_len, c) * 0.1).to(device=dev, dtype=dt)
    wa, wga, wb, wgb = ((torch.randn(cm, c) * 0.08).to(device=dev, dtype=dt) for _ in range(4))
    wo = (torch.randn(c, cm) * 0.08).to(device=dev, dtype=dt)
    wg = (torch.randn(c, c) * 0.08).to(device=dev, dtype=dt)
    lig = (1.0 + 0.05 * torch.randn(c)).to(device=dev, dtype=torch.float32) if with_in_ln else None
    lib = torch.ones(c, device=dev, dtype=torch.float32) if with_in_ln else None
    log_ = (1.0 + 0.05 * torch.randn(cm)).to(device=dev, dtype=torch.float32)

    # Bridge no longer pre-masks z: raw NaN rows reach afm_trimul_sanitize_ln_* directly in C-ABI.
    out = mps_dispatch.trimul_full(
        z_poison, wa, wga, wb, wgb, wo, wg,
        mask=mask, ln_in_g=lig, ln_in_b=lib, ln_out_g=log_, residual=clean_res,
    )
    ref = mps_dispatch._trimul_full_ref(
        z_poison, mask, lig, lib, wa, wga, wb, wgb, log_, None, wo, wg, clean_res, False, 1e-5, 1e-5
    )
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert torch.isnan(z_poison[:, -3:, :]).all()
    # Check this gate separately so tensor-wide error cannot hide a dropped LN bias.
    assert _rel_l2(out[:, 0, 1], ref[:, 0, 1]) <= rel_tol
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16"])
def test_gpu_pair_swiglu_fp32_b_down_exact_rounding(dtype_name: str) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    dev = torch.device("mps")
    m, c, h = 64, 128, 64
    x = torch.ones((m, c), device=dev, dtype=dt)
    wg = torch.zeros((h, c), device=dev, dtype=dt)
    wv = torch.zeros((h, c), device=dev, dtype=dt)
    wd = torch.zeros((c, h), device=dev, dtype=dt)
    # silu(128.0) * (-16.0) == -2048.0 exact in FP32; b_down = 2049.0 rounds to 2048.0 if cast to bf16/f16.
    wg[0, 0] = 128.0
    wv[0, 0] = -16.0
    wd[:, 0] = 1.0
    bd = torch.full((c,), 2049.0, device=dev, dtype=torch.float32)

    out = mps_dispatch.pair_swiglu(x, wg, wv, wd, b_down=bd)
    assert torch.isfinite(out).all()
    assert torch.all(out.float() == 1.0), f"Expected exact 1.0 from -2048 + 2049 FP32, got {out[0, :4]}"


@pytest.mark.gpu
@pytest.mark.parametrize("is_incoming", [False, True])
def test_gpu_trimul_full_fractional_mask_parity(is_incoming: bool) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dev = torch.device("mps")
    dt = torch.bfloat16
    bsz, seq_len, c, cm = 1, 19, 64, 32
    torch.manual_seed(53)
    z = (torch.randn(bsz, seq_len, seq_len, c) * 0.2).to(device=dev, dtype=dt)
    mask = torch.full((bsz, seq_len, seq_len), 0.5, device=dev, dtype=torch.float32)
    mask[:, -2:, :] = 0.0
    mask[:, :, -2:] = 0.0
    mask[:, :4, :4] = 1.0
    z_p = z.clone()
    z_p[:, -2:, :] = float("nan")
    z_p[:, :, -2:] = float("nan")
    wa, wga, wb, wgb = ((torch.randn(cm, c) * 0.08).to(device=dev, dtype=dt) for _ in range(4))
    wo = (torch.randn(c, cm) * 0.08).to(device=dev, dtype=dt)
    wg = (torch.randn(c, c) * 0.08).to(device=dev, dtype=dt)
    lig = (1.0 + 0.05 * torch.randn(c)).to(device=dev, dtype=torch.float32)
    lib = (0.05 * torch.randn(c)).to(device=dev, dtype=torch.float32)

    out = mps_dispatch.trimul_full(
        z_p, wa, wga, wb, wgb, wo, wg,
        mask=mask, ln_in_g=lig, ln_in_b=lib, is_incoming=is_incoming,
    )
    ref = mps_dispatch._trimul_full_ref(
        z_p, mask, lig, lib, wa, wga, wb, wgb, None, None, wo, wg, None, is_incoming, 1e-5, 1e-5
    )
    rel_tol, _ = _tol_for_dtype(dt)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) <= rel_tol
    assert _cos_sim(out, ref) >= 0.999
