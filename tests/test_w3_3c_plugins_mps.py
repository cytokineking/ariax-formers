# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 3C tests: PyTorch MPS bridge, `_mps_dispatch.py` Wave 3A/3B ops, and ecosystem plugins.

CPU tests (`-k cpu`) NEVER initialize Metal/MPS or touch the GPU.
GPU tests (`@pytest.mark.gpu`) are executed live on Apple M5 Max.
"""
from __future__ import annotations

import os
import types

import pytest


def _has_live_mps() -> bool:
    try:
        import torch

        return bool(
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and os.environ.get("AFM_DISABLE_MPS_TESTS") != "1"
        )
    except Exception:
        return False


def test_cpu_mps_dispatch_lazy_and_exports() -> None:
    from ariax_formers.metal import _mps_dispatch

    for name in (
        "opm_fwd",
        "msa_pwa_fwd",
        "msa_attn_fwd",
        "msa_stack_fwd",
        "template_stack_fwd",
        "adaln_fwd",
        "cond_trans_fwd",
        "atom_window_attn_fwd",
        "diff_transformer_fwd",
        "horn_align_fwd",
        "edm_step_fwd",
        "dispatch_plugin_msa_stack",
        "dispatch_plugin_template_stack",
        "dispatch_plugin_diff_transformer",
        "dispatch_plugin_cond_trans",
        "dispatch_plugin_atom_window_attn",
    ):
        assert callable(getattr(_mps_dispatch, name, None)), f"missing {name}"


def test_cpu_mps_dispatch_wave3_cpu_refs_and_guards() -> None:
    import numpy as np
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    torch.manual_seed(101)

    # 1. OPM (AF3 bias_after_mean vs AF2, NaN-masked row safety)
    B, S, L, C_m, C_o, C_z = 1, 8, 5, 8, 4, 6
    m = torch.randn(B, S, L, C_m)
    m_mask = torch.ones(B, S, L)
    m_mask[0, 3, :] = 0.0
    m[0, 3, :, :] = float("nan")
    w_a = torch.randn(C_o, C_m) * 0.1
    w_b = torch.randn(C_o, C_m) * 0.1
    w_out = torch.randn(C_z, C_o * C_o) * 0.1
    b_out = torch.randn(C_z) * 0.1
    z_in = torch.randn(B, L, L, C_z)
    o_af3 = md.opm_fwd(
        m, w_a, w_b, w_out, b_out=b_out, msa_mask=m_mask, z_in=z_in, flags=md.OPM_FLAG_BIAS_AFTER_MEAN
    )
    o_af2 = md.opm_fwd(
        m, w_a, w_b, w_out, b_out=b_out, msa_mask=m_mask, z_in=z_in, flags=0
    )
    assert torch.isfinite(o_af3).all() and torch.isfinite(o_af2).all()
    assert not torch.allclose(o_af3, o_af2)

    # 2. PWA (all-masked row returns exact finite 0 when !ADD_RESIDUAL)
    m_clean = torch.randn(B, S, L, C_m)
    z = torch.randn(B, L, L, C_z)
    pm = torch.ones(B, L, L)
    pm[0, 2, :] = 0.0
    pwa = md.msa_pwa_fwd(
        m_clean, z,
        torch.randn(8, C_m) * 0.1, torch.randn(8, C_m) * 0.1,
        torch.randn(2, C_z) * 0.1, torch.randn(C_m, 8) * 0.1,
        pair_mask=pm, flags=0,
    )
    assert torch.isfinite(pwa).all()
    assert torch.equal(pwa[0, :, 2, :], torch.zeros(S, C_m))

    # 3. MSA row/col attention (with LSE)
    q = torch.randn(B, S, L, 2, 8)
    k = torch.randn(B, S, L, 2, 8)
    v = torch.randn(B, S, L, 2, 8)
    pb = torch.randn(B, L, L, 2) * 0.1
    out_r, lse_r = md.msa_attn_fwd(q, k, v, pair_bias=pb, mask=m_mask, is_col=False, write_lse=True)
    out_c, lse_c = md.msa_attn_fwd(q, k, v, mask=m_mask, is_col=True, write_lse=True)
    assert torch.isfinite(out_r).all() and lse_r.shape == (B, S, L, 2)
    assert torch.isfinite(out_c).all() and lse_c.shape == (B, S, L, 2)

    # 4. AdaLN & CondTrans (standard SwiGLU) + double-gated decline
    x = torch.randn(7, 16)
    sc = torch.randn(7, 12)
    w_s = torch.randn(16, 12) * 0.1
    w_b = torch.randn(16, 12) * 0.1
    ad_out = md.adaln_fwd(x, s_cond=sc, w_s=w_s, w_b=w_b)
    assert ad_out.shape == x.shape and torch.isfinite(ad_out).all()
    ct_out = md.cond_trans_fwd(
        x, sc, w_s, w_b,
        torch.randn(32, 16) * 0.1, torch.randn(32, 16) * 0.1,
        torch.randn(16, 32) * 0.1, torch.randn(16, 12) * 0.1,
    )
    assert ct_out.shape == x.shape and torch.isfinite(ct_out).all()
    assert md.dispatch_plugin_cond_trans(
        types.SimpleNamespace(training=False), x, sc,
        w_s=w_s, w_b=w_b,
        w_gate=torch.randn(32, 16), w_val=torch.randn(32, 16),
        w_down=torch.randn(16, 32), w_out_gate=torch.randn(16, 12),
        is_double_gated=True,
    ) is None

    # 5. AtomWindowAttention (block-local & SWA)
    qa = torch.randn(1, 2, 8, 2, 8)
    ka = torch.randn(1, 2, 12, 2, 8)
    va = torch.randn(1, 2, 12, 2, 8)
    ao, al = md.atom_window_attn_fwd(qa, ka, va, write_lse=True)
    assert ao.shape == qa.shape and al.shape == (1, 2, 8, 2) and torch.isfinite(ao).all()
    qs = torch.randn(1, 20, 2, 8)
    so, sl = md.atom_window_attn_fwd(
        qs, qs, qs, flags=md.AWATTN_FLAG_SLIDING_WINDOW, window_radius=4, write_lse=True
    )
    assert so.shape == qs.shape and sl.shape == (1, 20, 2) and torch.isfinite(so).all()

    # 6. Horn alignment det(R) == +1 on reflection & NaN zero-weight atom
    src = torch.randn(2, 16, 3)
    dst = src.clone()
    dst[:, :, 0] *= -1.0
    src_nan = torch.cat([src, torch.full((2, 1, 3), float("nan"))], dim=1)
    dst_nan = torch.cat([dst, torch.full((2, 1, 3), float("nan"))], dim=1)
    w_nan = torch.cat([torch.ones(2, 16), torch.zeros(2, 1)], dim=1)
    al_h, rot_h, tr_h = md.horn_align_fwd(src_nan, dst_nan, weights=w_nan)
    assert torch.isfinite(al_h[:, :16]).all() and tr_h.shape == (2, 3)
    for bi in range(2):
        assert abs(float(np.linalg.det(rot_h[bi].double().numpy())) - 1.0) <= 1e-5

    # 7. EDM ThreeFry determinism & HEUN rejection
    xe = torch.randn(2, 9, 3)
    xde = torch.randn(2, 9, 3)
    sched = torch.tensor([8.0, 4.0, 1.0, 0.0], dtype=torch.float32)
    xn1, xh1, th1 = md.edm_step_fwd(xe, xde, sched, 0, key0=11, key1=22, key2=33, key3=0, gamma=0.2, sigma_data=16.0)
    xn2, xh2, th2 = md.edm_step_fwd(xe, xde, sched, 0, key0=11, key1=22, key2=33, key3=0, gamma=0.2, sigma_data=16.0)
    xn3, _, _ = md.edm_step_fwd(xe, xde, sched, 0, key0=11, key1=22, key2=33, key3=9, gamma=0.2, sigma_data=16.0)
    assert torch.equal(xn1, xn2) and torch.equal(xh1, xh2) and torch.equal(th1, th2)
    assert not torch.equal(xn1, xn3)
    with pytest.raises(ValueError, match="HEUN_CORRECT"):
        md.edm_step_fwd(xe, xde, sched, 0, flags=md.EDM_FLAG_HEUN_CORRECT | md.EDM_FLAG_DO_EULER_STEP)

    # 8. Autograd & non-binary mask safety in high-level dispatch helpers
    fake_mod = types.SimpleNamespace(training=False)
    assert md.dispatch_plugin_msa_stack(fake_mod, m_clean, z, weights={}, n_blocks=1, h_pwa=2, d_pwa=4) is None
    assert md.dispatch_plugin_template_stack(fake_mod, torch.randn(1, 2, 4, 4, 8), weights={}, n_blocks=1) is None
    assert md.dispatch_plugin_diff_transformer(
        fake_mod, torch.randn(1, 4, 8), torch.randn(1, 4, 8), weights={}, n_blocks=1, n_heads=2, head_dim=4
    ) is None
    assert md.dispatch_plugin_atom_window_attn(fake_mod, qa, ka, va) is None
    assert not md._is_binary_mask_tensor(torch.tensor([0.0, 0.5, 1.0]))
    assert md._is_binary_mask_tensor(torch.tensor([0.0, 1.0]))


def test_cpu_mps_build_includes_wave3_engines_and_headers() -> None:
    from ariax_formers.metal import mps_build

    files = mps_build.metal_source_files()
    assert "msa_header" in files and files["msa_header"].name == "afm_metal_msa_v1.h"
    assert "diffusion_header" in files and files["diffusion_header"].name == "afm_metal_diffusion_v1.h"
    assert "engine/afm_metal_msa.mm" in files
    assert "engine/afm_metal_diffusion.mm" in files
    for expected in (
        "afm_msa_template_m4.metal",
        "afm_msa_template_sg.metal",
        "afm_diffusion_atom_m4.metal",
        "afm_diffusion_atom_sg.metal",
        "afm_gemm_m4.metal",
    ):
        assert any(p.name == expected for p in files.values()), f"missing {expected} in build digest"


def test_cpu_ecosystem_plugins_import_and_mps_wiring() -> None:
    import importlib
    import inspect

    plugin_names = (
        "boltz2",
        "protenix",
        "openfold3",
        "boltzgen",
        "bioemu2",
        "chai1_eager",
        "mol1",
        "opendde",
        "promera2",
        "rf3_rfd3",
        "rfd4_proteina",
    )
    for name in plugin_names:
        mod = importlib.import_module(f"ariax_formers.plugins.{name}")
        assert mod is not None

    b2_src = inspect.getsource(importlib.import_module("ariax_formers.plugins.boltz2"))
    px_src = inspect.getsource(importlib.import_module("ariax_formers.plugins.protenix"))
    of3_src = inspect.getsource(importlib.import_module("ariax_formers.plugins.openfold3"))
    bg_src = inspect.getsource(importlib.import_module("ariax_formers.plugins.boltzgen"))

    assert "dispatch_plugin_msa_stack" in b2_src
    assert "dispatch_plugin_diff_transformer" in b2_src
    assert "horn_align_fwd" in b2_src
    assert "dispatch_plugin_msa_stack" in px_src
    assert "opm_bias_after_mean=False" in px_src
    assert "dispatch_plugin_msa_stack" in of3_src
    assert "dispatch_plugin_pair_stack" in bg_src
    assert "mps_double_gated_cond_trans_unsupported" in bg_src


def test_cpu_msa_and_diff_autograd_fall_back_safely() -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    m = torch.randn(1, 4, 5, 8, requires_grad=True)
    w_a = torch.randn(4, 8, requires_grad=True)
    w_b = torch.randn(4, 8, requires_grad=True)
    w_out = torch.randn(6, 16, requires_grad=True)
    out = md.opm_fwd(m, w_a, w_b, w_out)
    out.sum().backward()
    assert m.grad is not None and w_a.grad is not None

    x = torch.randn(4, 8, requires_grad=True)
    s = torch.randn(4, 8, requires_grad=True)
    ws = torch.randn(8, 8, requires_grad=True)
    wb = torch.randn(8, 8, requires_grad=True)
    ad = md.adaln_fwd(x, s_cond=s, w_s=ws, w_b=wb)
    ad.sum().backward()
    assert x.grad is not None and s.grad is not None


@pytest.mark.gpu
@pytest.mark.skipif(not _has_live_mps(), reason="Requires live Apple Silicon MPS/Metal GPU")
def test_gpu_w3_3c_plugin_helpers_mps() -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    assert md.is_mps_native_available(auto_build=True, require_experimental_flag=False)
    ext = md._get_ext(require=True, auto_build=True)
    for op_name in (
        "opm_fwd",
        "msa_pwa_fwd",
        "msa_attn_fwd",
        "msa_stack_fwd",
        "template_stack_fwd",
        "adaln_fwd",
        "cond_trans_fwd",
        "atom_window_attn_fwd",
        "diff_transformer_fwd",
        "horn_align_fwd",
        "edm_step_fwd",
    ):
        assert hasattr(ext, op_name), f"missing torch.ops.ariax_formers_mps.{op_name}"

    x_src = torch.randn(2, 32, 3, device="mps", dtype=torch.float32)
    x_dst = torch.randn(2, 32, 3, device="mps", dtype=torch.float32)
    al, rot, tr = md.horn_align_fwd(x_src, x_dst)
    assert al.device.type == "mps" and rot.shape == (2, 3, 3) and tr.shape == (2, 3)
