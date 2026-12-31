# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 12 Track I integration tests: exports, bridge hygiene, ops & CPU refs."""
from __future__ import annotations

from ariax_formers.core.paths import csrc_root
import torch
from ariax_formers.plugins import list_plugins
from ariax_formers.torch import ops as torch_ops


def test_w12_track_i_exports_bridge_hygiene_and_mxfp8_flag() -> None:
    ver_text = (csrc_root() / "core" / "abi" / "afm_core.ver").read_text(encoding="utf-8")
    assert "afm_esmc_*;" in ver_text
    assert "afm_mpnn_*;" in ver_text
    assert ver_text.index("afm_esmc_*;") < ver_text.index("afm_mpnn_*;")

    bridge_text = (csrc_root() / "torch_ext" / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "TORCH_LIBRARY" not in bridge_text
    for sym in (
        "afm_torch_pf_capabilities_v2",
        "afm_torch_bias_projection_pack_v2",
        "afm_torch_diff_precompute_biases_v2",
        "afm_torch_atom_query_v2",
        "afm_torch_atom_fwd_v2",
        "afm_torch_boltzgen_cond_trans_fwd_f32",
        "afm_torch_esmc_capabilities",
        "afm_torch_esmc_capabilities_v2",
        "afm_torch_esmc_slab_layout",
        "afm_torch_mpnn_query_sizes",
        "afm_torch_mpnn_slab_offsets",
        "afm_torch_mpnn_encode_fwd",
        "afm_torch_mpnn_decode_sample_fwd",
        "afm_torch_mpnn_sample_fwd",
    ):
        assert f'"{sym}"' in bridge_text, f"Missing pybind11 export {sym}"

    # Verify Astra #13 double-swap fix: assign_trans_field always stores g_ptr in w_a and u_ptr in w_b.
    assert "dst.w_a = static_cast<const void*>(g_ptr);" in bridge_text
    assert "dst.w_b = static_cast<const void*>(u_ptr);" in bridge_text
    assert "swap_swiglu_ab ? u_ptr" not in bridge_text

    # Verify Blackwell double-gate MXFP8 enabled.
    pf_eng = (csrc_root() / "core" / "engine" / "pairformer_engine.cpp").read_text(encoding="utf-8")
    assert "const bool allow_dg_mxfp8 = true;" in pf_eng

    # Verify jax/build.py auto-discovers mpnn_sample_tu.cu and torch/build.py hashes all 3 ABI headers.
    assert (csrc_root() / "core" / "kernels" / "common" / "mpnn_sample_tu.cu").is_file()
    tb_text = (csrc_root().parent / "python" / "ariax_formers" / "torch" / "build.py").read_text(encoding="utf-8")
    assert "afm_esmc_api.h" in tb_text and "afm_mpnn_api.h" in tb_text

    assert "mpnn" in list_plugins()
    # Ensure no bare "model_utils" leaked into Layer-2 _STATIC_TRIGGER_NAMES.
    from ariax_formers._hook import sitecustomize as afm_hook

    assert "model_utils" not in afm_hook._STATIC_TRIGGER_NAMES


def test_w12_track_i_esmc_key_mask_u8_all_masked_fwd_bwd() -> None:
    torch.manual_seed(11)
    assert int(torch_ops.EsmcSeqIdKind.KEY_MASK_U8) == 3
    d, h, ff = 64, 1, 128
    layer = {
        "attn_ln_w": torch.ones(d),
        "attn_ln_b": torch.zeros(d),
        "w_qkv": torch.randn(3 * d, d) * 0.05,
        "b_qkv": torch.zeros(3 * d),
        "w_o": torch.randn(d, d) * 0.05,
        "b_o": torch.zeros(d),
        "ffn_ln_w": torch.ones(d),
        "ffn_ln_b": torch.zeros(d),
        "w_12": torch.randn(ff, d) * 0.05,
        "b_up": torch.zeros(ff),
        "w_3": torch.randn(d, ff) * 0.05,
        "b_down": torch.zeros(d),
    }
    slab = torch_ops.pack_esmc_slab(
        [layer], device="cpu", d_model=d, n_heads=h, ff_hidden=ff,
        attn_ln_has_bias=True, ffn_ln_has_bias=True, op_flags=int(torch_ops.ESM2_OP_FLAGS),
    )
    ws = torch.empty((0,), dtype=torch.uint8)
    x = torch.randn(2, 5, d, requires_grad=True)
    key_mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.uint8)
    out, _, _ = torch_ops.esm2_forward(
        x, slab, ws, n_layers=1, n_heads=h, ff_hidden=ff, sequence_id=key_mask, x_out_is_fp32=True,
    )
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_w12_track_i_pairformer_extra_single_attn_bias_and_boltzgen_f32() -> None:
    torch.manual_seed(23)
    schemas = [str(s) for s in torch._C._jit_get_schemas_for_operator("ariax_formers::pairformer_fwd")]
    assert any("extra_single_attn_bias" in s for s in schemas)

    cs, cz, l_len, h_s, d_s = 16, 8, 4, 2, 8
    weights = {
        "b0.tz.ln.w": torch.ones(cz), "b0.tz.ln.b": torch.zeros(cz),
        "b0.tz.w1.w": torch.randn(cz * 2, cz) * 0.1, "b0.tz.w2.w": torch.randn(cz, cz * 2) * 0.1,
        "b0.apb.ln_s.w": torch.ones(cs), "b0.apb.ln_s.b": torch.zeros(cs),
        "b0.apb.ln_z.w": torch.ones(cz), "b0.apb.ln_z.b": torch.zeros(cz),
        "b0.apb.z.w": torch.randn(h_s, cz) * 0.1,
        "b0.apb.q.w": torch.randn(h_s * d_s, cs) * 0.1,
        "b0.apb.k.w": torch.randn(h_s * d_s, cs) * 0.1,
        "b0.apb.v.w": torch.randn(h_s * d_s, cs) * 0.1,
        "b0.apb.g.w": torch.randn(h_s * d_s, cs) * 0.1,
        "b0.apb.o.w": torch.randn(cs, h_s * d_s) * 0.1,
        "b0.ts.ln.w": torch.ones(cs), "b0.ts.ln.b": torch.zeros(cs),
        "b0.ts.w1.w": torch.randn(cs * 2, cs) * 0.1, "b0.ts.w2.w": torch.randn(cs, cs * 2) * 0.1,
    }
    flags = int(torch_ops.OpFlag.SKIP_TRIMUL | torch_ops.OpFlag.SKIP_TRIATTN | torch_ops.OpFlag.SINGLE_APB)
    slab = torch_ops.pack_ref_slab(weights, model_kind=int(torch_ops.ModelKind.AF3), op_flags=flags, n_blocks=1, device="cpu")
    ws = torch.empty((0,), dtype=torch.uint8)
    s = torch.randn(1, l_len, cs, requires_grad=True)
    z = torch.randn(1, l_len, l_len, cz, requires_grad=True)
    sm = torch.ones(1, l_len)
    pm = torch.ones(1, l_len, l_len)
    extra_sb = torch.randn(l_len, l_len)
    s0, _, _ = torch_ops.pairformer_fwd(
        s, z, sm, pm, slab, ws, int(torch_ops.ModelKind.AF3), flags, 1, cz, 0, 0, h_s, d_s, cz * 2, cs * 2, 1e-5, -1e6, True, True, 0, None,
    )
    s1, z1, _ = torch_ops.pairformer_fwd(
        s, z, sm, pm, slab, ws, int(torch_ops.ModelKind.AF3), flags, 1, cz, 0, 0, h_s, d_s, cz * 2, cs * 2, 1e-5, -1e6, True, True, 0, extra_sb,
    )
    assert (s1 - s0).abs().max().item() > 1e-4
    (s1.sum() + z1.sum()).backward()
    assert s.grad is not None and z.grad is not None
    assert torch.isfinite(s.grad).all() and torch.isfinite(z.grad).all()

    # BoltzGen strict FP32 ConditionedTransitionBlock op + meta check.
    ca, cc, hid = 8, 6, 12
    a_in = torch.randn(1, 3, ca, dtype=torch.float32)
    s_in = torch.randn(1, 3, cc, dtype=torch.float32)
    args = (
        a_in, s_in, torch.ones(cc), torch.randn(ca, cc) * 0.1, torch.zeros(ca),
        torch.randn(ca, cc) * 0.1, torch.randn(2 * hid, ca) * 0.1, torch.randn(hid, ca) * 0.1,
        torch.randn(ca, hid) * 0.1, torch.randn(ca, cc) * 0.1, torch.zeros(ca),
        torch.empty((0,)), torch.empty((0,)), torch.empty((0,)), ws,
    )
    out_f32 = torch_ops.boltzgen_cond_trans_fwd_f32(*args)
    assert out_f32.dtype == torch.float32 and out_f32.shape == a_in.shape
    meta_out = torch_ops.boltzgen_cond_trans_fwd_f32(*(t.to("meta") for t in args))
    assert meta_out.device.type == "meta" and meta_out.shape == a_in.shape


def test_w12_track_i_bias_proj_v2_edm_and_mpnn_custom_ops() -> None:
    torch.manual_seed(37)
    nb, hs, cz, seq_len = 2, 4, 8, 5
    ws = torch.empty((0,), dtype=torch.uint8)
    proj_w = [
        {"ln_z_s": torch.ones(cz), "ln_z_b": torch.zeros(cz), "z_proj_w": torch.randn(hs, cz) * 0.1}
        for _ in range(nb)
    ]
    pslab = torch_ops.bias_projection_pack_v2(proj_w, num_blocks=nb, c_z=cz, h_s=hs, device="cpu")
    z = torch.randn(seq_len, seq_len, cz)
    b0, sc0 = torch_ops.diff_precompute_biases_v2(z, pslab, n_blocks=nb, h_s=hs, use_e4m3=False)
    assert b0.shape == (nb, hs, seq_len, seq_len) and sc0.numel() == 0
    b1, sc1 = torch_ops.diff_precompute_biases_v2(
        torch.randn(seq_len, seq_len, nb * hs), None, n_blocks=nb, h_s=hs, source_layout=1, use_e4m3=True,
    )
    assert b1.dtype == torch.float8_e4m3fn and sc1.shape == (nb, hs)
    b2, _ = torch_ops.diff_precompute_biases_v2(
        torch.randn(nb, hs, seq_len, seq_len), None, n_blocks=nb, h_s=hs, source_layout=2, use_e4m3=False,
    )
    assert b2.shape == (nb, hs, seq_len, seq_len)

    # EDM step update with noise=None and gamma_policy=1.
    x = torch.randn(2, 4, 3)
    xd = torch.randn(2, 4, 3)
    sched = torch.tensor([1.5, 0.5, 0.0], dtype=torch.float32)
    y0 = torch_ops.diff_edm_step_update(x, xd, None, sched, 0, gamma0=0.8, gamma_min=1.0, gamma_policy=0)
    y1 = torch_ops.diff_edm_step_update(x, xd, None, sched, 0, gamma0=0.8, gamma_min=1.0, gamma_policy=1)
    assert torch.isfinite(y0).all() and torch.isfinite(y1).all()
    assert (y0 - y1).abs().max().item() > 1e-4

    # Track C MPNN custom_ops meta + CPU fallback.
    from ariax_formers.plugins import mpnn as mpnn_plugin

    offs = mpnn_plugin.compute_slab_offsets(is_bf16=False)
    slab = torch.zeros((offs["slab_bytes"],), dtype=torch.uint8)
    bb = torch.randn(1, 4, 4, 3)
    mask = torch.ones(1, 4)
    r_idx = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    c_lbl = torch.zeros(1, 4, dtype=torch.int32)
    c_mask = torch.ones(1, 4)
    s_true = torch.zeros(1, 4, dtype=torch.int32)
    d_ord = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    flags = int(mpnn_plugin.MpnnFlags.SHARED_GRAPH | mpnn_plugin.MpnnFlags.RETURN_PROBS | mpnn_plugin.MpnnFlags.RETURN_LOG_PROBS)
    hv, he, ei = torch_ops.mpnn_encode_fwd(slab, bb, mask, r_idx, c_lbl, 4, 0)
    assert hv.shape == (1, 4, 128) and he.shape == (1, 4, 4, 128) and ei.dtype == torch.int32
    s_out, probs, lps = torch_ops.mpnn_decode_sample_fwd(
        slab, hv, he, ei, mask, c_mask, s_true, d_ord, None, None, None, None, None, None, None,
        123, 0, 0, flags,
    )
    assert s_out.dtype == torch.int32 and probs.shape == (1, 4, 21) and lps.shape == (1, 4, 21)
    s2, p2, lp2 = torch_ops.mpnn_sample_fwd(
        slab, bb, mask, r_idx, c_lbl, c_mask, s_true, d_ord, None, None, None, None, None, None, None,
        123, 0, 4, 0, flags,
    )
    assert torch.equal(s_out, s2) and torch.allclose(probs, p2) and torch.allclose(lps, lp2)
    # Meta/fake dispatch check.
    ms, mp, mlp = torch_ops.mpnn_sample_fwd(
        slab.to("meta"), bb.to("meta"), mask.to("meta"), r_idx.to("meta"), c_lbl.to("meta"),
        c_mask.to("meta"), s_true.to("meta"), d_ord.to("meta"), None, None, None, None, None, None, None,
        123, 0, 4, 0, flags,
    )
    assert ms.device.type == "meta" and mp.shape == (1, 4, 21) and mlp.shape == (1, 4, 21)
