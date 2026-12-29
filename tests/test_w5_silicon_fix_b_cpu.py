# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU regression suite for W5-SILICON-FIX-B (Gate 5 live-silicon defects).

Covers:
  1. Defect 1: Optional BoltzGen (``AFM_TEST_BOLTZGEN_SRC``) MiniformerModule & MiniformerNoSeqModule
     FP32 output promotion under BF16 autocast / BF16 inputs, non-boltzgen mock
     dtype preservation, lossless unconvert() restoration, and upstream
     boltzgen/model/layers/dropout.py:93 BF16 rand_like==0.0 exact-zero behavior.
  2. Defect 2: Geometrically consistent multi-block BF16 verify=True tolerance
     calibration (Protenix v1/v2 16-blk fwd, Boltz-2 16-blk bwd, 32/64-blk trunks)
     with strict zero-tolerance auto-revert on non-finite values, dtype/shape
     mismatches, masked-region leaks, and low cosine similarity.
  3. Defect 3: Persistent non-inference cuBLAS workspace caching (no ephemeral clone
     pointer dangling in PfScopedCublas), afm_torch_bridge.cpp defensive guards,
     and sequential multi-model convert/run/unconvert/gc cache lifecycle.
"""
from __future__ import annotations

import gc
import importlib
import math
import os
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from ariax_formers.plugins import boltz2 as bg_b2_plugin
from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

afm_convert = importlib.import_module("ariax_formers.torch.convert")

REPO_ROOT = Path(__file__).resolve().parents[1]
_BOLTZGEN_SRC_ENV = os.environ.get("AFM_TEST_BOLTZGEN_SRC") or ""
BOLTZGEN_SRC = Path(_BOLTZGEN_SRC_ENV) if _BOLTZGEN_SRC_ENV else None


def _import_real_boltzgen_miniformer() -> tuple[type[Any], type[Any]]:
    if BOLTZGEN_SRC is None or not BOLTZGEN_SRC.is_dir():
        pytest.skip("Optional BoltzGen checkout not present (set AFM_TEST_BOLTZGEN_SRC)")
    if str(BOLTZGEN_SRC) not in sys.path:
        sys.path.insert(0, str(BOLTZGEN_SRC))
    try:
        import scipy.stats  # noqa: F401
    except ModuleNotFoundError:
        scipy_mod = types.ModuleType("scipy")
        stats_mod = types.ModuleType("scipy.stats")

        class _TruncNormShim:
            @staticmethod
            def std(a: float, b: float, loc: float = 0.0, scale: float = 1.0) -> float:
                return 0.87962566103423978 * scale

            @staticmethod
            def rvs(a: float, b: float, loc: float = 0.0, scale: float = 1.0, size: int = 1):
                rng = np.random.default_rng(12345)
                return np.clip(rng.standard_normal(size) * scale + loc, a * scale + loc, b * scale + loc)

        stats_mod.truncnorm = _TruncNormShim()  # type: ignore[attr-defined]
        scipy_mod.stats = stats_mod  # type: ignore[attr-defined]
        sys.modules["scipy"] = scipy_mod
        sys.modules["scipy.stats"] = stats_mod
    try:
        from einops.layers.torch import Rearrange  # noqa: F401
    except ModuleNotFoundError:
        einops_mod = types.ModuleType("einops")
        layers_mod = types.ModuleType("einops.layers")
        torch_mod = types.ModuleType("einops.layers.torch")

        class _RearrangeShim(nn.Module):
            def __init__(self, pattern: str) -> None:
                super().__init__()
                self.pattern = pattern

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.pattern == "b ... h -> b h ...":
                    dims = [0, x.ndim - 1] + list(range(1, x.ndim - 1))
                    return x.permute(*dims).contiguous()
                raise NotImplementedError(f"Unsupported Rearrange pattern: {self.pattern}")

        torch_mod.Rearrange = _RearrangeShim  # type: ignore[attr-defined]
        layers_mod.torch = torch_mod  # type: ignore[attr-defined]
        einops_mod.layers = layers_mod  # type: ignore[attr-defined]
        sys.modules["einops"] = einops_mod
        sys.modules["einops.layers"] = layers_mod
        sys.modules["einops.layers.torch"] = torch_mod

    from boltzgen.model.layers.miniformer import MiniformerModule, MiniformerNoSeqModule

    return MiniformerModule, MiniformerNoSeqModule


def _init_frozen(mod: nn.Module, seed: int = 17) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * (0.15 / math.sqrt(p.shape[-1])))
            elif "weight" in name and "norm" in name:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.05)
        for p in mod.parameters():
            p.requires_grad_(False)
    return mod.eval()


def _perturb_to_target_rel_l2(ref: torch.Tensor, target_rel_l2: float, seed: int = 7) -> torch.Tensor:
    """Construct tensor with exact cosine ~= 1/sqrt(1+r^2) and relative L2 == target_rel_l2."""
    g = torch.Generator().manual_seed(seed)
    rf = ref.float()
    noise = torch.randn(rf.shape, generator=g, dtype=torch.float32)
    # Orthogonalize noise against rf so cos_sim = 1 / sqrt(1 + r^2) cleanly.
    proj = (noise * rf).sum() / (rf * rf).sum().clamp_min(1e-12)
    orth = noise - proj * rf
    orth = orth / orth.norm().clamp_min(1e-12)
    got = rf + target_rel_l2 * rf.norm() * orth
    return got.to(dtype=ref.dtype)


# ---------------------------------------------------------------------------
# Defect 1: Real BoltzGen Miniformer / MiniformerNoSeq dtype & unconvert
# ---------------------------------------------------------------------------


def test_real_boltzgen_miniformer_dtype_promotion_and_unconvert(monkeypatch: pytest.MonkeyPatch):
    MiniformerModule, MiniformerNoSeqModule = _import_real_boltzgen_miniformer()

    # 1. Real MiniformerNoSeqModule with FP32 weights + BF16 z under BF16 autocast returns FP32 (dropout.py:92-95).
    m_noseq = _init_frozen(MiniformerNoSeqModule(token_z=16, num_blocks=2, dropout=0.25), seed=31)
    z_bf = torch.randn(1, 6, 6, 16, dtype=torch.bfloat16)
    pm_bf = torch.ones(1, 6, 6, dtype=torch.bfloat16)

    torch.manual_seed(123)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref_ns = m_noseq(z_bf, pm_bf)
    assert ref_ns.dtype == torch.float32

    orig_bg_op = torch_ops.boltzgen_miniformer_fwd
    ns_calls = {"n": 0}

    def _fake_bg_kernel_bf16(*args, **kwargs):
        ns_calls["n"] += 1
        # Simulate CUDA kernel returning input dtype (BF16).
        s_o, z_o = orig_bg_op(*args, **kwargs)
        return s_o.to(torch.bfloat16), z_o.to(torch.bfloat16)

    monkeypatch.setattr(torch_ops, "boltzgen_miniformer_fwd", _fake_bg_kernel_bf16)

    cache_ns = TorchWeightSlabCache()
    rep_ns = afm_convert.convert(m_noseq, verify=True, cache=cache_ns)
    assert rep_ns.total_converted == 1 and len(rep_ns.reverted) == 0

    # Keep RNG seed identical during verify=True so upstream dropout.py:93 matches deterministically.
    torch.manual_seed(123)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_ns = m_noseq(z_bf, pm_bf)
    assert ns_calls["n"] >= 1
    assert out_ns.dtype == torch.float32
    assert len(rep_ns.reverted) == 0, f"Unexpected revert: {rep_ns.verification_failures}"
    assert rep_ns.total_converted == 1

    # Verify patch_boltzgen_miniformer also preserves FP32 output dtype on real MiniformerNoSeqModule.
    afm_convert.unconvert(m_noseq)
    assert "forward" not in m_noseq.__dict__
    assert m_noseq not in afm_convert._CONVERT_STATE
    assert len(cache_ns) == 0

    # Post-unconvert output is bit-exact under fixed RNG seed.
    torch.manual_seed(123)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        post_ns = m_noseq(z_bf, pm_bf)
    assert torch.equal(post_ns, ref_ns)

    res_patch = bg_plugin.patch_boltzgen_miniformer(m_noseq)
    assert res_patch.active
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            patched_ns = m_noseq(z_bf, pm_bf)
        assert patched_ns.dtype == torch.float32
    finally:
        bg_plugin.unpatch_module(m_noseq)
    assert "forward" not in m_noseq.__dict__

    # 2. Real MiniformerModule (FP32 weights + BF16 inputs under BF16 autocast) returns (FP32, FP32).
    m_seq = _init_frozen(MiniformerModule(token_s=16, token_z=16, num_blocks=2, num_heads=4, dropout=0.25), seed=41)
    s_bf = torch.randn(1, 6, 16, dtype=torch.bfloat16)
    sm_bf = torch.ones(1, 6, dtype=torch.bfloat16)

    torch.manual_seed(456)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref_s, ref_z = m_seq(s_bf, z_bf, sm_bf, pm_bf)
    assert ref_s.dtype == torch.float32 and ref_z.dtype == torch.float32

    cache_seq = TorchWeightSlabCache()
    rep_seq = afm_convert.convert(m_seq, verify=True, cache=cache_seq)
    assert rep_seq.total_converted == 1
    torch.manual_seed(456)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_s, out_z = m_seq(s_bf, z_bf, sm_bf, pm_bf)
    assert out_s.dtype == torch.float32 and out_z.dtype == torch.float32
    assert len(rep_seq.reverted) == 0, f"Unexpected revert: {rep_seq.verification_failures}"

    afm_convert.unconvert(m_seq)
    assert "forward" not in m_seq.__dict__
    torch.manual_seed(456)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        post_s, post_z = m_seq(s_bf, z_bf, sm_bf, pm_bf)
    assert torch.equal(post_s, ref_s) and torch.equal(post_z, ref_z)

    # 3. Non-boltzgen mock / overridden forward keeps input dtype (no spurious promotion).
    def _mock_local_fwd(s, z, mask=None, pair_mask=None):
        return s, z

    assert not bg_plugin._is_upstream_boltzgen_miniformer(_mock_local_fwd)
    assert bg_plugin._miniformer_expected_out_dtypes(_mock_local_fwd, True, s_bf, z_bf) == (
        torch.bfloat16,
        torch.bfloat16,
    )
    assert bg_plugin._miniformer_expected_out_dtypes(m_noseq.forward, False, None, z_bf) == (
        torch.float32,
        torch.float32,
    )
    assert bg_plugin._miniformer_expected_out_dtypes(m_noseq.forward, False, None, z_bf.double()) == (
        torch.float64,
        torch.float64,
    )

    # 4. Upstream boltzgen dropout.py:93 bug check: in eval mode with BF16, rand_like(v) > 0.0
    #    emits exact zeros (~0.195% = 1/512) even when dropout * training == 0.0.
    from boltzgen.model.layers.dropout import get_dropout_mask_rowise

    torch.manual_seed(999)
    probe = torch.zeros(1, 2048, 1, 1, dtype=torch.bfloat16)
    dmask = get_dropout_mask_rowise(0.25, probe, training=False)
    assert dmask.dtype == torch.float32
    assert int((dmask == 0).sum().item()) > 0


# ---------------------------------------------------------------------------
# Defect 2: Multi-block BF16 verify=True tolerance calibration
# ---------------------------------------------------------------------------


def test_parity_tolerances_geometry_and_live_silicon_cases():
    # Exact geometric table checks.
    assert afm_convert._parity_tolerances(1, is_bwd=False) == (0.995, 0.03)
    assert afm_convert._parity_tolerances(4, is_bwd=False) == (0.995, 0.04)
    assert afm_convert._parity_tolerances(16, is_bwd=False) == (0.995, 0.08)
    assert afm_convert._parity_tolerances(16, is_bwd=True) == (0.990, 0.08)
    c32, r32 = afm_convert._parity_tolerances(32, is_bwd=False)
    assert c32 == 0.990 and math.isclose(r32, 0.02 * math.sqrt(32.0), rel_tol=1e-6)
    assert afm_convert._parity_tolerances(48, is_bwd=False) == (0.990, 0.12)
    assert afm_convert._parity_tolerances(64, is_bwd=False) == (0.990, 0.12)
    assert afm_convert._parity_tolerances(64, is_bwd=True) == (0.990, 0.15)

    g = torch.Generator().manual_seed(101)
    ref_s = torch.randn(16, 384, generator=g)
    ref_z = torch.randn(16, 16, 128, generator=g)
    pm = torch.ones(16, 16)

    # Gate 5 live-silicon forward cases (16 blocks): Protenix v1 & v2.
    c16, r16 = afm_convert._parity_tolerances(16, is_bwd=False)
    for label, rel_l2_s, rel_l2_z in (
        ("protenix_v1", 0.034914, 0.054907),
        ("protenix_v2", 0.035053, 0.053060),
    ):
        got_s = _perturb_to_target_rel_l2(ref_s, rel_l2_s, seed=1)
        got_z = _perturb_to_target_rel_l2(ref_z, rel_l2_z, seed=2)
        ok_s, ms = afm_convert._check_parity_tensor("s", ref_s, got_s, None, cos_min=c16, rel_l2_max=r16)
        ok_z, mz = afm_convert._check_parity_tensor("z", ref_z, got_z, pm, cos_min=c16, rel_l2_max=r16)
        assert ok_s, (label, ms)
        assert ok_z, (label, mz)

    # Gate 5 live-silicon backward case (16 blocks): Boltz-2 grad_z_rel_l2=0.064329.
    cb16, rb16 = afm_convert._parity_tolerances(16, is_bwd=True)
    got_gs = _perturb_to_target_rel_l2(ref_s, 0.032556, seed=3)
    got_gz = _perturb_to_target_rel_l2(ref_z, 0.064329, seed=4)
    assert afm_convert._check_parity_tensor("grad_s", ref_s, got_gs, None, cos_min=cb16, rel_l2_max=rb16)[0]
    assert afm_convert._check_parity_tensor("grad_z", ref_z, got_gz, None, cos_min=cb16, rel_l2_max=rb16)[0]

    # Deep 32- and 64-block trunks pass at rel_l2=0.11 (cos ~= 0.994 >= 0.990).
    for nb in (32, 64):
        cn, rn = afm_convert._parity_tolerances(nb, is_bwd=False)
        got_deep = _perturb_to_target_rel_l2(ref_z, 0.11, seed=5)
        assert afm_convert._check_parity_tensor("z", ref_z, got_deep, pm, cos_min=cn, rel_l2_max=rn)[0]


def test_parity_checks_still_reject_real_corruption():
    g = torch.Generator().manual_seed(202)
    ref_z = torch.randn(8, 8, 64, generator=g)
    pm = torch.ones(8, 8)
    pm[6:, :] = 0.0
    pm[:, 6:] = 0.0
    ref_z_masked = ref_z * pm.unsqueeze(-1)

    c16, r16 = afm_convert._parity_tolerances(16, is_bwd=False)
    cb16, rb16 = afm_convert._parity_tolerances(16, is_bwd=True)
    c64, r64 = afm_convert._parity_tolerances(64, is_bwd=False)

    # 1. Low cosine on 16-blk fwd (cos < 0.995) -> REVERT!
    bad_cos_16 = _perturb_to_target_rel_l2(ref_z, 0.105, seed=11)
    ok, m = afm_convert._check_parity_tensor("z", ref_z, bad_cos_16, None, cos_min=c16, rel_l2_max=r16)
    assert not ok and m["reason"] == "z_mismatch"

    # 2. Low cosine on 16-blk bwd & 64-blk fwd (cos < 0.990) -> REVERT!
    bad_cos_deep = _perturb_to_target_rel_l2(ref_z, 0.16, seed=12)
    assert not afm_convert._check_parity_tensor("grad_z", ref_z, bad_cos_deep, None, cos_min=cb16, rel_l2_max=rb16)[0]
    assert not afm_convert._check_parity_tensor("z", ref_z, bad_cos_deep, None, cos_min=c64, rel_l2_max=r64)[0]

    # 3. Non-finite (NaN / Inf) -> REVERT!
    nan_z = ref_z.clone()
    nan_z[0, 0, 0] = float("nan")
    ok_n, mn = afm_convert._check_parity_tensor("z", ref_z, nan_z, None, cos_min=c64, rel_l2_max=r64)
    assert not ok_n and mn["reason"] == "z_nonfinite"

    inf_z = ref_z.clone()
    inf_z[0, 0, 0] = float("inf")
    ok_i, mi = afm_convert._check_parity_tensor("z", ref_z, inf_z, None, cos_min=c64, rel_l2_max=r64)
    assert not ok_i and mi["reason"] == "z_nonfinite"

    # 4. Tiny masked-region leak (5e-4 where ref == 0) -> REVERT!
    leak_z = ref_z_masked.clone()
    leak_z[7, 7, 0] = 5e-4
    ok_l, ml = afm_convert._check_parity_tensor("z", ref_z_masked, leak_z, pm, cos_min=c64, rel_l2_max=r64)
    assert not ok_l and ml["reason"] == "z_masked_region_mismatch"

    # 5. Exact dtype & shape mismatch -> REVERT!
    ok_dt, mdt = afm_convert._check_parity_tensor("z", ref_z, ref_z.to(torch.bfloat16), None, cos_min=c64, rel_l2_max=r64)
    assert not ok_dt and mdt["reason"] == "z_dtype_mismatch"
    ok_sh, msh = afm_convert._check_parity_tensor("z", ref_z, ref_z.reshape(64, 64), None, cos_min=c64, rel_l2_max=r64)
    assert not ok_sh and msh["reason"] == "z_shape_mismatch"


# ---------------------------------------------------------------------------
# Defect 3: Workspace lifetime, C++ bridge defensive guards & multi-model cycle
# ---------------------------------------------------------------------------


def test_non_inference_workspace_is_persistent_not_ephemeral(monkeypatch: pytest.MonkeyPatch):
    # Simulate _WS_CACHE holding an inference-mode tensor created under torch.inference_mode().
    with torch.inference_mode():
        inf_ws = torch.zeros((256,), dtype=torch.uint8, device="cpu")
    assert inf_ws.is_inference()

    monkeypatch.setitem(bg_b2_plugin._WS_CACHE, ("cpu", 0), inf_ws)
    monkeypatch.setattr(bg_plugin, "_NON_INF_WS_CACHE", {})

    w1 = afm_convert._get_non_inference_workspace(torch.device("cpu"))
    w2 = bg_plugin._get_non_inference_workspace(torch.device("cpu"))
    assert not w1.is_inference()
    assert w1 is w2
    assert w1.data_ptr() == w2.data_ptr()


def test_bridge_cpp_defensive_lifetime_and_bounds_guards():
    src = (REPO_ROOT / "csrc" / "torch_ext" / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    # Every entrypoint checks is_cuda() before calling get_device().
    for fn_sig, check_line in (
        ("void py_pack_block_weights(", 'TORCH_CHECK(slab_dst.is_cuda(), "slab_dst must be a CUDA tensor");'),
        ("py_pairformer_fwd(", 'TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");'),
        ("py_msa_module_fwd(", 'TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");'),
        ("py_diff_transformer_fwd(", 'TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");'),
        ("py_pairformer_bwd(", 'TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");'),
    ):
        idx = src.index(fn_sig)
        window = src[idx : idx + 2000]
        assert check_line in window, f"Missing is_cuda check in {fn_sig}"
        assert window.index(check_line) < window.index(".get_device()"), f"get_device before is_cuda in {fn_sig}"

    # py_pack_block_weights checks n_blocks > 0 and slab_dst.numel() >= sizes.slab_bytes.
    pbw = src[src.index("void py_pack_block_weights(") : src.index("py_pairformer_fwd(")]
    assert "n_blocks > 0" in pbw
    assert "slab_dst.numel()) >= sizes.slab_bytes" in pbw
    assert pbw.index("slab_dst.numel()) >= sizes.slab_bytes") < pbw.index("afm_pf_pack_block_weights")

    # Zero-byte tensors never pass raw data_ptr() to C-ABI args.
    assert "args.scratch = scratch.data_ptr();" not in src
    assert "args.cublas_ws = cublas_ws.data_ptr();" not in src
    assert "args.slab = weight_slab.data_ptr();" not in src
    assert "args.tape_in = tape.data_ptr();" not in src
    assert "scratch.numel() > 0 ? scratch.data_ptr() : nullptr" in src
    assert "cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr" in src


def test_sequential_multimodel_convert_run_unconvert_gc():
    _, MiniformerNoSeqModule = _import_real_boltzgen_miniformer()
    shared_cache = TorchWeightSlabCache()

    models = [
        _init_frozen(MiniformerNoSeqModule(token_z=16, num_blocks=2, dropout=0.25), seed=10),
        _init_frozen(MiniformerNoSeqModule(token_z=16, num_blocks=2, dropout=0.25), seed=20),
    ]
    z = torch.randn(1, 5, 5, 16, dtype=torch.bfloat16)
    pm = torch.ones(1, 5, 5, dtype=torch.bfloat16)

    for idx, m in enumerate(models):
        torch.manual_seed(700 + idx)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ref = m(z, pm)
        rep = afm_convert.convert(m, verify=True, cache=shared_cache)
        assert rep.total_converted == 1
        torch.manual_seed(700 + idx)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(z, pm)
        assert out.dtype == torch.float32
        assert len(rep.reverted) == 0, rep.verification_failures
        assert afm_convert.unconvert(m) == 1
        assert "forward" not in m.__dict__
        assert m not in afm_convert._CONVERT_STATE
        torch.manual_seed(700 + idx)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(m(z, pm), ref)
        gc.collect()

    assert len(shared_cache) == 0
