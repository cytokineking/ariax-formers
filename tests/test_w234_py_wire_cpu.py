# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification tests for Python plugins, AF3 JAX FFI wiring,
frozen-weight Pairformer autograd, Boltz-2 MSA_OPM_AFTER_PWA gating,
and precision_mode opt-in flags.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

import ariax_formers as afm
from ariax_formers import plugins as afm_plugins
from ariax_formers.plugins import alphafold3 as af3_plugin

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    HAS_JAX = False

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = str(REPO_ROOT / "python")


# ---------------------------------------------------------------------------
# 1. Top-level exports, AFM_AUTO_PATCH registry & cross-framework isolation
# ---------------------------------------------------------------------------


def test_top_level_exports_and_auto_patch_registry():
    top_expected = (
        "patch_boltzgen",
        "unpatch_boltzgen",
        "patch_hf_esmfold",
        "unpatch_hf_esmfold",
        "AfmAutoTuner",
        "MultiBinderBatchScheduler",
        "plan_big_mode_execution",
    )
    for name in top_expected:
        assert hasattr(afm, name), f"Missing top-level export: {name}"
        assert name in afm.__all__, f"Export {name!r} missing from ariax_formers.__all__"

    removed_exports = (
        "patch_esmfold2_pipeline",
        "unpatch_esmfold2_pipeline",
        "get_esmfold2_pipeline_stats",
        "patch_protein_hunter",
        "unpatch_protein_hunter",
        "get_protein_hunter_stats",
        "patch_freebindcraft",
        "HallucinationSession",
        "enable_preset",
        "list_presets",
    )
    for name in removed_exports:
        assert not hasattr(afm, name), f"Removed Layer-3 export still present: {name}"
        assert name not in afm.__all__, f"Removed Layer-3 export still in __all__: {name}"

    plugin_expected = (
        "patch_boltzgen",
        "unpatch_boltzgen",
        "patch_hf_esmfold",
        "unpatch_hf_esmfold",
    )
    for name in plugin_expected:
        assert hasattr(afm_plugins, name), f"Missing plugins export: {name}"
        assert name in afm_plugins.__all__, f"Export {name!r} missing from plugins.__all__"

    registered = set(afm.list_plugins())
    for target in ("boltzgen", "hf_esmfold", "mpnn"):
        assert target in registered, f"Plugin {target!r} not registered"
        tmap = afm_plugins.ordered_trigger_map(targets={target})
        assert tmap, f"AFM_AUTO_PATCH trigger map empty for target={target!r}"
        names_in_map = {name for pairs in tmap.values() for name, _ in pairs}
        assert target in names_in_map

    # Verify sitecustomize recognizes Layer-2 targets in a clean subprocess.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([PYTHON_DIR, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.pop("AFM_DISABLE", None)
    probe = (
        "import sys, ariax_formers, ariax_formers.plugins as p; "
        "t = p.ordered_trigger_map(targets={'boltzgen','hf_esmfold','mpnn'}); "
        "found = {n for pairs in t.values() for n, _ in pairs}; "
        "assert found == {'boltzgen','hf_esmfold','mpnn'}, found; "
        "print('TORCH_LOADED=' + str('torch' in sys.modules)); "
        "print('JAX_LOADED=' + str('jax' in sys.modules))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Subprocess import probe failed:\n{proc.stderr}\n{proc.stdout}"
    # Zero cross-framework eager imports (Torch never pulled into JAX venv; JAX never pulled into Torch venv).
    # Note: pre-existing _af2_common._register_bool_proof_pytree() registers a JAX pytree only when JAX is installed.
    assert "TORCH_LOADED=False" in proc.stdout, proc.stdout
    if not HAS_JAX:
        assert "JAX_LOADED=False" in proc.stdout, proc.stdout


# ---------------------------------------------------------------------------
# 2. AlphaFold 3 JAX FFI backend wiring (runs in JAX venv)
# ---------------------------------------------------------------------------


def _rng_mat(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _make_trimul_w(rng: np.random.Generator, c_z: int, c_mid: int) -> dict[str, np.ndarray]:
    return {
        "ln_in_scale": np.ones((c_z,), dtype=np.float32),
        "ln_out_scale": np.ones((c_mid,), dtype=np.float32),
        "left_p_w": _rng_mat(rng, (c_mid, c_z)),
        "left_g_w": _rng_mat(rng, (c_mid, c_z)),
        "right_p_w": _rng_mat(rng, (c_mid, c_z)),
        "right_g_w": _rng_mat(rng, (c_mid, c_z)),
        "out_p_w": _rng_mat(rng, (c_z, c_mid)),
        "out_g_w": _rng_mat(rng, (c_z, c_z)),
    }


def _make_triattn_w(rng: np.random.Generator, c_z: int, h: int, d: int) -> dict[str, np.ndarray]:
    hd = h * d
    return {
        "ln_scale": np.ones((c_z,), dtype=np.float32),
        "q_w": _rng_mat(rng, (hd, c_z)),
        "k_w": _rng_mat(rng, (hd, c_z)),
        "v_w": _rng_mat(rng, (hd, c_z)),
        "g_w": _rng_mat(rng, (hd, c_z)),
        "b_w": _rng_mat(rng, (h, c_z)),
        "o_w": _rng_mat(rng, (c_z, hd)),
    }


def _make_trans_w(rng: np.random.Generator, c: int, hidden: int, *, adaln: bool = False) -> dict[str, np.ndarray]:
    w: dict[str, np.ndarray] = {}
    if adaln:
        w["adaln_s_ln_scale"] = np.ones((c,), dtype=np.float32)
        w["adaln_gamma_w"] = _rng_mat(rng, (c, c))
        w["adaln_gamma_b"] = _rng_mat(rng, (c,), 0.02)
        w["adaln_beta_w"] = _rng_mat(rng, (c, c))
        w["og_w"] = _rng_mat(rng, (c, c))
        w["og_b"] = np.full((c,), -2.0, dtype=np.float32)
    else:
        w["ln_scale"] = np.ones((c,), dtype=np.float32)
    w["w_a"] = _rng_mat(rng, (hidden, c))
    w["w_b"] = _rng_mat(rng, (hidden, c))
    w["w_out"] = _rng_mat(rng, (c, hidden))
    return w


def _make_single_apb_w(
    rng: np.random.Generator, c_s: int, c_z: int, h_s: int, d_s: int, *, adaln: bool = False
) -> dict[str, np.ndarray]:
    hd = h_s * d_s
    w: dict[str, np.ndarray] = {
        "q_w": _rng_mat(rng, (hd, c_s)),
        "q_b": _rng_mat(rng, (hd,), 0.02),
        "k_w": _rng_mat(rng, (hd, c_s)),
        "v_w": _rng_mat(rng, (hd, c_s)),
        "g_w": _rng_mat(rng, (hd, c_s)),
        "o_w": _rng_mat(rng, (c_s, hd)),
    }
    if adaln:
        w["adaln_s_ln_scale"] = np.ones((c_s,), dtype=np.float32)
        w["adaln_gamma_w"] = _rng_mat(rng, (c_s, c_s))
        w["adaln_gamma_b"] = _rng_mat(rng, (c_s,), 0.02)
        w["adaln_beta_w"] = _rng_mat(rng, (c_s, c_s))
        w["ln_z_scale"] = np.ones((c_z,), dtype=np.float32)
        w["z_proj_w"] = _rng_mat(rng, (h_s, c_z))
        w["og_w"] = _rng_mat(rng, (c_s, c_s))
        w["og_b"] = np.full((c_s,), -2.0, dtype=np.float32)
    else:
        w["ln_s_scale"] = np.ones((c_s,), dtype=np.float32)
        w["ln_z_scale"] = np.ones((c_z,), dtype=np.float32)
        w["z_proj_w"] = _rng_mat(rng, (h_s, c_z))
    return w


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed")
def test_alphafold3_ffi_backend_wired_and_functional(monkeypatch: pytest.MonkeyPatch):
    from ariax_formers.jax import pairformer_ops as pf_ops

    saved_backend = af3_plugin._AF3_FFI_BACKEND
    saved_explicit = af3_plugin._AF3_FFI_EXPLICIT
    try:
        assert af3_plugin._AF3_FFI_BACKEND is not None
        assert callable(af3_plugin._AF3_FFI_BACKEND)

        fake_modules = types.ModuleType("alphafold3.model.network.modules")
        fake_diff = types.ModuleType("alphafold3.model.network.diffusion_transformer")
        fallback_hits: list[str] = []

        class PairFormerIteration:
            with_single = True

            def __call__(self, act, pair_mask, single_act=None, seq_mask=None, **kwargs):
                fallback_hits.append("PairFormerIteration")
                return act, single_act

        class EvoformerIteration:
            def __call__(self, activations, masks, **kwargs):
                fallback_hits.append("EvoformerIteration")
                return {"msa": activations["msa"], "pair": activations["pair"]}

        class Transformer:
            def __call__(self, act, mask, single_cond, pair_cond, **kwargs):
                fallback_hits.append("Transformer")
                return act

        fake_modules.PairFormerIteration = PairFormerIteration
        fake_modules.EvoformerIteration = EvoformerIteration
        fake_diff.Transformer = Transformer

        monkeypatch.setitem(sys.modules, "alphafold3", types.ModuleType("alphafold3"))
        monkeypatch.setitem(sys.modules, "alphafold3.model", types.ModuleType("alphafold3.model"))
        monkeypatch.setitem(sys.modules, "alphafold3.model.network", types.ModuleType("alphafold3.model.network"))
        monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", fake_modules)
        monkeypatch.setitem(sys.modules, "alphafold3.model.network.diffusion_transformer", fake_diff)

        # Explicitly simulate an active CUDA backend selection when testing AF3 CUDA FFI wiring on CPU.
        monkeypatch.setattr(af3_plugin.afm_backends, "resolved_backend_allows_cuda", lambda **_kw: True)
        monkeypatch.setattr(af3_plugin.afm_backends, "get_af3_backend_ops", lambda **_kw: (None, {}))
        res = af3_plugin.patch_alphafold3()
        assert res.active
        assert "alphafold3.model.network.modules.PairFormerIteration.__call__" in res.patched_symbols
        assert "alphafold3.model.network.modules.EvoformerIteration.__call__" in res.patched_symbols
        assert "alphafold3.model.network.diffusion_transformer.Transformer.__call__" in res.patched_symbols
        assert af3_plugin._AF3_FFI_BACKEND is pf_ops.af3_ffi_backend

        rng = np.random.default_rng(7)
        L, N_msa, c_z, c_s, c_m, c_opm = 4, 3, 16, 16, 8, 4
        pf_blk = {
            "tm_out": _make_trimul_w(rng, c_z, c_z),
            "tm_in": _make_trimul_w(rng, c_z, c_z),
            "ta_start": _make_triattn_w(rng, c_z, 2, 8),
            "ta_end": _make_triattn_w(rng, c_z, 2, 8),
            "pair_trans": _make_trans_w(rng, c_z, 2 * c_z),
            "single_apb": _make_single_apb_w(rng, c_s, c_z, 2, 8),
            "single_trans": _make_trans_w(rng, c_s, 2 * c_s),
        }
        pf_cfg = {
            "model_kind": pf_ops.AFM_PF_MODEL_AF3,
            "op_flags": (
                pf_ops.AFM_PF_OP_TRANS_SWIGLU
                | pf_ops.AFM_PF_OP_SINGLE_APB
                | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
                | pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE
            ),
            "num_blocks": 1,
            "L": L,
            "C_z": c_z,
            "C_z_mid": c_z,
            "C_s": c_s,
            "H_tri": 2,
            "D_tri": 8,
            "H_s": 2,
            "D_s": 8,
            "trans_factor": 2,
            "norm_has_offset": False,
        }
        pf_slab = pf_ops.pack_pairformer_slab_jax([pf_blk], pf_cfg)
        s = jnp.asarray(_rng_mat(rng, (L, c_s), 0.3), dtype=jnp.bfloat16)
        z = jnp.asarray(_rng_mat(rng, (L, L, c_z), 0.3), dtype=jnp.bfloat16)
        sm = jnp.ones((L,), dtype=jnp.float32)
        pm = jnp.ones((L, L), dtype=jnp.float32)
        mm = jnp.ones((N_msa, L), dtype=jnp.float32)

        pf_inst = PairFormerIteration()
        pf_inst._afm_packed_slab = pf_slab
        z_out, s_out = pf_inst(z, pm, s, sm)
        s_ref, z_ref = pf_ops.pairformer_fwd_jax(s, z, pf_slab, use_ffi=False)
        assert not fallback_hits
        np.testing.assert_allclose(np.asarray(s_out, np.float32), np.asarray(s_ref, np.float32), atol=1e-5)
        np.testing.assert_allclose(np.asarray(z_out, np.float32), np.asarray(z_ref, np.float32), atol=1e-5)

        msa_blk = {
            "msa_opm": {
                "ln_scale": np.ones((c_m,), dtype=np.float32),
                "left_w": _rng_mat(rng, (c_opm, c_m)),
                "right_w": _rng_mat(rng, (c_opm, c_m)),
                "out_w": _rng_mat(rng, (c_z, c_opm * c_opm)),
                "out_b": _rng_mat(rng, (c_z,), 0.02),
            },
            "msa_pwa": {
                "ln_m_scale": np.ones((c_m,), dtype=np.float32),
                "ln_z_scale": np.ones((c_z,), dtype=np.float32),
                "z_proj_w": _rng_mat(rng, (2, c_z)),
                "v_w": _rng_mat(rng, (8, c_m)),
                "g_w": _rng_mat(rng, (8, c_m)),
                "o_w": _rng_mat(rng, (c_m, 8)),
            },
            "msa_trans": _make_trans_w(rng, c_m, 2 * c_m),
            "tm_out": _make_trimul_w(rng, c_z, c_z),
            "tm_in": _make_trimul_w(rng, c_z, c_z),
            "ta_start": _make_triattn_w(rng, c_z, 2, 8),
            "ta_end": _make_triattn_w(rng, c_z, 2, 8),
            "pair_trans": _make_trans_w(rng, c_z, 2 * c_z),
        }
        msa_cfg = {
            "model_kind": pf_ops.AFM_PF_MODEL_MSA_PAIRFORMER,
            "op_flags": (
                pf_ops.AFM_PF_OP_TRANS_SWIGLU
                | pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE
                | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS
            ),
            "num_blocks": 1,
            "L": L,
            "N_msa": N_msa,
            "C_z": c_z,
            "C_z_mid": c_z,
            "C_m": c_m,
            "H_tri": 2,
            "D_tri": 8,
            "H_m": 2,
            "D_m": 4,
            "trans_factor": 2,
            "norm_has_offset": False,
        }
        msa_slab = pf_ops.pack_pairformer_slab_jax([msa_blk], msa_cfg)
        m = jnp.asarray(_rng_mat(rng, (N_msa, L, c_m), 0.3), dtype=jnp.bfloat16)
        msa_inst = EvoformerIteration()
        msa_inst._afm_packed_slab = msa_slab
        evo_out = msa_inst({"msa": m, "pair": z}, {"msa": mm, "pair": pm})
        m_out, zm_out = evo_out["msa"], evo_out["pair"]
        m_ref, zm_ref = pf_ops.msa_module_fwd_jax(m, z, msa_slab, use_ffi=False)
        assert not fallback_hits
        np.testing.assert_allclose(np.asarray(m_out, np.float32), np.asarray(m_ref, np.float32), atol=1e-5)
        np.testing.assert_allclose(np.asarray(zm_out, np.float32), np.asarray(zm_ref, np.float32), atol=1e-5)

        diff_blk = {
            "single_apb": _make_single_apb_w(rng, c_s, c_z, 2, 8, adaln=True),
            "single_trans": _make_trans_w(rng, c_s, 2 * c_s, adaln=True),
        }
        diff_cfg = {
            "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
            "op_flags": (
                pf_ops.AFM_PF_OP_TRANS_SWIGLU
                | pf_ops.AFM_PF_OP_SINGLE_APB
                | pf_ops.AFM_PF_OP_SINGLE_ADALN
                | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
            ),
            "num_blocks": 1,
            "L": L,
            "B_samples": 2,
            "C_z": c_z,
            "C_s": c_s,
            "H_s": 2,
            "D_s": 8,
            "trans_factor": 2,
            "norm_has_offset": False,
        }
        diff_slab = pf_ops.pack_pairformer_slab_jax([diff_blk], diff_cfg)
        diff_inst = Transformer()
        diff_inst._afm_packed_slab = diff_slab
        # Unbatched 2D [L, C_s] with 1D [L] mask (matches upstream diffusion_transformer.py:139, 209-223).
        a_2d = jnp.asarray(_rng_mat(rng, (L, c_s), 0.3), dtype=jnp.bfloat16)
        s_cond_2d = jnp.asarray(_rng_mat(rng, (L, c_s), 0.3), dtype=jnp.bfloat16)
        a_out_2d = diff_inst(a_2d, sm, s_cond_2d, z)
        a_ref_2d = pf_ops.diff_transformer_fwd_jax(
            a_2d[None, ...], s_cond_2d[None, ...], diff_slab, z_in=z, use_ffi=False
        )[0]
        assert not fallback_hits
        assert a_out_2d.shape == (L, c_s)
        np.testing.assert_allclose(np.asarray(a_out_2d, np.float32), np.asarray(a_ref_2d, np.float32), atol=1e-5)

        # Batched 3D [2, L, C_s] with uniform 2D [2, L] mask.
        a = jnp.asarray(_rng_mat(rng, (2, L, c_s), 0.3), dtype=jnp.bfloat16)
        s_cond = jnp.asarray(_rng_mat(rng, (2, L, c_s), 0.3), dtype=jnp.bfloat16)
        sm_2d = jnp.ones((2, L), dtype=jnp.float32)
        a_out = diff_inst(a, sm_2d, s_cond, z)
        a_ref = pf_ops.diff_transformer_fwd_jax(a, s_cond, diff_slab, z_in=z, use_ffi=False)
        assert not fallback_hits
        np.testing.assert_allclose(np.asarray(a_out, np.float32), np.asarray(a_ref, np.float32), atol=1e-5)

        # Explicit clear disables backend dispatch cleanly.
        af3_plugin.set_af3_ffi_backend(None)
        _ = pf_inst(z, pm, s, sm)
        assert fallback_hits == ["PairFormerIteration"]
    finally:
        af3_plugin.unpatch_alphafold3()
        af3_plugin._AF3_FFI_BACKEND = saved_backend
        af3_plugin._AF3_FFI_EXPLICIT = saved_explicit


# ---------------------------------------------------------------------------
# 3. Frozen-weight autograd across ESMFold2, Boltz-2, Protenix, OpenFold3
# ---------------------------------------------------------------------------


def _build_pairformer_mocks():
    class _LN(nn.Module):
        def __init__(self, d: int, eps: float = 1e-5, bias: bool = False):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.bias = nn.Parameter(torch.zeros(d)) if bias else None
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.layer_norm(x.float(), (x.shape[-1],), self.weight.float(), None if self.bias is None else self.bias.float(), self.eps)

    class _TriMulStd(nn.Module):
        def __init__(self, c_z: int, outgoing: bool, bias: bool = False):
            super().__init__()
            self.outgoing = outgoing
            self.norm_in = _LN(c_z)
            self.norm_out = _LN(c_z)
            self.proj_a_in = nn.Linear(c_z, c_z, bias=bias)
            self.proj_a_gate = nn.Linear(c_z, c_z, bias=bias)
            self.proj_b_in = nn.Linear(c_z, c_z, bias=bias)
            self.proj_b_gate = nn.Linear(c_z, c_z, bias=bias)
            self.proj_out = nn.Linear(c_z, c_z, bias=bias)
            self.proj_out_gate = nn.Linear(c_z, c_z, bias=bias)

        def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            h = self.norm_in(z)
            m = mask.float().unsqueeze(-1)
            a = F.linear(h, self.proj_a_in.weight.float(), None if self.proj_a_in.bias is None else self.proj_a_in.bias.float())
            ag = torch.sigmoid(F.linear(h, self.proj_a_gate.weight.float(), None if self.proj_a_gate.bias is None else self.proj_a_gate.bias.float()))
            b = F.linear(h, self.proj_b_in.weight.float(), None if self.proj_b_in.bias is None else self.proj_b_in.bias.float())
            bg = torch.sigmoid(F.linear(h, self.proj_b_gate.weight.float(), None if self.proj_b_gate.bias is None else self.proj_b_gate.bias.float()))
            left, right = a * ag * m, b * bg * m
            mid = torch.einsum("...ikc,...jkc->...ijc", left, right) if self.outgoing else torch.einsum("...kic,...kjc->...ijc", left, right)
            mid = self.norm_out(mid)
            out = F.linear(mid, self.proj_out.weight.float(), None if self.proj_out.bias is None else self.proj_out.bias.float())
            og = torch.sigmoid(F.linear(h, self.proj_out_gate.weight.float(), None if self.proj_out_gate.bias is None else self.proj_out_gate.bias.float()))
            return out * og

    class _TriAttn(nn.Module):
        def __init__(self, c_z: int, h: int, d: int, ending: bool):
            super().__init__()
            self.h = h
            self.d = d
            self.ending = ending
            self.layer_norm = _LN(c_z)
            self.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.linear_b = nn.Linear(c_z, h, bias=False)
            self.linear_o = nn.Linear(h * d, c_z, bias=False)

        def forward(self, z: torch.Tensor, mask: torch.Tensor, attn_mask_bias: float = -1e9) -> torch.Tensor:
            zw = z.transpose(-3, -2) if self.ending else z
            mw = mask.transpose(-2, -1) if self.ending else mask
            lead = zw.shape[:-3]
            L = zw.shape[-2]
            h = self.layer_norm(zw)
            q = F.linear(h, self.linear_q.weight.float()).reshape(*lead, L, L, self.h, self.d)
            k = F.linear(h, self.linear_k.weight.float()).reshape(*lead, L, L, self.h, self.d)
            v = F.linear(h, self.linear_v.weight.float()).reshape(*lead, L, L, self.h, self.d)
            g = torch.sigmoid(F.linear(h, self.linear_g.weight.float())).reshape(*lead, L, L, self.h, self.d)
            b = F.linear(h, self.linear_b.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ijhd,...ikhd->...ihjk", q, k) / math.sqrt(self.d) + b.unsqueeze(-4)
            logits = logits + (1.0 - mw.float().unsqueeze(-2).unsqueeze(-2)) * attn_mask_bias
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...ihjk,...ikhd->...ijhd", attn, v) * g).reshape(*lead, L, L, self.h * self.d)
            out = F.linear(out, self.linear_o.weight.float())
            return out.transpose(-3, -2) if self.ending else out

    class _SwiGLU3(nn.Module):
        def __init__(self, c: int, hidden: int):
            super().__init__()
            self.norm = _LN(c)
            self.linear_no_bias_a = nn.Linear(c, hidden, bias=False)
            self.linear_no_bias_b = nn.Linear(c, hidden, bias=False)
            self.linear_no_bias = nn.Linear(hidden, c, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return F.linear(F.silu(F.linear(h, self.linear_no_bias_a.weight.float())) * F.linear(h, self.linear_no_bias_b.weight.float()), self.linear_no_bias.weight.float())

    class _SwiGLUFused(nn.Module):
        def __init__(self, c: int, hidden: int):
            super().__init__()
            self.norm = _LN(c)
            self.fc1 = nn.Linear(c, 2 * hidden, bias=False)
            self.fc2 = nn.Linear(hidden, c, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            a, b = F.linear(h, self.fc1.weight.float()).chunk(2, dim=-1)
            return F.linear(F.silu(a) * b, self.fc2.weight.float())

    class _APB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int):
            super().__init__()
            self.h = h
            self.d = d
            self.norm_s = _LN(c_s)
            self.norm_z = _LN(c_z)
            self.proj_q = nn.Linear(c_s, h * d, bias=True)
            self.proj_k = nn.Linear(c_s, h * d, bias=False)
            self.proj_v = nn.Linear(c_s, h * d, bias=False)
            self.proj_g = nn.Linear(c_s, h * d, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.proj_o = nn.Linear(h * d, c_s, bias=False)

        def forward(self, s: torch.Tensor, z: torch.Tensor, seq_mask: torch.Tensor, attn_mask_bias: float = -1e9) -> torch.Tensor:
            lead = s.shape[:-2]
            L = s.shape[-2]
            sf = self.norm_s(s)
            zf = self.norm_z(z)
            q = F.linear(sf, self.proj_q.weight.float(), self.proj_q.bias.float()).reshape(*lead, L, self.h, self.d)
            k = F.linear(sf, self.proj_k.weight.float()).reshape(*lead, L, self.h, self.d)
            v = F.linear(sf, self.proj_v.weight.float()).reshape(*lead, L, self.h, self.d)
            g = torch.sigmoid(F.linear(sf, self.proj_g.weight.float())).reshape(*lead, L, self.h, self.d)
            b = F.linear(zf, self.proj_z.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) / math.sqrt(self.d) + b
            logits = logits + (1.0 - seq_mask.float().unsqueeze(-2).unsqueeze(-2)) * attn_mask_bias
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, L, self.h * self.d)
            return F.linear(out, self.proj_o.weight.float())

    class _EF2Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMulStd(256, outgoing=True)
            blk.tri_mul_in = _TriMulStd(256, outgoing=False)
            blk.transition_z = _SwiGLUFused(256, 512)
            self.layers = nn.ModuleList([blk])
            self.fallback_calls = 0

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            self.fallback_calls += 1
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            zf = z.float()
            blk = self.layers[0]
            zf = zf + blk.tri_mul_out(zf, pm)
            zf = zf + blk.tri_mul_in(zf, pm)
            zf = zf + blk.transition_z(zf)
            return zf.to(dtype=z.dtype)

    class _FullPairformer(nn.Module):
        def __init__(self, *, fused_trans: bool, attn_mask_bias: float, nested_of3: bool = False):
            super().__init__()
            self.attn_mask_bias = attn_mask_bias
            self.nested_of3 = nested_of3
            self.fallback_calls = 0
            blk = nn.Module()
            tm_out = _TriMulStd(128, outgoing=True)
            tm_in = _TriMulStd(128, outgoing=False)
            ta_s = _TriAttn(128, 4, 32, ending=False)
            ta_e = _TriAttn(128, 4, 32, ending=True)
            tz = _SwiGLUFused(128, 256) if fused_trans else _SwiGLU3(128, 256)
            apb = _APB(384, 128, 16, 24)
            ts = _SwiGLUFused(384, 768) if fused_trans else _SwiGLU3(384, 768)
            if nested_of3:
                blk.pair_stack = nn.Module()
                blk.pair_stack.tri_mul_out = tm_out
                blk.pair_stack.tri_mul_in = tm_in
                blk.pair_stack.tri_att_start = ta_s
                blk.pair_stack.tri_att_end = ta_e
                blk.pair_stack.pair_transition = tz
            else:
                blk.tri_mul_out = tm_out
                blk.tri_mul_in = tm_in
                blk.tri_att_start = ta_s
                blk.tri_att_end = ta_e
                blk.transition_z = tz
            blk.attention_pair_bias = apb
            blk.transition_s = ts
            self.layers = nn.ModuleList([blk])

        def forward(
            self,
            s: torch.Tensor,
            z: torch.Tensor,
            seq_mask: torch.Tensor | None = None,
            pair_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            self.fallback_calls += 1
            sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if seq_mask is None else seq_mask
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            blk = self.layers[0]
            ps = blk.pair_stack if self.nested_of3 else blk
            tz = ps.pair_transition if self.nested_of3 else ps.transition_z
            zf = z.float()
            sf = s.float()
            zf = zf + ps.tri_mul_out(zf, pm)
            zf = zf + ps.tri_mul_in(zf, pm)
            zf = zf + ps.tri_att_start(zf, pm, self.attn_mask_bias)
            zf = zf + ps.tri_att_end(zf, pm, self.attn_mask_bias)
            zf = zf + tz(zf)
            sf = sf + blk.attention_pair_bias(sf, zf, sm, self.attn_mask_bias)
            sf = sf + blk.transition_s(sf)
            return sf.to(dtype=s.dtype), zf.to(dtype=z.dtype)

    return _EF2Trunk, _FullPairformer


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
@pytest.mark.parametrize("plugin_name", ["esmfold2", "boltz2", "protenix", "openfold3"])
def test_frozen_weight_autograd_all_four_pairformer_plugins(
    plugin_name: str, monkeypatch: pytest.MonkeyPatch
):
    from ariax_formers.plugins import boltz2, esmfold2, openfold3, protenix
    import ariax_formers.torch.ops  # noqa: F401
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    torch.manual_seed(13)
    _EF2Trunk, _FullPairformer = _build_pairformer_mocks()
    if plugin_name == "esmfold2":
        mod = _EF2Trunk().eval()
        plugin = esmfold2
    elif plugin_name == "boltz2":
        mod = _FullPairformer(fused_trans=True, attn_mask_bias=-1e6).eval()
        plugin = boltz2
    elif plugin_name == "protenix":
        mod = _FullPairformer(fused_trans=False, attn_mask_bias=-1e9).eval()
        plugin = protenix
    else:
        mod = _FullPairformer(fused_trans=False, attn_mask_bias=-1e9, nested_of3=True).eval()
        plugin = openfold3

    for p in mod.parameters():
        p.requires_grad_(False)
        # Round matrix weights to BF16-representable values to match BF16 slab storage
        # and verify exact mathematical parity (atol=1e-4, rtol=1e-3, cosine > 0.9999).
        if p.ndim >= 2:
            p.data.copy_(p.data.bfloat16().float())

    L = 3
    if plugin_name == "esmfold2":
        z0 = torch.randn(1, L, L, 256, dtype=torch.float32)
        z_ref = z0.clone().requires_grad_(True)
        out_ref = mod(z_ref)
        grad_out = torch.randn_like(out_ref)
        (out_ref * grad_out).sum().backward()
        gz_ref = z_ref.grad.detach().clone()
    else:
        s0 = torch.randn(1, L, 384, dtype=torch.float32)
        z0 = torch.randn(1, L, L, 128, dtype=torch.float32)
        s_ref = s0.clone().requires_grad_(True)
        z_ref = z0.clone().requires_grad_(True)
        os_ref, oz_ref = mod(s_ref, z_ref)
        gs_out = torch.randn_like(os_ref)
        gz_out = torch.randn_like(oz_ref)
        ((os_ref * gs_out).sum() + (oz_ref * gz_out).sum()).backward()
        gz_ref = z_ref.grad.detach().clone()
        gs_ref = s_ref.grad.detach().clone()

    mod.fallback_calls = 0
    seen_save_for_bwd: list[bool] = []
    orig_pf_fwd = torch.ops.ariax_formers.pairformer_fwd

    def _spy_pf_fwd(*args):
        seen_save_for_bwd.append(bool(args[-1]))
        return orig_pf_fwd(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _spy_pf_fwd)
    cache = TorchWeightSlabCache()
    assert plugin.patch_module(mod, cache=cache).active

    try:
        if plugin_name == "esmfold2":
            z = z0.clone().requires_grad_(True)
            out = mod(z)
            (out * grad_out).sum().backward()
            gz = z.grad.detach()
        else:
            s = s0.clone().requires_grad_(True)
            z = z0.clone().requires_grad_(True)
            os_p, oz_p = mod(s, z)
            ((os_p * gs_out).sum() + (oz_p * gz_out).sum()).backward()
            gz = z.grad.detach()
            gs = s.grad.detach()
            cos_s = F.cosine_similarity(gs.flatten(), gs_ref.flatten(), dim=0).item()
            assert cos_s > 0.9999, f"{plugin_name} s.grad cosine={cos_s}"
            assert torch.allclose(gs, gs_ref, atol=1e-4, rtol=1e-3)

        assert seen_save_for_bwd == [True], f"{plugin_name} did not route frozen bwd through pairformer_fwd(save_for_bwd=True)"
        assert mod.fallback_calls == 0, f"{plugin_name} unexpectedly fell back for frozen-weight autograd"
        cos_z = F.cosine_similarity(gz.flatten(), gz_ref.flatten(), dim=0).item()
        assert cos_z > 0.9999, f"{plugin_name} z.grad cosine={cos_z}"
        assert torch.allclose(gz, gz_ref, atol=1e-4, rtol=1e-3)

        # Trainable weight (p.requires_grad=True) MUST fail open cleanly!
        first_param = next(mod.parameters())
        first_param.requires_grad_(True)
        if plugin_name == "esmfold2":
            _ = mod(z0.clone().requires_grad_(True))
        else:
            _ = mod(s0.clone().requires_grad_(True), z0.clone().requires_grad_(True))
        assert mod.fallback_calls == 1, f"{plugin_name} failed to fail open for trainable weights"
        first_param.requires_grad_(False)
    finally:
        plugin.unpatch_module(mod)

    # enable_frozen_bwd=False MUST fail open when z.requires_grad=True.
    mod.fallback_calls = 0
    assert plugin.patch_module(mod, cache=cache, enable_frozen_bwd=False).active
    try:
        if plugin_name == "esmfold2":
            _ = mod(z0.clone().requires_grad_(True))
        else:
            _ = mod(s0.clone().requires_grad_(True), z0.clone().requires_grad_(True))
        assert mod.fallback_calls == 1
    finally:
        plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 4. Boltz-2 trunkv2.MSAModule MSA_OPM_AFTER_PWA gate & precision_mode opt-in
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_boltz2_trunkv2_msa_gate_and_precision_mode_opt_in(monkeypatch: pytest.MonkeyPatch):
    from ariax_formers.plugins import boltz2, esmfold2, openfold3, protenix
    from ariax_formers.torch.ops import OpFlag
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    _EF2Trunk, _FullPairformer = _build_pairformer_mocks()

    class _MockOpm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(64)
            self.proj_a = nn.Linear(64, 32, bias=False)
            self.proj_b = nn.Linear(64, 32, bias=False)
            self.proj_o = nn.Linear(32 * 32, 128, bias=False)

    class _MockPwa(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_m = nn.LayerNorm(64)
            self.norm_z = nn.LayerNorm(128)
            self.proj_z = nn.Linear(128, 8, bias=False)
            self.proj_v = nn.Linear(64, 256, bias=False)
            self.proj_g = nn.Linear(64, 256, bias=False)
            self.proj_o = nn.Linear(256, 64, bias=False)

    class _MockMsaTrans(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(64)
            self.fc1 = nn.Linear(64, 256, bias=False)
            self.fc2 = nn.Linear(128, 64, bias=False)

    class _MockTriMul(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_in = nn.LayerNorm(128)
            self.norm_out = nn.LayerNorm(128)
            self.proj_a_in = nn.Linear(128, 128, bias=False)
            self.proj_a_gate = nn.Linear(128, 128, bias=False)
            self.proj_b_in = nn.Linear(128, 128, bias=False)
            self.proj_b_gate = nn.Linear(128, 128, bias=False)
            self.proj_out = nn.Linear(128, 128, bias=False)
            self.proj_out_gate = nn.Linear(128, 128, bias=False)

    class _MockTriAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_norm = nn.LayerNorm(128)
            self.linear_q = nn.Linear(128, 128, bias=False)
            self.linear_k = nn.Linear(128, 128, bias=False)
            self.linear_v = nn.Linear(128, 128, bias=False)
            self.linear_g = nn.Linear(128, 128, bias=False)
            self.linear_b = nn.Linear(128, 4, bias=False)
            self.linear_o = nn.Linear(128, 128, bias=False)

    class _MockPairTrans(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(128)
            self.fc1 = nn.Linear(128, 512, bias=False)
            self.fc2 = nn.Linear(256, 128, bias=False)

    blk = nn.Module()
    blk.outer_product_mean = _MockOpm()
    blk.pair_weighted_averaging = _MockPwa()
    blk.msa_transition = _MockMsaTrans()
    blk.tri_mul_out = _MockTriMul()
    blk.tri_mul_in = _MockTriMul()
    blk.tri_att_start = _MockTriAttn()
    blk.tri_att_end = _MockTriAttn()
    blk.transition_z = _MockPairTrans()

    msa_v2 = nn.Module()
    msa_v2.layers = nn.ModuleList([blk])
    msa_v2._opm_after_pwa = True

    if not hasattr(OpFlag, "MSA_OPM_AFTER_PWA"):
        assert boltz2.detect_boltz2_module(msa_v2) is None
        # Simulate W234-CORE-WIRE adding OpFlag.MSA_OPM_AFTER_PWA (bit 20).
        bit_val = 1 << 20
        monkeypatch.setattr(OpFlag, "MSA_OPM_AFTER_PWA", bit_val, raising=False)
        spec = boltz2.detect_boltz2_module(msa_v2)
        assert spec is not None and spec.kind == "msa"
        assert bool(spec.op_flags & bit_val)
    else:
        spec = boltz2.detect_boltz2_module(msa_v2)
        assert spec is not None and spec.kind == "msa"
        assert bool(spec.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA))

    # Invalid precision_mode fails loudly across all 4 plugins.
    for mod_factory, plugin in (
        (_EF2Trunk, esmfold2),
        (lambda: _FullPairformer(fused_trans=True, attn_mask_bias=-1e6), boltz2),
        (lambda: _FullPairformer(fused_trans=False, attn_mask_bias=-1e9), protenix),
        (lambda: _FullPairformer(fused_trans=False, attn_mask_bias=-1e9, nested_of3=True), openfold3),
    ):
        with pytest.raises(ValueError, match="precision_mode"):
            plugin.patch_module(mod_factory(), precision_mode="invalid_mode")

    # Use live OpFlag precision bits when present, otherwise simulate W234-CORE-WIRE bits.
    mxfp8_bit = int(getattr(OpFlag, "FAST_MXFP8", 1 << 21))
    fp8_f16_bit = int(getattr(OpFlag, "FAST_FP8_F16", 1 << 22))
    comp_bit = int(getattr(OpFlag, "COMP_HBM_STORAGE", 1 << 23))
    if not hasattr(OpFlag, "FAST_MXFP8"):
        monkeypatch.setattr(OpFlag, "FAST_MXFP8", mxfp8_bit, raising=False)
    if not hasattr(OpFlag, "FAST_FP8_F16"):
        monkeypatch.setattr(OpFlag, "FAST_FP8_F16", fp8_f16_bit, raising=False)
    if not hasattr(OpFlag, "COMP_HBM_STORAGE"):
        monkeypatch.setattr(OpFlag, "COMP_HBM_STORAGE", comp_bit, raising=False)

    assert boltz2._resolve_precision_mode_flags("exact") == 0
    assert boltz2._resolve_precision_mode_flags("fast_mxfp8") == mxfp8_bit
    assert boltz2._resolve_precision_mode_flags("fast_fp8_f16") == fp8_f16_bit
    assert boltz2._resolve_precision_mode_flags("comp_storage") == comp_bit

    # End-to-end spy verifying precision_mode bit reaches pairformer_fwd / pair_only_fwd.
    seen_flags: list[int] = []
    orig_pf = torch.ops.ariax_formers.pairformer_fwd
    orig_po = torch.ops.ariax_formers.pair_only_fwd
    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", lambda *a: (seen_flags.append(int(a[7])), orig_pf(*a))[1])
    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", lambda *a: (seen_flags.append(int(a[5])), orig_po(*a))[1])

    b2 = _FullPairformer(fused_trans=True, attn_mask_bias=-1e6).eval()
    for p in b2.parameters():
        p.requires_grad_(False)
    ef2 = _EF2Trunk().eval()
    for p in ef2.parameters():
        p.requires_grad_(False)
    cache = TorchWeightSlabCache()
    assert boltz2.patch_module(b2, cache=cache, precision_mode="fast_mxfp8").active
    assert esmfold2.patch_module(ef2, cache=cache, precision_mode="comp_storage").active
    try:
        _ = b2(torch.randn(1, 2, 384), torch.randn(1, 2, 2, 128))
        _ = ef2(torch.randn(1, 2, 2, 256))
    finally:
        boltz2.unpatch_module(b2)
        esmfold2.unpatch_module(ef2)
    assert bool(seen_flags[0] & mxfp8_bit)
    assert bool(seen_flags[1] & comp_bit)


