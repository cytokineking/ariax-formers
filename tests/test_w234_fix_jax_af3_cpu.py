# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Regression tests for Wave 2-4 audit fixes P1-16, P1-17, and P1-18
(AlphaFold 3 JAX / XLA FFI bindings, native sizing & packing, masks, and ref math).
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

from ariax_formers.jax import pairformer_ops as pf_ops
from ariax_formers.plugins import alphafold3 as af3_plugin

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    HAS_JAX = False

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers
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


def _make_trans_w(
    rng: np.random.Generator, c: int, hidden: int, *, adaln: bool = False
) -> dict[str, np.ndarray]:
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
        w["og_w"] = _rng_mat(rng, (c_s, c_s))
        w["og_b"] = np.full((c_s,), -2.0, dtype=np.float32)
    else:
        w["ln_s_scale"] = np.ones((c_s,), dtype=np.float32)
        w["ln_z_scale"] = np.ones((c_z,), dtype=np.float32)
        w["z_proj_w"] = _rng_mat(rng, (h_s, c_z))
    return w


def _build_host_pf_so(tmp_path: Path) -> Path:
    cc = shutil.which("clang++") or shutil.which("g++-16")
    assert cc is not None, "Expected clang++ or g++-16 on PATH"
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    out_so = tmp_path / f"libariax_formers_core_host{suffix}"
    res = subprocess.run(
        [
            cc,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DTC2_HAS_CUDA=0",
            "-fPIC",
            "-shared",
            str(REPO_ROOT / "csrc" / "core" / "engine" / "pairformer_engine.cpp"),
            str(REPO_ROOT / "csrc" / "core" / "core" / "afm_pairformer_api.cpp"),
            "-o",
            str(out_so),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Host core build failed:\n{res.stderr}"
    assert out_so.is_file()
    return out_so


def _extract_custom_call_attrs(mlir: str, target: str) -> dict[str, tuple[str, str]]:
    """Parse ``mhlo.backend_config = {...}`` for ``@target`` into ``{name: (value, type)}``."""
    pattern = rf"stablehlo\.custom_call @{re.escape(target)}\(.*?mhlo\.backend_config = \{{([^}}]*)\}}"
    m = re.search(pattern, mlir, flags=re.DOTALL)
    assert m is not None, f"Could not find custom_call @{target} backend_config in MLIR:\n{mlir}"
    attrs: dict[str, tuple[str, str]] = {}
    for part in m.group(1).split(","):
        part = part.strip()
        if not part:
            continue
        am = re.match(r"^([a-zA-Z0-9_]+)\s*=\s*([^\s:]+)\s*:\s*([a-z0-9]+)$", part)
        assert am is not None, f"Unexpected MLIR attribute fragment: {part!r} in {m.group(1)!r}"
        attrs[am.group(1)] = (am.group(2), am.group(3))
    return attrs


def _extract_cpp_handler_attrs() -> dict[str, dict[str, str]]:
    src = (REPO_ROOT / "csrc" / "jax_ffi" / "pairformer_ffi.cpp").read_text(encoding="utf-8")
    out: dict[str, dict[str, str]] = {}
    for sym in pf_ops.PAIRFORMER_FFI_TARGETS:
        m = re.search(rf"XLA_FFI_DEFINE_HANDLER_SYMBOL\(\s*{sym}\b.*?\)\);", src, flags=re.DOTALL)
        assert m is not None, f"Handler {sym} not found in pairformer_ffi.cpp"
        block = m.group(0)
        attrs: dict[str, str] = {}
        for cpp_t, name in re.findall(r'\.Attr<([^>]+)>\("([^"]+)"\)', block):
            attrs[name] = "i32" if cpp_t == "int32_t" else ("f32" if cpp_t == "float" else cpp_t)
        out[sym] = attrs
    return out


# ---------------------------------------------------------------------------
# P1-16: Exact i32 / f32 XLA FFI attribute lowering across all 5 handlers
# ---------------------------------------------------------------------------

def test_pairformer_ffi_cpp_host_compile_and_pack_struct_sizes(tmp_path: Path):
    assert ctypes.sizeof(pf_ops.CAfmPfTriMulRaw) == 144
    assert ctypes.sizeof(pf_ops.CAfmPfTriAttnRaw) == 80
    assert ctypes.sizeof(pf_ops.CAfmPfTransRaw) == 120
    assert ctypes.sizeof(pf_ops.CAfmPfSingleApbRaw) == 152
    assert ctypes.sizeof(pf_ops.CAfmPfMsaOpmRaw) == 64
    assert ctypes.sizeof(pf_ops.CAfmPfMsaPwaRaw) == 72
    assert ctypes.sizeof(pf_ops.CAfmPfPackBlockArgs) == 1304

    cc = shutil.which("clang++") or shutil.which("g++-16")
    assert cc is not None
    out_obj = tmp_path / "pairformer_ffi.o"
    res = subprocess.run(
        [
            cc,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DTC2_HAS_CUDA=0",
            "-DTC2_NO_XLA_FFI",
            "-c",
            str(REPO_ROOT / "csrc" / "jax_ffi" / "pairformer_ffi.cpp"),
            "-o",
            str(out_obj),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"{cc} failed:\n{res.stderr}"
    assert out_obj.is_file()


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this venv")
def test_p1_16_all_five_ffi_handlers_lower_exact_i32_and_f32_attrs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pf_ops, "ensure_pairformer_ffi_registered", lambda **_: pf_ops.PAIRFORMER_FFI_TARGETS)
    cpp_attrs = _extract_cpp_handler_attrs()

    # 1) afm_jax_pf_pairformer_fwd (both save_for_bwd=False and save_for_bwd=True)
    #    and afm_jax_pf_pairformer_bwd (via jax.grad / custom_vjp lowering).
    L, C_z, C_s = 64, 128, 384
    pf_cfg = {
        "arch_id": 120,
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA,
        "num_blocks": 2,
        "L": L,
        "C_z": C_z,
        "C_z_mid": C_z,
        "C_s": C_s,
        "H_tri": 4,
        "D_tri": 32,
        "H_s": 16,
        "D_s": 24,
        "trans_factor": 4,
        "ln_eps_f32": 1e-5,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
    }
    pf_sizes = pf_ops.query_pairformer_sizes(pf_cfg)
    pf_slab = pf_ops.PackedPairformerSlab(
        slab=jnp.zeros((pf_sizes["slab_bytes"],), dtype=jnp.uint8),
        cfg=pf_cfg,
        sizes=pf_sizes,
        weights=(),
        using_native_slab=True,
    )
    s = jnp.zeros((L, C_s), dtype=jnp.bfloat16)
    z = jnp.zeros((L, L, C_z), dtype=jnp.bfloat16)

    for save_bwd in (False, True):
        lowered_pf = jax.jit(
            lambda sa, za: pf_ops.pairformer_fwd_jax(sa, za, pf_slab, save_for_bwd=save_bwd, use_ffi=True)
        ).lower(s, z).as_text()
        assert ": i64" not in lowered_pf.split("mhlo.backend_config")[1].split("}")[0]
        assert ": f64" not in lowered_pf.split("mhlo.backend_config")[1].split("}")[0]
        got = _extract_custom_call_attrs(lowered_pf, "afm_jax_pf_pairformer_fwd")
        assert {k: t for k, (_, t) in got.items()} == cpp_attrs["afm_jax_pf_pairformer_fwd"]
        assert got["save_for_bwd"] == ("1" if save_bwd else "0", "i32")
        assert got["ln_eps_f32"][1] == "f32"

    # Lower custom_vjp forward + backward to inspect afm_jax_pf_pairformer_bwd.
    def _loss(sa, za):
        so, zo = pf_ops.pairformer_fwd_jax(sa, za, pf_slab, use_ffi=True)
        return jnp.sum(so.astype(jnp.float32)) + jnp.sum(zo.astype(jnp.float32))

    lowered_bwd = jax.jit(jax.grad(_loss, argnums=(0, 1))).lower(s, z).as_text()
    got_bwd = _extract_custom_call_attrs(lowered_bwd, "afm_jax_pf_pairformer_bwd")
    assert {k: t for k, (_, t) in got_bwd.items()} == cpp_attrs["afm_jax_pf_pairformer_bwd"]

    # 2) afm_jax_pf_pair_only_fwd
    po_cfg = dict(pf_cfg, C_s=0, H_s=0, D_s=0, op_flags=pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    po_sizes = pf_ops.query_pairformer_sizes(po_cfg)
    po_slab = pf_ops.PackedPairformerSlab(
        slab=jnp.zeros((po_sizes["slab_bytes"],), dtype=jnp.uint8),
        cfg=po_cfg,
        sizes=po_sizes,
        weights=(),
        using_native_slab=True,
    )
    lowered_po = jax.jit(lambda za: pf_ops.pair_only_fwd_jax(za, po_slab, use_ffi=True)).lower(z).as_text()
    got_po = _extract_custom_call_attrs(lowered_po, "afm_jax_pf_pair_only_fwd")
    assert {k: t for k, (_, t) in got_po.items()} == cpp_attrs["afm_jax_pf_pair_only_fwd"]

    # 3) afm_jax_pf_msa_module_fwd
    N_msa, C_m = 4, 64
    msa_cfg = {
        "arch_id": 120,
        "model_kind": pf_ops.AFM_PF_MODEL_MSA_PAIRFORMER,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA,
        "num_blocks": 1,
        "L": L,
        "N_msa": N_msa,
        "C_z": C_z,
        "C_z_mid": C_z,
        "C_m": C_m,
        "H_tri": 4,
        "D_tri": 32,
        "H_m": 8,
        "D_m": 8,
        "trans_factor": 4,
        "ln_eps_f32": 1e-5,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
    }
    msa_sizes = pf_ops.query_pairformer_sizes(msa_cfg)
    msa_slab = pf_ops.PackedPairformerSlab(
        slab=jnp.zeros((msa_sizes["slab_bytes"],), dtype=jnp.uint8),
        cfg=msa_cfg,
        sizes=msa_sizes,
        weights=(),
        using_native_slab=True,
    )
    m = jnp.zeros((N_msa, L, C_m), dtype=jnp.bfloat16)
    lowered_msa = jax.jit(lambda ma, za: pf_ops.msa_module_fwd_jax(ma, za, msa_slab, use_ffi=True)).lower(m, z).as_text()
    got_msa = _extract_custom_call_attrs(lowered_msa, "afm_jax_pf_msa_module_fwd")
    assert {k: t for k, (_, t) in got_msa.items()} == cpp_attrs["afm_jax_pf_msa_module_fwd"]

    # 4) afm_jax_pf_diff_transformer_fwd
    B = 4
    diff_cfg = {
        "arch_id": 120,
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": (
            pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_APB
            | pf_ops.AFM_PF_OP_SINGLE_ADALN
            | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        ),
        "num_blocks": 2,
        "L": L,
        "B_samples": B,
        "C_z": 0,
        "C_z_mid": 0,
        "C_s": C_s,
        "H_s": 16,
        "D_s": 24,
        "trans_factor": 4,
        "ln_eps_f32": 1e-5,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
    }
    diff_sizes = pf_ops.query_pairformer_sizes(diff_cfg)
    diff_slab = pf_ops.PackedPairformerSlab(
        slab=jnp.zeros((diff_sizes["slab_bytes"],), dtype=jnp.uint8),
        cfg=diff_cfg,
        sizes=diff_sizes,
        weights=(),
        using_native_slab=True,
    )
    a = jnp.zeros((B, L, C_s), dtype=jnp.bfloat16)
    pb = jnp.zeros((16, L, L), dtype=jnp.bfloat16)
    lowered_diff = jax.jit(
        lambda aa, sc: pf_ops.diff_transformer_fwd_jax(aa, sc, diff_slab, pair_bias_in=pb, use_ffi=True)
    ).lower(a, a).as_text()
    got_diff = _extract_custom_call_attrs(lowered_diff, "afm_jax_pf_diff_transformer_fwd")
    assert {k: t for k, (_, t) in got_diff.items()} == cpp_attrs["afm_jax_pf_diff_transformer_fwd"]

    # P1-18(a): verify absent masks lower to empty rank-1 buffers (tensor<0xui8>, tensor<0xf32>).
    assert "tensor<64xui8>" not in lowered_pf
    assert "tensor<64x64xui8>" not in lowered_pf
    assert "tensor<0xui8>" in lowered_pf
    assert "tensor<0xui8>" in lowered_po
    assert "tensor<0xui8>" in lowered_msa
    assert "tensor<0xf32>" in lowered_msa
    assert "tensor<4x64xui8>" not in lowered_msa
    assert "tensor<0xui8>" in lowered_diff


# ---------------------------------------------------------------------------
# P1-17: Exact native sizing, packing, ref-slab guard, and AF3 adapter cache
# ---------------------------------------------------------------------------

def test_p1_17_sizing_matches_native_cpp_exact_matrix(tmp_path: Path):
    host_so = _build_host_pf_so(tmp_path)
    cases = [
        # AF3 Pairformer L=128 C_z=128 (audit case: >= 8,388,608 B, NOT 131,072!)
        {
            "arch_id": 120, "model_kind": pf_ops.AFM_PF_MODEL_AF3,
            "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS,
            "num_blocks": 2, "L": 128, "C_z": 128, "C_z_mid": 128, "C_s": 384,
            "H_tri": 4, "D_tri": 32, "H_s": 16, "D_s": 24, "trans_factor": 4,
        },
        # AF3 Pairformer on Hopper sm_90a with MXFP8 disabled and biases enabled
        {
            "arch_id": 90, "model_kind": pf_ops.AFM_PF_MODEL_AF3,
            "op_flags": (
                pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB
                | pf_ops.AFM_PF_OP_TRIMUL_HAS_BIAS | pf_ops.AFM_PF_OP_TRIATTN_HAS_BIAS
            ),
            "num_blocks": 3, "L": 256, "C_z": 128, "C_z_mid": 128, "C_s": 384,
            "H_tri": 4, "D_tri": 32, "H_s": 16, "D_s": 24, "trans_factor": 4,
        },
        # SM120a FAST_MXFP8 C_z=256 pair-only
        {
            "arch_id": 120, "model_kind": pf_ops.AFM_PF_MODEL_ESMFOLD2,
            "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SKIP_TRIATTN | pf_ops.AFM_PF_OP_FAST_MXFP8,
            "num_blocks": 4, "L": 128, "C_z": 256, "C_z_mid": 256, "C_s": 0,
            "H_tri": 0, "D_tri": 0, "H_s": 0, "D_s": 0, "trans_factor": 4,
        },
        # SM100a ReLU pair-only with RMSNorm
        {
            "arch_id": 100, "model_kind": pf_ops.AFM_PF_MODEL_OPENFOLD3,
            "op_flags": 0, "num_blocks": 1, "L": 64, "C_z": 64, "C_z_mid": 64, "C_s": 0,
            "H_tri": 4, "D_tri": 16, "H_s": 0, "D_s": 0, "trans_factor": 2,
            "norm_kind": pf_ops.AFM_PF_NORM_RMS, "norm_has_offset": False,
        },
        # Boltz-2 MSA module
        {
            "arch_id": 120, "model_kind": pf_ops.AFM_PF_MODEL_MSA_PAIRFORMER,
            "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS,
            "num_blocks": 2, "L": 128, "N_msa": 32, "C_z": 128, "C_z_mid": 128, "C_m": 64,
            "H_tri": 4, "D_tri": 32, "H_m": 8, "D_m": 8, "trans_factor": 4,
        },
        # DiffusionTransformer B_samples=1 vs B_samples=8
        {
            "arch_id": 120, "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
            "op_flags": (
                pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB
                | pf_ops.AFM_PF_OP_SINGLE_ADALN | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
            ),
            "num_blocks": 3, "L": 128, "B_samples": 1, "C_z": 0, "C_z_mid": 0, "C_s": 384,
            "H_s": 16, "D_s": 24, "trans_factor": 4,
        },
        {
            "arch_id": 120, "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
            "op_flags": (
                pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB
                | pf_ops.AFM_PF_OP_SINGLE_ADALN | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
            ),
            "num_blocks": 3, "L": 128, "B_samples": 8, "C_z": 0, "C_z_mid": 0, "C_s": 384,
            "H_s": 16, "D_s": 24, "trans_factor": 4,
        },
    ]
    results = []
    for cfg in cases:
        native = pf_ops.query_pairformer_sizes(cfg, so_path=host_so, require_native=True)
        analytical = pf_ops._compute_pairformer_sizes_analytical(cfg)
        assert analytical == native, f"Mismatch for cfg={cfg}:\nanalytical={analytical}\nnative={native}"
        results.append(native)

    # Audit exact checks at L=128, C_z=128, C_s=384, num_blocks=2:
    af3_128 = results[0]
    assert af3_128["fwd_scratch_bytes"] >= 8_388_608
    z_only_bytes = 2 * pf_ops._align256(128 * 128 * 128 * 2)
    assert af3_128["bwd_tape_bytes"] > z_only_bytes
    expected_t0_stride = pf_ops._align256(pf_ops._align256(128 * 128 * 128 * 2) + 128 * 384 * 2)
    assert af3_128["bwd_tape_bytes"] == pf_ops._align256(2 * expected_t0_stride)
    assert af3_128["cublas_ws_bytes"] == pf_ops.AFM_PF_CUBLAS_WS_BYTES
    # Diffusion scratch scales with B_samples.
    assert results[6]["fwd_scratch_bytes"] > results[5]["fwd_scratch_bytes"]


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this venv")
def test_p1_17_native_pack_guard_and_af3_adapter_slab_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rng = np.random.default_rng(101)
    L, C_z, C_s = 64, 128, 384
    cfg = {
        "arch_id": 120,
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS,
        "num_blocks": 1,
        "L": L,
        "C_z": C_z,
        "C_z_mid": C_z,
        "C_s": C_s,
        "H_tri": 4,
        "D_tri": 32,
        "H_s": 16,
        "D_s": 24,
        "trans_factor": 4,
    }
    bw = {
        "tm_out": _make_trimul_w(rng, C_z, C_z),
        "tm_in": _make_trimul_w(rng, C_z, C_z),
        "ta_start": _make_triattn_w(rng, C_z, 4, 32),
        "ta_end": _make_triattn_w(rng, C_z, 4, 32),
        "pair_trans": _make_trans_w(rng, C_z, C_z * 4),
        "single_apb": _make_single_apb_w(rng, C_s, C_z, 16, 24),
        "single_trans": _make_trans_w(rng, C_s, C_s * 4),
    }

    # On CPU, explicit use_native=True fails cleanly.
    with pytest.raises(RuntimeError, match="libariax_formers_core|CUDA"):
        pf_ops.pack_pairformer_slab_jax([bw], cfg, use_native=True)

    # Verify native packing populates CAfmPfPackBlockArgs correctly via mocked CUDA buffers + host .so.
    host_so = _build_host_pf_so(tmp_path)
    captured_pack: list[tuple[int, int, int, int, int]] = []
    real_core = pf_ops._load_core_lib(host_so)
    assert real_core is not None

    class _FakeCore:
        def afm_pf_query_sizes(self, cfg_p, sz_p):
            return real_core.afm_pf_query_sizes(cfg_p, sz_p)

        def afm_pf_pack_block_weights(self, args_p, stream_p):
            a = args_p._obj
            captured_pack.append((
                int(a.struct_bytes),
                int(a.blk_idx),
                int(a.out_slab_bytes),
                int(a.tm_out.left_p_w or 0),
                int(a.single_apb.q_w or 0),
                int(stream_p.value or 0),
            ))
            return 0

    class _FakeCudaArr:
        def __init__(self, shape: tuple[int, ...], ptr: int):
            self.shape = shape
            self._ptr = ptr

        @property
        def __cuda_array_interface__(self):
            return {"data": (self._ptr, False), "shape": self.shape, "typestr": "|u1", "version": 3}

        def block_until_ready(self):
            return self

    next_ptr = [0x1000000]

    def _fake_zeros(shape, dtype=None):
        p = next_ptr[0]
        next_ptr[0] += 0x100000
        return _FakeCudaArr(tuple(shape), p)

    def _fake_ascontiguous(x):
        if isinstance(x, _FakeCudaArr):
            return x
        p = next_ptr[0]
        next_ptr[0] += 0x10000
        return _FakeCudaArr(np.shape(x), p)

    fake_jnp = types.SimpleNamespace(
        zeros=_fake_zeros,
        asarray=lambda x, dtype=None: x,
        ascontiguousarray=_fake_ascontiguous,
        uint8=np.uint8,
        float32=np.float32,
        bfloat16=jnp.bfloat16,
    )
    fake_jax = types.SimpleNamespace(devices=lambda: [types.SimpleNamespace(platform="cuda")])
    monkeypatch.setattr(pf_ops, "_load_core_lib", lambda _p=None: _FakeCore())
    monkeypatch.setattr(pf_ops, "_lazy_jax", lambda: (fake_jax, fake_jnp))
    native_slab = pf_ops.pack_pairformer_slab_jax([bw], cfg, use_native=True, stream=0x42)
    assert native_slab.using_native_slab is True
    assert len(captured_pack) == 1
    sb, bi, out_b, lp_ptr, q_ptr, st_val = captured_pack[0]
    assert sb == 1304
    assert bi == 0
    assert out_b == native_slab.sizes["slab_bytes"]
    assert lp_ptr != 0 and q_ptr != 0
    assert st_val == 0x42

    # Undo mock for remaining real-JAX CPU tests.
    monkeypatch.undo()

    # Prohibiting native FFI dispatch when using_native_slab=False:
    s_cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS,
        "num_blocks": 1, "L": 3, "C_z": 4, "C_z_mid": 4, "C_s": 4,
        "H_tri": 2, "D_tri": 2, "H_s": 2, "D_s": 2, "trans_factor": 2,
    }
    sbw = {
        "tm_out": _make_trimul_w(rng, 4, 4),
        "tm_in": _make_trimul_w(rng, 4, 4),
        "ta_start": _make_triattn_w(rng, 4, 2, 2),
        "ta_end": _make_triattn_w(rng, 4, 2, 2),
        "pair_trans": _make_trans_w(rng, 4, 8),
        "single_apb": _make_single_apb_w(rng, 4, 4, 2, 2),
        "single_trans": _make_trans_w(rng, 4, 8),
    }
    ref_slab = pf_ops.pack_pairformer_slab_jax([sbw], s_cfg, use_native=False)
    assert ref_slab.using_native_slab is False
    monkeypatch.setattr(pf_ops, "ensure_pairformer_ffi_registered", lambda **_: pf_ops.PAIRFORMER_FFI_TARGETS)
    s3 = jnp.zeros((3, 4), dtype=jnp.float32)
    z3 = jnp.zeros((3, 3, 4), dtype=jnp.float32)
    m3 = jnp.zeros((2, 3, 4), dtype=jnp.float32)
    for fn, args in (
        (pf_ops.pairformer_fwd_jax, (s3, z3, ref_slab)),
        (pf_ops.pair_only_fwd_jax, (z3, ref_slab)),
        (pf_ops.msa_module_fwd_jax, (m3, z3, ref_slab)),
        (pf_ops.diff_transformer_fwd_jax, (jnp.zeros((2, 3, 4)), jnp.zeros((2, 3, 4)), ref_slab)),
    ):
        with pytest.raises(RuntimeError, match="using_native_slab=True"):
            fn(*args, use_ffi=True)

    # use_ffi=None on a ref slab silently falls back to pure JAX even when targets look registered.
    s_out, z_out = pf_ops.pairformer_fwd_jax(s3, z3, ref_slab, use_ffi=None)
    assert s_out is not None and z_out.shape == (3, 3, 4)

    # AF3 adapter auto-packs and caches _afm_packed_slab cleanly (including Haiku {"w": [in, out]} leaves).
    class _AdapterMod:
        def __init__(self, blocks, mcfg):
            self._afm_blocks = blocks
            self._afm_cfg = mcfg

    mod_inst = _AdapterMod([sbw], s_cfg)
    assert not hasattr(mod_inst, "_afm_packed_slab")
    res1 = pf_ops.af3_ffi_backend("PairformerStack", mod_inst, s3, z3)
    assert res1 is not None
    cached = getattr(mod_inst, "_afm_packed_slab", None)
    assert isinstance(cached, pf_ops.PackedPairformerSlab)
    res2 = pf_ops.af3_ffi_backend("PairformerStack", mod_inst, s3, z3)
    assert mod_inst._afm_packed_slab is cached
    np.testing.assert_allclose(np.asarray(res1[0]), np.asarray(res2[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(res1[1]), np.asarray(res2[1]), atol=1e-6)

    # Also test alphafold3.ensure_af3_packed_slab with Haiku {"w": [in, out]} dict format.
    haiku_blk = {"tm_out": dict(sbw["tm_out"], left_p_w={"w": sbw["tm_out"]["left_p_w"].T})}
    hk_blk = dict(sbw, **haiku_blk)
    hk_inst = _AdapterMod([hk_blk], s_cfg)
    hk_slab = af3_plugin.ensure_af3_packed_slab("PairformerStack", hk_inst, s3, z3, use_native=False)
    assert hk_inst._afm_packed_slab is hk_slab
    np.testing.assert_allclose(hk_slab.weights[0]["tm_out"]["left_p_w"], sbw["tm_out"]["left_p_w"], atol=1e-6)

    # Empty dummy module fails open returning None cleanly.
    class _DummyMod:
        pass

    assert pf_ops.af3_ffi_backend("PairformerStack", _DummyMod(), s3, z3) is None

    # Frozen/slotted module still caches packed slab in weakref fallback cache.
    class _SlottedMod:
        __slots__ = ("_afm_blocks", "_afm_cfg", "__weakref__")

        def __init__(self, blocks, mcfg):
            self._afm_blocks = blocks
            self._afm_cfg = mcfg

    sl_inst = _SlottedMod([sbw], s_cfg)
    sl_slab1 = af3_plugin.ensure_af3_packed_slab("PairformerStack", sl_inst, s3, z3, use_native=False)
    sl_slab2 = af3_plugin.ensure_af3_packed_slab("PairformerStack", sl_inst, s3, z3, use_native=False)
    assert sl_slab1 is sl_slab2


# ---------------------------------------------------------------------------
# P1-18: Ending TriAttn bias, weighted OPM, Boltz-2 MSA bit-20, mask handling
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this venv")
def test_p1_18_ending_triattn_bias_and_weighted_opm_exact_probes():
    # Probe (b): Asymmetric ending-attention bias matching trimul_c256_tu.cu:827-830.
    L, C, H, D = 2, 2, 1, 2
    z = jnp.array([[[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32)
    pm = jnp.ones((L, L), dtype=jnp.uint8)
    w_ta = {
        "ln_scale": jnp.ones((C,), dtype=jnp.float32),
        "q_w": jnp.zeros((H * D, C), dtype=jnp.float32),
        "k_w": jnp.zeros((H * D, C), dtype=jnp.float32),
        "v_w": jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
        "g_w": jnp.zeros((H * D, C), dtype=jnp.float32),
        "b_w": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
        "o_w": jnp.eye(C, dtype=jnp.float32),
    }
    cfg0 = {
        "op_flags": 0,
        "ln_eps_f32": 1e-5,
        "norm_kind": pf_ops.AFM_PF_NORM_IDENTITY,
        "norm_has_offset": False,
        "H_tri": H,
        "D_tri": D,
        "attn_mask_bias": -1e9,
    }
    out0 = pf_ops._triattn_jax(jax, jnp, z, pm, w_ta, cfg0, ending=True)
    np.testing.assert_allclose(float(out0[1, 1, 1]), 0.3655293, rtol=1e-6, atol=1e-6)
    cfg1 = dict(cfg0, op_flags=pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE)
    out1 = pf_ops._triattn_jax(jax, jnp, z, pm, w_ta, cfg1, ending=True)
    np.testing.assert_allclose(float(out1[1, 1, 1]), 0.25, rtol=1e-6, atol=1e-6)

    # Probe (c): Single-row weighted OPM, w=2, eps=0.001 -> 0.9995002 (NOT 1.9990005).
    m = jnp.array([[[1.0, 1.0]]], dtype=jnp.float32)
    mm = jnp.ones((1, 1), dtype=jnp.uint8)
    w_opm = {
        "ln_scale": jnp.ones((2,), dtype=jnp.float32),
        "left_w": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
        "right_w": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
        "out_w": jnp.array([[1.0]], dtype=jnp.float32),
    }
    ocfg = {
        "op_flags": 0,
        "ln_eps_f32": 1e-5,
        "opm_eps": 0.001,
        "norm_kind": pf_ops.AFM_PF_NORM_IDENTITY,
        "norm_has_offset": False,
    }
    opm_w2 = pf_ops._opm_jax(jnp, m, mm, jnp.array([2.0], dtype=jnp.float32), w_opm, ocfg)
    np.testing.assert_allclose(float(opm_w2[0, 0, 0]), 0.9995002, rtol=1e-6, atol=1e-6)
    opm_wneg = pf_ops._opm_jax(jnp, m, mm, jnp.array([-3.0], dtype=jnp.float32), w_opm, ocfg)
    np.testing.assert_allclose(float(opm_wneg[0, 0, 0]), 0.0, atol=1e-7)


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this venv")
def test_p1_18_boltz2_msa_bit20_ordering_pwa_pair_mask_and_mask_provenance():
    rng = np.random.default_rng(77)
    N_msa, L, C_m, C_z, C_opm, H_m, D_m = 3, 4, 4, 4, 2, 2, 2
    base_flags = pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SKIP_TRIMUL | pf_ops.AFM_PF_OP_SKIP_TRIATTN
    bw = {
        "msa_opm": {
            "ln_scale": np.ones((C_m,), dtype=np.float32),
            "left_w": _rng_mat(rng, (C_opm, C_m), 0.3),
            "right_w": _rng_mat(rng, (C_opm, C_m), 0.3),
            "out_w": _rng_mat(rng, (C_z, C_opm * C_opm), 0.3),
        },
        "msa_pwa": {
            "ln_m_scale": np.ones((C_m,), dtype=np.float32),
            "ln_z_scale": np.ones((C_z,), dtype=np.float32),
            "z_proj_w": _rng_mat(rng, (H_m, C_z), 0.3),
            "v_w": _rng_mat(rng, (H_m * D_m, C_m), 0.3),
            "g_w": _rng_mat(rng, (H_m * D_m, C_m), 0.3),
            "o_w": _rng_mat(rng, (C_m, H_m * D_m), 0.3),
        },
        "msa_trans": _make_trans_w(rng, C_m, C_m * 2),
        "pair_trans": _make_trans_w(rng, C_z, C_z * 2),
    }
    m_in = jnp.asarray(_rng_mat(rng, (N_msa, L, C_m), 0.5))
    z_in = jnp.asarray(_rng_mat(rng, (L, L, C_z), 0.5))
    sm = jnp.ones((L,), dtype=jnp.uint8)
    pm_full = jnp.ones((L, L), dtype=jnp.uint8)
    pm_drop = pm_full.at[0, 2].set(0).at[1, 3].set(0)

    cfg_af3 = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": base_flags,
        "num_blocks": 1, "L": L, "N_msa": N_msa, "C_z": C_z, "C_z_mid": 0, "C_m": C_m,
        "H_tri": 0, "D_tri": 0, "H_m": H_m, "D_m": D_m, "trans_factor": 2,
    }
    cfg_b2 = dict(cfg_af3, model_kind=pf_ops.AFM_PF_MODEL_BOLTZ2, op_flags=base_flags | pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA)
    slab_af3 = pf_ops.pack_pairformer_slab_jax([bw], cfg_af3, use_native=False)
    slab_b2 = pf_ops.pack_pairformer_slab_jax([bw], cfg_b2, use_native=False)

    m_af3, z_af3 = pf_ops.msa_module_fwd_jax(m_in, z_in, slab_af3, seq_mask=sm, pair_mask=pm_full, use_ffi=False)
    m_b2, z_b2 = pf_ops.msa_module_fwd_jax(m_in, z_in, slab_b2, seq_mask=sm, pair_mask=pm_full, use_ffi=False)
    # Ordering MUST change both m_out and z_out!
    assert not np.allclose(np.asarray(m_af3), np.asarray(m_b2), atol=1e-5)
    assert not np.allclose(np.asarray(z_af3), np.asarray(z_b2), atol=1e-5)

    # Exact manual verification of Boltz-2 ordering: PWA -> MSATrans -> OPM -> PairTrans.
    m_exp = m_in + pf_ops._msa_pwa_jax(jax, jnp, m_in, z_in, sm, bw["msa_pwa"], slab_b2.cfg, pair_mask=pm_full)
    m_exp = m_exp + pf_ops._transition_jax(jax, jnp, m_exp, bw["msa_trans"], slab_b2.cfg)
    z_exp = z_in + pf_ops._opm_jax(jnp, m_exp, None, None, bw["msa_opm"], slab_b2.cfg, seq_mask=sm)
    z_exp = z_exp + pf_ops._transition_jax(jax, jnp, z_exp, bw["pair_trans"], slab_b2.cfg)
    np.testing.assert_allclose(np.asarray(m_b2), np.asarray(m_exp), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(z_b2), np.asarray(z_exp), rtol=1e-5, atol=1e-5)

    # Effective pair_mask MUST propagate into PWA (even when seq_mask is all ones).
    m_b2_pm, _ = pf_ops.msa_module_fwd_jax(m_in, z_in, slab_b2, seq_mask=sm, pair_mask=pm_drop, use_ffi=False)
    assert not np.allclose(np.asarray(m_b2_pm), np.asarray(m_b2), atol=1e-5)

    # Mask provenance: MASK_SEPARABLE_PADDED with seq_mask=None MUST NOT drop pair_mask!
    cfg_sep = dict(cfg_b2, op_flags=cfg_b2["op_flags"] | pf_ops.AFM_PF_OP_MASK_SEPARABLE_PADDED)
    slab_sep = pf_ops.pack_pairformer_slab_jax([bw], cfg_sep, use_native=False)
    m_sep_no_sm, _ = pf_ops.msa_module_fwd_jax(m_in, z_in, slab_sep, seq_mask=None, pair_mask=pm_drop, use_ffi=False)
    np.testing.assert_allclose(np.asarray(m_sep_no_sm), np.asarray(m_b2_pm), rtol=1e-6, atol=1e-6)
    # Whereas with seq_mask provided, MASK_SEPARABLE_PADDED drops pair_mask (mirrors pf_resolve_pair_masks).
    m_sep_with_sm, _ = pf_ops.msa_module_fwd_jax(m_in, z_in, slab_sep, seq_mask=sm, pair_mask=pm_drop, use_ffi=False)
    np.testing.assert_allclose(np.asarray(m_sep_with_sm), np.asarray(m_b2), rtol=1e-6, atol=1e-6)
