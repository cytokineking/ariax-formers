# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU/contract tests for W6B-Worker-3: AFM_FP8 BWD guard, weight packing & FP32 oracle."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVO_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "evoformer_48.cpp"
TRUNK_OPS_PY = REPO_ROOT / "python" / "ariax_formers" / "jax" / "trunk_ops.py"
VERIFY_SCRIPT = REPO_ROOT / "tools" / "verify_af2_gradients_fp32.py"


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("verify_af2_gradients_fp32", VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_af2_gradients_fp32"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_evoformer_48_fp8_bwd_guard_wired_and_preserves_w19() -> None:
    src = EVO_CPP.read_text(encoding="utf-8")
    assert "inline bool fp8_bwd_unsafe_enabled() noexcept" in src
    assert 'afm_env_eq_1("AFM_FP8_BWD_UNSAFE", "TC2_TRUNK_FP8_BWD_UNSAFE")' in src
    assert "inline void apply_fp8_bwd_guard(" in src

    # Both run_evoformer_fwd (save_mode-gated) and run_evoformer_bwd (always-gated) must call guard.
    fwd_body = src.split("Tc2Status run_evoformer_fwd(", 1)[1].split("Tc2Status run_evoformer_bwd(", 1)[0]
    bwd_body = src.split("Tc2Status run_evoformer_bwd(", 1)[1]
    assert "const bool fp8_bwd_guarded = save_mode && !fp8_unsafe_bwd;" in fwd_body
    assert "const bool fp8_active = rf.fp8_active && !fp8_bwd_guarded;" in fwd_body
    assert "apply_fp8_bwd_guard(save_mode, fp8_unsafe_bwd, &use_fp8_pt, &fp8_tm_req);" in fwd_body
    assert "if (save_mode && plan.fp8_tape_mode != 0u)" in fwd_body

    assert "const bool fp8_bwd_guarded = !fp8_unsafe_bwd;" in bwd_body
    assert "const bool fp8_active = rf.fp8_active && !fp8_bwd_guarded;" in bwd_body
    assert "apply_fp8_bwd_guard(/*is_bwd_or_save=*/true, fp8_unsafe_bwd, &use_fp8_pt, &fp8_tm_req);" in bwd_body
    assert "if (plan.fp8_tape_mode != 0u)" in bwd_body

    # Preserve W19-HF resolve_w6_run_flags check verbatim.
    body = src.split("inline ResolvedW6Flags resolve_w6_run_flags(", 1)[1].split(
        "inline Tc2Status fp8_run_pt_fwd_or_fallback(", 1
    )[0]
    non_mx = body.split("} else if (out.fp8_active) {", 1)[1].split("out.fp8_f16_acc =", 1)[0]
    assert 'afm_env_eq_1("AFM_FP8_SM90_PT", "TC2_TRUNK_FP8_SM90_PT")' in non_mx
    assert "(rf & TC2_RUNFLAG_FP8_SM90_PT) != 0u" in non_mx
    assert "out.use_fp8_pt = out.use_fp8_pt && legacy_pt_req;" in non_mx


def test_cpp_fp8_bwd_guard_behavior_compiled() -> None:
    """Compile and execute the exact apply_fp8_bwd_guard + fp8_bwd_unsafe_enabled logic with C++20 -Werror."""
    cxx = os.environ.get("CXX", "clang++")
    inc = REPO_ROOT / "csrc" / "core" / "core"
    src = EVO_CPP.read_text(encoding="utf-8")
    snippet_start = src.index("inline bool fp8_bwd_unsafe_enabled() noexcept")
    snippet_end = src.index("inline ResolvedW6Flags resolve_w6_run_flags(")
    guard_src = src[snippet_start:snippet_end]

    harness = f"""
#include <cassert>
#include <cstdlib>
#include "afm_env.hpp"
{guard_src}
int main() {{
  // Default: guard OFF override -> saved fwd & bwd forced false, nosave fwd stays true.
  assert(!fp8_bwd_unsafe_enabled());
  bool pt = true, tm = true;
  apply_fp8_bwd_guard(/*is_bwd_or_save=*/false, fp8_bwd_unsafe_enabled(), &pt, &tm);
  assert(pt && tm);
  apply_fp8_bwd_guard(/*is_bwd_or_save=*/true, fp8_bwd_unsafe_enabled(), &pt, &tm);
  assert(!pt && !tm);

  // Override via AFM_FP8_BWD_UNSAFE=1 enables unsafe FP8 compute in saved fwd/bwd.
  setenv("AFM_FP8_BWD_UNSAFE", "1", 1);
  assert(fp8_bwd_unsafe_enabled());
  pt = true; tm = true;
  apply_fp8_bwd_guard(/*is_bwd_or_save=*/true, fp8_bwd_unsafe_enabled(), &pt, &tm);
  assert(pt && tm);

  // Non-"1" values stay strictly fail-closed.
  setenv("AFM_FP8_BWD_UNSAFE", "true", 1);
  assert(!fp8_bwd_unsafe_enabled());
  unsetenv("AFM_FP8_BWD_UNSAFE");
  setenv("TC2_TRUNK_FP8_BWD_UNSAFE", "1", 1);
  assert(fp8_bwd_unsafe_enabled());
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp_path = Path(td) / "guard_test.cpp"
        bin_path = Path(td) / "guard_test"
        cpp_path.write_text(harness, encoding="utf-8")
        res = subprocess.run(
            [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{inc}", str(cpp_path), "-o", str(bin_path)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"Compile failed:\n{res.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"Guard probe failed:\n{run.stderr}"


def test_trunk_ops_fp8_bwd_guard_contract() -> None:
    src = TRUNK_OPS_PY.read_text(encoding="utf-8")
    assert '"AFM_FP8_BWD_UNSAFE"' in src
    assert '"TC2_TRUNK_FP8_BWD_UNSAFE"' in src
    assert "def fp8_bwd_unsafe_enabled() -> bool:" in src
    assert "def guard_run_flags_for_fp8_bwd(" in src
    assert "e_attrs = _guard_attrs_for_fp8_bwd(e_attrs)" in src
    assert "jax_attrs = _guard_attrs_for_fp8_bwd(jax_attrs)" in src

    try:
        from ariax_formers.jax import trunk_ops  # type: ignore
    except ModuleNotFoundError:
        pytest.skip("jax not installed in host CPU venv; verified source contract above")

    rf_in = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 8) | (1 << 11)  # EXPLICIT|FP8|FP8_TM|FP8_TAPE|SM90_PT
    with mock.patch.dict(os.environ, {"AFM_FP8_BWD_UNSAFE": "0"}, clear=False):
        assert not trunk_ops.fp8_bwd_unsafe_enabled()
        ns = int(trunk_ops.guard_run_flags_for_fp8_bwd(rf_in, save_for_bwd=False))
        assert ns == rf_in
        sv = int(trunk_ops.guard_run_flags_for_fp8_bwd(rf_in, save_for_bwd=True))
        assert (sv & (1 << 1)) == 0
        assert (sv & (1 << 2)) == 0
        assert (sv & (1 << 11)) == 0
        assert (sv & (1 << 8)) != 0  # HybB+ tape preserved!
        assert (sv & (1 << 10)) != 0  # FP8_TM_OFF set
        assert (sv & (1 << 12)) != 0  # FP8_TM_BWD_OFF set
        sig0 = trunk_ops.native_trunk_env_signature()
    with mock.patch.dict(os.environ, {"AFM_FP8_BWD_UNSAFE": "1"}, clear=False):
        assert trunk_ops.fp8_bwd_unsafe_enabled()
        sv_u = int(trunk_ops.guard_run_flags_for_fp8_bwd(rf_in, save_for_bwd=True))
        assert sv_u == rf_in
        sig1 = trunk_ops.native_trunk_env_signature()
    assert sig0 != sig1


def test_weight_packing_multimer_and_monomer_invariants() -> None:
    """Verify multimer fused vs monomer unfused extraction matches [out, in] TriMul/TriAttn & opm_first."""
    mod = _load_verify_module()
    rng = np.random.default_rng(11)

    def _make_scope(multimer: bool) -> dict[str, dict[str, np.ndarray]]:
        nb = 2
        s: dict[str, dict[str, np.ndarray]] = {}
        scope = mod.EVO_SCOPE

        def _ln(rel: str, c: int):
            s[f"{scope}/{rel}"] = {
                "scale": np.ones((nb, c), np.float32),
                "offset": np.zeros((nb, c), np.float32),
            }

        for tm_name in ("triangle_multiplication_outgoing", "triangle_multiplication_incoming"):
            if multimer:
                _ln(f"{tm_name}/left_norm_input", 128)
                _ln(f"{tm_name}/center_norm", 128)
                s[f"{scope}/{tm_name}/projection"] = {
                    "weights": rng.standard_normal((nb, 128, 256)).astype(np.float32),
                    "bias": rng.standard_normal((nb, 256)).astype(np.float32),
                }
                s[f"{scope}/{tm_name}/gate"] = {
                    "weights": rng.standard_normal((nb, 128, 256)).astype(np.float32),
                    "bias": rng.standard_normal((nb, 256)).astype(np.float32),
                }
            else:
                _ln(f"{tm_name}/layer_norm_input", 128)
                _ln(f"{tm_name}/center_layer_norm", 128)
                for side in ("left", "right"):
                    s[f"{scope}/{tm_name}/{side}_projection"] = {
                        "weights": rng.standard_normal((nb, 128, 128)).astype(np.float32),
                        "bias": rng.standard_normal((nb, 128)).astype(np.float32),
                    }
                    s[f"{scope}/{tm_name}/{side}_gate"] = {
                        "weights": rng.standard_normal((nb, 128, 128)).astype(np.float32),
                        "bias": rng.standard_normal((nb, 128)).astype(np.float32),
                    }
            s[f"{scope}/{tm_name}/output_projection"] = {
                "weights": rng.standard_normal((nb, 128, 128)).astype(np.float32),
                "bias": rng.standard_normal((nb, 128)).astype(np.float32),
            }
            s[f"{scope}/{tm_name}/gating_linear"] = {
                "weights": rng.standard_normal((nb, 128, 128)).astype(np.float32),
                "bias": rng.standard_normal((nb, 128)).astype(np.float32),
            }

        for ta_name in ("triangle_attention_starting_node", "triangle_attention_ending_node"):
            _ln(f"{ta_name}/query_norm", 128)
            s[f"{scope}/{ta_name}"] = {"feat_2d_weights": rng.standard_normal((nb, 128, 4)).astype(np.float32)}
            s[f"{scope}/{ta_name}/attention"] = {
                "query_w": rng.standard_normal((nb, 128, 4, 32)).astype(np.float32),
                "key_w": rng.standard_normal((nb, 128, 4, 32)).astype(np.float32),
                "value_w": rng.standard_normal((nb, 128, 4, 32)).astype(np.float32),
                "gating_w": rng.standard_normal((nb, 128, 4, 32)).astype(np.float32),
                "gating_b": rng.standard_normal((nb, 4, 32)).astype(np.float32),
                "output_w": rng.standard_normal((nb, 4, 32, 128)).astype(np.float32),
                "output_b": rng.standard_normal((nb, 128)).astype(np.float32),
            }

        _ln("outer_product_mean/layer_norm_input", 256)
        s[f"{scope}/outer_product_mean/left_projection"] = {
            "weights": rng.standard_normal((nb, 256, 32)).astype(np.float32),
            "bias": rng.standard_normal((nb, 32)).astype(np.float32),
        }
        s[f"{scope}/outer_product_mean/right_projection"] = {
            "weights": rng.standard_normal((nb, 256, 32)).astype(np.float32),
            "bias": rng.standard_normal((nb, 32)).astype(np.float32),
        }
        s[f"{scope}/outer_product_mean"] = {
            "output_w": rng.standard_normal((nb, 32, 32, 128)).astype(np.float32),
            "output_b": rng.standard_normal((nb, 128)).astype(np.float32),
        }
        _ln("msa_row_attention_with_pair_bias/query_norm", 256)
        _ln("msa_row_attention_with_pair_bias/feat_2d_norm", 128)
        s[f"{scope}/msa_row_attention_with_pair_bias"] = {
            "feat_2d_weights": rng.standard_normal((nb, 128, 8)).astype(np.float32),
        }
        s[f"{scope}/msa_row_attention_with_pair_bias/attention"] = {
            "query_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "key_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "value_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "gating_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "gating_b": rng.standard_normal((nb, 8, 32)).astype(np.float32),
            "output_w": rng.standard_normal((nb, 8, 32, 256)).astype(np.float32),
            "output_b": rng.standard_normal((nb, 256)).astype(np.float32),
        }
        _ln("msa_column_attention/query_norm", 256)
        s[f"{scope}/msa_column_attention/attention"] = {
            "query_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "key_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "value_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "gating_w": rng.standard_normal((nb, 256, 8, 32)).astype(np.float32),
            "gating_b": rng.standard_normal((nb, 8, 32)).astype(np.float32),
            "output_w": rng.standard_normal((nb, 8, 32, 256)).astype(np.float32),
            "output_b": rng.standard_normal((nb, 256)).astype(np.float32),
        }
        for tr_name, c in (("msa_transition", 256), ("pair_transition", 128)):
            _ln(f"{tr_name}/input_layer_norm", c)
            s[f"{scope}/{tr_name}/transition1"] = {
                "weights": rng.standard_normal((nb, c, 4 * c)).astype(np.float32),
                "bias": rng.standard_normal((nb, 4 * c)).astype(np.float32),
            }
            s[f"{scope}/{tr_name}/transition2"] = {
                "weights": rng.standard_normal((nb, 4 * c, c)).astype(np.float32),
                "bias": rng.standard_normal((nb, c)).astype(np.float32),
            }
        return s

    pm = _make_scope(multimer=True)
    bm, opm_m = mod.extract_evo_blocks_from_params(pm, num_blocks=2)
    assert opm_m is True
    assert bm[0]["tm_out"]["w_proj"].shape == (256, 128)
    assert np.allclose(
        bm[0]["tm_out"]["w_proj"],
        pm[f"{mod.EVO_SCOPE}/triangle_multiplication_outgoing/projection"]["weights"][0].T,
    )
    assert bm[0]["ta_start"]["wb"].shape == (4, 128)
    assert bm[0]["opm"]["left_w"].shape == (256, 32)

    ps = _make_scope(multimer=False)
    bs, opm_s = mod.extract_evo_blocks_from_params(ps, num_blocks=2)
    assert opm_s is False
    expected_wp = np.concatenate([
        ps[f"{mod.EVO_SCOPE}/triangle_multiplication_outgoing/left_projection"]["weights"][1],
        ps[f"{mod.EVO_SCOPE}/triangle_multiplication_outgoing/right_projection"]["weights"][1],
    ], axis=-1).T
    assert np.allclose(bs[1]["tm_out"]["w_proj"], expected_wp)

    # Confirm trunk_ops.py uses the exact same multimer/monomer transpose + concat conventions.
    t_src = TRUNK_OPS_PY.read_text(encoding="utf-8")
    assert 'get_sub(f"{name}/left_norm_input")' in t_src
    assert 'get_sub(f"{name}/center_norm")' in t_src
    assert 'get_sub(f"{name}/layer_norm_input")' in t_src
    assert 'get_sub(f"{name}/center_layer_norm")' in t_src
    assert 'jnp.concatenate([lp["weights"], rp["weights"]], axis=-1)' in t_src


def test_verify_af2_gradients_fp32_cpu_finite_diff() -> None:
    """All 9 sublayers + full multimer/monomer block VJPs match central finite diffs on CPU (L=16)."""
    mod = _load_verify_module()
    res = mod.run_cpu_selftest(length=16, n_msa=3, pad_tail=3)
    assert len(res["checks"]) == 15
    for chk in res["checks"]:
        assert chk["rel_err"] < 5e-3, f"FD mismatch in {chk['sublayer']}: {chk}"

    # Also test S=2 multimer edge case and all-masked MSA row/col fallback.
    res_s2 = mod.run_cpu_selftest(length=16, n_msa=2, pad_tail=0)
    for chk in res_s2["checks"]:
        assert chk["rel_err"] < 5e-3, f"S=2 FD mismatch in {chk['sublayer']}: {chk}"

    # Zero-masked MSA row exercise in msa_row & msa_col & opm: no NaNs/Infs.
    rng = np.random.default_rng(99)
    m = rng.standard_normal((3, 8, 256)).astype(np.float32) * 0.2
    z = rng.standard_normal((8, 8, 128)).astype(np.float32) * 0.2
    sm = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float32)
    mm = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0], [0, 1, 0, 1, 0, 1, 0, 0]], dtype=np.float32)
    blk = mod.make_synthetic_block(seed=3)
    (mo, zo), (gm, gz) = mod.evoformer_block_fwd_bwd_fp32(
        m, z, blk, sm, mm, opm_first=True,
        dm_out=np.ones_like(m) * 0.1, dz_out=np.ones_like(z) * 0.1,
    )
    for arr in (mo, zo, gm, gz):
        assert np.all(np.isfinite(arr))


def test_trimul_incoming_matches_af2_kjc_kic_equation() -> None:
    """Incoming TriMul oracle MUST compute AF2 'kjc,kic->ijc' with unswapped left/right projections."""
    mod = _load_verify_module()
    rng = np.random.default_rng(2026)
    L = 6
    z = rng.standard_normal((L, L, 128)).astype(np.float32) * 0.3
    sm = np.ones((L,), dtype=np.float32)
    w = mod.make_synthetic_block(seed=17)["tm_in"]
    # Identity LayerNorm/gating makes projection asymmetry unmistakable.
    w["ln_in_scale"] = np.ones((128,), np.float32)
    w["ln_in_offset"] = np.zeros((128,), np.float32)
    w["ln_out_scale"] = np.ones((128,), np.float32)
    w["ln_out_offset"] = np.zeros((128,), np.float32)
    w["w_out"] = np.eye(128, dtype=np.float32)
    w["b_out"] = np.zeros((128,), np.float32)
    w["w_gout"] = np.zeros((128, 128), np.float32)
    w["b_gout"] = np.full((128,), 20.0, np.float32)  # sigmoid -> 1.0
    w["b_proj"] = np.zeros((256,), np.float32)
    w["b_gate"] = np.full((256,), 20.0, np.float32)  # sigmoid -> 1.0

    ln_in, _ = mod._ln_fwd(z, w["ln_in_scale"], w["ln_in_offset"], mod.DEFAULT_EPS)
    pg = ln_in @ w["w_proj"].T
    a, b = pg[..., :128], pg[..., 128:]
    tri_kjc = np.einsum("kjc,kic->ijc", a, b, optimize=True).astype(np.float32)
    tri_kic = np.einsum("kic,kjc->ijc", a, b, optimize=True).astype(np.float32)
    assert np.max(np.abs(tri_kjc - tri_kic)) > 1e-2
    expected_n, _ = mod._ln_fwd(tri_kjc, w["ln_out_scale"], w["ln_out_offset"], mod.DEFAULT_EPS)
    wrong_n, _ = mod._ln_fwd(tri_kic, w["ln_out_scale"], w["ln_out_offset"], mod.DEFAULT_EPS)

    got, _ = mod.trimul_fwd_bwd_fp32(z, w, sm, outgoing=False)
    assert np.allclose(got, z + expected_n, atol=1e-5, rtol=1e-5)
    assert not np.allclose(got, z + wrong_n, atol=1e-3)


def test_haiku_crosscheck_uses_modules_evoformer_and_rng() -> None:
    """Both multimer and monomer Haiku cross-checks use modules.EvoformerIteration with hk.transform RNG."""
    src = VERIFY_SCRIPT.read_text(encoding="utf-8")
    body = src.split("def _maybe_crosscheck_haiku_nb1(", 1)[1].split("def _slice_block_params(", 1)[0]
    assert "mod_m.EvoformerIteration" not in body
    assert "cls = mod_s.EvoformerIteration" in body
    assert "hk.without_apply_rng" not in body
    assert "t_fn = hk.transform(_fn)" in body
    assert "jax.random.PRNGKey(0)" in body
    assert "t_fn.apply(sub_p, rng," in body
