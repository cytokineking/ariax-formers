# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""CPU & JAX verification tests for the pure-Python Cloud TPU Pallas Mosaic backend."""
from __future__ import annotations

import ast
import importlib.util
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TPU_PKG_DIR = REPO_ROOT / "python" / "ariax_formers" / "tpu"
SRC_ROOT = REPO_ROOT / "python"

HAS_JAX = importlib.util.find_spec("jax") is not None


def _run_py(code: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    import os

    run_env = dict(os.environ)
    pp = str(SRC_ROOT)
    run_env["PYTHONPATH"] = f"{pp}:{run_env['PYTHONPATH']}" if run_env.get("PYTHONPATH") else pp
    if env:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=run_env,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Static hygiene & zero-eager-JAX import tests (both venvs)
# ---------------------------------------------------------------------------


def test_no_forbidden_imports_or_campaign_runners() -> None:
    forbidden_files = {"_tpu_batched_design.py", "_tpu_val_batch.py", "campaign.py"}
    present_files = {p.name for p in TPU_PKG_DIR.glob("*.py")}
    assert not (present_files & forbidden_files), f"Campaign runner copied: {present_files & forbidden_files}"

    forbidden_prefixes = ("bindcraft", "torch", "cuda_trunk", "libariax_formers_core")
    violations: list[str] = []
    for path in sorted(TPU_PKG_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == p or alias.name.startswith(f"{p}.") for p in forbidden_prefixes):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == p or mod.startswith(f"{p}.") for p in forbidden_prefixes):
                    violations.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not violations, "Forbidden imports found:\n" + "\n".join(violations)


def test_symbolic_zeros_and_megacore_preserved_in_snapshot() -> None:
    trimul_res = (TPU_PKG_DIR / "_tpu_trimul_resident.py").read_text(encoding="utf-8")
    assert "symbolic_zeros=True" in trimul_res
    assert "_is_sym_zero" in trimul_res
    assert 'dimension_semantics=("parallel",)' in trimul_res

    pallas_tpu = (TPU_PKG_DIR / "_pallas_tpu.py").read_text(encoding="utf-8")
    assert "prefer_per_head_megacore" in pallas_tpu
    assert "symbolic_zeros=True" in pallas_tpu
    assert "fwd_megacore_cores" in pallas_tpu

    mosaic = (TPU_PKG_DIR / "_pallas_trimul_mosaic.py").read_text(encoding="utf-8")
    assert "AFM_TPU_TRIMUL_S2_VMEM_PAD" in mosaic
    assert "symbolic_zeros=True" in mosaic


def test_zero_eager_jax_import_on_package_and_op_lookup() -> None:
    # Verify via meta_path hook that NO file in ariax_formers/tpu/ imports jax or haiku
    # during package import, backend creation, op lookup, or remat policy selection.
    # (Note: ariax_formers/plugins/_af2_common.py:990 calls _register_bool_proof_pytree()
    # when ariax_formers/__init__.py loads plugins on hosts where jax is installed;
    # that file is owned by Track 1 and reported separately.)
    code = (
        "import sys, traceback\n"
        "tpu_triggered = []\n"
        "class _Watcher:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        top = name.split('.')[0]\n"
        "        if top in ('jax', 'haiku', 'torch'):\n"
        "            for fr in traceback.extract_stack():\n"
        "                if '/ariax_formers/tpu/' in fr.filename:\n"
        "                    tpu_triggered.append((name, fr.filename, fr.lineno))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Watcher())\n"
        "import ariax_formers.tpu as tpu\n"
        "from ariax_formers.tpu import _env, _tpu, _tpu_compile, _tpu_remat, _tpu_tuning, _hbm_budget\n"
        "b = tpu.get_tpu_af2_backend()\n"
        "sub = b.get_sublayer_ops()\n"
        "af3 = b.get_af3_ops()\n"
        "assert set(sub) == {'triangle_multiplication','triangle_attention','transition','outer_product_mean','invariant_point_attention','remat'}\n"
        "assert b.supports_af3_ops is True\n"
        "assert set(af3) == {'PairformerStack','PairformerIteration','MsaModule','DiffusionTransformer','dispatch'}\n"
        "assert all(callable(v) for v in af3.values())\n"
        "assert all(callable(v) for v in sub.values())\n"
        "pol = b.select_remat_policy(608, effective_hbm_gib=95.73)\n"
        "assert pol == 'save_tri_s123_msa', pol\n"
        "assert not tpu_triggered, f'ariax_formers.tpu eagerly imported: {tpu_triggered}'\n"
        "if 'ariax_formers.plugins._af2_common' not in sys.modules:\n"
        "    assert 'jax' not in sys.modules\n"
        "assert 'haiku' not in sys.modules, 'haiku was eagerly imported!'\n"
        "assert 'torch' not in sys.modules, 'torch was imported!'\n"
        "print('OK')\n"
    )
    res = _run_py(code)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert res.stdout.strip() == "OK"


def test_disable_env_skips_jax_probe_entirely() -> None:
    code = (
        "import sys, traceback\n"
        "tpu_triggered = []\n"
        "class _Watcher:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in ('jax', 'haiku'):\n"
        "            for fr in traceback.extract_stack():\n"
        "                if '/ariax_formers/tpu/' in fr.filename:\n"
        "                    tpu_triggered.append((name, fr.filename, fr.lineno))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Watcher())\n"
        "from ariax_formers.tpu import get_tpu_af2_backend\n"
        "b = get_tpu_af2_backend()\n"
        "assert b.is_available() is False\n"
        "info = b.describe_hardware()\n"
        "assert info['available'] is False\n"
        "assert info['disabled'] is True\n"
        "assert info['reason'] == 'disabled_by_env'\n"
        "assert 'ariax-formers[tpu]' in (info['install_hint'] or '')\n"
        "assert not tpu_triggered, f'AFM_DISABLE=1 triggered jax/haiku import: {tpu_triggered}'\n"
        "print('OK')\n"
    )
    res = _run_py(code, env={"AFM_DISABLE": "1"})
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert res.stdout.strip() == "OK"


def test_zero_jax_in_sys_modules_when_jax_absent() -> None:
    if HAS_JAX:
        pytest.skip("Only asserts global sys.modules absence when JAX is uninstalled")
    code = (
        "import sys\n"
        "import ariax_formers.tpu as tpu\n"
        "b = tpu.get_tpu_af2_backend()\n"
        "b.get_sublayer_ops()\n"
        "b.get_af3_ops()\n"
        "assert b.select_remat_policy(608, effective_hbm_gib=95.73) == 'save_tri_s123_msa'\n"
        "assert 'jax' not in sys.modules\n"
        "assert 'haiku' not in sys.modules\n"
        "print('OK')\n"
    )
    res = _run_py(code)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert res.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. Backend protocol, describe_hardware(), and env-var precedence (both venvs)
# ---------------------------------------------------------------------------


def test_backend_protocol_and_sku_describe_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.tpu import _env, get_tpu_af2_backend

    backend = get_tpu_af2_backend()
    assert backend.name == "tpu"
    assert backend.backend_name == "tpu"
    assert backend.supports_coarse_trunk is False
    assert backend.supports_fine_ops is True
    assert backend.supported_precisions == ("exact",)
    assert backend.is_available() is False
    assert backend.is_native_enabled() is True
    assert backend.is_aux_enabled() is False
    assert backend.is_sm_enabled() is False
    assert backend.arch_id() == 0
    sup_ok, sup_reason = backend.is_device_supported()
    assert isinstance(sup_ok, bool) and isinstance(sup_reason, str)

    # Audit #1 & #4 & #5: canonical adapter keys accept standard Haiku/AF3 signatures without TypeError.
    sub = backend.get_sublayer_ops()
    assert set(sub) == {
        "triangle_multiplication",
        "triangle_attention",
        "transition",
        "outer_product_mean",
        "invariant_point_attention",
        "remat",
    }
    assert backend.supports_af3_ops is True
    af3 = backend.get_af3_ops()
    assert set(af3) == {
        "PairformerStack",
        "PairformerIteration",
        "MsaModule",
        "DiffusionTransformer",
        "dispatch",
    }
    assert all(callable(v) for v in af3.values())
    monkeypatch.setenv("AFM_TPU_AF3_OPS", "0")
    assert backend.get_af3_ops() == {}
    monkeypatch.delenv("AFM_TPU_AF3_OPS", raising=False)

    class _DummyMod:
        config = object()
        global_config = object()

    dummy_orig = lambda *a, **kw: "orig"
    for op_name in (
        "triangle_multiplication",
        "triangle_attention",
        "transition",
        "outer_product_mean",
        "invariant_point_attention",
    ):
        assert sub[op_name](_DummyMod(), dummy_orig, object(), object()) is None

    # Audit #13: unsupported precision modes rejected explicitly and fail open in adapter/diagnostics.
    for bad_prec in ("fast", "big"):
        monkeypatch.setenv("AFM_PRECISION", bad_prec)
        assert _env.is_tpu_precision_supported()[0] is False
        with pytest.raises(ValueError, match="Unsupported AFM_PRECISION"):
            _env.resolve_tpu_precision()
        assert backend.is_native_enabled() is False
        hw_bad = backend.describe_hardware()
        assert hw_bad["eligible"] is False
        assert hw_bad["precision_supported"] is False
        assert hw_bad["reason"] == f"unsupported_precision:{bad_prec}" or hw_bad["available"] is False
        assert sub["transition"](_DummyMod(), dummy_orig, object(), object()) is None
    monkeypatch.delenv("AFM_PRECISION", raising=False)

    # v5e-1
    v5e = backend.describe_hardware(env={"TPU_ACCELERATOR_TYPE": "v5e-1", "AFM_BACKEND": "cpu"})
    for req_key in (
        "backend",
        "available",
        "eligible",
        "device",
        "details",
        "reason",
        "missing_extras",
        "capabilities",
        "supported_precisions",
    ):
        assert req_key in v5e
    assert v5e["supported_precisions"] == ["exact"]
    assert v5e["eligible"] is False
    assert v5e["sku"] == "v5e"
    assert v5e["core_count"] == 1
    assert v5e["megacore"] is False
    assert v5e["hbm_gib"] == pytest.approx(15.75)
    assert v5e["mxu_column_size"] == 128
    assert v5e["install_hint"] == 'pip install "ariax-formers[tpu]"'
    # Wave T7 provenance, truthful fast_monomer_sm status, and calibrated defaults.
    caps = v5e["capabilities"]
    assert caps["template_pair_stack_c64_mosaic"] is True
    assert caps["trimul_resident_b7_alg"] is True
    assert caps["trimul_resident_b7_alg_e2003_guard"] is True
    assert caps["pair_transition_relu_mask"] is True
    assert caps["joint_extra_msa_remat"] is True
    assert caps["mr_bias_remat_toggle"] is True
    assert caps["ln_proj_bias_pending_delta_norm"] is True
    assert caps["v6e_fused_v2_min_n_128"] is False
    assert caps["v6e_fused_v2_min_n_192"] is True
    assert caps["fast_monomer_sm_fp32"] is False
    assert caps["fast_monomer_sm_fp32_status"] == "upstream_folding_py_not_synced"
    assert v5e["vmem_policy"]["triattn_fused_v2_min_n"] == 256
    assert v5e["vmem_policy"]["trimul_mosaic_c64"] is False
    assert v5e["vmem_policy"]["triattn_fused_v2_c64"] is False
    assert v5e["vmem_policy"]["trimul_resident_b7_alg"] is False
    assert v5e["vmem_policy"]["trimul_resident_b7_alg_e2003_guard"] is True
    assert v5e["vmem_policy"]["pair_transition_relu_mask"] is False
    assert v5e["vmem_policy"]["ln_proj_bias_passthrough"] is True
    assert v5e["hbm_policy"]["remat_joint_extra"] is True
    assert v5e["hbm_policy"]["remat_mr_bias"] is True
    assert v5e["hbm_policy"]["remat_s3_z_long"] is False

    # v5p-8 (Megacore dual-core per chip)
    v5p = backend.describe_hardware(env={"TPU_ACCELERATOR_TYPE": "v5p-8", "AFM_BACKEND": "cpu"})
    assert v5p["sku"] == "v5p"
    assert v5p["core_count"] == 8
    assert v5p["megacore"] is True
    assert v5p["hbm_gib"] == pytest.approx(95.73)
    assert v5p["vmem_policy"]["megacore_enabled"] is True
    assert v5p["vmem_policy"]["triattn_fused_v2_min_n"] == 128

    # v6e-4 (Trillium 256x256 MXU; Wave 6B live v6e gate raises FusedV2 min_n=192)
    v6e = backend.describe_hardware(env={"TPU_ACCELERATOR_TYPE": "v6e-4", "AFM_BACKEND": "cpu"})
    assert v6e["sku"] == "v6e"
    assert v6e["core_count"] == 4
    assert v6e["megacore"] is False
    assert v6e["hbm_gib"] == pytest.approx(31.24)
    assert v6e["mxu_column_size"] == 256
    assert v6e["hbm_policy"]["unchunked_max_len_grad"] == 512
    assert v6e["hbm_policy"]["unchunked_max_len_flash_grad"] == 1024
    assert v6e["vmem_policy"]["triattn_fused_v2_min_n"] == 192

    # Env overrides flow through AFM_TPU_* > TC2_TPU_* > BC2_TPU_* cleanly.
    v6e_ovr = backend.describe_hardware(
        env={
            "TPU_ACCELERATOR_TYPE": "v6e-1",
            "AFM_BACKEND": "cpu",
            "AFM_TPU_TRIMUL_RESIDENT_B7_ALG": "1",
            "BC2_TPU_PAIR_TRANS_RELU_MASK": "1",
            "AFM_TPU_TRIATTN_FUSED_V2_MIN_N": "256",
            "BC2_TPU_TRIATTN_FUSED_V2_MIN_N": "128",
            "AFM_TPU_REMAT_JOINT_EXTRA": "0",
            "AFM_TPU_REMAT_MR_BIAS": "0",
            "AFM_TPU_REMAT_S3_Z_LONG": "1",
        }
    )
    assert v6e_ovr["vmem_policy"]["trimul_resident_b7_alg"] is True
    assert v6e_ovr["vmem_policy"]["pair_transition_relu_mask"] is True
    assert v6e_ovr["vmem_policy"]["triattn_fused_v2_min_n"] == 256
    assert v6e_ovr["hbm_policy"]["remat_joint_extra"] is False
    assert v6e_ovr["hbm_policy"]["remat_mr_bias"] is False
    assert v6e_ovr["hbm_policy"]["remat_s3_z_long"] is True


def test_tpu_qual_hash_includes_pair_transition_kernel(tmp_path: pathlib.Path) -> None:
    # Audit #10: editing _pallas_transition_tpu.py MUST invalidate the qualification hash.
    from ariax_formers.tpu import _tpu

    assert "_pallas_transition_tpu.py" in _tpu._TPU_QUAL_KERNEL_FILES
    paths: list[str] = []
    for name in _tpu._TPU_QUAL_KERNEL_FILES:
        dst = tmp_path / name
        dst.write_bytes((TPU_PKG_DIR / name).read_bytes())
        paths.append(str(dst))
    h_before = _tpu.tpu_kernel_version_hash(tuple(paths))
    pt_copy = tmp_path / "_pallas_transition_tpu.py"
    pt_copy.write_text(pt_copy.read_text(encoding="utf-8") + "\n# mutated kernel\n", encoding="utf-8")
    h_after = _tpu.tpu_kernel_version_hash(tuple(paths))
    assert h_before != h_after


def test_env_precedence_afm_over_tc2_over_bc2(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.tpu import _env, _tpu_compile, _tpu_remat

    # AFM > TC2 > BC2
    assert _env.get_tpu_env(
        "AFM_TPU_TRIMUL_S2_VMEM_PAD",
        "0",
        env={
            "AFM_TPU_TRIMUL_S2_VMEM_PAD": "1",
            "TC2_TPU_TRIMUL_S2_VMEM_PAD": "0",
            "BC2_TPU_TRIMUL_S2_VMEM_PAD": "0",
        },
    ) == "1"
    assert _env.get_tpu_env(
        "AFM_TPU_TRIMUL_S2_VMEM_PAD",
        "0",
        env={
            "TC2_TPU_TRIMUL_S2_VMEM_PAD": "tc2val",
            "BC2_TPU_TRIMUL_S2_VMEM_PAD": "bc2val",
        },
    ) == "tc2val"
    assert _env.get_tpu_env(
        "AFM_TPU_TRIMUL_S2_VMEM_PAD",
        "0",
        env={"BC2_TPU_TRIMUL_S2_VMEM_PAD": "bc2val"},
    ) == "bc2val"

    # Remat policy env aliasing
    monkeypatch.delenv("AFM_TPU_REMAT_POLICY", raising=False)
    monkeypatch.delenv("TC2_TPU_REMAT_POLICY", raising=False)
    monkeypatch.setenv("BC2_TPU_REMAT_POLICY", "save_tri_msa")
    assert _tpu_remat.resolve_tpu_remat_policy(None, seq_len=512, effective_hbm_gib=31.24) == "save_tri_msa"

    monkeypatch.setenv("TC2_TPU_REMAT_POLICY", "save_tri_s3_msa")
    assert _tpu_remat.resolve_tpu_remat_policy(None, seq_len=512, effective_hbm_gib=31.24) == "save_tri_s3_msa"

    monkeypatch.setenv("AFM_TPU_REMAT_POLICY", "save_tri_s123_msa")
    assert _tpu_remat.resolve_tpu_remat_policy(None, seq_len=512, effective_hbm_gib=31.24) == "save_tri_s123_msa"

    # Compile hygiene env aliasing
    assert _tpu_compile.stop_grad_params_enabled(env={"BC2_TPU_STOP_GRAD_PARAMS": "0"}) is False
    assert _tpu_compile.stop_grad_params_enabled(
        env={"AFM_TPU_STOP_GRAD_PARAMS": "1", "BC2_TPU_STOP_GRAD_PARAMS": "0"}
    ) is True
    assert _tpu_compile.default_tpu_cache_dir(env={"HOME": "/tmp/fake_home"}) == (
        "/tmp/fake_home/.cache/ariax_formers/jax_tpu_cache"
    )


def test_hbm_budget_and_remat_sku_tiers() -> None:
    from ariax_formers.tpu import _hbm_budget, _tpu_remat, _tpu_tuning

    # v5e (15.75 GiB)
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 192, effective_hbm_gib=15.75, w3_tiers_enabled=True) == "save_tri_trimul_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 384, effective_hbm_gib=15.75, w3_tiers_enabled=True) == "save_tri_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 608, effective_hbm_gib=15.75, w3_tiers_enabled=True) == "save_tri_stride3_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 608, stack_kind="extra_msa", effective_hbm_gib=15.75, w3_tiers_enabled=True) == "block"

    # v6e (31.24 GiB)
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 192, effective_hbm_gib=31.24, w3_tiers_enabled=True) == "save_tri_trimul_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 512, effective_hbm_gib=31.24, w3_tiers_enabled=True) == "save_tri_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 608, effective_hbm_gib=31.24, w3_tiers_enabled=True) == "save_tri_s3_stride2_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 768, effective_hbm_gib=31.24, w3_tiers_enabled=True) == "save_tri_stride2_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 768, stack_kind="template", effective_hbm_gib=31.24, w3_tiers_enabled=True) == "block"

    # v5p (95.73 GiB)
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 256, effective_hbm_gib=95.73, w3_tiers_enabled=True) == "save_tri_trimul_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 608, effective_hbm_gib=95.73, w3_tiers_enabled=True) == "save_tri_s123_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 768, effective_hbm_gib=95.73, w3_tiers_enabled=True) == "save_tri_s3_z_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 1024, effective_hbm_gib=95.73, w3_tiers_enabled=True) == "save_tri_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 608, stack_kind="extra_msa", effective_hbm_gib=95.73, w3_tiers_enabled=True) == "save_tri_s123_msa"

    # Fallback ladder monotonically decreases residual HBM and ends in 'block'
    ladder = _tpu_remat.tpu_remat_fallback_ladder(
        "auto", seq_len=608, effective_hbm_gib=95.73, w3_tiers_enabled=True
    )
    assert ladder[0] == "save_tri_s123_msa"
    assert ladder[-1] == "block"
    ests = [
        _tpu_remat.estimate_tpu_remat_residual_gib(p, 608, s2_pad_n=640, reuse_ln_stats=False)
        for p in ladder
    ]
    assert all(a >= b for a, b in zip(ests, ests[1:])), f"Non-monotonic ladder estimates: {ests}"

    # 608 -> 640 pad increases S123 estimate strictly
    est_608 = _tpu_remat.estimate_tpu_remat_residual_gib(
        "save_tri_s123_msa", 608, s2_pad_n=608, reuse_ln_stats=False
    )
    est_640 = _tpu_remat.estimate_tpu_remat_residual_gib(
        "save_tri_s123_msa", 608, s2_pad_n=640, reuse_ln_stats=False
    )
    assert est_640 > est_608

    # Batched resident TriMul save-mode stepping
    assert _hbm_budget.select_batched_resident_trimul_save_mode(
        "abz", padded_len=192, batch_size=2, usable_hbm_gib=95.73
    ) == "abz"
    assert _hbm_budget.select_batched_resident_trimul_save_mode(
        "abz", padded_len=192, batch_size=2, usable_hbm_gib=15.75
    ) in ("mid", "none")

    # Attention routing for v6e val vs v5e
    assert _tpu_tuning.recommended_tpu_attention_route(
        chip_kind="v6e", role="val", seq_len=192, ln_mode="stock"
    ) == "stock"
    assert _tpu_tuning.recommended_tpu_attention_route(
        chip_kind="v6e", role="val", seq_len=192, ln_mode="pallas"
    ) is None
    assert _tpu_tuning.recommended_tpu_attention_route(
        chip_kind="v6e", role="val", seq_len=256, ln_mode="pallas"
    ) == "stock"
    assert _tpu_tuning.recommended_tpu_attention_route(
        chip_kind="v5e", role="val", seq_len=192, ln_mode="stock"
    ) is None


# ---------------------------------------------------------------------------
# 3. JAX CPU planning & jax.make_jaxpr lowering tests (JAX venv only)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this environment")
def test_jax_sku_planners_and_s2_pad_608_to_640() -> None:
    from ariax_formers.tpu import get_tpu_af2_backend

    backend = get_tpu_af2_backend()
    ops = backend.get_kernel_ops()

    # S2 VMEM pad: 608 -> 640
    assert ops["trimul"].s2_pad_n(608, enabled=True) == 640
    assert ops["trimul"].s2_pad_n(608, enabled=False) == 608
    assert ops["trimul"].s2_pad_n(640, enabled=True) == 640

    # TriAttn planner across v5e / v5p / v6e
    v5e_plan = ops["triattn"].select_plan(192, 4, 32, 192, chip="v5e", mxu_size=128)
    v6e_plan = ops["triattn"].select_plan(192, 4, 32, 192, chip="v6e", mxu_size=256)
    v5p_plan = ops["triattn"].select_plan(608, 4, 32, 608, chip="v5p", mxu_size=128)
    assert v5e_plan.chip == "v5e" and v5e_plan.mxu_size == 128 and v5e_plan.mode
    assert v6e_plan.chip == "v6e" and v6e_plan.mxu_size == 256 and v6e_plan.mode
    assert v5p_plan.chip == "v5p" and v5p_plan.mode

    # Resident TriMul and TriAttn plans for N=192
    from ariax_formers.tpu import _tpu_triattn_resident, _tpu_trimul_resident

    r_tm = _tpu_trimul_resident.select_trimul_resident_plan(192, save_mode="mid")
    assert r_tm is not None and r_tm.save_mode == "mid" and r_tm.n == 192
    r_ta = _tpu_triattn_resident.select_triattn_resident_plan(192, save_p=False, need_lse=True)
    assert r_ta is not None and r_ta.n == 192 and r_ta.need_lse is True

    # Pair boundary tiling
    pb_tiles = ops["pair_boundary"].select_tiles(192, 128, num_cores=1)
    assert pb_tiles is not None and pb_tiles.n == 192 and pb_tiles.c == 128

    # Policy resolution with legacy TC2/BC2 fallback
    pol = backend.resolve_policy(env={"BC2_TPU_TRIMUL_RESIDENT_SAVE_MODE": "ab", "TC2_TPU_TRIATTN_FUSED_V2": "0"})
    assert pol.tpu_trimul_resident_save_mode == "ab"
    assert pol.tpu_triattn_fused_v2 is False
    pol_afm = backend.resolve_policy(
        env={
            "AFM_TPU_TRIMUL_RESIDENT_SAVE_MODE": "mid",
            "BC2_TPU_TRIMUL_RESIDENT_SAVE_MODE": "ab",
            "AFM_TPU_TRIATTN_FUSED_V2": "1",
            "TC2_TPU_TRIATTN_FUSED_V2": "0",
        }
    )
    assert pol_afm.tpu_trimul_resident_save_mode == "mid"
    assert pol_afm.tpu_triattn_fused_v2 is True


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this environment")
def test_jax_make_jaxpr_sublayer_and_af3_ops_on_cpu() -> None:
    import jax
    import jax.numpy as jnp
    from jax.ad_checkpoint import checkpoint_name

    from ariax_formers.tpu import get_tpu_af2_backend

    backend = get_tpu_af2_backend()
    sub_ops = backend.get_kernel_ops()
    af3_ops = backend.get_kernel_ops()

    # Shared low-level kernel op handles across AF2 & AF3
    assert {"trimul", "triattn", "transition", "opm", "pair_boundary"}.issubset(af3_ops)

    # 1. TriAttn fused reference jaxpr
    n, c, h, d = 16, 32, 2, 16
    x_ln = jnp.zeros((n, n, c), jnp.bfloat16)
    bias = jnp.zeros((h, n, n), jnp.bfloat16)
    mask = jnp.ones((n, n), jnp.bool_)
    wq = jnp.zeros((c, h, d), jnp.bfloat16)
    wo = jnp.zeros((h, d, c), jnp.bfloat16)
    bo = jnp.zeros((c,), jnp.bfloat16)
    jaxpr_ta = jax.make_jaxpr(af3_ops["triattn"].reference)(x_ln, bias, mask, wq, wq, wq, wq, wo, bo)
    assert jaxpr_ta.jaxpr.outvars

    # 2. PairTransition reference jaxpr
    ln_s = jnp.ones((c,), jnp.float32)
    ln_o = jnp.zeros((c,), jnp.float32)
    w1 = jnp.zeros((c, c * 4), jnp.bfloat16)
    b1 = jnp.zeros((c * 4,), jnp.bfloat16)
    w2 = jnp.zeros((c * 4, c), jnp.bfloat16)
    b2 = jnp.zeros((c,), jnp.bfloat16)
    jaxpr_tr = jax.make_jaxpr(af3_ops["transition"].reference)(x_ln, ln_s, ln_o, w1, b1, w2, b2)
    assert jaxpr_tr.jaxpr.outvars

    # 3. OPM epilogue reference jaxpr
    left = jnp.zeros((2, n, 32), jnp.bfloat16)
    right = jnp.zeros((2, n, 32), jnp.bfloat16)
    w_out = jnp.zeros((32 * 32, c), jnp.bfloat16)
    b_out = jnp.zeros((c,), jnp.bfloat16)
    inv_norm = jnp.ones((n, n), jnp.float32)
    jaxpr_opm = jax.make_jaxpr(af3_ops["opm"].reference)(left, right, w_out, b_out, inv_norm)
    assert jaxpr_opm.jaxpr.outvars

    # 4. IPA centered jaxpr (bind non-array mode kwarg statically)
    qx = jnp.zeros((n, h, 4), jnp.float32)
    pw = jnp.ones((h,), jnp.float32)
    jaxpr_ipa = jax.make_jaxpr(
        lambda *args: sub_ops["ipa"](*args, mode="centered")
    )(qx, qx, qx, qx, qx, qx, pw)
    assert jaxpr_ipa.jaxpr.outvars

    # 5. PairBoundary eligibility + tiles jaxpr check (pure JAX CPU trace)
    pair_x = jnp.zeros((16, 16, 128), jnp.bfloat16)
    delta_x = jnp.zeros((16, 16, 128), jnp.bfloat16)
    assert isinstance(af3_ops["pair_boundary"].can_use(pair_x, delta_x), bool)

    # 5. Remat checkpoint_name policy tracing with S123 predicate
    from ariax_formers.tpu import _tpu_remat

    def _body(x):
        y = checkpoint_name(x * 2.0, "tpu_triattn_out")
        z = checkpoint_name(y + 1.0, "tpu_trimul_z")
        return z

    rematted = jax.checkpoint(_body, policy=_tpu_remat.tpu_policy_save_tri_s123_msa)
    jaxpr_remat = jax.make_jaxpr(jax.grad(lambda x: jnp.sum(rematted(x))))(jnp.ones((4,), jnp.float32))
    assert jaxpr_remat.jaxpr.outvars

    # Verify save_tri_s123_msa keeps tpu_triattn_out & tpu_trimul_z while block_save_msa does not
    class _DummyPrim:
        def __init__(self, name: str) -> None:
            self.name = name

    assert _tpu_remat.tpu_policy_save_tri_s123_msa(_DummyPrim("name"), name="tpu_triattn_out") is True
    assert _tpu_remat.tpu_policy_save_tri_s123_msa(_DummyPrim("name"), name="tpu_trimul_z") is True
    assert _tpu_remat.tpu_policy_block_save_msa(_DummyPrim("name"), name="tpu_triattn_out") is False
    assert _tpu_remat.tpu_policy_block_save_msa(_DummyPrim("name"), name="tpu_msa_pair_bias") is True


# ---------------------------------------------------------------------------
# 4. Wave T7 (ae5146e / T7-CAL2) provenance, defaults, guards & CPU tracing
# ---------------------------------------------------------------------------


def test_wave_t7_remat_joint_extra_and_mr_bias_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.tpu import _tpu_remat

    for key in (
        "AFM_TPU_REMAT_JOINT_EXTRA",
        "TC2_TPU_REMAT_JOINT_EXTRA",
        "BC2_TPU_REMAT_JOINT_EXTRA",
        "AFM_TPU_REMAT_MR_BIAS",
        "TC2_TPU_REMAT_MR_BIAS",
        "BC2_TPU_REMAT_MR_BIAS",
        "AFM_TPU_REMAT_S3_Z_LONG",
        "TC2_TPU_REMAT_S3_Z_LONG",
        "BC2_TPU_REMAT_S3_Z_LONG",
    ):
        monkeypatch.delenv(key, raising=False)

    assert _tpu_remat.TPU_REMAT_JOINT_EXTRA_ENV == "AFM_TPU_REMAT_JOINT_EXTRA"
    assert _tpu_remat.TPU_REMAT_MR_BIAS_ENV == "AFM_TPU_REMAT_MR_BIAS"
    assert _tpu_remat.TPU_REMAT_S3_Z_LONG_ENV == "AFM_TPU_REMAT_S3_Z_LONG"
    assert _tpu_remat.tpu_remat_joint_extra_enabled() is True
    assert _tpu_remat.tpu_remat_mr_bias_enabled() is True
    assert _tpu_remat.tpu_remat_s3_z_long_enabled() is False

    # Env precedence: AFM > TC2 > BC2.
    monkeypatch.setenv("BC2_TPU_REMAT_JOINT_EXTRA", "0")
    assert _tpu_remat.tpu_remat_joint_extra_enabled() is False
    monkeypatch.setenv("TC2_TPU_REMAT_JOINT_EXTRA", "1")
    assert _tpu_remat.tpu_remat_joint_extra_enabled() is True
    monkeypatch.setenv("AFM_TPU_REMAT_JOINT_EXTRA", "0")
    assert _tpu_remat.tpu_remat_joint_extra_enabled() is False
    monkeypatch.delenv("AFM_TPU_REMAT_JOINT_EXTRA", raising=False)
    monkeypatch.delenv("TC2_TPU_REMAT_JOINT_EXTRA", raising=False)
    monkeypatch.delenv("BC2_TPU_REMAT_JOINT_EXTRA", raising=False)

    # Joint graded extra_msa remat on v6e (N=768) and v5e (N=448) while keeping template at 'block'.
    assert (
        _tpu_remat.auto_select_tpu_remat_policy(
            None, 768, stack_kind="extra_msa", effective_hbm_gib=31.24, w3_tiers_enabled=True
        )
        == "save_tri_msa"
    )
    assert (
        _tpu_remat.auto_select_tpu_remat_policy(
            None, 768, stack_kind="template", effective_hbm_gib=31.24, w3_tiers_enabled=True
        )
        == "block"
    )
    monkeypatch.setenv("AFM_TPU_REMAT_JOINT_EXTRA", "0")
    assert (
        _tpu_remat.auto_select_tpu_remat_policy(
            None, 768, stack_kind="extra_msa", effective_hbm_gib=31.24, w3_tiers_enabled=True
        )
        == "block"
    )
    monkeypatch.delenv("AFM_TPU_REMAT_JOINT_EXTRA", raising=False)

    # MR bias toggle drops tpu_msa_pair_bias from checkpoint predicate and residual HBM estimate.
    class _DummyPrim:
        def __init__(self, name: str) -> None:
            self.name = name

    est_on = _tpu_remat.estimate_tpu_remat_residual_gib("save_tri_s123_msa", 640, mr_bias=True)
    est_off = _tpu_remat.estimate_tpu_remat_residual_gib("save_tri_s123_msa", 640, mr_bias=False)
    assert est_off < est_on
    monkeypatch.setenv("AFM_TPU_REMAT_MR_BIAS", "0")
    assert _tpu_remat.tpu_policy_block_save_msa(_DummyPrim("name"), name="tpu_msa_pair_bias") is False
    assert _tpu_remat.tpu_policy_block_save_msa(_DummyPrim("name"), name="tpu_msa_out") is True
    monkeypatch.delenv("AFM_TPU_REMAT_MR_BIAS", raising=False)

    # Opt-in s3_z_long promotes N=608 on v6e/v5p to save_tri_s3_z_msa.
    monkeypatch.setenv("AFM_TPU_REMAT_S3_Z_LONG", "1")
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 608, effective_hbm_gib=31.24, w3_tiers_enabled=True) == "save_tri_s3_z_msa"
    assert _tpu_remat.auto_select_tpu_remat_policy(None, 608, effective_hbm_gib=95.73, w3_tiers_enabled=True) == "save_tri_s3_z_msa"


def test_wave_t7_b7_alg_e2003_guard_and_env_overlay_contracts() -> None:
    trimul_res = (TPU_PKG_DIR / "_tpu_trimul_resident.py").read_text(encoding="utf-8")
    assert 'RESIDENT_B7_ALG_ENV: str = "AFM_TPU_TRIMUL_RESIDENT_B7_ALG"' in trimul_res
    assert '_tpu_env.get_tpu_env(RESIDENT_B7_ALG_ENV, "0")' in trimul_res
    # T7-CAL Mosaic E2003 guard on non-128-aligned minor-dim slicing.
    assert 'eq_in != "ikc,jkc->ijc" or bi % 128 == 0 or interpret' in trimul_res
    assert 'eq_out != "ikc,jkc->ijc" or bi % 128 == 0 or interpret' in trimul_res

    trans = (TPU_PKG_DIR / "_pallas_transition_tpu.py").read_text(encoding="utf-8")
    assert 'PAIR_TRANS_RELU_MASK_ENV: str = "AFM_TPU_PAIR_TRANS_RELU_MASK"' in trans
    assert '_tpu_env.get_tpu_env(PAIR_TRANS_RELU_MASK_ENV, "auto")' in trans
    assert "tpu_pair_trans_relu_mask" in trans

    pallas_tpu = (TPU_PKG_DIR / "_pallas_tpu.py").read_text(encoding="utf-8")
    assert 'TRIATTN_FUSED_V2_C64_ENV = "AFM_TPU_TRIATTN_FUSED_V2_C64"' in pallas_tpu
    assert '_tpu_env.get_tpu_env(TRIATTN_FUSED_V2_C64_ENV, "")' in pallas_tpu


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this environment")
def test_wave_t7_jax_ops_c64_b7alg_ptmask_and_ln_proj_bias_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jax
    import jax.numpy as jnp

    from ariax_formers.tpu import (
        _accel_tpu,
        _pallas_tpu_ops,
        _pallas_transition_tpu,
        _pallas_trimul_mosaic,
        _tpu_trimul_resident,
        backend as _tpu_backend_mod,
        get_tpu_af2_backend,
    )

    for key in (
        "AFM_TPU_TRIATTN_FUSED_V2_MIN_N",
        "TC2_TPU_TRIATTN_FUSED_V2_MIN_N",
        "BC2_TPU_TRIATTN_FUSED_V2_MIN_N",
        "AFM_TPU_TRIMUL_RESIDENT_B7_ALG",
        "TC2_TPU_TRIMUL_RESIDENT_B7_ALG",
        "BC2_TPU_TRIMUL_RESIDENT_B7_ALG",
        "AFM_TPU_PAIR_TRANS_RELU_MASK",
        "TC2_TPU_PAIR_TRANS_RELU_MASK",
        "BC2_TPU_PAIR_TRANS_RELU_MASK",
        "AFM_TPU_TRIATTN_FUSED_V2_C64",
        "TC2_TPU_TRIATTN_FUSED_V2_C64",
        "BC2_TPU_TRIATTN_FUSED_V2_C64",
        "AFM_TPU_TRIMUL_MOSAIC_C64",
        "TC2_TPU_TRIMUL_MOSAIC_C64",
        "BC2_TPU_TRIMUL_MOSAIC_C64",
    ):
        monkeypatch.delenv(key, raising=False)

    backend = get_tpu_af2_backend()
    ops = backend.get_kernel_ops()

    # 1. Wave 6B: v6e FusedV2 min_n=192, v5p min_n=128, v5e min_n=256, plus TpuRuntimePolicy compiler key.
    assert _accel_tpu._triattn_fused_v2_min_n(env={}, chip_version="v6e") == 192
    assert _accel_tpu._triattn_fused_v2_min_n(env={}, chip_version="v5p") == 128
    assert _accel_tpu._triattn_fused_v2_min_n(env={}, chip_version="v5e") == 256
    assert _accel_tpu._triattn_fused_v2_min_n(env={"AFM_TPU_TRIATTN_FUSED_V2_MIN_N": "256"}, chip_version="v6e") == 256
    pol_serial = backend.resolve_policy(env={})
    assert pol_serial.trimul_mosaic_c64 is False
    assert pol_serial.tpu_triattn_fused_v2_c64 is False
    assert pol_serial.ln_proj_bias_passthrough is True
    assert len(pol_serial.compiler_key_tuple()) == len(pol_serial._fields) - 1
    pol_batched = pol_serial._replace(design_batch_size=2)
    assert len(pol_batched.compiler_key_tuple()) == len(pol_batched._fields)

    # 2. T7-4 + T7-CAL: B7_alg opt-in toggle & TriMulResidentPlan wiring.
    assert ops["trimul"].resolve_b7_alg() is False
    monkeypatch.setenv("BC2_TPU_TRIMUL_RESIDENT_B7_ALG", "1")
    assert ops["trimul"].resolve_b7_alg() is True
    monkeypatch.setenv("AFM_TPU_TRIMUL_RESIDENT_B7_ALG", "0")
    assert ops["trimul"].resolve_b7_alg() is False
    plan_off = ops["trimul"].select_resident_plan(192, save_mode="mid", b7_alg=False)
    plan_on = ops["trimul"].select_resident_plan(192, save_mode="mid", b7_alg=True)
    assert plan_off.b7_alg is False
    assert plan_on.b7_alg is True
    assert plan_on.est_bwd_vmem_bytes >= plan_off.est_bwd_vmem_bytes
    # Trace B7_alg algebraic Stage-1 bwd helper on CPU via jax.make_jaxpr.
    b7_x = jnp.zeros((8, 16, 128), jnp.bfloat16)
    b7_m = jnp.ones((8, 16), jnp.bool_)
    b7_ab = jnp.zeros((64, 8, 16), jnp.bfloat16)
    b7_w = jnp.zeros((128, 128), jnp.bfloat16)
    b7_v = jnp.zeros((8, 128), jnp.float32)
    jaxpr_b7 = jax.make_jaxpr(
        lambda x, m, a, b, da, db, wa, wb, vec: _tpu_trimul_resident._stage1_bwd_act_mc_half_b7alg_tile(
            x, m, a, b, da, db, wa, wb, vec,
            act_dtype=jnp.bfloat16, eps32=1e-5, fast_var=False, has_mask=True,
            dot_prec=jax.lax.Precision.DEFAULT, c=128, bi=8, n=16,
        )
    )(b7_x, b7_m, b7_ab, b7_ab, b7_ab, b7_ab, b7_w, b7_w, b7_v)
    assert jaxpr_b7.jaxpr.outvars

    # 3. T7-4 + T7-CAL: 1-bit PairTransition ReLU predicate tape opt-in & exact packing.
    assert ops["transition"].resolve_relu_mask("auto", is_v5p=True) is False
    assert ops["transition"].resolve_relu_mask("auto", is_v5p=False) is False
    monkeypatch.setenv("AFM_TPU_PAIR_TRANS_RELU_MASK", "1")
    assert ops["transition"].resolve_relu_mask("auto", is_v5p=False) is True
    monkeypatch.delenv("AFM_TPU_PAIR_TRANS_RELU_MASK", raising=False)
    h_pre = jnp.array([[-1.0, 0.0, -0.0, 2.5] * 8], dtype=jnp.float32)
    dh_pre = jnp.arange(32, dtype=jnp.float32)[None, :] + 1.0
    packed = ops["transition"].pack_relu_mask(h_pre > 0.0, 1, 1)
    assert packed.dtype == jnp.uint32 and packed.shape == (1, 1)
    masked = ops["transition"].apply_relu_mask(dh_pre, packed, 1, 1)
    assert jnp.array_equal(masked, jnp.where(h_pre > 0.0, dh_pre, 0.0))
    jaxpr_pm = jax.make_jaxpr(lambda hp, dh: ops["transition"].apply_relu_mask(dh, ops["transition"].pack_relu_mask(hp > 0.0, 1, 1), 1, 1))(h_pre, dh_pre)
    assert jaxpr_pm.jaxpr.outvars
    # Verify _pair_trans_fwd_mask_p DCE rule accepts unused outputs.
    assert _pallas_transition_tpu.PAIR_TRANS_RELU_MASK_CKPT_NAME == "tpu_pair_trans_relu_mask"

    # 4. T7-5 + W1-3A: C=64 TemplatePairStack & C=256 ESMFold2-scale Mosaic (TriMul 3-stage + TriAttn FusedV2 C64).
    assert ops["trimul"].allowed_channels == frozenset({64, 128, 256})
    x_c64 = jnp.zeros((16, 16, 64), jnp.bfloat16)
    assert _pallas_trimul_mosaic.can_use_pallas_trimul_mosaic(x_c64, variant="3stage", interpret=True) is True
    assert _pallas_trimul_mosaic.can_use_pallas_trimul_mosaic(x_c64, variant="monolithic", interpret=True) is False
    x_c256 = jnp.zeros((16, 16, 256), jnp.bfloat16)
    assert _pallas_trimul_mosaic.can_use_pallas_trimul_mosaic(x_c256, variant="3stage", interpret=True) is True
    assert _pallas_trimul_mosaic.can_use_pallas_trimul_mosaic(x_c256, variant="monolithic", interpret=True) is False
    assert callable(ops["trimul"].get_stats)
    assert callable(ops["trimul"].reset_stats)
    assert callable(_tpu_backend_mod.get_trimul_mosaic_stats)
    assert callable(_tpu_backend_mod.reset_trimul_mosaic_stats)
    c64_plan_ok = ops["triattn"].select_fused_v2_c64_plan(128, 64, 4, 16, chip="v6e")
    assert c64_plan_ok["eligible"] is True
    assert ops["triattn"].select_fused_v2_c64_plan(128, 64, 4, 32, chip="v6e")["eligible"] is False
    assert ops["triattn"].c64_enabled() is False
    monkeypatch.setenv("AFM_TPU_TRIATTN_FUSED_V2_C64", "1")
    assert ops["triattn"].c64_enabled() is True
    monkeypatch.delenv("AFM_TPU_TRIATTN_FUSED_V2_C64", raising=False)
    n, c, h, d = 16, 64, 4, 16
    bias_c64 = jnp.zeros((h, n, n), jnp.bfloat16)
    mask_c64 = jnp.ones((n, n), jnp.bool_)
    wq_c64 = jnp.zeros((c, h, d), jnp.bfloat16)
    wo_c64 = jnp.zeros((h, d, c), jnp.bfloat16)
    bo_c64 = jnp.zeros((c,), jnp.bfloat16)
    jaxpr_ta_c64 = jax.make_jaxpr(ops["triattn"].fused_v2_c64)(
        x_c64, bias_c64, mask_c64, wq_c64, wq_c64, wq_c64, wq_c64, wo_c64, bo_c64
    )
    assert jaxpr_ta_c64.jaxpr.outvars
    assert jaxpr_ta_c64.out_avals[0].shape == (n, n, c)

    # 5. T7-5: ln_proj_bias transpose_in=False with pending_delta + return_norm=True.
    ln_s = jnp.ones((c,), jnp.float32)
    ln_o = jnp.zeros((c,), jnp.float32)
    w_b = jnp.zeros((c, h), jnp.bfloat16)
    pd = jnp.zeros((n, n, c), jnp.bfloat16)
    jaxpr_lnb = jax.make_jaxpr(
        lambda x, s, o, w, dlt: _pallas_tpu_ops.reference_ln_proj_bias(
            x, s, o, w, pending_delta=dlt, transpose_in=False, return_norm=True
        )
    )(x_c64, ln_s, ln_o, w_b, pd)
    assert len(jaxpr_lnb.out_avals) == 3
    assert jaxpr_lnb.out_avals[0].shape == (n, n, c)
    assert jaxpr_lnb.out_avals[1].shape == (n, n, c)
    assert jaxpr_lnb.out_avals[2].shape == (h, n, n)
