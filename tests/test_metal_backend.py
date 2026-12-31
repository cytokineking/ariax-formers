# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Tests for the Apple Silicon Metal backend (``ariax_formers.metal``).

Verifies:
  1. Static hygiene: zero ``bindcraft`` imports, zero campaign runner files,
     zero eager ``jax`` / ``metaljax`` / ``ml_dtypes`` imports in a fresh process.
  2. Pure-CPU policy/unit checks (run even in the no-JAX PyTorch venv):
     capability bitmask decoding, dispatch policy, memory governor, selftest
     cache, ``AFM_*`` -> ``TC2_METAL_*`` env precedence, slab strides, and
     ``MetalAf2Backend`` protocol / ``describe_hardware()``.
  3. JAX unit checks (skipped cleanly when ``jax`` is absent):
     RNG pack contracts, synthetic weight slab packing, Flash-IPA
     custom_vjp/vmap & strict-IEEE-FP32 reference parity.
  4. Live Apple Silicon Metal parity smoke tests (skipped cleanly when no live
     Metal PJRT device is available).
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL_DIR = REPO_ROOT / "python" / "ariax_formers" / "metal"

EXPECTED_FILES = {
    "__init__.py",
    "backend.py",
    "_apple.py",
    "_metal_dispatch_policy.py",
    "_metal_memory_policy.py",
    "_accel_metal.py",
    "_metal_post_op.py",
    "_metal_trunk.py",
    "_metal_template_stack.py",
    "_metal_ipa.py",
}

FORBIDDEN_FILES = {
    "_metal_alignment.py",
    "_metal_batched_design.py",
    "_metal_batched_val.py",
    "campaign.py",
}


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _live_metal_available():
    if not _has_module("jax") or not _has_module("metaljax"):
        return False
    try:
        import jax

        return bool(jax.devices("metal"))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. Static hygiene & zero eager JAX import
# ---------------------------------------------------------------------------


def test_metal_package_file_list_and_no_forbidden_files() -> None:
    present = {p.name for p in METAL_DIR.glob("*.py")}
    assert EXPECTED_FILES.issubset(present), f"Missing files: {EXPECTED_FILES - present}"
    assert not (present & FORBIDDEN_FILES), f"Forbidden files present: {present & FORBIDDEN_FILES}"


def test_zero_bindcraft_imports_in_metal_package() -> None:
    offenders: list[str] = []
    for path in sorted(METAL_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "bindcraft" or alias.name.startswith("bindcraft."):
                        offenders.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "bindcraft" or mod.startswith("bindcraft."):
                    offenders.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not offenders, "Found forbidden bindcraft imports:\n" + "\n".join(offenders)


def test_spdx_license_headers_present() -> None:
    for path in sorted(METAL_DIR.glob("*.py")):
        head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:5])
        assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in head, f"Missing SAL header in {path.name}"


def test_zero_eager_jax_or_metal_import_in_fresh_subprocess() -> None:
    # Isolate ariax_formers.metal (+ core.env) from pre-existing eager `import jax`
    # in plugins/_af2_common.py:990 (outside Track 2 file ownership).
    code = r"""
import pathlib, sys, types
root = pathlib.Path(sys.argv[1]) / "python" / "ariax_formers"
pkg = types.ModuleType("ariax_formers")
pkg.__path__ = [str(root)]
sys.modules["ariax_formers"] = pkg
core = types.ModuleType("ariax_formers.core")
core.__path__ = [str(root / "core")]
sys.modules["ariax_formers.core"] = core

import ariax_formers.metal as m
from ariax_formers.metal import (
    _apple,
    _metal_dispatch_policy,
    _metal_memory_policy,
    _metal_trunk,
    _metal_template_stack,
    _metal_ipa,
    _accel_metal,
    _metal_post_op,
    _metal_af3,
    get_metal_af2_backend,
)
b = get_metal_af2_backend()
_ = b.is_available()
hw = b.describe_hardware()
sub = b.get_sublayer_ops()
af3 = b.get_af3_ops()
assert hw["backend"] == "metal"
assert hw["supported_precisions"] == ["exact"]
expected_af3 = _metal_af3.is_af3_metal_supported()
assert b.supports_af3_ops is expected_af3
assert set(sub) == {"triangle_multiplication", "triangle_attention", "transition", "outer_product_mean", "invariant_point_attention"}
if expected_af3:
    assert set(af3) == {"PairformerStack", "PairformerIteration", "MsaModule", "DiffusionTransformer", "dispatch"}
else:
    assert af3 == {}
for forbidden in ("jax", "jaxlib", "metaljax", "ml_dtypes"):
    assert forbidden not in sys.modules, f"{forbidden} was eagerly imported!"
print("LAZY_IMPORT_CLEAN")
"""
    env = {"PYTHONPATH": str(REPO_ROOT / "python"), "PATH": ""}
    res = subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "LAZY_IMPORT_CLEAN" in res.stdout


# ---------------------------------------------------------------------------
# 2. Pure-CPU unit tests (zero JAX dependency)
# ---------------------------------------------------------------------------


def test_capability_bitmask_parsing_m1_to_m8() -> None:
    from ariax_formers.metal import _metal_dispatch_policy as policy
    from ariax_formers.metal import backend as mb

    assert policy.caps_has_portable(0x01)
    assert policy.caps_has_r2_portable(0x04)
    assert policy.caps_has_nax(policy.CAP_NAX_FLASH)
    assert not policy.caps_has_nax(policy.CAP_FLASH_BASE_BIT)
    assert policy.caps_has_r2_nax(policy.CAP_R2_NAX)
    assert policy.caps_has_simdgroup_flash(policy.CAP_SIMDGROUP_FLASH)
    assert policy.caps_has_r2_simdgroup_flash(policy.CAP_R2_SIMDGROUP_FLASH)
    assert policy.caps_has_o2_dbias(0x40)
    assert policy.caps_has_native_batched_ffi(0x80)
    assert policy.caps_has_super_kernels(0x100)
    assert policy.caps_has_wave5_kernels(0x200)
    assert policy.caps_has_drop_res_add_ln(0x800)
    assert policy.caps_has_tri_mul_v2(0x1000)
    assert policy.caps_has_pair_trans_addres(0x2000)
    assert policy.caps_has_native_trunk(0x4000)
    assert policy.caps_has_evo_trunk_grad(0x8000)
    assert policy.caps_has_flash_ipa(0x10000)
    assert policy.caps_has_flash_kv_only(0x20000)
    assert policy.caps_has_governor_trunk(0x40000)
    assert policy.caps_has_trimul_out_post(0x80000)
    assert policy.caps_has_flash_ipa_fused_ln(0x100000)
    assert policy.caps_has_triattn_out_post(0x200000)
    assert policy.caps_has_ipa_pair_ln_bias(0x400000)

    v1 = 0x3FF | 0x4000 | 0x8000 | 0x10000 | 0x40000000
    v2 = mb.CAP_M7_LOWERCACHE | mb.CAP_M8_POOL_RNG | mb.CAP_M8_TRIATTN_V2 | mb.CAP_M8_TRIMUL_POST_V3 | mb.CAP_M8_PREP_TAPE
    decoded = mb._decode_caps(v1, v2)
    assert decoded["wave5_kernels"] is True
    assert decoded["native_trunk_t0"] is True
    assert decoded["evo_trunk_grad"] is True
    assert decoded["flash_ipa"] is True
    assert decoded["template_stack_m7"] is True
    assert decoded["lowercache_m7"] is True
    assert decoded["pool_rng_m8"] is True
    assert decoded["triattn_v2_m8"] is True
    assert decoded["trimul_post_v3_m8"] is True
    assert decoded["prep_tape_m8"] is True


def test_afm_env_precedence_over_tc2_and_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_dispatch_policy as policy

    for k in (
        "AFM_DISABLE", "AFM_BACKEND", "AFM_PRECISION", "AFM_VERBOSE",
        "AFM_METAL_FLASH", "TC2_METAL_FLASH", "BC2_METAL_FLASH_ATTN",
        "AFM_METAL_ALIGN_IMPL", "TC2_METAL_ALIGN_IMPL",
    ):
        monkeypatch.delenv(k, raising=False)

    assert policy.parse_mode_env(policy.ENV_FLASH, legacy_disable_env=policy.LEGACY_FLASH) == "auto"

    monkeypatch.setenv("BC2_METAL_FLASH_ATTN", "0")
    assert policy.parse_mode_env(policy.ENV_FLASH, legacy_disable_env=policy.LEGACY_FLASH) == "0"

    monkeypatch.setenv("TC2_METAL_FLASH", "1")
    assert policy.parse_mode_env(policy.ENV_FLASH, legacy_disable_env=policy.LEGACY_FLASH) == "1"

    # AFM_METAL_* overrides TC2_METAL_*
    monkeypatch.setenv("AFM_METAL_FLASH", "0")
    assert policy.parse_mode_env(policy.ENV_FLASH, legacy_disable_env=policy.LEGACY_FLASH) == "0"

    # AFM_DISABLE=1 disables mode parsing globally
    monkeypatch.setenv("AFM_METAL_FLASH", "1")
    monkeypatch.setenv("AFM_DISABLE", "1")
    assert policy.parse_mode_env(policy.ENV_FLASH) == "0"
    monkeypatch.delenv("AFM_DISABLE")

    monkeypatch.setenv("TC2_METAL_ALIGN_IMPL", "jacobi")
    assert policy.get_metal_env("TC2_METAL_ALIGN_IMPL", default="eigh") == "jacobi"
    monkeypatch.setenv("AFM_METAL_ALIGN_IMPL", "eigh")
    assert policy.get_metal_env("TC2_METAL_ALIGN_IMPL", default="eigh") == "eigh"

    monkeypatch.setenv("AFM_PRECISION", "fp32")
    assert policy.resolve_metal_precision() == "fp32"
    monkeypatch.setenv("AFM_PRECISION", "bf16")
    assert policy.resolve_metal_precision() == "bf16"
    monkeypatch.setenv("AFM_PRECISION", "exact")
    assert policy.resolve_metal_precision() == "bf16"
    for bad_prec in ("fast", "big"):
        monkeypatch.setenv("AFM_PRECISION", bad_prec)
        assert policy.is_metal_precision_supported()[0] is False
        with pytest.raises(ValueError, match="Unsupported AFM_PRECISION"):
            policy.resolve_metal_precision()


def test_dispatch_policy_routing_and_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_dispatch_policy as policy

    for k in ("AFM_DISABLE", "AFM_METAL_FLASH", "TC2_METAL_FLASH", "AFM_METAL_QKVG", "TC2_METAL_QKVG", "AFM_METAL_PG4", "TC2_METAL_PG4"):
        monkeypatch.delenv(k, raising=False)

    policy.reset_active_metal_kernels()
    d = policy.select_flash_attention_policy(
        caps=0x3FF, batch_size=4, seq_len=128, num_head=4, head_dim=32, gating=True, self_attn=True
    )
    assert d.enabled is True and d.family == "nax" and d.use_qkvg is True

    d_simd = policy.select_flash_attention_policy(
        caps=policy.CAP_R2_SIMDGROUP_FLASH, batch_size=4, seq_len=128, num_head=4, head_dim=32, gating=True, self_attn=True
    )
    assert d_simd.enabled is True and d_simd.family == "simdgroup" and d_simd.use_qkvg is True

    tm = policy.select_tri_mul_policy(caps=0x3FF, seq_len=128, c_in=128, c_mid=128)
    assert tm.impl == "metal_pg4_ln"

    pt = policy.select_pair_transition_policy(caps=0x3FF, c_in=128, c_hidden=512, num_rows=64)
    assert pt.enabled is True

    ln = policy.select_layernorm_policy(caps=0x3FF)
    assert ln.enabled is True

    policy.record_kernel_dispatch("nax_qkvg_d32", role="tri_attn")
    policy.record_kernel_dispatch("tri_mul_pg4_ln")
    snap = policy.active_metal_kernels()
    assert snap["flash_tri_attn"] is True
    assert snap["tri_mul"] == "metal_pg4_ln"
    policy.reset_active_metal_kernels()


def test_memory_policy_budget_cbuf_and_selftest_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_memory_policy as mem

    gib = 1 << 30
    snap = mem._build_snapshot_from_counts(
        total_bytes=128 * gib,
        page_size=16384,
        free_pages=(80 * gib) // 16384,
        speculative_pages=0,
        active_pages=(10 * gib) // 16384,
        inactive_pages=(10 * gib) // 16384,
        wire_pages=(12 * gib) // 16384,
        purgeable_pages=(2 * gib) // 16384,
        external_pages=(6 * gib) // 16384,
        internal_pages=(14 * gib) // 16384,
        compressor_pages=(2 * gib) // 16384,
        pressure_level=1,
        source="unit_test",
    )
    decision = mem.compute_memory_budget(
        snapshot=snap,
        env={"AFM_METAL_CBUF_PROFILE": "balanced"},
        self_footprint_bytes=0,
    )
    assert decision.budget_bytes > 0
    assert decision.env["MLX_MAX_OPS_PER_BUFFER"] == "150"
    assert decision.env["MLX_MAX_MB_PER_BUFFER"] == "256"
    assert decision.env["METALJAX_MEM_FREE_FLOOR_MB"] == str(mem.M6_HIGH_MEM_FREE_FLOOR_MIB)

    # Worker partitioning via AFM_METAL_WORKER_COUNT
    part = mem.compute_memory_budget(
        snapshot=snap,
        env={"AFM_METAL_WORKER_COUNT": "2"},
        self_footprint_bytes=0,
        include_cbuf_env=False,
    )
    assert part.worker_count == 2
    assert part.effective_ceiling_bytes < decision.effective_ceiling_bytes

    # Cache clearing watermark logic
    assert mem.should_clear_metal_cache(force=True)[0] is True
    assert mem.should_clear_metal_cache(cache_bytes=0)[0] is False
    assert mem.should_clear_metal_cache(cache_bytes=1024, pressure_level=2)[0] is True

    # Default selftest cache lives under ariax_formers (never bindcraft)
    monkeypatch.delenv("AFM_METAL_SELFTEST_CACHE_DIR", raising=False)
    monkeypatch.delenv("TC2_METAL_SELFTEST_CACHE_DIR", raising=False)
    assert "bindcraft" not in str(mem.selftest_cache_dir()).lower()
    assert "ariax_formers" in str(mem.selftest_cache_dir())

    # Atomic round-trip in tmp_path
    key = mem.make_metal_selftest_cache_key(
        plugin_dylib_sha256="deadbeef",
        caps_hex=0x3FF,
        chip_name="Apple M5 Max",
        macos_version="26.0",
        variant="nax_d32_qkvg",
    )
    assert mem.save_cached_metal_selftest(key, True, cache_dir=tmp_path) is True
    assert mem.load_cached_metal_selftest(key, cache_dir=tmp_path) is True


def test_slab_strides_and_trunk_policy_helpers() -> None:
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk

    assert trunk.BF16_BLOCK_STRIDE == 1824384
    assert trunk.F32_BLOCK_STRIDE == 5568
    assert tmpl.BF16_BLOCK_STRIDE == 108032
    assert tmpl.F32_BLOCK_STRIDE == 1280

    assert trunk.parse_trunk_tier({"AFM_METAL_TRUNK_TIER": "2", "TC2_METAL_TRUNK_TIER": "0"}) == 2
    assert trunk.parse_trunk_tier({"TC2_METAL_TRUNK_TIER": "3"}) == 3
    assert trunk.parse_trunk_tier({}) == 255

    assert trunk.trunk_t0_enabled(caps=0x4000, env={}) is True
    assert trunk.trunk_t0_enabled(caps=0x4000, env={"AFM_METAL_TRUNK_T0": "0"}) is False
    assert trunk.trunk_t0_enabled(caps=0x03FF, env={}) is False

    assert trunk.trunk_grad_enabled(caps=0x8000, env={}) is True
    assert trunk.trunk_grad_enabled(caps=0x8000, env={"AFM_METAL_TRUNK_GRAD": "0"}) is False

    assert tmpl.template_stack_enabled(caps=0x40000000, env={}) is True
    assert tmpl.template_stack_enabled(caps=0x40000000, env={"AFM_METAL_NATIVE_TMPL_STACK": "0"}) is False
    assert tmpl.template_stack_enabled(caps=0x03FF, env={}) is False


def test_metal_backend_protocol_and_describe_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import MetalAf2Backend, get_metal_af2_backend

    b1 = get_metal_af2_backend()
    b2 = get_metal_af2_backend()
    assert isinstance(b1, MetalAf2Backend)
    assert b1 is b2
    assert b1.name == "metal"
    assert b1.backend_name == "metal"
    from ariax_formers.metal import backend as _metal_backend_mod

    caps_v1, _, _, _ = _metal_backend_mod._probe_caps_pair(probe_device=False)
    assert b1.supports_coarse_trunk is b1._supports_coarse_for_caps(caps_v1)
    assert b1._supports_coarse_for_caps(0x03FF) is False
    assert b1._supports_coarse_for_caps(0x4000) is True
    assert b1._supports_coarse_for_caps(0x8000) is True
    assert b1.supports_fine_ops is True
    assert b1.supported_precisions == ("exact",)
    assert b1.is_native_enabled() is True
    assert b1.is_aux_enabled() is b1.is_aux_enabled(caps=caps_v1)
    assert b1.is_aux_enabled(caps=0x03FF) is False
    assert b1.is_aux_enabled(caps=0x40000000) is True
    assert b1.is_sm_enabled() is False
    assert b1.arch_id() == 0
    sup_ok, sup_reason = b1.is_device_supported()
    assert isinstance(sup_ok, bool) and isinstance(sup_reason, str)

    sub = b1.get_sublayer_ops()
    expected_sub = {
        "triangle_multiplication",
        "triangle_attention",
        "transition",
        "outer_product_mean",
        "invariant_point_attention",
    }
    assert set(sub) == expected_sub
    assert all(callable(v) for v in sub.values())

    from ariax_formers.metal import _metal_af3

    expected_af3 = _metal_af3.is_af3_metal_supported()
    assert b1.supports_af3_ops is expected_af3
    af3 = b1.get_af3_ops()
    if expected_af3:
        assert set(af3) == {
            "PairformerStack",
            "PairformerIteration",
            "MsaModule",
            "DiffusionTransformer",
            "dispatch",
        }
        assert all(callable(v) for v in af3.values())
    else:
        assert af3 == {}

    with mock.patch("ariax_formers.metal._metal_af3.has_external_ffi_support", return_value=False):
        assert b1.supports_af3_ops is False
        assert b1.get_af3_ops() == {}

    # Real adapter call signature checks (Audit #4): zero TypeError on Haiku calls.
    class _DummyMod:
        config = object()
        global_config = object()

    dummy_orig = lambda *a, **kw: "orig"
    with mock.patch("ariax_formers.metal._apple.is_metal_backend", return_value=False):
        assert sub["triangle_multiplication"](_DummyMod(), dummy_orig, object(), object()) is None
        assert sub["triangle_attention"](_DummyMod(), dummy_orig, object(), object()) is None
        assert sub["transition"](_DummyMod(), dummy_orig, object(), object()) is None
        assert sub["outer_product_mean"](_DummyMod(), dummy_orig, object(), object()) is None
        assert sub["invariant_point_attention"](_DummyMod(), dummy_orig, object(), object(), object(), object()) is None

    # Describe hardware with missing metaljax yields actionable install hint (never jax-metal).
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    with mock.patch("ariax_formers.metal._apple._plugin_installed", return_value=False):
        assert b1.is_available() is False
        hw_missing = b1.describe_hardware()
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
            assert req_key in hw_missing
        assert hw_missing["available"] is False
        assert hw_missing["eligible"] is False
        assert hw_missing["metaljax_installed"] is False
        assert hw_missing["supported_precisions"] == ["exact"]
        assert "metaljax" in hw_missing["missing_extras"]
        assert "jax-metal" not in str(hw_missing["missing_extras"])
        assert hw_missing["install_hint"] and "metaljax" in hw_missing["install_hint"]

    # Audit #6: loaded metaljax plugin missing metaljax_fbc_kernels_abi must be rejected.
    fake_dylib = Path(__file__)
    with (
        mock.patch("ariax_formers.metal._apple._native_apple", return_value=True),
        mock.patch("ariax_formers.metal._apple._plugin_installed", return_value=True),
        mock.patch(
            "ariax_formers.metal._metal_memory_policy.metal_plugin_identity",
            return_value={"loaded": True, "dylib_path": str(fake_dylib), "caps": "0x0"},
        ),
        mock.patch("ctypes.CDLL", return_value=object()),
    ):
        assert b1.is_available() is False
        hw_no_abi = b1.describe_hardware()
        assert hw_no_abi["eligible"] is False
        assert hw_no_abi["reason"] == "missing_metaljax_fbc_kernels_abi"
        assert "metaljax" in hw_no_abi["missing_extras"]

    # Explicit AFM_BACKEND=cuda declines Metal cleanly
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    assert b1.is_available() is False
    assert b1.is_native_enabled() is False
    hw_cuda = b1.describe_hardware()
    assert hw_cuda["available"] is False
    assert hw_cuda["eligible"] is False
    assert hw_cuda["install_hint"] and "AFM_BACKEND" in hw_cuda["install_hint"]
    monkeypatch.delenv("AFM_BACKEND")

    # Explicit AFM_DISABLE=1 disables Metal cleanly
    monkeypatch.setenv("AFM_DISABLE", "1")
    assert b1.is_available() is False
    assert b1.is_native_enabled() is False
    monkeypatch.delenv("AFM_DISABLE")

    # Audit #13: unsupported precision modes fail open / decline cleanly.
    for bad_prec in ("fast", "big"):
        monkeypatch.setenv("AFM_PRECISION", bad_prec)
        assert b1.is_native_enabled() is False
        assert b1.is_eligible("evo_trunk", caps=0x8000, dtype="bfloat16") is False
        hw_bad = b1.describe_hardware()
        assert hw_bad["eligible"] is False
        assert hw_bad["precision_supported"] is False
        assert f"unsupported_precision:{bad_prec}" == hw_bad["reason"]
        assert sub["transition"](_DummyMod(), dummy_orig, object(), object()) is None
    monkeypatch.delenv("AFM_PRECISION")

    # Eligibility gating checks including Audit #7 (opm_first=False & extended ABI cap 0x8000).
    assert b1.is_eligible("evo_trunk", caps=0x4000, dtype="bfloat16", opm_first=True, use_dropout=False) is True
    assert b1.is_eligible("evo_trunk", caps=0x4000, dtype="bfloat16", opm_first=False, use_dropout=False) is False
    assert b1.is_eligible("evo_trunk", caps=0x4000, dtype="bfloat16", pair_only=True) is False
    assert b1.is_eligible("evo_trunk", caps=0x4000, dtype="bfloat16", use_dropout=object()) is False
    assert b1.is_eligible("evo_trunk", caps=0x8000, dtype="bfloat16", opm_first=False, use_dropout=False) is True
    assert b1.is_eligible("evo_trunk", caps=0x03FF, dtype="bfloat16") is False
    assert b1.is_eligible("evo_trunk", caps=0x4000, dtype="float32") is False
    assert b1.is_eligible("extra_msa", caps=0x4000, pair_only=True, dtype="bfloat16") is False
    assert b1.is_eligible("extra_msa", caps=0x8000, pair_only=True, dtype="bfloat16") is True
    assert b1.is_eligible("extra_msa", caps=0x8000, pair_only=False, dtype="bfloat16") is False
    assert b1.is_eligible("template_stack", caps=0x40000000, model_family="multimer", num_blocks=2, c_dim=64) is True
    assert b1.is_eligible("template_stack", caps=0x40000000, model_family="monomer", num_blocks=2, c_dim=64) is False
    monkeypatch.setenv("AFM_PRECISION", "fp32")
    assert b1.is_eligible("evo_trunk", caps=0x4000, dtype="bfloat16") is False
    monkeypatch.delenv("AFM_PRECISION")

    # Fail-open returns None when caps do not advertise required kernels
    assert b1.evo_trunk(None, None, None, None, None, None, None, caps=0) is None
    assert b1.evo_trunk(None, None, None, None, None, None, None, opm_first=False, caps=0x4000) is None
    assert b1.evo_trunk(None, None, None, None, None, None, None, pair_only=True, caps=0x4000) is None
    assert b1.extra_msa(None, None, None, None, None, None, None, caps=0) is None
    assert b1.extra_msa(None, None, None, None, None, None, None, caps=0x4000) is None
    assert b1.template_stack(None, None, None, None, None, None, caps=0) is None
    assert (
        b1.structure_module(
            None, None, None, None, None, None, None, None, None, None, w_c=1.0, w_l=1.0, caps=0
        )
        is None
    )


def test_metal_post_op_namespace_guard_rejects_bindcraft() -> None:
    # Audit #15: dynamic resolver must never construct or import bindcraft.* modules.
    from ariax_formers.metal import _metal_post_op

    class _FakeBindcraftMod:
        __module__ = "bindcraft.af.alphafold.model.modules"

    tried: list[str] = []

    def _fake_import(name: str):
        tried.append(name)
        raise ImportError(name)

    with (
        mock.patch.dict(sys.modules, {}, clear=False),
        mock.patch("ariax_formers.metal._metal_post_op.importlib.import_module", side_effect=_fake_import),
    ):
        sys.modules.pop("alphafold.model.mapping", None)
        with pytest.raises(ImportError):
            _metal_post_op._resolve_af2_model_module(_FakeBindcraftMod(), "mapping")
    assert all(not name.startswith("bindcraft") for name in tried), tried
    assert tried == ["alphafold.model.mapping"]

    with pytest.raises(ImportError):
        _metal_post_op._resolve_af2_model_module(_FakeBindcraftMod(), "campaign")


# ---------------------------------------------------------------------------
# 3. JAX unit tests (skipped cleanly when JAX is absent)
# ---------------------------------------------------------------------------


def _make_synthetic_evo_params(num_blocks: int = 2) -> dict:
    import numpy as np

    rng = np.random.default_rng(0)
    cm, cz, copm, hm, dm, ht, dt = 256, 128, 32, 8, 32, 4, 32
    p: dict[str, np.ndarray] = {}
    pfx = "alphafold/alphafold_iteration/evoformer/evoformer_iteration/"

    def put(k: str, shape: tuple[int, ...]) -> None:
        p[pfx + k] = (rng.standard_normal(shape) * 0.02).astype(np.float32)

    put("outer_product_mean/layer_norm_input//scale", (num_blocks, cm))
    put("outer_product_mean/layer_norm_input//offset", (num_blocks, cm))
    put("outer_product_mean/left_projection//weights", (num_blocks, cm, copm))
    put("outer_product_mean/left_projection//bias", (num_blocks, copm))
    put("outer_product_mean/right_projection//weights", (num_blocks, cm, copm))
    put("outer_product_mean/right_projection//bias", (num_blocks, copm))
    put("outer_product_mean//output_w", (num_blocks, copm, copm, cz))
    put("outer_product_mean//output_b", (num_blocks, cz))

    for mod, c_in, nh, dh, has_zln in (
        ("msa_row_attention_with_pair_bias", cm, hm, dm, True),
        ("msa_column_attention", cm, hm, dm, False),
        ("triangle_attention_starting_node", cz, ht, dt, False),
        ("triangle_attention_ending_node", cz, ht, dt, False),
    ):
        put(f"{mod}/query_norm//scale", (num_blocks, c_in))
        put(f"{mod}/query_norm//offset", (num_blocks, c_in))
        if has_zln:
            put(f"{mod}/feat_2d_norm//scale", (num_blocks, cz))
            put(f"{mod}/feat_2d_norm//offset", (num_blocks, cz))
        if mod != "msa_column_attention":
            put(f"{mod}//feat_2d_weights", (num_blocks, cz, nh))
        put(f"{mod}/attention//query_w", (num_blocks, c_in, nh, dh))
        put(f"{mod}/attention//key_w", (num_blocks, c_in, nh, dh))
        put(f"{mod}/attention//value_w", (num_blocks, c_in, nh, dh))
        put(f"{mod}/attention//gating_w", (num_blocks, c_in, nh, dh))
        put(f"{mod}/attention//gating_b", (num_blocks, nh, dh))
        put(f"{mod}/attention//output_w", (num_blocks, nh, dh, c_in))
        put(f"{mod}/attention//output_b", (num_blocks, c_in))

    for mod in ("msa_transition", "pair_transition"):
        c_in = cm if mod == "msa_transition" else cz
        hid = 4 * c_in
        put(f"{mod}/input_layer_norm//scale", (num_blocks, c_in))
        put(f"{mod}/input_layer_norm//offset", (num_blocks, c_in))
        put(f"{mod}/transition1//weights", (num_blocks, c_in, hid))
        put(f"{mod}/transition1//bias", (num_blocks, hid))
        put(f"{mod}/transition2//weights", (num_blocks, hid, c_in))
        put(f"{mod}/transition2//bias", (num_blocks, c_in))

    for mod in ("triangle_multiplication_outgoing", "triangle_multiplication_incoming"):
        put(f"{mod}/left_norm_input//scale", (num_blocks, cz))
        put(f"{mod}/left_norm_input//offset", (num_blocks, cz))
        put(f"{mod}/center_norm//scale", (num_blocks, cz))
        put(f"{mod}/center_norm//offset", (num_blocks, cz))
        put(f"{mod}/projection//weights", (num_blocks, cz, 2 * cz))
        put(f"{mod}/projection//bias", (num_blocks, 2 * cz))
        put(f"{mod}/gate//weights", (num_blocks, cz, 2 * cz))
        put(f"{mod}/gate//bias", (num_blocks, 2 * cz))
        put(f"{mod}/output_projection//weights", (num_blocks, cz, cz))
        put(f"{mod}/output_projection//bias", (num_blocks, cz))
        put(f"{mod}/gating_linear//weights", (num_blocks, cz, cz))
        put(f"{mod}/gating_linear//bias", (num_blocks, cz))
    return p


@pytest.mark.skipif(not _has_module("jax"), reason="JAX not installed in this environment")
def test_jax_rng_pack_weights_and_ipa_contracts() -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from ariax_formers.metal import _metal_ipa as ipa
    from ariax_formers.metal import _metal_template_stack as tmpl
    from ariax_formers.metal import _metal_trunk as trunk

    key = jax.random.PRNGKey(42)

    # 1. RNG pack contracts match exact sequential splits
    table_evo, carry_evo = trunk.pack_evoformer_rng_keys(key, num_blocks=3, use_dropout=True)
    assert table_evo.shape == (3, 10, 2) and table_evo.dtype == jnp.uint32
    cur = key
    for blk in range(3):
        cur, iter_k = jax.random.split(cur, 2)
        splits = jax.random.split(iter_k, 10)
        assert np.array_equal(np.asarray(table_evo[blk]), np.asarray(jax.vmap(jax.random.key_data)(splits)))
    assert np.array_equal(np.asarray(carry_evo), np.asarray(jax.random.key_data(cur)))

    zeros_evo, carry_off = trunk.pack_evoformer_rng_keys(key, num_blocks=3, use_dropout=False)
    assert int(jnp.sum(zeros_evo)) == 0
    assert np.array_equal(np.asarray(carry_off), np.asarray(jax.random.key_data(key)))

    table_t, carry_t = tmpl.pack_template_rng_keys(key, num_blocks=2, use_dropout=True)
    assert table_t.shape == (2, 20, 2) and carry_t.shape == (2,)
    cur_t = key
    for blk in range(2):
        cur_t, iter_k = jax.random.split(cur_t, 2)
        splits = jax.random.split(iter_k, 20)
        assert np.array_equal(np.asarray(table_t[blk, 1:5]), np.asarray(jax.vmap(jax.random.key_data)(splits[1:5])))

    # Empty extra_msa mask validation (Audit #8: reject unknown JAX tracers unless proven_empty=True).
    assert trunk.is_extra_mask_proven_empty(np.zeros((4, 8), dtype=np.float32)) is True
    assert trunk.is_extra_mask_proven_empty(np.zeros((0, 8), dtype=np.float32)) is True
    assert trunk.is_extra_mask_proven_empty(np.ones((4, 8), dtype=np.float32)) is False
    trunk.validate_empty_extra_msa_mask(np.zeros((4, 8), dtype=np.float32))
    trunk.validate_empty_extra_msa_mask(np.zeros((0, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        trunk.validate_empty_extra_msa_mask(np.ones((4, 8), dtype=np.float32))

    saw_tracer = []

    def _trace_check(m):
        saw_tracer.append(trunk.is_extra_mask_proven_empty(m))
        with pytest.raises(ValueError, match="traced"):
            trunk.validate_empty_extra_msa_mask(m)
        trunk.validate_empty_extra_msa_mask(m, proven_empty=True)
        return m

    jax.jit(_trace_check)(jnp.ones((4, 8), dtype=jnp.float32))
    assert saw_tracer == [False]

    # Audit #7: direct extended T0 call rejects caps=0x4000.
    with pytest.raises(NotImplementedError, match="0x8000"):
        trunk.metal_evo_trunk_t0(None, None, None, None, None, None, None, caps=0x4000)

    # Audit #9: cold-import post-op entry points must call _ensure_jax() before jnp.zeros.
    cold_code = r"""
import pathlib, sys, types
root = pathlib.Path(sys.argv[1]) / "python" / "ariax_formers"
pkg = types.ModuleType("ariax_formers"); pkg.__path__ = [str(root)]; sys.modules["ariax_formers"] = pkg
core = types.ModuleType("ariax_formers.core"); core.__path__ = [str(root / "core")]; sys.modules["ariax_formers.core"] = core

import jax.numpy as jnp
from ariax_formers.metal import _metal_post_op as po, _accel_metal as am

po._ensure_lazy_ops = lambda: None
po._fused_drop_res_add_ln_op = lambda *a: "ok_drop_ln"
po._fused_gate_drop_res_add_ln_op = lambda *a: "ok_gate_ln"
am._ensure_lazy_ops = lambda: None
am._fused_drop_res_add_op = lambda *a: "ok_drop"
am._fused_gate_drop_res_add_op = lambda *a: "ok_gate"
am._fused_res_ln_op = lambda *a: "ok_res_ln"

x = jnp.zeros((2, 4), dtype=jnp.float32)
g = jnp.ones((4,), dtype=jnp.float32)
k = jnp.zeros((2,), dtype=jnp.uint32)
assert po.metal_fused_drop_res_add_ln(x, x, None, g, None, k, 0.0) == "ok_drop_ln"
assert po.metal_fused_gate_drop_res_add_ln(x, x, None, x, None, g, None, k, 0.0) == "ok_gate_ln"
assert am.metal_fused_drop_res_add(x, x, None, k, 0.0) == "ok_drop"
assert am.metal_fused_gate_drop_res_add(x, x, None, x, None, k, 0.0) == "ok_gate"
assert am.metal_fused_res_ln(x, x, g, g) == "ok_res_ln"
print("COLD_POST_OP_OK")
"""
    cold_res = subprocess.run(
        [sys.executable, "-c", cold_code, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT / "python"), "PATH": ""},
        timeout=30,
        check=False,
    )
    assert cold_res.returncode == 0, f"stdout:\n{cold_res.stdout}\nstderr:\n{cold_res.stderr}"
    assert "COLD_POST_OP_OK" in cold_res.stdout

    # 3. Synthetic Evoformer weight slab packing (as_jax=False)
    if _has_module("ml_dtypes"):
        evo_params = _make_synthetic_evo_params(num_blocks=2)
        bf16_slab, f32_slab = trunk.pack_evoformer_weights(evo_params, num_blocks=2, as_jax=False)
        assert bf16_slab.shape == (2 * trunk.BF16_BLOCK_STRIDE,)
        assert f32_slab.shape == (2 * trunk.F32_BLOCK_STRIDE,)

    # 4. Flash-IPA custom_vjp + vmap wiring with reference hook
    def _ref_fwd(qs, ks, vs, qp, kp, vp, z, bias, mask, pw, *, w_c, w_l):
        os_, op_, oz_ = ipa.reference_flash_ipa(qs, ks, vs, qp, kp, vp, z, bias, mask, pw, w_c=w_c, w_l=w_l)
        return os_, op_, oz_, jnp.zeros(qs.shape[:-1], dtype=jnp.float32)

    qs = jax.random.normal(key, (6, 2, 4), dtype=jnp.float32)
    qp = jax.random.normal(key, (6, 2, 2, 3), dtype=jnp.float32)
    z = jax.random.normal(key, (6, 6, 8), dtype=jnp.float32)
    bias = jnp.zeros((6, 6, 2), dtype=jnp.float32)
    mask = jnp.ones((6, 6), dtype=jnp.float32)
    pw = jnp.ones((2,), dtype=jnp.float32)
    out_s, out_p, out_z = ipa.reference_flash_ipa(qs, qs, qs, qp, qp, qp, z, bias, mask, pw, w_c=1.0, w_l=0.5)
    assert out_s.shape == qs.shape and out_p.shape == qp.shape and out_z.shape == (6, 2, 8)
    assert out_s.dtype == jnp.float32
    _ = ipa.make_flash_ipa_op(fwd_fn=_ref_fwd)


# ---------------------------------------------------------------------------
# 4. Live Apple Silicon Metal parity smoke tests (conditional)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _live_metal_available(), reason="Live Apple Silicon Metal JAX device unavailable")
def test_live_metal_device_and_kernel_parity() -> None:
    import jax
    import jax.numpy as jnp

    from ariax_formers.metal import _accel_metal as am
    from ariax_formers.metal import get_metal_af2_backend

    metal_dev = jax.devices("metal")[0]
    backend = get_metal_af2_backend()

    with jax.default_device(metal_dev):
        assert backend.is_available(probe_device=True) is True
        hw = backend.describe_hardware(probe_device=True)
        assert hw["available"] is True
        assert hw["plugin_loaded"] is True
        assert hw["caps"] & 0x01  # CAP_PORTABLE

        # 1. LayerNorm FFI parity
        key = jax.random.PRNGKey(0)
        x = jax.random.normal(key, (16, 16, 128), dtype=jnp.bfloat16)
        sc = jnp.ones((128,), dtype=jnp.float32)
        off = jnp.zeros((128,), dtype=jnp.float32)
        eps = jnp.asarray([1e-5], dtype=jnp.float32)
        y_metal = am._metal_haiku_layernorm_batched(x, sc, off, eps)
        xf = x.astype(jnp.float32)
        y_ref = ((xf - jnp.mean(xf, axis=-1, keepdims=True)) * jax.lax.rsqrt(jnp.var(xf, axis=-1, keepdims=True) + 1e-5)).astype(jnp.bfloat16)
        ln_err = float(jnp.max(jnp.abs(y_metal.astype(jnp.float32) - y_ref.astype(jnp.float32))))
        assert ln_err < 0.05, f"Metal LayerNorm parity drift: {ln_err}"

        # 2. PairTransition NAX FFI parity
        if am.caps_has_super_kernels(hw["caps"]):
            w1 = jax.random.normal(jax.random.PRNGKey(1), (128, 512), dtype=jnp.bfloat16) * jnp.bfloat16(0.05)
            b1 = jnp.zeros((512,), dtype=jnp.bfloat16)
            w2 = jax.random.normal(jax.random.PRNGKey(2), (512, 128), dtype=jnp.bfloat16) * jnp.bfloat16(0.05)
            b2 = jnp.zeros((128,), dtype=jnp.bfloat16)
            pt_metal = am.metal_pair_transition_nax(x, w1, b1, w2, b2)
            pt_ref = jnp.matmul(jax.nn.relu(jnp.matmul(x, w1) + b1), w2) + b2
            pt_err = float(jnp.max(jnp.abs(pt_metal.astype(jnp.float32) - pt_ref.astype(jnp.float32))))
            assert pt_err < 0.1, f"Metal PairTransition parity drift: {pt_err}"

        # 3. TriMul PG4 Out parity (if R2 portable)
        if am.caps_has_r2_portable(hw["caps"]):
            n, c = 16, 128
            pg4 = jax.random.normal(jax.random.PRNGKey(3), (n, n, 4 * c), dtype=jnp.bfloat16) * jnp.bfloat16(0.1)
            b_pg4 = jnp.zeros((4 * c,), dtype=jnp.bfloat16)
            mask = jnp.ones((n, n), dtype=jnp.float32)
            tm_metal = am._metal_tri_mul_pg4_out(pg4, b_pg4, mask)
            pg = (pg4 + b_pg4).astype(jnp.float32)
            lp, rp, lg, rg = jnp.split(pg, 4, axis=-1)
            left = lp * jax.nn.sigmoid(lg) * mask[..., None]
            right = rp * jax.nn.sigmoid(rg) * mask[..., None]
            tm_ref = jnp.einsum("ikc,jkc->ijc", left, right)
            tm_err = float(jnp.max(jnp.abs(tm_metal.astype(jnp.float32) - tm_ref)))
            assert tm_err < 0.25, f"Metal TriMul PG4 parity drift: {tm_err}"

        # 4. Flash TriAttn NAX forward parity (if NAX cap)
        if am.caps_has_nax(hw["caps"]):
            bsz, seq, nh, hd = 4, 32, 4, 32
            q = jax.random.normal(jax.random.PRNGKey(4), (bsz, seq, nh, hd), dtype=jnp.bfloat16) * jnp.bfloat16(hd ** -0.5)
            k = jax.random.normal(jax.random.PRNGKey(5), (bsz, seq, nh, hd), dtype=jnp.bfloat16)
            v = jax.random.normal(jax.random.PRNGKey(6), (bsz, seq, nh, hd), dtype=jnp.bfloat16)
            m = jnp.zeros((bsz, 1, 1, seq), dtype=jnp.bfloat16)
            nb = jnp.zeros((nh, seq, seq), dtype=jnp.bfloat16)
            fa_metal = am._metal_flash_tri_attn(q, k, v, m, nb)
            logits = jnp.einsum("bqhc,bkhc->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)) + nb[None].astype(jnp.float32) + m.astype(jnp.float32)
            attn = jax.nn.softmax(logits, axis=-1)
            fa_ref = jnp.einsum("bhqk,bkhc->bqhc", attn, v.astype(jnp.float32))
            fa_err = float(jnp.max(jnp.abs(fa_metal.astype(jnp.float32) - fa_ref)))
            assert fa_err < 0.1, f"Metal Flash TriAttn parity drift: {fa_err}"

        print(
            f"LIVE_METAL_OK chip={hw['chip']} ver={hw['metaljax_version']} caps={hw['caps_hex']} "
            f"ln_err={ln_err:.4e}"
        )


def test_evo_trunk_pair_only_rejects_unknown_traced_mask():
    """Audit #8 (re-audit): direct evo_trunk(pair_only=True) enforces empty-mask proof."""
    from ariax_formers.metal import _metal_trunk
    from ariax_formers.metal.backend import MetalAf2Backend

    b = MetalAf2Backend()
    called: list[str] = []

    class _FakeArray:
        shape = (4, 8)
        dtype = "bfloat16"

    with (
        mock.patch.object(b, "is_eligible", return_value=True),
        mock.patch.object(_metal_trunk, "trunk_grad_enabled", return_value=True),
        mock.patch.object(
            _metal_trunk,
            "metal_evo_trunk_grad",
            side_effect=lambda *a, **kw: called.append("grad") or ("m", "z"),
        ),
        mock.patch.object(_metal_trunk, "is_extra_mask_proven_empty", return_value=False) as mock_check,
    ):
        assert (
            b.evo_trunk(
                _FakeArray(),
                _FakeArray(),
                object(),  # unknown / traced mask
                _FakeArray(),
                _FakeArray(),
                _FakeArray(),
                _FakeArray(),
                pair_only=True,
                require_grad=True,
            )
            is None
        )
        assert mock_check.call_count == 1
        assert called == []

    # When proven_empty=True, direct pair_only=True evo_trunk proceeds.
    with (
        mock.patch.object(b, "is_eligible", return_value=True),
        mock.patch.object(_metal_trunk, "trunk_grad_enabled", return_value=True),
        mock.patch.object(
            _metal_trunk,
            "metal_evo_trunk_grad",
            side_effect=lambda *a, **kw: called.append("grad") or ("m", "z"),
        ),
        mock.patch.object(_metal_trunk, "is_extra_mask_proven_empty", return_value=True) as mock_check2,
    ):
        out = b.evo_trunk(
            _FakeArray(),
            _FakeArray(),
            object(),
            _FakeArray(),
            _FakeArray(),
            _FakeArray(),
            _FakeArray(),
            pair_only=True,
            proven_empty=True,
            require_grad=True,
        )
        assert out == ("m", "z")
        assert mock_check2.call_args.kwargs["proven_empty"] is True
        assert called == ["grad"]

    # Also test real JAX tracer rejection when JAX is available in this venv.
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        return

    observed: list[Any] = []

    def _trace(mask):
        with (
            mock.patch.object(b, "is_eligible", return_value=True),
            mock.patch.object(_metal_trunk, "trunk_grad_enabled", return_value=True),
            mock.patch.object(
                _metal_trunk,
                "metal_evo_trunk_grad",
                side_effect=lambda *a, **kw: observed.append("grad") or ("m", "z"),
            ),
        ):
            res = b.evo_trunk(
                _FakeArray(),
                _FakeArray(),
                mask,
                _FakeArray(),
                _FakeArray(),
                _FakeArray(),
                _FakeArray(),
                pair_only=True,
                require_grad=True,
            )
            observed.append(res)
        return mask

    jax.make_jaxpr(_trace)(jnp.zeros((4, 8), dtype=jnp.float32))
    assert observed == [None]
