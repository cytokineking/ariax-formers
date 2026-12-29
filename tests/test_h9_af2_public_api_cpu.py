# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Track H9 tests: direct AF2 public API v1, explicit-API opt-out, and compat ports."""
from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "python" / "ariax_formers"

REQUIRED_METAL_PUBLIC_SYMBOLS = (
    # _apple
    "configure_before_jax",
    "metal_requested",
    "is_metal_backend",
    "is_metal_device_active",
    "verify_metal_backend",
    "maybe_clear_metal_cache",
    "memory_budget_bytes",
    "system_memory_ceiling_bytes",
    # _metal_memory_policy
    "query_unified_memory",
    "compute_memory_budget",
    "resolve_cbuf_env",
    "strip_auto_mlx_cbuf_env",
    "metal_plugin_identity",
    "UnifiedMemorySnapshot",
    "AUTO_MLX_CBUF_ENV",
    "AUTO_MLX_CBUF_KEYS_ENV",
    "DEFAULT_CBUF_PROFILE",
    # _metal_dispatch_policy
    "ENV_DESIGN_SLOT_COMPACT",
    "ENV_NATIVE_BATCHED_FFI",
    "ENV_TRUNK_TIER",
    "caps_has_evo_trunk_grad",
    "caps_has_governor_trunk",
    "select_pair_transition_policy",
    "record_kernel_dispatch",
    "record_kernel_fallback",
    # _accel_metal
    "metal_plugin_capabilities",
    "metal_plugin_capabilities_v2",
    "metal_runtime_summary",
    "metal_unchunked_max_len",
    "enable_metal_jax_persistent_cache",
    "enable_metal_threefry",
    "evo_post_op_enabled",
    "dropout_bcast_mode",
    "raw_rng_key_u32",
    "metal_attention_forward",
    "metal_tri_mul_forward",
    "metal_transition_forward",
    "metal_layernorm_forward",
    "metal_fused_drop_res_add",
    "metal_fused_res_ln",
    # _metal_trunk
    "trunk_t0_enabled",
    "trunk_grad_enabled",
    "native_trunk_t0_available",
    "native_trunk_grad_available",
    "collect_evoformer_param_leaves",
    "pack_evoformer_rng_keys",
    "validate_empty_extra_msa_mask",
    "infer_stack_num_blocks",
    # _metal_ipa
    "flash_ipa_fused_ln_enabled",
    "ipa_pair_ln_bias_enabled",
    "compute_pair_ln_stats",
    "metal_flash_ipa_pair_ln_bias",
    "remat_pair_ln_linear",
    # _metal_post_op
    "drop_res_add_ln_enabled",
    "pair_trans_addres_enabled",
    "make_drop_seam",
    "make_res_seam",
    "materialize_pair_seam",
    "metal_tri_mul_seam",
    "metal_pair_transition_seam",
    # _metal_template_stack
    "RNG_SPLIT_COUNT",
    "can_use_native_template_stack",
    "pack_template_rng_keys",
    "pack_template_stack_weights_from_haiku",
)

REQUIRED_TPU_PUBLIC_SYMBOLS = (
    # _tpu / _tpu_tuning / _pallas_tpu / _hbm_budget
    "is_tpu",
    "tpu_requested",
    "tpu_present",
    "tpu_accelerator_name",
    "discover_tpu_chips",
    "visible_tpu_chips",
    "resolve_tpu_chip_selection",
    "is_v6e_or_newer",
    "get_tpu_hw",
    "parse_tpu_complex_vmap_b",
    # _accel_tpu policy & wrappers
    "TpuRuntimePolicy",
    "tpu_runtime_policy_context",
    "active_tpu_runtime_policy",
    "effective_tpu_hbm_gib",
    "is_tpu_v5p",
    "recommended_tpu_unchunked_max_len",
    "tpu_info",
    "mosaic_policy",
    "resolve_chip_kind",
    "active_ln_fast_variance_arg",
    "tpu_tri_attn_impl_env",
    "apply_pending_pair",
    # direct hooks
    "tpu_attention_forward",
    "tpu_layernorm_forward",
    "tpu_tri_attn_available",
    "tpu_deferred_pair_updates",
    "tpu_fused_pair_residual",
    "tpu_pair_boundary",
    "tpu_pair_step",
    "tpu_resident_trimul_inputs",
    "tpu_resident_trimul_forward",
    "tpu_triangle_ln_bias",
    "tpu_triattn_fused_forward",
    "tpu_triangle_attention_bhds",
    "tpu_ln_proj_bias_enabled",
    "tpu_ln_proj_bias_passthrough_enabled",
    "pallas_ln_proj_bias_bf16",
    "tpu_needs_prev_layernorm_barrier",
    "tpu_opm_epilogue_forward",
    # compile / remat / VMEM controls
    "capture_tri_attn_events",
    "is_vmem_compile_error",
    "tri_attn_fallback_ladder",
    "tri_attn_mode_override_context",
    "configure_tpu_persistent_cache",
    "stop_grad_params_enabled",
    "strided_layer_stack",
)


def _isolated_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["TPU_VISIBLE_CHIPS"] = ""
    py_root = str(REPO_ROOT / "python")
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p and p != py_root]
    env["PYTHONPATH"] = os.pathsep.join([py_root, *parts])
    return env


def test_zero_heavy_imports_on_top_level_and_af2_subpackages():
    script = """
import importlib, importlib.abc, json, sys

BLOCKED = {"jax", "jaxlib", "jax_metal", "libtpu", "torch", "numpy"}
attempts = []

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked heavy import: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
import ariax_formers as afm
assert afm.af2 is importlib.import_module("ariax_formers.af2")
from ariax_formers import af2, metal, tpu

assert af2.API_VERSION == 1
assert af2.CORE_API_VERSION == 3
assert af2.get_metal_af2_backend is metal.get_metal_af2_backend
assert af2.get_tpu_af2_backend is tpu.get_tpu_af2_backend
assert af2.metal_ops is metal.metal_ops
assert af2.tpu_ops is tpu.tpu_ops
assert "metal_ops" in af2.__all__ and "tpu_ops" in af2.__all__
assert "metal_ops" in metal.__all__ and "tpu_ops" in tpu.__all__
assert "metal_evo_trunk_grad" in dir(af2.metal_ops)
assert "tpu_tri_mul_mosaic_forward" in dir(af2.tpu_ops)
assert isinstance(af2.metal_requested(), bool)
assert isinstance(af2.tpu_requested({}), bool)
assert af2.valid_extra_mask_proof(None) is False
assert af2.is_valid_extra_mask_proof(None) is False
assert af2.validate_extra_mask_proof(None) is False
assert af2.device_ordinal() == 0

rt = af2.create_runtime(reference=True)
assert rt.backend is None
assert rt.prepare_weights(params={"x": 1}, model_family="multimer") is None
fp = rt.fingerprint()
assert fp["backend"] == "cpu"
assert fp["api_version"] == 1
assert fp["core_api_version"] == 3
assert "sha256" in fp
assert "ariax_formers.plugins" not in sys.modules
assert not attempts, f"Forbidden eager heavy imports attempted: {attempts}"
loaded = sorted(k for k in sys.modules if k.split(".", 1)[0] in BLOCKED)
assert not loaded, f"Forbidden heavy modules loaded: {loaded}"
print(json.dumps({"ok": True}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=_isolated_env(),
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True


def test_tpu_top_level_exports_are_declared_and_lazy(monkeypatch: pytest.MonkeyPatch):
    from ariax_formers import af2, tpu

    expected = (
        "Af2ModelBindings",
        "af2_model_bindings",
        "compute_per_lane_tpu_hbm_gib",
        "get_tpu_hw",
        "is_tpu",
        "parse_tpu_complex_vmap_b",
        "set_af2_model_bindings",
        "tpu_ops",
        "tpu_runtime_policy_context",
        "tpu_triangle_attention_bhds",
        *REQUIRED_TPU_PUBLIC_SYMBOLS,
    )
    for name in expected:
        assert name in tpu.__all__, f"Missing {name} in tpu.__all__"
    for name in REQUIRED_TPU_PUBLIC_SYMBOLS:
        assert name in dir(tpu.tpu_ops), f"Missing {name} in tpu.tpu_ops"
        assert name in dir(af2.tpu_ops), f"Missing {name} in af2.tpu_ops"

    assert tpu.parse_tpu_complex_vmap_b("4") == 4
    prev = tpu.set_af2_model_bindings(tpu.Af2ModelBindings(prng="sentinel"))
    try:
        with tpu.af2_model_bindings(tpu.Af2ModelBindings(prng="inner")):
            assert tpu._af2_compat.load_prng() == "inner"
        assert tpu._af2_compat.load_prng() == "sentinel"
    finally:
        tpu.set_af2_model_bindings(prev)

    fake_pallas = types.ModuleType("ariax_formers.tpu._pallas_tpu")
    fake_pallas._get_tpu_hw = lambda: (128, 128, "v6e")
    fake_pallas._is_tpu = lambda: True
    fake_pallas.tpu_triangle_attention_bhds = object()
    fake_accel = types.ModuleType("ariax_formers.tpu._accel_tpu")
    fake_accel.tpu_runtime_policy_context = object()

    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._pallas_tpu", fake_pallas)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu._accel_tpu", fake_accel)
    for name in ("get_tpu_hw", "is_tpu", "tpu_runtime_policy_context", "tpu_triangle_attention_bhds"):
        tpu.__dict__.pop(name, None)

    assert tpu.get_tpu_hw is fake_pallas._get_tpu_hw
    assert tpu.is_tpu is fake_pallas._is_tpu
    assert tpu.tpu_triangle_attention_bhds is fake_pallas.tpu_triangle_attention_bhds
    assert tpu.tpu_runtime_policy_context is fake_accel.tpu_runtime_policy_context

    for name in ("get_tpu_hw", "is_tpu", "tpu_runtime_policy_context", "tpu_triangle_attention_bhds"):
        tpu.__dict__.pop(name, None)


def test_explicit_api_opt_out_backends_sitecustomize_and_plugins(monkeypatch: pytest.MonkeyPatch):
    from ariax_formers._hook import sitecustomize as sc
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.plugins import PatchResult
    from ariax_formers.plugins import _af2_common, bindcraft2 as bc2_plugin

    # 1. host_native_accel_detected honors __ariax_formers_explicit_api__ == 1 across all backends
    bc_root = types.ModuleType("bindcraft")
    bc_root.__ariax_formers_explicit_api__ = 1
    custom_root = types.ModuleType("custom_explicit_pkg")
    custom_root.__ariax_formers_explicit_api__ = 1
    monkeypatch.setitem(sys.modules, "bindcraft", bc_root)
    monkeypatch.setitem(sys.modules, "custom_explicit_pkg", custom_root)
    monkeypatch.delenv("AFM_FORCE_OVERRIDE", raising=False)
    for tool in ("bindcraft2", "custom_explicit_pkg"):
        for bname in ("cuda", "metal", "tpu", "auto"):
            detected, reason = afm_backends.host_native_accel_detected(tool, bname)
            assert (detected, reason) == (True, "explicit_api"), f"{tool}/{bname}: {(detected, reason)}"

    # AFM_FORCE_OVERRIDE=1 overrides host_native_accel_detected
    monkeypatch.setenv("AFM_FORCE_OVERRIDE", "1")
    assert afm_backends.host_native_accel_detected("bindcraft2", "cuda") == (False, "force_override")
    assert afm_backends.host_native_accel_detected("custom_explicit_pkg", "cuda") == (False, "force_override")
    monkeypatch.delenv("AFM_FORCE_OVERRIDE", raising=False)

    # 2. Generic Af2PatchPlugin opt-out
    class _DummyAf2(_af2_common.Af2PatchPlugin):
        name = "_h9_dummy_explicit"
        root_package = "_h9_explicit_pkg"

    dummy_root = types.ModuleType("_h9_explicit_pkg")
    dummy_root.__ariax_formers_explicit_api__ = 1
    monkeypatch.setitem(sys.modules, "_h9_explicit_pkg", dummy_root)
    res = _DummyAf2().patch()
    assert res.active is False and res.reason == "explicit_api"

    # 3. bindcraft2 loaded opt-out and allow_import=True order
    monkeypatch.delitem(sys.modules, "bindcraft", raising=False)
    monkeypatch.delitem(sys.modules, "bindcraft.af2", raising=False)
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None):
        if name == "bindcraft":
            sys.modules["bindcraft"] = bc_root
            return bc_root
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    res_bc = bc2_plugin.PLUGIN.patch(allow_import=True)
    assert res_bc.active is False and res_bc.reason == "explicit_api"
    monkeypatch.setattr(importlib, "import_module", real_import)

    # 4. sitecustomize lazy hook skips both find_spec and _on_loaded for explicit API packages
    called: list[str] = []

    class _SpyPlugin:
        active = False

        def patch(self, *, strict: bool = False):
            called.append("patch")
            return PatchResult("spy", active=True)

    finder = sc._AriaxAutoPatchFinder(
        triggers={"_h9_explicit_pkg.submod": [("spy", _SpyPlugin())]},
        strict=False,
    )
    assert finder.find_spec("_h9_explicit_pkg.submod", None) is None
    finder._on_loaded("_h9_explicit_pkg.submod")
    assert called == []


def test_af2_public_facade_helpers_and_namespaces(monkeypatch: pytest.MonkeyPatch):
    from ariax_formers import af2, metal, tpu
    from ariax_formers.core import cuda_env
    from ariax_formers.plugins import _af2_common, _slab_cache

    required = (
        "API_VERSION",
        "CORE_API_VERSION",
        "Af2ModelBindings",
        "Af2Runtime",
        "af2_model_bindings",
        "create_runtime",
        "current_trace_slabs",
        "device_ordinal",
        "extra_mask_proof",
        "get_metal_af2_backend",
        "get_tpu_af2_backend",
        "is_valid_extra_mask_proof",
        "metal_ops",
        "metal_requested",
        "pack_evo_stack_keys",
        "prepare_host_slabs",
        "prepare_pair_step_host_slabs",
        "release_external_tape_pool",
        "runtime_fingerprint",
        "set_af2_model_bindings",
        "slab_trace_scope",
        "tpu_ops",
        "tpu_requested",
        "valid_extra_mask_proof",
        "validate_extra_mask_proof",
    )
    for name in required:
        assert name in af2.__all__, f"Missing {name} in af2.__all__"
    assert af2.is_valid_extra_mask_proof is af2.valid_extra_mask_proof
    assert af2.validate_extra_mask_proof is af2.valid_extra_mask_proof
    assert af2.metal_ops is metal.metal_ops
    assert af2.tpu_ops is tpu.tpu_ops

    # Public cuda_env.preload_nvidia_pip_libs delegates to _preload_nvidia_pip_libs
    preloaded: list[bool] = []
    monkeypatch.setattr(cuda_env, "_preload_nvidia_pip_libs", lambda: preloaded.append(True))
    cuda_env.preload_nvidia_pip_libs()
    assert preloaded == [True]

    # Required Metal exports declared on both metal.__all__ and metal_ops
    for name in REQUIRED_METAL_PUBLIC_SYMBOLS:
        assert name in metal.__all__, f"Missing {name} in metal.__all__"
        assert name in dir(metal.metal_ops), f"Missing {name} in metal.metal_ops"
        assert name in dir(af2.metal_ops), f"Missing {name} in af2.metal_ops"

    # prepare_host_slabs returns (ok, slabs, pair_steps, extra_empty)
    class _FakeCudaBackend:
        name = "cuda"

        def supports_coarse_hooks(self):
            return True

        def is_native_enabled(self):
            return True

        def supports_precision(self, precision=None):
            return True, "ok"

        def supports_zero_copy_pair_step(self):
            return False

    fake_slabs = _slab_cache.PackedModelSlabs(evo="evo", arch_id=90, model_family="multimer")
    seen: dict[str, object] = {}

    def _fake_pack(params, **kw):
        seen["params"] = params
        seen.update(kw)
        return fake_slabs

    monkeypatch.setattr(_af2_common, "get_or_pack_model_slabs", _fake_pack)
    monkeypatch.setattr(_af2_common, "_backend_coarse", lambda b: True)
    monkeypatch.setattr(_af2_common, "_safe_is_native_enabled", lambda b: True)
    monkeypatch.setattr(_af2_common, "_tree_has_tracer", lambda t: False)
    ok, slabs_out, pair_steps, extra_empty = af2.prepare_host_slabs(
        {"a": 1},
        backend=_FakeCudaBackend(),
        precision="exact",
        strict=True,
    )
    assert ok is True
    assert slabs_out is fake_slabs
    assert pair_steps is None
    assert extra_empty is None
    assert seen["params"] == {"a": 1}
    assert seen["precision"] == "exact"
    assert seen["strict"] is True

    # slab_trace_scope binds slabs + TraceMeta and cleans up cleanly
    assert af2.current_trace_slabs("h9_scope") is None
    with af2.slab_trace_scope(
        fake_slabs,
        pair_steps="ps",
        extra_empty="ee",
        stopped_recycle=True,
        scope_key="h9_scope",
    ) as scoped:
        assert scoped is fake_slabs
        assert af2.current_trace_slabs("h9_scope") is fake_slabs
        meta = _af2_common._current_trace_meta()
        assert meta is not None
        assert meta.in_alphafold is True
        assert meta.pair_steps == "ps"
        assert meta.extra_mask_proven_empty == "ee"
        assert meta.in_stopped_recycle is True
    assert af2.current_trace_slabs("h9_scope") is None

    # slab_trace_scope(None) is a clean no-op
    with af2.slab_trace_scope(None) as scoped_none:
        assert scoped_none is None

    # Unknown attribute on LazyOpsNamespace raises AttributeError
    with pytest.raises(AttributeError):
        _ = af2.metal_ops.does_not_exist
    with pytest.raises(AttributeError):
        _ = af2.tpu_ops.does_not_exist


def test_af2_metal_and_tpu_ops_resolve_all_declared_symbols():
    from ariax_formers import af2, metal, tpu

    if importlib.util.find_spec("jax") is None:
        pytest.skip("requires JAX to import kernel op modules")
    for attr in sorted(set(dir(af2.metal_ops)) | set(REQUIRED_METAL_PUBLIC_SYMBOLS)):
        assert getattr(af2.metal_ops, attr) is not None, f"af2.metal_ops.{attr} is None"
        if attr in metal.__all__:
            assert getattr(metal, attr) is getattr(af2.metal_ops, attr)
    for attr in sorted(set(dir(af2.tpu_ops)) | set(REQUIRED_TPU_PUBLIC_SYMBOLS)):
        assert getattr(af2.tpu_ops, attr) is not None, f"af2.tpu_ops.{attr} is None"
        if attr in tpu.__all__:
            assert getattr(tpu, attr) is getattr(af2.tpu_ops, attr)


def test_af2_cuda_proof_keys_and_fingerprint_compiler_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    if importlib.util.find_spec("jax") is None:
        pytest.skip("requires JAX")
    from ariax_formers import af2
    from ariax_formers.jax import prng_pack, trunk_ops

    # Proof token issue/validate + aliases
    proof = af2.extra_mask_proof()
    assert af2.valid_extra_mask_proof(proof) is True
    assert af2.is_valid_extra_mask_proof(proof) is True
    assert af2.validate_extra_mask_proof(proof) is True
    assert af2.valid_extra_mask_proof(None) is False
    assert af2.valid_extra_mask_proof(object()) is False

    # pack_evo_stack_keys matches both af2 and prng_pack public export
    import jax

    assert prng_pack.pack_evo_stack_keys is prng_pack._pack_evo_stack_keys
    key = jax.random.PRNGKey(7)
    c1, mk1, pk1 = af2.pack_evo_stack_keys(key, 3, opm_first=True)
    c2, mk2, pk2 = prng_pack.pack_evo_stack_keys(key, 3, opm_first=True)
    assert bool((c1 == c2).all())
    assert bool((mk1 == mk2).all())
    assert bool((pk1 == pk2).all())

    # release_external_tape_pool resolves directly
    assert af2.release_external_tape_pool is trunk_ops.release_external_tape_pool
    assert af2.device_ordinal(types.SimpleNamespace(local_hardware_id=3)) == 3

    # Fingerprint includes driver_runtime, metal_lowercache, and hashed compiler settings
    class _FakeCudaBackend:
        name = "cuda"

        def describe_hardware(self):
            return {
                "capabilities": {"arch_id": 90},
                "device_kind": "NVIDIA H100",
                "supported_precisions": ("exact",),
            }

    fake_dev = types.SimpleNamespace(
        local_hardware_id=1,
        client=types.SimpleNamespace(platform_version="cuda 12.6"),
    )
    core_so = tmp_path / "core.so.3"
    ffi_so = tmp_path / "ffi.so"
    core_so.write_bytes(b"core-v1")
    ffi_so.write_bytes(b"ffi-v1")
    monkeypatch.setenv("AFM_CORE_SO", str(core_so))
    monkeypatch.setenv("AFM_JAX_FFI_SO", str(ffi_so))
    monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: fake_dev)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)

    rt = af2.Af2Runtime(_FakeCudaBackend(), "exact")
    fp1 = rt.fingerprint()
    assert fp1["backend"] == "cuda"
    assert fp1["arch"] == "sm90a"
    assert fp1["driver_runtime"] == "cuda 12.6"
    assert fp1["core_sha256"] == hashlib.sha256(b"core-v1").hexdigest()
    assert fp1["jax_ffi_sha256"] == hashlib.sha256(b"ffi-v1").hexdigest()

    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=true /secret/local/path")
    fp2 = rt.fingerprint()
    assert fp2["sha256"] != fp1["sha256"]
    assert "/secret/local/path" not in json.dumps(fp2)
    assert fp2["compiler"]["XLA_FLAGS_sha256"] == hashlib.sha256(
        b"--xla_gpu_deterministic_ops=true /secret/local/path"
    ).hexdigest()

    ffi_so.write_bytes(b"ffi-v2")
    fp3 = rt.fingerprint()
    assert fp3["sha256"] != fp2["sha256"]


def test_metal_infer_stack_num_blocks_and_auto_pack(monkeypatch: pytest.MonkeyPatch):
    if importlib.util.find_spec("jax") is None:
        pytest.skip("requires JAX")
    import numpy as np

    from ariax_formers import af2, metal
    from ariax_formers.metal import _metal_template_stack, _metal_trunk

    nested = {
        "alphafold": {
            "alphafold_iteration": {
                "evoformer": {
                    "evoformer_iteration": {"m": {"w": np.zeros((12, 4))}},
                    "extra_msa_stack": {"m": {"w": np.zeros((6, 4))}},
                    "template_embedding": {
                        "single_template_embedding": {
                            "template_embedding_iteration": {"m": {"w": np.zeros((3, 4))}}
                        }
                    },
                }
            }
        }
    }
    assert metal.infer_stack_num_blocks(nested, prefix=_metal_trunk.DEFAULT_EVO_PREFIX) == 12
    assert af2.metal_ops.infer_stack_num_blocks(nested, prefix=_metal_trunk.DEFAULT_EXTRA_MSA_PREFIX) == 6
    assert metal.infer_stack_num_blocks(nested, prefix=_metal_template_stack.DEFAULT_TMPL_PREFIX) == 3

    seen_blocks: list[tuple[str, int]] = []
    monkeypatch.setattr(
        _metal_trunk,
        "pack_evoformer_weights",
        lambda p, **kw: seen_blocks.append(("evo", kw["num_blocks"])) or "evo_slab",
    )
    monkeypatch.setattr(
        _metal_trunk,
        "pack_extra_msa_weights",
        lambda p, **kw: seen_blocks.append(("extra", kw["num_blocks"])) or "extra_slab",
    )
    monkeypatch.setattr(
        _metal_template_stack,
        "pack_template_stack_weights",
        lambda p, **kw: seen_blocks.append(("tmpl", kw["num_blocks"])) or "tmpl_slab",
    )
    be = metal.get_metal_af2_backend()
    assert be.pack_evo_slab(nested) == "evo_slab"
    assert be.pack_extra_slab(nested) == "extra_slab"
    assert be.pack_tmpl_slab(nested) == "tmpl_slab"
    assert seen_blocks == [("evo", 12), ("extra", 6), ("tmpl", 3)]


def test_minimal_compat_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from ariax_formers.core import cuda_env, env as afm_env
    from ariax_formers.jax import batch_runner, build as jax_build
    from ariax_formers.metal import _apple
    from ariax_formers.tpu import _af2_compat

    # e03c604: TC2_FAST_KERNELS alias precedence
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_FAST_KERNELS", raising=False)
    monkeypatch.setenv("TC2_FAST_KERNELS", "0")
    monkeypatch.setenv("BC2_FAST_KERNELS", "1")
    with cuda_env.fast_kernels_context(None):
        assert cuda_env.fast_kernels_enabled() is False
        monkeypatch.setenv("AFM_FAST_KERNELS", "1")
        assert cuda_env.fast_kernels_enabled() is True

    # core/env canonical_name
    assert afm_env.canonical_name("BC2_CUDA_FOLDJET_CMDBUF") == "AFM_CMDBUF"
    assert afm_env.canonical_name("TC2_TRUNK_FP8_TAPE") == "AFM_FP8_TAPE"
    assert afm_env.canonical_name("METALJAX_FOO") == "AFM_METAL_FOO"

    # e03c604: build_worker_env writes both AFM_* and BC2_CUDA_*
    plan = batch_runner.BatchExecutionPlan(
        batch_size=1,
        mode="single",
        tape_tier=2,
        cmdbuf=False,
        seq_len=128,
        padded_len=128,
        arch_id=90,
        total_vram_gib=80.0,
        free_vram_gib=80.0,
        est_worker_vram_gib=0.0,
        est_total_vram_gib=0.0,
        headroom_gib=0.0,
        mem_fraction_per_worker=1.0,
        pinned_mem_limit_mib=0,
        fallback_to_b1=False,
        feasible=True,
        reason="test",
    )
    wenv = batch_runner.build_worker_env(plan, base_env={})
    assert wenv["AFM_CMDBUF"] == wenv["BC2_CUDA_FOLDJET_CMDBUF"] == "0"
    assert wenv["AFM_TAPE_TIER"] == wenv["BC2_CUDA_NATIVE_TRUNK_TAPE_TIER"] == "2"
    assert wenv["AFM_NATIVE_TRUNK"] == wenv["BC2_CUDA_NATIVE_TRUNK"] == "1"

    # 7d8886f: prebuilt_trunk_libs validates paired env vars and wheel manifest SHA-256
    core_so = tmp_path / "libariax_formers_core_sm90a.so.3"
    ffi_so = tmp_path / "libariax_formers_jax_ffi.so"
    core_so.write_bytes(b"core-bin")
    ffi_so.write_bytes(b"ffi-bin")
    manifest = {
        "schema": "ariax_formers.wheel_manifest.v1",
        "arches": ["sm90a"],
        "binaries": [
            {
                "kind": "core",
                "arch_tag": "sm90a",
                "filename": core_so.name,
                "expected_soname": core_so.name,
                "sha256": hashlib.sha256(b"core-bin").hexdigest(),
            },
            {
                "kind": "jax_ffi",
                "arch_tag": "sm90a",
                "filename": ffi_so.name,
                "expected_soname": ffi_so.name,
                "sha256": hashlib.sha256(b"ffi-bin").hexdigest(),
                "audit": {"needed": [core_so.name]},
            },
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.delenv("AFM_CORE_SO", raising=False)
    monkeypatch.delenv("AFM_JAX_FFI_SO", raising=False)
    monkeypatch.setattr(jax_build, "_PACKAGED_LIB_DIR", tmp_path)
    assert jax_build.prebuilt_trunk_libs("sm90a") == (core_so, ffi_so)
    arch_tag, digest = jax_build.compute_expected_core_digest((9, 0))
    assert arch_tag == "sm90a" and len(digest) == 16 and all(c in "0123456789abcdef" for c in digest)

    monkeypatch.setenv("AFM_CORE_SO", str(core_so))
    with pytest.raises(ValueError, match="together"):
        jax_build.prebuilt_trunk_libs("sm90a")
    monkeypatch.delenv("AFM_CORE_SO", raising=False)

    # 7d8886f: build_planner_library cc==(0,0) fallback when csrc missing
    monkeypatch.setattr(jax_build, "_afm_find_csrc_root", lambda: None)
    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (0, 0))
    monkeypatch.setattr(jax_build, "_find_host_cxx", lambda: (_ for _ in ()).throw(AssertionError("no cxx")))
    assert jax_build.build_planner_library() == core_so

    # 7d8886f: CPU default_device overrides fake Metal/CUDA backend
    fake_jax = types.SimpleNamespace(
        config=types.SimpleNamespace(jax_default_device=types.SimpleNamespace(platform="cpu")),
        default_backend=lambda: "metal",
        devices=lambda *a, **kw: [
            types.SimpleNamespace(platform="metal", device_kind="Apple M4", compute_capability=None, client=None)
        ],
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    assert _apple.is_metal_device_active() is False
    fake_jax.default_backend = lambda: "gpu"
    fake_jax.devices = lambda *a, **kw: [
        types.SimpleNamespace(platform="cuda", device_kind="NVIDIA H100", compute_capability=(9, 0), client=None)
    ]
    assert cuda_env.is_cuda_backend() is False

    # 936b328 + 7d8886f: _af2_compat loaded-package preference & loaded bindcraft.af.accel.attend fallback
    prev_bindings = _af2_compat.set_af2_model_bindings(None)
    try:
        fake_bc_mod = types.ModuleType("bindcraft.af.alphafold.model.co_mod")
        fake_af_mod = types.ModuleType("alphafold.model.co_mod")
        monkeypatch.setitem(sys.modules, "bindcraft.af.alphafold.model.co_mod", fake_bc_mod)
        monkeypatch.setitem(sys.modules, "alphafold.model.co_mod", fake_af_mod)
        assert _af2_compat._import_af2_module("co_mod") is fake_bc_mod

        monkeypatch.delitem(sys.modules, "bindcraft.af.alphafold.model.co_mod", raising=False)
        fake_bc_accel = types.ModuleType("bindcraft.af.accel")
        fake_bc_accel.attend = lambda x: ("bc_attend", x)
        monkeypatch.setitem(sys.modules, "bindcraft.af.accel", fake_bc_accel)
        monkeypatch.setattr(_af2_compat, "_import_af2_module", lambda subpath, owner_module=None: None)
        assert _af2_compat.accel.attend(42) == ("bc_attend", 42)
    finally:
        _af2_compat.set_af2_model_bindings(prev_bindings)


def test_metal_no_grad_avoids_grad_tape_and_jax_compat_checks(monkeypatch: pytest.MonkeyPatch):
    if importlib.util.find_spec("jax") is None:
        pytest.skip("requires JAX")
    from ariax_formers.core import env as afm_env
    from ariax_formers.jax import prng_pack, trunk_ops
    from ariax_formers.metal import _metal_trunk, backend as metal_backend

    # e03c604: AFM_DISABLE disables gpu_threefry_enabled()
    monkeypatch.setenv("AFM_DISABLE", "1")
    monkeypatch.setenv("AFM_GPU_THREEFRY", "1")
    assert prng_pack.gpu_threefry_enabled() is False
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_GPU_THREEFRY", raising=False)

    # e03c604: Metal evo_trunk(require_grad=False) avoids grad tape
    be = metal_backend.get_metal_af2_backend()
    calls: list[str] = []
    monkeypatch.setattr(be, "is_eligible", lambda *a, **kw: True)
    monkeypatch.setattr(_metal_trunk, "metal_evo_trunk_grad", lambda *a, **kw: calls.append("grad"))
    monkeypatch.setattr(_metal_trunk, "metal_evo_trunk_t0", lambda *a, **kw: calls.append("t0"))
    monkeypatch.setattr(_metal_trunk, "metal_evo_trunk_t0_fwd", lambda *a, **kw: calls.append("t0_fwd"))

    args = (None, None, None, None, None, None, None, False)
    be.evo_trunk(*args, require_grad=False, caps=0x8000)
    be.evo_trunk(*args, require_grad=False, caps=0x4000)
    be.evo_trunk(*args, require_grad=True, caps=0x8000)
    assert calls == ["t0", "t0_fwd", "grad"]

    # 936b328 + 7d8886f: native_trunk_env_signature tracks AFM_* & TC2_CUDA_MONOMER_* keys
    for key in (
        "AFM_MONOMER_NATIVE_TRUNK",
        "AFM_MONOMER_NATIVE_TRUNK_MIN_L",
        "AFM_EXTRA_TAPE_TIER",
        "AFM_GPU_THREEFRY",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L",
    ):
        monkeypatch.delenv(key, raising=False)
    base = trunk_ops.native_trunk_env_signature()
    for key, val in (
        ("AFM_MONOMER_NATIVE_TRUNK", "1"),
        ("AFM_MONOMER_NATIVE_TRUNK_MIN_L", "64"),
        ("AFM_EXTRA_TAPE_TIER", "2"),
        ("AFM_GPU_THREEFRY", "0"),
        ("TC2_CUDA_MONOMER_NATIVE_TRUNK", "1"),
        ("TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L", "32"),
    ):
        monkeypatch.setenv(key, val)
        assert trunk_ops.native_trunk_env_signature() != base
        monkeypatch.delenv(key, raising=False)

    # cd0eda4: _resolve_arch_id_opt uses arch_flags(cc)[0]
    assert trunk_ops._resolve_arch_id_opt(None, (9, 0)) == 90
    assert trunk_ops._resolve_arch_id_opt(None, (12, 0)) == 120
    assert trunk_ops._resolve_arch_id_opt(None, (8, 9)) == 89
    assert afm_env.package_uses_explicit_api("nonexistent_pkg_xyz") is False
