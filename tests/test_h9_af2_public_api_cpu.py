# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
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
    import ariax_formers.jax as afm_jax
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
    assert afm_env.canonical_name("AFM_CMDBUF") == "AFM_CMDBUF"
    assert afm_env.canonical_name("TC2_TRUNK_FP8_TAPE") == "AFM_FP8_TAPE"
    assert afm_env.canonical_name("METALJAX_FOO") == "AFM_METAL_FOO"

    # e03c604: build_worker_env writes AFM_CMDBUF (without retired FoldJet alias) and legacy non-FoldJet aliases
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
    assert wenv["AFM_CMDBUF"] == "0"
    assert "BC2_CUDA_FOLDJET_CMDBUF" not in wenv
    assert wenv["AFM_TAPE_TIER"] == wenv["BC2_CUDA_NATIVE_TRUNK_TAPE_TIER"] == "2"
    assert wenv["AFM_NATIVE_TRUNK"] == wenv["BC2_CUDA_NATIVE_TRUNK"] == "1"

    # Regression: prng_pack honors AFM_CMDBUF=0 and AFM_CMDBUF=off via core.env.cmdbuf_enabled()
    # (and ignores the retired BC2_CUDA_FOLDJET_CMDBUF env var).
    class _FakeCustomVjp:
        def __init__(self, fn):
            self._fn = fn

        def defvjp(self, *_args, **_kwargs):
            return self._fn

        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    fake_jax = types.ModuleType("jax")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.where = lambda cond, a, b: a if cond else b
    fake_jax.numpy = fake_jnp
    fake_jax.custom_vjp = lambda fn, **_kw: _FakeCustomVjp(fn)
    fake_jax.tree_util = types.SimpleNamespace(register_pytree_node_class=lambda cls: cls)
    fake_jax.Array = object
    seen_cmdbuf: list[bool] = []

    def _fake_ensure(*, cmdbuf: bool = True, **_kw):
        seen_cmdbuf.append(bool(cmdbuf))
        raise RuntimeError("stop-after-cmdbuf-capture")

    fake_trunk_ops = types.ModuleType("ariax_formers.jax.trunk_ops")
    fake_trunk_ops.ensure_trunk_registered = _fake_ensure
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    # The AF2 harness may have already bound both submodules on the package.
    monkeypatch.setitem(sys.modules, "ariax_formers.jax.trunk_ops", fake_trunk_ops)
    monkeypatch.setattr(afm_jax, "trunk_ops", fake_trunk_ops, raising=False)
    monkeypatch.delitem(sys.modules, "ariax_formers.jax.prng_pack", raising=False)
    monkeypatch.delattr(afm_jax, "prng_pack", raising=False)
    try:
        from ariax_formers.jax import prng_pack

        monkeypatch.setattr(prng_pack, "gpu_threefry_enabled", lambda: True)
        monkeypatch.setattr(prng_pack, "_key_is_threefry2x32", lambda _k: True)
        for raw_val, legacy_val, expected in (("0", "1", False), ("off", "1", False), ("1", "0", True)):
            monkeypatch.setenv("AFM_CMDBUF", raw_val)
            monkeypatch.setenv("BC2_CUDA_FOLDJET_CMDBUF", legacy_val)
            seen_cmdbuf.clear()
            with pytest.raises(RuntimeError, match="stop-after-cmdbuf-capture"):
                prng_pack.pack_pass_dropouts(
                    object(),
                    L=8,
                    use_dropout=False,
                    num_main_blocks=1,
                    num_extra_blocks=1,
                    num_tmpl_blocks=0,
                    num_templates=0,
                    num_sm_layers=0,
                    msa_row_rate=0.0,
                    pair_rate=0.0,
                    sm_rate=0.0,
                )
            assert seen_cmdbuf == [expected], f"AFM_CMDBUF={raw_val!r} legacy={legacy_val!r} -> {seen_cmdbuf}"
    finally:
        sys.modules.pop("ariax_formers.jax.prng_pack", None)
        vars(afm_jax).pop("prng_pack", None)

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

    # 7d8886f: build_planner_library cc==(0,0) fallback when csrc missing, plus partial wheel _csrc
    monkeypatch.setattr(jax_build, "_afm_find_csrc_root", lambda: None)
    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (0, 0))
    monkeypatch.setattr(jax_build, "_find_host_cxx", lambda: (_ for _ in ()).throw(AssertionError("no cxx")))
    assert jax_build.build_planner_library() == core_so

    # Wheel bundles partial _csrc (torch_ext + core/abi only, no tc2_tape_planner.cpp):
    # build_planner_library must still reuse verified prebuilt core on both GPU and CPU without g++.
    partial_csrc = tmp_path / "partial_csrc"
    (partial_csrc / "core" / "abi").mkdir(parents=True)
    monkeypatch.setattr(jax_build, "_afm_find_csrc_root", lambda: partial_csrc)
    monkeypatch.setattr(jax_build, "_afm_csrc_root", lambda: partial_csrc)
    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (9, 0))
    assert jax_build.build_planner_library() == core_so
    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (0, 0))
    assert jax_build.build_planner_library() == core_so

    # Tampered packaged core must fail SHA-256 verification and refuse to dlopen.
    bad_manifest = dict(manifest, binaries=[{**manifest["binaries"][0], "sha256": "0" * 64}])
    (tmp_path / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Host tape planner source not found"):
        jax_build.build_planner_library()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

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


def test_strict_eager_mark_applied_and_colabdesign_prev_fn_hook(
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression: strict eager activate marks lazy finder applied, and ColabDesign
    _get_model wraps optional prev_fn with host slabs + in_stopped_recycle=True."""
    import ariax_formers as afm
    from ariax_formers import plugins as afm_plugins
    from ariax_formers._hook import sitecustomize as sc
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.plugins import _af2_common, _slab_cache

    finder = sc._AriaxAutoPatchFinder(
        triggers={"colabdesign.af.alphafold.model.modules": [("colabdesign", object())]},
        strict=True,
    )
    monkeypatch.setattr(sc, "install_lazy_hooks", lambda **_kw: finder)
    monkeypatch.setattr(sc, "add_plugin_listener", lambda _cb: None)
    monkeypatch.setattr(sc, "remove_plugin_listener", lambda _cb: None)
    monkeypatch.setattr(afm_backends, "is_plugin_eligible_for_backend", lambda *_a, **_kw: (True, "ok"))
    monkeypatch.setattr(afm_backends, "backend_supports_precision", lambda *_a, **_kw: (True, "ok"))
    monkeypatch.setattr(
        afm_plugins,
        "patch_target",
        lambda name, **_kw: afm_plugins.PatchResult(name, active=True, reason="ok"),
    )
    afm.activate(targets=("colabdesign",), strict=True)
    try:
        assert "colabdesign" in finder._applied
    finally:
        afm.deactivate()

    observed: list[dict[str, object]] = []

    def _rec(kind: str):
        def _fn(params, model_params, inputs, key):
            meta = _af2_common._meta_stack()[-1] if _af2_common._meta_stack() else None
            observed.append({
                "kind": kind,
                "stopped": _af2_common._in_stopped_recycle(),
                "slabs": _af2_common.current_trace_slabs(),
                "extra_empty": getattr(meta, "extra_mask_proven_empty", None),
            })
            return {"kind": kind}
        return _fn

    class _FakeJit:
        def __init__(self, fn):
            self.__wrapped__ = fn
            self._fn = fn

        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    fake_jax = types.ModuleType("jax")
    fake_jax.jit = lambda fn: _FakeJit(fn)
    fake_jax.value_and_grad = lambda fn, **kw: fn
    fake_jax.tree_util = types.SimpleNamespace(register_pytree_node=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    class _FakeBackend:
        name = "cuda"
        supports_coarse_hooks = lambda self: True
        is_native_enabled = lambda self: True
        supports_precision = lambda self, precision=None: (True, "ok")
        supports_zero_copy_pair_step = lambda self: True

    fake_slabs = _slab_cache.PackedModelSlabs(evo="evo_slab", arch_id=89, model_family="multimer")
    monkeypatch.setattr(_af2_common, "default_af2_backend", lambda: _FakeBackend())
    monkeypatch.setattr(_af2_common, "_backend_coarse", lambda _b: True)
    monkeypatch.setattr(_af2_common.afm_backends, "backend_supports_precision", lambda _b: (True, "ok"))
    monkeypatch.setattr(_af2_common, "_prepack_colabdesign_model_params", lambda *a, **kw: None)
    monkeypatch.setattr(_af2_common, "_tree_has_tracer", lambda *a, **kw: False)
    monkeypatch.setattr(_af2_common, "get_or_pack_model_slabs", lambda *a, **kw: fake_slabs)
    monkeypatch.setattr(_af2_common, "_detect_host_extra_mask_empty", lambda *a, **kw: True)
    monkeypatch.setattr(_af2_common, "_wrap_extra_empty_for_jit", lambda v: v)

    hooked = _af2_common._wrap_colabdesign_get_model(
        lambda self, cfg, *a, **kw: {"fn": _FakeJit(_rec("full")), "grad_fn": _FakeJit(_rec("full")), "prev_fn": _FakeJit(_rec("prev"))},
        plugin_name="colabdesign",
        strict=True,
    )
    res = hooked(object(), types.SimpleNamespace(model=types.SimpleNamespace(global_config=None)))
    assert res["prev_fn"]({"seq": 1}, {"w": 1}, {"extra_msa_mask": 0}, 0) == {"kind": "prev"}
    assert res["fn"]({"seq": 1}, {"w": 1}, {"extra_msa_mask": 0}, 0) == {"kind": "full"}
    assert observed == [
        {"kind": "prev", "stopped": True, "slabs": fake_slabs, "extra_empty": True},
        {"kind": "full", "stopped": False, "slabs": fake_slabs, "extra_empty": True},
    ]


def test_trunk_ops_wheel_avail_cmdbuf_narrow_and_slab_slicing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    """Regression: prebuilt wheel bypasses nvcc probe, slab slicing handles exact &
    concrete +256B padded slabs while rejecting padded tracers, and _CMDBUF_UNSUPPORTED
    only catches custom-call trait errors."""
    import numpy as np

    class _FakeTracer:
        def __init__(self, arr):
            self._arr = arr
            self.ndim = arr.ndim
            self.dtype = arr.dtype
            self.size = arr.size
            self.shape = arr.shape

        def __getitem__(self, sl):
            return self._arr[sl]

    class _PaddedBuffer(np.ndarray):
        # Use a real array for lax.slice_in_dim with a deterministic 128-byte offset.
        def unsafe_buffer_pointer(self):
            return 0x100080

    stubbed_jax = importlib.util.find_spec("jax") is None
    if stubbed_jax:
        fake_jax = types.ModuleType("jax")
        fake_jax.ffi = types.SimpleNamespace(
            ffi_call=lambda *a, **kw: None,
            pycapsule=lambda fn: fn,
            register_ffi_target=lambda *a, **kw: None,
        )
        fake_jax.numpy = np
        fake_jax.Array = np.ndarray
        fake_jax.jit = lambda fn, **_kw: fn
        fake_jax.custom_vjp = lambda fn, **_kw: types.SimpleNamespace(defvjp=lambda _f, _b: fn)
        fake_jax.tree_util = types.SimpleNamespace(
            register_pytree_node_class=lambda cls: cls,
            register_pytree_node=lambda *a, **kw: None,
        )
        fake_jax.core = types.SimpleNamespace(Tracer=_FakeTracer, trace_ctx=types.SimpleNamespace(trace=None))
        fake_jax.lax = types.SimpleNamespace(slice_in_dim=lambda x, s, e: x[s:e])
        fake_jax.config = types.SimpleNamespace(jax_default_device=None)
        fake_jax.default_backend = lambda: "cpu"
        fake_jax.devices = lambda *_a, **_kw: []
        fake_jaxlib = types.ModuleType("jaxlib")
        fake_jaxlib.xla_client = types.SimpleNamespace(
            CustomCallTargetTraits=types.SimpleNamespace(COMMAND_BUFFER_COMPATIBLE=1)
        )
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        monkeypatch.setitem(sys.modules, "jax.ffi", fake_jax.ffi)
        monkeypatch.setitem(sys.modules, "jax.numpy", np)
        monkeypatch.setitem(sys.modules, "jaxlib", fake_jaxlib)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.trunk_ops", raising=False)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.prng_pack", raising=False)

    from ariax_formers.jax import build as trunk_build, trunk_ops

    try:
        monkeypatch.setattr(trunk_build, "_find_nvcc", lambda: None)
        monkeypatch.setattr(trunk_build, "prebuilt_trunk_libs", lambda arch: None)
        trunk_ops._NVCC_AVAIL_CACHE.clear()
        assert trunk_ops._trunk_build_available("sm89") is False
        monkeypatch.setattr(trunk_build, "prebuilt_trunk_libs", lambda arch: (tmp_path / "c.so", tmp_path / "f.so"))
        assert trunk_ops._trunk_build_available("sm89") is True

        nb, aid = 2, 89
        data_off = trunk_ops._wl_data_offset(nb)
        blk_bytes = trunk_ops._wl_block_bytes(aid)
        expected = data_off + nb * blk_bytes
        exact = np.arange(expected, dtype=np.uint8)
        sliced_exact = trunk_ops.slice_evo_slab_blocks(exact, nb, arch_id=aid)
        assert sliced_exact.shape == (nb, blk_bytes)
        assert np.array_equal(sliced_exact.reshape(-1), exact[data_off:])

        padded = np.zeros(expected + trunk_ops._XLA_ALIGN_PAD_BYTES, dtype=np.uint8)
        padded[128 : 128 + expected] = exact
        sliced_pad = trunk_ops.slice_evo_slab_blocks(padded.view(_PaddedBuffer), nb, arch_id=aid)
        assert sliced_pad.shape == (nb, blk_bytes)
        assert np.array_equal(sliced_pad.reshape(-1), exact[data_off:])

        with pytest.raises(ValueError, match="padded traced"):
            if stubbed_jax:
                trunk_ops.slice_evo_slab_blocks(_FakeTracer(padded), nb, arch_id=aid)
            else:
                trunk_ops.jax.make_jaxpr(lambda x: trunk_ops.slice_evo_slab_blocks(x, nb, arch_id=aid))(padded)
        with pytest.raises(ValueError, match="mismatch"):
            trunk_ops.slice_evo_slab_blocks(np.zeros(expected + 16, dtype=np.uint8), nb, arch_id=aid)

        # Narrow _CMDBUF_UNSUPPORTED: traits error degrades, unrelated unimplemented error propagates.
        key = ("sm89", 0)
        dummy_ffi = types.SimpleNamespace(**{sym: object() for _, sym in trunk_ops._PAIR_TARGETS})
        dummy_lib = types.SimpleNamespace(tc2_trunk_warmup=lambda: trunk_build.TC2_OK)
        monkeypatch.setattr(trunk_ops, "_active_cc_and_ordinal", lambda cc, dev: ((8, 9), 0, "sm89"))
        monkeypatch.setattr(trunk_ops, "_gpu_device_for_ordinal", lambda _d: None)
        monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "cpu")
        monkeypatch.setitem(trunk_ops._LIBS, key, dummy_lib)
        monkeypatch.setitem(trunk_ops._FFI_LIBS, key, dummy_ffi)
        monkeypatch.setitem(trunk_ops._SO_PATHS, key, tmp_path / "f.so")
        monkeypatch.setattr(trunk_ops, "_WARMED", {key})
        monkeypatch.setattr(trunk_ops, "_CAPTURE_READY", set())
        monkeypatch.setattr(trunk_ops, "_CPU_MOCK_CMD_READY", set())
        monkeypatch.setattr(trunk_ops, "_CMDBUF_UNSUPPORTED", set())

        def _raise_unrelated(*_a, **_kw):
            raise RuntimeError("UNIMPLEMENTED: unrelated kernel failure")

        # Dummy FFI symbols have no native pointer to wrap in a PyCapsule.
        monkeypatch.setattr(trunk_ops.jax.ffi, "pycapsule", lambda fn: fn)
        monkeypatch.setattr(trunk_ops.jax.ffi, "register_ffi_target", _raise_unrelated)
        with pytest.raises(RuntimeError, match="unrelated kernel failure"):
            trunk_ops.ensure_trunk_registered(cc=(8, 9), device_ordinal=0, cmdbuf=True)

        def _raise_traits(*_a, **_kw):
            raise RuntimeError("UNIMPLEMENTED: Custom call traits are not supported")

        monkeypatch.setattr(trunk_ops.jax.ffi, "register_ffi_target", _raise_traits)
        trunk_ops.ensure_trunk_registered(cc=(8, 9), device_ordinal=0, cmdbuf=True)
        assert key in trunk_ops._CMDBUF_UNSUPPORTED
        assert not trunk_ops._target_name("tc2_trunk_evo_fwd", arch_tag="sm89", dev_ord=0, cmdbuf=True).endswith("_cmd")
    finally:
        if stubbed_jax:
            sys.modules.pop("ariax_formers.jax.trunk_ops", None)
            sys.modules.pop("ariax_formers.jax.prng_pack", None)


def test_freebindcraft_functions_explicit_api_yield_and_cuda_compat(
    monkeypatch: pytest.MonkeyPatch,
):
    """FreeBindCraft v3.0+ (functions.__ariax_formers_explicit_api__ = 1) yields cleanly
    in .pth autoloader and Metal/TPU ColabDesign hooks while keeping CUDA ColabDesign intact."""
    from ariax_formers._hook import sitecustomize as sc
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.plugins import _af2_common

    monkeypatch.delenv("AFM_FORCE_OVERRIDE", raising=False)
    monkeypatch.delitem(sys.modules, "functions", raising=False)
    monkeypatch.delitem(sys.modules, "colabdesign", raising=False)
    monkeypatch.delitem(sys.modules, "custom_design", raising=False)

    # 1. Absent or falsy host package flag -> no yield.
    assert sc._package_uses_explicit_api("colabdesign.af.model") is False
    assert sc._package_uses_explicit_api("custom_design.colabdesign.af.model") is False
    assert afm_backends.host_native_accel_detected("colabdesign", "metal") == (False, "none")
    assert afm_backends.host_native_accel_detected("colabdesign", "tpu") == (False, "none")
    assert afm_backends.host_native_accel_detected("colabdesign", "cuda") == (False, "none")

    functions_mod = types.ModuleType("functions")
    functions_mod.__ariax_formers_explicit_api__ = 0
    monkeypatch.setitem(sys.modules, "functions", functions_mod)
    assert sc._package_uses_explicit_api("colabdesign.af.model") is False
    assert sc._package_uses_explicit_api("custom_design.colabdesign.af.model") is False
    assert afm_backends.host_native_accel_detected("colabdesign", "metal") == (False, "none")
    assert afm_backends.host_native_accel_detected("colabdesign", "tpu") == (False, "none")

    # 2. Truthy functions.__ariax_formers_explicit_api__ = 1 -> sitecustomize yields for both
    #    colabdesign and custom_design roots.
    functions_mod.__ariax_formers_explicit_api__ = 1
    assert sc._package_uses_explicit_api("colabdesign.af.model") is True
    assert sc._package_uses_explicit_api("custom_design.colabdesign.af.model") is True

    # 3. host_native_accel_detected yields on metal & tpu and respects AFM_FORCE_OVERRIDE=1.
    assert afm_backends.host_native_accel_detected("colabdesign", "metal") == (True, "explicit_api")
    assert afm_backends.host_native_accel_detected("colabdesign", "tpu") == (True, "explicit_api")

    # 4. CUDA MUST stay (False, "none") so FreeBindCraft's explicit CUDA ColabDesignPlugin.patch() works.
    assert afm_backends.host_native_accel_detected("colabdesign", "cuda") == (False, "none")

    monkeypatch.setenv("AFM_FORCE_OVERRIDE", "1")
    assert afm_backends.host_native_accel_detected("colabdesign", "metal") == (False, "force_override")
    assert afm_backends.host_native_accel_detected("colabdesign", "tpu") == (False, "force_override")
    monkeypatch.delenv("AFM_FORCE_OVERRIDE", raising=False)

    # 5. _wrap_colabdesign_get_model passes through untouched when host_native_accel_detected yields on metal.
    class _FakeMetalBackend:
        name = "metal"

    class _FakeJit:
        def __init__(self, fn):
            self.__wrapped__ = fn
            self._fn = fn

        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    orig_fn_obj = _FakeJit(lambda *a, **kw: "orig_fn")
    orig_grad_obj = _FakeJit(lambda *a, **kw: "orig_grad")
    orig_prev_obj = _FakeJit(lambda *a, **kw: "orig_prev")
    orig_res = {"fn": orig_fn_obj, "grad_fn": orig_grad_obj, "prev_fn": orig_prev_obj}

    prepack_calls: list[bool] = []
    subbatch_calls: list[bool] = []
    monkeypatch.setattr(_af2_common, "default_af2_backend", lambda: _FakeMetalBackend())
    monkeypatch.setattr(_af2_common, "_backend_coarse", lambda _b: True)
    monkeypatch.setattr(
        _af2_common,
        "_prepack_colabdesign_model_params",
        lambda *a, **kw: prepack_calls.append(True),
    )
    monkeypatch.setattr(
        _af2_common,
        "_set_subbatch_size",
        lambda *a, **kw: (subbatch_calls.append(True), (False, None))[1],
    )

    gc = {"subbatch_size": 4}
    cfg = types.SimpleNamespace(model=types.SimpleNamespace(global_config=gc))
    hooked = _af2_common._wrap_colabdesign_get_model(
        lambda self, cfg, *a, **kw: orig_res,
        plugin_name="colabdesign",
        strict=True,
    )
    out = hooked(types.SimpleNamespace(_lengths=(100,)), cfg)
    assert out is orig_res
    assert out["fn"] is orig_fn_obj
    assert out["grad_fn"] is orig_grad_obj
    assert out["prev_fn"] is orig_prev_obj
    assert gc["subbatch_size"] == 4
    assert prepack_calls == []
    assert subbatch_calls == []


def test_explicit_api_targets_marker_suppresses_wrapped_package_autoload(
    monkeypatch: pytest.MonkeyPatch,
):
    """Any wrapper package setting __ariax_formers_explicit_api_targets__ suppresses
    .pth autoloading for those external target roots without hardcoding package names."""
    from ariax_formers._hook import sitecustomize as sc

    monkeypatch.delitem(sys.modules, "functions", raising=False)
    monkeypatch.delitem(sys.modules, "boltz", raising=False)
    monkeypatch.delitem(sys.modules, "protenix", raising=False)

    wrapper_mod = types.ModuleType("my_custom_pipeline")
    wrapper_mod.__ariax_formers_explicit_api__ = 1
    wrapper_mod.__ariax_formers_explicit_api_targets__ = ("boltz", "colabdesign")
    monkeypatch.setitem(sys.modules, "my_custom_pipeline", wrapper_mod)

    assert sc._package_uses_explicit_api("boltz.model.modules.trunkv2") is True
    assert sc._package_uses_explicit_api("colabdesign.af.model") is True
    assert sc._package_uses_explicit_api("protenix.model.modules.pairformer") is False

    # Single-string target and wildcard "*" are also supported.
    wrapper_mod.__ariax_formers_explicit_api_targets__ = "protenix"
    assert sc._package_uses_explicit_api("protenix.model.modules.pairformer") is True
    assert sc._package_uses_explicit_api("boltz.model.modules.trunkv2") is False

    wrapper_mod.__ariax_formers_explicit_api_targets__ = "*"
    assert sc._package_uses_explicit_api("boltz.model.modules.trunkv2") is True
    assert sc._package_uses_explicit_api("protenix.model.modules.pairformer") is True


def test_pep562_lazy_module_never_triggers_getattr_in_explicit_api_checks(
    monkeypatch: pytest.MonkeyPatch,
):
    """PEP 562 lazy modules (e.g. haiku.experimental.flax) must never trigger __getattr__
    during sys.modules explicit-API scans, while subsequent marker modules are still detected."""
    from ariax_formers._hook import sitecustomize as sc
    from ariax_formers.core import env as afm_env

    getattr_calls: list[str] = []
    lazy_mod = types.ModuleType("haiku.experimental.flax")

    def _lazy_getattr(name: str):
        getattr_calls.append(name)
        raise ImportError(f"Flax integration requires flax to be installed (attr={name})")

    lazy_mod.__getattr__ = _lazy_getattr  # type: ignore[attr-defined]
    marker_mod = types.ModuleType("zzz_late_explicit_wrapper")
    marker_mod.__ariax_formers_explicit_api_targets__ = ("colabdesign",)

    monkeypatch.delitem(sys.modules, "bindcraft", raising=False)
    monkeypatch.delitem(sys.modules, "colabdesign", raising=False)
    monkeypatch.delitem(sys.modules, "functions", raising=False)
    monkeypatch.setitem(sys.modules, "haiku.experimental.flax", lazy_mod)
    monkeypatch.setitem(sys.modules, "zzz_late_explicit_wrapper", marker_mod)

    assert sc._package_uses_explicit_api("bindcraft.af.alphafold.model.modules") is False
    assert sc._package_uses_explicit_api("haiku.experimental.flax") is False
    assert afm_env.package_uses_explicit_api("haiku.experimental.flax") is False
    assert afm_env.package_uses_explicit_api("bindcraft") is False
    finder = sc._AriaxAutoPatchFinder(
        triggers={"bindcraft.af.alphafold.model.modules": [("bindcraft2", None)]},
        strict=False,
    )
    assert finder.find_spec("bindcraft.af.alphafold.model.modules", None) is None
    assert sc._package_uses_explicit_api("colabdesign.af.model") is True
    assert getattr_calls == []

    # Non-ModuleType mock with class-level marker still works without triggering __getattr__.
    class _MockRoot:
        __ariax_formers_explicit_api__ = True

        def __getattr__(self, name: str):
            getattr_calls.append(f"mock:{name}")
            raise AssertionError(f"unexpected __getattr__({name})")

    monkeypatch.setitem(sys.modules, "mock_explicit_root", _MockRoot())
    assert sc._package_uses_explicit_api("mock_explicit_root.sub") is True
    assert afm_env.package_uses_explicit_api("mock_explicit_root.sub") is True
    assert getattr_calls == []

    # Defense-in-depth guards on af2._compiler_settings and jax.build loaded tag probes.
    from ariax_formers import af2
    from ariax_formers.jax import build as trunk_build

    raising_jax = types.ModuleType("jax")
    raising_jax.__getattr__ = lambda name: (_ for _ in ()).throw(ImportError(f"lazy jax {name}"))  # type: ignore[attr-defined]
    raising_jaxlib = types.ModuleType("jaxlib")
    raising_jaxlib.__getattr__ = lambda name: (_ for _ in ()).throw(ImportError(f"lazy jaxlib {name}"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", raising_jax)
    monkeypatch.setitem(sys.modules, "jaxlib", raising_jaxlib)
    monkeypatch.delitem(sys.modules, "jax.ffi", raising=False)
    assert isinstance(af2._compiler_settings(), dict)
    assert trunk_build._jax_version_tag_loaded() == "nojax"
    assert trunk_build._jaxlib_abi_tag_loaded() == "jax:nojax|jaxlib:missing"


def test_trunk_ops_tape_recovery_bfc_pool_growth_and_recompute_rank(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify BFC pool_bytes credit, no double-charging resident weights on growth,
    2.5 GiB cold floor, and recompute-rank tie-breaker against T2Z/T3 beating T4."""
    import numpy as np

    stubbed_jax = importlib.util.find_spec("jax") is None
    if stubbed_jax:
        fake_jax = types.ModuleType("jax")
        fake_jax.ffi = types.SimpleNamespace(
            ffi_call=lambda *a, **kw: None,
            pycapsule=lambda fn: fn,
            register_ffi_target=lambda *a, **kw: None,
        )
        fake_jax.numpy = np
        fake_jax.Array = np.ndarray
        fake_jax.jit = lambda fn, **_kw: fn
        fake_jax.custom_vjp = lambda fn, **_kw: types.SimpleNamespace(defvjp=lambda _f, _b: fn)
        fake_jax.tree_util = types.SimpleNamespace(
            register_pytree_node_class=lambda cls: cls,
            register_pytree_node=lambda *a, **kw: None,
        )
        fake_jax.core = types.SimpleNamespace(Tracer=type("_T", (), {}), trace_ctx=types.SimpleNamespace(trace=None))
        fake_jax.lax = types.SimpleNamespace(slice_in_dim=lambda x, s, e: x[s:e])
        fake_jax.config = types.SimpleNamespace(jax_default_device=None)
        fake_jax.default_backend = lambda: "cpu"
        fake_jax.devices = lambda *_a, **_kw: []
        fake_jaxlib = types.ModuleType("jaxlib")
        fake_jaxlib.xla_client = types.SimpleNamespace(
            CustomCallTargetTraits=types.SimpleNamespace(COMMAND_BUFFER_COMPATIBLE=1)
        )
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        monkeypatch.setitem(sys.modules, "jax.ffi", fake_jax.ffi)
        monkeypatch.setitem(sys.modules, "jax.numpy", np)
        monkeypatch.setitem(sys.modules, "jaxlib", fake_jaxlib)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.trunk_ops", raising=False)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.prng_pack", raising=False)

    from ariax_formers.jax import build as trunk_build, trunk_ops

    try:
        gib = 1 << 30
        monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
        monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)
        monkeypatch.setattr(trunk_ops, "_target_cuda_ordinal", lambda _dev: 0)
        monkeypatch.setattr(trunk_ops, "_same_process_ext_mapped_bytes", lambda _ord, _slots: 0)
        monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (18 * gib, 96 * gib))

        def _set_stats(stats: dict[str, int]) -> None:
            dev = types.SimpleNamespace(id=0, memory_stats=lambda: stats)
            monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: dev)
            monkeypatch.setattr(trunk_ops, "_gpu_device_for_ordinal", lambda _ord: dev)

        # 1) Cold/platform allocator (pool_bytes == 0) clamps to CUDA free minus non-tape reserve.
        reserve = max(int(3.0 * gib), int(96 * gib * 0.10))
        _set_stats({"bytes_limit": 72 * gib, "bytes_in_use": 2 * gib})
        assert trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO) == (96 * gib, 18 * gib - reserve)

        # 2) Warm BFC retained pool credits internal free pool (30 - 2 = 28 GiB -> 18 + 28 - reserve).
        _set_stats({"bytes_limit": 72 * gib, "bytes_in_use": 2 * gib, "pool_bytes": 30 * gib})
        assert trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO) == (96 * gib, 46 * gib - reserve)

        # 3) pool_bytes > bytes_limit caps at bytes_limit - bytes_in_use (70 GiB).
        _set_stats({"bytes_limit": 72 * gib, "bytes_in_use": 2 * gib, "pool_bytes": 80 * gib})
        assert trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO) == (96 * gib, 70 * gib)

        # 4) Zero free + zero pool still floors at 1.
        monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (0, 96 * gib))
        _set_stats({"bytes_limit": 72 * gib, "bytes_in_use": 2 * gib, "pool_bytes": 0})
        assert trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO) == (96 * gib, 1)

        # 5) _ext_non_tape_overhead_bytes: 2.5 GiB cold floor and no double-charge on resident growth.
        monkeypatch.setattr(trunk_ops, "_external_tape_reserve_override_bytes", lambda: None)
        weight_b = int(1.15 * gib)
        rec0_b = int(0.10 * gib)
        sc_b = int(0.60 * gib)
        har_b = int(0.10 * gib)
        plan = types.SimpleNamespace(
            total_tape_bytes=int(19.6 * gib),
            peak_scratch_bytes=sc_b,
            raw_plan=types.SimpleNamespace(weight_slab_bytes=weight_b, rec0_carry_bytes=rec0_b),
        )
        heads_272 = max(1 << 30, 36 * (272 * 272 * 128 * 2))
        cold_ov = trunk_ops._ext_non_tape_overhead_bytes(
            phys_total=int(31.36 * gib),
            L=272, num_blocks=48, n_msa=2, plan=plan,
            extra_tape_bytes=0, extra_scratch_bytes=0, extra_harness_bytes=har_b,
            jax_in_use_bytes=0, mapped_main_bytes=0, mapped_extra_bytes=0,
        )
        assert cold_ov == int(2.5 * gib) + heads_272 + weight_b + rec0_b + sc_b + har_b

        grow_ov = trunk_ops._ext_non_tape_overhead_bytes(
            phys_total=int(31.36 * gib),
            L=272, num_blocks=48, n_msa=2, plan=plan,
            extra_tape_bytes=0, extra_scratch_bytes=0, extra_harness_bytes=har_b,
            jax_in_use_bytes=int(2.0 * gib), mapped_main_bytes=0, mapped_extra_bytes=int(1.6 * gib),
            is_growing=True,
        )
        assert grow_ov == int(1.5 * gib) + heads_272 + rec0_b + sc_b + har_b

        reuse_ov = trunk_ops._ext_non_tape_overhead_bytes(
            phys_total=int(31.36 * gib),
            L=272, num_blocks=48, n_msa=2, plan=plan,
            extra_tape_bytes=0, extra_scratch_bytes=0, extra_harness_bytes=har_b,
            jax_in_use_bytes=int(2.0 * gib), mapped_main_bytes=int(20 * gib), mapped_extra_bytes=int(1.6 * gib),
            is_growing=False,
        )
        assert reuse_ov == (1 * gib) + heads_272 + rec0_b + sc_b + har_b

        # 6) _main_plan_recompute_rank: recomputing T2Z/T3 external plan never beats full-save T4 JAX plan.
        def _mk_plan(blocks: list[tuple[int, int]], tape_b: int):
            return types.SimpleNamespace(
                total_tape_bytes=tape_b,
                raw_plan=types.SimpleNamespace(
                    num_blocks=len(blocks),
                    blocks=[types.SimpleNamespace(tier_effective=t, save_mask=m) for t, m in blocks],
                ),
            )

        t4_mask = trunk_build.TC2_SAVE_MASK_T4_FULL
        t3_mask = trunk_build.TC2_SAVE_MASK_T3_TM
        t2_mask = trunk_build.TC2_SAVE_MASK_T2_LITE
        p_jax_t4 = _mk_plan([(4, t4_mask)] * 48, 22 * gib)
        p_ext_t3 = _mk_plan([(3, t3_mask)] * 48, 19 * gib)
        p_ext_t2 = _mk_plan([(2, t2_mask)] * 48, 14 * gib)
        p_ext_t4 = _mk_plan([(4, t4_mask)] * 48, 22 * gib)
        p_jax_mixed = _mk_plan([(4, t4_mask)] * 40 + [(3, t3_mask)] * 8, 20 * gib)

        assert trunk_ops._main_t1_blocks(p_ext_t2) == trunk_ops._main_t1_blocks(p_jax_t4) == 0
        assert not (trunk_ops._main_plan_recompute_rank(p_ext_t2) <= trunk_ops._main_plan_recompute_rank(p_jax_t4))
        assert not (trunk_ops._main_plan_recompute_rank(p_ext_t3) <= trunk_ops._main_plan_recompute_rank(p_jax_t4))
        assert trunk_ops._main_plan_recompute_rank(p_ext_t4) <= trunk_ops._main_plan_recompute_rank(p_jax_t4)
        assert trunk_ops._main_plan_recompute_rank(p_ext_t4) <= trunk_ops._main_plan_recompute_rank(p_jax_mixed)
    finally:
        if stubbed_jax:
            sys.modules.pop("ariax_formers.jax.trunk_ops", None)
            sys.modules.pop("ariax_formers.jax.prng_pack", None)


def test_af2_common_host_memoization_and_skip_slice(
    monkeypatch: pytest.MonkeyPatch,
):
    """_detect_host_extra_mask_empty skips slicing when n_ext >= shape[axis], and
    _wrap_colabdesign_get_model memoizes concrete immutable extra_msa_mask checks."""
    import numpy as np
    from ariax_formers.plugins import _af2_common, _slab_cache

    class _NoSliceArray:
        def __init__(self, shape, dtype="float32"):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)

        def __getitem__(self, _idx):
            raise AssertionError("must not slice when n_ext >= shape[axis]")

    class _FakeBackend:
        name = "cuda"
        supports_coarse_hooks = lambda self: True
        is_native_enabled = lambda self: True
        supports_precision = lambda self, precision=None: (True, "ok")
        supports_zero_copy_pair_step = lambda self: True
        issue_extra_mask_proven_empty = lambda self: True

    backend = _FakeBackend()
    cfg = types.SimpleNamespace(
        model=types.SimpleNamespace(
            global_config=None,
            embeddings_and_evoformer=types.SimpleNamespace(num_extra_msa=16),
        )
    )
    zero_calls: list[object] = []

    def _fake_all_zero(arr):
        zero_calls.append(arr)
        return True

    monkeypatch.setattr(_af2_common, "_is_concrete_all_zero", _fake_all_zero)
    no_slice = _NoSliceArray((4, 12))
    assert _af2_common._detect_host_extra_mask_empty({"extra_msa_mask": no_slice}, cfg, backend) is True
    assert zero_calls == [no_slice]

    # Repeated _host_prepare calls with the same immutable extra_msa_mask invoke _is_concrete_all_zero once.
    zero_calls.clear()
    tracer_walk_calls: list[int] = []

    class _FakeJit:
        def __init__(self, fn):
            self.__wrapped__ = fn
            self._fn = fn

        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    class _FakeJaxArray:
        def __init__(self, shape, dtype="float32"):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)
            self.nbytes = 4 * int(np.prod(shape))

    fake_jax = types.ModuleType("jax")
    fake_jax.Array = _FakeJaxArray
    fake_jax.jit = lambda fn: _FakeJit(fn)
    fake_jax.value_and_grad = lambda fn, **kw: fn
    fake_jax.tree_util = types.SimpleNamespace(register_pytree_node=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    fake_slabs = _slab_cache.PackedModelSlabs(evo="evo_slab", arch_id=89, model_family="multimer")
    monkeypatch.setattr(_af2_common, "default_af2_backend", lambda: backend)
    monkeypatch.setattr(_af2_common, "_backend_coarse", lambda _b: True)
    monkeypatch.setattr(_af2_common.afm_backends, "backend_supports_precision", lambda _b: (True, "ok"))
    monkeypatch.setattr(_af2_common, "_prepack_colabdesign_model_params", lambda *a, **kw: None)
    monkeypatch.setattr(_af2_common, "_in_active_jax_trace", lambda: False)
    monkeypatch.setattr(
        _af2_common, "_tree_has_tracer", lambda _t: (tracer_walk_calls.append(1), False)[1]
    )
    monkeypatch.setattr(_af2_common, "get_or_pack_model_slabs", lambda *a, **kw: fake_slabs)
    monkeypatch.setattr(_af2_common, "_wrap_extra_empty_for_jit", lambda v: v)

    hooked = _af2_common._wrap_colabdesign_get_model(
        lambda self, cfg, *a, **kw: {
            "fn": _FakeJit(lambda p, mp, inp, k: "ok"),
            "grad_fn": None,
            "prev_fn": None,
        },
        plugin_name="colabdesign",
        strict=True,
    )
    res = hooked(object(), cfg)
    em_jax = _FakeJaxArray((4, 12))
    for _ in range(3):
        assert res["fn"]({"seq": 1}, {"w": 1}, {"extra_msa_mask": em_jax}, 0) == "ok"
    assert len(zero_calls) == 1
    assert tracer_walk_calls == []

    # NumPy arrays (even read-only views that may share a writable alias) are NEVER cached.
    em_ro = np.zeros((4, 12), dtype=np.float32)
    em_ro.setflags(write=False)
    em_rw = np.zeros((4, 12), dtype=np.float32)
    assert res["fn"]({"seq": 1}, {"w": 1}, {"extra_msa_mask": em_ro}, 0) == "ok"
    assert res["fn"]({"seq": 1}, {"w": 1}, {"extra_msa_mask": em_ro}, 0) == "ok"
    assert res["fn"]({"seq": 1}, {"w": 1}, {"extra_msa_mask": em_rw}, 0) == "ok"
    assert res["fn"]({"seq": 1}, {"w": 1}, {"extra_msa_mask": em_rw}, 0) == "ok"
    assert len(zero_calls) == 5


def test_slab_pad_bytes_gated_on_jaxlib_lt_0_6_2(monkeypatch: pytest.MonkeyPatch):
    """Bug 2A regression: _slab_pad_bytes returns 256 only on jaxlib < 0.6.2 (0.5.x–0.6.1, or override=1),
    and 0 on jaxlib >= 0.6.2 so traced slice_evo_slab_blocks succeeds zero-copy."""
    import numpy as np

    class _FakeTracer:
        def __init__(self, arr):
            self._arr = arr
            self.ndim = arr.ndim
            self.dtype = arr.dtype
            self.size = arr.size
            self.shape = arr.shape

        def __getitem__(self, sl):
            return self._arr[sl]

    stubbed_jax = importlib.util.find_spec("jax") is None
    if stubbed_jax:
        fake_jax = types.ModuleType("jax")
        fake_jax.ffi = types.SimpleNamespace(
            ffi_call=lambda *a, **kw: None,
            pycapsule=lambda fn: fn,
            register_ffi_target=lambda *a, **kw: None,
        )
        fake_jax.numpy = np
        fake_jax.Array = np.ndarray
        fake_jax.jit = lambda fn, **_kw: fn
        fake_jax.custom_vjp = lambda fn, **_kw: types.SimpleNamespace(defvjp=lambda _f, _b: fn)
        fake_jax.tree_util = types.SimpleNamespace(
            register_pytree_node_class=lambda cls: cls,
            register_pytree_node=lambda *a, **kw: None,
        )
        fake_jax.core = types.SimpleNamespace(Tracer=_FakeTracer, trace_ctx=types.SimpleNamespace(trace=None))
        fake_jax.lax = types.SimpleNamespace(slice_in_dim=lambda x, s, e: x[s:e])
        fake_jax.config = types.SimpleNamespace(jax_default_device=None)
        fake_jax.default_backend = lambda: "cpu"
        fake_jax.devices = lambda *_a, **_kw: []
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        monkeypatch.setitem(sys.modules, "jax.ffi", fake_jax.ffi)
        monkeypatch.setitem(sys.modules, "jax.numpy", np)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.trunk_ops", raising=False)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.prng_pack", raising=False)

    from ariax_formers.jax import trunk_ops

    try:
        # _parse_version_tuple parses (major, minor, patch) with default patch=0 and tag stripping.
        assert trunk_ops._parse_version_tuple("0.5.3") == (0, 5, 3)
        assert trunk_ops._parse_version_tuple("0.5.3.post1") == (0, 5, 3)
        assert trunk_ops._parse_version_tuple("0.6") == (0, 6, 0)
        assert trunk_ops._parse_version_tuple("0.6.0rc1") == (0, 6, 0)
        assert trunk_ops._parse_version_tuple("0.6.1") == (0, 6, 1)
        assert trunk_ops._parse_version_tuple("0.6.2.dev0") == (0, 6, 2)
        assert trunk_ops._parse_version_tuple("0.6.dev0") == (0, 6, 0)
        assert trunk_ops._parse_version_tuple(None) is None
        assert trunk_ops._parse_version_tuple("0") is None
        assert trunk_ops._parse_version_tuple("bad.ver") is None

        monkeypatch.delenv("AFM_SLAB_ALIGN_PAD", raising=False)
        monkeypatch.setattr(trunk_ops, "_is_in_jax_trace", lambda: False)
        sentinel = object()
        monkeypatch.setattr(trunk_ops, "_is_jax_tracer", lambda x: x is sentinel)

        def _mod_with_ver(name: str, ver: str | None) -> types.ModuleType:
            m = types.ModuleType(name)
            if ver is not None:
                m.__version__ = ver
            return m

        # jaxlib < 0.6.2 (0.5.3..0.6.1) -> +256B only when tracing, 0 for concrete args.
        for ver in ("0.5.3", "0.5.3.dev0", "0.5.3.post1", "0.6.0", "0.6.0rc1", "0.6.1"):
            monkeypatch.setitem(sys.modules, "jaxlib", _mod_with_ver("jaxlib", ver))
            monkeypatch.setitem(sys.modules, "jax", _mod_with_ver("jax", ver))
            assert trunk_ops._jaxlib_needs_align_pad() is True, ver
            assert trunk_ops._slab_pad_bytes([sentinel]) == trunk_ops._XLA_ALIGN_PAD_BYTES, ver
            assert trunk_ops._slab_pad_bytes([object()]) == 0, ver

        # jaxlib >= 0.6.2 -> no pad even when tracing.
        for ver in ("0.6.2", "0.6.2.dev0", "0.7.0", "0.11.2"):
            monkeypatch.setitem(sys.modules, "jaxlib", _mod_with_ver("jaxlib", ver))
            monkeypatch.setitem(sys.modules, "jax", _mod_with_ver("jax", ver))
            assert trunk_ops._jaxlib_needs_align_pad() is False, ver
            assert trunk_ops._slab_pad_bytes([sentinel]) == 0, ver
            assert trunk_ops._slab_pad_bytes([object()]) == 0, ver

        # Missing jaxlib.__version__ falls back to jax.__version__.
        monkeypatch.setitem(sys.modules, "jaxlib", _mod_with_ver("jaxlib", None))
        monkeypatch.setitem(sys.modules, "jax", _mod_with_ver("jax", "0.6.0"))
        assert trunk_ops._jaxlib_needs_align_pad() is True
        assert trunk_ops._slab_pad_bytes([sentinel]) == trunk_ops._XLA_ALIGN_PAD_BYTES
        monkeypatch.setitem(sys.modules, "jax", _mod_with_ver("jax", "0.6.2"))
        assert trunk_ops._jaxlib_needs_align_pad() is False
        assert trunk_ops._slab_pad_bytes([sentinel]) == 0

        # Env override AFM_SLAB_ALIGN_PAD wins over detected version.
        monkeypatch.setitem(sys.modules, "jaxlib", _mod_with_ver("jaxlib", "0.11.2"))
        monkeypatch.setenv("AFM_SLAB_ALIGN_PAD", "1")
        assert trunk_ops._jaxlib_needs_align_pad() is True
        assert trunk_ops._slab_pad_bytes([sentinel]) == trunk_ops._XLA_ALIGN_PAD_BYTES
        monkeypatch.setitem(sys.modules, "jaxlib", _mod_with_ver("jaxlib", "0.6.1"))
        monkeypatch.setenv("AFM_SLAB_ALIGN_PAD", "0")
        assert trunk_ops._jaxlib_needs_align_pad() is False
        assert trunk_ops._slab_pad_bytes([sentinel]) == 0

        # Traced slice_evo_slab_blocks: exact slab succeeds on >= 0.6.2 (0 pad), padded rejects.
        monkeypatch.delenv("AFM_SLAB_ALIGN_PAD", raising=False)
        monkeypatch.setattr(trunk_ops, "_is_jax_tracer", lambda x: isinstance(x, _FakeTracer))
        nb, aid = 2, 89
        data_off = trunk_ops._wl_data_offset(nb)
        blk_bytes = trunk_ops._wl_block_bytes(aid)
        expected = data_off + nb * blk_bytes
        exact = np.zeros(expected, dtype=np.uint8)
        padded = np.zeros(expected + trunk_ops._XLA_ALIGN_PAD_BYTES, dtype=np.uint8)
        if stubbed_jax:
            sliced = trunk_ops.slice_evo_slab_blocks(_FakeTracer(exact), nb, arch_id=aid)
            assert sliced.shape == (nb, blk_bytes)
            with pytest.raises(ValueError, match="padded traced"):
                trunk_ops.slice_evo_slab_blocks(_FakeTracer(padded), nb, arch_id=aid)
        else:
            monkeypatch.undo()
            monkeypatch.delenv("AFM_SLAB_ALIGN_PAD", raising=False)
            jaxpr = trunk_ops.jax.make_jaxpr(
                lambda x: trunk_ops.slice_evo_slab_blocks(x, nb, arch_id=aid)
            )(exact)
            assert jaxpr.out_avals[0].shape == (nb, blk_bytes)
            with pytest.raises(ValueError, match="padded traced"):
                trunk_ops.jax.make_jaxpr(
                    lambda x: trunk_ops.slice_evo_slab_blocks(x, nb, arch_id=aid)
                )(padded)
    finally:
        if stubbed_jax:
            sys.modules.pop("ariax_formers.jax.trunk_ops", None)
            sys.modules.pop("ariax_formers.jax.prng_pack", None)


def test_tier1_apply_delegates_traced_params_to_orig_apply(
    monkeypatch: pytest.MonkeyPatch,
):
    """Bug 2B regression: _tier1_apply preserves orig_apply's PjitFunction boundary when
    params_arg contains a tracer (no get_or_pack_model_slabs call, no raw_apply unwrapping),
    and keeps Tier-1 host packing + _get_jitted for concrete params."""
    from ariax_formers.plugins import _af2_common, _slab_cache

    calls: list[tuple[str, object]] = []
    pack_calls: list[object] = []
    jit_calls: list[str] = []

    def _raw_apply(params, key, feat):
        calls.append(("raw", _af2_common.current_trace_slabs()))
        return {"params": params, "key": key, "feat": feat}

    class _FakePjit:
        def __init__(self, fn):
            self.__wrapped__ = fn
            self._fn = fn

        def __call__(self, *args, **kwargs):
            calls.append(("orig_pjit", args[0]))
            return self._fn(*args, **kwargs)

    class _FakeRunner:
        def __init__(self):
            self.config = types.SimpleNamespace(
                model=types.SimpleNamespace(num_recycle=0, global_config=None)
            )
            self.mode = ()
            self.apply = _FakePjit(_raw_apply)

    class _FakeBackend:
        name = "cuda"
        supports_coarse_hooks = lambda self: True
        is_native_enabled = lambda self: True
        supports_precision = lambda self, precision=None: (True, "ok")
        supports_zero_copy_pair_step = lambda self: True

    fake_jax = types.ModuleType("jax")
    fake_jax.jit = lambda fn: (jit_calls.append("jit"), fn)[1]
    fake_jax.tree_util = types.SimpleNamespace(register_pytree_node=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    traced_params = {"w": "TRACER"}
    concrete_params = {"w": "CONCRETE"}
    fake_slabs = _slab_cache.PackedModelSlabs(evo="evo_slab", arch_id=90, model_family="multimer")
    monkeypatch.setattr(_af2_common, "default_af2_backend", lambda: _FakeBackend())
    monkeypatch.setattr(_af2_common, "_backend_coarse", lambda _b: True)
    monkeypatch.setattr(_af2_common, "_safe_is_native_enabled", lambda _b: True)
    monkeypatch.setattr(_af2_common.afm_backends, "backend_supports_precision", lambda _b: (True, "ok"))
    monkeypatch.setattr(_af2_common, "force_bf16_enabled", lambda: True)
    monkeypatch.setattr(_af2_common, "current_trace_slabs", _af2_common.current_trace_slabs)
    monkeypatch.setattr(_af2_common, "_in_run_model_predict", lambda: False)
    monkeypatch.setattr(_af2_common, "_tree_has_tracer", lambda t: t is traced_params)
    monkeypatch.setattr(
        _af2_common,
        "get_or_pack_model_slabs",
        lambda p, **_kw: (pack_calls.append(p), fake_slabs)[1],
    )
    monkeypatch.setattr(_af2_common, "_batch_needs_pair_steps", lambda *_a, **_kw: False)
    monkeypatch.setattr(_af2_common, "_detect_host_extra_mask_empty", lambda *_a, **_kw: True)
    monkeypatch.setattr(_af2_common, "_wrap_extra_empty_for_jit", lambda v: v)

    runner = _FakeRunner()
    _af2_common._ensure_run_model_apply_wrapped(runner, plugin_name="bindcraft2", strict=True)

    # Case 1: traced params_arg -> delegates straight to orig_apply without packing.
    out_traced = runner.apply(traced_params, 0, {"msa_feat": 1})
    assert out_traced["params"] is traced_params
    assert pack_calls == []
    assert jit_calls == []
    assert calls == [("orig_pjit", traced_params), ("raw", None)]

    # Case 2: concrete params_arg -> packs on host and invokes _get_jitted with slab scope.
    calls.clear()
    out_conc = runner.apply(concrete_params, 0, {"msa_feat": 1})
    assert out_conc["params"] is concrete_params
    assert pack_calls == [concrete_params]
    assert jit_calls == ["jit"]
    assert calls == [("raw", fake_slabs)]


def test_vram_budget_prealloc_off_reserves_non_tape_headroom_l40s(
    monkeypatch: pytest.MonkeyPatch,
):
    """Bug 3 regression: under XLA_PYTHON_CLIENT_PREALLOCATE=false on a 46 GiB L40S with
    phys_free=32 GiB, reserve 4.6 GiB non-tape headroom (free <= 27.4 GiB) while still
    crediting warm BFC pool_bytes."""
    stubbed_jax = importlib.util.find_spec("jax") is None
    if stubbed_jax:
        import numpy as np

        fake_jax = types.ModuleType("jax")
        fake_jax.ffi = types.SimpleNamespace(
            ffi_call=lambda *a, **kw: None,
            pycapsule=lambda fn: fn,
            register_ffi_target=lambda *a, **kw: None,
        )
        fake_jax.numpy = np
        fake_jax.Array = np.ndarray
        fake_jax.jit = lambda fn, **_kw: fn
        fake_jax.custom_vjp = lambda fn, **_kw: types.SimpleNamespace(defvjp=lambda _f, _b: fn)
        fake_jax.tree_util = types.SimpleNamespace(
            register_pytree_node_class=lambda cls: cls,
            register_pytree_node=lambda *a, **kw: None,
        )
        fake_jax.core = types.SimpleNamespace(Tracer=object, trace_ctx=types.SimpleNamespace(trace=None))
        fake_jax.lax = types.SimpleNamespace(slice_in_dim=lambda x, s, e: x[s:e])
        fake_jax.config = types.SimpleNamespace(jax_default_device=None)
        fake_jax.default_backend = lambda: "cpu"
        fake_jax.devices = lambda *_a, **_kw: []
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        monkeypatch.setitem(sys.modules, "jax.ffi", fake_jax.ffi)
        monkeypatch.setitem(sys.modules, "jax.numpy", np)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.trunk_ops", raising=False)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.prng_pack", raising=False)

    from ariax_formers.jax import build as trunk_build, trunk_ops

    try:
        gib = 1 << 30
        monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
        monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)
        monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (32 * gib, 46 * gib))
        monkeypatch.setattr(trunk_ops, "_same_process_ext_mapped_bytes", lambda *_a: 0)
        monkeypatch.setattr(trunk_ops, "_target_cuda_ordinal", lambda _dev: 0)

        # Cold BFC (pool_bytes=0): 46 GiB L40S reserves 4.6 GiB -> 32 - 4.6 = 27.4 GiB.
        l40s_cold = types.SimpleNamespace(
            id=0,
            memory_stats=lambda: {"bytes_limit": 34 * gib, "bytes_in_use": 1 * gib, "pool_bytes": 0},
        )
        monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: l40s_cold)
        monkeypatch.setattr(trunk_ops, "_gpu_device_for_ordinal", lambda _ord: l40s_cold)
        tot, free = trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO)
        reserve_l40s = int(46 * gib * 0.10)
        assert tot == 46 * gib
        assert free == 32 * gib - reserve_l40s
        assert free / gib < 27.41

        # Warm BFC (pool_bytes=6 GiB, in_use=1 GiB -> bfc_free=5 GiB): phys_avail = 37 GiB -> 32.4 GiB.
        l40s_warm = types.SimpleNamespace(
            id=0,
            memory_stats=lambda: {"bytes_limit": 34 * gib, "bytes_in_use": 1 * gib, "pool_bytes": 6 * gib},
        )
        monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: l40s_warm)
        monkeypatch.setattr(trunk_ops, "_gpu_device_for_ordinal", lambda _ord: l40s_warm)
        _, free_warm = trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO)
        assert free_warm == 37 * gib - reserve_l40s

        # Smaller GPU (24 GiB) hits the 3.0 GiB floor (max(3 GiB, 2.4 GiB) == 3.0 GiB).
        monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (16 * gib, 24 * gib))
        small_dev = types.SimpleNamespace(
            id=0,
            memory_stats=lambda: {"bytes_limit": 18 * gib, "bytes_in_use": 1 * gib, "pool_bytes": 0},
        )
        monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: small_dev)
        monkeypatch.setattr(trunk_ops, "_gpu_device_for_ordinal", lambda _ord: small_dev)
        _, free_small = trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO)
        assert free_small == 13 * gib
    finally:
        if stubbed_jax:
            sys.modules.pop("ariax_formers.jax.trunk_ops", None)
            sys.modules.pop("ariax_formers.jax.prng_pack", None)


def test_release_external_tape_pool_clears_jax_caches_outside_locks(
    monkeypatch: pytest.MonkeyPatch,
):
    """release_external_tape_pool clears JAX caches once strictly outside all slot locks
    by default (including on partial-release errors), and skips clearing when clear_jax_caches=False."""
    import threading
    import numpy as np

    stubbed_jax = importlib.util.find_spec("jax") is None
    if stubbed_jax:
        fake_jax = types.ModuleType("jax")
        fake_jax.ffi = types.SimpleNamespace(
            ffi_call=lambda *a, **kw: None,
            pycapsule=lambda fn: fn,
            register_ffi_target=lambda *a, **kw: None,
        )
        fake_jax.numpy = np
        fake_jax.Array = np.ndarray
        fake_jax.jit = lambda fn, **_kw: fn
        fake_jax.custom_vjp = lambda fn, **_kw: types.SimpleNamespace(defvjp=lambda _f, _b: fn)
        fake_jax.tree_util = types.SimpleNamespace(
            register_pytree_node_class=lambda cls: cls,
            register_pytree_node=lambda *a, **kw: None,
        )
        fake_jax.core = types.SimpleNamespace(Tracer=object, trace_ctx=types.SimpleNamespace(trace=None))
        fake_jax.lax = types.SimpleNamespace(slice_in_dim=lambda x, s, e: x[s:e])
        fake_jax.config = types.SimpleNamespace(jax_default_device=None)
        fake_jax.default_backend = lambda: "cpu"
        fake_jax.devices = lambda *_a, **_kw: []
        fake_jax.clear_caches = lambda: None
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        monkeypatch.setitem(sys.modules, "jax.ffi", fake_jax.ffi)
        monkeypatch.setitem(sys.modules, "jax.numpy", np)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.trunk_ops", raising=False)
        monkeypatch.delitem(sys.modules, "ariax_formers.jax.prng_pack", raising=False)

    from ariax_formers.jax import build as trunk_build, trunk_ops

    def _is_lock_held(lock: threading.RLock) -> bool:
        acquired = False

        def _probe() -> None:
            nonlocal acquired
            acquired = lock.acquire(blocking=False)
            if acquired:
                lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive()
        return not acquired

    try:
        slot_states: dict[tuple[str, int, int], Any] = {}
        last_addr: dict[tuple[str, int, int], tuple[int, int]] = {}
        monkeypatch.setattr(trunk_ops, "_EXT_TAPE_SLOT_STATES", slot_states)
        monkeypatch.setattr(trunk_ops, "_EXT_TAPE_LAST_ADDR", last_addr)

        k0 = ("sm90a", 0, 0)
        k1 = ("sm90a", 0, 1)
        st0 = trunk_ops._get_ext_slot_state(k0)
        st1 = trunk_ops._get_ext_slot_state(k1)

        # Sanity-check cross-thread RLock probe before asserting unlocked state in clear_caches.
        with st0.lock:
            assert _is_lock_held(st0.lock) is True
        assert _is_lock_held(st0.lock) is False

        release_all_status = [trunk_build.TC2_OK]
        release_one_status = [trunk_build.TC2_OK]
        c_calls: list[tuple[str, Any]] = []

        class _FakeLib:
            def tc2_trunk_ext_tape_release_all(self) -> int:
                c_calls.append(("release_all", None))
                return release_all_status[0]

            def tc2_trunk_ext_tape_release(self, dev_ord: int, slot: int) -> int:
                c_calls.append(("release_one", (dev_ord, slot)))
                return release_one_status[0]

        fake_lib = _FakeLib()
        monkeypatch.setattr(
            trunk_ops,
            "ensure_trunk_registered",
            lambda **_kw: (fake_lib, "sm90a", 0),
        )

        clear_events: list[dict[str, Any]] = []

        def _fake_clear_caches() -> None:
            clear_events.append(
                {
                    "slot_locks_held": [
                        _is_lock_held(st.lock) for st in slot_states.values()
                    ],
                    "ext_tape_lock_held": _is_lock_held(trunk_ops._EXT_TAPE_LOCK),
                    "create_lock_held": _is_lock_held(trunk_ops._EXT_TAPE_SLOT_CREATE_LOCK),
                    "in_release": [st.in_release for st in slot_states.values()],
                }
            )

        monkeypatch.setattr(trunk_ops.jax, "clear_caches", _fake_clear_caches, raising=False)

        # 1. slot=None with default clear_jax_caches=True clears once outside all locks.
        last_addr[k0] = (0x1000, 1)
        last_addr[k1] = (0x2000, 2)
        trunk_ops.release_external_tape_pool()
        assert c_calls == [("release_all", None)]
        assert last_addr == {}
        assert len(clear_events) == 1
        assert not any(clear_events[0]["slot_locks_held"])
        assert clear_events[0]["ext_tape_lock_held"] is False
        assert clear_events[0]["create_lock_held"] is False
        assert not any(clear_events[0]["in_release"])

        # 2. slot=0 with default clear_jax_caches=True clears once outside all locks.
        c_calls.clear()
        clear_events.clear()
        last_addr[k0] = (0x1000, 3)
        last_addr[k1] = (0x2000, 4)
        trunk_ops.release_external_tape_pool(slot=0)
        assert c_calls == [("release_one", (0, 0))]
        assert k0 not in last_addr and k1 in last_addr
        assert len(clear_events) == 1
        assert not any(clear_events[0]["slot_locks_held"])
        assert clear_events[0]["ext_tape_lock_held"] is False
        assert clear_events[0]["create_lock_held"] is False
        assert not any(clear_events[0]["in_release"])

        # 3. clear_jax_caches=False skips jax.clear_caches() for both slot=None and slot=0.
        c_calls.clear()
        clear_events.clear()
        last_addr[k0] = (0x1000, 5)
        trunk_ops.release_external_tape_pool(slot=0, clear_jax_caches=False)
        trunk_ops.release_external_tape_pool(clear_jax_caches=False)
        assert c_calls == [("release_one", (0, 0)), ("release_all", None)]
        assert last_addr == {}
        assert clear_events == []

        # 4. Partial failure (non-zero release_all -> RuntimeError) STILL clears caches once outside locks.
        c_calls.clear()
        clear_events.clear()
        release_all_status[0] = 7
        with pytest.raises(RuntimeError, match="tc2_trunk_ext_tape_release_all failed: status=7"):
            trunk_ops.release_external_tape_pool()
        assert c_calls == [("release_all", None)]
        assert len(clear_events) == 1
        assert not any(clear_events[0]["slot_locks_held"])
        assert clear_events[0]["ext_tape_lock_held"] is False
        assert clear_events[0]["create_lock_held"] is False
        assert not any(clear_events[0]["in_release"])
        release_all_status[0] = trunk_build.TC2_OK

        # 5. Single-slot failure also clears caches once outside locks, while pre-release validation
        # errors (invalid slot) do NOT call clear_caches().
        c_calls.clear()
        clear_events.clear()
        release_one_status[0] = 9
        with pytest.raises(RuntimeError, match="tc2_trunk_ext_tape_release failed: status=9"):
            trunk_ops.release_external_tape_pool(slot=0)
        assert len(clear_events) == 1
        assert not any(clear_events[0]["slot_locks_held"])
        assert not any(clear_events[0]["in_release"])
        release_one_status[0] = trunk_build.TC2_OK

        clear_events.clear()
        with pytest.raises(ValueError, match="slot out of range"):
            trunk_ops.release_external_tape_pool(slot=-1)
        assert clear_events == []
    finally:
        if stubbed_jax:
            sys.modules.pop("ariax_formers.jax.trunk_ops", None)
            sys.modules.pop("ariax_formers.jax.prng_pack", None)
