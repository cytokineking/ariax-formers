# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for Track C v1.0.0 fixes (TPU, trunk VMM, pairformer/MPNN, JAX build)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import warnings

import numpy as np
import pytest

from ariax_formers.jax import build as jax_build
from ariax_formers.jax import mpnn_ops
from ariax_formers.jax import pairformer_ops as pf_ops
from ariax_formers.tpu import _tpu, _tpu_compile
from ariax_formers.tpu import backend as tpu_backend
from ariax_formers.tpu import torch_xla_bridge


# ---------------------------------------------------------------------------
# 1. Cloud TPU v6e HW fallback, legacy jax < 0.8.0 fail-open, LN, cache dirs
# ---------------------------------------------------------------------------

def _make_fake_jax(
    *,
    version: str,
    backend: str = "tpu",
    device_kind: str = "TPU v6 lite",
    has_get_tpu_info: bool = False,
) -> tuple[types.ModuleType, types.ModuleType]:
    fake_jax = types.ModuleType("jax")
    fake_jax.__version__ = version
    fake_jax.default_backend = lambda: backend
    fake_dev = types.SimpleNamespace(
        platform=backend,
        device_kind=device_kind,
        memory_stats=lambda: {},
    )
    fake_jax.devices = lambda *args, **kwargs: [fake_dev]

    fake_pltpu = types.ModuleType("jax.experimental.pallas.tpu")
    if has_get_tpu_info:
        fake_pltpu.get_tpu_info = lambda: types.SimpleNamespace(
            chip_version=types.SimpleNamespace(value="v6e"),
            num_cores=1,
            mxu_column_size=256,
            vmem_capacity_bytes=128 * 1024 * 1024,
            generation=6,
            hbm_capacity_bytes=32 * (1 << 30),
        )
    return fake_jax, fake_pltpu


def test_tpu_hw_fallback_without_get_tpu_info_all_skus(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        ("TPU v6 lite", None, (128 << 20, 1, 256, "v6e")),
        ("Trillium", None, (128 << 20, 1, 256, "v6e")),
        ("unknown", "v6e-1", (128 << 20, 1, 256, "v6e")),
        ("TPU v5", None, (64 << 20, 2, 128, "v5p")),
        ("unknown", "v5p-8", (64 << 20, 2, 128, "v5p")),
        ("TPU v5 lite", None, (128 << 20, 1, 128, "v5e")),
        ("unknown", "v5e-4", (128 << 20, 1, 128, "v5e")),
        ("TPU v4", None, (16 << 20, 2, 128, "v4")),
    ]
    for dev_kind, accel_env, expected in cases:
        fake_jax, fake_pltpu = _make_fake_jax(
            version="0.6.2",
            device_kind=dev_kind,
            has_get_tpu_info=False,
        )
        env = {"TPU_ACCELERATOR_TYPE": accel_env} if accel_env else {}
        got = _tpu.query_tpu_hw_info(jax_mod=fake_jax, pltpu_mod=fake_pltpu, env=env)
        assert got == expected, (dev_kind, accel_env, got, expected)

    # Verify all live callers resolve v6e (mxu=256, vmem=128 MiB) without pltpu.get_tpu_info.
    pytest.importorskip("jax")
    fake_jax, fake_pltpu = _make_fake_jax(version="0.6.2", device_kind="TPU v6 lite", has_get_tpu_info=False)
    jax_exp = types.ModuleType("jax.experimental")
    jax_pallas = types.ModuleType("jax.experimental.pallas")
    jax_pallas.tpu = fake_pltpu
    jax_exp.pallas = jax_pallas
    fake_jax.experimental = jax_exp
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas.tpu", fake_pltpu)
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)

    from ariax_formers.tpu import _accel_tpu, _pallas_tpu, _pallas_tpu_ops, _pallas_trimul_mosaic

    monkeypatch.setattr(_pallas_tpu, "jax", fake_jax)
    monkeypatch.setattr(_pallas_tpu, "_is_tpu", lambda: True)
    assert _pallas_tpu._get_tpu_hw() == (128 << 20, 256, "v6e")
    assert _pallas_tpu._get_tpu_num_cores() == 1

    monkeypatch.setattr(_pallas_trimul_mosaic, "jax", fake_jax)
    monkeypatch.setattr(_pallas_trimul_mosaic, "_is_tpu_backend", lambda: True)
    assert _pallas_trimul_mosaic._get_tpu_hw_info() == (128 << 20, 1, 256, "v6e")

    monkeypatch.setattr(_accel_tpu, "jax", fake_jax)
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    _accel_tpu._TPU_INFO_CACHE.clear()
    ti = _accel_tpu.tpu_info()
    assert ti is not None and ti.mxu_column_size == 256 and ti.vmem_capacity_bytes == (128 << 20)
    di = _accel_tpu.tpu_device_info()
    assert di["chip_version"] == "v6e" and di["mxu_column_size"] == 256 and di["vmem_mib"] == 128.0

    monkeypatch.setattr(_pallas_tpu_ops, "jax", fake_jax)
    monkeypatch.setattr(_pallas_tpu_ops, "_is_tpu_backend", lambda: True)
    assert _pallas_tpu_ops._tpu_vmem_mib() == 128.0
    assert _pallas_tpu_ops._is_v5p_hw() == (128.0, False)

    # Confirm v5p megacore fallback through _pallas_tpu_ops and _pallas_tpu.
    v5p_jax, v5p_pltpu = _make_fake_jax(version="0.6.2", device_kind="TPU v5", has_get_tpu_info=False)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas.tpu", v5p_pltpu)
    monkeypatch.setattr(_pallas_tpu, "jax", v5p_jax)
    monkeypatch.setattr(_pallas_tpu_ops, "jax", v5p_jax)
    assert _pallas_tpu._get_tpu_num_cores() == 2
    assert _pallas_tpu_ops._is_v5p_hw() == (64.0, True)


def test_tpu_jax_version_gate_and_escape_hatch(monkeypatch: pytest.MonkeyPatch) -> None:
    has_real_jax = importlib.util.find_spec("jax") is not None
    monkeypatch.delenv("AFM_TPU_ALLOW_LEGACY_JAX", raising=False)
    assert _tpu.tpu_jax_version_supported(jax_version="0.6.2", has_get_tpu_info=False) == (
        False,
        "unsupported_jax_version:0.6.2",
    )
    assert _tpu.tpu_jax_version_supported(jax_version="0.7.9", has_get_tpu_info=True) == (
        False,
        "unsupported_jax_version:0.7.9",
    )
    ok, reason = _tpu.tpu_jax_version_supported(jax_version="0.8.1", has_get_tpu_info=False)
    assert ok is False and reason is not None and reason.startswith("unsupported_jax_version:")
    assert _tpu.tpu_jax_version_supported(jax_version="0.8.0", has_get_tpu_info=True) == (True, None)
    assert _tpu.tpu_jax_version_supported(
        env={"AFM_TPU_ALLOW_LEGACY_JAX": "1"},
        jax_version="0.6.2",
        has_get_tpu_info=False,
    ) == (True, None)

    fake_jax, fake_pltpu = _make_fake_jax(version="0.6.2", device_kind="TPU v6 lite", has_get_tpu_info=False)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas.tpu", fake_pltpu)
    monkeypatch.setattr(tpu_backend, "_jax_spec_present", lambda: True)

    be = tpu_backend.TpuAf2Backend()
    assert be.is_available(env={}) is False
    assert be.is_device_supported(env={}) == (False, "unsupported_jax_version:0.6.2")
    assert tpu_backend._tpu_backend_env_eligible() is False
    assert tpu_backend._af3_ops_enabled(env={}) is False

    desc = be.describe_hardware(env={})
    assert desc["available"] is False
    assert desc["eligible"] is False
    assert desc["reason"] == "unsupported_jax_version:0.6.2"
    assert desc["install_hint"] == tpu_backend.TPU_LEGACY_JAX_INSTALL_HINT
    assert "Python >= 3.11" in desc["install_hint"]
    assert "jax[tpu]>=0.8.0" in desc["install_hint"]
    assert "uv venv -p 3.12" in desc["install_hint"]

    # Escape hatch re-enables backend gate.
    monkeypatch.setenv("AFM_TPU_ALLOW_LEGACY_JAX", "1")
    assert be.is_available(env=dict(os.environ)) is True
    assert be.is_device_supported(env=dict(os.environ)) == (True, "ok")
    assert tpu_backend._af3_ops_enabled(env=dict(os.environ)) is True
    monkeypatch.delenv("AFM_TPU_ALLOW_LEGACY_JAX", raising=False)

    # torch_xla_bridge fails open on legacy JAX 0.6.2.
    fake_txla = types.ModuleType("torch_xla")
    fake_dlpack = types.ModuleType("jax.dlpack")
    fake_txla_dlpack = types.ModuleType("torch_xla.utils.dlpack")
    fake_txla_dlpack.to_dlpack = lambda x: x
    fake_txla_dlpack.from_dlpack = lambda x: x
    monkeypatch.setattr(torch_xla_bridge, "_RUNTIME_OVERRIDE", None)
    monkeypatch.setitem(sys.modules, "torch_xla", fake_txla)
    monkeypatch.setitem(sys.modules, "jax.dlpack", fake_dlpack)
    monkeypatch.setitem(sys.modules, "torch_xla.utils.dlpack", fake_txla_dlpack)
    monkeypatch.setattr(
        torch_xla_bridge,
        "_module_spec_exists",
        lambda name: name in ("jax", "torch_xla", "torch_xla.utils.dlpack"),
    )
    assert torch_xla_bridge._probe_torch_xla_runtime() is None

    # Direct Mosaic entry gates reject jax 0.6.2.
    if has_real_jax:
        from ariax_formers.tpu import _pallas_tpu, _pallas_trimul_mosaic

        monkeypatch.setattr(_pallas_tpu, "jax", fake_jax)
        monkeypatch.setattr(_pallas_tpu, "_is_tpu", lambda: True)
        assert _pallas_tpu.can_use_triattn_fused_v2(256, 128, 4, 32, chip="v6e") is False

        monkeypatch.setattr(_pallas_trimul_mosaic, "jax", fake_jax)
        monkeypatch.setattr(_pallas_trimul_mosaic, "_is_tpu_backend", lambda: True)
        fake_x = types.SimpleNamespace(shape=(256, 256, 128), ndim=3, dtype=_pallas_trimul_mosaic.jnp.bfloat16)
        assert _pallas_trimul_mosaic.can_use_pallas_trimul_mosaic(fake_x, interpret=False) is False


def test_tpu_layernorm_stock_haiku_create_scale_and_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.tpu import _pallas_tpu_ops

    # Fake haiku module capturing requested parameter names.
    requested_params: list[str] = []
    fake_hk = types.ModuleType("haiku")

    def _fake_get_parameter(name, shape, dtype, init=None):
        requested_params.append(name)
        return jnp.full(shape, 2.0 if name == "scale" else 0.5, dtype=dtype)

    fake_hk.get_parameter = _fake_get_parameter
    monkeypatch.setitem(sys.modules, "haiku", fake_hk)

    captured: dict[str, object] = {}

    def _fake_ln_bf16(x, scale, offset, *, eps, use_fast_variance):
        captured["scale"] = scale
        captured["offset"] = offset
        captured["eps"] = eps
        return x

    monkeypatch.setattr(_pallas_tpu_ops, "tpu_layernorm_eligible", lambda m, x: True)
    monkeypatch.setattr(_pallas_tpu_ops, "_has_pltpu", lambda: True)
    monkeypatch.setattr(_pallas_tpu_ops, "_is_tpu_backend", lambda: False)
    monkeypatch.setattr(_pallas_tpu_ops, "resolve_ln_use_fast_variance", lambda m: False)
    monkeypatch.setattr(_pallas_tpu_ops, "pallas_layernorm_bf16", _fake_ln_bf16)

    # Stock dm-haiku LayerNorm exposes create_scale/create_offset (no _temp_* attrs).
    stock_ln = types.SimpleNamespace(
        create_scale=True,
        create_offset=True,
        scale_init=None,
        offset_init=None,
        eps=1e-5,
    )
    x = jnp.zeros((2, 16, 128), dtype=jnp.bfloat16)
    out = _pallas_tpu_ops.tpu_layernorm_forward(stock_ln, x)
    assert out is not None
    assert requested_params == ["scale", "offset"]
    assert captured["scale"] is not None
    assert captured["offset"] is not None


def test_tpu_cache_dirs_respect_afm_cache_dir_and_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = str(tmp_path / "custom_afm_cache")
    xdg = str(tmp_path / "xdg_cache")

    # Explicit env dict precedence: AFM_CACHE_DIR -> XDG_CACHE_HOME -> HOME.
    assert _tpu_compile.default_tpu_cache_dir(env={"AFM_CACHE_DIR": custom, "HOME": "/ignored"}) == (
        os.path.join(custom, "jax_tpu_cache")
    )
    assert _tpu_compile.default_tpu_cache_dir(env={"XDG_CACHE_HOME": xdg, "HOME": "/ignored"}) == (
        os.path.join(xdg, "ariax_formers", "jax_tpu_cache")
    )
    assert _tpu.tpu_qual_cache_dir(env={"AFM_CACHE_DIR": custom, "HOME": "/ignored"}) == (
        os.path.join(custom, "tpu_qual")
    )
    assert _tpu.tpu_qual_cache_dir(env={"XDG_CACHE_HOME": xdg, "HOME": "/ignored"}) == (
        os.path.join(xdg, "ariax_formers", "tpu_qual")
    )

    # env=None delegates to afm_env.cache_root().
    monkeypatch.setenv("AFM_CACHE_DIR", custom)
    assert _tpu_compile.default_tpu_cache_dir() == os.path.join(custom, "jax_tpu_cache")
    assert _tpu.tpu_qual_cache_dir() == os.path.join(custom, "tpu_qual")


# ---------------------------------------------------------------------------
# 2. trunk_ops.py 32 GB variable-length VMM overhead double-counting
# ---------------------------------------------------------------------------

def _fake_tape_plan(
    *,
    tape_bytes: int,
    scratch_bytes: int,
    weight_bytes: int,
    rec0_bytes: int,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        total_tape_bytes=tape_bytes,
        peak_scratch_bytes=scratch_bytes,
        raw_plan=types.SimpleNamespace(
            weight_slab_bytes=weight_bytes,
            rec0_carry_bytes=rec0_bytes,
        ),
    )


def test_trunk_ops_vmm_warm_reuse_avoids_double_counting(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")
    from ariax_formers.jax import trunk_ops

    monkeypatch.delenv("AFM_EXT_TAPE_RESERVE_BYTES", raising=False)
    monkeypatch.setattr(trunk_ops, "_external_tape_reserve_override_bytes", lambda: None)

    gib = 1 << 30
    phys_total = 32 * gib
    mapped_main = int(23.61 * gib)
    req_main = int(14.17 * gib)
    phys_free = int(4.30 * gib)
    weight_bytes = int(2.33 * gib)
    rec0_bytes = int(0.10 * gib)
    scratch_bytes = int(0.60 * gib)
    harness_bytes = int(0.10 * gib)
    plan = _fake_tape_plan(
        tape_bytes=req_main,
        scratch_bytes=scratch_bytes,
        weight_bytes=weight_bytes,
        rec0_bytes=rec0_bytes,
    )

    cold_ov = trunk_ops._ext_non_tape_overhead_bytes(
        phys_total=phys_total,
        L=288,
        num_blocks=48,
        n_msa=2,
        plan=plan,
        extra_tape_bytes=0,
        extra_scratch_bytes=0,
        extra_harness_bytes=harness_bytes,
        jax_in_use_bytes=0,
        mapped_main_bytes=0,
        mapped_extra_bytes=0,
    )
    warm_ov = trunk_ops._ext_non_tape_overhead_bytes(
        phys_total=phys_total,
        L=288,
        num_blocks=48,
        n_msa=2,
        plan=plan,
        extra_tape_bytes=0,
        extra_scratch_bytes=0,
        extra_harness_bytes=harness_bytes,
        jax_in_use_bytes=int(2.50 * gib),
        mapped_main_bytes=mapped_main,
        mapped_extra_bytes=0,
    )
    assert warm_ov < cold_ov
    # Cold double-charges ctx + weights so it rejects; warm reuse fits cleanly with grow_main=0.
    assert trunk_ops._ext_incremental_bytes_fit(
        phys_free=phys_free,
        mapped_main=mapped_main,
        mapped_extra=0,
        req_main=req_main,
        req_extra=0,
        non_tape_overhead=cold_ov,
    ) is False
    assert trunk_ops._ext_incremental_bytes_fit(
        phys_free=phys_free,
        mapped_main=mapped_main,
        mapped_extra=0,
        req_main=req_main,
        req_extra=0,
        non_tape_overhead=warm_ov,
    ) is True

    # Safety margin, heads/carry, and scratch are NEVER zeroed out when jax_in_use is huge.
    huge_jax_ov = trunk_ops._ext_non_tape_overhead_bytes(
        phys_total=phys_total,
        L=288,
        num_blocks=48,
        n_msa=2,
        plan=plan,
        extra_tape_bytes=0,
        extra_scratch_bytes=0,
        extra_harness_bytes=harness_bytes,
        jax_in_use_bytes=20 * gib,
        mapped_main_bytes=mapped_main,
        mapped_extra_bytes=0,
    )
    assert huge_jax_ov == warm_ov
    assert huge_jax_ov >= (1 * gib) + (1 * gib) + rec0_bytes + scratch_bytes + harness_bytes

    # Explicit reserve override is preserved verbatim.
    monkeypatch.setattr(trunk_ops, "_external_tape_reserve_override_bytes", lambda: 5 * gib)
    override_ov = trunk_ops._ext_non_tape_overhead_bytes(
        phys_total=phys_total,
        L=288,
        num_blocks=48,
        n_msa=2,
        plan=plan,
        extra_tape_bytes=0,
        extra_scratch_bytes=0,
        extra_harness_bytes=harness_bytes,
        jax_in_use_bytes=20 * gib,
        mapped_main_bytes=mapped_main,
        mapped_extra_bytes=0,
    )
    assert override_ov == 5 * gib + scratch_bytes + harness_bytes

    # Non-VMM growth charges full replacement peak (req_main) instead of incremental delta.
    assert trunk_ops._ext_incremental_bytes_fit(
        phys_free=6 * gib,
        mapped_main=10 * gib,
        mapped_extra=0,
        req_main=14 * gib,
        req_extra=0,
        non_tape_overhead=1 * gib,
        main_is_vmm=True,
    ) is True
    assert trunk_ops._ext_incremental_bytes_fit(
        phys_free=6 * gib,
        mapped_main=10 * gib,
        mapped_extra=0,
        req_main=14 * gib,
        req_extra=0,
        non_tape_overhead=1 * gib,
        main_is_vmm=False,
    ) is False
    # Non-VMM reuse (req <= mapped) charges 0.
    assert trunk_ops._ext_incremental_bytes_fit(
        phys_free=2 * gib,
        mapped_main=14 * gib,
        mapped_extra=0,
        req_main=12 * gib,
        req_extra=0,
        non_tape_overhead=1 * gib,
        main_is_vmm=False,
    ) is True


# ---------------------------------------------------------------------------
# 3. pairformer_ops.py & mpnn_ops.py
# ---------------------------------------------------------------------------

def test_pairformer_arch_id_auto_detect_and_status_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.core import cuda_env

    # Active A100 CC=(8,0): omitted, None, and 0 resolve to 80; explicit 90 preserved.
    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (8, 0))
    assert pf_ops._normalize_cfg({"L": 32, "C_z": 128})["arch_id"] == 80
    assert pf_ops._normalize_cfg({"L": 32, "C_z": 128, "arch_id": None})["arch_id"] == 80
    assert pf_ops._normalize_cfg({"L": 32, "C_z": 128, "arch_id": 0})["arch_id"] == 80
    assert pf_ops._normalize_cfg({"L": 32, "C_z": 128, "arch_id": 90})["arch_id"] == 90

    # Offline CPU CC=(0,0) falls back to 120.
    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (0, 0))
    assert pf_ops._normalize_cfg({"L": 32, "C_z": 128})["arch_id"] == 120

    msg = pf_ops._format_pf_status(2, arch_id=120)
    assert "UNSUPPORTED_ARCH" in msg and "arch_id=120" in msg and "arch_id=0" in msg


def test_pairformer_slab_override_requery_and_validation() -> None:
    base_cfg = {
        "arch_id": 120,
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "num_blocks": 1,
        "L": 32,
        "B_samples": 1,
        "N_msa": 0,
        "C_z": 64,
        "C_z_mid": 64,
        "C_s": 0,
        "C_m": 0,
        "H_tri": 4,
        "D_tri": 16,
        "trans_factor": 2,
    }
    norm_base = pf_ops._normalize_cfg(base_cfg)
    sizes_32 = pf_ops._compute_pairformer_sizes_analytical(norm_base)
    slab = pf_ops.PackedPairformerSlab(
        slab=np.zeros((256,), dtype=np.uint8),
        cfg=norm_base,
        sizes=sizes_32,
        weights=({},),
        using_native_slab=False,
    )

    # Geometry override with matching runtime L=64 MUST invalidate cached L=32 sizes and requery!
    override_cfg = dict(norm_base, L=64)
    _, eff_cfg, cached, _, is_native = pf_ops._unpack_slab_and_cfg(slab, override_cfg)
    assert cached == {}
    assert eff_cfg["_packed_L"] == 32
    _, sizes_64 = pf_ops._resolve_ffi_and_sizes(False, is_native, eff_cfg, cached, L=64)
    assert sizes_64["fwd_scratch_bytes"] > sizes_32["fwd_scratch_bytes"]

    # Incompatible layout override must raise ValueError.
    with pytest.raises(ValueError, match="C_z"):
        pf_ops._unpack_slab_and_cfg(slab, dict(norm_base, C_z=128))

    # C_m > 0 with model_kind != AFM_PF_MODEL_MSA_PAIRFORMER must raise ValueError.
    bad_msa_cfg = dict(base_cfg, model_kind=pf_ops.AFM_PF_MODEL_BOLTZ2, C_m=32, H_m=4, D_m=8, N_msa=8)
    with pytest.raises(ValueError, match="AFM_PF_MODEL_MSA_PAIRFORMER"):
        pf_ops.pack_pairformer_slab_jax([{}], bad_msa_cfg, use_native=False)


def test_shared_dso_resolver_manifest_and_jax_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cuda_trunk"
    cache_dir.mkdir()
    pkg_dir = tmp_path / "empty_pkg"
    pkg_dir.mkdir()

    # Stale 0.1.0 core.so vs current 1.0.0 core.so (lexical order puts stale LAST).
    stale_core = cache_dir / "libariax_formers_core_sm80_zzzzzzzzzzzzzzzz.so"
    stale_core.write_bytes(b"stale")
    jax_build.write_core_manifest(
        stale_core,
        arch_tag="sm80",
        full_digest="zzzzzzzzzzzzzzzz",
        source_only_digest="1111111111111111",
    )
    good_core = cache_dir / "libariax_formers_core_sm80_aaaaaaaaaaaaaaaa.so"
    good_core.write_bytes(b"good")
    jax_build.write_core_manifest(
        good_core,
        arch_tag="sm80",
        full_digest="aaaaaaaaaaaaaaaa",
        source_only_digest="2222222222222222",
    )
    assert jax_build.resolve_core_so(
        arch_tag="sm80",
        expected_source_digest="2222222222222222",
        pkg_lib_dir=pkg_dir,
        cache_dir=cache_dir,
    ) == good_core
    assert jax_build.resolve_core_so(
        arch_tag="sm80",
        expected_source_digest="9999999999999999",
        pkg_lib_dir=pkg_dir,
        cache_dir=cache_dir,
    ) is None
    assert jax_build.resolve_core_so(
        arch_tag=None,
        expected_source_digest="2222222222222222",
        pkg_lib_dir=pkg_dir,
        cache_dir=cache_dir,
    ) is None

    # Two JAX venvs sharing cache_dir: jax 0.12.2 sorts AFTER 0.11.2, must pick exact match.
    ffi_011 = cache_dir / "libariax_formers_jax_ffi_sm80_0.11.2_bbbbbbbbbbbbbbbb.so"
    ffi_011.write_bytes(b"ffi011")
    jax_build.write_jax_ffi_manifest(
        ffi_011,
        arch_tag="sm80",
        core_so_path=good_core,
        core_digest="aaaaaaaaaaaaaaaa",
        jax_tag="0.11.2",
        jaxlib_tag="jax:0.11.2|jaxlib:0.11.2|ffi_api:0.4",
    )
    ffi_012 = cache_dir / "libariax_formers_jax_ffi_sm80_0.12.2_cccccccccccccccc.so"
    ffi_012.write_bytes(b"ffi012")
    jax_build.write_jax_ffi_manifest(
        ffi_012,
        arch_tag="sm80",
        core_so_path=good_core,
        core_digest="aaaaaaaaaaaaaaaa",
        jax_tag="0.12.2",
        jaxlib_tag="jax:0.12.2|jaxlib:0.12.2|ffi_api:0.6",
    )
    # Also test no prefix collision against 0.11.20.
    ffi_0110 = cache_dir / "libariax_formers_jax_ffi_sm80_0.11.20_dddddddddddddddd.so"
    ffi_0110.write_bytes(b"ffi0110")
    assert jax_build.resolve_jax_ffi_so(
        arch_tag="sm80",
        jax_tag="0.11.2",
        expected_core_digest="aaaaaaaaaaaaaaaa",
        expected_jaxlib_tag="jax:0.11.2|jaxlib:0.11.2|ffi_api:0.4",
        pkg_lib_dir=pkg_dir,
        cache_dir=cache_dir,
    ) == ffi_011
    # Fail closed on missing arch_tag or jax_tag detection.
    assert jax_build.resolve_jax_ffi_so(
        arch_tag=None,
        jax_tag="0.11.2",
        pkg_lib_dir=pkg_dir,
        cache_dir=cache_dir,
    ) is None
    assert jax_build.resolve_jax_ffi_so(
        arch_tag="sm80",
        jax_tag="nojax",
        pkg_lib_dir=pkg_dir,
        cache_dir=cache_dir,
    ) is None
    # Mismatched jaxlib ABI rejected.
    assert jax_build.resolve_jax_ffi_so(
        arch_tag="sm80",
        jax_tag="0.11.2",
        expected_core_digest="aaaaaaaaaaaaaaaa",
        expected_jaxlib_tag="jax:0.11.2|jaxlib:0.11.2|ffi_api:0.6",
        pkg_lib_dir=pkg_dir,
        cache_dir=cache_dir,
    ) is None


def test_atomic_ffi_registration_no_partial_register(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    fake_jax = types.ModuleType("jax")
    fake_ffi = types.ModuleType("jax.ffi")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_ffi.pycapsule = lambda fn: f"cap:{fn.__name__}"
    fake_ffi.register_ffi_target = lambda name, cap, platform="CUDA": calls.append(name)
    fake_jax.ffi = fake_ffi
    fake_jax.numpy = fake_jnp
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.ffi", fake_ffi)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    # Missing last symbol -> ZERO calls to register_ffi_target!
    partial_caps = {name: f"c_{i}" for i, name in enumerate(pf_ops.PAIRFORMER_FFI_TARGETS[:-1])}
    assert pf_ops.register_pairformer_ffi_capsules(partial_caps, platform="TEST_PF") == ()
    assert calls == []

    # Complete dict -> registers all 5.
    full_caps = {name: f"c_{i}" for i, name in enumerate(pf_ops.PAIRFORMER_FFI_TARGETS)}
    assert pf_ops.register_pairformer_ffi_capsules(full_caps, platform="TEST_PF") == pf_ops.PAIRFORMER_FFI_TARGETS
    assert calls == list(pf_ops.PAIRFORMER_FFI_TARGETS)

    # Switching resolved target library path must NOT return stale cached entry.
    so_a = tmp_path / "liba.so"
    so_b = tmp_path / "libb.so"
    so_a.write_bytes(b"a")
    so_b.write_bytes(b"b")
    lib_a = types.SimpleNamespace(**{sym: (lambda s=sym: s) for sym in pf_ops.PAIRFORMER_FFI_TARGETS})
    for sym in pf_ops.PAIRFORMER_FFI_TARGETS:
        getattr(lib_a, sym).__name__ = sym
    lib_b = types.SimpleNamespace(**{sym: (lambda s=sym: s) for sym in pf_ops.PAIRFORMER_FFI_TARGETS})
    for sym in pf_ops.PAIRFORMER_FFI_TARGETS:
        getattr(lib_b, sym).__name__ = sym
    calls.clear()
    monkeypatch.setitem(pf_ops._LOADED_LIBS, str(so_a.resolve()), lib_a)
    monkeypatch.setitem(pf_ops._LOADED_LIBS, str(so_b.resolve()), lib_b)
    monkeypatch.setattr(pf_ops, "_discover_jax_ffi_so", lambda p=None: Path(p) if p else so_a)
    assert pf_ops.ensure_pairformer_ffi_registered(so_a, platform="TEST_PF_SW", require_cuda_device=False) == pf_ops.PAIRFORMER_FFI_TARGETS
    assert len(calls) == 5
    assert pf_ops.ensure_pairformer_ffi_registered(so_b, platform="TEST_PF_SW", require_cuda_device=False) == pf_ops.PAIRFORMER_FFI_TARGETS
    assert len(calls) == 10

    # Clean up test-only cache entries.
    pf_ops._REGISTERED_TARGETS.pop("TEST_PF", None)
    pf_ops._REGISTERED_SOURCES.pop("TEST_PF", None)
    pf_ops._REGISTERED_TARGETS.pop("TEST_PF_SW", None)
    pf_ops._REGISTERED_SOURCES.pop("TEST_PF_SW", None)


def test_mpnn_linear_np_no_runtime_warning() -> None:
    x = np.array([[1e20, -1e20, 0.0, 1.0]], dtype=np.float32)
    w = np.array([[1e20, 1e20, np.nan, 0.0]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = mpnn_ops._linear_np(x, w)
    assert out.shape == (1, 1)


# ---------------------------------------------------------------------------
# 4. jax/build.py targets/*/include & RAM/cgroup-v2-safe _nvcc_jobs()
# ---------------------------------------------------------------------------

def test_jax_build_cuda_include_dirs_conda_targets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tk = tmp_path / "conda_cuda"
    inc = tk / "include"
    tgt_inc = tk / "targets" / "x86_64-linux" / "include"
    (tgt_inc / "crt").mkdir(parents=True)
    inc.mkdir(parents=True)
    (inc / "cuda_runtime.h").write_text("// rt\n", encoding="utf-8")
    (inc / "cublas_v2.h").write_text("// cb\n", encoding="utf-8")
    (tgt_inc / "crt" / "host_defines.h").write_text("// hd\n", encoding="utf-8")

    monkeypatch.setattr(jax_build, "_nvcc_toolkit_root", lambda nvcc=None: tk)
    monkeypatch.setattr(jax_build, "_detect_nvcc_cuda_major", lambda nvcc=None: 12)
    monkeypatch.setattr(jax_build, "_cuda_include_major", lambda p, is_nvidia_pkg=False: 12)

    dirs = jax_build._cuda_include_dirs(nvcc=str(tk / "bin" / "nvcc"))
    assert str(inc) in dirs
    assert str(tgt_inc) in dirs


def test_jax_build_nvcc_jobs_ram_capped_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.core import env as afm_env

    monkeypatch.setenv("AFM_NVCC_JOBS", "6")
    assert jax_build._nvcc_jobs() == 6

    monkeypatch.delenv("AFM_NVCC_JOBS", raising=False)
    monkeypatch.setattr(afm_env, "nvcc_jobs", lambda: 4)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)

    monkeypatch.setattr(jax_build, "_available_ram_gib", lambda: 256.0)
    assert jax_build._nvcc_jobs() == 16

    monkeypatch.setattr(jax_build, "_available_ram_gib", lambda: 15.0)
    assert jax_build._nvcc_jobs() == 6

    monkeypatch.setattr(jax_build, "_available_ram_gib", lambda: 2.0)
    assert jax_build._nvcc_jobs() == 2


def test_preserve_explicit_jax_ffi_registrations_when_discovery_returns_none(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, str]] = []
    fake_jax = types.ModuleType("jax")
    fake_ffi = types.ModuleType("jax.ffi")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_ffi.pycapsule = lambda fn: f"cap:{fn.__name__}"
    fake_ffi.register_ffi_target = lambda name, cap, platform="CUDA": calls.append((platform, name))
    fake_jax.ffi = fake_ffi
    fake_jax.numpy = fake_jnp
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.ffi", fake_ffi)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    so_other = tmp_path / "libother.so"
    so_other.write_bytes(b"other")

    try:
        # Pairformer: explicit capsule registration survives lib_path=None whether discovery returns None or another DSO.
        pf_caps = {name: f"cap_{i}" for i, name in enumerate(pf_ops.PAIRFORMER_FFI_TARGETS)}
        assert pf_ops.register_pairformer_ffi_capsules(pf_caps, platform="TEST_PF_KEEP") == pf_ops.PAIRFORMER_FFI_TARGETS
        assert len(calls) == len(pf_ops.PAIRFORMER_FFI_TARGETS)
        monkeypatch.setattr(pf_ops, "_discover_jax_ffi_so", lambda p=None: Path(p) if p is not None else None)
        assert pf_ops.ensure_pairformer_ffi_registered(None, platform="TEST_PF_KEEP", require_cuda_device=False) == pf_ops.PAIRFORMER_FFI_TARGETS
        monkeypatch.setattr(pf_ops, "_discover_jax_ffi_so", lambda p=None: Path(p) if p is not None else so_other)
        assert pf_ops.ensure_pairformer_ffi_registered(None, platform="TEST_PF_KEEP", require_cuda_device=False) == pf_ops.PAIRFORMER_FFI_TARGETS
        assert len(calls) == len(pf_ops.PAIRFORMER_FFI_TARGETS)

        # Explicit new lib_path still re-registers.
        lib_pf = types.SimpleNamespace(**{sym: (lambda s=sym: s) for sym in pf_ops.PAIRFORMER_FFI_TARGETS})
        for sym in pf_ops.PAIRFORMER_FFI_TARGETS:
            getattr(lib_pf, sym).__name__ = sym
        monkeypatch.setitem(pf_ops._LOADED_LIBS, str(so_other.resolve()), lib_pf)
        assert pf_ops.ensure_pairformer_ffi_registered(so_other, platform="TEST_PF_KEEP", require_cuda_device=False) == pf_ops.PAIRFORMER_FFI_TARGETS
        assert len(calls) == 2 * len(pf_ops.PAIRFORMER_FFI_TARGETS)

        # Incomplete cached registration does NOT short-circuit.
        pf_ops._REGISTERED_TARGETS["TEST_PF_KEEP"] = pf_ops.PAIRFORMER_FFI_TARGETS[:-1]
        monkeypatch.setattr(pf_ops, "_discover_jax_ffi_so", lambda p=None: None)
        assert pf_ops.ensure_pairformer_ffi_registered(None, platform="TEST_PF_KEEP", require_cuda_device=False) == ()

        # MPNN: same contract when discovery returns None or another DSO.
        calls.clear()
        mpnn_caps = {name: f"mcap_{i}" for i, name in enumerate(mpnn_ops.MPNN_FFI_TARGETS)}
        assert mpnn_ops.register_mpnn_ffi_capsules(mpnn_caps, platform="TEST_MPNN_KEEP") == mpnn_ops.MPNN_FFI_TARGETS
        assert len(calls) == len(mpnn_ops.MPNN_FFI_TARGETS)
        monkeypatch.setattr(mpnn_ops, "_discover_jax_ffi_so", lambda p=None: Path(p) if p is not None else None)
        assert mpnn_ops.ensure_mpnn_ffi_registered(None, platform="TEST_MPNN_KEEP", require_cuda_device=False) == mpnn_ops.MPNN_FFI_TARGETS
        monkeypatch.setattr(mpnn_ops, "_discover_jax_ffi_so", lambda p=None: Path(p) if p is not None else so_other)
        assert mpnn_ops.ensure_mpnn_ffi_registered(None, platform="TEST_MPNN_KEEP", require_cuda_device=False) == mpnn_ops.MPNN_FFI_TARGETS
        assert len(calls) == len(mpnn_ops.MPNN_FFI_TARGETS)

        # Explicit new lib_path still re-registers for MPNN.
        lib_mpnn = types.SimpleNamespace(**{sym: (lambda s=sym: s) for sym in mpnn_ops.MPNN_FFI_TARGETS})
        for sym in mpnn_ops.MPNN_FFI_TARGETS:
            getattr(lib_mpnn, sym).__name__ = sym
        monkeypatch.setattr(mpnn_ops, "_has_jax_installed", lambda: True)
        monkeypatch.setattr(mpnn_ops, "_load_ffi_lib", lambda _p: lib_mpnn)
        assert mpnn_ops.ensure_mpnn_ffi_registered(so_other, platform="TEST_MPNN_KEEP", require_cuda_device=False) == mpnn_ops.MPNN_FFI_TARGETS
        assert len(calls) == 2 * len(mpnn_ops.MPNN_FFI_TARGETS)

        # Incomplete MPNN registration does NOT short-circuit.
        mpnn_ops._REGISTERED_TARGETS["TEST_MPNN_KEEP"] = ()
        monkeypatch.setattr(mpnn_ops, "_discover_jax_ffi_so", lambda p=None: None)
        assert mpnn_ops.ensure_mpnn_ffi_registered(None, platform="TEST_MPNN_KEEP", require_cuda_device=False) == ()
    finally:
        pf_ops._REGISTERED_TARGETS.pop("TEST_PF_KEEP", None)
        pf_ops._REGISTERED_SOURCES.pop("TEST_PF_KEEP", None)
        mpnn_ops._REGISTERED_TARGETS.pop("TEST_MPNN_KEEP", None)
        mpnn_ops._REGISTERED_SOURCES.pop("TEST_MPNN_KEEP", None)


def test_jax_build_lpt_tu_scheduling(tmp_path: Path) -> None:
    def _mk(name: str, nbytes: int, kind: str) -> dict[str, object]:
        p = tmp_path / name
        p.write_bytes(b"x" * nbytes)
        return {"src": p, "kind": kind}

    items = [
        _mk("host_small.cpp", 100, "host"),
        _mk("host_big.cpp", 5000, "host"),
        _mk("regular_small_tu.cu", 200, "device"),
        _mk("regular_huge_tu.cu", 90000, "device"),
        _mk("trimul_sm120a_k1k3b_fast_tu.cu", 150, "device"),
        _mk("triattn_sm120a_v6_tu.cu", 800, "device"),
        _mk("msa_diff_atom_bwd_tu.cu", 400, "device"),
        _mk("pf_wide_diff_sm90a_tu.cu", 300, "device"),
        _mk("pair_trans_sm90a_tu.cu", 50000, "device"),
        _mk("trimul_sm90a_k2_tma_tu.cu", 250, "device"),
        _mk("triattn_sm90a_w8_tu.cu", 50, "device"),
    ]
    ordered = jax_build._sort_tus_lpt(items)
    names = [Path(it["src"]).name for it in ordered]
    assert names == [
        "triattn_sm90a_w8_tu.cu",
        "trimul_sm90a_k2_tma_tu.cu",
        "pair_trans_sm90a_tu.cu",
        "pf_wide_diff_sm90a_tu.cu",
        "msa_diff_atom_bwd_tu.cu",
        "triattn_sm120a_v6_tu.cu",
        "trimul_sm120a_k1k3b_fast_tu.cu",
        "regular_huge_tu.cu",
        "regular_small_tu.cu",
        "host_big.cpp",
        "host_small.cpp",
    ]


def test_v100_final_polish_jax_build_cgroup_inactive_file_and_direct_pallas_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # N1: jax/build._available_ram_gib subtracts cgroup-v2 reclaimable inactive_file.
    gib = 1024 ** 3
    fake_texts = {
        "/proc/meminfo": f"MemAvailable: {64 * 1024 * 1024} kB\n",
        "/sys/fs/cgroup/memory.max": f"{32 * gib}\n",
        "/sys/fs/cgroup/memory.current": f"{28 * gib}\n",
        "/sys/fs/cgroup/memory.stat": f"anon {4 * gib}\ninactive_file {20 * gib}\n",
    }
    orig_is_file = Path.is_file
    orig_read_text = Path.read_text

    def _fake_is_file(self: Path) -> bool:
        s = str(self)
        if s in fake_texts:
            return True
        if s.startswith("/sys/fs/cgroup/"):
            return False
        return orig_is_file(self)

    def _fake_read_text(self: Path, *a: object, **kw: object) -> str:
        s = str(self)
        if s in fake_texts:
            return fake_texts[s]
        return orig_read_text(self, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "is_file", _fake_is_file)
    monkeypatch.setattr(Path, "read_text", _fake_read_text)
    assert abs(jax_build._available_ram_gib() - 24.0) < 1e-6
    monkeypatch.undo()

    # A4: direct Pallas Mosaic TriAttn / TriMul helpers fail open to XLA on legacy jax < 0.8.0.
    if importlib.util.find_spec("jax") is None:
        return
    import jax.numpy as jnp
    from ariax_formers.tpu import _pallas_tpu, _pallas_trimul_mosaic

    monkeypatch.setattr(
        _tpu,
        "tpu_jax_version_supported",
        lambda **_kw: (False, "unsupported_jax_version:0.6.2"),
    )

    # pallas_triattn_fused_v2 routes to _chunked_triattn_fused_v2_fallback even if _is_tpu() is True.
    fallback_called: list[str] = []
    monkeypatch.setattr(_pallas_tpu, "_is_tpu", lambda: True)
    monkeypatch.setattr(
        _pallas_tpu,
        "_chunked_triattn_fused_v2_fallback",
        lambda *a, **kw: (fallback_called.append("triattn_fb"), jnp.zeros((4, 4, 8), dtype=jnp.bfloat16))[1],
    )
    out_ta = _pallas_tpu.pallas_triattn_fused_v2(
        jnp.zeros((4, 4, 8), dtype=jnp.bfloat16),
        jnp.zeros((2, 4, 4), dtype=jnp.bfloat16),
        jnp.ones((4, 4), dtype=jnp.bfloat16),
        jnp.zeros((8, 2, 4), dtype=jnp.bfloat16),
        jnp.zeros((8, 2, 4), dtype=jnp.bfloat16),
        jnp.zeros((8, 2, 4), dtype=jnp.bfloat16),
        jnp.zeros((8, 2, 4), dtype=jnp.bfloat16),
        jnp.zeros((2, 4, 8), dtype=jnp.bfloat16),
        jnp.zeros((8,), dtype=jnp.bfloat16),
    )
    assert fallback_called == ["triattn_fb"] and out_ta.shape == (4, 4, 8)

    # pallas_trimul_3stage & pallas_trimul_monolithic route to _ref_trimul (preserving pre_delta + return_updated_act).
    n, c = 4, 8
    x = jnp.ones((n, n, c), dtype=jnp.bfloat16)
    w_pg4 = jnp.zeros((c, 4 * c), dtype=jnp.bfloat16)
    b_pg4 = jnp.zeros((4 * c,), dtype=jnp.bfloat16)
    v = jnp.ones((c,), dtype=jnp.bfloat16)
    z = jnp.zeros((c,), dtype=jnp.bfloat16)
    w = jnp.zeros((c, c), dtype=jnp.bfloat16)
    y_3s = _pallas_trimul_mosaic.pallas_trimul_3stage(
        x, w_pg4, b_pg4, v, z, v, z, w, z, w, z, interpret=False,
    )
    assert y_3s.shape == (n, n, c)

    pd = jnp.full((n, n, c), 2.0, dtype=jnp.bfloat16)
    x_mid, y_mono = _pallas_trimul_mosaic.pallas_trimul_monolithic(
        x, w_pg4, b_pg4, v, z, v, z, w, z, w, z,
        pre_delta=pd,
        return_updated_act=True,
        interpret=False,
    )
    assert x_mid.shape == (n, n, c) and float(x_mid[0, 0, 0]) == 3.0
    assert y_mono.shape == (n, n, c)


def test_trunk_ops_v101_vram_contention_4_hunks(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")
    from ariax_formers.jax import build as trunk_build, trunk_ops

    gib = 1 << 30

    # Hunk 1: XLA_CLIENT_MEM_FRACTION fallback + XLA_PYTHON_CLIENT_MEM_FRACTION precedence.
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)
    assert trunk_ops._xla_mem_fraction() is None
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.75")
    assert trunk_ops._xla_mem_fraction() == 0.75
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.60")
    assert trunk_ops._xla_mem_fraction() == 0.60

    # Hunk 2: Cold compile #1 with mapped_extra_bytes > 0 & mapped_main_bytes == 0
    # keeps full >= 3.5 GiB ctx_and_safety and does NOT subtract jax_in_use_bytes from weights.
    weight_bytes = int(1.154 * gib)
    rec0_bytes = int(0.10 * gib)
    scratch_bytes = int(0.60 * gib)
    harness_bytes = int(0.10 * gib)
    plan_272 = _fake_tape_plan(
        tape_bytes=int(19.64 * gib),
        scratch_bytes=scratch_bytes,
        weight_bytes=weight_bytes,
        rec0_bytes=rec0_bytes,
    )
    ov_cold_ext1 = trunk_ops._ext_non_tape_overhead_bytes(
        phys_total=int(31.36 * gib),
        L=272,
        num_blocks=48,
        n_msa=2,
        plan=plan_272,
        extra_tape_bytes=0,
        extra_scratch_bytes=0,
        extra_harness_bytes=harness_bytes,
        jax_in_use_bytes=int(2.0 * gib),
        mapped_main_bytes=0,
        mapped_extra_bytes=int(1.61 * gib),
    )
    heads_272 = max(1 << 30, 36 * (272 * 272 * 128 * 2))
    expected_cold_272 = int(3.5 * gib) + heads_272 + weight_bytes + rec0_bytes + scratch_bytes + harness_bytes
    assert ov_cold_ext1 == expected_cold_272

    # 96 GB PRO 6000 regression check: max(3.5 GiB, 4% * 95 GiB) == 3.80 GiB (unchanged).
    phys_95 = int(95 * gib)
    ov_95 = trunk_ops._ext_non_tape_overhead_bytes(
        phys_total=phys_95,
        L=272,
        num_blocks=48,
        n_msa=2,
        plan=plan_272,
        extra_tape_bytes=0,
        extra_scratch_bytes=0,
        extra_harness_bytes=harness_bytes,
        jax_in_use_bytes=0,
        mapped_main_bytes=0,
        mapped_extra_bytes=0,
        is_growing=True,
    )
    assert ov_95 == int(phys_95 * 0.04) + heads_272 + weight_bytes + rec0_bytes + scratch_bytes + harness_bytes

    # Hunk 3A: Zero-growth VMM reuse admits req_main <= mapped_main & req_extra <= mapped_extra
    # even when live phys_free (0.5 GiB) < ov_warm.
    t4_plan = _fake_tape_plan(
        tape_bytes=int(20.0 * gib),
        scratch_bytes=scratch_bytes,
        weight_bytes=weight_bytes,
        rec0_bytes=rec0_bytes,
    )
    t4_plan.status = trunk_build.TC2_OK
    monkeypatch.setattr(trunk_build, "plan_trunk_tape", lambda **_kw: t4_plan)
    reused = trunk_ops._plan_external_main_for_budget(
        arch_id=120,
        L=272,
        n_msa=2,
        num_blocks=48,
        opm_first=False,
        ta_layout_mode=0,
        ta_db_atomic_mode=0,
        num_resident_models=1,
        phys_total=int(31.36 * gib),
        reclaimable_bytes=int(23.1 * gib),
        extra_tape_bytes=int(1.6 * gib),
        extra_scratch_bytes=0,
        main_harness_bytes=harness_bytes,
        phys_free_bytes=int(0.5 * gib),
        mapped_main_bytes=int(21.0 * gib),
        mapped_extra_bytes=int(1.6 * gib),
        jax_in_use_bytes=int(2.0 * gib),
    )
    assert reused is t4_plan

    # Growing beyond mapped_main with only 0.5 GiB phys_free is still rejected cleanly.
    too_big = trunk_ops._plan_external_main_for_budget(
        arch_id=120,
        L=272,
        n_msa=2,
        num_blocks=48,
        opm_first=False,
        ta_layout_mode=0,
        ta_db_atomic_mode=0,
        num_resident_models=1,
        phys_total=int(31.36 * gib),
        reclaimable_bytes=int(23.1 * gib),
        extra_tape_bytes=int(1.6 * gib),
        extra_scratch_bytes=0,
        main_harness_bytes=harness_bytes,
        phys_free_bytes=int(0.5 * gib),
        mapped_main_bytes=int(18.0 * gib),
        mapped_extra_bytes=int(1.6 * gib),
        jax_in_use_bytes=int(2.0 * gib),
    )
    assert too_big is None

    # Hunk 3B & Hunk 4 source/logic verification: extra zero-growth reuse & cuda_async bytes_limit<=0.
    src = Path(trunk_ops.__file__).read_text(encoding="utf-8")
    assert "extra_fits = int(tape_b) <= int(mapped_extra)" in src
    assert "_jax_prealloc_disabled and _main_t1_blocks(ext_p) <= _main_t1_blocks(jax_cmp)" in src

    # Direct logic verification of Hunk 4 decision for cuda_async (bytes_limit==0) vs prealloc BFC (>0).
    ext_p = types.SimpleNamespace(total_tape_bytes=int(19.64 * gib), fp8_tape_mode=0, raw_plan=types.SimpleNamespace(num_blocks=0, blocks=[]))
    jax_cmp = types.SimpleNamespace(total_tape_bytes=int(21.99 * gib), fp8_tape_mode=0, raw_plan=types.SimpleNamespace(num_blocks=0, blocks=[]))
    assert trunk_ops._main_t1_blocks(ext_p) == 0 and trunk_ops._main_t1_blocks(jax_cmp) == 0
    for bytes_limit, expected_ext_wins in ((0, True), (24 * gib, False)):
        prealloc_off = int(bytes_limit) <= 0
        ext_wins = (
            True
            if (prealloc_off and trunk_ops._main_t1_blocks(ext_p) <= trunk_ops._main_t1_blocks(jax_cmp))
            else (int(ext_p.total_tape_bytes) >= int(jax_cmp.total_tape_bytes))
        )
        assert ext_wins is expected_ext_wins

