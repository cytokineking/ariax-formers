# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Regression tests for monomer T0 OOM, sm_90a Extra-MSA opm_first=0, and Metal _verify_flash_attn fixes."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bug1_monomer_t0_accepts_oom_with_valid_scratch_and_reclaims_ext(monkeypatch):
    """evoformer_48_monomer_t0_fwd must pass include_ext_reclaim=True, dev_ord and accept TC2_ERR_OOM with valid scratch."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from ariax_formers.jax import build as trunk_build
    from ariax_formers.jax import monomer_trunk, trunk_ops

    plan_calls: list[dict] = []

    def _fake_ensure_trunk_registered(*, cc=None, cmdbuf=True):
        fake_lib = SimpleNamespace(tc2_trunk_extra_scratch_bytes=lambda l, s, full: 4096)
        return fake_lib, "sm89", 2

    def _fake_plan_for_call(*args, **kwargs):
        plan_calls.append({"args": args, "kwargs": kwargs})
        return SimpleNamespace(status=trunk_build.TC2_ERR_OOM, peak_scratch_bytes=1 << 24)

    ffi_calls: list[tuple[str, dict]] = []

    def _fake_ffi_call(target_name, out_types, **ffi_kw):
        def _inner(*inputs, **attrs):
            ffi_calls.append((target_name, attrs))
            return tuple(jnp.zeros(spec.shape, dtype=spec.dtype) for spec in out_types)

        return _inner

    monkeypatch.setattr(trunk_ops, "ensure_trunk_registered", _fake_ensure_trunk_registered)
    monkeypatch.setattr(trunk_ops, "_unwrap_stage_slab_provenance", lambda slab, *a, **k: slab)
    monkeypatch.setattr(trunk_ops, "fp8_enabled", lambda: False)
    monkeypatch.setattr(trunk_ops, "_plan_for_call", _fake_plan_for_call)
    monkeypatch.setattr(trunk_ops, "_target_name", lambda name, **kw: f"{name}_test")
    monkeypatch.setattr(trunk_ops, "capture_run_flags", lambda: 0)
    monkeypatch.setattr(jax.ffi, "ffi_call", _fake_ffi_call)

    L, S, nb = 64, 1, 4
    m_in = jnp.zeros((S, L, 256), jnp.bfloat16)
    z_in = jnp.zeros((L, L, 128), jnp.bfloat16)
    sm = jnp.ones((L,), jnp.uint8)
    mm = jnp.ones((S, L), jnp.uint8)
    slab = jnp.zeros((1024,), jnp.uint8)

    m_out, z_out = monomer_trunk.evoformer_48_monomer_t0_fwd(
        m_in, z_in, sm, mm, slab, num_blocks=nb, use_dropout=False
    )
    assert m_out.shape == (S, L, 256)
    assert z_out.shape == (L, L, 128)
    assert len(plan_calls) == 1
    assert plan_calls[0]["kwargs"].get("include_ext_reclaim") is True
    assert plan_calls[0]["kwargs"].get("dev_ord") == 2
    assert len(ffi_calls) == 1

    # Invalid plan status or zero scratch must still fail loudly.
    monkeypatch.setattr(
        trunk_ops,
        "_plan_for_call",
        lambda *a, **k: SimpleNamespace(status=trunk_build.TC2_ERR_INVALID_ARG, peak_scratch_bytes=1 << 24),
    )
    with pytest.raises(RuntimeError, match="Monomer T0 tape plan failed"):
        monomer_trunk.evoformer_48_monomer_t0_fwd(m_in, z_in, sm, mm, slab, num_blocks=nb)

    monkeypatch.setattr(
        trunk_ops,
        "_plan_for_call",
        lambda *a, **k: SimpleNamespace(status=trunk_build.TC2_ERR_OOM, peak_scratch_bytes=0),
    )
    with pytest.raises(RuntimeError, match="Monomer T0 tape plan failed"):
        monomer_trunk.evoformer_48_monomer_t0_fwd(m_in, z_in, sm, mm, slab, num_blocks=nb)


def test_bug2_sm90_extra_msa_opm_first_0_passes_validation():
    """Hopper sm_90a L=464, n_extra=4, preset=T0, opm_first=0 must pass validate_extra_blocks_tape."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler found")

    src = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "aux_evo_engine.hpp"
#include "tc2_tape_planner.hpp"
#include "tc2_weight_layout.hpp"

extern "C" {
Tc2Status tc2_t64_launch_tm_fwd(void*, int, void*, uint64_t, const void*, uint8_t, uint8_t, uint8_t, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, void*, void*, void*, void*, void*, int, float, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_tm_bwd(void*, int, void*, uint64_t, const void*, uint8_t, uint8_t, uint8_t, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, const void*, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, int, float, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_ta_fwd(void*, const void*, uint8_t, uint8_t, uint8_t, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, void*, void*, void*, void*, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_ta_bwd(void*, const void*, uint8_t, uint8_t, uint8_t, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_pt_fwd(void*, const void*, uint8_t, uint8_t, const void*, void*, const uint8_t*, void*, void*, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_pt_bwd(void*, const void*, uint8_t, uint8_t, const void*, const void*, void*, const uint8_t*, const void*, const void*, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_ln_fwd(void*, const void*, const void*, const void*, void*, void*, const uint8_t*, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_ln_bwd(void*, const void*, const void*, const void*, const void*, void*, const uint8_t*, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_tail_fwd(void*, int, void*, uint64_t, const void*, const void*, void*, void*, void*, const uint8_t*, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_tail_bwd(void*, int, void*, uint64_t, const void*, const void*, const void*, void*, void*, const uint8_t*, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_add_bf16(void*, const void*, const void*, void*, const uint8_t*, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_opm_bias_add(void*, const void*, const float*, const uint8_t*, const uint8_t*, uint32_t*, void*, int, int, uint8_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_check_empty_mask(void*, const uint8_t*, uint32_t*, uint64_t, uint8_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_cond_accum_bf16(void*, void*, const void*, const uint32_t*, uint64_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_gate_on_flag(void*, void*, uint64_t, const uint32_t*) { return TC2_OK; }
Tc2Status tc2_t64_launch_masked_copy_bf16(void*, void*, const void*, const uint8_t*, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_c128_pad_pair(void*, const void*, void*, const uint8_t*, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_c128_unpad_pair(void*, const void*, void*, const uint8_t*, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_c128_pad_mask_keep(void*, const uint8_t*, uint8_t*, const uint8_t*, uint8_t*, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_copy_async(void*, void*, const void*, uint64_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_zero_async(void*, void*, uint64_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_tm_fwd_batch(void*, int, void*, uint64_t, void*, uint64_t, const void*, uint8_t, uint8_t, uint8_t, const void*, int64_t, void*, int64_t, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, const float*, void*, int64_t, int64_t, void*, int64_t, void*, int64_t, void*, int64_t, void*, int64_t, void*, int64_t, int, int, float, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_tm_bwd_batch(void*, int, void*, uint64_t, const void*, uint8_t, uint8_t, uint8_t, const void*, int64_t, const void*, int64_t, void*, int64_t, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, const float*, const void*, int64_t, int64_t, const void*, int64_t, const void*, int64_t, const void*, int64_t, const void*, int64_t, const void*, int64_t, void*, void*, void*, void*, int, int, float, float, uint8_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_ta_fwd_batch(void*, const void*, uint8_t, uint8_t, uint8_t, const void*, int64_t, void*, int64_t, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, const float*, void*, int64_t, void*, int64_t, void*, int64_t, void*, int64_t, void*, int64_t, int, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_ta_bwd_batch(void*, const void*, uint8_t, uint8_t, uint8_t, const void*, int64_t, const void*, int64_t, void*, int64_t, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, const float*, const void*, int64_t, const void*, int64_t, const void*, int64_t, const void*, int64_t, const void*, int64_t, void*, void*, void*, void*, int, int, float, void*) { return TC2_OK; }
Tc2Status tc2_t64_launch_pt_fwd_batch(void*, const void*, uint8_t, uint8_t, const void*, int64_t, void*, int64_t, const uint8_t*, void*, int64_t, void*, int64_t, int, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_pt_bwd_batch(void*, const void*, uint8_t, uint8_t, const void*, int64_t, const void*, int64_t, void*, int64_t, const uint8_t*, const void*, int64_t, const void*, int64_t, int, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_masked_copy_batch(void*, void*, int64_t, const void*, int64_t, const uint8_t*, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_tail_fwd_batch(void*, int, void*, uint64_t, const void*, const void*, int64_t, void*, int64_t, void*, int64_t, void*, void*, void*, void*, const uint8_t*, int, int, float) { return TC2_OK; }
Tc2Status tc2_t64_launch_ln_bwd_batch(void*, const void*, const void*, int64_t, const void*, const void*, int64_t, void*, int64_t, const uint8_t*, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_c128_pad_keep_batch(void*, const uint8_t*, uint8_t*, int, int, int) { return TC2_OK; }
Tc2Status tc2_t64_launch_pad_c64_batch(void*, const void*, void*, uint32_t, uint32_t, uint32_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_unpad_c64_batch(void*, const void*, void*, uint32_t, uint32_t, uint32_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_pad_pm2d(void*, const uint8_t*, uint8_t*, uint32_t, uint32_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_pad_keep(void*, const uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t) { return TC2_OK; }
Tc2Status tc2_t64_launch_pad_mask(void*, const uint8_t*, uint8_t*, uint32_t, uint32_t) { return TC2_OK; }
}

static Tc2Status mock_tm_fwd(const Tc2TriMulFwdArgs*) { return TC2_OK; }
static Tc2Status mock_ta_fwd(const Tc2TriAttnFwdArgs*) { return TC2_OK; }
static Tc2Status mock_pt_fwd(const Tc2PairTransFwdArgs*) { return TC2_OK; }

int main() {
  const uint32_t lens[] = {200u, 320u, 464u, 480u, 640u};
  const uint8_t opms[] = {0u, 1u};
  const uint32_t presets[] = {TC2_TAPE_TIER_0_NONE, TC2_TAPE_TIER_1_CKPT_ONLY, TC2_TAPE_TIER_4_FULL_SAVE};

  Tc2ArchOps ops{};
  ops.abi_version = TC2_TRUNK_ABI_VERSION;
  ops.arch_id = TC2_ARCH_SM90A;
  ops.trimul_fwd = &mock_tm_fwd;
  ops.triattn_fwd = &mock_ta_fwd;
  ops.pair_trans_fwd = &mock_pt_fwd;

  for (uint32_t L : lens) {
    for (uint8_t opm_first : opms) {
      for (uint32_t preset : presets) {
        Tc2TapePlanRequest req{};
        req.arch_id = TC2_ARCH_SM90A;
        req.L = L;
        req.N_msa = 1u;
        req.num_blocks = 4u;
        req.preset = preset;
        req.total_vram_bytes = 80ULL << 30;
        req.free_vram_bytes = 80ULL << 30;
        req.workers_per_gpu = 1u;
        req.num_resident_models = 1u;
        req.multi_state_count = 1u;
        req.opm_first = opm_first;

        Tc2TapePlan plan{};
        Tc2Status pst = tc2_trunk_plan_tape(&req, &plan);
        if (pst != TC2_OK) {
          std::fprintf(stderr, "plan failed L=%u opm=%u preset=%u st=%d\n", L, opm_first, preset, int(pst));
          return 1;
        }
        uint64_t sc_b = 0;
        Tc2Status sst = tc2_trunk_extra_msa_scratch_bytes(L, 4u, &plan, &sc_b);
        if (sst != TC2_OK || sc_b == 0) {
          std::fprintf(stderr, "scratch failed L=%u opm=%u preset=%u st=%d\n", L, opm_first, preset, int(sst));
          return 2;
        }

        // Verify mock launch passes validate_extra_blocks_tape cleanly (virtual non-overlapping bases).
        const uint64_t z_b = static_cast<uint64_t>(L) * L * 128ULL * 2ULL;
        const uint64_t slab_b = tc2::trunk::wl_total_slab_bytes(TC2_ARCH_SM90A, 4u);
        uintptr_t base = 0x100000000ULL;
        auto alloc_ptr = [&](uint64_t bytes) -> void* {
          base = (base + 4095ULL) & ~4095ULL;
          void* p = reinterpret_cast<void*>(base);
          base += bytes + 4096ULL;
          return p;
        };

        Tc2WeightSlabHeader hdr{};
        Tc2BlockWeightOffsets blks[4]{};
        hdr.magic = TC2_WEIGHT_SLAB_MAGIC;
        hdr.abi_version = TC2_TRUNK_ABI_VERSION;
        hdr.arch_id = TC2_ARCH_SM90A;
        hdr.num_blocks = 4u;
        hdr.alignment = TC2_WEIGHT_SLAB_ALIGN;
        hdr.total_bytes = slab_b;
        hdr.blocks_table_offset = tc2::trunk::wl_table_offset();
        hdr.data_offset = tc2::trunk::wl_data_offset(4u);
        hdr.flags = TC2_WFLAG_HALF_SWAPPED_INCOMING | TC2_WFLAG_PRETRANSPOSED_BWD |
                    TC2_WFLAG_BF16_GEMMS | TC2_WFLAG_FP32_LN_BIAS | TC2_WFLAG_ZERO_FP32_GEMM_DUP;
        for (uint32_t b = 0; b < 4u; ++b) {
          blks[b] = tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, 4u, b);
        }

        const bool save = (preset != TC2_TAPE_TIER_0_NONE);
        Tc2ExecContext ctx{};
        ctx.arch_id = TC2_ARCH_SM90A;
        ctx.weight_slab_base = alloc_ptr(slab_b);
        ctx.scratch_ptr = alloc_ptr(sc_b);
        ctx.scratch_bytes = sc_b;
        ctx.cublas_ws_ptr = alloc_ptr(TC2_CUBLAS_WS_BYTES);
        ctx.cublas_ws_bytes = TC2_CUBLAS_WS_BYTES;
        if (save) {
          ctx.tape_base = alloc_ptr(plan.total_tape_bytes);
          ctx.tape_bytes = plan.total_tape_bytes;
        }

        Tc2Dims dims{};
        dims.L = L;
        dims.N_msa = 1u;
        dims.C_z = 128u;
        dims.N_extra = 4u;
        dims.opm_first = opm_first;
        dims.empty_extra_msa = 1u;

        Tc2MaskViews masks{};
        masks.seq_mask_u8 = static_cast<const uint8_t*>(alloc_ptr(L));
        masks.msa_mask_u8 = static_cast<const uint8_t*>(alloc_ptr(L));
        masks.L = L;
        masks.N_msa = 1u;

        Tc2ExtraMsaRunArgs eargs{};
        eargs.ctx = &ctx;
        eargs.dims = &dims;
        eargs.masks = &masks;
        eargs.plan = &plan;
        eargs.z_in_bf16 = alloc_ptr(z_b);
        eargs.z_out_bf16 = alloc_ptr(z_b);
        eargs.dev_err_flag_u32 = static_cast<uint32_t*>(alloc_ptr(sizeof(uint32_t)));
        eargs.eps_tm_in = 1e-5f;
        eargs.eps_tm_out = 1e-5f;
        eargs.eps_ta = 1e-5f;
        eargs.eps_pt = 1e-5f;
        eargs.use_dropout = 0u;
        eargs.save_for_bwd = save ? 1u : 0u;
        eargs.use_bf16_opm_denom = 1u;
        eargs.weight_slab_bytes = slab_b;
        eargs.host_weight_header = &hdr;
        eargs.host_block_weights = blks;

        Tc2Status fst = tc2_trunk_extra_msa_fwd(&ops, &eargs);
        if (fst != TC2_OK) {
          std::fprintf(stderr, "extra_msa_fwd FAILED L=%u opm=%u preset=%u st=%d tm_l_pad=%u\n",
                       L, opm_first, preset, int(fst), plan.blocks[0].tm_l_pad);
          return 3;
        }
      }
    }
  }
  return 0;
}
'''
    with tempfile.TemporaryDirectory(prefix="afm_tc2_bug2_") as td:
        td_path = Path(td)
        main_cpp = td_path / "test_bug2.cpp"
        exe = td_path / "test_bug2"
        main_cpp.write_text(src)
        cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'csrc/core/abi'}",
            f"-I{REPO_ROOT / 'csrc/core/core'}",
            f"-I{REPO_ROOT / 'csrc/core/engine'}",
            str(REPO_ROOT / "csrc/core/core/tc2_tape_planner.cpp"),
            str(REPO_ROOT / "csrc/core/engine/aux_evo_engine.cpp"),
            str(main_cpp),
            "-o",
            str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Compile failed:\n{res.stderr}"
        run_res = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run_res.returncode == 0, f"Runtime check failed:\n{run_res.stderr}"


def test_bug3_metal_verify_flash_attn_calls_ensure_lazy_ops(monkeypatch):
    """_verify_flash_attn must call _ensure_lazy_ops() before running self-test cases."""
    from ariax_formers.metal import _accel_metal

    order: list[str] = []

    monkeypatch.setattr(_accel_metal, "_ensure_jax", lambda: order.append("ensure_jax"))
    monkeypatch.setattr(_accel_metal, "_ensure_lazy_ops", lambda: order.append("ensure_lazy_ops"))
    monkeypatch.setattr(_accel_metal, "_active_metal_device_key", lambda: "test-dev")
    monkeypatch.setattr(_accel_metal, "_selftest_kernel_env_fingerprint", lambda: "test-fp")
    monkeypatch.setattr(_accel_metal, "load_cached_selftest", lambda _k: None)
    monkeypatch.setattr(_accel_metal, "store_cached_selftest", lambda _k, _v: None)
    monkeypatch.setattr(_accel_metal, "_FLASH_SELFTEST_CACHE", {})
    monkeypatch.setattr(_accel_metal, "_FLASH_SELFTEST_SHAPES", ((1, 16, 4),))

    class _DummyCtx:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(_accel_metal, "jax", SimpleNamespace(ensure_compile_time_eval=lambda: _DummyCtx()))

    def _fake_case(*a, **kw):
        order.append("run_case")
        return True

    monkeypatch.setattr(_accel_metal, "_run_flash_selftest_case", _fake_case)

    assert _accel_metal._verify_flash_attn("tri_attn", 32, False) is True
    assert "ensure_lazy_ops" in order
    assert order.index("ensure_jax") < order.index("ensure_lazy_ops") < order.index("run_case")


@pytest.mark.parametrize("prealloc_val", ("false", "0", "no", "off", "FALSE"))
def test_vram_budget_clamps_under_preallocate_false_and_preserves_bfc(
    monkeypatch: pytest.MonkeyPatch,
    prealloc_val: str,
) -> None:
    """Under XLA_PYTHON_CLIENT_PREALLOCATE=false with BFC (limit > 0), clamp free to
    phys_free + reclaim minus max(3 GiB, 10% total) non-tape XLA headroom."""
    pytest.importorskip("jax")
    from ariax_formers.jax import build as trunk_build
    from ariax_formers.jax import trunk_ops

    gib = 1 << 30
    fake_dev = SimpleNamespace(
        id=0,
        memory_stats=lambda: {"bytes_limit": 72 * gib, "bytes_in_use": 2 * gib},
    )
    monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: fake_dev)
    monkeypatch.setattr(trunk_ops, "_gpu_device_for_ordinal", lambda _ord: fake_dev)
    monkeypatch.setattr(trunk_ops, "_target_cuda_ordinal", lambda _dev: 0)
    monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (18 * gib, 96 * gib))
    monkeypatch.setattr(trunk_ops, "_same_process_ext_mapped_bytes", lambda _ord, slots: 4 * gib if slots else 0)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)

    # 1) Preallocate disabled: shared-GPU external tenant holds 76 GiB -> clamp 70 GiB down to
    #    18 GiB minus max(3 GiB, 10% * 96 GiB) non-tape XLA headroom.
    reserve = max(int(3.0 * gib), int(96 * gib * 0.10))
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", prealloc_val)
    tot, free = trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO)
    assert tot == 96 * gib
    assert free == 18 * gib - reserve

    # 2) Same-process reclaimable ext tape adds to physical availability (18 + 4 - reserve).
    tot_r, free_r = trunk_ops._resolve_vram_budget(
        preset=trunk_build.TC2_TAPE_TIER_AUTO, reclaim_slots=(0,)
    )
    assert tot_r == 96 * gib
    assert free_r == 22 * gib - reserve

    # 3) Zero physical free still floors at 1 (never returns C ABI sentinel 0).
    monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (0, 96 * gib))
    _, free_zero = trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO)
    assert free_zero == 1

    # 4) When physical free exceeds eff_limit - in_use, BFC limit still governs.
    monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (84 * gib, 96 * gib))
    fake_dev_small = SimpleNamespace(
        id=0,
        memory_stats=lambda: {"bytes_limit": 48 * gib, "bytes_in_use": 10 * gib},
    )
    monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: fake_dev_small)
    _, free_capped = trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO)
    assert free_capped == 38 * gib

    # 5) Explicit free_vram_bytes override is never clamped.
    _, free_explicit = trunk_ops._resolve_vram_budget(
        preset=trunk_build.TC2_TAPE_TIER_AUTO, free_vram_bytes=55 * gib
    )
    assert free_explicit == 55 * gib

    # 6) Preallocated BFC (unset or "true") preserves existing eff_limit - in_use behavior.
    monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: fake_dev)
    monkeypatch.setattr(trunk_ops, "_cuda_mem_get_info", lambda *_a: (18 * gib, 96 * gib))
    for keep_val in (None, "true", "1"):
        if keep_val is None:
            monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
        else:
            monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", keep_val)
        tot_bfc, free_bfc = trunk_ops._resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_AUTO)
        assert tot_bfc == 96 * gib
        assert free_bfc == 70 * gib

    # 7) cuda_async (limit == 0) path remains unchanged.
    fake_async = SimpleNamespace(id=0, memory_stats=lambda: {"bytes_limit": 0, "bytes_in_use": 0})
    monkeypatch.setattr(trunk_ops, "_target_cuda_device", lambda: fake_async)
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", prealloc_val)
    tot_a, free_a = trunk_ops._resolve_vram_budget(
        preset=trunk_build.TC2_TAPE_TIER_AUTO, reclaim_slots=(0,)
    )
    assert tot_a == 96 * gib
    assert free_a == 22 * gib


def test_af2_fail_open_soft_flag_contract_under_env_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct _fail_open(soft=True) logs without raising even when AFM_AUTO_PATCH_STRICT=1."""
    from ariax_formers.plugins import _af2_common as af2c

    monkeypatch.setenv("AFM_AUTO_PATCH_STRICT", "1")
    af2c._reset_logged_reasons()

    # Soft skips never raise under env strict, while hard sites still enforce AFM_AUTO_PATCH_STRICT=1.
    af2c._fail_open("bindcraft2", "extra:mask_not_proven_empty", strict=False, soft=True)
    with pytest.raises(RuntimeError, match="strict failure: extra:unsupported_cfg"):
        af2c._fail_open("bindcraft2", "extra:unsupported_cfg", strict=False)


def test_af2_soft_fail_open_extra_mask_not_proven_empty_under_env_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit soft skips like extra:mask_not_proven_empty must not raise when AFM_AUTO_PATCH_STRICT=1."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from ariax_formers.jax import prng_compat
    from ariax_formers.plugins import _af2_common as af2c
    from ariax_formers.plugins import _slab_cache

    monkeypatch.setenv("AFM_AUTO_PATCH_STRICT", "1")
    af2c._reset_logged_reasons()

    # End-to-end _wrap_layer_stack check matching activate(targets=["bindcraft2"], strict=True).
    class _FakeEvoIter:
        is_extra_msa = True
        config = SimpleNamespace(outer_product_mean=SimpleNamespace(first=True))

    class _FakeBackend:
        name = "cuda"
        supports_coarse_trunk = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def is_native_enabled(self) -> bool:
            return True

        def supports_zero_copy_pair_step(self) -> bool:
            return False

    def _orig_ls(n, *a, **kw):
        def _iter(fn):
            def _call(act, sk):
                return ("orig_fallback", act, sk)

            return _call

        return _iter

    fake_frame = SimpleNamespace(
        params={}, params_frozen=True, rng_stack=None, counter_stack=None, used_names_stack=None
    )
    monkeypatch.setattr(af2c, "_check_base_eligibility", lambda **_kw: (True, "ok", fake_frame))
    monkeypatch.setattr(af2c, "_infer_model_family", lambda *_a, **_kw: "multimer")
    monkeypatch.setattr(af2c, "_check_extra_msa_config", lambda *_a, **_kw: (True, "ok"))

    gc = SimpleNamespace(empty_extra_msa=False, bfloat16=True, use_cueq=False)
    ctx = af2c._TraceMeta(
        embed_ctx=af2c._EmbedCallCtx(
            evo_module=None,
            frame=fake_frame,
            module_obj=None,
            batch={"extra_msa_mask": jnp.ones((4, 8), dtype=jnp.float32)},
            seq_mask=jnp.ones((8,), dtype=jnp.float32),
            config=SimpleNamespace(),
            global_config=gc,
            is_training=False,
            plugin_name="bindcraft2",
            strict=True,
            extra_empty_token=None,
            prepacked_hk_consumed=False,
        )
    )
    evo_iter = _FakeEvoIter()
    masks = {"msa": jnp.ones((4, 8), dtype=jnp.float32), "pair": jnp.ones((8, 8), dtype=jnp.float32)}

    def _closure():
        return (evo_iter, masks)

    wrapped_ls = af2c._wrap_layer_stack(_orig_ls, plugin_name="bindcraft2", strict=True)
    slabs = _slab_cache.PackedModelSlabs(extra=None)
    with af2c.override_af2_backend(_FakeBackend()), af2c._trace_meta_scope(ctx), _slab_cache.trace_slab_scope((None, 0), slabs):
        out = wrapped_ls(4)(_closure)(
            {"msa": jnp.zeros((4, 8, 64), dtype=jnp.bfloat16), "pair": jnp.zeros((8, 8, 128), dtype=jnp.bfloat16)},
            prng_compat.SafeKey(jax.random.PRNGKey(0)),
        )
    assert out[0] == "orig_fallback"

    # Hard config error when mask IS empty must STILL raise under strict=True / AFM_AUTO_PATCH_STRICT=1.
    monkeypatch.setattr(af2c, "_check_extra_msa_config", lambda *_a, **_kw: (False, "bad_extra_cfg"))
    masks_empty = {"msa": jnp.zeros((0, 8), dtype=jnp.float32), "pair": jnp.ones((8, 8), dtype=jnp.float32)}

    def _closure_empty():
        return (evo_iter, masks_empty)

    with af2c.override_af2_backend(_FakeBackend()), af2c._trace_meta_scope(ctx), _slab_cache.trace_slab_scope((None, 0), slabs):
        with pytest.raises(RuntimeError, match="strict failure: extra:bad_extra_cfg"):
            wrapped_ls(4)(_closure_empty)(
                {"msa": jnp.zeros((0, 8, 64), dtype=jnp.bfloat16), "pair": jnp.zeros((8, 8, 128), dtype=jnp.bfloat16)},
                prng_compat.SafeKey(jax.random.PRNGKey(0)),
            )
