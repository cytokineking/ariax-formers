"""Phase 2A Deep-MSA T0 engine verification tests (CPU-only)."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root
from ariax_formers.jax import build as trunk_build
from ariax_formers.plugins import _af2_common as af2c


def _available_cxx_compilers() -> list[str]:
    found: list[str] = []
    for name in ("clang++", "g++-16"):
        path = shutil.which(name)
        if path:
            found.append(path)
    if not found:
        fallback = shutil.which("g++")
        if fallback:
            found.append(fallback)
    assert found, "Need at least one C++20 host compiler"
    return found


def _make_evo_cfg(*, opm_first: bool = True):
    from ariax_formers.jax import prng_pack

    return SimpleNamespace(
        outer_product_mean=SimpleNamespace(first=opm_first, num_outer_channel=32, dropout_rate=0.0),
        msa_row_attention_with_pair_bias=SimpleNamespace(num_head=8, dropout_rate=prng_pack.RATE_MSA_ROW),
        msa_column_attention=SimpleNamespace(num_head=8, dropout_rate=0.0),
        triangle_multiplication_outgoing=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
        triangle_multiplication_incoming=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
        triangle_attention_starting_node=SimpleNamespace(num_head=4, dropout_rate=prng_pack.RATE_PAIR),
        triangle_attention_ending_node=SimpleNamespace(num_head=4, dropout_rate=prng_pack.RATE_PAIR),
        msa_transition=SimpleNamespace(num_intermediate_factor=4, dropout_rate=0.0),
        pair_transition=SimpleNamespace(num_intermediate_factor=4, dropout_rate=0.0),
    )


def _make_global_cfg(*, bfloat16: bool = True, dropout: bool = True):
    return {
        "bfloat16": bfloat16,
        "use_cueq": False,
        "deterministic": not dropout,
        "use_remat": False,
    }


def _compile_cuda_stub_inc(tmp_path: Path) -> Path:
    stub_inc = tmp_path / "cuda_stub"
    stub_inc.mkdir(exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaStreamCaptureStatus;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaEventDisableTiming = 2,
  cudaStreamNonBlocking = 1,
  cudaStreamCaptureStatusNone = 0,
  cudaMemcpyDeviceToDevice = 3,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
inline cudaError_t cudaGetDevice(int*) { return 0; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaDeviceSynchronize(void) { return 0; }
inline cudaError_t cudaMemGetInfo(size_t*, size_t*) { return 0; }
inline cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return 0; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*) { return 0; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
inline cudaError_t cudaMalloc(void**, size_t) { return 0; }
inline cudaError_t cudaFree(void*) { return 0; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
inline cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { return 0; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return 0; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
""",
        encoding="utf-8",
    )
    return stub_inc


def test_p2a_6arch_host_compile_and_deep_planner_matrix(tmp_path):
    """6-arch clang++/g++-16 -Werror compile (incl. deep_msa_fwd.cpp) + deep T0 planner matrix."""
    root = csrc_root()
    abi_dir = root / "core" / "abi"
    core_dir = root / "core" / "core"
    engine_dir = root / "core" / "engine"
    tables_dir = root / "core" / "ops_tables"

    core_cpps = [
        *sorted(core_dir.glob("*.cpp")),
        *sorted(engine_dir.glob("*.cpp")),
        *sorted(tables_dir.glob("*.cpp")),
    ]
    assert any(p.name == "deep_msa_fwd.cpp" for p in core_cpps)

    probe_src = tmp_path / "deep_msa_probe.cpp"
    probe_src.write_text(
        """
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_tape_planner.hpp"
#include "../engine/deep_msa_fwd.hpp"

static void chk(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "DEEP_MSA_PROBE_FAIL: %s\\n", msg);
    std::abort();
  }
}

static Tc2Status dummy_pair_step(
    void*, uint32_t, const Tc2BlockWeightOffsets&, const Tc2BlockTapeDesc&,
    Tc2ExecContext&, float*, const void*, void*, void*) {
  return TC2_OK;
}

int main() {
  using namespace tc2::trunk;
  constexpr uint64_t kGiB = 1ULL << 30;
  constexpr std::array<uint32_t, 5> kArches = {
      TC2_ARCH_SM80, TC2_ARCH_SM86, TC2_ARCH_SM89, TC2_ARCH_SM90A, TC2_ARCH_SM120A};
  constexpr std::array<uint32_t, 7> kDepths = {9u, 16u, 31u, 64u, 128u, 256u, 512u};
  constexpr std::array<uint32_t, 5> kLengths = {57u, 195u, 457u, 1024u, 2048u};

  for (uint32_t arch : kArches) {
    uint64_t prev_l_grid[kDepths.size()] = {};
    for (size_t li = 0; li < kLengths.size(); ++li) {
      const uint32_t L = kLengths[li];
      uint64_t prev_s = 0ULL;
      for (size_t si = 0; si < kDepths.size(); ++si) {
        const uint32_t S = kDepths[si];
        Tc2TapePlanRequest req{};
        req.arch_id = arch;
        req.L = L;
        req.N_msa = S;
        req.num_blocks = 48u;
        req.preset = TC2_TAPE_TIER_0_NONE;
        req.total_vram_bytes = 512ULL * kGiB;
        req.free_vram_bytes = 512ULL * kGiB;
        req.workers_per_gpu = 1u;
        req.num_resident_models = 5u;
        req.multi_state_count = 1u;
        req.opm_first = (si & 1u) ? 1u : 0u;

        Tc2TapePlan plan{};
        const Tc2Status st = tc2_trunk_plan_tape(&req, &plan);
        chk(st == TC2_OK, "T0 deep plan must succeed with 512G virtual budget");
        chk(tc2_trunk_verify_tape_plan(&plan) == TC2_OK, "deep plan verify failed");
        chk(plan.total_tape_bytes == 0ULL, "T0 tape must be 0");
        chk(plan.preset_effective == TC2_TAPE_TIER_0_NONE, "T0 effective preset mismatch");

        uint64_t extra = 999ULL;
        chk(compute_harness_extra_scratch_bytes_checked(arch, L, S, 1u, &extra), "harness extra failed");
        chk(extra == 0ULL, "deep T0 must have zero double-counted harness extra");

        // Verify layout bounds: no O(S * L^2) scratch explosion!
        DeepMsaT0Layout lay{};
        chk(compute_deep_msa_t0_layout(arch, L, S, 0ULL, 0ULL, &lay), "deep layout failed");
        chk(lay.R >= 1u && lay.R <= 64u && lay.R <= S, "R bound");
        chk(lay.U >= 1u && lay.U <= 128u && lay.U <= L, "U bound");
        chk(lay.R * L <= kDeepMsaChunkTokens, "R*L <= P");
        chk(lay.U * S <= kDeepMsaChunkTokens, "U*S <= P");
        chk(lay.I_tile <= 32u && lay.J_tile <= 512u, "OPM tile bounds");
        chk(plan.peak_scratch_bytes >= lay.total_scratch_bytes, "plan smaller than base layout");
        // Transient MSA sublayer peak must stay well below 200 MiB even at S=512, L=2048!
        chk(lay.w_row_bytes <= (200ULL << 20), "w_row bounded");
        chk(lay.w_col_bytes <= (128ULL << 20), "w_col bounded");
        chk(lay.w_trans_bytes <= (128ULL << 20), "w_trans bounded");
        chk(lay.w_opm_bytes <= (300ULL << 20), "w_opm bounded");

        // Monotonicity across S and L.
        chk(plan.peak_scratch_bytes >= prev_s, "scratch must be monotonic in S");
        chk(plan.peak_scratch_bytes >= prev_l_grid[si], "scratch must be monotonic in L");
        prev_s = plan.peak_scratch_bytes;
        prev_l_grid[si] = plan.peak_scratch_bytes;
      }
    }

    // Reject S > 8 for T1..T4, AUTO, custom_save_mask, and graded plans.
    for (uint32_t bad_s : {9u, 64u, 128u, 512u}) {
      for (uint32_t bad_preset : {
               static_cast<uint32_t>(TC2_TAPE_TIER_1_CKPT_ONLY),
               static_cast<uint32_t>(TC2_TAPE_TIER_2_COMPACT),
               static_cast<uint32_t>(TC2_TAPE_TIER_3_BALANCED),
               static_cast<uint32_t>(TC2_TAPE_TIER_4_FULL_SAVE),
               static_cast<uint32_t>(TC2_TAPE_TIER_AUTO)}) {
        Tc2TapePlanRequest req{};
        req.arch_id = arch;
        req.L = 195u;
        req.N_msa = bad_s;
        req.num_blocks = 48u;
        req.preset = bad_preset;
        req.total_vram_bytes = 512ULL * kGiB;
        Tc2TapePlan out{};
        chk(tc2_trunk_plan_tape(&req, &out) == TC2_ERR_INVALID_ARG, "S>8 non-T0 must fail");
      }
      Tc2TapePlanRequest g_req{};
      g_req.arch_id = arch;
      g_req.L = 195u;
      g_req.N_msa = bad_s;
      g_req.num_blocks = 48u;
      g_req.preset = TC2_TAPE_TIER_0_NONE;
      g_req.custom_save_mask = TC2_SAVE_Z_BOUNDS;
      g_req.total_vram_bytes = 512ULL * kGiB;
      Tc2TapePlan out{};
      chk(tc2_trunk_plan_tape(&g_req, &out) == TC2_ERR_INVALID_ARG, "S>8 save mask must fail");
      g_req.custom_save_mask = 0u;
      g_req.graded_full_blocks = 1u;
      g_req.graded_high_preset = TC2_TAPE_TIER_1_CKPT_ONLY;
      chk(tc2_trunk_plan_tape(&g_req, &out) == TC2_ERR_INVALID_ARG, "S>8 graded must fail");
    }

    // Reject S > 512 and L > 2048 cleanly.
    for (uint32_t too_big_s : {513u, 1024u, 4096u, 0xffffffffu}) {
      Tc2TapePlanRequest req{};
      req.arch_id = arch;
      req.L = 195u;
      req.N_msa = too_big_s;
      req.num_blocks = 48u;
      req.preset = TC2_TAPE_TIER_0_NONE;
      req.total_vram_bytes = 512ULL * kGiB;
      Tc2TapePlan out{};
      chk(tc2_trunk_plan_tape(&req, &out) == TC2_ERR_INVALID_ARG, "S>512 must fail");
      uint64_t ex = 0ULL;
      chk(!compute_harness_extra_scratch_bytes_checked(arch, 195u, too_big_s, 1u, &ex),
          "harness extra must reject S>512");
    }
    {
      Tc2TapePlanRequest req{};
      req.arch_id = arch;
      req.L = 2049u;
      req.N_msa = 9u;
      req.num_blocks = 48u;
      req.preset = TC2_TAPE_TIER_0_NONE;
      req.total_vram_bytes = 512ULL * kGiB;
      Tc2TapePlan out{};
      chk(tc2_trunk_plan_tape(&req, &out) == TC2_ERR_INVALID_ARG, "S=9 L=2049 must fail");
    }

    // Verify verify_tape_plan rejects forged deep-MSA non-T0 plan.
    {
      Tc2TapePlanRequest req{};
      req.arch_id = arch;
      req.L = 195u;
      req.N_msa = 64u;
      req.num_blocks = 48u;
      req.preset = TC2_TAPE_TIER_0_NONE;
      req.total_vram_bytes = 512ULL * kGiB;
      Tc2TapePlan plan{};
      chk(tc2_trunk_plan_tape(&req, &plan) == TC2_OK, "forged base plan");
      plan.preset_effective = TC2_TAPE_TIER_1_CKPT_ONLY;
      chk(tc2_trunk_verify_tape_plan(&plan) == TC2_ERR_INVALID_ARG, "forged preset rejected");
      plan.preset_effective = TC2_TAPE_TIER_0_NONE;
      plan.blocks[0].tier_effective = TC2_TAPE_TIER_1_CKPT_ONLY;
      chk(tc2_trunk_verify_tape_plan(&plan) == TC2_ERR_INVALID_ARG, "forged block rejected");
    }
  }

  // Host-only run_deep_msa_t0_fwd validation + TC2_ERR_UNSUPPORTED_ARCH check.
  {
    Tc2TapePlanRequest req{};
    req.arch_id = TC2_ARCH_SM120A;
    req.L = 64u;
    req.N_msa = 32u;
    req.num_blocks = 4u;
    req.preset = TC2_TAPE_TIER_0_NONE;
    req.total_vram_bytes = 512ULL * kGiB;
    Tc2TapePlan plan{};
    chk(tc2_trunk_plan_tape(&req, &plan) == TC2_OK, "sm120 host plan");

    alignas(256) uint8_t dummy_buf[256] = {};
    Tc2ExecContext ctx{};
    ctx.scratch_ptr = dummy_buf;
    ctx.scratch_bytes = plan.peak_scratch_bytes;
    ctx.cublas_ws_ptr = dummy_buf;
    ctx.cublas_ws_bytes = TC2_CUBLAS_WS_BYTES;
    ctx.arch_id = TC2_ARCH_SM120A;
    Tc2Dims dims{};
    dims.L = 64u; dims.N_msa = 32u; dims.C_m = 256u; dims.C_z = 128u; dims.N_blocks = 4u;
    uint8_t m_dummy = 1u;
    Tc2MaskViews masks{&m_dummy, &m_dummy, nullptr, 0u, 64u, 32u, 0u};
    Tc2ConstTensorView cv{dummy_buf, 1u, 1u, 1u, TC2_DTYPE_BF16, 0u};
    Tc2TensorView tv{dummy_buf, 1u, 1u, 1u, TC2_DTYPE_BF16, 0u};
    DeepMsaFwdParams p{};
    p.use_dropout = 1u;
    chk(run_deep_msa_t0_fwd(ctx, dims, masks, plan, p, cv, cv, tv, tv, nullptr, nullptr, dummy_pair_step, nullptr)
            == TC2_ERR_INVALID_ARG, "dropout rejected");
    p.use_dropout = 0u;
    chk(run_deep_msa_t0_fwd(ctx, dims, masks, plan, p, cv, cv, tv, tv, nullptr, nullptr, dummy_pair_step, nullptr)
            == TC2_ERR_UNSUPPORTED_ARCH, "host-only returns UNSUPPORTED_ARCH");
    // Undersized scratch rejected with OOM.
    ctx.scratch_bytes = plan.peak_scratch_bytes - 256ULL;
    chk(run_deep_msa_t0_fwd(ctx, dims, masks, plan, p, cv, cv, tv, tv, nullptr, nullptr, dummy_pair_step, nullptr)
            == TC2_ERR_OOM, "undersized scratch rejected");
  }

  std::puts("deep_msa_probe: ALL PASSED");
  return 0;
}
""",
        encoding="utf-8",
    )

    compilers = _available_cxx_compilers()
    assert any("clang++" in c for c in compilers)
    for cxx_idx, cxx in enumerate(compilers):
        tag = f"{cxx_idx}_{os.path.basename(cxx)}"
        for aid in (80, 86, 89, 90, 100, 120):
            for src in core_cpps:
                out_o = tmp_path / f"{tag}_{aid}_{src.stem}.o"
                subprocess.run(
                    [
                        cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                        "-Wall", "-Wextra", "-Werror",
                        f"-DTC2_ARCH_ID={aid}",
                        f"-I{abi_dir}", f"-I{core_dir}",
                        "-c", str(src),
                        "-o", str(out_o),
                    ],
                    check=True,
                )
        for aid in (90, 120):
            exe = tmp_path / f"{tag}_deep_probe_{aid}"
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}",
                    f"-I{abi_dir}", f"-I{core_dir}",
                    str(probe_src),
                    str(tmp_path / f"{tag}_{aid}_tc2_tape_planner.o"),
                    str(tmp_path / f"{tag}_{aid}_deep_msa_fwd.o"),
                    "-o", str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            assert "deep_msa_probe: ALL PASSED" in res.stdout


def test_p2a_cuda_stub_and_trunk_ffi_31_handlers(tmp_path):
    """afm_core_api.cpp CUDA-stub (sm90/sm120) + trunk_ffi.cpp real-JAX compile, nm audit, 31/31 handlers."""
    stub_inc = _compile_cuda_stub_inc(tmp_path)
    root = csrc_root()
    for cxx_idx, cxx in enumerate(_available_cxx_compilers()):
        for aid in (90, 120):
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={aid}",
                    f"-I{root / 'core' / 'abi'}",
                    f"-I{root / 'core' / 'core'}",
                    f"-I{stub_inc}",
                    "-c", str(root / "core" / "core" / "afm_core_api.cpp"),
                    "-o", str(tmp_path / f"afm_core_api_{cxx_idx}_{aid}.o"),
                ],
                check=True,
            )

    # Real-JAX trunk_ffi.cpp compile + nm audit + exact 31/31 handlers.
    pytest.importorskip("jax.ffi")
    from ariax_formers.jax import trunk_ops

    jax_inc = subprocess.check_output(
        [sys.executable, "-c", "import jax.ffi; print(jax.ffi.include_dir())"],
        text=True,
    ).strip()
    ffi_stub_inc = tmp_path / "ffi_cuda_stub"
    ffi_stub_inc.mkdir()
    (ffi_stub_inc / "cuda_runtime.h").write_text(
        "#pragma once\ntypedef void* cudaStream_t;\n",
        encoding="utf-8",
    )
    out_o = tmp_path / "trunk_ffi_p2a.o"
    cxx = shutil.which("clang++") or _available_cxx_compilers()[0]
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
            "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}",
            "-isystem", jax_inc,
            f"-I{ffi_stub_inc}",
            "-c", str(root / "jax_ffi" / "trunk_ffi.cpp"),
            "-o", str(out_o),
        ],
        check=True,
    )
    nm_undef = subprocess.check_output(["nm", "-u", str(out_o)], text=True)
    undefs = [line.strip().lstrip("_") for line in nm_undef.splitlines() if line.strip()]
    bad = [s for s in undefs if re.search(r"^(cuda|cublas|tc2_trunk_)", s, re.I)]
    assert bad == [], f"Unexpected CUDA/cuBLAS/internal undefs: {bad}"
    nm_def = subprocess.check_output(["nm", "-g", str(out_o)], text=True)
    defined_t = {
        parts[2].lstrip("_")
        for line in nm_def.splitlines()
        if len((parts := line.split())) == 3 and parts[1] == "T"
    }
    expected_ffi = {sym for _base, sym in trunk_ops._PAIR_TARGETS}
    assert len(expected_ffi) == 31
    assert expected_ffi == {s for s in defined_t if s.startswith("tc2_trunk_") and s.endswith("_ffi")}


def test_p2a_kernel_static_contracts():
    """Verify deep-MSA CUDA kernels uphold portability, capture-safety, and 1/S semantics."""
    cuh = (csrc_root() / "core" / "kernels" / "common" / "msa_deep_t0.cuh").read_text(encoding="utf-8")
    cu = (csrc_root() / "core" / "kernels" / "common" / "msa_deep_t0_tu.cu").read_text(encoding="utf-8")
    code_lines = [line.split("//", 1)[0] for line in (cuh + "\n" + cu).splitlines()]
    src = "\n".join(code_lines)
    for forbidden in ("cudaMalloc", "cudaFree", "cublasCreate", "cudaMemsetAsync", "wgmma", "tcgen05", "cp.async.bulk"):
        assert forbidden not in src, f"Forbidden token {forbidden} found in deep-MSA kernels"
    assert "const float inv_s = 1.0f / static_cast<float>(S);" in cuh
    assert "0.5f" not in src
    assert "deep_msa_precompute_opm_inv_norm" in cu
    assert "ScopedCublasHandle" in cu


def test_p2a_python_eligibility_and_try_run(monkeypatch):
    """Verify native_trunk_eligible and try_run_native_evoformer_stack deep-MSA T0 gates."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from ariax_formers.core import cuda_env as _cuda_env
    from ariax_formers.jax import trunk_ops

    monkeypatch.setattr(trunk_ops, "native_trunk_enabled", lambda: True)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(_cuda_env, "cuda_compute_capability", lambda: (12, 0))
    monkeypatch.delenv("AFM_DEEP_MSA_T0", raising=False)
    assert af2c.Af2NativeBackend().supports_deep_msa_t0() is True

    m = jnp.zeros((128, 16, 256), dtype=jnp.bfloat16)
    z = jnp.zeros((16, 16, 128), dtype=jnp.bfloat16)
    sm = jnp.ones((16,), dtype=jnp.float32)
    mm = jnp.ones((128, 16), dtype=jnp.float32)
    gc = _make_global_cfg(bfloat16=True, dropout=False)

    for opm_first, family in ((True, "multimer"), (False, "monomer")):
        cfg = _make_evo_cfg(opm_first=opm_first)
        # Default (allow_deep_msa_t0=False) keeps S <= 8 invariant.
        ok0, r0 = trunk_ops.native_trunk_eligible(
            evoformer_config=cfg, global_config=gc, model_family=family,
            num_blocks=48, n_msa=128, l_dim=16, pair_l_dim=16, pair_c_z=128, c_m=256,
        )
        assert not ok0 and "n_msa=128" in r0

        # Deep T0 inference allowed for 9 <= S <= 512.
        ok1, r1 = trunk_ops.native_trunk_eligible(
            evoformer_config=cfg, global_config=gc, model_family=family,
            num_blocks=48, n_msa=128, l_dim=16, pair_l_dim=16, pair_c_z=128, c_m=256,
            require_bwd=False, allow_deep_msa_t0=True,
        )
        assert ok1 and r1 == "ok"

        # Rejected for backward or S > 512.
        ok_bwd, _ = trunk_ops.native_trunk_eligible(
            evoformer_config=cfg, global_config=gc, model_family=family,
            num_blocks=48, n_msa=128, l_dim=16, pair_l_dim=16, pair_c_z=128, c_m=256,
            require_bwd=True, allow_deep_msa_t0=True,
        )
        assert not ok_bwd
        ok_513, _ = trunk_ops.native_trunk_eligible(
            evoformer_config=cfg, global_config=gc, model_family=family,
            num_blocks=48, n_msa=513, l_dim=16, pair_l_dim=16, pair_c_z=128, c_m=256,
            require_bwd=False, allow_deep_msa_t0=True,
        )
        assert not ok_513

        captured: list[dict] = []
        monkeypatch.setattr(
            trunk_ops,
            "run_native_evoformer_stack",
            lambda *a, **kw: (captured.append(kw), (a[0], a[1]))[1],
        )
        out = trunk_ops.try_run_native_evoformer_stack(
            m, z, sm, mm,
            evoformer_config=cfg, global_config=gc, num_blocks=48,
            safe_subkey=None, use_dropout=False, skip_all_dropout=True,
            prepacked_slab=jnp.zeros((16,), dtype=jnp.uint8),
            allow_deep_msa_t0=True,
        )
        assert out is not None
        assert captured[-1]["preset"] == trunk_build.TC2_TAPE_TIER_0_NONE
        assert captured[-1]["opm_first"] is opm_first
        assert trunk_ops._LAST_DISPATCH_INFO["reason"] == "deep_msa_t0_ok"

        # Dropout enabled declines cleanly for S=128.
        captured.clear()
        out_drop = trunk_ops.try_run_native_evoformer_stack(
            m, z, sm, mm,
            evoformer_config=cfg, global_config=gc, num_blocks=48,
            safe_subkey=None, use_dropout=True, skip_all_dropout=False,
            prepacked_slab=jnp.zeros((16,), dtype=jnp.uint8),
            allow_deep_msa_t0=True,
        )
        assert out_drop is None and not captured

    # AFM_DEEP_MSA_T0=0 disables deep MSA cleanly.
    monkeypatch.setenv("AFM_DEEP_MSA_T0", "0")
    ok_off, _ = trunk_ops.native_trunk_eligible(
        evoformer_config=_make_evo_cfg(), global_config=gc, model_family="multimer",
        num_blocks=48, n_msa=128, l_dim=16, pair_l_dim=16, pair_c_z=128, c_m=256,
        require_bwd=False, allow_deep_msa_t0=True,
    )
    assert not ok_off


def test_p2a_harness_routing_multimer_monomer_and_fallbacks(monkeypatch):
    """_af2_common routes S=128 inference to full 48-block T0 Evoformer and falls back cleanly on train/grad."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from ariax_formers.plugins._slab_cache import PackedModelSlabs, trace_slab_scope

    monkeypatch.delenv("AFM_DEEP_MSA_T0", raising=False)
    monkeypatch.setenv("AFM_STAGE1_PAIR_ONLY", "1")

    class _DeepT0Backend:
        def __init__(self, *, decline_evo: bool = False):
            self.evo_calls: list[dict] = []
            self.zc_calls: list[dict] = []
            self.decline_evo = decline_evo

        def is_native_enabled(self) -> bool:
            return True

        def is_cuda_backend(self) -> bool:
            return True

        def supports_zero_copy_pair_step(self) -> bool:
            return True

        def supports_deep_msa_t0(self) -> bool:
            return af2c.deep_msa_t0_enabled()

        def slice_evo_slab_blocks(self, slab, num_blocks):
            return jnp.zeros((int(num_blocks), 16), dtype=jnp.uint8)

        def trunk_pair_step_from_evo_slab(self, z_in, *a, **kw):
            self.zc_calls.append({"require_grad": kw.get("require_grad")})
            return z_in

        def try_run_native_evoformer_stack(self, msa_in, pair_in, seq_mask, msa_mask, **kw):
            self.evo_calls.append({"S": int(msa_in.shape[0]), **kw})
            if self.decline_evo:
                return None
            return msa_in, pair_in

        def is_extra_mask_proven_empty(self, token) -> bool:
            return False

    class _FakeEvoIter:
        is_extra_msa = False

        def __init__(self, config):
            self.config = config

        def __call__(self, activations, masks=None, is_training=False, safe_key=None):
            return activations

    class _FakeFrame:
        def __init__(self):
            self.params = {"alphafold/alphafold_iteration/evoformer/evoformer_iteration": {}}
            self.is_running_init = False

    def _run_layer_stack_case(*, opm_first: bool, n_msa: int, is_training: bool, backend, use_grad: bool = False):
        evo_cfg = _make_evo_cfg(opm_first=opm_first)
        gc = _make_global_cfg(bfloat16=True, dropout=is_training)
        full_cfg = SimpleNamespace(
            embeddings_and_evoformer=SimpleNamespace(evoformer=evo_cfg, evoformer_num_block=48),
            global_config=gc,
        )
        fake_frame = _FakeFrame()
        fake_iter = _FakeEvoIter(evo_cfg)
        embed_ctx = af2c._EmbedCallCtx(
            plugin_name="test_p2a",
            strict=False,
            evo_module=None,
            batch={},
            config=full_cfg,
            global_config=gc,
            seq_mask=jnp.ones((16,), dtype=jnp.float32),
            is_training=is_training,
            extra_empty_token=None,
            frame=fake_frame,
            module_obj=None,
        )
        masks_dict = {
            "msa": jnp.ones((n_msa, 16), dtype=jnp.float32),
            "pair": jnp.ones((16, 16), dtype=jnp.float32),
        }
        slabs = PackedModelSlabs(evo=jnp.zeros((16,), dtype=jnp.uint8))
        orig_iter_called = [0]

        def _orig_layer_stack(n, *a, **kw):
            with_state = kw.get("with_state", False)
            def _iterate(fn):
                def _run(init, *xs):
                    orig_iter_called[0] += 1
                    return (init, None) if with_state else init
                return _run
            return _iterate

        def _step_fn(act):
            return fake_iter(act, masks=masks_dict, is_training=is_training)

        wrapped = af2c._wrap_layer_stack(
            _orig_layer_stack,
            plugin_name="test_p2a",
            strict=False,
        )
        monkeypatch.setattr(af2c, "_is_haiku_running_init", lambda: False)
        monkeypatch.setattr(af2c, "_import_haiku_base", lambda: (None, None))
        monkeypatch.setattr(af2c, "_current_embed_ctx", lambda: embed_ctx)
        monkeypatch.setattr(af2c, "_current_extra_empty_token", lambda: None)
        monkeypatch.setattr(af2c, "_extract_evo_config", lambda c: evo_cfg)
        monkeypatch.setattr(af2c, "_check_evo_config", lambda *a, **kw: (True, "ok"))
        monkeypatch.setattr(af2c, "_infer_model_family", lambda *a, **kw: "multimer" if opm_first else "monomer")
        monkeypatch.setattr(af2c, "_check_base_eligibility", lambda **kw: (True, "ok", fake_frame))
        monkeypatch.setattr(af2c, "_inspect_fn_closure_objects", lambda _fn: (fake_iter, masks_dict))

        def _call(m, z):
            acts = {"msa": m, "pair": z}
            with af2c.override_af2_backend(backend):
                with trace_slab_scope("p2a", slabs):
                    out = wrapped(48)(_step_fn)((acts, None))
            while isinstance(out, tuple):
                out = out[0]
            return out["msa"], out["pair"]

        m = jnp.ones((n_msa, 16, 256), dtype=jnp.bfloat16)
        z = jnp.ones((16, 16, 128), dtype=jnp.bfloat16)
        if use_grad:
            jax.grad(lambda m_, z_: jnp.mean(_call(m_, z_)[1].astype(jnp.float32)))(m, z)
        else:
            _call(m, z)
        return orig_iter_called[0]

    # 1. Multimer & Monomer inference at S=128 -> full 48-block native T0 Evoformer (evo:1, pair_step:0).
    for opm_first in (True, False):
        be = _DeepT0Backend()
        orig_n = _run_layer_stack_case(opm_first=opm_first, n_msa=128, is_training=False, backend=be)
        assert orig_n == 0
        assert len(be.evo_calls) == 1
        assert be.evo_calls[0]["S"] == 128
        assert be.evo_calls[0]["allow_deep_msa_t0"] is True
        assert len(be.zc_calls) == 0

    # 2. Backend decline at S=128 -> falls back away from native deep-MSA T0 (never silently keeps stale call).
    be_dec = _DeepT0Backend(decline_evo=True)
    _run_layer_stack_case(opm_first=True, n_msa=128, is_training=False, backend=be_dec)
    assert len(be_dec.evo_calls) == 1

    # 3. Training (is_training=True) -> Stage-1.5 fallback (evo:0).
    be_tr = _DeepT0Backend()
    _run_layer_stack_case(opm_first=True, n_msa=128, is_training=True, backend=be_tr)
    assert len(be_tr.evo_calls) == 0

    # 4. jax.grad (LinearizeTrace) -> falls back away from native deep-MSA T0 (evo:0).
    be_gr = _DeepT0Backend()
    _run_layer_stack_case(opm_first=True, n_msa=128, is_training=False, backend=be_gr, use_grad=True)
    assert len(be_gr.evo_calls) == 0

    # 5. S=513 -> falls back away from native deep-MSA T0 (evo:0).
    be_513 = _DeepT0Backend()
    _run_layer_stack_case(opm_first=True, n_msa=513, is_training=False, backend=be_513)
    assert len(be_513.evo_calls) == 0

    # 6. AFM_DEEP_MSA_T0=0 -> falls back away from native deep-MSA T0 (evo:0).
    monkeypatch.setenv("AFM_DEEP_MSA_T0", "0")
    be_off = _DeepT0Backend()
    _run_layer_stack_case(opm_first=True, n_msa=128, is_training=False, backend=be_off)
    assert len(be_off.evo_calls) == 0
    monkeypatch.delenv("AFM_DEEP_MSA_T0", raising=False)

    # 7. _wrap_embeddings_and_evoformer_call routes S=128, is_training=False to full native Evoformer.
    class _FakeEmbedEvo:
        def __init__(self, opm_first: bool):
            self.global_config = _make_global_cfg(bfloat16=True, dropout=False)
            self.config = SimpleNamespace(
                evoformer=_make_evo_cfg(opm_first=opm_first),
                evoformer_num_block=48,
                extra_msa_stack_num_block=4,
            )

        def __call__(self, msa_act, pair_act, seq_mask, msa_mask, is_training=False, safe_key=None):
            return msa_act, pair_act

    for opm_first in (True, False):
        be_emb = _DeepT0Backend()
        evo_cfg = _make_evo_cfg(opm_first=opm_first)
        mod = _FakeEmbedEvo(opm_first)
        fake_frame = _FakeFrame()
        monkeypatch.setattr(af2c, "_check_base_eligibility", lambda **kw: (True, "ok", fake_frame))
        monkeypatch.setattr(af2c, "_check_evo_config", lambda *a, **kw: (True, "ok"))
        monkeypatch.setattr(af2c, "_infer_model_family", lambda *a, **kw: "multimer" if opm_first else "monomer")
        wrapped_emb = af2c._wrap_embeddings_and_evoformer_call(
            _FakeEmbedEvo.__call__, plugin_name="test_p2a", strict=False
        )
        m = jnp.ones((128, 16, 256), dtype=jnp.bfloat16)
        z = jnp.ones((16, 16, 128), dtype=jnp.bfloat16)
        sm = jnp.ones((16,), dtype=jnp.float32)
        mm = jnp.ones((128, 16), dtype=jnp.float32)
        slabs = PackedModelSlabs(evo=jnp.zeros((16,), dtype=jnp.uint8))
        with af2c.override_af2_backend(be_emb):
            with trace_slab_scope("p2a_emb", slabs):
                wrapped_emb(mod, m, z, sm, mm, is_training=False)
        assert len(be_emb.evo_calls) == 1
        assert be_emb.evo_calls[0]["S"] == 128
        assert be_emb.evo_calls[0]["allow_deep_msa_t0"] is True
        assert evo_cfg.outer_product_mean.first is opm_first
