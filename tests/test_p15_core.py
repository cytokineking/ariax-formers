"""Phase 1.5 core C++/CUDA engine, FFI, layout, padding, PRNG, and monomer tests (CPU-only)."""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root
from ariax_formers.jax import prng_pack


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


def _cc() -> str:
    cc = shutil.which("clang") or shutil.which("gcc")
    assert cc, "Need a C11 compiler (clang or gcc)"
    return cc


def test_p15_6arch_compile_clang_and_gcc16_and_selftest(tmp_path):
    """All core host TUs compile warning-free across all 6 arches under clang++ and g++-16."""
    root = csrc_root()
    repo_root = root.parent
    abi_dir = root / "core" / "abi"
    core_dir = root / "core" / "core"
    engine_dir = root / "core" / "engine"
    tables_dir = root / "core" / "ops_tables"
    selftest_src = repo_root / "tests" / "csrc" / "tc2_host_selftest.cpp"
    cc = _cc()

    c_chk = tmp_path / "check_core_api.c"
    c_chk.write_text('#include "afm_core_api.h"\nint main(void) { return (int)AFM_CORE_API_VERSION - 3; }\n')
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{abi_dir}", "-fsyntax-only", str(c_chk)],
        check=True,
    )

    core_cpps = [
        *sorted(core_dir.glob("*.cpp")),
        *sorted(engine_dir.glob("*.cpp")),
        *sorted(tables_dir.glob("*.cpp")),
    ]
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
            exe = tmp_path / f"{tag}_selftest_{aid}"
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}",
                    f"-I{abi_dir}", f"-I{core_dir}",
                    str(selftest_src),
                    str(tmp_path / f"{tag}_{aid}_tc2_tape_planner.o"),
                    "-o", str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            assert "tc2_host_selftest: ALL PASSED" in res.stdout


def test_p15_afm_core_api_cuda_stub_sm90_sm120(tmp_path):
    """afm_core_api.cpp compiles cleanly with -DTC2_HAS_CUDA=1 for SM90 & SM120."""
    stub_inc = tmp_path / "cuda_stub"
    stub_inc.mkdir()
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
                    "-o", str(tmp_path / f"api_{cxx_idx}_{aid}.o"),
                ],
                check=True,
            )


def test_p15_trunk_ffi_jax_headers_nm_and_31_handlers(tmp_path):
    """trunk_ffi.cpp compiles against real JAX headers, zero CUDA/cuBLAS undefs, exact 31/31 handlers."""
    jax_ffi = pytest.importorskip("jax.ffi")
    from ariax_formers.jax import trunk_ops

    root = csrc_root()
    cxx = shutil.which("clang++") or _available_cxx_compilers()[0]
    obj = tmp_path / "trunk_ffi_p15.o"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
            "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}",
            "-isystem", str(jax_ffi.include_dir()),
            "-c", str(root / "jax_ffi" / "trunk_ffi.cpp"),
            "-o", str(obj),
        ],
        check=True,
    )

    undef_proc = subprocess.run(["nm", "-u", str(obj)], capture_output=True, text=True, check=True)
    undefs = [line.strip().lstrip("_") for line in undef_proc.stdout.splitlines() if line.strip()]
    bad = [s for s in undefs if re.search(r"^(cuda|cublas|tc2_trunk_)", s, re.I)]
    assert bad == [], f"Unexpected undefined symbols in trunk_ffi.o: {bad}"

    afm_undefs = sorted({s for s in undefs if s.startswith("afm_core_")})
    assert "afm_core_block_weight_bytes" in afm_undefs
    api_h = (root / "core" / "abi" / "afm_core_api.h").read_text(encoding="utf-8")
    assert "afm_core_weight_data_offset(" in api_h
    for sym in afm_undefs:
        assert re.search(rf"\b{re.escape(sym)}\s*\(", api_h), f"{sym} missing from afm_core_api.h"

    def_proc = subprocess.run(["nm", "-g", str(obj)], capture_output=True, text=True, check=True)
    defined_t = {
        parts[2].lstrip("_")
        for line in def_proc.stdout.splitlines()
        if len((parts := line.split())) == 3 and parts[1] == "T"
    }
    expected_ffi = {sym for _base, sym in trunk_ops._PAIR_TARGETS}
    assert len(expected_ffi) == 31
    assert expected_ffi == {s for s in defined_t if s.startswith("tc2_trunk_") and s.endswith("_ffi")}


def test_p15_weight_layout_and_tape_planner_pad16_savings(tmp_path):
    """Verify exact Python/C++ weight layout parity and SM120 457->464 tape savings + PT slots."""
    pytest.importorskip("jax")
    from ariax_formers.jax import build as trunk_build
    from ariax_formers.jax import trunk_ops

    root = csrc_root()
    cxx = shutil.which("clang++") or _available_cxx_compilers()[0]
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = tmp_path / f"libafm_p15_cpu{suffix}"
    sources = [
        root / "core" / "core" / "afm_core_api.cpp",
        root / "core" / "core" / "tc2_external_tape_pool.cpp",
        root / "core" / "core" / "tc2_tape_planner.cpp",
        root / "core" / "engine" / "structure_module.cpp",
        root / "core" / "ops_tables" / "sm80_table.cpp",
        root / "core" / "ops_tables" / "sm90a_table.cpp",
        root / "core" / "ops_tables" / "sm120a_table.cpp",
    ]
    stub_cpp = tmp_path / "cpu_stub.cpp"
    stub_cpp.write_text(
        """#include "tc2_trunk_abi.h"
#include "tc2_arch_ops.h"
#include "tc2_trunk_internal.hpp"
extern "C" Tc2Status tc2_trunk_extra_msa_scratch_bytes(uint32_t, uint32_t, const Tc2TapePlan*, uint64_t* out) {
  if (!out) return TC2_ERR_INVALID_ARG;
  *out = 4096ULL;
  return TC2_OK;
}
extern "C" Tc2Status tc2_trunk_get_arch_ops(uint32_t arch_id, const Tc2ArchOps** out_ops) {
  if (!out_ops) return TC2_ERR_INVALID_ARG;
  if (arch_id == TC2_ARCH_SM120A) { *out_ops = tc2::trunk::tc2_get_arch_ops_sm120a(); return TC2_OK; }
  if (arch_id == TC2_ARCH_SM90A) { *out_ops = tc2::trunk::tc2_get_arch_ops_sm90a(); return TC2_OK; }
  *out_ops = tc2::trunk::tc2_get_arch_ops_sm80(arch_id);
  return *out_ops ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}
""",
        encoding="utf-8",
    )
    flag_shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden", flag_shared,
            "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}", f"-I{root / 'core' / 'core'}",
            *[str(s) for s in sources], str(stub_cpp),
            "-o", str(lib_path),
        ],
        check=True,
    )
    lib = trunk_build.load_trunk_library(lib_path)
    lib.afm_core_block_weight_bytes.argtypes = [ctypes.c_uint32]
    lib.afm_core_block_weight_bytes.restype = ctypes.c_uint64
    lib.afm_core_weight_data_offset.argtypes = [ctypes.c_uint32]
    lib.afm_core_weight_data_offset.restype = ctypes.c_uint64
    lib.afm_core_weight_slab_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.afm_core_weight_slab_bytes.restype = ctypes.c_uint64

    for aid in (80, 86, 89, 90, 100, 120):
        assert int(lib.afm_core_block_weight_bytes(aid)) == trunk_ops._wl_block_bytes(aid)
        for nb in (1, 4, 48):
            assert int(lib.afm_core_weight_data_offset(nb)) == trunk_ops._wl_data_offset(nb)
            assert int(lib.afm_core_weight_slab_bytes(aid, nb)) == trunk_ops._wl_total_slab_bytes(aid, nb)

    # Compile tiny C++ probe to query tc2_trunk_plan_tape cleanly without fragile ctypes offsets.
    probe_cpp = tmp_path / "plan_probe.cpp"
    probe_cpp.write_text(
        """#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "tc2_tape_abi.h"
static Tc2TapePlan run_plan(uint32_t arch_id, uint32_t L, uint32_t N_msa, uint32_t nb, uint32_t preset) {
  Tc2TapePlanRequest req{};
  req.arch_id = arch_id;
  req.L = L;
  req.N_msa = N_msa;
  req.num_blocks = nb;
  req.preset = preset;
  req.total_vram_bytes = 1024ULL << 30;
  req.free_vram_bytes = 1024ULL << 30;
  req.workers_per_gpu = 1;
  req.num_resident_models = 1;
  req.multi_state_count = 1;
  req.opm_first = 1;
  Tc2TapePlan plan{};
  Tc2Status st = tc2_trunk_plan_tape(&req, &plan);
  if (st != TC2_OK) std::exit(2);
  return plan;
}
int main() {
  Tc2TapePlan p457_1 = run_plan(120, 457, 1, 48, TC2_TAPE_TIER_4_FULL_SAVE);
  Tc2TapePlan p464_1 = run_plan(120, 464, 1, 48, TC2_TAPE_TIER_4_FULL_SAVE);
  Tc2TapePlan p457_8 = run_plan(120, 457, 8, 48, TC2_TAPE_TIER_4_FULL_SAVE);
  Tc2TapePlan p464_8 = run_plan(120, 464, 8, 48, TC2_TAPE_TIER_4_FULL_SAVE);
  Tc2TapePlan p457_2 = run_plan(120, 457, 2, 48, TC2_TAPE_TIER_4_FULL_SAVE);
  Tc2TapePlan p464_2 = run_plan(120, 464, 2, 48, TC2_TAPE_TIER_4_FULL_SAVE);
  Tc2TapePlan p1 = run_plan(120, 464, 1, 1, TC2_TAPE_TIER_4_FULL_SAVE);
  const auto& b0 = p1.blocks[0];
  std::printf("{\\"t457_1\\":%llu,\\"t464_1\\":%llu,\\"t457_2\\":%llu,\\"t464_2\\":%llu,\\"t457_8\\":%llu,\\"t464_8\\":%llu,\\"pt_bytes\\":%llu,\\"ln4_bytes\\":%llu,\\"pt_flag\\":%u,\\"ln_flag\\":%u}\\n",
              (unsigned long long)p457_1.total_tape_bytes,
              (unsigned long long)p464_1.total_tape_bytes,
              (unsigned long long)p457_2.total_tape_bytes,
              (unsigned long long)p464_2.total_tape_bytes,
              (unsigned long long)p457_8.total_tape_bytes,
              (unsigned long long)p464_8.total_tape_bytes,
              (unsigned long long)b0.pt_relu_1bit.bytes,
              (unsigned long long)b0.ln_stats[4].bytes,
              (unsigned)((b0.save_mask & TC2_SAVE_PT_1BIT) != 0u),
              (unsigned)((b0.save_mask & TC2_SAVE_LN_STATS) != 0u));
  return 0;
}
""",
        encoding="utf-8",
    )
    probe_exe = tmp_path / "plan_probe"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}", f"-I{root / 'core' / 'core'}",
            str(probe_cpp),
            str(root / "core" / "core" / "tc2_tape_planner.cpp"),
            "-o", str(probe_exe),
        ],
        check=True,
    )
    info = json.loads(subprocess.run([str(probe_exe)], capture_output=True, text=True, check=True).stdout)
    gib_1 = (info["t457_1"] - info["t464_1"]) / float(1 << 30)
    gib_2 = (info["t457_2"] - info["t464_2"]) / float(1 << 30)
    gib_8 = (info["t457_8"] - info["t464_8"]) / float(1 << 30)
    print(f"SM120 457->464 T4 savings: N_msa=1: -{gib_1:.2f} GiB, N_msa=2: -{gib_2:.2f} GiB, N_msa=8: -{gib_8:.2f} GiB")
    assert info["t464_1"] < info["t457_1"] and gib_1 > 9.0
    assert info["t464_2"] < info["t457_2"] and gib_2 > 18.0
    assert info["t464_8"] < info["t457_8"] and gib_8 > 18.0
    # Stage-1.5 include_pair_trans T4 tape MUST reserve pt_relu_1bit and ln_stats[4] even at N_msa=1.
    assert info["pt_flag"] == 1 and info["ln_flag"] == 1
    assert info["pt_bytes"] > 0 and info["ln4_bytes"] > 0


def test_p15_draw_single_block_pair_masks_exact_parity():
    """Verify draw_single_block_pair_masks matches upstream JAX bernoulli draws bit-for-bit."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    root_k = jax.random.PRNGKey(12345)
    k0, k1, k2, k3 = jax.random.split(root_k, 4)
    L = 37

    kp_on, kr_on = prng_pack.draw_single_block_pair_masks(k0, k1, k2, k3, L, True)
    assert kp_on.shape == (1, 4, L, 128) and kp_on.dtype == jnp.uint8
    assert kr_on.shape == (2,) and kr_on.dtype == jnp.float32
    expected_kr = jnp.asarray(1.0 - prng_pack.RATE_PAIR, jnp.bfloat16).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(kr_on), np.asarray([expected_kr, expected_kr]))

    ref0 = jax.random.bernoulli(k0, p=1.0 - prng_pack.RATE_PAIR, shape=(1, L, 128))[0].astype(jnp.uint8)
    ref1 = jax.random.bernoulli(k1, p=1.0 - prng_pack.RATE_PAIR, shape=(1, L, 128))[0].astype(jnp.uint8)
    ref2 = jax.random.bernoulli(k2, p=1.0 - prng_pack.RATE_PAIR, shape=(1, L, 128))[0].astype(jnp.uint8)
    ref3 = jax.random.bernoulli(k3, p=1.0 - prng_pack.RATE_PAIR, shape=(L, 1, 128))[:, 0, :].astype(jnp.uint8)
    ref = jnp.stack([ref0, ref1, ref2, ref3], axis=0)[None, ...]
    np.testing.assert_array_equal(np.asarray(kp_on), np.asarray(ref))

    # Disabled dropout + JIT-traced bool + custom rates.
    jitted = jax.jit(
        lambda a, b, c, d, flag: prng_pack.draw_single_block_pair_masks(
            a, b, c, d, L, flag, tm_rate=0.25, ta_rate=0.15
        )
    )
    kp_off, kr_off = jitted(k0, k1, k2, k3, jnp.bool_(False))
    np.testing.assert_array_equal(np.asarray(kp_off), np.ones((1, 4, L, 128), dtype=np.uint8))
    np.testing.assert_array_equal(np.asarray(kr_off), np.asarray([1.0, 1.0], dtype=np.float32))

    kp_cust, kr_cust = jitted(k0, k1, k2, k3, jnp.bool_(True))
    exp_tm = jnp.asarray(1.0 - 0.25, jnp.bfloat16).astype(jnp.float32)
    exp_ta = jnp.asarray(1.0 - 0.15, jnp.bfloat16).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(kr_cust), np.asarray([exp_tm, exp_ta]))
    ref2_cust = jax.random.bernoulli(k2, p=1.0 - 0.15, shape=(1, L, 128))[0].astype(jnp.uint8)
    np.testing.assert_array_equal(np.asarray(kp_cust[0, 2]), np.asarray(ref2_cust))


def test_p15_auto_pad16_and_logical_l_dropout_invariance(monkeypatch):
    """Verify AFM_AUTO_PAD16 policy, tail zeroing, and exact logical-L ThreeFry invariance."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from ariax_formers.jax import trunk_ops

    monkeypatch.delenv("AFM_AUTO_PAD16", raising=False)
    assert trunk_ops.auto_pad16_enabled() is True
    for aid in (80, 86, 89, 120):
        assert trunk_ops.auto_pad16_target_length(127, arch_id=aid) == 127
        assert trunk_ops.auto_pad16_target_length(128, arch_id=aid) == 128
        assert trunk_ops.auto_pad16_target_length(457, arch_id=aid) == 464
        assert trunk_ops.auto_pad16_target_length(464, arch_id=aid) == 464
        assert trunk_ops.auto_pad16_target_length(2040, arch_id=aid) == 2048
        assert trunk_ops.auto_pad16_target_length(2041, arch_id=aid) == 2048
        assert trunk_ops.auto_pad16_target_length(2048, arch_id=aid) == 2048
        assert trunk_ops.auto_pad16_target_length(2049, arch_id=aid) == 2049
    for aid in (90, 100):
        assert trunk_ops.auto_pad16_target_length(457, arch_id=aid) == 457

    monkeypatch.setenv("AFM_AUTO_PAD16", "0")
    assert trunk_ops.auto_pad16_enabled() is False
    assert trunk_ops.auto_pad16_target_length(457, arch_id=120) == 457
    monkeypatch.setenv("AFM_AUTO_PAD16", "1")

    L = 131
    k = jax.random.PRNGKey(7)
    ks = jax.random.split(k, 4)
    kp, _ = prng_pack.draw_single_block_pair_masks(ks[0], ks[1], ks[2], ks[3], L, True)
    km = jnp.ones((1, L, 256), dtype=jnp.uint8)
    kt = jnp.ones((2, 2, 4, L, 64), dtype=jnp.uint8)
    sm = jnp.ones((L,), dtype=jnp.uint8)
    mm = jnp.ones((3, L), dtype=jnp.uint8)
    pm2d = jnp.ones((L, L), dtype=jnp.uint8)
    z = jnp.ones((L, L, 128), dtype=jnp.bfloat16)
    m = jnp.ones((3, L, 256), dtype=jnp.bfloat16)
    t = jnp.ones((2, L, L, 64), dtype=jnp.bfloat16)

    lp, out = trunk_ops._maybe_pad_to_16(
        l_dim=L, arch_id=120,
        z_in=z, m_in=m, tmpl_in=t,
        seq_mask_u8=sm, msa_mask_u8=mm, pair_mask_2d_u8=pm2d,
        keep_pair_u8=kp, keep_msa_u8=km, keep_tmpl_u8=kt,
    )
    assert lp == 144
    # Exact logical-L preservation (especially ThreeFry dropout masks).
    np.testing.assert_array_equal(np.asarray(out["keep_pair_u8"][:, :, :L, :]), np.asarray(kp))
    np.testing.assert_array_equal(np.asarray(out["keep_msa_u8"][:, :L, :]), np.asarray(km))
    np.testing.assert_array_equal(np.asarray(out["keep_tmpl_u8"][:, :, :, :L, :]), np.asarray(kt))
    np.testing.assert_array_equal(np.asarray(out["seq_mask_u8"][:L]), np.asarray(sm))
    np.testing.assert_array_equal(np.asarray(out["msa_mask_u8"][:, :L]), np.asarray(mm))
    # Tail L..Lp-1 strictly zeroed.
    assert int(jnp.sum(out["seq_mask_u8"][L:])) == 0
    assert int(jnp.sum(out["msa_mask_u8"][:, L:])) == 0
    assert int(jnp.sum(out["pair_mask_2d_u8"][L:, :])) == 0
    assert int(jnp.sum(out["pair_mask_2d_u8"][:, L:])) == 0
    assert int(jnp.sum(out["keep_pair_u8"][:, :, L:, :])) == 0
    assert int(jnp.sum(out["keep_msa_u8"][:, L:, :])) == 0
    assert int(jnp.sum(out["keep_tmpl_u8"][:, :, :, L:, :])) == 0
    assert float(jnp.sum(jnp.abs(out["z_in"][L:, :, :]))) == 0.0
    assert float(jnp.sum(jnp.abs(out["z_in"][:, L:, :]))) == 0.0
    assert float(jnp.sum(jnp.abs(out["m_in"][:, L:, :]))) == 0.0
    assert float(jnp.sum(jnp.abs(out["tmpl_in"][:, L:, :, :]))) == 0.0
    assert float(jnp.sum(jnp.abs(out["tmpl_in"][:, :, L:, :]))) == 0.0


def test_p15_slice_evo_slab_blocks():
    """Verify zero-copy [N_blk, block_stride] slice math and validation errors."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import trunk_ops

    nb = 4
    aid = 120
    data_off = trunk_ops._wl_data_offset(nb)
    blk_b = trunk_ops._wl_block_bytes(aid)
    total = trunk_ops._wl_total_slab_bytes(aid, nb)

    buf = np.zeros((total,), dtype=np.uint8)
    for b in range(nb):
        start = data_off + b * blk_b
        buf[start] = b + 11
        buf[start + blk_b - 1] = b + 21
    raw = jnp.asarray(buf)

    for stage in ("main", "extra"):
        wrapped = trunk_ops._NativeTrunkSlab(
            raw, is_full_evo=(stage == "main"), stage_kind=stage,
            arch_id=aid, num_blocks=nb, _token=trunk_ops._SLAB_PROVENANCE_TOKEN,
        )
        sliced = trunk_ops.slice_evo_slab_blocks(wrapped, nb)
        assert sliced.shape == (nb, blk_b) and sliced.dtype == jnp.uint8
        for b in range(nb):
            assert int(sliced[b, 0]) == b + 11
            assert int(sliced[b, blk_b - 1]) == b + 21

    # Raw array path.
    sliced_raw = trunk_ops.slice_evo_slab_blocks(raw, nb, arch_id=aid)
    assert sliced_raw.shape == (nb, blk_b)

    # Reject wrong stage_kind, size, dtype, num_blocks, arch_id.
    sm_slab = trunk_ops._NativeTrunkSlab(
        raw, is_full_evo=False, stage_kind="sm",
        arch_id=aid, num_blocks=nb, _token=trunk_ops._SLAB_PROVENANCE_TOKEN,
    )
    with pytest.raises(ValueError):
        trunk_ops.slice_evo_slab_blocks(sm_slab, nb)
    with pytest.raises(ValueError):
        trunk_ops.slice_evo_slab_blocks(raw[:-1], nb, arch_id=aid)
    with pytest.raises(ValueError):
        trunk_ops.slice_evo_slab_blocks(jnp.zeros((total,), dtype=jnp.int8), nb, arch_id=aid)
    with pytest.raises(ValueError):
        trunk_ops.slice_evo_slab_blocks(raw, nb, arch_id=90)
    with pytest.raises(ValueError):
        trunk_ops.slice_evo_slab_blocks(raw, 0, arch_id=aid)


def test_p15_extra_msa_empty_gate_and_monomer_eligibility(monkeypatch):
    """Verify extra=0 accepts (0,L)/(N,L) all-zero without empty_extra_msa and monomer is eligible."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from ariax_formers.jax import trunk_ops

    calls: list[tuple[tuple[int, ...], int]] = []
    captured_em: list[jax.Array] = []
    monkeypatch.setattr(trunk_ops, "native_aux_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops, "native_trunk_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops, "native_sm_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops, "all_masks_threefry_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "gpu")
    def _fake_extra(pair_in, sm, em_u8, slab, **kw):
        calls.append((tuple(em_u8.shape), None if trunk_ops._is_jax_tracer(em_u8) else int(jnp.sum(em_u8))))
        if not trunk_ops._is_jax_tracer(em_u8):
            captured_em.append(em_u8)
        return jnp.broadcast_to(em_u8[0, :, None].astype(pair_in.dtype), pair_in.shape)
    monkeypatch.setattr(trunk_ops, "trunk_extra_msa_stack", _fake_extra)

    def _make_evo_cfg(opm_first: bool = True):
        return SimpleNamespace(
            outer_product_mean=SimpleNamespace(first=opm_first),
            triangle_multiplication_outgoing=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            triangle_multiplication_incoming=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            triangle_attention_starting_node=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            triangle_attention_ending_node=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            pair_transition=SimpleNamespace(dropout_rate=0.0, num_intermediate_factor=4),
        )

    L = 16
    pair_in = jnp.zeros((L, L, 128), dtype=jnp.bfloat16)
    sm = jnp.ones((L,), dtype=jnp.float32)
    slab = jnp.zeros((16,), dtype=jnp.uint8)
    gcfg = {"use_cueq": False, "bfloat16": True}  # NO empty_extra_msa key!

    # 1. Zero-row (0, L) concrete and JIT-traced.
    res0 = trunk_ops.try_run_native_extra_msa_stack(
        pair_in, sm, jnp.zeros((0, L), dtype=jnp.float32),
        evoformer_config=_make_evo_cfg(True), global_config=gcfg,
        num_blocks=4, safe_subkey=None, use_dropout=False, skip_all_dropout=True,
        prepacked_slab=slab,
    )
    assert res0 is not None
    traced_out = jax.jit(
        lambda em: trunk_ops.try_run_native_extra_msa_stack(
            pair_in, sm, em,
            evoformer_config=_make_evo_cfg(False), global_config=gcfg,
            num_blocks=4, safe_subkey=None, use_dropout=False, skip_all_dropout=True,
            prepacked_slab=slab, extra_mask_proven_empty=False,
        )[0]
    )(jnp.zeros((0, L), dtype=jnp.float32))
    assert traced_out.shape == (L, L, 128)

    # 2. (N, L) concrete all-zero (multimer & monomer opm_first=False).
    res_n = trunk_ops.try_run_native_extra_msa_stack(
        pair_in, sm, jnp.zeros((5, L), dtype=jnp.float32),
        evoformer_config=_make_evo_cfg(False), global_config=gcfg,
        num_blocks=4, safe_subkey=None, use_dropout=False, skip_all_dropout=True,
        prepacked_slab=slab,
    )
    assert res_n is not None

    # 3. Non-zero (N, L) and unproven traced (N, L) must return None.
    bad_nz = np.zeros((3, L), dtype=np.float32)
    bad_nz[1, 0] = 1.0
    assert trunk_ops.try_run_native_extra_msa_stack(
        pair_in, sm, jnp.asarray(bad_nz),
        evoformer_config=_make_evo_cfg(True), global_config=gcfg,
        num_blocks=4, safe_subkey=None, use_dropout=False, skip_all_dropout=True,
        prepacked_slab=slab,
    ) is None

    unproven_flag: list[bool] = []
    jax.jit(
        lambda em: unproven_flag.append(
            trunk_ops.try_run_native_extra_msa_stack(
                pair_in, sm, em,
                evoformer_config=_make_evo_cfg(True), global_config=gcfg,
                num_blocks=4, safe_subkey=None, use_dropout=False, skip_all_dropout=True,
                prepacked_slab=slab, extra_mask_proven_empty=False,
            ) is None
        ) or jnp.zeros((1,), dtype=jnp.float32)
    )(jnp.zeros((3, L), dtype=jnp.float32))
    assert unproven_flag == [True]

    # 4. Proven traced (N, L) passes (1, L).
    proven_flag: list[bool] = []
    jax.jit(
        lambda em: proven_flag.append(
            trunk_ops.try_run_native_extra_msa_stack(
                pair_in, sm, em,
                evoformer_config=_make_evo_cfg(True), global_config=gcfg,
                num_blocks=4, safe_subkey=None, use_dropout=False, skip_all_dropout=True,
                prepacked_slab=slab, extra_mask_proven_empty=True,
            ) is not None
        ) or jnp.zeros((1,), dtype=jnp.float32)
    )(jnp.zeros((3, L), dtype=jnp.float32))
    assert proven_flag == [True]

    assert all(sh == (1, L) for sh, _s in calls)
    assert all((s is None or s == 0) for _sh, s in calls)
    assert float(jnp.sum(traced_out)) == 0.0

    # 5. can_prepack_multimer_pass_dropouts accepts (0, L) and (N, L) all-zero without empty_extra_msa.
    from ariax_formers.core import cuda_env
    monkeypatch.setattr(cuda_env, "cuda_compute_capability", lambda: (12, 0))

    def _make_full_evo_cfg(opm_first: bool = True):
        ec = _make_evo_cfg(opm_first)
        ec.outer_product_mean.num_outer_channel = 32
        ec.outer_product_mean.dropout_rate = 0.0
        ec.msa_row_attention_with_pair_bias = SimpleNamespace(num_head=8, dropout_rate=prng_pack.RATE_MSA_ROW)
        ec.msa_column_attention = SimpleNamespace(num_head=8, dropout_rate=0.0)
        ec.msa_transition = SimpleNamespace(num_intermediate_factor=4, dropout_rate=0.0)
        ec.triangle_attention_starting_node.num_head = 4
        ec.triangle_attention_ending_node.num_head = 4
        return ec

    evo_full_cfg = SimpleNamespace(
        evoformer_num_block=48,
        num_extra_msa=4,
        extra_msa_stack_num_block=4,
        pair_channel=128,
        msa_channel=256,
        evoformer=_make_full_evo_cfg(True),
        template=SimpleNamespace(enabled=False),
    )
    sm_head = SimpleNamespace(
        weight=1.0,
        num_layer=8, num_channel=384, num_head=12, num_scalar_qk=16, num_scalar_v=16,
        num_point_qk=4, num_point_v=8, num_layer_in_transition=3,
        sidechain=SimpleNamespace(num_channel=128, num_residual_block=2),
        dropout=prng_pack.RATE_SM,
    )
    full_cfg = SimpleNamespace(
        embeddings_and_evoformer=evo_full_cfg,
        heads=SimpleNamespace(get=lambda k, d=None: sm_head if k == "structure_module" else d),
    )
    for n_ex in (0, 3):
        batch = {
            "entity_id": jnp.ones((L,), dtype=jnp.int32),
            "aatype": jnp.zeros((L,), dtype=jnp.int32),
            "msa_feat": jnp.zeros((4, L, 49), dtype=jnp.float32),
            "all_atom_positions": jnp.zeros((L, 37, 3), dtype=jnp.float32),
            "seq_mask": jnp.ones((L,), dtype=jnp.float32),
            "extra_msa_mask": jnp.zeros((n_ex, L), dtype=jnp.float32),
            "_tc2_trunk_slab": slab,
            "_tc2_extra_slab": slab,
            "_tc2_sm_slab": slab,
        }
        plan = trunk_ops.can_prepack_multimer_pass_dropouts(full_cfg, gcfg, batch, skip_all_dropout=False)
        assert plan is not None and plan["L"] == L

    # 6. native_trunk_eligible accepts model_family="monomer".
    evo_elig = _make_full_evo_cfg(False)
    ok_m, reason_m = trunk_ops.native_trunk_eligible(
        evoformer_config=evo_elig, global_config=gcfg,
        model_family="monomer", num_blocks=48, l_dim=128,
    )
    assert ok_m is True, f"Expected monomer eligible, got {(ok_m, reason_m)}"
    ok_bad, reason_bad = trunk_ops.native_trunk_eligible(
        evoformer_config=evo_elig, global_config=gcfg,
        model_family="bogus", num_blocks=48, l_dim=128,
    )
    assert ok_bad is False and reason_bad == "model_family=bogus"


def test_p15_monomer_tmpl64_and_sm_weight_packing(monkeypatch):
    """Verify monomer TemplatePairStack and StructureModule weight transforms and FFI attrs."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import trunk_ops

    captured: list[tuple[str, tuple, dict]] = []

    def _fake_ffi_call(target, out_types, vmap_method="sequential"):
        def _invoke(*args, **kwargs):
            captured.append((target, args, kwargs))
            return jnp.zeros(out_types.shape, dtype=out_types.dtype)
        return _invoke

    monkeypatch.setattr(trunk_ops, "ensure_trunk_registered", lambda cc=None, cmdbuf=True: (SimpleNamespace(), "sm120a", 0))
    monkeypatch.setattr(trunk_ops, "_query_sm_sizes", lambda *a, **kw: SimpleNamespace(weight_slab_bytes=1024))
    monkeypatch.setattr(trunk_ops, "_record_slab_meta", lambda *a, **kw: None)
    monkeypatch.setattr(trunk_ops.jax.ffi, "ffi_call", _fake_ffi_call)

    # 1. Monomer TemplatePairStack packing (uses __layer_stack_no_state, no output_linear required).
    ti = "alphafold/alphafold_iteration/evoformer/template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state"
    tparams: dict[str, dict] = {}
    for tm in ("triangle_multiplication_outgoing", "triangle_multiplication_incoming"):
        tparams[f"{ti}/{tm}/layer_norm_input"] = {"scale": np.ones((2, 64)), "offset": np.zeros((2, 64))}
        for proj in ("left_projection", "right_projection", "left_gate", "right_gate"):
            tparams[f"{ti}/{tm}/{proj}"] = {"weights": np.zeros((2, 64, 64)), "bias": np.zeros((2, 64))}
        tparams[f"{ti}/{tm}/center_layer_norm"] = {"scale": np.ones((2, 64)), "offset": np.zeros((2, 64))}
        tparams[f"{ti}/{tm}/output_projection"] = {"weights": np.zeros((2, 64, 64)), "bias": np.zeros((2, 64))}
        tparams[f"{ti}/{tm}/gating_linear"] = {"weights": np.zeros((2, 64, 64)), "bias": np.zeros((2, 64))}
    for ta in ("triangle_attention_starting_node", "triangle_attention_ending_node"):
        tparams[f"{ti}/{ta}"] = {"feat_2d_weights": np.zeros((2, 64, 4))}
        tparams[f"{ti}/{ta}/query_norm"] = {"scale": np.ones((2, 64)), "offset": np.zeros((2, 64))}
        tparams[f"{ti}/{ta}/attention"] = {
            "query_w": np.zeros((2, 64, 4, 16)), "key_w": np.zeros((2, 64, 4, 16)),
            "value_w": np.zeros((2, 64, 4, 16)), "gating_w": np.zeros((2, 64, 4, 16)),
            "gating_b": np.zeros((2, 4, 16)), "output_w": np.zeros((2, 4, 16, 64)),
            "output_b": np.zeros((2, 64)),
        }
    tparams[f"{ti}/pair_transition/input_layer_norm"] = {"scale": np.ones((2, 64)), "offset": np.zeros((2, 64))}
    tparams[f"{ti}/pair_transition/transition1"] = {"weights": np.zeros((2, 64, 128)), "bias": np.zeros((2, 128))}
    tparams[f"{ti}/pair_transition/transition2"] = {"weights": np.zeros((2, 128, 64)), "bias": np.zeros((2, 64))}
    slab_t = trunk_ops.pack_model_tmpl64_slab(tparams, num_blocks=2, model_family="monomer")
    assert slab_t.slab.shape[0] > 0
    assert any("tmpl64" in tgt for tgt, _, _ in captured)

    # 2. Monomer StructureModule packing (verify exact split & transpose math + scalar biases).
    sm = trunk_ops._SM_SCOPE
    ipa = f"{sm}/fold_iteration/invariant_point_attention"
    fi = f"{sm}/fold_iteration"
    sc = f"{fi}/rigid_sidechain"

    rng = np.random.default_rng(42)
    q_sc_w = rng.standard_normal((384, 12 * 16), dtype=np.float32)
    q_sc_b = rng.standard_normal((12 * 16,), dtype=np.float32)
    kv_sc_w = rng.standard_normal((384, 12 * 32), dtype=np.float32)
    kv_sc_b = rng.standard_normal((12 * 32,), dtype=np.float32)
    q_pt_w = rng.standard_normal((384, 3 * 12 * 4), dtype=np.float32)
    q_pt_b = rng.standard_normal((3 * 12 * 4,), dtype=np.float32)
    kv_pt_w = rng.standard_normal((384, 3 * 12 * 12), dtype=np.float32)
    kv_pt_b = rng.standard_normal((3 * 12 * 12,), dtype=np.float32)
    aff_w = rng.standard_normal((384, 6), dtype=np.float32)
    aff_b = rng.standard_normal((6,), dtype=np.float32)

    sparams = {
        f"{sm}/single_layer_norm": {"scale": np.ones((384,), np.float32), "offset": np.zeros((384,), np.float32)},
        f"{sm}/initial_projection": {"weights": np.zeros((384, 384), np.float32), "bias": np.zeros((384,), np.float32)},
        f"{sm}/pair_layer_norm": {"scale": np.ones((128,), np.float32), "offset": np.zeros((128,), np.float32)},
        f"{ipa}/attention_2d": {"weights": np.zeros((128, 12), np.float32), "bias": np.zeros((12,), np.float32)},
        ipa: {"trainable_point_weights": np.zeros((12,), np.float32)},
        f"{ipa}/q_scalar": {"weights": q_sc_w, "bias": q_sc_b},
        f"{ipa}/kv_scalar": {"weights": kv_sc_w, "bias": kv_sc_b},
        f"{ipa}/q_point_local": {"weights": q_pt_w, "bias": q_pt_b},
        f"{ipa}/kv_point_local": {"weights": kv_pt_w, "bias": kv_pt_b},
        f"{ipa}/output_projection": {"weights": np.zeros((2112, 384), np.float32), "bias": np.zeros((384,), np.float32)},
        f"{fi}/attention_layer_norm": {"scale": np.ones((384,), np.float32), "offset": np.zeros((384,), np.float32)},
        f"{fi}/transition": {"weights": np.zeros((384, 384), np.float32), "bias": np.zeros((384,), np.float32)},
        f"{fi}/transition_1": {"weights": np.zeros((384, 384), np.float32), "bias": np.zeros((384,), np.float32)},
        f"{fi}/transition_2": {"weights": np.zeros((384, 384), np.float32), "bias": np.zeros((384,), np.float32)},
        f"{fi}/transition_layer_norm": {"scale": np.ones((384,), np.float32), "offset": np.zeros((384,), np.float32)},
        f"{fi}/affine_update": {"weights": aff_w, "bias": aff_b},
        f"{sc}/input_projection": {"weights": np.zeros((384, 128), np.float32), "bias": np.zeros((128,), np.float32)},
        f"{sc}/input_projection_1": {"weights": np.zeros((384, 128), np.float32), "bias": np.zeros((128,), np.float32)},
        f"{sc}/resblock1": {"weights": np.zeros((128, 128), np.float32), "bias": np.zeros((128,), np.float32)},
        f"{sc}/resblock2": {"weights": np.zeros((128, 128), np.float32), "bias": np.zeros((128,), np.float32)},
        f"{sc}/resblock1_1": {"weights": np.zeros((128, 128), np.float32), "bias": np.zeros((128,), np.float32)},
        f"{sc}/resblock2_1": {"weights": np.zeros((128, 128), np.float32), "bias": np.zeros((128,), np.float32)},
        f"{sc}/unnormalized_angles": {"weights": np.zeros((128, 14), np.float32), "bias": np.zeros((14,), np.float32)},
    }
    captured.clear()
    trunk_ops.pack_model_sm_slab(sparams, model_family="monomer")
    assert len(captured) == 1
    tgt, args, kwargs = captured[0]
    assert "tc2_trunk_pack_sm_slab" in tgt
    assert int(kwargs["has_scalar_bias"]) == 1

    # Verify exact argument slices: q/k/v scalar weights, point weights/biases, affine_update, scalar biases.
    np.testing.assert_array_equal(np.asarray(args[9]), q_sc_w.reshape(384, 12, 16))
    np.testing.assert_array_equal(np.asarray(args[10]), kv_sc_w.reshape(384, 12, 32)[:, :, :16])
    np.testing.assert_array_equal(np.asarray(args[11]), kv_sc_w.reshape(384, 12, 32)[:, :, 16:])
    np.testing.assert_array_equal(np.asarray(args[12]), q_pt_w.reshape(384, 3, 12, 4).transpose(0, 2, 1, 3).reshape(384, 12, 12))
    np.testing.assert_array_equal(np.asarray(args[13]), q_pt_b.reshape(3, 12, 4).transpose(1, 0, 2).reshape(12, 12))
    np.testing.assert_array_equal(np.asarray(args[14]), kv_pt_w.reshape(384, 3, 12, 12)[:, :, :, :4].transpose(0, 2, 1, 3).reshape(384, 12, 12))
    np.testing.assert_array_equal(np.asarray(args[15]), kv_pt_b.reshape(3, 12, 12)[:, :, :4].transpose(1, 0, 2).reshape(12, 12))
    np.testing.assert_array_equal(np.asarray(args[16]), kv_pt_w.reshape(384, 3, 12, 12)[:, :, :, 4:].transpose(0, 2, 1, 3).reshape(384, 12, 24))
    np.testing.assert_array_equal(np.asarray(args[17]), kv_pt_b.reshape(3, 12, 12)[:, :, 4:].transpose(1, 0, 2).reshape(12, 24))
    np.testing.assert_array_equal(np.asarray(args[30]), aff_w)
    np.testing.assert_array_equal(np.asarray(args[31]), aff_b)
    np.testing.assert_array_equal(np.asarray(args[-3]), q_sc_b.reshape(192))
    np.testing.assert_array_equal(np.asarray(args[-2]), kv_sc_b.reshape(12, 32)[:, :16].reshape(192))
    np.testing.assert_array_equal(np.asarray(args[-1]), kv_sc_b.reshape(12, 32)[:, 16:].reshape(192))


def _extract_fn_block(path, signature_substring: str) -> str:
    text = path.read_text(encoding="utf-8")
    idx = text.find(signature_substring)
    assert idx >= 0, f"{signature_substring!r} not found in {path}"
    brace = text.find("{", idx)
    assert brace >= 0
    depth = 0
    for pos in range(brace, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[idx:pos + 1]
    raise AssertionError(f"Unbalanced braces for {signature_substring!r} in {path}")


def test_p15_raw_block_validators_sm90_sm120(tmp_path):
    """P0 #1: Real SM90 & SM120 TM/TA weight validators accept canonical and raw-block payloads, reject corrupted."""
    root = csrc_root()
    abi_dir = root / "core" / "abi"
    core_dir = root / "core" / "core"

    panres_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm120a" / "trimul_sm120a_panres.cuh",
        "inline bool unpack_sm120_tm_weights(",
    )
    opt_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm120a" / "trimul_sm120a_opt.cuh",
        "inline bool unpack_sm120_tm_weights(",
    )
    ta90_fb_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm90a" / "triattn_sm90a_fused_bwd_tu.cu",
        "inline bool unpack_weights(",
    )
    ta90_oc_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm90a" / "triattn_sm90a_onchip_tu.cu",
        "inline bool unpack_weights(",
    )
    tm90_cr_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm90a" / "trimul_sm90a_chanres_tu.cu",
        "inline bool unpack_weights(",
    )
    tm90_c4_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm90a" / "trimul_sm90a_cluster4_tu.cu",
        "inline bool c4_unpack_w(",
    )
    tm90_k3_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm90a" / "trimul_sm90a_fused_ctr_k3_tu.cu",
        "inline bool unpack_weights(",
    )
    tm90_kf_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm90a" / "trimul_sm90a_k1k3b_fast_tu.cu",
        "inline bool unpack_weights(",
    )
    tm90_v6_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm90a" / "trimul_sm90a_v6_tu.cu",
        "inline bool unpack_weights(",
    )
    w8_ta_fn = _extract_fn_block(
        root / "core" / "engine" / "evoformer_48.cpp",
        "inline bool w8_unpack_ta_weights(",
    )

    harness = tmp_path / "test_raw_validators.cpp"
    harness.write_text(
        f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "tc2_arch_ops.h"
#include "tc2_weight_layout.hpp"

using bf = uint16_t;
namespace ta {{ using bf = uint16_t; }}
static constexpr int kD = 128;
static constexpr int kNcol = 512;

struct Sm120TriMulWeightPtrs {{
  const bf* w1; const float* vs; const float* vb;
  const bf* wo3; const float* so; const float* eo;
  const bf* wg3; const float* sg; const float* eg;
  const bf* wdx; const bf* wgo_raw; const bf* wo_t;
  const float* spx; const float* eo2;
  const float* gi; const float* bi; const float* go; const float* bo_ln;
}};
struct TmSm90Weights {{
  const bf* w1; const bf* wt5; const bf* wo; const bf* wgo;
  const float* bg_bias; const float* bp_bias; const float* bo_bias; const float* bgo_bias;
  const float* gi; const float* bi; const float* go; const float* bo_ln;
}};
struct TmV6Weights {{
  const bf* w1; const bf* wt5; const bf* wo; const bf* wgo;
  const float* bg_bias; const float* bp_bias; const float* bo_bias; const float* bgo_bias;
  const float* gi; const float* bi; const float* go; const float* bo_ln;
}};
struct TmC4Weights {{
  const bf* w1; const bf* wo; const bf* wgo;
  const float* bg_bias; const float* bp_bias; const float* bo_bias; const float* bgo_bias;
  const float* gi; const float* bi; const float* go; const float* bo_ln;
}};
struct TaSm90Weights {{
  const bf* w4; const bf* wb16; const float* wb_f32; const float* gb_f32;
  const float* bo_f32; const bf* wo; const float* gamma; const float* beta;
}};

inline bool is_aligned(const void* p, uint64_t a) {{ return (reinterpret_cast<uintptr_t>(p) % a) == 0ULL; }}
inline bool c4_aligned(const void* p, uint64_t a) {{ return is_aligned(p, a); }}
inline bool range_valid(const void* p, uint64_t n) {{ return p != nullptr && reinterpret_cast<uintptr_t>(p) <= UINTPTR_MAX - n; }}
inline bool c4_range_ok(const void* p, uint64_t n) {{ return range_valid(p, n); }}

namespace sm120_panres {{ {panres_fn} }}
namespace sm120_opt {{ {opt_fn} }}
namespace sm90_ta_fb {{ {ta90_fb_fn} }}
namespace sm90_ta_oc {{ {ta90_oc_fn} }}
namespace sm90_tm_cr {{ {tm90_cr_fn} }}
namespace sm90_tm_c4 {{ {tm90_c4_fn} }}
namespace sm90_tm_k3 {{ {tm90_k3_fn} }}
namespace sm90_tm_kf {{ {tm90_kf_fn} }}
namespace sm90_tm_v6 {{ {tm90_v6_fn} }}
namespace sm90_w8_ta {{ using namespace tc2::trunk; {w8_ta_fn} }}

int main() {{
  alignas(256) uint8_t slab[256] = {{0}};
  // SM120 TM: canonical 1-blk, canonical multi-blk, raw 1-blk, and corruptions.
  for (int out = 0; out <= 1; ++out) {{
    Tc2BlockWeightOffsets c1 = tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM120A, 1u, 0u);
    Tc2BlockWeightOffsets cm = tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM120A, 4u, 2u);
    Tc2BlockWeightOffsets rw = tc2::trunk::wl_compute_raw_block_offsets(TC2_ARCH_SM120A);
    Tc2SublayerWeightDesc d_c1 = out ? c1.trimul_out : c1.trimul_in;
    Tc2SublayerWeightDesc d_cm = out ? cm.trimul_out : cm.trimul_in;
    Tc2SublayerWeightDesc d_rw = out ? rw.trimul_out : rw.trimul_in;
    Tc2SublayerWeightDesc d_raw_noflag = d_rw; d_raw_noflag.flags &= ~TC2_WFLAG_RAW_BLOCK_PAYLOAD;
    Tc2SublayerWeightDesc d_can_withflag = d_c1; d_can_withflag.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
    Tc2SublayerWeightDesc d_bad_off = d_rw; d_bad_off.offset += 256ULL;
    Tc2SublayerWeightDesc d_bad_swap = d_rw; d_bad_swap.flags ^= TC2_WFLAG_HALF_SWAPPED_INCOMING;
    Tc2SublayerWeightDesc d_bad_bytes = d_rw; d_bad_bytes.bytes -= 256ULL;
    Tc2SublayerWeightDesc d_bad_lay = d_rw; d_bad_lay.layout_kind = TC2_WLAYOUT_SM90_TRIMUL_BF16;

    Sm120TriMulWeightPtrs wp{{}};
    assert(sm120_panres::unpack_sm120_tm_weights(slab, &d_c1, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(sm120_panres::unpack_sm120_tm_weights(slab, &d_cm, TC2_ARCH_SM120A, 4u, out != 0, &wp));
    assert(sm120_panres::unpack_sm120_tm_weights(slab, &d_rw, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_panres::unpack_sm120_tm_weights(slab, &d_rw, TC2_ARCH_SM120A, 2u, out != 0, &wp));
    assert(!sm120_panres::unpack_sm120_tm_weights(slab, &d_raw_noflag, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_panres::unpack_sm120_tm_weights(slab, &d_can_withflag, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_panres::unpack_sm120_tm_weights(slab, &d_bad_off, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_panres::unpack_sm120_tm_weights(slab, &d_bad_swap, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_panres::unpack_sm120_tm_weights(slab, &d_bad_bytes, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_panres::unpack_sm120_tm_weights(slab, &d_bad_lay, TC2_ARCH_SM120A, 1u, out != 0, &wp));

    assert(sm120_opt::unpack_sm120_tm_weights(slab, &d_c1, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(sm120_opt::unpack_sm120_tm_weights(slab, &d_cm, TC2_ARCH_SM120A, 4u, out != 0, &wp));
    assert(sm120_opt::unpack_sm120_tm_weights(slab, &d_rw, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_opt::unpack_sm120_tm_weights(slab, &d_rw, TC2_ARCH_SM120A, 2u, out != 0, &wp));
    assert(!sm120_opt::unpack_sm120_tm_weights(slab, &d_raw_noflag, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_opt::unpack_sm120_tm_weights(slab, &d_can_withflag, TC2_ARCH_SM120A, 1u, out != 0, &wp));
    assert(!sm120_opt::unpack_sm120_tm_weights(slab, &d_bad_off, TC2_ARCH_SM120A, 1u, out != 0, &wp));
  }}

  // SM90 TM & TA validators.
  Tc2ExecContext ctx{{}}; ctx.arch_id = TC2_ARCH_SM90A; ctx.weight_slab_base = slab;
  Tc2Dims d1{{}}; d1.N_blocks = 1u;
  Tc2Dims d4{{}}; d4.N_blocks = 4u;
  Tc2BlockWeightOffsets s1 = tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, 1u, 0u);
  Tc2BlockWeightOffsets s4 = tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, 4u, 3u);
  Tc2BlockWeightOffsets sr = tc2::trunk::wl_compute_raw_block_offsets(TC2_ARCH_SM90A);
  const uint64_t expected_blk = tc2::trunk::wl_block_bytes(TC2_ARCH_SM90A);
  const uint64_t expected_s1 = tc2::trunk::wl_total_slab_bytes(TC2_ARCH_SM90A, 1u);

  for (int out = 0; out <= 1; ++out) {{
    Tc2SublayerWeightDesc dc = out ? s1.trimul_out : s1.trimul_in;
    Tc2SublayerWeightDesc dm = out ? s4.trimul_out : s4.trimul_in;
    Tc2SublayerWeightDesc dr = out ? sr.trimul_out : sr.trimul_in;
    Tc2SublayerWeightDesc dbad_noflag = dr; dbad_noflag.flags &= ~TC2_WFLAG_RAW_BLOCK_PAYLOAD;
    Tc2SublayerWeightDesc dbad_off = dr; dbad_off.offset += 256ULL;
    TmSm90Weights w{{}}; TmV6Weights wv6{{}}; TmC4Weights wc4{{}}; uint64_t sb = 0; uint32_t bi = 99;
    assert(sm90_tm_cr::unpack_weights(&ctx, &d1, &dc, out, &w, &sb, &bi) && sb == expected_s1 && bi == 0);
    assert(sm90_tm_cr::unpack_weights(&ctx, &d4, &dm, out, &w, &sb, &bi) && bi == 3);
    assert(sm90_tm_cr::unpack_weights(&ctx, &d1, &dr, out, &w, &sb, &bi) && sb == expected_blk && bi == 0);
    assert(!sm90_tm_cr::unpack_weights(&ctx, &d4, &dr, out, &w, &sb, &bi));
    assert(!sm90_tm_cr::unpack_weights(&ctx, &d1, &dbad_noflag, out, &w, &sb, &bi));
    assert(!sm90_tm_cr::unpack_weights(&ctx, &d1, &dbad_off, out, &w, &sb, &bi));

    assert(sm90_tm_k3::unpack_weights(&ctx, &d1, &dc, out, &w, &sb, &bi) && sb == expected_s1);
    assert(sm90_tm_k3::unpack_weights(&ctx, &d1, &dr, out, &w, &sb, &bi) && sb == expected_blk && bi == 0);
    assert(!sm90_tm_k3::unpack_weights(&ctx, &d1, &dbad_noflag, out, &w, &sb, &bi));

    assert(sm90_tm_kf::unpack_weights(&ctx, &d1, &dc, out, &w, &sb, &bi) && sb == expected_s1);
    assert(sm90_tm_kf::unpack_weights(&ctx, &d1, &dr, out, &w, &sb, &bi) && sb == expected_blk && bi == 0);
    assert(!sm90_tm_kf::unpack_weights(&ctx, &d1, &dbad_off, out, &w, &sb, &bi));

    assert(sm90_tm_v6::unpack_weights(&ctx, &d1, &dc, out, &wv6, &sb, &bi) && sb == expected_s1);
    assert(sm90_tm_v6::unpack_weights(&ctx, &d1, &dr, out, &wv6, &sb, &bi) && sb == expected_blk && bi == 0);
    assert(!sm90_tm_v6::unpack_weights(&ctx, &d1, &dbad_noflag, out, &wv6, &sb, &bi));

    assert(sm90_tm_c4::c4_unpack_w(&ctx, &d1, &dc, out, &wc4));
    assert(sm90_tm_c4::c4_unpack_w(&ctx, &d4, &dm, out, &wc4));
    assert(sm90_tm_c4::c4_unpack_w(&ctx, &d1, &dr, out, &wc4));
    assert(!sm90_tm_c4::c4_unpack_w(&ctx, &d4, &dr, out, &wc4));
    assert(!sm90_tm_c4::c4_unpack_w(&ctx, &d1, &dbad_noflag, out, &wc4));
    assert(!sm90_tm_c4::c4_unpack_w(&ctx, &d1, &dbad_off, out, &wc4));
  }}

  for (int dir = 0; dir <= 1; ++dir) {{
    Tc2SublayerWeightDesc dc = dir ? s1.triattn_end : s1.triattn_start;
    Tc2SublayerWeightDesc dr = dir ? sr.triattn_end : sr.triattn_start;
    Tc2SublayerWeightDesc dbad_noflag = dr; dbad_noflag.flags &= ~TC2_WFLAG_RAW_BLOCK_PAYLOAD;
    Tc2SublayerWeightDesc dbad_off = dr; dbad_off.offset += 256ULL;
    TaSm90Weights ta{{}}; const uint8_t* wbase = nullptr; uint64_t sb = 0; uint32_t bi = 99;
    assert(sm90_ta_fb::unpack_weights(&ctx, &d1, &dc, dir, &ta, &sb, &bi) && sb == expected_s1 && bi == 0);
    assert(sm90_ta_fb::unpack_weights(&ctx, &d1, &dr, dir, &ta, &sb, &bi) && sb == expected_blk && bi == 0);
    assert(!sm90_ta_fb::unpack_weights(&ctx, &d4, &dr, dir, &ta, &sb, &bi));
    assert(!sm90_ta_fb::unpack_weights(&ctx, &d1, &dbad_noflag, dir, &ta, &sb, &bi));

    assert(sm90_ta_oc::unpack_weights(&ctx, &d1, &dc, dir, &ta, &sb, &bi) && sb == expected_s1 && bi == 0);
    assert(sm90_ta_oc::unpack_weights(&ctx, &d1, &dr, dir, &ta, &sb, &bi) && sb == expected_blk && bi == 0);
    assert(!sm90_ta_oc::unpack_weights(&ctx, &d1, &dbad_off, dir, &ta, &sb, &bi));

    assert(sm90_w8_ta::w8_unpack_ta_weights(&ctx, &d1, &dc, dir, &wbase, &sb) && sb == expected_s1);
    assert(sm90_w8_ta::w8_unpack_ta_weights(&ctx, &d1, &dr, dir, &wbase, &sb) && sb == expected_blk);
    assert(!sm90_w8_ta::w8_unpack_ta_weights(&ctx, &d4, &dr, dir, &wbase, &sb));
    assert(!sm90_w8_ta::w8_unpack_ta_weights(&ctx, &d1, &dbad_noflag, dir, &wbase, &sb));
    assert(!sm90_w8_ta::w8_unpack_ta_weights(&ctx, &d1, &dbad_off, dir, &wbase, &sb));
  }}
  std::puts("RAW_VALIDATORS_OK");
  return 0;
}}
""",
        encoding="utf-8",
    )
    for cxx_idx, cxx in enumerate(_available_cxx_compilers()):
        exe = tmp_path / f"raw_val_{cxx_idx}"
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             f"-I{abi_dir}", f"-I{core_dir}", str(harness), "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "RAW_VALIDATORS_OK" in res.stdout


def test_p15_c_abi_v2_and_zero_init_safety(tmp_path):
    """P0 #2: ABI v2 bump, LP64 sizeof asserts, zero-init safe no_tail/opm_not_first, runtime checks."""
    root = csrc_root()
    abi_dir = root / "core" / "abi"
    engine_dir = root / "core" / "engine"
    chk_cpp = tmp_path / "abi_v2_chk.cpp"
    chk_cpp.write_text(
        """
#include <cassert>
#include <cstdio>
#include "afm_core_api.h"
#include "aux_evo_engine.hpp"
int main() {
  static_assert(AFM_CORE_API_VERSION == 3u, "Expected API v3");
  AfmTmpl64FwdArgs tf{};
  AfmTmpl64BwdArgs tb{};
  Tc2Tmpl64RunArgs tr{};
  AfmExtraMsaFwdArgs ef{};
  AfmExtraMsaBwdArgs eb{};
  assert(tf.no_tail == 0u);  // Zero-init -> default multimer tail [L,L,128]
  assert(tb.no_tail == 0u);
  assert(tr.no_tail == 0u);
  assert(ef.opm_not_first == 0u);  // Zero-init -> default opm_first=1
  assert(eb.opm_not_first == 0u);
  std::puts("ABI_V2_OK");
  return 0;
}
""",
        encoding="utf-8",
    )
    for cxx_idx, cxx in enumerate(_available_cxx_compilers()):
        exe = tmp_path / f"abi_v2_{cxx_idx}"
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             f"-I{abi_dir}", f"-I{engine_dir}", str(chk_cpp), "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "ABI_V2_OK" in res.stdout

    # trunk_ffi.cpp calls check_core_api_version() and rejects mismatched afm_core_api_version().
    ffi_src = (root / "jax_ffi" / "trunk_ffi.cpp").read_text(encoding="utf-8")
    assert "check_core_api_version()" in ffi_src
    assert ffi_src.count("check_core_api_version();") >= 19
    assert "args.no_tail = has_tail ? 0u : 1u;" in ffi_src
    assert "afm_core_extra_msa_plan_sizes_v2(" in ffi_src

    # trunk_ops._ensure_core_api_version rejects missing, v1, v3 and accepts v2.
    from ariax_formers.jax import trunk_ops

    def _mk_lib(ver):
        return SimpleNamespace(afm_core_api_version=(lambda: ver))

    trunk_ops._ensure_core_api_version(_mk_lib(3))
    with pytest.raises(RuntimeError, match="missing afm_core_api_version"):
        trunk_ops._ensure_core_api_version(SimpleNamespace())
    for bad in (0, 1, 2, 4):
        with pytest.raises(RuntimeError, match=f"got {bad}, expected 3"):
            trunk_ops._ensure_core_api_version(_mk_lib(bad))


def test_p15_jit_before_grad_pair_step_and_legacy_stack(monkeypatch):
    """P1 #4: Tracing jax.jit(f) before jax.grad(f) succeeds without bare nosave FFI errors."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import trunk_ops, build as trunk_build

    seen_calls: list[tuple[str, int]] = []
    plan_tiers: list[int] = []

    def _fake_plan(aid, l_dim, nb, preset, *a, **kw):
        plan_tiers.append(int(preset))
        eff = trunk_build.TC2_TAPE_TIER_0_NONE if preset == trunk_build.TC2_TAPE_TIER_0_NONE else trunk_build.TC2_TAPE_TIER_4_FULL_SAVE
        return SimpleNamespace(
            status=trunk_build.TC2_OK,
            fits_budget=True,
            preset_effective=eff,
            total_tape_bytes=1024 if eff != trunk_build.TC2_TAPE_TIER_0_NONE else 0,
            peak_scratch_bytes=1024,
            estimated_total_vram_bytes=2048,
        )

    def _fake_ffi_call(target, out_types, vmap_method="sequential"):
        def _invoke(*args, **kwargs):
            seen_calls.append((target, int(kwargs.get("preset", -1))))
            is_tup = isinstance(out_types, tuple)
            specs = out_types if is_tup else (out_types,)
            outs = []
            for idx, s in enumerate(specs):
                if idx == 0 and s.dtype == jnp.bfloat16 and tuple(s.shape) == tuple(args[0].shape):
                    outs.append((args[0].astype(jnp.float32) * 1.5).astype(jnp.bfloat16))
                else:
                    outs.append(jnp.zeros(s.shape, dtype=s.dtype))
            return tuple(outs) if is_tup else outs[0]
        return _invoke

    fake_lib = SimpleNamespace(tc2_trunk_extra_scratch_bytes=lambda *a: 0)
    monkeypatch.setattr(trunk_ops, "ensure_trunk_registered", lambda **kw: (fake_lib, "sm120a", 0))
    monkeypatch.setattr(trunk_ops, "_plan_for_call", _fake_plan)
    monkeypatch.setattr(trunk_ops, "_wl_block_bytes", lambda aid: 64)
    monkeypatch.setattr(trunk_ops.jax.ffi, "ffi_call", _fake_ffi_call)

    L = 16
    z0 = jnp.ones((L, L, 128), dtype=jnp.bfloat16)
    sm = jnp.ones((L,), dtype=jnp.uint8)
    blk = jnp.zeros((64,), dtype=jnp.uint8)

    # 1. trunk_pair_step_from_evo_slab with save_for_bwd=False, require_grad=False.
    f_step = jax.jit(
        lambda z: jnp.sum(
            trunk_ops.trunk_pair_step_from_evo_slab(
                z, sm, blk, save_for_bwd=False, require_grad=False, arch_id=120, cmdbuf=False
            ).astype(jnp.float32)
        )
    )
    jax.make_jaxpr(f_step)(z0)
    assert any("tc2_trunk_pair_fwd_nosave" in t for t, _ in seen_calls)
    assert not any(t.endswith("_d0") and "pair_fwd_sm120a" in t for t, _ in seen_calls)
    assert trunk_build.TC2_TAPE_TIER_4_FULL_SAVE not in plan_tiers

    seen_calls.clear()
    plan_tiers.clear()
    g_step = jax.grad(f_step)(z0)
    assert g_step.shape == z0.shape
    assert float(jnp.sum(g_step.astype(jnp.float32))) > 0.0
    assert any("tc2_trunk_pair_fwd_" in t and "nosave" not in t for t, _ in seen_calls)
    assert any("tc2_trunk_pair_bwd_" in t for t, _ in seen_calls)

    # 2. Legacy trunk_pair_stack.
    seen_calls.clear()
    f_legacy = jax.jit(
        lambda z: jnp.sum(
            trunk_ops.trunk_pair_stack(
                z, sm, blk, num_blocks=2, preset=trunk_build.TC2_TAPE_TIER_4_FULL_SAVE, cmdbuf=False
            ).astype(jnp.float32)
        )
    )
    jax.make_jaxpr(f_legacy)(z0)
    assert any("tc2_trunk_pair_fwd_nosave" in t for t, _ in seen_calls)
    seen_calls.clear()
    g_legacy = jax.grad(f_legacy)(z0)
    assert g_legacy.shape == z0.shape
    assert any("tc2_trunk_pair_fwd_" in t and "nosave" not in t for t, _ in seen_calls)
    assert any("tc2_trunk_pair_bwd_" in t for t, _ in seen_calls)


def test_p15_extra_msa_monomer_t1_replay_and_opm_first(tmp_path, monkeypatch):
    """P1 #5: Monomer ExtraMSA (opm_first=0) omits illegal pair_in alias in T1 replay and threads opm_first."""
    root = csrc_root()
    abi_dir = root / "core" / "abi"
    core_dir = root / "core" / "core"
    aux_src = (root / "core" / "engine" / "aux_evo_engine.cpp").read_text(encoding="utf-8")
    assert "rbt.pair_in = bt.opm_first ? ep.z_bounds[0] : Tc2TapeSlice{};" in aux_src

    vbt_fn = _extract_fn_block(
        root / "core" / "kernels" / "sm120a" / "trimul_sm120a_k1k3b_fast_tu.cu",
        "static inline bool validate_block_tape(",
    )
    harness = tmp_path / "test_extra_t1_tape.cpp"
    harness.write_text(
        f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "tc2_arch_ops.h"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include <limits>
inline bool range_valid_ptr(const void* p, uint64_t n) {{
  return p != nullptr && reinterpret_cast<uintptr_t>(p) <= UINTPTR_MAX - n;
}}
{vbt_fn}
int main() {{
  alignas(256) uint8_t tape_buf[256] = {{0}};
  Tc2ExecContext ctx{{}}; ctx.tape_base = tape_buf; ctx.tape_bytes = 65536ULL;
  Tc2Dims d{{}}; d.N_blocks = 1u; d.L = 16u;
  Tc2BlockTapeDesc rbt{{}};
  rbt.block_index = 0u;
  rbt.block_offset = 0ULL;
  rbt.block_bytes = 4096ULL;
  rbt.tier_effective = TC2_TAPE_TIER_4_FULL_SAVE;
  rbt.save_mask = TC2_SAVE_MASK_TIER_4_FULL_SAVE;
  rbt.z_bounds[0] = {{0ULL, 256ULL}};
  rbt.z_bounds[1] = {{256ULL, 256ULL}};

  // Multimer (opm_first=1): alias pair_in == z_bounds[0] PASSES.
  rbt.opm_first = 1u;
  rbt.pair_in = rbt.z_bounds[0];
  assert(validate_block_tape(&ctx, &d, &rbt, 0u));

  // Monomer (opm_first=0): alias pair_in == z_bounds[0] FAILS.
  rbt.opm_first = 0u;
  rbt.pair_in = rbt.z_bounds[0];
  assert(!validate_block_tape(&ctx, &d, &rbt, 0u));

  // Monomer (opm_first=0): empty replay pair_in PASSES.
  rbt.pair_in = Tc2TapeSlice{{}};
  assert(validate_block_tape(&ctx, &d, &rbt, 0u));
  std::puts("EXTRA_T1_TAPE_OK");
  return 0;
}}
""",
        encoding="utf-8",
    )
    for cxx_idx, cxx in enumerate(_available_cxx_compilers()):
        exe = tmp_path / f"extra_t1_{cxx_idx}"
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             f"-I{abi_dir}", f"-I{core_dir}", str(harness), "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "EXTRA_T1_TAPE_OK" in res.stdout

    # Build CPU core DSO and verify afm_core_extra_msa_plan_sizes_v2 allocates distinct pair_in for opm_first=0.
    stub_cpp = tmp_path / "ops_stub.cpp"
    stub_cpp.write_text(
        """#include "tc2_trunk_abi.h"
#include "tc2_arch_ops.h"
#include "tc2_trunk_internal.hpp"
extern "C" Tc2Status tc2_trunk_extra_msa_scratch_bytes(uint32_t, uint32_t, const Tc2TapePlan*, uint64_t* out) {
  if (!out) return TC2_ERR_INVALID_ARG;
  *out = 4096ULL;
  return TC2_OK;
}
extern "C" TC2_EXPORT Tc2Status tc2_trunk_get_arch_ops(uint32_t arch_id, const Tc2ArchOps** out_ops) {
  if (!out_ops) return TC2_ERR_INVALID_ARG;
  if (arch_id == TC2_ARCH_SM120A) { *out_ops = tc2::trunk::tc2_get_arch_ops_sm120a(); return TC2_OK; }
  if (arch_id == TC2_ARCH_SM90A) { *out_ops = tc2::trunk::tc2_get_arch_ops_sm90a(); return TC2_OK; }
  *out_ops = tc2::trunk::tc2_get_arch_ops_sm80(arch_id);
  return *out_ops ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}
""",
        encoding="utf-8",
    )
    sources = [
        root / "core" / "core" / "afm_core_api.cpp",
        root / "core" / "core" / "tc2_external_tape_pool.cpp",
        root / "core" / "core" / "tc2_tape_planner.cpp",
        root / "core" / "engine" / "structure_module.cpp",
        root / "core" / "ops_tables" / "sm80_table.cpp",
        root / "core" / "ops_tables" / "sm90a_table.cpp",
        root / "core" / "ops_tables" / "sm120a_table.cpp",
    ]
    lib_path = tmp_path / ("libcore_p15.dylib" if sys.platform == "darwin" else "libcore_p15.so")
    flag_shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        [_available_cxx_compilers()[0], "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden", flag_shared,
         "-DTC2_ARCH_ID=120", f"-I{abi_dir}", f"-I{core_dir}",
         *[str(s) for s in sources], str(stub_cpp), "-o", str(lib_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(lib_path))
    lib.afm_core_extra_msa_plan_sizes_v2.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.afm_core_extra_msa_plan_sizes_v2.restype = ctypes.c_int
    for aid in (90, 120):
        t1, s1 = ctypes.c_uint64(), ctypes.c_uint64()
        t0, s0 = ctypes.c_uint64(), ctypes.c_uint64()
        assert lib.afm_core_extra_msa_plan_sizes_v2(aid, 64, 4, 4, 1, ctypes.byref(t1), ctypes.byref(s1)) == 0
        assert lib.afm_core_extra_msa_plan_sizes_v2(aid, 64, 4, 4, 0, ctypes.byref(t0), ctypes.byref(s0)) == 0
        pair_b = 64 * 64 * 128 * 2
        assert t0.value == t1.value + 4 * pair_b, f"arch={aid}: t0={t0.value}, t1={t1.value}, pair_b={pair_b}"

    # Verify try_run_native_extra_msa_stack forwards opm_first=False.
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import trunk_ops

    got_opm: list[bool | None] = []
    monkeypatch.setattr(trunk_ops, "native_aux_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(trunk_ops, "trunk_extra_msa_stack", lambda pair_in, *a, **kw: (got_opm.append(kw.get("opm_first")), pair_in)[1])
    evo_cfg = SimpleNamespace(
        outer_product_mean=SimpleNamespace(first=False),
        triangle_multiplication_outgoing=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
        triangle_multiplication_incoming=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
        triangle_attention_starting_node=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
        triangle_attention_ending_node=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
        pair_transition=SimpleNamespace(dropout_rate=0.0, num_intermediate_factor=4),
    )
    res = trunk_ops.try_run_native_extra_msa_stack(
        jnp.zeros((16, 16, 128), jnp.bfloat16), jnp.ones((16,), jnp.float32), jnp.zeros((0, 16), jnp.float32),
        evoformer_config=evo_cfg, global_config={"use_cueq": False, "bfloat16": True},
        num_blocks=4, safe_subkey=None, use_dropout=False, skip_all_dropout=True,
        prepacked_slab=jnp.zeros((16,), jnp.uint8),
    )
    assert res is not None and got_opm == [False]


def test_p15_prepacked_extra_msa_carry_key_parity(monkeypatch):
    """P1 #6: Prepacked ExtraMSA dropout advances safe_subkey identically to draw_evo_masks."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import trunk_ops, prng_compat

    monkeypatch.setattr(trunk_ops, "native_aux_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(prng_pack, "gpu_threefry_enabled", lambda: False)
    monkeypatch.setattr(trunk_ops, "trunk_extra_msa_stack", lambda pair_in, *a, **kw: pair_in)

    pair_in = jnp.zeros((16, 16, 128), jnp.bfloat16)
    sm = jnp.ones((16,), jnp.float32)
    em = jnp.zeros((0, 16), jnp.float32)
    slab = jnp.zeros((16,), jnp.uint8)
    gcfg = {"use_cueq": False, "bfloat16": True}
    for opm_first in (True, False):
        evo_cfg = SimpleNamespace(
            outer_product_mean=SimpleNamespace(first=opm_first),
            triangle_multiplication_outgoing=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            triangle_multiplication_incoming=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            triangle_attention_starting_node=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            triangle_attention_ending_node=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR),
            pair_transition=SimpleNamespace(dropout_rate=0.0, num_intermediate_factor=4),
        )
        root_k = jax.random.PRNGKey(42)
        _, carry_ord = trunk_ops.try_run_native_extra_msa_stack(
            pair_in, sm, em, evoformer_config=evo_cfg, global_config=gcfg,
            num_blocks=4, safe_subkey=prng_compat.SafeKey(root_k),
            use_dropout=True, skip_all_dropout=False, prepacked_slab=slab,
        )
        _, carry_pre = trunk_ops.try_run_native_extra_msa_stack(
            pair_in, sm, em, evoformer_config=evo_cfg, global_config=gcfg,
            num_blocks=4, safe_subkey=prng_compat.SafeKey(root_k),
            use_dropout=True, skip_all_dropout=False, prepacked_slab=slab,
            prepacked_keep_extra_pair=jnp.ones((4, 4, 16, 128), jnp.uint8),
        )
        assert carry_ord is not None and carry_pre is not None
        np.testing.assert_array_equal(np.asarray(carry_pre.get()), np.asarray(carry_ord.get()))


def test_p15_monomer_template_pair_stack_config_and_6way_keys(monkeypatch):
    """P1 #7: try_run_native_template_stack accepts bare monomer TPS config and uses 6-way split."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import trunk_ops, prng_compat

    monkeypatch.setattr(trunk_ops, "native_aux_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(prng_pack, "gpu_threefry_enabled", lambda: False)

    captured_calls: list[dict] = []
    monkeypatch.setattr(
        trunk_ops,
        "trunk_tmpl64_stack",
        lambda acts, *a, **kw: (captured_calls.append(kw), acts)[1],
    )

    tps = SimpleNamespace(
        num_block=2,
        triangle_multiplication_outgoing=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR, shared_dropout=True, orientation="per_row"),
        triangle_multiplication_incoming=SimpleNamespace(dropout_rate=prng_pack.RATE_PAIR, shared_dropout=True, orientation="per_row"),
        triangle_attention_starting_node=SimpleNamespace(num_head=4, dropout_rate=prng_pack.RATE_PAIR, shared_dropout=True, orientation="per_row"),
        triangle_attention_ending_node=SimpleNamespace(num_head=4, value_dim=64, dropout_rate=prng_pack.RATE_PAIR, shared_dropout=True, orientation="per_column"),
        pair_transition=SimpleNamespace(num_intermediate_factor=2, dropout_rate=0.0),
    )
    outer_cfg = SimpleNamespace(num_channels=64, template_pair_stack=tps)
    L = 16
    acts1 = jnp.zeros((1, L, L, 64), jnp.bfloat16)
    sm = jnp.ones((L,), jnp.float32)
    pm = jnp.ones((L, L), jnp.float32)
    slab = jnp.zeros((16,), jnp.uint8)
    gcfg = {"use_cueq": False, "bfloat16": True}
    t_key = jax.random.PRNGKey(7)

    # 1. Bare monomer TemplatePairStack config (model_1_ptm), single unbatched SafeKey, is_training=False.
    out_mono = trunk_ops.try_run_native_template_stack(
        acts1, sm, pm, template_config=tps, global_config=gcfg,
        safe_key=prng_compat.SafeKey(t_key), use_dropout=True, skip_all_dropout=False,
        prepacked_slab=slab, ta_first=True, has_tail=False, is_training=False,
    )
    assert out_mono is not None and len(captured_calls) == 1
    expected_mono = prng_pack.draw_tmpl_masks(
        t_key, L=L, num_templates=1, num_tmpl_blocks=2, c_t=64,
        pair_kr=prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, True),
        multimer_mode=False, monomer_tmpl_keys=t_key[None, ...], cmdbuf=False,
    )
    np.testing.assert_array_equal(np.asarray(captured_calls[0]["keep_tmpl_u8"]), np.asarray(expected_mono))
    assert captured_calls[0]["ta_first"] is True and captured_calls[0]["has_tail"] is False

    # 2. Outer TemplateEmbedding config with batched monomer keys (NT=2).
    acts2 = jnp.zeros((2, L, L, 64), jnp.bfloat16)
    t_keys2 = jax.random.split(t_key, 2)
    out_mono2 = trunk_ops.try_run_native_template_stack(
        acts2, sm, pm, template_config=outer_cfg, global_config=gcfg,
        safe_key=prng_compat.SafeKey(t_keys2), use_dropout=True, skip_all_dropout=False,
        prepacked_slab=slab, ta_first=True, has_tail=False,
    )
    assert out_mono2 is not None and len(captured_calls) == 2
    expected_mono2 = prng_pack.draw_tmpl_masks(
        t_keys2, L=L, num_templates=2, num_tmpl_blocks=2, c_t=64,
        pair_kr=prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, True),
        multimer_mode=False, monomer_tmpl_keys=t_keys2, cmdbuf=False,
    )
    np.testing.assert_array_equal(np.asarray(captured_calls[1]["keep_tmpl_u8"]), np.asarray(expected_mono2))


def test_p15_structure_module_stop_rot_gradient_forwarding(monkeypatch):
    """P1 #9: try_run_native_structure_module forwards stop_rot_gradient explicitly or from config."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import trunk_ops

    monkeypatch.setattr(trunk_ops, "native_sm_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "gpu")
    flags: list[bool] = []
    monkeypatch.setattr(
        trunk_ops,
        "trunk_structure_module",
        lambda *a, **kw: (flags.append(bool(kw["stop_rot_gradient"])), ())[1],
    )
    sm_cfg = SimpleNamespace(
        num_layer=8, num_channel=384, num_head=12, num_scalar_qk=16, num_scalar_v=16,
        num_point_qk=4, num_point_v=8, num_layer_in_transition=3, position_scale=20.0,
        sidechain=SimpleNamespace(num_channel=128, num_residual_block=2),
        dropout=prng_pack.RATE_SM, stop_rot_gradient=True,
    )
    L = 8
    kw_common = dict(
        single_in=jnp.zeros((L, 384), jnp.float32),
        pair_in=jnp.zeros((L, L, 128), jnp.float32),
        aatype=jnp.zeros((L,), jnp.int32),
        seq_mask=jnp.ones((L,), jnp.float32),
        sm_config=sm_cfg,
        global_config={"use_cueq": False},
        safe_key=None,
        use_dropout=False,
        skip_all_dropout=True,
        rec0_bb_only=False,
        prepacked_slab=jnp.zeros((16,), jnp.uint8),
    )
    trunk_ops.try_run_native_structure_module(**kw_common, stop_rot_gradient=None)
    trunk_ops.try_run_native_structure_module(**kw_common, stop_rot_gradient=False)
    trunk_ops.try_run_native_structure_module(**kw_common, stop_rot_gradient=True)
    assert flags == [True, False, True]
