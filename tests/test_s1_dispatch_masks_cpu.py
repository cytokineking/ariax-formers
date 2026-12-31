"""Sprint-1C CPU verification: Mask-provenance C-ABI v2.1, v1 route policy, telemetry, and portable digests."""
from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

import pytest
import torch

from ariax_formers.core.paths import csrc_root
from ariax_formers.jax import build as jax_build
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import (
    FallbackReason,
    ModelKind,
    OpFlag,
    RouteKind,
    get_last_pf_route_stats,
    get_loaded_binary_provenance,
    pack_ref_slab,
)


def _find_cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "Need a C++20 compiler for host unit tests"
    return cxx


def _make_pairformer_weights(c_z: int = 16, c_z_mid: int = 8, c_s: int = 8, h_tri: int = 2, h_s: int = 2):
    torch.manual_seed(7)
    w: dict[str, torch.Tensor] = {}
    p = "b0"
    for tm in ("tm_out", "tm_in"):
        w[f"{p}.{tm}.ln_in.w"] = torch.ones(c_z)
        w[f"{p}.{tm}.ln_in.b"] = torch.zeros(c_z)
        w[f"{p}.{tm}.ln_out.w"] = torch.ones(c_z_mid)
        w[f"{p}.{tm}.ln_out.b"] = torch.zeros(c_z_mid)
        for k in ("pa", "ga", "pb", "gb"):
            w[f"{p}.{tm}.{k}.w"] = torch.randn(c_z_mid, c_z) * 0.1
        w[f"{p}.{tm}.o.w"] = torch.randn(c_z, c_z_mid) * 0.1
        w[f"{p}.{tm}.go.w"] = torch.randn(c_z, c_z) * 0.1
    for ta in ("ta_start", "ta_end"):
        w[f"{p}.{ta}.ln.w"] = torch.ones(c_z)
        w[f"{p}.{ta}.ln.b"] = torch.zeros(c_z)
        for k in ("q", "k", "v", "g"):
            w[f"{p}.{ta}.{k}.w"] = torch.randn(c_z, c_z) * 0.1
        w[f"{p}.{ta}.b.w"] = torch.randn(h_tri, c_z) * 0.1
        w[f"{p}.{ta}.o.w"] = torch.randn(c_z, c_z) * 0.1
    w[f"{p}.tz.ln.w"] = torch.ones(c_z)
    w[f"{p}.tz.ln.b"] = torch.zeros(c_z)
    w[f"{p}.tz.a.w"] = torch.randn(c_z * 4, c_z) * 0.1
    w[f"{p}.tz.b.w"] = torch.randn(c_z * 4, c_z) * 0.1
    w[f"{p}.tz.o.w"] = torch.randn(c_z, c_z * 4) * 0.1
    w[f"{p}.apb.ln_s.w"] = torch.ones(c_s)
    w[f"{p}.apb.ln_s.b"] = torch.zeros(c_s)
    w[f"{p}.apb.ln_z.w"] = torch.ones(c_z)
    w[f"{p}.apb.ln_z.b"] = torch.zeros(c_z)
    w[f"{p}.apb.z.w"] = torch.randn(h_s, c_z) * 0.1
    for k in ("q", "k", "v", "g", "o"):
        w[f"{p}.apb.{k}.w"] = torch.randn(c_s, c_s) * 0.1
    w[f"{p}.ts.ln.w"] = torch.ones(c_s)
    w[f"{p}.ts.ln.b"] = torch.zeros(c_s)
    w[f"{p}.ts.a.w"] = torch.randn(c_s * 4, c_s) * 0.1
    w[f"{p}.ts.b.w"] = torch.randn(c_s * 4, c_s) * 0.1
    w[f"{p}.ts.o.w"] = torch.randn(c_s, c_s * 4) * 0.1
    return w


def test_c_abi_mask_flags_route_enums_and_valid_mask():
    api_h = (csrc_root() / "core" / "abi" / "afm_pairformer_v2_api.h").read_text(encoding="utf-8")

    assert int(OpFlag.MASK_ALL_VALID) == (1 << 17)
    assert int(OpFlag.MASK_SEPARABLE_PADDED) == (1 << 18)
    assert int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL) == (1 << 19)
    assert "#define AFM_PF_OP_VALID_MASK ((1ULL << 39) - 1ULL)" in api_h

    defines = re.findall(r"#define\s+AFM_PF_OP_([A-Z0-9_]+)\s+\(1ULL\s*<<\s*(\d+)\)", api_h)
    assert len(defines) == 39
    for name, shift in defines:
        assert int(getattr(OpFlag, name)) == (1 << int(shift))

    fb_defines = re.findall(r"#define\s+AFM_PF_FALLBACK_([A-Z0-9_]+)\s+\(1u\s*<<\s*(\d+)\)", api_h)
    assert len(fb_defines) == 7
    for name, shift in fb_defines:
        assert int(getattr(FallbackReason, name)) == (1 << int(shift))

    rk_entries = re.findall(r"AFM_PF_ROUTE_([A-Z0-9_]+)\s*=\s*(\d+)", api_h)
    assert len(rk_entries) == 8
    for name, val in rk_entries:
        assert int(getattr(RouteKind, name)) == int(val)

    # Confirm per-block cudaMemsetAsync was moved outside run_pair_stack_block.
    engine_cpp = (csrc_root() / "core" / "engine" / "pairformer_engine.cpp").read_text(encoding="utf-8")
    m = re.search(
        r"inline int32_t run_pair_stack_block\(.*?\n\}\n#endif  // AFM_PF_HAS_CUDA",
        engine_cpp,
        flags=re.S,
    )
    assert m is not None
    # Hoisted ones_u8 memset must remain outside run_pair_stack_block (conditional Seam-1 tail pad memset lives at L1155).
    assert "cudaMemsetAsync(ws, 1" not in m.group(0)
    assert "cudaMemsetAsync(ones_ptr, 1" not in m.group(0)
    assert "tc2_trunk_get_arch_ops" not in m.group(0)


def test_cpp_route_policy_validation_and_telemetry(tmp_path: Path):
    cxx = _find_cxx()
    core_root = csrc_root() / "core"
    api_cpp = core_root / "core" / "afm_pairformer_api.cpp"
    engine_cpp = core_root / "engine" / "pairformer_engine.cpp"

    driver = tmp_path / "test_route_driver.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include "abi/afm_pairformer_v2_api.h"
#include "engine/pairformer_engine.hpp"

using namespace ariax_formers::pf;

static AfmPfConfig make_cfg(uint32_t arch_id = 120u, uint32_t L = 128u, uint32_t cz = 128u) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(AfmPfConfig);
  c.arch_id = arch_id;
  c.model_kind = AFM_PF_MODEL_BOLTZ2;
  c.num_blocks = 64u;
  c.L = L;
  c.B_samples = 1u;
  c.C_z = cz;
  c.C_z_mid = cz;
  c.C_s = 384u;
  c.H_tri = (cz == 256u) ? 8u : 4u;
  c.D_tri = 32u;
  c.H_s = 16u;
  c.D_s = 24u;
  c.trans_factor = 4u;
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  return c;
}

int main() {
  static_assert(sizeof(AfmPfConfig) == 144, "AfmPfConfig ABI size changed!");
  static_assert(sizeof(AfmPfRouteStats) == 56, "AfmPfRouteStats ABI size changed!");
  static_assert(offsetof(AfmPfRouteStats, op_flags) == 40, "op_flags offset mismatch!");

  // 1) Telemetry entrypoint null check + initial NONE snapshot.
  assert(afm_pf_get_last_route_stats(nullptr) == AFM_PF_ERR_INVALID_ARG);
  AfmPfRouteStats st{};
  assert(afm_pf_get_last_route_stats(&st) == AFM_PF_OK);
  assert(st.struct_bytes == sizeof(AfmPfRouteStats));
  assert(st.route_kind == AFM_PF_ROUTE_NONE);

  // 2) Flag validation & mutual exclusion.
  AfmPfSizes sz{};
  AfmPfConfig c = make_cfg();
  c.op_flags |= AFM_PF_OP_MASK_ALL_VALID;
  assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);

  c = make_cfg();
  c.op_flags |= AFM_PF_OP_MASK_SEPARABLE_PADDED | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
  assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);

  c = make_cfg();
  c.op_flags |= AFM_PF_OP_MASK_ALL_VALID | AFM_PF_OP_MASK_SEPARABLE_PADDED;
  assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);

  c = make_cfg();
  c.op_flags |= AFM_PF_OP_SINGLE_SEQ_FP32;
  assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);

  c = make_cfg();
  c.op_flags |= (1ULL << 39);
  assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);

  // 3) Dispatch policy checks across masks, archs, norms, quirks, and geometry.
  const uint8_t dummy_seq[4] = {1, 1, 0, 0};
  const uint8_t dummy_pair[16] = {1};
  PfBlockLayout blk{};

  // 3a) MASK_ALL_VALID unlocks v1_sm120a even if caller passes non-null masks or preserve flag.
  c = make_cfg(120u, 256u, 128u);
  c.op_flags |= AFM_PF_OP_MASK_ALL_VALID | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  PairMaskResolution pm = pf_resolve_pair_masks(c.op_flags, dummy_seq, dummy_pair);
  assert(pm.eff_seq_mask == nullptr && pm.eff_pair_mask == nullptr);
  PfPairRouteDecision d = pf_decide_pair_route(c, blk, pm);
  assert(d.use_v1 && d.route_kind == AFM_PF_ROUTE_V1_SM120A && d.fallback_reason == AFM_PF_FALLBACK_NONE);

  // 3b) MASK_ALL_VALID on SM90A and SM80.
  c = make_cfg(90u, 256u, 128u);
  c.op_flags |= AFM_PF_OP_MASK_ALL_VALID;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, dummy_pair));
  assert(d.use_v1 && d.route_kind == AFM_PF_ROUTE_V1_SM90A && d.fallback_reason == AFM_PF_FALLBACK_NONE);

  c = make_cfg(80u, 256u, 128u);
  c.op_flags |= AFM_PF_OP_MASK_ALL_VALID;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, dummy_pair));
  assert(d.use_v1 && d.route_kind == AFM_PF_ROUTE_V1_SM80 && d.fallback_reason == AFM_PF_FALLBACK_NONE);

  // 3c) MASK_SEPARABLE_PADDED without PRESERVE_INVALID_RESIDUAL routes to v1 with seq_mask only.
  c = make_cfg(120u, 256u, 128u);
  c.op_flags |= AFM_PF_OP_MASK_SEPARABLE_PADDED;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  pm = pf_resolve_pair_masks(c.op_flags, dummy_seq, dummy_pair);
  assert(pm.eff_seq_mask == dummy_seq && pm.eff_pair_mask == nullptr);
  d = pf_decide_pair_route(c, blk, pm);
  assert(d.use_v1 && d.route_kind == AFM_PF_ROUTE_V1_SM120A && d.fallback_reason == AFM_PF_FALLBACK_NONE);

  // 3d) MASK_SEPARABLE_PADDED + PRESERVE_INVALID_RESIDUAL routes safely to generic path.
  c = make_cfg(120u, 256u, 128u);
  c.op_flags |= AFM_PF_OP_MASK_SEPARABLE_PADDED | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  pm = pf_resolve_pair_masks(c.op_flags, dummy_seq, dummy_pair);
  d = pf_decide_pair_route(c, blk, pm);
  assert(!d.use_v1 && d.route_kind == AFM_PF_ROUTE_GENERIC_C128);
  assert(d.fallback_reason == AFM_PF_FALLBACK_PRESERVE_INVALID_RESIDUAL);

  // 3e) Arbitrary 2D mask (neither flag) routes to generic with HAS_PAIR_MASK_2D.
  c = make_cfg(120u, 256u, 128u);
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  pm = pf_resolve_pair_masks(c.op_flags, dummy_seq, dummy_pair);
  d = pf_decide_pair_route(c, blk, pm);
  assert(!d.use_v1 && d.route_kind == AFM_PF_ROUTE_GENERIC_C128);
  assert(d.fallback_reason == AFM_PF_FALLBACK_HAS_PAIR_MASK_2D);

  // 3f) No flag + seq_mask + PRESERVE_INVALID_RESIDUAL routes safely to generic.
  c = make_cfg(120u, 256u, 128u);
  c.op_flags |= AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  pm = pf_resolve_pair_masks(c.op_flags, dummy_seq, nullptr);
  d = pf_decide_pair_route(c, blk, pm);
  assert(!d.use_v1 && d.fallback_reason == AFM_PF_FALLBACK_PRESERVE_INVALID_RESIDUAL);

  // 3g) C_z = 256 -> GENERIC_C256 with C_Z_NOT_128 | NO_V1_SLAB.
  c = make_cfg(120u, 128u, 256u);
  c.op_flags |= AFM_PF_OP_MASK_ALL_VALID;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, nullptr));
  assert(!d.use_v1 && d.route_kind == AFM_PF_ROUTE_GENERIC_C256);
  assert((d.fallback_reason & (AFM_PF_FALLBACK_C_Z_NOT_128 | AFM_PF_FALLBACK_NO_V1_SLAB)) ==
         (AFM_PF_FALLBACK_C_Z_NOT_128 | AFM_PF_FALLBACK_NO_V1_SLAB));

  // 3h) RMSNorm, end-bias quirk, geometry/arch, and skip-triattn reasons.
  c = make_cfg(120u, 128u, 128u);
  c.norm_pair = {AFM_PF_NORM_RMS, 1u, 0u, 0u, 1e-5f};
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, nullptr));
  assert(!d.use_v1 && (d.fallback_reason & AFM_PF_FALLBACK_UNSUPPORTED_NORM));

  c = make_cfg(120u, 128u, 128u);
  c.op_flags |= AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, nullptr));
  assert(d.use_v1 && d.route_kind == AFM_PF_ROUTE_V1_SM120A && d.fallback_reason == 0u);

  c = make_cfg(90u, 128u, 128u);
  c.op_flags |= AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, nullptr));
  assert(!d.use_v1 && (d.fallback_reason & AFM_PF_FALLBACK_END_BIAS_NO_T));

  c = make_cfg(90u, 64u, 128u);
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, nullptr));
  assert(!d.use_v1 && (d.fallback_reason & AFM_PF_FALLBACK_GEOM_OR_ARCH));

  c = make_cfg(120u, 32u, 128u);
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, nullptr));
  assert(!d.use_v1 && (d.fallback_reason & AFM_PF_FALLBACK_GEOM_OR_ARCH));

  c = make_cfg(120u, 128u, 128u);
  c.H_tri = 0u;
  c.D_tri = 0u;
  c.op_flags |= AFM_PF_OP_SKIP_TRIATTN;
  assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
  d = pf_decide_pair_route(c, blk, pf_resolve_pair_masks(c.op_flags, nullptr, nullptr));
  assert(!d.use_v1 && (d.fallback_reason & AFM_PF_FALLBACK_NO_V1_SLAB));

  // 4) MSA scratch sizing reserves v1_ones_ws cleanly outside max_sub_ws (large N_msa).
  AfmPfConfig msa{};
  msa.struct_bytes = sizeof(AfmPfConfig);
  msa.arch_id = 120u;
  msa.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
  msa.num_blocks = 4u;
  msa.L = 256u;
  msa.B_samples = 1u;
  msa.N_msa = 2048u;
  msa.C_z = 128u;
  msa.C_z_mid = 128u;
  msa.C_m = 64u;
  msa.H_tri = 4u;
  msa.D_tri = 32u;
  msa.H_m = 8u;
  msa.D_m = 8u;
  msa.trans_factor = 4u;
  msa.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_MASK_ALL_VALID;
  msa.ln_eps_f32 = 1e-5f;
  msa.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  msa.norm_single = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  msa.norm_msa = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  AfmPfSizes msa_sz{};
  assert(pf_compute_layout(msa, &blk, &msa_sz) == AFM_PF_OK);
  assert(msa_sz.fwd_scratch_bytes % AFM_PF_ALIGN == 0ULL);

  std::cout << "OK\n";
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "test_route_driver"
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DTC2_HAS_CUDA=0",
            f"-I{core_root}",
            str(driver),
            str(api_cpp),
            str(engine_cpp),
            "-o",
            str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_core_source_digest_cross_venv_portable_and_sm120a_cuh_sensitive(tmp_path: Path):
    core_dir = tmp_path / "core"
    sm120_dir = core_dir / "kernels" / "sm120a"
    sm120_dir.mkdir(parents=True)
    cuh = sm120_dir / "triattn_c256_sm120a.cuh"
    cuh.write_text("// initial v1\n", encoding="utf-8")

    d_venv_a = jax_build.core_source_digest(
        root=core_dir,
        arch_tag="sm120a",
        host_cxx_tag="g++|gcc 13.2",
        cuda_tag="nvcc 12.8",
        compile_flags=[
            "-std=c++20", "-O3",
            "-I/opt/venvA/lib/python3.11/site-packages/nvidia/cuda_runtime/include",
            "-I", "/opt/venvA/include",
            "-isystem", "/opt/venvA/sysinc",
            "-DTC2_SM120=1",
            "--",
            "-O3", "-ccbin", "/opt/venvA/bin/g++",
            "-I/opt/venvA/cuda/include",
            "-DTC2_ARCH_ID=120",
        ],
        link_flags=[
            "/opt/venvA/bin/nvcc", "-shared", "-ccbin", "/opt/venvA/bin/g++",
            "-L", "/opt/venvA/lib/python3.11/site-packages/nvidia/cu13/lib",
            "-L/opt/venvA/extra/lib",
            "-Wl,-rpath,/opt/venvA/lib/python3.11/site-packages/nvidia/cu13/lib",
            "-Wl,-rpath,$ORIGIN",
            "-Xlinker", "-rpath,/opt/venvA/cuda/lib64",
            "-Xlinker", "-rpath", "-Xlinker", "/opt/venvA/cuda/lib",
            "-Xlinker", "--version-script=/checkoutA/csrc/core/abi/afm_core.ver",
            "-l:libcudart.so.13",
            "-l:libcublas.so.13",
        ],
    )
    d_venv_b = jax_build.core_source_digest(
        root=core_dir,
        arch_tag="sm120a",
        host_cxx_tag="g++|gcc 13.2",
        cuda_tag="nvcc 12.8",
        compile_flags=[
            "-std=c++20", "-O3",
            "-I/home/user/venvB/lib/python3.12/site-packages/nvidia/cuda_runtime/include",
            "-I", "/home/user/venvB/include",
            "-isystem", "/home/user/venvB/sysinc",
            "-DTC2_SM120=1",
            "--",
            "-O3", "-ccbin", "/usr/bin/g++",
            "-I/home/user/venvB/cuda/include",
            "-DTC2_ARCH_ID=120",
        ],
        link_flags=[
            "/home/user/venvB/bin/nvcc", "-shared", "-ccbin", "/usr/bin/g++",
            "-L", "/home/user/venvB/lib/python3.12/site-packages/nvidia/cu13/lib",
            "-L/home/user/venvB/extra/lib",
            "-Wl,-rpath,/home/user/venvB/lib/python3.12/site-packages/nvidia/cu13/lib",
            "-Wl,-rpath,$ORIGIN",
            "-Xlinker", "-rpath,/home/user/venvB/cuda/lib64",
            "-Xlinker", "-rpath", "-Xlinker", "/home/user/venvB/cuda/lib",
            "-Xlinker", "--version-script=/checkoutB/csrc/core/abi/afm_core.ver",
            "-l:libcudart.so.13",
            "-l:libcublas.so.13",
        ],
    )
    assert d_venv_a == d_venv_b, "Two venvs with identical flags/sources must share one core digest!"

    # Semantic differences MUST invalidate the digest.
    d_opt = jax_build.core_source_digest(
        root=core_dir,
        arch_tag="sm120a",
        host_cxx_tag="g++|gcc 13.2",
        cuda_tag="nvcc 12.8",
        compile_flags=["-std=c++20", "-O2", "-DTC2_SM120=1"],
    )
    d_ref = jax_build.core_source_digest(
        root=core_dir,
        arch_tag="sm120a",
        host_cxx_tag="g++|gcc 13.2",
        cuda_tag="nvcc 12.8",
        compile_flags=["-std=c++20", "-O3", "-DTC2_SM120=1"],
    )
    assert d_opt != d_ref

    d_no_origin = jax_build.core_source_digest(
        root=core_dir,
        arch_tag="sm120a",
        host_cxx_tag="g++|gcc 13.2",
        cuda_tag="nvcc 12.8",
        link_flags=["-l:libcudart.so.13"],
    )
    d_with_origin = jax_build.core_source_digest(
        root=core_dir,
        arch_tag="sm120a",
        host_cxx_tag="g++|gcc 13.2",
        cuda_tag="nvcc 12.8",
        link_flags=["-Wl,-rpath,$ORIGIN", "-l:libcudart.so.13"],
    )
    assert d_no_origin != d_with_origin

    # Editing csrc/core/kernels/sm120a/triattn_c256_sm120a.cuh MUST invalidate core_source_digest.
    cuh.write_text("// updated v2\n", encoding="utf-8")
    d_after_cuh = jax_build.core_source_digest(
        root=core_dir,
        arch_tag="sm120a",
        host_cxx_tag="g++|gcc 13.2",
        cuda_tag="nvcc 12.8",
        compile_flags=["-std=c++20", "-O3", "-DTC2_SM120=1"],
    )
    assert d_after_cuh != d_ref


def test_find_core_library_and_load_torch_ext_refuse_stale_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.delenv("AFM_CORE_SO", raising=False)
    monkeypatch.delenv("AFM_TORCH_EXT_SO", raising=False)
    monkeypatch.setattr(jax_build, "compute_expected_core_digest", lambda cc=None: ("sm120a", "aaaa1111bbbb2222"))

    exact = tmp_path / "libariax_formers_core_sm120a_aaaa1111bbbb2222.so"
    stale = tmp_path / "libariax_formers_core_sm120a_ffff9999eeee8888.so"
    exact.write_bytes(b"exact")
    stale.write_bytes(b"stale")
    # Make stale strictly newer by mtime.
    os.utime(exact, (1000, 1000))
    os.utime(stale, (9999, 9999))

    assert torch_build.find_core_library("sm120a", search_dirs=(tmp_path,)) == exact

    # Remove exact match -> must NOT fall back to stale newest-by-mtime!
    exact.unlink()
    with caplog.at_level(logging.WARNING):
        got = torch_build.find_core_library("sm120a", search_dirs=(tmp_path,))
    assert got is None
    assert "ignoring stale cached candidate" in caplog.text

    # Explicit env override wins with logged warning.
    monkeypatch.setenv("AFM_CORE_SO", str(stale))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert torch_build.find_core_library("sm120a", search_dirs=(tmp_path,)) == stale
    assert "AFM_CORE_SO" in caplog.text
    monkeypatch.delenv("AFM_CORE_SO", raising=False)

    # load_torch_ext refuses stale ext library when expected digest file is absent.
    ext_dir = tmp_path / "ext_cache"
    ext_dir.mkdir()
    short_ver, _ = torch_build.get_torch_abi_tag()
    stale_ext = ext_dir / f"libariax_formers_torch_ext_cpu-x86_64_{short_ver}_deadbeefdeadbeef.so"
    stale_ext.write_bytes(b"stale_ext")
    monkeypatch.setattr(torch_build, "torch_cache_dir", lambda _sub="torch_ext": ext_dir)
    torch_build._LOADED_EXT_MODULES.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert torch_build.load_torch_ext(arch_tag="cpu-x86_64", allow_cpu_stub=True, allow_build=False) is None
    assert "ignoring stale cached candidate" in caplog.text

    prov = get_loaded_binary_provenance()
    assert set(prov.keys()) == {"core_so_path", "core_digest", "ext_so_path", "ext_digest"}


def test_torch_ops_mask_skip_telemetry_and_adversarial_reference(monkeypatch: pytest.MonkeyPatch):
    c_z, c_z_mid, c_s, h_tri, d_tri, h_s, d_s = 16, 8, 8, 2, 8, 2, 4
    L = 5
    w = _make_pairformer_weights(c_z=c_z, c_z_mid=c_z_mid, c_s=c_s, h_tri=h_tri, h_s=h_s)
    base_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    slab = pack_ref_slab(w, model_kind=int(ModelKind.BOLTZ2), op_flags=base_flags, n_blocks=1)
    ws = torch.zeros((256,), dtype=torch.uint8)

    torch.manual_seed(99)
    s = torch.randn(1, L, c_s)
    z = torch.randn(1, L, L, c_z) + 1.5  # Strongly nonzero residuals everywhere.

    # 1) Mutual exclusion raises ValueError on CPU reference AND mocked CUDA path.
    bad_flags = base_flags | int(OpFlag.MASK_ALL_VALID | OpFlag.MASK_SEPARABLE_PADDED)
    sm_ones = torch.ones(1, L)
    pm_ones = torch.ones(1, L, L)
    with pytest.raises(ValueError, match="mutually exclusive"):
        torch.ops.ariax_formers.pairformer_fwd(
            s, z, sm_ones, pm_ones, slab, ws, int(ModelKind.BOLTZ2), bad_flags,
            1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
        )

    # 2) Mocked CUDA ext verifies zero-byte U8 masks passed when MASK_ALL_VALID / MASK_SEPARABLE_PADDED set.
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []
    mock_stats = {
        "struct_bytes": 56,
        "route_kind": int(RouteKind.GENERIC_C128),
        "route_name": "GENERIC_C128",
        "v1_pair_blocks": 0,
        "generic_pair_blocks": 1,
        "fallback_reason": int(FallbackReason.PRESERVE_INVALID_RESIDUAL),
        "model_kind": int(ModelKind.BOLTZ2),
        "L": L,
        "C_z": c_z,
        "num_blocks": 1,
        "is_capturing": False,
        "op_flags": int(OpFlag.MASK_SEPARABLE_PADDED | OpFlag.MASK_PRESERVE_INVALID_RESIDUAL),
    }

    fake_ext = types.SimpleNamespace(
        afm_torch_has_cuda=lambda: 1,
        afm_torch_pairformer_fwd=lambda *args: (
            captured.append((args[2], args[3])),
            (args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)),
        )[1],
        afm_torch_get_last_route_stats=lambda: dict(mock_stats),
    )
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: fake_ext)

    sm_pad = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    pm_bad = torch.zeros(1, L, L)
    torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm_pad, pm_bad, slab, ws, int(ModelKind.BOLTZ2),
        base_flags | int(OpFlag.MASK_ALL_VALID),
        1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
    )
    sm_arg, pm_arg = captured[-1]
    assert sm_arg.dtype == torch.uint8 and sm_arg.numel() == 0
    assert pm_arg.dtype == torch.uint8 and pm_arg.numel() == 0

    torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm_pad, pm_bad, slab, ws, int(ModelKind.BOLTZ2),
        base_flags | int(OpFlag.MASK_SEPARABLE_PADDED),
        1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
    )
    sm_arg, pm_arg = captured[-1]
    assert sm_arg is sm_pad
    assert pm_arg.dtype == torch.uint8 and pm_arg.numel() == 0

    # Telemetry decoder exposes fallback_reasons list cleanly.
    stats = get_last_pf_route_stats()
    assert stats["route_name"] == "GENERIC_C128"
    assert stats["fallback_reasons"] == ["PRESERVE_INVALID_RESIDUAL"]

    # 3) Adversarial pure-PyTorch reference checks.
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: None)
    sm_zero = torch.zeros(1, L)
    pm_zero = torch.zeros(1, L, L)

    ref_s_all, ref_z_all, _ = torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm_ones, pm_ones, slab, ws, int(ModelKind.BOLTZ2), base_flags,
        1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
    )
    got_s_all, got_z_all, _ = torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm_zero, pm_zero, slab, ws, int(ModelKind.BOLTZ2),
        base_flags | int(OpFlag.MASK_ALL_VALID),
        1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
    )
    torch.testing.assert_close(got_s_all, ref_s_all, atol=0.0, rtol=0.0)
    torch.testing.assert_close(got_z_all, ref_z_all, atol=0.0, rtol=0.0)

    # Separable padded ignores corrupted 2D mask and preserves nonzero residuals on invalid pairs.
    pm_outer = sm_pad.unsqueeze(-1) * sm_pad.unsqueeze(-2)
    ref_s_sep, ref_z_sep, _ = torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm_pad, pm_outer, slab, ws, int(ModelKind.BOLTZ2), base_flags,
        1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
    )
    got_s_sep, got_z_sep, _ = torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm_pad, pm_bad, slab, ws, int(ModelKind.BOLTZ2),
        base_flags | int(OpFlag.MASK_SEPARABLE_PADDED | OpFlag.MASK_PRESERVE_INVALID_RESIDUAL),
        1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
    )
    torch.testing.assert_close(got_s_sep, ref_s_sep, atol=0.0, rtol=0.0)
    torch.testing.assert_close(got_z_sep, ref_z_sep, atol=0.0, rtol=0.0)
    # Invalid padded region must remain nonzero (residual preserved, NOT zeroed).
    invalid_z = got_z_sep[:, 3:, 3:, :]
    assert invalid_z.abs().mean().item() > 0.5

    # Arbitrary 2D hole with neither flag set produces distinct output from separable outer product.
    pm_hole = pm_outer.clone()
    pm_hole[0, 0, 1] = 0.0
    pm_hole[0, 1, 0] = 0.0
    _, got_z_hole, _ = torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm_pad, pm_hole, slab, ws, int(ModelKind.BOLTZ2), base_flags,
        1, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * 4, c_s * 4, 1e-5, -1e6, True, False,
    )
    assert not torch.allclose(got_z_hole, ref_z_sep, atol=1e-4)
