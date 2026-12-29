# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave 12 Polish Track P1 CPU verification suite (core CUDA / C++ bridge / ops.py)."""
from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import torch

from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, OpFlag


REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_ROOT = REPO_ROOT / "csrc"
ABI_DIR = CSRC_ROOT / "core" / "abi"
CORE_DIR = CSRC_ROOT / "core" / "core"
ENGINE_DIR = CSRC_ROOT / "core" / "engine"
COMMON_DIR = CSRC_ROOT / "core" / "kernels" / "common"
TORCH_EXT_DIR = CSRC_ROOT / "torch_ext"

AFM_PF_OK = 0
AFM_PF_ERR_INVALID_ARG = 1
AFM_PF_ERR_UNSUPPORTED = 7
AFM_PF_EXT_V2 = 2
AFM_PF_ATOM_WINDOW = 0
AFM_PF_MODEL_DIFFUSION = 3
AFM_PF_NORM_LN = 0

AFM_PF_OP_TRANS_SWIGLU = 1 << 2
AFM_PF_OP_SINGLE_APB = 1 << 3
AFM_PF_OP_SINGLE_ADALN = 1 << 4
AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS = 1 << 5
AFM_PF_OP_SINGLE_Q_BIAS = 1 << 8
AFM_PF_OP_SINGLE_GO_BIAS = 1 << 9
AFM_PF_OP_COMP_HBM_STORAGE = 1 << 19
AFM_PF_OP_DIFF_QK_NORM = 1 << 32
AFM_PF_OP_ATOM_KV_CHAINED = 1 << 34
AFM_PF_OP_ATOM_KV_PARALLEL = 1 << 35

AFM_MPNN_OK = 0
AFM_MPNN_ERR_INVALID_ARG = 1
AFM_MPNN_API_VERSION = 1
AFM_MPNN_FLAG_SHARED_GRAPH = 1 << 0
AFM_MPNN_FLAG_FAST_BF16 = 1 << 7


def _cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("c++")
    if not cxx:
        pytest.skip("C++ compiler unavailable")
    return cxx


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _write_cuda_stub_header(inc_dir: Path) -> None:
    inc_dir.mkdir(parents=True, exist_ok=True)
    (inc_dir / "cuda_bf16.h").write_text(
        """#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t x; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
""",
        encoding="utf-8",
    )
    (inc_dir / "cuda_fp16.h").write_text(
        """#pragma once
#include <cstdint>
struct __half { uint16_t x; };
""",
        encoding="utf-8",
    )
    (inc_dir / "cuda_fp8.h").write_text(
        """#pragma once
#include <cstdint>
typedef uint8_t __nv_fp8_e4m3;
typedef uint16_t __nv_fp8x2_e4m3;
""",
        encoding="utf-8",
    )
    (inc_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
enum cudaMemoryType {
  cudaMemoryTypeUnregistered = 0,
  cudaMemoryTypeHost = 1,
  cudaMemoryTypeDevice = 2,
  cudaMemoryTypeManaged = 3
};
struct cudaPointerAttributes {
  cudaMemoryType type;
  int device;
  void* devicePointer;
  void* hostPointer;
};
extern "C" cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr);
extern "C" cudaError_t cudaGetLastError(void);
""",
        encoding="utf-8",
    )


def test_w12_p1_nvcc_source_fixes():
    """Verifies LP64 std::max fix and __host__ __device__ annotation on pwa_ptr_aligned16."""
    pf_engine = (ENGINE_DIR / "pairformer_engine.cpp").read_text(encoding="utf-8")
    assert "std::max(uint64_t{6} * sn_b, std::max(sn_b, cshat_b) + ffw_ws)" in pf_engine
    assert "std::max(6ULL * sn_b," not in pf_engine

    pwa_tu = (COMMON_DIR / "extra_msa_populated_tu.cu").read_text(encoding="utf-8")
    assert "__host__ __device__ __forceinline__ bool pwa_ptr_aligned16(const void* p) noexcept" in pwa_tu


def test_w12_p1_mpnn_check_slab_header_capture_safe_cuda(tmp_path: Path):
    """Extracts real mpnn_check_slab_header and verifies zero device/managed host deref under __CUDACC__."""
    mpnn_src = (COMMON_DIR / "mpnn_sample_tu.cu").read_text(encoding="utf-8")
    m = re.search(r"(inline int32_t mpnn_check_slab_header\(.*?^\})", mpnn_src, re.S | re.M)
    assert m is not None, "Could not locate mpnn_check_slab_header in mpnn_sample_tu.cu"
    fn_code = m.group(1)

    stub_inc = tmp_path / "stub_inc"
    _write_cuda_stub_header(stub_inc)
    harness = tmp_path / "mpnn_hdr_chk.cpp"
    harness.write_text(
        f"""
#include <cstdint>
#include <cstring>
#include <cassert>
#include "afm_mpnn_api.h"
#include "cuda_runtime.h"

static cudaError_t g_attr_rc = cudaSuccess;
static cudaMemoryType g_mem_type = cudaMemoryTypeDevice;
static int g_clear_calls = 0;

extern "C" cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr) {{
  (void)ptr;
  attr->type = g_mem_type;
  attr->device = 0;
  attr->devicePointer = const_cast<void*>(ptr);
  attr->hostPointer = const_cast<void*>(ptr);
  return g_attr_rc;
}}
extern "C" cudaError_t cudaGetLastError(void) {{
  ++g_clear_calls;
  return g_attr_rc;
}}

extern "C" int32_t afm_mpnn_slab_offsets(const AfmMpnnConfig* cfg, AfmMpnnSlabOffsets* out) {{
  (void)cfg;
  std::memset(out, 0, sizeof(*out));
  out->slab_bytes = 4096ULL;
  return AFM_MPNN_OK;
}}

#define __CUDACC__ 1
{fn_code}
#undef __CUDACC__

int main() {{
  AfmMpnnConfig cfg{{}};
  cfg.version = AFM_MPNN_API_VERSION;
  cfg.C = AFM_MPNN_C;
  cfg.num_enc = AFM_MPNN_NUM_ENC;
  cfg.num_dec = AFM_MPNN_NUM_DEC;
  cfg.num_rbf = AFM_MPNN_NUM_RBF;
  cfg.vocab = AFM_MPNN_VOCAB;
  cfg.flags = AFM_MPNN_FLAG_SHARED_GRAPH;
  AfmMpnnSlabOffsets off{{}};

  // 1) Unmapped sentinel device pointer (256B-aligned): MUST NOT dereference!
  const void* bogus_dev = reinterpret_cast<const void*>(static_cast<uintptr_t>(0xDEAD0000ULL));
  g_attr_rc = cudaSuccess;
  g_mem_type = cudaMemoryTypeDevice;
  assert(mpnn_check_slab_header(&cfg, bogus_dev, &off) == AFM_MPNN_OK);

  // 2) Unmapped sentinel managed pointer: MUST NOT dereference!
  g_mem_type = cudaMemoryTypeManaged;
  assert(mpnn_check_slab_header(&cfg, bogus_dev, &off) == AFM_MPNN_OK);

  // 3) Misaligned device pointer rejected cleanly.
  const void* mis_dev = reinterpret_cast<const void*>(static_cast<uintptr_t>(0xDEAD0004ULL));
  g_mem_type = cudaMemoryTypeDevice;
  assert(mpnn_check_slab_header(&cfg, mis_dev, &off) == AFM_MPNN_ERR_INVALID_ARG);

  // 4) cudaPointerGetAttributes failure clears sticky error and NEVER dereferences.
  g_attr_rc = cudaErrorInvalidValue;
  g_clear_calls = 0;
  assert(mpnn_check_slab_header(&cfg, bogus_dev, &off) == AFM_MPNN_ERR_INVALID_ARG);
  assert(g_clear_calls == 1);

  // 5) Unregistered host buffer validates magic/version/flags.
  g_attr_rc = cudaSuccess;
  g_mem_type = cudaMemoryTypeUnregistered;
  alignas(256) AfmMpnnSlabHeader hdr{{}};
  assert(mpnn_check_slab_header(&cfg, &hdr, &off) == AFM_MPNN_ERR_INVALID_ARG);
  hdr.magic[0] = AFM_MPNN_SLAB_MAGIC0;
  hdr.magic[1] = AFM_MPNN_SLAB_MAGIC1;
  hdr.api_version = AFM_MPNN_API_VERSION;
  hdr.is_bf16 = 0u;
  hdr.C = AFM_MPNN_C;
  hdr.num_enc = AFM_MPNN_NUM_ENC;
  hdr.num_dec = AFM_MPNN_NUM_DEC;
  hdr.num_rbf = AFM_MPNN_NUM_RBF;
  hdr.vocab = AFM_MPNN_VOCAB;
  hdr.slab_bytes = 4096ULL;
  assert(mpnn_check_slab_header(&cfg, &hdr, &off) == AFM_MPNN_OK);
  hdr.is_bf16 = 1u;
  assert(mpnn_check_slab_header(&cfg, &hdr, &off) == AFM_MPNN_ERR_INVALID_ARG);
  cfg.flags |= AFM_MPNN_FLAG_FAST_BF16;
  assert(mpnn_check_slab_header(&cfg, &hdr, &off) == AFM_MPNN_OK);
  return 0;
}}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "mpnn_hdr_chk"
    subprocess.run(
        [_cxx(), "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{ABI_DIR}", f"-I{stub_inc}", str(harness), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_w12_p1_atom_v2_d36_and_kv_adaln_layout_parity(tmp_path: Path):
    """Verifies pf_atom_query_v2 == pf_compute_atom_layout byte-for-byte for D=36/CHAINED/PARALLEL/DIFF_QK_NORM."""
    harness = tmp_path / "atom_layout_chk.cpp"
    harness.write_text(
        """
#include <cassert>
#include <cstdint>
#include <cstring>
#include "afm_pairformer_v2_api.h"
#include "pairformer_engine.hpp"

using namespace ariax_formers::pf;

static void check_case(uint32_t H, uint32_t D, uint32_t S, uint32_t tf, uint64_t kv_flag, uint64_t extra_flags) {
  const uint32_t C = H * D;
  const uint32_t F = C * tf;
  const uint64_t base_flags =
      AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
      AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_DIFF_QK_NORM | kv_flag | extra_flags;

  AfmPfConfig cfg{};
  cfg.struct_bytes = sizeof(AfmPfConfig);
  cfg.arch_id = 120u;
  cfg.model_kind = AFM_PF_MODEL_DIFFUSION;
  cfg.num_blocks = 3u;
  cfg.L = 1u;
  cfg.B_samples = 2u;
  cfg.C_s = C;
  cfg.H_s = H;
  cfg.D_s = D;
  cfg.trans_factor = tf;
  cfg.op_flags = base_flags;
  cfg.ln_eps_f32 = 1e-5f;
  cfg.norm_pair = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
  cfg.norm_single = AfmPfNormDesc{AFM_PF_NORM_LN, 0u, 0u, 1u, 1e-5f};
  cfg.norm_msa = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
  if (S != C) afm_pf_set_c_s_cond(&cfg, S);

  const bool has_kv = (kv_flag != 0ULL);
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  assert(pf_compute_atom_layout(cfg, has_kv, false, false, &blk, &sz) == AFM_PF_OK);

  AfmPfAtomSpecV2 spec{};
  spec.struct_bytes = sizeof(AfmPfAtomSpecV2);
  spec.version = AFM_PF_EXT_V2;
  spec.kind = AFM_PF_ATOM_WINDOW;
  spec.arch_id = 120u;
  spec.B = 2u;
  spec.N = 512u;
  spec.T = 3u;
  spec.H = H;
  spec.D = D;
  spec.C = C;
  spec.S = S;
  spec.F = F;
  spec.op_flags = base_flags;

  AfmPfAtomLayoutV2 lay{};
  assert(afm_pf_atom_query_v2(&spec, &lay) == AFM_PF_OK);
  assert(lay.block_stride == sz.block_stride_bytes);
  assert(lay.slab_bytes == sz.slab_bytes);
  assert(lay.scratch_bytes > 0ULL && (lay.scratch_bytes & 255ULL) == 0ULL);

  // Verify legacy afm_pf_query_sizes still rejects ATOM_KV_* flags and D=36.
  AfmPfSizes legacy_sz{};
  assert(afm_pf_query_sizes(&cfg, &legacy_sz) == AFM_PF_ERR_INVALID_ARG);
}

int main() {
  check_case(4u, 36u, 144u, 2u, AFM_PF_OP_ATOM_KV_CHAINED, 0ULL);
  check_case(4u, 36u, 144u, 2u, AFM_PF_OP_ATOM_KV_PARALLEL, 0ULL);
  check_case(4u, 36u, 128u, 2u, AFM_PF_OP_ATOM_KV_CHAINED, AFM_PF_OP_SINGLE_Q_BIAS | AFM_PF_OP_SINGLE_GO_BIAS);
  check_case(4u, 36u, 144u, 2u, 0ULL, 0ULL);
  check_case(4u, 32u, 384u, 2u, AFM_PF_OP_ATOM_KV_CHAINED, AFM_PF_OP_SINGLE_Q_BIAS);
  check_case(4u, 32u, 128u, 4u, AFM_PF_OP_ATOM_KV_PARALLEL, AFM_PF_OP_SINGLE_GO_BIAS);
  // D=36 + COMP_HBM_STORAGE remains rejected.
  AfmPfAtomSpecV2 bad{};
  bad.struct_bytes = sizeof(AfmPfAtomSpecV2);
  bad.version = AFM_PF_EXT_V2;
  bad.kind = AFM_PF_ATOM_WINDOW;
  bad.arch_id = 120u;
  bad.B = 1u; bad.N = 64u; bad.T = 1u;
  bad.H = 4u; bad.D = 36u; bad.C = 144u; bad.S = 144u; bad.F = 288u;
  bad.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_COMP_HBM_STORAGE;
  AfmPfAtomLayoutV2 bad_lay{};
  assert(afm_pf_atom_query_v2(&bad, &bad_lay) == AFM_PF_ERR_UNSUPPORTED);
  // Mutual exclusion remains rejected.
  bad.op_flags = AFM_PF_OP_ATOM_KV_CHAINED | AFM_PF_OP_ATOM_KV_PARALLEL;
  assert(afm_pf_atom_query_v2(&bad, &bad_lay) == AFM_PF_ERR_INVALID_ARG);
  return 0;
}
""",
        encoding="utf-8",
    )
    srcs = [
        str(CORE_DIR / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        str(harness),
    ]
    exe = tmp_path / "atom_layout_chk"
    subprocess.run(
        [
            _cxx(), "-std=c++20", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=0",
            f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{ENGINE_DIR}",
            f"-I{COMMON_DIR}", *srcs, "-o", str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_w12_p1_bridge_routes_d36_and_atom_kv_to_v2():
    """Verifies afm_torch_bridge.cpp routes D=36 / ATOM_KV_* to afm_pf_atom_query_v2 and guards mutual exclusion."""
    bridge = (TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "inline bool is_atom_window_v2_cfg(" in bridge
    assert "inline AfmPfAtomSpecV2 make_atom_window_spec_v2(" in bridge
    assert "if (is_atom_window_v2_cfg(model_kind, static_cast<uint64_t>(op_flags), c_z, c_s, d_s))" in bridge
    assert "query_atom_v2_layout_checked(" in bridge
    assert "ATOM_KV_CHAINED and ATOM_KV_PARALLEL are mutually exclusive" in bridge

    ops_src = (REPO_ROOT / "python" / "ariax_formers" / "torch" / "ops.py").read_text(encoding="utf-8")
    assert "kv_in_query = bool(" in ops_src
    assert "if has_kv_adaln and not kv_in_query:" in ops_src


def test_w12_p1_swa_mod_silu_kernel_parity(tmp_path: Path):
    """Extracts real aw_rms_dit_modulate_v2_kernel & aw_dit_gated_res_rms_mod_v2_kernel and verifies mod_silu=1 parity."""
    swa_src = (COMMON_DIR / "atom_window_attn_tu.cu").read_text(encoding="utf-8")
    m1 = re.search(r"(__global__ void __launch_bounds__\(128\) aw_rms_dit_modulate_v2_kernel\(.*?^\})", swa_src, re.S | re.M)
    m2 = re.search(r"(__global__ void __launch_bounds__\(128\) aw_dit_gated_res_rms_mod_v2_kernel\(.*?^\})", swa_src, re.S | re.M)
    assert m1 is not None and m2 is not None
    assert "const uint8_t precomp_mod_silu = (p.mod_is_precomputed && p.mod_silu) ? 1u : 0u;" in swa_src
    assert swa_src.count("precomp_mod_silu);") == 3

    harness = tmp_path / "swa_silu_chk.cpp"
    harness.write_text(
        f"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct uint3 {{ unsigned x, y, z; }};
static thread_local uint3 blockIdx{{0, 0, 0}};
static thread_local uint3 threadIdx{{0, 0, 0}};
static thread_local float g_warp_buf[32];
static thread_local int g_active_lane = 0;

using bf = uint16_t;
#define __global__
#define __launch_bounds__(n)
#define __restrict__

static inline float aw_bf16_to_f32(bf b) {{
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}}
static inline bf aw_f32_to_bf16(float f) {{
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<bf>((u + bias) >> 16);
}}
static inline float aw_sigmoid_f32(float x) {{
  return 1.0f / (1.0f + std::exp(-x));
}}
static inline float rsqrtf(float x) {{
  return 1.0f / std::sqrt(x);
}}
static inline float aw_warp_sum(float v) {{
  // Host single-warp simulator calls this in two passes: collect then broadcast.
  return g_warp_buf[g_active_lane];
}}

{m1.group(1)}
{m2.group(1)}

extern "C" void run_mod_v2(
    const bf* x_in, const bf* mod_6way, bf* u_out,
    uint32_t B, uint32_t N, uint32_t C, uint8_t mod_silu) {{
  const uint64_t total = static_cast<uint64_t>(B) * N;
  for (uint64_t row = 0; row < total; ++row) {{
    float sum_sq = 0.0f;
    for (uint32_t c = 0; c < C; ++c) {{
      float v = aw_bf16_to_f32(x_in[row * C + c]);
      sum_sq += v * v;
    }}
    for (int l = 0; l < 32; ++l) g_warp_buf[l] = sum_sq;
    blockIdx.x = static_cast<unsigned>(row >> 2);
    for (uint32_t lane = 0; lane < 32; ++lane) {{
      g_active_lane = static_cast<int>(lane);
      threadIdx.x = static_cast<unsigned>((row & 3ULL) * 32ULL + lane);
      aw_rms_dit_modulate_v2_kernel(
          x_in, mod_6way, nullptr, u_out, total, N, C, 0u, 1u, 0u, 1e-5f, 0ULL, 0u, mod_silu);
    }}
  }}
}}

extern "C" void run_gated_v2(
    const bf* x_in, const bf* delta, const bf* mod_6way, bf* x_out, bf* u_next,
    uint32_t B, uint32_t N, uint32_t C, uint8_t mod_silu) {{
  const uint64_t total = static_cast<uint64_t>(B) * N;
  for (uint64_t row = 0; row < total; ++row) {{
    float sum_sq = 0.0f;
    for (uint32_t c = 0; c < C; ++c) {{
      float g = aw_bf16_to_f32(mod_6way[(row * 6ULL + 2ULL) * C + c]);
      if (mod_silu) g *= aw_sigmoid_f32(g);
      float y = g * aw_bf16_to_f32(delta[row * C + c]) + aw_bf16_to_f32(x_in[row * C + c]);
      float yr = aw_bf16_to_f32(aw_f32_to_bf16(y));
      sum_sq += yr * yr;
    }}
    for (int l = 0; l < 32; ++l) g_warp_buf[l] = sum_sq;
    blockIdx.x = static_cast<unsigned>(row >> 2);
    for (uint32_t lane = 0; lane < 32; ++lane) {{
      g_active_lane = static_cast<int>(lane);
      threadIdx.x = static_cast<unsigned>((row & 3ULL) * 32ULL + lane);
      aw_dit_gated_res_rms_mod_v2_kernel(
          x_in, delta, mod_6way, nullptr, x_out, u_next, total, N, C,
          2u, 3u, 4u, 0u, 1e-5f, 0ULL, 0u, mod_silu);
    }}
  }}
}}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "libswa_silu.so"
    subprocess.run(
        [_cxx(), "-std=c++20", "-O2", "-fPIC", "-shared", str(harness), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    B, N, C = 2, 7, 128
    g = torch.Generator().manual_seed(42)
    x = torch.randn(B, N, C, generator=g, dtype=torch.bfloat16)
    delta = torch.randn(B, N, C, generator=g, dtype=torch.bfloat16)
    mod = torch.randn(B, N, 6 * C, generator=g, dtype=torch.bfloat16) * 0.8

    def _to_u16(t: torch.Tensor) -> ctypes.Array:
        raw = t.contiguous().view(torch.uint16).numpy().tobytes()
        buf = (ctypes.c_uint16 * (len(raw) // 2))()
        ctypes.memmove(buf, raw, len(raw))
        return buf

    def _from_u16(buf: ctypes.Array, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.frombuffer(bytearray(buf), dtype=torch.uint16).clone().view(torch.bfloat16).reshape(shape)

    def _rms(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        return tf * torch.rsqrt((tf * tf).mean(dim=-1, keepdim=True) + 1e-5)

    x_buf, d_buf, m_buf = _to_u16(x), _to_u16(delta), _to_u16(mod)
    for mod_silu in (0, 1):
        u_buf = (ctypes.c_uint16 * (B * N * C))()
        lib.run_mod_v2(x_buf, m_buf, u_buf, B, N, C, mod_silu)
        u_got = _from_u16(u_buf, (B, N, C)).float()
        mf = torch.nn.functional.silu(mod.float()) if mod_silu else mod.float()
        sh_a, sc_a, g_a, sh_f, sc_f, _ = mf.chunk(6, dim=-1)
        u_ref = _rms(x) * (1.0 + sc_a) + sh_a
        rel_l2 = float((u_got - u_ref).norm() / u_ref.norm())
        assert rel_l2 < 5e-3, f"mod_silu={mod_silu} aw_rms_dit_modulate_v2 rel_l2={rel_l2}"

        xo_buf = (ctypes.c_uint16 * (B * N * C))()
        un_buf = (ctypes.c_uint16 * (B * N * C))()
        lib.run_gated_v2(x_buf, d_buf, m_buf, xo_buf, un_buf, B, N, C, mod_silu)
        xo_got = _from_u16(xo_buf, (B, N, C)).float()
        un_got = _from_u16(un_buf, (B, N, C)).float()
        xo_ref = x.float() + g_a * delta.float()
        un_ref = _rms(xo_ref.to(torch.bfloat16)) * (1.0 + sc_f) + sh_f
        assert float((xo_got - xo_ref).norm() / xo_ref.norm()) < 5e-3
        assert float((un_got - un_ref).norm() / un_ref.norm()) < 5e-3


def test_w12_p1_ops_swa_mod_silu_cpu_ref():
    """Smoke check on ops.atom_swa_transformer_fwd CPU fallback with mod_silu=True."""
    B, N, H, D, nb = 1, 16, 4, 32, 2
    C = H * D
    g = torch.Generator().manual_seed(11)
    a = torch.randn(B, N, C, generator=g, dtype=torch.bfloat16)
    mod = torch.randn(nb, B, N, 6 * C, generator=g, dtype=torch.bfloat16) * 0.5
    empty_f = torch.empty((0,), dtype=torch.float32)
    empty_u = torch.empty((0,), dtype=torch.uint8)
    w: dict[str, torch.Tensor] = {}
    for i in range(nb):
        p = f"b{i}"
        w[f"{p}.apb.q.w"] = torch.randn(C, C, generator=g, dtype=torch.bfloat16) * 0.05
        w[f"{p}.apb.k.w"] = torch.randn(C, C, generator=g, dtype=torch.bfloat16) * 0.05
        w[f"{p}.apb.v.w"] = torch.randn(C, C, generator=g, dtype=torch.bfloat16) * 0.05
        w[f"{p}.apb.o.w"] = torch.randn(C, C, generator=g, dtype=torch.bfloat16) * 0.05
        w[f"{p}.ct.a.w"] = torch.randn(2 * C, C, generator=g, dtype=torch.bfloat16) * 0.05
        w[f"{p}.ct.b.w"] = torch.randn(2 * C, C, generator=g, dtype=torch.bfloat16) * 0.05
        w[f"{p}.ct.o.w"] = torch.randn(C, 2 * C, generator=g, dtype=torch.bfloat16) * 0.05
    op_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB | OpFlag.SINGLE_PRECOMPUTED_BIAS)
    slab = torch_ops.pack_ref_slab(w, model_kind=int(ModelKind.DIFFUSION), op_flags=op_flags, n_blocks=nb, device="cpu")
    ws = torch.empty((0,), dtype=torch.uint8)
    out_silu = torch_ops.atom_swa_transformer_fwd(
        a, mod, empty_f, empty_f, empty_u, slab, ws,
        op_flags=op_flags, n_blocks=nb, h_s=H, d_s=D, mod_silu=True,
    )
    out_raw = torch_ops.atom_swa_transformer_fwd(
        a, mod, empty_f, empty_f, empty_u, slab, ws,
        op_flags=op_flags, n_blocks=nb, h_s=H, d_s=D, mod_silu=False,
    )
    out_presilu = torch_ops.atom_swa_transformer_fwd(
        a, torch.nn.functional.silu(mod.float()).to(torch.bfloat16), empty_f, empty_f, empty_u, slab, ws,
        op_flags=op_flags, n_blocks=nb, h_s=H, d_s=D, mod_silu=False,
    )
    assert float((out_silu.float() - out_raw.float()).norm()) > 1e-2
    assert float((out_silu.float() - out_presilu.float()).norm() / out_presilu.float().norm()) < 1e-2
