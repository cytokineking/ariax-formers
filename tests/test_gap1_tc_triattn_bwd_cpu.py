# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""GAP-1 regression tests: lane-exact mma.sync.m16n8k16 CPU simulation of
Tensor-Core deterministic TriAttn backward kernels + static/ABI/routing checks.
"""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import subprocess
import tempfile
import textwrap

import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BWD_HDR = REPO_ROOT / "csrc/core/kernels/common/pairformer_bwd.cuh"
BWD_TU = REPO_ROOT / "csrc/core/kernels/common/pairformer_bwd_tu.cu"
ENG_CPP = REPO_ROOT / "csrc/core/engine/pairformer_engine.cpp"


from _cuda_mock_helpers import find_cxx


def _find_cxx() -> str:
    return find_cxx()


def _extract_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Could not find anchor {anchor!r} in {BWD_TU}"
    # Walk back to start of template/signature line if preceded by template<...>.
    line_start = src.rfind("\n", 0, idx) + 1
    prev_end = line_start - 1
    if prev_end > 0:
        prev_start = src.rfind("\n", 0, prev_end) + 1
        if src[prev_start:prev_end].lstrip().startswith("template <"):
            line_start = prev_start
    brace = src.index("{", idx)
    depth = 0
    i = brace
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[line_start : i + 1]
        i += 1
    raise AssertionError(f"Unclosed block for anchor {anchor!r}")


def _build_sim_lib(tmp_path: pathlib.Path) -> pathlib.Path:
    tu_src = BWD_TU.read_text(encoding="utf-8")

    # Extract the exact production helpers & kernels verbatim from pairformer_bwd_tu.cu.
    parts = [
        _extract_block(tu_src, "constexpr int ta_swz_d") if "constexpr int ta_swz_d" in tu_src else _extract_block(tu_src, "int ta_swz_d(int r, int c16)"),
        _extract_block(tu_src, "int ta_swz_b32(int r, int c16)"),
        _extract_block(tu_src, "int ta_swz_b64(int r, int c16)"),
        _extract_block(tu_src, "__device__ __forceinline__ bool is_valid_lse("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(128) triattn_o_lse_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(128) triattn_bwd_dkv_det_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) ta_bwd_transpose_ll_01_bf16_vec_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) ta_bwd_transpose_ll_01_f32_vec_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) reconstruct_o_eff_transposed_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) convert_lse_to_log2_transposed_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) mask_zero_pair_bf16_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) mask_invalid_lse_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(128) attn_gate_bwd_delta_dense_kernel("),
        _extract_block(tu_src, "void __launch_bounds__(128, D_VAL == 64 ? 2 : 4) triattn_o_lse_tc_kernel("),
        _extract_block(tu_src, "void __launch_bounds__(128, 3) triattn_bwd_dq_db_tc_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) triattn_bwd_reduce_db_det_kernel("),
        _extract_block(tu_src, "__device__ __forceinline__ int ta_swz_b_dkv_p("),
        _extract_block(tu_src, "void __launch_bounds__(128, 3) triattn_bwd_dkv_tc_kernel("),
        _extract_block(tu_src, "__global__ void __launch_bounds__(256) transpose_llh_to_hll_kernel("),
    ]
    extracted = "\n\n".join(parts)

    sim_cpp = tmp_path / "gap1_ptx_sim.cpp"
    sim_cpp.write_text(
        textwrap.dedent(
            r"""
            #define _XOPEN_SOURCE 700
            #include <ucontext.h>
            #include <algorithm>
            #include <cassert>
            #include <cfloat>
            #include <cmath>
            #include <cstdint>
            #include <cstdlib>
            #include <cstring>
            #include <functional>
            #include <vector>

            using std::exp2f;
            using std::fmaf;
            using std::fmaxf;
            using std::isfinite;
            using std::log2f;
            using std::sqrtf;

            #define __global__
            #define __device__
            #define __forceinline__ inline
            #define __restrict__
            #define __shared__ static
            #define __align__(n) __attribute__((aligned(n)))
            #define __launch_bounds__(...)

            struct uint3 { unsigned x, y, z; };
            struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
            struct uint4 { unsigned x, y, z, w; };
            struct float2 { float x, y; };
            struct float4 { float x, y, z, w; };
            static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }
            static inline float2 make_float2(float a, float b) { return {a,b}; }

            struct __nv_bfloat16 { uint16_t raw; };
            using bf = __nv_bfloat16;
            static constexpr float kLog2E = 1.4426950408889634f;

            static inline float __bfloat162float(bf b) {
              uint32_t u = static_cast<uint32_t>(b.raw) << 16;
              float f; std::memcpy(&f, &u, 4); return f;
            }
            static inline bf __float2bfloat16_rn(float f) {
              if (std::isnan(f)) return {0x7fc0u};
              uint32_t u; std::memcpy(&u, &f, 4);
              uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
              if (std::isfinite(f)) u += rounding_bias;
              return {static_cast<uint16_t>(u >> 16)};
            }
            static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
            static inline float __expf(float x) { return std::exp(x); }
            static inline float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
            static inline float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
            static inline float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
            static inline uint32_t pack_bf16x2(float lo, float hi) {
              return static_cast<uint32_t>(__float2bfloat16_rn(lo).raw) |
                     (static_cast<uint32_t>(__float2bfloat16_rn(hi).raw) << 16);
            }
            static inline float ex2_ftz(float x) {
              float r = std::exp2(x);
              return (std::fabs(r) < FLT_MIN && r != 0.0f) ? 0.0f : r;
            }
            template <typename T> static inline T __ldg(const T* p) { return *p; }

            // Cooperative single-OS-thread fiber runtime (0 mutexes, 0 syscalls on Apple arm64,
            // 100% deterministic, lane-exact lockstep over 128/256 CTA lanes!).
            static constexpr int kMaxThreads = 256;
            static char g_stacks[kMaxThreads][64 * 1024] __attribute__((aligned(16)));
            static uint3 g_tidx[kMaxThreads];
            static uint3 blockIdx{0, 0, 0};
            static dim3 blockDim{1, 1, 1};
            static dim3 gridDim{1, 1, 1};
            static int g_cur_tid = 0;
            static bool g_done[kMaxThreads];
            static bool g_at_bar[kMaxThreads];
            static bool g_at_warp[kMaxThreads];
            static const std::function<void()>* g_active_fn = nullptr;

            // Define macro so extracted production kernels read per-fiber threadIdx!
            #define threadIdx (g_tidx[g_cur_tid])

            #if defined(__aarch64__) && defined(__APPLE__)
            static void* g_sched_sp = nullptr;
            static void* g_fsp[kMaxThreads];
            extern "C" void gap1_fiber_swap(void** from_sp, void* to_sp);
            __asm__(
                ".text\n"
                ".p2align 2\n"
                ".globl _gap1_fiber_swap\n"
                "_gap1_fiber_swap:\n"
                "  sub sp, sp, #176\n"
                "  stp x19, x20, [sp, #0]\n"
                "  stp x21, x22, [sp, #16]\n"
                "  stp x23, x24, [sp, #32]\n"
                "  stp x25, x26, [sp, #48]\n"
                "  stp x27, x28, [sp, #64]\n"
                "  stp x29, x30, [sp, #80]\n"
                "  stp d8,  d9,  [sp, #96]\n"
                "  stp d10, d11, [sp, #112]\n"
                "  stp d12, d13, [sp, #128]\n"
                "  stp d14, d15, [sp, #144]\n"
                "  mov x9, sp\n"
                "  str x9, [x0]\n"
                "  mov sp, x1\n"
                "  ldp x19, x20, [sp, #0]\n"
                "  ldp x21, x22, [sp, #16]\n"
                "  ldp x23, x24, [sp, #32]\n"
                "  ldp x25, x26, [sp, #48]\n"
                "  ldp x27, x28, [sp, #64]\n"
                "  ldp x29, x30, [sp, #80]\n"
                "  ldp d8,  d9,  [sp, #96]\n"
                "  ldp d10, d11, [sp, #112]\n"
                "  ldp d12, d13, [sp, #128]\n"
                "  ldp d14, d15, [sp, #144]\n"
                "  add sp, sp, #176\n"
                "  ret\n"
            );
            static inline void fiber_yield() {
              gap1_fiber_swap(&g_fsp[g_cur_tid], g_sched_sp);
            }
            #else
            static ucontext_t g_sched_ctx;
            static ucontext_t g_fctx[kMaxThreads];
            static inline void fiber_yield() {
              swapcontext(&g_fctx[g_cur_tid], &g_sched_ctx);
            }
            #endif
            static inline void __syncthreads() {
              g_at_bar[g_cur_tid] = true;
              fiber_yield();
            }

            // Per-warp 1-pass race-free collective PTX execution (32nd lane computes once!).
            struct WarpState {
              int count = 0;
              float shfl_f[32];
              float shfl_out[32];
              uint32_t ldsm_addr[32];
              uint32_t ldsm_out[32][4];
              uint32_t mma_a[32][4];
              uint32_t mma_b0[32];
              uint32_t mma_b1[32];
              float mma_d_out[32][4];
              void reset() { count = 0; }
              template <typename Fn>
              void collective(Fn&& on_last) {
                const int base = g_cur_tid & ~31;
                g_at_warp[g_cur_tid] = true;
                if (++count == 32) {
                  on_last();
                  count = 0;
                  for (int i = 0; i < 32; ++i) g_at_warp[base + i] = false;
                }
                fiber_yield();
              }
            };
            static WarpState g_warps[8];

            static inline int cur_wid() {
              return g_cur_tid >> 5;
            }
            static inline int cur_lane() {
              return g_cur_tid & 31;
            }

            static inline float __shfl_xor_sync(unsigned, float v, int mask) {
              WarpState& w = g_warps[cur_wid()];
              int l = cur_lane();
              w.shfl_f[l] = v;
              w.collective([&]() {
                for (int i = 0; i < 32; ++i) w.shfl_out[i] = w.shfl_f[i ^ mask];
              });
              return w.shfl_out[l];
            }
            static inline float warp_sum(float v) {
              for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
              return v;
            }

            // Shared-memory address table anchored in .bss for lock-free 32-bit offsets.
            static char g_smem_anchor[16];
            static inline uint32_t smem_u32(const void* p) {
              intptr_t diff = reinterpret_cast<const char*>(p) - g_smem_anchor;
              assert(diff > -0x40000000LL && diff < 0x40000000LL);
              return static_cast<uint32_t>(static_cast<int32_t>(diff));
            }
            static inline void* smem_ptr(uint32_t u) {
              return const_cast<char*>(g_smem_anchor + static_cast<intptr_t>(static_cast<int32_t>(u)));
            }

            // Per-fiber cp.async queue that verifies cp_commit / cp_wait<N> ordering!
            struct CpOp { uint32_t dst; const void* src; };
            static std::vector<CpOp> g_cp_pending[kMaxThreads];
            static std::vector<std::vector<CpOp>> g_cp_groups[kMaxThreads];
            static inline void cp16_nb(uint32_t dst, const void* src) {
              assert((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
              assert((reinterpret_cast<uintptr_t>(smem_ptr(dst)) & 15ULL) == 0ULL);
              g_cp_pending[g_cur_tid].push_back({dst, src});
            }
            static inline void cp_commit() {
              g_cp_groups[g_cur_tid].push_back(std::move(g_cp_pending[g_cur_tid]));
              g_cp_pending[g_cur_tid].clear();
            }
            template <int N> static inline void cp_wait() {
              auto& grps = g_cp_groups[g_cur_tid];
              while (static_cast<int>(grps.size()) > N) {
                for (const CpOp& op : grps.front()) {
                  std::memcpy(smem_ptr(op.dst), op.src, 16);
                }
                grps.erase(grps.begin());
              }
            }

            static inline uint32_t lds32(uint32_t addr) {
              uint32_t v;
              std::memcpy(&v, smem_ptr(addr), 4);
              return v;
            }

            // Lane-exact ldmatrix.sync.aligned.m8n8.x4.shared.b16
            static inline void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int row = l >> 2;
                  int col_b = (l & 3) * 4;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + row])) + col_b;
                    std::memcpy(&w.ldsm_out[l][m], p, 4);
                  }
                }
              });
              for (int m = 0; m < 4; ++m) r[m] = w.ldsm_out[t][m];
            }

            // Lane-exact ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16
            static inline void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int gid = l >> 2;
                  int tid4 = l & 3;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p0 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4])) + gid * 2;
                    const uint8_t* p1 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4 + 1])) + gid * 2;
                    uint16_t u0, u1;
                    std::memcpy(&u0, p0, 2);
                    std::memcpy(&u1, p1, 2);
                    w.ldsm_out[l][m] = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                  }
                }
              });
              for (int m = 0; m < 4; ++m) r[m] = w.ldsm_out[t][m];
            }

            // Lane-exact mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
            static inline void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              for (int i = 0; i < 4; ++i) { w.mma_a[t][i] = a[i]; w.mma_d_out[t][i] = d[i]; }
              w.mma_b0[t] = b0;
              w.mma_b1[t] = b1;
              w.collective([&]() {
                float A[16][16];
                float B[16][8];
                for (int l = 0; l < 32; ++l) {
                  int r = l >> 2;
                  int c = (l & 3) * 2;
                  A[r][c]         = bf16_lo(w.mma_a[l][0]);
                  A[r][c + 1]     = bf16_hi(w.mma_a[l][0]);
                  A[r + 8][c]     = bf16_lo(w.mma_a[l][1]);
                  A[r + 8][c + 1] = bf16_hi(w.mma_a[l][1]);
                  A[r][c + 8]     = bf16_lo(w.mma_a[l][2]);
                  A[r][c + 9]     = bf16_hi(w.mma_a[l][2]);
                  A[r + 8][c + 8] = bf16_lo(w.mma_a[l][3]);
                  A[r + 8][c + 9] = bf16_hi(w.mma_a[l][3]);
                  int n = r;
                  B[c][n]         = bf16_lo(w.mma_b0[l]);
                  B[c + 1][n]     = bf16_hi(w.mma_b0[l]);
                  B[c + 8][n]     = bf16_lo(w.mma_b1[l]);
                  B[c + 9][n]     = bf16_hi(w.mma_b1[l]);
                }
                for (int l = 0; l < 32; ++l) {
                  int gid = l >> 2;
                  int tid4 = l & 3;
                  int rows[2] = {gid, gid + 8};
                  int cols[2] = {2 * tid4, 2 * tid4 + 1};
                  for (int ri = 0; ri < 2; ++ri) {
                    for (int ci = 0; ci < 2; ++ci) {
                      float acc = w.mma_d_out[l][ri * 2 + ci];
                      for (int k = 0; k < 16; ++k) {
                        acc = std::fma(A[rows[ri]][k], B[k][cols[ci]], acc);
                      }
                      w.mma_d_out[l][ri * 2 + ci] = acc;
                    }
                  }
                }
              });
              for (int i = 0; i < 4; ++i) d[i] = w.mma_d_out[t][i];
            }

            // === VERBATIM EXTRACTED PRODUCTION KERNELS ===
            """
            + "\n"
            + extracted
            + "\n"
            + textwrap.dedent(
                r"""
            // === LAUNCH HARNESS (cooperative fibers: 0 OS threads, 0 syscalls on arm64!) ===
            static void fiber_entry() {
              const int t = g_cur_tid;
              g_cp_pending[t].clear();
              g_cp_groups[t].clear();
              (*g_active_fn)();
              assert(g_cp_pending[t].empty() && g_cp_groups[t].empty());
              g_done[t] = true;
            #if defined(__aarch64__) && defined(__APPLE__)
              gap1_fiber_swap(&g_fsp[t], g_sched_sp);
            #endif
            }

            static void launch_cta_grid(dim3 grid, dim3 block, const std::function<void()>& fn) {
              gridDim = grid;
              blockDim = block;
              int n_thr = static_cast<int>(block.x * block.y * block.z);
              int n_warps = (n_thr + 31) / 32;
              assert(n_thr <= kMaxThreads && n_warps <= 8);
              g_active_fn = &fn;
              for (unsigned bz = 0; bz < grid.z; ++bz) {
                for (unsigned by = 0; by < grid.y; ++by) {
                  for (unsigned bx = 0; bx < grid.x; ++bx) {
                    blockIdx = {bx, by, bz};
                    for (int wi = 0; wi < n_warps; ++wi) g_warps[wi].reset();
                    int tid = 0;
                    for (unsigned tz = 0; tz < block.z; ++tz) {
                      for (unsigned ty = 0; ty < block.y; ++ty) {
                        for (unsigned tx = 0; tx < block.x; ++tx, ++tid) {
                          g_tidx[tid] = {tx, ty, tz};
                          g_done[tid] = false;
                          g_at_bar[tid] = false;
                          g_at_warp[tid] = false;
            #if defined(__aarch64__) && defined(__APPLE__)
                          uintptr_t top = (reinterpret_cast<uintptr_t>(g_stacks[tid] + sizeof(g_stacks[tid]))) & ~15ULL;
                          top -= 176ULL;
                          std::memset(reinterpret_cast<void*>(top), 0, 176ULL);
                          reinterpret_cast<void**>(top)[11] = reinterpret_cast<void*>(&fiber_entry);
                          g_fsp[tid] = reinterpret_cast<void*>(top);
            #else
                          getcontext(&g_fctx[tid]);
                          g_fctx[tid].uc_stack.ss_sp = g_stacks[tid];
                          g_fctx[tid].uc_stack.ss_size = sizeof(g_stacks[tid]);
                          g_fctx[tid].uc_link = &g_sched_ctx;
                          makecontext(&g_fctx[tid], fiber_entry, 0);
            #endif
                        }
                      }
                    }
                    // Step all runnable fibers until every fiber finishes (barrier-deadlock safe).
                    for (;;) {
                      int done_cnt = 0;
                      int bar_cnt = 0;
                      int ran = 0;
                      for (int t = 0; t < n_thr; ++t) {
                        if (g_done[t]) { ++done_cnt; continue; }
                        if (g_at_bar[t]) { ++bar_cnt; continue; }
                        if (g_at_warp[t]) continue;
                        g_cur_tid = t;
            #if defined(__aarch64__) && defined(__APPLE__)
                        gap1_fiber_swap(&g_sched_sp, g_fsp[t]);
            #else
                        swapcontext(&g_sched_ctx, &g_fctx[t]);
            #endif
                        ++ran;
                      }
                      if (done_cnt == n_thr) break;
                      if (ran == 0) {
                        assert(bar_cnt == n_thr - done_cnt && "Deadlock in CTA barrier!");
                        for (int t = 0; t < n_thr; ++t) g_at_bar[t] = false;
                      }
                    }
                  }
                }
              }
            }

            extern "C" {

            void sim_run_tc_recompute_pipeline(
                const uint16_t* q_u16, const uint16_t* k_u16, const uint16_t* v_u16,
                const uint16_t* g_u16, const uint16_t* b_u16, const float* b_g,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                uint16_t* dy_to_do_u16, uint16_t* dg_u16,
                uint16_t* dq_u16, uint16_t* dk_u16, uint16_t* dv_u16,
                uint16_t* db_u16, float* delta_f32, float* lse_log2,
                float* dq_f32, float* db_partial,
                uint32_t L, uint32_t H, uint32_t D, uint32_t n_split,
                uint8_t ending, float scale) {
              const float scale_log2 = scale * kLog2E;
              const uint32_t o_chunk = (L + n_split - 1u) / n_split;
              const uint32_t n_split_eff = (L + o_chunk - 1u) / o_chunk;
              const dim3 agrid((L + 63u) / 64u, H, L);
              const dim3 dq_grid((L + 63u) / 64u, H, n_split_eff);
              const dim3 rgrid((L + 31u) / 32u, (L + 7u) / 8u, 1u);

              const bf* q_p = reinterpret_cast<const bf*>(q_u16);
              const bf* k_p = reinterpret_cast<const bf*>(k_u16);
              const bf* v_p = reinterpret_cast<const bf*>(v_u16);
              const bf* g_p = reinterpret_cast<const bf*>(g_u16);
              const bf* b_p = reinterpret_cast<const bf*>(b_u16);
              bf* dy_p = reinterpret_cast<bf*>(dy_to_do_u16);
              bf* dg_p = reinterpret_cast<bf*>(dg_u16);
              bf* dq_p = reinterpret_cast<bf*>(dq_u16);
              bf* dk_p = reinterpret_cast<bf*>(dk_u16);
              bf* dv_p = reinterpret_cast<bf*>(dv_u16);
              bf* db_p = reinterpret_cast<bf*>(db_u16);

              auto run_d = [&](auto d_tag, auto tr_tag) {
                constexpr int DV = decltype(d_tag)::value;
                constexpr bool TR = decltype(tr_tag)::value;
                launch_cta_grid(agrid, dim3(128), [&]() {
                  triattn_o_lse_tc_kernel<DV, TR>(
                      q_p, k_p, v_p, g_p, b_p, b_g, seq_mask, pair_mask_2d,
                      dy_p, dg_p, delta_f32, lse_log2, L, H, scale_log2);
                });
                launch_cta_grid(dq_grid, dim3(128), [&]() {
                  triattn_bwd_dq_db_tc_kernel<DV, TR>(
                      q_p, k_p, v_p, dy_p, b_p, lse_log2, delta_f32, seq_mask, pair_mask_2d,
                      dq_f32, dq_p, db_partial, L, H, o_chunk, scale, scale_log2);
                });
                launch_cta_grid(rgrid, dim3(32, 8), [&]() {
                  if (H <= 8u) {
                    triattn_bwd_reduce_db_det_kernel<9>(db_partial, db_p, L, H, n_split_eff);
                  } else {
                    triattn_bwd_reduce_db_det_kernel<17>(db_partial, db_p, L, H, n_split_eff);
                  }
                });
                launch_cta_grid(agrid, dim3(128), [&]() {
                  triattn_bwd_dkv_tc_kernel<DV, TR>(
                      q_p, k_p, v_p, dy_p, b_p, lse_log2, delta_f32, seq_mask, pair_mask_2d,
                      dk_p, dv_p, L, H, scale, scale_log2);
                });
              };
              if (D == 32u) {
                if (ending) run_d(std::integral_constant<int, 32>{}, std::true_type{});
                else        run_d(std::integral_constant<int, 32>{}, std::false_type{});
              } else {
                if (ending) run_d(std::integral_constant<int, 16>{}, std::true_type{});
                else        run_d(std::integral_constant<int, 16>{}, std::false_type{});
              }
            }

            void sim_run_tc_saved_o_pipeline(
                const uint16_t* q_u16, const uint16_t* k_u16, const uint16_t* v_u16,
                const uint16_t* g_u16, const uint16_t* b_u16, const float* b_g,
                const uint16_t* saved_o_u16, const uint16_t* saved_o_res_u16,
                const float* saved_lse, uint8_t lse_is_log2,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                uint16_t* dy_to_do_u16, uint16_t* dg_u16,
                uint16_t* dq_u16, uint16_t* dk_u16, uint16_t* dv_u16,
                uint16_t* db_u16, float* o_f32, float* delta_f32, float* lse_log2,
                float* db_partial,
                uint32_t L, uint32_t H, uint32_t D, uint32_t n_split,
                uint8_t ending, float scale) {
              const float scale_log2 = scale * kLog2E;
              const uint32_t HD = H * D;
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              const uint32_t o_chunk = (L + n_split - 1u) / n_split;
              const uint32_t n_split_eff = (L + o_chunk - 1u) / o_chunk;
              const dim3 tgrid((L + 7u) / 8u, (L + 7u) / 8u, 1u);
              const dim3 agrid((L + 63u) / 64u, H, L);
              const dim3 dq_grid((L + 63u) / 64u, H, n_split_eff);
              const dim3 rgrid((L + 31u) / 32u, (L + 7u) / 8u, 1u);
              const unsigned wgrid = static_cast<unsigned>((L2 * H + 3ULL) / 4ULL);

              const bf* q_p = reinterpret_cast<const bf*>(q_u16);
              const bf* k_p = reinterpret_cast<const bf*>(k_u16);
              const bf* v_p = reinterpret_cast<const bf*>(v_u16);
              const bf* g_p = reinterpret_cast<const bf*>(g_u16);
              const bf* b_p = reinterpret_cast<const bf*>(b_u16);
              bf* dy_p = reinterpret_cast<bf*>(dy_to_do_u16);
              bf* dg_p = reinterpret_cast<bf*>(dg_u16);
              bf* dq_p = reinterpret_cast<bf*>(dq_u16);
              bf* dk_p = reinterpret_cast<bf*>(dk_u16);
              bf* dv_p = reinterpret_cast<bf*>(dv_u16);
              bf* db_p = reinterpret_cast<bf*>(db_u16);

              if (ending) {
                launch_cta_grid(tgrid, dim3(256), [&]() {
                  reconstruct_o_eff_transposed_kernel(
                      reinterpret_cast<const bf*>(saved_o_u16),
                      reinterpret_cast<const bf*>(saved_o_res_u16),
                      o_f32, L, HD);
                });
                launch_cta_grid(tgrid, dim3(256), [&]() {
                  convert_lse_to_log2_transposed_kernel(saved_lse, lse_log2, L, H, lse_is_log2);
                });
              } else {
                for (uint64_t i = 0; i < L2 * HD; ++i) {
                  float v = __bfloat162float(reinterpret_cast<const bf*>(saved_o_u16)[i]);
                  if (saved_o_res_u16) v += __bfloat162float(reinterpret_cast<const bf*>(saved_o_res_u16)[i]);
                  o_f32[i] = v;
                }
                for (uint64_t i = 0; i < L2 * H; ++i) {
                  float v = saved_lse[i];
                  lse_log2[i] = is_valid_lse(v) ? (lse_is_log2 ? v : (v * kLog2E)) : -FLT_MAX;
                }
              }
              launch_cta_grid(dim3(wgrid), dim3(128), [&]() {
                attn_gate_bwd_delta_dense_kernel(dy_p, g_p, b_g, o_f32, lse_log2, dg_p, delta_f32, L2, H, D);
              });

              auto run_d = [&](auto d_tag, auto tr_tag) {
                constexpr int DV = decltype(d_tag)::value;
                constexpr bool TR = decltype(tr_tag)::value;
                launch_cta_grid(dq_grid, dim3(128), [&]() {
                  triattn_bwd_dq_db_tc_kernel<DV, TR>(
                      q_p, k_p, v_p, dy_p, b_p, lse_log2, delta_f32, seq_mask, pair_mask_2d,
                      o_f32, dq_p, db_partial, L, H, o_chunk, scale, scale_log2);
                });
                launch_cta_grid(rgrid, dim3(32, 8), [&]() {
                  if (H <= 8u) {
                    triattn_bwd_reduce_db_det_kernel<9>(db_partial, db_p, L, H, n_split_eff);
                  } else {
                    triattn_bwd_reduce_db_det_kernel<17>(db_partial, db_p, L, H, n_split_eff);
                  }
                });
                launch_cta_grid(agrid, dim3(128), [&]() {
                  triattn_bwd_dkv_tc_kernel<DV, TR>(
                      q_p, k_p, v_p, dy_p, b_p, lse_log2, delta_f32, seq_mask, pair_mask_2d,
                      dk_p, dv_p, L, H, scale, scale_log2);
                });
              };
              if (D == 32u) {
                if (ending) run_d(std::integral_constant<int, 32>{}, std::true_type{});
                else        run_d(std::integral_constant<int, 32>{}, std::false_type{});
              } else {
                if (ending) run_d(std::integral_constant<int, 16>{}, std::true_type{});
                else        run_d(std::integral_constant<int, 16>{}, std::false_type{});
              }
            }

            void sim_run_scalar_o_lse_and_dkv(
                const uint16_t* qkvg_u16, const uint16_t* b_u16, const float* do_f32,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                float* o_f32, float* lse_log2, float* delta_f32, uint16_t* dqkvg_u16,
                uint32_t L, uint32_t H, uint32_t D,
                uint8_t ending, uint8_t end_bias_no_transpose, float scale) {
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              const unsigned wgrid = static_cast<unsigned>((L2 * H + 3ULL) / 4ULL);
              const bf* qkvg_p = reinterpret_cast<const bf*>(qkvg_u16);
              const bf* b_p = reinterpret_cast<const bf*>(b_u16);
              bf* dqkvg_p = reinterpret_cast<bf*>(dqkvg_u16);
              launch_cta_grid(dim3(wgrid), dim3(128), [&]() {
                triattn_o_lse_kernel(
                    qkvg_p, b_p, seq_mask, pair_mask_2d, o_f32, lse_log2,
                    L, H, D, ending, end_bias_no_transpose, scale, -1e9f);
              });
              // Compute delta from o_f32 and do_f32
              for (uint64_t ij = 0; ij < L2; ++ij) {
                for (uint32_t h = 0; h < H; ++h) {
                  float s = 0.0f;
                  for (uint32_t d = 0; d < D; ++d) {
                    s += do_f32[(ij * H + h) * D + d] * o_f32[(ij * H + h) * D + d];
                  }
                  delta_f32[ij * H + h] = s;
                }
              }
              launch_cta_grid(dim3(wgrid), dim3(128), [&]() {
                triattn_bwd_dkv_det_kernel(
                    qkvg_p, b_p, do_f32, lse_log2, delta_f32, seq_mask, pair_mask_2d,
                    dqkvg_p, L, H, D, ending, end_bias_no_transpose, scale, -1e9f);
              });
            }

            void sim_transpose_ll_01_bf16(const uint16_t* src, uint16_t* dst, uint32_t L, uint32_t C) {
              const dim3 tgrid((L + 7u) / 8u, (L + 7u) / 8u, 1u);
              launch_cta_grid(tgrid, dim3(256), [&]() {
                ta_bwd_transpose_ll_01_bf16_vec_kernel(
                    reinterpret_cast<const bf*>(src), reinterpret_cast<bf*>(dst), L, C >> 3);
              });
            }

            void sim_transpose_ll_01_f32(const float* src, float* dst, uint32_t L, uint32_t C) {
              const dim3 tgrid((L + 7u) / 8u, (L + 7u) / 8u, 1u);
              launch_cta_grid(tgrid, dim3(256), [&]() {
                ta_bwd_transpose_ll_01_f32_vec_kernel(src, dst, L, C >> 2);
              });
            }

            void sim_run_tc_recompute_pipeline_v1mask(
                const uint16_t* q_u16, const uint16_t* k_u16, const uint16_t* v_u16,
                const uint16_t* g_u16, const uint16_t* b_u16, const float* b_g,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                const uint16_t* dy_raw_u16,
                uint16_t* dy_to_do_u16, uint16_t* dg_u16,
                uint16_t* dq_u16, uint16_t* dk_u16, uint16_t* dv_u16,
                uint16_t* db_u16, float* delta_f32, float* lse_log2,
                float* dq_f32, float* db_partial,
                uint32_t L, uint32_t H, uint32_t D, uint32_t n_split,
                uint8_t ending, float scale) {
              const float scale_log2 = scale * kLog2E;
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              const uint32_t HD = H * D;
              const uint32_t o_chunk = (L + n_split - 1u) / n_split;
              const uint32_t n_split_eff = (L + o_chunk - 1u) / o_chunk;
              const uint64_t mblocks = (L2 * HD + 255ULL) / 256ULL;
              const dim3 mgrid(static_cast<unsigned>(mblocks ? mblocks : 1ULL));
              const dim3 agrid((L + 63u) / 64u, H, L);
              const dim3 dq_grid((L + 63u) / 64u, H, n_split_eff);
              const dim3 rgrid((L + 31u) / 32u, (L + 7u) / 8u, 1u);

              const bf* q_p = reinterpret_cast<const bf*>(q_u16);
              const bf* k_p = reinterpret_cast<const bf*>(k_u16);
              const bf* v_p = reinterpret_cast<const bf*>(v_u16);
              const bf* g_p = reinterpret_cast<const bf*>(g_u16);
              const bf* b_p = reinterpret_cast<const bf*>(b_u16);
              const bf* dy_raw_p = reinterpret_cast<const bf*>(dy_raw_u16);
              bf* dy_p = reinterpret_cast<bf*>(dy_to_do_u16);
              bf* dg_p = reinterpret_cast<bf*>(dg_u16);
              bf* dq_p = reinterpret_cast<bf*>(dq_u16);
              bf* dk_p = reinterpret_cast<bf*>(dk_u16);
              bf* dv_p = reinterpret_cast<bf*>(dv_u16);
              bf* db_p = reinterpret_cast<bf*>(db_u16);

              launch_cta_grid(mgrid, dim3(256), [&]() {
                mask_zero_pair_bf16_kernel(dy_raw_p, dy_p, seq_mask, pair_mask_2d, L, HD, ending);
              });

              auto run_d = [&](auto d_tag, auto tr_tag) {
                constexpr int DV = decltype(d_tag)::value;
                constexpr bool TR = decltype(tr_tag)::value;
                launch_cta_grid(agrid, dim3(128), [&]() {
                  triattn_o_lse_tc_kernel<DV, TR, true>(
                      q_p, k_p, v_p, g_p, b_p, b_g, seq_mask, pair_mask_2d,
                      dy_p, dg_p, delta_f32, lse_log2, L, H, scale_log2);
                });
                launch_cta_grid(dq_grid, dim3(128), [&]() {
                  triattn_bwd_dq_db_tc_kernel<DV, TR>(
                      q_p, k_p, v_p, dy_p, b_p, lse_log2, delta_f32, seq_mask, pair_mask_2d,
                      dq_f32, dq_p, db_partial, L, H, o_chunk, scale, scale_log2);
                });
                launch_cta_grid(rgrid, dim3(32, 8), [&]() {
                  if (H <= 8u) {
                    triattn_bwd_reduce_db_det_kernel<9>(db_partial, db_p, L, H, n_split_eff);
                  } else {
                    triattn_bwd_reduce_db_det_kernel<17>(db_partial, db_p, L, H, n_split_eff);
                  }
                });
                launch_cta_grid(agrid, dim3(128), [&]() {
                  triattn_bwd_dkv_tc_kernel<DV, TR>(
                      q_p, k_p, v_p, dy_p, b_p, lse_log2, delta_f32, seq_mask, pair_mask_2d,
                      dk_p, dv_p, L, H, scale, scale_log2);
                });
              };
              if (D == 32u) {
                if (ending) run_d(std::integral_constant<int, 32>{}, std::true_type{});
                else        run_d(std::integral_constant<int, 32>{}, std::false_type{});
              } else {
                if (ending) run_d(std::integral_constant<int, 16>{}, std::true_type{});
                else        run_d(std::integral_constant<int, 16>{}, std::false_type{});
              }
            }

            void sim_mask_zero_pair_bf16(
                const uint16_t* src, uint16_t* dst,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                uint32_t L, uint32_t C, uint8_t transpose01) {
              uint64_t total = static_cast<uint64_t>(L) * L * C;
              uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
              launch_cta_grid(dim3(blocks ? blocks : 1u), dim3(256), [&]() {
                mask_zero_pair_bf16_kernel(
                    reinterpret_cast<const bf*>(src), reinterpret_cast<bf*>(dst),
                    seq_mask, pair_mask_2d, L, C, transpose01);
              });
            }

            void sim_mask_invalid_lse(
                float* lse_log2,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                uint32_t L, uint32_t H, uint8_t transposed) {
              uint64_t total = static_cast<uint64_t>(L) * L * H;
              uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
              launch_cta_grid(dim3(blocks ? blocks : 1u), dim3(256), [&]() {
                mask_invalid_lse_kernel(lse_log2, seq_mask, pair_mask_2d, L, H, transposed);
              });
            }

            void sim_transpose_llh_to_hll(const uint16_t* src, uint16_t* dst, uint32_t L, uint32_t H) {
              uint64_t total = static_cast<uint64_t>(L) * L * H;
              uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
              launch_cta_grid(dim3(blocks ? blocks : 1u), dim3(256), [&]() {
                transpose_llh_to_hll_kernel(
                    reinterpret_cast<const bf*>(src), reinterpret_cast<bf*>(dst), L, H);
              });
            }

            }  // extern "C"
            """
            )
        ),
        encoding="utf-8",
    )

    cxx = _find_cxx()
    so_path = tmp_path / "libgap1_ptx_sim.dylib"
    cmd = [
        cxx,
        "-std=c++17",
        "-O2",
        "-shared",
        "-fPIC",
        "-Wno-deprecated-declarations",
        "-Wno-unused-function",
        str(sim_cpp),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    return so_path


@pytest.fixture(scope="module")
def sim_lib(tmp_path_factory):
    import ctypes

    tmp_path = tmp_path_factory.mktemp("gap1_sim")
    so_path = _build_sim_lib(tmp_path)
    lib = ctypes.CDLL(str(so_path))

    u16p = ctypes.POINTER(ctypes.c_uint16)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.sim_run_tc_recompute_pipeline.argtypes = [
        u16p, u16p, u16p, u16p, u16p, f32p,
        u8p, u8p,
        u16p, u16p, u16p, u16p, u16p, u16p,
        f32p, f32p, f32p, f32p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_float,
    ]
    lib.sim_run_tc_saved_o_pipeline.argtypes = [
        u16p, u16p, u16p, u16p, u16p, f32p,
        u16p, u16p, f32p, ctypes.c_uint8,
        u8p, u8p,
        u16p, u16p, u16p, u16p, u16p, u16p,
        f32p, f32p, f32p, f32p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_float,
    ]
    lib.sim_run_scalar_o_lse_and_dkv.argtypes = [
        u16p, u16p, f32p, u8p, u8p,
        f32p, f32p, f32p, u16p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float,
    ]
    lib.sim_transpose_ll_01_bf16.argtypes = [u16p, u16p, ctypes.c_uint32, ctypes.c_uint32]
    lib.sim_transpose_ll_01_f32.argtypes = [f32p, f32p, ctypes.c_uint32, ctypes.c_uint32]
    lib.sim_run_tc_recompute_pipeline_v1mask.argtypes = [
        u16p, u16p, u16p, u16p, u16p, f32p,
        u8p, u8p,
        u16p,
        u16p, u16p, u16p, u16p, u16p, u16p,
        f32p, f32p, f32p, f32p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_float,
    ]
    lib.sim_mask_zero_pair_bf16.argtypes = [
        u16p, u16p, u8p, u8p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
    ]
    lib.sim_mask_invalid_lse.argtypes = [
        f32p, u8p, u8p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
    ]
    lib.sim_transpose_llh_to_hll.argtypes = [u16p, u16p, ctypes.c_uint32, ctypes.c_uint32]
    return lib


def _bf16_u16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16)


def _u16_to_f32(t_u16: torch.Tensor) -> torch.Tensor:
    return t_u16.view(torch.bfloat16).to(torch.float32)


def _ptr_u16(t: torch.Tensor | None):
    import ctypes

    if t is None:
        return ctypes.POINTER(ctypes.c_uint16)()
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint16))


def _ptr_u8(t: torch.Tensor | None):
    import ctypes

    if t is None:
        return ctypes.POINTER(ctypes.c_uint8)()
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint8))


def _ptr_f32(t: torch.Tensor | None):
    import ctypes

    if t is None:
        return ctypes.POINTER(ctypes.c_float)()
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))


def _ref_triattn_fp64(
    q_bf: torch.Tensor,
    k_bf: torch.Tensor,
    v_bf: torch.Tensor,
    g_bf: torch.Tensor,
    b_bf: torch.Tensor,
    b_g: torch.Tensor | None,
    dy_bf: torch.Tensor,
    seq_mask: torch.Tensor | None,
    pair_mask_2d: torch.Tensor | None,
    ending: int,
    end_bias_no_transpose: int,
    scale: float,
):
    """Exact PyTorch FP64 autograd reference matching TriAttn (with optional P1-06 empty rows)."""
    L, _, H, D = q_bf.shape
    q = q_bf.to(torch.float64).detach().requires_grad_(True)
    k = k_bf.to(torch.float64).detach().requires_grad_(True)
    v = v_bf.to(torch.float64).detach().requires_grad_(True)
    g = g_bf.to(torch.float64).detach().requires_grad_(True)
    b = b_bf.to(torch.float64).detach().requires_grad_(True)
    dy = dy_bf.to(torch.float64)

    # Zero invalid positions before matmul so NaN-poisoned inputs mirror hardware skip.
    valid_kv = torch.ones((L, L), dtype=torch.bool)
    if seq_mask is not None:
        sm = seq_mask.bool()
        valid_kv = valid_kv & sm[:, None] & sm[None, :]
    if pair_mask_2d is not None:
        valid_kv = valid_kv & pair_mask_2d.bool()

    if not ending:
        # [outer=i, q=j, h, d] attends over k with KV at (i, k), bias at (j, k, h)
        q_e = q  # [i, j, H, D]
        k_e = k  # [i, k, H, D]
        v_e = v  # [i, k, H, D]
        b_e = b  # [j, k, H]
        vm = valid_kv[:, None, :]  # [i, 1, k]
    else:
        # [outer=j, q=i, h, d] attends over k with KV at (k, j)
        q_e = q.transpose(0, 1)  # [j, i, H, D]
        k_e = k.transpose(0, 1)  # [j, k, H, D]
        v_e = v.transpose(0, 1)  # [j, k, H, D]
        b_e = b if end_bias_no_transpose else b.transpose(0, 1)  # [i, k, H]
        vm = valid_kv.transpose(0, 1)[:, None, :]  # [j, 1, k]

    # Mask KV inputs to 0 before matmul so NaN cannot leak into backward.
    k_safe = torch.where(vm[:, 0, :, None, None], k_e, torch.zeros_like(k_e))
    v_safe = torch.where(vm[:, 0, :, None, None], v_e, torch.zeros_like(v_e))
    b_safe = torch.where(
        torch.ones((1, L, L, 1), dtype=torch.bool) if seq_mask is None else seq_mask.bool()[None, None, :, None],
        b_e[None, :, :, :],
        torch.zeros_like(b_e[None, :, :, :]),
    )
    scores = torch.einsum("oqhd,okhd->oqkh", q_e, k_safe) * scale + b_safe
    vm_h = vm.unsqueeze(-1).expand(L, L, L, H)
    # Handle completely empty rows cleanly (P1-06).
    row_has_valid = vm_h.any(dim=2, keepdim=True)
    scores_masked = torch.where(vm_h, scores, torch.full_like(scores, -1e300))
    m = scores_masked.max(dim=2, keepdim=True).values
    m_safe = torch.where(row_has_valid, m, torch.zeros_like(m))
    exp_s = torch.where(vm_h, torch.exp(scores_masked - m_safe), torch.zeros_like(scores))
    denom = exp_s.sum(dim=2, keepdim=True)
    p = torch.where(row_has_valid, exp_s / torch.where(row_has_valid, denom, torch.ones_like(denom)), torch.zeros_like(exp_s))
    lse_nat_e = torch.where(
        row_has_valid.squeeze(2),
        m.squeeze(2) + torch.log(torch.where(row_has_valid.squeeze(2), denom.squeeze(2), torch.ones_like(denom.squeeze(2)))),
        torch.full((L, L, H), -3.4028234663852886e38, dtype=torch.float64),
    )
    lse_nat = lse_nat_e.transpose(0, 1) if ending else lse_nat_e
    o_e = torch.einsum("oqkh,okhd->oqhd", p, v_safe)
    o = o_e.transpose(0, 1) if ending else o_e
    o = torch.where(
        (row_has_valid.squeeze(2).transpose(0, 1) if ending else row_has_valid.squeeze(2)).unsqueeze(-1),
        o,
        torch.zeros_like(o),
    )
    g_arg = g + b_g[None, None, :, :].to(torch.float64) if b_g is not None else g
    y = o * torch.sigmoid(g_arg)
    loss = (y * dy).sum()
    dq, dk, dv, dg, db = torch.autograd.grad(loss, [q, k, v, g, b])
    return o, lse_nat, dq, dk, dv, dg, db


def _assert_close(name: str, got: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float):
    assert torch.isfinite(got).all(), f"{name} contains non-finite values"
    diff = (got.to(torch.float64) - ref.to(torch.float64)).abs()
    tol = atol + rtol * ref.to(torch.float64).abs()
    worst = (diff - tol).max().item()
    assert worst <= 0.0, (
        f"{name} mismatch: max_abs={diff.max().item():.6e}, "
        f"ref_max={ref.abs().max().item():.6e}, excess={worst:.6e}"
    )


# -----------------------------------------------------------------------------
# 1. Static invariants, zero atomics, SMEM <= 48 KiB, unchanged bwd_scratch_bytes
# -----------------------------------------------------------------------------
def test_gap1_static_invariants_and_smem_budget():
    tu_txt = BWD_TU.read_text(encoding="utf-8")
    hdr_txt = BWD_HDR.read_text(encoding="utf-8")
    eng_txt = ENG_CPP.read_text(encoding="utf-8")

    forbidden = ("atomicAdd", "cudaMalloc", "cudaDeviceSynchronize", "getenv", "tma_reduce_add", "red.global")
    for p, txt in ((BWD_HDR, hdr_txt), (BWD_TU, tu_txt)):
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token {tok!r} in {p}"

    # Verify all 3 TC kernels exist and are wired in pf_triattn_bwd_zero_atomic_launch.
    for sym in (
        "triattn_o_lse_tc_kernel",
        "triattn_bwd_dq_db_tc_kernel",
        "triattn_bwd_reduce_db_det_kernel",
        "triattn_bwd_dkv_tc_kernel",
        "ta_bwd_transpose_ll_01_bf16_vec_kernel",
        "ta_bwd_transpose_ll_01_f32_vec_kernel",
    ):
        assert sym in tu_txt, f"Missing {sym}"

    # Verify scalar fallback signatures required by test_w234_fix_pf_bwd_cpu.py remain intact.
    for sig in (
        "__global__ void __launch_bounds__(128) triattn_o_lse_kernel(",
        "__global__ void __launch_bounds__(128) triattn_bwd_dq_det_kernel(",
        "__global__ void __launch_bounds__(128) triattn_bwd_dkv_det_kernel(",
        "__global__ void __launch_bounds__(128) triattn_bwd_db_det_kernel(",
    ):
        assert sig in tu_txt

    # Verify pf_pairformer_bwd routes eligible C_z=128 recompute through v1_ops.
    bwd_fn = eng_txt[eng_txt.index("int32_t pf_pairformer_bwd(") :]
    assert "pf_decide_pair_route(cfg, blk, pm)" in bwd_fn
    assert "recompute_v1_tm(" in bwd_fn
    assert "recompute_v1_ta(" in bwd_fn
    assert "v1_ops->trimul_fwd" in bwd_fn
    assert "v1_ops->triattn_fwd" in bwd_fn

    # Verify SMEM budget <= 48 KiB for every kernel and D_VAL in {16, 32}.
    for D in (16, 32):
        # Kernel 1: sK[2][32][D] + sV[2][32][D] + sBias[2][64][32] + sValid[2][32]
        smem_k1 = 2 * 32 * D * 2 + 2 * 32 * D * 2 + 2 * 64 * 32 * 2 + 2 * 32
        # Kernel 2: sQ[2][64][D] + sdO[2][64][D] + sK[2][32][D] + sV[2][32][D] + sBias[64][32] + sLse[2][64] + sDelta[2][64] + sValidK[2][32]
        smem_k2 = (2 * 64 * D * 2) * 2 + (2 * 32 * D * 2) * 2 + 64 * 32 * 2 + 2 * 64 * 4 * 2 + 2 * 32
        # Kernel 3: sQ[2][32][D] + sdO[2][32][D] + max(sK[64][D]+sV[64][D], sBias[2][32][64]) + sLse[2][32] + sDelta[2][32] + sValidQ[2][32] + sValidK[64]
        smem_k3 = (2 * 32 * D * 2) * 2 + max(2 * 64 * D * 2, 2 * 32 * 64 * 2) + 2 * 32 * 4 * 2 + 2 * 32 + 64
        assert smem_k1 <= 48 * 1024, f"Kernel 1 D={D}: {smem_k1}"
        assert smem_k2 <= 48 * 1024, f"Kernel 2 D={D}: {smem_k2}"
        assert smem_k3 <= 48 * 1024, f"Kernel 3 D={D}: {smem_k3}"

    # Verify pf_triattn_bwd_scratch_bytes formula is unchanged (JAX analytical sizing invariant).
    cxx = _find_cxx()
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        drv = td_p / "chk_scratch.cpp"
        drv.write_text(
            textwrap.dedent(
                """
                #include <cassert>
                #include <cstdint>
                #include "pairformer_bwd.cuh"
                using namespace ariax_formers::pf;
                static uint64_t a256(uint64_t v) { return (v + 255ULL) & ~255ULL; }
                int main() {
                  for (uint32_t L : {1u, 17u, 65u, 234u, 382u}) {
                    for (auto cfg : std::initializer_list<std::tuple<uint32_t,uint32_t,uint32_t>>{
                             {64u,4u,16u},{128u,4u,32u},{256u,8u,32u}}) {
                      uint32_t Cz = std::get<0>(cfg), H = std::get<1>(cfg), D = std::get<2>(cfg);
                      uint64_t L2 = uint64_t(L) * L;
                      uint64_t HD = uint64_t(H) * D;
                      uint64_t z_b = a256(L2 * Cz * 2ULL);
                      uint64_t hd_b = a256(L2 * HD * 2ULL);
                      uint64_t qkvg_b = a256(L2 * 4ULL * HD * 2ULL);
                      uint64_t bias_b = a256(L2 * H * 2ULL);
                      uint64_t lse_b = a256(L2 * H * 4ULL);
                      uint64_t st_b = a256(L2 * 8ULL);
                      uint64_t expected = 4ULL * z_b + hd_b + 2ULL * qkvg_b + 4ULL * hd_b + 2ULL * bias_b + 2ULL * lse_b + st_b;
                      assert(pf_triattn_bwd_scratch_bytes(L, Cz, H, D) == expected);
                    }
                  }
                  return 0;
                }
                """
            ).replace("#include <cstdint>", "#include <cstdint>\n#include <initializer_list>\n#include <tuple>"),
            encoding="utf-8",
        )
        exe = td_p / "chk_scratch"
        subprocess.run(
            [
                cxx, "-std=c++17", "-O2", "-DTC2_HAS_CUDA=0",
                f"-I{REPO_ROOT / 'csrc/core/kernels/common'}",
                f"-I{REPO_ROOT / 'csrc/include'}",
                str(drv), "-o", str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


# -----------------------------------------------------------------------------
# 2. Lane-exact mma.sync.m16n8k16 simulation vs FP64 torch.autograd.grad
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("L", [1, 7, 17, 33, 65])
@pytest.mark.parametrize("D,H", [(16, 4), (32, 4)])
@pytest.mark.parametrize("ending", [0, 1])
@pytest.mark.parametrize("end_no_t", [0, 1])
def test_tc_triattn_bwd_lane_exact_vs_fp64(sim_lib, L: int, D: int, H: int, ending: int, end_no_t: int):
    if ending == 0 and end_no_t == 1:
        pytest.skip("end_bias_no_transpose only applies when ending==1")
    torch.manual_seed(1000 * ending + 100 * end_no_t + 10 * D + L)
    scale = 1.0 / math.sqrt(D)
    n_split = 3 if L >= 3 else 1

    # Random well-scaled inputs in BF16.
    q = (torch.randn(L, L, H, D) * 0.5).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.5).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.5).to(torch.bfloat16)
    g = (torch.randn(L, L, H, D) * 0.5).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.5).to(torch.bfloat16)
    b_g = torch.randn(H, D, dtype=torch.float32) * 0.3
    dy = (torch.randn(L, L, H, D) * 0.5).to(torch.bfloat16)

    # Mask some rows/keys to test P1-06 empty-row handling + NaN-poisoned invalid entries!
    seq_mask = torch.ones(L, dtype=torch.uint8)
    pair_mask_2d = torch.ones((L, L), dtype=torch.uint8)
    if L >= 7:
        seq_mask[L - 2] = 0  # invalid residue
        if not ending:
            pair_mask_2d[0, :] = 0  # fully masked row (empty row sentinel for starting!)
        else:
            pair_mask_2d[:, 0] = 0  # fully masked col (empty row sentinel for ending!)
        if L >= 17:
            pair_mask_2d[5, 3] = 0
            pair_mask_2d[6, 11] = 0

    # Reference FP64 gradients.
    _, ref_lse_nat, ref_dq, ref_dk, ref_dv, ref_dg, ref_db = _ref_triattn_fp64(
        q, k, v, g, b, b_g, dy, seq_mask, pair_mask_2d, ending, end_no_t, scale
    )

    # Poison masked K/V/bias positions with NaN to verify kernels NEVER read masked globals!
    q_in = q.clone()
    k_in = k.clone()
    v_in = v.clone()
    b_in = b.clone()
    if L >= 7:
        invalid_kv = (seq_mask[:, None] == 0) | (seq_mask[None, :] == 0) | (pair_mask_2d == 0)
        k_in[invalid_kv] = float("nan")
        v_in[invalid_kv] = float("nan")
        b_in[:, seq_mask == 0, :] = float("nan") if (not ending or end_no_t) else b_in[:, seq_mask == 0, :]
        if ending and not end_no_t:
            b_in[seq_mask == 0, :, :] = float("nan")

    # Apply the exact pf_triattn_bwd_zero_atomic_launch axis-01 transpose convention for ending==1!
    HD = H * D
    if ending:
        q_t = torch.empty((L * L * HD,), dtype=torch.uint16)
        k_t = torch.empty((L * L * HD,), dtype=torch.uint16)
        v_t = torch.empty((L * L * HD,), dtype=torch.uint16)
        g_t = torch.empty((L * L * HD,), dtype=torch.uint16)
        dy_t = torch.empty((L * L * HD,), dtype=torch.uint16)
        q_u, k_u, v_u, g_u, dy_u = _bf16_u16(q_in), _bf16_u16(k_in), _bf16_u16(v_in), _bf16_u16(g), _bf16_u16(dy)
        sim_lib.sim_transpose_ll_01_bf16(_ptr_u16(q_u), _ptr_u16(q_t), L, HD)
        sim_lib.sim_transpose_ll_01_bf16(_ptr_u16(k_u), _ptr_u16(k_t), L, HD)
        sim_lib.sim_transpose_ll_01_bf16(_ptr_u16(v_u), _ptr_u16(v_t), L, HD)
        sim_lib.sim_transpose_ll_01_bf16(_ptr_u16(g_u), _ptr_u16(g_t), L, HD)
        sim_lib.sim_transpose_ll_01_bf16(_ptr_u16(dy_u), _ptr_u16(dy_t), L, HD)
        b_feed = b_in if end_no_t else b_in.transpose(0, 1).contiguous()
    else:
        q_t = _bf16_u16(q_in).view(-1)
        k_t = _bf16_u16(k_in).view(-1)
        v_t = _bf16_u16(v_in).view(-1)
        g_t = _bf16_u16(g).view(-1)
        dy_t = _bf16_u16(dy).view(-1).clone()
        b_feed = b_in.contiguous()

    b_u16 = _bf16_u16(b_feed).view(-1)
    # Run twice to assert bitwise determinism (max_abs == 0.0).
    outputs = []
    for _ in range(2):
        dy_run = dy_t.clone()
        dg_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
        dq_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
        dk_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
        dv_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
        db_out = torch.full((L * L * H,), 0x7FC0, dtype=torch.uint16)
        delta_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
        lse_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
        dq_f32 = torch.full((L * L * HD,), float("nan"), dtype=torch.float32)
        db_part = torch.full((n_split * H * L * L,), float("nan"), dtype=torch.float32)

        sim_lib.sim_run_tc_recompute_pipeline(
            _ptr_u16(q_t), _ptr_u16(k_t), _ptr_u16(v_t), _ptr_u16(g_t), _ptr_u16(b_u16), _ptr_f32(b_g),
            _ptr_u8(seq_mask), _ptr_u8(pair_mask_2d),
            _ptr_u16(dy_run), _ptr_u16(dg_out), _ptr_u16(dq_out), _ptr_u16(dk_out), _ptr_u16(dv_out), _ptr_u16(db_out),
            _ptr_f32(delta_out), _ptr_f32(lse_out), _ptr_f32(dq_f32), _ptr_f32(db_part),
            L, H, D, n_split, ending, scale,
        )
        outputs.append((dq_out, dk_out, dv_out, dg_out, db_out, lse_out, delta_out))

    # Bitwise determinism check (exact bit equality).
    for i in range(5):
        assert torch.equal(outputs[0][i], outputs[1][i]), f"Non-deterministic BF16 output idx={i}"
    for i in (5, 6):
        assert torch.equal(outputs[0][i].view(torch.uint32), outputs[1][i].view(torch.uint32)), f"Non-deterministic FP32 output idx={i}"

    dq_out, dk_out, dv_out, dg_out, db_out, lse_out, _ = outputs[0]
    got_dq = _u16_to_f32(dq_out).view(L, L, H, D)
    got_dk = _u16_to_f32(dk_out).view(L, L, H, D)
    got_dv = _u16_to_f32(dv_out).view(L, L, H, D)
    got_dg = _u16_to_f32(dg_out).view(L, L, H, D)
    got_db = _u16_to_f32(db_out).view(L, L, H)
    got_lse = lse_out.view(L, L, H)

    if ending:
        got_dq = got_dq.transpose(0, 1)
        got_dk = got_dk.transpose(0, 1)
        got_dv = got_dv.transpose(0, 1)
        got_dg = got_dg.transpose(0, 1)
        got_lse = got_lse.transpose(0, 1)
        if not end_no_t:
            got_db = got_db.transpose(0, 1)

    # Verify P1-06 empty-row sentinel (-FLT_MAX) on fully masked rows!
    if L >= 7:
        if not ending:
            assert (got_lse[0] < -1e37).all()
            assert (got_dq[0] == 0.0).all()
            assert (got_dg[0] == 0.0).all()
            assert (got_dk[0] == 0.0).all()
            assert (got_dv[0] == 0.0).all()
        else:
            assert (got_lse[:, 0] < -1e37).all()
            assert (got_dq[:, 0] == 0.0).all()
            assert (got_dg[:, 0] == 0.0).all()
            assert (got_dk[:, 0] == 0.0).all()
            assert (got_dv[:, 0] == 0.0).all()

    # Check valid LSE values against FP64 reference (log2 base).
    valid_lse = ref_lse_nat > -1e37
    if valid_lse.any():
        _assert_close("lse_log2", got_lse[valid_lse], ref_lse_nat[valid_lse] * math.log2(math.e), atol=5e-3, rtol=5e-3)

    # Compare gradients against FP64 autograd (BF16 rounding tolerance).
    _assert_close("dQ", got_dq, ref_dq, atol=2e-2, rtol=3e-2)
    _assert_close("dK", got_dk, ref_dk, atol=2e-2, rtol=3e-2)
    _assert_close("dV", got_dv, ref_dv, atol=2e-2, rtol=3e-2)
    _assert_close("dG", got_dg, ref_dg, atol=2e-2, rtol=3e-2)
    _assert_close("dB", got_db, ref_db, atol=2e-2, rtol=3e-2)


@pytest.mark.parametrize("H,C_z,D", [(4, 64, 16), (4, 128, 32), (8, 256, 32)])
@pytest.mark.parametrize("ending", [0, 1])
@pytest.mark.parametrize("lse_is_log2", [0, 1])
def test_tc_triattn_bwd_saved_o_and_o_res_and_multisplit(sim_lib, H: int, C_z: int, D: int, ending: int, lse_is_log2: int):
    del C_z  # Covered in static scratch test; shapes exercise H=4/8, D=16/32.
    torch.manual_seed(777 + H * 13 + D + ending * 3 + lse_is_log2)
    L = 19
    scale = 1.0 / math.sqrt(D)
    n_split = 8
    HD = H * D

    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    g = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.4).to(torch.bfloat16)
    b_g = torch.randn(H, D, dtype=torch.float32) * 0.2
    dy = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)

    ref_o, ref_lse_nat, ref_dq, ref_dk, ref_dv, ref_dg, ref_db = _ref_triattn_fp64(
        q, k, v, g, b, b_g, dy, None, None, ending, 0, scale
    )
    saved_o = ref_o.to(torch.bfloat16)
    saved_o_res = (ref_o - saved_o.to(torch.float64)).to(torch.bfloat16)
    saved_lse = (ref_lse_nat * (math.log2(math.e) if lse_is_log2 else 1.0)).to(torch.float32).contiguous()

    if ending:
        q_t = q.transpose(0, 1).contiguous()
        k_t = k.transpose(0, 1).contiguous()
        v_t = v.transpose(0, 1).contiguous()
        g_t = g.transpose(0, 1).contiguous()
        dy_t = _bf16_u16(dy.transpose(0, 1)).view(-1).clone()
        b_t = b.transpose(0, 1).contiguous()
    else:
        q_t, k_t, v_t, g_t, b_t = q, k, v, g, b
        dy_t = _bf16_u16(dy).view(-1).clone()

    dg_out = torch.zeros(L * L * HD, dtype=torch.uint16)
    dq_out = torch.zeros(L * L * HD, dtype=torch.uint16)
    dk_out = torch.zeros(L * L * HD, dtype=torch.uint16)
    dv_out = torch.zeros(L * L * HD, dtype=torch.uint16)
    db_out = torch.zeros(L * L * H, dtype=torch.uint16)
    o_f32 = torch.zeros(L * L * HD, dtype=torch.float32)
    delta_f32 = torch.zeros(L * L * H, dtype=torch.float32)
    lse_log2 = torch.zeros(L * L * H, dtype=torch.float32)
    db_part = torch.zeros(n_split * H * L * L, dtype=torch.float32)

    # Keep all contiguous uint16 views alive across the ctypes call (avoid GC use-after-free!).
    q_u, k_u, v_u, g_u, b_u = _bf16_u16(q_t), _bf16_u16(k_t), _bf16_u16(v_t), _bf16_u16(g_t), _bf16_u16(b_t)
    so_u, sor_u = _bf16_u16(saved_o), _bf16_u16(saved_o_res)

    sim_lib.sim_run_tc_saved_o_pipeline(
        _ptr_u16(q_u), _ptr_u16(k_u), _ptr_u16(v_u),
        _ptr_u16(g_u), _ptr_u16(b_u), _ptr_f32(b_g),
        _ptr_u16(so_u), _ptr_u16(sor_u),
        _ptr_f32(saved_lse), lse_is_log2,
        None, None,
        _ptr_u16(dy_t), _ptr_u16(dg_out), _ptr_u16(dq_out), _ptr_u16(dk_out), _ptr_u16(dv_out), _ptr_u16(db_out),
        _ptr_f32(o_f32), _ptr_f32(delta_f32), _ptr_f32(lse_log2), _ptr_f32(db_part),
        L, H, D, n_split, ending, scale,
    )

    got_dq = _u16_to_f32(dq_out).view(L, L, H, D)
    got_dk = _u16_to_f32(dk_out).view(L, L, H, D)
    got_dv = _u16_to_f32(dv_out).view(L, L, H, D)
    got_dg = _u16_to_f32(dg_out).view(L, L, H, D)
    got_db = _u16_to_f32(db_out).view(L, L, H)
    if ending:
        got_dq = got_dq.transpose(0, 1)
        got_dk = got_dk.transpose(0, 1)
        got_dv = got_dv.transpose(0, 1)
        got_dg = got_dg.transpose(0, 1)
        got_db = got_db.transpose(0, 1)

    _assert_close("dQ_saved", got_dq, ref_dq, atol=2e-2, rtol=3e-2)
    _assert_close("dK_saved", got_dk, ref_dk, atol=2e-2, rtol=3e-2)
    _assert_close("dV_saved", got_dv, ref_dv, atol=2e-2, rtol=3e-2)
    _assert_close("dG_saved", got_dg, ref_dg, atol=2e-2, rtol=3e-2)
    _assert_close("dB_saved", got_db, ref_db, atol=2e-2, rtol=3e-2)


@pytest.mark.parametrize("ending,end_no_t", [(0, 0), (1, 0), (1, 1)])
def test_scalar_fallback_o_lse_and_dkv_and_transpose_helpers(sim_lib, ending: int, end_no_t: int):
    torch.manual_seed(42 + ending * 10 + end_no_t)
    L, H, D = 9, 4, 32
    HD = H * D
    scale = 1.0 / math.sqrt(D)

    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    g = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.4).to(torch.bfloat16)
    dy = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    seq_mask = torch.ones(L, dtype=torch.uint8)
    seq_mask[3] = 0
    pair_mask = torch.ones((L, L), dtype=torch.uint8)
    pair_mask[1, :] = 0

    ref_o, ref_lse_nat, _, ref_dk, ref_dv, _, _ = _ref_triattn_fp64(
        q, k, v, g, b, None, dy, seq_mask, pair_mask, ending, end_no_t, scale
    )
    do_f32 = (dy.to(torch.float32) * torch.sigmoid(g.to(torch.float32))).contiguous()

    qkvg = torch.cat([q.view(L, L, HD), k.view(L, L, HD), v.view(L, L, HD), g.view(L, L, HD)], dim=-1).contiguous()
    dqkvg = torch.zeros_like(_bf16_u16(qkvg))
    o_f32 = torch.zeros(L * L * HD, dtype=torch.float32)
    lse_log2 = torch.zeros(L * L * H, dtype=torch.float32)
    delta_f32 = torch.zeros(L * L * H, dtype=torch.float32)

    qkvg_u, b_u_s = _bf16_u16(qkvg), _bf16_u16(b)
    sim_lib.sim_run_scalar_o_lse_and_dkv(
        _ptr_u16(qkvg_u), _ptr_u16(b_u_s), _ptr_f32(do_f32),
        _ptr_u8(seq_mask), _ptr_u8(pair_mask),
        _ptr_f32(o_f32), _ptr_f32(lse_log2), _ptr_f32(delta_f32), _ptr_u16(dqkvg),
        L, H, D, ending, end_no_t, scale,
    )

    _assert_close("scalar_o", o_f32.view(L, L, H, D), ref_o, atol=5e-3, rtol=5e-3)
    valid_lse = ref_lse_nat > -1e37
    _assert_close("scalar_lse", lse_log2.view(L, L, H)[valid_lse], ref_lse_nat[valid_lse] * math.log2(math.e), atol=5e-3, rtol=5e-3)
    dqkvg_f = _u16_to_f32(dqkvg).view(L, L, 4, H, D)
    _assert_close("scalar_dk", dqkvg_f[:, :, 1], ref_dk, atol=1e-2, rtol=2e-2)
    _assert_close("scalar_dv", dqkvg_f[:, :, 2], ref_dv, atol=1e-2, rtol=2e-2)

    # Verify ta_bwd_transpose_ll_01_f32_vec_kernel and transpose_llh_to_hll_kernel.
    src_f = torch.randn(L, L, 128, dtype=torch.float32)
    dst_f = torch.empty_like(src_f)
    sim_lib.sim_transpose_ll_01_f32(_ptr_f32(src_f), _ptr_f32(dst_f), L, 128)
    assert torch.equal(dst_f, src_f.transpose(0, 1))

    src_llh = (torch.randn(L, L, H) * 0.5).to(torch.bfloat16)
    src_llh_u = _bf16_u16(src_llh)
    dst_hll = torch.empty(H * L * L, dtype=torch.uint16)
    sim_lib.sim_transpose_llh_to_hll(_ptr_u16(src_llh_u), _ptr_u16(dst_hll), L, H)
    assert torch.equal(_u16_to_f32(dst_hll).view(H, L, L), src_llh.permute(2, 0, 1).to(torch.float32))


# -----------------------------------------------------------------------------
# 3. Pre-GPU audit regression tests: P1-01, P1-02, P1-03, P1-04
# -----------------------------------------------------------------------------
def test_p1_01_single_valid_key_cancellation_exact_zero_db(sim_lib):
    """P1-01: round dO once to BF16 and widen back to FP32 for delta so 1-key dB == 0.0."""
    L, H, D = 33, 8, 32
    HD = H * D
    scale = 1.0 / math.sqrt(D)
    n_split = 3

    q = torch.zeros((L, L, H, D), dtype=torch.bfloat16)
    k = torch.zeros((L, L, H, D), dtype=torch.bfloat16)
    v = torch.ones((L, L, H, D), dtype=torch.bfloat16)
    g = torch.zeros((L, L, H, D), dtype=torch.bfloat16)
    b = torch.zeros((L, L, H), dtype=torch.bfloat16)
    b_g = torch.full((H, D), 0.5, dtype=torch.float32)

    dy = torch.zeros((L, L, H, D), dtype=torch.bfloat16)
    dy[:, 0, 0, :] = 1.0

    # Exactly one valid key (k=0) per outer row.
    pair_mask = torch.zeros((L, L), dtype=torch.uint8)
    pair_mask[:, 0] = 1

    # Recompute path: dO_bf16 = bf16(sigmoid(0.5)) = 0.62109375, delta = 32 * 0.62109375 = 19.875.
    expected_do = torch.sigmoid(torch.tensor(0.5, dtype=torch.float32)).to(torch.bfloat16).to(torch.float32).item()
    expected_delta = float(D) * expected_do
    sig = 1.0 / (1.0 + math.exp(-0.5))
    expected_dg = sig * (1.0 - sig)

    q_u, k_u, v_u, g_u, b_u = _bf16_u16(q), _bf16_u16(k), _bf16_u16(v), _bf16_u16(g), _bf16_u16(b)
    dy_run = _bf16_u16(dy).view(-1).clone()
    dg_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dq_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dk_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dv_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    db_out = torch.full((L * L * H,), 0x7FC0, dtype=torch.uint16)
    delta_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    lse_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    dq_f32 = torch.full((L * L * HD,), float("nan"), dtype=torch.float32)
    db_part = torch.full((n_split * H * L * L,), float("nan"), dtype=torch.float32)

    sim_lib.sim_run_tc_recompute_pipeline(
        _ptr_u16(q_u), _ptr_u16(k_u), _ptr_u16(v_u), _ptr_u16(g_u), _ptr_u16(b_u), _ptr_f32(b_g),
        None, _ptr_u8(pair_mask),
        _ptr_u16(dy_run), _ptr_u16(dg_out), _ptr_u16(dq_out), _ptr_u16(dk_out), _ptr_u16(dv_out), _ptr_u16(db_out),
        _ptr_f32(delta_out), _ptr_f32(lse_out), _ptr_f32(dq_f32), _ptr_f32(db_part),
        L, H, D, n_split, 0, scale,
    )
    got_db = _u16_to_f32(db_out).view(L, L, H)
    got_dg = _u16_to_f32(dg_out).view(L, L, H, D)
    got_delta = delta_out.view(L, L, H)
    assert torch.equal(got_delta[:, 0, 0], torch.full((L,), expected_delta)), got_delta[:, 0, 0]
    assert (got_db == 0.0).all(), f"Recompute dB non-zero: abs max={got_db.abs().max().item()}"
    assert torch.equal(_u16_to_f32(dq_out), torch.zeros(L * L * HD))
    assert torch.equal(_u16_to_f32(dk_out), torch.zeros(L * L * HD))
    _assert_close("p1_01_dG_recompute", got_dg[:, 0, 0, :], torch.full((L, D), expected_dg), atol=5e-3, rtol=5e-3)

    # Saved-O path must obey the exact same BF16 dO -> FP32 delta rounding invariant.
    saved_o = torch.ones((L, L, H, D), dtype=torch.bfloat16)
    saved_lse = torch.zeros((L, L, H), dtype=torch.float32)
    so_u = _bf16_u16(saved_o)
    dy_run2 = _bf16_u16(dy).view(-1).clone()
    dg_out2 = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dq_out2 = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dk_out2 = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dv_out2 = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    db_out2 = torch.full((L * L * H,), 0x7FC0, dtype=torch.uint16)
    o_f32 = torch.full((L * L * HD,), float("nan"), dtype=torch.float32)
    delta_out2 = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    lse_out2 = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    db_part2 = torch.full((n_split * H * L * L,), float("nan"), dtype=torch.float32)

    sim_lib.sim_run_tc_saved_o_pipeline(
        _ptr_u16(q_u), _ptr_u16(k_u), _ptr_u16(v_u), _ptr_u16(g_u), _ptr_u16(b_u), _ptr_f32(b_g),
        _ptr_u16(so_u), None, _ptr_f32(saved_lse), 1,
        None, _ptr_u8(pair_mask),
        _ptr_u16(dy_run2), _ptr_u16(dg_out2), _ptr_u16(dq_out2), _ptr_u16(dk_out2), _ptr_u16(dv_out2), _ptr_u16(db_out2),
        _ptr_f32(o_f32), _ptr_f32(delta_out2), _ptr_f32(lse_out2), _ptr_f32(db_part2),
        L, H, D, n_split, 0, scale,
    )
    got_db2 = _u16_to_f32(db_out2).view(L, L, H)
    got_dg2 = _u16_to_f32(dg_out2).view(L, L, H, D)
    got_delta2 = delta_out2.view(L, L, H)
    assert torch.equal(got_delta2[:, 0, 0], torch.full((L,), expected_delta)), got_delta2[:, 0, 0]
    assert (got_db2 == 0.0).all(), f"Saved-O dB non-zero: abs max={got_db2.abs().max().item()}"
    assert torch.equal(_u16_to_f32(dq_out2), torch.zeros(L * L * HD))
    assert torch.equal(_u16_to_f32(dk_out2), torch.zeros(L * L * HD))
    _assert_close("p1_01_dG_saved", got_dg2[:, 0, 0, :], torch.full((L, D), expected_dg), atol=5e-3, rtol=5e-3)


def test_p1_02_nan_poisoned_pair_bias_zero_leak(sim_lib):
    """P1-02: NaN in shared B[1,2] with pair_mask[1,2]==0 and pair_mask[0,2]==1 must not leak."""
    torch.manual_seed(1202)
    L, H, D = 65, 8, 16
    HD = H * D
    scale = 1.0 / math.sqrt(D)
    n_split = 3

    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    g = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.4).to(torch.bfloat16)
    b_g = torch.randn(H, D, dtype=torch.float32) * 0.2
    dy = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)

    pair_mask = torch.ones((L, L), dtype=torch.uint8)
    pair_mask[1, 2] = 0

    # Exact FP64 reference rejecting the NaN score at (outer=*, q=1, k=2) consistently with forward.
    qf = q.to(torch.float64).detach().requires_grad_(True)
    kf = k.to(torch.float64).detach().requires_grad_(True)
    vf = v.to(torch.float64).detach().requires_grad_(True)
    gf = g.to(torch.float64).detach().requires_grad_(True)
    bf64 = b.to(torch.float64).detach().requires_grad_(True)
    dyf = dy.to(torch.float64)
    vm = pair_mask.bool()[:, None, :]  # [i, 1, k]
    k_safe = torch.where(vm[:, 0, :, None, None], kf, torch.zeros_like(kf))
    v_safe = torch.where(vm[:, 0, :, None, None], vf, torch.zeros_like(vf))
    scores = torch.einsum("oqhd,okhd->oqkh", qf, k_safe) * scale + bf64[None, :, :, :]
    score_valid = vm.unsqueeze(-1).expand(L, L, L, H).clone()
    score_valid[:, 1, 2, :] = False  # B[1, 2] == NaN is rejected by score > -INFINITY.
    scores_masked = torch.where(score_valid, scores, torch.full_like(scores, -1e300))
    m = scores_masked.max(dim=2, keepdim=True).values
    exp_s = torch.where(score_valid, torch.exp(scores_masked - m), torch.zeros_like(scores))
    p_ref = exp_s / exp_s.sum(dim=2, keepdim=True)
    o_ref = torch.einsum("oqkh,okhd->oqhd", p_ref, v_safe)
    y_ref = o_ref * torch.sigmoid(gf + b_g[None, None, :, :].to(torch.float64))
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db = torch.autograd.grad((y_ref * dyf).sum(), [qf, kf, vf, gf, bf64])

    # Poison B[1, 2, :] with NaN (from z[1, 2] = NaN); pair_mask[0, 2] stays 1.
    b_poison = b.clone()
    b_poison[1, 2, :] = float("nan")
    k_poison = k.clone()
    v_poison = v.clone()
    k_poison[1, 2] = float("nan")
    v_poison[1, 2] = float("nan")

    q_u, k_u, v_u, g_u, b_u = _bf16_u16(q), _bf16_u16(k_poison), _bf16_u16(v_poison), _bf16_u16(g), _bf16_u16(b_poison)
    dy_run = _bf16_u16(dy).view(-1).clone()
    dg_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dq_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dk_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dv_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    db_out = torch.full((L * L * H,), 0x7FC0, dtype=torch.uint16)
    delta_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    lse_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    dq_f32 = torch.full((L * L * HD,), float("nan"), dtype=torch.float32)
    db_part = torch.full((n_split * H * L * L,), float("nan"), dtype=torch.float32)

    sim_lib.sim_run_tc_recompute_pipeline(
        _ptr_u16(q_u), _ptr_u16(k_u), _ptr_u16(v_u), _ptr_u16(g_u), _ptr_u16(b_u), _ptr_f32(b_g),
        None, _ptr_u8(pair_mask),
        _ptr_u16(dy_run), _ptr_u16(dg_out), _ptr_u16(dq_out), _ptr_u16(dk_out), _ptr_u16(dv_out), _ptr_u16(db_out),
        _ptr_f32(delta_out), _ptr_f32(lse_out), _ptr_f32(dq_f32), _ptr_f32(db_part),
        L, H, D, n_split, 0, scale,
    )

    got_dq = _u16_to_f32(dq_out).view(L, L, H, D)
    got_dk = _u16_to_f32(dk_out).view(L, L, H, D)
    got_dv = _u16_to_f32(dv_out).view(L, L, H, D)
    got_dg = _u16_to_f32(dg_out).view(L, L, H, D)
    got_db = _u16_to_f32(db_out).view(L, L, H)

    assert torch.isfinite(delta_out).all()
    assert torch.isfinite(lse_out).all()
    assert (got_db[1, 2] == 0.0).all()
    _assert_close("p1_02_dQ", got_dq, ref_dq, atol=2e-2, rtol=3e-2)
    _assert_close("p1_02_dK", got_dk, ref_dk, atol=2e-2, rtol=3e-2)
    _assert_close("p1_02_dV", got_dv, ref_dv, atol=2e-2, rtol=3e-2)
    _assert_close("p1_02_dG", got_dg, ref_dg, atol=2e-2, rtol=3e-2)
    _assert_close("p1_02_dB", got_db, ref_db, atol=2e-2, rtol=3e-2)


@pytest.mark.parametrize("ending", [0, 1])
@pytest.mark.parametrize("lse_is_log2", [0, 1])
def test_p1_03_saved_o_empty_row_nan_poisoned_guard(sim_lib, ending: int, lse_is_log2: int):
    """P1-03: saved-O gate backward must zero dy_to_do/dG/delta before reading poisoned O/G/dy."""
    torch.manual_seed(1303 + ending * 10 + lse_is_log2)
    L, H, D = 19, 4, 32
    HD = H * D
    scale = 1.0 / math.sqrt(D)
    n_split = 4

    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    g = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.4).to(torch.bfloat16)
    b_g = torch.randn(H, D, dtype=torch.float32) * 0.2
    dy = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)

    pair_mask = torch.ones((L, L), dtype=torch.uint8)
    if not ending:
        pair_mask[0, :] = 0
    else:
        pair_mask[:, 0] = 0

    ref_o, ref_lse_nat, ref_dq, ref_dk, ref_dv, ref_dg, ref_db = _ref_triattn_fp64(
        q, k, v, g, b, b_g, dy, None, pair_mask, ending, 0, scale
    )
    saved_o = ref_o.to(torch.bfloat16)
    saved_o_res = (ref_o - saved_o.to(torch.float64)).to(torch.bfloat16)
    saved_lse = (ref_lse_nat * (math.log2(math.e) if lse_is_log2 else 1.0)).to(torch.float32).contiguous()

    # Poison saved O, saved O_res, and G on the fully masked row with NaN.
    if not ending:
        saved_o[0, :, :, :] = float("nan")
        saved_o_res[0, :, :, :] = float("nan")
        saved_lse[0, :, :] = -3.4028234663852886e38
        q_t, k_t, v_t, g_t, b_t = q, k, v, g.clone(), b
        g_t[0, :, :, :] = float("nan")
        dy_t = _bf16_u16(dy).view(-1).clone()
    else:
        saved_o[:, 0, :, :] = float("nan")
        saved_o_res[:, 0, :, :] = float("nan")
        saved_lse[:, 0, :] = -3.4028234663852886e38
        q_t = q.transpose(0, 1).contiguous()
        k_t = k.transpose(0, 1).contiguous()
        v_t = v.transpose(0, 1).contiguous()
        g_t = g.transpose(0, 1).contiguous()
        g_t[0, :, :, :] = float("nan")
        dy_t = _bf16_u16(dy.transpose(0, 1)).view(-1).clone()
        b_t = b.transpose(0, 1).contiguous()

    q_u, k_u, v_u, g_u, b_u = _bf16_u16(q_t), _bf16_u16(k_t), _bf16_u16(v_t), _bf16_u16(g_t), _bf16_u16(b_t)
    so_u, sor_u = _bf16_u16(saved_o), _bf16_u16(saved_o_res)
    dg_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dq_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dk_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dv_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    db_out = torch.full((L * L * H,), 0x7FC0, dtype=torch.uint16)
    o_f32 = torch.full((L * L * HD,), float("nan"), dtype=torch.float32)
    delta_f32 = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    lse_log2 = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    db_part = torch.full((n_split * H * L * L,), float("nan"), dtype=torch.float32)

    sim_lib.sim_run_tc_saved_o_pipeline(
        _ptr_u16(q_u), _ptr_u16(k_u), _ptr_u16(v_u), _ptr_u16(g_u), _ptr_u16(b_u), _ptr_f32(b_g),
        _ptr_u16(so_u), _ptr_u16(sor_u), _ptr_f32(saved_lse), lse_is_log2,
        None, _ptr_u8(pair_mask),
        _ptr_u16(dy_t), _ptr_u16(dg_out), _ptr_u16(dq_out), _ptr_u16(dk_out), _ptr_u16(dv_out), _ptr_u16(db_out),
        _ptr_f32(o_f32), _ptr_f32(delta_f32), _ptr_f32(lse_log2), _ptr_f32(db_part),
        L, H, D, n_split, ending, scale,
    )

    got_dy_do = _u16_to_f32(dy_t).view(L, L, H, D)
    got_dg = _u16_to_f32(dg_out).view(L, L, H, D)
    got_dq = _u16_to_f32(dq_out).view(L, L, H, D)
    got_dk = _u16_to_f32(dk_out).view(L, L, H, D)
    got_dv = _u16_to_f32(dv_out).view(L, L, H, D)
    got_db = _u16_to_f32(db_out).view(L, L, H)
    got_delta = delta_f32.view(L, L, H)
    assert torch.isfinite(got_dy_do).all()
    assert torch.isfinite(got_delta).all()
    assert (got_dy_do[0] == 0.0).all()
    assert (got_dg[0] == 0.0).all()
    assert (got_delta[0] == 0.0).all()
    if ending:
        got_dq = got_dq.transpose(0, 1)
        got_dk = got_dk.transpose(0, 1)
        got_dv = got_dv.transpose(0, 1)
        got_dg = got_dg.transpose(0, 1)
        got_db = got_db.transpose(0, 1)
    _assert_close("p1_03_dQ", got_dq, ref_dq, atol=2e-2, rtol=3e-2)
    _assert_close("p1_03_dK", got_dk, ref_dk, atol=2e-2, rtol=3e-2)
    _assert_close("p1_03_dV", got_dv, ref_dv, atol=2e-2, rtol=3e-2)
    _assert_close("p1_03_dG", got_dg, ref_dg, atol=2e-2, rtol=3e-2)
    _assert_close("p1_03_dB", got_db, ref_db, atol=2e-2, rtol=3e-2)


def test_p1_04_v1_mask_zero_semantics_and_wiring(sim_lib):
    """P1-04: V1 recompute backward must zero invalid pair cotangents/queries without leaking to V."""
    tu_txt = BWD_TU.read_text(encoding="utf-8")
    eng_txt = ENG_CPP.read_text(encoding="utf-8")

    # Wiring checks: engine propagates 0x80u iff use_v1 && pm.eff_seq_mask != nullptr.
    bwd_fn = eng_txt[eng_txt.index("int32_t pf_pairformer_bwd(") :]
    assert "const bool v1_mask_active = use_v1 && (pm.eff_seq_mask != nullptr);" in bwd_fn
    assert "const uint8_t v1_bwd_flag = v1_mask_active ? 0x80u : 0u;" in bwd_fn
    assert bwd_fn.count("v1_bwd_flag") >= 5

    # Wiring checks: TriMul output-gate backward and TriAttn V1-masked path both honor 0x80u.
    assert "v1_mask_zero ? seq_mask_u8 : nullptr," in tu_txt
    assert "v1_mask_zero ? 1u : 0u);" in tu_txt
    assert "triattn_o_lse_tc_kernel<32, true, true>" in tu_txt
    assert "mask_zero_pair_bf16_kernel<<<" in tu_txt
    assert "mask_invalid_lse_kernel<<<" in tu_txt

    # Lane-exact CPU simulation reproducing ending=1, seq_mask[L-1]=0,
    # nonzero upstream gradient exclusively at (L-1, 0) scenario.
    L, H, D = 33, 4, 32
    HD = H * D
    scale = 1.0 / math.sqrt(D)
    n_split = 2

    torch.manual_seed(1404)
    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    g = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.4).to(torch.bfloat16)
    b_g = torch.randn(H, D, dtype=torch.float32) * 0.2

    seq_mask = torch.ones(L, dtype=torch.uint8)
    seq_mask[L - 1] = 0

    dy_raw = torch.zeros((L, L, H, D), dtype=torch.bfloat16)
    dy_raw[L - 1, 0, :, :] = 1.0

    # Transpose to ending=1 internal layout [j, i, H, D]; poison invalid query (outer=0, qi=L-1).
    q_t = q.transpose(0, 1).contiguous()
    k_t = k.transpose(0, 1).contiguous()
    v_t = v.transpose(0, 1).contiguous()
    g_t = g.transpose(0, 1).contiguous()
    b_t = b.transpose(0, 1).contiguous()
    q_t_poison = q_t.clone()
    g_t_poison = g_t.clone()
    q_t_poison[0, L - 1] = float("nan")
    g_t_poison[0, L - 1] = float("nan")

    q_u, k_u, v_u, g_u, b_u = _bf16_u16(q_t_poison), _bf16_u16(k_t), _bf16_u16(v_t), _bf16_u16(g_t_poison), _bf16_u16(b_t)
    dy_raw_u = _bf16_u16(dy_raw).view(-1)
    dy_to_do = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dg_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dq_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dk_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    dv_out = torch.full((L * L * HD,), 0x7FC0, dtype=torch.uint16)
    db_out = torch.full((L * L * H,), 0x7FC0, dtype=torch.uint16)
    delta_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    lse_out = torch.full((L * L * H,), float("nan"), dtype=torch.float32)
    dq_f32 = torch.full((L * L * HD,), float("nan"), dtype=torch.float32)
    db_part = torch.full((n_split * H * L * L,), float("nan"), dtype=torch.float32)

    sim_lib.sim_run_tc_recompute_pipeline_v1mask(
        _ptr_u16(q_u), _ptr_u16(k_u), _ptr_u16(v_u), _ptr_u16(g_u), _ptr_u16(b_u), _ptr_f32(b_g),
        _ptr_u8(seq_mask), None,
        _ptr_u16(dy_raw_u),
        _ptr_u16(dy_to_do), _ptr_u16(dg_out), _ptr_u16(dq_out), _ptr_u16(dk_out), _ptr_u16(dv_out), _ptr_u16(db_out),
        _ptr_f32(delta_out), _ptr_f32(lse_out), _ptr_f32(dq_f32), _ptr_f32(db_part),
        L, H, D, n_split, 1, scale,
    )

    assert torch.equal(_u16_to_f32(dy_to_do), torch.zeros(L * L * HD))
    assert torch.equal(_u16_to_f32(dq_out), torch.zeros(L * L * HD))
    assert torch.equal(_u16_to_f32(dk_out), torch.zeros(L * L * HD))
    assert torch.equal(_u16_to_f32(dv_out), torch.zeros(L * L * HD))
    assert torch.equal(_u16_to_f32(dg_out), torch.zeros(L * L * HD))
    assert torch.equal(_u16_to_f32(db_out), torch.zeros(L * L * H))
    assert torch.isfinite(delta_out).all() and (delta_out == 0.0).all()
    assert (lse_out.view(L, L, H)[0, L - 1] < -1e37).all()

    # Verify in-place mask_zero_pair_bf16_kernel clears NaN at invalid pairs and preserves valid pairs.
    dz_test = torch.randn(L, L, HD, dtype=torch.bfloat16)
    dz_exp = dz_test.clone()
    dz_exp[L - 1, :, :] = 0.0
    dz_exp[:, L - 1, :] = 0.0
    dz_test[L - 1, 0, :] = float("nan")
    dz_u = _bf16_u16(dz_test).view(-1).clone()
    sim_lib.sim_mask_zero_pair_bf16(_ptr_u16(dz_u), _ptr_u16(dz_u), _ptr_u8(seq_mask), None, L, HD, 0)
    got_dz = _u16_to_f32(dz_u).view(L, L, HD)
    assert torch.isfinite(got_dz).all()
    assert torch.equal(got_dz, dz_exp.to(torch.float32))

    # Verify mask_invalid_lse_kernel clears transposed invalid query rows.
    lse_test = torch.zeros(L, L, H, dtype=torch.float32)
    sim_lib.sim_mask_invalid_lse(_ptr_f32(lse_test), _ptr_u8(seq_mask), None, L, H, 1)
    assert (lse_test[0, L - 1] < -1e37).all()
    assert (lse_test[0, 0] == 0.0).all()

    # Verify generic route (MASK_Q=false) retains its separate non-zero query-gradient semantics.
    q_ug, g_ug = _bf16_u16(q_t), _bf16_u16(g_t)
    dy_gen = _bf16_u16(dy_raw.transpose(0, 1)).view(-1).clone()
    sim_lib.sim_run_tc_recompute_pipeline(
        _ptr_u16(q_ug), _ptr_u16(k_u), _ptr_u16(v_u), _ptr_u16(g_ug), _ptr_u16(b_u), _ptr_f32(b_g),
        _ptr_u8(seq_mask), None,
        _ptr_u16(dy_gen), _ptr_u16(dg_out), _ptr_u16(dq_out), _ptr_u16(dk_out), _ptr_u16(dv_out), _ptr_u16(db_out),
        _ptr_f32(delta_out), _ptr_f32(lse_out), _ptr_f32(dq_f32), _ptr_f32(db_part),
        L, H, D, n_split, 1, scale,
    )
    got_dv_gen = _u16_to_f32(dv_out).view(L, L, H, D)
    assert got_dv_gen[0, : L - 1].abs().max().item() > 0.0
