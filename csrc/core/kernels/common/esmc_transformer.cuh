// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Fused CUDA kernels & launchers for ESMC-300M / ESMC-600M / ESMC-6B / ESM2-3B
// (and arbitrary d_model % 64 == 0, head_dim == 64):
//   - esmc_build_rope_table_kernel (precomputes [L, 32] (cos, sin) FP32 table once per call)
//   - esmc_qkln_rope_transpose_kernel / esmc_rope_transpose_vec_no_qkln_kernel (fused QK-LN + RoPE + [B,H,L,64] transpose)
//   - esmc_chain_flash_attn_fwd_kernel (D=64 mma.sync.m16n8k16 online-softmax w/ direct sequence_id/key_mask_u8 & fused O->[B,L,H*64] epilogue)
//   - esmc_res_scale_preln_kernel (register-cached vectorized float4/uint2 FP32 residual + optional FP8 post-scale + next pre-LN)
//   - esmc_swiglu_act_kernel / esmc_swiglu_bwd_kernel (exact FP32 silu(a)*b on chunk(2, -1))
//   - esmc_gelu_act_kernel / esmc_gelu_bwd_kernel (exact FP32 erf GELU for ESM2-3B)
//   - T0_COMPACT & T1_RESIDENT (zero fwd recompute GEMMs/attn in bwd)
//   - Complete frozen-weight backward (2-stage cp.async double-buffered FlashAttn dQ/dKV w/ fused dO [B,L,H*64] prologue & zero atomics)
//   - Native row-wise E4M3 cublasLtMatmul (dynamically loaded libcublasLt; ZERO HBM weight dequant!)
//   - Opt-in block-32 E4M3+UE8M0 MXFP8 Tensor Core GEMM (sm_120a kind::mxf8f6f4)
//   - Opt-in native cuBLASLt VEC32_UE8M0 MXFP8 dgrad (AFM_PLM_NATIVE_MXFP8_BWD=1; default OFF)
#pragma once

#include <cstdint>

#include "../../engine/esmc_engine.hpp"

#if (defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)
#include <cuda_runtime.h>

namespace ariax_formers::esmc {

// Single-source-of-truth 128x4 UE8M0 scale-factor byte count for cuBLASLt VEC32_UE8M0.
constexpr uint64_t esmc_mxfp8_sf_128x4_bytes(uint32_t rows, uint32_t cols) noexcept {
  const uint64_t r_pad = (static_cast<uint64_t>(rows) + 127ULL) & ~127ULL;
  const uint64_t k_blk = (static_cast<uint64_t>(cols) + 31ULL) >> 5;
  const uint64_t k_pad4 = (k_blk + 3ULL) & ~3ULL;
  return r_pad * k_pad4;
}

void esmc_set_native_mxfp8_bwd(bool enabled) noexcept;
bool esmc_native_mxfp8_bwd_enabled() noexcept;

uint64_t esmc_wt_mxfp8_layer_bytes(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk) noexcept;

int32_t esmc_prepack_wt_mxfp8_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const AfmEsmcLayerRawV2* layers,
    uint32_t layer_start,
    uint32_t layer_count,
    uint8_t* dst_wt,
    uint64_t dst_wt_bytes,
    int dev,
    cudaStream_t stream) noexcept;

void esmc_register_wt_mxfp8_slab(
    int dev,
    const uint8_t* slab,
    const uint8_t* wt_buf,
    uint64_t wt_layer_stride_bytes) noexcept;

void esmc_unregister_wt_mxfp8_slab(int dev, const uint8_t* slab) noexcept;

int32_t esmc_pack_layers_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const AfmEsmcLayerRaw* layers,
    uint32_t layer_start,
    uint32_t layer_count,
    uint8_t* out_slab,
    int dev,
    cudaStream_t stream) noexcept;

int32_t esmc_pack_layers_v2_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const AfmEsmcLayerRawV2* layers,
    uint32_t layer_start,
    uint32_t layer_count,
    uint8_t* out_slab,
    int dev,
    cudaStream_t stream) noexcept;

int32_t esmc_fwd_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const EsmcTapeLayout& tape,
    const EsmcScratchLayout& scratch,
    const void* x_in,
    const void* sequence_id,
    void* x_out,
    void* all_hidden_out,
    const uint8_t* slab,
    uint8_t* tape_out,
    uint8_t* scratch_buf,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Streaming esm_s_combine forward: accumulates combine_out += w_l * h_l on the fly
// across l = 0..n_layers (h_0 = x_in, h_{l+1} = post-layer-l unnormalized residual)
// without materializing [n_layers+1, B, L, d_model] in VRAM.
int32_t esmc_fwd_combine_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const EsmcTapeLayout& tape,
    const EsmcScratchLayout& scratch,
    const void* x_in,
    const void* sequence_id,
    void* x_out,
    void* all_hidden_out,
    const float* combine_weights,
    void* combine_out,
    uint8_t combine_out_is_fp32,
    const uint8_t* slab,
    uint8_t* tape_out,
    uint8_t* scratch_buf,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t esmc_bwd_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const EsmcTapeLayout& tape,
    const EsmcScratchLayout& scratch,
    const void* dx_out,
    const void* sequence_id,
    void* dx_in,
    const uint8_t* slab,
    const uint8_t* tape_in,
    uint8_t* scratch_buf,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

}  // namespace ariax_formers::esmc

#endif  // (TC2_HAS_CUDA != 0) || __CUDACC__
