/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Thin zero-copy Objective-C++ adapter bridging `afm_jax_metal_ffi.h`
 * (`metaljax` borrowed `MTLComputeCommandEncoder` and `dfm/jax-graft`
 * borrowed `MTLCommandBuffer`) directly into `libariax_formers_core_metal.dylib`.
 *
 * ZERO PyTorch / JAX / MLX / PJRT / XLA headers or symbols.
 * ZERO host copies and ZERO GPU completion waits on dispatch entry points.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "afm_jax_metal_ffi.h"
#include "afm_metal_bwd_v1.h"
#include "afm_metal_diffusion_v1.h"
#include "afm_metal_ipa_sm_v1.h"
#include "afm_metal_msa_v1.h"
#include "afm_metal_pairformer_v1.h"
#include "afm_metal_v1.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Compile-time ABI lock between standalone C99 header and Metal core header.
static_assert(AFM_JAX_METAL_FFI_ABI_VERSION == AFM_METAL_VERSION,
              "FFI ABI version mismatch with afm_metal_v1.h");
static_assert(static_cast<uint32_t>(AFM_JAX_METAL_OK) == static_cast<uint32_t>(AFM_METAL_OK) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_ERR_INVALID_ARG) == static_cast<uint32_t>(AFM_METAL_ERR_INVALID_ARG) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_ERR_UNSUPPORTED) == static_cast<uint32_t>(AFM_METAL_ERR_UNSUPPORTED) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_ERR_NO_DEVICE) == static_cast<uint32_t>(AFM_METAL_ERR_NO_DEVICE) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_ERR_COMPILE) == static_cast<uint32_t>(AFM_METAL_ERR_COMPILE) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_ERR_OOM_PREFLIGHT) == static_cast<uint32_t>(AFM_METAL_ERR_OOM_PREFLIGHT) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_ERR_ALIGNMENT) == static_cast<uint32_t>(AFM_METAL_ERR_ALIGNMENT) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_ERR_RUNTIME) == static_cast<uint32_t>(AFM_METAL_ERR_RUNTIME),
              "Status enum mismatch with afm_metal_v1.h");
static_assert(static_cast<uint32_t>(AFM_JAX_METAL_DTYPE_FP32) == static_cast<uint32_t>(AFM_METAL_DTYPE_FP32) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_DTYPE_FP16) == static_cast<uint32_t>(AFM_METAL_DTYPE_FP16) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_DTYPE_BF16) == static_cast<uint32_t>(AFM_METAL_DTYPE_BF16) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_DTYPE_I32) == static_cast<uint32_t>(AFM_METAL_DTYPE_I32) &&
                  static_cast<uint32_t>(AFM_JAX_METAL_DTYPE_U8) == static_cast<uint32_t>(AFM_METAL_DTYPE_U8),
              "Dtype enum mismatch with afm_metal_v1.h");
static_assert(AFM_JAX_METAL_TRIATTN_FLAG_ENDING == AFM_METAL_TRIATTN_FLAG_ENDING &&
                  AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS == AFM_METAL_TRIATTN_FLAG_HAS_BIAS &&
                  AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH == AFM_METAL_TRIATTN_FLAG_BIAS_BHLH &&
                  AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE == AFM_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE &&
                  AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK == AFM_METAL_TRIATTN_FLAG_HAS_MASK &&
                  AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE == AFM_METAL_TRIATTN_FLAG_HAS_GATE &&
                  AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE == AFM_METAL_TRIATTN_FLAG_WRITE_LSE &&
                  AFM_JAX_METAL_TRIATTN_FLAG_VALID_MASK == AFM_METAL_TRIATTN_FLAG_VALID_MASK,
              "TriAttn flag mismatch with afm_metal_v1.h");
static_assert(AFM_JAX_METAL_GEMM_FLAG_HAS_BIAS == AFM_METAL_GEMM_FLAG_HAS_BIAS &&
                  AFM_JAX_METAL_GEMM_FLAG_HAS_RESIDUAL == AFM_METAL_GEMM_FLAG_HAS_RESIDUAL &&
                  AFM_JAX_METAL_GEMM_FLAG_HAS_GATE == AFM_METAL_GEMM_FLAG_HAS_GATE &&
                  AFM_JAX_METAL_GEMM_FLAG_GATE_SILU == AFM_METAL_GEMM_FLAG_GATE_SILU &&
                  AFM_JAX_METAL_GEMM_FLAG_ACT_RELU == AFM_METAL_GEMM_FLAG_ACT_RELU &&
                  AFM_JAX_METAL_GEMM_FLAG_ACT_SILU == AFM_METAL_GEMM_FLAG_ACT_SILU &&
                  AFM_JAX_METAL_GEMM_FLAG_HAS_LN == AFM_METAL_GEMM_FLAG_HAS_LN &&
                  AFM_JAX_METAL_GEMM_FLAG_HAS_LN_BIAS == AFM_METAL_GEMM_FLAG_HAS_LN_BIAS &&
                  AFM_JAX_METAL_GEMM_FLAG_VALID_MASK == AFM_METAL_GEMM_FLAG_VALID_MASK,
              "GEMM flag mismatch with afm_metal_v1.h");
static_assert(AFM_JAX_METAL_SAPB_FLAG_HAS_BIAS == AFM_METAL_SAPB_FLAG_HAS_BIAS &&
                  AFM_JAX_METAL_SAPB_FLAG_HAS_SEQ_MASK == AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK &&
                  AFM_JAX_METAL_SAPB_FLAG_HAS_GATE == AFM_METAL_SAPB_FLAG_HAS_GATE &&
                  AFM_JAX_METAL_SAPB_FLAG_BIAS_BHLH == AFM_METAL_SAPB_FLAG_BIAS_BHLH &&
                  AFM_JAX_METAL_SAPB_FLAG_WRITE_LSE == AFM_METAL_SAPB_FLAG_WRITE_LSE &&
                  AFM_JAX_METAL_SAPB_FLAG_VALID_MASK == AFM_METAL_SAPB_FLAG_VALID_MASK,
              "SingleAPB flag mismatch with afm_metal_v1.h");
static_assert(AFM_JAX_METAL_TRIMUL_FLAG_INCOMING == AFM_METAL_TRIMUL_FULL_FLAG_INCOMING &&
                  AFM_JAX_METAL_TRIMUL_FLAG_HAS_MASK == AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK &&
                  AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN == AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN &&
                  AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN_BIAS == AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS &&
                  AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN == AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN &&
                  AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN_BIAS == AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS &&
                  AFM_JAX_METAL_TRIMUL_FLAG_HAS_RESIDUAL == AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL &&
                  AFM_JAX_METAL_TRIMUL_FLAG_VALID_MASK == AFM_METAL_TRIMUL_FULL_FLAG_VALID_MASK,
              "TriMul flag mismatch with afm_metal_v1.h");
static_assert(AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN == AFM_METAL_PSWIGLU_FLAG_HAS_LN &&
                  AFM_JAX_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN == AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN &&
                  AFM_JAX_METAL_PSWIGLU_FLAG_HAS_RESIDUAL == AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL &&
                  AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN_BIAS == AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS &&
                  AFM_JAX_METAL_PSWIGLU_FLAG_VALID_MASK == AFM_METAL_PSWIGLU_FLAG_VALID_MASK,
              "SwiGLU flag mismatch with afm_metal_v1.h");
static_assert(AFM_JAX_METAL_AWATTN_FLAG_SLIDING_WINDOW == AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW &&
                  AFM_JAX_METAL_AWATTN_FLAG_HAS_BIAS == AFM_METAL_AWATTN_FLAG_HAS_BIAS &&
                  AFM_JAX_METAL_AWATTN_FLAG_BIAS_BHQK == AFM_METAL_AWATTN_FLAG_BIAS_BHQK &&
                  AFM_JAX_METAL_AWATTN_FLAG_HAS_MASK == AFM_METAL_AWATTN_FLAG_HAS_MASK &&
                  AFM_JAX_METAL_AWATTN_FLAG_HAS_GATE == AFM_METAL_AWATTN_FLAG_HAS_GATE &&
                  AFM_JAX_METAL_AWATTN_FLAG_WRITE_LSE == AFM_METAL_AWATTN_FLAG_WRITE_LSE &&
                  AFM_JAX_METAL_AWATTN_FLAG_VALID_MASK == AFM_METAL_AWATTN_FLAG_VALID_MASK,
              "AtomWindowAttn flag mismatch with afm_metal_diffusion_v1.h");
static_assert(AFM_JAX_METAL_HORN_FLAG_HAS_WEIGHTS == AFM_METAL_HORN_FLAG_HAS_WEIGHTS &&
                  AFM_JAX_METAL_HORN_FLAG_WRITE_ROT == AFM_METAL_HORN_FLAG_WRITE_ROT &&
                  AFM_JAX_METAL_HORN_FLAG_WRITE_TRANS == AFM_METAL_HORN_FLAG_WRITE_TRANS &&
                  AFM_JAX_METAL_HORN_FLAG_VALID_MASK == AFM_METAL_HORN_FLAG_VALID_MASK,
              "HornAlign flag mismatch with afm_metal_diffusion_v1.h");
static_assert(AFM_JAX_METAL_PF_FLAG_HAS_SINGLE == AFM_METAL_PF_FLAG_HAS_SINGLE &&
                  AFM_JAX_METAL_PF_FLAG_HAS_PAIR_MASK == AFM_METAL_PF_FLAG_HAS_PAIR_MASK &&
                  AFM_JAX_METAL_PF_FLAG_HAS_SEQ_MASK == AFM_METAL_PF_FLAG_HAS_SEQ_MASK &&
                  AFM_JAX_METAL_PF_FLAG_TRANS_IS_RELU == AFM_METAL_PF_FLAG_TRANS_IS_RELU &&
                  AFM_JAX_METAL_PF_FLAG_SINGLE_IS_RELU == AFM_METAL_PF_FLAG_SINGLE_IS_RELU &&
                  AFM_JAX_METAL_PF_FLAG_HAS_TA_BIAS_BHLH == AFM_METAL_PF_FLAG_HAS_TA_BIAS_BHLH &&
                  AFM_JAX_METAL_PF_FLAG_PAIR_LN_HAS_BIAS == AFM_METAL_PF_FLAG_PAIR_LN_HAS_BIAS &&
                  AFM_JAX_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE == AFM_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE &&
                  AFM_JAX_METAL_PF_FLAG_VALID_MASK == AFM_METAL_PF_FLAG_VALID_MASK,
              "Pairformer flag mismatch with afm_metal_pairformer_v1.h");
static_assert(AFM_JAX_METAL_MSA_STACK_FLAG_HAS_MSA_MASK == AFM_METAL_MSA_STACK_FLAG_HAS_MSA_MASK &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK == AFM_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK == AFM_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA == AFM_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA == AFM_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN == AFM_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU == AFM_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU == AFM_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE == AFM_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE &&
                  AFM_JAX_METAL_MSA_STACK_FLAG_VALID_MASK == AFM_METAL_MSA_STACK_FLAG_VALID_MASK,
              "MsaStack flag mismatch with afm_metal_msa_v1.h");
static_assert(AFM_JAX_METAL_DTRANS_FLAG_HAS_Z == AFM_METAL_DTRANS_FLAG_HAS_Z &&
                  AFM_JAX_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS == AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS &&
                  AFM_JAX_METAL_DTRANS_FLAG_BIAS_BHLL == AFM_METAL_DTRANS_FLAG_BIAS_BHLL &&
                  AFM_JAX_METAL_DTRANS_FLAG_HAS_SEQ_MASK == AFM_METAL_DTRANS_FLAG_HAS_SEQ_MASK &&
                  AFM_JAX_METAL_DTRANS_FLAG_VALID_MASK == AFM_METAL_DTRANS_FLAG_VALID_MASK,
              "DiffTransformer flag mismatch with afm_metal_diffusion_v1.h");
static_assert(sizeof(AfmMetalMsaBlockV1) == AFM_JAX_METAL_MSA_BLOCK_STRIDE * sizeof(AfmMetalSpanV1),
              "MSA block stride mismatch");
static_assert(sizeof(AfmMetalDiffTransformerBlockV1) == AFM_JAX_METAL_DTRANS_BLOCK_STRIDE * sizeof(AfmMetalSpanV1),
              "DiffTransformer block stride mismatch");
static_assert(AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS == AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS &&
                  AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL == AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL &&
                  AFM_JAX_METAL_IPA_V2_FLAG_HAS_MASK == AFM_METAL_IPA_V2_FLAG_HAS_MASK &&
                  AFM_JAX_METAL_IPA_V2_FLAG_RAW_HEAD_W == AFM_METAL_IPA_V2_FLAG_RAW_HEAD_W &&
                  AFM_JAX_METAL_IPA_V2_FLAG_BF16_IO == AFM_METAL_IPA_V2_FLAG_BF16_IO &&
                  AFM_JAX_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE == AFM_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE &&
                  AFM_JAX_METAL_IPA_V2_FLAG_VALID_MASK == AFM_METAL_IPA_V2_FLAG_VALID_MASK,
              "IPA v2 flag mismatch with afm_metal_ipa_sm_v1.h");
static_assert(AFM_JAX_METAL_SM_FLAG_HAS_MASK == AFM_METAL_SM_FLAG_HAS_MASK &&
                  AFM_JAX_METAL_SM_FLAG_RAW_HEAD_W == AFM_METAL_SM_FLAG_RAW_HEAD_W &&
                  AFM_JAX_METAL_SM_FLAG_SHARED_WEIGHTS == AFM_METAL_SM_FLAG_SHARED_WEIGHTS &&
                  AFM_JAX_METAL_SM_FLAG_WRITE_TRAJ == AFM_METAL_SM_FLAG_WRITE_TRAJ &&
                  AFM_JAX_METAL_SM_FLAG_HAS_INIT_FRAME == AFM_METAL_SM_FLAG_HAS_INIT_FRAME &&
                  AFM_JAX_METAL_SM_FLAG_VALID_MASK == AFM_METAL_SM_FLAG_VALID_MASK,
              "StructureModule flag mismatch with afm_metal_ipa_sm_v1.h");
static_assert(sizeof(AfmMetalStructureModuleLayerWeightsV1) == AFM_JAX_METAL_SM_LAYER_STRIDE * sizeof(AfmMetalSpanV1),
              "StructureModule layer stride mismatch");

namespace {

thread_local std::string g_last_error;

constexpr uint8_t kGuardByte = 0xA5u;
constexpr uint64_t kGuardTailBytes = 256u;

void clear_error() {
  g_last_error.clear();
}

AfmJaxMetalStatusV1 fail(AfmJaxMetalStatusV1 status, const std::string& msg) {
  g_last_error = msg;
  return status;
}

AfmJaxMetalStatusV1 propagate_core_status(AfmMetalStatusV1 st, const char* op_name) {
  if (st == AFM_METAL_OK) {
    clear_error();
    return AFM_JAX_METAL_OK;
  }
  const char* core_err = afm_metal_last_error_v1();
  if (core_err != nullptr && core_err[0] != '\0') {
    g_last_error = core_err;
  } else {
    g_last_error = std::string(op_name) + " failed with status " +
                   std::to_string(static_cast<int>(st));
  }
  return static_cast<AfmJaxMetalStatusV1>(st);
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a == 0u || b == 0u) {
    out = 0u;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

bool checked_align_up_256(uint64_t n, uint64_t& out) {
  const uint64_t rem = n & 255u;
  if (rem == 0u) {
    out = n;
    return true;
  }
  return checked_add_u64(n, 256u - rem, out);
}

bool spans_overlap(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
  if (a.buffer == nullptr || b.buffer == nullptr || a.buffer != b.buffer ||
      a.bytes == 0u || b.bytes == 0u) {
    return false;
  }
  if (a.offset < b.offset) {
    return a.bytes > (b.offset - a.offset);
  }
  if (b.offset < a.offset) {
    return b.bytes > (a.offset - b.offset);
  }
  return true;
}

bool spans_exact_equal(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
  return a.buffer != nullptr && a.buffer == b.buffer &&
         a.offset == b.offset && a.bytes == b.bytes;
}

struct ScopedEncoder {
  id<MTLComputeCommandEncoder> enc = nil;
  explicit ScopedEncoder(id<MTLComputeCommandEncoder> e) : enc(e) {}
  ~ScopedEncoder() {
    if (enc != nil) {
      [enc endEncoding];
    }
  }
  ScopedEncoder(const ScopedEncoder&) = delete;
  ScopedEncoder& operator=(const ScopedEncoder&) = delete;
};

uint64_t dtype_elem_bytes(uint32_t dtype) {
  switch (dtype) {
    case AFM_JAX_METAL_DTYPE_FP32: return 4u;
    case AFM_JAX_METAL_DTYPE_FP16: return 2u;
    case AFM_JAX_METAL_DTYPE_BF16: return 2u;
    case AFM_JAX_METAL_DTYPE_I32:  return 4u;
    case AFM_JAX_METAL_DTYPE_U8:   return 1u;
    default: return 0u;
  }
}

bool is_float_compute_dtype(uint32_t dtype) {
  return dtype == AFM_JAX_METAL_DTYPE_FP32 ||
         dtype == AFM_JAX_METAL_DTYPE_FP16 ||
         dtype == AFM_JAX_METAL_DTYPE_BF16;
}

bool view_is_absent(const AfmJaxMetalBufferViewV1& v) {
  return v.mtl_buffer == nullptr;
}

bool view_trailing_dims_zero(const AfmJaxMetalBufferViewV1& v) {
  for (uint32_t i = v.rank; i < AFM_JAX_METAL_FFI_MAX_RANK; ++i) {
    if (v.dims[i] != 0u) return false;
  }
  return true;
}

bool check_empty_slot(
    const AfmJaxMetalBufferViewV1* arr,
    uint32_t count,
    uint32_t idx,
    const char* name,
    AfmJaxMetalStatusV1& err_out) {
  if (idx >= count) return true;
  if (!view_is_absent(arr[idx])) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                   std::string("Unexpected non-NULL buffer in disabled optional slot ") + name);
    return false;
  }
  return true;
}

AfmJaxMetalStatusV1 validate_context(
    const AfmJaxMetalContextV1* ctx,
    id<MTLDevice> __strong& dev_out,
    bool& use_cmdbuf_out) {
  dev_out = nil;
  use_cmdbuf_out = false;
  if (ctx == nullptr) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "NULL AfmJaxMetalContextV1");
  }
  const bool has_enc = (ctx->mtl_command_encoder != nullptr);
  const bool has_cb = (ctx->mtl_command_buffer != nullptr);
  if (has_enc == has_cb) {
    return fail(
        AFM_JAX_METAL_ERR_INVALID_ARG,
        "AfmJaxMetalContextV1 requires exactly one of mtl_command_encoder or mtl_command_buffer");
  }
  id<MTLDevice> ctx_dev = (ctx->mtl_device != nullptr)
      ? (__bridge id<MTLDevice>)ctx->mtl_device
      : nil;
  if (has_enc) {
    id<MTLComputeCommandEncoder> enc =
        (__bridge id<MTLComputeCommandEncoder>)ctx->mtl_command_encoder;
    id<MTLDevice> enc_dev = enc.device;
    if (ctx_dev != nil && enc_dev != nil && ctx_dev != enc_dev) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "ctx.mtl_device does not match ctx.mtl_command_encoder.device");
    }
    dev_out = (enc_dev != nil) ? enc_dev : ctx_dev;
    use_cmdbuf_out = false;
  } else {
    id<MTLCommandBuffer> cb =
        (__bridge id<MTLCommandBuffer>)ctx->mtl_command_buffer;
    id<MTLDevice> cb_dev = cb.device;
    if (ctx_dev != nil && cb_dev != nil && ctx_dev != cb_dev) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "ctx.mtl_device does not match ctx.mtl_command_buffer.device");
    }
    dev_out = (cb_dev != nil) ? cb_dev : ctx_dev;
    use_cmdbuf_out = true;
  }
  return AFM_JAX_METAL_OK;
}

bool validate_buffer_view_shape(
    const AfmJaxMetalBufferViewV1& v,
    uint32_t expected_dtype,
    uint32_t expected_rank,
    const uint32_t* expected_dims,
    id<MTLDevice> expected_dev,
    const char* name,
    AfmMetalSpanV1& span_out,
    AfmJaxMetalStatusV1& err_out) {
  span_out = AfmMetalSpanV1{nullptr, 0u, 0u};
  if (v.mtl_buffer == nullptr) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                   std::string("NULL mtl_buffer for ") + name);
    return false;
  }
  if (v.dtype != expected_dtype) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                   std::string("Unexpected dtype for ") + name);
    return false;
  }
  const uint64_t eb = dtype_elem_bytes(v.dtype);
  if (eb == 0u) {
    err_out = fail(AFM_JAX_METAL_ERR_UNSUPPORTED,
                   std::string("Unsupported dtype for ") + name);
    return false;
  }
  if (v.rank != expected_rank || v.rank > AFM_JAX_METAL_FFI_MAX_RANK ||
      !view_trailing_dims_zero(v)) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                   std::string("Rank mismatch or non-zero trailing dims for ") + name);
    return false;
  }
  uint64_t elems = 1u;
  for (uint32_t i = 0u; i < expected_rank; ++i) {
    if (v.dims[i] == 0u || v.dims[i] != expected_dims[i]) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                     std::string("Shape mismatch for ") + name);
      return false;
    }
    if (!checked_mul_u64(elems, uint64_t(v.dims[i]), elems)) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                     std::string("Element count overflow for ") + name);
      return false;
    }
  }
  uint64_t need_bytes = 0u;
  if (!checked_mul_u64(elems, eb, need_bytes)) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                   std::string("Byte size overflow for ") + name);
    return false;
  }
  if (eb > 1u && (v.byte_offset % eb) != 0u) {
    err_out = fail(AFM_JAX_METAL_ERR_ALIGNMENT,
                   std::string("Unaligned byte_offset for ") + name);
    return false;
  }
  if (v.byte_length < need_bytes) {
    err_out = fail(AFM_JAX_METAL_ERR_ALIGNMENT,
                   std::string("byte_length too small for ") + name);
    return false;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)v.mtl_buffer;
  if (expected_dev != nil && buf.device != nil && buf.device != expected_dev) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                   std::string("MTLBuffer device mismatch for ") + name);
    return false;
  }
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (v.byte_offset > buf_len || v.byte_length > buf_len - v.byte_offset) {
    err_out = fail(AFM_JAX_METAL_ERR_ALIGNMENT,
                   std::string("Buffer view exceeds MTLBuffer length for ") + name);
    return false;
  }
  span_out = AfmMetalSpanV1{v.mtl_buffer, v.byte_offset, v.byte_length};
  return true;
}

bool validate_scratch_view(
    const AfmJaxMetalBufferViewV1& v,
    uint32_t gemm_dtype,
    uint64_t min_bytes,
    id<MTLDevice> expected_dev,
    AfmMetalSpanV1& span_out,
    AfmJaxMetalStatusV1& err_out) {
  span_out = AfmMetalSpanV1{nullptr, 0u, 0u};
  if (view_is_absent(v)) return true;
  if (v.dtype != gemm_dtype && v.dtype != AFM_JAX_METAL_DTYPE_U8) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                   "GEMM scratch dtype must match operand dtype or U8 bytes");
    return false;
  }
  const uint64_t eb = dtype_elem_bytes(v.dtype);
  if (eb == 0u || v.rank == 0u || v.rank > AFM_JAX_METAL_FFI_MAX_RANK ||
      !view_trailing_dims_zero(v)) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid GEMM scratch rank/dtype");
    return false;
  }
  uint64_t elems = 1u;
  for (uint32_t i = 0u; i < v.rank; ++i) {
    if (v.dims[i] == 0u || !checked_mul_u64(elems, uint64_t(v.dims[i]), elems)) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid GEMM scratch dimensions");
      return false;
    }
  }
  uint64_t aligned_off = 0u;
  if (!checked_align_up_256(v.byte_offset, aligned_off)) {
    err_out = fail(AFM_JAX_METAL_ERR_ALIGNMENT, "GEMM scratch offset alignment overflow");
    return false;
  }
  const uint64_t align_pad = aligned_off - v.byte_offset;
  uint64_t declared_bytes = 0u;
  if (!checked_mul_u64(elems, eb, declared_bytes) ||
      v.byte_length < declared_bytes ||
      align_pad > v.byte_length ||
      (v.byte_length - align_pad) < min_bytes) {
    err_out = fail(AFM_JAX_METAL_ERR_ALIGNMENT, "GEMM scratch span too small (after 256B alignment)");
    return false;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)v.mtl_buffer;
  if (expected_dev != nil && buf.device != nil && buf.device != expected_dev) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "GEMM scratch MTLBuffer device mismatch");
    return false;
  }
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (v.byte_offset > buf_len || v.byte_length > buf_len - v.byte_offset) {
    err_out = fail(AFM_JAX_METAL_ERR_ALIGNMENT, "GEMM scratch view exceeds MTLBuffer length");
    return false;
  }
  span_out = AfmMetalSpanV1{v.mtl_buffer, v.byte_offset, v.byte_length};
  return true;
}

template <typename Fn>
AfmJaxMetalStatusV1 dispatch_with_context(
    const AfmJaxMetalContextV1* ctx,
    bool use_cmdbuf,
    const char* op_name,
    Fn&& encode_fn) {
  if (!use_cmdbuf) {
    return propagate_core_status(encode_fn(ctx->mtl_command_encoder), op_name);
  }
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)ctx->mtl_command_buffer;
  id<MTLComputeCommandEncoder> local_enc = [cb computeCommandEncoder];
  if (local_enc == nil) {
    return fail(AFM_JAX_METAL_ERR_RUNTIME,
                std::string(op_name) + ": failed to create MTLComputeCommandEncoder on borrowed command buffer");
  }
  ScopedEncoder guard(local_enc);
  AfmMetalStatusV1 st = encode_fn((__bridge void*)guard.enc);
  // Guard always ends our local encoder (including on error or exception) per jax-graft EncodeExternal contract.
  return propagate_core_status(st, op_name);
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 FP16 / BF16 conversions for standalone selftest helper
// ---------------------------------------------------------------------------
uint16_t f32_to_bf16_rtne(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + round_bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint16_t f32_to_f16_rtne(float f) {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
    if ((mant & 0x00001000u) != 0u &&
        ((mant & 0x00000FFFu) != 0u || (mant & 0x00002000u) != 0u)) {
      mant += 0x00002000u;
    }
    return static_cast<uint16_t>(sign | (mant >> 13));
  }
  if (exp == 0xFF - 127 + 15) {
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t round_mant = mant + 0x00000FFFu + ((mant >> 13) & 1u);
  int32_t out_exp = exp;
  if ((round_mant & 0x00800000u) != 0u) {
    round_mant = 0u;
    ++out_exp;
    if (out_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(out_exp) << 10) | (round_mant >> 13));
}

float f16_to_f32(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      exp = 1u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1u;
        --exp;
      }
      mant &= 0x03FFu;
      out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

float quantize_roundtrip(float v, uint32_t dtype) {
  if (dtype == AFM_JAX_METAL_DTYPE_FP16) return f16_to_f32(f32_to_f16_rtne(v));
  if (dtype == AFM_JAX_METAL_DTYPE_BF16) return bf16_to_f32(f32_to_bf16_rtne(v));
  return v;
}

void write_typed_from_f32(void* dst, const float* src, size_t n, uint32_t dtype) {
  if (dtype == AFM_JAX_METAL_DTYPE_FP32) {
    std::memcpy(dst, src, n * sizeof(float));
  } else if (dtype == AFM_JAX_METAL_DTYPE_FP16) {
    auto* p = static_cast<uint16_t*>(dst);
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_f16_rtne(src[i]);
  } else {
    auto* p = static_cast<uint16_t*>(dst);
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16_rtne(src[i]);
  }
}

void read_typed_to_f32(const void* src, float* dst, size_t n, uint32_t dtype) {
  if (dtype == AFM_JAX_METAL_DTYPE_FP32) {
    std::memcpy(dst, src, n * sizeof(float));
  } else if (dtype == AFM_JAX_METAL_DTYPE_FP16) {
    const auto* p = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(p[i]);
  } else {
    const auto* p = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
  }
}

float synth_val(uint64_t& state) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  const int32_t bucket = static_cast<int32_t>(state & 0xFFFFu) - 32768;
  return static_cast<float>(bucket) * (1.0f / 32768.0f);
}

float cpu_sigmoid(float x) {
  if (x >= 0.0f) {
    const float e = std::exp(-x);
    return 1.0f / (1.0f + e);
  }
  const float e = std::exp(x);
  return e / (1.0f + e);
}

void compute_triattn_cpu_ref(
    uint32_t B,
    uint32_t L,
    uint32_t H,
    uint32_t D,
    uint32_t flags,
    float scale,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& bias,
    const std::vector<float>& mask,
    const std::vector<float>& gate,
    std::vector<float>& out_ref,
    std::vector<float>& lse_ref) {
  const bool is_ending = (flags & AFM_JAX_METAL_TRIATTN_FLAG_ENDING) != 0u;
  const bool has_bias = (flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS) != 0u;
  const bool bias_bhlh = (flags & AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH) != 0u;
  const bool bias_tr = (flags & AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE) != 0u;
  const bool has_mask = (flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK) != 0u;
  const bool has_gate = (flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE) != 0u;
  const bool write_lse = (flags & AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE) != 0u;
  const float eff_scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(D)));

  out_ref.assign(q.size(), 0.0f);
  if (write_lse) {
    lse_ref.assign(static_cast<size_t>(B) * L * L * H, -std::numeric_limits<float>::infinity());
  } else {
    lse_ref.clear();
  }

  auto qkv_idx = [&](uint32_t b, uint32_t i, uint32_t j, uint32_t h, uint32_t d) -> size_t {
    const uint32_t r = is_ending ? j : i;
    const uint32_t c = is_ending ? i : j;
    return ((((size_t(b) * L + r) * L + c) * H + h) * D) + d;
  };
  auto mask_idx = [&](uint32_t b, uint32_t fixed_rc, uint32_t kj) -> size_t {
    const uint32_t r = is_ending ? kj : fixed_rc;
    const uint32_t c = is_ending ? fixed_rc : kj;
    return (size_t(b) * L + r) * L + c;
  };
  auto bias_idx = [&](uint32_t b, uint32_t h, uint32_t qi, uint32_t kj) -> size_t {
    const uint32_t bi = bias_tr ? kj : qi;
    const uint32_t bj = bias_tr ? qi : kj;
    if (bias_bhlh) {
      return (((size_t(b) * H + h) * L + bi) * L) + bj;
    }
    return (((size_t(b) * L + bi) * L + bj) * H) + h;
  };
  auto lse_idx = [&](uint32_t b, uint32_t fixed_rc, uint32_t qi, uint32_t h) -> size_t {
    const uint32_t r = is_ending ? qi : fixed_rc;
    const uint32_t c = is_ending ? fixed_rc : qi;
    return (((size_t(b) * L + r) * L + c) * H) + h;
  };

  std::vector<float> scores(L);
  std::vector<float> acc(D);
  for (uint32_t b = 0u; b < B; ++b) {
    for (uint32_t fixed_rc = 0u; fixed_rc < L; ++fixed_rc) {
      for (uint32_t h = 0u; h < H; ++h) {
        for (uint32_t qi = 0u; qi < L; ++qi) {
          float max_s = -std::numeric_limits<float>::infinity();
          for (uint32_t kj = 0u; kj < L; ++kj) {
            if (has_mask && mask[mask_idx(b, fixed_rc, kj)] == 0.0f) {
              scores[kj] = -std::numeric_limits<float>::infinity();
              continue;
            }
            float dot = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
              dot += q[qkv_idx(b, fixed_rc, qi, h, d)] * k[qkv_idx(b, fixed_rc, kj, h, d)];
            }
            float s = dot * eff_scale;
            if (has_bias) s += bias[bias_idx(b, h, qi, kj)];
            scores[kj] = s;
            if (s > max_s) max_s = s;
          }
          if (!std::isfinite(max_s)) {
            for (uint32_t d = 0u; d < D; ++d) out_ref[qkv_idx(b, fixed_rc, qi, h, d)] = 0.0f;
            if (write_lse) {
              lse_ref[lse_idx(b, fixed_rc, qi, h)] = -std::numeric_limits<float>::infinity();
            }
            continue;
          }
          float sum_w = 0.0f;
          std::fill(acc.begin(), acc.end(), 0.0f);
          for (uint32_t kj = 0u; kj < L; ++kj) {
            if (!std::isfinite(scores[kj])) continue;
            const float w = std::exp(scores[kj] - max_s);
            sum_w += w;
            for (uint32_t d = 0u; d < D; ++d) {
              acc[d] += w * v[qkv_idx(b, fixed_rc, kj, h, d)];
            }
          }
          const float inv_l = 1.0f / sum_w;
          for (uint32_t d = 0u; d < D; ++d) {
            const size_t oi = qkv_idx(b, fixed_rc, qi, h, d);
            float val = acc[d] * inv_l;
            if (has_gate) val *= cpu_sigmoid(gate[oi]);
            out_ref[oi] = val;
          }
          if (write_lse) {
            lse_ref[lse_idx(b, fixed_rc, qi, h)] = max_s + std::log(sum_w);
          }
        }
      }
    }
  }
}

id<MTLBuffer> alloc_guarded_buffer(
    id<MTLDevice> dev,
    uint64_t byte_offset,
    uint64_t payload_bytes,
    uint64_t& total_bytes_out) {
  total_bytes_out = byte_offset + payload_bytes + kGuardTailBytes;
  id<MTLBuffer> buf = [dev newBufferWithLength:static_cast<NSUInteger>(total_bytes_out)
                                       options:MTLResourceStorageModeShared];
  if (buf != nil) {
    std::memset(buf.contents, kGuardByte, static_cast<size_t>(total_bytes_out));
  }
  return buf;
}

bool verify_guards(id<MTLBuffer> buf, uint64_t byte_offset, uint64_t payload_bytes, const char* name) {
  const auto* bytes = static_cast<const uint8_t*>(buf.contents);
  for (uint64_t i = 0u; i < byte_offset; ++i) {
    if (bytes[i] != kGuardByte) {
      g_last_error = std::string("Prefix guard byte corrupted for ") + name;
      return false;
    }
  }
  for (uint64_t i = byte_offset + payload_bytes; i < byte_offset + payload_bytes + kGuardTailBytes; ++i) {
    if (bytes[i] != kGuardByte) {
      g_last_error = std::string("Tail guard byte corrupted for ") + name;
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Cached GPU buffer-copy kernel for non-aliased in-place stack engines
// (zero host copies, zero blit switch, zero endEncoding, zero wait).
// ---------------------------------------------------------------------------
constexpr const char* kCopyKernelMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void afm_ffi_copy_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant ulong& nwords [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]) {
  for (ulong i = ulong(gid); i < nwords; i += ulong(gsz)) {
    dst[i] = src[i];
  }
}
kernel void afm_ffi_copy_u8(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ulong& nbytes [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]) {
  for (ulong i = ulong(gid); i < nbytes; i += ulong(gsz)) {
    dst[i] = src[i];
  }
}
)MSL";

struct CopyPipelines {
  id<MTLComputePipelineState> pso_u32 = nil;
  id<MTLComputePipelineState> pso_u8 = nil;
};

std::mutex& copy_cache_mu() {
  static std::mutex* m = new std::mutex();
  return *m;
}

std::unordered_map<uint64_t, CopyPipelines>& copy_cache_map() {
  static auto* mp = new std::unordered_map<uint64_t, CopyPipelines>();
  return *mp;
}

uint64_t mtl_dev_key(id<MTLDevice> dev) {
  if ([dev respondsToSelector:@selector(registryID)]) {
    return static_cast<uint64_t>(dev.registryID);
  }
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge const void*)dev));
}

bool get_copy_pipelines(id<MTLDevice> dev, CopyPipelines& out) {
  const uint64_t key = mtl_dev_key(dev);
  std::lock_guard<std::mutex> lk(copy_cache_mu());
  auto it = copy_cache_map().find(key);
  if (it != copy_cache_map().end() && it->second.pso_u32 != nil && it->second.pso_u8 != nil) {
    out = it->second;
    return true;
  }
  NSError* err = nil;
  NSString* src = [NSString stringWithUTF8String:kCopyKernelMsl];
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (lib == nil) {
    g_last_error = std::string("Failed to compile copy kernel: ") +
                   ((err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown");
    return false;
  }
  id<MTLFunction> fn32 = [lib newFunctionWithName:@"afm_ffi_copy_u32"];
  id<MTLFunction> fn8 = [lib newFunctionWithName:@"afm_ffi_copy_u8"];
  if (fn32 == nil || fn8 == nil) {
    g_last_error = "Missing copy kernel functions";
    return false;
  }
  CopyPipelines cp{};
  cp.pso_u32 = [dev newComputePipelineStateWithFunction:fn32 error:&err];
  if (cp.pso_u32 == nil) {
    g_last_error = "Failed to build afm_ffi_copy_u32 PSO";
    return false;
  }
  cp.pso_u8 = [dev newComputePipelineStateWithFunction:fn8 error:&err];
  if (cp.pso_u8 == nil) {
    g_last_error = "Failed to build afm_ffi_copy_u8 PSO";
    return false;
  }
  copy_cache_map()[key] = cp;
  out = cp;
  return true;
}

AfmJaxMetalStatusV1 encode_gpu_copy(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc,
    const AfmMetalSpanV1& src,
    const AfmMetalSpanV1& dst,
    uint64_t copy_bytes) {
  if (copy_bytes == 0u || spans_exact_equal(src, dst)) {
    return AFM_JAX_METAL_OK;
  }
  if (spans_overlap(src, dst)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Partial overlap between copy source and destination");
  }
  CopyPipelines cp{};
  if (!get_copy_pipelines(dev, cp)) {
    return AFM_JAX_METAL_ERR_COMPILE;
  }
  id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src.buffer;
  id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst.buffer;
  const bool use_u32 = ((src.offset & 3u) == 0u) && ((dst.offset & 3u) == 0u) && ((copy_bytes & 3u) == 0u);
  const uint64_t count = use_u32 ? (copy_bytes >> 2u) : copy_bytes;
  id<MTLComputePipelineState> pso = use_u32 ? cp.pso_u32 : cp.pso_u8;
  const NSUInteger tg = 256u;
  const uint64_t max_groups = 65535u;
  const uint64_t need_groups = (count + tg - 1u) / tg;
  const NSUInteger groups = static_cast<NSUInteger>(std::min<uint64_t>(std::max<uint64_t>(1u, need_groups), max_groups));
  [enc setComputePipelineState:pso];
  [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src.offset) atIndex:0];
  [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst.offset) atIndex:1];
  [enc setBytes:&count length:sizeof(count) atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  return AFM_JAX_METAL_OK;
}

void write_err_buf(char* err_buf, uint64_t err_buf_cap, const std::string& msg) {
  if (err_buf == nullptr || err_buf_cap == 0u) return;
  const size_t n = std::min<size_t>(msg.size(), static_cast<size_t>(err_buf_cap - 1u));
  if (n > 0u) std::memcpy(err_buf, msg.data(), n);
  err_buf[n] = '\0';
}

template <typename T>
bool read_attr_prefix(const uint8_t* cfg, uint64_t cfg_len, T& out, AfmJaxMetalStatusV1& err_out) {
  if (cfg == nullptr || cfg_len < sizeof(T)) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "backend_config too short for attribute struct");
    return false;
  }
  std::memcpy(&out, cfg, sizeof(T));
  if (out.struct_bytes != sizeof(T) || out.version != AFM_JAX_METAL_FFI_ABI_VERSION) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Attribute struct_bytes or version mismatch");
    return false;
  }
  return true;
}

AfmJaxMetalBufferViewV1 empty_view() {
  AfmJaxMetalBufferViewV1 v{};
  return v;
}

AfmMetalSpanV1 span_empty_v1() {
  return AfmMetalSpanV1{nullptr, 0u, 0u};
}

// In MLX/metaljax, unused optional placeholders may arrive as 0-byte arrays with a
// non-NULL MTLBuffer handle; treat byte_length == 0 as absent in dispatch_v1.
bool view_eff_absent(const AfmJaxMetalBufferViewV1& v) {
  return v.mtl_buffer == nullptr || v.byte_length == 0u;
}

bool validate_opt_span_shape(
    const AfmJaxMetalBufferViewV1& v,
    bool required,
    uint32_t expected_dtype,
    uint32_t expected_rank,
    const uint32_t* expected_dims,
    id<MTLDevice> dev,
    const char* name,
    AfmMetalSpanV1& out_span,
    AfmJaxMetalStatusV1& err_out) {
  if (view_eff_absent(v)) {
    if (required) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, std::string("Missing required tensor ") + name);
      return false;
    }
    out_span = span_empty_v1();
    return true;
  }
  return validate_buffer_view_shape(v, expected_dtype, expected_rank, expected_dims, dev, name, out_span, err_out);
}

bool validate_u8_scratch_output(
    const AfmJaxMetalBufferViewV1& v,
    uint64_t min_bytes,
    id<MTLDevice> dev,
    AfmMetalSpanV1& out_span,
    AfmJaxMetalStatusV1& err_out) {
  if (min_bytes == 0u) {
    out_span = span_empty_v1();
    return true;
  }
  return validate_scratch_view(v, AFM_JAX_METAL_DTYPE_U8, min_bytes, dev, out_span, err_out);
}

AfmJaxMetalStatusV1 propagate_named_err(AfmMetalStatusV1 st, const char* op_name, const char* extra_err) {
  if (st == AFM_METAL_OK) {
    clear_error();
    return AFM_JAX_METAL_OK;
  }
  if (extra_err != nullptr && extra_err[0] != '\0') {
    g_last_error = extra_err;
    return static_cast<AfmJaxMetalStatusV1>(st);
  }
  return propagate_core_status(st, op_name);
}

struct SlotResolver {
  const AfmJaxMetalBufferViewV1* inputs = nullptr;
  uint32_t num_inputs = 0u;
  const uint16_t* table = nullptr;  // nullptr => flat indexing
  uint32_t table_len = 0u;

  bool get(uint32_t flat_idx, AfmJaxMetalBufferViewV1& out, AfmJaxMetalStatusV1& err_out) const {
    if (table != nullptr) {
      if (flat_idx >= table_len) {
        err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Slot table index out of bounds");
        return false;
      }
      uint16_t op_idx = 0u;
      std::memcpy(&op_idx, reinterpret_cast<const uint8_t*>(table) + size_t(flat_idx) * 2u, 2u);
      if (op_idx == AFM_JAX_METAL_SLOT_ABSENT) {
        out = empty_view();
        return true;
      }
      if (uint32_t(op_idx) >= num_inputs) {
        err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Slot table operand index >= num_inputs");
        return false;
      }
      out = inputs[op_idx];
      return true;
    }
    if (flat_idx >= num_inputs) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Flat operand index >= num_inputs");
      return false;
    }
    out = inputs[flat_idx];
    return true;
  }
};

bool load_slot_table(
    const uint8_t* cfg,
    uint64_t cfg_len,
    uint64_t hdr_bytes,
    uint32_t expected_total_slots,
    uint32_t slot_table_len,
    uint32_t num_inputs,
    const AfmJaxMetalBufferViewV1* inputs,
    SlotResolver& out_resolver,
    AfmJaxMetalStatusV1& err_out) {
  out_resolver.inputs = inputs;
  out_resolver.num_inputs = num_inputs;
  out_resolver.table = nullptr;
  out_resolver.table_len = 0u;
  if (slot_table_len == 0u) {
    if (cfg_len != hdr_bytes) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected trailing backend_config bytes in flat mode");
      return false;
    }
    if (num_inputs != expected_total_slots) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Input count mismatch in flat stack mode");
      return false;
    }
    return true;
  }
  if (slot_table_len != expected_total_slots) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "slot_table_len does not match expected slot count");
    return false;
  }
  uint64_t tbl_bytes = 0u, need_len = 0u;
  if (!checked_mul_u64(slot_table_len, 2u, tbl_bytes) ||
      !checked_add_u64(hdr_bytes, tbl_bytes, need_len) ||
      cfg_len != need_len) {
    err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "backend_config size mismatch for slot table");
    return false;
  }
  out_resolver.table = reinterpret_cast<const uint16_t*>(cfg + hdr_bytes);
  out_resolver.table_len = slot_table_len;
  return true;
}

bool bind_trimul_weights(
    const SlotResolver& sr,
    uint32_t& cursor,
    uint32_t dtype,
    uint32_t C_z,
    uint32_t C_m,
    id<MTLDevice> dev,
    AfmMetalTriMulWeightsV1& w,
    AfmJaxMetalStatusV1& err_out) {
  const uint32_t cz1[1] = {C_z};
  const uint32_t cm1[1] = {C_m};
  const uint32_t cmcz[2] = {C_m, C_z};
  const uint32_t czcm[2] = {C_z, C_m};
  const uint32_t czcz[2] = {C_z, C_z};
  AfmJaxMetalBufferViewV1 v{};
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "tm.ln_in_g", w.ln_in_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "tm.ln_in_b", w.ln_in_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, cmcz, dev, "tm.w_a", w.w_a, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, cmcz, dev, "tm.w_ga", w.w_ga, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, cmcz, dev, "tm.w_b", w.w_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, cmcz, dev, "tm.w_gb", w.w_gb, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "tm.ln_out_g", w.ln_out_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "tm.ln_out_b", w.ln_out_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, czcm, dev, "tm.w_out", w.w_out, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, czcz, dev, "tm.w_g", w.w_g, err_out)) return false;
  return true;
}

bool bind_triattn_weights(
    const SlotResolver& sr,
    uint32_t& cursor,
    uint32_t dtype,
    uint32_t C_z,
    uint32_t H_ta,
    uint32_t D_ta,
    bool required,
    id<MTLDevice> dev,
    AfmMetalTriAttnWeightsV1& w,
    AfmJaxMetalStatusV1& err_out) {
  const uint32_t HD = H_ta * D_ta;
  const uint32_t cz1[1] = {C_z};
  const uint32_t hcz[2] = {H_ta, C_z};
  const uint32_t hdcz[2] = {HD, C_z};
  const uint32_t czhd[2] = {C_z, HD};
  AfmJaxMetalBufferViewV1 v{};
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "ta.ln_g", w.ln_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "ta.ln_b", w.ln_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcz, dev, "ta.w_q", w.w_q, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcz, dev, "ta.w_k", w.w_k, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcz, dev, "ta.w_v", w.w_v, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcz, dev, "ta.w_g", w.w_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hcz, dev, "ta.w_b", w.w_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, czhd, dev, "ta.w_o", w.w_o, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, cz1, dev, "ta.b_o", w.b_o, err_out)) return false;
  return true;
}

bool bind_trans_weights(
    const SlotResolver& sr,
    uint32_t& cursor,
    uint32_t dtype,
    uint32_t C,
    uint32_t H_ff,
    bool is_relu,
    bool required,
    id<MTLDevice> dev,
    AfmMetalTransitionWeightsV1& w,
    AfmJaxMetalStatusV1& err_out) {
  const uint32_t c1[1] = {C};
  const uint32_t h1[1] = {H_ff};
  const uint32_t hc[2] = {H_ff, C};
  const uint32_t ch[2] = {C, H_ff};
  const uint32_t b_down_dt = is_relu ? dtype : AFM_JAX_METAL_DTYPE_FP32;
  AfmJaxMetalBufferViewV1 v{};
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "tr.ln_g", w.ln_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "tr.ln_b", w.ln_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hc, dev, "tr.w_gate_or_1", w.w_gate_or_1, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required && !is_relu, dtype, 2u, hc, dev, "tr.w_val", w.w_val, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, h1, dev, "tr.b_1", w.b_1, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, ch, dev, "tr.w_down_or_2", w.w_down_or_2, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, b_down_dt, 1u, c1, dev, "tr.b_down_or_2", w.b_down_or_2, err_out)) return false;
  return true;
}

bool bind_single_apb_weights(
    const SlotResolver& sr,
    uint32_t& cursor,
    uint32_t dtype,
    uint32_t C_s,
    uint32_t C_z,
    uint32_t H_s,
    uint32_t D_s,
    bool required,
    id<MTLDevice> dev,
    AfmMetalSingleApbWeightsV1& w,
    AfmJaxMetalStatusV1& err_out) {
  const uint32_t HD = H_s * D_s;
  const uint32_t cs1[1] = {C_s};
  const uint32_t cz1[1] = {C_z};
  const uint32_t hd1[1] = {HD};
  const uint32_t hdcs[2] = {HD, C_s};
  const uint32_t cshd[2] = {C_s, HD};
  const uint32_t hcz[2] = {H_s, C_z};
  AfmJaxMetalBufferViewV1 v{};
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, AFM_JAX_METAL_DTYPE_FP32, 1u, cs1, dev, "sapb.s_ln_g", w.s_ln_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cs1, dev, "sapb.s_ln_b", w.s_ln_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "sapb.z_ln_g", w.z_ln_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "sapb.z_ln_b", w.z_ln_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcs, dev, "sapb.w_q", w.w_q, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcs, dev, "sapb.w_k", w.w_k, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcs, dev, "sapb.w_v", w.w_v, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcs, dev, "sapb.w_g", w.w_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, hd1, dev, "sapb.b_q", w.b_q, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hcz, dev, "sapb.w_b", w.w_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, cshd, dev, "sapb.w_o", w.w_o, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, cs1, dev, "sapb.b_o", w.b_o, err_out)) return false;
  return true;
}

bool bind_opm_weights(
    const SlotResolver& sr,
    uint32_t& cursor,
    uint32_t dtype,
    uint32_t C_m,
    uint32_t C_o,
    uint32_t C_z,
    id<MTLDevice> dev,
    AfmMetalOpmWeightsV1& w,
    AfmJaxMetalStatusV1& err_out) {
  const uint32_t cm1[1] = {C_m};
  const uint32_t co1[1] = {C_o};
  const uint32_t cz1[1] = {C_z};
  const uint32_t cocm[2] = {C_o, C_m};
  const uint32_t czco2[2] = {C_z, C_o * C_o};
  AfmJaxMetalBufferViewV1 v{};
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "opm.ln_g", w.ln_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "opm.ln_b", w.ln_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, cocm, dev, "opm.w_a", w.w_a, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, co1, dev, "opm.b_a", w.b_a, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, cocm, dev, "opm.w_b", w.w_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, co1, dev, "opm.b_b", w.b_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, true, dtype, 2u, czco2, dev, "opm.w_out", w.w_out, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, cz1, dev, "opm.b_out", w.b_out, err_out)) return false;
  return true;
}

bool bind_pwa_weights(
    const SlotResolver& sr,
    uint32_t& cursor,
    uint32_t dtype,
    uint32_t C_m,
    uint32_t C_z,
    uint32_t H_pwa,
    uint32_t D_pwa,
    bool required,
    id<MTLDevice> dev,
    AfmMetalMsaPwaWeightsV1& w,
    AfmJaxMetalStatusV1& err_out) {
  const uint32_t HD = H_pwa * D_pwa;
  const uint32_t cm1[1] = {C_m};
  const uint32_t cz1[1] = {C_z};
  const uint32_t hcz[2] = {H_pwa, C_z};
  const uint32_t hdcm[2] = {HD, C_m};
  const uint32_t cmhd[2] = {C_m, HD};
  AfmJaxMetalBufferViewV1 v{};
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "pwa.z_ln_g", w.z_ln_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "pwa.z_ln_b", w.z_ln_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hcz, dev, "pwa.w_b", w.w_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "pwa.m_ln_g", w.m_ln_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "pwa.m_ln_b", w.m_ln_b, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcm, dev, "pwa.w_v", w.w_v, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, hdcm, dev, "pwa.w_g", w.w_g, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, required, dtype, 2u, cmhd, dev, "pwa.w_o", w.w_o, err_out)) return false;
  if (!sr.get(cursor++, v, err_out) || !validate_opt_span_shape(v, false, dtype, 1u, cm1, dev, "pwa.b_o", w.b_o, err_out)) return false;
  return true;
}

AfmJaxMetalStatusV1 dispatch_single_apb(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalSingleApbAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected single_apb backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_SAPB_FLAG_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || attr.reserved1 != 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalSingleApbAttrV1 flags/reserved");
  }
  if (inputs == nullptr || n_in < 3u || n_in > 6u || outputs == nullptr || n_out < 1u || n_out > 2u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "single_apb_fwd expects 3..6 inputs and 1..2 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype) || inputs[0].rank != 4u || !view_trailing_dims_zero(inputs[0])) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "single_apb_fwd expects rank-4 float q[B,L,H,D]");
  }
  const uint32_t B = inputs[0].dims[0], L = inputs[0].dims[1], H = inputs[0].dims[2], D = inputs[0].dims[3];
  if (B == 0u || L == 0u || H == 0u || D == 0u || H > 32u || D > 128u) {
    return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "single_apb_fwd requires H<=32, D<=128, non-zero dims");
  }
  const bool has_bias = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_HAS_BIAS) != 0u;
  const bool has_mask = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_HAS_SEQ_MASK) != 0u;
  const bool has_gate = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_HAS_GATE) != 0u;
  const bool bhlh = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_BIAS_BHLH) != 0u;
  const bool write_lse = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_WRITE_LSE) != 0u;
  if (bhlh && !has_bias) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "BIAS_BHLH requires HAS_BIAS");

  const uint32_t q_dims[4] = {B, L, H, D};
  const uint32_t bias_dims[4] = {B, bhlh ? H : L, L, bhlh ? L : H};
  const uint32_t mask_dims[2] = {B, L};
  const uint32_t lse_dims[3] = {B, L, H};

  AfmMetalSingleApbDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.B = B; desc.L = L; desc.H = H; desc.D = D;
  desc.scale = attr.scale;

  if (!validate_buffer_view_shape(inputs[0], dtype, 4u, q_dims, dev, "q", desc.q, st) ||
      !validate_buffer_view_shape(inputs[1], dtype, 4u, q_dims, dev, "k", desc.k, st) ||
      !validate_buffer_view_shape(inputs[2], dtype, 4u, q_dims, dev, "v", desc.v, st) ||
      !validate_buffer_view_shape(outputs[0], dtype, 4u, q_dims, dev, "out", desc.out, st)) return st;
  if (n_in > 3u) {
    if (!validate_opt_span_shape(inputs[3], has_bias, dtype, 4u, bias_dims, dev, "pair_bias", desc.pair_bias, st)) return st;
    if (!has_bias && !view_eff_absent(inputs[3])) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected pair_bias");
  } else if (has_bias) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing pair_bias");
  if (n_in > 4u) {
    if (!validate_opt_span_shape(inputs[4], has_mask, AFM_JAX_METAL_DTYPE_FP32, 2u, mask_dims, dev, "seq_mask", desc.seq_mask, st)) return st;
    if (!has_mask && !view_eff_absent(inputs[4])) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected seq_mask");
  } else if (has_mask) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing seq_mask");
  if (n_in > 5u) {
    if (!validate_opt_span_shape(inputs[5], has_gate, dtype, 4u, q_dims, dev, "gate", desc.gate, st)) return st;
    if (!has_gate && !view_eff_absent(inputs[5])) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected gate");
  } else if (has_gate) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing gate");
  if (n_out > 1u) {
    if (!validate_opt_span_shape(outputs[1], write_lse, AFM_JAX_METAL_DTYPE_FP32, 3u, lse_dims, dev, "lse", desc.lse, st)) return st;
    if (!write_lse && !view_eff_absent(outputs[1])) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected lse");
  } else if (write_lse) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing lse output");

  if (spans_overlap(desc.out, desc.q) || spans_overlap(desc.out, desc.k) ||
      spans_overlap(desc.out, desc.v) || spans_overlap(desc.out, desc.pair_bias) ||
      spans_overlap(desc.out, desc.seq_mask) || spans_overlap(desc.out, desc.gate) ||
      (write_lse && (spans_overlap(desc.lse, desc.out) ||
                     spans_overlap(desc.lse, desc.q) ||
                     spans_overlap(desc.lse, desc.k) ||
                     spans_overlap(desc.lse, desc.v) ||
                     spans_overlap(desc.lse, desc.pair_bias) ||
                     spans_overlap(desc.lse, desc.seq_mask) ||
                     spans_overlap(desc.lse, desc.gate)))) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Conflicting overlap in single_apb_fwd");
  }
  return propagate_core_status(afm_metal_single_apb_fwd_v1(enc, &desc), "afm_metal_single_apb_fwd_v1");
}

AfmJaxMetalStatusV1 dispatch_trimul_full(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalTriMulAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected trimul_full backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_TRIMUL_FLAG_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || attr.reserved1 != 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalTriMulAttrV1 flags/reserved");
  }
  if (inputs == nullptr || n_in < 12u || n_in > 14u || outputs == nullptr || n_out < 1u || n_out > 2u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_full expects 12..14 inputs and 1..2 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype) || inputs[0].rank != 4u || inputs[4].rank != 2u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_full expects z[B,L,L,C] and w_a[Cm,C]");
  }
  const uint32_t B = inputs[0].dims[0], L = inputs[0].dims[1], L2 = inputs[0].dims[2], C = inputs[0].dims[3];
  const uint32_t Cm = inputs[4].dims[0];
  if (B == 0u || L == 0u || L != L2 || C == 0u || Cm == 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_full requires non-zero square z and Cm");
  }
  const bool has_mask = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_MASK) != 0u;
  const bool has_in_ln = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN) != 0u;
  const bool has_in_ln_b = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN_BIAS) != 0u;
  const bool has_out_ln = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN) != 0u;
  const bool has_out_ln_b = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN_BIAS) != 0u;
  const bool has_res = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_RESIDUAL) != 0u;

  const uint32_t z_dims[4] = {B, L, L, C};
  const uint32_t m_dims[3] = {B, L, L};
  const uint32_t c1[1] = {C};
  const uint32_t cm1[1] = {Cm};
  const uint32_t cmc[2] = {Cm, C};
  const uint32_t ccm[2] = {C, Cm};
  const uint32_t cc[2] = {C, C};

  AfmMetalTriMulFullDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.B = B; desc.L = L; desc.C = C; desc.Cm = Cm;
  desc.c_chunk = attr.c_chunk;
  desc.eps_in = attr.eps_in;
  desc.eps_out = attr.eps_out;

  if (!validate_buffer_view_shape(inputs[0], dtype, 4u, z_dims, dev, "z", desc.z, st) ||
      !validate_opt_span_shape(inputs[1], has_mask, AFM_JAX_METAL_DTYPE_FP32, 3u, m_dims, dev, "mask", desc.mask, st) ||
      !validate_opt_span_shape(inputs[2], has_in_ln, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_in_g", desc.ln_in_g, st) ||
      !validate_opt_span_shape(inputs[3], has_in_ln_b, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_in_b", desc.ln_in_b, st) ||
      !validate_buffer_view_shape(inputs[4], dtype, 2u, cmc, dev, "w_a", desc.w_a, st) ||
      !validate_buffer_view_shape(inputs[5], dtype, 2u, cmc, dev, "w_ga", desc.w_ga, st) ||
      !validate_buffer_view_shape(inputs[6], dtype, 2u, cmc, dev, "w_b", desc.w_b, st) ||
      !validate_buffer_view_shape(inputs[7], dtype, 2u, cmc, dev, "w_gb", desc.w_gb, st) ||
      !validate_opt_span_shape(inputs[8], has_out_ln, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "ln_out_g", desc.ln_out_g, st) ||
      !validate_opt_span_shape(inputs[9], has_out_ln_b, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "ln_out_b", desc.ln_out_b, st) ||
      !validate_buffer_view_shape(inputs[10], dtype, 2u, ccm, dev, "w_out", desc.w_out, st) ||
      !validate_buffer_view_shape(inputs[11], dtype, 2u, cc, dev, "w_g", desc.w_g, st) ||
      !validate_buffer_view_shape(outputs[0], dtype, 4u, z_dims, dev, "out", desc.out, st)) return st;
  if (n_in > 12u) {
    if (!validate_opt_span_shape(inputs[12], has_res, dtype, 4u, z_dims, dev, "residual", desc.residual, st)) return st;
  } else if (has_res) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing residual");

  const uint64_t need_sc = afm_metal_trimul_full_scratch_bytes_v1(&desc);
  if (need_sc == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Invalid trimul_full shape/config");
  if (n_out > 1u) {
    if (!validate_u8_scratch_output(outputs[1], need_sc, dev, desc.scratch, st)) return st;
  } else if (n_in > 13u && !view_eff_absent(inputs[13])) {
    if (!validate_scratch_view(inputs[13], dtype, need_sc, dev, desc.scratch, st)) return st;
  }
  if (desc.scratch.buffer == nullptr) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_full requires scratch buffer operand");
  }
  if (spans_overlap(desc.scratch, desc.out) || spans_overlap(desc.scratch, desc.z)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Overlapping scratch buffer in trimul_full");
  }
  return propagate_core_status(afm_metal_trimul_full_v1(enc, &desc), "afm_metal_trimul_full_v1");
}

AfmJaxMetalStatusV1 dispatch_pair_swiglu(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalSwiGluAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected pair_swiglu backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_PSWIGLU_FLAG_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || attr.reserved1 != 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalSwiGluAttrV1 flags/reserved");
  }
  if (inputs == nullptr || n_in < 6u || n_in > 9u || outputs == nullptr || n_out < 1u || n_out > 2u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "pair_swiglu expects 6..9 inputs and 1..2 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype) || inputs[0].rank != 2u || inputs[3].rank != 2u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "pair_swiglu expects x[M,C] and w_gate[H,C]");
  }
  const uint32_t M = inputs[0].dims[0], C = inputs[0].dims[1], H = inputs[3].dims[0];
  const bool has_ln = (attr.flags & AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN) != 0u;
  const bool has_ln_b = (attr.flags & AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN_BIAS) != 0u;
  const bool has_b_down = (attr.flags & AFM_JAX_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN) != 0u;
  const bool has_res = (attr.flags & AFM_JAX_METAL_PSWIGLU_FLAG_HAS_RESIDUAL) != 0u;
  const uint32_t mc[2] = {M, C}, c1[1] = {C}, hc[2] = {H, C}, ch[2] = {C, H};

  AfmMetalPairSwigluDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.M = M; desc.C = C; desc.H = H;
  desc.eps = attr.eps;

  if (!validate_buffer_view_shape(inputs[0], dtype, 2u, mc, dev, "x", desc.x, st) ||
      !validate_opt_span_shape(inputs[1], has_ln, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_gamma", desc.ln_gamma, st) ||
      !validate_opt_span_shape(inputs[2], has_ln_b, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_beta", desc.ln_beta, st) ||
      !validate_buffer_view_shape(inputs[3], dtype, 2u, hc, dev, "w_gate", desc.w_gate, st) ||
      !validate_buffer_view_shape(inputs[4], dtype, 2u, hc, dev, "w_value", desc.w_value, st) ||
      !validate_buffer_view_shape(inputs[5], dtype, 2u, ch, dev, "w_down", desc.w_down, st) ||
      !validate_buffer_view_shape(outputs[0], dtype, 2u, mc, dev, "out", desc.out, st)) return st;
  if (n_in > 6u) {
    if (!validate_opt_span_shape(inputs[6], has_b_down, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "b_down", desc.b_down, st)) return st;
  } else if (has_b_down) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing b_down");
  if (n_in > 7u) {
    if (!validate_opt_span_shape(inputs[7], has_res, dtype, 2u, mc, dev, "residual", desc.residual, st)) return st;
  } else if (has_res) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing residual");

  const uint64_t need_sc = afm_metal_pair_swiglu_scratch_bytes_v1(&desc);
  if (n_out > 1u && need_sc > 0u) {
    if (!validate_u8_scratch_output(outputs[1], need_sc, dev, desc.scratch, st)) return st;
  } else if (n_in > 8u && !view_eff_absent(inputs[8]) && need_sc > 0u) {
    if (!validate_scratch_view(inputs[8], dtype, need_sc, dev, desc.scratch, st)) return st;
  }
  return propagate_core_status(afm_metal_pair_swiglu_v1(enc, &desc), "afm_metal_pair_swiglu_v1");
}

AfmJaxMetalStatusV1 dispatch_atom_window_attn(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalAtomWindowAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected atom_window_attn backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_AWATTN_FLAG_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || attr.reserved1 != 0u || attr.reserved2 != 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalAtomWindowAttrV1");
  }
  if (inputs == nullptr || n_in < 3u || n_in > 6u || outputs == nullptr || n_out < 1u || n_out > 2u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "atom_window_attn expects 3..6 inputs and 1..2 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype)) {
    return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "atom_window_attn supports FP32/FP16/BF16");
  }
  const bool is_swa = (attr.flags & AFM_JAX_METAL_AWATTN_FLAG_SLIDING_WINDOW) != 0u;
  const bool has_bias = (attr.flags & AFM_JAX_METAL_AWATTN_FLAG_HAS_BIAS) != 0u;
  const bool bias_bhqk = (attr.flags & AFM_JAX_METAL_AWATTN_FLAG_BIAS_BHQK) != 0u;
  const bool has_mask = (attr.flags & AFM_JAX_METAL_AWATTN_FLAG_HAS_MASK) != 0u;
  const bool has_gate = (attr.flags & AFM_JAX_METAL_AWATTN_FLAG_HAS_GATE) != 0u;
  const bool write_lse = (attr.flags & AFM_JAX_METAL_AWATTN_FLAG_WRITE_LSE) != 0u;

  AfmMetalAtomWindowAttnDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.window_radius = attr.window_radius;
  desc.scale = attr.scale;

  if (is_swa) {
    if (inputs[0].rank != 4u) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "SWA requires rank-4 q[B,L,H,D]");
    const uint32_t B = inputs[0].dims[0], L = inputs[0].dims[1], H = inputs[0].dims[2], D = inputs[0].dims[3];
    desc.B = B; desc.N_win = 1u; desc.L = L; desc.W_q = L; desc.W_k = L; desc.H = H; desc.D = D;
    const uint32_t q_d[4] = {B, L, H, D};
    const uint32_t b_d[4] = {B, bias_bhqk ? H : L, L, bias_bhqk ? L : H};
    const uint32_t m_d[2] = {B, L};
    const uint32_t l_d[3] = {B, L, H};
    if (!validate_buffer_view_shape(inputs[0], dtype, 4u, q_d, dev, "q", desc.q, st) ||
        !validate_buffer_view_shape(inputs[1], dtype, 4u, q_d, dev, "k", desc.k, st) ||
        !validate_buffer_view_shape(inputs[2], dtype, 4u, q_d, dev, "v", desc.v, st) ||
        !validate_buffer_view_shape(outputs[0], dtype, 4u, q_d, dev, "out", desc.out, st)) return st;
    if (n_in > 3u && !validate_opt_span_shape(inputs[3], has_bias, dtype, 4u, b_d, dev, "pair_bias", desc.pair_bias, st)) return st;
    if (n_in > 4u && !validate_opt_span_shape(inputs[4], has_mask, AFM_JAX_METAL_DTYPE_FP32, 2u, m_d, dev, "mask", desc.mask, st)) return st;
    if (n_in > 5u && !validate_opt_span_shape(inputs[5], has_gate, dtype, 4u, q_d, dev, "gate", desc.gate, st)) return st;
    if (n_out > 1u && !validate_opt_span_shape(outputs[1], write_lse, AFM_JAX_METAL_DTYPE_FP32, 3u, l_d, dev, "lse", desc.lse, st)) return st;
  } else {
    if (inputs[0].rank != 5u || inputs[1].rank != 5u) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Block-local atom_window_attn requires rank-5 q/k/v");
    }
    const uint32_t B = inputs[0].dims[0], Nw = inputs[0].dims[1], Wq = inputs[0].dims[2], H = inputs[0].dims[3], D = inputs[0].dims[4];
    const uint32_t Wk = inputs[1].dims[2];
    desc.B = B; desc.N_win = Nw; desc.W_q = Wq; desc.W_k = Wk; desc.H = H; desc.D = D;
    const uint32_t q_d[5] = {B, Nw, Wq, H, D};
    const uint32_t k_d[5] = {B, Nw, Wk, H, D};
    const uint32_t b_d[5] = {B, Nw, bias_bhqk ? H : Wq, bias_bhqk ? Wq : Wk, bias_bhqk ? Wk : H};
    const uint32_t m_d[3] = {B, Nw, Wk};
    const uint32_t l_d[4] = {B, Nw, Wq, H};
    if (!validate_buffer_view_shape(inputs[0], dtype, 5u, q_d, dev, "q", desc.q, st) ||
        !validate_buffer_view_shape(inputs[1], dtype, 5u, k_d, dev, "k", desc.k, st) ||
        !validate_buffer_view_shape(inputs[2], dtype, 5u, k_d, dev, "v", desc.v, st) ||
        !validate_buffer_view_shape(outputs[0], dtype, 5u, q_d, dev, "out", desc.out, st)) return st;
    if (n_in > 3u && !validate_opt_span_shape(inputs[3], has_bias, dtype, 5u, b_d, dev, "pair_bias", desc.pair_bias, st)) return st;
    if (n_in > 4u && !validate_opt_span_shape(inputs[4], has_mask, AFM_JAX_METAL_DTYPE_FP32, 3u, m_d, dev, "mask", desc.mask, st)) return st;
    if (n_in > 5u && !validate_opt_span_shape(inputs[5], has_gate, dtype, 5u, q_d, dev, "gate", desc.gate, st)) return st;
    if (n_out > 1u && !validate_opt_span_shape(outputs[1], write_lse, AFM_JAX_METAL_DTYPE_FP32, 4u, l_d, dev, "lse", desc.lse, st)) return st;
  }
  if ((has_bias && desc.pair_bias.buffer == nullptr) ||
      (has_mask && desc.mask.buffer == nullptr) ||
      (has_gate && desc.gate.buffer == nullptr) ||
      (write_lse && desc.lse.buffer == nullptr)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing slot required by atom_window_attn flags");
  }
  return propagate_named_err(
      afm_metal_atom_window_attn_v1(enc, &desc),
      "afm_metal_atom_window_attn_v1",
      afm_metal_diffusion_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_horn_align(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalHornAlignAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected horn_align backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_HORN_FLAG_VALID_MASK) != 0u || attr.reserved0 != 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalHornAlignAttrV1");
  }
  if (inputs == nullptr || n_in < 2u || n_in > 3u || outputs == nullptr || n_out < 1u || n_out > 3u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "horn_align expects 2..3 inputs and 1..3 outputs");
  }
  if (inputs[0].dtype != AFM_JAX_METAL_DTYPE_FP32 || inputs[0].rank != 3u || inputs[0].dims[2] != 3u) {
    return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "horn_align expects FP32 [B,N,3]");
  }
  const uint32_t B = inputs[0].dims[0], N = inputs[0].dims[1];
  const bool has_w = (attr.flags & AFM_JAX_METAL_HORN_FLAG_HAS_WEIGHTS) != 0u;
  const bool wr_rot = (attr.flags & AFM_JAX_METAL_HORN_FLAG_WRITE_ROT) != 0u;
  const bool wr_tr = (attr.flags & AFM_JAX_METAL_HORN_FLAG_WRITE_TRANS) != 0u;
  const uint32_t p_d[3] = {B, N, 3u}, w_d[2] = {B, N}, r_d[3] = {B, 3u, 3u}, t_d[2] = {B, 3u};

  AfmMetalHornAlignDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = AFM_METAL_DTYPE_FP32;
  desc.flags = attr.flags;
  desc.B = B; desc.N = N;

  if (!validate_buffer_view_shape(inputs[0], AFM_JAX_METAL_DTYPE_FP32, 3u, p_d, dev, "x_src", desc.x_src, st) ||
      !validate_buffer_view_shape(inputs[1], AFM_JAX_METAL_DTYPE_FP32, 3u, p_d, dev, "x_dst", desc.x_dst, st) ||
      !validate_buffer_view_shape(outputs[0], AFM_JAX_METAL_DTYPE_FP32, 3u, p_d, dev, "x_aligned", desc.x_aligned, st)) return st;
  if (n_in > 2u && !validate_opt_span_shape(inputs[2], has_w, AFM_JAX_METAL_DTYPE_FP32, 2u, w_d, dev, "weights", desc.weights, st)) return st;
  if (n_out > 1u && !validate_opt_span_shape(outputs[1], wr_rot, AFM_JAX_METAL_DTYPE_FP32, 3u, r_d, dev, "rot_out", desc.rot_out, st)) return st;
  if (n_out > 2u && !validate_opt_span_shape(outputs[2], wr_tr, AFM_JAX_METAL_DTYPE_FP32, 2u, t_d, dev, "trans_out", desc.trans_out, st)) return st;
  if ((has_w && desc.weights.buffer == nullptr) ||
      (wr_rot && desc.rot_out.buffer == nullptr) ||
      (wr_tr && desc.trans_out.buffer == nullptr)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Missing slot required by horn_align flags");
  }
  return propagate_named_err(
      afm_metal_horn_align_v1(enc, &desc),
      "afm_metal_horn_align_v1",
      afm_metal_diffusion_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_pairformer_stack(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc_obj,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalPairformerStackAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st)) return st;
  if ((attr.flags & ~AFM_JAX_METAL_PF_FLAG_VALID_MASK) != 0u ||
      !is_float_compute_dtype(attr.dtype) ||
      attr.n_blocks == 0u || attr.n_blocks > 128u || attr.n_passes == 0u ||
      attr.header_inputs != AFM_JAX_METAL_PF_HEADER_SLOTS) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalPairformerStackAttrV1");
  }
  const uint32_t expected_slots =
      AFM_JAX_METAL_PF_HEADER_SLOTS + attr.n_blocks * AFM_JAX_METAL_PF_BLOCK_STRIDE;
  SlotResolver sr{};
  if (!load_slot_table(cfg, cfg_len, sizeof(attr), expected_slots, attr.slot_table_len, n_in, inputs, sr, st)) {
    return st;
  }
  const bool has_single = (attr.flags & AFM_JAX_METAL_PF_FLAG_HAS_SINGLE) != 0u;
  const bool has_pm = (attr.flags & AFM_JAX_METAL_PF_FLAG_HAS_PAIR_MASK) != 0u;
  const bool has_sm = (attr.flags & AFM_JAX_METAL_PF_FLAG_HAS_SEQ_MASK) != 0u;
  const bool pair_relu = (attr.flags & AFM_JAX_METAL_PF_FLAG_TRANS_IS_RELU) != 0u;
  const bool single_relu = (attr.flags & AFM_JAX_METAL_PF_FLAG_SINGLE_IS_RELU) != 0u;
  const uint32_t need_out = has_single ? 3u : 2u;
  if (outputs == nullptr || n_out != need_out) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "pairformer_stack unexpected output arity");
  }

  const uint32_t z_d[4] = {attr.B, attr.L, attr.L, attr.C_z};
  const uint32_t s_d[3] = {attr.B, attr.L, attr.C_s};
  const uint32_t pm_d[3] = {attr.B, attr.L, attr.L};
  const uint32_t sm_d[2] = {attr.B, attr.L};
  AfmMetalSpanV1 z_in{}, s_in{}, z_out{}, s_out{}, pm{}, sm{}, ws{};
  AfmJaxMetalBufferViewV1 hv{};
  if (!sr.get(0u, hv, st) || !validate_buffer_view_shape(hv, attr.dtype, 4u, z_d, dev, "z_in", z_in, st)) return st;
  if (!sr.get(1u, hv, st) || !validate_opt_span_shape(hv, has_single, attr.dtype, 3u, s_d, dev, "s_in", s_in, st)) return st;
  if (!sr.get(2u, hv, st) || !validate_opt_span_shape(hv, has_pm, AFM_JAX_METAL_DTYPE_FP32, 3u, pm_d, dev, "pair_mask", pm, st)) return st;
  if (!sr.get(3u, hv, st) || !validate_opt_span_shape(hv, has_sm, AFM_JAX_METAL_DTYPE_FP32, 2u, sm_d, dev, "seq_mask", sm, st)) return st;
  if (!validate_buffer_view_shape(outputs[0], attr.dtype, 4u, z_d, dev, "z_out", z_out, st)) return st;
  if (has_single && !validate_buffer_view_shape(outputs[1], attr.dtype, 3u, s_d, dev, "s_out", s_out, st)) return st;

  std::vector<AfmMetalPairformerBlockV1> blocks(attr.n_blocks);
  const bool has_ta = (attr.H_ta != 0u || attr.D_ta != 0u);
  uint32_t cursor = AFM_JAX_METAL_PF_HEADER_SLOTS;
  for (uint32_t i = 0u; i < attr.n_blocks; ++i) {
    auto& b = blocks[i];
    if (!bind_trimul_weights(sr, cursor, attr.dtype, attr.C_z, attr.C_m, dev, b.tm_out, st) ||
        !bind_trimul_weights(sr, cursor, attr.dtype, attr.C_z, attr.C_m, dev, b.tm_in, st) ||
        !bind_triattn_weights(sr, cursor, attr.dtype, attr.C_z, attr.H_ta, attr.D_ta, has_ta, dev, b.ta_start, st) ||
        !bind_triattn_weights(sr, cursor, attr.dtype, attr.C_z, attr.H_ta, attr.D_ta, has_ta, dev, b.ta_end, st) ||
        !bind_trans_weights(sr, cursor, attr.dtype, attr.C_z, attr.H_z_ff, pair_relu, true, dev, b.pair_trans, st) ||
        !bind_single_apb_weights(sr, cursor, attr.dtype, attr.C_s, attr.C_z, attr.H_s, attr.D_s, has_single, dev, b.single_apb, st) ||
        !bind_trans_weights(sr, cursor, attr.dtype, attr.C_s, attr.H_s_ff, single_relu, has_single, dev, b.single_trans, st)) {
      return st;
    }
  }

  AfmMetalPairformerStackDescV1 desc{};
  desc.abi_version = AFM_METAL_ABI_VERSION;
  desc.struct_size = sizeof(desc);
  desc.B = attr.B; desc.L = attr.L;
  desc.C_z = attr.C_z; desc.C_m = attr.C_m;
  desc.H_ta = attr.H_ta; desc.D_ta = attr.D_ta; desc.H_z_ff = attr.H_z_ff;
  desc.C_s = attr.C_s; desc.H_s = attr.H_s; desc.D_s = attr.D_s; desc.H_s_ff = attr.H_s_ff;
  desc.n_blocks = attr.n_blocks; desc.n_passes = attr.n_passes;
  desc.dtype = attr.dtype; desc.flags = attr.flags; desc.eps = attr.eps;
  desc.blocks = blocks.data();
  desc.z_inout = z_out;
  desc.s_inout = s_out;
  desc.pair_mask = pm;
  desc.seq_mask = sm;

  const uint64_t need_ws = afm_metal_pairformer_workspace_bytes_v1(&desc);
  if (need_ws == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Unsupported pairformer_stack configuration");
  if (!validate_u8_scratch_output(outputs[has_single ? 2u : 1u], need_ws, dev, ws, st)) return st;
  desc.workspace = ws;

  const uint64_t eb = dtype_elem_bytes(attr.dtype);
  const uint64_t z_bytes = uint64_t(attr.B) * attr.L * attr.L * attr.C_z * eb;
  const uint64_t s_bytes = uint64_t(attr.B) * attr.L * attr.C_s * eb;
  bool did_copy = false;
  if (!spans_exact_equal(z_in, z_out)) {
    st = encode_gpu_copy(dev, enc_obj, z_in, z_out, z_bytes);
    if (st != AFM_JAX_METAL_OK) return st;
    did_copy = true;
  }
  if (has_single && !spans_exact_equal(s_in, s_out)) {
    st = encode_gpu_copy(dev, enc_obj, s_in, s_out, s_bytes);
    if (st != AFM_JAX_METAL_OK) return st;
    did_copy = true;
  }
  if (did_copy) {
    [enc_obj memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  return propagate_core_status(
      afm_metal_pairformer_stack_v1((__bridge void*)enc_obj, &desc),
      "afm_metal_pairformer_stack_v1");
}

AfmJaxMetalStatusV1 dispatch_msa_stack(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc_obj,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalMsaStackAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st)) return st;
  if ((attr.flags & ~AFM_JAX_METAL_MSA_STACK_FLAG_VALID_MASK) != 0u ||
      !is_float_compute_dtype(attr.dtype) ||
      attr.n_blocks == 0u || attr.n_blocks > 128u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalMsaStackAttrV1");
  }
  const uint32_t expected_slots =
      AFM_JAX_METAL_MSA_HEADER_SLOTS + attr.n_blocks * AFM_JAX_METAL_MSA_BLOCK_STRIDE;
  SlotResolver sr{};
  if (!load_slot_table(cfg, cfg_len, sizeof(attr), expected_slots, attr.slot_table_len, n_in, inputs, sr, st)) {
    return st;
  }
  if (outputs == nullptr || n_out != 3u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "msa_stack expects 3 outputs (m_out, z_out, scratch)");
  }
  const bool has_mm = (attr.flags & AFM_JAX_METAL_MSA_STACK_FLAG_HAS_MSA_MASK) != 0u;
  const bool has_pm = (attr.flags & AFM_JAX_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK) != 0u;
  const bool has_sm = (attr.flags & AFM_JAX_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK) != 0u;
  const bool skip_last_msa = (attr.flags & AFM_JAX_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA) != 0u;
  const bool pair_relu = (attr.flags & AFM_JAX_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU) != 0u;
  const bool msa_relu = (attr.flags & AFM_JAX_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU) != 0u;
  const bool has_ta = (attr.H_ta != 0u || attr.D_ta != 0u);

  const uint32_t m_d[4] = {attr.B, attr.S, attr.L, attr.C_m};
  const uint32_t z_d[4] = {attr.B, attr.L, attr.L, attr.C_z};
  const uint32_t mm_d[3] = {attr.B, attr.S, attr.L};
  const uint32_t pm_d[3] = {attr.B, attr.L, attr.L};
  const uint32_t sm_d[2] = {attr.B, attr.L};
  AfmMetalSpanV1 m_in{}, z_in{}, mm{}, pm{}, sm{}, m_out{}, z_out{}, ws{};
  AfmJaxMetalBufferViewV1 hv{};
  if (!sr.get(0u, hv, st) || !validate_buffer_view_shape(hv, attr.dtype, 4u, m_d, dev, "m_in", m_in, st)) return st;
  if (!sr.get(1u, hv, st) || !validate_buffer_view_shape(hv, attr.dtype, 4u, z_d, dev, "z_in", z_in, st)) return st;
  if (!sr.get(2u, hv, st) || !validate_opt_span_shape(hv, has_mm, AFM_JAX_METAL_DTYPE_FP32, 3u, mm_d, dev, "msa_mask", mm, st)) return st;
  if (!sr.get(3u, hv, st) || !validate_opt_span_shape(hv, has_pm, AFM_JAX_METAL_DTYPE_FP32, 3u, pm_d, dev, "pair_mask", pm, st)) return st;
  if (!sr.get(4u, hv, st) || !validate_opt_span_shape(hv, has_sm, AFM_JAX_METAL_DTYPE_FP32, 2u, sm_d, dev, "seq_mask", sm, st)) return st;
  if (!validate_buffer_view_shape(outputs[0], attr.dtype, 4u, m_d, dev, "m_out", m_out, st) ||
      !validate_buffer_view_shape(outputs[1], attr.dtype, 4u, z_d, dev, "z_out", z_out, st)) return st;

  std::vector<AfmMetalMsaBlockV1> blocks(attr.n_blocks);
  uint32_t cursor = AFM_JAX_METAL_MSA_HEADER_SLOTS;
  for (uint32_t i = 0u; i < attr.n_blocks; ++i) {
    auto& b = blocks[i];
    const bool req_msa = !(skip_last_msa && (i + 1u == attr.n_blocks));
    if (!bind_opm_weights(sr, cursor, attr.dtype, attr.C_m, attr.C_o, attr.C_z, dev, b.opm, st) ||
        !bind_pwa_weights(sr, cursor, attr.dtype, attr.C_m, attr.C_z, attr.H_pwa, attr.D_pwa, req_msa, dev, b.pwa, st) ||
        !bind_trans_weights(sr, cursor, attr.dtype, attr.C_m, attr.H_m_ff, msa_relu, req_msa, dev, b.msa_trans, st) ||
        !bind_trimul_weights(sr, cursor, attr.dtype, attr.C_z, attr.C_tm, dev, b.tm_out, st) ||
        !bind_trimul_weights(sr, cursor, attr.dtype, attr.C_z, attr.C_tm, dev, b.tm_in, st) ||
        !bind_triattn_weights(sr, cursor, attr.dtype, attr.C_z, attr.H_ta, attr.D_ta, has_ta, dev, b.ta_start, st) ||
        !bind_triattn_weights(sr, cursor, attr.dtype, attr.C_z, attr.H_ta, attr.D_ta, has_ta, dev, b.ta_end, st) ||
        !bind_trans_weights(sr, cursor, attr.dtype, attr.C_z, attr.H_z_ff, pair_relu, true, dev, b.pair_trans, st)) {
      return st;
    }
  }

  AfmMetalMsaStackDescV1 desc{};
  desc.abi_version = AFM_METAL_ABI_VERSION;
  desc.struct_size = sizeof(desc);
  desc.B = attr.B; desc.S = attr.S; desc.L = attr.L;
  desc.C_m = attr.C_m; desc.C_z = attr.C_z; desc.C_o = attr.C_o;
  desc.H_pwa = attr.H_pwa; desc.D_pwa = attr.D_pwa; desc.H_m_ff = attr.H_m_ff;
  desc.C_tm = attr.C_tm; desc.H_ta = attr.H_ta; desc.D_ta = attr.D_ta; desc.H_z_ff = attr.H_z_ff;
  desc.chunk_s = attr.chunk_s; desc.n_blocks = attr.n_blocks;
  desc.dtype = attr.dtype; desc.flags = attr.flags;
  desc.eps = attr.eps; desc.opm_eps = attr.opm_eps;
  desc.blocks = blocks.data();
  desc.m_inout = m_out; desc.z_inout = z_out;
  desc.msa_mask = mm; desc.pair_mask = pm; desc.seq_mask = sm;

  const uint64_t need_ws = afm_metal_msa_stack_scratch_bytes_v1(&desc);
  if (need_ws == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Unsupported msa_stack configuration");
  if (!validate_u8_scratch_output(outputs[2], need_ws, dev, ws, st)) return st;
  desc.workspace = ws;

  const uint64_t eb = dtype_elem_bytes(attr.dtype);
  const uint64_t m_bytes = uint64_t(attr.B) * attr.S * attr.L * attr.C_m * eb;
  const uint64_t z_bytes = uint64_t(attr.B) * attr.L * attr.L * attr.C_z * eb;
  bool did_copy = false;
  if (!spans_exact_equal(m_in, m_out)) {
    st = encode_gpu_copy(dev, enc_obj, m_in, m_out, m_bytes);
    if (st != AFM_JAX_METAL_OK) return st;
    did_copy = true;
  }
  if (!spans_exact_equal(z_in, z_out)) {
    st = encode_gpu_copy(dev, enc_obj, z_in, z_out, z_bytes);
    if (st != AFM_JAX_METAL_OK) return st;
    did_copy = true;
  }
  if (did_copy) {
    [enc_obj memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  return propagate_named_err(
      afm_metal_msa_stack_v1((__bridge void*)dev, (__bridge void*)enc_obj, &desc),
      "afm_metal_msa_stack_v1",
      afm_metal_msa_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_diff_transformer(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc_obj,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalDiffTransformerAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st)) return st;
  if ((attr.flags & ~AFM_JAX_METAL_DTRANS_FLAG_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || !is_float_compute_dtype(attr.dtype) ||
      attr.n_blocks == 0u || attr.n_blocks > 128u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalDiffTransformerAttrV1");
  }
  const uint32_t expected_slots =
      AFM_JAX_METAL_DTRANS_HEADER_SLOTS + attr.n_blocks * AFM_JAX_METAL_DTRANS_BLOCK_STRIDE;
  SlotResolver sr{};
  if (!load_slot_table(cfg, cfg_len, sizeof(attr), expected_slots, attr.slot_table_len, n_in, inputs, sr, st)) {
    return st;
  }
  if (outputs == nullptr || n_out != 2u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "diff_transformer expects 2 outputs (a_out, scratch)");
  }
  const bool has_z = (attr.flags & AFM_JAX_METAL_DTRANS_FLAG_HAS_Z) != 0u;
  const bool has_hoisted = (attr.flags & AFM_JAX_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS) != 0u;
  const bool bias_bhll = (attr.flags & AFM_JAX_METAL_DTRANS_FLAG_BIAS_BHLL) != 0u;
  const bool has_sm = (attr.flags & AFM_JAX_METAL_DTRANS_FLAG_HAS_SEQ_MASK) != 0u;
  if (has_z && has_hoisted) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "diff_transformer cannot set both HAS_Z and HAS_HOISTED_BIAS");
  }
  if (bias_bhll && !has_hoisted) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "BIAS_BHLL requires HAS_HOISTED_BIAS");
  }

  const uint32_t a_d[3] = {attr.B, attr.L, attr.C_a};
  const uint32_t s_d[3] = {attr.B, attr.L, attr.C_s};
  const uint32_t z_d[4] = {attr.B, attr.L, attr.L, attr.C_z};
  const uint32_t h_d[5] = {attr.B, attr.n_blocks, bias_bhll ? attr.H : attr.L, attr.L, bias_bhll ? attr.L : attr.H};
  const uint32_t sm_d[2] = {attr.B, attr.L};
  AfmMetalSpanV1 a_in{}, s_cond{}, z_or_bias{}, sm{}, a_out{}, ws{};
  AfmJaxMetalBufferViewV1 hv{};
  if (!sr.get(0u, hv, st) || !validate_buffer_view_shape(hv, attr.dtype, 3u, a_d, dev, "a_in", a_in, st)) return st;
  if (!sr.get(1u, hv, st) || !validate_buffer_view_shape(hv, attr.dtype, 3u, s_d, dev, "s_cond", s_cond, st)) return st;
  if (!sr.get(2u, hv, st)) return st;
  if (has_z) {
    if (!validate_buffer_view_shape(hv, attr.dtype, 4u, z_d, dev, "z_in", z_or_bias, st)) return st;
  } else if (has_hoisted) {
    if (!validate_buffer_view_shape(hv, attr.dtype, 5u, h_d, dev, "hoisted_bias", z_or_bias, st)) return st;
  } else if (!view_eff_absent(hv)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected z_or_bias when neither HAS_Z nor HAS_HOISTED_BIAS is set");
  }
  if (!sr.get(3u, hv, st) || !validate_opt_span_shape(hv, has_sm, AFM_JAX_METAL_DTYPE_FP32, 2u, sm_d, dev, "seq_mask", sm, st)) return st;
  if (!validate_buffer_view_shape(outputs[0], attr.dtype, 3u, a_d, dev, "a_out", a_out, st)) return st;

  const uint32_t HD = attr.H * attr.D;
  const uint32_t cs1[1] = {attr.C_s}, ca1[1] = {attr.C_a}, cz1[1] = {attr.C_z}, hd1[1] = {HD};
  const uint32_t cas[2] = {attr.C_a, attr.C_s}, hcz[2] = {attr.H, attr.C_z};
  const uint32_t hdca[2] = {HD, attr.C_a}, cahd[2] = {attr.C_a, HD};
  const uint32_t hffca[2] = {attr.H_ff, attr.C_a}, cahff[2] = {attr.C_a, attr.H_ff};
  std::vector<AfmMetalDiffTransformerBlockV1> blocks(attr.n_blocks);
  uint32_t cursor = AFM_JAX_METAL_DTRANS_HEADER_SLOTS;
  for (uint32_t i = 0u; i < attr.n_blocks; ++i) {
    auto& b = blocks[i];
    AfmJaxMetalBufferViewV1 v{};
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cs1, dev, "dt.attn_s_ln_g", b.attn_s_ln_g, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cs1, dev, "dt.attn_s_ln_b", b.attn_s_ln_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cas, dev, "dt.attn_w_s", b.attn_w_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.attn_b_s", b.attn_b_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cas, dev, "dt.attn_w_b", b.attn_w_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.attn_b_b", b.attn_b_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "dt.z_ln_g", b.z_ln_g, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cz1, dev, "dt.z_ln_b", b.z_ln_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, has_z, attr.dtype, 2u, hcz, dev, "dt.w_pb", b.w_pb, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, hdca, dev, "dt.w_q", b.w_q, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, hd1, dev, "dt.b_q", b.b_q, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, hdca, dev, "dt.w_k", b.w_k, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, hdca, dev, "dt.w_v", b.w_v, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 2u, hdca, dev, "dt.w_g", b.w_g, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cahd, dev, "dt.w_o", b.w_o, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.b_o", b.b_o, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cas, dev, "dt.w_ag", b.w_ag, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.b_ag", b.b_ag, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cs1, dev, "dt.ffn_s_ln_g", b.ffn_s_ln_g, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, AFM_JAX_METAL_DTYPE_FP32, 1u, cs1, dev, "dt.ffn_s_ln_b", b.ffn_s_ln_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cas, dev, "dt.ffn_w_s", b.ffn_w_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.ffn_b_s", b.ffn_b_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cas, dev, "dt.ffn_w_b", b.ffn_w_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.ffn_b_b", b.ffn_b_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, hffca, dev, "dt.ffn_w_gate", b.ffn_w_gate, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, hffca, dev, "dt.ffn_w_val", b.ffn_w_val, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cahff, dev, "dt.ffn_w_down", b.ffn_w_down, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.ffn_b_down", b.ffn_b_down, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, attr.dtype, 2u, cas, dev, "dt.ffn_w_tg", b.ffn_w_tg, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, attr.dtype, 1u, ca1, dev, "dt.ffn_b_tg", b.ffn_b_tg, st)) return st;
  }

  AfmMetalDiffTransformerDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = attr.dtype;
  desc.flags = attr.flags;
  desc.B = attr.B; desc.L = attr.L;
  desc.C_a = attr.C_a; desc.C_s = attr.C_s; desc.C_z = attr.C_z;
  desc.H = attr.H; desc.D = attr.D; desc.H_ff = attr.H_ff;
  desc.n_blocks = attr.n_blocks;
  desc.eps_a = attr.eps_a; desc.eps_s = attr.eps_s; desc.scale = attr.scale;
  desc.blocks = blocks.data();
  desc.a_inout = a_out;
  desc.s_cond = s_cond;
  desc.z_or_bias = z_or_bias;
  desc.seq_mask = sm;

  const uint64_t need_ws = afm_metal_diff_transformer_scratch_bytes_v1(&desc);
  if (need_ws == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Unsupported diff_transformer configuration");
  if (!validate_u8_scratch_output(outputs[1], need_ws, dev, ws, st)) return st;
  desc.workspace = ws;

  const uint64_t eb = dtype_elem_bytes(attr.dtype);
  const uint64_t a_bytes = uint64_t(attr.B) * attr.L * attr.C_a * eb;
  if (!spans_exact_equal(a_in, a_out)) {
    st = encode_gpu_copy(dev, enc_obj, a_in, a_out, a_bytes);
    if (st != AFM_JAX_METAL_OK) return st;
    [enc_obj memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  return propagate_named_err(
      afm_metal_diff_transformer_v1((__bridge void*)enc_obj, &desc),
      "afm_metal_diff_transformer_v1",
      afm_metal_diffusion_last_error_v1());
}

// ---------------------------------------------------------------------------
// Wave 4J handlers: Backward/VJP, Flash-IPA v2, and StructureModule forward
// ---------------------------------------------------------------------------

bool check_no_overlap_batch(
    const AfmMetalSpanV1* outputs,
    size_t n_out,
    const AfmMetalSpanV1* inputs,
    size_t n_in,
    const AfmMetalSpanV1& scratch,
    const char* op_name,
    AfmJaxMetalStatusV1& err_out) {
  for (size_t i = 0u; i < n_out; ++i) {
    if (outputs[i].buffer == nullptr || outputs[i].bytes == 0u) continue;
    for (size_t j = i + 1u; j < n_out; ++j) {
      if (spans_overlap(outputs[i], outputs[j])) {
        err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                       std::string("Overlapping outputs in ") + op_name);
        return false;
      }
    }
    for (size_t j = 0u; j < n_in; ++j) {
      if (spans_overlap(outputs[i], inputs[j])) {
        err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                       std::string("Output overlaps input in ") + op_name);
        return false;
      }
    }
    if (spans_overlap(outputs[i], scratch)) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                     std::string("Output overlaps scratch in ") + op_name);
      return false;
    }
  }
  if (scratch.buffer != nullptr && scratch.bytes > 0u) {
    for (size_t j = 0u; j < n_in; ++j) {
      if (spans_overlap(inputs[j], scratch)) {
        err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                       std::string("Input overlaps scratch in ") + op_name);
        return false;
      }
    }
  }
  return true;
}

bool bind_grad_span(
    const AfmJaxMetalBufferViewV1& v,
    bool want,
    uint32_t expected_dtype,
    uint32_t expected_rank,
    const uint32_t* expected_dims,
    id<MTLDevice> dev,
    const char* name,
    AfmMetalSpanV1& out_span,
    AfmJaxMetalStatusV1& err_out) {
  if (!want) {
    if (!view_eff_absent(v)) {
      err_out = fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                     std::string("Unexpected non-empty disabled gradient slot ") + name);
      return false;
    }
    out_span = span_empty_v1();
    return true;
  }
  return validate_buffer_view_shape(v, expected_dtype, expected_rank, expected_dims, dev, name, out_span, err_out);
}

AfmJaxMetalStatusV1 dispatch_triattn_bwd(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalTriAttnBwdAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected triattn_bwd backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_TRIATTN_FLAG_VALID_MASK) != 0u ||
      (attr.grad_mask & ~AFM_JAX_METAL_ATTN_BWD_GRAD_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || !std::isfinite(attr.scale)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalTriAttnBwdAttrV1");
  }
  if (inputs == nullptr || n_in != 9u || outputs == nullptr || n_out < 5u || n_out > 6u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "triattn_bwd expects 9 inputs and 5..6 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype) || inputs[0].rank != 5u || !view_trailing_dims_zero(inputs[0])) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "triattn_bwd expects rank-5 float q[B,L,L,H,D]");
  }
  const uint32_t B = inputs[0].dims[0], L = inputs[0].dims[1], L2 = inputs[0].dims[2];
  const uint32_t H = inputs[0].dims[3], D = inputs[0].dims[4];
  if (B == 0u || L == 0u || L != L2 || H == 0u || D == 0u || H > 32u || D > 64u) {
    return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "triattn_bwd requires square L, H<=32, D<=64");
  }
  const bool has_bias = (attr.flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS) != 0u;
  const bool bias_bhlh = (attr.flags & AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH) != 0u;
  const bool bias_tr = (attr.flags & AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE) != 0u;
  const bool has_mask = (attr.flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK) != 0u;
  const bool has_gate = (attr.flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE) != 0u;
  if ((bias_bhlh || bias_tr) && !has_bias) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "BIAS_BHLH/BIAS_TRANSPOSE require HAS_BIAS");
  }
  const bool want_dq = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DQ) != 0u;
  const bool want_dk = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DK) != 0u;
  const bool want_dv = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DV) != 0u;
  const bool want_db = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DBIAS) != 0u;
  const bool want_dg = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DGATE) != 0u;
  if ((want_db && !has_bias) || (want_dg && !has_gate)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "d_pair_bias/d_gate requested without HAS_BIAS/HAS_GATE");
  }

  const uint32_t qkv_d[5] = {B, L, L, H, D};
  const uint32_t bias_d[4] = {B, bias_bhlh ? H : L, L, bias_bhlh ? L : H};
  const uint32_t mask_d[3] = {B, L, L};
  const uint32_t lse_d[4] = {B, L, L, H};

  AfmMetalTriAttnBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.B = B; desc.L = L; desc.H = H; desc.D = D;
  desc.scale = attr.scale;

  if (!validate_buffer_view_shape(inputs[0], dtype, 5u, qkv_d, dev, "q", desc.q, st) ||
      !validate_buffer_view_shape(inputs[1], dtype, 5u, qkv_d, dev, "k", desc.k, st) ||
      !validate_buffer_view_shape(inputs[2], dtype, 5u, qkv_d, dev, "v", desc.v, st) ||
      !validate_opt_span_shape(inputs[3], has_bias, dtype, 4u, bias_d, dev, "pair_bias", desc.pair_bias, st) ||
      !validate_opt_span_shape(inputs[4], has_mask, AFM_JAX_METAL_DTYPE_FP32, 3u, mask_d, dev, "mask", desc.mask, st) ||
      !validate_opt_span_shape(inputs[5], has_gate, dtype, 5u, qkv_d, dev, "gate", desc.gate, st) ||
      !validate_buffer_view_shape(inputs[6], dtype, 5u, qkv_d, dev, "out", desc.out, st) ||
      !validate_buffer_view_shape(inputs[7], AFM_JAX_METAL_DTYPE_FP32, 4u, lse_d, dev, "lse", desc.lse, st) ||
      !validate_buffer_view_shape(inputs[8], dtype, 5u, qkv_d, dev, "d_out", desc.d_out, st)) {
    return st;
  }
  if ((!has_bias && !view_eff_absent(inputs[3])) ||
      (!has_mask && !view_eff_absent(inputs[4])) ||
      (!has_gate && !view_eff_absent(inputs[5]))) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected optional input in triattn_bwd");
  }
  if (!bind_grad_span(outputs[0], want_dq, dtype, 5u, qkv_d, dev, "d_q", desc.d_q, st) ||
      !bind_grad_span(outputs[1], want_dk, dtype, 5u, qkv_d, dev, "d_k", desc.d_k, st) ||
      !bind_grad_span(outputs[2], want_dv, dtype, 5u, qkv_d, dev, "d_v", desc.d_v, st) ||
      !bind_grad_span(outputs[3], want_db, dtype, 4u, bias_d, dev, "d_pair_bias", desc.d_pair_bias, st) ||
      !bind_grad_span(outputs[4], want_dg, dtype, 5u, qkv_d, dev, "d_gate", desc.d_gate, st)) {
    return st;
  }
  if (attr.grad_mask == 0u) return AFM_JAX_METAL_OK;

  const uint64_t need_sc = afm_metal_triattn_bwd_scratch_bytes_v1(&desc);
  if (need_sc == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Unsupported triattn_bwd shape/config");
  if (n_out < 6u) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "triattn_bwd requires scratch output[5]");
  if (!validate_u8_scratch_output(outputs[5], need_sc, dev, desc.scratch, st)) return st;

  const AfmMetalSpanV1 in_sp[9] = {
      desc.q, desc.k, desc.v, desc.pair_bias, desc.mask,
      desc.gate, desc.out, desc.lse, desc.d_out};
  const AfmMetalSpanV1 out_sp[5] = {
      desc.d_q, desc.d_k, desc.d_v, desc.d_pair_bias, desc.d_gate};
  if (!check_no_overlap_batch(out_sp, 5u, in_sp, 9u, desc.scratch, "triattn_bwd", st)) return st;

  return propagate_named_err(
      afm_metal_triattn_bwd_v1(enc, &desc),
      "afm_metal_triattn_bwd_v1",
      afm_metal_bwd_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_single_apb_bwd(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalSingleApbBwdAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected single_apb_bwd backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_SAPB_FLAG_VALID_MASK) != 0u ||
      (attr.grad_mask & ~AFM_JAX_METAL_ATTN_BWD_GRAD_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || !std::isfinite(attr.scale)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalSingleApbBwdAttrV1");
  }
  if (inputs == nullptr || n_in != 9u || outputs == nullptr || n_out < 5u || n_out > 6u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "single_apb_bwd expects 9 inputs and 5..6 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype) || inputs[0].rank != 4u || !view_trailing_dims_zero(inputs[0])) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "single_apb_bwd expects rank-4 float q[B,L,H,D]");
  }
  const uint32_t B = inputs[0].dims[0], L = inputs[0].dims[1];
  const uint32_t H = inputs[0].dims[2], D = inputs[0].dims[3];
  if (B == 0u || L == 0u || H == 0u || D == 0u || H > 32u || D > 128u) {
    return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "single_apb_bwd requires H<=32, D<=128, non-zero dims");
  }
  const bool has_bias = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_HAS_BIAS) != 0u;
  const bool has_mask = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_HAS_SEQ_MASK) != 0u;
  const bool has_gate = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_HAS_GATE) != 0u;
  const bool bhlh = (attr.flags & AFM_JAX_METAL_SAPB_FLAG_BIAS_BHLH) != 0u;
  if (bhlh && !has_bias) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "BIAS_BHLH requires HAS_BIAS");

  const bool want_dq = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DQ) != 0u;
  const bool want_dk = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DK) != 0u;
  const bool want_dv = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DV) != 0u;
  const bool want_db = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DBIAS) != 0u;
  const bool want_dg = (attr.grad_mask & AFM_JAX_METAL_ATTN_BWD_GRAD_DGATE) != 0u;
  if ((want_db && !has_bias) || (want_dg && !has_gate)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "d_pair_bias/d_gate requested without HAS_BIAS/HAS_GATE");
  }

  const uint32_t q_d[4] = {B, L, H, D};
  const uint32_t bias_d[4] = {B, bhlh ? H : L, L, bhlh ? L : H};
  const uint32_t mask_d[2] = {B, L};
  const uint32_t lse_d[3] = {B, L, H};

  AfmMetalSingleApbBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.B = B; desc.L = L; desc.H = H; desc.D = D;
  desc.scale = attr.scale;

  if (!validate_buffer_view_shape(inputs[0], dtype, 4u, q_d, dev, "q", desc.q, st) ||
      !validate_buffer_view_shape(inputs[1], dtype, 4u, q_d, dev, "k", desc.k, st) ||
      !validate_buffer_view_shape(inputs[2], dtype, 4u, q_d, dev, "v", desc.v, st) ||
      !validate_opt_span_shape(inputs[3], has_bias, dtype, 4u, bias_d, dev, "pair_bias", desc.pair_bias, st) ||
      !validate_opt_span_shape(inputs[4], has_mask, AFM_JAX_METAL_DTYPE_FP32, 2u, mask_d, dev, "seq_mask", desc.seq_mask, st) ||
      !validate_opt_span_shape(inputs[5], has_gate, dtype, 4u, q_d, dev, "gate", desc.gate, st) ||
      !validate_buffer_view_shape(inputs[6], dtype, 4u, q_d, dev, "out", desc.out, st) ||
      !validate_buffer_view_shape(inputs[7], AFM_JAX_METAL_DTYPE_FP32, 3u, lse_d, dev, "lse", desc.lse, st) ||
      !validate_buffer_view_shape(inputs[8], dtype, 4u, q_d, dev, "d_out", desc.d_out, st)) {
    return st;
  }
  if ((!has_bias && !view_eff_absent(inputs[3])) ||
      (!has_mask && !view_eff_absent(inputs[4])) ||
      (!has_gate && !view_eff_absent(inputs[5]))) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected optional input in single_apb_bwd");
  }
  if (!bind_grad_span(outputs[0], want_dq, dtype, 4u, q_d, dev, "d_q", desc.d_q, st) ||
      !bind_grad_span(outputs[1], want_dk, dtype, 4u, q_d, dev, "d_k", desc.d_k, st) ||
      !bind_grad_span(outputs[2], want_dv, dtype, 4u, q_d, dev, "d_v", desc.d_v, st) ||
      !bind_grad_span(outputs[3], want_db, dtype, 4u, bias_d, dev, "d_pair_bias", desc.d_pair_bias, st) ||
      !bind_grad_span(outputs[4], want_dg, dtype, 4u, q_d, dev, "d_gate", desc.d_gate, st)) {
    return st;
  }
  if (attr.grad_mask == 0u) return AFM_JAX_METAL_OK;

  const uint64_t need_sc = afm_metal_single_apb_bwd_scratch_bytes_v1(&desc);
  if (need_sc == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Unsupported single_apb_bwd shape/config");
  if (n_out < 6u) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "single_apb_bwd requires scratch output[5]");
  if (!validate_u8_scratch_output(outputs[5], need_sc, dev, desc.scratch, st)) return st;

  const AfmMetalSpanV1 in_sp[9] = {
      desc.q, desc.k, desc.v, desc.pair_bias, desc.seq_mask,
      desc.gate, desc.out, desc.lse, desc.d_out};
  const AfmMetalSpanV1 out_sp[5] = {
      desc.d_q, desc.d_k, desc.d_v, desc.d_pair_bias, desc.d_gate};
  if (!check_no_overlap_batch(out_sp, 5u, in_sp, 9u, desc.scratch, "single_apb_bwd", st)) return st;

  return propagate_named_err(
      afm_metal_single_apb_bwd_v1(enc, &desc),
      "afm_metal_single_apb_bwd_v1",
      afm_metal_bwd_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_pair_swiglu_bwd(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalSwiGluBwdAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected pair_swiglu_bwd backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_PSWIGLU_FLAG_VALID_MASK) != 0u ||
      (attr.grad_mask & ~AFM_JAX_METAL_PSWIGLU_BWD_GRAD_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || attr.reserved1 != 0u || !std::isfinite(attr.eps)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalSwiGluBwdAttrV1");
  }
  if (inputs == nullptr || n_in != 7u || outputs == nullptr || n_out < 7u || n_out > 8u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "pair_swiglu_bwd expects 7 inputs and 7..8 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype) || inputs[0].rank != 2u || inputs[3].rank != 2u ||
      !view_trailing_dims_zero(inputs[0]) || !view_trailing_dims_zero(inputs[3])) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "pair_swiglu_bwd expects x[M,C] and w_gate[H,C]");
  }
  const uint32_t M = inputs[0].dims[0], C = inputs[0].dims[1], H = inputs[3].dims[0];
  const bool has_ln = (attr.flags & AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN) != 0u;
  const bool has_ln_b = (attr.flags & AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN_BIAS) != 0u;
  const bool has_b_down = (attr.flags & AFM_JAX_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN) != 0u;
  if (has_ln_b && !has_ln) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "HAS_LN_BIAS requires HAS_LN");

  const bool w_dx = (attr.grad_mask & AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DX) != 0u;
  const bool w_dwg = (attr.grad_mask & AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_GATE) != 0u;
  const bool w_dwv = (attr.grad_mask & AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_VAL) != 0u;
  const bool w_dwd = (attr.grad_mask & AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_DOWN) != 0u;
  const bool w_dbd = (attr.grad_mask & AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DB_DOWN) != 0u;
  const bool w_dlng = (attr.grad_mask & AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_G) != 0u;
  const bool w_dlnb = (attr.grad_mask & AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_B) != 0u;
  if ((w_dbd && !has_b_down) || (w_dlng && !has_ln) || (w_dlnb && !has_ln_b)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "pair_swiglu_bwd grad_mask requests disabled param");
  }

  const uint32_t mc[2] = {M, C}, c1[1] = {C}, hc[2] = {H, C}, ch[2] = {C, H};
  AfmMetalPairSwigluBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.M = M; desc.C = C; desc.H = H;
  desc.chunk_m = attr.chunk_m;
  desc.eps = attr.eps;

  if (!validate_buffer_view_shape(inputs[0], dtype, 2u, mc, dev, "x", desc.x, st) ||
      !validate_opt_span_shape(inputs[1], has_ln, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_g", desc.ln_g, st) ||
      !validate_opt_span_shape(inputs[2], has_ln_b, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_b", desc.ln_b, st) ||
      !validate_buffer_view_shape(inputs[3], dtype, 2u, hc, dev, "w_gate", desc.w_gate, st) ||
      !validate_buffer_view_shape(inputs[4], dtype, 2u, hc, dev, "w_val", desc.w_val, st) ||
      !validate_buffer_view_shape(inputs[5], dtype, 2u, ch, dev, "w_down", desc.w_down, st) ||
      !validate_buffer_view_shape(inputs[6], dtype, 2u, mc, dev, "d_out", desc.d_out, st)) {
    return st;
  }
  if ((!has_ln && !view_eff_absent(inputs[1])) || (!has_ln_b && !view_eff_absent(inputs[2]))) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected ln_g/ln_b in pair_swiglu_bwd");
  }
  if (!bind_grad_span(outputs[0], w_dx, dtype, 2u, mc, dev, "d_x", desc.d_x, st) ||
      !bind_grad_span(outputs[1], w_dwg, dtype, 2u, hc, dev, "d_w_gate", desc.d_w_gate, st) ||
      !bind_grad_span(outputs[2], w_dwv, dtype, 2u, hc, dev, "d_w_val", desc.d_w_val, st) ||
      !bind_grad_span(outputs[3], w_dwd, dtype, 2u, ch, dev, "d_w_down", desc.d_w_down, st) ||
      !bind_grad_span(outputs[4], w_dbd, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "d_b_down", desc.d_b_down, st) ||
      !bind_grad_span(outputs[5], w_dlng, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "d_ln_g", desc.d_ln_g, st) ||
      !bind_grad_span(outputs[6], w_dlnb, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "d_ln_b", desc.d_ln_b, st)) {
    return st;
  }
  if (attr.grad_mask == 0u) return AFM_JAX_METAL_OK;

  const uint64_t need_sc = afm_metal_pair_swiglu_bwd_scratch_bytes_v1(&desc);
  if (need_sc == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Unsupported pair_swiglu_bwd shape/config");
  if (n_out < 8u) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "pair_swiglu_bwd requires scratch output[7]");
  if (!validate_u8_scratch_output(outputs[7], need_sc, dev, desc.scratch, st)) return st;

  const AfmMetalSpanV1 in_sp[7] = {
      desc.x, desc.ln_g, desc.ln_b, desc.w_gate, desc.w_val, desc.w_down, desc.d_out};
  const AfmMetalSpanV1 out_sp[7] = {
      desc.d_x, desc.d_w_gate, desc.d_w_val, desc.d_w_down, desc.d_b_down, desc.d_ln_g, desc.d_ln_b};
  if (!check_no_overlap_batch(out_sp, 7u, in_sp, 7u, desc.scratch, "pair_swiglu_bwd", st)) return st;

  return propagate_named_err(
      afm_metal_pair_swiglu_bwd_v1(enc, &desc),
      "afm_metal_pair_swiglu_bwd_v1",
      afm_metal_bwd_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_trimul_bwd(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalTriMulBwdAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected trimul_bwd backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_TRIMUL_FLAG_VALID_MASK) != 0u ||
      (attr.grad_mask & ~AFM_JAX_METAL_TRIMUL_BWD_GRAD_VALID_MASK) != 0u ||
      attr.reserved0 != 0u || attr.reserved1 != 0u || attr.reserved2 != 0u ||
      !std::isfinite(attr.eps_in) || !std::isfinite(attr.eps_out)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalTriMulBwdAttrV1");
  }
  if (inputs == nullptr || n_in != 13u || outputs == nullptr || n_out < 11u || n_out > 12u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_bwd expects 13 inputs and 11..12 outputs");
  }
  const uint32_t dtype = inputs[0].dtype;
  if (!is_float_compute_dtype(dtype) || inputs[0].rank != 4u || inputs[4].rank != 2u ||
      !view_trailing_dims_zero(inputs[0]) || !view_trailing_dims_zero(inputs[4])) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_bwd expects z_in[B,L,L,C] and w_a[Cm,C]");
  }
  const uint32_t B = inputs[0].dims[0], L = inputs[0].dims[1], L2 = inputs[0].dims[2], C = inputs[0].dims[3];
  const uint32_t Cm = inputs[4].dims[0];
  if (B == 0u || L == 0u || L != L2 || C == 0u || Cm == 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_bwd requires non-zero square z_in and Cm");
  }
  const bool has_mask = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_MASK) != 0u;
  const bool has_in_ln = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN) != 0u;
  const bool has_in_ln_b = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN_BIAS) != 0u;
  const bool has_out_ln = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN) != 0u;
  const bool has_out_ln_b = (attr.flags & AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN_BIAS) != 0u;
  if ((has_in_ln_b && !has_in_ln) || (has_out_ln_b && !has_out_ln)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "HAS_*_LN_BIAS requires HAS_*_LN");
  }

  const bool w_dz = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DZ_IN) != 0u;
  const bool w_dwa = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_A) != 0u;
  const bool w_dwga = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GA) != 0u;
  const bool w_dwb = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_B) != 0u;
  const bool w_dwgb = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GB) != 0u;
  const bool w_dwo = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_OUT) != 0u;
  const bool w_dwg = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_G) != 0u;
  const bool w_dig = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_G) != 0u;
  const bool w_dib = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_B) != 0u;
  const bool w_dog = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_G) != 0u;
  const bool w_dob = (attr.grad_mask & AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_B) != 0u;
  if ((w_dig && !has_in_ln) || (w_dib && !has_in_ln_b) ||
      (w_dog && !has_out_ln) || (w_dob && !has_out_ln_b)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_bwd grad_mask requests disabled LN param");
  }

  const uint32_t z_d[4] = {B, L, L, C}, m_d[3] = {B, L, L};
  const uint32_t c1[1] = {C}, cm1[1] = {Cm};
  const uint32_t cmc[2] = {Cm, C}, ccm[2] = {C, Cm}, cc[2] = {C, C};

  AfmMetalTriMulBwdDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = dtype;
  desc.flags = attr.flags;
  desc.B = B; desc.L = L; desc.C = C; desc.Cm = Cm;
  desc.c_chunk = attr.c_chunk;
  desc.eps_in = attr.eps_in;
  desc.eps_out = attr.eps_out;

  if (!validate_buffer_view_shape(inputs[0], dtype, 4u, z_d, dev, "z_in", desc.z_in, st) ||
      !validate_opt_span_shape(inputs[1], has_mask, AFM_JAX_METAL_DTYPE_FP32, 3u, m_d, dev, "mask", desc.mask, st) ||
      !validate_opt_span_shape(inputs[2], has_in_ln, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_in_g", desc.ln_in_g, st) ||
      !validate_opt_span_shape(inputs[3], has_in_ln_b, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "ln_in_b", desc.ln_in_b, st) ||
      !validate_buffer_view_shape(inputs[4], dtype, 2u, cmc, dev, "w_a", desc.w_a, st) ||
      !validate_buffer_view_shape(inputs[5], dtype, 2u, cmc, dev, "w_ga", desc.w_ga, st) ||
      !validate_buffer_view_shape(inputs[6], dtype, 2u, cmc, dev, "w_b", desc.w_b, st) ||
      !validate_buffer_view_shape(inputs[7], dtype, 2u, cmc, dev, "w_gb", desc.w_gb, st) ||
      !validate_opt_span_shape(inputs[8], has_out_ln, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "ln_out_g", desc.ln_out_g, st) ||
      !validate_opt_span_shape(inputs[9], has_out_ln_b, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "ln_out_b", desc.ln_out_b, st) ||
      !validate_buffer_view_shape(inputs[10], dtype, 2u, ccm, dev, "w_out", desc.w_out, st) ||
      !validate_buffer_view_shape(inputs[11], dtype, 2u, cc, dev, "w_g", desc.w_g, st) ||
      !validate_buffer_view_shape(inputs[12], dtype, 4u, z_d, dev, "d_out", desc.d_out, st)) {
    return st;
  }
  if ((!has_mask && !view_eff_absent(inputs[1])) ||
      (!has_in_ln && !view_eff_absent(inputs[2])) ||
      (!has_in_ln_b && !view_eff_absent(inputs[3])) ||
      (!has_out_ln && !view_eff_absent(inputs[8])) ||
      (!has_out_ln_b && !view_eff_absent(inputs[9]))) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected optional input in trimul_bwd");
  }
  if (!bind_grad_span(outputs[0], w_dz, dtype, 4u, z_d, dev, "d_z_in", desc.d_z_in, st) ||
      !bind_grad_span(outputs[1], w_dwa, dtype, 2u, cmc, dev, "d_w_a", desc.d_w_a, st) ||
      !bind_grad_span(outputs[2], w_dwga, dtype, 2u, cmc, dev, "d_w_ga", desc.d_w_ga, st) ||
      !bind_grad_span(outputs[3], w_dwb, dtype, 2u, cmc, dev, "d_w_b", desc.d_w_b, st) ||
      !bind_grad_span(outputs[4], w_dwgb, dtype, 2u, cmc, dev, "d_w_gb", desc.d_w_gb, st) ||
      !bind_grad_span(outputs[5], w_dwo, dtype, 2u, ccm, dev, "d_w_out", desc.d_w_out, st) ||
      !bind_grad_span(outputs[6], w_dwg, dtype, 2u, cc, dev, "d_w_g", desc.d_w_g, st) ||
      !bind_grad_span(outputs[7], w_dig, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "d_ln_in_g", desc.d_ln_in_g, st) ||
      !bind_grad_span(outputs[8], w_dib, AFM_JAX_METAL_DTYPE_FP32, 1u, c1, dev, "d_ln_in_b", desc.d_ln_in_b, st) ||
      !bind_grad_span(outputs[9], w_dog, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "d_ln_out_g", desc.d_ln_out_g, st) ||
      !bind_grad_span(outputs[10], w_dob, AFM_JAX_METAL_DTYPE_FP32, 1u, cm1, dev, "d_ln_out_b", desc.d_ln_out_b, st)) {
    return st;
  }
  if (attr.grad_mask == 0u) return AFM_JAX_METAL_OK;

  const uint64_t need_sc = afm_metal_trimul_bwd_scratch_bytes_v1(&desc);
  if (need_sc == 0u) return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Unsupported trimul_bwd shape/config");
  if (n_out < 12u) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "trimul_bwd requires scratch output[11]");
  if (!validate_u8_scratch_output(outputs[11], need_sc, dev, desc.scratch, st)) return st;

  const AfmMetalSpanV1 in_sp[13] = {
      desc.z_in, desc.mask, desc.ln_in_g, desc.ln_in_b,
      desc.w_a, desc.w_ga, desc.w_b, desc.w_gb,
      desc.ln_out_g, desc.ln_out_b, desc.w_out, desc.w_g, desc.d_out};
  const AfmMetalSpanV1 out_sp[11] = {
      desc.d_z_in, desc.d_w_a, desc.d_w_ga, desc.d_w_b, desc.d_w_gb,
      desc.d_w_out, desc.d_w_g, desc.d_ln_in_g, desc.d_ln_in_b,
      desc.d_ln_out_g, desc.d_ln_out_b};
  if (!check_no_overlap_batch(out_sp, 11u, in_sp, 13u, desc.scratch, "trimul_bwd", st)) return st;

  return propagate_named_err(
      afm_metal_trimul_bwd_v1(enc, &desc),
      "afm_metal_trimul_bwd_v1",
      afm_metal_bwd_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_ipa_fwd_v2(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalIpaFwdAttrV2 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected ipa_fwd_v2 backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_IPA_V2_FLAG_VALID_MASK) != 0u ||
      (attr.out_mask & ~AFM_JAX_METAL_IPA_V2_OUT_VALID_MASK) != 0u ||
      attr.reserved0 != 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalIpaFwdAttrV2 flags/out_mask");
  }
  if (inputs == nullptr || n_in != 12u || outputs == nullptr || n_out < 5u || n_out > 6u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "ipa_fwd_v2 expects 12 inputs and 5..6 outputs");
  }
  const bool has_pb = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_HAS_MASK) != 0u;
  const bool bf16_io = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_BF16_IO) != 0u;
  const bool has_qp = (attr.N_qp > 0u);
  const bool has_vp = (attr.N_vp > 0u);
  const bool need_rt = has_qp || has_vp;
  const uint32_t io_dt = bf16_io ? AFM_JAX_METAL_DTYPE_BF16 : AFM_JAX_METAL_DTYPE_FP32;

  const bool w_os = (attr.out_mask & AFM_JAX_METAL_IPA_V2_OUT_SCALAR) != 0u;
  const bool w_opl = (attr.out_mask & AFM_JAX_METAL_IPA_V2_OUT_PTS_LOC) != 0u;
  const bool w_opn = (attr.out_mask & AFM_JAX_METAL_IPA_V2_OUT_PTS_NORM) != 0u;
  const bool w_op = (attr.out_mask & AFM_JAX_METAL_IPA_V2_OUT_PAIR) != 0u;
  const bool w_lse = (attr.out_mask & AFM_JAX_METAL_IPA_V2_OUT_LSE) != 0u;
  if ((!has_vp && (w_opl || w_opn)) || (w_op != has_z)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "ipa_fwd_v2 out_mask inconsistent with N_vp/HAS_PAIR_VAL");
  }

  AfmMetalIpaConfigV2 icfg{};
  icfg.struct_bytes = sizeof(icfg);
  icfg.version = AFM_METAL_VERSION;
  icfg.B = attr.B; icfg.N = attr.N; icfg.H = attr.H; icfg.C_h = attr.C_h;
  icfg.N_qp = attr.N_qp; icfg.N_vp = attr.N_vp; icfg.C_z = attr.C_z;
  icfg.flags = attr.flags;
  icfg.logit_scale_scalar = attr.logit_scale_scalar;
  icfg.logit_scale_point = attr.logit_scale_point;
  icfg.logit_scale_pair = attr.logit_scale_pair;
  icfg.eps = attr.eps;

  AfmMetalIpaSizesV2 sizes{};
  sizes.struct_bytes = sizeof(sizes);
  AfmMetalStatusV1 sz_st = afm_metal_ipa_sizes_v2(&icfg, &sizes);
  if (sz_st != AFM_METAL_OK) {
    return propagate_named_err(sz_st, "afm_metal_ipa_sizes_v2", afm_metal_ipa_sm_last_error_v1());
  }

  const uint32_t s_d[4] = {attr.B, attr.N, attr.H, attr.C_h};
  const uint32_t qp_d[5] = {attr.B, attr.N, attr.H, attr.N_qp, 3u};
  const uint32_t vp_d[5] = {attr.B, attr.N, attr.H, attr.N_vp, 3u};
  const uint32_t pn_d[4] = {attr.B, attr.N, attr.H, attr.N_vp};
  const uint32_t rot_d[4] = {attr.B, attr.N, 3u, 3u};
  const uint32_t tr_d[3] = {attr.B, attr.N, 3u};
  const uint32_t hw_d[1] = {attr.H};
  const uint32_t pb_d[4] = {attr.B, attr.N, attr.N, attr.H};
  const uint32_t z_d[4] = {attr.B, attr.N, attr.N, attr.C_z};
  const uint32_t oz_d[4] = {attr.B, attr.N, attr.H, attr.C_z};
  const uint32_t m_d[2] = {attr.B, attr.N};
  const uint32_t lse_d[3] = {attr.B, attr.H, attr.N};

  AfmMetalIpaFwdDescV2 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.cfg = icfg;

  if (!validate_buffer_view_shape(inputs[0], io_dt, 4u, s_d, dev, "q_scalar", desc.q_scalar, st) ||
      !validate_buffer_view_shape(inputs[1], io_dt, 4u, s_d, dev, "k_scalar", desc.k_scalar, st) ||
      !validate_buffer_view_shape(inputs[2], io_dt, 4u, s_d, dev, "v_scalar", desc.v_scalar, st) ||
      !validate_opt_span_shape(inputs[3], has_qp, AFM_JAX_METAL_DTYPE_FP32, 5u, qp_d, dev, "q_pts", desc.q_pts, st) ||
      !validate_opt_span_shape(inputs[4], has_qp, AFM_JAX_METAL_DTYPE_FP32, 5u, qp_d, dev, "k_pts", desc.k_pts, st) ||
      !validate_opt_span_shape(inputs[5], has_vp, AFM_JAX_METAL_DTYPE_FP32, 5u, vp_d, dev, "v_pts", desc.v_pts, st) ||
      !validate_opt_span_shape(inputs[6], need_rt, AFM_JAX_METAL_DTYPE_FP32, 4u, rot_d, dev, "rot", desc.rot, st) ||
      !validate_opt_span_shape(inputs[7], need_rt, AFM_JAX_METAL_DTYPE_FP32, 3u, tr_d, dev, "trans", desc.trans, st) ||
      !validate_opt_span_shape(inputs[8], has_qp, AFM_JAX_METAL_DTYPE_FP32, 1u, hw_d, dev, "head_weights", desc.head_weights, st) ||
      !validate_opt_span_shape(inputs[9], has_pb, io_dt, 4u, pb_d, dev, "pair_bias", desc.pair_bias, st) ||
      !validate_opt_span_shape(inputs[10], has_z, io_dt, 4u, z_d, dev, "z", desc.z, st) ||
      !validate_opt_span_shape(inputs[11], has_mask, AFM_JAX_METAL_DTYPE_FP32, 2u, m_d, dev, "mask", desc.mask, st)) {
    return st;
  }
  if ((!has_qp && (!view_eff_absent(inputs[3]) || !view_eff_absent(inputs[4]) || !view_eff_absent(inputs[8]))) ||
      (!has_vp && !view_eff_absent(inputs[5])) ||
      (!need_rt && (!view_eff_absent(inputs[6]) || !view_eff_absent(inputs[7]))) ||
      (!has_pb && !view_eff_absent(inputs[9])) ||
      (!has_z && !view_eff_absent(inputs[10])) ||
      (!has_mask && !view_eff_absent(inputs[11]))) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected optional input in ipa_fwd_v2");
  }
  if (!bind_grad_span(outputs[0], w_os, io_dt, 4u, s_d, dev, "out_scalar", desc.out_scalar, st) ||
      !bind_grad_span(outputs[1], w_opl, AFM_JAX_METAL_DTYPE_FP32, 5u, vp_d, dev, "out_pts_local", desc.out_pts_local, st) ||
      !bind_grad_span(outputs[2], w_opn, AFM_JAX_METAL_DTYPE_FP32, 4u, pn_d, dev, "out_pts_norm", desc.out_pts_norm, st) ||
      !bind_grad_span(outputs[3], w_op, io_dt, 4u, oz_d, dev, "out_pair", desc.out_pair, st) ||
      !bind_grad_span(outputs[4], w_lse, AFM_JAX_METAL_DTYPE_FP32, 3u, lse_d, dev, "lse", desc.lse, st)) {
    return st;
  }
  if (sizes.fwd_ws_bytes > 0u) {
    if (n_out < 6u) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "ipa_fwd_v2 requires workspace output[5]");
    if (!validate_u8_scratch_output(outputs[5], sizes.fwd_ws_bytes, dev, desc.ws, st)) return st;
  }

  const AfmMetalSpanV1 in_sp[12] = {
      desc.q_scalar, desc.k_scalar, desc.v_scalar, desc.q_pts, desc.k_pts, desc.v_pts,
      desc.rot, desc.trans, desc.head_weights, desc.pair_bias, desc.z, desc.mask};
  const AfmMetalSpanV1 out_sp[5] = {
      desc.out_scalar, desc.out_pts_local, desc.out_pts_norm, desc.out_pair, desc.lse};
  if (!check_no_overlap_batch(out_sp, 5u, in_sp, 12u, desc.ws, "ipa_fwd_v2", st)) return st;

  return propagate_named_err(
      afm_metal_ipa_fwd_v2(enc, &desc),
      "afm_metal_ipa_fwd_v2",
      afm_metal_ipa_sm_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_ipa_bwd_v2(
    id<MTLDevice> dev,
    void* enc,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalIpaBwdAttrV2 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st) || cfg_len != sizeof(attr)) {
    return (st != AFM_JAX_METAL_OK) ? st : fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected ipa_bwd_v2 backend_config size");
  }
  if ((attr.flags & ~AFM_JAX_METAL_IPA_V2_FLAG_VALID_MASK) != 0u ||
      (attr.grad_mask & ~AFM_JAX_METAL_IPA_V2_GRAD_VALID_MASK) != 0u ||
      attr.reserved0 != 0u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalIpaBwdAttrV2 flags/grad_mask");
  }
  if (inputs == nullptr || n_in != 21u || outputs == nullptr || n_out < 11u || n_out > 12u) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "ipa_bwd_v2 expects 21 inputs and 11..12 outputs");
  }
  const bool has_pb = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_HAS_MASK) != 0u;
  const bool bf16_io = (attr.flags & AFM_JAX_METAL_IPA_V2_FLAG_BF16_IO) != 0u;
  const bool has_qp = (attr.N_qp > 0u);
  const bool has_vp = (attr.N_vp > 0u);
  const bool need_rt = has_qp || has_vp;
  const uint32_t io_dt = bf16_io ? AFM_JAX_METAL_DTYPE_BF16 : AFM_JAX_METAL_DTYPE_FP32;

  const uint32_t gm = attr.grad_mask;
  const bool w_dqs = (gm & AFM_JAX_METAL_IPA_V2_GRAD_Q_SCALAR) != 0u;
  const bool w_dks = (gm & AFM_JAX_METAL_IPA_V2_GRAD_K_SCALAR) != 0u;
  const bool w_dvs = (gm & AFM_JAX_METAL_IPA_V2_GRAD_V_SCALAR) != 0u;
  const bool w_dqp = (gm & AFM_JAX_METAL_IPA_V2_GRAD_Q_PTS) != 0u;
  const bool w_dkp = (gm & AFM_JAX_METAL_IPA_V2_GRAD_K_PTS) != 0u;
  const bool w_dvp = (gm & AFM_JAX_METAL_IPA_V2_GRAD_V_PTS) != 0u;
  const bool w_drot = (gm & AFM_JAX_METAL_IPA_V2_GRAD_ROT) != 0u;
  const bool w_dtr = (gm & AFM_JAX_METAL_IPA_V2_GRAD_TRANS) != 0u;
  const bool w_dhw = (gm & AFM_JAX_METAL_IPA_V2_GRAD_HEAD_W) != 0u;
  const bool w_dpb = (gm & AFM_JAX_METAL_IPA_V2_GRAD_PB) != 0u;
  const bool w_dz = (gm & AFM_JAX_METAL_IPA_V2_GRAD_Z) != 0u;
  if ((!has_qp && (w_dqp || w_dkp || w_dhw)) ||
      (!has_vp && w_dvp) ||
      (!need_rt && (w_drot || w_dtr)) ||
      (!has_pb && w_dpb) ||
      (!has_z && w_dz)) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "ipa_bwd_v2 grad_mask requests inactive operand");
  }

  AfmMetalIpaConfigV2 icfg{};
  icfg.struct_bytes = sizeof(icfg);
  icfg.version = AFM_METAL_VERSION;
  icfg.B = attr.B; icfg.N = attr.N; icfg.H = attr.H; icfg.C_h = attr.C_h;
  icfg.N_qp = attr.N_qp; icfg.N_vp = attr.N_vp; icfg.C_z = attr.C_z;
  icfg.flags = attr.flags;
  icfg.logit_scale_scalar = attr.logit_scale_scalar;
  icfg.logit_scale_point = attr.logit_scale_point;
  icfg.logit_scale_pair = attr.logit_scale_pair;
  icfg.eps = attr.eps;

  AfmMetalIpaSizesV2 sizes{};
  sizes.struct_bytes = sizeof(sizes);
  AfmMetalStatusV1 sz_st = afm_metal_ipa_sizes_v2(&icfg, &sizes);
  if (sz_st != AFM_METAL_OK) {
    return propagate_named_err(sz_st, "afm_metal_ipa_sizes_v2", afm_metal_ipa_sm_last_error_v1());
  }

  const uint32_t s_d[4] = {attr.B, attr.N, attr.H, attr.C_h};
  const uint32_t qp_d[5] = {attr.B, attr.N, attr.H, attr.N_qp, 3u};
  const uint32_t vp_d[5] = {attr.B, attr.N, attr.H, attr.N_vp, 3u};
  const uint32_t pn_d[4] = {attr.B, attr.N, attr.H, attr.N_vp};
  const uint32_t rot_d[4] = {attr.B, attr.N, 3u, 3u};
  const uint32_t tr_d[3] = {attr.B, attr.N, 3u};
  const uint32_t hw_d[1] = {attr.H};
  const uint32_t pb_d[4] = {attr.B, attr.N, attr.N, attr.H};
  const uint32_t z_d[4] = {attr.B, attr.N, attr.N, attr.C_z};
  const uint32_t oz_d[4] = {attr.B, attr.N, attr.H, attr.C_z};
  const uint32_t m_d[2] = {attr.B, attr.N};
  const uint32_t lse_d[3] = {attr.B, attr.H, attr.N};

  const bool need_opl = has_vp && !view_eff_absent(inputs[19]);
  AfmMetalIpaBwdDescV2 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.cfg = icfg;

  if (!validate_buffer_view_shape(inputs[0], io_dt, 4u, s_d, dev, "q_scalar", desc.q_scalar, st) ||
      !validate_buffer_view_shape(inputs[1], io_dt, 4u, s_d, dev, "k_scalar", desc.k_scalar, st) ||
      !validate_buffer_view_shape(inputs[2], io_dt, 4u, s_d, dev, "v_scalar", desc.v_scalar, st) ||
      !validate_opt_span_shape(inputs[3], has_qp, AFM_JAX_METAL_DTYPE_FP32, 5u, qp_d, dev, "q_pts", desc.q_pts, st) ||
      !validate_opt_span_shape(inputs[4], has_qp, AFM_JAX_METAL_DTYPE_FP32, 5u, qp_d, dev, "k_pts", desc.k_pts, st) ||
      !validate_opt_span_shape(inputs[5], has_vp, AFM_JAX_METAL_DTYPE_FP32, 5u, vp_d, dev, "v_pts", desc.v_pts, st) ||
      !validate_opt_span_shape(inputs[6], need_rt, AFM_JAX_METAL_DTYPE_FP32, 4u, rot_d, dev, "rot", desc.rot, st) ||
      !validate_opt_span_shape(inputs[7], need_rt, AFM_JAX_METAL_DTYPE_FP32, 3u, tr_d, dev, "trans", desc.trans, st) ||
      !validate_opt_span_shape(inputs[8], has_qp, AFM_JAX_METAL_DTYPE_FP32, 1u, hw_d, dev, "head_weights", desc.head_weights, st) ||
      !validate_opt_span_shape(inputs[9], has_pb, io_dt, 4u, pb_d, dev, "pair_bias", desc.pair_bias, st) ||
      !validate_opt_span_shape(inputs[10], has_z, io_dt, 4u, z_d, dev, "z", desc.z, st) ||
      !validate_opt_span_shape(inputs[11], has_mask, AFM_JAX_METAL_DTYPE_FP32, 2u, m_d, dev, "mask", desc.mask, st) ||
      !validate_opt_span_shape(inputs[12], false, io_dt, 4u, s_d, dev, "out_scalar", desc.out_scalar, st) ||
      !validate_opt_span_shape(inputs[13], need_opl, AFM_JAX_METAL_DTYPE_FP32, 5u, vp_d, dev, "out_pts_local", desc.out_pts_local, st) ||
      !validate_opt_span_shape(inputs[14], false, AFM_JAX_METAL_DTYPE_FP32, 4u, pn_d, dev, "out_pts_norm", desc.out_pts_norm, st) ||
      !validate_opt_span_shape(inputs[15], false, io_dt, 4u, oz_d, dev, "out_pair", desc.out_pair, st) ||
      !validate_buffer_view_shape(inputs[16], AFM_JAX_METAL_DTYPE_FP32, 3u, lse_d, dev, "lse", desc.lse, st) ||
      !validate_opt_span_shape(inputs[17], false, io_dt, 4u, s_d, dev, "d_out_scalar", desc.d_out_scalar, st) ||
      !validate_opt_span_shape(inputs[18], false, AFM_JAX_METAL_DTYPE_FP32, 5u, vp_d, dev, "d_out_pts_local", desc.d_out_pts_local, st) ||
      !validate_opt_span_shape(inputs[19], false, AFM_JAX_METAL_DTYPE_FP32, 4u, pn_d, dev, "d_out_pts_norm", desc.d_out_pts_norm, st) ||
      !validate_opt_span_shape(inputs[20], false, io_dt, 4u, oz_d, dev, "d_out_pair", desc.d_out_pair, st)) {
    return st;
  }
  if ((!has_qp && (!view_eff_absent(inputs[3]) || !view_eff_absent(inputs[4]) || !view_eff_absent(inputs[8]))) ||
      (!has_vp && (!view_eff_absent(inputs[5]) || !view_eff_absent(inputs[13]) || !view_eff_absent(inputs[14]) ||
                   !view_eff_absent(inputs[18]) || !view_eff_absent(inputs[19]))) ||
      (!need_rt && (!view_eff_absent(inputs[6]) || !view_eff_absent(inputs[7]))) ||
      (!has_pb && !view_eff_absent(inputs[9])) ||
      (!has_z && (!view_eff_absent(inputs[10]) || !view_eff_absent(inputs[15]) || !view_eff_absent(inputs[20]))) ||
      (!has_mask && !view_eff_absent(inputs[11]))) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected optional input in ipa_bwd_v2");
  }
  if (!bind_grad_span(outputs[0], w_dqs, io_dt, 4u, s_d, dev, "d_q_scalar", desc.d_q_scalar, st) ||
      !bind_grad_span(outputs[1], w_dks, io_dt, 4u, s_d, dev, "d_k_scalar", desc.d_k_scalar, st) ||
      !bind_grad_span(outputs[2], w_dvs, io_dt, 4u, s_d, dev, "d_v_scalar", desc.d_v_scalar, st) ||
      !bind_grad_span(outputs[3], w_dqp, AFM_JAX_METAL_DTYPE_FP32, 5u, qp_d, dev, "d_q_pts", desc.d_q_pts, st) ||
      !bind_grad_span(outputs[4], w_dkp, AFM_JAX_METAL_DTYPE_FP32, 5u, qp_d, dev, "d_k_pts", desc.d_k_pts, st) ||
      !bind_grad_span(outputs[5], w_dvp, AFM_JAX_METAL_DTYPE_FP32, 5u, vp_d, dev, "d_v_pts", desc.d_v_pts, st) ||
      !bind_grad_span(outputs[6], w_drot, AFM_JAX_METAL_DTYPE_FP32, 4u, rot_d, dev, "d_rot", desc.d_rot, st) ||
      !bind_grad_span(outputs[7], w_dtr, AFM_JAX_METAL_DTYPE_FP32, 3u, tr_d, dev, "d_trans", desc.d_trans, st) ||
      !bind_grad_span(outputs[8], w_dhw, AFM_JAX_METAL_DTYPE_FP32, 1u, hw_d, dev, "d_head_weights", desc.d_head_weights, st) ||
      !bind_grad_span(outputs[9], w_dpb, io_dt, 4u, pb_d, dev, "d_pair_bias", desc.d_pair_bias, st) ||
      !bind_grad_span(outputs[10], w_dz, io_dt, 4u, z_d, dev, "d_z", desc.d_z, st)) {
    return st;
  }
  if (gm == 0u) return AFM_JAX_METAL_OK;

  if (sizes.bwd_ws_bytes > 0u) {
    if (n_out < 12u) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "ipa_bwd_v2 requires workspace output[11]");
    if (!validate_u8_scratch_output(outputs[11], sizes.bwd_ws_bytes, dev, desc.ws, st)) return st;
  }

  const AfmMetalSpanV1 in_sp[21] = {
      desc.q_scalar, desc.k_scalar, desc.v_scalar, desc.q_pts, desc.k_pts, desc.v_pts,
      desc.rot, desc.trans, desc.head_weights, desc.pair_bias, desc.z, desc.mask,
      desc.out_scalar, desc.out_pts_local, desc.out_pts_norm, desc.out_pair, desc.lse,
      desc.d_out_scalar, desc.d_out_pts_local, desc.d_out_pts_norm, desc.d_out_pair};
  const AfmMetalSpanV1 out_sp[11] = {
      desc.d_q_scalar, desc.d_k_scalar, desc.d_v_scalar, desc.d_q_pts, desc.d_k_pts,
      desc.d_v_pts, desc.d_rot, desc.d_trans, desc.d_head_weights, desc.d_pair_bias, desc.d_z};
  if (!check_no_overlap_batch(out_sp, 11u, in_sp, 21u, desc.ws, "ipa_bwd_v2", st)) return st;

  return propagate_named_err(
      afm_metal_ipa_bwd_v2(enc, &desc),
      "afm_metal_ipa_bwd_v2",
      afm_metal_ipa_sm_last_error_v1());
}

AfmJaxMetalStatusV1 dispatch_structure_module_fwd(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc_obj,
    uint32_t n_in,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_out,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* cfg,
    uint64_t cfg_len) {
  AfmJaxMetalStructureModuleAttrV1 attr{};
  AfmJaxMetalStatusV1 st = AFM_JAX_METAL_OK;
  if (!read_attr_prefix(cfg, cfg_len, attr, st)) return st;
  if ((attr.flags & ~AFM_JAX_METAL_SM_FLAG_VALID_MASK) != 0u ||
      attr.n_iters == 0u || attr.n_iters > AFM_METAL_SM_MAX_ITERS) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid AfmJaxMetalStructureModuleAttrV1");
  }
  const bool has_mask = (attr.flags & AFM_JAX_METAL_SM_FLAG_HAS_MASK) != 0u;
  const bool shared = (attr.flags & AFM_JAX_METAL_SM_FLAG_SHARED_WEIGHTS) != 0u;
  const bool write_traj = (attr.flags & AFM_JAX_METAL_SM_FLAG_WRITE_TRAJ) != 0u;
  const bool has_init_f = (attr.flags & AFM_JAX_METAL_SM_FLAG_HAS_INIT_FRAME) != 0u;
  const uint32_t need_layers = shared ? 1u : attr.n_iters;
  if (attr.n_weight_layers != need_layers) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "n_weight_layers must equal 1 iff SHARED_WEIGHTS else n_iters");
  }
  const uint32_t expected_slots =
      AFM_JAX_METAL_SM_HEADER_SLOTS + attr.n_weight_layers * AFM_JAX_METAL_SM_LAYER_STRIDE;
  SlotResolver sr{};
  if (!load_slot_table(cfg, cfg_len, sizeof(attr), expected_slots, attr.slot_table_len, n_in, inputs, sr, st)) {
    return st;
  }
  const uint32_t need_out = write_traj ? 6u : 4u;
  if (outputs == nullptr || n_out != need_out) {
    return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "structure_module_fwd unexpected output arity");
  }
  const uint32_t eff_ct = (attr.C_t == 0u) ? attr.C_s : attr.C_t;
  const uint32_t f32 = AFM_JAX_METAL_DTYPE_FP32;
  const bool has_qp = (attr.N_qp > 0u);
  const bool has_vp = (attr.N_vp > 0u);
  const uint32_t s_d[3] = {attr.B, attr.N, attr.C_s};
  const uint32_t z_d[4] = {attr.B, attr.N, attr.N, attr.C_z};
  const uint32_t r_d[4] = {attr.B, attr.N, 3u, 3u};
  const uint32_t t_d[3] = {attr.B, attr.N, 3u};
  const uint32_t m_d[2] = {attr.B, attr.N};
  const uint32_t tr_r_d[5] = {attr.n_iters, attr.B, attr.N, 3u, 3u};
  const uint32_t tr_t_d[4] = {attr.n_iters, attr.B, attr.N, 3u};

  AfmMetalStructureModuleDescV1 desc{};
  desc.struct_bytes = sizeof(desc);
  desc.version = AFM_METAL_VERSION;
  desc.dtype = AFM_METAL_DTYPE_FP32;
  desc.flags = attr.flags;
  desc.B = attr.B; desc.N = attr.N;
  desc.C_s = attr.C_s; desc.C_z = attr.C_z; desc.C_t = attr.C_t;
  desc.H = attr.H; desc.C_h = attr.C_h;
  desc.N_qp = attr.N_qp; desc.N_vp = attr.N_vp;
  desc.n_iters = attr.n_iters;
  desc.n_weight_layers = attr.n_weight_layers;
  desc.ln_eps = attr.ln_eps;
  desc.ipa_eps = attr.ipa_eps;
  desc.logit_scale_scalar = attr.logit_scale_scalar;
  desc.logit_scale_point = attr.logit_scale_point;
  desc.logit_scale_pair = attr.logit_scale_pair;

  AfmJaxMetalBufferViewV1 hv{};
  if (!sr.get(0u, hv, st) || !validate_buffer_view_shape(hv, f32, 3u, s_d, dev, "s_in", desc.s_in, st)) return st;
  if (!sr.get(1u, hv, st) || !validate_buffer_view_shape(hv, f32, 4u, z_d, dev, "z", desc.z, st)) return st;
  if (!sr.get(2u, hv, st) || !validate_opt_span_shape(hv, has_init_f, f32, 4u, r_d, dev, "rot_in", desc.rot_in, st)) return st;
  if (!has_init_f && !view_eff_absent(hv)) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected rot_in");
  if (!sr.get(3u, hv, st) || !validate_opt_span_shape(hv, has_init_f, f32, 3u, t_d, dev, "trans_in", desc.trans_in, st)) return st;
  if (!has_init_f && !view_eff_absent(hv)) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected trans_in");
  if (!sr.get(4u, hv, st) || !validate_opt_span_shape(hv, has_mask, f32, 2u, m_d, dev, "mask", desc.mask, st)) return st;
  if (!has_mask && !view_eff_absent(hv)) return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected mask");

  if (!validate_buffer_view_shape(outputs[0], f32, 3u, s_d, dev, "s_out", desc.s_out, st) ||
      !validate_buffer_view_shape(outputs[1], f32, 4u, r_d, dev, "rot_out", desc.rot_out, st) ||
      !validate_buffer_view_shape(outputs[2], f32, 3u, t_d, dev, "trans_out", desc.trans_out, st)) {
    return st;
  }
  if (write_traj) {
    if (!validate_buffer_view_shape(outputs[3], f32, 5u, tr_r_d, dev, "traj_rot", desc.traj_rot, st) ||
        !validate_buffer_view_shape(outputs[4], f32, 4u, tr_t_d, dev, "traj_trans", desc.traj_trans, st)) {
      return st;
    }
  }

  const uint32_t hd = attr.H * attr.C_h;
  const uint32_t qp3 = attr.H * attr.N_qp * 3u;
  const uint32_t vp3 = attr.H * attr.N_vp * 3u;
  const uint32_t c_out_ipa = attr.H * (attr.C_h + 4u * attr.N_vp + attr.C_z);
  const uint32_t hd1[1] = {hd}, hdcs[2] = {hd, attr.C_s};
  const uint32_t qp1[1] = {qp3}, qpcs[2] = {qp3, attr.C_s};
  const uint32_t vp1[1] = {vp3}, vpcs[2] = {vp3, attr.C_s};
  const uint32_t h1[1] = {attr.H}, hcz[2] = {attr.H, attr.C_z};
  const uint32_t cs1[1] = {attr.C_s}, cs_cat[2] = {attr.C_s, c_out_ipa};
  const uint32_t ct1[1] = {eff_ct}, ct_cs[2] = {eff_ct, attr.C_s};
  const uint32_t ct_ct[2] = {eff_ct, eff_ct}, cs_ct[2] = {attr.C_s, eff_ct};
  const uint32_t d6[1] = {6u}, d6_cs[2] = {6u, attr.C_s};

  std::vector<AfmMetalStructureModuleLayerWeightsV1> layers(attr.n_weight_layers);
  uint32_t cursor = AFM_JAX_METAL_SM_HEADER_SLOTS;
  for (uint32_t i = 0u; i < attr.n_weight_layers; ++i) {
    auto& w = layers[i];
    AfmJaxMetalBufferViewV1 v{};
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, hdcs, dev, "sm.w_q_s", w.w_q_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, hd1, dev, "sm.b_q_s", w.b_q_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, hdcs, dev, "sm.w_k_s", w.w_k_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, hd1, dev, "sm.b_k_s", w.b_k_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, hdcs, dev, "sm.w_v_s", w.w_v_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, hd1, dev, "sm.b_v_s", w.b_v_s, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, has_qp, f32, 2u, qpcs, dev, "sm.w_q_pts", w.w_q_pts, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, qp1, dev, "sm.b_q_pts", w.b_q_pts, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, has_qp, f32, 2u, qpcs, dev, "sm.w_k_pts", w.w_k_pts, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, qp1, dev, "sm.b_k_pts", w.b_k_pts, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, has_vp, f32, 2u, vpcs, dev, "sm.w_v_pts", w.w_v_pts, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, vp1, dev, "sm.b_v_pts", w.b_v_pts, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 2u, hcz, dev, "sm.w_pb", w.w_pb, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, h1, dev, "sm.b_pb", w.b_pb, st)) return st;
    if (w.b_pb.buffer != nullptr && w.w_pb.buffer == nullptr) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "structure_module_fwd b_pb requires w_pb");
    }
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, has_qp, f32, 1u, h1, dev, "sm.head_weights", w.head_weights, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, cs_cat, dev, "sm.w_o", w.w_o, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, cs1, dev, "sm.b_o", w.b_o, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 1u, cs1, dev, "sm.ipa_ln_g", w.ipa_ln_g, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, cs1, dev, "sm.ipa_ln_b", w.ipa_ln_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, ct_cs, dev, "sm.trans_w1", w.trans_w1, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, ct1, dev, "sm.trans_b1", w.trans_b1, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, ct_ct, dev, "sm.trans_w2", w.trans_w2, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, ct1, dev, "sm.trans_b2", w.trans_b2, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, cs_ct, dev, "sm.trans_w3", w.trans_w3, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, cs1, dev, "sm.trans_b3", w.trans_b3, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 1u, cs1, dev, "sm.trans_ln_g", w.trans_ln_g, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, cs1, dev, "sm.trans_ln_b", w.trans_ln_b, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, true, f32, 2u, d6_cs, dev, "sm.w_bb", w.w_bb, st)) return st;
    if (!sr.get(cursor++, v, st) || !validate_opt_span_shape(v, false, f32, 1u, d6, dev, "sm.b_bb", w.b_bb, st)) return st;
  }
  desc.layers = layers.data();

  const uint64_t need_ws = afm_metal_structure_module_scratch_bytes_v1(&desc);
  if (need_ws == 0u) {
    return propagate_named_err(AFM_METAL_ERR_UNSUPPORTED, "afm_metal_structure_module_scratch_bytes_v1", afm_metal_ipa_sm_last_error_v1());
  }
  if (!validate_u8_scratch_output(outputs[write_traj ? 5u : 3u], need_ws, dev, desc.workspace, st)) return st;

  std::vector<AfmMetalSpanV1> in_spans;
  in_spans.reserve(5u + static_cast<size_t>(attr.n_weight_layers) * 29u);
  in_spans.push_back(desc.s_in);
  in_spans.push_back(desc.z);
  in_spans.push_back(desc.rot_in);
  in_spans.push_back(desc.trans_in);
  in_spans.push_back(desc.mask);
  for (const auto& w : layers) {
    const AfmMetalSpanV1 lw[29] = {
        w.w_q_s, w.b_q_s, w.w_k_s, w.b_k_s, w.w_v_s, w.b_v_s,
        w.w_q_pts, w.b_q_pts, w.w_k_pts, w.b_k_pts, w.w_v_pts, w.b_v_pts,
        w.w_pb, w.b_pb, w.head_weights, w.w_o, w.b_o, w.ipa_ln_g, w.ipa_ln_b,
        w.trans_w1, w.trans_b1, w.trans_w2, w.trans_b2, w.trans_w3, w.trans_b3,
        w.trans_ln_g, w.trans_ln_b, w.w_bb, w.b_bb,
    };
    in_spans.insert(in_spans.end(), lw, lw + 29u);
  }
  const AfmMetalSpanV1 out_spans[5] = {
      desc.s_out,
      desc.rot_out,
      desc.trans_out,
      write_traj ? desc.traj_rot : span_empty_v1(),
      write_traj ? desc.traj_trans : span_empty_v1(),
  };
  if (!check_no_overlap_batch(out_spans, 5u, in_spans.data(), in_spans.size(), desc.workspace, "structure_module_fwd", st)) {
    return st;
  }

  return propagate_named_err(
      afm_metal_structure_module_fwd_v1((__bridge void*)enc_obj, &desc),
      "afm_metal_structure_module_fwd_v1",
      afm_metal_ipa_sm_last_error_v1());
}

}  // namespace

extern "C" {

uint32_t afm_jax_metal_ffi_api_version(void) {
  return AFM_JAX_METAL_FFI_ABI_VERSION;
}

const char* afm_jax_metal_ffi_last_error_v1(void) {
  return g_last_error.c_str();
}

AfmJaxMetalStatusV1 afm_jax_metal_ffi_init_v1(void* mtl_device_or_null) {
  @autoreleasepool {
    clear_error();
    return propagate_core_status(
        afm_metal_init_v1(mtl_device_or_null, nullptr, nullptr),
        "afm_metal_init_v1");
  }
}

AfmJaxMetalStatusV1 afm_jax_metal_ffi_triattn_fwd_v1(
    const AfmJaxMetalContextV1* ctx,
    const AfmJaxMetalTriAttnAttrV1* attr,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_inputs,
    const AfmJaxMetalBufferViewV1* outputs,
    uint32_t n_outputs) {
  @autoreleasepool {
    clear_error();
    id<MTLDevice> dev = nil;
    bool use_cmdbuf = false;
    AfmJaxMetalStatusV1 st = validate_context(ctx, dev, use_cmdbuf);
    if (st != AFM_JAX_METAL_OK) return st;

    if (attr == nullptr ||
        attr->struct_bytes != sizeof(AfmJaxMetalTriAttnAttrV1) ||
        attr->version != AFM_JAX_METAL_FFI_ABI_VERSION ||
        (attr->flags & ~AFM_JAX_METAL_TRIATTN_FLAG_VALID_MASK) != 0u ||
        attr->reserved0 != 0u || attr->reserved1 != 0u) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Invalid AfmJaxMetalTriAttnAttrV1 descriptor");
    }
    if (inputs == nullptr || n_inputs < 3u || n_inputs > 6u ||
        outputs == nullptr || n_outputs < 1u || n_outputs > 2u) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "triattn_fwd expects 3..6 inputs and 1..2 outputs");
    }

    const uint32_t dtype = inputs[0].dtype;
    if (!is_float_compute_dtype(dtype)) {
      return fail(AFM_JAX_METAL_ERR_UNSUPPORTED,
                  "triattn_fwd supports FP32, FP16, or BF16");
    }
    if (inputs[0].rank != 5u || !view_trailing_dims_zero(inputs[0])) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "triattn_fwd requires rank-5 q[B, L, L, H, D]");
    }
    const uint32_t B = inputs[0].dims[0];
    const uint32_t L = inputs[0].dims[1];
    const uint32_t L2 = inputs[0].dims[2];
    const uint32_t H = inputs[0].dims[3];
    const uint32_t D = inputs[0].dims[4];
    if (B == 0u || L == 0u || L != L2 || H == 0u || D == 0u) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "triattn_fwd requires non-zero square [B, L, L, H, D]");
    }
    if (H > 32u || D > 64u) {
      return fail(AFM_JAX_METAL_ERR_UNSUPPORTED,
                  "triattn_fwd supports H <= 32 and D <= 64");
    }

    const bool has_bias = (attr->flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS) != 0u;
    const bool bias_bhlh = (attr->flags & AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH) != 0u;
    const bool bias_tr = (attr->flags & AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE) != 0u;
    const bool has_mask = (attr->flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK) != 0u;
    const bool has_gate = (attr->flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE) != 0u;
    const bool write_lse = (attr->flags & AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE) != 0u;

    if ((bias_bhlh || bias_tr) && !has_bias) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "BIAS_BHLH / BIAS_TRANSPOSE require HAS_BIAS");
    }
    if ((has_bias && n_inputs <= 3u) ||
        (has_mask && n_inputs <= 4u) ||
        (has_gate && n_inputs <= 5u) ||
        (write_lse && n_outputs <= 1u)) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Missing input/output slot required by triattn_fwd flags");
    }

    const uint32_t qkv_dims[5] = {B, L, L, H, D};
    const uint32_t bias_dims[4] = {
        B, bias_bhlh ? H : L, L, bias_bhlh ? L : H};
    const uint32_t mask_dims[3] = {B, L, L};
    const uint32_t lse_dims[4] = {B, L, L, H};

    AfmMetalTriAttnDescV1 desc{};
    desc.struct_bytes = sizeof(desc);
    desc.version = AFM_METAL_VERSION;
    desc.dtype = dtype;
    desc.flags = attr->flags;
    desc.B = B;
    desc.L = L;
    desc.H = H;
    desc.D = D;
    desc.scale = attr->scale;

    if (!validate_buffer_view_shape(inputs[0], dtype, 5u, qkv_dims, dev, "q", desc.q, st) ||
        !validate_buffer_view_shape(inputs[1], dtype, 5u, qkv_dims, dev, "k", desc.k, st) ||
        !validate_buffer_view_shape(inputs[2], dtype, 5u, qkv_dims, dev, "v", desc.v, st) ||
        !validate_buffer_view_shape(outputs[0], dtype, 5u, qkv_dims, dev, "out", desc.out, st)) {
      return st;
    }

    if (has_bias) {
      if (!validate_buffer_view_shape(inputs[3], dtype, 4u, bias_dims, dev, "pair_bias", desc.pair_bias, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 3u, "pair_bias", st)) {
      return st;
    }

    if (has_mask) {
      if (!validate_buffer_view_shape(inputs[4], AFM_JAX_METAL_DTYPE_FP32, 3u, mask_dims, dev, "mask", desc.mask, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 4u, "mask", st)) {
      return st;
    }

    if (has_gate) {
      if (!validate_buffer_view_shape(inputs[5], dtype, 5u, qkv_dims, dev, "gate", desc.gate, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 5u, "gate", st)) {
      return st;
    }

    if (write_lse) {
      if (!validate_buffer_view_shape(outputs[1], AFM_JAX_METAL_DTYPE_FP32, 4u, lse_dims, dev, "lse", desc.lse, st)) {
        return st;
      }
    } else if (!check_empty_slot(outputs, n_outputs, 1u, "lse", st)) {
      return st;
    }

    if (spans_overlap(desc.out, desc.q) ||
        spans_overlap(desc.out, desc.k) ||
        spans_overlap(desc.out, desc.v) ||
        spans_overlap(desc.out, desc.pair_bias) ||
        spans_overlap(desc.out, desc.mask) ||
        spans_overlap(desc.out, desc.gate) ||
        (write_lse && (spans_overlap(desc.lse, desc.out) ||
                       spans_overlap(desc.lse, desc.q) ||
                       spans_overlap(desc.lse, desc.k) ||
                       spans_overlap(desc.lse, desc.v) ||
                       spans_overlap(desc.lse, desc.pair_bias) ||
                       spans_overlap(desc.lse, desc.mask) ||
                       spans_overlap(desc.lse, desc.gate)))) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Conflicting overlapping MTLBuffer spans in triattn_fwd");
    }

    return dispatch_with_context(ctx, use_cmdbuf, "afm_metal_triattn_fwd_v1", [&](void* enc) {
      return afm_metal_triattn_fwd_v1(enc, &desc);
    });
  }
}

AfmJaxMetalStatusV1 afm_jax_metal_ffi_gemm_v1(
    const AfmJaxMetalContextV1* ctx,
    const AfmJaxMetalGemmAttrV1* attr,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t n_inputs,
    const AfmJaxMetalBufferViewV1* outputs,
    uint32_t n_outputs) {
  @autoreleasepool {
    clear_error();
    id<MTLDevice> dev = nil;
    bool use_cmdbuf = false;
    AfmJaxMetalStatusV1 st = validate_context(ctx, dev, use_cmdbuf);
    if (st != AFM_JAX_METAL_OK) return st;

    if (attr == nullptr ||
        attr->struct_bytes != sizeof(AfmJaxMetalGemmAttrV1) ||
        attr->version != AFM_JAX_METAL_FFI_ABI_VERSION ||
        (attr->flags & ~AFM_JAX_METAL_GEMM_FLAG_VALID_MASK) != 0u ||
        attr->reserved != 0u) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Invalid AfmJaxMetalGemmAttrV1 descriptor");
    }
    if (inputs == nullptr || n_inputs < 2u || n_inputs > 8u ||
        outputs == nullptr || n_outputs != 1u) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "gemm expects 2..8 inputs and exactly 1 output");
    }

    const bool has_bias = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_HAS_BIAS) != 0u;
    const bool has_res = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_HAS_RESIDUAL) != 0u;
    const bool has_gate = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_HAS_GATE) != 0u;
    const bool gate_silu = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_GATE_SILU) != 0u;
    const bool act_relu = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_ACT_RELU) != 0u;
    const bool act_silu = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_ACT_SILU) != 0u;
    const bool has_ln = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_HAS_LN) != 0u;
    const bool has_ln_bias = (attr->flags & AFM_JAX_METAL_GEMM_FLAG_HAS_LN_BIAS) != 0u;

    if (act_relu && act_silu) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "gemm cannot combine ACT_RELU and ACT_SILU");
    }
    if (has_ln_bias && !has_ln) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "HAS_LN_BIAS requires HAS_LN");
    }
    if (gate_silu && !has_gate) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "GATE_SILU requires HAS_GATE");
    }
    if ((has_bias && n_inputs <= 2u) ||
        (has_res && n_inputs <= 3u) ||
        (has_gate && n_inputs <= 4u) ||
        (has_ln && n_inputs <= 5u) ||
        (has_ln_bias && n_inputs <= 6u)) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Missing input slot required by gemm flags");
    }

    const uint32_t dtype = inputs[0].dtype;
    if (!is_float_compute_dtype(dtype)) {
      return fail(AFM_JAX_METAL_ERR_UNSUPPORTED,
                  "gemm supports FP32, FP16, or BF16");
    }
    if (inputs[0].rank != 2u || !view_trailing_dims_zero(inputs[0]) ||
        inputs[1].rank != 2u || !view_trailing_dims_zero(inputs[1])) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "gemm requires rank-2 x[M, K] and w[N, K]");
    }
    const uint32_t M = inputs[0].dims[0];
    const uint32_t K = inputs[0].dims[1];
    const uint32_t N = inputs[1].dims[0];
    const uint32_t K2 = inputs[1].dims[1];
    if (M == 0u || N == 0u || K == 0u || K != K2) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "gemm requires non-zero x[M, K] and w[N, K] with matching K");
    }
    if (K > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
      return fail(AFM_JAX_METAL_ERR_UNSUPPORTED,
                  "gemm requires K <= INT32_MAX");
    }

    const uint32_t x_dims[2] = {M, K};
    const uint32_t w_dims[2] = {N, K};
    const uint32_t mn_dims[2] = {M, N};
    const uint32_t n_dims[1] = {N};
    const uint32_t k_dims[1] = {K};

    AfmMetalGemmDescV1 desc{};
    desc.struct_bytes = sizeof(desc);
    desc.version = AFM_METAL_VERSION;
    desc.dtype = dtype;
    desc.flags = attr->flags;
    desc.M = M;
    desc.N = N;
    desc.K = K;
    desc.eps = attr->eps;
    desc.alpha = attr->alpha;

    if (!validate_buffer_view_shape(inputs[0], dtype, 2u, x_dims, dev, "x", desc.x, st) ||
        !validate_buffer_view_shape(inputs[1], dtype, 2u, w_dims, dev, "w", desc.w, st) ||
        !validate_buffer_view_shape(outputs[0], dtype, 2u, mn_dims, dev, "out", desc.out, st)) {
      return st;
    }

    if (has_bias) {
      if (!validate_buffer_view_shape(inputs[2], dtype, 1u, n_dims, dev, "bias", desc.bias, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 2u, "bias", st)) {
      return st;
    }

    if (has_res) {
      if (!validate_buffer_view_shape(inputs[3], dtype, 2u, mn_dims, dev, "residual", desc.residual, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 3u, "residual", st)) {
      return st;
    }

    if (has_gate) {
      if (!validate_buffer_view_shape(inputs[4], dtype, 2u, mn_dims, dev, "gate", desc.gate, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 4u, "gate", st)) {
      return st;
    }

    if (has_ln) {
      if (!validate_buffer_view_shape(inputs[5], AFM_JAX_METAL_DTYPE_FP32, 1u, k_dims, dev, "ln_gamma", desc.ln_gamma, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 5u, "ln_gamma", st)) {
      return st;
    }

    if (has_ln_bias) {
      if (!validate_buffer_view_shape(inputs[6], AFM_JAX_METAL_DTYPE_FP32, 1u, k_dims, dev, "ln_beta", desc.ln_beta, st)) {
        return st;
      }
    } else if (!check_empty_slot(inputs, n_inputs, 6u, "ln_beta", st)) {
      return st;
    }

    if (n_inputs > 7u && !view_is_absent(inputs[7])) {
      uint64_t mk_bytes = 0u;
      const uint64_t eb = dtype_elem_bytes(dtype);
      if (!has_ln) {
        return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                    "Unexpected non-NULL scratch slot when HAS_LN is unset");
      }
      if (!checked_mul_u64(uint64_t(M), uint64_t(K), mk_bytes) ||
          !checked_mul_u64(mk_bytes, eb, mk_bytes)) {
        return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "GEMM scratch size overflow");
      }
      if (!validate_scratch_view(inputs[7], dtype, mk_bytes, dev, desc.scratch, st)) {
        return st;
      }
    }

    if (spans_overlap(desc.out, desc.x) ||
        spans_overlap(desc.out, desc.w) ||
        spans_overlap(desc.out, desc.bias) ||
        spans_overlap(desc.out, desc.gate) ||
        spans_overlap(desc.out, desc.ln_gamma) ||
        spans_overlap(desc.out, desc.ln_beta) ||
        (has_res && spans_overlap(desc.out, desc.residual) &&
         !spans_exact_equal(desc.out, desc.residual)) ||
        (desc.scratch.buffer != nullptr &&
         (spans_overlap(desc.scratch, desc.out) ||
          spans_overlap(desc.scratch, desc.x) ||
          spans_overlap(desc.scratch, desc.w) ||
          spans_overlap(desc.scratch, desc.bias) ||
          spans_overlap(desc.scratch, desc.residual) ||
          spans_overlap(desc.scratch, desc.gate) ||
          spans_overlap(desc.scratch, desc.ln_gamma) ||
          spans_overlap(desc.scratch, desc.ln_beta)))) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Conflicting overlapping MTLBuffer spans in gemm");
    }

    return dispatch_with_context(ctx, use_cmdbuf, "afm_metal_gemm_v1", [&](void* enc) {
      return afm_metal_gemm_v1(enc, &desc);
    });
  }
}

AfmJaxMetalStatusV1 afm_jax_metal_ffi_run_selftest_triattn_v1(
    const AfmJaxMetalTriAttnSelftestDescV1* desc) {
  @autoreleasepool {
    clear_error();
    if (desc == nullptr ||
        desc->struct_bytes != sizeof(AfmJaxMetalTriAttnSelftestDescV1) ||
        desc->version != AFM_JAX_METAL_FFI_ABI_VERSION) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Invalid AfmJaxMetalTriAttnSelftestDescV1");
    }
    if (desc->mode != AFM_JAX_METAL_SELFTEST_MODE_ENCODER &&
        desc->mode != AFM_JAX_METAL_SELFTEST_MODE_CMDBUF) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Unsupported selftest mode (expected 0=encoder or 1=cmdbuf)");
    }
    if (!is_float_compute_dtype(desc->dtype)) {
      return fail(AFM_JAX_METAL_ERR_UNSUPPORTED,
                  "Selftest supports FP32, FP16, or BF16");
    }
    if ((desc->flags & ~AFM_JAX_METAL_TRIATTN_FLAG_VALID_MASK) != 0u) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Invalid selftest flags");
    }
    if (desc->B == 0u || desc->L == 0u || desc->H == 0u || desc->D == 0u ||
        desc->H > 32u || desc->D > 64u) {
      return fail(AFM_JAX_METAL_ERR_UNSUPPORTED, "Invalid selftest shape");
    }

    const uint64_t eb = dtype_elem_bytes(desc->dtype);
    const bool has_bias = (desc->flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS) != 0u;
    const bool bias_bhlh = (desc->flags & AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH) != 0u;
    const bool has_mask = (desc->flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK) != 0u;
    const bool has_gate = (desc->flags & AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE) != 0u;
    const bool write_lse = (desc->flags & AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE) != 0u;

    const uint64_t align_req = (has_mask || write_lse) ? 4u : eb;
    if ((desc->byte_offset % align_req) != 0u) {
      return fail(AFM_JAX_METAL_ERR_ALIGNMENT,
                  "Selftest byte_offset does not satisfy dtype alignment");
    }

    uint64_t bl = 0u, bll = 0u, bllh = 0u, bllhd = 0u;
    uint64_t qkv_bytes = 0u, bias_bytes = 0u, mask_bytes = 0u, lse_bytes = 0u;
    uint64_t check_tmp = 0u;
    if (!checked_mul_u64(uint64_t(desc->B), uint64_t(desc->L), bl) ||
        !checked_mul_u64(bl, uint64_t(desc->L), bll) ||
        !checked_mul_u64(bll, uint64_t(desc->H), bllh) ||
        !checked_mul_u64(bllh, uint64_t(desc->D), bllhd) ||
        !checked_mul_u64(bllhd, eb, qkv_bytes) ||
        !checked_mul_u64(bllh, eb, bias_bytes) ||
        !checked_mul_u64(bll, 4u, mask_bytes) ||
        !checked_mul_u64(bllh, 4u, lse_bytes) ||
        !checked_add_u64(desc->byte_offset, qkv_bytes, check_tmp) ||
        !checked_add_u64(check_tmp, kGuardTailBytes, check_tmp)) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Selftest buffer size overflow");
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
      NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
      if (all != nil && all.count > 0) dev = all[0];
    }
    if (dev == nil) {
      return fail(AFM_JAX_METAL_ERR_NO_DEVICE, "No Metal device available");
    }

    AfmJaxMetalStatusV1 init_st = afm_jax_metal_ffi_init_v1((__bridge void*)dev);
    if (init_st != AFM_JAX_METAL_OK) return init_st;

    const bool use_caller_qkv =
        (desc->q_f32 != nullptr && desc->k_f32 != nullptr && desc->v_f32 != nullptr);
    if (!use_caller_qkv &&
        (desc->q_f32 != nullptr || desc->k_f32 != nullptr || desc->v_f32 != nullptr)) {
      return fail(AFM_JAX_METAL_ERR_INVALID_ARG,
                  "Provide all three of q_f32, k_f32, v_f32 or leave all three NULL");
    }

    uint64_t rng = 0xC0FFEE123456789BULL;
    std::vector<float> q_h(static_cast<size_t>(bllhd));
    std::vector<float> k_h(static_cast<size_t>(bllhd));
    std::vector<float> v_h(static_cast<size_t>(bllhd));
    std::vector<float> bias_h(has_bias ? static_cast<size_t>(bllh) : 0u);
    std::vector<float> mask_h(has_mask ? static_cast<size_t>(bll) : 0u);
    std::vector<float> gate_h(has_gate ? static_cast<size_t>(bllhd) : 0u);

    for (size_t i = 0; i < q_h.size(); ++i) {
      q_h[i] = quantize_roundtrip(use_caller_qkv ? desc->q_f32[i] : synth_val(rng), desc->dtype);
      k_h[i] = quantize_roundtrip(use_caller_qkv ? desc->k_f32[i] : synth_val(rng), desc->dtype);
      v_h[i] = quantize_roundtrip(use_caller_qkv ? desc->v_f32[i] : synth_val(rng), desc->dtype);
    }
    if (has_bias) {
      for (size_t i = 0; i < bias_h.size(); ++i) {
        bias_h[i] = quantize_roundtrip(
            desc->pair_bias_f32 ? desc->pair_bias_f32[i] : (0.25f * synth_val(rng)),
            desc->dtype);
      }
    }
    if (has_mask) {
      for (size_t i = 0; i < mask_h.size(); ++i) {
        mask_h[i] = desc->mask_f32 ? desc->mask_f32[i] : ((i % 7u == 0u) ? 0.0f : 1.0f);
      }
    }
    if (has_gate) {
      for (size_t i = 0; i < gate_h.size(); ++i) {
        gate_h[i] = quantize_roundtrip(
            desc->gate_f32 ? desc->gate_f32[i] : synth_val(rng),
            desc->dtype);
      }
    }

    uint64_t q_tot = 0u, k_tot = 0u, v_tot = 0u, o_tot = 0u;
    uint64_t b_tot = 0u, m_tot = 0u, g_tot = 0u, l_tot = 0u;
    id<MTLBuffer> q_buf = alloc_guarded_buffer(dev, desc->byte_offset, qkv_bytes, q_tot);
    id<MTLBuffer> k_buf = alloc_guarded_buffer(dev, desc->byte_offset, qkv_bytes, k_tot);
    id<MTLBuffer> v_buf = alloc_guarded_buffer(dev, desc->byte_offset, qkv_bytes, v_tot);
    id<MTLBuffer> o_buf = alloc_guarded_buffer(dev, desc->byte_offset, qkv_bytes, o_tot);
    id<MTLBuffer> b_buf = has_bias ? alloc_guarded_buffer(dev, desc->byte_offset, bias_bytes, b_tot) : nil;
    id<MTLBuffer> m_buf = has_mask ? alloc_guarded_buffer(dev, desc->byte_offset, mask_bytes, m_tot) : nil;
    id<MTLBuffer> g_buf = has_gate ? alloc_guarded_buffer(dev, desc->byte_offset, qkv_bytes, g_tot) : nil;
    id<MTLBuffer> l_buf = write_lse ? alloc_guarded_buffer(dev, desc->byte_offset, lse_bytes, l_tot) : nil;
    if (q_buf == nil || k_buf == nil || v_buf == nil || o_buf == nil ||
        (has_bias && b_buf == nil) || (has_mask && m_buf == nil) ||
        (has_gate && g_buf == nil) || (write_lse && l_buf == nil)) {
      return fail(AFM_JAX_METAL_ERR_OOM_PREFLIGHT, "Failed to allocate selftest MTLBuffers");
    }

    write_typed_from_f32(static_cast<uint8_t*>(q_buf.contents) + desc->byte_offset, q_h.data(), q_h.size(), desc->dtype);
    write_typed_from_f32(static_cast<uint8_t*>(k_buf.contents) + desc->byte_offset, k_h.data(), k_h.size(), desc->dtype);
    write_typed_from_f32(static_cast<uint8_t*>(v_buf.contents) + desc->byte_offset, v_h.data(), v_h.size(), desc->dtype);
    if (has_bias) {
      write_typed_from_f32(static_cast<uint8_t*>(b_buf.contents) + desc->byte_offset, bias_h.data(), bias_h.size(), desc->dtype);
    }
    if (has_mask) {
      std::memcpy(static_cast<uint8_t*>(m_buf.contents) + desc->byte_offset, mask_h.data(), static_cast<size_t>(mask_bytes));
    }
    if (has_gate) {
      write_typed_from_f32(static_cast<uint8_t*>(g_buf.contents) + desc->byte_offset, gate_h.data(), gate_h.size(), desc->dtype);
    }

    AfmJaxMetalBufferViewV1 in_views[6]{};
    in_views[0] = {(__bridge void*)q_buf, desc->byte_offset, qkv_bytes, desc->dtype, 5u, {desc->B, desc->L, desc->L, desc->H, desc->D, 0u}};
    in_views[1] = {(__bridge void*)k_buf, desc->byte_offset, qkv_bytes, desc->dtype, 5u, {desc->B, desc->L, desc->L, desc->H, desc->D, 0u}};
    in_views[2] = {(__bridge void*)v_buf, desc->byte_offset, qkv_bytes, desc->dtype, 5u, {desc->B, desc->L, desc->L, desc->H, desc->D, 0u}};
    if (has_bias) {
      in_views[3] = {
          (__bridge void*)b_buf, desc->byte_offset, bias_bytes, desc->dtype, 4u,
          {desc->B, bias_bhlh ? desc->H : desc->L, desc->L, bias_bhlh ? desc->L : desc->H, 0u, 0u}};
    }
    if (has_mask) {
      in_views[4] = {(__bridge void*)m_buf, desc->byte_offset, mask_bytes, AFM_JAX_METAL_DTYPE_FP32, 3u, {desc->B, desc->L, desc->L, 0u, 0u, 0u}};
    }
    if (has_gate) {
      in_views[5] = {(__bridge void*)g_buf, desc->byte_offset, qkv_bytes, desc->dtype, 5u, {desc->B, desc->L, desc->L, desc->H, desc->D, 0u}};
    }

    AfmJaxMetalBufferViewV1 out_views[2]{};
    out_views[0] = {(__bridge void*)o_buf, desc->byte_offset, qkv_bytes, desc->dtype, 5u, {desc->B, desc->L, desc->L, desc->H, desc->D, 0u}};
    if (write_lse) {
      out_views[1] = {(__bridge void*)l_buf, desc->byte_offset, lse_bytes, AFM_JAX_METAL_DTYPE_FP32, 4u, {desc->B, desc->L, desc->L, desc->H, 0u, 0u}};
    }

    AfmJaxMetalTriAttnAttrV1 attr{};
    attr.struct_bytes = sizeof(attr);
    attr.version = AFM_JAX_METAL_FFI_ABI_VERSION;
    attr.flags = desc->flags;
    attr.scale = desc->scale;

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = (queue != nil) ? [queue commandBuffer] : nil;
    if (queue == nil || cb == nil) {
      return fail(AFM_JAX_METAL_ERR_RUNTIME, "Failed to create standalone Metal queue/command buffer");
    }

    AfmJaxMetalContextV1 ctx{};
    ctx.mtl_device = (__bridge void*)dev;
    AfmJaxMetalStatusV1 disp_st = AFM_JAX_METAL_OK;
    if (desc->mode == AFM_JAX_METAL_SELFTEST_MODE_ENCODER) {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (enc == nil) {
        return fail(AFM_JAX_METAL_ERR_RUNTIME, "Failed to create borrowed MTLComputeCommandEncoder");
      }
      ScopedEncoder guard(enc);
      ctx.mtl_command_encoder = (__bridge void*)guard.enc;
      disp_st = afm_jax_metal_ffi_triattn_fwd_v1(&ctx, &attr, in_views, 6u, out_views, 2u);
    } else {
      ctx.mtl_command_buffer = (__bridge void*)cb;
      disp_st = afm_jax_metal_ffi_triattn_fwd_v1(&ctx, &attr, in_views, 6u, out_views, 2u);
    }
    if (disp_st != AFM_JAX_METAL_OK) {
      return disp_st;
    }

    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      return fail(AFM_JAX_METAL_ERR_RUNTIME, "Standalone selftest command buffer failed");
    }

    if (!verify_guards(o_buf, desc->byte_offset, qkv_bytes, "out") ||
        (write_lse && !verify_guards(l_buf, desc->byte_offset, lse_bytes, "lse"))) {
      return AFM_JAX_METAL_ERR_RUNTIME;
    }

    std::vector<float> out_gpu(static_cast<size_t>(bllhd));
    read_typed_to_f32(static_cast<const uint8_t*>(o_buf.contents) + desc->byte_offset, out_gpu.data(), out_gpu.size(), desc->dtype);
    if (desc->out_f32 != nullptr) {
      std::memcpy(desc->out_f32, out_gpu.data(), out_gpu.size() * sizeof(float));
    }

    std::vector<float> lse_gpu(write_lse ? static_cast<size_t>(bllh) : 0u);
    if (write_lse) {
      std::memcpy(lse_gpu.data(), static_cast<const uint8_t*>(l_buf.contents) + desc->byte_offset, static_cast<size_t>(lse_bytes));
      if (desc->lse_f32 != nullptr) {
        std::memcpy(desc->lse_f32, lse_gpu.data(), lse_gpu.size() * sizeof(float));
      }
    }

    if (desc->out_max_abs_err != nullptr || desc->lse_max_abs_err != nullptr) {
      std::vector<float> out_ref;
      std::vector<float> lse_ref;
      compute_triattn_cpu_ref(desc->B, desc->L, desc->H, desc->D, desc->flags, desc->scale,
                              q_h, k_h, v_h, bias_h, mask_h, gate_h, out_ref, lse_ref);
      if (desc->out_max_abs_err != nullptr) {
        float max_err = 0.0f;
        for (size_t i = 0; i < out_gpu.size(); ++i) {
          const float e = std::fabs(out_gpu[i] - out_ref[i]);
          if (std::isnan(e) || e > max_err) max_err = std::isnan(e) ? std::numeric_limits<float>::infinity() : e;
        }
        *desc->out_max_abs_err = max_err;
      }
      if (desc->lse_max_abs_err != nullptr) {
        float max_err = 0.0f;
        if (write_lse) {
          for (size_t i = 0; i < lse_gpu.size(); ++i) {
            if (!std::isfinite(lse_gpu[i]) && !std::isfinite(lse_ref[i]) &&
                std::signbit(lse_gpu[i]) == std::signbit(lse_ref[i])) {
              continue;
            }
            const float e = std::fabs(lse_gpu[i] - lse_ref[i]);
            if (std::isnan(e) || e > max_err) max_err = std::isnan(e) ? std::numeric_limits<float>::infinity() : e;
          }
        }
        *desc->lse_max_abs_err = max_err;
      }
    }
    return AFM_JAX_METAL_OK;
  }
}

int afm_jax_metal_ffi_dispatch_v1(
    const char* target_name,
    void* mtl_device,
    void* mtl_command_encoder,
    uint32_t num_inputs,
    const AfmJaxMetalBufferViewV1* inputs,
    uint32_t num_outputs,
    const AfmJaxMetalBufferViewV1* outputs,
    const uint8_t* backend_config,
    uint64_t backend_config_len,
    char* err_buf,
    uint64_t err_buf_cap) {
  try {
    @autoreleasepool {
      clear_error();
      if (target_name == nullptr || target_name[0] == '\0') {
        const auto st = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "NULL or empty target_name");
        write_err_buf(err_buf, err_buf_cap, g_last_error);
        return static_cast<int>(st);
      }
      AfmJaxMetalContextV1 ctx{};
      ctx.mtl_device = mtl_device;
      ctx.mtl_command_encoder = mtl_command_encoder;
      ctx.mtl_command_buffer = nullptr;

      id<MTLDevice> dev = nil;
      bool use_cmdbuf = false;
      AfmJaxMetalStatusV1 st = validate_context(&ctx, dev, use_cmdbuf);
      if (st != AFM_JAX_METAL_OK || use_cmdbuf || dev == nil) {
        if (st == AFM_JAX_METAL_OK) st = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "dispatch_v1 requires borrowed encoder and device");
        write_err_buf(err_buf, err_buf_cap, g_last_error);
        return static_cast<int>(st);
      }

      st = afm_jax_metal_ffi_init_v1((__bridge void*)dev);
      if (st != AFM_JAX_METAL_OK) {
        write_err_buf(err_buf, err_buf_cap, g_last_error);
        return static_cast<int>(st);
      }
      id<MTLComputeCommandEncoder> enc_obj = (__bridge id<MTLComputeCommandEncoder>)mtl_command_encoder;

      if (std::strcmp(target_name, "afm_metal_ffi.triattn_fwd_v1") == 0) {
        AfmJaxMetalTriAttnAttrV1 attr{};
        if (!read_attr_prefix(backend_config, backend_config_len, attr, st) ||
            backend_config_len != sizeof(attr)) {
          if (st == AFM_JAX_METAL_OK) st = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected triattn_fwd backend_config size");
        } else if (inputs == nullptr || num_inputs < 3u || num_inputs > 6u ||
                   outputs == nullptr || num_outputs < 1u || num_outputs > 2u) {
          st = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "triattn_fwd expects 3..6 inputs and 1..2 outputs");
        } else {
          AfmJaxMetalBufferViewV1 in_v[6]{};
          AfmJaxMetalBufferViewV1 out_v[2]{};
          for (uint32_t i = 0u; i < num_inputs; ++i) in_v[i] = view_eff_absent(inputs[i]) ? empty_view() : inputs[i];
          for (uint32_t i = 0u; i < num_outputs; ++i) out_v[i] = view_eff_absent(outputs[i]) ? empty_view() : outputs[i];
          st = afm_jax_metal_ffi_triattn_fwd_v1(&ctx, &attr, in_v, num_inputs, out_v, num_outputs);
        }
      } else if (std::strcmp(target_name, "afm_metal_ffi.gemm_v1") == 0) {
        AfmJaxMetalGemmAttrV1 attr{};
        if (!read_attr_prefix(backend_config, backend_config_len, attr, st) ||
            backend_config_len != sizeof(attr)) {
          if (st == AFM_JAX_METAL_OK) st = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "Unexpected gemm backend_config size");
        } else if (inputs == nullptr || num_inputs < 2u || num_inputs > 8u ||
                   outputs == nullptr || num_outputs < 1u || num_outputs > 2u) {
          st = fail(AFM_JAX_METAL_ERR_INVALID_ARG, "gemm expects 2..8 inputs and 1..2 outputs");
        } else {
          AfmJaxMetalBufferViewV1 in_v[8]{};
          for (uint32_t i = 0u; i < num_inputs; ++i) in_v[i] = view_eff_absent(inputs[i]) ? empty_view() : inputs[i];
          uint32_t eff_n_in = num_inputs;
          if (num_outputs == 2u && !view_eff_absent(outputs[1])) {
            in_v[7] = outputs[1];
            eff_n_in = 8u;
          }
          st = afm_jax_metal_ffi_gemm_v1(&ctx, &attr, in_v, eff_n_in, outputs, 1u);
        }
      } else if (std::strcmp(target_name, "afm_metal_ffi.single_apb_fwd_v1") == 0) {
        st = dispatch_single_apb(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.trimul_full_v1") == 0) {
        st = dispatch_trimul_full(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.pair_swiglu_v1") == 0) {
        st = dispatch_pair_swiglu(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.atom_window_attn_v1") == 0) {
        st = dispatch_atom_window_attn(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.horn_align_v1") == 0) {
        st = dispatch_horn_align(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.pairformer_stack_fwd_v1") == 0) {
        st = dispatch_pairformer_stack(dev, enc_obj, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.msa_stack_fwd_v1") == 0) {
        st = dispatch_msa_stack(dev, enc_obj, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.diff_transformer_fwd_v1") == 0) {
        st = dispatch_diff_transformer(dev, enc_obj, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.triattn_bwd_v1") == 0) {
        st = dispatch_triattn_bwd(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.single_apb_bwd_v1") == 0) {
        st = dispatch_single_apb_bwd(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.pair_swiglu_bwd_v1") == 0) {
        st = dispatch_pair_swiglu_bwd(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.trimul_bwd_v1") == 0) {
        st = dispatch_trimul_bwd(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.ipa_fwd_v2") == 0) {
        st = dispatch_ipa_fwd_v2(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.ipa_bwd_v2") == 0) {
        st = dispatch_ipa_bwd_v2(dev, mtl_command_encoder, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else if (std::strcmp(target_name, "afm_metal_ffi.structure_module_fwd_v1") == 0) {
        st = dispatch_structure_module_fwd(dev, enc_obj, num_inputs, inputs, num_outputs, outputs, backend_config, backend_config_len);
      } else {
        st = fail(AFM_JAX_METAL_ERR_UNSUPPORTED, std::string("Unknown external FFI target: ") + target_name);
      }

      if (st != AFM_JAX_METAL_OK) {
        write_err_buf(err_buf, err_buf_cap, g_last_error);
      }
      return static_cast<int>(st);
    }
  } catch (const std::exception& exc) {
    g_last_error = std::string("Exception in afm_jax_metal_ffi_dispatch_v1: ") + exc.what();
    write_err_buf(err_buf, err_buf_cap, g_last_error);
    return static_cast<int>(AFM_JAX_METAL_ERR_RUNTIME);
  } catch (...) {
    g_last_error = "Unknown C++ exception in afm_jax_metal_ffi_dispatch_v1";
    write_err_buf(err_buf, err_buf_cap, g_last_error);
    return static_cast<int>(AFM_JAX_METAL_ERR_RUNTIME);
  }
}

AfmJaxMetalStatusV1 afm_jax_metal_ffi_register_with_metaljax_v1(void* metaljax_dl_handle) {
  clear_error();
  using DispatchFn = int (*)(
      const char*, void*, void*, uint32_t, const AfmJaxMetalBufferViewV1*,
      uint32_t, const AfmJaxMetalBufferViewV1*, const uint8_t*, uint64_t, char*, uint64_t);
  using RegisterFn = int (*)(DispatchFn);
  void* handle = (metaljax_dl_handle != nullptr) ? metaljax_dl_handle : RTLD_DEFAULT;
  void* sym = dlsym(handle, "metaljax_register_external_ffi");
  if (sym == nullptr) {
    return fail(AFM_JAX_METAL_ERR_UNSUPPORTED,
                "Symbol metaljax_register_external_ffi not found in metaljax handle");
  }
  auto reg_fn = reinterpret_cast<RegisterFn>(sym);
  const int rc = reg_fn(&afm_jax_metal_ffi_dispatch_v1);
  if (rc != 0) {
    return fail(AFM_JAX_METAL_ERR_RUNTIME,
                std::string("metaljax_register_external_ffi returned ") + std::to_string(rc));
  }
  return AFM_JAX_METAL_OK;
}

}  // extern "C"
