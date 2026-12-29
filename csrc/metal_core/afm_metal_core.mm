/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
/*
 * Framework-agnostic Apple Silicon Metal runtime core
 * (`libariax_formers_core_metal.dylib`).
 *
 * - Loads precompiled `ariax_formers.metallib` when available, else compiles
 *   `afm_metal_kernels.metal` via Metal's native runtime compiler
 *   (`newLibraryWithSource:options:error:`) with strict IEEE-FP32 math mode
 *   (`fastMathEnabled = NO` / `MTLMathModeSafe`).
 * - Caches `id<MTLComputePipelineState>` per kernel name behind a mutex.
 * - Provides unified-memory preflight governor via
 *   `recommendedMaxWorkingSetSize` and `currentAllocatedSize`.
 * - Encodes directly onto caller-owned `id<MTLComputeCommandEncoder>` and
 *   NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "afm_metal_v1.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

std::mutex g_mutex;
id<MTLDevice> g_device = nil;
id<MTLLibrary> g_library = nil;
std::unordered_map<std::string, id<MTLComputePipelineState>> g_pipelines;
std::string g_shader_mode = "uninitialized";
std::string g_last_error;

void set_error(const std::string& msg) {
  g_last_error = msg;
}

void set_error_nserror(const char* prefix, NSError* err) {
  if (err != nil) {
    NSString* desc = [err localizedDescription];
    std::string s = prefix;
    s += ": ";
    s += desc ? [desc UTF8String] : "unknown error";
    set_error(s);
  } else {
    set_error(prefix);
  }
}

uint64_t dtype_elem_bytes(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return 4u;
    case AFM_METAL_DTYPE_FP16: return 2u;
    case AFM_METAL_DTYPE_BF16: return 2u;
    case AFM_METAL_DTYPE_I32:  return 4u;
    case AFM_METAL_DTYPE_U8:   return 1u;
    default: return 0u;
  }
}

const char* dtype_suffix(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return "f32";
    case AFM_METAL_DTYPE_FP16: return "f16";
    case AFM_METAL_DTYPE_BF16: return "bf16";
    default: return nullptr;
  }
}

bool valid_span(const AfmMetalSpanV1& s, uint64_t need_bytes, uint64_t align_bytes, const char* name) {
  if (s.buffer == nullptr) {
    set_error(std::string("NULL Metal buffer for ") + name);
    return false;
  }
  if (align_bytes > 1u && (s.offset % align_bytes) != 0u) {
    set_error(std::string("Unaligned byte offset for ") + name);
    return false;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (s.offset > buf_len || s.bytes > buf_len - s.offset) {
    set_error(std::string("Buffer span exceeds MTLBuffer length for ") + name);
    return false;
  }
  if (s.bytes < need_bytes) {
    set_error(std::string("Buffer span too small for ") + name);
    return false;
  }
  return true;
}

bool valid_opt_span(const AfmMetalSpanV1& s, bool required, uint64_t need_bytes, uint64_t align_bytes, const char* name) {
  if (!required && s.buffer == nullptr) return true;
  return valid_span(s, need_bytes, align_bytes, name);
}

void bind_span(id<MTLComputeCommandEncoder> enc, const AfmMetalSpanV1& s, NSUInteger idx) {
  if (s.buffer != nullptr) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
    [enc setBuffer:buf offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
  } else {
    [enc setBuffer:nil offset:0 atIndex:idx];
  }
}

id<MTLDevice> ensure_device_locked(void* device_obj) {
  id<MTLDevice> dev = (device_obj != nullptr)
      ? (__bridge id<MTLDevice>)device_obj
      : g_device;
  if (dev == nil) {
    dev = MTLCreateSystemDefaultDevice();
  }
  return dev;
}

void configure_strict_math_options(MTLCompileOptions* opts) {
#if defined(__MAC_15_0)
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeSafe;
    return;
  }
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
}

bool try_load_library_from_paths_locked(
    id<MTLDevice> dev,
    const char* metallib_path,
    const char* metal_source_path) {
  NSError* err = nil;

  // Locate sibling directory of this dylib for fallback search.
  std::string sibling_dir;
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_api_version), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    auto slash = p.find_last_of('/');
    if (slash != std::string::npos) sibling_dir = p.substr(0, slash);
  }

  // 1) Precompiled .metallib (explicit arg -> env -> sibling)
  const char* env_lib = std::getenv("AFM_METAL_METALLIB");
  std::string lib_candidates[3];
  int n_lib = 0;
  if (metallib_path && metallib_path[0]) lib_candidates[n_lib++] = metallib_path;
  if (env_lib && env_lib[0]) lib_candidates[n_lib++] = env_lib;
  if (!sibling_dir.empty()) lib_candidates[n_lib++] = sibling_dir + "/ariax_formers.metallib";

  for (int i = 0; i < n_lib; ++i) {
    NSString* ns_path = [NSString stringWithUTF8String:lib_candidates[i].c_str()];
    if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
      NSURL* url = [NSURL fileURLWithPath:ns_path];
      err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
      if (lib != nil) {
        g_library = lib;
        g_shader_mode = "metallib";
        return true;
      }
      set_error_nserror("Failed to load metallib", err);
    }
  }

  // 2) Runtime source compilation (`newLibraryWithSource`) when AOT .metallib is absent
  const char* env_src = std::getenv("AFM_METAL_KERNEL_SOURCE");
  std::string src_candidates[3];
  int n_src = 0;
  if (metal_source_path && metal_source_path[0]) src_candidates[n_src++] = metal_source_path;
  if (env_src && env_src[0]) src_candidates[n_src++] = env_src;
  if (!sibling_dir.empty()) src_candidates[n_src++] = sibling_dir + "/afm_metal_kernels.metal";

  for (int i = 0; i < n_src; ++i) {
    NSString* ns_path = [NSString stringWithUTF8String:src_candidates[i].c_str()];
    if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
      err = nil;
      NSString* src = [NSString stringWithContentsOfFile:ns_path
                                                encoding:NSUTF8StringEncoding
                                                   error:&err];
      if (src == nil) {
        set_error_nserror("Failed to read Metal source", err);
        continue;
      }
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      configure_strict_math_options(opts);
      err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
      if (lib != nil) {
        g_library = lib;
        g_shader_mode = "source";
        return true;
      }
      set_error_nserror("Failed to compile Metal source", err);
      return false;
    }
  }

  if (g_last_error.empty()) {
    set_error("Unable to locate ariax_formers.metallib or afm_metal_kernels.metal");
  }
  return false;
}

id<MTLComputePipelineState> get_pipeline_locked(const std::string& name) {
  auto it = g_pipelines.find(name);
  if (it != g_pipelines.end()) return it->second;
  if (g_device == nil || g_library == nil) {
    set_error("Metal core is not initialized");
    return nil;
  }
  NSString* ns_name = [NSString stringWithUTF8String:name.c_str()];
  id<MTLFunction> fn = [g_library newFunctionWithName:ns_name];
  if (fn == nil) {
    set_error("Metal kernel not found: " + name);
    return nil;
  }
  NSError* err = nil;
  id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
  if (pso == nil) {
    set_error_nserror(("Failed to build pipeline for " + name).c_str(), err);
    return nil;
  }
  g_pipelines.emplace(name, pso);
  return pso;
}

struct alignas(4) PairSwigluParamsGpu {
  uint32_t M;
  uint32_t C;
  uint32_t H;
  uint32_t flags;
  float eps;
  float inv_C;
  uint32_t pad0;
  uint32_t pad1;
};

struct alignas(4) TriAttnParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t flags;
  float scale;
  uint32_t pad0;
  uint32_t pad1;
};

struct alignas(4) TriMulGateParamsGpu {
  uint32_t M;
  uint32_t C;
  uint32_t Cm;
  uint32_t flags;
  float eps;
  float inv_C;
  float inv_Cm;
  uint32_t pad0;
};

struct alignas(4) EsmcAttnParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t norm_kind;
  uint32_t flags;
  float scale;
  float inv_log_base;
  float eps;
  uint32_t pad0;
};

struct alignas(4) MpnnStepParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t K;
  uint32_t C;
  uint32_t FF;
  uint32_t vocab;
  uint32_t sample_vocab;
  uint32_t step_start;
  uint32_t num_steps;
  uint32_t act_kind;
  uint32_t flags;
  float msg_scale;
  float temp;
  float eps;
  float inv_C;
  uint32_t pad0;
};

struct alignas(4) FlashIpaParamsGpu {
  uint32_t B;
  uint32_t N;
  uint32_t H;
  uint32_t C_h;
  uint32_t N_qp;
  uint32_t N_vp;
  uint32_t C_z;
  uint32_t flags;
  float s_sc;
  float s_pt;
  float s_pr;
  float norm_eps;
};

} // namespace

extern "C" {

uint32_t afm_metal_api_version(void) {
  return AFM_METAL_VERSION;
}

const char* afm_metal_last_error_v1(void) {
  std::lock_guard<std::mutex> lk(g_mutex);
  return g_last_error.c_str();
}

const char* afm_metal_shader_mode_v1(void) {
  std::lock_guard<std::mutex> lk(g_mutex);
  return g_shader_mode.c_str();
}

AfmMetalStatusV1 afm_metal_init_v1(
    void* device_obj,
    const char* metallib_path,
    const char* metal_source_path) {
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(g_mutex);
    g_last_error.clear();
    id<MTLDevice> dev = ensure_device_locked(device_obj);
    if (dev == nil) {
      set_error("No Metal device available");
      return AFM_METAL_ERR_NO_DEVICE;
    }
    if (g_device == dev && g_library != nil) {
      return AFM_METAL_OK;
    }
    if (g_device != dev) {
      g_device = dev;
      g_library = nil;
      g_pipelines.clear();
      g_shader_mode = "uninitialized";
    }
    if (!try_load_library_from_paths_locked(dev, metallib_path, metal_source_path)) {
      return AFM_METAL_ERR_COMPILE;
    }
    return AFM_METAL_OK;
  }
}

AfmMetalStatusV1 afm_metal_init_source_v1(
    void* device_obj,
    const char* msl_source,
    size_t msl_source_len) {
  if (msl_source == nullptr || msl_source_len == 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Empty MSL source");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(g_mutex);
    g_last_error.clear();
    id<MTLDevice> dev = ensure_device_locked(device_obj);
    if (dev == nil) {
      set_error("No Metal device available");
      return AFM_METAL_ERR_NO_DEVICE;
    }
    NSString* src = [[NSString alloc] initWithBytes:msl_source
                                             length:msl_source_len
                                           encoding:NSUTF8StringEncoding];
    if (src == nil) {
      set_error("Invalid UTF-8 in MSL source");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    configure_strict_math_options(opts);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
      set_error_nserror("Failed to compile inline MSL source", err);
      return AFM_METAL_ERR_COMPILE;
    }
    g_device = dev;
    g_library = lib;
    g_pipelines.clear();
    g_shader_mode = "source";
    return AFM_METAL_OK;
  }
}

AfmMetalStatusV1 afm_metal_query_memory_v1(AfmMetalMemoryInfoV1* out) {
  if (out == nullptr || out->struct_bytes < sizeof(AfmMetalMemoryInfoV1)) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Invalid AfmMetalMemoryInfoV1 output pointer");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(g_mutex);
    id<MTLDevice> dev = ensure_device_locked(nullptr);
    if (dev == nil) {
      set_error("No Metal device available");
      return AFM_METAL_ERR_NO_DEVICE;
    }
    out->struct_bytes = sizeof(AfmMetalMemoryInfoV1);
    out->has_unified_memory = dev.hasUnifiedMemory ? 1u : 0u;
    out->recommended_max_working_set_bytes = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
    out->current_allocated_bytes = static_cast<uint64_t>(dev.currentAllocatedSize);
    out->max_buffer_length_bytes = static_cast<uint64_t>(dev.maxBufferLength);
    out->max_threadgroup_memory_bytes = static_cast<uint64_t>(dev.maxThreadgroupMemoryLength);
    MTLSize tg = dev.maxThreadsPerThreadgroup;
    out->max_threads_per_threadgroup = static_cast<uint32_t>(tg.width);
    out->reserved = 0u;
    return AFM_METAL_OK;
  }
}

AfmMetalStatusV1 afm_metal_check_memory_fit_v1(
    uint64_t requested_bytes,
    uint64_t headroom_bytes,
    uint32_t* fits_out,
    uint32_t* recommend_chunked_out) {
  if (fits_out == nullptr || recommend_chunked_out == nullptr) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("NULL output pointer in afm_metal_check_memory_fit_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  AfmMetalMemoryInfoV1 info{};
  info.struct_bytes = sizeof(info);
  AfmMetalStatusV1 st = afm_metal_query_memory_v1(&info);
  if (st != AFM_METAL_OK) return st;

  const uint64_t limit = info.recommended_max_working_set_bytes;
  const uint64_t cur = info.current_allocated_bytes;
  const uint64_t eff_headroom = (headroom_bytes > 0u) ? headroom_bytes : (limit / 10u);
  const bool fits = (cur <= limit) &&
                    (requested_bytes <= info.max_buffer_length_bytes) &&
                    (requested_bytes <= (limit - cur)) &&
                    ((limit - cur - requested_bytes) >= eff_headroom);
  const bool warn_chunk = (cur + requested_bytes) > (limit * 7u / 10u);
  *fits_out = fits ? 1u : 0u;
  *recommend_chunked_out = (!fits || warn_chunk) ? 1u : 0u;
  return fits ? AFM_METAL_OK : AFM_METAL_ERR_OOM_PREFLIGHT;
}

AfmMetalStatusV1 afm_metal_pair_swiglu_v1(
    void* encoder_obj,
    const AfmMetalPairSwigluDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalPairSwigluDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PSWIGLU_FLAG_VALID_MASK) != 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Invalid descriptor for afm_metal_pair_swiglu_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->M == 0u || desc->C == 0u || desc->H == 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Unsupported dtype or zero shape in afm_metal_pair_swiglu_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  if (desc->C > 1024u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("afm_metal_pair_swiglu_v1 supports C <= 1024");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_ln = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_LN) != 0u;
  const bool has_bias = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN) != 0u;
  const bool has_res = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL) != 0u;
  const uint64_t mc_bytes = uint64_t(desc->M) * uint64_t(desc->C) * eb;
  const uint64_t hc_bytes = uint64_t(desc->H) * uint64_t(desc->C) * eb;
  const uint64_t c_f32_bytes = uint64_t(desc->C) * 4u;

  std::lock_guard<std::mutex> lk(g_mutex);
  if (!valid_span(desc->x, mc_bytes, eb, "x") ||
      !valid_opt_span(desc->ln_gamma, has_ln, c_f32_bytes, 4u, "ln_gamma") ||
      !valid_opt_span(desc->ln_beta, has_ln, c_f32_bytes, 4u, "ln_beta") ||
      !valid_span(desc->w_gate, hc_bytes, eb, "w_gate") ||
      !valid_span(desc->w_value, hc_bytes, eb, "w_value") ||
      !valid_span(desc->w_down, hc_bytes, eb, "w_down") ||
      !valid_opt_span(desc->b_down, has_bias, c_f32_bytes, 4u, "b_down") ||
      !valid_opt_span(desc->residual, has_res, mc_bytes, eb, "residual") ||
      !valid_span(desc->out, mc_bytes, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  const bool aligned_fast = (desc->C <= 128u) &&
                            ((desc->C % 32u) == 0u) &&
                            ((desc->H % 32u) == 0u) &&
                            ((desc->w_gate.offset % 16u) == 0u) &&
                            ((desc->w_value.offset % 16u) == 0u) &&
                            ((desc->w_down.offset % 16u) == 0u);
  const bool use_sg = (desc->C <= 128u);
  const std::string kname =
      std::string(aligned_fast ? "afm_pair_swiglu_fast_"
                               : (use_sg ? "afm_pair_swiglu_sg_" : "afm_pair_swiglu_gen_")) +
      sfx;
  id<MTLComputePipelineState> pso = get_pipeline_locked(kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  PairSwigluParamsGpu params{};
  params.M = desc->M;
  params.C = desc->C;
  params.H = desc->H;
  params.flags = desc->flags;
  params.eps = desc->eps > 0.0f ? desc->eps : 1e-5f;
  params.inv_C = 1.0f / static_cast<float>(desc->C);

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  [enc setComputePipelineState:pso];
  bind_span(enc, desc->x, 0);
  bind_span(enc, desc->ln_gamma, 1);
  bind_span(enc, desc->ln_beta, 2);
  bind_span(enc, desc->w_gate, 3);
  bind_span(enc, desc->w_value, 4);
  bind_span(enc, desc->w_down, 5);
  bind_span(enc, desc->b_down, 6);
  bind_span(enc, desc->residual, 7);
  bind_span(enc, desc->out, 8);
  [enc setBytes:&params length:sizeof(params) atIndex:9];

  if (aligned_fast) {
    const uint32_t bm = (desc->dtype == AFM_METAL_DTYPE_FP32) ? 32u : 64u;
    const NSUInteger n_groups = (desc->M + bm - 1u) / bm;
    const NSUInteger n_threads = (bm / 8u) * 32u;
    [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(n_threads, 1, 1)];
  } else {
    const NSUInteger n_groups = use_sg ? ((desc->M + 31u) / 32u) : desc->M;
    [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_triattn_fwd_v1(
    void* encoder_obj,
    const AfmMetalTriAttnDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalTriAttnDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_TRIATTN_FLAG_VALID_MASK) != 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Invalid descriptor for afm_metal_triattn_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->B == 0u || desc->L == 0u || desc->H == 0u ||
      desc->D == 0u || desc->H > 32u || desc->D > 64u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Unsupported dtype or shape in afm_metal_triattn_fwd_v1 (require H<=32, D<=64)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_bias = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_BIAS) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_MASK) != 0u;
  const bool has_gate = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_GATE) != 0u;
  const bool write_lse = (desc->flags & AFM_METAL_TRIATTN_FLAG_WRITE_LSE) != 0u;
  const uint64_t qkv_bytes = uint64_t(desc->B) * desc->L * desc->L * desc->H * desc->D * eb;
  const uint64_t bias_bytes = uint64_t(desc->B) * desc->L * desc->L * desc->H * eb;
  const uint64_t mask_bytes = uint64_t(desc->B) * desc->L * desc->L * 4u;
  const uint64_t lse_bytes = uint64_t(desc->B) * desc->L * desc->L * desc->H * 4u;

  std::lock_guard<std::mutex> lk(g_mutex);
  if (!valid_span(desc->q, qkv_bytes, eb, "q") ||
      !valid_span(desc->k, qkv_bytes, eb, "k") ||
      !valid_span(desc->v, qkv_bytes, eb, "v") ||
      !valid_opt_span(desc->pair_bias, has_bias, bias_bytes, eb, "pair_bias") ||
      !valid_opt_span(desc->mask, has_mask, mask_bytes, 4u, "mask") ||
      !valid_opt_span(desc->gate, has_gate, qkv_bytes, eb, "gate") ||
      !valid_span(desc->out, qkv_bytes, eb, "out") ||
      !valid_opt_span(desc->lse, write_lse, lse_bytes, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputePipelineState> pso = get_pipeline_locked(std::string("afm_triattn_fwd_") + sfx);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  TriAttnParamsGpu params{};
  params.B = desc->B;
  params.L = desc->L;
  params.H = desc->H;
  params.D = desc->D;
  params.flags = desc->flags;
  params.scale = (desc->scale != 0.0f) ? desc->scale : (1.0f / std::sqrt(static_cast<float>(desc->D)));

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q, 0);
  bind_span(enc, desc->k, 1);
  bind_span(enc, desc->v, 2);
  bind_span(enc, desc->pair_bias, 3);
  bind_span(enc, desc->mask, 4);
  bind_span(enc, desc->gate, 5);
  bind_span(enc, desc->out, 6);
  bind_span(enc, desc->lse, 7);
  [enc setBytes:&params length:sizeof(params) atIndex:8];

  const NSUInteger q_tiles = (desc->L + 7u) / 8u;
  const NSUInteger blh = NSUInteger(desc->B) * NSUInteger(desc->L) * NSUInteger(desc->H);
  [enc dispatchThreadgroups:MTLSizeMake(q_tiles, blh, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_trimul_gate_v1(
    void* encoder_obj,
    const AfmMetalTriMulGateDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalTriMulGateDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_TRIMUL_FLAG_VALID_MASK) != 0u ||
      (desc->mode != AFM_METAL_TRIMUL_MODE_IN_GATE &&
       desc->mode != AFM_METAL_TRIMUL_MODE_OUT_GATE)) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Invalid descriptor for afm_metal_trimul_gate_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->M == 0u || desc->Cm == 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Unsupported dtype or zero shape in afm_metal_trimul_gate_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool preproj  = (desc->flags & AFM_METAL_TRIMUL_FLAG_PREPROJECTED) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_TRIMUL_FLAG_HAS_MASK) != 0u;
  const bool has_bias = (desc->flags & AFM_METAL_TRIMUL_FLAG_HAS_BIAS) != 0u;
  const bool has_res  = (desc->flags & AFM_METAL_TRIMUL_FLAG_HAS_RESIDUAL) != 0u;
  const bool write_xn = (desc->flags & AFM_METAL_TRIMUL_FLAG_WRITE_XNORM) != 0u;

  TriMulGateParamsGpu params{};
  params.M = desc->M;
  params.C = desc->C;
  params.Cm = desc->Cm;
  params.flags = desc->flags;
  params.eps = desc->eps > 0.0f ? desc->eps : 1e-5f;
  params.inv_C = (desc->C > 0u) ? (1.0f / static_cast<float>(desc->C)) : 0.0f;
  params.inv_Cm = 1.0f / static_cast<float>(desc->Cm);

  std::lock_guard<std::mutex> lk(g_mutex);
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;

  if (desc->mode == AFM_METAL_TRIMUL_MODE_IN_GATE) {
    const uint64_t mcm_bytes = uint64_t(desc->M) * desc->Cm * eb;
    const uint64_t m_f32 = uint64_t(desc->M) * 4u;
    if (preproj) {
      if (!valid_span(desc->a_proj, mcm_bytes, eb, "a_proj") ||
          !valid_span(desc->ga_proj, mcm_bytes, eb, "ga_proj") ||
          !valid_span(desc->b_proj, mcm_bytes, eb, "b_proj") ||
          !valid_span(desc->gb_proj, mcm_bytes, eb, "gb_proj") ||
          !valid_opt_span(desc->mask, has_mask, m_f32, 4u, "mask") ||
          !valid_span(desc->out_a, mcm_bytes, eb, "out_a") ||
          !valid_span(desc->out_b, mcm_bytes, eb, "out_b")) {
        return AFM_METAL_ERR_ALIGNMENT;
      }
      id<MTLComputePipelineState> pso = get_pipeline_locked(std::string("afm_trimul_in_pre_") + sfx);
      if (pso == nil) return AFM_METAL_ERR_COMPILE;
      [enc setComputePipelineState:pso];
      bind_span(enc, desc->a_proj, 0);
      bind_span(enc, desc->ga_proj, 1);
      bind_span(enc, desc->b_proj, 2);
      bind_span(enc, desc->gb_proj, 3);
      bind_span(enc, desc->mask, 4);
      bind_span(enc, desc->out_a, 5);
      bind_span(enc, desc->out_b, 6);
      [enc setBytes:&params length:sizeof(params) atIndex:7];
      const NSUInteger total = NSUInteger(desc->M) * NSUInteger(desc->Cm);
      const NSUInteger tpg = 256u;
      [enc dispatchThreads:MTLSizeMake(total, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
      return AFM_METAL_OK;
    }

    if (desc->C == 0u || desc->C > 1024u) {
      set_error("Fused trimul IN_GATE requires 1 <= C <= 1024");
      return AFM_METAL_ERR_UNSUPPORTED;
    }
    const uint64_t mc_bytes = uint64_t(desc->M) * desc->C * eb;
    const uint64_t cmc_bytes = uint64_t(desc->Cm) * desc->C * eb;
    const uint64_t c_f32 = uint64_t(desc->C) * 4u;
    const uint64_t cm_f32 = uint64_t(desc->Cm) * 4u;
    if (!valid_span(desc->z, mc_bytes, eb, "z") ||
        !valid_opt_span(desc->mask, has_mask, m_f32, 4u, "mask") ||
        !valid_span(desc->ln_gamma, c_f32, 4u, "ln_gamma") ||
        !valid_span(desc->ln_beta, c_f32, 4u, "ln_beta") ||
        !valid_span(desc->w_a, cmc_bytes, eb, "w_a") ||
        !valid_opt_span(desc->b_a, has_bias, cm_f32, 4u, "b_a") ||
        !valid_span(desc->w_ga, cmc_bytes, eb, "w_ga") ||
        !valid_opt_span(desc->b_ga, has_bias, cm_f32, 4u, "b_ga") ||
        !valid_span(desc->w_b, cmc_bytes, eb, "w_b") ||
        !valid_opt_span(desc->b_b, has_bias, cm_f32, 4u, "b_b") ||
        !valid_span(desc->w_gb, cmc_bytes, eb, "w_gb") ||
        !valid_opt_span(desc->b_gb, has_bias, cm_f32, 4u, "b_gb") ||
        !valid_span(desc->out_a, mcm_bytes, eb, "out_a") ||
        !valid_span(desc->out_b, mcm_bytes, eb, "out_b") ||
        !valid_opt_span(desc->out_xnorm, write_xn, mc_bytes, eb, "out_xnorm")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    id<MTLComputePipelineState> pso = get_pipeline_locked(std::string("afm_trimul_in_fused_") + sfx);
    if (pso == nil) return AFM_METAL_ERR_COMPILE;
    [enc setComputePipelineState:pso];
    bind_span(enc, desc->z, 0);
    bind_span(enc, desc->mask, 1);
    bind_span(enc, desc->ln_gamma, 2);
    bind_span(enc, desc->ln_beta, 3);
    bind_span(enc, desc->w_a, 4);
    bind_span(enc, desc->b_a, 5);
    bind_span(enc, desc->w_ga, 6);
    bind_span(enc, desc->b_ga, 7);
    bind_span(enc, desc->w_b, 8);
    bind_span(enc, desc->b_b, 9);
    bind_span(enc, desc->w_gb, 10);
    bind_span(enc, desc->b_gb, 11);
    bind_span(enc, desc->out_a, 12);
    bind_span(enc, desc->out_b, 13);
    bind_span(enc, desc->out_xnorm, 14);
    [enc setBytes:&params length:sizeof(params) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(desc->M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return AFM_METAL_OK;
  }

  // OUT_GATE
  const uint64_t mcm_bytes = uint64_t(desc->M) * desc->Cm * eb;
  const uint64_t cm_f32 = uint64_t(desc->Cm) * 4u;
  if (preproj) {
    if (!valid_span(desc->z, mcm_bytes, eb, "c_in") ||
        !valid_span(desc->ln_gamma, cm_f32, 4u, "ln_gamma") ||
        !valid_span(desc->ln_beta, cm_f32, 4u, "ln_beta") ||
        !valid_span(desc->g_out, mcm_bytes, eb, "g_out") ||
        !valid_opt_span(desc->residual, has_res, mcm_bytes, eb, "residual") ||
        !valid_span(desc->out_a, mcm_bytes, eb, "out")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    id<MTLComputePipelineState> pso = get_pipeline_locked(std::string("afm_trimul_out_pre_") + sfx);
    if (pso == nil) return AFM_METAL_ERR_COMPILE;
    [enc setComputePipelineState:pso];
    bind_span(enc, desc->z, 0);
    bind_span(enc, desc->ln_gamma, 1);
    bind_span(enc, desc->ln_beta, 2);
    bind_span(enc, desc->g_out, 3);
    bind_span(enc, desc->residual, 4);
    bind_span(enc, desc->out_a, 5);
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(desc->M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return AFM_METAL_OK;
  }

  if (desc->C == 0u || desc->Cm > 1024u) {
    set_error("Fused trimul OUT_GATE requires C >= 1 and Cm <= 1024");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const uint64_t mc_bytes = uint64_t(desc->M) * desc->C * eb;
  const uint64_t ccm_bytes = uint64_t(desc->C) * desc->Cm * eb;
  const uint64_t c_f32 = uint64_t(desc->C) * 4u;
  if (!valid_span(desc->z, mcm_bytes, eb, "c_in") ||
      !valid_span(desc->ln_gamma, cm_f32, 4u, "ln_gamma") ||
      !valid_span(desc->ln_beta, cm_f32, 4u, "ln_beta") ||
      !valid_span(desc->w_out, ccm_bytes, eb, "w_out") ||
      !valid_opt_span(desc->b_out, has_bias, c_f32, 4u, "b_out") ||
      !valid_span(desc->g_out, mc_bytes, eb, "g_out") ||
      !valid_opt_span(desc->residual, has_res, mc_bytes, eb, "residual") ||
      !valid_span(desc->out_a, mc_bytes, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  id<MTLComputePipelineState> pso = get_pipeline_locked(std::string("afm_trimul_out_fused_") + sfx);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;
  [enc setComputePipelineState:pso];
  bind_span(enc, desc->z, 0);
  bind_span(enc, desc->ln_gamma, 1);
  bind_span(enc, desc->ln_beta, 2);
  bind_span(enc, desc->w_out, 3);
  bind_span(enc, desc->b_out, 4);
  bind_span(enc, desc->g_out, 5);
  bind_span(enc, desc->residual, 6);
  bind_span(enc, desc->out_a, 7);
  [enc setBytes:&params length:sizeof(params) atIndex:8];
  [enc dispatchThreadgroups:MTLSizeMake(desc->M, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_esmc_attn_v1(
    void* encoder_obj,
    const AfmMetalEsmcAttnDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalEsmcAttnDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_ESMC_FLAG_VALID_MASK) != 0u ||
      desc->norm_kind > AFM_METAL_ESMC_NORM_HEAD_LN) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Invalid descriptor for afm_metal_esmc_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->B == 0u || desc->L == 0u || desc->H == 0u ||
      desc->D == 0u || desc->D > 128u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Unsupported dtype or shape in afm_metal_esmc_attn_v1 (require D <= 128)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool do_rope = (desc->flags & AFM_METAL_ESMC_FLAG_ROPE) != 0u;
  if (do_rope && (desc->D % 2u) != 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("RoPE requires even head dim D");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_kmask = (desc->flags & AFM_METAL_ESMC_FLAG_HAS_KEY_MASK_U8) != 0u;
  const bool has_seqid = (desc->flags & AFM_METAL_ESMC_FLAG_HAS_SEQ_ID_I32) != 0u;
  const bool write_lse = (desc->flags & AFM_METAL_ESMC_FLAG_WRITE_LSE) != 0u;
  const bool has_norm  = desc->norm_kind != AFM_METAL_ESMC_NORM_NONE;
  const bool full_ln   = desc->norm_kind == AFM_METAL_ESMC_NORM_FULL_DIM_LN;
  const uint64_t qkv_bytes = uint64_t(desc->B) * desc->L * desc->H * desc->D * eb;
  const uint64_t norm_elems = full_ln ? (uint64_t(desc->H) * desc->D) : uint64_t(desc->D);
  const uint64_t norm_bytes = norm_elems * 4u;
  const uint64_t stats_bytes = uint64_t(desc->B) * desc->L * 2u * 4u;
  const uint64_t mask_bytes = uint64_t(desc->B) * desc->L * (has_seqid ? 4u : 1u);
  const uint64_t mask_align = has_seqid ? 4u : 1u;
  const uint64_t lse_bytes = uint64_t(desc->B) * desc->L * desc->H * 4u;

  std::lock_guard<std::mutex> lk(g_mutex);
  if (!valid_span(desc->q, qkv_bytes, eb, "q") ||
      !valid_span(desc->k, qkv_bytes, eb, "k") ||
      !valid_span(desc->v, qkv_bytes, eb, "v") ||
      !valid_opt_span(desc->q_norm_gamma, has_norm, norm_bytes, 4u, "q_norm_gamma") ||
      !valid_opt_span(desc->k_norm_gamma, has_norm, norm_bytes, 4u, "k_norm_gamma") ||
      !valid_opt_span(desc->q_norm_beta, false, norm_bytes, 4u, "q_norm_beta") ||
      !valid_opt_span(desc->k_norm_beta, false, norm_bytes, 4u, "k_norm_beta") ||
      !valid_opt_span(desc->mask_or_seqid, has_kmask || has_seqid, mask_bytes, mask_align, "mask_or_seqid") ||
      !valid_opt_span(desc->q_stats, full_ln, stats_bytes, 4u, "q_stats") ||
      !valid_opt_span(desc->k_stats, full_ln, stats_bytes, 4u, "k_stats") ||
      !valid_span(desc->out, qkv_bytes, eb, "out") ||
      !valid_opt_span(desc->lse, write_lse, lse_bytes, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  EsmcAttnParamsGpu params{};
  params.B = desc->B;
  params.L = desc->L;
  params.H = desc->H;
  params.D = desc->D;
  params.norm_kind = desc->norm_kind;
  params.flags = desc->flags;
  params.scale = (desc->scale != 0.0f) ? desc->scale : (1.0f / std::sqrt(static_cast<float>(desc->D)));
  const float rope_base = (desc->rope_base > 0.0f) ? desc->rope_base : 10000.0f;
  params.inv_log_base = -std::log(rope_base) * 2.0f / static_cast<float>(desc->D);
  params.eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;

  if (full_ln) {
    id<MTLComputePipelineState> stats_pso =
        get_pipeline_locked(std::string("afm_esmc_ln_stats_") + sfx);
    if (stats_pso == nil) return AFM_METAL_ERR_COMPILE;
    [enc setComputePipelineState:stats_pso];
    bind_span(enc, desc->q, 0);
    bind_span(enc, desc->k, 1);
    bind_span(enc, desc->q_stats, 2);
    bind_span(enc, desc->k_stats, 3);
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(NSUInteger(desc->B) * NSUInteger(desc->L), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  const bool use_sg64 = (desc->D == 64u) &&
                        (desc->dtype == AFM_METAL_DTYPE_FP16 ||
                         desc->dtype == AFM_METAL_DTYPE_BF16);
  const std::string kname =
      std::string(use_sg64 ? "afm_esmc_attn_sg64_" : "afm_esmc_attn_fwd_") + sfx;
  id<MTLComputePipelineState> pso = get_pipeline_locked(kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;
  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q, 0);
  bind_span(enc, desc->k, 1);
  bind_span(enc, desc->v, 2);
  bind_span(enc, desc->q_norm_gamma, 3);
  bind_span(enc, desc->k_norm_gamma, 4);
  bind_span(enc, desc->q_norm_beta, 5);
  bind_span(enc, desc->k_norm_beta, 6);
  bind_span(enc, has_kmask ? desc->mask_or_seqid : AfmMetalSpanV1{}, 7);
  bind_span(enc, has_seqid ? desc->mask_or_seqid : AfmMetalSpanV1{}, 8);
  bind_span(enc, desc->q_stats, 9);
  bind_span(enc, desc->k_stats, 10);
  bind_span(enc, desc->out, 11);
  bind_span(enc, desc->lse, 12);
  [enc setBytes:&params length:sizeof(params) atIndex:13];

  const NSUInteger bh = NSUInteger(desc->B) * NSUInteger(desc->H);
  if (use_sg64) {
    const NSUInteger q_tiles = (desc->L + 31u) / 32u;
    [enc dispatchThreadgroups:MTLSizeMake(q_tiles, bh, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {
    const NSUInteger q_tiles = (desc->L + 7u) / 8u;
    [enc dispatchThreadgroups:MTLSizeMake(q_tiles, bh, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_mpnn_step_v1(
    void* encoder_obj,
    const AfmMetalMpnnStepDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalMpnnStepDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_MPNN_FLAG_VALID_MASK) != 0u ||
      desc->act_kind > AFM_METAL_MPNN_ACT_GELU_EXACT) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Invalid descriptor for afm_metal_mpnn_step_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->B == 0u || desc->L == 0u || desc->K == 0u ||
      desc->K > 64u || desc->C == 0u || desc->C > 128u ||
      desc->FF == 0u || desc->FF > 512u ||
      desc->vocab == 0u || desc->vocab > 32u ||
      desc->sample_vocab == 0u || desc->sample_vocab > desc->vocab ||
      desc->step_start >= desc->L || desc->num_steps == 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Unsupported shape/params in afm_metal_mpnn_step_v1 (require K<=64, C<=128, FF<=512, vocab<=32)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_embed  = (desc->flags & AFM_METAL_MPNN_FLAG_HAS_EMBED) != 0u;
  const bool has_bias   = (desc->flags & AFM_METAL_MPNN_FLAG_HAS_BIAS) != 0u;
  const bool has_gumbel = (desc->flags & AFM_METAL_MPNN_FLAG_HAS_GUMBEL) != 0u;
  const bool has_omit   = (desc->flags & AFM_METAL_MPNN_FLAG_HAS_OMIT) != 0u;
  const bool write_log  = (desc->flags & AFM_METAL_MPNN_FLAG_WRITE_LOGITS) != 0u;

  const uint64_t bl = uint64_t(desc->B) * desc->L;
  const uint64_t blc_f32 = bl * desc->C * 4u;
  const uint64_t blkc = bl * desc->K * desc->C * eb;
  const uint64_t blk_i32 = bl * desc->K * 4u;
  const uint64_t bl_u8 = bl;
  const uint64_t bl_i32 = bl * 4u;
  const uint64_t c4c = uint64_t(desc->C) * desc->C * 4u * eb;
  const uint64_t cc = uint64_t(desc->C) * desc->C * eb;
  const uint64_t ffc = uint64_t(desc->FF) * desc->C * eb;
  const uint64_t vc = uint64_t(desc->vocab) * desc->C * eb;
  const uint64_t c_f32 = uint64_t(desc->C) * 4u;
  const uint64_t ff_f32 = uint64_t(desc->FF) * 4u;
  const uint64_t v_f32 = uint64_t(desc->vocab) * 4u;
  const uint64_t blv_f32 = bl * desc->vocab * 4u;

  std::lock_guard<std::mutex> lk(g_mutex);
  if (!valid_span(desc->h_V, blc_f32, 4u, "h_V") ||
      !valid_span(desc->h_E, blkc, eb, "h_E") ||
      !valid_span(desc->E_idx, blk_i32, 4u, "E_idx") ||
      !valid_span(desc->h_S, blc_f32, 4u, "h_S") ||
      !valid_span(desc->decided, bl_u8, 1u, "decided") ||
      !valid_span(desc->order, bl_i32, 4u, "order") ||
      !valid_span(desc->w1, c4c, eb, "w1") ||
      !valid_span(desc->b1, c_f32, 4u, "b1") ||
      !valid_span(desc->w2, cc, eb, "w2") ||
      !valid_span(desc->b2, c_f32, 4u, "b2") ||
      !valid_span(desc->w3, cc, eb, "w3") ||
      !valid_span(desc->b3, c_f32, 4u, "b3") ||
      !valid_span(desc->ln1_g, c_f32, 4u, "ln1_g") ||
      !valid_span(desc->ln1_b, c_f32, 4u, "ln1_b") ||
      !valid_span(desc->w_ff1, ffc, eb, "w_ff1") ||
      !valid_span(desc->b_ff1, ff_f32, 4u, "b_ff1") ||
      !valid_span(desc->w_ff2, ffc, eb, "w_ff2") ||
      !valid_span(desc->b_ff2, c_f32, 4u, "b_ff2") ||
      !valid_span(desc->ln2_g, c_f32, 4u, "ln2_g") ||
      !valid_span(desc->ln2_b, c_f32, 4u, "ln2_b") ||
      !valid_span(desc->w_out, vc, eb, "w_out") ||
      !valid_span(desc->b_out, v_f32, 4u, "b_out") ||
      !valid_opt_span(desc->w_s, has_embed, vc, eb, "w_s") ||
      !valid_opt_span(desc->bias, has_bias, blv_f32, 4u, "bias") ||
      !valid_opt_span(desc->gumbel, has_gumbel, blv_f32, 4u, "gumbel") ||
      !valid_opt_span(desc->omit_mask, has_omit, desc->vocab, 1u, "omit_mask") ||
      !valid_opt_span(desc->logits_out, write_log, blv_f32, 4u, "logits_out") ||
      !valid_span(desc->tokens_out, bl_i32, 4u, "tokens_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputePipelineState> pso = get_pipeline_locked(std::string("afm_mpnn_decode_") + sfx);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  MpnnStepParamsGpu params{};
  params.B = desc->B;
  params.L = desc->L;
  params.K = desc->K;
  params.C = desc->C;
  params.FF = desc->FF;
  params.vocab = desc->vocab;
  params.sample_vocab = desc->sample_vocab;
  params.step_start = desc->step_start;
  params.num_steps = desc->num_steps;
  params.act_kind = desc->act_kind;
  params.flags = desc->flags;
  params.msg_scale = (desc->msg_scale != 0.0f) ? desc->msg_scale : (1.0f / 30.0f);
  params.temp = (desc->temp > 0.0f) ? desc->temp : 1.0f;
  params.eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  params.inv_C = 1.0f / static_cast<float>(desc->C);

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  [enc setComputePipelineState:pso];
  bind_span(enc, desc->h_V, 0);
  bind_span(enc, desc->h_E, 1);
  bind_span(enc, desc->E_idx, 2);
  bind_span(enc, desc->h_S, 3);
  bind_span(enc, desc->decided, 4);
  bind_span(enc, desc->order, 5);
  bind_span(enc, desc->w1, 6);
  bind_span(enc, desc->b1, 7);
  bind_span(enc, desc->w2, 8);
  bind_span(enc, desc->b2, 9);
  bind_span(enc, desc->w3, 10);
  bind_span(enc, desc->b3, 11);
  bind_span(enc, desc->ln1_g, 12);
  bind_span(enc, desc->ln1_b, 13);
  bind_span(enc, desc->w_ff1, 14);
  bind_span(enc, desc->b_ff1, 15);
  bind_span(enc, desc->w_ff2, 16);
  bind_span(enc, desc->b_ff2, 17);
  bind_span(enc, desc->ln2_g, 18);
  bind_span(enc, desc->ln2_b, 19);
  bind_span(enc, desc->w_out, 20);
  bind_span(enc, desc->b_out, 21);
  bind_span(enc, desc->w_s, 22);
  bind_span(enc, desc->bias, 23);
  bind_span(enc, desc->gumbel, 24);
  bind_span(enc, desc->omit_mask, 25);
  bind_span(enc, desc->logits_out, 26);
  bind_span(enc, desc->tokens_out, 27);
  [enc setBytes:&params length:sizeof(params) atIndex:28];

  [enc dispatchThreadgroups:MTLSizeMake(desc->B, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_flash_ipa_fwd_v1(
    void* encoder_obj,
    const AfmMetalFlashIpaDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalFlashIpaDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_IPA_FLAG_VALID_MASK) != 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Invalid descriptor for afm_metal_flash_ipa_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc->dtype != AFM_METAL_DTYPE_FP32) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("afm_metal_flash_ipa_fwd_v1 requires strict IEEE-FP32 dtype");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  if (desc->B == 0u || desc->N == 0u || desc->H == 0u || desc->H > 32u ||
      desc->C_h == 0u || desc->C_h > 64u || desc->N_qp > 16u ||
      desc->N_vp == 0u || desc->N_vp > 16u || desc->C_z > 256u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("Unsupported shape in afm_metal_flash_ipa_fwd_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_bias    = (desc->flags & AFM_METAL_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z       = (desc->flags & AFM_METAL_IPA_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask    = (desc->flags & AFM_METAL_IPA_FLAG_HAS_MASK) != 0u;
  const bool write_pnorm = (desc->flags & AFM_METAL_IPA_FLAG_WRITE_PTS_NORM) != 0u;
  const bool write_lse   = (desc->flags & AFM_METAL_IPA_FLAG_WRITE_LSE) != 0u;
  if (has_z && desc->C_z == 0u) {
    std::lock_guard<std::mutex> lk(g_mutex);
    set_error("HAS_PAIR_VAL requires C_z > 0");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const uint64_t bnh = uint64_t(desc->B) * desc->N * desc->H;
  const uint64_t bn = uint64_t(desc->B) * desc->N;
  const uint64_t s_bytes = bnh * desc->C_h * 4u;
  const uint64_t qp_bytes = bnh * desc->N_qp * 3u * 4u;
  const uint64_t vp_bytes = bnh * desc->N_vp * 3u * 4u;
  const uint64_t rot_bytes = bn * 9u * 4u;
  const uint64_t tr_bytes = bn * 3u * 4u;
  const uint64_t hw_bytes = uint64_t(desc->H) * 4u;
  const uint64_t pb_bytes = uint64_t(desc->B) * desc->N * desc->N * desc->H * 4u;
  const uint64_t z_bytes = uint64_t(desc->B) * desc->N * desc->N * desc->C_z * 4u;
  const uint64_t oz_bytes = bnh * desc->C_z * 4u;
  const uint64_t pn_bytes = bnh * desc->N_vp * 4u;

  std::lock_guard<std::mutex> lk(g_mutex);
  if (!valid_span(desc->q_scalar, s_bytes, 4u, "q_scalar") ||
      !valid_span(desc->k_scalar, s_bytes, 4u, "k_scalar") ||
      !valid_span(desc->v_scalar, s_bytes, 4u, "v_scalar") ||
      !valid_opt_span(desc->q_pts, desc->N_qp > 0u, qp_bytes, 4u, "q_pts") ||
      !valid_opt_span(desc->k_pts, desc->N_qp > 0u, qp_bytes, 4u, "k_pts") ||
      !valid_span(desc->v_pts, vp_bytes, 4u, "v_pts") ||
      !valid_span(desc->rot, rot_bytes, 4u, "rot") ||
      !valid_span(desc->trans, tr_bytes, 4u, "trans") ||
      !valid_span(desc->head_weights, hw_bytes, 4u, "head_weights") ||
      !valid_opt_span(desc->pair_bias, has_bias, pb_bytes, 4u, "pair_bias") ||
      !valid_opt_span(desc->z, has_z, z_bytes, 4u, "z") ||
      !valid_opt_span(desc->mask, has_mask, bn * 4u, 4u, "mask") ||
      !valid_span(desc->out_scalar, s_bytes, 4u, "out_scalar") ||
      !valid_span(desc->out_pts_local, vp_bytes, 4u, "out_pts_local") ||
      !valid_opt_span(desc->out_pts_norm, write_pnorm, pn_bytes, 4u, "out_pts_norm") ||
      !valid_opt_span(desc->out_pair, has_z, oz_bytes, 4u, "out_pair") ||
      !valid_opt_span(desc->lse, write_lse, bnh * 4u, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputePipelineState> pso = get_pipeline_locked("afm_flash_ipa_fwd_f32");
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  float s_sc = desc->logit_scale_scalar;
  float s_pt = desc->logit_scale_point;
  float s_pr = desc->logit_scale_pair;
  if (s_sc == 0.0f && s_pt == 0.0f && s_pr == 0.0f) {
    const bool no_pair_scale = (desc->flags & AFM_METAL_IPA_FLAG_NO_PAIR_TERM_SCALE) != 0u;
    const double w_l = no_pair_scale ? 1.0 : (has_bias ? std::sqrt(1.0 / 3.0) : std::sqrt(1.0 / 2.0));
    s_sc = static_cast<float>(w_l / std::sqrt(static_cast<double>(desc->C_h)));
    s_pt = (desc->N_qp > 0u)
        ? static_cast<float>(w_l * std::sqrt(2.0 / (9.0 * static_cast<double>(desc->N_qp))))
        : 0.0f;
    s_pr = has_bias ? static_cast<float>(w_l) : 0.0f;
  }

  FlashIpaParamsGpu params{};
  params.B = desc->B;
  params.N = desc->N;
  params.H = desc->H;
  params.C_h = desc->C_h;
  params.N_qp = desc->N_qp;
  params.N_vp = desc->N_vp;
  params.C_z = desc->C_z;
  params.flags = desc->flags;
  params.s_sc = s_sc;
  params.s_pt = s_pt;
  params.s_pr = s_pr;
  params.norm_eps = desc->norm_eps > 0.0f ? desc->norm_eps : 1e-8f;

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q_scalar, 0);
  bind_span(enc, desc->k_scalar, 1);
  bind_span(enc, desc->v_scalar, 2);
  bind_span(enc, desc->q_pts, 3);
  bind_span(enc, desc->k_pts, 4);
  bind_span(enc, desc->v_pts, 5);
  bind_span(enc, desc->rot, 6);
  bind_span(enc, desc->trans, 7);
  bind_span(enc, desc->head_weights, 8);
  bind_span(enc, desc->pair_bias, 9);
  bind_span(enc, desc->z, 10);
  bind_span(enc, desc->mask, 11);
  bind_span(enc, desc->out_scalar, 12);
  bind_span(enc, desc->out_pts_local, 13);
  bind_span(enc, desc->out_pts_norm, 14);
  bind_span(enc, desc->out_pair, 15);
  bind_span(enc, desc->lse, 16);
  [enc setBytes:&params length:sizeof(params) atIndex:17];

  [enc dispatchThreadgroups:MTLSizeMake(desc->N, NSUInteger(desc->B) * NSUInteger(desc->H), 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  return AFM_METAL_OK;
}

} /* extern "C" */
