/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Self-contained native Apple Silicon Metal Wave 4B engine:
 *   - afm_metal_ipa_sm_last_error_v1
 *   - afm_metal_ipa_sizes_v2 / afm_metal_ipa_fwd_v2 / afm_metal_ipa_bwd_v2
 *   - afm_metal_structure_module_scratch_bytes_v1
 *   - afm_metal_structure_module_fwd_v1
 *
 * Architectural invariants:
 *   - Own std::shared_mutex and per-device MTLLibrary / PSO cache via
 *     afm_metal_caps.h (zero private dependencies on afm_metal_core.mm).
 *   - Compiles afm_ipa_sm_sg.metal strictly as MSL 3.1 with safe_math=true
 *     (MTLMathModeSafe / strict IEEE-FP32).
 *   - Zero floating-point atomics; backward is bitwise deterministic.
 *   - Reuses exported C-ABI ops from afm_metal_v1.h (afm_metal_gemm_v1 in FP32
 *     SG simdgroup_float8x8 mode, afm_metal_layernorm_v1 in FP32 2-pass mode).
 *   - Encodes directly onto caller-borrowed id<MTLComputeCommandEncoder> and
 *     NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_caps.h"
#include "../afm_metal_ipa_sm_v1.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

namespace {

constexpr uint64_t kWsAlign = AFM_METAL_IPA_V2_ALIGN;

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

static inline void maybe_concurrent_barrier_void(void* enc) {
  maybe_concurrent_barrier((__bridge id<MTLComputeCommandEncoder>)enc);
}

/* ------------------------------------------------------------------------- */
/* GPU parameter structs (byte-exact with afm_ipa_sm_sg.metal)               */
/* ------------------------------------------------------------------------- */
struct alignas(16) AfmIpaV2ParamsGpu {
  uint32_t B;
  uint32_t N;
  uint32_t H;
  uint32_t C_h;
  uint32_t N_qp;
  uint32_t N_vp;
  uint32_t C_z;
  uint32_t flags;
  uint32_t out_flags;
  uint32_t in_flags;
  uint32_t pad0;
  uint32_t pad1;
  float    s_sc;
  float    s_pt;
  float    s_pr;
  float    eps;
};
static_assert(sizeof(AfmIpaV2ParamsGpu) == 64u, "AfmIpaV2ParamsGpu must be 64 bytes");

struct alignas(16) AfmSmHelperParamsGpu {
  uint32_t B;
  uint32_t N;
  uint32_t H;
  uint32_t C_h;
  uint32_t N_vp;
  uint32_t C_z;
  uint32_t flags;
  uint32_t pad0;
};
static_assert(sizeof(AfmSmHelperParamsGpu) == 32u, "AfmSmHelperParamsGpu must be 32 bytes");

struct alignas(16) AfmZeroParamsGpu {
  uint64_t count;
  uint64_t pad0;
};
static_assert(sizeof(AfmZeroParamsGpu) == 16u, "AfmZeroParamsGpu must be 16 bytes");

/* Kernel bitmasks matching afm_ipa_sm_sg.metal */
constexpr uint32_t kFwdWriteOutS   = (1u << 0);
constexpr uint32_t kFwdWriteOutPL  = (1u << 1);
constexpr uint32_t kFwdWriteOutPN  = (1u << 2);
constexpr uint32_t kFwdWriteOutP   = (1u << 3);
constexpr uint32_t kFwdWriteLse    = (1u << 4);

constexpr uint32_t kBwdHasDOS      = (1u << 0);
constexpr uint32_t kBwdHasDOPL     = (1u << 1);
constexpr uint32_t kBwdHasDOPN     = (1u << 2);
constexpr uint32_t kBwdHasDOP      = (1u << 3);
constexpr uint32_t kBwdHasOPN      = (1u << 4);

constexpr uint32_t kBwdWriteDQS    = (1u << 0);
constexpr uint32_t kBwdWriteDQG    = (1u << 1);
constexpr uint32_t kBwdWriteDPB    = (1u << 2);
constexpr uint32_t kBwdWriteDHW    = (1u << 3);
constexpr uint32_t kBwdWriteDRotO  = (1u << 4);
constexpr uint32_t kBwdWriteDKS    = (1u << 5);
constexpr uint32_t kBwdWriteDVS    = (1u << 6);
constexpr uint32_t kBwdWriteDKG    = (1u << 7);
constexpr uint32_t kBwdWriteDVG    = (1u << 8);
constexpr uint32_t kBwdWriteDQPts  = (1u << 9);
constexpr uint32_t kBwdWriteDKPts  = (1u << 10);
constexpr uint32_t kBwdWriteDVPts  = (1u << 11);
constexpr uint32_t kBwdWriteDRot   = (1u << 12);
constexpr uint32_t kBwdWriteDTrans = (1u << 13);

/* ------------------------------------------------------------------------- */
/* Self-contained per-device shader/PSO cache                                */
/* ------------------------------------------------------------------------- */
struct IpaSmDeviceCache {
  id<MTLDevice> dev = nil;
  id<MTLBuffer> dummy_zero = nil;
  id<MTLLibrary> sg_lib = nil;
  NSString* sg_key = nil;
  std::string sg_kdir;
  bool sg_attempted = false;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
};

struct IpaSmRuntimeState {
  std::shared_mutex mu;
  std::unordered_map<uint64_t, IpaSmDeviceCache> devices;
};

IpaSmRuntimeState& ipa_sm_state() {
  static IpaSmRuntimeState* s = new IpaSmRuntimeState();
  return *s;
}

thread_local std::string g_last_ipa_sm_error;

void clear_error() {
  g_last_ipa_sm_error.clear();
}

void set_error(const std::string& msg) {
  g_last_ipa_sm_error = msg;
}

void set_error_ns(const char* prefix, NSString* msg) {
  if (msg != nil && msg.UTF8String != nullptr) {
    set_error(std::string(prefix) + ": " + msg.UTF8String);
  } else {
    set_error(prefix);
  }
}

uint64_t device_key(id<MTLDevice> dev) {
  if ([dev respondsToSelector:@selector(registryID)]) {
    return static_cast<uint64_t>(dev.registryID);
  }
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge const void*)dev));
}

NSString* sha256_nsstring_hex(NSString* s) {
  NSData* data = (s != nil) ? [s dataUsingEncoding:NSUTF8StringEncoding] : nil;
  if (data == nil) return @"0000000000000000";
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.bytes, static_cast<CC_LONG>(data.length), digest);
  NSMutableString* hex = [NSMutableString stringWithCapacity:CC_SHA256_DIGEST_LENGTH * 2];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    [hex appendFormat:@"%02x", digest[i]];
  }
  return hex;
}

std::string resolve_kernels_dir() {
  const char* env_dir = std::getenv("AFM_METAL_KERNELS_DIR");
  if (env_dir != nullptr && env_dir[0] != '\0') {
    return std::string(env_dir);
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_ipa_fwd_v2), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    const size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) {
      return p.substr(0, slash) + "/kernels";
    }
  }
  return std::string();
}

IpaSmDeviceCache& get_device_cache_locked(id<MTLDevice> dev) {
  const uint64_t key = device_key(dev);
  IpaSmDeviceCache& c = ipa_sm_state().devices[key];
  if (c.dev != dev) {
    c = IpaSmDeviceCache{};
    c.dev = dev;
  }
  return c;
}

id<MTLBuffer> get_dummy_zero_buf(id<MTLDevice> dev) {
  const uint64_t key = device_key(dev);
  {
    std::shared_lock<std::shared_mutex> rl(ipa_sm_state().mu);
    auto it = ipa_sm_state().devices.find(key);
    if (it != ipa_sm_state().devices.end() && it->second.dev == dev &&
        it->second.dummy_zero != nil) {
      return it->second.dummy_zero;
    }
  }
  std::unique_lock<std::shared_mutex> wl(ipa_sm_state().mu);
  IpaSmDeviceCache& c = get_device_cache_locked(dev);
  if (c.dummy_zero == nil) {
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (buf != nil) {
      std::memset(buf.contents, 0, 256);
      c.dummy_zero = buf;
    }
  }
  return c.dummy_zero;
}

id<MTLLibrary> load_ipa_sm_sg_lib(
    id<MTLDevice> dev,
    const std::string& kdir,
    NSString* __strong *out_key,
    NSString* __strong *out_err) {
  if (kdir.empty()) {
    if (out_err != nullptr) *out_err = @"kernels directory not resolved";
    return nil;
  }
  @autoreleasepool {
    const std::string path = kdir + "/afm_ipa_sm_sg.metal";
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if (![[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
      if (out_err != nullptr) {
        *out_err = [NSString stringWithFormat:@"missing shader file: %s", path.c_str()];
      }
      return nil;
    }
    NSError* read_err = nil;
    NSString* src = [NSString stringWithContentsOfFile:ns_path
                                              encoding:NSUTF8StringEncoding
                                                 error:&read_err];
    if (src == nil || src.length == 0) {
      if (out_err != nullptr) {
        *out_err = (read_err != nil) ? read_err.localizedDescription : @"empty shader file";
      }
      return nil;
    }
    /* Strict IEEE-FP32 MSL 3.1 with safe_math=true (MTLMathModeSafe). */
    id<MTLLibrary> lib = afm_metal_compile_library_v1(
        dev, src, /*major=*/3u, /*minor=*/1u, /*safe_math=*/true, nil, out_err);
    if (lib != nil && out_key != nullptr) {
      *out_key = sha256_nsstring_hex(src);
    }
    return lib;
  }
}

id<MTLComputePipelineState> get_sg_pso(id<MTLDevice> dev, const std::string& fn_name) {
  const std::string kdir = resolve_kernels_dir();
  const std::string map_key = "sg:" + kdir + ":" + fn_name;
  const uint64_t dkey = device_key(dev);

  {
    std::shared_lock<std::shared_mutex> rl(ipa_sm_state().mu);
    auto dit = ipa_sm_state().devices.find(dkey);
    if (dit != ipa_sm_state().devices.end() && dit->second.dev == dev) {
      auto pit = dit->second.psos.find(map_key);
      if (pit != dit->second.psos.end()) return pit->second;
    }
  }

  id<MTLLibrary> lib = nil;
  NSString* key = nil;
  NSString* load_err = nil;
  {
    std::unique_lock<std::shared_mutex> wl(ipa_sm_state().mu);
    IpaSmDeviceCache& c = get_device_cache_locked(dev);
    auto pit = c.psos.find(map_key);
    if (pit != c.psos.end()) return pit->second;
    if (!c.sg_attempted || c.sg_kdir != kdir) {
      c.sg_attempted = true;
      c.sg_kdir = kdir;
      c.sg_lib = load_ipa_sm_sg_lib(dev, kdir, &c.sg_key, &load_err);
    }
    lib = c.sg_lib;
    key = c.sg_key;
  }
  if (lib == nil) {
    set_error_ns("Failed to compile afm_ipa_sm_sg.metal", load_err);
    return nil;
  }

  NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSString* pso_err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lib, ns_name, (key != nil) ? key : @"", &pso_err);
  if (pso == nil) {
    set_error_ns(("Failed to create PSO " + fn_name).c_str(), pso_err);
    return nil;
  }

  std::unique_lock<std::shared_mutex> wl(ipa_sm_state().mu);
  IpaSmDeviceCache& c = get_device_cache_locked(dev);
  auto [it, inserted] = c.psos.emplace(map_key, pso);
  return inserted ? pso : it->second;
}

/* ------------------------------------------------------------------------- */
/* Overflow-safe arithmetic and span validation helpers                      */
/* ------------------------------------------------------------------------- */
bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a == 0u || b == 0u) {
    out = 0u;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}

bool checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) {
  uint64_t ab = 0u;
  return checked_mul_u64(a, b, ab) && checked_mul_u64(ab, c, out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool checked_align_up_256(uint64_t n, uint64_t& out) {
  const uint64_t rem = n & (kWsAlign - 1u);
  if (rem == 0u) {
    out = n;
    return true;
  }
  return checked_add_u64(n, kWsAlign - rem, out);
}

struct WsBump {
  uint64_t cur = 0u;
  bool ok = true;

  uint64_t alloc(uint64_t bytes) {
    if (!ok || bytes == 0u) return cur;
    uint64_t start = 0u;
    uint64_t next = 0u;
    if (!checked_align_up_256(cur, start) ||
        !checked_add_u64(start, bytes, next) ||
        !checked_align_up_256(next, cur)) {
      ok = false;
      return 0u;
    }
    return start;
  }
};

AfmMetalSpanV1 span_empty() {
  return AfmMetalSpanV1{nullptr, 0u, 0u};
}

AfmMetalSpanV1 span_slice(const AfmMetalSpanV1& arena, uint64_t rel_off, uint64_t bytes) {
  if (bytes == 0u) return span_empty();
  return AfmMetalSpanV1{arena.buffer, arena.offset + rel_off, bytes};
}

bool spans_overlap(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
  if (a.buffer == nullptr || b.buffer == nullptr || a.buffer != b.buffer ||
      a.bytes == 0u || b.bytes == 0u) {
    return false;
  }
  if (a.offset < b.offset) return a.bytes > (b.offset - a.offset);
  if (b.offset < a.offset) return b.bytes > (a.offset - b.offset);
  return true;
}

bool valid_span(
    const AfmMetalSpanV1& s,
    uint64_t need_bytes,
    uint64_t align_bytes,
    const char* name) {
  if (s.buffer == nullptr) {
    set_error(std::string("NULL Metal buffer for ") + name);
    return false;
  }
  if (align_bytes > 1u && (s.offset % align_bytes) != 0u) {
    set_error(std::string("Unaligned offset for ") + name);
    return false;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (s.offset > buf_len || s.bytes > buf_len - s.offset) {
    set_error(std::string("Span exceeds MTLBuffer length for ") + name);
    return false;
  }
  if (s.bytes < need_bytes) {
    set_error(std::string("Span too small for ") + name);
    return false;
  }
  return true;
}

bool valid_opt_span(
    const AfmMetalSpanV1& s,
    bool required,
    uint64_t need_bytes,
    uint64_t align_bytes,
    const char* name) {
  if (!required && s.buffer == nullptr) return true;
  return valid_span(s, need_bytes, align_bytes, name);
}

AfmMetalStatusV1 acquire_aligned_arena(
    const AfmMetalSpanV1& ws,
    uint64_t need_bytes,
    AfmMetalSpanV1& out_arena) {
  if (need_bytes == 0u) {
    out_arena = span_empty();
    return AFM_METAL_OK;
  }
  if (ws.buffer == nullptr) {
    set_error("NULL workspace buffer");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t aligned_off = 0u;
  if (!checked_align_up_256(ws.offset, aligned_off)) {
    set_error("Workspace offset overflow aligning to 256 bytes");
    return AFM_METAL_ERR_ALIGNMENT;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)ws.buffer;
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (ws.offset > buf_len || ws.bytes > buf_len - ws.offset) {
    set_error("Workspace span exceeds MTLBuffer length");
    return AFM_METAL_ERR_ALIGNMENT;
  }
  const uint64_t pad = aligned_off - ws.offset;
  if (pad > ws.bytes || (ws.bytes - pad) < need_bytes) {
    set_error("Workspace span smaller than required bytes");
    return AFM_METAL_ERR_OOM_PREFLIGHT;
  }
  out_arena = AfmMetalSpanV1{ws.buffer, aligned_off, need_bytes};
  return AFM_METAL_OK;
}

void bind_span(id<MTLComputeCommandEncoder> enc, const AfmMetalSpanV1& s, NSUInteger idx) {
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  [enc setBuffer:buf offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
}

void bind_span_or_dummy(
    id<MTLComputeCommandEncoder> enc,
    id<MTLDevice> dev,
    const AfmMetalSpanV1& s,
    NSUInteger idx) {
  if (s.buffer != nullptr) {
    bind_span(enc, s, idx);
  } else {
    id<MTLBuffer> dummy = get_dummy_zero_buf(dev);
    [enc setBuffer:dummy offset:0 atIndex:idx];
  }
}

void dispatch_1d_grid_stride(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    uint64_t total_items) {
  if (total_items == 0u) return;
  const uint64_t max_tpg = static_cast<uint64_t>(pso.maxTotalThreadsPerThreadgroup);
  const uint64_t tpg = std::min<uint64_t>(256u, max_tpg);
  const uint64_t need = (total_items + tpg - 1u) / tpg;
  const uint64_t groups = std::min<uint64_t>(need, 65535u);
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(groups), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tpg), 1, 1)];
  maybe_concurrent_barrier(enc);
}

void encode_zero_span(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> zero_pso,
    const AfmMetalSpanV1& dst,
    uint64_t count) {
  if (count == 0u || dst.buffer == nullptr) return;
  AfmZeroParamsGpu zp{count, 0u};
  [enc setComputePipelineState:zero_pso];
  bind_span(enc, dst, 0);
  [enc setBytes:&zp length:sizeof(zp) atIndex:1];
  dispatch_1d_grid_stride(enc, zero_pso, count);
}

/* ------------------------------------------------------------------------- */
/* Scale resolution & validation (exact match with afm_ipa_api.h:28-38)      */
/* ------------------------------------------------------------------------- */
void resolve_ipa_scales(
    uint32_t C_h,
    uint32_t N_qp,
    bool has_pair_bias,
    bool no_pair_term_scale,
    float in_sc,
    float in_pt,
    float in_pr,
    float& s_sc,
    float& s_pt,
    float& s_pr) {
  if (in_sc != 0.0f || in_pt != 0.0f || in_pr != 0.0f) {
    s_sc = in_sc;
    s_pt = in_pt;
    s_pr = in_pr;
    return;
  }
  const double w_l = no_pair_term_scale
      ? 1.0
      : (has_pair_bias ? std::sqrt(1.0 / 3.0) : std::sqrt(1.0 / 2.0));
  s_sc = static_cast<float>(w_l / std::sqrt(static_cast<double>(C_h)));
  s_pt = (N_qp > 0u)
      ? static_cast<float>(w_l * std::sqrt(2.0 / (9.0 * static_cast<double>(N_qp))))
      : 0.0f;
  s_pr = has_pair_bias ? static_cast<float>(w_l) : 0.0f;
}

bool validate_ipa_cfg(const AfmMetalIpaConfigV2* cfg) {
  if (cfg == nullptr ||
      cfg->struct_bytes != sizeof(AfmMetalIpaConfigV2) ||
      cfg->version != AFM_METAL_VERSION ||
      cfg->reserved[0] != 0u ||
      cfg->reserved[1] != 0u) {
    set_error("Invalid AfmMetalIpaConfigV2 header or non-zero reserved field");
    return false;
  }
  if ((cfg->flags & ~AFM_METAL_IPA_V2_FLAG_VALID_MASK) != 0u) {
    set_error("Unknown flag bit in AfmMetalIpaConfigV2.flags");
    return false;
  }
  if (cfg->B == 0u || cfg->B > 65535u ||
      cfg->N == 0u || cfg->N > AFM_METAL_IPA_V2_MAX_N ||
      cfg->H == 0u || cfg->H > AFM_METAL_IPA_V2_MAX_H ||
      cfg->C_h == 0u || cfg->C_h > AFM_METAL_IPA_V2_MAX_CH ||
      cfg->N_qp > AFM_METAL_IPA_V2_MAX_NQP ||
      cfg->N_vp > AFM_METAL_IPA_V2_MAX_NVP ||
      cfg->C_z > AFM_METAL_IPA_V2_MAX_CZ) {
    set_error("Shape out of supported Flash-IPA v2 bounds");
    return false;
  }
  const bool has_z = (cfg->flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL) != 0u;
  if (has_z && cfg->C_z == 0u) {
    set_error("HAS_PAIR_VAL requires C_z > 0");
    return false;
  }
  if (!has_z && cfg->C_z != 0u) {
    set_error("C_z must be 0 when HAS_PAIR_VAL is not set");
    return false;
  }
  if (!std::isfinite(cfg->logit_scale_scalar) || cfg->logit_scale_scalar < 0.0f ||
      !std::isfinite(cfg->logit_scale_point) || cfg->logit_scale_point < 0.0f ||
      !std::isfinite(cfg->logit_scale_pair) || cfg->logit_scale_pair < 0.0f ||
      !std::isfinite(cfg->eps) || cfg->eps < 0.0f) {
    set_error("IPA scale/eps parameters must be finite and >= 0");
    return false;
  }
  return true;
}

struct IpaV2Layout {
  uint64_t sb = 4u;
  uint64_t bn = 0u;
  uint64_t bnh = 0u;
  uint64_t bnn = 0u;
  uint64_t s_elems = 0u;
  uint64_t qp_elems = 0u;
  uint64_t vp_elems = 0u;
  uint64_t pn_elems = 0u;
  uint64_t pb_elems = 0u;
  uint64_t z_elems = 0u;
  uint64_t oz_elems = 0u;
  uint64_t s_bytes = 0u;
  uint64_t qp_bytes = 0u;
  uint64_t vp_bytes = 0u;
  uint64_t pn_bytes = 0u;
  uint64_t rot_bytes = 0u;
  uint64_t tr_bytes = 0u;
  uint64_t hw_bytes = 0u;
  uint64_t pb_bytes = 0u;
  uint64_t z_bytes = 0u;
  uint64_t oz_bytes = 0u;
  uint64_t mask_bytes = 0u;
  uint64_t lse_bytes = 0u;

  /* Forward workspace offsets */
  uint64_t fwd_q_g_off = 0u;
  uint64_t fwd_k_g_off = 0u;
  uint64_t fwd_v_g_off = 0u;
  uint64_t fwd_ws_bytes = 0u;

  /* Backward workspace offsets */
  uint64_t bwd_q_g_off = 0u;
  uint64_t bwd_k_g_off = 0u;
  uint64_t bwd_v_g_off = 0u;
  uint64_t bwd_d_O_g_off = 0u;
  uint64_t bwd_d_q_g_off = 0u;
  uint64_t bwd_d_k_g_off = 0u;
  uint64_t bwd_d_v_g_off = 0u;
  uint64_t bwd_d_rot_out_off = 0u;
  uint64_t bwd_delta_off = 0u;
  uint64_t bwd_dhw_off = 0u;
  uint64_t bwd_rot_out_bytes = 0u;
  uint64_t bwd_ws_bytes = 0u;
};

bool build_ipa_v2_layout(const AfmMetalIpaConfigV2* cfg, IpaV2Layout& L) {
  L = IpaV2Layout{};
  if (!validate_ipa_cfg(cfg)) return false;

  const bool bf16_io = (cfg->flags & AFM_METAL_IPA_V2_FLAG_BF16_IO) != 0u;
  L.sb = bf16_io ? 2u : 4u;

  if (!checked_mul_u64(cfg->B, cfg->N, L.bn) ||
      !checked_mul_u64(L.bn, cfg->H, L.bnh) ||
      !checked_mul_u64(L.bn, cfg->N, L.bnn) ||
      !checked_mul_u64(L.bnh, cfg->C_h, L.s_elems) ||
      !checked_mul3_u64(L.bnh, cfg->N_qp, 3u, L.qp_elems) ||
      !checked_mul3_u64(L.bnh, cfg->N_vp, 3u, L.vp_elems) ||
      !checked_mul_u64(L.bnh, cfg->N_vp, L.pn_elems) ||
      !checked_mul_u64(L.bnn, cfg->H, L.pb_elems) ||
      !checked_mul_u64(L.bnn, cfg->C_z, L.z_elems) ||
      !checked_mul_u64(L.bnh, cfg->C_z, L.oz_elems) ||
      !checked_mul_u64(L.s_elems, L.sb, L.s_bytes) ||
      !checked_mul_u64(L.qp_elems, 4u, L.qp_bytes) ||
      !checked_mul_u64(L.vp_elems, 4u, L.vp_bytes) ||
      !checked_mul_u64(L.pn_elems, 4u, L.pn_bytes) ||
      !checked_mul3_u64(L.bn, 9u, 4u, L.rot_bytes) ||
      !checked_mul3_u64(L.bn, 3u, 4u, L.tr_bytes) ||
      !checked_mul_u64(cfg->H, 4u, L.hw_bytes) ||
      !checked_mul_u64(L.pb_elems, L.sb, L.pb_bytes) ||
      !checked_mul_u64(L.z_elems, L.sb, L.z_bytes) ||
      !checked_mul_u64(L.oz_elems, L.sb, L.oz_bytes) ||
      !checked_mul_u64(L.bn, 4u, L.mask_bytes) ||
      !checked_mul_u64(L.bnh, 4u, L.lse_bytes) ||
      !checked_mul3_u64(L.bnh, 9u, 4u, L.bwd_rot_out_bytes)) {
    set_error("Integer overflow computing Flash-IPA v2 buffer sizes");
    return false;
  }

  WsBump fb;
  if (cfg->N_qp > 0u) {
    L.fwd_q_g_off = fb.alloc(L.qp_bytes);
    L.fwd_k_g_off = fb.alloc(L.qp_bytes);
  }
  if (cfg->N_vp > 0u) {
    L.fwd_v_g_off = fb.alloc(L.vp_bytes);
  }
  L.fwd_ws_bytes = fb.cur;
  if (!fb.ok) {
    set_error("Integer overflow computing Flash-IPA v2 forward workspace");
    return false;
  }

  WsBump bb;
  if (cfg->N_qp > 0u) {
    L.bwd_q_g_off = bb.alloc(L.qp_bytes);
    L.bwd_k_g_off = bb.alloc(L.qp_bytes);
    L.bwd_d_q_g_off = bb.alloc(L.qp_bytes);
    L.bwd_d_k_g_off = bb.alloc(L.qp_bytes);
  }
  if (cfg->N_vp > 0u) {
    L.bwd_v_g_off = bb.alloc(L.vp_bytes);
    L.bwd_d_O_g_off = bb.alloc(L.vp_bytes);
    L.bwd_d_v_g_off = bb.alloc(L.vp_bytes);
    L.bwd_d_rot_out_off = bb.alloc(L.bwd_rot_out_bytes);
  }
  L.bwd_delta_off = bb.alloc(L.lse_bytes);
  if (cfg->N_qp > 0u) {
    L.bwd_dhw_off = bb.alloc(L.lse_bytes);
  }
  L.bwd_ws_bytes = bb.cur;
  if (!bb.ok) {
    set_error("Integer overflow computing Flash-IPA v2 backward workspace");
    return false;
  }
  return true;
}

bool check_non_overlapping_output(
    const AfmMetalSpanV1& out,
    const char* out_name,
    const AfmMetalSpanV1* inputs,
    size_t n_inputs) {
  if (out.buffer == nullptr) return true;
  for (size_t i = 0u; i < n_inputs; ++i) {
    if (spans_overlap(out, inputs[i])) {
      set_error(std::string("Unsafe buffer overlap involving output ") + out_name);
      return false;
    }
  }
  return true;
}

/* ------------------------------------------------------------------------- */
/* StructureModule layout & validation helpers                               */
/* ------------------------------------------------------------------------- */
struct SmPlan {
  uint64_t bn = 0u;
  uint64_t bnn = 0u;
  uint64_t hd = 0u;
  uint64_t qp3 = 0u;
  uint64_t vp3 = 0u;
  uint64_t h_nvp = 0u;
  uint64_t h_cz = 0u;
  uint64_t c_out_ipa = 0u;
  uint32_t c_t = 0u;

  uint64_t s_bytes = 0u;
  uint64_t z_bytes = 0u;
  uint64_t rot_bytes = 0u;
  uint64_t tr_bytes = 0u;
  uint64_t mask_bytes = 0u;
  uint64_t qkv_s_bytes = 0u;
  uint64_t qk_p_bytes = 0u;
  uint64_t v_p_bytes = 0u;
  uint64_t pb_bytes = 0u;
  uint64_t pn_bytes = 0u;
  uint64_t oz_bytes = 0u;
  uint64_t cat_bytes = 0u;
  uint64_t h_t_bytes = 0u;
  uint64_t bb_bytes = 0u;

  uint64_t s_a_off = 0u;
  uint64_t s_b_off = 0u;
  uint64_t r_a_off = 0u;
  uint64_t r_b_off = 0u;
  uint64_t t_a_off = 0u;
  uint64_t t_b_off = 0u;
  uint64_t q_s_off = 0u;
  uint64_t k_s_off = 0u;
  uint64_t v_s_off = 0u;
  uint64_t q_pts_off = 0u;
  uint64_t k_pts_off = 0u;
  uint64_t v_pts_off = 0u;
  uint64_t pb_off = 0u;
  uint64_t out_s_off = 0u;
  uint64_t out_pl_off = 0u;
  uint64_t out_pn_off = 0u;
  uint64_t out_p_off = 0u;
  uint64_t cat_off = 0u;
  uint64_t ipa_ws_off = 0u;
  uint64_t ipa_ws_bytes = 0u;
  uint64_t h1_off = 0u;
  uint64_t h2_off = 0u;
  uint64_t bb_off = 0u;
  uint64_t total_bytes = 0u;
};

bool build_sm_plan(const AfmMetalStructureModuleDescV1* desc, SmPlan& P) {
  P = SmPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalStructureModuleDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      desc->dtype != AFM_METAL_DTYPE_FP32 ||
      desc->reserved0 != 0u ||
      desc->reserved1 != 0u ||
      (desc->flags & ~AFM_METAL_SM_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid AfmMetalStructureModuleDescV1 header, dtype, or flags");
    return false;
  }
  const uint32_t c_t = (desc->C_t == 0u) ? desc->C_s : desc->C_t;
  if (desc->B == 0u || desc->B > 65535u ||
      desc->N == 0u || desc->N > AFM_METAL_IPA_V2_MAX_N ||
      desc->C_s == 0u || desc->C_s > 4096u ||
      desc->C_z == 0u || desc->C_z > AFM_METAL_IPA_V2_MAX_CZ ||
      c_t == 0u || c_t > 4096u ||
      desc->H == 0u || desc->H > AFM_METAL_IPA_V2_MAX_H ||
      desc->C_h == 0u || desc->C_h > AFM_METAL_IPA_V2_MAX_CH ||
      desc->N_qp > AFM_METAL_IPA_V2_MAX_NQP ||
      desc->N_vp > AFM_METAL_IPA_V2_MAX_NVP ||
      desc->n_iters == 0u || desc->n_iters > AFM_METAL_SM_MAX_ITERS) {
    set_error("Shape or iteration count out of bounds in StructureModule");
    return false;
  }
  const bool shared = (desc->flags & AFM_METAL_SM_FLAG_SHARED_WEIGHTS) != 0u;
  const uint32_t need_layers = shared ? 1u : desc->n_iters;
  if (desc->n_weight_layers != need_layers) {
    set_error("n_weight_layers must be 1 when SHARED_WEIGHTS else n_iters");
    return false;
  }
  if (!std::isfinite(desc->ln_eps) ||
      !std::isfinite(desc->ipa_eps) || desc->ipa_eps < 0.0f ||
      !std::isfinite(desc->logit_scale_scalar) || desc->logit_scale_scalar < 0.0f ||
      !std::isfinite(desc->logit_scale_point) || desc->logit_scale_point < 0.0f ||
      !std::isfinite(desc->logit_scale_pair) || desc->logit_scale_pair < 0.0f) {
    set_error("Invalid scalar parameter in StructureModule");
    return false;
  }

  P.c_t = c_t;
  uint64_t h_nvp_4 = 0u;
  uint64_t c_tmp = 0u;
  if (!checked_mul_u64(desc->B, desc->N, P.bn) ||
      !checked_mul_u64(P.bn, desc->N, P.bnn) ||
      !checked_mul_u64(desc->H, desc->C_h, P.hd) ||
      !checked_mul3_u64(desc->H, desc->N_qp, 3u, P.qp3) ||
      !checked_mul3_u64(desc->H, desc->N_vp, 3u, P.vp3) ||
      !checked_mul_u64(desc->H, desc->N_vp, P.h_nvp) ||
      !checked_mul_u64(desc->H, desc->C_z, P.h_cz) ||
      !checked_mul_u64(P.h_nvp, 4u, h_nvp_4) ||
      !checked_add_u64(P.hd, h_nvp_4, c_tmp) ||
      !checked_add_u64(c_tmp, P.h_cz, P.c_out_ipa)) {
    set_error("Overflow computing StructureModule dimensions");
    return false;
  }
  const uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
  if (P.bn > max_u32 || P.bnn > max_u32 || P.c_out_ipa > max_u32) {
    set_error("Flattened GEMM dimension exceeds uint32_t in StructureModule");
    return false;
  }

  if (!checked_mul3_u64(P.bn, desc->C_s, 4u, P.s_bytes) ||
      !checked_mul3_u64(P.bnn, desc->C_z, 4u, P.z_bytes) ||
      !checked_mul3_u64(P.bn, 9u, 4u, P.rot_bytes) ||
      !checked_mul3_u64(P.bn, 3u, 4u, P.tr_bytes) ||
      !checked_mul_u64(P.bn, 4u, P.mask_bytes) ||
      !checked_mul3_u64(P.bn, P.hd, 4u, P.qkv_s_bytes) ||
      !checked_mul3_u64(P.bn, P.qp3, 4u, P.qk_p_bytes) ||
      !checked_mul3_u64(P.bn, P.vp3, 4u, P.v_p_bytes) ||
      !checked_mul3_u64(P.bnn, desc->H, 4u, P.pb_bytes) ||
      !checked_mul3_u64(P.bn, P.h_nvp, 4u, P.pn_bytes) ||
      !checked_mul3_u64(P.bn, P.h_cz, 4u, P.oz_bytes) ||
      !checked_mul3_u64(P.bn, P.c_out_ipa, 4u, P.cat_bytes) ||
      !checked_mul3_u64(P.bn, c_t, 4u, P.h_t_bytes) ||
      !checked_mul3_u64(P.bn, 6u, 4u, P.bb_bytes)) {
    set_error("Overflow computing StructureModule byte sizes");
    return false;
  }

  AfmMetalIpaConfigV2 icfg{};
  icfg.struct_bytes = sizeof(icfg);
  icfg.version = AFM_METAL_VERSION;
  icfg.B = desc->B;
  icfg.N = desc->N;
  icfg.H = desc->H;
  icfg.C_h = desc->C_h;
  icfg.N_qp = desc->N_qp;
  icfg.N_vp = desc->N_vp;
  icfg.C_z = desc->C_z;
  icfg.flags = AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL;
  icfg.eps = desc->ipa_eps;
  IpaV2Layout il{};
  if (!build_ipa_v2_layout(&icfg, il)) return false;
  P.ipa_ws_bytes = il.fwd_ws_bytes;

  WsBump b;
  P.s_a_off = b.alloc(P.s_bytes);
  P.s_b_off = b.alloc(P.s_bytes);
  P.r_a_off = b.alloc(P.rot_bytes);
  P.r_b_off = b.alloc(P.rot_bytes);
  P.t_a_off = b.alloc(P.tr_bytes);
  P.t_b_off = b.alloc(P.tr_bytes);
  P.q_s_off = b.alloc(P.qkv_s_bytes);
  P.k_s_off = b.alloc(P.qkv_s_bytes);
  P.v_s_off = b.alloc(P.qkv_s_bytes);
  if (desc->N_qp > 0u) {
    P.q_pts_off = b.alloc(P.qk_p_bytes);
    P.k_pts_off = b.alloc(P.qk_p_bytes);
  }
  if (desc->N_vp > 0u) {
    P.v_pts_off = b.alloc(P.v_p_bytes);
    P.out_pl_off = b.alloc(P.v_p_bytes);
    P.out_pn_off = b.alloc(P.pn_bytes);
  }
  P.pb_off = b.alloc(P.pb_bytes);
  P.out_s_off = b.alloc(P.qkv_s_bytes);
  P.out_p_off = b.alloc(P.oz_bytes);
  P.cat_off = b.alloc(P.cat_bytes);
  if (P.ipa_ws_bytes > 0u) {
    P.ipa_ws_off = b.alloc(P.ipa_ws_bytes);
  }
  P.h1_off = b.alloc(P.h_t_bytes);
  P.h2_off = b.alloc(P.h_t_bytes);
  P.bb_off = b.alloc(P.bb_bytes);
  P.total_bytes = b.cur;
  if (!b.ok) {
    set_error("Overflow computing StructureModule scratch layout");
    return false;
  }
  return true;
}

AfmMetalStatusV1 encode_gemm_f32(
    void* enc,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool act_relu,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& w,
    const AfmMetalSpanV1& bias,
    const AfmMetalSpanV1& residual,
    const AfmMetalSpanV1& out) {
  AfmMetalGemmDescV1 g{};
  g.struct_bytes = sizeof(g);
  g.version = AFM_METAL_VERSION;
  g.dtype = AFM_METAL_DTYPE_FP32;
  g.flags = (bias.buffer != nullptr ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u) |
            (residual.buffer != nullptr ? AFM_METAL_GEMM_FLAG_HAS_RESIDUAL : 0u) |
            (act_relu ? AFM_METAL_GEMM_FLAG_ACT_RELU : 0u);
  g.M = M;
  g.N = N;
  g.K = K;
  g.eps = 1e-5f;
  g.alpha = 1.0f;
  g.x = x;
  g.w = w;
  g.bias = bias;
  g.residual = residual;
  g.out = out;
  const AfmMetalStatusV1 st = afm_metal_gemm_v1(enc, &g);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  else set_error(std::string("afm_metal_gemm_v1 failed: ") + afm_metal_last_error_v1());
  return st;
}

AfmMetalStatusV1 encode_ln_f32(
    void* enc,
    uint32_t M,
    uint32_t C,
    float eps,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& gamma,
    const AfmMetalSpanV1& beta,
    const AfmMetalSpanV1& out) {
  AfmMetalLayerNormDescV1 d{};
  d.abi_version = AFM_METAL_ABI_VERSION;
  d.struct_size = sizeof(d);
  d.M = M;
  d.C = C;
  d.dtype = AFM_METAL_DTYPE_FP32;
  d.flags = (beta.buffer != nullptr) ? AFM_METAL_LN_FLAG_HAS_BIAS : 0u;
  d.eps = (eps > 0.0f) ? eps : 1e-5f;
  d.x = x;
  d.gamma = gamma;
  d.beta = beta;
  d.out = out;
  const AfmMetalStatusV1 st = afm_metal_layernorm_v1(enc, &d);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  else set_error(std::string("afm_metal_layernorm_v1 failed: ") + afm_metal_last_error_v1());
  return st;
}

}  /* namespace */

extern "C" {

const char* afm_metal_ipa_sm_last_error_v1(void) {
  return g_last_ipa_sm_error.c_str();
}

AfmMetalStatusV1 afm_metal_ipa_sizes_v2(
    const AfmMetalIpaConfigV2* cfg,
    AfmMetalIpaSizesV2* out_sizes) {
  clear_error();
  if (cfg == nullptr || out_sizes == nullptr ||
      out_sizes->struct_bytes != sizeof(AfmMetalIpaSizesV2)) {
    set_error("Invalid args or out_sizes->struct_bytes in afm_metal_ipa_sizes_v2");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  IpaV2Layout L{};
  if (!build_ipa_v2_layout(cfg, L)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  out_sizes->reserved0 = 0u;
  out_sizes->fwd_ws_bytes = L.fwd_ws_bytes;
  out_sizes->bwd_ws_bytes = L.bwd_ws_bytes;
  out_sizes->reserved[0] = 0u;
  out_sizes->reserved[1] = 0u;
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_ipa_fwd_v2(
    void* encoder_obj,
    const AfmMetalIpaFwdDescV2* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalIpaFwdDescV2) ||
      desc->reserved0 != 0u) {
    set_error("Invalid encoder or descriptor in afm_metal_ipa_fwd_v2");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const AfmMetalIpaConfigV2& cfg = desc->cfg;
  IpaV2Layout L{};
  if (!build_ipa_v2_layout(&cfg, L)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool has_pb   = (cfg.flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z    = (cfg.flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (cfg.flags & AFM_METAL_IPA_V2_FLAG_HAS_MASK) != 0u;
  const bool bf16_io  = (cfg.flags & AFM_METAL_IPA_V2_FLAG_BF16_IO) != 0u;
  const bool need_rt  = (cfg.N_qp > 0u || cfg.N_vp > 0u);
  const bool has_qp   = (cfg.N_qp > 0u);
  const bool has_vp   = (cfg.N_vp > 0u);

  const bool w_os  = (desc->out_scalar.buffer != nullptr);
  const bool w_opl = has_vp && (desc->out_pts_local.buffer != nullptr);
  const bool w_opn = has_vp && (desc->out_pts_norm.buffer != nullptr);
  const bool w_op  = has_z;
  const bool w_lse = (desc->lse.buffer != nullptr);

  if (!valid_span(desc->q_scalar, L.s_bytes, L.sb, "q_scalar") ||
      !valid_span(desc->k_scalar, L.s_bytes, L.sb, "k_scalar") ||
      !valid_span(desc->v_scalar, L.s_bytes, L.sb, "v_scalar") ||
      !valid_opt_span(desc->q_pts, has_qp, L.qp_bytes, 4u, "q_pts") ||
      !valid_opt_span(desc->k_pts, has_qp, L.qp_bytes, 4u, "k_pts") ||
      !valid_opt_span(desc->v_pts, has_vp, L.vp_bytes, 4u, "v_pts") ||
      !valid_opt_span(desc->rot, need_rt, L.rot_bytes, 4u, "rot") ||
      !valid_opt_span(desc->trans, need_rt, L.tr_bytes, 4u, "trans") ||
      !valid_opt_span(desc->head_weights, has_qp, L.hw_bytes, 4u, "head_weights") ||
      !valid_opt_span(desc->pair_bias, has_pb, L.pb_bytes, L.sb, "pair_bias") ||
      !valid_opt_span(desc->z, has_z, L.z_bytes, L.sb, "z") ||
      !valid_opt_span(desc->mask, has_mask, L.mask_bytes, 4u, "mask") ||
      !valid_opt_span(desc->out_scalar, false, L.s_bytes, L.sb, "out_scalar") ||
      !valid_opt_span(desc->out_pts_local, false, L.vp_bytes, 4u, "out_pts_local") ||
      !valid_opt_span(desc->out_pts_norm, false, L.pn_bytes, 4u, "out_pts_norm") ||
      !valid_opt_span(desc->out_pair, has_z, L.oz_bytes, L.sb, "out_pair") ||
      !valid_opt_span(desc->lse, false, L.lse_bytes, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 st = acquire_aligned_arena(desc->ws, L.fwd_ws_bytes, arena);
  if (st != AFM_METAL_OK) return st;

  const AfmMetalSpanV1 inputs[] = {
      desc->q_scalar, desc->k_scalar, desc->v_scalar,
      desc->q_pts, desc->k_pts, desc->v_pts,
      desc->rot, desc->trans, desc->head_weights,
      desc->pair_bias, desc->z, desc->mask, arena,
  };
  const AfmMetalSpanV1 outs[] = {
      desc->out_scalar, desc->out_pts_local, desc->out_pts_norm,
      desc->out_pair, desc->lse,
  };
  const char* out_names[] = {
      "out_scalar", "out_pts_local", "out_pts_norm", "out_pair", "lse",
  };
  if (!check_non_overlapping_output(arena, "ws", inputs, 12u)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  for (size_t i = 0u; i < 5u; ++i) {
    if (!check_non_overlapping_output(outs[i], out_names[i], inputs, 13u)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    for (size_t j = i + 1u; j < 5u; ++j) {
      if (spans_overlap(outs[i], outs[j])) {
        set_error("Overlapping output buffers in afm_metal_ipa_fwd_v2");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) {
    set_error("Encoder has nil MTLDevice in afm_metal_ipa_fwd_v2");
    return AFM_METAL_ERR_NO_DEVICE;
  }

  id<MTLComputePipelineState> pts_pso = need_rt ? get_sg_pso(dev, "afm_ipa_pts_to_global_f32") : nil;
  const char* fwd_name = bf16_io ? "afm_ipa_fwd_v2_bf16" : "afm_ipa_fwd_v2_f32";
  id<MTLComputePipelineState> fwd_pso = get_sg_pso(dev, fwd_name);
  if ((need_rt && pts_pso == nil) || fwd_pso == nil) {
    return AFM_METAL_ERR_COMPILE;
  }

  float s_sc = 0.0f, s_pt = 0.0f, s_pr = 0.0f;
  resolve_ipa_scales(
      cfg.C_h, cfg.N_qp, has_pb,
      (cfg.flags & AFM_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE) != 0u,
      cfg.logit_scale_scalar, cfg.logit_scale_point, cfg.logit_scale_pair,
      s_sc, s_pt, s_pr);

  AfmIpaV2ParamsGpu p{};
  p.B = cfg.B;
  p.N = cfg.N;
  p.H = cfg.H;
  p.C_h = cfg.C_h;
  p.N_qp = cfg.N_qp;
  p.N_vp = cfg.N_vp;
  p.C_z = cfg.C_z;
  p.flags = cfg.flags;
  p.out_flags = (w_os ? kFwdWriteOutS : 0u) |
                (w_opl ? kFwdWriteOutPL : 0u) |
                (w_opn ? kFwdWriteOutPN : 0u) |
                (w_op ? kFwdWriteOutP : 0u) |
                (w_lse ? kFwdWriteLse : 0u);
  p.s_sc = s_sc;
  p.s_pt = s_pt;
  p.s_pr = s_pr;
  p.eps = cfg.eps;

  const AfmMetalSpanV1 q_g = has_qp ? span_slice(arena, L.fwd_q_g_off, L.qp_bytes) : span_empty();
  const AfmMetalSpanV1 k_g = has_qp ? span_slice(arena, L.fwd_k_g_off, L.qp_bytes) : span_empty();
  const AfmMetalSpanV1 v_g = has_vp ? span_slice(arena, L.fwd_v_g_off, L.vp_bytes) : span_empty();

  if (need_rt) {
    [enc setComputePipelineState:pts_pso];
    bind_span_or_dummy(enc, dev, has_qp ? desc->q_pts : span_empty(), 0);
    bind_span_or_dummy(enc, dev, has_qp ? desc->k_pts : span_empty(), 1);
    bind_span_or_dummy(enc, dev, has_vp ? desc->v_pts : span_empty(), 2);
    bind_span(enc, desc->rot, 3);
    bind_span(enc, desc->trans, 4);
    bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 5);
    bind_span_or_dummy(enc, dev, q_g, 6);
    bind_span_or_dummy(enc, dev, k_g, 7);
    bind_span_or_dummy(enc, dev, v_g, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.N, cfg.H, cfg.B)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  [enc setComputePipelineState:fwd_pso];
  bind_span(enc, desc->q_scalar, 0);
  bind_span(enc, desc->k_scalar, 1);
  bind_span(enc, desc->v_scalar, 2);
  bind_span_or_dummy(enc, dev, q_g, 3);
  bind_span_or_dummy(enc, dev, k_g, 4);
  bind_span_or_dummy(enc, dev, v_g, 5);
  bind_span_or_dummy(enc, dev, need_rt ? desc->rot : span_empty(), 6);
  bind_span_or_dummy(enc, dev, need_rt ? desc->trans : span_empty(), 7);
  bind_span_or_dummy(enc, dev, has_qp ? desc->head_weights : span_empty(), 8);
  bind_span_or_dummy(enc, dev, has_pb ? desc->pair_bias : span_empty(), 9);
  bind_span_or_dummy(enc, dev, has_z ? desc->z : span_empty(), 10);
  bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 11);
  bind_span_or_dummy(enc, dev, w_os ? desc->out_scalar : span_empty(), 12);
  bind_span_or_dummy(enc, dev, w_opl ? desc->out_pts_local : span_empty(), 13);
  bind_span_or_dummy(enc, dev, w_opn ? desc->out_pts_norm : span_empty(), 14);
  bind_span_or_dummy(enc, dev, w_op ? desc->out_pair : span_empty(), 15);
  bind_span_or_dummy(enc, dev, w_lse ? desc->lse : span_empty(), 16);
  [enc setBytes:&p length:sizeof(p) atIndex:17];
  [enc dispatchThreadgroups:MTLSizeMake(cfg.N, cfg.H, cfg.B)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_ipa_bwd_v2(
    void* encoder_obj,
    const AfmMetalIpaBwdDescV2* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalIpaBwdDescV2) ||
      desc->reserved0 != 0u) {
    set_error("Invalid encoder or descriptor in afm_metal_ipa_bwd_v2");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const AfmMetalIpaConfigV2& cfg = desc->cfg;
  IpaV2Layout L{};
  if (!build_ipa_v2_layout(&cfg, L)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool has_pb   = (cfg.flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z    = (cfg.flags & AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (cfg.flags & AFM_METAL_IPA_V2_FLAG_HAS_MASK) != 0u;
  const bool bf16_io  = (cfg.flags & AFM_METAL_IPA_V2_FLAG_BF16_IO) != 0u;
  const bool has_qp   = (cfg.N_qp > 0u);
  const bool has_vp   = (cfg.N_vp > 0u);
  const bool need_rt  = has_qp || has_vp;

  const bool has_dos  = (desc->d_out_scalar.buffer != nullptr);
  const bool has_dopl = has_vp && (desc->d_out_pts_local.buffer != nullptr);
  const bool has_dopn = has_vp && (desc->d_out_pts_norm.buffer != nullptr);
  const bool has_dop  = has_z && (desc->d_out_pair.buffer != nullptr);
  const bool has_opn  = has_vp && (desc->out_pts_norm.buffer != nullptr);
  const bool need_opl = has_dopn;

  if (!valid_span(desc->q_scalar, L.s_bytes, L.sb, "q_scalar") ||
      !valid_span(desc->k_scalar, L.s_bytes, L.sb, "k_scalar") ||
      !valid_span(desc->v_scalar, L.s_bytes, L.sb, "v_scalar") ||
      !valid_opt_span(desc->q_pts, has_qp, L.qp_bytes, 4u, "q_pts") ||
      !valid_opt_span(desc->k_pts, has_qp, L.qp_bytes, 4u, "k_pts") ||
      !valid_opt_span(desc->v_pts, has_vp, L.vp_bytes, 4u, "v_pts") ||
      !valid_opt_span(desc->rot, need_rt, L.rot_bytes, 4u, "rot") ||
      !valid_opt_span(desc->trans, need_rt, L.tr_bytes, 4u, "trans") ||
      !valid_opt_span(desc->head_weights, has_qp, L.hw_bytes, 4u, "head_weights") ||
      !valid_opt_span(desc->pair_bias, has_pb, L.pb_bytes, L.sb, "pair_bias") ||
      !valid_opt_span(desc->z, has_z, L.z_bytes, L.sb, "z") ||
      !valid_opt_span(desc->mask, has_mask, L.mask_bytes, 4u, "mask") ||
      !valid_opt_span(desc->out_scalar, false, L.s_bytes, L.sb, "out_scalar") ||
      !valid_opt_span(desc->out_pts_local, need_opl, L.vp_bytes, 4u, "out_pts_local") ||
      !valid_opt_span(desc->out_pts_norm, false, L.pn_bytes, 4u, "out_pts_norm") ||
      !valid_opt_span(desc->out_pair, false, L.oz_bytes, L.sb, "out_pair") ||
      !valid_span(desc->lse, L.lse_bytes, 4u, "lse") ||
      !valid_opt_span(desc->d_out_scalar, false, L.s_bytes, L.sb, "d_out_scalar") ||
      !valid_opt_span(desc->d_out_pts_local, false, L.vp_bytes, 4u, "d_out_pts_local") ||
      !valid_opt_span(desc->d_out_pts_norm, false, L.pn_bytes, 4u, "d_out_pts_norm") ||
      !valid_opt_span(desc->d_out_pair, false, L.oz_bytes, L.sb, "d_out_pair") ||
      !valid_opt_span(desc->d_q_scalar, false, L.s_bytes, L.sb, "d_q_scalar") ||
      !valid_opt_span(desc->d_k_scalar, false, L.s_bytes, L.sb, "d_k_scalar") ||
      !valid_opt_span(desc->d_v_scalar, false, L.s_bytes, L.sb, "d_v_scalar") ||
      !valid_opt_span(desc->d_q_pts, false, L.qp_bytes, 4u, "d_q_pts") ||
      !valid_opt_span(desc->d_k_pts, false, L.qp_bytes, 4u, "d_k_pts") ||
      !valid_opt_span(desc->d_v_pts, false, L.vp_bytes, 4u, "d_v_pts") ||
      !valid_opt_span(desc->d_rot, false, L.rot_bytes, 4u, "d_rot") ||
      !valid_opt_span(desc->d_trans, false, L.tr_bytes, 4u, "d_trans") ||
      !valid_opt_span(desc->d_head_weights, false, L.hw_bytes, 4u, "d_head_weights") ||
      !valid_opt_span(desc->d_pair_bias, false, L.pb_bytes, L.sb, "d_pair_bias") ||
      !valid_opt_span(desc->d_z, false, L.z_bytes, L.sb, "d_z")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 st = acquire_aligned_arena(desc->ws, L.bwd_ws_bytes, arena);
  if (st != AFM_METAL_OK) return st;

  const AfmMetalSpanV1 inputs[] = {
      desc->q_scalar, desc->k_scalar, desc->v_scalar,
      desc->q_pts, desc->k_pts, desc->v_pts,
      desc->rot, desc->trans, desc->head_weights,
      desc->pair_bias, desc->z, desc->mask,
      desc->out_scalar, desc->out_pts_local, desc->out_pts_norm,
      desc->out_pair, desc->lse,
      desc->d_out_scalar, desc->d_out_pts_local, desc->d_out_pts_norm, desc->d_out_pair,
      arena,
  };
  const AfmMetalSpanV1 outs[] = {
      desc->d_q_scalar, desc->d_k_scalar, desc->d_v_scalar,
      desc->d_q_pts, desc->d_k_pts, desc->d_v_pts,
      desc->d_rot, desc->d_trans, desc->d_head_weights,
      desc->d_pair_bias, desc->d_z,
  };
  const char* out_names[] = {
      "d_q_scalar", "d_k_scalar", "d_v_scalar",
      "d_q_pts", "d_k_pts", "d_v_pts",
      "d_rot", "d_trans", "d_head_weights",
      "d_pair_bias", "d_z",
  };
  if (!check_non_overlapping_output(arena, "ws", inputs, 21u)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  for (size_t i = 0u; i < 11u; ++i) {
    if (!check_non_overlapping_output(outs[i], out_names[i], inputs, 22u)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    for (size_t j = i + 1u; j < 11u; ++j) {
      if (spans_overlap(outs[i], outs[j])) {
        set_error("Overlapping output gradient buffers in afm_metal_ipa_bwd_v2");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) {
    set_error("Encoder has nil MTLDevice in afm_metal_ipa_bwd_v2");
    return AFM_METAL_ERR_NO_DEVICE;
  }

  const bool w_dqs   = (desc->d_q_scalar.buffer != nullptr);
  const bool w_dks   = (desc->d_k_scalar.buffer != nullptr);
  const bool w_dvs   = (desc->d_v_scalar.buffer != nullptr);
  const bool w_dqpts = has_qp && (desc->d_q_pts.buffer != nullptr);
  const bool w_dkpts = has_qp && (desc->d_k_pts.buffer != nullptr);
  const bool w_dvpts = has_vp && (desc->d_v_pts.buffer != nullptr);
  const bool w_drot  = (desc->d_rot.buffer != nullptr);
  const bool w_dtr   = (desc->d_trans.buffer != nullptr);
  const bool w_dhw   = (desc->d_head_weights.buffer != nullptr);
  const bool w_dpb   = has_pb && (desc->d_pair_bias.buffer != nullptr);
  const bool w_dz    = has_z && (desc->d_z.buffer != nullptr);

  const bool w_dqg   = has_qp && (w_dqpts || w_drot || w_dtr);
  const bool w_dkg   = has_qp && (w_dkpts || w_drot || w_dtr);
  const bool w_dvg   = has_vp && (w_dvpts || w_drot || w_dtr);
  const bool w_dro   = has_vp && w_drot;
  const bool need_kv = w_dks || w_dvs || w_dkg || w_dvg;
  const bool need_q  = w_dqs || w_dqg || w_dpb || (has_qp && w_dhw) || w_dro || w_dks || w_dkg || (has_vp && need_kv);
  const bool need_ff = w_dqpts || w_dkpts || w_dvpts || w_drot || w_dtr;

  id<MTLComputePipelineState> pts_pso = need_rt ? get_sg_pso(dev, "afm_ipa_pts_to_global_f32") : nil;
  id<MTLComputePipelineState> q_pso = need_q
      ? get_sg_pso(dev, bf16_io ? "afm_ipa_bwd_q_v2_bf16" : "afm_ipa_bwd_q_v2_f32")
      : nil;
  id<MTLComputePipelineState> kv_pso = need_kv
      ? get_sg_pso(dev, bf16_io ? "afm_ipa_bwd_kv_v2_bf16" : "afm_ipa_bwd_kv_v2_f32")
      : nil;
  id<MTLComputePipelineState> dz_pso = w_dz
      ? get_sg_pso(dev, bf16_io ? "afm_ipa_bwd_dz_v2_bf16" : "afm_ipa_bwd_dz_v2_f32")
      : nil;
  id<MTLComputePipelineState> ff_pso = need_ff
      ? get_sg_pso(dev, "afm_ipa_bwd_frame_finalize_f32")
      : nil;
  id<MTLComputePipelineState> dhw_pso = w_dhw
      ? get_sg_pso(dev, "afm_ipa_bwd_reduce_dhw_f32")
      : nil;
  if ((need_rt && pts_pso == nil) || (need_q && q_pso == nil) ||
      (need_kv && kv_pso == nil) || (w_dz && dz_pso == nil) ||
      (need_ff && ff_pso == nil) || (w_dhw && dhw_pso == nil)) {
    return AFM_METAL_ERR_COMPILE;
  }

  float s_sc = 0.0f, s_pt = 0.0f, s_pr = 0.0f;
  resolve_ipa_scales(
      cfg.C_h, cfg.N_qp, has_pb,
      (cfg.flags & AFM_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE) != 0u,
      cfg.logit_scale_scalar, cfg.logit_scale_point, cfg.logit_scale_pair,
      s_sc, s_pt, s_pr);

  AfmIpaV2ParamsGpu p{};
  p.B = cfg.B;
  p.N = cfg.N;
  p.H = cfg.H;
  p.C_h = cfg.C_h;
  p.N_qp = cfg.N_qp;
  p.N_vp = cfg.N_vp;
  p.C_z = cfg.C_z;
  p.flags = cfg.flags;
  p.in_flags = (has_dos ? kBwdHasDOS : 0u) |
               (has_dopl ? kBwdHasDOPL : 0u) |
               (has_dopn ? kBwdHasDOPN : 0u) |
               (has_dop ? kBwdHasDOP : 0u) |
               (has_opn ? kBwdHasOPN : 0u);
  p.out_flags = (w_dqs ? kBwdWriteDQS : 0u) |
                (w_dqg ? kBwdWriteDQG : 0u) |
                (w_dpb ? kBwdWriteDPB : 0u) |
                ((has_qp && w_dhw) ? kBwdWriteDHW : 0u) |
                (w_dro ? kBwdWriteDRotO : 0u) |
                (w_dks ? kBwdWriteDKS : 0u) |
                (w_dvs ? kBwdWriteDVS : 0u) |
                (w_dkg ? kBwdWriteDKG : 0u) |
                (w_dvg ? kBwdWriteDVG : 0u) |
                (w_dqpts ? kBwdWriteDQPts : 0u) |
                (w_dkpts ? kBwdWriteDKPts : 0u) |
                (w_dvpts ? kBwdWriteDVPts : 0u) |
                (w_drot ? kBwdWriteDRot : 0u) |
                (w_dtr ? kBwdWriteDTrans : 0u);
  p.s_sc = s_sc;
  p.s_pt = s_pt;
  p.s_pr = s_pr;
  p.eps = cfg.eps;

  const AfmMetalSpanV1 q_g = has_qp ? span_slice(arena, L.bwd_q_g_off, L.qp_bytes) : span_empty();
  const AfmMetalSpanV1 k_g = has_qp ? span_slice(arena, L.bwd_k_g_off, L.qp_bytes) : span_empty();
  const AfmMetalSpanV1 v_g = has_vp ? span_slice(arena, L.bwd_v_g_off, L.vp_bytes) : span_empty();
  const AfmMetalSpanV1 d_O_g = has_vp ? span_slice(arena, L.bwd_d_O_g_off, L.vp_bytes) : span_empty();
  const AfmMetalSpanV1 d_q_g = has_qp ? span_slice(arena, L.bwd_d_q_g_off, L.qp_bytes) : span_empty();
  const AfmMetalSpanV1 d_k_g = has_qp ? span_slice(arena, L.bwd_d_k_g_off, L.qp_bytes) : span_empty();
  const AfmMetalSpanV1 d_v_g = has_vp ? span_slice(arena, L.bwd_d_v_g_off, L.vp_bytes) : span_empty();
  const AfmMetalSpanV1 d_rot_o = has_vp ? span_slice(arena, L.bwd_d_rot_out_off, L.bwd_rot_out_bytes) : span_empty();
  const AfmMetalSpanV1 delta_row = span_slice(arena, L.bwd_delta_off, L.lse_bytes);
  const AfmMetalSpanV1 dhw_row = has_qp ? span_slice(arena, L.bwd_dhw_off, L.lse_bytes) : span_empty();

  /* Zero any requested output spans whose feature is inactive (e.g. !has_pb or !has_z). */
  if (desc->d_pair_bias.buffer != nullptr && !has_pb) {
    id<MTLComputePipelineState> zpso = get_sg_pso(dev, bf16_io ? "afm_ipa_zero_bf16" : "afm_ipa_zero_f32");
    if (zpso == nil) return AFM_METAL_ERR_COMPILE;
    encode_zero_span(enc, zpso, desc->d_pair_bias, L.pb_elems);
  }
  if (desc->d_q_pts.buffer != nullptr && !has_qp) {
    id<MTLComputePipelineState> zpso = get_sg_pso(dev, "afm_ipa_zero_f32");
    if (zpso == nil) return AFM_METAL_ERR_COMPILE;
    encode_zero_span(enc, zpso, desc->d_q_pts, L.qp_elems);
  }

  if (need_rt) {
    [enc setComputePipelineState:pts_pso];
    bind_span_or_dummy(enc, dev, has_qp ? desc->q_pts : span_empty(), 0);
    bind_span_or_dummy(enc, dev, has_qp ? desc->k_pts : span_empty(), 1);
    bind_span_or_dummy(enc, dev, has_vp ? desc->v_pts : span_empty(), 2);
    bind_span(enc, desc->rot, 3);
    bind_span(enc, desc->trans, 4);
    bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 5);
    bind_span_or_dummy(enc, dev, q_g, 6);
    bind_span_or_dummy(enc, dev, k_g, 7);
    bind_span_or_dummy(enc, dev, v_g, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.N, cfg.H, cfg.B)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  if (need_q) {
    [enc setComputePipelineState:q_pso];
    bind_span(enc, desc->q_scalar, 0);
    bind_span(enc, desc->k_scalar, 1);
    bind_span(enc, desc->v_scalar, 2);
    bind_span_or_dummy(enc, dev, q_g, 3);
    bind_span_or_dummy(enc, dev, k_g, 4);
    bind_span_or_dummy(enc, dev, v_g, 5);
    bind_span_or_dummy(enc, dev, need_rt ? desc->rot : span_empty(), 6);
    bind_span_or_dummy(enc, dev, need_rt ? desc->trans : span_empty(), 7);
    bind_span_or_dummy(enc, dev, has_qp ? desc->head_weights : span_empty(), 8);
    bind_span_or_dummy(enc, dev, has_pb ? desc->pair_bias : span_empty(), 9);
    bind_span_or_dummy(enc, dev, has_z ? desc->z : span_empty(), 10);
    bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 11);
    bind_span_or_dummy(enc, dev, need_opl ? desc->out_pts_local : span_empty(), 12);
    bind_span_or_dummy(enc, dev, has_opn ? desc->out_pts_norm : span_empty(), 13);
    bind_span(enc, desc->lse, 14);
    bind_span_or_dummy(enc, dev, has_dos ? desc->d_out_scalar : span_empty(), 15);
    bind_span_or_dummy(enc, dev, has_dopl ? desc->d_out_pts_local : span_empty(), 16);
    bind_span_or_dummy(enc, dev, has_dopn ? desc->d_out_pts_norm : span_empty(), 17);
    bind_span_or_dummy(enc, dev, has_dop ? desc->d_out_pair : span_empty(), 18);
    bind_span_or_dummy(enc, dev, w_dqs ? desc->d_q_scalar : span_empty(), 19);
    bind_span_or_dummy(enc, dev, w_dqg ? d_q_g : span_empty(), 20);
    bind_span_or_dummy(enc, dev, d_O_g, 21);
    bind_span_or_dummy(enc, dev, w_dpb ? desc->d_pair_bias : span_empty(), 22);
    bind_span(enc, delta_row, 23);
    bind_span_or_dummy(enc, dev, (has_qp && w_dhw) ? dhw_row : span_empty(), 24);
    bind_span_or_dummy(enc, dev, w_dro ? d_rot_o : span_empty(), 25);
    [enc setBytes:&p length:sizeof(p) atIndex:26];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.N, cfg.H, cfg.B)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  if (need_kv) {
    [enc setComputePipelineState:kv_pso];
    bind_span(enc, desc->q_scalar, 0);
    bind_span(enc, desc->k_scalar, 1);
    bind_span(enc, desc->v_scalar, 2);
    bind_span_or_dummy(enc, dev, q_g, 3);
    bind_span_or_dummy(enc, dev, k_g, 4);
    bind_span_or_dummy(enc, dev, v_g, 5);
    bind_span_or_dummy(enc, dev, has_qp ? desc->head_weights : span_empty(), 6);
    bind_span_or_dummy(enc, dev, has_pb ? desc->pair_bias : span_empty(), 7);
    bind_span_or_dummy(enc, dev, has_z ? desc->z : span_empty(), 8);
    bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 9);
    bind_span(enc, desc->lse, 10);
    bind_span(enc, delta_row, 11);
    bind_span_or_dummy(enc, dev, has_dos ? desc->d_out_scalar : span_empty(), 12);
    bind_span_or_dummy(enc, dev, d_O_g, 13);
    bind_span_or_dummy(enc, dev, has_dop ? desc->d_out_pair : span_empty(), 14);
    bind_span_or_dummy(enc, dev, w_dks ? desc->d_k_scalar : span_empty(), 15);
    bind_span_or_dummy(enc, dev, w_dvs ? desc->d_v_scalar : span_empty(), 16);
    bind_span_or_dummy(enc, dev, w_dkg ? d_k_g : span_empty(), 17);
    bind_span_or_dummy(enc, dev, w_dvg ? d_v_g : span_empty(), 18);
    [enc setBytes:&p length:sizeof(p) atIndex:19];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.N, cfg.H, cfg.B)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  if (w_dz) {
    [enc setComputePipelineState:dz_pso];
    bind_span(enc, desc->q_scalar, 0);
    bind_span(enc, desc->k_scalar, 1);
    bind_span_or_dummy(enc, dev, q_g, 2);
    bind_span_or_dummy(enc, dev, k_g, 3);
    bind_span_or_dummy(enc, dev, has_qp ? desc->head_weights : span_empty(), 4);
    bind_span_or_dummy(enc, dev, has_pb ? desc->pair_bias : span_empty(), 5);
    bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 6);
    bind_span(enc, desc->lse, 7);
    bind_span_or_dummy(enc, dev, has_dop ? desc->d_out_pair : span_empty(), 8);
    bind_span(enc, desc->d_z, 9);
    [enc setBytes:&p length:sizeof(p) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.N, cfg.B, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  if (need_ff) {
    [enc setComputePipelineState:ff_pso];
    bind_span_or_dummy(enc, dev, has_qp ? desc->q_pts : span_empty(), 0);
    bind_span_or_dummy(enc, dev, has_qp ? desc->k_pts : span_empty(), 1);
    bind_span_or_dummy(enc, dev, has_vp ? desc->v_pts : span_empty(), 2);
    bind_span_or_dummy(enc, dev, need_rt ? desc->rot : span_empty(), 3);
    bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 4);
    bind_span_or_dummy(enc, dev, w_dqg ? d_q_g : span_empty(), 5);
    bind_span_or_dummy(enc, dev, w_dkg ? d_k_g : span_empty(), 6);
    bind_span_or_dummy(enc, dev, w_dvg ? d_v_g : span_empty(), 7);
    bind_span_or_dummy(enc, dev, d_O_g, 8);
    bind_span_or_dummy(enc, dev, w_dro ? d_rot_o : span_empty(), 9);
    bind_span_or_dummy(enc, dev, w_dqpts ? desc->d_q_pts : span_empty(), 10);
    bind_span_or_dummy(enc, dev, w_dkpts ? desc->d_k_pts : span_empty(), 11);
    bind_span_or_dummy(enc, dev, w_dvpts ? desc->d_v_pts : span_empty(), 12);
    bind_span_or_dummy(enc, dev, w_drot ? desc->d_rot : span_empty(), 13);
    bind_span_or_dummy(enc, dev, w_dtr ? desc->d_trans : span_empty(), 14);
    [enc setBytes:&p length:sizeof(p) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.N, cfg.B, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  if (w_dhw) {
    [enc setComputePipelineState:dhw_pso];
    bind_span_or_dummy(enc, dev, has_qp ? dhw_row : span_empty(), 0);
    bind_span_or_dummy(enc, dev, has_qp ? desc->head_weights : span_empty(), 1);
    bind_span(enc, desc->d_head_weights, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.H, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  return AFM_METAL_OK;
}

uint64_t afm_metal_structure_module_scratch_bytes_v1(
    const AfmMetalStructureModuleDescV1* desc) {
  SmPlan P{};
  if (!build_sm_plan(desc, P)) return 0u;
  return P.total_bytes;
}

AfmMetalStatusV1 afm_metal_structure_module_fwd_v1(
    void* encoder_obj,
    const AfmMetalStructureModuleDescV1* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr || desc->layers == nullptr) {
    set_error("NULL encoder, descriptor, or layers in afm_metal_structure_module_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  SmPlan P{};
  if (!build_sm_plan(desc, P)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool has_mask   = (desc->flags & AFM_METAL_SM_FLAG_HAS_MASK) != 0u;
  const bool raw_hw     = (desc->flags & AFM_METAL_SM_FLAG_RAW_HEAD_W) != 0u;
  const bool shared     = (desc->flags & AFM_METAL_SM_FLAG_SHARED_WEIGHTS) != 0u;
  const bool write_traj = (desc->flags & AFM_METAL_SM_FLAG_WRITE_TRAJ) != 0u;
  const bool has_init_f = (desc->flags & AFM_METAL_SM_FLAG_HAS_INIT_FRAME) != 0u;
  const bool has_qp     = (desc->N_qp > 0u);
  const bool has_vp     = (desc->N_vp > 0u);

  uint64_t traj_r_bytes = 0u, traj_t_bytes = 0u;
  if (!checked_mul_u64(desc->n_iters, P.rot_bytes, traj_r_bytes) ||
      !checked_mul_u64(desc->n_iters, P.tr_bytes, traj_t_bytes)) {
    set_error("Overflow computing trajectory bytes in StructureModule");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!valid_span(desc->s_in, P.s_bytes, 4u, "s_in") ||
      !valid_span(desc->z, P.z_bytes, 4u, "z") ||
      !valid_opt_span(desc->rot_in, has_init_f, P.rot_bytes, 4u, "rot_in") ||
      !valid_opt_span(desc->trans_in, has_init_f, P.tr_bytes, 4u, "trans_in") ||
      !valid_opt_span(desc->mask, has_mask, P.mask_bytes, 4u, "mask") ||
      !valid_span(desc->s_out, P.s_bytes, 4u, "s_out") ||
      !valid_span(desc->rot_out, P.rot_bytes, 4u, "rot_out") ||
      !valid_span(desc->trans_out, P.tr_bytes, 4u, "trans_out") ||
      !valid_opt_span(desc->traj_rot, write_traj, traj_r_bytes, 4u, "traj_rot") ||
      !valid_opt_span(desc->traj_trans, write_traj, traj_t_bytes, 4u, "traj_trans")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 st = acquire_aligned_arena(desc->workspace, P.total_bytes, arena);
  if (st != AFM_METAL_OK) return st;

  const AfmMetalSpanV1 io_in[] = {
      desc->s_in, desc->z, desc->rot_in, desc->trans_in, desc->mask, arena,
  };
  const AfmMetalSpanV1 io_out[] = {
      desc->s_out, desc->rot_out, desc->trans_out, desc->traj_rot, desc->traj_trans,
  };
  const char* io_out_names[] = {
      "s_out", "rot_out", "trans_out", "traj_rot", "traj_trans",
  };
  if (!check_non_overlapping_output(arena, "workspace", io_in, 5u)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  for (size_t i = 0u; i < 5u; ++i) {
    if (!check_non_overlapping_output(io_out[i], io_out_names[i], io_in, 6u)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    for (size_t j = i + 1u; j < 5u; ++j) {
      if (spans_overlap(io_out[i], io_out[j])) {
        set_error("Overlapping output buffers in StructureModule");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
  }

  /* Validate all weight layers upfront before encoding any commands. */
  const uint64_t hd_cs_b   = P.hd * desc->C_s * 4u;
  const uint64_t hd_b      = P.hd * 4u;
  const uint64_t qp_cs_b   = P.qp3 * desc->C_s * 4u;
  const uint64_t qp_b      = P.qp3 * 4u;
  const uint64_t vp_cs_b   = P.vp3 * desc->C_s * 4u;
  const uint64_t vp_b      = P.vp3 * 4u;
  const uint64_t pb_w_b    = uint64_t(desc->H) * desc->C_z * 4u;
  const uint64_t pb_b_b    = uint64_t(desc->H) * 4u;
  const uint64_t wo_b      = uint64_t(desc->C_s) * P.c_out_ipa * 4u;
  const uint64_t cs_b      = uint64_t(desc->C_s) * 4u;
  const uint64_t ct_b      = uint64_t(P.c_t) * 4u;
  const uint64_t tw1_b     = uint64_t(P.c_t) * desc->C_s * 4u;
  const uint64_t tw2_b     = uint64_t(P.c_t) * P.c_t * 4u;
  const uint64_t tw3_b     = uint64_t(desc->C_s) * P.c_t * 4u;
  const uint64_t wbb_b     = 6u * uint64_t(desc->C_s) * 4u;
  const uint64_t bbb_b     = 6u * 4u;

  for (uint32_t li = 0u; li < desc->n_weight_layers; ++li) {
    const AfmMetalStructureModuleLayerWeightsV1& w = desc->layers[li];
    if (w.b_pb.buffer != nullptr && w.w_pb.buffer == nullptr) {
      set_error("StructureModule b_pb supplied without w_pb");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    if (!valid_span(w.w_q_s, hd_cs_b, 4u, "w_q_s") ||
        !valid_opt_span(w.b_q_s, false, hd_b, 4u, "b_q_s") ||
        !valid_span(w.w_k_s, hd_cs_b, 4u, "w_k_s") ||
        !valid_opt_span(w.b_k_s, false, hd_b, 4u, "b_k_s") ||
        !valid_span(w.w_v_s, hd_cs_b, 4u, "w_v_s") ||
        !valid_opt_span(w.b_v_s, false, hd_b, 4u, "b_v_s") ||
        !valid_opt_span(w.w_q_pts, has_qp, qp_cs_b, 4u, "w_q_pts") ||
        !valid_opt_span(w.b_q_pts, false, qp_b, 4u, "b_q_pts") ||
        !valid_opt_span(w.w_k_pts, has_qp, qp_cs_b, 4u, "w_k_pts") ||
        !valid_opt_span(w.b_k_pts, false, qp_b, 4u, "b_k_pts") ||
        !valid_opt_span(w.w_v_pts, has_vp, vp_cs_b, 4u, "w_v_pts") ||
        !valid_opt_span(w.b_v_pts, false, vp_b, 4u, "b_v_pts") ||
        !valid_opt_span(w.w_pb, false, pb_w_b, 4u, "w_pb") ||
        !valid_opt_span(w.b_pb, false, pb_b_b, 4u, "b_pb") ||
        !valid_opt_span(w.head_weights, has_qp, pb_b_b, 4u, "head_weights") ||
        !valid_span(w.w_o, wo_b, 4u, "w_o") ||
        !valid_opt_span(w.b_o, false, cs_b, 4u, "b_o") ||
        !valid_span(w.ipa_ln_g, cs_b, 4u, "ipa_ln_g") ||
        !valid_opt_span(w.ipa_ln_b, false, cs_b, 4u, "ipa_ln_b") ||
        !valid_span(w.trans_w1, tw1_b, 4u, "trans_w1") ||
        !valid_opt_span(w.trans_b1, false, ct_b, 4u, "trans_b1") ||
        !valid_span(w.trans_w2, tw2_b, 4u, "trans_w2") ||
        !valid_opt_span(w.trans_b2, false, ct_b, 4u, "trans_b2") ||
        !valid_span(w.trans_w3, tw3_b, 4u, "trans_w3") ||
        !valid_opt_span(w.trans_b3, false, cs_b, 4u, "trans_b3") ||
        !valid_span(w.trans_ln_g, cs_b, 4u, "trans_ln_g") ||
        !valid_opt_span(w.trans_ln_b, false, cs_b, 4u, "trans_ln_b") ||
        !valid_span(w.w_bb, wbb_b, 4u, "w_bb") ||
        !valid_opt_span(w.b_bb, false, bbb_b, 4u, "b_bb")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    const AfmMetalSpanV1 layer_w[] = {
        w.w_q_s, w.b_q_s, w.w_k_s, w.b_k_s, w.w_v_s, w.b_v_s,
        w.w_q_pts, w.b_q_pts, w.w_k_pts, w.b_k_pts, w.w_v_pts, w.b_v_pts,
        w.w_pb, w.b_pb, w.head_weights, w.w_o, w.b_o, w.ipa_ln_g, w.ipa_ln_b,
        w.trans_w1, w.trans_b1, w.trans_w2, w.trans_b2, w.trans_w3, w.trans_b3,
        w.trans_ln_g, w.trans_ln_b, w.w_bb, w.b_bb,
    };
    if (!check_non_overlapping_output(arena, "workspace", layer_w, 29u)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    for (size_t i = 0u; i < 5u; ++i) {
      if (!check_non_overlapping_output(io_out[i], io_out_names[i], layer_w, 29u)) {
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) {
    set_error("Encoder has nil MTLDevice in StructureModule");
    return AFM_METAL_ERR_NO_DEVICE;
  }

  id<MTLComputePipelineState> init_pso = !has_init_f ? get_sg_pso(dev, "afm_sm_init_frames_f32") : nil;
  id<MTLComputePipelineState> cat_pso  = get_sg_pso(dev, "afm_sm_concat_ipa_out_f32");
  id<MTLComputePipelineState> bb_pso   = get_sg_pso(dev, "afm_sm_backbone_update_f32");
  if ((!has_init_f && init_pso == nil) || cat_pso == nil || bb_pso == nil) {
    return AFM_METAL_ERR_COMPILE;
  }

  const AfmMetalSpanV1 s_a    = span_slice(arena, P.s_a_off, P.s_bytes);
  const AfmMetalSpanV1 s_b    = span_slice(arena, P.s_b_off, P.s_bytes);
  const AfmMetalSpanV1 r_a    = span_slice(arena, P.r_a_off, P.rot_bytes);
  const AfmMetalSpanV1 r_b    = span_slice(arena, P.r_b_off, P.rot_bytes);
  const AfmMetalSpanV1 t_a    = span_slice(arena, P.t_a_off, P.tr_bytes);
  const AfmMetalSpanV1 t_b    = span_slice(arena, P.t_b_off, P.tr_bytes);
  const AfmMetalSpanV1 q_s    = span_slice(arena, P.q_s_off, P.qkv_s_bytes);
  const AfmMetalSpanV1 k_s    = span_slice(arena, P.k_s_off, P.qkv_s_bytes);
  const AfmMetalSpanV1 v_s    = span_slice(arena, P.v_s_off, P.qkv_s_bytes);
  const AfmMetalSpanV1 q_pts  = has_qp ? span_slice(arena, P.q_pts_off, P.qk_p_bytes) : span_empty();
  const AfmMetalSpanV1 k_pts  = has_qp ? span_slice(arena, P.k_pts_off, P.qk_p_bytes) : span_empty();
  const AfmMetalSpanV1 v_pts  = has_vp ? span_slice(arena, P.v_pts_off, P.v_p_bytes) : span_empty();
  const AfmMetalSpanV1 pb_sp  = span_slice(arena, P.pb_off, P.pb_bytes);
  const AfmMetalSpanV1 out_s  = span_slice(arena, P.out_s_off, P.qkv_s_bytes);
  const AfmMetalSpanV1 out_pl = has_vp ? span_slice(arena, P.out_pl_off, P.v_p_bytes) : span_empty();
  const AfmMetalSpanV1 out_pn = has_vp ? span_slice(arena, P.out_pn_off, P.pn_bytes) : span_empty();
  const AfmMetalSpanV1 out_p  = span_slice(arena, P.out_p_off, P.oz_bytes);
  const AfmMetalSpanV1 cat_sp = span_slice(arena, P.cat_off, P.cat_bytes);
  const AfmMetalSpanV1 ipa_ws = (P.ipa_ws_bytes > 0u)
      ? span_slice(arena, P.ipa_ws_off, P.ipa_ws_bytes)
      : span_empty();
  const AfmMetalSpanV1 h1_sp  = span_slice(arena, P.h1_off, P.h_t_bytes);
  const AfmMetalSpanV1 h2_sp  = span_slice(arena, P.h2_off, P.h_t_bytes);
  const AfmMetalSpanV1 bb_sp  = span_slice(arena, P.bb_off, P.bb_bytes);

  const uint32_t M_bn = static_cast<uint32_t>(P.bn);
  const uint32_t M_bnn = static_cast<uint32_t>(P.bnn);
  const float ln_eps = (desc->ln_eps > 0.0f) ? desc->ln_eps : 1e-5f;

  AfmSmHelperParamsGpu hp{};
  hp.B = desc->B;
  hp.N = desc->N;
  hp.H = desc->H;
  hp.C_h = desc->C_h;
  hp.N_vp = desc->N_vp;
  hp.C_z = desc->C_z;
  hp.flags = (has_mask ? 1u : 0u) | (write_traj ? 2u : 0u);

  AfmMetalSpanV1 cur_r = has_init_f ? desc->rot_in : r_a;
  AfmMetalSpanV1 cur_t = has_init_f ? desc->trans_in : t_a;
  AfmMetalSpanV1 nxt_r = has_init_f ? r_a : r_b;
  AfmMetalSpanV1 nxt_t = has_init_f ? t_a : t_b;
  if (!has_init_f) {
    [enc setComputePipelineState:init_pso];
    bind_span(enc, r_a, 0);
    bind_span(enc, t_a, 1);
    [enc setBytes:&hp length:sizeof(hp) atIndex:2];
    dispatch_1d_grid_stride(enc, init_pso, P.bn);
  }

  /* When weights are shared across all iterations, project z -> pair_bias once. */
  if (shared && desc->layers[0].w_pb.buffer != nullptr) {
    st = encode_gemm_f32(
        encoder_obj, M_bnn, desc->H, desc->C_z, /*act_relu=*/false,
        desc->z, desc->layers[0].w_pb, desc->layers[0].b_pb, span_empty(), pb_sp);
    if (st != AFM_METAL_OK) return st;
  }

  AfmMetalSpanV1 cur_s = desc->s_in;
  for (uint32_t it = 0u; it < desc->n_iters; ++it) {
    const AfmMetalStructureModuleLayerWeightsV1& w = desc->layers[shared ? 0u : it];
    const bool is_last = (it + 1u == desc->n_iters);
    const bool layer_has_pb = (w.w_pb.buffer != nullptr);

    /* 1. IPA projections (strict FP32 SG simdgroup_float8x8 GEMM). */
    st = encode_gemm_f32(encoder_obj, M_bn, static_cast<uint32_t>(P.hd), desc->C_s, false, cur_s, w.w_q_s, w.b_q_s, span_empty(), q_s);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_f32(encoder_obj, M_bn, static_cast<uint32_t>(P.hd), desc->C_s, false, cur_s, w.w_k_s, w.b_k_s, span_empty(), k_s);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_f32(encoder_obj, M_bn, static_cast<uint32_t>(P.hd), desc->C_s, false, cur_s, w.w_v_s, w.b_v_s, span_empty(), v_s);
    if (st != AFM_METAL_OK) return st;
    if (has_qp) {
      st = encode_gemm_f32(encoder_obj, M_bn, static_cast<uint32_t>(P.qp3), desc->C_s, false, cur_s, w.w_q_pts, w.b_q_pts, span_empty(), q_pts);
      if (st != AFM_METAL_OK) return st;
      st = encode_gemm_f32(encoder_obj, M_bn, static_cast<uint32_t>(P.qp3), desc->C_s, false, cur_s, w.w_k_pts, w.b_k_pts, span_empty(), k_pts);
      if (st != AFM_METAL_OK) return st;
    }
    if (has_vp) {
      st = encode_gemm_f32(encoder_obj, M_bn, static_cast<uint32_t>(P.vp3), desc->C_s, false, cur_s, w.w_v_pts, w.b_v_pts, span_empty(), v_pts);
      if (st != AFM_METAL_OK) return st;
    }
    if (!shared && layer_has_pb) {
      st = encode_gemm_f32(encoder_obj, M_bnn, desc->H, desc->C_z, false, desc->z, w.w_pb, w.b_pb, span_empty(), pb_sp);
      if (st != AFM_METAL_OK) return st;
    }

    /* 2. Strict IEEE-FP32 Flash-IPA v2 forward. */
    AfmMetalIpaFwdDescV2 ipa{};
    ipa.struct_bytes = sizeof(ipa);
    ipa.cfg.struct_bytes = sizeof(ipa.cfg);
    ipa.cfg.version = AFM_METAL_VERSION;
    ipa.cfg.B = desc->B;
    ipa.cfg.N = desc->N;
    ipa.cfg.H = desc->H;
    ipa.cfg.C_h = desc->C_h;
    ipa.cfg.N_qp = desc->N_qp;
    ipa.cfg.N_vp = desc->N_vp;
    ipa.cfg.C_z = desc->C_z;
    ipa.cfg.flags = AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL |
                    (layer_has_pb ? AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS : 0u) |
                    (has_mask ? AFM_METAL_IPA_V2_FLAG_HAS_MASK : 0u) |
                    (raw_hw ? AFM_METAL_IPA_V2_FLAG_RAW_HEAD_W : 0u);
    ipa.cfg.logit_scale_scalar = desc->logit_scale_scalar;
    ipa.cfg.logit_scale_point = desc->logit_scale_point;
    ipa.cfg.logit_scale_pair = desc->logit_scale_pair;
    ipa.cfg.eps = desc->ipa_eps;
    ipa.q_scalar = q_s;
    ipa.k_scalar = k_s;
    ipa.v_scalar = v_s;
    ipa.q_pts = q_pts;
    ipa.k_pts = k_pts;
    ipa.v_pts = v_pts;
    ipa.rot = cur_r;
    ipa.trans = cur_t;
    ipa.head_weights = has_qp ? w.head_weights : span_empty();
    ipa.pair_bias = layer_has_pb ? pb_sp : span_empty();
    ipa.z = desc->z;
    ipa.mask = has_mask ? desc->mask : span_empty();
    ipa.out_scalar = out_s;
    ipa.out_pts_local = out_pl;
    ipa.out_pts_norm = out_pn;
    ipa.out_pair = out_p;
    ipa.ws = ipa_ws;
    st = afm_metal_ipa_fwd_v2(encoder_obj, &ipa);
    if (st != AFM_METAL_OK) return st;

    /* 3. Concatenate [out_scalar, out_pts_local, out_pts_norm, out_pair]. */
    [enc setComputePipelineState:cat_pso];
    bind_span(enc, out_s, 0);
    bind_span_or_dummy(enc, dev, out_pl, 1);
    bind_span_or_dummy(enc, dev, out_pn, 2);
    bind_span(enc, out_p, 3);
    bind_span(enc, cat_sp, 4);
    [enc setBytes:&hp length:sizeof(hp) atIndex:5];
    const NSUInteger cat_groups = static_cast<NSUInteger>(std::min<uint64_t>(P.bn, 65535u));
    [enc dispatchThreadgroups:MTLSizeMake(cat_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    /* 4. W_o + b_o + residual -> two-pass FP32 LN. */
    const bool cur_is_sa = (cur_s.buffer == s_a.buffer && cur_s.offset == s_a.offset);
    const AfmMetalSpanV1 s_mid = cur_is_sa ? s_b : s_a;
    const AfmMetalSpanV1 s_dst = is_last ? desc->s_out : ((s_mid.buffer == s_a.buffer && s_mid.offset == s_a.offset) ? s_b : s_a);

    st = encode_gemm_f32(
        encoder_obj, M_bn, desc->C_s, static_cast<uint32_t>(P.c_out_ipa), false,
        cat_sp, w.w_o, w.b_o, cur_s, s_mid);
    if (st != AFM_METAL_OK) return st;
    st = encode_ln_f32(encoder_obj, M_bn, desc->C_s, ln_eps, s_mid, w.ipa_ln_g, w.ipa_ln_b, s_mid);
    if (st != AFM_METAL_OK) return st;

    /* 5. 3-layer ReLU Transition MLP + residual -> two-pass FP32 LN. */
    st = encode_gemm_f32(encoder_obj, M_bn, P.c_t, desc->C_s, /*act_relu=*/true, s_mid, w.trans_w1, w.trans_b1, span_empty(), h1_sp);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_f32(encoder_obj, M_bn, P.c_t, P.c_t, /*act_relu=*/true, h1_sp, w.trans_w2, w.trans_b2, span_empty(), h2_sp);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_f32(encoder_obj, M_bn, desc->C_s, P.c_t, /*act_relu=*/false, h2_sp, w.trans_w3, w.trans_b3, s_mid, s_dst);
    if (st != AFM_METAL_OK) return st;
    st = encode_ln_f32(encoder_obj, M_bn, desc->C_s, ln_eps, s_dst, w.trans_ln_g, w.trans_ln_b, s_dst);
    if (st != AFM_METAL_OK) return st;

    /* 6. BackboneUpdate quaternion (1, b, c, d) -> R_new = R @ R_d, t_new = R @ t_d + t. */
    st = encode_gemm_f32(encoder_obj, M_bn, 6u, desc->C_s, false, s_dst, w.w_bb, w.b_bb, span_empty(), bb_sp);
    if (st != AFM_METAL_OK) return st;

    const AfmMetalSpanV1 dst_r = is_last ? desc->rot_out : nxt_r;
    const AfmMetalSpanV1 dst_t = is_last ? desc->trans_out : nxt_t;
    const AfmMetalSpanV1 tr_r_it = write_traj ? span_slice(desc->traj_rot, uint64_t(it) * P.rot_bytes, P.rot_bytes) : span_empty();
    const AfmMetalSpanV1 tr_t_it = write_traj ? span_slice(desc->traj_trans, uint64_t(it) * P.tr_bytes, P.tr_bytes) : span_empty();

    [enc setComputePipelineState:bb_pso];
    bind_span(enc, bb_sp, 0);
    bind_span(enc, cur_r, 1);
    bind_span(enc, cur_t, 2);
    bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 3);
    bind_span(enc, dst_r, 4);
    bind_span(enc, dst_t, 5);
    bind_span_or_dummy(enc, dev, tr_r_it, 6);
    bind_span_or_dummy(enc, dev, tr_t_it, 7);
    [enc setBytes:&hp length:sizeof(hp) atIndex:8];
    dispatch_1d_grid_stride(enc, bb_pso, P.bn);

    cur_s = s_dst;
    const bool cur_r_is_ra = (cur_r.buffer == r_a.buffer && cur_r.offset == r_a.offset);
    cur_r = dst_r;
    cur_t = dst_t;
    nxt_r = cur_r_is_ra ? r_a : r_b;
    nxt_t = cur_r_is_ra ? t_a : t_b;
  }

  return AFM_METAL_OK;
}

}  /* extern "C" */
