/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Self-contained native Apple Silicon Metal Wave 3B engine:
 *   - afm_metal_adaln_v1             (fused or preprojected AdaLN, exact 2-pass FP32 LN)
 *   - afm_metal_cond_trans_v1        (AF3/Boltz2/BoltzGen/Protenix/OF3 ConditionedTransitionBlock)
 *   - afm_metal_atom_window_attn_v1  (block-local W_q x W_k + sliding-window SWA; M4 + SG)
 *   - afm_metal_diff_transformer_v1  (single-encoder N-block DiffusionTransformer; z or hoisted bias)
 *   - afm_metal_horn_align_v1        (strict IEEE-FP32 Horn 4x4 quaternion Jacobi, det(R)==+1)
 *   - afm_metal_edm_step_v1          (strict IEEE-FP32 ThreeFry4x32-10 + Box-Muller + EDM step)
 *
 * Architectural invariants:
 *   - Uses its own std::shared_mutex and per-device M4/SG MTLLibrary & PSO caches
 *     via afm_metal_caps.h (zero private dependencies on afm_metal_core.mm).
 *   - Compiles afm_diffusion_atom_sg.metal with MSL 3.1 + safe_math=true
 *     (MTLMathModeSafe / IEEE-FP32) for Horn Jacobi, ThreeFry/EDM, AdaLN, and fallback attn.
 *   - Reuses exported C-ABI ops from afm_metal_v1.h (afm_metal_gemm_v1,
 *     afm_metal_single_apb_fwd_v1, afm_metal_layernorm_v1).
 *   - Encodes directly onto caller-borrowed id<MTLComputeCommandEncoder> and
 *     NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_caps.h"
#include "../afm_metal_diffusion_v1.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cctype>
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

constexpr uint64_t kWorkspaceAlign = 256u;

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

static inline void maybe_concurrent_barrier_void(void* enc) {
  maybe_concurrent_barrier((__bridge id<MTLComputeCommandEncoder>)enc);
}

/* ------------------------------------------------------------------------- */
/* GPU parameter structs (byte-exact with afm_diffusion_atom_{m4,sg}.metal)  */
/* ------------------------------------------------------------------------- */
struct alignas(16) AfmAdaLnEpParamsGpu {
  uint32_t M;
  uint32_t C;
  uint32_t flags;
  float    eps;
};
static_assert(sizeof(AfmAdaLnEpParamsGpu) == 16u, "AfmAdaLnEpParamsGpu must be 16 bytes");

struct alignas(16) AfmDiffElemParamsGpu {
  uint64_t total;
  uint32_t flags;
  uint32_t pad0;
};
static_assert(sizeof(AfmDiffElemParamsGpu) == 16u, "AfmDiffElemParamsGpu must be 16 bytes");

struct alignas(16) AfmAtomWindowAttnParamsGpu {
  uint32_t B;
  uint32_t N_win;
  uint32_t W_q;
  uint32_t W_k;
  uint32_t window_radius;
  uint32_t H;
  uint32_t D;
  uint32_t flags;
  float    scale;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AfmAtomWindowAttnParamsGpu) == 48u,
              "AfmAtomWindowAttnParamsGpu must be 48 bytes");

struct alignas(16) AfmHornAlignParamsGpu {
  uint32_t B;
  uint32_t N;
  uint32_t flags;
  uint32_t pad0;
};
static_assert(sizeof(AfmHornAlignParamsGpu) == 16u, "AfmHornAlignParamsGpu must be 16 bytes");

struct alignas(16) AfmEdmStepParamsGpu {
  uint32_t n_elems;
  uint32_t flags;
  uint32_t extra_flags;
  uint32_t step_idx;
  uint32_t seed_k0;
  uint32_t seed_k1;
  uint32_t rng_stream;
  uint32_t pad0;
  float    t;
  float    t_next;
  float    gamma0;
  float    gamma_min;
  float    noise_scale;
  float    step_scale;
  float    sigma_data;
  float    pad1;
};
static_assert(sizeof(AfmEdmStepParamsGpu) == 64u, "AfmEdmStepParamsGpu must be 64 bytes");

/* ------------------------------------------------------------------------- */
/* Self-contained per-device shader/PSO cache (own std::shared_mutex)        */
/* ------------------------------------------------------------------------- */
struct DiffDeviceCache {
  id<MTLDevice> dev = nil;
  id<MTLBuffer> dummy_zero = nil;
  id<MTLLibrary> sg_lib = nil;
  NSString* sg_key = nil;
  std::string sg_kdir;
  bool sg_attempted = false;
  id<MTLLibrary> m4_lib = nil;
  NSString* m4_key = nil;
  std::string m4_kdir;
  bool m4_attempted = false;
  AfmMetalDeviceCapsV1 caps{};
  bool caps_queried = false;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
};

struct DiffRuntimeState {
  std::shared_mutex mu;
  std::unordered_map<uint64_t, DiffDeviceCache> devices;
};

DiffRuntimeState& diff_state() {
  static DiffRuntimeState* s = new DiffRuntimeState();
  return *s;
}

thread_local std::string g_last_diff_error;

void clear_error() {
  g_last_diff_error.clear();
}

void set_error(const std::string& msg) {
  g_last_diff_error = msg;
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

bool env_msl4_disabled() {
  const char* raw = std::getenv("AFM_METAL_DISABLE_MSL4");
  if (raw == nullptr || raw[0] == '\0') return false;
  while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
  std::string val;
  while (*raw != '\0' && !std::isspace(static_cast<unsigned char>(*raw))) {
    val.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*raw))));
    ++raw;
  }
  return val == "1" || val == "true" || val == "yes" || val == "on";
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
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_horn_align_v1), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    const size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) {
      return p.substr(0, slash) + "/kernels";
    }
  }
  return std::string();
}

DiffDeviceCache& get_device_cache_locked(id<MTLDevice> dev) {
  const uint64_t key = device_key(dev);
  DiffDeviceCache& c = diff_state().devices[key];
  if (c.dev != dev) {
    c = DiffDeviceCache{};
    c.dev = dev;
  }
  return c;
}

id<MTLBuffer> get_dummy_zero_buf(id<MTLDevice> dev) {
  const uint64_t key = device_key(dev);
  {
    std::shared_lock<std::shared_mutex> rl(diff_state().mu);
    auto it = diff_state().devices.find(key);
    if (it != diff_state().devices.end() && it->second.dev == dev &&
        it->second.dummy_zero != nil) {
      return it->second.dummy_zero;
    }
  }
  std::unique_lock<std::shared_mutex> wl(diff_state().mu);
  DiffDeviceCache& c = get_device_cache_locked(dev);
  if (c.dummy_zero == nil) {
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (buf != nil) {
      std::memset(buf.contents, 0, 256);
      c.dummy_zero = buf;
    }
  }
  return c.dummy_zero;
}

id<MTLLibrary> load_kernel_file_lib(
    id<MTLDevice> dev,
    const std::string& kdir,
    const char* filename,
    uint32_t major,
    uint32_t minor,
    bool safe_math,
    NSString* __strong *out_key,
    NSString* __strong *out_err) {
  if (kdir.empty()) {
    if (out_err != nullptr) *out_err = @"kernels directory not resolved";
    return nil;
  }
  @autoreleasepool {
    const std::string path = kdir + "/" + filename;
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
    id<MTLLibrary> lib = afm_metal_compile_library_v1(
        dev, src, major, minor, safe_math, nil, out_err);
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
    std::shared_lock<std::shared_mutex> rl(diff_state().mu);
    auto dit = diff_state().devices.find(dkey);
    if (dit != diff_state().devices.end() && dit->second.dev == dev) {
      auto pit = dit->second.psos.find(map_key);
      if (pit != dit->second.psos.end()) return pit->second;
    }
  }

  id<MTLLibrary> lib = nil;
  NSString* key = nil;
  NSString* load_err = nil;
  {
    std::unique_lock<std::shared_mutex> wl(diff_state().mu);
    DiffDeviceCache& c = get_device_cache_locked(dev);
    auto pit = c.psos.find(map_key);
    if (pit != c.psos.end()) return pit->second;
    if (!c.sg_attempted || c.sg_kdir != kdir) {
      c.sg_attempted = true;
      c.sg_kdir = kdir;
      c.sg_lib = load_kernel_file_lib(
          dev, kdir, "afm_diffusion_atom_sg.metal",
          /*major=*/3u, /*minor=*/1u, /*safe_math=*/true, &c.sg_key, &load_err);
    }
    lib = c.sg_lib;
    key = c.sg_key;
  }
  if (lib == nil) {
    set_error_ns("Failed to compile afm_diffusion_atom_sg.metal", load_err);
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

  std::unique_lock<std::shared_mutex> wl(diff_state().mu);
  DiffDeviceCache& c = get_device_cache_locked(dev);
  auto [it, inserted] = c.psos.emplace(map_key, pso);
  return inserted ? pso : it->second;
}

id<MTLComputePipelineState> try_get_m4_pso(
    id<MTLDevice> dev,
    uint32_t dtype,
    const std::string& fn_name) {
  if ((dtype != AFM_METAL_DTYPE_BF16 && dtype != AFM_METAL_DTYPE_FP16) ||
      env_msl4_disabled()) {
    return nil;
  }
  const std::string kdir = resolve_kernels_dir();
  if (kdir.empty()) return nil;
  const std::string map_key = "m4:" + kdir + ":" + fn_name;
  const uint64_t dkey = device_key(dev);

  bool need_caps = false;
  bool caps_ok = false;
  {
    std::shared_lock<std::shared_mutex> rl(diff_state().mu);
    auto dit = diff_state().devices.find(dkey);
    if (dit != diff_state().devices.end() && dit->second.dev == dev) {
      auto pit = dit->second.psos.find(map_key);
      if (pit != dit->second.psos.end()) return pit->second;
      need_caps = !dit->second.caps_queried;
      if (!need_caps) {
        caps_ok = (dtype == AFM_METAL_DTYPE_BF16)
            ? (dit->second.caps.supports_mpp_matmul2d_bf16 != 0u)
            : (dit->second.caps.supports_mpp_matmul2d_f16 != 0u);
      }
    } else {
      need_caps = true;
    }
  }

  if (need_caps) {
    AfmMetalDeviceCapsV1 caps{};
    caps.struct_size = sizeof(caps);
    const int rc = afm_metal_query_device_caps_v1((__bridge void*)dev, &caps);
    std::unique_lock<std::shared_mutex> wl(diff_state().mu);
    DiffDeviceCache& c = get_device_cache_locked(dev);
    c.caps = caps;
    c.caps_queried = (rc == 0);
    caps_ok = c.caps_queried && ((dtype == AFM_METAL_DTYPE_BF16)
        ? (caps.supports_mpp_matmul2d_bf16 != 0u)
        : (caps.supports_mpp_matmul2d_f16 != 0u));
  }
  if (!caps_ok) return nil;

  id<MTLLibrary> lib = nil;
  NSString* key = nil;
  NSString* load_err = nil;
  {
    std::unique_lock<std::shared_mutex> wl(diff_state().mu);
    DiffDeviceCache& c = get_device_cache_locked(dev);
    auto pit = c.psos.find(map_key);
    if (pit != c.psos.end()) return pit->second;
    if (!c.m4_attempted || c.m4_kdir != kdir) {
      c.m4_attempted = true;
      c.m4_kdir = kdir;
      c.m4_lib = load_kernel_file_lib(
          dev, kdir, "afm_diffusion_atom_m4.metal",
          /*major=*/4u, /*minor=*/0u, /*safe_math=*/true, &c.m4_key, &load_err);
    }
    lib = c.m4_lib;
    key = c.m4_key;
  }
  if (lib == nil) return nil;

  NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSString* pso_err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lib, ns_name, (key != nil) ? key : @"", &pso_err);
  if (pso == nil || pso.maxTotalThreadsPerThreadgroup < 128u) return nil;

  std::unique_lock<std::shared_mutex> wl(diff_state().mu);
  DiffDeviceCache& c = get_device_cache_locked(dev);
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

bool checked_mul4_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t& out) {
  uint64_t abc = 0u;
  return checked_mul3_u64(a, b, c, abc) && checked_mul_u64(abc, d, out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool checked_align_up_256(uint64_t n, uint64_t& out) {
  const uint64_t rem = n & (kWorkspaceAlign - 1u);
  if (rem == 0u) {
    out = n;
    return true;
  }
  return checked_add_u64(n, kWorkspaceAlign - rem, out);
}

uint64_t diff_dtype_elem_bytes(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return 4u;
    case AFM_METAL_DTYPE_FP16: return 2u;
    case AFM_METAL_DTYPE_BF16: return 2u;
    default: return 0u;
  }
}

const char* diff_dtype_suffix(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return "f32";
    case AFM_METAL_DTYPE_FP16: return "f16";
    case AFM_METAL_DTYPE_BF16: return "bf16";
    default: return nullptr;
  }
}

AfmMetalSpanV1 span_empty() {
  return AfmMetalSpanV1{nullptr, 0u, 0u};
}

AfmMetalSpanV1 span_slice(const AfmMetalSpanV1& arena, uint64_t rel_off, uint64_t bytes) {
  return AfmMetalSpanV1{arena.buffer, arena.offset + rel_off, bytes};
}

bool span_exact_same(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
  return a.buffer != nullptr && a.buffer == b.buffer && a.offset == b.offset;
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

bool spans_partial_overlap(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
  return spans_overlap(a, b) && !span_exact_same(a, b);
}

bool valid_span(const AfmMetalSpanV1& s, uint64_t need_bytes, uint64_t align_bytes, const char* name) {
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
    set_error("Workspace span smaller than required scratch bytes");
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

AfmMetalStatusV1 encode_ln_op(
    void* enc,
    uint32_t dtype,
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
  d.dtype = dtype;
  d.flags = (beta.buffer != nullptr) ? AFM_METAL_LN_FLAG_HAS_BIAS : 0u;
  d.eps = (eps > 0.0f) ? eps : 1e-5f;
  d.x = x;
  d.gamma = gamma;
  d.beta = (beta.buffer != nullptr) ? beta : span_empty();
  d.out = out;
  const AfmMetalStatusV1 st = afm_metal_layernorm_v1(enc, &d);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 encode_gemm_op(
    void* enc,
    uint32_t dtype,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float eps,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& w,
    const AfmMetalSpanV1& bias,
    const AfmMetalSpanV1& out) {
  const bool has_bias = (bias.buffer != nullptr);
  AfmMetalGemmDescV1 g{};
  g.struct_bytes = sizeof(g);
  g.version = AFM_METAL_VERSION;
  g.dtype = dtype;
  g.flags = has_bias ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u;
  g.M = M;
  g.N = N;
  g.K = K;
  g.eps = (eps > 0.0f) ? eps : 1e-5f;
  g.alpha = 1.0f;
  g.x = x;
  g.w = w;
  g.bias = has_bias ? bias : span_empty();
  g.out = out;
  const AfmMetalStatusV1 st = afm_metal_gemm_v1(enc, &g);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 encode_adaln_epilogue(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    uint32_t M,
    uint32_t C,
    bool scale_sigmoid,
    float eps,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& scale,
    const AfmMetalSpanV1& shift,
    const AfmMetalSpanV1& out) {
  AfmAdaLnEpParamsGpu p{};
  p.M = M;
  p.C = C;
  p.flags = scale_sigmoid ? 1u : 0u;
  p.eps = (eps > 0.0f) ? eps : 1e-5f;
  const NSUInteger groups = static_cast<NSUInteger>(std::min<uint32_t>(M, 65535u));
  [enc setComputePipelineState:pso];
  bind_span(enc, x, 0);
  bind_span(enc, scale, 1);
  bind_span(enc, shift, 2);
  bind_span(enc, out, 3);
  [enc setBytes:&p length:sizeof(p) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 encode_swiglu_mul(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    uint64_t total_elems,
    const AfmMetalSpanV1& gate_inout,
    const AfmMetalSpanV1& val) {
  AfmDiffElemParamsGpu p{};
  p.total = total_elems;
  p.flags = 0u;
  [enc setComputePipelineState:pso];
  bind_span(enc, gate_inout, 0);
  bind_span(enc, val, 1);
  [enc setBytes:&p length:sizeof(p) atIndex:2];
  dispatch_1d_grid_stride(enc, pso, total_elems);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 encode_gated_res(
    id<MTLComputeCommandEncoder> enc,
    id<MTLDevice> dev,
    id<MTLComputePipelineState> pso,
    uint64_t total_elems,
    bool add_res,
    const AfmMetalSpanV1& res,
    const AfmMetalSpanV1& gate,
    const AfmMetalSpanV1& proj,
    const AfmMetalSpanV1& out) {
  AfmDiffElemParamsGpu p{};
  p.total = total_elems;
  p.flags = add_res ? 1u : 0u;
  [enc setComputePipelineState:pso];
  bind_span_or_dummy(enc, dev, add_res ? res : span_empty(), 0);
  bind_span(enc, gate, 1);
  bind_span(enc, proj, 2);
  bind_span(enc, out, 3);
  [enc setBytes:&p length:sizeof(p) atIndex:4];
  dispatch_1d_grid_stride(enc, pso, total_elems);
  return AFM_METAL_OK;
}

/* ------------------------------------------------------------------------- */
/* Workspace planning helpers (pure CPU, zero Metal device access)           */
/* ------------------------------------------------------------------------- */
struct AdaLnPlan {
  uint64_t eb = 0u;
  uint64_t mc_bytes = 0u;
  uint64_t mcs_bytes = 0u;
  uint64_t s_norm_off = 0u;
  uint64_t scale_off = 0u;
  uint64_t shift_off = 0u;
  uint64_t total_bytes = 0u;
  bool preprojected = false;
  bool has_s_ln = false;
};

bool build_adaln_plan(const AfmMetalAdaLnDescV1* desc, AdaLnPlan& plan) {
  plan = AdaLnPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalAdaLnDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_ADALN_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = diff_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->M == 0u || desc->C == 0u ||
      !std::isfinite(desc->eps_x) || !std::isfinite(desc->eps_s)) {
    return false;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  if (uint64_t(desc->M) > max_i32 || uint64_t(desc->C) > max_i32 ||
      uint64_t(desc->C_s) > max_i32) {
    return false;
  }
  const bool preproj = (desc->flags & AFM_METAL_ADALN_FLAG_PREPROJECTED) != 0u;
  const bool has_s_ln = (desc->flags & AFM_METAL_ADALN_FLAG_HAS_S_LN) != 0u;
  const bool has_s_ln_b = (desc->flags & AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS) != 0u;
  if (has_s_ln_b && !has_s_ln) return false;
  if (preproj) {
    if (has_s_ln || (desc->flags & (AFM_METAL_ADALN_FLAG_HAS_B_S | AFM_METAL_ADALN_FLAG_HAS_B_B)) != 0u) {
      return false;
    }
    plan.eb = eb;
    plan.preprojected = true;
    plan.total_bytes = 0u;
    return checked_mul3_u64(desc->M, desc->C, eb, plan.mc_bytes);
  }
  if (desc->C_s == 0u) return false;
  uint64_t mc_aln = 0u, mcs_aln = 0u;
  if (!checked_mul3_u64(desc->M, desc->C, eb, plan.mc_bytes) ||
      !checked_mul3_u64(desc->M, desc->C_s, eb, plan.mcs_bytes) ||
      !checked_align_up_256(plan.mc_bytes, mc_aln) ||
      !checked_align_up_256(has_s_ln ? plan.mcs_bytes : 0u, mcs_aln)) {
    return false;
  }
  plan.eb = eb;
  plan.has_s_ln = has_s_ln;
  plan.s_norm_off = 0u;
  plan.scale_off = mcs_aln;
  if (!checked_add_u64(plan.scale_off, mc_aln, plan.shift_off) ||
      !checked_add_u64(plan.shift_off, mc_aln, plan.total_bytes)) {
    return false;
  }
  return true;
}

struct CondTransPlan {
  uint64_t eb = 0u;
  uint64_t mc_bytes = 0u;
  uint64_t mcs_bytes = 0u;
  uint64_t mh_bytes = 0u;
  uint64_t mc_aln = 0u;
  uint64_t mcs_aln = 0u;
  uint64_t mh_aln = 0u;
  uint64_t a_adaln_off = 0u;
  uint64_t s_norm_off = 0u;
  uint64_t scale_off = 0u;
  uint64_t shift_off = 0u;
  uint64_t h_gate_off = 0u;
  uint64_t h_val_off = 0u;
  uint64_t out_proj_off = 0u;
  uint64_t out_gate_off = 0u;
  uint64_t total_bytes = 0u;
  bool has_s_ln = false;
};

bool build_cond_trans_plan(
    uint32_t dtype, uint32_t M, uint32_t C, uint32_t C_s, uint32_t H,
    bool has_s_ln, CondTransPlan& plan) {
  plan = CondTransPlan{};
  const uint64_t eb = diff_dtype_elem_bytes(dtype);
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  if (eb == 0u || M == 0u || C == 0u || C_s == 0u || H == 0u ||
      uint64_t(M) > max_i32 || uint64_t(C) > max_i32 ||
      uint64_t(C_s) > max_i32 || uint64_t(H) > max_i32) {
    return false;
  }
  if (!checked_mul3_u64(M, C, eb, plan.mc_bytes) ||
      !checked_mul3_u64(M, C_s, eb, plan.mcs_bytes) ||
      !checked_mul3_u64(M, H, eb, plan.mh_bytes) ||
      !checked_align_up_256(plan.mc_bytes, plan.mc_aln) ||
      !checked_align_up_256(has_s_ln ? plan.mcs_bytes : 0u, plan.mcs_aln) ||
      !checked_align_up_256(plan.mh_bytes, plan.mh_aln)) {
    return false;
  }
  plan.eb = eb;
  plan.has_s_ln = has_s_ln;

  /* Phase 1: a_adaln [0], s_norm [mc], scale [mc+mcs], shift [2*mc+mcs] */
  plan.a_adaln_off = 0u;
  plan.s_norm_off = plan.mc_aln;
  uint64_t p1 = 0u;
  if (!checked_add_u64(plan.s_norm_off, plan.mcs_aln, plan.scale_off) ||
      !checked_add_u64(plan.scale_off, plan.mc_aln, plan.shift_off) ||
      !checked_add_u64(plan.shift_off, plan.mc_aln, p1)) {
    return false;
  }

  /* Phase 2: a_adaln [0], h_gate [mc], h_val [mc+mh] */
  plan.h_gate_off = plan.mc_aln;
  uint64_t p2 = 0u;
  if (!checked_add_u64(plan.h_gate_off, plan.mh_aln, plan.h_val_off) ||
      !checked_add_u64(plan.h_val_off, plan.mh_aln, p2)) {
    return false;
  }

  /* Phase 3: h_gate [mc], out_proj [mc+mh], out_gate [2*mc+mh] */
  plan.out_proj_off = plan.h_val_off;
  uint64_t p3 = 0u;
  if (!checked_add_u64(plan.out_proj_off, plan.mc_aln, plan.out_gate_off) ||
      !checked_add_u64(plan.out_gate_off, plan.mc_aln, p3)) {
    return false;
  }

  const uint64_t peak = std::max(p1, std::max(p2, p3));
  return checked_align_up_256(peak, plan.total_bytes);
}

bool validate_atom_window_desc(const AfmMetalAtomWindowAttnDescV1* desc) {
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalAtomWindowAttnDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_AWATTN_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  if (diff_dtype_elem_bytes(desc->dtype) == 0u ||
      !std::isfinite(desc->scale) ||
      desc->B == 0u || desc->H == 0u || desc->H > 32u ||
      desc->D == 0u || desc->D > 128u) {
    return false;
  }
  const bool is_swa = (desc->flags & AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW) != 0u;
  if (is_swa) {
    if (desc->L == 0u) return false;
  } else {
    if (desc->N_win == 0u ||
        desc->W_q == 0u || desc->W_q > 64u ||
        desc->W_k == 0u || desc->W_k > 256u) {
      return false;
    }
  }
  return true;
}

struct DiffTransformerPlan {
  uint64_t eb = 0u;
  uint32_t M = 0u;
  uint32_t HD = 0u;
  uint64_t mc_a_bytes = 0u;
  uint64_t mc_s_bytes = 0u;
  uint64_t mhd_bytes = 0u;
  uint64_t m_z_bytes = 0u;
  uint64_t m_pb_bytes = 0u;
  uint64_t blk_bias_bytes = 0u;
  uint64_t a_adaln_off = 0u;
  uint64_t s_norm_off = 0u;
  uint64_t scale_off = 0u;
  uint64_t shift_off = 0u;
  uint64_t o_proj_off = 0u;
  uint64_t o_gate_off = 0u;
  uint64_t q_off = 0u;
  uint64_t k_off = 0u;
  uint64_t v_off = 0u;
  uint64_t g_off = 0u;
  uint64_t attn_out_off = 0u;
  uint64_t z_ln_off = 0u;
  uint64_t pair_bias_off = 0u;
  uint64_t ctrans_bytes = 0u;
  uint64_t total_bytes = 0u;
  bool has_z = false;
  bool has_hoisted = false;
  bool bias_bhll = false;
  bool has_seq_mask = false;
};

bool build_diff_transformer_plan(
    const AfmMetalDiffTransformerDescV1* desc,
    DiffTransformerPlan& plan) {
  plan = DiffTransformerPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalDiffTransformerDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_DTRANS_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = diff_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->L == 0u ||
      desc->C_a == 0u || desc->C_s == 0u ||
      desc->H == 0u || desc->H > 32u ||
      desc->D == 0u || desc->D > 128u ||
      desc->H_ff == 0u || desc->n_blocks == 0u ||
      !std::isfinite(desc->eps_a) || !std::isfinite(desc->eps_s) ||
      !std::isfinite(desc->scale)) {
    return false;
  }
  const bool has_z = (desc->flags & AFM_METAL_DTRANS_FLAG_HAS_Z) != 0u;
  const bool has_hoisted = (desc->flags & AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS) != 0u;
  const bool bias_bhll = (desc->flags & AFM_METAL_DTRANS_FLAG_BIAS_BHLL) != 0u;
  const bool has_seq_mask = (desc->flags & AFM_METAL_DTRANS_FLAG_HAS_SEQ_MASK) != 0u;
  if (has_z && has_hoisted) return false;
  if (bias_bhll && !has_hoisted) return false;
  if (has_z && desc->C_z == 0u) return false;

  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t m_u64 = 0u, hd_u64 = 0u, ll_u64 = 0u, m_pair = 0u;
  if (!checked_mul_u64(desc->B, desc->L, m_u64) ||
      !checked_mul_u64(desc->H, desc->D, hd_u64) ||
      !checked_mul_u64(desc->L, desc->L, ll_u64) ||
      !checked_mul_u64(desc->B, ll_u64, m_pair) ||
      m_u64 > max_i32 || hd_u64 > max_i32 ||
      uint64_t(desc->C_a) > max_i32 || uint64_t(desc->C_s) > max_i32 ||
      uint64_t(desc->H_ff) > max_i32 ||
      (has_z && (m_pair > max_i32 || uint64_t(desc->C_z) > max_i32))) {
    return false;
  }

  uint64_t mc_a_aln = 0u, mc_s_aln = 0u, mhd_aln = 0u, m_z_aln = 0u, m_pb_aln = 0u;
  if (!checked_mul3_u64(m_u64, desc->C_a, eb, plan.mc_a_bytes) ||
      !checked_mul3_u64(m_u64, desc->C_s, eb, plan.mc_s_bytes) ||
      !checked_mul3_u64(m_u64, hd_u64, eb, plan.mhd_bytes) ||
      !checked_align_up_256(plan.mc_a_bytes, mc_a_aln) ||
      !checked_align_up_256(plan.mc_s_bytes, mc_s_aln) ||
      !checked_align_up_256(plan.mhd_bytes, mhd_aln)) {
    return false;
  }
  if (has_z) {
    if (!checked_mul3_u64(m_pair, desc->C_z, eb, plan.m_z_bytes) ||
        !checked_mul3_u64(m_pair, desc->H, eb, plan.m_pb_bytes) ||
        !checked_align_up_256(plan.m_z_bytes, m_z_aln) ||
        !checked_align_up_256(plan.m_pb_bytes, m_pb_aln)) {
      return false;
    }
  }
  if (has_hoisted) {
    if (!checked_mul3_u64(ll_u64, desc->H, eb, plan.blk_bias_bytes)) {
      return false;
    }
  }

  /* Phase 1 (Attn AdaLN): a_adaln[0], s_norm[mc_a], scale[mc_a+mc_s], shift[2*mc_a+mc_s] */
  plan.a_adaln_off = 0u;
  plan.s_norm_off = mc_a_aln;
  uint64_t p1 = 0u;
  if (!checked_add_u64(plan.s_norm_off, mc_s_aln, plan.scale_off) ||
      !checked_add_u64(plan.scale_off, mc_a_aln, plan.shift_off) ||
      !checked_add_u64(plan.shift_off, mc_a_aln, p1)) {
    return false;
  }

  /* Phase 2 & 3 (Attn QKVGO + Single APB + gated residual):
   *   [0, mc_a):                a_adaln (Phase 2) -> o_proj (Phase 3)
   *   [mc_a, 2*mc_a):           o_gate (computed in Phase 3, disjoint from attn_out!)
   *   [2*mc_a, 2*mc_a+4*mhd):   q, k, v, g
   *   [2*mc_a+4*mhd, +mhd):     attn_out (preserved across Phase 3 o_proj & o_gate!)
   *   optional z_ln, pair_bias after attn_out. */
  plan.o_proj_off = 0u;
  plan.o_gate_off = mc_a_aln;
  uint64_t cur = 0u;
  if (!checked_add_u64(mc_a_aln, mc_a_aln, plan.q_off) ||
      !checked_add_u64(plan.q_off, mhd_aln, plan.k_off) ||
      !checked_add_u64(plan.k_off, mhd_aln, plan.v_off) ||
      !checked_add_u64(plan.v_off, mhd_aln, plan.g_off) ||
      !checked_add_u64(plan.g_off, mhd_aln, plan.attn_out_off) ||
      !checked_add_u64(plan.attn_out_off, mhd_aln, cur)) {
    return false;
  }
  if (has_z) {
    plan.z_ln_off = cur;
    if (!checked_add_u64(cur, m_z_aln, plan.pair_bias_off) ||
        !checked_add_u64(plan.pair_bias_off, m_pb_aln, cur)) {
      return false;
    }
  }
  const uint64_t p23 = cur;

  /* Phase 4 (ConditionedTransitionBlock) */
  CondTransPlan ct_plan{};
  if (!build_cond_trans_plan(
          desc->dtype, static_cast<uint32_t>(m_u64),
          desc->C_a, desc->C_s, desc->H_ff, /*has_s_ln=*/true, ct_plan)) {
    return false;
  }
  plan.ctrans_bytes = ct_plan.total_bytes;

  const uint64_t peak = std::max(p1, std::max(p23, plan.ctrans_bytes));
  if (!checked_align_up_256(peak, plan.total_bytes)) return false;

  plan.eb = eb;
  plan.M = static_cast<uint32_t>(m_u64);
  plan.HD = static_cast<uint32_t>(hd_u64);
  plan.has_z = has_z;
  plan.has_hoisted = has_hoisted;
  plan.bias_bhll = bias_bhll;
  plan.has_seq_mask = has_seq_mask;
  return true;
}

AfmMetalStatusV1 encode_cond_trans_internal(
    void* encoder_obj,
    id<MTLComputeCommandEncoder> enc,
    id<MTLDevice> dev,
    id<MTLComputePipelineState> adaln_pso,
    id<MTLComputePipelineState> swiglu_pso,
    id<MTLComputePipelineState> gres_pso,
    uint32_t dtype,
    const CondTransPlan& plan,
    bool add_res,
    float eps_a,
    float eps_s,
    const AfmMetalSpanV1& a,
    const AfmMetalSpanV1& s_cond,
    const AfmMetalSpanV1& s_ln_g,
    const AfmMetalSpanV1& s_ln_b,
    const AfmMetalSpanV1& w_s,
    const AfmMetalSpanV1& b_s,
    const AfmMetalSpanV1& w_b,
    const AfmMetalSpanV1& b_b,
    const AfmMetalSpanV1& w_gate,
    const AfmMetalSpanV1& w_val,
    const AfmMetalSpanV1& w_down,
    const AfmMetalSpanV1& b_down,
    const AfmMetalSpanV1& w_out_gate,
    const AfmMetalSpanV1& b_out_gate,
    const AfmMetalSpanV1& out,
    const AfmMetalSpanV1& arena,
    uint32_t M,
    uint32_t C,
    uint32_t C_s,
    uint32_t H) {
  const AfmMetalSpanV1 a_adaln  = span_slice(arena, plan.a_adaln_off, plan.mc_bytes);
  const AfmMetalSpanV1 scale    = span_slice(arena, plan.scale_off, plan.mc_bytes);
  const AfmMetalSpanV1 shift    = span_slice(arena, plan.shift_off, plan.mc_bytes);
  const AfmMetalSpanV1 h_gate   = span_slice(arena, plan.h_gate_off, plan.mh_bytes);
  const AfmMetalSpanV1 h_val    = span_slice(arena, plan.h_val_off, plan.mh_bytes);
  const AfmMetalSpanV1 out_proj = span_slice(arena, plan.out_proj_off, plan.mc_bytes);
  const AfmMetalSpanV1 out_gate = span_slice(arena, plan.out_gate_off, plan.mc_bytes);

  AfmMetalSpanV1 s_for_adaln = s_cond;
  if (s_ln_g.buffer != nullptr) {
    const AfmMetalSpanV1 s_norm = span_slice(arena, plan.s_norm_off, plan.mcs_bytes);
    AfmMetalStatusV1 st = encode_ln_op(
        encoder_obj, dtype, M, C_s, eps_s, s_cond, s_ln_g, s_ln_b, s_norm);
    if (st != AFM_METAL_OK) return st;
    s_for_adaln = s_norm;
  }

  AfmMetalStatusV1 st = encode_gemm_op(
      encoder_obj, dtype, M, C, C_s, eps_s, s_for_adaln, w_s, b_s, scale);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm_op(
      encoder_obj, dtype, M, C, C_s, eps_s, s_for_adaln, w_b, b_b, shift);
  if (st != AFM_METAL_OK) return st;
  st = encode_adaln_epilogue(
      enc, adaln_pso, M, C, /*scale_sigmoid=*/true, eps_a, a, scale, shift, a_adaln);
  if (st != AFM_METAL_OK) return st;

  st = encode_gemm_op(
      encoder_obj, dtype, M, H, C, eps_a, a_adaln, w_gate, span_empty(), h_gate);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm_op(
      encoder_obj, dtype, M, H, C, eps_a, a_adaln, w_val, span_empty(), h_val);
  if (st != AFM_METAL_OK) return st;

  const uint64_t mh_elems = uint64_t(M) * uint64_t(H);
  st = encode_swiglu_mul(enc, swiglu_pso, mh_elems, h_gate, h_val);
  if (st != AFM_METAL_OK) return st;

  st = encode_gemm_op(
      encoder_obj, dtype, M, C, H, eps_a, h_gate, w_down, b_down, out_proj);
  if (st != AFM_METAL_OK) return st;

  /* Output gate reads RAW s_cond (matching BoltzGen/AF3/Protenix/OF3). */
  st = encode_gemm_op(
      encoder_obj, dtype, M, C, C_s, eps_s, s_cond, w_out_gate, b_out_gate, out_gate);
  if (st != AFM_METAL_OK) return st;

  const uint64_t mc_elems = uint64_t(M) * uint64_t(C);
  return encode_gated_res(enc, dev, gres_pso, mc_elems, add_res, a, out_gate, out_proj, out);
}

}  // namespace

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points                                               */
/* ------------------------------------------------------------------------- */
extern "C" {

const char* afm_metal_diffusion_last_error_v1(void) {
  return g_last_diff_error.c_str();
}

uint64_t afm_metal_adaln_scratch_bytes_v1(const AfmMetalAdaLnDescV1* desc) {
  AdaLnPlan plan{};
  if (!build_adaln_plan(desc, plan)) return 0u;
  return plan.total_bytes;
}

AfmMetalStatusV1 afm_metal_adaln_v1(
    void* encoder_obj,
    const AfmMetalAdaLnDescV1* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr) {
    set_error("NULL encoder or descriptor in afm_metal_adaln_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  AdaLnPlan plan{};
  if (!build_adaln_plan(desc, plan)) {
    set_error("Invalid descriptor in afm_metal_adaln_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = diff_dtype_suffix(desc->dtype);
  if (sfx == nullptr) return AFM_METAL_ERR_UNSUPPORTED;

  const bool has_s_ln_b = (desc->flags & AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS) != 0u;
  const bool has_b_s = (desc->flags & AFM_METAL_ADALN_FLAG_HAS_B_S) != 0u;
  const bool has_b_b = (desc->flags & AFM_METAL_ADALN_FLAG_HAS_B_B) != 0u;
  const bool scale_sig = (desc->flags & AFM_METAL_ADALN_FLAG_SCALE_SIGMOID) != 0u;

  if (!valid_span(desc->x, plan.mc_bytes, plan.eb, "x") ||
      !valid_span(desc->out, plan.mc_bytes, plan.eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (spans_partial_overlap(desc->x, desc->out)) {
    set_error("Partial overlap between x and out in afm_metal_adaln_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const float eff_eps_x = (desc->eps_x > 0.0f) ? desc->eps_x : 1e-5f;
  const float eff_eps_s = (desc->eps_s > 0.0f) ? desc->eps_s : 1e-5f;

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) return AFM_METAL_ERR_NO_DEVICE;

  if (plan.preprojected) {
    if (!valid_span(desc->scale, plan.mc_bytes, plan.eb, "scale") ||
        !valid_span(desc->shift, plan.mc_bytes, plan.eb, "shift")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    if (spans_partial_overlap(desc->scale, desc->out) ||
        spans_partial_overlap(desc->shift, desc->out)) {
      set_error("Partial overlap between scale/shift and out in afm_metal_adaln_v1");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    id<MTLComputePipelineState> pso = get_sg_pso(dev, std::string("afm_diff_adaln_epilogue_sg_") + sfx);
    if (pso == nil) return AFM_METAL_ERR_COMPILE;
    return encode_adaln_epilogue(
        enc, pso, desc->M, desc->C, scale_sig, eff_eps_x,
        desc->x, desc->scale, desc->shift, desc->out);
  }

  uint64_t cs_f32 = 0u, w_bytes = 0u, c_bytes = 0u;
  if (!checked_mul_u64(desc->C_s, 4u, cs_f32) ||
      !checked_mul3_u64(desc->C, desc->C_s, plan.eb, w_bytes) ||
      !checked_mul_u64(desc->C, plan.eb, c_bytes)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!valid_span(desc->s_cond, plan.mcs_bytes, plan.eb, "s_cond") ||
      !valid_opt_span(desc->s_ln_g, plan.has_s_ln, cs_f32, 4u, "s_ln_g") ||
      !valid_opt_span(desc->s_ln_b, has_s_ln_b, cs_f32, 4u, "s_ln_b") ||
      !valid_span(desc->w_s, w_bytes, plan.eb, "w_s") ||
      !valid_opt_span(desc->b_s, has_b_s, c_bytes, plan.eb, "b_s") ||
      !valid_span(desc->w_b, w_bytes, plan.eb, "w_b") ||
      !valid_opt_span(desc->b_b, has_b_b, c_bytes, plan.eb, "b_b")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 st = acquire_aligned_arena(desc->scratch, plan.total_bytes, arena);
  if (st != AFM_METAL_OK) return st;

  if (spans_overlap(arena, desc->x) ||
      spans_overlap(arena, desc->s_cond) ||
      spans_overlap(arena, desc->out) ||
      spans_overlap(desc->s_cond, desc->out)) {
    set_error("Unsafe buffer overlap in afm_metal_adaln_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLComputePipelineState> pso = get_sg_pso(dev, std::string("afm_diff_adaln_epilogue_sg_") + sfx);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  AfmMetalSpanV1 s_in = desc->s_cond;
  if (plan.has_s_ln) {
    const AfmMetalSpanV1 s_norm = span_slice(arena, plan.s_norm_off, plan.mcs_bytes);
    st = encode_ln_op(
        encoder_obj, desc->dtype, desc->M, desc->C_s, eff_eps_s,
        desc->s_cond, desc->s_ln_g, has_s_ln_b ? desc->s_ln_b : span_empty(), s_norm);
    if (st != AFM_METAL_OK) return st;
    s_in = s_norm;
  }

  const AfmMetalSpanV1 scale_sp = span_slice(arena, plan.scale_off, plan.mc_bytes);
  const AfmMetalSpanV1 shift_sp = span_slice(arena, plan.shift_off, plan.mc_bytes);
  st = encode_gemm_op(
      encoder_obj, desc->dtype, desc->M, desc->C, desc->C_s, eff_eps_s,
      s_in, desc->w_s, has_b_s ? desc->b_s : span_empty(), scale_sp);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm_op(
      encoder_obj, desc->dtype, desc->M, desc->C, desc->C_s, eff_eps_s,
      s_in, desc->w_b, has_b_b ? desc->b_b : span_empty(), shift_sp);
  if (st != AFM_METAL_OK) return st;

  return encode_adaln_epilogue(
      enc, pso, desc->M, desc->C, /*scale_sigmoid=*/true, eff_eps_x,
      desc->x, scale_sp, shift_sp, desc->out);
}

uint64_t afm_metal_cond_trans_scratch_bytes_v1(const AfmMetalCondTransDescV1* desc) {
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalCondTransDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_CTRANS_FLAG_VALID_MASK) != 0u ||
      !std::isfinite(desc->eps_a) || !std::isfinite(desc->eps_s)) {
    return 0u;
  }
  const bool has_s_ln = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_S_LN) != 0u;
  const bool has_s_ln_b = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS) != 0u;
  if (has_s_ln_b && !has_s_ln) return 0u;
  CondTransPlan plan{};
  if (!build_cond_trans_plan(desc->dtype, desc->M, desc->C, desc->C_s, desc->H, has_s_ln, plan)) {
    return 0u;
  }
  return plan.total_bytes;
}

AfmMetalStatusV1 afm_metal_cond_trans_v1(
    void* encoder_obj,
    const AfmMetalCondTransDescV1* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalCondTransDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_CTRANS_FLAG_VALID_MASK) != 0u ||
      !std::isfinite(desc->eps_a) || !std::isfinite(desc->eps_s)) {
    set_error("Invalid descriptor in afm_metal_cond_trans_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool add_res = (desc->flags & AFM_METAL_CTRANS_FLAG_ADD_RESIDUAL) != 0u;
  const bool has_s_ln = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_S_LN) != 0u;
  const bool has_s_ln_b = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS) != 0u;
  const bool has_b_s = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_B_S) != 0u;
  const bool has_b_b = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_B_B) != 0u;
  const bool has_b_og = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_B_OUT_GATE) != 0u;
  const bool has_b_down = (desc->flags & AFM_METAL_CTRANS_FLAG_HAS_B_DOWN) != 0u;
  if (has_s_ln_b && !has_s_ln) {
    set_error("HAS_S_LN_BIAS requires HAS_S_LN in afm_metal_cond_trans_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  CondTransPlan plan{};
  if (!build_cond_trans_plan(desc->dtype, desc->M, desc->C, desc->C_s, desc->H, has_s_ln, plan)) {
    set_error("Unsupported dtype or shape in afm_metal_cond_trans_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const char* sfx = diff_dtype_suffix(desc->dtype);
  uint64_t cs_f32 = 0u, c_bytes = 0u, w_cs = 0u, w_hc = 0u;
  if (!checked_mul_u64(desc->C_s, 4u, cs_f32) ||
      !checked_mul_u64(desc->C, plan.eb, c_bytes) ||
      !checked_mul3_u64(desc->C, desc->C_s, plan.eb, w_cs) ||
      !checked_mul3_u64(desc->H, desc->C, plan.eb, w_hc)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!valid_span(desc->a, plan.mc_bytes, plan.eb, "a") ||
      !valid_span(desc->s_cond, plan.mcs_bytes, plan.eb, "s_cond") ||
      !valid_opt_span(desc->s_ln_g, has_s_ln, cs_f32, 4u, "s_ln_g") ||
      !valid_opt_span(desc->s_ln_b, has_s_ln_b, cs_f32, 4u, "s_ln_b") ||
      !valid_span(desc->w_s, w_cs, plan.eb, "w_s") ||
      !valid_opt_span(desc->b_s, has_b_s, c_bytes, plan.eb, "b_s") ||
      !valid_span(desc->w_b, w_cs, plan.eb, "w_b") ||
      !valid_opt_span(desc->b_b, has_b_b, c_bytes, plan.eb, "b_b") ||
      !valid_span(desc->w_gate, w_hc, plan.eb, "w_gate") ||
      !valid_span(desc->w_val, w_hc, plan.eb, "w_val") ||
      !valid_span(desc->w_down, w_hc, plan.eb, "w_down") ||
      !valid_opt_span(desc->b_down, has_b_down, c_bytes, plan.eb, "b_down") ||
      !valid_span(desc->w_out_gate, w_cs, plan.eb, "w_out_gate") ||
      !valid_opt_span(desc->b_out_gate, has_b_og, c_bytes, plan.eb, "b_out_gate") ||
      !valid_span(desc->out, plan.mc_bytes, plan.eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 st = acquire_aligned_arena(desc->scratch, plan.total_bytes, arena);
  if (st != AFM_METAL_OK) return st;

  if (spans_partial_overlap(desc->a, desc->out) ||
      spans_overlap(arena, desc->a) ||
      spans_overlap(arena, desc->s_cond) ||
      spans_overlap(arena, desc->out) ||
      spans_overlap(desc->s_cond, desc->out)) {
    set_error("Unsafe buffer overlap in afm_metal_cond_trans_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) return AFM_METAL_ERR_NO_DEVICE;

  id<MTLComputePipelineState> adaln_pso = get_sg_pso(dev, std::string("afm_diff_adaln_epilogue_sg_") + sfx);
  id<MTLComputePipelineState> swiglu_pso = get_sg_pso(dev, std::string("afm_diff_swiglu_mul_sg_") + sfx);
  id<MTLComputePipelineState> gres_pso = get_sg_pso(dev, std::string("afm_diff_gated_res_sg_") + sfx);
  if (adaln_pso == nil || swiglu_pso == nil || gres_pso == nil) {
    return AFM_METAL_ERR_COMPILE;
  }

  const float eff_eps_a = (desc->eps_a > 0.0f) ? desc->eps_a : 1e-5f;
  const float eff_eps_s = (desc->eps_s > 0.0f) ? desc->eps_s : 1e-5f;
  return encode_cond_trans_internal(
      encoder_obj, enc, dev, adaln_pso, swiglu_pso, gres_pso,
      desc->dtype, plan, add_res, eff_eps_a, eff_eps_s,
      desc->a, desc->s_cond,
      has_s_ln ? desc->s_ln_g : span_empty(),
      has_s_ln_b ? desc->s_ln_b : span_empty(),
      desc->w_s, has_b_s ? desc->b_s : span_empty(),
      desc->w_b, has_b_b ? desc->b_b : span_empty(),
      desc->w_gate, desc->w_val, desc->w_down, has_b_down ? desc->b_down : span_empty(),
      desc->w_out_gate, has_b_og ? desc->b_out_gate : span_empty(),
      desc->out, arena, desc->M, desc->C, desc->C_s, desc->H);
}

uint64_t afm_metal_atom_window_attn_scratch_bytes_v1(
    const AfmMetalAtomWindowAttnDescV1* desc) {
  /* Zero external DRAM scratch required; validate descriptor contract. */
  (void)validate_atom_window_desc(desc);
  return 0u;
}

AfmMetalStatusV1 afm_metal_atom_window_attn_v1(
    void* encoder_obj,
    const AfmMetalAtomWindowAttnDescV1* desc) {
  clear_error();
  if (encoder_obj == nullptr || !validate_atom_window_desc(desc)) {
    set_error("Invalid encoder or descriptor in afm_metal_atom_window_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t eb = diff_dtype_elem_bytes(desc->dtype);
  const char* sfx = diff_dtype_suffix(desc->dtype);
  const bool is_swa    = (desc->flags & AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW) != 0u;
  const bool has_bias  = (desc->flags & AFM_METAL_AWATTN_FLAG_HAS_BIAS) != 0u;
  const bool has_mask  = (desc->flags & AFM_METAL_AWATTN_FLAG_HAS_MASK) != 0u;
  const bool has_gate  = (desc->flags & AFM_METAL_AWATTN_FLAG_HAS_GATE) != 0u;
  const bool write_lse = (desc->flags & AFM_METAL_AWATTN_FLAG_WRITE_LSE) != 0u;

  const uint64_t batch_win = is_swa ? uint64_t(desc->B) : (uint64_t(desc->B) * uint64_t(desc->N_win));
  const uint64_t q_len = is_swa ? uint64_t(desc->L) : uint64_t(desc->W_q);
  const uint64_t k_len = is_swa ? uint64_t(desc->L) : uint64_t(desc->W_k);

  uint64_t hd_bytes = 0u, q_bytes = 0u, kv_bytes = 0u, bias_bytes = 0u, mask_bytes = 0u, lse_bytes = 0u;
  if (!checked_mul3_u64(desc->H, desc->D, eb, hd_bytes) ||
      !checked_mul3_u64(batch_win, q_len, hd_bytes, q_bytes) ||
      !checked_mul3_u64(batch_win, k_len, hd_bytes, kv_bytes) ||
      !checked_mul4_u64(batch_win, q_len, k_len, uint64_t(desc->H) * eb, bias_bytes) ||
      !checked_mul3_u64(batch_win, k_len, 4u, mask_bytes) ||
      !checked_mul3_u64(batch_win, q_len, uint64_t(desc->H) * 4u, lse_bytes)) {
    set_error("Overflow computing sizes in afm_metal_atom_window_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!valid_span(desc->q, q_bytes, eb, "q") ||
      !valid_span(desc->k, kv_bytes, eb, "k") ||
      !valid_span(desc->v, kv_bytes, eb, "v") ||
      !valid_opt_span(desc->pair_bias, has_bias, bias_bytes, eb, "pair_bias") ||
      !valid_opt_span(desc->mask, has_mask, mask_bytes, 4u, "mask") ||
      !valid_opt_span(desc->gate, has_gate, q_bytes, eb, "gate") ||
      !valid_span(desc->out, q_bytes, eb, "out") ||
      !valid_opt_span(desc->lse, write_lse, lse_bytes, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (spans_overlap(desc->out, desc->q) ||
      spans_overlap(desc->out, desc->k) ||
      spans_overlap(desc->out, desc->v) ||
      (has_bias && spans_overlap(desc->out, desc->pair_bias)) ||
      (has_mask && spans_overlap(desc->out, desc->mask)) ||
      (has_gate && spans_overlap(desc->out, desc->gate)) ||
      (write_lse && (spans_overlap(desc->lse, desc->out) ||
                     spans_overlap(desc->lse, desc->q) ||
                     spans_overlap(desc->lse, desc->k) ||
                     spans_overlap(desc->lse, desc->v) ||
                     (has_bias && spans_overlap(desc->lse, desc->pair_bias)) ||
                     (has_mask && spans_overlap(desc->lse, desc->mask)) ||
                     (has_gate && spans_overlap(desc->lse, desc->gate))))) {
    set_error("Unsafe buffer overlap in afm_metal_atom_window_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) return AFM_METAL_ERR_NO_DEVICE;

  bool use_m4 = false;
  id<MTLComputePipelineState> pso = try_get_m4_pso(
      dev, desc->dtype, std::string("afm_atom_window_attn_m4_") + sfx);
  if (pso != nil) {
    use_m4 = true;
  } else {
    pso = get_sg_pso(dev, std::string("afm_atom_window_attn_sg_") + sfx);
    if (pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  AfmAtomWindowAttnParamsGpu params{};
  params.B = desc->B;
  params.N_win = is_swa ? 1u : desc->N_win;
  params.W_q = static_cast<uint32_t>(q_len);
  params.W_k = static_cast<uint32_t>(k_len);
  params.window_radius = is_swa ? desc->window_radius : 0u;
  params.H = desc->H;
  params.D = desc->D;
  params.flags = desc->flags;
  params.scale = desc->scale;

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q, 0);
  bind_span(enc, desc->k, 1);
  bind_span(enc, desc->v, 2);
  bind_span_or_dummy(enc, dev, has_bias ? desc->pair_bias : span_empty(), 3);
  bind_span_or_dummy(enc, dev, has_mask ? desc->mask : span_empty(), 4);
  bind_span_or_dummy(enc, dev, has_gate ? desc->gate : span_empty(), 5);
  bind_span(enc, desc->out, 6);
  bind_span_or_dummy(enc, dev, write_lse ? desc->lse : span_empty(), 7);
  [enc setBytes:&params length:sizeof(params) atIndex:8];

  const uint32_t bq = use_m4 ? 32u : 4u;
  const NSUInteger q_tiles = static_cast<NSUInteger>((q_len + bq - 1u) / bq);
  MTLSize grid;
  if (is_swa) {
    if (desc->B > 65535u) return AFM_METAL_ERR_UNSUPPORTED;
    grid = MTLSizeMake(q_tiles, static_cast<NSUInteger>(desc->H), static_cast<NSUInteger>(desc->B));
  } else {
    grid = MTLSizeMake(static_cast<NSUInteger>(batch_win), q_tiles, static_cast<NSUInteger>(desc->H));
  }
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

uint64_t afm_metal_diff_transformer_scratch_bytes_v1(
    const AfmMetalDiffTransformerDescV1* desc) {
  DiffTransformerPlan plan{};
  if (!build_diff_transformer_plan(desc, plan)) return 0u;
  return plan.total_bytes;
}

AfmMetalStatusV1 afm_metal_diff_transformer_v1(
    void* encoder_obj,
    const AfmMetalDiffTransformerDescV1* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr || desc->blocks == nullptr) {
    set_error("NULL encoder, descriptor, or blocks in afm_metal_diff_transformer_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  DiffTransformerPlan plan{};
  if (!build_diff_transformer_plan(desc, plan)) {
    set_error("Invalid or unsupported descriptor in afm_metal_diff_transformer_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = diff_dtype_suffix(desc->dtype);
  const uint64_t eb = plan.eb;
  const uint64_t cs_f32 = uint64_t(desc->C_s) * 4u;
  const uint64_t cz_f32 = uint64_t(desc->C_z) * 4u;
  const uint64_t ca_bytes = uint64_t(desc->C_a) * eb;
  const uint64_t hd_bytes = uint64_t(plan.HD) * eb;
  const uint64_t w_cas_bytes = uint64_t(desc->C_a) * uint64_t(desc->C_s) * eb;
  const uint64_t w_hdca_bytes = uint64_t(plan.HD) * uint64_t(desc->C_a) * eb;
  const uint64_t w_hffca_bytes = uint64_t(desc->H_ff) * uint64_t(desc->C_a) * eb;
  const uint64_t w_pb_bytes = uint64_t(desc->H) * uint64_t(desc->C_z) * eb;

  if (!valid_span(desc->a_inout, plan.mc_a_bytes, eb, "a_inout") ||
      !valid_span(desc->s_cond, plan.mc_s_bytes, eb, "s_cond") ||
      !valid_opt_span(desc->seq_mask, plan.has_seq_mask, uint64_t(plan.M) * 4u, 4u, "seq_mask")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (plan.has_z) {
    if (!valid_span(desc->z_or_bias, plan.m_z_bytes, eb, "z")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
  } else if (plan.has_hoisted) {
    uint64_t hoisted_total = 0u;
    if (!checked_mul3_u64(desc->B, desc->n_blocks, plan.blk_bias_bytes, hoisted_total) ||
        !valid_span(desc->z_or_bias, hoisted_total, eb, "hoisted_pair_bias")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 st = acquire_aligned_arena(desc->workspace, plan.total_bytes, arena);
  if (st != AFM_METAL_OK) return st;

  if (spans_overlap(arena, desc->a_inout) ||
      spans_overlap(arena, desc->s_cond) ||
      ((plan.has_z || plan.has_hoisted) && spans_overlap(arena, desc->z_or_bias)) ||
      (plan.has_seq_mask && spans_overlap(arena, desc->seq_mask)) ||
      spans_overlap(desc->a_inout, desc->s_cond)) {
    set_error("Unsafe buffer overlap in afm_metal_diff_transformer_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  /* Validate all blocks upfront so partial encoding never occurs on error. */
  for (uint32_t i = 0u; i < desc->n_blocks; ++i) {
    const AfmMetalDiffTransformerBlockV1& blk = desc->blocks[i];
    if ((blk.attn_s_ln_b.buffer != nullptr && blk.attn_s_ln_g.buffer == nullptr) ||
        (blk.ffn_s_ln_b.buffer != nullptr && blk.ffn_s_ln_g.buffer == nullptr) ||
        (plan.has_z && blk.z_ln_b.buffer != nullptr && blk.z_ln_g.buffer == nullptr)) {
      set_error("LN bias provided without LN gamma in afm_metal_diff_transformer_v1");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    if (!valid_opt_span(blk.attn_s_ln_g, false, cs_f32, 4u, "attn_s_ln_g") ||
        !valid_opt_span(blk.attn_s_ln_b, false, cs_f32, 4u, "attn_s_ln_b") ||
        !valid_span(blk.attn_w_s, w_cas_bytes, eb, "attn_w_s") ||
        !valid_opt_span(blk.attn_b_s, false, ca_bytes, eb, "attn_b_s") ||
        !valid_span(blk.attn_w_b, w_cas_bytes, eb, "attn_w_b") ||
        !valid_opt_span(blk.attn_b_b, false, ca_bytes, eb, "attn_b_b") ||
        !valid_span(blk.w_q, w_hdca_bytes, eb, "w_q") ||
        !valid_opt_span(blk.b_q, false, hd_bytes, eb, "b_q") ||
        !valid_span(blk.w_k, w_hdca_bytes, eb, "w_k") ||
        !valid_span(blk.w_v, w_hdca_bytes, eb, "w_v") ||
        !valid_opt_span(blk.w_g, false, w_hdca_bytes, eb, "w_g") ||
        !valid_span(blk.w_o, w_hdca_bytes, eb, "w_o") ||
        !valid_opt_span(blk.b_o, false, ca_bytes, eb, "b_o") ||
        !valid_span(blk.w_ag, w_cas_bytes, eb, "w_ag") ||
        !valid_opt_span(blk.b_ag, false, ca_bytes, eb, "b_ag") ||
        !valid_opt_span(blk.ffn_s_ln_g, false, cs_f32, 4u, "ffn_s_ln_g") ||
        !valid_opt_span(blk.ffn_s_ln_b, false, cs_f32, 4u, "ffn_s_ln_b") ||
        !valid_span(blk.ffn_w_s, w_cas_bytes, eb, "ffn_w_s") ||
        !valid_opt_span(blk.ffn_b_s, false, ca_bytes, eb, "ffn_b_s") ||
        !valid_span(blk.ffn_w_b, w_cas_bytes, eb, "ffn_w_b") ||
        !valid_opt_span(blk.ffn_b_b, false, ca_bytes, eb, "ffn_b_b") ||
        !valid_span(blk.ffn_w_gate, w_hffca_bytes, eb, "ffn_w_gate") ||
        !valid_span(blk.ffn_w_val, w_hffca_bytes, eb, "ffn_w_val") ||
        !valid_span(blk.ffn_w_down, w_hffca_bytes, eb, "ffn_w_down") ||
        !valid_opt_span(blk.ffn_b_down, false, ca_bytes, eb, "ffn_b_down") ||
        !valid_span(blk.ffn_w_tg, w_cas_bytes, eb, "ffn_w_tg") ||
        !valid_opt_span(blk.ffn_b_tg, false, ca_bytes, eb, "ffn_b_tg")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    if (plan.has_z) {
      if (!valid_opt_span(blk.z_ln_g, false, cz_f32, 4u, "z_ln_g") ||
          !valid_opt_span(blk.z_ln_b, false, cz_f32, 4u, "z_ln_b") ||
          !valid_span(blk.w_pb, w_pb_bytes, eb, "w_pb")) {
        return AFM_METAL_ERR_ALIGNMENT;
      }
    }
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) return AFM_METAL_ERR_NO_DEVICE;

  id<MTLComputePipelineState> adaln_pso = get_sg_pso(dev, std::string("afm_diff_adaln_epilogue_sg_") + sfx);
  id<MTLComputePipelineState> swiglu_pso = get_sg_pso(dev, std::string("afm_diff_swiglu_mul_sg_") + sfx);
  id<MTLComputePipelineState> gres_pso = get_sg_pso(dev, std::string("afm_diff_gated_res_sg_") + sfx);
  if (adaln_pso == nil || swiglu_pso == nil || gres_pso == nil) {
    return AFM_METAL_ERR_COMPILE;
  }

  const float eff_eps_a = (desc->eps_a > 0.0f) ? desc->eps_a : 1e-5f;
  const float eff_eps_s = (desc->eps_s > 0.0f) ? desc->eps_s : 1e-5f;
  const uint64_t m_pair = uint64_t(desc->B) * uint64_t(desc->L) * uint64_t(desc->L);
  const uint64_t lhd_bytes = uint64_t(desc->L) * hd_bytes;
  const uint64_t l_mask_bytes = uint64_t(desc->L) * 4u;

  const AfmMetalSpanV1 a_adaln  = span_slice(arena, plan.a_adaln_off, plan.mc_a_bytes);
  const AfmMetalSpanV1 s_norm   = span_slice(arena, plan.s_norm_off, plan.mc_s_bytes);
  const AfmMetalSpanV1 scale_sp = span_slice(arena, plan.scale_off, plan.mc_a_bytes);
  const AfmMetalSpanV1 shift_sp = span_slice(arena, plan.shift_off, plan.mc_a_bytes);
  const AfmMetalSpanV1 o_proj   = span_slice(arena, plan.o_proj_off, plan.mc_a_bytes);
  const AfmMetalSpanV1 o_gate   = span_slice(arena, plan.o_gate_off, plan.mc_a_bytes);
  const AfmMetalSpanV1 q_sp     = span_slice(arena, plan.q_off, plan.mhd_bytes);
  const AfmMetalSpanV1 k_sp     = span_slice(arena, plan.k_off, plan.mhd_bytes);
  const AfmMetalSpanV1 v_sp     = span_slice(arena, plan.v_off, plan.mhd_bytes);
  const AfmMetalSpanV1 g_sp     = span_slice(arena, plan.g_off, plan.mhd_bytes);
  const AfmMetalSpanV1 attn_out = span_slice(arena, plan.attn_out_off, plan.mhd_bytes);
  const AfmMetalSpanV1 z_ln_sp  = plan.has_z ? span_slice(arena, plan.z_ln_off, plan.m_z_bytes) : span_empty();
  const AfmMetalSpanV1 pb_sp    = plan.has_z ? span_slice(arena, plan.pair_bias_off, plan.m_pb_bytes) : span_empty();

  for (uint32_t blk_idx = 0u; blk_idx < desc->n_blocks; ++blk_idx) {
    const AfmMetalDiffTransformerBlockV1& blk = desc->blocks[blk_idx];

    /* 1. Attention AdaLN(a_inout, s_cond) -> a_adaln */
    AfmMetalSpanV1 s_attn_in = desc->s_cond;
    if (blk.attn_s_ln_g.buffer != nullptr) {
      st = encode_ln_op(
          encoder_obj, desc->dtype, plan.M, desc->C_s, eff_eps_s,
          desc->s_cond, blk.attn_s_ln_g, blk.attn_s_ln_b, s_norm);
      if (st != AFM_METAL_OK) return st;
      s_attn_in = s_norm;
    }
    st = encode_gemm_op(
        encoder_obj, desc->dtype, plan.M, desc->C_a, desc->C_s, eff_eps_s,
        s_attn_in, blk.attn_w_s, blk.attn_b_s, scale_sp);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_op(
        encoder_obj, desc->dtype, plan.M, desc->C_a, desc->C_s, eff_eps_s,
        s_attn_in, blk.attn_w_b, blk.attn_b_b, shift_sp);
    if (st != AFM_METAL_OK) return st;
    st = encode_adaln_epilogue(
        enc, adaln_pso, plan.M, desc->C_a, /*scale_sigmoid=*/true, eff_eps_a,
        desc->a_inout, scale_sp, shift_sp, a_adaln);
    if (st != AFM_METAL_OK) return st;

    /* 2. Q, K, V (+ optional Gate) projections */
    st = encode_gemm_op(encoder_obj, desc->dtype, plan.M, plan.HD, desc->C_a, eff_eps_a, a_adaln, blk.w_q, blk.b_q, q_sp);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_op(encoder_obj, desc->dtype, plan.M, plan.HD, desc->C_a, eff_eps_a, a_adaln, blk.w_k, span_empty(), k_sp);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_op(encoder_obj, desc->dtype, plan.M, plan.HD, desc->C_a, eff_eps_a, a_adaln, blk.w_v, span_empty(), v_sp);
    if (st != AFM_METAL_OK) return st;
    const bool has_attn_gate = (blk.w_g.buffer != nullptr);
    if (has_attn_gate) {
      st = encode_gemm_op(encoder_obj, desc->dtype, plan.M, plan.HD, desc->C_a, eff_eps_a, a_adaln, blk.w_g, span_empty(), g_sp);
      if (st != AFM_METAL_OK) return st;
    }

    /* 3. Single APB attention (using exported afm_metal_single_apb_fwd_v1) */
    if (plan.has_z) {
      AfmMetalSpanV1 z_in = desc->z_or_bias;
      if (blk.z_ln_g.buffer != nullptr) {
        st = encode_ln_op(
            encoder_obj, desc->dtype, static_cast<uint32_t>(m_pair), desc->C_z, eff_eps_s,
            desc->z_or_bias, blk.z_ln_g, blk.z_ln_b, z_ln_sp);
        if (st != AFM_METAL_OK) return st;
        z_in = z_ln_sp;
      }
      st = encode_gemm_op(
          encoder_obj, desc->dtype, static_cast<uint32_t>(m_pair), desc->H, desc->C_z, eff_eps_s,
          z_in, blk.w_pb, span_empty(), pb_sp);
      if (st != AFM_METAL_OK) return st;
    }

    if (plan.has_hoisted && desc->B > 1u) {
      /* Hoisted bias layout is [B, n_blocks, H, L, L] or [B, n_blocks, L, L, H]:
       * encode per-batch slice with zero extra copy. */
      for (uint32_t b = 0u; b < desc->B; ++b) {
        const uint64_t b_qkv_off = uint64_t(b) * lhd_bytes;
        const uint64_t b_bias_off =
            (uint64_t(b) * uint64_t(desc->n_blocks) + uint64_t(blk_idx)) * plan.blk_bias_bytes;
        AfmMetalSingleApbDescV1 sapb{};
        sapb.struct_bytes = sizeof(sapb);
        sapb.version = AFM_METAL_VERSION;
        sapb.dtype = desc->dtype;
        sapb.flags = AFM_METAL_SAPB_FLAG_HAS_BIAS |
                     (plan.bias_bhll ? AFM_METAL_SAPB_FLAG_BIAS_BHLH : 0u) |
                     (plan.has_seq_mask ? AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK : 0u) |
                     (has_attn_gate ? AFM_METAL_SAPB_FLAG_HAS_GATE : 0u);
        sapb.B = 1u;
        sapb.L = desc->L;
        sapb.H = desc->H;
        sapb.D = desc->D;
        sapb.scale = desc->scale;
        sapb.q = span_slice(q_sp, b_qkv_off, lhd_bytes);
        sapb.k = span_slice(k_sp, b_qkv_off, lhd_bytes);
        sapb.v = span_slice(v_sp, b_qkv_off, lhd_bytes);
        sapb.pair_bias = span_slice(desc->z_or_bias, b_bias_off, plan.blk_bias_bytes);
        sapb.seq_mask = plan.has_seq_mask ? span_slice(desc->seq_mask, uint64_t(b) * l_mask_bytes, l_mask_bytes) : span_empty();
        sapb.gate = has_attn_gate ? span_slice(g_sp, b_qkv_off, lhd_bytes) : span_empty();
        sapb.out = span_slice(attn_out, b_qkv_off, lhd_bytes);
        st = afm_metal_single_apb_fwd_v1(encoder_obj, &sapb);
        if (st != AFM_METAL_OK) return st;
        maybe_concurrent_barrier(enc);
      }
    } else {
      AfmMetalSingleApbDescV1 sapb{};
      sapb.struct_bytes = sizeof(sapb);
      sapb.version = AFM_METAL_VERSION;
      sapb.dtype = desc->dtype;
      sapb.flags = ((plan.has_z || plan.has_hoisted) ? AFM_METAL_SAPB_FLAG_HAS_BIAS : 0u) |
                   ((plan.has_hoisted && plan.bias_bhll) ? AFM_METAL_SAPB_FLAG_BIAS_BHLH : 0u) |
                   (plan.has_seq_mask ? AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK : 0u) |
                   (has_attn_gate ? AFM_METAL_SAPB_FLAG_HAS_GATE : 0u);
      sapb.B = desc->B;
      sapb.L = desc->L;
      sapb.H = desc->H;
      sapb.D = desc->D;
      sapb.scale = desc->scale;
      sapb.q = q_sp;
      sapb.k = k_sp;
      sapb.v = v_sp;
      sapb.pair_bias = plan.has_z
          ? pb_sp
          : (plan.has_hoisted
                 ? span_slice(desc->z_or_bias, uint64_t(blk_idx) * plan.blk_bias_bytes, plan.blk_bias_bytes)
                 : span_empty());
      sapb.seq_mask = plan.has_seq_mask ? desc->seq_mask : span_empty();
      sapb.gate = has_attn_gate ? g_sp : span_empty();
      sapb.out = attn_out;
      st = afm_metal_single_apb_fwd_v1(encoder_obj, &sapb);
      if (st != AFM_METAL_OK) return st;
      maybe_concurrent_barrier(enc);
    }

    /* 4. W_o projection + raw-s sigmoid gated residual into a_inout */
    st = encode_gemm_op(
        encoder_obj, desc->dtype, plan.M, desc->C_a, plan.HD, eff_eps_a,
        attn_out, blk.w_o, blk.b_o, o_proj);
    if (st != AFM_METAL_OK) return st;
    st = encode_gemm_op(
        encoder_obj, desc->dtype, plan.M, desc->C_a, desc->C_s, eff_eps_s,
        desc->s_cond, blk.w_ag, blk.b_ag, o_gate);
    if (st != AFM_METAL_OK) return st;
    st = encode_gated_res(
        enc, dev, gres_pso, uint64_t(plan.M) * uint64_t(desc->C_a),
        /*add_res=*/true, desc->a_inout, o_gate, o_proj, desc->a_inout);
    if (st != AFM_METAL_OK) return st;

    /* 5. ConditionedTransitionBlock: a_inout += sigmoid(s @ W_tg + b_tg) * SwiGLU(AdaLN(a_inout, s)) */
    CondTransPlan ct_plan{};
    if (!build_cond_trans_plan(
            desc->dtype, plan.M, desc->C_a, desc->C_s, desc->H_ff,
            blk.ffn_s_ln_g.buffer != nullptr, ct_plan)) {
      return AFM_METAL_ERR_RUNTIME;
    }
    st = encode_cond_trans_internal(
        encoder_obj, enc, dev, adaln_pso, swiglu_pso, gres_pso,
        desc->dtype, ct_plan, /*add_res=*/true, eff_eps_a, eff_eps_s,
        desc->a_inout, desc->s_cond,
        blk.ffn_s_ln_g, blk.ffn_s_ln_b,
        blk.ffn_w_s, blk.ffn_b_s, blk.ffn_w_b, blk.ffn_b_b,
        blk.ffn_w_gate, blk.ffn_w_val, blk.ffn_w_down, blk.ffn_b_down,
        blk.ffn_w_tg, blk.ffn_b_tg,
        desc->a_inout, span_slice(arena, 0u, ct_plan.total_bytes),
        plan.M, desc->C_a, desc->C_s, desc->H_ff);
    if (st != AFM_METAL_OK) return st;
  }

  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_horn_align_v1(
    void* encoder_obj,
    const AfmMetalHornAlignDescV1* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalHornAlignDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_HORN_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid encoder or descriptor in afm_metal_horn_align_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc->dtype != AFM_METAL_DTYPE_FP32 ||
      desc->B == 0u || desc->N == 0u || desc->B > 65535u) {
    set_error("afm_metal_horn_align_v1 requires FP32, B in 1..65535, N >= 1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_w = (desc->flags & AFM_METAL_HORN_FLAG_HAS_WEIGHTS) != 0u;
  const bool write_rot = (desc->flags & AFM_METAL_HORN_FLAG_WRITE_ROT) != 0u;
  const bool write_trans = (desc->flags & AFM_METAL_HORN_FLAG_WRITE_TRANS) != 0u;

  uint64_t pts_bytes = 0u, w_bytes = 0u, r_bytes = 0u, t_bytes = 0u;
  if (!checked_mul4_u64(desc->B, desc->N, 3u, 4u, pts_bytes) ||
      !checked_mul3_u64(desc->B, desc->N, 4u, w_bytes) ||
      !checked_mul3_u64(desc->B, 9u, 4u, r_bytes) ||
      !checked_mul3_u64(desc->B, 3u, 4u, t_bytes)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!valid_span(desc->x_src, pts_bytes, 4u, "x_src") ||
      !valid_span(desc->x_dst, pts_bytes, 4u, "x_dst") ||
      !valid_opt_span(desc->weights, has_w, w_bytes, 4u, "weights") ||
      !valid_span(desc->x_aligned, pts_bytes, 4u, "x_aligned") ||
      !valid_opt_span(desc->rot_out, write_rot, r_bytes, 4u, "rot_out") ||
      !valid_opt_span(desc->trans_out, write_trans, t_bytes, 4u, "trans_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (spans_partial_overlap(desc->x_aligned, desc->x_src) ||
      spans_overlap(desc->x_aligned, desc->x_dst) ||
      (has_w && spans_overlap(desc->x_aligned, desc->weights)) ||
      (write_rot && (spans_overlap(desc->rot_out, desc->x_src) ||
                     spans_overlap(desc->rot_out, desc->x_dst) ||
                     spans_overlap(desc->rot_out, desc->x_aligned))) ||
      (write_trans && (spans_overlap(desc->trans_out, desc->x_src) ||
                       spans_overlap(desc->trans_out, desc->x_dst) ||
                       spans_overlap(desc->trans_out, desc->x_aligned) ||
                       (write_rot && spans_overlap(desc->trans_out, desc->rot_out))))) {
    set_error("Unsafe buffer overlap in afm_metal_horn_align_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) return AFM_METAL_ERR_NO_DEVICE;

  id<MTLComputePipelineState> pso = get_sg_pso(dev, "afm_horn_align_sg_f32");
  if (pso == nil || pso.maxTotalThreadsPerThreadgroup < 256u) {
    return AFM_METAL_ERR_COMPILE;
  }

  AfmHornAlignParamsGpu p{};
  p.B = desc->B;
  p.N = desc->N;
  p.flags = desc->flags;

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->x_src, 0);
  bind_span(enc, desc->x_dst, 1);
  bind_span_or_dummy(enc, dev, has_w ? desc->weights : span_empty(), 2);
  bind_span(enc, desc->x_aligned, 3);
  bind_span_or_dummy(enc, dev, write_rot ? desc->rot_out : span_empty(), 4);
  bind_span_or_dummy(enc, dev, write_trans ? desc->trans_out : span_empty(), 5);
  [enc setBytes:&p length:sizeof(p) atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(desc->B), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_edm_step_v1(
    void* encoder_obj,
    const AfmMetalEdmStepDescV1* desc) {
  clear_error();
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalEdmStepDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_EDM_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid encoder or descriptor in afm_metal_edm_step_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc->dtype != AFM_METAL_DTYPE_FP32 || desc->n_elems == 0u) {
    set_error("afm_metal_edm_step_v1 requires FP32 and n_elems >= 1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  if (!std::isfinite(desc->gamma0) || !std::isfinite(desc->gamma_min) ||
      !std::isfinite(desc->noise_scale) || !std::isfinite(desc->step_scale) ||
      !std::isfinite(desc->sigma_data)) {
    set_error("Non-finite scalar parameter in afm_metal_edm_step_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_sched   = (desc->flags & AFM_METAL_EDM_FLAG_HAS_SCHED_BUF) != 0u;
  const bool use_tf      = (desc->flags & AFM_METAL_EDM_FLAG_USE_THREEFRY) != 0u;
  const bool do_post     = (desc->flags & AFM_METAL_EDM_FLAG_DO_POST_SCALE) != 0u;
  const bool do_euler    = (desc->flags & AFM_METAL_EDM_FLAG_DO_EULER_STEP) != 0u;
  const bool do_heun     = (desc->flags & AFM_METAL_EDM_FLAG_HEUN_CORRECT) != 0u;
  const bool write_t_hat = (desc->flags & AFM_METAL_EDM_FLAG_WRITE_T_HAT) != 0u;
  if (do_heun && !do_euler) {
    set_error("AFM_METAL_EDM_FLAG_HEUN_CORRECT requires AFM_METAL_EDM_FLAG_DO_EULER_STEP");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!has_sched &&
      (!std::isfinite(desc->t) || desc->t < 0.0f ||
       !std::isfinite(desc->t_next) || desc->t_next < 0.0f)) {
    set_error("Scalar t and t_next must be finite and >= 0 in afm_metal_edm_step_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  uint64_t n_bytes = 0u;
  if (!checked_mul_u64(desc->n_elems, 4u, n_bytes)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_noise = (!use_tf) && (desc->noise.buffer != nullptr);
  const bool write_x_hat = (desc->x_hat_out.buffer != nullptr);
  const bool need_x_den = do_euler || do_post;

  if (!valid_span(desc->x, n_bytes, 4u, "x") ||
      !valid_opt_span(desc->x_denoised, need_x_den, n_bytes, 4u, "x_denoised") ||
      !valid_opt_span(desc->x_euler, do_heun, n_bytes, 4u, "x_euler") ||
      !valid_opt_span(desc->x_denoised_next, do_heun, n_bytes, 4u, "x_denoised_next") ||
      !valid_opt_span(desc->noise, has_noise, n_bytes, 4u, "noise") ||
      !valid_opt_span(desc->sigma_sched, has_sched, 8u, 4u, "sigma_sched") ||
      !valid_opt_span(desc->step_idx_buf, has_sched, 4u, 4u, "step_idx_buf") ||
      !valid_opt_span(desc->x_hat_out, write_x_hat, n_bytes, 4u, "x_hat_out") ||
      !valid_span(desc->x_out, n_bytes, 4u, "x_out") ||
      !valid_opt_span(desc->t_hat_out, write_t_hat, 4u, 4u, "t_hat_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (spans_partial_overlap(desc->x_out, desc->x) ||
      (need_x_den && spans_overlap(desc->x_out, desc->x_denoised)) ||
      (do_heun && (spans_overlap(desc->x_out, desc->x_euler) ||
                   spans_overlap(desc->x_out, desc->x_denoised_next))) ||
      (has_noise && spans_overlap(desc->x_out, desc->noise)) ||
      (has_sched && (spans_overlap(desc->x_out, desc->sigma_sched) ||
                     spans_overlap(desc->x_out, desc->step_idx_buf))) ||
      (write_x_hat && (spans_partial_overlap(desc->x_hat_out, desc->x) ||
                       spans_overlap(desc->x_hat_out, desc->x_out) ||
                       (need_x_den && spans_overlap(desc->x_hat_out, desc->x_denoised)) ||
                       (do_heun && (spans_overlap(desc->x_hat_out, desc->x_euler) ||
                                    spans_overlap(desc->x_hat_out, desc->x_denoised_next))) ||
                       (has_noise && spans_overlap(desc->x_hat_out, desc->noise)) ||
                       (has_sched && (spans_overlap(desc->x_hat_out, desc->sigma_sched) ||
                                      spans_overlap(desc->x_hat_out, desc->step_idx_buf))))) ||
      (write_t_hat && (spans_overlap(desc->t_hat_out, desc->x_out) ||
                       spans_overlap(desc->t_hat_out, desc->x) ||
                       (write_x_hat && spans_overlap(desc->t_hat_out, desc->x_hat_out)) ||
                       (need_x_den && spans_overlap(desc->t_hat_out, desc->x_denoised)) ||
                       (do_heun && (spans_overlap(desc->t_hat_out, desc->x_euler) ||
                                    spans_overlap(desc->t_hat_out, desc->x_denoised_next))) ||
                       (has_noise && spans_overlap(desc->t_hat_out, desc->noise)) ||
                       (has_sched && (spans_overlap(desc->t_hat_out, desc->sigma_sched) ||
                                      spans_overlap(desc->t_hat_out, desc->step_idx_buf)))))) {
    set_error("Unsafe buffer overlap in afm_metal_edm_step_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) return AFM_METAL_ERR_NO_DEVICE;

  id<MTLComputePipelineState> pso = get_sg_pso(dev, "afm_edm_step_sg_f32");
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  AfmEdmStepParamsGpu p{};
  p.n_elems = desc->n_elems;
  p.flags = desc->flags;
  p.extra_flags = (has_noise ? 1u : 0u) | (write_x_hat ? 2u : 0u);
  p.step_idx = desc->step_idx;
  p.seed_k0 = desc->seed_k0;
  p.seed_k1 = desc->seed_k1;
  p.rng_stream = desc->rng_stream;
  p.t = desc->t;
  p.t_next = desc->t_next;
  p.gamma0 = desc->gamma0;
  p.gamma_min = desc->gamma_min;
  p.noise_scale = desc->noise_scale;
  p.step_scale = desc->step_scale;
  p.sigma_data = desc->sigma_data;

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->x, 0);
  bind_span_or_dummy(enc, dev, need_x_den ? desc->x_denoised : span_empty(), 1);
  bind_span_or_dummy(enc, dev, do_heun ? desc->x_euler : span_empty(), 2);
  bind_span_or_dummy(enc, dev, do_heun ? desc->x_denoised_next : span_empty(), 3);
  bind_span_or_dummy(enc, dev, has_noise ? desc->noise : span_empty(), 4);
  bind_span_or_dummy(enc, dev, has_sched ? desc->sigma_sched : span_empty(), 5);
  bind_span_or_dummy(enc, dev, has_sched ? desc->step_idx_buf : span_empty(), 6);
  bind_span_or_dummy(enc, dev, write_x_hat ? desc->x_hat_out : span_empty(), 7);
  bind_span(enc, desc->x_out, 8);
  bind_span_or_dummy(enc, dev, write_t_hat ? desc->t_hat_out : span_empty(), 9);
  [enc setBytes:&p length:sizeof(p) atIndex:10];

  const uint64_t n_pairs = (uint64_t(desc->n_elems) + 1u) >> 1u;
  dispatch_1d_grid_stride(enc, pso, n_pairs);
  return AFM_METAL_OK;
}

}  /* extern "C" */
