/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Wave 5A — Native Apple Silicon Metal W8A16 weight-only quantization and fused
 * dequant GEMM / SwiGLU engine (`INT8_G128` BF16 scales, `E4M3_G32` BF16 and
 * UE8M0 scales).
 *
 * Architectural & precision invariants:
 *   - Strict precision firewall enforced in query, pack, AND fwd:
 *     REQUIRES_GRAD -> ERR_PRECISION_FIREWALL; missing FAST_MODE or OPT_IN ->
 *     ERR_PRECISION_FIREWALL.
 *   - Dual-language shader cache under std::shared_mutex via afm_metal_caps.h
 *     with safe_math=true (MTLMathModeSafe) and MTLBinaryArchive disk caching.
 *   - Respects AFM_METAL_FORCE_SG=1 to force the portable MSL 3.1 fallback.
 *   - Fast small-M (M <= 4) bandwidth-bound simdgroup GEMV reads weights once.
 *   - Encodes strictly onto the caller-borrowed id<MTLComputeCommandEncoder>:
 *     NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 *   - Calls maybe_concurrent_barrier(enc) after EVERY dispatch.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_caps.h"
#include "../afm_metal_w8_v1.h"

#include <CommonCrypto/CommonDigest.h>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <type_traits>
#include <unordered_map>

static_assert(std::is_standard_layout_v<AfmMetalW8RowV1>);
static_assert(std::is_standard_layout_v<AfmMetalW8PlanV1>);

namespace {

constexpr uint32_t kSmallMThreshold = 4u;
constexpr uint32_t kDtypeBf16 = 0u;
constexpr uint32_t kDtypeFp16 = 1u;
constexpr uint32_t kDtypeFp32 = 2u;

/* GPU parameter structs (byte-exact with afm_w8a16_{m4,sg}.metal). */
struct alignas(16) AfmMetalW8PackParamsGpu {
  uint32_t out_features;
  uint32_t in_features;
  uint32_t padded_in;
  uint32_t n_groups;
  uint32_t in_dtype;
  uint32_t scale_dtype;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(AfmMetalW8PackParamsGpu) == 32u,
              "AfmMetalW8PackParamsGpu must be 32 bytes");

struct alignas(16) AfmMetalW8FwdParamsGpu {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t padded_in;
  uint32_t n_groups;
  uint32_t out_eff;
  uint32_t format;
  uint32_t scale_dtype;
  uint32_t has_bias;
  uint32_t is_swiglu;  /* bit0=is_swiglu, bit1=x_unaligned8, bit2=out_unaligned8. */
  uint32_t in_dtype;
  uint32_t out_dtype;
};
static_assert(sizeof(AfmMetalW8FwdParamsGpu) == 48u,
              "AfmMetalW8FwdParamsGpu must be 48 bytes");

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

/* ------------------------------------------------------------------------- */
/* Thread-local error reporting & dual-library cache                         */
/* ------------------------------------------------------------------------- */
thread_local std::string g_w8_last_error;

struct W8LibEntry {
  id<MTLLibrary> lib = nil;
  NSString* cache_key = nil;
  std::string kernels_dir;
  bool attempted = false;
};

struct W8DeviceCache {
  AfmMetalDeviceCapsV1 caps{};
  bool caps_queried = false;
  W8LibEntry sg{};
  W8LibEntry m4{};
  id<MTLBuffer> dummy_zero = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
};

struct W8GlobalState {
  std::shared_mutex rw_mu;
  std::unordered_map<std::string, W8DeviceCache> devices;
};

W8GlobalState& w8_state() {
  static W8GlobalState s;
  return s;
}

void clear_error() { g_w8_last_error.clear(); }
void set_error(const std::string& msg) { g_w8_last_error = msg; }

void set_error_nsstring(const char* prefix, NSString* msg) {
  if (msg != nil && msg.UTF8String != nullptr) {
    set_error(std::string(prefix) + ": " + msg.UTF8String);
  } else {
    set_error(prefix);
  }
}

bool env_flag_truthy(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return false;
  while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
  std::string val;
  while (*raw != '\0' && !std::isspace(static_cast<unsigned char>(*raw))) {
    val.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*raw))));
    ++raw;
  }
  return val == "1" || val == "true" || val == "yes" || val == "on";
}

std::string device_cache_key(id<MTLDevice> dev) {
  const uint64_t reg_id = [dev respondsToSelector:@selector(registryID)]
      ? static_cast<uint64_t>(dev.registryID)
      : static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge const void*)dev));
  NSString* name = dev.name;
  const char* utf8 = (name != nil && name.UTF8String != nullptr) ? name.UTF8String : "unknown";
  return std::to_string(reg_id) + "|" + utf8;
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
  if (env_dir != nullptr && env_dir[0] != '\0') return std::string(env_dir);
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_w8_last_error_v1), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    const auto slash = p.find_last_of('/');
    if (slash != std::string::npos) return p.substr(0, slash) + "/kernels";
  }
  return std::string();
}

id<MTLBuffer> get_dummy_zero_buffer(id<MTLDevice> dev) {
  const std::string dkey = device_cache_key(dev);
  {
    std::shared_lock<std::shared_mutex> slk(w8_state().rw_mu);
    auto it = w8_state().devices.find(dkey);
    if (it != w8_state().devices.end() && it->second.dummy_zero != nil) {
      return it->second.dummy_zero;
    }
  }
  std::unique_lock<std::shared_mutex> ulk(w8_state().rw_mu);
  W8DeviceCache& c = w8_state().devices[dkey];
  if (c.dummy_zero == nil) {
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (buf != nil) {
      std::memset(buf.contents, 0, 256);
      c.dummy_zero = buf;
    }
  }
  return c.dummy_zero;
}

bool device_supports_m4_nax(id<MTLDevice> dev) {
  if (env_flag_truthy("AFM_METAL_DISABLE_MSL4") || env_flag_truthy("AFM_METAL_FORCE_SG")) {
    return false;
  }
  const std::string dkey = device_cache_key(dev);
  bool need_query = false;
  bool ok = false;
  {
    std::shared_lock<std::shared_mutex> slk(w8_state().rw_mu);
    auto it = w8_state().devices.find(dkey);
    if (it != w8_state().devices.end() && it->second.caps_queried) {
      ok = (it->second.caps.gpu_family_apple10 != 0u) &&
           (it->second.caps.supports_metal4 != 0u) &&
           (it->second.caps.supports_mpp_matmul2d_bf16 != 0u);
    } else {
      need_query = true;
    }
  }
  if (!need_query) return ok;

  AfmMetalDeviceCapsV1 caps{};
  caps.struct_size = sizeof(caps);
  const int rc = afm_metal_query_device_caps_v1((__bridge void*)dev, &caps);
  std::unique_lock<std::shared_mutex> ulk(w8_state().rw_mu);
  W8DeviceCache& c = w8_state().devices[dkey];
  if (rc == 0) {
    c.caps = caps;
    c.caps_queried = true;
    return (caps.gpu_family_apple10 != 0u) &&
           (caps.supports_metal4 != 0u) &&
           (caps.supports_mpp_matmul2d_bf16 != 0u);
  }
  return false;
}

struct W8LibHandle {
  id<MTLLibrary> lib = nil;
  NSString* cache_key = nil;
  std::string kernels_dir;
};

W8LibHandle get_w8_library(id<MTLDevice> dev, bool is_m4) {
  const std::string kdir = resolve_kernels_dir();
  if (kdir.empty()) {
    if (!is_m4) set_error("Unable to resolve kernels directory (set AFM_METAL_KERNELS_DIR)");
    return W8LibHandle{};
  }
  const std::string dkey = device_cache_key(dev);
  {
    std::shared_lock<std::shared_mutex> slk(w8_state().rw_mu);
    auto it = w8_state().devices.find(dkey);
    if (it != w8_state().devices.end()) {
      const W8LibEntry& e = is_m4 ? it->second.m4 : it->second.sg;
      if (e.attempted && e.kernels_dir == kdir) {
        return W8LibHandle{e.lib, e.cache_key, e.kernels_dir};
      }
    }
  }

  id<MTLLibrary> compiled_lib = nil;
  NSString* compiled_key = nil;
  @autoreleasepool {
    const std::string filename = is_m4 ? "afm_w8a16_m4.metal" : "afm_w8a16_sg.metal";
    const std::string path = kdir + "/" + filename;
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
      NSError* read_err = nil;
      NSString* src = [NSString stringWithContentsOfFile:ns_path
                                                encoding:NSUTF8StringEncoding
                                                   error:&read_err];
      if (src != nil && src.length > 0) {
        NSString* comp_err = nil;
        compiled_lib = afm_metal_compile_library_v1(
            dev, src, is_m4 ? 4u : 3u, is_m4 ? 0u : 1u, /*safe_math=*/true, nil, &comp_err);
        if (compiled_lib != nil) {
          compiled_key = sha256_nsstring_hex(src);
        } else if (!is_m4) {
          set_error_nsstring("Failed to compile afm_w8a16_sg.metal", comp_err);
        }
      } else if (!is_m4) {
        set_error_nsstring("Failed to read afm_w8a16_sg.metal", read_err.localizedDescription);
      }
    } else if (!is_m4) {
      set_error("Missing afm_w8a16_sg.metal in " + kdir);
    }
  }

  std::unique_lock<std::shared_mutex> ulk(w8_state().rw_mu);
  W8DeviceCache& c = w8_state().devices[dkey];
  W8LibEntry& e = is_m4 ? c.m4 : c.sg;
  e.lib = compiled_lib;
  e.cache_key = compiled_key;
  e.kernels_dir = kdir;
  e.attempted = true;
  return W8LibHandle{e.lib, e.cache_key, e.kernels_dir};
}

id<MTLComputePipelineState> get_w8_pso(
    id<MTLDevice> dev,
    const W8LibHandle& lh,
    const std::string& fn_name,
    bool is_m4,
    NSUInteger min_tpg,
    bool quiet) {
  if (lh.lib == nil) return nil;
  const std::string dkey = device_cache_key(dev);
  const char* ck_utf8 = (lh.cache_key != nil && lh.cache_key.UTF8String != nullptr)
      ? lh.cache_key.UTF8String
      : "";
  const uint64_t lib_ptr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge const void*)lh.lib));
  const std::string pkey =
      (is_m4 ? "m4:" : "sg:") + lh.kernels_dir + "|" + ck_utf8 + "|" +
      std::to_string(lib_ptr) + "|" + fn_name;
  {
    std::shared_lock<std::shared_mutex> slk(w8_state().rw_mu);
    auto dit = w8_state().devices.find(dkey);
    if (dit != w8_state().devices.end()) {
      auto pit = dit->second.psos.find(pkey);
      if (pit != dit->second.psos.end()) {
        id<MTLComputePipelineState> cached = pit->second;
        if (cached.maxTotalThreadsPerThreadgroup >= min_tpg) return cached;
        if (!quiet) set_error("maxTotalThreadsPerThreadgroup too small for " + fn_name);
        return nil;
      }
    }
  }
  NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSString* pso_err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lh.lib, ns_name, (lh.cache_key != nil) ? lh.cache_key : @"", &pso_err);
  if (pso == nil) {
    if (!quiet) set_error_nsstring(("Failed to build pipeline for " + fn_name).c_str(), pso_err);
    return nil;
  }
  if (pso.maxTotalThreadsPerThreadgroup < min_tpg) {
    if (!quiet) set_error("maxTotalThreadsPerThreadgroup too small for " + fn_name);
    return nil;
  }
  std::unique_lock<std::shared_mutex> ulk(w8_state().rw_mu);
  W8DeviceCache& c = w8_state().devices[dkey];
  auto [it, inserted] = c.psos.emplace(pkey, pso);
  return inserted ? pso : it->second;
}

/* ------------------------------------------------------------------------- */
/* Overflow-checked arithmetic, layout & strict precision-firewall helpers   */
/* ------------------------------------------------------------------------- */
bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a == 0u || b == 0u) {
    out = 0u;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}

bool checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) noexcept {
  uint64_t ab = 0u;
  return checked_mul_u64(a, b, ab) && checked_mul_u64(ab, c, out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool checked_align_up_256(uint64_t n, uint64_t& out) noexcept {
  const uint64_t rem = n & (AFM_METAL_W8_ALIGN - 1u);
  if (rem == 0u) {
    out = n;
    return true;
  }
  return checked_add_u64(n, AFM_METAL_W8_ALIGN - rem, out);
}

uint32_t group_size_for_format(uint32_t format) noexcept {
  if (format == AFM_METAL_W8_FMT_INT8_G128) return AFM_METAL_W8_GROUP_INT8;
  if (format == AFM_METAL_W8_FMT_E4M3_G32) return AFM_METAL_W8_GROUP_E4M3;
  return 0u;
}

uint64_t scale_elem_bytes(uint8_t scale_dtype) noexcept {
  return (scale_dtype == AFM_METAL_W8_SCALE_UE8M0) ? 1ULL : 2ULL;
}

uint32_t input_dtype_code(uint32_t flags) noexcept {
  if ((flags & AFM_METAL_W8_FLAG_X_IN_FP32) != 0u) return kDtypeFp32;
  if ((flags & AFM_METAL_W8_FLAG_X_IN_FP16) != 0u) return kDtypeFp16;
  return kDtypeBf16;
}

uint32_t output_dtype_code(uint32_t flags) noexcept {
  if ((flags & AFM_METAL_W8_FLAG_OUT_FP32) != 0u) return kDtypeFp32;
  if ((flags & AFM_METAL_W8_FLAG_OUT_FP16) != 0u) return kDtypeFp16;
  return kDtypeBf16;
}

uint64_t dtype_elem_bytes(uint32_t dtype_code) noexcept {
  return (dtype_code == kDtypeFp32) ? 4ULL : 2ULL;
}

const char* format_scale_suffix(uint32_t format, uint8_t scale_dtype) noexcept {
  if (format == AFM_METAL_W8_FMT_INT8_G128) return "int8_g128";
  if (scale_dtype == AFM_METAL_W8_SCALE_UE8M0) return "e4m3_g32_ue8m0";
  return "e4m3_g32_bf16";
}

bool spans_overlap(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) noexcept {
  if (a.buffer == nullptr || b.buffer == nullptr || a.buffer != b.buffer ||
      a.bytes == 0ULL || b.bytes == 0ULL) {
    return false;
  }
  if (a.offset < b.offset) return a.bytes > (b.offset - a.offset);
  if (b.offset < a.offset) return b.bytes > (a.offset - b.offset);
  return true;
}

bool span_covers(
    const AfmMetalSpanV1& s,
    uint64_t need_bytes,
    uint64_t align_bytes,
    const char* name) {
  if (s.buffer == nullptr) {
    set_error(std::string("NULL Metal buffer for ") + name);
    return false;
  }
  if (align_bytes > 1ULL && (s.offset & (align_bytes - 1ULL)) != 0ULL) {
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

int32_t validate_plan_base(const AfmMetalW8PlanV1* plan, bool is_fwd) noexcept {
  if (plan == nullptr) {
    set_error("NULL plan");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (plan->struct_bytes != sizeof(AfmMetalW8PlanV1)) {
    set_error("AfmMetalW8PlanV1.struct_bytes mismatch");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (plan->row_desc == nullptr) {
    set_error("NULL row_desc");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (plan->api_version != AFM_METAL_W8_VERSION) {
    set_error("AfmMetalW8PlanV1.api_version mismatch");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (plan->reserved != 0u) {
    set_error("AfmMetalW8PlanV1.reserved must be 0");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if ((plan->flags & ~AFM_METAL_W8_FLAG_ALL_KNOWN) != 0u) {
    set_error("Unknown flag bits in AfmMetalW8PlanV1.flags");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  /* Strict precision firewall enforced unconditionally in query, pack, and fwd. */
  if ((plan->flags & AFM_METAL_W8_FLAG_REQUIRES_GRAD) != 0u) {
    set_error("Precision firewall: W8A16 refused when REQUIRES_GRAD is set");
    return AFM_METAL_W8_ERR_PRECISION_FIREWALL;
  }
  const uint32_t required = AFM_METAL_W8_FLAG_FAST_MODE | AFM_METAL_W8_FLAG_OPT_IN;
  if ((plan->flags & required) != required) {
    set_error("Precision firewall: W8A16 requires both FAST_MODE and OPT_IN");
    return AFM_METAL_W8_ERR_PRECISION_FIREWALL;
  }

  const uint32_t in_dtype_flags = AFM_METAL_W8_FLAG_X_IN_FP32 | AFM_METAL_W8_FLAG_X_IN_FP16;
  const uint32_t out_dtype_flags = AFM_METAL_W8_FLAG_OUT_FP32 | AFM_METAL_W8_FLAG_OUT_FP16;
  if ((plan->flags & in_dtype_flags) == in_dtype_flags ||
      (plan->flags & out_dtype_flags) == out_dtype_flags) {
    set_error("Conflicting FP32 and FP16 dtype flags");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  if (group_size_for_format(plan->format) == 0u) {
    set_error("Invalid W8A16 format (expected INT8_G128 or E4M3_G32)");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  const AfmMetalW8RowV1& row = *plan->row_desc;
  if (row._pad[0] != 0u || row._pad[1] != 0u) {
    set_error("AfmMetalW8RowV1._pad must be zero");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (row.role > AFM_METAL_W8_ROLE_GENERIC) {
    set_error("Invalid AfmMetalW8RowV1.role");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (row.scale_dtype > AFM_METAL_W8_SCALE_UE8M0) {
    set_error("Invalid AfmMetalW8RowV1.scale_dtype");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (row.has_bias > 1u) {
    set_error("AfmMetalW8RowV1.has_bias must be 0 or 1");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (plan->format == AFM_METAL_W8_FMT_INT8_G128 &&
      row.scale_dtype != AFM_METAL_W8_SCALE_BF16) {
    set_error("INT8_G128 supports only BF16 group scales");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  const bool flag_bias = (plan->flags & AFM_METAL_W8_FLAG_HAS_BIAS) != 0u;
  if (flag_bias != (row.has_bias != 0u)) {
    set_error("AFM_METAL_W8_FLAG_HAS_BIAS disagrees with row_desc.has_bias");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (row.out_features == 0u || row.in_features == 0u) {
    set_error("out_features and in_features must be >= 1");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if ((plan->flags & AFM_METAL_W8_FLAG_SWIGLU) != 0u) {
    if ((row.out_features & 1u) != 0u || row.out_features < 2u) {
      set_error("SWIGLU requires even out_features >= 2");
      return AFM_METAL_W8_ERR_INVALID_ARG;
    }
  }
  if (is_fwd && plan->m_tokens == 0u) {
    set_error("m_tokens must be >= 1 for fwd");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  return AFM_METAL_W8_OK;
}

int32_t compute_row_layout(
    uint32_t format,
    AfmMetalW8RowV1* row,
    uint64_t* out_slab_bytes) noexcept {
  const uint64_t gsz = group_size_for_format(format);
  if (gsz == 0ULL || row == nullptr || out_slab_bytes == nullptr) {
    set_error("Invalid arguments to compute_row_layout");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  const uint64_t n = row->out_features;
  const uint64_t k = row->in_features;
  const uint64_t n_groups = (k / gsz) + (((k % gsz) != 0ULL) ? 1ULL : 0ULL);
  uint64_t padded_in = 0ULL;
  if (!checked_mul_u64(n_groups, gsz, padded_in) ||
      padded_in > std::numeric_limits<uint32_t>::max() ||
      n_groups > std::numeric_limits<uint32_t>::max()) {
    set_error("Overflow computing padded_in / n_groups");
    return AFM_METAL_W8_ERR_OVERFLOW;
  }

  uint64_t weight_bytes = 0ULL;
  uint64_t scale_bytes = 0ULL;
  uint64_t bias_bytes = 0ULL;
  if (!checked_mul_u64(n, padded_in, weight_bytes) ||
      !checked_mul3_u64(n, n_groups, scale_elem_bytes(row->scale_dtype), scale_bytes) ||
      (row->has_bias != 0u && !checked_mul_u64(n, 4ULL, bias_bytes))) {
    set_error("Overflow computing W8A16 section byte sizes");
    return AFM_METAL_W8_ERR_OVERFLOW;
  }

  const uint64_t w_off = 0ULL;
  uint64_t s_off = 0ULL;
  uint64_t after_s = 0ULL;
  uint64_t b_off = 0ULL;
  uint64_t total = 0ULL;
  if (!checked_align_up_256(weight_bytes, s_off) ||
      !checked_add_u64(s_off, scale_bytes, after_s)) {
    set_error("Overflow computing W8A16 slab offsets");
    return AFM_METAL_W8_ERR_OVERFLOW;
  }
  if (row->has_bias != 0u) {
    uint64_t after_b = 0ULL;
    if (!checked_align_up_256(after_s, b_off) ||
        !checked_add_u64(b_off, bias_bytes, after_b) ||
        !checked_align_up_256(after_b, total)) {
      set_error("Overflow computing W8A16 bias slab offset");
      return AFM_METAL_W8_ERR_OVERFLOW;
    }
  } else {
    if (!checked_align_up_256(after_s, total)) {
      set_error("Overflow computing W8A16 total slab bytes");
      return AFM_METAL_W8_ERR_OVERFLOW;
    }
  }

  row->padded_in = static_cast<uint32_t>(padded_in);
  row->n_groups = static_cast<uint32_t>(n_groups);
  row->weight_off = w_off;
  row->scale_off = s_off;
  row->bias_off = b_off;
  row->weight_bytes = weight_bytes;
  row->scale_bytes = scale_bytes;
  *out_slab_bytes = total;
  return AFM_METAL_W8_OK;
}

bool row_layout_matches(
    uint32_t format,
    const AfmMetalW8RowV1& got,
    uint64_t got_slab_bytes,
    AfmMetalW8RowV1* expected_out,
    uint64_t* expected_slab_bytes) noexcept {
  AfmMetalW8RowV1 exp = got;
  uint64_t exp_sb = 0ULL;
  if (compute_row_layout(format, &exp, &exp_sb) != AFM_METAL_W8_OK) {
    return false;
  }
  if (got.padded_in != exp.padded_in ||
      got.n_groups != exp.n_groups ||
      got.weight_off != exp.weight_off ||
      got.scale_off != exp.scale_off ||
      got.bias_off != exp.bias_off ||
      got.weight_bytes != exp.weight_bytes ||
      got.scale_bytes != exp.scale_bytes ||
      (got.weight_off & (AFM_METAL_W8_ALIGN - 1ULL)) != 0ULL ||
      (got.scale_off & (AFM_METAL_W8_ALIGN - 1ULL)) != 0ULL ||
      (got.has_bias != 0u && (got.bias_off & (AFM_METAL_W8_ALIGN - 1ULL)) != 0ULL) ||
      (got_slab_bytes & (AFM_METAL_W8_ALIGN - 1ULL)) != 0ULL ||
      got_slab_bytes < exp_sb) {
    set_error("row_desc layout or slab_bytes does not match 256B-aligned query layout");
    return false;
  }
  if (expected_out != nullptr) *expected_out = exp;
  if (expected_slab_bytes != nullptr) *expected_slab_bytes = exp_sb;
  return true;
}

bool validate_device_and_encoder(
    void* mtl_device,
    void* mtl_encoder,
    id<MTLDevice> __strong& dev_out,
    id<MTLComputeCommandEncoder> __strong& enc_out) {
  if (mtl_device == nullptr || mtl_encoder == nullptr) {
    set_error("NULL mtl_device or mtl_encoder");
    return false;
  }
  id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder;
  if (enc.device == nil || enc.device != dev) {
    set_error("MTLComputeCommandEncoder device does not match mtl_device");
    return false;
  }
  dev_out = dev;
  enc_out = enc;
  return true;
}

}  // namespace

extern "C" {

const char* afm_metal_w8_last_error_v1(void) {
  return g_w8_last_error.c_str();
}

uint64_t afm_metal_w8_capabilities_v1(void* mtl_device) {
  clear_error();
  AfmMetalDeviceCapsV1 caps{};
  caps.struct_size = sizeof(caps);
  const int rc = afm_metal_query_device_caps_v1(mtl_device, &caps);
  if (rc != 0) {
    set_error("No Metal device available for W8A16 capability query");
    return 0ULL;
  }
  if (caps.supports_metal3 != 0u || caps.supports_metal4 != 0u ||
      caps.gpu_family_apple9 != 0u || caps.gpu_family_apple10 != 0u) {
    return AFM_METAL_W8_CAP_BIT_INT8_G128 | AFM_METAL_W8_CAP_BIT_E4M3_G32;
  }
  return 0ULL;
}

int32_t afm_metal_w8_query_v1(AfmMetalW8PlanV1* plan) {
  clear_error();
  const int32_t rc = validate_plan_base(plan, /*is_fwd=*/false);
  if (rc != AFM_METAL_W8_OK) return rc;
  uint64_t sb = 0ULL;
  const int32_t lrc = compute_row_layout(plan->format, plan->row_desc, &sb);
  if (lrc != AFM_METAL_W8_OK) return lrc;
  plan->slab_bytes = sb;
  return AFM_METAL_W8_OK;
}

int32_t afm_metal_w8_pack_v1(
    const AfmMetalW8PlanV1* plan,
    void* mtl_device,
    void* mtl_encoder) {
  clear_error();
  const int32_t rc = validate_plan_base(plan, /*is_fwd=*/false);
  if (rc != AFM_METAL_W8_OK) return rc;

  AfmMetalW8RowV1 row{};
  uint64_t need_sb = 0ULL;
  if (!row_layout_matches(plan->format, *plan->row_desc, plan->slab_bytes, &row, &need_sb)) {
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if ((plan->slab.offset & (AFM_METAL_W8_ALIGN - 1ULL)) != 0ULL) {
    set_error("slab.offset must be 256-byte aligned");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (plan->x_or_src_w.buffer == nullptr || plan->slab.buffer == nullptr) {
    set_error("NULL src_w or slab buffer in pack");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (row.has_bias != 0u && plan->out_or_bias.buffer == nullptr) {
    set_error("HAS_BIAS set in pack but out_or_bias buffer is NULL");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (row.has_bias == 0u && plan->out_or_bias.buffer != nullptr) {
    set_error("HAS_BIAS unset in pack but out_or_bias buffer is non-NULL");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  const uint32_t in_dtype = input_dtype_code(plan->flags);
  const uint64_t src_elem_b = dtype_elem_bytes(in_dtype);
  uint64_t src_bytes = 0ULL;
  uint64_t bias_bytes = 0ULL;
  uint64_t total_groups = 0ULL;
  if (!checked_mul3_u64(row.out_features, row.in_features, src_elem_b, src_bytes) ||
      (row.has_bias != 0u && !checked_mul_u64(row.out_features, 4ULL, bias_bytes)) ||
      !checked_mul_u64(row.out_features, row.n_groups, total_groups)) {
    set_error("Overflow computing pack buffer sizes or group count");
    return AFM_METAL_W8_ERR_OVERFLOW;
  }
  const uint64_t pack_gx = (total_groups + 3ULL) / 4ULL;
  if (pack_gx == 0ULL || pack_gx > std::numeric_limits<uint32_t>::max()) {
    set_error("Overflow computing pack dispatch grid size");
    return AFM_METAL_W8_ERR_OVERFLOW;
  }

  if (spans_overlap(plan->slab, plan->x_or_src_w) ||
      (row.has_bias != 0u && spans_overlap(plan->slab, plan->out_or_bias))) {
    set_error("pack slab span overlaps src_w or src_bias span");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_device_and_encoder(mtl_device, mtl_encoder, dev, enc)) {
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  if (!span_covers(plan->x_or_src_w, src_bytes, src_elem_b, "src_w") ||
      !span_covers(plan->slab, plan->slab_bytes, AFM_METAL_W8_ALIGN, "slab") ||
      (row.has_bias != 0u &&
       !span_covers(plan->out_or_bias, bias_bytes, 4ULL, "src_bias"))) {
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  @autoreleasepool {
    W8LibHandle sg_lib = get_w8_library(dev, /*is_m4=*/false);
    if (sg_lib.lib == nil) return AFM_METAL_W8_ERR_COMPILE;

    const std::string pack_fn = (plan->format == AFM_METAL_W8_FMT_INT8_G128)
        ? "afm_w8_pack_int8_g128_kernel"
        : "afm_w8_pack_e4m3_g32_kernel";
    id<MTLComputePipelineState> pack_pso =
        get_w8_pso(dev, sg_lib, pack_fn, /*is_m4=*/false, 128u, /*quiet=*/false);
    if (pack_pso == nil) return AFM_METAL_W8_ERR_COMPILE;

    AfmMetalW8PackParamsGpu gp{};
    gp.out_features = row.out_features;
    gp.in_features = row.in_features;
    gp.padded_in = row.padded_in;
    gp.n_groups = row.n_groups;
    gp.in_dtype = in_dtype;
    gp.scale_dtype = row.scale_dtype;
    gp.pad0 = 0u;
    gp.pad1 = 0u;

    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)plan->x_or_src_w.buffer;
    id<MTLBuffer> slab_buf = (__bridge id<MTLBuffer>)plan->slab.buffer;
    [enc setComputePipelineState:pack_pso];
    [enc setBuffer:src_buf offset:static_cast<NSUInteger>(plan->x_or_src_w.offset) atIndex:0];
    [enc setBuffer:slab_buf
            offset:static_cast<NSUInteger>(plan->slab.offset + row.weight_off)
           atIndex:1];
    [enc setBuffer:slab_buf
            offset:static_cast<NSUInteger>(plan->slab.offset + row.scale_off)
           atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(pack_gx), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    maybe_concurrent_barrier(enc);

    if (row.has_bias != 0u) {
      id<MTLComputePipelineState> bias_pso = get_w8_pso(
          dev, sg_lib, "afm_w8_copy_bias_kernel", /*is_m4=*/false, 256u, /*quiet=*/false);
      if (bias_pso == nil) return AFM_METAL_W8_ERR_COMPILE;
      const NSUInteger bias_gx = (static_cast<NSUInteger>(row.out_features) + 255u) / 256u;
      const uint32_t out_f = row.out_features;
      id<MTLBuffer> bias_buf = (__bridge id<MTLBuffer>)plan->out_or_bias.buffer;
      [enc setComputePipelineState:bias_pso];
      [enc setBuffer:bias_buf
              offset:static_cast<NSUInteger>(plan->out_or_bias.offset)
             atIndex:0];
      [enc setBuffer:slab_buf
              offset:static_cast<NSUInteger>(plan->slab.offset + row.bias_off)
             atIndex:1];
      [enc setBytes:&out_f length:sizeof(out_f) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(bias_gx, 1u, 1u)
          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
      maybe_concurrent_barrier(enc);
    }
  }
  return AFM_METAL_W8_OK;
}

int32_t afm_metal_w8_fwd_v1(
    const AfmMetalW8PlanV1* plan,
    void* mtl_device,
    void* mtl_encoder) {
  clear_error();
  const int32_t rc = validate_plan_base(plan, /*is_fwd=*/true);
  if (rc != AFM_METAL_W8_OK) return rc;

  AfmMetalW8RowV1 row{};
  uint64_t need_sb = 0ULL;
  if (!row_layout_matches(plan->format, *plan->row_desc, plan->slab_bytes, &row, &need_sb)) {
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if ((plan->slab.offset & (AFM_METAL_W8_ALIGN - 1ULL)) != 0ULL) {
    set_error("slab.offset must be 256-byte aligned");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }
  if (plan->x_or_src_w.buffer == nullptr ||
      plan->out_or_bias.buffer == nullptr ||
      plan->slab.buffer == nullptr) {
    set_error("NULL x_in, out, or slab buffer in fwd");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  const bool is_swiglu = (plan->flags & AFM_METAL_W8_FLAG_SWIGLU) != 0u;
  const uint32_t out_eff = is_swiglu ? (row.out_features / 2u) : row.out_features;
  const uint32_t in_dtype = input_dtype_code(plan->flags);
  const uint32_t out_dtype = output_dtype_code(plan->flags);
  const uint64_t in_elem_b = dtype_elem_bytes(in_dtype);
  const uint64_t out_elem_b = dtype_elem_bytes(out_dtype);

  uint64_t x_bytes = 0ULL;
  uint64_t o_bytes = 0ULL;
  if (!checked_mul3_u64(plan->m_tokens, row.in_features, in_elem_b, x_bytes) ||
      !checked_mul3_u64(plan->m_tokens, out_eff, out_elem_b, o_bytes)) {
    set_error("Overflow computing fwd tensor byte sizes");
    return AFM_METAL_W8_ERR_OVERFLOW;
  }

  if (spans_overlap(plan->out_or_bias, plan->x_or_src_w) ||
      spans_overlap(plan->out_or_bias, plan->slab) ||
      spans_overlap(plan->x_or_src_w, plan->slab)) {
    set_error("fwd spans must not overlap");
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_device_and_encoder(mtl_device, mtl_encoder, dev, enc)) {
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  if (!span_covers(plan->x_or_src_w, x_bytes, in_elem_b, "x_in") ||
      !span_covers(plan->out_or_bias, o_bytes, out_elem_b, "out") ||
      !span_covers(plan->slab, plan->slab_bytes, AFM_METAL_W8_ALIGN, "slab")) {
    return AFM_METAL_W8_ERR_INVALID_ARG;
  }

  @autoreleasepool {
    const std::string sfx = format_scale_suffix(plan->format, row.scale_dtype);
    const std::string op = is_swiglu ? "swiglu" : "linear";
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid = MTLSizeMake(1u, 1u, 1u);

    if (plan->m_tokens <= kSmallMThreshold) {
      W8LibHandle sg_lib = get_w8_library(dev, /*is_m4=*/false);
      if (sg_lib.lib == nil) return AFM_METAL_W8_ERR_COMPILE;
      const std::string fn = "afm_w8a16_gemv_" + op + "_sg_" + sfx;
      pso = get_w8_pso(dev, sg_lib, fn, /*is_m4=*/false, 128u, /*quiet=*/false);
      if (pso == nil) return AFM_METAL_W8_ERR_COMPILE;
      grid = MTLSizeMake((static_cast<NSUInteger>(out_eff) + 3u) / 4u, 1u, 1u);
    } else {
      const std::string m4_fn = "afm_w8a16_" + op + "_m4_" + sfx;
      if (device_supports_m4_nax(dev)) {
        W8LibHandle m4_lib = get_w8_library(dev, /*is_m4=*/true);
        if (m4_lib.lib != nil) {
          pso = get_w8_pso(dev, m4_lib, m4_fn, /*is_m4=*/true, 128u, /*quiet=*/true);
        }
      }
      if (pso == nil) {
        W8LibHandle sg_lib = get_w8_library(dev, /*is_m4=*/false);
        if (sg_lib.lib == nil) return AFM_METAL_W8_ERR_COMPILE;
        const std::string sg_fn = "afm_w8a16_" + op + "_sg_" + sfx;
        pso = get_w8_pso(dev, sg_lib, sg_fn, /*is_m4=*/false, 128u, /*quiet=*/false);
        if (pso == nil) return AFM_METAL_W8_ERR_COMPILE;
      }
      const NSUInteger gx = (static_cast<NSUInteger>(out_eff) + 63u) / 64u;
      const NSUInteger gy = (static_cast<NSUInteger>(plan->m_tokens) + 63u) / 64u;
      grid = MTLSizeMake(gx, gy, 1u);
    }

    AfmMetalW8FwdParamsGpu gp{};
    gp.M = plan->m_tokens;
    gp.N = row.out_features;
    gp.K = row.in_features;
    gp.padded_in = row.padded_in;
    gp.n_groups = row.n_groups;
    gp.out_eff = out_eff;
    gp.format = plan->format;
    gp.scale_dtype = row.scale_dtype;
    gp.has_bias = row.has_bias;
    const uint32_t x_unaligned8 = ((plan->x_or_src_w.offset & 7ULL) != 0ULL) ? 2u : 0u;
    const uint32_t out_unaligned8 = ((plan->out_or_bias.offset & 7ULL) != 0ULL) ? 4u : 0u;
    gp.is_swiglu = (is_swiglu ? 1u : 0u) | x_unaligned8 | out_unaligned8;
    gp.in_dtype = in_dtype;
    gp.out_dtype = out_dtype;

    id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)plan->x_or_src_w.buffer;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)plan->out_or_bias.buffer;
    id<MTLBuffer> slab_buf = (__bridge id<MTLBuffer>)plan->slab.buffer;
    id<MTLBuffer> bias_buf = (row.has_bias != 0u) ? slab_buf : get_dummy_zero_buffer(dev);
    if (bias_buf == nil) {
      set_error("Failed to allocate dummy zero buffer");
      return AFM_METAL_W8_ERR_OOM;
    }
    const NSUInteger bias_off =
        (row.has_bias != 0u) ? static_cast<NSUInteger>(plan->slab.offset + row.bias_off) : 0u;

    [enc setComputePipelineState:pso];
    [enc setBuffer:x_buf offset:static_cast<NSUInteger>(plan->x_or_src_w.offset) atIndex:0];
    [enc setBuffer:slab_buf
            offset:static_cast<NSUInteger>(plan->slab.offset + row.weight_off)
           atIndex:1];
    [enc setBuffer:slab_buf
            offset:static_cast<NSUInteger>(plan->slab.offset + row.scale_off)
           atIndex:2];
    [enc setBuffer:bias_buf offset:bias_off atIndex:3];
    [enc setBuffer:out_buf offset:static_cast<NSUInteger>(plan->out_or_bias.offset) atIndex:4];
    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    maybe_concurrent_barrier(enc);
  }
  return AFM_METAL_W8_OK;
}

}  // extern "C"
