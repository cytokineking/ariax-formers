/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Wave 4A — Native Deterministic Apple Silicon Metal 4 (with portable MSL 3.1
 * simdgroup_float8x8 fallback) Backward Engine:
 *   - afm_metal_bwd_last_error_v1
 *   - afm_metal_triattn_bwd_scratch_bytes_v1 / afm_metal_triattn_bwd_v1
 *   - afm_metal_single_apb_bwd_scratch_bytes_v1 / afm_metal_single_apb_bwd_v1
 *   - afm_metal_pair_swiglu_bwd_scratch_bytes_v1 / afm_metal_pair_swiglu_bwd_v1
 *   - afm_metal_trimul_bwd_scratch_bytes_v1 / afm_metal_trimul_bwd_v1
 *
 * Self-contained regarding dual M4/SG shader libraries
 * (`kernels/afm_bwd_pairformer_m4.metal` and `kernels/afm_bwd_pairformer_sg.metal`),
 * cached under `std::shared_mutex` via `afm_metal_caps.h` (`safe_math=true`).
 * Encodes strictly onto the caller-borrowed id<MTLComputeCommandEncoder>:
 * NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_caps.h"
#include "../afm_metal_bwd_v1.h"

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

constexpr uint64_t kWsAlign = 256u;
constexpr uint64_t kMaxDbSlabBytes = 128ull * 1024ull * 1024ull;
constexpr uint64_t kSwigluChunkTargetBytes = 16ull * 1024ull * 1024ull;
constexpr uint32_t kMaxLnBwdParts = 64u;

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

/* ------------------------------------------------------------------------- */
/* GPU parameter structs (byte-exact with afm_bwd_pairformer_{m4,sg}.metal)  */
/* ------------------------------------------------------------------------- */
struct TriAttnBwdParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t flags;
  uint32_t S;
  uint32_t write_dq;
  uint32_t write_db;
  float    scale;
  uint32_t write_dk;
  uint32_t write_dv;
  uint32_t pad0;
};
static_assert(sizeof(TriAttnBwdParamsGpu) == 48u, "TriAttnBwdParamsGpu size");

struct SingleApbBwdParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t flags;
  uint32_t write_dq;
  uint32_t write_db;
  float    scale;
  uint32_t write_dk;
  uint32_t write_dv;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(SingleApbBwdParamsGpu) == 48u, "SingleApbBwdParamsGpu size");

struct AfmBwdPrepParamsGpu {
  uint32_t num_rows;
  uint32_t D;
  uint32_t has_gate;
  uint32_t write_dgate;
};
static_assert(sizeof(AfmBwdPrepParamsGpu) == 16u, "AfmBwdPrepParamsGpu size");

struct AfmBwdGemmParamsGpu {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t ld_a;
  uint32_t ld_b;
  uint32_t ld_c;
  uint32_t flags;
  uint32_t pad0;
};
static_assert(sizeof(AfmBwdGemmParamsGpu) == 32u, "AfmBwdGemmParamsGpu size");

struct AfmBwdLnParamsGpu {
  uint32_t M;
  uint32_t C;
  uint32_t num_parts;
  uint32_t flags;
  float    eps;
  uint32_t B;
  uint32_t L;
  uint32_t pad0;
};
static_assert(sizeof(AfmBwdLnParamsGpu) == 32u, "AfmBwdLnParamsGpu size");

struct AfmTriMulBwdParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t C;
  uint32_t Cm;
  uint32_t c_start;
  uint32_t c_chunk;
  uint32_t flags;
  float    eps_in;
  float    eps_out;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AfmTriMulBwdParamsGpu) == 48u, "AfmTriMulBwdParamsGpu size");

struct AfmBwdReduceParamsGpu {
  uint32_t C;
  uint32_t num_parts;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(AfmBwdReduceParamsGpu) == 16u, "AfmBwdReduceParamsGpu size");

constexpr uint32_t kBwdGemmFlagAccum     = (1u << 0);
constexpr uint32_t kBwdLnFlagHasLn       = (1u << 0);
constexpr uint32_t kBwdLnFlagHasLnBias   = (1u << 1);
constexpr uint32_t kBwdLnFlagHasMask     = (1u << 2);
constexpr uint32_t kBwdLnFlagAddResidual = (1u << 3);
constexpr uint32_t kBwdLnFlagWriteDx     = (1u << 4);
constexpr uint32_t kBwdLnFlagWriteStats  = (1u << 5);
constexpr uint32_t kBwdLnFlagAccumParts  = (1u << 6);
constexpr uint32_t kBwdLnFlagWriteDb     = (1u << 7);

/* ------------------------------------------------------------------------- */
/* Thread-local error reporting & dual-library cache                         */
/* ------------------------------------------------------------------------- */
thread_local std::string g_bwd_last_error;

struct BwdLibEntry {
  id<MTLLibrary> lib = nil;
  NSString* cache_key = nil;
  std::string kernels_dir;
  bool attempted = false;
};

struct BwdDeviceCache {
  AfmMetalDeviceCapsV1 caps{};
  bool caps_queried = false;
  BwdLibEntry sg{};
  BwdLibEntry m4{};
  id<MTLBuffer> dummy_zero = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
};

struct BwdGlobalState {
  std::shared_mutex rw_mu;
  std::unordered_map<std::string, BwdDeviceCache> devices;
};

BwdGlobalState& bwd_state() {
  static BwdGlobalState s;
  return s;
}

void clear_error() { g_bwd_last_error.clear(); }
void set_error(const std::string& msg) { g_bwd_last_error = msg; }

void set_error_nsstring(const char* prefix, NSString* msg) {
  if (msg != nil && msg.UTF8String != nullptr) {
    set_error(std::string(prefix) + ": " + msg.UTF8String);
  } else {
    set_error(prefix);
  }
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
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_bwd_last_error_v1), &info) != 0 &&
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
    std::shared_lock<std::shared_mutex> slk(bwd_state().rw_mu);
    auto it = bwd_state().devices.find(dkey);
    if (it != bwd_state().devices.end() && it->second.dummy_zero != nil) {
      return it->second.dummy_zero;
    }
  }
  std::unique_lock<std::shared_mutex> ulk(bwd_state().rw_mu);
  BwdDeviceCache& c = bwd_state().devices[dkey];
  if (c.dummy_zero == nil) {
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (buf != nil) {
      std::memset(buf.contents, 0, 256);
      c.dummy_zero = buf;
    }
  }
  return c.dummy_zero;
}

bool device_supports_m4_dtype(id<MTLDevice> dev, uint32_t dtype) {
  if ((dtype != AFM_METAL_DTYPE_BF16 && dtype != AFM_METAL_DTYPE_FP16) || env_msl4_disabled()) {
    return false;
  }
  const std::string dkey = device_cache_key(dev);
  bool need_query = false;
  bool ok = false;
  {
    std::shared_lock<std::shared_mutex> slk(bwd_state().rw_mu);
    auto it = bwd_state().devices.find(dkey);
    if (it != bwd_state().devices.end() && it->second.caps_queried) {
      ok = (dtype == AFM_METAL_DTYPE_BF16)
          ? (it->second.caps.supports_mpp_matmul2d_bf16 != 0u)
          : (it->second.caps.supports_mpp_matmul2d_f16 != 0u);
    } else {
      need_query = true;
    }
  }
  if (!need_query) return ok;

  AfmMetalDeviceCapsV1 caps{};
  caps.struct_size = sizeof(caps);
  const int rc = afm_metal_query_device_caps_v1((__bridge void*)dev, &caps);
  std::unique_lock<std::shared_mutex> ulk(bwd_state().rw_mu);
  BwdDeviceCache& c = bwd_state().devices[dkey];
  if (rc == 0) {
    c.caps = caps;
    c.caps_queried = true;
    return (dtype == AFM_METAL_DTYPE_BF16)
        ? (caps.supports_mpp_matmul2d_bf16 != 0u)
        : (caps.supports_mpp_matmul2d_f16 != 0u);
  }
  return false;
}

struct LibHandle {
  id<MTLLibrary> lib = nil;
  NSString* cache_key = nil;
};

LibHandle get_bwd_library(id<MTLDevice> dev, bool is_m4) {
  const std::string kdir = resolve_kernels_dir();
  if (kdir.empty()) {
    if (!is_m4) set_error("Unable to resolve kernels directory (set AFM_METAL_KERNELS_DIR)");
    return LibHandle{};
  }
  const std::string dkey = device_cache_key(dev);
  {
    std::shared_lock<std::shared_mutex> slk(bwd_state().rw_mu);
    auto it = bwd_state().devices.find(dkey);
    if (it != bwd_state().devices.end()) {
      const BwdLibEntry& e = is_m4 ? it->second.m4 : it->second.sg;
      if (e.attempted && e.kernels_dir == kdir) return LibHandle{e.lib, e.cache_key};
    }
  }

  id<MTLLibrary> compiled_lib = nil;
  NSString* compiled_key = nil;
  @autoreleasepool {
    const std::string path =
        kdir + (is_m4 ? "/afm_bwd_pairformer_m4.metal" : "/afm_bwd_pairformer_sg.metal");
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
          set_error_nsstring("Failed to compile afm_bwd_pairformer_sg.metal", comp_err);
        }
      }
    } else if (!is_m4) {
      set_error("Missing afm_bwd_pairformer_sg.metal in " + kdir);
    }
  }

  std::unique_lock<std::shared_mutex> ulk(bwd_state().rw_mu);
  BwdDeviceCache& c = bwd_state().devices[dkey];
  BwdLibEntry& e = is_m4 ? c.m4 : c.sg;
  e.lib = compiled_lib;
  e.cache_key = compiled_key;
  e.kernels_dir = kdir;
  e.attempted = true;
  return LibHandle{e.lib, e.cache_key};
}

id<MTLComputePipelineState> get_pso_for_lib(
    id<MTLDevice> dev,
    const LibHandle& lh,
    const std::string& fn_name,
    bool is_m4,
    bool quiet) {
  if (lh.lib == nil) return nil;
  const std::string dkey = device_cache_key(dev);
  const std::string pkey = (is_m4 ? "m4:" : "sg:") + fn_name;
  {
    std::shared_lock<std::shared_mutex> slk(bwd_state().rw_mu);
    auto dit = bwd_state().devices.find(dkey);
    if (dit != bwd_state().devices.end()) {
      auto pit = dit->second.psos.find(pkey);
      if (pit != dit->second.psos.end()) return pit->second;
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
  std::unique_lock<std::shared_mutex> ulk(bwd_state().rw_mu);
  BwdDeviceCache& c = bwd_state().devices[dkey];
  auto [it, inserted] = c.psos.emplace(pkey, pso);
  return inserted ? pso : it->second;
}

const char* bwd_dtype_suffix(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return "f32";
    case AFM_METAL_DTYPE_FP16: return "f16";
    case AFM_METAL_DTYPE_BF16: return "bf16";
    default: return nullptr;
  }
}

uint64_t bwd_dtype_elem_bytes(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return 4u;
    case AFM_METAL_DTYPE_FP16: return 2u;
    case AFM_METAL_DTYPE_BF16: return 2u;
    default: return 0u;
  }
}

id<MTLComputePipelineState> get_sg_pso(
    id<MTLDevice> dev, const std::string& fn_name, NSUInteger min_tpg) {
  LibHandle sg = get_bwd_library(dev, /*is_m4=*/false);
  if (sg.lib == nil) return nil;
  id<MTLComputePipelineState> pso = get_pso_for_lib(dev, sg, fn_name, false, false);
  if (pso == nil) return nil;
  if (pso.maxTotalThreadsPerThreadgroup < min_tpg) {
    set_error("maxTotalThreadsPerThreadgroup too small for " + fn_name);
    return nil;
  }
  return pso;
}

id<MTLComputePipelineState> get_dual_pso(
    id<MTLDevice> dev, uint32_t dtype, const char* base_name, NSUInteger min_tpg, bool* out_is_m4 = nullptr) {
  if (out_is_m4 != nullptr) *out_is_m4 = false;
  const char* sfx = bwd_dtype_suffix(dtype);
  if (sfx == nullptr) {
    set_error("Unsupported dtype");
    return nil;
  }
  if (device_supports_m4_dtype(dev, dtype)) {
    LibHandle m4 = get_bwd_library(dev, /*is_m4=*/true);
    if (m4.lib != nil) {
      const std::string m4_name = std::string(base_name) + "_m4_" + sfx;
      id<MTLComputePipelineState> pso = get_pso_for_lib(dev, m4, m4_name, true, true);
      if (pso != nil && pso.maxTotalThreadsPerThreadgroup >= min_tpg) {
        if (out_is_m4 != nullptr) *out_is_m4 = true;
        return pso;
      }
    }
  }
  return get_sg_pso(dev, std::string(base_name) + "_sg_" + sfx, min_tpg);
}

id<MTLComputePipelineState> get_dual_sapb_pso(
    id<MTLDevice> dev, uint32_t dtype, uint32_t D, bool is_dkv, NSUInteger min_tpg) {
  const char* sfx = bwd_dtype_suffix(dtype);
  if (sfx == nullptr) {
    set_error("Unsupported dtype");
    return nil;
  }
  if (device_supports_m4_dtype(dev, dtype)) {
    LibHandle m4 = get_bwd_library(dev, /*is_m4=*/true);
    if (m4.lib != nil) {
      const std::string base = is_dkv ? "afm_sapb_dkv" : "afm_sapb_dq_db";
      const std::string dtag = (D <= 64u) ? "_d64_m4_" : "_d128_m4_";
      const std::string m4_name = base + dtag + sfx;
      id<MTLComputePipelineState> pso = get_pso_for_lib(dev, m4, m4_name, true, true);
      if (pso != nil && pso.maxTotalThreadsPerThreadgroup >= min_tpg) return pso;
    }
  }
  const std::string sg_name = std::string(is_dkv ? "afm_sapb_dkv_sg_" : "afm_sapb_dq_db_sg_") + sfx;
  return get_sg_pso(dev, sg_name, min_tpg);
}

/* ------------------------------------------------------------------------- */
/* Overflow-checked arithmetic, span bounds & overlap guards                 */
/* ------------------------------------------------------------------------- */
bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a == 0u || b == 0u) { out = 0u; return true; }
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
  if (rem == 0u) { out = n; return true; }
  return checked_add_u64(n, kWsAlign - rem, out);
}

bool bump_alloc(uint64_t& cursor, uint64_t bytes, uint64_t& off_out, uint64_t& len_out) {
  if (bytes == 0u) {
    off_out = cursor;
    len_out = 0u;
    return true;
  }
  uint64_t aln = 0u, next = 0u;
  if (!checked_align_up_256(bytes, aln) || !checked_add_u64(cursor, aln, next)) return false;
  off_out = cursor;
  len_out = bytes;
  cursor = next;
  return true;
}

AfmMetalSpanV1 span_empty() { return AfmMetalSpanV1{nullptr, 0u, 0u}; }

AfmMetalSpanV1 span_slice(const AfmMetalSpanV1& arena, uint64_t rel_off, uint64_t bytes) {
  return AfmMetalSpanV1{arena.buffer, arena.offset + rel_off, bytes};
}

bool span_covers(const AfmMetalSpanV1& s, uint64_t need_bytes, uint64_t align_bytes, const char* name) {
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

bool span_opt_covers(const AfmMetalSpanV1& s, bool required, uint64_t need_bytes, uint64_t align_bytes, const char* name) {
  if (!required && s.buffer == nullptr) return true;
  return span_covers(s, need_bytes, align_bytes, name);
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

bool validate_encoder_device(
    void* encoder_obj,
    id<MTLDevice> __strong& dev_out,
    id<MTLComputeCommandEncoder> __strong& enc_out) {
  if (encoder_obj == nullptr) {
    set_error("NULL encoder_obj");
    return false;
  }
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) {
    set_error("MTLComputeCommandEncoder has nil device");
    return false;
  }
  dev_out = dev;
  enc_out = enc;
  return true;
}

bool align_scratch_arena(
    const AfmMetalSpanV1& ws,
    uint64_t need_bytes,
    AfmMetalSpanV1& arena_out,
    AfmMetalStatusV1& err_st) {
  arena_out = span_empty();
  err_st = AFM_METAL_OK;
  if (need_bytes == 0u) return true;
  if (ws.buffer == nullptr) {
    set_error("NULL scratch buffer");
    err_st = AFM_METAL_ERR_INVALID_ARG;
    return false;
  }
  uint64_t aligned_off = 0u;
  if (!checked_align_up_256(ws.offset, aligned_off)) {
    set_error("Overflow aligning scratch offset");
    err_st = AFM_METAL_ERR_ALIGNMENT;
    return false;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)ws.buffer;
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (ws.offset > buf_len || ws.bytes > buf_len - ws.offset) {
    set_error("Scratch span exceeds MTLBuffer length");
    err_st = AFM_METAL_ERR_ALIGNMENT;
    return false;
  }
  const uint64_t pad = aligned_off - ws.offset;
  if (pad > ws.bytes || (ws.bytes - pad) < need_bytes) {
    set_error("Scratch span smaller than required workspace bytes");
    err_st = AFM_METAL_ERR_ALIGNMENT;
    return false;
  }
  arena_out = AfmMetalSpanV1{ws.buffer, aligned_off, need_bytes};
  return true;
}

void bind_span(id<MTLComputeCommandEncoder> enc, const AfmMetalSpanV1& s, NSUInteger idx) {
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  [enc setBuffer:buf offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
}

void bind_span_or_dummy(
    id<MTLComputeCommandEncoder> enc,
    const AfmMetalSpanV1& s,
    NSUInteger idx,
    id<MTLDevice> dev) {
  if (s.buffer != nullptr) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
    [enc setBuffer:buf offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
  } else {
    id<MTLBuffer> dummy = get_dummy_zero_buffer(dev);
    [enc setBuffer:dummy offset:0 atIndex:idx];
  }
}

bool check_no_output_overlap(
    const AfmMetalSpanV1* outputs, size_t n_out,
    const AfmMetalSpanV1* inputs, size_t n_in,
    const AfmMetalSpanV1& arena) {
  for (size_t i = 0; i < n_out; ++i) {
    if (outputs[i].buffer == nullptr || outputs[i].bytes == 0u) continue;
    for (size_t j = i + 1; j < n_out; ++j) {
      if (spans_overlap(outputs[i], outputs[j])) {
        set_error("Backward output spans overlap each other");
        return false;
      }
    }
    for (size_t j = 0; j < n_in; ++j) {
      if (spans_overlap(outputs[i], inputs[j])) {
        set_error("Backward output span overlaps an input span");
        return false;
      }
    }
    if (spans_overlap(outputs[i], arena)) {
      set_error("Backward output span overlaps scratch arena");
      return false;
    }
  }
  for (size_t j = 0; j < n_in; ++j) {
    if (spans_overlap(inputs[j], arena)) {
      set_error("Backward input span overlaps scratch arena");
      return false;
    }
  }
  return true;
}

/* ------------------------------------------------------------------------- */
/* Shared encode helpers                                                     */
/* ------------------------------------------------------------------------- */
void encode_bwd_gemm(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const AfmMetalSpanV1& a,
    const AfmMetalSpanV1& b,
    const AfmMetalSpanV1& c,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t ld_a, uint32_t ld_b, uint32_t ld_c,
    bool accum) {
  AfmBwdGemmParamsGpu p{};
  p.M = M; p.N = N; p.K = K;
  p.ld_a = ld_a; p.ld_b = ld_b; p.ld_c = ld_c;
  p.flags = accum ? kBwdGemmFlagAccum : 0u;
  [enc setComputePipelineState:pso];
  bind_span(enc, a, 0);
  bind_span(enc, b, 1);
  bind_span(enc, c, 2);
  [enc setBytes:&p length:sizeof(p) atIndex:3];
  const NSUInteger gx = (NSUInteger(N) + 63u) / 64u;
  const NSUInteger gy = (NSUInteger(M) + 63u) / 64u;
  [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
}

void encode_reduce_partials(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const AfmMetalSpanV1& partials,
    const AfmMetalSpanV1& out,
    uint32_t C,
    uint32_t num_parts) {
  AfmBwdReduceParamsGpu p{};
  p.C = C;
  p.num_parts = num_parts;
  [enc setComputePipelineState:pso];
  bind_span(enc, partials, 0);
  bind_span(enc, out, 1);
  [enc setBytes:&p length:sizeof(p) atIndex:2];
  const NSUInteger gx = (NSUInteger(C) + 127u) / 128u;
  [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
}

/* ------------------------------------------------------------------------- */
/* 1. TriAttn Backward Plan                                                  */
/* ------------------------------------------------------------------------- */
struct TriAttnBwdPlan {
  uint64_t eb = 0u;
  uint64_t qkv_bytes = 0u;
  uint64_t bias_bytes = 0u;
  uint64_t mask_bytes = 0u;
  uint64_t lse_bytes = 0u;
  uint32_t num_rows = 0u;
  uint32_t S = 0u;
  bool has_bias = false;
  bool has_mask = false;
  bool has_gate = false;
  uint64_t drow_off = 0u, drow_bytes = 0u;
  uint64_t da_off = 0u, da_bytes = 0u;
  uint64_t dbslab_off = 0u, dbslab_bytes = 0u;
  uint64_t total_scratch = 0u;
};

bool build_triattn_bwd_plan(const AfmMetalTriAttnBwdDescV1* desc, TriAttnBwdPlan& plan) {
  plan = TriAttnBwdPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalTriAttnBwdDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_TRIATTN_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = bwd_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->L == 0u || desc->H == 0u ||
      desc->D == 0u || desc->H > 32u || desc->D > 64u) {
    return false;
  }
  uint64_t bh = 0u, ll = 0u, bll = 0u, bllh = 0u, bllhd = 0u;
  if (!checked_mul_u64(desc->B, desc->H, bh) ||
      !checked_mul_u64(desc->L, desc->L, ll) ||
      !checked_mul_u64(desc->B, ll, bll) ||
      !checked_mul_u64(bll, desc->H, bllh) ||
      !checked_mul_u64(bllh, desc->D, bllhd) ||
      bh > std::numeric_limits<uint32_t>::max() ||
      bllh > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  if (!checked_mul_u64(bllhd, eb, plan.qkv_bytes) ||
      !checked_mul_u64(bllh, eb, plan.bias_bytes) ||
      !checked_mul_u64(bll, 4u, plan.mask_bytes) ||
      !checked_mul_u64(bllh, 4u, plan.lse_bytes)) {
    return false;
  }
  plan.eb = eb;
  plan.num_rows = static_cast<uint32_t>(bllh);
  plan.has_bias = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_BIAS) != 0u;
  plan.has_mask = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_MASK) != 0u;
  plan.has_gate = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_GATE) != 0u;

  uint64_t db_bytes = 0u;
  if (plan.has_bias) {
    uint64_t one_slab = 0u;
    if (!checked_mul3_u64(bh, ll, 4u, one_slab) || one_slab == 0u) return false;
    uint32_t S = 1u;
    if (one_slab <= kMaxDbSlabBytes) {
      const uint64_t max_slabs = kMaxDbSlabBytes / one_slab;
      const uint64_t target = std::min<uint64_t>(desc->L, 16u);
      S = static_cast<uint32_t>(std::max<uint64_t>(1u, std::min<uint64_t>(target, max_slabs)));
    }
    if (!checked_mul_u64(S, one_slab, db_bytes)) return false;
    plan.S = S;
  }

  uint64_t cur = 0u;
  if (!bump_alloc(cur, plan.lse_bytes, plan.drow_off, plan.drow_bytes) ||
      !bump_alloc(cur, plan.has_gate ? plan.qkv_bytes : 0u, plan.da_off, plan.da_bytes) ||
      !bump_alloc(cur, db_bytes, plan.dbslab_off, plan.dbslab_bytes)) {
    return false;
  }
  plan.total_scratch = cur;
  return true;
}

/* ------------------------------------------------------------------------- */
/* 2. SingleAPB Backward Plan                                                */
/* ------------------------------------------------------------------------- */
struct SapbBwdPlan {
  uint64_t eb = 0u;
  uint64_t qkv_bytes = 0u;
  uint64_t bias_bytes = 0u;
  uint64_t mask_bytes = 0u;
  uint64_t lse_bytes = 0u;
  uint32_t num_rows = 0u;
  bool has_bias = false;
  bool has_mask = false;
  bool has_gate = false;
  uint64_t drow_off = 0u, drow_bytes = 0u;
  uint64_t da_off = 0u, da_bytes = 0u;
  uint64_t total_scratch = 0u;
};

bool build_sapb_bwd_plan(const AfmMetalSingleApbBwdDescV1* desc, SapbBwdPlan& plan) {
  plan = SapbBwdPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalSingleApbBwdDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_SAPB_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = bwd_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->L == 0u || desc->H == 0u ||
      desc->D == 0u || desc->H > 32u || desc->D > 128u) {
    return false;
  }
  uint64_t bl = 0u, bh = 0u, ll = 0u, hd = 0u, blh = 0u;
  if (!checked_mul_u64(desc->B, desc->L, bl) ||
      !checked_mul_u64(desc->B, desc->H, bh) ||
      !checked_mul_u64(desc->L, desc->L, ll) ||
      !checked_mul_u64(desc->H, desc->D, hd) ||
      !checked_mul_u64(bl, desc->H, blh) ||
      blh > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  if (!checked_mul3_u64(bl, hd, eb, plan.qkv_bytes) ||
      !checked_mul3_u64(bh, ll, eb, plan.bias_bytes) ||
      !checked_mul_u64(bl, 4u, plan.mask_bytes) ||
      !checked_mul_u64(blh, 4u, plan.lse_bytes)) {
    return false;
  }
  plan.eb = eb;
  plan.num_rows = static_cast<uint32_t>(blh);
  plan.has_bias = (desc->flags & AFM_METAL_SAPB_FLAG_HAS_BIAS) != 0u;
  plan.has_mask = (desc->flags & AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK) != 0u;
  plan.has_gate = (desc->flags & AFM_METAL_SAPB_FLAG_HAS_GATE) != 0u;

  uint64_t cur = 0u;
  if (!bump_alloc(cur, plan.lse_bytes, plan.drow_off, plan.drow_bytes) ||
      !bump_alloc(cur, plan.has_gate ? plan.qkv_bytes : 0u, plan.da_off, plan.da_bytes)) {
    return false;
  }
  plan.total_scratch = cur;
  return true;
}

/* ------------------------------------------------------------------------- */
/* 3. PairSwiGLU Backward Plan                                               */
/* ------------------------------------------------------------------------- */
struct PairSwigluBwdPlan {
  uint64_t eb = 0u;
  uint32_t chunk_m = 0u;
  uint32_t num_parts = 0u;
  bool has_ln = false;
  bool has_ln_bias = false;
  bool has_bias_down = false;
  bool multi_chunk_f32_dw = false;
  uint64_t mc_bytes = 0u;
  uint64_t hc_bytes = 0u;
  uint64_t hc_f32_bytes = 0u;
  uint64_t c_f32_bytes = 0u;
  uint64_t xn_off = 0u, xn_bytes = 0u;
  uint64_t g_off = 0u, g_bytes = 0u;
  uint64_t v_off = 0u, v_bytes = 0u;
  uint64_t dh_off = 0u, dh_bytes = 0u;
  uint64_t dxn_off = 0u, dxn_bytes = 0u;
  uint64_t stats_off = 0u, stats_bytes = 0u;
  uint64_t part_dg_off = 0u, part_dg_bytes = 0u;
  uint64_t part_db_off = 0u, part_db_bytes = 0u;
  uint64_t part_bd_off = 0u, part_bd_bytes = 0u;
  uint64_t dwg_f32_off = 0u, dwg_f32_bytes = 0u;
  uint64_t dwv_f32_off = 0u, dwv_f32_bytes = 0u;
  uint64_t dwd_f32_off = 0u, dwd_f32_bytes = 0u;
  uint64_t total_scratch = 0u;
};

bool build_pair_swiglu_bwd_plan(const AfmMetalPairSwigluBwdDescV1* desc, PairSwigluBwdPlan& plan) {
  plan = PairSwigluBwdPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalPairSwigluBwdDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PSWIGLU_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = bwd_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->M == 0u || desc->C == 0u || desc->H == 0u ||
      desc->C > AFM_METAL_PSWIGLU_MAX_C || desc->H > AFM_METAL_PSWIGLU_MAX_H ||
      desc->M > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  const bool has_ln = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_LN) != 0u;
  const bool has_ln_bias = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS) != 0u;
  const bool has_bias_down = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN) != 0u;
  if (has_ln_bias && !has_ln) return false;

  uint32_t chunk_m = desc->M;
  if (desc->chunk_m > 0u) {
    chunk_m = std::min(desc->M, desc->chunk_m);
  } else {
    uint64_t row_h_bytes = 0u;
    if (!checked_mul_u64(desc->H, eb, row_h_bytes) || row_h_bytes == 0u) return false;
    uint64_t est = kSwigluChunkTargetBytes / row_h_bytes;
    if (est < 64u) est = 64u;
    est = (est / 64u) * 64u;
    chunk_m = static_cast<uint32_t>(std::min<uint64_t>(desc->M, est));
  }
  if (chunk_m == 0u) return false;
  const uint32_t max_ch = std::max(desc->C, desc->H);
  const uint64_t max_chunk_u32 =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) / uint64_t(max_ch);
  if (max_chunk_u32 == 0u) return false;
  if (uint64_t(chunk_m) * uint64_t(max_ch) > std::numeric_limits<uint32_t>::max()) {
    chunk_m = static_cast<uint32_t>(std::min<uint64_t>(chunk_m, max_chunk_u32));
    if (chunk_m >= 64u) chunk_m = (chunk_m / 64u) * 64u;
  }
  if (chunk_m == 0u) return false;
  const bool multi_chunk_f32_dw =
      (desc->M > chunk_m) && (desc->dtype != AFM_METAL_DTYPE_FP32);

  uint64_t ch_mc = 0u, ch_mh = 0u, ch_dxn = 0u, ch_stats = 0u, part_c = 0u;
  const uint32_t num_parts = std::min<uint32_t>(kMaxLnBwdParts, std::max<uint32_t>(1u, (chunk_m + 63u) / 64u));
  if (!checked_mul3_u64(desc->M, desc->C, eb, plan.mc_bytes) ||
      !checked_mul3_u64(desc->H, desc->C, eb, plan.hc_bytes) ||
      !checked_mul3_u64(desc->H, desc->C, 4u, plan.hc_f32_bytes) ||
      !checked_mul_u64(desc->C, 4u, plan.c_f32_bytes) ||
      !checked_mul3_u64(chunk_m, desc->C, eb, ch_mc) ||
      !checked_mul3_u64(chunk_m, desc->H, eb, ch_mh) ||
      !checked_mul3_u64(chunk_m, desc->C, 4u, ch_dxn) ||
      !checked_mul_u64(chunk_m, 8u, ch_stats) ||
      !checked_mul3_u64(num_parts, desc->C, 4u, part_c) ||
      (uint64_t(desc->H) * uint64_t(desc->C) > std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  plan.eb = eb;
  plan.chunk_m = chunk_m;
  plan.num_parts = num_parts;
  plan.has_ln = has_ln;
  plan.has_ln_bias = has_ln_bias;
  plan.has_bias_down = has_bias_down;
  plan.multi_chunk_f32_dw = multi_chunk_f32_dw;

  uint64_t cur = 0u;
  if (!bump_alloc(cur, has_ln ? ch_mc : 0u, plan.xn_off, plan.xn_bytes) ||
      !bump_alloc(cur, ch_mh, plan.g_off, plan.g_bytes) ||
      !bump_alloc(cur, ch_mh, plan.v_off, plan.v_bytes) ||
      !bump_alloc(cur, ch_mh, plan.dh_off, plan.dh_bytes) ||
      !bump_alloc(cur, ch_dxn, plan.dxn_off, plan.dxn_bytes) ||
      !bump_alloc(cur, has_ln ? ch_stats : 0u, plan.stats_off, plan.stats_bytes) ||
      !bump_alloc(cur, has_ln ? part_c : 0u, plan.part_dg_off, plan.part_dg_bytes) ||
      !bump_alloc(cur, has_ln_bias ? part_c : 0u, plan.part_db_off, plan.part_db_bytes) ||
      !bump_alloc(cur, has_bias_down ? part_c : 0u, plan.part_bd_off, plan.part_bd_bytes) ||
      !bump_alloc(cur, multi_chunk_f32_dw ? plan.hc_f32_bytes : 0u, plan.dwg_f32_off, plan.dwg_f32_bytes) ||
      !bump_alloc(cur, multi_chunk_f32_dw ? plan.hc_f32_bytes : 0u, plan.dwv_f32_off, plan.dwv_f32_bytes) ||
      !bump_alloc(cur, multi_chunk_f32_dw ? plan.hc_f32_bytes : 0u, plan.dwd_f32_off, plan.dwd_f32_bytes)) {
    return false;
  }
  plan.total_scratch = cur;
  return true;
}

/* ------------------------------------------------------------------------- */
/* 4. TriMul Backward Plan (stage-aliased transient workspace)               */
/* ------------------------------------------------------------------------- */
struct TriMulBwdPlan {
  uint64_t eb = 0u;
  uint32_t M = 0u;
  uint32_t eff_chunk = 0u;
  uint32_t num_parts = 0u;
  bool is_incoming = false;
  bool has_mask = false;
  bool has_in_ln = false;
  bool has_in_ln_bias = false;
  bool has_out_ln = false;
  bool has_out_ln_bias = false;
  bool has_residual = false;
  bool need_xnorm = false;
  uint64_t mc_bytes = 0u;
  uint64_t mcm_bytes = 0u;
  uint64_t cmc_bytes = 0u;
  uint64_t cc_bytes = 0u;
  uint64_t m_f32_bytes = 0u;
  uint64_t c_f32_bytes = 0u;
  uint64_t cm_f32_bytes = 0u;
  uint64_t plane_bytes = 0u;
  /* Persistent slots */
  uint64_t xnorm_off = 0u, xnorm_bytes = 0u;
  uint64_t dxn_off = 0u, dxn_bytes = 0u;
  uint64_t dy_plane_off = 0u, dy_plane_bytes = 0u;
  uint64_t stats_off = 0u, stats_bytes = 0u;
  uint64_t part_dg_off = 0u, part_dg_bytes = 0u;
  uint64_t part_db_off = 0u, part_db_bytes = 0u;
  /* Stage-aliased transient base */
  uint64_t stage_base = 0u;
  /* Stage A (fwd recompute + Stage 3 bwd + plane_ln_bwd) */
  uint64_t sa_y_plane_off = 0u;
  uint64_t sa_y_ln_off = 0u;
  uint64_t sa_ab0_off = 0u;
  uint64_t sa_ab1_off = 0u;
  uint64_t sa_ab_bytes = 0u;
  /* Stage B (chunked Stage 2 bwd + Stage 1 bwd) */
  uint64_t sb_a_off = 0u;
  uint64_t sb_b_off = 0u;
  uint64_t sb_da_off = 0u;
  uint64_t sb_db_off = 0u;
  uint64_t total_scratch = 0u;
};

bool build_trimul_bwd_plan(const AfmMetalTriMulBwdDescV1* desc, TriMulBwdPlan& plan) {
  plan = TriMulBwdPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalTriMulBwdDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_TRIMUL_FULL_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = bwd_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->L == 0u || desc->C == 0u || desc->Cm == 0u) {
    return false;
  }
  const bool has_in_ln = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN) != 0u;
  const bool has_in_ln_bias = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS) != 0u;
  const bool has_out_ln = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN) != 0u;
  const bool has_out_ln_bias = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS) != 0u;
  if ((has_in_ln_bias && !has_in_ln) || (has_out_ln_bias && !has_out_ln)) return false;

  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t ll = 0u, m64 = 0u;
  if (!checked_mul_u64(desc->L, desc->L, ll) ||
      !checked_mul_u64(desc->B, ll, m64) ||
      m64 == 0u || m64 > max_i32 || desc->C > max_i32 || desc->Cm > max_i32) {
    return false;
  }
  uint32_t eff_chunk = desc->Cm;
  if (desc->c_chunk > 0u) {
    eff_chunk = std::min(desc->c_chunk, desc->Cm);
  } else if (desc->L >= 256u && desc->Cm >= 64u) {
    uint32_t q = (desc->Cm + 3u) / 4u;
    q = ((q + 31u) / 32u) * 32u;
    if (q < 32u) q = 32u;
    eff_chunk = std::min(q, desc->Cm);
  }
  uint64_t b_chunk = 0u;
  if (!checked_mul_u64(desc->B, eff_chunk, b_chunk) ||
      b_chunk > std::numeric_limits<uint32_t>::max()) {
    return false;
  }

  plan.eb = eb;
  plan.M = static_cast<uint32_t>(m64);
  plan.eff_chunk = eff_chunk;
  plan.num_parts = std::min<uint32_t>(kMaxLnBwdParts, std::max<uint32_t>(1u, (plan.M + 1023u) / 1024u));
  plan.is_incoming = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_INCOMING) != 0u;
  plan.has_mask = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK) != 0u;
  plan.has_in_ln = has_in_ln;
  plan.has_in_ln_bias = has_in_ln_bias;
  plan.has_out_ln = has_out_ln;
  plan.has_out_ln_bias = has_out_ln_bias;
  plan.has_residual = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL) != 0u;
  plan.need_xnorm = has_in_ln || plan.has_mask;

  uint64_t dxn_b = 0u, stats_b = 0u, part_b = 0u;
  const uint32_t max_c = std::max(desc->C, desc->Cm);
  if (!checked_mul3_u64(m64, desc->C, eb, plan.mc_bytes) ||
      !checked_mul3_u64(m64, desc->Cm, eb, plan.mcm_bytes) ||
      !checked_mul3_u64(desc->Cm, desc->C, eb, plan.cmc_bytes) ||
      !checked_mul3_u64(desc->C, desc->C, eb, plan.cc_bytes) ||
      !checked_mul_u64(m64, 4u, plan.m_f32_bytes) ||
      !checked_mul_u64(desc->C, 4u, plan.c_f32_bytes) ||
      !checked_mul_u64(desc->Cm, 4u, plan.cm_f32_bytes) ||
      !checked_mul3_u64(m64, eff_chunk, eb, plan.plane_bytes) ||
      !checked_mul3_u64(m64, desc->C, 4u, dxn_b) ||
      !checked_mul_u64(m64, 8u, stats_b) ||
      !checked_mul3_u64(plan.num_parts, max_c, 4u, part_b)) {
    return false;
  }

  const bool need_stats = has_in_ln || has_out_ln;
  const bool need_db_part = has_in_ln_bias || has_out_ln_bias;
  uint64_t cur = 0u;
  if (!bump_alloc(cur, plan.need_xnorm ? plan.mc_bytes : 0u, plan.xnorm_off, plan.xnorm_bytes) ||
      !bump_alloc(cur, dxn_b, plan.dxn_off, plan.dxn_bytes) ||
      !bump_alloc(cur, plan.mcm_bytes, plan.dy_plane_off, plan.dy_plane_bytes) ||
      !bump_alloc(cur, need_stats ? stats_b : 0u, plan.stats_off, plan.stats_bytes) ||
      !bump_alloc(cur, need_stats ? part_b : 0u, plan.part_dg_off, plan.part_dg_bytes) ||
      !bump_alloc(cur, need_db_part ? part_b : 0u, plan.part_db_off, plan.part_db_bytes)) {
    return false;
  }
  plan.stage_base = cur;

  plan.sa_ab_bytes = std::max(plan.plane_bytes, plan.mc_bytes);
  uint64_t sa_cur = cur, dummy_len = 0u;
  if (!bump_alloc(sa_cur, plan.mcm_bytes, plan.sa_y_plane_off, dummy_len) ||
      !bump_alloc(sa_cur, plan.mcm_bytes, plan.sa_y_ln_off, dummy_len) ||
      !bump_alloc(sa_cur, plan.sa_ab_bytes, plan.sa_ab0_off, dummy_len) ||
      !bump_alloc(sa_cur, plan.sa_ab_bytes, plan.sa_ab1_off, dummy_len)) {
    return false;
  }

  uint64_t sb_cur = cur;
  if (!bump_alloc(sb_cur, plan.plane_bytes, plan.sb_a_off, dummy_len) ||
      !bump_alloc(sb_cur, plan.plane_bytes, plan.sb_b_off, dummy_len) ||
      !bump_alloc(sb_cur, plan.plane_bytes, plan.sb_da_off, dummy_len) ||
      !bump_alloc(sb_cur, plan.plane_bytes, plan.sb_db_off, dummy_len)) {
    return false;
  }

  plan.total_scratch = std::max(sa_cur, sb_cur);
  return true;
}

}  // namespace

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points (9 symbols)                                   */
/* ------------------------------------------------------------------------- */
extern "C" {

const char* afm_metal_bwd_last_error_v1(void) {
  return g_bwd_last_error.c_str();
}

uint64_t afm_metal_triattn_bwd_scratch_bytes_v1(const AfmMetalTriAttnBwdDescV1* desc) {
  TriAttnBwdPlan plan{};
  return build_triattn_bwd_plan(desc, plan) ? plan.total_scratch : 0u;
}

AfmMetalStatusV1 afm_metal_triattn_bwd_v1(
    void* encoder_obj,
    const AfmMetalTriAttnBwdDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_encoder_device(encoder_obj, dev, enc)) return AFM_METAL_ERR_INVALID_ARG;

  TriAttnBwdPlan plan{};
  if (!build_triattn_bwd_plan(desc, plan)) {
    set_error("Invalid descriptor or unsupported shape in afm_metal_triattn_bwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool write_dq = (desc->d_q.buffer != nullptr);
  const bool write_dk = (desc->d_k.buffer != nullptr);
  const bool write_dv = (desc->d_v.buffer != nullptr);
  const bool write_db = (desc->d_pair_bias.buffer != nullptr);
  const bool write_dg = (desc->d_gate.buffer != nullptr);
  if ((write_db && !plan.has_bias) || (write_dg && !plan.has_gate)) {
    set_error("d_pair_bias/d_gate requested without corresponding HAS_BIAS/HAS_GATE flag");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!span_covers(desc->q, plan.qkv_bytes, plan.eb, "q") ||
      !span_covers(desc->k, plan.qkv_bytes, plan.eb, "k") ||
      !span_covers(desc->v, plan.qkv_bytes, plan.eb, "v") ||
      !span_opt_covers(desc->pair_bias, plan.has_bias, plan.bias_bytes, plan.eb, "pair_bias") ||
      !span_opt_covers(desc->mask, plan.has_mask, plan.mask_bytes, 4u, "mask") ||
      !span_opt_covers(desc->gate, plan.has_gate, plan.qkv_bytes, plan.eb, "gate") ||
      !span_covers(desc->out, plan.qkv_bytes, plan.eb, "out") ||
      !span_covers(desc->lse, plan.lse_bytes, 4u, "lse") ||
      !span_covers(desc->d_out, plan.qkv_bytes, plan.eb, "d_out") ||
      !span_opt_covers(desc->d_q, false, plan.qkv_bytes, plan.eb, "d_q") ||
      !span_opt_covers(desc->d_k, false, plan.qkv_bytes, plan.eb, "d_k") ||
      !span_opt_covers(desc->d_v, false, plan.qkv_bytes, plan.eb, "d_v") ||
      !span_opt_covers(desc->d_pair_bias, false, plan.bias_bytes, plan.eb, "d_pair_bias") ||
      !span_opt_covers(desc->d_gate, false, plan.qkv_bytes, plan.eb, "d_gate")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (!write_dq && !write_dk && !write_dv && !write_db && !write_dg) return AFM_METAL_OK;

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 err_st = AFM_METAL_OK;
  if (!align_scratch_arena(desc->scratch, plan.total_scratch, arena, err_st)) return err_st;

  const AfmMetalSpanV1 inputs[] = {
      desc->q, desc->k, desc->v, desc->pair_bias, desc->mask,
      desc->gate, desc->out, desc->lse, desc->d_out};
  const AfmMetalSpanV1 outputs[] = {
      desc->d_q, desc->d_k, desc->d_v, desc->d_pair_bias, desc->d_gate};
  if (!check_no_output_overlap(outputs, 5, inputs, 9, arena)) return AFM_METAL_ERR_INVALID_ARG;

  const char* sfx = bwd_dtype_suffix(desc->dtype);
  id<MTLComputePipelineState> prep_pso =
      get_sg_pso(dev, std::string("afm_bwd_triattn_prep_") + sfx, 128u);
  if (prep_pso == nil) return AFM_METAL_ERR_COMPILE;

  id<MTLComputePipelineState> dq_pso = nil;
  id<MTLComputePipelineState> dkv_pso = nil;
  id<MTLComputePipelineState> db_red_pso = nil;
  if (write_dq || write_db) {
    dq_pso = get_dual_pso(dev, desc->dtype, "afm_triattn_dq_db", 128u);
    if (dq_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  if (write_db) {
    db_red_pso = get_sg_pso(dev, std::string("afm_bwd_triattn_db_reduce_") + sfx, 128u);
    if (db_red_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  if (write_dk || write_dv) {
    dkv_pso = get_dual_pso(dev, desc->dtype, "afm_triattn_dkv", 128u);
    if (dkv_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  const AfmMetalSpanV1 drow = span_slice(arena, plan.drow_off, plan.drow_bytes);
  const AfmMetalSpanV1 da_buf = plan.has_gate ? span_slice(arena, plan.da_off, plan.da_bytes) : desc->d_out;
  const AfmMetalSpanV1 dbslab = plan.has_bias ? span_slice(arena, plan.dbslab_off, plan.dbslab_bytes) : span_empty();

  // Stage 0: prep (exact zero-division sigmoid gate identity).
  {
    AfmBwdPrepParamsGpu pp{};
    pp.num_rows = plan.num_rows;
    pp.D = desc->D;
    pp.has_gate = plan.has_gate ? 1u : 0u;
    pp.write_dgate = write_dg ? 1u : 0u;
    [enc setComputePipelineState:prep_pso];
    bind_span(enc, desc->out, 0);
    bind_span(enc, desc->d_out, 1);
    bind_span(enc, desc->lse, 2);
    bind_span_or_dummy(enc, plan.has_gate ? desc->gate : span_empty(), 3, dev);
    bind_span_or_dummy(enc, plan.has_gate ? da_buf : span_empty(), 4, dev);
    bind_span_or_dummy(enc, write_dg ? desc->d_gate : span_empty(), 5, dev);
    bind_span(enc, drow, 6);
    [enc setBytes:&pp length:sizeof(pp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(plan.num_rows) + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  TriAttnBwdParamsGpu tp{};
  tp.B = desc->B;
  tp.L = desc->L;
  tp.H = desc->H;
  tp.D = desc->D;
  tp.flags = desc->flags;
  tp.S = plan.S;
  tp.write_dq = write_dq ? 1u : 0u;
  tp.write_db = write_db ? 1u : 0u;
  tp.scale = (desc->scale != 0.0f) ? desc->scale : (1.0f / std::sqrt(static_cast<float>(desc->D)));
  tp.write_dk = write_dk ? 1u : 0u;
  tp.write_dv = write_dv ? 1u : 0u;

  const NSUInteger tiles = (NSUInteger(desc->L) + 31u) / 32u;
  const NSUInteger bh = NSUInteger(desc->B) * NSUInteger(desc->H);

  // Stage 1: dQ + zero-atomic deterministic dBslab.
  if (write_dq || write_db) {
    [enc setComputePipelineState:dq_pso];
    bind_span(enc, desc->q, 0);
    bind_span(enc, desc->k, 1);
    bind_span(enc, desc->v, 2);
    bind_span(enc, da_buf, 3);
    bind_span_or_dummy(enc, plan.has_bias ? desc->pair_bias : span_empty(), 4, dev);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 5, dev);
    bind_span(enc, desc->lse, 6);
    bind_span(enc, drow, 7);
    bind_span_or_dummy(enc, write_dq ? desc->d_q : span_empty(), 8, dev);
    bind_span_or_dummy(enc, write_db ? dbslab : span_empty(), 9, dev);
    [enc setBytes:&tp length:sizeof(tp) atIndex:10];
    const NSUInteger gy = write_db ? NSUInteger(plan.S) : NSUInteger(desc->L);
    [enc dispatchThreadgroups:MTLSizeMake(tiles, gy, bh)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // Stage 1b: deterministic ascending slab reduction into d_pair_bias.
  if (write_db) {
    [enc setComputePipelineState:db_red_pso];
    bind_span(enc, dbslab, 0);
    bind_span(enc, desc->d_pair_bias, 1);
    [enc setBytes:&tp length:sizeof(tp) atIndex:2];
    const NSUInteger ll_tiles = (NSUInteger(desc->L) * NSUInteger(desc->L) + 127u) / 128u;
    [enc dispatchThreadgroups:MTLSizeMake(ll_tiles, bh, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // Stage 2: exclusive key-tile owner dK & dV (zero atomics).
  if (write_dk || write_dv) {
    [enc setComputePipelineState:dkv_pso];
    bind_span(enc, desc->q, 0);
    bind_span(enc, desc->k, 1);
    bind_span(enc, desc->v, 2);
    bind_span(enc, da_buf, 3);
    bind_span_or_dummy(enc, plan.has_bias ? desc->pair_bias : span_empty(), 4, dev);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 5, dev);
    bind_span(enc, desc->lse, 6);
    bind_span(enc, drow, 7);
    bind_span_or_dummy(enc, write_dk ? desc->d_k : span_empty(), 8, dev);
    bind_span_or_dummy(enc, write_dv ? desc->d_v : span_empty(), 9, dev);
    [enc setBytes:&tp length:sizeof(tp) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(tiles, NSUInteger(desc->L), bh)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  return AFM_METAL_OK;
}

uint64_t afm_metal_single_apb_bwd_scratch_bytes_v1(const AfmMetalSingleApbBwdDescV1* desc) {
  SapbBwdPlan plan{};
  return build_sapb_bwd_plan(desc, plan) ? plan.total_scratch : 0u;
}

AfmMetalStatusV1 afm_metal_single_apb_bwd_v1(
    void* encoder_obj,
    const AfmMetalSingleApbBwdDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_encoder_device(encoder_obj, dev, enc)) return AFM_METAL_ERR_INVALID_ARG;

  SapbBwdPlan plan{};
  if (!build_sapb_bwd_plan(desc, plan)) {
    set_error("Invalid descriptor or unsupported shape in afm_metal_single_apb_bwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool write_dq = (desc->d_q.buffer != nullptr);
  const bool write_dk = (desc->d_k.buffer != nullptr);
  const bool write_dv = (desc->d_v.buffer != nullptr);
  const bool write_db = (desc->d_pair_bias.buffer != nullptr);
  const bool write_dg = (desc->d_gate.buffer != nullptr);
  if ((write_db && !plan.has_bias) || (write_dg && !plan.has_gate)) {
    set_error("d_pair_bias/d_gate requested without corresponding HAS_BIAS/HAS_GATE flag");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!span_covers(desc->q, plan.qkv_bytes, plan.eb, "q") ||
      !span_covers(desc->k, plan.qkv_bytes, plan.eb, "k") ||
      !span_covers(desc->v, plan.qkv_bytes, plan.eb, "v") ||
      !span_opt_covers(desc->pair_bias, plan.has_bias, plan.bias_bytes, plan.eb, "pair_bias") ||
      !span_opt_covers(desc->seq_mask, plan.has_mask, plan.mask_bytes, 4u, "seq_mask") ||
      !span_opt_covers(desc->gate, plan.has_gate, plan.qkv_bytes, plan.eb, "gate") ||
      !span_covers(desc->out, plan.qkv_bytes, plan.eb, "out") ||
      !span_covers(desc->lse, plan.lse_bytes, 4u, "lse") ||
      !span_covers(desc->d_out, plan.qkv_bytes, plan.eb, "d_out") ||
      !span_opt_covers(desc->d_q, false, plan.qkv_bytes, plan.eb, "d_q") ||
      !span_opt_covers(desc->d_k, false, plan.qkv_bytes, plan.eb, "d_k") ||
      !span_opt_covers(desc->d_v, false, plan.qkv_bytes, plan.eb, "d_v") ||
      !span_opt_covers(desc->d_pair_bias, false, plan.bias_bytes, plan.eb, "d_pair_bias") ||
      !span_opt_covers(desc->d_gate, false, plan.qkv_bytes, plan.eb, "d_gate")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (!write_dq && !write_dk && !write_dv && !write_db && !write_dg) return AFM_METAL_OK;

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 err_st = AFM_METAL_OK;
  if (!align_scratch_arena(desc->scratch, plan.total_scratch, arena, err_st)) return err_st;

  const AfmMetalSpanV1 inputs[] = {
      desc->q, desc->k, desc->v, desc->pair_bias, desc->seq_mask,
      desc->gate, desc->out, desc->lse, desc->d_out};
  const AfmMetalSpanV1 outputs[] = {
      desc->d_q, desc->d_k, desc->d_v, desc->d_pair_bias, desc->d_gate};
  if (!check_no_output_overlap(outputs, 5, inputs, 9, arena)) return AFM_METAL_ERR_INVALID_ARG;

  const char* sfx = bwd_dtype_suffix(desc->dtype);
  id<MTLComputePipelineState> prep_pso =
      get_sg_pso(dev, std::string("afm_bwd_sapb_prep_") + sfx, 128u);
  if (prep_pso == nil) return AFM_METAL_ERR_COMPILE;

  id<MTLComputePipelineState> dq_pso = nil;
  id<MTLComputePipelineState> dkv_pso = nil;
  if (write_dq || write_db) {
    dq_pso = get_dual_sapb_pso(dev, desc->dtype, desc->D, false, 128u);
    if (dq_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  if (write_dk || write_dv) {
    dkv_pso = get_dual_sapb_pso(dev, desc->dtype, desc->D, true, 128u);
    if (dkv_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  const AfmMetalSpanV1 drow = span_slice(arena, plan.drow_off, plan.drow_bytes);
  const AfmMetalSpanV1 da_buf = plan.has_gate ? span_slice(arena, plan.da_off, plan.da_bytes) : desc->d_out;

  {
    AfmBwdPrepParamsGpu pp{};
    pp.num_rows = plan.num_rows;
    pp.D = desc->D;
    pp.has_gate = plan.has_gate ? 1u : 0u;
    pp.write_dgate = write_dg ? 1u : 0u;
    [enc setComputePipelineState:prep_pso];
    bind_span(enc, desc->out, 0);
    bind_span(enc, desc->d_out, 1);
    bind_span(enc, desc->lse, 2);
    bind_span_or_dummy(enc, plan.has_gate ? desc->gate : span_empty(), 3, dev);
    bind_span_or_dummy(enc, plan.has_gate ? da_buf : span_empty(), 4, dev);
    bind_span_or_dummy(enc, write_dg ? desc->d_gate : span_empty(), 5, dev);
    bind_span(enc, drow, 6);
    [enc setBytes:&pp length:sizeof(pp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(plan.num_rows) + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  SingleApbBwdParamsGpu sp{};
  sp.B = desc->B;
  sp.L = desc->L;
  sp.H = desc->H;
  sp.D = desc->D;
  sp.flags = desc->flags;
  sp.write_dq = write_dq ? 1u : 0u;
  sp.write_db = write_db ? 1u : 0u;
  sp.scale = (desc->scale != 0.0f) ? desc->scale : (1.0f / std::sqrt(static_cast<float>(desc->D)));
  sp.write_dk = write_dk ? 1u : 0u;
  sp.write_dv = write_dv ? 1u : 0u;

  const NSUInteger tiles = (NSUInteger(desc->L) + 31u) / 32u;
  if (write_dq || write_db) {
    [enc setComputePipelineState:dq_pso];
    bind_span(enc, desc->q, 0);
    bind_span(enc, desc->k, 1);
    bind_span(enc, desc->v, 2);
    bind_span(enc, da_buf, 3);
    bind_span_or_dummy(enc, plan.has_bias ? desc->pair_bias : span_empty(), 4, dev);
    bind_span_or_dummy(enc, plan.has_mask ? desc->seq_mask : span_empty(), 5, dev);
    bind_span(enc, desc->lse, 6);
    bind_span(enc, drow, 7);
    bind_span_or_dummy(enc, write_dq ? desc->d_q : span_empty(), 8, dev);
    bind_span_or_dummy(enc, write_db ? desc->d_pair_bias : span_empty(), 9, dev);
    [enc setBytes:&sp length:sizeof(sp) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(tiles, NSUInteger(desc->H), NSUInteger(desc->B))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }
  if (write_dk || write_dv) {
    [enc setComputePipelineState:dkv_pso];
    bind_span(enc, desc->q, 0);
    bind_span(enc, desc->k, 1);
    bind_span(enc, desc->v, 2);
    bind_span(enc, da_buf, 3);
    bind_span_or_dummy(enc, plan.has_bias ? desc->pair_bias : span_empty(), 4, dev);
    bind_span_or_dummy(enc, plan.has_mask ? desc->seq_mask : span_empty(), 5, dev);
    bind_span(enc, desc->lse, 6);
    bind_span(enc, drow, 7);
    bind_span_or_dummy(enc, write_dk ? desc->d_k : span_empty(), 8, dev);
    bind_span_or_dummy(enc, write_dv ? desc->d_v : span_empty(), 9, dev);
    [enc setBytes:&sp length:sizeof(sp) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(tiles, NSUInteger(desc->H), NSUInteger(desc->B))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  return AFM_METAL_OK;
}

uint64_t afm_metal_pair_swiglu_bwd_scratch_bytes_v1(const AfmMetalPairSwigluBwdDescV1* desc) {
  PairSwigluBwdPlan plan{};
  return build_pair_swiglu_bwd_plan(desc, plan) ? plan.total_scratch : 0u;
}

AfmMetalStatusV1 afm_metal_pair_swiglu_bwd_v1(
    void* encoder_obj,
    const AfmMetalPairSwigluBwdDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_encoder_device(encoder_obj, dev, enc)) return AFM_METAL_ERR_INVALID_ARG;

  PairSwigluBwdPlan plan{};
  if (!build_pair_swiglu_bwd_plan(desc, plan)) {
    set_error("Invalid descriptor or unsupported shape in afm_metal_pair_swiglu_bwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool want_dx = (desc->d_x.buffer != nullptr);
  const bool want_dwg = (desc->d_w_gate.buffer != nullptr);
  const bool want_dwv = (desc->d_w_val.buffer != nullptr);
  const bool want_dwd = (desc->d_w_down.buffer != nullptr);
  const bool want_dbd = (desc->d_b_down.buffer != nullptr);
  const bool want_dlng = (desc->d_ln_g.buffer != nullptr);
  const bool want_dlnb = (desc->d_ln_b.buffer != nullptr);
  if ((want_dbd && !plan.has_bias_down) ||
      (want_dlng && !plan.has_ln) ||
      (want_dlnb && !plan.has_ln_bias)) {
    set_error("Optional gradient buffer requested without matching descriptor flag");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!span_covers(desc->x, plan.mc_bytes, plan.eb, "x") ||
      !span_opt_covers(desc->ln_g, plan.has_ln, plan.c_f32_bytes, 4u, "ln_g") ||
      !span_opt_covers(desc->ln_b, plan.has_ln_bias, plan.c_f32_bytes, 4u, "ln_b") ||
      !span_covers(desc->w_gate, plan.hc_bytes, plan.eb, "w_gate") ||
      !span_covers(desc->w_val, plan.hc_bytes, plan.eb, "w_val") ||
      !span_covers(desc->w_down, plan.hc_bytes, plan.eb, "w_down") ||
      !span_covers(desc->d_out, plan.mc_bytes, plan.eb, "d_out") ||
      !span_opt_covers(desc->d_x, false, plan.mc_bytes, plan.eb, "d_x") ||
      !span_opt_covers(desc->d_w_gate, false, plan.hc_bytes, plan.eb, "d_w_gate") ||
      !span_opt_covers(desc->d_w_val, false, plan.hc_bytes, plan.eb, "d_w_val") ||
      !span_opt_covers(desc->d_w_down, false, plan.hc_bytes, plan.eb, "d_w_down") ||
      !span_opt_covers(desc->d_b_down, false, plan.c_f32_bytes, 4u, "d_b_down") ||
      !span_opt_covers(desc->d_ln_g, false, plan.c_f32_bytes, 4u, "d_ln_g") ||
      !span_opt_covers(desc->d_ln_b, false, plan.c_f32_bytes, 4u, "d_ln_b")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  const bool need_compute = want_dx || want_dwg || want_dwv || want_dwd || want_dlng || want_dlnb;
  if (!need_compute && !want_dbd) return AFM_METAL_OK;

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 err_st = AFM_METAL_OK;
  if (!align_scratch_arena(desc->scratch, plan.total_scratch, arena, err_st)) return err_st;

  const AfmMetalSpanV1 inputs[] = {
      desc->x, desc->ln_g, desc->ln_b, desc->w_gate, desc->w_val, desc->w_down, desc->d_out};
  const AfmMetalSpanV1 outputs[] = {
      desc->d_x, desc->d_w_gate, desc->d_w_val, desc->d_w_down, desc->d_b_down, desc->d_ln_g, desc->d_ln_b};
  if (!check_no_output_overlap(outputs, 7, inputs, 7, arena)) return AFM_METAL_ERR_INVALID_ARG;

  const char* sfx = bwd_dtype_suffix(desc->dtype);
  id<MTLComputePipelineState> nn_pso = nil, nn_f32_pso = nil, tn_pso = nil, tn_f32_pso = nil, nt_pso = nil;
  id<MTLComputePipelineState> ln_fwd_pso = nil, ln_dx_pso = nil, ln_dgb_pso = nil;
  id<MTLComputePipelineState> act_pso = nil, cast_pso = nil, sum_pso = nil, red_pso = nil;

  if (need_compute) {
    nn_pso = get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_nn", 128u);
    nt_pso = get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_nt", 128u);
    act_pso = get_sg_pso(dev, std::string("afm_bwd_swiglu_act_") + sfx, 128u);
    if (nn_pso == nil || nt_pso == nil || act_pso == nil) return AFM_METAL_ERR_COMPILE;
    if (want_dwg || want_dwv || want_dwd) {
      if (plan.multi_chunk_f32_dw) {
        tn_f32_pso = get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_tn_f32out", 128u);
        cast_pso = get_sg_pso(dev, std::string("afm_bwd_cast_f32_to_") + sfx, 128u);
        if (tn_f32_pso == nil || cast_pso == nil) return AFM_METAL_ERR_COMPILE;
      } else {
        tn_pso = get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_tn", 128u);
        if (tn_pso == nil) return AFM_METAL_ERR_COMPILE;
      }
    }
    if (want_dx || want_dlng || want_dlnb) {
      nn_f32_pso = get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_nn_f32out", 128u);
      if (nn_f32_pso == nil) return AFM_METAL_ERR_COMPILE;
    }
    if (plan.has_ln) {
      ln_fwd_pso = get_sg_pso(dev, std::string("afm_bwd_ln_2pass_") + sfx, 128u);
      if (ln_fwd_pso == nil) return AFM_METAL_ERR_COMPILE;
      if (want_dx || want_dlng || want_dlnb) {
        ln_dx_pso = get_sg_pso(dev, std::string("afm_bwd_ln_dx_") + sfx, 128u);
        if (ln_dx_pso == nil) return AFM_METAL_ERR_COMPILE;
      }
      if (want_dlng || want_dlnb) {
        ln_dgb_pso = get_sg_pso(dev, std::string("afm_bwd_ln_dgb_partials_") + sfx, 128u);
        if (ln_dgb_pso == nil) return AFM_METAL_ERR_COMPILE;
      }
    } else if (want_dx && cast_pso == nil) {
      cast_pso = get_sg_pso(dev, std::string("afm_bwd_cast_f32_to_") + sfx, 128u);
      if (cast_pso == nil) return AFM_METAL_ERR_COMPILE;
    }
  }
  if (want_dbd) {
    sum_pso = get_sg_pso(dev, std::string("afm_bwd_sum_rows_partials_") + sfx, 128u);
    if (sum_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  if (want_dbd || want_dlng || want_dlnb) {
    red_pso = get_sg_pso(dev, "afm_bwd_reduce_partials_f32", 128u);
    if (red_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  const uint32_t M = desc->M, C = desc->C, H = desc->H;
  const AfmMetalSpanV1 xn_buf = plan.has_ln ? span_slice(arena, plan.xn_off, plan.xn_bytes) : span_empty();
  const AfmMetalSpanV1 g_buf = span_slice(arena, plan.g_off, plan.g_bytes);
  const AfmMetalSpanV1 v_buf = span_slice(arena, plan.v_off, plan.v_bytes);
  const AfmMetalSpanV1 dh_buf = span_slice(arena, plan.dh_off, plan.dh_bytes);
  const AfmMetalSpanV1 dxn_f32 = span_slice(arena, plan.dxn_off, plan.dxn_bytes);
  const AfmMetalSpanV1 stats = plan.has_ln ? span_slice(arena, plan.stats_off, plan.stats_bytes) : span_empty();
  const AfmMetalSpanV1 part_dg = plan.has_ln ? span_slice(arena, plan.part_dg_off, plan.part_dg_bytes) : span_empty();
  const AfmMetalSpanV1 part_db = plan.has_ln_bias ? span_slice(arena, plan.part_db_off, plan.part_db_bytes) : span_empty();
  const AfmMetalSpanV1 part_bd = plan.has_bias_down ? span_slice(arena, plan.part_bd_off, plan.part_bd_bytes) : span_empty();
  const AfmMetalSpanV1 dwg_f32 = plan.multi_chunk_f32_dw ? span_slice(arena, plan.dwg_f32_off, plan.dwg_f32_bytes) : span_empty();
  const AfmMetalSpanV1 dwv_f32 = plan.multi_chunk_f32_dw ? span_slice(arena, plan.dwv_f32_off, plan.dwv_f32_bytes) : span_empty();
  const AfmMetalSpanV1 dwd_f32 = plan.multi_chunk_f32_dw ? span_slice(arena, plan.dwd_f32_off, plan.dwd_f32_bytes) : span_empty();
  id<MTLComputePipelineState> dw_pso = plan.multi_chunk_f32_dw ? tn_f32_pso : tn_pso;

  for (uint32_t m0 = 0u; m0 < M; m0 += plan.chunk_m) {
    const uint32_t cur_m = std::min(plan.chunk_m, M - m0);
    const bool accum = (m0 > 0u);
    const uint64_t mc_off = uint64_t(m0) * uint64_t(C) * plan.eb;
    const uint64_t mc_len = uint64_t(cur_m) * uint64_t(C) * plan.eb;
    const uint64_t mh_len = uint64_t(cur_m) * uint64_t(H) * plan.eb;
    const AfmMetalSpanV1 x_c = span_slice(desc->x, mc_off, mc_len);
    const AfmMetalSpanV1 do_c = span_slice(desc->d_out, mc_off, mc_len);
    const AfmMetalSpanV1 dx_c = want_dx ? span_slice(desc->d_x, mc_off, mc_len) : span_empty();

    if (want_dbd) {
      AfmBwdLnParamsGpu lp{};
      lp.M = cur_m; lp.C = C; lp.num_parts = plan.num_parts;
      lp.flags = accum ? kBwdLnFlagAccumParts : 0u;
      [enc setComputePipelineState:sum_pso];
      bind_span(enc, do_c, 0);
      bind_span(enc, part_bd, 1);
      [enc setBytes:&lp length:sizeof(lp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(C) + 31u) / 32u, plan.num_parts, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
      maybe_concurrent_barrier(enc);
    }

    if (!need_compute) continue;

    AfmMetalSpanV1 xn_c = x_c;
    if (plan.has_ln) {
      xn_c = span_slice(xn_buf, 0u, mc_len);
      AfmBwdLnParamsGpu lp{};
      lp.M = cur_m; lp.C = C;
      lp.flags = kBwdLnFlagHasLn | (plan.has_ln_bias ? kBwdLnFlagHasLnBias : 0u);
      lp.eps = eff_eps;
      [enc setComputePipelineState:ln_fwd_pso];
      bind_span(enc, x_c, 0);
      bind_span(enc, desc->ln_g, 1);
      bind_span_or_dummy(enc, plan.has_ln_bias ? desc->ln_b : span_empty(), 2, dev);
      bind_span(enc, xn_c, 3);
      [enc setBytes:&lp length:sizeof(lp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(cur_m) + 3u) / 4u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);
    }

    const AfmMetalSpanV1 g_c = span_slice(g_buf, 0u, mh_len);
    const AfmMetalSpanV1 v_c = span_slice(v_buf, 0u, mh_len);
    const AfmMetalSpanV1 dh_c = span_slice(dh_buf, 0u, mh_len);

    // d_h = d_out @ W_down (NN)
    encode_bwd_gemm(enc, nn_pso, do_c, desc->w_down, dh_c, cur_m, H, C, C, H, H, false);
    // Recompute g = xn @ W_gate^T and v = xn @ W_val^T (NT)
    encode_bwd_gemm(enc, nt_pso, xn_c, desc->w_gate, g_c, cur_m, H, C, C, C, H, false);
    encode_bwd_gemm(enc, nt_pso, xn_c, desc->w_val, v_c, cur_m, H, C, C, C, H, false);

    // In-place SwiGLU activation backward: dh -> h, g -> dg, v -> dv.
    {
      const uint32_t n_elems = cur_m * H;
      [enc setComputePipelineState:act_pso];
      bind_span(enc, g_c, 0);
      bind_span(enc, v_c, 1);
      bind_span(enc, dh_c, 2);
      [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(n_elems) + 127u) / 128u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);
    }

    if (want_dwd) {
      encode_bwd_gemm(enc, dw_pso, do_c, dh_c,
                      plan.multi_chunk_f32_dw ? dwd_f32 : desc->d_w_down,
                      C, H, cur_m, C, H, H, accum);
    }
    if (want_dwg) {
      encode_bwd_gemm(enc, dw_pso, g_c, xn_c,
                      plan.multi_chunk_f32_dw ? dwg_f32 : desc->d_w_gate,
                      H, C, cur_m, H, C, C, accum);
    }
    if (want_dwv) {
      encode_bwd_gemm(enc, dw_pso, v_c, xn_c,
                      plan.multi_chunk_f32_dw ? dwv_f32 : desc->d_w_val,
                      H, C, cur_m, H, C, C, accum);
    }

    if (want_dx || want_dlng || want_dlnb) {
      const AfmMetalSpanV1 dxn_c = span_slice(dxn_f32, 0u, uint64_t(cur_m) * uint64_t(C) * 4u);
      encode_bwd_gemm(enc, nn_f32_pso, g_c, desc->w_gate, dxn_c, cur_m, C, H, H, C, C, false);
      encode_bwd_gemm(enc, nn_f32_pso, v_c, desc->w_val, dxn_c, cur_m, C, H, H, C, C, true);

      if (plan.has_ln) {
        const bool need_stats = (want_dlng || want_dlnb);
        AfmBwdLnParamsGpu lp{};
        lp.M = cur_m; lp.C = C; lp.num_parts = plan.num_parts;
        lp.flags = kBwdLnFlagHasLn |
                   (want_dx ? kBwdLnFlagWriteDx : 0u) |
                   (need_stats ? kBwdLnFlagWriteStats : 0u);
        lp.eps = eff_eps;
        [enc setComputePipelineState:ln_dx_pso];
        bind_span(enc, x_c, 0);
        bind_span(enc, dxn_c, 1);
        bind_span(enc, desc->ln_g, 2);
        bind_span_or_dummy(enc, span_empty(), 3, dev);
        bind_span_or_dummy(enc, span_empty(), 4, dev);
        bind_span_or_dummy(enc, want_dx ? dx_c : span_empty(), 5, dev);
        bind_span_or_dummy(enc, need_stats ? stats : span_empty(), 6, dev);
        [enc setBytes:&lp length:sizeof(lp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(cur_m) + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_concurrent_barrier(enc);

        if (need_stats) {
          lp.flags = (accum ? kBwdLnFlagAccumParts : 0u) | (want_dlnb ? kBwdLnFlagWriteDb : 0u);
          [enc setComputePipelineState:ln_dgb_pso];
          bind_span(enc, x_c, 0);
          bind_span(enc, dxn_c, 1);
          bind_span(enc, stats, 2);
          bind_span_or_dummy(enc, span_empty(), 3, dev);
          bind_span(enc, part_dg, 4);
          bind_span_or_dummy(enc, want_dlnb ? part_db : span_empty(), 5, dev);
          [enc setBytes:&lp length:sizeof(lp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(C) + 31u) / 32u, plan.num_parts, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
          maybe_concurrent_barrier(enc);
        }
      } else if (want_dx) {
        const uint32_t n_elems = cur_m * C;
        [enc setComputePipelineState:cast_pso];
        bind_span(enc, dxn_c, 0);
        bind_span(enc, dx_c, 1);
        [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(n_elems) + 127u) / 128u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_concurrent_barrier(enc);
      }
    }
  }

  if (plan.multi_chunk_f32_dw && (want_dwg || want_dwv || want_dwd)) {
    const uint32_t hc_elems = H * C;
    auto cast_dw = [&](const AfmMetalSpanV1& src_f32, const AfmMetalSpanV1& dst_t) {
      [enc setComputePipelineState:cast_pso];
      bind_span(enc, src_f32, 0);
      bind_span(enc, dst_t, 1);
      [enc setBytes:&hc_elems length:sizeof(hc_elems) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(hc_elems) + 127u) / 128u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);
    };
    if (want_dwd) cast_dw(dwd_f32, desc->d_w_down);
    if (want_dwg) cast_dw(dwg_f32, desc->d_w_gate);
    if (want_dwv) cast_dw(dwv_f32, desc->d_w_val);
  }
  if (want_dbd) encode_reduce_partials(enc, red_pso, part_bd, desc->d_b_down, C, plan.num_parts);
  if (want_dlng) encode_reduce_partials(enc, red_pso, part_dg, desc->d_ln_g, C, plan.num_parts);
  if (want_dlnb) encode_reduce_partials(enc, red_pso, part_db, desc->d_ln_b, C, plan.num_parts);

  return AFM_METAL_OK;
}

uint64_t afm_metal_trimul_bwd_scratch_bytes_v1(const AfmMetalTriMulBwdDescV1* desc) {
  TriMulBwdPlan plan{};
  return build_trimul_bwd_plan(desc, plan) ? plan.total_scratch : 0u;
}

AfmMetalStatusV1 afm_metal_trimul_bwd_v1(
    void* encoder_obj,
    const AfmMetalTriMulBwdDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_encoder_device(encoder_obj, dev, enc)) return AFM_METAL_ERR_INVALID_ARG;

  TriMulBwdPlan plan{};
  if (!build_trimul_bwd_plan(desc, plan)) {
    set_error("Invalid descriptor or unsupported shape in afm_metal_trimul_bwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool want_dz = (desc->d_z_in.buffer != nullptr);
  const bool want_dwa = (desc->d_w_a.buffer != nullptr);
  const bool want_dwga = (desc->d_w_ga.buffer != nullptr);
  const bool want_dwb = (desc->d_w_b.buffer != nullptr);
  const bool want_dwgb = (desc->d_w_gb.buffer != nullptr);
  const bool want_dwo = (desc->d_w_out.buffer != nullptr);
  const bool want_dwg = (desc->d_w_g.buffer != nullptr);
  const bool want_dln_ig = (desc->d_ln_in_g.buffer != nullptr);
  const bool want_dln_ib = (desc->d_ln_in_b.buffer != nullptr);
  const bool want_dln_og = (desc->d_ln_out_g.buffer != nullptr);
  const bool want_dln_ob = (desc->d_ln_out_b.buffer != nullptr);

  if ((want_dln_ig && !plan.has_in_ln) || (want_dln_ib && !plan.has_in_ln_bias) ||
      (want_dln_og && !plan.has_out_ln) || (want_dln_ob && !plan.has_out_ln_bias)) {
    set_error("d_ln_* requested without matching HAS_*_LN flag");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!span_covers(desc->z_in, plan.mc_bytes, plan.eb, "z_in") ||
      !span_opt_covers(desc->mask, plan.has_mask, plan.m_f32_bytes, 4u, "mask") ||
      !span_opt_covers(desc->ln_in_g, plan.has_in_ln, plan.c_f32_bytes, 4u, "ln_in_g") ||
      !span_opt_covers(desc->ln_in_b, plan.has_in_ln_bias, plan.c_f32_bytes, 4u, "ln_in_b") ||
      !span_covers(desc->w_a, plan.cmc_bytes, plan.eb, "w_a") ||
      !span_covers(desc->w_ga, plan.cmc_bytes, plan.eb, "w_ga") ||
      !span_covers(desc->w_b, plan.cmc_bytes, plan.eb, "w_b") ||
      !span_covers(desc->w_gb, plan.cmc_bytes, plan.eb, "w_gb") ||
      !span_opt_covers(desc->ln_out_g, plan.has_out_ln, plan.cm_f32_bytes, 4u, "ln_out_g") ||
      !span_opt_covers(desc->ln_out_b, plan.has_out_ln_bias, plan.cm_f32_bytes, 4u, "ln_out_b") ||
      !span_covers(desc->w_out, plan.cmc_bytes, plan.eb, "w_out") ||
      !span_covers(desc->w_g, plan.cc_bytes, plan.eb, "w_g") ||
      !span_covers(desc->d_out, plan.mc_bytes, plan.eb, "d_out") ||
      !span_opt_covers(desc->d_z_in, false, plan.mc_bytes, plan.eb, "d_z_in") ||
      !span_opt_covers(desc->d_w_a, false, plan.cmc_bytes, plan.eb, "d_w_a") ||
      !span_opt_covers(desc->d_w_ga, false, plan.cmc_bytes, plan.eb, "d_w_ga") ||
      !span_opt_covers(desc->d_w_b, false, plan.cmc_bytes, plan.eb, "d_w_b") ||
      !span_opt_covers(desc->d_w_gb, false, plan.cmc_bytes, plan.eb, "d_w_gb") ||
      !span_opt_covers(desc->d_w_out, false, plan.cmc_bytes, plan.eb, "d_w_out") ||
      !span_opt_covers(desc->d_w_g, false, plan.cc_bytes, plan.eb, "d_w_g") ||
      !span_opt_covers(desc->d_ln_in_g, false, plan.c_f32_bytes, 4u, "d_ln_in_g") ||
      !span_opt_covers(desc->d_ln_in_b, false, plan.c_f32_bytes, 4u, "d_ln_in_b") ||
      !span_opt_covers(desc->d_ln_out_g, false, plan.cm_f32_bytes, 4u, "d_ln_out_g") ||
      !span_opt_covers(desc->d_ln_out_b, false, plan.cm_f32_bytes, 4u, "d_ln_out_b")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (!want_dz && !want_dwa && !want_dwga && !want_dwb && !want_dwgb &&
      !want_dwo && !want_dwg && !want_dln_ig && !want_dln_ib && !want_dln_og && !want_dln_ob) {
    return AFM_METAL_OK;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 err_st = AFM_METAL_OK;
  if (!align_scratch_arena(desc->scratch, plan.total_scratch, arena, err_st)) return err_st;

  const AfmMetalSpanV1 inputs[] = {
      desc->z_in, desc->mask, desc->ln_in_g, desc->ln_in_b,
      desc->w_a, desc->w_ga, desc->w_b, desc->w_gb,
      desc->ln_out_g, desc->ln_out_b, desc->w_out, desc->w_g, desc->d_out};
  const AfmMetalSpanV1 outputs[] = {
      desc->d_z_in, desc->d_w_a, desc->d_w_ga, desc->d_w_b, desc->d_w_gb,
      desc->d_w_out, desc->d_w_g, desc->d_ln_in_g, desc->d_ln_in_b,
      desc->d_ln_out_g, desc->d_ln_out_b};
  if (!check_no_output_overlap(outputs, 11, inputs, 13, arena)) return AFM_METAL_ERR_INVALID_ARG;

  const char* sfx = bwd_dtype_suffix(desc->dtype);
  id<MTLComputePipelineState> sanitize_pso = nil;
  if (plan.need_xnorm) {
    sanitize_pso = get_sg_pso(dev, std::string("afm_trimul_bwd_sanitize_ln_") + sfx, 128u);
    if (sanitize_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  id<MTLComputePipelineState> plane_ln_fwd_pso =
      get_sg_pso(dev, std::string("afm_trimul_bwd_plane_ln_fwd_") + sfx, 128u);
  id<MTLComputePipelineState> plane_ln_bwd_pso =
      get_sg_pso(dev, std::string("afm_trimul_bwd_plane_ln_bwd_") + sfx, 128u);
  id<MTLComputePipelineState> proj_fwd_pso =
      get_dual_pso(dev, desc->dtype, "afm_trimul_proj_fwd", 128u);
  id<MTLComputePipelineState> contract_fwd_pso =
      get_dual_pso(dev, desc->dtype, "afm_trimul_contract_fwd", 128u);
  id<MTLComputePipelineState> out_bwd_pso =
      get_dual_pso(dev, desc->dtype, "afm_trimul_out_bwd", 128u);
  id<MTLComputePipelineState> contract_bwd_pso =
      get_dual_pso(dev, desc->dtype, "afm_trimul_contract_bwd", 128u);
  id<MTLComputePipelineState> proj_bwd_pso =
      get_dual_pso(dev, desc->dtype, "afm_trimul_proj_bwd_plane", 128u);
  id<MTLComputePipelineState> nn_pso =
      get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_nn", 128u);
  id<MTLComputePipelineState> nn_f32_pso =
      get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_nn_f32out", 128u);
  if (plane_ln_fwd_pso == nil || plane_ln_bwd_pso == nil || proj_fwd_pso == nil ||
      contract_fwd_pso == nil || out_bwd_pso == nil || contract_bwd_pso == nil ||
      proj_bwd_pso == nil || nn_pso == nil || nn_f32_pso == nil) {
    return AFM_METAL_ERR_COMPILE;
  }

  id<MTLComputePipelineState> tn_pso = nil;
  if (want_dwa || want_dwga || want_dwb || want_dwgb || want_dwo || want_dwg) {
    tn_pso = get_dual_pso(dev, desc->dtype, "afm_bwd_gemm_tn", 128u);
    if (tn_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  id<MTLComputePipelineState> plane_dgb_pso = nil, ln_dx_pso = nil, ln_dgb_pso = nil, red_pso = nil;
  const bool need_out_dgb = plan.has_out_ln && (want_dln_og || want_dln_ob);
  const bool need_in_dgb = plan.has_in_ln && (want_dln_ig || want_dln_ib);
  if (need_out_dgb) {
    plane_dgb_pso = get_sg_pso(dev, std::string("afm_trimul_bwd_plane_ln_dgb_partials_") + sfx, 128u);
    if (plane_dgb_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  if (want_dz || need_in_dgb) {
    ln_dx_pso = get_sg_pso(dev, std::string("afm_bwd_ln_dx_") + sfx, 128u);
    if (ln_dx_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  if (need_in_dgb) {
    ln_dgb_pso = get_sg_pso(dev, std::string("afm_bwd_ln_dgb_partials_") + sfx, 128u);
    if (ln_dgb_pso == nil) return AFM_METAL_ERR_COMPILE;
  }
  if (need_out_dgb || need_in_dgb) {
    red_pso = get_sg_pso(dev, "afm_bwd_reduce_partials_f32", 128u);
    if (red_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  const uint32_t M = plan.M, C = desc->C, Cm = desc->Cm;
  const float eps_in = (desc->eps_in > 0.0f) ? desc->eps_in : 1e-5f;
  const float eps_out = (desc->eps_out > 0.0f) ? desc->eps_out : 1e-5f;

  const AfmMetalSpanV1 x_in = plan.need_xnorm
      ? span_slice(arena, plan.xnorm_off, plan.xnorm_bytes) : desc->z_in;
  const AfmMetalSpanV1 dxn_f32 = span_slice(arena, plan.dxn_off, plan.dxn_bytes);
  const AfmMetalSpanV1 dy_plane = span_slice(arena, plan.dy_plane_off, plan.dy_plane_bytes);
  const AfmMetalSpanV1 stats = (plan.has_in_ln || plan.has_out_ln)
      ? span_slice(arena, plan.stats_off, plan.stats_bytes) : span_empty();
  const AfmMetalSpanV1 part_dg = (plan.has_in_ln || plan.has_out_ln)
      ? span_slice(arena, plan.part_dg_off, plan.part_dg_bytes) : span_empty();
  const AfmMetalSpanV1 part_db = (plan.has_in_ln_bias || plan.has_out_ln_bias)
      ? span_slice(arena, plan.part_db_off, plan.part_db_bytes) : span_empty();

  // Stage A aliased views.
  const AfmMetalSpanV1 y_plane = span_slice(arena, plan.sa_y_plane_off, plan.mcm_bytes);
  const AfmMetalSpanV1 y_ln = span_slice(arena, plan.sa_y_ln_off, plan.mcm_bytes);
  const AfmMetalSpanV1 sa_a = span_slice(arena, plan.sa_ab0_off, plan.plane_bytes);
  const AfmMetalSpanV1 sa_b = span_slice(arena, plan.sa_ab1_off, plan.plane_bytes);
  const AfmMetalSpanV1 d_proj = span_slice(arena, plan.sa_ab0_off, plan.mc_bytes);
  const AfmMetalSpanV1 d_g = span_slice(arena, plan.sa_ab1_off, plan.mc_bytes);

  // Stage B aliased views.
  const AfmMetalSpanV1 sb_a = span_slice(arena, plan.sb_a_off, plan.plane_bytes);
  const AfmMetalSpanV1 sb_b = span_slice(arena, plan.sb_b_off, plan.plane_bytes);
  const AfmMetalSpanV1 sb_da = span_slice(arena, plan.sb_da_off, plan.plane_bytes);
  const AfmMetalSpanV1 sb_db = span_slice(arena, plan.sb_db_off, plan.plane_bytes);

  AfmTriMulBwdParamsGpu tp_base{};
  tp_base.B = desc->B; tp_base.L = desc->L; tp_base.C = C; tp_base.Cm = Cm;
  tp_base.c_start = 0u; tp_base.c_chunk = plan.eff_chunk;
  tp_base.flags = desc->flags;
  tp_base.eps_in = eps_in; tp_base.eps_out = eps_out;

  const NSUInteger m_tiles = (NSUInteger(M) + 63u) / 64u;
  const NSUInteger l_tiles = (NSUInteger(desc->L) + 63u) / 64u;
  const NSUInteger ll_tiles = (NSUInteger(desc->L) * NSUInteger(desc->L) + 31u) / 32u;

  // 1. Sanitize + optional input LN recompute.
  if (plan.need_xnorm) {
    [enc setComputePipelineState:sanitize_pso];
    bind_span(enc, desc->z_in, 0);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 1, dev);
    bind_span_or_dummy(enc, plan.has_in_ln ? desc->ln_in_g : span_empty(), 2, dev);
    bind_span_or_dummy(enc, plan.has_in_ln_bias ? desc->ln_in_b : span_empty(), 3, dev);
    bind_span(enc, x_in, 4);
    [enc setBytes:&tp_base length:sizeof(tp_base) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(M) + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // 2. Forward quarter-blocked recompute -> y_plane[B, Cm, L, L].
  for (uint32_t c_start = 0u; c_start < Cm; c_start += plan.eff_chunk) {
    const uint32_t cur = std::min(plan.eff_chunk, Cm - c_start);
    AfmTriMulBwdParamsGpu tp = tp_base;
    tp.c_start = c_start; tp.c_chunk = cur;
    [enc setComputePipelineState:proj_fwd_pso];
    bind_span(enc, x_in, 0);
    bind_span(enc, desc->w_a, 1); bind_span(enc, desc->w_ga, 2);
    bind_span(enc, desc->w_b, 3); bind_span(enc, desc->w_gb, 4);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 5, dev);
    bind_span(enc, sa_a, 6); bind_span(enc, sa_b, 7);
    [enc setBytes:&tp length:sizeof(tp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(cur) + 31u) / 32u, m_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    [enc setComputePipelineState:contract_fwd_pso];
    bind_span(enc, sa_a, 0); bind_span(enc, sa_b, 1); bind_span(enc, y_plane, 2);
    [enc setBytes:&tp length:sizeof(tp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(l_tiles, l_tiles, NSUInteger(desc->B) * NSUInteger(cur))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // 3. Plane-to-channel output LN recompute -> y_ln[M, Cm].
  [enc setComputePipelineState:plane_ln_fwd_pso];
  bind_span(enc, y_plane, 0);
  bind_span_or_dummy(enc, plan.has_out_ln ? desc->ln_out_g : span_empty(), 1, dev);
  bind_span_or_dummy(enc, plan.has_out_ln_bias ? desc->ln_out_b : span_empty(), 2, dev);
  bind_span(enc, y_ln, 3);
  [enc setBytes:&tp_base length:sizeof(tp_base) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(ll_tiles, NSUInteger(desc->B), 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);

  // 4. Stage 3 backward: out = (y_ln @ W_out^T) * sig(x_in @ W_g^T) (+ z_in).
  [enc setComputePipelineState:out_bwd_pso];
  bind_span(enc, y_ln, 0); bind_span(enc, x_in, 1);
  bind_span(enc, desc->w_out, 2); bind_span(enc, desc->w_g, 3);
  bind_span(enc, desc->d_out, 4); bind_span(enc, d_proj, 5); bind_span(enc, d_g, 6);
  [enc setBytes:&tp_base length:sizeof(tp_base) atIndex:7];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(C) + 63u) / 64u, m_tiles, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);

  // 5-6. Optional d_w_out and d_w_g.
  if (want_dwo) encode_bwd_gemm(enc, tn_pso, d_proj, y_ln, desc->d_w_out, C, Cm, M, C, Cm, Cm, false);
  if (want_dwg) encode_bwd_gemm(enc, tn_pso, d_g, x_in, desc->d_w_g, C, C, M, C, C, C, false);

  // 7-8. dy_ln (reuses y_ln slot) = d_proj @ W_out; dxn_f32 = d_g @ W_g.
  encode_bwd_gemm(enc, nn_pso, d_proj, desc->w_out, y_ln, M, Cm, C, C, Cm, Cm, false);
  encode_bwd_gemm(enc, nn_f32_pso, d_g, desc->w_g, dxn_f32, M, C, C, C, C, C, false);

  // 9. Plane-to-channel output LN backward -> persistent dy_plane[B, Cm, L, L].
  {
    const uint32_t ws_flag = need_out_dgb ? 1u : 0u;
    [enc setComputePipelineState:plane_ln_bwd_pso];
    bind_span(enc, y_plane, 0);
    bind_span(enc, y_ln, 1);  // holds dy_ln
    bind_span_or_dummy(enc, plan.has_out_ln ? desc->ln_out_g : span_empty(), 2, dev);
    bind_span(enc, dy_plane, 3);
    bind_span_or_dummy(enc, need_out_dgb ? stats : span_empty(), 4, dev);
    [enc setBytes:&tp_base length:sizeof(tp_base) atIndex:5];
    [enc setBytes:&ws_flag length:sizeof(ws_flag) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(ll_tiles, NSUInteger(desc->B), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // 10. Optional d_ln_out_g / d_ln_out_b deterministic 2-stage reduction.
  if (need_out_dgb) {
    AfmBwdLnParamsGpu lp{};
    lp.M = M; lp.C = Cm; lp.num_parts = plan.num_parts;
    lp.flags = want_dln_ob ? kBwdLnFlagWriteDb : 0u;
    lp.B = desc->B; lp.L = desc->L;
    [enc setComputePipelineState:plane_dgb_pso];
    bind_span(enc, y_plane, 0);
    bind_span(enc, y_ln, 1);  // holds dy_ln
    bind_span(enc, stats, 2);
    bind_span(enc, part_dg, 3);
    bind_span_or_dummy(enc, want_dln_ob ? part_db : span_empty(), 4, dev);
    [enc setBytes:&lp length:sizeof(lp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(Cm) + 3u) / 4u, plan.num_parts, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    if (want_dln_og) encode_reduce_partials(enc, red_pso, part_dg, desc->d_ln_out_g, Cm, plan.num_parts);
    if (want_dln_ob) encode_reduce_partials(enc, red_pso, part_db, desc->d_ln_out_b, Cm, plan.num_parts);
  }

  // 11-12. Stage B chunk loop: contraction bwd + proj bwd -> dxn_f32 & d_w_{a,ga,b,gb}.
  for (uint32_t c_start = 0u; c_start < Cm; c_start += plan.eff_chunk) {
    const uint32_t cur = std::min(plan.eff_chunk, Cm - c_start);
    const uint64_t cur_plane_bytes = uint64_t(M) * uint64_t(cur) * plan.eb;
    const uint64_t w_off = uint64_t(c_start) * uint64_t(C) * plan.eb;
    const uint64_t w_len = uint64_t(cur) * uint64_t(C) * plan.eb;
    const AfmMetalSpanV1 wa_c = span_slice(desc->w_a, w_off, w_len);
    const AfmMetalSpanV1 wga_c = span_slice(desc->w_ga, w_off, w_len);
    const AfmMetalSpanV1 wb_c = span_slice(desc->w_b, w_off, w_len);
    const AfmMetalSpanV1 wgb_c = span_slice(desc->w_gb, w_off, w_len);
    const AfmMetalSpanV1 a_c = span_slice(sb_a, 0u, cur_plane_bytes);
    const AfmMetalSpanV1 b_c = span_slice(sb_b, 0u, cur_plane_bytes);
    const AfmMetalSpanV1 da_c = span_slice(sb_da, 0u, cur_plane_bytes);
    const AfmMetalSpanV1 db_c = span_slice(sb_db, 0u, cur_plane_bytes);

    AfmTriMulBwdParamsGpu tp = tp_base;
    tp.c_start = c_start; tp.c_chunk = cur;
    const NSUInteger c_tiles = (NSUInteger(cur) + 31u) / 32u;

    [enc setComputePipelineState:proj_fwd_pso];
    bind_span(enc, x_in, 0);
    bind_span(enc, desc->w_a, 1); bind_span(enc, desc->w_ga, 2);
    bind_span(enc, desc->w_b, 3); bind_span(enc, desc->w_gb, 4);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 5, dev);
    bind_span(enc, a_c, 6); bind_span(enc, b_c, 7);
    [enc setBytes:&tp length:sizeof(tp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(c_tiles, m_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    [enc setComputePipelineState:contract_bwd_pso];
    bind_span(enc, dy_plane, 0); bind_span(enc, a_c, 1); bind_span(enc, b_c, 2);
    bind_span(enc, da_c, 3); bind_span(enc, db_c, 4);
    [enc setBytes:&tp length:sizeof(tp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(l_tiles, l_tiles, NSUInteger(desc->B) * NSUInteger(cur))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    // Branch A (a_c/b_c slots now free, reused as row-major dp_a/dg_a).
    [enc setComputePipelineState:proj_bwd_pso];
    bind_span(enc, x_in, 0); bind_span(enc, desc->w_a, 1); bind_span(enc, desc->w_ga, 2);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 3, dev);
    bind_span(enc, da_c, 4); bind_span(enc, a_c, 5); bind_span(enc, b_c, 6);
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(c_tiles, m_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    encode_bwd_gemm(enc, nn_f32_pso, a_c, wa_c, dxn_f32, M, C, cur, cur, C, C, true);
    encode_bwd_gemm(enc, nn_f32_pso, b_c, wga_c, dxn_f32, M, C, cur, cur, C, C, true);
    if (want_dwa) encode_bwd_gemm(enc, tn_pso, a_c, x_in, span_slice(desc->d_w_a, w_off, w_len), cur, C, M, cur, C, C, false);
    if (want_dwga) encode_bwd_gemm(enc, tn_pso, b_c, x_in, span_slice(desc->d_w_ga, w_off, w_len), cur, C, M, cur, C, C, false);

    // Branch B (reuse a_c/b_c slots as dp_b/dg_b).
    [enc setComputePipelineState:proj_bwd_pso];
    bind_span(enc, x_in, 0); bind_span(enc, desc->w_b, 1); bind_span(enc, desc->w_gb, 2);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 3, dev);
    bind_span(enc, db_c, 4); bind_span(enc, a_c, 5); bind_span(enc, b_c, 6);
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(c_tiles, m_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    encode_bwd_gemm(enc, nn_f32_pso, a_c, wb_c, dxn_f32, M, C, cur, cur, C, C, true);
    encode_bwd_gemm(enc, nn_f32_pso, b_c, wgb_c, dxn_f32, M, C, cur, cur, C, C, true);
    if (want_dwb) encode_bwd_gemm(enc, tn_pso, a_c, x_in, span_slice(desc->d_w_b, w_off, w_len), cur, C, M, cur, C, C, false);
    if (want_dwgb) encode_bwd_gemm(enc, tn_pso, b_c, x_in, span_slice(desc->d_w_gb, w_off, w_len), cur, C, M, cur, C, C, false);
  }

  // 13-14. Input LayerNorm backward (+ mask 0*NaN safety + optional residual skip).
  if (want_dz || need_in_dgb) {
    AfmBwdLnParamsGpu lp{};
    lp.M = M; lp.C = C; lp.num_parts = plan.num_parts;
    lp.flags = (plan.has_in_ln ? kBwdLnFlagHasLn : 0u) |
               (plan.has_mask ? kBwdLnFlagHasMask : 0u) |
               (plan.has_residual ? kBwdLnFlagAddResidual : 0u) |
               (want_dz ? kBwdLnFlagWriteDx : 0u) |
               (need_in_dgb ? kBwdLnFlagWriteStats : 0u);
    lp.eps = eps_in;
    [enc setComputePipelineState:ln_dx_pso];
    bind_span(enc, desc->z_in, 0);
    bind_span(enc, dxn_f32, 1);
    bind_span_or_dummy(enc, plan.has_in_ln ? desc->ln_in_g : span_empty(), 2, dev);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 3, dev);
    bind_span_or_dummy(enc, plan.has_residual ? desc->d_out : span_empty(), 4, dev);
    bind_span_or_dummy(enc, want_dz ? desc->d_z_in : span_empty(), 5, dev);
    bind_span_or_dummy(enc, need_in_dgb ? stats : span_empty(), 6, dev);
    [enc setBytes:&lp length:sizeof(lp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(M) + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  if (need_in_dgb) {
    AfmBwdLnParamsGpu lp{};
    lp.M = M; lp.C = C; lp.num_parts = plan.num_parts;
    lp.flags = (plan.has_mask ? kBwdLnFlagHasMask : 0u) |
               (want_dln_ib ? kBwdLnFlagWriteDb : 0u);
    [enc setComputePipelineState:ln_dgb_pso];
    bind_span(enc, desc->z_in, 0);
    bind_span(enc, dxn_f32, 1);
    bind_span(enc, stats, 2);
    bind_span_or_dummy(enc, plan.has_mask ? desc->mask : span_empty(), 3, dev);
    bind_span(enc, part_dg, 4);
    bind_span_or_dummy(enc, want_dln_ib ? part_db : span_empty(), 5, dev);
    [enc setBytes:&lp length:sizeof(lp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(C) + 31u) / 32u, plan.num_parts, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    maybe_concurrent_barrier(enc);

    if (want_dln_ig) encode_reduce_partials(enc, red_pso, part_dg, desc->d_ln_in_g, C, plan.num_parts);
    if (want_dln_ib) encode_reduce_partials(enc, red_pso, part_db, desc->d_ln_in_b, C, plan.num_parts);
  }

  return AFM_METAL_OK;
}

}  // extern "C"
