/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Native Apple Silicon Metal Wave 3A MSA Module & Template Pair Stack engine:
 *   - afm_metal_opm_v1 / afm_metal_opm_scratch_bytes_v1
 *   - afm_metal_msa_pwa_v1 / afm_metal_msa_pwa_scratch_bytes_v1
 *   - afm_metal_msa_attn_v1 / afm_metal_msa_attn_scratch_bytes_v1
 *   - afm_metal_msa_stack_v1 / afm_metal_msa_stack_scratch_bytes_v1
 *   - afm_metal_template_stack_v1 / afm_metal_template_stack_scratch_bytes_v1
 *
 * Self-contained regarding its own dual M4/SG shader libraries
 * (`kernels/afm_msa_template_m4.metal` and `kernels/afm_msa_template_sg.metal`),
 * cached under a `std::shared_mutex` via `afm_metal_caps.h`, while reusing
 * exported C-ABI primitives from `afm_metal_v1.h` (`afm_metal_gemm_v1`,
 * `afm_metal_layernorm_v1`, `afm_metal_trimul_full_v1`,
 * `afm_metal_triattn_fwd_v1`, `afm_metal_pair_swiglu_v1`,
 * `afm_metal_pair_relu_v1`).
 *
 * Encodes strictly onto the caller-borrowed id<MTLComputeCommandEncoder>:
 * NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_caps.h"
#include "../afm_metal_msa_v1.h"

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
constexpr uint64_t kOpmMaxPRawBytes = 8ull * 1024ull * 1024ull;
constexpr uint32_t kDefaultChunkS = 64u;
constexpr uint32_t kPwaMaxPairChunkRows = 16384u;

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

static inline void maybe_concurrent_barrier_void(void* enc) {
  maybe_concurrent_barrier((__bridge id<MTLComputeCommandEncoder>)enc);
}

/* ------------------------------------------------------------------------- */
/* GPU parameter structs (byte-exact with afm_msa_template_{m4,sg}.metal)    */
/* ------------------------------------------------------------------------- */
struct AfmOpmContractParamsGpu {
  uint32_t Ma;
  uint32_t Nb;
  uint32_t R;
  uint32_t accum;
};
static_assert(sizeof(AfmOpmContractParamsGpu) == 16u, "AfmOpmContractParamsGpu size");

struct AfmOpmGatherParamsGpu {
  uint32_t B;
  uint32_t S;
  uint32_t L;
  uint32_t C;
  uint32_t b;
  uint32_t s0;
  uint32_t R;
  uint32_t t0;
  uint32_t T_len;
  uint32_t flags;
  float    eps;
  uint32_t pad0;
};
static_assert(sizeof(AfmOpmGatherParamsGpu) == 48u, "AfmOpmGatherParamsGpu size");

struct AfmOpmDenomParamsGpu {
  uint32_t S;
  uint32_t L;
  uint32_t b;
  uint32_t s0;
  uint32_t R;
  uint32_t i0;
  uint32_t i_cur;
  uint32_t j0;
  uint32_t j_cur;
  uint32_t accum;
  float    opm_eps;
  float    inv_jc;
};
static_assert(sizeof(AfmOpmDenomParamsGpu) == 48u, "AfmOpmDenomParamsGpu size");

struct AfmOpmPostParamsGpu {
  uint32_t L;
  uint32_t C_o;
  uint32_t C_z;
  uint32_t b;
  uint32_t i0;
  uint32_t i_cur;
  uint32_t j0;
  uint32_t j_cur;
  uint32_t flags;
  float    const_denom;
  float    inv_jc;
  float    inv_co;
  float    inv_co2;
  float    inv_cz;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(AfmOpmPostParamsGpu) == 64u, "AfmOpmPostParamsGpu size");

struct AfmPwaContractParamsGpu {
  uint32_t L;
  uint32_t R;
  uint32_t H;
  uint32_t D;
  uint32_t N;
  uint32_t HD;
  float    inv_D;
  uint32_t pad0;
};
static_assert(sizeof(AfmPwaContractParamsGpu) == 32u, "AfmPwaContractParamsGpu size");

struct AfmPwaPairParamsGpu {
  uint32_t L;
  uint32_t C_z;
  uint32_t H;
  uint32_t b;
  uint32_t i0;
  uint32_t i_cur;
  uint32_t flags;
  float    eps;
};
static_assert(sizeof(AfmPwaPairParamsGpu) == 32u, "AfmPwaPairParamsGpu size");

struct AfmPwaPackParamsGpu {
  uint32_t L;
  uint32_t R;
  uint32_t H;
  uint32_t D;
  uint32_t b;
  uint32_t has_seq_mask;
  float    inv_D;
  float    inv_H;
  float    inv_L;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AfmPwaPackParamsGpu) == 48u, "AfmPwaPackParamsGpu size");

struct AfmPwaMaskParamsGpu {
  uint32_t S;
  uint32_t L;
  uint32_t C;
  uint32_t b;
  uint32_t s0;
  uint32_t R;
  uint32_t flags;
  float    inv_C;
  float    inv_L;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AfmPwaMaskParamsGpu) == 48u, "AfmPwaMaskParamsGpu size");

struct AfmMsaAttnParamsGpu {
  uint32_t B;
  uint32_t S;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t flags;
  float    scale;
  uint32_t pad0;
};
static_assert(sizeof(AfmMsaAttnParamsGpu) == 32u, "AfmMsaAttnParamsGpu size");

struct AfmTmplTailParamsGpu {
  uint32_t L;
  uint32_t C_t;
  uint32_t b;
  uint32_t N_tmpl;
  uint32_t t_idx;
  uint32_t flags;
  float    eps;
  float    inv_denom;
  float    inv_ct;
  uint32_t pad0;
};
static_assert(sizeof(AfmTmplTailParamsGpu) == 40u, "AfmTmplTailParamsGpu size");

/* ------------------------------------------------------------------------- */
/* Thread-local error reporting & library cache                              */
/* ------------------------------------------------------------------------- */
thread_local std::string g_msa_last_error;

struct MsaLibEntry {
  id<MTLLibrary> lib = nil;
  NSString* cache_key = nil;
  std::string kernels_dir;
  bool attempted = false;
};

struct MsaDeviceCache {
  AfmMetalDeviceCapsV1 caps{};
  bool caps_queried = false;
  MsaLibEntry sg{};
  MsaLibEntry m4{};
  id<MTLBuffer> dummy_zero = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
};

struct MsaGlobalState {
  std::shared_mutex rw_mu;
  std::unordered_map<std::string, MsaDeviceCache> devices;
};

MsaGlobalState& msa_state() {
  static MsaGlobalState s;
  return s;
}

void clear_error() {
  g_msa_last_error.clear();
}

void set_error(const std::string& msg) {
  g_msa_last_error = msg;
}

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
  if (env_dir != nullptr && env_dir[0] != '\0') {
    return std::string(env_dir);
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_msa_last_error_v1), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    const auto slash = p.find_last_of('/');
    if (slash != std::string::npos) {
      return p.substr(0, slash) + "/kernels";
    }
  }
  return std::string();
}

id<MTLBuffer> get_dummy_zero_buffer(id<MTLDevice> dev) {
  const std::string dkey = device_cache_key(dev);
  {
    std::shared_lock<std::shared_mutex> slk(msa_state().rw_mu);
    auto it = msa_state().devices.find(dkey);
    if (it != msa_state().devices.end() && it->second.dummy_zero != nil) {
      return it->second.dummy_zero;
    }
  }
  std::unique_lock<std::shared_mutex> ulk(msa_state().rw_mu);
  MsaDeviceCache& c = msa_state().devices[dkey];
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
    std::shared_lock<std::shared_mutex> slk(msa_state().rw_mu);
    auto it = msa_state().devices.find(dkey);
    if (it != msa_state().devices.end() && it->second.caps_queried) {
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
  std::unique_lock<std::shared_mutex> ulk(msa_state().rw_mu);
  MsaDeviceCache& c = msa_state().devices[dkey];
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

LibHandle get_msa_library(id<MTLDevice> dev, bool is_m4) {
  const std::string kdir = resolve_kernels_dir();
  if (kdir.empty()) {
    if (!is_m4) set_error("Unable to resolve kernels directory (set AFM_METAL_KERNELS_DIR)");
    return LibHandle{};
  }
  const std::string dkey = device_cache_key(dev);
  {
    std::shared_lock<std::shared_mutex> slk(msa_state().rw_mu);
    auto it = msa_state().devices.find(dkey);
    if (it != msa_state().devices.end()) {
      const MsaLibEntry& e = is_m4 ? it->second.m4 : it->second.sg;
      if (e.attempted && e.kernels_dir == kdir) {
        return LibHandle{e.lib, e.cache_key};
      }
    }
  }

  id<MTLLibrary> compiled_lib = nil;
  NSString* compiled_key = nil;
  @autoreleasepool {
    const std::string path =
        kdir + (is_m4 ? "/afm_msa_template_m4.metal" : "/afm_msa_template_sg.metal");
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
          set_error_nsstring("Failed to compile afm_msa_template_sg.metal", comp_err);
        }
      }
    } else if (!is_m4) {
      set_error("Missing afm_msa_template_sg.metal in " + kdir);
    }
  }

  std::unique_lock<std::shared_mutex> ulk(msa_state().rw_mu);
  MsaDeviceCache& c = msa_state().devices[dkey];
  MsaLibEntry& e = is_m4 ? c.m4 : c.sg;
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
    std::shared_lock<std::shared_mutex> slk(msa_state().rw_mu);
    auto dit = msa_state().devices.find(dkey);
    if (dit != msa_state().devices.end()) {
      auto pit = dit->second.psos.find(pkey);
      if (pit != dit->second.psos.end()) return pit->second;
    }
  }
  NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSString* pso_err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lh.lib, ns_name, (lh.cache_key != nil) ? lh.cache_key : @"", &pso_err);
  if (pso == nil) {
    if (!quiet) {
      set_error_nsstring(("Failed to build pipeline for " + fn_name).c_str(), pso_err);
    }
    return nil;
  }
  std::unique_lock<std::shared_mutex> ulk(msa_state().rw_mu);
  MsaDeviceCache& c = msa_state().devices[dkey];
  auto [it, inserted] = c.psos.emplace(pkey, pso);
  return inserted ? pso : it->second;
}

const char* msa_dtype_suffix(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return "f32";
    case AFM_METAL_DTYPE_FP16: return "f16";
    case AFM_METAL_DTYPE_BF16: return "bf16";
    default: return nullptr;
  }
}

uint64_t msa_dtype_elem_bytes(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return 4u;
    case AFM_METAL_DTYPE_FP16: return 2u;
    case AFM_METAL_DTYPE_BF16: return 2u;
    default: return 0u;
  }
}

id<MTLComputePipelineState> get_sg_pso(
    id<MTLDevice> dev,
    const std::string& fn_name,
    NSUInteger min_tpg) {
  LibHandle sg = get_msa_library(dev, /*is_m4=*/false);
  if (sg.lib == nil) return nil;
  id<MTLComputePipelineState> pso = get_pso_for_lib(dev, sg, fn_name, /*is_m4=*/false, /*quiet=*/false);
  if (pso == nil) return nil;
  if (pso.maxTotalThreadsPerThreadgroup < min_tpg) {
    set_error("maxTotalThreadsPerThreadgroup too small for " + fn_name);
    return nil;
  }
  return pso;
}

id<MTLComputePipelineState> get_dual_pso(
    id<MTLDevice> dev,
    uint32_t dtype,
    const char* base_name,
    NSUInteger min_tpg,
    bool* out_is_m4 = nullptr) {
  if (out_is_m4 != nullptr) *out_is_m4 = false;
  const char* sfx = msa_dtype_suffix(dtype);
  if (sfx == nullptr) {
    set_error("Unsupported dtype");
    return nil;
  }
  if (device_supports_m4_dtype(dev, dtype)) {
    LibHandle m4 = get_msa_library(dev, /*is_m4=*/true);
    if (m4.lib != nil) {
      const std::string m4_name = std::string(base_name) + "_m4_" + sfx;
      id<MTLComputePipelineState> pso =
          get_pso_for_lib(dev, m4, m4_name, /*is_m4=*/true, /*quiet=*/true);
      if (pso != nil && pso.maxTotalThreadsPerThreadgroup >= min_tpg) {
        if (out_is_m4 != nullptr) *out_is_m4 = true;
        return pso;
      }
    }
  }
  return get_sg_pso(dev, std::string(base_name) + "_sg_" + sfx, min_tpg);
}

/* ------------------------------------------------------------------------- */
/* Overflow-checked arithmetic, span bounds & overlap guards                 */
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
  const uint64_t rem = n & (kWsAlign - 1u);
  if (rem == 0u) {
    out = n;
    return true;
  }
  return checked_add_u64(n, kWsAlign - rem, out);
}

bool bump_alloc(uint64_t& cursor, uint64_t bytes, uint64_t& off_out, uint64_t& len_out) {
  uint64_t aln = 0u;
  uint64_t next = 0u;
  if (!checked_align_up_256(bytes, aln) || !checked_add_u64(cursor, aln, next)) {
    return false;
  }
  off_out = cursor;
  len_out = bytes;
  cursor = next;
  return true;
}

AfmMetalSpanV1 span_empty() {
  return AfmMetalSpanV1{nullptr, 0u, 0u};
}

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

bool span_opt_covers(
    const AfmMetalSpanV1& s,
    bool required,
    uint64_t need_bytes,
    uint64_t align_bytes,
    const char* name) {
  if (!required && s.buffer == nullptr) return true;
  return span_covers(s, need_bytes, align_bytes, name);
}

bool spans_equal(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
  return a.buffer != nullptr && a.buffer == b.buffer &&
         a.offset == b.offset && a.bytes == b.bytes;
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
  id<MTLDevice> enc_dev = enc.device;
  if (enc_dev != nil && enc_dev != dev) {
    set_error("MTLComputeCommandEncoder device does not match mtl_device");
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
    set_error("NULL scratch/workspace buffer");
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

/* ------------------------------------------------------------------------- */
/* Shared C-ABI forwarding helpers (matching afm_metal_pairformer.mm)        */
/* ------------------------------------------------------------------------- */
AfmMetalStatusV1 call_ln(
    void* enc,
    uint32_t dtype,
    uint32_t M,
    uint32_t C,
    float eps,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& gamma,
    const AfmMetalSpanV1& beta,
    const AfmMetalSpanV1& out) {
  if (gamma.buffer == nullptr) {
    set_error("Missing LayerNorm gamma");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_beta = (beta.buffer != nullptr);
  AfmMetalLayerNormDescV1 d{};
  d.abi_version = AFM_METAL_ABI_VERSION;
  d.struct_size = sizeof(d);
  d.M = M;
  d.C = C;
  d.dtype = dtype;
  d.flags = has_beta ? AFM_METAL_LN_FLAG_HAS_BIAS : 0u;
  d.eps = eps;
  d.x = x;
  d.gamma = gamma;
  d.beta = has_beta ? beta : span_empty();
  d.out = out;
  const AfmMetalStatusV1 st = afm_metal_layernorm_v1(enc, &d);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 call_gemm(
    void* enc,
    uint32_t dtype,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float eps,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& w,
    const AfmMetalSpanV1& bias,
    const AfmMetalSpanV1& residual,
    const AfmMetalSpanV1& out) {
  const bool has_bias = (bias.buffer != nullptr);
  const bool has_res = (residual.buffer != nullptr);
  AfmMetalGemmDescV1 d{};
  d.struct_bytes = sizeof(d);
  d.version = AFM_METAL_VERSION;
  d.dtype = dtype;
  d.flags = (has_bias ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u) |
            (has_res ? AFM_METAL_GEMM_FLAG_HAS_RESIDUAL : 0u);
  d.M = M;
  d.N = N;
  d.K = K;
  d.eps = eps;
  d.alpha = 1.0f;
  d.x = x;
  d.w = w;
  d.bias = has_bias ? bias : span_empty();
  d.residual = has_res ? residual : span_empty();
  d.out = out;
  const AfmMetalStatusV1 st = afm_metal_gemm_v1(enc, &d);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

bool plan_transition_bytes(
    uint32_t dtype,
    uint32_t rows,
    uint32_t channels,
    uint32_t hidden,
    bool is_relu,
    bool has_blocks,
    uint32_t biased_blocks,
    uint32_t n_blocks,
    uint64_t& bytes_out) {
  bytes_out = 0u;
  if (is_relu) {
    AfmMetalPairReluDescV1 pr{};
    pr.struct_bytes = sizeof(pr);
    pr.version = AFM_METAL_VERSION;
    pr.dtype = dtype;
    pr.flags = AFM_METAL_PRELU_FLAG_HAS_LN | AFM_METAL_PRELU_FLAG_HAS_RESIDUAL;
    pr.M = rows;
    pr.C = channels;
    pr.H = hidden;
    const uint64_t b = afm_metal_pair_relu_scratch_bytes_v1(&pr);
    return b != 0u && checked_align_up_256(b, bytes_out);
  }
  if (channels > AFM_METAL_PSWIGLU_MAX_C || hidden > AFM_METAL_PSWIGLU_MAX_H) {
    return false;
  }
  AfmMetalPairSwigluDescV1 ps{};
  ps.struct_bytes = sizeof(ps);
  ps.version = AFM_METAL_VERSION;
  ps.dtype = dtype;
  ps.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN | AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL;
  ps.M = rows;
  ps.C = channels;
  ps.H = hidden;
  uint64_t peak = 0u;
  if (!has_blocks || biased_blocks < n_blocks) {
    peak = afm_metal_pair_swiglu_scratch_bytes_v1(&ps);
  }
  if (!has_blocks || biased_blocks != 0u) {
    ps.flags |= AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN;
    peak = std::max(peak, afm_metal_pair_swiglu_scratch_bytes_v1(&ps));
  }
  return checked_align_up_256(peak, bytes_out);
}

AfmMetalStatusV1 call_transition(
    void* enc,
    uint32_t dtype,
    uint32_t M,
    uint32_t C,
    uint32_t H,
    bool is_relu,
    float eff_eps,
    const AfmMetalTransitionWeightsV1& w,
    const AfmMetalSpanV1& x_inout,
    const AfmMetalSpanV1& scratch_slice) {
  if (w.ln_g.buffer == nullptr) {
    set_error("Transition requires ln_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (w.ln_b.buffer != nullptr && w.ln_g.buffer == nullptr) {
    set_error("Transition ln_b requires ln_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_ln_b = (w.ln_b.buffer != nullptr);
  if (is_relu) {
    const bool has_b1 = (w.b_1.buffer != nullptr);
    const bool has_b2 = (w.b_down_or_2.buffer != nullptr);
    AfmMetalPairReluDescV1 pr{};
    pr.struct_bytes = sizeof(pr);
    pr.version = AFM_METAL_VERSION;
    pr.dtype = dtype;
    pr.flags = AFM_METAL_PRELU_FLAG_HAS_LN |
               (has_ln_b ? AFM_METAL_PRELU_FLAG_HAS_LN_BIAS : 0u) |
               (has_b1 ? AFM_METAL_PRELU_FLAG_HAS_B1 : 0u) |
               (has_b2 ? AFM_METAL_PRELU_FLAG_HAS_B2 : 0u) |
               AFM_METAL_PRELU_FLAG_HAS_RESIDUAL;
    pr.M = M;
    pr.C = C;
    pr.H = H;
    pr.eps = eff_eps;
    pr.x = x_inout;
    pr.ln_gamma = w.ln_g;
    pr.ln_beta = has_ln_b ? w.ln_b : span_empty();
    pr.w1 = w.w_gate_or_1;
    pr.b1 = has_b1 ? w.b_1 : span_empty();
    pr.w2 = w.w_down_or_2;
    pr.b2 = has_b2 ? w.b_down_or_2 : span_empty();
    pr.residual = x_inout;
    pr.out = x_inout;
    pr.scratch = scratch_slice;
    const AfmMetalStatusV1 st = afm_metal_pair_relu_v1(enc, &pr);
    if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
    return st;
  }
  const bool has_b_down = (w.b_down_or_2.buffer != nullptr);
  AfmMetalPairSwigluDescV1 ps{};
  ps.struct_bytes = sizeof(ps);
  ps.version = AFM_METAL_VERSION;
  ps.dtype = dtype;
  ps.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN |
             (has_ln_b ? AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS : 0u) |
             (has_b_down ? AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN : 0u) |
             AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL;
  ps.M = M;
  ps.C = C;
  ps.H = H;
  ps.eps = eff_eps;
  ps.x = x_inout;
  ps.ln_gamma = w.ln_g;
  ps.ln_beta = has_ln_b ? w.ln_b : span_empty();
  ps.w_gate = w.w_gate_or_1;
  ps.w_value = w.w_val;
  ps.w_down = w.w_down_or_2;
  ps.b_down = has_b_down ? w.b_down_or_2 : span_empty();
  ps.residual = x_inout;
  ps.out = x_inout;
  ps.scratch = scratch_slice;
  const AfmMetalStatusV1 st = afm_metal_pair_swiglu_v1(enc, &ps);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

struct PairTaStageLayout {
  uint64_t z_ln_off = 0u, z_ln_bytes = 0u;
  uint64_t q_off = 0u, q_bytes = 0u;
  uint64_t k_off = 0u, k_bytes = 0u;
  uint64_t v_off = 0u, v_bytes = 0u;
  uint64_t g_off = 0u, g_bytes = 0u;
  uint64_t bias_off = 0u, bias_bytes = 0u;
  uint64_t out_off = 0u, out_bytes = 0u;
  uint64_t total_bytes = 0u;
};

bool plan_pair_ta_stage(
    uint32_t m_pair,
    uint32_t C_z,
    uint32_t H_ta,
    uint32_t D_ta,
    uint64_t eb,
    PairTaStageLayout& out) {
  out = PairTaStageLayout{};
  if (H_ta == 0u || D_ta == 0u) return true;
  uint64_t hd = 0u, z_ln_b = 0u, qkv_b = 0u, bias_b = 0u;
  if (!checked_mul_u64(H_ta, D_ta, hd) ||
      !checked_mul3_u64(m_pair, C_z, eb, z_ln_b) ||
      !checked_mul3_u64(m_pair, hd, eb, qkv_b) ||
      !checked_mul3_u64(m_pair, H_ta, eb, bias_b)) {
    return false;
  }
  uint64_t cur = 0u;
  if (!bump_alloc(cur, z_ln_b, out.z_ln_off, out.z_ln_bytes) ||
      !bump_alloc(cur, qkv_b, out.q_off, out.q_bytes) ||
      !bump_alloc(cur, qkv_b, out.k_off, out.k_bytes) ||
      !bump_alloc(cur, qkv_b, out.v_off, out.v_bytes) ||
      !bump_alloc(cur, qkv_b, out.g_off, out.g_bytes) ||
      !bump_alloc(cur, bias_b, out.bias_off, out.bias_bytes) ||
      !bump_alloc(cur, qkv_b, out.out_off, out.out_bytes)) {
    return false;
  }
  out.total_bytes = cur;
  return true;
}

AfmMetalStatusV1 call_pair_trimul(
    void* enc,
    uint32_t dtype,
    uint32_t B,
    uint32_t L,
    uint32_t C_z,
    uint32_t C_m,
    bool has_pair_mask,
    bool is_incoming,
    float eff_eps,
    const AfmMetalTriMulWeightsV1& w,
    const AfmMetalSpanV1& z_inout,
    const AfmMetalSpanV1& pair_mask,
    const AfmMetalSpanV1& scratch_slice) {
  if (w.ln_in_g.buffer == nullptr) {
    set_error("TriMul requires ln_in_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (w.ln_out_b.buffer != nullptr && w.ln_out_g.buffer == nullptr) {
    set_error("TriMul ln_out_b requires ln_out_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_in_ln_b = (w.ln_in_b.buffer != nullptr);
  const bool has_out_ln = (w.ln_out_g.buffer != nullptr);
  const bool has_out_ln_b = has_out_ln && (w.ln_out_b.buffer != nullptr);

  AfmMetalTriMulFullDescV1 tm{};
  tm.struct_bytes = sizeof(tm);
  tm.version = AFM_METAL_VERSION;
  tm.dtype = dtype;
  tm.flags = (is_incoming ? AFM_METAL_TRIMUL_FULL_FLAG_INCOMING : 0u) |
             (has_pair_mask ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK : 0u) |
             AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN |
             (has_in_ln_b ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS : 0u) |
             (has_out_ln ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN : 0u) |
             (has_out_ln_b ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS : 0u) |
             AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL;
  tm.B = B;
  tm.L = L;
  tm.C = C_z;
  tm.Cm = C_m;
  tm.eps_in = eff_eps;
  tm.eps_out = eff_eps;
  tm.z = z_inout;
  tm.mask = has_pair_mask ? pair_mask : span_empty();
  tm.ln_in_g = w.ln_in_g;
  tm.ln_in_b = has_in_ln_b ? w.ln_in_b : span_empty();
  tm.w_a = w.w_a;
  tm.w_ga = w.w_ga;
  tm.w_b = w.w_b;
  tm.w_gb = w.w_gb;
  tm.ln_out_g = has_out_ln ? w.ln_out_g : span_empty();
  tm.ln_out_b = has_out_ln_b ? w.ln_out_b : span_empty();
  tm.w_out = w.w_out;
  tm.w_g = w.w_g;
  tm.residual = z_inout;
  tm.out = z_inout;
  tm.scratch = scratch_slice;
  const AfmMetalStatusV1 st = afm_metal_trimul_full_v1(enc, &tm);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 call_pair_triattn(
    void* enc,
    uint32_t dtype,
    uint32_t B,
    uint32_t L,
    uint32_t C_z,
    uint32_t H_ta,
    uint32_t D_ta,
    bool has_pair_mask,
    bool is_ending,
    bool end_bias_no_transpose,
    float eff_eps,
    const AfmMetalTriAttnWeightsV1& w,
    const AfmMetalSpanV1& z_inout,
    const AfmMetalSpanV1& pair_mask,
    const PairTaStageLayout& sb,
    const AfmMetalSpanV1& arena) {
  const uint32_t m_pair = B * L * L;
  const uint32_t hd_ta = H_ta * D_ta;
  const AfmMetalSpanV1 z_ln = span_slice(arena, sb.z_ln_off, sb.z_ln_bytes);
  const AfmMetalSpanV1 q = span_slice(arena, sb.q_off, sb.q_bytes);
  const AfmMetalSpanV1 k = span_slice(arena, sb.k_off, sb.k_bytes);
  const AfmMetalSpanV1 v = span_slice(arena, sb.v_off, sb.v_bytes);
  const AfmMetalSpanV1 g = span_slice(arena, sb.g_off, sb.g_bytes);
  const AfmMetalSpanV1 bias = span_slice(arena, sb.bias_off, sb.bias_bytes);
  const AfmMetalSpanV1 attn_out = span_slice(arena, sb.out_off, sb.out_bytes);

  AfmMetalStatusV1 st = call_ln(enc, dtype, m_pair, C_z, eff_eps, z_inout, w.ln_g, w.ln_b, z_ln);
  if (st != AFM_METAL_OK) return st;

  st = call_gemm(enc, dtype, m_pair, hd_ta, C_z, eff_eps, z_ln, w.w_q, span_empty(), span_empty(), q);
  if (st != AFM_METAL_OK) return st;
  st = call_gemm(enc, dtype, m_pair, hd_ta, C_z, eff_eps, z_ln, w.w_k, span_empty(), span_empty(), k);
  if (st != AFM_METAL_OK) return st;
  st = call_gemm(enc, dtype, m_pair, hd_ta, C_z, eff_eps, z_ln, w.w_v, span_empty(), span_empty(), v);
  if (st != AFM_METAL_OK) return st;
  st = call_gemm(enc, dtype, m_pair, hd_ta, C_z, eff_eps, z_ln, w.w_g, span_empty(), span_empty(), g);
  if (st != AFM_METAL_OK) return st;
  st = call_gemm(enc, dtype, m_pair, H_ta, C_z, eff_eps, z_ln, w.w_b, span_empty(), span_empty(), bias);
  if (st != AFM_METAL_OK) return st;

  AfmMetalTriAttnDescV1 ta{};
  ta.struct_bytes = sizeof(ta);
  ta.version = AFM_METAL_VERSION;
  ta.dtype = dtype;
  const bool bias_transpose = is_ending && !end_bias_no_transpose;
  ta.flags = AFM_METAL_TRIATTN_FLAG_HAS_BIAS |
             AFM_METAL_TRIATTN_FLAG_HAS_GATE |
             (has_pair_mask ? AFM_METAL_TRIATTN_FLAG_HAS_MASK : 0u) |
             (is_ending ? AFM_METAL_TRIATTN_FLAG_ENDING : 0u) |
             (bias_transpose ? AFM_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE : 0u);
  ta.B = B;
  ta.L = L;
  ta.H = H_ta;
  ta.D = D_ta;
  ta.q = q;
  ta.k = k;
  ta.v = v;
  ta.pair_bias = bias;
  ta.mask = has_pair_mask ? pair_mask : span_empty();
  ta.gate = g;
  ta.out = attn_out;
  st = afm_metal_triattn_fwd_v1(enc, &ta);
  if (st != AFM_METAL_OK) return st;
  maybe_concurrent_barrier_void(enc);

  return call_gemm(enc, dtype, m_pair, C_z, hd_ta, eff_eps, attn_out, w.w_o, w.b_o, z_inout, z_inout);
}

/* ------------------------------------------------------------------------- */
/* 1. OuterProductMean Planner & Encoder                                     */
/* ------------------------------------------------------------------------- */
struct OpmPlan {
  uint64_t eb = 0u;
  uint32_t eff_chunk_s = 0u;
  uint32_t i_tile = 0u;
  uint32_t j_tile = 0u;
  bool has_msa_mask = false;
  bool has_pair_mask = false;
  uint64_t p_raw_off = 0u, p_raw_bytes = 0u;
  uint64_t denom_off = 0u, denom_bytes = 0u;
  uint64_t stage_off = 0u;
  uint64_t mn_off = 0u, mn_bytes = 0u;
  uint64_t a_chunk_off = 0u, a_chunk_bytes = 0u;
  uint64_t b_chunk_off = 0u, b_chunk_bytes = 0u;
  uint64_t a_pack_off = 0u, a_pack_bytes = 0u;
  uint64_t b_pack_off = 0u, b_pack_bytes = 0u;
  uint64_t p_flat_off = 0u, p_flat_bytes = 0u;
  uint64_t delta_z_off = 0u, delta_z_bytes = 0u;
  uint64_t total_bytes = 0u;
};

bool build_opm_plan(
    uint32_t dtype,
    uint32_t B,
    uint32_t S,
    uint32_t L,
    uint32_t C_m,
    uint32_t C_o,
    uint32_t C_z,
    uint32_t chunk_s,
    bool has_msa_mask,
    bool has_pair_mask,
    OpmPlan& plan) {
  plan = OpmPlan{};
  const uint64_t eb = msa_dtype_elem_bytes(dtype);
  if (eb == 0u || B == 0u || S == 0u || L == 0u || C_m == 0u || C_o == 0u || C_z == 0u) {
    return false;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t co2 = 0u, m_elems = 0u, z_elems = 0u;
  if (!checked_mul_u64(C_o, C_o, co2) || co2 > max_i32 ||
      !checked_mul4_u64(B, S, L, C_m, m_elems) ||
      !checked_mul4_u64(B, L, L, C_z, z_elems) ||
      C_m > max_i32 || C_o > max_i32 || C_z > max_i32) {
    return false;
  }
  uint64_t dummy = 0u;
  if (!checked_mul_u64(m_elems, eb, dummy) || !checked_mul_u64(z_elems, eb, dummy)) {
    return false;
  }

  const uint32_t eff_s = (chunk_s == 0u) ? std::min(S, kDefaultChunkS) : std::min(S, chunk_s);
  uint32_t i_t = std::min(L, 32u);
  uint32_t j_t = std::min(L, 64u);
  uint64_t p_raw_b = 0u;
  auto fits_p_raw = [&](uint32_t it, uint32_t jt, uint64_t& bytes_out) -> bool {
    return checked_mul4_u64(it, jt, co2, 4u, bytes_out) && bytes_out <= kOpmMaxPRawBytes;
  };
  while (j_t > 1u && !fits_p_raw(i_t, j_t, p_raw_b)) {
    j_t = std::max(1u, j_t / 2u);
  }
  while (i_t > 1u && !fits_p_raw(i_t, j_t, p_raw_b)) {
    i_t = std::max(1u, i_t / 2u);
  }
  if (!checked_mul4_u64(i_t, j_t, co2, 4u, p_raw_b)) {
    return false;
  }
  uint64_t ma_max = 0u, nb_max = 0u;
  if (!checked_mul_u64(i_t, C_o, ma_max) || !checked_mul_u64(j_t, C_o, nb_max) ||
      ma_max > max_i32 || nb_max > max_i32) {
    return false;
  }

  plan.eb = eb;
  plan.eff_chunk_s = eff_s;
  plan.i_tile = i_t;
  plan.j_tile = j_t;
  plan.has_msa_mask = has_msa_mask;
  plan.has_pair_mask = has_pair_mask;

  uint64_t cur = 0u;
  if (!bump_alloc(cur, p_raw_b, plan.p_raw_off, plan.p_raw_bytes)) return false;
  if (has_msa_mask) {
    uint64_t d_b = 0u;
    if (!checked_mul3_u64(i_t, j_t, 4u, d_b) || !bump_alloc(cur, d_b, plan.denom_off, plan.denom_bytes)) {
      return false;
    }
  }
  plan.stage_off = cur;

  const uint32_t max_ij = std::max(i_t, j_t);
  uint64_t mn_b = 0u, ac_b = 0u, bc_b = 0u, pf_b = 0u, dz_b = 0u;
  if (!checked_mul4_u64(eff_s, max_ij, C_m, eb, mn_b) ||
      !checked_mul4_u64(eff_s, i_t, C_o, eb, ac_b) ||
      !checked_mul4_u64(eff_s, j_t, C_o, eb, bc_b) ||
      !checked_mul4_u64(i_t, j_t, co2, eb, pf_b) ||
      !checked_mul4_u64(i_t, j_t, C_z, eb, dz_b)) {
    return false;
  }

  uint64_t s1 = cur;
  if (!bump_alloc(s1, mn_b, plan.mn_off, plan.mn_bytes) ||
      !bump_alloc(s1, ac_b, plan.a_chunk_off, plan.a_chunk_bytes) ||
      !bump_alloc(s1, bc_b, plan.b_chunk_off, plan.b_chunk_bytes) ||
      !bump_alloc(s1, ac_b, plan.a_pack_off, plan.a_pack_bytes) ||
      !bump_alloc(s1, bc_b, plan.b_pack_off, plan.b_pack_bytes)) {
    return false;
  }

  uint64_t s2 = cur;
  if (!bump_alloc(s2, pf_b, plan.p_flat_off, plan.p_flat_bytes) ||
      !bump_alloc(s2, dz_b, plan.delta_z_off, plan.delta_z_bytes)) {
    return false;
  }

  uint64_t peak = std::max(s1, s2);
  if (!checked_align_up_256(peak, plan.total_bytes)) return false;
  return true;
}

AfmMetalStatusV1 encode_opm(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc,
    uint32_t dtype,
    uint32_t B,
    uint32_t S,
    uint32_t L,
    uint32_t C_m,
    uint32_t C_o,
    uint32_t C_z,
    bool has_ln,
    bool has_ln_bias,
    bool has_ba,
    bool has_bb,
    bool has_bout,
    bool bias_after_mean,
    bool add_residual,
    float eps,
    float opm_eps,
    const AfmMetalSpanV1& m,
    const AfmMetalSpanV1& msa_mask,
    const AfmMetalSpanV1& pair_mask,
    const AfmMetalOpmWeightsV1& w,
    const AfmMetalSpanV1& z_out,
    const OpmPlan& plan,
    const AfmMetalSpanV1& arena) {
  const char* sfx = msa_dtype_suffix(dtype);
  if (sfx == nullptr) return AFM_METAL_ERR_UNSUPPORTED;

  bool contract_is_m4 = false;
  id<MTLComputePipelineState> gather_pso = get_sg_pso(dev, std::string("afm_opm_gather_ln_") + sfx, 128u);
  id<MTLComputePipelineState> pack_pso = get_sg_pso(dev, std::string("afm_opm_mask_pack_") + sfx, 256u);
  id<MTLComputePipelineState> contract_pso = get_dual_pso(dev, dtype, "afm_opm_contract", 128u, &contract_is_m4);
  id<MTLComputePipelineState> reorder_pso = get_sg_pso(dev, std::string("afm_opm_reorder_scale_") + sfx, 256u);
  id<MTLComputePipelineState> writeback_pso = get_sg_pso(dev, std::string("afm_opm_writeback_") + sfx, 256u);
  id<MTLComputePipelineState> denom_pso = nil;
  if (plan.has_msa_mask) {
    denom_pso = get_sg_pso(dev, "afm_opm_denom_accum_f32", 128u);
  }
  if (gather_pso == nil || pack_pso == nil || contract_pso == nil ||
      reorder_pso == nil || writeback_pso == nil ||
      (plan.has_msa_mask && denom_pso == nil)) {
    return AFM_METAL_ERR_COMPILE;
  }
  const uint32_t tile_mn = contract_is_m4 ? 64u : 32u;

  const float eff_eps = (eps > 0.0f) ? eps : 1e-5f;
  const float eff_opm_eps = (opm_eps > 0.0f) ? opm_eps : 1e-3f;
  const float const_denom = static_cast<float>(S) + eff_opm_eps;
  const uint32_t co2 = C_o * C_o;

  const AfmMetalSpanV1 p_raw = span_slice(arena, plan.p_raw_off, plan.p_raw_bytes);
  const AfmMetalSpanV1 denom = plan.has_msa_mask ? span_slice(arena, plan.denom_off, plan.denom_bytes) : span_empty();
  const AfmMetalSpanV1 mn_buf = span_slice(arena, plan.mn_off, plan.mn_bytes);
  const AfmMetalSpanV1 a_chunk = span_slice(arena, plan.a_chunk_off, plan.a_chunk_bytes);
  const AfmMetalSpanV1 b_chunk = span_slice(arena, plan.b_chunk_off, plan.b_chunk_bytes);
  const AfmMetalSpanV1 a_pack = span_slice(arena, plan.a_pack_off, plan.a_pack_bytes);
  const AfmMetalSpanV1 b_pack = span_slice(arena, plan.b_pack_off, plan.b_pack_bytes);
  const AfmMetalSpanV1 p_flat = span_slice(arena, plan.p_flat_off, plan.p_flat_bytes);
  const AfmMetalSpanV1 delta_z = span_slice(arena, plan.delta_z_off, plan.delta_z_bytes);

  const uint32_t gather_flags = (has_ln ? 1u : 0u) |
                                (has_ln_bias ? 2u : 0u) |
                                (plan.has_msa_mask ? 4u : 0u);
  const uint32_t pack_flags = (plan.has_msa_mask ? 4u : 0u);
  const uint32_t post_flags = (plan.has_msa_mask ? 1u : 0u) |
                              (plan.has_pair_mask ? 2u : 0u) |
                              (has_bout ? 4u : 0u) |
                              (bias_after_mean ? 8u : 0u) |
                              (add_residual ? 16u : 0u);

  void* enc_ptr = (__bridge void*)enc;

  for (uint32_t b = 0u; b < B; ++b) {
    for (uint32_t i0 = 0u; i0 < L; i0 += plan.i_tile) {
      const uint32_t i_cur = std::min(plan.i_tile, L - i0);
      for (uint32_t j0 = 0u; j0 < L; j0 += plan.j_tile) {
        const uint32_t j_cur = std::min(plan.j_tile, L - j0);
        const uint32_t pairs = i_cur * j_cur;
        const uint32_t Ma = i_cur * C_o;
        const uint32_t Nb = j_cur * C_o;

        for (uint32_t s0 = 0u; s0 < S; s0 += plan.eff_chunk_s) {
          const uint32_t R = std::min(plan.eff_chunk_s, S - s0);
          const uint32_t accum = (s0 == 0u) ? 0u : 1u;

          // Project & pack A slice [R, i_cur, C_m] -> a_pack[i_cur*C_o, R].
          {
            AfmOpmGatherParamsGpu gp{B, S, L, C_m, b, s0, R, i0, i_cur, gather_flags, eff_eps, 0u};
            [enc setComputePipelineState:gather_pso];
            bind_span(enc, m, 0);
            bind_span_or_dummy(enc, plan.has_msa_mask ? msa_mask : span_empty(), 1, dev);
            bind_span_or_dummy(enc, has_ln ? w.ln_g : span_empty(), 2, dev);
            bind_span_or_dummy(enc, has_ln_bias ? w.ln_b : span_empty(), 3, dev);
            bind_span(enc, mn_buf, 4);
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(R) * i_cur + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            maybe_concurrent_barrier(enc);

            AfmMetalStatusV1 st = call_gemm(
                enc_ptr, dtype, R * i_cur, C_o, C_m, eff_eps,
                mn_buf, w.w_a, has_ba ? w.b_a : span_empty(), span_empty(), a_chunk);
            if (st != AFM_METAL_OK) return st;

            AfmOpmGatherParamsGpu pp{B, S, L, C_o, b, s0, R, i0, i_cur, pack_flags, eff_eps, 0u};
            [enc setComputePipelineState:pack_pso];
            bind_span(enc, a_chunk, 0);
            bind_span_or_dummy(enc, plan.has_msa_mask ? msa_mask : span_empty(), 1, dev);
            bind_span(enc, a_pack, 2);
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            const NSUInteger n_a = NSUInteger(R) * i_cur * C_o;
            [enc dispatchThreadgroups:MTLSizeMake((n_a + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            maybe_concurrent_barrier(enc);
          }

          // Project & pack B slice [R, j_cur, C_m] -> b_pack[j_cur*C_o, R].
          {
            AfmOpmGatherParamsGpu gp{B, S, L, C_m, b, s0, R, j0, j_cur, gather_flags, eff_eps, 0u};
            [enc setComputePipelineState:gather_pso];
            bind_span(enc, m, 0);
            bind_span_or_dummy(enc, plan.has_msa_mask ? msa_mask : span_empty(), 1, dev);
            bind_span_or_dummy(enc, has_ln ? w.ln_g : span_empty(), 2, dev);
            bind_span_or_dummy(enc, has_ln_bias ? w.ln_b : span_empty(), 3, dev);
            bind_span(enc, mn_buf, 4);
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(R) * j_cur + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            maybe_concurrent_barrier(enc);

            AfmMetalStatusV1 st = call_gemm(
                enc_ptr, dtype, R * j_cur, C_o, C_m, eff_eps,
                mn_buf, w.w_b, has_bb ? w.b_b : span_empty(), span_empty(), b_chunk);
            if (st != AFM_METAL_OK) return st;

            AfmOpmGatherParamsGpu pp{B, S, L, C_o, b, s0, R, j0, j_cur, pack_flags, eff_eps, 0u};
            [enc setComputePipelineState:pack_pso];
            bind_span(enc, b_chunk, 0);
            bind_span_or_dummy(enc, plan.has_msa_mask ? msa_mask : span_empty(), 1, dev);
            bind_span(enc, b_pack, 2);
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            const NSUInteger n_b = NSUInteger(R) * j_cur * C_o;
            [enc dispatchThreadgroups:MTLSizeMake((n_b + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            maybe_concurrent_barrier(enc);
          }

          if (plan.has_msa_mask) {
            AfmOpmDenomParamsGpu dp{S, L, b, s0, R, i0, i_cur, j0, j_cur, accum, eff_opm_eps,
                                    1.0f / static_cast<float>(j_cur)};
            [enc setComputePipelineState:denom_pso];
            bind_span(enc, msa_mask, 0);
            bind_span(enc, denom, 1);
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(pairs) + 127u) / 128u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            maybe_concurrent_barrier(enc);
          }

          AfmOpmContractParamsGpu cp{Ma, Nb, R, accum};
          [enc setComputePipelineState:contract_pso];
          bind_span(enc, a_pack, 0);
          bind_span(enc, b_pack, 1);
          bind_span(enc, p_raw, 2);
          [enc setBytes:&cp length:sizeof(cp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(Nb) + tile_mn - 1u) / tile_mn,
                                                (NSUInteger(Ma) + tile_mn - 1u) / tile_mn, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          maybe_concurrent_barrier(enc);
        }

        // Reorder + divide by denom in FP32 before W_out projection.
        AfmOpmPostParamsGpu post{};
        post.L = L;
        post.C_o = C_o;
        post.C_z = C_z;
        post.b = b;
        post.i0 = i0;
        post.i_cur = i_cur;
        post.j0 = j0;
        post.j_cur = j_cur;
        post.flags = post_flags;
        post.const_denom = const_denom;
        post.inv_jc = 1.0f / static_cast<float>(j_cur);
        post.inv_co = 1.0f / static_cast<float>(C_o);
        post.inv_co2 = 1.0f / static_cast<float>(co2);
        post.inv_cz = 1.0f / static_cast<float>(C_z);

        [enc setComputePipelineState:reorder_pso];
        bind_span(enc, p_raw, 0);
        bind_span_or_dummy(enc, denom, 1, dev);
        bind_span(enc, p_flat, 2);
        [enc setBytes:&post length:sizeof(post) atIndex:3];
        const NSUInteger n_flat = NSUInteger(pairs) * co2;
        [enc dispatchThreadgroups:MTLSizeMake((n_flat + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_concurrent_barrier(enc);

        AfmMetalStatusV1 st = call_gemm(
            enc_ptr, dtype, pairs, C_z, co2, eff_eps,
            p_flat, w.w_out, span_empty(), span_empty(), delta_z);
        if (st != AFM_METAL_OK) return st;

        [enc setComputePipelineState:writeback_pso];
        bind_span(enc, delta_z, 0);
        bind_span_or_dummy(enc, denom, 1, dev);
        bind_span_or_dummy(enc, has_bout ? w.b_out : span_empty(), 2, dev);
        bind_span_or_dummy(enc, plan.has_pair_mask ? pair_mask : span_empty(), 3, dev);
        bind_span(enc, z_out, 4);
        [enc setBytes:&post length:sizeof(post) atIndex:5];
        const NSUInteger n_out = NSUInteger(pairs) * C_z;
        [enc dispatchThreadgroups:MTLSizeMake((n_out + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_concurrent_barrier(enc);
      }
    }
  }
  return AFM_METAL_OK;
}

/* ------------------------------------------------------------------------- */
/* 2. AF3 MSA Pair-Weighted Averaging Planner & Encoder                      */
/* ------------------------------------------------------------------------- */
struct PwaPlan {
  uint64_t eb = 0u;
  uint32_t eff_chunk_s = 0u;
  uint32_t i_chunk_z = 0u;
  bool has_seq_mask = false;
  bool has_pair_mask = false;
  bool has_msa_mask = false;
  uint64_t weights_off = 0u, weights_bytes = 0u;
  uint64_t col_mask_off = 0u, col_mask_bytes = 0u;
  uint64_t row_valid_off = 0u, row_valid_bytes = 0u;
  uint64_t z_ln_off = 0u, z_ln_bytes = 0u;
  uint64_t bias_off = 0u, bias_bytes = 0u;
  uint64_t mn_off = 0u, mn_bytes = 0u;
  uint64_t vo_off = 0u, vo_bytes = 0u;
  uint64_t g_off = 0u, g_bytes = 0u;
  uint64_t v_pack_off = 0u, v_pack_bytes = 0u;
  uint64_t total_bytes = 0u;
};

bool build_pwa_plan(
    uint32_t dtype,
    uint32_t B,
    uint32_t S,
    uint32_t L,
    uint32_t C_m,
    uint32_t C_z,
    uint32_t H,
    uint32_t D,
    uint32_t chunk_s,
    bool has_seq_mask,
    bool has_pair_mask,
    PwaPlan& plan,
    bool has_msa_mask = false) {
  plan = PwaPlan{};
  const uint64_t eb = msa_dtype_elem_bytes(dtype);
  if (eb == 0u || B == 0u || S == 0u || L == 0u || C_m == 0u || C_z == 0u || H == 0u || D == 0u) {
    return false;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t hd = 0u, dummy = 0u;
  if (!checked_mul_u64(H, D, hd) || hd > max_i32 ||
      C_m > max_i32 || C_z > max_i32 || H > max_i32 || D > max_i32 ||
      !checked_mul4_u64(B, S, L, C_m, dummy) || !checked_mul_u64(dummy, eb, dummy) ||
      !checked_mul4_u64(B, L, L, C_z, dummy) || !checked_mul_u64(dummy, eb, dummy)) {
    return false;
  }

  const uint32_t eff_s = (chunk_s == 0u) ? std::min(S, kDefaultChunkS) : std::min(S, chunk_s);
  const uint32_t i_chunk_z = std::min(L, std::max(1u, kPwaMaxPairChunkRows / L));
  uint64_t n_max = 0u, rl_max = 0u;
  if (!checked_mul_u64(eff_s, D, n_max) || n_max > max_i32 ||
      !checked_mul_u64(eff_s, L, rl_max) || rl_max > max_i32) {
    return false;
  }

  plan.eb = eb;
  plan.eff_chunk_s = eff_s;
  plan.i_chunk_z = i_chunk_z;
  plan.has_seq_mask = has_seq_mask;
  plan.has_pair_mask = has_pair_mask;
  plan.has_msa_mask = has_msa_mask;

  uint64_t w_b = 0u, zln_b = 0u, bias_b = 0u, mn_b = 0u, vo_b = 0u;
  if (!checked_mul4_u64(H, L, L, eb, w_b) ||
      !checked_mul4_u64(i_chunk_z, L, C_z, eb, zln_b) ||
      !checked_mul4_u64(i_chunk_z, L, H, eb, bias_b) ||
      !checked_mul4_u64(eff_s, L, C_m, eb, mn_b) ||
      !checked_mul4_u64(eff_s, L, hd, eb, vo_b)) {
    return false;
  }

  uint64_t cur = 0u;
  if (!bump_alloc(cur, w_b, plan.weights_off, plan.weights_bytes)) return false;
  if (has_msa_mask) {
    uint64_t l_f32 = 0u;
    if (!checked_mul_u64(L, 4u, l_f32) ||
        !bump_alloc(cur, l_f32, plan.col_mask_off, plan.col_mask_bytes) ||
        !bump_alloc(cur, l_f32, plan.row_valid_off, plan.row_valid_bytes)) {
      return false;
    }
  }

  uint64_t s1 = cur;
  if (!bump_alloc(s1, zln_b, plan.z_ln_off, plan.z_ln_bytes) ||
      !bump_alloc(s1, bias_b, plan.bias_off, plan.bias_bytes)) {
    return false;
  }

  uint64_t s2 = cur;
  if (!bump_alloc(s2, mn_b, plan.mn_off, plan.mn_bytes) ||
      !bump_alloc(s2, vo_b, plan.vo_off, plan.vo_bytes) ||
      !bump_alloc(s2, vo_b, plan.g_off, plan.g_bytes) ||
      !bump_alloc(s2, vo_b, plan.v_pack_off, plan.v_pack_bytes)) {
    return false;
  }

  return checked_align_up_256(std::max(s1, s2), plan.total_bytes);
}

AfmMetalStatusV1 encode_pwa(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc,
    uint32_t dtype,
    uint32_t B,
    uint32_t S,
    uint32_t L,
    uint32_t C_m,
    uint32_t C_z,
    uint32_t H,
    uint32_t D,
    bool has_z_ln,
    bool has_z_ln_bias,
    bool has_m_ln,
    bool has_m_ln_bias,
    bool has_bo,
    bool add_residual,
    float eps,
    const AfmMetalSpanV1& m,
    const AfmMetalSpanV1& z,
    const AfmMetalSpanV1& seq_mask,
    const AfmMetalSpanV1& pair_mask,
    const AfmMetalMsaPwaWeightsV1& w,
    const AfmMetalSpanV1& m_out,
    const PwaPlan& plan,
    const AfmMetalSpanV1& arena,
    const AfmMetalSpanV1& msa_mask = span_empty()) {
  const char* sfx = msa_dtype_suffix(dtype);
  if (sfx == nullptr) return AFM_METAL_ERR_UNSUPPORTED;

  const bool has_msa_mask = plan.has_msa_mask;
  bool contract_is_m4 = false;
  id<MTLComputePipelineState> pair_ln_pso = get_sg_pso(dev, std::string("afm_pwa_pair_ln_") + sfx, 128u);
  id<MTLComputePipelineState> softmax_pso = get_sg_pso(
      dev, std::string(has_msa_mask ? "afm_pwa_softmax_cm_" : "afm_pwa_softmax_") + sfx, 128u);
  id<MTLComputePipelineState> gather_pso = get_sg_pso(dev, std::string("afm_opm_gather_ln_") + sfx, 128u);
  id<MTLComputePipelineState> pack_v_pso = get_sg_pso(dev, std::string("afm_pwa_pack_v_") + sfx, 256u);
  id<MTLComputePipelineState> contract_pso = get_dual_pso(dev, dtype, "afm_pwa_contract", 128u, &contract_is_m4);
  id<MTLComputePipelineState> col_mask_pso = nil;
  id<MTLComputePipelineState> mask_mn_pso = nil;
  id<MTLComputePipelineState> mask_rows_pso = nil;
  id<MTLComputePipelineState> masked_add_pso = nil;
  if (has_msa_mask) {
    col_mask_pso = get_sg_pso(dev, "afm_pwa_col_mask_f32", 256u);
    mask_rows_pso = get_sg_pso(dev, std::string("afm_pwa_mask_rows_") + sfx, 256u);
    if (plan.has_seq_mask) {
      mask_mn_pso = get_sg_pso(dev, std::string("afm_pwa_mask_mn_") + sfx, 256u);
    }
    if (has_bo) {
      masked_add_pso = get_sg_pso(dev, std::string("afm_pwa_masked_add_") + sfx, 256u);
    }
  }
  if (pair_ln_pso == nil || softmax_pso == nil || gather_pso == nil ||
      pack_v_pso == nil || contract_pso == nil ||
      (has_msa_mask && (col_mask_pso == nil || mask_rows_pso == nil ||
                        (plan.has_seq_mask && mask_mn_pso == nil) ||
                        (has_bo && masked_add_pso == nil)))) {
    return AFM_METAL_ERR_COMPILE;
  }
  const uint32_t tile_mn = contract_is_m4 ? 64u : 32u;

  const float eff_eps = (eps > 0.0f) ? eps : 1e-5f;
  const uint32_t hd = H * D;
  const uint32_t pair_flags = (has_z_ln ? 1u : 0u) |
                              (has_z_ln_bias ? 2u : 0u) |
                              (plan.has_seq_mask ? 4u : 0u) |
                              (plan.has_pair_mask ? 8u : 0u);
  const uint32_t gather_flags = (has_m_ln ? 1u : 0u) |
                                (has_m_ln_bias ? 2u : 0u) |
                                (has_msa_mask ? 4u : (plan.has_seq_mask ? 8u : 0u));
  const uint32_t mask_base_flags = (plan.has_seq_mask ? 1u : 0u) |
                                   (add_residual ? 2u : 0u);

  const AfmMetalSpanV1 weights = span_slice(arena, plan.weights_off, plan.weights_bytes);
  const AfmMetalSpanV1 col_mask = has_msa_mask ? span_slice(arena, plan.col_mask_off, plan.col_mask_bytes) : span_empty();
  const AfmMetalSpanV1 row_valid = has_msa_mask ? span_slice(arena, plan.row_valid_off, plan.row_valid_bytes) : span_empty();
  const AfmMetalSpanV1 z_ln = span_slice(arena, plan.z_ln_off, plan.z_ln_bytes);
  const AfmMetalSpanV1 bias = span_slice(arena, plan.bias_off, plan.bias_bytes);
  const AfmMetalSpanV1 mn = span_slice(arena, plan.mn_off, plan.mn_bytes);
  const AfmMetalSpanV1 vo_buf = span_slice(arena, plan.vo_off, plan.vo_bytes);
  const AfmMetalSpanV1 g_buf = span_slice(arena, plan.g_off, plan.g_bytes);
  const AfmMetalSpanV1 v_pack = span_slice(arena, plan.v_pack_off, plan.v_pack_bytes);

  void* enc_ptr = (__bridge void*)enc;
  const uint64_t slcm_bytes = uint64_t(S) * uint64_t(L) * uint64_t(C_m) * plan.eb;
  const AfmMetalSpanV1 gather_mask = has_msa_mask
      ? msa_mask
      : (plan.has_seq_mask ? seq_mask : span_empty());

  for (uint32_t b = 0u; b < B; ++b) {
    if (has_msa_mask) {
      AfmPwaMaskParamsGpu mp{S, L, C_m, b, 0u, S, mask_base_flags,
                             1.0f / static_cast<float>(C_m),
                             1.0f / static_cast<float>(L), 0u, 0u, 0u};
      [enc setComputePipelineState:col_mask_pso];
      bind_span(enc, msa_mask, 0);
      bind_span_or_dummy(enc, plan.has_seq_mask ? seq_mask : span_empty(), 1, dev);
      bind_span(enc, col_mask, 2);
      [enc setBytes:&mp length:sizeof(mp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(L) + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      maybe_concurrent_barrier(enc);
    }

    // Stage 1: pair bias + exact two-pass softmax over j -> weights[H, L, L].
    for (uint32_t i0 = 0u; i0 < L; i0 += plan.i_chunk_z) {
      const uint32_t i_cur = std::min(plan.i_chunk_z, L - i0);
      AfmPwaPairParamsGpu pp{L, C_z, H, b, i0, i_cur, pair_flags, eff_eps};
      [enc setComputePipelineState:pair_ln_pso];
      bind_span(enc, z, 0);
      bind_span_or_dummy(enc, plan.has_seq_mask ? seq_mask : span_empty(), 1, dev);
      bind_span_or_dummy(enc, plan.has_pair_mask ? pair_mask : span_empty(), 2, dev);
      bind_span_or_dummy(enc, has_z_ln ? w.z_ln_g : span_empty(), 3, dev);
      bind_span_or_dummy(enc, has_z_ln_bias ? w.z_ln_b : span_empty(), 4, dev);
      bind_span(enc, z_ln, 5);
      [enc setBytes:&pp length:sizeof(pp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(i_cur) * L + 3u) / 4u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);

      AfmMetalStatusV1 st = call_gemm(
          enc_ptr, dtype, i_cur * L, H, C_z, eff_eps,
          z_ln, w.w_b, span_empty(), span_empty(), bias);
      if (st != AFM_METAL_OK) return st;

      [enc setComputePipelineState:softmax_pso];
      bind_span(enc, bias, 0);
      bind_span_or_dummy(enc, plan.has_seq_mask ? seq_mask : span_empty(), 1, dev);
      bind_span_or_dummy(enc, plan.has_pair_mask ? pair_mask : span_empty(), 2, dev);
      bind_span(enc, weights, 3);
      [enc setBytes:&pp length:sizeof(pp) atIndex:4];
      if (has_msa_mask) {
        bind_span(enc, col_mask, 5);
        bind_span(enc, row_valid, 6);
      }
      [enc dispatchThreadgroups:MTLSizeMake(i_cur, H, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);
    }

    // Stage 2: row-blocked MSA projection, pack, batched contraction + gate, output proj.
    for (uint32_t s0 = 0u; s0 < S; s0 += plan.eff_chunk_s) {
      const uint32_t R = std::min(plan.eff_chunk_s, S - s0);
      const uint32_t rl = R * L;
      const uint32_t N = R * D;

      AfmOpmGatherParamsGpu gp{B, S, L, C_m, b, s0, R, 0u, L, gather_flags, eff_eps, 0u};
      [enc setComputePipelineState:gather_pso];
      bind_span(enc, m, 0);
      bind_span_or_dummy(enc, gather_mask, 1, dev);
      bind_span_or_dummy(enc, has_m_ln ? w.m_ln_g : span_empty(), 2, dev);
      bind_span_or_dummy(enc, has_m_ln_bias ? w.m_ln_b : span_empty(), 3, dev);
      bind_span(enc, mn, 4);
      [enc setBytes:&gp length:sizeof(gp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(rl) + 3u) / 4u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);

      if (has_msa_mask && plan.has_seq_mask) {
        AfmPwaMaskParamsGpu mp_mn{S, L, C_m, b, s0, R, mask_base_flags,
                                  1.0f / static_cast<float>(C_m),
                                  1.0f / static_cast<float>(L), 0u, 0u, 0u};
        const uint64_t total_mn = uint64_t(rl) * uint64_t(C_m);
        const NSUInteger tg_mn = static_cast<NSUInteger>(std::min<uint64_t>((total_mn + 255u) / 256u, 65535u));
        [enc setComputePipelineState:mask_mn_pso];
        bind_span(enc, msa_mask, 0);
        bind_span(enc, seq_mask, 1);
        bind_span(enc, mn, 2);
        [enc setBytes:&mp_mn length:sizeof(mp_mn) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tg_mn, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_concurrent_barrier(enc);
      }

      AfmMetalStatusV1 st = call_gemm(
          enc_ptr, dtype, rl, hd, C_m, eff_eps, mn, w.w_v, span_empty(), span_empty(), vo_buf);
      if (st != AFM_METAL_OK) return st;
      st = call_gemm(
          enc_ptr, dtype, rl, hd, C_m, eff_eps, mn, w.w_g, span_empty(), span_empty(), g_buf);
      if (st != AFM_METAL_OK) return st;

      AfmPwaPackParamsGpu pk{L, R, H, D, b, plan.has_seq_mask ? 1u : 0u,
                             1.0f / static_cast<float>(D),
                             1.0f / static_cast<float>(H),
                             1.0f / static_cast<float>(L), 0u, 0u, 0u};
      [enc setComputePipelineState:pack_v_pso];
      bind_span(enc, vo_buf, 0);
      bind_span_or_dummy(enc, plan.has_seq_mask ? seq_mask : span_empty(), 1, dev);
      bind_span(enc, v_pack, 2);
      [enc setBytes:&pk length:sizeof(pk) atIndex:3];
      const NSUInteger total_v = NSUInteger(rl) * hd;
      [enc dispatchThreadgroups:MTLSizeMake((total_v + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      maybe_concurrent_barrier(enc);

      AfmPwaContractParamsGpu cp{L, R, H, D, N, hd, 1.0f / static_cast<float>(D), 0u};
      [enc setComputePipelineState:contract_pso];
      bind_span(enc, weights, 0);
      bind_span(enc, v_pack, 1);
      bind_span(enc, g_buf, 2);
      bind_span(enc, vo_buf, 3);  // Reuse vo_buf for gated output O[R*L, H*D].
      [enc setBytes:&cp length:sizeof(cp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(N) + tile_mn - 1u) / tile_mn,
                                            (NSUInteger(L) + tile_mn - 1u) / tile_mn, H)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);

      const uint64_t m_off = uint64_t(b) * slcm_bytes + uint64_t(s0) * uint64_t(L) * uint64_t(C_m) * plan.eb;
      const uint64_t m_bytes = uint64_t(rl) * uint64_t(C_m) * plan.eb;
      const AfmMetalSpanV1 m_in_slice = span_slice(m, m_off, m_bytes);
      const AfmMetalSpanV1 m_out_slice = span_slice(m_out, m_off, m_bytes);
      const AfmMetalSpanV1 m_res_slice = add_residual ? m_in_slice : span_empty();
      if (has_msa_mask) {
        AfmPwaMaskParamsGpu mp_row{S, L, hd, b, s0, R, mask_base_flags,
                                   1.0f / static_cast<float>(hd),
                                   1.0f / static_cast<float>(L), 0u, 0u, 0u};
        const uint64_t total_vo = uint64_t(rl) * uint64_t(hd);
        const NSUInteger tg_vo = static_cast<NSUInteger>(std::min<uint64_t>((total_vo + 255u) / 256u, 65535u));
        [enc setComputePipelineState:mask_rows_pso];
        bind_span(enc, msa_mask, 0);
        bind_span_or_dummy(enc, plan.has_seq_mask ? seq_mask : span_empty(), 1, dev);
        bind_span(enc, row_valid, 2);
        bind_span(enc, vo_buf, 3);
        [enc setBytes:&mp_row length:sizeof(mp_row) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tg_vo, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_concurrent_barrier(enc);

        if (has_bo) {
          // Reuse dead mn[R*L, C_m] as delta_m so b_o is masked out on invalid positions.
          st = call_gemm(
              enc_ptr, dtype, rl, C_m, hd, eff_eps,
              vo_buf, w.w_o, w.b_o, span_empty(), mn);
          if (st != AFM_METAL_OK) return st;
          AfmPwaMaskParamsGpu mp_add{S, L, C_m, b, s0, R, mask_base_flags,
                                     1.0f / static_cast<float>(C_m),
                                     1.0f / static_cast<float>(L), 0u, 0u, 0u};
          const uint64_t total_m = uint64_t(rl) * uint64_t(C_m);
          const NSUInteger tg_m = static_cast<NSUInteger>(std::min<uint64_t>((total_m + 255u) / 256u, 65535u));
          [enc setComputePipelineState:masked_add_pso];
          bind_span(enc, mn, 0);
          bind_span(enc, m_in_slice, 1);
          bind_span(enc, msa_mask, 2);
          bind_span_or_dummy(enc, plan.has_seq_mask ? seq_mask : span_empty(), 3, dev);
          bind_span(enc, row_valid, 4);
          bind_span(enc, m_out_slice, 5);
          [enc setBytes:&mp_add length:sizeof(mp_add) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(tg_m, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          maybe_concurrent_barrier(enc);
        } else {
          st = call_gemm(
              enc_ptr, dtype, rl, C_m, hd, eff_eps,
              vo_buf, w.w_o, span_empty(), m_res_slice, m_out_slice);
          if (st != AFM_METAL_OK) return st;
        }
      } else {
        st = call_gemm(
            enc_ptr, dtype, rl, C_m, hd, eff_eps,
            vo_buf, w.w_o, has_bo ? w.b_o : span_empty(), m_res_slice, m_out_slice);
        if (st != AFM_METAL_OK) return st;
      }
    }
  }
  return AFM_METAL_OK;
}

/* ------------------------------------------------------------------------- */
/* 3. AF3 MsaModule Stack Planner                                            */
/* ------------------------------------------------------------------------- */
struct MsaStackPlan {
  uint64_t eb = 0u;
  uint32_t eff_chunk_s = 0u;
  uint32_t M_pair = 0u;
  uint32_t HD_ta = 0u;
  bool has_msa_mask = false;
  bool has_pair_mask = false;
  bool has_seq_mask = false;
  bool opm_after_pwa = false;
  bool skip_last_msa = false;
  bool opm_bias_after_mean = false;
  bool pair_is_relu = false;
  bool msa_is_relu = false;
  bool end_bias_no_transpose = false;
  OpmPlan opm{};
  PwaPlan pwa{};
  uint64_t msa_trans_bytes = 0u;
  uint64_t tm_bytes = 0u;
  PairTaStageLayout ta{};
  uint64_t pair_trans_bytes = 0u;
  uint64_t total_bytes = 0u;
};

bool build_msa_stack_plan(const AfmMetalMsaStackDescV1* desc, MsaStackPlan& plan) {
  plan = MsaStackPlan{};
  if (desc == nullptr ||
      desc->abi_version != AFM_METAL_ABI_VERSION ||
      desc->struct_size != sizeof(AfmMetalMsaStackDescV1) ||
      (desc->flags & ~AFM_METAL_MSA_STACK_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = msa_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->S == 0u || desc->L == 0u ||
      desc->C_m == 0u || desc->C_z == 0u || desc->C_o == 0u ||
      desc->H_pwa == 0u || desc->D_pwa == 0u || desc->H_m_ff == 0u ||
      desc->C_tm == 0u || (desc->H_ta == 0u) != (desc->D_ta == 0u) ||
      desc->H_ta > 32u || desc->D_ta > 64u || desc->H_z_ff == 0u ||
      desc->n_blocks == 0u) {
    return false;
  }

  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t m_pair = 0u, hd_ta = 0u;
  if (!checked_mul3_u64(desc->B, desc->L, desc->L, m_pair) || m_pair > max_i32 ||
      !checked_mul_u64(desc->H_ta, desc->D_ta, hd_ta) || hd_ta > max_i32) {
    return false;
  }

  plan.eb = eb;
  plan.eff_chunk_s = (desc->chunk_s == 0u) ? std::min(desc->S, kDefaultChunkS) : std::min(desc->S, desc->chunk_s);
  plan.M_pair = static_cast<uint32_t>(m_pair);
  plan.HD_ta = static_cast<uint32_t>(hd_ta);
  plan.has_msa_mask = (desc->flags & AFM_METAL_MSA_STACK_FLAG_HAS_MSA_MASK) != 0u;
  plan.has_pair_mask = (desc->flags & AFM_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK) != 0u;
  plan.has_seq_mask = (desc->flags & AFM_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK) != 0u;
  plan.opm_after_pwa = (desc->flags & AFM_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA) != 0u;
  plan.skip_last_msa = (desc->flags & AFM_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA) != 0u;
  plan.opm_bias_after_mean = (desc->flags & AFM_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN) != 0u;
  plan.pair_is_relu = (desc->flags & AFM_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU) != 0u;
  plan.msa_is_relu = (desc->flags & AFM_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU) != 0u;
  plan.end_bias_no_transpose = (desc->flags & AFM_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0u;

  if (!build_opm_plan(desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_o, desc->C_z,
                      plan.eff_chunk_s, plan.has_msa_mask, plan.has_pair_mask, plan.opm)) {
    return false;
  }
  const bool need_msa_blocks = !(plan.skip_last_msa && desc->n_blocks == 1u);
  if (need_msa_blocks) {
    if (!build_pwa_plan(desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_z,
                        desc->H_pwa, desc->D_pwa, plan.eff_chunk_s,
                        plan.has_seq_mask, plan.has_pair_mask, plan.pwa, plan.has_msa_mask)) {
      return false;
    }
  }

  uint32_t msa_biased = 0u, pair_biased = 0u;
  if (desc->blocks != nullptr) {
    for (uint32_t i = 0u; i < desc->n_blocks; ++i) {
      if (!plan.msa_is_relu && desc->blocks[i].msa_trans.b_down_or_2.buffer != nullptr) ++msa_biased;
      if (!plan.pair_is_relu && desc->blocks[i].pair_trans.b_down_or_2.buffer != nullptr) ++pair_biased;
    }
  }
  if (need_msa_blocks) {
    uint64_t msa_rows = 0u;
    if (!checked_mul_u64(plan.eff_chunk_s, desc->L, msa_rows) || msa_rows > max_i32) return false;
    if (!plan_transition_bytes(desc->dtype, static_cast<uint32_t>(msa_rows), desc->C_m, desc->H_m_ff,
                               plan.msa_is_relu, desc->blocks != nullptr, msa_biased, desc->n_blocks,
                               plan.msa_trans_bytes)) {
      return false;
    }
  }

  {
    AfmMetalTriMulFullDescV1 tm{};
    tm.struct_bytes = sizeof(tm);
    tm.version = AFM_METAL_VERSION;
    tm.dtype = desc->dtype;
    tm.flags = AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN |
               AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN |
               AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL |
               (plan.has_pair_mask ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK : 0u);
    tm.B = desc->B;
    tm.L = desc->L;
    tm.C = desc->C_z;
    tm.Cm = desc->C_tm;
    const uint64_t tmb = afm_metal_trimul_full_scratch_bytes_v1(&tm);
    if (tmb == 0u || !checked_align_up_256(tmb, plan.tm_bytes)) return false;
  }

  if (!plan_pair_ta_stage(plan.M_pair, desc->C_z, desc->H_ta, desc->D_ta, eb, plan.ta)) {
    return false;
  }
  if (!plan_transition_bytes(desc->dtype, plan.M_pair, desc->C_z, desc->H_z_ff,
                             plan.pair_is_relu, desc->blocks != nullptr, pair_biased, desc->n_blocks,
                             plan.pair_trans_bytes)) {
    return false;
  }

  uint64_t peak = std::max(plan.opm.total_bytes, plan.pwa.total_bytes);
  peak = std::max(peak, plan.msa_trans_bytes);
  peak = std::max(peak, plan.tm_bytes);
  peak = std::max(peak, plan.ta.total_bytes);
  peak = std::max(peak, plan.pair_trans_bytes);
  return checked_align_up_256(peak, plan.total_bytes);
}

/* ------------------------------------------------------------------------- */
/* 4. TemplatePairStack Planner                                              */
/* ------------------------------------------------------------------------- */
struct TemplatePlan {
  uint64_t eb = 0u;
  uint32_t M_pair1 = 0u;  /* B=1: L * L */
  bool has_pair_mask = false;
  bool ta_first = false;
  bool is_swiglu = false;
  bool no_tail = false;
  bool has_out_ln = false;
  bool has_out_ln_bias = false;
  bool has_tmpl_mask = false;
  bool has_out_bias = false;
  uint64_t t_work_off = 0u, t_work_bytes = 0u;
  uint64_t tmpl_sum_off = 0u, tmpl_sum_bytes = 0u;
  uint64_t stage_off = 0u;
  uint64_t tm_bytes = 0u;
  PairTaStageLayout ta{};
  uint64_t pair_trans_bytes = 0u;
  uint64_t avg_relu_bytes = 0u;
  uint64_t total_bytes = 0u;
};

bool build_template_plan(const AfmMetalTemplateStackDescV1* desc, TemplatePlan& plan) {
  plan = TemplatePlan{};
  if (desc == nullptr ||
      desc->abi_version != AFM_METAL_ABI_VERSION ||
      desc->struct_size != sizeof(AfmMetalTemplateStackDescV1) ||
      (desc->flags & ~AFM_METAL_TMPL_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = msa_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->N_tmpl == 0u || desc->L == 0u ||
      desc->C_t == 0u || desc->C_m == 0u ||
      (desc->H_ta == 0u) != (desc->D_ta == 0u) ||
      desc->H_ta > 32u || desc->D_ta > 64u ||
      desc->H_ff == 0u || desc->n_blocks == 0u) {
    return false;
  }
  const bool no_tail = (desc->flags & AFM_METAL_TMPL_FLAG_NO_TAIL) != 0u;
  if (!no_tail && desc->C_z == 0u) return false;

  const bool has_out_ln = !no_tail && ((desc->flags & AFM_METAL_TMPL_FLAG_HAS_OUT_LN) != 0u);
  const bool has_out_ln_bias = !no_tail && ((desc->flags & AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS) != 0u);
  if (has_out_ln_bias && !has_out_ln) return false;

  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t ll = 0u, dummy = 0u;
  if (!checked_mul_u64(desc->L, desc->L, ll) || ll > max_i32 ||
      desc->C_t > max_i32 || desc->C_z > max_i32 || desc->C_m > max_i32 || desc->H_ff > max_i32 ||
      !checked_mul4_u64(desc->B, desc->N_tmpl, ll, desc->C_t, dummy) ||
      !checked_mul_u64(dummy, eb, dummy)) {
    return false;
  }

  plan.eb = eb;
  plan.M_pair1 = static_cast<uint32_t>(ll);
  plan.has_pair_mask = (desc->flags & AFM_METAL_TMPL_FLAG_HAS_PAIR_MASK) != 0u;
  plan.ta_first = (desc->flags & AFM_METAL_TMPL_FLAG_TA_FIRST) != 0u;
  plan.is_swiglu = (desc->flags & AFM_METAL_TMPL_FLAG_SWIGLU) != 0u;
  plan.no_tail = no_tail;
  plan.has_out_ln = has_out_ln;
  plan.has_out_ln_bias = has_out_ln_bias;
  plan.has_tmpl_mask = !no_tail && ((desc->flags & AFM_METAL_TMPL_FLAG_HAS_TMPL_MASK) != 0u);
  plan.has_out_bias = !no_tail && ((desc->flags & AFM_METAL_TMPL_FLAG_HAS_OUT_BIAS) != 0u);

  uint64_t cur = 0u;
  if (!no_tail) {
    uint64_t t_work_b = 0u, sum_b = 0u;
    if (!checked_mul3_u64(ll, desc->C_t, eb, t_work_b) ||
        !checked_mul3_u64(ll, desc->C_t, 4u, sum_b) ||
        !bump_alloc(cur, t_work_b, plan.t_work_off, plan.t_work_bytes) ||
        !bump_alloc(cur, sum_b, plan.tmpl_sum_off, plan.tmpl_sum_bytes)) {
      return false;
    }
    plan.avg_relu_bytes = t_work_b;
  }
  plan.stage_off = cur;

  {
    AfmMetalTriMulFullDescV1 tm{};
    tm.struct_bytes = sizeof(tm);
    tm.version = AFM_METAL_VERSION;
    tm.dtype = desc->dtype;
    tm.flags = AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN |
               AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN |
               AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL |
               (plan.has_pair_mask ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK : 0u);
    tm.B = 1u;
    tm.L = desc->L;
    tm.C = desc->C_t;
    tm.Cm = desc->C_m;
    const uint64_t tmb = afm_metal_trimul_full_scratch_bytes_v1(&tm);
    if (tmb == 0u || !checked_align_up_256(tmb, plan.tm_bytes)) return false;
  }

  if (!plan_pair_ta_stage(plan.M_pair1, desc->C_t, desc->H_ta, desc->D_ta, eb, plan.ta)) {
    return false;
  }

  uint32_t biased = 0u;
  if (desc->blocks != nullptr) {
    for (uint32_t i = 0u; i < desc->n_blocks; ++i) {
      if (plan.is_swiglu && desc->blocks[i].pair_trans.b_down_or_2.buffer != nullptr) ++biased;
    }
  }
  if (!plan_transition_bytes(desc->dtype, plan.M_pair1, desc->C_t, desc->H_ff,
                             !plan.is_swiglu, desc->blocks != nullptr, biased, desc->n_blocks,
                             plan.pair_trans_bytes)) {
    return false;
  }

  uint64_t stage_peak = std::max(plan.tm_bytes, plan.ta.total_bytes);
  stage_peak = std::max(stage_peak, plan.pair_trans_bytes);
  stage_peak = std::max(stage_peak, plan.avg_relu_bytes);
  uint64_t total = 0u;
  if (!checked_add_u64(plan.stage_off, stage_peak, total)) return false;
  return checked_align_up_256(total, plan.total_bytes);
}

AfmMetalStatusV1 validate_opm_weights(
    const AfmMetalOpmWeightsV1& w,
    uint32_t C_m,
    uint32_t C_o,
    uint32_t C_z,
    uint64_t eb) {
  if (w.ln_b.buffer != nullptr && w.ln_g.buffer == nullptr) {
    set_error("MSA stack OPM ln_b requires ln_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t cm_f32 = 0u, wa_b = 0u, co_eb = 0u, wo_b = 0u, cz_eb = 0u;
  if (!checked_mul_u64(C_m, 4u, cm_f32) ||
      !checked_mul3_u64(C_o, C_m, eb, wa_b) ||
      !checked_mul_u64(C_o, eb, co_eb) ||
      !checked_mul4_u64(C_z, C_o, C_o, eb, wo_b) ||
      !checked_mul_u64(C_z, eb, cz_eb)) {
    set_error("Overflow validating OPM weight spans");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!span_opt_covers(w.ln_g, false, cm_f32, 4u, "opm.ln_g") ||
      !span_opt_covers(w.ln_b, false, cm_f32, 4u, "opm.ln_b") ||
      !span_covers(w.w_a, wa_b, eb, "opm.w_a") ||
      !span_opt_covers(w.b_a, false, co_eb, eb, "opm.b_a") ||
      !span_covers(w.w_b, wa_b, eb, "opm.w_b") ||
      !span_opt_covers(w.b_b, false, co_eb, eb, "opm.b_b") ||
      !span_covers(w.w_out, wo_b, eb, "opm.w_out") ||
      !span_opt_covers(w.b_out, false, cz_eb, eb, "opm.b_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  return AFM_METAL_OK;
}

AfmMetalStatusV1 validate_pwa_weights(
    const AfmMetalMsaPwaWeightsV1& w,
    uint32_t C_m,
    uint32_t C_z,
    uint32_t H_pwa,
    uint32_t D_pwa,
    uint64_t eb) {
  if ((w.z_ln_b.buffer != nullptr && w.z_ln_g.buffer == nullptr) ||
      (w.m_ln_b.buffer != nullptr && w.m_ln_g.buffer == nullptr)) {
    set_error("MSA stack PWA ln_b requires ln_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t cz_f32 = 0u, cm_f32 = 0u, wb_b = 0u, wvg_b = 0u, cm_eb = 0u;
  if (!checked_mul_u64(C_z, 4u, cz_f32) ||
      !checked_mul_u64(C_m, 4u, cm_f32) ||
      !checked_mul3_u64(H_pwa, C_z, eb, wb_b) ||
      !checked_mul4_u64(H_pwa, D_pwa, C_m, eb, wvg_b) ||
      !checked_mul_u64(C_m, eb, cm_eb)) {
    set_error("Overflow validating PWA weight spans");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!span_opt_covers(w.z_ln_g, false, cz_f32, 4u, "pwa.z_ln_g") ||
      !span_opt_covers(w.z_ln_b, false, cz_f32, 4u, "pwa.z_ln_b") ||
      !span_covers(w.w_b, wb_b, eb, "pwa.w_b") ||
      !span_opt_covers(w.m_ln_g, false, cm_f32, 4u, "pwa.m_ln_g") ||
      !span_opt_covers(w.m_ln_b, false, cm_f32, 4u, "pwa.m_ln_b") ||
      !span_covers(w.w_v, wvg_b, eb, "pwa.w_v") ||
      !span_covers(w.w_g, wvg_b, eb, "pwa.w_g") ||
      !span_covers(w.w_o, wvg_b, eb, "pwa.w_o") ||
      !span_opt_covers(w.b_o, false, cm_eb, eb, "pwa.b_o")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  return AFM_METAL_OK;
}

AfmMetalStatusV1 validate_transition_weights(
    const AfmMetalTransitionWeightsV1& w,
    uint32_t C,
    uint32_t H_ff,
    bool is_relu,
    uint64_t eb) {
  if (w.ln_g.buffer == nullptr) {
    set_error("Transition requires ln_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t c_f32 = 0u, hc_b = 0u, h_eb = 0u, c_eb = 0u;
  if (!checked_mul_u64(C, 4u, c_f32) ||
      !checked_mul3_u64(H_ff, C, eb, hc_b) ||
      !checked_mul_u64(H_ff, eb, h_eb) ||
      !checked_mul_u64(C, eb, c_eb)) {
    set_error("Overflow validating transition weight spans");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!span_covers(w.ln_g, c_f32, 4u, "trans.ln_g") ||
      !span_opt_covers(w.ln_b, false, c_f32, 4u, "trans.ln_b") ||
      !span_covers(w.w_gate_or_1, hc_b, eb, "trans.w_gate_or_1") ||
      !span_covers(w.w_down_or_2, hc_b, eb, "trans.w_down_or_2")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (is_relu) {
    if (!span_opt_covers(w.b_1, false, h_eb, eb, "trans.b_1") ||
        !span_opt_covers(w.b_down_or_2, false, c_eb, eb, "trans.b_2")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
  } else {
    if (!span_covers(w.w_val, hc_b, eb, "trans.w_val") ||
        !span_opt_covers(w.b_down_or_2, false, c_f32, 4u, "trans.b_down")) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
  }
  return AFM_METAL_OK;
}

AfmMetalStatusV1 validate_trimul_weights(
    const AfmMetalTriMulWeightsV1& w,
    uint32_t C_z,
    uint32_t C_m,
    uint64_t eb) {
  if (w.ln_in_g.buffer == nullptr) {
    set_error("TriMul requires ln_in_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (w.ln_out_b.buffer != nullptr && w.ln_out_g.buffer == nullptr) {
    set_error("TriMul ln_out_b requires ln_out_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t cz_f32 = 0u, cm_f32 = 0u, cmcz_b = 0u, czcz_b = 0u;
  if (!checked_mul_u64(C_z, 4u, cz_f32) ||
      !checked_mul_u64(C_m, 4u, cm_f32) ||
      !checked_mul3_u64(C_m, C_z, eb, cmcz_b) ||
      !checked_mul3_u64(C_z, C_z, eb, czcz_b)) {
    set_error("Overflow validating TriMul weight spans");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!span_covers(w.ln_in_g, cz_f32, 4u, "tm.ln_in_g") ||
      !span_opt_covers(w.ln_in_b, false, cz_f32, 4u, "tm.ln_in_b") ||
      !span_covers(w.w_a, cmcz_b, eb, "tm.w_a") ||
      !span_covers(w.w_ga, cmcz_b, eb, "tm.w_ga") ||
      !span_covers(w.w_b, cmcz_b, eb, "tm.w_b") ||
      !span_covers(w.w_gb, cmcz_b, eb, "tm.w_gb") ||
      !span_opt_covers(w.ln_out_g, false, cm_f32, 4u, "tm.ln_out_g") ||
      !span_opt_covers(w.ln_out_b, false, cm_f32, 4u, "tm.ln_out_b") ||
      !span_covers(w.w_out, cmcz_b, eb, "tm.w_out") ||
      !span_covers(w.w_g, czcz_b, eb, "tm.w_g")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  return AFM_METAL_OK;
}

AfmMetalStatusV1 validate_triattn_weights(
    const AfmMetalTriAttnWeightsV1& w,
    uint32_t C_z,
    uint32_t H_ta,
    uint32_t D_ta,
    uint64_t eb) {
  if (w.ln_g.buffer == nullptr) {
    set_error("TriAttn requires ln_g");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t cz_f32 = 0u, hdcz_b = 0u, hcz_b = 0u, cz_eb = 0u;
  if (!checked_mul_u64(C_z, 4u, cz_f32) ||
      !checked_mul4_u64(H_ta, D_ta, C_z, eb, hdcz_b) ||
      !checked_mul3_u64(H_ta, C_z, eb, hcz_b) ||
      !checked_mul_u64(C_z, eb, cz_eb)) {
    set_error("Overflow validating TriAttn weight spans");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!span_covers(w.ln_g, cz_f32, 4u, "ta.ln_g") ||
      !span_opt_covers(w.ln_b, false, cz_f32, 4u, "ta.ln_b") ||
      !span_covers(w.w_q, hdcz_b, eb, "ta.w_q") ||
      !span_covers(w.w_k, hdcz_b, eb, "ta.w_k") ||
      !span_covers(w.w_v, hdcz_b, eb, "ta.w_v") ||
      !span_covers(w.w_g, hdcz_b, eb, "ta.w_g") ||
      !span_covers(w.w_b, hcz_b, eb, "ta.w_b") ||
      !span_covers(w.w_o, hdcz_b, eb, "ta.w_o") ||
      !span_opt_covers(w.b_o, false, cz_eb, eb, "ta.b_o")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  return AFM_METAL_OK;
}

}  // namespace

extern "C" {

const char* afm_metal_msa_last_error_v1(void) {
  return g_msa_last_error.c_str();
}

/* ------------------------------------------------------------------------- */
/* 1. OuterProductMean                                                       */
/* ------------------------------------------------------------------------- */
uint64_t afm_metal_opm_scratch_bytes_v1(const AfmMetalOpmDescV1* desc) {
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalOpmDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_OPM_FLAG_VALID_MASK) != 0u) {
    return 0u;
  }
  OpmPlan plan{};
  if (!build_opm_plan(
          desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_o, desc->C_z,
          desc->chunk_s,
          (desc->flags & AFM_METAL_OPM_FLAG_HAS_MSA_MASK) != 0u,
          (desc->flags & AFM_METAL_OPM_FLAG_HAS_PAIR_MASK) != 0u,
          plan)) {
    return 0u;
  }
  return plan.total_bytes;
}

AfmMetalStatusV1 afm_metal_opm_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalOpmDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_device_and_encoder(mtl_device, mtl_encoder, dev, enc)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalOpmDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_OPM_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_opm_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_msa_mask = (desc->flags & AFM_METAL_OPM_FLAG_HAS_MSA_MASK) != 0u;
  const bool has_pair_mask = (desc->flags & AFM_METAL_OPM_FLAG_HAS_PAIR_MASK) != 0u;
  const bool has_ln = (desc->flags & AFM_METAL_OPM_FLAG_HAS_LN) != 0u;
  const bool has_ln_bias = (desc->flags & AFM_METAL_OPM_FLAG_HAS_LN_BIAS) != 0u;
  const bool has_ba = (desc->flags & AFM_METAL_OPM_FLAG_HAS_BA) != 0u;
  const bool has_bb = (desc->flags & AFM_METAL_OPM_FLAG_HAS_BB) != 0u;
  const bool has_bout = (desc->flags & AFM_METAL_OPM_FLAG_HAS_BOUT) != 0u;
  const bool bias_after_mean = (desc->flags & AFM_METAL_OPM_FLAG_BIAS_AFTER_MEAN) != 0u;
  const bool add_residual = (desc->flags & AFM_METAL_OPM_FLAG_ADD_RESIDUAL) != 0u;
  if (has_ln_bias && !has_ln) {
    set_error("AFM_METAL_OPM_FLAG_HAS_LN_BIAS requires HAS_LN");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  OpmPlan plan{};
  if (!build_opm_plan(
          desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_o, desc->C_z,
          desc->chunk_s, has_msa_mask, has_pair_mask, plan)) {
    set_error("Unsupported shape/dtype or overflow in afm_metal_opm_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }

  const uint64_t eb = plan.eb;
  uint64_t m_b = 0u, mm_b = 0u, pm_b = 0u, z_b = 0u;
  uint64_t wa_b = 0u, wo_b = 0u;
  checked_mul4_u64(desc->B, desc->S, desc->L, desc->C_m * eb, m_b);
  checked_mul4_u64(desc->B, desc->S, desc->L, 4u, mm_b);
  checked_mul3_u64(desc->B, desc->L, desc->L * 4u, pm_b);
  checked_mul4_u64(desc->B, desc->L, desc->L, desc->C_z * eb, z_b);
  checked_mul3_u64(desc->C_o, desc->C_m, eb, wa_b);
  checked_mul4_u64(desc->C_z, desc->C_o, desc->C_o, eb, wo_b);

  if (!span_covers(desc->m, m_b, eb, "m") ||
      !span_opt_covers(desc->msa_mask, has_msa_mask, mm_b, 4u, "msa_mask") ||
      !span_opt_covers(desc->pair_mask, has_pair_mask, pm_b, 4u, "pair_mask") ||
      !span_opt_covers(desc->ln_g, has_ln, uint64_t(desc->C_m) * 4u, 4u, "ln_g") ||
      !span_opt_covers(desc->ln_b, has_ln_bias, uint64_t(desc->C_m) * 4u, 4u, "ln_b") ||
      !span_covers(desc->w_a, wa_b, eb, "w_a") ||
      !span_opt_covers(desc->b_a, has_ba, uint64_t(desc->C_o) * eb, eb, "b_a") ||
      !span_covers(desc->w_b, wa_b, eb, "w_b") ||
      !span_opt_covers(desc->b_b, has_bb, uint64_t(desc->C_o) * eb, eb, "b_b") ||
      !span_covers(desc->w_out, wo_b, eb, "w_out") ||
      !span_opt_covers(desc->b_out, has_bout, uint64_t(desc->C_z) * eb, eb, "b_out") ||
      !span_covers(desc->z_out, z_b, eb, "z_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 ast = AFM_METAL_OK;
  if (!align_scratch_arena(desc->scratch, plan.total_bytes, arena, ast)) {
    return ast;
  }
  if (spans_overlap(arena, desc->m) ||
      spans_overlap(arena, desc->z_out) ||
      (has_msa_mask && spans_overlap(arena, desc->msa_mask)) ||
      (has_pair_mask && spans_overlap(arena, desc->pair_mask)) ||
      spans_overlap(desc->z_out, desc->m)) {
    set_error("Overlapping buffers in afm_metal_opm_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  AfmMetalOpmWeightsV1 w{desc->ln_g, desc->ln_b, desc->w_a, desc->b_a,
                         desc->w_b, desc->b_b, desc->w_out, desc->b_out};
  return encode_opm(
      dev, enc, desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_o, desc->C_z,
      has_ln, has_ln_bias, has_ba, has_bb, has_bout, bias_after_mean, add_residual,
      desc->eps, desc->opm_eps, desc->m, desc->msa_mask, desc->pair_mask, w, desc->z_out,
      plan, arena);
}

/* ------------------------------------------------------------------------- */
/* 2. AF3 MSA Pair-Weighted Averaging                                        */
/* ------------------------------------------------------------------------- */
uint64_t afm_metal_msa_pwa_scratch_bytes_v1(const AfmMetalMsaPwaDescV1* desc) {
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalMsaPwaDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PWA_FLAG_VALID_MASK) != 0u) {
    return 0u;
  }
  PwaPlan plan{};
  if (!build_pwa_plan(
          desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_z, desc->H, desc->D,
          desc->chunk_s,
          (desc->flags & AFM_METAL_PWA_FLAG_HAS_SEQ_MASK) != 0u,
          (desc->flags & AFM_METAL_PWA_FLAG_HAS_PAIR_MASK) != 0u,
          plan)) {
    return 0u;
  }
  return plan.total_bytes;
}

AfmMetalStatusV1 afm_metal_msa_pwa_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalMsaPwaDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_device_and_encoder(mtl_device, mtl_encoder, dev, enc)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalMsaPwaDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PWA_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_msa_pwa_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_seq_mask = (desc->flags & AFM_METAL_PWA_FLAG_HAS_SEQ_MASK) != 0u;
  const bool has_pair_mask = (desc->flags & AFM_METAL_PWA_FLAG_HAS_PAIR_MASK) != 0u;
  const bool has_z_ln = (desc->flags & AFM_METAL_PWA_FLAG_HAS_Z_LN) != 0u;
  const bool has_z_ln_bias = (desc->flags & AFM_METAL_PWA_FLAG_HAS_Z_LN_BIAS) != 0u;
  const bool has_m_ln = (desc->flags & AFM_METAL_PWA_FLAG_HAS_M_LN) != 0u;
  const bool has_m_ln_bias = (desc->flags & AFM_METAL_PWA_FLAG_HAS_M_LN_BIAS) != 0u;
  const bool has_bo = (desc->flags & AFM_METAL_PWA_FLAG_HAS_BO) != 0u;
  const bool add_residual = (desc->flags & AFM_METAL_PWA_FLAG_ADD_RESIDUAL) != 0u;
  if ((has_z_ln_bias && !has_z_ln) || (has_m_ln_bias && !has_m_ln)) {
    set_error("PWA LN bias flag requires corresponding HAS_*_LN flag");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  PwaPlan plan{};
  if (!build_pwa_plan(
          desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_z, desc->H, desc->D,
          desc->chunk_s, has_seq_mask, has_pair_mask, plan)) {
    set_error("Unsupported shape/dtype or overflow in afm_metal_msa_pwa_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }

  const uint64_t eb = plan.eb;
  const uint64_t hd = uint64_t(desc->H) * uint64_t(desc->D);
  uint64_t m_b = 0u, z_b = 0u, sm_b = 0u, pm_b = 0u, wb_b = 0u, wvg_b = 0u;
  checked_mul4_u64(desc->B, desc->S, desc->L, desc->C_m * eb, m_b);
  checked_mul4_u64(desc->B, desc->L, desc->L, desc->C_z * eb, z_b);
  checked_mul3_u64(desc->B, desc->L, 4u, sm_b);
  checked_mul3_u64(desc->B, desc->L, desc->L * 4u, pm_b);
  checked_mul3_u64(desc->H, desc->C_z, eb, wb_b);
  checked_mul3_u64(hd, desc->C_m, eb, wvg_b);

  if (!span_covers(desc->m, m_b, eb, "m") ||
      !span_covers(desc->z, z_b, eb, "z") ||
      !span_opt_covers(desc->seq_mask, has_seq_mask, sm_b, 4u, "seq_mask") ||
      !span_opt_covers(desc->pair_mask, has_pair_mask, pm_b, 4u, "pair_mask") ||
      !span_opt_covers(desc->z_ln_g, has_z_ln, uint64_t(desc->C_z) * 4u, 4u, "z_ln_g") ||
      !span_opt_covers(desc->z_ln_b, has_z_ln_bias, uint64_t(desc->C_z) * 4u, 4u, "z_ln_b") ||
      !span_covers(desc->w_b, wb_b, eb, "w_b") ||
      !span_opt_covers(desc->m_ln_g, has_m_ln, uint64_t(desc->C_m) * 4u, 4u, "m_ln_g") ||
      !span_opt_covers(desc->m_ln_b, has_m_ln_bias, uint64_t(desc->C_m) * 4u, 4u, "m_ln_b") ||
      !span_covers(desc->w_v, wvg_b, eb, "w_v") ||
      !span_covers(desc->w_g, wvg_b, eb, "w_g") ||
      !span_covers(desc->w_o, wvg_b, eb, "w_o") ||
      !span_opt_covers(desc->b_o, has_bo, uint64_t(desc->C_m) * eb, eb, "b_o") ||
      !span_covers(desc->m_out, m_b, eb, "m_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 ast = AFM_METAL_OK;
  if (!align_scratch_arena(desc->scratch, plan.total_bytes, arena, ast)) {
    return ast;
  }
  if (spans_overlap(arena, desc->m) ||
      spans_overlap(arena, desc->z) ||
      spans_overlap(arena, desc->m_out) ||
      (has_seq_mask && spans_overlap(arena, desc->seq_mask)) ||
      (has_pair_mask && spans_overlap(arena, desc->pair_mask)) ||
      spans_overlap(desc->m_out, desc->z) ||
      (spans_overlap(desc->m_out, desc->m) && !spans_equal(desc->m_out, desc->m))) {
    set_error("Overlapping buffers in afm_metal_msa_pwa_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  AfmMetalMsaPwaWeightsV1 w{desc->z_ln_g, desc->z_ln_b, desc->w_b, desc->m_ln_g, desc->m_ln_b,
                            desc->w_v, desc->w_g, desc->w_o, desc->b_o};
  return encode_pwa(
      dev, enc, desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_z, desc->H, desc->D,
      has_z_ln, has_z_ln_bias, has_m_ln, has_m_ln_bias, has_bo, add_residual, desc->eps,
      desc->m, desc->z, desc->seq_mask, desc->pair_mask, w, desc->m_out, plan, arena);
}

/* ------------------------------------------------------------------------- */
/* 3. AF2 MSA Row Attn w/ Pair Bias & Strided No-Transpose Col Attn          */
/* ------------------------------------------------------------------------- */
uint64_t afm_metal_msa_attn_scratch_bytes_v1(const AfmMetalMsaAttnDescV1* desc) {
  (void)desc;
  return 0u;  // Flash online softmax uses zero DRAM scratch.
}

AfmMetalStatusV1 afm_metal_msa_attn_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalMsaAttnDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_device_and_encoder(mtl_device, mtl_encoder, dev, enc)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalMsaAttnDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_MSA_ATTN_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_msa_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t eb = msa_dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->S == 0u || desc->L == 0u ||
      desc->H == 0u || desc->H > 32u || desc->D == 0u || desc->D > 128u) {
    set_error("Unsupported dtype or shape in afm_metal_msa_attn_v1 (require H<=32, D<=128)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool is_col = (desc->flags & AFM_METAL_MSA_ATTN_FLAG_COL) != 0u;
  const bool has_bias = (desc->flags & AFM_METAL_MSA_ATTN_FLAG_HAS_BIAS) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_MSA_ATTN_FLAG_HAS_MASK) != 0u;
  const bool has_gate = (desc->flags & AFM_METAL_MSA_ATTN_FLAG_HAS_GATE) != 0u;
  const bool write_lse = (desc->flags & AFM_METAL_MSA_ATTN_FLAG_WRITE_LSE) != 0u;
  if (is_col && has_bias) {
    set_error("MSA column attention does not accept pair_bias");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  uint64_t bsl = 0u, hd = 0u, qkv_b = 0u, bias_b = 0u, mask_b = 0u, lse_b = 0u;
  if (!checked_mul3_u64(desc->B, desc->S, desc->L, bsl) ||
      !checked_mul_u64(desc->H, desc->D, hd) ||
      !checked_mul3_u64(bsl, hd, eb, qkv_b) ||
      !checked_mul4_u64(desc->B, desc->L, desc->L, desc->H * eb, bias_b) ||
      !checked_mul_u64(bsl, 4u, mask_b) ||
      !checked_mul3_u64(bsl, desc->H, 4u, lse_b)) {
    set_error("Overflow computing buffer sizes in afm_metal_msa_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!span_covers(desc->q, qkv_b, eb, "q") ||
      !span_covers(desc->k, qkv_b, eb, "k") ||
      !span_covers(desc->v, qkv_b, eb, "v") ||
      !span_opt_covers(desc->pair_bias, has_bias, bias_b, eb, "pair_bias") ||
      !span_opt_covers(desc->msa_mask, has_mask, mask_b, 4u, "msa_mask") ||
      !span_opt_covers(desc->gate, has_gate, qkv_b, eb, "gate") ||
      !span_covers(desc->out, qkv_b, eb, "out") ||
      !span_opt_covers(desc->lse, write_lse, lse_b, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (spans_overlap(desc->out, desc->q) ||
      spans_overlap(desc->out, desc->k) ||
      spans_overlap(desc->out, desc->v) ||
      (has_bias && spans_overlap(desc->out, desc->pair_bias)) ||
      (has_mask && spans_overlap(desc->out, desc->msa_mask)) ||
      (has_gate && spans_overlap(desc->out, desc->gate)) ||
      (write_lse && (spans_overlap(desc->lse, desc->out) ||
                     spans_overlap(desc->lse, desc->q) ||
                     spans_overlap(desc->lse, desc->k) ||
                     spans_overlap(desc->lse, desc->v) ||
                     (has_bias && spans_overlap(desc->lse, desc->pair_bias)) ||
                     (has_mask && spans_overlap(desc->lse, desc->msa_mask)) ||
                     (has_gate && spans_overlap(desc->lse, desc->gate))))) {
    set_error("Overlapping output buffer in afm_metal_msa_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLComputePipelineState> pso = get_dual_pso(dev, desc->dtype, "afm_msa_attn_fwd", 128u);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  AfmMsaAttnParamsGpu params{};
  params.B = desc->B;
  params.S = desc->S;
  params.L = desc->L;
  params.H = desc->H;
  params.D = desc->D;
  params.flags = desc->flags;
  params.scale = (desc->scale != 0.0f) ? desc->scale : (1.0f / std::sqrt(static_cast<float>(desc->D)));

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q, 0);
  bind_span(enc, desc->k, 1);
  bind_span(enc, desc->v, 2);
  bind_span_or_dummy(enc, has_bias ? desc->pair_bias : span_empty(), 3, dev);
  bind_span_or_dummy(enc, has_mask ? desc->msa_mask : span_empty(), 4, dev);
  bind_span_or_dummy(enc, has_gate ? desc->gate : span_empty(), 5, dev);
  bind_span(enc, desc->out, 6);
  bind_span_or_dummy(enc, write_lse ? desc->lse : span_empty(), 7, dev);
  [enc setBytes:&params length:sizeof(params) atIndex:8];

  const NSUInteger seq_len = is_col ? NSUInteger(desc->S) : NSUInteger(desc->L);
  const NSUInteger lines = is_col ? NSUInteger(desc->L) : NSUInteger(desc->S);
  const NSUInteger q_tiles = (seq_len + 31u) / 32u;
  [enc dispatchThreadgroups:MTLSizeMake(q_tiles, lines, NSUInteger(desc->B) * NSUInteger(desc->H))
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

/* ------------------------------------------------------------------------- */
/* 4. Single-Encoder N-Block AF3 MsaModule Stack                             */
/* ------------------------------------------------------------------------- */
uint64_t afm_metal_msa_stack_scratch_bytes_v1(const AfmMetalMsaStackDescV1* desc) {
  MsaStackPlan plan{};
  if (!build_msa_stack_plan(desc, plan)) return 0u;
  return plan.total_bytes;
}

AfmMetalStatusV1 afm_metal_msa_stack_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalMsaStackDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_device_and_encoder(mtl_device, mtl_encoder, dev, enc)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc == nullptr || desc->blocks == nullptr || desc->n_blocks == 0u) {
    set_error("Invalid descriptor or NULL blocks in afm_metal_msa_stack_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  MsaStackPlan plan{};
  if (!build_msa_stack_plan(desc, plan)) {
    set_error("Unsupported config or overflow in afm_metal_msa_stack_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }

  const uint64_t eb = plan.eb;
  uint64_t m_b = 0u, z_b = 0u, mm_b = 0u, pm_b = 0u, sm_b = 0u;
  checked_mul4_u64(desc->B, desc->S, desc->L, desc->C_m * eb, m_b);
  checked_mul4_u64(desc->B, desc->L, desc->L, desc->C_z * eb, z_b);
  checked_mul4_u64(desc->B, desc->S, desc->L, 4u, mm_b);
  checked_mul3_u64(desc->B, desc->L, desc->L * 4u, pm_b);
  checked_mul3_u64(desc->B, desc->L, 4u, sm_b);

  if (!span_covers(desc->m_inout, m_b, eb, "m_inout") ||
      !span_covers(desc->z_inout, z_b, eb, "z_inout") ||
      !span_opt_covers(desc->msa_mask, plan.has_msa_mask, mm_b, 4u, "msa_mask") ||
      !span_opt_covers(desc->pair_mask, plan.has_pair_mask, pm_b, 4u, "pair_mask") ||
      !span_opt_covers(desc->seq_mask, plan.has_seq_mask, sm_b, 4u, "seq_mask")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 ast = AFM_METAL_OK;
  if (!align_scratch_arena(desc->workspace, plan.total_bytes, arena, ast)) {
    return ast;
  }
  if (spans_overlap(arena, desc->m_inout) ||
      spans_overlap(arena, desc->z_inout) ||
      spans_overlap(desc->m_inout, desc->z_inout) ||
      (plan.has_msa_mask && spans_overlap(arena, desc->msa_mask)) ||
      (plan.has_pair_mask && spans_overlap(arena, desc->pair_mask)) ||
      (plan.has_seq_mask && spans_overlap(arena, desc->seq_mask))) {
    set_error("Overlapping buffers in afm_metal_msa_stack_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  /* Validate all active block weight/bias/LN spans upfront before encoding any commands. */
  for (uint32_t blk_idx = 0u; blk_idx < desc->n_blocks; ++blk_idx) {
    const AfmMetalMsaBlockV1& blk = desc->blocks[blk_idx];
    AfmMetalStatusV1 vst = validate_opm_weights(blk.opm, desc->C_m, desc->C_o, desc->C_z, eb);
    if (vst != AFM_METAL_OK) return vst;
    const bool skip_msa = plan.skip_last_msa && (blk_idx + 1u == desc->n_blocks);
    if (!skip_msa) {
      vst = validate_pwa_weights(blk.pwa, desc->C_m, desc->C_z, desc->H_pwa, desc->D_pwa, eb);
      if (vst != AFM_METAL_OK) return vst;
      vst = validate_transition_weights(blk.msa_trans, desc->C_m, desc->H_m_ff, plan.msa_is_relu, eb);
      if (vst != AFM_METAL_OK) return vst;
    }
    vst = validate_trimul_weights(blk.tm_out, desc->C_z, desc->C_tm, eb);
    if (vst != AFM_METAL_OK) return vst;
    vst = validate_trimul_weights(blk.tm_in, desc->C_z, desc->C_tm, eb);
    if (vst != AFM_METAL_OK) return vst;
    if (plan.HD_ta != 0u) {
      vst = validate_triattn_weights(blk.ta_start, desc->C_z, desc->H_ta, desc->D_ta, eb);
      if (vst != AFM_METAL_OK) return vst;
      vst = validate_triattn_weights(blk.ta_end, desc->C_z, desc->H_ta, desc->D_ta, eb);
      if (vst != AFM_METAL_OK) return vst;
    }
    vst = validate_transition_weights(blk.pair_trans, desc->C_z, desc->H_z_ff, plan.pair_is_relu, eb);
    if (vst != AFM_METAL_OK) return vst;
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  const float eff_opm_eps = (desc->opm_eps > 0.0f) ? desc->opm_eps : 1e-3f;
  void* enc_ptr = (__bridge void*)enc;
  const uint64_t slcm_bytes = uint64_t(desc->S) * desc->L * desc->C_m * eb;

  auto run_opm = [&](const AfmMetalMsaBlockV1& blk) -> AfmMetalStatusV1 {
    if (blk.opm.ln_b.buffer != nullptr && blk.opm.ln_g.buffer == nullptr) {
      set_error("MSA stack OPM ln_b requires ln_g");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    return encode_opm(
        dev, enc, desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_o, desc->C_z,
        blk.opm.ln_g.buffer != nullptr, blk.opm.ln_b.buffer != nullptr,
        blk.opm.b_a.buffer != nullptr, blk.opm.b_b.buffer != nullptr,
        blk.opm.b_out.buffer != nullptr, plan.opm_bias_after_mean, /*add_residual=*/true,
        eff_eps, eff_opm_eps, desc->m_inout, desc->msa_mask, desc->pair_mask,
        blk.opm, desc->z_inout, plan.opm, span_slice(arena, 0u, plan.opm.total_bytes));
  };

  auto run_pwa_and_mtrans = [&](const AfmMetalMsaBlockV1& blk) -> AfmMetalStatusV1 {
    if ((blk.pwa.z_ln_b.buffer != nullptr && blk.pwa.z_ln_g.buffer == nullptr) ||
        (blk.pwa.m_ln_b.buffer != nullptr && blk.pwa.m_ln_g.buffer == nullptr)) {
      set_error("MSA stack PWA ln_b requires ln_g");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    AfmMetalStatusV1 st = encode_pwa(
        dev, enc, desc->dtype, desc->B, desc->S, desc->L, desc->C_m, desc->C_z,
        desc->H_pwa, desc->D_pwa,
        blk.pwa.z_ln_g.buffer != nullptr, blk.pwa.z_ln_b.buffer != nullptr,
        blk.pwa.m_ln_g.buffer != nullptr, blk.pwa.m_ln_b.buffer != nullptr,
        blk.pwa.b_o.buffer != nullptr, /*add_residual=*/true, eff_eps,
        desc->m_inout, desc->z_inout, desc->seq_mask, desc->pair_mask,
        blk.pwa, desc->m_inout, plan.pwa, span_slice(arena, 0u, plan.pwa.total_bytes),
        plan.has_msa_mask ? desc->msa_mask : span_empty());
    if (st != AFM_METAL_OK) return st;

    const AfmMetalSpanV1 mt_sc = span_slice(arena, 0u, plan.msa_trans_bytes);
    for (uint32_t b = 0u; b < desc->B; ++b) {
      for (uint32_t s0 = 0u; s0 < desc->S; s0 += plan.eff_chunk_s) {
        const uint32_t R = std::min(plan.eff_chunk_s, desc->S - s0);
        const uint64_t off = uint64_t(b) * slcm_bytes + uint64_t(s0) * desc->L * desc->C_m * eb;
        const uint64_t bytes = uint64_t(R) * desc->L * desc->C_m * eb;
        st = call_transition(
            enc_ptr, desc->dtype, R * desc->L, desc->C_m, desc->H_m_ff,
            plan.msa_is_relu, eff_eps, blk.msa_trans,
            span_slice(desc->m_inout, off, bytes), mt_sc);
        if (st != AFM_METAL_OK) return st;
      }
    }
    return AFM_METAL_OK;
  };

  for (uint32_t blk_idx = 0u; blk_idx < desc->n_blocks; ++blk_idx) {
    const AfmMetalMsaBlockV1& blk = desc->blocks[blk_idx];
    const bool skip_msa = plan.skip_last_msa && (blk_idx + 1u == desc->n_blocks);
    AfmMetalStatusV1 st = AFM_METAL_OK;
    if (skip_msa) {
      st = run_opm(blk);
      if (st != AFM_METAL_OK) return st;
    } else if (plan.opm_after_pwa) {
      st = run_pwa_and_mtrans(blk);
      if (st != AFM_METAL_OK) return st;
      st = run_opm(blk);
      if (st != AFM_METAL_OK) return st;
    } else {
      st = run_opm(blk);
      if (st != AFM_METAL_OK) return st;
      st = run_pwa_and_mtrans(blk);
      if (st != AFM_METAL_OK) return st;
    }

    st = call_pair_trimul(
        enc_ptr, desc->dtype, desc->B, desc->L, desc->C_z, desc->C_tm,
        plan.has_pair_mask, /*is_incoming=*/false, eff_eps,
        blk.tm_out, desc->z_inout, desc->pair_mask, span_slice(arena, 0u, plan.tm_bytes));
    if (st != AFM_METAL_OK) return st;

    st = call_pair_trimul(
        enc_ptr, desc->dtype, desc->B, desc->L, desc->C_z, desc->C_tm,
        plan.has_pair_mask, /*is_incoming=*/true, eff_eps,
        blk.tm_in, desc->z_inout, desc->pair_mask, span_slice(arena, 0u, plan.tm_bytes));
    if (st != AFM_METAL_OK) return st;

    if (plan.HD_ta != 0u) {
      st = call_pair_triattn(
          enc_ptr, desc->dtype, desc->B, desc->L, desc->C_z, desc->H_ta, desc->D_ta,
          plan.has_pair_mask, /*is_ending=*/false, /*end_bias_no_transpose=*/false, eff_eps,
          blk.ta_start, desc->z_inout, desc->pair_mask, plan.ta, arena);
      if (st != AFM_METAL_OK) return st;

      st = call_pair_triattn(
          enc_ptr, desc->dtype, desc->B, desc->L, desc->C_z, desc->H_ta, desc->D_ta,
          plan.has_pair_mask, /*is_ending=*/true, plan.end_bias_no_transpose, eff_eps,
          blk.ta_end, desc->z_inout, desc->pair_mask, plan.ta, arena);
      if (st != AFM_METAL_OK) return st;
    }

    st = call_transition(
        enc_ptr, desc->dtype, plan.M_pair, desc->C_z, desc->H_z_ff,
        plan.pair_is_relu, eff_eps, blk.pair_trans, desc->z_inout,
        span_slice(arena, 0u, plan.pair_trans_bytes));
    if (st != AFM_METAL_OK) return st;
  }
  return AFM_METAL_OK;
}

/* ------------------------------------------------------------------------- */
/* 5. Single-Encoder C_t TemplatePairStack                                   */
/* ------------------------------------------------------------------------- */
uint64_t afm_metal_template_stack_scratch_bytes_v1(const AfmMetalTemplateStackDescV1* desc) {
  TemplatePlan plan{};
  if (!build_template_plan(desc, plan)) return 0u;
  return plan.total_bytes;
}

AfmMetalStatusV1 afm_metal_template_stack_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalTemplateStackDescV1* desc) {
  clear_error();
  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  if (!validate_device_and_encoder(mtl_device, mtl_encoder, dev, enc)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc == nullptr || desc->blocks == nullptr || desc->n_blocks == 0u) {
    set_error("Invalid descriptor or NULL blocks in afm_metal_template_stack_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  TemplatePlan plan{};
  if (!build_template_plan(desc, plan)) {
    set_error("Unsupported config or overflow in afm_metal_template_stack_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }

  const uint64_t eb = plan.eb;
  uint64_t t_in_b = 0u, out_b = 0u, pm_b = 0u, tm_b = 0u, wo_b = 0u;
  checked_mul4_u64(desc->B, desc->N_tmpl, plan.M_pair1, desc->C_t * eb, t_in_b);
  if (plan.no_tail) {
    out_b = t_in_b;
  } else {
    checked_mul3_u64(desc->B, plan.M_pair1, desc->C_z * eb, out_b);
    checked_mul3_u64(desc->C_z, desc->C_t, eb, wo_b);
  }
  checked_mul3_u64(desc->B, plan.M_pair1, 4u, pm_b);
  checked_mul3_u64(desc->B, desc->N_tmpl, 4u, tm_b);

  if (!span_covers(desc->tmpl_in, t_in_b, eb, "tmpl_in") ||
      !span_opt_covers(desc->pair_mask, plan.has_pair_mask, pm_b, 4u, "pair_mask") ||
      !span_opt_covers(desc->tmpl_mask, plan.has_tmpl_mask, tm_b, 4u, "tmpl_mask") ||
      !span_opt_covers(desc->out_ln_g, plan.has_out_ln, uint64_t(desc->C_t) * 4u, 4u, "out_ln_g") ||
      !span_opt_covers(desc->out_ln_b, plan.has_out_ln_bias, uint64_t(desc->C_t) * 4u, 4u, "out_ln_b") ||
      !span_opt_covers(desc->w_out, !plan.no_tail, wo_b, eb, "w_out") ||
      !span_opt_covers(desc->b_out, plan.has_out_bias, uint64_t(desc->C_z) * eb, eb, "b_out") ||
      !span_covers(desc->out, out_b, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  AfmMetalSpanV1 arena{};
  AfmMetalStatusV1 ast = AFM_METAL_OK;
  if (!align_scratch_arena(desc->workspace, plan.total_bytes, arena, ast)) {
    return ast;
  }
  if (spans_overlap(arena, desc->tmpl_in) ||
      spans_overlap(arena, desc->out) ||
      (plan.has_pair_mask && spans_overlap(arena, desc->pair_mask)) ||
      (plan.has_tmpl_mask && spans_overlap(arena, desc->tmpl_mask)) ||
      (!plan.no_tail && spans_overlap(desc->out, desc->tmpl_in)) ||
      (plan.no_tail && spans_overlap(desc->out, desc->tmpl_in) && !spans_equal(desc->out, desc->tmpl_in))) {
    set_error("Overlapping buffers in afm_metal_template_stack_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  /* Validate all active block weight/bias/LN spans upfront before encoding any commands. */
  for (uint32_t blk_idx = 0u; blk_idx < desc->n_blocks; ++blk_idx) {
    const AfmMetalTemplateBlockV1& blk = desc->blocks[blk_idx];
    AfmMetalStatusV1 vst = validate_trimul_weights(blk.tm_out, desc->C_t, desc->C_m, eb);
    if (vst != AFM_METAL_OK) return vst;
    vst = validate_trimul_weights(blk.tm_in, desc->C_t, desc->C_m, eb);
    if (vst != AFM_METAL_OK) return vst;
    if (desc->H_ta != 0u) {
      vst = validate_triattn_weights(blk.ta_start, desc->C_t, desc->H_ta, desc->D_ta, eb);
      if (vst != AFM_METAL_OK) return vst;
      vst = validate_triattn_weights(blk.ta_end, desc->C_t, desc->H_ta, desc->D_ta, eb);
      if (vst != AFM_METAL_OK) return vst;
    }
    vst = validate_transition_weights(blk.pair_trans, desc->C_t, desc->H_ff, !plan.is_swiglu, eb);
    if (vst != AFM_METAL_OK) return vst;
  }

  const char* sfx = msa_dtype_suffix(desc->dtype);
  id<MTLComputePipelineState> copy_pso = get_sg_pso(dev, std::string("afm_tmpl_copy_") + sfx, 128u);
  id<MTLComputePipelineState> accum_pso = nil;
  id<MTLComputePipelineState> relu_pso = nil;
  if (!plan.no_tail) {
    accum_pso = get_sg_pso(dev, std::string("afm_tmpl_accum_ln_f32_") + sfx, 128u);
    relu_pso = get_sg_pso(dev, std::string("afm_tmpl_tail_relu_") + sfx, 256u);
  }
  if (copy_pso == nil || (!plan.no_tail && (accum_pso == nil || relu_pso == nil))) {
    return AFM_METAL_ERR_COMPILE;
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  void* enc_ptr = (__bridge void*)enc;
  const uint64_t one_t_elems = uint64_t(plan.M_pair1) * uint64_t(desc->C_t);
  const uint64_t one_t_bytes = one_t_elems * eb;
  const uint64_t one_pm_bytes = uint64_t(plan.M_pair1) * 4u;
  const uint64_t one_out_bytes = uint64_t(plan.M_pair1) * uint64_t(desc->C_z) * eb;
  const AfmMetalSpanV1 stage_arena = span_slice(arena, plan.stage_off, plan.total_bytes - plan.stage_off);
  const AfmMetalSpanV1 tmpl_sum = plan.no_tail
      ? span_empty()
      : span_slice(arena, plan.tmpl_sum_off, plan.tmpl_sum_bytes);

  const uint32_t tail_base_flags = (plan.has_out_ln ? 1u : 0u) |
                                   (plan.has_out_ln_bias ? 2u : 0u) |
                                   (plan.has_pair_mask ? 4u : 0u) |
                                   (plan.has_tmpl_mask ? 8u : 0u);

  for (uint32_t b = 0u; b < desc->B; ++b) {
    const AfmMetalSpanV1 pm_b_slice = plan.has_pair_mask
        ? span_slice(desc->pair_mask, uint64_t(b) * one_pm_bytes, one_pm_bytes)
        : span_empty();

    for (uint32_t t = 0u; t < desc->N_tmpl; ++t) {
      const uint64_t t_off = (uint64_t(b) * desc->N_tmpl + t) * one_t_bytes;
      const AfmMetalSpanV1 t_in_slice = span_slice(desc->tmpl_in, t_off, one_t_bytes);
      const AfmMetalSpanV1 t_work = plan.no_tail
          ? span_slice(desc->out, t_off, one_t_bytes)
          : span_slice(arena, plan.t_work_off, plan.t_work_bytes);

      if (!spans_equal(t_work, t_in_slice)) {
        [enc setComputePipelineState:copy_pso];
        bind_span(enc, t_in_slice, 0);
        bind_span(enc, t_work, 1);
        [enc setBytes:&one_t_elems length:sizeof(one_t_elems) atIndex:2];
        const NSUInteger tg_copy = static_cast<NSUInteger>(std::min<uint64_t>((one_t_elems + 255u) / 256u, 65535u));
        [enc dispatchThreadgroups:MTLSizeMake(tg_copy, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_concurrent_barrier(enc);
      }

      for (uint32_t blk_idx = 0u; blk_idx < desc->n_blocks; ++blk_idx) {
        const AfmMetalTemplateBlockV1& blk = desc->blocks[blk_idx];
        AfmMetalStatusV1 st = AFM_METAL_OK;
        auto run_tms = [&]() -> AfmMetalStatusV1 {
          AfmMetalStatusV1 s = call_pair_trimul(
              enc_ptr, desc->dtype, 1u, desc->L, desc->C_t, desc->C_m,
              plan.has_pair_mask, /*is_incoming=*/false, eff_eps,
              blk.tm_out, t_work, pm_b_slice, span_slice(stage_arena, 0u, plan.tm_bytes));
          if (s != AFM_METAL_OK) return s;
          return call_pair_trimul(
              enc_ptr, desc->dtype, 1u, desc->L, desc->C_t, desc->C_m,
              plan.has_pair_mask, /*is_incoming=*/true, eff_eps,
              blk.tm_in, t_work, pm_b_slice, span_slice(stage_arena, 0u, plan.tm_bytes));
        };
        auto run_tas = [&]() -> AfmMetalStatusV1 {
          if (desc->H_ta == 0u) return AFM_METAL_OK;
          AfmMetalStatusV1 s = call_pair_triattn(
              enc_ptr, desc->dtype, 1u, desc->L, desc->C_t, desc->H_ta, desc->D_ta,
              plan.has_pair_mask, /*is_ending=*/false, /*end_bias_no_transpose=*/false, eff_eps,
              blk.ta_start, t_work, pm_b_slice, plan.ta, stage_arena);
          if (s != AFM_METAL_OK) return s;
          return call_pair_triattn(
              enc_ptr, desc->dtype, 1u, desc->L, desc->C_t, desc->H_ta, desc->D_ta,
              plan.has_pair_mask, /*is_ending=*/true, /*end_bias_no_transpose=*/false, eff_eps,
              blk.ta_end, t_work, pm_b_slice, plan.ta, stage_arena);
        };

        if (plan.ta_first) {
          st = run_tas();
          if (st != AFM_METAL_OK) return st;
          st = run_tms();
          if (st != AFM_METAL_OK) return st;
        } else {
          st = run_tms();
          if (st != AFM_METAL_OK) return st;
          st = run_tas();
          if (st != AFM_METAL_OK) return st;
        }

        st = call_transition(
            enc_ptr, desc->dtype, plan.M_pair1, desc->C_t, desc->H_ff,
            !plan.is_swiglu, eff_eps, blk.pair_trans, t_work,
            span_slice(stage_arena, 0u, plan.pair_trans_bytes));
        if (st != AFM_METAL_OK) return st;
      }

      if (!plan.no_tail) {
        AfmTmplTailParamsGpu tp{desc->L, desc->C_t, b, desc->N_tmpl, t,
                                tail_base_flags | ((t == 0u) ? 0u : 16u),
                                eff_eps, 1.0f / static_cast<float>(desc->N_tmpl),
                                1.0f / static_cast<float>(desc->C_t), 0u};
        [enc setComputePipelineState:accum_pso];
        bind_span(enc, t_work, 0);
        bind_span_or_dummy(enc, plan.has_out_ln ? desc->out_ln_g : span_empty(), 1, dev);
        bind_span_or_dummy(enc, plan.has_out_ln_bias ? desc->out_ln_b : span_empty(), 2, dev);
        bind_span_or_dummy(enc, plan.has_pair_mask ? desc->pair_mask : span_empty(), 3, dev);
        bind_span_or_dummy(enc, plan.has_tmpl_mask ? desc->tmpl_mask : span_empty(), 4, dev);
        bind_span(enc, tmpl_sum, 5);
        [enc setBytes:&tp length:sizeof(tp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(plan.M_pair1) + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_concurrent_barrier(enc);
      }
    }

    if (!plan.no_tail) {
      const AfmMetalSpanV1 avg_relu = span_slice(stage_arena, 0u, plan.avg_relu_bytes);
      AfmTmplTailParamsGpu tp{desc->L, desc->C_t, b, desc->N_tmpl, 0u,
                              tail_base_flags, eff_eps,
                              1.0f / static_cast<float>(desc->N_tmpl),
                              1.0f / static_cast<float>(desc->C_t), 0u};
      [enc setComputePipelineState:relu_pso];
      bind_span(enc, tmpl_sum, 0);
      bind_span_or_dummy(enc, plan.has_pair_mask ? desc->pair_mask : span_empty(), 1, dev);
      bind_span_or_dummy(enc, plan.has_tmpl_mask ? desc->tmpl_mask : span_empty(), 2, dev);
      bind_span(enc, avg_relu, 3);
      [enc setBytes:&tp length:sizeof(tp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(one_t_elems) + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      maybe_concurrent_barrier(enc);

      const AfmMetalSpanV1 out_b_slice = span_slice(desc->out, uint64_t(b) * one_out_bytes, one_out_bytes);
      AfmMetalStatusV1 st = call_gemm(
          enc_ptr, desc->dtype, plan.M_pair1, desc->C_z, desc->C_t, eff_eps,
          avg_relu, desc->w_out, plan.has_out_bias ? desc->b_out : span_empty(),
          span_empty(), out_b_slice);
      if (st != AFM_METAL_OK) return st;
    }
  }
  return AFM_METAL_OK;
}

}  /* extern "C" */
