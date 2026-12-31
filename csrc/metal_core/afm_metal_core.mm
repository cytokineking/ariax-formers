/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic Apple Silicon Metal runtime core
 * (`libariax_formers_core_metal.dylib`).
 *
 * - Loads precompiled `ariax_formers.metallib` when available, else compiles
 *   `afm_metal_kernels.metal` via `afm_metal_compile_library_v1` (MSL 3.1,
 *   strict IEEE-FP32 safe math).
 * - Lazily discovers and compiles modular Wave 1 kernel libraries from
 *   `<dylib_dir>/kernels/` (or `AFM_METAL_KERNELS_DIR`):
 *     * portable MSL 3.1: `afm_gemm_sg.metal`, `afm_attn_sg.metal`,
 *       `afm_trimul_sg.metal`
 *     * Apple10 Metal 4 (`-std=metal4.0`): `afm_gemm_m4.metal`,
 *       `afm_attn_m4.metal`, `afm_trimul_m4.metal` (when caps report
 *       `supports_mpp_matmul2d_bf16 || supports_mpp_matmul2d_f16` and
 *       `AFM_METAL_DISABLE_MSL4` is not enabled).
 * - Builds and caches `id<MTLComputePipelineState>` objects via
 *   `afm_metal_new_pso_cached_v1` (`MTLBinaryArchive` disk cache + in-memory
 *   map keyed by `(library_ptr, fn_name)`).
 * - Binds a valid zeroed dummy buffer to every optional `[[buffer(N)]]` slot
 *   so `MTL_DEBUG_LAYER=1` never aborts with missing buffer bindings.
 * - Encodes directly onto caller-owned `id<MTLComputeCommandEncoder>` and
 *   NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "afm_metal_caps.h"
#include "afm_metal_v1.h"

#include <CommonCrypto/CommonDigest.h>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

namespace {

enum class ModDomain : size_t {
  Gemm = 0,
  Attn = 1,
  TriMul = 2,
};

struct ModularLibEntry {
  id<MTLLibrary> lib = nil;
  NSString* cache_key = nil;
  std::string kernels_dir;
  bool attempted = false;
};

constexpr size_t kNumModDomains = 3u;

std::shared_mutex g_state_mutex;
std::atomic<bool> g_initialized{false};
std::atomic<void*> g_device_ptr{nullptr};
std::atomic<const char*> g_shader_mode{"uninitialized"};
id<MTLDevice> g_device = nil;
id<MTLLibrary> g_library = nil;
NSString* g_library_cache_key = nil;
AfmMetalDeviceCapsV1 g_caps{};
bool g_m4_caps_queried = false;
ModularLibEntry g_mod_sg[kNumModDomains]{};
ModularLibEntry g_mod_m4[kNumModDomains]{};
id<MTLLibrary> g_cast_helper_lib = nil;
NSString* g_cast_helper_key = nil;
bool g_cast_helper_attempted = false;
std::unordered_map<std::string, id<MTLComputePipelineState>> g_pipelines;
thread_local std::string g_last_error;

std::mutex g_scratch_mutex;
id<MTLDevice> g_dummy_zero_dev = nil;
id<MTLBuffer> g_dummy_zero_buf = nil;

NSString* const kAfmCastF32HelperSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void afm_cast_f32_to_f16(\n"
     "    device const float* src [[buffer(0)]],\n"
     "    device half* dst [[buffer(1)]],\n"
     "    constant uint& n [[buffer(2)]],\n"
     "    uint tid [[thread_position_in_grid]]) {\n"
     "  if (tid < n) dst[tid] = half(src[tid]);\n"
     "}\n"
     "kernel void afm_cast_f32_to_bf16(\n"
     "    device const float* src [[buffer(0)]],\n"
     "    device bfloat* dst [[buffer(1)]],\n"
     "    constant uint& n [[buffer(2)]],\n"
     "    uint tid [[thread_position_in_grid]]) {\n"
     "  if (tid < n) dst[tid] = bfloat(src[tid]);\n"
     "}\n";

void clear_error() {
  g_last_error.clear();
}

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

void set_error_nsstring(const char* prefix, NSString* msg) {
  if (msg != nil && msg.UTF8String != nullptr) {
    set_error(std::string(prefix) + ": " + msg.UTF8String);
  } else {
    set_error(prefix);
  }
}

bool env_truthy(const char* name) {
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

bool env_msl4_disabled() {
  return env_truthy("AFM_METAL_DISABLE_MSL4");
}

bool env_wide_gemm_enabled() {
  return env_truthy("AFM_METAL_WIDE_GEMM");
}

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

NSString* sha256_bytes_hex(const void* data, size_t len) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data, static_cast<CC_LONG>(len), digest);
  NSMutableString* hex = [NSMutableString stringWithCapacity:CC_SHA256_DIGEST_LENGTH * 2];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    [hex appendFormat:@"%02x", digest[i]];
  }
  return hex;
}

NSString* sha256_nsstring_hex(NSString* s) {
  NSData* data = (s != nil) ? [s dataUsingEncoding:NSUTF8StringEncoding] : nil;
  if (data == nil) return @"0000000000000000";
  return sha256_bytes_hex(data.bytes, static_cast<size_t>(data.length));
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
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  [enc setBuffer:buf offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
}

id<MTLBuffer> get_dummy_zero_buffer(id<MTLDevice> dev) {
  if (dev == nil) return nil;
  std::lock_guard<std::mutex> lk(g_scratch_mutex);
  if (g_dummy_zero_dev == dev && g_dummy_zero_buf != nil) {
    return g_dummy_zero_buf;
  }
  id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
  if (buf != nil) {
    std::memset(buf.contents, 0, 256);
    g_dummy_zero_dev = dev;
    g_dummy_zero_buf = buf;
  }
  return buf;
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

bool alloc_private_buffer(
    id<MTLDevice> dev,
    uint64_t need_bytes,
    const char* label,
    id<MTLBuffer> __strong& out_buf) {
  if (need_bytes == 0u) {
    out_buf = nil;
    return true;
  }
  if (dev == nil) {
    set_error(std::string("No Metal device available for ") + label);
    return false;
  }
  if (need_bytes > static_cast<uint64_t>(dev.maxBufferLength)) {
    set_error(std::string(label) + " scratch size exceeds maxBufferLength");
    return false;
  }
  id<MTLBuffer> buf = [dev newBufferWithLength:static_cast<NSUInteger>(need_bytes)
                                       options:MTLResourceStorageModePrivate];
  if (buf == nil) {
    set_error(std::string("Failed to allocate ") + label + " scratch MTLBuffer");
    return false;
  }
  out_buf = buf;
  return true;
}

// Acquire either a 256-byte-aligned sub-range of caller-provided `scratch`
// or a single per-invocation private MTLBuffer retained by the command buffer.
bool acquire_scratch_arena(
    id<MTLDevice> dev,
    const AfmMetalSpanV1& caller_scratch,
    uint64_t need_bytes,
    const char* label,
    id<MTLBuffer> __strong& owned_buf,
    AfmMetalSpanV1& arena_out) {
  owned_buf = nil;
  arena_out = AfmMetalSpanV1{nullptr, 0u, 0u};
  if (need_bytes == 0u) return true;
  if (caller_scratch.buffer != nullptr) {
    uint64_t aligned_off = 0u;
    if (!checked_align_up_256(caller_scratch.offset, aligned_off)) {
      set_error(std::string("Overflow aligning scratch offset for ") + label);
      return false;
    }
    const uint64_t pad = aligned_off - caller_scratch.offset;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)caller_scratch.buffer;
    const uint64_t buf_len = static_cast<uint64_t>(buf.length);
    if (caller_scratch.offset > buf_len ||
        caller_scratch.bytes > buf_len - caller_scratch.offset) {
      set_error(std::string("Caller scratch span exceeds MTLBuffer length for ") + label);
      return false;
    }
    if (pad > caller_scratch.bytes || (caller_scratch.bytes - pad) < need_bytes) {
      set_error(std::string("Caller scratch span too small for ") + label);
      return false;
    }
    arena_out = AfmMetalSpanV1{caller_scratch.buffer, aligned_off, need_bytes};
    return true;
  }
  if (!alloc_private_buffer(dev, need_bytes, label, owned_buf)) {
    return false;
  }
  arena_out = AfmMetalSpanV1{(__bridge void*)owned_buf, 0u, need_bytes};
  return true;
}

AfmMetalSpanV1 slice_arena(const AfmMetalSpanV1& arena, uint64_t rel_off, uint64_t bytes) {
  return AfmMetalSpanV1{arena.buffer, arena.offset + rel_off, bytes};
}

bool check_tpg(
    id<MTLComputePipelineState> pso,
    NSUInteger threads_per_tg,
    const std::string& kname) {
  const NSUInteger max_tpg = pso.maxTotalThreadsPerThreadgroup;
  if (threads_per_tg == 0u || threads_per_tg > max_tpg) {
    set_error("Requested threadsPerThreadgroup (" + std::to_string(threads_per_tg) +
              ") exceeds maxTotalThreadsPerThreadgroup (" + std::to_string(max_tpg) +
              ") for kernel " + kname);
    return false;
  }
  return true;
}

void reset_device_caches_locked() {
  g_library = nil;
  g_library_cache_key = nil;
  g_caps = AfmMetalDeviceCapsV1{};
  g_m4_caps_queried = false;
  for (size_t i = 0; i < kNumModDomains; ++i) {
    g_mod_sg[i] = ModularLibEntry{};
    g_mod_m4[i] = ModularLibEntry{};
  }
  g_cast_helper_lib = nil;
  g_cast_helper_key = nil;
  g_cast_helper_attempted = false;
  g_pipelines.clear();
}

id<MTLDevice> ensure_device_locked(void* device_obj) {
  id<MTLDevice> dev = (device_obj != nullptr)
      ? (__bridge id<MTLDevice>)device_obj
      : g_device;
  if (dev == nil) {
    dev = MTLCreateSystemDefaultDevice();
  }
  if (dev == nil) {
    NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
    if (devices != nil && devices.count > 0) {
      dev = devices[0];
    }
  }
  return dev;
}

std::string resolve_sibling_dir() {
  std::string sibling_dir;
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_init_v1), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    auto slash = p.find_last_of('/');
    if (slash != std::string::npos) sibling_dir = p.substr(0, slash);
  }
  return sibling_dir;
}

std::string resolve_kernels_dir() {
  const char* env_dir = std::getenv("AFM_METAL_KERNELS_DIR");
  if (env_dir != nullptr && env_dir[0] != '\0') {
    return std::string(env_dir);
  }
  const std::string sib = resolve_sibling_dir();
  return sib.empty() ? std::string() : (sib + "/kernels");
}

const char* modular_filename(ModDomain domain, bool is_m4) {
  switch (domain) {
    case ModDomain::Gemm:   return is_m4 ? "afm_gemm_m4.metal" : "afm_gemm_sg.metal";
    case ModDomain::Attn:   return is_m4 ? "afm_attn_m4.metal" : "afm_attn_sg.metal";
    case ModDomain::TriMul: return is_m4 ? "afm_trimul_m4.metal" : "afm_trimul_sg.metal";
  }
  return "";
}

bool try_load_library_from_paths_locked(
    id<MTLDevice> dev,
    const char* metallib_path,
    const char* metal_source_path) {
  NSError* err = nil;
  const std::string sibling_dir = resolve_sibling_dir();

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
        NSData* bytes = [NSData dataWithContentsOfURL:url];
        g_library = lib;
        g_library_cache_key = (bytes != nil)
            ? sha256_bytes_hex(bytes.bytes, static_cast<size_t>(bytes.length))
            : sha256_nsstring_hex(ns_path);
        g_shader_mode.store("metallib", std::memory_order_release);
        return true;
      }
      set_error_nserror("Failed to load metallib", err);
    }
  }

  // 2) Runtime source compilation (MSL 3.1 strict safe math) when .metallib is absent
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
      NSString* comp_err = nil;
      id<MTLLibrary> lib = afm_metal_compile_library_v1(
          dev, src, 3u, 1u, /*safe_math=*/true, nil, &comp_err);
      if (lib != nil) {
        g_library = lib;
        g_library_cache_key = sha256_nsstring_hex(src);
        g_shader_mode.store("source", std::memory_order_release);
        return true;
      }
      set_error_nsstring("Failed to compile Metal source", comp_err);
      return false;
    }
  }

  if (g_last_error.empty()) {
    set_error("Unable to locate ariax_formers.metallib or afm_metal_kernels.metal");
  }
  return false;
}

struct CoreSnapshot {
  id<MTLDevice> dev = nil;
  id<MTLLibrary> lib = nil;
  NSString* lib_key = nil;
};

struct LibHandle {
  id<MTLLibrary> lib = nil;
  NSString* cache_key = nil;
};

AfmMetalStatusV1 snapshot_core_for_encoder(
    id<MTLComputeCommandEncoder> enc,
    CoreSnapshot& snap_out) {
  {
    std::shared_lock<std::shared_mutex> slk(g_state_mutex);
    snap_out.dev = g_device;
    snap_out.lib = g_library;
    snap_out.lib_key = g_library_cache_key;
  }
  if (snap_out.dev == nil || snap_out.lib == nil) {
    set_error("Metal core is not initialized");
    return AFM_METAL_ERR_COMPILE;
  }
  id<MTLDevice> enc_dev = (enc != nil) ? enc.device : nil;
  if (enc_dev != nil && enc_dev != snap_out.dev) {
    set_error("Borrowed MTLComputeCommandEncoder device does not match initialized Metal core device");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  return AFM_METAL_OK;
}

std::string pipeline_map_key(id<MTLLibrary> lib, const std::string& name) {
  const uintptr_t ptr_val = reinterpret_cast<uintptr_t>((__bridge const void*)lib);
  return std::to_string(static_cast<unsigned long long>(ptr_val)) + ":" + name;
}

id<MTLComputePipelineState> get_pipeline_for_lib(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    NSString* cache_key,
    const std::string& name,
    bool quiet) {
  if (dev == nil || lib == nil) {
    if (!quiet) set_error("Metal library is not initialized for " + name);
    return nil;
  }
  const std::string map_key = pipeline_map_key(lib, name);
  {
    std::shared_lock<std::shared_mutex> slk(g_state_mutex);
    if (g_device == dev) {
      auto it = g_pipelines.find(map_key);
      if (it != g_pipelines.end()) return it->second;
    }
  }
  NSString* ns_name = [NSString stringWithUTF8String:name.c_str()];
  NSString* pso_err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lib, ns_name, (cache_key != nil) ? cache_key : @"", &pso_err);
  if (pso == nil) {
    if (!quiet) {
      set_error_nsstring(("Failed to build pipeline for " + name).c_str(), pso_err);
    }
    return nil;
  }
  {
    std::unique_lock<std::shared_mutex> ulk(g_state_mutex);
    if (g_device == dev) {
      auto [it, inserted] = g_pipelines.emplace(map_key, pso);
      return inserted ? pso : it->second;
    }
  }
  return pso;
}

id<MTLComputePipelineState> get_pipeline_from_snapshot(
    const CoreSnapshot& snap,
    const std::string& name) {
  return get_pipeline_for_lib(snap.dev, snap.lib, snap.lib_key, name, /*quiet=*/false);
}

bool device_supports_m4_matmul(id<MTLDevice> dev) {
  if (env_msl4_disabled()) return false;
  {
    std::shared_lock<std::shared_mutex> slk(g_state_mutex);
    if (g_device == dev && g_m4_caps_queried) {
      return g_caps.supports_mpp_matmul2d_bf16 != 0u ||
             g_caps.supports_mpp_matmul2d_f16 != 0u;
    }
  }
  AfmMetalDeviceCapsV1 caps{};
  caps.struct_size = sizeof(caps);
  if (afm_metal_query_device_caps_v1((__bridge void*)dev, &caps) != 0) {
    return false;
  }
  {
    std::unique_lock<std::shared_mutex> ulk(g_state_mutex);
    if (g_device == dev) {
      g_caps = caps;
      g_m4_caps_queried = true;
    }
  }
  return caps.supports_mpp_matmul2d_bf16 != 0u ||
         caps.supports_mpp_matmul2d_f16 != 0u;
}

LibHandle get_modular_library(id<MTLDevice> dev, ModDomain domain, bool is_m4) {
  if (is_m4 && !device_supports_m4_matmul(dev)) {
    return LibHandle{};
  }
  const std::string kdir = resolve_kernels_dir();
  if (kdir.empty()) {
    return LibHandle{};
  }
  const size_t idx = static_cast<size_t>(domain);
  {
    std::shared_lock<std::shared_mutex> slk(g_state_mutex);
    if (g_device == dev) {
      const ModularLibEntry& e = is_m4 ? g_mod_m4[idx] : g_mod_sg[idx];
      if (e.attempted && e.kernels_dir == kdir) {
        return LibHandle{e.lib, e.cache_key};
      }
    }
  }

  id<MTLLibrary> compiled_lib = nil;
  NSString* compiled_key = nil;
  @autoreleasepool {
    const std::string path = kdir + "/" + modular_filename(domain, is_m4);
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
      NSError* read_err = nil;
      NSString* src = [NSString stringWithContentsOfFile:ns_path
                                                encoding:NSUTF8StringEncoding
                                                   error:&read_err];
      if (src != nil && src.length > 0) {
        NSString* comp_err = nil;
        const bool safe_math = !is_m4 || (domain == ModDomain::Attn);
        compiled_lib = afm_metal_compile_library_v1(
            dev,
            src,
            is_m4 ? 4u : 3u,
            is_m4 ? 0u : 1u,
            safe_math,
            nil,
            &comp_err);
        if (compiled_lib != nil) {
          compiled_key = sha256_nsstring_hex(src);
        }
      }
    }
  }

  {
    std::unique_lock<std::shared_mutex> ulk(g_state_mutex);
    if (g_device == dev) {
      ModularLibEntry& e = is_m4 ? g_mod_m4[idx] : g_mod_sg[idx];
      e.lib = compiled_lib;
      e.cache_key = compiled_key;
      e.kernels_dir = kdir;
      e.attempted = true;
      return LibHandle{e.lib, e.cache_key};
    }
  }
  return LibHandle{compiled_lib, compiled_key};
}

LibHandle get_cast_helper_library(id<MTLDevice> dev) {
  {
    std::shared_lock<std::shared_mutex> slk(g_state_mutex);
    if (g_device == dev && g_cast_helper_attempted) {
      return LibHandle{g_cast_helper_lib, g_cast_helper_key};
    }
  }
  id<MTLLibrary> lib = nil;
  NSString* key = nil;
  @autoreleasepool {
    NSString* comp_err = nil;
    lib = afm_metal_compile_library_v1(
        dev, kAfmCastF32HelperSource, 3u, 1u, /*safe_math=*/true, nil, &comp_err);
    if (lib != nil) {
      key = sha256_nsstring_hex(kAfmCastF32HelperSource);
    }
  }
  {
    std::unique_lock<std::shared_mutex> ulk(g_state_mutex);
    if (g_device == dev) {
      g_cast_helper_lib = lib;
      g_cast_helper_key = key;
      g_cast_helper_attempted = true;
      return LibHandle{g_cast_helper_lib, g_cast_helper_key};
    }
  }
  return LibHandle{lib, key};
}

bool pick_modular_pipeline(
    id<MTLDevice> dev,
    ModDomain domain,
    uint32_t dtype,
    const char* base_name,
    bool allow_m4,
    bool quiet,
    id<MTLComputePipelineState> __strong& pso_out,
    std::string& kname_out) {
  pso_out = nil;
  kname_out.clear();
  const char* sfx = dtype_suffix(dtype);
  if (sfx == nullptr) return false;

  const bool try_m4 = allow_m4 &&
                      (dtype == AFM_METAL_DTYPE_BF16 || dtype == AFM_METAL_DTYPE_FP16) &&
                      !env_msl4_disabled();
  if (try_m4) {
    LibHandle m4 = get_modular_library(dev, domain, /*is_m4=*/true);
    if (m4.lib != nil) {
      const std::string kn = std::string(base_name) + "_m4_" + sfx;
      id<MTLComputePipelineState> pso = get_pipeline_for_lib(
          dev, m4.lib, m4.cache_key, kn, /*quiet=*/true);
      if (pso != nil) {
        pso_out = pso;
        kname_out = kn;
        return true;
      }
    }
  }

  LibHandle sg = get_modular_library(dev, domain, /*is_m4=*/false);
  if (sg.lib != nil) {
    const std::string kn = std::string(base_name) + "_sg_" + sfx;
    id<MTLComputePipelineState> pso = get_pipeline_for_lib(
        dev, sg.lib, sg.cache_key, kn, quiet);
    if (pso != nil) {
      pso_out = pso;
      kname_out = kn;
      return true;
    }
  } else if (!quiet) {
    set_error(std::string("Modular Metal library unavailable for ") + base_name);
  }
  return false;
}

id<MTLComputePipelineState> get_ln_2pass_pipeline(
    id<MTLDevice> dev,
    uint32_t dtype,
    bool quiet,
    std::string& kname_out) {
  const char* sfx = dtype_suffix(dtype);
  if (sfx == nullptr) return nil;
  LibHandle sg = get_modular_library(dev, ModDomain::Gemm, /*is_m4=*/false);
  if (sg.lib == nil) {
    if (!quiet) set_error("Portable GEMM library (afm_gemm_sg.metal) unavailable for afm_ln_2pass");
    return nil;
  }
  kname_out = std::string("afm_ln_2pass_") + sfx;
  return get_pipeline_for_lib(dev, sg.lib, sg.cache_key, kname_out, quiet);
}

id<MTLComputePipelineState> get_trimul_util_pipeline(
    id<MTLDevice> dev,
    uint32_t dtype,
    const char* base_name,
    bool quiet,
    std::string& kname_out) {
  const char* sfx = dtype_suffix(dtype);
  if (sfx == nullptr) return nil;
  LibHandle sg = get_modular_library(dev, ModDomain::TriMul, /*is_m4=*/false);
  if (sg.lib == nil) {
    if (!quiet) {
      set_error(std::string("Portable TriMul library (afm_trimul_sg.metal) unavailable for ") +
                base_name);
    }
    return nil;
  }
  kname_out = std::string(base_name) + "_" + sfx;
  return get_pipeline_for_lib(dev, sg.lib, sg.cache_key, kname_out, quiet);
}

bool pick_fused_swiglu_m4_pipeline(
    id<MTLDevice> dev,
    uint32_t dtype,
    uint32_t C,
    bool quiet,
    id<MTLComputePipelineState> __strong& pso_out,
    std::string& kname_out) {
  pso_out = nil;
  kname_out.clear();
  // Fused single-kernel SwiGLU is only beneficial for C <= 128; wider rows
  // route directly to 2-pass afm_swiglu_up_m4 -> afm_gemm_m4 without recompute.
  if (C > 128u ||
      (dtype != AFM_METAL_DTYPE_BF16 && dtype != AFM_METAL_DTYPE_FP16) ||
      env_msl4_disabled()) {
    return false;
  }
  const char* sfx = dtype_suffix(dtype);
  if (sfx == nullptr) return false;
  LibHandle m4 = get_modular_library(dev, ModDomain::Gemm, /*is_m4=*/true);
  if (m4.lib == nil) return false;
  // For 64 < C <= 128 prefer the 1x up-proj c128 kernel (no 2x up-proj recompute);
  // fall back to afm_pair_swiglu_fused_m4_* if c128 is absent.
  if (C > 64u) {
    const std::string kn_c128 = std::string("afm_pair_swiglu_fused_c128_m4_") + sfx;
    id<MTLComputePipelineState> pso_c128 =
        get_pipeline_for_lib(dev, m4.lib, m4.cache_key, kn_c128, /*quiet=*/true);
    if (pso_c128 != nil && check_tpg(pso_c128, 128u, kn_c128)) {
      pso_out = pso_c128;
      kname_out = kn_c128;
      return true;
    }
  }
  const std::string kn = std::string("afm_pair_swiglu_fused_m4_") + sfx;
  id<MTLComputePipelineState> pso =
      get_pipeline_for_lib(dev, m4.lib, m4.cache_key, kn, quiet);
  if (pso == nil || !check_tpg(pso, 128u, kn)) return false;
  pso_out = pso;
  kname_out = kn;
  return true;
}

bool checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) {
  uint64_t ab = 0u;
  return checked_mul_u64(a, b, ab) && checked_mul_u64(ab, c, out);
}

bool is_valid_pair_swiglu_desc(
    const AfmMetalPairSwigluDescV1* desc,
    bool& has_ln_out,
    bool& has_ln_beta_out,
    bool& has_bias_out,
    bool& has_res_out,
    bool& has_scratch_field_out,
    uint64_t& eb_out) {
  if (desc == nullptr) return false;
  const bool exact_new = (desc->struct_bytes == sizeof(AfmMetalPairSwigluDescV1));
  const bool exact_old = (desc->struct_bytes == offsetof(AfmMetalPairSwigluDescV1, scratch));
  if ((!exact_new && !exact_old) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PSWIGLU_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (dtype_suffix(desc->dtype) == nullptr || eb == 0u ||
      desc->M == 0u || desc->C == 0u || desc->H == 0u ||
      desc->C > AFM_METAL_PSWIGLU_MAX_C || desc->H > AFM_METAL_PSWIGLU_MAX_H) {
    return false;
  }
  const bool has_ln = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_LN) != 0u;
  const bool has_ln_bias_flag = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS) != 0u;
  if (has_ln_bias_flag && !has_ln) return false;
  has_ln_out = has_ln;
  has_ln_beta_out = has_ln && (has_ln_bias_flag || desc->ln_beta.buffer != nullptr);
  has_bias_out = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN) != 0u;
  has_res_out = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL) != 0u;
  has_scratch_field_out = exact_new;
  eb_out = eb;
  return true;
}

bool compute_pair_swiglu_sg_scratch(
    const AfmMetalPairSwigluDescV1* desc,
    bool has_ln,
    bool has_bias,
    uint64_t eb,
    uint64_t& mc_bytes_out,
    uint64_t& mh_bytes_out,
    uint64_t& c_bytes_out,
    uint64_t& mc_aln_out,
    uint64_t& mh_aln_out,
    uint64_t& total_out) {
  const bool need_bias_cast = has_bias && (desc->dtype != AFM_METAL_DTYPE_FP32);
  uint64_t c_aln = 0u;
  if (!checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->C), eb, mc_bytes_out) ||
      !checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->H), eb, mh_bytes_out) ||
      !checked_mul_u64(uint64_t(desc->C), eb, c_bytes_out) ||
      !checked_align_up_256(has_ln ? mc_bytes_out : 0u, mc_aln_out) ||
      !checked_align_up_256(mh_bytes_out, mh_aln_out) ||
      !checked_align_up_256(need_bias_cast ? c_bytes_out : 0u, c_aln) ||
      !checked_add_u64(mc_aln_out, mh_aln_out, total_out) ||
      !checked_add_u64(total_out, c_aln, total_out)) {
    return false;
  }
  return true;
}

bool compute_pair_relu_scratch_layout(
    const AfmMetalPairReluDescV1* desc,
    uint64_t eb,
    bool has_ln,
    uint64_t& mc_bytes_out,
    uint64_t& mh_bytes_out,
    uint64_t& mc_aln_out,
    uint64_t& total_out) {
  if (!checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->C), eb, mc_bytes_out) ||
      !checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->H), eb, mh_bytes_out) ||
      !checked_align_up_256(has_ln ? mc_bytes_out : 0u, mc_aln_out) ||
      !checked_add_u64(mc_aln_out, mh_bytes_out, total_out)) {
    return false;
  }
  return true;
}

struct TriMulFullLayout {
  uint32_t M = 0u;
  uint32_t eff_chunk = 0u;
  uint64_t mc_bytes = 0u;
  uint64_t mcm_bytes = 0u;
  uint64_t cmc_bytes = 0u;
  uint64_t cc_bytes = 0u;
  uint64_t m_f32 = 0u;
  uint64_t plane_bytes = 0u;
  uint64_t xnorm_aln = 0u;
  uint64_t plane_aln = 0u;
  uint64_t y_aln = 0u;
  uint64_t total_scratch = 0u;
};

bool compute_trimul_full_layout(
    const AfmMetalTriMulFullDescV1* desc,
    uint64_t eb,
    bool need_xnorm,
    TriMulFullLayout& out,
    const char** err_out) {
  out = TriMulFullLayout{};
  uint64_t ll = 0u, m_u64 = 0u;
  if (!checked_mul_u64(uint64_t(desc->L), uint64_t(desc->L), ll) ||
      !checked_mul_u64(uint64_t(desc->B), ll, m_u64) ||
      m_u64 > std::numeric_limits<int32_t>::max() ||
      desc->C > std::numeric_limits<int32_t>::max() ||
      desc->Cm > std::numeric_limits<int32_t>::max()) {
    if (err_out != nullptr) *err_out = "TriMul B * L * L, C and Cm must fit signed 32-bit shader extents";
    return false;
  }
  uint32_t eff_chunk = desc->Cm;
  if (desc->c_chunk > 0u) {
    eff_chunk = (desc->c_chunk < desc->Cm) ? desc->c_chunk : desc->Cm;
  } else if (desc->L >= 256u && desc->Cm >= 64u) {
    uint32_t q = (desc->Cm + 3u) / 4u;
    q = ((q + 31u) / 32u) * 32u;
    if (q < 32u) q = 32u;
    eff_chunk = (q < desc->Cm) ? q : desc->Cm;
  }
  uint64_t b_chunk = 0u;
  if (!checked_mul_u64(uint64_t(desc->B), uint64_t(eff_chunk), b_chunk) ||
      b_chunk > std::numeric_limits<uint32_t>::max()) {
    if (err_out != nullptr) *err_out = "TriMul B * c_chunk exceeds the shader grid depth";
    return false;
  }
  if (!checked_mul3_u64(m_u64, uint64_t(desc->C), eb, out.mc_bytes) ||
      !checked_mul3_u64(m_u64, uint64_t(desc->Cm), eb, out.mcm_bytes) ||
      !checked_mul3_u64(uint64_t(desc->Cm), uint64_t(desc->C), eb, out.cmc_bytes) ||
      !checked_mul3_u64(uint64_t(desc->C), uint64_t(desc->C), eb, out.cc_bytes) ||
      !checked_mul_u64(m_u64, 4u, out.m_f32) ||
      !checked_mul3_u64(m_u64, uint64_t(eff_chunk), eb, out.plane_bytes) ||
      !checked_align_up_256(need_xnorm ? out.mc_bytes : 0u, out.xnorm_aln) ||
      !checked_align_up_256(out.plane_bytes, out.plane_aln) ||
      !checked_align_up_256(out.mcm_bytes, out.y_aln) ||
      !checked_add_u64(out.xnorm_aln, out.plane_aln, out.total_scratch) ||
      !checked_add_u64(out.total_scratch, out.plane_aln, out.total_scratch) ||
      !checked_add_u64(out.total_scratch, out.y_aln, out.total_scratch) ||
      !checked_add_u64(out.total_scratch, out.y_aln, out.total_scratch)) {
    if (err_out != nullptr) *err_out = "Overflow computing buffer or scratch sizes in afm_metal_trimul_full_v1";
    return false;
  }
  out.M = static_cast<uint32_t>(m_u64);
  out.eff_chunk = eff_chunk;
  return true;
}

// ---------------------------------------------------------------------------
// Shared GPU parameter structs (byte-exact with MSL shaders)
// ---------------------------------------------------------------------------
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
static_assert(sizeof(TriAttnParamsGpu) == 32u, "TriAttnParamsGpu must be 32 bytes");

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
  uint32_t extra_flags; // bit 0: has_q_beta, bit 1: has_k_beta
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

struct alignas(16) AfmGemmParamsGpu {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t flags;
  float eps;
  float alpha;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(AfmGemmParamsGpu) == 32u, "AfmGemmParamsGpu must be 32 bytes");

struct alignas(4) AfmSingleApbParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t flags;
  float scale;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(AfmSingleApbParamsGpu) == 32u, "AfmSingleApbParamsGpu must be 32 bytes");

struct alignas(4) AfmTriMulFullParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t C;
  uint32_t Cm;
  uint32_t c_start;
  uint32_t c_chunk;
  uint32_t flags;
  float eps_in;
  float eps_out;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AfmTriMulFullParamsGpu) == 48u, "AfmTriMulFullParamsGpu must be 48 bytes");

void encode_ln_2pass(
    id<MTLComputeCommandEncoder> enc,
    id<MTLDevice> dev,
    id<MTLComputePipelineState> pso,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& gamma,
    const AfmMetalSpanV1& beta,
    const AfmMetalSpanV1& x_out,
    uint32_t M,
    uint32_t C,
    bool has_ln_bias,
    float eps) {
  AfmGemmParamsGpu p{};
  p.M = M;
  p.N = C;
  p.K = C;
  p.flags = AFM_METAL_GEMM_FLAG_HAS_LN | (has_ln_bias ? AFM_METAL_GEMM_FLAG_HAS_LN_BIAS : 0u);
  p.eps = (eps > 0.0f) ? eps : 1e-5f;
  p.alpha = 1.0f;
  [enc setComputePipelineState:pso];
  bind_span(enc, x, 0);
  bind_span(enc, gamma, 1);
  bind_span_or_dummy(enc, beta, 2, dev);
  bind_span(enc, x_out, 3);
  [enc setBytes:&p length:sizeof(p) atIndex:4];
  // Contract 1A-2: 4 rows per TG, 1 simdgroup per row.
  const NSUInteger rows_tg = (NSUInteger(M) + 3u) / 4u;
  [enc dispatchThreadgroups:MTLSizeMake(rows_tg, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
}

void encode_gemm(
    id<MTLComputeCommandEncoder> enc,
    id<MTLDevice> dev,
    id<MTLComputePipelineState> pso,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& w,
    const AfmMetalSpanV1& bias,
    const AfmMetalSpanV1& residual,
    const AfmMetalSpanV1& gate,
    const AfmMetalSpanV1& out,
    const AfmGemmParamsGpu& p,
    bool wide_n = false) {
  [enc setComputePipelineState:pso];
  bind_span(enc, x, 0);
  bind_span(enc, w, 1);
  bind_span_or_dummy(enc, bias, 2, dev);
  bind_span_or_dummy(enc, residual, 3, dev);
  bind_span_or_dummy(enc, gate, 4, dev);
  bind_span(enc, out, 5);
  [enc setBytes:&p length:sizeof(p) atIndex:6];
  const NSUInteger gx = (NSUInteger(p.N) + 63u) / 64u;
  const NSUInteger gy = wide_n
      ? ((NSUInteger(p.M) + 31u) / 32u)
      : ((NSUInteger(p.M) + 63u) / 64u);
  [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
}

bool try_encode_pair_swiglu_fused_m4(
    id<MTLComputeCommandEncoder> enc,
    const CoreSnapshot& snap,
    const AfmMetalPairSwigluDescV1* desc,
    const AfmMetalSpanV1& caller_scratch,
    bool has_ln,
    bool has_ln_beta,
    bool has_bias,
    bool has_res,
    uint64_t eb,
    AfmMetalStatusV1& status_out) {
  status_out = AFM_METAL_OK;
  id<MTLComputePipelineState> fused_pso = nil;
  std::string fused_kname;
  if (!pick_fused_swiglu_m4_pipeline(snap.dev, desc->dtype, desc->C, /*quiet=*/true, fused_pso, fused_kname)) {
    return false;
  }

  id<MTLComputePipelineState> ln_pso = nil;
  std::string ln_kname;
  if (has_ln) {
    ln_pso = get_ln_2pass_pipeline(snap.dev, desc->dtype, /*quiet=*/true, ln_kname);
    if (ln_pso == nil || !check_tpg(ln_pso, 128u, ln_kname)) {
      return false;
    }
  }

  uint64_t mc_bytes = 0u;
  if (has_ln && !checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->C), eb, mc_bytes)) {
    set_error("Overflow computing pair_swiglu x_norm scratch size");
    status_out = AFM_METAL_ERR_OOM_PREFLIGHT;
    return true;
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  AfmMetalSpanV1 x_in = desc->x;
  id<MTLBuffer> owned_scratch = nil;
  if (has_ln) {
    if (!acquire_scratch_arena(snap.dev, caller_scratch, mc_bytes, "pair_swiglu_ln", owned_scratch, x_in)) {
      status_out = (caller_scratch.buffer != nullptr) ? AFM_METAL_ERR_ALIGNMENT : AFM_METAL_ERR_OOM_PREFLIGHT;
      return true;
    }
    encode_ln_2pass(enc, snap.dev, ln_pso, desc->x, desc->ln_gamma,
                    has_ln_beta ? desc->ln_beta : AfmMetalSpanV1{},
                    x_in, desc->M, desc->C, has_ln_beta, eff_eps);
  }

  // Single-kernel fused zero-DRAM SwiGLU with native FP32 b_down addition in registers.
  AfmGemmParamsGpu p{};
  p.M = desc->M;
  p.N = desc->H;
  p.K = desc->C;
  p.flags = (has_bias ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u) |
            (has_res ? AFM_METAL_GEMM_FLAG_HAS_RESIDUAL : 0u);
  p.eps = eff_eps;
  p.alpha = 1.0f;

  [enc setComputePipelineState:fused_pso];
  bind_span(enc, x_in, 0);
  bind_span(enc, desc->w_gate, 1);
  bind_span(enc, desc->w_value, 2);
  bind_span(enc, desc->w_down, 3);
  bind_span_or_dummy(enc, has_bias ? desc->b_down : AfmMetalSpanV1{}, 4, snap.dev);
  bind_span_or_dummy(enc, has_res ? desc->residual : AfmMetalSpanV1{}, 5, snap.dev);
  bind_span(enc, desc->out, 6);
  [enc setBytes:&p length:sizeof(p) atIndex:7];
  const NSUInteger gx = (fused_kname.find("_c128_") != std::string::npos)
      ? NSUInteger(1u)
      : ((NSUInteger(desc->C) + 63u) / 64u);
  [enc dispatchThreadgroups:MTLSizeMake(gx,
                                        (NSUInteger(desc->M) + 63u) / 64u, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
  status_out = AFM_METAL_OK;
  return true;
}

bool try_encode_pair_swiglu_modular(
    id<MTLComputeCommandEncoder> enc,
    const CoreSnapshot& snap,
    const AfmMetalPairSwigluDescV1* desc,
    const AfmMetalSpanV1& caller_scratch,
    bool has_ln,
    bool has_ln_beta,
    bool has_bias,
    bool has_res,
    uint64_t eb,
    AfmMetalStatusV1& status_out) {
  status_out = AFM_METAL_OK;
  const bool need_bias_cast = has_bias && (desc->dtype != AFM_METAL_DTYPE_FP32);
  // Preserve exact FP32 b_down rounding for C <= 1024 on SG fallback by routing
  // to the legacy FP32-bias kernel.
  if (desc->C <= 128u || (need_bias_cast && desc->C <= 1024u)) {
    return false;
  }

  id<MTLComputePipelineState> ln_pso = nil;
  std::string ln_kname;
  if (has_ln) {
    ln_pso = get_ln_2pass_pipeline(snap.dev, desc->dtype, /*quiet=*/true, ln_kname);
    if (ln_pso == nil || !check_tpg(ln_pso, 128u, ln_kname)) {
      return false;
    }
  }

  id<MTLComputePipelineState> up_pso = nil;
  id<MTLComputePipelineState> gemm_pso = nil;
  std::string up_kname;
  std::string gemm_kname;
  if (!pick_modular_pipeline(snap.dev, ModDomain::Gemm, desc->dtype, "afm_swiglu_up",
                             /*allow_m4=*/true, /*quiet=*/true, up_pso, up_kname) ||
      !pick_modular_pipeline(snap.dev, ModDomain::Gemm, desc->dtype, "afm_gemm",
                             /*allow_m4=*/true, /*quiet=*/true, gemm_pso, gemm_kname)) {
    return false;
  }
  if (!check_tpg(up_pso, 128u, up_kname) || !check_tpg(gemm_pso, 128u, gemm_kname)) {
    return false;
  }

  // PairSwiglu ABI stores b_down as FP32 while afm_gemm expects bias matching dtype T.
  // Cast [C] FP32 -> T in a single tiny threadgroup dispatch when C > 1024 and dtype != FP32.
  id<MTLComputePipelineState> cast_pso = nil;
  std::string cast_kname;
  if (need_bias_cast) {
    LibHandle cast_lib = get_cast_helper_library(snap.dev);
    if (cast_lib.lib == nil) return false;
    cast_kname = (desc->dtype == AFM_METAL_DTYPE_FP16)
        ? "afm_cast_f32_to_f16"
        : "afm_cast_f32_to_bf16";
    cast_pso = get_pipeline_for_lib(
        snap.dev, cast_lib.lib, cast_lib.cache_key, cast_kname, /*quiet=*/true);
    if (cast_pso == nil || !check_tpg(cast_pso, 64u, cast_kname)) {
      return false;
    }
  }

  uint64_t mc_bytes = 0u, mh_bytes = 0u, c_bytes = 0u;
  uint64_t mc_aln = 0u, mh_aln = 0u, total_scratch = 0u;
  if (!compute_pair_swiglu_sg_scratch(
          desc, has_ln, has_bias, eb,
          mc_bytes, mh_bytes, c_bytes, mc_aln, mh_aln, total_scratch)) {
    set_error("Overflow computing pair_swiglu scratch size");
    status_out = AFM_METAL_ERR_OOM_PREFLIGHT;
    return true;
  }

  id<MTLBuffer> scratch_buf = nil;
  AfmMetalSpanV1 arena{};
  if (!acquire_scratch_arena(snap.dev, caller_scratch, total_scratch, "pair_swiglu", scratch_buf, arena)) {
    if (caller_scratch.buffer == nullptr && desc->C <= 1024u) {
      return false;
    }
    status_out = (caller_scratch.buffer != nullptr) ? AFM_METAL_ERR_ALIGNMENT : AFM_METAL_ERR_OOM_PREFLIGHT;
    return true;
  }
  uint64_t off = 0u;
  AfmMetalSpanV1 x_in = desc->x;
  if (has_ln) {
    x_in = slice_arena(arena, off, mc_bytes);
    off += mc_aln;
  }
  const AfmMetalSpanV1 hidden_span = slice_arena(arena, off, mh_bytes);
  off += mh_aln;
  AfmMetalSpanV1 b_down_span = has_bias ? desc->b_down : AfmMetalSpanV1{};
  if (need_bias_cast) {
    b_down_span = slice_arena(arena, off, c_bytes);
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  if (has_ln) {
    encode_ln_2pass(enc, snap.dev, ln_pso, desc->x, desc->ln_gamma,
                    has_ln_beta ? desc->ln_beta : AfmMetalSpanV1{},
                    x_in, desc->M, desc->C, has_ln_beta, eff_eps);
  }
  if (need_bias_cast) {
    const uint32_t n_c = desc->C;
    [enc setComputePipelineState:cast_pso];
    bind_span(enc, desc->b_down, 0);
    bind_span(enc, b_down_span, 1);
    [enc setBytes:&n_c length:sizeof(n_c) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(n_c) + 63u) / 64u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // Stage 1: fused SwiGLU up-projection (`SiLU(x @ W_g^T) * (x @ W_v^T)`).
  AfmGemmParamsGpu up_params{};
  up_params.M = desc->M;
  up_params.N = desc->H;
  up_params.K = desc->C;
  up_params.flags = 0u;
  up_params.eps = eff_eps;
  up_params.alpha = 1.0f;
  [enc setComputePipelineState:up_pso];
  bind_span(enc, x_in, 0);
  bind_span(enc, desc->w_gate, 1);
  bind_span(enc, desc->w_value, 2);
  bind_span(enc, hidden_span, 3);
  [enc setBytes:&up_params length:sizeof(up_params) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(desc->H) + 63u) / 64u,
                                        (NSUInteger(desc->M) + 63u) / 64u, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);

  // Stage 2: down-projection GEMM with optional bias and residual add.
  AfmGemmParamsGpu dn_params{};
  dn_params.M = desc->M;
  dn_params.N = desc->C;
  dn_params.K = desc->H;
  dn_params.flags = (has_bias ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u) |
                    (has_res ? AFM_METAL_GEMM_FLAG_HAS_RESIDUAL : 0u);
  dn_params.eps = eff_eps;
  dn_params.alpha = 1.0f;
  encode_gemm(enc, snap.dev, gemm_pso, hidden_span, desc->w_down,
              b_down_span, has_res ? desc->residual : AfmMetalSpanV1{},
              AfmMetalSpanV1{}, desc->out, dn_params);

  status_out = AFM_METAL_OK;
  return true;
}

} // namespace

extern "C" {

uint32_t afm_metal_api_version(void) {
  return AFM_METAL_VERSION;
}

const char* afm_metal_last_error_v1(void) {
  return g_last_error.c_str();
}

const char* afm_metal_shader_mode_v1(void) {
  return g_shader_mode.load(std::memory_order_acquire);
}

uint32_t afm_metal_query_modular_status_v1(void) {
  id<MTLDevice> dev = nil;
  {
    std::shared_lock<std::shared_mutex> slk(g_state_mutex);
    dev = g_device;
  }
  if (dev == nil) {
    return 0u;
  }
  uint32_t mask = 0u;
  const ModDomain domains[kNumModDomains] = {
      ModDomain::Gemm, ModDomain::Attn, ModDomain::TriMul};
  for (size_t i = 0; i < kNumModDomains; ++i) {
    if (get_modular_library(dev, domains[i], /*is_m4=*/false).lib != nil) {
      mask |= (1u << i);
    }
    if (get_modular_library(dev, domains[i], /*is_m4=*/true).lib != nil) {
      mask |= (1u << (i + 3u));
    }
  }
  return mask;
}

uint64_t afm_metal_pair_swiglu_scratch_bytes_v1(
    const AfmMetalPairSwigluDescV1* desc) {
  bool has_ln = false, has_ln_beta = false, has_bias = false, has_res = false;
  bool has_scratch_field = false;
  uint64_t eb = 0u;
  if (!is_valid_pair_swiglu_desc(
          desc, has_ln, has_ln_beta, has_bias, has_res, has_scratch_field, eb)) {
    return 0u;
  }
  id<MTLDevice> dev = nil;
  {
    std::shared_lock<std::shared_mutex> slk(g_state_mutex);
    dev = g_device;
  }
  if (dev != nil) {
    id<MTLComputePipelineState> fused_pso = nil;
    std::string fused_kname;
    if (pick_fused_swiglu_m4_pipeline(dev, desc->dtype, desc->C, /*quiet=*/true, fused_pso, fused_kname)) {
      if (!has_ln) return 0u;
      std::string ln_kname;
      id<MTLComputePipelineState> ln_pso =
          get_ln_2pass_pipeline(dev, desc->dtype, /*quiet=*/true, ln_kname);
      if (ln_pso != nil && check_tpg(ln_pso, 128u, ln_kname)) {
        uint64_t mc_bytes = 0u, mc_aln = 0u;
        if (!checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->C), eb, mc_bytes) ||
            !checked_align_up_256(mc_bytes, mc_aln)) {
          return 0u;
        }
        return mc_aln;
      }
    }
  }
  const bool need_bias_cast = has_bias && (desc->dtype != AFM_METAL_DTYPE_FP32);
  if (desc->C <= 128u || (need_bias_cast && desc->C <= 1024u)) {
    return 0u;
  }
  uint64_t mc_bytes = 0u, mh_bytes = 0u, c_bytes = 0u;
  uint64_t mc_aln = 0u, mh_aln = 0u, total_scratch = 0u;
  if (!compute_pair_swiglu_sg_scratch(
          desc, has_ln, has_bias, eb,
          mc_bytes, mh_bytes, c_bytes, mc_aln, mh_aln, total_scratch)) {
    return 0u;
  }
  return total_scratch;
}

uint64_t afm_metal_pair_relu_scratch_bytes_v1(
    const AfmMetalPairReluDescV1* desc) {
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalPairReluDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PRELU_FLAG_VALID_MASK) != 0u) {
    return 0u;
  }
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (dtype_suffix(desc->dtype) == nullptr || eb == 0u ||
      desc->M == 0u || desc->C == 0u || desc->H == 0u ||
      desc->C > std::numeric_limits<int32_t>::max() ||
      desc->H > std::numeric_limits<int32_t>::max()) {
    return 0u;
  }
  const bool has_ln = (desc->flags & AFM_METAL_PRELU_FLAG_HAS_LN) != 0u;
  const bool has_ln_bias = (desc->flags & AFM_METAL_PRELU_FLAG_HAS_LN_BIAS) != 0u;
  if (has_ln_bias && !has_ln) return 0u;
  uint64_t mc_bytes = 0u, mh_bytes = 0u, mc_aln = 0u, total_scratch = 0u;
  if (!compute_pair_relu_scratch_layout(
          desc, eb, has_ln, mc_bytes, mh_bytes, mc_aln, total_scratch)) {
    return 0u;
  }
  return total_scratch;
}

uint64_t afm_metal_trimul_full_scratch_bytes_v1(
    const AfmMetalTriMulFullDescV1* desc) {
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalTriMulFullDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_TRIMUL_FULL_FLAG_VALID_MASK) != 0u) {
    return 0u;
  }
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (dtype_suffix(desc->dtype) == nullptr || eb == 0u ||
      desc->B == 0u || desc->L == 0u || desc->C == 0u || desc->Cm == 0u) {
    return 0u;
  }
  const bool has_mask = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK) != 0u;
  const bool has_in_ln = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN) != 0u;
  const bool has_in_ln_bias = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS) != 0u;
  const bool has_out_ln = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN) != 0u;
  const bool has_out_ln_bias = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS) != 0u;
  if ((has_in_ln_bias && !has_in_ln) || (has_out_ln_bias && !has_out_ln)) {
    return 0u;
  }
  TriMulFullLayout layout{};
  if (!compute_trimul_full_layout(desc, eb, has_in_ln || has_mask, layout, nullptr)) {
    return 0u;
  }
  return layout.total_scratch;
}

AfmMetalStatusV1 afm_metal_init_v1(
    void* device_obj,
    const char* metallib_path,
    const char* metal_source_path) {
  // Lock-free hot path when already initialized for the same device.
  if (g_initialized.load(std::memory_order_acquire) &&
      (device_obj == nullptr ||
       g_device_ptr.load(std::memory_order_relaxed) == device_obj)) {
    return AFM_METAL_OK;
  }
  @autoreleasepool {
    std::unique_lock<std::shared_mutex> ulk(g_state_mutex);
    clear_error();
    id<MTLDevice> dev = ensure_device_locked(device_obj);
    if (dev == nil) {
      set_error("No Metal device available");
      return AFM_METAL_ERR_NO_DEVICE;
    }
    if (g_device == dev && g_library != nil) {
      g_device_ptr.store((__bridge void*)dev, std::memory_order_relaxed);
      g_initialized.store(true, std::memory_order_release);
      return AFM_METAL_OK;
    }
    if (g_device != dev) {
      g_initialized.store(false, std::memory_order_release);
      g_device = dev;
      g_device_ptr.store((__bridge void*)dev, std::memory_order_relaxed);
      reset_device_caches_locked();
      g_shader_mode.store("uninitialized", std::memory_order_release);
    }
    if (!try_load_library_from_paths_locked(dev, metallib_path, metal_source_path)) {
      return AFM_METAL_ERR_COMPILE;
    }
    g_device_ptr.store((__bridge void*)dev, std::memory_order_relaxed);
    g_initialized.store(true, std::memory_order_release);
    return AFM_METAL_OK;
  }
}

AfmMetalStatusV1 afm_metal_init_source_v1(
    void* device_obj,
    const char* msl_source,
    size_t msl_source_len) {
  if (msl_source == nullptr || msl_source_len == 0u) {
    set_error("Empty MSL source");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  @autoreleasepool {
    clear_error();
    id<MTLDevice> dev = nil;
    {
      std::shared_lock<std::shared_mutex> slk(g_state_mutex);
      dev = ensure_device_locked(device_obj);
    }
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
    NSString* comp_err = nil;
    id<MTLLibrary> lib = afm_metal_compile_library_v1(
        dev, src, 3u, 1u, /*safe_math=*/true, nil, &comp_err);
    if (lib == nil) {
      set_error_nsstring("Failed to compile inline MSL source", comp_err);
      return AFM_METAL_ERR_COMPILE;
    }
    NSString* key = sha256_bytes_hex(msl_source, msl_source_len);
    std::unique_lock<std::shared_mutex> ulk(g_state_mutex);
    g_device = dev;
    g_device_ptr.store((__bridge void*)dev, std::memory_order_relaxed);
    reset_device_caches_locked();
    g_library = lib;
    g_library_cache_key = key;
    g_shader_mode.store("source", std::memory_order_release);
    g_initialized.store(true, std::memory_order_release);
    return AFM_METAL_OK;
  }
}

AfmMetalStatusV1 afm_metal_query_memory_v1(AfmMetalMemoryInfoV1* out) {
  if (out == nullptr || out->struct_bytes < sizeof(AfmMetalMemoryInfoV1)) {
    set_error("Invalid AfmMetalMemoryInfoV1 output pointer");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  @autoreleasepool {
    id<MTLDevice> dev = nil;
    {
      std::shared_lock<std::shared_mutex> slk(g_state_mutex);
      dev = ensure_device_locked(nullptr);
    }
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
  if (encoder_obj == nullptr || desc == nullptr) {
    set_error("Invalid descriptor for afm_metal_pair_swiglu_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool exact_new = (desc->struct_bytes == sizeof(AfmMetalPairSwigluDescV1));
  const bool exact_old = (desc->struct_bytes == offsetof(AfmMetalPairSwigluDescV1, scratch));
  if ((!exact_new && !exact_old) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PSWIGLU_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_pair_swiglu_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->M == 0u || desc->C == 0u || desc->H == 0u) {
    set_error("Unsupported dtype or zero shape in afm_metal_pair_swiglu_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  if (desc->C > AFM_METAL_PSWIGLU_MAX_C || desc->H > AFM_METAL_PSWIGLU_MAX_H) {
    set_error("afm_metal_pair_swiglu_v1 supports C <= 4096 and H <= 16384");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_ln = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_LN) != 0u;
  const bool has_ln_bias_flag = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS) != 0u;
  const bool has_bias = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN) != 0u;
  const bool has_res = (desc->flags & AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL) != 0u;
  if (has_ln_bias_flag && !has_ln) {
    set_error("AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS requires AFM_METAL_PSWIGLU_FLAG_HAS_LN");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  // Preserve ABI compatibility: existing callers setting HAS_LN with non-NULL ln_beta
  // still apply ln_beta even if HAS_LN_BIAS was not explicitly set.
  const bool has_ln_beta = has_ln && (has_ln_bias_flag || desc->ln_beta.buffer != nullptr);
  const AfmMetalSpanV1 caller_scratch =
      exact_new ? desc->scratch : AfmMetalSpanV1{nullptr, 0u, 0u};
  uint64_t mc_bytes = 0u, hc_bytes = 0u, c_f32_bytes = 0u;
  if (!checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->C), eb, mc_bytes) ||
      !checked_mul3_u64(uint64_t(desc->H), uint64_t(desc->C), eb, hc_bytes) ||
      !checked_mul_u64(uint64_t(desc->C), 4u, c_f32_bytes)) {
    set_error("Overflow computing buffer size in afm_metal_pair_swiglu_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!valid_span(desc->x, mc_bytes, eb, "x") ||
      !valid_opt_span(desc->ln_gamma, has_ln, c_f32_bytes, 4u, "ln_gamma") ||
      !valid_opt_span(desc->ln_beta, has_ln_beta, c_f32_bytes, 4u, "ln_beta") ||
      !valid_span(desc->w_gate, hc_bytes, eb, "w_gate") ||
      !valid_span(desc->w_value, hc_bytes, eb, "w_value") ||
      !valid_span(desc->w_down, hc_bytes, eb, "w_down") ||
      !valid_opt_span(desc->b_down, has_bias, c_f32_bytes, 4u, "b_down") ||
      !valid_opt_span(desc->residual, has_res, mc_bytes, eb, "residual") ||
      !valid_span(desc->out, mc_bytes, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  // Prefer single-kernel fused zero-DRAM Metal 4 SwiGLU on Apple10 for C <= 128
  // (c128 1x up-proj for 64 < C <= 128; base fused kernel for C <= 64).
  AfmMetalStatusV1 mod_st = AFM_METAL_OK;
  if (try_encode_pair_swiglu_fused_m4(enc, snap, desc, caller_scratch, has_ln, has_ln_beta,
                                      has_bias, has_res, eb, mod_st)) {
    return mod_st;
  }

  // 2-pass M4 (Apple10 bf16/f16) or SG fallback for C > 128 (legacy FP32-bias kernel handles C <= 1024 + bias).
  if (try_encode_pair_swiglu_modular(enc, snap, desc, caller_scratch, has_ln, has_ln_beta,
                                     has_bias, has_res, eb, mod_st)) {
    return mod_st;
  }

  if (desc->C > 1024u) {
    set_error("afm_metal_pair_swiglu_v1 requires modular GEMM kernels for C > 1024");
    return AFM_METAL_ERR_COMPILE;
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
  id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  const uint32_t bm = (desc->dtype == AFM_METAL_DTYPE_FP32) ? 32u : 64u;
  const NSUInteger n_threads = aligned_fast ? NSUInteger((bm / 8u) * 32u) : NSUInteger(128u);
  if (!check_tpg(pso, n_threads, kname)) return AFM_METAL_ERR_RUNTIME;

  PairSwigluParamsGpu params{};
  params.M = desc->M;
  params.C = desc->C;
  params.H = desc->H;
  params.flags = has_ln_beta ? (desc->flags | AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS) : desc->flags;
  params.eps = desc->eps > 0.0f ? desc->eps : 1e-5f;
  params.inv_C = 1.0f / static_cast<float>(desc->C);

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->x, 0);
  bind_span_or_dummy(enc, desc->ln_gamma, 1, snap.dev);
  bind_span_or_dummy(enc, desc->ln_beta, 2, snap.dev);
  bind_span(enc, desc->w_gate, 3);
  bind_span(enc, desc->w_value, 4);
  bind_span(enc, desc->w_down, 5);
  bind_span_or_dummy(enc, desc->b_down, 6, snap.dev);
  bind_span_or_dummy(enc, desc->residual, 7, snap.dev);
  bind_span(enc, desc->out, 8);
  [enc setBytes:&params length:sizeof(params) atIndex:9];

  if (aligned_fast) {
    const NSUInteger n_groups = (desc->M + bm - 1u) / bm;
    [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(n_threads, 1, 1)];
    maybe_concurrent_barrier(enc);
  } else {
    const NSUInteger n_groups = use_sg ? ((desc->M + 31u) / 32u) : desc->M;
    [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(n_threads, 1, 1)];
    maybe_concurrent_barrier(enc);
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
    set_error("Invalid descriptor for afm_metal_triattn_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->B == 0u || desc->L == 0u || desc->H == 0u ||
      desc->D == 0u || desc->H > 32u || desc->D > 64u) {
    set_error("Unsupported dtype or shape in afm_metal_triattn_fwd_v1 (require H<=32, D<=64)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  if (uint64_t(desc->B) * desc->H > std::numeric_limits<uint32_t>::max()) {
    set_error("TriAttn B * H exceeds the shader grid depth");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_bias = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_BIAS) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_MASK) != 0u;
  const bool has_gate = (desc->flags & AFM_METAL_TRIATTN_FLAG_HAS_GATE) != 0u;
  const bool write_lse = (desc->flags & AFM_METAL_TRIATTN_FLAG_WRITE_LSE) != 0u;
  uint64_t ll = 0u, bll = 0u, bllh = 0u, bllhd = 0u;
  uint64_t qkv_bytes = 0u, bias_bytes = 0u, mask_bytes = 0u, lse_bytes = 0u;
  if (!checked_mul_u64(uint64_t(desc->L), uint64_t(desc->L), ll) ||
      !checked_mul_u64(uint64_t(desc->B), ll, bll) ||
      !checked_mul_u64(bll, uint64_t(desc->H), bllh) ||
      !checked_mul_u64(bllh, uint64_t(desc->D), bllhd) ||
      !checked_mul_u64(bllhd, eb, qkv_bytes) ||
      !checked_mul_u64(bllh, eb, bias_bytes) ||
      !checked_mul_u64(bll, 4u, mask_bytes) ||
      !checked_mul_u64(bllh, 4u, lse_bytes)) {
    set_error("Overflow computing buffer sizes in afm_metal_triattn_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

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

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  TriAttnParamsGpu params{};
  params.B = desc->B;
  params.L = desc->L;
  params.H = desc->H;
  params.D = desc->D;
  params.flags = desc->flags; // Bits 0..6 exact drop-in match including BIAS_TRANSPOSE.
  params.scale = (desc->scale != 0.0f) ? desc->scale : (1.0f / std::sqrt(static_cast<float>(desc->D)));

  id<MTLComputePipelineState> mod_pso = nil;
  std::string mod_kname;
  const bool use_modular = pick_modular_pipeline(
      snap.dev, ModDomain::Attn, desc->dtype, "afm_triattn_fwd",
      /*allow_m4=*/true, /*quiet=*/true, mod_pso, mod_kname);

  if (use_modular && check_tpg(mod_pso, 128u, mod_kname)) {
    [enc setComputePipelineState:mod_pso];
    bind_span(enc, desc->q, 0);
    bind_span(enc, desc->k, 1);
    bind_span(enc, desc->v, 2);
    bind_span_or_dummy(enc, desc->pair_bias, 3, snap.dev);
    bind_span_or_dummy(enc, desc->mask, 4, snap.dev);
    bind_span_or_dummy(enc, desc->gate, 5, snap.dev);
    bind_span(enc, desc->out, 6);
    bind_span_or_dummy(enc, desc->lse, 7, snap.dev);
    [enc setBytes:&params length:sizeof(params) atIndex:8];
    const NSUInteger q_tiles = (NSUInteger(desc->L) + 31u) / 32u;
    const NSUInteger bh = NSUInteger(desc->B) * NSUInteger(desc->H);
    [enc dispatchThreadgroups:MTLSizeMake(q_tiles, NSUInteger(desc->L), bh)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
    return AFM_METAL_OK;
  }

  const std::string kname = std::string("afm_triattn_fwd_") + sfx;
  id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;
  if (!check_tpg(pso, 256u, kname)) return AFM_METAL_ERR_RUNTIME;

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q, 0);
  bind_span(enc, desc->k, 1);
  bind_span(enc, desc->v, 2);
  bind_span_or_dummy(enc, desc->pair_bias, 3, snap.dev);
  bind_span_or_dummy(enc, desc->mask, 4, snap.dev);
  bind_span_or_dummy(enc, desc->gate, 5, snap.dev);
  bind_span(enc, desc->out, 6);
  bind_span_or_dummy(enc, desc->lse, 7, snap.dev);
  [enc setBytes:&params length:sizeof(params) atIndex:8];

  const NSUInteger q_tiles = (desc->L + 7u) / 8u;
  const NSUInteger blh = NSUInteger(desc->B) * NSUInteger(desc->L) * NSUInteger(desc->H);
  [enc dispatchThreadgroups:MTLSizeMake(q_tiles, blh, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  maybe_concurrent_barrier(enc);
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
    set_error("Invalid descriptor for afm_metal_trimul_gate_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->M == 0u || desc->Cm == 0u) {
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
      const std::string kname = std::string("afm_trimul_in_pre_") + sfx;
      CoreSnapshot snap{};
      AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
      if (snap_st != AFM_METAL_OK) return snap_st;
      id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
      if (pso == nil) return AFM_METAL_ERR_COMPILE;
      const NSUInteger tpg = 256u;
      if (!check_tpg(pso, tpg, kname)) return AFM_METAL_ERR_RUNTIME;
      [enc setComputePipelineState:pso];
      bind_span(enc, desc->a_proj, 0);
      bind_span(enc, desc->ga_proj, 1);
      bind_span(enc, desc->b_proj, 2);
      bind_span(enc, desc->gb_proj, 3);
      bind_span_or_dummy(enc, desc->mask, 4, snap.dev);
      bind_span(enc, desc->out_a, 5);
      bind_span(enc, desc->out_b, 6);
      [enc setBytes:&params length:sizeof(params) atIndex:7];
      const NSUInteger total = NSUInteger(desc->M) * NSUInteger(desc->Cm);
      [enc dispatchThreads:MTLSizeMake(total, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
      maybe_concurrent_barrier(enc);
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
    const std::string kname = std::string("afm_trimul_in_fused_") + sfx;
    CoreSnapshot snap{};
    AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
    if (snap_st != AFM_METAL_OK) return snap_st;
    id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
    if (pso == nil) return AFM_METAL_ERR_COMPILE;
    if (!check_tpg(pso, 128u, kname)) return AFM_METAL_ERR_RUNTIME;
    [enc setComputePipelineState:pso];
    bind_span(enc, desc->z, 0);
    bind_span_or_dummy(enc, desc->mask, 1, snap.dev);
    bind_span(enc, desc->ln_gamma, 2);
    bind_span(enc, desc->ln_beta, 3);
    bind_span(enc, desc->w_a, 4);
    bind_span_or_dummy(enc, desc->b_a, 5, snap.dev);
    bind_span(enc, desc->w_ga, 6);
    bind_span_or_dummy(enc, desc->b_ga, 7, snap.dev);
    bind_span(enc, desc->w_b, 8);
    bind_span_or_dummy(enc, desc->b_b, 9, snap.dev);
    bind_span(enc, desc->w_gb, 10);
    bind_span_or_dummy(enc, desc->b_gb, 11, snap.dev);
    bind_span(enc, desc->out_a, 12);
    bind_span(enc, desc->out_b, 13);
    bind_span_or_dummy(enc, desc->out_xnorm, 14, snap.dev);
    [enc setBytes:&params length:sizeof(params) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(desc->M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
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
    const std::string kname = std::string("afm_trimul_out_pre_") + sfx;
    CoreSnapshot snap{};
    AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
    if (snap_st != AFM_METAL_OK) return snap_st;
    id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
    if (pso == nil) return AFM_METAL_ERR_COMPILE;
    if (!check_tpg(pso, 128u, kname)) return AFM_METAL_ERR_RUNTIME;
    [enc setComputePipelineState:pso];
    bind_span(enc, desc->z, 0);
    bind_span(enc, desc->ln_gamma, 1);
    bind_span(enc, desc->ln_beta, 2);
    bind_span(enc, desc->g_out, 3);
    bind_span_or_dummy(enc, desc->residual, 4, snap.dev);
    bind_span(enc, desc->out_a, 5);
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(desc->M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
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
  const std::string kname = std::string("afm_trimul_out_fused_") + sfx;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;
  id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;
  if (!check_tpg(pso, 128u, kname)) return AFM_METAL_ERR_RUNTIME;
  [enc setComputePipelineState:pso];
  bind_span(enc, desc->z, 0);
  bind_span(enc, desc->ln_gamma, 1);
  bind_span(enc, desc->ln_beta, 2);
  bind_span(enc, desc->w_out, 3);
  bind_span_or_dummy(enc, desc->b_out, 4, snap.dev);
  bind_span(enc, desc->g_out, 5);
  bind_span_or_dummy(enc, desc->residual, 6, snap.dev);
  bind_span(enc, desc->out_a, 7);
  [enc setBytes:&params length:sizeof(params) atIndex:8];
  [enc dispatchThreadgroups:MTLSizeMake(desc->M, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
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
    set_error("Invalid descriptor for afm_metal_esmc_attn_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->B == 0u || desc->L == 0u || desc->H == 0u ||
      desc->D == 0u || desc->D > 128u) {
    set_error("Unsupported dtype or shape in afm_metal_esmc_attn_v1 (require D <= 128)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool do_rope = (desc->flags & AFM_METAL_ESMC_FLAG_ROPE) != 0u;
  if (do_rope && (desc->D % 2u) != 0u) {
    set_error("RoPE requires even head dim D");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_kmask = (desc->flags & AFM_METAL_ESMC_FLAG_HAS_KEY_MASK_U8) != 0u;
  const bool has_seqid = (desc->flags & AFM_METAL_ESMC_FLAG_HAS_SEQ_ID_I32) != 0u;
  if (has_kmask && has_seqid) {
    set_error("afm_metal_esmc_attn_v1 cannot combine HAS_KEY_MASK_U8 and HAS_SEQ_ID_I32");
    return AFM_METAL_ERR_INVALID_ARG;
  }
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

  if (!valid_span(desc->q, qkv_bytes, eb, "q") ||
      !valid_span(desc->k, qkv_bytes, eb, "k") ||
      !valid_span(desc->v, qkv_bytes, eb, "v") ||
      !valid_opt_span(desc->q_norm_gamma, has_norm, norm_bytes, 4u, "q_norm_gamma") ||
      !valid_opt_span(desc->k_norm_gamma, has_norm, norm_bytes, 4u, "k_norm_gamma") ||
      !valid_opt_span(desc->q_norm_beta, false, norm_bytes, 4u, "q_norm_beta") ||
      !valid_opt_span(desc->k_norm_beta, false, norm_bytes, 4u, "k_norm_beta") ||
      !valid_opt_span(desc->mask_or_seqid, has_kmask || has_seqid, mask_bytes, mask_align, "mask_or_seqid") ||
      !valid_opt_span(desc->q_stats, false, stats_bytes, 4u, "q_stats") ||
      !valid_opt_span(desc->k_stats, false, stats_bytes, 4u, "k_stats") ||
      !valid_span(desc->out, qkv_bytes, eb, "out") ||
      !valid_opt_span(desc->lse, write_lse, lse_bytes, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  const bool use_sg64 = (desc->D == 64u) &&
                        (desc->dtype == AFM_METAL_DTYPE_FP16 ||
                         desc->dtype == AFM_METAL_DTYPE_BF16);
  const std::string stats_kname = std::string("afm_esmc_ln_stats_") + sfx;
  const std::string kname =
      std::string(use_sg64 ? "afm_esmc_attn_sg64_" : "afm_esmc_attn_fwd_") + sfx;
  const NSUInteger attn_tpg = use_sg64 ? 128u : 256u;

  id<MTLComputePipelineState> stats_pso = nil;
  if (full_ln) {
    stats_pso = get_pipeline_from_snapshot(snap, stats_kname);
    if (stats_pso == nil) return AFM_METAL_ERR_COMPILE;
    if (!check_tpg(stats_pso, 128u, stats_kname)) return AFM_METAL_ERR_RUNTIME;
  }
  id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;
  if (!check_tpg(pso, attn_tpg, kname)) return AFM_METAL_ERR_RUNTIME;

  AfmMetalSpanV1 q_stats_span = desc->q_stats;
  AfmMetalSpanV1 k_stats_span = desc->k_stats;
  id<MTLBuffer> scratch_q = nil;
  id<MTLBuffer> scratch_k = nil;
  if (full_ln && (q_stats_span.buffer == nullptr || k_stats_span.buffer == nullptr)) {
    const bool need_q = (q_stats_span.buffer == nullptr);
    const bool need_k = (k_stats_span.buffer == nullptr);
    if ((need_q && !alloc_private_buffer(snap.dev, stats_bytes, "ESMC q_stats", scratch_q)) ||
        (need_k && !alloc_private_buffer(snap.dev, stats_bytes, "ESMC k_stats", scratch_k))) {
      return AFM_METAL_ERR_OOM_PREFLIGHT;
    }
    if (need_q) {
      q_stats_span = AfmMetalSpanV1{(__bridge void*)scratch_q, 0u, stats_bytes};
    }
    if (need_k) {
      k_stats_span = AfmMetalSpanV1{(__bridge void*)scratch_k, 0u, stats_bytes};
    }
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
  params.extra_flags = (desc->q_norm_beta.buffer != nullptr ? 1u : 0u) |
                       (desc->k_norm_beta.buffer != nullptr ? 2u : 0u);

  if (full_ln) {
    [enc setComputePipelineState:stats_pso];
    bind_span(enc, desc->q, 0);
    bind_span(enc, desc->k, 1);
    bind_span(enc, q_stats_span, 2);
    bind_span(enc, k_stats_span, 3);
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(NSUInteger(desc->B) * NSUInteger(desc->L), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q, 0);
  bind_span(enc, desc->k, 1);
  bind_span(enc, desc->v, 2);
  bind_span_or_dummy(enc, desc->q_norm_gamma, 3, snap.dev);
  bind_span_or_dummy(enc, desc->k_norm_gamma, 4, snap.dev);
  bind_span_or_dummy(enc, desc->q_norm_beta, 5, snap.dev);
  bind_span_or_dummy(enc, desc->k_norm_beta, 6, snap.dev);
  bind_span_or_dummy(enc, has_kmask ? desc->mask_or_seqid : AfmMetalSpanV1{}, 7, snap.dev);
  bind_span_or_dummy(enc, has_seqid ? desc->mask_or_seqid : AfmMetalSpanV1{}, 8, snap.dev);
  bind_span_or_dummy(enc, q_stats_span, 9, snap.dev);
  bind_span_or_dummy(enc, k_stats_span, 10, snap.dev);
  bind_span(enc, desc->out, 11);
  bind_span_or_dummy(enc, desc->lse, 12, snap.dev);
  [enc setBytes:&params length:sizeof(params) atIndex:13];

  const NSUInteger bh = NSUInteger(desc->B) * NSUInteger(desc->H);
  const NSUInteger q_tiles = use_sg64 ? ((desc->L + 31u) / 32u) : ((desc->L + 7u) / 8u);
  [enc dispatchThreadgroups:MTLSizeMake(q_tiles, bh, 1)
      threadsPerThreadgroup:MTLSizeMake(attn_tpg, 1, 1)];
  maybe_concurrent_barrier(enc);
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

  const std::string kname = std::string("afm_mpnn_decode_") + sfx;
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;
  id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;
  if (!check_tpg(pso, 128u, kname)) return AFM_METAL_ERR_RUNTIME;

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
  bind_span_or_dummy(enc, desc->w_s, 22, snap.dev);
  bind_span_or_dummy(enc, desc->bias, 23, snap.dev);
  bind_span_or_dummy(enc, desc->gumbel, 24, snap.dev);
  bind_span_or_dummy(enc, desc->omit_mask, 25, snap.dev);
  bind_span_or_dummy(enc, desc->logits_out, 26, snap.dev);
  bind_span(enc, desc->tokens_out, 27);
  [enc setBytes:&params length:sizeof(params) atIndex:28];

  [enc dispatchThreadgroups:MTLSizeMake(desc->B, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_flash_ipa_fwd_v1(
    void* encoder_obj,
    const AfmMetalFlashIpaDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalFlashIpaDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_IPA_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_flash_ipa_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc->dtype != AFM_METAL_DTYPE_FP32) {
    set_error("afm_metal_flash_ipa_fwd_v1 requires strict IEEE-FP32 dtype");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  if (desc->B == 0u || desc->N == 0u || desc->H == 0u || desc->H > 32u ||
      desc->C_h == 0u || desc->C_h > 64u || desc->N_qp > 16u ||
      desc->N_vp == 0u || desc->N_vp > 16u || desc->C_z > 256u) {
    set_error("Unsupported shape in afm_metal_flash_ipa_fwd_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_bias    = (desc->flags & AFM_METAL_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z       = (desc->flags & AFM_METAL_IPA_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask    = (desc->flags & AFM_METAL_IPA_FLAG_HAS_MASK) != 0u;
  const bool write_pnorm = (desc->flags & AFM_METAL_IPA_FLAG_WRITE_PTS_NORM) != 0u;
  const bool write_lse   = (desc->flags & AFM_METAL_IPA_FLAG_WRITE_LSE) != 0u;
  if (has_z && desc->C_z == 0u) {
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

  const std::string kname = "afm_flash_ipa_fwd_f32";
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;
  id<MTLComputePipelineState> pso = get_pipeline_from_snapshot(snap, kname);
  if (pso == nil) return AFM_METAL_ERR_COMPILE;
  if (!check_tpg(pso, 32u, kname)) return AFM_METAL_ERR_RUNTIME;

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

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q_scalar, 0);
  bind_span(enc, desc->k_scalar, 1);
  bind_span(enc, desc->v_scalar, 2);
  bind_span_or_dummy(enc, desc->q_pts, 3, snap.dev);
  bind_span_or_dummy(enc, desc->k_pts, 4, snap.dev);
  bind_span(enc, desc->v_pts, 5);
  bind_span(enc, desc->rot, 6);
  bind_span(enc, desc->trans, 7);
  bind_span(enc, desc->head_weights, 8);
  bind_span_or_dummy(enc, desc->pair_bias, 9, snap.dev);
  bind_span_or_dummy(enc, desc->z, 10, snap.dev);
  bind_span_or_dummy(enc, desc->mask, 11, snap.dev);
  bind_span(enc, desc->out_scalar, 12);
  bind_span(enc, desc->out_pts_local, 13);
  bind_span_or_dummy(enc, desc->out_pts_norm, 14, snap.dev);
  bind_span_or_dummy(enc, desc->out_pair, 15, snap.dev);
  bind_span_or_dummy(enc, desc->lse, 16, snap.dev);
  [enc setBytes:&params length:sizeof(params) atIndex:17];

  [enc dispatchThreadgroups:MTLSizeMake(desc->N, NSUInteger(desc->B) * NSUInteger(desc->H), 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_gemm_v1(
    void* encoder_obj,
    const AfmMetalGemmDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalGemmDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_GEMM_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_gemm_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->M == 0u || desc->N == 0u || desc->K == 0u ||
      desc->K > std::numeric_limits<int32_t>::max()) {
    set_error("Unsupported dtype or shape in afm_metal_gemm_v1 (require K in 1..INT32_MAX)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_bias = (desc->flags & AFM_METAL_GEMM_FLAG_HAS_BIAS) != 0u;
  const bool has_res = (desc->flags & AFM_METAL_GEMM_FLAG_HAS_RESIDUAL) != 0u;
  const bool has_gate = (desc->flags & AFM_METAL_GEMM_FLAG_HAS_GATE) != 0u;
  const bool act_relu = (desc->flags & AFM_METAL_GEMM_FLAG_ACT_RELU) != 0u;
  const bool act_silu = (desc->flags & AFM_METAL_GEMM_FLAG_ACT_SILU) != 0u;
  const bool has_ln = (desc->flags & AFM_METAL_GEMM_FLAG_HAS_LN) != 0u;
  const bool has_ln_bias = (desc->flags & AFM_METAL_GEMM_FLAG_HAS_LN_BIAS) != 0u;
  if (act_relu && act_silu) {
    set_error("afm_metal_gemm_v1 cannot combine ACT_RELU and ACT_SILU");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (has_ln_bias && !has_ln) {
    set_error("AFM_METAL_GEMM_FLAG_HAS_LN_BIAS requires AFM_METAL_GEMM_FLAG_HAS_LN");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  uint64_t mk_bytes = 0u, nk_bytes = 0u, mn_bytes = 0u, n_bytes = 0u;
  if (!checked_mul_u64(uint64_t(desc->M), uint64_t(desc->K) * eb, mk_bytes) ||
      !checked_mul_u64(uint64_t(desc->N), uint64_t(desc->K) * eb, nk_bytes) ||
      !checked_mul_u64(uint64_t(desc->M), uint64_t(desc->N) * eb, mn_bytes) ||
      !checked_mul_u64(uint64_t(desc->N), eb, n_bytes)) {
    set_error("Overflow computing buffer sizes in afm_metal_gemm_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t k_f32_bytes = uint64_t(desc->K) * 4u;

  if (!valid_span(desc->x, mk_bytes, eb, "x") ||
      !valid_span(desc->w, nk_bytes, eb, "w") ||
      !valid_opt_span(desc->bias, has_bias, n_bytes, eb, "bias") ||
      !valid_opt_span(desc->residual, has_res, mn_bytes, eb, "residual") ||
      !valid_opt_span(desc->gate, has_gate, mn_bytes, eb, "gate") ||
      !valid_opt_span(desc->ln_gamma, has_ln, k_f32_bytes, 4u, "ln_gamma") ||
      !valid_opt_span(desc->ln_beta, has_ln_bias, k_f32_bytes, 4u, "ln_beta") ||
      !valid_span(desc->out, mn_bytes, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  id<MTLComputePipelineState> ln_pso = nil;
  std::string ln_kname;
  if (has_ln) {
    ln_pso = get_ln_2pass_pipeline(snap.dev, desc->dtype, /*quiet=*/false, ln_kname);
    if (ln_pso == nil) return AFM_METAL_ERR_COMPILE;
    if (!check_tpg(ln_pso, 128u, ln_kname)) return AFM_METAL_ERR_RUNTIME;
  }

  id<MTLComputePipelineState> gemm_pso = nil;
  std::string gemm_kname;
  bool use_wide_n = false;
  if (env_wide_gemm_enabled() &&
      (desc->dtype == AFM_METAL_DTYPE_BF16 || desc->dtype == AFM_METAL_DTYPE_FP16) &&
      !env_msl4_disabled() &&
      desc->M <= 512u && desc->N >= 1024u && desc->M >= 32u) {
    LibHandle m4 = get_modular_library(snap.dev, ModDomain::Gemm, /*is_m4=*/true);
    if (m4.lib != nil) {
      const std::string wide_kn = std::string("afm_gemm_m4_wide_") + sfx;
      id<MTLComputePipelineState> wide_pso =
          get_pipeline_for_lib(snap.dev, m4.lib, m4.cache_key, wide_kn, /*quiet=*/true);
      if (wide_pso != nil && wide_pso.maxTotalThreadsPerThreadgroup >= 128u) {
        gemm_pso = wide_pso;
        gemm_kname = wide_kn;
        use_wide_n = true;
      }
    }
  }
  if (gemm_pso == nil) {
    if (!pick_modular_pipeline(snap.dev, ModDomain::Gemm, desc->dtype, "afm_gemm",
                               /*allow_m4=*/true, /*quiet=*/false, gemm_pso, gemm_kname)) {
      return AFM_METAL_ERR_COMPILE;
    }
    if (!check_tpg(gemm_pso, 128u, gemm_kname)) return AFM_METAL_ERR_RUNTIME;
  }

  AfmMetalSpanV1 x_in = desc->x;
  id<MTLBuffer> scratch_buf = nil;
  if (has_ln) {
    AfmMetalSpanV1 arena{};
    if (!acquire_scratch_arena(snap.dev, desc->scratch, mk_bytes, "gemm_ln", scratch_buf, arena)) {
      return (desc->scratch.buffer != nullptr) ? AFM_METAL_ERR_ALIGNMENT : AFM_METAL_ERR_OOM_PREFLIGHT;
    }
    x_in = arena;
    encode_ln_2pass(enc, snap.dev, ln_pso, desc->x, desc->ln_gamma,
                    has_ln_bias ? desc->ln_beta : AfmMetalSpanV1{},
                    x_in, desc->M, desc->K, has_ln_bias, desc->eps);
  }

  AfmGemmParamsGpu params{};
  params.M = desc->M;
  params.N = desc->N;
  params.K = desc->K;
  params.flags = desc->flags & ~(AFM_METAL_GEMM_FLAG_HAS_LN | AFM_METAL_GEMM_FLAG_HAS_LN_BIAS);
  params.eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  params.alpha = (desc->alpha != 0.0f) ? desc->alpha : 1.0f;
  encode_gemm(enc, snap.dev, gemm_pso, x_in, desc->w,
              has_bias ? desc->bias : AfmMetalSpanV1{},
              has_res ? desc->residual : AfmMetalSpanV1{},
              has_gate ? desc->gate : AfmMetalSpanV1{},
              desc->out, params, use_wide_n);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_pair_relu_v1(
    void* encoder_obj,
    const AfmMetalPairReluDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalPairReluDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_PRELU_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_pair_relu_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->M == 0u || desc->C == 0u || desc->H == 0u ||
      desc->C > std::numeric_limits<int32_t>::max() || desc->H > std::numeric_limits<int32_t>::max()) {
    set_error("Unsupported dtype or shape in afm_metal_pair_relu_v1 (require C, H in 1..INT32_MAX)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_ln = (desc->flags & AFM_METAL_PRELU_FLAG_HAS_LN) != 0u;
  const bool has_ln_bias = (desc->flags & AFM_METAL_PRELU_FLAG_HAS_LN_BIAS) != 0u;
  const bool has_b1 = (desc->flags & AFM_METAL_PRELU_FLAG_HAS_B1) != 0u;
  const bool has_b2 = (desc->flags & AFM_METAL_PRELU_FLAG_HAS_B2) != 0u;
  const bool has_res = (desc->flags & AFM_METAL_PRELU_FLAG_HAS_RESIDUAL) != 0u;
  if (has_ln_bias && !has_ln) {
    set_error("AFM_METAL_PRELU_FLAG_HAS_LN_BIAS requires AFM_METAL_PRELU_FLAG_HAS_LN");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  uint64_t mc_bytes = 0u, mh_bytes = 0u, hc_bytes = 0u, h_bytes = 0u, c_bytes = 0u;
  uint64_t mc_aln = 0u, total_scratch = 0u;
  if (!compute_pair_relu_scratch_layout(
          desc, eb, has_ln, mc_bytes, mh_bytes, mc_aln, total_scratch) ||
      !checked_mul3_u64(uint64_t(desc->H), uint64_t(desc->C), eb, hc_bytes) ||
      !checked_mul_u64(uint64_t(desc->H), eb, h_bytes) ||
      !checked_mul_u64(uint64_t(desc->C), eb, c_bytes)) {
    set_error("Overflow computing buffer sizes in afm_metal_pair_relu_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t c_f32_bytes = uint64_t(desc->C) * 4u;

  if (!valid_span(desc->x, mc_bytes, eb, "x") ||
      !valid_opt_span(desc->ln_gamma, has_ln, c_f32_bytes, 4u, "ln_gamma") ||
      !valid_opt_span(desc->ln_beta, has_ln_bias, c_f32_bytes, 4u, "ln_beta") ||
      !valid_span(desc->w1, hc_bytes, eb, "w1") ||
      !valid_opt_span(desc->b1, has_b1, h_bytes, eb, "b1") ||
      !valid_span(desc->w2, hc_bytes, eb, "w2") ||
      !valid_opt_span(desc->b2, has_b2, c_bytes, eb, "b2") ||
      !valid_opt_span(desc->residual, has_res, mc_bytes, eb, "residual") ||
      !valid_span(desc->out, mc_bytes, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  id<MTLComputePipelineState> ln_pso = nil;
  std::string ln_kname;
  if (has_ln) {
    ln_pso = get_ln_2pass_pipeline(snap.dev, desc->dtype, /*quiet=*/false, ln_kname);
    if (ln_pso == nil) return AFM_METAL_ERR_COMPILE;
    if (!check_tpg(ln_pso, 128u, ln_kname)) return AFM_METAL_ERR_RUNTIME;
  }
  id<MTLComputePipelineState> gemm_pso = nil;
  std::string gemm_kname;
  if (!pick_modular_pipeline(snap.dev, ModDomain::Gemm, desc->dtype, "afm_gemm",
                             /*allow_m4=*/true, /*quiet=*/false, gemm_pso, gemm_kname)) {
    return AFM_METAL_ERR_COMPILE;
  }
  if (!check_tpg(gemm_pso, 128u, gemm_kname)) return AFM_METAL_ERR_RUNTIME;

  id<MTLBuffer> scratch_buf = nil;
  AfmMetalSpanV1 arena{};
  if (!acquire_scratch_arena(snap.dev, desc->scratch, total_scratch, "pair_relu", scratch_buf, arena)) {
    return (desc->scratch.buffer != nullptr) ? AFM_METAL_ERR_ALIGNMENT : AFM_METAL_ERR_OOM_PREFLIGHT;
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  AfmMetalSpanV1 x_in = desc->x;
  if (has_ln) {
    x_in = slice_arena(arena, 0u, mc_bytes);
    encode_ln_2pass(enc, snap.dev, ln_pso, desc->x, desc->ln_gamma,
                    has_ln_bias ? desc->ln_beta : AfmMetalSpanV1{},
                    x_in, desc->M, desc->C, has_ln_bias, eff_eps);
  }
  const AfmMetalSpanV1 hidden = slice_arena(arena, mc_aln, mh_bytes);

  AfmGemmParamsGpu p1{};
  p1.M = desc->M;
  p1.N = desc->H;
  p1.K = desc->C;
  p1.flags = AFM_METAL_GEMM_FLAG_ACT_RELU | (has_b1 ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u);
  p1.eps = eff_eps;
  p1.alpha = 1.0f;
  encode_gemm(enc, snap.dev, gemm_pso, x_in, desc->w1,
              has_b1 ? desc->b1 : AfmMetalSpanV1{},
              AfmMetalSpanV1{}, AfmMetalSpanV1{}, hidden, p1);

  AfmGemmParamsGpu p2{};
  p2.M = desc->M;
  p2.N = desc->C;
  p2.K = desc->H;
  p2.flags = (has_b2 ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u) |
             (has_res ? AFM_METAL_GEMM_FLAG_HAS_RESIDUAL : 0u);
  p2.eps = eff_eps;
  p2.alpha = 1.0f;
  encode_gemm(enc, snap.dev, gemm_pso, hidden, desc->w2,
              has_b2 ? desc->b2 : AfmMetalSpanV1{},
              has_res ? desc->residual : AfmMetalSpanV1{},
              AfmMetalSpanV1{}, desc->out, p2);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_single_apb_fwd_v1(
    void* encoder_obj,
    const AfmMetalSingleApbDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalSingleApbDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_SAPB_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_single_apb_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->B == 0u || desc->L == 0u || desc->H == 0u ||
      desc->D == 0u || desc->H > 32u || desc->D > 128u) {
    set_error("Unsupported dtype or shape in afm_metal_single_apb_fwd_v1 (require H<=32, D<=128)");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_bias = (desc->flags & AFM_METAL_SAPB_FLAG_HAS_BIAS) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK) != 0u;
  const bool has_gate = (desc->flags & AFM_METAL_SAPB_FLAG_HAS_GATE) != 0u;
  const bool write_lse = (desc->flags & AFM_METAL_SAPB_FLAG_WRITE_LSE) != 0u;

  uint64_t bl = 0u, bh = 0u, ll = 0u, hd = 0u;
  uint64_t hd_eb = 0u, ll_eb = 0u, h_f32 = 0u;
  uint64_t qkv_bytes = 0u, bias_bytes = 0u, mask_bytes = 0u, lse_bytes = 0u;
  if (!checked_mul_u64(uint64_t(desc->B), uint64_t(desc->L), bl) ||
      !checked_mul_u64(uint64_t(desc->B), uint64_t(desc->H), bh) ||
      !checked_mul_u64(uint64_t(desc->L), uint64_t(desc->L), ll) ||
      !checked_mul_u64(uint64_t(desc->H), uint64_t(desc->D), hd) ||
      !checked_mul_u64(hd, eb, hd_eb) ||
      !checked_mul_u64(bl, hd_eb, qkv_bytes) ||
      !checked_mul_u64(ll, eb, ll_eb) ||
      !checked_mul_u64(bh, ll_eb, bias_bytes) ||
      !checked_mul_u64(bl, 4u, mask_bytes) ||
      !checked_mul_u64(uint64_t(desc->H), 4u, h_f32) ||
      !checked_mul_u64(bl, h_f32, lse_bytes)) {
    set_error("Overflow computing buffer sizes in afm_metal_single_apb_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  if (!valid_span(desc->q, qkv_bytes, eb, "q") ||
      !valid_span(desc->k, qkv_bytes, eb, "k") ||
      !valid_span(desc->v, qkv_bytes, eb, "v") ||
      !valid_opt_span(desc->pair_bias, has_bias, bias_bytes, eb, "pair_bias") ||
      !valid_opt_span(desc->seq_mask, has_mask, mask_bytes, 4u, "seq_mask") ||
      !valid_opt_span(desc->gate, has_gate, qkv_bytes, eb, "gate") ||
      !valid_span(desc->out, qkv_bytes, eb, "out") ||
      !valid_opt_span(desc->lse, write_lse, lse_bytes, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  id<MTLComputePipelineState> pso = nil;
  std::string kname;
  if (!pick_modular_pipeline(snap.dev, ModDomain::Attn, desc->dtype, "afm_single_apb_fwd",
                             /*allow_m4=*/true, /*quiet=*/false, pso, kname)) {
    return AFM_METAL_ERR_COMPILE;
  }
  if (!check_tpg(pso, 128u, kname)) return AFM_METAL_ERR_RUNTIME;

  AfmSingleApbParamsGpu params{};
  params.B = desc->B;
  params.L = desc->L;
  params.H = desc->H;
  params.D = desc->D;
  params.flags = desc->flags;
  params.scale = (desc->scale != 0.0f) ? desc->scale : (1.0f / std::sqrt(static_cast<float>(desc->D)));

  [enc setComputePipelineState:pso];
  bind_span(enc, desc->q, 0);
  bind_span(enc, desc->k, 1);
  bind_span(enc, desc->v, 2);
  bind_span_or_dummy(enc, desc->pair_bias, 3, snap.dev);
  bind_span_or_dummy(enc, desc->seq_mask, 4, snap.dev);
  bind_span_or_dummy(enc, desc->gate, 5, snap.dev);
  bind_span(enc, desc->out, 6);
  bind_span_or_dummy(enc, desc->lse, 7, snap.dev);
  [enc setBytes:&params length:sizeof(params) atIndex:8];

  const NSUInteger q_tiles = (NSUInteger(desc->L) + 31u) / 32u;
  [enc dispatchThreadgroups:MTLSizeMake(q_tiles, NSUInteger(desc->H), NSUInteger(desc->B))
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_trimul_full_v1(
    void* encoder_obj,
    const AfmMetalTriMulFullDescV1* desc) {
  if (encoder_obj == nullptr || desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalTriMulFullDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      (desc->flags & ~AFM_METAL_TRIMUL_FULL_FLAG_VALID_MASK) != 0u) {
    set_error("Invalid descriptor for afm_metal_trimul_full_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->B == 0u || desc->L == 0u || desc->C == 0u || desc->Cm == 0u) {
    set_error("Unsupported dtype or zero shape in afm_metal_trimul_full_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_mask = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK) != 0u;
  const bool has_in_ln = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN) != 0u;
  const bool has_in_ln_bias = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS) != 0u;
  const bool has_out_ln = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN) != 0u;
  const bool has_out_ln_bias = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS) != 0u;
  const bool has_res = (desc->flags & AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL) != 0u;
  if ((has_in_ln_bias && !has_in_ln) || (has_out_ln_bias && !has_out_ln)) {
    set_error("TriMul LN bias flag requires corresponding HAS_*_LN flag");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool need_xnorm = has_in_ln || has_mask;
  TriMulFullLayout layout{};
  const char* layout_err = nullptr;
  if (!compute_trimul_full_layout(desc, eb, need_xnorm, layout, &layout_err)) {
    set_error(layout_err ? layout_err : "Invalid shape or overflow in afm_metal_trimul_full_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const uint32_t M = layout.M;
  const uint32_t eff_chunk = layout.eff_chunk;
  const uint64_t c_f32 = uint64_t(desc->C) * 4u;
  const uint64_t cm_f32 = uint64_t(desc->Cm) * 4u;

  if (!valid_span(desc->z, layout.mc_bytes, eb, "z") ||
      !valid_opt_span(desc->mask, has_mask, layout.m_f32, 4u, "mask") ||
      !valid_opt_span(desc->ln_in_g, has_in_ln, c_f32, 4u, "ln_in_g") ||
      !valid_opt_span(desc->ln_in_b, has_in_ln_bias, c_f32, 4u, "ln_in_b") ||
      !valid_span(desc->w_a, layout.cmc_bytes, eb, "w_a") ||
      !valid_span(desc->w_ga, layout.cmc_bytes, eb, "w_ga") ||
      !valid_span(desc->w_b, layout.cmc_bytes, eb, "w_b") ||
      !valid_span(desc->w_gb, layout.cmc_bytes, eb, "w_gb") ||
      !valid_opt_span(desc->ln_out_g, has_out_ln, cm_f32, 4u, "ln_out_g") ||
      !valid_opt_span(desc->ln_out_b, has_out_ln_bias, cm_f32, 4u, "ln_out_b") ||
      !valid_span(desc->w_out, layout.cmc_bytes, eb, "w_out") ||
      !valid_span(desc->w_g, layout.cc_bytes, eb, "w_g") ||
      !valid_opt_span(desc->residual, has_res, layout.mc_bytes, eb, "residual") ||
      !valid_span(desc->out, layout.mc_bytes, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_obj;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  id<MTLComputePipelineState> sanitize_pso = nil;
  std::string sanitize_kname;
  if (need_xnorm) {
    sanitize_pso = get_trimul_util_pipeline(
        snap.dev, desc->dtype, "afm_trimul_sanitize_ln", /*quiet=*/false, sanitize_kname);
    if (sanitize_pso == nil) return AFM_METAL_ERR_COMPILE;
    if (!check_tpg(sanitize_pso, 128u, sanitize_kname)) return AFM_METAL_ERR_RUNTIME;
  }

  id<MTLComputePipelineState> plane_ln_pso = nil;
  std::string plane_ln_kname;
  plane_ln_pso = get_trimul_util_pipeline(
      snap.dev, desc->dtype, "afm_trimul_plane_ln", /*quiet=*/false, plane_ln_kname);
  if (plane_ln_pso == nil) return AFM_METAL_ERR_COMPILE;
  if (!check_tpg(plane_ln_pso, 128u, plane_ln_kname)) return AFM_METAL_ERR_RUNTIME;

  id<MTLComputePipelineState> proj_pso = nil;
  id<MTLComputePipelineState> contract_pso = nil;
  id<MTLComputePipelineState> out_pso = nil;
  std::string proj_kname, contract_kname, out_kname;
  if (!pick_modular_pipeline(snap.dev, ModDomain::TriMul, desc->dtype, "afm_trimul_proj",
                             /*allow_m4=*/true, /*quiet=*/false, proj_pso, proj_kname) ||
      !pick_modular_pipeline(snap.dev, ModDomain::TriMul, desc->dtype, "afm_trimul_contract",
                             /*allow_m4=*/true, /*quiet=*/false, contract_pso, contract_kname) ||
      !pick_modular_pipeline(snap.dev, ModDomain::TriMul, desc->dtype, "afm_trimul_out",
                             /*allow_m4=*/true, /*quiet=*/false, out_pso, out_kname)) {
    return AFM_METAL_ERR_COMPILE;
  }
  if (!check_tpg(proj_pso, 128u, proj_kname) ||
      !check_tpg(contract_pso, 128u, contract_kname) ||
      !check_tpg(out_pso, 128u, out_kname)) {
    return AFM_METAL_ERR_RUNTIME;
  }

  id<MTLBuffer> scratch_buf = nil;
  AfmMetalSpanV1 arena{};
  if (!acquire_scratch_arena(
          snap.dev, desc->scratch, layout.total_scratch, "trimul_full", scratch_buf, arena)) {
    return (desc->scratch.buffer != nullptr) ? AFM_METAL_ERR_ALIGNMENT : AFM_METAL_ERR_OOM_PREFLIGHT;
  }

  uint64_t off = 0u;
  AfmMetalSpanV1 x_in = desc->z;
  if (need_xnorm) {
    x_in = slice_arena(arena, off, layout.mc_bytes);
    off += layout.xnorm_aln;
  }
  const AfmMetalSpanV1 a_plane = slice_arena(arena, off, layout.plane_bytes);
  off += layout.plane_aln;
  const AfmMetalSpanV1 b_plane = slice_arena(arena, off, layout.plane_bytes);
  off += layout.plane_aln;
  const AfmMetalSpanV1 y_plane = slice_arena(arena, off, layout.mcm_bytes);
  off += layout.y_aln;
  const AfmMetalSpanV1 y_ln = slice_arena(arena, off, layout.mcm_bytes);

  const float eps_in = (desc->eps_in > 0.0f) ? desc->eps_in : 1e-5f;
  const float eps_out = (desc->eps_out > 0.0f) ? desc->eps_out : 1e-5f;

  AfmTriMulFullParamsGpu tp_base{};
  tp_base.B = desc->B;
  tp_base.L = desc->L;
  tp_base.C = desc->C;
  tp_base.Cm = desc->Cm;
  tp_base.c_start = 0u;
  tp_base.c_chunk = eff_chunk;
  tp_base.flags = desc->flags;
  tp_base.eps_in = eps_in;
  tp_base.eps_out = eps_out;

  // Sanitize masked rows (0*NaN safe) and apply optional input two-pass LayerNorm into x_norm,
  // leaving original z untouched for residual.
  if (need_xnorm) {
    [enc setComputePipelineState:sanitize_pso];
    bind_span(enc, desc->z, 0);
    bind_span_or_dummy(enc, has_mask ? desc->mask : AfmMetalSpanV1{}, 1, snap.dev);
    bind_span_or_dummy(enc, has_in_ln ? desc->ln_in_g : AfmMetalSpanV1{}, 2, snap.dev);
    bind_span_or_dummy(enc, has_in_ln_bias ? desc->ln_in_b : AfmMetalSpanV1{}, 3, snap.dev);
    bind_span(enc, x_in, 4);
    [enc setBytes:&tp_base length:sizeof(tp_base) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(M) + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // Quarter-blocked Stage 1 (masked proj + gate + channel-major scatter)
  // and Stage 2 (batched matmul2d contraction into coalesced Y_plane[B, Cm, L, L]).
  const NSUInteger l_tiles = (NSUInteger(desc->L) + 63u) / 64u;
  const NSUInteger m_tiles = (NSUInteger(M) + 63u) / 64u;
  for (uint32_t c_start = 0u; c_start < desc->Cm; c_start += eff_chunk) {
    const uint32_t cur_chunk = (desc->Cm - c_start < eff_chunk) ? (desc->Cm - c_start) : eff_chunk;
    AfmTriMulFullParamsGpu tp = tp_base;
    tp.c_start = c_start;
    tp.c_chunk = cur_chunk;

    [enc setComputePipelineState:proj_pso];
    bind_span(enc, x_in, 0);
    bind_span(enc, desc->w_a, 1);
    bind_span(enc, desc->w_ga, 2);
    bind_span(enc, desc->w_b, 3);
    bind_span(enc, desc->w_gb, 4);
    bind_span_or_dummy(enc, has_mask ? desc->mask : AfmMetalSpanV1{}, 5, snap.dev);
    bind_span(enc, a_plane, 6);
    bind_span(enc, b_plane, 7);
    [enc setBytes:&tp length:sizeof(tp) atIndex:8];
    const NSUInteger c_tiles = (NSUInteger(cur_chunk) + 31u) / 32u;
    [enc dispatchThreadgroups:MTLSizeMake(c_tiles, m_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);

    [enc setComputePipelineState:contract_pso];
    bind_span(enc, a_plane, 0);
    bind_span(enc, b_plane, 1);
    bind_span(enc, y_plane, 2);
    [enc setBytes:&tp length:sizeof(tp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(l_tiles, l_tiles, NSUInteger(desc->B) * NSUInteger(cur_chunk))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_concurrent_barrier(enc);
  }

  // Transpose Y_plane[B, Cm, L, L] -> coalesced Y_ln[B*L*L, Cm] with optional two-pass out_ln.
  [enc setComputePipelineState:plane_ln_pso];
  bind_span(enc, y_plane, 0);
  bind_span_or_dummy(enc, has_out_ln ? desc->ln_out_g : AfmMetalSpanV1{}, 1, snap.dev);
  bind_span_or_dummy(enc, has_out_ln_bias ? desc->ln_out_b : AfmMetalSpanV1{}, 2, snap.dev);
  bind_span(enc, y_ln, 3);
  [enc setBytes:&tp_base length:sizeof(tp_base) atIndex:4];
  const NSUInteger ll_tiles = (NSUInteger(desc->L) * NSUInteger(desc->L) + 31u) / 32u;
  [enc dispatchThreadgroups:MTLSizeMake(ll_tiles, NSUInteger(desc->B), 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);

  // Stage 3: fused output projection * sigmoid(x_in @ W_g^T) (+ optional residual).
  [enc setComputePipelineState:out_pso];
  bind_span(enc, y_ln, 0);
  bind_span(enc, x_in, 1);
  bind_span(enc, desc->w_out, 2);
  bind_span(enc, desc->w_g, 3);
  bind_span_or_dummy(enc, has_res ? desc->residual : AfmMetalSpanV1{}, 4, snap.dev);
  bind_span(enc, desc->out, 5);
  [enc setBytes:&tp_base length:sizeof(tp_base) atIndex:6];
  const NSUInteger out_c_tiles = (NSUInteger(desc->C) + 63u) / 64u;
  [enc dispatchThreadgroups:MTLSizeMake(out_c_tiles, m_tiles, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  maybe_concurrent_barrier(enc);
  return AFM_METAL_OK;
}

AfmMetalStatusV1 afm_metal_layernorm_v1(
    void* mtl_command_encoder,
    const AfmMetalLayerNormDescV1* desc) {
  if (mtl_command_encoder == nullptr || desc == nullptr ||
      desc->abi_version != AFM_METAL_ABI_VERSION ||
      desc->struct_size != sizeof(AfmMetalLayerNormDescV1) ||
      (desc->flags & ~AFM_METAL_LN_FLAG_HAS_BIAS) != 0u) {
    set_error("Invalid descriptor for afm_metal_layernorm_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || desc->M == 0u || desc->C == 0u) {
    set_error("Unsupported dtype or zero shape in afm_metal_layernorm_v1");
    return AFM_METAL_ERR_UNSUPPORTED;
  }
  const bool has_beta = (desc->flags & AFM_METAL_LN_FLAG_HAS_BIAS) != 0u;
  uint64_t mc_bytes = 0u, c_f32_bytes = 0u;
  if (!checked_mul3_u64(uint64_t(desc->M), uint64_t(desc->C), eb, mc_bytes) ||
      !checked_mul_u64(uint64_t(desc->C), 4u, c_f32_bytes)) {
    set_error("Overflow computing buffer sizes in afm_metal_layernorm_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!valid_span(desc->x, mc_bytes, eb, "x") ||
      !valid_span(desc->gamma, c_f32_bytes, 4u, "gamma") ||
      !valid_opt_span(desc->beta, has_beta, c_f32_bytes, 4u, "beta") ||
      !valid_span(desc->out, mc_bytes, eb, "out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_command_encoder;
  CoreSnapshot snap{};
  AfmMetalStatusV1 snap_st = snapshot_core_for_encoder(enc, snap);
  if (snap_st != AFM_METAL_OK) return snap_st;

  std::string ln_kname;
  id<MTLComputePipelineState> ln_pso =
      get_ln_2pass_pipeline(snap.dev, desc->dtype, /*quiet=*/false, ln_kname);
  if (ln_pso == nil) return AFM_METAL_ERR_COMPILE;
  if (!check_tpg(ln_pso, 128u, ln_kname)) return AFM_METAL_ERR_RUNTIME;

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  encode_ln_2pass(enc, snap.dev, ln_pso, desc->x, desc->gamma,
                  has_beta ? desc->beta : AfmMetalSpanV1{},
                  desc->out, desc->M, desc->C, has_beta, eff_eps);
  return AFM_METAL_OK;
}

} /* extern "C" */
