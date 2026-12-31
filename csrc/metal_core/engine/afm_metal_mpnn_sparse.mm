/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Self-contained native Apple Silicon Metal Wave 4C engine:
 *   1. Full 3-Encoder / 3-Decoder ProteinMPNN / SolubleMPNN / MembraneMPNN /
 *      LigandMPNN engine (afm_metal_mpnn_{scratch_bytes,encode,decode_sample,full}_v1).
 *   2. Generalized Sparse kNN / Edge-Attention / Message-Reduce engine
 *      (afm_metal_edge_{scratch_bytes,knn_build,attn_fwd,attn_bwd,reduce_fwd,reduce_bwd}_v1).
 *
 * Architectural invariants:
 *   - Uses its own std::shared_mutex and per-device MTLLibrary / PSO caches
 *     via afm_metal_caps.h (zero private dependencies on other .mm engines).
 *   - Compiles afm_mpnn_full.metal and afm_sparse_edge.metal with MSL 3.1 +
 *     safe_math=true (MTLMathModeSafe / strict IEEE-FP32).
 *   - Encodes directly onto caller-borrowed id<MTLComputeCommandEncoder> and
 *     NEVER commits, calls endEncoding, or calls waitUntilCompleted.
 *   - Calls maybe_concurrent_barrier(enc) after EVERY dispatch.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_caps.h"
#include "../afm_metal_mpnn_sparse_v1.h"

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

constexpr uint64_t kMsWorkspaceAlign = 256u;

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

/* ------------------------------------------------------------------------- */
/* GPU parameter structs (byte-exact with afm_mpnn_full / afm_sparse_edge)   */
/* ------------------------------------------------------------------------- */
struct alignas(16) AfmMpnnEncLayerOffGpu {
  uint64_t w1_self_w;
  uint64_t w1_edge_w;
  uint64_t w1_nbr_w;
  uint64_t b1;
  uint64_t w2_w;
  uint64_t b2;
  uint64_t w3_w;
  uint64_t b3;
  uint64_t norm1_w;
  uint64_t norm1_b;
  uint64_t dense_in_w;
  uint64_t dense_in_b;
  uint64_t dense_out_w;
  uint64_t dense_out_b;
  uint64_t norm2_w;
  uint64_t norm2_b;
  uint64_t w11_self_w;
  uint64_t w11_edge_w;
  uint64_t w11_nbr_w;
  uint64_t b11;
  uint64_t w12_w;
  uint64_t b12;
  uint64_t w13_w;
  uint64_t b13;
  uint64_t norm3_w;
  uint64_t norm3_b;
};
static_assert(sizeof(AfmMpnnEncLayerOffGpu) == 208u, "AfmMpnnEncLayerOffGpu size");

struct alignas(16) AfmMpnnDecLayerOffGpu {
  uint64_t w1_vi_w;
  uint64_t w1_e_w;
  uint64_t w1_vj_w;
  uint64_t b1;
  uint64_t l_s;
  uint64_t w2_w;
  uint64_t b2;
  uint64_t w3_w;
  uint64_t b3;
  uint64_t norm1_w;
  uint64_t norm1_b;
  uint64_t dense_in_w;
  uint64_t dense_in_b;
  uint64_t dense_out_w;
  uint64_t dense_out_b;
  uint64_t norm2_w;
  uint64_t norm2_b;
  uint64_t pad0;
};
static_assert(sizeof(AfmMpnnDecLayerOffGpu) == 144u, "AfmMpnnDecLayerOffGpu size");

struct alignas(16) AfmMpnnSlabOffGpu {
  uint64_t pos_lut;
  uint64_t edge_embed_w;
  uint64_t norm_edges_w;
  uint64_t norm_edges_b;
  uint64_t w_e_w;
  uint64_t w_e_b;
  uint64_t w_s;
  uint64_t w_out_w;
  uint64_t w_out_b;
  uint64_t pad0;
  AfmMpnnEncLayerOffGpu enc[3];
  AfmMpnnDecLayerOffGpu dec[3];
};
static_assert(sizeof(AfmMpnnSlabOffGpu) == 1136u, "AfmMpnnSlabOffGpu size");

struct alignas(16) AfmMpnnParamsGpu {
  uint32_t B;
  uint32_t G;
  uint32_t L;
  uint32_t K;
  uint32_t flags;
  uint32_t sample_mode;
  uint32_t num_groups;
  uint32_t layer_idx;
  float    scale;
  float    eps;
  uint32_t seed_lo;
  uint32_t seed_hi;
  uint32_t off_lo;
  uint32_t off_hi;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(AfmMpnnParamsGpu) == 64u, "AfmMpnnParamsGpu size");

struct alignas(16) AfmEdgeKnnParamsGpu {
  uint32_t B;
  uint32_t N_q;
  uint32_t N_k;
  uint32_t K;
  uint32_t num_rbf;
  uint32_t flags;
  float    rbf_min;
  float    rbf_max;
  float    rbf_sigma;
  float    eps;
  uint32_t has_mask_q;
  uint32_t has_mask_k;
};
static_assert(sizeof(AfmEdgeKnnParamsGpu) == 48u, "AfmEdgeKnnParamsGpu size");

struct alignas(16) AfmEdgeAttnParamsGpu {
  uint32_t B;
  uint32_t N_q;
  uint32_t N_k;
  uint32_t K;
  uint32_t H;
  uint32_t D;
  uint32_t flags;
  uint32_t write_flags;
  float    scale;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AfmEdgeAttnParamsGpu) == 48u, "AfmEdgeAttnParamsGpu size");

struct alignas(16) AfmEdgeReduceParamsGpu {
  uint32_t B;
  uint32_t N_q;
  uint32_t N_k;
  uint32_t K;
  uint32_t C;
  uint32_t reduce_op;
  uint32_t flags;
  uint32_t write_flags;
};
static_assert(sizeof(AfmEdgeReduceParamsGpu) == 32u, "AfmEdgeReduceParamsGpu size");

struct alignas(16) AfmEdgeInvParamsGpu {
  uint32_t B;
  uint32_t N_q;
  uint32_t N_k;
  uint32_t K;
  uint32_t flags;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AfmEdgeInvParamsGpu) == 32u, "AfmEdgeInvParamsGpu size");

/* ------------------------------------------------------------------------- */
/* Self-contained per-device shader/PSO cache (own std::shared_mutex)        */
/* ------------------------------------------------------------------------- */
struct MpnnSparseDeviceCache {
  id<MTLDevice> dev = nil;
  id<MTLBuffer> dummy_zero = nil;
  id<MTLLibrary> mpnn_lib = nil;
  NSString* mpnn_key = nil;
  std::string mpnn_kdir;
  bool mpnn_attempted = false;
  id<MTLLibrary> edge_lib = nil;
  NSString* edge_key = nil;
  std::string edge_kdir;
  bool edge_attempted = false;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
};

struct MpnnSparseRuntimeState {
  std::shared_mutex mu;
  std::unordered_map<uint64_t, MpnnSparseDeviceCache> devices;
};

MpnnSparseRuntimeState& ms_state() {
  static MpnnSparseRuntimeState* s = new MpnnSparseRuntimeState();
  return *s;
}

thread_local std::string g_last_mpnn_sparse_error;

void ms_clear_error() {
  g_last_mpnn_sparse_error.clear();
}

void ms_set_error(const std::string& msg) {
  g_last_mpnn_sparse_error = msg;
}

void ms_set_error_ns(const char* prefix, NSString* msg) {
  if (msg != nil && msg.UTF8String != nullptr) {
    ms_set_error(std::string(prefix) + ": " + msg.UTF8String);
  } else {
    ms_set_error(prefix);
  }
}

uint64_t ms_device_key(id<MTLDevice> dev) {
  if ([dev respondsToSelector:@selector(registryID)]) {
    return static_cast<uint64_t>(dev.registryID);
  }
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge const void*)dev));
}

NSString* ms_sha256_hex(NSString* s) {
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

std::string ms_resolve_kernels_dir() {
  const char* env_dir = std::getenv("AFM_METAL_KERNELS_DIR");
  if (env_dir != nullptr && env_dir[0] != '\0') {
    return std::string(env_dir);
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_mpnn_sparse_last_error_v1), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    const size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) {
      return p.substr(0, slash) + "/kernels";
    }
  }
  return std::string();
}

MpnnSparseDeviceCache& ms_get_device_cache_locked(id<MTLDevice> dev) {
  const uint64_t key = ms_device_key(dev);
  MpnnSparseDeviceCache& c = ms_state().devices[key];
  if (c.dev != dev) {
    c = MpnnSparseDeviceCache{};
    c.dev = dev;
  }
  return c;
}

id<MTLBuffer> ms_get_dummy_zero_buf(id<MTLDevice> dev) {
  const uint64_t key = ms_device_key(dev);
  {
    std::shared_lock<std::shared_mutex> rl(ms_state().mu);
    auto it = ms_state().devices.find(key);
    if (it != ms_state().devices.end() && it->second.dev == dev &&
        it->second.dummy_zero != nil) {
      return it->second.dummy_zero;
    }
  }
  std::unique_lock<std::shared_mutex> wl(ms_state().mu);
  MpnnSparseDeviceCache& c = ms_get_device_cache_locked(dev);
  if (c.dummy_zero == nil) {
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (buf != nil) {
      std::memset(buf.contents, 0, 256);
      c.dummy_zero = buf;
    }
  }
  return c.dummy_zero;
}

id<MTLLibrary> ms_load_kernel_file(
    id<MTLDevice> dev,
    const std::string& kdir,
    const char* filename,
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
        dev, src, /*major=*/3u, /*minor=*/1u, /*safe_math=*/true, nil, out_err);
    if (lib != nil && out_key != nullptr) {
      *out_key = ms_sha256_hex(src);
    }
    return lib;
  }
}

id<MTLComputePipelineState> ms_get_pso(
    id<MTLDevice> dev,
    bool is_mpnn,
    const std::string& fn_name) {
  const std::string kdir = ms_resolve_kernels_dir();
  const std::string map_key = std::string(is_mpnn ? "mpnn:" : "edge:") + kdir + ":" + fn_name;
  const uint64_t dkey = ms_device_key(dev);

  {
    std::shared_lock<std::shared_mutex> rl(ms_state().mu);
    auto dit = ms_state().devices.find(dkey);
    if (dit != ms_state().devices.end() && dit->second.dev == dev) {
      auto pit = dit->second.psos.find(map_key);
      if (pit != dit->second.psos.end()) return pit->second;
    }
  }

  id<MTLLibrary> lib = nil;
  NSString* key = nil;
  NSString* load_err = nil;
  {
    std::unique_lock<std::shared_mutex> wl(ms_state().mu);
    MpnnSparseDeviceCache& c = ms_get_device_cache_locked(dev);
    auto pit = c.psos.find(map_key);
    if (pit != c.psos.end()) return pit->second;
    if (is_mpnn) {
      if (!c.mpnn_attempted || c.mpnn_kdir != kdir) {
        c.mpnn_attempted = true;
        c.mpnn_kdir = kdir;
        c.mpnn_lib = ms_load_kernel_file(
            dev, kdir, "afm_mpnn_full.metal", &c.mpnn_key, &load_err);
      }
      lib = c.mpnn_lib;
      key = c.mpnn_key;
    } else {
      if (!c.edge_attempted || c.edge_kdir != kdir) {
        c.edge_attempted = true;
        c.edge_kdir = kdir;
        c.edge_lib = ms_load_kernel_file(
            dev, kdir, "afm_sparse_edge.metal", &c.edge_key, &load_err);
      }
      lib = c.edge_lib;
      key = c.edge_key;
    }
  }
  if (lib == nil) {
    ms_set_error_ns(
        is_mpnn ? "Failed to compile afm_mpnn_full.metal"
                : "Failed to compile afm_sparse_edge.metal",
        load_err);
    return nil;
  }

  NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSString* pso_err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lib, ns_name, (key != nil) ? key : @"", &pso_err);
  if (pso == nil) {
    ms_set_error_ns(("Failed to create PSO " + fn_name).c_str(), pso_err);
    return nil;
  }

  std::unique_lock<std::shared_mutex> wl(ms_state().mu);
  MpnnSparseDeviceCache& c = ms_get_device_cache_locked(dev);
  auto [it, inserted] = c.psos.emplace(map_key, pso);
  return inserted ? pso : it->second;
}

/* ------------------------------------------------------------------------- */
/* Overflow-safe arithmetic & span validation helpers                        */
/* ------------------------------------------------------------------------- */
bool ms_mul(uint64_t a, uint64_t b, uint64_t& out) {
  if (a == 0u || b == 0u) {
    out = 0u;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}

bool ms_mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) {
  uint64_t ab = 0u;
  return ms_mul(a, b, ab) && ms_mul(ab, c, out);
}

bool ms_mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t& out) {
  uint64_t abc = 0u;
  return ms_mul3(a, b, c, abc) && ms_mul(abc, d, out);
}

bool ms_add(uint64_t a, uint64_t b, uint64_t& out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool ms_align256(uint64_t n, uint64_t& out) {
  const uint64_t rem = n & (kMsWorkspaceAlign - 1u);
  if (rem == 0u) {
    out = n;
    return true;
  }
  return ms_add(n, kMsWorkspaceAlign - rem, out);
}

bool ms_bump(uint64_t& cur, uint64_t bytes, uint64_t& off_out) {
  uint64_t aln = 0u;
  uint64_t next = 0u;
  if (!ms_align256(bytes, aln) || !ms_add(cur, aln, next)) return false;
  off_out = cur;
  cur = next;
  return true;
}

AfmMetalSpanV1 ms_empty_span() {
  return AfmMetalSpanV1{nullptr, 0u, 0u};
}

AfmMetalSpanV1 ms_slice(const AfmMetalSpanV1& arena, uint64_t rel_off, uint64_t bytes) {
  return AfmMetalSpanV1{arena.buffer, arena.offset + rel_off, bytes};
}

bool ms_spans_overlap(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
  if (a.buffer == nullptr || b.buffer == nullptr || a.buffer != b.buffer ||
      a.bytes == 0u || b.bytes == 0u) {
    return false;
  }
  if (a.offset < b.offset) return a.bytes > (b.offset - a.offset);
  if (b.offset < a.offset) return b.bytes > (a.offset - b.offset);
  return true;
}

bool ms_valid_span(
    const AfmMetalSpanV1& s,
    uint64_t need_bytes,
    uint64_t align_bytes,
    const char* name) {
  if (s.buffer == nullptr) {
    ms_set_error(std::string("NULL Metal buffer for ") + name);
    return false;
  }
  if (align_bytes > 1u && (s.offset % align_bytes) != 0u) {
    ms_set_error(std::string("Unaligned offset for ") + name);
    return false;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (s.offset > buf_len || s.bytes > buf_len - s.offset) {
    ms_set_error(std::string("Span exceeds MTLBuffer length for ") + name);
    return false;
  }
  if (s.bytes < need_bytes) {
    ms_set_error(std::string("Span too small for ") + name);
    return false;
  }
  return true;
}

bool ms_valid_opt_span(
    const AfmMetalSpanV1& s,
    bool required,
    uint64_t need_bytes,
    uint64_t align_bytes,
    const char* name) {
  if (!required && s.buffer == nullptr) return true;
  return ms_valid_span(s, need_bytes, align_bytes, name);
}

AfmMetalStatusV1 ms_resolve_dev_enc(
    void* mtl_device,
    void* mtl_encoder,
    id<MTLDevice> __strong & dev_out,
    id<MTLComputeCommandEncoder> __strong & enc_out) {
  if (mtl_encoder == nullptr) {
    ms_set_error("NULL mtl_encoder");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  enc_out = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder;
  id<MTLDevice> enc_dev = enc_out.device;
  if (enc_dev == nil) {
    ms_set_error("Encoder has nil MTLDevice");
    return AFM_METAL_ERR_NO_DEVICE;
  }
  if (mtl_device != nullptr) {
    id<MTLDevice> arg_dev = (__bridge id<MTLDevice>)mtl_device;
    if (ms_device_key(arg_dev) != ms_device_key(enc_dev)) {
      ms_set_error("mtl_device does not match mtl_encoder.device");
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }
  dev_out = enc_dev;
  return AFM_METAL_OK;
}

AfmMetalStatusV1 ms_acquire_arena(
    const AfmMetalSpanV1& ws,
    uint64_t need_bytes,
    AfmMetalSpanV1& out_arena) {
  if (need_bytes == 0u) {
    out_arena = ms_empty_span();
    return AFM_METAL_OK;
  }
  if (ws.buffer == nullptr) {
    ms_set_error("NULL scratch buffer");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t aligned_off = 0u;
  if (!ms_align256(ws.offset, aligned_off)) {
    ms_set_error("Scratch offset overflow aligning to 256 bytes");
    return AFM_METAL_ERR_ALIGNMENT;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)ws.buffer;
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (ws.offset > buf_len || ws.bytes > buf_len - ws.offset) {
    ms_set_error("Scratch span exceeds MTLBuffer length");
    return AFM_METAL_ERR_ALIGNMENT;
  }
  const uint64_t pad = aligned_off - ws.offset;
  if (pad > ws.bytes || (ws.bytes - pad) < need_bytes) {
    ms_set_error("Scratch span smaller than required bytes");
    return AFM_METAL_ERR_OOM_PREFLIGHT;
  }
  out_arena = AfmMetalSpanV1{ws.buffer, aligned_off, need_bytes};
  return AFM_METAL_OK;
}

void ms_bind(id<MTLComputeCommandEncoder> enc, const AfmMetalSpanV1& s, NSUInteger idx) {
  [enc setBuffer:(__bridge id<MTLBuffer>)s.buffer
          offset:static_cast<NSUInteger>(s.offset)
         atIndex:idx];
}

void ms_bind_or_dummy(
    id<MTLComputeCommandEncoder> enc,
    id<MTLDevice> dev,
    const AfmMetalSpanV1& s,
    NSUInteger idx) {
  if (s.buffer != nullptr) {
    ms_bind(enc, s, idx);
  } else {
    [enc setBuffer:ms_get_dummy_zero_buf(dev) offset:0 atIndex:idx];
  }
}

void ms_dispatch(
    id<MTLComputeCommandEncoder> enc,
    uint64_t groups,
    NSUInteger tpg) {
  if (groups == 0u) return;
  const NSUInteger g = static_cast<NSUInteger>(std::min<uint64_t>(groups, 65535u));
  [enc dispatchThreadgroups:MTLSizeMake(g, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
  maybe_concurrent_barrier(enc);
}

/* ------------------------------------------------------------------------- */
/* MPNN slab offset table (exact mirror of afm_mpnn_api.h / mpnn.py)         */
/* ------------------------------------------------------------------------- */
bool ms_compute_mpnn_slab_offsets(bool is_bf16, AfmMpnnSlabOffGpu& out, uint64_t& slab_bytes_out) {
  const uint64_t mb = is_bf16 ? 2u : 4u;
  uint64_t cur = 256u;
  auto alloc = [&](uint64_t bytes, uint64_t& off) -> bool {
    return ms_bump(cur, bytes, off);
  };
  out = AfmMpnnSlabOffGpu{};
  if (!alloc(AFM_METAL_MPNN_POS_BINS * AFM_METAL_MPNN_NUM_RBF * 4u, out.pos_lut) ||
      !alloc(AFM_METAL_MPNN_EDGE_IN * AFM_METAL_MPNN_C * mb, out.edge_embed_w) ||
      !alloc(AFM_METAL_MPNN_C * 4u, out.norm_edges_w) ||
      !alloc(AFM_METAL_MPNN_C * 4u, out.norm_edges_b) ||
      !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, out.w_e_w) ||
      !alloc(AFM_METAL_MPNN_C * 4u, out.w_e_b) ||
      !alloc(AFM_METAL_MPNN_VOCAB * AFM_METAL_MPNN_C * 4u, out.w_s)) {
    return false;
  }
  for (uint32_t l = 0u; l < AFM_METAL_MPNN_NUM_ENC; ++l) {
    AfmMpnnEncLayerOffGpu& e = out.enc[l];
    if (!alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w1_self_w) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w1_edge_w) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w1_nbr_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.b1) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w2_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.b2) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w3_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.b3) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.norm1_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.norm1_b) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_FF * mb, e.dense_in_w) ||
        !alloc(AFM_METAL_MPNN_FF * 4u, e.dense_in_b) ||
        !alloc(AFM_METAL_MPNN_FF * AFM_METAL_MPNN_C * mb, e.dense_out_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.dense_out_b) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.norm2_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.norm2_b) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w11_self_w) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w11_edge_w) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w11_nbr_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.b11) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w12_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.b12) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, e.w13_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.b13) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.norm3_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, e.norm3_b)) {
      return false;
    }
  }
  for (uint32_t l = 0u; l < AFM_METAL_MPNN_NUM_DEC; ++l) {
    AfmMpnnDecLayerOffGpu& d = out.dec[l];
    if (!alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, d.w1_vi_w) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, d.w1_e_w) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, d.w1_vj_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.b1) ||
        !alloc(AFM_METAL_MPNN_LS_ROWS * AFM_METAL_MPNN_C * mb, d.l_s) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, d.w2_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.b2) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_C * mb, d.w3_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.b3) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.norm1_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.norm1_b) ||
        !alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_FF * mb, d.dense_in_w) ||
        !alloc(AFM_METAL_MPNN_FF * 4u, d.dense_in_b) ||
        !alloc(AFM_METAL_MPNN_FF * AFM_METAL_MPNN_C * mb, d.dense_out_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.dense_out_b) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.norm2_w) ||
        !alloc(AFM_METAL_MPNN_C * 4u, d.norm2_b)) {
      return false;
    }
  }
  if (!alloc(AFM_METAL_MPNN_C * AFM_METAL_MPNN_VOCAB * mb, out.w_out_w) ||
      !alloc(AFM_METAL_MPNN_VOCAB * 4u, out.w_out_b)) {
    return false;
  }
  slab_bytes_out = cur;
  return true;
}

struct MpnnScratchPlan {
  uint32_t G = 0u;
  bool is_bf16 = false;
  uint64_t slab_bytes = 0u;
  AfmMpnnSlabOffGpu slab_off{};
  uint64_t p_self_off = 0u, p_self_bytes = 0u;
  uint64_t p_nbr_off = 0u, p_nbr_bytes = 0u;
  uint64_t enc_scratch_bytes = 0u;
  uint64_t pe_off = 0u, pe_bytes = 0u;
  uint64_t pv0_off = 0u, pv0_bytes = 0u;
  uint64_t pv_off = 0u, pv_bytes = 0u;
  uint64_t rank_off = 0u, rank_bytes = 0u;
  uint64_t scur_off = 0u, scur_bytes = 0u;
  uint64_t dec_scratch_bytes = 0u;
  uint64_t total_scratch_bytes = 0u;
};

bool ms_plan_mpnn(const AfmMetalMpnnDescV1* desc, MpnnScratchPlan& pl) {
  pl = MpnnScratchPlan{};
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalMpnnDescV1) ||
      desc->version != AFM_METAL_VERSION ||
      desc->reserved0 != 0u ||
      (desc->flags & ~AFM_METAL_MPNN_FULL_FLAG_VALID_MASK) != 0u) {
    ms_set_error("Invalid AfmMetalMpnnDescV1 header/flags");
    return false;
  }
  if (desc->B == 0u || desc->B > AFM_METAL_MPNN_MAX_BATCH ||
      desc->L == 0u || desc->L > AFM_METAL_MPNN_MAX_L ||
      desc->K == 0u || desc->K > AFM_METAL_MPNN_MAX_K ||
      desc->K > desc->L ||
      desc->C != AFM_METAL_MPNN_C ||
      desc->num_enc != AFM_METAL_MPNN_NUM_ENC ||
      desc->num_dec != AFM_METAL_MPNN_NUM_DEC ||
      desc->num_rbf != AFM_METAL_MPNN_NUM_RBF ||
      desc->vocab != AFM_METAL_MPNN_VOCAB ||
      desc->sample_mode > AFM_METAL_MPNN_SAMPLE_JAX_GUMBEL ||
      !std::isfinite(desc->scale) || !std::isfinite(desc->eps)) {
    ms_set_error("Invalid MPNN geometry or hyperparameters");
    return false;
  }
  const bool tie_groups = (desc->flags & AFM_METAL_MPNN_FLAG_TIE_GROUPS) != 0u;
  if (tie_groups && (desc->num_groups == 0u || desc->num_groups > desc->L)) {
    ms_set_error("Invalid num_groups for TIE_GROUPS");
    return false;
  }
  pl.G = ((desc->flags & AFM_METAL_MPNN_FLAG_SHARED_GRAPH) != 0u) ? 1u : desc->B;
  pl.is_bf16 = (desc->flags & AFM_METAL_MPNN_FLAG_FAST_BF16) != 0u;
  if (!ms_compute_mpnn_slab_offsets(pl.is_bf16, pl.slab_off, pl.slab_bytes)) {
    ms_set_error("MPNN slab offset overflow");
    return false;
  }

  // Stage 2 scratch: p_self[G, L, 128] + p_nbr[G, L, 128] FP32
  uint64_t enc_cur = 0u;
  if (!ms_mul3(pl.G, desc->L, AFM_METAL_MPNN_C * 4u, pl.p_self_bytes) ||
      !ms_bump(enc_cur, pl.p_self_bytes, pl.p_self_off) ||
      !ms_bump(enc_cur, pl.p_self_bytes, pl.p_nbr_off)) {
    ms_set_error("MPNN encoder scratch overflow");
    return false;
  }
  pl.p_nbr_bytes = pl.p_self_bytes;
  pl.enc_scratch_bytes = enc_cur;

  // Stage 3 scratch: P_e[3,G,L,K,128], P_v0[3,G,L,128], p_v[2,B,L,128], rank[B,L], s_cur[B,L]
  uint64_t dec_cur = 0u;
  if (!ms_mul4(3u * uint64_t(pl.G), desc->L, desc->K, AFM_METAL_MPNN_C * 4u, pl.pe_bytes) ||
      !ms_mul3(3u * uint64_t(pl.G), desc->L, AFM_METAL_MPNN_C * 4u, pl.pv0_bytes) ||
      !ms_mul3(2u * uint64_t(desc->B), desc->L, AFM_METAL_MPNN_C * 4u, pl.pv_bytes) ||
      !ms_mul3(desc->B, desc->L, 4u, pl.rank_bytes) ||
      !ms_bump(dec_cur, pl.pe_bytes, pl.pe_off) ||
      !ms_bump(dec_cur, pl.pv0_bytes, pl.pv0_off) ||
      !ms_bump(dec_cur, pl.pv_bytes, pl.pv_off) ||
      !ms_bump(dec_cur, pl.rank_bytes, pl.rank_off) ||
      !ms_bump(dec_cur, pl.rank_bytes, pl.scur_off)) {
    ms_set_error("MPNN decoder scratch overflow");
    return false;
  }
  pl.scur_bytes = pl.rank_bytes;
  pl.dec_scratch_bytes = dec_cur;
  pl.total_scratch_bytes = std::max(pl.enc_scratch_bytes, pl.dec_scratch_bytes);
  return true;
}

bool ms_validate_mpnn_slab_header(const AfmMetalSpanV1& slab, const MpnnScratchPlan& pl) {
  if (!ms_valid_span(slab, pl.slab_bytes, 256u, "slab")) return false;
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)slab.buffer;
  // Only inspect CPU-mapped headers when storageMode is not Private.
  if (buf.storageMode != MTLStorageModePrivate && buf.contents != nullptr) {
    const uint8_t* ptr = static_cast<const uint8_t*>(buf.contents) + slab.offset;
    uint32_t hdr[10]{};
    std::memcpy(hdr, ptr, sizeof(hdr));
    const uint32_t want_bf16 = pl.is_bf16 ? 1u : 0u;
    if (hdr[0] != AFM_METAL_MPNN_SLAB_MAGIC0 ||
        hdr[1] != AFM_METAL_MPNN_SLAB_MAGIC1 ||
        hdr[2] != AFM_METAL_VERSION ||
        hdr[3] != want_bf16 ||
        hdr[4] != AFM_METAL_MPNN_C ||
        hdr[5] != AFM_METAL_MPNN_NUM_ENC ||
        hdr[6] != AFM_METAL_MPNN_NUM_DEC ||
        hdr[7] != AFM_METAL_MPNN_NUM_RBF ||
        hdr[8] != AFM_METAL_MPNN_VOCAB) {
      ms_set_error("MPNN slab header magic/version/precision mismatch");
      return false;
    }
  }
  return true;
}

AfmMetalStatusV1 ms_encode_mpnn_stages12(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc,
    const AfmMetalMpnnDescV1* desc,
    const MpnnScratchPlan& pl,
    const AfmMetalSpanV1& arena) {
  const uint64_t act_eb = pl.is_bf16 ? 2u : 4u;
  uint64_t hv_bytes = 0u, he_bytes = 0u, eidx_bytes = 0u, mask_bytes = 0u, x_bytes = 0u;
  if (!ms_mul3(pl.G, desc->L, AFM_METAL_MPNN_C * act_eb, hv_bytes) ||
      !ms_mul4(pl.G, desc->L, desc->K, AFM_METAL_MPNN_C * act_eb, he_bytes) ||
      !ms_mul3(pl.G, desc->L, desc->K * 4u, eidx_bytes) ||
      !ms_mul3(pl.G, desc->L, 4u, mask_bytes) ||
      !ms_mul3(pl.G, desc->L, 48u, x_bytes)) {
    ms_set_error("MPNN encode byte-size overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool from_bb = (desc->X_backbone.buffer != nullptr);
  if (!ms_valid_span(desc->mask, mask_bytes, 4u, "mask") ||
      !ms_valid_span(desc->h_V_enc, hv_bytes, 4u, "h_V_enc") ||
      !ms_valid_span(desc->h_E_enc, he_bytes, 4u, "h_E_enc") ||
      !ms_valid_span(desc->E_idx, eidx_bytes, 4u, "E_idx") ||
      !ms_valid_opt_span(desc->X_backbone, from_bb, x_bytes, 4u, "X_backbone") ||
      !ms_valid_opt_span(desc->residue_idx, from_bb, mask_bytes, 4u, "residue_idx") ||
      !ms_valid_opt_span(desc->chain_labels, from_bb, mask_bytes, 4u, "chain_labels")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (ms_spans_overlap(desc->h_V_enc, desc->h_E_enc) ||
      ms_spans_overlap(desc->h_V_enc, desc->E_idx) ||
      ms_spans_overlap(desc->h_E_enc, desc->E_idx) ||
      ms_spans_overlap(desc->h_V_enc, arena) ||
      ms_spans_overlap(desc->h_E_enc, arena) ||
      ms_spans_overlap(desc->E_idx, arena) ||
      ms_spans_overlap(desc->h_V_enc, desc->mask) ||
      ms_spans_overlap(desc->h_E_enc, desc->mask) ||
      ms_spans_overlap(desc->E_idx, desc->mask) ||
      ms_spans_overlap(desc->h_V_enc, desc->slab) ||
      ms_spans_overlap(desc->h_E_enc, desc->slab) ||
      ms_spans_overlap(desc->E_idx, desc->slab) ||
      ms_spans_overlap(arena, desc->slab) ||
      ms_spans_overlap(arena, desc->mask) ||
      (from_bb && (ms_spans_overlap(desc->h_V_enc, desc->X_backbone) ||
                   ms_spans_overlap(desc->h_E_enc, desc->X_backbone) ||
                   ms_spans_overlap(desc->E_idx, desc->X_backbone) ||
                   ms_spans_overlap(desc->h_V_enc, desc->residue_idx) ||
                   ms_spans_overlap(desc->h_E_enc, desc->residue_idx) ||
                   ms_spans_overlap(desc->E_idx, desc->residue_idx) ||
                   ms_spans_overlap(desc->h_V_enc, desc->chain_labels) ||
                   ms_spans_overlap(desc->h_E_enc, desc->chain_labels) ||
                   ms_spans_overlap(desc->E_idx, desc->chain_labels) ||
                   ms_spans_overlap(arena, desc->X_backbone) ||
                   ms_spans_overlap(arena, desc->residue_idx) ||
                   ms_spans_overlap(arena, desc->chain_labels)))) {
    ms_set_error("Unsafe buffer overlap in afm_metal_mpnn_encode_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  AfmMpnnParamsGpu p{};
  p.B = desc->B;
  p.G = pl.G;
  p.L = desc->L;
  p.K = desc->K;
  p.flags = desc->flags;
  p.sample_mode = desc->sample_mode;
  p.num_groups = desc->num_groups;
  p.scale = (desc->scale > 0.0f) ? desc->scale : 30.0f;
  p.eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;

  const uint64_t gl = uint64_t(pl.G) * uint64_t(desc->L);
  const uint64_t glk = gl * uint64_t(desc->K);

  const AfmMetalSpanV1 p_self = ms_slice(arena, pl.p_self_off, pl.p_self_bytes);
  const AfmMetalSpanV1 p_nbr  = ms_slice(arena, pl.p_nbr_off, pl.p_nbr_bytes);

  if (from_bb) {
    id<MTLComputePipelineState> pso_knn = ms_get_pso(dev, true, "afm_mpnn_knn_ca_f32");
    id<MTLComputePipelineState> pso_ef = ms_get_pso(dev, true, "afm_mpnn_edge_features");
    if (pso_knn == nil || pso_ef == nil) return AFM_METAL_ERR_COMPILE;

    // Reuse p_self ([G, L, 128] >= [G, L, K] since K <= 64) for adjusted Ca-Ca D_nbr.
    const AfmMetalSpanV1 d_nbr = p_self;

    [enc setComputePipelineState:pso_knn];
    ms_bind(enc, desc->X_backbone, 0);
    ms_bind(enc, desc->mask, 1);
    ms_bind(enc, desc->E_idx, 2);
    ms_bind(enc, d_nbr, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    ms_dispatch(enc, gl, 128);

    [enc setComputePipelineState:pso_ef];
    ms_bind(enc, desc->slab, 0);
    ms_bind(enc, desc->X_backbone, 1);
    ms_bind(enc, desc->residue_idx, 2);
    ms_bind(enc, desc->chain_labels, 3);
    ms_bind(enc, desc->E_idx, 4);
    ms_bind(enc, desc->h_V_enc, 5);
    ms_bind(enc, desc->h_E_enc, 6);
    [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    ms_bind(enc, desc->mask, 9);
    ms_bind(enc, d_nbr, 10);
    ms_dispatch(enc, glk, 128);
  }

  id<MTLComputePipelineState> pso_proj = ms_get_pso(dev, true, "afm_mpnn_enc_proj_nodes");
  id<MTLComputePipelineState> pso_node = ms_get_pso(dev, true, "afm_mpnn_enc_node_update");
  id<MTLComputePipelineState> pso_edge = ms_get_pso(dev, true, "afm_mpnn_enc_edge_update");
  if (pso_proj == nil || pso_node == nil || pso_edge == nil) return AFM_METAL_ERR_COMPILE;

  for (uint32_t l = 0u; l < AFM_METAL_MPNN_NUM_ENC; ++l) {
    p.layer_idx = l;
    [enc setComputePipelineState:pso_proj];
    ms_bind(enc, desc->slab, 0);
    ms_bind(enc, desc->h_V_enc, 1);
    ms_bind(enc, p_self, 2);
    ms_bind(enc, p_nbr, 3);
    [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    ms_dispatch(enc, gl, 128);

    [enc setComputePipelineState:pso_node];
    ms_bind(enc, desc->slab, 0);
    ms_bind(enc, desc->h_V_enc, 1);
    ms_bind(enc, desc->h_E_enc, 2);
    ms_bind(enc, desc->E_idx, 3);
    ms_bind(enc, desc->mask, 4);
    ms_bind(enc, p_self, 5);
    ms_bind(enc, p_nbr, 6);
    [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    ms_dispatch(enc, gl, 128);

    p.layer_idx = 16u + l;
    [enc setComputePipelineState:pso_proj];
    ms_bind(enc, desc->slab, 0);
    ms_bind(enc, desc->h_V_enc, 1);
    ms_bind(enc, p_self, 2);
    ms_bind(enc, p_nbr, 3);
    [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    ms_dispatch(enc, gl, 128);

    p.layer_idx = l;
    [enc setComputePipelineState:pso_edge];
    ms_bind(enc, desc->slab, 0);
    ms_bind(enc, desc->h_E_enc, 1);
    ms_bind(enc, desc->E_idx, 2);
    ms_bind(enc, p_self, 3);
    ms_bind(enc, p_nbr, 4);
    [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    ms_dispatch(enc, glk, 128);
  }
  return AFM_METAL_OK;
}

AfmMetalStatusV1 ms_decode_mpnn_stage3(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc,
    const AfmMetalMpnnDescV1* desc,
    const MpnnScratchPlan& pl,
    const AfmMetalSpanV1& arena) {
  const uint64_t act_eb = pl.is_bf16 ? 2u : 4u;
  uint64_t hv_bytes = 0u, he_bytes = 0u, eidx_bytes = 0u, mask_bytes = 0u;
  uint64_t bl_f32 = 0u, blv_f32 = 0u, blv_u8 = 0u, l_bytes = 0u, goff_bytes = 0u;
  if (!ms_mul3(pl.G, desc->L, AFM_METAL_MPNN_C * act_eb, hv_bytes) ||
      !ms_mul4(pl.G, desc->L, desc->K, AFM_METAL_MPNN_C * act_eb, he_bytes) ||
      !ms_mul3(pl.G, desc->L, desc->K * 4u, eidx_bytes) ||
      !ms_mul3(pl.G, desc->L, 4u, mask_bytes) ||
      !ms_mul3(desc->B, desc->L, 4u, bl_f32) ||
      !ms_mul3(desc->B, desc->L, AFM_METAL_MPNN_VOCAB * 4u, blv_f32) ||
      !ms_mul3(desc->B, desc->L, AFM_METAL_MPNN_VOCAB, blv_u8) ||
      !ms_mul(desc->L, 4u, l_bytes) ||
      !ms_mul(uint64_t(desc->num_groups) + 1u, 4u, goff_bytes)) {
    ms_set_error("MPNN decode byte-size overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const bool tie_groups = (desc->flags & AFM_METAL_MPNN_FLAG_TIE_GROUPS) != 0u;
  const bool ext_noise  = (desc->flags & AFM_METAL_MPNN_FLAG_EXTERNAL_NOISE) != 0u;
  const bool ret_lp     = (desc->flags & AFM_METAL_MPNN_FLAG_RETURN_LOG_PROBS) != 0u;
  const bool ret_probs  = (desc->flags & AFM_METAL_MPNN_FLAG_RETURN_PROBS) != 0u;
  const bool ret_logits = (desc->flags & AFM_METAL_MPNN_FLAG_RETURN_LOGITS) != 0u;
  const bool has_bias   = (desc->bias.buffer != nullptr);
  const bool has_temp   = (desc->temperature.buffer != nullptr);
  const bool has_omit   = (desc->omit_aa_mask.buffer != nullptr);
  const bool has_gw     = tie_groups && (desc->group_weights.buffer != nullptr);

  if (!ms_valid_span(desc->h_V_enc, hv_bytes, 4u, "h_V_enc") ||
      !ms_valid_span(desc->h_E_enc, he_bytes, 4u, "h_E_enc") ||
      !ms_valid_span(desc->E_idx, eidx_bytes, 4u, "E_idx") ||
      !ms_valid_span(desc->mask, mask_bytes, 4u, "mask") ||
      !ms_valid_span(desc->chain_mask, bl_f32, 4u, "chain_mask") ||
      !ms_valid_span(desc->S_in, bl_f32, 4u, "S_in") ||
      !ms_valid_opt_span(desc->decoding_order, !tie_groups, bl_f32, 4u, "decoding_order") ||
      !ms_valid_opt_span(desc->bias, has_bias, blv_f32, 4u, "bias") ||
      !ms_valid_opt_span(desc->temperature, has_temp, bl_f32, 4u, "temperature") ||
      !ms_valid_opt_span(desc->omit_aa_mask, has_omit, blv_u8, 1u, "omit_aa_mask") ||
      !ms_valid_opt_span(desc->group_offsets, tie_groups, goff_bytes, 4u, "group_offsets") ||
      !ms_valid_opt_span(desc->group_nodes, tie_groups, l_bytes, 4u, "group_nodes") ||
      !ms_valid_opt_span(desc->group_weights, has_gw, l_bytes, 4u, "group_weights") ||
      !ms_valid_opt_span(desc->u_or_gumbel, ext_noise, blv_f32, 4u, "u_or_gumbel") ||
      !ms_valid_span(desc->S_out, bl_f32, 4u, "S_out") ||
      !ms_valid_opt_span(desc->logits_out, ret_logits, blv_f32, 4u, "logits_out") ||
      !ms_valid_opt_span(desc->probs_out, ret_probs, blv_f32, 4u, "probs_out") ||
      !ms_valid_opt_span(desc->log_probs_out, ret_lp, blv_f32, 4u, "log_probs_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  const AfmMetalSpanV1 outs[4] = {
      desc->S_out,
      ret_logits ? desc->logits_out : ms_empty_span(),
      ret_probs ? desc->probs_out : ms_empty_span(),
      ret_lp ? desc->log_probs_out : ms_empty_span()};
  const AfmMetalSpanV1 live_inputs[15] = {
      desc->slab,
      desc->h_V_enc,
      desc->h_E_enc,
      desc->E_idx,
      desc->mask,
      desc->chain_mask,
      desc->S_in,
      tie_groups ? ms_empty_span() : desc->decoding_order,
      tie_groups ? desc->group_offsets : ms_empty_span(),
      tie_groups ? desc->group_nodes : ms_empty_span(),
      has_gw ? desc->group_weights : ms_empty_span(),
      has_bias ? desc->bias : ms_empty_span(),
      has_omit ? desc->omit_aa_mask : ms_empty_span(),
      has_temp ? desc->temperature : ms_empty_span(),
      ext_noise ? desc->u_or_gumbel : ms_empty_span()};
  for (int j = 0; j < 15; ++j) {
    if (ms_spans_overlap(arena, live_inputs[j])) {
      ms_set_error("Scratch overlaps input in MPNN decode");
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (outs[i].buffer == nullptr) continue;
    for (int j = i + 1; j < 4; ++j) {
      if (ms_spans_overlap(outs[i], outs[j])) {
        ms_set_error("Overlapping output spans in MPNN decode");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
    if (ms_spans_overlap(outs[i], arena)) {
      ms_set_error("Output overlaps scratch in MPNN decode");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    for (int j = 0; j < 15; ++j) {
      if (ms_spans_overlap(outs[i], live_inputs[j])) {
        ms_set_error("Output overlaps input in MPNN decode");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
  }

  id<MTLComputePipelineState> pso_pe  = ms_get_pso(dev, true, "afm_mpnn_dec_precomp_pe");
  id<MTLComputePipelineState> pso_pv0 = ms_get_pso(dev, true, "afm_mpnn_dec_precomp_pv0");
  id<MTLComputePipelineState> pso_dec = ms_get_pso(dev, true, "afm_mpnn_dec_autoregressive");
  if (pso_pe == nil || pso_pv0 == nil || pso_dec == nil) return AFM_METAL_ERR_COMPILE;

  const AfmMetalSpanV1 P_e   = ms_slice(arena, pl.pe_off, pl.pe_bytes);
  const AfmMetalSpanV1 P_v0  = ms_slice(arena, pl.pv0_off, pl.pv0_bytes);
  const AfmMetalSpanV1 p_v   = ms_slice(arena, pl.pv_off, pl.pv_bytes);
  const AfmMetalSpanV1 rank  = ms_slice(arena, pl.rank_off, pl.rank_bytes);
  const AfmMetalSpanV1 s_cur = ms_slice(arena, pl.scur_off, pl.scur_bytes);

  AfmMpnnParamsGpu p{};
  p.B = desc->B;
  p.G = pl.G;
  p.L = desc->L;
  p.K = desc->K;
  p.flags = desc->flags |
            (has_bias ? (1u << 16) : 0u) |
            (has_temp ? (1u << 17) : 0u) |
            (has_omit ? (1u << 18) : 0u) |
            (has_gw   ? (1u << 19) : 0u);
  p.sample_mode = desc->sample_mode;
  p.num_groups = desc->num_groups;
  p.scale = (desc->scale > 0.0f) ? desc->scale : 30.0f;
  p.eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  p.seed_lo = static_cast<uint32_t>(desc->seed & 0xFFFFFFFFULL);
  p.seed_hi = static_cast<uint32_t>(desc->seed >> 32u);
  p.off_lo  = static_cast<uint32_t>(desc->rng_offset & 0xFFFFFFFFULL);
  p.off_hi  = static_cast<uint32_t>(desc->rng_offset >> 32u);

  const uint64_t gl = uint64_t(pl.G) * uint64_t(desc->L);
  const uint64_t glk = gl * uint64_t(desc->K);

  [enc setComputePipelineState:pso_pe];
  ms_bind(enc, desc->slab, 0);
  ms_bind(enc, desc->h_E_enc, 1);
  ms_bind(enc, P_e, 2);
  [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:3];
  [enc setBytes:&p length:sizeof(p) atIndex:4];
  ms_dispatch(enc, glk, 128);

  [enc setComputePipelineState:pso_pv0];
  ms_bind(enc, desc->slab, 0);
  ms_bind(enc, desc->h_V_enc, 1);
  ms_bind(enc, P_v0, 2);
  [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:3];
  [enc setBytes:&p length:sizeof(p) atIndex:4];
  ms_dispatch(enc, gl, 128);

  [enc setComputePipelineState:pso_dec];
  ms_bind(enc, desc->slab, 0);
  ms_bind(enc, desc->h_V_enc, 1);
  ms_bind(enc, desc->E_idx, 2);
  ms_bind(enc, desc->mask, 3);
  ms_bind(enc, desc->chain_mask, 4);
  ms_bind(enc, desc->S_in, 5);
  ms_bind_or_dummy(enc, dev, tie_groups ? ms_empty_span() : desc->decoding_order, 6);
  ms_bind_or_dummy(enc, dev, has_bias ? desc->bias : ms_empty_span(), 7);
  ms_bind_or_dummy(enc, dev, has_temp ? desc->temperature : ms_empty_span(), 8);
  ms_bind_or_dummy(enc, dev, has_omit ? desc->omit_aa_mask : ms_empty_span(), 9);
  ms_bind_or_dummy(enc, dev, tie_groups ? desc->group_offsets : ms_empty_span(), 10);
  ms_bind_or_dummy(enc, dev, tie_groups ? desc->group_nodes : ms_empty_span(), 11);
  ms_bind_or_dummy(enc, dev, has_gw ? desc->group_weights : ms_empty_span(), 12);
  ms_bind_or_dummy(enc, dev, ext_noise ? desc->u_or_gumbel : ms_empty_span(), 13);
  ms_bind(enc, P_e, 14);
  ms_bind(enc, P_v0, 15);
  ms_bind(enc, p_v, 16);
  ms_bind(enc, rank, 17);
  ms_bind(enc, s_cur, 18);
  ms_bind(enc, desc->S_out, 19);
  ms_bind_or_dummy(enc, dev, ret_logits ? desc->logits_out : ms_empty_span(), 20);
  ms_bind_or_dummy(enc, dev, ret_probs ? desc->probs_out : ms_empty_span(), 21);
  ms_bind_or_dummy(enc, dev, ret_lp ? desc->log_probs_out : ms_empty_span(), 22);
  [enc setBytes:&pl.slab_off length:sizeof(pl.slab_off) atIndex:23];
  [enc setBytes:&p length:sizeof(p) atIndex:24];
  ms_dispatch(enc, desc->B, 128);
  return AFM_METAL_OK;
}

/* ------------------------------------------------------------------------- */
/* Sparse Edge scratch layout planners & deterministic CSR encoder           */
/* ------------------------------------------------------------------------- */
struct EdgeCsrLayout {
  uint64_t counts_off = 0u, counts_bytes = 0u;
  uint64_t offsets_off = 0u, offsets_bytes = 0u;
  uint64_t cursor_off = 0u, cursor_bytes = 0u;
  uint64_t slots_off = 0u, slots_bytes = 0u;
  uint64_t aux1_off = 0u, aux1_bytes = 0u; // attn_buf or w_sum_buf
  uint64_t aux2_off = 0u, aux2_bytes = 0u; // g_logits_buf or win_buf
  uint64_t total_bytes = 0u;
};

bool ms_plan_edge_attn_bwd_scratch(
    uint32_t B, uint32_t N_q, uint32_t N_k, uint32_t K, uint32_t H,
    EdgeCsrLayout& lay) {
  lay = EdgeCsrLayout{};
  uint64_t cur = 0u;
  if (!ms_mul3(B, uint64_t(N_k) + 1u, 4u, lay.counts_bytes) ||
      !ms_mul3(B, N_k, 4u, lay.cursor_bytes) ||
      !ms_mul4(B, N_q, K, 4u, lay.slots_bytes) ||
      !ms_mul4(uint64_t(B) * N_q, K, H, 4u, lay.aux1_bytes) ||
      !ms_bump(cur, lay.counts_bytes, lay.counts_off) ||
      !ms_bump(cur, lay.counts_bytes, lay.offsets_off) ||
      !ms_bump(cur, lay.cursor_bytes, lay.cursor_off) ||
      !ms_bump(cur, lay.slots_bytes, lay.slots_off) ||
      !ms_bump(cur, lay.aux1_bytes, lay.aux1_off) ||
      !ms_bump(cur, lay.aux1_bytes, lay.aux2_off)) {
    return false;
  }
  lay.offsets_bytes = lay.counts_bytes;
  lay.aux2_bytes = lay.aux1_bytes;
  lay.total_bytes = cur;
  return true;
}

bool ms_plan_edge_reduce_bwd_scratch(
    uint32_t B, uint32_t N_q, uint32_t N_k, uint32_t K, uint32_t C,
    EdgeCsrLayout& lay) {
  lay = EdgeCsrLayout{};
  uint64_t cur = 0u;
  if (!ms_mul3(B, uint64_t(N_k) + 1u, 4u, lay.counts_bytes) ||
      !ms_mul3(B, N_k, 4u, lay.cursor_bytes) ||
      !ms_mul4(B, N_q, K, 4u, lay.slots_bytes) ||
      !ms_mul3(B, N_q, 4u, lay.aux1_bytes) ||
      !ms_mul4(B, N_q, C, 4u, lay.aux2_bytes) ||
      !ms_bump(cur, lay.counts_bytes, lay.counts_off) ||
      !ms_bump(cur, lay.counts_bytes, lay.offsets_off) ||
      !ms_bump(cur, lay.cursor_bytes, lay.cursor_off) ||
      !ms_bump(cur, lay.slots_bytes, lay.slots_off) ||
      !ms_bump(cur, lay.aux1_bytes, lay.aux1_off) ||
      !ms_bump(cur, lay.aux2_bytes, lay.aux2_off)) {
    return false;
  }
  lay.offsets_bytes = lay.counts_bytes;
  lay.total_bytes = cur;
  return true;
}

AfmMetalStatusV1 ms_encode_inverted_csr(
    id<MTLDevice> dev,
    id<MTLComputeCommandEncoder> enc,
    uint32_t B, uint32_t N_q, uint32_t N_k, uint32_t K,
    bool has_mask,
    const AfmMetalSpanV1& nbr_idx,
    const AfmMetalSpanV1& nbr_mask,
    const AfmMetalSpanV1& arena,
    const EdgeCsrLayout& lay) {
  id<MTLComputePipelineState> pso_zero = ms_get_pso(dev, false, "afm_edge_inv_zero_counts");
  id<MTLComputePipelineState> pso_cnt  = ms_get_pso(dev, false, "afm_edge_inv_count");
  id<MTLComputePipelineState> pso_scan = ms_get_pso(dev, false, "afm_edge_inv_prefix_sum");
  id<MTLComputePipelineState> pso_fill = ms_get_pso(dev, false, "afm_edge_inv_fill_slots");
  id<MTLComputePipelineState> pso_sort = ms_get_pso(dev, false, "afm_edge_inv_sort_buckets");
  if (pso_zero == nil || pso_cnt == nil || pso_scan == nil ||
      pso_fill == nil || pso_sort == nil) {
    return AFM_METAL_ERR_COMPILE;
  }

  const AfmMetalSpanV1 counts  = ms_slice(arena, lay.counts_off, lay.counts_bytes);
  const AfmMetalSpanV1 offsets = ms_slice(arena, lay.offsets_off, lay.offsets_bytes);
  const AfmMetalSpanV1 cursor  = ms_slice(arena, lay.cursor_off, lay.cursor_bytes);
  const AfmMetalSpanV1 slots   = ms_slice(arena, lay.slots_off, lay.slots_bytes);

  AfmEdgeInvParamsGpu p{};
  p.B = B;
  p.N_q = N_q;
  p.N_k = N_k;
  p.K = K;
  p.flags = has_mask ? AFM_METAL_EDGE_FLAG_HAS_MASK : 0u;

  const uint64_t total_cnt = uint64_t(B) * (uint64_t(N_k) + 1u);
  const uint64_t total_edges = uint64_t(B) * uint64_t(N_q) * uint64_t(K);
  const uint64_t total_keys = uint64_t(B) * uint64_t(N_k);

  [enc setComputePipelineState:pso_zero];
  ms_bind(enc, counts, 0);
  [enc setBytes:&p length:sizeof(p) atIndex:1];
  ms_dispatch(enc, (total_cnt + 255u) / 256u, 256);

  [enc setComputePipelineState:pso_cnt];
  ms_bind(enc, nbr_idx, 0);
  ms_bind_or_dummy(enc, dev, has_mask ? nbr_mask : ms_empty_span(), 1);
  ms_bind(enc, counts, 2);
  [enc setBytes:&p length:sizeof(p) atIndex:3];
  ms_dispatch(enc, (total_edges + 255u) / 256u, 256);

  [enc setComputePipelineState:pso_scan];
  ms_bind(enc, counts, 0);
  ms_bind(enc, offsets, 1);
  ms_bind(enc, cursor, 2);
  [enc setBytes:&p length:sizeof(p) atIndex:3];
  ms_dispatch(enc, B, 256);

  [enc setComputePipelineState:pso_fill];
  ms_bind(enc, nbr_idx, 0);
  ms_bind_or_dummy(enc, dev, has_mask ? nbr_mask : ms_empty_span(), 1);
  ms_bind(enc, cursor, 2);
  ms_bind(enc, slots, 3);
  [enc setBytes:&p length:sizeof(p) atIndex:4];
  ms_dispatch(enc, (total_edges + 255u) / 256u, 256);

  [enc setComputePipelineState:pso_sort];
  ms_bind(enc, offsets, 0);
  ms_bind(enc, slots, 1);
  [enc setBytes:&p length:sizeof(p) atIndex:2];
  ms_dispatch(enc, total_keys, 32);

  return AFM_METAL_OK;
}

}  /* namespace */

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points                                               */
/* ------------------------------------------------------------------------- */
extern "C" {

AFM_METAL_EXPORT const char* afm_metal_mpnn_sparse_last_error_v1(void) {
  return g_last_mpnn_sparse_error.c_str();
}

AFM_METAL_EXPORT uint64_t afm_metal_mpnn_scratch_bytes_v1(
    const AfmMetalMpnnDescV1* desc) {
  ms_clear_error();
  MpnnScratchPlan pl{};
  if (!ms_plan_mpnn(desc, pl)) return 0u;
  return pl.total_scratch_bytes;
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_mpnn_encode_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalMpnnDescV1* desc) {
  ms_clear_error();
  MpnnScratchPlan pl{};
  if (!ms_plan_mpnn(desc, pl)) return AFM_METAL_ERR_INVALID_ARG;
  if (!ms_validate_mpnn_slab_header(desc->slab, pl)) return AFM_METAL_ERR_INVALID_ARG;

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  AfmMetalSpanV1 arena{};
  const AfmMetalStatusV1 as = ms_acquire_arena(desc->scratch, pl.enc_scratch_bytes, arena);
  if (as != AFM_METAL_OK) return as;

  return ms_encode_mpnn_stages12(dev, enc, desc, pl, arena);
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_mpnn_decode_sample_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalMpnnDescV1* desc) {
  ms_clear_error();
  MpnnScratchPlan pl{};
  if (!ms_plan_mpnn(desc, pl)) return AFM_METAL_ERR_INVALID_ARG;
  if (!ms_validate_mpnn_slab_header(desc->slab, pl)) return AFM_METAL_ERR_INVALID_ARG;

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  AfmMetalSpanV1 arena{};
  const AfmMetalStatusV1 as = ms_acquire_arena(desc->scratch, pl.dec_scratch_bytes, arena);
  if (as != AFM_METAL_OK) return as;

  return ms_decode_mpnn_stage3(dev, enc, desc, pl, arena);
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_mpnn_full_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalMpnnDescV1* desc) {
  ms_clear_error();
  MpnnScratchPlan pl{};
  if (!ms_plan_mpnn(desc, pl)) return AFM_METAL_ERR_INVALID_ARG;
  if (!ms_validate_mpnn_slab_header(desc->slab, pl)) return AFM_METAL_ERR_INVALID_ARG;

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  AfmMetalSpanV1 arena{};
  const AfmMetalStatusV1 as = ms_acquire_arena(desc->scratch, pl.total_scratch_bytes, arena);
  if (as != AFM_METAL_OK) return as;

  const AfmMetalStatusV1 es = ms_encode_mpnn_stages12(dev, enc, desc, pl, arena);
  if (es != AFM_METAL_OK) return es;
  maybe_concurrent_barrier(enc);
  return ms_decode_mpnn_stage3(dev, enc, desc, pl, arena);
}

AFM_METAL_EXPORT uint64_t afm_metal_edge_scratch_bytes_v1(
    const AfmMetalEdgeQueryV1* q) {
  ms_clear_error();
  if (q == nullptr ||
      q->struct_bytes != sizeof(AfmMetalEdgeQueryV1) ||
      q->reserved0 != 0u) {
    ms_set_error("Invalid AfmMetalEdgeQueryV1 header");
    return 0u;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 1);
  if (q->B == 0u || q->N_q == 0u || q->N_k == 0u ||
      uint64_t(q->N_q) > max_i32 || uint64_t(q->N_k) > max_i32 ||
      q->K == 0u || q->K > AFM_METAL_EDGE_MAX_K) {
    ms_set_error("Invalid Sparse Edge query geometry");
    return 0u;
  }
  EdgeCsrLayout lay{};
  switch (q->op_kind) {
    case AFM_METAL_EDGE_OP_KNN:
    case AFM_METAL_EDGE_OP_ATTN_FWD:
    case AFM_METAL_EDGE_OP_REDUCE_FWD:
      return 0u;
    case AFM_METAL_EDGE_OP_ATTN_BWD:
      if (q->H == 0u || q->H > AFM_METAL_EDGE_MAX_H ||
          q->D_or_C == 0u || q->D_or_C > AFM_METAL_EDGE_MAX_D ||
          (q->flags & ~AFM_METAL_EDGE_ATTN_VALID_MASK) != 0u) {
        ms_set_error("Invalid ATTN_BWD query args");
        return 0u;
      }
      if (!ms_plan_edge_attn_bwd_scratch(q->B, q->N_q, q->N_k, q->K, q->H, lay)) {
        ms_set_error("ATTN_BWD scratch size overflow");
        return 0u;
      }
      return lay.total_bytes;
    case AFM_METAL_EDGE_OP_REDUCE_BWD:
      if (q->D_or_C == 0u || q->D_or_C > AFM_METAL_EDGE_MAX_C ||
          (q->flags & ~AFM_METAL_EDGE_REDUCE_VALID_MASK) != 0u) {
        ms_set_error("Invalid REDUCE_BWD query args");
        return 0u;
      }
      if (!ms_plan_edge_reduce_bwd_scratch(q->B, q->N_q, q->N_k, q->K, q->D_or_C, lay)) {
        ms_set_error("REDUCE_BWD scratch size overflow");
        return 0u;
      }
      return lay.total_bytes;
    default:
      ms_set_error("Unknown AfmMetalEdgeOpKindV1");
      return 0u;
  }
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_knn_build_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalEdgeKnnDescV1* desc) {
  ms_clear_error();
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalEdgeKnnDescV1) ||
      desc->reserved0 != 0u ||
      (desc->flags & ~AFM_METAL_EDGE_KNN_VALID_MASK) != 0u) {
    ms_set_error("Invalid AfmMetalEdgeKnnDescV1 header/flags");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 1);
  if (desc->B == 0u || desc->N_q == 0u || desc->N_k == 0u ||
      uint64_t(desc->N_q) > max_i32 || uint64_t(desc->N_k) > max_i32 ||
      desc->K == 0u || desc->K > AFM_METAL_EDGE_MAX_K ||
      desc->num_rbf > AFM_METAL_EDGE_MAX_RBF ||
      !std::isfinite(desc->rbf_min) || !std::isfinite(desc->rbf_max) ||
      !std::isfinite(desc->rbf_sigma) || !std::isfinite(desc->eps) ||
      desc->eps < 0.0f) {
    ms_set_error("Invalid kNN geometry or float params");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool do_rbf  = ((desc->flags & AFM_METAL_EDGE_KNN_COMPUTE_RBF) != 0u) && (desc->num_rbf > 0u);
  const bool do_unit = ((desc->flags & AFM_METAL_EDGE_KNN_COMPUTE_UNIT) != 0u);

  uint64_t cq_b = 0u, ck_b = 0u, mq_b = 0u, mk_b = 0u, edge_b = 0u, rbf_b = 0u, unit_b = 0u;
  if (!ms_mul3(desc->B, desc->N_q, 12u, cq_b) ||
      !ms_mul3(desc->B, desc->N_k, 12u, ck_b) ||
      !ms_mul3(desc->B, desc->N_q, 4u, mq_b) ||
      !ms_mul3(desc->B, desc->N_k, 4u, mk_b) ||
      !ms_mul4(desc->B, desc->N_q, desc->K, 4u, edge_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_q, desc->K, desc->num_rbf, 4u, rbf_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_q, desc->K, 3u, 4u, unit_b)) {
    ms_set_error("kNN buffer size overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_mq = (desc->mask_q.buffer != nullptr);
  const bool has_mk = (desc->mask_k.buffer != nullptr);
  if (!ms_valid_span(desc->coords_q, cq_b, 4u, "coords_q") ||
      !ms_valid_span(desc->coords_k, ck_b, 4u, "coords_k") ||
      !ms_valid_opt_span(desc->mask_q, has_mq, mq_b, 4u, "mask_q") ||
      !ms_valid_opt_span(desc->mask_k, has_mk, mk_b, 4u, "mask_k") ||
      !ms_valid_span(desc->nbr_idx, edge_b, 4u, "nbr_idx") ||
      !ms_valid_span(desc->nbr_dist, edge_b, 4u, "nbr_dist") ||
      !ms_valid_span(desc->nbr_mask, edge_b, 4u, "nbr_mask") ||
      !ms_valid_opt_span(desc->rbf_out, do_rbf, rbf_b, 4u, "rbf_out") ||
      !ms_valid_opt_span(desc->unit_vec_out, do_unit, unit_b, 4u, "unit_vec_out")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  const AfmMetalSpanV1 outs[5] = {
      desc->nbr_idx, desc->nbr_dist, desc->nbr_mask,
      do_rbf ? desc->rbf_out : ms_empty_span(),
      do_unit ? desc->unit_vec_out : ms_empty_span()};
  for (int i = 0; i < 5; ++i) {
    if (outs[i].buffer == nullptr) continue;
    for (int j = i + 1; j < 5; ++j) {
      if (ms_spans_overlap(outs[i], outs[j])) {
        ms_set_error("Overlapping output buffers in kNN build");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
    if (ms_spans_overlap(outs[i], desc->coords_q) ||
        ms_spans_overlap(outs[i], desc->coords_k) ||
        ms_spans_overlap(outs[i], desc->mask_q) ||
        ms_spans_overlap(outs[i], desc->mask_k)) {
      ms_set_error("Output overlaps input in kNN build");
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  id<MTLComputePipelineState> pso = ms_get_pso(dev, false, "afm_edge_knn_build_f32");
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  AfmEdgeKnnParamsGpu p{};
  p.B = desc->B;
  p.N_q = desc->N_q;
  p.N_k = desc->N_k;
  p.K = desc->K;
  p.num_rbf = desc->num_rbf;
  p.flags = desc->flags;
  p.rbf_min = desc->rbf_min;
  p.rbf_max = desc->rbf_max;
  p.rbf_sigma = desc->rbf_sigma;
  p.eps = desc->eps;
  p.has_mask_q = has_mq ? 1u : 0u;
  p.has_mask_k = has_mk ? 1u : 0u;

  [enc setComputePipelineState:pso];
  ms_bind(enc, desc->coords_q, 0);
  ms_bind(enc, desc->coords_k, 1);
  ms_bind_or_dummy(enc, dev, has_mq ? desc->mask_q : ms_empty_span(), 2);
  ms_bind_or_dummy(enc, dev, has_mk ? desc->mask_k : ms_empty_span(), 3);
  ms_bind(enc, desc->nbr_idx, 4);
  ms_bind(enc, desc->nbr_dist, 5);
  ms_bind(enc, desc->nbr_mask, 6);
  ms_bind_or_dummy(enc, dev, do_rbf ? desc->rbf_out : ms_empty_span(), 7);
  ms_bind_or_dummy(enc, dev, do_unit ? desc->unit_vec_out : ms_empty_span(), 8);
  [enc setBytes:&p length:sizeof(p) atIndex:9];
  ms_dispatch(enc, uint64_t(desc->B) * uint64_t(desc->N_q), 128);
  return AFM_METAL_OK;
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_attn_fwd_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalEdgeAttnFwdDescV1* desc) {
  ms_clear_error();
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalEdgeAttnFwdDescV1) ||
      desc->reserved0 != 0u ||
      (desc->flags & ~AFM_METAL_EDGE_ATTN_VALID_MASK) != 0u) {
    ms_set_error("Invalid AfmMetalEdgeAttnFwdDescV1 header/flags");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 1);
  if (desc->B == 0u || desc->N_q == 0u || desc->N_k == 0u ||
      uint64_t(desc->N_k) > max_i32 ||
      desc->K == 0u || desc->K > AFM_METAL_EDGE_MAX_K ||
      desc->H == 0u || desc->H > AFM_METAL_EDGE_MAX_H ||
      desc->D == 0u || desc->D > AFM_METAL_EDGE_MAX_D ||
      !std::isfinite(desc->scale)) {
    ms_set_error("Invalid edge_attn_fwd geometry or scale");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool is_bf16   = (desc->flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_bias  = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS) != 0u;
  const bool has_mask  = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_MASK) != 0u;
  const bool write_lse = (desc->lse.buffer != nullptr);
  const uint64_t eb = is_bf16 ? 2u : 4u;

  uint64_t q_b = 0u, kv_b = 0u, idx_b = 0u, bias_b = 0u, lse_b = 0u;
  if (!ms_mul4(uint64_t(desc->B) * desc->N_q, desc->H, desc->D, eb, q_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_k, desc->H, desc->D, eb, kv_b) ||
      !ms_mul4(desc->B, desc->N_q, desc->K, 4u, idx_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_q, desc->K, desc->H, eb, bias_b) ||
      !ms_mul4(desc->B, desc->N_q, desc->H, 4u, lse_b)) {
    ms_set_error("edge_attn_fwd buffer size overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!ms_valid_span(desc->q, q_b, eb, "q") ||
      !ms_valid_span(desc->k, kv_b, eb, "k") ||
      !ms_valid_span(desc->v, kv_b, eb, "v") ||
      !ms_valid_span(desc->nbr_idx, idx_b, 4u, "nbr_idx") ||
      !ms_valid_opt_span(desc->edge_bias, has_bias, bias_b, eb, "edge_bias") ||
      !ms_valid_opt_span(desc->nbr_mask, has_mask, idx_b, 4u, "nbr_mask") ||
      !ms_valid_span(desc->out, q_b, eb, "out") ||
      !ms_valid_opt_span(desc->lse, write_lse, lse_b, 4u, "lse")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (ms_spans_overlap(desc->out, desc->q) ||
      ms_spans_overlap(desc->out, desc->k) ||
      ms_spans_overlap(desc->out, desc->v) ||
      ms_spans_overlap(desc->out, desc->nbr_idx) ||
      ms_spans_overlap(desc->out, desc->edge_bias) ||
      ms_spans_overlap(desc->out, desc->nbr_mask) ||
      (write_lse && (ms_spans_overlap(desc->lse, desc->out) ||
                     ms_spans_overlap(desc->lse, desc->q) ||
                     ms_spans_overlap(desc->lse, desc->k) ||
                     ms_spans_overlap(desc->lse, desc->v) ||
                     ms_spans_overlap(desc->lse, desc->nbr_idx) ||
                     (has_bias && ms_spans_overlap(desc->lse, desc->edge_bias)) ||
                     (has_mask && ms_spans_overlap(desc->lse, desc->nbr_mask))))) {
    ms_set_error("Unsafe buffer overlap in afm_metal_edge_attn_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  id<MTLComputePipelineState> pso = ms_get_pso(dev, false, "afm_edge_attn_fwd");
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  AfmEdgeAttnParamsGpu p{};
  p.B = desc->B;
  p.N_q = desc->N_q;
  p.N_k = desc->N_k;
  p.K = desc->K;
  p.H = desc->H;
  p.D = desc->D;
  p.flags = desc->flags;
  p.write_flags = write_lse ? 1u : 0u;
  p.scale = (desc->scale > 0.0f) ? desc->scale : (1.0f / std::sqrt(float(desc->D)));

  [enc setComputePipelineState:pso];
  ms_bind(enc, desc->q, 0);
  ms_bind(enc, desc->k, 1);
  ms_bind(enc, desc->v, 2);
  ms_bind(enc, desc->nbr_idx, 3);
  ms_bind_or_dummy(enc, dev, has_bias ? desc->edge_bias : ms_empty_span(), 4);
  ms_bind_or_dummy(enc, dev, has_mask ? desc->nbr_mask : ms_empty_span(), 5);
  ms_bind(enc, desc->out, 6);
  ms_bind_or_dummy(enc, dev, write_lse ? desc->lse : ms_empty_span(), 7);
  [enc setBytes:&p length:sizeof(p) atIndex:8];
  ms_dispatch(enc, uint64_t(desc->B) * uint64_t(desc->N_q) * uint64_t(desc->H), 32);
  return AFM_METAL_OK;
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_attn_bwd_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalEdgeAttnBwdDescV1* desc) {
  ms_clear_error();
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalEdgeAttnBwdDescV1) ||
      desc->reserved0 != 0u ||
      (desc->flags & ~AFM_METAL_EDGE_ATTN_VALID_MASK) != 0u) {
    ms_set_error("Invalid AfmMetalEdgeAttnBwdDescV1 header/flags");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 1);
  if (desc->B == 0u || desc->N_q == 0u || desc->N_k == 0u ||
      uint64_t(desc->N_k) > max_i32 ||
      desc->K == 0u || desc->K > AFM_METAL_EDGE_MAX_K ||
      desc->H == 0u || desc->H > AFM_METAL_EDGE_MAX_H ||
      desc->D == 0u || desc->D > AFM_METAL_EDGE_MAX_D ||
      !std::isfinite(desc->scale)) {
    ms_set_error("Invalid edge_attn_bwd geometry or scale");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool is_bf16  = (desc->flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_bias = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_MASK) != 0u;
  const bool has_lse  = (desc->lse.buffer != nullptr);
  const bool write_dq = (desc->d_q.buffer != nullptr);
  const bool write_dk = (desc->d_k.buffer != nullptr);
  const bool write_dv = (desc->d_v.buffer != nullptr);
  const bool write_db = has_bias && (desc->d_edge_bias.buffer != nullptr);
  const bool write_kv = write_dk || write_dv;
  if (!has_bias && desc->d_edge_bias.buffer != nullptr) {
    ms_set_error("d_edge_bias must be NULL when HAS_EDGE_BIAS is clear");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const uint64_t eb = is_bf16 ? 2u : 4u;
  uint64_t q_b = 0u, kv_b = 0u, idx_b = 0u, bias_b = 0u, lse_b = 0u;
  if (!ms_mul4(uint64_t(desc->B) * desc->N_q, desc->H, desc->D, eb, q_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_k, desc->H, desc->D, eb, kv_b) ||
      !ms_mul4(desc->B, desc->N_q, desc->K, 4u, idx_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_q, desc->K, desc->H, eb, bias_b) ||
      !ms_mul4(desc->B, desc->N_q, desc->H, 4u, lse_b)) {
    ms_set_error("edge_attn_bwd buffer size overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!ms_valid_span(desc->d_out, q_b, eb, "d_out") ||
      !ms_valid_span(desc->q, q_b, eb, "q") ||
      !ms_valid_span(desc->k, kv_b, eb, "k") ||
      !ms_valid_span(desc->v, kv_b, eb, "v") ||
      !ms_valid_span(desc->nbr_idx, idx_b, 4u, "nbr_idx") ||
      !ms_valid_opt_span(desc->edge_bias, has_bias, bias_b, eb, "edge_bias") ||
      !ms_valid_opt_span(desc->nbr_mask, has_mask, idx_b, 4u, "nbr_mask") ||
      !ms_valid_opt_span(desc->lse, has_lse, lse_b, 4u, "lse") ||
      !ms_valid_opt_span(desc->d_q, write_dq, q_b, eb, "d_q") ||
      !ms_valid_opt_span(desc->d_k, write_dk, kv_b, eb, "d_k") ||
      !ms_valid_opt_span(desc->d_v, write_dv, kv_b, eb, "d_v") ||
      !ms_valid_opt_span(desc->d_edge_bias, write_db, bias_b, eb, "d_edge_bias")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (!write_dq && !write_dk && !write_dv && !write_db) return AFM_METAL_OK;

  EdgeCsrLayout lay{};
  if (write_kv && !ms_plan_edge_attn_bwd_scratch(desc->B, desc->N_q, desc->N_k, desc->K, desc->H, lay)) {
    ms_set_error("edge_attn_bwd scratch overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  AfmMetalSpanV1 arena{};
  const AfmMetalStatusV1 as = ms_acquire_arena(desc->scratch, write_kv ? lay.total_bytes : 0u, arena);
  if (as != AFM_METAL_OK) return as;

  const AfmMetalSpanV1 outs[4] = {
      write_dq ? desc->d_q : ms_empty_span(),
      write_dk ? desc->d_k : ms_empty_span(),
      write_dv ? desc->d_v : ms_empty_span(),
      write_db ? desc->d_edge_bias : ms_empty_span()};
  const AfmMetalSpanV1 live_in[8] = {
      desc->d_out,
      desc->q,
      desc->k,
      desc->v,
      desc->nbr_idx,
      has_bias ? desc->edge_bias : ms_empty_span(),
      has_mask ? desc->nbr_mask : ms_empty_span(),
      has_lse ? desc->lse : ms_empty_span()};
  for (int j = 0; j < 8; ++j) {
    if (ms_spans_overlap(arena, live_in[j])) {
      ms_set_error("Scratch overlaps input in edge_attn_bwd");
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (outs[i].buffer == nullptr) continue;
    for (int j = i + 1; j < 4; ++j) {
      if (ms_spans_overlap(outs[i], outs[j])) {
        ms_set_error("Overlapping output spans in edge_attn_bwd");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
    if (ms_spans_overlap(outs[i], arena)) {
      ms_set_error("Output overlaps scratch in edge_attn_bwd");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    for (int j = 0; j < 8; ++j) {
      if (ms_spans_overlap(outs[i], live_in[j])) {
        ms_set_error("Output overlaps input in edge_attn_bwd");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
  }

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  AfmEdgeAttnParamsGpu p{};
  p.B = desc->B;
  p.N_q = desc->N_q;
  p.N_k = desc->N_k;
  p.K = desc->K;
  p.H = desc->H;
  p.D = desc->D;
  p.flags = desc->flags;
  p.write_flags = (write_dq ? 1u : 0u) |
                  (write_dk ? 2u : 0u) |
                  (write_dv ? 4u : 0u) |
                  (write_db ? 8u : 0u) |
                  (has_lse  ? 16u : 0u);
  p.scale = (desc->scale > 0.0f) ? desc->scale : (1.0f / std::sqrt(float(desc->D)));

  const AfmMetalSpanV1 attn_buf = write_kv ? ms_slice(arena, lay.aux1_off, lay.aux1_bytes) : ms_empty_span();
  const AfmMetalSpanV1 gl_buf   = write_kv ? ms_slice(arena, lay.aux2_off, lay.aux2_bytes) : ms_empty_span();

  id<MTLComputePipelineState> pso_prep = ms_get_pso(dev, false, "afm_edge_attn_bwd_prep");
  if (pso_prep == nil) return AFM_METAL_ERR_COMPILE;

  [enc setComputePipelineState:pso_prep];
  ms_bind(enc, desc->d_out, 0);
  ms_bind(enc, desc->q, 1);
  ms_bind(enc, desc->k, 2);
  ms_bind(enc, desc->v, 3);
  ms_bind(enc, desc->nbr_idx, 4);
  ms_bind_or_dummy(enc, dev, has_bias ? desc->edge_bias : ms_empty_span(), 5);
  ms_bind_or_dummy(enc, dev, has_mask ? desc->nbr_mask : ms_empty_span(), 6);
  ms_bind_or_dummy(enc, dev, has_lse ? desc->lse : ms_empty_span(), 7);
  ms_bind_or_dummy(enc, dev, write_dq ? desc->d_q : ms_empty_span(), 8);
  ms_bind_or_dummy(enc, dev, write_db ? desc->d_edge_bias : ms_empty_span(), 9);
  ms_bind_or_dummy(enc, dev, attn_buf, 10);
  ms_bind_or_dummy(enc, dev, gl_buf, 11);
  [enc setBytes:&p length:sizeof(p) atIndex:12];
  ms_dispatch(enc, uint64_t(desc->B) * uint64_t(desc->N_q) * uint64_t(desc->H), 32);

  if (write_kv) {
    const AfmMetalStatusV1 cs = ms_encode_inverted_csr(
        dev, enc, desc->B, desc->N_q, desc->N_k, desc->K,
        has_mask, desc->nbr_idx, desc->nbr_mask, arena, lay);
    if (cs != AFM_METAL_OK) return cs;

    id<MTLComputePipelineState> pso_kv = ms_get_pso(dev, false, "afm_edge_attn_bwd_kv");
    if (pso_kv == nil) return AFM_METAL_ERR_COMPILE;

    const AfmMetalSpanV1 offsets = ms_slice(arena, lay.offsets_off, lay.offsets_bytes);
    const AfmMetalSpanV1 slots   = ms_slice(arena, lay.slots_off, lay.slots_bytes);

    [enc setComputePipelineState:pso_kv];
    ms_bind(enc, desc->d_out, 0);
    ms_bind(enc, desc->q, 1);
    ms_bind(enc, attn_buf, 2);
    ms_bind(enc, gl_buf, 3);
    ms_bind(enc, offsets, 4);
    ms_bind(enc, slots, 5);
    ms_bind_or_dummy(enc, dev, write_dk ? desc->d_k : ms_empty_span(), 6);
    ms_bind_or_dummy(enc, dev, write_dv ? desc->d_v : ms_empty_span(), 7);
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    ms_dispatch(enc, uint64_t(desc->B) * uint64_t(desc->N_k) * uint64_t(desc->H), 32);
  }
  return AFM_METAL_OK;
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_reduce_fwd_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalEdgeReduceFwdDescV1* desc) {
  ms_clear_error();
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalEdgeReduceFwdDescV1) ||
      (desc->flags & ~AFM_METAL_EDGE_REDUCE_VALID_MASK) != 0u ||
      desc->reduce_op > AFM_METAL_EDGE_REDUCE_MAX) {
    ms_set_error("Invalid AfmMetalEdgeReduceFwdDescV1 header/flags");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 1);
  if (desc->B == 0u || desc->N_q == 0u || desc->N_k == 0u ||
      uint64_t(desc->N_k) > max_i32 ||
      desc->K == 0u || desc->K > AFM_METAL_EDGE_MAX_K ||
      desc->C == 0u || desc->C > AFM_METAL_EDGE_MAX_C) {
    ms_set_error("Invalid edge_reduce_fwd geometry");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool is_bf16  = (desc->flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_MASK) != 0u;
  const bool has_edge = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool has_gate = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gate_sig = (desc->flags & AFM_METAL_EDGE_FLAG_GATE_SIGMOID) != 0u;
  if (gate_sig && !has_gate) {
    ms_set_error("GATE_SIGMOID requires HAS_GATE");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool write_am = (desc->argmax_idx.buffer != nullptr);
  if (write_am && desc->reduce_op != AFM_METAL_EDGE_REDUCE_MAX) {
    ms_set_error("argmax_idx must be NULL unless reduce_op is MAX");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const uint64_t eb = is_bf16 ? 2u : 4u;
  uint64_t src_b = 0u, out_b = 0u, am_b = 0u, idx_b = 0u, ec_b = 0u;
  if (!ms_mul3(desc->B, desc->N_k, uint64_t(desc->C) * eb, src_b) ||
      !ms_mul3(desc->B, desc->N_q, uint64_t(desc->C) * eb, out_b) ||
      !ms_mul3(desc->B, desc->N_q, uint64_t(desc->C) * 4u, am_b) ||
      !ms_mul4(desc->B, desc->N_q, desc->K, 4u, idx_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_q, desc->K, desc->C, eb, ec_b)) {
    ms_set_error("edge_reduce_fwd buffer size overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!ms_valid_span(desc->src_nodes, src_b, eb, "src_nodes") ||
      !ms_valid_span(desc->nbr_idx, idx_b, 4u, "nbr_idx") ||
      !ms_valid_opt_span(desc->edge_feat, has_edge, ec_b, eb, "edge_feat") ||
      !ms_valid_opt_span(desc->gate, has_gate, ec_b, eb, "gate") ||
      !ms_valid_opt_span(desc->nbr_mask, has_mask, idx_b, 4u, "nbr_mask") ||
      !ms_valid_span(desc->out, out_b, eb, "out") ||
      !ms_valid_opt_span(desc->argmax_idx, write_am, am_b, 4u, "argmax_idx")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (ms_spans_overlap(desc->out, desc->src_nodes) ||
      ms_spans_overlap(desc->out, desc->nbr_idx) ||
      ms_spans_overlap(desc->out, desc->edge_feat) ||
      ms_spans_overlap(desc->out, desc->gate) ||
      ms_spans_overlap(desc->out, desc->nbr_mask) ||
      (write_am && (ms_spans_overlap(desc->argmax_idx, desc->out) ||
                    ms_spans_overlap(desc->argmax_idx, desc->src_nodes) ||
                    ms_spans_overlap(desc->argmax_idx, desc->nbr_idx) ||
                    (has_edge && ms_spans_overlap(desc->argmax_idx, desc->edge_feat)) ||
                    (has_gate && ms_spans_overlap(desc->argmax_idx, desc->gate)) ||
                    (has_mask && ms_spans_overlap(desc->argmax_idx, desc->nbr_mask))))) {
    ms_set_error("Unsafe buffer overlap in afm_metal_edge_reduce_fwd_v1");
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  id<MTLComputePipelineState> pso = ms_get_pso(dev, false, "afm_edge_reduce_fwd");
  if (pso == nil) return AFM_METAL_ERR_COMPILE;

  AfmEdgeReduceParamsGpu p{};
  p.B = desc->B;
  p.N_q = desc->N_q;
  p.N_k = desc->N_k;
  p.K = desc->K;
  p.C = desc->C;
  p.reduce_op = desc->reduce_op;
  p.flags = desc->flags;
  p.write_flags = write_am ? 1u : 0u;

  [enc setComputePipelineState:pso];
  ms_bind(enc, desc->src_nodes, 0);
  ms_bind(enc, desc->nbr_idx, 1);
  ms_bind_or_dummy(enc, dev, has_edge ? desc->edge_feat : ms_empty_span(), 2);
  ms_bind_or_dummy(enc, dev, has_gate ? desc->gate : ms_empty_span(), 3);
  ms_bind_or_dummy(enc, dev, has_mask ? desc->nbr_mask : ms_empty_span(), 4);
  ms_bind(enc, desc->out, 5);
  ms_bind_or_dummy(enc, dev, write_am ? desc->argmax_idx : ms_empty_span(), 6);
  [enc setBytes:&p length:sizeof(p) atIndex:7];
  ms_dispatch(enc, uint64_t(desc->B) * uint64_t(desc->N_q), 128);
  return AFM_METAL_OK;
}

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_reduce_bwd_v1(
    void* mtl_device,
    void* mtl_encoder,
    const AfmMetalEdgeReduceBwdDescV1* desc) {
  ms_clear_error();
  if (desc == nullptr ||
      desc->struct_bytes != sizeof(AfmMetalEdgeReduceBwdDescV1) ||
      (desc->flags & ~AFM_METAL_EDGE_REDUCE_VALID_MASK) != 0u ||
      desc->reduce_op > AFM_METAL_EDGE_REDUCE_MAX) {
    ms_set_error("Invalid AfmMetalEdgeReduceBwdDescV1 header/flags");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - 1);
  if (desc->B == 0u || desc->N_q == 0u || desc->N_k == 0u ||
      uint64_t(desc->N_k) > max_i32 ||
      desc->K == 0u || desc->K > AFM_METAL_EDGE_MAX_K ||
      desc->C == 0u || desc->C > AFM_METAL_EDGE_MAX_C) {
    ms_set_error("Invalid edge_reduce_bwd geometry");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool is_bf16  = (desc->flags & AFM_METAL_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_mask = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_MASK) != 0u;
  const bool has_edge = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool has_gate = (desc->flags & AFM_METAL_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gate_sig = (desc->flags & AFM_METAL_EDGE_FLAG_GATE_SIGMOID) != 0u;
  if (gate_sig && !has_gate) {
    ms_set_error("GATE_SIGMOID requires HAS_GATE");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_argmax = (desc->argmax_idx.buffer != nullptr);
  if (has_argmax && desc->reduce_op != AFM_METAL_EDGE_REDUCE_MAX) {
    ms_set_error("argmax_idx must be NULL unless reduce_op is MAX");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!has_edge && desc->d_edge_feat.buffer != nullptr) {
    ms_set_error("d_edge_feat must be NULL when HAS_EDGE_FEAT is clear");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!has_gate && desc->d_gate.buffer != nullptr) {
    ms_set_error("d_gate must be NULL when HAS_GATE is clear");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool write_ds = (desc->d_src_nodes.buffer != nullptr);
  const bool write_de = has_edge && (desc->d_edge_feat.buffer != nullptr);
  const bool write_dg = has_gate && (desc->d_gate.buffer != nullptr);
  const bool need_base = write_dg || (desc->reduce_op == AFM_METAL_EDGE_REDUCE_MAX && !has_argmax);

  const uint64_t eb = is_bf16 ? 2u : 4u;
  uint64_t src_b = 0u, out_b = 0u, am_b = 0u, idx_b = 0u, ec_b = 0u;
  if (!ms_mul3(desc->B, desc->N_k, uint64_t(desc->C) * eb, src_b) ||
      !ms_mul3(desc->B, desc->N_q, uint64_t(desc->C) * eb, out_b) ||
      !ms_mul3(desc->B, desc->N_q, uint64_t(desc->C) * 4u, am_b) ||
      !ms_mul4(desc->B, desc->N_q, desc->K, 4u, idx_b) ||
      !ms_mul4(uint64_t(desc->B) * desc->N_q, desc->K, desc->C, eb, ec_b)) {
    ms_set_error("edge_reduce_bwd buffer size overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!ms_valid_span(desc->d_out, out_b, eb, "d_out") ||
      !ms_valid_opt_span(desc->src_nodes, need_base, src_b, eb, "src_nodes") ||
      !ms_valid_span(desc->nbr_idx, idx_b, 4u, "nbr_idx") ||
      !ms_valid_opt_span(desc->edge_feat, has_edge && need_base, ec_b, eb, "edge_feat") ||
      !ms_valid_opt_span(desc->gate, has_gate, ec_b, eb, "gate") ||
      !ms_valid_opt_span(desc->nbr_mask, has_mask, idx_b, 4u, "nbr_mask") ||
      !ms_valid_opt_span(desc->argmax_idx, has_argmax, am_b, 4u, "argmax_idx") ||
      !ms_valid_opt_span(desc->d_src_nodes, write_ds, src_b, eb, "d_src_nodes") ||
      !ms_valid_opt_span(desc->d_edge_feat, write_de, ec_b, eb, "d_edge_feat") ||
      !ms_valid_opt_span(desc->d_gate, write_dg, ec_b, eb, "d_gate")) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  if (!write_ds && !write_de && !write_dg) return AFM_METAL_OK;

  EdgeCsrLayout lay{};
  if (write_ds && !ms_plan_edge_reduce_bwd_scratch(desc->B, desc->N_q, desc->N_k, desc->K, desc->C, lay)) {
    ms_set_error("edge_reduce_bwd scratch overflow");
    return AFM_METAL_ERR_INVALID_ARG;
  }
  AfmMetalSpanV1 arena{};
  const AfmMetalStatusV1 as = ms_acquire_arena(desc->scratch, write_ds ? lay.total_bytes : 0u, arena);
  if (as != AFM_METAL_OK) return as;

  const AfmMetalSpanV1 outs[3] = {
      write_ds ? desc->d_src_nodes : ms_empty_span(),
      write_de ? desc->d_edge_feat : ms_empty_span(),
      write_dg ? desc->d_gate : ms_empty_span()};
  const AfmMetalSpanV1 live_in[7] = {
      desc->d_out,
      need_base ? desc->src_nodes : ms_empty_span(),
      desc->nbr_idx,
      (has_edge && need_base) ? desc->edge_feat : ms_empty_span(),
      has_gate ? desc->gate : ms_empty_span(),
      has_mask ? desc->nbr_mask : ms_empty_span(),
      has_argmax ? desc->argmax_idx : ms_empty_span()};
  for (int j = 0; j < 7; ++j) {
    if (ms_spans_overlap(arena, live_in[j])) {
      ms_set_error("Scratch overlaps input in edge_reduce_bwd");
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }
  for (int i = 0; i < 3; ++i) {
    if (outs[i].buffer == nullptr) continue;
    for (int j = i + 1; j < 3; ++j) {
      if (ms_spans_overlap(outs[i], outs[j])) {
        ms_set_error("Overlapping output spans in edge_reduce_bwd");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
    if (ms_spans_overlap(outs[i], arena)) {
      ms_set_error("Output overlaps scratch in edge_reduce_bwd");
      return AFM_METAL_ERR_INVALID_ARG;
    }
    for (int j = 0; j < 7; ++j) {
      if (ms_spans_overlap(outs[i], live_in[j])) {
        ms_set_error("Output overlaps input in edge_reduce_bwd");
        return AFM_METAL_ERR_INVALID_ARG;
      }
    }
  }

  id<MTLDevice> dev = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  const AfmMetalStatusV1 ds = ms_resolve_dev_enc(mtl_device, mtl_encoder, dev, enc);
  if (ds != AFM_METAL_OK) return ds;

  AfmEdgeReduceParamsGpu p{};
  p.B = desc->B;
  p.N_q = desc->N_q;
  p.N_k = desc->N_k;
  p.K = desc->K;
  p.C = desc->C;
  p.reduce_op = desc->reduce_op;
  p.flags = desc->flags;
  p.write_flags = (write_ds ? 1u : 0u) |
                  (write_de ? 2u : 0u) |
                  (write_dg ? 4u : 0u) |
                  (has_argmax ? 8u : 0u) |
                  (need_base ? 16u : 0u);

  const bool need_pass1 = write_de || write_dg || (write_ds && desc->reduce_op != AFM_METAL_EDGE_REDUCE_SUM);
  const AfmMetalSpanV1 w_sum_buf = write_ds ? ms_slice(arena, lay.aux1_off, lay.aux1_bytes) : ms_empty_span();
  const AfmMetalSpanV1 win_buf   = write_ds ? ms_slice(arena, lay.aux2_off, lay.aux2_bytes) : ms_empty_span();

  if (need_pass1) {
    id<MTLComputePipelineState> pso_e = ms_get_pso(dev, false, "afm_edge_reduce_bwd_edge");
    if (pso_e == nil) return AFM_METAL_ERR_COMPILE;

    [enc setComputePipelineState:pso_e];
    ms_bind(enc, desc->d_out, 0);
    ms_bind_or_dummy(enc, dev, need_base ? desc->src_nodes : ms_empty_span(), 1);
    ms_bind(enc, desc->nbr_idx, 2);
    ms_bind_or_dummy(enc, dev, (has_edge && need_base) ? desc->edge_feat : ms_empty_span(), 3);
    ms_bind_or_dummy(enc, dev, has_gate ? desc->gate : ms_empty_span(), 4);
    ms_bind_or_dummy(enc, dev, has_mask ? desc->nbr_mask : ms_empty_span(), 5);
    ms_bind_or_dummy(enc, dev, has_argmax ? desc->argmax_idx : ms_empty_span(), 6);
    ms_bind_or_dummy(enc, dev, write_de ? desc->d_edge_feat : ms_empty_span(), 7);
    ms_bind_or_dummy(enc, dev, write_dg ? desc->d_gate : ms_empty_span(), 8);
    ms_bind_or_dummy(enc, dev, w_sum_buf, 9);
    ms_bind_or_dummy(enc, dev, win_buf, 10);
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    ms_dispatch(enc, uint64_t(desc->B) * uint64_t(desc->N_q), 128);
  }

  if (write_ds) {
    const AfmMetalStatusV1 cs = ms_encode_inverted_csr(
        dev, enc, desc->B, desc->N_q, desc->N_k, desc->K,
        has_mask, desc->nbr_idx, desc->nbr_mask, arena, lay);
    if (cs != AFM_METAL_OK) return cs;

    id<MTLComputePipelineState> pso_s = ms_get_pso(dev, false, "afm_edge_reduce_bwd_src");
    if (pso_s == nil) return AFM_METAL_ERR_COMPILE;

    const AfmMetalSpanV1 offsets = ms_slice(arena, lay.offsets_off, lay.offsets_bytes);
    const AfmMetalSpanV1 slots   = ms_slice(arena, lay.slots_off, lay.slots_bytes);

    [enc setComputePipelineState:pso_s];
    ms_bind(enc, desc->d_out, 0);
    ms_bind_or_dummy(enc, dev, has_gate ? desc->gate : ms_empty_span(), 1);
    ms_bind_or_dummy(enc, dev, w_sum_buf, 2);
    ms_bind_or_dummy(enc, dev, win_buf, 3);
    ms_bind(enc, offsets, 4);
    ms_bind(enc, slots, 5);
    ms_bind(enc, desc->d_src_nodes, 6);
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    ms_dispatch(enc, uint64_t(desc->B) * uint64_t(desc->N_k), 128);
  }
  return AFM_METAL_OK;
}

}  /* extern "C" */
