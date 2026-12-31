/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Implementation of Metal 3 / Metal 4 (Apple10) runtime capability probing,
 * dual-language MSL library compilation, and MTLBinaryArchive pipeline caching.
 *
 * Uses numeric MTLGPUFamily and MTLLanguageVersion constants so this unit
 * compiles cleanly against older macOS SDKs without macOS 26 header enums.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "afm_metal_caps.h"

#include <CommonCrypto/CommonDigest.h>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>

namespace {

// Numeric constants avoid hard dependency on macOS 26 SDK enum identifiers.
constexpr MTLGPUFamily kAfmGpuFamilyApple9 = static_cast<MTLGPUFamily>(1009);
constexpr MTLGPUFamily kAfmGpuFamilyApple10 = static_cast<MTLGPUFamily>(1010);
constexpr MTLGPUFamily kAfmGpuFamilyMetal3 = static_cast<MTLGPUFamily>(5001);
constexpr MTLGPUFamily kAfmGpuFamilyMetal4 = static_cast<MTLGPUFamily>(5002);

constexpr int kAfmCapsStatusOk = 0;
constexpr int kAfmCapsStatusInvalidArg = 1;
constexpr int kAfmCapsStatusNoDevice = 3;

struct ProbeCacheEntry {
  uint8_t msl4_compile_ok = 0u;
  uint8_t supports_mpp_matmul2d_f16 = 0u;
  uint8_t supports_mpp_matmul2d_bf16 = 0u;
};

std::mutex g_caps_mu;
std::unordered_map<std::string, ProbeCacheEntry> g_probe_cache;

std::mutex g_lib_meta_mu;
NSMapTable<id<MTLLibrary>, NSString*>* g_lib_lang_tags = nil;

std::mutex g_archive_mu;
std::atomic<uint64_t> g_tmp_seq{0};

NSString* kAfmMsl4BasicProbeSource =
    @"#include <metal_stdlib>\n"
     "#include <metal_tensor>\n"
     "using namespace metal;\n"
     "kernel void afm_probe_msl4(device float* out [[buffer(0)]]) {\n"
     "  out[0] = 0.0f;\n"
     "}\n";

NSString* kAfmMppMatmul2dProbeSource =
    @"#include <metal_stdlib>\n"
     "#include <metal_tensor>\n"
     "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
     "using namespace metal;\n"
     "kernel void afm_probe_matmul2d(\n"
     "    device const AFM_PROBE_T* a [[buffer(0)]],\n"
     "    device const AFM_PROBE_T* b [[buffer(1)]],\n"
     "    device float* c [[buffer(2)]],\n"
     "    uint tid [[thread_index_in_threadgroup]]) {\n"
     "  using namespace mpp::tensor_ops;\n"
     "  using E2 = dextents<int32_t, 2>;\n"
     "  tensor<device AFM_PROBE_T, E2, tensor_inline> tA(\n"
     "      (device AFM_PROBE_T*)a, E2(32, 32), array<int32_t, 2>{1, 32});\n"
     "  tensor<device AFM_PROBE_T, E2, tensor_inline> tB(\n"
     "      (device AFM_PROBE_T*)b, E2(32, 32), array<int32_t, 2>{1, 32});\n"
     "  constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false);\n"
     "  matmul2d<desc, execution_simdgroups<4>> op;\n"
     "  auto acc = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
     "  for (uint16_t e = 0; e < acc.get_capacity(); ++e) {\n"
     "    if (acc.is_valid_element(e)) acc[e] = 0.0f;\n"
     "  }\n"
     "  op.run(tA, tB, acc);\n"
     "  float s = 0.0f;\n"
     "  for (uint16_t e = 0; e < acc.get_capacity(); ++e) {\n"
     "    if (acc.is_valid_element(e)) s += float(acc[e]);\n"
     "  }\n"
     "  c[tid] = s;\n"
     "}\n";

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

void set_out_err(NSString* __strong *out_err, NSString* msg) {
  if (out_err != nullptr) {
    *out_err = msg;
  }
}

void configure_math_mode(MTLCompileOptions* opts, bool safe_math) {
#if defined(__MAC_15_0)
  if (@available(macOS 15.0, *)) {
    opts.mathMode = safe_math ? MTLMathModeSafe : MTLMathModeFast;
    return;
  }
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  opts.fastMathEnabled = safe_math ? NO : YES;
#pragma clang diagnostic pop
}

void record_library_lang_tag(id<MTLLibrary> lib, uint32_t major, uint32_t minor, bool safe_math) {
  if (lib == nil) return;
  NSString* tag = [NSString stringWithFormat:@"msl%u.%u:safe%d", major, minor, safe_math ? 1 : 0];
  std::lock_guard<std::mutex> lk(g_lib_meta_mu);
  if (g_lib_lang_tags == nil) {
    g_lib_lang_tags = [[NSMapTable alloc]
        initWithKeyOptions:(NSPointerFunctionsWeakMemory | NSPointerFunctionsObjectPointerPersonality)
              valueOptions:NSPointerFunctionsStrongMemory
                  capacity:16];
  }
  [g_lib_lang_tags setObject:tag forKey:lib];
}

NSString* lookup_library_lang_tag(id<MTLLibrary> lib) {
  if (lib == nil) return @"msl_unknown";
  std::lock_guard<std::mutex> lk(g_lib_meta_mu);
  if (g_lib_lang_tags == nil) return @"msl_unknown";
  NSString* tag = [g_lib_lang_tags objectForKey:lib];
  return (tag != nil) ? tag : @"msl_unknown";
}

std::string device_cache_key(id<MTLDevice> dev) {
  const uint64_t reg_id = [dev respondsToSelector:@selector(registryID)]
      ? static_cast<uint64_t>(dev.registryID)
      : static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge const void*)dev));
  NSString* name = dev.name;
  const char* name_utf8 = (name != nil && name.UTF8String != nullptr) ? name.UTF8String : "unknown";
  return std::to_string(reg_id) + "|" + name_utf8;
}

NSString* os_version_string() {
  NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
  return [NSString stringWithFormat:@"%ld.%ld.%ld",
                                    static_cast<long>(v.majorVersion),
                                    static_cast<long>(v.minorVersion),
                                    static_cast<long>(v.patchVersion)];
}

NSString* sha256_hex(NSString* input) {
  NSData* data = [input dataUsingEncoding:NSUTF8StringEncoding];
  if (data == nil) return @"0000000000000000";
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.bytes, static_cast<CC_LONG>(data.length), digest);
  NSMutableString* hex = [NSMutableString stringWithCapacity:CC_SHA256_DIGEST_LENGTH * 2];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    [hex appendFormat:@"%02x", digest[i]];
  }
  return hex;
}

NSString* resolve_archive_dir() {
  const char* override_dir = std::getenv("AFM_METAL_ARCHIVE_DIR");
  if (override_dir != nullptr && override_dir[0] != '\0') {
    NSString* raw = [NSString stringWithUTF8String:override_dir];
    return [raw stringByExpandingTildeInPath];
  }
  const char* xdg = std::getenv("XDG_CACHE_HOME");
  if (xdg != nullptr && xdg[0] != '\0') {
    NSString* base = [[NSString stringWithUTF8String:xdg] stringByExpandingTildeInPath];
    return [base stringByAppendingPathComponent:@"ariax_formers/metal_archives"];
  }
  const char* home = std::getenv("HOME");
  NSString* base = (home != nullptr && home[0] != '\0')
      ? [NSString stringWithUTF8String:home]
      : NSHomeDirectory();
  if (base == nil || base.length == 0) {
    return nil;
  }
  return [base stringByAppendingPathComponent:@".cache/ariax_formers/metal_archives"];
}

id<MTLDevice> resolve_mtl_device(void* mtl_device_or_null) {
  if (mtl_device_or_null != nullptr) {
    return (__bridge id<MTLDevice>)mtl_device_or_null;
  }
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (dev != nil) return dev;
  NSArray<id<MTLDevice>>* all_devs = MTLCopyAllDevices();
  if (all_devs != nil && all_devs.count > 0) {
    return all_devs[0];
  }
  return nil;
}

bool probe_matmul2d_scalar(id<MTLDevice> dev, NSString* scalar_type) {
  @autoreleasepool {
    NSString* err = nil;
    NSDictionary* macros = @{@"AFM_PROBE_T": scalar_type};
    id<MTLLibrary> lib = afm_metal_compile_library_v1(
        dev, kAfmMppMatmul2dProbeSource, 4u, 0u, /*safe_math=*/false, macros, &err);
    return lib != nil;
  }
}

ProbeCacheEntry run_msl4_probe_cached(id<MTLDevice> dev) {
  const std::string key = device_cache_key(dev);
  {
    std::lock_guard<std::mutex> lk(g_caps_mu);
    auto it = g_probe_cache.find(key);
    if (it != g_probe_cache.end()) {
      return it->second;
    }
  }

  ProbeCacheEntry entry{};
  const bool f16_ok = probe_matmul2d_scalar(dev, @"half");
  const bool bf16_ok = probe_matmul2d_scalar(dev, @"bfloat");
  entry.supports_mpp_matmul2d_f16 = f16_ok ? 1u : 0u;
  entry.supports_mpp_matmul2d_bf16 = bf16_ok ? 1u : 0u;
  if (f16_ok || bf16_ok) {
    entry.msl4_compile_ok = 1u;
  } else {
    @autoreleasepool {
      NSString* err = nil;
      id<MTLLibrary> lib = afm_metal_compile_library_v1(
          dev, kAfmMsl4BasicProbeSource, 4u, 0u, /*safe_math=*/false, nil, &err);
      entry.msl4_compile_ok = (lib != nil) ? 1u : 0u;
    }
  }

  std::lock_guard<std::mutex> lk(g_caps_mu);
  g_probe_cache[key] = entry;
  return entry;
}

id<MTLComputePipelineState> try_load_pso_from_archive(
    id<MTLDevice> dev,
    id<MTLFunction> fn,
    NSURL* archive_url,
    bool* out_archive_loaded) {
  *out_archive_loaded = false;
  if (archive_url == nil) return nil;
  if (@available(macOS 11.0, *)) {
    NSFileManager* fm = [NSFileManager defaultManager];
    if (![fm fileExistsAtPath:archive_url.path]) return nil;
    MTLBinaryArchiveDescriptor* adesc = [[MTLBinaryArchiveDescriptor alloc] init];
    adesc.url = archive_url;
    NSError* err = nil;
    id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:adesc error:&err];
    if (archive == nil) return nil;
    *out_archive_loaded = true;

    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
    pdesc.computeFunction = fn;
    pdesc.binaryArchives = @[archive];
    err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:pdesc
                                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                      reflection:nil
                                                                           error:&err];
    return pso;
  }
  return nil;
}

id<MTLComputePipelineState> try_compile_and_store_archive(
    id<MTLDevice> dev,
    id<MTLFunction> fn,
    NSURL* archive_url) {
  if (archive_url == nil) return nil;
  if (@available(macOS 11.0, *)) {
    NSString* dir = [archive_url.path stringByDeletingLastPathComponent];
    NSFileManager* fm = [NSFileManager defaultManager];
    NSError* err = nil;
    if (![fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&err]) {
      return nil;
    }

    MTLBinaryArchiveDescriptor* adesc = [[MTLBinaryArchiveDescriptor alloc] init];
    id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:adesc error:&err];
    if (archive == nil) return nil;

    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
    pdesc.computeFunction = fn;
    err = nil;
    if (![archive addComputePipelineFunctionsWithDescriptor:pdesc error:&err]) {
      return nil;
    }

    const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    NSString* tmp_name = [NSString stringWithFormat:@"%@.tmp.%d.%llu",
                                                    archive_url.lastPathComponent,
                                                    static_cast<int>(getpid()),
                                                    static_cast<unsigned long long>(seq)];
    NSString* tmp_path = [dir stringByAppendingPathComponent:tmp_name];
    NSURL* tmp_url = [NSURL fileURLWithPath:tmp_path];

    err = nil;
    if (![archive serializeToURL:tmp_url error:&err]) {
      [fm removeItemAtURL:tmp_url error:nil];
      return nil;
    }

    if (std::rename(tmp_path.UTF8String, archive_url.path.UTF8String) != 0) {
      [fm removeItemAtURL:tmp_url error:nil];
    }

    // Instantiate from the populated in-memory archive to avoid a duplicate compile.
    pdesc.binaryArchives = @[archive];
    err = nil;
    return [dev newComputePipelineStateWithDescriptor:pdesc
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err];
  }
  return nil;
}

}  // namespace

extern "C" int afm_metal_query_device_caps_v1(
    void* mtl_device_or_null,
    AfmMetalDeviceCapsV1* out_caps) {
  if (out_caps == nullptr ||
      (out_caps->struct_size != 0u && out_caps->struct_size < sizeof(AfmMetalDeviceCapsV1))) {
    return kAfmCapsStatusInvalidArg;
  }
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->abi_version = AFM_METAL_CAPS_ABI_VERSION;
  out_caps->struct_size = static_cast<uint32_t>(sizeof(*out_caps));

  @autoreleasepool {
    id<MTLDevice> dev = resolve_mtl_device(mtl_device_or_null);
    if (dev == nil) {
      return kAfmCapsStatusNoDevice;
    }

    out_caps->gpu_family_apple9 = [dev supportsFamily:kAfmGpuFamilyApple9] ? 1u : 0u;
    out_caps->gpu_family_apple10 = [dev supportsFamily:kAfmGpuFamilyApple10] ? 1u : 0u;
    out_caps->supports_metal3 = [dev supportsFamily:kAfmGpuFamilyMetal3] ? 1u : 0u;
    out_caps->supports_metal4 = [dev supportsFamily:kAfmGpuFamilyMetal4] ? 1u : 0u;
    out_caps->max_threadgroup_memory_bytes = static_cast<uint64_t>(dev.maxThreadgroupMemoryLength);
    out_caps->recommended_max_working_set_bytes =
        static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
    out_caps->max_buffer_length = static_cast<uint64_t>(dev.maxBufferLength);

    NSString* name = dev.name;
    const char* name_utf8 = (name != nil && name.UTF8String != nullptr) ? name.UTF8String : "";
    std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", name_utf8);

    const bool msl4_disabled = env_flag_truthy("AFM_METAL_DISABLE_MSL4");
    if (!msl4_disabled && out_caps->gpu_family_apple10 && out_caps->supports_metal4) {
      const ProbeCacheEntry probe = run_msl4_probe_cached(dev);
      out_caps->msl4_compile_ok = probe.msl4_compile_ok;
      out_caps->supports_mpp_matmul2d_f16 = probe.supports_mpp_matmul2d_f16;
      out_caps->supports_mpp_matmul2d_bf16 = probe.supports_mpp_matmul2d_bf16;
    }
    return kAfmCapsStatusOk;
  }
}

id<MTLLibrary> afm_metal_compile_library_v1(
    id<MTLDevice> dev,
    NSString* source,
    uint32_t language_version_major,
    uint32_t language_version_minor,
    bool safe_math,
    NSDictionary* macros,
    NSString* __strong *out_err) {
  set_out_err(out_err, nil);
  if (dev == nil) {
    set_out_err(out_err, @"NULL MTLDevice passed to afm_metal_compile_library_v1");
    return nil;
  }
  if (source == nil || source.length == 0) {
    set_out_err(out_err, @"Empty MSL source passed to afm_metal_compile_library_v1");
    return nil;
  }
  if (language_version_major >= 4u) {
    if (env_flag_truthy("AFM_METAL_DISABLE_MSL4")) {
      set_out_err(out_err, @"MSL 4.0 compilation disabled via AFM_METAL_DISABLE_MSL4=1");
      return nil;
    }
    if (@available(macOS 26.0, *)) {
      // Supported on macOS 26+ (including macOS 27).
    } else {
      set_out_err(out_err, @"MSL 4.0 requires macOS 26.0 or newer");
      return nil;
    }
  }

  NSString* local_err = nil;
  id<MTLLibrary> result = nil;
  @autoreleasepool {
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = static_cast<MTLLanguageVersion>(
        (language_version_major << 16) | (language_version_minor & 0xFFFFu));
    configure_math_mode(opts, safe_math);
    if (macros != nil && macros.count > 0) {
      opts.preprocessorMacros = macros;
    }

    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:opts error:&err];
    if (lib == nil) {
      local_err = (err != nil && err.localizedDescription != nil)
          ? [err.localizedDescription copy]
          : @"Unknown Metal shader compilation error";
    } else {
      record_library_lang_tag(lib, language_version_major, language_version_minor, safe_math);
      result = lib;
    }
  }
  set_out_err(out_err, local_err);
  return result;
}

id<MTLComputePipelineState> afm_metal_new_pso_cached_v1(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    NSString* fn_name,
    NSString* cache_key,
    NSString* __strong *out_err) {
  set_out_err(out_err, nil);
  if (dev == nil || lib == nil || fn_name == nil || fn_name.length == 0) {
    set_out_err(out_err, @"Invalid device, library, or function name");
    return nil;
  }

  NSString* local_err = nil;
  id<MTLComputePipelineState> result = nil;
  @autoreleasepool {
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
      local_err = [NSString stringWithFormat:@"Metal kernel not found: %@", fn_name];
    } else {
      const bool archive_disabled = env_flag_truthy("AFM_METAL_ARCHIVE_DISABLE");
      NSString* archive_dir = archive_disabled ? nil : resolve_archive_dir();
      NSURL* archive_url = nil;
      if (archive_dir != nil && archive_dir.length > 0) {
        NSString* dev_name = (dev.name != nil) ? dev.name : @"unknown";
        NSString* lang_tag = lookup_library_lang_tag(lib);
        NSString* caller_key = (cache_key != nil) ? cache_key : @"";
        NSString* composite = [NSString stringWithFormat:@"v1|%@|%@|%@|%@|%@",
                                                         dev_name,
                                                         os_version_string(),
                                                         lang_tag,
                                                         caller_key,
                                                         fn_name];
        NSString* file_name = [NSString stringWithFormat:@"%@.metalarchive", sha256_hex(composite)];
        archive_url = [NSURL fileURLWithPath:[archive_dir stringByAppendingPathComponent:file_name]];
      }

      if (archive_url != nil) {
        std::lock_guard<std::mutex> lk(g_archive_mu);
        bool loaded = false;
        result = try_load_pso_from_archive(dev, fn, archive_url, &loaded);
        if (result == nil) {
          result = try_compile_and_store_archive(dev, fn, archive_url);
        }
      }

      if (result == nil) {
        // Fail-open seamlessly to direct pipeline creation.
        NSError* err = nil;
        result = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (result == nil) {
          local_err = (err != nil && err.localizedDescription != nil)
              ? [err.localizedDescription copy]
              : @"Unknown Metal pipeline creation error";
        }
      }
    }
  }
  set_out_err(out_err, local_err);
  return result;
}
