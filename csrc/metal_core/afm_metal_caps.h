/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic Metal 3 / Metal 4 (Apple10) runtime capability probe,
 * dual-language MSL library compiler, and MTLBinaryArchive pipeline cache.
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header when compiled outside Objective-C:
 *     ZERO Metal/Foundation/PyTorch/JAX/MLX/PJRT headers are included unless
 *     __OBJC__ is defined.
 *   - Uses numeric MTLGPUFamily / MTLLanguageVersion constants in the
 *     implementation so compilation succeeds on any macOS SDK version.
 */
#ifndef AFM_METAL_CAPS_H_
#define AFM_METAL_CAPS_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_METAL_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_METAL_EXPORT __attribute__((visibility("default")))
#else
#define AFM_METAL_EXPORT
#endif
#endif

#if defined(__cplusplus)
#define AFM_METAL_CAPS_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_CAPS_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_CAPS_CAT_IMPL(a, b) a##b
#define AFM_METAL_CAPS_CAT(a, b) AFM_METAL_CAPS_CAT_IMPL(a, b)
#define AFM_METAL_CAPS_STATIC_ASSERT(cond, msg) \
  typedef char AFM_METAL_CAPS_CAT(afm_metal_caps_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_METAL_CAPS_ABI_VERSION 1u

/*
 * Runtime device capability snapshot (exact 168 bytes, align 8).
 *
 * Return codes for afm_metal_query_device_caps_v1 match AfmMetalStatusV1:
 *   0 = OK
 *   1 = invalid argument (e.g. NULL out_caps, or non-zero struct_size smaller
 *       than sizeof(AfmMetalDeviceCapsV1))
 *   3 = no Metal device available
 */
typedef struct AfmMetalDeviceCapsV1 {
  uint32_t abi_version;
  uint32_t struct_size;
  uint8_t gpu_family_apple9;
  uint8_t gpu_family_apple10;
  uint8_t supports_metal3;
  uint8_t supports_metal4;
  uint8_t supports_mpp_matmul2d_bf16;
  uint8_t supports_mpp_matmul2d_f16;
  uint8_t msl4_compile_ok;
  uint8_t reserved;
  uint64_t max_threadgroup_memory_bytes;
  uint64_t recommended_max_working_set_bytes;
  uint64_t max_buffer_length;
  char device_name[128];
} AfmMetalDeviceCapsV1;

AFM_METAL_CAPS_STATIC_ASSERT(sizeof(AfmMetalDeviceCapsV1) == 168u,
                             "AfmMetalDeviceCapsV1 must be exactly 168 bytes");
AFM_METAL_CAPS_STATIC_ASSERT(
    offsetof(AfmMetalDeviceCapsV1, max_threadgroup_memory_bytes) == 16u,
    "AfmMetalDeviceCapsV1.max_threadgroup_memory_bytes must be at byte 16");
AFM_METAL_CAPS_STATIC_ASSERT(
    offsetof(AfmMetalDeviceCapsV1, recommended_max_working_set_bytes) == 24u,
    "AfmMetalDeviceCapsV1.recommended_max_working_set_bytes must be at byte 24");
AFM_METAL_CAPS_STATIC_ASSERT(
    offsetof(AfmMetalDeviceCapsV1, max_buffer_length) == 32u,
    "AfmMetalDeviceCapsV1.max_buffer_length must be at byte 32");
AFM_METAL_CAPS_STATIC_ASSERT(
    offsetof(AfmMetalDeviceCapsV1, device_name) == 40u,
    "AfmMetalDeviceCapsV1.device_name must be at byte 40");

/*
 * Query Metal hardware family support and (once per device, unless gated off
 * by AFM_METAL_DISABLE_MSL4=1) verify MSL 4.0 / mpp::tensor_ops::matmul2d
 * compilation for half and bfloat.
 *
 * Callers should initialize out_caps->struct_size = sizeof(AfmMetalDeviceCapsV1).
 * A zero-initialized struct (struct_size == 0) is also accepted; any non-zero
 * struct_size smaller than sizeof(AfmMetalDeviceCapsV1) is rejected.
 *
 * If mtl_device_or_null is NULL, uses MTLCreateSystemDefaultDevice() with
 * MTLCopyAllDevices()[0] fallback when needed.
 */
AFM_METAL_EXPORT int afm_metal_query_device_caps_v1(
    void *mtl_device_or_null,
    AfmMetalDeviceCapsV1 *out_caps);

#ifdef __cplusplus
} /* extern "C" */
#endif

/* ------------------------------------------------------------------------- */
/* Internal Objective-C++ helpers (hidden from pure C99 / non-ObjC callers)  */
/* ------------------------------------------------------------------------- */
#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

/*
 * Compile an MSL source string with explicit language version (e.g. 3,1 for
 * portable metal3.1 or 4,0 for Apple10 metal4.0).
 *
 * safe_math=true selects MTLMathModeSafe (or fastMathEnabled=NO on older SDKs)
 * for strict IEEE-FP32 IPA/geometry math. When AFM_METAL_DISABLE_MSL4=1 is set,
 * requests with language_version_major >= 4 fail cleanly returning nil.
 */
AFM_METAL_EXPORT id<MTLLibrary> afm_metal_compile_library_v1(
    id<MTLDevice> dev,
    NSString *source,
    uint32_t language_version_major,
    uint32_t language_version_minor,
    bool safe_math,
    NSDictionary *macros,
    NSString * __strong *out_err);

/*
 * Build (or load from MTLBinaryArchive disk cache) a compute pipeline state.
 *
 * Archives are stored under AFM_METAL_ARCHIVE_DIR or
 * ~/.cache/ariax_formers/metal_archives/ (respecting XDG_CACHE_HOME when set),
 * disabled when AFM_METAL_ARCHIVE_DISABLE=1. Keys incorporate device name,
 * macOS version, library language version (when compiled via
 * afm_metal_compile_library_v1), caller cache_key (e.g. source SHA-256), and
 * fn_name. Any archive read/write error fails open to normal
 * newComputePipelineStateWithFunction:error:.
 */
AFM_METAL_EXPORT id<MTLComputePipelineState> afm_metal_new_pso_cached_v1(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    NSString *fn_name,
    NSString *cache_key,
    NSString * __strong *out_err);

#endif /* __OBJC__ */

#endif /* AFM_METAL_CAPS_H_ */
