// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Blackwell Datacenter sm_100a (B200 / GB200) capability probe, tcgen05 TMEM
// allocator/descriptor helpers, and 2-CTA cluster multicast launch config.
//
// CRITICAL ARCHITECTURAL SAFETY INVARIANT (GB202 guard):
//   sm_120a (RTX PRO 6000 / GB202, __CUDA_ARCH__ == 1200) does NOT have TMEM
//   or tcgen05! Guarding only `__CUDA_ARCH__ >= 1000` would illegally emit
//   tcgen05 instructions on sm_120a. Therefore ALL tcgen05/TMEM paths strictly
//   require:
//       defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)
//
// Compile-safe across sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_120a and pure
// host C++17 builds (clang++ / g++ -std=c++17 -Wall -Wextra -Werror).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define AFM_SM100A_HD __host__ __device__
#define AFM_SM100A_DEVICE __device__
#else
#define AFM_SM100A_HD
#define AFM_SM100A_DEVICE
#endif

// Exact SM100-family (B200/GB200) guard — strictly excludes sm_120a (GB202).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)
#define AFM_SM100A_TARGET_TCGEN05 1
#else
#define AFM_SM100A_TARGET_TCGEN05 0
#endif

// Real inline PTX tcgen05 emission requires nvcc device pass on sm_100/sm_100a.
#if defined(__CUDACC__) && AFM_SM100A_TARGET_TCGEN05
#define AFM_SM100A_EMIT_TCGEN05_PTX 1
#else
#define AFM_SM100A_EMIT_TCGEN05_PTX 0
#endif

// Sanity guard: fail compilation loudly if anyone ever loosens the sm_120a exclusion.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && AFM_SM100A_TARGET_TCGEN05
#error "FATAL: tcgen05/TMEM MUST NEVER be enabled on sm_120a (GB202) or newer consumer Blackwell."
#endif

namespace ariax_formers::sm100a {

// Canonical architecture IDs matching tc2_trunk_abi.h / afm_pairformer_v2_api.h.
inline constexpr uint32_t kArchSm80 = 80u;
inline constexpr uint32_t kArchSm86 = 86u;
inline constexpr uint32_t kArchSm89 = 89u;
inline constexpr uint32_t kArchSm90a = 90u;
inline constexpr uint32_t kArchSm100a = 100u;
inline constexpr uint32_t kArchSm120a = 120u;

// B200 Tensor Memory (TMEM) architectural geometry per CTA.
inline constexpr uint32_t kTmemRowsPerCta = 128u;
inline constexpr uint32_t kTmemColsPerCta = 512u;
inline constexpr uint32_t kTmemMinAllocCols = 32u;
inline constexpr uint32_t kTmemAllocGranularity = 32u;
inline constexpr uint32_t kCluster2CtaDimX = 2u;

// Hardware capability descriptor for dispatch planning and runtime probing.
struct ArchCaps {
  uint32_t arch_id;
  bool has_tcgen05;
  bool has_tmem;
  bool has_2cta_cluster;
  bool has_tma;
  bool has_mxfp8_mma;
  bool has_wgmma;
  uint32_t tmem_rows_per_cta;
  uint32_t tmem_cols_per_cta;
  uint32_t max_cluster_dim_x;
  uint32_t max_smem_per_cta_bytes;
  uint32_t default_2cta_m_tile;
  uint32_t default_2cta_n_tile;
};

template <uint32_t ArchId>
struct ArchTraits {
  static constexpr bool kSupported = false;
  static constexpr bool kHasTcgen05 = false;
  static constexpr bool kHasTmem = false;
  static constexpr bool kHas2CtaCluster = false;
  static constexpr bool kHasTma = false;
  static constexpr bool kHasMxFp8Mma = false;
  static constexpr bool kHasWgmma = false;
  static constexpr uint32_t kTmemRows = 0u;
  static constexpr uint32_t kTmemCols = 0u;
  static constexpr uint32_t kMaxClusterDimX = 1u;
  static constexpr uint32_t kMaxSmemBytes = 49152u;
  static constexpr uint32_t kDefaultM = 64u;
  static constexpr uint32_t kDefaultN = 64u;
};

template <>
struct ArchTraits<kArchSm80> {
  static constexpr bool kSupported = true;
  static constexpr bool kHasTcgen05 = false;
  static constexpr bool kHasTmem = false;
  static constexpr bool kHas2CtaCluster = false;
  static constexpr bool kHasTma = false;
  static constexpr bool kHasMxFp8Mma = false;
  static constexpr bool kHasWgmma = false;
  static constexpr uint32_t kTmemRows = 0u;
  static constexpr uint32_t kTmemCols = 0u;
  static constexpr uint32_t kMaxClusterDimX = 1u;
  static constexpr uint32_t kMaxSmemBytes = 167936u;   // 164 KiB
  static constexpr uint32_t kDefaultM = 128u;
  static constexpr uint32_t kDefaultN = 128u;
};

template <>
struct ArchTraits<kArchSm86> {
  static constexpr bool kSupported = true;
  static constexpr bool kHasTcgen05 = false;
  static constexpr bool kHasTmem = false;
  static constexpr bool kHas2CtaCluster = false;
  static constexpr bool kHasTma = false;
  static constexpr bool kHasMxFp8Mma = false;
  static constexpr bool kHasWgmma = false;
  static constexpr uint32_t kTmemRows = 0u;
  static constexpr uint32_t kTmemCols = 0u;
  static constexpr uint32_t kMaxClusterDimX = 1u;
  static constexpr uint32_t kMaxSmemBytes = 102400u;   // 100 KiB
  static constexpr uint32_t kDefaultM = 128u;
  static constexpr uint32_t kDefaultN = 128u;
};

template <>
struct ArchTraits<kArchSm89> {
  static constexpr bool kSupported = true;
  static constexpr bool kHasTcgen05 = false;
  static constexpr bool kHasTmem = false;
  static constexpr bool kHas2CtaCluster = false;
  static constexpr bool kHasTma = false;
  static constexpr bool kHasMxFp8Mma = false;
  static constexpr bool kHasWgmma = false;
  static constexpr uint32_t kTmemRows = 0u;
  static constexpr uint32_t kTmemCols = 0u;
  static constexpr uint32_t kMaxClusterDimX = 1u;
  static constexpr uint32_t kMaxSmemBytes = 102400u;   // 100 KiB
  static constexpr uint32_t kDefaultM = 128u;
  static constexpr uint32_t kDefaultN = 128u;
};

template <>
struct ArchTraits<kArchSm90a> {
  static constexpr bool kSupported = true;
  static constexpr bool kHasTcgen05 = false;
  static constexpr bool kHasTmem = false;
  static constexpr bool kHas2CtaCluster = false;
  static constexpr bool kHasTma = true;
  static constexpr bool kHasMxFp8Mma = false;
  static constexpr bool kHasWgmma = true;
  static constexpr uint32_t kTmemRows = 0u;
  static constexpr uint32_t kTmemCols = 0u;
  static constexpr uint32_t kMaxClusterDimX = 16u;
  static constexpr uint32_t kMaxSmemBytes = 232448u;   // 227 KiB
  static constexpr uint32_t kDefaultM = 128u;
  static constexpr uint32_t kDefaultN = 128u;
};

template <>
struct ArchTraits<kArchSm100a> {
  static constexpr bool kSupported = true;
  static constexpr bool kHasTcgen05 = true;
  static constexpr bool kHasTmem = true;
  static constexpr bool kHas2CtaCluster = true;
  static constexpr bool kHasTma = true;
  static constexpr bool kHasMxFp8Mma = true;
  static constexpr bool kHasWgmma = false;
  static constexpr uint32_t kTmemRows = kTmemRowsPerCta;
  static constexpr uint32_t kTmemCols = kTmemColsPerCta;
  static constexpr uint32_t kMaxClusterDimX = 16u;
  static constexpr uint32_t kMaxSmemBytes = 232448u;   // 227 KiB
  static constexpr uint32_t kDefaultM = 256u;          // 2-CTA collaborative M tile
  static constexpr uint32_t kDefaultN = 256u;
};

// RTX PRO 6000 / GB202 (sm_120a): mma.sync.mxf8f6f4 YES, tcgen05/TMEM NO!
template <>
struct ArchTraits<kArchSm120a> {
  static constexpr bool kSupported = true;
  static constexpr bool kHasTcgen05 = false;
  static constexpr bool kHasTmem = false;
  static constexpr bool kHas2CtaCluster = false;
  static constexpr bool kHasTma = true;
  static constexpr bool kHasMxFp8Mma = true;
  static constexpr bool kHasWgmma = false;
  static constexpr uint32_t kTmemRows = 0u;
  static constexpr uint32_t kTmemCols = 0u;
  static constexpr uint32_t kMaxClusterDimX = 1u;
  static constexpr uint32_t kMaxSmemBytes = 101376u;   // 99 KiB opt-in
  static constexpr uint32_t kDefaultM = 128u;
  static constexpr uint32_t kDefaultN = 128u;
};

// Compile-time safety assertions guaranteeing sm_120a never inherits tcgen05.
static_assert(!ArchTraits<kArchSm80>::kHasTcgen05, "sm_80 has no tcgen05");
static_assert(!ArchTraits<kArchSm86>::kHasTcgen05, "sm_86 has no tcgen05");
static_assert(!ArchTraits<kArchSm89>::kHasTcgen05, "sm_89 has no tcgen05");
static_assert(!ArchTraits<kArchSm90a>::kHasTcgen05, "sm_90a has no tcgen05");
static_assert(ArchTraits<kArchSm100a>::kHasTcgen05, "sm_100a supports tcgen05");
static_assert(ArchTraits<kArchSm100a>::kHasTmem, "sm_100a supports TMEM");
static_assert(ArchTraits<kArchSm100a>::kHas2CtaCluster, "sm_100a supports 2-CTA clusters");
static_assert(!ArchTraits<kArchSm120a>::kHasTcgen05, "GB202 sm_120a MUST NOT enable tcgen05");
static_assert(!ArchTraits<kArchSm120a>::kHasTmem, "GB202 sm_120a MUST NOT enable TMEM");
static_assert(!ArchTraits<kArchSm120a>::kHas2CtaCluster, "GB202 sm_120a MUST NOT use tcgen05 2-CTA clusters");

template <uint32_t ArchId>
AFM_SM100A_HD constexpr ArchCaps make_arch_caps() noexcept {
  using T = ArchTraits<ArchId>;
  return ArchCaps{
      ArchId,
      T::kHasTcgen05,
      T::kHasTmem,
      T::kHas2CtaCluster,
      T::kHasTma,
      T::kHasMxFp8Mma,
      T::kHasWgmma,
      T::kTmemRows,
      T::kTmemCols,
      T::kMaxClusterDimX,
      T::kMaxSmemBytes,
      T::kDefaultM,
      T::kDefaultN,
  };
}

AFM_SM100A_HD constexpr ArchCaps query_arch_caps(uint32_t arch_id) noexcept {
  switch (arch_id) {
    case kArchSm80:
      return make_arch_caps<kArchSm80>();
    case kArchSm86:
      return make_arch_caps<kArchSm86>();
    case kArchSm89:
      return make_arch_caps<kArchSm89>();
    case kArchSm90a:
      return make_arch_caps<kArchSm90a>();
    case kArchSm100a:
      return make_arch_caps<kArchSm100a>();
    case kArchSm120a:
      return make_arch_caps<kArchSm120a>();
    default:
      return make_arch_caps<0u>();
  }
}

AFM_SM100A_HD constexpr uint32_t current_compiled_arch_id() noexcept {
#if defined(__CUDA_ARCH__)
  return static_cast<uint32_t>(__CUDA_ARCH__ / 10);
#else
  return 0u;
#endif
}

AFM_SM100A_HD constexpr bool current_target_has_tcgen05() noexcept {
  return AFM_SM100A_TARGET_TCGEN05 != 0;
}

AFM_SM100A_HD constexpr ArchCaps current_device_arch_caps() noexcept {
  return query_arch_caps(current_compiled_arch_id());
}

// ============================================================================
// tcgen05 Shared-Memory Matrix Descriptor Layout (64-bit PTX format)
// ============================================================================
// Bits [13:0]  : start address >> 4 (16-byte granularity)
// Bits [29:16] : leading dimension byte offset >> 4
// Bits [45:32] : stride dimension byte offset >> 4
// Bits [51:49] : base offset (0..7)
// Bits [63:62] : swizzle mode (0=none, 1=128B, 2=64B, 3=32B)
struct TmemDescriptor {
  uint64_t raw;

  enum class SwizzleMode : uint8_t {
    kNone = 0u,
    k128B = 1u,
    k64B = 2u,
    k32B = 3u,
  };

  AFM_SM100A_HD static constexpr TmemDescriptor encode(
      uint32_t smem_addr_bytes,
      uint32_t leading_dim_bytes,
      uint32_t stride_dim_bytes,
      uint8_t base_offset = 0u,
      SwizzleMode swizzle = SwizzleMode::k128B) noexcept {
    const uint64_t addr_field = static_cast<uint64_t>((smem_addr_bytes >> 4) & 0x3FFFu);
    const uint64_t lbo_field = static_cast<uint64_t>((leading_dim_bytes >> 4) & 0x3FFFu) << 16;
    const uint64_t sbo_field = static_cast<uint64_t>((stride_dim_bytes >> 4) & 0x3FFFu) << 32;
    const uint64_t base_field = static_cast<uint64_t>(base_offset & 0x7u) << 49;
    const uint64_t swiz_field = static_cast<uint64_t>(static_cast<uint8_t>(swizzle) & 0x3u) << 62;
    return TmemDescriptor{addr_field | lbo_field | sbo_field | base_field | swiz_field};
  }

  AFM_SM100A_HD constexpr uint32_t smem_addr_bytes() const noexcept {
    return static_cast<uint32_t>((raw & 0x3FFFu) << 4);
  }
  AFM_SM100A_HD constexpr uint32_t leading_dim_bytes() const noexcept {
    return static_cast<uint32_t>(((raw >> 16) & 0x3FFFu) << 4);
  }
  AFM_SM100A_HD constexpr uint32_t stride_dim_bytes() const noexcept {
    return static_cast<uint32_t>(((raw >> 32) & 0x3FFFu) << 4);
  }
  AFM_SM100A_HD constexpr uint8_t base_offset() const noexcept {
    return static_cast<uint8_t>((raw >> 49) & 0x7u);
  }
  AFM_SM100A_HD constexpr SwizzleMode swizzle() const noexcept {
    return static_cast<SwizzleMode>((raw >> 62) & 0x3u);
  }
};

// Validates TMEM column allocation size per B200 tcgen05 rules:
// power of two in [32, 512] aligned to 32 columns.
AFM_SM100A_HD constexpr bool is_valid_tmem_alloc_cols(uint32_t num_cols) noexcept {
  if (num_cols < kTmemMinAllocCols || num_cols > kTmemColsPerCta) return false;
  if ((num_cols & (kTmemAllocGranularity - 1u)) != 0u) return false;
  return (num_cols & (num_cols - 1u)) == 0u;
}

struct TmemAllocation {
  uint32_t base_addr;
  uint32_t num_cols;
  bool valid;
};

// TMEM alloc/dealloc/relinquish helpers: emit PTX ONLY on sm_100a nvcc device pass.
AFM_SM100A_DEVICE inline TmemAllocation tmem_alloc_cols(
    uint32_t* smem_addr_slot, uint32_t num_cols, bool use_2cta_group = true) noexcept {
  if (!smem_addr_slot || !is_valid_tmem_alloc_cols(num_cols)) {
    return TmemAllocation{0u, 0u, false};
  }
#if AFM_SM100A_EMIT_TCGEN05_PTX
  const uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_addr_slot));
  if (use_2cta_group) {
    asm volatile(
        "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :
        : "r"(smem_ptr), "r"(num_cols)
        : "memory");
  } else {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :
        : "r"(smem_ptr), "r"(num_cols)
        : "memory");
  }
  return TmemAllocation{*smem_addr_slot, num_cols, true};
#else
  (void)use_2cta_group;
  return TmemAllocation{0u, 0u, false};
#endif
}

AFM_SM100A_DEVICE inline void tmem_dealloc_cols(
    const TmemAllocation& alloc, bool use_2cta_group = true) noexcept {
  if (!alloc.valid || !is_valid_tmem_alloc_cols(alloc.num_cols)) return;
#if AFM_SM100A_EMIT_TCGEN05_PTX
  if (use_2cta_group) {
    asm volatile(
        "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n"
        :
        : "r"(alloc.base_addr), "r"(alloc.num_cols)
        : "memory");
  } else {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :
        : "r"(alloc.base_addr), "r"(alloc.num_cols)
        : "memory");
  }
#else
  (void)use_2cta_group;
#endif
}

AFM_SM100A_DEVICE inline void tmem_relinquish_alloc_permit(bool use_2cta_group = true) noexcept {
#if AFM_SM100A_EMIT_TCGEN05_PTX
  if (use_2cta_group) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n" ::: "memory");
  } else {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
#else
  (void)use_2cta_group;
#endif
}

// Compile-safe 2-CTA collaborative tcgen05 MMA dispatch probe.
// Returns true ONLY on genuine sm_100a device builds where PTX emission is active.
AFM_SM100A_DEVICE inline bool tcgen05_mma_2cta_supported() noexcept {
#if AFM_SM100A_EMIT_TCGEN05_PTX
  return true;
#else
  return false;
#endif
}

// ============================================================================
// 2-CTA Cluster Multicast Launch Configuration
// ============================================================================
struct ClusterLaunchConfig {
  uint32_t cluster_dim_x;
  uint32_t cluster_dim_y;
  uint32_t cluster_dim_z;
  bool use_multicast;
  uint16_t multicast_mask;
  bool enabled;
};

AFM_SM100A_HD constexpr ClusterLaunchConfig make_2cta_cluster_config(
    uint32_t arch_id, bool enable_multicast = true) noexcept {
  const ArchCaps caps = query_arch_caps(arch_id);
  if (!caps.has_2cta_cluster) {
    return ClusterLaunchConfig{1u, 1u, 1u, false, 0x0u, false};
  }
  return ClusterLaunchConfig{
      kCluster2CtaDimX,
      1u,
      1u,
      enable_multicast,
      enable_multicast ? static_cast<uint16_t>(0x3u) : static_cast<uint16_t>(0x1u),
      true,
  };
}

#if defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
inline bool populate_cuda_launch_attributes(
    const ClusterLaunchConfig& cfg,
    cudaLaunchConfig_t* launch_cfg,
    cudaLaunchAttribute* out_attr) noexcept {
  if (!launch_cfg || !out_attr) return false;
  if (!cfg.enabled) {
    launch_cfg->attrs = nullptr;
    launch_cfg->numAttrs = 0;
    return false;
  }
  out_attr->id = cudaLaunchAttributeClusterDimension;
  out_attr->val.clusterDim.x = cfg.cluster_dim_x;
  out_attr->val.clusterDim.y = cfg.cluster_dim_y;
  out_attr->val.clusterDim.z = cfg.cluster_dim_z;
  launch_cfg->attrs = out_attr;
  launch_cfg->numAttrs = 1;
  return true;
}
#endif

}  // namespace ariax_formers::sm100a
