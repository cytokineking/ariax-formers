// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
#pragma once

#include <cstdint>

#include "../abi/tc2_trunk_abi.h"

namespace tc2::trunk {

// Fixed-base-address external CUDA tape pool allocated OUTSIDE JAX BFC so
// mixed-lifetime XLA/head tensors cannot fragment large Evoformer/Extra-MSA tapes.
inline constexpr uint32_t kExternalTapeMaxSlots = 4u;
inline constexpr uint32_t kExternalTapeMaxDevices = 16u;
inline constexpr uint64_t kExternalTapeAlign = TC2_CACHE_ALIGN;
inline constexpr uint32_t kExternalTapeSlotMainEvo = 0u;
inline constexpr uint32_t kExternalTapeSlotExtraMsa = 1u;

// Distinct from TC2_RUNFLAG_EXPLICIT..TC2_RUNFLAG_TA_INLINE_BT (bits 0..6).
inline constexpr uint32_t kRunFlagExternalTape = (1u << 7);

struct Tc2ExternalTapeSlotInfo {
  uint64_t base_addr = 0ULL;
  uint64_t reserved_va_bytes = 0ULL;
  uint64_t mapped_bytes = 0ULL;
  uint64_t active_bytes = 0ULL;
  uint64_t plan_hash_u64 = 0ULL;
  uint64_t epoch = 0ULL;
  uint64_t token_dev_addr = 0ULL;
  uint8_t used_vmm = 0u;
  uint8_t reserved[7]{};
};

// Env flags read once lazily (never inside FFI hot paths or trunk_ffi.cpp).
bool external_tape_env_enabled() noexcept;
bool external_tape_vmm_env_enabled() noexcept;

// Pure CPU validation and overflow-checked growth math (shared by CUDA + host tests).
bool ext_tape_validate_request(int dev, uint32_t slot, uint64_t bytes) noexcept;
bool ext_tape_compute_growth(
    uint64_t cur_mapped,
    uint64_t requested,
    uint64_t gran,
    uint64_t max_va,
    uint64_t* out_new_total,
    uint64_t* out_delta) noexcept;

// Host-only reservation (called during warmup/trace time BEFORE XLA graph capture).
// Uses CUDA VMM (cuMemAddressReserve/cuMemCreate/cuMemMap) when available so base_addr
// stays permanently fixed while growing; falls back cleanly to cudaMalloc + epoch bump.
Tc2Status ext_tape_reserve(
    int dev,
    uint32_t slot,
    uint64_t bytes,
    uint64_t plan_hash_u64,
    uint64_t reserve_va_hint_bytes,
    Tc2ExternalTapeSlotInfo* out_info) noexcept;

// Capture-safe lookup (zero CUDA allocations, zero sync, zero getenv).
// Requires expected_epoch != 0 (no wildcard epoch matching).
Tc2Status ext_tape_lookup(
    int dev,
    uint32_t slot,
    uint64_t required_bytes,
    uint64_t expected_epoch,
    void** out_base_ptr,
    const void** out_token_dev_ptr,
    uint64_t* out_mapped_bytes) noexcept;

Tc2Status ext_tape_query(int dev, uint32_t slot, Tc2ExternalTapeSlotInfo* out_info) noexcept;

// Explicit release helpers (host-only; synchronizes device before freeing/unmapping).
Tc2Status ext_tape_release(int dev, uint32_t slot) noexcept;
Tc2Status ext_tape_release_device(int dev) noexcept;
Tc2Status ext_tape_release_all() noexcept;

}  // namespace tc2::trunk
