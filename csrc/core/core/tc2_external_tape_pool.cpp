// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2

#include "tc2_external_tape_pool.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#include "afm_env.hpp"
#include "tc2_raii.hpp"

#ifdef TC2_HAS_CUDA
#include <cuda_runtime.h>
#if defined(__linux__)
#include <cuda.h>
#include <dlfcn.h>
#endif
#endif

namespace tc2::trunk {
namespace {

#ifdef TC2_HAS_CUDA
constexpr uint64_t kExtTapeTokenMagic = 0x5443324558545450ULL;  // "TC2EXTTP"
constexpr uint64_t kTokenBufBytes = 256ULL;
#endif

inline bool env_not_false(const char* afm_name, const char* legacy_name) noexcept {
  const char* v = ariax_formers::afm_getenv(afm_name, legacy_name);
  if (v == nullptr || v[0] == '\0') return true;
  if (v[0] == '0' && v[1] == '\0') return false;
  if ((v[0] == 'f' || v[0] == 'F') &&
      (v[1] == 'a' || v[1] == 'A') &&
      (v[2] == 'l' || v[2] == 'L') &&
      (v[3] == 's' || v[3] == 'S') &&
      (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') {
    return false;
  }
  if ((v[0] == 'o' || v[0] == 'O') &&
      (v[1] == 'f' || v[1] == 'F') &&
      (v[2] == 'f' || v[2] == 'F') && v[3] == '\0') {
    return false;
  }
  if ((v[0] == 'n' || v[0] == 'N') &&
      (v[1] == 'o' || v[1] == 'O') && v[2] == '\0') {
    return false;
  }
  return true;
}

#if defined(TC2_HAS_CUDA) && defined(__linux__)

struct DriverVmmApi {
  void* lib = nullptr;
  bool tried = false;
  bool available = false;

  CUresult (*cu_init)(unsigned int) = nullptr;
  CUresult (*cu_device_get)(CUdevice*, int) = nullptr;
  CUresult (*cu_device_get_attr)(int*, CUdevice_attribute, CUdevice) = nullptr;
  CUresult (*cu_mem_granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
  CUresult (*cu_mem_addr_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
  CUresult (*cu_mem_addr_free)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cu_mem_create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult (*cu_mem_map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
  CUresult (*cu_mem_unmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cu_mem_release)(CUmemGenericAllocationHandle) = nullptr;
  CUresult (*cu_mem_set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
  CUresult (*cu_mem_get_info)(size_t*, size_t*) = nullptr;

  bool load_once() noexcept {
    if (tried) return available;
    tried = true;
    lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    auto sym = [&](const char* name) -> void* { return dlsym(lib, name); };
    cu_init = reinterpret_cast<decltype(cu_init)>(sym("cuInit"));
    cu_device_get = reinterpret_cast<decltype(cu_device_get)>(sym("cuDeviceGet"));
    cu_device_get_attr = reinterpret_cast<decltype(cu_device_get_attr)>(sym("cuDeviceGetAttribute"));
    cu_mem_granularity = reinterpret_cast<decltype(cu_mem_granularity)>(sym("cuMemGetAllocationGranularity"));
    cu_mem_addr_reserve = reinterpret_cast<decltype(cu_mem_addr_reserve)>(sym("cuMemAddressReserve"));
    cu_mem_addr_free = reinterpret_cast<decltype(cu_mem_addr_free)>(sym("cuMemAddressFree"));
    cu_mem_create = reinterpret_cast<decltype(cu_mem_create)>(sym("cuMemCreate"));
    cu_mem_map = reinterpret_cast<decltype(cu_mem_map)>(sym("cuMemMap"));
    cu_mem_unmap = reinterpret_cast<decltype(cu_mem_unmap)>(sym("cuMemUnmap"));
    cu_mem_release = reinterpret_cast<decltype(cu_mem_release)>(sym("cuMemRelease"));
    cu_mem_set_access = reinterpret_cast<decltype(cu_mem_set_access)>(sym("cuMemSetAccess"));
    cu_mem_get_info = reinterpret_cast<decltype(cu_mem_get_info)>(sym("cuMemGetInfo_v2"));
    if (!cu_mem_get_info) {
      cu_mem_get_info = reinterpret_cast<decltype(cu_mem_get_info)>(sym("cuMemGetInfo"));
    }
    if (!cu_init || !cu_device_get || !cu_device_get_attr || !cu_mem_granularity ||
        !cu_mem_addr_reserve || !cu_mem_addr_free || !cu_mem_create ||
        !cu_mem_map || !cu_mem_unmap || !cu_mem_release || !cu_mem_set_access) {
      return false;
    }
    if (cu_init(0u) != CUDA_SUCCESS) {
      return false;
    }
    available = true;
    return true;
  }
};

struct VmmChunk {
  CUmemGenericAllocationHandle handle = 0;
  uint64_t offset = 0ULL;
  uint64_t bytes = 0ULL;
};

#endif  // TC2_HAS_CUDA && __linux__

struct SlotState {
  UniqueDeviceMem malloc_buf;
  void* base_ptr = nullptr;
  uint64_t reserved_va_bytes = 0ULL;
  uint64_t mapped_bytes = 0ULL;
  uint64_t active_bytes = 0ULL;
  uint64_t plan_hash_u64 = 0ULL;
  uint64_t epoch = 0ULL;
  uint64_t gran_bytes = kExternalTapeAlign;
  UniqueDeviceMem token_buf;
  void* token_dev_ptr = nullptr;
  bool used_vmm = false;
#if defined(TC2_HAS_CUDA) && defined(__linux__)
  std::vector<VmmChunk> vmm_chunks;
#endif

  [[nodiscard]] Tc2ExternalTapeSlotInfo to_info() const noexcept {
    Tc2ExternalTapeSlotInfo info{};
    info.base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_ptr));
    info.reserved_va_bytes = reserved_va_bytes;
    info.mapped_bytes = mapped_bytes;
    info.active_bytes = active_bytes;
    info.plan_hash_u64 = plan_hash_u64;
    info.epoch = epoch;
    info.token_dev_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(token_dev_ptr));
    info.used_vmm = used_vmm ? 1u : 0u;
    return info;
  }
};

struct PoolState {
  std::mutex mu;
  std::array<std::array<SlotState, kExternalTapeMaxSlots>, kExternalTapeMaxDevices> slots{};
#if defined(TC2_HAS_CUDA) && defined(__linux__)
  DriverVmmApi vmm;
#endif
};

// Heap-allocated singleton avoids calling CUDA teardown after driver unload at exit.
PoolState& pool_state() noexcept {
  static PoolState* s = new PoolState();
  return *s;
}

#ifdef TC2_HAS_CUDA

struct ScopedCudaDevice {
  int orig_dev = -1;
  bool switched = false;
  bool ok = true;

  explicit ScopedCudaDevice(int target_dev) noexcept {
    if (cudaGetDevice(&orig_dev) != cudaSuccess) {
      ok = false;
      return;
    }
    if (orig_dev != target_dev) {
      if (cudaSetDevice(target_dev) != cudaSuccess) {
        ok = false;
        return;
      }
      switched = true;
    }
  }

  ~ScopedCudaDevice() noexcept {
    if (switched && orig_dev >= 0) {
      (void)cudaSetDevice(orig_dev);
    }
  }

  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

Tc2Status ensure_token_buf(SlotState& st, uint32_t slot) noexcept {
  if (st.token_dev_ptr != nullptr) return TC2_OK;
  UniqueDeviceMem tok;
  const cudaError_t err = UniqueDeviceMem::allocate(&tok, static_cast<size_t>(kTokenBufBytes));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return (err == cudaErrorMemoryAllocation) ? TC2_ERR_OOM : TC2_ERR_CUDA;
  }
  const uint64_t magic = kExtTapeTokenMagic ^ static_cast<uint64_t>(slot);
  const cudaError_t cpy = cudaMemcpy(tok.get(), &magic, sizeof(magic), cudaMemcpyHostToDevice);
  if (cpy != cudaSuccess) {
    tok.reset();
    (void)cudaGetLastError();
    return TC2_ERR_CUDA;
  }
  st.token_dev_ptr = tok.get();
  st.token_buf = std::move(tok);
  return TC2_OK;
}

Tc2Status release_slot_locked(PoolState& ps, int dev, SlotState& st) noexcept {
  (void)ps;
  if (st.base_ptr == nullptr && st.token_dev_ptr == nullptr) {
    st.reserved_va_bytes = 0ULL;
    st.mapped_bytes = 0ULL;
    st.active_bytes = 0ULL;
    st.plan_hash_u64 = 0ULL;
    st.used_vmm = false;
    return TC2_OK;
  }
  ScopedCudaDevice guard(dev);
  if (!guard.ok) {
    return TC2_ERR_CUDA;
  }
  const cudaError_t sync_err = cudaDeviceSynchronize();
  if (sync_err == cudaErrorCudartUnloading) {
    return TC2_OK;
  }
  if (sync_err != cudaSuccess) {
    (void)cudaGetLastError();
    return TC2_ERR_CUDA;
  }
  Tc2Status rel_st = TC2_OK;
#if defined(__linux__)
  if (st.used_vmm && ps.vmm.available) {
    const CUdeviceptr va = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(st.base_ptr));
    while (!st.vmm_chunks.empty()) {
      const VmmChunk ch = st.vmm_chunks.back();
      if (ch.bytes > 0ULL &&
          ps.vmm.cu_mem_unmap(va + ch.offset, static_cast<size_t>(ch.bytes)) != CUDA_SUCCESS) {
        rel_st = TC2_ERR_CUDA;
        break;
      }
      if (ps.vmm.cu_mem_release(ch.handle) != CUDA_SUCCESS) {
        rel_st = TC2_ERR_CUDA;
        break;
      }
      st.vmm_chunks.pop_back();
      st.mapped_bytes = (st.mapped_bytes >= ch.bytes) ? (st.mapped_bytes - ch.bytes) : 0ULL;
    }
    if (rel_st == TC2_OK && st.reserved_va_bytes > 0ULL) {
      if (ps.vmm.cu_mem_addr_free(va, static_cast<size_t>(st.reserved_va_bytes)) != CUDA_SUCCESS) {
        rel_st = TC2_ERR_CUDA;
      } else {
        st.reserved_va_bytes = 0ULL;
        st.base_ptr = nullptr;
      }
    }
  } else if (st.used_vmm) {
    rel_st = TC2_ERR_CUDA;
  } else if (st.malloc_buf) {
    st.malloc_buf.reset();
    st.base_ptr = nullptr;
    st.mapped_bytes = 0ULL;
  }
#else
  if (st.malloc_buf) {
    st.malloc_buf.reset();
    st.base_ptr = nullptr;
    st.mapped_bytes = 0ULL;
  }
#endif
  if (rel_st != TC2_OK) {
    (void)cudaGetLastError();
    return rel_st;
  }
  if (st.token_buf) {
    st.token_buf.reset();
  }
  (void)cudaGetLastError();
  st.base_ptr = nullptr;
  st.reserved_va_bytes = 0ULL;
  st.mapped_bytes = 0ULL;
  st.active_bytes = 0ULL;
  st.plan_hash_u64 = 0ULL;
  st.gran_bytes = kExternalTapeAlign;
  st.token_dev_ptr = nullptr;
  st.used_vmm = false;
  // Bump epoch so any stale captured graph referencing the released address fails closed.
  ++st.epoch;
  return TC2_OK;
}

#if defined(__linux__)
Tc2Status reserve_vmm_locked(
    PoolState& ps,
    int dev,
    uint32_t slot,
    SlotState& st,
    uint64_t bytes,
    uint64_t reserve_va_hint_bytes,
    bool* out_tried_vmm) noexcept {
  *out_tried_vmm = false;
  if (!external_tape_vmm_env_enabled() || !ps.vmm.load_once()) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  CUdevice cu_dev = 0;
  if (ps.vmm.cu_device_get(&cu_dev, dev) != CUDA_SUCCESS) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  int vmm_supported = 0;
  if (ps.vmm.cu_device_get_attr(
          &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
      vmm_supported == 0) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  size_t gran_sz = 0;
  if (ps.vmm.cu_mem_granularity(&gran_sz, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
      gran_sz == 0) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  uint64_t gran = static_cast<uint64_t>(gran_sz);
  if (gran < kExternalTapeAlign) {
    gran = kExternalTapeAlign;
  }
  if ((gran & (gran - 1ULL)) != 0ULL) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  *out_tried_vmm = true;

  const Tc2Status pre_tst = ensure_token_buf(st, slot);
  if (pre_tst != TC2_OK) return pre_tst;

  const bool fresh_va = (st.base_ptr == nullptr);
  if (fresh_va) {
    size_t free_b = 0, total_b = 0;
    if (ps.vmm.cu_mem_get_info && ps.vmm.cu_mem_get_info(&free_b, &total_b) != CUDA_SUCCESS) {
      if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return TC2_ERR_CUDA;
      }
    }
    uint64_t va_req = (reserve_va_hint_bytes > 0ULL) ? reserve_va_hint_bytes : static_cast<uint64_t>(total_b);
    if (va_req < static_cast<uint64_t>(total_b)) {
      va_req = static_cast<uint64_t>(total_b);
    }
    if (va_req < bytes) {
      va_req = bytes;
    }
    uint64_t va_aligned = 0ULL;
    if (!CheckedOffset::checked_align_up(va_req, gran, &va_aligned)) {
      return TC2_ERR_OVERFLOW;
    }
    CUdeviceptr va = 0;
    const CUresult rres = ps.vmm.cu_mem_addr_reserve(
        &va, static_cast<size_t>(va_aligned), static_cast<size_t>(gran), 0, 0ULL);
    if (rres != CUDA_SUCCESS || va == 0 || (static_cast<uint64_t>(va) & (kExternalTapeAlign - 1ULL)) != 0ULL) {
      if (va != 0) (void)ps.vmm.cu_mem_addr_free(va, static_cast<size_t>(va_aligned));
      return (rres == CUDA_ERROR_OUT_OF_MEMORY) ? TC2_ERR_OOM : TC2_ERR_UNSUPPORTED_ARCH;
    }
    st.base_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
    st.reserved_va_bytes = va_aligned;
    st.mapped_bytes = 0ULL;
    st.gran_bytes = gran;
    st.used_vmm = true;
    ++st.epoch;
  }

  auto rollback_fresh_va = [&]() noexcept {
    if (fresh_va && st.mapped_bytes == 0ULL && st.base_ptr != nullptr) {
      const CUdeviceptr va = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(st.base_ptr));
      (void)ps.vmm.cu_mem_addr_free(va, static_cast<size_t>(st.reserved_va_bytes));
      st.base_ptr = nullptr;
      st.reserved_va_bytes = 0ULL;
      st.used_vmm = false;
      ++st.epoch;
    }
  };

  uint64_t new_total = 0ULL;
  uint64_t delta = 0ULL;
  if (!ext_tape_compute_growth(st.mapped_bytes, bytes, st.gran_bytes, st.reserved_va_bytes, &new_total, &delta)) {
    rollback_fresh_va();
    return TC2_ERR_OOM;
  }
  if (delta > 0ULL) {
    // Reserve vector storage before mapping so push_back cannot throw inside noexcept.
    try {
      st.vmm_chunks.reserve(st.vmm_chunks.size() + 1u);
    } catch (...) {
      rollback_fresh_va();
      return TC2_ERR_OOM;
    }
    CUmemGenericAllocationHandle handle = 0;
    const CUresult rc = ps.vmm.cu_mem_create(&handle, static_cast<size_t>(delta), &prop, 0ULL);
    if (rc != CUDA_SUCCESS) {
      rollback_fresh_va();
      // Never disturb already-mapped [0, st.mapped_bytes) on failure.
      return (rc == CUDA_ERROR_OUT_OF_MEMORY) ? TC2_ERR_OOM : TC2_ERR_CUDA;
    }
    const CUdeviceptr map_addr =
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(st.base_ptr)) + st.mapped_bytes;
    const CUresult rm = ps.vmm.cu_mem_map(map_addr, static_cast<size_t>(delta), 0, handle, 0ULL);
    if (rm != CUDA_SUCCESS) {
      (void)ps.vmm.cu_mem_release(handle);
      rollback_fresh_va();
      return (rm == CUDA_ERROR_OUT_OF_MEMORY) ? TC2_ERR_OOM : TC2_ERR_CUDA;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const CUresult ra = ps.vmm.cu_mem_set_access(map_addr, static_cast<size_t>(delta), &access, 1);
    if (ra != CUDA_SUCCESS) {
      (void)ps.vmm.cu_mem_unmap(map_addr, static_cast<size_t>(delta));
      (void)ps.vmm.cu_mem_release(handle);
      rollback_fresh_va();
      return TC2_ERR_CUDA;
    }
    st.vmm_chunks.push_back(VmmChunk{handle, st.mapped_bytes, delta});
    st.mapped_bytes = new_total;
  }
  return TC2_OK;
}
#endif  // __linux__

Tc2Status reserve_cudamalloc_locked(
    PoolState& ps,
    uint32_t slot,
    SlotState& st,
    uint64_t bytes) noexcept {
  (void)ps;
  uint64_t req_aligned = 0ULL;
  if (!CheckedOffset::checked_align_up(bytes, kExternalTapeAlign, &req_aligned)) {
    return TC2_ERR_OVERFLOW;
  }
  const Tc2Status pre_tst = ensure_token_buf(st, slot);
  if (pre_tst != TC2_OK) return pre_tst;
  if (st.base_ptr != nullptr && req_aligned <= st.mapped_bytes) {
    return TC2_OK;
  }
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return TC2_ERR_CUDA;
  }
  // Allocate replacement BEFORE freeing the old buffer so a failed growth
  // never leaves an existing slot/graph pointing at freed memory.
  if (req_aligned > static_cast<uint64_t>(free_b)) {
    return TC2_ERR_OOM;
  }
  UniqueDeviceMem next;
  const cudaError_t err = UniqueDeviceMem::allocate(&next, static_cast<size_t>(req_aligned));
  if (err != cudaSuccess || !next ||
      (reinterpret_cast<uintptr_t>(next.get()) & (kExternalTapeAlign - 1ULL)) != 0ULL) {
    next.reset();
    (void)cudaGetLastError();
    return (err == cudaErrorMemoryAllocation) ? TC2_ERR_OOM : TC2_ERR_CUDA;
  }
  if (st.base_ptr != nullptr) {
    const cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
      next.reset();
      (void)cudaGetLastError();
      return TC2_ERR_CUDA;
    }
    st.malloc_buf.reset();
  }
  st.base_ptr = next.get();
  st.malloc_buf = std::move(next);
  st.reserved_va_bytes = 0ULL;
  st.mapped_bytes = req_aligned;
  st.gran_bytes = kExternalTapeAlign;
  st.used_vmm = false;
  ++st.epoch;
  return TC2_OK;
}

#endif  // TC2_HAS_CUDA

}  // namespace

bool external_tape_env_enabled() noexcept {
  return env_not_false("AFM_EXTERNAL_TAPE", "TC2_TRUNK_EXTERNAL_TAPE");
}

bool external_tape_vmm_env_enabled() noexcept {
  return env_not_false("AFM_EXTERNAL_TAPE_VMM", "TC2_TRUNK_EXTERNAL_TAPE_VMM");
}

bool ext_tape_validate_request(int dev, uint32_t slot, uint64_t bytes) noexcept {
  return dev >= 0 && static_cast<uint32_t>(dev) < kExternalTapeMaxDevices &&
         slot < kExternalTapeMaxSlots && bytes > 0ULL;
}

bool ext_tape_compute_growth(
    uint64_t cur_mapped,
    uint64_t requested,
    uint64_t gran,
    uint64_t max_va,
    uint64_t* out_new_total,
    uint64_t* out_delta) noexcept {
  if (out_new_total == nullptr || out_delta == nullptr || gran == 0ULL ||
      (gran & (gran - 1ULL)) != 0ULL) {
    return false;
  }
  uint64_t req_aligned = 0ULL;
  if (!CheckedOffset::checked_align_up(requested, gran, &req_aligned)) {
    return false;
  }
  if (req_aligned <= cur_mapped) {
    *out_new_total = cur_mapped;
    *out_delta = 0ULL;
    return true;
  }
  if (max_va > 0ULL && req_aligned > max_va) {
    return false;
  }
  *out_new_total = req_aligned;
  *out_delta = req_aligned - cur_mapped;
  return true;
}

Tc2Status ext_tape_reserve(
    int dev,
    uint32_t slot,
    uint64_t bytes,
    uint64_t plan_hash_u64,
    uint64_t reserve_va_hint_bytes,
    Tc2ExternalTapeSlotInfo* out_info) noexcept {
  if (!ext_tape_validate_request(dev, slot, bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
#ifndef TC2_HAS_CUDA
  (void)plan_hash_u64;
  (void)reserve_va_hint_bytes;
  if (out_info != nullptr) *out_info = Tc2ExternalTapeSlotInfo{};
  return TC2_ERR_UNSUPPORTED_ARCH;
#else
  PoolState& ps = pool_state();
  std::lock_guard<std::mutex> lock(ps.mu);
  ScopedCudaDevice guard(dev);
  if (!guard.ok) return TC2_ERR_CUDA;

  SlotState& st = ps.slots[static_cast<size_t>(dev)][static_cast<size_t>(slot)];
  if (st.base_ptr != nullptr && bytes <= st.mapped_bytes) {
    const Tc2Status tst = ensure_token_buf(st, slot);
    if (tst != TC2_OK) return tst;
    st.active_bytes = bytes;
    if (plan_hash_u64 != 0ULL) st.plan_hash_u64 = plan_hash_u64;
    if (out_info != nullptr) *out_info = st.to_info();
    return TC2_OK;
  }

  Tc2Status res = TC2_ERR_UNSUPPORTED_ARCH;
#if defined(__linux__)
  if (st.base_ptr == nullptr || st.used_vmm) {
    bool tried_vmm = false;
    res = reserve_vmm_locked(ps, dev, slot, st, bytes, reserve_va_hint_bytes, &tried_vmm);
    if (res == TC2_OK) {
      st.active_bytes = bytes;
      if (plan_hash_u64 != 0ULL) st.plan_hash_u64 = plan_hash_u64;
      if (out_info != nullptr) *out_info = st.to_info();
      return TC2_OK;
    }
    if (st.used_vmm) {
      // Never switch a live VMM slot to the cudaMalloc backend or tear it down.
      return res;
    }
    (void)tried_vmm;
  }
#else
  (void)reserve_va_hint_bytes;
#endif
  res = reserve_cudamalloc_locked(ps, slot, st, bytes);
  if (res != TC2_OK) return res;
  st.active_bytes = bytes;
  if (plan_hash_u64 != 0ULL) st.plan_hash_u64 = plan_hash_u64;
  if (out_info != nullptr) *out_info = st.to_info();
  return TC2_OK;
#endif
}

Tc2Status ext_tape_lookup(
    int dev,
    uint32_t slot,
    uint64_t required_bytes,
    uint64_t expected_epoch,
    void** out_base_ptr,
    const void** out_token_dev_ptr,
    uint64_t* out_mapped_bytes) noexcept {
  if (!ext_tape_validate_request(dev, slot, required_bytes) || out_base_ptr == nullptr ||
      expected_epoch == 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  PoolState& ps = pool_state();
  std::lock_guard<std::mutex> lock(ps.mu);
  const SlotState& st = ps.slots[static_cast<size_t>(dev)][static_cast<size_t>(slot)];
  if (st.base_ptr == nullptr || st.mapped_bytes < required_bytes) {
    return TC2_ERR_OOM;
  }
  if (st.epoch != expected_epoch) {
    return TC2_ERR_CAPTURE_UNSAFE;
  }
  if ((reinterpret_cast<uintptr_t>(st.base_ptr) & (kExternalTapeAlign - 1ULL)) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  if (out_token_dev_ptr != nullptr) {
    if (st.token_dev_ptr == nullptr) return TC2_ERR_INVALID_ARG;
    *out_token_dev_ptr = st.token_dev_ptr;
  }
  *out_base_ptr = st.base_ptr;
  if (out_mapped_bytes != nullptr) {
    *out_mapped_bytes = st.mapped_bytes;
  }
  return TC2_OK;
}

Tc2Status ext_tape_query(int dev, uint32_t slot, Tc2ExternalTapeSlotInfo* out_info) noexcept {
  if (dev < 0 || static_cast<uint32_t>(dev) >= kExternalTapeMaxDevices ||
      slot >= kExternalTapeMaxSlots || out_info == nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  PoolState& ps = pool_state();
  std::lock_guard<std::mutex> lock(ps.mu);
  *out_info = ps.slots[static_cast<size_t>(dev)][static_cast<size_t>(slot)].to_info();
  return TC2_OK;
}

Tc2Status ext_tape_release(int dev, uint32_t slot) noexcept {
  if (dev < 0 || static_cast<uint32_t>(dev) >= kExternalTapeMaxDevices ||
      slot >= kExternalTapeMaxSlots) {
    return TC2_ERR_INVALID_ARG;
  }
#ifndef TC2_HAS_CUDA
  return TC2_OK;
#else
  PoolState& ps = pool_state();
  std::lock_guard<std::mutex> lock(ps.mu);
  return release_slot_locked(ps, dev, ps.slots[static_cast<size_t>(dev)][static_cast<size_t>(slot)]);
#endif
}

Tc2Status ext_tape_release_device(int dev) noexcept {
  if (dev < 0 || static_cast<uint32_t>(dev) >= kExternalTapeMaxDevices) {
    return TC2_ERR_INVALID_ARG;
  }
#ifndef TC2_HAS_CUDA
  return TC2_OK;
#else
  PoolState& ps = pool_state();
  std::lock_guard<std::mutex> lock(ps.mu);
  Tc2Status first_err = TC2_OK;
  for (uint32_t slot = 0u; slot < kExternalTapeMaxSlots; ++slot) {
    const Tc2Status st = release_slot_locked(ps, dev, ps.slots[static_cast<size_t>(dev)][static_cast<size_t>(slot)]);
    if (st != TC2_OK && first_err == TC2_OK) first_err = st;
  }
  return first_err;
#endif
}

Tc2Status ext_tape_release_all() noexcept {
#ifndef TC2_HAS_CUDA
  return TC2_OK;
#else
  PoolState& ps = pool_state();
  std::lock_guard<std::mutex> lock(ps.mu);
  Tc2Status first_err = TC2_OK;
  for (int dev = 0; dev < static_cast<int>(kExternalTapeMaxDevices); ++dev) {
    for (uint32_t slot = 0u; slot < kExternalTapeMaxSlots; ++slot) {
      const Tc2Status st = release_slot_locked(ps, dev, ps.slots[static_cast<size_t>(dev)][static_cast<size_t>(slot)]);
      if (st != TC2_OK && first_err == TC2_OK) first_err = st;
    }
  }
  return first_err;
#endif
}

}  // namespace tc2::trunk
