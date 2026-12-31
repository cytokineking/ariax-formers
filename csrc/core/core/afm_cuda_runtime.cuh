// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Native CUDA runtime and cuBLAS handle pooling helpers for Ariax Formers.
// Requires only <cuda_runtime.h>, <cublas_v2.h>, and standard C++ headers
// (no CUDA Driver API <cuda.h> dependency).

#ifndef AFM_CUDA_RUNTIME_CUH_
#define AFM_CUDA_RUNTIME_CUH_

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace afm::cuda {

inline constexpr size_t kCublasWsBytes = 32ULL << 20;

namespace detail {

inline constexpr size_t kCaptureHandleSlots = 2;

struct DeviceScope {
  int prev_dev = -1;
  bool switched = false;
  cudaError_t err = cudaSuccess;

  explicit DeviceScope(int target_dev) noexcept {
    err = cudaGetDevice(&prev_dev);
    if (err != cudaSuccess) return;
    if (prev_dev != target_dev) {
      err = cudaSetDevice(target_dev);
      if (err != cudaSuccess) return;
      switched = true;
    }
  }

  bool ok() const noexcept { return err == cudaSuccess; }
  cudaError_t error() const noexcept { return err; }

  cudaError_t restore() noexcept {
    if (!switched) return cudaSuccess;
    switched = false;
    return cudaSetDevice(prev_dev);
  }

  ~DeviceScope() noexcept {
    if (switched) {
      (void)cudaSetDevice(prev_dev);
    }
  }

  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;
};

struct EagerHandleEntry {
  std::mutex mu;
  cublasHandle_t handle = nullptr;
};

struct CaptureHandleSlot {
  std::mutex mu;
  cublasHandle_t handle = nullptr;
  bool warmed = false;
};

struct DeviceCublasState {
  std::mutex eager_mu;
  std::unordered_map<uintptr_t, EagerHandleEntry*> eager_handles;
  CaptureHandleSlot capture_slots[kCaptureHandleSlots];
};

struct CublasRegistry {
  std::mutex mu;
  std::unordered_map<int, DeviceCublasState*> devices;
};

// Intentionally leaked singletons avoid CUDA static-destruction races at exit.
inline CublasRegistry& cublas_registry() {
  static CublasRegistry* const reg = new CublasRegistry();
  return *reg;
}

inline DeviceCublasState& device_cublas_state(int dev) {
  CublasRegistry& reg = cublas_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  DeviceCublasState*& state = reg.devices[dev];
  if (state == nullptr) {
    state = new DeviceCublasState();
  }
  return *state;
}

struct SmemCacheKey {
  int device;
  uintptr_t kernel;
  int bytes;

  bool operator==(const SmemCacheKey& other) const noexcept {
    return device == other.device && kernel == other.kernel && bytes == other.bytes;
  }
};

struct SmemCacheKeyHash {
  size_t operator()(const SmemCacheKey& key) const noexcept {
    size_t h = std::hash<int>{}(key.device);
    h ^= std::hash<uintptr_t>{}(key.kernel) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct SmemCache {
  std::mutex mu;
  std::unordered_set<SmemCacheKey, SmemCacheKeyHash> entries;
};

inline SmemCache& smem_cache() {
  static SmemCache* const cache = new SmemCache();
  return *cache;
}

struct SmCountCache {
  std::mutex mu;
  std::unordered_map<int, int> counts;
};

inline SmCountCache& sm_count_cache() {
  static SmCountCache* const cache = new SmCountCache();
  return *cache;
}

template <typename Kernel>
inline uintptr_t kernel_ptr_key(Kernel kernel) noexcept {
  static_assert(sizeof(Kernel) <= sizeof(uintptr_t), "Kernel handle exceeds uintptr_t");
  uintptr_t key = 0;
  std::memcpy(&key, &kernel, sizeof(Kernel));
  return key;
}

}  // namespace detail

class ScopedCublasHandle {
 public:
  ScopedCublasHandle(int device, cudaStream_t stream, void* workspace = nullptr) {
    if (device < 0) return;
    if (workspace != nullptr) {
      acquire_capture_slot(device, stream, workspace);
    } else {
      acquire_eager(device, stream);
    }
  }

  ~ScopedCublasHandle() noexcept {
    if (locked_mu_ != nullptr) {
      locked_mu_->unlock();
    }
  }

  ScopedCublasHandle(const ScopedCublasHandle&) = delete;
  ScopedCublasHandle& operator=(const ScopedCublasHandle&) = delete;

  cublasHandle_t get() const noexcept { return handle_; }

  static cudaError_t warmup(int dev) {
    if (dev < 0) return cudaErrorInvalidDevice;

    detail::DeviceScope dev_scope(dev);
    if (!dev_scope.ok()) return dev_scope.error();

    detail::DeviceCublasState& ds = detail::device_cublas_state(dev);
    bool need_warmup = false;
    for (size_t i = 0; i < detail::kCaptureHandleSlots; ++i) {
      std::lock_guard<std::mutex> lock(ds.capture_slots[i].mu);
      if (ds.capture_slots[i].handle == nullptr || !ds.capture_slots[i].warmed) {
        need_warmup = true;
      }
    }
    if (!need_warmup) {
      return dev_scope.restore();
    }

    constexpr size_t kMatDim = 16;
    constexpr size_t kMatBytes = kMatDim * kMatDim * 2ULL;  // BF16 = 2 bytes
    constexpr size_t kTempBytes = kCublasWsBytes + 3ULL * kMatBytes;

    struct TempResources {
      cudaStream_t stream = nullptr;
      void* buf = nullptr;

      cudaError_t release() noexcept {
        cudaError_t clean_err = cudaSuccess;
        if (stream != nullptr) {
          const cudaError_t sync_err = cudaStreamSynchronize(stream);
          if (clean_err == cudaSuccess) clean_err = sync_err;
        }
        if (buf != nullptr) {
          const cudaError_t free_err = cudaFree(buf);
          if (clean_err == cudaSuccess) clean_err = free_err;
          buf = nullptr;
        }
        if (stream != nullptr) {
          const cudaError_t destroy_err = cudaStreamDestroy(stream);
          if (clean_err == cudaSuccess) clean_err = destroy_err;
          stream = nullptr;
        }
        return clean_err;
      }

      ~TempResources() noexcept { (void)release(); }

      TempResources() = default;
      TempResources(const TempResources&) = delete;
      TempResources& operator=(const TempResources&) = delete;
    } temp;

    cudaError_t err = cudaStreamCreateWithFlags(&temp.stream, cudaStreamNonBlocking);
    if (err == cudaSuccess) {
      err = cudaMalloc(&temp.buf, kTempBytes);
    }
    if (err != cudaSuccess) {
      (void)temp.release();
      (void)dev_scope.restore();
      return err;
    }

    auto* base = static_cast<unsigned char*>(temp.buf);
    void* ws = base;
    void* mat_a = base + kCublasWsBytes;
    void* mat_b = base + kCublasWsBytes + kMatBytes;
    void* mat_c = base + kCublasWsBytes + 2ULL * kMatBytes;

    err = cudaMemsetAsync(mat_a, 0, 3ULL * kMatBytes, temp.stream);
    if (err != cudaSuccess) {
      (void)temp.release();
      (void)dev_scope.restore();
      return err;
    }

    for (size_t i = 0; i < detail::kCaptureHandleSlots; ++i) {
      std::lock_guard<std::mutex> lock(ds.capture_slots[i].mu);
      detail::CaptureHandleSlot& slot = ds.capture_slots[i];
      if (slot.handle != nullptr && slot.warmed) continue;

      if (slot.handle == nullptr) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS || h == nullptr) {
          err = cudaErrorUnknown;
          break;
        }
        slot.handle = h;
      }

      // Bind stream before workspace because cublasSetStream resets workspace association.
      cublasStatus_t cs = cublasSetStream(slot.handle, temp.stream);
      if (cs == CUBLAS_STATUS_SUCCESS) {
        cs = cublasSetWorkspace(slot.handle, ws, kCublasWsBytes);
      }
      if (cs == CUBLAS_STATUS_SUCCESS) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cs = cublasGemmEx(
            slot.handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            static_cast<int>(kMatDim), static_cast<int>(kMatDim), static_cast<int>(kMatDim),
            &alpha,
            mat_a, CUDA_R_16BF, static_cast<int>(kMatDim),
            mat_b, CUDA_R_16BF, static_cast<int>(kMatDim),
            &beta,
            mat_c, CUDA_R_16BF, static_cast<int>(kMatDim),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      }
      const cudaError_t sync_err =
          (cs == CUBLAS_STATUS_SUCCESS) ? cudaStreamSynchronize(temp.stream) : cudaSuccess;

      (void)cublasSetWorkspace(slot.handle, nullptr, 0);
      (void)cublasSetStream(slot.handle, nullptr);

      if (cs != CUBLAS_STATUS_SUCCESS) {
        err = cudaErrorUnknown;
        break;
      }
      if (sync_err != cudaSuccess) {
        err = sync_err;
        break;
      }
      slot.warmed = true;
    }

    const cudaError_t clean_err = temp.release();
    const cudaError_t rest_err = dev_scope.restore();
    if (err != cudaSuccess) return err;
    if (clean_err != cudaSuccess) return clean_err;
    return rest_err;
  }

 private:
  void release_on_error() noexcept {
    handle_ = nullptr;
    if (locked_mu_ != nullptr) {
      locked_mu_->unlock();
      locked_mu_ = nullptr;
    }
  }

  void acquire_eager(int device, cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
      return;
    }

    detail::DeviceCublasState& ds = detail::device_cublas_state(device);
    detail::EagerHandleEntry* entry = nullptr;
    {
      std::lock_guard<std::mutex> map_lock(ds.eager_mu);
      const uintptr_t stream_key = reinterpret_cast<uintptr_t>(stream);
      auto it = ds.eager_handles.find(stream_key);
      if (it == ds.eager_handles.end()) {
        entry = new detail::EagerHandleEntry();
        ds.eager_handles.emplace(stream_key, entry);
      } else {
        entry = it->second;
      }
    }

    entry->mu.lock();
    locked_mu_ = &entry->mu;

    if (entry->handle == nullptr) {
      detail::DeviceScope dev_scope(device);
      if (!dev_scope.ok()) {
        release_on_error();
        return;
      }
      cublasHandle_t h = nullptr;
      if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS || h == nullptr) {
        release_on_error();
        return;
      }
      if (cublasSetStream(h, stream) != CUBLAS_STATUS_SUCCESS) {
        (void)cublasDestroy(h);
        release_on_error();
        return;
      }
      entry->handle = h;
    } else if (cublasSetStream(entry->handle, stream) != CUBLAS_STATUS_SUCCESS) {
      release_on_error();
      return;
    }

    handle_ = entry->handle;
  }

  void acquire_capture_slot(int device, cudaStream_t stream, void* workspace) {
    detail::DeviceCublasState& ds = detail::device_cublas_state(device);
    const uintptr_t stream_addr = reinterpret_cast<uintptr_t>(stream);
    const size_t slot_idx = ((stream_addr >> 4) ^ (stream_addr >> 12)) % detail::kCaptureHandleSlots;
    detail::CaptureHandleSlot& slot = ds.capture_slots[slot_idx];

    slot.mu.lock();
    locked_mu_ = &slot.mu;

    if (!slot.warmed || slot.handle == nullptr) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
          cap_status != cudaStreamCaptureStatusNone) {
        release_on_error();
        return;
      }
      if (slot.handle == nullptr) {
        detail::DeviceScope dev_scope(device);
        if (!dev_scope.ok()) {
          release_on_error();
          return;
        }
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS || h == nullptr) {
          release_on_error();
          return;
        }
        slot.handle = h;
      }
    }

    // Re-bind stream before workspace because cublasSetStream resets workspace association.
    if (cublasSetStream(slot.handle, stream) != CUBLAS_STATUS_SUCCESS) {
      release_on_error();
      return;
    }
    if (cublasSetWorkspace(slot.handle, workspace, kCublasWsBytes) != CUBLAS_STATUS_SUCCESS) {
      release_on_error();
      return;
    }

    handle_ = slot.handle;
  }

  std::mutex* locked_mu_ = nullptr;
  cublasHandle_t handle_ = nullptr;
};

template <typename Kernel>
inline cudaError_t set_smem(Kernel kernel, int bytes, cudaStream_t stream = nullptr) {
  if (bytes < 0) return cudaErrorInvalidValue;
  const uintptr_t key_ptr = detail::kernel_ptr_key(kernel);
  if (key_ptr == 0) return cudaErrorInvalidDeviceFunction;

  int dev = -1;
  const cudaError_t dev_err = cudaGetDevice(&dev);
  if (dev_err != cudaSuccess) return dev_err;

  const detail::SmemCacheKey key{dev, key_ptr, bytes};
  detail::SmemCache& cache = detail::smem_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  if (cache.entries.find(key) != cache.entries.end()) {
    return cudaSuccess;
  }

  if (stream != nullptr) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err != cudaSuccess) return cap_err;
    if (cap_status != cudaStreamCaptureStatusNone) {
      return cudaErrorStreamCaptureUnsupported;
    }
  }

  const cudaError_t err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err == cudaSuccess) {
    cache.entries.insert(key);
  }
  return err;
}

inline int sm_count(int device, bool strict = false) {
  if (device < 0) return strict ? 0 : 1;

  detail::SmCountCache& cache = detail::sm_count_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  auto it = cache.counts.find(device);
  if (it != cache.counts.end()) {
    return it->second;
  }

  int count = 0;
  const cudaError_t err = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
  if (err == cudaSuccess && count > 0) {
    cache.counts.emplace(device, count);
    return count;
  }
  return strict ? 0 : 1;
}

template <typename... Kernels>
inline cudaError_t load_kernels(Kernels... kernels) {
  if constexpr (sizeof...(Kernels) == 0) {
    return cudaSuccess;
  } else {
    cudaError_t err = cudaSuccess;
    cudaFuncAttributes attr{};
    auto load_one = [&](auto k) {
      if (err == cudaSuccess) {
        err = cudaFuncGetAttributes(&attr, k);
      }
    };
    (load_one(kernels), ...);
    return err;
  }
}

inline bool arch_compatible(int dev_cc, int target_arch_id) noexcept {
  if (target_arch_id <= 0) return dev_cc > 0;
  if (dev_cc == target_arch_id) return true;
  if (target_arch_id == 90) return dev_cc == 90;
  if (target_arch_id == 100) return dev_cc >= 100 && dev_cc < 110;
  if (target_arch_id == 120) return dev_cc >= 120 && dev_cc < 130;
  return dev_cc >= target_arch_id;
}

template <typename Init>
inline cudaError_t warm_device(int dev, int target_arch_id, Init init) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) return err;
  if (count <= 0) return cudaErrorNoDevice;

  int orig_dev = -1;
  err = cudaGetDevice(&orig_dev);
  if (err != cudaSuccess) return err;
  if (dev < 0) dev = orig_dev;
  if (dev < 0 || dev >= count) return cudaErrorInvalidDevice;

  int major = 0;
  int minor = 0;
  err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  if (err != cudaSuccess) return err;
  err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  if (err != cudaSuccess) return err;
  if (!arch_compatible(major * 10 + minor, target_arch_id)) {
    return cudaErrorNoDevice;
  }

  detail::DeviceScope dev_scope(dev);
  if (!dev_scope.ok()) return dev_scope.error();
  err = init(dev);
  const cudaError_t rest_err = dev_scope.restore();
  return (err != cudaSuccess) ? err : rest_err;
}

template <typename Init>
inline cudaError_t warm_matching_devices(int target_arch_id, Init init) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) return err;
  if (count <= 0) return cudaErrorNoDevice;

  int orig_dev = -1;
  const cudaError_t orig_err = cudaGetDevice(&orig_dev);
  const bool have_orig = (orig_err == cudaSuccess);

  struct OrigRestore {
    int orig_dev;
    bool active = false;

    cudaError_t restore() noexcept {
      if (!active) return cudaSuccess;
      active = false;
      return cudaSetDevice(orig_dev);
    }

    ~OrigRestore() noexcept { (void)restore(); }
  } guard{orig_dev, false};

  bool matched = false;
  for (int dev = 0; dev < count; ++dev) {
    int major = 0;
    int minor = 0;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) break;
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err != cudaSuccess) break;
    if (!arch_compatible(major * 10 + minor, target_arch_id)) continue;

    matched = true;
    if (!have_orig) {
      err = orig_err;
      break;
    }
    if (dev != orig_dev) {
      err = cudaSetDevice(dev);
      if (err != cudaSuccess) break;
      guard.active = true;
    } else if (guard.active) {
      err = cudaSetDevice(dev);
      if (err != cudaSuccess) break;
      guard.active = false;
    }

    err = init(dev);
    if (err != cudaSuccess) break;
  }

  const cudaError_t rest_err = guard.restore();
  if (err != cudaSuccess) return err;
  if (rest_err != cudaSuccess) return rest_err;
  return matched ? cudaSuccess : cudaErrorNoDevice;
}

}  // namespace afm::cuda

#endif  // AFM_CUDA_RUNTIME_CUH_
