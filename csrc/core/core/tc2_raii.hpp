// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#ifdef TC2_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace tc2::trunk {

// Overflow-checked 64-bit byte-offset arithmetic with explicit 256-byte alignment support.
class CheckedOffset {
 public:
  constexpr CheckedOffset() noexcept = default;
  explicit constexpr CheckedOffset(uint64_t value, bool ok = true) noexcept
      : value_(value), ok_(ok) {}

  [[nodiscard]] constexpr bool ok() const noexcept { return ok_; }
  [[nodiscard]] constexpr uint64_t value() const noexcept { return value_; }

  [[nodiscard]] constexpr CheckedOffset add(uint64_t delta) const noexcept {
    if (!ok_ || delta > std::numeric_limits<uint64_t>::max() - value_) {
      return CheckedOffset(0, false);
    }
    return CheckedOffset(value_ + delta, true);
  }

  [[nodiscard]] constexpr CheckedOffset align_up(uint64_t align) const noexcept {
    if (!ok_ || align == 0 || (align & (align - 1)) != 0) {
      return CheckedOffset(0, false);
    }
    const uint64_t rem = value_ & (align - 1);
    if (rem == 0) {
      return *this;
    }
    return add(align - rem);
  }

  [[nodiscard]] static constexpr bool checked_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (out == nullptr || b > std::numeric_limits<uint64_t>::max() - a) {
      return false;
    }
    *out = a + b;
    return true;
  }

  [[nodiscard]] static constexpr bool checked_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (out == nullptr) {
      return false;
    }
    if (a == 0 || b == 0) {
      *out = 0;
      return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
      return false;
    }
    *out = a * b;
    return true;
  }

  [[nodiscard]] static constexpr bool checked_align_up(
      uint64_t value, uint64_t align, uint64_t* out) noexcept {
    if (out == nullptr || align == 0 || (align & (align - 1)) != 0) {
      return false;
    }
    const uint64_t rem = value & (align - 1);
    if (rem == 0) {
      *out = value;
      return true;
    }
    return checked_add(value, align - rem, out);
  }

 private:
  uint64_t value_ = 0;
  bool ok_ = true;
};

// Lightweight non-owning typed span usable on both CPU and CUDA hosts (C++17/C++20).
template <typename T>
class TypedSpan {
 public:
  constexpr TypedSpan() noexcept = default;
  constexpr TypedSpan(T* data, size_t size) noexcept : data_(data), size_(size) {}

  [[nodiscard]] constexpr T* data() const noexcept { return data_; }
  [[nodiscard]] constexpr size_t size() const noexcept { return size_; }
  [[nodiscard]] constexpr size_t size_bytes() const noexcept { return size_ * sizeof(T); }
  [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] constexpr T* begin() const noexcept { return data_; }
  [[nodiscard]] constexpr T* end() const noexcept { return data_ + size_; }

  [[nodiscard]] constexpr T& operator[](size_t i) const noexcept { return data_[i]; }

  [[nodiscard]] constexpr TypedSpan<T> subspan(size_t offset, size_t count) const noexcept {
    if (offset > size_ || count > size_ - offset) {
      return TypedSpan<T>();
    }
    return TypedSpan<T>(data_ + offset, count);
  }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

#ifdef TC2_HAS_CUDA

// Sole sanctioned owner of cudaEvent_t inside bindcraft/cuda_trunk.
class UniqueCudaEvent {
 public:
  UniqueCudaEvent() noexcept = default;
  explicit UniqueCudaEvent(cudaEvent_t event) noexcept : event_(event) {}
  ~UniqueCudaEvent() noexcept { reset(); }

  UniqueCudaEvent(const UniqueCudaEvent&) = delete;
  UniqueCudaEvent& operator=(const UniqueCudaEvent&) = delete;

  UniqueCudaEvent(UniqueCudaEvent&& other) noexcept : event_(other.release()) {}
  UniqueCudaEvent& operator=(UniqueCudaEvent&& other) noexcept {
    if (this != &other) {
      reset(other.release());
    }
    return *this;
  }

  [[nodiscard]] static cudaError_t create(
      UniqueCudaEvent* out, unsigned int flags = cudaEventDisableTiming) noexcept {
    if (out == nullptr) return cudaErrorInvalidValue;
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, flags);
    if (err == cudaSuccess) {
      out->reset(ev);
    }
    return err;
  }

  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }
  [[nodiscard]] explicit operator bool() const noexcept { return event_ != nullptr; }

  cudaEvent_t release() noexcept {
    cudaEvent_t ev = event_;
    event_ = nullptr;
    return ev;
  }

  void reset(cudaEvent_t next = nullptr) noexcept {
    if (event_ != nullptr) {
      (void)cudaEventDestroy(event_);
    }
    event_ = next;
  }

 private:
  cudaEvent_t event_ = nullptr;
};

// Sole sanctioned owner of cudaStream_t inside bindcraft/cuda_trunk.
class UniqueCudaStream {
 public:
  UniqueCudaStream() noexcept = default;
  explicit UniqueCudaStream(cudaStream_t stream) noexcept : stream_(stream) {}
  ~UniqueCudaStream() noexcept { reset(); }

  UniqueCudaStream(const UniqueCudaStream&) = delete;
  UniqueCudaStream& operator=(const UniqueCudaStream&) = delete;

  UniqueCudaStream(UniqueCudaStream&& other) noexcept : stream_(other.release()) {}
  UniqueCudaStream& operator=(UniqueCudaStream&& other) noexcept {
    if (this != &other) {
      reset(other.release());
    }
    return *this;
  }

  [[nodiscard]] static cudaError_t create(
      UniqueCudaStream* out, unsigned int flags = cudaStreamNonBlocking) noexcept {
    if (out == nullptr) return cudaErrorInvalidValue;
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, flags);
    if (err == cudaSuccess) {
      out->reset(s);
    }
    return err;
  }

  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
  [[nodiscard]] explicit operator bool() const noexcept { return stream_ != nullptr; }

  cudaStream_t release() noexcept {
    cudaStream_t s = stream_;
    stream_ = nullptr;
    return s;
  }

  void reset(cudaStream_t next = nullptr) noexcept {
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
    }
    stream_ = next;
  }

 private:
  cudaStream_t stream_ = nullptr;
};

// Sole sanctioned owner of raw device allocations inside bindcraft/cuda_trunk.
// Production trunk execution uses XLA-owned FFI buffers; this wrapper is restricted
// to one-time warmup probes and standalone CUDA self-tests.
class UniqueDeviceMem {
 public:
  UniqueDeviceMem() noexcept = default;
  UniqueDeviceMem(void* ptr, size_t bytes) noexcept : ptr_(ptr), bytes_(bytes) {}
  ~UniqueDeviceMem() noexcept { reset(); }

  UniqueDeviceMem(const UniqueDeviceMem&) = delete;
  UniqueDeviceMem& operator=(const UniqueDeviceMem&) = delete;

  UniqueDeviceMem(UniqueDeviceMem&& other) noexcept
      : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }
  UniqueDeviceMem& operator=(UniqueDeviceMem&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      bytes_ = other.bytes_;
      other.ptr_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  [[nodiscard]] static cudaError_t allocate(UniqueDeviceMem* out, size_t bytes) noexcept {
    if (out == nullptr) return cudaErrorInvalidValue;
    if (bytes == 0) {
      out->reset();
      return cudaSuccess;
    }
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err == cudaSuccess) {
      out->reset(p, bytes);
    }
    return err;
  }

  [[nodiscard]] void* get() const noexcept { return ptr_; }
  [[nodiscard]] size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

  template <typename T>
  [[nodiscard]] T* as() const noexcept {
    return static_cast<T*>(ptr_);
  }

  void* release() noexcept {
    void* p = ptr_;
    ptr_ = nullptr;
    bytes_ = 0;
    return p;
  }

  void reset(void* next = nullptr, size_t next_bytes = 0) noexcept {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
    }
    ptr_ = next;
    bytes_ = next_bytes;
  }

 private:
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

#else  // !TC2_HAS_CUDA (CPU host build & ASan/UBSan self-test stubs)

class UniqueCudaEvent {
 public:
  UniqueCudaEvent() noexcept = default;
  explicit UniqueCudaEvent(void* handle) noexcept : handle_(handle) {}
  ~UniqueCudaEvent() noexcept { reset(); }

  UniqueCudaEvent(const UniqueCudaEvent&) = delete;
  UniqueCudaEvent& operator=(const UniqueCudaEvent&) = delete;
  UniqueCudaEvent(UniqueCudaEvent&& other) noexcept : handle_(other.release()) {}
  UniqueCudaEvent& operator=(UniqueCudaEvent&& other) noexcept {
    if (this != &other) reset(other.release());
    return *this;
  }

  [[nodiscard]] void* get() const noexcept { return handle_; }
  [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
  void* release() noexcept { return std::exchange(handle_, nullptr); }
  void reset(void* next = nullptr) noexcept { handle_ = next; }

 private:
  void* handle_ = nullptr;
};

class UniqueCudaStream {
 public:
  UniqueCudaStream() noexcept = default;
  explicit UniqueCudaStream(void* handle) noexcept : handle_(handle) {}
  ~UniqueCudaStream() noexcept { reset(); }

  UniqueCudaStream(const UniqueCudaStream&) = delete;
  UniqueCudaStream& operator=(const UniqueCudaStream&) = delete;
  UniqueCudaStream(UniqueCudaStream&& other) noexcept : handle_(other.release()) {}
  UniqueCudaStream& operator=(UniqueCudaStream&& other) noexcept {
    if (this != &other) reset(other.release());
    return *this;
  }

  [[nodiscard]] void* get() const noexcept { return handle_; }
  [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
  void* release() noexcept { return std::exchange(handle_, nullptr); }
  void reset(void* next = nullptr) noexcept { handle_ = next; }

 private:
  void* handle_ = nullptr;
};

class UniqueDeviceMem {
 public:
  UniqueDeviceMem() noexcept = default;
  UniqueDeviceMem(void* ptr, size_t bytes) noexcept : ptr_(ptr), bytes_(bytes) {}
  ~UniqueDeviceMem() noexcept { reset(); }

  UniqueDeviceMem(const UniqueDeviceMem&) = delete;
  UniqueDeviceMem& operator=(const UniqueDeviceMem&) = delete;
  UniqueDeviceMem(UniqueDeviceMem&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  UniqueDeviceMem& operator=(UniqueDeviceMem&& other) noexcept {
    if (this != &other) {
      ptr_ = std::exchange(other.ptr_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  [[nodiscard]] void* get() const noexcept { return ptr_; }
  [[nodiscard]] size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }
  void* release() noexcept {
    bytes_ = 0;
    return std::exchange(ptr_, nullptr);
  }
  void reset(void* next = nullptr, size_t next_bytes = 0) noexcept {
    ptr_ = next;
    bytes_ = next_bytes;
  }

 private:
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

#endif  // TC2_HAS_CUDA

static_assert(!std::is_copy_constructible_v<UniqueCudaEvent>);
static_assert(std::is_move_constructible_v<UniqueCudaEvent>);
static_assert(!std::is_copy_constructible_v<UniqueCudaStream>);
static_assert(std::is_move_constructible_v<UniqueCudaStream>);
static_assert(!std::is_copy_constructible_v<UniqueDeviceMem>);
static_assert(std::is_move_constructible_v<UniqueDeviceMem>);

}  // namespace tc2::trunk
