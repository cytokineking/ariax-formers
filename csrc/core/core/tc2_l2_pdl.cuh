// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Reusable, CUDA-Graph-capture-safe C++17/C++20 helper for:
//   1. GH100/Ampere+ PERSISTING L2 cache pinning (cudaLimitPersistingL2CacheSize +
//      cudaAccessPolicyWindow) with priority-prefix hot-buffer bounding-window
//      planning ([Z_ping, Z_pong, M_ping, M_pong, B, dB]) and RAII teardown.
//   2. L2::evict_first TMA cache-policy & .cs streaming load/store helpers for
//      cold weight slabs (192 MB/pass, 576 MB/step) and backward tape traffic.
//   3. Hopper/Blackwell Programmatic Dependent Launch (PDL) wrappers:
//      cudaLaunchAttributeProgrammaticStreamSerialization +
//      griddepcontrol.launch_dependents / griddepcontrol.wait.
//
// Runtime env controls (all default OFF so zero math/behavior change unless opted in):
//   TC2_TRUNK_L2_PIN=0|1         Enable PERSISTING L2 pinning (default 0).
//   TC2_TRUNK_L2_PIN_MB=<int>    Target persisting L2 budget in MiB (default 32,
//                                clamped to [0, device persistingL2CacheMaxSize]).
//   TC2_TRUNK_L2_HIT_RATIO=<f>   Optional explicit hitRatio override in (0, 1].
//   TC2_TRUNK_L2_EVICT_FIRST=0|1 Enable cold-stream L2::evict_first / .cs hints (default 0).
//   TC2_TRUNK_PDL=0|1            Enable Hopper/Blackwell PDL launches & PTX waits
//                                (pdl_enabled_cached: default 1 on sm_90a, 0 elsewhere until TriMul K3 waits land;
//                                 pdl_enabled_onchip_cached: default 1 on sm_90a/sm_120a, 0 elsewhere).
//
// Compatible with:
//   - Host C++20 without TC2_HAS_CUDA (-Wall -Wextra -Werror)
//   - Host C++20 with TC2_HAS_CUDA=1
//   - nvcc C++17 device/host compilation (sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_120a)
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

#include "tc2_raii.hpp"

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#if defined(__CUDACC__) || defined(TC2_L2_PDL_WITH_DRIVER_API)
#include <cuda.h>
#endif
#endif

namespace tc2::trunk::l2_pdl {

inline constexpr uint64_t kMiB = 1ULL << 20;
inline constexpr uint64_t kWindowAlignBytes = 256ULL;
inline constexpr uint64_t kDefaultPersistingBudgetBytes = 32ULL * kMiB;
inline constexpr uint64_t kHardMaxPersistingBudgetBytes = 50ULL * kMiB;
inline constexpr float kDefaultMinHitRatio = 0.25f;
inline constexpr int kMaxTrackedDevices = 64;

// ---------------------------------------------------------------------------
// 1. Pure C++ env config, capability descriptor & window planner (host-testable)
// ---------------------------------------------------------------------------

struct L2PdlConfig {
  bool l2_pin_enabled = false;
  uint64_t l2_pin_budget_bytes = kDefaultPersistingBudgetBytes;
  bool l2_pin_budget_explicit = false;
  float l2_hit_ratio_override = 0.0f;  // 0.0f => auto min(1.0, budget / window_bytes)
  bool l2_evict_first_enabled = false;
  bool pdl_enabled = false;
};

struct L2Capabilities {
  bool supported = false;
  uint64_t l2_total_bytes = 0;
  uint64_t max_persisting_bytes = 0;
  uint64_t max_window_bytes = 0;
  int sm_major = 0;
  int sm_minor = 0;

  [[nodiscard]] constexpr bool supports_persisting_l2() const noexcept {
    return supported && sm_major >= 8 && max_persisting_bytes > 0 && max_window_bytes > 0;
  }

  [[nodiscard]] constexpr bool supports_pdl() const noexcept {
    return supported && sm_major >= 9;
  }
};

struct MemorySpan {
  uintptr_t addr = 0;
  uint64_t bytes = 0;

  [[nodiscard]] constexpr bool valid() const noexcept { return addr != 0 && bytes > 0; }
};

struct AccessPolicyWindowSpec {
  bool valid = false;
  bool truncated = false;
  uintptr_t base_addr = 0;
  uint64_t num_bytes = 0;
  uint64_t persisting_bytes = 0;
  float hit_ratio = 0.0f;
  uint32_t included_spans = 0;  // Bitmask over caller span array (up to 32 spans).
};

namespace detail {

[[nodiscard]] inline bool parse_bool_01(const char* s, bool default_val = false) noexcept {
  if (s == nullptr || s[0] == '\0') return default_val;
  if (s[0] == '1' && s[1] == '\0') return true;
  if (s[0] == '0' && s[1] == '\0') return false;
  return default_val;
}

[[nodiscard]] inline bool parse_u64_strict(const char* s, uint64_t* out) noexcept {
  if (s == nullptr || s[0] == '\0' || out == nullptr) return false;
  if (s[0] == '-' || s[0] == '+' || s[0] == ' ') return false;
  char* end = nullptr;
  const unsigned long long val = std::strtoull(s, &end, 10);
  if (end == s || *end != '\0') return false;
  if (val == std::numeric_limits<unsigned long long>::max()) {
    // Reject ambiguous overflow sentinel cleanly.
    return false;
  }
  *out = static_cast<uint64_t>(val);
  return true;
}

[[nodiscard]] inline bool parse_hit_ratio_strict(const char* s, float* out) noexcept {
  if (s == nullptr || s[0] == '\0' || out == nullptr) return false;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (end == s || *end != '\0' || !std::isfinite(v) || v <= 0.0 || v > 1.0) {
    return false;
  }
  *out = static_cast<float>(v);
  return true;
}

[[nodiscard]] inline constexpr uint64_t align_down_pow2(uint64_t v, uint64_t align) noexcept {
  return v & ~(align - 1ULL);
}

[[nodiscard]] inline float compute_safe_hit_ratio(
    uint64_t persisting_bytes, uint64_t window_bytes, float override_ratio) noexcept {
  if (persisting_bytes == 0 || window_bytes == 0) return 0.0f;
  if (override_ratio > 0.0f) {
    return std::min(1.0f, std::max(0.0f, override_ratio));
  }
  if (persisting_bytes >= window_bytes) return 1.0f;
  const double exact =
      static_cast<double>(persisting_bytes) / static_cast<double>(window_bytes);
  float r = static_cast<float>(exact);
  // Ensure float rounding never pushes (r * window_bytes) above persisting_bytes.
  while (r > 0.0f &&
         static_cast<double>(r) * static_cast<double>(window_bytes) >
             static_cast<double>(persisting_bytes)) {
    r = std::nextafter(r, 0.0f);
  }
  return std::min(1.0f, std::max(0.0f, r));
}

[[nodiscard]] inline bool compute_aligned_bounds(
    uintptr_t lo, uintptr_t hi, uint64_t* out_base, uint64_t* out_bytes) noexcept {
  if (out_base == nullptr || out_bytes == nullptr || hi <= lo) return false;
  const uint64_t aligned_lo = align_down_pow2(static_cast<uint64_t>(lo), kWindowAlignBytes);
  uint64_t aligned_hi = 0;
  if (!CheckedOffset::checked_align_up(static_cast<uint64_t>(hi), kWindowAlignBytes, &aligned_hi)) {
    return false;
  }
  if (aligned_hi <= aligned_lo) return false;
  *out_base = aligned_lo;
  *out_bytes = aligned_hi - aligned_lo;
  return true;
}

}  // namespace detail

[[nodiscard]] inline L2PdlConfig parse_l2_pdl_env(
    const char* pin_str,
    const char* pin_mb_str,
    const char* hit_ratio_str,
    const char* evict_first_str,
    const char* pdl_str) noexcept {
  L2PdlConfig cfg{};
  cfg.l2_pin_enabled = detail::parse_bool_01(pin_str, false);
  cfg.l2_evict_first_enabled = detail::parse_bool_01(evict_first_str, false);
  cfg.pdl_enabled = detail::parse_bool_01(pdl_str, false);

  uint64_t mb = 0;
  if (detail::parse_u64_strict(pin_mb_str, &mb)) {
    const uint64_t max_mb = kHardMaxPersistingBudgetBytes / kMiB;
    cfg.l2_pin_budget_bytes = std::min(mb, max_mb) * kMiB;
    cfg.l2_pin_budget_explicit = true;
    if (mb == 0) {
      cfg.l2_pin_enabled = false;
    }
  }
  float hr = 0.0f;
  if (detail::parse_hit_ratio_strict(hit_ratio_str, &hr)) {
    cfg.l2_hit_ratio_override = hr;
  }
  return cfg;
}

[[nodiscard]] inline L2PdlConfig read_l2_pdl_config() noexcept {
  return parse_l2_pdl_env(
      std::getenv("TC2_TRUNK_L2_PIN"),
      std::getenv("TC2_TRUNK_L2_PIN_MB"),
      std::getenv("TC2_TRUNK_L2_HIT_RATIO"),
      std::getenv("TC2_TRUNK_L2_EVICT_FIRST"),
      std::getenv("TC2_TRUNK_PDL"));
}

[[nodiscard]] inline bool pdl_enabled_cached() noexcept {
#if defined(TC2_ARCH_ID) && TC2_ARCH_ID == 90
  static constexpr bool kDefaultPdl = true;
#else
  static constexpr bool kDefaultPdl = false;
#endif
  static const bool en = detail::parse_bool_01(std::getenv("TC2_TRUNK_PDL"), kDefaultPdl);
  return en;
}

// Scoped PDL default for TUs whose launched kernels all satisfy pdl_wait()/pdl_launch_dependents()
// (e.g., triattn_sm120a_onchip_tu.cu), keeping global pdl_enabled_cached() off on sm_120a until
// TriMul K3 consumers (panres_k3w, k3_bn128_256t) add pdl_wait().
[[nodiscard]] inline bool pdl_enabled_onchip_cached() noexcept {
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 120)
  static constexpr bool kDefaultPdl = true;
#else
  static constexpr bool kDefaultPdl = false;
#endif
  static const bool en = detail::parse_bool_01(std::getenv("TC2_TRUNK_PDL"), kDefaultPdl);
  return en;
}

// Clamp requested persisting L2 cache budget to the device hardware cap and 1 MiB alignment
// (while preserving 0 as disabled and small non-zero caps verbatim if < 1 MiB).
[[nodiscard]] inline uint64_t clamp_persisting_budget(
    uint64_t requested_bytes, uint64_t max_persisting_bytes) noexcept {
  if (requested_bytes == 0 || max_persisting_bytes == 0) return 0;
  const uint64_t capped = std::min(requested_bytes, max_persisting_bytes);
  if (capped >= kMiB) {
    return detail::align_down_pow2(capped, kMiB);
  }
  return detail::align_down_pow2(capped, kWindowAlignBytes);
}

// Build a single aligned cudaAccessPolicyWindow spec for [addr, addr + bytes).
[[nodiscard]] inline AccessPolicyWindowSpec compute_access_policy_window(
    uintptr_t addr,
    uint64_t bytes,
    uint64_t persisting_budget_bytes,
    uint64_t max_window_bytes,
    float hit_ratio_override = 0.0f) noexcept {
  AccessPolicyWindowSpec spec{};
  if (addr == 0 || bytes == 0 || persisting_budget_bytes == 0 || max_window_bytes < kWindowAlignBytes) {
    return spec;
  }
  uint64_t end = 0;
  if (!CheckedOffset::checked_add(static_cast<uint64_t>(addr), bytes, &end)) {
    return spec;
  }
  uint64_t base_aligned = 0;
  uint64_t num_aligned = 0;
  if (!detail::compute_aligned_bounds(addr, static_cast<uintptr_t>(end), &base_aligned, &num_aligned)) {
    return spec;
  }
  const uint64_t win_cap = detail::align_down_pow2(max_window_bytes, kWindowAlignBytes);
  if (num_aligned > win_cap) {
    num_aligned = win_cap;
    spec.truncated = true;
  }
  if (num_aligned == 0) return AccessPolicyWindowSpec{};

  spec.valid = true;
  spec.base_addr = static_cast<uintptr_t>(base_aligned);
  spec.num_bytes = num_aligned;
  spec.persisting_bytes = persisting_budget_bytes;
  spec.hit_ratio =
      detail::compute_safe_hit_ratio(persisting_budget_bytes, num_aligned, hit_ratio_override);
  spec.included_spans = 1u;
  return spec;
}

// Merge priority-ordered hot spans (e.g. {Z_ping, Z_pong, M_ping, M_pong, B, dB}) into the
// largest bounding window that fits inside max_window_bytes while keeping hitRatio >=
// min_acceptable_hit_ratio. Always accepts the first valid span (or contiguous Z pair) even
// if its own size exceeds persisting_budget_bytes (e.g. L=464 where Z_ping+Z_pong ~110 MiB > 32 MiB),
// streaming the excess via missProp=Streaming instead of disabling persistence.
[[nodiscard]] inline AccessPolicyWindowSpec plan_hot_buffer_window(
    const MemorySpan* spans,
    size_t count,
    uint64_t persisting_budget_bytes,
    uint64_t max_window_bytes,
    float min_acceptable_hit_ratio = kDefaultMinHitRatio,
    float hit_ratio_override = 0.0f,
    size_t mandatory_prefix_count = 2u) noexcept {
  AccessPolicyWindowSpec best{};
  if (spans == nullptr || count == 0 || persisting_budget_bytes == 0 ||
      max_window_bytes < kWindowAlignBytes) {
    return best;
  }
  const uint64_t win_cap = detail::align_down_pow2(max_window_bytes, kWindowAlignBytes);
  uint64_t cur_lo = std::numeric_limits<uint64_t>::max();
  uint64_t cur_hi = 0;
  uint32_t cur_mask = 0;

  for (size_t i = 0; i < count; ++i) {
    if (!spans[i].valid()) continue;
    uint64_t s_end = 0;
    if (!CheckedOffset::checked_add(static_cast<uint64_t>(spans[i].addr), spans[i].bytes, &s_end)) {
      continue;
    }
    const uint64_t cand_lo = std::min(cur_lo, static_cast<uint64_t>(spans[i].addr));
    const uint64_t cand_hi = std::max(cur_hi, s_end);
    uint64_t base_aligned = 0;
    uint64_t num_aligned = 0;
    if (!detail::compute_aligned_bounds(
            static_cast<uintptr_t>(cand_lo), static_cast<uintptr_t>(cand_hi),
            &base_aligned, &num_aligned)) {
      continue;
    }

    const bool mandatory = (i < mandatory_prefix_count) || !best.valid;
    if (num_aligned > win_cap) {
      if (!best.valid) {
        // Fallback: cap the first valid span to max_window_bytes so caller still gets a valid window.
        best.valid = true;
        best.truncated = true;
        best.base_addr = static_cast<uintptr_t>(base_aligned);
        best.num_bytes = win_cap;
        best.persisting_bytes = persisting_budget_bytes;
        best.hit_ratio =
            detail::compute_safe_hit_ratio(persisting_budget_bytes, win_cap, hit_ratio_override);
        best.included_spans = (i < 32u) ? (1u << i) : 0u;
      }
      // Adding any span that pushes past max_window_bytes stops expansion.
      break;
    }

    const float cand_hr =
        detail::compute_safe_hit_ratio(persisting_budget_bytes, num_aligned, hit_ratio_override);
    if (!mandatory && cand_hr < min_acceptable_hit_ratio) {
      // Distant span (e.g. B/dB separated by cold scratch/tape) would dilute Z pinning — skip.
      continue;
    }

    cur_lo = cand_lo;
    cur_hi = cand_hi;
    if (i < 32u) cur_mask |= (1u << i);
    best.valid = true;
    best.truncated = false;
    best.base_addr = static_cast<uintptr_t>(base_aligned);
    best.num_bytes = num_aligned;
    best.persisting_bytes = persisting_budget_bytes;
    best.hit_ratio = cand_hr;
    best.included_spans = cur_mask;
  }
  return best;
}

// Convenience wrapper matching Evoformer's canonical hot working set order:
//   [0] Z_ping, [1] Z_pong, [2] M_ping, [3] M_pong, [4] B (bias), [5] dB (dbias).
[[nodiscard]] inline AccessPolicyWindowSpec plan_trunk_hot_window(
    const void* z_ping,
    const void* z_pong,
    uint64_t pair_bytes,
    const void* m_ping,
    const void* m_pong,
    uint64_t msa_bytes,
    const void* bias_buf,
    uint64_t bias_bytes,
    const void* dbias_buf,
    uint64_t dbias_bytes,
    uint64_t persisting_budget_bytes,
    uint64_t max_window_bytes,
    float hit_ratio_override = 0.0f) noexcept {
  const MemorySpan spans[6] = {
      {reinterpret_cast<uintptr_t>(z_ping), pair_bytes},
      {reinterpret_cast<uintptr_t>(z_pong), pair_bytes},
      {reinterpret_cast<uintptr_t>(m_ping), msa_bytes},
      {reinterpret_cast<uintptr_t>(m_pong), msa_bytes},
      {reinterpret_cast<uintptr_t>(bias_buf), bias_bytes},
      {reinterpret_cast<uintptr_t>(dbias_buf), dbias_bytes},
  };
  return plan_hot_buffer_window(
      spans, 6u, persisting_budget_bytes, max_window_bytes,
      kDefaultMinHitRatio, hit_ratio_override, /*mandatory_prefix_count=*/2u);
}

// ---------------------------------------------------------------------------
// 2. Host-side CUDA Runtime L2 persistence RAII guards & Graph helpers
// ---------------------------------------------------------------------------

#ifdef TC2_HAS_CUDA

[[nodiscard]] inline bool is_stream_capturing(cudaStream_t stream) noexcept {
  if (stream == nullptr) return false;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess) {
    return true;
  }
  return cs != cudaStreamCaptureStatusNone;
}

[[nodiscard]] inline L2Capabilities query_l2_capabilities(int dev = -1) noexcept {
  static std::atomic<bool> cached_ok[kMaxTrackedDevices]{};
  static L2Capabilities cached_caps[kMaxTrackedDevices]{};

  int cur_dev = dev;
  if (cur_dev < 0) {
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return L2Capabilities{};
  }
  if (cur_dev >= 0 && cur_dev < kMaxTrackedDevices &&
      cached_ok[cur_dev].load(std::memory_order_acquire)) {
    return cached_caps[cur_dev];
  }

  L2Capabilities cap{};
  int l2_sz = 0, max_persist = 0, max_win = 0, maj = 0, minr = 0;
  const cudaError_t e1 = cudaDeviceGetAttribute(&l2_sz, cudaDevAttrL2CacheSize, cur_dev);
  const cudaError_t e2 =
      cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, cur_dev);
  const cudaError_t e3 =
      cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, cur_dev);
  const cudaError_t e4 = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, cur_dev);
  const cudaError_t e5 = cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, cur_dev);
  if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess &&
      e4 == cudaSuccess && e5 == cudaSuccess) {
    cap.supported = true;
    cap.l2_total_bytes = (l2_sz > 0) ? static_cast<uint64_t>(l2_sz) : 0ULL;
    cap.max_persisting_bytes = (max_persist > 0) ? static_cast<uint64_t>(max_persist) : 0ULL;
    cap.max_window_bytes = (max_win > 0) ? static_cast<uint64_t>(max_win) : 0ULL;
    cap.sm_major = maj;
    cap.sm_minor = minr;
    if (cur_dev >= 0 && cur_dev < kMaxTrackedDevices) {
      cached_caps[cur_dev] = cap;
      cached_ok[cur_dev].store(true, std::memory_order_release);
    }
  }
  return cap;
}

[[nodiscard]] inline cudaAccessPolicyWindow to_cuda_window(
    const AccessPolicyWindowSpec& spec) noexcept {
  cudaAccessPolicyWindow win{};
  if (!spec.valid) {
    win.base_ptr = nullptr;
    win.num_bytes = 0;
    win.hitRatio = 0.0f;
    win.hitProp = cudaAccessPropertyNormal;
    win.missProp = cudaAccessPropertyNormal;
    return win;
  }
  win.base_ptr = reinterpret_cast<void*>(spec.base_addr);
  win.num_bytes = static_cast<size_t>(spec.num_bytes);
  win.hitRatio = spec.hit_ratio;
  win.hitProp = cudaAccessPropertyPersisting;
  win.missProp = cudaAccessPropertyStreaming;
  return win;
}

// Configure cudaLimitPersistingL2CacheSize outside stream capture (e.g. warmup path).
// Returns cudaErrorStreamCaptureUnsupported if called on a capturing stream.
[[nodiscard]] inline cudaError_t ensure_persisting_l2_limit(
    uint64_t requested_bytes, cudaStream_t stream = nullptr, int dev = -1) noexcept {
  if (stream != nullptr && is_stream_capturing(stream)) {
    return cudaErrorStreamCaptureUnsupported;
  }
  const L2Capabilities cap = query_l2_capabilities(dev);
  if (!cap.supports_persisting_l2()) return cudaSuccess;
  const uint64_t clamped = clamp_persisting_budget(requested_bytes, cap.max_persisting_bytes);
  size_t cur = 0;
  const cudaError_t gerr = cudaDeviceGetLimit(&cur, cudaLimitPersistingL2CacheSize);
  if (gerr == cudaSuccess && cur == static_cast<size_t>(clamped)) {
    return cudaSuccess;
  }
  return cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(clamped));
}

// Explicitly apply or clear a CUDA Graph kernel node's accessPolicyWindow (for explicit
// graph builds or post-capture graph mutation).
[[nodiscard]] inline cudaError_t set_graph_node_access_policy(
    cudaGraphNode_t node, const AccessPolicyWindowSpec& spec) noexcept {
  if (node == nullptr) return cudaErrorInvalidValue;
  cudaKernelNodeAttrValue val{};
  val.accessPolicyWindow = to_cuda_window(spec);
  return cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &val);
}

[[nodiscard]] inline cudaError_t reset_graph_node_access_policy(cudaGraphNode_t node) noexcept {
  AccessPolicyWindowSpec empty{};
  return set_graph_node_access_policy(node, empty);
}

// RAII guard for cudaLimitPersistingL2CacheSize only (use during warmup / test harnesses).
class ScopedPersistingL2Limit {
 public:
  ScopedPersistingL2Limit() noexcept = default;
  ~ScopedPersistingL2Limit() noexcept { reset(); }

  ScopedPersistingL2Limit(const ScopedPersistingL2Limit&) = delete;
  ScopedPersistingL2Limit& operator=(const ScopedPersistingL2Limit&) = delete;

  ScopedPersistingL2Limit(ScopedPersistingL2Limit&& other) noexcept
      : active_(std::exchange(other.active_, false)),
        reset_ctx_on_exit_(std::exchange(other.reset_ctx_on_exit_, false)),
        prev_bytes_(std::exchange(other.prev_bytes_, 0)),
        cur_bytes_(std::exchange(other.cur_bytes_, 0)) {}

  ScopedPersistingL2Limit& operator=(ScopedPersistingL2Limit&& other) noexcept {
    if (this != &other) {
      reset();
      active_ = std::exchange(other.active_, false);
      reset_ctx_on_exit_ = std::exchange(other.reset_ctx_on_exit_, false);
      prev_bytes_ = std::exchange(other.prev_bytes_, 0);
      cur_bytes_ = std::exchange(other.cur_bytes_, 0);
    }
    return *this;
  }

  [[nodiscard]] cudaError_t set(
      uint64_t requested_bytes, bool reset_ctx_on_exit = true, int dev = -1) noexcept {
    reset();
    const L2Capabilities cap = query_l2_capabilities(dev);
    if (!cap.supports_persisting_l2()) return cudaSuccess;
    const uint64_t target = clamp_persisting_budget(requested_bytes, cap.max_persisting_bytes);
    size_t prev = 0;
    cudaError_t err = cudaDeviceGetLimit(&prev, cudaLimitPersistingL2CacheSize);
    if (err != cudaSuccess) return err;
    if (prev != static_cast<size_t>(target)) {
      err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(target));
      if (err != cudaSuccess) return err;
    }
    active_ = true;
    reset_ctx_on_exit_ = reset_ctx_on_exit;
    prev_bytes_ = prev;
    cur_bytes_ = static_cast<size_t>(target);
    return cudaSuccess;
  }

  void reset() noexcept {
    if (!active_) return;
    active_ = false;
    if (reset_ctx_on_exit_) {
      (void)cudaCtxResetPersistingL2Cache();
    }
    if (prev_bytes_ != cur_bytes_) {
      (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prev_bytes_);
    }
    prev_bytes_ = 0;
    cur_bytes_ = 0;
    reset_ctx_on_exit_ = false;
  }

  [[nodiscard]] bool active() const noexcept { return active_; }
  [[nodiscard]] size_t current_bytes() const noexcept { return cur_bytes_; }
  [[nodiscard]] size_t previous_bytes() const noexcept { return prev_bytes_; }

 private:
  bool active_ = false;
  bool reset_ctx_on_exit_ = false;
  size_t prev_bytes_ = 0;
  size_t cur_bytes_ = 0;
};

// RAII guard applying PERSISTING L2 accessPolicyWindow on a primary stream (and optional
// forked aux_stream), safely handling CUDA Graph capture mode:
//   - Outside capture: optionally sets/restores cudaLimitPersistingL2CacheSize, saves/restores
//     previous stream accessPolicyWindow, and optionally calls cudaCtxResetPersistingL2Cache().
//   - During capture: NEVER calls cudaDeviceSetLimit or cudaCtxResetPersistingL2Cache();
//     only issues cudaStreamSetAttribute so captured kernel nodes inherit the policy window,
//     and clears the window on scope exit so downstream XLA kernels are unaffected.
class L2PersistingPinGuard {
 public:
  L2PersistingPinGuard() noexcept = default;
  ~L2PersistingPinGuard() noexcept { reset(); }

  L2PersistingPinGuard(const L2PersistingPinGuard&) = delete;
  L2PersistingPinGuard& operator=(const L2PersistingPinGuard&) = delete;

  L2PersistingPinGuard(L2PersistingPinGuard&& other) noexcept
      : stream_(std::exchange(other.stream_, nullptr)),
        aux_stream_(std::exchange(other.aux_stream_, nullptr)),
        owns_limit_(std::exchange(other.owns_limit_, false)),
        owns_stream_attr_(std::exchange(other.owns_stream_attr_, false)),
        owns_aux_attr_(std::exchange(other.owns_aux_attr_, false)),
        reset_ctx_on_exit_(std::exchange(other.reset_ctx_on_exit_, false)),
        captured_at_activate_(std::exchange(other.captured_at_activate_, false)),
        prev_limit_bytes_(std::exchange(other.prev_limit_bytes_, 0)),
        cur_limit_bytes_(std::exchange(other.cur_limit_bytes_, 0)),
        prev_stream_win_(other.prev_stream_win_),
        prev_aux_win_(other.prev_aux_win_) {
    std::memset(&other.prev_stream_win_, 0, sizeof(other.prev_stream_win_));
    std::memset(&other.prev_aux_win_, 0, sizeof(other.prev_aux_win_));
  }

  L2PersistingPinGuard& operator=(L2PersistingPinGuard&& other) noexcept {
    if (this != &other) {
      reset();
      stream_ = std::exchange(other.stream_, nullptr);
      aux_stream_ = std::exchange(other.aux_stream_, nullptr);
      owns_limit_ = std::exchange(other.owns_limit_, false);
      owns_stream_attr_ = std::exchange(other.owns_stream_attr_, false);
      owns_aux_attr_ = std::exchange(other.owns_aux_attr_, false);
      reset_ctx_on_exit_ = std::exchange(other.reset_ctx_on_exit_, false);
      captured_at_activate_ = std::exchange(other.captured_at_activate_, false);
      prev_limit_bytes_ = std::exchange(other.prev_limit_bytes_, 0);
      cur_limit_bytes_ = std::exchange(other.cur_limit_bytes_, 0);
      prev_stream_win_ = other.prev_stream_win_;
      prev_aux_win_ = other.prev_aux_win_;
      std::memset(&other.prev_stream_win_, 0, sizeof(other.prev_stream_win_));
      std::memset(&other.prev_aux_win_, 0, sizeof(other.prev_aux_win_));
    }
    return *this;
  }

  [[nodiscard]] cudaError_t activate(
      cudaStream_t stream,
      const AccessPolicyWindowSpec& spec,
      bool manage_device_limit = true,
      bool reset_ctx_on_exit = true,
      cudaStream_t aux_stream = nullptr,
      int dev = -1) noexcept {
    reset();
    if (!spec.valid || stream == nullptr) return cudaSuccess;

    const L2Capabilities cap = query_l2_capabilities(dev);
    if (!cap.supports_persisting_l2()) return cudaSuccess;

    const bool capturing = is_stream_capturing(stream);
    captured_at_activate_ = capturing;
    reset_ctx_on_exit_ = reset_ctx_on_exit;

    if (manage_device_limit && !capturing) {
      const uint64_t target =
          clamp_persisting_budget(spec.persisting_bytes, cap.max_persisting_bytes);
      size_t prev_lim = 0;
      cudaError_t lerr = cudaDeviceGetLimit(&prev_lim, cudaLimitPersistingL2CacheSize);
      if (lerr != cudaSuccess) return lerr;
      if (prev_lim != static_cast<size_t>(target)) {
        lerr = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(target));
        if (lerr != cudaSuccess) return lerr;
      }
      owns_limit_ = true;
      prev_limit_bytes_ = prev_lim;
      cur_limit_bytes_ = static_cast<size_t>(target);
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow = to_cuda_window(spec);

    if (!capturing) {
      cudaStreamAttrValue prev_val{};
      if (cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &prev_val) ==
          cudaSuccess) {
        prev_stream_win_ = prev_val.accessPolicyWindow;
      } else {
        std::memset(&prev_stream_win_, 0, sizeof(prev_stream_win_));
      }
    } else {
      std::memset(&prev_stream_win_, 0, sizeof(prev_stream_win_));
    }

    cudaError_t err =
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) {
      reset();
      return err;
    }
    stream_ = stream;
    owns_stream_attr_ = true;

    if (aux_stream != nullptr && aux_stream != stream) {
      const bool aux_cap = is_stream_capturing(aux_stream);
      if (!aux_cap) {
        cudaStreamAttrValue prev_aux{};
        if (cudaStreamGetAttribute(aux_stream, cudaStreamAttributeAccessPolicyWindow, &prev_aux) ==
            cudaSuccess) {
          prev_aux_win_ = prev_aux.accessPolicyWindow;
        } else {
          std::memset(&prev_aux_win_, 0, sizeof(prev_aux_win_));
        }
      } else {
        std::memset(&prev_aux_win_, 0, sizeof(prev_aux_win_));
      }
      const cudaError_t aerr =
          cudaStreamSetAttribute(aux_stream, cudaStreamAttributeAccessPolicyWindow, &attr);
      if (aerr != cudaSuccess) {
        reset();
        return aerr;
      }
      aux_stream_ = aux_stream;
      owns_aux_attr_ = true;
    }
    return cudaSuccess;
  }

  void reset() noexcept {
    const cudaStream_t orig_stream = stream_;
    if (owns_aux_attr_ && aux_stream_ != nullptr) {
      cudaStreamAttrValue restore{};
      restore.accessPolicyWindow = prev_aux_win_;
      (void)cudaStreamSetAttribute(aux_stream_, cudaStreamAttributeAccessPolicyWindow, &restore);
      owns_aux_attr_ = false;
      aux_stream_ = nullptr;
      std::memset(&prev_aux_win_, 0, sizeof(prev_aux_win_));
    }
    if (owns_stream_attr_ && stream_ != nullptr) {
      cudaStreamAttrValue restore{};
      restore.accessPolicyWindow = prev_stream_win_;
      (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &restore);
      owns_stream_attr_ = false;
      stream_ = nullptr;
      std::memset(&prev_stream_win_, 0, sizeof(prev_stream_win_));
    }
    const bool safe_device_reset =
        !captured_at_activate_ && (orig_stream == nullptr || !is_stream_capturing(orig_stream));
    if (owns_limit_ && safe_device_reset) {
      if (reset_ctx_on_exit_) {
        (void)cudaCtxResetPersistingL2Cache();
      }
      if (prev_limit_bytes_ != cur_limit_bytes_) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prev_limit_bytes_);
      }
    }
    owns_limit_ = false;
    reset_ctx_on_exit_ = false;
    captured_at_activate_ = false;
    prev_limit_bytes_ = 0;
    cur_limit_bytes_ = 0;
  }

  [[nodiscard]] bool active() const noexcept { return owns_stream_attr_ || owns_limit_; }
  [[nodiscard]] bool owns_limit() const noexcept { return owns_limit_; }
  [[nodiscard]] bool owns_stream_attr() const noexcept { return owns_stream_attr_; }
  [[nodiscard]] bool owns_aux_attr() const noexcept { return owns_aux_attr_; }
  [[nodiscard]] bool captured() const noexcept { return captured_at_activate_; }

 private:
  cudaStream_t stream_ = nullptr;
  cudaStream_t aux_stream_ = nullptr;
  bool owns_limit_ = false;
  bool owns_stream_attr_ = false;
  bool owns_aux_attr_ = false;
  bool reset_ctx_on_exit_ = false;
  bool captured_at_activate_ = false;
  size_t prev_limit_bytes_ = 0;
  size_t cur_limit_bytes_ = 0;
  cudaAccessPolicyWindow prev_stream_win_{};
  cudaAccessPolicyWindow prev_aux_win_{};
};

#if defined(__CUDACC__) || defined(TC2_L2_PDL_WITH_DRIVER_API)
[[nodiscard]] inline CUtensorMapL2promotion cold_stream_tma_l2_promotion(
    bool evict_first_enabled, bool disable_promotion = false) noexcept {
  if (!evict_first_enabled) return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  return disable_promotion ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
}
#endif

#else  // !TC2_HAS_CUDA (CPU host compile & unit-test stubs)

class ScopedPersistingL2Limit {
 public:
  ScopedPersistingL2Limit() noexcept = default;
  ~ScopedPersistingL2Limit() noexcept { reset(); }
  ScopedPersistingL2Limit(const ScopedPersistingL2Limit&) = delete;
  ScopedPersistingL2Limit& operator=(const ScopedPersistingL2Limit&) = delete;
  ScopedPersistingL2Limit(ScopedPersistingL2Limit&& other) noexcept
      : active_(std::exchange(other.active_, false)),
        cur_bytes_(std::exchange(other.cur_bytes_, 0)) {}
  ScopedPersistingL2Limit& operator=(ScopedPersistingL2Limit&& other) noexcept {
    if (this != &other) {
      reset();
      active_ = std::exchange(other.active_, false);
      cur_bytes_ = std::exchange(other.cur_bytes_, 0);
    }
    return *this;
  }
  void reset() noexcept {
    active_ = false;
    cur_bytes_ = 0;
  }
  [[nodiscard]] bool active() const noexcept { return active_; }
  [[nodiscard]] size_t current_bytes() const noexcept { return cur_bytes_; }

 private:
  bool active_ = false;
  size_t cur_bytes_ = 0;
};

class L2PersistingPinGuard {
 public:
  L2PersistingPinGuard() noexcept = default;
  ~L2PersistingPinGuard() noexcept { reset(); }
  L2PersistingPinGuard(const L2PersistingPinGuard&) = delete;
  L2PersistingPinGuard& operator=(const L2PersistingPinGuard&) = delete;
  L2PersistingPinGuard(L2PersistingPinGuard&& other) noexcept
      : active_(std::exchange(other.active_, false)) {}
  L2PersistingPinGuard& operator=(L2PersistingPinGuard&& other) noexcept {
    if (this != &other) {
      reset();
      active_ = std::exchange(other.active_, false);
    }
    return *this;
  }
  void reset() noexcept { active_ = false; }
  [[nodiscard]] bool active() const noexcept { return active_; }

 private:
  bool active_ = false;
};

#endif  // TC2_HAS_CUDA

static_assert(!std::is_copy_constructible_v<ScopedPersistingL2Limit>);
static_assert(std::is_move_constructible_v<ScopedPersistingL2Limit>);
static_assert(!std::is_copy_constructible_v<L2PersistingPinGuard>);
static_assert(std::is_move_constructible_v<L2PersistingPinGuard>);

// ---------------------------------------------------------------------------
// 3. Hopper/Blackwell L2::evict_first TMA, .cs streaming & PDL device helpers
// ---------------------------------------------------------------------------

#if defined(__CUDACC__) && defined(TC2_HAS_CUDA)

__device__ __forceinline__ uint64_t l2_policy_evict_first_b64() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint64_t pol = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_last_b64() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint64_t pol = 0;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_normal_b64() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint64_t pol = 0;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
#else
  return 0ULL;
#endif
}

// --- TMA 2D/3D/4D loads with optional L2::evict_first cache hint ---

__device__ __forceinline__ void tma_load_2d(
    const void* map, uint32_t smem_dst, uint32_t mbarrier, int c0, int c1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(smem_dst), "l"(map), "r"(mbarrier), "r"(c0), "r"(c1) : "memory");
#else
  (void)map; (void)smem_dst; (void)mbarrier; (void)c0; (void)c1;
#endif
}

__device__ __forceinline__ void tma_load_2d_evict_first(
    const void* map, uint32_t smem_dst, uint32_t mbarrier, int c0, int c1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = l2_policy_evict_first_b64();
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], %5;\n"
      :: "r"(smem_dst), "l"(map), "r"(mbarrier), "r"(c0), "r"(c1), "l"(pol) : "memory");
#else
  tma_load_2d(map, smem_dst, mbarrier, c0, c1);
#endif
}

template <bool EVICT_FIRST>
__device__ __forceinline__ void tma_load_2d_policy(
    const void* map, uint32_t smem_dst, uint32_t mbarrier, int c0, int c1) noexcept {
  if constexpr (EVICT_FIRST) {
    tma_load_2d_evict_first(map, smem_dst, mbarrier, c0, c1);
  } else {
    tma_load_2d(map, smem_dst, mbarrier, c0, c1);
  }
}

__device__ __forceinline__ void tma_load_3d(
    const void* map, uint32_t smem_dst, uint32_t mbarrier, int c0, int c1, int c2) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(smem_dst), "l"(map), "r"(mbarrier), "r"(c0), "r"(c1), "r"(c2) : "memory");
#else
  (void)map; (void)smem_dst; (void)mbarrier; (void)c0; (void)c1; (void)c2;
#endif
}

__device__ __forceinline__ void tma_load_3d_evict_first(
    const void* map, uint32_t smem_dst, uint32_t mbarrier, int c0, int c1, int c2) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = l2_policy_evict_first_b64();
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], %6;\n"
      :: "r"(smem_dst), "l"(map), "r"(mbarrier), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
#else
  tma_load_3d(map, smem_dst, mbarrier, c0, c1, c2);
#endif
}

template <bool EVICT_FIRST>
__device__ __forceinline__ void tma_load_3d_policy(
    const void* map, uint32_t smem_dst, uint32_t mbarrier, int c0, int c1, int c2) noexcept {
  if constexpr (EVICT_FIRST) {
    tma_load_3d_evict_first(map, smem_dst, mbarrier, c0, c1, c2);
  } else {
    tma_load_3d(map, smem_dst, mbarrier, c0, c1, c2);
  }
}

__device__ __forceinline__ void tma_load_4d_evict_first(
    const void* map, uint32_t smem_dst, uint32_t mbarrier,
    int c0, int c1, int c2, int c3) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = l2_policy_evict_first_b64();
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5, %6}], [%2], %7;\n"
      :: "r"(smem_dst), "l"(map), "r"(mbarrier), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol)
      : "memory");
#else
  (void)map; (void)smem_dst; (void)mbarrier; (void)c0; (void)c1; (void)c2; (void)c3;
#endif
}

// --- TMA 2D/3D stores with optional L2::evict_first cache hint (cold tape writes) ---

__device__ __forceinline__ void tma_store_2d(
    const void* map, uint32_t smem_src, int c0, int c1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
      "[%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(smem_src), "r"(c0), "r"(c1) : "memory");
#else
  (void)map; (void)smem_src; (void)c0; (void)c1;
#endif
}

__device__ __forceinline__ void tma_store_2d_evict_first(
    const void* map, uint32_t smem_src, int c0, int c1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = l2_policy_evict_first_b64();
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3}], [%1], %4;\n"
      :: "l"(map), "r"(smem_src), "r"(c0), "r"(c1), "l"(pol) : "memory");
#else
  tma_store_2d(map, smem_src, c0, c1);
#endif
}

template <bool EVICT_FIRST>
__device__ __forceinline__ void tma_store_2d_policy(
    const void* map, uint32_t smem_src, int c0, int c1) noexcept {
  if constexpr (EVICT_FIRST) {
    tma_store_2d_evict_first(map, smem_src, c0, c1);
  } else {
    tma_store_2d(map, smem_src, c0, c1);
  }
}

__device__ __forceinline__ void tma_store_3d_evict_first(
    const void* map, uint32_t smem_src, int c0, int c1, int c2) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = l2_policy_evict_first_b64();
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3, %4}], [%1], %5;\n"
      :: "l"(map), "r"(smem_src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
#else
  (void)map; (void)smem_src; (void)c0; (void)c1; (void)c2;
#endif
}

// --- cp.async 16B streaming load with L2::evict_first ---

__device__ __forceinline__ void cp_async_16_evict_first(
    uint32_t smem_dst, const void* gmem_src) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  // Workaround for NVIDIA bug #6132797: ptxas on SM90A can drop createpolicy.fractional.L2::evict_first
  // before hinted non-bulk cp.async, leaving an uninitialized cache descriptor.
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :: "r"(smem_dst), "l"(gmem_src) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint64_t pol = l2_policy_evict_first_b64();
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
      :: "r"(smem_dst), "l"(gmem_src), "l"(pol) : "memory");
#else
  (void)smem_dst; (void)gmem_src;
#endif
}

// --- Global .cs (cache-streaming / evict-first) loads & stores for cold tape & weights ---

__device__ __forceinline__ uint32_t ld_global_cs_u32(const void* ptr) noexcept {
  uint32_t v = 0;
  asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_global_cs_uint4(const void* ptr) noexcept {
  uint4 v{};
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_global_cs_u32(void* ptr, uint32_t v) noexcept {
  asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_global_cs_u64(void* ptr, uint64_t v) noexcept {
  asm volatile("st.global.cs.u64 [%0], %1;\n" :: "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ void st_global_cs_uint4(void* ptr, uint4 v) noexcept {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

#endif  // defined(__CUDACC__) && defined(TC2_HAS_CUDA)

#if defined(__CUDACC__)
// --- Hopper / Blackwell Programmatic Dependent Launch (PDL) PTX primitives ---
//
// Correctness contract:
//   - Producer CTA issues pdl_launch_dependents() (CTA-scoped; calling from threadIdx.x == 0
//     after CTA-wide work or unconditionally before epilogue stores is sufficient, and repeat
//     calls within the same CTA are hardware no-ops). Dependent grids start launching only
//     once ALL CTAs in the producer grid have signaled or exited.
//   - Consumer kernel launched with cudaLaunchAttributeProgrammaticStreamSerialization=1
//     MAY begin executing prologue code concurrently with the producer's tail/epilogue.
//     It MUST execute pdl_wait() BEFORE reading ANY global memory written by the producer!

__device__ __forceinline__ void pdl_launch_dependents() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

template <bool ENABLE_PDL>
__device__ __forceinline__ void pdl_launch_dependents_if() noexcept {
  if constexpr (ENABLE_PDL) {
    pdl_launch_dependents();
  }
}

template <bool ENABLE_PDL>
__device__ __forceinline__ void pdl_wait_if() noexcept {
  if constexpr (ENABLE_PDL) {
    pdl_wait();
  }
}
#endif  // defined(__CUDACC__)

#if defined(__CUDACC__)
// --- Host-side cudaLaunchKernelEx PDL launch wrappers (CUDA 12.0+, graph-capture safe) ---

[[nodiscard]] inline cudaLaunchConfig_t make_pdl_launch_config(
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    cudaLaunchAttribute* attr_storage,
    bool enable_pdl) noexcept {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = dynamic_smem_bytes;
  cfg.stream = stream;
#if CUDART_VERSION >= 12000
  if (enable_pdl && attr_storage != nullptr) {
    attr_storage->id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr_storage->val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr_storage;
    cfg.numAttrs = 1u;
  }
#else
  (void)attr_storage;
  (void)enable_pdl;
#endif
  return cfg;
}

template <typename KernelFn, typename... Args>
[[nodiscard]] inline cudaError_t launch_kernel_pdl(
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    KernelFn kernel,
    Args... args) noexcept {
#if CUDART_VERSION >= 12000
  if (enable_pdl) {
    cudaLaunchAttribute attr{};
    const cudaLaunchConfig_t cfg =
        make_pdl_launch_config(grid, block, dynamic_smem_bytes, stream, &attr, true);
    return cudaLaunchKernelEx(&cfg, kernel, args...);
  }
#else
  (void)enable_pdl;
#endif
  kernel<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
  return cudaGetLastError();
}

#endif  // defined(__CUDACC__)

}  // namespace tc2::trunk::l2_pdl
