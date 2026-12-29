// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
// Architecture-filtered per-device warmup helper that restores caller's CUDA device.
#pragma once

#include <cuda_runtime.h>

namespace tc2::trunk {

template <typename Init>
inline cudaError_t warm_matching_devices(int target_arch_id, Init init) {
  int original = 0;
  int count = 0;
  cudaError_t err = cudaGetDevice(&original);
  if (err != cudaSuccess) return err;
  err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count <= 0) return cudaErrorNoDevice;

  int matched = 0;
  for (int dev = 0; dev < count; ++dev) {
    int major = 0;
    int minor = 0;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) break;
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err != cudaSuccess) break;
    const int cc_id = major * 10 + minor;
    if (cc_id != target_arch_id) continue;

    ++matched;
    err = cudaSetDevice(dev);
    if (err != cudaSuccess) break;
    err = init(dev);
    if (err != cudaSuccess) break;
  }

  const cudaError_t restored = cudaSetDevice(original);
  if (err != cudaSuccess) return err;
  if (restored != cudaSuccess) return restored;
  return matched > 0 ? cudaSuccess : cudaErrorNoDevice;
}

}  // namespace tc2::trunk
