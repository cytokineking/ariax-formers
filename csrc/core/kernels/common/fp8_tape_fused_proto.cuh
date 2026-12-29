// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Compatibility wrapper forwarding legacy W17-4 proto namespace to promoted
// production header fp8_tape_codec.cuh.
#pragma once

#include "fp8_tape_codec.cuh"

namespace tc2::fp8_tape_proto {
using namespace ::tc2::fp8_tape;
}  // namespace tc2::fp8_tape_proto
