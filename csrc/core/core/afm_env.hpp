/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
#ifndef AFM_ENV_HPP_
#define AFM_ENV_HPP_

#include <cstdlib>
#include <cstring>

namespace ariax_formers {

/* Canonical AFM_* env reader with backward-compatible legacy fallback. */
inline const char* afm_getenv(const char* afm_name, const char* legacy_name = nullptr) noexcept {
  if (afm_name) {
    if (const char* v = std::getenv(afm_name); v && v[0] != '\0') {
      return v;
    }
  }
  if (legacy_name) {
    if (const char* v = std::getenv(legacy_name); v && v[0] != '\0') {
      return v;
    }
  }
  return nullptr;
}

/* Exact raw "1" opt-in check with AFM_* strictly overriding legacy alias. */
inline bool afm_env_eq_1(const char* afm_name, const char* legacy_name = nullptr) noexcept {
  const char* v = afm_getenv(afm_name, legacy_name);
  return v != nullptr && std::strcmp(v, "1") == 0;
}

}  // namespace ariax_formers

#endif  // AFM_ENV_HPP_
