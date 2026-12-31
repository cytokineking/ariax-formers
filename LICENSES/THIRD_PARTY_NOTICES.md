<!-- SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 -->
# Third-Party Notices for `ariax-formers`

`ariax-formers` is licensed under the **Ariax Bio Source-Available License 1.2 (`LicenseRef-AriaxBio-SAL-1.2`)** — see [LICENSE](../LICENSE).

All vendored third-party directories (`csrc/core/third_party/`, `csrc/core/adapters/`) and all Apache-2.0 / Anthropic-derived source code have been **completely removed** from this repository. Zero Apache-2.0 or Anthropic source code remains in `ariax-formers`.

Ariax Bio's original code, fusion engines, wrappers, Python runtime, Cloud TPU Pallas backend, and Apple Silicon Metal/MPS backends remain governed exclusively by `LicenseRef-AriaxBio-SAL-1.2`.

---

## 1. CUDA Kernel Files Adapting Pure MIT-Licensed FoldJet Engine Primitives

In accordance with Section 4 of `LICENSE`, the **24 surviving CUDA kernel files** listed below adapt pure MIT-licensed primitives from **FoldJet Engine** (`CSSB-SNU/foldjet-engine`, `Copyright (c) 2026 Sanggeun Park`, MIT License; full text in [`THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`](THIRD_PARTY_LICENSE_FOLDJET_MIT.txt)). Each of these files carries `SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT`: Ariax Bio's original additions and modifications are governed by `LicenseRef-AriaxBio-SAL-1.2`, while adapted FoldJet Engine primitives remain under the MIT License.

| Repository Path | SPDX Identifier | Upstream Attribution |
| :--- | :--- | :--- |
| `csrc/core/kernels/common/weight_pack_tu.cu` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/pair_cross_fuse_sm120a.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/triattn_sm120a_onchip.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/triattn_sm120a_opt.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/triattn_sm120a_v6.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm120a/trimul_sm120a_panres.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/pair_cross_fuse_sm90a.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/pair_cross_fuse_sm90a_tu.cu` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/triattn_sm90a_fa3.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/triattn_sm90a_fa3_ws.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/triattn_sm90a_fused_bwd.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/triattn_sm90a_fwd_ws.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/triattn_sm90a_onchip.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/triattn_sm90a_short.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/triattn_sm90a_w8.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/trimul_sm90a_chanres.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/trimul_sm90a_cluster4.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/trimul_sm90a_cluster4_tu.cu` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/trimul_sm90a_k1k3b_fast.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/trimul_sm90a_persist.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |
| `csrc/core/kernels/sm90a/trimul_sm90a_v6.cuh` | `LicenseRef-AriaxBio-SAL-1.2 AND MIT` | Adapted from FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`, MIT) |

*(All other files under `csrc/core/abi/*`, `csrc/core/core/*`, `csrc/core/engine/*`, `csrc/core/kernels/*`, `csrc/jax_ffi/*`, `csrc/torch_ext/*`, `csrc/metal_core/*`, `csrc/jax_metal_ffi/*`, `csrc/torch_mps_ext/*`, and `python/ariax_formers/*` are original Ariax Bio, LLC works governed exclusively by `LicenseRef-AriaxBio-SAL-1.2`.)*

---

## 2. License Texts Included in `LICENSES/`

- [`LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`](THIRD_PARTY_LICENSE_FOLDJET_MIT.txt) — MIT License (FoldJet Engine, `Copyright (c) 2026 Sanggeun Park`).

---

## 3. Build & Runtime Dependencies (Not Redistributed)

The following external SDK headers and runtime libraries are linked or invoked from the user's host environment and are **not redistributed** inside this repository:

- **NVIDIA CUDA Toolkit** (`cuda.h`, `cuda_runtime.h`, `cuda_bf16.h`, `cublas_v2.h`, `libcudart`, `libcublas`, `libcublasLt` on SM120, and `libcuda` driver API for `cuTensorMapEncodeTiled` resolved dynamically via `cudaGetDriverEntryPointByVersion`) — subject to the NVIDIA CUDA Toolkit EULA.
- **JAX XLA FFI Headers** (`xla/ffi/api/c_api.h`, `xla/ffi/api/ffi.h`, Apache-2.0) — resolved from the user's installed `jaxlib` (`jax.ffi.include_dir()`) at JIT/build time only for compiling the thin host adapter in `csrc/jax_ffi/`. These headers are **not** vendored or redistributed in this repository.
- **PyTorch C++ Extension Headers** (`torch.utils.cpp_extension`, BSD-3-Clause) — used at compile time only for `csrc/torch_ext/`. These headers are **not** vendored or redistributed in this repository.
- **Optional Accelerator Runtimes:** `libtpu` / `jax[tpu]` (Google Cloud TPU) and `metaljax` (Apple Silicon Metal), installed separately by the user when enabling those backends.

---

## 4. Scholarly & Algorithmic References

Other kernels and operators in this repository are informed by published scientific algorithms (with **no** source code vendored or adapted from these projects):

- **FlashAttention-3 / FlashAttention-4** — published tiled online-softmax attention algorithms.
- **AlphaFold2** — published Evoformer, triangle update, triangle attention, and invariant point attention algorithms.
- **OpenFold3** — published Pairformer and triangular trunk architectural specifications.
- **Boltz** — published biomolecular structure prediction and diffusion trunk specifications.
- **Protenix** — published Pairformer, MSA module, and diffusion transformer specifications.
