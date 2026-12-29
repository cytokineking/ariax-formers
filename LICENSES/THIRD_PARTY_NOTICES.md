# Third-Party Notices for `ariax-formers`

`ariax-formers` itself is licensed under the **Ariax Bio Source-Available License 1.1 (`LicenseRef-AriaxBio-SAL-1.1`)** — see [LICENSE](../LICENSE).

In accordance with Section 4 of `LICENSE`, separately licensed third-party material included or adapted in this repository remains governed by its own upstream license terms. Specifically, portions of the native CUDA kernel core under `csrc/core/` vendor or adapt CUDA kernels from **FoldJet Engine** (`CSSB-SNU/foldjet-engine`, MIT and Apache-2.0) and **Anthropic's `uplifting-biomolecular-modeling`** (`f4f62fa6592ae4938d49b1757bea0cfeff9f468e`, Apache-2.0). No CUTLASS, CuTe, FlashAttention-3 source headers, or PyTorch headers are vendored in `csrc/core/` or required to compile `libariax_formers_core`.

---

## 1. Vendored Third-Party Kernel Directories (`csrc/core/third_party/foldjet/`)

| Repository Path | License | Upstream Attribution & Modifications |
| :--- | :--- | :--- |
| `csrc/core/third_party/foldjet/vendor/trimul_sm80/*` *(9 headers: `contract_tuned_core.cuh`, `sm80_common.cuh`, `wide_bwd.cuh`, `wide_elt.cuh`, `wide_gemm.cuh`, `wide_k1.cuh`, `wide_k1b.cuh`, `wide_k3.cuh`, `wide_rows.cuh`)* | **MIT** | FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`); full text in [`THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`](THIRD_PARTY_LICENSE_FOLDJET_MIT.txt). Modified by Ariax Bio (2026) in `wide_k1.cuh`/`wide_k1b.cuh` to use explicit mask selection (`mask ? val : 0.f`) preventing `NaN * 0` leakage, in `contract_tuned_core.cuh` (`a100_contract::launch`) to add a 1-line `default: return cudaErrorInvalidValue;` branch to `switch(p.mode)` (fixing a missing-return warning under `-Werror`, matching the neighboring dispatcher in `a100_contract::run`), and via Ariax adapters for optional `add_residual=false` delta-only output and AF2 linear biases. |
| `csrc/core/third_party/foldjet/vendor/triattn_sm80/*` *(10 headers: `attn2_bwd_sm80.cuh`, `attn2_fwd_sm80.cuh`, `attn_bwd_dkv_sm80.cuh`, `attn_bwd_dq_sm80.cuh`, `attn_fwd_sm80.cuh`, `f1_sm80.cuh`, `f3_sm80.cuh`, `rows_sm80.cuh`, `sm80_common.cuh`, `wgrad_sm80.cuh`)* | **MIT** | FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`); full text in [`THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`](THIRD_PARTY_LICENSE_FOLDJET_MIT.txt). Used via framework-agnostic Ariax C-ABI adapters supporting AF2 `gating_b`/`output_b` biases, device-side all-dead-key guards, and `dW`-stripped backward. |
| `csrc/core/third_party/foldjet/vendor/triattn_sm90/*` *(4 headers: `sm90.cuh`, `triattn_sm90_core.cuh`, `triattn_mod_sm90.cuh`, `triattn_bwd_sm90.cuh`)* | **MIT** | FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`); full text in [`THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`](THIRD_PARTY_LICENSE_FOLDJET_MIT.txt). Raw-PTX Hopper `sm_90a` WGMMA + TMA kernels (no CUTLASS/CuTe/FA3 source code). Stripped PyTorch `ATen`/`c10`/`pybind11` host wrappers; added AF2 `gating_b` backward bias, device-side `any_live` + `row_valid` dead-key/row guards, optional `add_residual` template mode, and `dW`-stripped `tri_gate_bwd_sm90`. Algorithmic designs follow FlashAttention-3 (Tri Dao et al., BSD-3-Clause: warpgroup ping-pong / scheduler barriers / RS relabelling), FlashAttention-4 (lazy rescaling), and Anthropic's `triattn_m1` bias-init accumulator. |
| `csrc/core/third_party/foldjet/vendor/trimul_sm90/**` *(12 files: `common/tmn_math.cuh`, `common_recompute.cuh`, `front_mn_primitives.cuh`, `front_primitives.cuh`, `ln_recompute.cuh`, `save_k3.cuh`, `single_b7_joint.cuh`, `single_output_kernel.cuh`, `single_wg.inc`, `tmn_kernels.cuh`, `tmn_ptx.cuh`, `warp_primitives.cuh`)* | **Apache-2.0** | Derived from Anthropic `uplifting-biomolecular-modeling` @ `f4f62fa6592ae4938d49b1757bea0cfeff9f468e` (`Copyright 2026 Anthropic, PBC`, Apache-2.0; full text in [`THIRD_PARTY_LICENSE_APACHE2.txt`](THIRD_PARTY_LICENSE_APACHE2.txt), pertaining upstream `NOTICE` excerpts per Apache-2.0 §4(d) in [`THIRD_PARTY_NOTICE_ANTHROPIC.txt`](THIRD_PARTY_NOTICE_ANTHROPIC.txt)) and FoldJet Engine's single-direction H100 training extensions (`Copyright (c) 2026 Sanggeun Park`, SPDX `Apache-2.0`). Modified by Ariax Bio (2026) to add AF2 linear biases (`bp`, `bg`, `bo`, `bgo`), optional `add_residual` mode, explicit mask-select `NaN` safety, direct 1D `seq_mask_u8` indexing in `B7`, `dW`-stripped backward paths (`B1_SAVE_DW=0`, `B7_SAVE_DW=0`), and missing `SPDX-License-Identifier: Apache-2.0` headers on `front_mn_primitives.cuh` and `warp_primitives.cuh`. |

---

## 2. Ariax Integration & Derivative Kernel Files Carrying Compound SPDX Notices

The following Ariax-authored integration units and architecture-specialized kernels incorporate or adapt primitives from the vendored MIT and/or Apache-2.0 files above; Ariax Bio's original additions and modifications remain governed by `LicenseRef-AriaxBio-SAL-1.1`, while incorporated upstream portions remain under their respective MIT / Apache-2.0 terms:

| Repository Path | SPDX Identifier | Incorporated Upstream Basis |
| :--- | :--- | :--- |
| `csrc/core/third_party/foldjet/tc2_fj_capture_safe.cuh`, `triattn_gen_sm80.cuh`, `triattn_sm90_{core,mod,bwd}_tu.cu` | `LicenseRef-AriaxBio-SAL-1.1 AND MIT` | FoldJet Engine MIT kernels (`vendor/triattn_sm80`, `vendor/triattn_sm90`) |
| `csrc/core/third_party/foldjet/trimul_sm90_{b1,b7,k1k3}_tu.cu` | `LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0` | Anthropic / FoldJet Apache-2.0 `sm_90a` `TriMul` headers (`vendor/trimul_sm90`) |
| `csrc/core/adapters/foldjet_adapters_sm120_tu.cu`, `csrc/core/adapters/foldjet_triattn_adapter_sm120_tu.cu` | `LicenseRef-AriaxBio-SAL-1.1 AND MIT` | FoldJet Engine MIT kernels (`sm_80`/`sm_120a` adapter bridge) |
| `csrc/core/adapters/foldjet_adapters_sm90_tu.cu` | `LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0 AND MIT` | FoldJet Engine MIT (`triattn_sm90`) and Apache-2.0 (`trimul_sm90`) `sm_90a` adapter bridge |
| `csrc/core/kernels/sm120a/pair_cross_fuse_sm120a{.cuh,_tu.cu}`, `triattn_sm120a_{onchip,opt}{.cuh,_tu.cu}`, `trimul_sm120a_{k1k3b_fast,opt,panres}{.cuh,_tu.cu}` | `LicenseRef-AriaxBio-SAL-1.1 AND MIT` | Adapted from FoldJet Engine MIT primitives |
| `csrc/core/kernels/sm90a/pair_cross_fuse_sm90a{.cuh,_tu.cu}`, `triattn_sm90a_{fa3,fa3_ws,fused_bwd,fwd_ws,onchip,short,w8}{.cuh,_tu.cu}` | `LicenseRef-AriaxBio-SAL-1.1 AND MIT` | Adapted from FoldJet Engine MIT `sm_90a` `TriAttn` primitives |
| `csrc/core/kernels/sm90a/trimul_sm90a_{chanres,cluster4,fused_ctr_k3,k1k3b_fast,k2_tma,persist,small,v6}{.cuh,_tu.cu}`, `trimul_sm90a_{k2_tma_v3,tiled64}.cuh` | `LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0` | Adapted from Anthropic / FoldJet Apache-2.0 `sm_90a` `TriMul` primitives |

*(Note: `csrc/core/third_party/foldjet/kernel_runtime.cuh`, `csrc/core/third_party/foldjet/sm90_runtime.cuh`, all `csrc/core/abi/*`, `csrc/core/core/*`, `csrc/core/engine/*`, `csrc/core/kernels/common/*`, `csrc/jax_ffi/*`, `csrc/torch_ext/*`, `csrc/metal_core/*`, `csrc/torch_mps_ext/*`, and `python/ariax_formers/*` are Ariax Bio original works under `LicenseRef-AriaxBio-SAL-1.1`.)*

---

## 3. License & Notice Texts Included in `LICENSES/`

- [`LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`](THIRD_PARTY_LICENSE_FOLDJET_MIT.txt) — MIT License (FoldJet Engine, `Copyright (c) 2026 Sanggeun Park`)
- [`LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt`](THIRD_PARTY_LICENSE_APACHE2.txt) — Apache License, Version 2.0
- [`LICENSES/THIRD_PARTY_NOTICE_ANTHROPIC.txt`](THIRD_PARTY_NOTICE_ANTHROPIC.txt) — Anthropic `uplifting-biomolecular-modeling` `NOTICE` (pertaining excerpts per Apache-2.0 §4(d))

---

## 4. Build & Runtime Dependencies (Not Redistributed)

The following external SDK headers and runtime libraries are linked or invoked from the user's host environment and are **not redistributed** inside this repository:

- **NVIDIA CUDA Toolkit** (`cuda.h`, `cuda_runtime.h`, `cuda_bf16.h`, `cublas_v2.h`, `libcudart`, `libcublas`, `libcublasLt` on SM120, and `libcuda` driver API for `cuTensorMapEncodeTiled` resolved dynamically via `cudaGetDriverEntryPointByVersion`) — subject to the NVIDIA CUDA Toolkit EULA.
- **JAX XLA FFI Headers** (`jax.ffi.include_dir()`, Apache-2.0) — used at compile time only for `csrc/jax_ffi/`.
- **PyTorch C++ Extension Headers** (`torch.utils.cpp_extension`, BSD-3-Clause) — used at compile time only for `csrc/torch_ext/`.
- **Optional Accelerator Runtimes:** `libtpu` / `jax[tpu]` (Google Cloud TPU) and `metaljax` (Apple Silicon Metal), installed separately by the user when enabling those backends.
