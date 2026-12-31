# PyTorch Extensions (`csrc/torch_ext/`)

> **License:** `LicenseRef-AriaxBio-SAL-1.2` (see [LICENSE](../../LICENSE))

Thin, zero-CUDA PyTorch C++ bridge layer targeting **Boltz-2**, **Protenix v1/v2**, **OpenFold3 (`0.4.5`–`0.5.1`)**, **ESMFold2**, **OpenDDE-v2**, **BoltzGen**, **Protein-Hunter**, **MSAModule**, **DiffusionTransformer**, **AtomWindowAttn**, **AtomSWA**, **ProteinMPNN / SolubleMPNN / LigandMPNN**, standalone **Flash-IPA**, **Sparse kNN / Edge-Attention / Segmented-Reduce**, ecosystem extensions (`eco_*`), opt-in **W8A16** inference (`w8_*_v1`), segmented frozen-weight backprop (`pf_grad_*_v1`), and **ESMC / ESM3 / ESM2** protein language models. All GPU execution delegates to the singleton native CUDA core (`libariax_formers_core`) through pure C/C++ headers.

---

## 1. Bridge Split & C-ABI Headers

`csrc/torch_ext/` contains two distinct host-only C++20 bridges:

1. **`afm_torch_bridge.cpp` (primary version-coupled `pybind11` bridge):**
   - Loaded via `ariax_formers.torch.load_torch_ext()` (searches version-qualified wheel bridges `libariax_formers_torch_ext_torch<ver>_<abi>[_<arch>].so` with `include_stable_abi3=False`, or builds/loads locally under `RTLD_LOCAL`).
   - Includes **7 C-ABI headers** plus `kernels/common/ecosystem_ext.cuh`:
     - `abi/afm_pairformer_v2_api.h` (included via `afm_torch_contract.hpp`)
     - `abi/afm_esmc_api.h`
     - `abi/afm_mpnn_api.h`
     - `abi/afm_ipa_api.h`
     - `abi/afm_sparse_edge_api.h`
     - `abi/afm_pf_grad_v1.h`
     - `abi/afm_w8_v1.h`
     - `kernels/common/ecosystem_ext.cuh`
   - Exports `afm_torch_*` raw bridge helpers via `PYBIND11_MODULE`. Every bridge call verifies the corresponding header's API version before dispatching into `libariax_formers_core`.
2. **`afm_torch_stable_abi3.cpp` (optional PyTorch 2.10+ Stable ABI / CPython Limited API bridge):**
   - Compiled with `Py_LIMITED_API=0x030a0000`, `TORCH_TARGET_VERSION` targeting PyTorch 2.10+, **zero** `pybind11` headers, and **zero** `libtorch_python.so` coupling.
   - Includes `abi/afm_core_api.h`, `abi/afm_ipa_api.h`, `abi/afm_sparse_edge_api.h`, and `abi/afm_mpnn_api.h`.
   - Exposes `PyInit_afm_torch_stable_abi3`, `STABLE_TORCH_LIBRARY(ariax_formers_stable, ...)`, and raw-pointer `afm_torch_stable_*` C-ABI entrypoints (`ipa_{fwd,bwd}`, `edge_knn_build`, `edge_attn_{fwd,bwd}`, `edge_reduce_{fwd,bwd}`, `mpnn_sample_fwd`).
   - Loaded **separately** via `ariax_formers.torch.build.load_torch_stable_abi3()` (never substituted for `load_torch_ext()`).

---

## 2. Architectural Boundary & Operator Surface

1. **Zero CUDA kernels and zero raw device allocations:** Neither bridge contains `nvcc` kernel code, `cudaMalloc` / `cudaFree`, or `cublas*` calls. `afm_torch_bridge.cpp` validates `at::Tensor` contiguity, CUDA device placement, dtype (`bfloat16` / `float16` / `float32` / `uint8` / `float8_e4m3fn`), and 256-byte slab alignment, allocates transient scratch via `at::empty(..., dtype=at::kByte)` through PyTorch's `CUDACachingAllocator` (`CUDAGraph` pool-safe), passes `c10::cuda::getCurrentCUDAStream(dev).stream()` directly to `libariax_formers_core`, and returns freshly allocated output tensors with zero hidden mutation.
2. **Single registration authority (`python/ariax_formers/torch/ops.py`):** All **29** `@torch.library.custom_op` schemas, `@torch.library.register_fake` meta kernels, and `@torch.library.register_autograd` backward rules are registered exclusively in Python:
   - **Pairformer / MSA / Diffusion (5):** `pairformer_fwd`, `pair_only_fwd`, `msa_module_fwd`, `diff_transformer_fwd`, `pairformer_bwd`
   - **PLMs (2):** `esmc_fwd`, `esmc_bwd`
   - **BoltzGen (3):** `boltzgen_mini_trimul_fwd`, `boltzgen_cond_trans_fwd`, `boltzgen_cond_trans_fwd_f32` *(plus `boltzgen_miniformer_fwd` via `afm_torch_boltzgen_miniformer_fwd`)*
   - **All-Atom & Bias Precompute (5):** `atom_window_attn_fwd`, `diff_precompute_biases`, `diff_precompute_biases_v2`, `atom_transformer_fwd`, `atom_swa_transformer_fwd`
   - **Kabsch & EDM (4):** `kabsch_align_fwd`, `diff_edm_step_update`, `diff_edm_pre_v2`, `diff_edm_post_v2`
   - **MPNN (3):** `mpnn_encode_fwd`, `mpnn_decode_sample_fwd`, `mpnn_sample_fwd`
   - **Flash-IPA (2):** `ipa_fwd`, `ipa_bwd`
   - **Sparse kNN / Edge-Attention / Reduce (5):** `edge_knn_build`, `edge_attn_fwd`, `edge_attn_bwd`, `edge_message_reduce_fwd`, `edge_message_reduce_bwd`
   - **Direct Python bridge wrappers (outside `custom_op`):**
     - `pf_grad_*_v1`: `pf_grad_route_stats_v1`, `pf_grad_query_v1`, `pf_grad_save_v1`, `pf_grad_bwd_v1`, `pf_grad_apply_v1`
     - `w8_*_v1`: `w8_query_v1`, `w8_pack_v1`, `w8_fwd_v1`
     - `eco_*`: `eco_axial_rope3d`, `eco_rfd4_rms_adaln`, `eco_chai1_parallel_pair_merge`, `eco_esm3_geom_attn`

---

## 3. Build, Linking & Portability

Built and cached automatically on first use (or ahead of time via `ariax-formers prebuild`) by `python/ariax_formers/torch/build.py`:

- **Compiler:** Plain host C++20 compiler (`g++` or `clang++`, **no `nvcc`**) with `-O3 -fPIC -fvisibility=hidden -Wall -Wextra -Werror`, matching PyTorch's `_GLIBCXX_USE_CXX11_ABI` flag.
- **Linking & symbol isolation:** Links on Linux against the co-located singleton `libariax_formers_core_{arch}_{digest}.so` via `-Wl,-rpath,$ORIGIN` (`@loader_path` on macOS) and PyTorch's shared libraries (`-ltorch_python -ltorch -ltorch_cpu -lc10`, plus `-ltorch_cuda -lc10_cuda` when built with `-DAFM_TORCH_HAS_CUDA=1`), with `-Wl,--exclude-libs,ALL` and `-Wl,--version-script=csrc/torch_ext/afm_torch.ver` (exporting only `afm_torch_*` and `PyInit_*`).
- **Loading:** Loaded under `RTLD_LOCAL` after resolving the co-located core DSO (also supporting packaged wheel artifacts `libariax_formers_core_{arch}.so.<major>` and optional `libariax_formers_torch_ext_stable_abi3.so` via `load_torch_stable_abi3()`).
- **CPU-stub portability:** Both bridges compile cleanly without CUDA headers when built without `-DAFM_TORCH_HAS_CUDA=1` (e.g., on macOS arm64 hosts) for CPU contract tests and validation.
