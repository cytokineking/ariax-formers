# PyTorch Extension (`csrc/torch_ext/`)

> **License:** `LicenseRef-AriaxBio-SAL-1.1` (see [LICENSE](../../LICENSE))

Thin, zero-CUDA PyTorch C++ bridge targeting **Boltz-2**, **Protenix v1/v2**, **OpenFold3 (`0.4.5`–`0.5.1`)**, **ESMFold2**, **OpenDDE-v2**, **BoltzGen**, **Protein-Hunter**, **MSAModule**, **DiffusionTransformer**, **AtomWindowAttn**, and **ESMC / ESM3 / ESM2** protein language models. All GPU execution delegates to the singleton native CUDA core (`libariax_formers_core`) through the versioned C-ABI (`csrc/core/abi/afm_pairformer_v2_api.h` and `csrc/core/abi/afm_esmc_api.h`).

---

## 1. Architectural Boundary

1. **Zero CUDA kernels and zero raw device allocations:** `csrc/torch_ext/afm_torch_bridge.cpp` contains no `nvcc` kernel code, no `cudaMalloc` / `cudaFree`, and no `cublas*` calls. It validates `at::Tensor` contiguity, CUDA device placement, dtype (`bfloat16` / `float32` / `uint8` / `float8_e4m3fn`), and 256-byte slab alignment, allocates transient scratch via `at::empty(..., dtype=at::kByte)` through PyTorch's `CUDACachingAllocator` (`CUDAGraph` pool-safe), passes `c10::cuda::getCurrentCUDAStream(dev).stream()` directly to `afm_pf_*` and `afm_esmc_*`, and returns freshly allocated output tensors with zero hidden mutation.
2. **Single registration authority:** The C++ extension exports plain bridge helpers via `PYBIND11_MODULE` (`afm_torch_*`). All operator schemas, `@torch.library.register_fake` meta kernels, and `@torch.library.register_autograd` backward rules are registered exclusively in Python (`python/ariax_formers/torch/ops.py`):
   - `ariax_formers::pairformer_fwd` & `ariax_formers::pairformer_bwd` (including graded VRAM-budgeted tape `vram_budget_bytes` and bitwise-deterministic backward)
   - `ariax_formers::pair_only_fwd` (e.g., `ESMFold2` `C_z=256`, wide pair trunks `C_z = 64..512`)
   - `ariax_formers::msa_module_fwd` (AF3 and Boltz-2/OpenFold3 MSA op orderings)
   - `ariax_formers::diff_transformer_fwd` (shared/per-block BF16 or precomputed E4M3 pair bias, `s_cond` broadcast, `AdaLN`, opt-in MXFP8)
   - `ariax_formers::esmc_fwd` & `ariax_formers::esmc_bwd` (`ESMC`, `ESM3`, and `ESM2` / `SaProt` via `afm_torch_esmc_pack_slab_v2`)
   - `ariax_formers::boltzgen_mini_trimul_fwd`, `ariax_formers::boltzgen_cond_trans_fwd`, and `afm_torch_boltzgen_miniformer_fwd`
   - `ariax_formers::atom_window_attn_fwd` (precomputed pair bias or fused `z_atom_in` projection)
3. **ABI version guards:** Every bridge call verifies `afm_pf_api_version() == AFM_PF_API_VERSION` (and `afm_esmc_api_version() == AFM_ESMC_API_VERSION` on the PLM path) before dispatching into `libariax_formers_core`.

---

## 2. Build, Linking & Portability

Built and cached automatically on first use (or ahead of time via `ariax-formers prebuild`) by `python/ariax_formers/torch/build.py`:

- **Compiler:** Plain host C++20 compiler (`g++` or `clang++`, **no `nvcc`**) with `-O3 -fPIC -fvisibility=hidden -Wall -Wextra -Werror`, matching PyTorch's `_GLIBCXX_USE_CXX11_ABI` flag.
- **Linking & symbol isolation:** Links on Linux against the co-located singleton `libariax_formers_core_{arch}_{digest}.so` via `-Wl,-rpath,$ORIGIN` (`@loader_path` on macOS) and PyTorch's shared libraries (`-ltorch_python -ltorch -ltorch_cpu -lc10`, plus `-ltorch_cuda -lc10_cuda` when built with `-DAFM_TORCH_HAS_CUDA=1`), with `-Wl,--exclude-libs,ALL` and `-Wl,--version-script=csrc/torch_ext/afm_torch.ver` (exporting only `afm_torch_*` and `PyInit_*`).
- **Loading:** Loaded under `RTLD_LOCAL` after resolving the co-located core DSO (also supporting packaged wheel artifacts `libariax_formers_core_{arch}.so.<major>` and `libariax_formers_torch_ext_stable_abi3.so`).
- **CPU-stub portability:** Compiles cleanly without CUDA headers when built without `-DAFM_TORCH_HAS_CUDA=1` (e.g., on macOS arm64 hosts) for CPU contract tests and validation.
