# `ariax-formers` Technical Architecture & ABI Reference (`v1.1.0`)

> **License:** `LicenseRef-AriaxBio-SAL-1.2` (see [LICENSE](../LICENSE), [AGENTS.md](../AGENTS.md), and [LICENSES/THIRD_PARTY_NOTICES.md](../LICENSES/THIRD_PARTY_NOTICES.md))

This reference explains how `ariax-formers` accelerates unmodified PyTorch and JAX biomolecular models through one shared native engine — covering the singleton CUDA library split, C-ABI contracts, VRAM-budgeted backpropagation, JAX AlphaFold 2 seams, Cloud TPU and Apple Metal backends, and zero-GPU upstream compatibility testing.

---

## 1. Multi-Backend Architecture

Across AlphaFold 2/3, Boltz-2, BoltzGen, Protenix, OpenFold3, OpenDDE-v2, ESMFold2, ProteinMPNN, Flash-IPA, and protein language models, runtime is dominated by a small set of memory-bound neural-network primitives ($O(L^3)$ `TriMul` and `TriAttn`, wide SwiGLU/AdaLN transitions, MSA stacks, 200-step Diffusion, sparse kNN graphs, and autoregressive MPNN decoding).

Rather than forcing a monolithic C++ rewrite (which breaks Python autograd and custom biophysical losses) or maintaining fragile per-model forks, `ariax-formers` drops one shared native engine underneath unmodified PyTorch and JAX processes:

```mermaid
flowchart TB
    subgraph Apps["Unmodified Upstream Workflows & Custom Pipelines"]
        J_APPS["JAX: AlphaFold 2 · ColabFold · ColabDesign · BindCraft2 · AlphaFold 3 · MPNN FFI"]
        T_APPS["PyTorch: Boltz-2 · BoltzGen · Protein-Hunter · Protenix v2 · OpenFold3 · OpenDDE-v2 · ESMFold2 · HF ESMFold · ESMC/ESM3/ESM2 · ProteinMPNN · Flash-IPA · Sparse kNN"]
    end

    subgraph UX["2-Tier Activation (Zero Eager Accelerator Init)"]
        HOOK["CLI & Hooks: ariax-formers activate/doctor/prebuild/serve/cache · ariax-accel · afm.activate()"]
        PLUG["Tier 1: Direct Ops, convert(verify=True), ariax_formers.af2 · Tier 2: Reversible Module Shims"]
    end

    subgraph CUDA["NVIDIA CUDA Backend (sm_80 · sm_86 · sm_89 · sm_90a · sm_120a; sm_100a Planned)"]
        FFI["Thin Host JAX XLA FFI Adapter (csrc/jax_ffi/)"]
        TEXT["Thin Host PyTorch Adapter (csrc/torch_ext/: per-version or optional ABI3 2.10+)"]
        subgraph Core["Singleton Native CUDA Core (libariax_formers_core_*.so, Zero XLA/JAX/Torch Headers)"]
            ABI["C-ABI Layer (csrc/core/abi/): Core v3 · Pairformer/Wide/Diff/Atom/BoltzGen · PLM · MPNN · IPA · Sparse"]
            PLAN["Memory & Tape Planners (csrc/core/core/): Graded T0..T4/AUTO · VRAM-Budgeted Tape · External VMM Pool"]
            ENG["Execution Engines (csrc/core/engine/): Evoformer · Deep-MSA T0 · Pairformer · MSA · Diffusion · SM/IPA · PLM"]
            KRN["Arch Dispatch & Kernels (csrc/core/kernels/): sm_80..89 · sm_90a · sm_120a · sm_100a (planned probe) · Portable Common"]
        end
        FFI --> ABI
        TEXT --> ABI
        ABI --> PLAN --> ENG --> KRN
    end

    subgraph TPU["Google Cloud TPU (v5e / v5p / v6e, python/ariax_formers/tpu/)"]
        TPU_K["Pure-JAX Pallas Mosaic: AF2 Evoformer + Full AF3 Stack (Pairformer L<=1024, MSAModule, Diffusion) + Auto HBM Remat"]
    end

    subgraph METAL["Apple Silicon Metal (M1-M5, python/ariax_formers/metal/)"]
        MTL_CORE["Modular Metal Core (csrc/metal_core/): core + afm_metal_caps + 8 engine/*.mm + 19 .metal + MTLBinaryArchive"]
        MTL_JAX["JAX Metal: AF2 via metaljax (48-bit cap mask) + AF3 External FFI (csrc/jax_metal_ffi/, 8 C99 exports) · _metal_af3.py"]
        MTL_MPS["PyTorch MPS (csrc/torch_mps_ext/, 49 ops): _mps_dispatch · _mps_autograd · _mps_weight_cache · opt-in W8A16"]
        MTL_JAX --> MTL_CORE
        MTL_MPS --> MTL_CORE
    end

    J_APPS & T_APPS --> HOOK --> PLUG
    PLUG --> FFI
    PLUG --> TEXT
    PLUG --> TPU_K
    PLUG --> MTL_JAX
    PLUG --> MTL_MPS
```

---

## 2. Shared Native CUDA Core & DSO Split

### Why PyTorch and JAX Share One Dynamic Core Library

Both `libariax_formers_jax_ffi_*` and `libariax_formers_torch_ext_*` dynamically link against a single co-located native CUDA core (`libariax_formers_core_<arch>_<digest>.so`, or `libariax_formers_core_sm{80,86,89,90a,120a}.so.3` in optional Linux CUDA binary wheels assembled via `tools/build_wheel.py`).

Static archive linking into each framework bridge is strictly prohibited: duplicating process-global CUDA state (`ScopedCublasHandle` slot pools, warmup flags, `PlanCache`, external VMM tape pool, and MXFP8 weight cache) would cause split-brain CUDA Graph capture failures (`cudaErrorStreamCaptureUnsupported`) and double cubin VRAM usage whenever PyTorch and JAX coexist in one process.

### Build, Link & Load Contract

1. **Singleton Native CUDA Core (`libariax_formers_core_*.so`):**
   - Compiled with `nvcc -shared` from `csrc/core/{abi,core,engine,ops_tables,kernels}` with **zero** `xla/`, `jax/`, `torch/`, `ATen/`, `c10/`, or `pybind11/` headers and zero `-rdc=true` / `nvcc -dlink`.
   - Dynamically links `libcudart.so.{13,12}` and `libcublas.so.{13,12}` (no `-lcuda`; `cuTensorMapEncodeTiled` resolves dynamically via `cudaGetDriverEntryPointByVersion`).
   - Exports only explicit C-ABI symbols via `csrc/core/abi/afm_core.ver` and `--exclude-libs,ALL` (never wildcarding `*_ffi`).
2. **Thin Host-Only JAX XLA FFI Adapter (`csrc/jax_ffi/`):**
   - Compiled with host `g++` / `clang++ -shared` (**no `nvcc`**) under `-std=c++20 -O3 -fPIC -fvisibility=hidden -fno-gnu-unique -Wall -Wextra -Werror`.
   - Makes no direct `cuda*` or `cublas*` calls, links the core via `$ORIGIN`, loads under `RTLD_LOCAL`, and carries no `DT_NEEDED` entries for `libcudart` or `libcublas`.
   - Optional Linux binary wheels (`tools/build_wheel.py`) support per-arch bridges (`libariax_formers_jax_ffi_<arch>.so`), audit ELF `SONAME`/`RPATH`/`DT_NEEDED`, and verify SHA-256 digests in `_lib/manifest.json` during `prebuilt_trunk_libs()` and `_packaged_planner_core()` loads.
3. **Thin Host-Only PyTorch Extension Adapter (`csrc/torch_ext/`):**
   - Compiled with host `g++` / `clang++` (**no `nvcc`**); optional Linux binary wheels ship per-version / per-arch bridges alongside an optional `Py_LIMITED_API` stable ABI3 bridge for **PyTorch 2.10+**.
   - Allocates transient scratch strictly via `at::empty` (`CUDACachingAllocator`, CUDA Graph safe) and forwards `c10::cuda::getCurrentCUDAStream(dev).stream()` to `afm_pf_*` / `afm_esmc_*`.

### Native Codebase & Attribution Layout

Legacy vendored third-party directories (`csrc/core/third_party/`, `csrc/core/adapters/`) and all Apache-2.0 / Anthropic-derived source code have been removed; no CUTLASS, CuTe, FlashAttention-3, or PyTorch headers are vendored in `csrc/core/`. Shared capture-safe CUDA runtime utilities live in `csrc/core/core/afm_cuda_runtime.cuh`, and device kernels live under `csrc/core/kernels/{common,sm90a,sm120a}/` plus the planned Blackwell datacenter probe header (`csrc/core/kernels/sm100a/tcgen05_probe_sm100a.cuh`).

Ariax Bio's original code is licensed under `LicenseRef-AriaxBio-SAL-1.2`. The 24 CUDA kernel files adapting pure MIT-licensed **FoldJet Engine** primitives carry `SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT` with full attribution in [LICENSES/THIRD_PARTY_NOTICES.md](../LICENSES/THIRD_PARTY_NOTICES.md).

---

## 3. Native C-ABI Contracts (`csrc/core/abi/`)

All public ABI headers are pure C99/C11/C++20 with zero framework or CUDA includes. Linear weight pointers follow PyTorch row-major `[out_features, in_features]` layout, and callers initialize `struct_bytes` (or `base.struct_bytes`) per each header's compile-time layout assertions.

### 3.1 Core Trunk API v3 (`AFM_CORE_API_VERSION = 3u`, `afm_core_api.h`)
Exports `afm_core_*`: version/arch queries, slab/scratch/plan sizing, capture-safe slab checks, warmup helpers, weight packing (`evo`, `extra_msa`, `tmpl64`, `sm`), forward/backward execution (including external-tape variants and bounded-scratch deep-MSA `T0` forward up to `N_msa = 512`), fixed-base VMM tape pool (`afm_core_ext_tape_*`), immutable `sm_120a` MXFP8 weight cache, and GPU ThreeFry-2x32 dropout masks.

### 3.2 Pairformer, Wide-Trunk, MSA, Diffusion, BoltzGen & AtomWindowAttn (`AFM_PF_API_VERSION = 1u`, `afm_pairformer_v2_api.h`)

Key design contracts (preserving binary compatibility with `afm_pairformer_abi.h`, `AFM_TRUNK_ABI_VERSION = 2u`):

- **Wide-trunk support (`C_z ∈ {64, 128, 192, 256, 320, 384, 448, 512}`):** Covers width-64 miniformers/templates, width-128 AF3/Boltz-2 (`64` blocks)/Protenix v1/OpenFold3, width-256 `Protenix v2` (`D_tri=64` `F+B`) and `ESMFold2` (`AFM_PF_OP_SKIP_TRIATTN`), and ultra-wide trunks (`Mol-1` `C_z=320`, `RFD4` `C_z=384→256`, `OpenDDE-v2` `C_z=512`).
- **Streaming SwiGLU (`PT_SWIGLU_V1`):** Streams `BH=32` hidden slices (`~48 KiB` double-buffered staging, well within Hopper's `227 KiB` shared memory) and accumulates outputs in FP32 in deterministic order.
- **Per-site normalization & orientation flags:** Independent `AfmPfNormDesc` descriptors (`LN`, `RMSNorm`, `Identity`, `AdaLN`), `AFM_PF_OP_TRIMUL_IN_SWAP_AB` for AF2 vs. AF3/Boltz/Protenix/OpenFold3/ESMFold2 branch order, and `AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE` (auto-probed across `OpenFold3` `0.4.5` vs. `0.5.1`).
- **AF3 Alg. 9 OPM & dual MSA ordering:** `AFM_PF_OP_OPM_BIAS_AFTER_MEAN` computes `W(P/n) + b` instead of `(WP + b)/n`; `AFM_PF_OP_MSA_OPM_AFTER_PWA` switches between AF3 order (`OPM → PWA → MSATrans → PairStack`) and Boltz-2/`OpenFold3` order (`PWA → MSATrans → OPM → PairStack`).
- **2D mask safety:** Tracks `seq_mask_u8` and `pair_mask_2d_u8` separately (`MASK_ALL_VALID`, `MASK_SEPARABLE_PADDED`, `MASK_PRESERVE_INVALID_RESIDUAL`); non-separable 2D hole masks fall back to stock PyTorch with `0.0` drift.
- **`DiffusionTransformer` & `AtomWindowAttn`:** Batched `[B_samples, L, C_s]` (`B <= 64`) with AF3 `AdaLN`/`adaLN-Zero`, shared or per-block BF16/E4M3 pair bias, opt-in MXFP8, and local all-atom windowed attention (`afm_pf_atom_window_attn_fwd`, CUDA Graph safe), plus differentiable `afm_pf_grad_v1` entry points (`Pairformer`, `MSAModule`, `DiffusionTransformer`, `AtomWindowAttn`, `AtomSWA`).

### 3.3 Protein Language Models, MPNN, Flash-IPA & Sparse Graphs
`afm_esmc_api.h` (`AFM_ESMC_API_VERSION = 1u`) backs `ESMC-300M/600M/6B`, `ESM3` (47 layers after geometric block 0), and `ESM2-650M/3B` / `SaProt` (FP32 RoPE/GELU, multi-chain `sequence_id`, frozen-weight backward with auto-selected `T0_COMPACT`/`T1_RESIDENT` tape). Dedicated C-ABI headers back `ProteinMPNN`/`SolubleMPNN` (`afm_mpnn_api.h`), standalone FP32 `Flash-IPA`, and sparse kNN/edge-attention/segmented-reduce ops.

### 3.4 Model Profile Matrix

| Model Family | Blocks / Layers | `C_z` / `C_z_mid` | `H_tri × D_tri` | `C_s` / `H_s × D_s` (or `d_model`) | Key Flags & Modes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`AF3` / `PROTENIX_V1` / `OPENFOLD3`** | 48 / 16 | `128 / 128` | `4 × 32` | `384 / 16 × 24` | `TRANS_SWIGLU \| SINGLE_APB \| SINGLE_Q_BIAS` |
| **`BOLTZ2`** | **64** | `128 / 128` | `4 × 32` | `384 / 16 × 24` (or `0`) | Graded `F+B` tape, `BWD_DET_ZERO_ATOMIC` |
| **`PROTENIX_V2`** | 48 | **`256 / 256`** | `8×32` / `4×64` | `384 / 16 × 24` | `D_tri=64` `F+B`, `TRANS_SWIGLU` |
| **`ESMFold2`** | 24 / 48 | **`256 / 256`** | `0 × 0` (skip) | `0` | `SKIP_TRIATTN \| TRANS_SWIGLU` (`F` + `F+B`) |
| **`Mol-1` / `RFD4` / `OpenDDE-v2`** | 4 / 7 / 48 | **`320` / `384→256` / `512`** | `4–16 × 32` | optional | `TRANS_SWIGLU` (`Mol-1`: `SINGLE_TRANS_FP32`) |
| **`BOLTZGEN`** | ≤64 | `{64,128,256}` | opt. skip | `{0,384,768}` | `BOLTZGEN_MINIFORMER`, `BOLTZGEN_DOUBLE_GATE`, `AtomWindowAttn` |
| **`MSA_PAIRFORMER`** | 4 | `{64,128,256}` | opt. skip | `C_m ∈ {64..464}` | `OPM_BIAS_AFTER_MEAN`, opt. `MSA_OPM_AFTER_PWA` |
| **`DIFFUSION`** | 24 | `{0,64..256}` | `0` | **`768 / 16 × 48`** | `SINGLE_APB \| SINGLE_ADALN \| [PRECOMPUTED_BIAS \| E4M3_BIAS \| FAST_MXFP8]` |
| **`ESMC` / `ESM3` / `ESM2`** | 30..80 | — | — | `960..2560` (`D=64`) | `afm_esmc_*` (`NO_QK_LN`, `ACT_GELU`, `PROJ_BIAS`, `TAPE_AUTO`) |

### 3.5 Portable Common Kernel Families (`csrc/core/kernels/common/`)
`pair_swiglu`, `single_apb`, `msa_pwa`, `trimul_c256`, `pairformer_bwd`, `diffusion_200step`, `atom_window_attn`, `boltzgen_ops`, and `esmc_transformer`.

---

## 4. VRAM-Budgeted Autograd Tape & Capture Safety

Instead of forcing an all-or-nothing choice between full activation storage (which OOMs) and naive per-layer recomputation (which slows down backprop), `ariax-formers` budgets saved activations directly against available GPU memory:

- **Evoformer (`tc2_tape_planner.cpp`):** Plans `T0` (forward-only) through `T4` (full save) and `AUTO` hybrid schedules with liveness verification.
- **Pairformer (`vram_tape_budget_gb`):** `afm_pf_set_vram_budget_bytes` chooses graded block checkpoints (`0.0 GiB`, `"auto"`, `4.0 GiB`, `10.0 GiB`) with optional zero-atomic determinism (`AFM_PF_OP_BWD_DET_ZERO_ATOMIC`).
- **PLMs (`AFM_ESMC_FLAG_TAPE_AUTO`):** Auto-selects resident vs. compact activation tapes against the VRAM budget.
- **CUDA Graph & XLA Command Buffer safety (`AFM_CMDBUF=1`):** Execution handlers perform zero `cudaMalloc`/`cudaFree` calls or host syncs; scratch, tape, and `32 MiB` cuBLAS workspaces are framework-owned, and stream-capture-safe `ScopedCublasHandle` leasing prevents handle aliasing. On JAX runtimes lacking `COMMAND_BUFFER_COMPATIBLE` custom-call traits (such as `jaxlib 0.5.3`), `jax/trunk_ops.py` automatically falls back to standard FFI targets.

---

## 5. JAX AlphaFold 2 Direct API (`ariax_formers.af2`) & Zero-Patch Seams

### Direct Facade (`API_VERSION == 1`, `CORE_API_VERSION == 3`)
Importing `ariax_formers.af2`, `ariax_formers.metal`, or `ariax_formers.tpu` performs zero eager `jax`, `torch`, or `numpy` imports. Owned repositories can set `__ariax_formers_explicit_api__ = 1` in their package root to opt out of Layer-2 auto-patching for that package.

- **Lifecycle:** Build `Af2ModelBindings(...)` → `af2.create_runtime(...)` (`reference=True` forces unmodified execution) → `runtime.prepare_weights(...)` once per checkpoint → wrap tracing/lowering in `with runtime.trace_context(state_lengths=state_lengths):`.
- **Runtime identity:** `runtime_fingerprint(runtime)` returns a JSON-safe dict and `sha256` key covering package/API versions, backend, architecture, capabilities, `AFM_*` flags, compiler settings, and loaded CUDA binary hashes (`core_sha256`, `jax_ffi_sha256`).

### Shared Zero-Patch AF2 Seams (`plugins/_af2_common.py` & `_slab_cache.py`)
All four AF2 JAX plugins (`alphafold2`, `colabfold`, `colabdesign`, `bindcraft2`) share one reversible harness:

- **Monomer & Multimer parity:** Supports `opm_first` ordering, fused/unfused `TriMul`, `TemplatePairStack`, `ExtraMsaStack`, exact IEEE-FP32 `StructureModule / IPA`, Haiku RNG parity across `560/560` sites, and ColabDesign `prev_fn` slab reuse.
- **High-`N_msa` paths & VMM tape:** Beyond the `N_msa <= 8` differentiable fast path, `AFM_DEEP_MSA_T0` (default ON) runs all 48 Evoformer blocks in one bounded-scratch native call for inference `9 <= N_msa <= 512` (`L <= 2048`), while `AFM_STAGE1_PAIR_ONLY` (default ON) handles `N_msa > 512` or differentiable `N_msa > 8`. The external VMM tape pool (`AFM_EXTERNAL_TAPE`, default ON) ensures zero-growth buffer reuse on 24–32 GB GPUs.
- **Weight-slab caching & alignment:** `HostSlabCache` uses weakref-checked keys and passes `PackedModelSlabs` as traced JAX PyTree inputs so rotating models 1–5 causes zero XLA recompilation. `_slab_pad_bytes()` adds `256 B` alignment slack only inside `jit`/`vmap` traces (for `jaxlib < 0.6.2` temp arenas), keeping host-packed slabs exact-sized.
- **Fail-open safety:** Eligibility checks run before advancing Haiku PRNG keys, with atomic rollback on unexpected post-entry decline.

---

## 6. Cloud TPU (Pallas Mosaic) & Apple Silicon Metal Backends

- **Google Cloud TPU (`python/ariax_formers/tpu/`):** Pure-JAX Pallas Mosaic kernels for `v5e`, `v6e`, and `v5p` covering AF2 Evoformer and the full AF3 stack (48-block `lax.scan` Pairformer up to `L=1024` via automatic HBM remat tiers, 4-block `MSAModule`, 24-block `DiffusionTransformer`) plus full-parameter training VJP routing (`AFM_TPU_TRIATTN_FULL_PARAM_MIN_N`).
- **Apple Silicon Metal (`python/ariax_formers/metal/`, `csrc/metal_core/`, `csrc/jax_metal_ffi/`, `csrc/torch_mps_ext/`):**
  - **Modular Metal core:** `afm_metal_core.mm`, runtime capability prober `afm_metal_caps.mm` (Metal 3.1 portable vs. `Apple10` + macOS 26+ MSL 4.0, disabled via `AFM_METAL_DISABLE_MSL4=1`), 8 specialized `engine/*.mm` units, 19 `.metal` shader files, and persistent `MTLBinaryArchive` caching.
  - **Standalone PyTorch MPS bridge:** Zero-`metaljax` `TORCH_LIBRARY(ariax_formers_mps, ...)` exposing **49 operators** (default-on under `AFM_BACKEND=auto`, opt out via `AFM_MPS=0`), split across `_mps_dispatch.py` (unified-memory governor + opt-in W8A16 firewall), `_mps_autograd.py` (deterministic zero-atomic backward passes for `triattn_bwd`, `single_apb_bwd`, `pair_swiglu_bwd`, `trimul_bwd`, `ipa_bwd_v2`, `edge_attn_bwd`, and `edge_reduce_bwd`), and `_mps_weight_cache.py`.
  - **JAX Metal AF2 & AF3 FFI:** AF2 negotiates a **48-bit capability mask** (`_metal_dispatch_policy.py`) gating coarse trunks (`0x4000`), gradient trunks (`0x8000`), Flash-IPA (`0x10000`), and persistent `LowerCache` (`1 << 33`). AF3 exposes 8 pure C99 entry points in `csrc/jax_metal_ffi/` (17 `afm_metal_ffi.*` targets) registered when `metaljax` exports `metaljax_register_external_ffi`.

---

## 7. Engineering Invariants & Zero-GPU Contract Testing

### Core Invariants
1. **Exact precision by default:** `BF16 × BF16 → FP32` GEMMs (`AFM_PRECISION=exact`, `AFM_FP8=0`), IEEE-FP32 `StructureModule / IPA` (`AFM_SM_TF32=0`), and NaN-safe mask selection.
2. **Compiler & binary hygiene:** In the recorded `v1.0.0` `sm_120a` build audit, all `3,817 / 3,817` compiled functions verified `LOCAL:0` (`0 B` register spills; bounded `<= 256 B` static stack frames on a small subset); `sm_80` and `sm_90a` emit zero forbidden newer-arch instructions; strict symbol hiding via version scripts and `RTLD_LOCAL`.
3. **Zero eager imports:** Importing `ariax_formers` never loads `jax`, `torch`, `numpy`, or GPU drivers.

### Zero-GPU Upstream Compatibility Harness (`<60 s`)
To catch upstream signature drift, norm/layout changes, trigger-table desync, silent declines, and diffusion bias-cache lifetime bugs without GPU time, `tests/upstream_contracts/` runs on every commit (`.github/workflows/upstream-contracts.yml`):

- **Harvester & verifier (`tools/harvest_upstream_contracts.py`):** Captures deterministic JSON AST snapshots from source repos, live environments, or inspect logs, and enforces zero local-path leaks (`assert_no_local_paths()`).
- **Frozen snapshots (`tests/contracts/snapshots/*.json`):** **161 entries across 17 model families** covering **40 upstream repositories** (`99` `native_candidate`, `39` `decline_verified`, `14` `expected_reference`, `9` `structural_component`).
- **Contract suites:** `test_signatures.py` (binding/drift probes), `test_conversion.py` (`inspect_model` / `convert(verify=True)`), `test_dispatch.py` (trigger parity & no-silent-decline checks), and `test_cache_lifetimes.py` (20-step denoising `PairBiasHoistCache` hits, invalidations, weakref GC, and LRU eviction).

```bash
pytest -q tests/upstream_contracts/
python tools/harvest_upstream_contracts.py --verify-snapshots
```
