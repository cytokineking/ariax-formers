# `ariax-formers` Technical Architecture & ABI Reference (`v1.0.0`)

> **License:** `LicenseRef-AriaxBio-SAL-1.1` (see [LICENSE](../LICENSE), [AGENTS.md](../AGENTS.md), and [LICENSES/THIRD_PARTY_NOTICES.md](../LICENSES/THIRD_PARTY_NOTICES.md))

This technical reference documents the multi-backend architecture, singleton CUDA DSO split, versioned C-ABI v3 contracts, JAX AlphaFold 2 direct API & zero-patch seams, Cloud TPU / Apple Metal backends, and zero-GPU upstream compatibility CI harness.

---

## 1. Multi-Backend Layer Architecture

Across AlphaFold 2/3, Boltz-2, BoltzGen, Protenix, OpenFold3, OpenDDE-v2, ESMFold2, ProteinMPNN, Flash-IPA, and modern PLMs, 75–95% of runtime sits inside mathematically regular but memory-bound trunk primitives ($O(L^3)$ `TriMul` / `TriAttn`, deep SwiGLU/AdaLN transitions, MSA ops, 200-step Diffusion, sparse kNN graphs, and autoregressive MPNN decoding). Instead of forcing monolithic C++ rewrites (which sever Python autograd and custom biophysical losses) or per-repo forks (which create rebase debt), `ariax-formers` embeds one shared native engine inside unmodified PyTorch and JAX processes:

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
        TEXT["Thin Host PyTorch Stable-ABI3 Adapter (csrc/torch_ext/)"]
        subgraph Core["Singleton Native CUDA Core (libariax_formers_core_*.so, Zero XLA/JAX/Torch Headers)"]
            ABI["C-ABI Layer (csrc/core/abi/): Core v3 · Pairformer/Wide/Diff/Atom/BoltzGen · PLM · MPNN · IPA · Sparse"]
            PLAN["Memory & Tape Planners (csrc/core/core/): Graded T0..T4/AUTO · VRAM-Budgeted Tape · External VMM Pool"]
            ENG["Execution Engines (csrc/core/engine/): Evoformer · Deep-MSA T0 · Pairformer · MSA · Diffusion · SM/IPA · PLM"]
            KRN["Arch Dispatch & Kernels (csrc/core/kernels/): sm_80..89 · sm_90a · sm_120a · Portable Common"]
        end
        FFI --> ABI
        TEXT --> ABI
        ABI --> PLAN --> ENG --> KRN
    end

    subgraph TPU["Google Cloud TPU (v5e / v5p / v6e, python/ariax_formers/tpu/)"]
        TPU_K["Pure-JAX Pallas Mosaic: AF2 Evoformer + Full AF3 Stack (Pairformer L<=1024, MSAModule, Diffusion) + Auto HBM Remat"]
    end

    subgraph METAL["Apple Silicon Metal (M1-M5, python/ariax_formers/metal/ + csrc/metal_core/)"]
        MTL_K["JAX Metal NAX/simdgroup via metaljax + Native PyTorch MPS .metallib · IEEE-FP32 IPA · Unified-Memory Governor"]
    end

    J_APPS & T_APPS --> HOOK --> PLUG
    PLUG --> FFI
    PLUG --> TEXT
    PLUG --> TPU_K
    PLUG --> MTL_K
```

---

## 2. Shared Native CUDA Core & DSO Split

### Singleton Core DSO (Why Static Archive Linking Is Prohibited)

Both `libariax_formers_jax_ffi_*` and `libariax_formers_torch_ext_*` dynamically link against one co-located singleton core library (`libariax_formers_core_<arch>_<digest>.so`, or `libariax_formers_core_sm{80,86,89,90a,120a}.so.3` in optional prebuilt Linux CUDA binary wheels built via `tools/build_wheel.py` / distributed via GitHub Releases; PyPI itself ships the universal `py3-none-any` wheel + sdist `< 10 MiB` bundling native sources for automatic JIT / `ariax-formers prebuild`). Static linking (`core.a`) into separate adapters is **strictly prohibited**: combining `-fvisibility=hidden`, `-Wl,--exclude-libs,ALL`, and `RTLD_LOCAL` across two copies would duplicate process-global CUDA state (`ScopedCublasHandle` slot pools, dynamic shared-memory attribute flags, cuBLAS warmup flags, fork pools, `PlanCache`, external VMM tape pool, and MXFP8 weight cache), causing split-brain CUDA Graph capture failures (`cudaErrorStreamCaptureUnsupported`) and 2× cubin/cuBLAS VRAM usage in mixed JAX/PyTorch processes.

### Exact Build, Link & Load Contract

1. **Singleton Native CUDA Core (`libariax_formers_core_*.so`):**
   - Compiled via `nvcc -shared` from `csrc/core/{abi,core,engine,ops_tables,adapters,kernels,third_party/foldjet}` with **zero** `xla/`, `jax/`, `torch/`, `ATen/`, `c10/`, or `pybind11/` headers and **zero** `-rdc=true` / `nvcc -dlink`.
   - Links shared `libcudart.so.{13,12}` (sharing TLS with XLA and PyTorch) and versioned `libcublas.so.{13,12}` (no `-lcuda`; `cuTensorMapEncodeTiled` resolves dynamically via `cudaGetDriverEntryPointByVersion`).
   - Enforces `-Xlinker --exclude-libs,ALL` and `-Xlinker --version-script=csrc/core/abi/afm_core.ver`, exporting only `afm_core_*`, `afm_pf_*`, `afm_esmc_*`, and explicit C-ABI symbols (never wildcarding `*_ffi`).
2. **Thin Host-Only JAX XLA FFI Adapter (`csrc/jax_ffi/`):**
   - Compiled with host `g++` / `clang++ -shared` (**no `nvcc`**) under `-std=c++20 -O3 -fPIC -fvisibility=hidden -fno-gnu-unique -Wall -Wextra -Werror`.
   - Issues **zero** direct `cuda*`/`cublas*` calls; links core via `-Wl,-rpath,$ORIGIN` (`@loader_path` on macOS) and `afm_jax_ffi.ver`, with **zero `DT_NEEDED` on `libcudart`/`libcublas`**, loaded under `RTLD_LOCAL`.
3. **Thin Host-Only PyTorch Extension Adapter (`csrc/torch_ext/`):**
   - Compiled with host `g++` / `clang++` (**no `nvcc`**); optional prebuilt Linux CUDA binary wheels (via `tools/build_wheel.py` / GitHub Releases) ship a `Py_LIMITED_API` stable ABI3 bridge (`libariax_formers_torch_ext_stable_abi3.so`, `0` `libtorch_python.so` or `libpython3.*` dependencies).
   - Allocates transient scratch exclusively through `at::empty` (`CUDACachingAllocator`, CUDA Graph pool-safe) and forwards `c10::cuda::getCurrentCUDAStream(dev).stream()` to `afm_pf_*` / `afm_esmc_*`. Compiles in CPU-stub mode without `-DAFM_TORCH_HAS_CUDA=1`.

### Multi-License Layout (`csrc/core/third_party/foldjet/`)

No CUTLASS, CuTe, FlashAttention-3, or PyTorch headers are vendored in `csrc/core/`. All `csrc/core/{abi,core,engine,kernels/common}`, `csrc/jax_ffi/`, `csrc/torch_ext/`, `csrc/metal_core/`, and `python/ariax_formers/` files are Ariax Bio original works (`LicenseRef-AriaxBio-SAL-1.1`). Under `csrc/core/third_party/foldjet/` and matching `sm90a`/`sm120a` adapters, MIT-licensed FoldJet Engine primitives (`vendor/trimul_sm80`, `vendor/triattn_sm80`, `vendor/triattn_sm90`) and Apache-2.0 `sm_90a` `TriMul` primitives (`vendor/trimul_sm90`, derived from Anthropic `uplifting-biomolecular-modeling` and FoldJet Engine) are cleanly separated with compound SPDX headers. See [LICENSES/THIRD_PARTY_NOTICES.md](../LICENSES/THIRD_PARTY_NOTICES.md) for the complete file-by-file inventory.

---

## 3. Native C-ABI Specification (`csrc/core/abi/`)

All public ABI headers are pure C99/C11/C++20 with zero framework or CUDA includes. Every descriptor struct begins with `uint32_t struct_bytes` and enforces compile-time LP64 layout assertions. All raw linear weight pointers use row-major PyTorch `[out_features, in_features]` layout.

### 3.1 Core Trunk API v3 (`AFM_CORE_API_VERSION = 3u`, `afm_core_api.h`)
Exports `afm_core_*`: version/arch/meta queries, slab/scratch/plan sizing, capture-safe slab checks, `afm_core_warmup_{dev,blas,aux}`, `afm_core_pack_{evo,extra_msa,tmpl64,sm}_slab`, `afm_core_{evo,tmpl64,extra_msa,sm}_{fwd,bwd}` (plus `*_ext` external-tape variants and bounded-scratch deep-MSA `T0` forward up to `N_msa = 512`), fixed-base VMM tape pool (`afm_core_ext_tape_*`), immutable `sm_120a` MXFP8 weight cache (`afm_core_mxfp8_cache_*`), and GPU ThreeFry-2x32 dropout mask launchers (`afm_core_threefry_*`).

### 3.2 Pairformer, Wide-Trunk, MSA, Diffusion, BoltzGen & AtomWindowAttn (`AFM_PF_API_VERSION = 1u`, `afm_pairformer_v2_api.h`)

Key architectural contracts (binary-compatible legacy prefix preserved in `afm_pairformer_abi.h`, `AFM_TRUNK_ABI_VERSION = 2u`):

- **Wide-Trunk Support (`C_z ∈ {64, 128, 192, 256, 320, 384, 448, 512}`):** Covers width-64 templates/miniformers, width-128 AF3/Boltz-2 (`64` blocks)/Protenix v1/OpenFold3 (reusing specialized `C_z=128` kernels via `TC2_WFLAG_RAW_BLOCK_PAYLOAD`), width-256 Protenix v2 (`D_tri=64` `F+B`) and ESMFold2 (`AFM_PF_OP_SKIP_TRIATTN`), and ultra-wide trunks (`Mol-1` `C_z=320` with `AFM_PF_OP_SINGLE_TRANS_FP32`, `RFD4` `C_z=384→256`, `OpenDDE-v2` `C_z=512`).
- **SwiGLU `PT_SWIGLU_V1` Streaming (`BH=32`):** Streams `BH=32` hidden slices (`~48 KiB` double-buffered staging, well inside Hopper's `227 KiB` shared-memory limit) and accumulates output in FP32 in deterministic slice order.
- **Per-Site Norm & Orientation Flags:** Independent `AfmPfNormDesc` descriptors (`LN`, `RMSNorm`, `Identity`, `is_adaln`, `has_scale`, `has_offset`, `eps_f32`); `AFM_PF_OP_TRIMUL_IN_SWAP_AB` for AF2 vs AF3/Boltz/Protenix/OpenFold3/ESMFold2 incoming `TriMul` branch ordering; `AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE` (auto-probed across OpenFold3 `0.4.5` vs `0.5.1`).
- **AF3 Alg. 9 OPM & Dual MSA Orderings:** `AFM_PF_OP_OPM_BIAS_AFTER_MEAN` computes `W(P/n) + b` instead of `(WP + b)/n`; `AFM_PF_OP_MSA_OPM_AFTER_PWA` switches between AF3 order (`OPM → PWA → MSATrans → PairStack`) and Boltz-2/OpenFold3 order (`PWA → MSATrans → OPM → PairStack`); `AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE` skips unused final-block `m` updates.
- **2D Mask Provenance:** Separately tracks `seq_mask_u8` (`[L]`) and `pair_mask_2d_u8` (`[L, L]`) with `MASK_ALL_VALID`, `MASK_SEPARABLE_PADDED`, and `MASK_PRESERVE_INVALID_RESIDUAL`; non-separable 2D hole masks fall back to stock PyTorch with `0.0` drift.
- **`DiffusionTransformer` & `AtomWindowAttn`:** Batched `[B_samples, L, C_s]` (`B <= 64`) with AF3 Alg. 26 `AdaLN`/`adaLN-Zero`, shared or per-block BF16 or E4M3 pair bias (`AfmPfDiffFwdArgsV2`), `s_cond` broadcast, opt-in MXFP8, and local all-atom windowed attention (`afm_pf_atom_window_attn_fwd`, precomputed bias or fused `z_atom_in` projection, `share_4win`, CUDA Graph safe).
- **Exported `afm_pf_*` Functions:** `afm_pf_api_version`, `afm_pf_query_sizes`, `afm_pf_pack_block_weights`, `afm_pf_pairformer_{fwd,bwd}`, `afm_pf_msa_module_fwd`, `afm_pf_diff_transformer_fwd`, `afm_pf_get_last_route_stats`, `afm_pf_boltzgen_{mini_trimul,miniformer,cond_trans}_{query_sizes,fwd}`, `afm_pf_atom_window_attn_fwd`, plus differentiable `afm_pf_grad_v1` entrypoints (`DiffusionTransformer`, `MSAModule`, `AtomWindowAttn`).

### 3.3 Protein Language Model C-ABI (`AFM_ESMC_API_VERSION = 1u`, `afm_esmc_api.h`)
Exports `afm_esmc_{api_version,query_sizes,pack_slab,pack_slab_v2,fwd,bwd}` for `ESMC-300M/600M/6B`, `ESM3` (47 accelerated layers after geometric block 0), and `ESM2-650M/3B` / `SaProt` (`NO_QK_LN`, FP32 GELU, optional LN/linear biases, GPT-NeoX FP32 RoPE, multi-chain `sequence_id`, frozen-weight backward with `T0_COMPACT`/`T1_RESIDENT` auto-tape). Dedicated C-ABI headers also back `ProteinMPNN`/`SolubleMPNN` (`afm_mpnn_api.h`), standalone `Flash-IPA`, and sparse kNN/edge-attention/segmented-reduce ops.

### 3.4 Model Profile Matrix

| Profile / Model Family | Blocks / Layers | `C_z` / `C_z_mid` | `H_tri × D_tri` | `C_s` / `H_s × D_s` (or `d_model`) | Key Flags & Modes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`AF3` / `PROTENIX_V1` / `OPENFOLD3`** | 48 / 16 | `128 / 128` | `4 × 32` | `384 / 16 × 24` | `TRANS_SWIGLU \| SINGLE_APB \| SINGLE_Q_BIAS` (OF3 auto-probes end-bias transpose) |
| **`BOLTZ2`** | **64** | `128 / 128` | `4 × 32` | `384 / 16 × 24` (or `0`) | Graded `F+B` tape, `BWD_DET_ZERO_ATOMIC` |
| **`PROTENIX_V2`** | 48 | **`256 / 256`** | `8×32` / `4×64` | `384 / 16 × 24` | `D_tri=64` `F+B`, `TRANS_SWIGLU` |
| **`ESMFold2`** | 24 / 48 | **`256 / 256`** | `0 × 0` (skip) | `0` | `SKIP_TRIATTN \| TRANS_SWIGLU` (`F` + `F+B`) |
| **`Mol-1` / `RFD4` / `OpenDDE-v2`** | 4 / 7 / 48 | **`320` / `384→256` / `512`** | `4–16 × 32` | optional | `TRANS_SWIGLU` (`Mol-1`: `SINGLE_TRANS_FP32`) |
| **`BOLTZGEN`** | ≤64 | `{64,128,256}` | opt. skip | `{0,384,768}` | `BOLTZGEN_MINIFORMER`, `BOLTZGEN_DOUBLE_GATE`, `AtomWindowAttn` |
| **`MSA_PAIRFORMER`** | 4 | `{64,128,256}` | opt. skip | `C_m ∈ {64..464}` | `OPM_BIAS_AFTER_MEAN`, opt. `MSA_OPM_AFTER_PWA` & `SKIP_LAST_M_UPDATE` |
| **`DIFFUSION`** | 24 | `{0,64..256}` | `0` | **`768 / 16 × 48`** | `SINGLE_APB \| SINGLE_ADALN \| [PRECOMPUTED_BIAS \| E4M3_BIAS \| FAST_MXFP8]` |
| **`ESMC` / `ESM3` / `ESM2`** | 30..80 | — | — | `960..2560` (`D=64`) | `afm_esmc_*` (`NO_QK_LN`, `ACT_GELU`, `PROJ_BIAS`, `TAPE_AUTO`) |

### 3.5 Portable Common Kernel Families (`csrc/core/kernels/common/`)
`pair_swiglu.{cuh,_tu.cu}` (`PT_SWIGLU_V1` + general SwiGLU/ReLU/AdaLN), `single_apb.{cuh,_tu.cu}` (`16×24`, `16×48` Diffusion, `32×32` ESMFold), `msa_pwa.{cuh,_tu.cu}` (2D-tiled OPM + strided-batched PWA), `trimul_c256.{cuh,_tu.cu}` (wide `TriMul`/`TriAttn` `C_z=64..512`), `pairformer_bwd.{cuh,_tu.cu}` (graded VRAM-budgeted backward), `diffusion_200step.{cuh,_tu.cu}` & `atom_window_attn.{cuh,_tu.cu}`, `boltzgen_ops.{cuh,_tu.cu}`, and `esmc_transformer.{cuh,_tu.cu}`.

---

## 4. Graded VRAM-Budgeted Autograd Tape & Capture Safety

- **Evoformer (`tc2_tape_planner.cpp`):** Plans `T0` (forward-only) through `T4` (full save) and `AUTO` mixed-tier schedules with compile-time and runtime liveness verification.
- **Pairformer (`vram_tape_budget_gb`):** `afm_pf_set_vram_budget_bytes` drives graded block saving (`0.0 GiB`, `"auto"`, `4.0 GiB`, `10.0 GiB`), unblocking 64-block `Boltz-2` `L=384` `F+B` in `5.2–12.9 GiB` VRAM with optional zero-atomic determinism (`AFM_PF_OP_BWD_DET_ZERO_ATOMIC`).
- **PLMs (`AFM_ESMC_FLAG_TAPE_AUTO`):** Auto-selects `T1_RESIDENT` vs `T0_COMPACT` against the VRAM budget (default `3 GiB`).
- **CUDA Graph & XLA Command Buffer Safety (`AFM_CMDBUF=1`):** Zero `cudaMalloc`/`cudaFree` or host syncs inside execution handlers; all scratch, tape, and `32 MiB` `cublas_ws` buffers are framework-owned, and stream-capture-safe `ScopedCublasHandle` leasing prevents handle workspace aliasing during capture or replay.

---

## 5. JAX AlphaFold 2 Direct API (`ariax_formers.af2`) & Zero-Patch Seams

### Direct Facade (`API_VERSION == 1`, `CORE_API_VERSION == 3`)
Importing `ariax_formers.af2`, `ariax_formers.metal`, or `ariax_formers.tpu` performs zero eager `jax`, `torch`, or `numpy` imports. Owned repos declare `__ariax_formers_explicit_api__ = 1` in their package root `__init__.py` to suppress Layer-2 auto-patching (`reason="explicit_api"`).

- **Lifecycle:** Build `Af2ModelBindings(...)`, call `af2.create_runtime(backend="auto", precision="exact", bindings=bindings)` (`reference=True` forces unmodified execution), call `runtime.prepare_weights(...)` once per checkpoint (weights only — keys and masks belong to each pass), and enter `with runtime.trace_context(state_lengths=state_lengths):` around tracing/lowering.
- **Key Lazy Facade Exports (`ariax_formers.af2.__all__`):** `prepare_host_slabs`, `prepare_pair_step_host_slabs`, `slab_trace_scope`, `current_trace_slabs`, `release_external_tape_pool`, `device_ordinal`, `extra_mask_proof` / `valid_extra_mask_proof`, `pack_evo_stack_keys`, `metal_requested` / `tpu_requested`, `get_metal_af2_backend`, `get_tpu_af2_backend`, `metal_ops`, `tpu_ops`, and `runtime_fingerprint(runtime)` (returns JSON-safe identity record + `sha256` combining package/API versions, active backend/arch/caps, `AFM_*` flags, hashed compiler env vars, and verified `core_sha256` / `jax_ffi_sha256` DSO digests without ever leaking local paths or triggering builds). Explicit DSO overrides use `AFM_CORE_SO` + `AFM_JAX_FFI_SO`.

### Zero-Patch AF2 Seams (`plugins/_af2_common.py` & `plugins/_slab_cache.py`)
All four AF2 JAX plugins (`patch_colabdesign`, `patch_colabfold`, `patch_alphafold2`, `patch_bindcraft2`) share one reversible Layer-2 harness:
- **Monomer & Multimer Parity:** Native `opm_first` (`1` multimer, `0` monomer), auto-detected fused/unfused `TriMul` weights, `TemplatePairStack` (`C_t=64`, `ta_first` / `no_tail`), empty & populated `ExtraMsaStack` (`opm_not_first`), exact IEEE-FP32 `StructureModule / IPA` (`has_scalar_bias`, `position_scale`, `rot_to_quat`), and exact Haiku RNG advancement (`560/560` sites via GPU ThreeFry-2x32 or `prng_pack.py`).
- **High-`N_msa` Execution Paths:** Beyond the `N_msa <= 8` differentiable fast path, `AFM_DEEP_MSA_T0=1` runs all 48 Evoformer blocks in one bounded-scratch native call for inference `9 <= N_msa <= 512` (`L <= 2048`), while `AFM_STAGE1_PAIR_ONLY=1` handles arbitrary `N_msa > 512` or differentiable `N_msa > 8` via prepacked per-block pair steps inside `jax.lax.scan`.
- **Two-Tier Hybrid Weight-Slab Cache:** Tier-1 `HostSlabCache` keys on `(tree_structure, leaf_id_tuple, device_id, arch_id, model_family)` with `weakref.ref` identity checks (eliminating `id()`-reuse aliasing) and passes `PackedModelSlabs` as traced JAX PyTree inputs so rotating models 1–5 causes zero XLA recompilation; Tier-2 `trace_slab_scope` hoists packing outside recycle loops for custom callers.
- **Pre-Mutation Eligibility & Fail-Open:** Pure eligibility checks execute **before** advancing `hk.maybe_next_rng_key()`, with atomic `PRNGSequence` rollback on unexpected post-entry decline.

---

## 6. Cloud TPU (Pallas Mosaic) & Apple Silicon Metal Backends

- **Google Cloud TPU (`python/ariax_formers/tpu/`):** Pure-JAX Pallas Mosaic kernels for TPU `v5e` (`15.75 GiB`), `v6e` (`31.24 GiB`, `256×256` MXU), and `v5p` (`95.73 GiB`) covering AF2 Evoformer and the full AF3 stack (48-block `lax.scan` Pairformer up to `L=1024` via automatic HBM remat tiers `save_tri_stat_msa` / `save_tri_stride2_msa` / `block`, 4-block `MSAModule`, 24-block `DiffusionTransformer`) plus `AFM_TPU_TRIATTN_FULL_PARAM_MIN_N` routing for full-parameter training gradients.
- **Apple Silicon Metal (`python/ariax_formers/metal/`, `csrc/metal_core/`, `csrc/torch_mps_ext/`):** Dual native path for macOS `arm64` (`M1–M5`) — JAX Metal NAX/simdgroup kernels via `metaljax` (requires the FBC Metal kernel ABI and Python `3.12+`; accelerates `TriAttn`, `TriMul`, `PairTransition`, IEEE-FP32 IPA under the unified-memory governor `_metal_memory_policy.py`), plus a standalone native PyTorch MPS `.metallib` runtime (`AFM_MPS_EXPERIMENTAL=1`, zero `metaljax` dependency, Python `3.10+`, PyTorch `>= 2.6`, Xcode Command Line Tools, certified on `M5 Max` for `MPNN`, `TriMul`, `ESMC`, strict-FP32 `Flash-IPA`, and `TriAttn`).

---

## 7. Fidelity Invariants & Upstream Compatibility CI Harness

### Engineering Invariants
1. **Exact precision default:** `BF16 × BF16 → FP32` GEMMs (`AFM_PRECISION=exact`, `AFM_FP8=0`), IEEE-FP32 `StructureModule / IPA` (`AFM_SM_TF32=0`), and NaN-safe mask selection.
2. **Compiler & binary hygiene:** All `3,817 / 3,817` `sm_120a` functions verify `LOCAL:0` (`0 B` register spills; `pf_single_fp32` `LOCAL:0, STACK:0`, `ipa_generic` `STACK>0` cut `12 → 2` max `8 B`, bounded `<= 256 B` static stack frames on a small subset); `sm_80`/`sm_90a` emit zero forbidden newer-arch instructions; strict symbol hiding via linker version scripts and `RTLD_LOCAL`.
3. **Zero eager framework imports:** Top-level `import ariax_formers` never imports `jax`, `torch`, `numpy`, or accelerator drivers.

### Zero-GPU Upstream Compatibility Contract Harness (`<60 s`)
To catch upstream signature drift, norm/layout misdetections, trigger-table desync, silent declines, and diffusion bias-cache lifetime regressions before spending GPU time, `ariax-formers` maintains a zero-GPU contract suite under `tests/upstream_contracts/` and `.github/workflows/upstream-contracts.yml`:

- **Harvester & verifier (`tools/harvest_upstream_contracts.py`):** Harvests deterministic JSON snapshots via AST (`--from-source`), live environments (`--from-env`), or inspect logs (`--parse-inspect-log`) and verifies snapshots (`--verify-snapshots`) with strict local-path leak checks (`assert_no_local_paths()`).
- **Frozen snapshots (`tests/contracts/snapshots/*.json`):** 40 classes across 6 upstream families (`opendde`, `boltz2`, `esmfold2_hf`, `protenix`, `ipa_ecosystem`, `ligandmpnn`).
- **Contract suites:** `test_signatures.py` (binding checks & drift probes), `test_conversion.py` (structural `inspect_model`/`convert(verify=True)` checks), `test_dispatch.py` (`sitecustomize._STATIC_TRIGGER_NAMES` parity & no-silent-decline invariant), and `test_cache_lifetimes.py` (20-step denoising `PairBiasHoistCache` hits, invalidations, weakref GC, and LRU eviction).

```bash
pytest -q tests/upstream_contracts/
python tools/harvest_upstream_contracts.py --verify-snapshots
```
