# Changelog

All notable changes to `ariax-formers` are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [1.1.1] - 2026-12-31

**Highlights:** `v1.1.1` fixes the `ariax-formers activate` autoloader crash in `dm-haiku` environments without `flax`, restores full `BindCraft2` trajectory speed and External VMM tape reuse (recovering a 12–18% `v1.1.0` regression where traced `ExtraMsaStack` slabs fell back to stock XLA), resolves co-resident VRAM BFC OOMs under `XLA_PYTHON_CLIENT_PREALLOCATE=false` on 40–48 GB GPUs, and cleans up CUDA hot-loop codegen across Hopper, Blackwell, and Ampere/Ada.

Verified live against `v1.0.0` on H100 (`sm_90a`, `0.995×` geomean, `ldgsts_odd_desc == 0`, `compute-sanitizer` 0 errors), RTX PRO 6000 (`sm_120a`, `0.996×–1.002×`, `0.000 Å` RMSD), and A100 40 GB (`sm_80`, `1.001×–1.002×`, plus `L=357` co-resident 8 GiB stress test with 0 OOMs).

### Fixed
- **PEP 562 autoloader crash in `dm-haiku` environments without `flax`:** Replaced `getattr()` over `sys.modules` in `sitecustomize.py` and `core/env.py` with `__dict__`-only attribute inspection (`_safe_module_attr()`) and hardened named `sys.modules` probes in `af2/__init__.py`, `jax/build.py`, and `plugins/mpnn.py`, eliminating `ImportError` triggers from `haiku.experimental.flax.__getattr__` and other lazy proxy modules.
- **Upstream `BindCraft2` 12–18% slowdown & `ExtraMsaStack` fallback:** Gated `+256 B` traced weight-slab alignment padding (`_slab_pad_bytes()`) strictly to `jaxlib < 0.6` (`0.5.3`), restoring zero-copy `slice_evo_slab_blocks()` and native 4-block `ExtraMsaStack` acceleration (`tc2_trunk_pair_fwd/bwd`) on `jaxlib >= 0.6`.
- **`BindCraft2` `RunModel.apply` double-tape & `trace_guard_fallback`:** `_tier1_apply` now delegates directly to `orig_apply` when `params_arg` is already a JAX tracer, preserving `PjitFunction` recycle boundaries and preventing double slab packing and double-tape VRAM growth on 40–48 GB GPUs.
- **Auto-tiering VRAM budgeting under `XLA_PYTHON_CLIENT_PREALLOCATE=false`:** Credited JAX BFC's retained free pool on warm trajectories, reserved `max(3 GiB, 10% VRAM)` non-tape XLA headroom on the physical-free clamp (preventing greedy BFC OOMs with co-resident PyTorch models like `Germinal` `AbLang2` at `L=357`), stopped double-charging resident AF2 weights on growing trajectories, and ranked feasible external-vs-JAX tape candidates by full recomputation quality (`T4 > T3 > T2Z > T1`).
- **Host & CUDA hot-loop polish:** Restricted `_detect_host_extra_mask_empty` identity caching to immutable JAX arrays (skipping redundant host slices and GPU-to-CPU syncs without aliasing mutable NumPy buffers), restored compile-time peeled `IS_TAIL` K-tile loops and 2-register SMEM prefetch on `sm_120a`/`sm_89`/`sm_80`, and restored zero-copy `fence_regs`, branchless `quad_transpose_m`, bounded `kMaskWords` clearing, and always-inline device lambdas on `sm_90a`.

## [1.1.0] - 2026-12-31

**Highlights:** `v1.1.0` replaces legacy vendored CUDA code with faster native Ariax Bio Hopper and Blackwell kernels (removing all Apache-2.0 / Anthropic dependencies), turns on Apple Silicon PyTorch MPS acceleration by default across all 17 PyTorch plugins, adds opt-in Mac W8A16 inference and expanded Metal differentiation, and hardens memory reuse on 24–32 GB GPUs and `jaxlib 0.5.3` environments.

Verified on H100 (`sm_90a`), RTX PRO 6000 (`sm_120a`), L40S (`sm_89`), and Apple M5 Max (including `TurboCraft2 v2.0.1` and `FreeBindCraft v3.0.0`). See [Benchmarks & Fidelity](docs/BENCHMARKS_AND_FIDELITY.md) for speedups, memory reductions, and FP32 accuracy across CUDA, Cloud TPU, and Apple Silicon.

### Added
- **Modular Apple Silicon Metal runtime:** Reorganized `csrc/metal_core/` with runtime Metal 3.1 / Metal 4 (MSL 4.0) capability probing (`AFM_METAL_DISABLE_MSL4=1` to stay on Metal 3.1), dedicated native engines per model family, and persistent `MTLBinaryArchive` shader caching.
- **Expanded PyTorch MPS ops & deterministic backward passes:** Extended native Apple Silicon PyTorch MPS coverage to 49 operators, adding deterministic (zero-atomic) backward passes for selected attention, transition, triangular, IPA, and sparse-edge operations, plus weakref-cached weight packing.
- **Opt-in Apple Silicon W8A16 inference:** Added weight-only quantized inference (`e4m3_g32` and `int8_g128`) on PyTorch MPS, strictly gated behind both `AFM_PRECISION=fast` and explicit `AFM_W8` scope (`esmc`, `diff`, or `all`).
- **Expanded JAX Metal capability support (AF2 & AF3):** Extended AF2 Metal capability negotiation across all 48 `metaljax` capability bits so coarse trunks, gradient trunks, Flash-IPA, and persistent caches unlock automatically when supported, and added capability-gated external FFI (`csrc/jax_metal_ffi/`) for AlphaFold 3 Pairformer, MSA, and diffusion ops.
- **Broader upstream compatibility tests:** Expanded frozen zero-GPU AST contract snapshots from 6 model families (40 classes) to 17 families (161 entries across 40 upstream repositories).
- **Contributor documentation:** Added `CONTRIBUTING.md`, GitHub PR template, and platform system requirements.

### Changed
- **Native Hopper & Blackwell CUDA kernels (zero Apache-2.0 / Anthropic dependencies):** Retired legacy vendored third-party directories (`csrc/core/third_party/foldjet/`, `csrc/core/adapters/`) and adapter shims in favor of faster native Ariax Bio `sm_90a` and `sm_120a` kernels (persistent SM90A `TriMul` up to `L=16384`, native SM90A/SM120A `TriAttn`, and capture-safe CUDA/cuBLAS runtime utilities) while keeping ABI v3 intact. MIT attribution is preserved in [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md) and `LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt` for the 24 surviving CUDA kernel files that adapt MIT-licensed FoldJet Engine primitives (`LicenseRef-AriaxBio-SAL-1.2 AND MIT`).
- **Default-on Apple Silicon PyTorch MPS routing:** Native PyTorch MPS acceleration is now enabled by default under `AFM_BACKEND=auto` on macOS `arm64` across all 17 PyTorch plugins (all 22 plugins total across PyTorch + JAX), with automatic fail-open for unsupported ops or shapes. Opt out cleanly via `AFM_MPS=0`, `AFM_BACKEND=cpu`, `AFM_DISABLE=1`, or legacy `AFM_MPS_EXPERIMENTAL=0`.
- **License & AI governance (`LicenseRef-AriaxBio-SAL-1.2`):** Updated `LICENSE`, package metadata, and SPDX headers to `LicenseRef-AriaxBio-SAL-1.2`; updated `AGENTS.md` and added `CLAUDE.md`, `.claude/settings.json`, and `docs/AI_POLICY_RATIONALE.md`.
- **24–32 GB GPU memory reuse:** Hardened CUDA external VMM gradient-tape headroom and zero-growth buffer reuse (live-verified on L40S).
- **Upstream model adapters & lazy triggers:** Added validated model adapters and synchronized lazy import triggers across all supported models while keeping zero eager framework imports at startup.
- **Wheel packaging & cache management:** Added per-architecture JAX/PyTorch bridge packaging (`--per-arch-jax-ffi`) and ELF audits in `tools/build_wheel.py`, added a one-line cold-compile stderr notice (suppressed by `AFM_NO_BANNER=1`), and extended `ariax-formers cache status` / `clear` to cover `jax_metal_ffi`, `metal_archives`, and `metal_mps` caches.

### Fixed
- **H100 CUDA 12.9 `ptxas` bug #6132797 & TriAttn backward scratch sizing:** Removed problematic `.L2::cache_hint` modifiers from SM90A `cp.async` helpers so CUDA 12.9 `ptxas` emits valid descriptors on H100 (verified clean under `compute-sanitizer` memcheck), and fixed padded scratch sizing for non-atomic `TriAttn` backward execution.
- **CUDA warmup, padding & bridge lookup:** Hardened pre-GPU CUDA warmup, guarded the retired legacy wide-column tape layout, fixed SM120A `TriAttn` backward padding, and tightened optional ABI3 PyTorch bridge lookup.
- **JAX / `jaxlib 0.5.3` CUDA FFI compatibility:** Added alignment slack for traced temporary slabs, updated FFI result-buffer handling, added automatic fallback when XLA command-buffer traits are unavailable, preferred verified prebuilt core binaries during host planning, and fixed ColabDesign `prev_fn` hook compatibility.
- **Apple Metal & MPS guards:** Added native Metal `TriAttn` end-bias mode flags, replaced the overly broad Metal frozen-weight tracer check with a zero-overhead `@jax.custom_jvp` tangent guard so explicit-API callers passing weight slabs through `jax.jit` run cleanly, rejected unsupported MPS reference-slab paths explicitly, fixed installed-package `_csrc/` discovery for JAX Metal AF3, and aligned lazy-hook precision checks for PyTorch MPS `fast` mode.
- **Direct-integration autoloader yield:** Added `__ariax_formers_explicit_api_targets__` support (plus `FreeBindCraft` `functions` host detection) so `ariax-formers activate` yields cleanly on wrapped external packages like `colabdesign` without double-patching while preserving pre-PJRT Metal setup and explicit CUDA plugin calls.

### Compatibility Notes
- Python `3.10+` remains supported; PyPI wheels bundle native C++/CUDA/Metal sources for automatic local compilation under `LicenseRef-AriaxBio-SAL-1.2`.
- Exact precision remains the default everywhere. On Apple Silicon (`macOS arm64`), PyTorch MPS acceleration is enabled by default under `AFM_BACKEND=auto` (opt out via `AFM_MPS=0`, `AFM_BACKEND=cpu`, `AFM_DISABLE=1`, or legacy `AFM_MPS_EXPERIMENTAL=0`); `AFM_W8` quantized inference stays strictly opt-in.
- JAX Metal acceleration requires a compatible `metaljax` ABI (`cytokineking/metaljax`).

## [1.0.0] - 2026-12-29

### Added
- Initial public release of `ariax-formers` under the Ariax Bio Source-Available License (updated to `LicenseRef-AriaxBio-SAL-1.2` in `v1.1.0`): transparent drop-in acceleration across 22 biomolecular structure prediction and protein design plugins via `ariax_formers.activate()`, `ariax-accel`, and persistent autoloading.
- Native CUDA kernels (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_120a`), PyTorch and JAX FFI bridges, Google Cloud TPU Pallas Mosaic support, and initial Apple Silicon Metal 3.1 kernels.
- Upstream AST compatibility test harness and zero-eager CLI tooling (`doctor`, `status`, `prebuild`, `cache`).

[1.1.1]: https://github.com/cytokineking/ariax-formers/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/cytokineking/ariax-formers/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/cytokineking/ariax-formers/releases/tag/v1.0.0
