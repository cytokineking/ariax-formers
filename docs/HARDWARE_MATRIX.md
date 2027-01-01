# Hardware Capabilities Matrix

> **Version:** `ariax-formers v1.1.2` · **License:** `LicenseRef-AriaxBio-SAL-1.2`

Use this guide to choose the right machine for structure prediction, binder design, or protein language modeling. Through standard hooks and plugins, any unsupported chip, model, or shape **fails open cleanly** to stock PyTorch or JAX without crashing.

---

## Quick Hardware Recommendations

- **One workstation for everything (folding, gradient design, PLMs, MPNN):** **RTX PRO 6000 (96 GB)** or **RTX 5090 (32 GB)** (`sm_120a`) has the broadest coverage across both PyTorch and JAX.
- **Datacenter GPU & Cloud TPU clusters:** **H100 (`sm_90a`)** and **A100 (`sm_80`)** are certified across both PyTorch and JAX (`H200` uses the same `sm_90a` kernels). **Cloud TPU `v6e-1`** is certified for JAX AF2 and full 48-block AF3 up to `L=1024` inside 32 GiB HBM (`v5e` and `v5p` are implemented targets).
- **Interactive prototyping on a Mac:** Apple Silicon `M1–M5` (`macOS 14+ arm64`) runs native PyTorch MPS out of the box with zero `metaljax` dependency (enabled by default; opt out via `AFM_MPS=0`), plus JAX Metal AF2 and capability-gated AF3 via `metaljax`.
- **Blackwell Datacenter (`B200` / `GB200`, `sm_100a`):** Native support is **Planned** for a future release; jobs currently fail open to unmodified PyTorch/JAX.

---

## 1. Support by Hardware Family

| Hardware Family | Chips / Architectures | JAX Support | PyTorch Support | Status |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Blackwell (Workstation)** | `sm_120a` (`RTX 5090`, `RTX PRO 6000`) | Full AF2 / ColabFold / ColabDesign / BindCraft2, AF3 trunks, MPNN XLA FFI | Full Pairformer (`F` + `F+B`), Boltz-2, Protenix v2, OpenFold3, OpenDDE-v2, ESMFold2-Fast, BoltzGen, ESMC/ESM3/ESM2, HF ESMFold, Diffusion, AtomWindow, MPNN, Flash-IPA, Sparse kNN | **Certified** |
| **NVIDIA Hopper** | `sm_90a` (`H100` measured; `H200` target) | Full AF2 & AF3 trunks | Pairformer (`F` + `F+B`), Diffusion, ESMC/PLMs, MPNN, Flash-IPA (`F+B`), Sparse kNN | **Certified (`H100`)** |
| **NVIDIA Ampere (Datacenter)** | `sm_80` (`A100`) | Full AF2 & AF3 trunks | Pairformer (`F` + `F+B`), Diffusion, AtomWindow, ESMC/PLMs, MPNN, Flash-IPA (`F+B`), Sparse kNN | **Certified** |
| **NVIDIA Ada / Ampere (Workstation)** | `sm_89` (`L40S`, `RTX 4090`), `sm_86` (`RTX 3090`, `A6000`) | Full AF2 & AF3 trunks | Pairformer, Diffusion, AtomWindow, PLMs, MPNN, Flash-IPA, Sparse kNN | **JAX Certified · PyTorch Preview** |
| **NVIDIA Blackwell (Datacenter)** | `sm_100a` (`B200`, `GB200`) | Planned | Planned | **Planned** |
| **Google Cloud TPU** | `v6e` measured; `v5e`, `v5p` targets (`Pallas Mosaic`) | Full AF2 + full AF3 stack (`L <= 1024`) with automatic HBM remat | Tier-2 plugins fail open; Tier-1 `convert()` includes scoped inference-only `torch_xla_bridge` | **Certified (`v6e-1`)** |
| **Apple Silicon Metal** | `M1–M5` (`M5 Max` measured, `macOS arm64`) | AF2 fine ops + capability-gated coarse trunks & AF3 FFI (`metaljax`) | Default-on native MPS across all 17 plugins (49 ops, selected deterministic backward ops, opt-in W8A16; zero `metaljax`) | **Measured (`M5 Max`)** |
| **CPU / Other GPUs** | `x86_64` / `arm64` | Unmodified JAX | Unmodified PyTorch | **Graceful fail-open** |

---

## 2. Model-Family Matrix

| Model Family | Framework | `sm_120a` (5090 / PRO 6000) | `sm_90a` (H100 / H200) | `sm_80` (A100) | `sm_89 / sm_86` (L40S / 4090 / 3090) | `sm_100a` (B200 / GB200) | Cloud TPU (`v5e / v5p / v6e`) | Apple Silicon (`M1–M5`) | CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AF2 / Multimer / ColabFold / ColabDesign / BindCraft2** | JAX | Certified (`F`, `F+B`) | Certified (`F`, `F+B`) | Certified (`F`, `F+B`) | Certified (`F`, `F+B`) | Planned | Certified (`F`, `F+B` + remat) | Native ops + cap-gated trunks (`M5 Max` measured) | Fail-open |
| **AlphaFold 3 Pairformer / MSA / Diffusion** | JAX | Certified (`F+B` PF, `F` MSA/Diff) | Certified (`F+B` PF, `F` MSA/Diff) | Certified (`F+B` PF, `F` MSA/Diff) | Certified (`F+B` PF, `F` MSA/Diff) | Planned | Certified on `v6e-1` (`F`, `F+B`, `L<=1024`) | Cap-gated external FFI (`csrc/jax_metal_ffi/`) | Fail-open |
| **Boltz-2 / OpenFold3 / Protenix v2** | PyTorch | Certified (`F`, `F+B`) | Certified (`F`, `F+B`) | Certified (`F`, `F+B`) | Preview | Planned | Scoped Tier-1 XLA inference *(Tier-2 fails open)* | Default-on MPS (inference `convert()`) | Fail-open |
| **OpenDDE-v2 / Biohub ESMFold2-Fast** | PyTorch | Certified (`F`, EF2 `F+B`) | Certified (core) | Certified (core) | Preview | Planned | Scoped Tier-1 XLA inference *(Tier-2 fails open)* | Default-on MPS (`F`, EF2 `F+B`) | Fail-open |
| **BoltzGen** | PyTorch | Certified (`F`) | Certified (Diff) | Certified (Diff) | Preview | Planned | Fail-open | Default-on MPS (inference `convert()`) | Fail-open |
| **PLMs (`ESMC`, `ESM3`, `ESM2`, `HF ESMFold`)** | PyTorch | Certified (`F`, `F+B`, LoRA) | Certified (`ESMC`) | Certified (`ESMC`, `ESM3`) | Preview | Planned | Fail-open | Default-on MPS (`F`, frozen ESMC `F+B`) + opt-in W8A16 | Fail-open |
| **`ProteinMPNN` / `SolubleMPNN` / `LigandMPNN`** | PyTorch + JAX | Certified (PyTorch + JAX FFI) | Certified | Certified | Preview | Planned | Fail-open | Default-on MPS (`mpnn_decode`) | Fail-open |
| **Standalone `Flash-IPA`** (`OpenFold`, `BioEmu`, `IgFold`) | PyTorch | Certified (`F+B`, FP32) | Certified (`F+B`, FP32) | Certified (`F+B`, FP32) | Preview | Planned | Fail-open | Default-on MPS (`F` + `ipa_bwd_v2`) | Fail-open |
| **Sparse kNN / Edge-Attention / Reduce** | PyTorch | Certified (`F+B`) | Certified (`F+B`) | Certified (`F+B`) | Preview | Planned | Fail-open | Default-on MPS (`F` + `F+B` ops) | Fail-open |
| **All-Atom `F+B` & Ecosystem (`RF3`/`RFD4`/`Mol-1`/`ProMera-2`/`BioEmu2`/`Chai-1`)** | PyTorch | Kernel-verified | Kernel-verified | Kernel-verified | Preview | Planned | Fail-open | Default-on MPS (op/shape-dependent) | Fail-open |

### Non-CUDA Backend Notes (`v1.1.2`)

- **Apple Silicon PyTorch MPS:** Default-on under `AFM_BACKEND=auto` across all 17 PyTorch plugins (opt out via `AFM_MPS=0`, `AFM_BACKEND=cpu`, or `AFM_DISABLE=1`). Structural `convert()` on MPS is inference-only for general models (rejecting training and direct `pack_ref_slab()` calls), with frozen-weight differentiable `ESMFold2` `C_z=256` pair-only `F+B` (checkpointed native Metal backward kernels) and chunk-checkpointed frozen-weight `ESMC` `F+B` enabled (`ariax_formers.torch.MPS_AUTOGRAD_SUPPORTED = True`); dedicated `torch.ops.ariax_formers_mps.*` ops expose deterministic backward passes (`triattn_bwd`, `single_apb_bwd`, `pair_swiglu_bwd`, `trimul_bwd`, `ipa_bwd_v2`, `edge_attn_bwd`, `edge_reduce_bwd`). Opt-in W8A16 inference requires both `AFM_PRECISION=fast` and `AFM_W8=esmc|diff|all`.
- **Apple Silicon JAX Metal:** AF2 negotiates a 48-bit `metaljax` capability mask (coarse trunks, gradient trunks, and Flash-IPA activate only when advertised). AF3 uses capability-gated external FFI (`csrc/jax_metal_ffi/`) when `metaljax` exports `metaljax_register_external_ffi`.
- **Google Cloud TPU (`torch_xla_bridge`):** JAX runs natively via Pallas Mosaic. For PyTorch on TPU, Tier-2 plugins fail open cleanly; Tier-1 `convert()` includes a scoped inference-only `torch_xla_bridge` for eligible `Pairformer`, `pair_only`, and `MSA` calls (CPU/shim-verified; training and active gradients are rejected).

---

## 3. Precision, CUDA Graphs & Binary Packaging

| Hardware Family | Default (`exact`) | Opt-In `fast` | Opt-In `big` | CUDA Graphs | Multi-Arch Wheel Core DSO |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`sm_120a`** (5090, PRO 6000) | `BF16 → FP32`, FP32 IPA/LN | MXFP8 (e.g., `-10%` Diffusion) | Supported | Certified (`F` + `F+B`) | `libariax_formers_core_sm120a.so.3` |
| **`sm_90a`** (H100, H200) | `BF16 → FP32`, FP32 IPA/LN | FP8 | Supported | Certified | `libariax_formers_core_sm90a.so.3` |
| **`sm_80`** (A100) | `BF16 → FP32`, FP32 IPA/LN | Stays `exact` BF16 | — | Certified | `libariax_formers_core_sm80.so.3` |
| **`sm_89 / sm_86`** (L40S, 4090, 3090, A6000) | `BF16 → FP32`, FP32 IPA/LN | FP8 (`sm_89`) / `exact` (`sm_86`) | Supported (`sm_89`) | Preview | `libariax_formers_core_sm89.so.3`, `libariax_formers_core_sm86.so.3` |
| **`sm_100a`** (B200, GB200) | Planned | Planned | Planned | Planned | Excluded from `v1.1.0` |
| **Cloud TPU (`v5e / v5p / v6e`)** | `BF16 → FP32` (`exact` only) | Unsupported | Unsupported *(auto HBM remat runs independently)* | XLA compiled | Pure Python (no DSO) |
| **Apple Silicon (`M1–M5`)** | `BF16 → FP32`, FP32 IPA | MPS W8A16 opt-in (`AFM_W8`); JAX `exact` only | Unsupported *(unified-memory governor runs independently)* | Metal CBs | Native `.mm`/`.metal` (Metal 3.1 + runtime MSL 4.0) |
| **CPU / Other** | Framework default | Fail-open | Fail-open | — | Fail-open |

**Packaging:** PyPI and GitHub Releases publish the universal `py3-none-any` source wheel and sdist, bundling C++/CUDA/Metal sources for automatic local compilation or `ariax-formers prebuild` across `sm_80/86/89/90a/120a` and Apple Silicon Metal. Optional prebuilt Linux multi-arch binary wheels can be assembled from pre-staged libraries via `tools/build_wheel.py` (packaging `libariax_formers_core_sm{80,86,89,90a,120a}.so.3`, per-arch/per-version framework bridges, and an optional `Py_LIMITED_API` stable ABI3 PyTorch 2.10+ bridge).

---

## 4. Platform & OS Requirements

| Platform | Supported OS | Toolkit / Driver / Compiler | Python & Frameworks |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA** | **Linux** (`x86_64` / `aarch64`); *WSL2 on Windows* | **CUDA 12.8+ or 13.x** recommended (driver `>= 570` for 12.8+, `>= 580` for 13.x; match `nvcc` major to PyTorch/JAX CUDA major). Minimums: `sm_120a` CUDA 12.8+, `sm_90a` CUDA 12.5+ (driver `>= 555`), `sm_80/86/89` CUDA 12.4+ (driver `>= 550`). Source/JIT builds also need `g++ 11+` and `python3-dev`. | Python `3.10–3.13`<br>PyTorch `>= 2.6` and/or JAX `>= 0.5.0` |
| **Google Cloud TPU** | **Cloud TPU VM Linux** | Pure-Python Pallas Mosaic — **zero C++ or CUDA build** (`libtpu` bundled with `jax[tpu]`) | **Python `>= 3.11`** (`3.12` recommended) + **`jax[tpu] >= 0.8.0`** *(older default TPU images fail open cleanly)* |
| **Apple Silicon** | **macOS 14 (Sonoma)+** `arm64` *(macOS 15+ rec.; MSL 4.0 needs `Apple10` + macOS 26+; Intel Macs fail open)* | • **PyTorch MPS:** Xcode Command Line Tools (`clang++`; portable Metal 3.1, optional AOT `xcrun metal`, `AFM_METAL_DISABLE_MSL4=1` disables MSL 4.0)<br>• **JAX Metal (`[metal]`):** Ariax-compatible `metaljax` (`cytokineking/metaljax` `0.11.9+fbc8/fbc9`; PyPI `metaljax` has `caps == 0`) | • **MPS:** Python `3.10+`, PyTorch `>= 2.6`<br>• **JAX Metal:** **Python `3.12+`**, `jax >= 0.5.0` |
| **CPU / Other** | Linux / macOS / Windows | None | Python `3.10+`, `numpy >= 1.24` |

---

## Status Definitions

- **Certified:** Benchmarked end-to-end on the listed hardware (`RTX 5090`, `RTX PRO 6000`, `H100`, `A100`, `TPU v6e-1`; sibling chips sharing the same ISA — `H200`, `TPU v5e/v5p`, `M1–M4` — use the same kernels).
- **Kernel-verified:** Verified on kernel suites and model benchmarks (`RFD4`, `Mol-1`, ecosystem ops).
- **Preview:** Same compiled kernels and dispatch path, awaiting dedicated live PyTorch end-to-end runs.
- **Planned:** Scheduled for a future release (`sm_100a` / `B200` / `GB200`).
- **Fail-open:** Plugin and hook paths fall back cleanly to unmodified PyTorch or JAX; direct low-level APIs raise explicitly on unsupported inputs (e.g., `pack_ref_slab()` on MPS).

## Related Docs

- [README](../README.md) — Quickstart and headline results
- [Benchmarks & Fidelity](BENCHMARKS_AND_FIDELITY.md) — Full timings, VRAM profiles, and FP32 accuracy results
- [Advanced Usage](ADVANCED_USAGE.md) — Extras, environment variables, caching, serving, and troubleshooting
- [Pipeline Integration Guide](PIPELINE_INTEGRATION_GUIDE.md) — Direct Tier-1 APIs vs. zero-patch Tier-2 acceleration
