# Hardware Capabilities Matrix

> **Package version:** `ariax-formers v1.0.0`  
> **License:** `LicenseRef-AriaxBio-SAL-1.1`

Use this guide to pick the right machine for your folding, protein design, or protein language model job. Any hardware/model pair that is not natively accelerated **fails open cleanly** to unmodified PyTorch or JAX — your scripts never crash when moving between a laptop, a GPU workstation, and a Cloud TPU.

---

## Status Legend

- **Certified:** Measured end-to-end on live hardware for speed, memory, and numerical accuracy.
- **Preview:** Same compiled native kernels and dispatch path, awaiting dedicated live PyTorch smoke checks.
- **Planned:** Not yet supported or packaged in `v1.0.0`.
- **Graceful fail-open:** Runs unmodified upstream PyTorch or JAX with zero crashes and exact upstream behavior.

---

## 1. Support by Hardware Family

| Hardware Family | Architectures / Examples | JAX Capabilities | PyTorch Capabilities | Status |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Blackwell (Consumer / Workstation)** | `sm_120a` — RTX 5090, RTX PRO 6000 | Full AF2 / ColabFold / ColabDesign / BindCraft2 Evoformer, TemplateStack, ExtraMSA, exact-FP32 IPA/SM, AF3 Pairformer/MSA/Diffusion, and live-certified `ariax_formers.jax.mpnn_ops` XLA FFI | Full Tier-1 + Tier-2: Pairformer (`C_z = 64..512`, `F` + `F+B`), Boltz-2, Protenix v2.0.0, OpenFold3, OpenDDE-v2, ESMFold2-Fast (`2,850/2,850` dispatches), BoltzGen, ESMC/ESM3/ESM2, HF ESMFold, DiffusionTransformer (`F` + `F+B`), AtomWindowAttn (`F` + `F+B`), ProteinMPNN/SolubleMPNN, Flash-IPA (`F+B`), Sparse kNN / Edge-Attn / Reduce (`F+B`) | **Certified** *(JAX + PyTorch + Stable ABI3)* |
| **NVIDIA Hopper** | `sm_90a` — H100, H200 | Full AF2 / ColabFold / ColabDesign / BindCraft2 Evoformer, TemplateStack, ExtraMSA, exact-FP32 IPA/SM + AF3 trunk | Pairformer (`C_z = 128..512`, `F` + `F+B`, `SINGLE_SEQ_FP32` `3.49×`), DiffusionTransformer (`F` + `F+B`, `99.5%` parent-scope bias hoist) + EDM CUDA Graph, ESMC/PLMs, ProteinMPNN/SolubleMPNN, Flash-IPA (`F+B`, `1.53–22.15×`), Sparse kNN / Edge-Attn / Reduce (`F+B`), ecosystem kernels | **Certified** *(live H100 verified)* |
| **NVIDIA Ampere (Datacenter)** | `sm_80` — A100 | Full AF2 / ColabFold / ColabDesign / BindCraft2 Evoformer, TemplateStack, ExtraMSA, exact-FP32 IPA/SM + AF3 trunk | Pairformer (`C_z = 128..512`, `F` + `F+B`, `SINGLE_SEQ_FP32` `2.91×`), DiffusionTransformer (`F` + `F+B`, `-12.3%` A100 `Protein-Hunter` diffusion) + AtomWindowAttn + EDM CUDA Graph, ESMC/PLMs, ProteinMPNN/SolubleMPNN, Flash-IPA (`F+B`, bit-exact `det=0.0`), Sparse kNN / Edge-Attn / Reduce (`F+B`), ecosystem kernels | **Certified** *(live A100 verified; `0` forbidden `wgmma`/`sm_90`/`sm_120`)* |
| **NVIDIA Ada / Ampere (Workstation)** | `sm_89` (L40S, RTX 4090), `sm_86` (RTX 3090, A6000) | Full AF2 / ColabFold / ColabDesign / BindCraft2 Evoformer, TemplateStack, ExtraMSA, exact-FP32 IPA/SM + AF3 trunk | Pairformer, DiffusionTransformer, AtomWindowAttn, PLMs, ProteinMPNN/SolubleMPNN, Flash-IPA (`F+B`), Sparse kNN / Edge-Attn / Reduce (`F+B`) | **JAX Certified · PyTorch Preview** |
| **NVIDIA Blackwell (Datacenter)** | `sm_100a` — B200, GB200 | Planned | Planned | **Planned** |
| **Apple Silicon Metal** | `M1–M5` (`macOS arm64`, `metaljax` FBC ABI + native Metal MPS) | AF2 / ColabDesign / ColabFold / BindCraft2 Evoformer sublayers (`TriAttn`, `TriMul`, `PairTransition`), TemplateStack, and strict IEEE-FP32 StructureModule / IPA *(requires `metaljax` with FBC Metal kernel ABI, Python `3.12+`)* | Standalone zero-`metaljax` native Metal MPS C-ABI (`csrc/metal_core/` + `csrc/torch_mps_ext/`, Python `3.10+`, PyTorch `>= 2.6`, Xcode CLT): `MPNN` (`90.75×`), `TriMul` (`2.99×`), `ESMC` (`2.63×`), strict-FP32 `Flash-IPA` (`1.69×`), `TriAttn` (`1.07–1.19×`); opt-in `AFM_MPS_EXPERIMENTAL=1` with unified-memory governor & graceful fail-open | **Certified on `M5 Max`** *(JAX + PyTorch MPS)* |
| **Google Cloud TPU** | `v5e`, `v5p`, `v6e` (Pallas Mosaic) | AF2 / ColabDesign / ColabFold / BindCraft2 sublayer `TriMul`, `TriAttn`, `Transition`, `OPM`, `IPA` + chip-aware HBM remat; AF3 48-blk Pairformer, 4-blk MSAModule, 24-blk Diffusion (`v6e-1`) | Unmodified PyTorch | **Certified on `v5e` / `v5p` / `v6e`** *(PyTorch graceful fail-open)* |
| **CPU / Unsupported Hardware** | `x86_64` / `arm64` CPUs, other GPUs | Unmodified JAX | Unmodified PyTorch | **Graceful fail-open** *(zero crashes)* |

> **Note on Blackwell Datacenter (`sm_100a`):** B200 and GB200 (`tcgen05` / TMEM kernels) are **planned** and are not bundled in `v1.0.0` multi-arch wheels.

---

## 2. Model-Family Breakdown

| Model Family | Framework | `sm_120a` (RTX 5090 / PRO 6000) | `sm_90a` (H100 / H200) | `sm_80` (A100) | `sm_89 / sm_86` (L40S / 4090 / 3090) | `sm_100a` (B200 / GB200) | Cloud TPU (`v5e / v5p / v6e`) | Apple Silicon (`M1–M5`) | CPU / Other |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AF2 / AF2-Multimer / ColabFold / ColabDesign / BindCraft2** | JAX | Certified (`F` + `F+B`) | Certified (`F` + `F+B`) | Certified (`F` + `F+B`) | Certified (`F` + `F+B`) | Planned | Certified (`F` + `F+B` + remat) | Certified on `M5 Max` (fine ops + FP32 IPA) | Fail-open |
| **AlphaFold 3 Pairformer / MSA / Diffusion** | JAX | Certified (`F` + `F+B` PF/MSA, `F` Diff) | Certified (`F` + `F+B` PF/MSA, `F` Diff) | Certified (`F` + `F+B` PF/MSA, `F` Diff) | Certified (`F` + `F+B` PF/MSA, `F` Diff) | Planned | Certified on `v6e-1` (`F` + `F+B`, `L<=1024`) | Fail-open | Fail-open |
| **Boltz-2 / OpenFold3 (`0.4.5`–`0.5.1`) / Protenix v2.0.0** | PyTorch | Certified (`F` + `F+B` PF/MSA/Diff) | Certified (`F` + `F+B` PF/Diff) | Certified (`F` + `F+B` PF/Diff, `F` Atom) | Preview | Planned | Fail-open | Fail-open | Fail-open |
| **OpenDDE-v2 (`C_z=512`) / Biohub ESMFold2-Fast (`C_z=256`)** | PyTorch | Certified (`F`, EF2 `F+B`, `2,850/2,850` disp.) | Certified (`C_z=256/512` core) | Certified (`C_z=256/512` core) | Preview | Planned | Fail-open | Fail-open | Fail-open |
| **BoltzGen (`Miniformer`, `MiniTriMul`, `CondTrans`, `DiffusionTransformer`)** | PyTorch | Certified (`F`, autograd-safe) | Certified (`Diff` core) | Certified (`Diff` core) | Preview | Planned | Fail-open | Fail-open | Fail-open |
| **PLMs (`ESMC-600M`, `ESM3`, `ESM2-3B`, `HF ESMFold`)** | PyTorch | Certified (`F` + `F+B`, LoRA eval-merge, `ESM3` Blk-0) | Certified (`ESMC` `9.2–9.6×`) | Certified (`ESMC` `8.5–9.1×`, `ESM3` Blk-0) | Preview | Planned | Fail-open | Certified on `M5 Max` (`ESMC` `2.63×`) | Fail-open |
| **`ProteinMPNN` / `SolubleMPNN` / `LigandMPNN`** | PyTorch + JAX | Certified (PyTorch + JAX XLA FFI) | Certified (`33.2 ms`, `tok=1.0`) | Certified (`43.4 ms`, `tok=1.0`) | Preview | Planned | Fail-open | Certified on `M5 Max` (`90.75×`) | Fail-open |
| **Standalone `Flash-IPA` (`OpenFold`, `BioEmu`, `IgFold`)** | PyTorch | Certified (`F+B`, deterministic FP32) | Certified (`F+B`, `1.53–22.15×`, det `0.0`) | Certified (`F+B`, det `0.0`; bwd trails eager) | Preview | Planned | Fail-open | Certified on `M5 Max` (`1.69×` Fwd FP32) | Fail-open |
| **Sparse kNN / Edge-Attention / Segmented-Reduce** | PyTorch | Certified (`F+B`, scalar-gate `11–18×`) | Certified (`F+B`, `15–30×` reduce) | Certified (`F+B`, `3.51×` attn) | Preview | Planned | Fail-open | Fail-open | Fail-open |
| **All-Atom `F+B` (`DT`, `MSA`, `AtomWindow`, seg `PF`) & Ecosystem (`RF3`/`RFD4`/`Mol-1`/`ProMera-2`/`BioEmu2`/`Chai-1`)** | PyTorch | Certified (`23.8×` AtomWin, `4.0×` DT, `2.7–17.8×` eco) | Certified (`7.7×` DT `F+B`, `3.1–15.6×` eco) | Certified (`3.4×` DT `F+B`, `2.2–8.5×` eco) | Preview | Planned | Scoped `torch_xla` bridge *(CPU-verified)* | Opt-in MPS (`TriAttn`/`TriMul`) | Fail-open |

*Note: PyTorch models accelerate natively on NVIDIA CUDA by default, with opt-in standalone native PyTorch MPS acceleration (`AFM_MPS_EXPERIMENTAL=1`, zero `metaljax` dependency) certified on Apple Silicon `M5 Max`; on Cloud TPU and CPUs, PyTorch runs unmodified. On `sm_90a` (H100), `Flash-IPA` `F+B` accelerates across all sizes (`pair_N512` `1.53×`, `pair_N256` `4.04×`, `nopair_N256` `22.15×`, `det = 0.0`); on `sm_80` (A100), `Flash-IPA` stays bit-exact deterministic (`det = 0.0`, `rel_l2 <= 3.4e-6`, `0 B` bwd spills) while trailing PyTorch eager on backward (`0.72×` `pair_N256`).*

---

## 3. Precision, Memory & Binary Packaging

| Hardware Family | Default Precision (`exact`) | Opt-In `fast` (FP8 / MXFP8) | Opt-In `big` (Memory-Compressed) | CUDA Graph Support | Multi-Arch Wheel DSO |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`sm_120a`** (RTX 5090, RTX PRO 6000) | `BF16 × BF16 → FP32`, IEEE-FP32 IPA/LN | MXFP8 (e.g., `-10%` 200-step Diffusion) | Supported | Certified (`F` + `F+B` Pairformer/Diff/Atom/ESMC) | `libariax_formers_core_sm120a.so.3` |
| **`sm_90a`** (H100, H200) | `BF16 × BF16 → FP32`, IEEE-FP32 IPA/LN | FP8 | Supported | Certified (`0.0` drift EDM/Diff CG) | `libariax_formers_core_sm90a.so.3` |
| **`sm_80`** (A100) | `BF16 × BF16 → FP32`, IEEE-FP32 IPA/LN | Not used (stays `exact` BF16) | — | Certified (`0.0` drift EDM/Diff CG) | `libariax_formers_core_sm80.so.3` |
| **`sm_89 / sm_86`** (L40S, RTX 4090, RTX 3090, A6000) | `BF16 × BF16 → FP32`, IEEE-FP32 IPA/LN | FP8 (`sm_89`) / `exact` (`sm_86`) | Supported (`sm_89`) | Preview | `libariax_formers_core_sm89.so.3`, `libariax_formers_core_sm86.so.3` |
| **`sm_100a`** (B200, GB200) | Planned | Planned | Planned | Planned | **Excluded** from `v1.0.0` wheels |
| **Cloud TPU (`v5e / v5p / v6e`)** | `BF16 → FP32` (`exact` only) | Fail-open to `exact` | Auto HBM remat tiers | XLA compiled | Pure Python (no DSO) |
| **Apple Silicon (`M1–M5`)** | `BF16 → FP32`, IEEE-FP32 IPA (`exact` only) | Fail-open to `exact` | Unified-memory governor | Metal command buffers | Pure Python + `metaljax` + native MPS `.metallib` |
| **CPU / Unsupported** | Upstream framework default | Fail-open | Fail-open | — | Fail-open |

*Packaging & distribution (`v1.0.0`):* PyPI ships the universal `py3-none-any` wheel + sdist (`< 10 MiB`), bundling native C++/CUDA/Metal sources for automatic JIT compilation or `ariax-formers prebuild` across `sm_80/86/89/90a/120a` and Apple Silicon MPS. Prebuilt Linux CUDA multi-arch binary wheels can be built via `tools/build_wheel.py` or distributed via GitHub Releases, bundling the five per-architecture CUDA libraries (`libariax_formers_core_sm{80,86,89,90a,120a}.so.3`), a `Py_LIMITED_API` stable ABI3 PyTorch bridge (`libariax_formers_torch_ext_stable_abi3.so` with `0` `libtorch_python.so` or `libpython3.*` dependencies), persistent `mmap` disk slab caching (`AFM_SLAB_CACHE_DIR`), and `ariax-formers serve` resident daemon mode.

---

## 4. Quick Hardware Guidance for Protein Designers

- **Single workstation doing everything (folding + design + PLMs + MPNN):** Pick an **RTX PRO 6000 (96 GB)** or **RTX 5090 (32 GB)** (`sm_120a`) — every PyTorch and JAX feature in `v1.0.0` is live-certified there.
- **Datacenter GPU & Cloud TPU clusters:** **H100/H200 (`sm_90a`)** and **A100 (`sm_80`)** are live-certified for **both PyTorch and JAX** (`13.11×` / `11.62×` Pairformer, `8.58×` / `9.90×` Diffusion, `9.64×` / `8.47×` ESMC, `33.2` / `43.4 ms` MPNN), and **Cloud TPU `v5e/v5p/v6e`** is live-certified for JAX (fitting full 48-block AF3 Pairformer up to `L=1024` inside 32 GiB HBM on `v6e-1`).
- **Interactive prototyping on a Mac:** Any **Apple Silicon `M1–M5`** Mac accelerates JAX AF2/design ops via `metaljax` (requires the FBC Metal kernel ABI and Python `3.12+`; `M5 Max` certified) and supports standalone zero-`metaljax` native PyTorch MPS (`AFM_MPS_EXPERIMENTAL=1`, Python `3.10+`, PyTorch `>= 2.6`) for `MPNN`, `TriMul`, `ESMC`, `Flash-IPA`, and `TriAttn`.
- **B200 / GB200 (`sm_100a`) nodes:** Run unmodified PyTorch/JAX on `sm_100a` for now — native `sm_100a` support is planned.

---

## Related Docs

- [README](../README.md) — Quickstart and headline results
- [Benchmarks & Fidelity](BENCHMARKS_AND_FIDELITY.md) — Live timings, VRAM profiles, accuracy, and kernel hygiene
- [Advanced Usage](ADVANCED_USAGE.md) — Install extras, environment variables, caching, serving, and troubleshooting
- [Pipeline Integration Guide](PIPELINE_INTEGRATION_GUIDE.md) — Direct Tier-1 APIs vs zero-patch Tier-2 module acceleration
