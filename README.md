![ariax-formers](docs/assets/hero.png)

# `ariax-formers`

**Drop-in acceleration for protein structure prediction, generative binder design, and protein language models — up to 26× faster, up to 22× less GPU memory, and more numerically accurate than stock PyTorch and JAX.**

Run your existing Evoformer, Pairformer, Diffusion, ESM, and ProteinMPNN pipelines unmodified across NVIDIA GPUs, Google Cloud TPUs, and Apple Silicon Macs — with zero code changes and no model forks.

[![License: AriaxBio-SAL-1.2](https://img.shields.io/badge/License-LicenseRef--AriaxBio--SAL--1.2-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Frameworks: PyTorch & JAX](https://img.shields.io/badge/frameworks-PyTorch%20%7C%20JAX-orange.svg)](docs/ADVANCED_USAGE.md)
[![Backends: CUDA | Cloud TPU | Apple Metal](https://img.shields.io/badge/backends-CUDA%20%7C%20Cloud%20TPU%20%7C%20Apple%20Metal-green.svg)](docs/HARDWARE_MATRIX.md)

## Quickstart

Install into your existing PyTorch or JAX environment and activate once:

```bash
pip install ariax-formers
ariax-formers activate
```

Run your workflows as usual (`boltz predict`, `protenix`, `colabfold_batch`, `esmfold`, `ProteinMPNN`, or custom design scripts). `ariax-formers` accelerates **22 biomolecular model integrations** automatically and fails open cleanly to stock PyTorch or JAX whenever an operation or chip falls outside native coverage.

Useful commands:

```bash
ariax-formers doctor                     # inspect detected GPUs, TPUs, or Apple Silicon
AFM_DISABLE=1 boltz predict input.yaml   # bypass acceleration for a single run
ariax-formers deactivate                 # remove the activation hook cleanly
```

> Need source builds, single-command wrapping (`ariax-accel`), or explicit `convert()`? See [Advanced Usage](docs/ADVANCED_USAGE.md#installing-and-compiling-from-source-outside-pypi) and the [Pipeline Integration Guide](docs/PIPELINE_INTEGRATION_GUIDE.md).

## Why `ariax-formers`?

- **Faster folding and gradient-guided design — without leaving Python:** Up to **26× faster** AlphaFold 2 and BindCraft2 design, **7–9× faster** Boltz-2 and OpenFold3 Pairformers, and **5–90× faster** ProteinMPNN — while keeping your custom losses, checkpoints, and Python design loops intact. In our [Protein-Hunter case study](docs/CASE_STUDY_PROTEIN-HUNTER.md), an 84-line Python integration runs **2.4× faster** than identical stock Python and matches a 6.7 MB C++/CUDA rewrite's design loop in **25% less VRAM**.
- **Fit much bigger complexes in memory:** Up to **22× less VRAM** on differentiable Pairformer backpropagation — letting you backpropagate through 384-residue Boltz-2 complexes where stock PyTorch runs out of memory on a 96 GB GPU, or run 1,024-residue AlphaFold 3 backpropagation on a single 32 GB Cloud TPU.
- **More accurate than stock PyTorch and JAX:** Keeps 3D structure geometry, softmax, and LayerNorm reductions in full FP32 — cutting numerical error up to **4.2×** closer to an FP32 reference across `ESM2-3B`, `AlphaFold 2` (`TurboCraft2`), Cloud TPU, and Apple Silicon while avoiding stock BF16 gradient spikes.
- **One drop-in engine across NVIDIA GPUs, Cloud TPUs, and Apple Silicon:** Works out of the box across **22 biomolecular models** (`Boltz-2`, `Protenix`, `OpenFold3`, `AlphaFold 2/3`, `BindCraft2`, `ESMFold`, `ESM2/ESMC/ESM3`, `ProteinMPNN`, and more), with default-on Apple Silicon PyTorch MPS acceleration and automatic fail-open everywhere else.

## Benchmarks at a Glance

![ariax-formers live speedups and FP32 fidelity across models](docs/assets/speedups_overview.png)

![Protein-Hunter 90-fold campaign and A100 Boltz-2 bakeoff](docs/assets/protein_hunter_campaign.png)

All results use default exact precision (`BF16 × BF16 → FP32` with IEEE-FP32 3D geometry). Full tables, accuracy benchmarks, and test configs live in [Benchmarks & Fidelity](docs/BENCHMARKS_AND_FIDELITY.md).

| Model / Workflow | Hardware | Speedup & Memory | Accuracy vs. Stock / FP32 |
| :--- | :--- | :--- | :--- |
| **`AlphaFold 2` / `BindCraft2` / `ColabDesign`** | RTX 5090 / PRO 6000 | **Up to 26× faster** design · **6.6×** AF2 folding | `0.4–0.6 Å` RMSD · cuts max gradient spike **8×** (`TurboCraft2`) |
| **`Boltz-2`** (Pairformer & folding) | RTX PRO 6000 / A100 | **Up to 8.5× faster** · **up to 22× less VRAM** on backprop | `0.04–0.11 Å` RMSD · unblocks 96 GB GPU OOM |
| **`OpenFold3` & `Protenix v2`** | RTX PRO 6000 | **9.5× faster** OpenFold3 · **3.9× faster** Protenix folding | `> 0.998` cosine similarity |
| **`ProteinMPNN` / `SolubleMPNN`** | RTX 5090 / H100 / M5 Max | **5–8×** PyTorch · **90×** Mac MPS · **65–156×** JAX | **100%** greedy token agreement |
| **`ESMFold2`, `HF ESMFold`, `ESMC` / `ESM2`** | RTX PRO 6000 / 5090 | **Up to 4× faster** (`~12 GiB` less staged `ESMFold2` VRAM) | `0.01–0.14 Å` RMSD · **2.5–4.2× lower** `ESM2-3B` gradient error |
| **`Flash-IPA`, `Diffusion`, `AtomWindow`, `Sparse kNN`** | RTX 5090 / H100 / A100 | **Up to 24× faster** (`17×` less VRAM on `Flash-IPA`) | Exact IEEE-FP32 3D geometry |
| **`AlphaFold 3`** (Pairformer & Diffusion) | Cloud TPU `v6e-1` (32 GB) | **3–4× faster** backprop · fits `L=1024` in **~21 GiB** | `>= 0.995` cosine similarity · beats XLA accuracy on SwiGLU |
| **Mac Folding & Sequence Design** | Apple `M5 Max` | **Up to 27× faster** JAX `TriAttn` · **90×** MPS MPNN | **1.4× lower** triangular error than stock JAX Metal |

## How It Works

1. **Zero startup overhead:** `ariax-formers activate` installs a lightweight lazy hook that stays dormant until a supported model is imported — it never eagerly loads PyTorch, JAX, or GPU drivers.
2. **Safe module-level acceleration:** Supported Evoformer, Pairformer, MSA, Diffusion, PLM, IPA, and MPNN modules route to native kernels with weights packed once on device. Any unsupported shape, mask, or device fails open cleanly to stock PyTorch or JAX.
3. **One shared engine across frameworks:** PyTorch and JAX share a single native GPU core (CUDA Graph safe, with VRAM-budgeted backpropagation), while Cloud TPU and Apple Silicon route through native Pallas Mosaic and Metal / PyTorch MPS kernels.

## Hardware Support

Unsupported hardware or shapes fail open cleanly to unmodified PyTorch or JAX. See the [Hardware Matrix](docs/HARDWARE_MATRIX.md) for per-model coverage and exact driver versions.

| Platform | Chips | PyTorch & JAX Support | Status |
| :--- | :--- | :--- | :--- |
| **NVIDIA Blackwell (Workstation)** | `RTX 5090`, `RTX PRO 6000` (`sm_120a`) | Full PyTorch & JAX folding, design, PLMs, MPNN, IPA | **Certified** |
| **NVIDIA Hopper** | `H100` (`sm_90a`; `H200` target) | Full PyTorch & JAX trunks, Diffusion, PLMs, MPNN, IPA | **Certified (`H100`)** |
| **NVIDIA Ampere (Datacenter)** | `A100` (`sm_80`) | Full PyTorch & JAX trunks, Diffusion, PLMs, MPNN, IPA | **Certified** |
| **NVIDIA Ada / Ampere (Workstation)** | `L40S` / `RTX 4090` (`sm_89`), `3090` / `A6000` (`sm_86`) | Full JAX trunks · PyTorch trunks, MPNN, IPA, Sparse | **JAX Certified · PyTorch Preview** |
| **NVIDIA Blackwell (Datacenter)** | `B200`, `GB200` (`sm_100a`) | — | **Planned** |
| **Google Cloud TPU** | `v6e` (`v5e` / `v5p` targets) | Full JAX AF2 & AF3 stack (`L <= 1024`) · scoped XLA PyTorch | **Certified (`v6e-1`)** |
| **Apple Silicon** | `M1–M5` (`macOS 14+ arm64`) | Default-on PyTorch MPS (17 plugins) · JAX Metal (`metaljax`) | **Measured (`M5 Max`)** |
| **CPU / Other GPUs** | `x86_64` / `arm64` | Unmodified PyTorch & JAX | **Fail-open** |

**Requirements at a glance:** Python `3.10–3.13`, PyTorch `>= 2.6` and/or JAX `>= 0.5.0` · **Linux CUDA** `12.8+` or `13.x` (WSL2 on Windows) · **Cloud TPU** Python `>= 3.11` & `jax[tpu] >= 0.8.0` (no C++ build) · **macOS 14+** Apple Silicon with Xcode Command Line Tools (`ariax-formers doctor` verifies your setup).

## Documentation

| Document | What's Inside |
| :--- | :--- |
| [Advanced Usage](docs/ADVANCED_USAGE.md) | Source builds, framework extras, `ariax-accel`, Python APIs, precision modes, caching, and troubleshooting |
| [Pipeline Integration Guide](docs/PIPELINE_INTEGRATION_GUIDE.md) | Direct kernel & `convert()` recipes, troubleshooting why a script didn't accelerate, and AI agent guide |
| [Kernel API Reference](docs/KERNEL_API_REFERENCE.md) | Complete PyTorch & JAX kernel signatures, flags, shapes, and runnable snippets |
| [Benchmarks & Fidelity](docs/BENCHMARKS_AND_FIDELITY.md) | FP32 accuracy results and full benchmark tables across GPUs, Cloud TPUs, and Macs |
| [Protein-Hunter Case Study](docs/CASE_STUDY_PROTEIN-HUNTER.md) | How 84 lines of Python match a 6.7 MB C++/CUDA rewrite in 25% less VRAM |
| [Hardware Matrix](docs/HARDWARE_MATRIX.md) | Chip-by-model support matrix, OS/driver requirements, and packaging details |
| [Architecture](docs/ARCHITECTURE.md) | Shared native CUDA core, C-ABI contracts, Cloud TPU & Apple Metal backends, and contract testing |
| [CHANGELOG.md](CHANGELOG.md) | Release notes for `v1.1.3`, `v1.1.2`, `v1.1.1`, `v1.1.0`, and `v1.0.0` |

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

`ariax-formers` is licensed under the **Ariax Bio Source-Available License 1.2 (`LicenseRef-AriaxBio-SAL-1.2`)** — see [LICENSE](LICENSE). Academic, non-commercial, and qualifying internal commercial research are permitted, and Ariax Bio makes no claim on your generated Outputs (sequences, structures, scores, or molecules). Execution Services and restricted Commercial Offerings require separate authorization (`licensing@ariax.bio`). See [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md) for third-party notices, [AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md) for AI provider policy, and [docs/AI_POLICY_RATIONALE.md](docs/AI_POLICY_RATIONALE.md) for policy background.
