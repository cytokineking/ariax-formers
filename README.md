![ariax-formers](docs/assets/hero.png)

# `ariax-formers`

**Drop-in native GPU, Cloud TPU, and Apple Silicon acceleration for PyTorch and JAX biomolecular models — structure prediction, generative design, and differentiable backpropagation (`F+B`), with zero repository forks.**

[![License: AriaxBio-SAL-1.1](https://img.shields.io/badge/License-LicenseRef--AriaxBio--SAL--1.1-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Frameworks: PyTorch & JAX](https://img.shields.io/badge/frameworks-PyTorch%20%7C%20JAX-orange.svg)](docs/ADVANCED_USAGE.md)
[![Backends: CUDA | Cloud TPU | Apple Metal](https://img.shields.io/badge/backends-CUDA%20%7C%20Cloud%20TPU%20%7C%20Apple%20Metal-green.svg)](docs/HARDWARE_MATRIX.md)

---

## Quickstart

Install into your existing PyTorch or JAX environment and activate once:

```bash
pip install ariax-formers
ariax-formers activate
```

That's it. Run your existing tools — `boltz predict`, `protenix`, `colabfold_batch`, `esmfold`, `ProteinMPNN`, or your own Python scripts — **completely unmodified**.

Need to bypass or turn it off?

```bash
AFM_DISABLE=1 boltz predict input.yaml   # bypass for a single run
ariax-formers deactivate                 # remove hook from your environment
```

> Prefer installing or compiling from source (outside PyPI), wrapping a single command (`ariax-accel`), or using custom PyTorch `convert()`? See [Advanced Usage](docs/ADVANCED_USAGE.md#installing-and-compiling-from-source-outside-pypi) and the [Pipeline Integration Guide](docs/PIPELINE_INTEGRATION_GUIDE.md).

---

## Why `ariax-formers`?

Most biomolecular speedup efforts force a painful trade-off: rewrite your entire stack into a monolithic C++/CUDA executable, maintain fragile forks of every upstream model, or rely on closed optimization results whose headline kernels were never released. `ariax-formers` gives protein designers bare-metal speed directly inside Python:

- **Stay in PyTorch & JAX — no C++ rewrites, no fork lock-in:** Keep your Python binder-design loops, custom biophysical losses, LoRA adapters, and fine-tuned checkpoints. Rather than rewriting pipelines from scratch, a few dozen lines of Python integration can match or outperform standalone C++/CUDA rewrites — for example, adding just `84` lines of Python to `Protein-Hunter` beats a `~6.7 MB` C++/CUDA rewrite across a 90-fold campaign (`174.5 s` vs `182.7 s` `--exact`, sub-2s/cycle) while using `25%` less VRAM ([Protein-Hunter Case Study](docs/CASE_STUDY_PROTEIN-HUNTER.md)).
- **Full differentiable gradients (`F+B`), not inference-only:** Native memory-efficient backward passes run directly inside PyTorch and JAX autograd to power binder hallucination and gradient-guided design (`BindCraft2`, `ColabDesign`, `Boltz-2`, `Protenix`, `ESMFold2`, `ESM2/ESMC`, `Flash-IPA`, `Sparse Edge-Attn/Reduce`) — unblocking full-length `Boltz-2` `L=384` backprop where stock PyTorch OOMs on 96 GB.
- **Open, auditable kernels across the whole protein design stack:** One shared engine accelerates Evoformer, Pairformer (`C_z = 64..512`), MSAModule, DiffusionTransformer, AtomWindowAttn, ProteinMPNN/SolubleMPNN/LigandMPNN, Flash-IPA, Sparse kNN/Edge-Attention, and ESMC/ESM2/ESM3 — full inspectable source code with exact `BF16 → FP32` accumulation and IEEE-FP32 3D geometry by default.
- **One library across NVIDIA CUDA, Cloud TPU, and Apple Silicon:** Certified on Blackwell (`RTX 5090`, `RTX PRO 6000`), Hopper (`H100`/`H200`), Ampere (`A100`), Google Cloud TPU (`v5e`/`v5p`/`v6e`), and Apple Silicon (`M1–M5` JAX Metal + native PyTorch MPS), with automatic fail-open on unsupported hardware.

---

## Benchmarks at a Glance

![ariax-formers live speedups across models](docs/assets/speedups_overview.png)

![Protein-Hunter 90-fold campaign bakeoff](docs/assets/protein_hunter_campaign.png)

### Headline Results

Every measurement below runs on live silicon in default exact precision (`BF16 × BF16 → FP32`, IEEE-FP32 3D geometry). Full tables, memory profiles, and methodology live in [Benchmarks & Fidelity](docs/BENCHMARKS_AND_FIDELITY.md) and the [Protein-Hunter Case Study](docs/CASE_STUDY_PROTEIN-HUNTER.md).

| Model / Task | Hardware | Speedup / Memory | Accuracy |
| :--- | :--- | :--- | :--- |
| **`Boltz-2` (`64×C128`, `L=256 / 384`)** | RTX 5090 / A100 | **`6.8–8.5×`** F · unblocks `L=384` `F+B` (`5.2 GiB` vs 96 GB OOM) · **`1.81×` F / `1.34×` `F+B`** vs C++/CUDA on A100 | `0.04–0.11 Å` e2e RMSD · `det = 0.0` |
| **`Protenix v2.0.0` & `OpenFold3 0.5.1`** | Blackwell (`sm_120a`) | **`3.91×`** Protenix warm fold (`5.17 s`) · **`9.45×`** OpenFold3 `48×C128` (`81.7 ms`) | `cos >= 0.9987` · `0` reverts |
| **`AF2` / `BindCraft2` / `ColabDesign`** | RTX 5090 (JAX) | **`6.61×`** AF2 e2e · **`19.2–26.4×`** BindCraft2 `F+B` · **`12.2×`** JAX binder loop | `0.41–0.61 Å` Cα RMSD |
| **`ProteinMPNN` / `SolubleMPNN`** | RTX 5090 / H100 / M5 Max | **`5.6–8.4×`** PyTorch (`29.5 ms`) · **`65–156×`** JAX FFI · **`90.8×`** M5 Max MPS | **`1.0000`** token agreement |
| **`ESMFold2-Fast`, `HF ESMFold`, `ESMC/ESM3/ESM2`** | Blackwell (`sm_120a`) | **`1.85×`** ESMFold2 (`-11.8 GiB` staged) · **`3.26×`** HF ESMFold · **`3.95×`** ESMC `F+B` | `0.01–0.14 Å` RMSD · `cos >= 0.9997` |
| **`AtomWindowAttn`, `Diffusion`, `Flash-IPA`, `Sparse kNN`** | 5090 / H100 / A100 | **`23.8×`** AtomWindow `F+B` · **`7.7×`** Diff `F+B` · **`4.0–22.2×`** H100 IPA `F+B` (`17.1×` less VRAM) · **`10.3×`** Edge-Attn | FP32 IPA `rel_l2 <= 2.3e-6` |
| **AlphaFold 3 48-blk Pairformer & Diffusion** | Cloud TPU `v6e-1` (32 GiB) | **`2.9–4.1×`** `F+B` up to **`L=1024`** (`-19.5 GiB` HBM) · **`0.59–3.30 s`** 200-step Diff | `z / dz cos >= 0.998` |
| **JAX Metal & Native PyTorch MPS** | Apple `M5 Max` (128 GB) | **`27.1×`** F / **`10.0×`** `F+B` TriAttn (`L=384`) · **`2.6–3.0×`** MPS ESMC / TriMul | `cos >= 0.99999` · FP32 IPA |

---

## How It Works

`ariax-formers` accelerates unmodified biomolecular code in three lightweight layers — with zero eager framework imports and zero silent behavior changes:

1. **Lazy environment hook (`ariax-formers activate`):** Installs a tiny stdlib `.pth` import hook in your active virtualenv. It never imports PyTorch, JAX, or GPU drivers at startup and stays completely dormant until your process actually imports a supported biomolecular model.
2. **Safe module-boundary dispatch & automatic fail-open:** Once a supported model is imported, `ariax-formers` intercepts only compute-heavy neural-network modules (Evoformer, Pairformer, MSAModule, DiffusionTransformer, AtomWindowAttn, MPNN, Flash-IPA, Sparse kNN, ESMC/ESM2/ESM3) — never CLI parsing, configs, or outer design loops. Weights are packed once into aligned device slabs and cached across calls; before every forward or `F+B` pass, compatibility checks verify tensor shapes, dtypes, masks, and hardware support, transparently **failing open** to stock PyTorch or JAX for anything outside the native envelope (such as arbitrary 2D hole masks or unsupported chips).
3. **One shared native engine across frameworks and accelerators:** On NVIDIA GPUs, both PyTorch and JAX call into a single framework-agnostic CUDA core via thin C-ABI bridges (no duplicate cubins, CUDA Graph safe, with VRAM-budgeted autograd tapes for `F+B`). On Google Cloud TPU and Apple Silicon, the exact same activation layer routes to pure-JAX Pallas Mosaic or native Metal / PyTorch MPS kernels.

> Prefer explicit control in your own repository? Skip the hook and call `ariax_formers.torch.convert(model, verify=True)` or direct kernel ops — see the [Pipeline Integration Guide](docs/PIPELINE_INTEGRATION_GUIDE.md) and [Architecture](docs/ARCHITECTURE.md).

---

## Hardware Support

Unsupported hardware or model shapes automatically fail open to stock PyTorch or JAX. See [Hardware Matrix](docs/HARDWARE_MATRIX.md) for per-model coverage.

| Hardware | Chips / Architectures | JAX | PyTorch | Status |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Blackwell (Workstation)** | `sm_120a` (`RTX 5090`, `RTX PRO 6000`) | Full AF2, AF3, MPNN FFI | Full Pairformer, Diff, Atom, PLMs, MPNN, IPA, Sparse | **Certified** |
| **NVIDIA Hopper** | `sm_90a` (`H100`, `H200`) | Full AF2 & AF3 trunks | Pairformer (`F`/`F+B`), Diff, ESMC, MPNN, IPA, Sparse | **Certified** |
| **NVIDIA Ampere (Datacenter)** | `sm_80` (`A100`) | Full AF2 & AF3 trunks | Pairformer (`F`/`F+B`), Diff, Atom, ESMC, MPNN, IPA, Sparse | **Certified** |
| **NVIDIA Ada / Ampere (Workstation)** | `sm_89` (`L40S`/`4090`), `sm_86` (`3090`/`A6000`) | Full AF2 & AF3 trunks | Pairformer, Diff, MPNN, IPA, Sparse | **JAX Certified · PyTorch Preview** |
| **NVIDIA Blackwell (Datacenter)** | `sm_100a` (`B200`, `GB200`) | Planned | Planned | **Planned** |
| **Apple Silicon Metal** | `M1–M5` (`macOS arm64`) | AF2 ops + FP32 IPA (`metaljax`) | Native MPS ops (`MPNN`, `TriMul`, `ESMC`, `IPA`, `TriAttn`) | **Certified on `M5 Max`** |
| **Google Cloud TPU** | `v5e`, `v5p`, `v6e` (Pallas Mosaic) | AF2 + full AF3 stack (`L <= 1024`) | Graceful fail-open | **Certified** |
| **CPU / Other GPUs** | `x86_64` / `arm64` | Unmodified JAX | Unmodified PyTorch | **Graceful fail-open** |

---

## Documentation

| Document | What's Inside |
| :--- | :--- |
| [Advanced Usage](docs/ADVANCED_USAGE.md) | Source builds (outside PyPI), framework extras, `ariax-accel`, Python APIs, precision modes, slab caching, `serve`, TPU/Metal setup & troubleshooting |
| [Pipeline Integration Guide](docs/PIPELINE_INTEGRATION_GUIDE.md) | 2-tier architecture, `convert()` & direct kernel recipes, why-didn't-it-accelerate guide, and **AI coding agent playbook** |
| [Kernel API Reference](docs/KERNEL_API_REFERENCE.md) | Signature-verified PyTorch & JAX kernel catalog (`convert()`, Pairformer/MSA/Diffusion/All-Atom, PLMs, MPNN, Flash-IPA, Sparse kNN, `af2`, CUDA Graphs, plugins) |
| [Benchmarks & Fidelity](docs/BENCHMARKS_AND_FIDELITY.md) | Complete live timings, VRAM profiles, RMSD/gradient accuracy, kernel hygiene, and honest scope limits |
| [Protein-Hunter Case Study](docs/CASE_STUDY_PROTEIN-HUNTER.md) | `+84` LOC Python vs. `~6.7 MB` C++/CUDA rewrite on RTX 5090 (`10×8`) and A100 80 GB |
| [Hardware Matrix](docs/HARDWARE_MATRIX.md) | Full chip-by-model support matrix, precision capabilities, and multi-arch binary packaging |
| [Architecture](docs/ARCHITECTURE.md) | Shared C-ABI v3 CUDA core, DSO split, JAX AF2 direct API & seams, TPU/Metal backends, and CI contracts |

---

## License

`ariax-formers` is licensed under the **Ariax Bio Source-Available License 1.1 (`LicenseRef-AriaxBio-SAL-1.1`)** — see [LICENSE](LICENSE). Academic research, non-commercial use, and internal commercial R&D are free, and Ariax Bio makes no claim on any outputs you generate (sequences, structures, scores, or molecules). Hosted commercial services or third-party product bundling require a separate license (`licensing@ariax.bio`). Third-party notices live in [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md), and AI agent/provider policy lives in [AGENTS.md](AGENTS.md).
