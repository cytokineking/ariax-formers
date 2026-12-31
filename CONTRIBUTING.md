# Contributing to `ariax-formers`

Thanks for your interest in contributing to `ariax-formers`! We welcome contributions of every size — bug reports, compatibility reports for new biomolecular models, documentation improvements, unit tests, plugin fixes, and new or faster CUDA, Cloud TPU (Pallas Mosaic), and Apple Silicon Metal kernels.

The guidelines below are here to **help us review and merge your PR quickly**, not to put up unnecessary red tape. Please make sure you can test your changes on the target hardware before opening a PR — if you're unsure about architecture or scope first, feel free to open a GitHub Issue to discuss before coding.

---

## Where Contributions Fit Best

`ariax-formers` is intentionally organized around two clean boundaries (see [Architecture](docs/ARCHITECTURE.md) and the [Pipeline Integration Guide](docs/PIPELINE_INTEGRATION_GUIDE.md)):

- **Layer 1 — Native Kernels & Stacks (`csrc/`, `python/ariax_formers/{torch,jax,tpu,metal}/`):** Shared C-ABI CUDA kernels, Pallas Mosaic TPU kernels, Metal/MPS shaders, autograd/VJP passes, CUDA Graph runners, and `afm_torch.convert()`.
- **Layer 2 — Safe Module-Boundary Plugins (`python/ariax_formers/plugins/`):** Thin adapters that attach to compute-heavy neural-network modules (`Pairformer`, `Evoformer`, `MSAModule`, `DiffusionTransformer`, `AtomWindowAttn`, `MPNN`, `Flash-IPA`, `ESMC/ESM2/ESM3`, etc.) and fail open cleanly on anything unsupported.

We generally avoid **Layer 3 application/pipeline hijacking** (monkey-patching CLI parsers, YAML loaders, file I/O, or outer design loops), since upstream pipelines evolve quickly and those patches tend to be brittle. If you want to speed up a specific pipeline's outer loop, the best path is usually a tiny opt-in integration in that pipeline repo using our Layer-1/2 APIs (see [Pipeline Integration Guide](docs/PIPELINE_INTEGRATION_GUIDE.md)).

> **Tip for big changes:** Before investing in a large new kernel, new architecture (e.g., `sm_100a`), or major refactor, opening a short GitHub Issue first helps make sure the approach aligns with existing ABI and dispatch plans.

---

## Local Development Setup

Python **3.12** is recommended for local development (matching JAX Metal and CI packaging checks). The `dev` extra installs `pytest`, `ruff`, and `dm-haiku`; note that `tests/upstream_contracts/` imports PyTorch directly (`tests/upstream_contracts/registry.py`), and packaging checks rely on `setuptools>=77.0.3` and `wheel` (`build` and `twine` are recommended when testing release archives).

```bash
git clone https://github.com/cytokineking/ariax-formers.git
cd ariax-formers

# Install editable with dev tools plus active-environment build & packaging utilities
pip install -e ".[dev]" build twine "setuptools>=77.0.3" wheel

# Install CPU PyTorch if not already present (required by tests/upstream_contracts/)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Useful local checks (all run on CPU — no GPU required):

```bash
# Fast hygiene check: verifies zero eager torch/jax/numpy imports & clean fail-open
pytest -q tests/test_cross_backend_hygiene.py

# Upstream compatibility contracts (same suite PR CI runs; requires CPU torch)
pytest -q tests/upstream_contracts/

# Packaging, sdist/wheel, and PyPI metadata check
pytest -q tests/test_rel_packaging_cpu.py

# Targeted CPU test for a specific subsystem (example)
pytest -q tests/test_core_regressions_cpu.py

# Linting
ruff check python tests tools
```

If you're working on NVIDIA CUDA, Cloud TPU, or Apple Silicon code, `ariax-formers doctor` is the quickest way to verify your local compiler and runtime setup.

---

## Core Design Principles to Keep in Mind

Keeping these invariants intact prevents most subtle regressions across frameworks and hardware:

1. **Zero eager heavy imports at startup:** `import ariax_formers` and the `.pth` autoload hook should stay fast and stdlib-only — never eagerly importing `torch`, `jax`, `numpy`, or probing GPUs/TPUs/Metal at import time.
2. **Fail open by default:** If a call has an unsupported shape, dtype, non-separable 2D mask, training/grad mode, or unsupported accelerator, fall back transparently to unmodified PyTorch or JAX rather than crashing or returning inaccurate numbers.
3. **Exact precision by default:** Default execution (`AFM_PRECISION=exact`) uses `BF16 × BF16 → FP32` accumulation and strict IEEE-FP32 for 3D geometry (`IPA`, `LayerNorm`, `StructureModule`). Lower-precision modes (`FP8`, `MXFP8`, `TF32`) should always be strictly opt-in (`AFM_PRECISION=fast`, `AFM_SM_TF32=1`).
4. **Architecture & ABI cleanliness:** Keep `csrc/core/` framework-agnostic (no PyTorch or JAX headers), and make sure newer architecture features (`sm_90a` WGMMA/TMA, `sm_120a` MXFP8) stay properly guarded so `sm_80` / `sm_86` / `sm_89` builds remain clean.

---

## Helpful Testing & Evidence Guidelines for PR Reviews

Because biomolecular models are sensitive to subtle numerical drift (and kernel bugs often hide behind small toy shapes), sharing concrete test results in your PR description makes review dramatically faster. These are **practical targets to guide verification**, not rigid rules — just share what you were able to run and note any gaps. Submitting a doc fix, typo, or small Python bugfix? Just run the relevant CPU checks above and skip the parity/benchmark tables in the PR template.

### 1. Mathematical Parity (for Kernel & Plugin Changes)

Whenever possible, compare directly against unmodified upstream PyTorch or JAX (`AFM_DISABLE=1`) rather than mocks alone:

- **Shapes & masks:** Including both **non-power-of-two edge shapes** (e.g., `L=37` or `L=131`) and **realistic biomolecular sizes** (`L=256`, `384+`) with active mask zeros catches tiling, tail-lane, and padding bugs early.
- **Suggested parity targets:**
  - *Exact `BF16 → FP32` forward:* cosine similarity `>= 0.999` (sharing `cos`, `rel_l2`, and `max_abs` is super helpful), zero NaN/Inf; for full-model structure checks, `<= 0.15 Å` Cα/all-atom RMSD (or `1.0000` token agreement for discrete models like MPNN).
  - *Strict `FP32` 3D geometry (`IPA`, `StructureModule`, `LayerNorm`):* `rel_l2 <= 1e-5` (ideally `<= 3e-6`).
  - *Differentiable (`F+B`) kernels:* check both activation gradients (`ds`, `dz`, `dm`, `dx`) and parameter gradients (`dw`, `db`) where supported (`cos >= 0.998`, zero gradients on masked positions), including frozen-weight (`argnums=0` / `requires_grad=False`) design paths if applicable.
  - *Determinism:* note whether back-to-back runs are bit-exact (`det_max_abs == 0.0`) or use non-deterministic atomics.
  - *Opt-in `fast` (`FP8` / `MXFP8`):* testing on real model weights (not only random Gaussian tensors) helps surface outlier-channel sensitivity.

### 2. Real-World Speed & Memory Impact (for Performance PRs)

Kernel optimizations carry ongoing maintenance cost, so real-world numbers help everyone weigh the tradeoff:

- **Environment & repro:** Name the hardware (e.g., `RTX 5090`, `H100 SXM`, `A100 80 GB`, `TPU v6e-1`, `Apple M5 Max`), OS/CUDA/PyTorch/JAX versions, and include the command used to benchmark (after warmup, median of `>= 20` iterations for microbenchmarks).
- **Op + end-to-end view:** Showing both the isolated op/stack latency (`ms`) and—when feasible—the end-to-end speedup and peak VRAM/HBM (`AFM_DISABLE=1` vs. PR) on a real model or pipeline makes the real-world win immediately clear.
- **Signal over noise:** Aim for changes that deliver a clear wall-clock speedup or meaningful memory reduction (unlocking larger `L` or batch sizes), rather than small micro-tweaks within measurement noise that add heavy PTX/C++ complexity.

### 3. Systems & Upstream Compatibility Checks

When relevant to your change, quick sanity checks on the items below catch the most common real-world surprises:

- **CUDA Graphs / XLA Command Buffers:** Capture + replay across multiple steps with varying inputs, plus a quick variable-length loop to confirm VRAM doesn't climb across cycles.
- **JAX FFI without command-buffer traits:** Verify registration falls back cleanly to standard (non-`_cmd`) FFI targets on older `jaxlib` runtimes (e.g., `0.5.3`) that lack `COMMAND_BUFFER_COMPATIBLE` custom-call traits.
- **Source-checkout vs. installed-wheel `_csrc/` discovery:** When changing native builds or `csrc/` layout, install the built wheel into a clean virtualenv outside the checkout with `PYTHONPATH` unset and confirm bundled `_csrc/` assets (including `csrc/metal_core/` and `csrc/jax_metal_ffi/`) are discoverable via `core.paths.find_csrc_root()`.
- **PyTorch MPS dispatch & fail-open guards:** Confirm eligible plugins record positive backend-specific `mps_kernel_hits` (not just aggregate `native_hits`) or fail loudly under strict mode, and verify unsupported inputs (training/grad in structural conversion, extra attention bias, reference slabs on MPS) decline or raise as specified.
- **Selected MPS autograd & W8A16 restrictions:** For MPS backward operators (`triattn_bwd`, `single_apb_bwd`, `pair_swiglu_bwd`, `trimul_bwd`, `ipa_bwd_v2`, `edge_attn_bwd`, `edge_reduce_bwd`), verify gradient parity and zero-atomic determinism; for W8A16, verify the dual opt-in (`AFM_PRECISION=fast` + `AFM_W8=esmc|diff|all`) and rejection under `training=True` or `requires_grad=True`.
- **Upstream package smoke test:** For plugin or `convert()` PRs, running against the real upstream package (covering `eval()` vs. `train()`, `no_grad()` vs. `inference_mode()` vs. autograd, and `AFM_VERIFY=1`) catches subtle API quirks that synthetic dummy modules miss.
- **Focused PRs:** Keeping one logical change per PR (e.g., separating a kernel fix from unrelated docs or formatting changes) makes diffs much easier to review.

---

## Licensing & AI Coding Tools

- Contributions are governed by Section 4 of [LICENSE](LICENSE) (`LicenseRef-AriaxBio-SAL-1.2`): you retain copyright ownership of your contribution, confirm you have authority to submit it (with any third-party material clearly identified), and grant Ariax Bio the Section 4 license to use, distribute, and relicense it.
- Please include the SPDX license identifier at the top of new source files (you may optionally add your own copyright line above it):
  ```python
  # SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
  ```
- If you used AI coding tools while preparing your PR, please note which tool/model you used in the PR description, confirm your workflow complies with [AGENTS.md](AGENTS.md), and make sure you've personally reviewed and tested every change you submit.
