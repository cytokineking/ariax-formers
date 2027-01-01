# Advanced Usage & Multi-Backend Setup

> **Most users only need two commands:** `pip install ariax-formers` and `ariax-formers activate` (turn it off anytime with `ariax-formers deactivate` or `AFM_DISABLE=1`). Use this guide for source builds, framework extras, single-command wrapping, Python APIs, precision/memory tuning, caching, resident serving, or TPU/Mac setup.

---

## Installing and Compiling from Source (Outside PyPI)

Install from source when working on offline HPC clusters, testing unreleased commits, or precompiling native CUDA or Apple Metal libraries locally.

### 1. Clone and Install

```bash
git clone https://github.com/cytokineking/ariax-formers.git
cd ariax-formers

pip install .                              # standard install (or: uv pip install .)
pip install -e .                           # editable install for development

# Offline / air-gapped cluster (requires setuptools>=77.0.3, wheel, numpy>=1.24)
pip install --no-build-isolation --no-deps .
```

### 2. Prebuild Native NVIDIA CUDA Libraries

On Linux NVIDIA hosts, `ariax-formers` compiles and caches native CUDA libraries automatically on first run (`~60–95 s`). To prebuild during container or cluster setup:

```bash
ariax-formers prebuild                     # auto-detect active GPU
ariax-formers prebuild --arch sm90a        # cross-compile (sm80 | sm86 | sm89 | sm90a | sm120a)
```

**CUDA build prerequisites (Linux `x86_64` / `aarch64`; use WSL2 on Windows):**
- **CUDA Toolkit (`nvcc` 12.8+ or 13.x recommended)** matching your PyTorch/JAX CUDA major (`cu12` with driver `>= 570`, or `cu13` with driver `>= 580`). Minimums: `sm_120a` CUDA `12.8+`; `sm_90a` CUDA `12.5+` (driver `>= 555`); `sm_80/86/89` CUDA `12.4+` (driver `>= 550`). Install via NVIDIA's toolkit, `conda install -c conda-forge "cuda-nvcc>=12.8" cuda-cudart-dev libcublas-dev`, or `pip install nvidia-cuda-nvcc-cu12` (`-cu13` for CUDA 13; avoid Ubuntu's older `apt` CUDA 12.0).
- **Host C++20 compiler (`g++ 11+`)** and **`python3-dev`** headers.

### 3. Build Native Apple Silicon Metal MPS Kernels

On Apple Silicon Macs (`M1–M5`, `macOS 14+ arm64`, `macOS 15+` recommended), native PyTorch MPS kernels compile on first use and are **enabled by default** under `AFM_BACKEND=auto` with zero `metaljax` dependency:

```bash
xcode-select --install                     # provides clang++ (Metal 3.1 runtime compilation works out of the box)
ariax-formers activate
python your_script.py                      # native MPS on by default (opt out: AFM_MPS=0 or AFM_DISABLE=1)
ariax-formers prebuild                     # optional: precompile the local Metal MPS bridge
```

Requires `macOS 14+` (`arm64`), Xcode Command Line Tools (`clang++`), Python `3.10+`, and PyTorch `>= 2.6`. Missing CLT or unsupported ops fail open cleanly to stock PyTorch MPS.

### 4. Build a Local Wheel

```bash
python -m build --wheel                    # universal py3-none-any source wheel (~4.3 MiB)
```

To assemble an optional Linux multi-arch binary CUDA wheel from pre-staged `.so` files, run `python tools/build_wheel.py --libs-dir <path>` (supports `--per-arch-jax-ffi`, `--torch-bridge`, and `--no-stable-abi3`).

---

## 1. Framework Extras & Environment Inspection

`ariax-formers` depends only on `numpy >= 1.24` (Python `>= 3.10`) and never eagerly imports PyTorch, JAX, or GPU drivers at import time.

```bash
# Default install into an existing PyTorch or JAX environment
pip install ariax-formers

# Optional framework & accelerator extras
pip install "ariax-formers[jax-cuda]"          # Linux JAX + CUDA 12 + dm-haiku
pip install "ariax-formers[jax-cuda13]"        # Linux JAX + CUDA 13 + dm-haiku
pip install "ariax-formers[torch]"             # PyTorch >= 2.6
pip install "ariax-formers[jax-cuda,torch]"    # Linux JAX (CUDA 12) + PyTorch sharing one native CUDA core
pip install "ariax-formers[jax-cuda13,torch]"  # Linux JAX (CUDA 13) + PyTorch sharing one native CUDA core
pip install "ariax-formers[jax,torch]"         # Generic jax/jaxlib + PyTorch
pip install "ariax-formers[tpu]"               # Google Cloud TPU (v5e / v5p / v6e)
pip install "ariax-formers[metal]"             # Apple Silicon JAX Metal (macOS arm64, Python 3.12+)
pip install "ariax-formers[all]"               # Alias for [jax,torch]
pip install "ariax-formers[all,dev]"           # [jax,torch] + pytest, ruff, dm-haiku
```

> **Tool dependency note:** `protenix` pins `torch==2.7.1` whereas recent `esm` releases require `torch>=2.11`. Keep them in separate virtualenvs if you use both.

### Inspect Hardware & Prebuild

```bash
ariax-formers doctor                       # inspect GPUs, TPUs, Metal, installed models, and hook status
ariax-formers doctor --json                # machine-readable report
ariax-formers status                       # show active flags and plugins

ariax-formers prebuild                     # precompile for active GPU (or check TPU/Metal readiness)
ariax-formers prebuild --arch sm80         # sm80 (A100) | sm86 | sm89 | sm90a (H100) | sm120a (Blackwell)
ariax-formers prebuild --backend tpu       # verify Cloud TPU readiness (no C++ build)
ariax-formers prebuild --backend metal     # precompile PyTorch MPS bridge or probe JAX Metal readiness
```

Set `AFM_CACHE_DIR` to store compiled binaries on a shared volume, and `AFM_NVCC_JOBS` to override parallel compile workers (auto-scales between `2` and `16` based on CPU and RAM).

---

## 2. Activation Modes

Every activation mode is **idempotent**, **reversible**, and **fails open** on unsupported ops or devices.

### Persistent Environment Hook (`activate` / `deactivate`)

`ariax-formers activate` writes a tiny lazy import hook (`ariax_formers_autoload.pth`) that stays dormant until a supported model package is imported (on macOS `arm64`, it also runs pre-JAX Metal setup when `metaljax` is used).

```bash
ariax-formers activate                                      # active virtualenv (default)
ariax-formers activate --user                               # user site-packages
ariax-formers activate --site-packages /path/to/site-packages
ariax-formers deactivate                                    # remove hook cleanly before uninstalling
```

### Single-Command Launcher (`ariax-accel`)

Accelerate one command without touching `site-packages`:

```bash
ariax-accel colabfold_batch input.fasta out_dir/
ariax-accel --backend cuda --precision exact --verify --verbose python run_design.py
ariax-accel --backend tpu --targets colabdesign,alphafold2 --strict -- python run_af2_tpu.py
ariax-accel --backend tpu --verbose --print-env             # preview environment variables without running
```

### Explicit Python API

```python
import ariax_formers as afm

# Activate all eligible model plugins
afm.activate(backend="auto", precision="exact", strict=False, verbose=True)

# Or target individual ecosystems
afm.patch_target("mpnn")        # ProteinMPNN / SolubleMPNN / LigandMPNN
afm.patch_ipa_models()          # OpenFold / BioEmu / Genie-3 / IgFold / Frame2Seq
afm.patch_sparse_models()       # LigandMPNN features/layers + sparse kNN/edge-attn models
afm.patch_esmc()                # ESMC-300M/600M/6B, ESM3, PEFT LoRA eval-merge
afm.patch_esmfold2()            # Biohub ESMFold2-Fast

# Scoped activation with automatic rollback
with afm.accelerated(backend="auto", precision="exact", verbose=True):
    run_unmodified_pipeline()

afm.deactivate()
```

Dedicated helpers also exist for `patch_alphafold2`, `patch_alphafold3`, `patch_colabfold`, `patch_colabdesign`, `patch_bindcraft2`, `patch_boltz2`, `patch_protenix`, `patch_openfold3`, `patch_boltzgen`, `patch_opendde`, `patch_hf_esmfold`, and `accelerate_hf_esm2(model)`.

### Structural PyTorch Converter (`ariax_formers.torch.convert`)

Use `convert()` on custom or fine-tuned Pairformer, FoldingTrunk, MSAModule, DiffusionTransformer, or BoltzGen models:

```python
import torch
import ariax_formers.torch as afm_torch

model.eval()                                   # MUST be called before inspect_model() / convert()
descriptors = afm_torch.inspect_model(model)   # dry-run inventory
report = afm_torch.convert(
    model,
    mode="auto",                 # "auto" | "exact" | "bf16" | "fast_mxfp8" | "fast_fp8_f16" | "comp_storage" | "inference"
    verify=True,                 # checks numerical parity on first call; auto-reverts on mismatch
    allow_fp8=None,              # None follows AFM_PRECISION=fast; MXFP8/FP8 is strictly opt-in
    vram_tape_budget_gb="auto",  # "auto" | float GiB (e.g. 0.0, 4.0, 10.0) for CUDA F+B VRAM
    strict=False,
    verbose=True,
)
with torch.no_grad():
    out = model(batch)
print(report.summary())
print(afm_torch.conversion_stats(model))       # inspect cuda_kernel_hits / mps_kernel_hits & fallbacks
afm_torch.unconvert(model)                     # restore original PyTorch modules
```

---

## 3. Caching & Resident Model Serving

### Disk Slab Cache (`AFM_SLAB_CACHE_DIR`) & Cache CLI

`AFM_SLAB_CACHE_DIR` sets the directory for explicit `SlabDiskCache` integrations (`ariax_formers.core.slab_disk_cache`, atomic `mmap` files) and `ariax-formers cache` management. Built-in PyTorch plugins like `boltz2` keep packed slabs in an in-process weakref cache rather than writing to `AFM_SLAB_CACHE_DIR` automatically.

```bash
export AFM_SLAB_CACHE_DIR=/fast-nvme/afm_slabs

ariax-formers cache status                     # inspect compiled CUDA/Metal & slab cache sizes
ariax-formers cache clear                      # clear cached build artifacts and packed slabs
```

`ariax-formers cache` manages `cuda_trunk`, `cuda_trunk_planner`, `torch_ext`, `metal_mps`, `jax_metal_ffi`, `metal_archives`, and `obj` under `AFM_CACHE_DIR` (default `~/.cache/ariax_formers`), preserving active build locks (`jax_metal_ffi` locks and `obj/*.o.lock`). Set `AFM_METAL_JAX_FFI_CACHE_DIR` or `AFM_METAL_ARCHIVE_DIR` to override Metal cache paths explicitly so the native writer and CLI share the exact same directory.

### Resident Model Daemon (`ariax-formers serve`)

Keep Python, CUDA context, and loaded checkpoints warm across repeated jobs over a private Unix socket (`0o600`), using only Python's standard library:

```bash
ariax-formers serve --idle-timeout 1800        # start daemon (override path with --socket or AFM_SERVE_SOCKET)
ariax-formers serve --status                   # inspect PID, loaded models, and call count
ariax-formers serve --stop                     # graceful shutdown
```

---

## 4. Environment Variable Reference

### Core Controls

| Variable | Values | Default | What It Does |
| :--- | :--- | :--- | :--- |
| `AFM_BACKEND` | `auto \| cuda \| metal \| tpu \| cpu` | `auto` | Auto-selects CUDA or TPU on Linux and Metal/MPS on Apple Silicon. Set `cpu` to disable accelerator routing. |
| `AFM_PRECISION` | `exact \| fast \| big` | `exact` | `exact`: full BF16→FP32 accuracy everywhere. `fast`: opt-in MXFP8/FP8 on CUDA, or opt-in W8A16 on PyTorch MPS when paired with `AFM_W8`. `big`: memory-compressed CUDA mode on supporting plugins (pass `mode="comp_storage"` in `convert()`). |
| `AFM_VERIFY` | `0 \| 1` | `0` | Enables first-dispatch verification in plugins and numerical parity checks in `convert()` (same as `ariax-accel --verify`). |
| `AFM_DISABLE` | `0 \| 1` | `0` | Bypasses automatic activation, plugins, and `convert()`. Integrations calling direct ops (`pairformer_fwd()`, `pack_pairformer_slab()`) should branch explicitly to their stock reference (`af2.create_runtime(reference=True)` for AF2). |
| `AFM_VERBOSE` | `0 \| 1` | `0` | Prints an activation confirmation banner and an exit summary of native dispatches and declines. |
| `AFM_NO_BANNER` / `AFM_QUIET` | `0 \| 1` | `0` | Suppresses startup banners and cold-compile notices (`AFM_QUIET=1` also hides informational messages). |
| `AFM_BANNER` | `0 \| 1` | `1` (once/process) | Enables (`=1`, default on TTY and log streams without ANSI color) or disables (`=0`) the once-per-process startup banner. |
| `AFM_SLAB_CACHE_DIR` | path | unset | Directory for explicit `SlabDiskCache` integrations and `ariax-formers cache` commands. |

In CI, pass explicit targets with `--strict` (e.g., `ariax-accel --targets boltz2 --strict -- python run.py`) to exit non-zero (`2`) if a target never activates. Strict mode catches missing targets and invalid precision flags, while unsupported shapes or masks still fail open cleanly.

### Optional Tuning Knobs

| Variable | Default | When to Use It |
| :--- | :--- | :--- |
| `AFM_FP8` | `0` | Set `=1` to opt into FP8/MXFP8 on supported CUDA JAX trunks (e.g., `-10%` on Blackwell 200-step Diffusion). For PyTorch `convert()`, use `AFM_PRECISION=fast` / `allow_fp8=True`. |
| `AFM_FP8_TAPE` | follows `AFM_FP8` | Set `=1` on memory-bound AF2-Multimer `F+B` runs to save `24–35%` gradient-tape VRAM with `0.0` forward drift (`=0` forces a BF16 tape). |
| `AFM_W8` | `""` (off) | Opt-in W8A16 inference scope (`esmc`, `diff`, `all`) on supported CUDA GPUs and PyTorch MPS. Requires `AFM_PRECISION=fast` and inference mode (`eval` + `no_grad`). |
| `AFM_W8_FORMAT` | `e4m3_g32` | W8A16 weight format (`e4m3_g32` / `e4m3_g32_ue8m0`, `e4m3_g32_bf16`, `int8_g128`). |
| `AFM_ESMC_RESIDENCY` | `auto` | Set `=staged` on `Biohub ESMFold2-Fast` to cut `ESMC-6B` peak VRAM by `~12 GiB` (`52.4 → 40.6 GiB` alloc) while staying `1.74×` faster than stock. |
| `AFM_MPS` | `1` (default ON) | Controls native Apple Silicon PyTorch MPS routing on `macOS arm64`. Set `AFM_MPS=0` (or `AFM_BACKEND=cpu` / `AFM_DISABLE=1`) to opt out. Legacy `AFM_MPS_EXPERIMENTAL=0\|1` remains accepted as a fallback alias when `AFM_MPS` is unset. |
| `AFM_METAL_AF3` | `1` | Set `=0` to disable JAX Metal AF3 external FFI independently of AF2 Metal. |
| `AFM_METAL_DISABLE_MSL4` | off | Set `=1` to skip Metal 4 / MSL 4.0 probing and stay on portable Metal 3.1 shaders. |
| `AFM_METAL_TRUNK_T0` / `AFM_METAL_TRUNK_GRAD` | cap-gated ON | Coarse JAX Metal Evoformer trunks (active only when `metaljax` advertises the required capability bits). Set `=0` to opt out. |
| `AFM_EXTERNAL_TAPE` / `AFM_EXTERNAL_TAPE_RESERVE_GIB` | `1` / unset | Controls the CUDA external VMM gradient-tape pool and optional positive GiB VRAM reserve headroom. |
| `AFM_SM_TF32` | `0` | Keep `0` for exact IEEE-FP32 3D geometry (`StructureModule`/IPA); set `=1` only if you want TF32 IPA. |
| `AFM_BOLTZGEN_COND_TRANS_WIDE` | `0` | Set `=1` to accelerate wide (`C >= 512`) BoltzGen `ConditionedTransitionBlock` modules. |
| `AFM_TPU_REMAT_POLICY` | `auto` | Override automatic Cloud TPU HBM rematerialization tier (`save_tri_stat_msa` / `save_tri_stride2_msa` / `block`). |
| `AFM_TPU_AF3_OPS` / `AFM_TPU_DISABLE` | `1` / `0` | Disable Cloud TPU AF3 Mosaic ops (`=0`) or all Cloud TPU acceleration (`AFM_TPU_DISABLE=1`). |
| `AFM_TPU_TRIATTN_FULL_PARAM_MIN_N` | `768` (`v6e+`) / `0` (`v5e`) | Length threshold for Cloud TPU full-parameter (`argnums=all`) `triattn_end` VJP routing. |
| `AFM_CMDBUF` | `1` | Keep `1` for CUDA Graph and XLA Command Buffer capture compatibility. |
| `AFM_CACHE_DIR` / `AFM_NVCC_JOBS` | `~/.cache/ariax_formers` / `auto` | Custom native build cache directory and parallel `nvcc` job count (`2..16`). |

---

## 5. Platform Playbooks

### NVIDIA CUDA (`sm_80 / sm_86 / sm_89 / sm_90a / sm_120a`)

- **One shared core for PyTorch & JAX:** Both frameworks link the same native CUDA library, avoiding duplicate cubins and preserving CUDA Graph state.
- **Tuning backprop VRAM (`vram_tape_budget_gb`):** In `afm_torch.convert()`, `"auto"` balances speed and memory automatically. Lower it toward `0.0` for minimum VRAM (up to `22×` less VRAM than stock PyTorch) or raise it (e.g., `10.0`) for maximum backpropagation throughput.
- **CUDA Graph capture:** Wrap custom capture loops with `afm_torch.capture_guard` and `afm_torch.allocate_cublas_workspace(device)`, or use `afm_torch.capture_pairformer_graph(...)`.
- **HuggingFace `EsmForProteinFolding`:** Run under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` so trunk activations enter native BF16 kernels directly. Keep default `exact` precision for all ESM models.

### Google Cloud TPU (`v5e / v5p / v6e`)

- **Setup:** Pure-Python Pallas Mosaic — zero C++/CUDA build. Requires **Python `>= 3.11`** (`3.12` recommended) and **`jax[tpu] >= 0.8.0`**. Older default TPU images (`Python 3.10` / `jax 0.6.x`) fail open cleanly and are flagged by `ariax-formers doctor`.
- **Automatic HBM scaling:** Automatically adapts to `v5e` (`15.75 GiB`), `v6e` (`31.24 GiB`), and `v5p` (`95.73 GiB`), fitting 48-block AF3 Pairformer up to `L=1024` inside a single 32 GiB `v6e-1` chip. Precision is always `exact` BF16.

### Apple Silicon (`M1–M5`)

- **Native PyTorch MPS (default ON, Python `3.10+`):** Works out of the box on `macOS 14+` (`arm64`) with Xcode Command Line Tools (`clang++`) and PyTorch `>= 2.6` — zero `metaljax` needed. Opt out anytime with `AFM_MPS=0`, `AFM_BACKEND=cpu`, or `AFM_DISABLE=1`.
- **JAX Metal (`[metal]`, Python `3.12+`):** `pip install "ariax-formers[metal]"` installs `jax` and generic PyPI `metaljax`. Native Ariax Metal kernels require the ABI-compatible `cytokineking/metaljax` (`0.11.9+fbc8/fbc9`) build; run `ariax-formers activate` or call `af2.get_metal_af2_backend().configure_before_jax()` before importing `jax`.

---

## 6. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `doctor` reports `user_site_disabled` | Virtualenv or `python -s` ignores user `site-packages` | Re-run `ariax-formers activate` inside your active virtualenv without `--user`. |
| `doctor` reports `incompatible_jax_metal` | Legacy `jax-metal` is installed instead of `metaljax` | Uninstall `jax-metal` and install `cytokineking/metaljax` (`0.11.9+fbc8/fbc9`). |
| First CUDA run pauses `~60–95 s` | One-time native CUDA compile into `~/.cache/ariax_formers` | Run `ariax-formers prebuild` in your image or persist `AFM_CACHE_DIR`. |
| `conversion_stats()` reports `non_separable_2d_mask` | Pair mask has arbitrary 2D holes | Expected safety fallback to stock PyTorch with `0.0` drift. |
| `convert()` skips `ESMC`, `ESM3`, `ESM2`, or BoltzGen Diffusion | Those models use dedicated plugins | Call `afm.patch_esmc()`, `accelerate_hf_esm2(model)`, or `afm.patch_boltzgen()`. |
| `BoltzGen` `C=768` `ConditionedTransitionBlock` skipped | Wide `C >= 512` blocks are opt-in | Set `AFM_BOLTZGEN_COND_TRANS_WIDE=1` before `convert()`. |
| Unsupported `AFM_PRECISION` skips or raises | `fast` is CUDA-only (or MPS with `AFM_W8`); `big` is CUDA-only | Use default `AFM_PRECISION=exact` on TPU and JAX Metal; pair `AFM_PRECISION=fast` with `AFM_W8=...` on MPS. |
| Script ran at stock speed after `activate` | Training mode, autograd, or FP32 left on | See [Why Didn't My Script Accelerate?](PIPELINE_INTEGRATION_GUIDE.md#3-why-didnt-my-script-accelerate). |

---

## Related Docs

- [README](../README.md) — Quickstart and headline results
- [Pipeline Integration Guide](PIPELINE_INTEGRATION_GUIDE.md) — Direct Tier-1 APIs, diagnostics, and AI coding agent guide
- [Hardware Matrix](HARDWARE_MATRIX.md) — Per-chip and per-model support matrix
- [Benchmarks & Fidelity](BENCHMARKS_AND_FIDELITY.md) — Full timings, VRAM profiles, and FP32 accuracy results
