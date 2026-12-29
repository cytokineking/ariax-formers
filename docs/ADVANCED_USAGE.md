# Advanced Usage & Multi-Backend Setup

> **Default path:** Most users only need `pip install ariax-formers && ariax-formers activate` (and `ariax-formers deactivate` or `AFM_DISABLE=1` to turn it off). Come here when you want framework-specific installs, single-command wrapping, explicit Python APIs, precision/memory tuning, persistent disk slab caching, resident serving, or TPU/Apple Silicon setup.

---

## Installing and Compiling from Source (Outside PyPI)

Use a source install when working on offline/air-gapped HPC clusters, testing unreleased commits, or compiling native CUDA or Apple Metal libraries locally without waiting on PyPI.

### 1. Clone and Install from Source

```bash
git clone https://github.com/cytokineking/ariax-formers.git
cd ariax-formers

# Standard install (or with uv)
pip install .
# uv pip install .

# Editable install for local development
pip install -e .

# Offline / air-gapped HPC cluster (requires setuptools>=68, wheel, numpy>=1.24 already installed)
pip install --no-build-isolation --no-deps .
```

### 2. Compile Native NVIDIA CUDA Libraries Ahead of Time

On Linux NVIDIA hosts, `ariax-formers` compiles and caches its native CUDA libraries automatically on first use (`~60–95 s`), or you can compile them ahead of time during container/cluster provisioning:

```bash
ariax-formers prebuild                     # auto-detect active GPU
ariax-formers prebuild --arch sm90a        # cross-compile for Hopper H100 / H200 (also sm80|sm86|sm89|sm120a)
```

**CUDA compilation prerequisites:**
- **NVIDIA CUDA Toolkit (`nvcc` 12.8+ / 13.0+)** — Install via the full NVIDIA CUDA Toolkit, `conda install -c conda-forge "cuda-nvcc>=12.8"`, or `pip install nvidia-cuda-nvcc-cu12` (note: avoid Ubuntu's `apt install nvidia-cuda-toolkit` 12.0 on Blackwell `sm_120a`).
- **Host C++20 compiler (`g++` 11+)** and **`python3-dev` headers** (for the host-only PyTorch / JAX FFI bridges).

### 3. Compile Native Apple Silicon Metal MPS Kernels Locally

On Apple Silicon Macs (`M1–M5`, `macOS arm64`), you can compile and run native PyTorch MPS Metal kernels locally with **zero `metaljax` dependency**:

```bash
xcode-select --install                     # provides xcrun metal & xcrun metallib
AFM_MPS_EXPERIMENTAL=1 python your_script.py
```

Requires Xcode Command Line Tools (`xcrun metal` / `xcrun metallib`), Python `3.10+`, and PyTorch `>= 2.6`.

### 4. Build a Standalone Local Wheel

```bash
python -m build --wheel                    # universal py3-none-any wheel bundling native sources (< 10 MiB)
```

To build a Linux multi-arch binary CUDA wheel containing precompiled `sm_80/86/89/90a/120a` libraries and the stable ABI3 PyTorch bridge, run `python tools/build_wheel.py` on a CUDA Toolkit host.

---

## 1. Framework Extras & Ahead-of-Time Prebuilding

`ariax-formers` has a minimal core dependency (`numpy>=1.24`, Python `>=3.10`) and never eagerly imports `jax`, `torch`, or accelerator runtimes on import. JAX backends require `jax >= 0.5.0`; PyTorch CUDA and MPS backends require `torch >= 2.6`.

```bash
# Default install into an existing PyTorch or JAX environment (zero framework conflicts)
pip install ariax-formers

# Optional framework & accelerator extras
# Note: [cuda] is framework-neutral and never pulls JAX into PyTorch environments.
pip install "ariax-formers[jax-cuda]"      # Linux JAX + CUDA 12 + dm-haiku
pip install "ariax-formers[torch]"         # PyTorch >= 2.6
pip install "ariax-formers[jax,torch]"     # Both frameworks sharing one native CUDA core
pip install "ariax-formers[tpu]"           # Google Cloud TPU (v5e / v5p / v6e)
pip install "ariax-formers[metal]"         # Apple Silicon JAX Metal (macOS arm64, Python 3.12+, metaljax FBC ABI)
pip install "ariax-formers[all,dev]"       # Full developer/test environment
```

> **Mixed PyTorch version pins (`protenix` vs `esm`):** `protenix` pins `torch==2.7.1` while recent `esm` releases require `torch>=2.11`. Install them in separate per-tool virtualenvs (or install with `--no-deps` when intentionally sharing an environment).

### Verify Detected Hardware (`doctor` & `status`)

```bash
ariax-formers doctor            # inspect GPUs/TPUs/Metal, installed tools, and activation status
ariax-formers doctor --json     # machine-readable capability report
ariax-formers status            # inspect active runtime flags and registered plugins
```

### Ahead-of-Time CUDA Prebuilding (Containers & Clusters)

On NVIDIA Linux hosts without a matching prebuilt wheel DSO, `ariax-formers` compiles and caches its native CUDA libraries automatically on first use (`~60–95 s` one-time build into `~/.cache/ariax_formers`). Prebuild once during container build to eliminate cold startup:

```bash
ariax-formers prebuild                     # auto-detect active GPU (or verify TPU/Metal readiness)
ariax-formers prebuild --arch sm80         # NVIDIA A100
ariax-formers prebuild --arch sm86         # RTX 3090 / A6000
ariax-formers prebuild --arch sm89         # L40S / RTX 4090
ariax-formers prebuild --arch sm90a        # NVIDIA H100 / H200
ariax-formers prebuild --arch sm120a       # Blackwell RTX 5090 / RTX PRO 6000
ariax-formers prebuild --backend tpu       # verify Cloud TPU readiness (no C++ build)
ariax-formers prebuild --backend metal     # verify Apple Metal readiness (no C++ build)
```

*(NVIDIA Blackwell Datacenter `sm_100a` / B200 / GB200 support is planned and not built in `v1.0.0`.)*

Point the build cache to a shared volume with `AFM_CACHE_DIR` and tune compiler workers with `AFM_NVCC_JOBS` (auto-scales RAM/cgroup-v2-safely between `2` and `16` when unset).

---

## 2. Activation Modes Beyond `activate` / `deactivate`

Every activation mode is **idempotent**, **100% reversible**, and **fail-open by default**.

### Persistent Environment Hook Options (`activate` / `deactivate`)

`ariax-formers activate` writes a tiny lazy import hook (`site-packages/ariax_formers_autoload.pth`) that does nothing until a supported biomolecular module is imported (legacy aliases `enable` / `disable` remain supported):

```bash
ariax-formers --help                                        # list all CLI subcommands and options
ariax-formers activate                                      # active virtualenv (default)
ariax-formers activate --user                               # user site-packages
ariax-formers activate --site-packages /path/to/site-packages
ariax-formers deactivate                                    # remove cleanly anytime
```

> **Uninstalling cleanly:** Always run `ariax-formers deactivate` **before** `pip uninstall ariax-formers` so `site-packages/ariax_formers_autoload.pth` is removed cleanly rather than left behind in your virtualenv.

### Per-Command Launcher (`ariax-accel`)

Accelerate a single command without modifying `site-packages`:

```bash
ariax-accel colabfold_batch input.fasta out_dir/
ariax-accel --backend cuda --precision exact --verify --verbose python run_design.py
ariax-accel --backend tpu --targets colabdesign,alphafold2 --strict python run_af2_tpu.py
ariax-accel --backend tpu --verbose --print-env             # preview env changes without running
```

### In-Process Python API (`activate`, `deactivate`, `accelerated`, Targeted Plugins)

```python
import ariax_formers as afm

# Activate all eligible Layer-2 neural-network module plugins
results = afm.activate(backend="auto", precision="exact", strict=False, verbose=True)

# Or target specific plugins only (reversible via unpatch_target / unpatch_all / deactivate)
afm.patch_target("mpnn")        # ProteinMPNN / SolubleMPNN / LigandMPNN
afm.patch_ipa_models()          # OpenFold / BioEmu / Genie-3 / IgFold / Frame2Seq
afm.patch_sparse_models()       # LigandMPNN features/layers + sparse kNN/edge-attn models
afm.patch_esmc()                # ESMC-300M/600M/6B, ESM3 48-layer, PEFT LoRA eval-merge
afm.patch_esmfold2()            # Biohub ESMFold2-Fast (FoldingTrunk + DT + SWA)

# Scoped activation with automatic rollback on exit
with afm.accelerated(backend="auto", precision="exact", verbose=True):
    run_unmodified_upstream_pipeline()

# Cleanly unpatch and detach lazy hooks in-process
afm.deactivate()
```

Dedicated plugin helpers also include `afm.patch_alphafold2()`, `afm.patch_alphafold3()`, `afm.patch_colabfold()`, `afm.patch_colabdesign()` (covers stock `ColabDesign` & `BindCraft1`), `afm.patch_bindcraft2()`, `afm.patch_boltz2()`, `afm.patch_protenix()`, `afm.patch_openfold3()`, `afm.patch_boltzgen()`, `afm.patch_opendde()`, `afm.patch_hf_esmfold()`, and `accelerate_hf_esm2(model)` from `ariax_formers.plugins.hf_esmfold`.

### Structural PyTorch Converter (`ariax_formers.torch.convert`)

For custom or fine-tuned PyTorch Pairformer, FoldingTrunk, MSAModule, single-gated DiffusionTransformer, or BoltzGen models:

```python
import ariax_formers.torch as afm_torch

descriptors = afm_torch.inspect_model(model)   # dry-run inventory
report = afm_torch.convert(
    model,
    mode="auto",                 # "auto" | "exact" | "bf16" | "fast_mxfp8" | "inference"
    verify=True,                 # verifies parity on first call; auto-reverts on mismatch
    allow_fp8=False,             # MXFP8 / FP8 is strictly opt-in
    vram_tape_budget_gb="auto",  # "auto" | float GiB (e.g. 0.0, 4.0, 10.0) for F+B VRAM
    strict=False,
    verbose=True,
)
print(report.summary())
stats = afm_torch.conversion_stats(model)      # check native hits & fallback reasons
afm_torch.unconvert(model)                     # restore original PyTorch modules verbatim
```

---

## 3. Persistent Disk Slab Cache & Resident Serving

### Persistent `mmap` Disk Slab Cache (`AFM_SLAB_CACHE_DIR` + `ariax-formers cache`)

Eliminates repeated weight-slab packing across short-lived Python processes using atomic `flock`-serialized `mmap` files:

```bash
export AFM_SLAB_CACHE_DIR=/fast-nvme/afm_slabs
boltz predict input.yaml

ariax-formers cache status                     # inspect kernel DSO & slab cache sizes
ariax-formers cache clear                      # clear cached DSOs and packed slabs
```

### Resident Model Daemon (`ariax-formers serve`)

Keeps Python, CUDA context, and loaded checkpoints warm across repeated prediction calls over a user-private Unix domain socket (`0o600`), using pure stdlib with zero FastAPI/uvicorn dependencies:

```bash
ariax-formers serve --idle-timeout 1800        # start resident daemon (default socket in XDG_RUNTIME_DIR/tmp)
ariax-formers serve --status                   # inspect PID, loaded models, and call count
ariax-formers serve --stop                     # graceful shutdown
```

Override the socket path via `--socket /path/to/afm.sock` or `AFM_SERVE_SOCKET`.

---

## 4. Environment Variable Reference

### Core Variables

| Variable | Values | Default | Behavior |
| :--- | :--- | :--- | :--- |
| `AFM_BACKEND` | `auto \| cuda \| metal \| tpu` | `auto` | Auto picks `metal` on Apple Silicon Macs and `cuda → tpu` on Linux. |
| `AFM_PRECISION` | `exact \| fast \| big` | `exact` | `exact`: full BF16→FP32 accuracy (all backends). `fast`: opt-in MXFP8/FP8 (CUDA). `big`: memory-compressed long-sequence mode (CUDA). |
| `AFM_VERIFY` | `0 \| 1` | `0` | Enable runtime output-structure verification on first dispatch (same as `ariax-accel --verify`). |
| `AFM_DISABLE` | `0 \| 1` | `0` | Global kill switch turning off all hooks and native kernels for an exact stock baseline. |
| `AFM_VERBOSE` | `0 \| 1` | `0` | Prints a confirmation banner and dispatch summary once per `(tool, backend)` when acceleration activates. |
| `AFM_NO_BANNER` | `0 \| 1` | `0` | Suppresses only the one-time startup banner (independent of `AFM_VERBOSE=1`). |
| `AFM_QUIET` | `0 \| 1` | `0` | Suppresses startup banners and informational notices. |
| `AFM_BANNER` | `0 \| 1` | `1` | Controls the startup banner (`AFM_BANNER=1` by default; set `=0` to disable; auto-suppressed on non-zero `RANK`/`LOCAL_RANK`). |
| `AFM_SLAB_CACHE_DIR` | path | unset | Directory for persistent `mmap` disk slab caching across processes. |

Use `--strict` or `AFM_AUTO_PATCH_STRICT=1` in CI to turn fail-open declines into hard errors.

### Optional Tuning Knobs

| Variable | Default | When to Change It |
| :--- | :--- | :--- |
| `AFM_FP8` | `0` | Set `=1` (or `AFM_PRECISION=fast`) to opt into MXFP8/FP8 on supported CUDA GPUs (e.g. `-10%` on 200-step Blackwell Diffusion). Unsafe FP8 backward math is blocked automatically. |
| `AFM_FP8_TAPE` | `0` | Set `=1` on VRAM-constrained AF2-Multimer `F+B` runs to shrink gradient tape VRAM by `24–35%` with `0.0` forward drift. |
| `AFM_ESMC_RESIDENCY` | `auto` | Defaults to `auto` (`auto \| resident \| staged`). Set `=staged` on `Biohub ESMFold2-Fast` to drop `ESMC-6B` peak VRAM by `-11.82 GiB` (`40.59 GiB` alloc / `47.56 GiB` driver — fits 48 GB L40S) while staying `1.74×` faster than stock. |
| `AFM_MPS_EXPERIMENTAL` | `0` | Set `=1` on Apple Silicon Macs (`M1–M5`) to enable native PyTorch MPS Metal kernels (`MPNN`, `TriMul`, `ESMC`, `Flash-IPA`, `TriAttn`). |
| `AFM_SM_TF32` | `0` | Keep `0` for exact IEEE-FP32 StructureModule/IPA geometry; set `=1` only if you want TF32 IPA. |
| `AFM_BOLTZGEN_COND_TRANS_WIDE` | `0` | Set `=1` to accelerate wide `C >= 512` BoltzGen `ConditionedTransitionBlock` modules (e.g. `C=768`). |
| `AFM_TPU_REMAT_POLICY` | `auto` | Override automatic Cloud TPU HBM rematerialization tier (`save_tri_stat_msa` / `save_tri_stride2_msa` / `block`). |
| `AFM_TPU_AF3_OPS` | `1` | Set `=0` to disable Cloud TPU AlphaFold 3 Mosaic ops independently of AF2 TPU ops. |
| `AFM_TPU_TRIATTN_FULL_PARAM_MIN_N` | `768` (`v6e+`) / `0` (`v5e`) | Length threshold for Cloud TPU full-parameter (`argnums=all`) `triattn_end` VJP routing. |
| `AFM_TPU_DISABLE` | `0` | Disable Cloud TPU acceleration without affecting other backends. |
| `AFM_CMDBUF` | `1` | Keep `1` for CUDA Graph and XLA Command Buffer capture compatibility. |
| `AFM_CACHE_DIR` / `AFM_NVCC_JOBS` | `~/.cache/ariax_formers` / `auto (2..16)` | Customize native CUDA build cache path and parallel compiler workers (auto-scaled to CPU affinity & RAM/cgroup v2 when unset). |

---

## 5. Hardware Playbooks

### NVIDIA CUDA (`sm_80 / sm_86 / sm_89 / sm_90a / sm_120a`)

- **Shared JAX + PyTorch core:** Both frameworks dynamically link the same native CUDA core, avoiding duplicate cubins and preserving single-process CUDA Graph state.
- **Tuning differentiable VRAM (`vram_tape_budget_gb`):** On 64-block `Boltz-2` `F+B` at `L=384` (where stock PyTorch OOMs a 96 GB GPU), pick your exact latency/VRAM point in `afm_torch.convert()`:
  - `0.0`: `716.6 ms` in `5.20 GiB` alloc (minimum VRAM)
  - `"auto"` *(recommended default)*: `703.4 ms` in `6.43 GiB` alloc
  - `4.0`: `701.8 ms` in `6.99 GiB` alloc
  - `10.0`: `684.7 ms` in `12.90 GiB` alloc (maximum speed)
- **CUDA Graph capture (`F` and `F+B`):** Wrap custom capture loops with `afm_torch.capture_guard` and a preallocated workspace (`afm_torch.allocate_cublas_workspace(device)`), or use `afm_torch.capture_pairformer_graph(...)`.
- **PLM precision:** Always keep default `exact` BF16 for `ESMC`, `ESM3`, and `ESM2` — it is both faster and more accurate than low-precision backward modes.
- **HuggingFace `EsmForProteinFolding`:** Run inference under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` so trunk activations enter the BF16 native kernels directly.

### Google Cloud TPU (`v5e / v5p / v6e`)

- **Zero compilation:** Pure-JAX Pallas Mosaic kernels initialize immediately with no C++ toolchain.
- **Chip-aware HBM management:** Automatically adapts to `v5e` (`15.75 GiB`), `v6e` Trillium (`31.24 GiB` / `256×256` MXU), and `v5p` (`95.73 GiB` / Dual-Core Megacore).
- **Coverage:** Accelerates both the **AF2 JAX ecosystem** (`AlphaFold 2`, `ColabFold`, `ColabDesign`, `BindCraft2`) and the **full AlphaFold 3 JAX stack** (48-block Pairformer up to `L=1024` inside 32 GiB HBM, 4-block `MSAModule`, and 24-block `DiffusionTransformer`). Precision is always `exact` BF16; PyTorch models fail open cleanly.

### Apple Silicon Metal (`M1–M5`)

- **JAX Metal (`metaljax`, Python `3.12+`):** Install `pip install "ariax-formers[metal]"` on macOS `arm64` (`jax >= 0.5.0` + a `metaljax` build carrying the native FBC Metal kernel ABI; if legacy `jax-metal` is installed, `ariax-formers doctor` flags it automatically). Use `ariax-formers activate`, `ariax-accel`, or call `af2.get_metal_af2_backend().configure_before_jax()` before importing `jax`. Accelerates `TriAttn` (up to `27.1×` F / `10.0×` `F+B` on `M5 Max`), `PairTransition`, `TriMul`, and exact IEEE-FP32 IPA under a unified-memory governor.
- **Native PyTorch MPS (`AFM_MPS_EXPERIMENTAL=1`, Python `3.10+`, zero `metaljax` dependency):** Set `AFM_MPS_EXPERIMENTAL=1` (requires Xcode Command Line Tools `xcrun metal`/`metallib` and PyTorch `>= 2.6`) to accelerate PyTorch MPS workloads directly through `ariax-formers`'s native `.metallib` runtime (`MPNN` `90.75×`, `TriMul` `2.99×`, `ESMC` `2.63×`, strict-FP32 `Flash-IPA` `1.69×`, `TriAttn` `1.07–1.19×` on `M5 Max`, graceful fail-open on unsupported ops).

---

## 6. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `doctor` reports `user_site_disabled` | Virtualenv or `python -s` ignores user `site-packages` | Re-run `ariax-formers activate` inside your active virtualenv (without `--user`). |
| `doctor` reports `incompatible_jax_metal` on Mac | Legacy `jax-metal` is installed instead of `metaljax` | Uninstall `jax-metal` and run `pip install "ariax-formers[metal]"`. |
| First CUDA run pauses `~60–95 s` | One-time native CUDA compilation into `~/.cache/ariax_formers` | Run `ariax-formers prebuild` in your image or persist `AFM_CACHE_DIR`. |
| `conversion_stats()` shows `fallback_hits > 0` (`non_separable_2d_mask`) | Pair mask contains arbitrary 2D holes/blocks | Expected safety fallback to stock PyTorch with `0.0` numerical drift. |
| `convert()` skips `ESMC`, `ESM3`, `ESM2`, or BoltzGen double-gated Diffusion | Those architectures attach through dedicated plugins | Use `afm.patch_esmc()`, `accelerate_hf_esm2(model)`, or `afm.patch_boltzgen()`. |
| `BoltzGen` `C=768` `ConditionedTransitionBlock` skipped | Wide `C >= 512` blocks are opt-in | Set `AFM_BOLTZGEN_COND_TRANS_WIDE=1` before `afm_torch.convert()`. |
| `AFM_PRECISION=fast` ignored on TPU or Mac | MXFP8/FP8 is CUDA-only | Use default `AFM_PRECISION=exact` on TPU and Apple Silicon. |
| Script ran at stock speed after `activate` | Training mode, autograd, or FP32 active on an inference script | See the [Pipeline Integration Guide](PIPELINE_INTEGRATION_GUIDE.md#3-why-didnt-my-script-accelerate) troubleshooting table. |

---

## Related Docs

- [README](../README.md) — Quickstart, headline benchmarks, and hardware overview
- [Pipeline Integration Guide](PIPELINE_INTEGRATION_GUIDE.md) — Tier-1 direct APIs, Tier-2 diagnostics, and AI coding agent playbook
- [Hardware Matrix](HARDWARE_MATRIX.md) — Per-chip and per-model support matrix
- [Benchmarks & Fidelity](BENCHMARKS_AND_FIDELITY.md) — Full live numbers, accuracy checks, and scope boundaries
