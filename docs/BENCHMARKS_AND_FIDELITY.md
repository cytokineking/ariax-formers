# Benchmarks & Numerical Fidelity

> **Verified Live Hardware:** NVIDIA Blackwell (`RTX 5090` & `RTX PRO 6000` 96 GB, `sm_120a`) · NVIDIA Hopper (`H100`, `sm_90a`) · NVIDIA Ampere (`A100`, `sm_80`) · Google Cloud TPU `v6e-1` (32 GiB HBM) · Apple Silicon `M5 Max` (128 GB unified memory)  
> **Release:** `v1.0.0` · **License:** `LicenseRef-AriaxBio-SAL-1.1`

This document reports measured runtimes, memory footprints, and numerical fidelity across all live-certified hardware families. Every number was measured directly on real silicon against a matched unmodified PyTorch or JAX baseline (`AFM_DISABLE=1`) — timings are never extrapolated across GPU generations. For per-chip support status (`Certified`, `Preview`, and `sm_100a` planned), see [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md).

![ariax-formers live speedups across models](assets/speedups_overview.png)

---

## 1. Accuracy & Reliability Guarantees

### Exact Precision by Default (`AFM_PRECISION=exact`)

All Evoformer, Pairformer, FoldingTrunk, MSAModule, Diffusion, and protein language model GEMMs run in **`BF16 × BF16 → FP32`** accumulation by default, paired with FP32 layer normalization, FP32 online softmax, FP32 rotary embeddings, and FP32 residual streams where models expect them:

- **3D structure geometry stays in full IEEE-FP32:** `StructureModule`, standalone `Flash-IPA` (`F+B`, `rel_l2 <= 2.3e-6`), and Invariant Point Attention (`IPA`) execute in exact FP32 by default on both NVIDIA CUDA and Apple Silicon Metal, preventing angular drift in rigid frames and coordinates.
- **End-to-end structural and sequence parity:** Native `ProteinMPNN` / `SolubleMPNN` matches stock PyTorch at **`1.0000` token agreement**, `OpenDDE-v2` matches within **`0.026–0.044 Å` Cα RMSD**, `Biohub ESMFold2-Fast` matches within **`0.060–0.143 Å` Cα RMSD**, and `HF ESMFold` matches within **`0.010–0.076 Å` RMSD**.
- **Automatic first-call verification (`verify=True`):** When converting PyTorch models via `afm_torch.convert(..., verify=True)`, `ariax-formers` checks numerical parity on first call (automatically escalating to a 3-seed FP32-calibrated check for deep 64-block checkpoints like `Boltz-2`). Real pretrained `Boltz-2` tracks an FP32 oracle **more closely** than stock PyTorch BF16 (median pair cosine `0.896 / 0.881` vs stock `0.862 / 0.842` at `L=256 / 384`).
- **Reproducible gradients:** Differentiable forward+backward (`F+B`) produces bitwise-identical gradients across repeated runs (`max_abs = 0.0` on `Boltz-2` and `ESMFold2`, bit-for-bit deterministic FP32 geometry on `Flash-IPA`), with zero gradient leakage from masked or padded residue slots.
- **Mask & padding safety:** All-valid, padded-length, and outer-product pair masks execute natively. Arbitrary non-separable 2D hole masks automatically fall back to unmodified PyTorch with zero numerical drift (`max_abs = 0.0`).
- **CUDA Graph safe (`F` and `F+B`):** Execution handlers allocate zero device memory during capture or replay, verified with zero drift across 200-step Diffusion, `AtomWindowAttn`, `ESMC`, and differentiable `Boltz-2` `F+B`.

### When to Use Opt-In `fast` Precision (MXFP8 / FP8)

Low-precision GEMMs are **never** enabled silently. Live measurements show clearly where opt-in compression helps and where default exact BF16 is already best:

| Workload | Precision Mode | Speed Impact | Accuracy vs Exact BF16 / FP32 | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **AlphaFold 3 Diffusion (`24×C768`, `B=5`, `L=1400`, 200 steps)** | Opt-in MXFP8 (`AFM_PRECISION=fast`) | **`3.70 s → 3.33 s`** (**`-10.0%`**) | `cos = 0.9998` vs BF16 (`0` non-finite) | **Recommended opt-in win** for multi-sample long-sequence diffusion on Blackwell |
| **AF2-Multimer `F+B` (`L=256 / 384`)** | Opt-in tape compression (`AFM_FP8_TAPE=1`) | `F` unchanged; `F+B` `+19%` | Forward `0.0` drift; `dm/dz cos = 0.92–0.95` | **Useful when VRAM-limited** (`-24% to -35%` gradient tape memory); unsafe FP8 backward math is blocked automatically |
| **Wide Pair Trunks (`OpenDDE-v2 48×C512`)** | Exact BF16 vs MXFP8 | `737 ms` exact BF16 (`720 ms` MX) | `z_cos = 0.9992` (BF16) vs `0.9979` (MX) | **Keep default `exact` BF16** (virtually identical speed with higher precision) |
| **Protein Language Models (`ESM2-3B` `F+B`)** | Exact BF16 | Exact BF16 beats MXFP8 (`21.2 ms` in `6.12 GiB`) | All `36/36` layers `cos >= 0.99973` | **Always keep `exact` BF16** |

---

## 2. NVIDIA Blackwell Benchmarks (`RTX 5090` & `RTX PRO 6000`, `sm_120a`)

### 2.1 Combined 1,400-Residue AlphaFold 3 Trunk Budget

Measured across 11 recycle passes of the 4-block MSA Module (`N=1024`), 11 passes of the 48-block Pairformer (`C=128`), and 200 captured CUDA Graph steps of the 24-block Diffusion Transformer (`B=5` samples, `C=768`):

| Stage (`L=1400`) | Runtime per Pass / Step | Total Trunk Time | Peak Alloc VRAM | Accuracy & Notes |
| :--- | :---: | :---: | :---: | :--- |
| **MSA Module** (`4×C64`, `N=1024`, 11 passes) | `213.9 ms / pass` | **`2.35 s`** | `7.08 GiB` | Both AF3 and Boltz-2 op orderings run at identical speed (`213.85 / 213.90 ms`) |
| **Pairformer** (`48×C128`, exact BF16, 11 passes) | `1,424.9 ms / pass` | **`15.67 s`** | `6.91 GiB` | Exact BF16 (`cos = 1.0`, `max_abs = 0.0` vs prior exact BF16 baseline) |
| **Diffusion** (`24×C768`, `B=5`, 200-step CUDA Graph) | `18.52 ms / step` (BF16)<br>`16.66 ms / step` (MXFP8) | **`3.70 s`** (exact BF16)<br>**`3.33 s`** (opt-in MXFP8) | `3.57 GiB` (BF16)<br>`3.73 GiB` (MXFP8) | Opt-in MXFP8 achieves `cos = 0.9998` vs BF16 (`3.33 s` E4M3 bias / `3.34 s` BF16 bias) |
| **Combined `L=1400` AF3 Trunk Total** | — | **`21.36 s`** (MX Diff)<br>**`21.73 s`** (100% BF16) | — | Down from `28.52 s` initial baseline (**`-25.1%`** faster) |

### 2.2 End-to-End Folding & Binder Design Checkpoints

| Model & Weights | Sequence Length | Mode | Stock Baseline | `ariax-formers` | Speedup | Accuracy & Memory Highlights |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Boltz-2`** (`boltz2_conf.ckpt`, end-to-end) | live suite | `F` (e2e) | `00:09` *(1-sample `00:05`)* | **`00:03–00:04`** *(1-sample **`00:02`**)* | **`~2.2–3×` e2e** | Live wall-clock on RTX 5090 / PRO 6000 (`0.04–0.11 Å` per-chain RMSD draw-matched) |
| **`Boltz-2`** (`boltz2_conf.ckpt`, `64×C128`, real pretrained) | `L=256` | `F` (BF16) | `307.3 ms` | **`45.1 ms`** | **`6.81×`** | 3-seed `verify=True` PASS (`0` reverts); `1.80 GiB` alloc |
| **`Boltz-2`** (`64×C128`, fused `SINGLE_SEQ_FP32` track) | `L=256` | `F` (FP32 seq) | Stock FP32 | **`47.6 ms`** | **`3.35×`** | Fused IEEE-FP32 single-sequence track (`s_out max_abs = 9.9e-4`, `cos = 1.0`; **`3.49×`** H100 / **`2.91×`** A100) |
| **`Boltz-2`** (`boltz2_conf.ckpt`, `64×C128`, real pretrained) | `L=384` | `F` (BF16) | `921.5 ms` | **`109.0 ms`** | **`8.46×`** | 3-seed `verify=True` PASS (`0` reverts); `2.11 GiB` alloc |
| **`Boltz-2`** (`boltz2_conf.ckpt`, `64×C128`, real pretrained) | `L=256` | `F+B` (BF16) | `729.2 ms` (`70.3 GiB`) | **`310–345 ms`** | **`2.11–2.35×`** | **`22×` less VRAM** in `0 GiB` budget mode (`3.20 GiB` alloc; `5.7–7.3 GiB` for `auto / 4 / 10 GiB`) |
| **`Boltz-2`** (`boltz2_conf.ckpt`, `64×C128`, real pretrained) | **`L=384`** | **`F+B` (BF16)** | **OOM (`95 GiB`)** | **`684.7–716.6 ms`** | **Unblocks 96 GB OOM** | **`5.20 / 6.43 / 6.99 / 12.90 GiB`** alloc (`0G / auto / 4G / 10G` budgets); bitwise deterministic; CUDA Graph `F+B` verified on `L=128 / 256` |
| **`Protenix v2.0.0`** (end-to-end warm forward) | live suite (`4ZQK`) | `F` (BF16) | `20.22 s` *(job `23.37 s`)* | **`5.17 s`** *(job `8.38 s`)* | **`3.91×`** *(3.64× prior)* | **`621` native dispatches** (`2.79×` full CLI job on RTX PRO 6000) |
| **`OpenDDE-v2`** (end-to-end full pipeline) | live suite (`4ZQK`) | `F` (BF16) | `11.37 s` / Triton | **`trunk 3.11 s`** (`3.13 s` prior) / **`conf 0.026 s`** | **Matches/beats Triton** (`1.59×` vs stock) | **`9/9` modules converted, `0` reverts**; **`-3.9 GB` lower VRAM** vs stock PyTorch (`8.40 GB` peak, `0.0000 GB` drift over 5 repeats); **`0.026–0.030 Å`** (up to `0.044 Å`) Cα RMSD |
| **`Biohub ESMFold2-Fast`** (`ESMC-6B` + folding trunk + DT + SWA) | `L=180 / 280 / 384` | `F` (BF16) | `52.06 GiB` peak (`5,508 ms` `L=384`) | **`52.18–52.41 GiB`** resident (`2,984 ms`)<br>**`40.59 GiB`** staged (`3,171 ms`) | **`1.52–1.85×`** resident<br>**`1.19–1.74×`** staged | **`2,850/2,850` dispatches (`0` declined)** — all `2,070/2,070` CUDA 4D SWA + `340` DT active (`n_ca == L` Cα RMSD **`0.060–0.143 Å`**, pLDDT MAE `0.0012–0.0015`); **`-11.82 GiB`** reclaimed via host-staged `ESMC-6B` packing + **`-11.82 GiB` further dropped via `AFM_ESMC_RESIDENCY=staged`** (`47.56 GiB` driver — **fits 48 GB L40S**) |
| **`HF ESMFold`** (HuggingFace ESMFold end-to-end) | live suite | `F` (BF16) | stock PyTorch | **accelerated** | **`2.24–3.26×`** | **`0.010–0.076 Å` RMSD** vs stock |
| **`OpenFold3 0.5.1`** (`16×C128`, upstream `PairFormerStack`) | `L=256 / 384` | `F` (BF16) | `81.2 / 256.8 ms` | **`11.8 / 27.4 ms`** | **`6.87× / 9.36×`** | `verify=True` PASS (`0` reverts); `s_cos = 0.9998`, `z_cos = 0.9997`; `0.73 / 1.04 GiB` alloc |
| **`OpenFold3 0.5.1`** (`48×C128`, upstream `PairFormerStack`) | `L=256 / 384` | `F` (BF16) | `245.2 / 772.8 ms` | **`35.4 / 81.7 ms`** | **`6.93× / 9.45×`** | `verify=True` PASS (`0` reverts); `s_cos = 0.9991`, `z_cos = 0.9987`; `1.44 / 1.74 GiB` alloc |
| **AlphaFold 2 Monomer** (`params_model_1_ptm`, `48×C128` trunk) | `L=256 / 384` | `F` (BF16) | `221.5 / 637.4 ms` | **`37.0 / 78.4 ms`** | **`5.99× / 8.13×`** | `m_cos = 0.989–0.991`, `z_cos = 0.972–0.978` vs JAX ref |
| **AlphaFold 2 Multimer v3** (`params_model_1_multimer_v3`, trunk) | `L=256 / 384` | `F` / `F+B` | `221 / 633` (`F`)<br>`822 / 2,321` (`F+B`) | **`31.3 / 73.1 ms`** (`F`)<br>**`111.8 / 239.7 ms`** (`F+B`) | **`7.06–8.66×`** (`F`)<br>**`7.36–9.68×`** (`F+B`) | Verified against independent GPU FP32 oracle (`m_cos = 0.99995`, `dm/dz cos = 0.955–0.978`) |
| **End-to-End AF2 Monomer** (`S=128`, 3 recycles, JAX) | `L=457` | `F` | `6,294.6 ms` | **`952.6 ms`** | **`6.61×`** | **`0.41 Å` Cα RMSD**, `0.45` mean pLDDT difference |
| **End-to-End `BindCraft2`** (PD-L1 binder design, JAX) | `L=195 / 457` | `F+B` | `2,462 / 9,641 ms` | **`93.3 / 501.5 ms`** | **`26.39× / 19.23×`** | **`0.59 / 0.61 Å`** complex RMSD |
| **End-to-End `ColabDesign`** (binder design, JAX) | `L=195 / 457` | `F+B` | `470.9 / 6,407.5 ms` | **`97.7 / 535.1 ms`** | **`4.82× / 11.97×`** | `grad_cos = 0.964 / 0.924` |
| **End-to-End JAX Binder Design** (AF2 hallucination loop, JAX) | `L=457` | `F+B` | `6,408.3 ms` | **`526.3 ms`** | **`12.18×`** | **`2.84×`** faster than prior optimized baseline (`1,492 ms`) |

### 2.3 Modular PyTorch Accelerators (`MSAModule`, `AtomWindowAttn`, `BoltzGen`, `Protenix`) & AF3 JAX

| Module / Ecosystem | Configuration | Mode | Baseline | `ariax-formers` | Speedup | Accuracy & Memory |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Boltz-2` Dict `MSAModule`** (4 blocks) | `N=64, L=64` | `F` | `2.38 ms` | **`1.27 ms`** | **`1.87×`** | `cos = 0.999993` vs stock |
| **`Protenix` Dict `MSAModule`** (4 blocks) | `N=64, L=64` | `F` | `2.31 ms` | **`1.22 ms`** | **`1.90×`** | `cos = 0.999990` vs stock |
| **`OpenFold3 0.5.1` Dict `MSAModule`** (4 blocks) | `N=64, L=64` | `F` | `2.36 ms` | **`1.22 ms`** | **`1.94×`** | `cos = 0.999990` vs stock |
| **`AtomWindowAttn`** (all-atom local window attention) | `N=2048` atoms | `F` / `F+B` | — | **`0.044 ms`** (precomp)<br>**`0.124 ms`** (fused `z_atom`) | **`23.76×` `F+B`** (frozen) | `cos = 0.999998` vs FP32, bitwise deterministic, CUDA Graph verified (`0.0` drift), `0.07–0.08 GiB` |
| **`BoltzGen` Modules** (`Miniformer`, `NoSeq`, `MiniTriMul`, `CondTrans`) | `L=250 / 400` | `F` | `0.12–12.35 ms` | **`0.10–3.44 ms`** | **`1.97–4.44×`** (`C128`)<br>**`1.13–1.29×`** (`CondTrans`) | `cos = 0.99997–1.0`, **`-34% to -35%` peak VRAM** at `L=400`; double-gated `DiffusionTransformer` safely declined by `convert()` |
| **`Protenix v1 / v2`** (`16×C128` & `16×C256`, `convert()`) | `L=256` | `F` | `61.0 / 128.9 ms` | **`21.7 / 51.0 ms`** | **`2.81× / 2.53×`** | `verify=True` PASS (`cos >= 0.9979`), `0` reverts |
| **`AlphaFold 3` JAX Pairformer** (`48×C128` vs `jax.jit`) | `L=195 / 384` | `F` | `91.7 / 561.4 ms` | **`24.5 / 79.1 ms`** | **`3.74× / 7.10×`** | `s_cos = 0.9990`, `z_cos = 0.9975` |

### 2.4 Wide Pair Trunks (`C_z = 256..512`)

| Trunk Architecture | Geometry & Length | Mode | Baseline | `ariax-formers` | Speedup | Accuracy & Memory |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ESMFold2`** (pair-only SwiGLU trunk) | `48×C256`, `L=384` | `F` (BF16) | `274.7 ms` | **`198.4 ms`** | **`1.38×`** | `z_cos = 0.9996`, `1.39 GiB` alloc (`148.1 ms` at odd `L=335`) |
| **`ESMFold2`** (odd-length differentiable trunk) | `48×C256`, `L=335` | `F+B` (BF16) | `1,326.1 ms` | **`582.4 ms`** | **`2.28×`** | `dz_cos = 0.9994`, `5.14 GiB` alloc (`auto` budget), bitwise deterministic |
| **`OpenDDE-v2`** (ultra-wide pair trunk) | `48×C512`, `L=384` | `F` (BF16) | `1,138.1 ms` | **`736.8 ms`** | **`1.54×`** | `z_cos = 0.9992`, `s_cos = 0.9998`, `4.12 GiB` alloc (`2.30×` vs FP32 on `C_z=512` `F+B`) |
| **`Protenix v2`** (wide trunk + `D_tri=64` `F+B`) | `48×C256` `L=384` (`F`)<br>`D=64 H=4` `L=128/256` (`F+B`) | `F` / `F+B` | `1,899.7 ms` (`F`) | **`323.8 ms`** (`F`)<br>**`5.45 / 24.78 ms`** (`F+B`) | **`5.87×`** (`F`)<br>**`2.27–2.43×` `F+B`** | `z_cos = 0.9995`, `dz_cos = 0.99998`, `0.46 / 1.24 GiB` alloc; `0` scalar fallbacks on `C_z=256/512, H=4..16` |
| **`RFD4`** *(computational fixture)* | `7×C384→256`, `L=384` | `F` (BF16) | `285.6 ms` | **`50.3 ms`** | **`5.68×`** | `z_cos = 0.99995`, `1.65 GiB` alloc |
| **`Mol-1`** *(computational fixture)* | `4×C320`, `L=256` (`H=4 / 10`) | `F` (BF16 / `SINGLE_TRANS_FP32`) | `60.1 ms` (`H=4`) | **`11.8 / 14.3 ms`** | **`5.10×`** (`H=4`) | `z_cos = 0.99996`, `0.83–0.84 GiB` alloc; `SINGLE_TRANS_FP32` strictly finite at `3e5` activations (`cos = 0.999998`) |

### 2.5 Protein Language Models (`ESMC`, `ESM3`, `ESM2` + PEFT LoRA)

| Model & Provenance | Shape | Mode | Stock Baseline | `ariax-formers` | Speedup | Accuracy & Memory |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ESMC-600M`** *(real pretrained weights)* | `36×1152`, `L=339` | `F` / `F+B` | `12.14 / 31.26 ms` | **`3.69 / 7.92 ms`** | **`3.29× / 3.95×`** | `x_cos = 0.999985`, `dx_cos = 0.99956` vs FP32; `2.35 / 2.64 GiB` alloc |
| **`ESM3`** (geometric block 0 + 47 accelerated blocks) | `48` layers, `L=339` | `F` | `15.84 ms` | **`4.70 ms`** | **`3.37×`** | `cos = 0.99995` vs stock (normed and unnormed outputs); Block-0 `GeometricAttention` `2.68×` |
| **`ESM2-3B`** *(real pretrained `facebook/esm2_t36_3B_UR50D`)* | `36×2560`, `L=384` | `F` / `F+B` | `14.23–14.30 ms` (`F`)<br>`32.74–32.94 ms` (`F+B`) | **`10.52–10.53 ms`** (`F`)<br>**`21.21–21.23 ms`** (`F+B`) | **`1.35–1.36×`** (`F`)<br>**`1.54–1.55×`** (`F+B`) | **`6.12 GiB` peak `F+B` alloc** (less than stock `6.84 GiB`); `0/36` divergent layers on real protein tokens (`cos >= 0.99973`); full-stack `mean_loss` grad `0.985–0.986` (stock `0.970`) and downstream hidden grad `0.991` (stock `0.952`) |
| **`ESM2-650M` + PEFT LoRA** *(eval-merge)* | `33×1280`, 2 adapters | `F` | `10.93 ms` | **`10.89 ms`** | Safe eval-merge | Exact parity on both Adapter A & Adapter B (`cos = 1.0`, `max_abs = 0.0`) with **zero mutation of base weights** |

### 2.6 Sequence Design (`ProteinMPNN` / `SolubleMPNN`), Standalone `Flash-IPA`, Sparse-Edge & Ecosystem Kernels

Measured on live Blackwell GPUs (`RTX 5090` / `RTX PRO 6000`, `sm_120a`):

| Kernel / Model | Scope & Geometry | Mode | Speedup / Runtime | Accuracy & Memory |
| :--- | :--- | :---: | :---: | :--- |
| **`ProteinMPNN` / `SolubleMPNN`** *(PyTorch + JAX XLA FFI)* | Autoregressive sequence sampling (`L=202, K=48`) | `F` | **`29.5–31.1 ms`** PyTorch (**`5.6–8.4×`**)<br>**`33.0–33.4 ms`** `jax.jit` (**`65.4–156.2×`**) | **`1.0000` token agreement** on both PyTorch (`mpnn` plugin) and live-certified JAX XLA FFI (`ariax_formers.jax.mpnn_ops`, `lp_max <= 3.34e-6`) |
| **Standalone `Flash-IPA`** (`ariax_formers.torch.ipa_ops` / `ipa_models`) | `OpenFold` / `BioEmu`, `N=256–512` | `F+B` | **`1.76–2.18×`** (`F+B`, `N=256`)<br>**`3.87×` `F+B` / `7.41×` Fwd** pair-free `N=256` · **`1.39×` `F+B` / `4.03×` Fwd** pair-free `N=512` | `pair_N512` improved **`1.81×`** (`12.03 → 6.66 ms`); **`17.1×` lower VRAM** on pair-free `N=512`; OpenFold 2-arg `PointProjection` **`2.39×`**; bit-for-bit deterministic FP32 geometry (**`rel_l2 <= 2.3e-6`**) |
| **`edge_attention`** (`ariax_formers.torch.sparse_edge_ops` / `sparse_models`) | Sparse kNN attention | `F` / `F+B` | **`10.26×`** Fwd / **`6.84×`** `F+B` | **`163/163`** sparse-edge kernels compile with **`0 B` spills** (`LOCAL:0`) |
| **`edge_knn_build`** (`ariax_formers.torch.sparse_edge_ops`) | Self-kNN & cross-kNN graph build | `F` | **`6.65–7.07×`** | Exact neighbor topology; powers `LigandMPNN` cross-kNN features |
| **`edge_message_reduce`** (`ariax_formers.torch.sparse_edge_ops`) | Segmented `sum` / `mean` / `max` reduce (incl. scalar gate) | `F` / `F+B` | **`6.28–6.81×`** Fwd / **`11.4–29.5×`** scalar-gate `F+B` (5090/H100) | NaN-coord, OOB-index, and all-masked row safe; `DecLayer 2C/3C` `1.12–1.14×` |
| **Ecosystem Kernels** (`55/55` `0 B` spills on RTX 5090) | `Chai-1` parallel pair merge · 3D Axial RoPE (`D=36/48` `F+B`) · `RFD4` `RMS-AdaLN` · `ESM3` Block-0 `GeometricAttention` | `F` / `F+B` | **`16.4–17.8×`** (`Chai-1`) · **`6.27–6.38×`** (`RoPE3D`) · **`3.11×`** (`RFD4`) · **`2.68×`** (`ESM3`) | Segmented `Pairformer` cuts tape **`3.05×`** (`0.0` drift); `MSAModule` `F+B` `1.26–1.27×` (AF3 & Boltz-2); `DiffusionTransformer` `F+B` `4.00×` |

### 2.7 Multi-Arch NVIDIA Hopper (`H100`, `sm_90a`) & Ampere (`A100`, `sm_80`) Live Certification

Measured directly on live **NVIDIA H100 80GB HBM3 (`sm_90a`)** and **NVIDIA A100-SXM4-40GB / 80GB (`sm_80`)** with zero source patches (`cuobjdump` confirmed `0` `tcgen05`/`sm_120`/`sm_100` instructions on `sm_90a` and `0` `wgmma`/`tcgen05`/`sm_90`/`sm_120`/`sm_100` instructions on `sm_80`):

| Kernel / Workload | Shape & Mode | `H100 (sm_90a)` Speedup & Time | `A100 (sm_80)` Speedup & Time | Accuracy / Determinism |
| :--- | :--- | :---: | :---: | :--- |
| **Pairformer (`C_z=128, L=256`, full)** | `F` (BF16) | **`13.11×`** (`1.20 ms`) | **`11.62×`** (`3.18 ms`) | `z_cos >= 0.99994`, `s_cos = 0.99999` |
| **Pairformer (`C_z=256, L=256` / `C_z=512, L=128`)** | `F` (BF16) | **`7.21×`** / **`7.98×`** | **`8.46×`** / **`8.40×`** | `z_cos = 0.99989–0.99994` |
| **Pairformer Differentiable (`C_z=128, L=128`)** | `F+B` (BF16) | **`10.03×`** (`2.62 ms`) | **`6.68×`** (`2.57 ms`) | `dS_cos = 0.999996`, `dZ_cos >= 0.999967` |
| **`DiffusionTransformer` (`C_s=768, L=256`)** | `F` (BF16) | **`8.58×`** (`0.30 ms`) | **`9.90×`** (`0.30 ms`) | `cos = 0.999977` |
| **`AtomWindowAttn` (`N=256, C_a=128`)** | `F` (BF16) | *(same core; A100 certified)* | **`54.14×`** (`0.29 ms`) | `cos = 0.999993` |
| **Diffusion EDM Pre/Post + CUDA Graph** | `F` (CG replay) | **`0.203 ms/step`** | **`0.292 ms/step`** | `cg_replay max_abs = 0.0` (exact) |
| **`ProteinMPNN` (`L=202, K=48`, `B=1 / B=8`)** | `F` (FP32) | **`33.19 / 33.17 ms`** | **`43.35 / 43.72 ms`** | **`1.0000` token agreement**, `lp_max <= 1.4e-6` |
| **`ESMC` (`B=8, L=256`, unpadded / padded)** | `F` (BF16) | **`9.64× / 9.24×`** | **`8.47× / 9.11×`** | `cos = 0.99998` (`KEY_MASK_U8` parity) |
| **`Flash-IPA` (`N=256 / 512`, pair & pair-free)** | `F+B` (FP32) | **`4.04×`** (`pair_N256`) · **`22.15×`** (`nopair_N256`) · **`1.53×`** (`pair_N512`, `20.93 → 9.92 ms`, `2.11×` faster than prior) | Bit-exact `det = 0.0` (`rel_l2 <= 3.4e-6`, `0 B` bwd spills; `0.72×` `pair_N256` vs eager bwd) | Bit-exact deterministic (`det = 0.0`) on both `sm_90a` and `sm_80` |
| **Fused `SINGLE_SEQ_FP32` (`Boltz-2` 64-blk Pairformer)** | `F` (FP32 seq) | **`3.49×`** (`69.7 ms`, `cos = 0.999995`) | **`2.91×`** (`118.7 ms`, `cos = 0.99999998`, `0 B` spills) | **`3.35×`** (`47.6 ms`, `s_out max_abs = 9.9e-4`, `cos = 1.0`) on RTX 5090 |
| **`OpenDDE-v2` & `Protenix v2` Parent-Scope Pair-Bias Hoist** | `F` (200 steps) | **`199/200` (`99.5%`) hits** (`captures = 1`, `hoist_refreshes = 2`) | *(same hoist path)* | `err <= 1e-7` live H100 CUDA verified |
| **`Protein-Hunter` 200-Step Diffusion (`diffusion_sample`)** | `F` (CG) | *(see `CASE_STUDY_PROTEIN-HUNTER.md`)* | **`2.257 s`** *(down `-12.3%` from `2.574 s`)* | `5,698` dispatched / **`0` declined**, `captures = 3`, `replays = 1,592`, `0` trunk `pair_only_fwd` |
| **`edge_knn_build`** | `F` (FP32) | **`2.74–3.14×`** (`0.096–0.110 ms`) | **`2.15–3.40×`** (`0.106–0.118 ms`) | `idx_agree >= 0.99996`, `self_hits = 0` |
| **`edge_attention` (`B=4, N=512, K=48, C=128/64`)** | `F+B` (FP32) | **`1.55×`** (`2.85 ms`) | **`3.51× / 2.51×`** (`0.384 / 0.367 ms`) | `hits=1/1`, `rel_l2 <= 2.3e-7` |
| **`edge_message_reduce` (direct C-ABI, incl. scalar gate)** | `F+B` (FP32) | **`14.66–29.52×`** *(24/24 PASS)* | **`2.72–6.11×`** *(24/24 PASS)* | `none`, `full_4d`, `scalar_3d [B,N,K]`, `scalar_4d_1` (`rel <= 1.6e-7`) |
| **`DiffusionTransformer` `F+B` (`afm_pf_grad_v1`, `kind=3`)** | `F+B` (BF16) | **`7.72×`** | **`3.38×`** | `rel_l2 <= 0.00685` (`4.00×` RTX 5090; `AtomWindowAttn` `23.76×` 5090; `MSAModule` `1.26–1.27×` 5090 / `2.998 ms` A100) |
| **`Boltz-2 64×C128` Pairformer (`L=234`, zero FP8, TF32 off)** | `F` / `F+B` | — | **`109.7 ms` F / `502.9 ms` `F+B`** (`5.45 GiB`) | **`2.21×`** vs Stock (`58.0 GiB`, OOM `L=286`); **`1.81×` F / `1.34×` `F+B`** vs standalone C++/CUDA (`199 / 673 ms`), `det = 0.0` |
| **`ecosystem_ext` (`axial_rope3d`, `chai1`, `rfd4`, `esm3`)** | `F` / `F+B` | **`3.05–15.64×`** (`axial_rope3d`), **`3.37–6.11×`** (`chai1`) | **`6.42–8.45×`** (`rope3d`), **`3.06–8.40×`** (`chai1`), **`2.22–2.33×`** (`esm3`), **`1.23×`** (`rfd4` BF16) | On RTX 5090 (`55/55` `0 B` spills): `chai1` **`16.4–17.8×`**, `rope3d` **`6.27–6.38×`**, `rfd4` **`3.11×`**, `esm3` **`2.68×`** |

---

## 3. Google Cloud TPU Benchmarks (`v6e-1`, Single 32 GiB Chip, JAX)

All Cloud TPU benchmarks execute in pure JAX with Pallas Mosaic kernels — zero C++ compilation and zero AlphaFold/ColabDesign packages required.

### 3.1 Full 48-Block AlphaFold 3 Pairformer (`C_z=128, C_s=384`, Fits Inside 32 GiB HBM up to `L=1024`)

Uncheckpointed XLA runs out of memory on a 32 GiB `v6e` chip at every length `L=640..1024` (requiring `866 GiB` at `L=768`). Even compared against memory-checkpointed XLA, `ariax-formers` runs **2.9–4.1× faster** in differentiable design `F+B` while keeping static HBM well below 32 GiB:

| Sequence Length | Auto Remat Tier | Forward (`XLA → AFM`) | `F` Speedup | Design `F+B` (`XLA → AFM`) | `F+B` Speedup | `F+B` Static HBM (`XLA → AFM`) | Accuracy (`z` / `dz cos`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L=256–512`** | `save_tri_stat_msa` | `112.7→67.2` .. `886.0→248.9 ms` | **`1.68–3.56×`** | `614.2→217.1` .. `4,351.6→840.4 ms` | **`2.83–5.18×`** | `3.58→2.99` .. `18.39→11.98 GiB` | `0.9991 / 0.9982` |
| **`L=640`** | `save_tri_stat_msa` | `841.5 → 392.2 ms` | **`2.15×`** | `5,456.6 → 1,348.0 ms` | **`4.05×`** | `17.61 → 18.71 GiB` *(unckpt OOM)* | `0.9977 / 0.9951` |
| **`L=768`** | `save_tri_stride2_msa` | `1,363.7 → 605.9 ms` | **`2.25×`** | `7,637.9 → 2,221.0 ms` | **`3.44×`** | `26.04 → 20.18 GiB` (**`-5.9 GiB`**) | `0.9988 / 0.9974` |
| **`L=896`** | `block` | `1,905.6 → 895.7 ms` | **`2.13×`** | `12,864.0 → 3,496.5 ms` | **`3.68×`** | `34.46 → 16.33 GiB` (**`-18.1 GiB`**) | `0.9999 / 0.9998` |
| **`L=1024`** | `block` | `2,658.5 → 1,661.4 ms` | **`1.60×`** | `19,293.7 → 6,569.5 ms` | **`2.94×`** | `40.82 → 21.31 GiB` (**`-19.5 GiB`**) | `0.9999 / 0.9998` |

*Full-parameter training gradients (`argnums=all`, `L=384..640`):* Automatic routing (`full_param_min_n=768`) speeds up `triattn_end` VJP by **`2.37–3.85×`** (`L=384`: `9.87 → 4.17 ms`; `L=512`: `23.67 → 7.32 ms`; `L=640`: `47.27 → 12.27 ms`) and speeds up full-parameter Pairformer block `F+B` by **`1.77–2.01×`** (single block) / **`1.61–1.88×`** (4-block) vs forcing Pallas — beating pure XLA by **`1.33–1.72×`** (`dz_cos >= 0.9998`, `dw_cos >= 0.9997`).

### 3.2 4-Block `MSAModule` (`S=64`, Both AF3 and Boltz-2 Op Orderings)

| Sequence Length | Forward (`XLA → AFM`) | `F` Speedup | Design `F+B` (`XLA → AFM`) | `F+B` Speedup | `F+B` HBM (`XLA → AFM`) | Accuracy (`m / z / dm / dz cos`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L=256`** | `8.51 → 8.64 ms` | `0.99×` (`1.04×` skip-last-m) | `42.72 → 30.35 ms` | **`1.41×`** (`1.47×` skip-last-m) | `1.35 → 0.70 GiB` (**`-48%`**) | `>= 0.99995` |
| **`L=384`** | `23.34 → 17.44 ms` | **`1.34×`** (`1.32×` Boltz-2 order) | `119.57 → 62.50 ms` | **`1.91×`** | `2.91 → 1.39 GiB` (**`-52%`**) | `>= 0.99995` |
| **`L=512`** | `44.72 → 76.22 ms` | `0.59×` *(see note below)* | `273.19 → 199.55 ms` | **`1.37×`** (`1.48×` skip-last-m) | `5.08 → 2.27 GiB` (**`-55%`**) | `>= 0.99995` |
| **`L=640`** | `86.24 → 120.15 ms` | `0.72×` *(see note below)* | `502.88 → 352.97 ms` | **`1.42×`** (`1.45×` skip-last-m) | `8.22 → 3.35 GiB` (**`-59%`**) | `>= 0.99995` |

*Transparent note:* Both AF3 (`opm_after_pwa=False`) and Boltz-2 (`opm_after_pwa=True`) orderings accelerate differentiable `F+B` by **`1.36–1.91×`** while cutting HBM by **`47–61%`**. For forward-only inference at `L=512/640`, the current forward chunking path is slower than XLA (`0.59–0.75×`); we keep that documented clearly while `F+B` delivers a strong speedup and HBM savings.

### 3.3 24-Block `DiffusionTransformer` (`B=1` & `B=5`, `L=384..1024`)

Measured across shared pair bias, per-block bias, and live (`raw_z_in`) pair projection against a non-Pallas scanned JAX baseline:

| Batch & Length | Bias Mode | Per-Step Forward | 200-Step Diffusion Time | `F` Speedup | Design `F+B` Speedup | Accuracy (`F` / `da cos`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B=1, L=384`** | Shared bias | `1.28 ms` | **`0.26 s`** | `1.07×` | `0.95×` | `1.000000 / 0.999999` |
| **`B=1, L=1024`** | Shared bias | `2.95 ms` | **`0.59 s`** | **`2.54×`** | **`1.63×`** | `1.000000 / 0.999999` |
| **`B=5, L=384`** | Shared / Per-block / Live | `2.45 / 2.57 / 3.77 ms` | **`0.49 / 0.51 / 0.75 s`** | **`1.10–1.14×`** | **`1.19–1.30×`** | `1.000000 / 0.999999` |
| **`B=5, L=512`** | Shared / Live | `5.13 / 10.99 ms` | **`1.03 / 2.20 s`** | **`1.25× / 1.10×`** | **`1.54× / 1.23×`** | `1.000000 / 0.999999` |
| **`B=5, L=640`** | Shared / Per-block / Live | `7.59 / 7.88 / 17.44 ms` | **`1.52 / 1.58 / 3.49 s`** | **`1.13–1.27×`** | **`1.31–1.46×`** | `1.000000 / 0.999999` |
| **`B=5, L=1024`** | Shared / Per-block / Live | `16.48 / 16.00 / 38.59 ms` | **`3.30 / 3.20 / 7.72 s`** | **`1.51× / 1.51× / 1.17×`** | **`1.40× / 1.39× / 1.26×`** | `1.000000 / 0.999999` |

### 3.4 AlphaFold 2 Evoformer & Stability Checks on TPU `v6e-1`

- **AF2 Evoformer ops (`L=384`, `C=128`):** `TriAttn` **`4.69–4.70×`** F / **`5.06–5.12×`** design `F+B`; `TriMul` **`1.91–2.03×`** F / **`2.11–2.21×`** design `F+B`; compact `C=64 TriAttn` (`L=256`) **`1.87×`** F / **`2.34×`** design `F+B`; standalone `OPM` (`S=2, L=256`) **`3.37×`** F / **`3.36×`** `F+B`.
- **Stability & dispatch:** All **`10/10`** masked Outer Product Mean cases (`S=2..64`, `L=128..384`) run cleanly with **zero crashes** on `libtpu 0.0.48.1` (`cos >= 0.999995`), and **`9/9`** production dispatch checks pass (including automatic fail-open for training mode and heterogeneous blocks).

---

## 4. Apple Silicon Metal Benchmarks (`Apple M5 Max`, 128 GB, JAX + PyTorch MPS)

Measured on macOS `arm64` (`128 GB` unified memory) across both JAX (`metaljax 0.11.9` native Metal kernel ABI) and native PyTorch MPS (`csrc/metal_core/` + `csrc/torch_mps_ext/`, zero `metaljax` dependency):

### 4.1 Live JAX Metal NAX FFI Benchmarks

| Metal Kernel | Length | Forward (`Stock → AFM`) | `F` Speedup | `F+B` (`Stock → AFM`) | `F+B` Speedup | Accuracy (`F` / `grad cos`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TriAttn` (NAX Flash)** | `L=128` | `2.28 → 0.24 ms` | **`9.55×`** | `3.15 → 0.53 ms` | **`6.00×`** | `0.999997` / `>= 0.999997` |
| **`TriAttn` (NAX Flash)** | `L=256` | `7.81 → 0.41 ms` | **`18.93×`** | `15.59 → 1.89 ms` | **`8.23×`** | `0.999997` / `>= 0.999997` |
| **`TriAttn` (NAX Flash)** | **`L=384`** | `24.19 → 0.89 ms` | **`27.10×`** | `49.16 → 4.93 ms` | **`9.97×`** | **`0.999997` / `>= 0.999997`** |
| **`PairTransition` (NAX MLP)** | `L=256` | `2.45 → 0.57 ms` | **`4.28×`** | `4.66 → 1.37 ms` | **`3.40×`** | `0.999993` / `0.99969` |
| **`PairTransition` (NAX MLP)** | **`L=384`** | `4.89 → 1.05 ms` | **`4.65×`** | `11.20 → 2.64 ms` | **`4.25×`** | **`0.999993` / `0.99966`** |

Additional AF2 fine-op suite on `M5 Max` (`C=128`, `L=256`): `TriMul Outgoing / Incoming` `2.07 → 0.66 ms` (**`3.14×`**) / `2.60 → 0.75 ms` (**`3.48×`**) forward and **`2.64× / 2.55×`** `F+B` (`cos = 0.999993`); full `TriAttn Starting / Ending` sublayers `3.50 → 0.40 ms` (**`8.68×`**) / `3.32 → 0.89 ms` (**`3.73×`**) forward and **`3.51× / 1.49×`** `F+B` (`cos = 0.999995`), plus exact IEEE-FP32 IPA and unified-memory governance.

### 4.2 Native Apple Silicon PyTorch MPS Backend on `M5 Max`

Measured live on Apple `M5 Max` (`128 GB` unified memory, `recommendedMaxWorkingSetSize = 115.45 GB`, PyTorch `2.16.0` MPS, zero `metaljax` dependency, zero `waitUntilCompleted` stalls, `50/50` tests passing):

| Native Metal MPS Op (`M5 Max`) | Shape & Precision | Stock PyTorch MPS | `ariax-formers` Metal MPS | Speedup | Accuracy / Parity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`mpnn_decode`** *(1 Metal CB, 32 steps)* | `B=4, K=16, C=64` | `783.314 ms` | **`8.632 ms`** | **`90.75×`** | **`token_agree = 1.0000`**, `logits cos = 1.000000` |
| **`trimul_in_pre`** | `M=65536, Cm=128` BF16 | `0.583 ms` | **`0.195 ms`** | **`2.99×`** | `cos = 1.000000` |
| **`esmc_attn`** *(RoPE + `FULL_DIM_LN`)* | `B=2, L=512, H=18, D=64` BF16 | `1.354 ms` | **`0.515 ms`** | **`2.63×`** | `cos = 0.999994` |
| **`flash_ipa_fwd`** *(strict IEEE-FP32)* | `N=128, H=12, C_z=64` FP32 | `0.361 ms` | **`0.213 ms`** | **`1.69×`** | `rel_l2 = 2.4e-8 .. 8.8e-7` (`N=127` tail) |
| **`triattn_fwd`** | `L=128 / 192, H=4, D=32` BF16 | `1.174 ms` (`L=128`) | **`1.100 ms`** (`L=128`) | **`1.07× / 1.19×`** | `cos = 1.000000` (`L=127` tail) |

---

## 5. Practical Limitations and Scope

- **NVIDIA Blackwell Datacenter (`sm_100a`: B200 / GB200) is planned:** Native `tcgen05` / TMEM kernels are not bundled in `v1.0.0`.
- **Ada (`sm_89`) and Ampere Workstation (`sm_86`) PyTorch status:** `sm_120a` (Blackwell), `sm_90a` (H100), and `sm_80` (A100) are **Certified** across both JAX and PyTorch. `sm_89` (L40S/4090) and `sm_86` (3090/A6000) are **JAX Certified · PyTorch Preview** pending dedicated live smoke checks.
- **Packaging, Stable ABI3 bridge & serving (`v1.0.0` live-verified on Linux CUDA):** PyPI ships the universal `py3-none-any` wheel + sdist (`< 10 MiB`), bundling native C++/CUDA/Metal sources for automatic JIT compilation or `ariax-formers prebuild` across `sm_80/86/89/90a/120a` and Apple Silicon MPS. Prebuilt Linux CUDA multi-arch binary wheels can be built via `tools/build_wheel.py` or distributed via GitHub Releases, bundling the five per-architecture CUDA libraries (`libariax_formers_core_sm{80,86,89,90a,120a}.so.3`), a `Py_LIMITED_API` stable ABI3 PyTorch bridge (`libariax_formers_torch_ext_stable_abi3.so`, `0` `libtorch_python.so` or `libpython3.*` dependencies), persistent `mmap` disk slab caching (`AFM_SLAB_CACHE_DIR`), and `ariax-formers serve` resident daemon mode.
- **Known tuning trade-offs & honest caveats:**
  - **FP32 `Flash-IPA` (`F+B`) across GPU generations:** Hopper H100 (`sm_90a`) is restored across all sizes (`pair_N512` **`1.53×`**, `20.93 → 9.92 ms`; `pair_N256` **`4.04×`**; `nopair_N256` **`22.15×`**, `det = 0.0`), and RTX 5090 (`sm_120a`) improved `pair_N512` by **`1.81×`** (`12.03 → 6.66 ms`) with `nopair_N512` at **`1.39×` `F+B` / `4.03×` Fwd**. On Ampere A100 (`sm_80`), `Flash-IPA` stays bit-exact deterministic (`det = 0.0`, `rel_l2 <= 3.4e-6`, `0 B` bwd spills) while trailing PyTorch eager on backward (`0.72×` `pair_N256`).
  - Opt-in `W8A16` (`w8_v1`) achieves `~1.94×` weight compression (`cos >= 0.9993`) and `1.11×` SwiGLU on H100, but runs slower than BF16 cuBLAS on RTX 5090 (`0.055–0.263×`) — use strictly as an opt-in VRAM capacity mode (`AFM_PRECISION=fast` + `AFM_W8=...`), never as a default GEMM speedup.
  - Hopper `pf_wide_diff_sm90a_tu.cu` compiles cleanly (`8/8` kernels `0 B` spills, `max_regs=132 <= 168`) and is wired into `pairformer_engine.cpp`, defaulted OFF (`AFM_HOPPER_WIDE=off`) because cuBLASLt/generic is `1.37–2.62×` faster on H100; explicit opt-in via `AFM_HOPPER_WIDE=on` (adversarial two-pass LayerNorm verified `320×` lower error).
  - Recent Cloud TPU updates (`AFM_TPU_MSA_FWD`, `v6e 256×256` tiling, scoped `torch_xla_bridge`) are CPU/shim-verified (`34/34` tests) pending live GCP `v6e-1` spot capacity.
  - For our full `Protein-Hunter` vs. `ProteinHunters-CUDA` head-to-head campaign study (`174.47 s` design loop, sub-2s `1.988 s/cycle`, `1,446 ms` 200-step diffusion, `0.0618 Å` RMSD, plus A100 `-12.3%` diffusion), see [CASE_STUDY_PROTEIN-HUNTER.md](CASE_STUDY_PROTEIN-HUNTER.md).
- **Accelerator boundaries for PyTorch vs JAX:** PyTorch models accelerate natively on NVIDIA CUDA GPUs by default, with opt-in native PyTorch MPS acceleration (`AFM_MPS_EXPERIMENTAL=1`) certified on Apple Silicon (`M5 Max`) for `MPNN`, `TriMul`, `ESMC`, strict-FP32 `Flash-IPA`, and `TriAttn`; on Google Cloud TPU and CPUs, PyTorch pipelines fail open cleanly to unmodified PyTorch. JAX pipelines accelerate across all three hardware families (CUDA, TPU, Metal).
- **Differentiable coverage (`F+B`):** Full differentiable backward (`F+B`) is native across PyTorch Pairformers (`Boltz-2`, `Protenix`, `OpenFold3`, `ESMFold2`, wide `C_z=256/512`), `DiffusionTransformer`, `MSAModule`, frozen-input `AtomWindowAttn`, PLMs (`ESMC`, `ESM2`), standalone `Flash-IPA`, sparse-edge ops (`edge_attention`, `edge_message_reduce`), and JAX AF2/AF3 trunks.
- **Opt-in `fast` precision is CUDA-only:** `AFM_PRECISION=fast` (MXFP8/FP8) is opt-in on supported NVIDIA GPUs (`~0.9998` cosine on Diffusion). TPU and Apple Silicon run exclusively in `exact` mode.
- **Cloud TPU `MSAModule` forward-only at `L >= 512`:** Differentiable `F+B` accelerates **`1.36–1.48×`** with >55% HBM savings at `L=512/640`, while forward-only inference currently trails XLA (`0.59–0.75×`) due to chunking overhead.
- **Apple Silicon Metal coarse fused trunks:** Current `metaljax 0.11.9` (`caps 0x3ff`) accelerates fine ops (`TriAttn`, `TriMul`, `PairTransition`) natively; coarse fused Evoformer trunks and persistent `LowerCache` fall back cleanly until an ABI v2 `metaljax` wheel is installed.
- **Other ecosystem boundaries:** `RFD4` and `Mol-1` results reflect wide-trunk computational benchmarks rather than full end-to-end checkpoint plugins; `Chai-1` upstream integration is unverified where `chai-lab` ships exported TorchScript archives; and arbitrary non-separable 2D hole masks fall back to stock PyTorch (`0.0` drift). On `ESM2-3B` real-token diagnostics, all `36/36` layers pass cleanly (`cos >= 0.99973`) and realistic losses beat stock BF16, though synthetic random cotangent vectors across 36 BF16 layers can show seed-dependent variance (`seed=0` `0.499` vs `seed=7/42` `0.998–0.999`).

---

## 6. Reproducibility & Kernel Hygiene

All figures on this page were measured directly on live hardware using `v1.0.0` default configurations against matched unmodified baselines (`AFM_DISABLE=1` vs accelerated).

- **NVIDIA Blackwell, Hopper & Ampere (`sm_120a` / `sm_90a` / `sm_80`):**
  - **Environments:** NVIDIA RTX 5090 & RTX PRO 6000 Blackwell (`sm_120a`, `95.03 GiB`, 600 W, CUDA `13.0` / PyTorch `2.14.1+cu130` & JAX `0.11.2`), NVIDIA H100 80GB HBM3 (`sm_90a`, CUDA `12.9` / PyTorch `2.11.0+cu129`), and NVIDIA A100-SXM4-40GB / 80GB PCIe (`sm_80`, CUDA `12.9` / PyTorch `2.11.0+cu129`).
  - **Build & kernel hygiene:** **`LOCAL:0` (`0 B` local-memory register spills) across all `3,817 / 3,817` compiled `sm_120a` functions** (verified via `cuobjdump` / `ptxas -v`, up from `3,222` in the initial multi-model baseline): `pf_single_fp32` verifies `LOCAL:0, STACK:0`, `ipa_generic` `STACK>0` functions are cut `12 → 2` (max `8 B`), the remaining small subset carries bounded static stack frames (`<= 256 B`), **`163/163`** sparse-edge kernels compile at `0 B` spills, **`55/55`** ecosystem kernels compile at `0 B` spills, and **`8/8`** `sm_90a` Hopper wide kernels compile at `0 B` spills (`max_regs=132`). Defaults lock the proven `LOCAL:0` Diffusion and wide-trunk schedules (`AFM_DIFF_MXFP8_UP_MODE=0`, `AFM_DIFF_APB_VARIANT=2`, and `C_z >= 256` `kBM=32` MXFP8 SwiGLU occupancy tile). All supported CUDA targets (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_120a`) compile cleanly under `-Werror` (`cuobjdump`-verified `0` forbidden PTX/SASS instructions on `sm_80` and `sm_90a`); Blackwell Datacenter (`sm_100a`: B200/GB200) support is planned.
- **Google Cloud TPU (`v6e-1`):** Single Cloud TPU `v6e-1` (`31.24 GiB` usable HBM), JAX `0.11.2`, `libtpu 0.0.48.1`, `dm-haiku 0.0.17`.
- **Apple Silicon Metal (`M5 Max`):** Apple M5 Max (`128 GB` unified memory, macOS `arm64`), `metaljax 0.11.9` (`caps 0x3ff`), and PyTorch `2.16.0` MPS.
- **Reproducing A/B comparisons locally:** Run any unmodified upstream command or `afm_torch.convert(..., verify=True)` script twice — once normally (or with `AFM_VERBOSE=1`) and once prefixed with `AFM_DISABLE=1` — to verify both speedup and numerical parity on your own hardware.
