# Benchmarks & Numerical Fidelity

`ariax-formers` accelerates protein structure prediction, gradient-guided binder design, and protein language models across NVIDIA GPUs, Google Cloud TPUs, and Apple Silicon — **without sacrificing accuracy**. Every result below runs in default exact precision (`BF16 × BF16 → FP32` accumulation with IEEE-FP32 3D structure geometry) against matched unmodified PyTorch or JAX baselines.

### Headline Results

- **Up to 26× faster folding and binder design:** Up to `26.4×` faster `BindCraft2` design loops, `6.6×` faster end-to-end `AlphaFold 2`, `6.8–9.5×` faster `Boltz-2` and `OpenFold3` Pairformers, `3.9×` faster `Protenix v2`, and `5–90×` faster `ProteinMPNN` / `SolubleMPNN`.
- **Up to 22× less GPU memory on backpropagation:** Unblocks 384-residue `Boltz-2` backpropagation where stock PyTorch runs out of memory on a 96 GB GPU, cuts A100 `Boltz-2` backprop VRAM `10.6–20.6×`, and fits full 48-block `AlphaFold 3` backpropagation up to `L=1024` inside a single 32 GB Cloud TPU.
- **Up to 4.2× closer to IEEE-FP32 than stock BF16:** Eliminates stock BF16 gradient spikes across `ESM2-3B` (`2.5–4.2×`), `AlphaFold 2` / `BindCraft2` (`TurboCraft2`, `2.9×` mean / `8.3×` worst spike), Cloud TPU (`2.9–3.6×`), `Boltz-2`, and Apple Silicon (`1.4×`) while running faster.
- **Drop-in structural & sequence parity:** `0.01–0.14 Å` Cα RMSD across PyTorch folding models, `1.0000` greedy `ProteinMPNN` token agreement, and bitwise-reproducible gradients on tested configurations.

![ariax-formers live speedups and FP32 fidelity across models](assets/speedups_overview.png)

---

## 1. Faster *and* More Accurate Than Stock

Stock PyTorch and JAX BF16 pipelines frequently leave LayerNorm, softmax, or 3D rigid-frame reductions in lower precision or TF32. Across 36–64 Evoformer, Pairformer, or Transformer blocks, those rounding errors accumulate and can trigger large gradient spikes during binder hallucination.

`ariax-formers` keeps matrix accumulations, normalization, online softmax, and 3D structure geometry (`StructureModule` and `Flash-IPA`) in full **IEEE-FP32**. Across NVIDIA GPUs, Cloud TPUs, and Apple Silicon, multiple measured workloads run **both faster *and* closer to a shared IEEE-FP32 reference** than stock BF16 (`stock BF16 → ariax-formers`; lower error and higher cosine similarity are better):

| Workload | Platform | Error vs. IEEE-FP32 (`Stock BF16 → ariax-formers`) | Speed & Fidelity Win |
| :--- | :--- | :--- | :--- |
| **`ESM2-3B`** (`L=339` & `L=384`, 36 layers) | RTX PRO 6000 (PyTorch) | `L=339 dX`: **`1.188 → 0.283`** (**`4.20×` lower**)<br>`L=384` downstream `dX`: **`0.370 → 0.131`** (**`2.82×` lower**)<br>`L=384` mean-loss `dX`: **`0.432 → 0.170`** (**`2.54×` lower**) | Beats stock on **`36/36` forward & `35/36` backward layers** · **`1.37×` faster `F+B`** at `L=339` |
| **`AlphaFold 2` / `BindCraft2`** (`TurboCraft2 v2.0.0`, `L=192–768`) | RTX PRO 6000 (JAX) | Mean `grad_rel_l2`: **`4.545 → 1.588`** (**`2.86×` lower**)<br>Worst-case spike: **`40.67 → 4.91`** (**`8.28×` lower**) | Wins **`10/15`** gradient pairs, **`5/5`** validation pLDDT checks, **`2.12×` closer** validation Cα RMSD (`3.64` vs. `7.73 Å`), and **`0` vs. `2`** atomic collapses across `14,757` structures |
| **`Boltz-2`** (64-block Pairformer, `L=256 / 384`) | RTX PRO 6000 (PyTorch) | `z cos`: **`0.862 → 0.896`** (`L=256`) · **`0.841 → 0.881`** (`L=384`)<br>`z rel_l2`: **`0.508 → 0.472`** · **`0.543 → 0.495`** | **`6.81–8.46×` faster** forward with closer pair representations to FP32 |
| **Triangular Ops** (`TriMul` & `TriAttn`, `L=128–256`) | Apple `M5 Max` (JAX Metal) | **`1.37–1.45×` lower `rel_l2`** across all 12 ops (`0.00446 → 0.00308` on `TriAttn L=256`) | **`12/12` ops** more accurate **and `1.86–8.68×` faster** |
| **`SwiGLU F+B` & `AF2`** (`L=179..640`) | Cloud TPU `v6e-1` (Pallas) | `AF2` `grad_rel_l2`: **`0.754 → 0.212–0.260`** (`grad_cos 0.68 → 0.98`)<br>`SwiGLU L=640 dX`: **`0.00294 → 0.00278`** | **`2.90–3.55×` lower** AF2 gradient error · **`2.30–4.05×` faster** `SwiGLU` `F+B` with lower error at every length |

### Precision & Reliability Guarantees

- **IEEE-FP32 3D geometry by default:** `StructureModule` and `Flash-IPA` (`F+B`, `rel_l2 <= 2.3e-6` on Blackwell; `<= 3.4e-6` on A100) stay in exact FP32 on CUDA and Apple Silicon. In causal `TurboCraft2` ablations, turning on TF32 in `StructureModule` (`AFM_SM_TF32=1`) inflated worst-case gradient spikes from `4.91` back up to `32.55`.
- **End-to-end structural and sequence parity:** `ProteinMPNN` / `SolubleMPNN` matches stock PyTorch at **`1.0000`** token agreement; `HF ESMFold` matches within **`0.010–0.076 Å`** Cα RMSD; `OpenDDE-v2` within **`0.026–0.030 Å`** (up to `0.044 Å`); and `Biohub ESMFold2-Fast` within **`0.060–0.143 Å`**.
- **First-call self-verification (`verify=True`):** `afm_torch.convert(..., verify=True)` validates numerical parity on first call and automatically reverts any mismatching module to stock PyTorch.
- **Mask safety & CUDA Graph safety:** Padded and separable pair masks run natively; arbitrary 2D hole masks fall back to stock PyTorch with `0.0` drift. Native CUDA execution allocates zero memory during graph capture or replay (`0.0` drift across 200-step Diffusion, `AtomWindowAttn`, `ESMC`, and differentiable `Boltz-2` `F+B`).

### When to Opt Into `fast` Precision (MXFP8 / FP8)

Low-precision GEMMs are **never** turned on automatically. Opt in via `AFM_PRECISION=fast` (or `AFM_FP8_TAPE=1`) only where benchmarks show a clear benefit:

| Workload | Opt-In Mode | Speed / Memory Impact | Accuracy vs. Exact BF16 | Guidance |
| :--- | :--- | :--- | :--- | :--- |
| **AlphaFold 3 Diffusion** (`24×C768`, `B=5`, `L=1400`, 200 steps) | `AFM_PRECISION=fast` (MXFP8) | **`3.70 s → 3.33 s`** (**`-10%`**) | `cos = 0.9998`, `0` non-finite | **Recommended** for multi-sample long diffusion on Blackwell |
| **AF2-Multimer `F+B`** (`L=256 / 384`) | `AFM_FP8_TAPE=1` | **`-24% to -35%` tape VRAM** (`+19%` `F+B` time) | `0.0` forward drift; `dm/dz cos = 0.92–0.95` | **Use when VRAM-limited** (unsafe FP8 backward math stays blocked) |
| **Wide Pair Trunks** (`OpenDDE-v2 48×C512`) | Exact BF16 vs. MXFP8 | `737 ms` exact vs. `720 ms` MX | `z_cos = 0.9992` vs. `0.9979` | **Keep default `exact`** |
| **Protein Language Models** (`ESM2-3B` `F+B`) | Exact BF16 | Exact BF16 is faster (`21.2 ms` in `6.12 GiB`) | `36/36` layers `cos >= 0.99973` | **Always keep `exact`** |

---

## 2. NVIDIA GPU Benchmarks

### 2.1 End-to-End Structure Prediction & Binder Design (Blackwell `sm_120a`)

Measured on `RTX PRO 6000` (`96 GB`) and `RTX 5090` (`32 GiB`) — see [Test Environments](#5-test-environments--practical-notes) for per-model GPU details.

| Model / Checkpoint | Length | Mode | Stock Baseline | `ariax-formers` | Speedup | Accuracy & Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Boltz-2`** (end-to-end CLI fold) | live suite | `F` | `00:09` *(1-sample `00:05`)* | **`00:03–00:04`** *(1-sample **`00:02`**)* | **`2.2–3×`** | `0.04–0.11 Å` per-chain RMSD |
| **`Boltz-2`** (`64×C128` Pairformer) | `L=256 / 384` | `F` | `307.3 / 921.5 ms` | **`45.1 / 109.0 ms`** | **`6.81× / 8.46×`** | `1.80 / 2.11 GiB` alloc · `0` reverts |
| **`Boltz-2`** (`SINGLE_SEQ_FP32` track) | `L=256` | `F` (FP32 seq) | Stock FP32 | **`47.6 ms`** | **`3.35×`** | `cos = 1.0`, `s_out max_abs = 9.9e-4` |
| **`Boltz-2`** (`64×C128` differentiable) | `L=256` | `F+B` | `729.2 ms` (`70.3 GiB`) | **`310–345 ms`** | **`2.11–2.35×`** | **`22×` less VRAM** (`3.20 GiB` min / `5.7–7.3 GiB` auto) |
| **`Boltz-2`** (`64×C128` differentiable) | **`L=384`** | **`F+B`** | **OOM** (`92.95 GiB`) | **`684.7–716.6 ms`** | **Unblocks 96 GB OOM** | **`6.43 GiB`** auto (`703.4 ms`) · **`5.20 GiB`** min (`716.6 ms`) · `12.90 GiB` max-speed (`684.7 ms`) |
| **`Protenix v2.0.0`** (warm fold) | `4ZQK` | `F` | `20.22 s` *(CLI `23.37 s`)* | **`5.17 s`** *(CLI `8.38 s`)* | **`3.91×`** | **`621`** native dispatches (`2.79×` full CLI job) |
| **`OpenDDE-v2`** (full pipeline) | `4ZQK` | `F` | `11.37 s` / Triton | **`3.11 s`** trunk · **`0.026 s`** conf | **Beats stock (`1.59×`) & matches Triton** | **`9/9`** modules, **`-3.9 GB`** VRAM (`8.40 GB` peak), **`0.026–0.030 Å`** Cα RMSD |
| **`Biohub ESMFold2-Fast`** (`ESMC-6B` + trunk) | `L=180–384` | `F` | `5,508 ms` (`52.06 GiB`) | **`2,984 ms`** res (`52.18 GiB`)<br>**`3,171 ms`** staged (`40.59 GiB`) | **`1.85×`** resident<br>**`1.74×`** staged | **`2,850/2,850`** dispatches · **`-11.82 GiB`** staged VRAM · `0.060–0.143 Å` RMSD |
| **`HF ESMFold`** (end-to-end) | live suite | `F` | Stock PyTorch | **Accelerated** | **`2.24–3.26×`** | **`0.010–0.076 Å`** Cα RMSD |
| **`OpenFold3 0.5.1`** (`16` / `48` blocks) | `L=256 / 384` | `F` | `81–773 ms` | **`11.8–81.7 ms`** | **`6.87–9.45×`** | `s_cos >= 0.9991`, `z_cos >= 0.9987` · `0` reverts |
| **AlphaFold 2 Monomer** (`48×C128` trunk) | `L=256 / 384` | `F` | `221.5 / 637.4 ms` | **`37.0 / 78.4 ms`** | **`5.99× / 8.13×`** | `m_cos = 0.99`, `z_cos = 0.97–0.98` |
| **AlphaFold 2 Multimer v3** (trunk) | `L=256 / 384` | `F` / `F+B` | `221 / 633` (`F`) · `822 / 2,321` (`F+B`) | **`31.3 / 73.1 ms`** (`F`)<br>**`111.8 / 239.7 ms`** (`F+B`) | **`7.06–8.66×`** (`F`)<br>**`7.36–9.68×`** (`F+B`) | `m_cos = 0.99995`, `dm/dz cos = 0.955–0.978` |
| **End-to-End AF2 Monomer** (3 recycles, JAX) | `L=457` | `F` | `6,294.6 ms` | **`952.6 ms`** | **`6.61×`** | **`0.41 Å`** Cα RMSD (`0.45` pLDDT diff) |
| **End-to-End `BindCraft2`** (PD-L1 design, JAX) | `L=195 / 457` | `F+B` | `2,462 / 9,641 ms` | **`93.3 / 501.5 ms`** | **`26.39× / 19.23×`** | **`0.59 / 0.61 Å`** complex RMSD |
| **End-to-End `ColabDesign`** (binder design, JAX) | `L=195 / 457` | `F+B` | `470.9 / 6,407.5 ms` | **`97.7 / 535.1 ms`** | **`4.82× / 11.97×`** | `grad_cos = 0.964 / 0.924` |
| **End-to-End JAX Binder Loop** (AF2 hallucination) | `L=457` | `F+B` | `6,408.3 ms` | **`526.3 ms`** | **`12.18×`** | `2.84×` faster than prior optimized baseline |

For our full **`Protein-Hunter`** binder-design campaign study (`+84` lines of Python running **`2.40×` faster** than identical stock Python and matching a 6.7 MB C++/CUDA rewrite's design loop in **`25%` less VRAM**), see the [Protein-Hunter Case Study](CASE_STUDY_PROTEIN-HUNTER.md).

### 2.2 Full 1,400-Residue AlphaFold 3 Trunk Budget (Blackwell)

Measured across 11 recycle passes of the 4-block MSA Module (`N=1024`), 11 passes of the 48-block Pairformer (`C=128`), and 200 CUDA Graph diffusion steps (`B=5` samples, `C=768`):

| Stage (`L=1400`) | Per Pass / Step | Total Time | Peak VRAM | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **MSA Module** (`4×C64`, 11 passes) | `213.9 ms` | **`2.35 s`** | `7.08 GiB` | Identical speed for AF3 and Boltz-2 op orderings |
| **Pairformer** (`48×C128`, 11 passes) | `1,424.9 ms` | **`15.67 s`** | `6.91 GiB` | Exact BF16 (`cos = 1.0`) |
| **Diffusion** (`24×C768`, `B=5`, 200 steps) | `18.52 ms` (BF16)<br>`16.66 ms` (MXFP8) | **`3.70 s`** (BF16)<br>**`3.33 s`** (opt-in MXFP8) | `3.57 GiB`<br>`3.73 GiB` | Opt-in MXFP8 matches BF16 at `cos = 0.9998` |
| **Combined `L=1400` AF3 Trunk** | — | **`21.36 s`** (MX) · **`21.73 s`** (BF16) | — | **`-25.1%`** faster than initial `28.52 s` baseline |

### 2.3 Protein Language Models (`ESMC`, `ESM3`, `ESM2` + LoRA)

| Model (Real Pretrained Weights) | Shape | Mode | Stock Baseline | `ariax-formers` | Speedup | Accuracy & Memory |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ESMC-600M`** | `36×1152`, `L=339` | `F` / `F+B` | `12.14 / 31.26 ms` | **`3.69 / 7.92 ms`** | **`3.29× / 3.95×`** | `x_cos = 0.999985`, `dx_cos = 0.99956` · `2.35 / 2.64 GiB` |
| **`ESM3`** (48 layers, incl. Block-0 geom.) | `48` layers, `L=339` | `F` | `15.84 ms` | **`4.70 ms`** | **`3.37×`** | `cos = 0.99995` · Block-0 `GeometricAttention` `2.68×` |
| **`ESM2-3B`** (`facebook/esm2_t36_3B_UR50D`) | `36×2560`, `L=384` | `F` / `F+B` | `14.3 / 32.8 ms` | **`10.5 / 21.2 ms`** | **`1.35× / 1.55×`** | **`6.12 GiB`** `F+B` (vs. `6.84 GiB` stock) · **`2.5–2.8×` lower** gradient error |
| **`ESM2-650M` + PEFT LoRA** (2 adapters) | `33×1280` | `F` | `10.93 ms` | **`10.89 ms`** | Safe eval-merge | Exact parity (`cos = 1.0`, `max_abs = 0.0`), zero base-weight mutation |

### 2.4 Sequence Design (`ProteinMPNN`), `Flash-IPA`, Sparse Graphs & Wide Trunks (Blackwell)

| Kernel / Model | Configuration | Mode | Runtime / Speedup | Accuracy & Memory |
| :--- | :--- | :---: | :---: | :--- |
| **`ProteinMPNN` / `SolubleMPNN`** | `L=202, K=48` sampling | `F` | **`29.5–31.1 ms`** PyTorch (**`5.6–8.4×`**)<br>**`33.0–33.4 ms`** `jax.jit` (**`65.4–156.2×`**) | **`1.0000`** token agreement (`mpnn` plugin & `ariax_formers.jax.mpnn_ops`) |
| **Standalone `Flash-IPA`** (`OpenFold` / `BioEmu`) | `N=256–512` | `F+B` | **`1.76–2.18×`** (`N=256` pair) · **`3.87×` `F+B` / `7.41×` F** (pair-free `N=256`) · **`1.39×` `F+B` / `4.03×` F** (`N=512`) | **`17.1×` lower VRAM** (Blackwell pair-free `N=512`) · IEEE-FP32 **`rel_l2 <= 2.3e-6`** (`<= 3.4e-6` A100) |
| **`edge_attention`** (`sparse_edge_ops`) | Sparse kNN attention | `F` / `F+B` | **`10.26×`** F / **`6.84×`** `F+B` | Bit-safe & `0 B` spills |
| **`edge_knn_build`** (`sparse_edge_ops`) | Self-kNN & cross-kNN | `F` | **`6.65–7.07×`** | Exact neighbor topology (`LigandMPNN`) |
| **`edge_message_reduce`** (`sparse_edge_ops`) | Segmented `sum`/`mean`/`max` | `F` / `F+B` | **`6.28–6.81×`** F / **`11.4–29.5×`** scalar-gate `F+B` | NaN-coord & OOB-index safe |
| **`AtomWindowAttn`** (all-atom local attention) | `N=2048` atoms | `F` / `F+B` | **`0.044 / 0.124 ms`** F · **`23.76×`** `F+B` | `cos = 0.999998`, CUDA Graph verified |
| **Modular Trunks** (`MSA`, `BoltzGen`, `Protenix`, AF3 JAX) | `Boltz-2`/`Protenix`/`OF3` MSA · `BoltzGen` · `AF3` JAX `48×C128` | `F` | **`1.87–1.94×`** MSA · **`1.97–4.44×`** `BoltzGen` (`-35%` VRAM) · **`3.74–7.10×`** AF3 JAX | `cos >= 0.9975` · `0` reverts |
| **Wide Pair Trunks** (`C_z = 256..512`) | `ESMFold2` (`48×C256`), `OpenDDE-v2` (`48×C512`), `Protenix v2` (`48×C256`), `RFD4`, `Mol-1` | `F` / `F+B` | **`1.38×` F / `2.28×` `F+B`** `ESMFold2` · **`1.54×`** `OpenDDE-v2` · **`5.87×`** `Protenix v2` · **`5.68×`** `RFD4` · **`5.10×`** `Mol-1` | `z_cos >= 0.9992`, bitwise deterministic `ESMFold2` `F+B` |
| **Ecosystem Kernels** (`Chai-1`, `RoPE3D`, `RFD4`, `ESM3`) | Pair merge, 3D RoPE, RMS-AdaLN, GeomAttn | `F` / `F+B` | **`16.4–17.8×`** `Chai-1` · **`6.27–6.38×`** `RoPE3D` · **`3.11×`** `RFD4` · **`2.68×`** `ESM3` · **`4.00×`** Diff `F+B` | Segmented `Pairformer` cuts tape `3.05×` (`0.0` drift) |

### 2.5 Datacenter GPUs: Hopper (`H100`, `sm_90a`) & Ampere (`A100`, `sm_80`)

Measured live on **NVIDIA H100 80 GB HBM3** and **NVIDIA A100 40/80 GB** with zero source patches:

| Workload | Mode | `H100 (sm_90a)` | `A100 (sm_80)` | Accuracy / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Pairformer (`C_z=128, L=256`)** | `F` | **`13.11×`** (`1.20 ms`) | **`11.62×`** (`3.18 ms`) | `z_cos >= 0.99994`, `s_cos = 0.99999` |
| **Pairformer (`C_z=256 / 512`)** | `F` | **`7.21× / 7.98×`** | **`8.46× / 8.40×`** | `z_cos >= 0.99989` |
| **Pairformer Differentiable (`C_z=128, L=128`)** | `F+B` | **`10.03×`** (`2.62 ms`) | **`6.68×`** (`2.57 ms`) | `dS_cos = 0.999996`, `dZ_cos >= 0.999967` |
| **`Boltz-2` 64-Block Pairformer (`L=234`)** | `F` / `F+B` | — | **`4.35×` F** (`109.7 ms`) · **`2.21×` `F+B`** (`502.9 ms`) | **`10.6–20.6×` less VRAM** (`5.45 / 2.82 GiB` vs. `58.0 GiB`, stock OOMs `L=286`) |
| **`Boltz-2` Fused `SINGLE_SEQ_FP32`** (`L=256`) | `F` (FP32 seq) | **`3.49×`** (`69.7 ms`) | **`2.91×`** (`118.7 ms`) | `cos >= 0.999995` |
| **`DiffusionTransformer`** (`C_s=768, L=256`) | `F` / `F+B` | **`8.58×` F** (`0.30 ms`) · **`7.72×` `F+B`** | **`9.90×` F** (`0.30 ms`) · **`3.38×` `F+B`** | `cos = 0.999977` · EDM CG `0.203 / 0.292 ms/step` (`0.0` drift) · `99.5%` bias hoist hits |
| **`AtomWindowAttn`** (`N=256, C_a=128`) | `F` | *(shared core)* | **`54.14×`** (`0.29 ms`) | `cos = 0.999993` |
| **`ESMC`** (`B=8, L=256`) | `F` | **`9.24–9.64×`** | **`8.47–9.11×`** | `cos = 0.99998` |
| **`ProteinMPNN`** (`L=202, K=48`) | `F` | **`33.2 ms`** | **`43.4 ms`** | **`1.0000`** token agreement (`lp_max <= 1.4e-6`) |
| **`Flash-IPA`** (`N=256 / 512`, FP32) | `F+B` | **`4.04×`** (`pair_N256`) · **`22.15×`** (`nopair_N256`) · **`1.53×`** (`pair_N512`) | Bit-exact deterministic (`det = 0.0`, `rel_l2 <= 3.4e-6`) | `det = 0.0` on both chips |
| **Sparse Graphs** (`knn` / `edge_attn` / `reduce`) | `F` / `F+B` | **`2.7–3.1×`** kNN · **`1.55×`** attn · **`14.7–29.5×`** reduce | **`2.2–3.4×`** kNN · **`2.5–3.5×`** attn · **`2.7–6.1×`** reduce | `rel_l2 <= 2.3e-7` |
| **Ecosystem Kernels** (`RoPE3D`, `Chai-1`, `ESM3`, `RFD4`) | `F` / `F+B` | **`3.05–15.64×`** | **`1.23–8.45×`** | `0` forbidden arch instructions |

---

## 3. Google Cloud TPU Benchmarks (`v6e-1`, Single 32 GiB Chip)

Pure-JAX Pallas Mosaic runs with zero C++ compilation. Uncheckpointed XLA runs out of memory on a 32 GiB `v6e` chip at every length `L=640..1024`; even against memory-checkpointed XLA, `ariax-formers` runs **2.9–5.2× faster** in differentiable `F+B` while fitting `L=1024` well inside 32 GiB HBM:

### 3.1 Full 48-Block AlphaFold 3 Pairformer (`C_z=128, C_s=384`)

| Sequence Length | Forward (`XLA → AFM`) | `F` Speedup | Design `F+B` (`XLA → AFM`) | `F+B` Speedup | `F+B` HBM (`XLA → AFM`) | Accuracy (`z / dz cos`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L=256–512`** | `112.7→67.2` .. `886.0→248.9 ms` | **`1.68–3.56×`** | `614.2→217.1` .. `4,351.6→840.4 ms` | **`2.83–5.18×`** | `3.58→2.99` .. `18.39→11.98 GiB` | `0.9991 / 0.9982` |
| **`L=640`** | `841.5 → 392.2 ms` | **`2.15×`** | `5,456.6 → 1,348.0 ms` | **`4.05×`** | `17.61 → 18.71 GiB` | `0.9977 / 0.9951` |
| **`L=768`** | `1,363.7 → 605.9 ms` | **`2.25×`** | `7,637.9 → 2,221.0 ms` | **`3.44×`** | `26.04 → 20.18 GiB` (**`-5.9 GiB`**) | `0.9988 / 0.9974` |
| **`L=896`** | `1,905.6 → 895.7 ms` | **`2.13×`** | `12,864.0 → 3,496.5 ms` | **`3.68×`** | `34.46 → 16.33 GiB` (**`-18.1 GiB`**) | `0.9999 / 0.9998` |
| **`L=1024`** | `2,658.5 → 1,661.4 ms` | **`1.60×`** | `19,293.7 → 6,569.5 ms` | **`2.94×`** | `40.82 → 21.31 GiB` (**`-19.5 GiB`**) | `0.9999 / 0.9998` |

For full-parameter training gradients (`argnums=all`, `L=384..640`), automatic routing speeds up `triattn_end` VJP **`2.37–3.85×`** and beats pure XLA Pairformer `F+B` by **`1.33–1.72×`** (`dz_cos >= 0.9998`, `dw_cos >= 0.9997`).

### 3.2 4-Block `MSAModule` (`S=64`) & 24-Block `DiffusionTransformer`

- **`MSAModule` (`F+B`, `L=256..640`):** **`1.37–1.91×` faster** across both AF3 and Boltz-2 op orderings while cutting HBM **`48–59%`** (`cos >= 0.99995`). At `L=384`, forward is **`1.34×`** faster (`17.4 ms`).
- **`DiffusionTransformer` (`B=1` & `B=5`, `L=384..1024`):** Runs 200 diffusion steps in **`0.26–0.59 s`** (`B=1`, up to **`2.54×` faster**) and **`0.49–3.30 s`** (`B=5` shared bias, up to **`1.51×` faster** F / **`1.54×`** `F+B`; `cos >= 0.999999`).
- **AF2 Evoformer (`L=384, C=128`):** `TriAttn` **`4.7×` F / `5.1×` `F+B`**, `TriMul` **`1.9–2.0×` F / `2.1–2.2×` `F+B`**, standalone `OPM` **`3.4×`**, with `10/10` masked OPM stability checks passing cleanly.

---

## 4. Apple Silicon Benchmarks (`Apple M5 Max`, 128 GB)

### 4.1 JAX Metal Kernels (`metaljax`)

| Kernel | Length | Forward (`Stock → AFM`) | `F` Speedup | `F+B` (`Stock → AFM`) | `F+B` Speedup | Accuracy (`F / grad cos`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TriAttn` (Flash)** | `L=128` | `2.28 → 0.24 ms` | **`9.55×`** | `3.15 → 0.53 ms` | **`6.00×`** | `0.999997 / >= 0.999997` |
| **`TriAttn` (Flash)** | `L=256` | `7.81 → 0.41 ms` | **`18.93×`** | `15.59 → 1.89 ms` | **`8.23×`** | `0.999997 / >= 0.999997` |
| **`TriAttn` (Flash)** | **`L=384`** | `24.19 → 0.89 ms` | **`27.10×`** | `49.16 → 4.93 ms` | **`9.97×`** | `0.999997 / >= 0.999997` |
| **`PairTransition`** | `L=256 / 384` | `2.45→0.57` / `4.89→1.05 ms` | **`4.28× / 4.65×`** | `4.66→1.37` / `11.20→2.64 ms` | **`3.40× / 4.25×`** | `0.999993 / 0.9997` |

Additional `L=256` AF2 sublayers on `M5 Max`: `TriMul` **`3.14–3.48×` F / `2.55–2.64×` `F+B`** (`cos = 0.999993`) and full `TriAttn` sublayers **`3.73–8.68×` F / `1.49–3.51×` `F+B`** (`cos = 0.999995`).

### 4.2 Native PyTorch MPS Operators (Zero `metaljax` Dependency)

Op-level benchmarks measured live on `M5 Max` (PyTorch MPS, zero `waitUntilCompleted` stalls):

| Native MPS Operator | Shape & Precision | Stock PyTorch MPS | `ariax-formers` MPS | Speedup | Parity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`mpnn_decode`** (32 steps, 1 CB) | `B=4, K=16, C=64` | `783.3 ms` | **`8.63 ms`** | **`90.75×`** | **`1.0000`** token agree (`cos = 1.0`) |
| **`trimul_in_pre`** | `M=65536, Cm=128` BF16 | `0.583 ms` | **`0.195 ms`** | **`2.99×`** | `cos = 1.000000` |
| **`esmc_attn`** (RoPE + LN) | `B=2, L=512, H=18, D=64` BF16 | `1.354 ms` | **`0.515 ms`** | **`2.63×`** | `cos = 0.999994` |
| **`flash_ipa_fwd`** (IEEE-FP32) | `N=128, H=12, C_z=64` FP32 | `0.361 ms` | **`0.213 ms`** | **`1.69×`** | `rel_l2 = 2.4e-8..8.8e-7` |
| **`triattn_fwd`** | `L=128 / 192, H=4, D=32` BF16 | `1.174 ms` (`L=128`) | **`1.100 ms`** (`L=128`) | **`1.07× / 1.19×`** | `cos = 1.000000` |

---

## 5. Test Environments & Practical Notes

- **NVIDIA Blackwell (`sm_120a`):** RTX PRO 6000 (`96 GB`) & RTX 5090 (`32 GiB`), CUDA `13.0`, PyTorch `2.14.1+cu130`, JAX `0.11.2`. (`Boltz-2` `64×C128`, `OpenFold3`, `Protenix v2`, `OpenDDE-v2`, `ESMFold2-Fast`, `ESMC-600M`, and `ESM2-3B` ran on RTX PRO 6000; AF2, `BindCraft2`, `ColabDesign`, JAX binder loops, and `SINGLE_SEQ_FP32` ran on RTX 5090.)
- **NVIDIA Hopper & Ampere (`sm_90a` / `sm_80`):** H100 `80 GB` & A100 `40/80 GB`, CUDA `12.9`, PyTorch `2.11.0+cu129`.
- **Google Cloud TPU:** Single Cloud TPU `v6e-1` (`31.24 GiB`), JAX `0.11.2`, `libtpu 0.0.48.1`.
- **Apple Silicon:** Mac Studio `M5 Max` (`128 GB`), `metaljax 0.11.9`, PyTorch `2.16.0` MPS.
- **Practical configuration notes:**
  - Set `AFM_ESMC_RESIDENCY=staged` on `Biohub ESMFold2-Fast` to cut peak VRAM by `-11.82 GiB` (`52.41 → 40.59 GiB` alloc).
  - Use `AFM_PRECISION=fast` + `AFM_W8=esmc|diff|all` when you want `~2×` weight compression (`W8A16`) for memory capacity; keep default `exact` BF16 for maximum GEMM speed on Blackwell.
  - Native kernels for Blackwell Datacenter (`sm_100a`: `B200` / `GB200`) are **Planned** for a future release; jobs fail open cleanly to stock PyTorch/JAX today. See [Hardware Matrix](HARDWARE_MATRIX.md) for per-chip coverage.
  - For disk slab caching (`AFM_SLAB_CACHE_DIR`), resident model serving (`ariax-formers serve`), and optional multi-arch Linux CUDA binary wheels (`libariax_formers_core_sm{80,86,89,90a,120a}.so.3`), see [Advanced Usage](ADVANCED_USAGE.md).
- **Compiler hygiene:** **`LOCAL:0`** (`0 B` register spills) across all **`3,817 / 3,817`** compiled `sm_120a` functions (up from `3,222` in the initial build), with `pf_single_fp32` at `LOCAL:0, STACK:0`, bounded static stack frames (`<= 256 B`), **`163/163`** sparse-edge kernels and **`55/55`** ecosystem kernels at `0 B` spills, and zero forbidden newer-arch instructions on `sm_80` and `sm_90a`.
- **Reproducing locally:** Run any upstream command or `afm_torch.convert(..., verify=True)` script once normally (with `AFM_VERBOSE=1`) and once with `AFM_DISABLE=1` to measure speedups and accuracy directly on your hardware.
