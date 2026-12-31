# Case Study: `Protein-Hunter` in 84 Lines of Python vs. a 6.7 MB C++/CUDA Rewrite

![Protein-Hunter 90-fold campaign and A100 Boltz-2 bakeoff](assets/protein_hunter_campaign.png)

When teams try to speed up iterative binder-design pipelines like `Protein-Hunter`, they often face an ugly choice: live with slow stock PyTorch, or rewrite the entire pipeline in thousands of lines of custom C++/CUDA — giving up PyTorch autograd, custom biophysical losses, and easy checkpoint swaps in the process.

With `ariax-formers`, an **84-line Python integration** on top of unmodified `Protein-Hunter` (zero custom CUDA, zero forks of `Boltz-2`):

- **Speeds up the identical Python design loop by `2.4×`** (`47.67 → 19.84 s`) and **`SolubleMPNN` by `5.0×`** — matching stock BF16 within **`0.0618 Å`** complex Cα RMSD.
- **Matches a `~6.7 MB` C++/CUDA rewrite's exact-precision design loop** (`174.47 s` vs. `182.67 s` across 90 folds + 80 MPNN redesigns on RTX 5090, **`1.988 s`** per steady-state cycle) while using **`25%` less VRAM** and preserving full PyTorch flexibility.
- **Cuts A100 `Boltz-2` backpropagation memory by `10.6–20.6×`** while running **`4.35×` faster forward** and **`2.21×` faster `F+B`** than stock PyTorch.

---

## 1. Full 90-Fold Binder Campaign on RTX 5090

**Workload:** 10 binder designs × 8 redesign cycles against PD-L1 (`L=202`, 3 recycles, 200 diffusion steps, 1 sample/cycle). Each design performs 1 initial fold plus 8 `SolubleMPNN`-redesigned cycles — **`90` total folds + `80` MPNN calls**.

| Setup (`10×8` Campaign, RTX 5090) | Precision | Design Loop | Warm Fold | 200-Step Diffusion | MPNN | Steady-State Cycle | Peak VRAM | Median Best pLDDT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `Protein-Hunter`** *(projected from `2×4`)* | FP32 | `~739 s` | `6.03 s` | `4.58 s` | `1,984 ms` | `8.46 s` | `6.0 GiB` | — |
| **`ariax-formers` (`+84` LOC Python)** | Exact BF16→FP32 | **`174.47 s`** | **`1.85 s`** | **`1,446 ms`** | **`49.6 ms`** | **`1.988 s`** | **`4.0 GiB`** | **`0.935`** |
| **`ProteinHunters-CUDA --exact`** (C++/CUDA rewrite) | INT8 weights, FP32 | `182.67 s` | `1.88 s` | — | `123.7 ms` | `2.044 s` | `5.4 GiB` | `0.922` |
| **`ProteinHunters-CUDA --no-fp8`** | INT8 weights, FP16/BF16 | `69.83 s` | `0.62 s` | — | `123.4 ms` | `0.790 s` | `5.8 GiB` | `0.922` |
| **`ProteinHunters-CUDA` default** | INT8 weights, FP16+FP8 | `69.89 s` | `0.62 s` | — | `123.3 ms` | `0.792 s` | `5.8 GiB` | `0.913` |

- **Zero native declines across the entire campaign:** `19,557` native kernel dispatches (`0` declined) and `17,910` CUDA Graph replays (`0` evictions).
- **Draw-matched accuracy:** Across 1,003 identical noise draws (`L=202`), `ariax-formers` matches stock BF16 within **`0.0618 Å`** complex Cα RMSD, `0` interface clashes, and **`1.0000`** greedy `SolubleMPNN` token agreement.

### Isolating the Kernel Speedup (`2×4` Same-Code Ablation)

To separate Python cleanup (keeping MPNN resident instead of spawning a subprocess every cycle) from the `ariax-formers` kernels themselves, we ran a controlled `2×4` ablation (`10` folds + `8` MPNN calls) on the **exact same `+84`-line Python checkout** with `AFM_DISABLE=1` vs. enabled:

| Arm (`2×4` Ablation, RTX 5090) | Total Wall | Design Loop | Warm Fold | Trunk / Diffusion | MPNN | Peak VRAM | What Changed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arm 0 — Stock** (`0` LOC) | `94.62 s` | `79.67 s` | `6.03 s` | `1.26 / 4.58 s` | `1,984 ms` | `6.0 GiB` | Unmodified `Protein-Hunter` |
| **Arm 2 — Hygiene** (`+18` LOC + `afm`) | `50.48 s` | `35.68 s` | `1.90 s` | `0.21 / 1.54 s` | `1,989 ms` | `4.0 GiB` | Inference mode + BF16 (MPNN still subprocess) |
| **Arm 3-NoAFM** (`+84` LOC, `AFM_DISABLE=1`) | `62.49 s` | `47.67 s` | `4.51 s` | `0.80 / 3.58 s` | `245.7 ms` | `4.0 GiB` | Same Python code, resident MPNN, stock PyTorch |
| **`Arm 3-Exact`** (`+84` LOC + `afm exact`) | **`34.77 s`** | **`19.84 s`** | **`1.89 s`** | **`0.20 / 1.54 s`** | **`49.5 ms`** | **`4.0 GiB`** | **Same Python code + `ariax-formers` kernels** |

On identical Python code (`Arm 3-Exact` vs. `Arm 3-NoAFM`), `ariax-formers` accelerates the design loop **`2.40×`**, warm folds **`2.38×`**, and `SolubleMPNN` **`4.96×`**.

---

## 2. Datacenter A100 80 GB Results vs. Stock PyTorch

Measured directly on an **NVIDIA A100 80 GB PCIe** (`sm_80`, zero FP8, TF32 off) against matched stock PyTorch baselines on the same GPU:

| Workload (A100 80 GB, Exact BF16→FP32) | Stock PyTorch | `ariax-formers` (Python) | Speedup / Memory Win |
| :--- | :---: | :---: | :--- |
| **`Boltz-2` 64-Block Pairformer Forward (`L=234`)** | `477.4 ms` | **`109.7 ms`** | **`4.35×` faster** |
| **`Boltz-2` 64-Block Pairformer Backprop (`L=234`)** | `1,111.2 ms` (`58.0 GiB`; **OOM at `L=286`**) | **`502.9 ms`** (`5.45 GiB`) · **`564.3 ms`** (`2.82 GiB` min) | **`2.21×` faster** & **`10.6–20.6×` less VRAM** |
| **Warm `Boltz-2` Fold (`L=234`, 3 rec, 200 steps)** | `15.13 s` (`9.64 GiB`) | **`4.80 s`** (`3.43 GiB`) | **`3.15×` faster** & **`2.8×` less VRAM** |
| **`Protein-Hunter` 200-Step Diffusion** | — | **`2.257 s`** *(down `-12.3%` from `2.574 s`)* | `5,698` native dispatches (`0` declined) |
| **`SolubleMPNN` (`L=202`)** | `223–1,984 ms` | **`43.4 ms`** *(A100)* / **`32.7 ms`** *(RTX 5090 kernel)* | **`5.1–45.7×` faster** than eager/subprocess |

---

## 3. What the 84 Lines of Python Actually Do

Zero changes were made to `pipeline.py` or `Boltz-2` model code. Because unmodified `Protein-Hunter` leaves `Boltz-2` in training/FP32 mode and spawns a fresh Python subprocess for every MPNN redesign step, the external benchmark patch simply cleans up two pipeline bottlenecks:

| Patch Level | Net Python Edits | What It Changes |
| :--- | :---: | :--- |
| **Arm 0 — Stock** | `0` LOC | Unmodified `Protein-Hunter` (`AFM_DISABLE=1`) |
| **Arm 2 — Inference Hygiene** | **`+18` LOC** | Calls `model.eval()`, `torch.no_grad()`, and BF16 `torch.autocast` during inference, plus a free-VRAM guard on cache cleanup |
| **Arm 3 — Resident MPNN** | **`+84` LOC** | Keeps `LigandMPNN`/`SolubleMPNN` resident in-process (letting `ariax-formers` accelerate MPNN directly) and caches invariant target/MSA/CCD features across redesign cycles |

---

## Takeaway

You do not need a `~6.7 MB` C++/CUDA rewrite to get near-hardware-limit binder-design throughput. Eighty-four lines of clean Python plus `ariax-formers` deliver **`2.4×` faster loops**, **`5×` faster MPNN**, and **`10–20×` lower A100 backpropagation memory** — while keeping full PyTorch autograd, custom biophysical losses, and standard `boltz` checkpoints untouched.

---

### Test Environment

- **Hardware:** NVIDIA RTX 5090 (`sm_120a`, 32 GB, 500 W) and NVIDIA A100 80 GB PCIe (`sm_80`, 300 W).
- **Baselines:** `yehlincho/Protein-Hunter` (`a3e048e`) + `ariax-formers` vs. `yehlincho/ProteinHunters-CUDA` (`9c6ffe7`).
- **Memory units:** RTX 5090 VRAM figures convert exact `MiB` telemetry (`4,112 MiB` = `4.0 GiB`, `5,505 MiB` = `5.4 GiB`, `6,186 MiB` = `6.0 GiB`).
