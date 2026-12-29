# Case Study: `Protein-Hunter` in 84 Lines of Python vs. a C++/CUDA Rewrite

> **Hardware:** NVIDIA RTX 5090 (`sm_120a`, 32 GB, 500 W) · NVIDIA A100 80 GB PCIe (`sm_80`, 300 W, zero FP8)  
> **Baselines:** `yehlincho/Protein-Hunter` (`a3e048e`) + `ariax-formers` vs. `yehlincho/ProteinHunters-CUDA` (`9c6ffe7`, `~6.7 MB` C++/CUDA + forked Python)  
> **License:** `LicenseRef-AriaxBio-SAL-1.1`

![Protein-Hunter 90-fold campaign bakeoff](assets/protein_hunter_campaign.png)

Adding **84 net lines of Python** to unmodified `Protein-Hunter` (zero custom CUDA, zero edits to `pipeline.py` or `boltz_ph/src/boltz/`) and activating `ariax-formers` beats `ProteinHunters-CUDA --exact` across a full 90-fold RTX 5090 campaign (**`174.47 s`** vs. `182.67 s` — **`1.047×` faster**, sub-2s **`1.988 s`** steady-state cycle, **`25%` less VRAM**, **`0.0618 Å`** draw-matched RMSD) and beats it on A100 `Boltz-2` Pairformer Forward (**`1.81×`**) and Differentiable `F+B` (**`1.34×`**) — while keeping full PyTorch autograd, custom losses, and standard checkpoints intact.

---

## 1. RTX 5090 Campaign Benchmark (`10×8` = 90 Folds + 80 MPNN)

**Workload:** 10 designs × 8 cycles against PD-L1 (`L=202`, `3` recycles, `200` diffusion steps, `1` sample/cycle, distinct seeds). At campaign scale, one-time Python/Lightning startup (`~13.5 s`) is amortized across all 90 folds (vs. `1.37 s` C++ startup).

| Arm (`10×8` on RTX 5090 `500 W`) | Precision | Design Loop (s) | Warm Fold (s) | 200-Step Diff (s) | MPNN (ms) | SS Cycle (s) | Peak VRAM | Med Best pLDDT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `Protein-Hunter`** *(proj. from `2×4`)* | FP32 | `~739` | `6.029` | `4.577` | `1,984.0` | `8.46` | `6,186 MiB` | — |
| **`Arm 3-Exact`** (`+84` LOC + `ariax-formers`) | Unquant. BF16→FP32 | **`174.47`** | **`1.854`** | **`1.446`** | **`49.6`** *(`32.7` kernel)* | **`1.988`** | **`4,112 MiB`** | **`0.935`** |
| **`Arm 4a-Exact`** (`PH-CUDA --exact`) | INT8 wts, FP32 | `182.67` | `1.875` | — | `123.7` | `2.044` | `5,505 MiB` | `0.922` |
| **`Arm 4a-NoFP8`** (`PH-CUDA --no-fp8`) | INT8 wts, f16/bf16 | `69.83` | `0.623` | — | `123.4` | `0.790` | `5,959 MiB` | `0.922` |
| **`Arm 4b-Default`** (`PH-CUDA` default) | INT8 wts, f16+FP8 | `69.89` | `0.623` | — | `123.3` | `0.792` | `5,961 MiB` | `0.913` |

- **Final `10×8` live telemetry (`Arm 3-Exact`):** **`174.47 s`** design loop (**`1.047×` faster** than `PH-CUDA --exact` `182.67 s`), sub-2s steady-state cycle **`1.988 s`** (vs. `2.044 s`), warm fold **`1,854 ms`**, 200-step diffusion **`1,446 ms`** (down **`-95 ms/fold`** from `1,541 ms`), **`19,557` dispatched / `0` declined**, `pairformer_fwd = 450` (`0` trunk `pair_only_fwd`), **`9` CUDA Graph captures (`17,910` replays, `0` evictions)**, and median best pLDDT **`0.935`**.
- **Draw-matched fidelity (`L=202`, `1,003` identical noise draws):** `Arm 3-Exact` matches stock BF16 within **`0.0618 Å`** complex Cα RMSD, **`0.0`** interface clashes, and **`1.000000`** greedy `SolubleMPNN` token agreement (`log_probs max_abs = 1.0e-5`).

### `2×4` Ablation Ladder (Separating Python Hygiene from `ariax-formers` Kernels)

| Arm (`2×4` on RTX 5090, `10` Folds + `8` MPNN) | Wall (s) | Design Loop (s) | Warm Fold (s) | Trunk / Diff (s) | MPNN (ms) | Peak VRAM | Telemetry |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arm 0 — Stock** (`0` LOC) | `94.62` | `79.67` | `6.029` | `1.262 / 4.577` | `1,984.0` | `6,186 MiB` | Stock baseline |
| **Arm 2 — Hygiene** (`+18` LOC + `afm`) | `50.48` | `35.68` | `1.903` | `0.205 / 1.541` | `1,988.7` | `4,112 MiB` | Subprocess MPNN = `51%` of cycle |
| **Arm 3-NoAFM** (`+84` LOC, `AFM_DISABLE=1`) | `62.49` | `47.67` | `4.514` | `0.795 / 3.583` | `245.7` | `4,112 MiB` | Pure-Python hygiene + resident eager MPNN |
| **`Arm 3-Exact`** (`+84` LOC + `afm exact`) | **`34.77`** | **`19.84`** | **`1.894`** | **`0.202 / 1.539`** | **`49.5`** | **`4,112 MiB`** | **`mpnn=8`, `99.5%` bias hoist (`1,990/2,000`), `0` declined** |

- **Kernel lift over identical `+84` LOC Python (`Arm 3-Exact` vs. `Arm 3-NoAFM`):** **`2.40×`** faster design loop, **`2.38×`** faster warm fold, and **`4.96×`** faster `SolubleMPNN` (with the final `v0.1.0` diffusion schedule cutting 200-step diffusion a further `-95 ms/fold` to `1,446 ms` in the `10×8` campaign above).

---

## 2. A100 80 GB Benchmark (Zero FP8, TF32 Off)

Measured on Ampere `A100 80 GB PCIe` (`sm_80`, `300 W`, TF32 off), matching `ProteinHunters-CUDA`'s published A100 reference setup:

| Workload (`A100 80 GB PCIe`, zero FP8) | Stock PyTorch | `ProteinHunters-CUDA` | **`ariax-formers` (Python)** | Speedup / Memory |
| :--- | :---: | :---: | :---: | :--- |
| **`Boltz-2 64×C128` Pairformer `F` (`L=234`)** | `477.4 ms` | `199.0 ms` *(pub)* | **`109.7 ms`** (`118.7 ms` `SINGLE_SEQ_FP32`) | **`1.81×` faster than PHC** (`4.35×` vs. Stock; `2.91×` `SINGLE_SEQ_FP32`, `cos = 0.99999998`, `0 B` spills) |
| **`Boltz-2 64×C128` Differentiable `F+B` (`L=234`)** | `1,111.2 ms` (`58.0 GiB`; **OOM `L=286`**) | `673.0 ms` *(pub)* | **`502.9 ms`** (`5.45 GiB`) / **`564.3 ms`** (`2.82 GiB`, `det=0.0`) | **`1.34×` faster than PHC**, **`10.6–20.6×` less VRAM than Stock** |
| **`Protein-Hunter` 200-Step `diffusion_sample`** | — | — | **`2.257 s`** *(down from `2.574 s`)* | **`-12.3%` faster diffusion** (`5,698` dispatched / **`0` declined**, `3` CG captures, `1,592` replays, `0` trunk `pair_only_fwd`) |
| **`SolubleMPNN` (`L=202`)** | `~223–1,984 ms` | `154.8–160.7 ms` *(live `cf-mpnn`)* | **`43.4 ms`** *(A100)* / **`32.7 ms`** *(5090)* | **`3.6×` faster on A100** (`3.8×` on 5090) |
| **Warm `L=234` `Boltz-2` Fold (`3` rec, `200` steps)** | `15.13 s` (`9.64 GiB`) | `0.883 s` *(live INT8 `cf-af3`)* | `4.80 s` (`3.43 GiB`, `99.5%` bias hoist) | **`3.15×` faster & `2.8×` less VRAM vs. Stock** |

---

## 3. What the 84 Lines of Python Change

Every arm builds cleanly on untouched `yehlincho/Protein-Hunter @ a3e048e`:

| Arm | Net Python Edits | Change Summary |
| :--- | :---: | :--- |
| **Arm 0 — Stock** | `0` LOC | Unmodified `Protein-Hunter` (`AFM_DISABLE=1`) |
| **Arm 1 — `ariax-accel`** | `0` LOC | Unmodified `Protein-Hunter` under `ariax-accel` (stock leaves Boltz-2 in training/FP32 mode, so Pairformer/Diffusion fail open to stock) |
| **Arm 2 — Hygiene** | **`+18` LOC** | `boltz_ph/design.py` (`+6` LOC optional `afm.activate()`) + `boltz_ph/model_utils.py` (`+12` LOC: `eval().requires_grad_(False)`, `torch.no_grad()`, BF16 autocast, `activation_checkpointing=bool(grad_enabled)`, `guidance_update` fix, 10% free-VRAM guard on `clean_memory()`) |
| **Arm 3-NoAFM** | **`+84` LOC** | Arm 2 + resident in-process `LigandMPNN/wrapper.py` (standard `from LigandMPNN import model_utils` so `MpnnPlugin` hooks directly) + target/MSA/CCD cycle cache, run with `AFM_DISABLE=1` |
| **Arm 3-Exact** | **`+84` LOC** | Identical `+84` LOC Python checkout with `ariax-formers` default exact BF16→FP32 enabled |

---

## 4. Summary

- **Beats `ProteinHunters-CUDA --exact` at campaign scale:** **`174.47 s`** vs. `182.67 s` (**`1.047×` faster**; sub-2s **`1.988 s`** vs. `2.044 s` steady-state cycle; warm fold **`1.854 s`**, 200-step diffusion **`1,446 ms`**, `-95 ms/fold`), **`25%` less VRAM** (`4,112` vs. `5,505 MiB`), **`19,557` dispatched / `0` declined** (`9` CUDA Graph captures, `17,910` replays, `0` evictions), **`2.49×` faster MPNN e2e / `3.77×` faster kernel** (`49.6 / 32.7 ms` vs. `123.7 ms`), higher median best pLDDT (**`0.935`** vs. `0.922`), and **`0.0618 Å`** draw-matched complex Cα RMSD.
- **Beats `ProteinHunters-CUDA` on A100 `Boltz-2` Pairformer (`1.81×` `F`, `1.34×` `F+B`) & accelerates A100 diffusion (`-12.3%`):** Cuts `F+B` VRAM by **`10.6–20.6×`** vs. stock PyTorch (`5.45 / 2.82 GiB` vs. `58.0 GiB`, where stock OOMs at `L=286`) with `det = 0.0`, while A100 `Protein-Hunter` `diffusion_sample` drops `2.574 → 2.257 s` (`5,698` dispatched / `0` declined, `3` captures / `1,592` replays).
- **Zero C++ rewrite, zero model forks:** `+84` lines of Python instead of a `~6.7 MB` C++/CUDA codebase — preserving unmodified PyTorch autograd, custom biophysical losses, and arbitrary `boltz` checkpoints.
