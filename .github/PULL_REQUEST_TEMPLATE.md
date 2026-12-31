## Summary

<!-- Briefly describe what this PR changes and why. Link any related issue. -->

## Type of Change

- [ ] Bug fix
- [ ] Kernel / performance optimization
- [ ] Plugin / model compatibility (`convert()` or Layer-2 module plugin)
- [ ] Documentation / tests / packaging

## Hardware & Environment Tested

<!-- List the exact hardware and environment you tested on (e.g. CPU only, RTX 5090 + CUDA 12.8 + PyTorch 2.7, TPU v6e-1 + JAX 0.12, M5 Max macOS 15). -->

- **Hardware / OS:**
- **CUDA / Metal / TPU runtime:**
- **Python / PyTorch / JAX versions:**

## Verification & Repro

<!-- Paste the test/benchmark command(s) you ran. -->

```bash
# e.g. pytest -q tests/...
```

### Mathematical Parity *(for kernel / plugin changes — delete if N/A)*

| Op / Model | Shape(s) & Masks | Forward (`cos` / `rel_l2` / RMSD) | Backward (`cos` / `rel_l2`) | Determinism (`det_max_abs`) |
| :--- | :--- | :--- | :--- | :--- |
| | | | | |

### Speed & Peak Memory *(for performance changes — delete if N/A)*

| Workload | Baseline (`AFM_DISABLE=1`) | This PR | Speedup / Peak VRAM Delta |
| :--- | :--- | :--- | :--- |
| | | | |

## Helpful Review Checklist

- [ ] CPU unit tests / hygiene checks pass (`pytest -q tests/test_cross_backend_hygiene.py`, `ruff check`)
- [ ] Preserves zero eager `torch`/`jax`/`numpy` imports at `import ariax_formers`
- [ ] Fails open cleanly on unsupported shapes, dtypes, masks, or hardware
- [ ] Default precision stays exact (`BF16 -> FP32` / IEEE-FP32 geometry); any approximate mode is opt-in
- [ ] New files include `SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2` and comply with `LICENSE` & `AGENTS.md`
- **AI tools used (if any):** *(list tool/model, or "none"; must comply with `AGENTS.md`)*
