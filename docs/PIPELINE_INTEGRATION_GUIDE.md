# Pipeline Integration Guide

> A practical playbook for **protein engineers** and **AI coding agents** integrating `ariax-formers` into structure-prediction, binder-design, or protein language model repositories.

`ariax-formers` separates clean, explicit library calls (**Tier 1**) from zero-code drop-in acceleration (**Tier 2**). It accelerates only neural-network math — never hijacking CLI parsing, YAML configs, subprocesses, or pipeline RNG state:

| Tier | Entry Points | When to Use |
| :--- | :--- | :--- |
| **Tier 1 — Direct Kernels & `convert()`** | `ariax_formers.torch.convert()`, `ariax_formers.torch.{ops,ipa_ops,sparse_edge_ops}`, `ariax_formers.af2`, `ariax_formers.jax.*` | Your own pipelines, custom forks, binder-design loops, or differentiable training/hallucination (`F+B`) |
| **Tier 2 — Zero-Patch Module Shims** | `ariax-formers activate`, `ariax-accel <cmd>`, `afm.activate()` | Unmodified tools like `boltz predict`, `protenix`, `colabfold_batch`, or inference scripts (`eval` + `no_grad` + BF16) |

### Preventing Double-Patching in Direct-Integration Repos

If your repo calls `ariax-formers` directly (Tier 1) and users may run it inside a virtualenv where `ariax-formers activate` is turned on, declare explicit API ownership in your package root `__init__.py` **before importing model submodules** so the `.pth` autoloader yields cleanly:

```python
# your_package/__init__.py — BEFORE importing model submodules

# 1. Opt out your own package (e.g. a bindcraft, boltz, or chai_lab fork)
__ariax_formers_explicit_api__ = 1

# 2. If your repo wraps an external pip package (e.g. colabdesign, boltz, protenix),
#    also list the wrapped package root(s) — or "*" to yield all Tier-2 auto-hooks:
__ariax_formers_explicit_api_targets__ = ("colabdesign",)
```

- `__ariax_formers_explicit_api_targets__` suppresses only the `.pth` autoloader (`ariax-formers activate`) — explicit calls like `ariax_formers.plugins.get_plugin("colabdesign").patch()` still work if your repo opts into a plugin on one backend (e.g. CUDA) while using custom Tier-1 bridges on others (Apple Silicon Metal or Cloud TPU).
- For compatibility with pre-`1.1.0` installs or scripts that import the wrapped package before yours, also call `get_plugin(<name>).unpatch()` if that plugin is already active before installing your own hooks.
- To disable hooks across an entire virtualenv or single command, use `ariax-formers deactivate` or `AFM_DISABLE=1`.

---

## 1. Tier-1 Recipes (Recommended for Your Own Repos)

### 1.1 PyTorch Model Conversion (`convert(model, verify=True)`)

Works on eligible Pairformer, FoldingTrunk, MSAModule, single-gated DiffusionTransformer, and BoltzGen modules — including custom subclasses and fine-tuned weights. On CUDA, converted modules accelerate both forward inference and differentiable `F+B`; on Apple Silicon MPS, structural `convert()` is inference-only for general models while enabling frozen-weight differentiable `ESMFold2` `C_z=256` pair-only `F+B` via checkpointed native Metal backward kernels (dedicated MPS backward ops are also available directly — see §1.2):

```python
import torch
import ariax_formers.torch as afm_torch
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats

# 1. Always call model.eval() BEFORE inspect_model() / convert()
#    (training-mode modules are safely skipped as trainable_fail_open)
model.eval()

# 2. Optional dry-run check (modifies nothing)
for desc in afm_torch.inspect_model(model):
    print(desc.path, desc.module_type, desc.status, desc.reason)

# 3. Convert eligible modules with first-call numerical verification
report = afm_torch.convert(
    model,
    mode="auto",                 # "auto" | "exact" | "bf16" | "fast_mxfp8" | "fast_fp8_f16" | "comp_storage" | "inference"
    verify=True,                 # checks numerical parity on first call; auto-reverts on mismatch
    vram_tape_budget_gb="auto",  # controls CUDA F+B gradient VRAM (e.g. 0.0, "auto", 4.0, 10.0)
)
print(report.summary())

# 4. Run inference (for CUDA F+B, drop torch.no_grad())
reset_dispatch_stats()
with torch.no_grad():
    out = model(batch)

# 5. Confirm real accelerator hits (check cuda_kernel_hits / mps_kernel_hits, not just native_hits)
print(afm_torch.conversion_stats(model))
print(get_dispatch_stats())

# 6. Restore original PyTorch modules anytime
afm_torch.unconvert(model)
```

### 1.2 PyTorch Direct Kernels (`ops`, `ipa_ops`, `sparse_edge_ops`, `mpnn`)

Call direct ops inside custom trunks, 3D geometry layers, sparse kNN graphs, or sequence-design loops. The packed-slab Pairformer snippet below is **CUDA-only** (`pack_ref_slab()` and reference-slab paths raise `RuntimeError` on MPS). For complete signatures, enum flags, shapes, and runnable examples, see the **[Kernel API Reference](KERNEL_API_REFERENCE.md)**.

```python
import ariax_formers as afm
import ariax_formers.torch as afm_torch
from ariax_formers.torch import ops, ipa_ops, sparse_edge_ops

# Trunk & PLM direct ops (CUDA packed-slab path; pack once per checkpoint)
tf = 4
slab = afm_torch.pack_pairformer_slab(
    weights_dict, device=z.device, model_kind=int(ops.ModelKind.AF3), op_flags=op_flags,
    n_blocks=n_blocks, c_z=c_z, c_z_mid=c_z_mid, c_s=c_s, c_m=0,
    h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s, h_m=0, d_m=0, trans_factor=tf,
)
ws = afm_torch.allocate_cublas_workspace(z.device)
s_out, z_out, _tape = ops.pairformer_fwd(
    s, z, seq_mask, pair_mask, slab, ws, int(ops.ModelKind.AF3), op_flags,
    n_blocks, c_z_mid, h_tri, d_tri, h_s, d_s, c_z * tf, c_s * tf,
    1e-5, -1e6, True, True,
)
# Also available on CUDA: pair_only_fwd, pairformer_bwd, msa_module_fwd,
#                         diff_transformer_fwd, esm2_forward, pf_grad_apply_v1

# Standalone Flash-IPA (exact IEEE-FP32 geometry; CUDA F+B, plus independent MPS forward & ipa_bwd_v2)
# Note: is_native_ipa_available() checks CUDA registration only.
if ipa_ops.is_native_ipa_available():
    out_s, out_pts, out_norm, out_pair = ipa_ops.invariant_point_attention(
        q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias=pair_bias, z=z, mask=mask
    )

# Standalone Sparse kNN, Edge-Attention & Segmented-Reduce
# Note: is_native_sparse_edge_available() checks CUDA registration; Apple Silicon MPS routes independently.
if sparse_edge_ops.is_native_sparse_edge_available():
    nbr_idx, nbr_dist, nbr_mask, rbf, uvec = sparse_edge_ops.edge_knn_build(coords, mask_q=mask, k=48)
    attn_out = sparse_edge_ops.edge_attention(q, k, v, nbr_idx, edge_bias=edge_bias, nbr_mask=nbr_mask)
    agg = sparse_edge_ops.edge_message_reduce(nodes, nbr_idx, edge_feat=edge_feat, gate=gate, nbr_mask=nbr_mask, reduce_op="sum")

# ProteinMPNN / SolubleMPNN / LigandMPNN (PyTorch shim or JAX XLA FFI)
afm.patch_target("mpnn")
# In JAX: from ariax_formers.jax import mpnn_ops; mpnn_ops.ensure_mpnn_ffi_registered()
```

### 1.3 JAX Direct AF2 Runtime (`ariax_formers.af2`)

Use `ariax_formers.af2` in owned JAX pipelines (AlphaFold 2, ColabDesign, BindCraft2, or custom hallucination loops) across CUDA, Cloud TPU, and Apple Metal without eagerly importing `jax`:

```python
from ariax_formers import af2

# On Apple Silicon Macs, configure Metal before importing jax
if af2.metal_requested():
    af2.get_metal_af2_backend().configure_before_jax()

bindings = af2.Af2ModelBindings(layer_stack=layer_stack, modules=modules, prng=prng)
runtime = af2.create_runtime(backend="auto", precision="exact", bindings=bindings)

# Pack weights once per checkpoint (never repack inside recycle loops)
slabs = runtime.prepare_weights(
    params=params,
    model_config=model_config,
    model_family="multimer",
    require_grad=True,
    state_lengths=state_lengths,
)

# Scope bindings, TPU remat policy, and CUDA tape sizing around JIT tracing
with runtime.trace_context(state_lengths=state_lengths):
    compiled = jit_step(params, slabs, batch)

# Include runtime.fingerprint()["sha256"] in your persistent compile-cache key
```

For lower-level CUDA JAX dispatch, `ariax_formers.jax` also exports `ensure_trunk_registered()` and the `try_run_native_*` stack helpers.

> **Multi-trajectory CUDA memory & tape-pool lifecycle:** On multi-trajectory CUDA design+validation campaigns, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` before importing `jax` to prevent `GPU_0_bfc` fragmentation across varying sequence lengths and stages. Calling `af2.release_external_tape_pool()` bumps the native VMM epoch (failing closed on stale captured graphs) and calls `jax.clear_caches()` by default (`clear_jax_caches=True`); discard and rebuild any externally retained compiled executable handles (e.g., from `jax.jit(...).lower(...).compile()`) after release.

---

## 2. Tier-2 Zero-Patch Acceleration & Inference Best Practice

Tier-2 attaches cleanly at neural-network module boundaries across **22 registered plugins**:

- **17 PyTorch plugins** (enabled by default on NVIDIA CUDA and Apple Silicon MPS; opt out on Mac via `AFM_MPS=0` or `AFM_BACKEND=cpu`): `bioemu2`, `boltz2`, `boltzgen`, `chai1_eager`, `esmc`, `esmfold2`, `hf_esmfold`, `ipa_models`, `mol1`, `mpnn`, `opendde`, `openfold3`, `promera2`, `protenix`, `rf3_rfd3`, `rfd4_proteina`, and `sparse_models`. *(All except `sparse_models` activate automatically on import; call `afm.patch_sparse_models()` after loading sparse-graph modules.)*
- **5 JAX plugins** (CUDA, Cloud TPU, and Apple Metal where supported): `alphafold2`, `alphafold3`, `bindcraft2`, `colabdesign`, and `colabfold`.

Standard inference tools like `boltz predict` accelerate automatically. Scripts that accidentally leave training mode, autograd, or FP32 active on inference-only shims — like unmodified stock `Protein-Hunter` — safely **fail open** to stock PyTorch or JAX without breaking anything.

Wrap inference calls in ~5 lines to unlock full speed:

```python
import torch

model.eval()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model(batch)
```

*(Use `torch.no_grad()` instead of `torch.inference_mode()` if downstream code mutates output tensors in place. Turn persistent activation off anytime with `ariax-formers deactivate`, or bypass once with `AFM_DISABLE=1`.)*

---

## 3. Why Didn't My Script Accelerate?

Run once with `AFM_VERBOSE=1` and inspect `conversion_stats(model)` and `get_dispatch_stats()`. Almost every silent stock run has one of these seven causes:

| Symptom / Decline Reason | Cause | Fix |
| :--- | :--- | :--- |
| No banner with `AFM_VERBOSE=1` | Hook not installed in this virtualenv, or `AFM_DISABLE=1` is set | Run `ariax-formers doctor`, then `ariax-formers activate` (or wrap with `ariax-accel --verbose`). |
| `model.training == True` | `model.eval()` wasn't called before `convert()` or before an inference-only Tier-2 shim | Call `model.eval()` **before** `inspect_model()` / `convert()` and inference (calling `eval()` afterward does not retroactively wrap skipped modules). |
| `grad_enabled` / `requires_grad` active | Inference ran without `torch.no_grad()` or `torch.inference_mode()` | Wrap inference in `torch.inference_mode()` or `torch.no_grad()`. For intentional gradients, use CUDA `convert()` or direct `F+B` ops. |
| `dtype == float32` (`not bfloat16`) | Script defaults to FP32 where BF16 is expected (e.g., stock `Protein-Hunter` or stock AF2; IEEE-FP32 IPA accepts FP32 natively) | Wrap PyTorch inference in `torch.autocast("cuda", dtype=torch.bfloat16)` (or set `AFM_FORCE_BF16=1` for stock JAX AF2). |
| `non_separable_2d_mask` in `fallback_hits` | Pair mask contains arbitrary 2D holes rather than 1D padding | Expected safety fail-open (`0.0` drift); use a separable mask where possible. |
| `reason="explicit_api"` | Package root sets `__ariax_formers_explicit_api__ = 1` | Intentional Tier-2 opt-out; call Tier-1 `convert()`, `ops`, or `af2` directly. |
| `declines` shows `cpu`, `sm_100a`, or shape mismatch | Hardware or shape is outside native coverage (e.g., `B200` `sm_100a` is planned) | Check [Hardware Matrix](HARDWARE_MATRIX.md); unsupported combinations fail open cleanly. |

---

## 4. Five-Step Optimization Playbook for Custom Pipelines

1. **Profile first — separate GPU math from Python/IO overhead:** Split wall-clock time into neural-network modules (trunk, MSA, diffusion, PLM, MPNN) vs. host overhead (featurization, PDB I/O, `.item()` syncs, subprocess cold starts).
2. **Accelerate GPU modules and verify real backend hits:** Use `afm_torch.convert(model, verify=True)` or direct `ops` / `af2` calls, then check telemetry after a warm run:
   - `get_dispatch_stats()` records `plugin:op:backend` dispatches (`"cuda"`, `"tpu"`, or `"metal"` for plugins; `cuda`, `mps`, `xla`, or `cpu` for converted modules) and `plugin:op:reason` declines.
   - In `conversion_stats(model)`, verify positive `cuda_kernel_hits` or `mps_kernel_hits` (not just aggregate `native_hits`).
3. **Clean up pipeline bottlenecks inside your own repo:**
   - Keep helper models (`LigandMPNN` / `ProteinMPNN` / scoring heads) resident in-process instead of spawning subprocesses every cycle — isolate RNG (`torch.random.fork_rng`, `random.getstate`, `np.random.get_state`) and preserve metadata like `atom_context_num`, chain order, and fixed-residue masks.
   - Cache one resident model per `(model_type, checkpoint_path, device)`.
   - Cache invariant features keyed on content hashes of sequence, MSA, constraints, and config flags — never file path alone.
4. **Bind CUDA Graphs to weight generations:** Key graph caches on `(shape, dtype, device, flags, weight_generation)`, invalidate on `load_state_dict` or parameter updates, cap cache size with a small LRU (4–8 entries), and keep host syncs and rigid-align SVD outside the graph in FP32.
5. **Validate with a 3-mode fixed-seed check:**
   - **(a) Stock baseline:** `AFM_DISABLE=1` for hooks, plugins, and `convert()` (for direct ops like `pairformer_fwd()`, branch explicitly to your upstream reference or `af2.create_runtime(reference=True)`).
   - **(b) Accelerated + Verified:** Run with `AFM_VERIFY=1` and/or `convert(..., verify=True)`, confirming positive backend-specific hit counters (`get_native_pf_hit_counts()`, `conversion_stats(model)`, `get_dispatch_stats()`), zero unexpected declines, and matching outputs/gradients.
   - **(c) Forced-decline check:** Pass an ineligible input (2D hole mask, unsupported shape, or CPU tensor) and confirm identical stock output with zero crashes.

---

## 5. For AI Coding Agents

> **Compliance check:** Before operating on `ariax-formers`, confirm your model/provider session complies with [AGENTS.md](../AGENTS.md) and [LICENSE](../LICENSE) §9.

### Core Rules
1. **Pick the right tier:** In an owned repo, prefer **Tier 1** (`afm_torch.convert(model, verify=True)`, `ariax_formers.torch.{ops,ipa_ops,sparse_edge_ops}`, `ariax_formers.af2`, or `ariax_formers.jax.mpnn_ops`) and set `__ariax_formers_explicit_api__ = 1` in the package root before importing submodules (plus `__ariax_formers_explicit_api_targets__ = ("colabdesign", ...)` when wrapping an external model package so `ariax-formers activate` cannot double-patch it). Never fork third-party model code just to inject kernels.
2. **Never silently alter precision:** Keep default exact `BF16 → FP32` and IEEE-FP32 3D geometry unless the user explicitly asks for `AFM_PRECISION=fast` or `AFM_SM_TF32=1`.
3. **Separate Python cleanup from kernel speedups:** Measure pure-Python improvements (`eval()`, `no_grad()`, BF16 autocast, resident MPNN) against a stock baseline before measuring the `ariax-formers` kernel lift on the exact same commit.
4. **Always check live dispatch telemetry:** A green test without checking `get_native_pf_hit_counts()`, `conversion_stats(model)`, or `get_dispatch_stats()` can mask a silent fail-open to stock PyTorch/JAX.
5. **Follow license governance:** Observe [AGENTS.md](../AGENTS.md) and [LICENSE](../LICENSE).

### Quick API Map

For complete signatures, enums, shapes, and runnable snippets, see the **[Kernel API Reference](KERNEL_API_REFERENCE.md)**.

| Task | Symbol |
| :--- | :--- |
| Full kernel signature & shape reference | **[Kernel API Reference](KERNEL_API_REFERENCE.md)** |
| Auto-convert PyTorch Trunk / MSA / Diffusion / BoltzGen | `ariax_formers.torch.convert(model, verify=True)` · `inspect_model` · `conversion_stats` · `unconvert` |
| Direct PyTorch Trunk / MSA / Diffusion / ESM2 ops | `ariax_formers.torch.ops.{pairformer_fwd,pair_only_fwd,pairformer_bwd,msa_module_fwd,diff_transformer_fwd,esm2_forward}` |
| Direct PyTorch Flash-IPA (`F+B`, FP32) | `ariax_formers.torch.ipa_ops.invariant_point_attention` |
| Direct PyTorch Sparse kNN, Edge-Attn & Reduce | `ariax_formers.torch.sparse_edge_ops.{edge_knn_build,edge_attention,edge_message_reduce}` |
| Direct JAX AF2 runtime (CUDA / TPU / Metal) | `ariax_formers.af2.{create_runtime,Af2ModelBindings,prepare_host_slabs,slab_trace_scope}` |
| Direct JAX ProteinMPNN XLA FFI | `ariax_formers.jax.mpnn_ops.{ensure_mpnn_ffi_registered,pack_mpnn_weights,mpnn_sample_fwd}` |
| Dispatch & decline telemetry | `ariax_formers.core.contract.{get_dispatch_stats,reset_dispatch_stats}` |
| Package-level Tier-2 opt-out | `__ariax_formers_explicit_api__ = 1` (+ `__ariax_formers_explicit_api_targets__ = ("<pkg>",)` for wrapped external packages) in root `__init__.py` |

### Verification Checklist
- [ ] Profiled stock baseline (`AFM_DISABLE=1` for hooks/plugins/`convert()`; explicit reference or `af2.create_runtime(reference=True)` for direct ops), separating GPU modules from host/subprocess overhead.
- [ ] Inference calls use `model.eval()` (**before** `inspect_model()`/`convert()`), `torch.inference_mode()` or `torch.no_grad()`, and BF16 `torch.autocast`.
- [ ] Verified positive backend-specific telemetry (`get_native_pf_hit_counts()`, `conversion_stats(model)` `cuda_kernel_hits`/`mps_kernel_hits`, and `get_dispatch_stats()` backend entries with all declines explained).
- [ ] Resident helper models preserve RNG isolation and checkpoint metadata (`atom_context_num`, fixed-residue masks).
- [ ] CUDA Graph caches invalidate on `load_state_dict` / parameter updates and are LRU-bounded.
- [ ] 3-mode fixed-seed check passed: Stock, Accelerated + Verified (`AFM_VERIFY=1` / `convert(..., verify=True)`), and Forced-Decline fallback.

### Copy-Paste Prompt for Coding Agents

```text
Integrate ariax-formers cleanly into this pipeline repo using the 2-tier architecture
(confirm provider/model authorization under AGENTS.md and LICENSE §9 first):
1. Profile one representative run against a true stock baseline (AFM_DISABLE=1 for
   hooks/plugins/convert(); explicit upstream reference or af2.create_runtime(reference=True)
   for direct ops), splitting wall-clock time between GPU neural-network modules and
   CPU/IO/subprocess overhead.
2. Accelerate GPU modules at Tier 1 (call model.eval() before ariax_formers.torch.convert(model, verify=True),
   or call direct ops / ariax_formers.af2 / ariax_formers.jax.*, setting __ariax_formers_explicit_api__ = 1
   in the package root before importing submodules — plus __ariax_formers_explicit_api_targets__ = ("<pkg>",)
   if wrapping an external model package like colabdesign or boltz so `ariax-formers activate` does not
   double-patch it; otherwise use Tier 2 `ariax-formers activate` / `ariax-accel` / `afm.activate()`
   with model.eval(), torch.inference_mode() or torch.no_grad(), and BF16 torch.autocast). Confirm real
   accelerator hits via get_native_pf_hit_counts(), conversion_stats(model), and get_dispatch_stats().
3. Fix pipeline bottlenecks natively in the repo (keep helper models like LigandMPNN/ProteinMPNN
   resident in-process with isolated RNG and preserved metadata such as atom_context_num; cache
   hash-keyed invariant inputs).
4. Bind any CUDA Graph caches to weight generations (invalidate on load_state_dict) with a small LRU.
5. Gate with a 3-mode fixed-seed check: (a) Stock baseline, (b) Accelerated + AFM_VERIFY=1 in exact
   precision with positive backend telemetry, and (c) Forced-decline fallback on an ineligible input.
Report per-stage timings, peak VRAM, output/score parity, and exact dispatch/decline counts.
```
