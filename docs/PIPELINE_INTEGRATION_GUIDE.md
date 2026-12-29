# Pipeline Integration Guide

> Built for **human protein engineers** and **AI coding agents** integrating `ariax-formers` into custom structure-prediction, binder-design, or protein language model pipelines.

`ariax-formers` follows a strict **2-tier architecture** focused exclusively on fast neural-network math and safe, reversible module shims — never hijacking upstream CLI parsing, YAML configs, subprocesses, or pipeline-level RNG state:

| Tier | Entry Points | Default State | Best For |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Direct Kernels & `convert()`** | `ariax_formers.torch.convert()`, `ariax_formers.torch.{ops,ipa_ops,sparse_edge_ops}`, `ariax_formers.af2`, `ariax_formers.jax.*` | Explicit call in your repo | Owned pipelines, custom forks, binder-design loops, training/hallucination (`F+B`) |
| **Tier 2 — Zero-Patch Module Shims** | `ariax-formers activate`, `ariax-accel <cmd>`, `afm.activate()` | **Default ON** after `activate` | `boltz predict` and unmodified inference pipelines (`eval` / `no_grad` / BF16); train/autograd/FP32 runs safely fail open |

Owned repositories that call Tier-1 APIs directly should declare the package opt-out marker in their root `__init__.py` **before** importing model submodules so Tier-2 auto-patching stays cleanly hands-off:

```python
# In your_package/__init__.py
__ariax_formers_explicit_api__ = 1
```

---

## 1. Tier-1 Copy-Paste Recipes (Recommended for Owned Repos)

### 1.1 PyTorch Structural Conversion (`convert(model, verify=True)`)

Works on any Pairformer, FoldingTrunk, MSAModule, single-gated DiffusionTransformer, or BoltzGen model — including custom subclasses and fine-tuned checkpoints:

```python
import ariax_formers.torch as afm_torch
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats

# 1. Optional dry-run inventory (modifies nothing)
for desc in afm_torch.inspect_model(model):
    print(desc.path, desc.module_type, desc.status, desc.reason)

# 2. Convert eligible modules with first-call numerical verification
report = afm_torch.convert(
    model,
    mode="auto",                 # "auto" | "exact" | "bf16" | "fast_mxfp8" | "inference"
    verify=True,                 # checks parity on first call; auto-reverts on mismatch
    vram_tape_budget_gb="auto",  # controls F+B gradient VRAM (e.g. 0.0, "auto", 4.0, 10.0)
)
print(report.summary())

# 3. Run forward inference or differentiable F+B normally
reset_dispatch_stats()
out = model(batch)

# 4. Confirm positive accelerator hits and inspect any fallback reasons
print(afm_torch.conversion_stats(model))
print(get_dispatch_stats())

# 5. Restore every original PyTorch module verbatim anytime
afm_torch.unconvert(model)
```

### 1.2 PyTorch Direct Kernel Ops (`ops`, `ipa_ops`, `sparse_edge_ops`, `mpnn`)

Use direct ops when building custom trunks, geometry layers, sparse graphs, or sequence-design inner loops. For complete signatures, enum bits (`ModelKind`, `NormKind`, `OpFlag`, `EsmcFlag`), tensor shapes, dtypes, and end-to-end runnable snippets, see the **[Kernel API Reference](KERNEL_API_REFERENCE.md)**.

```python
import ariax_formers as afm
import ariax_formers.torch as afm_torch
from ariax_formers.torch import ops, ipa_ops, sparse_edge_ops

# Trunk & PLM direct ops (pack weights once per checkpoint generation; see Kernel API Reference §2)
# Keep trans_factor consistent between packing and forward hidden widths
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
# Other ops: ops.pair_only_fwd, ops.pairformer_bwd, ops.msa_module_fwd,
#            ops.diff_transformer_fwd, ops.esm2_forward, ops.pf_grad_apply_v1

# Standalone differentiable Flash-IPA (exact IEEE-FP32 geometry, native CUDA F+B)
# Note: is_native_*_available() checks op registration; pair with torch.cuda.is_available() for CUDA checks
if ipa_ops.is_native_ipa_available():
    out_s, out_pts, out_norm, out_pair = ipa_ops.invariant_point_attention(
        q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias=pair_bias, z=z, mask=mask
    )

# Standalone Sparse kNN (native CUDA inference / PyTorch ref grad) + Edge-Attention & Segmented-Reduce (native CUDA F+B)
if sparse_edge_ops.is_native_sparse_edge_available():
    nbr_idx, nbr_dist, nbr_mask, rbf, uvec = sparse_edge_ops.edge_knn_build(coords, mask_q=mask, k=48)
    attn_out = sparse_edge_ops.edge_attention(q, k, v, nbr_idx, edge_bias=edge_bias, nbr_mask=nbr_mask)
    agg = sparse_edge_ops.edge_message_reduce(nodes, nbr_idx, edge_feat=edge_feat, gate=gate, nbr_mask=nbr_mask, reduce_op="sum")

# ProteinMPNN / SolubleMPNN / LigandMPNN (PyTorch module shim or JAX XLA FFI)
afm.patch_target("mpnn")   # accelerates model.sample() / tied_sample() in-place
# Or in JAX: from ariax_formers.jax import mpnn_ops; mpnn_ops.ensure_mpnn_ffi_registered()
```

### 1.3 JAX Direct AF2 Runtime (`ariax_formers.af2`)

For owned JAX pipelines (AlphaFold 2, ColabDesign, BindCraft2, or custom hallucination loops), use the public `ariax_formers.af2` facade (zero eager `jax` import on module import; works across CUDA, Cloud TPU, and Apple Metal):

```python
from ariax_formers import af2

# On Apple Silicon Macs, configure Metal before importing jax:
if af2.metal_requested():
    af2.get_metal_af2_backend().configure_before_jax()

bindings = af2.Af2ModelBindings(layer_stack=layer_stack, modules=modules, prng=prng)
runtime = af2.create_runtime(backend="auto", precision="exact", bindings=bindings)

# Pack weights once per checkpoint (reused across calls; never repack inside recycle loops)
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

# Use runtime.fingerprint()["sha256"] as part of your persistent compile-cache key
```

For lower-level CUDA JAX trunk dispatch, `ariax_formers.jax` also exports `ensure_trunk_registered()`, `try_run_native_monomer_evoformer_stack`, `try_run_native_monomer_extra_msa_stack`, `try_run_native_extra_msa_stack`, `try_run_native_template_stack`, and `try_run_native_structure_module`.

---

## 2. Tier-2 Zero-Patch Module Shims & Inference-Mode Best Practice

When activated via `ariax-formers activate`, `ariax-accel <cmd>`, or `afm.activate()`, Tier-2 hooks attach **only at neural-network module boundaries**:

- **PyTorch:** `Pairformer`, `MSAModule`, `DiffusionTransformer`, `FoldingTrunk` (`esmfold2`), `ESMC` / `ESM3` / `ESM2` (`esmc`, `hf_esmfold`), `BoltzGen`, `OpenDDE-v2`, `ProteinMPNN` / `SolubleMPNN` / `LigandMPNN` (`mpnn`), `ipa_models`, `sparse_models`.
- **JAX:** `Evoformer`, `TemplateEmbedding`, `ExtraMsaStack`, `StructureModule` / `IPA`, and AlphaFold 3 Pairformer / MSAModule / Diffusion across CUDA, Cloud TPU, and Apple Metal.

`boltz predict` and pipelines running models in standard inference mode (`model.eval()`, `torch.no_grad()` or `torch.inference_mode()`, and BF16 `torch.autocast`) accelerate automatically. Scripts — including unmodified stock `Protein-Hunter` runs — that leave training mode, autograd, or FP32 active safely **fail open** to stock PyTorch/JAX without altering behavior.

If an inference script leaves training mode or FP32 active, wrap the inference call (~5 lines):

```python
import torch

model.eval()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model(batch)
```

*(Use `torch.no_grad()` instead of `torch.inference_mode()` if downstream code mutates output tensors in place. To remove persistent activation, run `ariax-formers deactivate`, or bypass once with `AFM_DISABLE=1`.)*

---

## 3. Why Didn't My Script Accelerate?

Run your command once with `AFM_VERBOSE=1` and check `conversion_stats(model)` / `get_dispatch_stats()`. Almost every silent-stock run falls into one of these seven causes:

| Symptom / Decline Reason | Why It Happened | Fix |
| :--- | :--- | :--- |
| No `ariax-formers` banner with `AFM_VERBOSE=1` | Autoload hook not active in this virtualenv, or `AFM_DISABLE=1` is set | Run `ariax-formers doctor`, then `ariax-formers activate` in the active virtualenv (or wrap with `ariax-accel --verbose`). |
| `model.training == True` (training mode) | Script never called `model.eval()`, so inference-only Tier-2 shims fail open | Call `model.eval()` before inference. |
| `grad_enabled` / `requires_grad` active | Script ran inference without `torch.no_grad()` or `torch.inference_mode()` | Wrap inference in `with torch.inference_mode():` (or `with torch.no_grad():`), or use Tier-1 `convert()` for intentional `F+B`. |
| `dtype == float32` (`not bfloat16`) | Upstream script defaults to FP32 instead of BF16 autocast (e.g. stock `Protein-Hunter` or stock `alphafold`) | Wrap PyTorch calls in `with torch.autocast("cuda", dtype=torch.bfloat16):` (or set `AFM_FORCE_BF16=1` for stock JAX AF2). |
| `conversion_stats(model)` shows `fallback_hits > 0` (`non_separable_2d_mask`) | Pair mask has arbitrary 2D holes rather than 1D padding / outer-product mask | Expected safety fail-open (`0.0` drift); pass a standard separable mask when applicable. |
| `reason="explicit_api"` on your package | Package root defines `__ariax_formers_explicit_api__ = 1` | Intentional Tier-2 opt-out; call Tier-1 `convert()`, `ops`, or `af2` directly. |
| `get_dispatch_stats()` shows `declines` on `cpu` / `sm_100a` / unsupported shape | Hardware or shape lies outside native support (e.g. `B200` `sm_100a` support is planned, or PyTorch on TPU) | Check [Hardware Matrix](HARDWARE_MATRIX.md); unsupported combinations fail open cleanly by design. |

---

## 4. 5-Step Optimization Playbook for Custom Pipelines

Keeping pipeline orchestration inside your own repository (rather than external monkey-patches) keeps code testable and resilient to upstream changes:

1. **Profile first — separate GPU math from CPU/IO/subprocess overhead:** Time one representative run end-to-end and split wall clock into GPU module time (trunk, MSA, diffusion, PLM, MPNN), CPU/host overhead (featurization, PDB I/O, `.item()` syncs), and subprocess cold starts.
2. **Accelerate GPU modules at Tier 1 (or Tier 2) and confirm positive dispatch:** Use `afm_torch.convert(model, verify=True)` or direct `ops` / `af2` calls, then inspect `get_dispatch_stats()` after a warm run to confirm positive hits on accelerator keys (`"cuda"`, `"tpu"`, `"metal"`) and zero unexpected `declines`.
3. **Eliminate pipeline overhead natively inside your repo:**
   - Keep auxiliary models (`LigandMPNN` / `ProteinMPNN` / scoring heads) resident in-process instead of spawning subprocesses per cycle — isolate RNG (`torch.random.fork_rng` / `random.getstate()` / `np.random.get_state()`) and preserve model metadata such as `atom_context_num`, chain ordering, and fixed-residue masks.
   - Cache one resident model instance per `(model_type, checkpoint_path, device)`.
   - Cache only truly invariant inputs (key target/MSA/CCD caches on content hashes of sequence, MSA, constraints, and config flags — never path alone).
4. **Bind CUDA Graphs cleanly to weight generations:** Key graph caches on `(shape, dtype, device, flags, weight_generation)`, **invalidate on `load_state_dict` or parameter mutation**, bound cache size with a small LRU (4–8 entries), and keep host-syncing control flow and rigid-align SVD outside the graph in FP32.
5. **Gate with a 3-mode fixed-seed parity check:**
   - **(a) Stock baseline:** `AFM_DISABLE=1` (reference timings, peak VRAM, outputs, scores).
   - **(b) Accelerated + Verified:** `AFM_VERIFY=1` with positive `get_dispatch_stats()`, zero unexpected declines, and matching structures/scores/gradients.
   - **(c) Forced-decline fallback:** Exercise an ineligible input (e.g. arbitrary 2D hole mask, unsupported shape, or CPU tensor) and confirm zero crashes and identical stock output.

---

## 5. For AI Coding Agents

When an AI coding agent integrates `ariax-formers` into a repository, follow these concrete engineering rules:

### Non-Negotiable Rules
1. **Check the tier first:** If you are editing an owned repository, prefer **Tier 1** (`afm_torch.convert(model, verify=True)`, `ariax_formers.torch.{ops,ipa_ops,sparse_edge_ops}`, `ariax_formers.af2`, or `ariax_formers.jax.mpnn_ops`) and add `__ariax_formers_explicit_api__ = 1` to the package root `__init__.py`. Never fork or edit third-party model internals just to inject kernels.
2. **Never silently change model semantics:** Do not enable `AFM_PRECISION=fast` (MXFP8/FP8) or `AFM_SM_TF32=1` unless explicitly requested; keep default exact `BF16 → FP32` and IEEE-FP32 3D geometry.
3. **Never conflate Python hygiene with kernel speedups:** Measure pure-Python changes (`eval()`, `no_grad()`, BF16 autocast, resident MPNN) under `AFM_DISABLE=1` before measuring the `ariax-formers` kernel lift on the exact same commit.
4. **Always verify live dispatch telemetry:** A green run without checking `get_dispatch_stats()` and `conversion_stats(model)` may have silently failed open to stock PyTorch/JAX.
5. **Respect license governance:** Observe [AGENTS.md](../AGENTS.md) and [LICENSE](../LICENSE) whenever operating on `ariax-formers`.

### Quick API Entry-Point Map

> For complete, signature-verified parameter lists, enum flags, tensor shapes, dtypes, and copy-paste examples across every PyTorch and JAX kernel, see the **[Kernel API Reference](KERNEL_API_REFERENCE.md)**.

| Need | Exact Symbol |
| :--- | :--- |
| Full signature, enum, shape & dtype catalog | **[Kernel API Reference](KERNEL_API_REFERENCE.md)** |
| Auto-convert PyTorch Pairformer / Trunk / MSA / Diffusion / BoltzGen | `ariax_formers.torch.convert(model, verify=True)` / `inspect_model` / `conversion_stats` / `unconvert` |
| Direct PyTorch Pairformer / MSA / Diffusion / ESM2 ops | `ariax_formers.torch.ops.{pairformer_fwd,pair_only_fwd,pairformer_bwd,msa_module_fwd,diff_transformer_fwd,esm2_forward}` |
| Direct PyTorch Flash-IPA (`F+B`, FP32) | `ariax_formers.torch.ipa_ops.invariant_point_attention` |
| Direct PyTorch Sparse kNN & Edge-Attn / Reduce (native `F+B` on attention & reduce) | `ariax_formers.torch.sparse_edge_ops.{edge_knn_build,edge_attention,edge_message_reduce}` |
| Direct JAX AF2 multi-backend runtime (CUDA / TPU / Metal) | `ariax_formers.af2.{create_runtime,Af2ModelBindings,prepare_host_slabs,slab_trace_scope}` |
| Direct JAX ProteinMPNN XLA FFI | `ariax_formers.jax.mpnn_ops.{ensure_mpnn_ffi_registered,pack_mpnn_weights,mpnn_sample_fwd}` |
| Dispatch & decline telemetry | `ariax_formers.core.contract.{get_dispatch_stats,reset_dispatch_stats}` |
| Package-level Tier-2 opt-out | `__ariax_formers_explicit_api__ = 1` in package root `__init__.py` |

### Agent Verification Checklist
- [ ] Profiled baseline (`AFM_DISABLE=1`) split into GPU modules vs. CPU/IO/subprocess time.
- [ ] Inference paths use `model.eval()`, `torch.inference_mode()` (or `torch.no_grad()`), and BF16 `torch.autocast` where appropriate.
- [ ] `get_dispatch_stats()` confirms positive accelerator dispatches (`"cuda"`, `"tpu"`, or `"metal"`) and explains every entry in `declines`.
- [ ] Any in-process auxiliary model preserves RNG isolation and checkpoint metadata (`atom_context_num`, fixed-residue masks).
- [ ] Any CUDA Graph cache invalidates on `load_state_dict` / parameter updates and is LRU-bounded.
- [ ] 3-mode fixed-seed check passed: Stock (`AFM_DISABLE=1`), Accelerated + Verified (`AFM_VERIFY=1`), and Forced-Decline fallback.

### Copy-Paste Prompt for Coding Agents

```text
Integrate ariax-formers cleanly into this pipeline repo using the 2-tier architecture:
1. Profile one representative end-to-end run with AFM_DISABLE=1 and break down wall-clock time
   between GPU neural-network modules (Pairformer/MSAModule/Diffusion/Trunk/PLM/MPNN) vs
   CPU/IO/subprocess overhead.
2. Accelerate GPU modules cleanly at Tier 1 (prefer ariax_formers.torch.convert(model, verify=True),
   ariax_formers.torch.{ops,ipa_ops,sparse_edge_ops}, or ariax_formers.af2 / ariax_formers.jax.*,
   declaring __ariax_formers_explicit_api__ = 1 in the package root; otherwise use Tier 2
   `ariax-formers activate` / `ariax-accel` / `afm.activate()` with model.eval(), torch.no_grad()
   or torch.inference_mode(), and BF16 torch.autocast). Confirm positive accelerator hits via
   ariax_formers.core.contract.get_dispatch_stats() and conversion_stats(model).
3. Implement any pipeline-level orchestration wins natively inside this repo (keep auxiliary models
   like LigandMPNN/ProteinMPNN resident in-process with isolated RNG and preserved metadata such
   as atom_context_num; eliminate redundant weight copies; cache only hash-keyed invariant inputs).
4. If capturing CUDA Graphs for fixed-shape loops, bind cache entries to weight generations
   (invalidate on load_state_dict/parameter updates) and bound cache size with an LRU.
5. Gate with a 3-mode fixed-seed parity check:
   (a) Stock baseline (AFM_DISABLE=1),
   (b) Accelerated + AFM_VERIFY=1 with positive get_dispatch_stats() and default exact precision,
   (c) Forced-decline fallback on an ineligible input.
Report per-stage timings, peak VRAM, output/score parity, and exact dispatch/decline counts.
```
