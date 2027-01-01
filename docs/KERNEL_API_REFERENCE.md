# Kernel API Reference

> **Developer & AI Coding Agent Reference** for public PyTorch and JAX kernels, structural conversion, CUDA Graph utilities, weight/bias adapters, telemetry, and plugins in `ariax-formers`.

## Quick Decision Guide

1. **Already running an upstream model (`boltz`, `protenix`, `colabfold`, `esmfold`, `mpnn`)?** Use `ariax-formers activate` ([README](../README.md)).
2. **Have a custom or fine-tuned PyTorch `nn.Module`?** Call `ariax_formers.torch.convert(model, verify=True)` ([Section 1](#1-pytorch-structural-conversion-and-telemetry)).
3. **Building custom layers/inner loops or integrating into an owned PyTorch/JAX codebase?** Use the direct kernel APIs below ([Section 2](#2-pytorch-pairformer-msa-diffusion-and-all-atom-kernels) · [Section 3](#3-pytorch-plms-mpnn-boltzgen-flash-ipa-sparse-graphs-and-ecosystem-kernels) · [Section 4](#4-jax-direct-apis-cuda-cloud-tpu-and-apple-silicon-metal) · [Section 5](#5-top-level-plugin-and-context-apis)).

---

## Master Kernel Capability Table

| Kernel Family | Python Module / Entry Point | Framework | F / F+B | Backends | Typical Models |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Structural `convert()`** | `ariax_formers.torch.{convert,inspect_model,conversion_stats,unconvert}` | PyTorch | `F` (`.eval()` + `no_grad`) · `F+B` (frozen-weight Pairformer/Trunk on CUDA; `ESMFold2` `C_z=256` pair-only on MPS) | CUDA, MPS (`Pairformer`/`pair_only`/`esmfold2`), scoped inference-only Torch/XLA (`Pairformer`/`pair_only`/`MSA`), CPU fallback | Boltz-2, Protenix, OpenFold3, ESMFold2, BoltzGen, custom trunks |
| **Pairformer (`C_z=64..512`, mult. of 64)** | `ariax_formers.torch.ops.{pack_pairformer_slab,pairformer_fwd,pairformer_bwd}` · `ariax_formers.jax.pairformer_ops.pairformer_fwd_jax` | PyTorch, JAX | `F+B` (PyTorch CUDA req. `save_for_bwd=True`; JAX VJP auto-saves) | CUDA, TPU (JAX; Tier-1 PyTorch `convert()` via `torch_xla_bridge`), CPU ref | AF3, Boltz-2, Protenix, OpenFold3, ESMFold2, Chai-1 |
| **Pair-Only Stack** | `ariax_formers.torch.ops.pair_only_fwd` · `ariax_formers.jax.pairformer_ops.pair_only_fwd_jax` | PyTorch, JAX | PyTorch `F+B` (`save_for_bwd=True`); JAX FFI `F` (ref `F+B`) | CUDA, TPU (JAX; Tier-1 PyTorch `convert()` via `torch_xla_bridge`), CPU ref | Template/pair trunks, custom 2D stacks |
| **MSAModule** | `ariax_formers.torch.ops.msa_module_fwd` · `ariax_formers.jax.pairformer_ops.msa_module_fwd_jax` | PyTorch, JAX | `F` (PyTorch `F+B` via `pf_grad_apply_v1` `kind=2`) | CUDA, TPU (JAX; Tier-1 PyTorch `convert()` via `torch_xla_bridge`), CPU ref | AF3, Boltz-2, Protenix, OpenFold3 |
| **DiffusionTransformer** | `ariax_formers.torch.ops.diff_transformer_fwd` · `ariax_formers.jax.pairformer_ops.diff_transformer_fwd_jax` | PyTorch, JAX | `F` (PyTorch `F+B` via `pf_grad_apply_v1` `kind=3`) | CUDA, TPU (JAX), CPU ref | AF3, Boltz-2, Protenix, OpenFold3, BoltzGen |
| **AtomWindowAttn / AtomTransformer / Atom SWA** | `ariax_formers.torch.ops.{atom_window_attn_fwd,atom_transformer_fwd,atom_swa_transformer_fwd}` | PyTorch | `F` (AtomTransformer/SWA `F+B` via `pf_grad_apply_v1` `kind=4,5`; standalone `atom_window_attn_fwd` `F` only) | CUDA, CPU ref | AF3/Boltz-2 `32x128` atom blocks, ESMFold2 `±64` SWA + RoPE |
| **Kabsch & EDM Diffusion Helpers** | `ariax_formers.torch.ops.{bias_projection_pack_v2,diff_precompute_biases_v2,diff_precompute_biases,kabsch_align_fwd,diff_edm_pre_v2,diff_edm_post_v2,diff_edm_step_update}` | PyTorch | `F` | CUDA, CPU ref | AF3, Boltz-2, Protenix, OpenFold3, custom EDM samplers |
| **Segmented All-Atom `F+B`** | `ariax_formers.torch.ops.{pf_grad_query_v1,pf_grad_save_v1,pf_grad_bwd_v1,pf_grad_apply_v1}` | PyTorch | `F+B` (frozen weights, kinds `1..5`) | CUDA only | Pairformer, MSA, Diffusion, AtomWindow, Atom SWA hallucination |
| **Opt-In W8A16 Capacity Mode** | `ariax_formers.torch.ops.{w8_query_v1,w8_pack_v1,w8_fwd_v1}` | PyTorch | `F` only (firewall-enforced) | CUDA, Apple Silicon MPS | ESMC, Diffusion, generic linear / SwiGLU (`AFM_PRECISION=fast` + `AFM_W8`) |
| **PLMs (`ESMC`, `ESM2`)** | `ariax_formers.torch.ops.{pack_esmc_slab,esmc_fwd,esmc_bwd,esm2_forward}` | PyTorch | `F+B` (`save_for_bwd=True` req. on CUDA; frozen-weight ESMC `F+B` on MPS) | CUDA, CPU ref *(native MPS via `metal._mps_dispatch` / `_mps_autograd`)* | ESMC (300M/600M/6B), ESM2 (8M..15B), HF ESMFold |
| **BoltzGen (`Miniformer`, `MiniTriMul`, `CondTrans`)** | `ariax_formers.torch.ops.{boltzgen_miniformer_fwd,boltzgen_mini_trimul_fwd,boltzgen_cond_trans_fwd,boltzgen_cond_trans_fwd_f32}` | PyTorch | `F` | CUDA, CPU ref | BoltzGen diffusion & structure-conditioning modules |
| **ProteinMPNN / SolubleMPNN / LigandMPNN** | `ariax_formers.torch.ops.{mpnn_encode_fwd,mpnn_decode_sample_fwd,mpnn_sample_fwd}` · `ariax_formers.jax.mpnn_ops.mpnn_sample_fwd` | PyTorch, JAX | `F` | CUDA (PyTorch & JAX XLA FFI), CPU ref *(native MPS via `metal._mps_dispatch`)* | ProteinMPNN, SolubleMPNN, LigandMPNN, ColabDesign |
| **Standalone Flash-IPA** | `ariax_formers.torch.ipa_ops.{is_native_ipa_available,invariant_point_attention,ipa_fwd}` | PyTorch | `F+B` (exact IEEE-FP32; native CUDA & MPS) | CUDA, CPU ref *(native MPS via `metal._mps_dispatch` / `_mps_autograd`)* | FrameDiff, FrameFlow, FoldFlow, OpenFold, RFdiffusion-style SE(3) |
| **Sparse kNN / Edge-Attention / Segmented-Reduce** | `ariax_formers.torch.sparse_edge_ops.{is_native_sparse_edge_available,edge_knn_build,edge_attention,edge_message_reduce}` | PyTorch | Native CUDA & MPS `F+B` on attention & reduce; kNN continuous outputs differentiate via PyTorch ref | CUDA, CPU ref *(native MPS via `metal._mps_dispatch` / `_mps_autograd`)* | GNNs, equivariant message passing, Ligand/Protein graph layers |
| **Ecosystem Ops (`eco_*`)** | `ariax_formers.torch.ops.{eco_axial_rope3d,eco_rfd4_rms_adaln,eco_chai1_parallel_pair_merge,eco_esm3_geom_attn}` | PyTorch | `F+B` (`eco_axial_rope3d`) · `F` (others) | CUDA only | ESM3 geometric attention, Chai-1 parallel pair, 3D axial RoPE, RMS-adaLN |
| **CUDA Graph Capture & Bias Hoisting** | `ariax_formers.torch.graphs.capture_pairformer_graph` · `ariax_formers.torch.diffusion_graph.{DiffusionGraphRunner,MultiStepRolloutGraph,PairBiasHoistCache}` | PyTorch | `F` | CUDA (CPU fallback) | Fixed-shape Pairformer/Diffusion rollout loops |
| **JAX AF2 Multi-Backend Runtime** | `ariax_formers.af2.{create_runtime,Af2ModelBindings,prepare_host_slabs,slab_trace_scope}` | JAX | `F+B` | CUDA, Cloud TPU (Pallas Mosaic), Apple Metal (`metaljax`) | AlphaFold 2, ColabFold, ColabDesign, BindCraft2 |

> **Precision & Fail-Open Contract:** Trunk and PLM kernels default to exact `BF16 × BF16 → FP32` accumulation; Flash-IPA uses strict IEEE-FP32 geometry; Kabsch alignment computes covariance & SVD in **FP64** (`det(R)=+1`) with FP32 coordinate I/O; ProteinMPNN/SolubleMPNN/LigandMPNN default to **precise FP32** (`MpnnFlags.PRECISE_FP32=0`). Lower-precision paths (`FAST_MXFP8`, `FAST_FP8_F16`, `w8_*_v1`, `MpnnFlags.FAST_BF16`) are strictly opt-in. Tier-1 `convert()` and Tier-2 plugins fail open cleanly on unsupported hardware, shapes, or training states (on Cloud TPU, Tier-2 PyTorch plugins fail open while Tier-1 `convert()` supports a scoped inference-only `torch_xla_bridge` for eligible `Pairformer`, `pair_only`, and `MSA` calls). Direct op wrappers fall back to reference implementations on CPU or unsupported non-MPS devices, **except that reference-slab paths on MPS (`pack_ref_slab`, `unpack_ref_slab`, and MPS calls routed through `ops.py` slab packers/wrappers) deliberately raise `RuntimeError` instead of falling back silently** — use native Metal dispatch or fail open cleanly via `convert()` / plugins. Direct native CUDA calls with invalid/unsupported runtime arguments (e.g., `diff_transformer_fwd` with a nonempty `[B, L]` mask for `B > 1`, or `pairformer_fwd`/`pairformer_bwd` backward without a saved tape or with disallowed flags), `eco_*`, and `w8_*_v1` execution ops (excluding `w8_query_v1`; CUDA + Apple Silicon MPS, firewall-enforced) raise `RuntimeError` when the target bridge or prerequisites are absent rather than falling back silently. For `pf_grad_*_v1`, `pf_grad_query_v1`, `pf_grad_route_stats_v1`, and `pf_grad_apply_v1` return `None` when the CUDA bridge is unavailable (`pf_grad_apply_v1` also defaults to disabled via empty `AFM_GRAD_MODULES`), whereas `pf_grad_save_v1` and `pf_grad_bwd_v1` raise `RuntimeError`; `w8_query_v1` likewise returns `None` when the target bridge is unavailable.

---

## 1. PyTorch Structural Conversion and Telemetry

### 1.1 Structural Conversion (`ariax_formers.torch.convert`, re-exported on `ariax_formers.torch`)

Automatically detects eligible Pairformer, FoldingTrunk, MSAModule, DiffusionTransformer, and BoltzGen submodules inside any PyTorch `nn.Module` (including custom subclasses and fine-tuned checkpoints), wraps their `forward` methods with native kernel dispatch + cached slabs, and verifies first-call parity.

```python
def convert(
    model: nn.Module,
    *,
    mode: str = "auto",                  # "auto" | "exact" | "bf16" | "fast_mxfp8" | "mxfp8" | "fast_fp8_f16" | "comp_storage" | "inference"
    verify: bool = True,                 # compare first call against original PyTorch; auto-revert on drift
    allow_fp8: bool | None = None,       # None follows AFM_PRECISION=="fast"; set True for fast_mxfp8 / mxfp8 / fast_fp8_f16
    vram_tape_budget_gb: float | str = "auto",  # F+B gradient tape VRAM budget ("auto", 0.0, or float GiB)
    compile_glue: bool = False,
    strict: bool = False,                # raise on rejected candidate modules or installation failures (does not raise on models with 0 candidates)
    verbose: bool = False,
    cache: TorchWeightSlabCache | None = None,
) -> ConvertReport

def inspect_model(
    model: nn.Module,
    *,
    enable_frozen_bwd: bool = True,
    allow_fp8: bool | None = None,       # None follows AFM_PRECISION=="fast"
) -> list[ConvertedModuleDescriptor]

def conversion_stats(model: nn.Module) -> dict[str, Any]
def unconvert(model: nn.Module) -> int
```

- **Execution requirements:** Converted modules accelerate only in `.eval()` mode. When parameters have `requires_grad=True`, wrap inference in `torch.no_grad()` or `torch.inference_mode()`. On CUDA, frozen-weight `F+B` differentiation is supported on Pairformer/FoldingTrunk modules; converted MSA and Diffusion modules fall back to stock PyTorch when gradients are requested. On Apple Silicon MPS, structural `convert()` is inference-only for general models, with frozen-weight differentiable `ESMFold2` `C_z=256` pair-only `F+B` enabled via checkpointed native Metal backward kernels; separate native zero-atomic MPS backward ops for eligible attention, transition, triangular, IPA, and sparse-edge operations live in `ariax_formers.metal._mps_autograd` (see [Section 4.4](#44-apple-silicon-pytorch-mps-jax-metal-and-cloud-tpu-pointers)).
- **`ConvertReport`** fields: `converted`, `rejected`, `reverted`, `skipped`, `descriptors` (`list[ConvertedModuleDescriptor]`), `verification_failures`, `mode`, `verify`, `allow_fp8`, `vram_tape_budget_gb`, `compile_glue`, `native_dispatch_hits`, `cuda_dispatch_hits`, `mps_dispatch_hits`, `cpu_dispatch_hits`, `fallback_hits`, `module_stats`, `errors`. Properties: `total_converted`, `total_rejected`. Methods: `stats() -> dict[str, Any]` (returns `native_hits`, `cuda_kernel_hits`, `mps_kernel_hits`, `cpu_kernel_hits`, `fallback_hits`, `modules`), `summary() -> str`, `to_dict() -> dict[str, Any]`.
- **`ConvertedModuleDescriptor`** fields: `path`, `module_type`, `arch` (`ArchitectureDescriptor`), `eligible`, `status`, `reason`, `detector`, `meta_fx_verified`, `meta_fx_ms`, `resolve_source`; method `to_dict() -> dict[str, Any]`.
- **`conversion_stats(model)`** returns `{"native_hits": int, "cuda_kernel_hits": int, "mps_kernel_hits": int, "cpu_kernel_hits": int, "fallback_hits": int, "modules": {path: ...}}` (per-module dicts include the same hit counters plus `last_fallback_reason`, `verify_status`, `verify_mode`, `fp32_metrics`, `direct_metrics`, and `resolve_source`).
- **`unconvert(model)`** restores every wrapped submodule's original `forward`, synchronizes the current CUDA stream when CUDA is active and not capturing, evicts cached slabs, and returns the integer count of restored modules.

### 1.2 Weight Slab Cache (`ariax_formers.torch.weight_cache`, re-exported on `ariax_formers.torch`)

Weak-keyed (`WeakKeyDictionary`) slab cache keyed by module identity, parameter pointers/versions, `load_state_dict` post-hook epoch, device, `arch_id`, precision policy, `model_kind`, and `op_flags`. Refuses lazy slab builds during CUDA Graph capture (`is_in_graph_capture()`). `allow_inference_cache` controls whether slabs built from **inference-mode source parameters** may be cached (built slabs are independently materialized as non-inference tensors regardless).

```python
class TorchWeightSlabCache:
    def __init__(self, *, max_entries_per_module: int = 4) -> None: ...
    def make_key(self, module: nn.Module, params: Sequence[torch.Tensor], *, device: torch.device | str, arch_id: int, precision_policy: str, model_kind: int, op_flags: int = 0) -> tuple[tuple[Any, ...], bool]: ...
    def get(self, module: nn.Module, params: Sequence[torch.Tensor], *, device: torch.device | str, arch_id: int, precision_policy: str, model_kind: int, op_flags: int = 0) -> PackedSlabEntry | None: ...
    def get_or_build(self, module: nn.Module, params: Sequence[torch.Tensor], *, device: torch.device | str, arch_id: int, precision_policy: str, model_kind: int, op_flags: int, builder: Callable[[], torch.Tensor | PackedSlabEntry], allow_inference_cache: bool = False) -> PackedSlabEntry: ...
    def ensure_epoch_hook(self, module: nn.Module) -> None: ...
    def invalidate(self, module: nn.Module, *, reason: str = "manual") -> int: ...
    def evict_module(self, module: nn.Module, *, remove_hook: bool = False, reason: str = "evict_module") -> int: ...
    def evict_subtree(self, root: nn.Module, *, remove_hooks: bool = False) -> int: ...
    def clear(self) -> None: ...
    def stats(self) -> dict[str, Any]: ...

GLOBAL_TORCH_SLAB_CACHE: TorchWeightSlabCache
def is_in_graph_capture() -> bool
```

- **`PackedSlabEntry`** fields: `slab`, `model_kind`, `op_flags`, `arch_id`, `precision_policy`, `device`, `has_inference_tensors`, `metadata`.

### 1.3 CUDA Workspaces, Extension Loader, and Graph Capture

```python
# ariax_formers.torch.build & ariax_formers.torch.graphs (all re-exported on ariax_formers.torch)
def load_torch_ext(
    *,
    arch_tag: str | None = None,
    core_so_path: Path | str | None = None,
    allow_build: bool = False,
    allow_cpu_stub: bool = False,
) -> Any | None  # explicitly loads the native CUDA bridge (needed before standalone pf_grad_*, w8_*, or eco_* calls)

DEFAULT_CUBLAS_WS_BYTES: int = 33554432  # 32 MiB

def allocate_cublas_workspace(
    device: torch.device | str = "cpu",
    nbytes: int = DEFAULT_CUBLAS_WS_BYTES,
) -> torch.Tensor  # 256B-aligned uint8 buffer on CUDA; standard uint8 buffer on CPU

def capture_guard() -> Iterator[None]

def capture_pairformer_graph(
    run_fn: Callable[..., Any],                  # invoked as run_fn(*static_inputs, weight_slab, cublas_ws)
    sample_inputs: tuple[torch.Tensor, ...],
    *,
    prepack_fn: Callable[[], torch.Tensor],      # runs BEFORE capture; returns packed weight slab
    cublas_ws: torch.Tensor | None = None,
    cublas_ws_bytes: int = DEFAULT_CUBLAS_WS_BYTES,
    warmup_iters: int = 2,
    cache: TorchWeightSlabCache = GLOBAL_TORCH_SLAB_CACHE,
    allow_cpu_fallback: bool = True,
) -> CapturedGraph
```

- **`CapturedGraph`** fields: `static_inputs`, `static_outputs`, `cublas_ws`, `weight_slab`, `is_cuda_graph`, `warmup_runs`; method `replay(*new_inputs: torch.Tensor) -> Any`. **Important:** On CUDA graphs (`is_cuda_graph=True`), `replay()` mutates and returns the same static output buffers on each invocation — `.clone()` retained results before replaying again (on CPU fallback, `static_outputs` is replaced on each call).

```python
# ariax_formers.torch.diffusion_graph
class DiffusionGraphRunner:
    def __init__(
        self,
        *,
        owner: Any | None = None,
        warmup_iters: int = 2,
        max_graph_shapes: int = 24,
        max_negative_entries: int = 64,
        max_failures: int = 8,
        use_cuda_graph: bool = True,
        capture_backend: Callable[..., Any] | None = None,
    ) -> None: ...

    def run_step(
        self,
        step_fn: Callable[..., Any],
        dynamic_args: Sequence[Any],
        *,
        dynamic_kwargs: Mapping[str, Any] | None = None,
        semi_static_kwargs: Mapping[str, Any] | None = None,
        static_kwargs: Mapping[str, Any] | None = None,
        epoch_key: Any = None,
        rollout_epoch: Any = None,
        clone_output: bool = True,
        allow_inference_semi_static: bool = True,
        weight_module: Any | None = None,
    ) -> Any: ...

    def run_method(self, inst: Any, orig_fn: Callable[..., Any], dynamic_extractor: Callable[..., tuple[Sequence[Any], Mapping[str, Any] | None, Mapping[str, Any] | None, Any] | None], *args: Any, **kwargs: Any) -> Any: ...
    def build_key(self, dynamic_args: Sequence[Any], static_kwargs: Mapping[str, Any] | None = None, epoch_key: Any = None, *, dynamic_kwargs: Mapping[str, Any] | None = None, semi_static_kwargs: Mapping[str, Any] | None = None, rollout_epoch: Any = None, step_fn: Callable[..., Any] | None = None) -> tuple[Any, ...]: ...
    def bump_rollout(self) -> int: ...
    def mark_new_rollout(self) -> int: ...
    def begin_sample_rollout(self) -> int: ...
    def end_sample_rollout(self) -> int: ...
    def is_negative_cached(self, key: tuple[Any, ...]) -> bool: ...
    def reset(self) -> None: ...
    def clear(self) -> None: ...
    def stats(self) -> dict[str, Any]: ...

class MultiStepRolloutGraph:
    def __init__(self, *, owner: Any | None = None, rollout_steps: str | int | None = None, warmup_iters: int = 1, use_cuda_graph: bool = True, capture_backend: Callable[..., Any] | None = None, while_backend: Callable[..., Any] | None = None) -> None: ...

class PairBiasHoistCache:
    def __init__(self, *, max_entries: int = 16, max_bytes: int = 536870912) -> None: ...

def hoist_scope_context(z_pair: torch.Tensor | None, *, parent_module: Any | None = None, parent_module_id: int | None = None, extra_bias: torch.Tensor | None = None, extra_bias_key: Any = None, allow_inference: bool | None = None, trusted_passthrough: bool | None = None) -> Iterator[ParentBiasHoistScope | None]
def clear_all_diffusion_graphs() -> None
```

*(Honors `AFM_DIFFUSION_GRAPH=0` to disable capture globally. During an active sample rollout, `DiffusionGraphRunner`'s fast path validates parameter versions on step 0 and skips per-step weight scans on subsequent steps when identity checks match; call `mark_new_rollout()` / `bump_rollout()` or `reset()` if mutating weights mid-rollout.)*

### 1.4 Dispatch, Route, and Provenance Telemetry

```python
# ariax_formers.core.contract
def get_dispatch_stats() -> dict[str, Any]   # {"dispatches": ..., "declines": ..., "total_dispatches": int, "total_declines": int, "by_plugin": ...}
def reset_dispatch_stats() -> None

# ariax_formers.torch.ops (get/reset_native_pf_hit_counts also re-exported on ariax_formers.torch)
def get_native_pf_hit_counts() -> dict[str, int]           # per-op CUDA kernel invocation counts
def reset_native_pf_hit_counts() -> None
def get_last_pf_route_stats() -> dict[str, Any]            # last Pairformer F+B tape-tier & budget routing metadata
def clear_last_pf_route_stats() -> None
def get_loaded_binary_provenance() -> dict[str, str | None]  # loaded core/bridge .so paths and SHA digests
def resolve_pf_vram_budget_bytes(
    budget_gb: float | str = "auto",
    device: torch.device | str | None = None,
    *,
    min_t0_bytes: int = 0,
    num_blocks: int = 0,
    seq_len: int = 0,
    c_z: int = 0,
    c_s: int = 0,
    has_single: bool = False,
) -> int  # computes explicit byte budget for pairformer_fwd(..., vram_budget_bytes=...)
```

- **Routing diagnostics enums (`ariax_formers.torch.ops`):**
  - `RouteKind(IntEnum)`: `NONE=0`, `V1_SM120A=1`, `V1_SM90A=2`, `V1_SM80=3`, `GENERIC_C128=4`, `GENERIC_C256=5`, `DIFFUSION=6`, `MSA_MODULE=7`.
  - `FallbackReason(IntFlag)`: `NONE=0`, `HAS_PAIR_MASK_2D=1`, `UNSUPPORTED_NORM=2`, `END_BIAS_NO_T=4`, `GEOM_OR_ARCH=8`, `NO_V1_SLAB=16`, `PRESERVE_INVALID_RESIDUAL=32`, `C_Z_NOT_128=64`.

---

## 2. PyTorch Pairformer, MSA, Diffusion, and All-Atom Kernels

All symbols in this section live in `ariax_formers.torch.ops` unless noted (`ModelKind`, `NormKind`, `OpFlag`, `pack_pairformer_slab`, `pack_ref_slab`, `unpack_ref_slab`, `pairformer_fwd`, `pair_only_fwd`, `pairformer_bwd`, `msa_module_fwd`, and `diff_transformer_fwd` are also re-exported directly on `ariax_formers.torch`).

### 2.1 Enums (`ModelKind`, `NormKind`, `OpFlag`)

- **`ModelKind(IntEnum)`:** `AF3=1`, `BOLTZ2=2`, `PROTENIX_V1=3`, `PROTENIX_V2=4`, `OPENFOLD3=5`, `ESMFOLD2=6`, `BOLTZGEN=7`, `CHAI1=8`, `MSA_PAIRFORMER=9`, `DIFFUSION=10`.
- **`NormKind(IntEnum)`:** `LAYER=0`, `RMS=1`, `ADALN=2`. *(Warning: in native C-ABI descriptors, value `2` represents **identity** / no normalization — `AFM_PF_NORM_IDENTITY=2` — whereas AdaLN conditioning is controlled separately via `is_adaln` / `OpFlag.SINGLE_ADALN`.)*
- **`OpFlag(IntFlag)`** (exact bit values):

| Flag | Bit | Meaning |
| :--- | :--- | :--- |
| `NONE` | `0` | Default exact BF16×BF16→FP32 execution |
| `SKIP_TRIATTN` | `1 << 0` | Skip triangle self-attention sublayers |
| `SKIP_TRIMUL` | `1 << 1` | Skip triangle multiplication sublayers |
| `TRANS_SWIGLU` | `1 << 2` | SwiGLU transition (`w_a`, `w_b`, `w_out`) instead of 2-layer **ReLU** MLP |
| `SINGLE_APB` | `1 << 3` | Enable single-track AttentionPairBias + single transition |
| `SINGLE_ADALN` | `1 << 4` | Use adaLN-Zero conditioning (`s_cond`) on single attention & transition |
| `SINGLE_PRECOMPUTED_BIAS` | `1 << 5` | Pass precomputed pair bias `[H_s, L, L]` or `[n_blocks, H_s, L, L]` instead of raw `z` |
| `TRIMUL_IN_SWAP_AB` | `1 << 6` | Swap left/right branches in `tm_in` (model-layout compatibility) |
| `TRIATTN_END_BIAS_NO_TRANSPOSE` | `1 << 7` | Do not transpose pair bias in `ta_end` |
| `OPM_BIAS_AFTER_MEAN` | `1 << 8` | Add OPM output bias after dividing by MSA count |
| `SINGLE_Q_BIAS` | `1 << 9` | Single attention Q projection includes bias `q_b` |
| `SINGLE_GO_BIAS` | `1 << 10` | Single attention gate & output projections include biases `g_b`, `o_b` |
| `TRIMUL_HAS_BIAS` | `1 << 11` | Triangle multiplication linear projections include biases |
| `TRIATTN_HAS_BIAS` | `1 << 12` | Triangle attention gate/output projections include biases |
| `OPM_HAS_LR_BIAS` | `1 << 13` | MSA OPM left/right projections include biases |
| `OPM_HAS_OUT_BIAS` | `1 << 14` | MSA OPM output projection includes bias |
| `MSA_SKIP_LAST_M_UPDATE` | `1 << 15` | Skip MSA representation update on the final MSA block (AF3/Boltz-2) |
| `SINGLE_PER_BLOCK_BIAS` | `1 << 16` | Precomputed bias has distinct slice per block (`[n_blocks, H_s, L, L]`) |
| `MASK_ALL_VALID` | `1 << 17` | Fast path: all tokens valid — supplied masks are ignored (mutually exclusive with `MASK_SEPARABLE_PADDED`) |
| `MASK_SEPARABLE_PADDED` | `1 << 18` | Pair mask is outer product of 1D `seq_mask` (mutually exclusive with `MASK_ALL_VALID`; may ignore 2D `pair_mask`) |
| `MASK_PRESERVE_INVALID_RESIDUAL` | `1 << 19` | Preserve input residual values on masked-out tokens |
| `MSA_OPM_AFTER_PWA` | `1 << 20` | Run MSA OPM after PairWeightedAveraging (Boltz-2 / BoltzGen order; Protenix uses OPM-before-PWA, OpenFold3 selects from config) |
| `FAST_MXFP8` | `1 << 21` | Opt-in **Blackwell-only** (`arch_id >= 120`, rejects Hopper SM90) MXFP8 GEMM acceleration (mutually exclusive with `FAST_FP8_F16`) |
| `FAST_FP8_F16` | `1 << 22` | Opt-in FP8/FP16 fast GEMM path (`arch_id >= 89`; mutually exclusive with `FAST_MXFP8`) |
| `COMP_HBM_STORAGE` | `1 << 23` | Compressed HBM storage for large pair tensors / tapes (`arch_id >= 89`) |
| `BWD_DET_ZERO_ATOMIC` | `1 << 24` | Deterministic zero-atomic backward pass |
| `SINGLE_TRANS_FP32` | `1 << 25` | Keep single-track transition weights & compute in FP32 |
| `DIFF_WINDOWED_COND` | `1 << 26` | Windowed conditioning path for diffusion/atom attention |
| `BOLTZGEN_DOUBLE_GATE` | `1 << 27` | BoltzGen double-gated conditioned transition (`w_swish`, `w_ab`, `w_ba`) |
| `BOLTZGEN_MINIFORMER` | `1 << 28` | BoltzGen Miniformer layout marker (rejected by generic Pairformer trunk; use `boltzgen_miniformer_fwd`) |
| `TRIMUL_MXFP8` | `1 << 29` | Opt-in MXFP8 on TriMul — **requires `FAST_MXFP8` and `arch_id >= 120`** (cannot be set independently) |
| `DIFF_SCOND_BROADCAST_B` | `1 << 30` | Broadcast unbatched `s_cond` (`[L, C_s_cond]` or `[1, L, C_s_cond]`) across diffusion batch `B` |
| `DIFF_PRECOMP_E4M3_BIAS` | `1 << 31` | Precomputed diffusion pair bias quantized in `float8_e4m3fn` with FP32 `pair_bias_scales` |
| `DIFF_QK_NORM` | `1 << 32` | Apply per-head Q/K normalization (CUDA packer validates width `D_s`) |
| `DIFF_POST_LNORM` | `1 << 33` | Apply post-LayerNorm on conditioned transition output |
| `ATOM_KV_CHAINED` | `1 << 34` | AtomTransformer chained KV adaLN mode (mutually exclusive with `ATOM_KV_PARALLEL`) |
| `ATOM_KV_PARALLEL` | `1 << 35` | AtomTransformer parallel KV adaLN mode (mutually exclusive with `ATOM_KV_CHAINED`) |
| `ATOM_SWA_ROPE` | `1 << 36` | Sliding-window atom attention with 3D RoPE (`±half_window`) |
| `DIFF_SWIGLU_SWAP_AB` | `1 << 37` | Swap SwiGLU gate (`a`) and value (`b`) branches |
| `SINGLE_SEQ_FP32` | `1 << 38` | Keep entire single-sequence track (`s`, attention, transition) in strict FP32 |

### 2.2 Pairformer, Pair-Only, MSA, and DiffusionTransformer Ops

#### Native CUDA Dimension & Runtime Envelope
- **Contiguity & workspace:** Native CUDA activations and slabs must be contiguous on the target CUDA device; `cublas_ws` must be a 256B-aligned CUDA `uint8` buffer meeting `query_pairformer_sizes()["cublas_ws_bytes"]` (standard allocation: `32 MiB`).
- **Supported widths & caps:**
  - `C_z` and `C_z_mid` (when TriMul is enabled): **multiples of 64** in `64..512`.
  - `C_s`: `0, 128, 256, 384, 512, 768, 1024`; `H_s` in `{4, 8, 16, 32}`; `D_s` in `{16, 24, 32, 48, 64}`.
  - `H_tri` in `1..16`; `D_tri` in `{16, 32, 64}` with `(H_tri * D_tri) % 32 == 0`.
  - `C_m` in `{0, 64, 128, 192, 256, 464}`; MSA requires `H_m = 8`, `D_m` in `{8, 32}`, `c_opm = 32`.
  - Engine caps: `n_blocks <= 64`, `L <= 2048`, `N_msa <= 5120`, `B_samples <= 64`, `trans_factor` in `{2, 4}`.
- **Mask semantics:** Masks are **validity masks** (`1` = valid, `0` = padded). Non-byte masks are converted via `> 0.5`; do **not** pass additive attention biases (e.g. `0 / -1e9`) as `seq_mask`/`pair_mask`.

- **MSA & `c_z=0` packing rules:** Pass `model_kind=ModelKind.MSA_PAIRFORMER` whenever `c_m > 0` (MSA weights are only packed/validated under `MSA_PAIRFORMER`; other `ModelKind` values exclude MSA weights). When `c_z=0` (e.g., precomputed-bias diffusion stacks), pair-stream weights (`tri_mul`, `tri_attn`, pair transitions, and pair norms) are excluded from the slab.

#### `pack_pairformer_slab`, `query_pairformer_sizes`, and Reference Slab Helpers

```python
def pack_pairformer_slab(
    weights_dict: Mapping[str, torch.Tensor],
    *,
    device: torch.device | str,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z: int,                         # multiple of 64 in 64..512 (or 0 for precomputed-bias diffusion)
    c_z_mid: int,                     # multiple of 64 when TriMul enabled
    c_s: int,                         # 0 or in {128, 256, 384, 512, 768, 1024}
    c_m: int,                         # 0 or in {64, 128, 192, 256, 464}
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    h_m: int,
    d_m: int,
    trans_factor: int,                # native CUDA requires 2 or 4
    eps_norm: float = 1e-5,
    norm_has_offset: bool = True,
    arch_id: int = 0,                 # 0 = auto-detect from device
    b_samples: int = 1,
    seq_len_hint: int = 8,
    n_msa_hint: int = 0,
    c_opm: int = 32,                  # native CUDA MSA OPM requires 32
    opm_eps: float = 1e-3,
    attn_mask_bias: float = -1e6,
    c_s_cond: int = 0,                # 0 => c_s_cond == c_s
    norm_kind: int = 0,
    single_trans_hidden: int = 0,     # 0 => inferred or c_s * trans_factor
) -> torch.Tensor                     # 256B-aligned uint8 CUDA slab, or unaligned NumPy-backed CPU ref slab

def query_pairformer_sizes(
    z: torch.Tensor,
    *,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    c_s: int = 0,
    c_m: int = 0,
    c_opm: int = 0,
    h_tri: int = 0,
    d_tri: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    h_m: int = 0,
    d_m: int = 0,
    pair_trans_hidden: int = 0,
    single_trans_hidden: int = 0,
    msa_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e6,
    opm_eps: float = 1e-3,
    norm_has_offset: bool = True,
    save_for_bwd: bool = False,
    b_samples: int = 1,
    n_msa: int = 0,
    arch_id: int = 0,
    trans_factor: int = 0,
    vram_budget_bytes: int = 0,
) -> dict[str, int] | None            # {"block_stride_bytes", "slab_bytes", "fwd_scratch_bytes", "bwd_tape_bytes", "cublas_ws_bytes", "align_bytes"} on CUDA, else None

def pack_ref_slab(tensors: Mapping[str, torch.Tensor], *, model_kind: int, op_flags: int, n_blocks: int, device: torch.device | str = "cpu") -> torch.Tensor
def unpack_ref_slab(weight_slab: torch.Tensor, *, device: torch.device | None = None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]
```

- **Canonical `weights_dict` block keys** (prefix `b{i}.` for `i in range(n_blocks)`):
  - `tm_out.{ln_in.w, ln_in.b, ln_out.w, ln_out.b, pa.w, ga.w, pb.w, gb.w, o.w, go.w}` (+ `pa.b, ga.b, pb.b, gb.b, o.b, go.b` with `TRIMUL_HAS_BIAS`); same for `tm_in`.
  - `ta_start.{ln.w, ln.b, q.w, k.w, v.w, g.w, b.w, o.w}` (+ `g.b, o.b` with `TRIATTN_HAS_BIAS`); same for `ta_end`.
  - `tz.{ln.w, ln.b, a.w, b.w, o.w}` (SwiGLU) or `tz.{ln.w, ln.b, w1.w, w1.b, w2.w, w2.b}` (ReLU MLP).
  - `apb.{ln_s.w, ln_s.b, ln_z.w, ln_z.b, z.w, q.w, k.w, v.w, g.w, o.w}` (+ `q.b, g.b, o.b`, `q_norm.{w,b}`, `k_norm.{w,b}`; for adaLN diffusion replace `ln_s.*` with `adaln.{ln_s.w, gamma.w, gamma.b, beta.w}, og.{w,b}`, and optional `kv_adaln.{ln_s.w, gamma.w, gamma.b, beta.w}` or `swa_mod.{w,b}`).
  - `ts.{ln.w, ln.b, a.w, b.w, o.w}` (Pairformer single transition) or `ct.{adaln.ln_s.w, adaln.gamma.w, adaln.gamma.b, adaln.beta.w, a.w, b.w, o.w, og.w, og.b}` (+ `swish.w, ab.w, ba.w` for `BOLTZGEN_DOUBLE_GATE`; `post_ln.{w,b}` for `DIFF_POST_LNORM`).
  - `opm.{ln.w, ln.b, a.w, b.w, o.w}` (+ `a.b, b.b` with `OPM_HAS_LR_BIAS`, `o.b` with `OPM_HAS_OUT_BIAS`), `pwa.{ln_m.w, ln_m.b, ln_z.w, ln_z.b, b.w, v.w, g.w, o.w, o.b}`, `tm.{ln.w, ln.b, a.w, b.w, o.w}` (MSA module).

#### `pairformer_fwd`, `pair_only_fwd`, `pairformer_bwd`, `msa_module_fwd`, `diff_transformer_fwd`

```python
def pairformer_fwd(
    s: torch.Tensor,                      # [L, C_s] or [B, L, C_s] (1 <= B <= 64) BF16 (or FP32 with SINGLE_SEQ_FP32)
    z: torch.Tensor,                      # [L, L, C_z] or [B, L, L, C_z] (1 <= B <= 64) BF16 (C_z multiple of 64 in 64..512)
    seq_mask: torch.Tensor,               # [L] or [B, L] uint8/bool/float (validity > 0.5)
    pair_mask: torch.Tensor,              # [L, L] or [B, L, L] uint8/bool/float (validity > 0.5)
    weight_slab: torch.Tensor,            # uint8 slab from pack_pairformer_slab
    cublas_ws: torch.Tensor,              # uint8 workspace from allocate_cublas_workspace
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    pair_trans_hidden: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    save_for_bwd: bool,                   # MUST be True on CUDA to produce a backward tape
    vram_budget_bytes: int = 0,           # 0 = minimal T0 boundary tape; use resolve_pf_vram_budget_bytes() for auto budgeting
    extra_single_attn_bias: Optional[torch.Tensor] = None,  # contiguous [L, L] BF16/FP32, active single track with B == 1 only; rejected by native backward
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (s_out, z_out, tape); F+B via autograd when save_for_bwd=True

def pair_only_fwd(
    z: torch.Tensor,                      # [L, L, C_z] or [B, L, L, C_z] (1 <= B <= 64) BF16
    pair_mask: torch.Tensor,              # [L, L] or [B, L, L]
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    pair_trans_hidden: int,
    eps_norm: float,
    norm_has_offset: bool,
    save_for_bwd: bool,                   # MUST be True on CUDA for backward
    vram_budget_bytes: int = 0,           # 0 = minimal T0 boundary tape
) -> Tuple[torch.Tensor, torch.Tensor]    # (z_out, tape); F+B via autograd when save_for_bwd=True

def pairformer_bwd(
    ds_out: torch.Tensor,
    dz_out: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,                   # non-empty uint8 tape returned by pairformer_fwd(..., save_for_bwd=True)
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    pair_trans_hidden: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    norm_has_offset: bool,
    vram_budget_bytes: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]    # (ds_in, dz_in)

def msa_module_fwd(
    m: torch.Tensor,                      # [N_msa, L, C_m] or [1, N_msa, L, C_m] BF16
    z: torch.Tensor,                      # [L, L, C_z] or [1, L, L, C_z] BF16
    msa_mask: torch.Tensor,               # [N_msa, L] or [1, N_msa, L]
    pair_mask: torch.Tensor,              # [L, L] or [1, L, L]
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    c_z_mid: int,
    c_opm: int,                           # native CUDA requires 32
    h_tri: int,
    d_tri: int,
    h_msa: int,
    d_msa: int,
    pair_trans_hidden: int,
    msa_trans_hidden: int,
    eps_norm: float,
    opm_eps: float,
    norm_has_offset: bool,
    save_for_bwd: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (m_out, z_out, tape); F only (PyTorch F+B via pf_grad_apply_v1 kind=2)

def diff_transformer_fwd(
    a: torch.Tensor,                      # [B, L, C_s] BF16
    s_cond: torch.Tensor,                 # [B, L, C_s_cond] BF16 (or [L, C_s_cond]/[1, L, C_s_cond] with DIFF_SCOND_BROADCAST_B)
    z_bias: torch.Tensor,                 # raw [L, L, C_z]/[1, L, L, C_z] BF16, or precomp [H_s, L, L]/[n_blocks, H_s, L, L] BF16 or float8_e4m3fn/uint8
    seq_mask: torch.Tensor,               # shared [L] or [1, L] on native CUDA (nonempty [B, L] with B>1 fails validation unless MASK_ALL_VALID)
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    single_trans_hidden: int,
    eps_norm: float,
    attn_mask_bias: float,
    save_for_bwd: bool,
    pair_bias_scales: Optional[torch.Tensor] = None,  # FP32 [H_s] or [n_blocks, H_s] with DIFF_PRECOMP_E4M3_BIAS
    c_s_cond: int = 0,                    # 0 => infers s_cond.shape[-1]
    norm_kind: int = 0,                   # NormKind.LAYER (0) or NormKind.RMS (1)
) -> Tuple[torch.Tensor, torch.Tensor]    # (a_out, tape); F only (PyTorch F+B via pf_grad_apply_v1 kind=3)
```

- **CUDA autograd (`F+B`) caveats:** `pairformer_fwd` and `pair_only_fwd` require **`save_for_bwd=True`** on CUDA to allocate a valid native backward tape — calling `.backward()` on an empty tape raises `RuntimeError`. Native backward also rejects `extra_single_attn_bias`, fast FP8 (`FAST_MXFP8` / `FAST_FP8_F16`), `SINGLE_SEQ_FP32` / `SINGLE_TRANS_FP32`, and `COMP_HBM_STORAGE` when TriMul is enabled. For `msa_module_fwd`, `diff_transformer_fwd`, `atom_transformer_fwd`, and `atom_swa_transformer_fwd`, use the PyTorch-only `pf_grad_apply_v1` API in [Section 2.4](#24-segmented-all-atom-backprop-pf_grad__v1-pytorch-cuda-only).

### 2.3 All-Atom Window/SWA Attention, Bias Precompute, Kabsch, EDM, and Diffusion Adapters

```python
def atom_window_attn_fwd(
    a_in: torch.Tensor,                   # [B, N_atoms, C_atom] BF16
    w_qkvg: torch.Tensor,                 # [4*H*D, C_atom] BF16 (always 4 projections even when has_gate=False)
    o_w: torch.Tensor,                    # [C_atom, H*D] BF16
    q_b: torch.Tensor,                    # [H*D] FP32 or empty
    g_b: torch.Tensor,                    # [H*D] FP32 or empty
    o_b: torch.Tensor,                    # [C_atom] FP32 or empty
    z_atom_in: torch.Tensor,              # [W, 32, 128, C_z] BF16 or empty (no leading batch dim)
    atom_pair_bias_in: torch.Tensor,      # precomputed [W, H, 32, 128] BF16 or empty (no leading batch dim)
    ln_z_s: torch.Tensor,                 # [C_z] FP32 or empty
    ln_z_b: torch.Tensor,                 # [C_z] FP32 or empty
    z_proj_w: torch.Tensor,               # [H, C_z] BF16 or empty
    z_proj_b: torch.Tensor,               # [H] FP32 or empty
    q_window_start: torch.Tensor,         # empty for native CUDA default disjoint 32-atom windows (nonempty [W] int32 uses ref)
    k_window_start: torch.Tensor,         # [W] int32 or empty
    atom_mask_u8: torch.Tensor,           # shared 1D [N_atoms] uint8 (CUDA) or empty (bool mask uses ref)
    cublas_ws: torch.Tensor,
    h_heads: int,
    d_head: int,
    w_windows: int = 0,
    norm_z_kind: int = 0,
    norm_z_scale: bool = True,
    norm_z_offset: bool = False,
    clamp_k_window: bool = False,
    has_gate: bool = True,
    share_4win: int = 0,
    eps_z: float = 1e-5,
    scale_override: float = 0.0,
    mask_bias: float = -1e9,
    op_flags: int = 0,
    save_bias: bool = False,
    save_lse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (a_out, saved_bias, saved_lse); F only (backward raises NotImplementedError)

def atom_transformer_fwd(
    a: torch.Tensor,                      # [B, N_atoms, C_atom] BF16
    s_cond: torch.Tensor,                 # [B, N_atoms, C_s_cond] (or [N_atoms, C_s_cond] / [1, N_atoms, C_s_cond]) BF16
    pair_bias_or_z: torch.Tensor,         # CUDA requires SINGLE_PRECOMPUTED_BIAS + BF16 [W,H,32,128] or [n_blocks,W,H,32,128]; raw [W,32,128,C_z] is ref-only
    atom_mask: torch.Tensor,              # [N_atoms] or [B, N_atoms] uint8/bool/float
    weight_slab: torch.Tensor,            # uint8 slab from pack_pairformer_slab
    cublas_ws: torch.Tensor,
    *,
    op_flags: int,                        # supports ATOM_KV_CHAINED, ATOM_KV_PARALLEL, SINGLE_PRECOMPUTED_BIAS, DIFF_QK_NORM, DIFF_POST_LNORM, BOLTZGEN_DOUBLE_GATE, DIFF_SWIGLU_SWAP_AB
    n_blocks: int,
    h_s: int,
    d_s: int,
    w_q: int = 32,
    w_k: int = 128,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e9,
) -> torch.Tensor                         # [B, N_atoms, C_atom] BF16; F only (PyTorch F+B via pf_grad_apply_v1 kind=4)

def atom_swa_transformer_fwd(
    a: torch.Tensor,                      # [B, N_atoms, C_atom] BF16
    mod_6way: torch.Tensor,               # precomputed 6-way modulation, last dim == 6*C_atom (native general layout: [n_blocks, 1 or B, N_atoms, 6*C_atom]; raw conditioning rejected)
    rope_cos: torch.Tensor,               # matching shape/dtype with rope_sin, last dim D_s//2 or D_s (or empty to disable RoPE)
    rope_sin: torch.Tensor,               # matching shape/dtype with rope_cos
    atom_mask: torch.Tensor,              # [N_atoms] or [B, N_atoms] uint8/bool or empty
    weight_slab: torch.Tensor,            # uint8 slab from pack_pairformer_slab (with OpFlag.ATOM_SWA_ROPE)
    cublas_ws: torch.Tensor,
    *,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    half_window: int = 64,                # symmetric +-64 sliding window
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    has_gate: bool = False,
    mod_silu: bool = False,
    zero_invalid_q: bool = False,
    zero_invalid_attn_only: bool = False, # mutually exclusive with zero_invalid_q; preserves padded residuals & FFN while zeroing invalid attention outputs
    rope_interleaved: bool = False,
) -> torch.Tensor                         # [B, N_atoms, C_atom] BF16; F only (PyTorch F+B via pf_grad_apply_v1 kind=5)
```

```python
def bias_projection_pack_v2(
    weights: Sequence[Mapping[str, torch.Tensor]],  # per-block dicts: z_proj_w [H_s, C_z]; default flags=5 also requires ln_z_s [C_z] and z_proj_b [H_s] (ln_z_b required if bit 1 set)
    *,
    num_blocks: int,
    c_z: int,
    h_s: int,
    norm_kind: int = 0,                   # native accepts 0 (LayerNorm), 1 (RMSNorm), 2 (identity / none, AFM_PF_NORM_IDENTITY); rejects 3
    flags: int = 5,                       # bit 0: LN_SCALE, bit 1: LN_OFFSET, bit 2: PROJ_BIAS
    eps: float = 1e-5,
    generation: int = 0,
    device: torch.device | str | None = None,
) -> torch.Tensor                         # immutable uint8 v2 projection slab (256B-aligned on CUDA)

def diff_precompute_biases_v2(
    z: torch.Tensor,                      # source_layout=0: raw [L,L,C_z]; 1: packed [L,L,T*H] (opt leading 1); 2: [T,H,L,L]
    weight_slab: Optional[torch.Tensor] = None,  # MUST be a v2 projection slab from bias_projection_pack_v2 for native raw-z projection (untagged Pairformer slabs route to legacy diff_precompute_biases and drop pair_mask/mask_bias)
    cublas_ws: Optional[torch.Tensor] = None,
    *,
    model_kind: int = int(ModelKind.DIFFUSION),
    op_flags: int = 0,
    n_blocks: int,
    h_s: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,               # native v2 disables E4M3 when seq_mask or pair_mask is nonempty (returns BF16 + empty scales)
    extra_attn_bias: Optional[torch.Tensor] = None,
    seq_mask: Optional[torch.Tensor] = None,
    pair_mask: Optional[torch.Tensor] = None,
    source_layout: Optional[int] = None,  # 0=raw [L,L,C_z], 1=packed [L,L,T*H], 2=[T,H,L,L]
    z_channels: int = 0,
    proj_flags: int = 5,
    norm_kind: int = 0,
    mask_bias: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]    # (bias: [n_blocks, h_s, L, L] BF16/E4M3, scales: [n_blocks, h_s] FP32 or empty)

def diff_precompute_biases(
    z: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    *,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    extra_attn_bias: Optional[torch.Tensor] = None,
    seq_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]    # legacy v1 Pairformer-slab bias precompute

def kabsch_align_fwd(
    x_src: torch.Tensor,                  # [B, N, 3] or [N, 3] FP32
    x_tgt: torch.Tensor,                  # [B, N, 3] or [N, 3] FP32
    weights: torch.Tensor,                # [B, N] or [N] FP32 non-negative atom weights
) -> torch.Tensor                         # [B, N, 3] or [N, 3] FP32 (FP64 covariance + Jacobi SVD with det(R) = +1)

def diff_edm_pre_v2(
    x: torch.Tensor,                      # [B, N, 3] FP32
    noise: Optional[torch.Tensor],        # [B, N, 3] FP32 Gaussian noise; passing None sets effective noise_scale to 0 (deterministic, NO Philox synthesis)
    sigma_sched: torch.Tensor,            # [T+1] FP32
    step_idx: int | torch.Tensor,
    *,
    aug_rot: Optional[torch.Tensor] = None,       # [B, 3, 3] FP32
    aug_trans: Optional[torch.Tensor] = None,     # [B, 3] FP32
    atom_weights: Optional[torch.Tensor] = None,  # [B, N] or [N] FP32
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    gamma_policy: int = 0,
    center: bool = False,
    sigma_data: float = 0.0,
    seed_k0: int = 0,
    seed_k1: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (x_noisy_in, x_aug, t_hat) FP32

def diff_edm_post_v2(
    x_aug: torch.Tensor,                  # [B, N, 3] FP32
    x_denoised: torch.Tensor,             # [B, N, 3] FP32
    sigma_sched: torch.Tensor,            # [T+1] FP32
    step_idx: int | torch.Tensor,
    *,
    align_weights: Optional[torch.Tensor] = None,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
    do_kabsch: bool = False,
) -> torch.Tensor                         # [B, N, 3] FP32 updated coordinates

def diff_edm_step_update(
    x: torch.Tensor,                      # [B, N, 3] FP32
    x_denoised: torch.Tensor,             # [B, N, 3] FP32
    noise: Optional[torch.Tensor],        # [B, N, 3] FP32 or None (None sets effective noise scale to 0)
    sigma_sched: torch.Tensor,            # [T+1] FP32
    step_idx: int | torch.Tensor,
    *,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
    gamma_policy: int = 0,
) -> torch.Tensor                         # [B, N, 3] FP32 (zero host-sync EDM step)
```

- **Unified diffusion & atom adapters (`ariax_formers.torch.diffusion_adapters`):**
  - `detect_unified_diffusion_transformer(mod) -> UnifiedDiffusionSpec | None`, `extract_unified_diffusion_weights(mod, spec=None) -> dict[str, torch.Tensor]`
  - `detect_unified_atom_transformer(mod) -> UnifiedAtomSpec | None`, `extract_unified_atom_weights(mod, spec=None) -> dict[str, torch.Tensor]`
  - `repack_boltz2_packed_bias(packed_z, n_blocks, h_s, *, contiguous=True) -> torch.Tensor`
  - `DiffusionDenoiserPolicy`, `bf16_denoiser_enabled() -> bool`.

### 2.4 Segmented All-Atom Backprop (`pf_grad_*_v1`, PyTorch CUDA only)

Native CUDA frozen-weight `F+B` engine with configurable segment checkpointing (`segment_blocks=0` for compact T0 tape, `segment_blocks=k >= 1` for segmented replay) covering all five stack kinds: `1=Pairformer`, `2=MSAModule`, `3=DiffusionTransformer`, `4=AtomWindow`, `5=AtomSWA`. Prebuild ahead of time (`ariax-formers prebuild --backend cuda`) or call `ext = ariax_formers.torch.load_torch_ext(allow_build=True)` (checking `if ext is None:`) before standalone CUDA calls if no trunk op has loaded the bridge yet.

```python
def pf_grad_query_v1(spec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, int] | None  # returns status dict when bridge loaded (does NOT check AFM_GRAD_MODULES); None if bridge absent

def pf_grad_save_v1(
    spec: dict[str, Any],
    cfg: dict[str, Any],
    slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    x_primary: torch.Tensor,
    *,
    x_aux: Optional[torch.Tensor] = None,
    x_cond: Optional[torch.Tensor] = None,
    x_bias: Optional[torch.Tensor] = None,
    seq_mask_u8: Optional[torch.Tensor] = None,
    pair_mask_2d_u8: Optional[torch.Tensor] = None,
    msa_mask_u8: Optional[torch.Tensor] = None,
    seq_weights_f32: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (y_primary, y_aux, tape)

def pf_grad_bwd_v1(
    spec: dict[str, Any],
    cfg: dict[str, Any],
    slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    x_primary: torch.Tensor,
    dy_primary: torch.Tensor,
    *,
    x_aux: Optional[torch.Tensor] = None,
    x_cond: Optional[torch.Tensor] = None,
    x_bias: Optional[torch.Tensor] = None,
    dy_aux: Optional[torch.Tensor] = None,
    seq_mask_u8: Optional[torch.Tensor] = None,
    pair_mask_2d_u8: Optional[torch.Tensor] = None,
    msa_mask_u8: Optional[torch.Tensor] = None,
    seq_weights_f32: Optional[torch.Tensor] = None,
    need_dx_aux: bool = False,
    need_dx_cond: bool = False,
    need_dx_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]  # (dx_primary, dx_aux, dx_cond, dx_bias)

def pf_grad_apply_v1(
    module_name: str,                     # gated by AFM_GRAD_MODULES (e.g. "all" or "msa,diff,atom")
    spec: dict[str, Any],
    cfg: dict[str, Any],
    slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    x_primary: torch.Tensor,
    *,
    x_aux: Optional[torch.Tensor] = None,
    x_cond: Optional[torch.Tensor] = None,
    x_bias: Optional[torch.Tensor] = None,
    seq_mask_u8: Optional[torch.Tensor] = None,
    pair_mask_2d_u8: Optional[torch.Tensor] = None,
    msa_mask_u8: Optional[torch.Tensor] = None,
    seq_weights_f32: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor] | None  # (y_primary, y_aux) wired into PyTorch autograd, or None when AFM_GRAD_MODULES disables module_name / bridge absent

def pf_grad_route_stats_v1(*, reset: bool = False) -> dict[str, int] | None
```

- **Key `spec` fields:** `kind` (`1..5`), `flags` (bitmask: `1<<0` `SAVE_O_RES`, `1<<1` `BROADCAST_SCOND`, `1<<2` `OPM_AFTER_PWA`, `1<<3` `OPM_BIAS_AFTER_MEAN`, `1<<4` `MSA_SKIP_LAST_M`, `1<<5` `PER_BLOCK_BIAS`, `1<<6` `PRECOMP_BIAS`, `1<<7` `ACCUM_DX`, `1<<8` `SKIP_FWD_REPLAY`, `1<<9` `USE_MOD_PRECOMP`, `1<<10` `MOD_SILU`, `1<<11` `MOD_BCAST_B`, `1<<12` `ROPE_BCAST_B`, `1<<13` `ZERO_INVALID_Q`, `1<<14` `MASK_BATCH`), `segment_blocks` (`0` = T0, `k >= 1` = replay segment length), `n_atoms`, `half_window`, `kv_mode` (`0`=NONE, `1`=CHAINED, `2`=PARALLEL), `ffn_mode` (`0`=SWIGLU, `1`=DOUBLE_GATE, `2`=SWIGLU_UG), `c_s_cond`, `rope_width`, `rope_layout`, `rope_is_bf16`, `clamp_k_window`, `save_o_res`, `has_qk_norm`, `has_post_ln`, `has_gate`.
- **Kind-dependent tensor mapping:** `kind=1` (Pairformer): `x_primary=z`, `x_aux=s`; `kind=2` (MSA): `x_primary=m`, `x_aux=z` (+ `msa_mask_u8`, `seq_weights_f32`); `kind=3` (Diffusion): `x_primary=a`, `x_aux=z` (optional when `PRECOMP_BIAS` is set), `x_cond=s_cond`, `x_bias=pair_bias_in`; `kind=4` (AtomWindow): `x_primary=a`, `x_aux=z_atom` (optional), `x_cond=s_cond`, `x_bias=atom_pair_bias`, `seq_mask_u8=atom_mask_u8`, and `msa_mask_u8` / `seq_weights_f32` are repurposed as optional `int32` `q_window_start` / `k_window_start`; `kind=5` (AtomSWA): `x_primary=a`, `x_aux=mod_6way` (when `USE_MOD_PRECOMP` is set, else `c_cond`), `x_cond=rope_cos`, `x_bias=rope_sin`, `seq_mask_u8=atom_mask_u8` (RoPE tensors are not differentiated).
- **Key `cfg` fields:** `model_kind`, `op_flags`, `L`, `B_samples`, `N_msa`, `num_blocks`, `C_z`, `C_z_mid`, `C_s`, `C_m`, `H_tri`, `D_tri`, `H_s`, `D_s`, `H_m`, `D_m`, `trans_factor`, `ln_eps_f32`, `norm_has_offset`, `arch_id`, `vram_budget_bytes`, `c_s_cond`.
- `pf_grad_save_v1` and `pf_grad_bwd_v1` raise `RuntimeError` when the native CUDA bridge is unavailable; `pf_grad_query_v1`, `pf_grad_route_stats_v1`, and `pf_grad_apply_v1` return `None` (`pf_grad_apply_v1` also defaults to disabled via empty `AFM_GRAD_MODULES`).

### 2.5 Opt-In W8A16 Capacity Mode (`w8_*_v1`, CUDA & Apple Silicon MPS, inference-only)

Weight-only 8-bit (`W8A16`) linear and fused-SwiGLU inference GEMM on **CUDA and Apple Silicon MPS** (MPS dispatches automatically when `src_w`/`x_in` live on `mps`, or when `device="mps"` is passed to `w8_query_v1`). On CUDA, prebuild ahead of time (`ariax-formers prebuild --backend cuda`) or call `ext = ariax_formers.torch.load_torch_ext(allow_build=True)` (checking `if ext is None:`) if the bridge is not yet loaded. **Precision firewall:** `w8_pack_v1` and `w8_fwd_v1` require **both** `AFM_PRECISION=fast` and `AFM_W8=esmc|diff|all` and raise `RuntimeError` if any weight/input has `requires_grad=True` or sets `REQUIRES_GRAD` (`1 << 2`). `w8_query_v1` is a pure sizing query and bypasses the Python firewall. On MPS, query format support via `ariax_formers.metal._mps_dispatch.w8_capabilities()` / `w8_bridge_ready(device, fmt)` (supported `AFM_W8_FORMAT` values: `e4m3_g32` / `e4m3_g32_ue8m0`, `e4m3_g32_bf16`, `int8_g128`; sub-8-bit tokens are rejected).

```python
def w8_query_v1(
    format_id: int,                       # 1 = INT8_G128 (requires scale_dtype=0), 2 = E4M3_G32 (pass matching scale_dtype: w8_query_v1 defaults to 0, w8_pack_v1 defaults to 1)
    flags: int,                           # bitmask (see below)
    out_features: int,
    in_features: int,
    *,
    role: int = 0,                        # 0=NONE, 1..4=ESMC_{QKV,O,FFN_UP,FFN_DOWN}, 5..9=DIFF_{QKV,O,FFN_UP,FFN_DOWN,COND}, 10=GENERIC
    scale_dtype: int = 0,                 # 0 = BF16 (required for INT8_G128), 1 = UE8M0
    m_tokens: int = 0,
    arch_id: int = 0,
    device: Any = None,                   # "mps" / torch.device("mps") / MPS tensor queries the MPS bridge; None + arch_id=0 checks CUDA first, then MPS on Apple Silicon unless disabled (AFM_MPS=0 / AFM_BACKEND=cpu)
) -> dict[str, int] | None                # {"status", "slab_bytes", "padded_in", "n_groups", "weight_off", "scale_off", "bias_off", "weight_bytes", "scale_bytes"} on CUDA or MPS, else None

def w8_pack_v1(
    src_w: torch.Tensor,                  # 2D [out_features, in_features] BF16, FP16 (MPS/bridge), or FP32 (requires_grad=False)
    *,
    src_bias: Optional[torch.Tensor] = None,  # 1D [out_features] FP32
    format_id: int = 2,                   # pass scale_dtype=0 when using format_id=1 (INT8_G128)
    flags: int = 3,                       # FAST_MODE (1<<0) | OPT_IN (1<<1)
    role: int = 0,
    scale_dtype: int = 1,                 # UE8M0 (compatible with format_id=2; use 0 for format_id=1)
    arch_id: int = 0,
) -> torch.Tensor                         # 256B-aligned uint8 quantized CUDA or MPS slab

def w8_fwd_v1(
    x_in: torch.Tensor,                   # rank >= 2 [..., in_features] BF16 or FP32 (bridge derives X_IN_FP32 from x_in.dtype)
    slab: torch.Tensor,
    out_features: int,
    in_features: int,
    *,
    format_id: int = 2,
    flags: Optional[int] = None,          # inherits pack flags only while Python slab metadata is alive; otherwise defaults to 3 (pass explicitly if deserializing)
    role: int = 0,
    scale_dtype: int = 1,                 # use 0 for format_id=1 (INT8_G128)
    arch_id: int = 0,
) -> torch.Tensor                         # [..., out_features] (or [..., out_features // 2] with SWIGLU flag)
```

- **`flags` bits:** `1 << 0` `FAST_MODE`, `1 << 1` `OPT_IN`, `1 << 2` `REQUIRES_GRAD` (always rejected), `1 << 3` `SWIGLU` (halves output width), `1 << 4` `HAS_BIAS`, `1 << 5` `OUT_FP32`, `1 << 6` `X_IN_FP32` (auto-derived by bridge from `x_in.dtype`).

### 2.6 Complete Copy-Paste Example (Pairformer `F+B` and DiffusionTransformer)

Uses valid native CUDA widths (`C_z=64`, `C_s=128`, `H_s=4`, `D_s=32`) and real weights (no placeholders); runs on both CUDA (native engine) and CPU (reference slab fallback):

```python
import torch
from ariax_formers.torch import allocate_cublas_workspace
from ariax_formers.torch.ops import (
    ModelKind,
    NormKind,
    OpFlag,
    diff_transformer_fwd,
    pack_pairformer_slab,
    pairformer_fwd,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
ws = allocate_cublas_workspace(device)

# --- 1) Pack and run a 1-block Pairformer with autograd (F+B) ---
# Native CUDA requires C_z/C_z_mid multiples of 64 and C_s in {128, 256, 384, 512, 768, 1024}
L, C_z, C_z_mid, C_s = 16, 64, 64, 128
H_tri, D_tri, H_s, D_s = 4, 16, 4, 32
tf = 2  # trans_factor in {2, 4}
pt_h, st_h = C_z * tf, C_s * tf
pf_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB | OpFlag.MASK_ALL_VALID)

def _w(out_d, in_d):
    return torch.randn(out_d, in_d, device=device, dtype=torch.bfloat16) * 0.02

def _ones(d):
    return torch.ones(d, device=device, dtype=torch.float32)

def _zeros(d):
    return torch.zeros(d, device=device, dtype=torch.float32)

pf_weights = {
    # Triangle multiplication outgoing & incoming
    **{
        f"b0.{tm}.{k}": v
        for tm in ("tm_out", "tm_in")
        for k, v in (
            ("ln_in.w", _ones(C_z)), ("ln_in.b", _zeros(C_z)),
            ("ln_out.w", _ones(C_z_mid)), ("ln_out.b", _zeros(C_z_mid)),
            ("pa.w", _w(C_z_mid, C_z)), ("ga.w", _w(C_z_mid, C_z)),
            ("pb.w", _w(C_z_mid, C_z)), ("gb.w", _w(C_z_mid, C_z)),
            ("o.w", _w(C_z, C_z_mid)), ("go.w", _w(C_z, C_z)),
        )
    },
    # Triangle attention starting & ending
    **{
        f"b0.{ta}.{k}": v
        for ta in ("ta_start", "ta_end")
        for k, v in (
            ("ln.w", _ones(C_z)), ("ln.b", _zeros(C_z)),
            ("q.w", _w(H_tri * D_tri, C_z)), ("k.w", _w(H_tri * D_tri, C_z)),
            ("v.w", _w(H_tri * D_tri, C_z)), ("g.w", _w(H_tri * D_tri, C_z)),
            ("b.w", _w(H_tri, C_z)), ("o.w", _w(C_z, H_tri * D_tri)),
        )
    },
    # Pair SwiGLU transition
    "b0.tz.ln.w": _ones(C_z), "b0.tz.ln.b": _zeros(C_z),
    "b0.tz.a.w": _w(pt_h, C_z), "b0.tz.b.w": _w(pt_h, C_z), "b0.tz.o.w": _w(C_z, pt_h),
    # Single AttentionPairBias + SwiGLU transition
    "b0.apb.ln_s.w": _ones(C_s), "b0.apb.ln_s.b": _zeros(C_s),
    "b0.apb.ln_z.w": _ones(C_z), "b0.apb.ln_z.b": _zeros(C_z),
    "b0.apb.z.w": _w(H_s, C_z),
    "b0.apb.q.w": _w(H_s * D_s, C_s), "b0.apb.k.w": _w(H_s * D_s, C_s),
    "b0.apb.v.w": _w(H_s * D_s, C_s), "b0.apb.g.w": _w(H_s * D_s, C_s),
    "b0.apb.o.w": _w(C_s, H_s * D_s),
    "b0.ts.ln.w": _ones(C_s), "b0.ts.ln.b": _zeros(C_s),
    "b0.ts.a.w": _w(st_h, C_s), "b0.ts.b.w": _w(st_h, C_s), "b0.ts.o.w": _w(C_s, st_h),
}

pf_slab = pack_pairformer_slab(
    pf_weights,
    device=device,
    model_kind=int(ModelKind.AF3),
    op_flags=pf_flags,
    n_blocks=1,
    c_z=C_z, c_z_mid=C_z_mid, c_s=C_s, c_m=0,
    h_tri=H_tri, d_tri=D_tri, h_s=H_s, d_s=D_s, h_m=0, d_m=0,
    trans_factor=tf,
)

s = torch.randn(L, C_s, device=device, dtype=torch.bfloat16, requires_grad=True)
z = torch.randn(L, L, C_z, device=device, dtype=torch.bfloat16, requires_grad=True)
seq_mask = torch.ones(L, device=device, dtype=torch.uint8)
pair_mask = torch.ones(L, L, device=device, dtype=torch.uint8)

# save_for_bwd=True is required on CUDA for backward
s_out, z_out, _tape = pairformer_fwd(
    s, z, seq_mask, pair_mask, pf_slab, ws,
    int(ModelKind.AF3), pf_flags, 1, C_z_mid,
    H_tri, D_tri, H_s, D_s, pt_h, st_h,
    1e-5, -1e6, True, True,
)
(s_out.float().pow(2).mean() + z_out.float().pow(2).mean()).backward()
assert s.grad is not None and z.grad is not None

# --- 2) Pack and run a 1-block DiffusionTransformer (batched B=2, shared s_cond) ---
B = 2
diff_flags = int(
    OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN
    | OpFlag.MASK_ALL_VALID | OpFlag.DIFF_SCOND_BROADCAST_B
)
diff_weights = {
    "b0.apb.adaln.ln_s.w": _ones(C_s),
    "b0.apb.adaln.gamma.w": _w(C_s, C_s), "b0.apb.adaln.gamma.b": _zeros(C_s),
    "b0.apb.adaln.beta.w": _w(C_s, C_s),
    "b0.apb.ln_z.w": _ones(C_z), "b0.apb.z.w": _w(H_s, C_z),
    "b0.apb.q.w": _w(H_s * D_s, C_s), "b0.apb.k.w": _w(H_s * D_s, C_s),
    "b0.apb.v.w": _w(H_s * D_s, C_s), "b0.apb.g.w": _w(H_s * D_s, C_s),
    "b0.apb.o.w": _w(C_s, H_s * D_s),
    "b0.apb.og.w": _w(C_s, C_s), "b0.apb.og.b": _zeros(C_s),
    "b0.ct.adaln.ln_s.w": _ones(C_s),
    "b0.ct.adaln.gamma.w": _w(C_s, C_s), "b0.ct.adaln.gamma.b": _zeros(C_s),
    "b0.ct.adaln.beta.w": _w(C_s, C_s),
    "b0.ct.a.w": _w(st_h, C_s), "b0.ct.b.w": _w(st_h, C_s), "b0.ct.o.w": _w(C_s, st_h),
    "b0.ct.og.w": _w(C_s, C_s), "b0.ct.og.b": _zeros(C_s),
}
diff_slab = pack_pairformer_slab(
    diff_weights,
    device=device,
    model_kind=int(ModelKind.DIFFUSION),
    op_flags=diff_flags,
    n_blocks=1,
    c_z=C_z, c_z_mid=0, c_s=C_s, c_m=0,
    h_tri=0, d_tri=0, h_s=H_s, d_s=D_s, h_m=0, d_m=0,
    trans_factor=tf, b_samples=B,
)
a = torch.randn(B, L, C_s, device=device, dtype=torch.bfloat16)
s_cond = torch.randn(L, C_s, device=device, dtype=torch.bfloat16)
a_out, _ = diff_transformer_fwd(
    a, s_cond, z.detach(), seq_mask, diff_slab, ws,
    int(ModelKind.DIFFUSION), diff_flags, 1, H_s, D_s, st_h,
    1e-5, -1e6, False, norm_kind=int(NormKind.LAYER),
)
assert a_out.shape == (B, L, C_s)
```

---

## 3. PyTorch PLMs, MPNN, BoltzGen, Flash-IPA, Sparse Graphs, and Ecosystem Kernels

### 3.1 Protein Language Models (ESMC and ESM2 — `ariax_formers.torch.ops`)

- **Enums & Constants:**
  - `EsmcFlag(IntFlag)`: `NONE=0`, `TAPE_RESIDENT=1<<2`, `TAPE_AUTO=1<<3` (mutually exclusive with `TAPE_RESIDENT`), `ACT_GELU=1<<4` (alias `GELU_EXACT=1<<4`), `LN_BIAS=1<<5`, `FP8_BF16_ENDPOINTS=1<<6`, `NO_QK_LN=1<<7`, `PROJ_BIAS=1<<8`.
  - `ESM2_OP_FLAGS = int(EsmcFlag.ACT_GELU | EsmcFlag.LN_BIAS | EsmcFlag.NO_QK_LN | EsmcFlag.PROJ_BIAS)` (`432`; re-exported on `ariax_formers.torch`).
  - `EsmcSeqIdKind(IntEnum)`: `NONE=0`, `I32=1`, `I64=2`, `KEY_MASK_U8=3`.
  - `EsmcFp8Mode(IntEnum)`: `OFF=0`, `WEIGHT_E4M3=1`, `MXFP8_BLK32=2`.
  - `EsmcTapeTier(IntEnum)`: `T0_COMPACT=0`, `T1_RESIDENT=1`.
- **Native CUDA requirements:** `d_model // n_heads == 64` and `ff_hidden % 16 == 0`. Native backward requires `save_for_bwd=True` (saved tape); `all_hidden` has shape `[n_layers + 1, B, L, d_model]` when `collect_all_hidden=True` (otherwise an empty `(0,)` tensor) and is explicitly non-differentiable. Optional `seqlen_offset` (`0 <= seqlen_offset <= 8_388_608`, i.e. `1 << 23` for exact FP32 position arithmetic) offsets RoPE positions as `t + seqlen_offset` on both CUDA and Metal (`0` by default). In `esm2_forward`, a `uint8` `sequence_id` acts as a key-validity mask (`KEY_MASK_U8`), whereas signed `int32`/`int64` `sequence_id` partitions attention by equal nonnegative segment IDs.

```python
def pack_esmc_slab(
    layers: Sequence[Mapping[str, torch.Tensor]],  # per-layer dict: attn_ln_w, w_qkv [3D,D], q_ln_w & k_ln_w (required unless NO_QK_LN), w_o [D,D], ffn_ln_w, w_12 [ff_in,D], w_3 [D,ff_hidden]; attn_ln_b/ffn_ln_b per *_ln_has_bias & LN_BIAS; b_qkv/b_o/b_up/b_down with PROJ_BIAS
    *,
    device: torch.device | str,
    d_model: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int = 0,
    residue_scaling_factor: float = 1.0,
    rope_base: float = 10000.0,
    ln_eps: float = 1e-5,
    attn_ln_has_bias: bool = False,
    ffn_ln_has_bias: bool = False,
    arch_id: int = 0,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
) -> torch.Tensor                         # 256B-aligned uint8 CUDA slab or CPU ref slab (ff_in = ff_hidden for ACT_GELU else 2*ff_hidden)

def esmc_fwd(
    x: torch.Tensor,                      # [B, L, d_model] BF16 or FP32
    sequence_id: torch.Tensor,            # [B, L] int32/int64/uint8 (or empty if seq_id_kind == NONE)
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int,
    seq_id_kind: int,
    collect_all_hidden: bool,
    save_for_bwd: bool,                   # MUST be True on CUDA for backward
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_out_is_fp32: bool,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    seqlen_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (x_out [B,L,D], all_hidden [n_layers+1,B,L,D] if collect_all_hidden else (0,) non-diff, tape); F+B via autograd

def esmc_bwd(
    dx_out: torch.Tensor,
    x: torch.Tensor,
    sequence_id: torch.Tensor,
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    tape: torch.Tensor,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    fp8_weight_mode: int,
    seq_id_kind: int,
    residue_scaling_factor: float,
    rope_base: float,
    ln_eps: float,
    attn_ln_has_bias: bool,
    ffn_ln_has_bias: bool,
    x_in_is_fp32: bool,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    seqlen_offset: int = 0,
) -> torch.Tensor                         # dx_in

# Convenience wrapper for ESM2 (re-exported on ariax_formers.torch; sets ESM2_OP_FLAGS automatically)
def esm2_forward(
    x: torch.Tensor,                      # [B, L, d_model] BF16 or FP32
    weight_slab: torch.Tensor,
    cublas_ws: torch.Tensor,
    *,
    n_layers: int,
    n_heads: int,
    ff_hidden: int,
    sequence_id: torch.Tensor | None = None,  # uint8 = key mask; int32/int64 = sequence-segment IDs
    fp8_weight_mode: int = 0,
    collect_all_hidden: bool = False,
    save_for_bwd: bool = False,
    rope_base: float = 10000.0,
    ln_eps: float = 1e-5,
    x_out_is_fp32: bool = False,
    op_flags: int = 0,
    vram_budget_bytes: int | None = None,
    seqlen_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (x_out, all_hidden, tape); F+B via autograd
```

**Runnable Example (ESM2 `F+B` via `pack_esmc_slab` + `esm2_forward`):**

```python
import torch
from ariax_formers.torch import allocate_cublas_workspace
from ariax_formers.torch.ops import ESM2_OP_FLAGS, esm2_forward, pack_esmc_slab

device = "cuda" if torch.cuda.is_available() else "cpu"
B, L, D, H, FF = 2, 16, 128, 2, 256  # head_dim = 64, FF % 16 == 0
layer = {
    "attn_ln_w": torch.ones(D, device=device), "attn_ln_b": torch.zeros(D, device=device),
    "w_qkv": torch.randn(3 * D, D, device=device, dtype=torch.bfloat16) * 0.02,
    "b_qkv": torch.zeros(3 * D, device=device),
    "w_o": torch.randn(D, D, device=device, dtype=torch.bfloat16) * 0.02,
    "b_o": torch.zeros(D, device=device),
    "ffn_ln_w": torch.ones(D, device=device), "ffn_ln_b": torch.zeros(D, device=device),
    "w_12": torch.randn(FF, D, device=device, dtype=torch.bfloat16) * 0.02,
    "b_up": torch.zeros(FF, device=device),
    "w_3": torch.randn(D, FF, device=device, dtype=torch.bfloat16) * 0.02,
    "b_down": torch.zeros(D, device=device),
}
slab = pack_esmc_slab(
    [layer], device=device, d_model=D, n_heads=H, ff_hidden=FF,
    attn_ln_has_bias=True, ffn_ln_has_bias=True, op_flags=ESM2_OP_FLAGS,
)
ws = allocate_cublas_workspace(device)
x = torch.randn(B, L, D, device=device, dtype=torch.bfloat16, requires_grad=True)
x_out, _all_h, _tape = esm2_forward(
    x, slab, ws, n_layers=1, n_heads=H, ff_hidden=FF, save_for_bwd=True,
)
x_out.float().pow(2).mean().backward()
assert x.grad is not None and x_out.shape == (B, L, D)
```

### 3.2 ProteinMPNN, SolubleMPNN, and LigandMPNN (PyTorch)

- **Tier-2 in-place shim:** Call `ariax_formers.patch_target("mpnn")` to accelerate `model.sample()` on `LigandMPNN`, and both `model.sample()` and `model.tied_sample()` on `ProteinMPNN` / `SolubleMPNN`. Defaults to **precise FP32** (`MpnnFlags.PRECISE_FP32=0`; opt-in `FAST_BF16`).
- **Direct PyTorch ops (`ariax_formers.torch.ops`):**

```python
def mpnn_encode_fwd(
    slab: torch.Tensor,                   # uint8 slab from pack_mpnn_slab or pack_mpnn_weights
    X_backbone: torch.Tensor,             # [G, L, 4, 3] FP32 (N, CA, C, O backbone coordinates)
    mask: torch.Tensor,                   # [G, L] FP32 (1.0 valid, 0.0 masked)
    residue_idx: torch.Tensor,            # [G, L] int32
    chain_labels: torch.Tensor,           # [G, L] int32
    k_neighbors: int = 48,
    flags: int = 0,                       # MpnnFlags bitmask
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (h_V_enc [G,L,128], h_E_enc [G,L,K,128], E_idx [G,L,K] int32)

def mpnn_decode_sample_fwd(
    slab: torch.Tensor,
    h_V_enc: torch.Tensor,                # [G, L, 128] FP32/BF16
    h_E_enc: torch.Tensor,                # [G, L, K, 128] FP32/BF16
    E_idx: torch.Tensor,                  # [G, L, K] int32
    mask: torch.Tensor,                   # [G, L] FP32 (with SHARED_GRAPH, G=1 so mask is [1, L])
    chain_mask: torch.Tensor,             # [B, L] FP32 (1.0 designable, 0.0 fixed)
    S_true: torch.Tensor,                 # [B, L] int32 (fixed residue identities, 0..20)
    decoding_order: Optional[torch.Tensor] = None,        # [B, L] int32 (REQUIRED whenever TIE_GROUPS is unset)
    bias_per_res: Optional[torch.Tensor] = None,          # [B, L, 21] FP32
    temperature_per_res: Optional[torch.Tensor] = None,   # [B, L] FP32
    omit_mask: Optional[torch.Tensor] = None,             # [B, L, 21] FP32 (1.0 = omit AA)
    group_offsets: Optional[torch.Tensor] = None,         # [num_groups + 1] int32 CSR (with MpnnFlags.TIE_GROUPS)
    group_nodes: Optional[torch.Tensor] = None,           # [L] int32 CSR node indices
    group_weights: Optional[torch.Tensor] = None,         # [L] FP32 per-node weights
    external_u_or_gumbel: Optional[torch.Tensor] = None,  # [B, L, 21] FP32 (with MpnnFlags.EXTERNAL_NOISE)
    seed: int = 0,
    rng_offset: int = 0,
    sample_mode: int = 0,                 # SampleMode: LIGAND=0, PROTEIN=1, JAX_GUMBEL=2
    flags: int = 0,                       # default 0 returns empty (0,) probs & log_probs; set RETURN_PROBS / RETURN_LOG_PROBS for [B,L,21] FP32
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]      # (S_out [B,L] int32, probs [B,L,21]|(0,), log_probs [B,L,21]|(0,))

def mpnn_sample_fwd(
    slab: torch.Tensor,
    X_backbone: torch.Tensor,             # [G, L, 4, 3] FP32
    mask: torch.Tensor,                   # [G, L] FP32
    residue_idx: torch.Tensor,            # [G, L] int32
    chain_labels: torch.Tensor,           # [G, L] int32
    chain_mask: torch.Tensor,             # [B, L] FP32
    S_true: torch.Tensor,                 # [B, L] int32
    decoding_order: Optional[torch.Tensor] = None,        # [B, L] int32 (REQUIRED whenever TIE_GROUPS is unset)
    bias_per_res: Optional[torch.Tensor] = None,
    temperature_per_res: Optional[torch.Tensor] = None,
    omit_mask: Optional[torch.Tensor] = None,
    group_offsets: Optional[torch.Tensor] = None,
    group_nodes: Optional[torch.Tensor] = None,
    group_weights: Optional[torch.Tensor] = None,
    external_u_or_gumbel: Optional[torch.Tensor] = None,
    seed: int = 0,
    rng_offset: int = 0,
    k_neighbors: int = 48,
    sample_mode: int = 0,
    flags: int = 0,                       # set RETURN_PROBS / RETURN_LOG_PROBS to materialize [B,L,21] tensors
    scale: float = 30.0,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]      # (S_out, probs, log_probs)
```

- **PyTorch model packing & high-level sampler (`ariax_formers.plugins.mpnn`):**
  - `SampleMode`: `LIGAND=0`, `PROTEIN=1`, `JAX_GUMBEL=2`.
  - `MpnnFlags`: `PRECISE_FP32=0`, `SHARED_GRAPH=1<<0`, `TIE_GROUPS=1<<1`, `SIMULTANEOUS_GROUPS=1<<2`, `EXTERNAL_NOISE=1<<3`, `LIGAND_MODE=1<<4`, `RETURN_LOG_PROBS=1<<5`, `RETURN_PROBS=1<<6`, `FAST_BF16=1<<7`.
  - `compute_slab_offsets(*, is_bf16=False) -> dict[str, Any]`
  - `pack_mpnn_slab(model, *, is_bf16=False, device=None, use_cache=True) -> tuple[torch.Tensor, dict[str, Any]]`
  - `prepare_mpnn(model, *, model_type=None, device=None, is_bf16=False, strict=False) -> MpnnPlan`
  - `sample_mpnn(plan, features, *, decoding_order, temperature=1.0, seed=0, rng_offset=0, uniform=None, gumbel=None, sample_mode=SampleMode.LIGAND, bias_per_res=None, omit_mask=None, group_offsets=None, group_nodes=None, group_weights=None, tie_groups=False, simultaneous_groups=False, shared_graph=None, h_V_enc=None, h_E_enc=None, E_idx=None, use_ref_on_cpu=False) -> dict[str, torch.Tensor] | None` *(when `shared_graph=None`, inferred from graph batch dim `features["X"].shape[0] == 1`, or `batch == 1` if `"X"` is absent)*

**Runnable Example (tied-position CSR with `mpnn_encode_fwd` + `mpnn_decode_sample_fwd`):**

```python
import numpy as np
import torch
from ariax_formers.jax.mpnn_ops import MpnnFlags, SampleMode, build_tied_csr, pack_mpnn_weights
from ariax_formers.torch.ops import mpnn_decode_sample_fwd, mpnn_encode_fwd

# Pack a synthetic ProteinMPNN weight dict (in practice, pass model.state_dict() or use pack_mpnn_slab(model))
H = 128
rng = np.random.default_rng(0)
def _lin(o, i): return rng.normal(0.0, 0.02, (o, i)).astype(np.float32)
def _ln(d): return np.ones((d,), np.float32), np.zeros((d,), np.float32)

w = {
    "features.embeddings.linear.weight": _lin(16, 66), "features.embeddings.linear.bias": np.zeros(16, np.float32),
    "features.edge_embedding.weight": _lin(H, 416), "features.norm_edges.weight": _ln(H)[0], "features.norm_edges.bias": _ln(H)[1],
    "W_e.weight": _lin(H, H), "W_e.bias": np.zeros(H, np.float32),
    "W_s.weight": _lin(21, H),
    "W_out.weight": _lin(21, H), "W_out.bias": np.zeros(21, np.float32),
}
for i in range(3):
    for j, (o, inp) in ((1, (H, 3 * H)), (2, (H, H)), (3, (H, H)), (11, (H, 3 * H)), (12, (H, H)), (13, (H, H))):
        w[f"encoder_layers.{i}.W{j}.weight"] = _lin(o, inp)
        w[f"encoder_layers.{i}.W{j}.bias"] = np.zeros(o, np.float32)
    w[f"encoder_layers.{i}.dense.W_in.weight"] = _lin(4 * H, H); w[f"encoder_layers.{i}.dense.W_in.bias"] = np.zeros(4 * H, np.float32)
    w[f"encoder_layers.{i}.dense.W_out.weight"] = _lin(H, 4 * H); w[f"encoder_layers.{i}.dense.W_out.bias"] = np.zeros(H, np.float32)
    for k in (1, 2, 3):
        w[f"encoder_layers.{i}.norm{k}.weight"], w[f"encoder_layers.{i}.norm{k}.bias"] = _ln(H)
    for j, (o, inp) in ((1, (H, 4 * H)), (2, (H, H)), (3, (H, H))):
        w[f"decoder_layers.{i}.W{j}.weight"] = _lin(o, inp)
        w[f"decoder_layers.{i}.W{j}.bias"] = np.zeros(o, np.float32)
    w[f"decoder_layers.{i}.dense.W_in.weight"] = _lin(4 * H, H); w[f"decoder_layers.{i}.dense.W_in.bias"] = np.zeros(4 * H, np.float32)
    w[f"decoder_layers.{i}.dense.W_out.weight"] = _lin(H, 4 * H); w[f"decoder_layers.{i}.dense.W_out.bias"] = np.zeros(H, np.float32)
    for k in (1, 2):
        w[f"decoder_layers.{i}.norm{k}.weight"], w[f"decoder_layers.{i}.norm{k}.bias"] = _ln(H)

device = "cuda" if torch.cuda.is_available() else "cpu"
slab = torch.from_numpy(pack_mpnn_weights(w)).to(device)
B, L = 4, 16
X = torch.randn(1, L, 4, 3, device=device, dtype=torch.float32)
mask_g = torch.ones(1, L, device=device, dtype=torch.float32)  # [G, L] with G=1 under SHARED_GRAPH
res_idx = torch.arange(L, device=device, dtype=torch.int32).unsqueeze(0)
chains = torch.cat([torch.zeros(L // 2, dtype=torch.int32), torch.ones(L // 2, dtype=torch.int32)]).unsqueeze(0).to(device)

# Encode once for the shared backbone, then decode B=4 homodimer-tied sequences
h_V, h_E, E_idx = mpnn_encode_fwd(slab, X, mask_g, res_idx, chains, k_neighbors=8)
offsets, nodes, weights, order = build_tied_csr(
    decoding_order_row0=list(range(L)),
    groups=[[i, i + L // 2] for i in range(L // 2)],
    length=L,
)
flags = int(MpnnFlags.SHARED_GRAPH | MpnnFlags.TIE_GROUPS | MpnnFlags.RETURN_PROBS | MpnnFlags.RETURN_LOG_PROBS)
S_out, probs, log_probs = mpnn_decode_sample_fwd(
    slab, h_V, h_E, E_idx,
    mask=mask_g,                                               # [G, L] ([1, L]) under SHARED_GRAPH
    chain_mask=torch.ones(B, L, device=device),                # [B, L]
    S_true=torch.zeros(B, L, device=device, dtype=torch.int32),# [B, L]
    decoding_order=torch.from_numpy(order).to(device).unsqueeze(0).expand(B, L).contiguous(),
    temperature_per_res=torch.full((B, L), 0.1, device=device),
    group_offsets=torch.from_numpy(offsets).to(device),
    group_nodes=torch.from_numpy(nodes).to(device),
    group_weights=torch.from_numpy(weights).to(device),
    seed=42, sample_mode=int(SampleMode.PROTEIN), flags=flags,
)
assert S_out.shape == (B, L) and probs.shape == (B, L, 21) and log_probs.shape == (B, L, 21)
assert torch.equal(S_out[:, :L // 2], S_out[:, L // 2:])
```

### 3.3 BoltzGen Kernels (`ariax_formers.torch.ops`)

```python
def boltzgen_miniformer_fwd(
    s_in: torch.Tensor,                   # [B, L, C_s] BF16 (ignored when has_single=False)
    z_in: torch.Tensor,                   # [B, L, L, C_z] BF16
    layers: Sequence[Mapping[str, torch.Tensor | None]],  # required BF16 keys: tm_w_p_in, tm_w_g_in, tm_w_p_out, tm_w_g_out, tz_w_ab, tz_w_out (+ apb_z_proj_w, apb_w_qkvg, apb_o_w, ts_w_ab, ts_w_out when has_single=True; s2z_w1/w2 when has_s_to_z=True); FP32 norms/biases: tm_ln_*, tz_ln_*, apb_ln_*, ts_ln_*, optional *_post_ln_*
    seq_mask_u8: torch.Tensor,            # [B, L] or [L] uint8
    pair_mask_2d: torch.Tensor,           # [B, L, L] or [L, L] uint8
    cublas_ws: torch.Tensor,
    *,
    c_mid: int = 0,
    h_s: int = 0,                         # MUST be positive with h_s * d_s == C_s when has_single=True
    d_s: int = 0,                         # MUST be positive with h_s * d_s == C_s when has_single=True
    h_z_trans: int = 0,
    h_s_trans: int = 0,
    has_single: bool = True,
    has_s_to_z: bool = False,
    has_s_post_norm: bool = False,
    has_z_post_norm: bool = False,
    is_swiglu: bool = True,
    has_q_bias: bool = False,
    has_go_bias: bool = False,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]    # (s_out, z_out); F only

def boltzgen_mini_trimul_fwd(
    z_in: torch.Tensor,                   # [B, L, L, C_z] BF16
    ln_in_s: torch.Tensor, ln_in_b: torch.Tensor,    # [C_z] FP32 (b may be empty)
    w_p_in: torch.Tensor, w_g_in: torch.Tensor,      # [4*c_mid, C_z] BF16
    ln_out_s: torch.Tensor, ln_out_b: torch.Tensor,  # [2*c_mid] FP32 (b may be empty)
    w_p_out: torch.Tensor, w_g_out: torch.Tensor,    # w_p_out [C_z, 2*c_mid] or [C_z, c_mid], w_g_out [C_z, c_mid] BF16
    seq_mask_u8: torch.Tensor,
    pair_mask_2d: torch.Tensor,
    cublas_ws: torch.Tensor,
    c_mid: int = 0,
    add_residual: bool = True,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
) -> torch.Tensor                         # [B, L, L, C_z] BF16; F only

def boltzgen_cond_trans_fwd(
    a_in: torch.Tensor, s_cond: torch.Tensor,  # [B, N, C] BF16
    adaln_s_ln_s: torch.Tensor,                # [C] FP32
    adaln_scale_w: torch.Tensor, adaln_scale_b: torch.Tensor,  # [C, C] BF16, [C] FP32
    adaln_bias_w: torch.Tensor,                # [C, C] BF16
    w_swish: torch.Tensor,                     # [8*C, C] BF16 (u, g chunked along dim=0; lucidrains silu(g)*u)
    w_ab: torch.Tensor,                        # [4*C, C] BF16
    w_ba: torch.Tensor,                        # [C, 4*C] BF16
    og_w: torch.Tensor, og_b: torch.Tensor,    # [C, C] BF16, [C] FP32
    res_in: torch.Tensor,                      # residual tensor [B, N, C] or empty
    post_ln_s: torch.Tensor, post_ln_b: torch.Tensor,
    cublas_ws: torch.Tensor,                   # 256B-aligned uint8 CUDA workspace
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
    eps_post: float = 1e-5,
) -> torch.Tensor                              # [B, N, C] BF16; F only

def boltzgen_cond_trans_fwd_f32(
    a_in: torch.Tensor, s_cond: torch.Tensor,  # FP32 weights, activations, norms, and biases
    adaln_s_ln_s: torch.Tensor,
    adaln_scale_w: torch.Tensor, adaln_scale_b: torch.Tensor,
    adaln_bias_w: torch.Tensor,
    w_swish: torch.Tensor, w_ab: torch.Tensor, w_ba: torch.Tensor,
    og_w: torch.Tensor, og_b: torch.Tensor,
    res_in: torch.Tensor,
    post_ln_s: torch.Tensor, post_ln_b: torch.Tensor,
    cublas_ws: torch.Tensor,                   # remains a 256B-aligned uint8 CUDA workspace
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
    eps_post: float = 1e-5,
) -> torch.Tensor                              # [B, N, C] FP32; F only
```

### 3.4 Standalone Flash-IPA (`ariax_formers.torch.ipa_ops`, re-exported on `ariax_formers.torch`)

Differentiable (`F+B`) Invariant Point Attention in **strict deterministic IEEE-FP32** (zero TF32, zero `fast_math`). Supports arbitrary leading batch dimensions `*lead`.
- **Native CUDA & MPS eligibility & memory:** The tiled native CUDA kernel avoids materializing the `[B, N, N, H]` attention matrix (`O(N)` kernel HBM) and requires `C_h == C_v`, FP32 geometry (`rot`, `trans`, `q_pts`, `k_pts`, `v_pts`), compatible scalar dtypes, and a 1D sequence mask (rather than a 2D pair mask). On Apple Silicon MPS (enabled by default under `AFM_BACKEND=auto`; opt out via `AFM_MPS=0` or `AFM_BACKEND=cpu`), `invariant_point_attention` also dispatches eligible tensors through native **`F+B`** ops (`_mps_dispatch.ipa_fwd_v2_native` / `ipa_bwd_v2_native`, zero-atomic backward in `_mps_autograd`) for matching scalar dtypes in `{FP32, BF16}`, FP32 geometry, `1 <= H <= 32`, `1 <= C_h == C_v <= 64`, `0 <= N_qp, N_vp <= 16`, `0 <= C_z <= 256`, flattened batch `B_flat <= 65535`, `N <= 4096`, and a 1D mask. The PyTorch fallback materializes `[B, N, N, H]` logits/attention (and wrapper validation expands a 1D mask when checking bounds).
- **Availability probe caveat:** `is_native_ipa_available()` checks whether the `ipa_fwd` and `ipa_bwd` CUDA custom ops are registered under `torch.ops.ariax_formers.*`, **not** whether a CUDA or MPS device is active — check `torch.cuda.is_available()` for CUDA or `ariax_formers.metal.is_mps_native_available(...)` for MPS.

```python
def is_native_ipa_available() -> bool  # strictly lazy; checks native op registration only

def invariant_point_attention(
    q_scalar: Any,                        # (*lead, N, H, C_h) FP32 (BF16/FP16 promoted internally to FP32)
    k_scalar: Any,                        # (*lead, N, H, C_h)
    v_scalar: Any,                        # (*lead, N, H, C_v) (native CUDA requires C_v == C_h)
    q_pts: Any,                           # (*lead, N, H, N_qp, 3) local query points (FP32)
    k_pts: Any,                           # (*lead, N, H, N_qp, 3) local key points (FP32)
    v_pts: Any,                           # (*lead, N, H, N_vp, 3) local value points (FP32)
    rot: Any,                             # (*lead, N, 3, 3) rigid rotation matrices (FP32)
    trans: Any,                           # (*lead, N, 3) rigid translations (FP32)
    head_weights: Any,                    # (H,) positive point weights (or raw pre-softplus if raw_head_weights=True)
    *,
    pair_bias: Any | None = None,         # (*lead, N, N, H)
    z: Any | None = None,                 # (*lead, N, N, C_z) pair representation for weighted pair readout
    mask: Any | None = None,              # (*lead, N) for native CUDA; (*lead, N, N) supported on ref path
    logit_scale_scalar: float | None = None,
    logit_scale_point: float | None = None,
    logit_scale_pair: float | None = None,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> tuple[Any, Any, Any, Any | None]     # (out_scalar (*lead,N,H,C_v), out_pts_local (*lead,N,H,N_vp,3), out_pts_norm (*lead,N,H,N_vp), out_pair (*lead,N,H,C_z) | None); F+B

def ipa_fwd(
    q_scalar: Any, k_scalar: Any, v_scalar: Any,
    q_pts: Any, k_pts: Any, v_pts: Any,
    rot: Any, trans: Any, head_weights: Any,
    *,
    pair_bias: Any | None = None, z: Any | None = None, mask: Any | None = None,
    logit_scale_scalar: float | None = None, logit_scale_point: float | None = None,
    logit_scale_pair: float | None = None, raw_head_weights: bool = False, eps: float = 1e-8,
) -> tuple[Any, Any, Any, Any | None]     # native CUDA path is forward-only (no backward integration); PyTorch ref fallback preserves autograd — use invariant_point_attention for native F+B
```

**Runnable `F+B` Example:**

```python
import torch
from ariax_formers.torch.ipa_ops import invariant_point_attention, is_native_ipa_available

device = "cuda" if torch.cuda.is_available() else "cpu"
B, N, H, C_h, C_v, N_qp, N_vp, C_z = 2, 32, 8, 16, 16, 4, 8, 32

q_s = torch.randn(B, N, H, C_h, device=device, requires_grad=True)
k_s = torch.randn(B, N, H, C_h, device=device, requires_grad=True)
v_s = torch.randn(B, N, H, C_v, device=device, requires_grad=True)
q_p = torch.randn(B, N, H, N_qp, 3, device=device, requires_grad=True)
k_p = torch.randn(B, N, H, N_qp, 3, device=device, requires_grad=True)
v_p = torch.randn(B, N, H, N_vp, 3, device=device, requires_grad=True)
rot = torch.eye(3, device=device).expand(B, N, 3, 3).contiguous()
trans = torch.randn(B, N, 3, device=device, requires_grad=True)
head_w = torch.ones(H, device=device, requires_grad=True)
pair_bias = torch.randn(B, N, N, H, device=device, requires_grad=True)
z = torch.randn(B, N, N, C_z, device=device, requires_grad=True)
mask = torch.ones(B, N, device=device)

out_s, out_pts_local, out_pts_norm, out_pair = invariant_point_attention(
    q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, head_w,
    pair_bias=pair_bias, z=z, mask=mask,
)
loss = out_s.pow(2).mean() + out_pts_local.pow(2).mean() + out_pts_norm.pow(2).mean() + out_pair.pow(2).mean()
loss.backward()
assert q_s.grad is not None and trans.grad is not None and z.grad is not None
```

### 3.5 Sparse kNN, Edge-Attention, and Segmented-Reduce (`ariax_formers.torch.sparse_edge_ops`, re-exported on `ariax_formers.torch`)

Sparse geometric graph primitives handling self-kNN and cross-kNN, non-finite coordinates, out-of-bounds sentinel indices, and all-masked query rows (exact `0.0` output with zero NaNs).
- **Backward & availability caveats:** `edge_attention` and `edge_message_reduce` run **native CUDA `F+B`** and, on Apple Silicon MPS (enabled by default under `AFM_BACKEND=auto`; opt out via `AFM_MPS=0` or `AFM_BACKEND=cpu`), **native zero-atomic MPS `F+B`** via `ariax_formers_mps.{edge_attn_fwd,edge_attn_bwd,edge_reduce_fwd,edge_reduce_bwd}` for FP32/BF16 matching dtypes (`1 <= K <= 64`, plus `d == d_v`, `1 <= H <= 32`, `1 <= D <= 64` for attention and `1 <= C <= 512` for reduce). `edge_knn_build` runs native CUDA or native MPS (FP32, `1 <= K <= 64`, `0 <= num_rbf <= 64`) only when coordinates do not require gradients; when coordinates have `requires_grad=True`, the wrapper dispatches to the PyTorch reference to differentiate continuous geometric outputs (`nbr_dist`, `rbf`, `uvec`; discrete `nbr_idx`/`nbr_mask` are non-differentiable). `is_native_sparse_edge_available()` checks CUDA custom op registration (`torch.ops.ariax_formers.*`) only — also check `torch.cuda.is_available()` for CUDA or `ariax_formers.metal.is_mps_native_available(...)` for MPS.

```python
def is_native_sparse_edge_available() -> bool  # strictly lazy; checks native op registration only

def edge_knn_build(
    coords_q: Any,                        # (*lead, N_q, 3) FP32
    coords_k: Any | None = None,          # (*lead, N_k, 3) FP32 (None => self-kNN)
    *,
    mask_q: Any | None = None,            # (*lead, N_q)
    mask_k: Any | None = None,            # (*lead, N_k)
    k: int = 48,
    exclude_self: bool = True,
    num_rbf: int = 16,                    # 0 => rbf returned as None
    rbf_min: float = 2.0,
    rbf_max: float = 22.0,
    rbf_sigma: float = 0.0,               # 0.0 => auto spacing (rbf_max - rbf_min) / num_rbf
    compute_unit_vec: bool = False,       # False => uvec returned as None
    eps: float = 1e-6,
) -> tuple[Any, Any, Any, Any | None, Any | None]  # (nbr_idx (*lead,N_q,K) int64/int32, nbr_dist (*lead,N_q,K) FP32, nbr_mask (*lead,N_q,K) bool on ref / FP32 on CUDA, rbf (*lead,N_q,K,num_rbf)|None, uvec (*lead,N_q,K,3)|None)

def edge_attention(
    q: Any,                               # (*lead, N_q, H, D) FP32 or BF16
    k: Any,                               # (*lead, N_k, H, D)
    v: Any,                               # (*lead, N_k, H, D_v)
    nbr_idx: Any,                         # (*lead, N_q, K) int32/int64
    *,
    edge_bias: Any | None = None,         # (*lead, N_q, K, H)
    nbr_mask: Any | None = None,          # (*lead, N_q, K)
    scale: float | None = None,           # default 1 / sqrt(D)
) -> Any                                  # (*lead, N_q, H, D_v); native CUDA F+B

def edge_message_reduce(
    src_nodes: Any,                       # (*lead, N_k, C) FP32 or BF16
    nbr_idx: Any,                         # (*lead, N_q, K) int32/int64
    *,
    edge_feat: Any | None = None,         # (*lead, N_q, K, C)
    gate: Any | None = None,              # vector (*lead, N_q, K, C) or scalar (*lead, N_q, K, 1) / (*lead, N_q, K)
    gate_sigmoid: bool = False,           # apply sigmoid(gate) inside kernel
    nbr_mask: Any | None = None,          # (*lead, N_q, K)
    reduce_op: str = "sum",               # "sum" | "mean" | "max"
) -> Any                                  # (*lead, N_q, C); native CUDA F+B
```

**Runnable `F+B` Example (kNN + Edge-Attention + Vector- and Scalar-Gated Reduce):**

```python
import torch
from ariax_formers.torch.sparse_edge_ops import (
    edge_attention,
    edge_knn_build,
    edge_message_reduce,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
B, N, K, H, D, C = 2, 32, 16, 4, 16, 64

coords = torch.randn(B, N, 3, device=device)
mask = torch.ones(B, N, device=device)
nbr_idx, nbr_dist, nbr_mask, rbf, uvec = edge_knn_build(
    coords, mask_q=mask, k=K, exclude_self=True, num_rbf=16, compute_unit_vec=True,
)
assert rbf.shape == (B, N, K, 16) and uvec.shape == (B, N, K, 3)

q = torch.randn(B, N, H, D, device=device, requires_grad=True)
k = torch.randn(B, N, H, D, device=device, requires_grad=True)
v = torch.randn(B, N, H, D, device=device, requires_grad=True)
edge_bias = torch.randn(B, N, K, H, device=device, requires_grad=True)
attn_out = edge_attention(q, k, v, nbr_idx, edge_bias=edge_bias, nbr_mask=nbr_mask)

nodes = torch.randn(B, N, C, device=device, requires_grad=True)
edge_feat = torch.randn(B, N, K, C, device=device, requires_grad=True)
vec_gate = torch.randn(B, N, K, C, device=device, requires_grad=True)
scalar_gate = torch.randn(B, N, K, 1, device=device, requires_grad=True)

agg_sum = edge_message_reduce(
    nodes, nbr_idx, edge_feat=edge_feat, gate=vec_gate, gate_sigmoid=True,
    nbr_mask=nbr_mask, reduce_op="sum",
)
agg_max = edge_message_reduce(
    nodes, nbr_idx, gate=scalar_gate, gate_sigmoid=True,
    nbr_mask=nbr_mask, reduce_op="max",
)
(attn_out.pow(2).mean() + agg_sum.pow(2).mean() + agg_max.pow(2).mean()).backward()
assert q.grad is not None and nodes.grad is not None and vec_gate.grad is not None
```

### 3.6 Ecosystem Kernels (`ariax_formers.torch.ops`, CUDA native)

Native CUDA kernels for modern biomolecular transformer variants (`RuntimeError` if the CUDA torch bridge is not loaded — run `ariax-formers prebuild --backend cuda` or call `ext = ariax_formers.torch.load_torch_ext(allow_build=True)` and check `if ext is None:` first if no trunk op has loaded it yet):

```python
def eco_axial_rope3d(
    x: torch.Tensor,                      # [B, N, H, D_in] FP32 or BF16 (D_in in {36, 48})
    coords: torch.Tensor,                 # [B, N, 3] FP32
    *,
    inv_freq: Optional[torch.Tensor] = None,  # [D_in // 6] FP32 (non-differentiable)
    out_dim: int = 0,                     # 0 => D_in; supports 36 -> 48 zero-padded output
    rope_base: float = 10000.0,
    interleaved: bool = False,
) -> torch.Tensor                         # [B, N, H, D_out]; F+B via autograd (differentiates x and coords only)

def eco_rfd4_rms_adaln(
    B: int, L: int, C: int, H: int,
    C_ff: int = 0, C_z: int = 0,
    *,
    eps: float = 1e-5,
    bf16_io: Optional[bool] = None,
    qk_per_head: bool = False,
    a: Optional[torch.Tensor] = None,             # [B, L, C] BF16/FP32 (numel == B*L*C)
    gamma_a: Optional[torch.Tensor] = None,       # [C] FP32
    scale_raw: Optional[torch.Tensor] = None,     # [B, L, C] same dtype as a (required when a is provided)
    shift: Optional[torch.Tensor] = None,         # [B, L, C] same dtype as a
    q_in: Optional[torch.Tensor] = None,          # [B, L, C] or [B, L, H, C//H] (numel == B*L*C)
    k_in: Optional[torch.Tensor] = None,          # [B, L, C] or [B, L, H, C//H] (numel == B*L*C)
    gamma_q: Optional[torch.Tensor] = None,       # [C] FP32 (or [C//H] when qk_per_head=True)
    gamma_k: Optional[torch.Tensor] = None,       # [C] FP32 (or [C//H] when qk_per_head=True)
    swiglu_ab: Optional[torch.Tensor] = None,     # [B, L, 2*C_ff] (numel == B*L*2*C_ff)
    z: Optional[torch.Tensor] = None,             # [B, L, L, C_z] (numel == B*L*L*C_z)
    gamma_z: Optional[torch.Tensor] = None,       # [C_z] FP32
    w_pair_2h: Optional[torch.Tensor] = None,     # [2*H, C_z] same dtype as z (required when z is provided)
) -> dict[str, torch.Tensor]                      # subset of {"out_a", "q_out", "k_out", "swiglu_out" [B*L,C_ff], "bias_0" [B*L*L,H], "bias_1" [B*L*L,H]}; F only

def eco_chai1_parallel_pair_merge(
    z_in: torch.Tensor,                   # [B, L, L, C_z] FP32 or BF16
    tri_mul_out: torch.Tensor,            # [B, L, L, C_z]
    tri_attn_out: torch.Tensor,           # [B, L, L, C_z]
    *,
    gate_mul: Optional[torch.Tensor] = None,   # FP32 scalar or [C_z] (when both gates passed, numel must match)
    gate_attn: Optional[torch.Tensor] = None,  # FP32 scalar or [C_z]
    pair_mask: Optional[torch.Tensor] = None,  # [B, L, L] FP32
) -> torch.Tensor                              # [B, L, L, C_z]; F only

def eco_esm3_geom_attn(
    q: torch.Tensor,                      # [B, L, H, D] FP32 or BF16
    k: torch.Tensor,                      # [B, L, H, D]
    v: torch.Tensor,                      # [B, L, H, D]
    rot: torch.Tensor,                    # [B, L, 3, 3] FP32
    trans: torch.Tensor,                  # [B, L, 3] FP32
    *,
    q_dist_pts: Optional[torch.Tensor] = None, # [B, L, H, P<=8, 3] FP32
    k_dist_pts: Optional[torch.Tensor] = None, # [B, L, H, P<=8, 3] FP32
    q_dir_vecs: Optional[torch.Tensor] = None, # [B, L, H, P<=8, 3] FP32
    k_dir_vecs: Optional[torch.Tensor] = None, # [B, L, H, P<=8, 3] FP32
    v_pts: Optional[torch.Tensor] = None,      # [B, L, H, P<=8, 3] FP32
    dist_w: Optional[torch.Tensor] = None,     # [H] FP32
    dir_w: Optional[torch.Tensor] = None,      # [H] FP32
    mask: Optional[torch.Tensor] = None,       # [B, L] or [B, L, L] FP32
    scale_scalar: float = 0.0,
    scale_dist: float = 0.0,
    scale_dir: float = 0.0,
    raw_weights: bool = False,
    origin_dist: bool = False,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (out_s [B,L,H,D], out_v_pts [B,L,H,P,3] or empty, lse [B,L,H] FP32 or empty); F only
```

**CUDA Example (`load_torch_ext` + `eco_axial_rope3d` `F+B` + `eco_chai1_parallel_pair_merge` + `eco_rfd4_rms_adaln` + `eco_esm3_geom_attn`):**

```python
import torch
from ariax_formers.torch import load_torch_ext
from ariax_formers.torch.ops import (
    eco_axial_rope3d,
    eco_chai1_parallel_pair_merge,
    eco_esm3_geom_attn,
    eco_rfd4_rms_adaln,
)

# Availability probe (`allow_build=False` only checks for an already-built bridge;
# pass allow_build=True or run `ariax-formers prebuild --backend cuda` on clean installs)
ext = load_torch_ext(allow_build=False)
if torch.cuda.is_available() and ext is not None:
    B, L, H, D = 2, 32, 4, 48
    x = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    coords = torch.randn(B, L, 3, device="cuda", dtype=torch.float32, requires_grad=True)
    y = eco_axial_rope3d(x, coords)
    y.float().pow(2).mean().backward()
    assert x.grad is not None and coords.grad is not None

    z = torch.randn(B, L, L, 64, device="cuda", dtype=torch.bfloat16)
    z_merged = eco_chai1_parallel_pair_merge(z, z * 0.1, z * 0.2)

    adaln_out = eco_rfd4_rms_adaln(
        B, L, 64, H, a=torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16),
        gamma_a=torch.ones(64, device="cuda"), scale_raw=torch.zeros(B, L, 64, device="cuda", dtype=torch.bfloat16),
        shift=torch.zeros(B, L, 64, device="cuda", dtype=torch.bfloat16),
    )
    rot = torch.eye(3, device="cuda").expand(B, L, 3, 3).contiguous()
    trans = torch.zeros(B, L, 3, device="cuda")
    q = torch.randn(B, L, H, 32, device="cuda", dtype=torch.bfloat16)
    out_s, out_v_pts, _lse = eco_esm3_geom_attn(q, q, q, rot, trans)
```

---

## 4. JAX Direct APIs (CUDA, Cloud TPU, and Apple Silicon Metal)

### 4.1 Multi-Backend AF2 Runtime (`ariax_formers.af2`)

Zero eager `jax` import on module load; selects NVIDIA CUDA, Google Cloud TPU (Pallas Mosaic), or Apple Silicon Metal uniformly across AlphaFold 2, ColabFold, ColabDesign, and BindCraft2 (`F+B`).

```python
def create_runtime(
    *,
    backend: str | None = None,               # None/"auto" | "cuda" | "tpu" | "metal"
    precision: str | None = None,             # None/"exact" | "fast" | "big" (CUDA backend; TPU and Metal accept "exact" only; opt-in W8A16 is PyTorch MPS only)
    bindings: Af2ModelBindings | None = None,
    reference: bool = False,
    options: Mapping[str, Any] | None = None,
) -> Af2Runtime

@dataclass(frozen=True)
class Af2ModelBindings:
    layer_stack: Any = None
    modules: Any = None
    common_modules: Any = None
    prng: Any = None
    utils: Any = None
    accel: Any = None
    glorot_uniform: Any = None

def prepare_host_slabs(
    model_params: Any,
    inputs: Any = None,
    *,
    cfg: Any = None,
    gc: Any = None,
    config: Any = None,
    global_config: Any = None,
    backend: Any | None = None,
    precision: str | None = None,
    strict: bool = False,
    plugin_name: str = "af2",
    weakref_owner: Any = None,
) -> tuple[bool, Any, Any, Any]               # (ok, slabs, pair_steps, extra_empty)

def slab_trace_scope(
    slabs: Any,
    pair_steps: Any = None,
    extra_empty: Any = None,
    *,
    stopped_recycle: bool = False,
    scope_key: object | None = None,
) -> Iterator[Any]

def runtime_fingerprint(runtime: Af2Runtime | None = None) -> dict[str, Any]  # includes stable "sha256" for XLA cache keys
def release_external_tape_pool(*, slot: int | None = None, cc: tuple[int, int] | None = None, device_ordinal: int | None = None, clear_jax_caches: bool = True) -> None
def metal_requested() -> bool
def tpu_requested(environ: Mapping[str, str] | None = None) -> bool
def get_metal_af2_backend() -> MetalAf2Backend
def get_tpu_af2_backend() -> TpuAf2Backend
```

> **External tape pool & CUDA allocator notes:** Calling `release_external_tape_pool()` increments the native VMM epoch so stale captured graphs/executables fail closed and clears JAX's in-memory compilation cache by default (`clear_jax_caches=True`; pass `False` only at teardown or when managing caches manually), while callers holding compiled executable handles externally (e.g., via `jax.jit(...).lower(...).compile()`) must discard and rebuild them. On multi-trajectory CUDA campaigns, pair `XLA_PYTHON_CLIENT_PREALLOCATE=false` with `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` before importing `jax` to prevent `GPU_0_bfc` fragmentation.

- **`Af2Runtime`** attributes & methods: `backend`, `backend_name`, `precision`, `bindings`, `policy`, `prepare_weights(*, params, model_family, model_config=None, require_grad=True, state_lengths=())`, `trace_context(*, state_lengths=())`, `fingerprint() -> dict[str, Any]`.
- **Direct backend op namespaces on `ariax_formers.af2`:** `af2.metal_ops` and `af2.tpu_ops`.
- **Prepack & external-tape helpers on `ariax_formers.af2`:** `pack_model_evoformer_slab`, `pack_model_extra_msa_slab`, `pack_model_tmpl64_slab`, `pack_model_sm_slab`, `pack_monomer_evoformer_slab`, `pack_monomer_extra_msa_slab`, `external_tape_enabled`, `external_tape_last_plan`, `external_tape_stats`, `reserve_external_tape_slot`.
- **Low-level CUDA trunk hooks** (re-exported lazily on `ariax_formers.af2`; defined in `ariax_formers.jax.trunk_ops` and `ariax_formers.jax.monomer_trunk`):
  - `ensure_trunk_registered(cc=None, *, device_ordinal=None, cmdbuf=True, force_rebuild=False) -> (ctypes.CDLL, str, int)`
  - `try_run_native_evoformer_stack(msa_in, pair_in, seq_mask, msa_mask, *, evoformer_config, global_config, num_blocks, safe_subkey, use_dropout, skip_all_dropout, prepacked_slab=None, prepacked_keep_msa=None, prepacked_keep_pair=None, prepacked_msa_kr=None, prepacked_pair_kr=None, allow_deep_msa_t0=False)`
  - `try_run_native_extra_msa_stack(pair_in, seq_mask, extra_msa_mask, *, evoformer_config, global_config, num_blocks, safe_subkey, use_dropout, skip_all_dropout, prepacked_slab=None, extra_mask_proven_empty=False, prepacked_keep_extra_pair=None, prepacked_pair_kr=None)`
  - `try_run_native_template_stack(acts_in, seq_mask, padding_mask_2d, *, template_config, global_config, safe_key, use_dropout, skip_all_dropout, prepacked_slab=None, prepacked_keep_tmpl=None, prepacked_pair_kr=None, ta_first=False, has_tail=True, is_training=None)`
  - `try_run_native_structure_module(single_in, pair_in, aatype, seq_mask, *, sm_config, global_config, safe_key, use_dropout, skip_all_dropout, rec0_bb_only, init_rigid_in=None, prepacked_slab=None, prepacked_keep_sm=None, prepacked_sm_kr=None, stop_rot_gradient=None, model_family="multimer")`
  - `try_run_native_monomer_evoformer_stack(msa_in, pair_in, seq_mask, msa_mask, *, evoformer_config, global_config, num_blocks, safe_key=None, use_dropout=False, skip_all_dropout=False, prepacked_slab=None, is_training=False, jax_fallback=None, fallback_params=None, tri_attn_kv_perm=None)`
  - `try_run_native_monomer_extra_msa_stack(pair_in, seq_mask, extra_msa_mask, *, evoformer_config, global_config, num_blocks, safe_key=None, use_dropout=False, skip_all_dropout=False, prepacked_slab=None, extra_mask_proven_empty=None, is_training=False, jax_fallback=None, fallback_params=None, tri_attn_kv_perm=None)`

### 4.2 JAX AF3 Pairformer, MSA, and Diffusion — Direct CUDA XLA FFI (`ariax_formers.jax.pairformer_ops`)

Calls into the shared CUDA C-ABI engine via XLA FFI when registered with a native slab, or executes an exact pure-JAX fallback. *(For Apple Silicon JAX AF3 execution via the external Metal FFI library `csrc/jax_metal_ffi/`, see `ariax_formers.metal._metal_af3` in [Section 4.4](#44-apple-silicon-pytorch-mps-jax-metal-and-cloud-tpu-pointers).)*
- **Weight & backward notes:** Unlike PyTorch's flat `b0.*` dict, `pack_pairformer_slab_jax` takes a sequence of **nested per-block dicts** using native field names (e.g. `{"tm_out": {"left_p_w": ...}, "single_apb": {...}}`). When `cfg["arch_id"]` is omitted, `None`/`""`, or `0`, it resolves the active CUDA compute capability dynamically (`maj * 10 + min`) with an offline fallback of `120`. Passing a raw slab array instead of `PackedPairformerSlab` requires explicit `cfg`; pure-JAX reference fallback requires retained `weights` inside `PackedPairformerSlab`. Only `pairformer_fwd_jax` registers a native CUDA `@jax.custom_vjp`; native FFI `pair_only_fwd_jax`, `msa_module_fwd_jax`, and `diff_transformer_fwd_jax` are forward-only (pure-JAX fallbacks remain differentiable).

```python
@dataclass(frozen=True)
class PackedPairformerSlab:
    slab: Any
    cfg: dict[str, Any]
    sizes: dict[str, int]
    weights: tuple[Mapping[str, Any], ...]
    using_native_slab: bool = False

def query_pairformer_sizes(cfg: Mapping[str, Any], *, so_path: str | Path | None = None, require_native: bool = False) -> dict[str, int]
def register_pairformer_ffi_capsules(capsules: Mapping[str, Any], *, platform: str = "CUDA") -> tuple[str, ...]

def ensure_pairformer_ffi_registered(
    so_path: str | Path | None = None,
    *,
    platform: str = "CUDA",
    require_cuda_device: bool = True,
) -> tuple[str, ...]

def pack_pairformer_slab_jax(
    blocks: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    use_ffi: bool | None = None,
    use_native: bool | None = None,
    core_so_path: str | Path | None = None,
    stream: int | None = None,
) -> PackedPairformerSlab

def pairformer_fwd_jax(
    s_in: Any | None,
    z_in: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    save_for_bwd: bool = False,
    use_ffi: bool | None = None,
) -> tuple[Any | None, Any]                   # (s_out | None, z_out); F+B via @jax.custom_vjp

def pair_only_fwd_jax(
    z_in: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    use_ffi: bool | None = None,
) -> Any                                      # z_out; native FFI is F only (pure-JAX ref is F+B)

def msa_module_fwd_jax(
    m_in: Any,
    z_in: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    seq_mask: Any | None = None,
    msa_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_weights: Any | None = None,
    return_m: bool = True,
    use_ffi: bool | None = None,
) -> tuple[Any | None, Any]                   # (m_out | None, z_out); native FFI is F only

def diff_transformer_fwd_jax(
    a_in: Any,
    s_cond: Any,
    slab: PackedPairformerSlab | Any,
    cfg: Mapping[str, Any] | None = None,
    *,
    z_in: Any | None = None,
    pair_bias_in: Any | None = None,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    use_ffi: bool | None = None,
) -> Any                                      # a_out; native FFI is F only

def build_af3_packed_slab(
    cname: str,
    inst: Any,
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
    *,
    use_native: bool | None = None,
    core_so_path: str | Path | None = None,
) -> PackedPairformerSlab | None
```

### 4.3 JAX ProteinMPNN XLA FFI (`ariax_formers.jax.mpnn_ops`, re-exported on `ariax_formers.jax`)

Zero-copy `jax.jit`- and CUDA-Graph-safe ProteinMPNN / SolubleMPNN encode + autoregressive decode sampler (zero `torch` import required). Also exports sizing and pure-NumPy reference helpers: `compute_mpnn_slab_offsets`, `compute_mpnn_ws_bytes`, `query_mpnn_sizes`, `mpnn_encode_numpy`, `mpnn_decode_sample_numpy`, and `mpnn_sample_numpy`.

```python
def is_jax_mpnn_available(so_path: str | Path | None = None, *, check_devices: bool = False) -> bool

def ensure_mpnn_ffi_registered(
    so_path: str | Path | None = None,
    *,
    platform: str = "CUDA",
    require_cuda_device: bool = True,
) -> tuple[str, ...]

def pack_mpnn_weights(
    weights: Mapping[str, Any],               # flat or nested PyTorch ([out,in]) or Haiku/ColabDesign ([in,out]) dicts
    *,
    is_bf16: bool = False,
    layout: str = "auto",
    return_offsets: bool = False,
    as_jax: bool = False,
) -> Any                                      # uint8 ndarray / jax.Array (or (slab, offsets) when return_offsets=True)

def build_tied_csr(
    decoding_order_row0: Sequence[int],
    groups: Sequence[Sequence[int]],
    weights_map: Mapping[int, float] | Sequence[Sequence[float]] | Sequence[float] | None = None,
    length: int | None = None,
    *,
    divide_by_group_size: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # (offsets_i32, nodes_i32, weights_f32, order_i32)

def mpnn_sample_fwd(
    slab: Any,                                # 1D uint8 slab from pack_mpnn_weights(..., as_jax=True)
    X_backbone: Any,                          # [G, L, 4, 3] float32
    mask: Any,                                # [G, L] float32 ([1, L] when shared_graph=True)
    residue_idx: Any,                         # [G, L] int32
    chain_labels: Any,                        # [G, L] int32
    chain_mask: Any,                          # [B, L] float32
    S_true: Any,                              # [B, L] int32
    *,
    decoding_order: Any | None = None,        # [B, L] int32 (REQUIRED whenever tie_groups=False)
    bias_per_res: Any | None = None,
    temperature_per_res: Any | None = None,
    omit_mask: Any | None = None,
    group_offsets: Any | None = None,
    group_nodes: Any | None = None,
    group_weights: Any | None = None,
    external_u_or_gumbel: Any | None = None,
    seed: int = 0,                            # Python/NumPy int (must be static under jax.jit)
    rng_offset: int = 0,                      # Python/NumPy int (must be static under jax.jit)
    k_neighbors: int = 48,
    sample_mode: SampleMode | int = SampleMode.JAX_GUMBEL,
    tie_groups: bool = False,
    simultaneous_groups: bool = False,
    shared_graph: bool = True,
    is_bf16: bool = False,
    return_probs: bool = True,
    return_log_probs: bool = True,
    flags: int | None = None,
    scale: float = 30.0,
    eps: float = 1e-5,
    arch_id: int = 0,
    use_ffi: bool | None = None,
) -> dict[str, Any]                           # {"S": [B,L] int32, "probs": [B,L,21] FP32|None, "sampling_probs": [B,L,20] FP32|None, "log_probs": [B,L,21] FP32|None}
```

**`jax.jit` Example (ProteinMPNN / SolubleMPNN via XLA FFI with safe eager CPU fallback):**

```python
import functools
import jax
import jax.numpy as jnp
from ariax_formers.jax.mpnn_ops import (
    SampleMode,
    ensure_mpnn_ffi_registered,
    is_jax_mpnn_available,
    mpnn_sample_fwd,
    pack_mpnn_weights,
)

use_ffi = is_jax_mpnn_available(check_devices=True)
if use_ffi:
    ensure_mpnn_ffi_registered()

# `haiku_or_pt_weights` is your loaded ProteinMPNN / SolubleMPNN parameter dict
slab = pack_mpnn_weights(haiku_or_pt_weights, is_bf16=False, as_jax=True)

def _sample_batch(X, mask_g, res_idx, chains, chain_mask, S_true, decoding_order, temp, seed_offset):
    return mpnn_sample_fwd(
        slab, X, mask_g, res_idx, chains, chain_mask, S_true,
        decoding_order=decoding_order,
        temperature_per_res=temp,
        seed=0,
        rng_offset=seed_offset,               # static Python int (not a JAX tracer)
        k_neighbors=48,
        sample_mode=SampleMode.JAX_GUMBEL,
        shared_graph=True,
        use_ffi=use_ffi,
    )

# Only jax.jit when CUDA XLA FFI is active; the NumPy CPU fallback runs eagerly
sample_batch = functools.partial(jax.jit, static_argnums=(8,))(_sample_batch) if use_ffi else _sample_batch

B, L = 8, 128
out = sample_batch(
    X=jnp.zeros((1, L, 4, 3), jnp.float32),
    mask_g=jnp.ones((1, L), jnp.float32),     # [G, L] with G=1 under shared_graph=True
    res_idx=jnp.arange(L, dtype=jnp.int32)[None, :],
    chains=jnp.ones((1, L), jnp.int32),
    chain_mask=jnp.ones((B, L), jnp.float32),
    S_true=jnp.zeros((B, L), jnp.int32),
    decoding_order=jnp.broadcast_to(jnp.arange(L, dtype=jnp.int32), (B, L)),
    temp=jnp.full((B, L), 0.1, jnp.float32),
    seed_offset=0,
)
S_tokens, probs, sampling_probs, log_probs = out["S"], out["probs"], out["sampling_probs"], out["log_probs"]
```

### 4.4 Apple Silicon PyTorch MPS, JAX Metal, and Cloud TPU Pointers

- **Apple Silicon PyTorch MPS (`ariax_formers.metal`):** Native Metal/MPS dispatch is **enabled by default** on Apple Silicon (`macOS arm64`) under `AFM_BACKEND=auto` across the 49 operators registered in `TORCH_LIBRARY(ariax_formers_mps)` (including `MPNN`, `TriMul`, `TriAttn`, `ESMC`, `IPA`, `sparse_edge`, `structure_module_fwd`, and opt-in `W8A16` formats `e4m3_g32`, `e4m3_g32_bf16`, `int8_g128` checked via `_mps_dispatch.w8_capabilities()` / `w8_bridge_ready(device, fmt)`). Opt out via `AFM_MPS=0`, `AFM_BACKEND=cpu`, `AFM_DISABLE=1`, or legacy `AFM_MPS_EXPERIMENTAL=0`. Structural `convert()` on MPS is inference-only for general models (`.eval()` + `no_grad`), with frozen-weight differentiable `ESMFold2` `C_z=256` pair-only `F+B` (checkpointed native Metal backward kernels) and chunk-checkpointed frozen-weight `ESMC` `F+B` enabled (`ariax_formers.torch.MPS_AUTOGRAD_SUPPORTED = True`); dedicated zero-atomic native MPS backward passes for attention, transition, triangular, IPA, and sparse-edge operations (`triattn_bwd`, `single_apb_bwd`, `pair_swiglu_bwd`, `trimul_bwd`, `ipa_bwd_v2`, `edge_attn_bwd`, `edge_reduce_bwd`) are provided in `ariax_formers.metal._mps_autograd`. Inspect availability and unified-memory headroom with:
  - `ariax_formers.metal.mps_enabled(*, default=True) -> bool` *(backwards-compatible alias: `ariax_formers.metal.mps_experimental_enabled(*, default=True) -> bool`)*
  - `ariax_formers.metal.is_mps_native_available(*, auto_build=False, require_experimental_flag=True) -> bool`
  - `ariax_formers.metal.check_memory_fit(requested_bytes, headroom_bytes=0) -> dict[str, int | bool]`
- **Apple Silicon JAX AF2 Metal (`ariax_formers.metal` / `af2.metal_ops`, `metaljax` primitives):** Separate from both direct CUDA XLA FFI (Section 4.2) and JAX AF3 external Metal FFI below. Call `ariax_formers.metal.get_metal_af2_backend().configure_before_jax()` **before** importing `jax`. Runtime dispatch negotiates the **48-bit `metaljax` capability bitmask** (`bits 0..47`, `metaljax_fbc_kernels_abi_v2()` / `CAP_BIT_SPECS` in `ariax_formers.metal._metal_dispatch_policy`) to gate fine kernels and coarse trunks. Direct ops and weight packers live in `ariax_formers.metal.metal_ops` (e.g. `metal_tri_mul_forward`, `metal_attention_forward`, `metal_transition_forward`, `metal_flash_ipa`, `metal_evo_trunk_grad`, `metal_template_pair_stack`, `pack_evoformer_weights`, `pack_extra_msa_weights`, `pack_template_stack_weights`, `pack_template_stack_weights_from_haiku`).
- **Apple Silicon JAX AF3 External Metal FFI (`ariax_formers.metal._metal_af3` / `csrc/jax_metal_ffi/`):** Distinct pure-C99 external FFI bridge targeting `metaljax` (separate from direct CUDA XLA FFI in Section 4.2 and AF2 `metaljax` primitives above). `csrc/jax_metal_ffi/afm_jax_metal_ffi.h` exports 8 C99 entry points: `afm_jax_metal_ffi_api_version`, `afm_jax_metal_ffi_last_error_v1`, `afm_jax_metal_ffi_init_v1`, `afm_jax_metal_ffi_triattn_fwd_v1`, `afm_jax_metal_ffi_gemm_v1`, `afm_jax_metal_ffi_run_selftest_triattn_v1`, `afm_jax_metal_ffi_dispatch_v1`, and `afm_jax_metal_ffi_register_with_metaljax_v1`. Python helpers include `is_af3_metal_supported() -> bool`, `has_external_ffi_support(*, probe_device=False) -> bool`, `ensure_jax_metal_ffi_loaded(*, cache_root=None)`, `ensure_metaljax_external_ffi_registered(*, probe_device=True) -> bool`, `metal_af3_dispatch(cname, inst, *args, **kwargs)`, and `get_metal_af3_ops() -> dict[str, Any]` covering `AF3_SUPPORTED_CLASSES` (`PairformerStack`, `PairformerIteration`, `MsaModule`, `DiffusionTransformer`). Controlled by `AFM_METAL_AF3` (default `"1"`) and `AFM_METAL_JAX_FFI_CACHE_DIR`.
- **Google Cloud TPU (`ariax_formers.tpu` / `af2.tpu_ops` / `torch_xla_bridge`):** Check `ariax_formers.tpu.tpu_requested(env=None) -> bool`, retrieve the router adapter via `ariax_formers.tpu.get_tpu_af2_backend()` (`.get_kernel_ops()`, `.get_af3_ops()`, `.get_af3_sublayer_ops()`, `.select_remat_policy(...)`), invoke pure-JAX Pallas Mosaic ops from `ariax_formers.tpu.tpu_ops` (`tpu_tri_mul_mosaic_forward`, `tpu_triattn_fused_forward`, `tpu_triangle_attention_bhds`, `tpu_transition_forward`, `tpu_outer_product_mean_forward`, `run_tpu_layer_stack`), or use the scoped Tier-1 inference-only PyTorch/XLA bridge in `ariax_formers.tpu.torch_xla_bridge` (`is_torch_xla_tpu_available`, `can_dispatch_torch_xla_trunk`, `run_torch_xla_pairformer`, `run_torch_xla_msa_module`) for eligible `Pairformer`, `pair_only`, and `MSA` calls (Tier-2 PyTorch plugins, All-Atom `F+B`, `DT`, and `AtomWindow` fail open on Cloud TPU). See [Hardware Matrix](HARDWARE_MATRIX.md) and [Advanced Usage](ADVANCED_USAGE.md).

---

## 5. Top-Level Plugin and Context APIs

All functions below are exported directly on `import ariax_formers as afm` (zero eager `torch` or `jax` import on package load):

```python
# Lifecycle & scoped activation
def activate(
    backend: str | None = None,
    precision: str | None = None,
    strict: bool = False,
    verbose: bool | None = None,
    *,
    targets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]

def deactivate() -> dict[str, Any]            # {"unpatched": ..., "removed_hooks": int}

def accelerated(
    backend: str | None = None,
    precision: str | None = None,
    strict: bool = False,
    verbose: bool | None = None,
    *,
    targets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> Iterator[dict[str, Any]]                 # context manager; restores state on exit

# Registry & introspection
def patch_all(targets: set[str] | None = None, *, strict: bool = False) -> dict[str, PatchResult]
def unpatch_all() -> dict[str, PatchResult]
def patch_target(name: str, *, strict: bool = False, **kwargs: Any) -> PatchResult
def unpatch_target(name: str) -> PatchResult
def list_plugins() -> tuple[str, ...]
def get_status() -> dict[str, object]
```

**Registered Plugin Names (`afm.list_plugins()` — 22 targets):**
`alphafold2`, `alphafold3`, `bindcraft2`, `bioemu2`, `boltz2`, `boltzgen`, `chai1_eager`, `colabdesign`, `colabfold`, `esmc`, `esmfold2`, `hf_esmfold`, `ipa_models`, `mol1`, `mpnn`, `opendde`, `openfold3`, `promera2`, `protenix`, `rf3_rfd3`, `rfd4_proteina`, `sparse_models`.

**Direct Per-Model Patch Helpers on `ariax_formers`:**

| Helper Signature | Target | Matching Unpatch Helper |
| :--- | :--- | :--- |
| `patch_ipa_models(*, strict: bool = False) -> PatchResult` | Standalone IPA models | `unpatch_ipa_models() -> PatchResult` |
| `patch_sparse_models(*, strict: bool = False) -> PatchResult` | Sparse kNN / edge GNN models | `unpatch_sparse_models() -> PatchResult` |
| `patch_esmc(*, strict: bool = False) -> PatchResult` | ESMC / ESM3 / ESM2 PLMs | `unpatch_esmc() -> PatchResult` |
| `patch_boltzgen(*, strict: bool = False) -> PatchResult` | BoltzGen | `unpatch_boltzgen() -> PatchResult` |
| `patch_opendde(*, strict: bool = False) -> PatchResult` | OpenDDE-v2 | `unpatch_opendde() -> PatchResult` |
| `patch_hf_esmfold(*, strict: bool = False, enable_cudagraph: bool = True) -> PatchResult` | HuggingFace `EsmForProteinFolding` | `unpatch_hf_esmfold() -> PatchResult` |
| `patch_esmfold2(*, strict: bool = False, enable_frozen_bwd: bool = True, precision_mode: str \| None = None) -> Any` | ESMFold2-Fast | `unpatch_target("esmfold2")` |
| `patch_boltz2(*, strict: bool = False, enable_frozen_bwd: bool = True, precision_mode: str \| None = None) -> Any` | Boltz-2 | `unpatch_target("boltz2")` |
| `patch_protenix(*, strict: bool = False, enable_frozen_bwd: bool = True, precision_mode: str \| None = None) -> Any` | Protenix v1 / v2 | `unpatch_target("protenix")` |
| `patch_openfold3(*, strict: bool = False, enable_frozen_bwd: bool = True, precision_mode: str \| None = None) -> Any` | OpenFold3 | `unpatch_target("openfold3")` |
| `patch_alphafold2(*, strict: bool = False) -> Any` | AlphaFold 2 (JAX) | `unpatch_target("alphafold2")` |
| `patch_alphafold3(*, strict: bool = False) -> Any` | AlphaFold 3 (JAX) | `unpatch_target("alphafold3")` |
| `patch_colabfold(*, strict: bool = False) -> Any` | ColabFold (JAX) | `unpatch_target("colabfold")` |
| `patch_colabdesign(*, strict: bool = False) -> Any` | ColabDesign (JAX) | `unpatch_target("colabdesign")` |
| `patch_bindcraft2(*, strict: bool = False) -> Any` | BindCraft2 (JAX) | `unpatch_target("bindcraft2")` |

---

## See Also

- [Pipeline Integration Guide](PIPELINE_INTEGRATION_GUIDE.md) — 2-tier architecture, why-didn't-it-accelerate diagnostics, and AI coding agent playbook.
- [Advanced Usage](ADVANCED_USAGE.md) — Source builds, environment variables, precision modes, slab disk caching, and `serve` / `prebuild`.
- [Hardware Matrix](HARDWARE_MATRIX.md) — Chip-by-model certification matrix across CUDA, Cloud TPU, and Apple Silicon.
- [Architecture](ARCHITECTURE.md) — Shared C-ABI v3 CUDA core, DSO packaging, and backend router seams.
