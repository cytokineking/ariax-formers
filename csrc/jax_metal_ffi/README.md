# Ariax Formers Shared JAX-Metal FFI Adapter (`csrc/jax_metal_ffi/`)

Pure C99 ABI adapter bridging external JAX-Metal backends directly onto
`libariax_formers_core_metal.dylib` with **zero** PyTorch, JAX, MLX, PJRT, or
XLA header lock-in, **zero** host copies, and **zero** GPU completion waits on
the dispatch path.

## Build

The maintained builder is `ariax_formers.metal._metal_af3.build_jax_metal_ffi_dylibs()`
(called automatically by `ensure_jax_metal_ffi_loaded()`), which hashes the native
build inputs, resolves sources in both editable checkouts and installed
wheels via `ariax_formers.core.paths.find_csrc_root()` (with an
`AFM_METAL_CORE_DIR` override), and compiles both libraries under `flock`.
The builder and CLI use `AFM_METAL_JAX_FFI_CACHE_DIR` when set, then
`$AFM_CACHE_DIR/jax_metal_ffi`, then `$XDG_CACHE_HOME/ariax_formers/jax_metal_ffi`,
and finally `~/.cache/ariax_formers/jax_metal_ffi`.

```sh
python3 -c "from ariax_formers.metal._metal_af3 import build_jax_metal_ffi_dylibs; print(build_jax_metal_ffi_dylibs())"
```

Manual `clang++` equivalent (must compile all **10** `csrc/metal_core/` `.mm`
translation units listed in `_metal_af3._CORE_MM_REL_PATHS` so every engine
symbol referenced by `afm_jax_metal_ffi.mm` links cleanly):

```sh
clang++ -ObjC++ -std=c++20 -O3 -fPIC -fobjc-arc -fvisibility=hidden -dynamiclib \
  -Wall -Wextra -Werror -install_name @rpath/libariax_formers_core_metal.dylib \
  -I csrc/metal_core \
  csrc/metal_core/afm_metal_core.mm \
  csrc/metal_core/afm_metal_caps.mm \
  csrc/metal_core/engine/afm_metal_pairformer.mm \
  csrc/metal_core/engine/afm_metal_msa.mm \
  csrc/metal_core/engine/afm_metal_diffusion.mm \
  csrc/metal_core/engine/afm_metal_esmc.mm \
  csrc/metal_core/engine/afm_metal_bwd.mm \
  csrc/metal_core/engine/afm_metal_ipa_sm.mm \
  csrc/metal_core/engine/afm_metal_mpnn_sparse.mm \
  csrc/metal_core/engine/afm_metal_w8.mm \
  -framework Metal -framework Foundation \
  -o libariax_formers_core_metal.dylib

clang++ -ObjC++ -std=c++20 -O3 -fPIC -fobjc-arc -fvisibility=hidden -dynamiclib \
  -Wall -Wextra -Werror -install_name @rpath/libariax_formers_jax_metal_ffi.dylib \
  -I csrc/jax_metal_ffi -I csrc/metal_core \
  csrc/jax_metal_ffi/afm_jax_metal_ffi.mm \
  -L . -lariax_formers_core_metal -Wl,-rpath,@loader_path \
  -framework Metal -framework Foundation \
  -o libariax_formers_jax_metal_ffi.dylib
```

Stage either `ariax_formers.metallib` or `afm_metal_kernels.metal` next to
`libariax_formers_core_metal.dylib`, and also stage `kernels/` for modular
Metal operations (or configure `AFM_METAL_METALLIB`, `AFM_METAL_KERNEL_SOURCE`,
and `AFM_METAL_KERNELS_DIR`).

## Exported C99 Entry Points (`afm_jax_metal_ffi.h`)

The header exports **8** C99 symbols:

| Symbol | Purpose |
| --- | --- |
| `afm_jax_metal_ffi_api_version` | Returns `AFM_JAX_METAL_FFI_ABI_VERSION` (`1u`). |
| `afm_jax_metal_ffi_last_error_v1` | Returns thread-local error message from the last failed call. |
| `afm_jax_metal_ffi_init_v1` | Initializes `libariax_formers_core_metal.dylib` for an optional borrowed `id<MTLDevice>`. |
| `afm_jax_metal_ffi_triattn_fwd_v1` | Direct Flash Triangle Attention forward dispatch (`AfmJaxMetalTriAttnAttrV1`). |
| `afm_jax_metal_ffi_gemm_v1` | Direct fused GEMM dispatch (`AfmJaxMetalGemmAttrV1`). |
| `afm_jax_metal_ffi_run_selftest_triattn_v1` | Standalone GPU self-test helper testing borrowed encoder and command-buffer handoff modes with `0xA5` sentinel guard bytes. |
| `afm_jax_metal_ffi_dispatch_v1` | `MetalJaxExternalFfiCallbackV1` multiplexer routing **17** `afm_metal_ffi.*` targets (`triattn_{fwd,bwd}_v1`, `gemm_v1`, `single_apb_{fwd,bwd}_v1`, `trimul_{full,bwd}_v1`, `pair_swiglu_{v1,bwd_v1}`, `atom_window_attn_v1`, `horn_align_v1`, `pairformer_stack_fwd_v1`, `msa_stack_fwd_v1`, `diff_transformer_fwd_v1`, `ipa_{fwd,bwd}_v2`, `structure_module_fwd_v1`). |
| `afm_jax_metal_ffi_register_with_metaljax_v1` | Registers `afm_jax_metal_ffi_dispatch_v1` dynamically via a loaded `metaljax` `dlopen` handle. |

## Context Handoff Modes

`AfmJaxMetalContextV1` accepts **exactly one** borrowed Metal handle:

| Backend | Field populated | Ownership / lifecycle invariant |
| --- | --- | --- |
| `metaljax` | `mtl_command_encoder` | Borrows `mlx::core::metal::CommandEncoder::get_command_encoder()`; never calls `endEncoding`, `commit`, or `waitUntilCompleted`. |
| `dfm/jax-graft` | `mtl_command_buffer` | Borrows `id<MTLCommandBuffer>` inside `rt::Stream::EncodeExternal`; creates a local `MTLComputeCommandEncoder`, encodes, and always calls `endEncoding` (including on error); never calls `commit` or `waitUntilCompleted`. |

## 1. `metaljax` Integration: External Registration vs. Manual Plugin Hook

### 1a. Dynamic External Registration (Preferred — `python/ariax_formers/metal/_metal_af3.py`)

When the installed `metaljax` binary exports `metaljax_register_external_ffi`,
**no manual `metaljax` source edits are required**. `ariax-formers` probes
the symbol without calling `dlopen` (`has_external_ffi_support()` /
`is_af3_metal_supported()`), builds/loads both dylibs via
`ensure_jax_metal_ffi_loaded()`, and calls
`ensure_metaljax_external_ffi_registered()`, which invokes
`afm_jax_metal_ffi_register_with_metaljax_v1()` to register
`afm_jax_metal_ffi_dispatch_v1` for all 17 `afm_metal_ffi.*` targets.

### 1b. Manual `metaljax` Hook (Legacy / Custom Forks, ~150 LOC)

For `metaljax` forks without `metaljax_register_external_ffi`:
1. Allowlist custom-call target names (e.g. `"afm_metal_ffi.triattn_fwd_v1"`, `"afm_metal_ffi.gemm_v1"`) in
   `ValidateStablehloCustomCalls` (`plugin-native/metal/metal_executable.cc`).
2. Lower them in `Lowering::LowerCustomCall` (`plugin-native/metal/metal_lowering.cc`)
   to tape entries dispatched in `plugin-native/runtime/emits.cc` alongside
   `FlashTriAttnForward` (`kFlashTriAttnFwd`).
3. Implement a `metaljax::ZeroCopyPrimitive` (matching
   `plugin-native/runtime/mlx_metal_encoder.h`) whose `eval_gpu` extracts each
   contiguous `mlx::core::array`'s `buffer().ptr()` and `offset()` (just like
   `flash_tri_attn.cc` passes `indirect_buf.buffer().ptr()` /
   `indirect_buf.offset()`), calls `afm_jax_metal_ffi_init_v1(nullptr)` once,
   and forwards the borrowed encoder:

```cpp
// Inside metaljax::ZeroCopyPrimitive::eval_gpu(inputs, outputs)
auto& enc = mlx::core::metal::get_command_encoder(stream());
AfmJaxMetalContextV1 ctx{};
ctx.mtl_device = nullptr;  // validated against enc.device if provided
ctx.mtl_command_encoder = enc.get_command_encoder();
ctx.mtl_command_buffer = nullptr;

auto make_view = [](const mlx::core::array& a, uint32_t dtype) {
  AfmJaxMetalBufferViewV1 v{};
  v.mtl_buffer = const_cast<void*>(a.buffer().ptr());
  v.byte_offset = static_cast<uint64_t>(a.offset());
  v.byte_length = static_cast<uint64_t>(a.nbytes());
  v.dtype = dtype;
  v.rank = static_cast<uint32_t>(a.ndim());
  for (uint32_t i = 0; i < v.rank; ++i) v.dims[i] = static_cast<uint32_t>(a.shape(i));
  return v;
};

AfmJaxMetalStatusV1 st = afm_jax_metal_ffi_triattn_fwd_v1(
    &ctx, &attr, in_views.data(), n_in, out_views.data(), n_out);
if (st != AFM_JAX_METAL_OK) {
  throw std::runtime_error(afm_jax_metal_ffi_last_error_v1());
}
```

Do **not** call `enc.end_encoding()` or wait on the stream; MLX retains the
input/output buffers and commits the command buffer according to its own batching
policy.

## 2. `dfm/jax-graft` `XLA_FFI` Hook (~50 LOC)

In `metal_pjrt/ffi/` (mirroring `metal_pjrt/ffi/metal_ffi.h` and
`metal_pjrt/ffi/scan_ffi.cc`, registered in `metal_pjrt/ffi/BUILD.bazel` with
`XLA_FFI_REGISTER_HANDLER(..., "METAL", ...)`):

1. Obtain `MetalContext` via `GetMetalContext(stream)`.
2. Resolve each `ffi::AnyBuffer::untyped_data()` pointer via
   `ctx->device->Resolve(ptr)` (returning `rt::BufferRef{MTL::Buffer*, offset}`).
3. Initialize once with `afm_jax_metal_ffi_init_v1(ctx->device->mtl())`.
4. Dispatch inside `ctx->stream->EncodeExternal`:

```cpp
// Inside XLA_FFI execute handler (after resolving BufferRef for each arg/ret)
return ctx->stream->EncodeExternal(
    [&](void* mtl_command_buffer) -> absl::Status {
      AfmJaxMetalContextV1 fctx{};
      fctx.mtl_device = static_cast<void*>(ctx->device->mtl());
      fctx.mtl_command_encoder = nullptr;
      fctx.mtl_command_buffer = mtl_command_buffer;

      AfmJaxMetalStatusV1 st = afm_jax_metal_ffi_triattn_fwd_v1(
          &fctx, &attr, in_views.data(), n_in, out_views.data(), n_out);
      if (st != AFM_JAX_METAL_OK) {
        return absl::InternalError(afm_jax_metal_ffi_last_error_v1());
      }
      return absl::OkStatus();
    },
    estimated_flops);
```

Because `afm_jax_metal_ffi_*` validates every buffer view before calling
`[cmdBuf computeCommandEncoder]`, always calls `[localEnc endEncoding]` even
when the kernel returns an error, and never commits or waits, it satisfies
`rt::Stream::EncodeExternal`'s queue-lock contract verbatim (mirroring
`metal_pjrt/blas/mps_gemm.h` `RunMpsGemm`).

## Verification

- CPU-only C99/C++20 header audit, compile+link, symbol hygiene (`nm -gU` /
  `otool -L`), and fail-closed validation:
  `pytest tests/test_w2_2j_jax_ffi_contract.py -k cpu`
- Standalone GPU nonzero-offset (`+256 B`) parity test covering both borrowed
  encoder and borrowed command buffer modes (requires Metal GPU):
  `pytest tests/test_w2_2j_jax_ffi_contract.py -m gpu`
