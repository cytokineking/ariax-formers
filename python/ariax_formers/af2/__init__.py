# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).
"""Versioned direct AF2 Public API v1.

Importing ``ariax_formers.af2`` performs ZERO eager ``jax``, ``torch``, or
``numpy`` imports and installs NO monkey-patches or import hooks. Native stages,
backend objects, Metal/TPU kernel namespaces, and slab helpers resolve lazily on
first access.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Iterator, Mapping, Sequence

from ariax_formers import __version__
from ariax_formers.core import _wheel, backends, cuda_env, env
from ariax_formers.core._wheel import CORE_API_VERSION
from ariax_formers.metal import metal_ops
from ariax_formers.tpu import Af2ModelBindings, af2_model_bindings, set_af2_model_bindings, tpu_ops

API_VERSION = 1

# Resolve the original callables once so SafeKey and VJP boundaries are never re-wrapped.
_EXPORTS: dict[str, tuple[str, ...]] = {
    "jax.trunk_ops": (
        "ensure_trunk_registered",
        "trunk_meta",
        "native_trunk_enabled",
        "native_trunk_eligible",
        "native_trunk_env_signature",
        "capture_run_flags",
        "try_run_native_evoformer_stack",
        "try_run_native_extra_msa_stack",
        "try_run_native_template_stack",
        "try_run_native_structure_module",
        "pack_model_evoformer_slab",
        "pack_model_extra_msa_slab",
        "pack_model_tmpl64_slab",
        "pack_model_sm_slab",
        "can_prepack_multimer_pass_dropouts",
        "external_tape_enabled",
        "external_tape_last_plan",
        "external_tape_stats",
        "reserve_external_tape_slot",
        "release_external_tape_pool",
        "multi_state_count_context",
        "prepare_mxfp8_slab",
        "mxfp8_cache_stats",
        "release_mxfp8_cache_all",
    ),
    "jax.monomer_trunk": (
        "monomer_native_trunk_enabled",
        "monomer_native_trunk_eligible",
        "try_run_native_monomer_evoformer_stack",
        "try_run_native_monomer_extra_msa_stack",
        "pack_monomer_evoformer_slab",
        "pack_monomer_extra_msa_slab",
    ),
    "jax.prng_pack": ("pack_pass_dropouts", "pack_step_dropouts"),
    "metal": ("MetalAf2Backend", "get_metal_af2_backend"),
    "tpu": (
        "TpuAf2Backend",
        "get_tpu_af2_backend",
        "get_tpu_hw",
        "is_tpu",
        "tpu_triangle_attention_bhds",
        "parse_tpu_complex_vmap_b",
        "compute_per_lane_tpu_hbm_gib",
        "tpu_runtime_policy_context",
    ),
}
_MODULES: dict[str, str] = {name: module for module, names in _EXPORTS.items() for name in names}
_HOOK_FILE = os.path.realpath(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "_hook", "sitecustomize.py")
)
_YIELD_ATTR_PREFIXES = ("try_run_native_", "pack_model_", "pack_monomer_")
_TRANSPARENT_CALLER_MODULES = frozenset(
    {"contextlib", "importlib._bootstrap", "importlib._bootstrap_external"}
)


def _loaded_hook_modules() -> tuple[Any, ...]:
    out: list[Any] = []
    pkg_sc = sys.modules.get("ariax_formers._hook.sitecustomize")
    if pkg_sc is not None:
        out.append(pkg_sc)
    top_sc = sys.modules.get("sitecustomize")
    if top_sc is not None and top_sc is not pkg_sc:
        mod_file = getattr(top_sc, "_THIS_FILE", None)
        if isinstance(mod_file, str) and os.path.realpath(mod_file) == _HOOK_FILE:
            out.append(top_sc)
    return tuple(out)


def _caller_is_internal(depth: int = 3) -> bool:
    try:
        frame = sys._getframe(depth)
    except (AttributeError, ValueError):
        return False
    while frame is not None:
        mod_name = str(frame.f_globals.get("__name__") or "")
        if mod_name in _TRANSPARENT_CALLER_MODULES:
            frame = frame.f_back
            continue
        return mod_name == "ariax_formers" or mod_name.startswith("ariax_formers.")
    return False


def _yield_af2_autopatch(reason: str) -> None:
    """Suppress ``auto_pth`` AF2-family hooks on external Tier-1 AF2 entry points."""
    hook_mods = _loaded_hook_modules()
    if not hook_mods or _caller_is_internal():
        return
    for hook_mod in hook_mods:
        is_auto_fn = getattr(hook_mod, "is_auto_patch_active", None)
        if callable(is_auto_fn) and is_auto_fn():
            return
    for hook_mod in hook_mods:
        suppress_fn = getattr(hook_mod, "suppress_autopatch", None)
        if callable(suppress_fn):
            suppress_fn(("af2",), unpatch=True, reason=reason)


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    yields_autopatch = name == "ensure_trunk_registered" or name.startswith(_YIELD_ATTR_PREFIXES)
    if yields_autopatch:
        _yield_af2_autopatch(f"af2.{name}")
    module = importlib.import_module(f"ariax_formers.{_MODULES[name]}")
    value = getattr(module, name)
    # Caching a yielding export here would bypass the check after an internal
    # lookup or a later deactivate(). The backing module keeps callable identity.
    if not yields_autopatch:
        globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def metal_requested() -> bool:
    """Pure-stdlib probe returning True if Metal was selected/requested (never imports JAX)."""
    from ariax_formers.metal._apple import metal_requested as _metal_requested

    return bool(_metal_requested())


def tpu_requested(environ: Mapping[str, str] | None = None) -> bool:
    """Pure-stdlib probe returning True if TPU was requested in *environ* (never imports JAX)."""
    from ariax_formers.tpu._tpu import tpu_requested as _tpu_requested

    return bool(_tpu_requested(environ))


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
) -> tuple[bool, Any, Any, Any]:
    """Host-side Tier-1 slab prepacking for CUDA and Metal native AF2 trunks.

    Returns ``(ok, slabs, pair_steps, extra_empty)``. Returns
    ``(False, None, None, None)`` when inactive, ineligible, traced, or inside
    an existing slab trace scope.
    """
    _yield_af2_autopatch("af2.prepare_host_slabs")
    if not isinstance(model_params, Mapping) or not model_params:
        return False, None, None, None
    from ariax_formers.plugins import _af2_common as common, _slab_cache as slab_cache

    eff_cfg = cfg if cfg is not None else config
    eff_gc = gc if gc is not None else global_config
    if eff_gc is None and eff_cfg is not None:
        model_cfg = common._cfg_get(eff_cfg, "model", None)
        eff_gc = (
            common._cfg_get(model_cfg, "global_config", None)
            if model_cfg is not None
            else common._cfg_get(eff_cfg, "global_config", None)
        )
    eff_backend = common.default_af2_backend() if backend is None else backend
    if eff_backend is None:
        return False, None, None, None
    if common._tree_has_tracer(model_params) or slab_cache.current_trace_slabs() is not None:
        return False, None, None, None

    if not (
        common._backend_coarse(eff_backend)
        and backends.backend_supports_precision(eff_backend, precision)[0]
        and common._safe_is_native_enabled(eff_backend)
    ):
        return False, None, None, None

    slabs = common.get_or_pack_model_slabs(
        model_params,
        config=eff_cfg,
        global_config=eff_gc,
        backend=eff_backend,
        precision=precision,
        strict=strict,
        plugin_name=plugin_name,
        weakref_owner=weakref_owner,
    )
    if slabs is None or (
        slabs.evo is None and slabs.tmpl is None and slabs.extra is None and slabs.sm is None
    ):
        return False, None, None, None

    pair_steps = None
    extra_empty = None
    supports_zc = (
        callable(getattr(eff_backend, "supports_zero_copy_pair_step", None))
        and eff_backend.supports_zero_copy_pair_step()
    )
    if isinstance(inputs, Mapping):
        if common._batch_needs_pair_steps(inputs, eff_cfg) and not (slabs.evo is not None and supports_zc):
            pair_steps = common.get_or_pack_pair_step_slabs(
                model_params,
                config=eff_cfg,
                global_config=eff_gc,
                backend=eff_backend,
                strict=strict,
                plugin_name=plugin_name,
            )
        extra_empty = common._wrap_extra_empty_for_jit(
            common._detect_host_extra_mask_empty(inputs, eff_cfg, eff_backend)
        )
    return True, slabs, pair_steps, extra_empty


def prepare_pair_step_host_slabs(
    params: Any,
    *,
    config: Any = None,
    global_config: Any = None,
    backend: Any | None = None,
    strict: bool = False,
    plugin_name: str = "af2",
) -> Any:
    """Pack and host-cache per-block Stage-1 pair-step weight slabs."""
    _yield_af2_autopatch("af2.prepare_pair_step_host_slabs")
    from ariax_formers.plugins import _af2_common

    return _af2_common.get_or_pack_pair_step_slabs(
        params,
        config=config,
        global_config=global_config,
        backend=backend,
        strict=strict,
        plugin_name=plugin_name,
    )


@contextmanager
def slab_trace_scope(
    slabs: Any,
    pair_steps: Any = None,
    extra_empty: Any = None,
    *,
    stopped_recycle: bool = False,
    scope_key: object | None = None,
) -> Iterator[Any]:
    """Bind prepacked slabs, pair-step slabs, and extra-MSA emptiness proof inside a JAX trace."""
    _yield_af2_autopatch("af2.slab_trace_scope")
    if slabs is None:
        yield None
        return
    from ariax_formers.plugins import _af2_common as common, _slab_cache as slab_cache

    meta = common._TraceMeta(
        in_alphafold=True,
        pair_steps=pair_steps,
        extra_mask_proven_empty=extra_empty,
        in_stopped_recycle=bool(stopped_recycle),
    )
    eff_scope_key = (None, common._current_trace_token()) if scope_key is None else scope_key
    with common._trace_meta_scope(meta):
        with slab_cache.trace_slab_scope(eff_scope_key, slabs) as scoped:
            yield scoped


def current_trace_slabs(scope_key: object | None = None) -> Any:
    """Return the active trace-scoped ``PackedModelSlabs``, if any."""
    from ariax_formers.plugins import _slab_cache

    return _slab_cache.current_trace_slabs(scope_key)


def device_ordinal(device: Any = None) -> int:
    """Return the active CUDA device ordinal (or ``0`` when non-CUDA/unspecified)."""
    if device is None and "ariax_formers.jax.trunk_ops" not in sys.modules:
        if "jax" not in sys.modules or not cuda_env.is_cuda_backend():
            return 0
    from ariax_formers.jax import trunk_ops

    target = trunk_ops._target_cuda_device() if device is None else device
    return int(trunk_ops._target_cuda_ordinal(target))


def extra_mask_proof() -> Any:
    """Issue a provenance token proving ``extra_msa_mask`` is statically empty."""
    from ariax_formers.jax import trunk_ops

    return trunk_ops.issue_extra_mask_proven_empty()


def valid_extra_mask_proof(proof: Any) -> bool:
    """Validate an extra-MSA empty-mask provenance token issued by ``extra_mask_proof()``."""
    if proof is None:
        return False
    from ariax_formers.jax import trunk_ops

    return (
        isinstance(proof, trunk_ops._ExtraMaskProvenEmpty)
        and proof._verified_token is trunk_ops._SLAB_PROVENANCE_TOKEN
    )


is_valid_extra_mask_proof = valid_extra_mask_proof
validate_extra_mask_proof = valid_extra_mask_proof


def pack_evo_stack_keys(
    stack_root_key: Any,
    num_blocks: int,
    *,
    opm_first: bool,
) -> tuple[Any, Any, Any]:
    """Advance sequential SafeKey carry identically to ``layer_stack`` + ``EvoformerIteration``."""
    from ariax_formers.jax import prng_pack

    return prng_pack._pack_evo_stack_keys(stack_root_key, num_blocks, opm_first=opm_first)


@dataclass(frozen=True, slots=True)
class Af2Runtime:
    """A resolved backend and optional trace-local model and TPU policy bindings."""

    backend: backends.Af2BackendProtocol | None
    precision: str
    bindings: Af2ModelBindings | None = None
    policy: Any = None

    @property
    def backend_name(self) -> str:
        return backends.backend_name(self.backend)

    @contextmanager
    def trace_context(self, *, state_lengths: Sequence[int] = ()) -> Iterator[None]:
        """Scope admission information and bindings around construction of a JAX trace."""
        with ExitStack() as stack:
            if self.bindings is not None:
                stack.enter_context(af2_model_bindings(self.bindings))
            if self.policy is not None:
                from ariax_formers.tpu._accel_tpu import tpu_runtime_policy_context

                stack.enter_context(tpu_runtime_policy_context(self.policy))
            if self.backend_name == "cuda" and len(state_lengths):
                from ariax_formers.jax.trunk_ops import multi_state_count_context

                stack.enter_context(multi_state_count_context(len(state_lengths), state_lengths=state_lengths))
            yield

    def prepare_weights(
        self,
        *,
        params: Mapping[str, Any],
        model_family: str,
        model_config: Any = None,
        require_grad: bool = True,
        state_lengths: Sequence[int] = (),
    ) -> Any:
        """Pack concrete model weights once. TPU and reference execution use the original tree."""
        if model_family not in ("monomer", "multimer"):
            raise ValueError("model_family must be 'monomer' or 'multimer'")
        if self.backend is None or self.backend_name == "tpu" or not params:
            return None
        from ariax_formers.plugins import _af2_common as common
        from ariax_formers.plugins._slab_cache import GLOBAL_HOST_SLAB_CACHE, PackedModelSlabs

        with self.trace_context(state_lengths=state_lengths):
            if self.backend_name == "cuda" and model_family == "multimer":
                return common.get_or_pack_model_slabs(
                    params,
                    config=model_config,
                    global_config={"model_family": model_family},
                    backend=self.backend,
                    precision=self.precision,
                    strict=True,
                )

            backend = self.backend
            arch = backend.arch_id()
            evo_blocks = common._extract_num_evo_blocks(model_config)
            extra_blocks = common._extract_num_extra_blocks(model_config)
            tmpl_blocks = 0
            cmd = None
            if self.backend_name == "metal":
                # Metal exposes stages directly; probe per-stage eligibility explicitly.
                if not common._has_scope_prefix(params, common._EVO_SCOPE) or not backend.is_eligible(
                    "evo_trunk",
                    opm_first=model_family == "multimer",
                    require_grad=require_grad,
                ):
                    evo_blocks = 0
                if not common._has_scope_prefix(params, common._EXTRA_SCOPE) or not backend.is_eligible(
                    "extra_msa",
                    pair_only=True,
                    require_grad=require_grad,
                ):
                    extra_blocks = 0
                if common._has_scope_prefix(params, common._TMPL_SCOPE):
                    tmpl_blocks = common._extract_num_tmpl_blocks(model_config)
                    if not backend.is_eligible(
                        "template_stack",
                        model_family=model_family,
                        num_blocks=tmpl_blocks,
                    ):
                        tmpl_blocks = 0
                if not (evo_blocks or extra_blocks or tmpl_blocks):
                    return None

                def pack() -> PackedModelSlabs:
                    return PackedModelSlabs(
                        evo=backend.pack_evo_slab(params, num_blocks=evo_blocks) if evo_blocks else None,
                        extra=backend.pack_extra_slab(params, num_blocks=extra_blocks) if extra_blocks else None,
                        tmpl=backend.pack_tmpl_slab(
                            params,
                            num_blocks=tmpl_blocks,
                            model_family=model_family,
                        )
                        if tmpl_blocks
                        else None,
                        arch_id=arch,
                        model_family=model_family,
                    )

            else:
                if require_grad:
                    return None
                from ariax_formers.jax import monomer_trunk as mono

                if not mono.monomer_native_trunk_enabled():
                    return None
                if not mono.monomer_native_extra_enabled():
                    extra_blocks = 0
                cmd = env.cmdbuf_enabled()

                def pack() -> PackedModelSlabs:
                    return PackedModelSlabs(
                        evo=mono.pack_monomer_evoformer_slab(params, num_blocks=evo_blocks, cmdbuf=cmd),
                        extra=mono.pack_monomer_extra_msa_slab(
                            params,
                            num_blocks=extra_blocks,
                            cmdbuf=cmd,
                        )
                        if extra_blocks
                        else None,
                        arch_id=arch,
                        model_family=model_family,
                    )

            if common._tree_has_tracer(params) or common._in_active_jax_trace():
                return pack()
            return GLOBAL_HOST_SLAB_CACHE.get_or_build(
                params,
                device_id=backend.device_id(),
                arch_id=arch,
                model_family=f"{self.backend_name}/{model_family}/{evo_blocks}/{extra_blocks}/{tmpl_blocks}/{cmd}",
                builder=pack,
            )

    def fingerprint(self) -> dict[str, Any]:
        return runtime_fingerprint(self)


def create_runtime(
    *,
    backend: str | None = None,
    precision: str | None = None,
    bindings: Af2ModelBindings | None = None,
    reference: bool = False,
    options: Mapping[str, Any] | None = None,
) -> Af2Runtime:
    """Select backend and precision once before tracing; optional *options* configure TPU policy."""
    _yield_af2_autopatch("af2.create_runtime")
    if bindings is not None and not isinstance(bindings, Af2ModelBindings):
        raise TypeError("bindings must be an Af2ModelBindings instance")
    if reference or not cuda_env.fast_kernels_enabled():
        return Af2Runtime(None, "exact", bindings)
    request = backends.validate_backend_name(
        backend if backend is not None else backends.configured_backend(),
        strict=True,
    )
    mode = backends.validate_precision_name(
        precision if precision is not None else backends.configured_precision(),
        strict=True,
    )
    selected = backends.select_af2_backend(requested=request)
    if selected is None or not backends.backend_device_supported(selected)[0]:
        return Af2Runtime(None, "exact", bindings)
    backends.validate_backend_precision(selected, mode, strict=True)
    policy = None
    if backends.backend_name(selected) == "tpu":
        policy = selected.resolve_policy(**(options or {}))
    elif options:
        raise ValueError("options are supported only for a TPU runtime")
    return Af2Runtime(selected, mode, bindings, policy)


def _dso_pair(arch: str, device: Any) -> tuple[Path, Path] | None:
    """Prefer the actual registered DSO pair for *device* over a new path override."""
    from ariax_formers.jax import build, trunk_ops

    key = (arch, trunk_ops._target_cuda_ordinal(device))
    with trunk_ops._REGISTER_LOCK:
        if key in trunk_ops._CORE_SO_PATHS:
            return Path(trunk_ops._CORE_SO_PATHS[key]), Path(trunk_ops._SO_PATHS[key])
    return build.prebuilt_trunk_libs(arch)


# Limit identity to execution controls; build/logging/app env vars must never leak into keys.
_KERNEL_PREFIXES = (
    "ALL_MASKS_", "AUTO_PAD", "AUX_", "BW_", "BWD_", "DEEP_MSA_", "EXTERNAL_TAPE",
    "EXTRA_", "EXTRAMSA_", "FORCE_BF16", "FORK_", "FP8_", "GPU_THREEFRY", "L2_",
    "METAL_", "MONOMER_", "MR_", "MSA_", "NATIVE_", "OPM_", "PAD16", "PDL",
    "REMAT", "SA_", "SM_", "SM8", "SM9", "SM1", "STAGE1_", "STATIC_EMBED_", "T2Z", "T64_",
    "TA_", "TAPE_", "THREEFRY_", "TM_", "TMPL", "TPU_", "W5_", "W7_", "W8_",
)


def _kernel_flags() -> dict[str, Any]:
    flags: dict[str, Any] = {
        "AFM_PRECISION": backends.configured_precision(),
        "AFM_DISABLE": env.is_disabled(),
        "AFM_FAST_KERNELS": cuda_env.fast_kernels_enabled(),
        "AFM_CMDBUF": env.cmdbuf_enabled(),
        "AFM_FP8": env.fp8_opt_in_enabled(),
        "AFM_SM_TF32": env.sm_tf32_opt_in_enabled(),
    }
    aliases: dict[str, list[str]] = {}
    for name in os.environ:
        key = env.canonical_name(name)
        if key.startswith("AFM_") and key not in flags and key[4:].startswith(_KERNEL_PREFIXES):
            aliases.setdefault(key, []).append(name)
    for key, names in aliases.items():
        ordered = sorted(names, key=lambda n: (not n.startswith("TC2_"), n))
        read = env.get_env_str if key.startswith(("AFM_METAL_", "AFM_TPU_")) else env.get_env_raw
        value = read(key, ordered)
        if value is not None:
            flags[key] = value
    return flags


def _compiler_settings() -> dict[str, Any]:
    # Hash compiler/cache env variables so machine-local paths never serialize verbatim.
    settings: dict[str, Any] = {}
    for name in ("XLA_FLAGS", "LIBTPU_INIT_ARGS", "JAX_COMPILATION_CACHE_DIR"):
        value = os.environ.get(name)
        if value:
            settings[name + "_sha256"] = hashlib.sha256(value.encode()).hexdigest()
    jax_mod = sys.modules.get("jax")
    try:
        config = getattr(jax_mod, "config", None) if jax_mod is not None else None
    except Exception:
        config = None
    for key in (
        "jax_enable_x64",
        "jax_default_matmul_precision",
        "jax_default_prng_impl",
        "jax_threefry_partitionable",
        "jax_enable_compilation_cache",
    ):
        try:
            value = getattr(config, key, os.environ.get(key.upper()))
        except Exception:
            value = os.environ.get(key.upper())
        if value is not None:
            settings[key] = str(value)
    return settings


def runtime_fingerprint(runtime: Af2Runtime | None = None) -> dict[str, Any]:
    """Return JSON-safe engine identity plus its SHA-256 without compiling or registering DSOs."""
    if runtime is None:
        runtime = create_runtime()
    hw = runtime.backend.describe_hardware() if runtime.backend is not None else {}
    caps = hw.get("capabilities", {})
    arch = hw.get("sku") or hw.get("chip") or hw.get("device") or platform.machine()
    pair = None
    driver_runtime = None
    if runtime.backend_name == "cuda":
        from ariax_formers.jax import trunk_ops
        from ariax_formers.jax.build import ARCH_IDS

        arch = next((tag for tag, code in ARCH_IDS.items() if code == caps.get("arch_id")), arch)
        device = trunk_ops._target_cuda_device()
        driver_runtime = getattr(getattr(device, "client", None), "platform_version", None)
        pair = _dso_pair(arch, device)
    lowercache = hw.get("lowercache")
    data: dict[str, Any] = {
        "engine_version": __version__,
        "api_version": API_VERSION,
        "core_api_version": CORE_API_VERSION,
        "backend": runtime.backend_name,
        "precision": runtime.precision,
        "arch": arch,
        "core_sha256": _wheel.file_sha256(pair[0]) if pair else None,
        "jax_ffi_sha256": _wheel.file_sha256(pair[1]) if pair else None,
        "capabilities": caps,
        "hardware": {
            k: hw[k]
            for k in (
                "supported_precisions",
                "device_kind",
                "chip_version",
                "libtpu_version",
                "hbm_policy",
                "vmem_policy",
                "caps",
                "caps_v2",
                "macos_version",
                "metaljax_version",
                "plugin_dylib_sha256",
            )
            if k in hw
        },
        "driver_runtime": driver_runtime,
        "metal_lowercache": lowercache.get("active") if isinstance(lowercache, Mapping) else None,
        "flags": _kernel_flags(),
        "compiler": _compiler_settings(),
        "tpu_policy": runtime.policy._asdict() if runtime.policy is not None else None,
    }
    for dist in ("jax", "jaxlib"):
        try:
            data[dist + "_version"] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            data[dist + "_version"] = None
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**data, "sha256": hashlib.sha256(encoded).hexdigest()}


__all__ = [
    "API_VERSION",
    "CORE_API_VERSION",
    "Af2ModelBindings",
    "Af2Runtime",
    "af2_model_bindings",
    "create_runtime",
    "current_trace_slabs",
    "device_ordinal",
    "extra_mask_proof",
    "is_valid_extra_mask_proof",
    "metal_ops",
    "metal_requested",
    "pack_evo_stack_keys",
    "prepare_host_slabs",
    "prepare_pair_step_host_slabs",
    "runtime_fingerprint",
    "set_af2_model_bindings",
    "slab_trace_scope",
    "tpu_ops",
    "tpu_requested",
    "valid_extra_mask_proof",
    "validate_extra_mask_proof",
    *_MODULES,
]
