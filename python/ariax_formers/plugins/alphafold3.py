# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Zero-patch JAX/Haiku plugin for ``google-deepmind/alphafold3`` Pairformer & MsaModule.

Follows the exact fail-open discipline of ``_af2_common.py`` and routes:
  1. Optional non-CUDA backend hooks (Metal / TPU) when ``backend.get_af3_ops()``
     is available — evaluated lazily on first call, never at import/patch time.
  2. C-ABI v2.1 ``afm_pf_*`` CUDA JAX FFI bridge on NVIDIA CUDA GPUs.
  3. Clean stock upstream fallback on CPU or when a backend declines.
"""
from __future__ import annotations

import functools
import logging
import threading
from typing import Any, Callable, Mapping

from ariax_formers.core import backends as afm_backends, contract as afm_contract, env as afm_env
from ariax_formers.core.env import native_trunk_enabled
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import PatchResult, UpstreamPlugin, register_plugin
from ariax_formers.plugins._af2_common import (
    _fail_open,
    _is_bfloat16,
    _is_hk_module_class,
    _is_haiku_running_init,
    _wrap_hk_module_method,
    safe_import_module,
)

logger = logging.getLogger("ariax_formers.plugins.af3")

_AF3_REENTRANCY_LOCAL = threading.local()


def _af3_reentrancy_set() -> set[Any]:
    s = getattr(_AF3_REENTRANCY_LOCAL, "active", None)
    if s is None:
        s = set()
        _AF3_REENTRANCY_LOCAL.active = s
    return s


_AF3_PAIRFORMER_CONTRACT = afm_contract.CallContract(
    name="af3.pairformer",
    accepted_params={
        "s_in": ("s_in", "single", "single_activations", "s", "acts"),
        "z_in": ("z_in", "pair", "pair_activations", "z"),
        "seq_mask": ("seq_mask", "single_mask", "s_mask"),
        "pair_mask": ("pair_mask", "z_mask", "mask"),
        "is_training": ("is_training",),
        "is_inference": ("is_inference",),
    },
    noop_params={
        "_afm_blocks": afm_contract.any_value,
        "_afm_cfg": afm_contract.any_value,
        "weights": afm_contract.any_value,
        "params": afm_contract.any_value,
        "use_ffi": afm_contract.any_value,
    },
    allow_unknown_kwargs=False,
    max_positional=6,
)
_AF3_MSA_CONTRACT = afm_contract.CallContract(
    name="af3.msa_module",
    accepted_params={
        "m_in": ("m_in", "msa", "msa_activations", "m", "acts"),
        "z_in": ("z_in", "pair", "pair_activations", "z"),
        "msa_mask": ("msa_mask",),
        "seq_mask": ("seq_mask", "single_mask", "s_mask"),
        "pair_mask": ("pair_mask", "z_mask", "mask"),
        "seq_weights": ("seq_weights",),
        "is_training": ("is_training",),
        "is_inference": ("is_inference",),
    },
    noop_params={
        "_afm_blocks": afm_contract.any_value,
        "_afm_cfg": afm_contract.any_value,
        "weights": afm_contract.any_value,
        "params": afm_contract.any_value,
        "use_ffi": afm_contract.any_value,
    },
    allow_unknown_kwargs=False,
    max_positional=8,
)
_AF3_DIFF_CONTRACT = afm_contract.CallContract(
    name="af3.diffusion_transformer",
    accepted_params={
        "a_in": ("a_in", "a", "single", "single_activations", "acts", "tokens"),
        "s_cond": ("s_cond", "s", "single_cond", "cond", "c"),
        "z_in": ("z_in", "z", "pair", "pair_activations", "pair_cond"),
        "pair_bias_in": ("pair_bias_in", "pair_bias", "bias"),
        "seq_mask": ("seq_mask", "single_mask", "s_mask"),
        "pair_mask": ("pair_mask", "z_mask", "mask"),
        "is_training": ("is_training",),
        "is_inference": ("is_inference",),
    },
    noop_params={
        "_afm_blocks": afm_contract.any_value,
        "_afm_cfg": afm_contract.any_value,
        "weights": afm_contract.any_value,
        "params": afm_contract.any_value,
        "use_ffi": afm_contract.any_value,
    },
    allow_unknown_kwargs=False,
    max_positional=8,
)
_AF3_CONTRACTS: dict[str, afm_contract.CallContract] = {
    "PairformerStack": _AF3_PAIRFORMER_CONTRACT,
    "PairformerIteration": _AF3_PAIRFORMER_CONTRACT,
    "MsaModule": _AF3_MSA_CONTRACT,
    "DiffusionTransformer": _AF3_DIFF_CONTRACT,
}


def _bind_af3_call(
    cname: str,
    orig_fn: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any], bool] | None:
    """Strictly bind AF3 call args/kwargs; return normalized ``(pos2, norm_kw, is_training)`` or ``None``."""
    contract = _AF3_CONTRACTS.get(cname)
    if contract is None:
        return None
    bound = afm_contract.bind_strict(orig_fn, inst, args, kwargs, contract=contract)
    if bound is None:
        return None
    is_training = afm_contract.static_bool_or_none(bound.values.get("is_training", False))
    if is_training is None:
        return None
    is_inference_val = bound.values.get("is_inference", False)
    if "is_inference" in bound.values and is_inference_val is not None:
        is_inf = afm_contract.static_bool_or_none(is_inference_val)
        if is_inf is None:
            return None
    else:
        is_inf = False

    norm_kw: dict[str, Any] = dict(bound.noop_values)
    if "is_training" in bound.explicit_names:
        norm_kw["is_training"] = is_training
    if "is_inference" in bound.explicit_names:
        norm_kw["is_inference"] = is_inf
    for opt_key in ("seq_mask", "pair_mask", "msa_mask", "seq_weights", "pair_bias_in"):
        if opt_key in bound.values and bound.values[opt_key] is not None:
            norm_kw[opt_key] = bound.values[opt_key]
    if cname == "DiffusionTransformer" and bound.values.get("z_in") is not None:
        norm_kw["z_in"] = bound.values["z_in"]

    if cname in ("PairformerStack", "PairformerIteration"):
        if "z_in" not in bound.values:
            return None
        return (bound.values.get("s_in"), bound.values.get("z_in")), norm_kw, is_training
    if cname == "MsaModule":
        if "m_in" not in bound.values or "z_in" not in bound.values:
            return None
        return (bound.values.get("m_in"), bound.values.get("z_in")), norm_kw, is_training
    if cname == "DiffusionTransformer":
        if "a_in" not in bound.values or "s_cond" not in bound.values:
            return None
        return (bound.values.get("a_in"), bound.values.get("s_cond")), norm_kw, is_training
    return None

AFM_PF_API_VERSION = 1
AFM_PF_MODEL_AF3 = 1

AFM_PF_FLAG_TRANS_SWIGLU = 1 << 2
AFM_PF_FLAG_SINGLE_APB = 1 << 3
AFM_PF_FLAG_SINGLE_ADALN = 1 << 4
AFM_PF_FLAG_SINGLE_PRECOMPUTED_BIAS = 1 << 5
AFM_PF_FLAG_TRIMUL_IN_SWAP_AB = 1 << 6
AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7
AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN = 1 << 8
AFM_PF_FLAG_SINGLE_Q_BIAS = 1 << 9
AFM_PF_FLAG_MSA_OPM_AFTER_PWA = 1 << 20

AFM_PF_FFI_TARGETS: tuple[str, ...] = (
    "afm_pf_pairformer_fwd",
    "afm_pf_msa_module_fwd",
    "afm_pf_diff_transformer_fwd",
    "afm_pf_pairformer_bwd",
)


def ensure_af3_packed_slab(
    cname: str,
    inst: Any,
    *args: Any,
    use_native: bool | None = None,
    **kwargs: Any,
) -> Any:
    """Populate and cache ``inst._afm_packed_slab`` when extractable weights are present."""
    from ariax_formers.jax.pairformer_ops import build_af3_packed_slab

    return build_af3_packed_slab(cname, inst, args, kwargs, use_native=use_native)


def _lazy_af3_ffi_backend(cname: str, inst: Any, *args: Any, **kwargs: Any) -> Any:
    """Lazy binding to ``ariax_formers.jax.pairformer_ops.af3_ffi_backend``."""
    global _AF3_FFI_BACKEND, _AF3_FFI_REGISTERED
    if not afm_backends.resolved_backend_allows_cuda():
        return None
    from ariax_formers.jax.pairformer_ops import (
        af3_ffi_backend,
        ensure_pairformer_ffi_registered,
    )

    if not _AF3_FFI_REGISTERED:
        try:
            if ensure_pairformer_ffi_registered():
                _AF3_FFI_REGISTERED = True
        except Exception as exc:
            logger.debug("ensure_pairformer_ffi_registered skipped (fallback active): %s", exc)
    _AF3_FFI_BACKEND = af3_ffi_backend
    return af3_ffi_backend(cname, inst, *args, **kwargs)


_AF3_FFI_BACKEND: Callable[..., Any] | None = _lazy_af3_ffi_backend
_AF3_FFI_EXPLICIT = False
_AF3_FFI_REGISTERED = False


def build_af3_pairformer_config(
    *,
    seq_len: int,
    n_blocks: int = 48,
    c_z: int = 128,
    c_s: int = 384,
    h_tri: int = 4,
    d_tri: int = 32,
    h_s: int = 16,
    d_s: int = 24,
    pair_trans_hidden: int = 512,
    single_trans_hidden: int = 1536,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e9,
    n_msa: int = 0,
    c_m: int = 0,
    c_opm: int = 0,
    h_msa: int = 8,
    d_msa: int = 32,
    msa_trans_hidden: int = 0,
    save_for_bwd: bool = False,
) -> dict[str, Any]:
    """Build an ``AfmPfConfig``-compatible descriptor dictionary for AF3 C-ABI v2.1."""
    op_flags = (
        AFM_PF_FLAG_TRANS_SWIGLU
        | AFM_PF_FLAG_SINGLE_APB
        | AFM_PF_FLAG_SINGLE_Q_BIAS
        | AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN
    )
    return {
        "abi_version": AFM_PF_API_VERSION,
        "model_kind": AFM_PF_MODEL_AF3,
        "op_flags": int(op_flags),
        "L": int(seq_len),
        "N_msa": int(n_msa),
        "N_blocks": int(n_blocks),
        "C_z": int(c_z),
        "C_z_mid": int(c_z),
        "C_s": int(c_s),
        "C_m": int(c_m),
        "C_cond": 0,
        "C_opm": int(c_opm),
        "H_tri": int(h_tri),
        "D_tri": int(d_tri),
        "H_s": int(h_s),
        "D_s": int(d_s),
        "H_msa": int(h_msa),
        "D_msa": int(d_msa),
        "pair_trans_hidden": int(pair_trans_hidden),
        "single_trans_hidden": int(single_trans_hidden),
        "msa_trans_hidden": int(msa_trans_hidden),
        "norm_has_offset": False,
        "eps_norm": float(eps_norm),
        "attn_mask_bias": float(attn_mask_bias),
        "opm_eps": 1e-3,
        "save_for_bwd": bool(save_for_bwd),
    }


def _ensure_af3_ffi_backend() -> Callable[..., Any] | None:
    """Bind ``_AF3_FFI_BACKEND`` to ``pairformer_ops.af3_ffi_backend`` and attempt FFI registration.

    Strictly gated on CUDA selection so pinned/active non-CUDA backends (Metal/TPU)
    never register or load the CUDA FFI bridge.
    """
    global _AF3_FFI_BACKEND, _AF3_FFI_REGISTERED
    if _AF3_FFI_EXPLICIT:
        return _AF3_FFI_BACKEND if afm_backends.resolved_backend_allows_cuda() else None
    if not afm_backends.resolved_backend_allows_cuda():
        return None
    try:
        from ariax_formers.jax.pairformer_ops import (
            af3_ffi_backend,
            ensure_pairformer_ffi_registered,
        )
    except Exception as exc:
        logger.debug("Unable to import ariax_formers.jax.pairformer_ops: %s", exc)
        return _AF3_FFI_BACKEND
    if _AF3_FFI_BACKEND is None or _AF3_FFI_BACKEND is _lazy_af3_ffi_backend:
        _AF3_FFI_BACKEND = af3_ffi_backend
    if not _AF3_FFI_REGISTERED:
        try:
            if ensure_pairformer_ffi_registered():
                _AF3_FFI_REGISTERED = True
        except Exception as exc:
            logger.debug("ensure_pairformer_ffi_registered skipped (fallback active): %s", exc)
    return _AF3_FFI_BACKEND


def set_af3_ffi_backend(backend: Callable[..., Any] | None) -> None:
    """Inject or clear an ``afm_pf_*`` JAX FFI backend (used by tests and Phase 3B)."""
    global _AF3_FFI_BACKEND, _AF3_FFI_EXPLICIT
    _AF3_FFI_BACKEND = backend
    _AF3_FFI_EXPLICIT = True


def register_af3_ffi_targets(
    *, ffi_capsules: dict[str, Any] | None = None, platform: str = "gpu"
) -> tuple[str, ...]:
    """Register available ``afm_pf_*`` FFI targets with ``jax.ffi.register_ffi_target``."""
    global _AF3_FFI_REGISTERED
    if not ffi_capsules:
        return ()
    try:
        import jax.ffi  # type: ignore
    except Exception:
        return ()
    registered: list[str] = []
    for target in AFM_PF_FFI_TARGETS:
        capsule = ffi_capsules.get(target)
        if capsule is None:
            continue
        jax.ffi.register_ffi_target(target, capsule, platform=platform)
        registered.append(target)
    if registered:
        _AF3_FFI_REGISTERED = True
    return tuple(registered)


def _explicit_api_opted_out(target: Any | None = None) -> bool:
    """Return True when ``alphafold3`` or *target*'s package sets ``__ariax_formers_explicit_api__``."""
    if afm_env.package_uses_explicit_api("alphafold3"):
        return True
    if target is not None:
        cls = target if isinstance(target, type) else type(target)
        cls_mod = getattr(cls, "__module__", "") or ""
        if cls_mod and afm_env.package_uses_explicit_api(cls_mod):
            return True
    return False


def _explicit_af3_backend_allowed() -> bool:
    """Return True when an explicitly injected AF3 backend may run.

    Honors ``AFM_DISABLE=1`` and explicit ``AFM_BACKEND=metal|tpu|cpu`` pinning so
    CUDA FFI mocks never bypass a pinned non-CUDA backend, while preserving
    CPU unit tests that explicitly inject a backend under ``auto`` or ``cuda``.
    """
    if not _AF3_FFI_EXPLICIT or _AF3_FFI_BACKEND is None:
        return False
    if afm_env.is_disabled():
        return False
    raw_backend = (afm_env.get_env_str("AFM_BACKEND", default="") or "").strip().lower()
    if raw_backend in ("metal", "tpu", "cpu"):
        return False
    return afm_backends.configured_backend() not in ("metal", "tpu")


def _af3_eligible_call(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    if not native_trunk_enabled():
        return False
    if not (_explicit_af3_backend_allowed() or afm_backends.resolved_backend_allows_cuda()):
        return False
    if _is_haiku_running_init():
        return False
    is_tr = afm_contract.static_bool_or_none(kwargs.get("is_training", False))
    if is_tr is None or is_tr:
        return False
    if _AF3_FFI_BACKEND is None:
        return False
    # Expect bfloat16 activations when dispatching native CUDA FFI.
    for x in args[:2]:
        if x is not None and not _is_bfloat16(x):
            return False
    return True


def _dispatch_af3_alt_backend_ops(
    plugin_name: str,
    cname: str,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    strict: bool,
) -> tuple[bool, Any]:
    """Consult optional non-CUDA (TPU/Metal) ``backend.get_af3_ops()`` lazily.

    Returns ``(handled, output)``. Falls open cleanly when absent or declining.
    """
    if _explicit_af3_backend_allowed():
        return False, None
    alt_backend, af3_ops = afm_backends.get_af3_backend_ops()
    if alt_backend is None or not af3_ops:
        return False, None
    ok_prec, prec_reason = afm_backends.backend_supports_precision(alt_backend)
    if not ok_prec:
        if strict:
            afm_backends.validate_backend_precision(alt_backend, strict=True)
        _fail_open(plugin_name, f"{cname} {prec_reason}", strict=False)
        return False, None
    fn: Callable[..., Any] | None = None
    if callable(af3_ops):
        fn = af3_ops
    elif isinstance(af3_ops, Mapping):
        cand = af3_ops.get(cname) or af3_ops.get("dispatch")
        if callable(cand):
            fn = cand
    if fn is None:
        return False, None
    bname = afm_backends.backend_name(alt_backend)
    try:
        out = fn(cname, inst, *args, **kwargs)
    except Exception as exc:
        _fail_open(plugin_name, f"{cname} {bname} op error: {exc}", strict=strict, exc=exc)
        return False, None
    if out is None:
        return False, None
    det = afm_backends.backend_details(alt_backend) or cname
    afm_backends.emit_startup_banner(bname, det)
    afm_backends.emit_activation_banner(plugin_name, bname, det)
    afm_contract.record_dispatch(plugin_name, cname, bname)
    return True, out


class AlphaFold3Plugin(UpstreamPlugin):
    name = "alphafold3"
    trigger_modules = (
        "alphafold3.model.network.modules",
        "alphafold3.model.network.evoformer",
        "alphafold3.model.network.diffusion_transformer",
    )

    def __init__(self) -> None:
        super().__init__()
        self._saved_calls: list[tuple[type[Any], str, Any]] = []

    def patch(self, *, strict: bool = False) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        if _explicit_api_opted_out():
            return PatchResult(self.name, active=False, reason="explicit_api")
        if self._active:
            return PatchResult(
                self.name,
                active=True,
                reason="already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        if afm_backends.resolved_backend_allows_cuda():
            _ensure_af3_ffi_backend()

        candidates = (
            ("alphafold3.model.network.evoformer", "PairformerStack"),
            ("alphafold3.model.network.evoformer", "PairformerIteration"),
            ("alphafold3.model.network.evoformer", "MsaModule"),
            ("alphafold3.model.network.evoformer", "DiffusionTransformer"),
            ("alphafold3.model.network.modules", "PairformerStack"),
            ("alphafold3.model.network.modules", "PairformerIteration"),
            ("alphafold3.model.network.modules", "MsaModule"),
            ("alphafold3.model.network.modules", "DiffusionTransformer"),
            ("alphafold3.model.network.diffusion_transformer", "DiffusionTransformer"),
            ("alphafold3.model.network.msa_module", "MsaModule"),
        )
        patched: list[str] = []
        saw_explicit_api = False
        seen_cls: set[type[Any]] = set()
        with PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in candidates:
                mod = safe_import_module(mod_name)
                if mod is None:
                    continue
                cls = getattr(mod, cls_name, None)
                if not isinstance(cls, type) or cls in seen_cls or not hasattr(cls, "__call__"):
                    continue
                if _explicit_api_opted_out(cls):
                    saw_explicit_api = True
                    continue
                seen_cls.add(cls)
                sym = f"{mod_name}.{cls_name}.__call__"

                def _make_wrapper(orig_fn: Any, cname: str, target_cls: type[Any]) -> Any:
                    guard_id = (self.name, id(target_cls), "__call__")
                    raw_orig = getattr(orig_fn, "__wrapped__", orig_fn) if callable(orig_fn) else orig_fn

                    @functools.wraps(orig_fn)
                    def _wrapped_call(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        if (
                            not native_trunk_enabled()
                            or _explicit_api_opted_out(inst)
                            or _is_haiku_running_init()
                        ):
                            return orig_fn(inst, *args, **kwargs)
                        active = _af3_reentrancy_set()
                        if guard_id in active:
                            return orig_fn(inst, *args, **kwargs)
                        active.add(guard_id)
                        try:
                            bound = _bind_af3_call(cname, raw_orig, inst, args, kwargs)
                            if bound is None:
                                # Static/traced is_training/is_inference or unsupported signature/kwarg -> fail open cleanly.
                                is_tr_raw = afm_contract.static_bool_or_none(kwargs.get("is_training", False))
                                if is_tr_raw is None:
                                    afm_contract.record_decline(self.name, cname, "traced_is_training")
                                elif "is_inference" in kwargs and kwargs.get("is_inference") is not None:
                                    if afm_contract.static_bool_or_none(kwargs.get("is_inference")) is None:
                                        afm_contract.record_decline(self.name, cname, "traced_is_inference")
                                return orig_fn(inst, *args, **kwargs)
                            norm_args, norm_kw, is_training = bound
                            if is_training:
                                return orig_fn(inst, *args, **kwargs)
                            handled, alt_out = _dispatch_af3_alt_backend_ops(
                                self.name, cname, inst, norm_args, norm_kw, strict=strict
                            )
                            if handled:
                                return alt_out
                            use_explicit = _explicit_af3_backend_allowed()
                            if not use_explicit and not afm_backends.resolved_backend_allows_cuda():
                                return orig_fn(inst, *args, **kwargs)
                            if not _af3_eligible_call(norm_args, norm_kw):
                                return orig_fn(inst, *args, **kwargs)
                            backend = _AF3_FFI_BACKEND if use_explicit else _ensure_af3_ffi_backend()
                            if backend is None:
                                return orig_fn(inst, *args, **kwargs)
                            try:
                                if not _AF3_FFI_EXPLICIT:
                                    try:
                                        ensure_af3_packed_slab(cname, inst, *norm_args, **norm_kw)
                                    except Exception as pack_exc:
                                        logger.debug("ensure_af3_packed_slab skipped: %s", pack_exc)
                                out = backend(cname, inst, *norm_args, **norm_kw)
                                if out is not None:
                                    afm_backends.emit_startup_banner("cuda", cname)
                                    afm_backends.emit_activation_banner(self.name, "cuda", cname)
                                    afm_contract.record_dispatch(self.name, cname, "cuda")
                                    return out
                            except Exception as exc:
                                _fail_open(self.name, f"{cname} ffi error: {exc}", strict=strict, exc=exc)
                            return orig_fn(inst, *args, **kwargs)
                        finally:
                            active.discard(guard_id)

                    if _is_hk_module_class(target_cls):
                        return _wrap_hk_module_method(target_cls, "__call__", _wrapped_call)
                    return _wrapped_call

                orig_call = cls.__call__
                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "__call__",
                    lambda raw, _cn=cls_name, _tc=cls: _make_wrapper(raw, _cn, _tc),
                    owner_plugin=self.name,
                    allow_same_owner=False,
                )
                self._saved_calls.append((cls, "__call__", orig_call))
                self._patched_symbols.append(sym)
                patched.append(sym)

        if not patched:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            msg = "alphafold3_not_installed"
            if strict:
                raise RuntimeError(f"AlphaFold3 plugin unavailable: {msg}")
            return PatchResult(self.name, active=False, reason=msg)
        self._active = True
        return PatchResult(self.name, active=True, reason="patched", patched_symbols=tuple(patched))

    def unpatch(self) -> PatchResult:
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._saved_calls.clear()
        self._patched_symbols.clear()
        self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(AlphaFold3Plugin())


def patch_alphafold3(*, strict: bool = False) -> PatchResult:
    return PLUGIN.patch(strict=strict)


def unpatch_alphafold3() -> PatchResult:
    return PLUGIN.unpatch()
