# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Unified lazy multi-backend auto-router and protocol for ``ariax-formers``.

Design invariants:
  1. Pure standard-library at module import time: ZERO ``import jax``, ZERO
     ``import torch``, ZERO ``import numpy``, and ZERO accelerator probes.
  2. Clean 4-environment-variable user configuration surface:
       - ``AFM_BACKEND=auto|cuda|metal|tpu|cpu`` (default ``auto``)
       - ``AFM_PRECISION=exact|fast|big`` (default ``exact``)
       - ``AFM_DISABLE=1`` (instant kill switch for all hooks/patches)
       - ``AFM_VERBOSE=1`` (one-line activation banner, once per ``(tool, backend)``)
  3. Supports both:
       - Coarse full-trunk backends (CUDA, Metal): 4-stage ``evo_trunk``,
         ``template_stack``, ``structure_module``, ``extra_msa``.
       - Fine sublayer/op backends (TPU Pallas Mosaic, Metal per-op fallback):
         ``TriangleMultiplication``, ``TriangleAttention``, ``Transition``,
         ``OuterProductMean``, ``InvariantPointAttention``, selective ``remat``.
  4. Always fail-open by default: missing optional backend modules (such as
     ``ariax_formers.metal.backend`` or ``ariax_formers.tpu.backend``) return
     ``None`` gracefully without crashing.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import platform
import sys
import threading
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from ariax_formers.core import env as afm_env

VALID_BACKENDS: tuple[str, ...] = ("auto", "cuda", "metal", "tpu", "cpu")
VALID_PRECISIONS: tuple[str, ...] = ("exact", "fast", "big")

CUDA_ONLY_PLUGINS: frozenset[str] = frozenset(
    {
        "boltz2",
        "boltzgen",
        "protenix",
        "openfold3",
        "opendde",
        "esmc",
        "esmfold2",
        "hf_esmfold",
        "mpnn",
        "ipa_models",
        "sparse_models",
        "rf3_rfd3",
        "rfd4_proteina",
        "mol1",
        "promera2",
        "bioemu2",
        "chai1_eager",
    }
)

# All 17 PyTorch plugins route through convert(), ipa_ops, sparse_edge_ops,
# mpnn, or native MPS primitives (22/22 total plugin parity on Metal).
MPS_CAPABLE_PLUGINS: frozenset[str] = frozenset(
    {
        "boltz2",
        "boltzgen",
        "protenix",
        "openfold3",
        "opendde",
        "esmfold2",
        "hf_esmfold",
        "esmc",
        "mpnn",
        "ipa_models",
        "sparse_models",
        "bioemu2",
        "mol1",
        "promera2",
        "rf3_rfd3",
        "rfd4_proteina",
        "chai1_eager",
    }
)

DEFAULT_SUPPORTED_PRECISIONS: dict[str, tuple[str, ...]] = {
    "cuda": ("exact", "fast", "big"),
    "metal": ("exact", "fast"),
    "tpu": ("exact",),
}

CANONICAL_TOOLS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    # (display_name, probe_modules, ecosystem_kind)
    ("colabfold", ("colabfold",), "af2_jax"),
    ("colabdesign", ("colabdesign",), "af2_jax"),
    ("alphafold", ("alphafold",), "af2_jax"),
    ("alphafold3", ("alphafold3",), "af3_jax"),
    ("bindcraft", ("bindcraft",), "af2_jax"),
    ("boltz", ("boltz",), "torch_pf"),
    ("boltzgen", ("boltzgen",), "torch_pf"),
    ("protenix", ("protenix",), "torch_pf"),
    ("openfold3", ("openfold3",), "torch_pf"),
    ("esm", ("esm",), "torch_plm"),
    ("esmfold2", ("esmfold2", "transformers.models.esmfold2.modeling_esmfold2", "transformers.models.esmfold2.modeling_esmfold2_common"), "torch_pf"),
    ("opendde", ("opendde",), "torch_pf"),
)

_BACKEND_DISPLAY: dict[str, str] = {
    "cuda": "CUDA",
    "metal": "Metal",
    "tpu": "TPU",
    "cpu": "CPU",
    "disabled": "Disabled",
}

_BANNER_LOCK = threading.Lock()
_EMITTED_BANNERS: set[tuple[str, str]] = set()
_STARTUP_BANNER_EMITTED: bool = False

_LOADER_LOCK = threading.Lock()
_CUDA_BACKEND_FACTORY: Callable[[], Any] | None = None
_METAL_BACKEND_CACHE: tuple[bool, Any] = (False, None)
_TPU_BACKEND_CACHE: tuple[bool, Any] = (False, None)


# ---------------------------------------------------------------------------
# 4-env-var user config surface
# ---------------------------------------------------------------------------


def validate_backend_name(name: str, *, strict: bool = False) -> str:
    """Normalize and validate ``AFM_BACKEND`` value (``auto|cuda|metal|tpu|cpu``)."""
    norm = str(name or "").strip().lower()
    if not norm:
        return "auto"
    if norm in VALID_BACKENDS:
        return norm
    if strict:
        raise ValueError(
            f"Unsupported AFM_BACKEND={name!r}; expected one of {', '.join(VALID_BACKENDS)}."
        )
    return "auto"


def validate_precision_name(name: str, *, strict: bool = False) -> str:
    """Normalize and validate ``AFM_PRECISION`` value (``exact|fast|big``)."""
    norm = str(name or "").strip().lower()
    if not norm:
        return "exact"
    if norm in VALID_PRECISIONS:
        return norm
    if strict:
        raise ValueError(
            f"Unsupported AFM_PRECISION={name!r}; expected one of {', '.join(VALID_PRECISIONS)}."
        )
    return "exact"


def configured_backend() -> str:
    """Return validated ``AFM_BACKEND`` (default ``'auto'``)."""
    raw = afm_env.get_env_str("AFM_BACKEND", default="auto") or "auto"
    return validate_backend_name(raw, strict=False)


def configured_precision() -> str:
    """Return validated ``AFM_PRECISION`` (default ``'exact'``)."""
    raw = afm_env.get_env_str("AFM_PRECISION", default="exact") or "exact"
    return validate_precision_name(raw, strict=False)


def verbose_enabled() -> bool:
    """Return True when ``AFM_VERBOSE=1`` is set."""
    return afm_env.get_env_bool("AFM_VERBOSE", default=False)


def verify_enabled() -> bool:
    """Return True when ``AFM_VERIFY=1`` enables runtime output-structure checks."""
    return afm_env.verify_enabled()


def force_override_enabled() -> bool:
    """Return True when ``AFM_FORCE_OVERRIDE=1`` overrides host-native yield checks."""
    return afm_env.force_override_enabled()


def host_native_accel_detected(tool: str, backend: str) -> tuple[bool, str]:
    """Check whether *tool* opts out via ``__ariax_formers_explicit_api__ = 1``.

    Honors ``AFM_FORCE_OVERRIDE=1`` by returning ``(False, "force_override")``.
    Inspects ``sys.modules`` lazily without importing downstream packages.
    """
    if force_override_enabled():
        return False, "force_override"
    norm_tool = str(tool or "").strip().lower()
    host_pkg = {"bindcraft2": "bindcraft", "bindcraft": "bindcraft"}.get(norm_tool, norm_tool)
    if host_pkg and afm_env.package_uses_explicit_api(host_pkg):
        return True, "explicit_api"
    norm_backend = str(backend or "").strip().lower()
    if (
        norm_tool == "colabdesign"
        and norm_backend in ("metal", "tpu")
        and afm_env.package_uses_explicit_api("functions")
    ):
        return True, "explicit_api"
    return False, "none"


def startup_banner_enabled(*, stream: Any = None) -> bool:
    """Return True when the once-per-process startup banner should be emitted.

    Enabled by default on both TTY and non-TTY stderr streams (ANSI color is
    still TTY-only) so batch and GPU job logs confirm the active accelerator
    once per process without ANSI escape noise. Suppressed by ``AFM_DISABLE=1``,
    ``AFM_NO_BANNER=1``, ``AFM_QUIET=1``, ``AFM_BANNER=0``, or non-zero
    distributed rank (``LOCAL_RANK`` / ``RANK``).
    """
    _ = stream
    if afm_env.is_disabled():
        return False
    if afm_env.get_env_bool("AFM_NO_BANNER", default=False):
        return False
    if afm_env.get_env_bool("AFM_QUIET", default=False):
        return False
    for rank_var in ("LOCAL_RANK", "RANK"):
        rank_val = afm_env.get_env_raw(rank_var, default="")
        if rank_val and rank_val.strip() != "0":
            return False
    raw_banner = afm_env.get_env_raw("AFM_BANNER", default=None)
    if raw_banner is not None and raw_banner.strip() != "":
        return afm_env.get_env_bool("AFM_BANNER", default=False)
    return True


def _stream_supports_utf8(stream: Any) -> bool:
    enc = getattr(stream, "encoding", None)
    if not enc:
        return True
    return "utf" in str(enc).lower()


def _stream_supports_color(stream: Any) -> bool:
    if afm_env.get_env_raw("NO_COLOR", default=""):
        return False
    term = afm_env.get_env_raw("TERM", default="").strip().lower()
    if term == "dumb":
        return False
    isatty = getattr(stream, "isatty", None)
    try:
        return bool(callable(isatty) and isatty())
    except Exception:
        return False


def format_startup_banner(
    backend: str,
    details: str = "",
    *,
    color: bool = False,
    ascii_only: bool = False,
) -> str:
    """Format the compact once-per-run startup banner (with ASCII fallback)."""
    try:
        from ariax_formers import __version__ as pkg_version
    except Exception:
        pkg_version = "unknown"
    label = _display_backend_name(backend)
    det = str(details or "").strip()
    prec = configured_precision()
    hw_part = f"{label} ({det})" if det else label
    if ascii_only:
        line = f"=== ariax-formers {pkg_version} | {hw_part} | {prec} | AFM_NO_BANNER=1 ==="
        if not color:
            return line
        return f"\033[1m{line}\033[0m"
    line1 = "▄▀█ █▀█ █ ▄▀█ ▀▄▀ ▄▄ █▀▀ █▀█ █▀█ █▀▄▀█ █▀▀ █▀█ █▀"
    line2 = "█▀█ █▀▄ █ █▀█ █░█ ░░ █▀░ █▄█ █▀▄ █░▀░█ ██▄ █▀▄ ▄█"
    sub = f"Powered by ariax-formers {pkg_version} · {hw_part} · {prec} · AFM_NO_BANNER=1"
    if not color:
        return f"{line1}\n{line2}\n{sub}"
    c1 = "\033[38;5;45m"
    c2 = "\033[38;5;39m"
    bold = "\033[1m"
    dim = "\033[2m"
    rst = "\033[0m"
    sub_colored = (
        f"{dim}Powered by {rst}{bold}ariax-formers {pkg_version}{rst}"
        f"{dim} · {hw_part} · {prec} · AFM_NO_BANNER=1{rst}"
    )
    return f"{c1}{line1}{rst}\n{c2}{line2}{rst}\n{sub_colored}"


def emit_startup_banner(
    backend: str,
    details: str = "",
    *,
    force: bool = False,
    stream: Any = None,
) -> bool:
    """Emit the startup banner to stderr at most once per process.

    Returns ``True`` if written, ``False`` if opted out or already emitted.
    """
    global _STARTUP_BANNER_EMITTED
    target = sys.stderr if stream is None else stream
    if not force and not startup_banner_enabled(stream=target):
        return False
    with _BANNER_LOCK:
        if _STARTUP_BANNER_EMITTED:
            return False
        _STARTUP_BANNER_EMITTED = True
    use_color = _stream_supports_color(target)
    ascii_only = not _stream_supports_utf8(target)
    banner = format_startup_banner(backend, details, color=use_color, ascii_only=ascii_only)
    try:
        target.write(banner + "\n")
        flush = getattr(target, "flush", None)
        if callable(flush):
            flush()
    except Exception:
        return False
    return True


def format_cuda_device_detail(raw_name: str | None, arch_tag: str = "") -> str:
    """Return a concise CUDA device label for startup banners (e.g. ``RTX PRO 6000, sm_120a``)."""
    arch = str(arch_tag or "").strip()
    if arch and arch.startswith("sm") and "_" not in arch:
        arch = f"sm_{arch[2:]}"
    name = " ".join(str(raw_name or "").strip().split())
    if name:
        for prefix in ("NVIDIA GeForce ", "NVIDIA Tesla ", "NVIDIA "):
            if name.startswith(prefix):
                name = name[len(prefix) :].strip()
                break
        for suffix in (
            " Blackwell Server Edition",
            " Blackwell Workstation Edition",
            " Server Edition",
            " Workstation Edition",
            " Blackwell Generation",
            " Ada Generation",
        ):
            if name.endswith(suffix):
                name = name[: -len(suffix)].strip()
    if name and arch:
        return f"{name}, {arch}"
    return name or arch


def _display_backend_name(name: str) -> str:
    low = str(name or "").strip().lower()
    if low in _BACKEND_DISPLAY:
        return _BACKEND_DISPLAY[low]
    return str(name) if name else "Unknown"


def format_banner_line(tool: str, backend: str, details: str = "") -> str:
    """Format the canonical single-line ``AFM_VERBOSE=1`` activation banner."""
    label = _display_backend_name(backend)
    det = str(details or "").strip()
    if det:
        return f"[ariax-formers] Active: {tool} -> {label} ({det}) | disable with AFM_DISABLE=1"
    return f"[ariax-formers] Active: {tool} -> {label} | disable with AFM_DISABLE=1"


def emit_activation_banner(
    tool: str,
    backend: str,
    details: str = "",
    *,
    force: bool = False,
    stream: Any = None,
) -> bool:
    """Emit the one-line activation banner at most once per ``(tool, backend)``.

    Returns ``True`` if a line was written, ``False`` if suppressed or already emitted.
    """
    if afm_env.is_disabled():
        return False
    if not (force or verbose_enabled()):
        return False
    key = (str(tool or "").strip().lower(), str(backend or "").strip().lower())
    with _BANNER_LOCK:
        if key in _EMITTED_BANNERS:
            return False
        _EMITTED_BANNERS.add(key)
    line = format_banner_line(tool, backend, details)
    target = sys.stderr if stream is None else stream
    try:
        target.write(line + "\n")
        flush = getattr(target, "flush", None)
        if callable(flush):
            flush()
    except Exception:
        return False
    return True


def reset_activation_banners() -> None:
    """Clear deduplicated activation and startup banner state (primarily for tests)."""
    global _STARTUP_BANNER_EMITTED
    with _BANNER_LOCK:
        _EMITTED_BANNERS.clear()
        _STARTUP_BANNER_EMITTED = False


# ---------------------------------------------------------------------------
# Backend protocol & capability inspection helpers
# ---------------------------------------------------------------------------


@runtime_checkable
class Af2BackendProtocol(Protocol):
    """Unified protocol implemented by CUDA, Metal, and TPU AF2 backends."""

    name: str
    backend_name: str
    supports_coarse_trunk: bool
    supports_fine_ops: bool
    supported_precisions: tuple[str, ...]

    def is_available(self) -> bool: ...
    def is_device_supported(self) -> tuple[bool, str]: ...
    def is_native_enabled(self) -> bool: ...
    def is_aux_enabled(self) -> bool: ...
    def is_sm_enabled(self) -> bool: ...
    def arch_id(self) -> int: ...
    def describe_hardware(self) -> dict[str, Any]: ...
    def get_sublayer_ops(self) -> Mapping[str, Any] | None: ...
    def get_af3_ops(self) -> Any | None: ...


class _DisabledAf2Backend:
    """Null backend returned when ``AFM_DISABLE=1`` or an explicit backend is absent."""

    name: str = "disabled"
    backend_name: str = "disabled"
    supports_coarse_trunk: bool = False
    supports_fine_ops: bool = False
    supported_precisions: tuple[str, ...] = ()

    def is_available(self) -> bool:
        return False

    def is_device_supported(self) -> tuple[bool, str]:
        return False, "backend_disabled"

    def is_native_enabled(self) -> bool:
        return False

    def is_aux_enabled(self) -> bool:
        return False

    def is_sm_enabled(self) -> bool:
        return False

    def is_cuda_backend(self) -> bool:
        return False

    def compute_capability(self) -> tuple[int, int]:
        return (0, 0)

    def is_supported_cc(self, cc: tuple[int, int]) -> bool:
        del cc
        return False

    def arch_id(self) -> int:
        return 0

    def device_id(self) -> object:
        return "disabled"

    def device_summary(self) -> str:
        return "disabled"

    def describe_hardware(self) -> dict[str, Any]:
        return {
            "backend": "disabled",
            "available": False,
            "eligible": False,
            "device": "disabled",
            "details": "disabled via AFM_DISABLE=1 or unavailable pinned backend",
            "reason": "backend_disabled",
            "missing_extras": [],
            "capabilities": {},
            "supported_precisions": [],
        }

    def get_sublayer_ops(self) -> Mapping[str, Any] | None:
        return None

    def get_af3_ops(self) -> Any | None:
        return None


DISABLED_BACKEND = _DisabledAf2Backend()


def backend_name(backend: Any) -> str:
    """Return canonical lowercase backend name for *backend*."""
    if backend is None:
        return "cpu"
    for attr in ("name", "backend_name"):
        explicit = getattr(backend, attr, None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip().lower()
    try:
        is_cuda = getattr(backend, "is_cuda_backend", None)
        if callable(is_cuda) and is_cuda():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def backend_is_available(backend: Any) -> bool:
    """Return True if *backend* is available on the active accelerator."""
    if backend is None:
        return False
    avail_fn = getattr(backend, "is_available", None)
    if callable(avail_fn):
        try:
            return bool(avail_fn())
        except Exception:
            return False
    cuda_fn = getattr(backend, "is_cuda_backend", None)
    if callable(cuda_fn):
        try:
            return bool(cuda_fn())
        except Exception:
            return False
    return False


def backend_supports_coarse_trunk(backend: Any) -> bool:
    """Return True if *backend* implements the 4-stage coarse full-trunk contract."""
    if backend is None:
        return False
    attr = getattr(backend, "supports_coarse_trunk", None)
    if attr is not None:
        return bool(attr)
    # Preserve backward compatibility for duck-typed CUDA mocks.
    try:
        cuda_fn = getattr(backend, "is_cuda_backend", None)
        return bool(callable(cuda_fn) and cuda_fn())
    except Exception:
        return False


def backend_supports_fine_ops(backend: Any) -> bool:
    """Return True if *backend* supplies fine sublayer/op hooks."""
    if backend is None:
        return False
    return bool(getattr(backend, "supports_fine_ops", False))


def backend_supported_precisions(backend: Any) -> tuple[str, ...]:
    """Return supported precision modes for *backend* (object or backend name)."""
    if isinstance(backend, str):
        return DEFAULT_SUPPORTED_PRECISIONS.get(backend.strip().lower(), ())
    if backend is None:
        return ()
    declared = getattr(backend, "supported_precisions", None)
    if isinstance(declared, (tuple, list, frozenset, set)):
        return tuple(str(p).strip().lower() for p in declared if str(p).strip())
    return DEFAULT_SUPPORTED_PRECISIONS.get(backend_name(backend), ())


def backend_supports_precision(backend: Any, precision: str | None = None) -> tuple[bool, str]:
    """Check whether *precision* (default: ``AFM_PRECISION``) is supported by *backend*."""
    eff_prec = validate_precision_name(
        precision if precision is not None else configured_precision(),
        strict=False,
    )
    bname = backend.strip().lower() if isinstance(backend, str) else backend_name(backend)
    supported = backend_supported_precisions(backend)
    if supported and eff_prec not in supported:
        return False, f"unsupported_precision_{eff_prec}_for_{bname}"
    return True, "ok"


def validate_backend_precision(
    backend: Any,
    precision: str | None = None,
    *,
    strict: bool = False,
) -> tuple[bool, str]:
    """Validate *precision* against *backend*'s declared ``supported_precisions``."""
    ok, reason = backend_supports_precision(backend, precision)
    if not ok and strict:
        bname = backend.strip().lower() if isinstance(backend, str) else backend_name(backend)
        supported = ", ".join(backend_supported_precisions(backend))
        eff_prec = validate_precision_name(
            precision if precision is not None else configured_precision(),
            strict=True,
        )
        raise ValueError(
            f"Unsupported precision {eff_prec!r} for backend {bname!r}; "
            f"supported precisions: {supported or 'none'}."
        )
    return ok, reason


def is_plugin_eligible_for_backend(
    plugin_name: str,
    *,
    requested: str | None = None,
    resolved_backend: str | None = None,
) -> tuple[bool, str]:
    """Return ``(eligible, reason)`` for *plugin_name* under the active/requested backend."""
    if afm_env.is_disabled():
        return False, "disabled_by_env"
    req = validate_backend_name(requested if requested is not None else configured_backend())
    if req == "cpu":
        return False, "cpu_backend_selected"
    norm_plugin = str(plugin_name or "").strip().lower()
    if norm_plugin not in CUDA_ONLY_PLUGINS:
        return True, "ok"

    def _check_backend(bname: str) -> tuple[bool, str]:
        if bname == "tpu":
            return False, "cuda_only_plugin_on_tpu"
        if bname == "metal":
            if norm_plugin in MPS_CAPABLE_PLUGINS:
                return True, "ok"
            return False, "cuda_only_plugin_on_metal"
        return True, "ok"

    if resolved_backend is not None:
        return _check_backend(str(resolved_backend).strip().lower())
    if req in ("metal", "tpu"):
        return _check_backend(req)
    if req == "auto":
        # Only TPU can exclude an MPS-capable PyTorch plugin in auto mode.
        if norm_plugin in MPS_CAPABLE_PLUGINS and not afm_env.has_tpu_runtime_hint():
            return True, "ok"
        eff = select_af2_backend(requested="auto", cuda_fallback=None)
        if eff is not None:
            return _check_backend(backend_name(eff))
    return True, "ok"


def backend_device_supported(backend: Any) -> tuple[bool, str]:
    """Validate compute capability / target eligibility for *backend*.

    Prefers the adapter's ``is_device_supported()`` method; falls back cleanly
    for duck-typed legacy mocks.
    """
    if backend is None:
        return False, "backend_unavailable"
    dev_fn = getattr(backend, "is_device_supported", None)
    if callable(dev_fn):
        try:
            ok, reason = dev_fn()
            return bool(ok), str(reason or ("ok" if ok else "unsupported_device"))
        except Exception as exc:
            return False, f"device_check_error:{type(exc).__name__}"
    name = backend_name(backend)
    is_cuda_like = name == "cuda"
    if not is_cuda_like and not hasattr(backend, "name") and not hasattr(backend, "backend_name"):
        try:
            cuda_fn = getattr(backend, "is_cuda_backend", None)
            is_cuda_like = bool(callable(cuda_fn) and cuda_fn())
        except Exception:
            is_cuda_like = False
    if is_cuda_like:
        try:
            cc = tuple(backend.compute_capability())
        except Exception:
            cc = (0, 0)
        try:
            if not backend.is_supported_cc(cc):
                return False, f"unsupported_cc_{cc[0]}_{cc[1]}"
        except Exception:
            return False, f"unsupported_cc_{cc[0]}_{cc[1]}"
        return True, "ok"
    target_fn = getattr(backend, "is_supported_target", None)
    if callable(target_fn):
        try:
            if not bool(target_fn()):
                return False, f"unsupported_{name}_target"
        except Exception:
            return False, f"unsupported_{name}_target"
    return True, "ok"


def backend_details(backend: Any) -> str:
    """Return concise human-readable hardware detail string for banners."""
    if backend is None:
        return ""
    summary_fn = getattr(backend, "device_summary", None)
    if callable(summary_fn):
        try:
            val = str(summary_fn() or "").strip()
            if val:
                return val
        except Exception:
            pass
    name = backend_name(backend)
    if name == "cuda":
        try:
            cc = tuple(backend.compute_capability())
            if cc != (0, 0):
                return f"sm_{cc[0]}{cc[1]}"
        except Exception:
            pass
    try:
        dev_id = backend.device_id()
        if dev_id and str(dev_id) not in ("unknown", "disabled"):
            return str(dev_id)
    except Exception:
        pass
    return ""


def get_sublayer_ops(backend: Any | None = None) -> Mapping[str, Any] | None:
    """Return fine sublayer/op dispatch mapping for *backend* (or active backend)."""
    eff = select_af2_backend() if backend is None else backend
    if eff is None or not backend_supports_fine_ops(eff):
        return None
    getter = getattr(eff, "get_sublayer_ops", None)
    if not callable(getter):
        return None
    try:
        ops = getter()
    except Exception:
        return None
    return ops if isinstance(ops, Mapping) else None


def is_cuda_selected(*, requested: str | None = None, backend: Any | None = None) -> bool:
    """Return True iff CUDA is resolved and available for the active selection."""
    if afm_env.is_disabled():
        return False
    if backend is not None:
        return backend_name(backend) == "cuda" and backend_is_available(backend)
    req = validate_backend_name(requested if requested is not None else configured_backend())
    if req in ("metal", "tpu", "cpu"):
        return False
    eff = select_af2_backend(requested=req, cuda_fallback=None)
    return eff is not None and backend_name(eff) == "cuda" and backend_is_available(eff)


def resolved_backend_allows_cuda(
    *,
    requested: str | None = None,
    backend: Any | None = None,
) -> bool:
    """Return True iff CUDA FFI registration/execution is permitted for the active selection."""
    return is_cuda_selected(requested=requested, backend=backend)


def is_mps_torch_routing_enabled(
    *,
    requested: str | None = None,
    auto_build: bool = False,
) -> bool:
    """Return True iff native Metal routing for PyTorch MPS is active.

    Enabled by default on Apple Silicon (``darwin`` / ``arm64``) under
    ``AFM_BACKEND=auto`` or ``AFM_BACKEND=metal``. Opt out cleanly via
    ``AFM_MPS=0``, legacy ``AFM_MPS_EXPERIMENTAL=0`` (under ``auto``),
    ``AFM_BACKEND=cpu``, or ``AFM_DISABLE=1``. Always fails open when unavailable.
    """
    if afm_env.is_disabled() or afm_env.mps_explicitly_disabled():
        return False
    req = validate_backend_name(requested if requested is not None else configured_backend())
    if req in ("cuda", "tpu", "cpu"):
        return False
    require_exp = req == "auto"
    if require_exp and not afm_env.mps_enabled():
        return False
    try:
        from ariax_formers.metal import _mps_dispatch

        return bool(
            _mps_dispatch.is_mps_native_available(
                auto_build=bool(auto_build),
                require_experimental_flag=require_exp,
            )
        )
    except Exception:
        return False


def get_af3_backend_ops(
    *,
    backend: Any | None = None,
    requested: str | None = None,
) -> tuple[Any | None, Any | None]:
    """Return ``(backend, af3_ops)`` if a non-CUDA backend exposes AF3 op hooks.

    Respects ``AFM_BACKEND`` pinning strictly: never returns CUDA when ``metal``
    or ``tpu`` is pinned, and returns ``(None, {})`` when a pinned non-CUDA
    backend is unavailable.
    """
    if afm_env.is_disabled():
        return None, None
    req = validate_backend_name(requested if requested is not None else configured_backend())
    if req == "cuda" and backend is None:
        return None, {}
    eff = select_af2_backend(requested=req) if backend is None else backend
    if eff is None or not backend_is_available(eff):
        return None, {}
    if backend_name(eff) == "cuda":
        return None, {}
    if not bool(getattr(eff, "supports_af3_ops", True)):
        return None, {}
    getter = getattr(eff, "get_af3_ops", None)
    if not callable(getter):
        return None, {}
    try:
        ops = getter()
    except Exception:
        return None, {}
    if not ops:
        return None, {}
    return eff, ops


# ---------------------------------------------------------------------------
# Lazy backend loaders & auto-router
# ---------------------------------------------------------------------------


def register_cuda_backend_factory(factory: Callable[[], Any]) -> None:
    """Register the lazy CUDA backend factory (invoked by ``_af2_common``)."""
    global _CUDA_BACKEND_FACTORY
    with _LOADER_LOCK:
        _CUDA_BACKEND_FACTORY = factory


def _load_cuda_backend(fallback: Any = None) -> Any | None:
    if fallback is not None:
        return fallback
    with _LOADER_LOCK:
        factory = _CUDA_BACKEND_FACTORY
    if factory is not None:
        try:
            return factory()
        except Exception:
            return None
    try:
        from ariax_formers.plugins._af2_common import Af2NativeBackend

        return Af2NativeBackend()
    except Exception:
        return None


def _load_metal_backend() -> Any | None:
    """Lazily import ``ariax_formers.metal.backend:get_metal_af2_backend``."""
    global _METAL_BACKEND_CACHE
    # Honor live sys.modules injection or removal (crucial for tests & plugins).
    if "ariax_formers.metal.backend" in sys.modules:
        mod = sys.modules["ariax_formers.metal.backend"]
        if mod is None:
            return None
        factory = getattr(mod, "get_metal_af2_backend", None)
        if not callable(factory):
            return None
        try:
            return factory()
        except Exception:
            return None
    with _LOADER_LOCK:
        loaded, cached = _METAL_BACKEND_CACHE
        if loaded and cached is not None:
            return cached
    try:
        mod = importlib.import_module("ariax_formers.metal.backend")
    except (ModuleNotFoundError, ImportError):
        return None
    except Exception:
        return None
    factory = getattr(mod, "get_metal_af2_backend", None)
    if not callable(factory):
        return None
    try:
        backend = factory()
    except Exception:
        return None
    with _LOADER_LOCK:
        _METAL_BACKEND_CACHE = (True, backend)
    return backend


def _load_tpu_backend() -> Any | None:
    """Lazily import ``ariax_formers.tpu.backend:get_tpu_af2_backend``."""
    global _TPU_BACKEND_CACHE
    if "ariax_formers.tpu.backend" in sys.modules:
        mod = sys.modules["ariax_formers.tpu.backend"]
        if mod is None:
            return None
        factory = getattr(mod, "get_tpu_af2_backend", None)
        if not callable(factory):
            return None
        try:
            return factory()
        except Exception:
            return None
    with _LOADER_LOCK:
        loaded, cached = _TPU_BACKEND_CACHE
        if loaded and cached is not None:
            return cached
    try:
        mod = importlib.import_module("ariax_formers.tpu.backend")
    except (ModuleNotFoundError, ImportError):
        return None
    except Exception:
        return None
    factory = getattr(mod, "get_tpu_af2_backend", None)
    if not callable(factory):
        return None
    try:
        backend = factory()
    except Exception:
        return None
    with _LOADER_LOCK:
        _TPU_BACKEND_CACHE = (True, backend)
    return backend


def _auto_candidate_order() -> tuple[str, ...]:
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return ("metal", "tpu", "cuda")
    return ("cuda", "tpu", "metal")


def select_af2_backend(
    *,
    requested: str | None = None,
    cuda_fallback: Any = None,
) -> Any | None:
    """Select the active AF2 backend lazily according to ``AFM_BACKEND``.

    Returns ``None`` when ``AFM_DISABLE=1`` or when an explicitly requested
    backend is unavailable. In ``auto`` mode, returns ``cuda_fallback`` when no
    accelerator is available so callers preserve fail-open CUDA diagnostics.
    """
    if afm_env.is_disabled():
        return None
    req = validate_backend_name(requested if requested is not None else configured_backend())

    def _load(kind: str) -> Any | None:
        if kind == "cuda":
            return _load_cuda_backend(fallback=cuda_fallback)
        if kind == "metal":
            return _load_metal_backend()
        if kind == "tpu":
            return _load_tpu_backend()
        return None

    if req != "auto":
        cand = _load(req)
        if cand is not None and backend_is_available(cand):
            return cand
        return None

    for kind in _auto_candidate_order():
        cand = _load(kind)
        if cand is not None and backend_is_available(cand):
            return cand

    return cuda_fallback


def reset_backend_caches() -> None:
    """Reset cached backend loader results and banner deduplication state."""
    global _METAL_BACKEND_CACHE, _TPU_BACKEND_CACHE
    with _LOADER_LOCK:
        _METAL_BACKEND_CACHE = (False, None)
        _TPU_BACKEND_CACHE = (False, None)
    reset_activation_banners()


# ---------------------------------------------------------------------------
# Explicit environment & tool discovery (used by `ariax-formers doctor`)
# ---------------------------------------------------------------------------


def _dist_version(*names: str) -> str | None:
    for dist in names:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return None


def _safe_find_spec(mod_name: str) -> bool:
    if mod_name in sys.modules:
        return sys.modules[mod_name] is not None
    root = mod_name.split(".", 1)[0]
    if root != mod_name and not _safe_find_spec(root):
        return False
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _probe_jax_devices() -> list[Any]:
    try:
        import jax  # type: ignore

        return list(jax.devices())
    except Exception:
        return []


def _safe_describe_hardware(backend: Any) -> dict[str, Any] | None:
    if backend is None:
        return None
    fn = getattr(backend, "describe_hardware", None)
    if not callable(fn):
        return None
    try:
        desc = fn()
        return desc if isinstance(desc, dict) else None
    except Exception:
        return None


_SUPPORTED_CUDA_CCS: frozenset[tuple[int, int]] = frozenset(
    {(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)}
)


def _normalize_cuda_arch_tags(arch: str | None) -> tuple[str, ...]:
    """Return candidate canonical/short arch tags for *arch* (e.g. ``sm_120`` -> ``('sm120a', 'sm120')``)."""
    if not arch:
        return ()
    raw = str(arch).strip().lower()
    if raw.startswith("sm_"):
        compact = "sm" + raw[3:]
    elif raw.startswith("sm"):
        compact = raw
    else:
        return (raw,)
    tags: list[str] = []
    if compact in ("sm90", "sm100", "sm120"):
        tags.append(compact + "a")
    tags.append(compact)
    if compact.endswith("a"):
        tags.append(compact[:-1])
    dedup: list[str] = []
    for t in tags:
        if t and t not in dedup:
            dedup.append(t)
    return tuple(dedup)


def _find_nvcc_lightweight() -> str | None:
    """Locate ``nvcc`` without importing JAX, PyTorch, or NVIDIA Python packages."""
    import glob
    import os
    import shutil
    import site
    import sysconfig

    env_nvcc = os.environ.get("NVCC", "").strip()
    if env_nvcc and os.path.isfile(env_nvcc):
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13/bin/nvcc",
        "/usr/local/cuda-12/bin/nvcc",
    ):
        if os.path.isfile(cand):
            return cand
    for cand in sorted(glob.glob("/usr/local/cuda*/bin/nvcc")):
        if os.path.isfile(cand):
            return cand

    roots: list[str] = []
    try:
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            roots.extend(str(p) for p in spec.submodule_search_locations)
    except (ImportError, ValueError, ModuleNotFoundError):
        pass
    site_dirs: list[str] = []
    try:
        site_dirs.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        us = site.getusersitepackages()
        if us:
            site_dirs.append(us)
    except Exception:
        pass
    try:
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            if paths.get(key):
                site_dirs.append(paths[key])
    except Exception:
        pass
    for sd in site_dirs:
        nv_dir = os.path.join(sd, "nvidia")
        if os.path.isdir(nv_dir) and nv_dir not in roots:
            roots.append(nv_dir)
    for root in roots:
        for pat in (os.path.join(root, "cu*", "bin", "nvcc"), os.path.join(root, "*", "bin", "nvcc")):
            for cand in sorted(glob.glob(pat)):
                if os.path.isfile(cand):
                    return cand
    return None


def _cuda_build_readiness(arch: str | None, *, torch_installed: bool) -> dict[str, Any]:
    """Pure-stdlib readiness probe for CUDA core DSO, ``nvcc``, ``torch_ext``, and ``Python.h``."""
    import glob
    import os
    from pathlib import Path
    import sysconfig

    arch_tags = _normalize_cuda_arch_tags(arch)
    pkg_lib_dir = Path(__file__).resolve().parents[1] / "_lib"
    c_root = Path(afm_env.cache_root())
    xdg = os.environ.get("XDG_CACHE_HOME")
    default_cache = Path(os.path.expanduser(xdg) if xdg else os.path.join(os.path.expanduser("~"), ".cache")) / "ariax_formers"
    search_dirs: list[Path] = [pkg_lib_dir]
    for d in (c_root / "cuda_trunk", default_cache / "cuda_trunk", c_root / "torch_ext", default_cache / "torch_ext"):
        if d not in search_dirs:
            search_dirs.append(d)

    env_core = os.environ.get("AFM_CORE_SO", "").strip()
    has_prebuilt_core = bool(env_core and os.path.isfile(env_core))
    if not has_prebuilt_core:
        for d in search_dirs:
            if not d.is_dir():
                continue
            if arch_tags:
                patterns = [
                    *(str(d / f"libariax_formers_core_{t}.so*") for t in arch_tags),
                    *(str(d / f"libariax_formers_core_{t}_*.so") for t in arch_tags),
                ]
            else:
                patterns = [str(d / "libariax_formers_core_*.so*")]
            if any(
                not p.endswith((".lock", ".tmp"))
                for pat in patterns
                for p in glob.glob(pat)
            ):
                has_prebuilt_core = True
                break

    nvcc_path = _find_nvcc_lightweight()

    has_prebuilt_torch_ext = False
    if torch_installed:
        env_ext = os.environ.get("AFM_TORCH_EXT_SO", "").strip()
        if env_ext and os.path.isfile(env_ext):
            has_prebuilt_torch_ext = True
        elif (pkg_lib_dir / "manifest.json").is_file() and arch_tags:
            try:
                from ariax_formers.torch import build as _torch_build

                short_ver, torch_abi_tag = _torch_build.get_torch_abi_tag()
                py_abi = _torch_build.get_python_abi_tag()
                cuda_maj = _torch_build.get_cuda_major_tag(torch_abi_tag)
                torch_ver_str = _torch_build._parse_torch_abi_components(torch_abi_tag).get("torch_ver")
                _pkg_core, pkg_ext = _torch_build._find_packaged_wheel_binaries(
                    arch_tags[0],
                    short_ver=short_ver,
                    torch_abi_tag=torch_abi_tag,
                    python_abi=py_abi,
                    cuda_major=cuda_maj,
                    torch_version=torch_ver_str,
                    lib_dir=pkg_lib_dir,
                    include_stable_abi3=False,
                )
                if (
                    pkg_ext is not None
                    and pkg_ext.name != _torch_build._PACKAGED_TORCH_EXT_STABLE_ABI3_NAME
                ):
                    has_prebuilt_torch_ext = True
            except Exception:
                has_prebuilt_torch_ext = False
        if not has_prebuilt_torch_ext:
            short_torch_ver: str | None = None
            try:
                from ariax_formers.torch import build as _torch_build

                short_torch_ver, _ = _torch_build.get_torch_abi_tag()
            except Exception:
                pass
            for d in (c_root / "torch_ext", default_cache / "torch_ext"):
                if not d.is_dir():
                    continue
                if arch_tags and short_torch_ver:
                    patterns = [
                        str(d / f"libariax_formers_torch_ext_{t}_{short_torch_ver}_*.so")
                        for t in arch_tags
                    ]
                elif arch_tags:
                    patterns = [str(d / f"libariax_formers_torch_ext_{t}_*.so") for t in arch_tags]
                else:
                    patterns = [str(d / "libariax_formers_torch_ext_*.so")]
                if any(
                    not p.endswith((".lock", ".tmp"))
                    for pat in patterns
                    for p in glob.glob(pat)
                ):
                    has_prebuilt_torch_ext = True
                    break

    inc_dir = sysconfig.get_path("include")
    has_python_h = bool(inc_dir and os.path.isfile(os.path.join(inc_dir, "Python.h")))

    return {
        "has_prebuilt_core": has_prebuilt_core,
        "has_nvcc": nvcc_path is not None,
        "nvcc_path": nvcc_path,
        "has_prebuilt_torch_ext": has_prebuilt_torch_ext,
        "has_python_h": has_python_h,
    }


def _canonical_cuda_arch_label(arch: str | None) -> str | None:
    if not arch:
        return None
    raw = str(arch).strip().lower()
    if not raw or raw in ("none", "unknown", "disabled", "cuda"):
        return None
    if raw.startswith("sm_"):
        compact = raw[3:]
    elif raw.startswith("sm"):
        compact = raw[2:]
    else:
        return None
    digits = compact.rstrip("af")
    if not digits.isdigit():
        return None
    if digits in ("90", "100", "120"):
        return f"sm_{digits}a"
    return f"sm_{digits}"


def _arch_id_from_label(arch: str | None) -> int:
    if not arch:
        return 0
    raw = str(arch).strip().lower()
    if raw.startswith("sm_"):
        raw = raw[3:]
    elif raw.startswith("sm"):
        raw = raw[2:]
    digits = raw.rstrip("af")
    return int(digits) if digits.isdigit() else 0


def _probe_cuda_entry(jax_devs: list[Any], *, torch_installed: bool = False) -> dict[str, Any]:
    cuda_ver = _dist_version("nvidia-cuda-runtime-cu13", "nvidia-cuda-runtime-cu12")
    arch: str | None = None
    name = "NVIDIA CUDA"
    available = False
    eligible = False
    reason = "not_detected"
    missing_extras: list[str] = []
    capabilities: dict[str, Any] = {}
    supported_precisions: list[str] = list(DEFAULT_SUPPORTED_PRECISIONS["cuda"])
    details = "not detected"

    backend = None
    if _CUDA_BACKEND_FACTORY is not None or jax_devs:
        backend = _load_cuda_backend()
    if backend is not None:
        desc = _safe_describe_hardware(backend)
        avail_b = backend_is_available(backend)
        if desc is not None:
            desc_avail = bool(desc.get("available", avail_b))
            desc_elig = bool(desc.get("eligible", desc_avail))
            available = bool(avail_b and desc_avail and desc_elig)
            eligible = desc_elig
            dev = str(desc.get("device") or "")
            if dev and dev not in ("unknown", "disabled", "none"):
                name = dev
                if arch is None:
                    arch = _canonical_cuda_arch_label(dev)
            if arch is None:
                arch = _canonical_cuda_arch_label(desc.get("arch"))
            reason = str(desc.get("reason") or ("ok" if available else "unavailable"))
            missing_extras = list(desc.get("missing_extras") or [])
            capabilities = dict(desc.get("capabilities") or {})
            if arch is None:
                cap_arch_id = capabilities.get("arch_id")
                if isinstance(cap_arch_id, int) and cap_arch_id > 0:
                    arch = _canonical_cuda_arch_label(f"sm_{cap_arch_id}")
            supported_precisions = list(desc.get("supported_precisions") or supported_precisions)
            details = str(desc.get("details") or reason)
        elif avail_b:
            available = True
            eligible = True
            reason = "ok"
            details = backend_details(backend) or "available"

    # Always enrich arch and real GPU model name from JAX devices even if backend returned desc.
    for d in jax_devs:
        plat = str(getattr(d, "platform", "")).lower()
        kind = str(getattr(d, "device_kind", "") or "").strip()
        if plat in ("gpu", "cuda") and "metal" not in kind.lower() and "apple" not in kind.lower():
            if kind and (name in ("NVIDIA CUDA", "cuda", "none") or name.startswith("sm_")):
                name = kind
            cc = getattr(d, "compute_capability", None)
            parsed_cc: tuple[int, int] | None = None
            if cc:
                try:
                    from ariax_formers.core import cuda_env

                    maj, mn = cuda_env._parse_cc(cc)
                    if (maj, mn) != (0, 0):
                        parsed_cc = (int(maj), int(mn))
                        if arch is None:
                            arch = _canonical_cuda_arch_label(f"sm_{parsed_cc[0]}{parsed_cc[1]}")
                except Exception:
                    pass
            if backend is None and not available:
                if parsed_cc is not None and parsed_cc not in _SUPPORTED_CUDA_CCS:
                    available = False
                    eligible = False
                    reason = "unsupported_arch"
                    details = f"{arch}, unsupported_arch (graceful fail-open)"
                else:
                    available = True
                    eligible = True
                    reason = "ok"
            break

    need_torch_enrich = (
        (not available and reason != "unsupported_arch")
        or (
            available
            and (arch is None or name in ("NVIDIA CUDA", "cuda", "none") or name.startswith("sm_") or cuda_ver is None)
        )
    )
    if need_torch_enrich and _safe_find_spec("torch"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                maj, mn = torch.cuda.get_device_capability(0)
                cc = (int(maj), int(mn))
                if arch is None:
                    arch = _canonical_cuda_arch_label(f"sm_{cc[0]}{cc[1]}")
                t_name = str(torch.cuda.get_device_name(0) or "").strip()
                if t_name and (name in ("NVIDIA CUDA", "cuda", "none") or name.startswith("sm_")):
                    name = t_name
                cuda_ver = cuda_ver or getattr(getattr(torch, "version", None), "cuda", None)
                if not available and reason != "unsupported_arch":
                    if cc in _SUPPORTED_CUDA_CCS:
                        available = True
                        eligible = True
                        reason = "ok"
                    else:
                        available = False
                        eligible = False
                        reason = "unsupported_arch"
                        details = f"{arch}, unsupported_arch (graceful fail-open)"
        except Exception:
            pass

    arch = _canonical_cuda_arch_label(arch)
    eff_arch_id = int(capabilities.get("arch_id") or 0)
    if eff_arch_id <= 0 and arch:
        eff_arch_id = _arch_id_from_label(arch)
        if eff_arch_id > 0:
            capabilities["arch_id"] = eff_arch_id
    if 0 < eff_arch_id < 89:
        supported_precisions = ["exact"]

    if available and details == "not detected":
        parts = [p for p in (arch, f"CUDA {cuda_ver}" if cuda_ver else None) if p]
        details = ", ".join(parts) if parts else "available"
    elif available and arch and arch not in details:
        details = f"{arch}, {details}"
    elif not available and cuda_ver and details == "not detected":
        details = f"plugin installed ({cuda_ver}), no active GPU"

    if available:
        readiness = _cuda_build_readiness(arch, torch_installed=torch_installed)
        capabilities.update(
            {
                "has_prebuilt_core": readiness["has_prebuilt_core"],
                "has_nvcc": readiness["has_nvcc"],
                "has_prebuilt_torch_ext": readiness["has_prebuilt_torch_ext"],
                "has_python_h": readiness["has_python_h"],
            }
        )
        notes: list[str] = []
        if not readiness["has_prebuilt_core"] and not readiness["has_nvcc"]:
            available = False
            eligible = True
            reason = "missing_nvcc_or_prebuilt_wheel"
            notes.append("needs nvcc >= 12.8 or prebuilt wheel")
            if "nvcc" not in missing_extras:
                missing_extras.append("nvcc")
        if torch_installed and not readiness["has_prebuilt_torch_ext"] and not readiness["has_python_h"]:
            notes.append("missing Python.h (python3-dev)")
            if "Python.h" not in missing_extras:
                missing_extras.append("Python.h")
        if notes:
            details = f"{details}; {'; '.join(notes)}" if details else "; ".join(notes)

    return {
        "kind": "cuda",
        "available": available,
        "eligible": eligible,
        "name": name,
        "arch": arch,
        "version": str(cuda_ver) if cuda_ver else None,
        "details": details,
        "reason": reason,
        "missing_extras": missing_extras,
        "capabilities": capabilities,
        "supported_precisions": supported_precisions,
    }


def _probe_metal_entry(jax_devs: list[Any]) -> dict[str, Any]:
    del jax_devs  # Router adapter is the single source of truth when present.
    is_apple_silicon = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    metal_ver = _dist_version("metaljax")
    legacy_jax_metal = _dist_version("jax-metal")
    available = False
    eligible = False
    name = "Apple Silicon Metal"
    reason = "not_apple_silicon" if not is_apple_silicon else "metal_backend_unavailable"
    missing_extras: list[str] = [] if not is_apple_silicon or metal_ver else ["metaljax"]
    capabilities: dict[str, Any] = {}
    supported_precisions: list[str] = list(DEFAULT_SUPPORTED_PRECISIONS["metal"])
    install_hint: str | None = None
    details = "not macOS arm64" if not is_apple_silicon else "metaljax not installed"

    backend = _load_metal_backend()
    if backend is not None:
        avail_b = backend_is_available(backend)
        desc = _safe_describe_hardware(backend)
        if desc is not None:
            desc_avail = bool(desc.get("available", avail_b))
            desc_elig = bool(desc.get("eligible", desc_avail))
            available = bool(avail_b and desc_avail and desc_elig)
            eligible = desc_elig
            dev = str(desc.get("device") or desc.get("chip") or "")
            if dev and dev not in ("unknown", "disabled", "non_apple"):
                name = dev
            reason = str(desc.get("reason") or ("ok" if available else "unavailable"))
            missing_extras = list(desc.get("missing_extras") or missing_extras)
            capabilities = dict(desc.get("capabilities") or desc.get("decoded_caps") or {})
            supported_precisions = list(desc.get("supported_precisions") or supported_precisions)
            raw_hint = desc.get("install_hint")
            if isinstance(raw_hint, str) and raw_hint.strip():
                install_hint = raw_hint.strip()
            details = str(
                desc.get("details")
                or install_hint
                or backend_details(backend)
                or ("ready" if available else reason)
            )
            if not available and not metal_ver and is_apple_silicon and "metaljax" not in missing_extras:
                missing_extras.append("metaljax")
        else:
            available = avail_b
            eligible = avail_b
            reason = "ok" if available else "metal_unavailable"
            details = backend_details(backend) or ("ready" if available else "unavailable")
    elif is_apple_silicon and metal_ver:
        details = f"metaljax {metal_ver} installed (module ariax_formers.metal.backend unavailable)"

    if not available and is_apple_silicon and not metal_ver and legacy_jax_metal:
        details = (
            f"jax-metal {legacy_jax_metal} is incompatible; install metaljax "
            "(requires metaljax_fbc_kernels_abi) via: pip install \"ariax-formers[metal]\""
        )
        reason = "incompatible_jax_metal"
        if "metaljax" not in missing_extras:
            missing_extras.append("metaljax")

    jax_metal_available = available
    capabilities["jax_metal_available"] = jax_metal_available
    capabilities["jax_metal_reason"] = reason

    if available and metal_ver and metal_ver not in details:
        details = f"{details}, metaljax {metal_ver}"

    if is_apple_silicon and _safe_find_spec("torch"):
        try:
            import torch  # type: ignore

            mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
            if mps_mod is not None and bool(mps_mod.is_available()):
                req_b = configured_backend()
                mps_on = (
                    not afm_env.is_disabled()
                    and not afm_env.mps_explicitly_disabled()
                    and req_b not in ("cuda", "tpu", "cpu")
                    and (req_b == "metal" or afm_env.mps_enabled())
                )
                capabilities["torch_mps_available"] = True
                capabilities["mps_enabled"] = mps_on
                capabilities["mps_experimental_enabled"] = mps_on
                if mps_on:
                    mps_note = "PyTorch MPS ready (default on; opt out: AFM_MPS=0)"
                elif afm_env.is_disabled():
                    mps_note = "PyTorch MPS disabled (AFM_DISABLE=1)"
                elif req_b in ("cuda", "tpu", "cpu"):
                    mps_note = f"PyTorch MPS disabled (AFM_BACKEND={req_b})"
                else:
                    mps_note = "PyTorch MPS disabled (AFM_MPS=0)"
                if jax_metal_available:
                    if "PyTorch MPS" not in details:
                        details = f"{details}; {mps_note}"
                else:
                    if not details or details in ("metaljax not installed", "metaljax_not_installed"):
                        details = (
                            f"{mps_note}; metaljax not installed"
                            if _safe_find_spec("jax")
                            else mps_note
                        )
                    elif "PyTorch MPS" not in details:
                        details = f"{mps_note}; {details}"
                    if mps_on:
                        available = True
                        eligible = True
                        reason = "ok"
                        if not _safe_find_spec("jax"):
                            missing_extras = [x for x in missing_extras if x != "metaljax"]
        except Exception:
            pass

    return {
        "kind": "metal",
        "available": available,
        "eligible": eligible,
        "name": name,
        "arch": "arm64" if is_apple_silicon else None,
        "version": metal_ver,
        "details": details,
        "reason": reason,
        "missing_extras": missing_extras,
        "capabilities": capabilities,
        "supported_precisions": supported_precisions,
        **({"install_hint": install_hint} if install_hint else {}),
    }


def _probe_tpu_entry(jax_devs: list[Any]) -> dict[str, Any]:
    del jax_devs  # Router adapter is the single source of truth when present.
    tpu_ver = _dist_version("libtpu", "libtpu-nightly", "jax-tpu")
    available = False
    eligible = False
    name = "Cloud TPU"
    arch: str | None = None
    reason = "not_detected"
    missing_extras: list[str] = []
    capabilities: dict[str, Any] = {}
    supported_precisions: list[str] = list(DEFAULT_SUPPORTED_PRECISIONS["tpu"])
    details = "not detected"
    install_hint = ""

    backend = _load_tpu_backend()
    if backend is not None:
        avail_b = backend_is_available(backend)
        desc = _safe_describe_hardware(backend)
        if desc is not None:
            desc_avail = bool(desc.get("available", avail_b))
            desc_elig = bool(desc.get("eligible", desc_avail))
            available = bool(avail_b and desc_avail and desc_elig)
            eligible = desc_elig
            dev = str(desc.get("device") or desc.get("device_kind") or desc.get("sku") or "")
            if dev and dev not in ("unknown", "disabled", "non_tpu"):
                name = dev
                arch = dev
            reason = str(desc.get("reason") or ("ok" if available else "unavailable"))
            missing_extras = list(desc.get("missing_extras") or [])
            capabilities = dict(desc.get("capabilities") or {})
            supported_precisions = list(desc.get("supported_precisions") or supported_precisions)
            details = str(desc.get("details") or backend_details(backend) or ("ready" if available else reason))
            install_hint = str(desc.get("install_hint") or "")
        else:
            available = avail_b
            eligible = avail_b
            reason = "ok" if available else "tpu_unavailable"
            details = backend_details(backend) or ("ready" if available else "unavailable")

    if not available and tpu_ver and details == "not detected":
        details = f"libtpu {tpu_ver} installed, no active TPU"

    return {
        "kind": "tpu",
        "available": available,
        "eligible": eligible,
        "name": name,
        "arch": arch,
        "version": tpu_ver,
        "details": details,
        "reason": reason,
        "missing_extras": missing_extras,
        "capabilities": capabilities,
        "supported_precisions": supported_precisions,
        "install_hint": install_hint,
    }


def probe_accelerators() -> dict[str, Any]:
    """Explicitly probe available accelerators (called by ``doctor``, never at import)."""
    jax_installed = _safe_find_spec("jax")
    torch_installed = _safe_find_spec("torch")
    jax_devs = _probe_jax_devices() if jax_installed else []

    cuda_entry = _probe_cuda_entry(jax_devs, torch_installed=torch_installed)
    metal_entry = _probe_metal_entry(jax_devs)
    tpu_entry = _probe_tpu_entry(jax_devs)
    cpu_entry = {
        "kind": "cpu",
        "available": True,
        "name": f"CPU ({platform.machine() or 'unknown'})",
        "arch": platform.machine() or None,
        "version": None,
        "details": "fallback (fail-open)",
    }

    accelerators = [cuda_entry, metal_entry, tpu_entry, cpu_entry]
    by_kind = {e["kind"]: e for e in accelerators}

    req = configured_backend()
    if afm_env.is_disabled():
        active = "disabled"
    elif req != "auto":
        active = req if by_kind.get(req, {}).get("available") else "cpu"
    else:
        active = "cpu"
        for kind in _auto_candidate_order():
            if by_kind.get(kind, {}).get("available"):
                active = kind
                break

    recommendations: list[str] = []
    is_apple_silicon = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    if cuda_entry["available"] or (
        cuda_entry.get("eligible") and cuda_entry.get("reason") in ("ok", "missing_nvcc_or_prebuilt_wheel")
    ):
        caps = cuda_entry.get("capabilities") or {}
        if caps.get("has_prebuilt_core") is False and caps.get("has_nvcc") is False:
            recommendations.append(
                "Install CUDA toolkit >= 12.8 (nvcc) or a prebuilt ariax-formers CUDA wheel "
                '(e.g. conda install -c conda-forge "cuda-nvcc>=12.8" or pip install nvidia-cuda-nvcc-cu12)'
            )
        if torch_installed and caps.get("has_prebuilt_torch_ext") is False and caps.get("has_python_h") is False:
            recommendations.append(
                "Install Python development headers (Python.h) to build the PyTorch bridge from source "
                "(e.g. apt install python3-dev)"
            )
    if is_apple_silicon:
        mcaps = metal_entry.get("capabilities") or {}
        jax_metal_ok = bool(mcaps.get("jax_metal_available", metal_entry["available"]))
        mps_ready = bool(mcaps.get("torch_mps_available") and mcaps.get("mps_enabled"))
        need_jax_metal_rec = (not jax_metal_ok) and (jax_installed or not mps_ready)
        if need_jax_metal_rec:
            m_hint = str(metal_entry.get("install_hint") or "").strip()
            if m_hint:
                recommendations.append(m_hint)
            jax_metal_reason = str(mcaps.get("jax_metal_reason") or metal_entry.get("reason") or "")
            allow_metal_pip = (
                jax_metal_reason != "missing_metaljax_fbc_kernels_abi"
                and sys.version_info >= (3, 12)
            )
            if sys.version_info < (3, 12):
                recommendations.append(
                    "JAX Metal requires Python 3.12+ "
                    "(PyTorch MPS is active by default on Python 3.10+)"
                )
            if mcaps.get("torch_mps_available"):
                if allow_metal_pip and (jax_installed or not torch_installed):
                    recommendations.append(
                        'pip install "ariax-formers[metal]"  # for JAX/AF2 on Apple Silicon'
                    )
            elif allow_metal_pip:
                recommendations.append('pip install "ariax-formers[metal]"')
    elif not is_apple_silicon and not cuda_entry["available"] and not cuda_entry.get("eligible") and not tpu_entry["available"]:
        tpu_hint = str(tpu_entry.get("install_hint") or "").strip()
        if str(tpu_entry.get("reason") or "").startswith("unsupported_jax_version:") and tpu_hint:
            recommendations.append(tpu_hint)
        elif cuda_entry.get("reason") != "unsupported_arch":
            if not jax_installed and not torch_installed:
                recommendations.append('pip install "ariax-formers[jax]"')
            if jax_installed or not torch_installed:
                recommendations.append('pip install "ariax-formers[jax-cuda]"  # for JAX on NVIDIA Linux hosts')
            recommendations.append('pip install "ariax-formers[tpu]"   # on Cloud TPU hosts')

    return {
        "platform": sys.platform,
        "machine": platform.machine(),
        "jax_installed": jax_installed,
        "torch_installed": torch_installed,
        "disabled": afm_env.is_disabled(),
        "configured_backend": req,
        "configured_precision": configured_precision(),
        "active_backend": active,
        "accelerators": accelerators,
        "recommendations": recommendations,
    }


def discover_tools(
    active_backend: str,
    *,
    cuda_arch: str | None = None,
    torch_mps_ready: bool | None = None,
) -> list[dict[str, Any]]:
    """Inspect installed upstream tools without importing them eagerly."""
    metal_backend = _load_metal_backend() if active_backend == "metal" else None
    tpu_backend = _load_tpu_backend() if active_backend == "tpu" else None
    canon_arch = _canonical_cuda_arch_label(cuda_arch)
    eff_mps_ready = (
        bool(torch_mps_ready)
        if torch_mps_ready is not None
        else (
            active_backend == "metal"
            and sys.platform == "darwin"
            and platform.machine().lower() in ("arm64", "aarch64")
            and not afm_env.is_disabled()
            and not afm_env.mps_explicitly_disabled()
            and (configured_backend() == "metal" or afm_env.mps_enabled())
            and _safe_find_spec("torch")
        )
    )
    rows: list[dict[str, Any]] = []
    for tool_name, probe_mods, eco_kind in CANONICAL_TOOLS:
        installed = any(_safe_find_spec(m) for m in probe_mods)
        if active_backend == "disabled":
            status = "disabled"
            accelerated = False
            mode = "AFM_DISABLE=1"
        elif not installed:
            status = "not installed"
            accelerated = False
            mode = "not installed"
        elif active_backend == "cuda":
            status = "accelerated"
            accelerated = True
            if eco_kind in ("torch_pf", "torch_plm") and canon_arch in ("sm_86", "sm_89"):
                mode = "native CUDA (Preview)"
            else:
                mode = "native CUDA"
        elif active_backend == "metal":
            if eco_kind == "af2_jax" and metal_backend is not None and backend_is_available(metal_backend):
                status = "accelerated"
                accelerated = True
                mode = (
                    "Metal coarse trunk"
                    if backend_supports_coarse_trunk(metal_backend)
                    else "Metal fine ops"
                )
            elif (
                eco_kind == "af3_jax"
                and metal_backend is not None
                and backend_is_available(metal_backend)
                and bool(getattr(metal_backend, "supports_af3_ops", True))
                and bool(getattr(metal_backend, "get_af3_ops", lambda: None)())
            ):
                status = "accelerated"
                accelerated = True
                mode = "Metal AF3 ops"
            elif eco_kind in ("torch_pf", "torch_plm") and eff_mps_ready:
                status = "accelerated"
                accelerated = True
                mode = "native Metal MPS"
            else:
                status = "graceful fail-open"
                accelerated = False
                mode = "stock fallback on Metal"
        elif active_backend == "tpu":
            if eco_kind == "af2_jax" and tpu_backend is not None and backend_is_available(tpu_backend):
                status = "accelerated"
                accelerated = True
                mode = "TPU Pallas fine ops"
            elif (
                eco_kind == "af3_jax"
                and tpu_backend is not None
                and backend_is_available(tpu_backend)
                and bool(getattr(tpu_backend, "supports_af3_ops", True))
                and bool(getattr(tpu_backend, "get_af3_ops", lambda: None)())
            ):
                status = "accelerated"
                accelerated = True
                mode = "TPU AF3 ops"
            else:
                status = "graceful fail-open"
                accelerated = False
                mode = "stock fallback on TPU"
        else:
            status = "graceful fail-open"
            accelerated = False
            mode = "CPU fallback"

        rows.append(
            {
                "tool": tool_name,
                "ecosystem": eco_kind,
                "installed": installed,
                "accelerated": accelerated,
                "status": status,
                "mode": mode,
                "layer": 2,
            }
        )
    return rows


__all__ = [
    "Af2BackendProtocol",
    "CANONICAL_TOOLS",
    "CUDA_ONLY_PLUGINS",
    "DEFAULT_SUPPORTED_PRECISIONS",
    "DISABLED_BACKEND",
    "MPS_CAPABLE_PLUGINS",
    "VALID_BACKENDS",
    "VALID_PRECISIONS",
    "backend_details",
    "backend_device_supported",
    "backend_is_available",
    "backend_name",
    "backend_supported_precisions",
    "backend_supports_coarse_trunk",
    "backend_supports_fine_ops",
    "backend_supports_precision",
    "configured_backend",
    "configured_precision",
    "discover_tools",
    "emit_activation_banner",
    "emit_startup_banner",
    "force_override_enabled",
    "format_banner_line",
    "format_cuda_device_detail",
    "format_startup_banner",
    "get_af3_backend_ops",
    "get_sublayer_ops",
    "host_native_accel_detected",
    "is_cuda_selected",
    "is_mps_torch_routing_enabled",
    "is_plugin_eligible_for_backend",
    "probe_accelerators",
    "register_cuda_backend_factory",
    "reset_activation_banners",
    "reset_backend_caches",
    "resolved_backend_allows_cuda",
    "select_af2_backend",
    "startup_banner_enabled",
    "validate_backend_name",
    "validate_backend_precision",
    "validate_precision_name",
    "verbose_enabled",
    "verify_enabled",
]
