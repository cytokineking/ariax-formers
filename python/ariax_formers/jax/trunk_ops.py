# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Python XLA FFI bindings, weight slab packer, and Shadow Oracle for the native CUDA trunk."""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import dataclasses
import hashlib
import itertools
import os
import sys
import threading
import weakref
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np

from ariax_formers.jax import build as trunk_build, prng_pack
from ariax_formers.core import env as _afm_env
from ariax_formers.jax.batch_runner import FROZEN_PLANNER_ENV_KEYS

_REGISTER_LOCK = threading.RLock()
_LIBS: dict[tuple[str, int], ctypes.CDLL] = {}
_FFI_LIBS: dict[tuple[str, int], ctypes.CDLL] = {}
_CORE_SO_PATHS: dict[tuple[str, int], Any] = {}
_SO_PATHS: dict[tuple[str, int], Any] = {}
_WARMED: set[tuple[str, int]] = set()
_BLAS_WARMED: set[tuple[str, int]] = set()
_AUX_WARMED: set[tuple[str, int]] = set()
_FP8_WARMED: set[tuple[str, int]] = set()
_WARMED_ENGINES: dict[tuple[str, int], set[str]] = {}
_CAPTURE_READY: set[tuple[str, int]] = set()
_CPU_MOCK_CMD_READY: set[tuple[str, int]] = set()
_CMDBUF_UNSUPPORTED: set[tuple[str, int]] = set()

_PAIR_TARGETS = (
    ("tc2_trunk_warmup_blas", "tc2_trunk_warmup_blas_ffi"),
    ("tc2_trunk_warmup_aux", "tc2_trunk_warmup_aux_ffi"),
    ("tc2_trunk_pack_slab", "tc2_trunk_pack_slab_ffi"),
    ("tc2_trunk_pack_full_slab", "tc2_trunk_pack_full_slab_ffi"),
    ("tc2_trunk_pair_fwd", "tc2_trunk_pair_fwd_ffi"),
    ("tc2_trunk_pair_fwd_diag", "tc2_trunk_pair_fwd_diag_ffi"),
    ("tc2_trunk_pair_fwd_nosave", "tc2_trunk_pair_fwd_nosave_ffi"),
    ("tc2_trunk_pair_bwd", "tc2_trunk_pair_bwd_ffi"),
    ("tc2_trunk_evo_fwd", "tc2_trunk_evo_fwd_ffi"),
    ("tc2_trunk_evo_fwd_ext", "tc2_trunk_evo_fwd_ext_ffi"),
    ("tc2_trunk_evo_fwd_nosave", "tc2_trunk_evo_fwd_nosave_ffi"),
    ("tc2_trunk_evo_bwd", "tc2_trunk_evo_bwd_ffi"),
    ("tc2_trunk_evo_bwd_ext", "tc2_trunk_evo_bwd_ext_ffi"),
    ("tc2_trunk_pack_tmpl64_slab", "tc2_trunk_pack_tmpl64_slab_ffi"),
    ("tc2_trunk_tmpl64_fwd", "tc2_trunk_tmpl64_fwd_ffi"),
    ("tc2_trunk_tmpl64_fwd_nosave", "tc2_trunk_tmpl64_fwd_nosave_ffi"),
    ("tc2_trunk_tmpl64_bwd", "tc2_trunk_tmpl64_bwd_ffi"),
    ("tc2_trunk_pack_extra_msa_slab", "tc2_trunk_pack_extra_msa_slab_ffi"),
    ("tc2_trunk_extra_msa_fwd", "tc2_trunk_extra_msa_fwd_ffi"),
    ("tc2_trunk_extra_msa_fwd_ext", "tc2_trunk_extra_msa_fwd_ext_ffi"),
    ("tc2_trunk_extra_msa_fwd_nosave", "tc2_trunk_extra_msa_fwd_nosave_ffi"),
    ("tc2_trunk_extra_msa_bwd", "tc2_trunk_extra_msa_bwd_ffi"),
    ("tc2_trunk_extra_msa_bwd_ext", "tc2_trunk_extra_msa_bwd_ext_ffi"),
    ("tc2_trunk_pack_sm_slab", "tc2_trunk_pack_sm_slab_ffi"),
    ("tc2_trunk_sm_fwd", "tc2_trunk_sm_fwd_ffi"),
    ("tc2_trunk_sm_fwd_nosave", "tc2_trunk_sm_fwd_nosave_ffi"),
    ("tc2_trunk_sm_bwd", "tc2_trunk_sm_bwd_ffi"),
    ("tc2_trunk_threefry_evo", "tc2_trunk_threefry_evo_ffi"),
    ("tc2_trunk_threefry_tmpl", "tc2_trunk_threefry_tmpl_ffi"),
    ("tc2_trunk_threefry_sm", "tc2_trunk_threefry_sm_ffi"),
    ("tc2_trunk_gen_all_masks_threefry", "tc2_trunk_gen_all_masks_threefry_ffi"),
)


class _CTc2Tmpl64TapeLayout(ctypes.Structure):
    _fields_ = [
        ("block_bytes", ctypes.c_uint64),
        ("tmpl_bytes", ctypes.c_uint64),
        ("total_tape_bytes", ctypes.c_uint64),
        ("peak_scratch_bytes", ctypes.c_uint64),
        ("weight_block_bytes", ctypes.c_uint64),
        ("weight_tail_bytes", ctypes.c_uint64),
        ("total_weight_bytes", ctypes.c_uint64),
        ("L", ctypes.c_uint32),
        ("N_tmpl", ctypes.c_uint32),
        ("N_tmpl_blocks", ctypes.c_uint32),
        ("full_save", ctypes.c_uint8),
        ("has_tail", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 2),
    ]


class _CTc2SmDims(ctypes.Structure):
    _fields_ = [
        ("L", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("c_s", ctypes.c_uint32),
        ("c_z", ctypes.c_uint32),
        ("num_head", ctypes.c_uint32),
        ("use_dropout", ctypes.c_uint8),
        ("stop_rot_gradient", ctypes.c_uint8),
        ("rec0_bb_only", ctypes.c_uint8),
        ("save_for_bwd", ctypes.c_uint8),
        ("use_bf16_pair_cache", ctypes.c_uint8),
        ("use_tf32_gemm", ctypes.c_uint8),
        ("has_scalar_bias", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("eps", ctypes.c_float),
        ("position_scale", ctypes.c_float),
    ]


class _CTc2SmSizes(ctypes.Structure):
    _fields_ = [
        ("weight_slab_bytes", ctypes.c_uint64),
        ("tape_bytes", ctypes.c_uint64),
        ("scratch_bytes", ctypes.c_uint64),
        ("cublas_ws_bytes", ctypes.c_uint64),
    ]

_ALLOWED_PAIR_BLOCK_KEYS = frozenset(("tm_out", "tm_in", "ta_start", "ta_end"))
_UNSUPPORTED_EVO_BLOCK_KEYS = frozenset(("opm", "msa_row", "msa_col", "msa_trans", "pair_trans"))
_DEFAULT_RESIDENT_MODELS = 5
_EXPECTED_CORE_API_VERSION = 3
_XLA_ALIGN_PAD_BYTES = 256  # TC2_CACHE_ALIGN slack for 128B-aligned XLA (< 0.6.2) internal temps.


def _parse_version_tuple(version: str | None) -> tuple[int, int, int] | None:
    if not isinstance(version, str):
        return None
    parts = version.strip().split(".")
    if len(parts) < 2:
        return None
    out: list[int] = []
    for idx, part in enumerate(parts[:3]):
        digits = "".join(itertools.takewhile(str.isdigit, part))
        if not digits:
            if idx < 2:
                return None
            out.append(0)
        else:
            out.append(int(digits))
    while len(out) < 3:
        out.append(0)
    return out[0], out[1], out[2]


def _jaxlib_needs_align_pad() -> bool:
    """Return True only when running on jaxlib < 0.6.2 (0.5.x–0.6.1 128B XLA internal-temp workaround).

    XLA GPU internal allocation alignment was 128B in jaxlib 0.5.x–0.6.1 and changed
    to 256B starting in jaxlib 0.6.2, so adding +256B slack to traced weight slabs on
    jaxlib >= 0.6.2 is unnecessary and causes slice_evo_slab_blocks() to reject them.
    Override explicitly via AFM_SLAB_ALIGN_PAD=0|1.
    """
    override = os.environ.get("AFM_SLAB_ALIGN_PAD", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    for mod_name in ("jaxlib", "jax"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        try:
            ver = object.__getattribute__(mod, "__dict__").get("__version__")
        except Exception:
            ver = None
        vt = _parse_version_tuple(ver)
        if vt is not None:
            return vt < (0, 6, 2)
    return False


def _is_in_jax_trace() -> bool:
    trace_ctx = getattr(getattr(jax, "core", None), "trace_ctx", None)
    trace = getattr(trace_ctx, "trace", None)
    if trace is not None and type(trace).__name__ != "EvalTrace":
        return True
    return False


def _slab_pad_bytes(args: Sequence[Any]) -> int:
    """Pad weight slabs by 256B only when tracing inside JIT/vmap on jaxlib < 0.6.2 (0.5.x–0.6.1).

    Eager/host-packed slabs and jaxlib >= 0.6.2 traced slabs allocate exact-size
    256B-aligned top-level GPU buffers so zero-copy slicing and MXFP8 prep stay exact.
    """
    return (
        _XLA_ALIGN_PAD_BYTES
        if (_jaxlib_needs_align_pad() and (any(_is_jax_tracer(a) for a in args) or _is_in_jax_trace()))
        else 0
    )

_TM_KEYS_BF16 = ("wp", "bp", "wg", "bg", "wo", "bo", "wgo", "bgo")
_TM_KEYS_F32 = ("gi", "bi", "go", "bo_ln")
_TA_KEYS_BF16 = ("wq", "wk", "wv", "wg", "wb", "gb", "wo", "bo")
_TA_KEYS_F32 = ("gamma", "beta")


def _ensure_core_api_version(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "afm_core_api_version"):
        raise RuntimeError(
            "Loaded core DSO is missing afm_core_api_version(); "
            f"expected API version {_EXPECTED_CORE_API_VERSION}."
        )
    lib.afm_core_api_version.argtypes = []
    lib.afm_core_api_version.restype = ctypes.c_uint32
    got = int(lib.afm_core_api_version())
    if got != _EXPECTED_CORE_API_VERSION:
        raise RuntimeError(
            f"Incompatible core DSO API version: got {got}, "
            f"expected {_EXPECTED_CORE_API_VERSION}."
        )


def _target_cuda_device():
    default_dev = getattr(jax.config, "jax_default_device", None)
    if default_dev is not None and getattr(default_dev, "platform", None) == "gpu":
        return default_dev
    try:
        devs = jax.devices("cuda")
        if devs:
            return devs[0]
    except Exception:
        pass
    return None


def _gpu_device_for_ordinal(dev_ord: int):
    try:
        devs = jax.devices("gpu")
    except Exception:
        try:
            devs = jax.devices("cuda")
        except Exception:
            return None
    for d in devs:
        if _target_cuda_ordinal(d) == int(dev_ord):
            return d
    return None


def _target_cuda_ordinal(dev: Any) -> int:
    if dev is None:
        return 0
    for attr in ("local_hardware_id", "id"):
        val = getattr(dev, attr, None)
        if val is not None:
            return int(val)
    return 0


def _active_cc_and_ordinal(
    cc: tuple[int, int] | None = None,
    device_ordinal: int | None = None,
) -> tuple[tuple[int, int], int, str]:
    from ariax_formers.core import cuda_env as _accel_cuda

    if cc is None:
        cc = _accel_cuda.cuda_compute_capability()
    if device_ordinal is None:
        device_ordinal = _target_cuda_ordinal(_target_cuda_device())
    arch_tag, _ = trunk_build.arch_flags(cc)
    return cc, int(device_ordinal), arch_tag


def _scoped_target_name(base: str, arch_tag: str, dev_ord: int, *, cmd: bool = False) -> str:
    suffix = "_cmd" if cmd else ""
    return f"{base}_{arch_tag}_d{dev_ord}{suffix}"


def _is_jax_tracer(x: Any) -> bool:
    for mod in (getattr(jax, "core", None), getattr(getattr(jax, "extend", None), "core", None)):
        tracer_cls = getattr(mod, "Tracer", None) if mod is not None else None
        if tracer_cls is not None and isinstance(x, tracer_cls):
            return True
    return False


def ensure_trunk_registered(
    cc: tuple[int, int] | None = None,
    *,
    device_ordinal: int | None = None,
    cmdbuf: bool = True,
    force_rebuild: bool = False,
) -> tuple[ctypes.CDLL, str, int]:
    """Build (cached), load under RTLD_LOCAL, warm up, and register XLA FFI targets."""
    from ariax_formers.core import cuda_env as _accel_cuda

    cc, dev_ord, arch_tag = _active_cc_and_ordinal(cc, device_ordinal)
    key = (arch_tag, dev_ord)
    with _REGISTER_LOCK:
        lib = _LIBS.get(key)
        ffi_lib = _FFI_LIBS.get(key)
        if lib is None or ffi_lib is None or force_rebuild:
            _accel_cuda._preload_nvidia_pip_libs()
            core_so, ffi_so = trunk_build.build_trunk_libs(cc=cc, force=force_rebuild)
            lib, ffi_lib = trunk_build.load_trunk_libs(core_so, ffi_so)
            _ensure_core_api_version(lib)
            lib.tc2_trunk_warmup.argtypes = []
            lib.tc2_trunk_warmup.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_warmup_dev"):
                lib.tc2_trunk_warmup_dev.argtypes = [ctypes.c_int]
                lib.tc2_trunk_warmup_dev.restype = ctypes.c_int
            lib.tc2_trunk_meta.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.tc2_trunk_meta.restype = ctypes.c_int
            lib.tc2_trunk_extra_scratch_bytes.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
            lib.tc2_trunk_extra_scratch_bytes.restype = ctypes.c_uint64
            lib.tc2_trunk_weight_slab_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            lib.tc2_trunk_weight_slab_bytes.restype = ctypes.c_uint64
            if hasattr(lib, "tc2_trunk_tmpl64_layout"):
                lib.tc2_trunk_tmpl64_layout.argtypes = [
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(_CTc2Tmpl64TapeLayout),
                ]
                lib.tc2_trunk_tmpl64_layout.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_extra_msa_plan_sizes"):
                lib.tc2_trunk_extra_msa_plan_sizes.argtypes = [
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.tc2_trunk_extra_msa_plan_sizes.restype = ctypes.c_int
            if hasattr(lib, "afm_core_extra_msa_plan_sizes_v2"):
                lib.afm_core_extra_msa_plan_sizes_v2.argtypes = [
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.afm_core_extra_msa_plan_sizes_v2.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_sm_query_sizes"):
                lib.tc2_trunk_sm_query_sizes.argtypes = [
                    ctypes.POINTER(_CTc2SmDims), ctypes.POINTER(_CTc2SmSizes),
                ]
                lib.tc2_trunk_sm_query_sizes.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_ext_tape_reserve"):
                lib.tc2_trunk_ext_tape_reserve.argtypes = [
                    ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64,
                    ctypes.c_uint64, ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.tc2_trunk_ext_tape_reserve.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_ext_tape_query"):
                lib.tc2_trunk_ext_tape_query.argtypes = [
                    ctypes.c_int, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.tc2_trunk_ext_tape_query.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_ext_tape_release"):
                lib.tc2_trunk_ext_tape_release.argtypes = [ctypes.c_int, ctypes.c_uint32]
                lib.tc2_trunk_ext_tape_release.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_ext_tape_release_all"):
                lib.tc2_trunk_ext_tape_release_all.argtypes = []
                lib.tc2_trunk_ext_tape_release_all.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_mxfp8_cache_prepare"):
                lib.tc2_trunk_mxfp8_cache_prepare.argtypes = [
                    ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p,
                ]
                lib.tc2_trunk_mxfp8_cache_prepare.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_mxfp8_cache_release"):
                lib.tc2_trunk_mxfp8_cache_release.argtypes = [
                    ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64,
                ]
                lib.tc2_trunk_mxfp8_cache_release.restype = ctypes.c_int
            if hasattr(lib, "tc2_trunk_mxfp8_cache_release_all"):
                lib.tc2_trunk_mxfp8_cache_release_all.argtypes = []
                lib.tc2_trunk_mxfp8_cache_release_all.restype = ctypes.c_int
            for _cnt_sym in (
                "tc2_trunk_mxfp8_quant_call_count",
                "tc2_trunk_mxfp8_cache_entry_count",
                "tc2_trunk_mxfp8_cache_bytes",
            ):
                if hasattr(lib, _cnt_sym):
                    fn = getattr(lib, _cnt_sym)
                    fn.argtypes = []
                    fn.restype = ctypes.c_uint64
            _LIBS[key] = lib
            _FFI_LIBS[key] = ffi_lib
            _CORE_SO_PATHS[key] = core_so
            _SO_PATHS[key] = ffi_so
            _WARMED.discard(key)
            _BLAS_WARMED.discard(key)
            _AUX_WARMED.discard(key)
            _FP8_WARMED.discard(key)
            _WARMED_ENGINES.pop(key, None)
            _CAPTURE_READY.discard(key)
            _CPU_MOCK_CMD_READY.discard(key)
            _CMDBUF_UNSUPPORTED.discard(key)

            for base_name, sym in _PAIR_TARGETS:
                target_name = _scoped_target_name(base_name, arch_tag, dev_ord, cmd=False)
                fn = getattr(ffi_lib, sym)
                jax.ffi.register_ffi_target(
                    target_name, jax.ffi.pycapsule(fn), platform="CUDA"
                )
                trunk_build.register_runtime_op(arch_tag, dev_ord, target_name, ffi_so)

        # Always warm CUDA kernels & cuBLAS handles once per (arch, device), even when cmdbuf=False!
        # Also re-run warmup when BC2_CUDA_FP8 flips 0 -> 1 in-process before selecting _cmd targets.
        want_fp8 = fp8_enabled()
        if key not in _WARMED or (want_fp8 and key not in _FP8_WARMED):
            if hasattr(lib, "tc2_trunk_warmup_dev"):
                st = int(lib.tc2_trunk_warmup_dev(int(dev_ord)))
            else:
                st = int(lib.tc2_trunk_warmup())
            if st != trunk_build.TC2_OK:
                raise RuntimeError(f"tc2_trunk_warmup failed with status {st}")
            _WARMED.add(key)
            if want_fp8:
                _FP8_WARMED.add(key)
                _WARMED_ENGINES.setdefault(key, set()).add("fp8")
            try:
                from ariax_formers.core import backends as _afm_backends

                gpu_name = ""
                try:
                    _dev = _gpu_device_for_ordinal(dev_ord)
                    if _dev is not None:
                        gpu_name = str(getattr(_dev, "device_kind", "") or "")
                except Exception:
                    pass
                det = _afm_backends.format_cuda_device_detail(gpu_name, arch_tag) or f"JAX {arch_tag}"
                _afm_backends.emit_startup_banner("cuda", det)
            except Exception:
                pass

        # Eagerly warm W3B-2 ScopedCublas BEFORE registering COMMAND_BUFFER_COMPATIBLE targets.
        # Execute concretely on the requested GPU device under ensure_compile_time_eval();
        # disable capture if the result is still a Tracer, and propagate real runtime failures.
        need_main = (arch_tag != "sm90a")
        need_aux = bool(native_aux_enabled() or native_sm_enabled())
        target_dev = _gpu_device_for_ordinal(dev_ord)
        if (
            target_dev is not None
            and (
                (need_main and key not in _BLAS_WARMED)
                or (need_aux and key not in _AUX_WARMED)
            )
        ):
            in_trace = False
            try:
                with jax.ensure_compile_time_eval():
                    with jax.default_device(target_dev):
                        if need_main and key not in _BLAS_WARMED:
                            wb_name = _scoped_target_name("tc2_trunk_warmup_blas", arch_tag, dev_ord, cmd=False)
                            ws = jax.ffi.ffi_call(
                                wb_name,
                                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                                vmap_method="sequential",
                            )()
                            if _is_jax_tracer(ws):
                                in_trace = True
                            else:
                                ws = jax.device_put(ws, target_dev)
                                if _is_jax_tracer(ws):
                                    in_trace = True
                                else:
                                    jax.block_until_ready(ws)
                                    _BLAS_WARMED.add(key)
                                    _WARMED_ENGINES.setdefault(key, set()).add("main")
                            del ws
                        if not in_trace and need_aux and key not in _AUX_WARMED:
                            wa_name = _scoped_target_name("tc2_trunk_warmup_aux", arch_tag, dev_ord, cmd=False)
                            ws2 = jax.ffi.ffi_call(
                                wa_name,
                                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                                vmap_method="sequential",
                            )()
                            if _is_jax_tracer(ws2):
                                in_trace = True
                            else:
                                ws2 = jax.device_put(ws2, target_dev)
                                if _is_jax_tracer(ws2):
                                    in_trace = True
                                else:
                                    jax.block_until_ready(ws2)
                                    _AUX_WARMED.add(key)
                                    _WARMED_ENGINES.setdefault(key, set()).update(("aux", "sm"))
                            del ws2
            except Exception as exc:
                msg = str(exc).lower()
                if (
                    "tracer" in type(exc).__name__.lower()
                    or "trace" in msg
                    or "inside a jit" in msg
                    or "abstract" in msg
                    or "compile_time_eval" in msg
                    or "concretization" in msg
                ):
                    in_trace = True
                else:
                    raise
            if in_trace:
                cmdbuf = False

        _gpu_warmed = (
            target_dev is not None
            and (not need_main or "main" in _WARMED_ENGINES.get(key, ()))
            and (not need_aux or {"aux", "sm"}.issubset(_WARMED_ENGINES.get(key, ())))
            and (not want_fp8 or "fp8" in _WARMED_ENGINES.get(key, ()))
        )
        _cpu_mock_reg = (target_dev is None and jax.default_backend() != "gpu" and key in _WARMED)
        if (
            cmdbuf
            and key not in _CMDBUF_UNSUPPORTED
            and ((_gpu_warmed and key not in _CAPTURE_READY) or (_cpu_mock_reg and key not in _CPU_MOCK_CMD_READY))
        ):
            from jaxlib import xla_client

            ffi_so = _SO_PATHS[key]
            ffi_lib = _FFI_LIBS[key]
            cmd_traits = getattr(
                getattr(xla_client, "CustomCallTargetTraits", None),
                "COMMAND_BUFFER_COMPATIBLE",
                None,
            )
            if cmd_traits is None:
                _CMDBUF_UNSUPPORTED.add(key)
            else:
                try:
                    for base_name, sym in _PAIR_TARGETS:
                        target_name = _scoped_target_name(base_name, arch_tag, dev_ord, cmd=True)
                        fn = getattr(ffi_lib, sym)
                        jax.ffi.register_ffi_target(
                            target_name,
                            jax.ffi.pycapsule(fn),
                            platform="CUDA",
                            traits=cmd_traits,
                        )
                        trunk_build.register_runtime_op(arch_tag, dev_ord, target_name, ffi_so)
                except Exception as exc:
                    msg = str(exc).lower()
                    if (
                        "custom call traits" in msg
                        or "custom_call_traits" in msg
                        or "command_buffer" in msg
                        or ("traits" in msg and "not supported" in msg)
                    ):
                        # Older PJRT plugins (e.g. jaxlib 0.5.3) lack custom-call
                        # COMMAND_BUFFER_COMPATIBLE traits; fall back to non-_cmd targets.
                        _CMDBUF_UNSUPPORTED.add(key)
                    else:
                        raise
                else:
                    # Only mark _CAPTURE_READY after concrete GPU warmup succeeds for all enabled engines.
                    if _gpu_warmed:
                        _CAPTURE_READY.add(key)
                        _CPU_MOCK_CMD_READY.discard(key)
                    else:
                        _CPU_MOCK_CMD_READY.add(key)

        return lib, arch_tag, dev_ord


def trunk_meta(num_blocks: int = 48, cc: tuple[int, int] | None = None) -> dict[str, int]:
    """Query ABI version, arch_id, fusion_caps, slab_bytes, and SM count from the loaded DSO."""
    lib, arch_tag, _ = ensure_trunk_registered(cc=cc, cmdbuf=False)
    aid = trunk_build.ARCH_IDS[arch_tag]
    abi_v = ctypes.c_uint32()
    out_aid = ctypes.c_uint32()
    caps = ctypes.c_uint64()
    slab_b = ctypes.c_uint64()
    nsms = ctypes.c_int32()
    st = int(lib.tc2_trunk_meta(
        aid, int(num_blocks),
        ctypes.byref(abi_v), ctypes.byref(out_aid),
        ctypes.byref(caps), ctypes.byref(slab_b), ctypes.byref(nsms),
    ))
    if st != trunk_build.TC2_OK:
        raise RuntimeError(f"tc2_trunk_meta failed with status {st}")
    return {
        "abi_version": int(abi_v.value),
        "arch_id": int(out_aid.value),
        "arch_tag": arch_tag,
        "fusion_caps": int(caps.value),
        "slab_bytes": int(slab_b.value),
        "num_sms": int(nsms.value),
    }


def _target_name(base: str, *, arch_tag: str, dev_ord: int, cmdbuf: bool) -> str:
    k = (arch_tag, dev_ord)
    is_gpu = jax.default_backend() == "gpu"
    fp8_ok = (not fp8_enabled()) or (k in _FP8_WARMED)
    use_cmd = bool(
        cmdbuf and fp8_ok and k not in _CMDBUF_UNSUPPORTED and (
            k in _CAPTURE_READY
            or (k in _CPU_MOCK_CMD_READY and not is_gpu)
        )
    )
    return _scoped_target_name(base, arch_tag, dev_ord, cmd=use_cmd)


def _extract_tm_block(d: Mapping[str, Any]) -> dict[str, jax.Array]:
    if "wp" in d:
        return {
            **{k: jnp.asarray(d[k], jnp.bfloat16) for k in _TM_KEYS_BF16},
            **{k: jnp.asarray(d[k], jnp.float32) for k in _TM_KEYS_F32},
        }
    # Haiku TriangleMultiplication layout (fused or unfused).
    if "projection" in d:
        ln_in = d["left_norm_input"]
        ln_out = d["center_norm"]
        wp = jnp.asarray(d["projection"]["weights"], jnp.bfloat16).T
        bp = jnp.asarray(d["projection"]["bias"], jnp.bfloat16)
        wg = jnp.asarray(d["gate"]["weights"], jnp.bfloat16).T
        bg = jnp.asarray(d["gate"]["bias"], jnp.bfloat16)
    else:
        ln_in = d["layer_norm_input"]
        ln_out = d["center_layer_norm"]
        wp = jnp.concatenate([d["left_projection"]["weights"], d["right_projection"]["weights"]], axis=1).astype(jnp.bfloat16).T
        bp = jnp.concatenate([d["left_projection"]["bias"], d["right_projection"]["bias"]], axis=0).astype(jnp.bfloat16)
        wg = jnp.concatenate([d["left_gate"]["weights"], d["right_gate"]["weights"]], axis=1).astype(jnp.bfloat16).T
        bg = jnp.concatenate([d["left_gate"]["bias"], d["right_gate"]["bias"]], axis=0).astype(jnp.bfloat16)
    return {
        "wp": wp, "bp": bp, "wg": wg, "bg": bg,
        "wo": jnp.asarray(d["output_projection"]["weights"], jnp.bfloat16).T,
        "bo": jnp.asarray(d["output_projection"]["bias"], jnp.bfloat16),
        "wgo": jnp.asarray(d["gating_linear"]["weights"], jnp.bfloat16).T,
        "bgo": jnp.asarray(d["gating_linear"]["bias"], jnp.bfloat16),
        "gi": jnp.asarray(ln_in["scale"], jnp.float32),
        "bi": jnp.asarray(ln_in["offset"], jnp.float32),
        "go": jnp.asarray(ln_out["scale"], jnp.float32),
        "bo_ln": jnp.asarray(ln_out["offset"], jnp.float32),
    }


def _extract_ta_block(d: Mapping[str, Any]) -> dict[str, jax.Array]:
    if "wq" in d:
        return {
            **{k: jnp.asarray(d[k], jnp.bfloat16) for k in _TA_KEYS_BF16},
            **{k: jnp.asarray(d[k], jnp.float32) for k in _TA_KEYS_F32},
        }
    attn = d["attention"]
    ln = d["query_norm"]
    return {
        "wq": jnp.asarray(attn["query_w"], jnp.bfloat16).reshape((128, 128)).T,
        "wk": jnp.asarray(attn["key_w"], jnp.bfloat16).reshape((128, 128)).T,
        "wv": jnp.asarray(attn["value_w"], jnp.bfloat16).reshape((128, 128)).T,
        "wg": jnp.asarray(attn["gating_w"], jnp.bfloat16).reshape((128, 128)).T,
        "wb": jnp.asarray(d["feat_2d_weights"], jnp.bfloat16).T,
        "gb": jnp.asarray(attn["gating_b"], jnp.bfloat16).reshape((128,)),
        "wo": jnp.asarray(attn["output_w"], jnp.bfloat16).reshape((128, 128)).T,
        "bo": jnp.asarray(attn["output_b"], jnp.bfloat16),
        "gamma": jnp.asarray(ln["scale"], jnp.float32),
        "beta": jnp.asarray(ln["offset"], jnp.float32),
    }


def _hash_slab_args(arch_tag: str, num_blocks: int, args: Sequence[jax.Array]) -> int:
    h = hashlib.sha256()
    h.update(f"tc2_slab|{arch_tag}|{num_blocks}".encode())
    for a in args:
        raw = a.view(jnp.uint16) if a.dtype == jnp.bfloat16 else a
        h.update(np.asarray(raw).tobytes())
    return int.from_bytes(h.digest()[:8], "little")


def pack_evoformer_weight_slab(
    blocks_params: Sequence[Mapping[str, Any]],
    *,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = False,
    fingerprint_u64: int | None = None,
    fingerprint_lo: int | None = None,
    fingerprint_hi: int | None = None,
) -> jax.Array:
    """Pack 1..48 Evoformer pair blocks into one immutable 256B-aligned JAX uint8[slab_bytes] buffer."""
    num_blocks = len(blocks_params)
    if num_blocks < 1 or num_blocks > trunk_build.TC2_MAX_EVOFORMER_BLOCKS:
        raise ValueError(f"num_blocks={num_blocks} out of range [1, 48]")
    for b_idx, blk in enumerate(blocks_params):
        evo_non_none = [k for k in _UNSUPPORTED_EVO_BLOCK_KEYS if blk.get(k) is not None]
        if evo_non_none:
            raise NotImplementedError(
                f"Block {b_idx} supplies OPM/MSA/PT weights {evo_non_none}, unsupported in pair-only weight slab packer (use pack_full_evoformer_weight_slab)"
            )
        extra_keys = [k for k, v in blk.items() if k not in _ALLOWED_PAIR_BLOCK_KEYS and v is not None]
        if extra_keys:
            raise ValueError(f"Block {b_idx} contains unexpected non-None keys: {extra_keys}")
        missing = [k for k in _ALLOWED_PAIR_BLOCK_KEYS if k not in blk]
        if missing:
            raise ValueError(f"Block {b_idx} missing required pair keys: {missing}")

    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    slab_bytes = int(lib.tc2_trunk_weight_slab_bytes(aid, num_blocks))

    def _stack(sub: str, keys: tuple[str, ...], extractor: Callable[[Mapping[str, Any]], dict[str, jax.Array]]):
        per_blk = [extractor(b[sub]) for b in blocks_params]
        return [jnp.stack([p[k] for p in per_blk], axis=0) for k in keys]

    args = [
        *_stack("tm_out", (*_TM_KEYS_BF16, *_TM_KEYS_F32), _extract_tm_block),
        *_stack("tm_in", (*_TM_KEYS_BF16, *_TM_KEYS_F32), _extract_tm_block),
        *_stack("ta_start", (*_TA_KEYS_BF16, *_TA_KEYS_F32), _extract_ta_block),
        *_stack("ta_end", (*_TA_KEYS_BF16, *_TA_KEYS_F32), _extract_ta_block),
    ]
    if fingerprint_lo is not None or fingerprint_hi is not None:
        if fingerprint_lo is None or fingerprint_hi is None:
            raise ValueError("Specify both fingerprint_lo and fingerprint_hi together")
        fp_lo = np.int32(np.uint32(int(fingerprint_lo) & 0xFFFFFFFF))
        fp_hi = np.int32(np.uint32(int(fingerprint_hi) & 0xFFFFFFFF))
    elif fingerprint_u64 is not None:
        fp_lo = np.int32(np.uint32(int(fingerprint_u64) & 0xFFFFFFFF))
        fp_hi = np.int32(np.uint32((int(fingerprint_u64) >> 32) & 0xFFFFFFFF))
    elif any(_is_jax_tracer(a) for a in args):
        # Avoid TracerArrayConversionError under jax.jit / jax.vmap; caller may pass explicit fingerprint_u64/lo/hi.
        fp_lo = np.int32(0)
        fp_hi = np.int32(0)
    else:
        fp_u64 = _hash_slab_args(arch_tag, num_blocks, args)
        fp_lo = np.int32(np.uint32(fp_u64 & 0xFFFFFFFF))
        fp_hi = np.int32(np.uint32((fp_u64 >> 32) & 0xFFFFFFFF))

    tname = _target_name("tc2_trunk_pack_slab", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    call = jax.ffi.ffi_call(
        tname,
        jax.ShapeDtypeStruct((slab_bytes + _slab_pad_bytes(args),), jnp.uint8),
        vmap_method="sequential",
    )
    return _record_slab_kind(call(
        *args,
        arch_id=np.int32(aid),
        num_blocks=np.int32(num_blocks),
        fp_lo=fp_lo,
        fp_hi=fp_hi,
    ), 0)


def _dummy_keep_and_kr(num_blocks: int, L: int) -> tuple[jax.Array, jax.Array]:
    return (
        jnp.ones((num_blocks, 4, L, 128), dtype=jnp.uint8),
        jnp.asarray([1.0], dtype=jnp.float32),
    )


def _cuda_mem_get_info(dev_ord: int | None = None) -> tuple[int, int] | None:
    """Query live (free_bytes, total_bytes) via libcuda cuMemGetInfo_v2 (optionally for dev_ord)."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        free_b = ctypes.c_size_t()
        total_b = ctypes.c_size_t()
        fn = getattr(libcuda, "cuMemGetInfo_v2", None) or getattr(libcuda, "cuMemGetInfo", None)
        if fn is None:
            return None
        fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        fn.restype = ctypes.c_int

        pushed_ctx = False
        retained_dev: ctypes.c_int | None = None
        cu_dev_release = None
        cu_ctx_pop = None
        if dev_ord is not None:
            cu_ctx_get_dev = getattr(libcuda, "cuCtxGetDevice", None)
            cu_dev_get = getattr(libcuda, "cuDeviceGet", None)
            cu_pctx_ret = getattr(libcuda, "cuDevicePrimaryCtxRetain", None)
            cu_pctx_rel = getattr(libcuda, "cuDevicePrimaryCtxRelease_v2", None) or getattr(
                libcuda, "cuDevicePrimaryCtxRelease", None
            )
            cu_ctx_push = getattr(libcuda, "cuCtxPushCurrent_v2", None) or getattr(
                libcuda, "cuCtxPushCurrent", None
            )
            cu_ctx_pop = getattr(libcuda, "cuCtxPopCurrent_v2", None) or getattr(
                libcuda, "cuCtxPopCurrent", None
            )
            if cu_ctx_get_dev is not None:
                cu_ctx_get_dev.argtypes = [ctypes.POINTER(ctypes.c_int)]
                cu_ctx_get_dev.restype = ctypes.c_int
                cur = ctypes.c_int(-1)
                rc_cur = int(cu_ctx_get_dev(ctypes.byref(cur)))
                if rc_cur != 0 or int(cur.value) != int(dev_ord):
                    if not (cu_dev_get and cu_pctx_ret and cu_pctx_rel and cu_ctx_push and cu_ctx_pop):
                        return None
                    target_dev = ctypes.c_int(0)
                    cu_dev_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
                    cu_dev_get.restype = ctypes.c_int
                    if int(cu_dev_get(ctypes.byref(target_dev), int(dev_ord))) != 0:
                        return None
                    ctx = ctypes.c_void_p()
                    cu_pctx_ret.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
                    cu_pctx_ret.restype = ctypes.c_int
                    if int(cu_pctx_ret(ctypes.byref(ctx), target_dev)) != 0 or not ctx.value:
                        return None
                    retained_dev = target_dev
                    cu_dev_release = cu_pctx_rel
                    cu_ctx_push.argtypes = [ctypes.c_void_p]
                    cu_ctx_push.restype = ctypes.c_int
                    if int(cu_ctx_push(ctx)) != 0:
                        cu_pctx_rel.argtypes = [ctypes.c_int]
                        cu_pctx_rel.restype = ctypes.c_int
                        cu_pctx_rel(target_dev)
                        return None
                    pushed_ctx = True
        try:
            if int(fn(ctypes.byref(free_b), ctypes.byref(total_b))) == 0 and int(total_b.value) > 0:
                return int(free_b.value), int(total_b.value)
        finally:
            if pushed_ctx and cu_ctx_pop is not None:
                popped = ctypes.c_void_p()
                cu_ctx_pop.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
                cu_ctx_pop.restype = ctypes.c_int
                cu_ctx_pop(ctypes.byref(popped))
            if retained_dev is not None and cu_dev_release is not None:
                cu_dev_release.argtypes = [ctypes.c_int]
                cu_dev_release.restype = ctypes.c_int
                cu_dev_release(retained_dev)
    except Exception:
        pass
    return None


def _same_process_ext_mapped_bytes(
    dev_ord: int,
    slots: tuple[int, ...] | None = None,
) -> int:
    """Return bytes already mapped in this process's external tape pool for the given device/slots."""
    eff_slots = (_EXT_TAPE_SLOT_MAIN, _EXT_TAPE_SLOT_EXTRA) if slots is None else slots
    if not eff_slots:
        return 0
    with _REGISTER_LOCK:
        libs = [lib for (_arch, d), lib in _LIBS.items() if int(d) == int(dev_ord)]
    if not libs:
        return 0
    by_slot: dict[int, int] = {}
    seen: set[int] = set()
    for lib in libs:
        if id(lib) in seen:
            continue
        seen.add(id(lib))
        for slot in eff_slots:
            info = _ext_tape_query_raw(lib, int(dev_ord), int(slot))
            if info is not None:
                s_i = int(slot)
                by_slot[s_i] = max(by_slot.get(s_i, 0), max(0, int(info["mapped_bytes"])))
    return sum(by_slot.values())


def _resolve_vram_budget(
    *,
    preset: int,
    total_vram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    reclaim_slots: tuple[int, ...] = (),
    dev_ord: int | None = None,
) -> tuple[int, int]:
    if total_vram_bytes is not None:
        tot = int(total_vram_bytes)
        free = int(free_vram_bytes) if free_vram_bytes is not None else tot
        return tot, free
    dev = _target_cuda_device() if dev_ord is None else _gpu_device_for_ordinal(dev_ord)
    if dev is not None:
        stats = dev.memory_stats() or {}
        limit = int(stats.get("bytes_limit") or 0)
        in_use = int(stats.get("bytes_in_use") or 0)
        pool_bytes = int(stats.get("pool_bytes") or 0)
        # The tracing thread's current context may select a different T2Z layout than the FFI device.
        mem_info = _cuda_mem_get_info(dev_ord) if dev_ord is not None else _cuda_mem_get_info()
        reclaim = 0
        if reclaim_slots and mem_info is not None and free_vram_bytes is None:
            eff_ord = _target_cuda_ordinal(dev) if dev_ord is None else int(dev_ord)
            reclaim = _same_process_ext_mapped_bytes(eff_ord, reclaim_slots)
        if limit > 0:
            # Report physical total VRAM alongside the JAX pool free budget so the planner's
            # 0.75 * total_vram cap never double-discounts when JAX's bytes_limit is already 0.75x.
            # Clamp auto-computed free to >= 1 because free_vram_bytes==0 is the C ABI sentinel
            # meaning "unspecified (use total_vram)".
            tot = max(limit, int(mem_info[1])) if mem_info is not None else limit
            eff_limit = limit
            if reclaim > 0 and mem_info is not None:
                frac = _xla_mem_fraction() or 0.75
                frac_cap = int(tot * frac)
                eff_limit = min(frac_cap, max(limit, in_use + int(mem_info[0]) + reclaim))
            if free_vram_bytes is not None:
                free = int(free_vram_bytes)
            else:
                free = max(1, eff_limit - in_use)
                prealloc_off = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").strip().lower() in (
                    "0", "false", "no", "off",
                )
                if prealloc_off and mem_info is not None:
                    # Under XLA_PYTHON_CLIENT_PREALLOCATE=false with default BFC, bytes_limit is
                    # not reserved upfront; clamp against actual CUDA free memory (+ any already-
                    # allocated BFC free pool + reclaimable same-process ext tape) so an external
                    # GPU tenant cannot cause tape OOM without starving warm trajectories.
                    bfc_free = max(0, min(pool_bytes, limit) - in_use) if pool_bytes > 0 else 0
                    phys_avail = int(mem_info[0]) + bfc_free + reclaim
                    # Reserve non-tape XLA activation/compile/CUDA headroom on physical free memory
                    # when XLA_PYTHON_CLIENT_PREALLOCATE=false so BFC cannot greedily plan a ~91%
                    # tape that beats headroom-safe External VMM and OOMs inside GPU_0_bfc.
                    xla_non_tape_reserve = max(int(3.0 * (1 << 30)), int(tot * 0.10))
                    free = max(1, min(free, max(1, phys_avail - xla_non_tape_reserve)))
            return tot, free
        if mem_info is not None:
            free_raw, total_raw = mem_info
            eff_free_raw = min(int(total_raw), int(free_raw) + reclaim)
            free = int(free_vram_bytes) if free_vram_bytes is not None else max(1, eff_free_raw)
            return total_raw, free
    if preset == trunk_build.TC2_TAPE_TIER_AUTO:
        raise RuntimeError(
            "Cannot resolve TC2_TAPE_TIER_AUTO without device VRAM stats; pass total_vram_bytes explicitly"
        )
    return 1024 << 30, 1024 << 30


_MULTI_STATE_COUNT: contextvars.ContextVar[int] = contextvars.ContextVar(
    "tc2_multi_state_count", default=1
)
_MULTI_STATE_LENGTHS: contextvars.ContextVar[tuple[int, ...]] = contextvars.ContextVar(
    "tc2_multi_state_lengths", default=()
)

# ---------------------------------------------------------------------------
# W14-4: External native CUDA tape pool (outside JAX BFC)
# ---------------------------------------------------------------------------

_EXT_TAPE_SLOT_MAIN = 0
_EXT_TAPE_SLOT_EXTRA = 1
_EXT_TAPE_MAX_SLOTS = 4
_EXT_TAPE_MAX_DEVICES = 16
_EXT_TAPE_VMM_ROUND_SLACK = 4 << 20
_EXT_TAPE_EXTRA_MIN_BYTES = 256 << 20
_EXT_TAPE_OLSE_BIT = 0x08
_EXT_TAPE_SAVE_T2L_OLSE = trunk_build.TC2_SAVE_MASK_T2_LITE | _EXT_TAPE_OLSE_BIT
_EXT_TAPE_SAVE_T3TM_OLSE = trunk_build.TC2_SAVE_MASK_T3_TM | _EXT_TAPE_OLSE_BIT
_EXT_TAPE_LOCK = threading.RLock()
_EXT_TRACE_LOCK = threading.RLock()
_EXT_TAPE_LAST_ADDR: dict[tuple[str, int, int], tuple[int, int]] = {}
_EXT_TAPE_LAST_PLAN: dict[str, Any] = {"used": False, "reason": "uncalled"}
_EXT_TRACE_IN_FLIGHT: weakref.WeakKeyDictionary[Any, set[tuple[int, int]]] = weakref.WeakKeyDictionary()


class _ExtSlotState:
    __slots__ = ("lock", "owners", "in_release", "in_reserve", "gen")

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.owners: set[int] = set()
        self.in_release = False
        self.in_reserve = 0
        self.gen = 0


_EXT_TAPE_OWNER_LOCK = threading.RLock()
_EXT_TAPE_SLOT_CREATE_LOCK = threading.RLock()
_EXT_TAPE_SLOT_STATES: dict[tuple[str, int, int], _ExtSlotState] = {}
_EXT_TAPE_OWNERS: dict[tuple[str, int, int], set[int]] = {}
_EXT_TAPE_NEXT_TOKEN = 0
_SLAB_EXT_META_BY_ID: dict[int, tuple[weakref.ReferenceType[Any], tuple[str, int, int]]] = {}


def _get_ext_slot_state(key: tuple[str, int, int]) -> _ExtSlotState:
    st = _EXT_TAPE_SLOT_STATES.get(key)
    if st is not None:
        return st
    new_st = _ExtSlotState()
    with _EXT_TAPE_SLOT_CREATE_LOCK:
        st = _EXT_TAPE_SLOT_STATES.get(key)
        if st is None:
            _EXT_TAPE_SLOT_STATES[key] = new_st
            return new_st
        return st


def _next_ext_owner_token() -> int:
    global _EXT_TAPE_NEXT_TOKEN
    with _EXT_TAPE_OWNER_LOCK:
        _EXT_TAPE_NEXT_TOKEN += 1
        return _EXT_TAPE_NEXT_TOKEN


def _is_jax_nonconcrete(x: Any) -> bool:
    """Return True for JAX tracers, ShapedArray/AbstractValue descriptors, and ShapeDtypeStruct."""
    if _is_jax_tracer(x):
        return True
    try:
        if isinstance(x, (jax.core.AbstractValue, jax.ShapeDtypeStruct)):
            return True
    except Exception:
        pass
    return False


def _slab_ext_owner_matches_device(
    slab: Any, raw_slab: Any, arch_tag: str, dev_ord: int, slot: int
) -> bool:
    """Reject external-tape reservation when a slab's recorded owner targets another device/arch."""
    owner = getattr(slab, "_ext_owner", None) if isinstance(slab, _NativeTrunkSlab) else None
    if owner is None and not _is_jax_nonconcrete(raw_slab):
        owner = _lookup_slab_ext_owner(raw_slab)
    if owner is None:
        return True
    return owner[0] == str(arch_tag) and int(owner[1]) == int(dev_ord) and int(owner[2]) == int(slot)


def _record_slab_ext_owner(slab: Any, ext_owner: tuple[str, int, int]) -> None:
    if slab is None or _is_jax_nonconcrete(slab):
        return
    oid = id(slab)

    def _cleanup(ref: weakref.ReferenceType[Any], k: int = oid) -> None:
        with _EXT_TAPE_OWNER_LOCK:
            cur = _SLAB_EXT_META_BY_ID.get(k)
            if cur is not None and cur[0] is ref:
                _SLAB_EXT_META_BY_ID.pop(k, None)

    try:
        ref = weakref.ref(slab, _cleanup)
    except TypeError:
        return
    entry = (ref, ext_owner)
    with _EXT_TAPE_OWNER_LOCK:
        _SLAB_EXT_META_BY_ID[oid] = entry


def _lookup_slab_ext_owner(slab: Any) -> tuple[str, int, int] | None:
    if slab is None or _is_jax_nonconcrete(slab):
        return None
    with _EXT_TAPE_OWNER_LOCK:
        cur = _SLAB_EXT_META_BY_ID.get(id(slab))
        if cur is not None and cur[0]() is slab:
            return cur[1]
    return None


def _validate_ext_owner_tuple(ext_owner: Any) -> tuple[str, int, int]:
    if not isinstance(ext_owner, tuple) or len(ext_owner) != 3:
        raise ValueError(f"Invalid ext_owner metadata: {ext_owner!r}")
    arch_tag, dev_ord, slot = ext_owner
    if not isinstance(arch_tag, str) or not arch_tag:
        raise ValueError(f"Invalid ext_owner arch_tag: {arch_tag!r}")
    if isinstance(dev_ord, bool) or not isinstance(dev_ord, (int, np.integer)):
        raise ValueError(f"Invalid ext_owner dev_ord: {dev_ord!r}")
    if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)):
        raise ValueError(f"Invalid ext_owner slot: {slot!r}")
    dev_i, slot_i = int(dev_ord), int(slot)
    _validate_ext_abi_args(dev_i, slot_i)
    return (arch_tag, dev_i, slot_i)


def _validate_concrete_slab_device(arr: Any, expected_dev_ord: int) -> int:
    """Validate concrete slab placement matches expected CUDA ordinal (fail closed on multi-GPU mismatch)."""
    exp = int(expected_dev_ord)
    if arr is None or _is_jax_nonconcrete(arr):
        return exp
    devs = None
    try:
        devs_fn = getattr(arr, "devices", None)
        if callable(devs_fn):
            devs = devs_fn()
        else:
            dev_attr = getattr(arr, "device", None)
            if dev_attr is not None:
                devs = (dev_attr() if callable(dev_attr) else dev_attr,)
    except Exception:
        devs = None
    if not devs:
        return exp
    ords: set[int] = set()
    gpu_ords: set[int] = set()
    for d in devs:
        plat = str(getattr(d, "platform", "") or "").lower()
        oid = _target_cuda_ordinal(d)
        ords.add(oid)
        if plat and plat != "cpu":
            gpu_ords.add(oid)
    if len(ords) > 1:
        raise ValueError(f"External tape slab spans multiple devices: {sorted(ords)} (expected {exp})")
    if gpu_ords:
        actual = next(iter(gpu_ords))
        if actual != exp:
            raise ValueError(
                f"External tape slab placed on device {actual}, expected reservation device {exp}"
            )
        return actual
    return exp


def _release_ext_slot_if_unowned(key: tuple[str, int, int], owner_token: int) -> None:
    """Release an external tape slot atomically when its last live owner is GC'd."""
    import sys

    state = _get_ext_slot_state(key)
    released_ok = False
    with state.lock:
        if owner_token not in state.owners:
            return
        state.owners.discard(owner_token)
        if state.owners:
            return
        with _EXT_TAPE_OWNER_LOCK:
            _EXT_TAPE_OWNERS.pop(key, None)
        if sys.is_finalizing() or state.in_release or state.in_reserve > 0:
            return
        state.in_release = True
        state.gen += 1
        try:
            arch_tag, dev_ord, slot = key
            with _EXT_TAPE_LOCK:
                tracked = key in _EXT_TAPE_LAST_ADDR
            with _REGISTER_LOCK:
                lib = _LIBS.get((arch_tag, dev_ord))
            if lib is None:
                if tracked:
                    with _EXT_TAPE_LOCK:
                        _EXT_TAPE_LAST_ADDR.pop(key, None)
                return
            info = None
            try:
                info = _ext_tape_query_raw(lib, dev_ord, slot)
            except Exception:
                info = None
            has_mapping = tracked or (
                info is not None
                and (int(info.get("mapped_bytes", 0)) > 0 or int(info.get("base_addr", 0)) > 0)
            )
            if not has_mapping:
                return
            try:
                if hasattr(lib, "tc2_trunk_ext_tape_release"):
                    st = int(lib.tc2_trunk_ext_tape_release(int(dev_ord), int(slot)))
                    if st == trunk_build.TC2_OK:
                        with _EXT_TAPE_LOCK:
                            _EXT_TAPE_LAST_ADDR.pop(key, None)
                        released_ok = True
            except Exception:
                pass
        finally:
            state.in_release = False
    # Drop cached executables holding the pre-release slot epoch outside all locks;
    # any user-retained Compiled executable also fails closed in C++ ext_tape_lookup.
    if released_ok and not sys.is_finalizing():
        try:
            jax.clear_caches()
        except Exception:
            pass


def _register_ext_tape_owner(slab: Any, arch_tag: str, dev_ord: int, slot: int) -> Any:
    """Attach a refcounted weakref.finalize owner token for (arch_tag, dev_ord, slot).

    Acquires only the per-slot RLock to insert the token BEFORE allocating weakref.finalize
    outside all locks, preventing both last-owner release races and cyclic-GC deadlocks.
    """
    if slab is None or _is_jax_nonconcrete(slab):
        return slab
    actual_dev = _validate_concrete_slab_device(slab, int(dev_ord))
    key = (str(arch_tag), int(actual_dev), int(slot))
    token = _next_ext_owner_token()
    state = _get_ext_slot_state(key)
    with state.lock:
        state.owners.add(token)
        state.gen += 1
        with _EXT_TAPE_OWNER_LOCK:
            _EXT_TAPE_OWNERS[key] = state.owners
    try:
        fin = weakref.finalize(slab, _release_ext_slot_if_unowned, key, token)
        fin.atexit = False
    except TypeError:
        with state.lock:
            state.owners.discard(token)
            if not state.owners:
                with _EXT_TAPE_OWNER_LOCK:
                    _EXT_TAPE_OWNERS.pop(key, None)
        return slab
    except Exception:
        with state.lock:
            state.owners.discard(token)
            if not state.owners:
                with _EXT_TAPE_OWNER_LOCK:
                    _EXT_TAPE_OWNERS.pop(key, None)
        raise
    _record_slab_ext_owner(slab, key)
    return slab


def _claim_ext_slot_for_trace(arr: Any, dev_ord: int, slot: int) -> Any | None:
    """Allow external tape only for a single non-overlapping JAX JIT/grad (or non-loop remat) trace."""
    try:
        import sys
        from jax._src import core as jcore
        tr = getattr(getattr(jcore, "trace_ctx", None), "trace", None)
        if tr is None or type(tr).__name__ != "DynamicJaxprTrace":
            return None
        xt = getattr(arr, "_trace", None)
        if xt is not None and type(xt).__name__ != "DynamicJaxprTrace":
            return None
        stack_fn = getattr(jcore, "unsafe_get_trace_stack", None)
        if stack_fn is None:
            return None
        stack = stack_fn(tr)
        for t in stack:
            if type(t).__name__ in ("BatchTrace", "LinearizeTrace"):
                return None
        safe_frame = False
        if len(stack) == 2 and type(stack[0]).__name__ == "EvalTrace":
            safe_frame = True
        elif len(stack) == 2 and type(stack[0]).__name__ == "NoneType":
            f = sys._getframe(1)
            while f is not None:
                mod = f.f_globals.get("__name__", "")
                if (
                    "lax.control_flow" in mod
                    or "interpreters.batching" in mod
                    or "shard_map" in mod
                    or mod.endswith(".pmap")
                ):
                    return None
                f = f.f_back
            safe_frame = True
        if not safe_frame:
            return None
        key = (int(dev_ord), int(slot))
        with _EXT_TRACE_LOCK:
            used = _EXT_TRACE_IN_FLIGHT.get(tr)
            if used is None:
                used = set()
                _EXT_TRACE_IN_FLIGHT[tr] = used
            if key in used:
                return None
            used.add(key)
        return tr
    except Exception:
        return None


def _release_ext_slot_for_trace(trace_key: Any | None, dev_ord: int, slot: int) -> None:
    if trace_key is None:
        return
    key = (int(dev_ord), int(slot))
    with _EXT_TRACE_LOCK:
        used = _EXT_TRACE_IN_FLIGHT.get(trace_key)
        if used is not None:
            used.discard(key)


def external_tape_enabled() -> bool:
    """Return True iff external CUDA tape pool is enabled (opt-out: AFM_EXTERNAL_TAPE=0)."""
    return _afm_env.get_env_bool(
        "AFM_EXTERNAL_TAPE", aliases=("TC2_TRUNK_EXTERNAL_TAPE",), default=True
    )


def _external_tape_extra_enabled() -> bool:
    if not external_tape_enabled():
        return False
    return _afm_env.get_env_bool(
        "AFM_EXTERNAL_TAPE_EXTRA", aliases=("TC2_TRUNK_EXTERNAL_TAPE_EXTRA",), default=True
    )


def _external_tape_reserve_override_bytes() -> int | None:
    raw = _afm_env.get_env_str(
        "AFM_EXTERNAL_TAPE_RESERVE_GIB",
        aliases=("TC2_TRUNK_EXTERNAL_TAPE_RESERVE_GIB",),
        default="",
    )
    if not raw:
        return None
    val = float(raw)
    if val <= 0.0:
        raise ValueError(f"AFM_EXTERNAL_TAPE_RESERVE_GIB must be > 0, got {raw!r}")
    return int(val * (1 << 30))


def external_tape_last_plan() -> dict[str, Any]:
    """Return metadata for the most recent external-tape planning decision (lock-free snapshot)."""
    return dict(_EXT_TAPE_LAST_PLAN)


def _set_ext_tape_last_plan(info: dict[str, Any]) -> None:
    global _EXT_TAPE_LAST_PLAN
    _EXT_TAPE_LAST_PLAN = dict(info)


def _validate_ext_abi_args(dev_ord: int, slot: int, bytes_needed: int | None = None, reserve_va_hint_bytes: int = 0) -> None:
    if not (0 <= int(dev_ord) < _EXT_TAPE_MAX_DEVICES):
        raise ValueError(f"device_ordinal out of range [0, {_EXT_TAPE_MAX_DEVICES}): {dev_ord}")
    if not (0 <= int(slot) < _EXT_TAPE_MAX_SLOTS):
        raise ValueError(f"slot out of range [0, {_EXT_TAPE_MAX_SLOTS}): {slot}")
    if bytes_needed is not None and not (0 < int(bytes_needed) <= 0x7FFFFFFFFFFFFFFF):
        raise ValueError(f"bytes_needed out of valid range: {bytes_needed}")
    if not (0 <= int(reserve_va_hint_bytes) <= 0x7FFFFFFFFFFFFFFF):
        raise ValueError(f"reserve_va_hint_bytes out of valid range: {reserve_va_hint_bytes}")


def _ext_tape_query_raw(lib: ctypes.CDLL, dev_ord: int, slot: int) -> dict[str, int] | None:
    if not hasattr(lib, "tc2_trunk_ext_tape_query"):
        return None
    _validate_ext_abi_args(dev_ord, slot)
    base_addr = ctypes.c_uint64()
    mapped_b = ctypes.c_uint64()
    active_b = ctypes.c_uint64()
    epoch = ctypes.c_uint64()
    used_vmm = ctypes.c_uint8()
    st = int(lib.tc2_trunk_ext_tape_query(
        int(dev_ord), int(slot),
        ctypes.byref(base_addr), ctypes.byref(mapped_b),
        ctypes.byref(active_b), ctypes.byref(epoch), ctypes.byref(used_vmm),
    ))
    if st != trunk_build.TC2_OK:
        return None
    return {
        "base_addr": int(base_addr.value),
        "mapped_bytes": int(mapped_b.value),
        "active_bytes": int(active_b.value),
        "epoch": int(epoch.value),
        "used_vmm": int(used_vmm.value),
    }


def external_tape_stats(
    *,
    slot: int = _EXT_TAPE_SLOT_MAIN,
    cc: tuple[int, int] | None = None,
    device_ordinal: int | None = None,
) -> dict[str, Any]:
    """Query current external tape slot metadata without allocating or synchronizing."""
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, device_ordinal=device_ordinal, cmdbuf=False)
    info = _ext_tape_query_raw(lib, dev_ord, int(slot))
    if info is None:
        return {"available": False, "arch_tag": arch_tag, "device_ordinal": dev_ord, "slot": int(slot)}
    return {"available": True, "arch_tag": arch_tag, "device_ordinal": dev_ord, "slot": int(slot), **info}


def reserve_external_tape_slot(
    slot: int,
    bytes_needed: int,
    plan_hash_u64: int,
    *,
    cc: tuple[int, int] | None = None,
    device_ordinal: int | None = None,
    reserve_va_hint_bytes: int = 0,
    lib: ctypes.CDLL | None = None,
    arch_tag: str | None = None,
    dev_ord: int | None = None,
) -> dict[str, Any]:
    """Pre-reserve or VMM-grow a fixed-base external CUDA tape slot outside graph capture."""
    if lib is None or arch_tag is None or dev_ord is None:
        lib, arch_tag, dev_ord = ensure_trunk_registered(
            cc=cc, device_ordinal=device_ordinal, cmdbuf=False
        )
    _validate_ext_abi_args(dev_ord, slot, bytes_needed, reserve_va_hint_bytes)
    if not hasattr(lib, "tc2_trunk_ext_tape_reserve"):
        raise RuntimeError("Loaded trunk DSO does not export tc2_trunk_ext_tape_reserve")
    base_addr = ctypes.c_uint64()
    mapped_b = ctypes.c_uint64()
    epoch = ctypes.c_uint64()
    used_vmm = ctypes.c_uint8()
    key = (str(arch_tag), int(dev_ord), int(slot))
    moved = False
    state = _get_ext_slot_state(key)
    with state.lock:
        state.in_reserve += 1
        try:
            st = int(lib.tc2_trunk_ext_tape_reserve(
                int(dev_ord), int(slot), int(bytes_needed),
                int(plan_hash_u64) & 0xFFFFFFFFFFFFFFFF,
                int(reserve_va_hint_bytes),
                ctypes.byref(base_addr), ctypes.byref(mapped_b),
                ctypes.byref(epoch), ctypes.byref(used_vmm),
            ))
            if st != trunk_build.TC2_OK:
                raise RuntimeError(
                    f"tc2_trunk_ext_tape_reserve(dev={dev_ord}, slot={slot}, bytes={bytes_needed}) failed: status={st}"
                )
            new_base = int(base_addr.value)
            new_epoch = int(epoch.value)
            addr_pair = (new_base, new_epoch)
            state.gen += 1
            with _EXT_TAPE_LOCK:
                prev = _EXT_TAPE_LAST_ADDR.get(key)
                if prev is not None and prev[0] != 0 and prev[0] != new_base:
                    moved = True
                _EXT_TAPE_LAST_ADDR[key] = addr_pair
        finally:
            state.in_reserve -= 1
    if moved:
        jax.clear_caches()
    return {
        "base_addr": new_base,
        "mapped_bytes": int(mapped_b.value),
        "epoch": new_epoch,
        "used_vmm": bool(used_vmm.value),
        "slot": int(slot),
        "device_ordinal": int(dev_ord),
    }


def release_external_tape_pool(
    *,
    slot: int | None = None,
    cc: tuple[int, int] | None = None,
    device_ordinal: int | None = None,
    clear_jax_caches: bool = True,
) -> None:
    """Explicitly release one external tape slot (or all slots on all devices).

    Releasing a slot increments its native VMM epoch so stale captured graphs and
    compiled executables fail closed. ``clear_jax_caches=True`` (default) clears
    JAX's in-memory compilation cache via ``jax.clear_caches()`` automatically
    once all slot locks are released; pass ``clear_jax_caches=False`` only at
    teardown or when managing caches manually. Callers that retain compiled
    executable handles externally (for example ``jax.jit(...).lower(...).compile()``
    or custom executable caches) must discard and rebuild them after release.
    """
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, device_ordinal=device_ordinal, cmdbuf=False)
    if slot is not None:
        _validate_ext_abi_args(dev_ord, slot)
    try:
        if slot is None:
            with _EXT_TAPE_SLOT_CREATE_LOCK:
                sorted_states = [st for _, st in sorted(_EXT_TAPE_SLOT_STATES.items())]
            with contextlib.ExitStack() as stack:
                for st_obj in sorted_states:
                    stack.enter_context(st_obj.lock)
                for st_obj in sorted_states:
                    st_obj.in_release = True
                    st_obj.gen += 1
                try:
                    if hasattr(lib, "tc2_trunk_ext_tape_release_all"):
                        st = int(lib.tc2_trunk_ext_tape_release_all())
                        if st != trunk_build.TC2_OK:
                            raise RuntimeError(f"tc2_trunk_ext_tape_release_all failed: status={st}")
                    with _EXT_TAPE_LOCK:
                        _EXT_TAPE_LAST_ADDR.clear()
                finally:
                    for st_obj in sorted_states:
                        st_obj.in_release = False
        else:
            key = (str(arch_tag), int(dev_ord), int(slot))
            state = _get_ext_slot_state(key)
            with state.lock:
                state.in_release = True
                state.gen += 1
                try:
                    if hasattr(lib, "tc2_trunk_ext_tape_release"):
                        st = int(lib.tc2_trunk_ext_tape_release(int(dev_ord), int(slot)))
                        if st != trunk_build.TC2_OK:
                            raise RuntimeError(f"tc2_trunk_ext_tape_release failed: status={st}")
                    with _EXT_TAPE_LOCK:
                        _EXT_TAPE_LAST_ADDR.pop(key, None)
                finally:
                    state.in_release = False
    finally:
        if clear_jax_caches and hasattr(jax, "clear_caches"):
            jax.clear_caches()


def _split_epoch_i32(epoch: int) -> tuple[np.int32, np.int32]:
    ep = int(epoch) & 0xFFFFFFFFFFFFFFFF
    return (
        np.int32(np.uint32(ep & 0xFFFFFFFF)),
        np.int32(np.uint32((ep >> 32) & 0xFFFFFFFF)),
    )


_EXT_TAPE_SAVE_T2_TRI_OLSE = 0x3F


def _ext_tape_preferred_masks(
    arch_id: int, L: int, num_blocks: int, *, hybb_plus: bool = False
) -> tuple[int, int, int, bool]:
    """Mirror tc2_tape_planner.cpp AUTO mask selection without changing C++ ABI.

    Returns (best_t3, t3_over_t2, best_t2, sm90_t2to_ok).
    """
    is_sm90 = arch_id in (trunk_build.ARCH_IDS["sm90a"], trunk_build.ARCH_IDS["sm100a"])
    prefer_t3_ta = _afm_env.get_env_raw("AFM_SM90_PREFER_T3_TA", ("TC2_TRUNK_SM90_PREFER_T3_TA",)) == "1"
    ta_w8 = _afm_env.get_env_raw("AFM_SM90_TA_W8", ("TC2_TRUNK_SM90_TA_W8",)) != "0"
    ta_olse = _afm_env.get_env_raw("AFM_SM90_TA_OLSE", ("TC2_TRUNK_SM90_TA_OLSE",)) != "0"
    sm8x_olse = _afm_env.get_env_raw("AFM_SM8X_TA_OLSE", ("TC2_TRUNK_SM8X_TA_OLSE",)) != "0"
    legacy_ta = _afm_env.get_env_raw("AFM_BW_TA_LEGACY", ("TC2_TRUNK_BW_TA_LEGACY",)) == "1"
    use_t3_ta = (prefer_t3_ta or 193 <= L <= 224) if is_sm90 else (L >= 320)
    sm90_olse_active = is_sm90 and num_blocks == 48 and 256 < L <= 2048 and ta_w8 and ta_olse
    sm8x_olse_active = (
        (not is_sm90) and num_blocks == 48 and 320 <= L <= 1920
        and (not legacy_ta) and sm8x_olse
    )
    if hybb_plus and not is_sm90:
        best_t3 = trunk_build.TC2_SAVE_MASK_T3_TM
        t3_over_t2 = _EXT_TAPE_SAVE_T3TM_OLSE if sm8x_olse_active else best_t3
    elif use_t3_ta:
        best_t3 = trunk_build.TC2_SAVE_MASK_T3_TA
        t3_over_t2 = best_t3
    elif sm90_olse_active:
        best_t3 = _EXT_TAPE_SAVE_T3TM_OLSE
        t3_over_t2 = best_t3
    else:
        best_t3 = trunk_build.TC2_SAVE_MASK_T3_TM
        t3_over_t2 = best_t3
    best_t2 = _EXT_TAPE_SAVE_T2L_OLSE if (sm90_olse_active or sm8x_olse_active) else trunk_build.TC2_SAVE_MASK_T2_LITE
    sm90_t2to_ok = (
        bool(hybb_plus)
        and is_sm90
        and num_blocks == 48
        and 256 < L <= 2048
        and os.environ.get("TC2_TRUNK_T2Z") != "0"
        and os.environ.get("TC2_TRUNK_SM90_TM_LEGACY") != "1"
        and os.environ.get("TC2_TRUNK_SM90_S1") != "0"
        and os.environ.get("TC2_TRUNK_SM90_S1_BWD") != "0"
        and os.environ.get("TC2_TRUNK_SM90_TM_S1_NOPS") != "0"
        and os.environ.get("TC2_TRUNK_SM90_TM_PERSIST") != "0"
        and sm90_olse_active
        and not (os.environ.get("TC2_TRUNK_SM90_TM_C4_LONGL") == "1" and L <= 512)
    )
    return best_t3, t3_over_t2, best_t2, sm90_t2to_ok


def _mps_pipe_dir() -> str | None:
    d = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip()
    return d if d else None


_MPS_GPU_UUID_CACHE: dict[int, str] = {}


def _mps_gpu_lock_id(dev_ord: int) -> str:
    """Deterministic per-physical-GPU lock suffix using UUID when context is active, else CVD+ord."""
    dev_i = int(dev_ord)
    cached = _MPS_GPU_UUID_CACHE.get(dev_i)
    if cached is not None:
        return cached
    ident: str | None = None
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        if hasattr(libcuda, "cuCtxGetCurrent") and hasattr(libcuda, "cuDeviceGet") and hasattr(libcuda, "cuDeviceGetUuid"):
            cur_ctx = ctypes.c_void_p()
            if int(libcuda.cuCtxGetCurrent(ctypes.byref(cur_ctx))) == 0 and cur_ctx.value:
                d = ctypes.c_int(0)
                if int(libcuda.cuDeviceGet(ctypes.byref(d), dev_i)) == 0:
                    uuid_buf = (ctypes.c_ubyte * 16)()
                    if int(libcuda.cuDeviceGetUuid(uuid_buf, d)) == 0:
                        ident = "uuid_" + bytes(uuid_buf).hex()
    except Exception:
        ident = None
    if not ident:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cvd:
            toks = [t.strip() for t in cvd.split(",") if t.strip()]
            phys = toks[dev_i] if 0 <= dev_i < len(toks) else cvd
            safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in phys)
            ident = f"cvd_{safe}"
        else:
            ident = f"dev_{dev_i}"
    _MPS_GPU_UUID_CACHE[dev_i] = ident
    return ident


@contextlib.contextmanager
def _ext_mps_lock(dev_ord: int):
    """Cross-process advisory lock under CUDA MPS so concurrent workers serialize budget+reserve."""
    mps_dir = _mps_pipe_dir()
    if not mps_dir:
        yield
        return
    try:
        import fcntl
    except Exception:
        yield
        return
    lock_dir = mps_dir if os.path.isdir(mps_dir) else "/tmp"
    lock_path = os.path.join(lock_dir, f".tc2_ext_tape_{_mps_gpu_lock_id(dev_ord)}.lock")
    fd: int | None = None
    locked = False
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        locked = True
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            fd = None
    try:
        yield
    finally:
        if fd is not None:
            if locked:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass


def _xla_mem_fraction() -> float | None:
    raw = (
        os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "").strip()
        or os.environ.get("XLA_CLIENT_MEM_FRACTION", "").strip()
    )
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if 0.0 < val <= 1.0:
        return val
    return None


def _external_physical_budget(lib: ctypes.CDLL, dev_ord: int) -> tuple[int, int, int, int] | None:
    """Return (phys_total, phys_free, mapped_main, mapped_extra) or None if pool unavailable."""
    mem_info = _cuda_mem_get_info(int(dev_ord))
    if mem_info is None:
        return None
    phys_free, phys_total = int(mem_info[0]), int(mem_info[1])
    if phys_total <= 0:
        return None
    m_info = _ext_tape_query_raw(lib, dev_ord, _EXT_TAPE_SLOT_MAIN)
    e_info = _ext_tape_query_raw(lib, dev_ord, _EXT_TAPE_SLOT_EXTRA)
    mapped_main = int(m_info["mapped_bytes"]) if m_info is not None else 0
    mapped_extra = int(e_info["mapped_bytes"]) if e_info is not None else 0
    raw_reclaimable = phys_free + mapped_main + mapped_extra
    prealloc_off = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").strip().lower() in (
        "0", "false", "no", "off",
    )
    frac = _xla_mem_fraction()
    if frac is not None:
        dev = _gpu_device_for_ordinal(dev_ord) or _target_cuda_device()
        jax_in_use = int((dev.memory_stats() or {}).get("bytes_in_use") or 0) if dev is not None else 0
        frac_cap = int(phys_total * frac)
        reclaimable = min(raw_reclaimable, max(0, frac_cap - jax_in_use))
        eff_free = min(phys_free, max(0, reclaimable - mapped_main - mapped_extra))
        phys_free = eff_free
    else:
        reclaimable = raw_reclaimable
    min_reclaim = max(6 << 30, int(phys_total * 0.25)) if (prealloc_off and _mps_pipe_dir()) else int(phys_total * 0.50)
    # If JAX already preallocated 75% (or another tenant holds >50% / >75% under MPS), fall back cleanly.
    if reclaimable < min_reclaim:
        return None
    return phys_total, phys_free, mapped_main, mapped_extra


def _jax_in_use_bytes(dev_ord: int) -> int:
    try:
        dev = _gpu_device_for_ordinal(dev_ord) or _target_cuda_device()
        if dev is None:
            return 0
        return max(0, int((dev.memory_stats() or {}).get("bytes_in_use") or 0))
    except Exception:
        return 0


def _ext_slot_vmm_flags(lib: ctypes.CDLL, dev_ord: int) -> tuple[bool, bool]:
    """Return ``(main_is_vmm, extra_is_vmm)``; unmapped slots default to ``True``."""
    m_info = _ext_tape_query_raw(lib, dev_ord, _EXT_TAPE_SLOT_MAIN)
    e_info = _ext_tape_query_raw(lib, dev_ord, _EXT_TAPE_SLOT_EXTRA)
    main_vmm = True if (m_info is None or int(m_info["mapped_bytes"]) == 0) else bool(m_info["used_vmm"])
    extra_vmm = True if (e_info is None or int(e_info["mapped_bytes"]) == 0) else bool(e_info["used_vmm"])
    return main_vmm, extra_vmm


def _ext_incremental_bytes_fit(
    *,
    phys_free: int,
    mapped_main: int,
    mapped_extra: int,
    req_main: int,
    req_extra: int,
    non_tape_overhead: int,
    main_is_vmm: bool = True,
    extra_is_vmm: bool = True,
) -> bool:
    """Charge incremental VMM growth (or full replacement peak for growing non-VMM slots)."""
    m_map = int(mapped_main)
    e_map = int(mapped_extra)
    m_req = int(req_main)
    e_req = int(req_extra)
    if m_req <= m_map:
        charge_main = 0
    elif main_is_vmm or m_map == 0:
        charge_main = m_req - m_map
    else:
        # Non-VMM fallback allocates the full replacement buffer before freeing the old one.
        charge_main = m_req
    if e_req <= e_map:
        charge_extra = 0
    elif extra_is_vmm or e_map == 0:
        charge_extra = e_req - e_map
    else:
        charge_extra = e_req
    round_slack = (
        (_EXT_TAPE_VMM_ROUND_SLACK if (main_is_vmm and m_req > m_map) else 0)
        + (_EXT_TAPE_VMM_ROUND_SLACK if (extra_is_vmm and e_req > e_map) else 0)
    )
    return (charge_main + charge_extra + round_slack + int(non_tape_overhead)) <= int(phys_free)


def _ext_non_tape_overhead_bytes(
    *,
    phys_total: int,
    L: int,
    num_blocks: int,
    n_msa: int,
    plan: trunk_build.TapePlanResult,
    extra_tape_bytes: int,
    extra_scratch_bytes: int,
    extra_harness_bytes: int,
    jax_in_use_bytes: int = 0,
    mapped_main_bytes: int = 0,
    mapped_extra_bytes: int = 0,
    is_growing: bool | None = None,
) -> int:
    """Estimate peak physical non-tape HBM3 bytes needed alongside Main+Extra tapes.

    When any VMM tape slot is already mapped (``mapped_main_bytes > 0`` or
    ``mapped_extra_bytes > 0``), driver ``phys_free`` already excludes the initialized
    CUDA context and any already-resident JAX weight storage, so neither is double-
    charged against ``phys_free`` even when growing a slot to a larger length (while
    keeping a lean 1.5 GiB / 3% growth cushion). On cold compile #1 (no mapped slots)
    full 2.5 GiB / 4% context/safety headroom and weight slabs are reserved.
    Explicit ``AFM_EXTERNAL_TAPE_RESERVE_GIB`` overrides are always preserved.
    """
    _ = num_blocks, n_msa
    pair_bytes = int(L) * int(L) * 128 * 2
    override = _external_tape_reserve_override_bytes()
    if override is not None:
        peak_sc = max(int(plan.peak_scratch_bytes) + int(extra_harness_bytes), int(extra_scratch_bytes))
        return override + peak_sc
    eff_growing = (
        bool(is_growing)
        if is_growing is not None
        else (
            int(plan.total_tape_bytes) > int(mapped_main_bytes)
            or int(extra_tape_bytes) > int(mapped_extra_bytes)
        )
    )
    has_resident_slot = int(mapped_main_bytes) > 0 or int(mapped_extra_bytes) > 0
    if has_resident_slot:
        ctx_and_safety = (
            max(int(1.5 * (1 << 30)), int(phys_total * 0.03))
            if eff_growing
            else max(1 << 30, int(phys_total * 0.03))
        )
    else:
        ctx_and_safety = max(int(2.5 * (1 << 30)), int(phys_total * 0.04))
    heads_tmpl_sm = max(1 << 30, 36 * pair_bytes)
    weight_bytes = int(plan.raw_plan.weight_slab_bytes)
    rec0_bytes = int(plan.raw_plan.rec0_carry_bytes)
    if has_resident_slot and int(jax_in_use_bytes) > 0:
        unallocated_weights = max(0, weight_bytes - min(weight_bytes, int(jax_in_use_bytes)))
    else:
        unallocated_weights = weight_bytes
    weights_and_rec0 = unallocated_weights + rec0_bytes
    peak_sc = max(int(plan.peak_scratch_bytes) + int(extra_harness_bytes), int(extra_scratch_bytes))
    return ctx_and_safety + heads_tmpl_sm + weights_and_rec0 + peak_sc


def _plan_external_main_for_budget(
    *,
    arch_id: int,
    L: int,
    n_msa: int,
    num_blocks: int,
    opm_first: bool,
    ta_layout_mode: int,
    ta_db_atomic_mode: int,
    num_resident_models: int,
    phys_total: int,
    reclaimable_bytes: int,
    extra_tape_bytes: int,
    extra_scratch_bytes: int,
    main_harness_bytes: int,
    phys_free_bytes: int | None = None,
    mapped_main_bytes: int = 0,
    mapped_extra_bytes: int = 0,
    jax_in_use_bytes: int = 0,
    main_is_vmm: bool = True,
    extra_is_vmm: bool = True,
    fp8_tape_mode_override: int | None = None,
) -> trunk_build.TapePlanResult | None:
    """Binary-search highest fitting Evoformer tape tier against real free HBM3."""
    _check_frozen_planner_env()
    use_f1_or_split = None if ta_layout_mode == 0 else (ta_layout_mode == 1)
    db_atomic = None if ta_db_atomic_mode == 0 else (ta_db_atomic_mode == 1)
    # Match t2z_mode_env_raw(): only exact 0/1/2 strings override automatic selection.
    auto_t2z = _afm_env.get_env_raw("AFM_T2Z", ("TC2_TRUNK_T2Z",)) not in ("0", "1", "2")
    big_vram = (50 << 30) if (auto_t2z and 0 < phys_total <= (50 << 30)) else (1024 << 30)
    fp8_tm_mode = fp8_tape_mode() if fp8_tape_mode_override is None else int(fp8_tape_mode_override)
    best_t3, t3_over_t2, best_t2, sm90_t2to_ok = _ext_tape_preferred_masks(
        arch_id, L, num_blocks, hybb_plus=(fp8_tm_mode == 1)
    )
    t4_mask = trunk_build.TC2_SAVE_MASK_T4_FULL
    t2l_mask = trunk_build.TC2_SAVE_MASK_T2_LITE
    t1_mask = 0
    eff_phys_free = (
        int(phys_free_bytes)
        if phys_free_bytes is not None
        else max(0, int(reclaimable_bytes) - int(mapped_main_bytes) - int(mapped_extra_bytes))
    )

    def _build(low_tier: int, low_mask: int, high_tier: int = 0, high_mask: int = 0, k: int = 0) -> trunk_build.TapePlanResult | None:
        p = trunk_build.plan_trunk_tape(
            arch_id=arch_id, L=L, N_msa=n_msa, num_blocks=num_blocks,
            preset=low_tier, total_vram_bytes=big_vram, free_vram_bytes=big_vram,
            workers_per_gpu=1, num_resident_models=num_resident_models, multi_state_count=1,
            custom_save_mask=low_mask, graded_full_blocks=k, graded_high_preset=high_tier,
            high_save_mask=high_mask, opm_first=opm_first,
            use_f1_or_split=use_f1_or_split, db_atomic=db_atomic,
            fp8_tape_mode=fp8_tm_mode,
        )
        if p.status != trunk_build.TC2_OK:
            return None
        return p

    def _fits(p: trunk_build.TapePlanResult | None) -> bool:
        if p is None:
            return False
        req_main = int(p.total_tape_bytes)
        req_extra = int(extra_tape_bytes)
        is_growing = (req_main > int(mapped_main_bytes)) or (req_extra > int(mapped_extra_bytes))
        if not is_growing:
            # Reusing already-mapped VMM slots requires 0 new physical bytes;
            # refusing reuse forces a second JAX-internal tape on top of ext0/ext1.
            return True
        non_tape_ov = _ext_non_tape_overhead_bytes(
            phys_total=phys_total, L=L, num_blocks=num_blocks, n_msa=n_msa, plan=p,
            extra_tape_bytes=0, extra_scratch_bytes=extra_scratch_bytes,
            extra_harness_bytes=main_harness_bytes,
            jax_in_use_bytes=jax_in_use_bytes,
            mapped_main_bytes=mapped_main_bytes,
            mapped_extra_bytes=mapped_extra_bytes,
            is_growing=True,
        )
        return _ext_incremental_bytes_fit(
            phys_free=eff_phys_free,
            mapped_main=mapped_main_bytes,
            mapped_extra=mapped_extra_bytes,
            req_main=req_main,
            req_extra=req_extra,
            non_tape_overhead=non_tape_ov,
            main_is_vmm=main_is_vmm,
            extra_is_vmm=extra_is_vmm,
        )

    def _try_mixed(low_tier: int, low_mask: int, high_tier: int, high_mask: int) -> trunk_build.TapePlanResult | None:
        if num_blocks <= 1:
            return None
        lo, hi = 1, num_blocks - 1
        best = None
        while lo <= hi:
            mid = lo + (hi - lo) // 2
            cand = _build(low_tier, low_mask, high_tier, high_mask, mid)
            if _fits(cand):
                best = cand
                if mid == num_blocks - 1:
                    break
                lo = mid + 1
            else:
                if mid == 1:
                    break
                hi = mid - 1
        return best

    c = _build(trunk_build.TC2_TAPE_TIER_4_FULL_SAVE, t4_mask)
    if _fits(c):
        return c
    c = _try_mixed(trunk_build.TC2_TAPE_TIER_3_BALANCED, best_t3, trunk_build.TC2_TAPE_TIER_4_FULL_SAVE, t4_mask)
    if c is not None:
        return c
    c = _build(trunk_build.TC2_TAPE_TIER_3_BALANCED, best_t3)
    if _fits(c):
        return c
    # 3b) HybB+ Hopper T2TO (0x3F): mixed T3_TMO over T2TO, uniform T2TO, then T2TO over T2Z.
    if sm90_t2to_ok:
        c = _try_mixed(
            trunk_build.TC2_TAPE_TIER_2_COMPACT, _EXT_TAPE_SAVE_T2_TRI_OLSE,
            trunk_build.TC2_TAPE_TIER_3_BALANCED, best_t3,
        )
        if c is not None:
            return c
        c = _build(trunk_build.TC2_TAPE_TIER_2_COMPACT, _EXT_TAPE_SAVE_T2_TRI_OLSE)
        if _fits(c):
            return c
        c = _try_mixed(
            trunk_build.TC2_TAPE_TIER_2_COMPACT, best_t2,
            trunk_build.TC2_TAPE_TIER_2_COMPACT, _EXT_TAPE_SAVE_T2_TRI_OLSE,
        )
        if c is not None:
            return c
    # 4) Mixed best T3 over best T2.
    c = _try_mixed(trunk_build.TC2_TAPE_TIER_2_COMPACT, best_t2, trunk_build.TC2_TAPE_TIER_3_BALANCED, t3_over_t2)
    if c is not None:
        return c
    c = _build(trunk_build.TC2_TAPE_TIER_2_COMPACT, best_t2)
    if _fits(c):
        return c
    if best_t2 != t2l_mask:
        c = _try_mixed(trunk_build.TC2_TAPE_TIER_2_COMPACT, t2l_mask, trunk_build.TC2_TAPE_TIER_2_COMPACT, best_t2)
        if c is not None:
            return c
    c = _try_mixed(trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask, trunk_build.TC2_TAPE_TIER_2_COMPACT, best_t2)
    if c is not None:
        return c
    if best_t2 != t2l_mask:
        c = _build(trunk_build.TC2_TAPE_TIER_2_COMPACT, t2l_mask)
        if _fits(c):
            return c
        c = _try_mixed(trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask, trunk_build.TC2_TAPE_TIER_2_COMPACT, t2l_mask)
        if c is not None:
            return c
    c = _build(trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask)
    if _fits(c):
        return c
    return None


def _main_t1_blocks(plan: trunk_build.TapePlanResult) -> int:
    nb = int(plan.raw_plan.num_blocks)
    return sum(1 for i in range(nb) if int(plan.raw_plan.blocks[i].tier_effective) <= trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY)


def _main_plan_recompute_rank(plan: trunk_build.TapePlanResult) -> tuple[int, int, int]:
    """Lower is better: fewer T1 blocks, fewer non-T4 (recomputing) blocks, larger tape."""
    nb = int(plan.raw_plan.num_blocks)
    t1_blocks = 0
    non_t4_blocks = 0
    for i in range(nb):
        b = plan.raw_plan.blocks[i]
        tier = int(b.tier_effective)
        default_mask = trunk_build.TC2_SAVE_MASK_T4_FULL if tier >= trunk_build.TC2_TAPE_TIER_4_FULL_SAVE else 0
        mask = int(getattr(b, "save_mask", default_mask))
        if tier <= trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY:
            t1_blocks += 1
        if tier < trunk_build.TC2_TAPE_TIER_4_FULL_SAVE or mask != trunk_build.TC2_SAVE_MASK_T4_FULL:
            non_t4_blocks += 1
    return (t1_blocks, non_t4_blocks, -int(plan.total_tape_bytes))


def _main_t1_or_t2_blocks(plan: trunk_build.TapePlanResult) -> int:
    nb = int(plan.raw_plan.num_blocks)
    return sum(1 for i in range(nb) if int(plan.raw_plan.blocks[i].tier_effective) <= trunk_build.TC2_TAPE_TIER_2_COMPACT)


def _should_use_hybb_auto(
    arch_id: int,
    bf16_plan: trunk_build.TapePlanResult | None,
    hybb_plan: trunk_build.TapePlanResult | None,
) -> bool:
    """Silicon-calibrated AUTO gate for HybB+ MXFP8 tape under BC2_CUDA_FP8=1 (when TC2_TRUNK_FP8_TAPE is unset).

    Explicit TC2_TRUNK_FP8_TAPE=1 always bypasses this gate and enables HybB+ unconditionally.
    Under AUTO across all 5 NVIDIA architectures (verified live on RTX 5090 sm_120a & H100 700W sm_90a):
    activate HybB+ iff BF16 suffers T1 full-block replays (or OOM) and HybB+ strictly reduces T1 count
    (eliminating 9-sublayer T1 replays delivers net -19..-45 ms standalone / -98..-189 ms stacked,
    while keeping BF16 tape when BF16 already has 0 T1 blocks avoids standalone T2->T3->T4 pack/unpack
    overhead until W18-5 epilogue fusion).
    """
    _ = arch_id
    if hybb_plan is None or hybb_plan.status != trunk_build.TC2_OK or not hybb_plan.fits_budget:
        return False
    if bf16_plan is None or bf16_plan.status != trunk_build.TC2_OK or not bf16_plan.fits_budget:
        return True
    bf_t1 = _main_t1_blocks(bf16_plan)
    return bf_t1 > 0 and _main_t1_blocks(hybb_plan) < bf_t1


def _main_blocks_without_olse(plan: trunk_build.TapePlanResult) -> int:
    nb = int(plan.raw_plan.num_blocks)
    return sum(
        1 for i in range(nb)
        if int(plan.raw_plan.blocks[i].tier_effective) < trunk_build.TC2_TAPE_TIER_4_FULL_SAVE
        and (int(plan.raw_plan.blocks[i].save_mask) & _EXT_TAPE_OLSE_BIT) == 0
    )


def _main_tier_score(plan: trunk_build.TapePlanResult) -> int:
    nb = int(plan.raw_plan.num_blocks)
    score = 0
    for i in range(nb):
        b = plan.raw_plan.blocks[i]
        tier = int(b.tier_effective)
        mask = int(b.save_mask)
        olse = 1 if (mask & _EXT_TAPE_OLSE_BIT) else 0
        t2_tri = 1 if (tier == trunk_build.TC2_TAPE_TIER_2_COMPACT and (mask & 0x04) != 0) else 0
        score += tier * 3 + olse + t2_tri
    return score


def _extra_graded_enabled() -> bool:
    return (_afm_env.get_env_str("AFM_EXTRA_GRADED", ("TC2_TRUNK_EXTRA_GRADED",), "1") or "1") != "0"


def _bwd_fork_ta_scratch_enabled() -> bool:
    return (
        (_afm_env.get_env_str("AFM_BWD_FORK_TA_SCRATCH", ("TC2_TRUNK_BWD_FORK_TA_SCRATCH",), "1") or "1") != "0"
        and (_afm_env.get_env_str("AFM_FORK_DAG", ("TC2_TRUNK_FORK_DAG",), "1") or "1") != "0"
    )


def _align256_int(n: int) -> int:
    return (int(n) + 255) & ~255


def _compute_bwd_fork_ta_tail_bytes(
    *,
    arch_id: int,
    L: int,
    n_msa: int,
    num_blocks: int,
    opm_first: bool,
    plan: trunk_build.TapePlanResult,
) -> int:
    """Optional scratch tail enabling Stream-B overlap during TriAttn backward on T4-only plans."""
    if not _bwd_fork_ta_scratch_enabled():
        return 0
    if int(num_blocks) != 48 or not opm_first or int(n_msa) < 2:
        return 0
    if int(plan.preset_effective) != trunk_build.TC2_TAPE_TIER_4_FULL_SAVE or int(plan.full_tier_blocks) != 0:
        return 0
    if int(arch_id) not in (90, 100) and int(plan.raw_plan.blocks[0].ta_y_cols) != 512:
        return 0
    l_i = int(L)
    s_i = int(n_msa)
    pair_a = _align256_int(l_i * l_i * 128 * 2)
    m_rows = s_i * l_i
    me = m_rows * 256
    pe = 8 * l_i * l_i
    me2 = _align256_int(me * 2)
    me4 = _align256_int(me * 4)
    me8 = _align256_int(me * 8)
    pe2 = _align256_int(pe * 2)
    pe4 = _align256_int(pe * 4)
    m1024_2 = _align256_int(m_rows * 1024 * 2)
    spe2 = _align256_int(s_i * pe * 2)
    # Exact mirror of evoformer_48.cpp:compute_sb_bwd_scratch_bytes(L, S).
    mr_base = me2 + 3 * me8 + pe2 + 2 * me2
    mr_need = (mr_base + 2 * me4 + pe4) if l_i <= 768 else (mr_base + 2 * spe2)
    mc_need = me2 + 3 * me8 + me2
    mt_need = m1024_2 + me2
    sb_need = max(mr_need, mc_need, mt_need, me4)
    return pair_a + sb_need


def _maybe_add_bwd_fork_ta_scratch_jax(
    *,
    arch_id: int,
    L: int,
    n_msa: int,
    num_blocks: int,
    opm_first: bool,
    plan: trunk_build.TapePlanResult,
    base_sc_bytes: int,
    total_vram_bytes: int,
    free_vram_bytes: int,
    workers_per_gpu: int = 1,
) -> int:
    """Opportunistically add bwd_fork_with_ta tail AFTER tape tier finalization (never downgrades T4)."""
    tail = _compute_bwd_fork_ta_tail_bytes(
        arch_id=arch_id, L=L, n_msa=n_msa, num_blocks=num_blocks, opm_first=opm_first, plan=plan,
    )
    if tail <= 0 or total_vram_bytes <= 0:
        return int(base_sc_bytes)
    eff_workers = max(1, int(workers_per_gpu))
    tot_v = int(total_vram_bytes)
    free_v = int(free_vram_bytes) if int(free_vram_bytes) > 0 else tot_v
    per_worker_budget = min(tot_v, free_v) // eff_workers
    gib = 1 << 30
    apply_jax_pool_cap = (
        (tot_v <= 40 * gib and int(L) >= 288)
        or (tot_v <= 88 * gib and int(L) >= 384)
        or (88 * gib < tot_v <= 104 * gib and int(L) > 512)
    )
    if apply_jax_pool_cap:
        per_worker_budget = min(per_worker_budget, ((tot_v // 4) * 3) // eff_workers)
    est = int(plan.estimated_total_vram_bytes)
    if per_worker_budget > 0 and est + tail <= per_worker_budget:
        return int(base_sc_bytes) + tail
    return int(base_sc_bytes)


def _joint_replay_cost_ms(
    mp: trunk_build.TapePlanResult, ex_p: int, arch_id: int, L: int, n_extra: int = 4
) -> float:
    """Normalized relative replay latency cost (ms) for 52-block (48 Main + 4 Extra) Pareto selection."""
    nb = int(mp.raw_plan.num_blocks)
    # Approximate relative sublayer replay cost scaled by L^2 (L^3 attention/TM terms vs L^2 overhead).
    scale = (float(L) / 800.0) ** 3
    if arch_id == 90:  # Hopper H100 700W calibrated (W14-4 / W16-3: T3_TM_OLSE replays TA F1 only ~0.5ms vs Extra T1 ~24ms)
        main_t4, main_t3o, main_t2o, main_t2l, main_t1 = 0.0, 0.50, 2.10, 5.50, 10.50
        ex_cost_map = {4: 0.0, 3: 2.00, 2: 8.40, 1: 24.00}
    elif arch_id == 120:  # Blackwell RTX 5090 / PRO 6000 calibrated (extra T1 replays ~40-65ms @ 700)
        main_t4, main_t3o, main_t2o, main_t2l, main_t1 = 0.0, 0.65, 2.75, 6.80, 13.00
        ex_cost_map = {4: 0.0, 3: 2.60, 2: 11.00, 1: 36.00}
    else:  # Ampere/Ada (sm_80/86/89) calibrated
        main_t4, main_t3o, main_t2o, main_t2l, main_t1 = 0.0, 0.75, 3.20, 7.60, 14.50
        ex_cost_map = {4: 0.0, 3: 3.00, 2: 12.80, 1: 40.00}
    total = 0.0
    for i in range(nb):
        b = mp.raw_plan.blocks[i]
        tier = int(b.tier_effective)
        mask = int(b.save_mask)
        has_olse = (mask & _EXT_TAPE_OLSE_BIT) != 0
        if tier >= trunk_build.TC2_TAPE_TIER_4_FULL_SAVE:
            total += main_t4
        elif tier == trunk_build.TC2_TAPE_TIER_3_BALANCED:
            total += main_t3o if has_olse else (main_t3o + 1.25)
        elif tier == trunk_build.TC2_TAPE_TIER_2_COMPACT:
            if has_olse and (mask & 0x04) != 0:
                total += main_t2o * 0.50
            else:
                total += main_t2o if has_olse else main_t2l
        else:
            total += main_t1
    ex_unit = ex_cost_map.get(int(ex_p), 12.0)
    total += ex_unit * (float(n_extra) / 4.0)
    return total * max(0.05, scale)


def _plan_joint_main_and_extra(
    lib: ctypes.CDLL,
    arch_id: int,
    dev_ord: int,
    L: int,
    *,
    n_msa: int = 2,
    num_blocks: int = 48,
    n_extra: int = 4,
    opm_first: bool = True,
    ta_layout_mode: int = 0,
    ta_db_atomic_mode: int = 0,
    num_resident_models: int = _DEFAULT_RESIDENT_MODELS,
    forced_extra_preset: int | None = None,
    fp8_tape_mode_override: int | None = None,
) -> tuple[int, trunk_build.TapePlanResult] | None:
    """Jointly pick (extra_msa_preset, main_evo_plan) maximizing Main+Extra tier without OOM."""
    bud = _external_physical_budget(lib, dev_ord)
    if bud is None:
        return None
    phys_total, phys_free, mapped_main, mapped_extra = bud
    reclaimable = phys_free + mapped_main + mapped_extra
    jax_in_use = _jax_in_use_bytes(dev_ord)
    main_is_vmm, extra_is_vmm = _ext_slot_vmm_flags(lib, dev_ord)
    main_harness = int(lib.tc2_trunk_extra_scratch_bytes(int(L), int(n_msa), 1))
    graded_on = _extra_graded_enabled()
    valid_forced = (1, 2, 3, 4) if graded_on else (1, 4)
    if forced_extra_preset in valid_forced:
        extra_cands: tuple[int, ...] = (int(forced_extra_preset),)
    else:
        extra_cands = (4, 3, 2, 1) if graded_on else (4, 1)
    best_choice: tuple[tuple[int, int, int, float, int, int], int, trunk_build.TapePlanResult] | None = None
    for ex_p in extra_cands:
        try:
            ex_tape, ex_sc = _query_extra_msa_sizes(
                lib, arch_id, int(L), int(n_extra), ex_p, opm_first=bool(opm_first)
            )
        except Exception:
            continue
        mp = _plan_external_main_for_budget(
            arch_id=arch_id, L=int(L), n_msa=int(n_msa), num_blocks=int(num_blocks),
            opm_first=opm_first, ta_layout_mode=ta_layout_mode, ta_db_atomic_mode=ta_db_atomic_mode,
            num_resident_models=num_resident_models,
            phys_total=phys_total, reclaimable_bytes=reclaimable,
            extra_tape_bytes=ex_tape, extra_scratch_bytes=ex_sc,
            main_harness_bytes=main_harness,
            phys_free_bytes=phys_free,
            mapped_main_bytes=mapped_main,
            mapped_extra_bytes=mapped_extra,
            jax_in_use_bytes=jax_in_use,
            main_is_vmm=main_is_vmm,
            extra_is_vmm=extra_is_vmm,
            fp8_tape_mode_override=fp8_tape_mode_override,
        )
        if mp is None:
            continue
        # W16-3 52-block (48 Main + 4 Extra) cost-weighted Pareto selector:
        # 1) Eliminate Main T1 blocks.
        # 2) Ensure all Main blocks save TA O/LSE (avoids expensive T2L F1+F2+F3 replay).
        # 3) Minimize estimated total 52-block replay cost (ms/GiB marginal trade-off across
        #    Extra T4/T3_TM_OLSE/T2Z/T1 vs Main T4/T3/T2Z/T1).
        # 4) Tie-break toward higher Extra-MSA tier and Main tier score.
        if graded_on:
            cost_key = -_joint_replay_cost_ms(mp, int(ex_p), int(arch_id), int(L), int(n_extra))
            key = (1, -_main_t1_blocks(mp), -_main_blocks_without_olse(mp), cost_key, int(ex_p), _main_tier_score(mp))
        else:
            key = (1, -_main_t1_blocks(mp), -_main_blocks_without_olse(mp), float(1 if ex_p == 4 else 0), 0, _main_tier_score(mp))
        if best_choice is None or key > best_choice[0]:
            best_choice = (key, ex_p, mp)
    if best_choice is None:
        return None
    return best_choice[1], best_choice[2]


def _plan_joint_main_and_extra_auto(
    lib: ctypes.CDLL,
    arch_id: int,
    dev_ord: int,
    L: int,
    *,
    n_msa: int = 2,
    num_blocks: int = 48,
    n_extra: int = 4,
    opm_first: bool = True,
    ta_layout_mode: int = 0,
    ta_db_atomic_mode: int = 0,
    num_resident_models: int = _DEFAULT_RESIDENT_MODELS,
    forced_extra_preset: int | None = None,
) -> tuple[int, trunk_build.TapePlanResult] | None:
    """Joint Main+Extra planner applying the silicon-calibrated HybB+ AUTO gate when active."""
    if fp8_tape_mode() == 1 and fp8_tape_explicit() is None:
        joint_bf = _plan_joint_main_and_extra(
            lib, arch_id, dev_ord, L,
            n_msa=n_msa, num_blocks=num_blocks, n_extra=n_extra,
            opm_first=opm_first, ta_layout_mode=ta_layout_mode, ta_db_atomic_mode=ta_db_atomic_mode,
            num_resident_models=num_resident_models, forced_extra_preset=forced_extra_preset,
            fp8_tape_mode_override=0,
        )
        joint_hy = _plan_joint_main_and_extra(
            lib, arch_id, dev_ord, L,
            n_msa=n_msa, num_blocks=num_blocks, n_extra=n_extra,
            opm_first=opm_first, ta_layout_mode=ta_layout_mode, ta_db_atomic_mode=ta_db_atomic_mode,
            num_resident_models=num_resident_models, forced_extra_preset=forced_extra_preset,
            fp8_tape_mode_override=1,
        )
        bf_ext_p = joint_bf[1] if joint_bf is not None else None
        hy_ext_p = joint_hy[1] if joint_hy is not None else None
        return joint_hy if _should_use_hybb_auto(arch_id, bf_ext_p, hy_ext_p) else joint_bf
    return _plan_joint_main_and_extra(
        lib, arch_id, dev_ord, L,
        n_msa=n_msa, num_blocks=num_blocks, n_extra=n_extra,
        opm_first=opm_first, ta_layout_mode=ta_layout_mode, ta_db_atomic_mode=ta_db_atomic_mode,
        num_resident_models=num_resident_models, forced_extra_preset=forced_extra_preset,
    )


@contextlib.contextmanager
def multi_state_count_context(count: int, *, state_lengths: Sequence[int] | None = None):
    """Scope simultaneously live complex states (and optional lengths) for AUTO VRAM budgeting."""
    t_cnt = _MULTI_STATE_COUNT.set(max(1, int(count)))
    norm_lens = tuple(int(x) for x in state_lengths) if state_lengths is not None else ()
    t_lens = _MULTI_STATE_LENGTHS.set(norm_lens)
    try:
        yield
    finally:
        _MULTI_STATE_LENGTHS.reset(t_lens)
        _MULTI_STATE_COUNT.reset(t_cnt)


def _hetero_t1_fallback_plan(
    *,
    arch_id: int,
    L: int,
    state_lengths: tuple[int, ...],
    num_blocks: int,
    n_msa: int,
    tot_vram: int,
    free_vram: int,
    workers_per_gpu: int,
    num_resident_models: int,
    opm_first: bool,
    use_f1_or_split: bool | None,
    db_atomic: bool | None,
    fp8_tape_mode: int,
) -> trunk_build.TapePlanResult | None:
    """When heterogeneous states fail uniform N-way planning, fall back to T1 iff aggregate fits."""
    if len(state_lengths) < 2 or len(set(state_lengths)) < 2 or L not in state_lengths:
        return None
    per_state: list[trunk_build.TapePlanResult] = []
    for sl in state_lengths:
        p = trunk_build.plan_trunk_tape(
            arch_id=arch_id,
            L=int(sl),
            N_msa=n_msa,
            num_blocks=num_blocks,
            preset=trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY,
            total_vram_bytes=tot_vram,
            free_vram_bytes=free_vram,
            workers_per_gpu=workers_per_gpu,
            num_resident_models=num_resident_models,
            multi_state_count=1,
            opm_first=opm_first,
            use_f1_or_split=use_f1_or_split,
            db_atomic=db_atomic,
            fp8_tape_mode=int(fp8_tape_mode),
        )
        if p.status != trunk_build.TC2_OK or not p.fits_budget:
            return None
        per_state.append(p)
    sum_tapes = sum(int(p.total_tape_bytes) for p in per_state)
    max_ov = max(max(0, int(p.estimated_total_vram_bytes) - int(p.total_tape_bytes)) for p in per_state)
    eff_free = min(int(tot_vram), int(free_vram)) if int(free_vram) > 0 else int(tot_vram)
    per_worker_cap = eff_free // max(1, int(workers_per_gpu))
    if sum_tapes + max_ov > per_worker_cap:
        return None
    return per_state[state_lengths.index(L)]


_PINNED_PLANNER_ENV_LOCK = threading.Lock()
_PINNED_PLANNER_ENV: tuple[str | None, ...] | None = None
_PINNED_PLANNER_ENV_KEYS = (
    "TC2_TRUNK_EXTRA_GRADED",
    "TC2_TRUNK_BWD_FORK_TA_SCRATCH",
    "TC2_TRUNK_SM90_TM_AB_PITCH64",
    "TC2_TRUNK_TA_KV_ONLY_320",
    "TC2_TRUNK_SM8X_TA_OLSE",
    "TC2_TRUNK_BW_TA_LEGACY",
    *FROZEN_PLANNER_ENV_KEYS,
)


def _check_frozen_planner_env() -> None:
    """Thread-safe guard against mid-process mutation between CPU planner and CUDA FFI DSO init."""
    global _PINNED_PLANNER_ENV
    cur = tuple(os.environ.get(k) for k in _PINNED_PLANNER_ENV_KEYS)
    with _PINNED_PLANNER_ENV_LOCK:
        if _PINNED_PLANNER_ENV is None:
            _PINNED_PLANNER_ENV = cur
            return
        pinned = _PINNED_PLANNER_ENV
    if cur != pinned:
        raise RuntimeError(
            "Planner geometry env flags changed mid-process after first initialization: "
            f"{dict(zip(_PINNED_PLANNER_ENV_KEYS, pinned))} -> "
            f"{dict(zip(_PINNED_PLANNER_ENV_KEYS, cur))}. Set these before launching Python."
        )


def _plan_for_call(
    arch_id: int,
    L: int,
    num_blocks: int,
    preset: int,
    custom_save_mask: int,
    opm_first: bool,
    ta_layout_mode: int,
    ta_db_atomic_mode: int,
    *,
    n_msa: int = 1,
    graded_full_blocks: int = 0,
    graded_high_preset: int = 0,
    high_save_mask: int = 0,
    total_vram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    workers_per_gpu: int = 1,
    num_resident_models: int = _DEFAULT_RESIDENT_MODELS,
    multi_state_count: int | None = None,
    include_ext_reclaim: bool = False,
    dev_ord: int | None = None,
    fp8_tape_mode_override: int | None = None,
) -> trunk_build.TapePlanResult:
    _check_frozen_planner_env()
    use_f1_or_split = None if ta_layout_mode == 0 else (ta_layout_mode == 1)
    db_atomic = None if ta_db_atomic_mode == 0 else (ta_db_atomic_mode == 1)
    tot_vram, free_vram = _resolve_vram_budget(
        preset=preset, total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
        reclaim_slots=((_EXT_TAPE_SLOT_MAIN,) if include_ext_reclaim else ()),
        dev_ord=dev_ord,
    )
    eff_states = max(
        1, int(_MULTI_STATE_COUNT.get() if multi_state_count is None else multi_state_count)
    )
    eff_opm_first = bool(opm_first) and int(n_msa) >= 2
    fp8_tm_mode = fp8_tape_mode() if fp8_tape_mode_override is None else int(fp8_tape_mode_override)
    plan = trunk_build.plan_trunk_tape(
        arch_id=arch_id,
        L=L,
        N_msa=n_msa,
        num_blocks=num_blocks,
        preset=preset,
        total_vram_bytes=tot_vram,
        free_vram_bytes=free_vram,
        workers_per_gpu=workers_per_gpu,
        num_resident_models=num_resident_models,
        multi_state_count=eff_states,
        custom_save_mask=custom_save_mask,
        graded_full_blocks=graded_full_blocks,
        graded_high_preset=graded_high_preset,
        high_save_mask=high_save_mask,
        opm_first=eff_opm_first,
        use_f1_or_split=use_f1_or_split,
        db_atomic=db_atomic,
        fp8_tape_mode=fp8_tm_mode,
    )
    if (
        multi_state_count is None
        and eff_states >= 2
        and preset == trunk_build.TC2_TAPE_TIER_AUTO
        and plan is not None
        and plan.status in (trunk_build.TC2_OK, trunk_build.TC2_ERR_OOM)
    ):
        state_lens = _MULTI_STATE_LENGTHS.get()
        if len(state_lens) >= 2 and len(set(state_lens)) >= 2 and L in state_lens:
            # Always validate per-state + aggregate feasibility across all distinct state lengths.
            plans_by_len: dict[int, trunk_build.TapePlanResult] = {int(L): plan}
            uniform_ok = (plan.status == trunk_build.TC2_OK and plan.fits_budget)
            peer_err_status: int | None = None
            for sl in set(state_lens):
                sl_i = int(sl)
                if sl_i in plans_by_len:
                    continue
                sp = trunk_build.plan_trunk_tape(
                    arch_id=arch_id, L=sl_i, N_msa=n_msa, num_blocks=num_blocks,
                    preset=preset, total_vram_bytes=tot_vram, free_vram_bytes=free_vram,
                    workers_per_gpu=workers_per_gpu, num_resident_models=num_resident_models,
                    multi_state_count=eff_states, custom_save_mask=custom_save_mask,
                    graded_full_blocks=graded_full_blocks, graded_high_preset=graded_high_preset,
                    high_save_mask=high_save_mask, opm_first=opm_first,
                    use_f1_or_split=use_f1_or_split, db_atomic=db_atomic,
                    fp8_tape_mode=fp8_tm_mode,
                )
                if sp.status not in (trunk_build.TC2_OK, trunk_build.TC2_ERR_OOM):
                    peer_err_status = int(sp.status)
                    break
                plans_by_len[sl_i] = sp
                if sp.status != trunk_build.TC2_OK or not sp.fits_budget:
                    uniform_ok = False
            if peer_err_status is not None:
                return dataclasses.replace(plan, status=peer_err_status, fits_budget=False)
            agg_bytes = int(plan.estimated_total_vram_bytes)
            if uniform_ok:
                eff_cap = min(int(tot_vram), int(free_vram)) if int(free_vram) > 0 else int(tot_vram)
                per_worker_cap = eff_cap // max(1, int(workers_per_gpu))
                all_ps = [plans_by_len[int(sl)] for sl in state_lens]
                sum_tapes = sum(int(p.total_tape_bytes) for p in all_ps)
                max_ov = max(
                    max(0, int(p.estimated_total_vram_bytes) - int(p.total_tape_bytes) * eff_states)
                    for p in all_ps
                )
                agg_bytes = sum_tapes + max_ov
                if agg_bytes > per_worker_cap:
                    uniform_ok = False
            if not uniform_ok:
                allow_t1_fallback = (
                    custom_save_mask == 0
                    and graded_full_blocks == 0
                    and graded_high_preset == 0
                    and high_save_mask == 0
                )
                if allow_t1_fallback:
                    alt = _hetero_t1_fallback_plan(
                        arch_id=arch_id, L=L, state_lengths=state_lens, num_blocks=num_blocks,
                        n_msa=n_msa, tot_vram=tot_vram, free_vram=free_vram,
                        workers_per_gpu=workers_per_gpu, num_resident_models=num_resident_models,
                        opm_first=opm_first, use_f1_or_split=use_f1_or_split, db_atomic=db_atomic,
                        fp8_tape_mode=fp8_tm_mode,
                    )
                    if alt is not None:
                        return alt
                return dataclasses.replace(
                    plan,
                    status=trunk_build.TC2_ERR_OOM,
                    fits_budget=False,
                    estimated_total_vram_bytes=max(int(plan.estimated_total_vram_bytes), agg_bytes),
                )
    return plan


def _make_pair_stack_op(
    *,
    arch_tag: str,
    dev_ord: int,
    lib: ctypes.CDLL,
    num_blocks: int,
    preset: int,
    custom_save_mask: int,
    use_dropout: bool,
    opm_first: bool,
    ta_layout_mode: int,
    ta_db_atomic_mode: int,
    eps_tm_in: float,
    eps_tm_out: float,
    eps_ta: float,
    cmdbuf: bool,
    total_vram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    workers_per_gpu: int = 1,
    num_resident_models: int = _DEFAULT_RESIDENT_MODELS,
):
    aid = trunk_build.ARCH_IDS[arch_tag]
    fwd_name = _target_name("tc2_trunk_pair_fwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    nosave_name = _target_name("tc2_trunk_pair_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    bwd_name = _target_name("tc2_trunk_pair_bwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)

    budget_kw = dict(
        total_vram_bytes=total_vram_bytes,
        free_vram_bytes=free_vram_bytes,
        workers_per_gpu=int(workers_per_gpu),
        num_resident_models=int(num_resident_models),
    )
    # PAIR_ONLY has no OPM/MSA; keep opm_first=False so it can never be misclassified as Extra-MSA.
    _ = opm_first
    common_attrs = dict(
        arch_id=np.int32(aid),
        num_blocks=np.int32(num_blocks),
        preset=np.int32(preset),
        use_dropout=np.int32(1 if use_dropout else 0),
        custom_save_mask=np.int32(custom_save_mask),
        opm_first=np.int32(0),
        ta_layout_mode=np.int32(ta_layout_mode),
        ta_db_atomic_mode=np.int32(ta_db_atomic_mode),
        eps_tm_in=np.float32(eps_tm_in),
        eps_tm_out=np.float32(eps_tm_out),
        eps_ta=np.float32(eps_ta),
        block_tap_idx=np.int32(-1),
        run_flags=capture_run_flags(),
        raw_block_payload=np.int32(0),
        include_pair_trans=np.int32(0),
    )

    @jax.custom_vjp
    def _op(z_in, seq_mask_u8, slab, keep_pair_u8, pair_kr_f32):
        l_dim = int(z_in.shape[0])
        p0 = _plan_for_call(
            aid, l_dim, num_blocks, trunk_build.TC2_TAPE_TIER_0_NONE, 0,
            opm_first, ta_layout_mode, ta_db_atomic_mode, **budget_kw,
        )
        extra = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, 1, 0))
        sc_bytes = max(256, p0.peak_scratch_bytes + extra)
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
        )
        return jax.ffi.ffi_call(nosave_name, out_types, vmap_method="sequential")(
            z_in, seq_mask_u8, slab, keep_pair_u8, pair_kr_f32,
            **{**common_attrs, "preset": np.int32(trunk_build.TC2_TAPE_TIER_0_NONE)},
        )[0]

    def _fwd(z_in, seq_mask_u8, slab, keep_pair_u8, pair_kr_f32):
        l_dim = int(z_in.shape[0])
        plan = _plan_for_call(
            aid, l_dim, num_blocks, preset, custom_save_mask,
            opm_first, ta_layout_mode, ta_db_atomic_mode, **budget_kw,
        )
        if plan.status != trunk_build.TC2_OK or not plan.fits_budget:
            raise RuntimeError(
                f"PAIR_ONLY tape plan infeasible (status={plan.status}, est_bytes={plan.estimated_total_vram_bytes}, preset={preset})"
            )
        resolved_preset = int(plan.preset_effective)
        extra = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, 1, 0))
        tape_bytes = max(256, plan.total_tape_bytes)
        sc_bytes = max(256, plan.peak_scratch_bytes + extra)
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((tape_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            jax.ShapeDtypeStruct((sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
        )
        z_out, tape, _sc, _ws = jax.ffi.ffi_call(fwd_name, out_types, vmap_method="sequential")(
            z_in, seq_mask_u8, slab, keep_pair_u8, pair_kr_f32,
            **{**common_attrs, "preset": np.int32(resolved_preset)},
        )
        return z_out, (seq_mask_u8, slab, tape, keep_pair_u8, pair_kr_f32)

    def _bwd(res, dz_out):
        seq_mask_u8, slab, tape, keep_pair_u8, pair_kr_f32 = res
        l_dim = int(dz_out.shape[0])
        plan = _plan_for_call(
            aid, l_dim, num_blocks, preset, custom_save_mask,
            opm_first, ta_layout_mode, ta_db_atomic_mode, **budget_kw,
        )
        if plan.status != trunk_build.TC2_OK or not plan.fits_budget:
            raise RuntimeError(
                f"PAIR_ONLY tape plan infeasible (status={plan.status}, est_bytes={plan.estimated_total_vram_bytes}, preset={preset})"
            )
        resolved_preset = int(plan.preset_effective)
        extra = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, 1, 0))
        sc_bytes = max(256, plan.peak_scratch_bytes + extra)
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
        )
        dz_in = jax.ffi.ffi_call(bwd_name, out_types, vmap_method="sequential")(
            jnp.asarray(dz_out, jnp.bfloat16), seq_mask_u8, slab, tape, keep_pair_u8, pair_kr_f32,
            **{**common_attrs, "preset": np.int32(resolved_preset)},
        )[0]
        return (dz_in, None, None, None, None)

    _op.defvjp(_fwd, _bwd)
    return _op


def trunk_pair_stack(
    z: jax.Array,
    seq_mask_u8: jax.Array,
    slab: jax.Array,
    *,
    num_blocks: int = 48,
    preset: int = trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY,
    custom_save_mask: int = 0,
    keep_pair_u8: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    opm_first: bool = True,
    ta_layout_mode: int = 0,
    ta_db_atomic_mode: int = 0,
    eps_tm_in: float = 1e-5,
    eps_tm_out: float = 1e-5,
    eps_ta: float = 1e-5,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
    total_vram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    workers_per_gpu: int = 1,
    num_resident_models: int = _DEFAULT_RESIDENT_MODELS,
) -> jax.Array:
    """Execute 1..48 native Evoformer pair-stack blocks (TriMul out/in + TriAttn start/end)."""
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    l_dim = int(z.shape[0])
    resolved_preset = int(preset)
    if resolved_preset == trunk_build.TC2_TAPE_TIER_AUTO:
        # PAIR_ONLY bwd executes only uniform T4 or T1 (rejects T2/T3 partial masks).
        chosen = None
        for cand_tier in (
            trunk_build.TC2_TAPE_TIER_4_FULL_SAVE,
            trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY,
        ):
            cand_plan = _plan_for_call(
                aid, l_dim, int(num_blocks), int(cand_tier), int(custom_save_mask),
                bool(opm_first), int(ta_layout_mode), int(ta_db_atomic_mode),
                total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
                workers_per_gpu=int(workers_per_gpu), num_resident_models=int(num_resident_models),
            )
            if cand_plan.status == trunk_build.TC2_OK and cand_plan.fits_budget:
                chosen = int(cand_tier)
                break
            if cand_plan.status not in (trunk_build.TC2_OK, trunk_build.TC2_ERR_OOM):
                raise RuntimeError(f"plan_trunk_tape(AUTO) failed: status={cand_plan.status}")
        if chosen is None:
            raise RuntimeError(
                f"PAIR_ONLY AUTO tape plan infeasible for L={l_dim}, num_blocks={num_blocks}"
            )
        resolved_preset = chosen
    if use_dropout:
        if keep_pair_u8 is None or pair_kr_f32 is None:
            raise ValueError("use_dropout=True requires keep_pair_u8 and pair_kr_f32")
        kp = jnp.asarray(keep_pair_u8, jnp.uint8)
        kr = jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,))
    else:
        kp, kr = _dummy_keep_and_kr(num_blocks, l_dim)

    op = _make_pair_stack_op(
        arch_tag=arch_tag,
        dev_ord=dev_ord,
        lib=lib,
        num_blocks=int(num_blocks),
        preset=resolved_preset,
        custom_save_mask=int(custom_save_mask),
        use_dropout=bool(use_dropout),
        opm_first=bool(opm_first),
        ta_layout_mode=int(ta_layout_mode),
        ta_db_atomic_mode=int(ta_db_atomic_mode),
        eps_tm_in=float(eps_tm_in),
        eps_tm_out=float(eps_tm_out),
        eps_ta=float(eps_ta),
        cmdbuf=bool(cmdbuf),
        total_vram_bytes=total_vram_bytes,
        free_vram_bytes=free_vram_bytes,
        workers_per_gpu=int(workers_per_gpu),
        num_resident_models=int(num_resident_models),
    )
    return op(jnp.asarray(z, jnp.bfloat16), jnp.asarray(seq_mask_u8, jnp.uint8), slab, kp, kr)


def trunk_pair_stack_nosave(
    z: jax.Array,
    seq_mask_u8: jax.Array,
    slab: jax.Array,
    *,
    num_blocks: int = 48,
    keep_pair_u8: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    opm_first: bool = True,
    ta_layout_mode: int = 0,
    ta_db_atomic_mode: int = 0,
    eps_tm_in: float = 1e-5,
    eps_tm_out: float = 1e-5,
    eps_ta: float = 1e-5,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
) -> jax.Array:
    """Forward-only TIER_0_NONE ping-pong pair stack (zero backward tape allocation)."""
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    l_dim = int(z.shape[0])
    if use_dropout:
        if keep_pair_u8 is None or pair_kr_f32 is None:
            raise ValueError("use_dropout=True requires keep_pair_u8 and pair_kr_f32")
        kp = jnp.asarray(keep_pair_u8, jnp.uint8)
        kr = jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,))
    else:
        kp, kr = _dummy_keep_and_kr(num_blocks, l_dim)

    # PAIR_ONLY has no OPM/MSA; pass opm_first=False to planner & FFI so Extra-MSA NOPS never applies.
    _ = opm_first
    p0 = _plan_for_call(aid, l_dim, num_blocks, trunk_build.TC2_TAPE_TIER_0_NONE, 0, False, ta_layout_mode, ta_db_atomic_mode)
    extra = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, 1, 0))
    sc_bytes = max(256, p0.peak_scratch_bytes + extra)
    nosave_name = _target_name("tc2_trunk_pair_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    out_types = (
        jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
        jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
    )
    return jax.ffi.ffi_call(nosave_name, out_types, vmap_method="sequential")(
        jnp.asarray(z, jnp.bfloat16), jnp.asarray(seq_mask_u8, jnp.uint8), slab, kp, kr,
        arch_id=np.int32(aid),
        num_blocks=np.int32(num_blocks),
        preset=np.int32(trunk_build.TC2_TAPE_TIER_0_NONE),
        use_dropout=np.int32(1 if use_dropout else 0),
        custom_save_mask=np.int32(0),
        opm_first=np.int32(0),
        ta_layout_mode=np.int32(ta_layout_mode),
        ta_db_atomic_mode=np.int32(ta_db_atomic_mode),
        eps_tm_in=np.float32(eps_tm_in),
        eps_tm_out=np.float32(eps_tm_out),
        eps_ta=np.float32(eps_ta),
        block_tap_idx=np.int32(-1),
        run_flags=capture_run_flags(),
        raw_block_payload=np.int32(0),
        include_pair_trans=np.int32(0),
    )[0]


def trunk_pair_stack_diag(
    z: jax.Array,
    seq_mask_u8: jax.Array,
    slab: jax.Array,
    *,
    num_blocks: int = 48,
    preset: int = trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY,
    block_tap_idx: int = -1,
    keep_pair_u8: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    cmdbuf: bool = False,
    cc: tuple[int, int] | None = None,
    total_vram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    workers_per_gpu: int = 1,
    num_resident_models: int = _DEFAULT_RESIDENT_MODELS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Diagnostic forward returning (z_out, tap_out[L,L,128], block_summary[N_blk, 2])."""
    nb = int(num_blocks)
    tap_idx = (nb - 1) if int(block_tap_idx) == -1 else int(block_tap_idx)
    if not (0 <= tap_idx < nb):
        raise ValueError(f"block_tap_idx={block_tap_idx} out of range [-1, {nb - 1}]")
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    l_dim = int(z.shape[0])
    if use_dropout:
        kp = jnp.asarray(keep_pair_u8, jnp.uint8)
        kr = jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,))
    else:
        kp, kr = _dummy_keep_and_kr(nb, l_dim)
    plan = _plan_for_call(
        aid, l_dim, nb, int(preset), 0, False, 0, 0,
        total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
        workers_per_gpu=int(workers_per_gpu), num_resident_models=int(num_resident_models),
    )
    resolved_preset = int(plan.preset_effective)
    extra = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, 1, 0))
    diag_name = _target_name("tc2_trunk_pair_fwd_diag", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    out_types = (
        jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((max(256, plan.total_tape_bytes) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
        jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((nb, 2), jnp.float32),
        jax.ShapeDtypeStruct((max(256, plan.peak_scratch_bytes + extra) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
        jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
    )
    z_out, _tape, tap_out, summary, _sc, _ws = jax.ffi.ffi_call(
        diag_name, out_types, vmap_method="sequential"
    )(
        jnp.asarray(z, jnp.bfloat16), jnp.asarray(seq_mask_u8, jnp.uint8), slab, kp, kr,
        arch_id=np.int32(aid),
        num_blocks=np.int32(nb),
        preset=np.int32(resolved_preset),
        use_dropout=np.int32(1 if use_dropout else 0),
        custom_save_mask=np.int32(0),
        opm_first=np.int32(1),
        ta_layout_mode=np.int32(0),
        ta_db_atomic_mode=np.int32(0),
        eps_tm_in=np.float32(1e-5),
        eps_tm_out=np.float32(1e-5),
        eps_ta=np.float32(1e-5),
        block_tap_idx=np.int32(tap_idx),
        run_flags=capture_run_flags(),
    )
    return z_out, tap_out, summary


# Exact weight layout constants mirroring csrc/core/core/tc2_weight_layout.hpp.
def _wl_align256(n: int) -> int:
    return (int(n) + 255) & ~255


_WL_TABLE_OFFSET = _wl_align256(64)  # sizeof(Tc2WeightSlabHeader) == 64
_WL_BLK_DESC_SIZE = 240              # sizeof(Tc2BlockWeightOffsets) == 240
_WL_OPM_BYTES = _wl_align256(2 * 256 * 4) + 2 * _wl_align256(256 * 32 * 2) + _wl_align256(2 * 32 * 4) + _wl_align256(32 * 32 * 128 * 2) + _wl_align256(128 * 4)
_WL_MSA_ROW_BYTES = _wl_align256(2 * 256 * 4) + _wl_align256(2 * 128 * 4) + _wl_align256(4 * 256 * 256 * 2) + _wl_align256(128 * 8 * 2) + _wl_align256(256 * 4) + _wl_align256(256 * 256 * 2) + _wl_align256(256 * 4)
_WL_MSA_COL_BYTES = _wl_align256(2 * 256 * 4) + _wl_align256(4 * 256 * 256 * 2) + _wl_align256(256 * 4) + _wl_align256(256 * 256 * 2) + _wl_align256(256 * 4)
_WL_MSA_TRANS_BYTES = _wl_align256(2 * 256 * 4) + _wl_align256(256 * 1024 * 2) + _wl_align256(1024 * 4) + _wl_align256(1024 * 256 * 2) + _wl_align256(256 * 4)
_WL_PAIR_TRANS_BYTES = _wl_align256(2 * 128 * 4) + _wl_align256(128 * 512 * 2) + _wl_align256(512 * 4) + _wl_align256(512 * 128 * 2) + _wl_align256(128 * 4)
_WL_FIXED_BLK_BYTES = _WL_OPM_BYTES + _WL_MSA_ROW_BYTES + _WL_MSA_COL_BYTES + _WL_MSA_TRANS_BYTES + _WL_PAIR_TRANS_BYTES
_WL_BLK_BYTES_SM80 = _WL_FIXED_BLK_BYTES + 2 * 402432 + 2 * 709376
_WL_BLK_BYTES_SM90 = _WL_FIXED_BLK_BYTES + 2 * 365568 + 2 * 172032


def _wl_data_offset(num_blocks: int) -> int:
    return _WL_TABLE_OFFSET + _wl_align256(_WL_BLK_DESC_SIZE * int(num_blocks))


def _wl_block_bytes(arch_id: int) -> int:
    return _WL_BLK_BYTES_SM90 if int(arch_id) in (90, 100) else _WL_BLK_BYTES_SM80


def _wl_total_slab_bytes(arch_id: int, num_blocks: int) -> int:
    return _wl_data_offset(num_blocks) + _wl_block_bytes(arch_id) * int(num_blocks)


def _resolve_arch_id_opt(arch_id: int | None, cc: tuple[int, int] | None) -> int:
    if arch_id is not None:
        return int(arch_id)
    if cc is not None:
        return int(trunk_build.ARCH_IDS[trunk_build.arch_flags(cc)[0]])
    try:
        from ariax_formers.core import cuda_env as _accel_cuda
        return int(trunk_build.ARCH_IDS[trunk_build.arch_flags(_accel_cuda.cuda_compute_capability())[0]])
    except Exception:
        return 120


def _bf16_enabled_for_call(global_config: Any) -> bool:
    """Return True when global_config.bfloat16 is enabled or AFM_FORCE_BF16=1 is explicitly set."""
    if global_config is not None and bool(global_config.get("bfloat16", False)):
        return True
    return _afm_env.get_env_raw("AFM_FORCE_BF16", default="0") == "1"


def auto_pad16_enabled() -> bool:
    """Return True when automatic Blackwell b=16 internal length padding is enabled (default ON).

    Checks ``AFM_PAD16`` (canonical benchmark toggle) and ``AFM_AUTO_PAD16`` (engine toggle);
    if either is explicitly set to ``"0"``, padding is disabled.
    """
    raw = os.environ.get("AFM_PAD16")
    if raw is not None and raw.strip() != "":
        return raw.strip() != "0"
    return os.environ.get("AFM_AUTO_PAD16", "1").strip() != "0"


def auto_pad16_target_length(
    l_dim: int,
    *,
    arch_id: int | None = None,
    cc: tuple[int, int] | None = None,
) -> int:
    """Return padded length Lp = ((L+15)&~15) on SM80/86/89/120a when L>=128, L%16!=0, Lp<=2048."""
    L = int(l_dim)
    if not auto_pad16_enabled() or L < 128 or (L & 15) == 0:
        return L
    aid = _resolve_arch_id_opt(arch_id, cc)
    if aid not in (80, 86, 89, 120):
        return L
    lp = (L + 15) & ~15
    return lp if lp <= 2048 else L


def _pad_axis_zero(arr: jax.Array, axis: int, target_len: int) -> jax.Array:
    cur = int(arr.shape[axis])
    if cur >= target_len:
        return arr
    pad_spec = [(0, 0)] * arr.ndim
    pad_spec[axis] = (0, target_len - cur)
    return jnp.pad(arr, pad_spec)


def _maybe_pad_to_16(
    *,
    l_dim: int,
    arch_id: int | None = None,
    cc: tuple[int, int] | None = None,
    z_in: jax.Array | None = None,
    m_in: jax.Array | None = None,
    tmpl_in: jax.Array | None = None,
    seq_mask_u8: jax.Array | None = None,
    msa_mask_u8: jax.Array | None = None,
    pair_mask_2d_u8: jax.Array | None = None,
    keep_pair_u8: jax.Array | None = None,
    keep_msa_u8: jax.Array | None = None,
    keep_tmpl_u8: jax.Array | None = None,
) -> tuple[int, dict[str, jax.Array | None]]:
    """Zero-pad activations and ALREADY-DRAWN logical-L masks along length axes to Lp.

    Preserves exact ThreeFry Bernoulli draws for valid residues 0..L-1 while setting
    padded tail L..Lp-1 to seq_mask=0 AND keep=0.
    """
    lp = auto_pad16_target_length(l_dim, arch_id=arch_id, cc=cc)
    out: dict[str, jax.Array | None] = {
        "z_in": z_in,
        "m_in": m_in,
        "tmpl_in": tmpl_in,
        "seq_mask_u8": seq_mask_u8,
        "msa_mask_u8": msa_mask_u8,
        "pair_mask_2d_u8": pair_mask_2d_u8,
        "keep_pair_u8": keep_pair_u8,
        "keep_msa_u8": keep_msa_u8,
        "keep_tmpl_u8": keep_tmpl_u8,
    }
    if lp == int(l_dim):
        return lp, out
    if z_in is not None:
        out["z_in"] = _pad_axis_zero(_pad_axis_zero(z_in, 0, lp), 1, lp)
    if m_in is not None:
        out["m_in"] = _pad_axis_zero(m_in, 1, lp)
    if tmpl_in is not None:
        out["tmpl_in"] = _pad_axis_zero(_pad_axis_zero(tmpl_in, 1, lp), 2, lp)
    if seq_mask_u8 is not None:
        out["seq_mask_u8"] = _pad_axis_zero(seq_mask_u8, 0, lp)
    if msa_mask_u8 is not None:
        out["msa_mask_u8"] = _pad_axis_zero(msa_mask_u8, 1, lp)
    if pair_mask_2d_u8 is not None:
        out["pair_mask_2d_u8"] = _pad_axis_zero(_pad_axis_zero(pair_mask_2d_u8, 0, lp), 1, lp)
    if keep_pair_u8 is not None:
        out["keep_pair_u8"] = _pad_axis_zero(keep_pair_u8, 2, lp)
    if keep_msa_u8 is not None:
        out["keep_msa_u8"] = _pad_axis_zero(keep_msa_u8, 1, lp)
    if keep_tmpl_u8 is not None:
        out["keep_tmpl_u8"] = _pad_axis_zero(keep_tmpl_u8, 3, lp)
    return lp, out


def slice_evo_slab_blocks(
    slab: Any,
    num_blocks: int,
    *,
    arch_id: int | None = None,
    cc: tuple[int, int] | None = None,
) -> jax.Array:
    """Return a zero-copy ``[num_blocks, block_stride]`` uint8 view of block payloads."""
    nb = int(num_blocks)
    if nb < 1 or nb > 48:
        raise ValueError(f"num_blocks={nb} out of range [1, 48]")
    if isinstance(slab, _NativeTrunkSlab):
        if slab._verified_token is not _SLAB_PROVENANCE_TOKEN:
            raise ValueError("Invalid _NativeTrunkSlab provenance token")
        if slab.stage_kind not in ("main", "extra"):
            raise ValueError(f"Expected main/extra slab, got stage_kind={slab.stage_kind!r}")
        if slab.num_blocks is not None and int(slab.num_blocks) != nb:
            raise ValueError(f"Slab num_blocks mismatch: {slab.num_blocks} != {nb}")
        aid = int(slab.arch_id) if (arch_id is None and slab.arch_id is not None) else _resolve_arch_id_opt(arch_id, cc)
        if slab.arch_id is not None and int(slab.arch_id) != aid:
            raise ValueError(f"Slab arch_id mismatch: {slab.arch_id} != {aid}")
        raw = slab.slab
    else:
        raw = slab
        aid = _resolve_arch_id_opt(arch_id, cc)
    data_off = _wl_data_offset(nb)
    blk_bytes = _wl_block_bytes(aid)
    expected = data_off + nb * blk_bytes
    if raw.ndim != 1 or raw.dtype != jnp.uint8:
        raise ValueError(
            f"Slab shape/dtype/size mismatch: got shape={getattr(raw, 'shape', None)} "
            f"dtype={getattr(raw, 'dtype', None)} size={int(raw.size)}, expected {expected} uint8 bytes "
            f"(arch_id={aid}, num_blocks={nb})"
        )
    raw_size = int(raw.size)
    if raw_size == expected:
        pad = 0
    elif raw_size == expected + _XLA_ALIGN_PAD_BYTES:
        if _is_jax_tracer(raw):
            raise ValueError(
                "Cannot zero-copy slice a padded traced weight slab without a concrete device address"
            )
        addr = int(raw.unsafe_buffer_pointer()) if hasattr(raw, "unsafe_buffer_pointer") else 0
        pad = ((-addr) & (_XLA_ALIGN_PAD_BYTES - 1)) if addr else 0
    else:
        raise ValueError(
            f"Slab shape/dtype/size mismatch: got shape={getattr(raw, 'shape', None)} "
            f"dtype={getattr(raw, 'dtype', None)} size={raw_size}, expected {expected} uint8 bytes "
            f"(arch_id={aid}, num_blocks={nb})"
        )
    return jax.lax.slice_in_dim(raw, pad + data_off, pad + data_off + nb * blk_bytes).reshape((nb, blk_bytes))


def trunk_pair_step_from_evo_slab(
    z_in: jax.Array,
    seq_mask_u8: jax.Array,
    block_payload_1d: jax.Array,
    *,
    include_pair_trans: bool = True,
    keep_pair_u8: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    save_for_bwd: bool = False,
    require_grad: bool = False,
    preset: int = trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY,
    arch_id: int | None = None,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool | None = None,
) -> jax.Array:
    """Execute one Evoformer/ExtraMSA block's 4 or 5 Pair sublayers from a raw block slice.

    Zero-copy, capture-safe (CMDBUF=1), and supports automatic Blackwell b=16 padding.
    """
    eff_cmdbuf = _afm_env.cmdbuf_enabled() if cmdbuf is None else bool(cmdbuf)
    eff_cc = cc
    if eff_cc is None and arch_id is not None:
        _aid_to_cc = {80: (8, 0), 86: (8, 6), 89: (8, 9), 90: (9, 0), 100: (10, 0), 120: (12, 0)}
        eff_cc = _aid_to_cc.get(int(arch_id))
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=eff_cc, cmdbuf=eff_cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    if arch_id is not None and int(arch_id) != aid:
        raise ValueError(f"arch_id mismatch: {arch_id} != {aid}")
    expected_blk = _wl_block_bytes(aid)
    if block_payload_1d.ndim != 1 or block_payload_1d.dtype != jnp.uint8 or int(block_payload_1d.size) != expected_blk:
        raise ValueError(
            f"block_payload_1d must be 1D uint8 of size {expected_blk}, got "
            f"shape={block_payload_1d.shape} dtype={block_payload_1d.dtype}"
        )
    l_orig = int(z_in.shape[0])
    use_drop = keep_pair_u8 is not None and pair_kr_f32 is not None
    if use_drop:
        kp_in = jnp.asarray(keep_pair_u8, jnp.uint8)
        if kp_in.shape != (1, 4, l_orig, 128):
            raise ValueError(f"keep_pair_u8 must have shape (1, 4, {l_orig}, 128), got {kp_in.shape}")
        kr_arr = jnp.asarray(pair_kr_f32, jnp.float32).reshape((-1,))
        kr_in = kr_arr[:1] if int(kr_arr.size) >= 1 else jnp.asarray([1.0], jnp.float32)
    else:
        kp_in = jnp.ones((1, 4, l_orig, 128), jnp.uint8)
        kr_in = jnp.asarray([1.0], jnp.float32)

    l_pad, padded = _maybe_pad_to_16(
        l_dim=l_orig,
        arch_id=aid,
        z_in=jnp.asarray(z_in, jnp.bfloat16),
        seq_mask_u8=jnp.asarray(seq_mask_u8, jnp.uint8),
        keep_pair_u8=kp_in,
    )
    z_p = padded["z_in"]
    sm_p = padded["seq_mask_u8"]
    kp_p = padded["keep_pair_u8"]

    inc_pt_i = np.int32(1 if include_pair_trans else 0)
    common_attrs = dict(
        arch_id=np.int32(aid),
        num_blocks=np.int32(1),
        preset=np.int32(preset),
        use_dropout=np.int32(1 if use_drop else 0),
        custom_save_mask=np.int32(0),
        opm_first=np.int32(1),
        ta_layout_mode=np.int32(0),
        ta_db_atomic_mode=np.int32(0),
        eps_tm_in=np.float32(1e-5),
        eps_tm_out=np.float32(1e-5),
        eps_ta=np.float32(1e-5),
        block_tap_idx=np.int32(-1),
        run_flags=capture_run_flags(),
        raw_block_payload=np.int32(1),
        include_pair_trans=inc_pt_i,
    )

    extra = int(lib.tc2_trunk_extra_scratch_bytes(l_pad, 1, 0))
    p0 = _plan_for_call(aid, l_pad, 1, trunk_build.TC2_TAPE_TIER_0_NONE, 0, True, 0, 0)
    sc0_bytes = max(256, p0.peak_scratch_bytes + extra)
    nosave_name = _target_name("tc2_trunk_pair_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=eff_cmdbuf)
    fwd_name = _target_name("tc2_trunk_pair_fwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=eff_cmdbuf)
    bwd_name = _target_name("tc2_trunk_pair_bwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=eff_cmdbuf)
    resolved_preset = int(preset)
    if resolved_preset == trunk_build.TC2_TAPE_TIER_AUTO:
        resolved_preset = int(trunk_build.TC2_TAPE_TIER_4_FULL_SAVE)

    # Always run through @jax.custom_vjp so JIT-before-grad still differentiates;
    # pure forward traces only _step (nosave FFI) and never plans/allocates a bwd tape.
    def _resolve_bwd_plan() -> tuple[int, int, int]:
        plan = _plan_for_call(aid, l_pad, 1, resolved_preset, 0, True, 0, 0)
        if plan.status != trunk_build.TC2_OK:
            raise RuntimeError(f"pair_step tape plan infeasible (status={plan.status}, preset={resolved_preset})")
        return int(plan.preset_effective), max(256, plan.total_tape_bytes), max(256, plan.peak_scratch_bytes + extra)

    if require_grad or save_for_bwd:
        eager_plan = _resolve_bwd_plan()
    else:
        eager_plan = None

    @jax.custom_vjp
    def _step(zp, smp, blk, kpp, krp):
        return jax.ffi.ffi_call(
            nosave_name,
            (
                jax.ShapeDtypeStruct((l_pad, l_pad, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((sc0_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(
            zp, smp, blk, kpp, krp,
            **{**common_attrs, "preset": np.int32(trunk_build.TC2_TAPE_TIER_0_NONE)},
        )[0]

    def _step_fwd(zp, smp, blk, kpp, krp):
        eff_preset, tape_bytes, sc_bytes = eager_plan if eager_plan is not None else _resolve_bwd_plan()
        zo, tape, _sc, _ws = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((l_pad, l_pad, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((tape_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(zp, smp, blk, kpp, krp, **{**common_attrs, "preset": np.int32(eff_preset)})
        return zo, (smp, blk, tape, kpp, krp)

    def _step_bwd(res, dz_out):
        smp, blk, tape, kpp, krp = res
        eff_preset, _tape_bytes, sc_bytes = eager_plan if eager_plan is not None else _resolve_bwd_plan()
        dz_in = jax.ffi.ffi_call(
            bwd_name,
            (
                jax.ShapeDtypeStruct((l_pad, l_pad, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(
            jnp.asarray(dz_out, jnp.bfloat16), smp, blk, tape, kpp, krp,
            **{**common_attrs, "preset": np.int32(eff_preset)},
        )[0]
        return (dz_in, None, None, None, None)

    _step.defvjp(_step_fwd, _step_bwd)
    return _step(z_p, sm_p, block_payload_1d, kp_p, kr_in)[:l_orig, :l_orig, :]


def _unwrap_slab_provenance(
    slab: Any, slab_is_full_evo: bool | None
) -> tuple[jax.Array, bool]:
    """Fail-closed provenance check carrying unforgeable _NativeTrunkSlab metadata across jax.jit."""
    # Always verify wrapper token and registered packer provenance first so conflicts fail closed.
    is_wrap = isinstance(slab, _NativeTrunkSlab)
    if is_wrap:
        if getattr(slab, "_verified_token", None) is not _SLAB_PROVENANCE_TOKEN:
            raise ValueError("Unverified _NativeTrunkSlab provenance token")
        if slab.stage_kind != "main":
            raise ValueError(f"Cross-stage slab substitution for main: got {slab.stage_kind!r}")
        raw = slab.slab
        reg_prov = _lookup_slab_kind(raw)
        if slab_is_full_evo is not None and bool(slab_is_full_evo) != slab.is_full_evo:
            raise ValueError(
                f"Conflicting slab provenance: wrapper is_full_evo={slab.is_full_evo} "
                f"vs explicit slab_is_full_evo={bool(slab_is_full_evo)}"
            )
        if reg_prov is not None and (reg_prov == 1) != slab.is_full_evo:
            raise ValueError(
                f"Conflicting slab provenance: wrapper is_full_evo={slab.is_full_evo} "
                f"vs registered slab kind={reg_prov == 1}"
            )
        return raw, slab.is_full_evo
    raw = slab
    reg_prov = _lookup_slab_kind(raw)
    if reg_prov is not None:
        if slab_is_full_evo is not None and bool(slab_is_full_evo) != (reg_prov == 1):
            raise ValueError(
                f"Conflicting slab provenance: registered slab kind={reg_prov == 1} "
                f"vs explicit slab_is_full_evo={bool(slab_is_full_evo)}"
            )
        return raw, (reg_prov == 1)
    if _is_jax_tracer(raw):
        raise ValueError(
            "Cannot verify FULL_EVO slab provenance for raw/traced slab; "
            "pass a packer-issued _NativeTrunkSlab into jax.jit"
        )
    if slab_is_full_evo is not None:
        return raw, bool(slab_is_full_evo)
    raise ValueError(
        "Cannot verify FULL_EVO slab provenance for raw/traced slab; pass a packer-issued slab "
        "or explicit slab_is_full_evo=True/False"
    )


def trunk_evoformer_stack(
    m_in: jax.Array,
    z_in: jax.Array,
    seq_mask_u8: jax.Array,
    msa_mask_u8: jax.Array,
    slab: Any,
    *,
    num_blocks: int = 48,
    preset: int = trunk_build.TC2_TAPE_TIER_AUTO,
    custom_save_mask: int = 0,
    graded_full_blocks: int = 0,
    graded_high_preset: int = 0,
    high_save_mask: int = 0,
    keep_msa_u8: jax.Array | None = None,
    keep_pair_u8: jax.Array | None = None,
    msa_kr_f32: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    opm_first: bool = True,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
    total_vram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    workers_per_gpu: int = 1,
    num_resident_models: int = _DEFAULT_RESIDENT_MODELS,
    slab_is_full_evo: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Full 9-sublayer Evoformer custom_vjp wrapper (supports T1..T4, composable masks, and mixed AUTO)."""
    raw_slab, eff_full_evo = _unwrap_slab_provenance(slab, slab_is_full_evo)
    if not eff_full_evo:
        raise ValueError("PAIR_ONLY slab rejected for FULL_EVO trunk_evoformer_stack")
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    mxfp8_epoch = 0
    if isinstance(slab, _NativeTrunkSlab):
        mxfp8_epoch = int(getattr(slab, "_mxfp8_epoch", 0) or 0)
    if fp8_enabled() and arch_tag == "sm120a":
        if not _is_jax_tracer(raw_slab):
            mxfp8_epoch = _prepare_mxfp8_slab_impl(
                raw_slab, int(num_blocks), arch_tag=arch_tag, dev_ord=dev_ord, lib=lib,
                slab_is_full_evo=eff_full_evo,
            )
        elif mxfp8_epoch == 0:
            raise ValueError(
                "Cannot run sm_120a MXFP8 on a traced slab without a pre-registered non-zero "
                "mxfp8_epoch; pack outside jax.jit with BC2_CUDA_FP8=1 or call prepare_mxfp8_slab first"
            )
    aid = trunk_build.ARCH_IDS[arch_tag]
    fwd_name = _target_name("tc2_trunk_evo_fwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    fwd_ext_name = _target_name("tc2_trunk_evo_fwd_ext", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    bwd_name = _target_name("tc2_trunk_evo_bwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    bwd_ext_name = _target_name("tc2_trunk_evo_bwd_ext", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    l_orig = int(z_in.shape[0])
    n_msa = int(m_in.shape[0])
    if l_orig <= 0 or l_orig > 2048:
        raise ValueError(f"Unsupported FULL_EVO length L={l_orig}; expected 1..2048")
    is_deep_t0 = n_msa > 8
    if is_deep_t0:
        if n_msa > 512 or not deep_msa_t0_enabled():
            raise ValueError(f"Unsupported deep FULL_EVO N_msa={n_msa}; expected 9..512 with AFM_DEEP_MSA_T0!=0")
        if (
            use_dropout
            or int(preset) != trunk_build.TC2_TAPE_TIER_0_NONE
            or int(custom_save_mask) != 0
            or int(graded_full_blocks) != 0
            or int(graded_high_preset) != 0
            or int(high_save_mask) != 0
        ):
            raise ValueError("Deep-MSA (N_msa in 9..512) supports only T0 forward-only inference with use_dropout=False")
    if is_deep_t0:
        km_raw = None
        kp_raw = None
    else:
        km_raw = jnp.asarray(keep_msa_u8, jnp.uint8) if keep_msa_u8 is not None else jnp.ones((num_blocks, l_orig, 256), jnp.uint8)
        kp_raw = jnp.asarray(keep_pair_u8, jnp.uint8) if keep_pair_u8 is not None else jnp.ones((num_blocks, 4, l_orig, 128), jnp.uint8)
    l_dim, _padded = _maybe_pad_to_16(
        l_dim=l_orig,
        arch_id=aid,
        m_in=jnp.asarray(m_in, jnp.bfloat16),
        z_in=jnp.asarray(z_in, jnp.bfloat16),
        seq_mask_u8=jnp.asarray(seq_mask_u8, jnp.uint8),
        msa_mask_u8=jnp.asarray(msa_mask_u8, jnp.uint8),
        keep_msa_u8=km_raw,
        keep_pair_u8=kp_raw,
    )
    m_pad = _padded["m_in"]
    z_pad = _padded["z_in"]
    sm_pad = _padded["seq_mask_u8"]
    mm_pad = _padded["msa_mask_u8"]
    km = jnp.zeros((1, 1, 1), jnp.uint8) if is_deep_t0 else _padded["keep_msa_u8"]
    kp = jnp.zeros((1, 1, 1, 1), jnp.uint8) if is_deep_t0 else _padded["keep_pair_u8"]
    eff_states = max(1, int(_MULTI_STATE_COUNT.get()))
    eff_workers = max(1, int(workers_per_gpu))
    ext_eligible = (
        (not is_deep_t0)
        and external_tape_enabled()
        and jax.default_backend() == "gpu"
        and eff_states == 1
        and eff_workers == 1
        and total_vram_bytes is None
        and free_vram_bytes is None
        and hasattr(lib, "tc2_trunk_ext_tape_reserve")
        and _slab_ext_owner_matches_device(slab, raw_slab, arch_tag, dev_ord, _EXT_TAPE_SLOT_MAIN)
    )
    hybb_auto_gate = (
        int(preset) == trunk_build.TC2_TAPE_TIER_AUTO
        and fp8_tape_mode() == 1
        and fp8_tape_explicit() is None
    )

    def _plan_jax_main(include_reclaim: bool) -> trunk_build.TapePlanResult:
        if hybb_auto_gate:
            plan_bf16 = _plan_for_call(
                aid, l_dim, int(num_blocks), int(preset), int(custom_save_mask), bool(opm_first), 0, 0,
                n_msa=n_msa,
                graded_full_blocks=int(graded_full_blocks),
                graded_high_preset=int(graded_high_preset),
                high_save_mask=int(high_save_mask),
                total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
                workers_per_gpu=eff_workers, num_resident_models=int(num_resident_models),
                include_ext_reclaim=include_reclaim, dev_ord=dev_ord,
                fp8_tape_mode_override=0,
            )
            plan_hybb = _plan_for_call(
                aid, l_dim, int(num_blocks), int(preset), int(custom_save_mask), bool(opm_first), 0, 0,
                n_msa=n_msa,
                graded_full_blocks=int(graded_full_blocks),
                graded_high_preset=int(graded_high_preset),
                high_save_mask=int(high_save_mask),
                total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
                workers_per_gpu=eff_workers, num_resident_models=int(num_resident_models),
                include_ext_reclaim=include_reclaim, dev_ord=dev_ord,
                fp8_tape_mode_override=1,
            )
            return plan_hybb if _should_use_hybb_auto(aid, plan_bf16, plan_hybb) else plan_bf16
        return _plan_for_call(
            aid, l_dim, int(num_blocks), int(preset), int(custom_save_mask), bool(opm_first), 0, 0,
            n_msa=n_msa,
            graded_full_blocks=int(graded_full_blocks),
            graded_high_preset=int(graded_high_preset),
            high_save_mask=int(high_save_mask),
            total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
            workers_per_gpu=eff_workers, num_resident_models=int(num_resident_models),
            include_ext_reclaim=include_reclaim, dev_ord=dev_ord,
        )

    plan = _plan_jax_main(ext_eligible)
    if plan.status not in (trunk_build.TC2_OK, trunk_build.TC2_ERR_OOM):
        raise RuntimeError(f"plan_trunk_tape failed: status={plan.status}")

    # W14-4: Prefer fixed-base external native CUDA tape pool (outside JAX BFC) when
    # single-state, single-worker, GPU backend, and physical free HBM3 beats JAX BFC cap.
    ext_candidate_plan: trunk_build.TapePlanResult | None = None
    if ext_eligible and int(preset) == trunk_build.TC2_TAPE_TIER_AUTO:
        raw_ex_env = (_afm_env.get_env_str(
            "AFM_EXTRA_TAPE_TIER", aliases=("BC2_CUDA_NATIVE_EXTRA_TAPE_TIER",), default=""
        ) or "").lower()
        valid_ex = ("1", "2", "3", "4") if _extra_graded_enabled() else ("1", "4")
        forced_ex = int(raw_ex_env) if raw_ex_env in valid_ex else None
        with _ext_mps_lock(dev_ord):
            joint = _plan_joint_main_and_extra_auto(
                lib, aid, dev_ord, l_dim, n_msa=n_msa, num_blocks=int(num_blocks),
                n_extra=4, opm_first=bool(opm_first), num_resident_models=int(num_resident_models),
                forced_extra_preset=forced_ex,
            )
            if joint is not None:
                ex_p_sel, ext_p = joint
                ext_fp8 = int(getattr(ext_p, "fp8_tape_mode", 0))
                # Never compare external reuse against a JAX plan relying on hypothetical reclamation.
                has_mapped_main = _same_process_ext_mapped_bytes(dev_ord, (_EXT_TAPE_SLOT_MAIN,)) > 0
                jax_cmp = (
                    _plan_jax_main(False)
                    if (has_mapped_main or plan.status != trunk_build.TC2_OK or not plan.fits_budget)
                    else plan
                )
                jax_cmp_feasible = jax_cmp.status == trunk_build.TC2_OK and bool(jax_cmp.fits_budget)
                bfc_fp8 = int(getattr(jax_cmp, "fp8_tape_mode", 0))
                _jax_prealloc_disabled = False
                try:
                    _dev = _gpu_device_for_ordinal(dev_ord) or _target_cuda_device()
                    _ms = (_dev.memory_stats() or {}) if _dev is not None else None
                    if _ms is not None:
                        _jax_prealloc_disabled = int(_ms.get("bytes_limit") or 0) <= 0
                except Exception:
                    _jax_prealloc_disabled = False
                if not jax_cmp_feasible:
                    ext_wins = True
                elif ext_fp8 == bfc_fp8:
                    if _jax_prealloc_disabled and _main_t1_blocks(ext_p) <= _main_t1_blocks(jax_cmp):
                        # Under cuda_async + PREALLOCATE=false, JAX holds no preallocated pool;
                        # prefer headroom-safe external VMM tape only when recompute quality
                        # (T1 count, non-T4 recomputing block count, tape bytes) matches or beats JAX.
                        ext_wins = _main_plan_recompute_rank(ext_p) <= _main_plan_recompute_rank(jax_cmp)
                    else:
                        ext_wins = int(ext_p.total_tape_bytes) >= int(jax_cmp.total_tape_bytes)
                elif hybb_auto_gate and ext_fp8 == 0 and bfc_fp8 == 1 and _main_t1_blocks(ext_p) == 0:
                    # Under HybB+ AUTO, external BF16 already achieved 0 T1 blocks (so
                    # _plan_joint_main_and_extra_auto intentionally kept BF16 over HybB+);
                    # never fall back to slower BFC HybB+ merely because BFC needed T1 relief.
                    ext_wins = True
                else:
                    ext_wins = _main_tier_score(ext_p) >= _main_tier_score(jax_cmp)
                if ext_wins:
                    ext_candidate_plan = ext_p
                    _set_ext_tape_last_plan({
                        "used": True, "reason": "auto_ext_ok", "L": l_dim,
                        "extra_preset": int(ex_p_sel),
                        "ext_tape_gib": round(int(ext_p.total_tape_bytes) / (1 << 30), 3),
                        "jax_tape_gib": round(int(jax_cmp.total_tape_bytes) / (1 << 30), 3),
                        "ext_t1_blocks": _main_t1_blocks(ext_p),
                        "jax_t1_blocks": _main_t1_blocks(jax_cmp),
                    })
                else:
                    _set_ext_tape_last_plan({
                        "used": False, "reason": "jax_plan_larger_or_preallocated", "L": l_dim,
                        "ext_tape_gib": round(int(ext_p.total_tape_bytes) / (1 << 30), 3),
                        "jax_tape_gib": round(int(jax_cmp.total_tape_bytes) / (1 << 30), 3),
                    })
            else:
                _set_ext_tape_last_plan({"used": False, "reason": "phys_budget_unavailable_or_preallocated", "L": l_dim})
    elif ext_eligible and int(plan.preset_effective) != trunk_build.TC2_TAPE_TIER_0_NONE and int(plan.total_tape_bytes) > 0:
        bud = _external_physical_budget(lib, dev_ord)
        if bud is not None:
            phys_total, phys_free, mapped_main, mapped_extra = bud
            jax_in_use = _jax_in_use_bytes(dev_ord)
            main_is_vmm, extra_is_vmm = _ext_slot_vmm_flags(lib, dev_ord)
            main_harness = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, n_msa, 1))
            req_main_expl = int(plan.total_tape_bytes)
            expl_fits = req_main_expl <= int(mapped_main)
            if not expl_fits:
                non_tape_ov = _ext_non_tape_overhead_bytes(
                    phys_total=phys_total, L=l_dim, num_blocks=int(num_blocks), n_msa=n_msa,
                    plan=plan, extra_tape_bytes=0, extra_scratch_bytes=0, extra_harness_bytes=main_harness,
                    jax_in_use_bytes=jax_in_use, mapped_main_bytes=mapped_main, mapped_extra_bytes=mapped_extra,
                    is_growing=True,
                )
                expl_fits = _ext_incremental_bytes_fit(
                    phys_free=phys_free, mapped_main=mapped_main, mapped_extra=mapped_extra,
                    req_main=req_main_expl, req_extra=0, non_tape_overhead=non_tape_ov,
                    main_is_vmm=main_is_vmm, extra_is_vmm=extra_is_vmm,
                )
            if expl_fits:
                ext_candidate_plan = plan
                _set_ext_tape_last_plan({
                    "used": True, "reason": "explicit_ext_ok", "L": l_dim,
                    "ext_tape_gib": round(int(plan.total_tape_bytes) / (1 << 30), 3),
                })

    extra = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, n_msa, 1))
    nb_i = int(num_blocks)

    def _pack_plan_attrs(p: trunk_build.TapePlanResult) -> tuple[dict[str, Any], int, int, int]:
        rp_eff = int(p.preset_effective)
        eff_gf = int(p.full_tier_blocks)
        eff_low_mask = int(p.raw_plan.blocks[0].save_mask) if nb_i > 0 else 0
        if eff_gf > 0 and nb_i > 0:
            eff_ghp = int(p.raw_plan.blocks[nb_i - 1].tier_effective)
            eff_high_mask = int(p.raw_plan.blocks[nb_i - 1].save_mask)
        else:
            eff_ghp = 0
            eff_high_mask = 0
        sc_b = max(256, int(p.peak_scratch_bytes) + extra)
        tp_b = max(256, int(p.total_tape_bytes))
        mx_lo, mx_hi = _split_epoch_i32(mxfp8_epoch)
        eff_rf = int(capture_run_flags())
        if int(getattr(p, "fp8_tape_mode", 0)) == 1:
            eff_rf |= (1 << 8)
        else:
            eff_rf &= ~(1 << 8)
        a = dict(
            arch_id=np.int32(aid), num_blocks=np.int32(num_blocks), preset=np.int32(rp_eff),
            use_dropout=np.int32(1 if use_dropout else 0),
            custom_save_mask=np.int32(eff_low_mask),
            graded_full_blocks=np.int32(eff_gf),
            graded_high_preset=np.int32(eff_ghp),
            high_save_mask=np.int32(eff_high_mask),
            opm_first=np.int32(1 if opm_first else 0), ta_layout_mode=np.int32(0), ta_db_atomic_mode=np.int32(0),
            eps_tm_in=np.float32(1e-5), eps_tm_out=np.float32(1e-5), eps_ta=np.float32(1e-5),
            eps_pt=np.float32(1e-5), eps_msa=np.float32(1e-5), block_tap_idx=np.int32(-1),
            slab_is_full_evo=np.int32(1), run_flags=np.int32(eff_rf),
            mxfp8_epoch_lo=mx_lo, mxfp8_epoch_hi=mx_hi,
        )
        return a, rp_eff, sc_b, tp_b

    attrs, resolved_preset, sc_bytes, tape_bytes = _pack_plan_attrs(plan)
    mkr = jnp.asarray(msa_kr_f32, jnp.float32).reshape((1,)) if msa_kr_f32 is not None else jnp.asarray([1.0], jnp.float32)
    pkr = jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,)) if pair_kr_f32 is not None else jnp.asarray([1.0], jnp.float32)
    if is_deep_t0:
        if plan.status not in (trunk_build.TC2_OK, trunk_build.TC2_ERR_OOM):
            raise RuntimeError(f"deep-MSA T0 plan failed: status={plan.status}")
        sc0_bytes = max(256, int(plan.peak_scratch_bytes) + extra)
        nosave_name = _target_name("tc2_trunk_evo_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
        m_out, z_out, _sc0, _ws0 = jax.ffi.ffi_call(
            nosave_name,
            (
                jax.ShapeDtypeStruct((n_msa, l_dim, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((sc0_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(m_pad, z_pad, sm_pad, mm_pad, raw_slab, km, kp, mkr, pkr,
          **{
              **attrs,
              "preset": np.int32(trunk_build.TC2_TAPE_TIER_0_NONE),
              "use_dropout": np.int32(0),
              "custom_save_mask": np.int32(0),
              "graded_full_blocks": np.int32(0),
              "graded_high_preset": np.int32(0),
              "high_save_mask": np.int32(0),
          })
        if l_dim != l_orig:
            return m_out[:, :l_orig, :], z_out[:l_orig, :l_orig, :]
        return m_out, z_out
    ext_trace_state: list[tuple[bool, int, dict[str, Any], int, int, Any | None]] = []

    @jax.custom_vjp
    def _evo(m, z, sm, mm, sl, km_, kp_, mkr_, pkr_):
        p0 = _plan_for_call(
            aid, l_dim, int(num_blocks), trunk_build.TC2_TAPE_TIER_0_NONE, 0,
            bool(opm_first), 0, 0, n_msa=n_msa,
            total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
            workers_per_gpu=eff_workers, num_resident_models=int(num_resident_models),
        )
        sc0_bytes = max(256, p0.peak_scratch_bytes + extra)
        nosave_name = _target_name("tc2_trunk_evo_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
        res = jax.ffi.ffi_call(
            nosave_name,
            (
                jax.ShapeDtypeStruct((n_msa, l_dim, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((sc0_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(m, z, sm, mm, sl, km_, kp_, mkr_, pkr_,
          **{
              **attrs,
              "preset": np.int32(trunk_build.TC2_TAPE_TIER_0_NONE),
              "custom_save_mask": np.int32(0),
              "graded_full_blocks": np.int32(0),
              "graded_high_preset": np.int32(0),
              "high_save_mask": np.int32(0),
          })
        return res[0], res[1]

    def _evo_fwd(m, z, sm, mm, sl, km_, kp_, mkr_, pkr_):
        if ext_candidate_plan is not None:
            e_attrs, e_preset, e_sc_bytes, e_tape_bytes = _pack_plan_attrs(ext_candidate_plan)
            e_attrs = _guard_attrs_for_fp8_bwd(e_attrs)
            if e_preset != trunk_build.TC2_TAPE_TIER_0_NONE and int(ext_candidate_plan.total_tape_bytes) > 0:
                trace_key = _claim_ext_slot_for_trace(z, dev_ord, _EXT_TAPE_SLOT_MAIN)
                if trace_key is None:
                    _set_ext_tape_last_plan({"used": False, "reason": "trace_guard_fallback", "L": l_dim})
                if trace_key is not None:
                    try:
                        fork_tail = _compute_bwd_fork_ta_tail_bytes(
                            arch_id=aid, L=l_dim, n_msa=n_msa, num_blocks=int(num_blocks),
                            opm_first=bool(opm_first), plan=ext_candidate_plan,
                        )
                        with _ext_mps_lock(dev_ord):
                            # Re-verify live headroom under MPS flock before reserving to prevent TOCTOU races.
                            if _mps_pipe_dir():
                                bud_now = _external_physical_budget(lib, dev_ord)
                                if bud_now is None:
                                    raise RuntimeError("mps_phys_budget_unavailable")
                                pt_n, pf_n, mm_n, me_n = bud_now
                                jiu_n = _jax_in_use_bytes(dev_ord)
                                mv_n, ev_n = _ext_slot_vmm_flags(lib, dev_ord)
                                ov_n = _ext_non_tape_overhead_bytes(
                                    phys_total=pt_n, L=l_dim, num_blocks=int(num_blocks), n_msa=n_msa,
                                    plan=ext_candidate_plan, extra_tape_bytes=0, extra_scratch_bytes=0,
                                    extra_harness_bytes=extra,
                                    jax_in_use_bytes=jiu_n, mapped_main_bytes=mm_n, mapped_extra_bytes=me_n,
                                )
                                if not _ext_incremental_bytes_fit(
                                    phys_free=pf_n, mapped_main=mm_n, mapped_extra=me_n,
                                    req_main=int(ext_candidate_plan.total_tape_bytes), req_extra=0,
                                    non_tape_overhead=ov_n, main_is_vmm=mv_n, extra_is_vmm=ev_n,
                                ):
                                    raise RuntimeError("mps_phys_budget_raced")
                                if fork_tail > 0 and _ext_incremental_bytes_fit(
                                    phys_free=pf_n, mapped_main=mm_n, mapped_extra=me_n,
                                    req_main=int(ext_candidate_plan.total_tape_bytes), req_extra=0,
                                    non_tape_overhead=ov_n + fork_tail, main_is_vmm=mv_n, extra_is_vmm=ev_n,
                                ):
                                    e_sc_bytes += fork_tail
                            elif fork_tail > 0:
                                bud_now = _external_physical_budget(lib, dev_ord)
                                if bud_now is not None:
                                    pt_n, pf_n, mm_n, me_n = bud_now
                                    jiu_n = _jax_in_use_bytes(dev_ord)
                                    mv_n, ev_n = _ext_slot_vmm_flags(lib, dev_ord)
                                    ov_n = _ext_non_tape_overhead_bytes(
                                        phys_total=pt_n, L=l_dim, num_blocks=int(num_blocks), n_msa=n_msa,
                                        plan=ext_candidate_plan, extra_tape_bytes=0, extra_scratch_bytes=0,
                                        extra_harness_bytes=extra,
                                        jax_in_use_bytes=jiu_n, mapped_main_bytes=mm_n, mapped_extra_bytes=me_n,
                                    )
                                    if _ext_incremental_bytes_fit(
                                        phys_free=pf_n, mapped_main=mm_n, mapped_extra=me_n,
                                        req_main=int(ext_candidate_plan.total_tape_bytes), req_extra=0,
                                        non_tape_overhead=ov_n + fork_tail, main_is_vmm=mv_n, extra_is_vmm=ev_n,
                                    ):
                                        e_sc_bytes += fork_tail
                            slot_info = reserve_external_tape_slot(
                                _EXT_TAPE_SLOT_MAIN,
                                int(ext_candidate_plan.total_tape_bytes),
                                int(ext_candidate_plan.plan_hash_u64),
                                lib=lib, arch_tag=arch_tag, dev_ord=dev_ord,
                            )
                        if cmdbuf and not bool(slot_info["used_vmm"]):
                            raise RuntimeError("non-VMM external tape rejected for cmdbuf capture")
                        ep_lo, ep_hi = _split_epoch_i32(slot_info["epoch"])
                        ext_attrs = {
                            **e_attrs,
                            "ext_slot": np.int32(_EXT_TAPE_SLOT_MAIN),
                            "ext_epoch_lo": ep_lo,
                            "ext_epoch_hi": ep_hi,
                        }
                        m_o, z_o, tok, _sc, _ws = jax.ffi.ffi_call(
                            fwd_ext_name,
                            (
                                jax.ShapeDtypeStruct((n_msa, l_dim, 256), jnp.bfloat16),
                                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                                jax.ShapeDtypeStruct((1,), jnp.uint64),
                                jax.ShapeDtypeStruct((e_sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                            ),
                            vmap_method="sequential",
                        )(m, z, sm, mm, sl, km_, kp_, mkr_, pkr_, **ext_attrs)
                        ext_trace_state.append((True, int(slot_info["epoch"]), ext_attrs, e_sc_bytes, e_tape_bytes, trace_key))
                        return (m_o, z_o), (sm, mm, sl, tok, km_, kp_, mkr_, pkr_)
                    except RuntimeError as exc:
                        _release_ext_slot_for_trace(trace_key, dev_ord, _EXT_TAPE_SLOT_MAIN)
                        _set_ext_tape_last_plan({
                            "used": False, "reason": f"reserve_fallback:{exc}", "L": l_dim,
                        })
                    except Exception:
                        _release_ext_slot_for_trace(trace_key, dev_ord, _EXT_TAPE_SLOT_MAIN)
                        raise
        if resolved_preset == trunk_build.TC2_TAPE_TIER_0_NONE:
            raise ValueError("Cannot differentiate TIER_0_NONE (inference-only) evoformer tape")
        jax_plan = plan
        jax_attrs, jax_resolved_preset, jax_sc_bytes, jax_tape_bytes = attrs, resolved_preset, sc_bytes, tape_bytes
        if ext_eligible and _same_process_ext_mapped_bytes(dev_ord, (_EXT_TAPE_SLOT_MAIN,)) > 0:
            # Falling back to JAX-internal tape while ext0 is still mapped: validate against un-reclaimed free VRAM.
            jax_plan = _plan_jax_main(False)
            jax_attrs, jax_resolved_preset, jax_sc_bytes, jax_tape_bytes = _pack_plan_attrs(jax_plan)
        if jax_plan.status != trunk_build.TC2_OK or not jax_plan.fits_budget:
            prefix = "Out of memory: " if jax_plan.status == trunk_build.TC2_ERR_OOM or not jax_plan.fits_budget else ""
            raise RuntimeError(
                f"{prefix}FULL_EVO tape plan infeasible (status={jax_plan.status}, est_bytes={jax_plan.estimated_total_vram_bytes}, preset={jax_resolved_preset})"
            )
        jax_tot_v, jax_free_v = _resolve_vram_budget(
            preset=int(preset), total_vram_bytes=total_vram_bytes, free_vram_bytes=free_vram_bytes,
            reclaim_slots=(), dev_ord=dev_ord,
        )
        jax_sc_bytes = _maybe_add_bwd_fork_ta_scratch_jax(
            arch_id=aid, L=l_dim, n_msa=n_msa, num_blocks=int(num_blocks), opm_first=bool(opm_first),
            plan=jax_plan, base_sc_bytes=jax_sc_bytes, total_vram_bytes=jax_tot_v,
            free_vram_bytes=jax_free_v, workers_per_gpu=eff_workers,
        )
        jax_attrs = _guard_attrs_for_fp8_bwd(jax_attrs)
        ext_trace_state.append((False, 0, jax_attrs, jax_sc_bytes, jax_tape_bytes, None))
        m_o, z_o, tape, _sc, _ws = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n_msa, l_dim, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((jax_tape_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((jax_sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(m, z, sm, mm, sl, km_, kp_, mkr_, pkr_, **jax_attrs)
        return (m_o, z_o), (sm, mm, sl, tape, km_, kp_, mkr_, pkr_)

    def _evo_bwd(res, g):
        sm, mm, sl, tape_or_tok, km_, kp_, mkr_, pkr_ = res
        dm_out, dz_out = g
        if not ext_trace_state:
            raise RuntimeError("FULL_EVO backward traced without matching forward state")
        use_ext, _ep, bwd_attrs, bwd_sc_bytes, _tp_b, trace_key = ext_trace_state[-1]
        if use_ext:
            try:
                dm_in, dz_in, _sc, _ws = jax.ffi.ffi_call(
                    bwd_ext_name,
                    (
                        jax.ShapeDtypeStruct((n_msa, l_dim, 256), jnp.bfloat16),
                        jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bwd_sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                        jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                    ),
                    vmap_method="sequential",
                )(jnp.asarray(dm_out, jnp.bfloat16), jnp.asarray(dz_out, jnp.bfloat16), sm, mm, sl, tape_or_tok, km_, kp_, mkr_, pkr_, **bwd_attrs)
            finally:
                _release_ext_slot_for_trace(trace_key, dev_ord, _EXT_TAPE_SLOT_MAIN)
        else:
            dm_in, dz_in, _sc, _ws = jax.ffi.ffi_call(
                bwd_name,
                (
                    jax.ShapeDtypeStruct((n_msa, l_dim, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((bwd_sc_bytes + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                    jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                ),
                vmap_method="sequential",
            )(jnp.asarray(dm_out, jnp.bfloat16), jnp.asarray(dz_out, jnp.bfloat16), sm, mm, sl, tape_or_tok, km_, kp_, mkr_, pkr_, **bwd_attrs)
        return (dm_in, dz_in, None, None, None, None, None, None, None)

    _evo.defvjp(_evo_fwd, _evo_bwd)
    m_out, z_out = _evo(m_pad, z_pad, sm_pad, mm_pad, raw_slab, km, kp, mkr, pkr)
    if l_dim != l_orig:
        return m_out[:, :l_orig, :], z_out[:l_orig, :l_orig, :]
    return m_out, z_out


def shadow_verify_pair_stack(
    native_out: jax.Array,
    ref_out: jax.Array,
    native_grad: jax.Array | None = None,
    ref_grad: jax.Array | None = None,
) -> dict[str, float]:
    """Compare native trunk pair-stack outputs/grads against JAX reference."""
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af = a.astype(np.float64).ravel()
        bf = b.astype(np.float64).ravel()
        na = float(np.linalg.norm(af))
        nb = float(np.linalg.norm(bf))
        if na == 0.0 and nb == 0.0:
            return 1.0
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(af, bf) / (na * nb))

    no = np.asarray(native_out.astype(jnp.float32))
    ro = np.asarray(ref_out.astype(jnp.float32))
    res = {
        "fwd_cos": _cos(no, ro),
        "fwd_max_abs": float(np.max(np.abs(no - ro))),
    }
    if native_grad is not None and ref_grad is not None:
        ng = np.asarray(native_grad.astype(jnp.float32))
        rg = np.asarray(ref_grad.astype(jnp.float32))
        res["bwd_cos"] = _cos(ng, rg)
        res["bwd_max_abs"] = float(np.max(np.abs(ng - rg)))
    return res


# ---------------------------------------------------------------------------
# Full 9-sublayer Evoformer weight packing & AlphaFoldDesignModel opt-in hook
# ---------------------------------------------------------------------------

_EVO_SCOPE = "alphafold/alphafold_iteration/evoformer/evoformer_iteration"
_TMPL_SCOPE = "alphafold/alphafold_iteration/evoformer/template_embedding"
_EXTRA_SCOPE = "alphafold/alphafold_iteration/evoformer/extra_msa_stack"
_SM_SCOPE = "alphafold/alphafold_iteration/structure_module"

_TMPL_BLK_BYTES = 222464
_TMPL_TAIL_BYTES = 17408


def native_aux_enabled() -> bool:
    """Return True iff native TemplatePairStack + ExtraMsaStack are active."""
    if not native_trunk_enabled():
        return False
    return _afm_env.get_env_bool("AFM_NATIVE_AUX", ("BC2_CUDA_NATIVE_AUX",), default=True)


def native_sm_enabled() -> bool:
    """Return True iff native StructureModule is active."""
    if not native_trunk_enabled():
        return False
    return _afm_env.get_env_bool("AFM_NATIVE_SM", ("BC2_CUDA_NATIVE_SM",), default=True)


def native_sm_tf32_enabled() -> bool:
    """Optional TF32 Tensor Core projection mode for StructureModule (default exact FP32)."""
    return _afm_env.sm_tf32_opt_in_enabled()


def fp8_enabled() -> bool:
    """Strictly opt-in FP8 flag matching C++ env_flag_eq_1('BC2_CUDA_FP8') (exact '1')."""
    return _afm_env.fp8_opt_in_enabled()


def fp8_bwd_unsafe_enabled() -> bool:
    """Explicit research override allowing FP8 PT/TM compute in saved forward + backward."""
    return _afm_env.get_env_str("AFM_FP8_BWD_UNSAFE", ("TC2_TRUNK_FP8_BWD_UNSAFE",), None) == "1"


def guard_run_flags_for_fp8_bwd(run_flags: int | np.int32, *, save_for_bwd: bool) -> np.int32:
    """Disable FP8 PT/TM compute bits on saved-fwd/bwd unless AFM_FP8_BWD_UNSAFE=1.

    Preserves bit 8 (TC2_RUNFLAG_FP8_TAPE) so HybB+ MXFP8 activation tape stays opt-in active,
    and leaves nosave forward inference (save_for_bwd=False) untouched.
    """
    rf = int(run_flags)
    if save_for_bwd and not fp8_bwd_unsafe_enabled():
        rf &= ~((1 << 1) | (1 << 2) | (1 << 11))  # clear FP8, FP8_TM, FP8_SM90_PT
        rf |= (1 << 10) | (1 << 12)  # set FP8_TM_OFF, FP8_TM_BWD_OFF
    return np.int32(rf)


def _guard_attrs_for_fp8_bwd(attrs: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(attrs)
    out["run_flags"] = guard_run_flags_for_fp8_bwd(out["run_flags"], save_for_bwd=True)
    return out


def fp8_tape_explicit() -> int | None:
    """Return explicit TC2_TRUNK_FP8_TAPE override (1 or 0), or None when unset/AUTO."""
    v = _afm_env.get_env_str("AFM_FP8_TAPE", ("TC2_TRUNK_FP8_TAPE",), None)
    if v == "1":
        return 1
    if v == "0":
        return 0
    return None


def fp8_tape_mode() -> int:
    """Return active Tc2Fp8TapeMode (0 = BF16 default, 1 = HybB+ MXFP8 UE8M0)."""
    exp = fp8_tape_explicit()
    if exp is not None:
        return exp
    return 1 if fp8_enabled() else 0


def capture_run_flags() -> np.int32:
    """Capture immutable trace-time FP8 & W4-1B tape flags for custom_vjp fwd+bwd."""
    flags = 1  # TC2_RUNFLAG_EXPLICIT
    fp8_on = fp8_enabled()
    if fp8_on:
        flags |= 1 << 1  # TC2_RUNFLAG_FP8
    tm_env = _afm_env.get_env_str("AFM_FP8_TM", ("TC2_TRUNK_FP8_TM",), None)
    if tm_env == "1":
        flags |= 1 << 2  # TC2_RUNFLAG_FP8_TM (explicit opt-in; also enables small-L sm_120a MXFP8 TM)
    if _afm_env.get_env_str("AFM_FP8_F16_ACC", ("TC2_FP8_F16_ACC",), None) == "1":
        flags |= 1 << 3  # TC2_RUNFLAG_FP8_F16_ACC (rejected on sm_120a MXFP8 paths)
    ta_tm_env = os.environ.get("TC2_TRUNK_SM120_TA_TAPE_MODE")
    tm_val = 0 if ta_tm_env == "0" else (2 if ta_tm_env == "2" else 1)
    flags |= (tm_val & 3) << 4  # TC2_RUNFLAG_TA_TM_MASK
    if os.environ.get("TC2_TRUNK_SM120_TA_INLINE_BT") != "0":
        flags |= 1 << 6  # TC2_RUNFLAG_TA_INLINE_BT
    # Bit 7 is reserved by core/tc2_external_tape_pool.hpp (kRunFlagExternalTape = 1u << 7).
    fp8_tape_env = _afm_env.get_env_str("AFM_FP8_TAPE", ("TC2_TRUNK_FP8_TAPE",), None)
    if fp8_tape_env == "1" or (fp8_on and fp8_tape_env != "0"):
        flags |= 1 << 8  # TC2_RUNFLAG_FP8_TAPE
    if _afm_env.get_env_str("AFM_FP8_TA_F2", ("TC2_TRUNK_FP8_TA_F2",), None) == "1":
        flags |= 1 << 9  # TC2_RUNFLAG_FP8_TA_F2
    if tm_env == "0":
        flags |= 1 << 10  # TC2_RUNFLAG_FP8_TM_OFF (opt-out on sm_120a MXFP8)
    if _afm_env.get_env_str("AFM_FP8_SM90_PT", ("TC2_TRUNK_FP8_SM90_PT",), None) == "1":
        flags |= 1 << 11  # TC2_RUNFLAG_FP8_SM90_PT (diagnostic opt-in; disabled by default)
    if _afm_env.get_env_str("AFM_FP8_TM_BWD", ("TC2_TRUNK_FP8_TM_BWD",), None) == "0":
        flags |= 1 << 12  # TC2_RUNFLAG_FP8_TM_BWD_OFF
    return np.int32(flags)


def native_trunk_env_signature() -> tuple[str | None, ...]:
    keys = (
        "AFM_MONOMER_NATIVE_TRUNK",
        "AFM_MONOMER_NATIVE_TRUNK_MIN_L",
        "AFM_EXTRA_TAPE_TIER",
        "AFM_GPU_THREEFRY",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L",
        "BC2_CUDA_NATIVE_TRUNK",
        "BC2_CUDA_NATIVE_TRUNK_TAPE_TIER",
        "BC2_CUDA_NATIVE_AUX",
        "BC2_CUDA_NATIVE_EXTRA_TAPE_TIER",
        "BC2_CUDA_NATIVE_SM",
        "BC2_CUDA_NATIVE_SM_TF32",
        "BC2_CUDA_GPU_THREEFRY",
    )
    exact_keys = (
        "AFM_DISABLE",
        "AFM_NATIVE_TRUNK",
        "AFM_TAPE_TIER",
        "AFM_NATIVE_AUX",
        "AFM_NATIVE_SM",
        "AFM_SM_TF32",
        "AFM_FP8",
        "AFM_CMDBUF",
        "BC2_CUDA_FP8",
        "AFM_FP8_TM",
        "AFM_FP8_TM_BWD",
        "AFM_FP8_BWD_UNSAFE",
        "AFM_FP8_TAPE",
        "AFM_FP8_TA_F2",
        "AFM_FP8_SM90_PT",
        "AFM_FP8_F16_ACC",
        "TC2_TRUNK_FP8_TM",
        "TC2_TRUNK_FP8_TM_BWD",
        "TC2_TRUNK_FP8_BWD_UNSAFE",
        "TC2_TRUNK_FP8_TAPE",
        "TC2_TRUNK_FP8_TA_F2",
        "TC2_TRUNK_FP8_SM90_PT",
        "TC2_FP8_F16_ACC",
        "TC2_TRUNK_AUX_LOW_PRIO",
        "TC2_TRUNK_SM120_TA_TAPE_MODE",
        "TC2_TRUNK_SM120_TA_INLINE_BT",
        *FROZEN_PLANNER_ENV_KEYS,
    )
    return tuple(os.environ.get(k, "").strip().lower() or None for k in keys) + tuple(
        os.environ.get(k) for k in exact_keys
    )


_MXFP8_CACHE_LOCK = threading.RLock()
_MXFP8_GEN_EPOCH = 1
_MXFP8_OWNER_SEQ = itertools.count(1)
_MXFP8_EPOCH_BY_ID: dict[int, tuple[Any, int]] = {}
_MXFP8_KEY_PRIMARY_REF: dict[tuple[int, int, int, int], Any] = {}
_MXFP8_CACHE_OWNERS: dict[tuple[int, int, int, int], set[int]] = {}
_MXFP8_CACHE_FINALIZERS: dict[tuple[int, int, int, int], dict[int, Any]] = {}
_MXFP8_RAW_OWNER_REFS: dict[tuple[tuple[int, int, int, int], int], tuple[Any, int]] = {}


def _lookup_slab_mxfp8_epoch(slab: Any) -> int:
    if slab is None or _is_jax_nonconcrete(slab):
        return 0
    oid = id(slab)
    with _MXFP8_CACHE_LOCK:
        cur = _MXFP8_EPOCH_BY_ID.get(oid)
    if cur is None:
        return 0
    ref, ep = cur
    return int(ep) if ref() is slab else 0


def _get_or_alloc_mxfp8_epoch(
    raw: Any,
    *,
    key_prefix: tuple[int, int, int] | None = None,
    force_epoch: int | None = None,
) -> int:
    global _MXFP8_GEN_EPOCH
    oid = id(raw)
    if force_epoch is not None:
        ep_f = int(force_epoch)
        if ep_f <= 0:
            raise ValueError(f"mxfp8_epoch must be positive, got {force_epoch!r}")
        existing = _lookup_slab_mxfp8_epoch(raw)
        if existing == ep_f:
            return ep_f
        def _cleanup_forced(r: Any, k: int = oid) -> None:
            with _MXFP8_CACHE_LOCK:
                cur = _MXFP8_EPOCH_BY_ID.get(k)
                if cur is not None and cur[0] is r:
                    _MXFP8_EPOCH_BY_ID.pop(k, None)
        # Allocate weakref outside all locks to avoid cyclic-GC deadlocks.
        ref = weakref.ref(raw, _cleanup_forced)
        with _MXFP8_CACHE_LOCK:
            _MXFP8_EPOCH_BY_ID[oid] = (ref, ep_f)
        return ep_f
    existing = _lookup_slab_mxfp8_epoch(raw)
    if existing != 0:
        return existing
    def _cleanup(r: Any, k: int = oid) -> None:
        with _MXFP8_CACHE_LOCK:
            cur = _MXFP8_EPOCH_BY_ID.get(k)
            if cur is not None and cur[0] is r:
                _MXFP8_EPOCH_BY_ID.pop(k, None)
    # Allocate weakref outside all locks to avoid cyclic-GC deadlocks.
    ref = weakref.ref(raw, _cleanup)
    with _MXFP8_CACHE_LOCK:
        cur = _MXFP8_EPOCH_BY_ID.get(oid)
        if cur is not None and cur[0] is not None:
            cur_obj = cur[0]()
            if cur_obj is raw:
                return int(cur[1])
        # Share the current non-zero generation epoch across co-resident slabs at distinct
        # addresses (so model_1..5 share one compiled executable with zero re-traces), while
        # advancing monotonically on every release or live address alias (preventing stale
        # compiled executable reuse across freed/reused addresses!).
        ep = _MXFP8_GEN_EPOCH
        if key_prefix is not None:
            cand_key = (key_prefix[0], key_prefix[1], key_prefix[2], ep)
            prim = _MXFP8_KEY_PRIMARY_REF.get(cand_key)
            if prim is not None:
                prim_obj = prim()
                if prim_obj is not None and prim_obj is not raw:
                    _MXFP8_GEN_EPOCH += 1
                    ep = _MXFP8_GEN_EPOCH
        _MXFP8_EPOCH_BY_ID[oid] = (ref, ep)
        return int(ep)


def _release_mxfp8_cache_entry(
    lib: Any, key: tuple[int, int, int, int], owner_tok: int, raw_oid: int
) -> None:
    import sys

    global _MXFP8_GEN_EPOCH
    do_native_release = False
    with _MXFP8_CACHE_LOCK:
        raw_rec = _MXFP8_RAW_OWNER_REFS.get((key, raw_oid))
        if raw_rec is not None and raw_rec[1] == owner_tok:
            _MXFP8_RAW_OWNER_REFS.pop((key, raw_oid), None)
        fins = _MXFP8_CACHE_FINALIZERS.get(key)
        if fins is not None:
            fins.pop(owner_tok, None)
            if not fins:
                _MXFP8_CACHE_FINALIZERS.pop(key, None)
        owners = _MXFP8_CACHE_OWNERS.get(key)
        if owners is None or owner_tok not in owners:
            return
        owners.discard(owner_tok)
        if not owners:
            _MXFP8_CACHE_OWNERS.pop(key, None)
            _MXFP8_KEY_PRIMARY_REF.pop(key, None)
            # Advance generation epoch so any future slab reusing this address cannot match a stale graph!
            _MXFP8_GEN_EPOCH += 1
            do_native_release = True
    if not do_native_release or sys.is_finalizing():
        return
    released_ok = False
    try:
        if hasattr(lib, "tc2_trunk_mxfp8_cache_release"):
            dev_ord, addr, nb, epoch = key
            st = int(lib.tc2_trunk_mxfp8_cache_release(
                int(dev_ord), int(addr), int(nb), int(epoch)
            ))
            released_ok = (st == trunk_build.TC2_OK)
    except Exception:
        pass
    # Drop cached executables holding the pre-release MXFP8 entry outside all locks.
    if released_ok and not sys.is_finalizing():
        try:
            jax.clear_caches()
        except Exception:
            pass


def _attach_mxfp8_owner(
    raw: Any, lib: Any, key: tuple[int, int, int, int]
) -> None:
    raw_oid = id(raw)
    rk = (key, raw_oid)
    with _MXFP8_CACHE_LOCK:
        prev = _MXFP8_RAW_OWNER_REFS.get(rk)
    if prev is not None and prev[0]() is raw:
        return
    owner_tok = next(_MXFP8_OWNER_SEQ)
    # Allocate weakref and weakref.finalize outside all locks (W17-1 lock-DAG).
    ref = weakref.ref(raw)
    with _MXFP8_CACHE_LOCK:
        _MXFP8_CACHE_OWNERS.setdefault(key, set()).add(owner_tok)
        _MXFP8_KEY_PRIMARY_REF.setdefault(key, ref)
        _MXFP8_RAW_OWNER_REFS[rk] = (ref, owner_tok)
    try:
        fin = weakref.finalize(raw, _release_mxfp8_cache_entry, lib, key, owner_tok, raw_oid)
        fin.atexit = False
    except TypeError:
        with _MXFP8_CACHE_LOCK:
            raw_rec = _MXFP8_RAW_OWNER_REFS.get(rk)
            if raw_rec is not None and raw_rec[1] == owner_tok:
                _MXFP8_RAW_OWNER_REFS.pop(rk, None)
            owners = _MXFP8_CACHE_OWNERS.get(key)
            if owners is not None:
                owners.discard(owner_tok)
                if not owners:
                    _MXFP8_CACHE_OWNERS.pop(key, None)
                    _MXFP8_KEY_PRIMARY_REF.pop(key, None)
        raise
    with _MXFP8_CACHE_LOCK:
        owners = _MXFP8_CACHE_OWNERS.get(key)
        if owners is not None and owner_tok in owners:
            _MXFP8_CACHE_FINALIZERS.setdefault(key, {})[owner_tok] = fin


def _prepare_mxfp8_slab_impl(
    slab: Any,
    num_blocks: int,
    *,
    arch_tag: str | None = None,
    dev_ord: int | None = None,
    lib: Any = None,
    fingerprint_u64: int = 0,
    cc: tuple[int, int] | None = None,
    slab_is_full_evo: bool | None = None,
    force_epoch: int | None = None,
) -> int:
    del fingerprint_u64  # Cache key uses strictly monotonic non-zero slab_epoch, never weight hash.
    if not fp8_enabled():
        return 0
    raw, is_full = _unwrap_slab_provenance(slab, slab_is_full_evo)
    if not is_full or _is_jax_nonconcrete(raw):
        return 0
    if lib is None or arch_tag is None or dev_ord is None:
        lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=False)
    if arch_tag != "sm120a" or not hasattr(lib, "tc2_trunk_mxfp8_cache_prepare"):
        return 0
    actual_dev = _validate_concrete_slab_device(raw, int(dev_ord))
    if not hasattr(raw, "unsafe_buffer_pointer"):
        return 0
    if hasattr(raw, "block_until_ready"):
        raw.block_until_ready()
    addr = int(raw.unsafe_buffer_pointer())
    if addr == 0:
        return 0
    nb = int(num_blocks)
    aid = trunk_build.ARCH_IDS[arch_tag]
    slab_bytes = int(lib.tc2_trunk_weight_slab_bytes(aid, nb))
    raw_size = int(raw.size)
    if raw_size == slab_bytes:
        if (addr & (_XLA_ALIGN_PAD_BYTES - 1)) != 0:
            raise ValueError(f"Unpadded weight slab pointer 0x{addr:x} is not 256B-aligned")
        eff_addr = addr
    elif raw_size == slab_bytes + _XLA_ALIGN_PAD_BYTES:
        eff_addr = addr + ((-addr) & (_XLA_ALIGN_PAD_BYTES - 1))
    else:
        raise ValueError(
            f"Weight slab size mismatch for MXFP8 prep: got {raw_size}, expected {slab_bytes}"
        )
    epoch = _get_or_alloc_mxfp8_epoch(
        raw, key_prefix=(int(actual_dev), eff_addr, nb), force_epoch=force_epoch
    )
    st = int(lib.tc2_trunk_mxfp8_cache_prepare(
        int(actual_dev), eff_addr, slab_bytes, aid, nb, epoch, None,
    ))
    if st != trunk_build.TC2_OK:
        raise RuntimeError(f"tc2_trunk_mxfp8_cache_prepare failed: status={st}")
    key = (int(actual_dev), eff_addr, nb, epoch)
    _attach_mxfp8_owner(raw, lib, key)
    return epoch


def prepare_mxfp8_slab(
    slab: Any,
    num_blocks: int,
    *,
    arch_tag: str | None = None,
    dev_ord: int | None = None,
    lib: Any = None,
    fingerprint_u64: int = 0,
    cc: tuple[int, int] | None = None,
    slab_is_full_evo: bool | None = None,
) -> bool:
    """Pre-pack immutable 48-block MXFP8 weights outside CUDA Graph capture (no-op unless FP8=1 on sm_120a)."""
    return _prepare_mxfp8_slab_impl(
        slab,
        num_blocks,
        arch_tag=arch_tag,
        dev_ord=dev_ord,
        lib=lib,
        fingerprint_u64=fingerprint_u64,
        cc=cc,
        slab_is_full_evo=slab_is_full_evo,
    ) > 0


def mxfp8_cache_stats(
    *,
    cc: tuple[int, int] | None = None,
    device_ordinal: int | None = None,
) -> dict[str, int]:
    """Return immutable MXFP8 weight cache stats (quant calls, live entries, VRAM bytes)."""
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, device_ordinal=device_ordinal, cmdbuf=False)
    out = {"arch_tag": arch_tag, "device_ordinal": int(dev_ord), "quant_calls": 0, "entries": 0, "bytes": 0}
    if hasattr(lib, "tc2_trunk_mxfp8_quant_call_count"):
        out["quant_calls"] = int(lib.tc2_trunk_mxfp8_quant_call_count())
    if hasattr(lib, "tc2_trunk_mxfp8_cache_entry_count"):
        out["entries"] = int(lib.tc2_trunk_mxfp8_cache_entry_count())
    if hasattr(lib, "tc2_trunk_mxfp8_cache_bytes"):
        out["bytes"] = int(lib.tc2_trunk_mxfp8_cache_bytes())
    return out


def release_mxfp8_cache_all(
    *,
    cc: tuple[int, int] | None = None,
    device_ordinal: int | None = None,
) -> None:
    """Explicitly release all cached immutable MXFP8 weight slabs."""
    import sys

    global _MXFP8_GEN_EPOCH
    lib, _arch_tag, _dev_ord = ensure_trunk_registered(cc=cc, device_ordinal=device_ordinal, cmdbuf=False)
    with _MXFP8_CACHE_LOCK:
        fins = [fin for d in _MXFP8_CACHE_FINALIZERS.values() for fin in d.values()]
        _MXFP8_CACHE_FINALIZERS.clear()
        _MXFP8_CACHE_OWNERS.clear()
        _MXFP8_KEY_PRIMARY_REF.clear()
        _MXFP8_RAW_OWNER_REFS.clear()
        _MXFP8_EPOCH_BY_ID.clear()
        _MXFP8_GEN_EPOCH += 1
    for fin in fins:
        fin.detach()
    if hasattr(lib, "tc2_trunk_mxfp8_cache_release_all"):
        st = int(lib.tc2_trunk_mxfp8_cache_release_all())
        if st != trunk_build.TC2_OK:
            raise RuntimeError(f"tc2_trunk_mxfp8_cache_release_all failed: status={st}")
    if not sys.is_finalizing():
        try:
            jax.clear_caches()
        except Exception:
            pass


_LAST_DISPATCH_INFO: dict[str, Any] = {"dispatched": False, "reason": "uncalled"}
_SLAB_KIND_LOCK = None
_SLAB_KIND_BY_ID: dict[int, tuple[Any, int]] = {}
_SLAB_META_BY_ID: dict[int, tuple[Any, int, str, int | None, int | None]] = {}
_VALID_STAGE_KINDS = frozenset(("main", "extra", "tmpl", "sm"))


def _record_slab_meta(
    slab: Any, kind: int, stage_kind: str = "main", arch_id: int | None = None, num_blocks: int | None = None
) -> Any:
    import weakref
    global _SLAB_KIND_LOCK
    if stage_kind not in _VALID_STAGE_KINDS:
        raise ValueError(f"Invalid slab stage_kind={stage_kind!r}")
    if _SLAB_KIND_LOCK is None:
        _SLAB_KIND_LOCK = threading.Lock()
    try:
        oid = id(slab)
        def _cleanup(ref, k=oid):
            with _SLAB_KIND_LOCK:
                cur = _SLAB_KIND_BY_ID.get(k)
                if cur is not None and cur[0] is ref:
                    _SLAB_KIND_BY_ID.pop(k, None)
                curm = _SLAB_META_BY_ID.get(k)
                if curm is not None and curm[0] is ref:
                    _SLAB_META_BY_ID.pop(k, None)
        ref = weakref.ref(slab, _cleanup)
        with _SLAB_KIND_LOCK:
            _SLAB_KIND_BY_ID[oid] = (ref, int(kind))
            _SLAB_META_BY_ID[oid] = (
                ref, int(kind), str(stage_kind),
                None if arch_id is None else int(arch_id),
                None if num_blocks is None else int(num_blocks),
            )
    except TypeError:
        pass
    return slab


def _record_slab_kind(slab: Any, kind: int) -> Any:
    return _record_slab_meta(slab, kind, stage_kind="main")


def _lookup_slab_meta(slab: Any) -> tuple[int, str, int | None, int | None] | None:
    if _SLAB_KIND_LOCK is None:
        return None
    with _SLAB_KIND_LOCK:
        entry = _SLAB_META_BY_ID.get(id(slab))
        if entry is not None and entry[0]() is slab:
            return entry[1], entry[2], entry[3], entry[4]
    return None


def _lookup_slab_kind(slab: Any) -> int | None:
    if _SLAB_KIND_LOCK is None:
        return None
    with _SLAB_KIND_LOCK:
        entry = _SLAB_KIND_BY_ID.get(id(slab))
        if entry is not None and entry[0]() is slab:
            return entry[1]
    return None


def native_trunk_last_dispatch() -> dict[str, Any]:
    """Return explicit last dispatch/fallback status from try_run_native_evoformer_stack."""
    return dict(_LAST_DISPATCH_INFO)


_NATIVE_TRUNK_TRUE = frozenset(("1", "true", "on", "yes"))
_NATIVE_TRUNK_FALSE = frozenset(("0", "false", "off", "no"))


def _default_device_platform() -> str | None:
    default_dev = getattr(jax.config, "jax_default_device", None)
    if default_dev is None:
        return None
    plat = default_dev if isinstance(default_dev, str) else getattr(default_dev, "platform", "")
    text = str(plat or "").strip().lower().split(":", 1)[0]
    return text or None


_NVCC_AVAIL_LOCK = threading.Lock()
_NVCC_AVAIL_CACHE: dict[str, Any] = {}
_NVCC_POS_TTL_S = 60.0
_NVCC_NEG_TTL_S = 5.0


def _nvcc_probe_env_key() -> tuple[str | None, str | None, str | None, str | None]:
    return (
        os.environ.get("NVCC"),
        os.environ.get("PATH"),
        os.environ.get("CUDA_HOME"),
        os.environ.get("CUDA_PATH"),
    )


def _trunk_build_available(arch_tag: str) -> bool:
    """Return True iff validated prebuilt wheel libs exist or nvcc is available."""
    import time
    import weakref

    if trunk_build.prebuilt_trunk_libs(arch_tag) is not None:
        return True
    with _NVCC_AVAIL_LOCK:
        fn = trunk_build._find_nvcc
        key = _nvcc_probe_env_key()
        now = time.monotonic()
        entry = _NVCC_AVAIL_CACHE.get("slot")
        if entry is not None:
            e_key, e_ref, e_avail, e_path, e_exp = entry
            if e_key == key and e_ref() is fn and now < e_exp:
                nvcc_env = (key[0] or "").strip()
                if (not e_avail) or (
                    e_path is not None
                    and os.path.isfile(e_path)
                    and (not nvcc_env or not os.path.isfile(nvcc_env) or e_path == nvcc_env)
                ):
                    return e_avail
        found = fn()
        avail = found is not None
        found_path = found if isinstance(found, str) else None
        try:
            ref = weakref.ref(fn)
        except TypeError:
            return avail
        if _nvcc_probe_env_key() == key and trunk_build._find_nvcc is fn:
            ttl = _NVCC_POS_TTL_S if avail else _NVCC_NEG_TTL_S
            _NVCC_AVAIL_CACHE["slot"] = (key, ref, avail, found_path, time.monotonic() + ttl)
        return avail


def native_trunk_enabled() -> bool:
    """Return True when the native CUDA trunk is active (default ON on supported CUDA GPUs).

    Explicit ``BC2_CUDA_NATIVE_TRUNK=0/false/off/no`` (or unknown non-empty values)
    disable the native trunk. Both explicit opt-in (``1/true/on/yes``) and implicit
    default-ON require ``accel.fast_kernels_enabled()`` and an NVIDIA CUDA backend
    (so CPU, TPU, Mac/Metal, and ``BC2_FAST_KERNELS=0`` stay untouched). Implicit
    default-ON additionally requires a supported compute capability and either ``nvcc``
    or a cached DSO for that architecture.
    """
    raw = (_afm_env.get_env_str("AFM_NATIVE_TRUNK", ("BC2_CUDA_NATIVE_TRUNK",), "") or "").lower()
    if raw in _NATIVE_TRUNK_FALSE:
        return False
    explicit_on = raw in _NATIVE_TRUNK_TRUE
    if raw and not explicit_on:
        return False
    try:
        from ariax_formers.core import cuda_env as accel

        if not accel.fast_kernels_enabled():
            return False
        dev_plat = _default_device_platform()
        if dev_plat is not None and dev_plat not in ("gpu", "cuda"):
            return False
        if jax.default_backend().lower() != "gpu":
            return False
        from ariax_formers.core import cuda_env as _accel_cuda

        if not bool(_accel_cuda.is_cuda_backend()):
            return False
        if not explicit_on:
            cc = _accel_cuda.cuda_compute_capability()
            arch_tag, _ = trunk_build.arch_flags(cc)
            if not _trunk_build_available(arch_tag):
                return False
        return True
    except Exception:
        return False


def native_trunk_tape_tier(*, opm_first: bool = True) -> int:
    """Resolve tape preset from BC2_CUDA_NATIVE_TRUNK_TAPE_TIER (default TC2_TAPE_TIER_AUTO)."""
    _ = opm_first
    raw = (_afm_env.get_env_str("AFM_TAPE_TIER", ("BC2_CUDA_NATIVE_TRUNK_TAPE_TIER",), "") or "").lower()
    if not raw or raw == "auto":
        return trunk_build.TC2_TAPE_TIER_AUTO
    val = int(raw)
    if val not in (
        trunk_build.TC2_TAPE_TIER_0_NONE,
        trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY,
        trunk_build.TC2_TAPE_TIER_2_COMPACT,
        trunk_build.TC2_TAPE_TIER_3_BALANCED,
        trunk_build.TC2_TAPE_TIER_4_FULL_SAVE,
        trunk_build.TC2_TAPE_TIER_AUTO,
    ):
        raise ValueError(f"Unsupported BC2_CUDA_NATIVE_TRUNK_TAPE_TIER={val}")
    return val


def deep_msa_t0_enabled() -> bool:
    """Return True when Phase 2A deep-MSA T0 forward inference (9 <= S <= 512) is enabled."""
    return _afm_env.get_env_bool("AFM_DEEP_MSA_T0", default=True)


def native_trunk_eligible(
    *,
    evoformer_config: Any,
    global_config: Any,
    model_family: str = "multimer",
    num_blocks: int = 48,
    n_msa: int | None = None,
    l_dim: int | None = None,
    pair_l_dim: int | None = None,
    pair_c_z: int | None = None,
    c_m: int | None = None,
    require_bwd: bool = False,
    allow_deep_msa_t0: bool = False,
) -> tuple[bool, str]:
    """Centralized eligibility check called both BEFORE weight packing and at dispatch."""
    if not native_trunk_enabled():
        return False, "disabled"
    if jax.default_backend() != "gpu":
        return False, "non_gpu_backend"
    if model_family not in ("multimer", "monomer"):
        return False, f"model_family={model_family}"
    try:
        from ariax_formers.core import cuda_env as _accel_cuda
        cc = _accel_cuda.cuda_compute_capability()
        try:
            trunk_build.arch_flags(cc)
        except RuntimeError:
            return False, ("unsupported_sm100a" if cc == (10, 0) else f"unsupported_cc_{cc[0]}_{cc[1]}")
    except Exception:
        pass
    if bool(global_config.get("use_cueq", False)):
        return False, "use_cueq_enabled"
    if not _bf16_enabled_for_call(global_config):
        return False, "not_bfloat16"
    nb = int(num_blocks)
    if nb < 1 or nb > 48:
        return False, f"num_blocks={nb}"
    if n_msa is not None:
        s_val = int(n_msa)
        max_s = 512 if (allow_deep_msa_t0 and deep_msa_t0_enabled() and not require_bwd) else 8
        if s_val < 1 or s_val > max_s:
            return False, f"n_msa={n_msa}"
    if c_m is not None and int(c_m) != 256:
        return False, f"c_m={c_m}"
    if pair_c_z is not None and int(pair_c_z) != 128:
        return False, f"c_z={pair_c_z}"
    if l_dim is not None and (int(l_dim) <= 0 or int(l_dim) > 2048):
        return False, f"l_dim={l_dim}"
    if l_dim is not None and pair_l_dim is not None and int(pair_l_dim) != int(l_dim):
        return False, f"pair_l_mismatch={pair_l_dim}!={l_dim}"
    opm_first = bool(evoformer_config.outer_product_mean.first)
    try:
        tier = native_trunk_tape_tier(opm_first=opm_first)
    except ValueError as exc:
        return False, f"unsupported_tape_tier:{exc}"
    if require_bwd and tier == trunk_build.TC2_TAPE_TIER_0_NONE:
        return False, "tier=0_bwd_unsupported"
    if int(evoformer_config.outer_product_mean.num_outer_channel) != 32:
        return False, "opm_num_outer_channel!=32"
    if int(evoformer_config.msa_row_attention_with_pair_bias.num_head) != 8:
        return False, "mr_num_head!=8"
    if int(evoformer_config.msa_column_attention.num_head) != 8:
        return False, "mc_num_head!=8"
    if int(evoformer_config.triangle_attention_starting_node.num_head) != 4:
        return False, "ta_start_num_head!=4"
    if int(evoformer_config.triangle_attention_ending_node.num_head) != 4:
        return False, "ta_end_num_head!=4"
    if int(evoformer_config.msa_transition.num_intermediate_factor) != 4:
        return False, "mt_factor!=4"
    if int(evoformer_config.pair_transition.num_intermediate_factor) != 4:
        return False, "pt_factor!=4"
    if (
        float(evoformer_config.msa_row_attention_with_pair_bias.dropout_rate) != prng_pack.RATE_MSA_ROW
        or float(evoformer_config.triangle_multiplication_outgoing.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.triangle_multiplication_incoming.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.triangle_attention_starting_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.triangle_attention_ending_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.msa_column_attention.dropout_rate) != 0.0
        or float(evoformer_config.msa_transition.dropout_rate) != 0.0
        or float(evoformer_config.pair_transition.dropout_rate) != 0.0
        or float(evoformer_config.outer_product_mean.dropout_rate) != 0.0
    ):
        return False, "dropout_rate_mismatch"
    return True, "ok"


_SLAB_PROVENANCE_TOKEN = object()


@jax.tree_util.register_pytree_node_class
class _ExtraMaskProvenEmpty:
    """Zero-child pytree proof emitted only by af2.py after alphafold_input_features()."""

    __slots__ = ("_verified_token",)

    def __init__(self, *, _token: object = None):
        if _token is not _SLAB_PROVENANCE_TOKEN:
            raise ValueError("Cannot construct _ExtraMaskProvenEmpty without internal token")
        self._verified_token = _SLAB_PROVENANCE_TOKEN

    def tree_flatten(self):
        return (), (_SLAB_PROVENANCE_TOKEN,)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del children
        if aux_data != (_SLAB_PROVENANCE_TOKEN,):
            raise ValueError("Unverified _ExtraMaskProvenEmpty token in tree_unflatten")
        return cls(_token=_SLAB_PROVENANCE_TOKEN)


def issue_extra_mask_proven_empty() -> _ExtraMaskProvenEmpty:
    return _ExtraMaskProvenEmpty(_token=_SLAB_PROVENANCE_TOKEN)


@jax.tree_util.register_pytree_node_class
class _NativeTrunkSlab:
    """Pytree wrapper carrying one pre-packed immutable uint8 weight slab + unforgeable provenance into jax.jit."""

    __slots__ = (
        "slab", "is_full_evo", "stage_kind", "arch_id", "num_blocks",
        "_verified_token", "_ext_owner", "_mxfp8_epoch",
    )

    def __init__(
        self,
        slab: jax.Array,
        is_full_evo: bool,
        *,
        stage_kind: str = "main",
        arch_id: int | None = None,
        num_blocks: int | None = None,
        ext_owner: tuple[str, int, int] | None = None,
        mxfp8_epoch: int | None = None,
        _token: object = None,
    ):
        if not isinstance(is_full_evo, bool):
            raise TypeError(f"_NativeTrunkSlab requires explicit bool is_full_evo, got {type(is_full_evo).__name__}")
        if stage_kind not in _VALID_STAGE_KINDS:
            raise ValueError(f"Unsupported _NativeTrunkSlab stage_kind={stage_kind!r}")
        if _token is not _SLAB_PROVENANCE_TOKEN:
            if _is_jax_tracer(slab):
                raise ValueError(
                    "Cannot construct _NativeTrunkSlab from unverified tracer without provenance token"
                )
            reg_meta = _lookup_slab_meta(slab)
            if reg_meta is None:
                raise ValueError(
                    "Cannot construct _NativeTrunkSlab without provenance token from packer"
                )
            reg_kind, reg_stage, reg_arch, reg_nb = reg_meta
            if (reg_kind == 1) != is_full_evo or reg_stage != stage_kind:
                raise ValueError(
                    f"Conflicting slab provenance: wrapper (is_full_evo={is_full_evo}, stage={stage_kind}) "
                    f"vs registered ({reg_kind == 1}, {reg_stage})"
                )
            if arch_id is None:
                arch_id = reg_arch
            elif reg_arch is not None and int(arch_id) != reg_arch:
                raise ValueError(f"Conflicting slab arch_id: {arch_id} vs {reg_arch}")
            if num_blocks is None:
                num_blocks = reg_nb
            elif reg_nb is not None and int(num_blocks) != reg_nb:
                raise ValueError(f"Conflicting slab num_blocks: {num_blocks} vs {reg_nb}")
        if ext_owner is None and not _is_jax_nonconcrete(slab):
            ext_owner = _lookup_slab_ext_owner(slab)
        elif ext_owner is not None:
            ext_owner = _validate_ext_owner_tuple(ext_owner)
        if mxfp8_epoch is None:
            mx_ep = _lookup_slab_mxfp8_epoch(slab) if not _is_jax_nonconcrete(slab) else 0
        else:
            if isinstance(mxfp8_epoch, bool) or int(mxfp8_epoch) < 0:
                raise ValueError(f"Invalid mxfp8_epoch: {mxfp8_epoch!r}")
            mx_ep = int(mxfp8_epoch)
        self.slab = slab
        self.is_full_evo = is_full_evo
        self.stage_kind = str(stage_kind)
        self.arch_id = None if arch_id is None else int(arch_id)
        self.num_blocks = None if num_blocks is None else int(num_blocks)
        self._verified_token = _SLAB_PROVENANCE_TOKEN
        self._ext_owner = ext_owner
        self._mxfp8_epoch = mx_ep

    def tree_flatten(self):
        return (self.slab,), (
            _SLAB_PROVENANCE_TOKEN,
            self.is_full_evo,
            self.stage_kind,
            self.arch_id,
            self.num_blocks,
            self._ext_owner,
            self._mxfp8_epoch,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        if (
            not isinstance(aux_data, tuple)
            or len(aux_data) not in (5, 6, 7)
            or aux_data[0] is not _SLAB_PROVENANCE_TOKEN
        ):
            raise ValueError("Unverified _NativeTrunkSlab provenance token in tree_unflatten")
        if not isinstance(aux_data[1], bool) or aux_data[2] not in _VALID_STAGE_KINDS:
            raise ValueError("Invalid _NativeTrunkSlab metadata in tree_unflatten")
        raw_owner = aux_data[5] if len(aux_data) >= 6 else None
        ext_owner = None if raw_owner is None else _validate_ext_owner_tuple(raw_owner)
        mx_ep = int(aux_data[6]) if len(aux_data) == 7 else 0
        if mx_ep < 0:
            raise ValueError(f"Invalid _NativeTrunkSlab mxfp8_epoch in tree_unflatten: {mx_ep}")
        leaf = children[0]
        if ext_owner is not None and not _is_jax_nonconcrete(leaf):
            _register_ext_tape_owner(leaf, ext_owner[0], ext_owner[1], ext_owner[2])
        elif ext_owner is None and not _is_jax_nonconcrete(leaf):
            ext_owner = _lookup_slab_ext_owner(leaf)
        if not _is_jax_nonconcrete(leaf):
            if mx_ep == 0:
                mx_ep = _lookup_slab_mxfp8_epoch(leaf)
            elif (
                aux_data[1]
                and aux_data[2] == "main"
                and aux_data[3] == trunk_build.ARCH_IDS["sm120a"]
                and aux_data[4] is not None
                and fp8_enabled()
            ):
                dev_guess = ext_owner[1] if ext_owner is not None else 0
                actual_dev = _validate_concrete_slab_device(leaf, dev_guess)
                with _REGISTER_LOCK:
                    lib = _LIBS.get(("sm120a", actual_dev))
                if lib is not None and hasattr(lib, "tc2_trunk_mxfp8_cache_prepare"):
                    mx_ep = _prepare_mxfp8_slab_impl(
                        leaf, int(aux_data[4]), arch_tag="sm120a", dev_ord=actual_dev,
                        lib=lib, slab_is_full_evo=True, force_epoch=mx_ep,
                    )
        return cls(
            leaf,
            is_full_evo=aux_data[1],
            stage_kind=aux_data[2],
            arch_id=aux_data[3],
            num_blocks=aux_data[4],
            ext_owner=ext_owner,
            mxfp8_epoch=mx_ep,
            _token=_SLAB_PROVENANCE_TOKEN,
        )


def _unwrap_stage_slab_provenance(
    slab: Any,
    expected_stage: str,
    *,
    expected_arch_id: int | None = None,
    expected_num_blocks: int | None = None,
) -> jax.Array:
    """Fail-closed provenance check for all 4 trunk stages (main, extra, tmpl, sm)."""
    if expected_stage not in _VALID_STAGE_KINDS:
        raise ValueError(f"Invalid expected_stage={expected_stage!r}")
    if isinstance(slab, _NativeTrunkSlab):
        if getattr(slab, "_verified_token", None) is not _SLAB_PROVENANCE_TOKEN:
            raise ValueError(f"Unverified _NativeTrunkSlab token for stage={expected_stage}")
        if slab.stage_kind != expected_stage:
            raise ValueError(f"Cross-stage slab substitution: got {slab.stage_kind!r}, expected {expected_stage!r}")
        if expected_arch_id is not None and slab.arch_id is not None and slab.arch_id != int(expected_arch_id):
            raise ValueError(f"Slab arch_id mismatch for {expected_stage}: {slab.arch_id} != {expected_arch_id}")
        if expected_num_blocks is not None and slab.num_blocks is not None and slab.num_blocks != int(expected_num_blocks):
            raise ValueError(f"Slab num_blocks mismatch for {expected_stage}: {slab.num_blocks} != {expected_num_blocks}")
        reg_meta = _lookup_slab_meta(slab.slab)
        if reg_meta is not None:
            _, reg_stage, reg_arch, reg_nb = reg_meta
            if reg_stage != expected_stage:
                raise ValueError(f"Conflicting registered stage for {expected_stage}: {reg_stage!r}")
            if expected_arch_id is not None and reg_arch is not None and reg_arch != int(expected_arch_id):
                raise ValueError(f"Conflicting registered arch_id for {expected_stage}: {reg_arch} != {expected_arch_id}")
            if expected_num_blocks is not None and reg_nb is not None and reg_nb != int(expected_num_blocks):
                raise ValueError(f"Conflicting registered num_blocks for {expected_stage}: {reg_nb} != {expected_num_blocks}")
        return slab.slab
    reg_meta = _lookup_slab_meta(slab)
    if reg_meta is None:
        raise ValueError(
            f"Unverified raw/traced slab for stage={expected_stage!r}; pass a packer-issued _NativeTrunkSlab"
        )
    _, reg_stage, reg_arch, reg_nb = reg_meta
    if reg_stage != expected_stage:
        raise ValueError(f"Cross-stage raw slab substitution: got {reg_stage!r}, expected {expected_stage!r}")
    if expected_arch_id is not None and reg_arch is not None and reg_arch != int(expected_arch_id):
        raise ValueError(f"Raw slab arch_id mismatch for {expected_stage}: {reg_arch} != {expected_arch_id}")
    if expected_num_blocks is not None and reg_nb is not None and reg_nb != int(expected_num_blocks):
        raise ValueError(f"Raw slab num_blocks mismatch for {expected_stage}: {reg_nb} != {expected_num_blocks}")
    return slab


def _extract_full_stacked_from_scope(
    get_sub: Callable[[str], Mapping[str, Any]],
    num_blocks: int,
) -> list[jax.Array]:
    """Extract 79 stacked [num_blocks, ...] arrays matching tc2_trunk_pack_full_slab_ffi.

    Preserves exact native [out, in] orientation for TriMul/TriAttn and exact Haiku
    [in, out] orientation for OPM/MSARow/MSACol/MSATrans/PairTrans.
    """
    nb = int(num_blocks)

    def _tm_args(name: str) -> list[jax.Array]:
        p_proj = get_sub(f"{name}/projection")
        if p_proj is not None:
            ln_i = get_sub(f"{name}/left_norm_input")
            ln_o = get_sub(f"{name}/center_norm")
            gate = get_sub(f"{name}/gate")
            wp = jnp.swapaxes(jnp.asarray(p_proj["weights"], jnp.bfloat16), -1, -2)
            bp = jnp.asarray(p_proj["bias"], jnp.bfloat16)
            wg = jnp.swapaxes(jnp.asarray(gate["weights"], jnp.bfloat16), -1, -2)
            bg = jnp.asarray(gate["bias"], jnp.bfloat16)
        else:
            ln_i = get_sub(f"{name}/layer_norm_input")
            ln_o = get_sub(f"{name}/center_layer_norm")
            lp = get_sub(f"{name}/left_projection")
            rp = get_sub(f"{name}/right_projection")
            lg = get_sub(f"{name}/left_gate")
            rg = get_sub(f"{name}/right_gate")
            wp = jnp.swapaxes(
                jnp.concatenate([lp["weights"], rp["weights"]], axis=-1).astype(jnp.bfloat16), -1, -2
            )
            bp = jnp.concatenate([lp["bias"], rp["bias"]], axis=-1).astype(jnp.bfloat16)
            wg = jnp.swapaxes(
                jnp.concatenate([lg["weights"], rg["weights"]], axis=-1).astype(jnp.bfloat16), -1, -2
            )
            bg = jnp.concatenate([lg["bias"], rg["bias"]], axis=-1).astype(jnp.bfloat16)
        op = get_sub(f"{name}/output_projection")
        gl = get_sub(f"{name}/gating_linear")
        return [
            wp, bp, wg, bg,
            jnp.swapaxes(jnp.asarray(op["weights"], jnp.bfloat16), -1, -2),
            jnp.asarray(op["bias"], jnp.bfloat16),
            jnp.swapaxes(jnp.asarray(gl["weights"], jnp.bfloat16), -1, -2),
            jnp.asarray(gl["bias"], jnp.bfloat16),
            jnp.asarray(ln_i["scale"], jnp.float32),
            jnp.asarray(ln_i["offset"], jnp.float32),
            jnp.asarray(ln_o["scale"], jnp.float32),
            jnp.asarray(ln_o["offset"], jnp.float32),
        ]

    def _ta_args(name: str) -> list[jax.Array]:
        attn = get_sub(f"{name}/attention")
        qn = get_sub(f"{name}/query_norm")
        root = get_sub(name)
        return [
            jnp.swapaxes(jnp.asarray(attn["query_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(attn["key_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(attn["value_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(attn["gating_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(root["feat_2d_weights"], jnp.bfloat16), -1, -2),
            jnp.asarray(attn["gating_b"], jnp.bfloat16).reshape((nb, 128)),
            jnp.swapaxes(jnp.asarray(attn["output_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.asarray(attn["output_b"], jnp.bfloat16),
            jnp.asarray(qn["scale"], jnp.float32),
            jnp.asarray(qn["offset"], jnp.float32),
        ]

    opm_ln = get_sub("outer_product_mean/layer_norm_input")
    opm_lp = get_sub("outer_product_mean/left_projection")
    opm_rp = get_sub("outer_product_mean/right_projection")
    opm_root = get_sub("outer_product_mean")
    opm_args = [
        jnp.asarray(opm_ln["scale"], jnp.float32),
        jnp.asarray(opm_ln["offset"], jnp.float32),
        jnp.asarray(opm_lp["weights"], jnp.bfloat16),
        jnp.asarray(opm_rp["weights"], jnp.bfloat16),
        jnp.asarray(opm_lp["bias"], jnp.float32),
        jnp.asarray(opm_rp["bias"], jnp.float32),
        jnp.asarray(opm_root["output_w"], jnp.bfloat16),
        jnp.asarray(opm_root["output_b"], jnp.float32),
    ]

    mr_ln_m = get_sub("msa_row_attention_with_pair_bias/query_norm")
    mr_ln_z = get_sub("msa_row_attention_with_pair_bias/feat_2d_norm")
    mr_root = get_sub("msa_row_attention_with_pair_bias")
    mr_attn = get_sub("msa_row_attention_with_pair_bias/attention")
    mr_qkvg = jnp.stack([
        jnp.asarray(mr_attn["query_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mr_attn["key_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mr_attn["value_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mr_attn["gating_w"], jnp.bfloat16).reshape((nb, 256, 256)),
    ], axis=1)
    mr_args = [
        jnp.asarray(mr_ln_m["scale"], jnp.float32),
        jnp.asarray(mr_ln_m["offset"], jnp.float32),
        jnp.asarray(mr_ln_z["scale"], jnp.float32),
        jnp.asarray(mr_ln_z["offset"], jnp.float32),
        mr_qkvg,
        jnp.asarray(mr_root["feat_2d_weights"], jnp.bfloat16),
        jnp.asarray(mr_attn["gating_b"], jnp.float32).reshape((nb, 256)),
        jnp.asarray(mr_attn["output_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mr_attn["output_b"], jnp.float32),
    ]

    mc_ln_m = get_sub("msa_column_attention/query_norm")
    mc_attn = get_sub("msa_column_attention/attention")
    mc_qkvg = jnp.stack([
        jnp.asarray(mc_attn["query_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mc_attn["key_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mc_attn["value_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mc_attn["gating_w"], jnp.bfloat16).reshape((nb, 256, 256)),
    ], axis=1)
    mc_args = [
        jnp.asarray(mc_ln_m["scale"], jnp.float32),
        jnp.asarray(mc_ln_m["offset"], jnp.float32),
        mc_qkvg,
        jnp.asarray(mc_attn["gating_b"], jnp.float32).reshape((nb, 256)),
        jnp.asarray(mc_attn["output_w"], jnp.bfloat16).reshape((nb, 256, 256)),
        jnp.asarray(mc_attn["output_b"], jnp.float32),
    ]

    def _trans_args(name: str) -> list[jax.Array]:
        ln = get_sub(f"{name}/input_layer_norm")
        t1 = get_sub(f"{name}/transition1")
        t2 = get_sub(f"{name}/transition2")
        return [
            jnp.asarray(ln["scale"], jnp.float32),
            jnp.asarray(ln["offset"], jnp.float32),
            jnp.asarray(t1["weights"], jnp.bfloat16),
            jnp.asarray(t1["bias"], jnp.float32),
            jnp.asarray(t2["weights"], jnp.bfloat16),
            jnp.asarray(t2["bias"], jnp.float32),
        ]

    return [
        *_tm_args("triangle_multiplication_outgoing"),
        *_tm_args("triangle_multiplication_incoming"),
        *_ta_args("triangle_attention_starting_node"),
        *_ta_args("triangle_attention_ending_node"),
        *opm_args,
        *mr_args,
        *mc_args,
        *_trans_args("msa_transition"),
        *_trans_args("pair_transition"),
    ]


def pack_full_evoformer_stacked_args(
    stacked_args: Sequence[jax.Array],
    num_blocks: int,
    *,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
    fingerprint_u64: int | None = None,
) -> jax.Array:
    """Pack 79 stacked [num_blocks, ...] arrays into one full 9-sublayer uint8 slab."""
    if len(stacked_args) != 79:
        raise ValueError(f"Expected 79 stacked Evoformer weight arrays, got {len(stacked_args)}")
    if num_blocks < 1 or num_blocks > trunk_build.TC2_MAX_EVOFORMER_BLOCKS:
        raise ValueError(f"num_blocks={num_blocks} out of range [1, 48]")
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    slab_bytes = int(lib.tc2_trunk_weight_slab_bytes(aid, int(num_blocks)))
    if fingerprint_u64 is not None:
        fp_lo = np.int32(np.uint32(int(fingerprint_u64) & 0xFFFFFFFF))
        fp_hi = np.int32(np.uint32((int(fingerprint_u64) >> 32) & 0xFFFFFFFF))
    elif any(_is_jax_tracer(a) for a in stacked_args):
        fp_lo = np.int32(0)
        fp_hi = np.int32(0)
    else:
        fp = _hash_slab_args(arch_tag, int(num_blocks), stacked_args)
        fp_lo = np.int32(np.uint32(fp & 0xFFFFFFFF))
        fp_hi = np.int32(np.uint32((fp >> 32) & 0xFFFFFFFF))
    tname = _target_name("tc2_trunk_pack_full_slab", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    call = jax.ffi.ffi_call(
        tname,
        jax.ShapeDtypeStruct((slab_bytes + _slab_pad_bytes(stacked_args),), jnp.uint8),
        vmap_method="sequential",
    )
    raw = _record_slab_kind(call(
        *stacked_args,
        arch_id=np.int32(aid),
        num_blocks=np.int32(num_blocks),
        fp_lo=fp_lo,
        fp_hi=fp_hi,
    ), 1)
    actual_dev = _validate_concrete_slab_device(raw, dev_ord)
    if fp8_enabled() and arch_tag == "sm120a" and not _is_jax_tracer(raw):
        fp_u64 = (int(np.uint32(fp_hi)) << 32) | int(np.uint32(fp_lo))
        prepare_mxfp8_slab(
            raw, int(num_blocks), arch_tag=arch_tag, dev_ord=actual_dev,
            lib=lib, fingerprint_u64=fp_u64, slab_is_full_evo=True,
        )
    return _register_ext_tape_owner(raw, arch_tag, actual_dev, _EXT_TAPE_SLOT_MAIN)


def pack_full_evoformer_weight_slab(
    blocks_params: Sequence[Mapping[str, Any]],
    *,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
    fingerprint_u64: int | None = None,
) -> jax.Array:
    """Pack a sequence of 1..48 per-block dicts (all 9 sublayers) into one uint8 slab."""
    nb = len(blocks_params)
    if nb < 1 or nb > trunk_build.TC2_MAX_EVOFORMER_BLOCKS:
        raise ValueError(f"num_blocks={nb} out of range [1, 48]")
    def _stack(sub: str, keys: tuple[str, ...], fn: Callable[[Mapping[str, Any]], dict[str, jax.Array]]):
        per_blk = [fn(b[sub]) for b in blocks_params]
        return [jnp.stack([p[k] for p in per_blk], axis=0) for k in keys]

    opm_keys = ("ln_scale", "ln_offset", "left_w", "right_w", "left_b", "right_b", "out_w", "out_b")
    mr_keys = ("ln_m_scale", "ln_m_offset", "ln_z_scale", "ln_z_offset", "qkvg", "feat_2d", "gb", "wo", "bo")
    mc_keys = ("ln_m_scale", "ln_m_offset", "qkvg", "gb", "wo", "bo")
    tr_keys = ("ln_scale", "ln_offset", "w1", "b1", "w2", "b2")
    args = [
        *_stack("tm_out", (*_TM_KEYS_BF16, *_TM_KEYS_F32), _extract_tm_block),
        *_stack("tm_in", (*_TM_KEYS_BF16, *_TM_KEYS_F32), _extract_tm_block),
        *_stack("ta_start", (*_TA_KEYS_BF16, *_TA_KEYS_F32), _extract_ta_block),
        *_stack("ta_end", (*_TA_KEYS_BF16, *_TA_KEYS_F32), _extract_ta_block),
        *[jnp.stack([jnp.asarray(b["opm"][k], jnp.bfloat16 if k in ("left_w", "right_w", "out_w") else jnp.float32) for b in blocks_params], axis=0) for k in opm_keys],
        *[jnp.stack([jnp.asarray(b["msa_row"][k], jnp.bfloat16 if k in ("qkvg", "feat_2d", "wo") else jnp.float32) for b in blocks_params], axis=0) for k in mr_keys],
        *[jnp.stack([jnp.asarray(b["msa_col"][k], jnp.bfloat16 if k in ("qkvg", "wo") else jnp.float32) for b in blocks_params], axis=0) for k in mc_keys],
        *[jnp.stack([jnp.asarray(b["msa_trans"][k], jnp.bfloat16 if k in ("w1", "w2") else jnp.float32) for b in blocks_params], axis=0) for k in tr_keys],
        *[jnp.stack([jnp.asarray(b["pair_trans"][k], jnp.bfloat16 if k in ("w1", "w2") else jnp.float32) for b in blocks_params], axis=0) for k in tr_keys],
    ]
    return pack_full_evoformer_stacked_args(args, nb, cc=cc, cmdbuf=cmdbuf, fingerprint_u64=fingerprint_u64)


def pack_model_evoformer_slab(
    model_parameters: Mapping[str, Any],
    *,
    num_blocks: int = 48,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
) -> _NativeTrunkSlab:
    """Pre-pack one AlphaFold model's 48-block Evoformer params into a verified _NativeTrunkSlab."""
    nb = int(num_blocks)
    def _get_sub(rel: str):
        key = f"{_EVO_SCOPE}/{rel}"
        return model_parameters.get(key)

    _lib, arch_tag, _dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    args = _extract_full_stacked_from_scope(_get_sub, nb)
    raw = pack_full_evoformer_stacked_args(args, nb, cc=cc, cmdbuf=cmdbuf)
    _record_slab_meta(raw, 1, stage_kind="main", arch_id=aid, num_blocks=nb)
    return _NativeTrunkSlab(
        raw,
        is_full_evo=True,
        stage_kind="main",
        arch_id=aid,
        num_blocks=nb,
        _token=_SLAB_PROVENANCE_TOKEN,
    )


def all_masks_threefry_enabled() -> bool:
    """Return True when standalone per-pass tc2_trunk_gen_all_masks_threefry packing is active."""
    if os.environ.get("BC2_CUDA_ALL_MASKS_THREEFRY", "1").strip() == "0":
        return False
    return bool(prng_pack.gpu_threefry_enabled())


def can_prepack_multimer_pass_dropouts(
    config: Any,
    global_config: Any,
    batch: Mapping[str, Any],
    *,
    skip_all_dropout: bool,
) -> dict[str, Any] | None:
    """Return pass-packing metadata iff ALL multimer trunk stacks + SM will run natively."""
    if skip_all_dropout or not all_masks_threefry_enabled():
        return None
    if not native_trunk_enabled() or not native_aux_enabled() or not native_sm_enabled():
        return None
    if bool(global_config.get("use_cueq", False)) or not _bf16_enabled_for_call(global_config):
        return None
    if "entity_id" not in batch or "all_atom_positions" not in batch or "initial_atom_pos" in batch:
        return None
    if (
        batch.get("_tc2_trunk_slab") is None
        or batch.get("_tc2_extra_slab") is None
        or batch.get("_tc2_sm_slab") is None
    ):
        return None
    aatype = batch.get("aatype")
    if aatype is None or getattr(aatype, "ndim", 0) != 1:
        return None
    l_dim = int(aatype.shape[0])
    if l_dim <= 0 or l_dim > 2048:
        return None
    emb_cfg = config.embeddings_and_evoformer
    evo_cfg = emb_cfg.evoformer
    num_main = int(emb_cfg.evoformer_num_block)
    num_extra = int(emb_cfg.extra_msa_stack_num_block)
    opm_first = bool(evo_cfg.outer_product_mean.first)
    if num_main < 1 or num_main > 48 or num_extra < 1 or num_extra > 4 or not opm_first:
        return None
    # Verify empty extra_msa_mask proof: zero-row (0, L) is statically empty;
    # non-empty (N, L) requires host proof (tracer) or concrete all-zero check.
    raw_em = batch.get("extra_msa_mask")
    if raw_em is None or getattr(raw_em, "ndim", 0) != 2 or int(raw_em.shape[1]) != l_dim:
        return None
    raw_em_slice = raw_em[:emb_cfg.num_extra_msa]
    if int(raw_em_slice.shape[0]) > 0:
        em_proof = batch.get("_tc2_extra_mask_proven_empty")
        if _is_jax_tracer(raw_em_slice):
            if em_proof is None or _is_jax_tracer(em_proof):
                return None
            if isinstance(em_proof, _ExtraMaskProvenEmpty):
                proven_empty = getattr(em_proof, "_verified_token", None) is _SLAB_PROVENANCE_TOKEN
            elif isinstance(em_proof, bool):
                proven_empty = em_proof
            else:
                proven_empty = False
            if not proven_empty:
                return None
        else:
            if bool(np.any(np.asarray(raw_em_slice) != 0)):
                return None
    # Template eligibility matching TemplateEmbedding + try_run_native_template_stack().
    tmpl_cfg = emb_cfg.template
    template_enabled = bool(tmpl_cfg.enabled)
    num_templates = 0
    num_tmpl_blocks = 0
    if template_enabled:
        if batch.get("_tc2_tmpl_slab") is None or "template_aatype" not in batch:
            return None
        num_templates = int(batch["template_aatype"].shape[0])
        tps = tmpl_cfg.template_pair_stack
        num_tmpl_blocks = int(tps.num_block)
        if (
            num_templates < 1
            or int(tmpl_cfg.num_channels) != 64
            or num_tmpl_blocks < 1 or num_tmpl_blocks > 2
            or int(tps.triangle_attention_starting_node.num_head) != 4
            or int(tps.triangle_attention_ending_node.num_head) != 4
            or int(tps.pair_transition.num_intermediate_factor) != 2
            or float(tps.triangle_multiplication_outgoing.dropout_rate) != prng_pack.RATE_PAIR
            or float(tps.triangle_multiplication_incoming.dropout_rate) != prng_pack.RATE_PAIR
            or float(tps.triangle_attention_starting_node.dropout_rate) != prng_pack.RATE_PAIR
            or float(tps.triangle_attention_ending_node.dropout_rate) != prng_pack.RATE_PAIR
            or float(tps.pair_transition.dropout_rate) != 0.0
            or not bool(tps.triangle_multiplication_outgoing.get("shared_dropout", True))
            or not bool(tps.triangle_multiplication_incoming.get("shared_dropout", True))
            or not bool(tps.triangle_attention_starting_node.get("shared_dropout", True))
            or not bool(tps.triangle_attention_ending_node.get("shared_dropout", True))
            or str(tps.triangle_multiplication_outgoing.get("orientation", "per_row")) != "per_row"
            or str(tps.triangle_multiplication_incoming.get("orientation", "per_row")) != "per_row"
            or str(tps.triangle_attention_starting_node.get("orientation", "per_row")) != "per_row"
            or str(tps.triangle_attention_ending_node.get("orientation", "per_column")) != "per_column"
        ):
            return None
    # Main Evoformer eligibility (validate actual configured channels and post-template n_msa).
    raw_msa = batch.get("msa_feat")
    if raw_msa is None or getattr(raw_msa, "ndim", 0) < 1:
        return None
    n_msa_total = int(raw_msa.shape[0]) + (num_templates if template_enabled else 0)
    ok_evo, _ = native_trunk_eligible(
        evoformer_config=evo_cfg,
        global_config=global_config,
        model_family="multimer",
        num_blocks=num_main,
        n_msa=n_msa_total,
        l_dim=l_dim,
        pair_l_dim=l_dim,
        pair_c_z=int(emb_cfg.pair_channel),
        c_m=int(emb_cfg.msa_channel),
    )
    if not ok_evo:
        return None
    # Extra-MSA config checks matching try_run_native_extra_msa_stack().
    if (
        float(evo_cfg.triangle_multiplication_outgoing.dropout_rate) != prng_pack.RATE_PAIR
        or float(evo_cfg.triangle_multiplication_incoming.dropout_rate) != prng_pack.RATE_PAIR
        or float(evo_cfg.triangle_attention_starting_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(evo_cfg.triangle_attention_ending_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(evo_cfg.pair_transition.dropout_rate) != 0.0
        or int(evo_cfg.pair_transition.num_intermediate_factor) != 4
    ):
        return None
    # StructureModule eligibility matching try_run_native_structure_module().
    sm_head = config.heads.get("structure_module")
    if sm_head is None or not getattr(sm_head, "weight", 0.0):
        return None
    nl_sm = int(sm_head.num_layer)
    if (
        nl_sm < 1 or nl_sm > 8
        or int(sm_head.num_channel) != 384
        or int(sm_head.num_head) != 12
        or int(sm_head.num_scalar_qk) != 16
        or int(sm_head.num_scalar_v) != 16
        or int(sm_head.num_point_qk) != 4
        or int(sm_head.num_point_v) != 8
        or int(sm_head.num_layer_in_transition) != 3
        or int(sm_head.sidechain.num_channel) != 128
        or int(sm_head.sidechain.num_residual_block) != 2
        or float(sm_head.dropout) != prng_pack.RATE_SM
    ):
        return None
    return {
        "L": l_dim,
        "num_main_blocks": num_main,
        "num_extra_blocks": num_extra,
        "num_templates": num_templates,
        "num_tmpl_blocks": num_tmpl_blocks,
        "num_sm_layers": nl_sm,
        "opm_first": opm_first,
        "template_enabled": template_enabled,
        "empty_extra_msa": True,
    }


def _pack_evo_dropout_masks(
    safe_subkey: Any,
    *,
    L: int,
    num_blocks: int,
    opm_first: bool,
    use_dropout: Any,
    skip_all_dropout: bool,
    cmdbuf: bool = True,
    prepacked_keep_msa: jax.Array | None = None,
    prepacked_keep_pair: jax.Array | None = None,
    prepacked_msa_kr: jax.Array | None = None,
    prepacked_pair_kr: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, bool]:
    """Pack exact 240-site main Evoformer Bernoulli dropout masks matching modules_multimer.py."""
    if skip_all_dropout or (safe_subkey is None and prepacked_keep_msa is None):
        return (
            jnp.ones((num_blocks, L, 256), dtype=jnp.uint8),
            jnp.ones((num_blocks, 4, L, 128), dtype=jnp.uint8),
            jnp.asarray([1.0], dtype=jnp.float32),
            jnp.asarray([1.0], dtype=jnp.float32),
            False,
        )
    if prepacked_keep_msa is not None and prepacked_keep_pair is not None:
        msa_kr_f32 = (
            prepacked_msa_kr
            if prepacked_msa_kr is not None
            else jnp.asarray(prng_pack._weak_keep_rate(prng_pack.RATE_MSA_ROW, use_dropout), dtype=jnp.bfloat16).astype(jnp.float32).reshape((1,))
        )
        pair_kr_f32 = (
            prepacked_pair_kr
            if prepacked_pair_kr is not None
            else jnp.asarray(prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, use_dropout), dtype=jnp.bfloat16).astype(jnp.float32).reshape((1,))
        )
        return prepacked_keep_msa, prepacked_keep_pair, msa_kr_f32, pair_kr_f32, True
    main_root = safe_subkey.get() if hasattr(safe_subkey, "get") else safe_subkey
    msa_kr = prng_pack._weak_keep_rate(prng_pack.RATE_MSA_ROW, use_dropout)
    pair_kr = prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, use_dropout)
    _, keep_msa, keep_pair = prng_pack.draw_evo_masks(
        main_root,
        L=L,
        num_blocks=num_blocks,
        c_m=256,
        c_z=128,
        opm_first=opm_first,
        msa_kr=msa_kr,
        pair_kr=pair_kr,
        write_msa=True,
        write_pair=True,
        cmdbuf=cmdbuf,
    )
    msa_kr_f32 = jnp.asarray(msa_kr, dtype=jnp.bfloat16).astype(jnp.float32).reshape((1,))
    pair_kr_f32 = jnp.asarray(pair_kr, dtype=jnp.bfloat16).astype(jnp.float32).reshape((1,))
    return keep_msa, keep_pair, msa_kr_f32, pair_kr_f32, True


def run_native_evoformer_stack(
    msa_in: jax.Array,
    pair_in: jax.Array,
    seq_mask: jax.Array,
    msa_mask: jax.Array,
    *,
    num_blocks: int,
    opm_first: bool,
    safe_subkey: Any,
    use_dropout: Any,
    skip_all_dropout: bool,
    prepacked_slab: jax.Array | None = None,
    preset: int | None = None,
    cmdbuf: bool = True,
    prepacked_keep_msa: jax.Array | None = None,
    prepacked_keep_pair: jax.Array | None = None,
    prepacked_msa_kr: jax.Array | None = None,
    prepacked_pair_kr: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run the sealed single-DSO 9-sublayer native Evoformer stack inside Haiku apply."""
    n_msa, l_dim, c_m = int(msa_in.shape[0]), int(msa_in.shape[1]), int(msa_in.shape[2])
    eff_preset = (
        trunk_build.TC2_TAPE_TIER_0_NONE
        if (n_msa > 8 and preset is None)
        else (native_trunk_tape_tier(opm_first=bool(opm_first)) if preset is None else int(preset))
    )
    if n_msa > 8:
        drop_false = (use_dropout is False) or (isinstance(use_dropout, np.bool_) and not bool(use_dropout))
        if (
            n_msa > 512
            or not deep_msa_t0_enabled()
            or not skip_all_dropout
            or not drop_false
            or eff_preset != trunk_build.TC2_TAPE_TIER_0_NONE
        ):
            raise ValueError(f"Unsupported deep-MSA native trunk config msa={msa_in.shape} preset={eff_preset} use_dropout={use_dropout}")
    if c_m != 256 or int(pair_in.shape[-1]) != 128 or n_msa < 1 or n_msa > 512:
        raise ValueError(f"Unsupported native trunk shape msa={msa_in.shape} pair={pair_in.shape}")
    if prepacked_slab is not None:
        slab = prepacked_slab
    else:
        import haiku as hk

        def _get_hk_sub(rel: str):
            raise RuntimeError(
                "Native CUDA trunk requires prepacked_slab from AlphaFoldDesignModel "
                "or explicit pack_full_evoformer_weight_slab()."
            )
        _ = hk
        slab = pack_full_evoformer_stacked_args(
            _extract_full_stacked_from_scope(_get_hk_sub, num_blocks), num_blocks, cmdbuf=cmdbuf
        )

    keep_msa, keep_pair, msa_kr_f32, pair_kr_f32, use_drop = _pack_evo_dropout_masks(
        safe_subkey,
        L=l_dim,
        num_blocks=int(num_blocks),
        opm_first=bool(opm_first),
        use_dropout=use_dropout,
        skip_all_dropout=bool(skip_all_dropout),
        cmdbuf=cmdbuf,
        prepacked_keep_msa=prepacked_keep_msa,
        prepacked_keep_pair=prepacked_keep_pair,
        prepacked_msa_kr=prepacked_msa_kr,
        prepacked_pair_kr=prepacked_pair_kr,
    )
    seq_mask_u8 = (seq_mask > 0.5).astype(jnp.uint8)
    msa_mask_u8 = (msa_mask > 0.5).astype(jnp.uint8)
    raw_slab, eff_full_evo = _unwrap_slab_provenance(slab, None)
    verified_slab = (
        slab
        if (isinstance(slab, _NativeTrunkSlab) and getattr(slab, "_verified_token", None) is _SLAB_PROVENANCE_TOKEN)
        else _NativeTrunkSlab(raw_slab, is_full_evo=eff_full_evo, _token=_SLAB_PROVENANCE_TOKEN)
    )
    return trunk_evoformer_stack(
        msa_in, pair_in, seq_mask_u8, msa_mask_u8, verified_slab,
        num_blocks=int(num_blocks),
        preset=eff_preset,
        keep_msa_u8=keep_msa,
        keep_pair_u8=keep_pair,
        msa_kr_f32=msa_kr_f32,
        pair_kr_f32=pair_kr_f32,
        use_dropout=use_drop,
        opm_first=bool(opm_first),
        cmdbuf=cmdbuf,
        slab_is_full_evo=eff_full_evo,
    )


def try_run_native_evoformer_stack(
    msa_in: jax.Array,
    pair_in: jax.Array,
    seq_mask: jax.Array,
    msa_mask: jax.Array,
    *,
    evoformer_config: Any,
    global_config: Any,
    num_blocks: int,
    safe_subkey: Any,
    use_dropout: Any,
    skip_all_dropout: bool,
    prepacked_slab: jax.Array | None = None,
    prepacked_keep_msa: jax.Array | None = None,
    prepacked_keep_pair: jax.Array | None = None,
    prepacked_msa_kr: jax.Array | None = None,
    prepacked_pair_kr: jax.Array | None = None,
    allow_deep_msa_t0: bool = False,
) -> tuple[jax.Array, jax.Array] | None:
    """Opt-in AlphaFoldDesignModel hook; returns None only for unsupported geometry/config."""
    global _LAST_DISPATCH_INFO
    if prepacked_slab is None:
        _LAST_DISPATCH_INFO = {"dispatched": False, "reason": "missing_prepacked_slab"}
        return None
    n_msa, l_dim, c_m = int(msa_in.shape[0]), int(msa_in.shape[1]), int(msa_in.shape[2])
    drop_false = (use_dropout is False) or (isinstance(use_dropout, np.bool_) and not bool(use_dropout))
    deep_ok = bool(allow_deep_msa_t0) and deep_msa_t0_enabled() and bool(skip_all_dropout) and drop_false
    ok, reason = native_trunk_eligible(
        evoformer_config=evoformer_config,
        global_config=global_config,
        model_family="multimer" if bool(evoformer_config.outer_product_mean.first) else "monomer",
        num_blocks=int(num_blocks),
        n_msa=n_msa,
        l_dim=l_dim,
        pair_l_dim=int(pair_in.shape[0]),
        pair_c_z=int(pair_in.shape[2]),
        c_m=c_m,
        allow_deep_msa_t0=deep_ok,
    )
    if not ok:
        _LAST_DISPATCH_INFO = {
            "dispatched": False, "reason": reason, "L": l_dim, "S": n_msa, "nb": int(num_blocks)
        }
        return None
    _LAST_DISPATCH_INFO = {
        "dispatched": True,
        "reason": "deep_msa_t0_ok" if n_msa > 8 else "native_ok",
        "L": l_dim,
        "S": n_msa,
        "nb": int(num_blocks),
    }
    return run_native_evoformer_stack(
        msa_in, pair_in, seq_mask, msa_mask,
        num_blocks=int(num_blocks),
        opm_first=bool(evoformer_config.outer_product_mean.first),
        safe_subkey=safe_subkey,
        use_dropout=use_dropout,
        skip_all_dropout=bool(skip_all_dropout),
        prepacked_slab=prepacked_slab,
        preset=trunk_build.TC2_TAPE_TIER_0_NONE if n_msa > 8 else None,
        cmdbuf=_afm_env.cmdbuf_enabled(),
        prepacked_keep_msa=prepacked_keep_msa,
        prepacked_keep_pair=prepacked_keep_pair,
        prepacked_msa_kr=prepacked_msa_kr,
        prepacked_pair_kr=prepacked_pair_kr,
    )


# ---------------------------------------------------------------------------
# W3C-1 / W3C-2: TemplatePairStack, ExtraMsaStack, and StructureModule wiring
# ---------------------------------------------------------------------------

def _query_tmpl64_layout(
    lib: ctypes.CDLL, L: int, n_tmpl: int, n_blocks: int, *, full_save: bool, has_tail: bool = True
) -> _CTc2Tmpl64TapeLayout:
    out = _CTc2Tmpl64TapeLayout()
    st = int(lib.tc2_trunk_tmpl64_layout(
        int(L), int(n_tmpl), int(n_blocks),
        1 if full_save else 0, 1 if has_tail else 0,
        ctypes.byref(out),
    ))
    if st != trunk_build.TC2_OK:
        raise RuntimeError(f"tc2_trunk_tmpl64_layout failed with status {st}")
    return out


def _query_extra_msa_sizes(
    lib: ctypes.CDLL,
    arch_id: int,
    L: int,
    n_extra: int,
    preset: int,
    *,
    opm_first: bool = True,
) -> tuple[int, int]:
    _check_frozen_planner_env()
    tape_b = ctypes.c_uint64()
    sc_b = ctypes.c_uint64()
    if hasattr(lib, "afm_core_extra_msa_plan_sizes_v2"):
        st = int(lib.afm_core_extra_msa_plan_sizes_v2(
            int(arch_id), int(L), int(n_extra), int(preset),
            ctypes.c_uint8(1 if opm_first else 0),
            ctypes.byref(tape_b), ctypes.byref(sc_b),
        ))
    else:
        if not opm_first:
            raise RuntimeError("Loaded core DSO lacks afm_core_extra_msa_plan_sizes_v2 for opm_first=False")
        st = int(lib.tc2_trunk_extra_msa_plan_sizes(
            int(arch_id), int(L), int(n_extra), int(preset),
            ctypes.byref(tape_b), ctypes.byref(sc_b),
        ))
    if st != trunk_build.TC2_OK:
        raise RuntimeError(
            f"extra_msa_plan_sizes(arch={arch_id}, L={L}, n={n_extra}, preset={preset}, opm_first={opm_first}) failed: {st}"
        )
    return int(tape_b.value), int(sc_b.value)


def _query_sm_sizes(
    lib: ctypes.CDLL, L: int, num_layers: int, *, save_for_bwd: bool, use_tf32_gemm: bool = False
) -> _CTc2SmSizes:
    dims = _CTc2SmDims(
        L=int(L), num_layers=int(num_layers), c_s=384, c_z=128, num_head=12,
        use_dropout=0, stop_rot_gradient=0, rec0_bb_only=0,
        save_for_bwd=1 if save_for_bwd else 0,
        use_bf16_pair_cache=0, use_tf32_gemm=1 if use_tf32_gemm else 0,
        eps=1e-5, position_scale=20.0,
    )
    out = _CTc2SmSizes()
    st = int(lib.tc2_trunk_sm_query_sizes(ctypes.byref(dims), ctypes.byref(out)))
    if st != trunk_build.TC2_OK:
        raise RuntimeError(f"tc2_trunk_sm_query_sizes failed with status {st}")
    return out


def _available_aux_vram_bytes(lib: ctypes.CDLL, arch_id: int, L: int) -> int:
    """Return conservative free VRAM budget available for Extra/Template tapes after Main+SM reserves."""
    tot_vram, free_vram = _resolve_vram_budget(preset=trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY)
    avail = min(int(tot_vram), int(free_vram))
    # Reserve Main Evoformer T1 checkpoint (~48 blocks * (L^2*128 + L*256)*2B) + SM T1 (~L^2*512B + 1 GiB safety).
    main_t1 = 48 * ((L * L * 128 + L * 256) * 2)
    sm_res = int(_query_sm_sizes(lib, L, 8, save_for_bwd=True).tape_bytes) + (1 << 30)
    return max(0, avail - main_t1 - sm_res)


def _resolve_extra_msa_preset(
    lib: ctypes.CDLL,
    arch_id: int,
    L: int,
    n_extra: int,
    *,
    opm_first: bool = True,
    workers_per_gpu: int = 1,
) -> int:
    raw = (_afm_env.get_env_str(
        "AFM_EXTRA_TAPE_TIER", aliases=("BC2_CUDA_NATIVE_EXTRA_TAPE_TIER",), default=""
    ) or "").lower()
    valid_ex = ("1", "2", "3", "4") if _extra_graded_enabled() else ("1", "4")
    if raw in valid_ex:
        return int(raw)
    if (
        external_tape_enabled()
        and jax.default_backend() == "gpu"
        and max(1, int(_MULTI_STATE_COUNT.get())) == 1
        and max(1, int(workers_per_gpu)) == 1
        and hasattr(lib, "tc2_trunk_ext_tape_query")
    ):
        try:
            dev_ord = _target_cuda_ordinal(_target_cuda_device())
            joint = _plan_joint_main_and_extra_auto(
                lib, arch_id, dev_ord, int(L), n_msa=2, num_blocks=48,
                n_extra=int(n_extra), opm_first=bool(opm_first),
            )
            if joint is not None:
                return int(joint[0])
        except Exception:
            pass
    try:
        avail = _available_aux_vram_bytes(lib, arch_id, L)
    except Exception:
        return trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY
    cap = int(avail * 0.35)
    fallback_cands = (
        (
            trunk_build.TC2_TAPE_TIER_4_FULL_SAVE,
            trunk_build.TC2_TAPE_TIER_3_BALANCED,
            trunk_build.TC2_TAPE_TIER_2_COMPACT,
        )
        if _extra_graded_enabled()
        else (trunk_build.TC2_TAPE_TIER_4_FULL_SAVE,)
    )
    # Pick highest Extra-MSA tier that fits comfortably within free VRAM after Main+SM reservations.
    for cand in fallback_cands:
        try:
            c_tape, c_sc = _query_extra_msa_sizes(
                lib, arch_id, L, n_extra, cand, opm_first=bool(opm_first)
            )
            if (c_tape + c_sc) <= cap:
                return cand
        except Exception:
            continue
    return trunk_build.TC2_TAPE_TIER_1_CKPT_ONLY


def _resolve_tmpl_full_save(lib: ctypes.CDLL, L: int, n_tmpl: int, n_blocks: int) -> bool:
    try:
        avail = _available_aux_vram_bytes(lib, trunk_build.ARCH_IDS[_active_cc_and_ordinal()[2]], L)
    except Exception:
        return False
    lay = _query_tmpl64_layout(lib, L, n_tmpl, n_blocks, full_save=True, has_tail=True)
    return int(lay.total_tape_bytes + lay.peak_scratch_bytes) <= int(avail * 0.25)


def pack_model_tmpl64_slab(
    model_parameters: Mapping[str, Any],
    *,
    num_blocks: int = 2,
    model_family: str = "multimer",
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
) -> jax.Array:
    """Pack AF2 TemplateEmbedding / TemplatePairStack (C=64) into uint8 slab."""
    nb = int(num_blocks)
    if nb < 1 or nb > 2:
        raise ValueError(f"tmpl64 num_blocks={nb} out of range [1, 2]")
    if model_family not in ("multimer", "monomer"):
        raise ValueError(f"Unsupported model_family={model_family!r}")
    _, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    ste = f"{_TMPL_SCOPE}/single_template_embedding"
    ti = (
        f"{ste}/template_embedding_iteration"
        if model_family == "multimer"
        else f"{ste}/template_pair_stack/__layer_stack_no_state"
    )

    def _get(path: str) -> Mapping[str, Any]:
        val = model_parameters.get(path)
        if val is None:
            raise KeyError(f"Missing template parameter scope: {path}")
        return val

    def _tm(name: str) -> list[jax.Array]:
        base = f"{ti}/{name}"
        if f"{base}/projection" in model_parameters:
            li = _get(f"{base}/left_norm_input")
            lc = _get(f"{base}/center_norm")
            proj = _get(f"{base}/projection")
            gate = _get(f"{base}/gate")
            wp, bp = jnp.asarray(proj["weights"], jnp.bfloat16), jnp.asarray(proj["bias"], jnp.float32)
            wg, bg = jnp.asarray(gate["weights"], jnp.bfloat16), jnp.asarray(gate["bias"], jnp.float32)
        else:
            li = _get(f"{base}/layer_norm_input")
            lc = _get(f"{base}/center_layer_norm")
            lp, rp = _get(f"{base}/left_projection"), _get(f"{base}/right_projection")
            lg, rg = _get(f"{base}/left_gate"), _get(f"{base}/right_gate")
            wp = jnp.concatenate([lp["weights"], rp["weights"]], axis=-1).astype(jnp.bfloat16)
            bp = jnp.concatenate([lp["bias"], rp["bias"]], axis=-1).astype(jnp.float32)
            wg = jnp.concatenate([lg["weights"], rg["weights"]], axis=-1).astype(jnp.bfloat16)
            bg = jnp.concatenate([lg["bias"], rg["bias"]], axis=-1).astype(jnp.float32)
        op = _get(f"{base}/output_projection")
        go = _get(f"{base}/gating_linear")
        return [
            jnp.asarray(li["scale"], jnp.float32), jnp.asarray(li["offset"], jnp.float32),
            wp, bp, wg, bg,
            jnp.asarray(lc["scale"], jnp.float32), jnp.asarray(lc["offset"], jnp.float32),
            jnp.asarray(op["weights"], jnp.bfloat16), jnp.asarray(op["bias"], jnp.float32),
            jnp.asarray(go["weights"], jnp.bfloat16), jnp.asarray(go["bias"], jnp.float32),
        ]

    def _ta(name: str) -> list[jax.Array]:
        base = f"{ti}/{name}"
        qn = _get(f"{base}/query_norm")
        root = _get(base)
        att = _get(f"{base}/attention")
        wqkvg = jnp.concatenate([
            jnp.asarray(att["query_w"], jnp.bfloat16).reshape((nb, 64, 64)),
            jnp.asarray(att["key_w"], jnp.bfloat16).reshape((nb, 64, 64)),
            jnp.asarray(att["value_w"], jnp.bfloat16).reshape((nb, 64, 64)),
            jnp.asarray(att["gating_w"], jnp.bfloat16).reshape((nb, 64, 64)),
        ], axis=2)
        return [
            jnp.asarray(qn["scale"], jnp.float32), jnp.asarray(qn["offset"], jnp.float32),
            wqkvg,
            jnp.asarray(root["feat_2d_weights"], jnp.bfloat16),
            jnp.asarray(att["gating_b"], jnp.float32).reshape((nb, 64)),
            jnp.asarray(att["output_w"], jnp.bfloat16).reshape((nb, 64, 64)),
            jnp.asarray(att["output_b"], jnp.float32).reshape((nb, 64)),
        ]

    pt_ln = _get(f"{ti}/pair_transition/input_layer_norm")
    pt_t1 = _get(f"{ti}/pair_transition/transition1")
    pt_t2 = _get(f"{ti}/pair_transition/transition2")
    if model_family == "multimer":
        out_ln = _get(f"{ste}/output_layer_norm")
        out_lin = _get(f"{_TMPL_SCOPE}/output_linear")
        out_ln_s = jnp.asarray(out_ln["scale"], jnp.float32)
        out_ln_o = jnp.asarray(out_ln["offset"], jnp.float32)
        out_w = jnp.asarray(out_lin["weights"], jnp.bfloat16)
        out_b = jnp.asarray(out_lin["bias"], jnp.float32)
    else:
        out_ln_opt = model_parameters.get(f"{ste}/output_layer_norm")
        out_ln_s = jnp.asarray(out_ln_opt["scale"], jnp.float32) if out_ln_opt is not None else jnp.ones((64,), jnp.float32)
        out_ln_o = jnp.asarray(out_ln_opt["offset"], jnp.float32) if out_ln_opt is not None else jnp.zeros((64,), jnp.float32)
        out_w = jnp.zeros((64, 128), jnp.bfloat16)
        out_b = jnp.zeros((128,), jnp.float32)
    args = [
        *_tm("triangle_multiplication_outgoing"),
        *_tm("triangle_multiplication_incoming"),
        *_ta("triangle_attention_starting_node"),
        *_ta("triangle_attention_ending_node"),
        jnp.asarray(pt_ln["scale"], jnp.float32), jnp.asarray(pt_ln["offset"], jnp.float32),
        jnp.asarray(pt_t1["weights"], jnp.bfloat16), jnp.asarray(pt_t1["bias"], jnp.float32),
        jnp.asarray(pt_t2["weights"], jnp.bfloat16), jnp.asarray(pt_t2["bias"], jnp.float32),
        out_ln_s, out_ln_o, out_w, out_b,
    ]
    slab_bytes = nb * _TMPL_BLK_BYTES + _TMPL_TAIL_BYTES
    aid = trunk_build.ARCH_IDS[arch_tag]
    tname = _target_name("tc2_trunk_pack_tmpl64_slab", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    raw = jax.ffi.ffi_call(
        tname, jax.ShapeDtypeStruct((slab_bytes + _slab_pad_bytes(args),), jnp.uint8), vmap_method="sequential"
    )(*args, num_blocks=np.int32(nb))
    _record_slab_meta(raw, 0, stage_kind="tmpl", arch_id=aid, num_blocks=nb)
    return _NativeTrunkSlab(raw, is_full_evo=False, stage_kind="tmpl", arch_id=aid, num_blocks=nb, _token=_SLAB_PROVENANCE_TOKEN)


def pack_model_extra_msa_slab(
    model_parameters: Mapping[str, Any],
    *,
    num_blocks: int = 4,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
) -> jax.Array:
    """Pack AF2 ExtraMsaStack (4 blocks, pair + opm.output_b) into canonical 4-block uint8 slab."""
    nb = int(num_blocks)
    if nb < 1 or nb > 4:
        raise ValueError(f"extra_msa num_blocks={nb} out of range [1, 4]")
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    slab_bytes = int(lib.tc2_trunk_weight_slab_bytes(aid, nb))

    def _get(rel: str):
        return model_parameters.get(f"{_EXTRA_SCOPE}/{rel}")

    def _tm(name: str) -> list[jax.Array]:
        p_proj = _get(f"{name}/projection")
        if p_proj is not None:
            ln_i, ln_o, gate = _get(f"{name}/left_norm_input"), _get(f"{name}/center_norm"), _get(f"{name}/gate")
            wp = jnp.swapaxes(jnp.asarray(p_proj["weights"], jnp.bfloat16), -1, -2)
            bp = jnp.asarray(p_proj["bias"], jnp.bfloat16)
            wg = jnp.swapaxes(jnp.asarray(gate["weights"], jnp.bfloat16), -1, -2)
            bg = jnp.asarray(gate["bias"], jnp.bfloat16)
        else:
            ln_i, ln_o = _get(f"{name}/layer_norm_input"), _get(f"{name}/center_layer_norm")
            lp, rp = _get(f"{name}/left_projection"), _get(f"{name}/right_projection")
            lg, rg = _get(f"{name}/left_gate"), _get(f"{name}/right_gate")
            wp = jnp.swapaxes(jnp.concatenate([lp["weights"], rp["weights"]], axis=-1).astype(jnp.bfloat16), -1, -2)
            bp = jnp.concatenate([lp["bias"], rp["bias"]], axis=-1).astype(jnp.bfloat16)
            wg = jnp.swapaxes(jnp.concatenate([lg["weights"], rg["weights"]], axis=-1).astype(jnp.bfloat16), -1, -2)
            bg = jnp.concatenate([lg["bias"], rg["bias"]], axis=-1).astype(jnp.bfloat16)
        op, gl = _get(f"{name}/output_projection"), _get(f"{name}/gating_linear")
        return [
            wp, bp, wg, bg,
            jnp.swapaxes(jnp.asarray(op["weights"], jnp.bfloat16), -1, -2), jnp.asarray(op["bias"], jnp.bfloat16),
            jnp.swapaxes(jnp.asarray(gl["weights"], jnp.bfloat16), -1, -2), jnp.asarray(gl["bias"], jnp.bfloat16),
            jnp.asarray(ln_i["scale"], jnp.float32), jnp.asarray(ln_i["offset"], jnp.float32),
            jnp.asarray(ln_o["scale"], jnp.float32), jnp.asarray(ln_o["offset"], jnp.float32),
        ]

    def _ta(name: str) -> list[jax.Array]:
        attn, qn, root = _get(f"{name}/attention"), _get(f"{name}/query_norm"), _get(name)
        return [
            jnp.swapaxes(jnp.asarray(attn["query_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(attn["key_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(attn["value_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(attn["gating_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.swapaxes(jnp.asarray(root["feat_2d_weights"], jnp.bfloat16), -1, -2),
            jnp.asarray(attn["gating_b"], jnp.bfloat16).reshape((nb, 128)),
            jnp.swapaxes(jnp.asarray(attn["output_w"], jnp.bfloat16).reshape((nb, 128, 128)), -1, -2),
            jnp.asarray(attn["output_b"], jnp.bfloat16),
            jnp.asarray(qn["scale"], jnp.float32), jnp.asarray(qn["offset"], jnp.float32),
        ]

    pt_ln = _get("pair_transition/input_layer_norm")
    pt_t1 = _get("pair_transition/transition1")
    pt_t2 = _get("pair_transition/transition2")
    opm_ob = jnp.asarray(_get("outer_product_mean")["output_b"], jnp.float32)
    dummy_bf16 = jnp.zeros((256 * 1024,), dtype=jnp.bfloat16)
    dummy_f32 = jnp.zeros((1024,), dtype=jnp.float32)
    args = [
        *_tm("triangle_multiplication_outgoing"),
        *_tm("triangle_multiplication_incoming"),
        *_ta("triangle_attention_starting_node"),
        *_ta("triangle_attention_ending_node"),
        jnp.asarray(pt_ln["scale"], jnp.float32), jnp.asarray(pt_ln["offset"], jnp.float32),
        jnp.asarray(pt_t1["weights"], jnp.bfloat16), jnp.asarray(pt_t1["bias"], jnp.float32),
        jnp.asarray(pt_t2["weights"], jnp.bfloat16), jnp.asarray(pt_t2["bias"], jnp.float32),
        opm_ob, dummy_bf16, dummy_f32,
    ]
    tname = _target_name("tc2_trunk_pack_extra_msa_slab", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    raw = jax.ffi.ffi_call(
        tname, jax.ShapeDtypeStruct((slab_bytes + _slab_pad_bytes(args),), jnp.uint8), vmap_method="sequential"
    )(*args, arch_id=np.int32(aid), num_blocks=np.int32(nb))
    _record_slab_meta(raw, 0, stage_kind="extra", arch_id=aid, num_blocks=nb)
    actual_dev = _validate_concrete_slab_device(raw, dev_ord)
    _register_ext_tape_owner(raw, arch_tag, actual_dev, _EXT_TAPE_SLOT_EXTRA)
    return _NativeTrunkSlab(
        raw,
        is_full_evo=False,
        stage_kind="extra",
        arch_id=aid,
        num_blocks=nb,
        ext_owner=(str(arch_tag), int(actual_dev), _EXT_TAPE_SLOT_EXTRA),
        _token=_SLAB_PROVENANCE_TOKEN,
    )


def pack_model_sm_slab(
    model_parameters: Mapping[str, Any],
    *,
    model_family: str = "multimer",
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
) -> jax.Array:
    """Pack AF2 StructureModule FP32 weights into packed QKV uint8 slab (multimer or monomer)."""
    if model_family not in ("multimer", "monomer"):
        raise ValueError(f"Unsupported model_family={model_family!r}")
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    sz = _query_sm_sizes(lib, 64, 8, save_for_bwd=False)
    sm = _SM_SCOPE
    fi = f"{sm}/fold_iteration"
    ipa = f"{fi}/invariant_point_attention"
    sc = f"{fi}/rigid_sidechain"

    def _p(scope: str, key: str) -> jax.Array:
        return jnp.asarray(model_parameters[scope][key], jnp.float32)

    if model_family == "multimer":
        q_sc_w = _p(f"{ipa}/q_scalar_projection", "weights")
        k_sc_w = _p(f"{ipa}/k_scalar_projection", "weights")
        v_sc_w = _p(f"{ipa}/v_scalar_projection", "weights")
        q_sc_b = jnp.zeros((192,), jnp.float32)
        k_sc_b = jnp.zeros((192,), jnp.float32)
        v_sc_b = jnp.zeros((192,), jnp.float32)
        q_pt_w = _p(f"{ipa}/q_point_projection/point_projection", "weights")
        q_pt_b = _p(f"{ipa}/q_point_projection/point_projection", "bias")
        k_pt_w = _p(f"{ipa}/k_point_projection/point_projection", "weights")
        k_pt_b = _p(f"{ipa}/k_point_projection/point_projection", "bias")
        v_pt_w = _p(f"{ipa}/v_point_projection/point_projection", "weights")
        v_pt_b = _p(f"{ipa}/v_point_projection/point_projection", "bias")
        quat_w = _p(f"{fi}/quat_rigid/rigid", "weights")
        quat_b = _p(f"{fi}/quat_rigid/rigid", "bias")
        has_scalar_bias = np.int32(0)
    else:
        # Monomer folding.py: q_scalar / kv_scalar carry biases; points packed [3, H, P] -> [H, 3, P].
        q_sc_d = model_parameters[f"{ipa}/q_scalar"]
        kv_sc_d = model_parameters[f"{ipa}/kv_scalar"]
        q_sc_w = jnp.asarray(q_sc_d["weights"], jnp.float32).reshape((384, 12, 16))
        kv_sc_w = jnp.asarray(kv_sc_d["weights"], jnp.float32).reshape((384, 12, 32))
        k_sc_w = kv_sc_w[:, :, :16]
        v_sc_w = kv_sc_w[:, :, 16:]
        q_sc_b = jnp.asarray(q_sc_d["bias"], jnp.float32).reshape((192,)) if "bias" in q_sc_d else jnp.zeros((192,), jnp.float32)
        if "bias" in kv_sc_d:
            kv_sc_b = jnp.asarray(kv_sc_d["bias"], jnp.float32).reshape((12, 32))
            k_sc_b = kv_sc_b[:, :16].reshape((192,))
            v_sc_b = kv_sc_b[:, 16:].reshape((192,))
        else:
            k_sc_b = jnp.zeros((192,), jnp.float32)
            v_sc_b = jnp.zeros((192,), jnp.float32)
        q_pt_d = model_parameters[f"{ipa}/q_point_local"]
        kv_pt_d = model_parameters[f"{ipa}/kv_point_local"]
        q_pt_w = jnp.asarray(q_pt_d["weights"], jnp.float32).reshape((384, 3, 12, 4)).transpose((0, 2, 1, 3)).reshape((384, 12, 12))
        q_pt_b = jnp.asarray(q_pt_d["bias"], jnp.float32).reshape((3, 12, 4)).transpose((1, 0, 2)).reshape((12, 12))
        kv_pt_w = jnp.asarray(kv_pt_d["weights"], jnp.float32).reshape((384, 3, 12, 12))
        kv_pt_b = jnp.asarray(kv_pt_d["bias"], jnp.float32).reshape((3, 12, 12))
        k_pt_w = kv_pt_w[:, :, :, :4].transpose((0, 2, 1, 3)).reshape((384, 12, 12))
        k_pt_b = kv_pt_b[:, :, :4].transpose((1, 0, 2)).reshape((12, 12))
        v_pt_w = kv_pt_w[:, :, :, 4:].transpose((0, 2, 1, 3)).reshape((384, 12, 24))
        v_pt_b = kv_pt_b[:, :, 4:].transpose((1, 0, 2)).reshape((12, 24))
        quat_w = _p(f"{fi}/affine_update", "weights")
        quat_b = _p(f"{fi}/affine_update", "bias")
        has_scalar_bias = np.int32(1)

    args = [
        _p(f"{sm}/single_layer_norm", "scale"), _p(f"{sm}/single_layer_norm", "offset"),
        _p(f"{sm}/initial_projection", "weights"), _p(f"{sm}/initial_projection", "bias"),
        _p(f"{sm}/pair_layer_norm", "scale"), _p(f"{sm}/pair_layer_norm", "offset"),
        _p(f"{ipa}/attention_2d", "weights"), _p(f"{ipa}/attention_2d", "bias"),
        _p(ipa, "trainable_point_weights"),
        q_sc_w, k_sc_w, v_sc_w,
        q_pt_w, q_pt_b, k_pt_w, k_pt_b, v_pt_w, v_pt_b,
        _p(f"{ipa}/output_projection", "weights"), _p(f"{ipa}/output_projection", "bias"),
        _p(f"{fi}/attention_layer_norm", "scale"), _p(f"{fi}/attention_layer_norm", "offset"),
        _p(f"{fi}/transition", "weights"), _p(f"{fi}/transition", "bias"),
        _p(f"{fi}/transition_1", "weights"), _p(f"{fi}/transition_1", "bias"),
        _p(f"{fi}/transition_2", "weights"), _p(f"{fi}/transition_2", "bias"),
        _p(f"{fi}/transition_layer_norm", "scale"), _p(f"{fi}/transition_layer_norm", "offset"),
        quat_w, quat_b,
        _p(f"{sc}/input_projection", "weights"), _p(f"{sc}/input_projection", "bias"),
        _p(f"{sc}/input_projection_1", "weights"), _p(f"{sc}/input_projection_1", "bias"),
        _p(f"{sc}/resblock1", "weights"), _p(f"{sc}/resblock1", "bias"),
        _p(f"{sc}/resblock2", "weights"), _p(f"{sc}/resblock2", "bias"),
        _p(f"{sc}/resblock1_1", "weights"), _p(f"{sc}/resblock1_1", "bias"),
        _p(f"{sc}/resblock2_1", "weights"), _p(f"{sc}/resblock2_1", "bias"),
        _p(f"{sc}/unnormalized_angles", "weights"), _p(f"{sc}/unnormalized_angles", "bias"),
        q_sc_b, k_sc_b, v_sc_b,
    ]
    aid = trunk_build.ARCH_IDS[arch_tag]
    tname = _target_name("tc2_trunk_pack_sm_slab", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    raw = jax.ffi.ffi_call(
        tname, jax.ShapeDtypeStruct((int(sz.weight_slab_bytes) + _slab_pad_bytes(args),), jnp.uint8), vmap_method="sequential"
    )(*args, has_scalar_bias=has_scalar_bias)
    _record_slab_meta(raw, 0, stage_kind="sm", arch_id=aid, num_blocks=8)
    return _NativeTrunkSlab(raw, is_full_evo=False, stage_kind="sm", arch_id=aid, num_blocks=8, _token=_SLAB_PROVENANCE_TOKEN)


def trunk_tmpl64_stack(
    tmpl_in: jax.Array,
    seq_mask_u8: jax.Array,
    slab: jax.Array,
    *,
    pair_mask_2d_u8: jax.Array | None = None,
    num_blocks: int = 2,
    full_save: bool | None = None,
    keep_tmpl_u8: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    ta_first: bool = False,
    has_tail: bool = True,
    eps: float = 1e-5,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
) -> jax.Array:
    """Custom-VJP wrapper for C=64 TemplatePairStack (multimer tail or monomer raw [NT,L,L,64])."""
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    nt, l_orig = int(tmpl_in.shape[0]), int(tmpl_in.shape[1])
    nb = int(num_blocks)
    raw_slab = _unwrap_stage_slab_provenance(slab, "tmpl", expected_arch_id=aid, expected_num_blocks=nb)
    has_pm2d = pair_mask_2d_u8 is not None
    kt_raw = jnp.asarray(keep_tmpl_u8, jnp.uint8) if (use_dropout and keep_tmpl_u8 is not None) else jnp.ones((nt, nb, 4, l_orig, 64), jnp.uint8)
    l_dim, padded = _maybe_pad_to_16(
        l_dim=l_orig,
        arch_id=aid,
        tmpl_in=jnp.asarray(tmpl_in, jnp.bfloat16),
        seq_mask_u8=jnp.asarray(seq_mask_u8, jnp.uint8),
        pair_mask_2d_u8=(jnp.asarray(pair_mask_2d_u8, jnp.uint8) if has_pm2d else None),
        keep_tmpl_u8=kt_raw,
    )
    t_pad = padded["tmpl_in"]
    sm_pad = padded["seq_mask_u8"]
    pm2d = padded["pair_mask_2d_u8"] if has_pm2d else jnp.zeros((1, 1), jnp.uint8)
    kt = padded["keep_tmpl_u8"]
    pkr = jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,)) if (use_dropout and pair_kr_f32 is not None) else jnp.asarray([1.0], jnp.float32)

    fsave = _resolve_tmpl_full_save(lib, l_dim, nt, nb) if full_save is None else bool(full_save)
    lay_s = _query_tmpl64_layout(lib, l_dim, nt, nb, full_save=fsave, has_tail=has_tail)
    lay0 = _query_tmpl64_layout(lib, l_dim, nt, nb, full_save=False, has_tail=has_tail)

    fwd_name = _target_name("tc2_trunk_tmpl64_fwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    nosave_name = _target_name("tc2_trunk_tmpl64_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    bwd_name = _target_name("tc2_trunk_tmpl64_bwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    attrs = dict(
        num_blocks=np.int32(nb),
        use_dropout=np.int32(1 if use_dropout else 0),
        full_save=np.int32(1 if fsave else 0),
        has_pair_mask_2d=np.int32(1 if has_pm2d else 0),
        ta_first=np.int32(1 if ta_first else 0),
        has_tail=np.int32(1 if has_tail else 0),
        eps_tm_in=np.float32(eps), eps_tm_out=np.float32(eps),
        eps_ta=np.float32(eps), eps_pt=np.float32(eps), eps_out_ln=np.float32(eps),
    )

    out_shape = (l_dim, l_dim, 128) if has_tail else (nt, l_dim, l_dim, 64)
    _tmpl_in_layouts = ((0, 1, 2, 3), (0,), (0, 1), (0,), (0, 1, 2, 3, 4), (0,))
    _tmpl_out_layout = (0, 1, 2) if has_tail else (0, 1, 2, 3)
    _tmpl_bwd_in_layouts = (_tmpl_out_layout, (0,), (0, 1), (0,), (0,), (0, 1, 2, 3, 4), (0,))

    @jax.custom_vjp
    def _tmpl(t_in, sm, pm, sl, kt_, pkr_):
        return jax.ffi.ffi_call(
            nosave_name,
            (
                jax.ShapeDtypeStruct(out_shape, jnp.bfloat16),
                jax.ShapeDtypeStruct((max(256, int(lay0.peak_scratch_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            input_layouts=_tmpl_in_layouts,
            output_layouts=(_tmpl_out_layout, (0,), (0,)),
            vmap_method="sequential",
        )(t_in, sm, pm, sl, kt_, pkr_, **{**attrs, "full_save": np.int32(0)})[0]

    def _tmpl_fwd(t_in, sm, pm, sl, kt_, pkr_):
        out, tape, _sc, _ws = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct(out_shape, jnp.bfloat16),
                jax.ShapeDtypeStruct((max(256, int(lay_s.total_tape_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((max(256, int(lay_s.peak_scratch_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            input_layouts=_tmpl_in_layouts,
            output_layouts=(_tmpl_out_layout, (0,), (0,), (0,)),
            vmap_method="sequential",
        )(t_in, sm, pm, sl, kt_, pkr_, **attrs)
        return out, (sm, pm, sl, tape, kt_, pkr_)

    def _tmpl_bwd(res, dout):
        sm, pm, sl, tape, kt_, pkr_ = res
        din, _sc, _ws = jax.ffi.ffi_call(
            bwd_name,
            (
                jax.ShapeDtypeStruct((nt, l_dim, l_dim, 64), jnp.bfloat16),
                jax.ShapeDtypeStruct((max(256, int(lay_s.peak_scratch_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            input_layouts=_tmpl_bwd_in_layouts,
            output_layouts=((0, 1, 2, 3), (0,), (0,)),
            vmap_method="sequential",
        )(jnp.asarray(dout, jnp.bfloat16), sm, pm, sl, tape, kt_, pkr_, num_templates=np.int32(nt), **attrs)
        return (din, None, None, None, None, None)

    _tmpl.defvjp(_tmpl_fwd, _tmpl_bwd)
    out = _tmpl(t_pad, sm_pad, pm2d, raw_slab, kt, pkr)
    if l_dim != l_orig:
        return out[:l_orig, :l_orig, :] if has_tail else out[:, :l_orig, :l_orig, :]
    return out


def trunk_extra_msa_stack(
    z_in: jax.Array,
    seq_mask_u8: jax.Array,
    extra_msa_mask_u8: jax.Array,
    slab: jax.Array,
    *,
    num_blocks: int = 4,
    preset: int | None = None,
    keep_extra_pair_u8: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    use_bf16_opm_denom: bool = True,
    opm_first: bool = True,
    eps: float = 1e-5,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
    workers_per_gpu: int = 1,
) -> jax.Array:
    """Custom-VJP wrapper for 4-block empty-Extra-MSA stack (preserves dev_err_flag fwd->bwd)."""
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    l_orig = int(z_in.shape[0])
    nb = int(num_blocks)
    eff_workers = max(1, int(workers_per_gpu))
    raw_slab = _unwrap_stage_slab_provenance(slab, "extra", expected_arch_id=aid, expected_num_blocks=nb)
    kp_raw = jnp.asarray(keep_extra_pair_u8, jnp.uint8) if (use_dropout and keep_extra_pair_u8 is not None) else jnp.ones((nb, 4, l_orig, 128), jnp.uint8)
    l_dim, padded = _maybe_pad_to_16(
        l_dim=l_orig,
        arch_id=aid,
        z_in=jnp.asarray(z_in, jnp.bfloat16),
        seq_mask_u8=jnp.asarray(seq_mask_u8, jnp.uint8),
        msa_mask_u8=jnp.asarray(extra_msa_mask_u8, jnp.uint8),
        keep_pair_u8=kp_raw,
    )
    z_pad = padded["z_in"]
    sm_pad = padded["seq_mask_u8"]
    emm_pad = padded["msa_mask_u8"]
    kp = padded["keep_pair_u8"]
    eff_preset = (
        _resolve_extra_msa_preset(
            lib, aid, l_dim, nb, opm_first=bool(opm_first), workers_per_gpu=eff_workers
        )
        if preset is None else int(preset)
    )
    tape_b, sc_b = _query_extra_msa_sizes(lib, aid, l_dim, nb, eff_preset, opm_first=bool(opm_first))
    _, sc0_b = _query_extra_msa_sizes(lib, aid, l_dim, nb, trunk_build.TC2_TAPE_TIER_0_NONE, opm_first=bool(opm_first))
    pkr = jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,)) if (use_dropout and pair_kr_f32 is not None) else jnp.asarray([1.0], jnp.float32)

    fwd_name = _target_name("tc2_trunk_extra_msa_fwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    fwd_ext_name = _target_name("tc2_trunk_extra_msa_fwd_ext", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    nosave_name = _target_name("tc2_trunk_extra_msa_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    bwd_name = _target_name("tc2_trunk_extra_msa_bwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    bwd_ext_name = _target_name("tc2_trunk_extra_msa_bwd_ext", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    attrs = dict(
        arch_id=np.int32(aid),
        num_blocks=np.int32(nb),
        preset=np.int32(eff_preset),
        use_dropout=np.int32(1 if use_dropout else 0),
        use_bf16_opm_denom=np.int32(1 if use_bf16_opm_denom else 0),
        opm_first=np.int32(1 if opm_first else 0),
        eps_tm_in=np.float32(eps), eps_tm_out=np.float32(eps),
        eps_ta=np.float32(eps), eps_pt=np.float32(eps),
    )
    extra_ext_eligible = (
        _external_tape_extra_enabled()
        and jax.default_backend() == "gpu"
        and max(1, int(_MULTI_STATE_COUNT.get())) == 1
        and eff_workers == 1
        and eff_preset != trunk_build.TC2_TAPE_TIER_0_NONE
        and int(tape_b) >= _EXT_TAPE_EXTRA_MIN_BYTES
        and hasattr(lib, "tc2_trunk_ext_tape_reserve")
        and _slab_ext_owner_matches_device(slab, raw_slab, arch_tag, dev_ord, _EXT_TAPE_SLOT_EXTRA)
    )
    extra_ext_state: list[tuple[bool, dict[str, Any], Any | None]] = []

    @jax.custom_vjp
    def _extra(z, sm, emm, sl, kp_, pkr_):
        return jax.ffi.ffi_call(
            nosave_name,
            (
                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((1,), jnp.uint32),
                jax.ShapeDtypeStruct((max(256, sc0_b) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(z, sm, emm, sl, kp_, pkr_, **{**attrs, "preset": np.int32(trunk_build.TC2_TAPE_TIER_0_NONE)})[0]

    def _extra_fwd(z, sm, emm, sl, kp_, pkr_):
        if extra_ext_eligible:
            with _ext_mps_lock(dev_ord):
                bud = _external_physical_budget(lib, dev_ord)
                if bud is not None:
                    phys_total, phys_free, mapped_main, mapped_extra = bud
                    main_is_vmm, extra_is_vmm = _ext_slot_vmm_flags(lib, dev_ord)
                    extra_fits = int(tape_b) <= int(mapped_extra)
                    if not extra_fits:
                        safety = (
                            max(int(1.5 * (1 << 30)), int(phys_total * 0.03))
                            if (mapped_main > 0 or mapped_extra > 0)
                            else max(int(2.5 * (1 << 30)), int(phys_total * 0.04))
                        )
                        extra_fits = _ext_incremental_bytes_fit(
                            phys_free=phys_free, mapped_main=mapped_main, mapped_extra=mapped_extra,
                            req_main=0, req_extra=int(tape_b), non_tape_overhead=int(sc_b) + safety,
                            main_is_vmm=main_is_vmm, extra_is_vmm=extra_is_vmm,
                        )
                    if extra_fits:
                        trace_key = _claim_ext_slot_for_trace(z, dev_ord, _EXT_TAPE_SLOT_EXTRA)
                        if trace_key is not None:
                            try:
                                slot_info = reserve_external_tape_slot(
                                    _EXT_TAPE_SLOT_EXTRA,
                                    int(tape_b),
                                    (
                                        0x45585452414D5341
                                        ^ (int(aid) << 24)
                                        ^ (int(l_dim) << 8)
                                        ^ (int(bool(opm_first)) << 7)
                                        ^ int(eff_preset)
                                    ),
                                    lib=lib, arch_tag=arch_tag, dev_ord=dev_ord,
                                )
                                if cmdbuf and not bool(slot_info["used_vmm"]):
                                    raise RuntimeError("non-VMM external extra tape rejected for cmdbuf capture")
                                ep_lo, ep_hi = _split_epoch_i32(slot_info["epoch"])
                                ext_attrs = {
                                    **attrs,
                                    "ext_slot": np.int32(_EXT_TAPE_SLOT_EXTRA),
                                    "ext_epoch_lo": ep_lo,
                                    "ext_epoch_hi": ep_hi,
                                }
                                zo, err_flag, tok, _sc, _ws = jax.ffi.ffi_call(
                                    fwd_ext_name,
                                    (
                                        jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                                        jax.ShapeDtypeStruct((1,), jnp.uint32),
                                        jax.ShapeDtypeStruct((1,), jnp.uint64),
                                        jax.ShapeDtypeStruct((max(256, sc_b) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                                        jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                                    ),
                                    vmap_method="sequential",
                                )(z, sm, emm, sl, kp_, pkr_, **ext_attrs)
                                extra_ext_state.append((True, ext_attrs, trace_key))
                                return zo, (sm, emm, sl, tok, err_flag, kp_, pkr_)
                            except RuntimeError:
                                _release_ext_slot_for_trace(trace_key, dev_ord, _EXT_TAPE_SLOT_EXTRA)
                            except Exception:
                                _release_ext_slot_for_trace(trace_key, dev_ord, _EXT_TAPE_SLOT_EXTRA)
                                raise
        extra_ext_state.append((False, attrs, None))
        zo, err_flag, tape, _sc, _ws = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((1,), jnp.uint32),
                jax.ShapeDtypeStruct((max(256, tape_b) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((max(256, sc_b) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(z, sm, emm, sl, kp_, pkr_, **attrs)
        return zo, (sm, emm, sl, tape, err_flag, kp_, pkr_)

    def _extra_bwd(res, dz_out):
        sm, emm, sl, tape_or_tok, err_flag, kp_, pkr_ = res
        if not extra_ext_state:
            raise RuntimeError("EXTRA_MSA backward traced without matching forward state")
        use_ext, bwd_attrs, trace_key = extra_ext_state[-1]
        if use_ext:
            try:
                dz_in, _err_out, _sc, _ws = jax.ffi.ffi_call(
                    bwd_ext_name,
                    (
                        jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1,), jnp.uint32),
                        jax.ShapeDtypeStruct((max(256, sc_b) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                        jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                    ),
                    vmap_method="sequential",
                )(jnp.asarray(dz_out, jnp.bfloat16), sm, emm, sl, tape_or_tok, err_flag, kp_, pkr_, **bwd_attrs)
            finally:
                _release_ext_slot_for_trace(trace_key, dev_ord, _EXT_TAPE_SLOT_EXTRA)
        else:
            dz_in, _err_out, _sc, _ws = jax.ffi.ffi_call(
                bwd_name,
                (
                    jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1,), jnp.uint32),
                    jax.ShapeDtypeStruct((max(256, sc_b) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                    jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                ),
                vmap_method="sequential",
            )(jnp.asarray(dz_out, jnp.bfloat16), sm, emm, sl, tape_or_tok, err_flag, kp_, pkr_, **bwd_attrs)
        return (dz_in, None, None, None, None, None)

    _extra.defvjp(_extra_fwd, _extra_bwd)
    z_out = _extra(z_pad, sm_pad, emm_pad, raw_slab, kp, pkr)
    return z_out[:l_orig, :l_orig, :] if l_dim != l_orig else z_out


def trunk_structure_module(
    single_in: jax.Array,
    pair_in: jax.Array,
    aatype_i32: jax.Array,
    seq_mask_u8: jax.Array,
    slab: jax.Array,
    *,
    num_layers: int = 8,
    init_rigid_in: jax.Array | None = None,
    keep_sm_u8: jax.Array | None = None,
    sm_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    stop_rot_gradient: bool = False,
    rec0_bb_only: bool = False,
    use_tf32_gemm: bool | None = None,
    has_scalar_bias: bool = False,
    eps: float = 1e-5,
    position_scale: float = 20.0,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Custom-VJP wrapper for 8-iter native FP32 StructureModule + packed IPA."""
    if init_rigid_in is not None:
        raise NotImplementedError(
            "trunk_structure_module does not propagate gradients through init_rigid_in; "
            "omit init_rigid_in or use JAX StructureModule."
        )
    lib, arch_tag, dev_ord = ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    l_dim = int(single_in.shape[0])
    nl = int(num_layers)
    raw_slab = _unwrap_stage_slab_provenance(slab, "sm", expected_arch_id=aid)
    tf32 = native_sm_tf32_enabled() if use_tf32_gemm is None else bool(use_tf32_gemm)
    sz_s = _query_sm_sizes(lib, l_dim, nl, save_for_bwd=True, use_tf32_gemm=tf32)
    sz0 = _query_sm_sizes(lib, l_dim, nl, save_for_bwd=False, use_tf32_gemm=tf32)
    ir = jnp.zeros((1, 3, 4), jnp.float32)
    ksm = jnp.asarray(keep_sm_u8, jnp.uint8) if (use_dropout and keep_sm_u8 is not None) else jnp.ones((nl, 2, l_dim, 384), jnp.uint8)
    skr = jnp.asarray(sm_kr_f32, jnp.float32).reshape((1,)) if (use_dropout and sm_kr_f32 is not None) else jnp.asarray([1.0], jnp.float32)

    fwd_name = _target_name("tc2_trunk_sm_fwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    nosave_name = _target_name("tc2_trunk_sm_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    bwd_name = _target_name("tc2_trunk_sm_bwd", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
    attrs = dict(
        num_layers=np.int32(nl),
        use_dropout=np.int32(1 if use_dropout else 0),
        stop_rot_gradient=np.int32(1 if stop_rot_gradient else 0),
        rec0_bb_only=np.int32(1 if rec0_bb_only else 0),
        has_init_rigid=np.int32(0),
        use_tf32_gemm=np.int32(1 if tf32 else 0),
        has_scalar_bias=np.int32(1 if has_scalar_bias else 0),
        eps=np.float32(eps),
        position_scale=np.float32(position_scale),
    )

    @jax.custom_vjp
    def _sm(s_in, p_in, aa, smask, ir_, sl, ksm_, skr_):
        res = jax.ffi.ffi_call(
            nosave_name,
            (
                jax.ShapeDtypeStruct((nl, l_dim, 3, 4), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 14, 3), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 37, 3), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 7, 2), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 384), jnp.float32),
                jax.ShapeDtypeStruct((max(256, int(sz0.scratch_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(s_in, p_in, aa, smask, ir_, sl, ksm_, skr_, **attrs)
        return res[:5]

    def _sm_fwd(s_in, p_in, aa, smask, ir_, sl, ksm_, skr_):
        res = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((nl, l_dim, 3, 4), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 14, 3), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 37, 3), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 7, 2), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, 384), jnp.float32),
                jax.ShapeDtypeStruct((max(256, int(sz_s.tape_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((max(256, int(sz_s.scratch_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(s_in, p_in, aa, smask, ir_, sl, ksm_, skr_, **attrs)
        return res[:5], (s_in, p_in, aa, smask, ir_, sl, res[5], ksm_, skr_)

    def _sm_bwd(res, g):
        s_in, p_in, aa, smask, ir_, sl, tape, ksm_, skr_ = res
        d_traj, d_a14, d_a37, d_ang, d_act = g
        ds, dp, _sc, _ws = jax.ffi.ffi_call(
            bwd_name,
            (
                jax.ShapeDtypeStruct((l_dim, 384), jnp.float32),
                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.float32),
                jax.ShapeDtypeStruct((max(256, int(sz_s.scratch_bytes)) + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
                jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES + _XLA_ALIGN_PAD_BYTES,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(
            s_in, p_in, aa, smask, ir_, sl, tape, ksm_, skr_,
            jnp.asarray(d_traj, jnp.float32), jnp.asarray(d_a14, jnp.float32),
            jnp.asarray(d_a37, jnp.float32), jnp.asarray(d_ang, jnp.float32),
            jnp.asarray(d_act, jnp.float32), **attrs,
        )
        return (ds, dp, None, None, None, None, None, None)

    _sm.defvjp(_sm_fwd, _sm_bwd)
    return _sm(
        jnp.asarray(single_in, jnp.float32), jnp.asarray(pair_in, jnp.float32),
        jnp.asarray(aatype_i32, jnp.int32), jnp.asarray(seq_mask_u8, jnp.uint8),
        ir, raw_slab, ksm, skr,
    )


def try_run_native_template_stack(
    acts_in: jax.Array,
    seq_mask: jax.Array,
    padding_mask_2d: jax.Array,
    *,
    template_config: Any,
    global_config: Any,
    safe_key: Any,
    use_dropout: Any,
    skip_all_dropout: bool,
    prepacked_slab: jax.Array | None = None,
    prepacked_keep_tmpl: jax.Array | None = None,
    prepacked_pair_kr: jax.Array | None = None,
    ta_first: bool = False,
    has_tail: bool = True,
    is_training: bool | None = None,
) -> jax.Array | None:
    """Opt-in TemplateEmbedding hook (C=64 TemplatePairStack + output_ln + mean/relu/linear)."""
    del is_training
    if prepacked_slab is None or not native_aux_enabled() or jax.default_backend() != "gpu":
        return None
    if bool(global_config.get("use_cueq", False)) or not _bf16_enabled_for_call(global_config):
        return None
    def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if hasattr(obj, "get"):
            return obj.get(key, default)
        return getattr(obj, key, default)
    tps = _cfg_get(template_config, "template_pair_stack", None)
    if tps is None and _cfg_get(template_config, "triangle_attention_ending_node", None) is not None:
        tps = template_config
    if tps is None:
        return None
    num_channels = _cfg_get(template_config, "num_channels", None)
    if num_channels is None:
        num_channels = _cfg_get(_cfg_get(tps, "triangle_attention_ending_node", None), "value_dim", None)
    num_blocks = int(tps.num_block)
    if (
        num_channels is None
        or int(num_channels) != 64
        or num_blocks < 1 or num_blocks > 2
        or int(tps.triangle_attention_starting_node.num_head) != 4
        or int(tps.triangle_attention_ending_node.num_head) != 4
        or int(tps.pair_transition.num_intermediate_factor) != 2
        or float(tps.triangle_multiplication_outgoing.dropout_rate) != prng_pack.RATE_PAIR
        or float(tps.triangle_multiplication_incoming.dropout_rate) != prng_pack.RATE_PAIR
        or float(tps.triangle_attention_starting_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(tps.triangle_attention_ending_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(tps.pair_transition.dropout_rate) != 0.0
        or not bool(_cfg_get(tps.triangle_multiplication_outgoing, "shared_dropout", True))
        or not bool(_cfg_get(tps.triangle_multiplication_incoming, "shared_dropout", True))
        or not bool(_cfg_get(tps.triangle_attention_starting_node, "shared_dropout", True))
        or not bool(_cfg_get(tps.triangle_attention_ending_node, "shared_dropout", True))
        or str(_cfg_get(tps.triangle_multiplication_outgoing, "orientation", "per_row")) != "per_row"
        or str(_cfg_get(tps.triangle_multiplication_incoming, "orientation", "per_row")) != "per_row"
        or str(_cfg_get(tps.triangle_attention_starting_node, "orientation", "per_row")) != "per_row"
        or str(_cfg_get(tps.triangle_attention_ending_node, "orientation", "per_column")) != "per_column"
    ):
        return None
    nt, l_dim = int(acts_in.shape[0]), int(acts_in.shape[1])
    if nt < 1 or l_dim <= 0 or l_dim > 2048 or int(acts_in.shape[2]) != l_dim or int(acts_in.shape[3]) != 64:
        return None
    cmdbuf = _afm_env.cmdbuf_enabled()
    if not skip_all_dropout and prepacked_keep_tmpl is not None:
        keep_tmpl = prepacked_keep_tmpl
        pkr_f32 = (
            prepacked_pair_kr
            if prepacked_pair_kr is not None
            else jnp.asarray(prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, use_dropout), jnp.bfloat16).astype(jnp.float32).reshape((1,))
        )
        use_drop = True
    elif not skip_all_dropout and safe_key is not None:
        pair_kr = prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, use_dropout)
        raw_k = safe_key.get()
        if ta_first:
            is_typed = prng_pack._is_typed_prng_key(raw_k)
            if (is_typed and raw_k.ndim == 0) or (not is_typed and raw_k.ndim == 1):
                if nt != 1:
                    return None
                mono_keys = raw_k[None, ...]
            elif int(raw_k.shape[0]) == nt:
                mono_keys = raw_k
            else:
                return None
            keep_tmpl = prng_pack.draw_tmpl_masks(
                raw_k,
                L=l_dim,
                num_templates=nt,
                num_tmpl_blocks=num_blocks,
                c_t=64,
                pair_kr=pair_kr,
                multimer_mode=False,
                monomer_tmpl_keys=mono_keys,
                cmdbuf=cmdbuf,
            )
        else:
            keep_tmpl = prng_pack.draw_tmpl_masks(
                raw_k,
                L=l_dim,
                num_templates=nt,
                num_tmpl_blocks=num_blocks,
                c_t=64,
                pair_kr=pair_kr,
                multimer_mode=True,
                cmdbuf=cmdbuf,
            )
        pkr_f32 = jnp.asarray(pair_kr, jnp.bfloat16).astype(jnp.float32).reshape((1,))
        use_drop = True
    else:
        keep_tmpl, pkr_f32, use_drop = None, None, False
    return trunk_tmpl64_stack(
        acts_in,
        (seq_mask > 0.5).astype(jnp.uint8),
        prepacked_slab,
        pair_mask_2d_u8=((padding_mask_2d > 0.5).astype(jnp.uint8) if padding_mask_2d is not None else None),
        num_blocks=num_blocks,
        keep_tmpl_u8=keep_tmpl,
        pair_kr_f32=pkr_f32,
        use_dropout=use_drop,
        ta_first=ta_first,
        has_tail=has_tail,
        cmdbuf=cmdbuf,
    )


def try_run_native_extra_msa_stack(
    pair_in: jax.Array,
    seq_mask: jax.Array,
    extra_msa_mask: jax.Array,
    *,
    evoformer_config: Any,
    global_config: Any,
    num_blocks: int,
    safe_subkey: Any,
    use_dropout: Any,
    skip_all_dropout: bool,
    prepacked_slab: jax.Array | None = None,
    extra_mask_proven_empty: bool = False,
    prepacked_keep_extra_pair: jax.Array | None = None,
    prepacked_pair_kr: jax.Array | None = None,
) -> tuple[jax.Array, Any] | None:
    """Opt-in empty-Extra-MSA hook; returns (z_out, carried_safe_key) or None on fallback."""
    if prepacked_slab is None or not native_aux_enabled() or jax.default_backend() != "gpu":
        return None
    if bool(global_config.get("use_cueq", False)) or not _bf16_enabled_for_call(global_config):
        return None
    nb = int(num_blocks)
    l_dim = int(pair_in.shape[0])
    opm_first = bool(evoformer_config.outer_product_mean.first)
    if (
        nb < 1 or nb > 4
        or l_dim <= 0 or l_dim > 2048
        or int(pair_in.shape[1]) != l_dim or int(pair_in.shape[2]) != 128
        or getattr(extra_msa_mask, "ndim", 0) != 2 or int(extra_msa_mask.shape[1]) != l_dim
        or float(evoformer_config.triangle_multiplication_outgoing.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.triangle_multiplication_incoming.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.triangle_attention_starting_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.triangle_attention_ending_node.dropout_rate) != prng_pack.RATE_PAIR
        or float(evoformer_config.pair_transition.dropout_rate) != 0.0
        or int(evoformer_config.pair_transition.num_intermediate_factor) != 4
    ):
        return None
    # Emptiness is proved strictly by: (a) zero-row (0, L), (b) concrete all-zero (N, L),
    # or (c) explicit host proof flag extra_mask_proven_empty (never private global_config key).
    n_extra_rows = int(extra_msa_mask.shape[0])
    if n_extra_rows == 0:
        em_u8 = jnp.zeros((1, l_dim), dtype=jnp.uint8)
    else:
        if not _is_jax_tracer(extra_msa_mask):
            if bool(np.any(np.asarray(extra_msa_mask) != 0)):
                return None
        elif not bool(extra_mask_proven_empty):
            return None
        em_u8 = (extra_msa_mask[:1] != 0).astype(jnp.uint8)
    cmdbuf = _afm_env.cmdbuf_enabled()
    carried_safe_key = None
    if not skip_all_dropout and prepacked_keep_extra_pair is not None:
        if safe_subkey is not None:
            from ariax_formers.jax import prng_compat as prng
            k = safe_subkey.get()
            for _ in range(nb):
                k = jax.random.split(k, 2)[0]
            carried_safe_key = prng.wrap_like_safekey(safe_subkey, k)
        keep_extra = prepacked_keep_extra_pair
        pkr_f32 = (
            prepacked_pair_kr
            if prepacked_pair_kr is not None
            else jnp.asarray(prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, use_dropout), jnp.bfloat16).astype(jnp.float32).reshape((1,))
        )
        use_drop = True
    elif not skip_all_dropout and safe_subkey is not None:
        from ariax_formers.jax import prng_compat as prng
        pair_kr = prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, use_dropout)
        extra_carry, _, keep_extra = prng_pack.draw_evo_masks(
            safe_subkey.get(),
            L=l_dim,
            num_blocks=nb,
            c_m=64,
            c_z=128,
            opm_first=opm_first,
            msa_kr=pair_kr,
            pair_kr=pair_kr,
            write_msa=False,
            write_pair=True,
            cmdbuf=cmdbuf,
        )
        carried_safe_key = prng.wrap_like_safekey(safe_subkey, extra_carry)
        pkr_f32 = jnp.asarray(pair_kr, jnp.bfloat16).astype(jnp.float32).reshape((1,))
        use_drop = True
    else:
        keep_extra, pkr_f32, use_drop = None, None, False
    z_out = trunk_extra_msa_stack(
        pair_in,
        (seq_mask > 0.5).astype(jnp.uint8),
        em_u8,
        prepacked_slab,
        num_blocks=nb,
        keep_extra_pair_u8=keep_extra,
        pair_kr_f32=pkr_f32,
        use_dropout=use_drop,
        use_bf16_opm_denom=True,
        opm_first=opm_first,
        cmdbuf=cmdbuf,
    )
    return z_out, carried_safe_key


def try_run_native_structure_module(
    single_in: jax.Array,
    pair_in: jax.Array,
    aatype: jax.Array,
    seq_mask: jax.Array,
    *,
    sm_config: Any,
    global_config: Any,
    safe_key: Any,
    use_dropout: Any,
    skip_all_dropout: bool,
    rec0_bb_only: bool,
    init_rigid_in: jax.Array | None = None,
    prepacked_slab: jax.Array | None = None,
    prepacked_keep_sm: jax.Array | None = None,
    prepacked_sm_kr: jax.Array | None = None,
    stop_rot_gradient: bool | None = None,
    model_family: str = "multimer",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None:
    """Opt-in StructureModule hook (8-iter FP32 + packed IPA + exact 16 SM dropouts)."""
    if prepacked_slab is None or not native_sm_enabled() or jax.default_backend() != "gpu":
        return None
    if bool(global_config.get("use_cueq", False)):
        return None
    if init_rigid_in is not None:
        # Reduced native SM path does not propagate gradients through initial_atom_pos/init_rigid_in.
        return None
    nl = int(sm_config.num_layer)
    l_dim = int(single_in.shape[0])
    if (
        nl < 1 or nl > 8
        or l_dim <= 0 or l_dim > 2048
        or int(single_in.shape[1]) != 384
        or int(pair_in.shape[0]) != l_dim or int(pair_in.shape[1]) != l_dim or int(pair_in.shape[2]) != 128
        or int(sm_config.num_channel) != 384
        or int(sm_config.num_head) != 12
        or int(sm_config.num_scalar_qk) != 16
        or int(sm_config.num_scalar_v) != 16
        or int(sm_config.num_point_qk) != 4
        or int(sm_config.num_point_v) != 8
        or int(sm_config.num_layer_in_transition) != 3
        or int(sm_config.sidechain.num_channel) != 128
        or int(sm_config.sidechain.num_residual_block) != 2
        or float(sm_config.dropout) != prng_pack.RATE_SM
    ):
        return None
    cmdbuf = _afm_env.cmdbuf_enabled()
    if not skip_all_dropout and prepacked_keep_sm is not None:
        keep_sm = prepacked_keep_sm
        sm_kr_f32 = (
            prepacked_sm_kr
            if prepacked_sm_kr is not None
            else jnp.asarray(prng_pack._weak_keep_rate(prng_pack.RATE_SM, use_dropout), jnp.float32).reshape((1,))
        )
        use_drop = True
    elif not skip_all_dropout and safe_key is not None:
        sm_kr = prng_pack._weak_keep_rate(prng_pack.RATE_SM, use_dropout)
        keep_sm = prng_pack.draw_sm_masks(
            safe_key.get(),
            L=l_dim,
            num_sm_layers=nl,
            c_s=384,
            sm_kr=sm_kr,
            cmdbuf=cmdbuf,
        )
        sm_kr_f32 = jnp.asarray(sm_kr, jnp.float32).reshape((1,))
        use_drop = True
    else:
        keep_sm, sm_kr_f32, use_drop = None, None, False
    if stop_rot_gradient is None:
        if hasattr(sm_config, "get"):
            eff_stop_rot = bool(sm_config.get("stop_rot_gradient", False))
        else:
            eff_stop_rot = bool(getattr(sm_config, "stop_rot_gradient", False))
    else:
        eff_stop_rot = bool(stop_rot_gradient)
    return trunk_structure_module(
        single_in,
        pair_in,
        aatype.astype(jnp.int32),
        (seq_mask > 0.5).astype(jnp.uint8),
        prepacked_slab,
        num_layers=nl,
        init_rigid_in=init_rigid_in,
        keep_sm_u8=keep_sm,
        sm_kr_f32=sm_kr_f32,
        use_dropout=use_drop,
        stop_rot_gradient=eff_stop_rot,
        rec0_bb_only=bool(rec0_bb_only),
        has_scalar_bias=(model_family == "monomer"),
        position_scale=float(sm_config.position_scale),
        cmdbuf=cmdbuf,
    )
