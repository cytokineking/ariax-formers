# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Apple Silicon Metal backend adapter for ``ariax-formers``.

Exposes ``MetalAf2Backend`` and ``get_metal_af2_backend()`` with zero eager
``jax`` or Metal device initialization at import time. All kernel dispatch,
capability probing, and device queries happen lazily on demand.
"""
from __future__ import annotations

import importlib.metadata
import os
import sys
import threading
from typing import Any, Callable, Mapping

from ariax_formers.core import contract as afm_contract
from . import _apple
from . import _metal_dispatch_policy as policy
from . import _metal_memory_policy as mem_policy

# M7/M8 capability bit constants mirrored here so describe_hardware() stays zero-JAX.
CAP_M7_TEMPLATE_STACK = 0x40000000
CAP_M7_LOWERCACHE = 1 << 33
CAP_M8_POOL_RNG = 1 << 34
CAP_M8_TRIATTN_V2 = 1 << 35
CAP_M8_TRIMUL_POST_V3 = 1 << 36
CAP_M8_PREP_TAPE = 1 << 37

_GIB = float(1 << 30)
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

_SINGLETON_LOCK = threading.Lock()
_SINGLETON: MetalAf2Backend | None = None


def _metaljax_version() -> str | None:
    try:
        return importlib.metadata.version("metaljax")
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _macho_exported_symbols(path: str, targets: tuple[bytes, ...]) -> set[bytes]:
    """Return subset of *targets* exported by a Mach-O 64-bit dylib without dlopen/JAX.

    Parses only load commands, ``LC_SYMTAB`` string table, and (when a target
    name appears in the string table) ``nlist_64`` entries. Returns an empty set
    for non-Mach-O files or unreadable paths.
    """
    import struct

    if not targets or not path or not os.path.isfile(path):
        return set()
    needles = {t: (b"_" + t) for t in targets}
    try:
        with open(path, "rb") as fh:
            hdr4 = fh.read(4)
            if len(hdr4) < 4:
                return set()
            magic_le = struct.unpack("<I", hdr4)[0]
            magic_be = struct.unpack(">I", hdr4)[0]
            slice_off = 0
            if magic_le == 0xFEEDFACF:
                slice_off = 0
            elif magic_be == 0xCAFEBABE:
                nfat_raw = fh.read(4)
                if len(nfat_raw) < 4:
                    return set()
                nfat = struct.unpack(">I", nfat_raw)[0]
                chosen = None
                for _ in range(min(nfat, 16)):
                    arch_raw = fh.read(20)
                    if len(arch_raw) < 20:
                        return set()
                    cputype, _cpusub, offset, _size, _align = struct.unpack(">IIIII", arch_raw)
                    if cputype == 0x0100000C:  # CPU_TYPE_ARM64
                        chosen = offset
                        break
                    if chosen is None:
                        chosen = offset
                if chosen is None:
                    return set()
                slice_off = chosen
                fh.seek(slice_off)
                sub_magic = fh.read(4)
                if len(sub_magic) < 4 or struct.unpack("<I", sub_magic)[0] != 0xFEEDFACF:
                    return set()
            else:
                return set()

            rest = fh.read(28)
            if len(rest) < 28:
                return set()
            _cputype, _cpusub, _filetype, ncmds, sizeofcmds, _flags, _reserved = struct.unpack("<IIIIIII", rest)
            cmds = fh.read(sizeofcmds)
            if len(cmds) < sizeofcmds:
                return set()

            sym_info = None
            pos = 0
            for _ in range(ncmds):
                if pos + 8 > len(cmds):
                    break
                cmd, cmdsize = struct.unpack_from("<II", cmds, pos)
                if cmdsize < 8 or pos + cmdsize > len(cmds):
                    break
                if cmd == 0x2 and cmdsize >= 24:  # LC_SYMTAB
                    sym_info = struct.unpack_from("<IIII", cmds, pos + 8)
                    break
                pos += cmdsize
            if sym_info is None:
                return set()

            symoff, nsyms, stroff, strsize = sym_info
            if strsize <= 0 or nsyms <= 0:
                return set()
            fh.seek(slice_off + stroff)
            strtab = fh.read(strsize)
            if len(strtab) < strsize:
                return set()

            # Map exact strtab offsets matching null-terminated exported symbol names.
            strx_to_target: dict[int, bytes] = {}
            for orig, sym in needles.items():
                pat = b"\x00" + sym + b"\x00"
                start = 0
                while True:
                    idx = strtab.find(pat, start)
                    if idx < 0:
                        break
                    strx_to_target[idx + 1] = orig
                    start = idx + 1
                if strtab.startswith(sym + b"\x00"):
                    strx_to_target[0] = orig
            if not strx_to_target:
                return set()

            fh.seek(slice_off + symoff)
            symtab = fh.read(nsyms * 16)
            if len(symtab) < nsyms * 16:
                return set()
            found: set[bytes] = set()
            for strx, n_type, _n_sect, _n_desc, _n_val in struct.iter_unpack("<IBBHQ", symtab):
                target = strx_to_target.get(strx)
                if target is not None and (n_type & 0xE1) == 0x01 and (n_type & 0x0E) != 0:
                    found.add(target)
                    if len(found) == len(needles):
                        break
            return found
    except (OSError, struct.error, ValueError):
        return set()


def _probe_caps_pair(*, probe_device: bool = False) -> tuple[int, int, bool, bool]:
    """Return ``(caps_v1, caps_v2, has_abi_v1, has_abi_v2)`` without initializing JAX unless requested."""
    ident = mem_policy.metal_plugin_identity()
    if ident.get("loaded"):
        caps_hex = ident.get("caps")
        caps_v1 = int(caps_hex, 16) if isinstance(caps_hex, str) and caps_hex else 0
        caps_v2 = caps_v1
        has_abi_v1 = bool(caps_v1)
        has_abi_v2 = False
        loaded_path = ident.get("dylib_path")
        if loaded_path and os.path.isfile(loaded_path):
            try:
                import ctypes

                lib = ctypes.CDLL(loaded_path)
                abi_v1 = getattr(lib, "metaljax_fbc_kernels_abi", None)
                if abi_v1 is not None:
                    abi_v1.argtypes = []
                    abi_v1.restype = ctypes.c_uint32
                    caps_v1 = int(abi_v1())
                    has_abi_v1 = True
                    if not has_abi_v2:
                        caps_v2 = caps_v1
                abi_v2 = getattr(lib, "metaljax_fbc_kernels_abi_v2", None)
                if abi_v2 is not None:
                    abi_v2.argtypes = []
                    abi_v2.restype = ctypes.c_uint64
                    caps_v2 = int(abi_v2())
                    has_abi_v2 = True
            except OSError:
                pass
        return caps_v1, caps_v2, has_abi_v1, has_abi_v2

    if probe_device and _apple._native_apple() and _apple._plugin_installed():
        from . import _accel_metal

        caps_v1 = int(_accel_metal.metal_plugin_capabilities())
        caps_v2 = int(_accel_metal.metal_plugin_capabilities_v2())
        ident_after = mem_policy.metal_plugin_identity()
        has_abi_v1 = bool(caps_v1)
        loaded_path = ident_after.get("dylib_path")
        if not has_abi_v1 and loaded_path and os.path.isfile(loaded_path):
            try:
                import ctypes

                lib = ctypes.CDLL(loaded_path)
                has_abi_v1 = getattr(lib, "metaljax_fbc_kernels_abi", None) is not None
            except OSError:
                has_abi_v1 = False
        return caps_v1, caps_v2, has_abi_v1, caps_v2 != caps_v1

    dylib_path = ident.get("dylib_path")
    if dylib_path and os.path.isfile(str(dylib_path)):
        syms = _macho_exported_symbols(
            str(dylib_path),
            (b"metaljax_fbc_kernels_abi", b"metaljax_fbc_kernels_abi_v2"),
        )
        return (
            0,
            0,
            b"metaljax_fbc_kernels_abi" in syms,
            b"metaljax_fbc_kernels_abi_v2" in syms,
        )

    return 0, 0, False, False


def _decode_caps(caps_v1: int, caps_v2: int) -> dict[str, bool]:
    return {
        "portable": policy.caps_has_portable(caps_v1),
        "r2_portable": policy.caps_has_r2_portable(caps_v1),
        "nax_flash": policy.caps_has_nax(caps_v1),
        "r2_nax": policy.caps_has_r2_nax(caps_v1),
        "simdgroup_flash": policy.caps_has_simdgroup_flash(caps_v1),
        "r2_simdgroup_flash": policy.caps_has_r2_simdgroup_flash(caps_v1),
        "o2_dbias": policy.caps_has_o2_dbias(caps_v1),
        "native_batched_ffi": policy.caps_has_native_batched_ffi(caps_v1),
        "super_kernels": policy.caps_has_super_kernels(caps_v1),
        "wave5_kernels": policy.caps_has_wave5_kernels(caps_v1),
        "drop_res_add_ln": policy.caps_has_drop_res_add_ln(caps_v1),
        "tri_mul_v2": policy.caps_has_tri_mul_v2(caps_v1),
        "pair_trans_addres": policy.caps_has_pair_trans_addres(caps_v1),
        "native_trunk_t0": policy.caps_has_native_trunk(caps_v1),
        "evo_trunk_grad": policy.caps_has_evo_trunk_grad(caps_v1),
        "flash_ipa": policy.caps_has_flash_ipa(caps_v1),
        "flash_kv_only": policy.caps_has_flash_kv_only(caps_v1),
        "governor_trunk": policy.caps_has_governor_trunk(caps_v1),
        "trimul_out_post": policy.caps_has_trimul_out_post(caps_v1),
        "flash_ipa_fused_ln": policy.caps_has_flash_ipa_fused_ln(caps_v1),
        "triattn_out_post": policy.caps_has_triattn_out_post(caps_v1),
        "ipa_pair_ln_bias": policy.caps_has_ipa_pair_ln_bias(caps_v1),
        "template_stack_m7": bool(caps_v1 & CAP_M7_TEMPLATE_STACK),
        "lowercache_m7": bool(caps_v2 & CAP_M7_LOWERCACHE),
        "pool_rng_m8": bool(caps_v2 & CAP_M8_POOL_RNG),
        "triattn_v2_m8": bool(caps_v2 & CAP_M8_TRIATTN_V2),
        "trimul_post_v3_m8": bool(caps_v2 & CAP_M8_TRIMUL_POST_V3),
        "prep_tape_m8": bool(caps_v2 & CAP_M8_PREP_TAPE),
    }


def _lazy_call(module_name: str, attr_name: str) -> Callable[..., Any]:
    """Return a zero-JAX-import callable that resolves ``module_name.attr_name`` on call."""

    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        import importlib

        mod = importlib.import_module(module_name, package=__package__)
        return getattr(mod, attr_name)(*args, **kwargs)

    _wrapper.__name__ = attr_name
    _wrapper.__qualname__ = f"MetalAf2Backend.{attr_name}"
    return _wrapper


def _is_static_bool(val: Any) -> bool:
    return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")


def _precision_ok_for_bf16() -> bool:
    ok, _ = policy.is_metal_precision_supported()
    if not ok:
        return False
    return policy.resolve_metal_precision() != "fp32"


def _extract_act_mask_training(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    act_keys: tuple[str, ...] = ("act", "left_act", "pair_act"),
    mask_keys: tuple[str, ...] = ("mask", "left_mask", "pair_mask"),
) -> tuple[Any, Any, bool, bool]:
    """Extract ``(act, mask, is_training, ok)`` from standard Haiku AF2 sublayer args."""
    act = args[0] if len(args) >= 1 else None
    mask = args[1] if len(args) >= 2 else None
    is_training = bool(args[2]) if len(args) >= 3 else bool(kwargs.get("is_training", False))
    if act is None:
        for key in act_keys:
            if key in kwargs:
                act = kwargs[key]
                break
    if mask is None:
        for key in mask_keys:
            if key in kwargs:
                mask = kwargs[key]
                break
    if "is_training" in kwargs:
        is_training = bool(kwargs["is_training"])
    return act, mask, is_training, (act is not None and mask is not None)


_TRIMUL_CONTRACT = afm_contract.CallContract(
    name="af2.trimul",
    accepted_params={
        "act": ("act", "left_act", "pair_act"),
        "mask": ("mask", "left_mask", "pair_mask"),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)
_TRIATTN_CONTRACT = afm_contract.CallContract(
    name="af2.triattn",
    accepted_params={
        "pair_act": ("pair_act", "act"),
        "pair_mask": ("pair_mask", "mask"),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)
_ATTN_CONTRACT = afm_contract.CallContract(
    name="af2.attention",
    accepted_params={
        "q_data": ("q_data",),
        "m_data": ("m_data",),
        "bias": ("bias",),
        "nonbatched_bias": ("nonbatched_bias",),
    },
    allow_unknown_kwargs=False,
    max_positional=4,
)
_TRANSITION_CONTRACT = afm_contract.CallContract(
    name="af2.transition",
    accepted_params={
        "act": ("act", "left_act", "pair_act"),
        "mask": ("mask", "left_mask", "pair_mask"),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)


def _bind_act_mask_training(
    orig_fn: Callable[..., Any],
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    contract: afm_contract.CallContract,
    act_key: str = "act",
    mask_key: str = "mask",
) -> tuple[Any, Any, bool, bool]:
    """Bind AF2 sublayer args strictly via ``CallContract.bind_strict``."""
    bound = afm_contract.bind_strict(orig_fn, inst, args, kwargs, contract=contract)
    if bound is None:
        return None, None, False, False
    act = bound.values.get(act_key)
    mask = bound.values.get(mask_key)
    if act is None or mask is None:
        return None, None, False, False
    is_training = afm_contract.static_bool_or_none(bound.values.get("is_training", False))
    if is_training is None:
        return None, None, False, False
    return act, mask, is_training, True


def _snapshot_hk_names() -> tuple[Any, dict[Any, int], set[Any]] | None:
    try:
        import haiku._src.base as hk_base  # type: ignore

        stack = getattr(hk_base, "frame_stack", None)
        if stack is not None and len(stack) == 0:
            return None
        frame = hk_base.current_frame()
        if frame is None:
            return None
        c_top = frame.counter_stack.peek()
        u_top = frame.used_names_stack.peek()
        return frame, dict(c_top), set(u_top)
    except Exception:
        return None


def _restore_hk_names(snap: tuple[Any, dict[Any, int], set[Any]] | None) -> None:
    if snap is None:
        return
    frame, saved_counts, saved_used = snap
    try:
        c_top = frame.counter_stack.peek()
        u_top = frame.used_names_stack.peek()
        c_top.clear()
        c_top.update(saved_counts)
        u_top.clear()
        u_top.update(saved_used)
    except Exception:
        pass


def _metal_sublayer_trimul(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible TriangleMultiplication adapter for ``_af2_common``."""
    if policy.is_metal_disabled() or not _precision_ok_for_bf16():
        return None
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    act, mask, is_training, ok = _bind_act_mask_training(
        orig_fn, inst, args, kwargs, contract=_TRIMUL_CONTRACT, act_key="act", mask_key="mask"
    )
    if not ok or is_training:
        return None
    if not _apple.is_metal_backend():
        return None
    from . import _accel_metal

    return _accel_metal.metal_tri_mul_forward(inst, act, mask)


def _metal_sublayer_triattn(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible TriangleAttention / Attention adapter for ``_af2_common``."""
    if policy.is_metal_disabled() or not _precision_ok_for_bf16():
        return None
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    if not _apple.is_metal_backend():
        return None
    cfg = inst.config
    gc = inst.global_config
    if gc.get("attention_backend") == "stock":
        return None

    # Direct Attention.__call__(q_data, m_data, bias, nonbatched_bias=None) path.
    # Never route TriangleAttention (which defines cfg.orientation) here even on 4-arg calls!
    if not hasattr(cfg, "orientation"):
        bound_attn = afm_contract.bind_strict(orig_fn, inst, args, kwargs, contract=_ATTN_CONTRACT)
        if bound_attn is None:
            return None
        q_data = bound_attn.values.get("q_data")
        m_data = bound_attn.values.get("m_data")
        bias = bound_attn.values.get("bias")
        nonbatched_bias = bound_attn.values.get("nonbatched_bias")
        if q_data is None or m_data is None or bias is None or nonbatched_bias is None:
            return None
        from . import _accel_metal

        return _accel_metal.metal_attention_forward(inst, q_data, m_data, bias, nonbatched_bias)

    # Phase 1: Pure-Admit contract binding & full eligibility + selftest (ZERO Haiku mutation).
    pair_act, pair_mask, is_training, ok = _bind_act_mask_training(
        orig_fn,
        inst,
        args,
        kwargs,
        contract=_TRIATTN_CONTRACT,
        act_key="pair_act",
        mask_key="pair_mask",
    )
    if not ok or is_training or gc.subbatch_size is not None:
        return None
    orientation = str(getattr(cfg, "orientation", ""))
    if orientation not in ("per_row", "per_column"):
        return None
    shape = getattr(pair_act, "shape", None)
    mask_shape = getattr(pair_mask, "shape", None)
    if shape is None or mask_shape is None or len(shape) != 3 or len(mask_shape) != 2:
        return None
    if int(shape[0]) != int(shape[1]) or int(shape[0]) < 16 or tuple(mask_shape) != tuple(shape[:2]):
        return None
    import jax.numpy as jnp

    if getattr(pair_act, "dtype", None) != jnp.bfloat16:
        return None
    num_head = int(cfg.num_head)
    c_in = int(shape[-1])
    key_dim = int(cfg.get("key_dim", c_in))
    value_dim = int(cfg.get("value_dim", c_in))
    if num_head <= 0 or key_dim != value_dim or key_dim % num_head != 0:
        return None

    from . import _accel_metal
    from . import _metal_post_op
    from types import SimpleNamespace

    caps = _accel_metal.metal_plugin_capabilities()
    dec = policy.select_flash_attention_policy(
        caps=caps,
        batch_size=int(shape[0]),
        seq_len=int(shape[1]),
        num_head=num_head,
        head_dim=key_dim // num_head,
        gating=bool(getattr(cfg, "gating", True)),
        self_attn=True,
    )
    if not dec.enabled:
        return None

    work_act = pair_act if orientation == "per_row" else jnp.swapaxes(pair_act, -2, -3)
    work_mask = pair_mask if orientation == "per_row" else jnp.swapaxes(pair_mask, -1, -2)
    bias = (1e9 * (work_mask - 1.0))[:, None, None, :]
    nb_dummy = jnp.zeros((num_head, int(work_act.shape[1]), int(work_act.shape[1])), dtype=work_act.dtype)
    attn_spec = SimpleNamespace(config=cfg, global_config=gc, output_dim=c_in, role="tri_attn")
    elig = _metal_post_op._flash_attn_pre_bias_eligibility(
        attn_spec, work_act, work_act, bias, nb_dummy, role="tri_attn"
    )
    if elig is None:
        return None

    # Phase 2: Commit (Haiku scopes entered only after full eligibility + selftest passed).
    import haiku as hk

    normed = _accel_metal._layer_norm(axis=[-1], name="query_norm")(pair_act)
    work_normed = normed if orientation == "per_row" else jnp.swapaxes(normed, -2, -3)
    init_factor = 1.0 / jnp.sqrt(c_in)
    weights = hk.get_parameter(
        "feat_2d_weights",
        shape=(c_in, num_head),
        dtype=work_normed.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor),
    )
    nonbatched_bias = jnp.einsum("qkc,ch->hqk", work_normed, weights)
    attn_scope_snap = _snapshot_hk_names()
    with hk.experimental.name_scope("attention"):
        out = _accel_metal.metal_attention_forward(
            attn_spec, work_normed, work_normed, bias, nonbatched_bias, role="tri_attn"
        )
    if out is None:
        # Restore exact pre-scope Haiku name counter so modules.Attention claims single "attention" scope.
        _restore_hk_names(attn_scope_snap)
        modules = _metal_post_op._resolve_af2_model_module(inst, "modules")
        out = modules.Attention(cfg, gc, c_in)(work_normed, work_normed, bias, nonbatched_bias)
    if orientation == "per_column":
        out = jnp.swapaxes(out, -2, -3)
    return out


def _metal_sublayer_transition(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible Transition adapter for ``_af2_common``."""
    if policy.is_metal_disabled() or not _precision_ok_for_bf16():
        return None
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    act, mask, is_training, ok = _bind_act_mask_training(
        orig_fn, inst, args, kwargs, contract=_TRANSITION_CONTRACT, act_key="act", mask_key="mask"
    )
    if not ok or is_training:
        return None
    if not _apple.is_metal_backend():
        return None
    from . import _accel_metal

    return _accel_metal.metal_transition_forward(inst, act, mask)


def _metal_sublayer_opm(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible OuterProductMean adapter (no standalone fine Metal OPM kernel)."""
    del inst, orig_fn, args, kwargs
    return None


def _metal_sublayer_ipa(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible InvariantPointAttention adapter.

    Declines raw ``(inputs_1d, inputs_2d, mask, affine, is_training=False)`` calls
    so ``_af2_common`` falls back cleanly without signature mismatch. Low-level
    pre-projected Flash-IPA remains available via ``MetalAf2Backend.structure_module()``.
    """
    del inst, orig_fn, args, kwargs
    return None


_AF3_SUPPORTED_CLASSES: frozenset[str] = frozenset({
    "PairformerStack",
    "PairformerIteration",
    "MsaModule",
    "DiffusionTransformer",
})


def _metal_af3_dispatch(cname: str, inst: Any, *args: Any, **kwargs: Any) -> Any | None:
    """AF3-JAX class-level adapter contract ``(cname, inst, *args, **kwargs) -> Any | None``.

    Declines cleanly until AF3 Linen/Sonnet parameter layouts are wired to Metal kernels.
    """
    del inst, args, kwargs
    if policy.is_metal_disabled():
        return None
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return None
    prec_ok, _ = policy.is_metal_precision_supported()
    if not prec_ok:
        return None
    if cname not in _AF3_SUPPORTED_CLASSES:
        return None
    return None


def _install_hint(
    *,
    native_apple: bool,
    plugin_installed: bool,
    has_abi_v1: bool,
    plugin_loaded: bool,
    plugin_on_disk: bool = False,
    disabled: bool,
    afm_backend: str,
    precision_supported: bool,
    raw_precision: str,
) -> str | None:
    if disabled:
        return "Metal backend disabled via AFM_DISABLE=1 (or AFM_METAL_DISABLE=1). Unset to re-enable."
    if afm_backend and afm_backend not in ("auto", "metal"):
        return f"AFM_BACKEND={afm_backend!r} selects a non-Metal backend. Set AFM_BACKEND=metal (or auto) to enable Metal."
    if not precision_supported:
        return (
            f"Unsupported AFM_PRECISION={raw_precision!r} for Metal backend. "
            "Supported precision: 'exact' (aliases: 'bf16', 'fp32')."
        )
    if not native_apple:
        return "Apple Silicon Metal backend requires macOS on arm64 (Apple Silicon)."
    if not plugin_installed:
        return (
            "Install 'metaljax' (pip install 'ariax-formers[metal]') into this Python "
            "environment, then re-run 'ariax-formers doctor'."
        )
    if (plugin_loaded or plugin_on_disk) and not has_abi_v1:
        return (
            "Installed 'metaljax' from public PyPI does not include Ariax's "
            "'metaljax_fbc_kernels_abi'. Baseline JAX still runs on Metal; native "
            "Ariax JAX kernels require an FBC-enabled 'metaljax' wheel. PyTorch users "
            "can opt into standalone native Metal MPS via AFM_MPS_EXPERIMENTAL=1."
        )
    return None


class MetalAf2Backend:
    """Multi-backend adapter wrapping Ariax Formers' Apple Silicon Metal kernels (M1–M8)."""

    name: str = "metal"
    backend_name: str = "metal"
    supports_coarse_trunk: bool = False
    supports_fine_ops: bool = True
    supports_af3_ops: bool = False
    supported_precisions: tuple[str, ...] = ("exact",)

    def configure_before_jax(self) -> None:
        """Configure Metal platform selection, memory governor, and command-buffer cadence."""
        _apple.configure_before_jax()

    def is_available(self, *, probe_device: bool = False) -> bool:
        """Return True when Apple Silicon + ``metaljax`` are available and not disabled.

        Never imports ``jax`` unless ``jax`` is already loaded in ``sys.modules`` or
        ``probe_device=True``.
        """
        if policy.is_metal_disabled():
            return False
        afm_choice = policy.requested_backend()
        if afm_choice and afm_choice not in ("auto", "metal"):
            return False
        if not (_apple._native_apple() and _apple._plugin_installed()):
            return False
        jax_choice = _apple._jax_choice()
        if jax_choice and jax_choice != "metal":
            return False
        if sys.modules.get("jax") is not None or probe_device:
            try:
                import jax

                metal_ok = _apple.is_metal_backend() or bool(jax.devices("metal"))
                if not metal_ok:
                    return False
                ident = mem_policy.metal_plugin_identity()
                if ident.get("loaded") and ident.get("dylib_path") and os.path.isfile(str(ident["dylib_path"])):
                    _, _, has_abi_v1, _ = _probe_caps_pair(probe_device=False)
                    if not has_abi_v1:
                        return False
                return True
            except Exception:
                return False
        ident = mem_policy.metal_plugin_identity()
        plugin_dylib = ident.get("dylib_path")
        plugin_on_disk = bool(plugin_dylib and os.path.isfile(str(plugin_dylib)))
        if ident.get("loaded") or plugin_on_disk:
            _, _, has_abi_v1, _ = _probe_caps_pair(probe_device=False)
            if not has_abi_v1:
                return False
        return True

    def is_device_supported(self, *, probe_device: bool = False) -> tuple[bool, str]:
        """Return ``(supported, reason)`` checking Apple Silicon, ``metaljax``, ABI, and env."""
        if policy.is_metal_disabled():
            return False, "disabled_by_env"
        afm_choice = policy.requested_backend()
        if afm_choice and afm_choice not in ("auto", "metal"):
            return False, f"backend_selected_{afm_choice}"
        prec_ok, raw_prec = policy.is_metal_precision_supported()
        if not prec_ok:
            return False, f"unsupported_precision:{raw_prec}"
        if not _apple._native_apple():
            return False, "not_apple_silicon"
        if not _apple._plugin_installed():
            return False, "metaljax_not_installed"
        jax_choice = _apple._jax_choice()
        if jax_choice and jax_choice != "metal":
            return False, f"jax_backend_{jax_choice}"
        ident = mem_policy.metal_plugin_identity()
        plugin_dylib = ident.get("dylib_path")
        plugin_on_disk = bool(plugin_dylib and os.path.isfile(str(plugin_dylib)))
        if ident.get("loaded") or plugin_on_disk or probe_device or sys.modules.get("jax") is not None:
            if not self.is_available(probe_device=probe_device):
                _, _, has_abi_v1, _ = _probe_caps_pair(probe_device=probe_device)
                if (ident.get("loaded") or plugin_on_disk) and not has_abi_v1:
                    return False, "missing_metaljax_fbc_kernels_abi"
                return False, "no_metal_device"
            _, _, has_abi_v1, _ = _probe_caps_pair(probe_device=probe_device)
            if (ident.get("loaded") or plugin_on_disk) and not has_abi_v1:
                return False, "missing_metaljax_fbc_kernels_abi"
        return True, "ok"

    def describe_hardware(self, *, probe_device: bool = False) -> dict[str, Any]:
        """Return structured hardware, plugin, caps, and LowerCache info for ``doctor``."""
        native_apple = _apple._native_apple()
        plugin_installed = _apple._plugin_installed()
        disabled = policy.is_metal_disabled()
        afm_backend = policy.requested_backend()
        prec_ok, raw_precision = policy.is_metal_precision_supported()
        available = self.is_available(probe_device=probe_device)

        ident = mem_policy.metal_plugin_identity()
        caps_v1, caps_v2, has_abi_v1, has_abi_v2 = _probe_caps_pair(probe_device=probe_device)
        decoded = _decode_caps(caps_v1, caps_v2)

        plugin_loaded = bool(ident.get("loaded"))
        plugin_dylib = ident.get("dylib_path")
        plugin_on_disk = bool(plugin_dylib and os.path.isfile(str(plugin_dylib)))
        abi_checked = plugin_loaded or plugin_on_disk or (probe_device and available)
        abi_ok = has_abi_v1 if abi_checked else True
        eligible = bool(available and prec_ok and abi_ok)
        if plugin_installed and abi_ok:
            missing_extras: list[str] = []
        elif plugin_installed and not abi_ok:
            missing_extras = ["metaljax"]
        else:
            missing_extras = ["metaljax", "ariax-formers[metal]"]

        if disabled:
            reason = "disabled_by_env"
        elif afm_backend and afm_backend not in ("auto", "metal"):
            reason = f"backend_selected_{afm_backend}"
        elif not prec_ok:
            reason = f"unsupported_precision:{raw_precision}"
        elif not native_apple:
            reason = "not_apple_silicon"
        elif not plugin_installed:
            reason = "metaljax_not_installed"
        elif (plugin_loaded or plugin_on_disk) and not has_abi_v1:
            reason = "missing_metaljax_fbc_kernels_abi"
        elif not available:
            reason = "no_metal_device"
        else:
            reason = "ok"

        chip = mem_policy._chip_name() if native_apple else "non_apple"
        ver = _metaljax_version() if plugin_installed else None
        if eligible:
            parts = [chip]
            if ver:
                parts.append(f"metaljax {ver}")
            if caps_v1:
                parts.append(f"caps {hex(caps_v1)}")
            details = ", ".join(parts)
        else:
            details = reason

        total_bytes = mem_policy.query_hw_memsize() if native_apple else 0
        budget_bytes = _apple.memory_budget_bytes()
        if budget_bytes is None and native_apple and total_bytes > 0:
            try:
                budget_bytes = mem_policy.compute_memory_budget(include_cbuf_env=False).budget_bytes
            except Exception:
                budget_bytes = None

        lc_raw = policy.get_metal_env("TC2_METAL_LOWERCACHE", default="1")
        lc_env_enabled = lc_raw.strip().lower() not in _FALSE_VALUES
        lc_cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", "").strip() or None

        capabilities: dict[str, Any] = dict(decoded)
        capabilities.update({
            "supports_coarse_trunk": self.supports_coarse_trunk,
            "supports_fine_ops": self.supports_fine_ops,
            "supports_af3_ops": self.supports_af3_ops,
            "has_fbc_kernels_abi": has_abi_v1,
            "has_abi_v2": has_abi_v2,
        })

        return {
            "backend": self.backend_name,
            "available": available,
            "eligible": eligible,
            "device": chip,
            "details": details,
            "reason": reason,
            "missing_extras": missing_extras,
            "capabilities": capabilities,
            "supported_precisions": list(self.supported_precisions),
            "native_apple_silicon": native_apple,
            "chip": chip,
            "macos_version": mem_policy._macos_version() if native_apple else None,
            "memory_total_bytes": int(total_bytes),
            "memory_total_gib": round(float(total_bytes) / _GIB, 2) if total_bytes else None,
            "memory_budget_bytes": int(budget_bytes) if budget_bytes is not None else None,
            "memory_budget_gib": round(float(budget_bytes) / _GIB, 2) if budget_bytes is not None else None,
            "metaljax_installed": plugin_installed,
            "metaljax_version": ver,
            "plugin_dylib_path": ident.get("dylib_path"),
            "plugin_dylib_sha256": ident.get("dylib_sha256"),
            "plugin_loaded": plugin_loaded,
            "caps": caps_v1,
            "caps_hex": hex(caps_v1),
            "caps_v2": caps_v2,
            "caps_v2_hex": hex(caps_v2),
            "has_fbc_kernels_abi": has_abi_v1,
            "has_abi_v2": has_abi_v2,
            "decoded_caps": decoded,
            "lowercache": {
                "cap_supported": decoded["lowercache_m7"],
                "env_enabled": lc_env_enabled,
                "cache_dir": lc_cache_dir,
                "active": bool(decoded["lowercache_m7"] and lc_env_enabled and lc_cache_dir),
            },
            "precision": policy.resolve_metal_precision() if prec_ok else raw_precision,
            "precision_supported": prec_ok,
            "afm_backend_env": afm_backend or None,
            "disabled": disabled,
            "supports_coarse_trunk": self.supports_coarse_trunk,
            "supports_fine_ops": self.supports_fine_ops,
            "supports_af3_ops": self.supports_af3_ops,
            "active_kernels": policy.active_metal_kernels(),
            "install_hint": _install_hint(
                native_apple=native_apple,
                plugin_installed=plugin_installed,
                has_abi_v1=has_abi_v1,
                plugin_loaded=plugin_loaded,
                plugin_on_disk=plugin_on_disk,
                disabled=disabled,
                afm_backend=afm_backend,
                precision_supported=prec_ok,
                raw_precision=raw_precision,
            ),
        }

    # ------------------------------------------------------------------
    # Af2NativeBackend compatibility helpers
    # ------------------------------------------------------------------

    def is_native_enabled(self) -> bool:
        if policy.is_metal_disabled():
            return False
        afm_choice = policy.requested_backend()
        if afm_choice and afm_choice not in ("auto", "metal"):
            return False
        prec_ok, _ = policy.is_metal_precision_supported()
        return prec_ok

    def is_aux_enabled(self) -> bool:
        return False

    def is_sm_enabled(self) -> bool:
        return False

    def arch_id(self) -> int:
        return 0

    def is_extra_mask_proven_empty(self, extra_msa_mask: Any, *, proven_empty: bool = False) -> bool:
        from . import _metal_trunk

        return _metal_trunk.is_extra_mask_proven_empty(extra_msa_mask, proven_empty=proven_empty)

    def is_cuda_backend(self) -> bool:
        return False

    def is_metal_backend(self) -> bool:
        return _apple.is_metal_backend()

    def device_summary(self) -> str:
        """Return human-readable Apple Silicon chip name (e.g. ``Apple M5 Max``)."""
        if _apple._native_apple():
            try:
                chip = str(mem_policy._chip_name() or "").strip()
                if chip and chip.lower() not in ("unknown", "non_apple"):
                    return chip
            except Exception:
                pass
            return "Apple Silicon"
        return "Metal"

    def device_id(self) -> object:
        if sys.modules.get("jax") is None:
            return "metal:0" if self.is_available() else "unavailable"
        try:
            import jax

            default_dev = getattr(jax.config, "jax_default_device", None)
            if default_dev is not None:
                return str(default_dev)
            devs = jax.devices()
            return str(devs[0]) if devs else jax.default_backend()
        except Exception:
            return "unknown"

    def pack_evo_slab(
        self,
        model_parameters: Mapping[str, Any],
        *,
        num_blocks: int | None = None,
        start_block: int = 0,
        prefix: str | None = None,
        as_jax: bool = True,
    ) -> Any:
        from . import _metal_trunk

        eff_prefix = _metal_trunk.DEFAULT_EVO_PREFIX if prefix is None else prefix
        eff_blocks = (
            _metal_trunk.infer_stack_num_blocks(model_parameters, prefix=eff_prefix, default=48)
            if num_blocks is None
            else int(num_blocks)
        )
        kwargs: dict[str, Any] = {
            "num_blocks": int(eff_blocks),
            "start_block": int(start_block),
            "as_jax": bool(as_jax),
        }
        if prefix is not None:
            kwargs["prefix"] = prefix
        return _metal_trunk.pack_evoformer_weights(model_parameters, **kwargs)

    def pack_extra_slab(
        self,
        model_parameters: Mapping[str, Any],
        *,
        num_blocks: int | None = None,
        start_block: int = 0,
        prefix: str | None = None,
        as_jax: bool = True,
    ) -> Any:
        from . import _metal_trunk

        eff_prefix = _metal_trunk.DEFAULT_EXTRA_MSA_PREFIX if prefix is None else prefix
        eff_blocks = (
            _metal_trunk.infer_stack_num_blocks(model_parameters, prefix=eff_prefix, default=4)
            if num_blocks is None
            else int(num_blocks)
        )
        kwargs: dict[str, Any] = {
            "num_blocks": int(eff_blocks),
            "start_block": int(start_block),
            "as_jax": bool(as_jax),
        }
        if prefix is not None:
            kwargs["prefix"] = prefix
        return _metal_trunk.pack_extra_msa_weights(model_parameters, **kwargs)

    def pack_tmpl_slab(
        self,
        model_parameters: Mapping[str, Any],
        *,
        num_blocks: int | None = None,
        model_family: str = "multimer",
        include_output_ln: bool = True,
        as_jax: bool = True,
    ) -> Any | None:
        if model_family != "multimer":
            return None
        from . import _metal_template_stack, _metal_trunk

        eff_blocks = (
            _metal_trunk.infer_stack_num_blocks(
                model_parameters,
                prefix=_metal_template_stack.DEFAULT_TMPL_PREFIX,
                default=2,
            )
            if num_blocks is None
            else int(num_blocks)
        )
        return _metal_template_stack.pack_template_stack_weights(
            model_parameters,
            num_blocks=int(eff_blocks),
            include_output_ln=bool(include_output_ln),
            as_jax=bool(as_jax),
        )

    def pack_sm_slab(
        self,
        model_parameters: Mapping[str, Any],
        *,
        model_family: str = "multimer",
    ) -> None:
        """Metal Flash-IPA runs directly on unpacked params without a CUDA SM slab."""
        del model_parameters, model_family
        return None

    # ------------------------------------------------------------------
    # Coarse 4-stage AF2 hooks (fail-open returning None when ineligible)
    # ------------------------------------------------------------------

    def is_eligible(
        self,
        stage: str,
        *,
        caps: int | None = None,
        num_blocks: int | None = None,
        model_family: str = "multimer",
        pair_only: bool = False,
        opm_first: bool = True,
        use_dropout: Any = False,
        require_grad: bool = False,
        dtype: Any = None,
        c_dim: int | None = None,
        **kwargs: Any,
    ) -> bool:
        """Evaluate fail-open eligibility for one of the 4 low-level Metal stages."""
        del kwargs
        if policy.is_metal_disabled():
            return False
        afm_choice = policy.requested_backend()
        if afm_choice and afm_choice not in ("auto", "metal"):
            return False
        prec_ok, _ = policy.is_metal_precision_supported()
        if not prec_ok:
            return False
        if caps is None and not self.is_available():
            return False
        st = stage.strip().lower()
        dtype_str = str(dtype).lower() if dtype is not None else ""
        if st in ("evo_trunk", "evoformer", "extra_msa"):
            if policy.resolve_metal_precision() == "fp32":
                return False
            if dtype_str and "bfloat16" not in dtype_str and "bf16" not in dtype_str:
                return False
            from . import _metal_trunk

            if st == "extra_msa" and not pair_only:
                return False
            is_pair_only = bool(pair_only) or st == "extra_msa"
            # Legacy T0 (0x4000) ONLY supports opm_first=True, non-pair-only, static bool dropout.
            needs_ext_abi = (
                bool(require_grad)
                or is_pair_only
                or (not bool(opm_first))
                or (not _is_static_bool(use_dropout))
            )
            if needs_ext_abi:
                return _metal_trunk.trunk_grad_enabled(caps=caps)
            return _metal_trunk.trunk_t0_enabled(caps=caps) or _metal_trunk.trunk_grad_enabled(caps=caps)
        if st in ("template_stack", "template"):
            if model_family != "multimer":
                return False
            if policy.resolve_metal_precision() == "fp32":
                return False
            if dtype_str and "bfloat16" not in dtype_str and "bf16" not in dtype_str:
                return False
            if num_blocks is not None and int(num_blocks) != 2:
                return False
            if c_dim is not None and int(c_dim) != 64:
                return False
            from . import _metal_template_stack

            return _metal_template_stack.template_stack_enabled(caps=caps)
        if st in ("structure_module", "ipa"):
            from . import _metal_ipa

            return _metal_ipa.flash_ipa_enabled(caps=caps)
        return False

    def evo_trunk(
        self,
        msa_act: Any,
        pair_act: Any,
        msa_mask: Any,
        pair_mask: Any,
        bf16_weight_slab: Any,
        f32_weight_slab: Any,
        rng_keys: Any,
        use_dropout: Any = False,
        *,
        num_blocks: int = 48,
        opm_first: bool = True,
        require_grad: bool = False,
        requested_tier: int | None = None,
        caps: int | None = None,
        pair_only: bool = False,
        proven_empty: bool = False,
        dropout_rate_msa: float = 0.15,
        dropout_rate_pair: float = 0.25,
        eps: float = 1e-5,
        consume_once: bool = True,
    ) -> tuple[Any, Any] | None:
        """Execute native Metal Evoformer trunk (M3-0 T0 or M3-5 grad), or return None."""
        if not self.is_eligible(
            "evo_trunk",
            caps=caps,
            num_blocks=num_blocks,
            pair_only=pair_only,
            opm_first=opm_first,
            use_dropout=use_dropout,
            require_grad=require_grad,
            dtype=getattr(msa_act, "dtype", None),
        ):
            return None
        from . import _metal_trunk

        if pair_only and not _metal_trunk.is_extra_mask_proven_empty(msa_mask, proven_empty=proven_empty):
            return None

        if require_grad:
            return _metal_trunk.metal_evo_trunk_grad(
                msa_act,
                pair_act,
                msa_mask,
                pair_mask,
                bf16_weight_slab,
                f32_weight_slab,
                rng_keys,
                use_dropout,
                num_blocks=int(num_blocks),
                requested_tier=requested_tier,
                pair_only=bool(pair_only),
                opm_first=bool(opm_first),
                consume_once=bool(consume_once),
                dropout_rate_msa=dropout_rate_msa,
                dropout_rate_pair=dropout_rate_pair,
                eps=eps,
            )
        from . import _accel_metal

        eff_caps = _accel_metal.metal_plugin_capabilities() if caps is None else int(caps)
        if policy.caps_has_evo_trunk_grad(eff_caps):
            return _metal_trunk.metal_evo_trunk_t0(
                msa_act,
                pair_act,
                msa_mask,
                pair_mask,
                bf16_weight_slab,
                f32_weight_slab,
                rng_keys,
                use_dropout,
                num_blocks=int(num_blocks),
                dropout_rate_msa=dropout_rate_msa,
                dropout_rate_pair=dropout_rate_pair,
                eps=eps,
                pair_only=bool(pair_only),
                opm_first=bool(opm_first),
                caps=eff_caps,
            )
        # Guaranteed: not require_grad, not pair_only, opm_first=True, static bool dropout, caps & 0x4000.
        if pair_only or not bool(opm_first) or not _is_static_bool(use_dropout):
            return None
        return _metal_trunk.metal_evo_trunk_t0_fwd(
            msa_act,
            pair_act,
            msa_mask,
            pair_mask,
            bf16_weight_slab,
            f32_weight_slab,
            rng_keys,
            num_blocks=int(num_blocks),
            dropout_rate_msa=dropout_rate_msa,
            dropout_rate_pair=dropout_rate_pair,
            use_dropout=bool(use_dropout),
            eps=eps,
        )

    def extra_msa(
        self,
        msa_act: Any,
        pair_act: Any,
        msa_mask: Any,
        pair_mask: Any,
        bf16_weight_slab: Any,
        f32_weight_slab: Any,
        rng_keys: Any,
        use_dropout: Any = False,
        *,
        num_blocks: int = 4,
        opm_first: bool = True,
        require_grad: bool = False,
        pair_only: bool = True,
        proven_empty: bool = False,
        requested_tier: int | None = None,
        caps: int | None = None,
        dropout_rate_msa: float = 0.15,
        dropout_rate_pair: float = 0.25,
        eps: float = 1e-5,
        consume_once: bool = True,
    ) -> tuple[Any, Any] | None:
        """Execute native Metal ExtraMSA pair-only stack, or return None if ineligible."""
        if not self.is_eligible(
            "extra_msa",
            caps=caps,
            num_blocks=num_blocks,
            pair_only=pair_only,
            opm_first=opm_first,
            use_dropout=use_dropout,
            require_grad=require_grad,
            dtype=getattr(pair_act, "dtype", None),
        ):
            return None
        from . import _metal_trunk

        if not _metal_trunk.is_extra_mask_proven_empty(msa_mask, proven_empty=proven_empty):
            return None
        return self.evo_trunk(
            msa_act,
            pair_act,
            msa_mask,
            pair_mask,
            bf16_weight_slab,
            f32_weight_slab,
            rng_keys,
            use_dropout,
            num_blocks=int(num_blocks),
            opm_first=bool(opm_first),
            require_grad=bool(require_grad),
            requested_tier=requested_tier,
            caps=caps,
            pair_only=True,
            proven_empty=proven_empty,
            dropout_rate_msa=dropout_rate_msa,
            dropout_rate_pair=dropout_rate_pair,
            eps=eps,
            consume_once=consume_once,
        )

    def template_stack(
        self,
        pair_act: Any,
        pair_mask: Any,
        bf16_slab: Any,
        f32_slab: Any,
        rng_keys: Any,
        use_dropout: Any = False,
        *,
        num_blocks: int = 2,
        dropout_rate: float = 0.25,
        eps: float = 1e-5,
        apply_output_ln: bool = True,
        consume_once: bool = True,
        model_family: str = "multimer",
        caps: int | None = None,
    ) -> Any | None:
        """Execute fused M7-3b C_z=64 Multimer TemplatePairStack, or return None."""
        c_dim = int(pair_act.shape[-1]) if hasattr(pair_act, "shape") and pair_act.shape else None
        if not self.is_eligible(
            "template_stack",
            caps=caps,
            num_blocks=num_blocks,
            model_family=model_family,
            dtype=getattr(pair_act, "dtype", None),
            c_dim=c_dim,
        ):
            return None
        from . import _metal_template_stack

        return _metal_template_stack.metal_template_pair_stack(
            pair_act,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_dropout,
            num_blocks=int(num_blocks),
            dropout_rate=dropout_rate,
            eps=eps,
            apply_output_ln=bool(apply_output_ln),
            consume_once=bool(consume_once),
        )

    def structure_module(
        self,
        q_scalar: Any,
        k_scalar: Any,
        v_scalar: Any,
        q_point: Any,
        k_point: Any,
        v_point: Any,
        pair_act: Any,
        pair_bias: Any,
        mask_2d: Any,
        point_weights: Any,
        *,
        w_c: float,
        w_l: float,
        pair_ln_mean: Any = None,
        pair_ln_rstd: Any = None,
        pair_ln_scale: Any = None,
        pair_ln_offset: Any = None,
        caps: int | None = None,
        allow_reference_fallback: bool = False,
    ) -> tuple[Any, Any, Any] | None:
        """Execute strict-IEEE-FP32 Metal Flash-IPA (fused-LN or standard), or return None."""
        from . import _metal_ipa

        want_fused_ln = (
            pair_ln_mean is not None
            and pair_ln_rstd is not None
            and pair_ln_scale is not None
            and pair_ln_offset is not None
        )
        if want_fused_ln and _metal_ipa.flash_ipa_fused_ln_enabled(caps=caps):
            return _metal_ipa.metal_flash_ipa_fused_ln(
                q_scalar,
                k_scalar,
                v_scalar,
                q_point,
                k_point,
                v_point,
                pair_act,
                pair_ln_mean,
                pair_ln_rstd,
                pair_ln_scale,
                pair_ln_offset,
                pair_bias,
                mask_2d,
                point_weights,
                w_c=w_c,
                w_l=w_l,
            )
        if _metal_ipa.flash_ipa_enabled(caps=caps):
            return _metal_ipa.metal_flash_ipa(
                q_scalar,
                k_scalar,
                v_scalar,
                q_point,
                k_point,
                v_point,
                pair_act,
                pair_bias,
                mask_2d,
                point_weights,
                w_c=w_c,
                w_l=w_l,
            )
        if allow_reference_fallback:
            if want_fused_ln:
                return _metal_ipa.reference_flash_ipa_fused_ln(
                    q_scalar,
                    k_scalar,
                    v_scalar,
                    q_point,
                    k_point,
                    v_point,
                    pair_act,
                    pair_ln_mean,
                    pair_ln_rstd,
                    pair_ln_scale,
                    pair_ln_offset,
                    pair_bias,
                    mask_2d,
                    point_weights,
                    w_c=w_c,
                    w_l=w_l,
                )
            return _metal_ipa.reference_flash_ipa(
                q_scalar,
                k_scalar,
                v_scalar,
                q_point,
                k_point,
                v_point,
                pair_act,
                pair_bias,
                mask_2d,
                point_weights,
                w_c=w_c,
                w_l=w_l,
            )
        return None

    # ------------------------------------------------------------------
    # Fine per-op hooks & AF3-JAX reuse
    # ------------------------------------------------------------------

    def get_sublayer_ops(self) -> dict[str, Callable[..., Any]]:
        """Return canonical Haiku-compatible Metal sublayer adapters for ``_af2_common``.

        Every callable obeys ``op_fn(inst, orig_fn, *args, **kwargs) -> Any | None``
        and performs zero eager ``jax`` import when calling this method.
        """
        return {
            "triangle_multiplication": _metal_sublayer_trimul,
            "triangle_attention": _metal_sublayer_triattn,
            "transition": _metal_sublayer_transition,
            "outer_product_mean": _metal_sublayer_opm,
            "invariant_point_attention": _metal_sublayer_ipa,
        }

    def get_af3_ops(self) -> dict[str, Callable[..., Any]]:
        """Return AF3-JAX class-level Metal adapters once implemented (currently ``{}``).

        Metal does not yet execute AlphaFold 3 classes (``PairformerStack``,
        ``PairformerIteration``, ``MsaModule``, ``DiffusionTransformer``) natively.
        Returning an empty dict keeps ``ariax-formers doctor`` truthful (graceful
        fail-open fallback). Future implementations should return a mapping of
        class names (and optional ``"dispatch"`` key) to callables matching
        ``fn(cname, inst, *args, **kwargs) -> Any | None`` and set
        ``supports_af3_ops = True``.
        """
        return {}


def get_metal_af2_backend() -> MetalAf2Backend:
    """Return the process-wide lazy ``MetalAf2Backend`` singleton."""
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = MetalAf2Backend()
    return _SINGLETON
