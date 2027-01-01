# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Apple Silicon Metal backend adapter for ``ariax-formers``.

Exposes ``MetalAf2Backend`` and ``get_metal_af2_backend()`` with zero eager
``jax`` or Metal device initialization at import time. All kernel dispatch,
capability probing, and device queries happen lazily on demand.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import sys
import threading
from typing import Any, Callable, Mapping
import weakref

from ariax_formers.core import contract as afm_contract
from . import _apple
from . import _metal_dispatch_policy as policy
from . import _metal_memory_policy as mem_policy

# M6-M11 capability bit constants re-exported from pure-stdlib policy module
# so describe_hardware() stays zero-JAX.
CAP_FBC9_NATIVE_TRUNK = policy.CAP_FBC9_NATIVE_TRUNK
CAP_FBC10_EVO_TRUNK_GRAD = policy.CAP_FBC10_EVO_TRUNK_GRAD
CAP_FBC10_FLASH_IPA = policy.CAP_FBC10_FLASH_IPA
CAP_FBC11_FLASH_IPA_FUSED_LN = policy.CAP_FBC11_FLASH_IPA_FUSED_LN
CAP_FBC12_IPA_PAIR_LN_BIAS = policy.CAP_FBC12_IPA_PAIR_LN_BIAS
CAP_M6_T25_YT_TAPE = policy.CAP_M6_T25_YT_TAPE
CAP_M6_TRIMUL_V3_STATIC = policy.CAP_M6_TRIMUL_V3_STATIC
CAP_M6_TRIATTN_MW = policy.CAP_M6_TRIATTN_MW
CAP_M6_MSA_S2_FUSED = policy.CAP_M6_MSA_S2_FUSED
CAP_M7_MONOMER_EPILOGUE = policy.CAP_M7_MONOMER_EPILOGUE
CAP_M7_NREAL_COMPACT = policy.CAP_M7_NREAL_COMPACT
CAP_M7_STRUCT_MODULE = policy.CAP_M7_STRUCT_MODULE
CAP_M7_TEMPLATE_STACK = policy.CAP_M7_TEMPLATE_STACK
CAP_ABI_V2_EXT = policy.CAP_ABI_V2_EXT
CAP_M7_DIRECT_ARENA = policy.CAP_M7_DIRECT_ARENA
CAP_M7_LOWERCACHE = policy.CAP_M7_LOWERCACHE
CAP_M8_POOL_RNG = policy.CAP_M8_POOL_RNG
CAP_M8_TRIATTN_V2 = policy.CAP_M8_TRIATTN_V2
CAP_M8_TRIMUL_POST_V3 = policy.CAP_M8_TRIMUL_POST_V3
CAP_M8_PREP_TAPE = policy.CAP_M8_PREP_TAPE
CAP_M9_UNIVERSAL_GOV = policy.CAP_M9_UNIVERSAL_GOV
CAP_M9_TRIATTN_STRIDED_DKV_SRAM = policy.CAP_M9_TRIATTN_STRIDED_DKV_SRAM
CAP_M9_PAIR_TRANS_MPP_V2 = policy.CAP_M9_PAIR_TRANS_MPP_V2
CAP_M9_COMPACT_TPL_BUDGET = policy.CAP_M9_COMPACT_TPL_BUDGET
CAP_M10_TRIATTN_BWD_MPP = policy.CAP_M10_TRIATTN_BWD_MPP
CAP_M10_KV_COOP_EXACT_MPP = policy.CAP_M10_KV_COOP_EXACT_MPP
CAP_M10_TRIMUL_SLC_MPP = policy.CAP_M10_TRIMUL_SLC_MPP
CAP_M10_POSTOPS_V4_MPP = policy.CAP_M10_POSTOPS_V4_MPP
CAP_M10_DESYNC_SLIM_TAPE = policy.CAP_M10_DESYNC_SLIM_TAPE
CAP_M11_WAVE = policy.CAP_M11_WAVE
jax_metal_tier_summary = policy.jax_metal_tier_summary

_GIB = float(1 << 30)
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
ENV_DISABLE_COARSE = "AFM_METAL_DISABLE_COARSE"
ENV_NATIVE_TMPL_STACK = "TC2_METAL_NATIVE_TMPL_STACK"
_RATE_MSA_ROW = 0.15
_RATE_PAIR = 0.25
_MAX_NATIVE_S = 8
_MAX_EVO_BLOCKS = 48
_MAX_EXTRA_BLOCKS = 4
_MAX_TMPL_BLOCKS = 2
_DEFAULT_TMPL_OUT_LINEAR_PREFIX = (
    "alphafold/alphafold_iteration/evoformer/template_embedding/output_linear"
)
_METAL_EXTRA_EMPTY_SENTINEL = object()

_SINGLETON_LOCK = threading.Lock()
_SINGLETON: MetalAf2Backend | None = None
_METAL_EXTRA_PROOF_PYTREE_LOCK = threading.Lock()
_METAL_EXTRA_PROOF_PYTREE_REFS: list[weakref.ReferenceType[Any]] = []


def _register_metal_extra_empty_pytree(*, import_if_needed: bool = False) -> bool:
    """Lazily register ``_MetalExtraMaskProvenEmpty`` as a zero-child JAX PyTree."""
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        if not import_if_needed:
            return False
        try:
            import jax as jax_mod  # noqa: PLC0415
        except Exception:
            return False
    tree_util = getattr(jax_mod, "tree_util", None)
    register = getattr(tree_util, "register_pytree_node", None) if tree_util is not None else None
    if not callable(register):
        return False
    with _METAL_EXTRA_PROOF_PYTREE_LOCK:
        alive: list[weakref.ReferenceType[Any]] = []
        already = False
        for ref in _METAL_EXTRA_PROOF_PYTREE_REFS:
            obj = ref()
            if obj is not None:
                alive.append(ref)
                if obj is jax_mod:
                    already = True
        _METAL_EXTRA_PROOF_PYTREE_REFS[:] = alive
        if already:
            return True
        try:
            register(
                _MetalExtraMaskProvenEmpty,
                lambda x: x.tree_flatten(),
                lambda aux, children: _MetalExtraMaskProvenEmpty.tree_unflatten(aux, children),
            )
        except ValueError as exc:
            if "duplicate" not in str(exc).lower() and "already registered" not in str(exc).lower():
                return False
        except Exception:
            return False
        try:
            _METAL_EXTRA_PROOF_PYTREE_REFS.append(weakref.ref(jax_mod))
        except TypeError:
            pass
        return True


class _MetalExtraMaskProvenEmpty:
    """Private zero-child JAX PyTree proof token emitted after host-side empty ExtraMSA validation."""

    __slots__ = ("_verified_token",)

    def __init__(self, *, _token: object = _METAL_EXTRA_EMPTY_SENTINEL) -> None:
        if _token is not _METAL_EXTRA_EMPTY_SENTINEL:
            raise ValueError("Cannot construct _MetalExtraMaskProvenEmpty without internal token")
        self._verified_token = _METAL_EXTRA_EMPTY_SENTINEL
        _register_metal_extra_empty_pytree(import_if_needed=False)

    def _ensure_pytree_registered(self) -> bool:
        return _register_metal_extra_empty_pytree(import_if_needed=True)

    def tree_flatten(self) -> tuple[tuple[()], tuple[object]]:
        return (), (_METAL_EXTRA_EMPTY_SENTINEL,)

    @classmethod
    def tree_unflatten(cls, aux_data: Any, children: Any) -> _MetalExtraMaskProvenEmpty:
        del children
        if aux_data != (_METAL_EXTRA_EMPTY_SENTINEL,):
            raise ValueError("Unverified _MetalExtraMaskProvenEmpty token in tree_unflatten")
        return cls(_token=_METAL_EXTRA_EMPTY_SENTINEL)


def _is_coarse_disabled() -> bool:
    """Return True when coarse Metal trunk/aux/SM execution is disabled by env or precision."""
    if policy.is_metal_disabled():
        return True
    if policy.get_metal_env(ENV_DISABLE_COARSE, default="").strip().lower() in _TRUE_VALUES:
        return True
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return True
    prec_ok, _ = policy.is_metal_precision_supported()
    if not prec_ok:
        return True
    return policy.resolve_metal_precision() == "fp32"


def _is_ad_tracer_obj(x: Any) -> bool:
    if x is None:
        return False
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        interp = getattr(jax_mod, "interpreters", None)
        ad_mod = getattr(interp, "ad", None) if interp is not None else None
        if ad_mod is not None:
            for cls_name in ("JVPTracer", "LinearizeTracer"):
                tcls = getattr(ad_mod, cls_name, None)
                if isinstance(tcls, type) and isinstance(x, tcls):
                    return True
    cls = type(x)
    mod_name = getattr(cls, "__module__", "") or ""
    cls_name = getattr(cls, "__name__", "") or ""
    return (mod_name == "jax" or mod_name.startswith("jax.")) and (
        "JVPTracer" in cls_name or "LinearizeTracer" in cls_name
    )


def _tree_has_tracer(tree: Any, *, ad_only: bool = False) -> bool:
    """Return True when *tree* contains any JAX tracer (or AD tracer only), without importing JAX."""
    pred = _is_ad_tracer_obj if ad_only else afm_contract.is_jax_tracer
    if tree is None:
        return False
    if isinstance(tree, Mapping):
        return any(_tree_has_tracer(v, ad_only=ad_only) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return any(_tree_has_tracer(v, ad_only=ad_only) for v in tree)
    return pred(tree)


def _is_frozen_weight_slab(slab: Any, *, allow_non_ad_tracer: bool = False) -> bool:
    """Return True iff *slab* is a non-None ``(bf16_slab, f32_slab)`` pair free of AD (and, unless proven frozen, any) tracers."""
    if not (isinstance(slab, tuple) and len(slab) == 2):
        return False
    bf16_slab, f32_slab = slab
    if bf16_slab is None or f32_slab is None:
        return False
    if _tree_has_tracer(slab, ad_only=True):
        return False
    if not allow_non_ad_tracer and _tree_has_tracer(slab, ad_only=False):
        return False
    return True


def _extract_tmpl_output_linear_np(
    model_parameters: Mapping[str, Any],
    *,
    prefix: str = _DEFAULT_TMPL_OUT_LINEAR_PREFIX,
    as_jax: bool = False,
) -> tuple[Any, Any] | None:
    """Extract Multimer ``template_embedding/output_linear`` ``(weights[64,128], bias[128])``."""
    if not isinstance(model_parameters, Mapping) or not model_parameters:
        return None
    clean_prefix = prefix.strip("/")
    suffix_scope = "template_embedding/output_linear"
    w: Any = None
    b: Any = None

    # 1. Flat '//' NPZ dict
    if any("//" in str(k) for k in model_parameters):
        wk = f"{clean_prefix}//weights"
        bk = f"{clean_prefix}//bias"
        if wk in model_parameters and bk in model_parameters:
            w, b = model_parameters[wk], model_parameters[bk]
        else:
            w_suffix = f"{suffix_scope}//weights"
            for k in model_parameters:
                ks = str(k)
                if ks == w_suffix or ks.endswith("/" + w_suffix):
                    base = ks[: -len("//weights")]
                    if f"{base}//bias" in model_parameters:
                        w, b = model_parameters[k], model_parameters[f"{base}//bias"]
                        break

    # 2. Haiku flat slash-delimited scope dict
    if w is None or b is None:
        sub = model_parameters.get(clean_prefix)
        if isinstance(sub, Mapping) and "weights" in sub and "bias" in sub:
            w, b = sub["weights"], sub["bias"]
        else:
            for k, v in model_parameters.items():
                if not isinstance(v, Mapping):
                    continue
                ks = str(k)
                if (ks == suffix_scope or ks.endswith("/" + suffix_scope)) and "weights" in v and "bias" in v:
                    w, b = v["weights"], v["bias"]
                    break

    # 3. Nested Haiku dict
    if w is None or b is None:
        for path in (tuple(clean_prefix.split("/")), ("template_embedding", "output_linear")):
            node: Any = model_parameters
            matched = True
            for part in path:
                if isinstance(node, Mapping) and part in node:
                    node = node[part]
                else:
                    matched = False
                    break
            if matched and isinstance(node, Mapping) and "weights" in node and "bias" in node:
                w, b = node["weights"], node["bias"]
                break

    if w is None or b is None or isinstance(w, Mapping) or isinstance(b, Mapping):
        return None
    if _tree_has_tracer((w, b), ad_only=False):
        return None

    import numpy as np  # noqa: PLC0415

    try:
        w_shape = tuple(int(d) for d in (w.shape if hasattr(w, "shape") else np.asarray(w).shape))
        b_shape = tuple(int(d) for d in (b.shape if hasattr(b, "shape") else np.asarray(b).shape))
    except Exception:
        return None
    if w_shape != (64, 128) or b_shape != (128,):
        return None

    if as_jax:
        import jax.numpy as jnp  # noqa: PLC0415

        return jnp.asarray(w, jnp.bfloat16), jnp.asarray(b, jnp.bfloat16)

    try:
        import ml_dtypes  # noqa: PLC0415
    except ImportError:
        ml_dtypes = None
    if ml_dtypes is not None:
        return (
            np.asarray(w, dtype=np.float32).astype(ml_dtypes.bfloat16),
            np.asarray(b, dtype=np.float32).astype(ml_dtypes.bfloat16),
        )
    return np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)


def _apply_multimer_template_tail(tmpl_out: Any, out_w: Any, out_b: Any) -> Any:
    """Apply exact AF2-Multimer TemplateEmbedding BF16 mean + ReLU + output_linear (unmasked)."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    nt = int(tmpl_out.shape[0])
    acc = jnp.zeros(tmpl_out.shape[1:], dtype=jnp.bfloat16)
    for i in range(nt):
        acc = (acc + tmpl_out[i].astype(jnp.bfloat16)).astype(jnp.bfloat16)
    act = (acc / jnp.asarray(float(nt), dtype=jnp.bfloat16)).astype(jnp.bfloat16)
    relu_fn = getattr(getattr(jax, "nn", None), "relu", None)
    if callable(relu_fn):
        act = relu_fn(act)
    else:
        act = jnp.maximum(act, jnp.zeros((), dtype=act.dtype))
    return (
        jnp.einsum("ijc,cd->ijd", act, out_w.astype(jnp.bfloat16)).astype(jnp.bfloat16)
        + out_b.astype(jnp.bfloat16)
    ).astype(jnp.bfloat16)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    getter = getattr(cfg, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            try:
                val = getter(key)
                return default if val is None else val
            except Exception:
                return default
    return getattr(cfg, key, default)


def _cfg_bool(cfg: Any, key: str, default: bool = False) -> bool:
    val = _cfg_get(cfg, key, default)
    try:
        return bool(val)
    except Exception:
        return default


def _check_metal_evo_config(
    evo_cfg: Any,
    *,
    num_blocks: int,
    pair_only: bool = False,
    model_family: str | None = "multimer",
) -> tuple[bool, str, bool]:
    """Validate AF2 Evoformer/ExtraMSA config against fixed Metal slab layout.

    Returns ``(ok, reason, opm_first)``.
    """
    nb = int(num_blocks)
    max_nb = _MAX_EXTRA_BLOCKS if pair_only else _MAX_EVO_BLOCKS
    if nb < 1 or nb > max_nb:
        return False, f"num_blocks={nb}", True
    if model_family is not None and model_family not in ("multimer", "monomer"):
        return False, f"model_family={model_family}", True
    opm_first = True
    if evo_cfg is None:
        return True, "ok", opm_first
    opm = _cfg_get(evo_cfg, "outer_product_mean", None)
    if opm is not None:
        opm_first = _cfg_bool(opm, "first", True)
        if not pair_only:
            if int(_cfg_get(opm, "num_outer_channel", 32)) != 32:
                return False, "opm_num_outer_channel!=32", opm_first
            if float(_cfg_get(opm, "dropout_rate", 0.0)) != 0.0:
                return False, "opm_dropout_rate!=0.0", opm_first
        elif model_family == "multimer" and not opm_first:
            return False, "extra_opm_first_false", opm_first
    if not pair_only:
        mr = _cfg_get(evo_cfg, "msa_row_attention_with_pair_bias", None)
        if mr is not None:
            if int(_cfg_get(mr, "num_head", 8)) != 8:
                return False, "msa_row.num_head!=8", opm_first
            if float(_cfg_get(mr, "dropout_rate", _RATE_MSA_ROW)) != _RATE_MSA_ROW:
                return False, "msa_row.dropout_rate!=0.15", opm_first
        mc = _cfg_get(evo_cfg, "msa_column_attention", None)
        if mc is not None:
            if int(_cfg_get(mc, "num_head", 8)) != 8:
                return False, "msa_col.num_head!=8", opm_first
            if float(_cfg_get(mc, "dropout_rate", 0.0)) != 0.0:
                return False, "msa_col.dropout_rate!=0.0", opm_first
        mt = _cfg_get(evo_cfg, "msa_transition", None)
        if mt is not None:
            if int(_cfg_get(mt, "num_intermediate_factor", 4)) != 4:
                return False, "msa_trans.num_intermediate_factor!=4", opm_first
            if float(_cfg_get(mt, "dropout_rate", 0.0)) != 0.0:
                return False, "msa_trans.dropout_rate!=0.0", opm_first
    for name in ("triangle_attention_starting_node", "triangle_attention_ending_node"):
        sub = _cfg_get(evo_cfg, name, None)
        if sub is not None:
            if int(_cfg_get(sub, "num_head", 4)) != 4:
                return False, f"{name}.num_head!=4", opm_first
            if float(_cfg_get(sub, "dropout_rate", _RATE_PAIR)) != _RATE_PAIR:
                return False, f"{name}.dropout_rate!=0.25", opm_first
    for name in ("triangle_multiplication_outgoing", "triangle_multiplication_incoming"):
        sub = _cfg_get(evo_cfg, name, None)
        if sub is not None and float(_cfg_get(sub, "dropout_rate", _RATE_PAIR)) != _RATE_PAIR:
            return False, f"{name}.dropout_rate!=0.25", opm_first
    pt = _cfg_get(evo_cfg, "pair_transition", None)
    if pt is not None:
        if int(_cfg_get(pt, "num_intermediate_factor", 4)) != 4:
            return False, "pair_trans.num_intermediate_factor!=4", opm_first
        if float(_cfg_get(pt, "dropout_rate", 0.0)) != 0.0:
            return False, "pair_trans.dropout_rate!=0.0", opm_first
    return True, "ok", opm_first


def _extract_struct_and_leaves(tree: Any) -> tuple[object, list[Any]]:
    leaves: list[Any] = []

    def _walk(node: Any) -> object:
        if isinstance(node, Mapping):
            items = []
            for k in sorted(node.keys(), key=lambda x: (type(x).__qualname__, str(x))):
                items.append((k, _walk(node[k])))
            return ("dict", tuple(items))
        if isinstance(node, list):
            return ("list", tuple(_walk(v) for v in node))
        if isinstance(node, tuple):
            return ("tuple", tuple(_walk(v) for v in node))
        idx = len(leaves)
        leaves.append(node)
        return ("leaf", idx)

    return _walk(tree), leaves


def _is_array_or_base_writeable(obj: Any) -> bool:
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        flags = getattr(cur, "flags", None)
        if flags is not None and bool(getattr(flags, "writeable", False)):
            return True
        cur = getattr(cur, "base", None)
    return False


def _leaf_content_digest(leaf: Any) -> tuple[object, ...] | None:
    tobytes = getattr(leaf, "tobytes", None)
    if not callable(tobytes):
        return None
    shape = getattr(leaf, "shape", None)
    dtype = getattr(leaf, "dtype", None)
    try:
        raw = tobytes()
        digest = hashlib.blake2b(raw, digest_size=16).digest()
        return (tuple(shape) if shape is not None else None, str(dtype), digest)
    except Exception:
        return None


class _MetalWeightSlabCache:
    """Thread-safe LRU cache for packed ``(bf16_slab, f32_slab)`` Metal weight slabs.

    Supports both weakrefable device arrays (O(1) identity check, auto-eviction
    on GC) and plain ``numpy.ndarray`` checkpoint dicts (content-hash key so
    5-model ColabFold rotation reuses packed slabs without repacking or leaking).
    """

    def __init__(self, max_entries: int = 16) -> None:
        self._lock = threading.RLock()
        self._max_entries = max(1, int(max_entries))
        self._entries: dict[
            tuple[object, ...],
            tuple[Any, tuple[weakref.ReferenceType[Any], ...] | None, tuple[tuple[int, object], ...]],
        ] = {}

    def _evict_key(self, key: tuple[object, ...]) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def get_or_build(
        self,
        params: Mapping[str, Any],
        *,
        meta_key: tuple[object, ...],
        builder: Callable[[], Any],
    ) -> Any:
        if _tree_has_tracer(params, ad_only=False):
            return builder()
        struct, leaves = _extract_struct_and_leaves(params)
        if not leaves:
            return builder()

        weakref_ok = True
        mut_fps: list[tuple[int, object]] = []
        for idx, leaf in enumerate(leaves):
            try:
                weakref.ref(leaf)
            except TypeError:
                weakref_ok = False
                break
            if _is_array_or_base_writeable(leaf):
                fp = _leaf_content_digest(leaf)
                if fp is None:
                    return builder()
                mut_fps.append((idx, fp))

        if weakref_ok:
            leaf_ids = tuple(id(leaf) for leaf in leaves)
            key: tuple[object, ...] = ("weak", meta_key, struct, leaf_ids)
            mut_fps_t = tuple(mut_fps)
            with self._lock:
                hit = self._entries.get(key)
                if hit is not None:
                    slab, refs, saved_fps = hit
                    if (
                        refs is not None
                        and len(refs) == len(leaves)
                        and saved_fps == mut_fps_t
                        and all(r() is lf for r, lf in zip(refs, leaves))
                    ):
                        self._entries.pop(key, None)
                        self._entries[key] = hit
                        return slab
                    self._entries.pop(key, None)
            built = builder()
            if built is None:
                return None
            if _tree_has_tracer(built, ad_only=False):
                return built
            with self._lock:
                if len(self._entries) >= self._max_entries:
                    self._entries.pop(next(iter(self._entries)), None)

                def _on_dead(_ref: object, k: tuple[object, ...] = key) -> None:
                    self._evict_key(k)

                refs = tuple(weakref.ref(lf, _on_dead) for lf in leaves)
                self._entries[key] = (built, refs, mut_fps_t)
            return built

        digests: list[tuple[object, ...]] = []
        for leaf in leaves:
            fp = _leaf_content_digest(leaf)
            if fp is None:
                return builder()
            digests.append(fp)
        key = ("hash", meta_key, struct, tuple(digests))
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.pop(key, None)
                self._entries[key] = hit
                return hit[0]
        built = builder()
        if built is None:
            return None
        if _tree_has_tracer(built, ad_only=False):
            return built
        with self._lock:
            if len(self._entries) >= self._max_entries:
                self._entries.pop(next(iter(self._entries)), None)
            self._entries[key] = (built, None, ())
        return built

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_WEIGHT_SLAB_CACHE = _MetalWeightSlabCache(max_entries=16)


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


def _decode_caps(caps_v1: int, caps_v2: int | None = None) -> dict[str, bool]:
    return policy.decode_metal_caps(caps_v1, caps_v2)


def _is_static_bool(val: Any) -> bool:
    return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")


def _precision_ok_for_bf16() -> bool:
    ok, _ = policy.is_metal_precision_supported()
    if not ok:
        return False
    return policy.resolve_metal_precision() != "fp32"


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
) -> tuple[Any, Any, Any, bool]:
    """Bind AF2 sublayer args strictly via ``CallContract.bind_strict``.

    Accepts static Python/NumPy bools and traced JAX bools for ``is_training``
    without calling ``bool(tracer)``.
    """
    bound = afm_contract.bind_strict(orig_fn, inst, args, kwargs, contract=contract)
    if bound is None:
        return None, None, False, False
    act = bound.values.get(act_key)
    mask = bound.values.get(mask_key)
    if act is None or mask is None:
        return None, None, False, False
    raw_is_training = bound.values.get("is_training", False)
    is_training = afm_contract.static_bool_or_none(raw_is_training)
    if is_training is None:
        if afm_contract.is_jax_tracer(raw_is_training):
            return act, mask, raw_is_training, True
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
    """Haiku-compatible TriangleMultiplication adapter for ``_af2_common``.

    In AF2/ColabDesign/BindCraft2, dropout is applied outside the sublayer by
    ``dropout_wrapper`` (never inside ``TriangleMultiplication.__call__``), and
    Metal TriMul kernels carry full F+B ``custom_vjp``s, so ``is_training=True``
    is safely routed.
    """
    if policy.is_metal_disabled() or not _precision_ok_for_bf16():
        return None
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    act, mask, _is_training, ok = _bind_act_mask_training(
        orig_fn, inst, args, kwargs, contract=_TRIMUL_CONTRACT, act_key="act", mask_key="mask"
    )
    if not ok:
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
    # AF2 applies dropout outside TriangleAttention via dropout_wrapper, and Metal Flash
    # TriAttn kernels carry full F+B custom_vjps, so is_training=True is safely routed.
    pair_act, pair_mask, _is_training, ok = _bind_act_mask_training(
        orig_fn,
        inst,
        args,
        kwargs,
        contract=_TRIATTN_CONTRACT,
        act_key="pair_act",
        mask_key="pair_mask",
    )
    if not ok or gc.subbatch_size is not None:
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
    """Haiku-compatible Transition adapter for ``_af2_common``.

    In AF2/ColabDesign/BindCraft2, dropout is applied outside the sublayer by
    ``dropout_wrapper`` (never inside ``Transition.__call__``), and Metal
    PairTransition kernels carry full F+B ``custom_vjp``s, so ``is_training=True``
    is safely routed.
    """
    if policy.is_metal_disabled() or not _precision_ok_for_bf16():
        return None
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    act, mask, _is_training, ok = _bind_act_mask_training(
        orig_fn, inst, args, kwargs, contract=_TRANSITION_CONTRACT, act_key="act", mask_key="mask"
    )
    if not ok:
        return None
    if not _apple.is_metal_backend():
        return None
    from . import _accel_metal

    return _accel_metal.metal_transition_forward(inst, act, mask)


def _metal_sublayer_opm(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible OuterProductMean adapter (no standalone fine Metal OPM kernel)."""
    del inst, orig_fn, args, kwargs
    return None


_PREPROJECTED_IPA_CONTRACT = afm_contract.CallContract(
    name="af2.ipa_preprojected",
    accepted_params={
        "q_scalar": ("q_scalar",),
        "k_scalar": ("k_scalar",),
        "v_scalar": ("v_scalar",),
        "q_point": ("q_point",),
        "k_point": ("k_point",),
        "v_point": ("v_point",),
        "pair_act": ("pair_act", "raw_pair_bf16"),
        "pair_bias": ("pair_bias",),
        "mask_2d": ("mask_2d",),
        "point_weights": ("point_weights",),
        "w_c": ("w_c",),
        "w_l": ("w_l",),
        "pair_ln_mean": ("pair_ln_mean",),
        "pair_ln_rstd": ("pair_ln_rstd",),
        "pair_ln_scale": ("pair_ln_scale",),
        "pair_ln_offset": ("pair_ln_offset",),
    },
    allow_unknown_kwargs=False,
    max_positional=14,
)


def _metal_sublayer_ipa(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible InvariantPointAttention adapter for preprojected IEEE-FP32 Flash-IPA.

    Routes calls matching ``_metal_ipa.py``'s preprojected Flash-IPA F+B contract
    when ``caps & CAP_FBC10_FLASH_IPA`` (``0x10000``) — or fused-LN when all 4
    LN tensors are supplied and ``caps & CAP_FBC11_FLASH_IPA_FUSED_LN`` (``0x100000``).
    Declines raw ``(inputs_1d, inputs_2d, mask, affine/rigid)`` calls and any
    unsupported shape/dtype/config cleanly with zero Haiku mutation.
    """
    if policy.is_metal_disabled():
        return None
    afm_choice = policy.requested_backend()
    if afm_choice and afm_choice not in ("auto", "metal"):
        return None
    prec_ok, _ = policy.is_metal_precision_supported()
    if not prec_ok:
        return None
    bound = afm_contract.bind_strict(orig_fn, inst, args, kwargs, contract=_PREPROJECTED_IPA_CONTRACT)
    if bound is None:
        return None
    if not _apple.is_metal_backend():
        return None
    vals = bound.values
    ln_vals = (
        vals.get("pair_ln_mean"),
        vals.get("pair_ln_rstd"),
        vals.get("pair_ln_scale"),
        vals.get("pair_ln_offset"),
    )
    has_any_ln = any(v is not None for v in ln_vals)
    want_fused_ln = all(v is not None for v in ln_vals)
    if has_any_ln and not want_fused_ln:
        return None
    from . import _metal_ipa

    ok, _reason = _metal_ipa.validate_preprojected_flash_ipa_inputs(
        vals.get("q_scalar"),
        vals.get("k_scalar"),
        vals.get("v_scalar"),
        vals.get("q_point"),
        vals.get("k_point"),
        vals.get("v_point"),
        vals.get("pair_act"),
        vals.get("pair_bias"),
        vals.get("mask_2d"),
        vals.get("point_weights"),
        w_c=vals.get("w_c"),
        w_l=vals.get("w_l"),
        fused_ln=want_fused_ln,
        pair_ln_mean=ln_vals[0],
        pair_ln_rstd=ln_vals[1],
        pair_ln_scale=ln_vals[2],
        pair_ln_offset=ln_vals[3],
    )
    if not ok:
        return None
    if want_fused_ln:
        if not _metal_ipa.flash_ipa_fused_ln_enabled():
            return None
        return _metal_ipa.metal_flash_ipa_fused_ln(
            vals["q_scalar"],
            vals["k_scalar"],
            vals["v_scalar"],
            vals["q_point"],
            vals["k_point"],
            vals["v_point"],
            vals["pair_act"],
            ln_vals[0],
            ln_vals[1],
            ln_vals[2],
            ln_vals[3],
            vals["pair_bias"],
            vals["mask_2d"],
            vals["point_weights"],
            w_c=float(vals["w_c"]),
            w_l=float(vals["w_l"]),
        )
    if not _metal_ipa.flash_ipa_enabled():
        return None
    return _metal_ipa.metal_flash_ipa(
        vals["q_scalar"],
        vals["k_scalar"],
        vals["v_scalar"],
        vals["q_point"],
        vals["k_point"],
        vals["v_point"],
        vals["pair_act"],
        vals["pair_bias"],
        vals["mask_2d"],
        vals["point_weights"],
        w_c=float(vals["w_c"]),
        w_l=float(vals["w_l"]),
    )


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
            "'metaljax_fbc_kernels_abi'. Generic JAX still runs on Metal; native "
            "Ariax Metal 4 kernels require the 'cytokineking/metaljax' "
            "(0.11.9+fbc8/fbc9) wheel. PyTorch MPS acceleration is enabled by "
            "default on Apple Silicon (opt out with AFM_MPS=0)."
        )
    return None


class MetalAf2Backend:
    """Multi-backend adapter wrapping Ariax Formers' Apple Silicon Metal kernels (M1–M11)."""

    name: str = "metal"
    backend_name: str = "metal"
    supports_fine_ops: bool = True
    supported_precisions: tuple[str, ...] = ("exact",)

    @property
    def supports_af3_ops(self) -> bool:
        """True when Apple Silicon Metal AF3 external FFI is supported (zero eager JAX import)."""
        from . import _metal_af3

        return _metal_af3.is_af3_metal_supported()

    def _probe_caps_v1(self) -> int:
        caps_v1, _, _, _ = _probe_caps_pair(probe_device=False)
        return int(caps_v1)

    def _supports_coarse_for_caps(self, caps: int | None = None) -> bool:
        if _is_coarse_disabled():
            return False
        eff_caps = self._probe_caps_v1() if caps is None else int(caps)
        t0_env_ok = policy.get_metal_env(policy.ENV_TRUNK_T0, default="").strip().lower() not in _FALSE_VALUES
        grad_env_ok = policy.get_metal_env(policy.ENV_TRUNK_GRAD, default="").strip().lower() not in _FALSE_VALUES
        return bool(
            (policy.caps_has_native_trunk(eff_caps) and t0_env_ok)
            or (policy.caps_has_evo_trunk_grad(eff_caps) and grad_env_ok)
        )

    @property
    def supports_coarse_trunk(self) -> bool:
        """True when active metaljax plugin advertises native Evoformer trunk caps (0x4000/0x8000)."""
        return self._supports_coarse_for_caps(None)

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
        tier_summary = jax_metal_tier_summary(caps_v1, caps_v2)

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
            if caps_v2 and caps_v2 != caps_v1:
                parts.append(f"caps_v2 {hex(caps_v2)}")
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

        supports_coarse = self._supports_coarse_for_caps(caps_v1)
        aux_enabled = self.is_aux_enabled(caps=caps_v1)
        sm_enabled = self.is_sm_enabled(caps=caps_v1)
        capabilities: dict[str, Any] = dict(decoded)
        capabilities.update({
            "supports_coarse_trunk": supports_coarse,
            "supports_fine_ops": self.supports_fine_ops,
            "supports_af3_ops": self.supports_af3_ops,
            "has_fbc_kernels_abi": has_abi_v1,
            "has_abi_v2": has_abi_v2,
            "is_aux_enabled": aux_enabled,
            "is_sm_enabled": sm_enabled,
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
            "jax_metal_tier": tier_summary,
            "cap_notes": tier_summary["unavailable_notes"],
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
            "supports_coarse_trunk": supports_coarse,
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

    def is_aux_enabled(self, *, caps: int | None = None) -> bool:
        """True when active metaljax plugin advertises TemplatePairStack (0x40000000)."""
        if _is_coarse_disabled():
            return False
        raw_tmpl = policy.get_metal_env(ENV_NATIVE_TMPL_STACK, default="").strip().lower()
        if raw_tmpl in _FALSE_VALUES:
            return False
        eff_caps = self._probe_caps_v1() if caps is None else int(caps)
        return bool(eff_caps & CAP_M7_TEMPLATE_STACK)

    def is_extra_enabled(self, *, caps: int | None = None) -> bool:
        """True when active metaljax plugin advertises Evoformer trunk grad (0x8000) for ExtraMSA."""
        if _is_coarse_disabled():
            return False
        from . import _metal_trunk

        eff_caps = self._probe_caps_v1() if caps is None else int(caps)
        return _metal_trunk.trunk_grad_enabled(caps=eff_caps)

    def is_sm_enabled(self, *, caps: int | None = None) -> bool:
        """Strictly gated on CAP_M7_STRUCT_MODULE (0x20000000; False stub on fbc8/fbc9)."""
        if _is_coarse_disabled():
            return False
        eff_caps = self._probe_caps_v1() if caps is None else int(caps)
        return bool(eff_caps & CAP_M7_STRUCT_MODULE)

    def arch_id(self) -> int:
        return 0

    def clear_slab_cache(self) -> None:
        """Clear cached packed Metal ``(bf16_slab, f32_slab)`` weight slabs."""
        _WEIGHT_SLAB_CACHE.clear()

    def issue_extra_mask_proven_empty(self) -> _MetalExtraMaskProvenEmpty:
        """Issue a private proof token after host-side empty ExtraMSA mask validation."""
        return _MetalExtraMaskProvenEmpty()

    def is_extra_mask_proven_empty(self, extra_msa_mask: Any, *, proven_empty: bool = False) -> bool:
        if proven_empty:
            return True
        if (
            isinstance(extra_msa_mask, _MetalExtraMaskProvenEmpty)
            and getattr(extra_msa_mask, "_verified_token", None) is _METAL_EXTRA_EMPTY_SENTINEL
        ):
            return True
        if type(extra_msa_mask).__name__ == "_BoolProof" and hasattr(extra_msa_mask, "value"):
            return bool(extra_msa_mask.value)
        if isinstance(extra_msa_mask, bool):
            return extra_msa_mask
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
    ) -> Any | None:
        if not isinstance(model_parameters, Mapping) or _tree_has_tracer(model_parameters, ad_only=False):
            return None
        from . import _metal_trunk

        eff_prefix = _metal_trunk.DEFAULT_EVO_PREFIX if prefix is None else prefix
        eff_blocks = (
            _metal_trunk.infer_stack_num_blocks(model_parameters, prefix=eff_prefix, default=48)
            if num_blocks is None
            else int(num_blocks)
        )
        meta_key = (
            "evo",
            int(eff_blocks),
            int(start_block),
            str(eff_prefix),
            bool(as_jax),
            str(self.device_id()),
        )

        def _build() -> Any:
            kwargs: dict[str, Any] = {
                "num_blocks": int(eff_blocks),
                "start_block": int(start_block),
                "as_jax": bool(as_jax),
            }
            if prefix is not None:
                kwargs["prefix"] = prefix
            return _metal_trunk.pack_evoformer_weights(model_parameters, **kwargs)

        return _WEIGHT_SLAB_CACHE.get_or_build(model_parameters, meta_key=meta_key, builder=_build)

    def pack_extra_slab(
        self,
        model_parameters: Mapping[str, Any],
        *,
        num_blocks: int | None = None,
        start_block: int = 0,
        prefix: str | None = None,
        as_jax: bool = True,
    ) -> Any | None:
        if not isinstance(model_parameters, Mapping) or _tree_has_tracer(model_parameters, ad_only=False):
            return None
        from . import _metal_trunk

        eff_prefix = _metal_trunk.DEFAULT_EXTRA_MSA_PREFIX if prefix is None else prefix
        eff_blocks = (
            _metal_trunk.infer_stack_num_blocks(model_parameters, prefix=eff_prefix, default=4)
            if num_blocks is None
            else int(num_blocks)
        )
        meta_key = (
            "extra",
            int(eff_blocks),
            int(start_block),
            str(eff_prefix),
            bool(as_jax),
            str(self.device_id()),
        )

        def _build() -> Any:
            kwargs: dict[str, Any] = {
                "num_blocks": int(eff_blocks),
                "start_block": int(start_block),
                "as_jax": bool(as_jax),
            }
            if prefix is not None:
                kwargs["prefix"] = prefix
            return _metal_trunk.pack_extra_msa_weights(model_parameters, **kwargs)

        return _WEIGHT_SLAB_CACHE.get_or_build(model_parameters, meta_key=meta_key, builder=_build)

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
        if not isinstance(model_parameters, Mapping) or _tree_has_tracer(model_parameters, ad_only=False):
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
        meta_key = (
            "tmpl",
            int(eff_blocks),
            str(model_family),
            bool(include_output_ln),
            bool(as_jax),
            str(self.device_id()),
        )

        def _build() -> Any:
            packed = _metal_template_stack.pack_template_stack_weights(
                model_parameters,
                num_blocks=int(eff_blocks),
                include_output_ln=bool(include_output_ln),
                as_jax=bool(as_jax),
            )
            tail_proj = _extract_tmpl_output_linear_np(
                model_parameters,
                as_jax=bool(as_jax),
            )
            if tail_proj is not None and isinstance(packed, tuple) and len(packed) == 2:
                return (packed[0], packed[1], tail_proj)
            return packed

        return _WEIGHT_SLAB_CACHE.get_or_build(model_parameters, meta_key=meta_key, builder=_build)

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
        c_m: int | None = None,
        c_z: int | None = None,
        weights_traced: bool = False,
        params_frozen: bool = True,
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
            if _is_coarse_disabled():
                return False
            if weights_traced or not params_frozen:
                return False
            if dtype_str and "bfloat16" not in dtype_str and "bf16" not in dtype_str:
                return False
            from . import _metal_trunk

            if st == "extra_msa" and not pair_only:
                return False
            is_pair_only = bool(pair_only) or st == "extra_msa"
            max_blocks = _MAX_EXTRA_BLOCKS if is_pair_only else _MAX_EVO_BLOCKS
            if num_blocks is not None and not (1 <= int(num_blocks) <= max_blocks):
                return False
            if not is_pair_only and c_m is not None and int(c_m) != _metal_trunk.C_M:
                return False
            if c_z is not None and int(c_z) != _metal_trunk.C_Z:
                return False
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
            if _is_coarse_disabled():
                return False
            if weights_traced or not params_frozen:
                return False
            if model_family != "multimer":
                return False
            if dtype_str and "bfloat16" not in dtype_str and "bf16" not in dtype_str:
                return False
            if num_blocks is not None and int(num_blocks) != _MAX_TMPL_BLOCKS:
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
        weights_proven_frozen: bool = False,
    ) -> tuple[Any, Any] | None:
        """Execute native Metal Evoformer trunk (M3-0 T0 or M3-5 grad), or return None."""
        slab_pair = (bf16_weight_slab, f32_weight_slab)
        # Reject only direct AD tracers here; non-AD DynamicJaxprTracer slabs are guarded
        # by _guard_frozen_weight_slab inside metal_evo_trunk_grad so staged
        # jax.grad(jax.jit(f))(weights) still raises without breaking jit(value_and_grad).
        weights_traced = _tree_has_tracer(slab_pair, ad_only=True)
        if not self.is_eligible(
            "evo_trunk",
            caps=caps,
            num_blocks=num_blocks,
            pair_only=pair_only,
            opm_first=opm_first,
            use_dropout=use_dropout,
            require_grad=require_grad,
            dtype=getattr(msa_act, "dtype", None),
            weights_traced=weights_traced,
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
                weights_proven_frozen=bool(weights_proven_frozen),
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
        weights_proven_frozen: bool = False,
    ) -> tuple[Any, Any] | None:
        """Execute native Metal ExtraMSA pair-only stack, or return None if ineligible."""
        slab_pair = (bf16_weight_slab, f32_weight_slab)
        weights_traced = _tree_has_tracer(slab_pair, ad_only=True)
        if not self.is_eligible(
            "extra_msa",
            caps=caps,
            num_blocks=num_blocks,
            pair_only=pair_only,
            opm_first=opm_first,
            use_dropout=use_dropout,
            require_grad=require_grad,
            dtype=getattr(pair_act, "dtype", None),
            weights_traced=weights_traced,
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
            weights_proven_frozen=bool(weights_proven_frozen),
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
        weights_proven_frozen: bool = False,
    ) -> Any | None:
        """Execute fused M7-3b C_z=64 Multimer TemplatePairStack, or return None."""
        slab_pair = (bf16_slab, f32_slab)
        weights_traced = _tree_has_tracer(slab_pair, ad_only=True)
        c_dim = int(pair_act.shape[-1]) if hasattr(pair_act, "shape") and pair_act.shape else None
        if not self.is_eligible(
            "template_stack",
            caps=caps,
            num_blocks=num_blocks,
            model_family=model_family,
            dtype=getattr(pair_act, "dtype", None),
            c_dim=c_dim,
            weights_traced=weights_traced,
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
            weights_proven_frozen=bool(weights_proven_frozen),
        )

    # ------------------------------------------------------------------
    # _af2_common.py coarse trunk/extra/template/SM adapters
    # ------------------------------------------------------------------

    def try_run_native_evoformer_stack(
        self,
        msa_in: Any,
        pair_in: Any,
        seq_mask: Any,
        msa_mask: Any,
        *,
        evoformer_config: Any,
        global_config: Any,
        num_blocks: int,
        safe_subkey: Any,
        use_dropout: Any,
        skip_all_dropout: bool,
        prepacked_slab: Any = None,
        prepacked_keep_msa: Any = None,
        prepacked_keep_pair: Any = None,
        prepacked_msa_kr: Any = None,
        prepacked_pair_kr: Any = None,
        model_family: str | None = None,
        allow_deep_msa_t0: bool = False,
        caps: int | None = None,
        weights_proven_frozen: bool = False,
    ) -> tuple[Any, Any] | None:
        """Eligibility-guarded ``_af2_common`` adapter for Metal Evoformer trunk (T0 / VJP)."""
        del prepacked_keep_msa, prepacked_keep_pair, prepacked_msa_kr, prepacked_pair_kr, allow_deep_msa_t0
        if _is_coarse_disabled():
            return None
        if _cfg_bool(global_config, "use_cueq", False):
            return None
        force_bf16 = policy.get_metal_env("AFM_FORCE_BF16", default="0") == "1"
        if not (_cfg_bool(global_config, "bfloat16", False) or force_bf16):
            return None
        if not _is_frozen_weight_slab(prepacked_slab, allow_non_ad_tracer=True):
            return None
        bf16_slab, f32_slab = prepacked_slab
        from . import _metal_trunk

        cfg_ok, _reason, opm_first = _check_metal_evo_config(
            evoformer_config, num_blocks=num_blocks, pair_only=False, model_family=model_family
        )
        if not cfg_ok:
            return None
        shape_ok, _sreason = _metal_trunk.validate_evo_trunk_shapes(
            msa_in,
            pair_in,
            pair_only=False,
            num_blocks=num_blocks,
            bf16_slab=bf16_slab,
            f32_slab=f32_slab,
            max_s=_MAX_NATIVE_S,
            max_blocks=_MAX_EVO_BLOCKS,
        )
        if not shape_ok:
            return None
        if seq_mask is None or msa_mask is None:
            return None

        eff_caps = self._probe_caps_v1() if caps is None else int(caps)
        use_drop_arg = False if skip_all_dropout else use_dropout
        has_grad = _metal_trunk.trunk_grad_enabled(caps=eff_caps)
        has_t0 = _metal_trunk.trunk_t0_enabled(caps=eff_caps)
        if not has_grad:
            # Legacy T0 (0x4000) cannot handle AD on inputs, opm_first=False, or dynamic dropout.
            if not has_t0 or not opm_first or not _is_static_bool(use_drop_arg):
                return None
            if _tree_has_tracer((msa_in, pair_in), ad_only=True):
                return None

        if not skip_all_dropout and safe_subkey is None:
            return None
        if not self.is_eligible(
            "evo_trunk",
            caps=eff_caps,
            num_blocks=num_blocks,
            pair_only=False,
            opm_first=opm_first,
            use_dropout=use_drop_arg,
            require_grad=has_grad,
            dtype=getattr(msa_in, "dtype", None),
            c_m=int(msa_in.shape[-1]),
            c_z=int(pair_in.shape[-1]),
        ):
            return None

        import jax.numpy as jnp  # noqa: PLC0415

        sm = jnp.asarray(seq_mask)
        if sm.dtype == jnp.bool_ or sm.dtype == jnp.uint8:
            sm = sm.astype(jnp.float32)
        pair_mask = sm[:, None] * sm[None, :]
        raw_root = None
        if not skip_all_dropout:
            raw_root = safe_subkey.get() if callable(getattr(safe_subkey, "get", None)) else safe_subkey
            if raw_root is None:
                return None
        rng_keys, _carry = _metal_trunk.pack_evoformer_rng_keys(
            raw_root, num_blocks=int(num_blocks), use_dropout=use_drop_arg
        )
        return self.evo_trunk(
            msa_in,
            pair_in,
            msa_mask,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_drop_arg,
            num_blocks=int(num_blocks),
            opm_first=opm_first,
            require_grad=has_grad,
            caps=eff_caps,
            pair_only=False,
            dropout_rate_msa=_RATE_MSA_ROW,
            dropout_rate_pair=_RATE_PAIR,
            weights_proven_frozen=bool(weights_proven_frozen),
        )

    def try_run_native_extra_msa_stack(
        self,
        pair_in: Any,
        seq_mask: Any,
        extra_msa_mask: Any,
        *,
        evoformer_config: Any,
        global_config: Any,
        num_blocks: int,
        safe_subkey: Any,
        use_dropout: Any,
        skip_all_dropout: bool,
        prepacked_slab: Any = None,
        extra_mask_proven_empty: bool = False,
        prepacked_keep_extra_pair: Any = None,
        prepacked_pair_kr: Any = None,
        model_family: str | None = None,
        caps: int | None = None,
        weights_proven_frozen: bool = False,
    ) -> tuple[Any, Any] | None:
        """Eligibility-guarded ``_af2_common`` adapter for Metal ExtraMSA pair-only stack."""
        del prepacked_keep_extra_pair, prepacked_pair_kr
        if _is_coarse_disabled():
            return None
        if _cfg_bool(global_config, "use_cueq", False):
            return None
        force_bf16 = policy.get_metal_env("AFM_FORCE_BF16", default="0") == "1"
        if not (_cfg_bool(global_config, "bfloat16", False) or force_bf16):
            return None
        if not _is_frozen_weight_slab(prepacked_slab, allow_non_ad_tracer=True):
            return None
        bf16_slab, f32_slab = prepacked_slab
        from . import _metal_trunk

        if not _metal_trunk.is_extra_mask_proven_empty(extra_msa_mask, proven_empty=bool(extra_mask_proven_empty)):
            return None
        cfg_ok, _reason, opm_first = _check_metal_evo_config(
            evoformer_config, num_blocks=num_blocks, pair_only=True, model_family=model_family
        )
        if not cfg_ok:
            return None
        shape_ok, _sreason = _metal_trunk.validate_evo_trunk_shapes(
            None,
            pair_in,
            pair_only=True,
            num_blocks=num_blocks,
            bf16_slab=bf16_slab,
            f32_slab=f32_slab,
            max_blocks=_MAX_EXTRA_BLOCKS,
        )
        if not shape_ok or seq_mask is None:
            return None

        eff_caps = self._probe_caps_v1() if caps is None else int(caps)
        if not _metal_trunk.trunk_grad_enabled(caps=eff_caps):
            return None
        use_drop_arg = False if skip_all_dropout else use_dropout
        if not skip_all_dropout and safe_subkey is None:
            return None
        if not self.is_eligible(
            "extra_msa",
            caps=eff_caps,
            num_blocks=num_blocks,
            pair_only=True,
            opm_first=opm_first,
            use_dropout=use_drop_arg,
            require_grad=True,
            dtype=getattr(pair_in, "dtype", None),
            c_z=int(pair_in.shape[-1]),
        ):
            return None

        import jax.numpy as jnp  # noqa: PLC0415

        l_dim = int(pair_in.shape[0])
        sm = jnp.asarray(seq_mask)
        if sm.dtype == jnp.bool_ or sm.dtype == jnp.uint8:
            sm = sm.astype(jnp.float32)
        pair_mask = sm[:, None] * sm[None, :]
        msa_dummy = jnp.zeros((1, l_dim, _metal_trunk.C_M), dtype=pair_in.dtype)
        msa_mask_dummy = jnp.zeros((1, l_dim), dtype=pair_mask.dtype)
        raw_root = None
        if not skip_all_dropout:
            raw_root = safe_subkey.get() if callable(getattr(safe_subkey, "get", None)) else safe_subkey
            if raw_root is None:
                return None
        rng_keys, carry_u32 = _metal_trunk.pack_evoformer_rng_keys(
            raw_root, num_blocks=int(num_blocks), use_dropout=use_drop_arg
        )
        res = self.extra_msa(
            msa_dummy,
            pair_in,
            msa_mask_dummy,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_drop_arg,
            num_blocks=int(num_blocks),
            opm_first=opm_first,
            require_grad=True,
            pair_only=True,
            proven_empty=True,
            caps=eff_caps,
            dropout_rate_msa=_RATE_MSA_ROW,
            dropout_rate_pair=_RATE_PAIR,
            weights_proven_frozen=bool(weights_proven_frozen),
        )
        if res is None:
            return None
        _m_out, z_out = res
        carry_out = None
        if not skip_all_dropout and safe_subkey is not None:
            from ariax_formers.jax import prng_compat  # noqa: PLC0415

            carry_out = prng_compat.wrap_like_safekey(safe_subkey, carry_u32)
        return z_out, carry_out

    def try_run_native_template_stack(
        self,
        acts_in: Any,
        seq_mask: Any,
        padding_mask_2d: Any,
        *,
        template_config: Any,
        global_config: Any,
        safe_key: Any,
        use_dropout: Any,
        skip_all_dropout: bool,
        prepacked_slab: Any = None,
        prepacked_keep_tmpl: Any = None,
        prepacked_pair_kr: Any = None,
        ta_first: bool | None = None,
        has_tail: bool | None = None,
        caps: int | None = None,
        weights_proven_frozen: bool = False,
    ) -> Any | None:
        """Eligibility-guarded ``_af2_common`` adapter for M7-3b Multimer TemplatePairStack."""
        del seq_mask, prepacked_keep_tmpl, prepacked_pair_kr
        # M7-3b TemplatePairStack is Multimer-only (ta_first=False, has_tail=True).
        if ta_first is True or has_tail is False:
            return None
        if _is_coarse_disabled():
            return None
        if _cfg_bool(global_config, "use_cueq", False):
            return None
        force_bf16 = policy.get_metal_env("AFM_FORCE_BF16", default="0") == "1"
        if not (_cfg_bool(global_config, "bfloat16", False) or force_bf16):
            return None
        if not (isinstance(prepacked_slab, tuple) and len(prepacked_slab) == 3):
            return None
        bf16_slab, f32_slab, tail_proj = prepacked_slab
        if not _is_frozen_weight_slab((bf16_slab, f32_slab), allow_non_ad_tracer=True):
            return None
        if not (isinstance(tail_proj, tuple) and len(tail_proj) == 2):
            return None
        out_w, out_b = tail_proj
        if out_w is None or out_b is None:
            return None
        if _tree_has_tracer(tail_proj, ad_only=True):
            return None
        if not (hasattr(out_w, "shape") and hasattr(out_b, "shape")):
            return None
        try:
            w_shape = tuple(int(d) for d in out_w.shape)
            b_shape = tuple(int(d) for d in out_b.shape)
        except Exception:
            return None
        if w_shape != (64, 128) or b_shape != (128,):
            return None
        from . import _metal_template_stack

        eff_caps = self._probe_caps_v1() if caps is None else int(caps)
        if not self.is_aux_enabled(caps=eff_caps):
            return None
        tps_cfg = _cfg_get(template_config, "template_pair_stack", None) or template_config
        num_blocks = int(_cfg_get(tps_cfg, "num_block", 0))
        shape_ok, _sreason = _metal_template_stack.validate_template_stack_shapes(
            acts_in,
            padding_mask_2d,
            num_blocks=num_blocks,
            bf16_slab=bf16_slab,
            f32_slab=f32_slab,
            apply_output_ln=True,
        )
        if not shape_ok or padding_mask_2d is None:
            return None
        if int(getattr(acts_in, "ndim", len(acts_in.shape))) != 4:
            return None
        act0 = acts_in[0] if hasattr(acts_in, "__getitem__") else acts_in
        try:
            cfg_ok, dr = _metal_template_stack.can_use_native_template_stack(
                tps_cfg, global_config, act0, caps=eff_caps
            )
        except Exception:
            return None
        if not cfg_ok:
            return None
        if not skip_all_dropout and safe_key is None:
            return None
        use_drop_arg = False if skip_all_dropout else use_dropout

        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        nt = int(acts_in.shape[0])
        if skip_all_dropout:
            rng_zeros = jnp.zeros((num_blocks, _metal_template_stack.RNG_SPLIT_COUNT, 2), dtype=jnp.uint32)
            tmpl_out = jax.vmap(
                lambda act_i: self.template_stack(
                    act_i,
                    padding_mask_2d,
                    bf16_slab,
                    f32_slab,
                    rng_zeros,
                    False,
                    num_blocks=num_blocks,
                    dropout_rate=dr,
                    apply_output_ln=True,
                    model_family="multimer",
                    caps=eff_caps,
                    weights_proven_frozen=bool(weights_proven_frozen),
                )
            )(acts_in)
        else:
            raw_root = safe_key.get() if callable(getattr(safe_key, "get", None)) else safe_key
            if raw_root is None:
                return None
            # Match jax/prng_pack.py:286-306 (TemplateEmbedding + SingleTemplateEmbedding multimer split):
            # outer 2-way split -> nt-way split across templates -> per-template 2-way split -> block table.
            _, unsafe_root = jax.random.split(raw_root, 2)
            per_tmpl_keys = jax.random.split(unsafe_root, nt)

            def _single_tmpl_rng(t_key: Any) -> Any:
                _, stack_root = jax.random.split(t_key, 2)
                tbl, _ = _metal_template_stack.pack_template_rng_keys(
                    stack_root, num_blocks=num_blocks, use_dropout=use_drop_arg
                )
                return tbl

            rng_table = jax.vmap(_single_tmpl_rng)(per_tmpl_keys)
            tmpl_out = jax.vmap(
                lambda act_i, rk_i: self.template_stack(
                    act_i,
                    padding_mask_2d,
                    bf16_slab,
                    f32_slab,
                    rk_i,
                    use_drop_arg,
                    num_blocks=num_blocks,
                    dropout_rate=dr,
                    apply_output_ln=True,
                    model_family="multimer",
                    caps=eff_caps,
                    weights_proven_frozen=bool(weights_proven_frozen),
                )
            )(acts_in, rng_table)
        if tmpl_out is None:
            return None
        if not weights_proven_frozen:
            from . import _metal_trunk

            out_w = _metal_trunk._guard_frozen_weight_slab(out_w)
            out_b = _metal_trunk._guard_frozen_weight_slab(out_b)
        return _apply_multimer_template_tail(tmpl_out, out_w, out_b)

    def try_run_native_structure_module(
        self,
        *args: Any,
        caps: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Full fused StructureModule loop (bit 0x20000000) is an unavailable stub on fbc8/fbc9."""
        del args, kwargs
        if not self.is_sm_enabled(caps=caps):
            return None
        return None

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
        has_any_ln = (
            pair_ln_mean is not None
            or pair_ln_rstd is not None
            or pair_ln_scale is not None
            or pair_ln_offset is not None
        )
        if has_any_ln and not want_fused_ln and not allow_reference_fallback:
            return None
        if want_fused_ln:
            if _metal_ipa.flash_ipa_fused_ln_enabled(caps=caps):
                ok, _reason = _metal_ipa.validate_preprojected_flash_ipa_inputs(
                    q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,
                    pair_act, pair_bias, mask_2d, point_weights,
                    w_c=w_c, w_l=w_l, fused_ln=True,
                    pair_ln_mean=pair_ln_mean, pair_ln_rstd=pair_ln_rstd,
                    pair_ln_scale=pair_ln_scale, pair_ln_offset=pair_ln_offset,
                )
                if not ok:
                    return None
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
            if not allow_reference_fallback:
                return None
        elif not has_any_ln and _metal_ipa.flash_ipa_enabled(caps=caps):
            ok, _reason = _metal_ipa.validate_preprojected_flash_ipa_inputs(
                q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,
                pair_act, pair_bias, mask_2d, point_weights,
                w_c=w_c, w_l=w_l, fused_ln=False,
            )
            if not ok:
                return None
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
        """Return AF3-JAX class-level Metal external FFI adapters, or ``{}`` when unsupported.

        Lazily checks ``metaljax_register_external_ffi`` via Mach-O inspection
        without importing ``jax`` or ``torch`` or initializing Metal.
        """
        from . import _metal_af3

        return _metal_af3.get_metal_af3_ops()


def get_metal_af2_backend() -> MetalAf2Backend:
    """Return the process-wide lazy ``MetalAf2Backend`` singleton."""
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = MetalAf2Backend()
    return _SINGLETON
