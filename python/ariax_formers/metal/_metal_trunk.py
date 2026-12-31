# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2

"""Native Metal C++ Evoformer trunk wrappers (M3-0 T0 + M3-5 production ABI).

Packs AF2-Multimer v3 (and monomer / ExtraMSA pair-only) stacked Evoformer
parameters into deterministic 256B-aligned BF16 and F32 slabs matching
``plugin-native/runtime/evo_trunk_metal.h`` byte-for-byte, and exposes:

  * ``metal_evo_trunk_t0_fwd`` (legacy 7-input M3-0 compatibility helper,
    ``caps & 0x4000``, ``opm_first=True``, ``pair_only=False``, ``T=1``)
  * ``metal_evo_trunk_t0`` (dynamic ``use_dropout_u8`` + explicit
    ``custom_vmap`` with zero ``vmap_method="sequential"``)
  * ``metal_evo_trunk_grad`` (``@jax.custom_vjp`` + ``custom_vmap`` backed by
    ``metaljax_evo_trunk_grad_fwd`` / ``metaljax_evo_trunk_grad_bwd``,
    ``caps & 0x8000``; forward-only primal dispatches 0 B-tape ``T0``)
  * ``metal_evo_trunk_release_tape`` (explicit ``uint64[2] -> uint8[1]`` release)
"""
from __future__ import annotations

import functools
import os
import struct
import sys
from typing import Any, Mapping

import numpy as np

from ._metal_dispatch_policy import (
    ENV_TRUNK_GRAD,
    ENV_TRUNK_T0,
    ENV_TRUNK_TIER,
    caps_has_evo_trunk_grad,
    caps_has_native_trunk,
    get_metal_env,
    is_metal_disabled,
)

jax: Any = None
jnp: Any = None
ml_dtypes: Any = None
_JAX_READY = False
_ML_DTYPES_READY = False


def _ensure_jax() -> None:
    global jax, jnp, _JAX_READY
    if _JAX_READY:
        return
    import jax as _jax
    import jax.numpy as _jnp

    jax = _jax
    jnp = _jnp
    _JAX_READY = True


def _ensure_ml_dtypes() -> None:
    global ml_dtypes, _ML_DTYPES_READY
    if _ML_DTYPES_READY:
        return
    import ml_dtypes as _ml_dtypes

    ml_dtypes = _ml_dtypes
    _ML_DTYPES_READY = True

# Fixed AF2-Multimer v3 Evoformer channel constants (matches evo_trunk_metal.h).
C_M = 256
C_Z = 128
C_OPM = 32
H_MSA = 8
D_MSA = 32
H_TRI = 4
D_TRI = 32
H_MSA_TRANS = 1024
H_PAIR_TRANS = 512

DEFAULT_EVO_PREFIX = "alphafold/alphafold_iteration/evoformer/evoformer_iteration"
DEFAULT_EXTRA_MSA_PREFIX = "alphafold/alphafold_iteration/evoformer/extra_msa_stack"

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TIER_AUTO = 255
_VALID_TIERS = frozenset({0, 1, 2, 3, 4})


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _align64(n: int) -> int:
    return ((n + 63) // 64) * 64


def _build_bf16_offsets() -> tuple[dict[str, int], int]:
    cur = 0
    offs: dict[str, int] = {}

    def take(name: str, count: int) -> None:
        nonlocal cur
        offs[name] = cur
        cur += _align128(count)

    take("opm_w_lr", C_M * 2 * C_OPM)
    take("opm_out_w_ecf", C_OPM * C_OPM * C_Z)
    take("msa_row_feat_2d_w", C_Z * H_MSA)
    take("msa_row_w_qkvg", C_M * 4 * H_MSA * D_MSA)
    take("msa_row_w_o", C_M * C_M)
    take("msa_row_gb", C_M)
    take("msa_col_w_qkvg", C_M * 4 * H_MSA * D_MSA)
    take("msa_col_w_o", C_M * C_M)
    take("msa_col_gb", C_M)
    take("msa_trans_w1", C_M * H_MSA_TRANS)
    take("msa_trans_b1", H_MSA_TRANS)
    take("msa_trans_w2", H_MSA_TRANS * C_M)
    take("msa_trans_b2", C_M)
    take("tm_out_w_pg4", C_Z * 4 * C_Z)
    take("tm_out_b_pg4", 4 * C_Z)
    take("tm_out_w_o", C_Z * C_Z)
    take("tm_out_w_go", C_Z * C_Z)
    take("tm_in_w_pg4", C_Z * 4 * C_Z)
    take("tm_in_b_pg4", 4 * C_Z)
    take("tm_in_w_o", C_Z * C_Z)
    take("tm_in_w_go", C_Z * C_Z)
    take("ta_start_feat_2d_w", C_Z * H_TRI)
    take("ta_start_w_qkvg", C_Z * 4 * H_TRI * D_TRI)
    take("ta_start_w_o", C_Z * C_Z)
    take("ta_start_gb", C_Z)
    take("ta_end_feat_2d_w", C_Z * H_TRI)
    take("ta_end_w_qkvg", C_Z * 4 * H_TRI * D_TRI)
    take("ta_end_w_o", C_Z * C_Z)
    take("ta_end_gb", C_Z)
    take("pair_trans_w1", C_Z * H_PAIR_TRANS)
    take("pair_trans_b1", H_PAIR_TRANS)
    take("pair_trans_w2", H_PAIR_TRANS * C_Z)
    take("pair_trans_b2", C_Z)
    return offs, cur


def _build_f32_offsets() -> tuple[dict[str, int], int]:
    cur = 0
    offs: dict[str, int] = {}

    def take(name: str, count: int) -> None:
        nonlocal cur
        offs[name] = cur
        cur += _align64(count)

    take("opm_ln_s", C_M)
    take("opm_ln_o", C_M)
    take("opm_b_lr", 2 * C_OPM)
    take("opm_b_out", C_Z)
    take("msa_row_qln_s", C_M)
    take("msa_row_qln_o", C_M)
    take("msa_row_zln_s", C_Z)
    take("msa_row_zln_o", C_Z)
    take("msa_row_b_o", C_M)
    take("msa_col_qln_s", C_M)
    take("msa_col_qln_o", C_M)
    take("msa_col_b_o", C_M)
    take("msa_trans_ln_s", C_M)
    take("msa_trans_ln_o", C_M)
    take("tm_out_in_ln_s", C_Z)
    take("tm_out_in_ln_o", C_Z)
    take("tm_out_c_ln_s", C_Z)
    take("tm_out_c_ln_o", C_Z)
    take("tm_out_b_o", C_Z)
    take("tm_out_b_go", C_Z)
    take("tm_in_in_ln_s", C_Z)
    take("tm_in_in_ln_o", C_Z)
    take("tm_in_c_ln_s", C_Z)
    take("tm_in_c_ln_o", C_Z)
    take("tm_in_b_o", C_Z)
    take("tm_in_b_go", C_Z)
    take("ta_start_ln_s", C_Z)
    take("ta_start_ln_o", C_Z)
    take("ta_start_b_o", C_Z)
    take("ta_end_ln_s", C_Z)
    take("ta_end_ln_o", C_Z)
    take("ta_end_b_o", C_Z)
    take("pair_trans_ln_s", C_Z)
    take("pair_trans_ln_o", C_Z)
    return offs, cur


BF16_OFFSETS, BF16_BLOCK_STRIDE = _build_bf16_offsets()
F32_OFFSETS, F32_BLOCK_STRIDE = _build_f32_offsets()

assert BF16_BLOCK_STRIDE == 1824384, f"Unexpected BF16 stride {BF16_BLOCK_STRIDE}"
assert F32_BLOCK_STRIDE == 5568, f"Unexpected F32 stride {F32_BLOCK_STRIDE}"


def _to_bf16_np(arr: np.ndarray) -> np.ndarray:
    _ensure_ml_dtypes()
    return np.asarray(arr, dtype=np.float32).astype(ml_dtypes.bfloat16)


def _to_f32_np(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _flatten_evoformer_params(
    params: Mapping[str, Any],
    *,
    prefix: str = DEFAULT_EVO_PREFIX,
) -> dict[str, np.ndarray]:
    """Extract ``<submod>//<param>`` -> ndarray from flat NPZ, Haiku scope dicts, or nested dicts."""
    target_prefix = prefix.rstrip("/") + "/"

    # 1. Flat NPZ format: {"<prefix>/<submod>//<param>": ndarray}
    if any("//" in k for k in params):
        out: dict[str, np.ndarray] = {}
        for k, v in params.items():
            if k.startswith(target_prefix):
                out[k[len(target_prefix):]] = np.asarray(v)
        if out:
            return out
        # Also allow keys already relative to evoformer_iteration / extra_msa_stack.
        if any(
            k.startswith(("outer_product_mean", "triangle_multiplication_"))
            for k in params
        ):
            return {k: np.asarray(v) for k, v in params.items()}

    # 2. Haiku flat slash-delimited scope dict format (utils.flat_params_to_haiku()):
    #    {"<prefix>/<submod>": {"<param>": ndarray, ...}, ...}
    if any(
        isinstance(v, Mapping) and not any(isinstance(sv, Mapping) for sv in v.values())
        for v in params.values()
    ):
        out = {}
        for scope, sub in params.items():
            if not isinstance(sub, Mapping):
                continue
            rel_scope: str | None = None
            if scope.startswith(target_prefix):
                rel_scope = scope[len(target_prefix):]
            elif prefix == DEFAULT_EVO_PREFIX and scope.startswith(
                ("outer_product_mean", "msa_", "triangle_", "pair_transition")
            ):
                rel_scope = scope
            if rel_scope is not None:
                for param_name, arr in sub.items():
                    if not isinstance(arr, Mapping):
                        out[f"{rel_scope}//{param_name}"] = np.asarray(arr)
        if out:
            return out

    # 3. Nested Haiku dict fallback.
    node: Any = params
    matched = True
    for part in prefix.split("/"):
        if part:
            if isinstance(node, Mapping) and part in node:
                node = node[part]
            else:
                matched = False
                break
    out = {}

    def _walk(sub: Mapping[str, Any], path: str) -> None:
        for k, v in sub.items():
            if isinstance(v, Mapping):
                _walk(v, f"{path}/{k}" if path else k)
            else:
                out[f"{path}//{k}"] = np.asarray(v)

    if matched and isinstance(node, Mapping):
        _walk(node, "")
    return out


def infer_stack_num_blocks(
    params: Mapping[str, Any],
    *,
    prefix: str = DEFAULT_EVO_PREFIX,
    default: int | None = None,
) -> int:
    """Infer leading ``num_blocks`` stack dimension under *prefix* (nested or flat params)."""
    target_prefix = prefix.rstrip("/") + "/"
    if any("//" in str(k) for k in params):
        for k in sorted(params):
            ks = str(k)
            if ks.startswith(target_prefix):
                shape = getattr(params[k], "shape", ())
                if shape:
                    return int(shape[0])
    node: Any = params
    matched = True
    for part in prefix.strip("/").split("/"):
        if not part:
            continue
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        else:
            matched = False
            break
    if not matched:
        for k in sorted(params):
            ks = str(k)
            if ks.startswith(target_prefix) and isinstance(params[k], Mapping):
                for val in params[k].values():
                    shape = getattr(val, "shape", ())
                    if shape:
                        return int(shape[0])
    else:
        stack = [node]
        while stack:
            cur = stack.pop(0)
            if isinstance(cur, Mapping):
                for key in sorted(cur):
                    stack.append(cur[key])
            else:
                shape = getattr(cur, "shape", ())
                if shape:
                    return int(shape[0])
    if default is not None:
        return int(default)
    raise ValueError(f"Could not infer num_blocks for parameter prefix {prefix!r}")


def collect_evoformer_param_leaves(
    params: Mapping[str, Any],
    *,
    prefixes: tuple[str, ...] = (DEFAULT_EVO_PREFIX, DEFAULT_EXTRA_MSA_PREFIX),
) -> tuple[Any, ...]:
    """Return concrete leaf references under Evoformer/ExtraMSA prefixes for cache invalidation."""
    target_prefixes = tuple(p.rstrip("/") + "/" for p in prefixes)
    leaves: list[Any] = []
    if any("//" in k for k in params):
        for k in sorted(params):
            if any(k.startswith(tp) for tp in target_prefixes):
                leaves.append(params[k])
        return tuple(leaves)
    if any(
        isinstance(v, Mapping) and not any(isinstance(sv, Mapping) for sv in v.values())
        for v in params.values()
    ):
        for scope in sorted(params):
            if any(scope.startswith(tp) for tp in target_prefixes):
                sub = params[scope]
                if isinstance(sub, Mapping):
                    for pname in sorted(sub):
                        leaves.append(sub[pname])
        return tuple(leaves)

    def _walk_nested(node: Any) -> None:
        if isinstance(node, Mapping):
            for k in sorted(node):
                _walk_nested(node[k])
        else:
            leaves.append(node)

    for pref in prefixes:
        node: Any = params
        ok = True
        for part in pref.split("/"):
            if part:
                if isinstance(node, Mapping) and part in node:
                    node = node[part]
                else:
                    ok = False
                    break
        if ok:
            _walk_nested(node)
    return tuple(leaves)


def _put_bf16(bf16_slab: np.ndarray, b_local: int, slot: str, arr: np.ndarray) -> None:
    v = _to_bf16_np(arr).reshape(-1)
    off = b_local * BF16_BLOCK_STRIDE + BF16_OFFSETS[slot]
    bf16_slab[off:off + v.size] = v


def _put_f32(f32_slab: np.ndarray, b_local: int, slot: str, arr: np.ndarray) -> None:
    v = _to_f32_np(arr).reshape(-1)
    off = b_local * F32_BLOCK_STRIDE + F32_OFFSETS[slot]
    f32_slab[off:off + v.size] = v


def _get_block_param(flat: dict[str, np.ndarray], key: str, b: int) -> np.ndarray:
    if key not in flat:
        raise KeyError(f"Missing Evoformer parameter {key!r}")
    return flat[key][b]


def _pack_attn_block(
    flat: dict[str, np.ndarray],
    bf16_slab: np.ndarray,
    f32_slab: np.ndarray,
    b: int,
    b_local: int,
    mod: str,
    out_prefix: str,
    *,
    c_in: int,
    n_head: int,
    d_head: int,
    prescale_q: bool,
    q_scale_bf16: np.float32,
) -> None:
    q_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//query_w", b))
    if prescale_q:
        q_w = _to_bf16_np(q_w.astype(np.float32) * q_scale_bf16)
    k_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//key_w", b))
    v_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//value_w", b))
    g_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//gating_w", b))
    w_qkvg = np.concatenate([q_w, k_w, v_w, g_w], axis=1).reshape(
        (c_in, 4 * n_head * d_head)
    )
    _put_bf16(bf16_slab, b_local, f"{out_prefix}_w_qkvg", w_qkvg)
    _put_bf16(
        bf16_slab,
        b_local,
        f"{out_prefix}_w_o",
        _get_block_param(flat, f"{mod}/attention//output_w", b).reshape((n_head * d_head, c_in)),
    )
    _put_bf16(
        bf16_slab,
        b_local,
        f"{out_prefix}_gb",
        _get_block_param(flat, f"{mod}/attention//gating_b", b).reshape((n_head * d_head,)),
    )
    _put_f32(f32_slab, b_local, f"{out_prefix}_b_o", _get_block_param(flat, f"{mod}/attention//output_b", b))


def _pack_trimul_block(
    flat: dict[str, np.ndarray],
    bf16_slab: np.ndarray,
    f32_slab: np.ndarray,
    b: int,
    b_local: int,
    mod: str,
    out_prefix: str,
) -> None:
    if f"{mod}/projection//weights" in flat:
        w_p = _get_block_param(flat, f"{mod}/projection//weights", b)
        b_p = _get_block_param(flat, f"{mod}/projection//bias", b)
        w_g = _get_block_param(flat, f"{mod}/gate//weights", b)
        b_g = _get_block_param(flat, f"{mod}/gate//bias", b)
        w_pg4 = np.concatenate([w_p, w_g], axis=1)
        b_pg4 = np.concatenate([b_p, b_g], axis=0)
        in_norm = "left_norm_input"
        c_norm = "center_norm"
    else:
        w_pg4 = np.concatenate(
            [
                _get_block_param(flat, f"{mod}/left_projection//weights", b),
                _get_block_param(flat, f"{mod}/right_projection//weights", b),
                _get_block_param(flat, f"{mod}/left_gate//weights", b),
                _get_block_param(flat, f"{mod}/right_gate//weights", b),
            ],
            axis=1,
        )
        b_pg4 = np.concatenate(
            [
                _get_block_param(flat, f"{mod}/left_projection//bias", b),
                _get_block_param(flat, f"{mod}/right_projection//bias", b),
                _get_block_param(flat, f"{mod}/left_gate//bias", b),
                _get_block_param(flat, f"{mod}/right_gate//bias", b),
            ],
            axis=0,
        )
        in_norm = "layer_norm_input"
        c_norm = "center_layer_norm"

    _put_bf16(bf16_slab, b_local, f"{out_prefix}_w_pg4", w_pg4)
    _put_bf16(bf16_slab, b_local, f"{out_prefix}_b_pg4", b_pg4)
    _put_bf16(bf16_slab, b_local, f"{out_prefix}_w_o", _get_block_param(flat, f"{mod}/output_projection//weights", b))
    _put_bf16(bf16_slab, b_local, f"{out_prefix}_w_go", _get_block_param(flat, f"{mod}/gating_linear//weights", b))
    _put_f32(f32_slab, b_local, f"{out_prefix}_in_ln_s", _get_block_param(flat, f"{mod}/{in_norm}//scale", b))
    _put_f32(f32_slab, b_local, f"{out_prefix}_in_ln_o", _get_block_param(flat, f"{mod}/{in_norm}//offset", b))
    _put_f32(f32_slab, b_local, f"{out_prefix}_c_ln_s", _get_block_param(flat, f"{mod}/{c_norm}//scale", b))
    _put_f32(f32_slab, b_local, f"{out_prefix}_c_ln_o", _get_block_param(flat, f"{mod}/{c_norm}//offset", b))
    _put_f32(f32_slab, b_local, f"{out_prefix}_b_o", _get_block_param(flat, f"{mod}/output_projection//bias", b))
    _put_f32(f32_slab, b_local, f"{out_prefix}_b_go", _get_block_param(flat, f"{mod}/gating_linear//bias", b))


def _pack_pair_stack_block(
    flat: dict[str, np.ndarray],
    bf16_slab: np.ndarray,
    f32_slab: np.ndarray,
    b: int,
    b_local: int,
    q_scale_bf16: np.float32,
) -> None:
    """Pack the shared pair-stack slots (TriMulOut, TriMulIn, TriAttnStart, TriAttnEnd, PairTrans)."""
    _pack_trimul_block(flat, bf16_slab, f32_slab, b, b_local, "triangle_multiplication_outgoing", "tm_out")
    _pack_trimul_block(flat, bf16_slab, f32_slab, b, b_local, "triangle_multiplication_incoming", "tm_in")

    _put_bf16(
        bf16_slab,
        b_local,
        "ta_start_feat_2d_w",
        _get_block_param(flat, "triangle_attention_starting_node//feat_2d_weights", b),
    )
    _put_f32(
        f32_slab,
        b_local,
        "ta_start_ln_s",
        _get_block_param(flat, "triangle_attention_starting_node/query_norm//scale", b),
    )
    _put_f32(
        f32_slab,
        b_local,
        "ta_start_ln_o",
        _get_block_param(flat, "triangle_attention_starting_node/query_norm//offset", b),
    )
    _pack_attn_block(
        flat,
        bf16_slab,
        f32_slab,
        b,
        b_local,
        "triangle_attention_starting_node",
        "ta_start",
        c_in=C_Z,
        n_head=H_TRI,
        d_head=D_TRI,
        prescale_q=True,
        q_scale_bf16=q_scale_bf16,
    )

    _put_bf16(
        bf16_slab,
        b_local,
        "ta_end_feat_2d_w",
        _get_block_param(flat, "triangle_attention_ending_node//feat_2d_weights", b),
    )
    _put_f32(
        f32_slab,
        b_local,
        "ta_end_ln_s",
        _get_block_param(flat, "triangle_attention_ending_node/query_norm//scale", b),
    )
    _put_f32(
        f32_slab,
        b_local,
        "ta_end_ln_o",
        _get_block_param(flat, "triangle_attention_ending_node/query_norm//offset", b),
    )
    _pack_attn_block(
        flat,
        bf16_slab,
        f32_slab,
        b,
        b_local,
        "triangle_attention_ending_node",
        "ta_end",
        c_in=C_Z,
        n_head=H_TRI,
        d_head=D_TRI,
        prescale_q=True,
        q_scale_bf16=q_scale_bf16,
    )

    _put_f32(f32_slab, b_local, "pair_trans_ln_s", _get_block_param(flat, "pair_transition/input_layer_norm//scale", b))
    _put_f32(f32_slab, b_local, "pair_trans_ln_o", _get_block_param(flat, "pair_transition/input_layer_norm//offset", b))
    _put_bf16(bf16_slab, b_local, "pair_trans_w1", _get_block_param(flat, "pair_transition/transition1//weights", b))
    _put_bf16(bf16_slab, b_local, "pair_trans_b1", _get_block_param(flat, "pair_transition/transition1//bias", b))
    _put_bf16(bf16_slab, b_local, "pair_trans_w2", _get_block_param(flat, "pair_transition/transition2//weights", b))
    _put_bf16(bf16_slab, b_local, "pair_trans_b2", _get_block_param(flat, "pair_transition/transition2//bias", b))


def _is_jax_tracer_obj(x: Any) -> bool:
    if x is None:
        return False
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        for mod in (getattr(jax_mod, "core", None), getattr(getattr(jax_mod, "extend", None), "core", None)):
            tcls = getattr(mod, "Tracer", None) if mod is not None else None
            if isinstance(tcls, type) and isinstance(x, tcls):
                return True
    cls = type(x)
    mod_name = getattr(cls, "__module__", "") or ""
    cls_name = getattr(cls, "__name__", "") or ""
    return (mod_name == "jax" or mod_name.startswith("jax.")) and "Tracer" in cls_name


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


_FROZEN_SLAB_GUARD_JAX: Any = None
_FROZEN_SLAB_GUARD_FN: Any = None


def _is_symbolic_zero_tangent(t: Any, jax_mod: Any) -> bool:
    """Return True if *t* is a JAX symbolic zero tangent."""
    if t is None:
        return True
    cd = getattr(jax_mod, "custom_derivatives", None)
    sz_cls = getattr(cd, "SymbolicZero", None) if cd is not None else None
    if isinstance(sz_cls, type) and isinstance(t, sz_cls):
        return True
    interp = getattr(jax_mod, "interpreters", None)
    ad_mod = getattr(interp, "ad", None) if interp is not None else None
    z_cls = getattr(ad_mod, "Zero", None) if ad_mod is not None else None
    if isinstance(z_cls, type) and isinstance(t, z_cls):
        return True
    cls = type(t)
    mod_name = getattr(cls, "__module__", "") or ""
    cls_name = getattr(cls, "__name__", "") or ""
    return (mod_name == "jax" or mod_name.startswith("jax.")) and cls_name in ("SymbolicZero", "Zero")


def _is_real_jax_value(x: Any, jax_mod: Any) -> bool:
    """Return True when *x* is a real JAX Array or Tracer instance for *jax_mod*."""
    if x is None:
        return False
    arr_cls = getattr(jax_mod, "Array", None)
    if isinstance(arr_cls, type) and isinstance(x, arr_cls):
        return True
    for mod in (getattr(jax_mod, "core", None), getattr(getattr(jax_mod, "extend", None), "core", None)):
        tcls = getattr(mod, "Tracer", None) if mod is not None else None
        if isinstance(tcls, type) and isinstance(x, tcls):
            return True
    return False


def _get_frozen_weight_slab_guard(jax_mod: Any) -> Any:
    """Build or return a cached ``@jax.custom_jvp`` identity guard for frozen weight slabs."""
    global _FROZEN_SLAB_GUARD_JAX, _FROZEN_SLAB_GUARD_FN
    if jax_mod is _FROZEN_SLAB_GUARD_JAX and _FROZEN_SLAB_GUARD_FN is not None:
        return _FROZEN_SLAB_GUARD_FN
    custom_jvp = getattr(jax_mod, "custom_jvp", None)
    if not callable(custom_jvp):
        return None

    @custom_jvp
    def _frozen_weight_slab_guard(slab: Any) -> Any:
        return slab

    def _frozen_weight_slab_guard_jvp(primals: Any, tangents: Any) -> tuple[Any, Any]:
        (slab,), (d_slab,) = primals, tangents
        if not _is_symbolic_zero_tangent(d_slab, jax_mod):
            raise ValueError(
                "Metal AF2 native backward requires frozen weight slabs (no weight gradients)"
            )
        return slab, d_slab

    try:
        _frozen_weight_slab_guard.defjvp(_frozen_weight_slab_guard_jvp, symbolic_zeros=True)
    except TypeError:
        return None
    _FROZEN_SLAB_GUARD_JAX = jax_mod
    _FROZEN_SLAB_GUARD_FN = _frozen_weight_slab_guard
    return _frozen_weight_slab_guard


def _guard_frozen_weight_slab(slab: Any) -> Any:
    """Pass *slab* through with zero runtime ops, raising if differentiated wrt it.

    Uses a cached ``@jax.custom_jvp`` identity with ``symbolic_zeros=True`` so
    staged ``jax.grad(jax.jit(f))(weights)`` raises ``ValueError`` while
    ``jax.jit(jax.value_and_grad(loss, argnums=0))(x, weights)`` succeeds with
    zero overhead. Gracefully no-ops when JAX is absent or *slab* is a mock/non-JAX value.
    """
    if slab is None:
        return slab
    jax_mod = jax if jax is not None else sys.modules.get("jax")
    if jax_mod is None or not _is_real_jax_value(slab, jax_mod):
        return slab
    guard_fn = _get_frozen_weight_slab_guard(jax_mod)
    if guard_fn is None:
        return slab
    return guard_fn(slab)


def tree_has_tracer(tree: Any, *, ad_only: bool = False) -> bool:
    """Return True if any leaf in *tree* is a JAX tracer (or AD tracer when *ad_only*)."""
    pred = _is_ad_tracer_obj if ad_only else _is_jax_tracer_obj
    if tree is None:
        return False
    if isinstance(tree, Mapping):
        return any(tree_has_tracer(v, ad_only=ad_only) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return any(tree_has_tracer(v, ad_only=ad_only) for v in tree)
    return pred(tree)


def _dtype_is_bf16(arr: Any) -> bool:
    dt = getattr(arr, "dtype", None)
    if dt is None:
        return False
    name = getattr(dt, "name", None)
    return str(name if name is not None else dt).strip().lower() == "bfloat16" or "bfloat16" in str(dt).lower()


def validate_evo_trunk_shapes(
    msa_act: Any,
    pair_act: Any,
    *,
    pair_only: bool = False,
    num_blocks: int = 48,
    bf16_slab: Any = None,
    f32_slab: Any = None,
    max_s: int = 8,
    max_blocks: int = 48,
) -> tuple[bool, str]:
    """Validate fixed AF2 Evoformer / ExtraMSA shapes, BF16 dtypes, and slab sizes."""
    nb = int(num_blocks)
    if nb < 1 or nb > int(max_blocks):
        return False, f"num_blocks={nb}"
    if pair_act is None or not hasattr(pair_act, "shape"):
        return False, "missing_pair_act"
    p_shape = tuple(int(d) for d in pair_act.shape)
    if len(p_shape) != 3:
        return False, f"pair_rank={len(p_shape)}"
    l1, l2, c_z = p_shape
    if l1 < 1 or l2 != l1:
        return False, f"pair_spatial={p_shape[:2]}"
    if c_z != C_Z:
        return False, f"c_z={c_z}"
    if not _dtype_is_bf16(pair_act):
        return False, f"pair_dtype={getattr(pair_act, 'dtype', None)}"
    if not pair_only:
        if msa_act is None or not hasattr(msa_act, "shape"):
            return False, "missing_msa_act"
        m_shape = tuple(int(d) for d in msa_act.shape)
        if len(m_shape) != 3:
            return False, f"msa_rank={len(m_shape)}"
        s_dim, ml_dim, c_m = m_shape
        if s_dim < 1 or s_dim > int(max_s):
            return False, f"n_msa={s_dim}"
        if ml_dim != l1:
            return False, f"msa_len_mismatch={ml_dim}!={l1}"
        if c_m != C_M:
            return False, f"c_m={c_m}"
        if not _dtype_is_bf16(msa_act):
            return False, f"msa_dtype={getattr(msa_act, 'dtype', None)}"
    if bf16_slab is not None and hasattr(bf16_slab, "shape"):
        exp_bf16 = nb * BF16_BLOCK_STRIDE
        if len(bf16_slab.shape) != 1 or int(bf16_slab.shape[0]) != exp_bf16:
            return False, f"bf16_slab_shape={tuple(bf16_slab.shape)}_expected=({exp_bf16},)"
    if f32_slab is not None and hasattr(f32_slab, "shape"):
        exp_f32 = nb * F32_BLOCK_STRIDE
        if len(f32_slab.shape) != 1 or int(f32_slab.shape[0]) != exp_f32:
            return False, f"f32_slab_shape={tuple(f32_slab.shape)}_expected=({exp_f32},)"
    return True, "ok"


def pack_evoformer_weights(
    params: Mapping[str, Any],
    *,
    num_blocks: int = 48,
    start_block: int = 0,
    prefix: str = DEFAULT_EVO_PREFIX,
    as_jax: bool = True,
) -> tuple[Any, Any]:
    """Pack AF2 stacked Evoformer weights into flat BF16 & F32 slabs.

    Args:
      params: Flat NPZ dict (e.g. ``np.load('params_model_1_multimer_v3.npz')``) or
        Haiku / nested params dictionary.
      num_blocks: Number of blocks to pack (e.g. 1, 4, or 48).
      start_block: Starting block index inside the stacked checkpoint.
      prefix: Parameter key prefix for ``evoformer_iteration``.
      as_jax: When True, return ``(jnp.ndarray, jnp.ndarray)`` on active device.

    Returns:
      ``(bf16_weight_slab, f32_weight_slab)`` of shapes
      ``(num_blocks * BF16_BLOCK_STRIDE,)`` and ``(num_blocks * F32_BLOCK_STRIDE,)``.
    """
    if tree_has_tracer(params, ad_only=False):
        raise ValueError(
            "Cannot pack traced Evoformer parameters into static host slabs; weights must be concrete/frozen."
        )
    flat = _flatten_evoformer_params(params, prefix=prefix)
    if not flat:
        raise ValueError(f"No Evoformer parameters found under prefix {prefix!r}")

    _ensure_ml_dtypes()
    bf16_slab = np.zeros((num_blocks * BF16_BLOCK_STRIDE,), dtype=ml_dtypes.bfloat16)
    f32_slab = np.zeros((num_blocks * F32_BLOCK_STRIDE,), dtype=np.float32)
    q_scale_bf16 = np.float32(np.float32(D_MSA ** -0.5).astype(ml_dtypes.bfloat16))

    for b_local in range(num_blocks):
        b = start_block + b_local

        # 1. OuterProductMean
        opm_w_lr = np.concatenate(
            [
                _get_block_param(flat, "outer_product_mean/left_projection//weights", b),
                _get_block_param(flat, "outer_product_mean/right_projection//weights", b),
            ],
            axis=1,
        )
        opm_b_lr = np.concatenate(
            [
                _get_block_param(flat, "outer_product_mean/left_projection//bias", b),
                _get_block_param(flat, "outer_product_mean/right_projection//bias", b),
            ],
            axis=0,
        )
        # output_w [32_l, 32_r, 128] -> [32_r, 32_l * 128]
        opm_out_w_ecf = np.transpose(
            _get_block_param(flat, "outer_product_mean//output_w", b), (1, 0, 2)
        ).reshape((C_OPM, C_OPM * C_Z))
        _put_bf16(bf16_slab, b_local, "opm_w_lr", opm_w_lr)
        _put_bf16(bf16_slab, b_local, "opm_out_w_ecf", opm_out_w_ecf)
        _put_f32(f32_slab, b_local, "opm_ln_s", _get_block_param(flat, "outer_product_mean/layer_norm_input//scale", b))
        _put_f32(f32_slab, b_local, "opm_ln_o", _get_block_param(flat, "outer_product_mean/layer_norm_input//offset", b))
        _put_f32(f32_slab, b_local, "opm_b_lr", opm_b_lr)
        _put_f32(f32_slab, b_local, "opm_b_out", _get_block_param(flat, "outer_product_mean//output_b", b))

        # 2. MSARowAttentionWithPairBias
        _put_bf16(
            bf16_slab,
            b_local,
            "msa_row_feat_2d_w",
            _get_block_param(flat, "msa_row_attention_with_pair_bias//feat_2d_weights", b),
        )
        _put_f32(
            f32_slab,
            b_local,
            "msa_row_qln_s",
            _get_block_param(flat, "msa_row_attention_with_pair_bias/query_norm//scale", b),
        )
        _put_f32(
            f32_slab,
            b_local,
            "msa_row_qln_o",
            _get_block_param(flat, "msa_row_attention_with_pair_bias/query_norm//offset", b),
        )
        _put_f32(
            f32_slab,
            b_local,
            "msa_row_zln_s",
            _get_block_param(flat, "msa_row_attention_with_pair_bias/feat_2d_norm//scale", b),
        )
        _put_f32(
            f32_slab,
            b_local,
            "msa_row_zln_o",
            _get_block_param(flat, "msa_row_attention_with_pair_bias/feat_2d_norm//offset", b),
        )
        _pack_attn_block(
            flat,
            bf16_slab,
            f32_slab,
            b,
            b_local,
            "msa_row_attention_with_pair_bias",
            "msa_row",
            c_in=C_M,
            n_head=H_MSA,
            d_head=D_MSA,
            prescale_q=True,
            q_scale_bf16=q_scale_bf16,
        )

        # 3. MSAColumnAttention (keep q unscaled for exact S=2 FP32 scaling)
        _put_f32(f32_slab, b_local, "msa_col_qln_s", _get_block_param(flat, "msa_column_attention/query_norm//scale", b))
        _put_f32(f32_slab, b_local, "msa_col_qln_o", _get_block_param(flat, "msa_column_attention/query_norm//offset", b))
        _pack_attn_block(
            flat,
            bf16_slab,
            f32_slab,
            b,
            b_local,
            "msa_column_attention",
            "msa_col",
            c_in=C_M,
            n_head=H_MSA,
            d_head=D_MSA,
            prescale_q=False,
            q_scale_bf16=q_scale_bf16,
        )

        # 4. MSATransition
        _put_f32(f32_slab, b_local, "msa_trans_ln_s", _get_block_param(flat, "msa_transition/input_layer_norm//scale", b))
        _put_f32(f32_slab, b_local, "msa_trans_ln_o", _get_block_param(flat, "msa_transition/input_layer_norm//offset", b))
        _put_bf16(bf16_slab, b_local, "msa_trans_w1", _get_block_param(flat, "msa_transition/transition1//weights", b))
        _put_bf16(bf16_slab, b_local, "msa_trans_b1", _get_block_param(flat, "msa_transition/transition1//bias", b))
        _put_bf16(bf16_slab, b_local, "msa_trans_w2", _get_block_param(flat, "msa_transition/transition2//weights", b))
        _put_bf16(bf16_slab, b_local, "msa_trans_b2", _get_block_param(flat, "msa_transition/transition2//bias", b))

        # 5-9. Shared pair stack
        _pack_pair_stack_block(flat, bf16_slab, f32_slab, b, b_local, q_scale_bf16)

    if as_jax:
        _ensure_jax()
        return jnp.asarray(bf16_slab), jnp.asarray(f32_slab)
    return bf16_slab, f32_slab


def pack_extra_msa_weights(
    params: Mapping[str, Any],
    *,
    num_blocks: int = 4,
    start_block: int = 0,
    prefix: str = DEFAULT_EXTRA_MSA_PREFIX,
    as_jax: bool = True,
) -> tuple[Any, Any]:
    """Pack the 4-block ExtraMSA pair-only stack into the exact shared Evoformer slab layout.

    Reuses ``BF16_BLOCK_STRIDE`` / ``F32_BLOCK_STRIDE`` with zero new stride math:
    only ``opm_b_out`` (for the ``output_b / 1e-3`` zero-MSA residual) and the 5 pair
    submodules (``tm_out``, ``tm_in``, ``ta_start``, ``ta_end``, ``pair_trans``) are
    populated; dead MSA slots remain zero-initialized.
    """
    if tree_has_tracer(params, ad_only=False):
        raise ValueError(
            "Cannot pack traced ExtraMSA parameters into static host slabs; weights must be concrete/frozen."
        )
    flat = _flatten_evoformer_params(params, prefix=prefix)
    if not flat:
        raise ValueError(f"No ExtraMSA parameters found under prefix {prefix!r}")

    _ensure_ml_dtypes()
    bf16_slab = np.zeros((num_blocks * BF16_BLOCK_STRIDE,), dtype=ml_dtypes.bfloat16)
    f32_slab = np.zeros((num_blocks * F32_BLOCK_STRIDE,), dtype=np.float32)
    q_scale_bf16 = np.float32(np.float32(D_TRI ** -0.5).astype(ml_dtypes.bfloat16))

    for b_local in range(num_blocks):
        b = start_block + b_local
        _put_f32(f32_slab, b_local, "opm_b_out", _get_block_param(flat, "outer_product_mean//output_b", b))
        _pack_pair_stack_block(flat, bf16_slab, f32_slab, b, b_local, q_scale_bf16)

    if as_jax:
        _ensure_jax()
        return jnp.asarray(bf16_slab), jnp.asarray(f32_slab)
    return bf16_slab, f32_slab


def is_extra_mask_proven_empty(extra_msa_mask: Any, *, proven_empty: bool = False) -> bool:
    """Return True only when ``extra_msa_mask`` is host-proven empty or statically zero-sized.

    Never accepts arbitrary JAX tracers without an explicit host-validated
    ``proven_empty=True`` proof from the caller.
    """
    if proven_empty:
        return True
    if extra_msa_mask is None:
        return False
    shape = getattr(extra_msa_mask, "shape", None)
    if shape is not None and len(shape) >= 1:
        try:
            if any(int(d) == 0 for d in shape):
                return True
        except (TypeError, ValueError):
            pass
    if sys.modules.get("jax") is not None:
        _ensure_jax()
        if isinstance(extra_msa_mask, jax.core.Tracer):
            return False
    try:
        arr = np.asarray(extra_msa_mask)
    except Exception:
        return False
    return not bool(np.any(arr != 0))


def validate_empty_extra_msa_mask(extra_msa_mask: Any, *, proven_empty: bool = False) -> None:
    """Reject non-zero or unproven traced ``extra_msa_mask`` before ``pair_only=True`` dispatch."""
    if proven_empty:
        return
    shape = getattr(extra_msa_mask, "shape", None)
    if shape is not None and len(shape) >= 1:
        try:
            if any(int(d) == 0 for d in shape):
                return
        except (TypeError, ValueError):
            pass
    if sys.modules.get("jax") is not None:
        _ensure_jax()
        if isinstance(extra_msa_mask, jax.core.Tracer):
            raise ValueError(
                "Cannot prove traced extra_msa_mask is empty for pair_only=True dispatch; "
                "decline or pass proven_empty=True only after host validation."
            )
    arr = np.asarray(extra_msa_mask)
    if bool(np.any(arr != 0)):
        raise ValueError(
            "Native ExtraMSA pair_only=True requires all-zero extra_msa_mask "
            f"(got {int(np.count_nonzero(arr))} non-zero entries)."
        )


def _raw_u32_key(key: jax.Array) -> jax.Array:
    _ensure_jax()
    if hasattr(jax.random, "key_data"):
        try:
            kd = jax.random.key_data(key)
            if kd.dtype == jnp.uint32 and kd.shape == (2,):
                return kd
        except Exception:
            pass
    return jnp.asarray(key, dtype=jnp.uint32).reshape((2,))


def _as_use_dropout_u8(use_dropout: bool | np.bool_ | jax.Array) -> jax.Array:
    """Convert Python bool or traced JAX bool/scalar into ``uint8[1]``."""
    _ensure_jax()
    return jnp.reshape(jnp.asarray(use_dropout, dtype=jnp.uint8), (1,))


ENV_UNBATCHED_MASKS = "TC2_METAL_UNBATCHED_MASKS"
ENV_NATIVE_RNG_PACK = "TC2_METAL_NATIVE_RNG_PACK"


def _unbatched_masks_enabled() -> bool:
    """Default-ON passthrough for unbatched (Tm=1) masks; opt-out via TC2_METAL_UNBATCHED_MASKS=0."""
    return get_metal_env(ENV_UNBATCHED_MASKS, default="1").strip().lower() not in _FALSE_VALUES


def _jax_config_value(name: str, default: Any) -> Any:
    """Safely read a JAX config flag across JAX versions where ``jax.config`` may be absent."""
    cfg = getattr(jax, "config", None)
    if cfg is None:
        try:
            from jax import config as _jax_cfg  # noqa: PLC0415

            cfg = _jax_cfg
        except Exception:
            return default
    return getattr(cfg, name, default)


def _is_threefry2x32_key(root_key: jax.Array) -> bool:
    """Return True iff ``root_key`` uses the ``threefry2x32`` PRNG implementation."""
    _ensure_jax()
    dtypes_mod = getattr(jax, "dtypes", None)
    if dtypes_mod is None:
        import jax.dtypes as dtypes_mod  # noqa: PLC0415

    if dtypes_mod.issubdtype(root_key.dtype, dtypes_mod.prng_key):
        return str(jax.random.key_impl(root_key)) == "threefry2x32"
    return str(_jax_config_value("jax_default_prng_impl", "threefry2x32")) == "threefry2x32"


def _native_rng_pack_enabled(root_key: jax.Array | None = None) -> bool:
    """Default-ON native 1-dispatch RNG packer when CAP_M8_POOL_RNG & threefry2x32 partitionable."""
    if is_metal_disabled() or get_metal_env(ENV_NATIVE_RNG_PACK, default="1").strip().lower() in _FALSE_VALUES:
        return False
    _ensure_jax()
    if not bool(_jax_config_value("jax_threefry_partitionable", True)):
        return False
    if root_key is not None and not _is_threefry2x32_key(root_key):
        return False
    from . import _accel_metal

    if not _accel_metal.is_metal_backend():
        return False
    return bool(_accel_metal.metal_plugin_capabilities_v2() & _accel_metal.CAP_M8_POOL_RNG)


@functools.lru_cache(maxsize=32)
def _make_pack_evo_rng_keys_prim(num_blocks: int, num_subkeys_per_block: int):
    """1-dispatch native ``metaljax_pack_evo_rng_keys`` FFI primitive with ``custom_vmap``."""
    _ensure_jax()

    def _call(key_u32: jax.Array) -> tuple[jax.Array, jax.Array]:
        lead = key_u32.shape[:-1]
        return _ffi_call(
            "metaljax_pack_evo_rng_keys",
            (
                jax.ShapeDtypeStruct((*lead, num_blocks, num_subkeys_per_block, 2), jnp.uint32),
                jax.ShapeDtypeStruct((*lead, 2), jnp.uint32),
            ),
            key_u32,
            num_blocks=int(num_blocks),
            num_subkeys_per_block=int(num_subkeys_per_block),
        )

    @jax.custom_batching.custom_vmap
    def _prim(key_u32: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _call(key_u32)

    @_prim.def_vmap
    def _prim_vmap(axis_size, in_batched, key_u32):
        (b_key,) = in_batched
        if not b_key:
            outs = _call(key_u32)
            return outs, (False, False)
        key_b = _prepare_batched_arg(key_u32, 0, axis_size, name="root_key")
        outs = _call(key_b)
        return outs, (True, True)

    return _prim


def pack_evoformer_rng_keys(
    root_key: jax.Array | None,
    *,
    num_blocks: int = 48,
    use_dropout: bool | np.bool_ | jax.Array = True,
) -> tuple[jax.Array, jax.Array]:
    """Pre-split Haiku SafeKey carry into exact ``[num_blocks, 10, 2]`` uint32 table.

    Matches ``layer_stack``'s 2-way split per block followed by
    ``EvoformerIteration``'s 10-way split. Handles both static Python booleans
    and traced JAX booleans inside ``jax.jit``.
    Uses 1-dispatch ``metaljax_pack_evo_rng_keys`` via ``jax.lax.platform_dependent``
    when lowering for Metal with ``CAP_M8_POOL_RNG``, ``jax_threefry_partitionable=True``,
    and ``threefry2x32`` keys (opt-out via ``TC2_METAL_NATIVE_RNG_PACK=0``).
    Returns ``(rng_keys_table, final_carry_key)``.
    """
    _ensure_jax()
    is_static_bool = isinstance(use_dropout, (bool, np.bool_))
    if is_static_bool and bool(use_dropout) and root_key is None:
        raise ValueError("root_key must be provided when use_dropout=True")
    if is_static_bool and not bool(use_dropout):
        zeros = jnp.zeros((num_blocks, 10, 2), dtype=jnp.uint32)
        carry = _raw_u32_key(root_key) if root_key is not None else jnp.zeros((2,), dtype=jnp.uint32)
        return zeros, carry

    if root_key is None:
        raise ValueError("root_key must be provided when use_dropout is enabled or dynamic")

    def _split_all(rk: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _step(carry_key: jax.Array, _):
            next_carry, iter_key = jax.random.split(carry_key, 2)
            splits = jax.random.split(iter_key, 10)
            return next_carry, jax.vmap(_raw_u32_key)(splits)

        final_carry, table = jax.lax.scan(_step, rk, xs=None, length=num_blocks)
        return table.astype(jnp.uint32), _raw_u32_key(final_carry)

    def _split_carry_only(rk: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _step(carry_key: jax.Array, _):
            next_carry, _iter_key = jax.random.split(carry_key, 2)
            return next_carry, None

        final_carry, _ = jax.lax.scan(_step, rk, xs=None, length=num_blocks)
        return jnp.zeros((num_blocks, 10, 2), dtype=jnp.uint32), _raw_u32_key(final_carry)

    if _native_rng_pack_enabled(root_key):
        if int(num_blocks) <= 0:
            return jnp.zeros((0, 10, 2), dtype=jnp.uint32), _raw_u32_key(root_key)
        pack_prim = _make_pack_evo_rng_keys_prim(int(num_blocks), 10)

        def _split_all_metal(rk: jax.Array) -> tuple[jax.Array, jax.Array]:
            return pack_prim(_raw_u32_key(rk))

        if is_static_bool:
            return jax.lax.platform_dependent(
                root_key,
                metal=_split_all_metal,
                default=_split_all,
            )

        def _dyn_metal(rk: jax.Array, ud: jax.Array) -> tuple[jax.Array, jax.Array]:
            # Single dispatch avoids cond branching; final carry is identical for both branches.
            table, carry = _split_all_metal(rk)
            return jnp.where(ud, table, jnp.zeros_like(table)), carry

        def _dyn_fallback(rk: jax.Array, ud: jax.Array) -> tuple[jax.Array, jax.Array]:
            return jax.lax.cond(ud, _split_all, _split_carry_only, rk)

        return jax.lax.platform_dependent(
            root_key,
            jnp.reshape(jnp.asarray(use_dropout, dtype=jnp.bool_), ()),
            metal=_dyn_metal,
            default=_dyn_fallback,
        )

    if is_static_bool:
        return _split_all(root_key)

    return jax.lax.cond(
        jnp.reshape(jnp.asarray(use_dropout, dtype=jnp.bool_), ()),
        _split_all,
        _split_carry_only,
        root_key,
    )


def _f32_bits_int(val: float) -> np.uint32:
    return np.uint32(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _ffi_call(target: str, result_shape_dtypes: Any, *args: Any, **kwargs: Any) -> Any:
    """Thin indirection around ``jax.ffi.ffi_call`` (no ``vmap_method='sequential'``)."""
    _ensure_jax()
    return jax.ffi.ffi_call(target, result_shape_dtypes)(*args, **kwargs)


def _prepare_batched_arg(
    val: jax.Array,
    axis: int | None,
    axis_size: int,
    *,
    name: str,
) -> jax.Array:
    _ensure_jax()
    if axis is None:
        return jnp.broadcast_to(val[None, ...], (axis_size,) + val.shape)
    if axis != 0:
        return jnp.moveaxis(val, axis, 0)
    if int(val.shape[0]) != int(axis_size):
        raise ValueError(f"{name} batch dim {val.shape[0]} != axis_size {axis_size}")
    return val


@functools.lru_cache(maxsize=64)
def _make_evo_trunk_t0_legacy_prim(
    num_blocks: int,
    dropout_rate_msa_bits: int,
    dropout_rate_pair_bits: int,
    use_dropout_static: int,
    eps_bits: int,
):
    """Legacy 7-input M3-0 T0 FFI wrapper (caps=0x4000, T=1, opm_first=True, pair_only=False)."""
    _ensure_jax()
    def _legacy_op(
        msa_act: jax.Array,
        pair_act: jax.Array,
        msa_mask: jax.Array,
        pair_mask: jax.Array,
        bf16_weight_slab: jax.Array,
        f32_weight_slab: jax.Array,
        rng_keys: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        if msa_act.ndim != 3 or pair_act.ndim != 3:
            raise NotImplementedError(
                "Legacy caps=0x4000 EvoTrunk T0 supports T=1 (rank-3) only; "
                "upgrade to caps=0x8000 for native batched vmap."
            )
        return _ffi_call(
            "metaljax_evo_trunk_t0_fwd",
            (
                jax.ShapeDtypeStruct(msa_act.shape, msa_act.dtype),
                jax.ShapeDtypeStruct(pair_act.shape, pair_act.dtype),
            ),
            msa_act,
            pair_act,
            msa_mask,
            pair_mask,
            bf16_weight_slab,
            f32_weight_slab,
            rng_keys,
            num_blocks=int(num_blocks),
            dropout_rate_msa_bits=np.uint32(dropout_rate_msa_bits),
            dropout_rate_pair_bits=np.uint32(dropout_rate_pair_bits),
            use_dropout=1 if use_dropout_static else 0,
            eps_bits=np.uint32(eps_bits),
        )

    return _legacy_op


def metal_evo_trunk_t0_fwd(
    msa_act: jax.Array,
    pair_act: jax.Array,
    msa_mask: jax.Array,
    pair_mask: jax.Array,
    bf16_weight_slab: jax.Array,
    f32_weight_slab: jax.Array,
    rng_keys: jax.Array,
    *,
    num_blocks: int = 48,
    dropout_rate_msa: float = 0.15,
    dropout_rate_pair: float = 0.25,
    use_dropout: bool | np.bool_ | jax.Array = False,
    eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Invoke legacy 7-input ``metaljax_evo_trunk_t0_fwd`` (caps 0x4000, T=1, opm_first=True).

    Accepts either a Python bool or a traced JAX boolean for ``use_dropout``.
    """
    _ensure_jax()
    msa_bits = int(_f32_bits_int(dropout_rate_msa))
    pair_bits = int(_f32_bits_int(dropout_rate_pair))
    eps_bits = int(_f32_bits_int(eps))

    if isinstance(use_dropout, (bool, np.bool_)):
        prim = _make_evo_trunk_t0_legacy_prim(
            int(num_blocks), msa_bits, pair_bits, 1 if bool(use_dropout) else 0, eps_bits
        )
        return prim(
            msa_act, pair_act, msa_mask, pair_mask, bf16_weight_slab, f32_weight_slab, rng_keys
        )

    prim_true = _make_evo_trunk_t0_legacy_prim(int(num_blocks), msa_bits, pair_bits, 1, eps_bits)
    prim_false = _make_evo_trunk_t0_legacy_prim(int(num_blocks), msa_bits, pair_bits, 0, eps_bits)
    args = (msa_act, pair_act, msa_mask, pair_mask, bf16_weight_slab, f32_weight_slab, rng_keys)
    return jax.lax.cond(
        jnp.reshape(jnp.asarray(use_dropout, dtype=jnp.bool_), ()),
        lambda a: prim_true(*a),
        lambda a: prim_false(*a),
        args,
    )


@functools.lru_cache(maxsize=64)
def _make_evo_trunk_t0_ext_prim(
    num_blocks: int,
    dropout_rate_msa_bits: int,
    dropout_rate_pair_bits: int,
    eps_bits: int,
    pair_only: bool,
    opm_first: bool,
):
    """Extended 8-input T0 primitive with explicit ``custom_vmap`` (caps 0x8000)."""
    _ensure_jax()
    def _call(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        return _ffi_call(
            "metaljax_evo_trunk_t0_fwd",
            (
                jax.ShapeDtypeStruct(msa.shape, msa.dtype),
                jax.ShapeDtypeStruct(pair.shape, pair.dtype),
            ),
            msa,
            pair,
            msa_mask,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_dropout_u8,
            num_blocks=int(num_blocks),
            dropout_rate_msa_bits=np.uint32(dropout_rate_msa_bits),
            dropout_rate_pair_bits=np.uint32(dropout_rate_pair_bits),
            use_dropout=0,
            eps_bits=np.uint32(eps_bits),
            pair_only=1 if pair_only else 0,
            opm_first=1 if opm_first else 0,
        )

    @jax.custom_batching.custom_vmap
    def _prim(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        return _call(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8)

    @_prim.def_vmap
    def _prim_vmap(axis_size, in_batched, msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        b_msa, b_pair, b_mm, b_pm, b_bf16, b_f32, b_rng, b_ud = in_batched
        if b_bf16 or b_f32:
            raise ValueError("metal_evo_trunk_t0 requires unbatched shared bf16_slab and f32_slab")
        if b_ud:
            raise ValueError("metal_evo_trunk_t0 requires unbatched scalar use_dropout_u8[1]")
        msa_b = _prepare_batched_arg(msa, 0 if b_msa else None, axis_size, name="msa")
        pair_b = _prepare_batched_arg(pair, 0 if b_pair else None, axis_size, name="pair")
        keep_unbatched_masks = _unbatched_masks_enabled()
        mm_b = (
            _prepare_batched_arg(msa_mask, 0, axis_size, name="msa_mask")
            if b_mm
            else (msa_mask if keep_unbatched_masks else _prepare_batched_arg(msa_mask, None, axis_size, name="msa_mask"))
        )
        pm_b = (
            _prepare_batched_arg(pair_mask, 0, axis_size, name="pair_mask")
            if b_pm
            else (pair_mask if keep_unbatched_masks else _prepare_batched_arg(pair_mask, None, axis_size, name="pair_mask"))
        )
        rng_b = _prepare_batched_arg(rng_keys, 0 if b_rng else None, axis_size, name="rng_keys")
        outs = _call(msa_b, pair_b, mm_b, pm_b, bf16_slab, f32_slab, rng_b, use_dropout_u8)
        return outs, (True, True)

    return _prim


def metal_evo_trunk_t0(
    msa_act: jax.Array,
    pair_act: jax.Array,
    msa_mask: jax.Array,
    pair_mask: jax.Array,
    bf16_weight_slab: jax.Array,
    f32_weight_slab: jax.Array,
    rng_keys: jax.Array,
    use_dropout: bool | np.bool_ | jax.Array = False,
    *,
    num_blocks: int = 48,
    dropout_rate_msa: float = 0.15,
    dropout_rate_pair: float = 0.25,
    eps: float = 1e-5,
    pair_only: bool = False,
    opm_first: bool = True,
    caps: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Extended 8-input T0 forward call with dynamic ``use_dropout_u8`` and native ``custom_vmap``."""
    if caps is not None:
        if not caps_has_evo_trunk_grad(int(caps)):
            raise NotImplementedError(
                "Extended 8-input Metal EvoTrunk T0 requires caps & 0x8000 (CAP_FBC10_EVO_TRUNK_GRAD)."
            )
    else:
        from ._accel_metal import is_metal_backend, metal_plugin_capabilities

        if is_metal_backend() and not caps_has_evo_trunk_grad(int(metal_plugin_capabilities())):
            raise NotImplementedError(
                "Extended 8-input Metal EvoTrunk T0 requires caps & 0x8000 (CAP_FBC10_EVO_TRUNK_GRAD)."
            )
    _ensure_jax()
    prim = _make_evo_trunk_t0_ext_prim(
        int(num_blocks),
        int(_f32_bits_int(dropout_rate_msa)),
        int(_f32_bits_int(dropout_rate_pair)),
        int(_f32_bits_int(eps)),
        bool(pair_only),
        bool(opm_first),
    )
    ud_u8 = _as_use_dropout_u8(use_dropout)
    return prim(
        msa_act, pair_act, msa_mask, pair_mask, bf16_weight_slab, f32_weight_slab, rng_keys, ud_u8
    )


@functools.lru_cache(maxsize=64)
def _make_evo_trunk_grad_fwd_prim(
    num_blocks: int,
    requested_tier: int,
    pair_only: bool,
    opm_first: bool,
    consume_once: bool,
    dropout_rate_msa_bits: int,
    dropout_rate_pair_bits: int,
    eps_bits: int,
):
    """Differentiable forward FFI primitive (8 in -> 3 out) with explicit ``custom_vmap``."""
    _ensure_jax()
    def _call(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        return _ffi_call(
            "metaljax_evo_trunk_grad_fwd",
            (
                jax.ShapeDtypeStruct(msa.shape, msa.dtype),
                jax.ShapeDtypeStruct(pair.shape, pair.dtype),
                jax.ShapeDtypeStruct((2,), np.uint64),
            ),
            msa,
            pair,
            msa_mask,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_dropout_u8,
            num_blocks=int(num_blocks),
            requested_tier=int(requested_tier),
            pair_only=1 if pair_only else 0,
            opm_first=1 if opm_first else 0,
            consume_once=1 if consume_once else 0,
            dropout_rate_msa_bits=np.uint32(dropout_rate_msa_bits),
            dropout_rate_pair_bits=np.uint32(dropout_rate_pair_bits),
            eps_bits=np.uint32(eps_bits),
        )

    @jax.custom_batching.custom_vmap
    def _prim(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        return _call(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8)

    @_prim.def_vmap
    def _prim_vmap(axis_size, in_batched, msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        b_msa, b_pair, b_mm, b_pm, b_bf16, b_f32, b_rng, b_ud = in_batched
        if b_bf16 or b_f32:
            raise ValueError("metal_evo_trunk_grad requires unbatched shared bf16_slab and f32_slab")
        if b_ud:
            raise ValueError("metal_evo_trunk_grad requires unbatched scalar use_dropout_u8[1]")
        msa_b = _prepare_batched_arg(msa, 0 if b_msa else None, axis_size, name="msa")
        pair_b = _prepare_batched_arg(pair, 0 if b_pair else None, axis_size, name="pair")
        keep_unbatched_masks = _unbatched_masks_enabled()
        mm_b = (
            _prepare_batched_arg(msa_mask, 0, axis_size, name="msa_mask")
            if b_mm
            else (msa_mask if keep_unbatched_masks else _prepare_batched_arg(msa_mask, None, axis_size, name="msa_mask"))
        )
        pm_b = (
            _prepare_batched_arg(pair_mask, 0, axis_size, name="pair_mask")
            if b_pm
            else (pair_mask if keep_unbatched_masks else _prepare_batched_arg(pair_mask, None, axis_size, name="pair_mask"))
        )
        rng_b = _prepare_batched_arg(rng_keys, 0 if b_rng else None, axis_size, name="rng_keys")
        outs = _call(msa_b, pair_b, mm_b, pm_b, bf16_slab, f32_slab, rng_b, use_dropout_u8)
        # Single tape_token (uint64[2]) tracks the whole batched T invocation.
        return outs, (True, True, False)

    return _prim


@functools.lru_cache(maxsize=64)
def _make_evo_trunk_grad_bwd_prim(
    num_blocks: int,
    pair_only: bool,
    opm_first: bool,
    dropout_rate_msa_bits: int,
    dropout_rate_pair_bits: int,
    eps_bits: int,
):
    """Differentiable backward FFI primitive (9 in -> 2 out) with explicit ``custom_vmap``."""
    _ensure_jax()
    def _call(d_msa, d_pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token):
        return _ffi_call(
            "metaljax_evo_trunk_grad_bwd",
            (
                jax.ShapeDtypeStruct(d_msa.shape, d_msa.dtype),
                jax.ShapeDtypeStruct(d_pair.shape, d_pair.dtype),
            ),
            d_msa,
            d_pair,
            msa_mask,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_dropout_u8,
            tape_token,
            num_blocks=int(num_blocks),
            pair_only=1 if pair_only else 0,
            opm_first=1 if opm_first else 0,
            dropout_rate_msa_bits=np.uint32(dropout_rate_msa_bits),
            dropout_rate_pair_bits=np.uint32(dropout_rate_pair_bits),
            eps_bits=np.uint32(eps_bits),
        )

    @jax.custom_batching.custom_vmap
    def _prim(d_msa, d_pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token):
        return _call(d_msa, d_pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token)

    @_prim.def_vmap
    def _prim_vmap(axis_size, in_batched, d_msa, d_pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token):
        b_dm, b_dp, b_mm, b_pm, b_bf16, b_f32, b_rng, b_ud, b_tok = in_batched
        if b_bf16 or b_f32:
            raise ValueError("metal_evo_trunk_grad_bwd requires unbatched shared bf16_slab and f32_slab")
        if b_ud or b_tok:
            raise ValueError("metal_evo_trunk_grad_bwd requires unbatched use_dropout_u8[1] and tape_token[2]")
        dm_b = _prepare_batched_arg(d_msa, 0 if b_dm else None, axis_size, name="d_msa_out")
        dp_b = _prepare_batched_arg(d_pair, 0 if b_dp else None, axis_size, name="d_pair_out")
        keep_unbatched_masks = _unbatched_masks_enabled()
        mm_b = (
            _prepare_batched_arg(msa_mask, 0, axis_size, name="msa_mask")
            if b_mm
            else (msa_mask if keep_unbatched_masks else _prepare_batched_arg(msa_mask, None, axis_size, name="msa_mask"))
        )
        pm_b = (
            _prepare_batched_arg(pair_mask, 0, axis_size, name="pair_mask")
            if b_pm
            else (pair_mask if keep_unbatched_masks else _prepare_batched_arg(pair_mask, None, axis_size, name="pair_mask"))
        )
        rng_b = _prepare_batched_arg(rng_keys, 0 if b_rng else None, axis_size, name="rng_keys")
        outs = _call(dm_b, dp_b, mm_b, pm_b, bf16_slab, f32_slab, rng_b, use_dropout_u8, tape_token)
        return outs, (True, True)

    return _prim


@functools.lru_cache(maxsize=64)
def _make_evo_trunk_grad_vjp(
    num_blocks: int,
    requested_tier: int,
    pair_only: bool,
    opm_first: bool,
    consume_once: bool,
    dropout_rate_msa_bits: int,
    dropout_rate_pair_bits: int,
    eps_bits: int,
):
    """Build reusable ``@jax.custom_vjp`` wrapper for ``metal_evo_trunk_grad``."""
    _ensure_jax()
    t0_prim = _make_evo_trunk_t0_ext_prim(
        num_blocks, dropout_rate_msa_bits, dropout_rate_pair_bits, eps_bits, pair_only, opm_first
    )
    fwd_prim = _make_evo_trunk_grad_fwd_prim(
        num_blocks, requested_tier, pair_only, opm_first, consume_once,
        dropout_rate_msa_bits, dropout_rate_pair_bits, eps_bits,
    )
    bwd_prim = _make_evo_trunk_grad_bwd_prim(
        num_blocks, pair_only, opm_first,
        dropout_rate_msa_bits, dropout_rate_pair_bits, eps_bits,
    )

    @jax.custom_vjp
    def _op(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        # Primal uses 0 B-tape T0 automatically for rec0/val/mutate/stop_gradient.
        return t0_prim(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8)

    def _op_fwd(msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        msa_out, pair_out, tape_token = fwd_prim(
            msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8
        )
        res = (msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token)
        return (msa_out, pair_out), res

    def _op_bwd(res, cotangents):
        msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token = res
        d_msa_out, d_pair_out = cotangents
        d_msa_in, d_pair_in = bwd_prim(
            d_msa_out, d_pair_out, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token
        )
        return (d_msa_in, d_pair_in, None, None, None, None, None, None)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def metal_evo_trunk_grad(
    msa_act: jax.Array,
    pair_act: jax.Array,
    msa_mask: jax.Array,
    pair_mask: jax.Array,
    bf16_weight_slab: jax.Array,
    f32_weight_slab: jax.Array,
    rng_keys: jax.Array,
    use_dropout: bool | np.bool_ | jax.Array = False,
    *,
    num_blocks: int = 48,
    requested_tier: int | None = None,
    pair_only: bool = False,
    opm_first: bool = True,
    consume_once: bool = True,
    dropout_rate_msa: float = 0.15,
    dropout_rate_pair: float = 0.25,
    eps: float = 1e-5,
    weights_proven_frozen: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable native Metal Evoformer trunk (``caps & 0x8000``).

    Primal dispatches ``T0`` (0 B tape); reverse-mode AD dispatches
    ``metaljax_evo_trunk_grad_fwd`` + ``metaljax_evo_trunk_grad_bwd`` with
    explicit ``custom_vmap`` rules for single-call ``T=2, 4`` batching.
    Non-AD ``DynamicJaxprTracer`` slabs are accepted by default (matching
    explicit-API and ``jax.jit(value_and_grad(loss, argnums=0))`` callers);
    AD tracers and staged ``jax.grad(jax.jit(f))(weights)`` are rejected via
    ``ad_only=True`` plus ``_guard_frozen_weight_slab``.
    """
    del weights_proven_frozen
    _ensure_jax()
    slab_pair = (bf16_weight_slab, f32_weight_slab)
    if tree_has_tracer(slab_pair, ad_only=True):
        raise ValueError(
            "metal_evo_trunk_grad supports frozen weights only; weight slabs contain AD tracers."
        )
    bf16_weight_slab = _guard_frozen_weight_slab(bf16_weight_slab)
    f32_weight_slab = _guard_frozen_weight_slab(f32_weight_slab)
    tier = parse_trunk_tier() if requested_tier is None else int(requested_tier)
    if tier != _TIER_AUTO and tier not in _VALID_TIERS:
        raise ValueError(f"Invalid requested_tier={tier}; expected 0..4 or 255 ('auto')")
    op = _make_evo_trunk_grad_vjp(
        int(num_blocks),
        int(tier),
        bool(pair_only),
        bool(opm_first),
        bool(consume_once),
        int(_f32_bits_int(dropout_rate_msa)),
        int(_f32_bits_int(dropout_rate_pair)),
        int(_f32_bits_int(eps)),
    )
    ud_u8 = _as_use_dropout_u8(use_dropout)
    return op(
        msa_act, pair_act, msa_mask, pair_mask, bf16_weight_slab, f32_weight_slab, rng_keys, ud_u8
    )


def metal_evo_trunk_release_tape(tape_token: jax.Array) -> jax.Array:
    """Explicitly release a native Metal Evoformer tape handle (``uint64[2] -> uint8[1]``)."""
    _ensure_jax()
    return _ffi_call(
        "metaljax_evo_trunk_release_tape",
        jax.ShapeDtypeStruct((1,), jnp.uint8),
        tape_token,
    )


def parse_trunk_tier(env: Mapping[str, str] | None = None) -> int:
    """Parse ``TC2_METAL_TRUNK_TIER`` ('auto' -> 255, or integer 0..4)."""
    environ = os.environ if env is None else env
    raw = str(get_metal_env(ENV_TRUNK_TIER, default="") if env is None else (environ.get("AFM_METAL_TRUNK_TIER") or environ.get(ENV_TRUNK_TIER, ""))).strip().lower()
    if not raw or raw == "auto":
        return _TIER_AUTO
    try:
        tier = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_TRUNK_TIER}={raw!r}; expected 'auto' or an integer in 0..4."
        ) from exc
    if tier not in _VALID_TIERS:
        raise ValueError(
            f"Invalid {ENV_TRUNK_TIER}={tier}; expected 'auto' or an integer in 0..4."
        )
    return tier


def _plugin_caps(caps: int | None) -> int:
    if caps is not None:
        return int(caps)
    from ._accel_metal import metal_plugin_capabilities

    return int(metal_plugin_capabilities())


def native_trunk_t0_available(caps: int | None = None) -> bool:
    """Return True if the loaded MetalJAX plugin advertises kCapFbc9NativeTrunk (0x4000)."""
    return caps_has_native_trunk(_plugin_caps(caps))


def native_trunk_grad_available(caps: int | None = None) -> bool:
    """Return True if the loaded MetalJAX plugin advertises kCapFbc10EvoTrunkGrad (0x8000)."""
    return caps_has_evo_trunk_grad(_plugin_caps(caps))


def trunk_t0_enabled(
    caps: int | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Default-ON when ``caps & 0x4000``; opt-out via ``TC2_METAL_TRUNK_T0=0``."""
    environ = os.environ if env is None else env
    if env is None and is_metal_disabled():
        return False
    raw = str(get_metal_env(ENV_TRUNK_T0, default="") if env is None else (environ.get("AFM_METAL_TRUNK_T0") or environ.get(ENV_TRUNK_T0, ""))).strip().lower()
    if raw in _FALSE_VALUES:
        return False
    return caps_has_native_trunk(_plugin_caps(caps))


def trunk_grad_enabled(
    caps: int | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Default-ON when ``caps & 0x8000``; opt-out via ``TC2_METAL_TRUNK_GRAD=0``."""
    environ = os.environ if env is None else env
    if env is None and is_metal_disabled():
        return False
    raw = str(get_metal_env(ENV_TRUNK_GRAD, default="") if env is None else (environ.get("AFM_METAL_TRUNK_GRAD") or environ.get(ENV_TRUNK_GRAD, ""))).strip().lower()
    if raw in _FALSE_VALUES:
        return False
    return caps_has_evo_trunk_grad(_plugin_caps(caps))
