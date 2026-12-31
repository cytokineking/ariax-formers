# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2

"""Native Metal C++ fused 2-block Cz=64 Multimer TemplatePairStack wrapper (M7-3b).

Packs AF2-Multimer v3 stacked ``TemplateEmbeddingIteration`` parameters into
deterministic 256B-aligned BF16 and F32 slabs matching
``plugin-native/runtime/template_pair_stack.h`` byte-for-byte, and exposes:

  * ``native_template_stack_available`` / ``template_stack_enabled``
    (default-ON on Metal when ``caps & 0x40000000``; opt-out via
    ``TC2_METAL_NATIVE_TMPL_STACK=0``)
  * ``pack_template_stack_weights`` (NumPy flat NPZ / Haiku / nested dicts)
  * ``pack_template_stack_weights_from_haiku`` (in-graph JAX packer for
    ``SingleTemplateEmbedding`` with zero host syncs)
  * ``pack_template_rng_keys`` (exact 2-way block carry + 20-way split where
    raw slots ``1..4`` feed ``tm_out``, ``tm_in``, ``ta_start``, ``ta_end``)
  * ``metal_template_pair_stack`` (``@jax.custom_vjp`` + native ``custom_vmap``
    backed by ``metaljax_template_pair_stack_fwd`` /
    ``metaljax_template_pair_stack_bwd``; forward-only primal allocates 0 B tape)
"""
from __future__ import annotations

import functools
import os
import struct
from typing import Any, Mapping

import numpy as np

from ._metal_dispatch_policy import get_metal_env, is_metal_disabled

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

CAP_M7_TEMPLATE_STACK = 0x40000000
ENV_NATIVE_TMPL_STACK = "TC2_METAL_NATIVE_TMPL_STACK"

# Fixed AF2-Multimer v3 TemplatePairStack dimensions (matches template_pair_stack.h).
C_T = 64
H_TRI = 4
D_TRI = 16
H_PT = 128
NUM_BLOCKS_DEFAULT = 2
RNG_SPLIT_COUNT = 20

FLAG_APPLY_OUT_LN = 1 << 0
FLAG_SAVE_TAPE = 1 << 1
FLAG_CONSUME_ONCE = 1 << 2

DEFAULT_TMPL_PREFIX = (
    "alphafold/alphafold_iteration/evoformer/template_embedding/"
    "single_template_embedding/template_embedding_iteration"
)
DEFAULT_TMPL_OUT_LN_PREFIX = (
    "alphafold/alphafold_iteration/evoformer/template_embedding/"
    "single_template_embedding/output_layer_norm"
)

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})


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

    take("tm_out_w_pg4", C_T * 4 * C_T)
    take("tm_out_b_pg4", 4 * C_T)
    take("tm_out_w_o", C_T * C_T)
    take("tm_out_w_go", C_T * C_T)
    take("tm_in_w_pg4", C_T * 4 * C_T)
    take("tm_in_b_pg4", 4 * C_T)
    take("tm_in_w_o", C_T * C_T)
    take("tm_in_w_go", C_T * C_T)
    take("ta_start_feat_2d_w", C_T * H_TRI)
    take("ta_start_w_qkvg", C_T * 4 * H_TRI * D_TRI)
    take("ta_start_w_o", C_T * C_T)
    take("ta_start_gb", C_T)
    take("ta_end_feat_2d_w", C_T * H_TRI)
    take("ta_end_w_qkvg", C_T * 4 * H_TRI * D_TRI)
    take("ta_end_w_o", C_T * C_T)
    take("ta_end_gb", C_T)
    take("pair_trans_w1", C_T * H_PT)
    take("pair_trans_b1", H_PT)
    take("pair_trans_w2", H_PT * C_T)
    take("pair_trans_b2", C_T)
    return offs, cur


def _build_f32_offsets() -> tuple[dict[str, int], int]:
    cur = 0
    offs: dict[str, int] = {}

    def take(name: str, count: int) -> None:
        nonlocal cur
        offs[name] = cur
        cur += _align64(count)

    take("tm_out_in_ln_s", C_T)
    take("tm_out_in_ln_o", C_T)
    take("tm_out_c_ln_s", C_T)
    take("tm_out_c_ln_o", C_T)
    take("tm_out_b_o", C_T)
    take("tm_out_b_go", C_T)
    take("tm_in_in_ln_s", C_T)
    take("tm_in_in_ln_o", C_T)
    take("tm_in_c_ln_s", C_T)
    take("tm_in_c_ln_o", C_T)
    take("tm_in_b_o", C_T)
    take("tm_in_b_go", C_T)
    take("ta_start_ln_s", C_T)
    take("ta_start_ln_o", C_T)
    take("ta_start_b_o", C_T)
    take("ta_end_ln_s", C_T)
    take("ta_end_ln_o", C_T)
    take("ta_end_b_o", C_T)
    take("pair_trans_ln_s", C_T)
    take("pair_trans_ln_o", C_T)
    return offs, cur


BF16_OFFSETS, BF16_BLOCK_STRIDE = _build_bf16_offsets()
F32_OFFSETS, F32_BLOCK_STRIDE = _build_f32_offsets()

assert BF16_BLOCK_STRIDE == 108032, f"Unexpected BF16 stride {BF16_BLOCK_STRIDE}"
assert F32_BLOCK_STRIDE == 1280, f"Unexpected F32 stride {F32_BLOCK_STRIDE}"


def _plugin_caps(caps: int | None) -> int:
    if caps is not None:
        return int(caps)
    from ._accel_metal import metal_plugin_capabilities

    return int(metal_plugin_capabilities())


def native_template_stack_available(caps: int | None = None) -> bool:
    """Return True if the loaded MetalJAX plugin advertises kCapM7TemplateStack (0x40000000)."""
    return (_plugin_caps(caps) & CAP_M7_TEMPLATE_STACK) != 0


def template_stack_enabled(
    caps: int | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Default-ON on Metal when ``caps & 0x40000000``; opt-out via ``TC2_METAL_NATIVE_TMPL_STACK=0``."""
    environ = os.environ if env is None else env
    if env is None and is_metal_disabled():
        return False
    raw = str(get_metal_env(ENV_NATIVE_TMPL_STACK, default="") if env is None else (environ.get("AFM_METAL_NATIVE_TMPL_STACK") or environ.get(ENV_NATIVE_TMPL_STACK, ""))).strip().lower()
    if raw in _FALSE_VALUES:
        return False
    return native_template_stack_available(caps)


def _to_bf16_np(arr: np.ndarray) -> np.ndarray:
    _ensure_ml_dtypes()
    return np.asarray(arr, dtype=np.float32).astype(ml_dtypes.bfloat16)


def _to_f32_np(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _flatten_template_params(
    params: Mapping[str, Any],
    *,
    prefix: str = DEFAULT_TMPL_PREFIX,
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
        if any(
            k.startswith(("triangle_multiplication_", "triangle_attention_", "pair_transition"))
            for k in params
        ):
            return {k: np.asarray(v) for k, v in params.items()}

    # 2. Haiku flat slash-delimited scope dict: {"<prefix>/<submod>": {"<param>": ndarray}}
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
            elif scope.startswith(
                ("triangle_multiplication_", "triangle_attention_", "pair_transition")
            ):
                rel_scope = scope
            elif "template_embedding_iteration/" in scope:
                rel_scope = scope.split("template_embedding_iteration/", 1)[1]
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


def _extract_out_ln_np(
    params: Mapping[str, Any],
    out_ln_prefix: str = DEFAULT_TMPL_OUT_LN_PREFIX,
) -> tuple[np.ndarray, np.ndarray] | None:
    if any("//" in k for k in params):
        sk = f"{out_ln_prefix}//scale"
        ok = f"{out_ln_prefix}//offset"
        if sk in params and ok in params:
            return _to_f32_np(params[sk]), _to_f32_np(params[ok])
        for k in params:
            if k.endswith("single_template_embedding/output_layer_norm//scale"):
                base = k[: -len("//scale")]
                if f"{base}//offset" in params:
                    return _to_f32_np(params[k]), _to_f32_np(params[f"{base}//offset"])
        return None
    if out_ln_prefix in params and isinstance(params[out_ln_prefix], Mapping):
        sub = params[out_ln_prefix]
        if "scale" in sub and "offset" in sub:
            return _to_f32_np(sub["scale"]), _to_f32_np(sub["offset"])
    for k, v in params.items():
        if (
            isinstance(v, Mapping)
            and k.endswith("output_layer_norm")
            and "single_template_embedding" in k
            and "scale" in v
            and "offset" in v
        ):
            return _to_f32_np(v["scale"]), _to_f32_np(v["offset"])
    return None


def _put_bf16(bf16_slab: np.ndarray, b_local: int, slot: str, arr: np.ndarray) -> None:
    v = _to_bf16_np(arr).reshape(-1)
    off = b_local * BF16_BLOCK_STRIDE + BF16_OFFSETS[slot]
    bf16_slab[off : off + v.size] = v


def _put_f32(f32_slab: np.ndarray, b_local: int, slot: str, arr: np.ndarray) -> None:
    v = _to_f32_np(arr).reshape(-1)
    off = b_local * F32_BLOCK_STRIDE + F32_OFFSETS[slot]
    f32_slab[off : off + v.size] = v


def _get_block_param(flat: dict[str, np.ndarray], key: str, b: int) -> np.ndarray:
    if key not in flat:
        raise KeyError(f"Missing TemplatePairStack parameter {key!r}")
    return flat[key][b]


def _is_jax_tracer_obj(x: Any) -> bool:
    import sys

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


def _tree_has_tracer(tree: Any) -> bool:
    if tree is None:
        return False
    if isinstance(tree, Mapping):
        return any(_tree_has_tracer(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return any(_tree_has_tracer(v) for v in tree)
    return _is_jax_tracer_obj(tree)


def _dtype_is_bf16(arr: Any) -> bool:
    dt = getattr(arr, "dtype", None)
    if dt is None:
        return False
    name = getattr(dt, "name", None)
    return str(name if name is not None else dt).strip().lower() == "bfloat16" or "bfloat16" in str(dt).lower()


def validate_template_stack_shapes(
    pair_act: Any,
    pair_mask: Any,
    *,
    num_blocks: int = NUM_BLOCKS_DEFAULT,
    bf16_slab: Any = None,
    f32_slab: Any = None,
    apply_output_ln: bool = True,
) -> tuple[bool, str]:
    """Pure shape/dtype/slab validator for M7-3b C_z=64 TemplatePairStack."""
    nb = int(num_blocks)
    if nb != NUM_BLOCKS_DEFAULT:
        return False, f"num_blocks={nb}"
    if pair_act is None or not hasattr(pair_act, "shape"):
        return False, "missing_pair_act"
    p_shape = tuple(int(d) for d in pair_act.shape)
    if len(p_shape) == 3:
        nt = None
        l1, l2, c_t = p_shape
    elif len(p_shape) == 4:
        nt, l1, l2, c_t = p_shape
        if nt < 1:
            return False, f"n_tmpl={nt}"
    else:
        return False, f"pair_rank={len(p_shape)}"
    if l1 < 1 or l2 != l1:
        return False, f"pair_spatial={(l1, l2)}"
    if c_t != C_T:
        return False, f"c_t={c_t}"
    if not _dtype_is_bf16(pair_act):
        return False, f"pair_dtype={getattr(pair_act, 'dtype', None)}"
    if pair_mask is not None and hasattr(pair_mask, "shape"):
        m_shape = tuple(int(d) for d in pair_mask.shape)
        valid_mask = m_shape == (l1, l1) or (nt is not None and m_shape == (nt, l1, l1))
        if not valid_mask:
            return False, f"pair_mask_shape={m_shape}"
    if bf16_slab is not None and hasattr(bf16_slab, "shape"):
        exp_bf16 = nb * BF16_BLOCK_STRIDE
        if len(bf16_slab.shape) != 1 or int(bf16_slab.shape[0]) != exp_bf16:
            return False, f"bf16_slab_shape={tuple(bf16_slab.shape)}_expected=({exp_bf16},)"
    if f32_slab is not None and hasattr(f32_slab, "shape"):
        exp_f32 = nb * F32_BLOCK_STRIDE + (2 * C_T if apply_output_ln else 0)
        if len(f32_slab.shape) != 1 or int(f32_slab.shape[0]) != exp_f32:
            return False, f"f32_slab_shape={tuple(f32_slab.shape)}_expected=({exp_f32},)"
    return True, "ok"


def pack_template_stack_weights(
    params: Mapping[str, Any],
    *,
    num_blocks: int = NUM_BLOCKS_DEFAULT,
    prefix: str = DEFAULT_TMPL_PREFIX,
    out_ln_prefix: str = DEFAULT_TMPL_OUT_LN_PREFIX,
    include_output_ln: bool = False,
    output_ln_scale: np.ndarray | None = None,
    output_ln_offset: np.ndarray | None = None,
    as_jax: bool = True,
) -> tuple[Any, Any]:
    """Pack AF2-Multimer TemplatePairStack weights into flat BF16 & F32 slabs."""
    if _tree_has_tracer(params):
        raise ValueError(
            "Cannot pack traced TemplatePairStack parameters into static host slabs; weights must be concrete/frozen."
        )
    flat = _flatten_template_params(params, prefix=prefix)
    if not flat:
        raise ValueError(f"No TemplatePairStack parameters found under prefix {prefix!r}")

    _ensure_ml_dtypes()
    bf16_slab = np.zeros((num_blocks * BF16_BLOCK_STRIDE,), dtype=ml_dtypes.bfloat16)
    f32_len = num_blocks * F32_BLOCK_STRIDE + (2 * C_T if include_output_ln else 0)
    f32_slab = np.zeros((f32_len,), dtype=np.float32)
    q_scale_bf16 = np.float32(np.float32(D_TRI ** -0.5).astype(ml_dtypes.bfloat16))

    def pack_tm(b: int, mod: str, out_prefix: str) -> None:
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
        _put_bf16(bf16_slab, b, f"{out_prefix}_w_pg4", w_pg4)
        _put_bf16(bf16_slab, b, f"{out_prefix}_b_pg4", b_pg4)
        _put_bf16(bf16_slab, b, f"{out_prefix}_w_o", _get_block_param(flat, f"{mod}/output_projection//weights", b))
        _put_bf16(bf16_slab, b, f"{out_prefix}_w_go", _get_block_param(flat, f"{mod}/gating_linear//weights", b))
        _put_f32(f32_slab, b, f"{out_prefix}_in_ln_s", _get_block_param(flat, f"{mod}/{in_norm}//scale", b))
        _put_f32(f32_slab, b, f"{out_prefix}_in_ln_o", _get_block_param(flat, f"{mod}/{in_norm}//offset", b))
        _put_f32(f32_slab, b, f"{out_prefix}_c_ln_s", _get_block_param(flat, f"{mod}/{c_norm}//scale", b))
        _put_f32(f32_slab, b, f"{out_prefix}_c_ln_o", _get_block_param(flat, f"{mod}/{c_norm}//offset", b))
        _put_f32(f32_slab, b, f"{out_prefix}_b_o", _get_block_param(flat, f"{mod}/output_projection//bias", b))
        _put_f32(f32_slab, b, f"{out_prefix}_b_go", _get_block_param(flat, f"{mod}/gating_linear//bias", b))

    def pack_ta(b: int, mod: str, out_prefix: str) -> None:
        _put_bf16(bf16_slab, b, f"{out_prefix}_feat_2d_w", _get_block_param(flat, f"{mod}//feat_2d_weights", b))
        _put_f32(f32_slab, b, f"{out_prefix}_ln_s", _get_block_param(flat, f"{mod}/query_norm//scale", b))
        _put_f32(f32_slab, b, f"{out_prefix}_ln_o", _get_block_param(flat, f"{mod}/query_norm//offset", b))
        q_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//query_w", b))
        q_w = _to_bf16_np(q_w.astype(np.float32) * q_scale_bf16)
        k_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//key_w", b))
        v_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//value_w", b))
        g_w = _to_bf16_np(_get_block_param(flat, f"{mod}/attention//gating_w", b))
        w_qkvg = np.concatenate([q_w, k_w, v_w, g_w], axis=1).reshape((C_T, 4 * H_TRI * D_TRI))
        _put_bf16(bf16_slab, b, f"{out_prefix}_w_qkvg", w_qkvg)
        _put_bf16(
            bf16_slab,
            b,
            f"{out_prefix}_w_o",
            _get_block_param(flat, f"{mod}/attention//output_w", b).reshape((H_TRI * D_TRI, C_T)),
        )
        _put_bf16(
            bf16_slab,
            b,
            f"{out_prefix}_gb",
            _get_block_param(flat, f"{mod}/attention//gating_b", b).reshape((H_TRI * D_TRI,)),
        )
        _put_f32(f32_slab, b, f"{out_prefix}_b_o", _get_block_param(flat, f"{mod}/attention//output_b", b))

    for b in range(num_blocks):
        pack_tm(b, "triangle_multiplication_outgoing", "tm_out")
        pack_tm(b, "triangle_multiplication_incoming", "tm_in")
        pack_ta(b, "triangle_attention_starting_node", "ta_start")
        pack_ta(b, "triangle_attention_ending_node", "ta_end")
        _put_f32(f32_slab, b, "pair_trans_ln_s", _get_block_param(flat, "pair_transition/input_layer_norm//scale", b))
        _put_f32(f32_slab, b, "pair_trans_ln_o", _get_block_param(flat, "pair_transition/input_layer_norm//offset", b))
        _put_bf16(bf16_slab, b, "pair_trans_w1", _get_block_param(flat, "pair_transition/transition1//weights", b))
        _put_bf16(bf16_slab, b, "pair_trans_b1", _get_block_param(flat, "pair_transition/transition1//bias", b))
        _put_bf16(bf16_slab, b, "pair_trans_w2", _get_block_param(flat, "pair_transition/transition2//weights", b))
        _put_bf16(bf16_slab, b, "pair_trans_b2", _get_block_param(flat, "pair_transition/transition2//bias", b))

    if include_output_ln:
        base = num_blocks * F32_BLOCK_STRIDE
        if output_ln_scale is not None and output_ln_offset is not None:
            sc, of = _to_f32_np(output_ln_scale), _to_f32_np(output_ln_offset)
        else:
            extracted = _extract_out_ln_np(params, out_ln_prefix=out_ln_prefix)
            if extracted is None:
                raise KeyError(
                    f"include_output_ln=True but output_layer_norm not found under {out_ln_prefix!r}"
                )
            sc, of = extracted
        f32_slab[base : base + C_T] = sc.reshape((C_T,))
        f32_slab[base + C_T : base + 2 * C_T] = of.reshape((C_T,))

    if as_jax:
        _ensure_jax()
        return jnp.asarray(bf16_slab), jnp.asarray(f32_slab)
    return bf16_slab, f32_slab


def _pad_bf16_128(x: jax.Array) -> jax.Array:
    _ensure_jax()
    flat = x.astype(jnp.bfloat16).reshape((-1,))
    rem = int(flat.shape[0]) & 127
    if rem == 0:
        return flat
    return jnp.concatenate([flat, jnp.zeros((128 - rem,), dtype=jnp.bfloat16)], axis=0)


def _pack_single_block_jax(
    tm_out: dict[str, jax.Array],
    tm_in: dict[str, jax.Array],
    ta_start: dict[str, jax.Array],
    ta_end: dict[str, jax.Array],
    pt: dict[str, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    _ensure_jax()
    _ensure_ml_dtypes()
    q_scale = jnp.float32(np.float32(D_TRI ** -0.5).astype(ml_dtypes.bfloat16))

    def _ta_qkvg(d: dict[str, jax.Array]) -> jax.Array:
        q = (d["query_w"].astype(jnp.bfloat16).astype(jnp.float32) * q_scale).astype(jnp.bfloat16)
        k = d["key_w"].astype(jnp.bfloat16)
        v = d["value_w"].astype(jnp.bfloat16)
        g = d["gating_w"].astype(jnp.bfloat16)
        return jnp.concatenate([q, k, v, g], axis=1).reshape((C_T, 4 * H_TRI * D_TRI))

    bf16_parts = [
        _pad_bf16_128(tm_out["w_pg4"]),
        _pad_bf16_128(tm_out["b_pg4"]),
        _pad_bf16_128(tm_out["w_o"]),
        _pad_bf16_128(tm_out["w_go"]),
        _pad_bf16_128(tm_in["w_pg4"]),
        _pad_bf16_128(tm_in["b_pg4"]),
        _pad_bf16_128(tm_in["w_o"]),
        _pad_bf16_128(tm_in["w_go"]),
        _pad_bf16_128(ta_start["feat_2d_w"]),
        _pad_bf16_128(_ta_qkvg(ta_start)),
        _pad_bf16_128(ta_start["output_w"]),
        _pad_bf16_128(ta_start["gating_b"]),
        _pad_bf16_128(ta_end["feat_2d_w"]),
        _pad_bf16_128(_ta_qkvg(ta_end)),
        _pad_bf16_128(ta_end["output_w"]),
        _pad_bf16_128(ta_end["gating_b"]),
        _pad_bf16_128(pt["w1"]),
        _pad_bf16_128(pt["b1"]),
        _pad_bf16_128(pt["w2"]),
        _pad_bf16_128(pt["b2"]),
    ]
    f32_parts = [
        tm_out["in_ln_s"], tm_out["in_ln_o"], tm_out["c_ln_s"], tm_out["c_ln_o"],
        tm_out["b_o"], tm_out["b_go"],
        tm_in["in_ln_s"], tm_in["in_ln_o"], tm_in["c_ln_s"], tm_in["c_ln_o"],
        tm_in["b_o"], tm_in["b_go"],
        ta_start["ln_s"], ta_start["ln_o"], ta_start["output_b"],
        ta_end["ln_s"], ta_end["ln_o"], ta_end["output_b"],
        pt["ln_s"], pt["ln_o"],
    ]
    bf16_blk = jnp.concatenate(bf16_parts, axis=0)
    f32_blk = jnp.concatenate([x.astype(jnp.float32).reshape((C_T,)) for x in f32_parts], axis=0)
    return bf16_blk, f32_blk


def pack_template_stack_weights_from_haiku(
    tps_config: Any,
    *,
    out_ln_scale: jax.Array | None = None,
    out_ln_offset: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Read stacked TemplateEmbeddingIteration params via Haiku and pack into flat slabs.

    Must be called inside ``SingleTemplateEmbedding.__call__`` (NOT during ``init``)
    so parameter names match ``template_embedding_iteration/<submod>//<param>``
    with zero new parameter keys created.
    """
    _ensure_jax()
    import haiku as hk

    num_blocks = int(tps_config.num_block)
    dtype_bf16 = jnp.bfloat16
    dtype_f32 = jnp.float32

    def _p(name: str, shape: tuple[int, ...], dt: Any) -> jax.Array:
        return hk.get_parameter(name, shape, dt, init=hk.initializers.Constant(0.0))

    def _read_tm(mod_name: str, tm_cfg: Any) -> dict[str, jax.Array]:
        fused = bool(getattr(tm_cfg, "fuse_projection_weights", True))
        with hk.experimental.name_scope(mod_name):
            if fused:
                with hk.experimental.name_scope("projection"):
                    w_p = _p("weights", (num_blocks, C_T, 2 * C_T), dtype_bf16)
                    b_p = _p("bias", (num_blocks, 2 * C_T), dtype_bf16)
                with hk.experimental.name_scope("gate"):
                    w_g = _p("weights", (num_blocks, C_T, 2 * C_T), dtype_bf16)
                    b_g = _p("bias", (num_blocks, 2 * C_T), dtype_bf16)
                w_pg4 = jnp.concatenate([w_p.astype(dtype_bf16), w_g.astype(dtype_bf16)], axis=-1)
                b_pg4 = jnp.concatenate([b_p.astype(dtype_bf16), b_g.astype(dtype_bf16)], axis=-1)
                in_ln_name, c_ln_name = "left_norm_input", "center_norm"
            else:
                with hk.experimental.name_scope("left_projection"):
                    w_lp = _p("weights", (num_blocks, C_T, C_T), dtype_bf16)
                    b_lp = _p("bias", (num_blocks, C_T), dtype_bf16)
                with hk.experimental.name_scope("right_projection"):
                    w_rp = _p("weights", (num_blocks, C_T, C_T), dtype_bf16)
                    b_rp = _p("bias", (num_blocks, C_T), dtype_bf16)
                with hk.experimental.name_scope("left_gate"):
                    w_lg = _p("weights", (num_blocks, C_T, C_T), dtype_bf16)
                    b_lg = _p("bias", (num_blocks, C_T), dtype_bf16)
                with hk.experimental.name_scope("right_gate"):
                    w_rg = _p("weights", (num_blocks, C_T, C_T), dtype_bf16)
                    b_rg = _p("bias", (num_blocks, C_T), dtype_bf16)
                w_pg4 = jnp.concatenate([w_lp, w_rp, w_lg, w_rg], axis=-1).astype(dtype_bf16)
                b_pg4 = jnp.concatenate([b_lp, b_rp, b_lg, b_rg], axis=-1).astype(dtype_bf16)
                in_ln_name, c_ln_name = "layer_norm_input", "center_layer_norm"
            with hk.experimental.name_scope(in_ln_name):
                in_ln_s = _p("scale", (num_blocks, C_T), dtype_f32)
                in_ln_o = _p("offset", (num_blocks, C_T), dtype_f32)
            with hk.experimental.name_scope(c_ln_name):
                c_ln_s = _p("scale", (num_blocks, C_T), dtype_f32)
                c_ln_o = _p("offset", (num_blocks, C_T), dtype_f32)
            with hk.experimental.name_scope("output_projection"):
                w_o = _p("weights", (num_blocks, C_T, C_T), dtype_bf16)
                b_o = _p("bias", (num_blocks, C_T), dtype_bf16)
            with hk.experimental.name_scope("gating_linear"):
                w_go = _p("weights", (num_blocks, C_T, C_T), dtype_bf16)
                b_go = _p("bias", (num_blocks, C_T), dtype_bf16)
        return dict(
            w_pg4=w_pg4, b_pg4=b_pg4, w_o=w_o, w_go=w_go,
            in_ln_s=in_ln_s, in_ln_o=in_ln_o, c_ln_s=c_ln_s, c_ln_o=c_ln_o,
            b_o=b_o, b_go=b_go,
        )

    def _read_ta(mod_name: str) -> dict[str, jax.Array]:
        with hk.experimental.name_scope(mod_name):
            fw = _p("feat_2d_weights", (num_blocks, C_T, H_TRI), dtype_bf16)
            with hk.experimental.name_scope("query_norm"):
                ln_s = _p("scale", (num_blocks, C_T), dtype_f32)
                ln_o = _p("offset", (num_blocks, C_T), dtype_f32)
            with hk.experimental.name_scope("attention"):
                qw = _p("query_w", (num_blocks, C_T, H_TRI, D_TRI), dtype_bf16)
                kw = _p("key_w", (num_blocks, C_T, H_TRI, D_TRI), dtype_bf16)
                vw = _p("value_w", (num_blocks, C_T, H_TRI, D_TRI), dtype_bf16)
                gw = _p("gating_w", (num_blocks, C_T, H_TRI, D_TRI), dtype_bf16)
                gb = _p("gating_b", (num_blocks, H_TRI, D_TRI), dtype_bf16)
                ow = _p("output_w", (num_blocks, H_TRI, D_TRI, C_T), dtype_bf16)
                ob = _p("output_b", (num_blocks, C_T), dtype_bf16)
        return dict(
            feat_2d_w=fw, ln_s=ln_s, ln_o=ln_o,
            query_w=qw, key_w=kw, value_w=vw, gating_w=gw, gating_b=gb,
            output_w=ow, output_b=ob,
        )

    with hk.experimental.name_scope("template_embedding_iteration"):
        tm_out = _read_tm("triangle_multiplication_outgoing", tps_config.triangle_multiplication_outgoing)
        tm_in = _read_tm("triangle_multiplication_incoming", tps_config.triangle_multiplication_incoming)
        ta_start = _read_ta("triangle_attention_starting_node")
        ta_end = _read_ta("triangle_attention_ending_node")
        with hk.experimental.name_scope("pair_transition"):
            with hk.experimental.name_scope("input_layer_norm"):
                pt_ln_s = _p("scale", (num_blocks, C_T), dtype_f32)
                pt_ln_o = _p("offset", (num_blocks, C_T), dtype_f32)
            with hk.experimental.name_scope("transition1"):
                pt_w1 = _p("weights", (num_blocks, C_T, H_PT), dtype_bf16)
                pt_b1 = _p("bias", (num_blocks, H_PT), dtype_bf16)
            with hk.experimental.name_scope("transition2"):
                pt_w2 = _p("weights", (num_blocks, H_PT, C_T), dtype_bf16)
                pt_b2 = _p("bias", (num_blocks, C_T), dtype_bf16)
        pt = dict(ln_s=pt_ln_s, ln_o=pt_ln_o, w1=pt_w1, b1=pt_b1, w2=pt_w2, b2=pt_b2)

    bf16_blocks = []
    f32_blocks = []
    for b in range(num_blocks):
        b16, b32 = _pack_single_block_jax(
            {k: v[b] for k, v in tm_out.items()},
            {k: v[b] for k, v in tm_in.items()},
            {k: v[b] for k, v in ta_start.items()},
            {k: v[b] for k, v in ta_end.items()},
            {k: v[b] for k, v in pt.items()},
        )
        bf16_blocks.append(b16)
        f32_blocks.append(b32)

    if out_ln_scale is not None and out_ln_offset is not None:
        f32_blocks.append(out_ln_scale.astype(jnp.float32).reshape((C_T,)))
        f32_blocks.append(out_ln_offset.astype(jnp.float32).reshape((C_T,)))

    bf16_slab = jnp.concatenate(bf16_blocks, axis=0)
    f32_slab = jnp.concatenate(f32_blocks, axis=0)
    return bf16_slab, f32_slab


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
    _ensure_jax()
    return jnp.reshape(jnp.asarray(use_dropout, dtype=jnp.uint8), (1,))


def pack_template_rng_keys(
    root_key: jax.Array | None,
    *,
    num_blocks: int = NUM_BLOCKS_DEFAULT,
    use_dropout: bool | np.bool_ | jax.Array = True,
) -> tuple[jax.Array, jax.Array]:
    """Pre-split TemplatePairStack SafeKey carry into exact ``[num_blocks, 20, 2]`` uint32 table.

    Matches ``modules_multimer.py:889-904, 949``:
      * 2-way split per block: ``carry, iter_key = split(carry, 2)``
      * 20-way split inside block: ``splits = split(iter_key, 20)``
      * Raw slot 0 is the carried key; pair dropouts consume raw slots ``1..4``
        (NOT ``0..3``!).
    Returns ``(rng_keys_table, final_carry_u32)``.
    """
    _ensure_jax()
    is_static_bool = isinstance(use_dropout, (bool, np.bool_))
    if is_static_bool and bool(use_dropout) and root_key is None:
        raise ValueError("root_key must be provided when use_dropout=True")
    if is_static_bool and not bool(use_dropout):
        zeros = jnp.zeros((num_blocks, RNG_SPLIT_COUNT, 2), dtype=jnp.uint32)
        carry = _raw_u32_key(root_key) if root_key is not None else jnp.zeros((2,), dtype=jnp.uint32)
        return zeros, carry

    if root_key is None:
        raise ValueError("root_key must be provided when use_dropout is enabled or dynamic")

    def _split_all(rk: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _step(carry_key: jax.Array, _):
            next_carry, iter_key = jax.random.split(carry_key, 2)
            splits = jax.random.split(iter_key, RNG_SPLIT_COUNT)
            return next_carry, jax.vmap(_raw_u32_key)(splits)

        final_carry, table = jax.lax.scan(_step, rk, xs=None, length=num_blocks)
        return table.astype(jnp.uint32), _raw_u32_key(final_carry)

    if is_static_bool:
        return _split_all(root_key)

    def _split_carry_only(rk: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _step(carry_key: jax.Array, _):
            next_carry, _iter_key = jax.random.split(carry_key, 2)
            return next_carry, None

        final_carry, _ = jax.lax.scan(_step, rk, xs=None, length=num_blocks)
        return jnp.zeros((num_blocks, RNG_SPLIT_COUNT, 2), dtype=jnp.uint32), _raw_u32_key(final_carry)

    return jax.lax.cond(
        jnp.reshape(jnp.asarray(use_dropout, dtype=jnp.bool_), ()),
        _split_all,
        _split_carry_only,
        root_key,
    )


def _f32_bits_int(val: float) -> np.uint32:
    return np.uint32(struct.unpack("<I", struct.pack("<f", float(val)))[0])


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
def _make_template_stack_fwd_prim(
    num_blocks: int,
    dropout_rate_bits: int,
    eps_bits: int,
    flags: int,
):
    _ensure_jax()
    def _call(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        return jax.ffi.ffi_call(
            "metaljax_template_pair_stack_fwd",
            (
                jax.ShapeDtypeStruct(pair_act.shape, pair_act.dtype),
                jax.ShapeDtypeStruct((2,), np.uint64),
            ),
            has_side_effect=bool(flags & FLAG_SAVE_TAPE),
        )(
            pair_act,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_dropout_u8,
            num_blocks=int(num_blocks),
            num_heads=int(H_TRI),
            head_dim=int(D_TRI),
            c_t=int(C_T),
            dropout_rate_bits=np.uint32(dropout_rate_bits),
            eps_bits=np.uint32(eps_bits),
            flags=int(flags),
        )

    @jax.custom_batching.custom_vmap
    def _prim(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        return _call(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8)

    @_prim.def_vmap
    def _prim_vmap(axis_size, in_batched, pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        b_act, b_pm, b_bf16, b_f32, b_rng, b_ud = in_batched
        if b_bf16 or b_f32:
            raise ValueError("metal_template_pair_stack requires unbatched shared weight slabs")
        if b_ud:
            raise ValueError("metal_template_pair_stack requires unbatched use_dropout_u8[1]")
        act_b = _prepare_batched_arg(pair_act, 0 if b_act else None, axis_size, name="pair_act")
        pm_b = pair_mask if not b_pm else _prepare_batched_arg(pair_mask, 0, axis_size, name="pair_mask")
        rng_b = rng_keys if not b_rng else _prepare_batched_arg(rng_keys, 0, axis_size, name="rng_keys")
        outs = _call(act_b, pm_b, bf16_slab, f32_slab, rng_b, use_dropout_u8)
        return outs, (True, False)

    return _prim


@functools.lru_cache(maxsize=64)
def _make_template_stack_bwd_prim(
    num_blocks: int,
    dropout_rate_bits: int,
    eps_bits: int,
    flags: int,
):
    _ensure_jax()
    def _call(d_pair_out, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token):
        return jax.ffi.ffi_call(
            "metaljax_template_pair_stack_bwd",
            jax.ShapeDtypeStruct(d_pair_out.shape, d_pair_out.dtype),
        )(
            d_pair_out,
            pair_mask,
            bf16_slab,
            f32_slab,
            rng_keys,
            use_dropout_u8,
            tape_token,
            num_blocks=int(num_blocks),
            num_heads=int(H_TRI),
            head_dim=int(D_TRI),
            c_t=int(C_T),
            dropout_rate_bits=np.uint32(dropout_rate_bits),
            eps_bits=np.uint32(eps_bits),
            flags=int(flags),
        )

    @jax.custom_batching.custom_vmap
    def _prim(d_pair_out, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token):
        return _call(d_pair_out, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token)

    @_prim.def_vmap
    def _prim_vmap(axis_size, in_batched, d_pair_out, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token):
        b_dp, b_pm, b_bf16, b_f32, b_rng, b_ud, b_tok = in_batched
        if b_bf16 or b_f32:
            raise ValueError("metal_template_pair_stack_bwd requires unbatched shared weight slabs")
        if b_ud or b_tok:
            raise ValueError("metal_template_pair_stack_bwd requires unbatched use_dropout_u8[1] and tape_token[2]")
        dp_b = _prepare_batched_arg(d_pair_out, 0 if b_dp else None, axis_size, name="d_pair_out")
        pm_b = pair_mask if not b_pm else _prepare_batched_arg(pair_mask, 0, axis_size, name="pair_mask")
        rng_b = rng_keys if not b_rng else _prepare_batched_arg(rng_keys, 0, axis_size, name="rng_keys")
        out = _call(dp_b, pm_b, bf16_slab, f32_slab, rng_b, use_dropout_u8, tape_token)
        return out, True

    return _prim


@functools.lru_cache(maxsize=64)
def _make_template_stack_vjp(
    num_blocks: int,
    dropout_rate_bits: int,
    eps_bits: int,
    apply_output_ln: bool,
    consume_once: bool,
):
    _ensure_jax()
    base_flags = FLAG_APPLY_OUT_LN if apply_output_ln else 0
    save_flags = base_flags | FLAG_SAVE_TAPE | (FLAG_CONSUME_ONCE if consume_once else 0)
    primal_prim = _make_template_stack_fwd_prim(num_blocks, dropout_rate_bits, eps_bits, base_flags)
    fwd_prim = _make_template_stack_fwd_prim(num_blocks, dropout_rate_bits, eps_bits, save_flags)
    bwd_prim = _make_template_stack_bwd_prim(num_blocks, dropout_rate_bits, eps_bits, save_flags)

    @jax.custom_vjp
    def _op(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        pair_out, _tok = primal_prim(
            pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8
        )
        return pair_out

    def _op_fwd(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8):
        pair_out, tape_token = fwd_prim(
            pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8
        )
        res = (pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token)
        return pair_out, res

    def _op_bwd(res, d_pair_out):
        pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token = res
        d_pair_in = bwd_prim(
            d_pair_out, pair_mask, bf16_slab, f32_slab, rng_keys, use_dropout_u8, tape_token
        )
        return (d_pair_in, None, None, None, None, None)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def metal_template_pair_stack(
    pair_act: jax.Array,
    pair_mask: jax.Array,
    bf16_slab: jax.Array,
    f32_slab: jax.Array,
    rng_keys: jax.Array,
    use_dropout: bool | np.bool_ | jax.Array = False,
    *,
    num_blocks: int = NUM_BLOCKS_DEFAULT,
    dropout_rate: float = 0.25,
    eps: float = 1e-5,
    apply_output_ln: bool = True,
    consume_once: bool = True,
    weights_proven_frozen: bool = False,
) -> jax.Array:
    """Invoke fused native Metal TemplatePairStack (caps & 0x40000000).

    Primal dispatches with 0 B tape; reverse-mode AD saves a lightweight tape in
    ``TemplateTapeStore`` and releases it immediately after backward completes.
    Supports native ``jax.vmap`` batching via ``custom_vmap``.
    Non-AD ``DynamicJaxprTracer`` slabs are accepted by default (matching
    explicit-API and ``jax.jit(value_and_grad(loss, argnums=0))`` callers);
    AD tracers and staged ``jax.grad(jax.jit(f))(weights)`` are rejected via
    ``ad_only=True`` plus ``_guard_frozen_weight_slab``.
    """
    del weights_proven_frozen
    _ensure_jax()
    from ._metal_trunk import (
        _guard_frozen_weight_slab,
        tree_has_tracer as _trunk_tree_has_tracer,
    )

    slab_pair = (bf16_slab, f32_slab)
    if _trunk_tree_has_tracer(slab_pair, ad_only=True):
        raise ValueError(
            "metal_template_pair_stack supports frozen weights only; weight slabs contain AD tracers."
        )
    bf16_slab = _guard_frozen_weight_slab(bf16_slab)
    f32_slab = _guard_frozen_weight_slab(f32_slab)
    op = _make_template_stack_vjp(
        int(num_blocks),
        int(_f32_bits_int(dropout_rate)),
        int(_f32_bits_int(eps)),
        bool(apply_output_ln),
        bool(consume_once),
    )
    ud_u8 = _as_use_dropout_u8(use_dropout)
    return op(pair_act, pair_mask, bf16_slab, f32_slab, rng_keys, ud_u8)


def can_use_native_template_stack(
    tps_config: Any,
    global_config: Any,
    act: jax.Array,
    *,
    kv_perm: Any = None,
    caps: int | None = None,
) -> tuple[bool, float]:
    """Return ``(eligible, dropout_rate)`` for wiring inside ``SingleTemplateEmbedding``."""
    if kv_perm is not None:
        return False, 0.0
    if not (bool(global_config.get("fast_kernels", True))):
        return False, 0.0
    if bool(global_config.get("use_cueq", False)):
        return False, 0.0
    if not hasattr(act, "shape") or len(act.shape) != 3 or not _dtype_is_bf16(act):
        return False, 0.0
    if int(act.shape[0]) != int(act.shape[1]) or int(act.shape[0]) < 1 or int(act.shape[-1]) != C_T:
        return False, 0.0
    if int(tps_config.num_block) != NUM_BLOCKS_DEFAULT:
        return False, 0.0
    tmo = tps_config.triangle_multiplication_outgoing
    tmi = tps_config.triangle_multiplication_incoming
    tas = tps_config.triangle_attention_starting_node
    tae = tps_config.triangle_attention_ending_node
    pt = tps_config.pair_transition
    if (
        int(tmo.num_intermediate_channel) != C_T
        or int(tmi.num_intermediate_channel) != C_T
        or int(tas.num_head) != H_TRI
        or int(tae.num_head) != H_TRI
        or int(pt.num_intermediate_factor) != 2
        or float(getattr(pt, "dropout_rate", 0.0)) != 0.0
    ):
        return False, 0.0
    if (
        str(tmo.orientation) != "per_row"
        or str(tmi.orientation) != "per_row"
        or str(tas.orientation) != "per_row"
        or str(tae.orientation) != "per_column"
        or not (
            bool(tmo.shared_dropout)
            and bool(tmi.shared_dropout)
            and bool(tas.shared_dropout)
            and bool(tae.shared_dropout)
        )
    ):
        return False, 0.0
    if not (bool(tas.gating) and bool(tae.gating)):
        return False, 0.0
    dr = float(getattr(tmo, "dropout_rate", 0.0))
    if (
        float(getattr(tmi, "dropout_rate", 0.0)) != dr
        or float(getattr(tas, "dropout_rate", 0.0)) != dr
        or float(getattr(tae, "dropout_rate", 0.0)) != dr
    ):
        return False, 0.0
    if not template_stack_enabled(caps=caps):
        return False, 0.0
    return True, dr
