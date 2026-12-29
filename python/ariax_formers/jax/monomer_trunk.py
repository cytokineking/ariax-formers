# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Native CUDA ``T0`` (forward-only, ``opm_first=0``) Evoformer trunk for AF2-Monomer.

Unlocks the single-DSO 9-sublayer ``evoformer_48`` forward trunk
(``tc2_trunk_evo_fwd_nosave``, ``TC2_TAPE_TIER_0_NONE``, ``opm_first=0``) and
the 4-block empty-Extra-MSA forward stack (``tc2_trunk_extra_msa_fwd_nosave``)
for AF2-Monomer validation and forward prediction (``model_1_ptm``..``model_5_ptm``,
including ``binder_alone`` and templated complexes).

Strictly forward-only:
  - Always fails closed to JAX for ``require_bwd=True``, ``is_training=True``,
    ``hk.running_init()``, any AD tracer (``JVPTracer`` / ``LinearizeTracer``,
    including nested ``grad(vmap(...))``), ``fast_kernels=False``,
    ``use_cueq=True``, ``bfloat16=False``, non-CUDA backends, unsupported
    architectures, or any parameter/shape/config mismatch.
  - Controlled by ``TC2_CUDA_MONOMER_NATIVE_TRUNK`` (default ON ``1`` whenever
    ``trunk_ops.native_trunk_enabled()`` is True; opt-out via ``0/false/off/no``).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import os
import threading
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ariax_formers.jax import build as trunk_build
from ariax_formers.core import env as _afm_env
from ariax_formers.jax import prng_pack, trunk_ops

MONOMER_NATIVE_TRUNK_AFM_ENV = "AFM_MONOMER_NATIVE_TRUNK"
MONOMER_NATIVE_TRUNK_ENV = "TC2_CUDA_MONOMER_NATIVE_TRUNK"
MONOMER_NATIVE_TRUNK_MIN_L_AFM_ENV = "AFM_MONOMER_NATIVE_TRUNK_MIN_L"
MONOMER_NATIVE_TRUNK_MIN_L_ENV = "TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L"
DEFAULT_MONOMER_NATIVE_TRUNK_MIN_L = 96

_TRUE_VALUES = frozenset(("1", "true", "t", "on", "yes", "y"))
_FALSE_VALUES = frozenset(("0", "false", "f", "off", "no", "n"))
_ALLOWED_PARAM_DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16))

_EVO_SCOPE = trunk_ops._EVO_SCOPE
_EXTRA_SCOPE = trunk_ops._EXTRA_SCOPE

_DISPATCH_LOCK = threading.Lock()
_LAST_MONOMER_DISPATCH: dict[str, Any] = {"dispatched": False, "reason": "uncalled"}
_LAST_MONOMER_EXTRA_DISPATCH: dict[str, Any] = {"dispatched": False, "reason": "uncalled"}
_MONOMER_DISPATCH_COUNTERS: dict[str, int] = {
    "evo_dispatched": 0,
    "evo_fallback": 0,
    "missing_prepacked_slab": 0,
    "extra_dispatched": 0,
    "extra_fallback": 0,
}


def monomer_trunk_last_dispatch() -> dict[str, Any]:
    """Return telemetry from the most recent main monomer Evoformer dispatch check."""
    with _DISPATCH_LOCK:
        return dict(_LAST_MONOMER_DISPATCH)


def monomer_extra_last_dispatch() -> dict[str, Any]:
    """Return telemetry from the most recent monomer ExtraMsaStack dispatch check."""
    with _DISPATCH_LOCK:
        return dict(_LAST_MONOMER_EXTRA_DISPATCH)


def monomer_trunk_dispatch_stats() -> dict[str, int]:
    """Return cumulative dispatch/fallback counters for monomer native T0."""
    with _DISPATCH_LOCK:
        return dict(_MONOMER_DISPATCH_COUNTERS)


def reset_monomer_trunk_dispatch_stats() -> None:
    """Reset cumulative dispatch/fallback telemetry counters (for tests/benchmarks)."""
    with _DISPATCH_LOCK:
        _LAST_MONOMER_DISPATCH.clear()
        _LAST_MONOMER_DISPATCH.update({"dispatched": False, "reason": "uncalled"})
        _LAST_MONOMER_EXTRA_DISPATCH.clear()
        _LAST_MONOMER_EXTRA_DISPATCH.update({"dispatched": False, "reason": "uncalled"})
        for k in _MONOMER_DISPATCH_COUNTERS:
            _MONOMER_DISPATCH_COUNTERS[k] = 0


def _record_evo_dispatch(info: dict[str, Any]) -> None:
    with _DISPATCH_LOCK:
        _LAST_MONOMER_DISPATCH.clear()
        _LAST_MONOMER_DISPATCH.update(info)
        if info.get("dispatched"):
            _MONOMER_DISPATCH_COUNTERS["evo_dispatched"] += 1
        else:
            _MONOMER_DISPATCH_COUNTERS["evo_fallback"] += 1
            if info.get("reason") == "missing_prepacked_slab":
                _MONOMER_DISPATCH_COUNTERS["missing_prepacked_slab"] += 1


def _record_extra_dispatch(info: dict[str, Any]) -> None:
    with _DISPATCH_LOCK:
        _LAST_MONOMER_EXTRA_DISPATCH.clear()
        _LAST_MONOMER_EXTRA_DISPATCH.update(info)
        if info.get("dispatched"):
            _MONOMER_DISPATCH_COUNTERS["extra_dispatched"] += 1
        else:
            _MONOMER_DISPATCH_COUNTERS["extra_fallback"] += 1


def _gc_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(cfg, key, default)


def _is_training_active(flag: Any) -> bool:
    """Return True if ``flag`` is truthy OR a dynamic JAX tracer (fail closed, no TracerBoolConversionError)."""
    if flag is None or flag is False:
        return False
    if isinstance(flag, jax.core.Tracer):
        return True
    if isinstance(flag, (bool, np.bool_, int, float, np.integer, np.floating)):
        return bool(flag)
    try:
        return bool(np.any(np.asarray(flag)))
    except Exception:
        return True


def _peek_safe_key(safe_key: Any) -> Any:
    """Inspect the underlying PRNG key array WITHOUT consuming ``SafeKey._used``."""
    if hasattr(safe_key, "_key"):
        return safe_key._key
    return safe_key


def _ad_tracer_classes() -> tuple[type, ...]:
    classes: list[type] = []
    for mod_path in ("jax._src.interpreters.ad", "jax.interpreters.ad"):
        try:
            parts = mod_path.split(".")
            mod: Any = __import__(mod_path, fromlist=[parts[-1]])
        except Exception:
            continue
        for attr in ("JVPTracer", "LinearizeTracer"):
            cls = getattr(mod, attr, None)
            if isinstance(cls, type) and cls not in classes:
                classes.append(cls)
    return tuple(classes)


_AD_TRACER_TYPES: tuple[type, ...] = _ad_tracer_classes()


def is_ad_tracer(x: Any, *, _max_depth: int = 8) -> bool:
    """Return True iff ``x`` is (or wraps) a JAX forward/reverse AD tracer.

    Detects both ``JVPTracer`` (``jax.jvp``) and ``LinearizeTracer``
    (``jax.grad`` / ``jax.vjp`` / ``jax.linearize`` / ``jax.jit(jax.grad(...))``),
    and unwraps nested tracers such as ``BatchTracer(LinearizeTracer(...))`` from
    ``jax.grad(jax.vmap(...))`` or ``jax.vmap(jax.grad(...))``.
    Plain ``DynamicJaxprTracer`` (``jax.jit``) and ``BatchTracer`` (``jax.vmap``)
    return ``False``.
    """
    cur = x
    for _ in range(_max_depth):
        if cur is None or not isinstance(cur, jax.core.Tracer):
            return False
        if _AD_TRACER_TYPES and isinstance(cur, _AD_TRACER_TYPES):
            return True
        cls_name = type(cur).__name__
        if cls_name in ("JVPTracer", "LinearizeTracer"):
            return True
        nxt = getattr(cur, "val", None)
        if nxt is None or nxt is cur:
            nxt = getattr(cur, "primal", None)
        if nxt is None or nxt is cur:
            return False
        cur = nxt
    return False


def monomer_native_trunk_enabled() -> bool:
    """Return True when the native CUDA T0 monomer trunk is active (default ON on CUDA)."""
    raw = _afm_env.get_env_str(MONOMER_NATIVE_TRUNK_AFM_ENV, (MONOMER_NATIVE_TRUNK_ENV,), "").strip().lower()
    if raw in _FALSE_VALUES:
        return False
    if raw and raw not in _TRUE_VALUES:
        return False
    return bool(trunk_ops.native_trunk_enabled())


def monomer_native_trunk_min_l() -> int:
    """Minimum padded residue length ``L`` for monomer native CUDA T0 dispatch.

    Calibrated on RTX 5090 (500 W, ``params_model_1_ptm.npz``, 3 recycles):
    JAX XLA beats native T0 at ``L=64`` (``0.88x``) and ``L=80`` (``0.93x``),
    while native T0 wins monotonically from ``L=96`` (``1.09x``) through
    ``L=192`` (``1.58x`` BF16 / ``1.67x`` FP8) and ``L=457`` (``1.66x`` / ``1.80x``).
    Override with ``TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L=0`` to force all lengths.
    """
    raw = _afm_env.get_env_str(MONOMER_NATIVE_TRUNK_MIN_L_AFM_ENV, (MONOMER_NATIVE_TRUNK_MIN_L_ENV,), "").strip()
    if not raw:
        return DEFAULT_MONOMER_NATIVE_TRUNK_MIN_L
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_MONOMER_NATIVE_TRUNK_MIN_L
    return max(1, val)


def monomer_native_extra_enabled() -> bool:
    """Return True when native CUDA T0 empty-Extra-MSA is active for monomer."""
    return bool(monomer_native_trunk_enabled() and trunk_ops.native_aux_enabled())


def _check_monomer_pair_sublayers(evoformer_config: Any) -> tuple[bool, str]:
    tm_out = evoformer_config.triangle_multiplication_outgoing
    tm_in = evoformer_config.triangle_multiplication_incoming
    ta_s = evoformer_config.triangle_attention_starting_node
    ta_e = evoformer_config.triangle_attention_ending_node
    pt = evoformer_config.pair_transition
    if int(tm_out.num_intermediate_channel) != 128:
        return False, "tm_out_num_intermediate_channel!=128"
    if int(tm_in.num_intermediate_channel) != 128:
        return False, "tm_in_num_intermediate_channel!=128"
    if str(tm_out.equation) != "ikc,jkc->ijc":
        return False, f"tm_out_equation={tm_out.equation}"
    if str(tm_in.equation) != "kjc,kic->ijc":
        return False, f"tm_in_equation={tm_in.equation}"
    if int(ta_s.num_head) != 4:
        return False, "ta_start_num_head!=4"
    if int(ta_e.num_head) != 4:
        return False, "ta_end_num_head!=4"
    if not bool(_gc_get(ta_s, "gating", True)):
        return False, "ta_start_gating_disabled"
    if not bool(_gc_get(ta_e, "gating", True)):
        return False, "ta_end_gating_disabled"
    if str(_gc_get(ta_s, "orientation", "per_row")) != "per_row":
        return False, f"ta_start_orientation={_gc_get(ta_s, 'orientation')}"
    if str(_gc_get(ta_e, "orientation", "per_column")) != "per_column":
        return False, f"ta_end_orientation={_gc_get(ta_e, 'orientation')}"
    if int(pt.num_intermediate_factor) != 4:
        return False, "pt_factor!=4"
    return True, "ok"


def _dropout_config_matches_native(evoformer_config: Any, *, include_msa: bool) -> bool:
    tm_out = evoformer_config.triangle_multiplication_outgoing
    tm_in = evoformer_config.triangle_multiplication_incoming
    ta_s = evoformer_config.triangle_attention_starting_node
    ta_e = evoformer_config.triangle_attention_ending_node
    pt = evoformer_config.pair_transition
    opm = evoformer_config.outer_product_mean
    if (
        float(tm_out.dropout_rate) != prng_pack.RATE_PAIR
        or float(tm_in.dropout_rate) != prng_pack.RATE_PAIR
        or float(ta_s.dropout_rate) != prng_pack.RATE_PAIR
        or float(ta_e.dropout_rate) != prng_pack.RATE_PAIR
        or float(pt.dropout_rate) != 0.0
        or float(_gc_get(opm, "dropout_rate", 0.0)) != 0.0
        or not bool(_gc_get(tm_out, "shared_dropout", True))
        or not bool(_gc_get(tm_in, "shared_dropout", True))
        or not bool(_gc_get(ta_s, "shared_dropout", True))
        or not bool(_gc_get(ta_e, "shared_dropout", True))
        or str(_gc_get(tm_out, "orientation", "per_row")) != "per_row"
        or str(_gc_get(tm_in, "orientation", "per_row")) != "per_row"
    ):
        return False
    if include_msa:
        mr = evoformer_config.msa_row_attention_with_pair_bias
        mc = evoformer_config.msa_column_attention
        mt = evoformer_config.msa_transition
        if (
            float(mr.dropout_rate) != prng_pack.RATE_MSA_ROW
            or not bool(_gc_get(mr, "shared_dropout", True))
            or str(_gc_get(mr, "orientation", "per_row")) != "per_row"
            or float(mc.dropout_rate) != 0.0
            or float(mt.dropout_rate) != 0.0
        ):
            return False
    return True


def monomer_native_trunk_eligible(
    *,
    evoformer_config: Any,
    global_config: Any,
    model_family: str = "monomer",
    num_blocks: int = 48,
    n_msa: int | None = None,
    l_dim: int | None = None,
    pair_l_dim: int | None = None,
    pair_c_z: int | None = None,
    c_m: int | None = None,
    require_bwd: bool = False,
    is_training: bool = False,
) -> tuple[bool, str]:
    """Centralized eligibility predicate for monomer native CUDA T0 Evoformer."""
    if require_bwd:
        return False, "monomer_t0_bwd_unsupported"
    if _is_training_active(is_training):
        return False, "is_training"
    if not monomer_native_trunk_enabled():
        return False, "disabled"
    if jax.default_backend() != "gpu":
        return False, "non_gpu_backend"
    if model_family != "monomer":
        return False, f"model_family={model_family}"
    try:
        from ariax_formers.core import cuda_env as _accel_cuda

        cc = _accel_cuda.cuda_compute_capability()
        try:
            trunk_build.arch_flags(cc)
        except RuntimeError:
            return False, (
                "unsupported_sm100a" if cc == (10, 0) else f"unsupported_cc_{cc[0]}_{cc[1]}"
            )
    except Exception:
        pass
    if bool(_gc_get(global_config, "use_cueq", False)):
        return False, "use_cueq_enabled"
    if not bool(_gc_get(global_config, "bfloat16", False)):
        return False, "not_bfloat16"
    fk = _gc_get(global_config, "fast_kernels", True)
    if fk is not None and not bool(fk):
        return False, "fast_kernels_disabled"
    if bool(_gc_get(global_config, "multimer_mode", False)):
        return False, "multimer_mode_enabled"
    nb = int(num_blocks)
    if nb < 1 or nb > trunk_build.TC2_MAX_EVOFORMER_BLOCKS:
        return False, f"num_blocks={nb}"
    if n_msa is not None and (int(n_msa) < 1 or int(n_msa) > 8):
        return False, f"n_msa={n_msa}"
    if c_m is not None and int(c_m) != 256:
        return False, f"c_m={c_m}"
    if pair_c_z is not None and int(pair_c_z) != 128:
        return False, f"c_z={pair_c_z}"
    if l_dim is not None and (int(l_dim) <= 0 or int(l_dim) > 2048):
        return False, f"l_dim={l_dim}"
    if l_dim is not None:
        min_l = monomer_native_trunk_min_l()
        if int(l_dim) < min_l:
            return False, f"l_dim_below_min:{int(l_dim)}<{min_l}"
    if l_dim is not None and pair_l_dim is not None and int(pair_l_dim) != int(l_dim):
        return False, f"pair_l_mismatch={pair_l_dim}!={l_dim}"
    if bool(evoformer_config.outer_product_mean.first):
        return False, "opm_first_must_be_false"
    if int(evoformer_config.outer_product_mean.num_outer_channel) != 32:
        return False, "opm_num_outer_channel!=32"
    if int(evoformer_config.msa_row_attention_with_pair_bias.num_head) != 8:
        return False, "mr_num_head!=8"
    if not bool(_gc_get(evoformer_config.msa_row_attention_with_pair_bias, "gating", True)):
        return False, "mr_gating_disabled"
    if int(evoformer_config.msa_column_attention.num_head) != 8:
        return False, "mc_num_head!=8"
    if not bool(_gc_get(evoformer_config.msa_column_attention, "gating", True)):
        return False, "mc_gating_disabled"
    if int(evoformer_config.msa_transition.num_intermediate_factor) != 4:
        return False, "mt_factor!=4"
    ok_pair, reason_pair = _check_monomer_pair_sublayers(evoformer_config)
    if not ok_pair:
        return False, reason_pair
    return True, "ok"


# ---------------------------------------------------------------------------
# Strict parameter validation & slab packing (fail closed on any mismatch)
# ---------------------------------------------------------------------------

def _check_leaf(
    scope_dict: Any,
    scope_rel: str,
    leaf_name: str,
    expected_shape: tuple[int, ...],
) -> tuple[bool, str]:
    if not isinstance(scope_dict, Mapping):
        return False, f"missing_scope:{scope_rel}"
    if leaf_name not in scope_dict:
        return False, f"missing_leaf:{scope_rel}.{leaf_name}"
    val = scope_dict[leaf_name]
    shape = getattr(val, "shape", None)
    dtype = getattr(val, "dtype", None)
    if shape is None or dtype is None:
        return False, f"invalid_leaf:{scope_rel}.{leaf_name}"
    if tuple(int(d) for d in shape) != expected_shape:
        return False, f"shape:{scope_rel}.{leaf_name}:got={tuple(shape)}:want={expected_shape}"
    try:
        dt = jnp.dtype(dtype)
        if dt not in _ALLOWED_PARAM_DTYPES:
            return False, f"dtype:{scope_rel}.{leaf_name}:got={dt}"
    except Exception:
        return False, f"dtype:{scope_rel}.{leaf_name}:got={dtype}"
    return True, "ok"


def _validate_trimul_params(
    get_sub: Any, name: str, nb: int
) -> tuple[bool, str]:
    p_proj = get_sub(f"{name}/projection")
    if p_proj is not None:
        specs = (
            (f"{name}/projection", "weights", (nb, 128, 256)),
            (f"{name}/projection", "bias", (nb, 256)),
            (f"{name}/gate", "weights", (nb, 128, 256)),
            (f"{name}/gate", "bias", (nb, 256)),
            (f"{name}/left_norm_input", "scale", (nb, 128)),
            (f"{name}/left_norm_input", "offset", (nb, 128)),
            (f"{name}/center_norm", "scale", (nb, 128)),
            (f"{name}/center_norm", "offset", (nb, 128)),
        )
    else:
        specs = (
            (f"{name}/left_projection", "weights", (nb, 128, 128)),
            (f"{name}/left_projection", "bias", (nb, 128)),
            (f"{name}/right_projection", "weights", (nb, 128, 128)),
            (f"{name}/right_projection", "bias", (nb, 128)),
            (f"{name}/left_gate", "weights", (nb, 128, 128)),
            (f"{name}/left_gate", "bias", (nb, 128)),
            (f"{name}/right_gate", "weights", (nb, 128, 128)),
            (f"{name}/right_gate", "bias", (nb, 128)),
            (f"{name}/layer_norm_input", "scale", (nb, 128)),
            (f"{name}/layer_norm_input", "offset", (nb, 128)),
            (f"{name}/center_layer_norm", "scale", (nb, 128)),
            (f"{name}/center_layer_norm", "offset", (nb, 128)),
        )
    specs = specs + (
        (f"{name}/output_projection", "weights", (nb, 128, 128)),
        (f"{name}/output_projection", "bias", (nb, 128)),
        (f"{name}/gating_linear", "weights", (nb, 128, 128)),
        (f"{name}/gating_linear", "bias", (nb, 128)),
    )
    for rel, leaf, shp in specs:
        ok, reason = _check_leaf(get_sub(rel), rel, leaf, shp)
        if not ok:
            return False, reason
    return True, "ok"


def _validate_triattn_params(
    get_sub: Any, name: str, nb: int
) -> tuple[bool, str]:
    specs = (
        (name, "feat_2d_weights", (nb, 128, 4)),
        (f"{name}/query_norm", "scale", (nb, 128)),
        (f"{name}/query_norm", "offset", (nb, 128)),
        (f"{name}/attention", "query_w", (nb, 128, 4, 32)),
        (f"{name}/attention", "key_w", (nb, 128, 4, 32)),
        (f"{name}/attention", "value_w", (nb, 128, 4, 32)),
        (f"{name}/attention", "gating_w", (nb, 128, 4, 32)),
        (f"{name}/attention", "gating_b", (nb, 4, 32)),
        (f"{name}/attention", "output_w", (nb, 4, 32, 128)),
        (f"{name}/attention", "output_b", (nb, 128)),
    )
    for rel, leaf, shp in specs:
        ok, reason = _check_leaf(get_sub(rel), rel, leaf, shp)
        if not ok:
            return False, reason
    return True, "ok"


def validate_monomer_evoformer_params(
    model_parameters: Any,
    *,
    num_blocks: int = 48,
) -> tuple[bool, str]:
    """Validate all 9 monomer Evoformer sublayer scopes, shapes, and dtypes."""
    nb = int(num_blocks)
    if nb < 1 or nb > trunk_build.TC2_MAX_EVOFORMER_BLOCKS:
        return False, f"num_blocks={nb}"
    if not isinstance(model_parameters, Mapping):
        return False, "params_not_mapping"

    def _get_sub(rel: str) -> Any:
        return model_parameters.get(f"{_EVO_SCOPE}/{rel}")

    for tm_name in ("triangle_multiplication_outgoing", "triangle_multiplication_incoming"):
        ok, reason = _validate_trimul_params(_get_sub, tm_name, nb)
        if not ok:
            return False, reason
    for ta_name in ("triangle_attention_starting_node", "triangle_attention_ending_node"):
        ok, reason = _validate_triattn_params(_get_sub, ta_name, nb)
        if not ok:
            return False, reason

    specs = (
        ("outer_product_mean/layer_norm_input", "scale", (nb, 256)),
        ("outer_product_mean/layer_norm_input", "offset", (nb, 256)),
        ("outer_product_mean/left_projection", "weights", (nb, 256, 32)),
        ("outer_product_mean/left_projection", "bias", (nb, 32)),
        ("outer_product_mean/right_projection", "weights", (nb, 256, 32)),
        ("outer_product_mean/right_projection", "bias", (nb, 32)),
        ("outer_product_mean", "output_w", (nb, 32, 32, 128)),
        ("outer_product_mean", "output_b", (nb, 128)),
        ("msa_row_attention_with_pair_bias/query_norm", "scale", (nb, 256)),
        ("msa_row_attention_with_pair_bias/query_norm", "offset", (nb, 256)),
        ("msa_row_attention_with_pair_bias/feat_2d_norm", "scale", (nb, 128)),
        ("msa_row_attention_with_pair_bias/feat_2d_norm", "offset", (nb, 128)),
        ("msa_row_attention_with_pair_bias", "feat_2d_weights", (nb, 128, 8)),
        ("msa_row_attention_with_pair_bias/attention", "query_w", (nb, 256, 8, 32)),
        ("msa_row_attention_with_pair_bias/attention", "key_w", (nb, 256, 8, 32)),
        ("msa_row_attention_with_pair_bias/attention", "value_w", (nb, 256, 8, 32)),
        ("msa_row_attention_with_pair_bias/attention", "gating_w", (nb, 256, 8, 32)),
        ("msa_row_attention_with_pair_bias/attention", "gating_b", (nb, 8, 32)),
        ("msa_row_attention_with_pair_bias/attention", "output_w", (nb, 8, 32, 256)),
        ("msa_row_attention_with_pair_bias/attention", "output_b", (nb, 256)),
        ("msa_column_attention/query_norm", "scale", (nb, 256)),
        ("msa_column_attention/query_norm", "offset", (nb, 256)),
        ("msa_column_attention/attention", "query_w", (nb, 256, 8, 32)),
        ("msa_column_attention/attention", "key_w", (nb, 256, 8, 32)),
        ("msa_column_attention/attention", "value_w", (nb, 256, 8, 32)),
        ("msa_column_attention/attention", "gating_w", (nb, 256, 8, 32)),
        ("msa_column_attention/attention", "gating_b", (nb, 8, 32)),
        ("msa_column_attention/attention", "output_w", (nb, 8, 32, 256)),
        ("msa_column_attention/attention", "output_b", (nb, 256)),
        ("msa_transition/input_layer_norm", "scale", (nb, 256)),
        ("msa_transition/input_layer_norm", "offset", (nb, 256)),
        ("msa_transition/transition1", "weights", (nb, 256, 1024)),
        ("msa_transition/transition1", "bias", (nb, 1024)),
        ("msa_transition/transition2", "weights", (nb, 1024, 256)),
        ("msa_transition/transition2", "bias", (nb, 256)),
        ("pair_transition/input_layer_norm", "scale", (nb, 128)),
        ("pair_transition/input_layer_norm", "offset", (nb, 128)),
        ("pair_transition/transition1", "weights", (nb, 128, 512)),
        ("pair_transition/transition1", "bias", (nb, 512)),
        ("pair_transition/transition2", "weights", (nb, 512, 128)),
        ("pair_transition/transition2", "bias", (nb, 128)),
    )
    for rel, leaf, shp in specs:
        ok, reason = _check_leaf(_get_sub(rel), rel, leaf, shp)
        if not ok:
            return False, reason
    return True, "ok"


def validate_monomer_extra_msa_params(
    model_parameters: Any,
    *,
    num_blocks: int = 4,
) -> tuple[bool, str]:
    """Validate monomer ExtraMsaStack pair + OPM output_b scopes, shapes, and dtypes."""
    nb = int(num_blocks)
    if nb < 1 or nb > 4:
        return False, f"extra_num_blocks={nb}"
    if not isinstance(model_parameters, Mapping):
        return False, "params_not_mapping"

    def _get_sub(rel: str) -> Any:
        return model_parameters.get(f"{_EXTRA_SCOPE}/{rel}")

    for tm_name in ("triangle_multiplication_outgoing", "triangle_multiplication_incoming"):
        ok, reason = _validate_trimul_params(_get_sub, tm_name, nb)
        if not ok:
            return False, reason
    for ta_name in ("triangle_attention_starting_node", "triangle_attention_ending_node"):
        ok, reason = _validate_triattn_params(_get_sub, ta_name, nb)
        if not ok:
            return False, reason

    specs = (
        ("pair_transition/input_layer_norm", "scale", (nb, 128)),
        ("pair_transition/input_layer_norm", "offset", (nb, 128)),
        ("pair_transition/transition1", "weights", (nb, 128, 512)),
        ("pair_transition/transition1", "bias", (nb, 512)),
        ("pair_transition/transition2", "weights", (nb, 512, 128)),
        ("pair_transition/transition2", "bias", (nb, 128)),
        ("outer_product_mean", "output_b", (nb, 128)),
    )
    for rel, leaf, shp in specs:
        ok, reason = _check_leaf(_get_sub(rel), rel, leaf, shp)
        if not ok:
            return False, reason
    return True, "ok"


def pack_monomer_evoformer_slab(
    model_parameters: Mapping[str, Any],
    *,
    num_blocks: int = 48,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
) -> trunk_ops._NativeTrunkSlab | None:
    """Validate and pre-pack monomer 48-block Evoformer params into a verified slab.

    Returns ``None`` (fail closed to JAX) if any expected key, shape, or dtype
    is missing or incompatible.
    """
    nb = int(num_blocks)
    ok, _reason = validate_monomer_evoformer_params(model_parameters, num_blocks=nb)
    if not ok:
        return None
    raw = trunk_ops.pack_model_evoformer_slab(
        model_parameters, num_blocks=nb, cc=cc, cmdbuf=cmdbuf
    )
    if isinstance(raw, trunk_ops._NativeTrunkSlab):
        return raw
    return trunk_ops._NativeTrunkSlab(
        raw,
        is_full_evo=True,
        stage_kind="main",
        num_blocks=nb,
    )


def pack_monomer_extra_msa_slab(
    model_parameters: Mapping[str, Any],
    *,
    num_blocks: int = 4,
    cc: tuple[int, int] | None = None,
    cmdbuf: bool = True,
) -> trunk_ops._NativeTrunkSlab | None:
    """Validate and pre-pack monomer 4-block empty-Extra-MSA params into a verified slab.

    Returns ``None`` (fail closed to JAX) if any expected key, shape, or dtype
    is missing or incompatible.
    """
    nb = int(num_blocks)
    ok, _reason = validate_monomer_extra_msa_params(model_parameters, num_blocks=nb)
    if not ok:
        return None
    return trunk_ops.pack_model_extra_msa_slab(
        model_parameters, num_blocks=nb, cc=cc, cmdbuf=cmdbuf
    )


# ---------------------------------------------------------------------------
# Direct forward-only T0 FFI calls (opm_first=0, TC2_TAPE_TIER_0_NONE)
# ---------------------------------------------------------------------------

def evoformer_48_monomer_t0_fwd(
    m_in: jax.Array,
    z_in: jax.Array,
    seq_mask_u8: jax.Array,
    msa_mask_u8: jax.Array,
    slab: Any,
    *,
    num_blocks: int = 48,
    keep_msa_u8: jax.Array | None = None,
    keep_pair_u8: jax.Array | None = None,
    msa_kr_f32: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Forward-only ``T0`` (``TC2_TAPE_TIER_0_NONE``, ``opm_first=0``) Evoformer call."""
    if is_ad_tracer(m_in) or is_ad_tracer(z_in):
        raise ValueError(
            "evoformer_48_monomer_t0_fwd is forward-only (T0) and does not support AD/gradients"
        )
    nb = int(num_blocks)
    if nb < 1 or nb > trunk_build.TC2_MAX_EVOFORMER_BLOCKS:
        raise ValueError(f"Unsupported monomer num_blocks={nb}; expected 1..48")
    n_msa, l_dim, c_m = int(m_in.shape[0]), int(m_in.shape[1]), int(m_in.shape[2])
    if n_msa < 1 or n_msa > 8 or c_m != 256:
        raise ValueError(f"Unsupported monomer m_in shape {m_in.shape}")
    if l_dim <= 0 or l_dim > 2048 or tuple(int(d) for d in z_in.shape) != (l_dim, l_dim, 128):
        raise ValueError(f"Unsupported monomer z_in shape {z_in.shape} for L={l_dim}")

    raw_slab, eff_full_evo = trunk_ops._unwrap_slab_provenance(slab, True)
    if not eff_full_evo:
        raise ValueError("PAIR_ONLY slab rejected for monomer FULL_EVO T0 trunk")

    lib, arch_tag, dev_ord = trunk_ops.ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]

    mxfp8_epoch = 0
    if isinstance(slab, trunk_ops._NativeTrunkSlab):
        mxfp8_epoch = int(getattr(slab, "_mxfp8_epoch", 0) or 0)
    if trunk_ops.fp8_enabled() and arch_tag == "sm120a":
        if not trunk_ops._is_jax_tracer(raw_slab):
            mxfp8_epoch = trunk_ops._prepare_mxfp8_slab_impl(
                raw_slab,
                nb,
                arch_tag=arch_tag,
                dev_ord=dev_ord,
                lib=lib,
                slab_is_full_evo=True,
            )
        elif mxfp8_epoch == 0:
            raise ValueError(
                "Cannot run sm_120a MXFP8 on a traced monomer slab without a pre-registered "
                "non-zero mxfp8_epoch; pack outside jax.jit with AFM_FP8=1 (or BC2_CUDA_FP8=1)"
            )

    p0 = trunk_ops._plan_for_call(
        aid,
        l_dim,
        nb,
        trunk_build.TC2_TAPE_TIER_0_NONE,
        0,
        False,  # opm_first=False (monomer sublayer order!)
        0,
        0,
        n_msa=n_msa,
        include_ext_reclaim=True,
        dev_ord=dev_ord,
    )
    # Match trunk_ops.py nosave/T0 behavior: T0 saves 0 tape bytes, and the planner
    # still populates exact peak_scratch_bytes even when conservative resident-model
    # accounting reports TC2_ERR_OOM against remaining JAX BFC headroom.
    if p0.status not in (trunk_build.TC2_OK, trunk_build.TC2_ERR_OOM) or int(p0.peak_scratch_bytes) <= 0:
        raise RuntimeError(f"Monomer T0 tape plan failed: status={p0.status}")
    extra = int(lib.tc2_trunk_extra_scratch_bytes(l_dim, n_msa, 1))
    sc0_bytes = max(256, int(p0.peak_scratch_bytes) + extra)

    mx_lo, mx_hi = trunk_ops._split_epoch_i32(mxfp8_epoch)
    attrs = dict(
        arch_id=np.int32(aid),
        num_blocks=np.int32(nb),
        preset=np.int32(trunk_build.TC2_TAPE_TIER_0_NONE),
        use_dropout=np.int32(1 if use_dropout else 0),
        custom_save_mask=np.int32(0),
        graded_full_blocks=np.int32(0),
        graded_high_preset=np.int32(0),
        high_save_mask=np.int32(0),
        opm_first=np.int32(0),
        ta_layout_mode=np.int32(0),
        ta_db_atomic_mode=np.int32(0),
        eps_tm_in=np.float32(1e-5),
        eps_tm_out=np.float32(1e-5),
        eps_ta=np.float32(1e-5),
        eps_pt=np.float32(1e-5),
        eps_msa=np.float32(1e-5),
        block_tap_idx=np.int32(-1),
        slab_is_full_evo=np.int32(1),
        run_flags=trunk_ops.capture_run_flags(),
        mxfp8_epoch_lo=mx_lo,
        mxfp8_epoch_hi=mx_hi,
    )

    km = (
        jnp.asarray(keep_msa_u8, jnp.uint8)
        if (use_dropout and keep_msa_u8 is not None)
        else jnp.ones((nb, l_dim, 256), jnp.uint8)
    )
    kp = (
        jnp.asarray(keep_pair_u8, jnp.uint8)
        if (use_dropout and keep_pair_u8 is not None)
        else jnp.ones((nb, 4, l_dim, 128), jnp.uint8)
    )
    mkr = (
        jnp.asarray(msa_kr_f32, jnp.float32).reshape((1,))
        if (use_dropout and msa_kr_f32 is not None)
        else jnp.asarray([1.0], jnp.float32)
    )
    pkr = (
        jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,))
        if (use_dropout and pair_kr_f32 is not None)
        else jnp.asarray([1.0], jnp.float32)
    )

    nosave_name = trunk_ops._target_name(
        "tc2_trunk_evo_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf
    )
    res = jax.ffi.ffi_call(
        nosave_name,
        (
            jax.ShapeDtypeStruct((n_msa, l_dim, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((sc0_bytes,), jnp.uint8),
            jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES,), jnp.uint8),
        ),
        vmap_method="sequential",
    )(
        jnp.asarray(m_in, jnp.bfloat16),
        jnp.asarray(z_in, jnp.bfloat16),
        jnp.asarray(seq_mask_u8, jnp.uint8),
        jnp.asarray(msa_mask_u8, jnp.uint8),
        raw_slab,
        km,
        kp,
        mkr,
        pkr,
        **attrs,
    )
    return res[0], res[1]


def extra_msa_monomer_t0_fwd(
    z_in: jax.Array,
    seq_mask_u8: jax.Array,
    extra_msa_mask_u8: jax.Array,
    slab: Any,
    *,
    num_blocks: int = 4,
    keep_extra_pair_u8: jax.Array | None = None,
    pair_kr_f32: jax.Array | None = None,
    use_dropout: bool = False,
    use_bf16_opm_denom: bool = True,
    eps: float = 1e-5,
    cmdbuf: bool = True,
    cc: tuple[int, int] | None = None,
) -> jax.Array:
    """Forward-only ``T0`` empty-Extra-MSA stack call (``tc2_trunk_extra_msa_fwd_nosave``)."""
    if is_ad_tracer(z_in):
        raise ValueError(
            "extra_msa_monomer_t0_fwd is forward-only (T0) and does not support AD/gradients"
        )
    nb = int(num_blocks)
    l_dim = int(z_in.shape[0])
    if nb < 1 or nb > 4:
        raise ValueError(f"Unsupported extra_msa num_blocks={nb}; expected 1..4")
    if l_dim <= 0 or l_dim > 2048 or tuple(int(d) for d in z_in.shape) != (l_dim, l_dim, 128):
        raise ValueError(f"Unsupported extra_msa z_in shape {z_in.shape}")

    lib, arch_tag, dev_ord = trunk_ops.ensure_trunk_registered(cc=cc, cmdbuf=cmdbuf)
    aid = trunk_build.ARCH_IDS[arch_tag]
    raw_slab = trunk_ops._unwrap_stage_slab_provenance(
        slab, "extra", expected_arch_id=aid, expected_num_blocks=nb
    )
    _, sc0_b = trunk_ops._query_extra_msa_sizes(
        lib, aid, l_dim, nb, trunk_build.TC2_TAPE_TIER_0_NONE, opm_first=False
    )
    kp = (
        jnp.asarray(keep_extra_pair_u8, jnp.uint8)
        if (use_dropout and keep_extra_pair_u8 is not None)
        else jnp.ones((nb, 4, l_dim, 128), jnp.uint8)
    )
    pkr = (
        jnp.asarray(pair_kr_f32, jnp.float32).reshape((1,))
        if (use_dropout and pair_kr_f32 is not None)
        else jnp.asarray([1.0], jnp.float32)
    )
    nosave_name = trunk_ops._target_name(
        "tc2_trunk_extra_msa_fwd_nosave", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf
    )
    attrs = dict(
        arch_id=np.int32(aid),
        num_blocks=np.int32(nb),
        preset=np.int32(trunk_build.TC2_TAPE_TIER_0_NONE),
        use_dropout=np.int32(1 if use_dropout else 0),
        opm_first=np.int32(0),
        use_bf16_opm_denom=np.int32(1 if use_bf16_opm_denom else 0),
        eps_tm_in=np.float32(eps),
        eps_tm_out=np.float32(eps),
        eps_ta=np.float32(eps),
        eps_pt=np.float32(eps),
    )
    return jax.ffi.ffi_call(
        nosave_name,
        (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1,), jnp.uint32),
            jax.ShapeDtypeStruct((max(256, int(sc0_b)),), jnp.uint8),
            jax.ShapeDtypeStruct((trunk_build.TC2_CUBLAS_WS_BYTES,), jnp.uint8),
        ),
        vmap_method="sequential",
    )(
        jnp.asarray(z_in, jnp.bfloat16),
        jnp.asarray(seq_mask_u8, jnp.uint8),
        jnp.asarray(extra_msa_mask_u8, jnp.uint8),
        raw_slab,
        kp,
        pkr,
        **attrs,
    )[0]


# ---------------------------------------------------------------------------
# Modules.py hooks (fail closed cleanly to JAX on any unsupported case)
# ---------------------------------------------------------------------------

def _run_evo_t0_with_ad_fallback(
    msa_in: jax.Array,
    pair_in: jax.Array,
    seq_mask: jax.Array,
    msa_mask: jax.Array,
    prepacked_slab: Any,
    *,
    nb: int,
    l_dim: int,
    raw_key: jax.Array | None,
    use_dropout: Any,
    skip_all_dropout: bool,
    cmdbuf: bool,
    jax_fallback: Callable | None,
    fallback_params: Any,
    tri_attn_kv_perm: Any,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Run monomer Evoformer T0 FFI wrapped in ``custom_jvp`` for staged AD safety.

    On pure forward inference (``jax.jit``), ``defjvp`` is never traced and
    ``fallback_params`` is DCE'd away with zero runtime overhead. Under staged AD
    (``grad(jit(...))`` / ``grad(checkpoint(...))``), ``defjvp`` delegates cleanly
    to the exact pure-JAX Evoformer fallback so both activation and parameter
    gradients match pure-JAX without hitting an undifferentiable FFI primitive.
    """
    def _native_primal(m_a, z_a, s_mask, m_mask, slab_a, key_a, udrop_a):
        keep_msa = None
        keep_pair = None
        msa_kr_f32 = None
        pair_kr_f32 = None
        use_drop = False
        next_carry = None
        if not skip_all_dropout:
            msa_kr = prng_pack._weak_keep_rate(prng_pack.RATE_MSA_ROW, udrop_a)
            pair_kr = prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, udrop_a)
            next_carry, keep_msa, keep_pair = prng_pack.draw_evo_masks(
                key_a,
                L=l_dim,
                num_blocks=nb,
                c_m=256,
                c_z=128,
                opm_first=False,
                msa_kr=msa_kr,
                pair_kr=pair_kr,
                write_msa=True,
                write_pair=True,
                cmdbuf=cmdbuf,
            )
            msa_kr_f32 = jnp.asarray(msa_kr, dtype=jnp.bfloat16).astype(jnp.float32).reshape((1,))
            pair_kr_f32 = jnp.asarray(pair_kr, dtype=jnp.bfloat16).astype(jnp.float32).reshape((1,))
            use_drop = True
        seq_mask_u8 = (s_mask > 0.5).astype(jnp.uint8)
        msa_mask_u8 = (m_mask > 0.5).astype(jnp.uint8)
        m_out, z_out = evoformer_48_monomer_t0_fwd(
            m_a,
            z_a,
            seq_mask_u8,
            msa_mask_u8,
            slab_a,
            num_blocks=nb,
            keep_msa_u8=keep_msa,
            keep_pair_u8=keep_pair,
            msa_kr_f32=msa_kr_f32,
            pair_kr_f32=pair_kr_f32,
            use_dropout=use_drop,
            cmdbuf=cmdbuf,
        )
        return m_out, z_out, next_carry

    if jax_fallback is None:
        return _native_primal(msa_in, pair_in, seq_mask, msa_mask, prepacked_slab, raw_key, use_dropout)

    if skip_all_dropout:
        @jax.custom_jvp
        def _evo_cjvp_nodrop(m_a, z_a, fb_p, s_mask, m_mask, slab_a, kvp_a):
            del fb_p, kvp_a
            m_o, z_o, _ = _native_primal(m_a, z_a, s_mask, m_mask, slab_a, None, False)
            return m_o, z_o

        @_evo_cjvp_nodrop.defjvp
        def _evo_cjvp_nodrop_jvp(primals, tangents):
            m_p, z_p, fb_p, sm_p, mm_p, _slab_p, kvp_p = primals
            m_t, z_t, fb_t, sm_t, mm_t, _slab_t, _kvp_t = tangents

            def _body(mi, zi, fbp, smi, mmi):
                (mo, zo), _nc = jax_fallback(mi, zi, fbp, smi, mmi, None, False, kvp_p)
                return mo, zo

            return jax.jvp(_body, (m_p, z_p, fb_p, sm_p, mm_p), (m_t, z_t, fb_t, sm_t, mm_t))

        m_out, z_out = _evo_cjvp_nodrop(
            msa_in, pair_in, fallback_params, seq_mask, msa_mask, prepacked_slab, tri_attn_kv_perm
        )
        return m_out, z_out, None

    udrop_arr = jnp.asarray(use_dropout, dtype=jnp.bool_)

    @jax.custom_jvp
    def _evo_cjvp_drop(m_a, z_a, fb_p, s_mask, m_mask, slab_a, key_a, udrop_a, kvp_a):
        del fb_p, kvp_a
        return _native_primal(m_a, z_a, s_mask, m_mask, slab_a, key_a, udrop_a)

    @_evo_cjvp_drop.defjvp
    def _evo_cjvp_drop_jvp(primals, tangents):
        m_p, z_p, fb_p, sm_p, mm_p, _slab_p, key_p, udrop_p, kvp_p = primals
        m_t, z_t, fb_t, sm_t, mm_t, _slab_t, _key_t, _udrop_t, _kvp_t = tangents

        def _body(mi, zi, fbp, smi, mmi):
            return jax_fallback(mi, zi, fbp, smi, mmi, key_p, udrop_p, kvp_p)

        (m_po, z_po), (m_to, z_to), next_carry_jax = jax.jvp(
            _body, (m_p, z_p, fb_p, sm_p, mm_p), (m_t, z_t, fb_t, sm_t, mm_t), has_aux=True
        )
        return (
            (m_po, z_po, next_carry_jax),
            (m_to, z_to, jnp.zeros(next_carry_jax.shape, jax.dtypes.float0)),
        )

    return _evo_cjvp_drop(
        msa_in, pair_in, fallback_params, seq_mask, msa_mask, prepacked_slab, raw_key, udrop_arr, tri_attn_kv_perm
    )


def _run_extra_t0_with_ad_fallback(
    pair_in: jax.Array,
    seq_mask: jax.Array,
    extra_msa_mask: jax.Array,
    prepacked_slab: Any,
    *,
    nb: int,
    l_dim: int,
    raw_key: jax.Array | None,
    use_dropout: Any,
    skip_all_dropout: bool,
    cmdbuf: bool,
    jax_fallback: Callable | None,
    fallback_params: Any,
    tri_attn_kv_perm: Any,
) -> tuple[jax.Array, jax.Array | None]:
    """Run monomer ExtraMsaStack T0 FFI wrapped in ``custom_jvp`` for staged AD safety."""
    def _native_primal(z_a, s_mask, e_mask, slab_a, key_a, udrop_a):
        keep_extra = None
        pair_kr_f32 = None
        use_drop = False
        extra_carry = None
        if not skip_all_dropout:
            pair_kr = prng_pack._weak_keep_rate(prng_pack.RATE_PAIR, udrop_a)
            extra_carry, _, keep_extra = prng_pack.draw_evo_masks(
                key_a,
                L=l_dim,
                num_blocks=nb,
                c_m=64,
                c_z=128,
                opm_first=False,
                msa_kr=pair_kr,
                pair_kr=pair_kr,
                write_msa=False,
                write_pair=True,
                cmdbuf=cmdbuf,
            )
            pair_kr_f32 = jnp.asarray(pair_kr, dtype=jnp.bfloat16).astype(jnp.float32).reshape((1,))
            use_drop = True
        z_out = extra_msa_monomer_t0_fwd(
            z_a,
            (s_mask > 0.5).astype(jnp.uint8),
            (e_mask != 0).astype(jnp.uint8),
            slab_a,
            num_blocks=nb,
            keep_extra_pair_u8=keep_extra,
            pair_kr_f32=pair_kr_f32,
            use_dropout=use_drop,
            use_bf16_opm_denom=True,
            cmdbuf=cmdbuf,
        )
        return z_out, extra_carry

    if jax_fallback is None:
        return _native_primal(pair_in, seq_mask, extra_msa_mask, prepacked_slab, raw_key, use_dropout)

    if skip_all_dropout:
        @jax.custom_jvp
        def _extra_cjvp_nodrop(z_a, fb_p, s_mask, e_mask, slab_a, kvp_a):
            del fb_p, kvp_a
            z_o, _ = _native_primal(z_a, s_mask, e_mask, slab_a, None, False)
            return z_o

        @_extra_cjvp_nodrop.defjvp
        def _extra_cjvp_nodrop_jvp(primals, tangents):
            z_p, fb_p, sm_p, em_p, _slab_p, kvp_p = primals
            z_t, fb_t, sm_t, em_t, _slab_t, _kvp_t = tangents

            def _body(zi, fbp, smi, emi):
                zo, _nc = jax_fallback(zi, fbp, smi, emi, None, False, kvp_p)
                return zo

            return jax.jvp(_body, (z_p, fb_p, sm_p, em_p), (z_t, fb_t, sm_t, em_t))

        z_out = _extra_cjvp_nodrop(
            pair_in, fallback_params, seq_mask, extra_msa_mask, prepacked_slab, tri_attn_kv_perm
        )
        return z_out, None

    udrop_arr = jnp.asarray(use_dropout, dtype=jnp.bool_)

    @jax.custom_jvp
    def _extra_cjvp_drop(z_a, fb_p, s_mask, e_mask, slab_a, key_a, udrop_a, kvp_a):
        del fb_p, kvp_a
        return _native_primal(z_a, s_mask, e_mask, slab_a, key_a, udrop_a)

    @_extra_cjvp_drop.defjvp
    def _extra_cjvp_drop_jvp(primals, tangents):
        z_p, fb_p, sm_p, em_p, _slab_p, key_p, udrop_p, kvp_p = primals
        z_t, fb_t, sm_t, em_t, _slab_t, _key_t, _udrop_t, _kvp_t = tangents

        def _body(zi, fbp, smi, emi):
            return jax_fallback(zi, fbp, smi, emi, key_p, udrop_p, kvp_p)

        z_po, z_to, extra_carry_jax = jax.jvp(
            _body, (z_p, fb_p, sm_p, em_p), (z_t, fb_t, sm_t, em_t), has_aux=True
        )
        return (
            (z_po, extra_carry_jax),
            (z_to, jnp.zeros(extra_carry_jax.shape, jax.dtypes.float0)),
        )

    return _extra_cjvp_drop(
        pair_in, fallback_params, seq_mask, extra_msa_mask, prepacked_slab, raw_key, udrop_arr, tri_attn_kv_perm
    )


def try_run_native_monomer_evoformer_stack(
    msa_in: jax.Array,
    pair_in: jax.Array,
    seq_mask: jax.Array,
    msa_mask: jax.Array,
    *,
    evoformer_config: Any,
    global_config: Any,
    num_blocks: int,
    safe_key: Any = None,
    use_dropout: Any = False,
    skip_all_dropout: bool = False,
    prepacked_slab: Any = None,
    is_training: Any = False,
    jax_fallback: Callable | None = None,
    fallback_params: Any = None,
    tri_attn_kv_perm: Any = None,
) -> tuple[jax.Array, jax.Array, Any] | None:
    """Try dispatching monomer 48-block Evoformer to native CUDA T0 (``opm_first=0``).

    Returns ``(msa_out, pair_out, carried_safe_key)`` on dispatch, or ``None``
    to fail closed to the JAX reference path.
    """
    nb = int(num_blocks)
    if _is_training_active(is_training):
        _record_evo_dispatch({"dispatched": False, "reason": "is_training", "nb": nb})
        return None
    if is_ad_tracer(msa_in) or is_ad_tracer(pair_in):
        _record_evo_dispatch({"dispatched": False, "reason": "ad_tracer", "nb": nb})
        return None
    if (
        getattr(msa_in, "ndim", 0) != 3
        or getattr(pair_in, "ndim", 0) != 3
        or getattr(seq_mask, "ndim", 0) != 1
        or getattr(msa_mask, "ndim", 0) != 2
    ):
        _record_evo_dispatch({"dispatched": False, "reason": "rank_mismatch", "nb": nb})
        return None

    n_msa, l_dim, c_m = int(msa_in.shape[0]), int(msa_in.shape[1]), int(msa_in.shape[2])
    min_l = monomer_native_trunk_min_l()
    if l_dim < min_l:
        _record_evo_dispatch({
            "dispatched": False,
            "reason": f"l_dim_below_min:{l_dim}<{min_l}",
            "L": l_dim,
            "S": n_msa,
            "nb": nb,
        })
        return None
    if prepacked_slab is None:
        _record_evo_dispatch({"dispatched": False, "reason": "missing_prepacked_slab", "L": l_dim, "S": n_msa, "nb": nb})
        return None
    if jax_fallback is not None and fallback_params is None:
        _record_evo_dispatch({"dispatched": False, "reason": "missing_fallback_params", "L": l_dim, "S": n_msa, "nb": nb})
        return None
    if (
        int(seq_mask.shape[0]) != l_dim
        or int(msa_mask.shape[0]) != n_msa
        or int(msa_mask.shape[1]) != l_dim
        or int(pair_in.shape[0]) != l_dim
        or int(pair_in.shape[1]) != l_dim
    ):
        _record_evo_dispatch({
            "dispatched": False,
            "reason": "mask_or_pair_shape_mismatch",
            "L": l_dim,
            "S": n_msa,
            "nb": nb,
        })
        return None

    ok, reason = monomer_native_trunk_eligible(
        evoformer_config=evoformer_config,
        global_config=global_config,
        model_family="monomer",
        num_blocks=nb,
        n_msa=n_msa,
        l_dim=l_dim,
        pair_l_dim=int(pair_in.shape[0]),
        pair_c_z=int(pair_in.shape[2]),
        c_m=c_m,
        require_bwd=False,
        is_training=is_training,
    )
    if not ok:
        _record_evo_dispatch({"dispatched": False, "reason": reason, "L": l_dim, "S": n_msa, "nb": nb})
        return None

    if isinstance(prepacked_slab, trunk_ops._NativeTrunkSlab):
        if prepacked_slab.stage_kind != "main" or not prepacked_slab.is_full_evo:
            _record_evo_dispatch({"dispatched": False, "reason": "invalid_slab_kind", "L": l_dim, "S": n_msa, "nb": nb})
            return None
        if prepacked_slab.num_blocks is not None and int(prepacked_slab.num_blocks) != nb:
            _record_evo_dispatch({"dispatched": False, "reason": "slab_num_blocks_mismatch", "L": l_dim, "S": n_msa, "nb": nb})
            return None
        if (
            trunk_ops.fp8_enabled()
            and trunk_ops._is_jax_tracer(prepacked_slab.slab)
            and int(getattr(prepacked_slab, "_mxfp8_epoch", 0) or 0) == 0
        ):
            try:
                from ariax_formers.core import cuda_env as _accel_cuda

                if trunk_build.arch_flags(_accel_cuda.cuda_compute_capability())[0] == "sm120a":
                    _record_evo_dispatch({"dispatched": False, "reason": "missing_mxfp8_epoch", "L": l_dim, "S": n_msa, "nb": nb})
                    return None
            except Exception:
                pass

    cmdbuf = _afm_env.cmdbuf_enabled()
    carried_safe_key = safe_key
    raw_key = None
    use_drop = False

    if not skip_all_dropout:
        if safe_key is None:
            _record_evo_dispatch({"dispatched": False, "reason": "dropout_missing_safe_key", "L": l_dim, "S": n_msa, "nb": nb})
            return None
        if not _dropout_config_matches_native(evoformer_config, include_msa=True):
            _record_evo_dispatch({"dispatched": False, "reason": "dropout_config_mismatch", "L": l_dim, "S": n_msa, "nb": nb})
            return None
        # Non-destructive peek BEFORE consuming SafeKey so fallback preserves unconsumed key!
        peek_key = _peek_safe_key(safe_key)
        if not prng_pack._key_is_threefry2x32(peek_key):
            _record_evo_dispatch({"dispatched": False, "reason": "non_threefry_prng_key", "L": l_dim, "S": n_msa, "nb": nb})
            return None
        raw_key = safe_key.get() if hasattr(safe_key, "get") else safe_key
        use_drop = True

    m_out, z_out, next_carry = _run_evo_t0_with_ad_fallback(
        msa_in,
        pair_in,
        seq_mask,
        msa_mask,
        prepacked_slab,
        nb=nb,
        l_dim=l_dim,
        raw_key=raw_key,
        use_dropout=use_dropout,
        skip_all_dropout=skip_all_dropout,
        cmdbuf=cmdbuf,
        jax_fallback=jax_fallback,
        fallback_params=fallback_params,
        tri_attn_kv_perm=tri_attn_kv_perm,
    )
    if not skip_all_dropout:
        from ariax_formers.jax import prng_compat as prng

        carried_safe_key = prng.wrap_like_safekey(safe_key, next_carry)

    _record_evo_dispatch({
        "dispatched": True,
        "reason": "native_ok",
        "L": l_dim,
        "S": n_msa,
        "nb": nb,
        "opm_first": False,
        "use_dropout": bool(use_drop),
    })
    return m_out, z_out, carried_safe_key


def _extra_mask_is_proven_empty(
    extra_msa_mask: jax.Array,
    proof: Any,
) -> bool:
    if not trunk_ops._is_jax_tracer(extra_msa_mask):
        return not bool(np.any(np.asarray(extra_msa_mask) != 0))
    if proof is None or trunk_ops._is_jax_tracer(proof):
        return False
    if isinstance(proof, trunk_ops._ExtraMaskProvenEmpty):
        return getattr(proof, "_verified_token", None) is trunk_ops._SLAB_PROVENANCE_TOKEN
    if isinstance(proof, bool):
        return proof
    return False


def try_run_native_monomer_extra_msa_stack(
    pair_in: jax.Array,
    seq_mask: jax.Array,
    extra_msa_mask: jax.Array,
    *,
    evoformer_config: Any,
    global_config: Any,
    num_blocks: int,
    safe_key: Any = None,
    use_dropout: Any = False,
    skip_all_dropout: bool = False,
    prepacked_slab: Any = None,
    extra_mask_proven_empty: Any = None,
    is_training: Any = False,
    jax_fallback: Callable | None = None,
    fallback_params: Any = None,
    tri_attn_kv_perm: Any = None,
) -> tuple[jax.Array, Any] | None:
    """Try dispatching monomer 4-block empty-Extra-MSA stack to native CUDA T0."""
    nb = int(num_blocks)
    if _is_training_active(is_training):
        _record_extra_dispatch({"dispatched": False, "reason": "is_training", "nb": nb})
        return None
    if not monomer_native_extra_enabled():
        _record_extra_dispatch({"dispatched": False, "reason": "disabled", "nb": nb})
        return None
    if jax.default_backend() != "gpu":
        _record_extra_dispatch({"dispatched": False, "reason": "non_gpu_backend", "nb": nb})
        return None
    if is_ad_tracer(pair_in):
        _record_extra_dispatch({"dispatched": False, "reason": "ad_tracer", "nb": nb})
        return None
    if getattr(pair_in, "ndim", 0) == 3:
        min_l = monomer_native_trunk_min_l()
        if int(pair_in.shape[0]) < min_l:
            _record_extra_dispatch({
                "dispatched": False,
                "reason": f"l_dim_below_min:{int(pair_in.shape[0])}<{min_l}",
                "L": int(pair_in.shape[0]),
                "nb": nb,
            })
            return None
    if prepacked_slab is None:
        _record_extra_dispatch({"dispatched": False, "reason": "missing_prepacked_slab", "nb": nb})
        return None
    if jax_fallback is not None and fallback_params is None:
        _record_extra_dispatch({"dispatched": False, "reason": "missing_fallback_params", "nb": nb})
        return None
    if not bool(_gc_get(global_config, "empty_extra_msa", False)):
        _record_extra_dispatch({"dispatched": False, "reason": "not_empty_extra_msa", "nb": nb})
        return None
    if bool(_gc_get(global_config, "use_cueq", False)):
        _record_extra_dispatch({"dispatched": False, "reason": "use_cueq_enabled", "nb": nb})
        return None
    if not bool(_gc_get(global_config, "bfloat16", False)):
        _record_extra_dispatch({"dispatched": False, "reason": "not_bfloat16", "nb": nb})
        return None
    fk = _gc_get(global_config, "fast_kernels", True)
    if fk is not None and not bool(fk):
        _record_extra_dispatch({"dispatched": False, "reason": "fast_kernels_disabled", "nb": nb})
        return None
    if bool(_gc_get(global_config, "multimer_mode", False)):
        _record_extra_dispatch({"dispatched": False, "reason": "multimer_mode_enabled", "nb": nb})
        return None
    if (
        getattr(pair_in, "ndim", 0) != 3
        or getattr(seq_mask, "ndim", 0) != 1
        or getattr(extra_msa_mask, "ndim", 0) != 2
    ):
        _record_extra_dispatch({"dispatched": False, "reason": "rank_mismatch", "nb": nb})
        return None

    l_dim = int(pair_in.shape[0])
    if (
        nb < 1
        or nb > 4
        or l_dim <= 0
        or l_dim > 2048
        or int(pair_in.shape[1]) != l_dim
        or int(pair_in.shape[2]) != 128
        or int(seq_mask.shape[0]) != l_dim
        or int(extra_msa_mask.shape[0]) != 1
        or int(extra_msa_mask.shape[1]) != l_dim
    ):
        _record_extra_dispatch({"dispatched": False, "reason": "shape_mismatch", "L": l_dim, "nb": nb})
        return None

    ok_pair, reason_pair = _check_monomer_pair_sublayers(evoformer_config)
    if not ok_pair:
        _record_extra_dispatch({"dispatched": False, "reason": reason_pair, "L": l_dim, "nb": nb})
        return None
    if float(_gc_get(evoformer_config.outer_product_mean, "dropout_rate", 0.0)) != 0.0:
        _record_extra_dispatch({"dispatched": False, "reason": "opm_dropout_nonzero", "L": l_dim, "nb": nb})
        return None
    if not _extra_mask_is_proven_empty(extra_msa_mask, extra_mask_proven_empty):
        _record_extra_dispatch({"dispatched": False, "reason": "extra_mask_not_proven_empty", "L": l_dim, "nb": nb})
        return None

    if isinstance(prepacked_slab, trunk_ops._NativeTrunkSlab):
        if prepacked_slab.stage_kind != "extra":
            _record_extra_dispatch({"dispatched": False, "reason": "invalid_slab_kind", "L": l_dim, "nb": nb})
            return None
        if prepacked_slab.num_blocks is not None and int(prepacked_slab.num_blocks) != nb:
            _record_extra_dispatch({"dispatched": False, "reason": "slab_num_blocks_mismatch", "L": l_dim, "nb": nb})
            return None

    cmdbuf = _afm_env.cmdbuf_enabled()
    carried_safe_key = safe_key
    raw_key = None
    use_drop = False

    if not skip_all_dropout:
        if safe_key is None:
            _record_extra_dispatch({"dispatched": False, "reason": "dropout_missing_safe_key", "L": l_dim, "nb": nb})
            return None
        if not _dropout_config_matches_native(evoformer_config, include_msa=False):
            _record_extra_dispatch({"dispatched": False, "reason": "dropout_config_mismatch", "L": l_dim, "nb": nb})
            return None
        # Non-destructive peek BEFORE consuming SafeKey so fallback preserves unconsumed key!
        peek_key = _peek_safe_key(safe_key)
        if not prng_pack._key_is_threefry2x32(peek_key):
            _record_extra_dispatch({"dispatched": False, "reason": "non_threefry_prng_key", "L": l_dim, "nb": nb})
            return None
        raw_key = safe_key.get() if hasattr(safe_key, "get") else safe_key
        use_drop = True

    z_out, extra_carry = _run_extra_t0_with_ad_fallback(
        pair_in,
        seq_mask,
        extra_msa_mask,
        prepacked_slab,
        nb=nb,
        l_dim=l_dim,
        raw_key=raw_key,
        use_dropout=use_dropout,
        skip_all_dropout=skip_all_dropout,
        cmdbuf=cmdbuf,
        jax_fallback=jax_fallback,
        fallback_params=fallback_params,
        tri_attn_kv_perm=tri_attn_kv_perm,
    )
    if not skip_all_dropout:
        from ariax_formers.jax import prng_compat as prng

        carried_safe_key = prng.wrap_like_safekey(safe_key, extra_carry)

    _record_extra_dispatch({
        "dispatched": True,
        "reason": "native_ok",
        "L": l_dim,
        "nb": nb,
        "use_dropout": bool(use_drop),
    })
    return z_out, carried_safe_key
