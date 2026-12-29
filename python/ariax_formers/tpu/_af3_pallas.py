# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Pure ``ariax-formers`` Cloud TPU Pallas Mosaic kernels & scan helpers for AF3.

Strictly lazy ``jax`` imports so importing this module never initializes PJRT,
libtpu, or JAX on non-TPU or PyTorch-only hosts.

Key components:
  - ``pallas_transpose_bf16`` / ``pallas_transpose_add_bf16``: symmetric
    VMEM-tiled Mosaic TPU ``(1, 0, 2)`` transpose and fused residual-add kernels.
  - ``pallas_af3_triattn_end_bf16``: zero-transpose ending-node
    ``TriangleAttention`` combining ``pallas_ln_proj_bias_bf16(transpose_in=True,
    return_pair_passthrough=True)`` + ``pallas_triattn_fused_v2(residual_add=False)``
    + ``pallas_transpose_add_bf16``, with exact ``@jax.custom_vjp`` supporting
    both frozen-weight design grads (``argnums=0``) and full-param grads
    (``argnums=all``) without transpose bloat. Controlled via
    ``AFM_TPU_AF3_ZERO_TRANSPOSE_END`` (default ``"1"``; set ``"0"`` for legacy
    ``swapaxes`` A/B benchmarking).
  - ``af3_single_transition_bf16`` & ``af3_msa_opm_bf16``: clean AF3 sublayer
    helpers for ``single_transition`` (SwiGLU / ReLU) and ``OuterProductMean``.
  - ``af3_pairformer_scan_tpu``: full 48-block ``jax.lax.scan`` AF3 Pairformer
    stack helper with SKU-aware (``v5e``/``v6e``/``v5p``) selective remat so
    ``L=384..1024`` fits comfortably inside ``v6e-1`` 32 GiB HBM for both forward
    inference and differentiable ``arg0`` design F+B.
  - ``af3_msa_module_scan_tpu``: full 4-block ``jax.lax.scan`` AF3 / Boltz-2
    ``MSAModule`` composing ``af3_msa_opm_bf16``,
    ``af3_msa_pair_weighted_averaging_bf16``, ``af3_msa_transition_bf16``, and
    the full Pallas Pair Stack (supporting both ``opm_after_pwa=False`` AF3
    ordering and ``opm_after_pwa=True`` Boltz-2 ordering).
  - ``af3_diffusion_transformer_scan_tpu``: full 24-block ``jax.lax.scan`` AF3
    ``DiffusionTransformer`` with AdaLN modulation, multi-sample
    ``AttentionPairBias`` sharing ``[H, L, L]`` bias across ``B`` samples, and
    AdaLN-SwiGLU conditioned transition.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import functools
import math
from typing import Any

from ariax_formers.tpu import _env, _tpu_tuning

AFM_TPU_AF3_ZERO_TRANSPOSE_END_ENV = "AFM_TPU_AF3_ZERO_TRANSPOSE_END"
AFM_TPU_TRIATTN_FULL_PARAM_MIN_N_ENV = "AFM_TPU_TRIATTN_FULL_PARAM_MIN_N"
AFM_TPU_MSA_FWD_ENV = "AFM_TPU_MSA_FWD"
_VALID_MSA_FWD_MODES: tuple[str, ...] = ("auto", "xla", "pallas", "stream")
MSA_PWA_UNCHUNKED_MAX_SL: int = 131_072
MSA_FWD_INFERENCE_MIN_L: int = 512
MSA_FWD_INFERENCE_MIN_S: int = 32
MSA_OPM_STREAM_DEFAULT_CHUNK: int = 16
# W9.5 live Cloud TPU v6e-1 T5-W9b: _chunked_triattn_fused_v2_fallback is 2.4-3.8x faster
# than Pallas for full-param argnums=all at L=384, 512, 640 (4.20 / 7.35 / 12.63 ms vs
# 10.14 / 23.95 / 47.98 ms), while FWD and arg0 design F+B stay 1.33-1.54x faster on Pallas.
TPU_V6E_AF3_TRIATTN_END_FULL_PARAM_MIN_N: int = 768

_DEFAULT_VMEM_CAP_MIB_BY_SKU: dict[str, int] = {
    "v5p": 52,
    "v5e": 95,
    "v6e": 104,
}


def resolve_af3_msa_fwd_mode(
    mode: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``AFM_TPU_MSA_FWD`` into ``'auto' | 'xla' | 'pallas' | 'stream'``."""
    raw = (
        _env.get_tpu_env(AFM_TPU_MSA_FWD_ENV, "auto", env=env)
        if mode is None
        else str(mode)
    )
    norm = raw.strip().lower()
    if norm in _VALID_MSA_FWD_MODES:
        return norm
    return "auto"


def resolve_af3_msa_pwa_chunk_size(
    n_msa: int,
    seq_len: int,
    chunk_size: int | None = None,
) -> int | None:
    """Lift ``pwa_chunk_size`` to ``None`` whenever ``S * L <= 131_072``."""
    s_i = max(0, int(n_msa))
    l_i = max(0, int(seq_len))
    if s_i * l_i <= MSA_PWA_UNCHUNKED_MAX_SL:
        return None
    if chunk_size is not None:
        cs_i = int(chunk_size)
        return cs_i if cs_i > 0 else None
    return max(16, min(64, MSA_PWA_UNCHUNKED_MAX_SL // max(1, l_i)))


def select_af3_msa_fwd_plan(
    n_msa: int,
    seq_len: int,
    *,
    mode: str | None = None,
    is_inference: bool = False,
    for_backward: bool = False,
    use_pallas: bool = True,
    pwa_chunk_size: int | None = None,
    opm_s_chunk: int | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Select MSA forward/backward OPM, PWA chunking, and pair-stack backend."""
    eff_mode = resolve_af3_msa_fwd_mode(mode, env=env)
    eff_pwa = resolve_af3_msa_pwa_chunk_size(n_msa, seq_len, pwa_chunk_size)
    if opm_s_chunk is not None and int(opm_s_chunk) > 0:
        eff_s_chunk = int(opm_s_chunk)
    else:
        eff_s_chunk = 8 if int(seq_len) >= MSA_FWD_INFERENCE_MIN_L else MSA_OPM_STREAM_DEFAULT_CHUNK

    if not use_pallas:
        return {
            "mode": eff_mode,
            "opm_impl": "stream" if eff_mode == "stream" else "xla",
            "msa_use_pallas": eff_mode == "stream",
            "pair_use_pallas": False,
            "pwa_chunk_size": eff_pwa,
            "opm_s_chunk": eff_s_chunk,
        }

    if eff_mode == "xla":
        return {
            "mode": eff_mode,
            "opm_impl": "xla",
            "msa_use_pallas": True,
            "pair_use_pallas": False,
            "pwa_chunk_size": eff_pwa,
            "opm_s_chunk": eff_s_chunk,
        }
    if eff_mode == "pallas":
        return {
            "mode": eff_mode,
            "opm_impl": "pallas",
            "msa_use_pallas": True,
            "pair_use_pallas": True,
            "pwa_chunk_size": eff_pwa,
            "opm_s_chunk": eff_s_chunk,
        }
    if eff_mode == "stream":
        return {
            "mode": eff_mode,
            "opm_impl": "stream",
            "msa_use_pallas": True,
            "pair_use_pallas": True,
            "pwa_chunk_size": eff_pwa,
            "opm_s_chunk": eff_s_chunk,
        }

    # auto mode: preserve certified F+B Pallas VJP path (-55% HBM, 1.37-1.48x),
    # while routing forward-only inference at L>=512, S>=32 via fast BF16-MXU
    # XLA OPM + unchunked PWA + Pallas Pair stack.
    use_fast_fwd_opm = (
        (not for_backward)
        and int(seq_len) >= MSA_FWD_INFERENCE_MIN_L
        and int(n_msa) >= MSA_FWD_INFERENCE_MIN_S
    )
    if is_inference and for_backward:
        use_fast_fwd_opm = False
    return {
        "mode": eff_mode,
        "opm_impl": "xla" if use_fast_fwd_opm else "pallas",
        "msa_use_pallas": True,
        "pair_use_pallas": True,
        "pwa_chunk_size": eff_pwa,
        "opm_s_chunk": eff_s_chunk,
    }


def af3_zero_transpose_end_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when zero-transpose ending-node TriAttn is enabled (default True)."""
    return _env.tpu_env_enabled(
        AFM_TPU_AF3_ZERO_TRANSPOSE_END_ENV, default="1", env=env
    )


def resolve_af3_triattn_end_full_param_min_n(
    *,
    chip_version: str | None = None,
    mxu_column_size: int | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Return min sequence length where full-param ``dW`` ending-node TriAttn stays on Pallas VJP.

    Defaults to ``768`` on ``v6e+`` (``0`` on older chips) so ``L <= 640``
    ``argnums=all`` routes to the chunked XLA VJP while FWD and ``arg0`` design
    F+B remain 100% on zero-transpose Pallas Mosaic. Honors explicit
    ``AFM_TPU_TRIATTN_FULL_PARAM_MIN_N`` overrides.
    """
    override = _env.get_tpu_env(
        AFM_TPU_TRIATTN_FULL_PARAM_MIN_N_ENV, "", env=env
    ).strip()
    if override:
        try:
            return max(0, int(override))
        except ValueError:
            pass
    if _tpu_tuning.is_v6e_or_newer(
        chip_version=chip_version, mxu_column_size=mxu_column_size
    ):
        return TPU_V6E_AF3_TRIATTN_END_FULL_PARAM_MIN_N
    return 0


def _normalize_chip_sku(chip_version: str | None) -> str:
    if not chip_version:
        return "v5e"
    low = str(chip_version).strip().lower()
    if "v6" in low or "trillium" in low or low == "6e":
        return "v6e"
    if "v5p" in low or low == "5p" or low == "tpu v5":
        return "v5p"
    return "v5e"


def _hw_info() -> tuple[float, int, str, bool]:
    """Return ``(vmem_mib_available, mxu_cols, chip_sku, is_tpu)`` lazily."""
    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    vmem_bytes, mxu, chip_raw = _pallas_tpu._get_tpu_hw()
    is_tpu = bool(_pallas_tpu._is_tpu())
    vmem_mib = float(vmem_bytes) / float(1024 * 1024) if vmem_bytes else 128.0
    sku = _normalize_chip_sku(chip_raw)
    if sku == "v5p":
        vmem_mib = min(vmem_mib, 64.0)
    return vmem_mib, int(mxu or 128), sku, is_tpu


def _resolve_interpret(interpret: bool | None) -> bool:
    from ariax_formers.tpu import _pallas_tpu_ops  # noqa: PLC0415

    return bool(_pallas_tpu_ops.resolve_interpret_mode(interpret))


def _select_square_transpose_tile(
    n: int,
    c: int,
    *,
    elem_bytes: int = 2,
    vmem_mib_available: float = 128.0,
    chip_sku: str = "v6e",
    extra_buffers: int = 6,
    interpret: bool = False,
    bi_override: int | None = None,
    bj_override: int | None = None,
) -> tuple[int, int, int]:
    """Select Mosaic-valid ``(bi, bj, vmem_limit_mib)`` for 3D ``(N, N, C)`` transpose.

    On Mosaic TPU, ``BlockSpec((bi, bj, C), (ti, tj, 0))`` and
    ``BlockSpec((bj, bi, C), (tj, ti, 0))`` require ``bi % 8 == 0`` (or ``bi == N``),
    ``bj % 8 == 0`` (or ``bj == N``), and ``C % 128 == 0`` for full-width DMA.
    Symmetric square tiles (default ``64x64``) give identical contiguous HBM burst
    lengths on both row-oriented and column-oriented accesses.
    """
    n_i, c_i = int(n), int(c)
    if n_i <= 0 or c_i <= 0:
        return 0, 0, 0
    if not interpret and (c_i % 128 != 0 or n_i < 8 or n_i % 8 != 0):
        return 0, 0, 0
    if interpret and (n_i < 8 or n_i % 8 != 0):
        return 0, 0, 0

    cap_mib = _DEFAULT_VMEM_CAP_MIB_BY_SKU.get(chip_sku, 95)
    vmem_lim = max(8, min(cap_mib, int(float(vmem_mib_available) * 0.85)))
    budget_bytes = int(vmem_lim * 1024 * 1024 * 0.85)

    def _fits(bi_v: int, bj_v: int) -> bool:
        return bi_v * bj_v * c_i * elem_bytes * extra_buffers <= budget_bytes

    def _aligned(bi_v: int, bj_v: int) -> bool:
        bi_ok = bi_v > 0 and n_i % bi_v == 0 and (bi_v == n_i or bi_v % 8 == 0)
        bj_ok = bj_v > 0 and n_i % bj_v == 0 and (bj_v == n_i or bj_v % 8 == 0)
        return bi_ok and bj_ok

    if bi_override is not None or bj_override is not None:
        bi = int(bi_override if bi_override is not None else min(64, n_i))
        bj = int(bj_override if bj_override is not None else min(64, n_i))
        if _aligned(bi, bj) and _fits(bi, bj):
            return bi, bj, vmem_lim
        return 0, 0, 0

    for t in (64, 32, 16, 8):
        if t <= n_i and _aligned(t, t) and _fits(t, t):
            return t, t, vmem_lim
    return 0, 0, 0


def _is_sym_zero(jax: Any, val: Any) -> bool:
    return isinstance(val, jax.custom_derivatives.SymbolicZero)


def _sym_zero_like(jax: Any, jnp: Any, arr: Any, dtype: Any = None) -> Any:
    eff_dt = arr.dtype if dtype is None else dtype
    if eff_dt == jnp.bool_ or not jnp.issubdtype(eff_dt, jnp.inexact):
        return jnp.zeros(arr.shape, dtype=jax.dtypes.float0)
    return jax.custom_derivatives.SymbolicZero(jax.core.ShapedArray(arr.shape, eff_dt))


@functools.lru_cache(maxsize=64)
def _cached_transpose_bf16_call(
    n: int,
    c: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    interpret: bool,
) -> Callable[..., Any]:
    """VMEM-tiled Mosaic TPU ``(1, 0, 2)`` transpose kernel for ``[N, N, C]`` BF16."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from jax.experimental import pallas as pl  # noqa: PLC0415
    from jax.experimental.pallas import tpu as pltpu  # noqa: PLC0415

    ni = n // bi
    nj = n // bj

    def _k(x_ref: Any, out_ref: Any) -> None:
        out_ref[...] = jnp.swapaxes(x_ref[...], 0, 1)

    return pl.pallas_call(
        _k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        grid=(ni, nj),
        in_specs=[pl.BlockSpec((bj, bi, c), lambda ti, tj: (tj, ti, 0))],
        out_specs=pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"afm_tpu_af3_tr_n{n}_c{c}_t{bi}x{bj}",
    )


@functools.lru_cache(maxsize=64)
def _cached_transpose_add_bf16_call(
    n: int,
    c: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    interpret: bool,
) -> Callable[..., Any]:
    """VMEM-tiled Mosaic TPU ``(swapaxes(delta_t, 0, 1) + z).astype(bf16)`` kernel."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from jax.experimental import pallas as pl  # noqa: PLC0415
    from jax.experimental.pallas import tpu as pltpu  # noqa: PLC0415

    ni = n // bi
    nj = n // bj

    def _k(dt_ref: Any, z_ref: Any, out_ref: Any) -> None:
        dt_ij = jnp.swapaxes(dt_ref[...], 0, 1).astype(jnp.float32)
        out_ref[...] = (dt_ij + z_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)

    return pl.pallas_call(
        _k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        grid=(ni, nj),
        in_specs=[
            pl.BlockSpec((bj, bi, c), lambda ti, tj: (tj, ti, 0)),
            pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        ],
        out_specs=pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"afm_tpu_af3_tr_add_n{n}_c{c}_t{bi}x{bj}",
    )


def pallas_transpose_bf16(
    x: Any,
    *,
    bi: int | None = None,
    bj: int | None = None,
    interpret: bool | None = None,
) -> Any:
    """VMEM-tiled Mosaic TPU ``jnp.swapaxes(x, 0, 1)`` with exact ``custom_vjp``."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    if x.ndim != 3 or int(x.shape[0]) != int(x.shape[1]) or x.dtype != jnp.bfloat16:
        return jnp.swapaxes(x, 0, 1)
    n, c = int(x.shape[0]), int(x.shape[2])
    eff_interp = _resolve_interpret(interpret)
    vmem_mib, _, chip_sku, is_tpu = _hw_info()
    if not eff_interp and not is_tpu:
        return jnp.swapaxes(x, 0, 1)
    eff_bi, eff_bj, vmem_lim = _select_square_transpose_tile(
        n,
        c,
        elem_bytes=2,
        vmem_mib_available=vmem_mib,
        chip_sku=chip_sku,
        extra_buffers=4,
        interpret=eff_interp,
        bi_override=bi,
        bj_override=bj,
    )
    if eff_bi <= 0 or eff_bj <= 0:
        return jnp.swapaxes(x, 0, 1)

    call = _cached_transpose_bf16_call(n, c, eff_bi, eff_bj, vmem_lim, eff_interp)
    rev_call = _cached_transpose_bf16_call(n, c, eff_bj, eff_bi, vmem_lim, eff_interp)

    @jax.custom_vjp
    def _op(xi: Any) -> Any:
        return call(xi)

    def _fwd(xi_p: Any) -> tuple[Any, tuple[Any, bool]]:
        return _op(xi_p.value), (xi_p.value, bool(xi_p.perturbed))

    def _bwd(res: tuple[Any, bool], dy: Any) -> tuple[Any]:
        xi_val, px = res
        if not px:
            return (None,)
        if _is_sym_zero(jax, dy):
            return (_sym_zero_like(jax, jnp, xi_val),)
        return (rev_call(dy.astype(jnp.bfloat16)),)

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    return _op(x)


def pallas_transpose_add_bf16(
    delta_t: Any,
    z: Any,
    *,
    bi: int | None = None,
    bj: int | None = None,
    interpret: bool | None = None,
) -> Any:
    """Fused VMEM-tiled Mosaic TPU ``(swapaxes(delta_t, 0, 1) + z).astype(z.dtype)``.

    Backward computes ``d_delta_t = pallas_transpose_bf16(dy)`` and passes
    ``d_z = dy`` through with zero HBM copy so ``pallas_ln_proj_bias_bf16``
    (``return_pair_passthrough=True``) fuses ``dx_ln + dy`` directly inside its
    transposed LayerNorm backward kernel.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    if delta_t.shape != z.shape:
        raise ValueError(f"Expected matching shapes, got delta_t={delta_t.shape}, z={z.shape}")

    def _ref(dt_i: Any, z_i: Any) -> Any:
        return (jnp.swapaxes(dt_i, 0, 1).astype(jnp.float32) + z_i.astype(jnp.float32)).astype(z_i.dtype)

    if z.ndim != 3 or int(z.shape[0]) != int(z.shape[1]) or z.dtype != jnp.bfloat16 or delta_t.dtype != jnp.bfloat16:
        return _ref(delta_t, z)
    n, c = int(z.shape[0]), int(z.shape[2])
    eff_interp = _resolve_interpret(interpret)
    vmem_mib, _, chip_sku, is_tpu = _hw_info()
    if not eff_interp and not is_tpu:
        return _ref(delta_t, z)
    eff_bi, eff_bj, vmem_lim = _select_square_transpose_tile(
        n,
        c,
        elem_bytes=2,
        vmem_mib_available=vmem_mib,
        chip_sku=chip_sku,
        extra_buffers=8,
        interpret=eff_interp,
        bi_override=bi,
        bj_override=bj,
    )
    if eff_bi <= 0 or eff_bj <= 0:
        return _ref(delta_t, z)

    fwd_call = _cached_transpose_add_bf16_call(n, c, eff_bi, eff_bj, vmem_lim, eff_interp)
    bwd_tr_call = _cached_transpose_bf16_call(n, c, eff_bj, eff_bi, vmem_lim, eff_interp)

    @jax.custom_vjp
    def _op(dt_i: Any, z_i: Any) -> Any:
        return fwd_call(dt_i, z_i)

    def _fwd(dt_p: Any, z_p: Any) -> tuple[Any, tuple[Any, Any, bool, bool]]:
        return _op(dt_p.value, z_p.value), (
            dt_p.value,
            z_p.value,
            bool(dt_p.perturbed),
            bool(z_p.perturbed),
        )

    def _bwd(res: tuple[Any, Any, bool, bool], dy: Any) -> tuple[Any, Any]:
        dt_val, z_val, pdt, pz = res
        if _is_sym_zero(jax, dy):
            return (
                _sym_zero_like(jax, jnp, dt_val) if pdt else None,
                _sym_zero_like(jax, jnp, z_val) if pz else None,
            )
        dy_bf = dy.astype(jnp.bfloat16)
        d_dt = bwd_tr_call(dy_bf) if pdt else None
        d_z = dy_bf if pz else None
        return d_dt, d_z

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    return _op(delta_t, z)


def _reference_ln_proj_bias_no_cpu_bf16_dot(
    jax: Any,
    jnp: Any,
    z: Any,
    ln_scale: Any,
    ln_offset: Any | None,
    w_bias: Any,
    *,
    eps: float = 1e-5,
    end_bias_no_transpose: bool = False,
) -> tuple[Any, Any]:
    """Exact BF16-rounded LN(swapaxes(z, 0, 1)) + bias projection (safe on CPU & TPU)."""
    z_work = jnp.swapaxes(z, 0, 1)
    xf = z_work.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    x_ln_f = (xf - mean) * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32)
    if ln_offset is not None:
        x_ln_f = x_ln_f + ln_offset.astype(jnp.float32)
    x_ln_t = x_ln_f.astype(jnp.bfloat16)
    bias_raw = jnp.einsum(
        "qkc,ch->hqk",
        x_ln_t.astype(jnp.float32),
        w_bias.astype(jnp.bfloat16).astype(jnp.float32),
    ).astype(jnp.bfloat16)
    bias = jnp.swapaxes(bias_raw, -2, -1) if end_bias_no_transpose else bias_raw
    return x_ln_t, bias


def reference_af3_triattn_end_bf16(
    z: Any,
    pair_mask: Any | None,
    ln_scale: Any,
    w_bias: Any,
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_g: Any,
    w_o: Any,
    *,
    ln_offset: Any | None = None,
    b_g: Any | None = None,
    b_o: Any | None = None,
    end_bias_no_transpose: bool = False,
    eps: float = 1e-5,
    residual_add: bool = True,
) -> Any:
    """Exact pure-JAX BF16 reference for ending-node AF3 ``TriangleAttention``."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    l_dim, c_z = int(z.shape[0]), int(z.shape[2])
    x_ln_t, bias = _reference_ln_proj_bias_no_cpu_bf16_dot(
        jax,
        jnp,
        z,
        ln_scale,
        ln_offset,
        w_bias,
        eps=float(eps),
        end_bias_no_transpose=bool(end_bias_no_transpose),
    )
    pm_work = (
        jnp.ones((l_dim, l_dim), dtype=jnp.float32)
        if pair_mask is None
        else jnp.swapaxes(pair_mask, 0, 1)
    )
    b_o_eff = jnp.zeros((c_z,), dtype=jnp.float32) if b_o is None else b_o
    if _pallas_tpu._is_tpu() or l_dim > 256:
        delta_t = _pallas_tpu._chunked_triattn_fused_v2_fallback(
            x_ln_t,
            bias,
            pm_work,
            w_q,
            w_k,
            w_v,
            w_g,
            w_o,
            b_o_eff,
            b_g=b_g,
            x_res=None,
            residual_add=False,
        )
    else:
        delta_t = _pallas_tpu.reference_triattn_fused_v2(
            x_ln_t,
            bias,
            pm_work,
            w_q,
            w_k,
            w_v,
            w_g,
            w_o,
            b_o_eff,
            b_g=b_g,
            x_res=None,
            residual_add=False,
        )
    delta = jnp.swapaxes(delta_t, 0, 1)
    if residual_add:
        return (z.astype(jnp.float32) + delta.astype(jnp.float32)).astype(z.dtype)
    return delta.astype(z.dtype)


def _legacy_swapaxes_triattn_end_bf16(
    z: Any,
    pair_mask: Any | None,
    ln_scale: Any,
    w_bias: Any,
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_g: Any,
    w_o: Any,
    *,
    ln_offset: Any | None = None,
    b_g: Any | None = None,
    b_o: Any | None = None,
    end_bias_no_transpose: bool = False,
    eps: float = 1e-5,
    residual_add: bool = True,
    full_param_min_n: int | None = None,
) -> Any:
    """Legacy explicit-``swapaxes`` ending-node TriAttn for A/B benchmarking."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    l_dim, c_z = int(z.shape[0]), int(z.shape[2])
    z_work = jnp.swapaxes(z, 0, 1)
    pm_work = (
        jnp.ones((l_dim, l_dim), dtype=jnp.uint8)
        if pair_mask is None
        else jnp.swapaxes(pair_mask, 0, 1)
    )
    xf = z_work.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    h = (xf - mean) * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32)
    if ln_offset is not None:
        h = h + ln_offset.astype(jnp.float32)
    x_ln = h.astype(jnp.bfloat16)
    bias_eq = "ijc,ch->hji" if end_bias_no_transpose else "ijc,ch->hij"
    bias = jnp.einsum(
        bias_eq,
        x_ln,
        w_bias.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    b_o_eff = jnp.zeros((c_z,), dtype=jnp.float32) if b_o is None else b_o
    out = _pallas_tpu.pallas_triattn_fused_v2(
        x_ln,
        bias,
        pm_work,
        w_q,
        w_k,
        w_v,
        w_g,
        w_o,
        b_o_eff,
        b_g=b_g,
        x_res=z_work if residual_add else None,
        residual_add=residual_add,
        full_param_min_n=full_param_min_n,
    )
    return jnp.swapaxes(out, 0, 1).astype(z.dtype)


def pallas_af3_triattn_end_bf16(
    z: Any,
    pair_mask: Any | None,
    ln_scale: Any,
    w_bias: Any,
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_g: Any,
    w_o: Any,
    *,
    ln_offset: Any | None = None,
    b_g: Any | None = None,
    b_o: Any | None = None,
    end_bias_no_transpose: bool = False,
    eps: float = 1e-5,
    residual_add: bool = True,
    use_zero_transpose: bool | None = None,
    full_param_min_n: int | None = None,
    interpret: bool | None = None,
    mask_all_valid: bool | None = None,
) -> Any:
    """Zero-transpose Cloud TPU Mosaic ending-node ``TriangleAttention``.

    Eliminates both full-tensor ``[L, L, C]`` HBM ``jnp.swapaxes`` round-trips
    around ``pallas_triattn_fused_v2``:
      1. ``pallas_ln_proj_bias_bf16(..., transpose_in=True, return_pair_passthrough=True)``
         reads canonical ``z [L, L, C]``, swaps ``(0, 1)`` inside VMEM, runs FP32
         LayerNorm + bias projection in one parallel Mosaic pass, and forwards
         ``z_pass`` with zero HBM copy.
      2. ``pallas_triattn_fused_v2(..., residual_add=False)`` runs in column
         orientation without reading a transposed ``x_res=z_work`` copy.
      3. ``pallas_transpose_add_bf16(delta_t, z_pass)`` transposes ``delta_t``
         in VMEM and adds ``z_pass`` directly into canonical ``[L, L, C]``.
         Its backward emits ``d_delta_t = pallas_transpose_bf16(dy)`` and feeds
         ``d_z_pass = dy`` straight into the transposed LN backward kernel so
         the residual gradient add is also fused in VMEM.

    Supports ``@jax.custom_vjp`` with exact ``symbolic_zeros=True`` for BOTH:
      - frozen-weight design grads (``argnums=0``): 100% DCEs all parameter
        gradient GEMMs/einsums while staying on Pallas Mosaic.
      - full-param grads (``argnums=all``): routes below
        ``full_param_min_n`` (default ``768`` on ``v6e+``) to the chunked XLA
        VJP with zero redundant Pallas/transpose buffers, and stays on the
        zero-transpose Pallas pipeline at/above ``full_param_min_n``.

    Set ``AFM_TPU_AF3_ZERO_TRANSPOSE_END=0`` (or ``use_zero_transpose=False``)
    to select the legacy ``swapaxes`` path for live ``v6e-1`` A/B benchmarking.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from jax.ad_checkpoint import checkpoint_name  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu, _pallas_tpu_ops  # noqa: PLC0415

    if z.ndim != 3 or int(z.shape[0]) != int(z.shape[1]):
        raise ValueError(f"Expected square 3D z [L, L, C], got {z.shape}")
    l_dim, c_z = int(z.shape[0]), int(z.shape[2])
    h_tri, d_tri = int(w_q.shape[1]), int(w_q.shape[2])

    eff_zero_tr = (
        af3_zero_transpose_end_enabled()
        if use_zero_transpose is None
        else bool(use_zero_transpose)
    )
    if not eff_zero_tr:
        return _legacy_swapaxes_triattn_end_bf16(
            z,
            pair_mask,
            ln_scale,
            w_bias,
            w_q,
            w_k,
            w_v,
            w_g,
            w_o,
            ln_offset=ln_offset,
            b_g=b_g,
            b_o=b_o,
            end_bias_no_transpose=end_bias_no_transpose,
            eps=eps,
            residual_add=residual_add,
            full_param_min_n=full_param_min_n,
        )

    eff_interp = _resolve_interpret(interpret)
    _, hw_mxu, chip_sku, is_tpu = _hw_info()
    if full_param_min_n is None:
        eff_fp_min_n = resolve_af3_triattn_end_full_param_min_n(
            chip_version=chip_sku, mxu_column_size=hw_mxu
        )
    else:
        eff_fp_min_n = int(full_param_min_n)

    has_ln_offset = ln_offset is not None
    has_bg = b_g is not None
    has_bo = b_o is not None
    has_pair_mask = pair_mask is not None
    no_tr = bool(end_bias_no_transpose)
    res_add = bool(residual_add)
    eps32 = float(eps)
    out_dtype = z.dtype

    use_ln_bias_pallas = (
        z.dtype == jnp.bfloat16
        and (
            (
                eff_interp
                and l_dim >= 8
                and l_dim % 8 == 0
                and c_z % 8 == 0
            )
            or (
                is_tpu
                and _pallas_tpu_ops.pallas_ln_proj_bias_is_eligible(
                    l_dim, h_tri, transpose_in=True, chip_version=chip_sku
                )
                and c_z == 128
            )
        )
    )

    def _pallas_zero_tr_fn(
        zi: Any,
        lns: Any,
        lno: Any,
        wb: Any,
        wq: Any,
        wk: Any,
        wv: Any,
        wg: Any,
        bg: Any,
        wo: Any,
        bo: Any,
        pm: Any,
        *,
        fp_min_n: int,
    ) -> Any:
        ln_off_arg = lno if has_ln_offset else jnp.zeros((c_z,), dtype=jnp.float32)
        if use_ln_bias_pallas:
            z_pass, x_ln_t, bias_t = _pallas_tpu_ops.pallas_ln_proj_bias_bf16(
                zi.astype(jnp.bfloat16),
                lns,
                ln_off_arg,
                wb.astype(jnp.bfloat16),
                eps=eps32,
                transpose_in=True,
                return_pair_passthrough=True,
                act_only_bwd=True,
                interpret=eff_interp,
            )
        else:
            z_pass, x_ln_t, bias_t = _pallas_tpu_ops.reference_ln_proj_bias(
                zi.astype(jnp.bfloat16),
                lns,
                ln_off_arg,
                wb.astype(jnp.bfloat16),
                eps=eps32,
                transpose_in=True,
                return_pair_passthrough=True,
            )
        bias = jnp.swapaxes(bias_t, -2, -1) if no_tr else bias_t
        pm_work = (
            jnp.ones((l_dim, l_dim), dtype=jnp.float32)
            if not has_pair_mask
            else jnp.swapaxes(pm, 0, 1)
        )
        b_o_eff = bo if has_bo else jnp.zeros((c_z,), dtype=jnp.float32)
        delta_t = _pallas_tpu.pallas_triattn_fused_v2(
            x_ln_t,
            bias,
            pm_work,
            wq.astype(jnp.bfloat16),
            wk.astype(jnp.bfloat16),
            wv.astype(jnp.bfloat16),
            wg.astype(jnp.bfloat16),
            wo.astype(jnp.bfloat16),
            b_o_eff,
            b_g=(bg if has_bg else None),
            x_res=None,
            residual_add=False,
            full_param_min_n=fp_min_n,
        )
        if res_add:
            out = pallas_transpose_add_bf16(delta_t, z_pass, interpret=eff_interp)
        else:
            out = pallas_transpose_bf16(delta_t, interpret=eff_interp)
        return out.astype(out_dtype)

    def _xla_ref_fn(
        zi: Any,
        lns: Any,
        lno: Any,
        wb: Any,
        wq: Any,
        wk: Any,
        wv: Any,
        wg: Any,
        bg: Any,
        wo: Any,
        bo: Any,
        pm: Any,
    ) -> Any:
        return reference_af3_triattn_end_bf16(
            zi,
            pm if has_pair_mask else None,
            lns,
            wb,
            wq,
            wk,
            wv,
            wg,
            wo,
            ln_offset=(lno if has_ln_offset else None),
            b_g=(bg if has_bg else None),
            b_o=(bo if has_bo else None),
            end_bias_no_transpose=no_tr,
            eps=eps32,
            residual_add=res_add,
        )

    @jax.custom_vjp
    def _op(
        zi: Any,
        lns: Any,
        lno: Any,
        wb: Any,
        wq: Any,
        wk: Any,
        wv: Any,
        wg: Any,
        bg: Any,
        wo: Any,
        bo: Any,
        pm: Any,
    ) -> Any:
        return _pallas_zero_tr_fn(
            zi, lns, lno, wb, wq, wk, wv, wg, bg, wo, bo, pm, fp_min_n=eff_fp_min_n
        )

    def _fwd(
        zi_p: Any,
        lns_p: Any,
        lno_p: Any,
        wb_p: Any,
        wq_p: Any,
        wk_p: Any,
        wv_p: Any,
        wg_p: Any,
        bg_p: Any,
        wo_p: Any,
        bo_p: Any,
        pm_p: Any,
    ) -> tuple[Any, Any]:
        primals = (
            zi_p, lns_p, lno_p, wb_p, wq_p, wk_p, wv_p, wg_p, bg_p, wo_p, bo_p, pm_p
        )
        vals = tuple(p.value for p in primals)
        pert = tuple(bool(p.perturbed) for p in primals)
        opt_active = (
            True,           # z
            True,           # ln_scale
            has_ln_offset,  # ln_offset
            True,           # w_bias
            True,           # w_q
            True,           # w_k
            True,           # w_v
            True,           # w_g
            has_bg,         # b_g
            True,           # w_o
            has_bo,         # b_o
            False,          # pair_mask (non-diff discrete mask)
        )
        active_idxs = tuple(i for i in range(11) if pert[i] and opt_active[i])
        param_perturbed = any(i >= 1 for i in active_idxs)
        use_xla_route = bool(param_perturbed and l_dim < eff_fp_min_n)

        def _eval_subset(*sub_vals: Any) -> Any:
            full = list(vals)
            for idx_pos, slot in enumerate(active_idxs):
                full[slot] = sub_vals[idx_pos]
            if use_xla_route:
                return _xla_ref_fn(*full)
            return _pallas_zero_tr_fn(*full, fp_min_n=0 if param_perturbed else eff_fp_min_n)

        if not active_idxs:
            y = _pallas_zero_tr_fn(*vals, fp_min_n=eff_fp_min_n)
            y_s = checkpoint_name(y, "tpu_triattn_out")
            return y_s, (vals, pert, active_idxs, None)

        active_vals = tuple(vals[i] for i in active_idxs)
        y, vjp_fn = jax.vjp(_eval_subset, *active_vals)
        y_s = checkpoint_name(y, "tpu_triattn_out")
        return y_s, (vals, pert, active_idxs, vjp_fn)

    def _bwd(res: Any, dy: Any) -> tuple[Any, ...]:
        vals, pert, active_idxs, vjp_fn = res
        if _is_sym_zero(jax, dy):
            return tuple(
                _sym_zero_like(jax, jnp, vals[i]) if pert[i] else None
                for i in range(12)
            )
        out_grads: list[Any] = [None] * 12
        if vjp_fn is not None and active_idxs:
            sub_grads = vjp_fn(dy.astype(out_dtype))
            for slot, g in zip(active_idxs, sub_grads):
                out_grads[slot] = g
        # Ensure perturbed unused optional/mask slots carry clean SymbolicZero.
        active_set = set(active_idxs)
        for i in range(12):
            if pert[i] and i not in active_set:
                out_grads[i] = _sym_zero_like(jax, jnp, vals[i])
        return tuple(out_grads)

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)

    ln_o_arg = ln_offset if has_ln_offset else jnp.zeros((), dtype=jnp.float32)
    b_g_arg = b_g if has_bg else jnp.zeros((), dtype=jnp.float32)
    b_o_arg = b_o if has_bo else jnp.zeros((), dtype=jnp.float32)
    pm_arg = pair_mask if has_pair_mask else jnp.zeros((), dtype=jnp.float32)
    return _op(
        z, ln_scale, ln_o_arg, w_bias, w_q, w_k, w_v, w_g, b_g_arg, w_o, b_o_arg, pm_arg
    )


def af3_single_transition_bf16(
    s: Any,
    ln_scale: Any,
    w_a: Any,
    w_b: Any,
    w_out: Any,
    *,
    ln_offset: Any | None = None,
    b_a: Any | None = None,
    b_b: Any | None = None,
    b_out: Any | None = None,
    residual_add: bool = True,
    eps: float = 1e-5,
) -> Any:
    """AF3 ``single_transition`` SwiGLU helper (2D ``[L, C_s]`` or 3D ``[B, L, C_s]``).

    Expects ``w_a [C_s, H]``, ``w_b [C_s, H]``, ``w_out [H, C_s]`` (matching
    ``pallas_pair_swiglu_bf16``). Runs FP32 LayerNorm and BF16 MXU dots on TPU
    (FP32 dots on CPU to avoid Eigen BF16->F32 DotThunk limits) with exact
    BF16-rounded residual addition.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    sf = s.astype(jnp.float32)
    mean = jnp.mean(sf, axis=-1, keepdims=True)
    var = jnp.mean((sf - mean) ** 2, axis=-1, keepdims=True)
    h_f = (sf - mean) * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32)
    if ln_offset is not None:
        h_f = h_f + ln_offset.astype(jnp.float32)

    dot_dt = jnp.bfloat16 if _pallas_tpu._is_tpu() else jnp.float32
    x_ln = h_f.astype(dot_dt)
    a = jnp.dot(x_ln, w_a.astype(dot_dt), preferred_element_type=jnp.float32)
    if b_a is not None:
        a = a + b_a.astype(jnp.float32)
    b = jnp.dot(x_ln, w_b.astype(dot_dt), preferred_element_type=jnp.float32)
    if b_b is not None:
        b = b + b_b.astype(jnp.float32)
    mid = ((a * jax.nn.sigmoid(a)) * b).astype(dot_dt)
    delta = jnp.dot(mid, w_out.astype(dot_dt), preferred_element_type=jnp.float32)
    if b_out is not None:
        delta = delta + b_out.astype(jnp.float32)
    if residual_add:
        return (sf + delta).astype(s.dtype)
    return delta.astype(s.dtype)


def _safe_masked_softmax(
    jax: Any,
    jnp: Any,
    logits: Any,
    attn_valid: Any,
    mask_bias: float,
) -> tuple[Any, Any]:
    """Compute masked softmax with strictly finite 0.0 outputs & grads on invalid/empty rows."""
    has_valid_key = jnp.any(attn_valid, axis=-1, keepdims=True)
    if math.isinf(mask_bias) and mask_bias < 0.0:
        l_max = jax.lax.stop_gradient(
            jnp.where(
                has_valid_key,
                jnp.max(jnp.where(attn_valid, logits, -jnp.inf), axis=-1, keepdims=True),
                0.0,
            )
        )
        exp_l = jnp.where(
            attn_valid,
            jnp.exp(jnp.where(attn_valid, logits - l_max, 0.0)),
            0.0,
        )
        denom = jnp.sum(exp_l, axis=-1, keepdims=True)
        attn = jnp.where(has_valid_key, exp_l / jnp.where(denom > 0.0, denom, 1.0), 0.0)
    else:
        fill_val = jnp.where(has_valid_key, float(mask_bias), 0.0)
        logits_safe = jnp.where(attn_valid, logits, fill_val)
        attn = jnp.where(has_valid_key, jax.nn.softmax(logits_safe, axis=-1), 0.0)
    return attn, has_valid_key


def af3_msa_opm_bf16(
    m: Any,
    z: Any,
    ln_scale: Any,
    left_w: Any,
    right_w: Any,
    out_w: Any,
    *,
    ln_offset: Any | None = None,
    left_b: Any | None = None,
    right_b: Any | None = None,
    out_b: Any | None = None,
    msa_mask: Any | None = None,
    seq_weights: Any | None = None,
    seq_mask: Any | None = None,
    bias_after_mean: bool = True,
    residual_add: bool = True,
    eps: float = 1e-5,
    opm_eps: float = 1e-3,
    interpret: bool | None = None,
) -> Any:
    """AF3 ``OuterProductMean`` via ``pallas_opm_epilogue_bf16`` with BF16 MXU dots.

    Expects C-ABI-transposed ``left_w [C_m, C_opm]``, ``right_w [C_m, C_opm]``,
    and ``out_w [C_opm * C_opm, C_z]``.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu, _pallas_tpu_ops  # noqa: PLC0415

    m_valid = (
        jnp.ones((m.shape[0], m.shape[1]), dtype=jnp.bool_)
        if msa_mask is None
        else (msa_mask > 0)
    )
    if seq_mask is not None:
        sm_b = seq_mask > 0
        m_valid = m_valid & jax.lax.broadcast_in_dim(sm_b, m_valid.shape, (1,))
    else:
        sm_b = None
    if seq_weights is not None:
        sw_f32 = seq_weights.astype(jnp.float32)
        sw_pos = jnp.isfinite(sw_f32) & (sw_f32 > 0.0)
        sw_safe = jnp.where(sw_pos, sw_f32, 0.0)
        # Double-where keeps sqrt gradient finite (0.0) when seq_weights <= 0 or NaN.
        sw_sqrt = jnp.where(sw_pos, jnp.sqrt(jnp.where(sw_pos, sw_f32, 1.0)), 0.0)
        m_valid = m_valid & jax.lax.broadcast_in_dim(sw_pos, m_valid.shape, (0,))
    else:
        sw_safe = None
        sw_sqrt = None

    m_valid_m = jax.lax.broadcast_in_dim(m_valid, m.shape, (0, 1))
    # Sanitize masked rows before casting/LN so NaN in padded MSA entries cannot
    # poison LayerNorm statistics, linear projections, or backward gradients.
    m_safe = jnp.where(m_valid_m, m, jnp.zeros((), dtype=m.dtype))
    mf = m_safe.astype(jnp.float32)
    mean = jnp.mean(mf, axis=-1, keepdims=True)
    var = jnp.mean((mf - mean) ** 2, axis=-1, keepdims=True)
    h = (mf - mean) * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32)
    if ln_offset is not None:
        h = h + ln_offset.astype(jnp.float32)

    dot_dt = jnp.bfloat16 if _pallas_tpu._is_tpu() else jnp.float32
    h_dot = h.astype(dot_dt)
    mm_bin = m_valid.astype(jnp.float32)
    left = jnp.dot(h_dot, left_w.astype(dot_dt), preferred_element_type=jnp.float32)
    if left_b is not None:
        left = left + left_b.astype(jnp.float32)
    right = jnp.dot(h_dot, right_w.astype(dot_dt), preferred_element_type=jnp.float32)
    if right_b is not None:
        right = right + right_b.astype(jnp.float32)

    m_valid_opm = jax.lax.broadcast_in_dim(m_valid, left.shape, (0, 1))
    if sw_safe is not None and sw_sqrt is not None:
        # Explicit einsum avoids degenerate 1-dim broadcasts in libtpu 0.0.48.1.
        left = jnp.einsum("sl,slc->slc", mm_bin, jnp.einsum("s,slc->slc", sw_sqrt, left))
        right = jnp.einsum("sl,slc->slc", mm_bin, jnp.einsum("s,slc->slc", sw_sqrt, right))
        mm_denom = jnp.einsum("s,sl->sl", sw_safe, mm_bin)
    else:
        left = jnp.einsum("sl,slc->slc", mm_bin, left)
        right = jnp.einsum("sl,slc->slc", mm_bin, right)
        mm_denom = mm_bin
    left = jnp.where(m_valid_opm, left, 0.0).astype(jnp.bfloat16)
    right = jnp.where(m_valid_opm, right, 0.0).astype(jnp.bfloat16)

    if residual_add and sm_b is not None:
        z_valid_2d = jax.lax.broadcast_in_dim(sm_b, (z.shape[0], z.shape[1]), (0,)) & jax.lax.broadcast_in_dim(
            sm_b, (z.shape[0], z.shape[1]), (1,)
        )
        z_res = jnp.where(
            jax.lax.broadcast_in_dim(z_valid_2d, z.shape, (0, 1)),
            z,
            jnp.zeros((), dtype=z.dtype),
        )
    else:
        z_res = z if residual_add else None

    inv_norm = jnp.reciprocal(float(opm_eps) + jnp.einsum("si,sj->ij", mm_denom, mm_bin))
    epilogue_b = None if bias_after_mean else out_b
    out = _pallas_tpu_ops.pallas_opm_epilogue_bf16(
        left,
        right,
        out_w.astype(jnp.bfloat16),
        epilogue_b,
        inv_norm,
        x_res=z_res,
        residual_add=residual_add,
        interpret=interpret,
    )
    if bias_after_mean and out_b is not None:
        out = (out.astype(jnp.float32) + out_b.astype(jnp.float32)).astype(z.dtype)
    return out.astype(z.dtype)


def af3_msa_opm_xla_bf16(
    m: Any,
    z: Any,
    ln_scale: Any,
    left_w: Any,
    right_w: Any,
    out_w: Any,
    *,
    ln_offset: Any | None = None,
    left_b: Any | None = None,
    right_b: Any | None = None,
    out_b: Any | None = None,
    msa_mask: Any | None = None,
    seq_weights: Any | None = None,
    seq_mask: Any | None = None,
    bias_after_mean: bool = True,
    residual_add: bool = True,
    eps: float = 1e-5,
    opm_eps: float = 1e-3,
) -> Any:
    """Fast BF16-MXU XLA ``OuterProductMean`` avoiding Pallas fallback overhead.

    Preserves exact masked LayerNorm sanitization, double-where ``seq_weights``
    gradients, zero singleton broadcasts, and ``bias_after_mean`` semantics.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    l_dim = int(m.shape[1])
    c_opm = int(left_w.shape[1])
    m_valid = (
        jnp.ones((m.shape[0], m.shape[1]), dtype=jnp.bool_)
        if msa_mask is None
        else (msa_mask > 0)
    )
    if seq_mask is not None:
        sm_b = seq_mask > 0
        m_valid = m_valid & jax.lax.broadcast_in_dim(sm_b, m_valid.shape, (1,))
    else:
        sm_b = None
    if seq_weights is not None:
        sw_f32 = seq_weights.astype(jnp.float32)
        sw_pos = jnp.isfinite(sw_f32) & (sw_f32 > 0.0)
        sw_safe = jnp.where(sw_pos, sw_f32, 0.0)
        sw_sqrt = jnp.where(sw_pos, jnp.sqrt(jnp.where(sw_pos, sw_f32, 1.0)), 0.0)
        m_valid = m_valid & jax.lax.broadcast_in_dim(sw_pos, m_valid.shape, (0,))
    else:
        sw_safe = None
        sw_sqrt = None

    m_valid_m = jax.lax.broadcast_in_dim(m_valid, m.shape, (0, 1))
    m_safe = jnp.where(m_valid_m, m, jnp.zeros((), dtype=m.dtype))
    mf = m_safe.astype(jnp.float32)
    mean = jnp.mean(mf, axis=-1, keepdims=True)
    var = jnp.mean((mf - mean) ** 2, axis=-1, keepdims=True)
    h = (mf - mean) * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32)
    if ln_offset is not None:
        h = h + ln_offset.astype(jnp.float32)

    dot_dt = jnp.bfloat16 if _pallas_tpu._is_tpu() else jnp.float32
    h_dot = h.astype(dot_dt)
    mm_bin = m_valid.astype(jnp.float32)
    left = jnp.dot(h_dot, left_w.astype(dot_dt), preferred_element_type=jnp.float32)
    if left_b is not None:
        left = left + left_b.astype(jnp.float32)
    right = jnp.dot(h_dot, right_w.astype(dot_dt), preferred_element_type=jnp.float32)
    if right_b is not None:
        right = right + right_b.astype(jnp.float32)

    m_valid_opm = jax.lax.broadcast_in_dim(m_valid, left.shape, (0, 1))
    if sw_safe is not None and sw_sqrt is not None:
        left = jnp.einsum("sl,slc->slc", mm_bin, jnp.einsum("s,slc->slc", sw_sqrt, left))
        right = jnp.einsum("sl,slc->slc", mm_bin, jnp.einsum("s,slc->slc", sw_sqrt, right))
        mm_denom = jnp.einsum("s,sl->sl", sw_safe, mm_bin)
    else:
        left = jnp.einsum("sl,slc->slc", mm_bin, left)
        right = jnp.einsum("sl,slc->slc", mm_bin, right)
        mm_denom = mm_bin
    left_dot = jnp.where(m_valid_opm, left, 0.0).astype(dot_dt)
    right_dot = jnp.where(m_valid_opm, right, 0.0).astype(dot_dt)

    inv_norm = jnp.reciprocal(float(opm_eps) + jnp.einsum("si,sj->ij", mm_denom, mm_bin))
    outer = jnp.einsum(
        "sia,sjb->ijab",
        left_dot,
        right_dot,
        preferred_element_type=jnp.float32,
    )
    outer_flat = outer.reshape((l_dim, l_dim, c_opm * c_opm))
    ow_dot = out_w.astype(dot_dt)
    if bias_after_mean:
        scaled = jnp.einsum("ijc,ij->ijc", outer_flat, inv_norm).astype(dot_dt)
        delta = jnp.dot(scaled, ow_dot, preferred_element_type=jnp.float32)
        if out_b is not None:
            delta = delta + out_b.astype(jnp.float32)
    else:
        proj = jnp.dot(outer_flat.astype(dot_dt), ow_dot, preferred_element_type=jnp.float32)
        if out_b is not None:
            proj = proj + out_b.astype(jnp.float32)
        delta = jnp.einsum("ijc,ij->ijc", proj, inv_norm)

    if residual_add:
        if sm_b is not None:
            z_valid_2d = jax.lax.broadcast_in_dim(sm_b, (z.shape[0], z.shape[1]), (0,)) & jax.lax.broadcast_in_dim(
                sm_b, (z.shape[0], z.shape[1]), (1,)
            )
            z_res = jnp.where(
                jax.lax.broadcast_in_dim(z_valid_2d, z.shape, (0, 1)),
                z,
                jnp.zeros((), dtype=z.dtype),
            )
        else:
            z_res = z
        out = z_res.astype(jnp.float32) + delta
    else:
        out = delta
    return out.astype(z.dtype)


def af3_msa_opm_stream_bf16(
    m: Any,
    z: Any,
    ln_scale: Any,
    left_w: Any,
    right_w: Any,
    out_w: Any,
    *,
    ln_offset: Any | None = None,
    left_b: Any | None = None,
    right_b: Any | None = None,
    out_b: Any | None = None,
    msa_mask: Any | None = None,
    seq_weights: Any | None = None,
    seq_mask: Any | None = None,
    bias_after_mean: bool = True,
    residual_add: bool = True,
    eps: float = 1e-5,
    opm_eps: float = 1e-3,
    s_chunk: int | None = None,
) -> Any:
    """Streaming ``S``-chunked BF16-MXU ``OuterProductMean`` with FP32 accumulators.

    Streams over MSA chunks of ``s_chunk`` (default ``8`` for ``L >= 512``,
    ``16`` otherwise), projecting inside each chunk so the scan carry stays
    ``[L, L, C_z]`` FP32 numerator + ``[L, L]`` FP32 denominator instead of
    materializing ``[L, L, C_opm * C_opm]``. Applies ``opm_eps``, ``out_b``, and
    ``residual_add`` strictly once after the scan. Zero singleton broadcasts.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    n_msa, l_dim, c_m = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
    c_opm = int(left_w.shape[1])
    c_z = int(out_w.shape[1])
    eff_chunk = (
        int(s_chunk)
        if (s_chunk is not None and int(s_chunk) > 0)
        else (8 if l_dim >= MSA_FWD_INFERENCE_MIN_L else MSA_OPM_STREAM_DEFAULT_CHUNK)
    )
    eff_chunk = max(1, min(eff_chunk, max(1, n_msa)))
    n_chunks = (n_msa + eff_chunk - 1) // eff_chunk
    pad_s = n_chunks * eff_chunk - n_msa

    dot_dt = jnp.bfloat16 if _pallas_tpu._is_tpu() else jnp.float32
    lw_dot = left_w.astype(dot_dt)
    rw_dot = right_w.astype(dot_dt)
    ow_3d_dot = out_w.reshape((c_opm, c_opm, c_z)).astype(dot_dt)
    ln_s_f32 = ln_scale.astype(jnp.float32)
    ln_o_f32 = ln_offset.astype(jnp.float32) if ln_offset is not None else None
    lb_f32 = left_b.astype(jnp.float32) if left_b is not None else None
    rb_f32 = right_b.astype(jnp.float32) if right_b is not None else None

    has_sm = seq_mask is not None
    sm_b = (seq_mask > 0) if has_sm else None
    has_sw = seq_weights is not None
    if pad_s > 0:
        m_pad = jnp.pad(m, ((0, pad_s), (0, 0), (0, 0)))
        if msa_mask is not None:
            mm_pad = jnp.pad(msa_mask > 0, ((0, pad_s), (0, 0)), constant_values=False)
        else:
            mm_base = jnp.ones((n_msa, l_dim), dtype=jnp.bool_)
            mm_pad = jnp.pad(mm_base, ((0, pad_s), (0, 0)), constant_values=False)
        sw_pad = (
            jnp.pad(seq_weights.astype(jnp.float32), ((0, pad_s),), constant_values=0.0)
            if has_sw
            else None
        )
    else:
        m_pad = m
        mm_pad = (msa_mask > 0) if msa_mask is not None else jnp.ones((n_msa, l_dim), dtype=jnp.bool_)
        sw_pad = seq_weights.astype(jnp.float32) if has_sw else None

    m_chunks = m_pad.reshape((n_chunks, eff_chunk, l_dim, c_m))
    mm_chunks = mm_pad.reshape((n_chunks, eff_chunk, l_dim))
    sw_chunks = sw_pad.reshape((n_chunks, eff_chunk)) if sw_pad is not None else None

    def _chunk_step(carry: tuple[Any, Any], item: Any) -> tuple[tuple[Any, Any], None]:
        num_acc, den_acc = carry
        if sw_chunks is not None:
            m_c, mm_c, sw_c = item
        else:
            m_c, mm_c = item
            sw_c = None

        mv_c = mm_c
        if sm_b is not None:
            mv_c = mv_c & jax.lax.broadcast_in_dim(sm_b, mv_c.shape, (1,))
        if sw_c is not None:
            sw_pos_c = jnp.isfinite(sw_c) & (sw_c > 0.0)
            sw_safe_c = jnp.where(sw_pos_c, sw_c, 0.0)
            sw_sqrt_c = jnp.where(sw_pos_c, jnp.sqrt(jnp.where(sw_pos_c, sw_c, 1.0)), 0.0)
            mv_c = mv_c & jax.lax.broadcast_in_dim(sw_pos_c, mv_c.shape, (0,))
        else:
            sw_safe_c = None
            sw_sqrt_c = None

        mv_m_c = jax.lax.broadcast_in_dim(mv_c, m_c.shape, (0, 1))
        m_safe_c = jnp.where(mv_m_c, m_c, jnp.zeros((), dtype=m_c.dtype))
        mf_c = m_safe_c.astype(jnp.float32)
        mean_c = jnp.mean(mf_c, axis=-1, keepdims=True)
        var_c = jnp.mean((mf_c - mean_c) ** 2, axis=-1, keepdims=True)
        h_c = (mf_c - mean_c) * jax.lax.rsqrt(var_c + float(eps)) * ln_s_f32
        if ln_o_f32 is not None:
            h_c = h_c + ln_o_f32

        h_dot_c = h_c.astype(dot_dt)
        mm_bin_c = mv_c.astype(jnp.float32)
        left_c = jnp.dot(h_dot_c, lw_dot, preferred_element_type=jnp.float32)
        if lb_f32 is not None:
            left_c = left_c + lb_f32
        right_c = jnp.dot(h_dot_c, rw_dot, preferred_element_type=jnp.float32)
        if rb_f32 is not None:
            right_c = right_c + rb_f32

        mv_opm_c = jax.lax.broadcast_in_dim(mv_c, left_c.shape, (0, 1))
        if sw_safe_c is not None and sw_sqrt_c is not None:
            left_c = jnp.einsum("sl,slc->slc", mm_bin_c, jnp.einsum("s,slc->slc", sw_sqrt_c, left_c))
            right_c = jnp.einsum("sl,slc->slc", mm_bin_c, jnp.einsum("s,slc->slc", sw_sqrt_c, right_c))
            mm_den_c = jnp.einsum("s,sl->sl", sw_safe_c, mm_bin_c)
        else:
            left_c = jnp.einsum("sl,slc->slc", mm_bin_c, left_c)
            right_c = jnp.einsum("sl,slc->slc", mm_bin_c, right_c)
            mm_den_c = mm_bin_c
        left_dot_c = jnp.where(mv_opm_c, left_c, 0.0).astype(dot_dt)
        right_dot_c = jnp.where(mv_opm_c, right_c, 0.0).astype(dot_dt)

        rw_proj_c = jnp.einsum(
            "sjb,abz->sajz",
            right_dot_c,
            ow_3d_dot,
            preferred_element_type=jnp.float32,
        )
        num_c = jnp.einsum(
            "sia,sajz->ijz",
            left_dot_c,
            rw_proj_c.astype(dot_dt),
            preferred_element_type=jnp.float32,
        )
        den_c = jnp.einsum("si,sj->ij", mm_den_c, mm_bin_c)
        return (num_acc + num_c, den_acc + den_c), None

    init_carry = (
        jnp.zeros((l_dim, l_dim, c_z), dtype=jnp.float32),
        jnp.zeros((l_dim, l_dim), dtype=jnp.float32),
    )
    scan_xs = (m_chunks, mm_chunks, sw_chunks) if sw_chunks is not None else (m_chunks, mm_chunks)
    (num_acc, den_acc), _ = jax.lax.scan(_chunk_step, init_carry, scan_xs)

    inv_norm = jnp.reciprocal(float(opm_eps) + den_acc)
    if bias_after_mean:
        delta = jnp.einsum("ijz,ij->ijz", num_acc, inv_norm)
        if out_b is not None:
            delta = delta + out_b.astype(jnp.float32)
    else:
        num_b = num_acc + out_b.astype(jnp.float32) if out_b is not None else num_acc
        delta = jnp.einsum("ijz,ij->ijz", num_b, inv_norm)

    if residual_add:
        if sm_b is not None:
            z_valid_2d = jax.lax.broadcast_in_dim(sm_b, (z.shape[0], z.shape[1]), (0,)) & jax.lax.broadcast_in_dim(
                sm_b, (z.shape[0], z.shape[1]), (1,)
            )
            z_res = jnp.where(
                jax.lax.broadcast_in_dim(z_valid_2d, z.shape, (0, 1)),
                z,
                jnp.zeros((), dtype=z.dtype),
            )
        else:
            z_res = z
        out = z_res.astype(jnp.float32) + delta
    else:
        out = delta
    return out.astype(z.dtype)


# ---------------------------------------------------------------------------
# Full 48-block AF3 Pairformer lax.scan + SKU-aware selective remat
# ---------------------------------------------------------------------------


def resolve_af3_pairformer_remat_policy(
    seq_len: int,
    *,
    num_blocks: int = 48,
    c_z: int = 128,
    h_tri: int = 4,
    chip_version: str | None = None,
    effective_hbm_gib: float | None = None,
    policy: str = "auto",
    is_inference: bool = False,
) -> str:
    """Choose SKU-aware remat policy for a full AF3 Pairformer ``lax.scan`` stack.

    Targets safe headroom inside:
      - ``v5e`` (``15.75 GiB`` usable): ``save_tri_stat_msa`` for ``L <= 384``, ``block`` above.
      - ``v6e`` (``31.24 GiB`` usable): ``save_tri_stat_msa`` for ``L <= 640``
        (``~10.55 GiB`` saved across 48 blocks at ``L=640``, zero TriAttn
        ``fwdlse`` replay!), ``save_tri_stride2_msa`` for ``640 < L <= 832``
        (covering ``L=768`` at ``~14.38 GiB`` analytical), ``block`` above
        (covering ``L=896`` at ``~9.23 GiB`` and ``L=1024`` at ``~12.05 GiB``
        analytical inside ``31.24 GiB`` usable HBM where uncheckpointed XLA OOMs).
      - ``v5p`` (``95.73 GiB`` usable): ``save_tri_s123_msa`` for ``L <= 512``,
        ``save_tri_s3_z_msa`` for ``L <= 640``, ``save_tri_stat_msa`` for ``L <= 1024``,
        ``block`` above.

    All non-``block`` selections are additionally guarded against
    ``estimate_af3_pairformer_scan_hbm_gib(...)`` exceeding the SKU headroom
    fraction so wide ``c_z > 128`` or deeper stacks automatically step down.
    """
    if is_inference:
        return "none"
    pol_norm = str(policy or "auto").strip().lower()
    if pol_norm != "auto":
        return pol_norm

    n = int(seq_len)
    n_blk = max(1, int(num_blocks))
    cz_i = max(1, int(c_z))
    ht_i = max(1, int(h_tri))
    if n_blk <= 2 and n <= 256:
        return "none"

    if effective_hbm_gib is not None:
        hbm_gib = float(effective_hbm_gib)
    elif chip_version is not None:
        sku = _normalize_chip_sku(chip_version)
        hbm_gib = {"v5e": 15.75, "v6e": 31.24, "v5p": 95.73}.get(sku, 15.75)
    else:
        _, _, sku, is_tpu = _hw_info()
        if not is_tpu:
            return "block"
        hbm_gib = {"v5e": 15.75, "v6e": 31.24, "v5p": 95.73}.get(sku, 15.75)

    def _fits(pol_cand: str, frac: float) -> bool:
        return (
            estimate_af3_pairformer_scan_hbm_gib(
                n_blk, n, c_z=cz_i, h_tri=ht_i, policy=pol_cand, has_single=True
            )
            <= frac * hbm_gib
        )

    scale = (float(n_blk) / 48.0) * (float(cz_i) / 128.0)
    if hbm_gib >= 80.0:
        if n <= 512 and _fits("save_tri_s123_msa", 0.78):
            return "save_tri_s123_msa"
        if n <= 640 and _fits("save_tri_s3_z_msa", 0.78):
            return "save_tri_s3_z_msa"
        if n <= 1024 and _fits("save_tri_stat_msa", 0.78):
            return "save_tri_stat_msa"
        if n <= 1024 and _fits("save_tri_stride2_msa", 0.78):
            return "save_tri_stride2_msa"
        return "block"
    if hbm_gib >= 24.0:
        if (n <= 640 or (n <= 768 and scale <= 0.70)) and _fits("save_tri_stat_msa", 0.72):
            return "save_tri_stat_msa"
        if n <= 832 and _fits("save_tri_stride2_msa", 0.72):
            return "save_tri_stride2_msa"
        return "block"
    # v5e (15.75 GiB)
    if (n <= 384 or (n <= 512 and scale <= 0.55)) and _fits("save_tri_stat_msa", 0.72):
        return "save_tri_stat_msa"
    return "block"


def estimate_af3_pairformer_scan_hbm_gib(
    num_blocks: int,
    seq_len: int,
    *,
    c_z: int = 128,
    h_tri: int = 4,
    policy: str = "save_tri_stat_msa",
    has_single: bool = False,
    c_s: int = 384,
) -> float:
    """Analytical residual + carry HBM estimate (GiB) for ``af3_pairformer_scan_tpu``."""
    gib = float(1024 ** 3)
    n = float(seq_len)
    nb = float(num_blocks)
    pair_b = n * n * float(c_z) * 2.0
    # Scan boundary carry (z per block for block remat; single tensor is tiny).
    carry_b = nb * pair_b
    if has_single:
        carry_b += nb * n * float(c_s) * 4.0
    # TriAttn (y bf16 + stat f32) across 2 TriAttn ops/block.
    tri_stat_b = nb * 2.0 * (pair_b + n * n * float(2 * h_tri) * 4.0)
    trimul_pair_b = nb * 2.0 * pair_b

    pol = str(policy or "block").strip().lower()
    if pol in ("none",):
        # Uncheckpointed upper-bound proxy (~4x pair intermediates per block).
        return (carry_b + nb * 10.0 * pair_b) / gib
    if pol == "block":
        return carry_b / gib
    if pol in ("save_tri_stat_msa", "save_tri_msa", "save_pallas"):
        return (carry_b + tri_stat_b) / gib
    if pol in ("save_tri_stride2_msa", "save_pallas_stride2"):
        return (carry_b + 0.5 * tri_stat_b) / gib
    if pol == "save_tri_s3_stride2_msa":
        return (carry_b + tri_stat_b + 0.5 * trimul_pair_b) / gib
    if pol == "save_tri_s3_msa":
        return (carry_b + tri_stat_b + trimul_pair_b) / gib
    if pol == "save_tri_s3_z_msa":
        return (carry_b + tri_stat_b + 2.0 * trimul_pair_b) / gib
    if pol == "save_tri_s123_msa":
        return (carry_b + tri_stat_b + 4.0 * trimul_pair_b) / gib
    return (carry_b + tri_stat_b) / gib


def stack_af3_block_weights(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack a sequence of per-block AF3 weight dicts along leading axis 0 for ``lax.scan``."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    if not blocks:
        raise ValueError("blocks must be non-empty")
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *blocks)


def _af3_block_step(
    jax: Any,
    jnp: Any,
    pf_ops: Any,
    tpu_backend: Any,
    _pallas_tpu: Any,
    _pallas_tpu_ops: Any,
    _pallas_transition_tpu: Any,
    _pallas_trimul_mosaic: Any,
    s: Any | None,
    z: Any,
    bw: Mapping[str, Any],
    eff_cfg: Mapping[str, Any],
    eff_sm: Any | None,
    eff_pm: Any | None,
    eff_2d: Any | None,
    *,
    c_z: int,
    l_dim: int,
    is_v6e: bool,
    has_single: bool,
    skip_tm: bool,
    skip_ta: bool,
    is_swiglu: bool,
    mask_all_valid: bool | None = None,
    mask_semantics_ok_start: bool | None = None,
    mask_semantics_ok_end: bool | None = None,
    use_pallas: bool = True,
    use_zero_transpose_end: bool | None = None,
    interpret: bool | None = None,
) -> tuple[Any | None, Any]:
    op_flags = int(eff_cfg["op_flags"])
    nk = int(eff_cfg["norm_kind"])
    eps = float(eff_cfg["ln_eps_f32"])
    has_offset = bool(eff_cfg["norm_has_offset"])
    eff_2d_ref = (
        jnp.ones((l_dim, l_dim), dtype=jnp.uint8) if eff_2d is None else eff_2d
    )
    eff_2d_3d = (eff_2d > 0)[:, :, None] if eff_2d is not None else None
    sm_2d = (eff_sm[:, None] > 0) if (has_single and eff_sm is not None) else None
    if eff_2d_3d is not None:
        z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
    if sm_2d is not None and s is not None:
        s = jnp.where(sm_2d, s, jnp.zeros((), dtype=s.dtype))

    if use_pallas:
        if not skip_tm:
            z, _ = tpu_backend._af3_dispatch_trimul_block(
                jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d_ref, bw["tm_out"], eff_cfg,
                outgoing=True, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
            )
            z, _ = tpu_backend._af3_dispatch_trimul_block(
                jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d_ref, bw["tm_in"], eff_cfg,
                outgoing=False, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
            )
        if not skip_ta:
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z, _ = tpu_backend._af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_start"], eff_cfg,
                ending=False, c_z=c_z, l_dim=l_dim,
                mask_all_valid=mask_all_valid,
                mask_semantics_ok=mask_semantics_ok_start,
            )
            z, _ = tpu_backend._af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_end"], eff_cfg,
                ending=True, c_z=c_z, l_dim=l_dim,
                mask_all_valid=mask_all_valid,
                mask_semantics_ok=mask_semantics_ok_end,
                use_zero_transpose_end=use_zero_transpose_end,
                interpret=interpret,
            )
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        z, _ = tpu_backend._af3_dispatch_pair_transition(
            jnp, jax, pf_ops, _pallas_transition_tpu, z, bw["pair_trans"], eff_cfg, l_dim=l_dim,
        )
    else:
        if not skip_tm:
            z = (z.astype(jnp.float32) + pf_ops._trimul_jax(jax, jnp, z, eff_2d_ref, bw["tm_out"], eff_cfg, outgoing=True)).astype(z.dtype)
            z = (z.astype(jnp.float32) + pf_ops._trimul_jax(jax, jnp, z, eff_2d_ref, bw["tm_in"], eff_cfg, outgoing=False)).astype(z.dtype)
        if not skip_ta:
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, eff_2d_ref, bw["ta_start"], eff_cfg, ending=False)).astype(z.dtype)
            z = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, eff_2d_ref, bw["ta_end"], eff_cfg, ending=True)).astype(z.dtype)
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        z = (z.astype(jnp.float32) + pf_ops._transition_jax(jax, jnp, z, bw["pair_trans"], eff_cfg)).astype(z.dtype)
    if eff_2d_3d is not None:
        z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))

    if has_single and s is not None:
        s = s + pf_ops._single_apb_jax(
            jax, jnp, s, z, None, eff_sm, eff_pm, bw["single_apb"], eff_cfg
        )
        if sm_2d is not None:
            s = jnp.where(sm_2d, s, jnp.zeros((), dtype=s.dtype))
        if use_pallas and is_swiglu and nk == pf_ops.AFM_PF_NORM_LN:
            st = bw["single_trans"]
            ln_off = st.get("ln_offset") if has_offset else None
            s = af3_single_transition_bf16(
                s,
                st["ln_scale"],
                st["w_a"].T,
                st["w_b"].T,
                st["w_out"].T,
                ln_offset=ln_off,
                residual_add=True,
                eps=eps,
            )
        else:
            s = s + pf_ops._transition_jax(jax, jnp, s, bw["single_trans"], eff_cfg)
        if sm_2d is not None:
            s = jnp.where(sm_2d, s, jnp.zeros((), dtype=s.dtype))
    return s, z


def af3_pairformer_scan_tpu(
    s_in: Any | None,
    z_in: Any,
    stacked_weights: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    remat_policy: str | Callable[..., bool] = "auto",
    is_inference: bool = False,
    use_zero_transpose_end: bool | None = None,
    chip_version: str | None = None,
    effective_hbm_gib: float | None = None,
    prevent_cse: bool = True,
    use_pallas: bool = True,
    interpret: bool | None = None,
    unroll: int = 1,
    mask_all_valid: bool | None = None,
) -> tuple[Any | None, Any]:
    """Run an N-block (e.g. 48-block) AF3 Pairformer stack via ``jax.lax.scan``.

    Avoids 48× unrolled XLA compile blow-up and applies SKU-aware selective
    rematerialization (reusing ``_tpu_remat`` checkpoint predicates) so
    ``L=384..640`` fits comfortably inside Cloud TPU ``v6e-1`` 32 GiB HBM for
    both forward inference and differentiable ``arg0`` design F+B.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415
    from ariax_formers.tpu import (  # noqa: PLC0415
        _pallas_tpu,
        _pallas_tpu_ops,
        _pallas_transition_tpu,
        _pallas_trimul_mosaic,
        _tpu_remat,
        backend as tpu_backend,
    )

    if z_in.ndim != 3 or int(z_in.shape[0]) != int(z_in.shape[1]):
        raise ValueError(f"Expected square 3D z_in [L, L, C_z], got {z_in.shape}")
    l_dim, c_z = int(z_in.shape[0]), int(z_in.shape[2])
    num_blocks = int(jax.tree_util.tree_leaves(stacked_weights)[0].shape[0])

    eff_cfg = dict(cfg)
    op_flags = int(eff_cfg["op_flags"])
    if seq_mask is not None or pair_mask is not None:
        op_flags &= ~pf_ops.AFM_PF_OP_MASK_ALL_VALID
        eff_cfg["op_flags"] = op_flags
    skip_tm = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIATTN)
    is_swiglu = bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    has_single = s_in is not None and bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_APB)

    _, hw_mxu, hw_chip_raw = _pallas_tpu._get_tpu_hw()
    eff_chip = chip_version if chip_version is not None else hw_chip_raw
    is_v6e = _tpu_tuning.is_v6e_or_newer(chip_version=eff_chip, mxu_column_size=hw_mxu)

    eff_sm, eff_pm, eff_2d = pf_ops._resolve_pair_masks_ref(
        jnp, op_flags, l_dim, seq_mask, pair_mask
    )
    mask_bias = float(eff_cfg.get("attn_mask_bias", -1e9))
    if mask_all_valid is None:
        if (op_flags & pf_ops.AFM_PF_OP_MASK_ALL_VALID) or (
            seq_mask is None and pair_mask is None
        ):
            eff_mask_all_valid: bool | None = True
        else:
            eff_mask_all_valid = tpu_backend._static_mask_is_all_valid(jax, jnp, eff_2d)
    else:
        eff_mask_all_valid = bool(mask_all_valid)

    eff_2d_opt = None if (seq_mask is None and pair_mask is None) else eff_2d
    # Resolve orientation-specific TriAttn mask eligibility BEFORE entering lax.scan
    # so the scan body never calls bool() on a closed-over or traced mask reduction.
    if eff_mask_all_valid is True or eff_2d_opt is None:
        step_mask_ok_start = True
        step_mask_ok_end = True
    elif eff_mask_all_valid is None:
        step_mask_ok_start = False
        step_mask_ok_end = False
    else:
        mask_ok_start = tpu_backend._static_triattn_mask_semantics_ok(
            jax,
            jnp,
            eff_2d_opt,
            op_flags=op_flags,
            mask_bias=mask_bias,
            ending=False,
            pf_ops=pf_ops,
            mask_all_valid=False,
        )
        mask_ok_end = tpu_backend._static_triattn_mask_semantics_ok(
            jax,
            jnp,
            eff_2d_opt,
            op_flags=op_flags,
            mask_bias=mask_bias,
            ending=True,
            pf_ops=pf_ops,
            mask_all_valid=False,
        )
        step_mask_ok_start = mask_ok_start is True
        step_mask_ok_end = mask_ok_end is True

    def _raw_block(carry: Any, bw: Mapping[str, Any]) -> tuple[Any, None]:
        if has_single:
            s_cur, z_cur = carry
        else:
            s_cur, z_cur = None, carry
        s_nxt, z_nxt = _af3_block_step(
            jax,
            jnp,
            pf_ops,
            tpu_backend,
            _pallas_tpu,
            _pallas_tpu_ops,
            _pallas_transition_tpu,
            _pallas_trimul_mosaic,
            s_cur,
            z_cur,
            bw,
            eff_cfg,
            eff_sm,
            eff_pm,
            eff_2d_opt,
            c_z=c_z,
            l_dim=l_dim,
            is_v6e=is_v6e,
            has_single=has_single,
            skip_tm=skip_tm,
            skip_ta=skip_ta,
            is_swiglu=is_swiglu,
            mask_all_valid=eff_mask_all_valid,
            mask_semantics_ok_start=step_mask_ok_start,
            mask_semantics_ok_end=step_mask_ok_end,
            use_pallas=use_pallas,
            use_zero_transpose_end=use_zero_transpose_end,
            interpret=interpret,
        )
        return ((s_nxt, z_nxt) if has_single else z_nxt), None

    def _wrap_block(pol_obj: str | Callable[..., bool]) -> Callable[..., Any]:
        if callable(pol_obj):
            return jax.checkpoint(_raw_block, policy=pol_obj, prevent_cse=prevent_cse)
        pol_s = str(pol_obj).strip().lower()
        if pol_s == "none":
            return _raw_block
        pred = _tpu_remat._SINGLE_BLOCK_POLICIES.get(pol_s)
        if pred is not None:
            return jax.checkpoint(_raw_block, policy=pred, prevent_cse=prevent_cse)
        return jax.checkpoint(_raw_block, prevent_cse=prevent_cse)

    def _run_scan_with_policy(
        carry_init_arg: Any,
        xs_arg: Any,
        n_blk_arg: int,
        eff_policy_arg: str | Callable[..., bool],
    ) -> Any:
        if callable(eff_policy_arg):
            step_fn = _wrap_block(eff_policy_arg)
            c_out, _ = jax.lax.scan(step_fn, carry_init_arg, xs_arg, unroll=int(unroll))
            return c_out
        if (
            eff_policy_arg in ("save_tri_stride2_msa", "save_pallas_stride2", "save_tri_s3_stride2_msa")
            and n_blk_arg >= 2
        ):
            if eff_policy_arg == "save_tri_s3_stride2_msa":
                even_fn = _wrap_block("save_tri_s3_msa")
                odd_fn = _wrap_block("save_tri_stat_msa")
            elif eff_policy_arg == "save_tri_stride2_msa":
                # save_tri_stat_msa preserves both tpu_triattn_out and fwdlse stats
                # on even blocks (zero replay, matches estimate_af3_pairformer_scan_hbm_gib).
                even_fn = _wrap_block("save_tri_stat_msa")
                odd_fn = _wrap_block("block")
            else:
                even_fn = _wrap_block("save_pallas")
                odd_fn = _wrap_block("block")

            n_even = (n_blk_arg // 2) * 2
            head_xs = jax.tree_util.tree_map(lambda x: x[:n_even], xs_arg)
            paired_w = jax.tree_util.tree_map(
                lambda x: x.reshape((n_even // 2, 2, *x.shape[1:])),
                head_xs,
            )

            def _pair_step(carry: Any, bw_pair: Any) -> tuple[Any, None]:
                bw0 = jax.tree_util.tree_map(lambda x: x[0], bw_pair)
                bw1 = jax.tree_util.tree_map(lambda x: x[1], bw_pair)
                carry, _ = even_fn(carry, bw0)
                carry, _ = odd_fn(carry, bw1)
                return carry, None

            c_out, _ = jax.lax.scan(_pair_step, carry_init_arg, paired_w, unroll=int(unroll))
            if n_even < n_blk_arg:
                tail_w = jax.tree_util.tree_map(lambda x: x[-1], xs_arg)
                c_out, _ = odd_fn(c_out, tail_w)
            return c_out
        step_fn = _wrap_block(eff_policy_arg)
        c_out, _ = jax.lax.scan(step_fn, carry_init_arg, xs_arg, unroll=int(unroll))
        return c_out

    s_init = s_in.astype(jnp.float32) if (has_single and s_in is not None) else None
    carry_init = (s_init, z_in) if has_single else z_in

    if callable(remat_policy):
        carry_out = _run_scan_with_policy(carry_init, stacked_weights, num_blocks, remat_policy)
    else:
        eff_policy = resolve_af3_pairformer_remat_policy(
            l_dim,
            num_blocks=num_blocks,
            c_z=c_z,
            h_tri=int(eff_cfg.get("H_tri", 4) or 4),
            chip_version=eff_chip,
            effective_hbm_gib=effective_hbm_gib,
            policy=str(remat_policy),
            is_inference=is_inference,
        )
        carry_out = _run_scan_with_policy(carry_init, stacked_weights, num_blocks, eff_policy)

    if has_single and s_in is not None:
        s_out, z_out = carry_out
        return s_out.astype(s_in.dtype), z_out.astype(z_in.dtype)
    return None, carry_out.astype(z_in.dtype)


# ---------------------------------------------------------------------------
# Full 4-block AF3 / Boltz-2 MSAModule (OPM + PWA + MSATrans + Pair Stack)
# ---------------------------------------------------------------------------


def _af3_ln_fp32(
    jax: Any,
    jnp: Any,
    x: Any,
    scale: Any | None,
    offset: Any | None,
    *,
    eps: float = 1e-5,
) -> Any:
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    h = (xf - mean) * jax.lax.rsqrt(var + float(eps))
    if scale is not None:
        h = h * scale.astype(jnp.float32)
    if offset is not None:
        h = h + offset.astype(jnp.float32)
    return h


def _af3_mxu_linear(
    jnp: Any,
    x: Any,
    w_in_out: Any,
    bias: Any | None,
    dot_dt: Any,
) -> Any:
    y = jnp.dot(x.astype(dot_dt), w_in_out.astype(dot_dt), preferred_element_type=jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y


def _resolve_triattn_scan_mask_flags(
    jax: Any,
    jnp: Any,
    tpu_backend: Any,
    pf_ops: Any,
    op_flags: int,
    l_dim: int,
    seq_mask: Any | None,
    pair_mask: Any | None,
    mask_bias: float,
    mask_all_valid: bool | None,
) -> tuple[Any | None, Any | None, Any, Any | None, bool | None, bool, bool]:
    """Resolve masks and orientation-specific TriAttn eligibility outside ``lax.scan``."""
    eff_op_flags = (
        op_flags & ~pf_ops.AFM_PF_OP_MASK_ALL_VALID
        if (seq_mask is not None or pair_mask is not None)
        else op_flags
    )
    eff_sm, eff_pm, eff_2d = pf_ops._resolve_pair_masks_ref(
        jnp, eff_op_flags, l_dim, seq_mask, pair_mask
    )
    if mask_all_valid is None:
        if (eff_op_flags & pf_ops.AFM_PF_OP_MASK_ALL_VALID) or (
            seq_mask is None and pair_mask is None
        ):
            eff_mask_all_valid: bool | None = True
        else:
            eff_mask_all_valid = tpu_backend._static_mask_is_all_valid(jax, jnp, eff_2d)
    else:
        eff_mask_all_valid = bool(mask_all_valid)

    eff_2d_opt = None if (seq_mask is None and pair_mask is None) else eff_2d
    if eff_mask_all_valid is True or eff_2d_opt is None:
        return eff_sm, eff_pm, eff_2d, eff_2d_opt, eff_mask_all_valid, True, True
    if eff_mask_all_valid is None:
        return eff_sm, eff_pm, eff_2d, eff_2d_opt, eff_mask_all_valid, False, False
    mask_ok_start = tpu_backend._static_triattn_mask_semantics_ok(
        jax,
        jnp,
        eff_2d_opt,
        op_flags=eff_op_flags,
        mask_bias=mask_bias,
        ending=False,
        pf_ops=pf_ops,
        mask_all_valid=False,
    )
    mask_ok_end = tpu_backend._static_triattn_mask_semantics_ok(
        jax,
        jnp,
        eff_2d_opt,
        op_flags=eff_op_flags,
        mask_bias=mask_bias,
        ending=True,
        pf_ops=pf_ops,
        mask_all_valid=False,
    )
    return (
        eff_sm,
        eff_pm,
        eff_2d,
        eff_2d_opt,
        eff_mask_all_valid,
        mask_ok_start is True,
        mask_ok_end is True,
    )


def _run_stride2_scan(
    jax: Any,
    wrap_block: Callable[[str | Callable[..., bool]], Callable[..., Any]],
    carry_init: Any,
    xs: Any,
    num_blocks: int,
    eff_policy: str | Callable[..., bool],
    *,
    unroll: int = 1,
) -> Any:
    if callable(eff_policy):
        c_out, _ = jax.lax.scan(wrap_block(eff_policy), carry_init, xs, unroll=int(unroll))
        return c_out
    if (
        eff_policy in ("save_tri_stride2_msa", "save_pallas_stride2", "save_tri_s3_stride2_msa")
        and num_blocks >= 2
    ):
        if eff_policy == "save_tri_s3_stride2_msa":
            even_fn = wrap_block("save_tri_s3_msa")
            odd_fn = wrap_block("save_tri_stat_msa")
        elif eff_policy == "save_tri_stride2_msa":
            even_fn = wrap_block("save_tri_stat_msa")
            odd_fn = wrap_block("block")
        else:
            even_fn = wrap_block("save_pallas")
            odd_fn = wrap_block("block")
        n_even = (num_blocks // 2) * 2
        head_xs = jax.tree_util.tree_map(lambda x: x[:n_even], xs)
        paired = jax.tree_util.tree_map(
            lambda x: x.reshape((n_even // 2, 2, *x.shape[1:])),
            head_xs,
        )

        def _pair_step(carry: Any, bw_pair: Any) -> tuple[Any, None]:
            bw0 = jax.tree_util.tree_map(lambda x: x[0], bw_pair)
            bw1 = jax.tree_util.tree_map(lambda x: x[1], bw_pair)
            carry, _ = even_fn(carry, bw0)
            carry, _ = odd_fn(carry, bw1)
            return carry, None

        c_out, _ = jax.lax.scan(_pair_step, carry_init, paired, unroll=int(unroll))
        if n_even < num_blocks:
            tail = jax.tree_util.tree_map(lambda x: x[-1], xs)
            c_out, _ = odd_fn(c_out, tail)
        return c_out
    c_out, _ = jax.lax.scan(wrap_block(eff_policy), carry_init, xs, unroll=int(unroll))
    return c_out


def af3_msa_pair_weighted_averaging_bf16(
    m: Any,
    z: Any,
    ln_m_scale: Any,
    ln_z_scale: Any,
    z_proj_w: Any,
    v_w: Any,
    g_w: Any,
    o_w: Any,
    *,
    ln_m_offset: Any | None = None,
    ln_z_offset: Any | None = None,
    g_b: Any | None = None,
    o_b: Any | None = None,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    msa_mask: Any | None = None,
    h_m: int | None = None,
    d_m: int | None = None,
    residual_add: bool = True,
    eps: float = 1e-5,
    mask_bias: float = -1e9,
    chunk_size: int | None = None,
) -> Any:
    """AF3 / Boltz-2 ``MSAPairWeightedAveraging`` with NaN-safe masking & BF16 MXU dots.

    Expects C-ABI-transposed ``z_proj_w [C_z, H_m]``, ``v_w [C_m, H_m * D_m]``,
    ``g_w [C_m, H_m * D_m]``, and ``o_w [H_m * D_m, C_m]``. Uses BF16×BF16→FP32
    MXU einsums/dots on TPU (FP32 dots on CPU for Eigen compatibility), masks
    globally absent MSA columns before softmax (intersected with ``seq_mask`` and
    ``pair_mask``), supports optional learned gate bias ``g_b``, and optionally
    scans over MSA-row chunks of ``chunk_size`` to bound peak HBM on deep MSAs.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    if m.ndim != 3 or z.ndim != 3:
        raise ValueError(f"Expected 3D m [S, L, C_m] and z [L, L, C_z], got {m.shape}, {z.shape}")
    n_msa, l_dim, c_m = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
    eff_h = int(z_proj_w.shape[1]) if h_m is None else int(h_m)
    hd = int(v_w.shape[1])
    eff_d = (hd // eff_h) if d_m is None else int(d_m)
    if eff_h * eff_d != hd:
        raise ValueError(f"Incompatible H_m={eff_h}, D_m={eff_d} for v_w shape {v_w.shape}")

    dot_dt = jnp.bfloat16 if _pallas_tpu._is_tpu() else jnp.float32
    col_mask = jnp.any(msa_mask > 0, axis=0) if msa_mask is not None else None
    has_attn_mask = (seq_mask is not None) or (pair_mask is not None) or (col_mask is not None)
    if has_attn_mask:
        attn_valid = jnp.ones((1, l_dim, l_dim), dtype=jnp.bool_)
        if seq_mask is not None:
            sm_b = seq_mask > 0
            attn_valid = attn_valid & sm_b[None, :, None] & sm_b[None, None, :]
        if col_mask is not None:
            attn_valid = attn_valid & col_mask[None, :, None] & col_mask[None, None, :]
        if pair_mask is not None:
            attn_valid = attn_valid & (pair_mask[None, :, :] > 0)
        # Sanitize z only on entries masked out of attention so NaN in padded pairs
        # cannot leak into LayerNorm stats, z_proj_w, or backward gradients.
        z_safe = jnp.where(attn_valid[0, :, :, None], z, jnp.zeros((), dtype=z.dtype))
    else:
        attn_valid = None
        z_safe = z

    zn = _af3_ln_fp32(jax, jnp, z_safe, ln_z_scale, ln_z_offset, eps=eps)
    b = _af3_mxu_linear(jnp, zn, z_proj_w, None, dot_dt)
    logits = jnp.transpose(b, (2, 0, 1))  # [H, L, L]
    if attn_valid is not None:
        logits = jnp.where(attn_valid, logits, 0.0)
        attn, row_valid = _safe_masked_softmax(jax, jnp, logits, attn_valid, mask_bias)
        row_valid_q = row_valid[0, :, 0]
        row_valid_3d: Any | None = row_valid_q[None, :, None]
        row_valid_4d: Any | None = row_valid_q[None, :, None, None]
    else:
        attn = jax.nn.softmax(logits, axis=-1)
        row_valid_3d = None
        row_valid_4d = None
    attn_dot = attn.astype(dot_dt)

    has_m_mask = (msa_mask is not None) or (seq_mask is not None)
    if has_m_mask:
        m_valid = jnp.ones((n_msa, l_dim), dtype=jnp.bool_)
        if msa_mask is not None:
            m_valid = m_valid & (msa_mask > 0)
        if seq_mask is not None:
            m_valid = m_valid & (seq_mask[None, :] > 0)
        m_valid_3d = m_valid[:, :, None]
        m_safe = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
    else:
        m_valid_3d = None
        m_safe = m

    def _pwa_rows(m_chunk: Any, mv_chunk: Any | None) -> Any:
        cs_i = int(m_chunk.shape[0])
        mn = _af3_ln_fp32(jax, jnp, m_chunk, ln_m_scale, ln_m_offset, eps=eps)
        v = _af3_mxu_linear(jnp, mn, v_w, None, dot_dt)
        g = jax.nn.sigmoid(_af3_mxu_linear(jnp, mn, g_w, g_b, dot_dt))
        if mv_chunk is not None:
            v = jnp.where(mv_chunk, v, 0.0)
            g = jnp.where(mv_chunk, g, 0.0)
        v_4d = v.reshape((cs_i, l_dim, eff_h, eff_d))
        g_4d = g.reshape((cs_i, l_dim, eff_h, eff_d))
        ctx = jnp.einsum(
            "hij,sjhd->sihd",
            attn_dot,
            v_4d.astype(dot_dt),
            preferred_element_type=jnp.float32,
        ) * g_4d
        if row_valid_4d is not None:
            ctx = jnp.where(row_valid_4d, ctx, 0.0)
        delta = _af3_mxu_linear(jnp, ctx.reshape((cs_i, l_dim, hd)), o_w, o_b, dot_dt)
        if mv_chunk is not None and row_valid_3d is not None:
            delta = jnp.where(mv_chunk & row_valid_3d, delta, 0.0)
        elif mv_chunk is not None:
            delta = jnp.where(mv_chunk, delta, 0.0)
        elif row_valid_3d is not None:
            delta = jnp.where(row_valid_3d, delta, 0.0)
        return delta

    eff_chunk = int(chunk_size) if (chunk_size is not None and int(chunk_size) > 0) else 0
    if eff_chunk > 0 and n_msa > eff_chunk:
        n_chunks = (n_msa + eff_chunk - 1) // eff_chunk
        pad_s = n_chunks * eff_chunk - n_msa
        if pad_s > 0:
            m_pad = jnp.pad(m_safe, ((0, pad_s), (0, 0), (0, 0)))
            mv_base = (
                m_valid_3d
                if m_valid_3d is not None
                else jnp.ones((n_msa, l_dim, 1), dtype=jnp.bool_)
            )
            mv_pad = jnp.pad(mv_base, ((0, pad_s), (0, 0), (0, 0)), constant_values=False)
        else:
            m_pad = m_safe
            mv_pad = m_valid_3d
        m_chunks = m_pad.reshape((n_chunks, eff_chunk, l_dim, c_m))
        if mv_pad is not None:
            mv_chunks = mv_pad.reshape((n_chunks, eff_chunk, l_dim, 1))

            def _scan_step(_: Any, item: tuple[Any, Any]) -> tuple[None, Any]:
                mc, mvc = item
                return None, _pwa_rows(mc, mvc)

            _, d_chunks = jax.lax.scan(_scan_step, None, (m_chunks, mv_chunks))
        else:
            def _scan_step_nomask(_: Any, mc: Any) -> tuple[None, Any]:
                return None, _pwa_rows(mc, None)

            _, d_chunks = jax.lax.scan(_scan_step_nomask, None, m_chunks)
        delta_all = d_chunks.reshape((n_chunks * eff_chunk, l_dim, c_m))[:n_msa]
    else:
        delta_all = _pwa_rows(m_safe, m_valid_3d)

    if residual_add:
        return (m_safe.astype(jnp.float32) + delta_all).astype(m.dtype)
    return delta_all.astype(m.dtype)


def af3_msa_transition_bf16(
    m: Any,
    ln_scale: Any,
    w_a: Any,
    w_b: Any,
    w_out: Any,
    *,
    ln_offset: Any | None = None,
    msa_mask: Any | None = None,
    seq_mask: Any | None = None,
    residual_add: bool = True,
    eps: float = 1e-5,
) -> Any:
    """AF3 ``MSATransition`` SwiGLU on ``[S, L, C_m]`` with FP32 LN & BF16 MXU dots.

    Expects ``w_a [C_m, H]``, ``w_b [C_m, H]``, ``w_out [H, C_m]``. When
    ``msa_mask`` or ``seq_mask`` is supplied, sanitizes masked positions to zero
    before LayerNorm and masks the emitted delta so NaN padded MSA rows cannot
    poison forward activations or backward gradients.
    """
    import jax.numpy as jnp  # noqa: PLC0415

    if msa_mask is not None or seq_mask is not None:
        n_msa, l_dim = int(m.shape[0]), int(m.shape[1])
        m_valid = jnp.ones((n_msa, l_dim), dtype=jnp.bool_)
        if msa_mask is not None:
            m_valid = m_valid & (msa_mask > 0)
        if seq_mask is not None:
            m_valid = m_valid & (seq_mask[None, :] > 0)
        m_valid_3d = m_valid[:, :, None]
        m_safe = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
        delta = af3_single_transition_bf16(
            m_safe, ln_scale, w_a, w_b, w_out,
            ln_offset=ln_offset, residual_add=False, eps=eps,
        )
        delta = jnp.where(m_valid_3d, delta, jnp.zeros((), dtype=delta.dtype))
        if residual_add:
            return (m_safe.astype(jnp.float32) + delta.astype(jnp.float32)).astype(m.dtype)
        return delta.astype(m.dtype)
    return af3_single_transition_bf16(
        m, ln_scale, w_a, w_b, w_out,
        ln_offset=ln_offset, residual_add=residual_add, eps=eps,
    )


def _af3_msa_block_step(
    jax: Any,
    jnp: Any,
    pf_ops: Any,
    tpu_backend: Any,
    _pallas_tpu: Any,
    _pallas_transition_tpu: Any,
    _pallas_trimul_mosaic: Any,
    m: Any,
    z: Any,
    bw: Mapping[str, Any],
    eff_cfg: Mapping[str, Any],
    eff_sm: Any | None,
    eff_pm: Any | None,
    eff_2d: Any | None,
    mm_eff: Any | None,
    sw_eff: Any | None,
    *,
    c_z: int,
    l_dim: int,
    is_v6e: bool,
    skip_tm: bool,
    skip_ta: bool,
    is_swiglu: bool,
    opm_after_pwa: bool,
    update_m: bool,
    pwa_chunk_size: int | None = None,
    opm_impl: str = "pallas",
    opm_s_chunk: int | None = None,
    msa_use_pallas: bool | None = None,
    mask_all_valid: bool | None = None,
    mask_semantics_ok_start: bool | None = None,
    mask_semantics_ok_end: bool | None = None,
    use_pallas: bool = True,
    use_zero_transpose_end: bool | None = None,
    interpret: bool | None = None,
) -> tuple[Any, Any]:
    op_flags = int(eff_cfg["op_flags"])
    nk = int(eff_cfg["norm_kind"])
    eps = float(eff_cfg["ln_eps_f32"])
    opm_eps = float(eff_cfg.get("opm_eps", 1e-3))
    mask_bias = float(eff_cfg.get("attn_mask_bias", -1e9))
    has_offset = bool(eff_cfg["norm_has_offset"])
    bias_after_mean = bool(op_flags & pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN)
    has_lr_bias = bool(op_flags & pf_ops.AFM_PF_OP_OPM_HAS_LR_BIAS)
    has_out_bias = bool(op_flags & pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS)
    eff_msa_fast = bool(use_pallas if msa_use_pallas is None else msa_use_pallas)
    eff_2d_ref = jnp.ones((l_dim, l_dim), dtype=jnp.uint8) if eff_2d is None else eff_2d
    eff_2d_3d = (eff_2d > 0)[:, :, None] if eff_2d is not None else None
    has_m_mask = (mm_eff is not None) or (eff_sm is not None)
    if has_m_mask:
        m_valid = jnp.ones((int(m.shape[0]), l_dim), dtype=jnp.bool_)
        if mm_eff is not None:
            m_valid = m_valid & (mm_eff > 0)
        if eff_sm is not None:
            m_valid = m_valid & (eff_sm[None, :] > 0)
        m_valid_3d: Any | None = m_valid[:, :, None]
    else:
        m_valid_3d = None

    if m_valid_3d is not None:
        m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
    if eff_2d_3d is not None:
        z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))

    def _run_opm(m_cur: Any, z_cur: Any) -> Any:
        if m_valid_3d is not None:
            m_cur = jnp.where(m_valid_3d, m_cur, jnp.zeros((), dtype=m_cur.dtype))
        if eff_2d_3d is not None:
            z_cur = jnp.where(eff_2d_3d, z_cur, jnp.zeros((), dtype=z_cur.dtype))
        ow = bw["msa_opm"]
        if nk == pf_ops.AFM_PF_NORM_LN:
            if opm_impl == "stream":
                return af3_msa_opm_stream_bf16(
                    m_cur,
                    z_cur,
                    ow["ln_scale"],
                    ow["left_w"].T,
                    ow["right_w"].T,
                    ow["out_w"].T,
                    ln_offset=(ow.get("ln_offset") if has_offset else None),
                    left_b=(ow.get("left_b") if has_lr_bias else None),
                    right_b=(ow.get("right_b") if has_lr_bias else None),
                    out_b=(ow.get("out_b") if has_out_bias else None),
                    msa_mask=mm_eff,
                    seq_weights=sw_eff,
                    seq_mask=eff_sm,
                    bias_after_mean=bias_after_mean,
                    residual_add=True,
                    eps=eps,
                    opm_eps=opm_eps,
                    s_chunk=opm_s_chunk,
                )
            if opm_impl == "xla" and eff_msa_fast:
                return af3_msa_opm_xla_bf16(
                    m_cur,
                    z_cur,
                    ow["ln_scale"],
                    ow["left_w"].T,
                    ow["right_w"].T,
                    ow["out_w"].T,
                    ln_offset=(ow.get("ln_offset") if has_offset else None),
                    left_b=(ow.get("left_b") if has_lr_bias else None),
                    right_b=(ow.get("right_b") if has_lr_bias else None),
                    out_b=(ow.get("out_b") if has_out_bias else None),
                    msa_mask=mm_eff,
                    seq_weights=sw_eff,
                    seq_mask=eff_sm,
                    bias_after_mean=bias_after_mean,
                    residual_add=True,
                    eps=eps,
                    opm_eps=opm_eps,
                )
            if use_pallas and opm_impl == "pallas":
                return af3_msa_opm_bf16(
                    m_cur,
                    z_cur,
                    ow["ln_scale"],
                    ow["left_w"].T,
                    ow["right_w"].T,
                    ow["out_w"].T,
                    ln_offset=(ow.get("ln_offset") if has_offset else None),
                    left_b=(ow.get("left_b") if has_lr_bias else None),
                    right_b=(ow.get("right_b") if has_lr_bias else None),
                    out_b=(ow.get("out_b") if has_out_bias else None),
                    msa_mask=mm_eff,
                    seq_weights=sw_eff,
                    seq_mask=eff_sm,
                    bias_after_mean=bias_after_mean,
                    residual_add=True,
                    eps=eps,
                    opm_eps=opm_eps,
                    interpret=interpret,
                )
        delta = pf_ops._opm_jax(jnp, m_cur, mm_eff, sw_eff, ow, eff_cfg, seq_mask=eff_sm)
        out = (z_cur.astype(jnp.float32) + delta).astype(z_cur.dtype)
        return jnp.where(eff_2d_3d, out, jnp.zeros((), dtype=out.dtype)) if eff_2d_3d is not None else out

    def _run_m_update(m_cur: Any, z_cur: Any) -> Any:
        if m_valid_3d is not None:
            m_cur = jnp.where(m_valid_3d, m_cur, jnp.zeros((), dtype=m_cur.dtype))
        if eff_2d_3d is not None:
            z_cur = jnp.where(eff_2d_3d, z_cur, jnp.zeros((), dtype=z_cur.dtype))
        pw = bw["msa_pwa"]
        tw = bw["msa_trans"]
        if eff_msa_fast and nk == pf_ops.AFM_PF_NORM_LN:
            m_cur = af3_msa_pair_weighted_averaging_bf16(
                m_cur,
                z_cur,
                pw["ln_m_scale"],
                pw["ln_z_scale"],
                pw["z_proj_w"].T,
                pw["v_w"].T,
                pw["g_w"].T,
                pw["o_w"].T,
                ln_m_offset=(pw.get("ln_m_offset") if has_offset else None),
                ln_z_offset=(pw.get("ln_z_offset") if has_offset else None),
                g_b=pw.get("g_b"),
                o_b=pw.get("o_b"),
                seq_mask=eff_sm,
                pair_mask=eff_pm,
                msa_mask=mm_eff,
                h_m=int(eff_cfg["H_m"]),
                d_m=int(eff_cfg["D_m"]),
                residual_add=True,
                eps=eps,
                mask_bias=mask_bias,
                chunk_size=pwa_chunk_size,
            )
            if is_swiglu:
                m_cur = af3_msa_transition_bf16(
                    m_cur,
                    tw["ln_scale"],
                    tw["w_a"].T,
                    tw["w_b"].T,
                    tw["w_out"].T,
                    ln_offset=(tw.get("ln_offset") if has_offset else None),
                    msa_mask=mm_eff,
                    seq_mask=eff_sm,
                    residual_add=True,
                    eps=eps,
                )
            else:
                if m_valid_3d is not None:
                    m_cur = jnp.where(m_valid_3d, m_cur, jnp.zeros((), dtype=m_cur.dtype))
                m_tr = pf_ops._transition_jax(jax, jnp, m_cur, tw, eff_cfg)
                m_cur = m_cur + (jnp.where(m_valid_3d, m_tr, 0.0) if m_valid_3d is not None else m_tr)
            return jnp.where(m_valid_3d, m_cur, jnp.zeros((), dtype=m_cur.dtype)) if m_valid_3d is not None else m_cur
        m_cur = m_cur + pf_ops._msa_pwa_jax(
            jax, jnp, m_cur, z_cur, eff_sm, pw, eff_cfg, pair_mask=eff_pm, msa_mask=mm_eff
        )
        if m_valid_3d is not None:
            m_cur = jnp.where(m_valid_3d, m_cur, jnp.zeros((), dtype=m_cur.dtype))
        m_tr = pf_ops._transition_jax(jax, jnp, m_cur, tw, eff_cfg)
        m_cur = m_cur + (jnp.where(m_valid_3d, m_tr, 0.0) if m_valid_3d is not None else m_tr)
        return m_cur

    if opm_after_pwa:
        if update_m:
            m = _run_m_update(m, z)
        z = _run_opm(m, z)
    else:
        z = _run_opm(m, z)
        if update_m:
            m = _run_m_update(m, z)

    if eff_2d_3d is not None:
        z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))

    if use_pallas:
        if not skip_tm:
            z, _ = tpu_backend._af3_dispatch_trimul_block(
                jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d_ref, bw["tm_out"], eff_cfg,
                outgoing=True, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
            )
            z, _ = tpu_backend._af3_dispatch_trimul_block(
                jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d_ref, bw["tm_in"], eff_cfg,
                outgoing=False, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
            )
        if not skip_ta:
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z, _ = tpu_backend._af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_start"], eff_cfg,
                ending=False, c_z=c_z, l_dim=l_dim,
                mask_all_valid=mask_all_valid,
                mask_semantics_ok=mask_semantics_ok_start,
            )
            z, _ = tpu_backend._af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_end"], eff_cfg,
                ending=True, c_z=c_z, l_dim=l_dim,
                mask_all_valid=mask_all_valid,
                mask_semantics_ok=mask_semantics_ok_end,
                use_zero_transpose_end=use_zero_transpose_end,
                interpret=interpret,
            )
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        z, _ = tpu_backend._af3_dispatch_pair_transition(
            jnp, jax, pf_ops, _pallas_transition_tpu, z, bw["pair_trans"], eff_cfg, l_dim=l_dim,
        )
    else:
        if not skip_tm:
            z = (z.astype(jnp.float32) + pf_ops._trimul_jax(jax, jnp, z, eff_2d_ref, bw["tm_out"], eff_cfg, outgoing=True)).astype(z.dtype)
            z = (z.astype(jnp.float32) + pf_ops._trimul_jax(jax, jnp, z, eff_2d_ref, bw["tm_in"], eff_cfg, outgoing=False)).astype(z.dtype)
        if not skip_ta:
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, eff_2d_ref, bw["ta_start"], eff_cfg, ending=False)).astype(z.dtype)
            z = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, eff_2d_ref, bw["ta_end"], eff_cfg, ending=True)).astype(z.dtype)
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        z = (z.astype(jnp.float32) + pf_ops._transition_jax(jax, jnp, z, bw["pair_trans"], eff_cfg)).astype(z.dtype)
    if eff_2d_3d is not None:
        z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
    if m_valid_3d is not None:
        m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
    return m, z


def af3_msa_module_block_tpu(
    m: Any,
    z: Any,
    block_weights: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    seq_mask: Any | None = None,
    msa_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_weights: Any | None = None,
    opm_after_pwa: bool | None = None,
    update_m: bool = True,
    pwa_chunk_size: int | None = None,
    msa_fwd_mode: str | None = None,
    opm_s_chunk: int | None = None,
    use_zero_transpose_end: bool | None = None,
    chip_version: str | None = None,
    use_pallas: bool = True,
    interpret: bool | None = None,
    mask_all_valid: bool | None = None,
) -> tuple[Any, Any]:
    """Run one AF3 / Boltz-2 ``MSAModule`` block on Cloud TPU."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415
    from ariax_formers.tpu import (  # noqa: PLC0415
        _pallas_tpu,
        _pallas_transition_tpu,
        _pallas_trimul_mosaic,
        backend as tpu_backend,
    )

    if m.ndim != 3 or z.ndim != 3 or int(z.shape[0]) != int(z.shape[1]):
        raise ValueError(f"Expected m [S, L, C_m] and square z [L, L, C_z], got {m.shape}, {z.shape}")
    n_msa = int(m.shape[0])
    l_dim, c_z = int(z.shape[0]), int(z.shape[2])
    eff_cfg = dict(cfg)
    op_flags = int(eff_cfg["op_flags"])
    if seq_mask is not None or pair_mask is not None:
        op_flags &= ~pf_ops.AFM_PF_OP_MASK_ALL_VALID
        eff_cfg["op_flags"] = op_flags
    eff_opm_after_pwa = (
        bool(op_flags & pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA)
        if opm_after_pwa is None
        else bool(opm_after_pwa)
    )
    _, hw_mxu, hw_chip_raw = _pallas_tpu._get_tpu_hw()
    eff_chip = chip_version if chip_version is not None else hw_chip_raw
    is_v6e = _tpu_tuning.is_v6e_or_newer(chip_version=eff_chip, mxu_column_size=hw_mxu)
    mask_bias = float(eff_cfg.get("attn_mask_bias", -1e9))
    (
        eff_sm, eff_pm, _, eff_2d_opt, eff_mask_all_valid, ok_start, ok_end
    ) = _resolve_triattn_scan_mask_flags(
        jax, jnp, tpu_backend, pf_ops, op_flags, l_dim, seq_mask, pair_mask, mask_bias, mask_all_valid
    )
    mm_eff = None if msa_mask is None else jnp.asarray(msa_mask, dtype=jnp.uint8)
    sw_eff = None if seq_weights is None else jnp.asarray(seq_weights, dtype=jnp.float32)
    plan = select_af3_msa_fwd_plan(
        n_msa,
        l_dim,
        mode=msa_fwd_mode,
        is_inference=False,
        for_backward=False,
        use_pallas=use_pallas,
        pwa_chunk_size=pwa_chunk_size,
        opm_s_chunk=opm_s_chunk,
    )

    m_out, z_out = _af3_msa_block_step(
        jax, jnp, pf_ops, tpu_backend, _pallas_tpu, _pallas_transition_tpu, _pallas_trimul_mosaic,
        m.astype(jnp.float32), z, block_weights, eff_cfg,
        eff_sm, eff_pm, eff_2d_opt, mm_eff, sw_eff,
        c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
        skip_tm=bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIMUL),
        skip_ta=bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIATTN),
        is_swiglu=bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU),
        opm_after_pwa=eff_opm_after_pwa,
        update_m=bool(update_m),
        pwa_chunk_size=plan["pwa_chunk_size"],
        opm_impl=plan["opm_impl"],
        opm_s_chunk=plan["opm_s_chunk"],
        msa_use_pallas=plan["msa_use_pallas"],
        mask_all_valid=eff_mask_all_valid,
        mask_semantics_ok_start=ok_start,
        mask_semantics_ok_end=ok_end,
        use_pallas=plan["pair_use_pallas"],
        use_zero_transpose_end=use_zero_transpose_end,
        interpret=interpret,
    )
    return m_out.astype(m.dtype), z_out.astype(z.dtype)


def af3_msa_module_scan_tpu(
    m_in: Any,
    z_in: Any,
    stacked_weights: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    seq_mask: Any | None = None,
    msa_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_weights: Any | None = None,
    opm_after_pwa: bool | None = None,
    skip_last_m: bool | None = None,
    pwa_chunk_size: int | None = None,
    msa_fwd_mode: str | None = None,
    opm_s_chunk: int | None = None,
    remat_policy: str | Callable[..., bool] = "auto",
    is_inference: bool = False,
    use_zero_transpose_end: bool | None = None,
    chip_version: str | None = None,
    effective_hbm_gib: float | None = None,
    prevent_cse: bool = True,
    use_pallas: bool = True,
    interpret: bool | None = None,
    unroll: int = 1,
    mask_all_valid: bool | None = None,
) -> tuple[Any, Any]:
    """Run an N-block (e.g. 4-block) AF3 / Boltz-2 ``MSAModule`` via ``jax.lax.scan``.

    Composes ``af3_msa_opm_bf16`` (or fast BF16-MXU XLA / streaming S-chunked OPM),
    ``af3_msa_pair_weighted_averaging_bf16`` (unchunked whenever ``S * L <= 131_072``),
    ``af3_msa_transition_bf16``, and the full Pallas Pair Stack
    (``pallas_trimul_3stage`` out/in + ``pallas_triattn_fused_v2`` start +
    zero-transpose ``pallas_af3_triattn_end_bf16`` end +
    ``pallas_pair_swiglu_bf16``). Supports ``AFM_TPU_MSA_FWD=auto|xla|pallas|stream``
    with a ``jax.custom_vjp`` forward-inference split that keeps the proven
    ``-55%`` HBM ``F+B`` Pallas VJP path intact while routing ``L >= 512, S >= 32``
    forward-only inference through fast BF16-MXU XLA OPM + unchunked PWA + Pallas Pair.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415
    from ariax_formers.tpu import (  # noqa: PLC0415
        _pallas_tpu,
        _pallas_transition_tpu,
        _pallas_trimul_mosaic,
        _tpu_remat,
        backend as tpu_backend,
    )

    if m_in.ndim != 3 or z_in.ndim != 3 or int(z_in.shape[0]) != int(z_in.shape[1]):
        raise ValueError(f"Expected m_in [S, L, C_m] and square z_in [L, L, C_z], got {m_in.shape}, {z_in.shape}")
    n_msa = int(m_in.shape[0])
    l_dim, c_z = int(z_in.shape[0]), int(z_in.shape[2])
    num_blocks = int(jax.tree_util.tree_leaves(stacked_weights)[0].shape[0])

    eff_cfg = dict(cfg)
    op_flags = int(eff_cfg["op_flags"])
    if seq_mask is not None or pair_mask is not None:
        op_flags &= ~pf_ops.AFM_PF_OP_MASK_ALL_VALID
        eff_cfg["op_flags"] = op_flags
    skip_tm = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIATTN)
    is_swiglu = bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    eff_opm_after_pwa = (
        bool(op_flags & pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA)
        if opm_after_pwa is None
        else bool(opm_after_pwa)
    )
    eff_skip_last_m = (
        bool(op_flags & pf_ops.AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE)
        if skip_last_m is None
        else bool(skip_last_m)
    )

    _, hw_mxu, hw_chip_raw = _pallas_tpu._get_tpu_hw()
    eff_chip = chip_version if chip_version is not None else hw_chip_raw
    is_v6e = _tpu_tuning.is_v6e_or_newer(chip_version=eff_chip, mxu_column_size=hw_mxu)
    mask_bias = float(eff_cfg.get("attn_mask_bias", -1e9))

    (
        eff_sm, eff_pm, _, eff_2d_opt, eff_mask_all_valid, step_mask_ok_start, step_mask_ok_end
    ) = _resolve_triattn_scan_mask_flags(
        jax, jnp, tpu_backend, pf_ops, op_flags, l_dim, seq_mask, pair_mask, mask_bias, mask_all_valid
    )
    mm_eff = None if msa_mask is None else jnp.asarray(msa_mask, dtype=jnp.uint8)
    sw_eff = None if seq_weights is None else jnp.asarray(seq_weights, dtype=jnp.float32)

    fwd_plan = select_af3_msa_fwd_plan(
        n_msa,
        l_dim,
        mode=msa_fwd_mode,
        is_inference=is_inference,
        for_backward=False,
        use_pallas=use_pallas,
        pwa_chunk_size=pwa_chunk_size,
        opm_s_chunk=opm_s_chunk,
    )
    bwd_plan = select_af3_msa_fwd_plan(
        n_msa,
        l_dim,
        mode=msa_fwd_mode,
        is_inference=is_inference,
        for_backward=True,
        use_pallas=use_pallas,
        pwa_chunk_size=pwa_chunk_size,
        opm_s_chunk=opm_s_chunk,
    )

    def _wrap_maker(raw_fn: Callable[..., Any]) -> Callable[[str | Callable[..., bool]], Callable[..., Any]]:
        def _wrap(pol_obj: str | Callable[..., bool]) -> Callable[..., Any]:
            if callable(pol_obj):
                return jax.checkpoint(raw_fn, policy=pol_obj, prevent_cse=prevent_cse)
            pol_s = str(pol_obj).strip().lower()
            if pol_s == "none":
                return raw_fn
            pred = _tpu_remat._SINGLE_BLOCK_POLICIES.get(pol_s)
            if pred is not None:
                return jax.checkpoint(raw_fn, policy=pred, prevent_cse=prevent_cse)
            return jax.checkpoint(raw_fn, prevent_cse=prevent_cse)

        return _wrap

    if callable(remat_policy):
        eff_policy: str | Callable[..., bool] = remat_policy
        bwd_eff_policy: str | Callable[..., bool] = remat_policy
    else:
        eff_policy = resolve_af3_pairformer_remat_policy(
            l_dim,
            num_blocks=num_blocks,
            c_z=c_z,
            h_tri=int(eff_cfg.get("H_tri", 4) or 4),
            chip_version=eff_chip,
            effective_hbm_gib=effective_hbm_gib,
            policy=str(remat_policy),
            is_inference=is_inference,
        )
        bwd_eff_policy = (
            resolve_af3_pairformer_remat_policy(
                l_dim,
                num_blocks=num_blocks,
                c_z=c_z,
                h_tri=int(eff_cfg.get("H_tri", 4) or 4),
                chip_version=eff_chip,
                effective_hbm_gib=effective_hbm_gib,
                policy=str(remat_policy),
                is_inference=False,
            )
            if is_inference
            else eff_policy
        )

    def _run_with_plan(
        m_start: Any,
        z_start: Any,
        w_tree: Mapping[str, Any],
        sm_a: Any | None,
        pm_a: Any | None,
        e2d_a: Any | None,
        mm_a: Any | None,
        sw_a: Any | None,
        plan: Mapping[str, Any],
        pol: str | Callable[..., bool],
    ) -> tuple[Any, Any]:
        def _make_step(update_m_flag: bool) -> Callable[..., Any]:
            def _raw_block(carry_cur: tuple[Any, Any], bw: Mapping[str, Any]) -> tuple[tuple[Any, Any], None]:
                m_cur, z_cur = carry_cur
                m_nxt, z_nxt = _af3_msa_block_step(
                    jax, jnp, pf_ops, tpu_backend, _pallas_tpu, _pallas_transition_tpu, _pallas_trimul_mosaic,
                    m_cur, z_cur, bw, eff_cfg,
                    sm_a, pm_a, e2d_a, mm_a, sw_a,
                    c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
                    skip_tm=skip_tm, skip_ta=skip_ta, is_swiglu=is_swiglu,
                    opm_after_pwa=eff_opm_after_pwa,
                    update_m=update_m_flag,
                    pwa_chunk_size=plan["pwa_chunk_size"],
                    opm_impl=plan["opm_impl"],
                    opm_s_chunk=plan["opm_s_chunk"],
                    msa_use_pallas=plan["msa_use_pallas"],
                    mask_all_valid=eff_mask_all_valid,
                    mask_semantics_ok_start=step_mask_ok_start,
                    mask_semantics_ok_end=step_mask_ok_end,
                    use_pallas=plan["pair_use_pallas"],
                    use_zero_transpose_end=use_zero_transpose_end,
                    interpret=interpret,
                )
                return (m_nxt, z_nxt), None

            return _raw_block

        carry = (m_start, z_start)
        scan_wrap = _wrap_maker(_make_step(True))
        if eff_skip_last_m and num_blocks >= 1:
            if num_blocks > 1:
                head_w = jax.tree_util.tree_map(lambda x: x[: num_blocks - 1], w_tree)
                carry = _run_stride2_scan(jax, scan_wrap, carry, head_w, num_blocks - 1, pol, unroll=unroll)
            tail_w = jax.tree_util.tree_map(lambda x: x[-1], w_tree)
            tail_pol = (
                "block"
                if pol in ("save_tri_stride2_msa", "save_pallas_stride2", "save_tri_s3_stride2_msa")
                else pol
            )
            carry, _ = _wrap_maker(_make_step(False))(tail_pol)(carry, tail_w)
        else:
            carry = _run_stride2_scan(jax, scan_wrap, carry, w_tree, num_blocks, pol, unroll=unroll)
        return carry

    m_init = m_in.astype(jnp.float32)
    plans_differ = (
        fwd_plan["opm_impl"] != bwd_plan["opm_impl"]
        or fwd_plan["pair_use_pallas"] != bwd_plan["pair_use_pallas"]
        or fwd_plan["msa_use_pallas"] != bwd_plan["msa_use_pallas"]
        or fwd_plan["pwa_chunk_size"] != bwd_plan["pwa_chunk_size"]
    )
    if not plans_differ:
        m_out, z_out = _run_with_plan(
            m_init, z_in, stacked_weights, eff_sm, eff_pm, eff_2d_opt, mm_eff, sw_eff,
            fwd_plan, eff_policy,
        )
        return m_out.astype(m_in.dtype), z_out.astype(z_in.dtype)

    # Forward-inference / differentiated F+B custom_vjp split: forward-only calls
    # execute fwd_plan (fast BF16-MXU XLA OPM + unchunked PWA + Pallas Pair),
    # while active VJP calls execute bwd_plan (proven -55% HBM Pallas VJP path).
    w_leaves_in, w_treedef = jax.tree_util.tree_flatten(stacked_weights)
    n_w = len(w_leaves_in)
    has_sm = eff_sm is not None
    has_pm = eff_pm is not None
    has_e2d = eff_2d_opt is not None
    has_mm = mm_eff is not None
    has_sw = sw_eff is not None
    sm_arg = eff_sm if has_sm else jnp.zeros((), dtype=jnp.uint8)
    pm_arg = eff_pm if has_pm else jnp.zeros((), dtype=jnp.uint8)
    e2d_arg = eff_2d_opt if has_e2d else jnp.zeros((), dtype=jnp.uint8)
    mm_arg = mm_eff if has_mm else jnp.zeros((), dtype=jnp.uint8)
    sw_arg = sw_eff if has_sw else jnp.zeros((), dtype=jnp.float32)

    @jax.custom_vjp
    def _msa_split(m_a: Any, z_a: Any, sm_a: Any, pm_a: Any, e2d_a: Any, mm_a: Any, sw_a: Any, *w_flat: Any) -> tuple[Any, Any]:
        w_tree = jax.tree_util.tree_unflatten(w_treedef, w_flat)
        return _run_with_plan(
            m_a, z_a, w_tree,
            sm_a if has_sm else None,
            pm_a if has_pm else None,
            e2d_a if has_e2d else None,
            mm_a if has_mm else None,
            sw_a if has_sw else None,
            fwd_plan,
            eff_policy,
        )

    def _msa_split_fwd(m_p: Any, z_p: Any, sm_p: Any, pm_p: Any, e2d_p: Any, mm_p: Any, sw_p: Any, *w_flat_p: Any) -> tuple[Any, Any]:
        all_p = (m_p, z_p, sm_p, pm_p, e2d_p, mm_p, sw_p, *w_flat_p)
        vals = tuple(p.value for p in all_p)
        pert = tuple(bool(p.perturbed) for p in all_p)
        opt_diff = (True, True, False, False, False, False, has_sw, *([True] * n_w))
        active_idxs = tuple(i for i in range(len(all_p)) if pert[i] and opt_diff[i])

        def _eval_subset(*sub_vals: Any) -> tuple[Any, Any]:
            full = list(vals)
            for pos, slot in enumerate(active_idxs):
                full[slot] = sub_vals[pos]
            w_tree = jax.tree_util.tree_unflatten(w_treedef, full[7:])
            return _run_with_plan(
                full[0], full[1], w_tree,
                full[2] if has_sm else None,
                full[3] if has_pm else None,
                full[4] if has_e2d else None,
                full[5] if has_mm else None,
                full[6] if has_sw else None,
                bwd_plan,
                bwd_eff_policy,
            )

        if not active_idxs:
            w_tree = jax.tree_util.tree_unflatten(w_treedef, vals[7:])
            out = _run_with_plan(
                vals[0], vals[1], w_tree,
                vals[2] if has_sm else None,
                vals[3] if has_pm else None,
                vals[4] if has_e2d else None,
                vals[5] if has_mm else None,
                vals[6] if has_sw else None,
                fwd_plan,
                eff_policy,
            )
            return out, (vals, pert, active_idxs, None)

        active_vals = tuple(vals[i] for i in active_idxs)
        out, vjp_fn = jax.vjp(_eval_subset, *active_vals)
        return out, (vals, pert, active_idxs, vjp_fn)

    def _msa_split_bwd(res: Any, ct: tuple[Any, Any]) -> tuple[Any, ...]:
        vals, pert, active_idxs, vjp_fn = res
        ct_m, ct_z = ct
        if _is_sym_zero(jax, ct_m) and _is_sym_zero(jax, ct_z):
            return tuple(
                _sym_zero_like(jax, jnp, vals[i]) if pert[i] else None
                for i in range(len(vals))
            )
        out_grads: list[Any] = [None] * len(vals)
        if vjp_fn is not None and active_idxs:
            ct_m_v = jnp.zeros_like(vals[0], dtype=jnp.float32) if _is_sym_zero(jax, ct_m) else ct_m.astype(jnp.float32)
            ct_z_v = jnp.zeros_like(vals[1], dtype=vals[1].dtype) if _is_sym_zero(jax, ct_z) else ct_z.astype(vals[1].dtype)
            sub_grads = vjp_fn((ct_m_v, ct_z_v))
            for slot, g in zip(active_idxs, sub_grads):
                out_grads[slot] = g
        active_set = set(active_idxs)
        for i in range(len(vals)):
            if pert[i] and i not in active_set:
                out_grads[i] = _sym_zero_like(jax, jnp, vals[i])
        return tuple(out_grads)

    _msa_split.defvjp(_msa_split_fwd, _msa_split_bwd, symbolic_zeros=True)
    m_out, z_out = _msa_split(m_init, z_in, sm_arg, pm_arg, e2d_arg, mm_arg, sw_arg, *w_leaves_in)
    return m_out.astype(m_in.dtype), z_out.astype(z_in.dtype)


# ---------------------------------------------------------------------------
# Full 24-block AF3 DiffusionTransformer (AdaLN + APB + AdaLN-SwiGLU)
# ---------------------------------------------------------------------------


def _af3_adaln_bf16(
    jax: Any,
    jnp: Any,
    a: Any,
    s_cond: Any,
    w: Mapping[str, Any],
    dot_dt: Any,
    *,
    eps: float = 1e-5,
) -> Any:
    a_norm = _af3_ln_fp32(jax, jnp, a, None, None, eps=eps)
    s_norm = _af3_ln_fp32(jax, jnp, s_cond, w["adaln_s_ln_scale"], None, eps=eps)
    gamma = jax.nn.sigmoid(
        _af3_mxu_linear(jnp, s_norm, w["adaln_gamma_w"].T, w.get("adaln_gamma_b"), dot_dt)
    )
    beta = _af3_mxu_linear(jnp, s_norm, w["adaln_beta_w"].T, None, dot_dt)
    return gamma * a_norm + beta


def _af3_precompute_adaln_and_og(
    jax: Any,
    jnp: Any,
    s_cond: Any,
    w: Mapping[str, Any],
    dot_dt: Any,
    *,
    eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Compute invariant AdaLN ``(gamma, beta)`` and output gate ``og`` once across ``B``."""
    s_norm = _af3_ln_fp32(jax, jnp, s_cond, w["adaln_s_ln_scale"], None, eps=eps)
    gamma = jax.nn.sigmoid(
        _af3_mxu_linear(jnp, s_norm, w["adaln_gamma_w"].T, w.get("adaln_gamma_b"), dot_dt)
    )
    beta = _af3_mxu_linear(jnp, s_norm, w["adaln_beta_w"].T, None, dot_dt)
    og = jax.nn.sigmoid(_af3_mxu_linear(jnp, s_cond, w["og_w"].T, w.get("og_b"), dot_dt))
    return gamma, beta, og


def _af3_diffusion_sample_apply(
    jax: Any,
    jnp: Any,
    a_b: Any,
    *,
    apb_gamma: Any,
    apb_beta: Any,
    apb_og: Any,
    tr_gamma: Any,
    tr_beta: Any,
    tr_og: Any,
    bias: Any,
    apb_w: Mapping[str, Any],
    tr_w: Mapping[str, Any],
    attn_valid: Any | None,
    sm_3d: Any | None,
    dot_dt: Any,
    h_s: int,
    d_s: int,
    eps: float,
    mask_bias: float,
    has_q_bias: bool,
    has_go_bias: bool,
    is_swiglu: bool,
) -> Any:
    """Apply one diffusion block sharing precomputed ``(gamma, beta, og, bias)``."""
    b_sz, l_dim = int(a_b.shape[0]), int(a_b.shape[1])
    h = apb_gamma * _af3_ln_fp32(jax, jnp, a_b, None, None, eps=eps) + apb_beta

    q = _af3_mxu_linear(jnp, h, apb_w["q_w"].T, apb_w.get("q_b") if has_q_bias else None, dot_dt).reshape((b_sz, l_dim, h_s, d_s))
    k = _af3_mxu_linear(jnp, h, apb_w["k_w"].T, None, dot_dt).reshape((b_sz, l_dim, h_s, d_s))
    v = _af3_mxu_linear(jnp, h, apb_w["v_w"].T, None, dot_dt).reshape((b_sz, l_dim, h_s, d_s))
    g = jax.nn.sigmoid(
        _af3_mxu_linear(jnp, h, apb_w["g_w"].T, apb_w.get("g_b") if has_go_bias else None, dot_dt)
    ).reshape((b_sz, l_dim, h_s, d_s))
    if sm_3d is not None:
        sm_4d = sm_3d[:, :, :, None]
        q = jnp.where(sm_4d, q, 0.0)
        k = jnp.where(sm_4d, k, 0.0)
        v = jnp.where(sm_4d, v, 0.0)
        g = jnp.where(sm_4d, g, 0.0)

    scale = 1.0 / math.sqrt(float(d_s))
    logits = (
        jnp.einsum(
            "bihd,bjhd->bhij",
            q.astype(dot_dt),
            k.astype(dot_dt),
            preferred_element_type=jnp.float32,
        )
        * scale
    )
    logits = logits + bias[None, :, :, :]
    if attn_valid is not None:
        attn, row_valid = _safe_masked_softmax(jax, jnp, logits, attn_valid, mask_bias)
        row_valid_q = row_valid[0, 0, :, 0]
        row_valid_3d: Any | None = row_valid_q[None, :, None]
        row_valid_4d: Any | None = row_valid_q[None, :, None, None]
    else:
        attn = jax.nn.softmax(logits, axis=-1)
        row_valid_3d = None
        row_valid_4d = None

    ctx = (
        jnp.einsum(
            "bhij,bjhd->bihd",
            attn.astype(dot_dt),
            v.astype(dot_dt),
            preferred_element_type=jnp.float32,
        )
        * g
    )
    if row_valid_4d is not None:
        ctx = jnp.where(row_valid_4d, ctx, 0.0)
    apb_out = _af3_mxu_linear(
        jnp,
        ctx.reshape((b_sz, l_dim, h_s * d_s)),
        apb_w["o_w"].T,
        apb_w.get("o_b") if has_go_bias else None,
        dot_dt,
    )
    apb_delta = apb_out * apb_og
    if row_valid_3d is not None:
        apb_delta = jnp.where(row_valid_3d, apb_delta, 0.0)
    elif sm_3d is not None:
        apb_delta = jnp.where(sm_3d, apb_delta, 0.0)
    a_b = a_b + apb_delta

    a_safe_tr = jnp.where(sm_3d, a_b, jnp.zeros((), dtype=a_b.dtype)) if sm_3d is not None else a_b
    h_tr = tr_gamma * _af3_ln_fp32(jax, jnp, a_safe_tr, None, None, eps=eps) + tr_beta
    if is_swiglu:
        ta = _af3_mxu_linear(jnp, h_tr, tr_w["w_a"].T, None, dot_dt)
        tb = _af3_mxu_linear(jnp, h_tr, tr_w["w_b"].T, None, dot_dt)
        mid = (ta * jax.nn.sigmoid(ta)) * tb
        tr_out = _af3_mxu_linear(jnp, mid, tr_w["w_out"].T, None, dot_dt)
    else:
        mid = jax.nn.relu(_af3_mxu_linear(jnp, h_tr, tr_w["w_1"].T, tr_w.get("b_1"), dot_dt))
        tr_out = _af3_mxu_linear(jnp, mid, tr_w["w_2"].T, tr_w.get("b_2"), dot_dt)
    tr_delta = tr_out * tr_og
    if sm_3d is not None:
        tr_delta = jnp.where(sm_3d, tr_delta, 0.0)
    return a_b + tr_delta


def _af3_diffusion_block_step(
    jax: Any,
    jnp: Any,
    pf_ops: Any,
    a: Any,
    s_cond: Any,
    bw: Mapping[str, Any],
    eff_cfg: Mapping[str, Any],
    z_in: Any | None,
    blk_bias: Any | None,
    eff_sm: Any | None,
    eff_pm: Any | None,
    *,
    use_pallas: bool = True,
    attn_valid_pre: Any | None = None,
    sm_3d_pre: Any | None = None,
    shared_bias_pre_sanitized: bool = False,
    shared_z_pre_sanitized: bool = False,
    sample_loop_min_l: int = 512,
) -> Any:
    if not use_pallas:
        a = a + pf_ops._single_apb_jax(
            jax, jnp, a, z_in, blk_bias, eff_sm, eff_pm, bw["single_apb"], eff_cfg, s_cond=s_cond
        )
        a = a + pf_ops._transition_jax(jax, jnp, a, bw["single_trans"], eff_cfg, s_cond=s_cond)
        return a

    from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

    op_flags = int(eff_cfg["op_flags"])
    eps = float(eff_cfg["ln_eps_f32"])
    h_s = int(eff_cfg["H_s"])
    d_s = int(eff_cfg["D_s"])
    mask_bias = float(eff_cfg.get("attn_mask_bias", -1e9))
    has_offset = bool(eff_cfg["norm_has_offset"])
    has_q_bias = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_Q_BIAS)
    has_go_bias = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_GO_BIAS)
    is_swiglu = bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    precomp = blk_bias is not None and bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS)

    dot_dt = jnp.bfloat16 if _pallas_tpu._is_tpu() else jnp.float32
    b_sz, l_dim = int(a.shape[0]), int(a.shape[1])

    if attn_valid_pre is not None:
        attn_valid: Any | None = attn_valid_pre
    elif (eff_sm is not None) or (eff_pm is not None):
        attn_valid = jnp.ones((1, 1, l_dim, l_dim), dtype=jnp.bool_)
        if eff_sm is not None:
            sm_b = eff_sm > 0
            attn_valid = attn_valid & sm_b[None, None, :, None] & sm_b[None, None, None, :]
        if eff_pm is not None:
            attn_valid = attn_valid & (eff_pm[None, None, :, :] > 0)
    else:
        attn_valid = None

    if sm_3d_pre is not None:
        sm_3d: Any | None = sm_3d_pre
    elif eff_sm is not None:
        sm_3d = eff_sm[None, :, None] > 0
    else:
        sm_3d = None

    if sm_3d is not None:
        a = jnp.where(sm_3d, a, jnp.zeros((), dtype=a.dtype))
        sc_safe = jnp.where(sm_3d, s_cond, jnp.zeros((), dtype=s_cond.dtype))
    else:
        sc_safe = s_cond

    apb_w = bw["single_apb"]
    tr_w = bw["single_trans"]
    apb_gamma, apb_beta, apb_og = _af3_precompute_adaln_and_og(jax, jnp, sc_safe, apb_w, dot_dt, eps=eps)
    tr_gamma, tr_beta, tr_og = _af3_precompute_adaln_and_og(jax, jnp, sc_safe, tr_w, dot_dt, eps=eps)

    if precomp:
        if shared_bias_pre_sanitized:
            bias = blk_bias
        else:
            bias = blk_bias.astype(jnp.float32)  # [H_s, L, L]
            if attn_valid is not None:
                bias = jnp.where(attn_valid[0], bias, 0.0)
    else:
        if z_in is None:
            raise ValueError("z_in required when AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS is cleared")
        if shared_z_pre_sanitized or attn_valid is None:
            z_safe = z_in
        else:
            z_safe = jnp.where(attn_valid[0, 0, :, :, None], z_in, jnp.zeros((), dtype=z_in.dtype))
        zn = _af3_ln_fp32(
            jax,
            jnp,
            z_safe,
            apb_w["ln_z_scale"],
            apb_w.get("ln_z_offset") if has_offset else None,
            eps=eps,
        )
        bias = jnp.transpose(_af3_mxu_linear(jnp, zn, apb_w["z_proj_w"].T, None, dot_dt), (2, 0, 1))
        if attn_valid is not None:
            bias = jnp.where(attn_valid[0], bias, 0.0)

    # Share invariant AdaLN (gamma, beta, og) and [H_s, L, L] pair bias across the B
    # sample axis via a fused per-sample scan when s_cond is broadcast and L is large,
    # keeping peak attention logits at [1, H_s, L, L] instead of [B, H_s, L, L].
    sc_is_bcast = int(sc_safe.shape[0]) == 1
    if b_sz > 1 and sc_is_bcast and l_dim >= int(sample_loop_min_l):
        def _sample_step(_: Any, a_one: Any) -> tuple[None, Any]:
            y_one = _af3_diffusion_sample_apply(
                jax, jnp, a_one[None, :, :],
                apb_gamma=apb_gamma, apb_beta=apb_beta, apb_og=apb_og,
                tr_gamma=tr_gamma, tr_beta=tr_beta, tr_og=tr_og,
                bias=bias, apb_w=apb_w, tr_w=tr_w,
                attn_valid=attn_valid, sm_3d=sm_3d, dot_dt=dot_dt,
                h_s=h_s, d_s=d_s, eps=eps, mask_bias=mask_bias,
                has_q_bias=has_q_bias, has_go_bias=has_go_bias, is_swiglu=is_swiglu,
            )
            return None, y_one[0]

        _, a_out = jax.lax.scan(_sample_step, None, a)
        return a_out

    return _af3_diffusion_sample_apply(
        jax, jnp, a,
        apb_gamma=apb_gamma, apb_beta=apb_beta, apb_og=apb_og,
        tr_gamma=tr_gamma, tr_beta=tr_beta, tr_og=tr_og,
        bias=bias, apb_w=apb_w, tr_w=tr_w,
        attn_valid=attn_valid, sm_3d=sm_3d, dot_dt=dot_dt,
        h_s=h_s, d_s=d_s, eps=eps, mask_bias=mask_bias,
        has_q_bias=has_q_bias, has_go_bias=has_go_bias, is_swiglu=is_swiglu,
    )


def af3_diffusion_block_tpu(
    a: Any,
    s_cond: Any,
    block_weights: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    z_in: Any | None = None,
    pair_bias_in: Any | None = None,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    use_pallas: bool = True,
    sample_loop_min_l: int = 512,
) -> Any:
    """Run one AF3 ``DiffusionTransformer`` block (AdaLN + APB + AdaLN-SwiGLU)."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415

    if a.ndim != 3:
        raise ValueError(f"Expected 3D a [B, L, C_s], got {a.shape}")
    sc_b = s_cond[None, :, :] if s_cond.ndim == 2 else s_cond
    if sc_b.ndim != 3 or int(sc_b.shape[0]) not in (1, int(a.shape[0])):
        raise ValueError(f"Expected s_cond [1|B, L, C_s] matching a={a.shape}, got {s_cond.shape}")
    eff_cfg = dict(cfg)
    op_flags = int(eff_cfg["op_flags"])
    eff_sm, eff_pm, _ = pf_ops._resolve_pair_masks_ref(jnp, op_flags, int(a.shape[1]), seq_mask, pair_mask)
    a_init = a.astype(jnp.float32)
    sc_init = sc_b.astype(jnp.float32)
    if eff_sm is not None:
        sm_3d = eff_sm[None, :, None] > 0
        a_init = jnp.where(sm_3d, a_init, 0.0)
        sc_init = jnp.where(sm_3d, sc_init, 0.0)
    else:
        sm_3d = None
    out = _af3_diffusion_block_step(
        jax, jnp, pf_ops,
        a_init, sc_init,
        block_weights, eff_cfg, z_in, pair_bias_in, eff_sm, eff_pm,
        use_pallas=use_pallas,
        sm_3d_pre=sm_3d,
        sample_loop_min_l=sample_loop_min_l,
    )
    return out.astype(a.dtype)


def af3_diffusion_transformer_scan_tpu(
    a_in: Any,
    s_cond: Any,
    stacked_weights: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    z_in: Any | None = None,
    pair_bias_in: Any | None = None,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    remat_policy: str | Callable[..., bool] = "auto",
    is_inference: bool = False,
    prevent_cse: bool = True,
    use_pallas: bool = True,
    unroll: int = 1,
    sample_loop_min_l: int = 512,
) -> Any:
    """Run an N-block (e.g. 24-block) AF3 ``DiffusionTransformer`` via ``jax.lax.scan``.

    Supports ``B`` diffusion samples ``a_in [B, L, C_s]``, conditioning
    ``s_cond`` with shape ``[1, L, C_s]`` (broadcast across all ``B`` samples),
    ``[B, L, C_s]``, or ``[L, C_s]``, and either precomputed pair bias
    (``[H_s, L, L]`` shared or ``[num_blocks, H_s, L, L]`` per-block) or raw
    ``z_in [L, L, C_z]``. Hoists mask sanitization and shares invariant AdaLN +
    pair bias across ``B`` samples inside the fused block loop so ``B=5, L=1024``
    avoids per-sample bias/norm reloads and fits comfortably inside ``v6e-1`` HBM.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415

    if a_in.ndim != 3:
        raise ValueError(f"Expected 3D a_in [B, L, C_s], got {a_in.shape}")
    sc_b = s_cond[None, :, :] if s_cond.ndim == 2 else s_cond
    if sc_b.ndim != 3 or int(sc_b.shape[0]) not in (1, int(a_in.shape[0])):
        raise ValueError(f"Expected s_cond [1|B, L, C_s] matching a_in={a_in.shape}, got {s_cond.shape}")
    b_sz, l_dim = int(a_in.shape[0]), int(a_in.shape[1])
    num_blocks = int(jax.tree_util.tree_leaves(stacked_weights)[0].shape[0])

    eff_cfg = dict(cfg)
    op_flags = int(eff_cfg["op_flags"])
    per_blk_bias = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS)
    precomp = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS)
    if precomp and pair_bias_in is None:
        raise ValueError("pair_bias_in required when AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS is set")
    if not precomp and z_in is None:
        raise ValueError("z_in required when AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS is cleared")
    if per_blk_bias and precomp:
        if pair_bias_in.ndim != 4 or int(pair_bias_in.shape[0]) != num_blocks:
            raise ValueError(
                f"Expected per-block pair_bias_in [{num_blocks}, H_s, L, L], got {pair_bias_in.shape}"
            )
    eff_sm, eff_pm, _ = pf_ops._resolve_pair_masks_ref(jnp, op_flags, l_dim, seq_mask, pair_mask)
    a_init = a_in.astype(jnp.float32)
    sc_f32 = sc_b.astype(jnp.float32)
    if (eff_sm is not None) or (eff_pm is not None):
        attn_valid_pre: Any | None = jnp.ones((1, 1, l_dim, l_dim), dtype=jnp.bool_)
        if eff_sm is not None:
            sm_b = eff_sm > 0
            attn_valid_pre = attn_valid_pre & sm_b[None, None, :, None] & sm_b[None, None, None, :]
        if eff_pm is not None:
            attn_valid_pre = attn_valid_pre & (eff_pm[None, None, :, :] > 0)
    else:
        attn_valid_pre = None

    if eff_sm is not None:
        sm_3d: Any | None = eff_sm[None, :, None] > 0
        a_init = jnp.where(sm_3d, a_init, 0.0)
        sc_f32 = jnp.where(sm_3d, sc_f32, 0.0)
    else:
        sm_3d = None

    if precomp and per_blk_bias:
        xs: Any = (stacked_weights, pair_bias_in)

        def _raw_block(a_cur: Any, item: tuple[Mapping[str, Any], Any]) -> tuple[Any, None]:
            bw, blk_bias = item
            a_nxt = _af3_diffusion_block_step(
                jax, jnp, pf_ops, a_cur, sc_f32, bw, eff_cfg, None, blk_bias, eff_sm, eff_pm,
                use_pallas=use_pallas,
                attn_valid_pre=attn_valid_pre,
                sm_3d_pre=sm_3d,
                sample_loop_min_l=sample_loop_min_l,
            )
            return a_nxt, None
    else:
        if precomp:
            assert pair_bias_in is not None
            shared_bias: Any | None = pair_bias_in.astype(jnp.float32)
            if attn_valid_pre is not None:
                shared_bias = jnp.where(attn_valid_pre[0], shared_bias, 0.0)
            shared_bias_san = True
            shared_z: Any | None = None
            shared_z_san = False
        else:
            assert z_in is not None
            shared_bias = None
            shared_bias_san = False
            shared_z = (
                jnp.where(attn_valid_pre[0, 0, :, :, None], z_in, jnp.zeros((), dtype=z_in.dtype))
                if attn_valid_pre is not None
                else z_in
            )
            shared_z_san = True
        xs = stacked_weights

        def _raw_block(a_cur: Any, bw: Mapping[str, Any]) -> tuple[Any, None]:
            a_nxt = _af3_diffusion_block_step(
                jax, jnp, pf_ops, a_cur, sc_f32, bw, eff_cfg, shared_z, shared_bias, eff_sm, eff_pm,
                use_pallas=use_pallas,
                attn_valid_pre=attn_valid_pre,
                sm_3d_pre=sm_3d,
                shared_bias_pre_sanitized=shared_bias_san,
                shared_z_pre_sanitized=shared_z_san,
                sample_loop_min_l=sample_loop_min_l,
            )
            return a_nxt, None

    if callable(remat_policy):
        step_fn = jax.checkpoint(_raw_block, policy=remat_policy, prevent_cse=prevent_cse)
    else:
        pol_s = str(remat_policy or "auto").strip().lower()
        if pol_s == "auto":
            pol_s = "none" if (is_inference or (num_blocks <= 2 and b_sz * l_dim <= 256)) else "block"
        if pol_s == "none":
            step_fn = _raw_block
        else:
            step_fn = jax.checkpoint(_raw_block, prevent_cse=prevent_cse)

    a_out, _ = jax.lax.scan(step_fn, a_init, xs, unroll=int(unroll))
    return a_out.astype(a_in.dtype)


# ---------------------------------------------------------------------------
# Sublayer dict factory (lazy, zero eager JAX import)
# ---------------------------------------------------------------------------


def make_af3_sublayer_ops() -> dict[str, Callable[..., Any]]:
    """Return AF3 sublayer TPU kernel entrypoints without importing JAX eagerly."""

    def _trimul_out(*args: Any, **kwargs: Any) -> Any:
        from ariax_formers.tpu import _pallas_trimul_mosaic  # noqa: PLC0415

        kwargs.setdefault("equation", "ikc,jkc->ijc")
        return _pallas_trimul_mosaic.pallas_trimul_3stage(*args, **kwargs)

    def _trimul_in(*args: Any, **kwargs: Any) -> Any:
        from ariax_formers.tpu import _pallas_trimul_mosaic  # noqa: PLC0415

        kwargs.setdefault("equation", "kic,kjc->ijc")
        return _pallas_trimul_mosaic.pallas_trimul_3stage(*args, **kwargs)

    def _triattn_start(*args: Any, **kwargs: Any) -> Any:
        from ariax_formers.tpu import _pallas_tpu  # noqa: PLC0415

        return _pallas_tpu.pallas_triattn_fused_v2(*args, **kwargs)

    def _pair_transition(*args: Any, **kwargs: Any) -> Any:
        from ariax_formers.tpu import _pallas_transition_tpu  # noqa: PLC0415

        return _pallas_transition_tpu.pallas_pair_swiglu_bf16(*args, **kwargs)

    return {
        "triattn_start": _triattn_start,
        "triattn_end": pallas_af3_triattn_end_bf16,
        "trimul_out": _trimul_out,
        "trimul_in": _trimul_in,
        "pair_transition": _pair_transition,
        "single_transition": af3_single_transition_bf16,
        "msa_opm": af3_msa_opm_bf16,
        "pairformer_scan": af3_pairformer_scan_tpu,
        "msa_module_scan": af3_msa_module_scan_tpu,
        "diffusion_transformer_scan": af3_diffusion_transformer_scan_tpu,
    }
