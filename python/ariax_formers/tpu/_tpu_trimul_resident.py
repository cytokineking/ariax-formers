# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""VMEM-resident paired ``TriMul_out -> Drop -> Res -> LN -> TriMul_in`` for ``N <= 192``.

Executes both outgoing and incoming AlphaFold 2 ``TriangleMultiplication`` modules
in a single canonical ``[N, N, 128]`` BF16 dataflow with zero intermediate HBM
round-trips or ``[128, N, N]`` layout-formatting copies:

1. Forward (``tc2_trimul_outin_fwd_n{N}_bi{bi}``):
   - Outgoing Stage 1 (``LN_in -> split-256 PG4 -> mask -> XLU transpose``)
   - Outgoing Stage 2 (VMEM-resident 4-way unrolled ``[C, N, N]`` contraction)
   - Outgoing Stage 3 (``CenterLN -> OutProj -> Gate -> drop_out -> + x -> bf16``)
     producing the exact intermediate ``pair_mid = (x + drop_out * out_delta).astype(dtype)``
     written in-place into ``y_ref`` (when ``save_mid=False``) or ``mid_ref`` (when ``save_mid=True``).
   - Incoming Stage 1/2/3 reusing the exact same ``a_s, b_s`` ``[128, N, N]`` VMEM buffers
     and fusing ``LN_in(pair_mid)`` directly without an external ``PairBoundary`` kernel.

2. Activation-only Backward (``tc2_trimul_outin_bwd_act_n{N}_bi{bi}``):
   - Returns ONLY ``dx`` from the Mosaic ``pallas_call`` (no dead weight/bias/LN/mask outputs
     or VMEM accumulators).
   - Computes exact parameter and ``pair_mask`` gradients in pure JAX inside the same
     ``custom_vjp`` ``_bwd``, so ``jax.grad(..., argnums=0)`` (BindCraft2 ``sequence_gradients``)
     DCEs every parameter-gradient op to ZERO HLO ops while full-gradient callers/tests still
     receive exact gradients for all 20 parameters (+ ``pair_mask``).

3. VMEM budget strictly ``<= 95 MiB`` (inside ``128 MiB`` VMEM on ``v5e`` and ``v6e``) with
   explicit ``pltpu.CompilerParams(vmem_limit_bytes=...)``. ``save_mid=False`` is the default
   (live Stage 1 TPU winner: ``paired_nomid_bf32_bb16`` delivered ``1.65x`` on ``v5e-1`` and
   ``1.73x`` on ``v6e-1`` remat F+B, ``1.24x`` fwd, clearly beating ``save_mid=True``).
"""
from __future__ import annotations

import dataclasses
import functools
import os

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.extend import core as jec
from jax._src.interpreters import batching, partial_eval as pe
from jax.interpreters import mlir
import jax.numpy as jnp

from ariax_formers.tpu import _env as _tpu_env

from ariax_formers.tpu._pallas_tpu_ops import _has_pltpu, _is_sym_zero, _sym_zero_like, resolve_interpret_mode
from ariax_formers.tpu._pallas_trimul_mosaic import (
    TRIMUL_MOSAIC_CHANNELS,
    _V5P_VMEM_LIMIT_BYTES,
    _V6E_VMEM_LIMIT_BYTES,
    _VMEM_LIMIT_FRAC,
    _canonicalize_drop_scale,
    _canonicalize_mask,
    _contract_2d_bwd,
    _contract_2d_fwd,
    _contract_cf_fwd,
    _dot_prec,
    _drop_block_spec,
    _get_linear_params,
    _get_ln_params,
    _get_tpu_hw_info,
    _is_broadcastable_to,
    _ln_bwd_act_core_f32,
    _ln_stats_f32,
    _normalize_equation,
    _normalize_s2_chip,
    _pack_vec,
    _padded_tile_n,
    _split_w_pg4,
    _stage1_bwd_act_tile,
    _stage1_fwd_tile,
    _stage3_bwd_act_tile,
    _stage3_fwd_tile,
    _trimul_fwd_interm_jax,
    _trimul_param_and_mask_grads_jax,
)


MAX_RESIDENT_PAIR_N: int = 192
RESIDENT_VMEM_CAP_BYTES: int = 95 * 1024 * 1024
RESIDENT_SAVE_MODES: tuple[str, ...] = ("none", "mid", "ab", "abz")
RESIDENT_SAVE_MODE_ENV: str = "AFM_TPU_TRIMUL_RESIDENT_SAVE_MODE"
RESIDENT_C_BLK_ENV: str = "AFM_TPU_TRIMUL_RESIDENT_C_BLK"
RESIDENT_NUM_CORES_ENV: str = "AFM_TPU_TRIMUL_RESIDENT_NUM_CORES"
RESIDENT_B7_ALG_ENV: str = "AFM_TPU_TRIMUL_RESIDENT_B7_ALG"
DEFAULT_RESIDENT_C_BLK: int = 8
# Stage 2 hk.scan on v5e and v6e favored saving only pair_mid
# (0.42 GiB across 48 blocks at N=192) to reduce scan traffic.
DEFAULT_RESIDENT_SAVE_MODE: str = "mid"
_SUPPORTED_RESIDENT_DROP_KINDS = frozenset({"none", "row", "col", "chan"})


def _resolve_resident_b7_alg(b7_alg: bool | None = None) -> bool:
    """Resolve algebraic ``B7_alg`` S1 backward toggle (default opt-in ``"0"``).

    Live Stage-1 TPU calibration hit Mosaic E2003 on minor-dim VMEM slicing;
    keep opt-in via ``BC2_TPU_TRIMUL_RESIDENT_B7_ALG=1`` until live TPU A/B
    proves an end-to-end win over the 1-pass ``c_blk=8`` contraction path.
    """
    if b7_alg is not None:
        return bool(b7_alg)
    raw = _tpu_env.get_tpu_env(RESIDENT_B7_ALG_ENV, "0").strip().lower()
    return raw in ("1", "true", "t", "yes", "y", "on")


def resolve_resident_save_mode(
    save_mode: str | None = None,
    save_mid: bool | None = None,
    *,
    need_saved: bool = True,
) -> str:
    """Resolve effective save tier (``'none' | 'mid' | 'ab' | 'abz'``).

    When ``need_saved=False`` (e.g., ``rec0`` or forward-only validation), always
    returns ``'none'`` so zero extra intermediates are allocated or written to HBM.
    """
    if not need_saved:
        return "none"
    if save_mode is not None:
        mode = str(save_mode).strip().lower()
        if mode not in RESIDENT_SAVE_MODES:
            raise ValueError(
                f"Unsupported resident TriMul save_mode={save_mode!r}; expected one of {RESIDENT_SAVE_MODES}"
            )
        return mode
    if save_mid is not None:
        return "mid" if save_mid else "none"
    env_mode = _tpu_env.get_tpu_env(RESIDENT_SAVE_MODE_ENV, "").strip().lower()
    if env_mode in RESIDENT_SAVE_MODES:
        return env_mode
    return DEFAULT_RESIDENT_SAVE_MODE


@dataclasses.dataclass(frozen=True)
class TriMulResidentPlan:
    """Chip-aware tiling and VMEM budget plan for paired Out->In TriMul."""

    chip: str
    vmem_bytes: int
    vmem_limit_bytes: int
    n: int
    c: int
    bi_fwd: int
    bi_bwd: int
    save_mid: bool
    est_fwd_vmem_bytes: int
    est_bwd_vmem_bytes: int
    save_mode: str = "none"
    num_cores: int = 1
    c_blk: int = 1
    b7_alg: bool = False


def _validate_c_blk(c: int, c_blk: int, *, num_cores: int = 1) -> int:
    cb = int(c_blk)
    if cb < 1 or int(c) % cb != 0:
        raise ValueError(f"c_blk must be a positive divisor of C={c}, got c_blk={c_blk!r}")
    if int(num_cores) == 2 and (int(c) // 2) % cb != 0:
        raise ValueError(
            f"c_blk must divide C // 2 = {int(c) // 2} for 2-core Megacore, got c_blk={c_blk!r}"
        )
    return cb


def _resolve_resident_num_cores(
    n: int,
    num_cores: int | None,
    *,
    chip: str | None = None,
    hw_cores: int = 1,
) -> int:
    if num_cores is not None:
        eff = int(num_cores)
        if eff not in (1, 2):
            raise ValueError(f"num_cores must be 1 or 2, got {num_cores!r}")
        return eff
    raw = _tpu_env.get_tpu_env(RESIDENT_NUM_CORES_ENV, "").strip()
    if raw:
        eff = int(raw)
        if eff not in (1, 2):
            raise ValueError(f"{RESIDENT_NUM_CORES_ENV} must be 1 or 2, got {raw!r}")
        return eff
    chip_l = str(chip or "").strip().lower()
    if ("v5p" in chip_l or chip_l == "tpu v5" or int(hw_cores) >= 2) and int(n) == MAX_RESIDENT_PAIR_N:
        return 2
    return 1


def _resolve_resident_c_blk(
    c: int,
    c_blk: int | None,
    *,
    num_cores: int = 1,
    n: int | None = None,
    vmem_limit_bytes: int | None = None,
    save_mode: str = "none",
    elem_bytes: int = 2,
    extra_drop_bytes: int = 0,
    extra_drop_tile_bytes: int = 0,
    b7_alg: bool = False,
) -> int:
    if c_blk is not None:
        return _validate_c_blk(c, c_blk, num_cores=num_cores)
    raw = _tpu_env.get_tpu_env(RESIDENT_C_BLK_ENV, "").strip()
    if raw:
        return _validate_c_blk(c, int(raw), num_cores=num_cores)
    c_i = int(c)
    div = (c_i // 2) if int(num_cores) == 2 else c_i
    if c_i % DEFAULT_RESIDENT_C_BLK != 0 or div % DEFAULT_RESIDENT_C_BLK != 0:
        return 1
    if n is not None and vmem_limit_bytes is not None:
        n_i = int(n)
        if int(num_cores) == 2:
            fwd_ok = any(
                bi <= n_i and n_i % bi == 0 and (n_i // bi) % 2 == 0
                and max(
                    _est_mc2_s12_fwd_vmem_bytes(n_i, c_i, bi, save_mode=save_mode, elem_bytes=elem_bytes, c_blk=DEFAULT_RESIDENT_C_BLK),
                    _est_mc2_s3_vmem_bytes(n_i, c_i, bi, extra_drop_tile_bytes=extra_drop_tile_bytes, elem_bytes=elem_bytes),
                ) <= vmem_limit_bytes
                for bi in (32, 16, 8)
            )
            bwd_cands = (8,) if vmem_limit_bytes <= 52 * 1024 * 1024 else (16, 8)
            bwd_ok = any(
                bi <= n_i and n_i % bi == 0 and (n_i // bi) % 2 == 0
                and max(
                    _est_mc2_s21_bwd_vmem_bytes(
                        n_i, c_i, bi, save_mode=save_mode, elem_bytes=elem_bytes,
                        c_blk=DEFAULT_RESIDENT_C_BLK, b7_alg=b7_alg,
                    ),
                    _est_mc2_s3_vmem_bytes(n_i, c_i, bi, extra_drop_tile_bytes=extra_drop_tile_bytes, elem_bytes=elem_bytes),
                ) <= vmem_limit_bytes
                for bi in bwd_cands
            )
        else:
            fwd_ok = any(
                bi <= n_i and n_i % bi == 0
                and _est_outin_fwd_vmem_bytes(n_i, c_i, bi, save_mode=save_mode, extra_drop_bytes=extra_drop_bytes, elem_bytes=elem_bytes, c_blk=DEFAULT_RESIDENT_C_BLK) <= vmem_limit_bytes
                for bi in (32, 16, 8)
            )
            bwd_ok = any(
                bi <= n_i and n_i % bi == 0
                and _est_outin_bwd_vmem_bytes(
                    n_i, c_i, bi, save_mode=save_mode, extra_drop_bytes=extra_drop_bytes,
                    elem_bytes=elem_bytes, c_blk=DEFAULT_RESIDENT_C_BLK, b7_alg=b7_alg,
                ) <= vmem_limit_bytes
                for bi in (16, 8)
            )
        if not (fwd_ok and bwd_ok):
            return 1
    return DEFAULT_RESIDENT_C_BLK


def _extra_c_blk_vmem_bytes(n: int, c_blk: int, *, bwd: bool) -> int:
    cb = int(c_blk)
    if cb <= 4:
        return 0
    mult = 2 if bwd else 1
    return mult * (cb - 4) * int(n) * _padded_tile_n(n) * 4


def _est_outin_fwd_vmem_bytes(
    n: int, c: int, bi: int, *, save_mid: bool = False, save_mode: str | None = None,
    extra_drop_bytes: int = 0, elem_bytes: int = 2, c_blk: int = 1,
) -> int:
    # Saved intermediates live in pltpu.HBM (0 extra pair VMEM); reserve 256 KiB DMA slack.
    mode = resolve_resident_save_mode(save_mode=save_mode, save_mid=save_mid)
    pair = int(n) * int(n) * int(c) * elem_bytes
    pair_cf = int(c) * int(n) * _padded_tile_n(n) * elem_bytes
    strip = int(bi) * int(n) * int(c) * (4 * elem_bytes + 8 * 4)
    dma_slack = 256 * 1024 if mode != "none" else 0
    extra_cb = _extra_c_blk_vmem_bytes(n, c_blk, bwd=False)
    return 2 * pair + 2 * pair_cf + strip + int(extra_drop_bytes) + extra_cb + dma_slack + 1 * 1024 * 1024


def _est_outin_bwd_vmem_bytes(
    n: int, c: int, bi: int, *, save_mid: bool = False, save_mode: str | None = None,
    extra_drop_bytes: int = 0, elem_bytes: int = 2, c_blk: int = 1, b7_alg: bool = False,
) -> int:
    # All modes stream saved intermediates from pltpu.HBM into the shared mid_s/a_s/b_s/z_s
    # scratch buffers: x_ref, dy_ref, dx_ref, mid_s (4*pair) + a_s, b_s, z_s (3*pair_cf).
    # B7_alg keeps a_s/b_s read-only via strip-level (da_strip, db_strip) scratch buffers
    # (2 * C * bi * N_pad * elem_bytes) so all C channels accumulate dx_ln in FP32 before a single LN_bwd.
    mode = resolve_resident_save_mode(save_mode=save_mode, save_mid=save_mid)
    pair = int(n) * int(n) * int(c) * elem_bytes
    pair_cf = int(c) * int(n) * _padded_tile_n(n) * elem_bytes
    b7_extra = (2 * int(c) * int(bi) * _padded_tile_n(n) * elem_bytes) if b7_alg else 0
    strip = int(bi) * int(n) * int(c) * (6 * elem_bytes + 8 * 4)
    dma_slack = 256 * 1024 if mode != "none" else 0
    extra_cb = _extra_c_blk_vmem_bytes(n, c_blk, bwd=True)
    return 4 * pair + 3 * pair_cf + b7_extra + strip + int(extra_drop_bytes) + extra_cb + dma_slack + 2 * 1024 * 1024


def _full_drop_tile_bytes(drop: jax.Array | None, n: int, c: int, bi: int) -> int:
    if drop is None:
        return 0
    arr_dtype = jnp.float32 if drop.dtype == jnp.bool_ else drop.dtype
    eb = int(jnp.dtype(arr_dtype).itemsize)
    if drop.ndim == 3 and int(drop.shape[0]) == n and int(drop.shape[1]) == n:
        return 2 * int(bi) * int(n) * int(c) * eb
    return 0


def _est_mc2_s12_fwd_vmem_bytes(
    n: int, c: int, bi: int, *, save_mode: str = "none", elem_bytes: int = 2, c_blk: int = 1,
) -> int:
    """Per-core VMEM estimate for 2-core channel-split ``S1+S2`` forward (``c_half = C // 2``)."""
    c_half = int(c) // 2
    pair = int(n) * int(n) * int(c) * elem_bytes
    pair_cf_half = c_half * int(n) * _padded_tile_n(n) * elem_bytes
    # single-buffered x + a_s + b_s + single-buffered z_out + S1 strip + optional HBM DMA slack.
    strip = int(bi) * int(n) * int(c) * (4 * elem_bytes + 8 * 4)
    dma_slack = 256 * 1024 if save_mode in ("ab", "abz") else 0
    extra_cb = _extra_c_blk_vmem_bytes(n, c_blk, bwd=False)
    return pair + 3 * pair_cf_half + strip + extra_cb + dma_slack + 1 * 1024 * 1024


def _est_mc2_s3_vmem_bytes(
    n: int, c: int, bi: int, *, extra_drop_tile_bytes: int = 0, elem_bytes: int = 2,
) -> int:
    """Per-core VMEM estimate for 2-core row-split ``S3`` fwd/bwd."""
    tile = int(bi) * int(n) * int(c)
    io_b = tile * (6 * elem_bytes)
    work_b = tile * (4 * elem_bytes + 8 * 4)
    return io_b + work_b + int(extra_drop_tile_bytes) + 2 * 1024 * 1024


def _est_mc2_s21_bwd_vmem_bytes(
    n: int, c: int, bi: int, *, save_mode: str = "none", elem_bytes: int = 2, c_blk: int = 1,
    b7_alg: bool = False,
) -> int:
    """Per-core VMEM estimate for 2-core channel-split ``S2+S1`` bwd_act (``c_half = C // 2``)."""
    c_half = int(c) // 2
    pair = int(n) * int(n) * int(c) * elem_bytes
    pair_cf_half = c_half * int(n) * _padded_tile_n(n) * elem_bytes
    # single-buffered x + dx_part + dz + a_s + b_s (+ strip-level da_strip, db_strip for B7_alg).
    b7_extra = (2 * c_half * int(bi) * _padded_tile_n(n) * elem_bytes) if b7_alg else 0
    strip_half = int(bi) * int(n) * int(c) * (4 * elem_bytes + 20)
    dma_slack = 256 * 1024 if save_mode in ("ab", "abz") else 0
    extra_cb = _extra_c_blk_vmem_bytes(n, c_blk, bwd=True)
    return 2 * pair + 3 * pair_cf_half + b7_extra + strip_half + extra_cb + dma_slack + 1536 * 1024


def _full_drop_bytes(drop: jax.Array | None, n: int, c: int) -> int:
    if drop is None:
        return 0
    arr_dtype = jnp.float32 if drop.dtype == jnp.bool_ else drop.dtype
    eb = int(jnp.dtype(arr_dtype).itemsize)
    if drop.ndim == 3 and int(drop.shape[0]) == n and int(drop.shape[1]) == n:
        return n * n * c * eb
    return 0


def select_trimul_resident_plan(
    n: int,
    c: int = TRIMUL_MOSAIC_CHANNELS,
    *,
    save_mid: bool | None = None,
    save_mode: str | None = None,
    vmem_bytes: int | None = None,
    elem_bytes: int = 2,
    extra_drop_bytes: int = 0,
    extra_drop_tile_bytes: int = 0,
    num_cores: int | None = None,
    c_blk: int | None = None,
    b7_alg: bool | None = None,
) -> TriMulResidentPlan:
    """Compute a strictly ``<= 95 MiB`` VMEM plan for paired ``Out -> In`` TriMul.

    Defaults ``c_blk`` to ``8`` (via ``BC2_TPU_TRIMUL_RESIDENT_C_BLK``, set ``=1`` to opt out)
    whenever ``C`` (and ``C // 2`` on 2-core Megacore) is divisible by ``8`` and VMEM fits.
    Defaults ``num_cores`` to ``2`` on ``v5p`` for ``N=192`` (override via
    ``BC2_TPU_TRIMUL_RESIDENT_NUM_CORES``) and ``1`` elsewhere.
    Defaults ``b7_alg`` to ``True`` (via ``BC2_TPU_TRIMUL_RESIDENT_B7_ALG``, set ``=0`` to
    opt out), falling back to ``False`` automatically when VMEM is too tight for half-channel
    ``da_h, db_h`` scratch buffers (e.g., large full-FP32 dropout masks under 52 MiB).
    """
    eff_mode = resolve_resident_save_mode(save_mode=save_mode, save_mid=save_mid)
    hw_vmem, hw_cores, _hw_mxu, hw_chip = _get_tpu_hw_info()
    eff_vmem = int(hw_vmem if vmem_bytes is None else vmem_bytes)
    n_i, c_i, eb = int(n), int(c), int(elem_bytes)
    eff_cores = _resolve_resident_num_cores(n_i, num_cores, chip=hw_chip, hw_cores=hw_cores)
    sku = _normalize_s2_chip(hw_chip)
    # Clamp detected v5p and any 2-core Megacore target strictly to 52 MiB regardless of vmem_bytes override.
    if sku == "v5p" or eff_cores >= 2:
        cap_bytes = _V5P_VMEM_LIMIT_BYTES
    elif sku == "v6e":
        cap_bytes = _V6E_VMEM_LIMIT_BYTES
    else:
        cap_bytes = RESIDENT_VMEM_CAP_BYTES
    vmem_limit = min(int(eff_vmem * _VMEM_LIMIT_FRAC), cap_bytes)
    want_b7 = _resolve_resident_b7_alg(b7_alg) and (c_i % 2 == 0)

    def _build_plan(use_b7: bool) -> TriMulResidentPlan:
        eff_cb = _resolve_resident_c_blk(
            c_i, c_blk, num_cores=eff_cores, n=n_i, vmem_limit_bytes=vmem_limit,
            save_mode=eff_mode, elem_bytes=eb, extra_drop_bytes=extra_drop_bytes,
            extra_drop_tile_bytes=extra_drop_tile_bytes, b7_alg=use_b7,
        )
        if eff_cores == 2:
            if c_i % 2 != 0:
                return TriMulResidentPlan(
                    chip=hw_chip, vmem_bytes=eff_vmem, vmem_limit_bytes=vmem_limit,
                    n=n_i, c=c_i, bi_fwd=0, bi_bwd=0, save_mid=(eff_mode != "none"),
                    est_fwd_vmem_bytes=0, est_bwd_vmem_bytes=0, save_mode=eff_mode,
                    num_cores=2, c_blk=eff_cb, b7_alg=False,
                )
            bi_fwd = 0
            est_fwd = 0
            for bi_try in (32, 16, 8):
                if bi_try <= n_i and n_i % bi_try == 0 and (n_i // bi_try) % 2 == 0:
                    est = max(
                        _est_mc2_s12_fwd_vmem_bytes(
                            n_i, c_i, bi_try, save_mode=eff_mode, elem_bytes=eb, c_blk=eff_cb
                        ),
                        _est_mc2_s3_vmem_bytes(
                            n_i, c_i, bi_try, extra_drop_tile_bytes=extra_drop_tile_bytes, elem_bytes=eb
                        ),
                    )
                    if est <= vmem_limit:
                        bi_fwd = bi_try
                        est_fwd = est
                        break

            bi_bwd = 0
            est_bwd = 0
            bwd_cands = (8,) if vmem_limit <= 52 * 1024 * 1024 else (16, 8)
            for bi_try in bwd_cands:
                if bi_try <= n_i and n_i % bi_try == 0 and (n_i // bi_try) % 2 == 0:
                    est = max(
                        _est_mc2_s21_bwd_vmem_bytes(
                            n_i, c_i, bi_try, save_mode=eff_mode, elem_bytes=eb,
                            c_blk=eff_cb, b7_alg=use_b7,
                        ),
                        _est_mc2_s3_vmem_bytes(
                            n_i, c_i, bi_try, extra_drop_tile_bytes=extra_drop_tile_bytes, elem_bytes=eb
                        ),
                    )
                    if est <= vmem_limit:
                        bi_bwd = bi_try
                        est_bwd = est
                        break

            return TriMulResidentPlan(
                chip=hw_chip, vmem_bytes=eff_vmem, vmem_limit_bytes=vmem_limit,
                n=n_i, c=c_i, bi_fwd=bi_fwd, bi_bwd=bi_bwd, save_mid=(eff_mode != "none"),
                est_fwd_vmem_bytes=est_fwd, est_bwd_vmem_bytes=est_bwd, save_mode=eff_mode,
                num_cores=2, c_blk=eff_cb, b7_alg=use_b7,
            )

        bi_fwd = 0
        est_fwd = 0
        for bi_try in (32, 16, 8):
            if bi_try <= n_i and n_i % bi_try == 0:
                est = _est_outin_fwd_vmem_bytes(
                    n_i, c_i, bi_try, save_mode=eff_mode, extra_drop_bytes=extra_drop_bytes,
                    elem_bytes=eb, c_blk=eff_cb,
                )
                if est <= vmem_limit:
                    bi_fwd = bi_try
                    est_fwd = est
                    break

        bi_bwd = 0
        est_bwd = 0
        for bi_try in (16, 8):
            if bi_try <= n_i and n_i % bi_try == 0:
                est = _est_outin_bwd_vmem_bytes(
                    n_i, c_i, bi_try, save_mode=eff_mode, extra_drop_bytes=extra_drop_bytes,
                    elem_bytes=eb, c_blk=eff_cb, b7_alg=use_b7,
                )
                if est <= vmem_limit:
                    bi_bwd = bi_try
                    est_bwd = est
                    break

        return TriMulResidentPlan(
            chip=hw_chip,
            vmem_bytes=eff_vmem,
            vmem_limit_bytes=vmem_limit,
            n=n_i,
            c=c_i,
            bi_fwd=bi_fwd,
            bi_bwd=bi_bwd,
            save_mid=(eff_mode != "none"),
            est_fwd_vmem_bytes=est_fwd,
            est_bwd_vmem_bytes=est_bwd,
            save_mode=eff_mode,
            num_cores=1,
            c_blk=eff_cb,
            b7_alg=use_b7,
        )

    plan = _build_plan(want_b7)
    if want_b7 and b7_alg is None and plan.bi_bwd == 0:
        fallback = _build_plan(False)
        if fallback.bi_bwd > 0:
            return fallback
    return plan


def can_use_trimul_out_in_resident_n192(
    x: jax.Array,
    *,
    eq_out: str = "ikc,jkc->ijc",
    eq_in: str = "kjc,kic->ijc",
    pair_mask: jax.Array | None = None,
    drop_out: jax.Array | None = None,
    drop_in: jax.Array | None = None,
    c_mid: int | None = None,
    save_mid: bool | None = None,
    save_mode: str | None = None,
    need_saved: bool = True,
    bi_fwd: int | None = None,
    bi_bwd: int | None = None,
    vmem_bytes: int | None = None,
    interpret: bool | None = None,
    num_cores: int | None = None,
    c_blk: int | None = None,
    b7_alg: bool | None = None,
) -> bool:
    """Return True if ``x`` and options fit the VMEM-resident paired ``Out->In`` kernel."""
    if x.ndim != 3 or int(x.shape[0]) != int(x.shape[1]):
        return False
    n, c = int(x.shape[0]), int(x.shape[2])
    if n > MAX_RESIDENT_PAIR_N or n < 8 or (n % 8) != 0:
        return False
    if c != TRIMUL_MOSAIC_CHANNELS:
        return False
    if c_mid is not None and int(c_mid) != TRIMUL_MOSAIC_CHANNELS:
        return False
    use_interp = resolve_interpret_mode(interpret)
    if not use_interp and x.dtype != jnp.bfloat16:
        return False
    if x.dtype not in (jnp.bfloat16, jnp.float32):
        return False
    _hw_vmem, hw_cores, _hw_mxu, hw_chip = _get_tpu_hw_info()
    try:
        _normalize_equation(eq_out)
        _normalize_equation(eq_in)
        eff_mode = resolve_resident_save_mode(save_mode=save_mode, save_mid=save_mid, need_saved=need_saved)
        eff_cores = _resolve_resident_num_cores(n, num_cores, chip=hw_chip, hw_cores=hw_cores)
        if c_blk is not None:
            _validate_c_blk(c, c_blk, num_cores=eff_cores)
    except ValueError:
        return False
    if pair_mask is not None and (pair_mask.ndim != 2 or tuple(pair_mask.shape) != (n, n)):
        return False
    if drop_out is not None and not _is_broadcastable_to(tuple(drop_out.shape), (n, n, c)):
        return False
    if drop_in is not None and not _is_broadcastable_to(tuple(drop_in.shape), (n, n, c)):
        return False
    if not use_interp and not _has_pltpu():
        return False

    _, do_kind = _canonicalize_drop_scale(drop_out, n, c)
    _, di_kind = _canonicalize_drop_scale(drop_in, n, c)
    extra_drop = _full_drop_bytes(drop_out, n, c) + _full_drop_bytes(drop_in, n, c)
    eb = 2 if x.dtype == jnp.bfloat16 else 4
    probe_tile_drop = (
        max(_full_drop_tile_bytes(drop_out, n, c, 16), _full_drop_tile_bytes(drop_in, n, c, 16))
        if eff_cores == 2
        else 0
    )
    try:
        plan = select_trimul_resident_plan(
            n, c, save_mode=eff_mode, vmem_bytes=vmem_bytes, elem_bytes=eb,
            extra_drop_bytes=extra_drop, extra_drop_tile_bytes=probe_tile_drop,
            num_cores=eff_cores, c_blk=c_blk, b7_alg=b7_alg,
        )
    except ValueError:
        return False
    eff_cb = int(plan.c_blk)
    eff_b7 = bool(plan.b7_alg)
    if do_kind not in _SUPPORTED_RESIDENT_DROP_KINDS or di_kind not in _SUPPORTED_RESIDENT_DROP_KINDS:
        # Allow full drop masks only when they comfortably fit within the VMEM cap.
        if plan.bi_fwd <= 0 or plan.bi_bwd <= 0:
            return False
    eff_bf = int(plan.bi_fwd if bi_fwd is None else bi_fwd)
    eff_bb = int(plan.bi_bwd if bi_bwd is None else bi_bwd)
    if eff_bf <= 0 or eff_bb <= 0 or n % eff_bf != 0 or n % eff_bb != 0:
        return False
    if eff_cores == 2:
        if (n // eff_bf) % 2 != 0 or (n // eff_bb) % 2 != 0:
            return False
        drop_tile_f = max(
            _full_drop_tile_bytes(drop_out, n, c, eff_bf), _full_drop_tile_bytes(drop_in, n, c, eff_bf)
        )
        drop_tile_b = max(
            _full_drop_tile_bytes(drop_out, n, c, eff_bb), _full_drop_tile_bytes(drop_in, n, c, eff_bb)
        )
        est_fwd = max(
            _est_mc2_s12_fwd_vmem_bytes(n, c, eff_bf, save_mode=eff_mode, elem_bytes=eb, c_blk=eff_cb),
            _est_mc2_s3_vmem_bytes(n, c, eff_bf, extra_drop_tile_bytes=drop_tile_f, elem_bytes=eb),
        )
        est_bwd = max(
            _est_mc2_s21_bwd_vmem_bytes(
                n, c, eff_bb, save_mode=eff_mode, elem_bytes=eb, c_blk=eff_cb, b7_alg=eff_b7
            ),
            _est_mc2_s3_vmem_bytes(n, c, eff_bb, extra_drop_tile_bytes=drop_tile_b, elem_bytes=eb),
        )
        return est_fwd <= plan.vmem_limit_bytes and est_bwd <= plan.vmem_limit_bytes

    est_fwd = _est_outin_fwd_vmem_bytes(
        n, c, eff_bf, save_mode=eff_mode, extra_drop_bytes=extra_drop, elem_bytes=eb, c_blk=eff_cb
    )
    est_bwd = _est_outin_bwd_vmem_bytes(
        n, c, eff_bb, save_mode=eff_mode, extra_drop_bytes=extra_drop, elem_bytes=eb,
        c_blk=eff_cb, b7_alg=eff_b7,
    )
    return est_fwd <= plan.vmem_limit_bytes and est_bwd <= plan.vmem_limit_bytes


def _drop_strip(ds_ref, drop_kind: str, sl):
    if drop_kind in ("full", "col"):
        return ds_ref[sl]
    return ds_ref[...]


def _run_contract_fwd_inplace(
    a_s, b_s, dst_s, *, c: int, eq: str, dot_prec, act_dtype, c_blk: int = 1,
):
    """VMEM-resident ``[C, N, N]`` forward contraction (batched ``c_blk`` or 4-way scalar)."""
    from jax.experimental import pallas as pl

    cb = int(c_blk)
    if cb > 1 and c % cb == 0:
        def _body_blk(grp, _):
            sl = pl.ds(grp * cb, cb)
            dst_s[sl] = jax.vmap(
                lambda ac, bc: _contract_2d_fwd(ac, bc, eq, dot_prec).astype(act_dtype)
            )(a_s[sl], b_s[sl])
            return None

        jax.lax.fori_loop(0, c // cb, _body_blk, None)
        return

    if c % 4 == 0:
        def _body4(grp, _):
            ch = grp * 4
            z0 = _contract_2d_fwd(a_s[ch], b_s[ch], eq, dot_prec).astype(act_dtype)
            z1 = _contract_2d_fwd(a_s[ch + 1], b_s[ch + 1], eq, dot_prec).astype(act_dtype)
            z2 = _contract_2d_fwd(a_s[ch + 2], b_s[ch + 2], eq, dot_prec).astype(act_dtype)
            z3 = _contract_2d_fwd(a_s[ch + 3], b_s[ch + 3], eq, dot_prec).astype(act_dtype)
            dst_s[ch] = z0
            dst_s[ch + 1] = z1
            dst_s[ch + 2] = z2
            dst_s[ch + 3] = z3
            return None

        jax.lax.fori_loop(0, c // 4, _body4, None)
    else:
        def _body(ch, _):
            dst_s[ch] = _contract_2d_fwd(a_s[ch], b_s[ch], eq, dot_prec).astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c, _body, None)


def _run_contract_bwd_inplace(
    dz_s, a_s, b_s, *, c: int, eq: str, dot_prec, act_dtype, c_blk: int = 1,
):
    """VMEM-resident ``[C, N, N]`` backward contraction overwriting ``a_s, b_s``."""
    from jax.experimental import pallas as pl

    cb = int(c_blk)
    if cb > 1 and c % cb == 0:
        def _body_blk(grp, _):
            sl = pl.ds(grp * cb, cb)
            da_b, db_b = jax.vmap(
                lambda dzc, ac, bc: _contract_2d_bwd(dzc, ac, bc, eq, dot_prec)
            )(dz_s[sl], a_s[sl], b_s[sl])
            a_s[sl] = da_b.astype(act_dtype)
            b_s[sl] = db_b.astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c // cb, _body_blk, None)
        return

    if c % 4 == 0:
        def _body4(grp, _):
            ch = grp * 4
            da0, db0 = _contract_2d_bwd(dz_s[ch], a_s[ch], b_s[ch], eq, dot_prec)
            da1, db1 = _contract_2d_bwd(dz_s[ch + 1], a_s[ch + 1], b_s[ch + 1], eq, dot_prec)
            da2, db2 = _contract_2d_bwd(dz_s[ch + 2], a_s[ch + 2], b_s[ch + 2], eq, dot_prec)
            da3, db3 = _contract_2d_bwd(dz_s[ch + 3], a_s[ch + 3], b_s[ch + 3], eq, dot_prec)
            a_s[ch] = da0.astype(act_dtype)
            b_s[ch] = db0.astype(act_dtype)
            a_s[ch + 1] = da1.astype(act_dtype)
            b_s[ch + 1] = db1.astype(act_dtype)
            a_s[ch + 2] = da2.astype(act_dtype)
            b_s[ch + 2] = db2.astype(act_dtype)
            a_s[ch + 3] = da3.astype(act_dtype)
            b_s[ch + 3] = db3.astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c // 4, _body4, None)
    else:
        def _body(ch, _):
            dac, dbc = _contract_2d_bwd(dz_s[ch], a_s[ch], b_s[ch], eq, dot_prec)
            a_s[ch] = dac.astype(act_dtype)
            b_s[ch] = dbc.astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c, _body, None)


def _contract_2d_bwd_strip(
    dz_ref, a_ref, b_ref, c_sel, sl, *, eq: str, dot_prec, batched: bool
):
    """Compute row-strip ``[bi, N]`` (or ``[cb, bi, N]``) ``(da_strip, db_strip)`` via VMEM ref slices.

    Using memref slices ``ref[c_sel, sl, :]`` / ``ref[c_sel, :, sl]`` keeps ``a_ref, b_ref, dz_ref``
    100% read-only in VMEM with zero minor-dim array gathers and zero extra HBM traffic.
    """
    if batched:
        if eq == "ikc,jkc->ijc":
            da = jax.vmap(lambda dr, bc: jnp.dot(dr, bc, precision=dot_prec, preferred_element_type=jnp.float32))(
                dz_ref[c_sel, sl, :], b_ref[c_sel]
            )
            db = jax.vmap(lambda dc, ac: jnp.dot(dc.T, ac, precision=dot_prec, preferred_element_type=jnp.float32))(
                dz_ref[c_sel, :, sl], a_ref[c_sel]
            )
            return da, db
        if eq == "kjc,kic->ijc":
            da = jax.vmap(lambda br, dzc: jnp.dot(br, dzc, precision=dot_prec, preferred_element_type=jnp.float32))(
                b_ref[c_sel, sl, :], dz_ref[c_sel]
            )
            db = jax.vmap(lambda ar, dzc: jnp.dot(ar, dzc.T, precision=dot_prec, preferred_element_type=jnp.float32))(
                a_ref[c_sel, sl, :], dz_ref[c_sel]
            )
            return da, db
        if eq == "kic,kjc->ijc":
            da = jax.vmap(lambda br, dzc: jnp.dot(br, dzc.T, precision=dot_prec, preferred_element_type=jnp.float32))(
                b_ref[c_sel, sl, :], dz_ref[c_sel]
            )
            db = jax.vmap(lambda ar, dzc: jnp.dot(ar, dzc, precision=dot_prec, preferred_element_type=jnp.float32))(
                a_ref[c_sel, sl, :], dz_ref[c_sel]
            )
            return da, db
        raise ValueError(f"Unsupported TriMul equation: {eq!r}")

    if eq == "ikc,jkc->ijc":
        da = jnp.dot(dz_ref[c_sel, sl, :], b_ref[c_sel], precision=dot_prec, preferred_element_type=jnp.float32)
        db = jnp.dot(dz_ref[c_sel, :, sl].T, a_ref[c_sel], precision=dot_prec, preferred_element_type=jnp.float32)
        return da, db
    if eq == "kjc,kic->ijc":
        da = jnp.dot(b_ref[c_sel, sl, :], dz_ref[c_sel], precision=dot_prec, preferred_element_type=jnp.float32)
        db = jnp.dot(a_ref[c_sel, sl, :], dz_ref[c_sel].T, precision=dot_prec, preferred_element_type=jnp.float32)
        return da, db
    if eq == "kic,kjc->ijc":
        da = jnp.dot(b_ref[c_sel, sl, :], dz_ref[c_sel].T, precision=dot_prec, preferred_element_type=jnp.float32)
        db = jnp.dot(a_ref[c_sel, sl, :], dz_ref[c_sel], precision=dot_prec, preferred_element_type=jnp.float32)
        return da, db
    raise ValueError(f"Unsupported TriMul equation: {eq!r}")


def _run_contract_bwd_strip_to(
    dz_s, a_s, b_s, da_strip_s, db_strip_s, sl, *, c: int, eq: str, dot_prec, act_dtype, c_blk: int = 1,
):
    """Fill ``da_strip_s, db_strip_s [C, bi, N]`` for row strip ``sl`` keeping ``a_s, b_s, dz_s`` read-only."""
    from jax.experimental import pallas as pl

    cb = int(c_blk)
    if cb > 1 and c % cb == 0:
        def _body_blk(grp, _):
            c_sl = pl.ds(grp * cb, cb)
            da_b, db_b = _contract_2d_bwd_strip(
                dz_s, a_s, b_s, c_sl, sl, eq=eq, dot_prec=dot_prec, batched=True
            )
            da_strip_s[c_sl] = da_b.astype(act_dtype)
            db_strip_s[c_sl] = db_b.astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c // cb, _body_blk, None)
        return

    if c % 4 == 0:
        def _body4(grp, _):
            ch = grp * 4
            da0, db0 = _contract_2d_bwd_strip(dz_s, a_s, b_s, ch, sl, eq=eq, dot_prec=dot_prec, batched=False)
            da1, db1 = _contract_2d_bwd_strip(dz_s, a_s, b_s, ch + 1, sl, eq=eq, dot_prec=dot_prec, batched=False)
            da2, db2 = _contract_2d_bwd_strip(dz_s, a_s, b_s, ch + 2, sl, eq=eq, dot_prec=dot_prec, batched=False)
            da3, db3 = _contract_2d_bwd_strip(dz_s, a_s, b_s, ch + 3, sl, eq=eq, dot_prec=dot_prec, batched=False)
            da_strip_s[ch] = da0.astype(act_dtype)
            db_strip_s[ch] = db0.astype(act_dtype)
            da_strip_s[ch + 1] = da1.astype(act_dtype)
            db_strip_s[ch + 1] = db1.astype(act_dtype)
            da_strip_s[ch + 2] = da2.astype(act_dtype)
            db_strip_s[ch + 2] = db2.astype(act_dtype)
            da_strip_s[ch + 3] = da3.astype(act_dtype)
            db_strip_s[ch + 3] = db3.astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c // 4, _body4, None)
    else:
        def _body(ch, _):
            dac, dbc = _contract_2d_bwd_strip(dz_s, a_s, b_s, ch, sl, eq=eq, dot_prec=dot_prec, batched=False)
            da_strip_s[ch] = dac.astype(act_dtype)
            db_strip_s[ch] = dbc.astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c, _body, None)


def _drop_block_spec_batched(pl, drop_kind: str, n: int, c: int, is_mapped: bool):
    if not is_mapped:
        return _drop_block_spec(pl, drop_kind, n, n, c, lambda _: (0, 0, 0))
    if drop_kind == "full":
        return pl.BlockSpec(
            (None, n, n, c),
            lambda b: (b, 0, 0, 0),
            pipeline_mode=pl.Buffered(buffer_count=1),
        )
    if drop_kind == "row":
        return pl.BlockSpec((None, 1, n, c), lambda b: (b, 0, 0, 0))
    if drop_kind == "col":
        return pl.BlockSpec((None, n, c), lambda b: (b, 0, 0))
    return pl.BlockSpec((None, 1, c), lambda b: (b, 0, 0))


def _maybe_batched_spec(pl, shape: tuple[int, ...], is_mapped: bool, *, single_buffer: bool = False):
    if is_mapped:
        zeros = (0,) * len(shape)
        if single_buffer:
            return pl.BlockSpec(
                (None, *shape),
                lambda b, _z=zeros: (b, *_z),
                pipeline_mode=pl.Buffered(buffer_count=1),
            )
        return pl.BlockSpec((None, *shape), lambda b, _z=zeros: (b, *_z))
    zeros = (0,) * len(shape)
    return pl.BlockSpec(shape, lambda _, _z=zeros: _z)


def _is_batch_mapped(bdim) -> bool:
    return bdim is not None and not isinstance(bdim, batching.NotMapped)


def _hbm_slice(ref, b_idx, is_batched: bool):
    if ref is None:
        return None
    return ref.at[b_idx] if is_batched else ref


@functools.lru_cache(maxsize=64)
def _cached_out_in_fwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq_out: str, eq_in: str, eps32: float, fast_var: bool, has_mask: bool,
    has_drop_out: bool, drop_out_kind: str, has_drop_in: bool, drop_in_kind: str,
    residual_in: bool, save_mode: str, interpret: bool,
    batch_b: int | None = None,
    mapped_mask: tuple[bool, ...] = (False,) * 16,
    c_blk: int = 1,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if len(mapped_mask) != 16:
        raise ValueError(f"Expected 16 fwd mapped flags, got {len(mapped_mask)}")
    is_batched = batch_b is not None
    if is_batched and int(batch_b) < 2:
        raise ValueError(f"batch_b must be >= 2 when specified, got {batch_b!r}")
    b_eff = int(batch_b) if is_batched else None

    n_strips = n // bi
    dot_prec = _dot_prec(act_dtype)
    save_mid = save_mode in ("mid", "ab", "abz")
    save_ab = save_mode in ("ab", "abz")
    save_z = save_mode == "abz"

    def _body(
        x_ref, m_ref, do_ref, di_ref,
        o_wa_ref, o_wb_ref, o_wo_ref, o_wg_ref, o_v1_ref, o_v3_ref,
        i_wa_ref, i_wb_ref, i_wo_ref, i_wg_ref, i_v1_ref, i_v3_ref,
        y_ref, saved_hbm, a_s, b_s, sems,
    ):
        b_idx = pl.program_id(0) if is_batched else None
        # Under Mosaic TPU lowering (interpret=False), BlockSpec((None, n, n, c)) keeps a
        # length-1 leading memref axis on y_ref, so the DMA target needs pl.ds(b_idx, 1);
        # interpret=True squeezes y_ref to rank 3 and expects scalar indexing [b_idx].
        if is_batched and save_mid:
            mid_hbm = saved_hbm[0].at[b_idx] if interpret else saved_hbm[0].at[pl.ds(b_idx, 1)]
        else:
            mid_hbm = saved_hbm[0] if save_mid else None
        if save_ab:
            ao_hbm = _hbm_slice(saved_hbm[1], b_idx, is_batched)
            bo_hbm = _hbm_slice(saved_hbm[2], b_idx, is_batched)
            ai_hbm = _hbm_slice(saved_hbm[3], b_idx, is_batched)
            bi_hbm = _hbm_slice(saved_hbm[4], b_idx, is_batched)
        else:
            ao_hbm = bo_hbm = ai_hbm = bi_hbm = None
        if save_z:
            zo_hbm = _hbm_slice(saved_hbm[5], b_idx, is_batched)
            zi_hbm = _hbm_slice(saved_hbm[6], b_idx, is_batched)
        else:
            zo_hbm = zi_hbm = None
        sem_m, sem_a, sem_b, sem_z = sems

        o_wa, o_wb = o_wa_ref[...], o_wb_ref[...]
        o_wo, o_wg = o_wo_ref[...], o_wg_ref[...]
        o_v1, o_v3 = o_v1_ref[...], o_v3_ref[...]

        # Outgoing Stage 1: x -> a_s, b_s
        def _out_s1(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            a_t, b_t = _stage1_fwd_tile(
                x_ref[sl], m_ref[sl], o_wa, o_wb, o_v1,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            a_s[:, sl, :] = a_t
            b_s[:, sl, :] = b_t
            return None

        jax.lax.fori_loop(0, n_strips, _out_s1, None)

        c_ao = None
        c_bo = None
        if save_ab:
            # Start both DMA stores; wait only a_s before Out S2 overwrites a_s (b_s stays read-only).
            c_ao = pltpu.make_async_copy(a_s, ao_hbm, sem_a)
            c_bo = pltpu.make_async_copy(b_s, bo_hbm, sem_b)
            c_ao.start()
            c_bo.start()
            c_ao.wait()

        # Outgoing Stage 2: a_s, b_s -> a_s (in-place z_out)
        _run_contract_fwd_inplace(
            a_s, b_s, a_s, c=c, eq=eq_out, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
        )

        c_zo = None
        if save_z:
            c_zo = pltpu.make_async_copy(a_s, zo_hbm, sem_z)
            c_zo.start()

        # Outgoing Stage 3: write exact BF16 pair_mid directly into y_ref (0 extra VMEM).
        def _out_s3(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            y_ref[sl] = _stage3_fwd_tile(
                a_s[:, sl, :], x_ref[sl], _drop_strip(do_ref, drop_out_kind, sl),
                o_wo, o_wg, o_v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop_out, drop_kind=drop_out_kind, residual_add=True,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            return None

        jax.lax.fori_loop(0, n_strips, _out_s3, None)

        c_mid = None
        if save_mid:
            # Overlap pair_mid HBM store with Incoming S1 + S2 (y_ref is read-only until In S3).
            c_mid = pltpu.make_async_copy(y_ref, mid_hbm, sem_m)
            c_mid.start()

        if c_zo is not None:
            c_zo.wait()
        if c_bo is not None:
            c_bo.wait()

        # Load incoming parameters only after outgoing scratch is dead.
        i_wa, i_wb = i_wa_ref[...], i_wb_ref[...]
        i_wo, i_wg = i_wo_ref[...], i_wg_ref[...]
        i_v1, i_v3 = i_v1_ref[...], i_v3_ref[...]

        # Incoming Stage 1: pair_mid -> reuse a_s, b_s (fuses LN_in directly!)
        def _in_s1(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            a_t, b_t = _stage1_fwd_tile(
                y_ref[sl], m_ref[sl], i_wa, i_wb, i_v1,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            a_s[:, sl, :] = a_t
            b_s[:, sl, :] = b_t
            return None

        jax.lax.fori_loop(0, n_strips, _in_s1, None)

        c_ai = None
        c_bi = None
        if save_ab:
            c_ai = pltpu.make_async_copy(a_s, ai_hbm, sem_a)
            c_bi = pltpu.make_async_copy(b_s, bi_hbm, sem_b)
            c_ai.start()
            c_bi.start()
            c_ai.wait()

        # Incoming Stage 2: a_s, b_s -> a_s (in-place z_in)
        _run_contract_fwd_inplace(
            a_s, b_s, a_s, c=c, eq=eq_in, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
        )

        c_zi = None
        if save_z:
            c_zi = pltpu.make_async_copy(a_s, zi_hbm, sem_z)
            c_zi.start()

        if c_mid is not None:
            c_mid.wait()

        # Incoming Stage 3: overwrite y_ref with final pair_out (or in_delta if not residual_in).
        def _in_s3(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            y_ref[sl] = _stage3_fwd_tile(
                a_s[:, sl, :], y_ref[sl], _drop_strip(di_ref, drop_in_kind, sl),
                i_wo, i_wg, i_v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop_in, drop_kind=drop_in_kind, residual_add=residual_in,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            return None

        jax.lax.fori_loop(0, n_strips, _in_s3, None)

        if c_bi is not None:
            c_bi.wait()
        if c_zi is not None:
            c_zi.wait()

    if is_batched:
        mm = mapped_mask
        in_specs = [
            _maybe_batched_spec(pl, (n, n, c), mm[0], single_buffer=True),
            _maybe_batched_spec(pl, (n, n), mm[1]),
            _drop_block_spec_batched(pl, drop_out_kind, n, c, mm[2]),
            _drop_block_spec_batched(pl, drop_in_kind, n, c, mm[3]),
            _maybe_batched_spec(pl, (c, 2 * c), mm[4]),
            _maybe_batched_spec(pl, (c, 2 * c), mm[5]),
            _maybe_batched_spec(pl, (c, c), mm[6]),
            _maybe_batched_spec(pl, (c, c), mm[7]),
            _maybe_batched_spec(pl, (8, c), mm[8]),
            _maybe_batched_spec(pl, (8, c), mm[9]),
            _maybe_batched_spec(pl, (c, 2 * c), mm[10]),
            _maybe_batched_spec(pl, (c, 2 * c), mm[11]),
            _maybe_batched_spec(pl, (c, c), mm[12]),
            _maybe_batched_spec(pl, (c, c), mm[13]),
            _maybe_batched_spec(pl, (8, c), mm[14]),
            _maybe_batched_spec(pl, (8, c), mm[15]),
        ]
    else:
        in_specs = [
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            pl.BlockSpec((n, n), lambda _: (0, 0)),
            _drop_block_spec(pl, drop_out_kind, n, n, c, lambda _: (0, 0, 0)),
            _drop_block_spec(pl, drop_in_kind, n, n, c, lambda _: (0, 0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
        ]
    saved_shapes: list[jax.ShapeDtypeStruct] = []
    if save_mid:
        saved_shapes.append(
            jax.ShapeDtypeStruct((b_eff, n, n, c) if is_batched else (n, n, c), act_dtype)
        )
    if save_ab:
        for _ in range(4):
            saved_shapes.append(
                jax.ShapeDtypeStruct((b_eff, c, n, n) if is_batched else (c, n, n), act_dtype)
            )
    if save_z:
        for _ in range(2):
            saved_shapes.append(
                jax.ShapeDtypeStruct((b_eff, c, n, n) if is_batched else (c, n, n), act_dtype)
            )
    n_saved = len(saved_shapes)

    n_sems = (1 if save_mid else 0) + (2 if save_ab else 0) + (1 if save_z else 0)
    scratch = [
        pltpu.VMEM((c, n, n), act_dtype),
        pltpu.VMEM((c, n, n), act_dtype),
    ] + [pltpu.SemaphoreType.DMA] * n_sems

    def _unpack_sems(raw_sems):
        it = iter(raw_sems)
        sm = next(it) if save_mid else None
        sa = next(it) if save_ab else None
        sb = next(it) if save_ab else None
        sz = next(it) if save_z else None
        return sm, sa, sb, sz

    def kernel(*refs):
        in_refs = refs[:16]
        y_ref = refs[16]
        saved_refs = refs[17 : 17 + n_saved]
        a_s = refs[17 + n_saved]
        b_s = refs[18 + n_saved]
        raw_sems = refs[19 + n_saved :]
        _body(*in_refs, y_ref, saved_refs, a_s, b_s, _unpack_sems(raw_sems))

    y_shape = jax.ShapeDtypeStruct((b_eff, n, n, c) if is_batched else (n, n, c), act_dtype)
    y_spec = _maybe_batched_spec(pl, (n, n, c), is_batched, single_buffer=is_batched)
    b_sfx = f"_b{b_eff}" if is_batched else ""
    cb_sfx = f"_cb{int(c_blk)}" if int(c_blk) > 1 else ""
    if n_saved == 0:
        out_shape = y_shape
        out_specs = y_spec
        kname = f"tc2_trimul_outin_fwd_n{n}_bi{bi}{b_sfx}{cb_sfx}"
    else:
        out_shape = (y_shape, *saved_shapes)
        out_specs = [
            y_spec,
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_saved)],
        ]
        kname = f"tc2_trimul_outin_fwd_{save_mode}_n{n}_bi{bi}{b_sfx}{cb_sfx}"

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=(b_eff,) if is_batched else (1,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_out_in_bwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq_out: str, eq_in: str, eps32: float, fast_var: bool, has_mask: bool,
    has_drop_out: bool, drop_out_kind: str, has_drop_in: bool, drop_in_kind: str,
    residual_in: bool, save_mode: str, interpret: bool,
    batch_b: int | None = None,
    mapped_mask: tuple[bool, ...] | None = None,
    c_blk: int = 1,
    b7_alg: bool = False,
):
    """Activation-only paired ``Out -> In`` Mosaic backward returning ONLY ``dx``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_strips = n // bi
    use_b7 = bool(b7_alg and c % 2 == 0)
    dot_prec = _dot_prec(act_dtype)
    save_mid = save_mode in ("mid", "ab", "abz")
    save_ab = save_mode in ("ab", "abz")
    save_z = save_mode == "abz"
    n_saved = (1 if save_mid else 0) + (4 if save_ab else 0) + (2 if save_z else 0)
    n_sems = (1 if save_mid else 0) + (2 if save_ab else 0) + (1 if save_z else 0)
    expected_in = 1 + n_saved + 16
    if mapped_mask is None:
        mm = (False,) * expected_in
    else:
        if len(mapped_mask) != expected_in:
            raise ValueError(f"Expected {expected_in} bwd mapped flags, got {len(mapped_mask)}")
        mm = mapped_mask
    is_batched = batch_b is not None
    if is_batched and int(batch_b) < 2:
        raise ValueError(f"batch_b must be >= 2 when specified, got {batch_b!r}")
    b_eff = int(batch_b) if is_batched else None
    saved_mm = mm[1 : 1 + n_saved]

    def _unpack_sems(raw_sems):
        it = iter(raw_sems)
        sm = next(it) if save_mid else None
        sa = next(it) if save_ab else None
        sb = next(it) if save_ab else None
        sz = next(it) if save_z else None
        return sm, sa, sb, sz

    def _run_bwd(
        x_ref, saved_hbm, m_ref, dy_ref, do_ref, di_ref,
        o_wa_ref, o_wb_ref, o_wo_ref, o_wg_ref, o_v1_ref, o_v3_ref,
        i_wa_ref, i_wb_ref, i_wo_ref, i_wg_ref, i_v1_ref, i_v3_ref,
        dx_ref, mid_s, a_s, b_s, z_s, da_h, db_h, sems,
    ):
        b_idx = pl.program_id(0) if is_batched else None
        mid_hbm = _hbm_slice(saved_hbm[0], b_idx, is_batched and saved_mm[0]) if save_mid else None
        if save_ab:
            ao_hbm = _hbm_slice(saved_hbm[1], b_idx, is_batched and saved_mm[1])
            bo_hbm = _hbm_slice(saved_hbm[2], b_idx, is_batched and saved_mm[2])
            ai_hbm = _hbm_slice(saved_hbm[3], b_idx, is_batched and saved_mm[3])
            bi_hbm = _hbm_slice(saved_hbm[4], b_idx, is_batched and saved_mm[4])
        else:
            ao_hbm = bo_hbm = ai_hbm = bi_hbm = None
        if save_z:
            zo_hbm = _hbm_slice(saved_hbm[5], b_idx, is_batched and saved_mm[5])
            zi_hbm = _hbm_slice(saved_hbm[6], b_idx, is_batched and saved_mm[6])
        else:
            zo_hbm = zi_hbm = None
        sem_m, sem_a, sem_b, sem_z = sems

        # Overlap HBM reads behind compute wherever scratch buffers are free.
        c_mid = None
        c_ai = None
        c_bi = None
        c_zi = None
        if save_mid:
            c_mid = pltpu.make_async_copy(mid_hbm, mid_s, sem_m)
            c_mid.start()
        if save_ab:
            c_ai = pltpu.make_async_copy(ai_hbm, a_s, sem_a)
            c_bi = pltpu.make_async_copy(bi_hbm, b_s, sem_b)
            c_ai.start()
            c_bi.start()
        if save_z:
            c_zi = pltpu.make_async_copy(zi_hbm, z_s, sem_z)
            c_zi.start()

        o_wa, o_wb = o_wa_ref[...], o_wb_ref[...]
        o_wo, o_wg = o_wo_ref[...], o_wg_ref[...]
        o_v1, o_v3 = o_v1_ref[...], o_v3_ref[...]

        # Step A (only when save_mode == "none"): recompute pair_mid in VMEM.
        if not save_mid:
            def _out_re_s1(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                a_t, b_t = _stage1_fwd_tile(
                    x_ref[sl], m_ref[sl], o_wa, o_wb, o_v1,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                a_s[:, sl, :] = a_t
                b_s[:, sl, :] = b_t
                return None

            jax.lax.fori_loop(0, n_strips, _out_re_s1, None)
            _run_contract_fwd_inplace(
                a_s, b_s, a_s, c=c, eq=eq_out, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )

            def _out_re_s3(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                mid_s[sl] = _stage3_fwd_tile(
                    a_s[:, sl, :], x_ref[sl], _drop_strip(do_ref, drop_out_kind, sl),
                    o_wo, o_wg, o_v3,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_drop=has_drop_out, drop_kind=drop_out_kind, residual_add=True,
                    dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                return None

            jax.lax.fori_loop(0, n_strips, _out_re_s3, None)

        i_wa, i_wb = i_wa_ref[...], i_wb_ref[...]
        i_wo, i_wg = i_wo_ref[...], i_wg_ref[...]
        i_v1, i_v3 = i_v1_ref[...], i_v3_ref[...]

        # Step B: Incoming fwd (skip S1 when save_ab; skip S2 when save_z).
        if not save_ab:
            if c_mid is not None:
                c_mid.wait()
                c_mid = None

            def _in_re_s1(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                a_t, b_t = _stage1_fwd_tile(
                    mid_s[sl], m_ref[sl], i_wa, i_wb, i_v1,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                a_s[:, sl, :] = a_t
                b_s[:, sl, :] = b_t
                return None

            jax.lax.fori_loop(0, n_strips, _in_re_s1, None)
            _run_contract_fwd_inplace(
                a_s, b_s, z_s, c=c, eq=eq_in, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )
        elif not save_z:
            c_ai.wait()
            c_bi.wait()
            c_ai = None
            c_bi = None
            _run_contract_fwd_inplace(
                a_s, b_s, z_s, c=c, eq=eq_in, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )
        else:
            c_zi.wait()
            c_zi = None

        if c_mid is not None:
            c_mid.wait()
            c_mid = None

        # Step C: Incoming Stage 3 activation-only bwd -> dz_in in z_s, dx_p1_in in dx_ref.
        # Under save_z, a_in/b_in DMA continues in parallel with Step C!
        def _in_bwd_s3(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            dz_t, dx_p1 = _stage3_bwd_act_tile(
                dy_ref[sl], z_s[:, sl, :], mid_s[sl], _drop_strip(di_ref, drop_in_kind, sl),
                i_wo, i_wg, i_v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop_in, drop_kind=drop_in_kind, residual_add=residual_in,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            z_s[:, sl, :] = dz_t
            dx_ref[sl] = dx_p1
            return None

        jax.lax.fori_loop(0, n_strips, _in_bwd_s3, None)

        if c_ai is not None:
            c_ai.wait()
            c_ai = None
        if c_bi is not None:
            c_bi.wait()
            c_bi = None

        # Step D+E: Incoming Stage 2 bwd + Stage 1 activation-only bwd -> d_mid in dx_ref.
        # Mosaic E2003 forbids non-128-aligned minor-dim VMEM slicing (eq == "ikc,jkc->ijc"
        # reads dz_ref[:, :, sl]); only enable strip-outer B7_alg when Mosaic alignment holds.
        use_b7_in = bool(use_b7 and (eq_in != "ikc,jkc->ijc" or bi % 128 == 0 or interpret))
        use_b7_out = bool(use_b7 and (eq_out != "ikc,jkc->ijc" or bi % 128 == 0 or interpret))
        c_zo = None
        if use_b7_in:
            # Strip-outer fused S2+S1 bwd: accumulate dx_ln across ALL C channels in FP32
            # before a single LN_bwd + residual add (zero quarter-channel cancellation!).
            def _in_bwd_s21_b7(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                _run_contract_bwd_strip_to(
                    z_s, a_s, b_s, da_h, db_h, sl,
                    c=c, eq=eq_in, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk,
                )
                dx_pg_f32 = _stage1_bwd_act_mc_half_b7alg_tile(
                    mid_s[sl], m_ref[sl], a_s[:, sl, :], b_s[:, sl, :],
                    da_h[...], db_h[...], i_wa, i_wb, i_v1,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_mask=has_mask, dot_prec=dot_prec, c=c, bi=bi, n=n,
                    ch=c, return_f32=True,
                )
                dx_ref[sl] = (dx_ref[sl].astype(jnp.float32) + dx_pg_f32).astype(act_dtype)
                return None

            jax.lax.fori_loop(0, n_strips, _in_bwd_s21_b7, None)
            if save_z:
                c_zo = pltpu.make_async_copy(zo_hbm, z_s, sem_z)
                c_zo.start()
        else:
            # Step D: Incoming Stage 2 bwd -> da_in, db_in in a_s, b_s.
            _run_contract_bwd_inplace(
                z_s, a_s, b_s, c=c, eq=eq_in, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )

            # Under save_z, z_s is now dead: overlap z_out HBM read with Step E!
            if save_z:
                c_zo = pltpu.make_async_copy(zo_hbm, z_s, sem_z)
                c_zo.start()

            # Step E: Incoming Stage 1 activation-only bwd -> d_mid in dx_ref.
            def _in_bwd_s1(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                dx_ref[sl] = _stage1_bwd_act_tile(
                    mid_s[sl], m_ref[sl], a_s[:, sl, :], b_s[:, sl, :],
                    dx_ref[sl], i_wa, i_wb, i_v1,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_mask=has_mask, dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                return None

            jax.lax.fori_loop(0, n_strips, _in_bwd_s1, None)

        # mid_s, a_s, b_s are now dead!
        # Step F: Outgoing fwd (skip S1 when save_ab; skip S2 when save_z).
        c_ao = None
        c_bo = None
        if not save_ab:
            def _out_bwd_re_s1(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                a_t, b_t = _stage1_fwd_tile(
                    x_ref[sl], m_ref[sl], o_wa, o_wb, o_v1,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                a_s[:, sl, :] = a_t
                b_s[:, sl, :] = b_t
                return None

            jax.lax.fori_loop(0, n_strips, _out_bwd_re_s1, None)
            _run_contract_fwd_inplace(
                a_s, b_s, z_s, c=c, eq=eq_out, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )
        elif not save_z:
            c_ao = pltpu.make_async_copy(ao_hbm, a_s, sem_a)
            c_bo = pltpu.make_async_copy(bo_hbm, b_s, sem_b)
            c_ao.start()
            c_bo.start()
            c_ao.wait()
            c_bo.wait()
            c_ao = None
            c_bo = None
            _run_contract_fwd_inplace(
                a_s, b_s, z_s, c=c, eq=eq_out, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )
        else:
            # Overlap a_out/b_out HBM reads with Step G!
            c_ao = pltpu.make_async_copy(ao_hbm, a_s, sem_a)
            c_bo = pltpu.make_async_copy(bo_hbm, b_s, sem_b)
            c_ao.start()
            c_bo.start()
            c_zo.wait()
            c_zo = None

        # Step G: Outgoing Stage 3 activation-only bwd reading d_mid from dx_ref -> dz_out in z_s, dx_p1_out in mid_s.
        def _out_bwd_s3(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            dz_t, dx_p1 = _stage3_bwd_act_tile(
                dx_ref[sl], z_s[:, sl, :], x_ref[sl], _drop_strip(do_ref, drop_out_kind, sl),
                o_wo, o_wg, o_v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop_out, drop_kind=drop_out_kind, residual_add=True,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            z_s[:, sl, :] = dz_t
            mid_s[sl] = dx_p1
            return None

        jax.lax.fori_loop(0, n_strips, _out_bwd_s3, None)

        if c_ao is not None:
            c_ao.wait()
            c_ao = None
        if c_bo is not None:
            c_bo.wait()
            c_bo = None

        # Step H+I: Outgoing Stage 2 bwd + Stage 1 activation-only bwd -> final dx in dx_ref.
        if use_b7_out:
            def _out_bwd_s21_b7(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                _run_contract_bwd_strip_to(
                    z_s, a_s, b_s, da_h, db_h, sl,
                    c=c, eq=eq_out, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk,
                )
                dx_pg_f32 = _stage1_bwd_act_mc_half_b7alg_tile(
                    x_ref[sl], m_ref[sl], a_s[:, sl, :], b_s[:, sl, :],
                    da_h[...], db_h[...], o_wa, o_wb, o_v1,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_mask=has_mask, dot_prec=dot_prec, c=c, bi=bi, n=n,
                    ch=c, return_f32=True,
                )
                dx_ref[sl] = (mid_s[sl].astype(jnp.float32) + dx_pg_f32).astype(act_dtype)
                return None

            jax.lax.fori_loop(0, n_strips, _out_bwd_s21_b7, None)
        else:
            # Step H: Outgoing Stage 2 bwd -> da_out, db_out in a_s, b_s.
            _run_contract_bwd_inplace(
                z_s, a_s, b_s, c=c, eq=eq_out, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )

            # Step I: Outgoing Stage 1 activation-only bwd -> final dx in dx_ref.
            def _out_bwd_s1(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                dx_ref[sl] = _stage1_bwd_act_tile(
                    x_ref[sl], m_ref[sl], a_s[:, sl, :], b_s[:, sl, :],
                    mid_s[sl], o_wa, o_wb, o_v1,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_mask=has_mask, dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                return None

            jax.lax.fori_loop(0, n_strips, _out_bwd_s1, None)

    if is_batched:
        tail_mm = mm[1 + n_saved :]
        common_in_specs_tail = [
            _maybe_batched_spec(pl, (n, n), tail_mm[0]),
            _maybe_batched_spec(pl, (n, n, c), tail_mm[1], single_buffer=True),
            _drop_block_spec_batched(pl, drop_out_kind, n, c, tail_mm[2]),
            _drop_block_spec_batched(pl, drop_in_kind, n, c, tail_mm[3]),
            _maybe_batched_spec(pl, (c, 2 * c), tail_mm[4]),
            _maybe_batched_spec(pl, (c, 2 * c), tail_mm[5]),
            _maybe_batched_spec(pl, (c, c), tail_mm[6]),
            _maybe_batched_spec(pl, (c, c), tail_mm[7]),
            _maybe_batched_spec(pl, (8, c), tail_mm[8]),
            _maybe_batched_spec(pl, (8, c), tail_mm[9]),
            _maybe_batched_spec(pl, (c, 2 * c), tail_mm[10]),
            _maybe_batched_spec(pl, (c, 2 * c), tail_mm[11]),
            _maybe_batched_spec(pl, (c, c), tail_mm[12]),
            _maybe_batched_spec(pl, (c, c), tail_mm[13]),
            _maybe_batched_spec(pl, (8, c), tail_mm[14]),
            _maybe_batched_spec(pl, (8, c), tail_mm[15]),
        ]
        in_specs = [
            _maybe_batched_spec(pl, (n, n, c), mm[0], single_buffer=True),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_saved)],
            *common_in_specs_tail,
        ]
    else:
        common_in_specs_tail = [
            pl.BlockSpec((n, n), lambda _: (0, 0)),
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            _drop_block_spec(pl, drop_out_kind, n, n, c, lambda _: (0, 0, 0)),
            _drop_block_spec(pl, drop_in_kind, n, n, c, lambda _: (0, 0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
        ]
        in_specs = [
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_saved)],
            *common_in_specs_tail,
        ]
    scratch = [
        pltpu.VMEM((n, n, c), act_dtype),  # mid_s / work_s
        pltpu.VMEM((c, n, n), act_dtype),  # a_s
        pltpu.VMEM((c, n, n), act_dtype),  # b_s
        pltpu.VMEM((c, n, n), act_dtype),  # z_s
    ]
    if use_b7:
        scratch.extend([
            pltpu.VMEM((c, bi, n), act_dtype),  # da_strip
            pltpu.VMEM((c, bi, n), act_dtype),  # db_strip
        ])
    scratch.extend([pltpu.SemaphoreType.DMA] * n_sems)

    def kernel(*refs):
        x_ref = refs[0]
        saved_refs = refs[1 : 1 + n_saved]
        tail_refs = refs[1 + n_saved : 1 + n_saved + 16]
        dx_ref = refs[1 + n_saved + 16]
        mid_s, a_s, b_s, z_s = refs[1 + n_saved + 17 : 1 + n_saved + 21]
        if use_b7:
            da_h, db_h = refs[1 + n_saved + 21 : 1 + n_saved + 23]
            raw_sems = refs[1 + n_saved + 23 :]
        else:
            da_h = db_h = None
            raw_sems = refs[1 + n_saved + 21 :]
        _run_bwd(
            x_ref, saved_refs, *tail_refs, dx_ref, mid_s, a_s, b_s, z_s, da_h, db_h,
            _unpack_sems(raw_sems),
        )

    b_sfx = f"_b{b_eff}" if is_batched else ""
    cb_sfx = f"_cb{int(c_blk)}" if int(c_blk) > 1 else ""
    b7_sfx = "_b7" if use_b7 else ""
    kname = (
        f"tc2_trimul_outin_bwd_act_n{n}_bi{bi}{b_sfx}{cb_sfx}{b7_sfx}"
        if save_mode == "none"
        else f"tc2_trimul_outin_bwd_act_{save_mode}_n{n}_bi{bi}{b_sfx}{cb_sfx}{b7_sfx}"
    )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((b_eff, n, n, c) if is_batched else (n, n, c), act_dtype),
        grid=(b_eff,) if is_batched else (1,),
        in_specs=in_specs,
        out_specs=_maybe_batched_spec(pl, (n, n, c), is_batched, single_buffer=is_batched),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


# ---------------------------------------------------------------------------
# 2-Core Megacore Channel-Split S1+S2 + Row-Split S3 (v5p B=1, N<=192)
# ---------------------------------------------------------------------------


def _pack_mc2_params(w_a: jax.Array, w_b: jax.Array, vec1: jax.Array, c: int):
    """Split ``w_a, w_b [C, 2C]`` and ``vec1 [8, C]`` across 2 Megacore channel halves (zero scatter)."""
    ch = c // 2
    wa_mc = jnp.stack([
        jnp.concatenate([w_a[:, :ch], w_a[:, c : c + ch]], axis=1),
        jnp.concatenate([w_a[:, ch:c], w_a[:, c + ch : 2 * c]], axis=1),
    ], axis=0)
    wb_mc = jnp.stack([
        jnp.concatenate([w_b[:, :ch], w_b[:, c : c + ch]], axis=1),
        jnp.concatenate([w_b[:, ch:c], w_b[:, c + ch : 2 * c]], axis=1),
    ], axis=0)
    z = jnp.zeros((4, ch), dtype=vec1.dtype)
    tail = vec1[4:]
    v0 = jnp.concatenate([jnp.concatenate([vec1[:4, :ch], z], axis=1), tail], axis=0)
    v1 = jnp.concatenate([jnp.concatenate([vec1[:4, ch:], z], axis=1), tail], axis=0)
    v1_mc = jnp.stack([v0, v1], axis=0)
    return wa_mc, wb_mc, v1_mc


def _stage1_fwd_mc_half_tile(
    x_3d_in, mask_2d, wa_h, wb_h, vec_h,
    *, act_dtype, eps32: float, fast_var: bool, has_mask: bool, dot_prec, c: int, bi: int, n: int,
):
    ch = c // 2
    x_3d = x_3d_in.astype(jnp.float32)
    xhat, _, _ = _ln_stats_f32(x_3d, eps32, fast_var)
    x_ln_2d = (xhat * vec_h[4:5][None, :, :] + vec_h[5:6][None, :, :]).astype(act_dtype).reshape((bi * n, c))
    m_3d = mask_2d.astype(jnp.float32)[..., None] if has_mask else None

    pg_a = jnp.dot(x_ln_2d, wa_h, precision=dot_prec, preferred_element_type=jnp.float32)
    a_3d = (pg_a[:, :ch] + vec_h[0:1, :ch]).reshape((bi, n, ch)) * jax.nn.sigmoid(
        (pg_a[:, ch:] + vec_h[2:3, :ch]).reshape((bi, n, ch))
    )
    if m_3d is not None:
        a_3d = a_3d * m_3d
    a_t = jnp.transpose(a_3d.astype(act_dtype), (2, 0, 1))

    pg_b = jnp.dot(x_ln_2d, wb_h, precision=dot_prec, preferred_element_type=jnp.float32)
    b_3d = (pg_b[:, :ch] + vec_h[1:2, :ch]).reshape((bi, n, ch)) * jax.nn.sigmoid(
        (pg_b[:, ch:] + vec_h[3:4, :ch]).reshape((bi, n, ch))
    )
    if m_3d is not None:
        b_3d = b_3d * m_3d
    b_t = jnp.transpose(b_3d.astype(act_dtype), (2, 0, 1))
    return a_t, b_t


def _stage1_bwd_act_mc_half_b7alg_tile(
    x_3d_in, mask_2d, a_t_h, b_t_h, da_t_h, db_t_h, wa_h, wb_h, vec_h,
    *, act_dtype, eps32: float, fast_var: bool, has_mask: bool, dot_prec, c: int, bi: int, n: int,
    ch: int | None = None, return_f32: bool = False,
):
    """Algebraic B7_alg Stage-1 backward slice tile (recomputes ONLY gates ``g_a, g_b``).

    With ``a = p_a * s_a * m`` and ``b = p_b * s_b * m`` already resident in VMEM:
      ``dp_a = da * s_a * m``, ``dg_a = da * a * (1 - s_a)``
      ``dp_b = db * s_b * m``, ``dg_b = db * b * (1 - s_b)``
    Fuses ``[w_ag_h, w_bg_h]`` (``[C, 2*ch]``) and ``[wa_h, wb_h].T`` (``[4*ch, C]``) to cut
    S1 backward FLOPs by 25% (8 -> 6 MXU tile-equivalents) and ``dot_general``s 4 -> 2.
    """
    ch_i = (c // 2) if ch is None else int(ch)
    bn = bi * n
    x_3d = x_3d_in.astype(jnp.float32)
    xhat, rstd, dv_mask = _ln_stats_f32(x_3d, eps32, fast_var)
    ln_s = vec_h[4:5]
    ln_o = vec_h[5:6]
    x_ln_2d = (xhat * ln_s[None, :, :] + ln_o[None, :, :]).astype(act_dtype).reshape((bn, c))
    m_3d = mask_2d.astype(jnp.float32)[..., None] if has_mask else None

    w_g_ab = jnp.concatenate([wa_h[:, ch_i:], wb_h[:, ch_i:]], axis=1)
    g_ab = jnp.dot(x_ln_2d, w_g_ab, precision=dot_prec, preferred_element_type=jnp.float32)
    s_a_3d = jax.nn.sigmoid((g_ab[:, :ch_i] + vec_h[2:3, :ch_i]).reshape((bi, n, ch_i)))
    s_b_3d = jax.nn.sigmoid((g_ab[:, ch_i:] + vec_h[3:4, :ch_i]).reshape((bi, n, ch_i)))

    a_3d = jnp.transpose(a_t_h, (1, 2, 0)).astype(jnp.float32)
    b_3d = jnp.transpose(b_t_h, (1, 2, 0)).astype(jnp.float32)
    da_3d = jnp.transpose(da_t_h, (1, 2, 0)).astype(jnp.float32)
    db_3d = jnp.transpose(db_t_h, (1, 2, 0)).astype(jnp.float32)

    if m_3d is not None:
        dp_a = da_3d * s_a_3d * m_3d
        dp_b = db_3d * s_b_3d * m_3d
    else:
        dp_a = da_3d * s_a_3d
        dp_b = db_3d * s_b_3d
    dg_a = da_3d * a_3d * (1.0 - s_a_3d)
    dg_b = db_3d * b_3d * (1.0 - s_b_3d)

    dpg_ab = jnp.concatenate(
        [dp_a.reshape((bn, ch_i)), dg_a.reshape((bn, ch_i)), dp_b.reshape((bn, ch_i)), dg_b.reshape((bn, ch_i))],
        axis=1,
    ).astype(act_dtype)
    w_ab_t = jnp.concatenate([wa_h, wb_h], axis=1).T
    d_xln_2d = jnp.dot(dpg_ab, w_ab_t, precision=dot_prec, preferred_element_type=jnp.float32)
    dx_f32 = _ln_bwd_act_core_f32(d_xln_2d.reshape((bi, n, c)), xhat, rstd, dv_mask, ln_s)
    return dx_f32 if return_f32 else dx_f32.astype(act_dtype)


def _stage1_bwd_act_mc_half_tile(
    x_3d_in, mask_2d, da_t_h, db_t_h, wa_h, wb_h, vec_h,
    *, act_dtype, eps32: float, fast_var: bool, has_mask: bool, dot_prec, c: int, bi: int, n: int,
):
    ch = c // 2
    bn = bi * n
    x_3d = x_3d_in.astype(jnp.float32)
    xhat, rstd, dv_mask = _ln_stats_f32(x_3d, eps32, fast_var)
    ln_s = vec_h[4:5]
    ln_o = vec_h[5:6]
    x_ln_2d = (xhat * ln_s[None, :, :] + ln_o[None, :, :]).astype(act_dtype).reshape((bn, c))
    m_3d = mask_2d.astype(jnp.float32)[..., None] if has_mask else None

    pg_a = jnp.dot(x_ln_2d, wa_h, precision=dot_prec, preferred_element_type=jnp.float32)
    p_a_3d = (pg_a[:, :ch] + vec_h[0:1, :ch]).reshape((bi, n, ch))
    s_a_3d = jax.nn.sigmoid((pg_a[:, ch:] + vec_h[2:3, :ch]).reshape((bi, n, ch)))
    da_3d = jnp.transpose(da_t_h, (1, 2, 0)).astype(jnp.float32)
    if m_3d is not None:
        dp_a = da_3d * s_a_3d * m_3d
        dg_a = da_3d * p_a_3d * m_3d * s_a_3d * (1.0 - s_a_3d)
    else:
        dp_a = da_3d * s_a_3d
        dg_a = da_3d * p_a_3d * s_a_3d * (1.0 - s_a_3d)
    dpg_a = jnp.concatenate([dp_a.reshape((bn, ch)), dg_a.reshape((bn, ch))], axis=1).astype(act_dtype)
    d_xln_2d = jnp.dot(dpg_a, wa_h.T, precision=dot_prec, preferred_element_type=jnp.float32)

    pg_b = jnp.dot(x_ln_2d, wb_h, precision=dot_prec, preferred_element_type=jnp.float32)
    p_b_3d = (pg_b[:, :ch] + vec_h[1:2, :ch]).reshape((bi, n, ch))
    s_b_3d = jax.nn.sigmoid((pg_b[:, ch:] + vec_h[3:4, :ch]).reshape((bi, n, ch)))
    db_3d = jnp.transpose(db_t_h, (1, 2, 0)).astype(jnp.float32)
    if m_3d is not None:
        dp_b = db_3d * s_b_3d * m_3d
        dg_b = db_3d * p_b_3d * m_3d * s_b_3d * (1.0 - s_b_3d)
    else:
        dp_b = db_3d * s_b_3d
        dg_b = db_3d * p_b_3d * s_b_3d * (1.0 - s_b_3d)
    dpg_b = jnp.concatenate([dp_b.reshape((bn, ch)), dg_b.reshape((bn, ch))], axis=1).astype(act_dtype)
    d_xln_2d = d_xln_2d + jnp.dot(dpg_b, wb_h.T, precision=dot_prec, preferred_element_type=jnp.float32)
    return _ln_bwd_act_core_f32(d_xln_2d.reshape((bi, n, c)), xhat, rstd, dv_mask, ln_s).astype(act_dtype)


@functools.lru_cache(maxsize=64)
def _cached_mc2_s12_fwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq: str, eps32: float, fast_var: bool, has_mask: bool, save_ab: bool,
    c_blk: int, interpret: bool, tag: str,
):
    """2-core Megacore channel-split ``S1 + S2`` keeping ``a_s, b_s [C/2, N, N]`` in VMEM."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    c_half = c // 2
    n_strips = n // bi
    dot_prec = _dot_prec(act_dtype)

    def kernel(*refs):
        x_ref, m_ref, wa_mc_ref, wb_mc_ref, v1_mc_ref, z_ref = refs[:6]
        if save_ab:
            a_hbm, b_hbm, a_s, b_s, sem_a, sem_b = refs[6:12]
        else:
            a_hbm = b_hbm = sem_a = sem_b = None
            a_s, b_s = refs[6:8]

        p = pl.program_id(0)
        wa_h, wb_h, v1_h = wa_mc_ref[...], wb_mc_ref[...], v1_mc_ref[...]

        def _s1_body(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            a_t, b_t = _stage1_fwd_mc_half_tile(
                x_ref[sl], m_ref[sl], wa_h, wb_h, v1_h,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            a_s[:, sl, :] = a_t
            b_s[:, sl, :] = b_t
            return None

        jax.lax.fori_loop(0, n_strips, _s1_body, None)

        c_a = c_b = None
        if save_ab:
            c_sl = pl.ds(p * c_half, c_half)
            # S2 writes directly into z_ref, so a_s/b_s stay read-only and DMA overlaps 100% with S2.
            c_a = pltpu.make_async_copy(a_s, a_hbm.at[c_sl], sem_a)
            c_b = pltpu.make_async_copy(b_s, b_hbm.at[c_sl], sem_b)
            c_a.start()
            c_b.start()

        _run_contract_fwd_inplace(
            a_s, b_s, z_ref, c=c_half, eq=eq, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
        )
        if c_a is not None:
            c_a.wait()
        if c_b is not None:
            c_b.wait()

    in_specs = [
        pl.BlockSpec((n, n, c), lambda p: (0, 0, 0), pipeline_mode=pl.Buffered(buffer_count=1)),
        pl.BlockSpec((n, n), lambda p: (0, 0)),
        pl.BlockSpec((None, c, c), lambda p: (p, 0, 0)),
        pl.BlockSpec((None, c, c), lambda p: (p, 0, 0)),
        pl.BlockSpec((None, 8, c), lambda p: (p, 0, 0)),
    ]
    z_spec = pl.BlockSpec((c_half, n, n), lambda p: (p, 0, 0), pipeline_mode=pl.Buffered(buffer_count=1))
    if save_ab:
        out_shape = (
            jax.ShapeDtypeStruct((c, n, n), act_dtype),
            jax.ShapeDtypeStruct((c, n, n), act_dtype),
            jax.ShapeDtypeStruct((c, n, n), act_dtype),
        )
        out_specs = [z_spec, pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.HBM)]
        scratch = [
            pltpu.VMEM((c_half, n, n), act_dtype),
            pltpu.VMEM((c_half, n, n), act_dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ]
    else:
        out_shape = jax.ShapeDtypeStruct((c, n, n), act_dtype)
        out_specs = z_spec
        scratch = [
            pltpu.VMEM((c_half, n, n), act_dtype),
            pltpu.VMEM((c_half, n, n), act_dtype),
        ]

    cb_sfx = f"_cb{int(c_blk)}" if int(c_blk) > 1 else ""
    ab_sfx = "_ab" if save_ab else ""
    call = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=(2,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mc2_s12_fwd_{tag}{ab_sfx}_n{n}_bi{bi}{cb_sfx}",
    )
    return jax.custom_batching.sequential_vmap(call) if save_ab else call


@functools.lru_cache(maxsize=64)
def _cached_mc2_s3_fwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, interpret: bool, tag: str,
):
    """2-core Megacore row-split Stage 3 forward (``grid=(N // bi,)`` parallel)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = n // bi
    dot_prec = _dot_prec(act_dtype)

    def kernel(z_ref, x_ref, ds_ref, wo_ref, wg_ref, v3_ref, y_ref):
        y_ref[...] = _stage3_fwd_tile(
            z_ref[...], x_ref[...], ds_ref[...], wo_ref[...], wg_ref[...], v3_ref[...],
            act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
            has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
            dot_prec=dot_prec, c=c, bi=bi, n=n,
        )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((c, bi, n), lambda ii: (0, ii, 0)),
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
            _drop_block_spec(pl, drop_kind, bi, n, c, lambda ii: (ii, 0, 0)),
            pl.BlockSpec((c, c), lambda ii: (0, 0)),
            pl.BlockSpec((c, c), lambda ii: (0, 0)),
            pl.BlockSpec((8, c), lambda ii: (0, 0)),
        ],
        out_specs=pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mc2_s3_fwd_{tag}_n{n}_bi{bi}",
    )


@functools.lru_cache(maxsize=64)
def _cached_mc2_s3_bwd_act_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, interpret: bool, tag: str,
):
    """2-core Megacore row-split Stage 3 activation-only backward (``grid=(N // bi,)`` parallel)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = n // bi
    dot_prec = _dot_prec(act_dtype)

    def kernel(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, v3_ref, dz_ref, dx_p1_ref):
        dz_t, dx_p1 = _stage3_bwd_act_tile(
            dy_ref[...], z_ref[...], x_ref[...], ds_ref[...], wo_ref[...], wg_ref[...], v3_ref[...],
            act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
            has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
            dot_prec=dot_prec, c=c, bi=bi, n=n,
        )
        dz_ref[...] = dz_t
        dx_p1_ref[...] = dx_p1

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((c, n, n), act_dtype),
            jax.ShapeDtypeStruct((n, n, c), act_dtype),
        ),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
            pl.BlockSpec((c, bi, n), lambda ii: (0, ii, 0)),
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
            _drop_block_spec(pl, drop_kind, bi, n, c, lambda ii: (ii, 0, 0)),
            pl.BlockSpec((c, c), lambda ii: (0, 0)),
            pl.BlockSpec((c, c), lambda ii: (0, 0)),
            pl.BlockSpec((8, c), lambda ii: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((c, bi, n), lambda ii: (0, ii, 0)),
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mc2_s3_bwd_act_{tag}_n{n}_bi{bi}",
    )


@functools.lru_cache(maxsize=64)
def _cached_mc2_s21_bwd_act_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq: str, eps32: float, fast_var: bool, has_mask: bool, save_ab: bool,
    c_blk: int, interpret: bool, tag: str, b7_alg: bool = False,
):
    """2-core Megacore channel-split ``S2 + S1`` bwd_act returning ``dx_part [2, N, N, C]``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    c_half = c // 2
    n_strips = n // bi
    use_b7 = bool(b7_alg and c % 2 == 0 and (eq != "ikc,jkc->ijc" or bi % 128 == 0 or interpret))
    dot_prec = _dot_prec(act_dtype)

    def kernel(*refs):
        x_ref, m_ref, dz_ref = refs[:3]
        idx = 3
        a_hbm = refs[idx] if save_ab else None
        b_hbm = refs[idx + 1] if save_ab else None
        idx += 2 if save_ab else 0
        wa_mc_ref, wb_mc_ref, v1_mc_ref, dx_part_ref, a_s, b_s = refs[idx : idx + 6]
        idx += 6
        if use_b7:
            da_s, db_s = refs[idx : idx + 2]
            idx += 2
        else:
            da_s = db_s = None
        sem_a, sem_b = refs[idx : idx + 2] if save_ab else (None, None)

        p = pl.program_id(0)
        wa_h, wb_h, v1_h = wa_mc_ref[...], wb_mc_ref[...], v1_mc_ref[...]

        if save_ab:
            c_sl = pl.ds(p * c_half, c_half)
            ca = pltpu.make_async_copy(a_hbm.at[c_sl], a_s, sem_a)
            cb = pltpu.make_async_copy(b_hbm.at[c_sl], b_s, sem_b)
            ca.start()
            cb.start()
            ca.wait()
            cb.wait()
        else:
            def _re_s1(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                a_t, b_t = _stage1_fwd_mc_half_tile(
                    x_ref[sl], m_ref[sl], wa_h, wb_h, v1_h,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                a_s[:, sl, :] = a_t
                b_s[:, sl, :] = b_t
                return None

            jax.lax.fori_loop(0, n_strips, _re_s1, None)

        if use_b7:
            # Strip-outer fused S2+S1 bwd: accumulate all C/2 channels per core in FP32
            # before a single LN_bwd (matches pre-B7_alg Megacore FP32/LN structure with zero cancellation).
            def _bwd_s21_b7(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                _run_contract_bwd_strip_to(
                    dz_ref, a_s, b_s, da_s, db_s, sl,
                    c=c_half, eq=eq, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk,
                )
                dx_part_ref[sl] = _stage1_bwd_act_mc_half_b7alg_tile(
                    x_ref[sl], m_ref[sl], a_s[:, sl, :], b_s[:, sl, :],
                    da_s[...], db_s[...], wa_h, wb_h, v1_h,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n, ch=c_half,
                )
                return None

            jax.lax.fori_loop(0, n_strips, _bwd_s21_b7, None)
        else:
            _run_contract_bwd_inplace(
                dz_ref, a_s, b_s, c=c_half, eq=eq, dot_prec=dot_prec, act_dtype=act_dtype, c_blk=c_blk
            )

            def _bwd_s1(s_idx, _):
                sl = pl.ds(s_idx * bi, bi)
                dx_part_ref[sl] = _stage1_bwd_act_mc_half_tile(
                    x_ref[sl], m_ref[sl], a_s[:, sl, :], b_s[:, sl, :], wa_h, wb_h, v1_h,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n,
                )
                return None

            jax.lax.fori_loop(0, n_strips, _bwd_s1, None)

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((n, n, c), lambda p: (0, 0, 0), pipeline_mode=pl.Buffered(buffer_count=1)),
        pl.BlockSpec((n, n), lambda p: (0, 0)),
        pl.BlockSpec((c_half, n, n), lambda p: (p, 0, 0), pipeline_mode=pl.Buffered(buffer_count=1)),
    ]
    if save_ab:
        in_specs.extend([
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ])
    in_specs.extend([
        pl.BlockSpec((None, c, c), lambda p: (p, 0, 0)),
        pl.BlockSpec((None, c, c), lambda p: (p, 0, 0)),
        pl.BlockSpec((None, 8, c), lambda p: (p, 0, 0)),
    ])
    scratch = [
        pltpu.VMEM((c_half, n, n), act_dtype),
        pltpu.VMEM((c_half, n, n), act_dtype),
    ]
    if use_b7:
        scratch.extend([
            pltpu.VMEM((c_half, bi, n), act_dtype),
            pltpu.VMEM((c_half, bi, n), act_dtype),
        ])
    if save_ab:
        scratch.extend([pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA])

    cb_sfx = f"_cb{int(c_blk)}" if int(c_blk) > 1 else ""
    ab_sfx = "_ab" if save_ab else ""
    b7_sfx = "_b7" if use_b7 else ""
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((2, n, n, c), act_dtype),
        grid=(2,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(
            (None, n, n, c), lambda p: (p, 0, 0, 0), pipeline_mode=pl.Buffered(buffer_count=1)
        ),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mc2_s21_bwd_act_{tag}{ab_sfx}_n{n}_bi{bi}{cb_sfx}{b7_sfx}",
    )
    return jax.custom_batching.sequential_vmap(call) if save_ab else call


@functools.lru_cache(maxsize=64)
def _cached_out_in_fwd_jaxpr(
    cfg_key: tuple,
    avals_key: tuple[tuple[tuple[int, ...], jnp.dtype], ...],
    batch_b: int | None,
    mapped_mask: tuple[bool, ...],
):
    cfg_args = cfg_key[:17]
    c_blk = int(cfg_key[17]) if len(cfg_key) > 17 else 1
    call = _cached_out_in_fwd_call(*cfg_args, batch_b=batch_b, mapped_mask=mapped_mask, c_blk=c_blk)
    save_mode = cfg_key[15]
    wrap = (lambda *xs: (call(*xs),)) if save_mode == "none" else (lambda *xs: call(*xs))
    specs = [jax.ShapeDtypeStruct(sh, dt) for sh, dt in avals_key]
    return jax.make_jaxpr(wrap)(*specs)


@functools.lru_cache(maxsize=64)
def _cached_out_in_bwd_jaxpr(
    cfg_key: tuple,
    avals_key: tuple[tuple[tuple[int, ...], jnp.dtype], ...],
    batch_b: int | None,
    mapped_mask: tuple[bool, ...],
):
    cfg_args = cfg_key[:17]
    c_blk = int(cfg_key[17]) if len(cfg_key) > 17 else 1
    b7_alg = bool(cfg_key[18]) if len(cfg_key) > 18 else False
    call = _cached_out_in_bwd_call(
        *cfg_args, batch_b=batch_b, mapped_mask=mapped_mask, c_blk=c_blk, b7_alg=b7_alg
    )
    specs = [jax.ShapeDtypeStruct(sh, dt) for sh, dt in avals_key]
    return jax.make_jaxpr(call)(*specs)


_trimul_outin_fwd_p = jec.Primitive("tc2_trimul_outin_fwd")
_trimul_outin_fwd_p.multiple_results = True
_trimul_outin_bwd_p = jec.Primitive("tc2_trimul_outin_bwd_act")
_trimul_outin_bwd_p.multiple_results = False


def _trimul_outin_fwd_impl(*args, call_jaxpr, cfg_key, batch_b, mapped_mask):
    return jax.core.eval_jaxpr(call_jaxpr.jaxpr, call_jaxpr.consts, *args)


def _trimul_outin_fwd_abstract(*args, call_jaxpr, cfg_key, batch_b, mapped_mask):
    return [v.aval for v in call_jaxpr.jaxpr.outvars]


def _trimul_outin_fwd_lowering(ctx, *args, call_jaxpr, cfg_key, batch_b, mapped_mask):
    if call_jaxpr.consts:
        raise ValueError("Unexpected closed-over constants in _trimul_outin_fwd_p jaxpr")
    out, tokens = mlir.jaxpr_subcomp(
        ctx.module_context,
        call_jaxpr.jaxpr,
        ctx.name_stack,
        ctx.tokens_in,
        (),
        *args,
        dim_var_values=ctx.dim_var_values,
        const_lowering=ctx.const_lowering,
        outer_traceback=None,
    )
    ctx.set_tokens_out(tokens)
    return out


def _trimul_outin_fwd_batch(args, bdims, *, call_jaxpr, cfg_key, batch_b, mapped_mask):
    if batch_b is not None:
        raise NotImplementedError("Nested vmap over already-batched resident TriMul is unsupported")
    axis_size = next(int(a.shape[d]) for a, d in zip(args, bdims) if _is_batch_mapped(d))
    is_mapped = tuple(_is_batch_mapped(d) for d in bdims)
    moved = [
        batching.moveaxis(a, d, 0) if m else a
        for a, d, m in zip(args, bdims, is_mapped)
    ]
    if axis_size == 1:
        sq = [a[0] if m else a for a, m in zip(moved, is_mapped)]
        out = _trimul_outin_fwd_p.bind(
            *sq, call_jaxpr=call_jaxpr, cfg_key=cfg_key, batch_b=None, mapped_mask=mapped_mask
        )
        return [o[None] for o in out], [0] * len(out)
    avals_key = tuple((tuple(int(s) for s in a.shape), a.dtype) for a in moved)
    b_jaxpr = _cached_out_in_fwd_jaxpr(cfg_key, avals_key, axis_size, is_mapped)
    out = _trimul_outin_fwd_p.bind(
        *moved, call_jaxpr=b_jaxpr, cfg_key=cfg_key, batch_b=axis_size, mapped_mask=is_mapped
    )
    return out, [0] * len(out)


def _trimul_outin_dce_rule(used_outs, eqn):
    # Allow JAX remat/DCE to drop completely unused calls (prevents duplicate dead
    # tc2_trimul_outin_fwd nodes inside remat2 when checkpoint_name residuals are saved).
    if not any(used_outs):
        return [False] * len(eqn.invars), None
    return [True] * len(eqn.invars), eqn


_trimul_outin_fwd_p.def_impl(_trimul_outin_fwd_impl)
_trimul_outin_fwd_p.def_abstract_eval(_trimul_outin_fwd_abstract)
mlir.register_lowering(_trimul_outin_fwd_p, _trimul_outin_fwd_lowering)
batching.primitive_batchers[_trimul_outin_fwd_p] = _trimul_outin_fwd_batch
pe.dce_rules[_trimul_outin_fwd_p] = _trimul_outin_dce_rule


def _trimul_outin_bwd_impl(*args, call_jaxpr, cfg_key, batch_b, mapped_mask):
    return jax.core.eval_jaxpr(call_jaxpr.jaxpr, call_jaxpr.consts, *args)[0]


def _trimul_outin_bwd_abstract(*args, call_jaxpr, cfg_key, batch_b, mapped_mask):
    return call_jaxpr.jaxpr.outvars[0].aval


def _trimul_outin_bwd_lowering(ctx, *args, call_jaxpr, cfg_key, batch_b, mapped_mask):
    if call_jaxpr.consts:
        raise ValueError("Unexpected closed-over constants in _trimul_outin_bwd_p jaxpr")
    out, tokens = mlir.jaxpr_subcomp(
        ctx.module_context,
        call_jaxpr.jaxpr,
        ctx.name_stack,
        ctx.tokens_in,
        (),
        *args,
        dim_var_values=ctx.dim_var_values,
        const_lowering=ctx.const_lowering,
        outer_traceback=None,
    )
    ctx.set_tokens_out(tokens)
    return out


def _trimul_outin_bwd_batch(args, bdims, *, call_jaxpr, cfg_key, batch_b, mapped_mask):
    if batch_b is not None:
        raise NotImplementedError("Nested vmap over already-batched resident TriMul backward is unsupported")
    axis_size = next(int(a.shape[d]) for a, d in zip(args, bdims) if _is_batch_mapped(d))
    is_mapped = tuple(_is_batch_mapped(d) for d in bdims)
    moved = [
        batching.moveaxis(a, d, 0) if m else a
        for a, d, m in zip(args, bdims, is_mapped)
    ]
    if axis_size == 1:
        sq = [a[0] if m else a for a, m in zip(moved, is_mapped)]
        out = _trimul_outin_bwd_p.bind(
            *sq, call_jaxpr=call_jaxpr, cfg_key=cfg_key, batch_b=None, mapped_mask=mapped_mask
        )
        return out[None], 0
    avals_key = tuple((tuple(int(s) for s in a.shape), a.dtype) for a in moved)
    b_jaxpr = _cached_out_in_bwd_jaxpr(cfg_key, avals_key, axis_size, is_mapped)
    out = _trimul_outin_bwd_p.bind(
        *moved, call_jaxpr=b_jaxpr, cfg_key=cfg_key, batch_b=axis_size, mapped_mask=is_mapped
    )
    return out, 0


_trimul_outin_bwd_p.def_impl(_trimul_outin_bwd_impl)
_trimul_outin_bwd_p.def_abstract_eval(_trimul_outin_bwd_abstract)
mlir.register_lowering(_trimul_outin_bwd_p, _trimul_outin_bwd_lowering)
batching.primitive_batchers[_trimul_outin_bwd_p] = _trimul_outin_bwd_batch
pe.dce_rules[_trimul_outin_bwd_p] = _trimul_outin_dce_rule


def pallas_trimul_out_in_resident_n192(
    x: jax.Array,
    # Outgoing TriMul parameters (10 arrays)
    out_w_pg4: jax.Array,
    out_b_pg4: jax.Array,
    out_ln_in_scale: jax.Array,
    out_ln_in_offset: jax.Array,
    out_ln_center_scale: jax.Array,
    out_ln_center_offset: jax.Array,
    out_w_out: jax.Array,
    out_b_out: jax.Array,
    out_w_g: jax.Array,
    out_b_g: jax.Array,
    # Incoming TriMul parameters (10 arrays)
    in_w_pg4: jax.Array,
    in_b_pg4: jax.Array,
    in_ln_in_scale: jax.Array,
    in_ln_in_offset: jax.Array,
    in_ln_center_scale: jax.Array,
    in_ln_center_offset: jax.Array,
    in_w_out: jax.Array,
    in_b_out: jax.Array,
    in_w_g: jax.Array,
    in_b_g: jax.Array,
    *,
    pair_mask: jax.Array | None = None,
    drop_out: jax.Array | None = None,
    drop_in: jax.Array | None = None,
    eq_out: str = "ikc,jkc->ijc",
    eq_in: str = "kjc,kic->ijc",
    residual_in: bool = True,
    save_mid: bool | None = None,
    save_mode: str | None = None,
    need_saved: bool = True,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    interpret: bool | None = None,
    bi_fwd: int | None = None,
    bi_bwd: int | None = None,
    vmem_bytes: int | None = None,
    num_cores: int | None = None,
    c_blk: int | None = None,
    b7_alg: bool | None = None,
) -> jax.Array:
    """Paired VMEM-resident ``TriMul_out -> Drop -> Res -> LN -> TriMul_in`` (``N <= 192``).

    Preserves exact BF16 rounding at the intermediate boundary
    ``pair_mid = (x + drop_out * out_delta).astype(x.dtype)`` and accepts caller-supplied
    ``drop_out`` and ``drop_in`` masks so upstream JAX PRNG state stays identical.

    Save tiers (``save_mode``):
      - ``'none'``: 0 GiB extra HBM (recomputes Out twice + In once in bwd).
      - ``'mid'``:  saves ``pair_mid`` in HBM (0.42 GiB / 48 blocks @ N=192).
      - ``'ab'``:   saves ``(pair_mid, a_out, b_out, a_in, b_in)`` in HBM
                    (2.67 GiB padded ``[C,N,N]`` / 48 blocks @ N=192).
      - ``'abz'``:  saves ``(pair_mid, a_out, b_out, a_in, b_in, z_out, z_in)`` in HBM
                    (3.80 GiB padded ``[C,N,N]`` / 48 blocks @ N=192).

    Pass ``num_cores=2`` to opt into the 2-core Megacore channel-split ``S1+S2`` +
    row-split ``S3`` path designed for ``v5p`` ``B=1, N=192`` (``<= 52 MiB/core``).
    Pass ``c_blk`` (e.g., ``1`` scalar 4-way unroll vs ``8`` batched rank-3 contraction)
    for Stage 1 live A/B tuning.

    Forward-only execution (and ``need_saved=False``) always runs the ``save_mode='none'``
    kernel with zero extra HBM writes.
    """
    eq_o = _normalize_equation(eq_out)
    eq_i = _normalize_equation(eq_in)
    eff_mode = resolve_resident_save_mode(save_mode=save_mode, save_mid=save_mid, need_saved=need_saved)
    use_interp = resolve_interpret_mode(interpret)
    n, c = int(x.shape[0]), int(x.shape[2])
    if n > MAX_RESIDENT_PAIR_N:
        raise ValueError(f"Paired resident TriMul supports N <= {MAX_RESIDENT_PAIR_N}, got N={n}")
    if c != TRIMUL_MOSAIC_CHANNELS:
        raise ValueError(f"Paired resident TriMul requires C={TRIMUL_MOSAIC_CHANNELS}, got C={c}")
    _hw_vmem, hw_cores, _hw_mxu, hw_chip = _get_tpu_hw_info()
    eff_cores = _resolve_resident_num_cores(n, num_cores, chip=hw_chip, hw_cores=hw_cores)
    act_dtype = x.dtype
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)
    res_in = bool(residual_in)
    dot_prec = _dot_prec(act_dtype)

    extra_drop = _full_drop_bytes(drop_out, n, c) + _full_drop_bytes(drop_in, n, c)
    eb = 2 if act_dtype == jnp.bfloat16 else 4
    probe_tile_drop = (
        max(_full_drop_tile_bytes(drop_out, n, c, 16), _full_drop_tile_bytes(drop_in, n, c, 16))
        if eff_cores == 2
        else 0
    )
    plan = select_trimul_resident_plan(
        n, c, save_mode=eff_mode, vmem_bytes=vmem_bytes, elem_bytes=eb,
        extra_drop_bytes=extra_drop, extra_drop_tile_bytes=probe_tile_drop,
        num_cores=eff_cores, c_blk=c_blk, b7_alg=b7_alg,
    )
    eff_cb = int(plan.c_blk)
    eff_b7 = bool(plan.b7_alg)
    eff_bi_fwd = int(plan.bi_fwd if bi_fwd is None else bi_fwd)
    eff_bi_bwd = int(plan.bi_bwd if bi_bwd is None else bi_bwd)
    if eff_bi_fwd <= 0 or n % eff_bi_fwd != 0:
        raise ValueError(f"Invalid bi_fwd={eff_bi_fwd} for N={n}")
    if eff_bi_bwd <= 0 or n % eff_bi_bwd != 0:
        raise ValueError(f"Invalid bi_bwd={eff_bi_bwd} for N={n}")
    vlim = int(plan.vmem_limit_bytes)
    if eff_cores == 2:
        if (n // eff_bi_fwd) % 2 != 0 or (n // eff_bi_bwd) % 2 != 0:
            raise ValueError(
                f"2-core Megacore requires even strip counts, got bi_fwd={eff_bi_fwd}, bi_bwd={eff_bi_bwd}, N={n}"
            )
        dt_f = max(
            _full_drop_tile_bytes(drop_out, n, c, eff_bi_fwd),
            _full_drop_tile_bytes(drop_in, n, c, eff_bi_fwd),
        )
        dt_b = max(
            _full_drop_tile_bytes(drop_out, n, c, eff_bi_bwd),
            _full_drop_tile_bytes(drop_in, n, c, eff_bi_bwd),
        )
        est_fwd = max(
            _est_mc2_s12_fwd_vmem_bytes(n, c, eff_bi_fwd, save_mode=eff_mode, elem_bytes=eb, c_blk=eff_cb),
            _est_mc2_s3_vmem_bytes(n, c, eff_bi_fwd, extra_drop_tile_bytes=dt_f, elem_bytes=eb),
        )
        est_bwd = max(
            _est_mc2_s21_bwd_vmem_bytes(
                n, c, eff_bi_bwd, save_mode=eff_mode, elem_bytes=eb, c_blk=eff_cb, b7_alg=eff_b7
            ),
            _est_mc2_s3_vmem_bytes(n, c, eff_bi_bwd, extra_drop_tile_bytes=dt_b, elem_bytes=eb),
        )
    else:
        est_fwd = _est_outin_fwd_vmem_bytes(
            n, c, eff_bi_fwd, save_mode=eff_mode, extra_drop_bytes=extra_drop, elem_bytes=eb, c_blk=eff_cb
        )
        est_bwd = _est_outin_bwd_vmem_bytes(
            n, c, eff_bi_bwd, save_mode=eff_mode, extra_drop_bytes=extra_drop, elem_bytes=eb,
            c_blk=eff_cb, b7_alg=eff_b7,
        )
    if est_fwd > vlim or est_bwd > vlim:
        raise ValueError(
            f"Paired resident TriMul N={n} (num_cores={eff_cores}, bi_fwd={eff_bi_fwd}, bi_bwd={eff_bi_bwd}, "
            f"c_blk={eff_cb}, save_mode={eff_mode}) exceeds vmem_limit={vlim / (1024 ** 2):.1f} MiB "
            f"(est fwd={est_fwd / (1024 ** 2):.1f} MiB, bwd={est_bwd / (1024 ** 2):.1f} MiB)"
        )

    mask_arg, has_mask, mask_is_bool = _canonicalize_mask(pair_mask, n, act_dtype)
    do_arg, do_kind = _canonicalize_drop_scale(drop_out, n, c)
    di_arg, di_kind = _canonicalize_drop_scale(drop_in, n, c)
    has_do = do_kind != "none"
    has_di = di_kind != "none"
    compute_dmask = has_mask and not mask_is_bool

    fwd_nosave_cfg = (
        n, c, eff_bi_fwd, vlim, act_dtype, eq_o, eq_i, eps32, fast_var,
        has_mask, has_do, do_kind, has_di, di_kind, res_in, "none", use_interp, eff_cb,
    )
    fwd_save_cfg = (
        fwd_nosave_cfg
        if eff_mode == "none"
        else (
            n, c, eff_bi_fwd, vlim, act_dtype, eq_o, eq_i, eps32, fast_var,
            has_mask, has_do, do_kind, has_di, di_kind, res_in, eff_mode, use_interp, eff_cb,
        )
    )
    bwd_cfg = (
        n, c, eff_bi_bwd, vlim, act_dtype, eq_o, eq_i, eps32, fast_var,
        has_mask, has_do, do_kind, has_di, di_kind, res_in, eff_mode, use_interp, eff_cb, eff_b7,
    )
    fwd_unmapped = (False,) * 16

    def _pack_pair_params(owpg, obpg, olis, olio, olcs, olco, owo, obo, owg, obg,
                          iwpg, ibpg, ilis, ilio, ilcs, ilco, iwo, ibo, iwg, ibg):
        o_wa, o_wb = _split_w_pg4(owpg, act_dtype)
        o_v1 = _pack_vec(obpg[:c], obpg[c : 2 * c], obpg[2 * c : 3 * c], obpg[3 * c : 4 * c], olis, olio)
        o_v3 = _pack_vec(obo, obg, olcs, olco, olis, olio)
        i_wa, i_wb = _split_w_pg4(iwpg, act_dtype)
        i_v1 = _pack_vec(ibpg[:c], ibpg[c : 2 * c], ibpg[2 * c : 3 * c], ibpg[3 * c : 4 * c], ilis, ilio)
        i_v3 = _pack_vec(ibo, ibg, ilcs, ilco, ilis, ilio)
        return (o_wa, o_wb, owo.astype(act_dtype), owg.astype(act_dtype), o_v1, o_v3,
                i_wa, i_wb, iwo.astype(act_dtype), iwg.astype(act_dtype), i_v1, i_v3)

    save_mid_flag = eff_mode in ("mid", "ab", "abz")
    save_ab_flag = eff_mode in ("ab", "abz")
    save_z_flag = eff_mode == "abz"

    def _mc2_fwd_exec(xx, mk, do, di, packed, *, keep_saved: bool):
        o_wa, o_wb, o_wo, o_wg, o_v1, o_v3, i_wa, i_wb, i_wo, i_wg, i_v1, i_v3 = packed
        do_ab = keep_saved and save_ab_flag
        do_mid = keep_saved and save_mid_flag
        do_z = keep_saved and save_z_flag
        o_wa_mc, o_wb_mc, o_v1_mc = _pack_mc2_params(o_wa, o_wb, o_v1, c)
        i_wa_mc, i_wb_mc, i_v1_mc = _pack_mc2_params(i_wa, i_wb, i_v1, c)
        o_s12 = _cached_mc2_s12_fwd_call(
            n, c, eff_bi_fwd, vlim, act_dtype, eq_o, eps32, fast_var, has_mask, do_ab, eff_cb, use_interp, "out"
        )
        o_s3 = _cached_mc2_s3_fwd_call(
            n, c, eff_bi_fwd, vlim, act_dtype, eps32, fast_var, has_do, do_kind, True, use_interp, "out"
        )
        i_s12 = _cached_mc2_s12_fwd_call(
            n, c, eff_bi_fwd, vlim, act_dtype, eq_i, eps32, fast_var, has_mask, do_ab, eff_cb, use_interp, "in"
        )
        i_s3 = _cached_mc2_s3_fwd_call(
            n, c, eff_bi_fwd, vlim, act_dtype, eps32, fast_var, has_di, di_kind, res_in, use_interp, "in"
        )
        if do_ab:
            oz_t, oa_t, ob_t = o_s12(xx, mk, o_wa_mc, o_wb_mc, o_v1_mc)
        else:
            oz_t = o_s12(xx, mk, o_wa_mc, o_wb_mc, o_v1_mc)
            oa_t = ob_t = None
        pair_mid = o_s3(oz_t, xx, do, o_wo, o_wg, o_v3)
        if do_ab:
            iz_t, ia_t, ib_t = i_s12(pair_mid, mk, i_wa_mc, i_wb_mc, i_v1_mc)
        else:
            iz_t = i_s12(pair_mid, mk, i_wa_mc, i_wb_mc, i_v1_mc)
            ia_t = ib_t = None
        y = i_s3(iz_t, pair_mid, di, i_wo, i_wg, i_v3)
        if not do_mid:
            return y, ()
        saved_list = [pair_mid]
        if do_ab:
            saved_list.extend([oa_t, ob_t, ia_t, ib_t])
        if do_z:
            saved_list.extend([oz_t, iz_t])
        return y, tuple(saved_list)

    def _mc2_bwd_act_exec(xx, saved, mk, dy_a, do, di, packed):
        o_wa, o_wb, o_wo, o_wg, o_v1, o_v3, i_wa, i_wb, i_wo, i_wg, i_v1, i_v3 = packed
        o_wa_mc, o_wb_mc, o_v1_mc = _pack_mc2_params(o_wa, o_wb, o_v1, c)
        i_wa_mc, i_wb_mc, i_v1_mc = _pack_mc2_params(i_wa, i_wb, i_v1, c)
        o_s12 = _cached_mc2_s12_fwd_call(
            n, c, eff_bi_bwd, vlim, act_dtype, eq_o, eps32, fast_var, has_mask, False, eff_cb, use_interp, "out"
        )
        o_s3_f = _cached_mc2_s3_fwd_call(
            n, c, eff_bi_bwd, vlim, act_dtype, eps32, fast_var, has_do, do_kind, True, use_interp, "out"
        )
        i_s12 = _cached_mc2_s12_fwd_call(
            n, c, eff_bi_bwd, vlim, act_dtype, eq_i, eps32, fast_var, has_mask, False, eff_cb, use_interp, "in"
        )
        i_s3_b = _cached_mc2_s3_bwd_act_call(
            n, c, eff_bi_bwd, vlim, act_dtype, eps32, fast_var, has_di, di_kind, res_in, use_interp, "in"
        )
        i_s21_b = _cached_mc2_s21_bwd_act_call(
            n, c, eff_bi_bwd, vlim, act_dtype, eq_i, eps32, fast_var, has_mask, save_ab_flag, eff_cb, use_interp, "in", eff_b7
        )
        o_s3_b = _cached_mc2_s3_bwd_act_call(
            n, c, eff_bi_bwd, vlim, act_dtype, eps32, fast_var, has_do, do_kind, True, use_interp, "out"
        )
        o_s21_b = _cached_mc2_s21_bwd_act_call(
            n, c, eff_bi_bwd, vlim, act_dtype, eq_o, eps32, fast_var, has_mask, save_ab_flag, eff_cb, use_interp, "out", eff_b7
        )

        oa_t = ob_t = ia_t = ib_t = oz_t = iz_t = None
        if save_z_flag:
            pair_mid, oa_t, ob_t, ia_t, ib_t, oz_t, iz_t = saved
        elif save_ab_flag:
            pair_mid, oa_t, ob_t, ia_t, ib_t = saved
        elif save_mid_flag:
            pair_mid = saved[0]
        else:
            oz_re = o_s12(xx, mk, o_wa_mc, o_wb_mc, o_v1_mc)
            pair_mid = o_s3_f(oz_re, xx, do, o_wo, o_wg, o_v3)
            oz_t = oz_re

        if iz_t is None:
            iz_t = i_s12(pair_mid, mk, i_wa_mc, i_wb_mc, i_v1_mc)
        dz_in, dx_p1_in = i_s3_b(dy_a, iz_t, pair_mid, di, i_wo, i_wg, i_v3)
        if save_ab_flag:
            dmid_part = i_s21_b(pair_mid, mk, dz_in, ia_t, ib_t, i_wa_mc, i_wb_mc, i_v1_mc)
        else:
            dmid_part = i_s21_b(pair_mid, mk, dz_in, i_wa_mc, i_wb_mc, i_v1_mc)
        d_mid = (
            dmid_part[0].astype(jnp.float32) + dmid_part[1].astype(jnp.float32) + dx_p1_in.astype(jnp.float32)
        ).astype(act_dtype)

        if oz_t is None:
            oz_t = o_s12(xx, mk, o_wa_mc, o_wb_mc, o_v1_mc)
        dz_out, dx_p1_out = o_s3_b(d_mid, oz_t, xx, do, o_wo, o_wg, o_v3)
        if save_ab_flag:
            dx_part = o_s21_b(xx, mk, dz_out, oa_t, ob_t, o_wa_mc, o_wb_mc, o_v1_mc)
        else:
            dx_part = o_s21_b(xx, mk, dz_out, o_wa_mc, o_wb_mc, o_v1_mc)
        return (
            dx_part[0].astype(jnp.float32) + dx_part[1].astype(jnp.float32) + dx_p1_out.astype(jnp.float32)
        ).astype(act_dtype)

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op(
        xx,
        owpg, obpg, olis, olio, olcs, olco, owo, obo, owg, obg,
        iwpg, ibpg, ilis, ilio, ilcs, ilco, iwo, ibo, iwg, ibg,
        mk, do, di,
    ):
        packed = _pack_pair_params(
            owpg, obpg, olis, olio, olcs, olco, owo, obo, owg, obg,
            iwpg, ibpg, ilis, ilio, ilcs, ilco, iwo, ibo, iwg, ibg,
        )
        if eff_cores == 2:
            y, _ = _mc2_fwd_exec(xx, mk, do, di, packed, keep_saved=False)
            return y
        # Forward-only / validation path NEVER allocates or writes saved intermediates.
        fwd_args = (xx, mk, do, di, *packed)
        avals_key = tuple((tuple(int(s) for s in a.shape), a.dtype) for a in fwd_args)
        cj = _cached_out_in_fwd_jaxpr(fwd_nosave_cfg, avals_key, None, fwd_unmapped)
        return _trimul_outin_fwd_p.bind(
            *fwd_args, call_jaxpr=cj, cfg_key=fwd_nosave_cfg, batch_b=None, mapped_mask=fwd_unmapped
        )[0]

    def _fwd(*primals):
        vals = tuple(p.value for p in primals)
        pert = tuple(p.perturbed for p in primals)
        xx = vals[0]
        mk, do, di = vals[21], vals[22], vals[23]
        packed = _pack_pair_params(*vals[1:21])
        if eff_cores == 2:
            y, raw_saved = _mc2_fwd_exec(xx, mk, do, di, packed, keep_saved=True)
            saved = tuple(checkpoint_name(t, "tpu_trimul_saved") for t in raw_saved)
            return y, (xx, saved, mk, do, di, packed, pert)
        fwd_args = (xx, mk, do, di, *packed)
        avals_key = tuple((tuple(int(s) for s in a.shape), a.dtype) for a in fwd_args)
        cj = _cached_out_in_fwd_jaxpr(fwd_save_cfg, avals_key, None, fwd_unmapped)
        out = _trimul_outin_fwd_p.bind(
            *fwd_args, call_jaxpr=cj, cfg_key=fwd_save_cfg, batch_b=None, mapped_mask=fwd_unmapped
        )
        if eff_mode == "none":
            return out[0], (xx, (), mk, do, di, packed, pert)
        y = out[0]
        saved = tuple(checkpoint_name(t, "tpu_trimul_saved") for t in out[1:])
        return y, (xx, saved, mk, do, di, packed, pert)

    def _bwd(res, dy):
        xx, saved, mk, do, di, packed, pert = res
        px = pert[0]
        any_out_p = any(pert[1:11])
        any_in_p = any(pert[11:21])
        pmk = pert[21]
        if _is_sym_zero(dy):
            param_dtypes = (
                out_w_pg4.dtype, out_b_pg4.dtype, out_ln_in_scale.dtype, out_ln_in_offset.dtype,
                out_ln_center_scale.dtype, out_ln_center_offset.dtype,
                out_w_out.dtype, out_b_out.dtype, out_w_g.dtype, out_b_g.dtype,
                in_w_pg4.dtype, in_b_pg4.dtype, in_ln_in_scale.dtype, in_ln_in_offset.dtype,
                in_ln_center_scale.dtype, in_ln_center_offset.dtype,
                in_w_out.dtype, in_b_out.dtype, in_w_g.dtype, in_b_g.dtype,
            )
            param_shapes = (
                out_w_pg4.shape, out_b_pg4.shape, out_ln_in_scale.shape, out_ln_in_offset.shape,
                out_ln_center_scale.shape, out_ln_center_offset.shape,
                out_w_out.shape, out_b_out.shape, out_w_g.shape, out_b_g.shape,
                in_w_pg4.shape, in_b_pg4.shape, in_ln_in_scale.shape, in_ln_in_offset.shape,
                in_ln_center_scale.shape, in_ln_center_offset.shape,
                in_w_out.shape, in_b_out.shape, in_w_g.shape, in_b_g.shape,
            )
            dx_z = _sym_zero_like(xx.shape, act_dtype) if px else None
            p_z = tuple(
                _sym_zero_like(sh, dt) if pf else None
                for pf, sh, dt in zip(pert[1:21], param_shapes, param_dtypes)
            )
            if pmk and compute_dmask:
                mk_z = _sym_zero_like(mk.shape, mk.dtype)
            elif mask_is_bool:
                mk_z = jnp.zeros(mk.shape, dtype=jax.dtypes.float0)
            else:
                mk_z = None
            return (dx_z, *p_z, mk_z, None, None)

        o_wa, o_wb, o_wo, o_wg, o_v1, o_v3, i_wa, i_wb, i_wo, i_wg, i_v1, i_v3 = packed
        dy_a = dy.astype(act_dtype)

        # Activation cotangent strictly via activation-only Mosaic kernel (skipped if x unperturbed).
        if px:
            if eff_cores == 2:
                dx_tot = _mc2_bwd_act_exec(xx, saved, mk, dy_a, do, di, packed)
            else:
                bwd_args = (xx, *saved, mk, dy_a, do, di, *packed)
                bwd_avals_key = tuple((tuple(int(s) for s in a.shape), a.dtype) for a in bwd_args)
                bwd_unmapped = (False,) * len(bwd_args)
                bwd_cj = _cached_out_in_bwd_jaxpr(bwd_cfg, bwd_avals_key, None, bwd_unmapped)
                dx_tot = _trimul_outin_bwd_p.bind(
                    *bwd_args, call_jaxpr=bwd_cj, cfg_key=bwd_cfg, batch_b=None, mapped_mask=bwd_unmapped
                )
        else:
            dx_tot = None

        need_param_grads = any_out_p or any_in_p or (pmk and compute_dmask)
        if not need_param_grads:
            dmask = jnp.zeros(mk.shape, dtype=jax.dtypes.float0) if mask_is_bool else None
            return (dx_tot, *((None,) * 20), dmask, None, None)

        # Pure-JAX parameter & mask grads: skipped at trace time when weights are unperturbed.
        if eff_mode == "abz":
            mid_jax, oa_t, ob_t, ai_t, bi_t, oz_t, iz_t = saved
            ia_t, ib_t = ai_t, bi_t
        elif eff_mode == "ab":
            mid_jax, oa_t, ob_t, ia_t, ib_t = saved
            oz_t = _contract_cf_fwd(oa_t, ob_t, eq_o, dot_prec)
            iz_t = _contract_cf_fwd(ia_t, ib_t, eq_i, dot_prec)
        elif eff_mode == "mid":
            mid_jax = saved[0]
            oa_t, ob_t, oz_t = _trimul_fwd_interm_jax(
                xx, mk, o_wa, o_wb, o_v1,
                eq=eq_o, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, dot_prec=dot_prec, c=c, n=n,
            )
            ia_t, ib_t, iz_t = _trimul_fwd_interm_jax(
                mid_jax, mk, i_wa, i_wb, i_v1,
                eq=eq_i, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, dot_prec=dot_prec, c=c, n=n,
            )
        else:
            oa_t, ob_t, oz_t = _trimul_fwd_interm_jax(
                xx, mk, o_wa, o_wb, o_v1,
                eq=eq_o, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, dot_prec=dot_prec, c=c, n=n,
            )
            mid_jax = _stage3_fwd_tile(
                oz_t, xx, do, o_wo, o_wg, o_v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_do, drop_kind=do_kind, residual_add=True,
                dot_prec=dot_prec, c=c, bi=n, n=n,
            )
            ia_t, ib_t, iz_t = _trimul_fwd_interm_jax(
                mid_jax, mk, i_wa, i_wb, i_v1,
                eq=eq_i, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, dot_prec=dot_prec, c=c, n=n,
            )

        in_grads = _trimul_param_and_mask_grads_jax(
            mid_jax, mk, di, dy_a, ia_t, ib_t, iz_t, i_wa, i_wb, i_wo, i_wg, i_v1, i_v3,
            eq=eq_i, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
            has_mask=has_mask, compute_dmask=compute_dmask, mask_is_bool=mask_is_bool,
            has_drop=has_di, drop_kind=di_kind, residual_add=res_in,
            dot_prec=dot_prec, c=c, n=n,
            w_pg4_dtype=in_w_pg4.dtype, b_pg4_dtype=in_b_pg4.dtype,
            lis_dtype=in_ln_in_scale.dtype, lio_dtype=in_ln_in_offset.dtype,
            lcs_dtype=in_ln_center_scale.dtype, lco_dtype=in_ln_center_offset.dtype,
            wo_dtype=in_w_out.dtype, bo_dtype=in_b_out.dtype,
            wg_dtype=in_w_g.dtype, bg_dtype=in_b_g.dtype,
        )
        *d_in_params, dmask_in, d_mid = in_grads

        out_grads = _trimul_param_and_mask_grads_jax(
            xx, mk, do, d_mid, oa_t, ob_t, oz_t, o_wa, o_wb, o_wo, o_wg, o_v1, o_v3,
            eq=eq_o, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
            has_mask=has_mask, compute_dmask=compute_dmask, mask_is_bool=mask_is_bool,
            has_drop=has_do, drop_kind=do_kind, residual_add=True,
            dot_prec=dot_prec, c=c, n=n,
            w_pg4_dtype=out_w_pg4.dtype, b_pg4_dtype=out_b_pg4.dtype,
            lis_dtype=out_ln_in_scale.dtype, lio_dtype=out_ln_in_offset.dtype,
            lcs_dtype=out_ln_center_scale.dtype, lco_dtype=out_ln_center_offset.dtype,
            wo_dtype=out_w_out.dtype, bo_dtype=out_b_out.dtype,
            wg_dtype=out_w_g.dtype, bg_dtype=out_b_g.dtype,
        )
        *d_out_params, dmask_out, _ = out_grads

        if compute_dmask and pmk:
            dmask = (dmask_in.astype(jnp.float32) + dmask_out.astype(jnp.float32)).astype(mk.dtype)
        elif mask_is_bool:
            dmask = jnp.zeros(mk.shape, dtype=jax.dtypes.float0)
        else:
            dmask = None
        d_out_ret = tuple(g if pf else None for g, pf in zip(d_out_params, pert[1:11]))
        d_in_ret = tuple(g if pf else None for g, pf in zip(d_in_params, pert[11:21]))
        return (dx_tot, *d_out_ret, *d_in_ret, dmask, None, None)

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    result = _op(
        x,
        out_w_pg4, out_b_pg4, out_ln_in_scale, out_ln_in_offset,
        out_ln_center_scale, out_ln_center_offset, out_w_out, out_b_out, out_w_g, out_b_g,
        in_w_pg4, in_b_pg4, in_ln_in_scale, in_ln_in_offset,
        in_ln_center_scale, in_ln_center_offset, in_w_out, in_b_out, in_w_g, in_b_g,
        mask_arg, do_arg, di_arg,
    )
    return checkpoint_name(result, "tpu_trimul_mono")


def _extract_tm_haiku_params(tm_module, c_in: int, dtype):
    import haiku as hk
    from ariax_formers.tpu._af2_compat import load_utils
    utils = load_utils()

    c_cfg = tm_module.config
    gc = tm_module.global_config
    c_mid = int(c_cfg.num_intermediate_channel)
    with hk.experimental.name_scope(hk.experimental.force_name(tm_module.module_name)):
        if c_cfg.fuse_projection_weights:
            ln_is, ln_io, eps_in = _get_ln_params("left_norm_input", c_in)
            w_p, b_p = _get_linear_params("projection", c_in, 2 * c_mid, dtype, "linear", 0.0)
            w_g_in, b_g_in = _get_linear_params("gate", c_in, 2 * c_mid, dtype, utils.final_init(gc), 1.0)
            ln_cs, ln_co, _ = _get_ln_params("center_norm", c_mid)
            default_fv = True
        else:
            ln_is, ln_io, eps_in = _get_ln_params("layer_norm_input", c_in)
            w_lp, b_lp = _get_linear_params("left_projection", c_in, c_mid, dtype, "linear", 0.0)
            w_rp, b_rp = _get_linear_params("right_projection", c_in, c_mid, dtype, "linear", 0.0)
            w_lg, b_lg = _get_linear_params("left_gate", c_in, c_mid, dtype, utils.final_init(gc), 1.0)
            w_rg, b_rg = _get_linear_params("right_gate", c_in, c_mid, dtype, utils.final_init(gc), 1.0)
            w_p = jnp.concatenate([w_lp, w_rp], axis=1)
            w_g_in = jnp.concatenate([w_lg, w_rg], axis=1)
            b_p = jnp.concatenate([b_lp, b_rp], axis=0)
            b_g_in = jnp.concatenate([b_lg, b_rg], axis=0)
            ln_cs, ln_co, _ = _get_ln_params("center_layer_norm", c_mid)
            default_fv = False
        w_pg4 = jnp.concatenate([w_p, w_g_in], axis=1)
        b_pg4 = jnp.concatenate([b_p, b_g_in], axis=0)
        w_out, b_out = _get_linear_params("output_projection", c_mid, c_in, dtype, utils.final_init(gc), 0.0)
        w_g, b_g = _get_linear_params("gating_linear", c_in, c_in, dtype, utils.final_init(gc), 1.0)
    return (w_pg4, b_pg4, ln_is, ln_io, ln_cs, ln_co, w_out, b_out, w_g, b_g), eps_in, default_fv


def tpu_trimul_out_in_resident_forward(
    tm_out_module,
    tm_in_module,
    pair_act: jax.Array,
    pair_mask: jax.Array | None,
    *,
    drop_out: jax.Array | None = None,
    drop_in: jax.Array | None = None,
    residual_in: bool = True,
    save_mid: bool | None = None,
    save_mode: str | None = None,
    need_saved: bool = True,
    use_fast_variance: bool | None = None,
    interpret: bool | None = None,
    bi_fwd: int | None = None,
    bi_bwd: int | None = None,
    num_cores: int | None = None,
    c_blk: int | None = None,
    b7_alg: bool | None = None,
):
    """Haiku-compatible wrapper pairing ``triangle_multiplication_outgoing`` and ``_incoming``."""
    eq_o = str(tm_out_module.config.equation).replace(" ", "")
    eq_i = str(tm_in_module.config.equation).replace(" ", "")
    c_mid_o = int(tm_out_module.config.num_intermediate_channel)
    c_mid_i = int(tm_in_module.config.num_intermediate_channel)
    if c_mid_o != c_mid_i:
        return None
    if not can_use_trimul_out_in_resident_n192(
        pair_act,
        eq_out=eq_o,
        eq_in=eq_i,
        pair_mask=pair_mask,
        drop_out=drop_out,
        drop_in=drop_in,
        c_mid=c_mid_o,
        save_mid=save_mid,
        save_mode=save_mode,
        need_saved=need_saved,
        bi_fwd=bi_fwd,
        bi_bwd=bi_bwd,
        interpret=interpret,
        num_cores=num_cores,
        c_blk=c_blk,
        b7_alg=b7_alg,
    ):
        return None

    c_in = int(pair_act.shape[-1])
    dtype = pair_act.dtype
    out_p, eps_o, fv_o = _extract_tm_haiku_params(tm_out_module, c_in, dtype)
    in_p, eps_i, fv_i = _extract_tm_haiku_params(tm_in_module, c_in, dtype)
    if float(eps_o) != float(eps_i):
        return None
    eff_fv = (fv_o and fv_i) if use_fast_variance is None else bool(use_fast_variance)
    return pallas_trimul_out_in_resident_n192(
        pair_act,
        *out_p,
        *in_p,
        pair_mask=pair_mask,
        drop_out=drop_out,
        drop_in=drop_in,
        eq_out=eq_o,
        eq_in=eq_i,
        residual_in=residual_in,
        save_mid=save_mid,
        save_mode=save_mode,
        need_saved=need_saved,
        eps=eps_o,
        use_fast_variance=eff_fv,
        interpret=interpret,
        bi_fwd=bi_fwd,
        bi_bwd=bi_bwd,
        num_cores=num_cores,
        c_blk=c_blk,
        b7_alg=b7_alg,
    )


def clear_trimul_resident_caches() -> None:
    """Clear compiled paired Out->In Pallas call and jaxpr caches."""
    _cached_out_in_fwd_jaxpr.cache_clear()
    _cached_out_in_bwd_jaxpr.cache_clear()
    _cached_out_in_fwd_call.cache_clear()
    _cached_out_in_bwd_call.cache_clear()
    _cached_mc2_s12_fwd_call.cache_clear()
    _cached_mc2_s3_fwd_call.cache_clear()
    _cached_mc2_s3_bwd_act_call.cache_clear()
    _cached_mc2_s21_bwd_act_call.cache_clear()
