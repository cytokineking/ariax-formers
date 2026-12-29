# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Pure-stdlib Cloud TPU per-lane HBM budget and save-mode stepping helpers.

Standalone model-level HBM formulas so ``_tpu_remat.py`` and ``_accel_tpu.py``
never depend on campaign runners.
"""
from __future__ import annotations

import math

from ariax_formers.tpu._env import get_tpu_env

TRIMUL_MOSAIC_CHANNELS = 128
DEFAULT_RESIDENT_SAVE_MODE = "mid"
MAX_RESIDENT_PAIR_N = 192
RESIDENT_SAVE_MODES: tuple[str, ...] = ("none", "mid", "ab", "abz")

ENV_COMPLEX_VMAP_B = "AFM_TPU_VAL_COMPLEX_VMAP_B"
_MAX_COMPLEX_VMAP_B = 8
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

DEFAULT_SHARED_WEIGHTS_GIB = 1.0
_HBM_RESIDENT_SAVE_SAFETY_FRAC = 0.75
_EVOFORMER_BLOCKS = 48

# Empirically calibrated per-lane activation HBM anchors (GiB, excluding ~1.0 GiB
# shared weights) derived from _tpu_tuning.py measurements (use_remat=True, xla).
_BASE_LANE_HBM_ANCHORS_GIB: tuple[tuple[int, float], ...] = (
    (64, 0.8),
    (128, 1.2),
    (192, 2.0),
    (256, 3.2),
    (320, 5.8),
    (384, 8.2),
    (480, 14.5),
    (512, 16.5),
    (640, 29.5),
)


def _padded_tile_n(n: int) -> int:
    return ((int(n) + 127) // 128) * 128


def parse_tpu_complex_vmap_b(raw: str | None = None) -> int | None:
    """Parse ``AFM_TPU_VAL_COMPLEX_VMAP_B`` (with legacy aliases), returning ``None`` for auto or ``1..8``."""
    value = get_tpu_env(ENV_COMPLEX_VMAP_B, "") if raw is None else raw
    norm = str(value).strip().lower()
    if not norm or norm == "auto":
        return None
    if norm in _FALSE_VALUES or norm == "1":
        return 1
    try:
        parsed = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_COMPLEX_VMAP_B}={value!r}; expected 'auto' or integer in 1..{_MAX_COMPLEX_VMAP_B}."
        ) from exc
    if parsed < 0:
        raise ValueError(f"Invalid {ENV_COMPLEX_VMAP_B}={value!r}; must be non-negative.")
    return 1 if parsed <= 1 else min(_MAX_COMPLEX_VMAP_B, parsed)


def compute_per_lane_tpu_hbm_gib(
    usable_hbm_gib: float,
    batch_size: int,
    *,
    shared_weights_gib: float = DEFAULT_SHARED_WEIGHTS_GIB,
) -> float:
    """Return usable per-lane activation HBM budget after subtracting shared weights."""
    bs = int(batch_size)
    if bs <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    total = float(usable_hbm_gib)
    shared = max(0.0, float(shared_weights_gib))
    if not math.isfinite(total) or total <= 0.0:
        return 0.0
    if not math.isfinite(shared):
        return 0.0
    return max(0.0, (total - shared) / float(bs))


def _estimate_base_lane_hbm_gib(padded_len: int) -> float:
    n = max(1, int(padded_len))
    anchors = _BASE_LANE_HBM_ANCHORS_GIB
    if n <= anchors[0][0]:
        return anchors[0][1]
    for (n0, g0), (n1, g1) in zip(anchors, anchors[1:]):
        if n <= n1:
            frac = float(n - n0) / float(n1 - n0)
            return g0 + frac * (g1 - g0)
    n_last, g_last = anchors[-1]
    scale = float(n) / float(n_last)
    return g_last * scale * scale


def _estimate_resident_saved_hbm_gib(
    padded_len: int,
    save_mode: str,
    *,
    blocks: int = _EVOFORMER_BLOCKS,
    c: int = TRIMUL_MOSAIC_CHANNELS,
) -> float:
    mode = str(save_mode).strip().lower()
    if mode == "none" or int(padded_len) > MAX_RESIDENT_PAIR_N:
        return 0.0
    n = int(padded_len)
    n_pad = _padded_tile_n(n)
    gib = float(1024**3)
    elem_bytes = 2.0  # bfloat16
    mid_bytes = float(blocks) * float(n * n * c) * elem_bytes
    cf_bytes = float(blocks) * float(c * n * n_pad) * elem_bytes
    if mode == "mid":
        return mid_bytes / gib
    if mode == "ab":
        return (mid_bytes + 4.0 * cf_bytes) / gib
    if mode == "abz":
        return (mid_bytes + 6.0 * cf_bytes) / gib
    raise ValueError(
        f"Unsupported resident TriMul save_mode={save_mode!r}; expected one of {RESIDENT_SAVE_MODES}"
    )


def select_batched_resident_trimul_save_mode(
    requested_mode: str,
    *,
    padded_len: int,
    batch_size: int,
    usable_hbm_gib: float,
    shared_weights_gib: float = DEFAULT_SHARED_WEIGHTS_GIB,
) -> str:
    """Step resident TriMul save tier down when ``batch_size >= 2`` presses on HBM.

    Preserves ``abz`` whenever the per-lane HBM budget comfortably fits (e.g.
    ``v5p`` 95.73 GiB and ``v6e`` 31.24 GiB at ``B=2``), while stepping
    ``abz -> mid -> none`` (or ``ab -> mid -> none``) on tighter budgets such as
    ``v5e`` 15.75 GiB.
    """
    mode = str(requested_mode or DEFAULT_RESIDENT_SAVE_MODE).strip().lower()
    if mode not in RESIDENT_SAVE_MODES:
        raise ValueError(
            f"Unsupported resident TriMul save_mode={requested_mode!r}; expected one of {RESIDENT_SAVE_MODES}"
        )
    bs = int(batch_size)
    plen = int(padded_len)
    if bs <= 1 or mode == "none" or plen > MAX_RESIDENT_PAIR_N:
        return mode
    per_lane_gib = compute_per_lane_tpu_hbm_gib(
        usable_hbm_gib, bs, shared_weights_gib=shared_weights_gib
    )
    if per_lane_gib <= 0.0:
        return "none"
    target_gib = per_lane_gib * _HBM_RESIDENT_SAVE_SAFETY_FRAC
    base_gib = _estimate_base_lane_hbm_gib(plen)
    if mode == "abz":
        candidates: tuple[str, ...] = ("abz", "mid", "none")
    elif mode == "ab":
        candidates = ("ab", "mid", "none")
    else:
        candidates = ("mid", "none")
    for cand in candidates:
        est = base_gib + _estimate_resident_saved_hbm_gib(plen, cand)
        if est <= target_gib:
            return cand
    return "none"
