# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Multi-trajectory (B=1..4) exact-BF16 native trunk runner and VRAM budget planner.

Empirical findings on 96 GB RTX PRO 6000 Blackwell (600 W, 188 SMs, 128 MiB L2):
  - In-process ``jax.vmap`` executes sequentially (all trunk FFI targets use
    ``vmap_method="sequential"``).
  - In-process Python threads sharing one ``AlphaFoldDesignModel`` serialize on
    XLA's single-device stream (0.97x at T1) and race inside ``cudaGraphExecUpdate``
    under ``CMDBUF=1`` at T4 (``CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE``).
  - Multi-process workers WITHOUT CUDA MPS time-slice and regress (0.91-0.93x).
  - Multi-process workers WITH CUDA MPS (``nvidia-cuda-mps-control -d``) and
    eager kernel interleaving (``BC2_CUDA_FOLDJET_CMDBUF=0``) overlap cleanly
    across clients, beat ``CMDBUF=1`` under MPS (+5% at L=195 T4, +22 W), match
    or exceed the direct C-level 48-block Evoformer ceiling, preserve bitwise
    identical forward ``loss``/``pts``, match ``B=1`` self-repeat backward atomic
    variance (``cos=0.99990-0.99991``), and show ``0.000 MiB`` steady drift.

Safety guarantees:
  - Worker environment variables (including ``CUDA_MPS_PIPE_DIRECTORY``,
    ``BC2_CUDA_FOLDJET_CMDBUF``, explicit ``BC2_CUDA_NATIVE_TRUNK_TAPE_TIER``,
    normalized VRAM caps, and ``CUDA_MPS_PINNED_DEVICE_MEM_LIMIT``) are passed
    to ``subprocess.Popen(..., env=child_env)`` BEFORE Python starts.
  - Batch-invariant 64-bit / TwoFry PRNG keys (no 32-bit hash truncation, no
    chunk-local rank mixing).
  - Fresh private ``mkdtemp`` MPS pipe dir, hang-proof atomic temp-file IPC
    (NumPy host arrays only; parent never initializes JAX/GPU), and
    unconditional child SIGTERM -> join -> SIGKILL -> reap BEFORE MPS quit.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np

from ariax_formers.core import env as _afm_env

_GIB = 1 << 30
_MIB = 1 << 20

SUPPORTED_ARCH_IDS: frozenset[int] = frozenset({80, 86, 89, 90, 100, 120})
SUPPORTED_TAPE_TIERS: tuple[int, ...] = (4, 3, 2, 1)

_AUX_SLAB_BYTES_PER_MODEL = 40 * _MIB  # tmpl64 + extra_msa + sm packed slabs (~34 MiB measured)
_BASE_WORKER_OVERHEAD_BYTES = int(5.0 * _GIB)  # CUDA ctx + XLA runtime + JAX activations/embeds
_DEFAULT_GPU_HEADROOM_FRAC = 0.08
_MIN_GPU_HEADROOM_BYTES = 4 * _GIB
_MPS_CTRL_TIMEOUT_S = 10.0


def _align256(n: int) -> int:
    return (int(n) + 255) & ~255


def pad_length(seq_len: int, bucket: int = 16) -> int:
    """Round sequence length up to the active AF2 length bucket."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if bucket <= 0:
        raise ValueError(f"bucket must be > 0, got {bucket}")
    return ((int(seq_len) + int(bucket) - 1) // int(bucket)) * int(bucket)


def _is_sm90_family(arch_id: int) -> bool:
    return int(arch_id) in (90, 100)


def _validate_planner_inputs(
    *, arch_id: int, seq_len: int, n_msa: int, num_blocks: int, num_resident_models: int, tier: int | None = None
) -> None:
    if int(arch_id) not in SUPPORTED_ARCH_IDS:
        raise ValueError(f"Unsupported arch_id={arch_id}; expected one of {sorted(SUPPORTED_ARCH_IDS)}")
    if int(seq_len) <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if int(n_msa) <= 0 or int(n_msa) > 8:
        raise ValueError(f"n_msa must be in [1, 8], got {n_msa}")
    if int(num_blocks) <= 0 or int(num_blocks) > 48:
        raise ValueError(f"num_blocks must be in [1, 48], got {num_blocks}")
    if int(num_resident_models) <= 0:
        raise ValueError(f"num_resident_models must be >= 1, got {num_resident_models}")
    if tier is not None and int(tier) not in SUPPORTED_TAPE_TIERS:
        raise ValueError(f"Unsupported tape tier={tier}; expected one of {SUPPORTED_TAPE_TIERS}")


def _estimate_single_model_evo_slab_bytes(arch_id: int, num_blocks: int = 48) -> int:
    """Mirror wl_total_slab_bytes(arch_id, num_blocks) from tc2_weight_layout.hpp."""
    opm_b = (
        _align256(2 * 256 * 4) + 2 * _align256(256 * 32 * 2)
        + _align256(2 * 32 * 4) + _align256(32 * 32 * 128 * 2) + _align256(128 * 4)
    )
    mr_b = (
        _align256(2 * 256 * 4) + _align256(2 * 128 * 4) + _align256(4 * 256 * 256 * 2)
        + _align256(128 * 8 * 2) + _align256(256 * 4) + _align256(256 * 256 * 2) + _align256(256 * 4)
    )
    mc_b = (
        _align256(2 * 256 * 4) + _align256(4 * 256 * 256 * 2)
        + _align256(256 * 4) + _align256(256 * 256 * 2) + _align256(256 * 4)
    )
    mt_b = (
        _align256(2 * 256 * 4) + _align256(256 * 1024 * 2)
        + _align256(1024 * 4) + _align256(1024 * 256 * 2) + _align256(256 * 4)
    )
    pt_b = (
        _align256(2 * 128 * 4) + _align256(128 * 512 * 2)
        + _align256(512 * 4) + _align256(512 * 128 * 2) + _align256(128 * 4)
    )
    tm_b, ta_b = (365568, 172032) if _is_sm90_family(arch_id) else (402432, 709376)
    blk_b = opm_b + mr_b + mc_b + mt_b + 2 * tm_b + 2 * ta_b + pt_b
    return _align256(64) + _align256(240 * int(num_blocks)) + blk_b * int(num_blocks)


# Canonical frozen planner geometry env keys snapshotted once per process in
# csrc/jax_ffi/trunk_ffi.cpp (`sm90_tm_c4_plan_key()`).
# Defined in this JAX-free module so host-only parent processes (and sourceless
# wheels/zipapps) never import JAX; re-exported as `trunk_ops.FROZEN_PLANNER_ENV_KEYS`.
# Keep the W11-6 TM/MR keys last so `native_trunk_env_signature()[-3:]` stays stable.
FROZEN_PLANNER_ENV_KEYS: tuple[str, ...] = (
    "TC2_TRUNK_SM90_TM_LEGACY",
    "TC2_TRUNK_SM90_TM_C4",
    "TC2_TRUNK_SM90_TM_C4_LONGL",
    "TC2_TRUNK_SM90_S1",
    "TC2_TRUNK_SM90_S1_BWD",
    "TC2_TRUNK_SM90_TM_S1_NOPS",
    "TC2_TRUNK_SM90_TA_W8",
    "TC2_TRUNK_SM90_TA_OLSE",
    "TC2_TRUNK_SM90_TM_COMPACT8",
    "TC2_TRUNK_MR_CACHE",
    "TC2_TRUNK_MR_LEGACY",
)
_FROZEN_PLANNER_ENV_LOCK = threading.Lock()
_FROZEN_W11_6_PLANNER_ENV: dict[str, str | None] | None = None


def _snapshot_w11_6_planner_env(*, freeze: bool) -> dict[str, str | None]:
    global _FROZEN_W11_6_PLANNER_ENV
    cur = {k: os.environ.get(k) for k in FROZEN_PLANNER_ENV_KEYS}
    with _FROZEN_PLANNER_ENV_LOCK:
        if _FROZEN_W11_6_PLANNER_ENV is None:
            if freeze:
                _FROZEN_W11_6_PLANNER_ENV = dict(cur)
            return dict(cur)
        frozen = _FROZEN_W11_6_PLANNER_ENV
    changed = {
        k: (frozen[k], cur[k])
        for k in FROZEN_PLANNER_ENV_KEYS
        if frozen[k] != cur[k]
    }
    if changed:
        raise RuntimeError(
            f"W11-6 planner env changed after C planner initialization: {changed}"
        )
    return dict(frozen)


def _estimate_tape_and_scratch_bytes_py(
    *, arch_id: int, L_pad: int, n_msa: int = 2, num_blocks: int = 48, tier: int,
    opm_first: bool = True, db_atomic: bool | None = None,
) -> tuple[int, int]:
    """Byte-exact pure-Python mirror of tc2_tape_planner.cpp layout_single_block & scratch."""
    aid = int(arch_id)
    sm90 = _is_sm90_family(aid)
    L = int(L_pad)
    S = int(n_msa)
    T = L * L
    # Read all frozen planner flags from one validated snapshot (zero TOCTOU drift).
    w11_env = _snapshot_w11_6_planner_env(freeze=False)
    # Mirror compute_arch_geometry: compact S1 omits projection tape, C4 keeps it.
    sm90_native = sm90 and w11_env["TC2_TRUNK_SM90_TM_LEGACY"] != "1"
    c4_max_l = 512 if w11_env["TC2_TRUNK_SM90_TM_C4_LONGL"] == "1" else 256
    is_extra_msa = bool(opm_first) and S == 1 and 1 <= int(num_blocks) <= 4
    extra_graded = _afm_env.get_env_raw("AFM_EXTRA_GRADED", ("TC2_TRUNK_EXTRA_GRADED",)) != "0"
    sm90_extra_tm_gs = (
        sm90_native
        and 128 <= L <= c4_max_l
        and _afm_env.get_env_raw("AFM_EXTRAMSA_TM_GS", ("TC2_TRUNK_EXTRAMSA_TM_GS",)) != "0"
        and w11_env["TC2_TRUNK_SM90_TM_C4"] != "0"
    )
    c4_tm_gp = (
        sm90_native
        and int(num_blocks) > 4
        and 128 <= L <= c4_max_l
        and w11_env["TC2_TRUNK_SM90_TM_C4"] != "0"
    )
    sm90_s1_nops = (
        sm90_native and not c4_tm_gp
        and (
            int(num_blocks) == 48
            or (
                is_extra_msa and extra_graded
                and _afm_env.get_env_raw("AFM_SM90_EXTRA_FAST", ("TC2_TRUNK_SM90_EXTRA_FAST",)) != "0"
                and not sm90_extra_tm_gs
                and (L % 8 == 0)
            )
        )
        and 256 < L <= 2048
        and w11_env["TC2_TRUNK_SM90_S1"] != "0"
        and w11_env["TC2_TRUNK_SM90_S1_BWD"] != "0"
        and w11_env["TC2_TRUNK_SM90_TM_S1_NOPS"] != "0"
    )
    sm120_tm_nops = (
        aid == 120
        and ((int(num_blocks) == 48 and S >= 2) or (is_extra_msa and extra_graded))
        and 320 <= L <= 8192
        and L % 16 == 0
        and os.environ.get("TC2_TRUNK_SM120_SEAM1_BWD") != "0"
        and os.environ.get("TC2_TRUNK_SM120_TM_NOPS") != "0"
        and os.environ.get("BC2_CUDA_TM_B7_ALG") != "0"
        and os.environ.get("TC2_TRUNK_FP8_TM") != "1"
    )
    compact_pad8 = L % 8 != 0 and (
        sm90_s1_nops
        or (c4_tm_gp and L <= 256 and w11_env["TC2_TRUNK_SM90_TM_COMPACT8"] != "0")
    )
    compact_pad16 = L % 8 == 0 and (128 <= L <= 208 or sm90_s1_nops or c4_tm_gp)
    tm_alignment = 16 if not sm90 or compact_pad16 else 64
    tm_l = pad_length(L, 8 if compact_pad8 else tm_alignment)

    def _parse_u32_clamped(primary: str, legacy: str, default: int, max_val: int) -> int:
        raw = _afm_env.get_env_raw(primary, (legacy,), "") or ""
        if raw.isascii() and raw.isdecimal():
            digits = raw.lstrip("0") or "0"
            if len(digits) <= 10 and int(digits) <= 0xFFFFFFFF:
                return min(int(digits), max_val)
        return default

    s1_fwd_min_l = _parse_u32_clamped("AFM_SM90_S1_FWD_MIN_L", "TC2_TRUNK_SM90_S1_FWD_MIN_L", 257, 16384) or 257
    s1_bwd_min_l = _parse_u32_clamped("AFM_SM90_S1_BWD_MIN_L", "TC2_TRUNK_SM90_S1_BWD_MIN_L", 192, 16384) or 192
    ab_min_l = max(257, s1_fwd_min_l, s1_bwd_min_l)
    ab_win = (480 <= L <= 504) or (577 <= L <= 608) or (769 <= L <= 800)
    ls64 = (L + 63) & ~63
    sm90_ab_pitch64 = (
        sm90_s1_nops
        and _afm_env.get_env_raw("AFM_SM90_TM_AB_PITCH64", ("TC2_TRUNK_SM90_TM_AB_PITCH64",)) != "0"
        and _afm_env.get_env_raw("AFM_SM90_TM_PERSIST", ("TC2_TRUNK_SM90_TM_PERSIST",)) != "0"
        and _afm_env.get_env_raw("AFM_SM90_TM_K2_TMA", ("TC2_TRUNK_SM90_TM_K2_TMA",)) != "0"
        and _afm_env.get_env_raw("AFM_SM90_S1_BYPASS_V3", ("TC2_TRUNK_SM90_S1_BYPASS_V3",)) != "0"
        and ab_min_l <= L <= 2048
        and ab_win
        and ls64 != ((L + 7) & ~7)
    )
    tm_ab_pad = ls64 if sm90_ab_pitch64 else tm_l
    ta_s = max(64, (L + 7) & ~7) if (sm90 and L <= 256) else (((L + 63) & ~63) if sm90 else max(64, (L + 7) & ~7))
    tm_T = tm_l * tm_l
    tm_pl_T = (L * tm_ab_pad) if (tm_ab_pad != tm_l) else tm_T
    ta_T = L * ta_s if (sm90 and L > 256) else ta_s * ta_s
    ta_y_cols = 512
    eff_db_atomic = not sm90 and (db_atomic is None or bool(db_atomic))

    pair_b = _align256(T * 128 * 2)
    msa_b = _align256(S * L * 256 * 2)
    msa_1bit_b = _align256(S * L * 128)
    opm_proj_b = _align256(S * L * 32 * 2)
    tm_tri_b = _align256(tm_T * 128 * 2)
    tm_st_b = 0 if sm90 else _align256(tm_T * 8)
    tm_ps_b = 0 if (sm90_s1_nops or sm120_tm_nops) else tm_tri_b
    tm_gs_b = 0 if sm120_tm_nops else (tm_tri_b if (not sm90 or c4_tm_gp or sm90_extra_tm_gs) else 0)
    tm_planes_b = _align256(tm_pl_T * 256 * 2)
    ta_o_b = _align256(ta_T * 128 * 2)
    ta_lse_b = _align256(ta_T * 16)
    ta_st_b = 0 if sm90 else _align256(ta_T * 8)
    ta_qkvg_b = _align256(ta_T * ta_y_cols * 2)
    # Only saved K/V can shrink. Replay still needs the full QKVG workspace.
    compact_ta_v6_kv_only = (
        not sm90 and ta_y_cols == 512
        and (int(num_blocks) > 4 or (is_extra_msa and extra_graded))
        and 320 <= L <= 1920 and L % 16 == 0 and eff_db_atomic
        and os.environ.get("TC2_TRUNK_BW_TA_LEGACY") != "1"
        and (L > 512 or os.environ.get("TC2_TRUNK_TA_KV_ONLY_320") != "0")
    )
    ta_qkvg_tape_b = _align256(ta_T * 256 * 2) if compact_ta_v6_kv_only else ta_qkvg_b
    ta_bias_b = _align256(ta_T * 8)
    pt_1bit_b = _align256(T * 64)
    ln_stat_b = _align256(T * 8)
    # Match mr_cache_max_l_env(): strict unsigned decimal, uint32 overflow falls back to 800.
    mr_max_l = 800
    raw_max_l = _afm_env.get_env_raw("AFM_MR_BIAS_CACHE_MAX_L", ("TC2_TRUNK_MR_BIAS_CACHE_MAX_L",), "") or ""
    if raw_max_l.isascii() and raw_max_l.isdecimal():
        digits = raw_max_l.lstrip("0") or "0"
        if len(digits) <= 10 and int(digits) <= 0xFFFFFFFF:
            mr_max_l = min(int(digits), 1920)
    mr_cache_on = (
        w11_env["TC2_TRUNK_MR_CACHE"] != "0"
        and w11_env["TC2_TRUNK_MR_LEGACY"] != "1"
        and int(num_blocks) == 48
        and 16 <= L <= mr_max_l
        and 2 <= S <= 8
    )
    mr_cache_b = (_align256(8 * T * 2) + _align256(4 * S * L * 256 * 2)) if mr_cache_on else 0

    # Save-group bit flags matching tc2_tape_abi.h presets.
    zb_pair_b = (5 if opm_first else 6) * pair_b
    m_track_b = 4 * msa_b + msa_1bit_b + 2 * opm_proj_b
    tm_tri_grp = 2 * (tm_tri_b + 2 * tm_st_b)
    tm_pg_grp = 2 * (tm_ps_b + tm_gs_b)
    tm_pl_grp = 2 * tm_planes_b
    ta_ol_grp = 2 * (ta_o_b + ta_lse_b + ta_st_b)
    ta_qk_grp = 2 * (ta_qkvg_b + ta_bias_b)
    pt_ln_grp = pt_1bit_b + 5 * ln_stat_b

    # Exact persistent replay region (tc2_tape_planner.cpp:585-645).
    if tier == 1:
        blk_tape = pair_b + msa_b
        replay_base = 5 * pair_b + m_track_b + (tm_tri_grp + tm_pl_grp + tm_pg_grp) + (ta_ol_grp + ta_qk_grp) + pt_ln_grp
    elif (
        tier == 2 and aid == 90 and sm90_s1_nops and S >= 2
        and w11_env["TC2_TRUNK_SM90_TA_W8"] != "0"
        and _afm_env.get_env_raw("AFM_SM90_TM_PERSIST", ("TC2_TRUNK_SM90_TM_PERSIST",)) != "0"
        and _afm_env.get_env_raw("AFM_T2Z", ("TC2_TRUNK_T2Z",)) != "0"
    ):
        # Hopper T2Z (preset 0x3f) keeps both triangles and unpadded O/LSE.
        # Replay reconstructs z2 and z3, and only the final LN stats stay on tape.
        ta_unpadded = 2 * (pair_b + _align256(L * pad_length(L, 4) * 16))
        blk_tape = zb_pair_b - 2 * pair_b + m_track_b + tm_tri_grp + ta_unpadded + pt_1bit_b + ln_stat_b + mr_cache_b
        replay_base = 2 * pair_b + tm_pl_grp + ta_qk_grp
    elif tier == 2:
        blk_tape = zb_pair_b + m_track_b + tm_tri_grp + ta_ol_grp + pt_ln_grp + mr_cache_b
        replay_base = (tm_tri_grp + tm_pl_grp + tm_pg_grp) + (ta_ol_grp + ta_qk_grp)
    elif tier == 3:
        blk_tape = zb_pair_b + m_track_b + tm_tri_grp + tm_pl_grp + ta_ol_grp + pt_ln_grp + mr_cache_b
        replay_base = (tm_tri_grp + tm_pl_grp + tm_pg_grp) + (ta_ol_grp + ta_qk_grp)
    elif tier == 4:
        ta_qk_tape_grp = 2 * (ta_qkvg_tape_b + ta_bias_b)
        blk_tape = zb_pair_b + m_track_b + tm_tri_grp + tm_pl_grp + tm_pg_grp + ta_ol_grp + ta_qk_tape_grp + pt_ln_grp + mr_cache_b
        replay_base = 0
    else:
        raise ValueError(f"Unsupported tape tier: {tier}")

    # Exact sublayer backward workspaces (tc2_tape_planner.cpp:647-758).
    if sm90:
        tm_ws = _align256(5 * tm_T * 128 * 2) + _align256(10 * _MIB)
        dbias_b = _align256(ta_s * ta_s * 4 * 4)
        ta_ws = _align256(5 * ta_T * 128 * 2) + ta_lse_b + 2 * dbias_b
    else:
        tm_ws = 2 * tm_tri_b + tm_planes_b
        dqkvg_b = _align256(ta_T * 512 * 2)
        delta_b = _align256(ta_T * 16)
        ta_ws = dqkvg_b + 3 * ta_o_b + delta_b + ta_bias_b
        if eff_db_atomic:
            ta_ws += _align256(ta_T * 16)
        else:
            groups = (ta_s + 3) // 4
            ta_ws += _align256(groups * 4 * ta_T * 2) + ta_bias_b
    pt_ws = _align256(T * 512 * 2) + pair_b
    return blk_tape * int(num_blocks), replay_base + max(tm_ws, ta_ws, pt_ws)


def estimate_worker_vram_bytes(
    *,
    seq_len: int,
    tier: int,
    arch_id: int = 120,
    n_msa: int = 2,
    num_blocks: int = 48,
    num_resident_models: int = 1,
    length_bucket: int = 16,
    use_c_planner: bool = True,
) -> tuple[int, int, int]:
    """Return ``(total_worker_bytes, tape_bytes, scratch_bytes)`` for one trajectory worker.

    Calibrated against live 96 GB PRO 6000 ``nvidia-smi`` peaks:
      - L=179 (192) T4: 18.4 GiB   | L=195 (208) T1/T4: 6.1 / 19.2 GiB
      - L=244 (256) T4: 35.1 GiB   | L=457 (464) T3:    68.5 GiB
    """
    _validate_planner_inputs(
        arch_id=arch_id, seq_len=seq_len, n_msa=n_msa,
        num_blocks=num_blocks, num_resident_models=num_resident_models, tier=tier,
    )
    L_pad = pad_length(seq_len, length_bucket)
    tape_b: int | None = None
    sc_b: int | None = None
    if use_c_planner:
        from ariax_formers.jax import trunk_ops as _trunk_ops
        _trunk_ops._check_frozen_planner_env()
        _snapshot_w11_6_planner_env(freeze=True)
        try:
            from ariax_formers.jax import build as trunk_build

            # Size each tier before applying the worker's actual VRAM budget.
            # At L=2048 the tier-4 tape alone exceeds 1 TiB.
            plan = trunk_build.plan_trunk_tape(
                arch_id=int(arch_id), L=L_pad, N_msa=int(n_msa), num_blocks=int(num_blocks),
                preset=int(tier), total_vram_bytes=(1 << 64) - 1,
                workers_per_gpu=1, num_resident_models=int(num_resident_models), opm_first=True,
            )
        except (ImportError, OSError, RuntimeError, subprocess.SubprocessError):
            plan = None
        if plan is not None:
            if int(plan.status) != 0:
                raise RuntimeError(
                    f"C tape planner failed: status={plan.status} arch={arch_id} L={L_pad} n_msa={n_msa} tier={tier}"
                )
            tape_b = int(plan.total_tape_bytes)
            sc_b = int(plan.peak_scratch_bytes)
    if tape_b is None or sc_b is None:
        tape_b, sc_b = _estimate_tape_and_scratch_bytes_py(
            arch_id=arch_id, L_pad=L_pad, n_msa=n_msa, num_blocks=num_blocks, tier=tier
        )
    slab_per_model = _estimate_single_model_evo_slab_bytes(arch_id, num_blocks) + _AUX_SLAB_BYTES_PER_MODEL
    slabs_b = slab_per_model * int(num_resident_models)
    T = L_pad * L_pad
    aux_and_carry_b = _align256(T * 128 * 4) + 2 * _align256(T * 256 * 2)
    bfc_factor = 1.25 if L_pad <= 208 else (1.55 if L_pad <= 256 else 1.75)
    total_b = int(math.ceil(bfc_factor * (tape_b + sc_b + aux_and_carry_b))) + slabs_b + _BASE_WORKER_OVERHEAD_BYTES
    return total_b, tape_b, sc_b


@dataclass(frozen=True)
class BatchExecutionPlan:
    """Validated multi-trajectory execution plan and per-worker VRAM budget."""

    batch_size: int
    mode: str  # "single", "mps_workers", or "infeasible" / "no_gpu"
    tape_tier: int
    cmdbuf: bool
    seq_len: int
    padded_len: int
    arch_id: int
    total_vram_gib: float
    free_vram_gib: float
    est_worker_vram_gib: float
    est_total_vram_gib: float
    headroom_gib: float
    mem_fraction_per_worker: float
    pinned_mem_limit_mib: int
    fallback_to_b1: bool
    feasible: bool
    reason: str


def _recommended_auto_batch(padded_len: int, max_batch: int) -> int:
    """PRO 6000 Blackwell empirical throughput optimum by padded length."""
    if padded_len <= 192:
        rec = 3
    elif padded_len <= 256:
        rec = 2
    else:
        rec = 1
    return max(1, min(int(max_batch), rec))


def _best_single_plan(
    *,
    seq_len: int,
    L_pad: int,
    arch_id: int,
    n_msa: int,
    num_blocks: int,
    num_resident_models: int,
    length_bucket: int,
    tot_b: int,
    free_b: int,
    headroom_b: int,
    usable_b: int,
    use_c_planner: bool,
    fallback_to_b1: bool,
    reason: str,
) -> BatchExecutionPlan:
    chosen_tier = 1
    chosen_wb = 0
    feasible = False
    for t in SUPPORTED_TAPE_TIERS:
        wb_t, _, _ = estimate_worker_vram_bytes(
            seq_len=seq_len, tier=t, arch_id=arch_id, n_msa=n_msa,
            num_blocks=num_blocks, num_resident_models=num_resident_models,
            length_bucket=length_bucket, use_c_planner=use_c_planner,
        )
        chosen_tier, chosen_wb = t, wb_t
        if wb_t <= usable_b:
            feasible = True
            break
    if not feasible:
        return BatchExecutionPlan(
            batch_size=1,
            mode="infeasible",
            tape_tier=1,
            cmdbuf=True,
            seq_len=int(seq_len),
            padded_len=L_pad,
            arch_id=int(arch_id),
            total_vram_gib=tot_b / _GIB,
            free_vram_gib=free_b / _GIB,
            est_worker_vram_gib=chosen_wb / _GIB,
            est_total_vram_gib=chosen_wb / _GIB,
            headroom_gib=headroom_b / _GIB,
            mem_fraction_per_worker=0.0,
            pinned_mem_limit_mib=0,
            fallback_to_b1=fallback_to_b1,
            feasible=False,
            reason=f"infeasible_vram_even_b1({reason})",
        )
    return BatchExecutionPlan(
        batch_size=1,
        mode="single",
        tape_tier=chosen_tier,
        cmdbuf=True,
        seq_len=int(seq_len),
        padded_len=L_pad,
        arch_id=int(arch_id),
        total_vram_gib=tot_b / _GIB,
        free_vram_gib=free_b / _GIB,
        est_worker_vram_gib=chosen_wb / _GIB,
        est_total_vram_gib=chosen_wb / _GIB,
        headroom_gib=headroom_b / _GIB,
        mem_fraction_per_worker=0.0,
        pinned_mem_limit_mib=0,
        fallback_to_b1=fallback_to_b1,
        feasible=True,
        reason=reason,
    )


def plan_batch_execution(
    seq_len: int,
    *,
    total_vram_gb: float,
    free_vram_gb: float | None = None,
    requested_batch: int | str = "auto",
    max_batch: int = 4,
    arch_id: int = 120,
    n_msa: int = 2,
    num_blocks: int = 48,
    num_resident_models: int = 1,
    length_bucket: int = 16,
    allow_mps: bool = True,
    mps_available: bool | None = None,
    use_c_planner: bool = True,
) -> BatchExecutionPlan:
    """Select safe ``(B, tape_tier, cmdbuf, mem_fraction_per_worker)`` with auto-fallback to B=1."""
    _validate_planner_inputs(
        arch_id=arch_id, seq_len=seq_len, n_msa=n_msa,
        num_blocks=num_blocks, num_resident_models=num_resident_models,
    )
    if total_vram_gb <= 0.0:
        raise ValueError(f"total_vram_gb must be > 0, got {total_vram_gb}")
    tot_b = int(float(total_vram_gb) * _GIB)
    free_gb = float(total_vram_gb if free_vram_gb is None else min(free_vram_gb, total_vram_gb))
    free_b = max(0, int(free_gb * _GIB))
    headroom_b = max(_MIN_GPU_HEADROOM_BYTES, int(free_b * _DEFAULT_GPU_HEADROOM_FRAC))
    usable_b = max(0, free_b - headroom_b)
    L_pad = pad_length(seq_len, length_bucket)
    max_b = max(1, min(4, int(max_batch)))

    if isinstance(requested_batch, str):
        req_s = requested_batch.strip().lower()
        if req_s == "auto":
            target_b = _recommended_auto_batch(L_pad, max_b)
            is_auto = True
        else:
            target_b = max(1, min(max_b, int(req_s)))
            is_auto = False
    else:
        target_b = max(1, min(max_b, int(requested_batch)))
        is_auto = False

    if target_b >= 2:
        has_mps = allow_mps and (
            shutil.which("nvidia-cuda-mps-control") is not None if mps_available is None else bool(mps_available)
        )
        if not has_mps:
            return _best_single_plan(
                seq_len=seq_len, L_pad=L_pad, arch_id=arch_id, n_msa=n_msa,
                num_blocks=num_blocks, num_resident_models=num_resident_models,
                length_bucket=length_bucket, tot_b=tot_b, free_b=free_b,
                headroom_b=headroom_b, usable_b=usable_b, use_c_planner=use_c_planner,
                fallback_to_b1=True, reason="mps_disabled" if not allow_mps else "mps_unavailable",
            )

    tiers_for_multi = (4,) if (is_auto and L_pad <= 256) else SUPPORTED_TAPE_TIERS
    for cand_b in range(target_b, 1, -1):
        for tier in tiers_for_multi:
            w_b, _, _ = estimate_worker_vram_bytes(
                seq_len=seq_len, tier=tier, arch_id=arch_id, n_msa=n_msa,
                num_blocks=num_blocks, num_resident_models=num_resident_models,
                length_bucket=length_bucket, use_c_planner=use_c_planner,
            )
            if cand_b * w_b <= usable_b:
                raw_frac = (usable_b / cand_b) / tot_b
                mem_frac = math.floor(max(0.05, min(0.92 / cand_b, raw_frac)) * 1000.0) / 1000.0
                pinned_mib = int((mem_frac * tot_b) // _MIB)
                reason = "auto_mps_optimal" if is_auto else (
                    "requested_mps" if cand_b == target_b else f"stepped_down_from_{target_b}_for_vram"
                )
                return BatchExecutionPlan(
                    batch_size=cand_b,
                    mode="mps_workers",
                    tape_tier=tier,
                    cmdbuf=False,
                    seq_len=int(seq_len),
                    padded_len=L_pad,
                    arch_id=int(arch_id),
                    total_vram_gib=tot_b / _GIB,
                    free_vram_gib=free_b / _GIB,
                    est_worker_vram_gib=w_b / _GIB,
                    est_total_vram_gib=(cand_b * w_b) / _GIB,
                    headroom_gib=headroom_b / _GIB,
                    mem_fraction_per_worker=mem_frac,
                    pinned_mem_limit_mib=pinned_mib,
                    fallback_to_b1=False,
                    feasible=True,
                    reason=reason,
                )

    fell_back = target_b >= 2
    reason = (
        "insufficient_vram_fallback_b1" if fell_back
        else ("single_requested" if not is_auto else ("power_saturated_long_seq" if L_pad > 256 else "auto_single"))
    )
    return _best_single_plan(
        seq_len=seq_len, L_pad=L_pad, arch_id=arch_id, n_msa=n_msa,
        num_blocks=num_blocks, num_resident_models=num_resident_models,
        length_bucket=length_bucket, tot_b=tot_b, free_b=free_b,
        headroom_b=headroom_b, usable_b=usable_b, use_c_planner=use_c_planner,
        fallback_to_b1=fell_back, reason=reason,
    )


def derive_trajectory_key_pair(campaign_seed: int, trajectory_id: int) -> tuple[int, int]:
    """Derive a collision-free, batch-size-invariant ``(u32, u32)`` key pair via SHA-256."""
    if int(trajectory_id) < 0:
        raise ValueError(f"trajectory_id must be >= 0, got {trajectory_id}")
    payload = f"tc2-w5-b2-key-v2:{int(campaign_seed)}:{int(trajectory_id)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    k0 = int.from_bytes(digest[0:4], "little", signed=False)
    k1 = int.from_bytes(digest[4:8], "little", signed=False)
    return k0, k1


def split_trajectory_keys(root_key: Any, trajectory_ids: Sequence[int]) -> list[Any]:
    """Derive exact batch-size-invariant JAX PRNG keys via ``fold_in(root_key, traj_id)``."""
    if not trajectory_ids:
        raise ValueError("trajectory_ids must be non-empty")
    import jax

    return [jax.random.fold_in(root_key, int(tid)) for tid in trajectory_ids]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.array_equal(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _kabsch_ca_rmsd(pts_a: np.ndarray, pts_b: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask) > 0.5
    if not np.any(valid):
        return 0.0
    p = np.asarray(pts_a, dtype=np.float64)[valid, 1, :]
    q = np.asarray(pts_b, dtype=np.float64)[valid, 1, :]
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    diff = pc @ rot.T - qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def validate_trajectory_equivalence(
    ref: Mapping[str, Any],
    got: Mapping[str, Any],
    *,
    loss_atol: float = 1e-4,
    kab_ca_atol: float = 1e-3,
    grad_cos_min: float = 0.9995,
    grad_max_abs: float | None = 1e-2,
    require_bitwise_fwd: bool = False,
) -> dict[str, Any]:
    """Strictly compare one batched trajectory output against its standalone B=1 reference."""
    ref_loss_a = np.asarray(ref["loss"])
    got_loss_a = np.asarray(got["loss"])
    ref_pts_a = np.asarray(ref["pts"])
    got_pts_a = np.asarray(got["pts"])
    ref_msk_a = np.asarray(ref["msk"])
    got_msk_a = np.asarray(got["msk"])
    ref_g_a = np.asarray(ref["grad"])
    got_g_a = np.asarray(got["grad"])

    for name, a, b in (
        ("loss", ref_loss_a, got_loss_a),
        ("pts", ref_pts_a, got_pts_a),
        ("msk", ref_msk_a, got_msk_a),
        ("grad", ref_g_a, got_g_a),
    ):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"{name} shape/dtype mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
    if not np.array_equal(ref_msk_a, got_msk_a):
        raise AssertionError("Atom mask mismatch between reference and batched trajectory")

    ref_loss = ref_loss_a.astype(np.float64)
    got_loss = got_loss_a.astype(np.float64)
    dloss = float(np.max(np.abs(ref_loss - got_loss)))
    loss_bitwise = ref_loss_a.tobytes() == got_loss_a.tobytes()
    pts_bitwise = ref_pts_a.tobytes() == got_pts_a.tobytes()
    grad_bitwise = ref_g_a.tobytes() == got_g_a.tobytes()

    kab_ca = _kabsch_ca_rmsd(ref_pts_a, got_pts_a, ref_msk_a)
    gcos = _cosine_similarity(ref_g_a, got_g_a)
    gmax = float(np.max(np.abs(ref_g_a.astype(np.float64) - got_g_a.astype(np.float64))))
    finite = bool(
        np.all(np.isfinite(ref_loss)) and np.all(np.isfinite(got_loss))
        and np.all(np.isfinite(ref_pts_a)) and np.all(np.isfinite(got_pts_a))
        and np.all(np.isfinite(ref_g_a)) and np.all(np.isfinite(got_g_a))
    )
    ok = (
        finite
        and dloss <= loss_atol
        and kab_ca <= kab_ca_atol
        and gcos >= grad_cos_min
        and (grad_max_abs is None or gmax <= grad_max_abs)
        and (not require_bitwise_fwd or (loss_bitwise and pts_bitwise))
    )
    report = {
        "ok": ok,
        "finite": finite,
        "loss_abs_diff": dloss,
        "kab_ca_A": kab_ca,
        "grad_cos": gcos,
        "grad_max_abs": gmax,
        "loss_bitwise": loss_bitwise,
        "pts_bitwise": pts_bitwise,
        "grad_bitwise": grad_bitwise,
    }
    if not ok:
        raise AssertionError(f"Trajectory equivalence check failed: {report}")
    return report


def validate_no_cross_leakage(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Assert every pair of distinct trajectories produced non-identical outputs."""
    n = len(results)
    min_dloss = float("inf")
    min_kab = float("inf")
    max_gcos = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = results[i], results[j]
            dl = float(abs(float(a["loss"]) - float(b["loss"])))
            kc = _kabsch_ca_rmsd(a["pts"], b["pts"], a["msk"])
            gc = _cosine_similarity(a["grad"], b["grad"])
            min_dloss = min(min_dloss, dl)
            min_kab = min(min_kab, kc)
            max_gcos = max(max_gcos, gc)
            if np.array_equal(a["grad"], b["grad"]) and np.array_equal(a["pts"], b["pts"]):
                raise AssertionError(f"Cross-trajectory leakage detected between ranks {i} and {j}")
    return {
        "ok": True,
        "pairs_checked": n * (n - 1) // 2,
        "min_dloss": 0.0 if n < 2 else min_dloss,
        "min_kab_ca_A": 0.0 if n < 2 else min_kab,
        "max_grad_cos": 0.0 if n < 2 else max_gcos,
    }


def build_worker_env(
    plan: BatchExecutionPlan,
    *,
    base_env: Mapping[str, str] | None = None,
    mps_pipe_dir: str | None = None,
    mps_log_dir: str | None = None,
    active_thread_pct: int | None = None,
) -> dict[str, str]:
    """Build normalized child env passed BEFORE Python interpreter startup."""
    env = dict(os.environ if base_env is None else base_env)
    env["AFM_NATIVE_TRUNK"] = env["BC2_CUDA_NATIVE_TRUNK"] = "1"
    env["AFM_NATIVE_AUX"] = env["BC2_CUDA_NATIVE_AUX"] = "1"
    env["AFM_NATIVE_SM"] = env["BC2_CUDA_NATIVE_SM"] = "1"
    env["BC2_CUDA_STATIC_EMBED_CACHE"] = "1"
    env["AFM_CMDBUF"] = env["BC2_CUDA_FOLDJET_CMDBUF"] = "1" if plan.cmdbuf else "0"
    env["AFM_TAPE_TIER"] = env["BC2_CUDA_NATIVE_TRUNK_TAPE_TIER"] = str(int(plan.tape_tier))
    # Remove conflicting legacy XLA memory cap variable before setting Python-client caps.
    env.pop("XLA_CLIENT_MEM_FRACTION", None)
    if plan.mode == "mps_workers":
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{plan.mem_fraction_per_worker:.3f}"
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "default"
        if plan.pinned_mem_limit_mib > 0:
            env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"0={int(plan.pinned_mem_limit_mib)}M"
        if mps_pipe_dir:
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(mps_pipe_dir)
        if mps_log_dir:
            env["CUDA_MPS_LOG_DIRECTORY"] = str(mps_log_dir)
        if active_thread_pct is not None:
            env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(max(1, min(100, int(active_thread_pct))))
    else:
        env.pop("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT", None)
        env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        env.pop("CUDA_MPS_LOG_DIRECTORY", None)
        env.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    return env


def _stop_mps_daemon(ctrl: str, env: dict[str, str]) -> None:
    try:
        subprocess.run(
            [ctrl], input="quit\n", text=True, env=env,
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=_MPS_CTRL_TIMEOUT_S,
        )
    except Exception:
        pass


@contextmanager
def mps_server_context(*, enabled: bool = True, startup_timeout_s: float = _MPS_CTRL_TIMEOUT_S):
    """Manage a freshly created private ``nvidia-cuda-mps-control -d`` daemon."""
    if not enabled:
        yield None, None
        return
    ctrl = shutil.which("nvidia-cuda-mps-control")
    if ctrl is None:
        raise RuntimeError("nvidia-cuda-mps-control not found on PATH")
    tmp_root = Path(tempfile.mkdtemp(prefix="tc2_mps_"))
    p_dir = tmp_root / "pipe"
    l_dir = tmp_root / "log"
    p_dir.mkdir(parents=True, exist_ok=True)
    l_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(p_dir), "CUDA_MPS_LOG_DIRECTORY": str(l_dir)}
    started = False
    try:
        subprocess.run([ctrl, "-d"], env=env, check=True, timeout=startup_timeout_s)
        started = True
        yield str(p_dir), str(l_dir)
    finally:
        if started:
            _stop_mps_daemon(ctrl, env)
        shutil.rmtree(tmp_root, ignore_errors=True)


def _gpu_hidden_by_env(env: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if env is None else env
    plats = [t.strip().lower() for t in str(environ.get("JAX_PLATFORMS", "")).split(",") if t.strip()]
    if plats and not any(p in ("cuda", "gpu") for p in plats):
        return True
    vis = str(environ.get("CUDA_VISIBLE_DEVICES", "")).strip().lower()
    if "CUDA_VISIBLE_DEVICES" in environ and vis in ("", "-1", "none", "void", "nodevfiles"):
        return True
    return False


def query_gpu_vram_gb(*, env: Mapping[str, str] | None = None) -> tuple[float, float] | None:
    """Query ``(free_gb, total_gb)`` for GPU 0 via ``nvidia-smi``, respecting visibility env."""
    if _gpu_hidden_by_env(env):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).splitlines()[0]
        free_mib, total_mib = (float(tok.strip()) for tok in out.split(",")[:2])
        return free_mib / 1024.0, total_mib / 1024.0
    except Exception:
        return None


def _reap_processes(procs: Sequence[subprocess.Popen[Any]], *, grace_s: float = 5.0) -> None:
    """Unconditionally terminate -> join -> SIGKILL -> reap every child process group."""
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                try:
                    p.terminate()
                except OSError:
                    pass
    deadline = time.monotonic() + grace_s
    for p in procs:
        if p.poll() is not None:
            continue
        rem = max(0.0, deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            pass
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                try:
                    p.kill()
                except OSError:
                    pass
    for p in procs:
        try:
            p.wait(timeout=5.0)
        except Exception:
            pass


def _write_worker_result(result_npz: str, meta_json: str, payload: Mapping[str, Any]) -> None:
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, (np.ndarray, np.generic)):
            arrays[str(k)] = np.asarray(v)
        else:
            meta[str(k)] = v
    if arrays:
        tmp_npz = result_npz + ".tmp.npz"
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, result_npz)
        meta["__npz_keys__"] = sorted(arrays.keys())
    else:
        meta["__npz_keys__"] = []
    tmp_meta = meta_json + ".tmp"
    Path(tmp_meta).write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp_meta, meta_json)


def _read_worker_result(result_npz: str, meta_json: str) -> dict[str, Any]:
    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    npz_keys = meta.pop("__npz_keys__", [])
    out: dict[str, Any] = dict(meta)
    if npz_keys:
        with np.load(result_npz, allow_pickle=False) as z:
            for k in npz_keys:
                arr = z[k]
                out[k] = arr.item() if arr.ndim == 0 and k == "loss" else arr
    return out


def _resolve_callable(spec: str):
    mod_name, _, attr = spec.partition(":")
    if not mod_name or not attr:
        raise ValueError(f"worker_fn_ref must be 'module:func', got {spec!r}")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


def _worker_cli_main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    fn = _resolve_callable(spec["worker_fn_ref"])
    payload = fn(
        int(spec["trajectory_id"]),
        tuple(int(x) for x in spec["key_pair"]),
        spec["plan"],
        spec.get("worker_args") or {},
    )
    if not isinstance(payload, Mapping):
        raise TypeError(f"worker_fn must return a mapping, got {type(payload).__name__}")
    _write_worker_result(spec["result_npz"], spec["meta_json"], payload)
    return 0


@dataclass(frozen=True)
class BatchRunSummary:
    """Timing, memory, and per-trajectory outputs from a batched campaign step."""

    plan: BatchExecutionPlan
    wall_ms_per_batch: float
    effective_ms_per_design: float
    designs_per_hour: float
    completed_steps: int
    per_worker_peak_mib: tuple[float | None, ...]
    max_abs_drift_mib: float | None
    results: tuple[dict[str, Any], ...]


class MultiTrajectoryRunner:
    """Safe multi-trajectory runner backed by isolated CUDA MPS subprocesses."""

    def __init__(
        self,
        *,
        arch_id: int = 120,
        requested_batch: int | str = "auto",
        max_batch: int = 4,
        allow_mps: bool = True,
        length_bucket: int = 16,
    ) -> None:
        self.arch_id = int(arch_id)
        self.requested_batch = requested_batch
        self.max_batch = int(max_batch)
        self.allow_mps = bool(allow_mps)
        self.length_bucket = int(length_bucket)

    def plan(
        self,
        seq_len: int,
        *,
        total_vram_gb: float | None = None,
        free_vram_gb: float | None = None,
        n_msa: int = 2,
        num_blocks: int = 48,
        num_resident_models: int = 1,
        mps_available: bool | None = None,
        use_c_planner: bool = True,
    ) -> BatchExecutionPlan:
        if total_vram_gb is None:
            q = query_gpu_vram_gb()
            if q is None:
                L_pad = pad_length(seq_len, self.length_bucket)
                return BatchExecutionPlan(
                    batch_size=1, mode="no_gpu", tape_tier=1, cmdbuf=True,
                    seq_len=int(seq_len), padded_len=L_pad, arch_id=self.arch_id,
                    total_vram_gib=0.0, free_vram_gib=0.0,
                    est_worker_vram_gib=0.0, est_total_vram_gib=0.0, headroom_gib=0.0,
                    mem_fraction_per_worker=0.0, pinned_mem_limit_mib=0,
                    fallback_to_b1=True, feasible=False, reason="no_gpu_visible",
                )
            free_vram_gb = q[0] if free_vram_gb is None else free_vram_gb
            total_vram_gb = q[1]
        return plan_batch_execution(
            seq_len,
            total_vram_gb=total_vram_gb,
            free_vram_gb=free_vram_gb,
            requested_batch=self.requested_batch,
            max_batch=self.max_batch,
            arch_id=self.arch_id,
            n_msa=n_msa,
            num_blocks=num_blocks,
            num_resident_models=num_resident_models,
            length_bucket=self.length_bucket,
            allow_mps=self.allow_mps,
            mps_available=mps_available,
            use_c_planner=use_c_planner,
        )

    def _run_subprocess_chunk(
        self,
        *,
        worker_fn_ref: str,
        chunk_ids: Sequence[int],
        chunk_keys: Sequence[tuple[int, int]],
        plan: BatchExecutionPlan,
        worker_args: Mapping[str, Any] | None,
        env: dict[str, str],
        timeout_s: float,
    ) -> list[dict[str, Any]]:
        ipc_dir = Path(tempfile.mkdtemp(prefix="tc2_b2_ipc_"))
        procs: list[subprocess.Popen[str]] = []
        paths: list[tuple[str, str, str]] = []
        prev_term = None
        on_main = True
        try:
            try:
                prev_term = signal.getsignal(signal.SIGTERM)
                def _on_term(signum, _frame):
                    raise KeyboardInterrupt(f"Received signal {signum}")
                signal.signal(signal.SIGTERM, _on_term)
            except ValueError:
                on_main = False

            for tid, kp in zip(chunk_ids, chunk_keys):
                spec_p = str(ipc_dir / f"spec_{int(tid)}.json")
                res_p = str(ipc_dir / f"res_{int(tid)}.npz")
                meta_p = str(ipc_dir / f"meta_{int(tid)}.json")
                err_p = str(ipc_dir / f"err_{int(tid)}.log")
                spec = {
                    "worker_fn_ref": worker_fn_ref,
                    "trajectory_id": int(tid),
                    "key_pair": [int(kp[0]), int(kp[1])],
                    "plan": {
                        "batch_size": plan.batch_size,
                        "mode": plan.mode,
                        "tape_tier": plan.tape_tier,
                        "cmdbuf": plan.cmdbuf,
                        "seq_len": plan.seq_len,
                        "padded_len": plan.padded_len,
                        "mem_fraction_per_worker": plan.mem_fraction_per_worker,
                        "pinned_mem_limit_mib": plan.pinned_mem_limit_mib,
                    },
                    "worker_args": dict(worker_args or {}),
                    "result_npz": res_p,
                    "meta_json": meta_p,
                }
                Path(spec_p).write_text(json.dumps(spec), encoding="utf-8")
                err_fh = open(err_p, "w", encoding="utf-8")
                try:
                    p = subprocess.Popen(
                        [sys.executable, "-m", "ariax_formers.jax.batch_runner", "--_worker-spec", spec_p],
                        env=env,
                        stderr=err_fh,
                        stdout=subprocess.DEVNULL,
                        text=True,
                        start_new_session=True,
                    )
                finally:
                    err_fh.close()
                procs.append(p)
                paths.append((res_p, meta_p, err_p))

            deadline = time.monotonic() + float(timeout_s)
            pending = set(range(len(procs)))
            while pending:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Batch workers exceeded deadline ({timeout_s}s)")
                for idx in list(pending):
                    rc = procs[idx].poll()
                    if rc is not None:
                        pending.remove(idx)
                        if rc != 0:
                            err_txt = Path(paths[idx][2]).read_text(encoding="utf-8")[-2000:]
                            raise RuntimeError(f"Worker for trajectory {chunk_ids[idx]} exited {rc}:\n{err_txt}")
                if pending:
                    time.sleep(0.02)

            return [_read_worker_result(res_p, meta_p) for res_p, meta_p, _ in paths]
        finally:
            _reap_processes(procs)
            if on_main and prev_term is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_term)
                except ValueError:
                    pass
            shutil.rmtree(ipc_dir, ignore_errors=True)

    def run(
        self,
        trajectory_ids: Sequence[int],
        *,
        seq_len: int,
        campaign_seed: int,
        worker_fn_ref: str,
        worker_args: Mapping[str, Any] | None = None,
        total_vram_gb: float | None = None,
        free_vram_gb: float | None = None,
        mps_available: bool | None = None,
        use_c_planner: bool = True,
        allow_no_gpu: bool = False,
        timeout_s: float = 600.0,
    ) -> BatchRunSummary:
        """Execute trajectories via clean pre-import subprocess workers (MPS for B>=2)."""
        if not trajectory_ids:
            raise ValueError("trajectory_ids must be non-empty")
        plan = self.plan(
            seq_len, total_vram_gb=total_vram_gb, free_vram_gb=free_vram_gb,
            mps_available=mps_available, use_c_planner=use_c_planner,
        )
        if not plan.feasible:
            if allow_no_gpu and plan.mode == "no_gpu":
                pass
            elif plan.mode == "no_gpu":
                raise RuntimeError("No CUDA GPU visible for MultiTrajectoryRunner")
            else:
                raise MemoryError(
                    f"Infeasible execution plan for L={seq_len} (pad={plan.padded_len}): "
                    f"needs {plan.est_worker_vram_gib:.2f} GiB, free={plan.free_vram_gib:.2f} GiB, reason={plan.reason}"
                )

        eff_b = min(plan.batch_size, len(trajectory_ids))
        key_pairs = [derive_trajectory_key_pair(campaign_seed, int(tid)) for tid in trajectory_ids]
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []

        use_mps = eff_b >= 2 and plan.mode == "mps_workers"
        env_plan = plan if use_mps else BatchExecutionPlan(
            batch_size=1, mode="single", tape_tier=plan.tape_tier, cmdbuf=plan.cmdbuf,
            seq_len=plan.seq_len, padded_len=plan.padded_len, arch_id=plan.arch_id,
            total_vram_gib=plan.total_vram_gib, free_vram_gib=plan.free_vram_gib,
            est_worker_vram_gib=plan.est_worker_vram_gib, est_total_vram_gib=plan.est_worker_vram_gib,
            headroom_gib=plan.headroom_gib, mem_fraction_per_worker=0.0, pinned_mem_limit_mib=0,
            fallback_to_b1=plan.fallback_to_b1, feasible=plan.feasible, reason=plan.reason,
        )
        with mps_server_context(enabled=use_mps) as (pipe_dir, log_dir):
            env = build_worker_env(env_plan, mps_pipe_dir=pipe_dir, mps_log_dir=log_dir)
            for start in range(0, len(trajectory_ids), eff_b):
                chunk_ids = trajectory_ids[start:start + eff_b]
                chunk_keys = key_pairs[start:start + eff_b]
                results.extend(self._run_subprocess_chunk(
                    worker_fn_ref=worker_fn_ref,
                    chunk_ids=chunk_ids,
                    chunk_keys=chunk_keys,
                    plan=env_plan,
                    worker_args=worker_args,
                    env=env,
                    timeout_s=timeout_s,
                ))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peaks: list[float | None] = [
            (float(r["peak_mib"]) if r.get("peak_mib") is not None else None) for r in results
        ]
        drifts = [abs(float(r["mem_drift_mib"])) for r in results if r.get("mem_drift_mib") is not None]
        max_drift: float | None = max(drifts) if drifts else None
        completed_steps = sum(int(r.get("completed_steps", 1)) for r in results)
        if completed_steps <= 0:
            raise RuntimeError("No completed steps reported by workers")
        eff_ms = elapsed_ms / completed_steps
        wall_ms_per_batch = eff_ms * eff_b
        dph = 3600.0 / (eff_ms * 0.140) if eff_ms > 0.0 else 0.0
        return BatchRunSummary(
            plan=plan,
            wall_ms_per_batch=wall_ms_per_batch,
            effective_ms_per_design=eff_ms,
            designs_per_hour=dph,
            completed_steps=completed_steps,
            per_worker_peak_mib=tuple(peaks),
            max_abs_drift_mib=max_drift,
            results=tuple(results),
        )


def _cli_entry() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--_worker-spec", required=True)
    args = ap.parse_args()
    return _worker_cli_main(args._worker_spec)


if __name__ == "__main__":
    raise SystemExit(_cli_entry())


__all__ = [
    "BatchExecutionPlan",
    "BatchRunSummary",
    "MultiTrajectoryRunner",
    "SUPPORTED_ARCH_IDS",
    "SUPPORTED_TAPE_TIERS",
    "build_worker_env",
    "derive_trajectory_key_pair",
    "estimate_worker_vram_bytes",
    "mps_server_context",
    "pad_length",
    "plan_batch_execution",
    "query_gpu_vram_gb",
    "split_trajectory_keys",
    "validate_no_cross_leakage",
    "validate_trajectory_equivalence",
]
