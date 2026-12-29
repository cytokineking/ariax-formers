# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Graded Cloud TPU rematerialization policies, HBM estimates, and fallback ladder."""
from __future__ import annotations

import os
import sys
from typing import Callable

from ariax_formers.tpu import _af2_compat as _af2c, _env as _tpu_env

TPU_REMAT_POLICY_ENV = 'AFM_TPU_REMAT_POLICY'
TPU_REMAT_PREVENT_CSE_ENV = 'AFM_TPU_REMAT_PREVENT_CSE'
TPU_REMAT_AUX_STACKS_ENV = 'AFM_TPU_REMAT_AUX_STACKS'
TPU_REMAT_W3_TIERS_ENV = 'AFM_TPU_REMAT_W3_TIERS'
TPU_REMAT_JOINT_EXTRA_ENV = 'AFM_TPU_REMAT_JOINT_EXTRA'
TPU_REMAT_MR_BIAS_ENV = 'AFM_TPU_REMAT_MR_BIAS'
TPU_REMAT_S3_Z_LONG_ENV = 'AFM_TPU_REMAT_S3_Z_LONG'
TPU_V6E_SAVE_PALLAS_MAX_LEN_ENV = 'AFM_TPU_V6E_SAVE_PALLAS_MAX_LEN'
TPU_V5E_SAVE_PALLAS_MAX_LEN_ENV = 'AFM_TPU_V5E_SAVE_PALLAS_MAX_LEN'
TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN_ENV = 'AFM_TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN'

_DEFAULT_V6E_AUX_REMAT_MAX_SEQ_LEN = 640
_DEFAULT_V6E_JOINT_EXTRA_MAX_SEQ_LEN = 800
_DEFAULT_V5E_JOINT_EXTRA_MAX_SEQ_LEN = 512
_DEFAULT_S3_Z_LONG_MIN_SEQ_LEN = 600
_DEFAULT_V5P_AUX_REMAT_MAX_SEQ_LEN = 1024
_DEFAULT_V5P_AUX_SAVE_TRI_S123_MAX_SEQ_LEN = 832
_V6E_S123_BUDGET_FRAC = 0.80  # 24.99 GiB admission budget on 31.24 GiB v6e
_V6E_BASE_ACT_PARAM_GIB = 2.64  # Base params/activations/workspaces above 'block' on v6e
_V5E_JOINT_EXTRA_RESIDUAL_FRAC = 0.65  # Joint Evo48 + Extra4 residual budget on 15.75 GiB v5e
_V6E_JOINT_EXTRA_RESIDUAL_FRAC = 0.55  # Joint Evo48 + Extra4 residual budget on 31.24 GiB v6e

_SAVED_CHECKPOINT_NAMES_MSA_OUT: frozenset[str] = frozenset({
    'tpu_msa_out',
})
_SAVED_CHECKPOINT_NAMES_MSA_PAIR_BIAS: frozenset[str] = frozenset({
    'tpu_msa_pair_bias',
})
_SAVED_CHECKPOINT_NAMES_MSA: frozenset[str] = (
    _SAVED_CHECKPOINT_NAMES_MSA_OUT | _SAVED_CHECKPOINT_NAMES_MSA_PAIR_BIAS
)
_SAVED_CHECKPOINT_NAMES_TRI: frozenset[str] = frozenset({
    'tpu_bchunk_tri_fwd',
})
_SAVED_CHECKPOINT_NAMES_TRI_FUSED: frozenset[str] = frozenset({
    'tpu_triattn_out',
    'tpu_triattn_stat',
})
_SAVED_CHECKPOINT_NAMES_TRIMUL_Z: frozenset[str] = frozenset({
    'tpu_trimul_z',
})
_SAVED_CHECKPOINT_NAMES_TRIMUL_QKV: frozenset[str] = frozenset({
    'tpu_tri_attn_qkvb',
    'tpu_trimul_ab',
})

TPU_REMAT_LADDER: tuple[str, ...] = (
    'none',
    'layer_stride2',
    'save_pallas',
    'save_pallas_stride2',
    'block',
)
TPU_REMAT_W3_POLICIES: frozenset[str] = frozenset({
    'block_save_msa',
    'save_tri_stat_msa',
    'save_tri_msa',
    'save_tri_trimul_msa',
    'save_tri_s3_msa',
    'save_tri_s3_z_msa',
    'save_tri_s123_msa',
    'save_tri_s123_three_of_four_msa',
    'save_tri_s123_stride2_msa',
    'save_tri_three_of_four_msa',
    'save_tri_stride2_msa',
    'save_tri_stride3_msa',
    'save_tri_stride4_msa',
    'save_tri_s3_stride2_msa',
})
TPU_REMAT_POLICIES: frozenset[str] = (
    frozenset(TPU_REMAT_LADDER)
    | TPU_REMAT_W3_POLICIES
    | frozenset({'save_pallas_trimul_qkv', 'auto'})
)

_LEGACY_NON_BLOCK_POLICIES: frozenset[str] = frozenset({
    'none',
    'layer_stride2',
    'save_pallas',
    'save_pallas_stride2',
    'save_pallas_trimul_qkv',
})
_AUX_CAP_SAVE_TRI_MSA_POLICIES: frozenset[str] = frozenset({
    'save_tri_trimul_msa',
    'save_tri_s3_msa',
    'save_tri_s3_z_msa',
    'save_tri_s123_msa',
    'save_tri_s123_three_of_four_msa',
    'save_tri_s123_stride2_msa',
    'save_tri_s3_stride2_msa',
})

_W3_FALLBACK_LADDERS: dict[str, tuple[str, ...]] = {
    'save_tri_s123_msa': (
        'save_tri_s123_msa',
        'save_tri_s3_z_msa',
        'save_tri_s3_msa',
        'save_tri_msa',
        'save_tri_stride2_msa',
        'block',
    ),
    'save_tri_s123_three_of_four_msa': (
        'save_tri_s123_three_of_four_msa',
        'save_tri_s123_stride2_msa',
        'save_tri_s3_msa',
        'save_tri_s3_stride2_msa',
        'save_tri_msa',
        'save_tri_stride2_msa',
        'block',
    ),
    'save_tri_s123_stride2_msa': (
        'save_tri_s123_stride2_msa',
        'save_tri_s3_msa',
        'save_tri_s3_stride2_msa',
        'save_tri_msa',
        'save_tri_stride2_msa',
        'block',
    ),
    'save_tri_s3_z_msa': (
        'save_tri_s3_z_msa',
        'save_tri_s3_stride2_msa',
        'save_tri_msa',
        'save_tri_stride2_msa',
        'block',
    ),
    'save_tri_s3_msa': (
        'save_tri_s3_msa',
        'save_tri_msa',
        'save_tri_stride2_msa',
        'block',
    ),
    'save_tri_s3_stride2_msa': (
        'save_tri_s3_stride2_msa',
        'save_tri_msa',
        'save_tri_stride2_msa',
        'block',
    ),
    'save_tri_trimul_msa': (
        'save_tri_trimul_msa',
        'save_tri_msa',
        'block',
    ),
    'save_tri_msa': (
        'save_tri_msa',
        'save_tri_three_of_four_msa',
        'save_tri_stride2_msa',
        'block_save_msa',
        'block',
    ),
    'save_tri_three_of_four_msa': (
        'save_tri_three_of_four_msa',
        'save_tri_stride2_msa',
        'block_save_msa',
        'block',
    ),
    'save_tri_stride2_msa': (
        'save_tri_stride2_msa',
        'save_tri_stride3_msa',
        'save_tri_stride4_msa',
        'block_save_msa',
        'block',
    ),
    'save_tri_stride3_msa': (
        'save_tri_stride3_msa',
        'save_tri_stride4_msa',
        'block_save_msa',
        'block',
    ),
    'save_tri_stride4_msa': (
        'save_tri_stride4_msa',
        'block_save_msa',
        'block',
    ),
    'save_tri_stat_msa': (
        'save_tri_stat_msa',
        'block_save_msa',
        'block',
    ),
    'block_save_msa': (
        'block_save_msa',
        'block',
    ),
}

_AUX_STACK_KINDS: frozenset[str] = frozenset({'extra_msa', 'template'})
_VALID_STACK_KINDS: frozenset[str] = frozenset({'evoformer'}) | _AUX_STACK_KINDS
_FALSE_VALUES: frozenset[str] = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_TRUE_VALUES: frozenset[str] = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})

# Calibrated logical residual-HBM delta anchors above full 'block' remat (GiB),
# traced from Evoformer scan jaxprs (48 blocks):
#   - save_pallas / tri:      ~10.55 GiB @ N=640 (+1.12 GiB across 4 ExtraMSA + 2 Template)
#   - save_pallas_stride2:    ~5.275 GiB @ N=640 (half of save_pallas)
#   - msa (out + pair_bias):  ~0.05 @ 192 / ~0.23 @ 480 / ~0.38 GiB @ 640
#                             (0.293 * (N/640)^2 + 0.087 * (N/640))
#   - trimul_mono:            ~0.84 GiB @ N=192 (48 blocks * 2 TriMul * [N,N,128] bf16)
#   - trimul_s3 / z:          ~5.27 GiB @ N=480 / ~9.375 GiB @ N=640 (each)
#   - trimul_s1 (a+b):        ~10.55 GiB @ N=480 / ~18.75 GiB @ N=640
#   - layer_stride2:          ~9.76 GiB @ N=192 (~17.36 @ 256, ~39.73 @ 384, ~62.1 @ 480)
#   - none:                   ~37.2 GiB @ N=192 (~66.10 @ 256)
# Analytical estimates only; XLA memory_analysis() admission remains authoritative.
_SAVE_PALLAS_REF_LEN = 640.0
_SAVE_PALLAS_EVO_48_GIB = 10.55
_SAVE_PALLAS_AUX_GIB = {
    'extra_msa': 1.12 * (4.0 / 6.0),
    'template': 1.12 * (2.0 / 6.0),
}
# Exact fused TriAttn y+stat footprint (y [N,N,128] bf16 + stat [N,2*H,N] f32, H=4, 96 calls):
# 96 * 640 * 640 * (128 * 2 + 8 * 4) / 2^30 = 10.546875 GiB @ N=640 (~5.933 GiB @ N=480;
# +msa ~6.163 @ 480 / ~10.927 @ 640). Saving BOTH y and stat (plus fwdlse pallas_call) avoids a
# 2nd full fwdlse replay whenever a nonlinear consumer follows inside the remat boundary.
_TRI_STAT_48_GIB_AT_640 = 96.0 * 640.0 * 640.0 * (128.0 * 2.0 + 8.0 * 4.0) / float(1024 ** 3)
_TRI_STAT_AUX_GIB = {
    'extra_msa': _SAVE_PALLAS_AUX_GIB['extra_msa'] * (_TRI_STAT_48_GIB_AT_640 / _SAVE_PALLAS_EVO_48_GIB),
    'template': _SAVE_PALLAS_AUX_GIB['template'] * (_TRI_STAT_48_GIB_AT_640 / _SAVE_PALLAS_EVO_48_GIB),
}
_MSA_PAIR_BIAS_48_GIB_AT_640 = 48.0 * 8.0 * 640.0 * 640.0 * 2.0 / float(1024 ** 3)
_MSA_OUT_48_GIB_AT_640 = 0.087
_TRIMUL_MONO_REF_LEN = 192.0
_TRIMUL_MONO_48_GIB = 0.84
_TRIMUL_PAIR_48_GIB_AT_640 = 9.375  # 96 * 640 * 640 * 128 * 2 / 2^30
_TRIMUL_S1_48_GIB_AT_640 = 2.0 * _TRIMUL_PAIR_48_GIB_AT_640
_FULL_EVO_REF_LEN = 192.0
_LAYER_STRIDE2_EVO_48_GIB = 9.76
_NONE_EVO_48_GIB = 37.2
_DEFAULT_BLOCKS_BY_STACK = {
    'evoformer': 48,
    'extra_msa': 4,
    'template': 2,
}


def _gc_get(global_config, key: str, default=None):
  if global_config is None:
    return default
  getter = getattr(global_config, 'get', None)
  if callable(getter):
    return getter(key, default)
  return getattr(global_config, key, default)


def _parse_bool_env(name: str, default: bool) -> bool:
  raw = _tpu_env.get_tpu_env(name, '').strip().lower()
  if raw in _TRUE_VALUES:
    return True
  if raw in _FALSE_VALUES:
    return False
  return default


def _parse_int_env(name: str, default: int, *, min_val: int = 0) -> int:
  raw = _tpu_env.get_tpu_env(name, '').strip()
  if not raw:
    return default
  try:
    val = int(raw)
  except ValueError:
    return default
  return val if val >= min_val else default


def _validate_stack_kind(stack_kind: str) -> str:
  kind = str(stack_kind or 'evoformer').strip().lower()
  if kind not in _VALID_STACK_KINDS:
    raise ValueError(f'Unknown TPU remat stack_kind={stack_kind!r}; expected one of {sorted(_VALID_STACK_KINDS)}')
  return kind


def _is_bwd_kernel_name(kname: str) -> bool:
  return (
      '_bwd' in kname
      or kname.endswith(('_dkv', '_dq', '_db'))
      or '_dkv_' in kname
      or '_dq_' in kname
      or '_db_' in kname
  )


def _is_tri_attn_fwd_pallas(prim, params: dict) -> bool:
  if getattr(prim, 'name', '') == 'tc2_tpu_tri_res_fwd':
    return True
  if getattr(prim, 'name', '') != 'pallas_call':
    return False
  kname = str(params.get('name', ''))
  return (
      not _is_bwd_kernel_name(kname)
      and kname.startswith('tc2_tpu_tri_')
      and '_fwd' in kname
  )


def _is_trimul_mono_fwd_pallas(prim, params: dict) -> bool:
  if getattr(prim, 'name', '') != 'pallas_call':
    return False
  kname = str(params.get('name', ''))
  return not _is_bwd_kernel_name(kname) and kname.startswith('tc2_trimul_mono_fwd')


def _is_resident_trimul_fwd(prim, params: dict) -> bool:
  """Save the paired output and keep the Pallas call itself out of replay."""
  if getattr(prim, 'name', '') == 'tc2_trimul_outin_fwd':
    return True
  if getattr(prim, 'name', '') == 'name':
    return params.get('name') in ('tpu_trimul_mono', 'tpu_trimul_saved')
  if getattr(prim, 'name', '') != 'pallas_call':
    return False
  kname = str(params.get('name', ''))
  return kname.startswith('tc2_trimul_outin_fwd') and not _is_bwd_kernel_name(kname)


def _is_trimul_s3_fwd_pallas(prim, params: dict) -> bool:
  if getattr(prim, 'name', '') != 'pallas_call':
    return False
  kname = str(params.get('name', ''))
  return not _is_bwd_kernel_name(kname) and kname.startswith('tc2_trimul_s3_fwd')


def _is_trimul_s1_fwd_pallas(prim, params: dict) -> bool:
  if getattr(prim, 'name', '') != 'pallas_call':
    return False
  kname = str(params.get('name', ''))
  return not _is_bwd_kernel_name(kname) and kname.startswith('tc2_trimul_s1_fwd')


def _is_checkpoint_name_in(prim, params: dict, names: frozenset[str]) -> bool:
  return getattr(prim, 'name', '') == 'name' and params.get('name') in names


def _is_saved_msa_checkpoint(prim, params: dict) -> bool:
  if _is_checkpoint_name_in(prim, params, _SAVED_CHECKPOINT_NAMES_MSA_OUT):
    return True
  return tpu_remat_mr_bias_enabled() and _is_checkpoint_name_in(
      prim, params, _SAVED_CHECKPOINT_NAMES_MSA_PAIR_BIAS
  )


def tpu_policy_save_pallas(prim, *avals, **params) -> bool:
  """Save forward triangle attention and paired resident TriMul across rematerialization.

  In JAX 0.11.2, ``_pallas_call_dce_rule`` refuses to dead-code-eliminate
  ``pallas_call`` even when its outputs are unused, so saving only a trailing
  ``checkpoint_name`` leaves ``tc2_tpu_tri_*_fwdlse`` running inside ``remat2``.
  Matching the ``pallas_call`` primitive directly keeps the forward kernel out
  of the backward replay jaxpr altogether.
  """
  del avals
  return (
      _is_tri_attn_fwd_pallas(prim, params)
      or _is_checkpoint_name_in(prim, params, _SAVED_CHECKPOINT_NAMES_TRI_FUSED)
      or _is_resident_trimul_fwd(prim, params)
  )


def tpu_policy_save_pallas_trimul_qkv(prim, *avals, **params) -> bool:
  """Reserved opt-in remat policy saving forward TriAttn plus ``tpu_tri_attn_qkvb``/``tpu_trimul_ab``.

  Kept out of ``TPU_REMAT_LADDER`` and ``auto`` until checkpoint emission and
  live TPU HBM/throughput are calibrated.
  """
  del avals
  return (
      _is_tri_attn_fwd_pallas(prim, params)
      or _is_checkpoint_name_in(prim, params, _SAVED_CHECKPOINT_NAMES_TRIMUL_QKV)
  )


def tpu_policy_block_save_msa(prim, *avals, **params) -> bool:
  """Save only high-ROI MSA checkpoints (``tpu_msa_out``, and ``tpu_msa_pair_bias`` when enabled)."""
  del avals
  return _is_saved_msa_checkpoint(prim, params)


def tpu_policy_save_tri_stat_msa(prim, *avals, **params) -> bool:
  """Save fused TriAttn ``y`` + ``stat`` (zero replay) and MSA checkpoints.

  Saves ``tpu_triattn_out``, ``tpu_triattn_stat``, and the forward TriAttn
  ``pallas_call`` (required under JAX 0.11.2 ``_pallas_call_dce_rule`` so
  nonlinear downstream ops like ``TriAttn_End``/``PairTransition`` never trigger
  a 2nd ``fwdlse`` replay). Never saves TriMul ``s3`` / ``z`` / ``s1`` / ``mono``.
  """
  del avals
  return (
      _is_tri_attn_fwd_pallas(prim, params)
      or _is_checkpoint_name_in(prim, params, _SAVED_CHECKPOINT_NAMES_TRI_FUSED)
      or _is_saved_msa_checkpoint(prim, params)
  )


def tpu_policy_save_tri_msa(prim, *avals, **params) -> bool:
  """Save forward TriAttn (Pallas + bchunk), fused y+stat, and MSA checkpoints."""
  del avals
  return (
      _is_tri_attn_fwd_pallas(prim, params)
      or _is_checkpoint_name_in(prim, params, _SAVED_CHECKPOINT_NAMES_TRI)
      or _is_checkpoint_name_in(prim, params, _SAVED_CHECKPOINT_NAMES_TRI_FUSED)
      or _is_saved_msa_checkpoint(prim, params)
  )


def tpu_policy_save_tri_trimul_msa(prim, *avals, **params) -> bool:
  """Save TriAttn, monolithic or paired resident TriMul forward, and MSA."""
  del avals
  return (
      tpu_policy_save_tri_msa(prim, **params)
      or _is_trimul_mono_fwd_pallas(prim, params)
      or _is_resident_trimul_fwd(prim, params)
  )


def tpu_policy_save_tri_s3_msa(prim, *avals, **params) -> bool:
  """Save TriAttn, TriMul stage-3 forward (``tc2_trimul_s3_fwd*``), and MSA."""
  del avals
  return (
      tpu_policy_save_tri_msa(prim, **params)
      or _is_trimul_s3_fwd_pallas(prim, params)
  )


def tpu_policy_save_tri_s3_z_msa(prim, *avals, **params) -> bool:
  """Save TriAttn, TriMul stage-3 forward, stage-2 ``tpu_trimul_z``, and MSA."""
  del avals
  return (
      tpu_policy_save_tri_s3_msa(prim, **params)
      or _is_checkpoint_name_in(prim, params, _SAVED_CHECKPOINT_NAMES_TRIMUL_Z)
  )


def tpu_policy_save_tri_s123_msa(prim, *avals, **params) -> bool:
  """Save TriAttn, all three TriMul stages or the resident pair, and MSA."""
  del avals
  return (
      tpu_policy_save_tri_s3_z_msa(prim, **params)
      or _is_trimul_s1_fwd_pallas(prim, params)
      or _is_resident_trimul_fwd(prim, params)
  )


_SINGLE_BLOCK_POLICIES: dict[str, Callable] = {
    'save_pallas': tpu_policy_save_pallas,
    'save_pallas_stride2': tpu_policy_save_pallas,
    'save_pallas_trimul_qkv': tpu_policy_save_pallas_trimul_qkv,
    'block_save_msa': tpu_policy_block_save_msa,
    'save_tri_stat_msa': tpu_policy_save_tri_stat_msa,
    'save_tri_msa': tpu_policy_save_tri_msa,
    'save_tri_trimul_msa': tpu_policy_save_tri_trimul_msa,
    'save_tri_s3_msa': tpu_policy_save_tri_s3_msa,
    'save_tri_s3_z_msa': tpu_policy_save_tri_s3_z_msa,
    'save_tri_s123_msa': tpu_policy_save_tri_s123_msa,
    'save_tri_s123_three_of_four_msa': tpu_policy_save_tri_s123_msa,
    'save_tri_s123_stride2_msa': tpu_policy_save_tri_s123_msa,
    'save_tri_three_of_four_msa': tpu_policy_save_tri_msa,
    'save_tri_stride2_msa': tpu_policy_save_tri_msa,
    'save_tri_stride3_msa': tpu_policy_save_tri_msa,
    'save_tri_stride4_msa': tpu_policy_save_tri_msa,
    'save_tri_s3_stride2_msa': tpu_policy_save_tri_s3_msa,
}


def tpu_remat_prevent_cse(global_config=None) -> bool:
  """Return whether ``hk.remat(..., prevent_cse=...)`` should prevent CSE (default True)."""
  cfg_val = _gc_get(global_config, 'tpu_remat_prevent_cse', None)
  if cfg_val is not None:
    if isinstance(cfg_val, str):
      low = cfg_val.strip().lower()
      if low in _TRUE_VALUES:
        return True
      if low in _FALSE_VALUES:
        return False
    return bool(cfg_val)
  return _parse_bool_env(TPU_REMAT_PREVENT_CSE_ENV, default=True)


def _tpu_remat_aux_stacks_override(global_config=None) -> bool | None:
  """Return explicit aux-stack remat setting (``True``/``False``), or ``None`` for auto."""
  cfg_val = _gc_get(global_config, 'tpu_remat_aux_stacks', None)
  if cfg_val is not None:
    if isinstance(cfg_val, str):
      low = cfg_val.strip().lower()
      if low in _TRUE_VALUES:
        return True
      if low in _FALSE_VALUES:
        return False
      return None
    return bool(cfg_val)
  raw = _tpu_env.get_tpu_env(TPU_REMAT_AUX_STACKS_ENV, '').strip().lower()
  if raw in _TRUE_VALUES:
    return True
  if raw in _FALSE_VALUES:
    return False
  return None


def tpu_remat_aux_stacks_enabled(
    global_config=None,
    *,
    hbm_gib: float | None = None,
    seq_len: int | None = None,
) -> bool:
  """Return True when ExtraMSA/Template stacks may save beyond chip ``save_tri_msa`` caps.

  Auto-enabled on ``v5p`` (``hbm_gib >= 80.0``) for ``N <= 832`` unless explicitly
  opted out via ``BC2_TPU_REMAT_AUX_STACKS=0`` (or ``global_config.tpu_remat_aux_stacks=False``).
  """
  override = _tpu_remat_aux_stacks_override(global_config)
  if override is not None:
    return override
  if (
      hbm_gib is not None
      and hbm_gib >= 80.0
      and seq_len is not None
      and int(seq_len) <= _DEFAULT_V5P_AUX_SAVE_TRI_S123_MAX_SEQ_LEN
  ):
    return True
  return False


def _effective_trimul_s2_pad_n(n: int, s2_pad_n: int | None = None) -> int:
  if s2_pad_n is not None:
    return max(int(n), int(s2_pad_n))
  try:
    from ariax_formers.tpu import _pallas_trimul_mosaic
    return int(_pallas_trimul_mosaic._select_trimul_s2_pad_n(int(n)))
  except Exception:
    return int(n)


def _effective_trimul_reuse_ln_stats(reuse_ln_stats: bool | None = None) -> bool:
  if reuse_ln_stats is not None:
    return bool(reuse_ln_stats)
  try:
    from ariax_formers.tpu import _pallas_trimul_mosaic
    return bool(_pallas_trimul_mosaic._trimul_reuse_ln_stats_enabled())
  except Exception:
    return False


def _v6e_s123_start_policy(n: int, hbm_gib: float) -> str:
  """Select ``three_of_four`` vs ``stride2`` S123 tier from corrected padded HBM budget."""
  est_3of4 = estimate_tpu_remat_residual_gib(
      'save_tri_s123_three_of_four_msa', n, stack_kind='evoformer'
  )
  if est_3of4 + _V6E_BASE_ACT_PARAM_GIB > _V6E_S123_BUDGET_FRAC * float(hbm_gib):
    return 'save_tri_s123_stride2_msa'
  return 'save_tri_s123_three_of_four_msa'
def _v5p_auto_aux_policy(n: int) -> str:
  """Non-strided auxiliary-stack remat tier matching ``v5p`` 95.7 GiB HBM headroom."""
  if n <= 256:
    return 'save_tri_trimul_msa'
  if n <= 640:
    return 'save_tri_s123_msa'
  if n <= _DEFAULT_V5P_AUX_SAVE_TRI_S123_MAX_SEQ_LEN:
    return 'save_tri_s3_z_msa'
  if n <= _DEFAULT_V5P_AUX_REMAT_MAX_SEQ_LEN:
    return 'save_tri_msa'
  return 'block'


def _loaded_accel_tpu():
  return sys.modules.get('ariax_formers.tpu._accel_tpu')


def _loaded_active_policy():
  accel_mod = _loaded_accel_tpu()
  return None if accel_mod is None else accel_mod.active_tpu_runtime_policy()


def tpu_remat_mr_bias_enabled(
    global_config=None,
    *,
    mr_bias_enabled: bool | None = None,
) -> bool:
  """Return True when ``[8, N, N]`` MSA row pair-bias checkpointing is active (default True)."""
  if mr_bias_enabled is not None:
    return bool(mr_bias_enabled)
  cfg_val = _gc_get(global_config, 'tpu_remat_mr_bias', None)
  if cfg_val is not None:
    if isinstance(cfg_val, str):
      low = cfg_val.strip().lower()
      if low in _TRUE_VALUES:
        return True
      if low in _FALSE_VALUES:
        return False
    return bool(cfg_val)
  return _parse_bool_env(TPU_REMAT_MR_BIAS_ENV, default=True)


def tpu_remat_joint_extra_enabled(
    global_config=None,
    *,
    joint_extra_enabled: bool | None = None,
) -> bool:
  """Return True when independent graded Extra-MSA remat is enabled (default True)."""
  if joint_extra_enabled is not None:
    return bool(joint_extra_enabled)
  cfg_val = _gc_get(global_config, 'tpu_remat_joint_extra', None)
  if cfg_val is not None:
    if isinstance(cfg_val, str):
      low = cfg_val.strip().lower()
      if low in _TRUE_VALUES:
        return True
      if low in _FALSE_VALUES:
        return False
    return bool(cfg_val)
  return _parse_bool_env(TPU_REMAT_JOINT_EXTRA_ENV, default=True)


def tpu_remat_s3_z_long_enabled(
    global_config=None,
    *,
    s3_z_long_enabled: bool | None = None,
) -> bool:
  """Return True when ``save_tri_s3_z_msa`` (T2Z) is enabled for ``L >= 600`` (default False)."""
  if s3_z_long_enabled is not None:
    return bool(s3_z_long_enabled)
  cfg_val = _gc_get(global_config, 'tpu_remat_s3_z_long', None)
  if cfg_val is not None:
    if isinstance(cfg_val, str):
      low = cfg_val.strip().lower()
      if low in _TRUE_VALUES:
        return True
      if low in _FALSE_VALUES:
        return False
    return bool(cfg_val)
  return _parse_bool_env(TPU_REMAT_S3_Z_LONG_ENV, default=False)


def _joint_extra_policy_for(
    n: int,
    hbm_gib: float,
    *,
    v5e_sp_max: int | None = None,
    v5e_sp2_max: int | None = None,
    v6e_sp_max: int | None = None,
) -> str:
  """Return HBM-aware unstrided Extra-MSA tier inside remaining post-Evo48 headroom."""
  if hbm_gib >= 80.0:
    return _v5p_auto_aux_policy(n)
  if hbm_gib >= 24.0:
    sp_max = _parse_int_env(TPU_V6E_SAVE_PALLAS_MAX_LEN_ENV, default=640, min_val=0) if v6e_sp_max is None else int(v6e_sp_max)
    v6e_aux_cap = min(_DEFAULT_V6E_AUX_REMAT_MAX_SEQ_LEN, sp_max)
    if n <= v6e_aux_cap:
      return 'save_tri_msa'
    if sp_max >= 640 and n <= _DEFAULT_V6E_JOINT_EXTRA_MAX_SEQ_LEN:
      evo_g = estimate_tpu_remat_residual_gib('save_tri_stride2_msa', n, stack_kind='evoformer')
      extra_g = estimate_tpu_remat_residual_gib('save_tri_msa', n, stack_kind='extra_msa')
      if evo_g + extra_g <= _V6E_JOINT_EXTRA_RESIDUAL_FRAC * float(hbm_gib):
        return 'save_tri_msa'
    return 'block'
  if v5e_sp_max is None or v5e_sp2_max is None:
    v5e_sp_max, v5e_sp2_max = _v5e_remat_limits()
  v5e_aux_cap = min(int(v5e_sp_max), int(v5e_sp2_max))
  if n <= v5e_aux_cap:
    return 'save_tri_msa'
  v5e_extra_cap = min(_DEFAULT_V5E_JOINT_EXTRA_MAX_SEQ_LEN, int(v5e_sp2_max))
  if n <= v5e_extra_cap:
    evo_g = estimate_tpu_remat_residual_gib('save_tri_msa', n, stack_kind='evoformer')
    extra_g = estimate_tpu_remat_residual_gib('save_tri_msa', n, stack_kind='extra_msa')
    if evo_g + extra_g <= _V5E_JOINT_EXTRA_RESIDUAL_FRAC * float(hbm_gib):
      return 'save_tri_msa'
  return 'block'


def tpu_remat_w3_tiers_enabled(
    global_config=None,
    *,
    w3_tiers_enabled: bool | None = None,
) -> bool:
  """Return True when Wave T3 HBM-BW-ROI-gated remat tiers are active (default True).

  Checks explicit ``w3_tiers_enabled`` first, then the active runtime policy,
  ``global_config.tpu_remat_w3_tiers``, then ``AFM_TPU_REMAT_W3_TIERS`` (with
  legacy ``TC2_TPU_*`` / ``BC2_TPU_*`` aliases).
  Set ``AFM_TPU_REMAT_W3_TIERS=0`` to revert ``auto`` selection to the exact
  Wave T2 ladder for A/B benchmarking.
  """
  if w3_tiers_enabled is not None:
    return bool(w3_tiers_enabled)
  policy = _loaded_active_policy()
  if policy is not None:
    return policy.tpu_remat_w3_tiers
  cfg_val = _gc_get(global_config, 'tpu_remat_w3_tiers', None)
  if cfg_val is not None:
    if isinstance(cfg_val, str):
      low = cfg_val.strip().lower()
      if low in _TRUE_VALUES:
        return True
      if low in _FALSE_VALUES:
        return False
    return bool(cfg_val)
  return _parse_bool_env(TPU_REMAT_W3_TIERS_ENV, default=True)


def _downgrade_aux_alternating(policy: str, stack_kind: str) -> str:
  """Never route non-evoformer stacks through strided stacks or above aux ceilings.

  Monomer ``TemplatePairStack`` instantiates named Haiku submodules inside its
  per-block function; calling it multiple times inside ``alternating_layer_stack``
  or ``_StridedLayerStackNoState`` auto-suffixes subsequent copies (e.g.
  ``triangle_attention_starting_node_1``) and breaks AF2 parameter lookup.
  Strided W3 fallback rungs below ``save_tri_msa`` (and ``block_save_msa``)
  drop auxiliary stacks to ``'block'`` so retries never increase aux HBM.
  """
  if stack_kind == 'evoformer':
    return policy
  if policy == 'layer_stride2':
    return 'save_pallas'
  if policy == 'save_pallas_stride2':
    return 'block'
  if policy == 'save_tri_s123_three_of_four_msa':
    return 'save_tri_s3_z_msa'
  if policy == 'save_tri_s123_stride2_msa':
    return 'save_tri_s3_msa'
  if policy == 'save_tri_s3_stride2_msa':
    return 'save_tri_msa'
  if policy in (
      'save_tri_three_of_four_msa',
      'save_tri_stride2_msa',
      'save_tri_stride3_msa',
      'save_tri_stride4_msa',
      'block_save_msa',
  ):
    return 'block'
  return policy


def _v5e_remat_limits() -> tuple[int, int]:
  policy = _loaded_active_policy()
  if policy is not None:
    return policy.v5e_save_pallas_max_len, policy.v5e_save_pallas_stride2_max_len
  return (
      _parse_int_env(TPU_V5E_SAVE_PALLAS_MAX_LEN_ENV, default=256),
      _parse_int_env(TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN_ENV, default=512),
  )


def _apply_aux_stack_guard(
    policy: str,
    global_config,
    seq_len: int | None,
    stack_kind: str,
    *,
    w3_tiers_enabled: bool | None = None,
    effective_hbm_gib: float | None = None,
) -> str:
  """Keep ExtraMSA/Template stacks off strided tiers and within chip aux HBM ceilings."""
  raw_policy = policy
  if stack_kind not in _AUX_STACK_KINDS:
    return _downgrade_aux_alternating(policy, stack_kind)
  if raw_policy == 'block':
    return 'block'
  aux_override = _tpu_remat_aux_stacks_override(global_config)
  if aux_override is True:
    return _downgrade_aux_alternating(raw_policy, stack_kind)
  w3_on = tpu_remat_w3_tiers_enabled(global_config, w3_tiers_enabled=w3_tiers_enabled)
  joint_extra_on = tpu_remat_joint_extra_enabled(global_config)
  s3_z_long_on = tpu_remat_s3_z_long_enabled(global_config)
  hbm_gib = None
  if seq_len is not None:
    try:
      if effective_hbm_gib is not None:
        hbm_gib = _tpu_hbm_and_backend(effective_hbm_gib)
        if hbm_gib is None:
          return 'block'
      else:
        accel_mod = _loaded_accel_tpu()
        if accel_mod is not None and accel_mod.is_tpu_backend():
          hbm_gib = _tpu_hbm_and_backend(effective_hbm_gib)
          if hbm_gib is None:
            return 'block'
    except Exception:
      return 'block'
  policy = _downgrade_aux_alternating(raw_policy, stack_kind)
  if (
      w3_on
      and aux_override is None
      and hbm_gib is not None
      and hbm_gib >= 80.0
      and seq_len is not None
      and int(seq_len) <= _DEFAULT_V5P_AUX_SAVE_TRI_S123_MAX_SEQ_LEN
  ):
    n = int(seq_len)
    if n <= 256 and policy in ('save_tri_s123_msa', 'save_tri_s3_z_msa', 'save_tri_s3_msa'):
      return 'save_tri_trimul_msa'
    if (
        (640 < n <= _DEFAULT_V5P_AUX_SAVE_TRI_S123_MAX_SEQ_LEN or (s3_z_long_on and _DEFAULT_S3_Z_LONG_MIN_SEQ_LEN <= n <= 640))
        and policy == 'save_tri_s123_msa'
    ):
      return 'save_tri_s3_z_msa'
    return policy
  if policy in _AUX_CAP_SAVE_TRI_MSA_POLICIES:
    policy = 'save_tri_msa'
  if seq_len is None or hbm_gib is None:
    return policy
  n = int(seq_len)
  if hbm_gib >= 80.0:
    return 'block' if n > _DEFAULT_V5P_AUX_REMAT_MAX_SEQ_LEN else policy
  if hbm_gib >= 24.0:
    v6e_sp_max = _parse_int_env(TPU_V6E_SAVE_PALLAS_MAX_LEN_ENV, default=640, min_val=0)
    v6e_aux_cap = min(_DEFAULT_V6E_AUX_REMAT_MAX_SEQ_LEN, v6e_sp_max)
    if n <= v6e_aux_cap:
      return policy
    if (
        stack_kind == 'extra_msa'
        and w3_on
        and joint_extra_on
        and aux_override is None
        and raw_policy in (
            _AUX_CAP_SAVE_TRI_MSA_POLICIES
            | frozenset({'save_tri_msa', 'save_tri_three_of_four_msa', 'save_tri_stride2_msa'})
        )
    ):
      return _joint_extra_policy_for(n, hbm_gib, v6e_sp_max=v6e_sp_max)
    return 'block'
  v5e_sp_max, v5e_sp2_max = _v5e_remat_limits()
  # Live v5e calibration: keep template at 'block' for N > 256; allow graded 4-block extra_msa
  # up to N=512 when BC2_TPU_REMAT_JOINT_EXTRA=1 (default) and post-Evo48 headroom permits.
  v5e_aux_cap = min(v5e_sp_max, v5e_sp2_max)
  if n <= v5e_aux_cap:
    return policy
  if (
      stack_kind == 'extra_msa'
      and w3_on
      and joint_extra_on
      and aux_override is None
      and policy == 'save_tri_msa'
  ):
    return _joint_extra_policy_for(n, hbm_gib, v5e_sp_max=v5e_sp_max, v5e_sp2_max=v5e_sp2_max)
  return 'block'


def _tpu_hbm_and_backend(effective_hbm_gib: float | None = None) -> float | None:
  """Explicit budgets are already per lane. Otherwise share weights once across the batch."""
  if effective_hbm_gib is not None:
    return effective_hbm_gib if effective_hbm_gib > 0 else None
  try:
    from ariax_formers.tpu import _accel_tpu
    if not _accel_tpu.is_tpu_backend():
      return None
    hbm_gib = float(_accel_tpu.effective_tpu_hbm_gib())
    policy = _accel_tpu.active_tpu_runtime_policy()
    if policy is not None and policy.design_batch_size > 1:
      from ariax_formers.tpu import _hbm_budget as _tpu_batched_design
      hbm_gib = _tpu_batched_design.compute_per_lane_tpu_hbm_gib(hbm_gib, policy.design_batch_size)
    return hbm_gib if hbm_gib > 0.0 else None
  except Exception:
    return None


def auto_select_tpu_remat_policy(
    global_config,
    seq_len: int | None,
    *,
    stack_kind: str = 'evoformer',
    w3_tiers_enabled: bool | None = None,
    effective_hbm_gib: float | None = None,
) -> str:
  """Select a graded TPU remat tier for ``'auto'`` from device HBM, ``seq_len``, and stack kind.

  When ``w3_tiers_enabled`` (or ``BC2_TPU_REMAT_W3_TIERS=1``, default) is active,
  uses live-calibrated HBM-BW-ROI-gated Wave T3 tiers:
    - ``v5e`` (``0.0 < hbm_gib < 24.0``, 15.75 GiB):
      * ``N <= min(v5e_sp_max, v5e_sp2_max) (256)``: ``'save_tri_trimul_msa'`` (Evo), ``'save_tri_msa'`` (Aux)
      * ``v5e_sp_max < N <= v5e_sp2_max (512)``: ``'save_tri_msa'`` (Evo, 2,534 ms / 14.28 GiB), ``'block'`` (Aux)
      * ``512 < N <= 640`` (when ``v5e_sp2_max >= 512``): ``'save_tri_stride3_msa'`` (Evo, 5,147 ms / 15.22 GiB), ``'block'`` (Aux)
      * ``N > 640`` (or above tightened override): ``'block_save_msa'`` (Evo), ``'block'`` (Aux)
    - ``v6e`` (``24.0 <= hbm_gib < 80.0``, 31.24 GiB):
      * ``N <= min(192, v6e_sp_max)``: ``'save_tri_trimul_msa'`` (Evo), ``'save_tri_msa'`` (Aux)
      * ``192 < N <= min(512, v6e_sp_max)``: ``'save_tri_msa'`` (Evo + Aux, no TriMul scan buffers)
      * ``512 < N <= min(640, v6e_sp_max)``: ``'save_tri_s3_stride2_msa'`` (Evo, 28.47 GiB), ``'save_tri_msa'`` (Aux)
      * ``640 < N <= 832`` (when ``v6e_sp_max >= 640``): ``'save_tri_stride2_msa'`` (Evo), ``'block'`` (Aux)
      * ``N > 832`` (or above tightened override): ``'block_save_msa'`` (Evo), ``'block'`` (Aux)
    - ``v5p`` (``hbm_gib >= 80.0``, 95.73 GiB):
      * ``N <= 256``: ``'save_tri_trimul_msa'`` (Evo), ``'save_tri_msa'`` (Aux)
      * ``256 < N <= 640``: ``'save_tri_s123_msa'`` (Evo), ``'save_tri_msa'`` (Aux)
      * ``640 < N <= 832``: ``'save_tri_s3_z_msa'`` (Evo), ``'save_tri_msa'`` (Aux)
      * ``832 < N <= 1024``: ``'save_tri_msa'`` (Evo + Aux)
      * ``N > 1024``: ``'block_save_msa'`` (Evo), ``'block'`` (Aux)

  Set ``w3_tiers_enabled=False`` (or ``BC2_TPU_REMAT_W3_TIERS=0``) to revert to the
  exact Wave T2 ladder for A/B benchmarking. Falls back to ``'block'`` on non-TPU,
  validation mode, unknown HBM, or unknown ``seq_len``.
  """
  kind = _validate_stack_kind(stack_kind)
  if seq_len is None:
    return 'block'
  if bool(_gc_get(global_config, 'validation_mode', False)):
    return 'block'
  hbm_gib = _tpu_hbm_and_backend(effective_hbm_gib)
  if hbm_gib is None:
    return 'block'

  n = int(seq_len)
  aux_override = _tpu_remat_aux_stacks_override(global_config)
  w3_on = tpu_remat_w3_tiers_enabled(global_config, w3_tiers_enabled=w3_tiers_enabled)
  joint_extra_on = tpu_remat_joint_extra_enabled(global_config)
  s3_z_long_on = tpu_remat_s3_z_long_enabled(global_config)
  if not w3_on:
    if hbm_gib >= 80.0:
      if n > _DEFAULT_V5P_AUX_REMAT_MAX_SEQ_LEN and kind in _AUX_STACK_KINDS and aux_override is not True:
        return 'block'
      return 'save_pallas' if n <= 768 else 'block'
    if hbm_gib >= 24.0:
      v6e_sp_max = _parse_int_env(TPU_V6E_SAVE_PALLAS_MAX_LEN_ENV, default=640, min_val=0)
      v6e_aux_cap = min(_DEFAULT_V6E_AUX_REMAT_MAX_SEQ_LEN, v6e_sp_max)
      if n > v6e_aux_cap and kind in _AUX_STACK_KINDS and aux_override is not True:
        return 'block'
      return 'save_pallas' if n <= v6e_sp_max else 'block'
    v5e_sp_max, v5e_sp2_max = _v5e_remat_limits()
    if n <= min(v5e_sp_max, v5e_sp2_max):
      return 'save_pallas'
    if n <= v5e_sp2_max:
      return 'save_pallas_stride2' if kind == 'evoformer' else 'block'
    return 'block'

  if hbm_gib >= 80.0:
    if kind in _AUX_STACK_KINDS:
      if aux_override is False:
        return 'block' if n > _DEFAULT_V5P_AUX_REMAT_MAX_SEQ_LEN else 'save_tri_msa'
      if aux_override is True:
        pol = _v5p_auto_aux_policy(n) if n <= _DEFAULT_V5P_AUX_SAVE_TRI_S123_MAX_SEQ_LEN else 'save_tri_msa'
      else:
        # Default auto-enabled on v5p (95.7 GiB) for N <= 832 to eliminate ExtraMSA replay.
        pol = _v5p_auto_aux_policy(n)
      if s3_z_long_on and _DEFAULT_S3_Z_LONG_MIN_SEQ_LEN <= n <= 640 and pol == 'save_tri_s123_msa':
        return 'save_tri_s3_z_msa'
      return pol
    if n <= 256:
      return 'save_tri_trimul_msa'
    if s3_z_long_on and _DEFAULT_S3_Z_LONG_MIN_SEQ_LEN <= n <= 640:
      return 'save_tri_s3_z_msa'
    if n <= 640:
      return 'save_tri_s123_msa'
    if n <= 832:
      return 'save_tri_s3_z_msa'
    if n <= 1024:
      return 'save_tri_msa'
    return 'block_save_msa'

  if hbm_gib >= 24.0:
    v6e_sp_max = _parse_int_env(TPU_V6E_SAVE_PALLAS_MAX_LEN_ENV, default=640, min_val=0)
    v6e_aux_cap = min(_DEFAULT_V6E_AUX_REMAT_MAX_SEQ_LEN, v6e_sp_max)
    if kind in _AUX_STACK_KINDS:
      if n <= v6e_aux_cap:
        return 'save_tri_msa'
      if aux_override is True:
        return 'save_tri_msa'
      if kind == 'extra_msa' and joint_extra_on and aux_override is None:
        return _joint_extra_policy_for(n, hbm_gib, v6e_sp_max=v6e_sp_max)
      return 'block'
    if n <= min(192, v6e_sp_max):
      return 'save_tri_trimul_msa'
    if n <= min(512, v6e_sp_max):
      return 'save_tri_msa'
    if n <= min(640, v6e_sp_max):
      if s3_z_long_on and n >= _DEFAULT_S3_Z_LONG_MIN_SEQ_LEN:
        return 'save_tri_s3_z_msa'
      return 'save_tri_s3_stride2_msa'
    if v6e_sp_max >= 640 and n <= 832:
      return 'save_tri_stride2_msa'
    return 'block_save_msa'

  v5e_sp_max, v5e_sp2_max = _v5e_remat_limits()
  v5e_aux_cap = min(v5e_sp_max, v5e_sp2_max)
  if kind in _AUX_STACK_KINDS:
    if n <= v5e_aux_cap:
      return 'save_tri_msa'
    if aux_override is True:
      return 'save_tri_msa'
    if kind == 'extra_msa' and joint_extra_on and aux_override is None:
      return _joint_extra_policy_for(n, hbm_gib, v5e_sp_max=v5e_sp_max, v5e_sp2_max=v5e_sp2_max)
    return 'block'
  if n <= v5e_aux_cap:
    return 'save_tri_trimul_msa'
  if n <= v5e_sp2_max:
    return 'save_tri_msa'
  if v5e_sp2_max >= 512 and n <= 640:
    return 'save_tri_stride3_msa'
  return 'block_save_msa'


def resolve_tpu_remat_policy(
    global_config,
    *,
    seq_len: int | None = None,
    stack_kind: str = 'evoformer',
    w3_tiers_enabled: bool | None = None,
    effective_hbm_gib: float | None = None,
) -> str:
  """Resolve effective TPU remat policy (default: ``'auto'`` when fast_kernels=True).

  Checks ``global_config.get('tpu_remat_policy')`` first so ``af2.py`` cache
  keys own the authoritative value, then falls back to ``BC2_TPU_REMAT_POLICY``.
  Auxiliary stacks stay capped at ``'block'`` above ``256`` (v5e), ``640`` (v6e),
  and ``1024`` (v5p) unless ``BC2_TPU_REMAT_AUX_STACKS=1``, and are capped at
  ``'save_tri_msa'`` below those thresholds (never exceeding what ``auto`` allows).
  """
  kind = _validate_stack_kind(stack_kind)
  raw = _gc_get(global_config, 'tpu_remat_policy', None)
  if raw is None or not str(raw).strip():
    fk = True if global_config is None else bool(_gc_get(global_config, 'fast_kernels', True))
    default_pol = 'auto' if fk else 'block'
    raw = _tpu_env.get_tpu_env(TPU_REMAT_POLICY_ENV, default_pol)
  policy = str(raw).strip().lower()
  if policy not in TPU_REMAT_POLICIES:
    return 'block'
  if policy == 'auto':
    return auto_select_tpu_remat_policy(
        global_config, seq_len, stack_kind=kind, w3_tiers_enabled=w3_tiers_enabled,
        effective_hbm_gib=effective_hbm_gib,
    )
  return _apply_aux_stack_guard(
      policy, global_config, seq_len, kind, w3_tiers_enabled=w3_tiers_enabled,
      effective_hbm_gib=effective_hbm_gib,
  )


def _calibrated_w3_auto_ladder(
    hbm_gib: float, n: int, *, s3_z_long_on: bool = False
) -> tuple[str, ...] | None:
  if hbm_gib >= 80.0:
    if n <= 256:
      return ('save_tri_trimul_msa', 'save_tri_msa', 'block')
    if s3_z_long_on and _DEFAULT_S3_Z_LONG_MIN_SEQ_LEN <= n <= 640:
      return ('save_tri_s3_z_msa', 'save_tri_s3_stride2_msa', 'save_tri_msa', 'save_tri_stride2_msa', 'block')
    if n <= 640:
      return ('save_tri_s123_msa', 'save_tri_s3_z_msa', 'save_tri_s3_msa', 'save_tri_msa', 'save_tri_stride2_msa', 'block')
    if n <= 832:
      return ('save_tri_s3_z_msa', 'save_tri_s3_msa', 'save_tri_msa', 'save_tri_stride2_msa', 'block')
    if n <= 1024:
      return ('save_tri_msa', 'save_tri_stride2_msa', 'block_save_msa', 'block')
    return ('block_save_msa', 'block')
  if hbm_gib >= 24.0:
    v6e_sp_max = _parse_int_env(TPU_V6E_SAVE_PALLAS_MAX_LEN_ENV, default=640, min_val=0)
    if n <= min(192, v6e_sp_max):
      return ('save_tri_trimul_msa', 'save_tri_msa', 'block')
    if n <= min(512, v6e_sp_max):
      return ('save_tri_msa', 'save_tri_stride2_msa', 'block')
    if n <= min(640, v6e_sp_max):
      if s3_z_long_on and n >= _DEFAULT_S3_Z_LONG_MIN_SEQ_LEN:
        return ('save_tri_s3_z_msa', 'save_tri_s3_stride2_msa', 'save_tri_msa', 'save_tri_stride2_msa', 'block')
      return ('save_tri_s3_stride2_msa', 'save_tri_msa', 'save_tri_stride2_msa', 'block')
    if v6e_sp_max >= 640 and n <= 832:
      return ('save_tri_stride2_msa', 'save_tri_stride3_msa', 'block_save_msa', 'block')
    return ('block_save_msa', 'block')
  v5e_sp_max, v5e_sp2_max = _v5e_remat_limits()
  if n <= min(v5e_sp_max, v5e_sp2_max):
    return ('save_tri_trimul_msa', 'save_tri_msa', 'block')
  if n <= v5e_sp2_max:
    return ('save_tri_msa', 'save_tri_three_of_four_msa', 'save_tri_stride2_msa', 'block_save_msa', 'block')
  if v5e_sp2_max >= 512 and n <= 640:
    return ('save_tri_stride3_msa', 'save_tri_stride4_msa', 'block_save_msa', 'block')
  return ('block_save_msa', 'block')


def tpu_remat_fallback_ladder(
    initial_policy: str | None = None,
    *,
    global_config=None,
    seq_len: int | None = None,
    stack_kind: str = 'evoformer',
    w3_tiers_enabled: bool | None = None,
    effective_hbm_gib: float | None = None,
) -> tuple[str, ...]:
  """Return ordered TPU remat degradation ladder starting at ``initial_policy``.

  Wave T3 ``'auto'`` selections return live-calibrated, strictly decreasing
  HBM ladders per chip and sequence length (with monotonic aux stack ceilings).
  Legacy Wave T1/T2 policies preserve the exact canonical ladder
  ``('none', 'layer_stride2', 'save_pallas', 'save_pallas_stride2', 'block')``.
  """
  kind = _validate_stack_kind(stack_kind)
  raw = 'auto' if initial_policy is None else str(initial_policy).strip().lower()
  w3_on = tpu_remat_w3_tiers_enabled(global_config, w3_tiers_enabled=w3_tiers_enabled)
  if raw == 'auto':
    if global_config is not None:
      policy = resolve_tpu_remat_policy(
          global_config, seq_len=seq_len, stack_kind=kind, w3_tiers_enabled=w3_tiers_enabled,
          effective_hbm_gib=effective_hbm_gib,
      )
    else:
      policy = auto_select_tpu_remat_policy(
          None, seq_len, stack_kind=kind, w3_tiers_enabled=w3_tiers_enabled,
          effective_hbm_gib=effective_hbm_gib,
      )
    if (
        w3_on
        and kind == 'evoformer'
        and seq_len is not None
        and not bool(_gc_get(global_config, 'validation_mode', False))
    ):
      hbm_gib = _tpu_hbm_and_backend(effective_hbm_gib)
      if hbm_gib is not None:
        cal = _calibrated_w3_auto_ladder(
            hbm_gib, int(seq_len), s3_z_long_on=tpu_remat_s3_z_long_enabled(global_config)
        )
        if cal is not None and cal[0] == policy:
          return cal
  else:
    policy = raw
  if policy in _W3_FALLBACK_LADDERS:
    return _W3_FALLBACK_LADDERS[policy]
  if policy == 'save_pallas_trimul_qkv':
    return ('save_pallas_trimul_qkv', 'save_pallas', 'save_pallas_stride2', 'block')
  if policy not in TPU_REMAT_LADDER:
    return ('block',)
  idx = TPU_REMAT_LADDER.index(policy)
  return TPU_REMAT_LADDER[idx:]


def _saved_layer_count(num_blocks: int, stride: int, saved_offsets: tuple[int, ...]) -> int:
  q, r = divmod(num_blocks, stride)
  return q * len(saved_offsets) + sum(1 for off in saved_offsets if off < r)


def estimate_tpu_remat_residual_gib(
    policy: str,
    seq_len: int,
    *,
    num_blocks: int | None = None,
    stack_kind: str = 'evoformer',
    s2_pad_n: int | None = None,
    reuse_ln_stats: bool | None = None,
    mr_bias: bool | None = None,
) -> float:
  """Estimate added logical residual HBM in GiB relative to full ``'block'`` remat.

  Uses exact integer saved-layer counts for strided tiers (matching
  ``alternating_layer_stack`` and ``_StridedLayerStackNoState`` execution,
  including remainder layers). Anchored to traced Evoformer scan jaxpr footprints
  (48 blocks):
    - ``save_pallas`` / TriAttn:    ``10.55 * (N / 640)^2`` GiB (``1.12`` aux total)
    - ``save_pallas_stride2``:      ``ceil(blocks / 2) / blocks`` of ``save_pallas``
    - MSA (out + pair_bias):        ``0.293 * (N / 640)^2 + 0.087 * (N / 640)`` GiB
    - resident TriMul: one paired output plus 0/1/5/7 BF16 pairs per layer
      for none/mid/ab/abz (seven intermediates cost 2.95 GiB at N=192).
    - sequential ``trimul_mono``:   ``0.84 * (N / 192)^2`` GiB (evoformer)
    - ``trimul_s3`` / ``trimul_z``: ``9.375 * (N / 640)^2`` GiB each (``5.27`` @ 480)
    - ``trimul_s1`` (a + b):        ``18.75 * (N / 640)^2`` GiB (``10.55`` @ 480)
    - ``layer_stride2``:            ``9.76 * (N / 192)^2`` GiB
    - ``none``:                     ``37.2 * (N / 192)^2`` GiB
  Intended for diagnostics and pre-ranking; compiled ``memory_analysis()``
  admission remains authoritative.
  """
  kind = _validate_stack_kind(stack_kind)
  pol = str(policy or 'block').strip().lower()
  # Uncalibrated opt-in tier: report save_pallas footprint as a strict lower bound.
  if pol == 'save_pallas_trimul_qkv':
    pol = 'save_pallas'
  if pol == 'block' or (pol not in TPU_REMAT_LADDER and pol not in TPU_REMAT_W3_POLICIES):
    return 0.0
  n = max(0, int(seq_len))
  if n == 0:
    return 0.0
  default_blocks = _DEFAULT_BLOCKS_BY_STACK[kind]
  blocks = default_blocks if num_blocks is None else max(0, int(num_blocks))
  if blocks == 0:
    return 0.0

  scale_b = float(blocks) / float(default_blocks)
  scale_b_evo = float(blocks) / float(_DEFAULT_BLOCKS_BY_STACK['evoformer'])
  scale_n_640 = float(n) / _SAVE_PALLAS_REF_LEN
  scale_n2_640 = scale_n_640 ** 2
  tri_gib = (
      _SAVE_PALLAS_EVO_48_GIB if kind == 'evoformer' else _SAVE_PALLAS_AUX_GIB[kind]
  ) * scale_n2_640 * scale_b
  per_block_tri = tri_gib / float(blocks)

  resident_gib = 0.0
  s3_only = pol in ('save_tri_s3_stride2_msa', 'save_tri_s3_msa', 'save_tri_s3_z_msa')
  if (kind == 'evoformer' and 8 <= n <= 192 and n % 8 == 0
      and (s3_only or pol in (
          'save_pallas', 'save_pallas_stride2', 'save_tri_trimul_msa',
          'save_tri_s123_msa', 'save_tri_s123_three_of_four_msa', 'save_tri_s123_stride2_msa',
      ))):
    accel_mod = _loaded_accel_tpu()
    if accel_mod is not None:
      runtime = accel_mod.active_tpu_runtime_policy() or accel_mod.resolve_tpu_runtime_policy()
      if (runtime.tpu_trimul_resident_n192 and runtime.trimul_mode == 'stock'
          and runtime.trimul_mosaic_variant != 'monolithic'
          and (runtime.design_batch_size >= 2 or not accel_mod.is_tpu_v5p())
          and runtime.role != 'val'):
        if s3_only:
          # The paired kernel exposes neither a standalone S3 call nor tpu_trimul_z.
          pol = 'save_tri_msa'
        else:
          saved = {'none': 0, 'mid': 1, 'ab': 5, 'abz': 7}[accel_mod.resident_trimul_save_mode(runtime, n)]
          resident_gib = (1 + saved) * n * n * 128 * 2 * blocks / (1024 ** 3)

  if pol == 'save_pallas':
    return tri_gib + resident_gib
  if pol == 'save_pallas_stride2':
    return _saved_layer_count(blocks, 2, (0,)) * (tri_gib + resident_gib) / blocks

  if pol in TPU_REMAT_W3_POLICIES:
    use_mr_bias = tpu_remat_mr_bias_enabled() if mr_bias is None else bool(mr_bias)
    msa_pb_gib = (_MSA_PAIR_BIAS_48_GIB_AT_640 * scale_n2_640) if use_mr_bias else 0.0
    msa_gib = (msa_pb_gib + _MSA_OUT_48_GIB_AT_640 * scale_n_640) * scale_b_evo
    pair_gib = _TRIMUL_PAIR_48_GIB_AT_640 * scale_n2_640 * scale_b_evo
    per_block_pair = pair_gib / float(blocks)
    eff_s2_n = _effective_trimul_s2_pad_n(n, s2_pad_n)
    scale_s2_n2_640 = (float(eff_s2_n) / _SAVE_PALLAS_REF_LEN) ** 2
    pad_pair_gib = _TRIMUL_PAIR_48_GIB_AT_640 * scale_s2_n2_640 * scale_b_evo
    use_ln = _effective_trimul_reuse_ln_stats(reuse_ln_stats)
    # Optional compact [2, N, N] FP32 LN stats saved per TriMul call (2 calls/block).
    ln_stats_gib = (
        (2.0 * float(blocks) * 2.0 * float(n) * float(n) * 4.0 / float(1024 ** 3))
        if use_ln
        else 0.0
    )
    mono_gib = _TRIMUL_MONO_48_GIB * ((float(n) / _TRIMUL_MONO_REF_LEN) ** 2) * scale_b_evo
    if pol == 'block_save_msa':
      return msa_gib
    if pol == 'save_tri_stat_msa':
      tri_stat_gib = (
          _TRI_STAT_48_GIB_AT_640 if kind == 'evoformer' else _TRI_STAT_AUX_GIB[kind]
      ) * scale_n2_640 * scale_b
      return tri_stat_gib + msa_gib
    if pol == 'save_tri_stride4_msa':
      return float(_saved_layer_count(blocks, 4, (0,))) * per_block_tri + msa_gib
    if pol == 'save_tri_stride3_msa':
      return float(_saved_layer_count(blocks, 3, (0,))) * per_block_tri + msa_gib
    if pol == 'save_tri_stride2_msa':
      return float(_saved_layer_count(blocks, 2, (0,))) * per_block_tri + msa_gib
    if pol == 'save_tri_three_of_four_msa':
      return float(_saved_layer_count(blocks, 4, (0, 1, 2))) * per_block_tri + msa_gib
    if pol == 'save_tri_msa':
      return tri_gib + msa_gib
    if resident_gib:
      if pol == 'save_tri_s123_three_of_four_msa':
        saved_frac = float(_saved_layer_count(blocks, 4, (0, 1, 2))) / float(blocks)
        return tri_gib + saved_frac * resident_gib + msa_gib
      if pol == 'save_tri_s123_stride2_msa':
        saved_frac = float(_saved_layer_count(blocks, 2, (0,))) / float(blocks)
        return tri_gib + saved_frac * resident_gib + msa_gib
      return tri_gib + resident_gib + msa_gib
    if pol == 'save_tri_trimul_msa':
      return tri_gib + mono_gib + msa_gib
    if pol == 'save_tri_s3_stride2_msa':
      return tri_gib + float(_saved_layer_count(blocks, 2, (0,))) * per_block_pair + msa_gib
    if pol == 'save_tri_s3_msa':
      return tri_gib + pair_gib + msa_gib
    if pol == 'save_tri_s3_z_msa':
      return tri_gib + pad_pair_gib + pair_gib + msa_gib
    # S123 retains 3 padded pairs (a, b, z at N_pad x N_pad) + 1 unpadded pair (N x N)
    # + optional [2, N, N] FP32 LN stats per saved TriMul block.
    s123_full_gib = 3.0 * pad_pair_gib + pair_gib + ln_stats_gib
    per_block_s123 = s123_full_gib / float(blocks)
    if pol == 'save_tri_s123_stride2_msa':
      return tri_gib + float(_saved_layer_count(blocks, 2, (0,))) * per_block_s123 + msa_gib
    if pol == 'save_tri_s123_three_of_four_msa':
      return tri_gib + float(_saved_layer_count(blocks, 4, (0, 1, 2))) * per_block_s123 + msa_gib
    return tri_gib + s123_full_gib + msa_gib

  scale_n2 = (float(n) / _FULL_EVO_REF_LEN) ** 2
  if pol == 'layer_stride2':
    return _LAYER_STRIDE2_EVO_48_GIB * scale_n2 * scale_b_evo
  return _NONE_EVO_48_GIB * scale_n2 * scale_b_evo


def _make_remat_wrapper(
    *,
    policy: Callable | None = None,
    prevent_cse: bool = True,
):
  import haiku as hk

  def _wrap(fn):
    if policy is None:
      return hk.remat(fn, prevent_cse=prevent_cse)
    return hk.remat(fn, policy=policy, prevent_cse=prevent_cse)
  return _wrap


def _get_strided_layer_stack_cls():
  import haiku as hk

  layer_stack = _af2c.load_layer_stack()

  class _StridedLayerStackNoState(layer_stack._LayerStack):
    """Period-``stride`` no-state LayerStack sharing a single ``(count, ...)`` parameter stack."""

    def __init__(
        self,
        f,
        count: int,
        *,
        wrappers: tuple[Callable | None, ...],
        name: str | None = None,
        use_rng: bool = True,
    ):
      if not wrappers:
        raise ValueError('wrappers must be non-empty')
      super().__init__(
          count=count,
          unroll=1,
          name=name if name is not None else '__layer_stack_no_state',
          use_rng=use_rng,
      )
      layer_stack._check_no_varargs(f)
      self._f = f
      self._wrappers = tuple(wrappers)

    @hk.transparent
    def _call_wrapped(self, args, y):
      del y
      ret = self._f(*args)
      if len(args) == 1:
        ret = (ret,)
      return ret, None

    def __call__(self, x, *args_ys):
      import jax
      import jax.numpy as jnp

      if hk.running_init():
        return super().__call__(x, *args_ys)

      count = self._count
      if count <= 0:
        return x, None

      stride = len(self._wrappers)
      wrapped_fns = tuple(
          w(self._f) if w is not None else self._f for w in self._wrappers
      )

      def _run_one(wrapped_f, carry_x, rng, layer_idx):
        def getter(next_getter, value, context):
          trailing_dims = len(context.original_shape) + 1
          assert value.shape[value.ndim - trailing_dims] == count, (
              f'Attempting to use a parameter stack of size '
              f'{value.shape[value.ndim - trailing_dims]} for a LayerStack of '
              f'size {count}.'
          )
          sliced_value = jax.lax.dynamic_index_in_dim(
              value, layer_idx, axis=value.ndim - trailing_dims, keepdims=False
          )
          return next_getter(sliced_value)

        with hk.experimental.custom_getter(getter):
          if rng is None:
            ret = wrapped_f(*carry_x)
          else:
            rng, rng_ = jax.random.split(rng)
            with hk.with_rng(rng_):
              ret = wrapped_f(*carry_x)
        if len(carry_x) == 1:
          ret = (ret,)
        return ret, rng

      carry = layer_stack.LayerStackCarry(
          x=x, rng=hk.maybe_next_rng_key() if self._use_rng else None
      )

      num_groups = count // stride
      if num_groups > 0:
        def group_layer(carry_in, scanned):
          cur_x, cur_rng = carry_in.x, carry_in.rng
          for offset, wf in enumerate(wrapped_fns):
            idx = scanned.i + jnp.int32(offset) if offset else scanned.i
            cur_x, cur_rng = _run_one(wf, cur_x, cur_rng, idx)
          return layer_stack.LayerStackCarry(x=cur_x, rng=cur_rng), None

        scanned_groups = layer_stack.LayerStackScanned(
            i=jnp.arange(0, stride * num_groups, stride, dtype=jnp.int32),
            args_ys=None,
        )
        carry, _ = hk.scan(
            group_layer,
            carry,
            scanned_groups,
            length=num_groups,
            unroll=1,
        )

      rem = count % stride
      for r in range(rem):
        wf = wrapped_fns[r]

        def tail_layer(carry_in, scanned, _wf=wf):
          x_out, rng_out = _run_one(_wf, carry_in.x, carry_in.rng, scanned.i)
          return layer_stack.LayerStackCarry(x=x_out, rng=rng_out), None

        scanned_tail = layer_stack.LayerStackScanned(
            i=jnp.array([stride * num_groups + r], dtype=jnp.int32),
            args_ys=None,
        )
        carry, _ = hk.scan(tail_layer, carry, scanned_tail, length=1, unroll=1)

      return carry.x, None

  return _StridedLayerStackNoState


def _strided_layer_stack(
    num_layers: int,
    *,
    wrappers: tuple[Callable | None, ...],
    name: str | None = None,
    use_rng: bool = True,
):
  """No-state LayerStack cycling through ``wrappers`` every ``len(wrappers)`` layers."""
  layer_stack = _af2c.load_layer_stack()
  cls = _get_strided_layer_stack_cls()

  def iterate(f):
    layer_stack._check_no_varargs(f)

    def wrapped(*args):
      ret = cls(
          f,
          count=num_layers,
          wrappers=wrappers,
          name=name,
          use_rng=use_rng,
      )(args, None)[0]
      if len(args) == 1:
        ret = ret[0]
      return ret

    return wrapped

  return iterate


def wrap_tpu_remat(
    fn,
    global_config,
    *,
    seq_len: int | None = None,
    stack_kind: str = 'evoformer',
    w3_tiers_enabled: bool | None = None,
):
  """Wrap a single scan block with ``hk.remat`` according to the TPU remat policy."""
  import haiku as hk

  if global_config is not None and not bool(_gc_get(global_config, 'use_remat', True)):
    return fn
  policy_name = _downgrade_aux_alternating(
      resolve_tpu_remat_policy(
          global_config,
          seq_len=seq_len,
          stack_kind=stack_kind,
          w3_tiers_enabled=w3_tiers_enabled,
      ),
      _validate_stack_kind(stack_kind),
  )
  prevent_cse = tpu_remat_prevent_cse(global_config)
  if policy_name == 'none':
    return fn
  pred = _SINGLE_BLOCK_POLICIES.get(policy_name)
  if pred is not None:
    return hk.remat(fn, policy=pred, prevent_cse=prevent_cse)
  return hk.remat(fn, prevent_cse=prevent_cse)


def run_tpu_layer_stack(
    num_blocks: int,
    fn,
    init_x,
    global_config,
    *,
    seq_len: int | None = None,
    use_rng: bool = True,
    stack_kind: str = 'evoformer',
    name: str | None = None,
    w3_tiers_enabled: bool | None = None,
):
  """Run a Haiku ``layer_stack`` with the resolved graded TPU remat policy."""
  import haiku as hk

  layer_stack = _af2c.load_layer_stack()
  if global_config is not None and not bool(_gc_get(global_config, 'use_remat', True)):
    return layer_stack.layer_stack(num_blocks, use_rng=use_rng, name=name)(fn)(init_x)

  policy_name = _downgrade_aux_alternating(
      resolve_tpu_remat_policy(
          global_config,
          seq_len=seq_len,
          stack_kind=stack_kind,
          w3_tiers_enabled=w3_tiers_enabled,
      ),
      _validate_stack_kind(stack_kind),
  )
  prevent_cse = tpu_remat_prevent_cse(global_config)

  if policy_name == 'none':
    return layer_stack.layer_stack(num_blocks, use_rng=use_rng, name=name)(fn)(init_x)

  if policy_name == 'layer_stride2':
    block_wrap = _make_remat_wrapper(prevent_cse=prevent_cse)
    return layer_stack.alternating_layer_stack(
        num_blocks,
        even_wrapper=None,
        odd_wrapper=block_wrap,
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_pallas_stride2':
    sp_wrap = _make_remat_wrapper(policy=tpu_policy_save_pallas, prevent_cse=prevent_cse)
    block_wrap = _make_remat_wrapper(prevent_cse=prevent_cse)
    return layer_stack.alternating_layer_stack(
        num_blocks,
        even_wrapper=sp_wrap,
        odd_wrapper=block_wrap,
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_tri_stride2_msa':
    even_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_msa, prevent_cse=prevent_cse)
    odd_wrap = _make_remat_wrapper(policy=tpu_policy_block_save_msa, prevent_cse=prevent_cse)
    return layer_stack.alternating_layer_stack(
        num_blocks,
        even_wrapper=even_wrap,
        odd_wrapper=odd_wrap,
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_tri_s123_stride2_msa':
    even_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_s123_msa, prevent_cse=prevent_cse)
    odd_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_msa, prevent_cse=prevent_cse)
    return layer_stack.alternating_layer_stack(
        num_blocks,
        even_wrapper=even_wrap,
        odd_wrapper=odd_wrap,
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_tri_s123_three_of_four_msa':
    s123_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_s123_msa, prevent_cse=prevent_cse)
    tri_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_msa, prevent_cse=prevent_cse)
    return _strided_layer_stack(
        num_blocks,
        wrappers=(s123_wrap, s123_wrap, s123_wrap, tri_wrap),
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_tri_s3_stride2_msa':
    even_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_s3_msa, prevent_cse=prevent_cse)
    odd_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_msa, prevent_cse=prevent_cse)
    return layer_stack.alternating_layer_stack(
        num_blocks,
        even_wrapper=even_wrap,
        odd_wrapper=odd_wrap,
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_tri_stride3_msa':
    tri_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_msa, prevent_cse=prevent_cse)
    msa_wrap = _make_remat_wrapper(policy=tpu_policy_block_save_msa, prevent_cse=prevent_cse)
    return _strided_layer_stack(
        num_blocks,
        wrappers=(tri_wrap, msa_wrap, msa_wrap),
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_tri_three_of_four_msa':
    tri_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_msa, prevent_cse=prevent_cse)
    msa_wrap = _make_remat_wrapper(policy=tpu_policy_block_save_msa, prevent_cse=prevent_cse)
    return _strided_layer_stack(
        num_blocks,
        wrappers=(tri_wrap, tri_wrap, tri_wrap, msa_wrap),
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  if policy_name == 'save_tri_stride4_msa':
    tri_wrap = _make_remat_wrapper(policy=tpu_policy_save_tri_msa, prevent_cse=prevent_cse)
    msa_wrap = _make_remat_wrapper(policy=tpu_policy_block_save_msa, prevent_cse=prevent_cse)
    return _strided_layer_stack(
        num_blocks,
        wrappers=(tri_wrap, msa_wrap, msa_wrap, msa_wrap),
        name=name,
        use_rng=use_rng,
    )(fn)(init_x)

  pred = _SINGLE_BLOCK_POLICIES.get(policy_name)
  if pred is not None:
    wrapped = hk.remat(fn, policy=pred, prevent_cse=prevent_cse)
  else:
    wrapped = hk.remat(fn, prevent_cse=prevent_cse)
  return layer_stack.layer_stack(num_blocks, use_rng=use_rng, name=name)(wrapped)(init_x)
