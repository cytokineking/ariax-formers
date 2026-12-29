# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Strict-O(N^2)-HBM, zero-atomic Pallas Mosaic TPU Flash Triangle Attention.

Implements AlphaFold 2 / Evoformer triangle attention (shared ``tri_bias`` of
shape ``[H, S, S]`` broadcast across batch ``B``) using Google Cloud TPU
Pallas Mosaic kernels with:

- ``[B, H, D, S]`` internal layout so VMEM rows align to TPU 128-lane vector
  registers without head-dim padding waste.
- Zero ``O(N^3)`` attention-matrix HBM materialization in forward or backward.
- Zero HBM atomics in backward (batch reduction into FP32 VMEM accumulator).
- Exact dead-row zeroing (all-masked key rows produce exact 0 output and exact
  0 gradients with zero NaN or ``dBias`` leakage).
- Chip-aware dispatch queried from ``pltpu.get_tpu_info()`` across ``v5e``
  (128x128 MXU, 128 MiB VMEM) and ``v6e`` (256x256 MXU, 128 MiB VMEM):

  * ``bchunk`` (default ``S < 320`` on v5e, ``S < 192`` on v6e): batch-chunked
    ``jax.checkpoint`` XLA attention with FP32 softmax and strict ``O(S^2)``
    bounded working memory — beats Pallas loop overhead on small lengths
    (``N=179``: 1.9x faster than Pallas, 2.1x faster than stock ``chunked``;
    ``N=242``: 1.7x faster than Pallas, 3.1x faster than stock ``chunked``).
  * ``all_h_1pass`` (default Pallas path for ``S <= ~1280`` at ``H=4``):
    single-grid ``grid=(B,)`` keeping all heads of ``tri_bias`` and FP32
    ``dBias`` resident in VMEM with 1-pass fused ``dQ/dK/dV/dBias`` backward,
    zero ``S`` padding, and 0 MiB kernel temp in forward (``N=457``: 4.0x
    faster than stock ``chunked`` and 17x less temp HBM; ``N=617``: 4.3x
    faster and 24x less temp HBM on ``v5e-1``).
  * ``per_head_1pass``: ``grid=(H, B)`` 1-pass fused backward when all heads
    together exceed the VMEM budget (e.g., large ``H`` or ``S ~ 1280..1800``).
  * ``tiled_3pass``: ``128x128`` online-softmax forward + 3-pass zero-atomic
    backward (``dKV``, ``dQ``, ``dBias`` with ``B`` as innermost ``"arbitrary"``
    reduction dim) for arbitrarily long sequences exceeding single-head VMEM.
"""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import importlib.metadata
import os
import threading
import warnings
from collections.abc import Mapping

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np

from ariax_formers.tpu import _env as _tpu_env, _tpu

_LOG2E = 1.4426950408889634
_DEFAULT_VMEM_BYTES = 128 * 1024 * 1024  # v5e / v6e TensorCore VMEM
_DEFAULT_MXU_SIZE = 128
_DEFAULT_VMEM_BUDGET_FRAC = 0.60
_DEFAULT_KERNEL_VMEM_LIMIT_FRAC = 0.8125  # 104 MiB on 128 MiB VMEM
_DEFAULT_SMALL_S_THRESHOLD = 320  # Empirically calibrated on v5e-1 (bchunk <=256; all_h_1pass >=320)
_DEFAULT_BCHUNK_SIZE = 32
_DEFAULT_V5P_PER_HEAD_MIN_SEQ = 128
_DEFAULT_V5P_PER_HEAD_MIN_SEQ_VAL = 320
_DEFAULT_PALLAS_FWD_BLOCK_B_V6E_LONG = 4
_DEFAULT_PALLAS_FWD_BLOCK_B_AUTO = 2
_DEFAULT_PALLAS_BWD_BLOCK_B = 1
_ALLOWED_PALLAS_BLOCK_B = (8, 4, 2, 1)
_MODE_TO_IMPL = {
    "all_h_1pass": "pallas_all_h",
    "per_head_1pass": "pallas_per_head",
    "tiled_3pass": "pallas_tiled",
    "bchunk": "bchunk",
}
_CANONICAL_MODE_MAP = {k: k for k in _MODE_TO_IMPL} | {v: k for k, v in _MODE_TO_IMPL.items()}
_VALID_IMPLS = frozenset({"auto", "pallas", *_MODE_TO_IMPL.values()})
_FALLBACK_ENV_IMPLS = frozenset({"xla", "chunked", "stock"})

_SELFTEST_CACHE: dict[tuple, bool] = {}
_SELFTEST_LOCK = threading.Lock()
_MODE_OVERRIDE_CTX: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tc2_tri_attn_mode_override", default=None
)
_CORE_V2_OVERRIDE_CTX: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "tc2_tri_attn_core_v2_override", default=None
)
_DISPATCH_CAPTURE_CTX: contextvars.ContextVar[list[dict] | None] = contextvars.ContextVar(
    "tc2_tri_attn_dispatch_capture", default=None
)


@dataclasses.dataclass(frozen=True)
class TriAttnPlan(Mapping):
    """Immutable, hashable execution plan mapping (``dict(plan)`` is JSON-serializable)."""

    chip: str
    mode: str
    batch: int
    heads: int
    head_dim: int
    seq_len: int
    s_pad: int
    block_b: int
    block_q: int
    block_k: int
    small_threshold: int
    vmem_bytes: int
    vmem_limit_bytes: int
    est_all_h_vmem_bytes: int
    est_per_head_vmem_bytes: int
    mxu_size: int
    pallas_block_b: int = 1
    pallas_fwd_block_b: int = 1
    pallas_bwd_block_b: int = 1
    lhs_orient: int = 0
    bwd_b_f32_cache: bool = False
    v5p_per_head_min_seq: int = _DEFAULT_V5P_PER_HEAD_MIN_SEQ
    core_version: str = "v1"

    def __getitem__(self, key: str):
        if key not in _PLAN_FIELD_SET:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self):
        return iter(_PLAN_FIELDS)

    def __len__(self) -> int:
        return len(_PLAN_FIELDS)

    def copy(self) -> dict:
        return dict(self)


_PLAN_FIELDS = tuple(f.name for f in dataclasses.fields(TriAttnPlan))
_PLAN_FIELD_SET = frozenset(_PLAN_FIELDS)


def _pkg_version(pkg: str, default: str | None = "unknown") -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return default


def _device_identity() -> str:
    if not _is_tpu():
        return "non_tpu"
    try:
        return str(getattr(jax.devices()[0], "device_kind", "tpu") or "tpu")
    except Exception:
        return "tpu"


def _mode_cache_key(
    mode: str,
    block_size: int,
    bias_dtype: jnp.dtype,
    head_dim: int,
    *,
    lhs_orient: int = 0,
    bwd_b_f32_cache: bool = False,
    pallas_fwd_block_b: int = 1,
    pallas_bwd_block_b: int = 1,
    core_version: str = "v1",
) -> tuple:
    return (
        mode,
        int(block_size),
        str(jnp.dtype(bias_dtype)),
        int(head_dim),
        int(lhs_orient),
        bool(bwd_b_f32_cache),
        int(pallas_fwd_block_b),
        int(pallas_bwd_block_b),
        str(core_version),
        _device_identity(),
        str(getattr(jax, "__version__", "unknown")),
        _pkg_version("libtpu"),
    )


def is_vmem_compile_error(failure: BaseException) -> bool:
    """Return True when a compilation exception indicates TPU VMEM / Mosaic exhaustion."""
    text = str(failure).lower()
    if "vmem" in text or "vector memory" in text:
        return True
    return "mosaic" in text and (
        "memory" in text or "resource_exhausted" in text or "overflow" in text or "limit" in text
    )


def tri_attn_fallback_ladder(initial_mode: str) -> tuple[str, ...]:
    """Return ordered shape-specific kernel recovery steps after ``initial_mode``."""
    ladder = ("all_h_1pass", "per_head_1pass", "tiled_3pass", "bchunk")
    if initial_mode in ladder:
        return ladder[ladder.index(initial_mode) + 1 :]
    return ()


@contextlib.contextmanager
def tri_attn_mode_override_context(mode: str | None):
    """Temporarily override triangle-attention mode for compile-time VMEM recovery."""
    token = _MODE_OVERRIDE_CTX.set(mode)
    try:
        yield
    finally:
        _MODE_OVERRIDE_CTX.reset(token)


@contextlib.contextmanager
def capture_tri_attn_events():
    """Capture triangle-attention dispatch events emitted within the current scope."""
    events: list[dict] = []
    token = _DISPATCH_CAPTURE_CTX.set(events)
    try:
        yield events
    finally:
        _DISPATCH_CAPTURE_CTX.reset(token)


def _record_dispatch_event(event: dict) -> None:
    sink = _DISPATCH_CAPTURE_CTX.get()
    if sink is not None:
        sink.append(event)


def _is_tpu() -> bool:
    try:
        return jax.default_backend().lower() == "tpu"
    except Exception:
        return False


def _get_tpu_hw() -> tuple[int, int, str]:
    """Return ``(vmem_capacity_bytes, mxu_column_size, chip_label)``."""
    if not _is_tpu():
        return _DEFAULT_VMEM_BYTES, _DEFAULT_MXU_SIZE, "non_tpu"
    try:
        from jax.experimental.pallas import tpu as pltpu

        ti = pltpu.get_tpu_info()
        vmem = int(getattr(ti, "vmem_capacity_bytes", 0) or _DEFAULT_VMEM_BYTES)
        mxu = int(getattr(ti, "mxu_column_size", 0) or _DEFAULT_MXU_SIZE)
        cv = getattr(ti, "chip_version", None)
        label = str(getattr(cv, "value", cv) or "tpu")
        return vmem, mxu, label
    except Exception:
        return _DEFAULT_VMEM_BYTES, _DEFAULT_MXU_SIZE, "tpu"


def _disk_qual_key(namespace: str, subkey: tuple) -> str | None:
    """Only persist results for an identifiable live TPU runtime."""
    if not _tpu.tpu_disk_qual_cache_enabled():
        return None
    # CPU interpret tests can override both _is_tpu and the backend name.
    try:
        if jax.default_backend() != "tpu" or jax.devices()[0].platform != "tpu":
            return None
    except Exception:
        return None
    chip = _get_tpu_hw()[2]
    libtpu = _pkg_version("libtpu", default=None)
    if not libtpu or chip in ("non_tpu", "tpu", "unknown"):
        return None
    return _tpu.tpu_qual_cache_key(
        namespace=namespace,
        subkey=repr(subkey),
        libtpu_version=libtpu,
        jax_version=jax.__version__,
        chip_version=chip,
    )


def _active_mode_override() -> str | None:
    return _MODE_OVERRIDE_CTX.get()


def _requested_impl_env() -> str:
    try:
        from ariax_formers.tpu import _accel_tpu

        policy = _accel_tpu.active_tpu_runtime_policy()
        if policy is not None:
            return str(policy.tri_attn_impl).strip().lower() or "auto"
    except Exception:
        pass
    return _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_IMPL", "auto").strip().lower() or "auto"


def _is_v5p_chip(chip_label: str | None) -> bool:
    if not chip_label:
        return False
    low = str(chip_label).strip().lower()
    if "v5p" in low or low == "5p":
        return True
    # Cloud TPU v5p reports device_kind="TPU v5" (unlike v5e's "TPU v5 lite").
    return low == "tpu v5"


def _is_v5e_chip(chip_label: str | None) -> bool:
    if not chip_label:
        return False
    low = str(chip_label).strip().lower()
    return "v5e" in low or "v5lite" in low or "v5 lite" in low or low == "5e"


def _get_tpu_num_cores(chip_label: str | None = None) -> int:
    """Return active TensorCore count per chip (2 on v5p Megacore, 1 on v5e/v6e)."""
    if chip_label is None and _is_tpu():
        try:
            from jax.experimental.pallas import tpu as pltpu

            ti = pltpu.get_tpu_info()
            nc = int(getattr(ti, "num_cores", 0) or 0)
            if nc > 0:
                return nc
        except Exception:
            pass
    elif _is_tpu() and str(chip_label).strip().lower() in ("tpu", ""):
        try:
            from jax.experimental.pallas import tpu as pltpu

            ti = pltpu.get_tpu_info()
            nc = int(getattr(ti, "num_cores", 0) or 0)
            if nc > 0:
                return nc
        except Exception:
            pass
    return 2 if _is_v5p_chip(chip_label) else 1


def _normalize_impl(impl: str | None) -> str:
    raw = _requested_impl_env() if impl is None else str(impl).strip().lower()
    raw = _MODE_TO_IMPL.get(raw, raw)
    if raw in _VALID_IMPLS:
        return raw
    return "auto"


def _resolve_fwd_b_cache_opt(fwd_b_cache: bool | None = None) -> bool | None:
    """Resolve explicit ``BC2_TPU_TRI_ATTN_FWD_B_CACHE`` override or ``None`` (auto)."""
    if fwd_b_cache is not None:
        return bool(fwd_b_cache)
    raw = _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_FWD_B_CACHE", "").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    return None


def _small_s_threshold(mxu_size: int, *, chip: str | None = None) -> int:
    """Return threshold below which ``bchunk`` beats Pallas loop overhead."""
    override = _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_SMALL_THRESHOLD", "").strip()
    if override:
        try:
            return max(0, int(override))
        except ValueError:
            pass
    # v5p Megacore (2.76 TB/s HBM, 128x128 MXU): live N=192 benchmark confirmed
    # native Pallas (292.2 ms, 76.36 traj/hr) beats bchunk (316.0 ms, 66.27 traj/hr).
    if _is_v5p_chip(chip):
        return 0
    # v5e (128 MXU) empirical crossover is S=320 (bchunk faster <=256; all_h_1pass
    # is -32.5% faster grad / -33.2% faster val at S=320 and 2.8-4.3x faster >=457).
    # v6e full-model traces favor Core v1.5 from S=192. Saving O + LSE
    # avoids replaying the bchunk scan and its dynamic slices under remat.
    return 192 if mxu_size >= 256 else _DEFAULT_SMALL_S_THRESHOLD


def _parse_lhs_orient_request(lhs_orient: int | str | None = None) -> int | str:
    """Parse ``BC2_TPU_TRI_ATTN_LHS_ORIENT`` (default ``'auto'``; accepts ``0|1|2|'auto'``)."""
    if lhs_orient is not None:
        if isinstance(lhs_orient, (int, np.integer)) and not isinstance(lhs_orient, bool):
            val = int(lhs_orient)
            if val in (0, 1, 2):
                return val
            raise ValueError(f"Unsupported lhs_orient={lhs_orient!r}; expected 'auto', 0, 1, or 2")
        text = str(lhs_orient).strip().lower()
        if not text or text == "auto":
            return "auto"
        if text in ("0", "false", "off", "no"):
            return 0
        if text in ("1", "true", "on", "yes"):
            return 1
        if text == "2":
            return 2
        raise ValueError(f"Unsupported lhs_orient={lhs_orient!r}; expected 'auto', 0, 1, or 2")
    raw = _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_LHS_ORIENT", "").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in ("0", "false", "off", "no"):
        return 0
    if raw in ("1", "true", "on", "yes"):
        return 1
    if raw == "2":
        return 2
    return "auto"


def _resolve_lhs_orient(
    lhs_orient: int | str | None = None,
    *,
    mxu_size: int | None = None,
    seq_len: int | None = None,
) -> int:
    """Resolve ``BC2_TPU_TRI_ATTN_LHS_ORIENT`` (``'auto'`` -> ``2`` on v6e+ ``384<=S<=768``, else ``0``)."""
    req = _parse_lhs_orient_request(lhs_orient)
    if req != "auto":
        return int(req)
    # Empirically calibrated on live v6e-1: lhs=2 wins both fwd/bwd at S=480 (-3.8% bwd)
    # and S=640 (-6.8% bwd, 1.108x combined), while lhs=0 ties/wins at S=192 and S=800;
    # lhs=1 hurts bwd by +30..57% everywhere (opt-in only).
    if mxu_size is not None and seq_len is not None:
        if int(mxu_size) >= 256 and 384 <= int(seq_len) <= 768:
            return 2
    return 0


def _resolve_bwd_b_f32_cache_opt(bwd_b_f32_cache: bool | None = None) -> bool | None:
    """Resolve explicit ``BC2_TPU_TRI_ATTN_BWD_B_F32_CACHE`` override or ``None`` when unset."""
    if bwd_b_f32_cache is not None:
        return bool(bwd_b_f32_cache)
    raw = _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_BWD_B_F32_CACHE", "").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    return None


def _resolve_bwd_b_f32_cache(bwd_b_f32_cache: bool | None = None) -> bool:
    """Resolve ``BC2_TPU_TRI_ATTN_BWD_B_F32_CACHE`` (Core v1 default ``False`` — opt-in ``=1``)."""
    opt = _resolve_bwd_b_f32_cache_opt(bwd_b_f32_cache)
    return bool(opt) if opt is not None else False


def _parse_block_b_token(raw: int | str | None, *, name: str, allow_auto: bool = True) -> int | str | None:
    if raw is None:
        return None
    if isinstance(raw, (int, np.integer)) and not isinstance(raw, bool):
        val = int(raw)
        if val in _ALLOWED_PALLAS_BLOCK_B:
            return val
        raise ValueError(
            f"Unsupported {name}={raw!r}; expected {'auto or ' if allow_auto else ''}one of (1, 2, 4, 8)"
        )
    text = str(raw).strip().lower()
    if not text:
        return None
    if text == "auto":
        return "auto" if allow_auto else 1
    try:
        val = int(text)
    except ValueError:
        return "auto" if allow_auto else 1
    return val if val in _ALLOWED_PALLAS_BLOCK_B else ("auto" if allow_auto else 1)


def _parse_pallas_block_b_requests(
    pallas_block_b: int | str | None = None,
    pallas_fwd_block_b: int | str | None = None,
    pallas_bwd_block_b: int | str | None = None,
) -> tuple[int | str, int | str]:
    """Resolve ``(req_fwd_bb, req_bwd_bb)`` respecting individual > legacy overrides."""
    legacy_arg = _parse_block_b_token(pallas_block_b, name="pallas_block_b", allow_auto=True)
    fwd_arg = _parse_block_b_token(pallas_fwd_block_b, name="pallas_fwd_block_b", allow_auto=True)
    bwd_arg = _parse_block_b_token(pallas_bwd_block_b, name="pallas_bwd_block_b", allow_auto=True)

    legacy_env = _parse_block_b_token(
        _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_BLOCK_B", ""), name="BC2_TPU_TRI_ATTN_BLOCK_B", allow_auto=True
    )
    fwd_env = _parse_block_b_token(
        _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_FWD_BLOCK_B", ""), name="BC2_TPU_TRI_ATTN_FWD_BLOCK_B", allow_auto=True
    )
    bwd_env = _parse_block_b_token(
        _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_BWD_BLOCK_B", ""), name="BC2_TPU_TRI_ATTN_BWD_BLOCK_B", allow_auto=True
    )

    # Precedence: explicit fwd/bwd arg > explicit legacy arg > explicit fwd/bwd env > legacy env > defaults.
    if fwd_arg is not None:
        req_fwd: int | str = fwd_arg
    elif isinstance(legacy_arg, int):
        req_fwd = legacy_arg
    elif fwd_env is not None:
        req_fwd = fwd_env
    elif isinstance(legacy_env, int):
        req_fwd = legacy_env
    else:
        req_fwd = "auto"

    if bwd_arg is not None:
        req_bwd: int | str = 1 if bwd_arg == "auto" else bwd_arg
    elif isinstance(legacy_arg, int):
        req_bwd = legacy_arg
    elif bwd_env is not None:
        req_bwd = 1 if bwd_env == "auto" else bwd_env
    elif isinstance(legacy_env, int):
        req_bwd = legacy_env
    else:
        req_bwd = _DEFAULT_PALLAS_BWD_BLOCK_B

    return req_fwd, req_bwd


def _v5p_per_head_min_seq(override: int | None = None, *, role: str = "grad") -> int:
    """Resolve the v5p per-head threshold from the argument, environment, then role."""
    if override is not None:
        return max(0, int(override))
    raw = _tpu_env.get_tpu_env("BC2_TPU_V5P_PER_HEAD_MIN_SEQ", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    # Forward already splits B across Megacore cores. Backward reduces dBias
    # serially over B, so splitting heads pays off at shorter lengths.
    if str(role).strip().lower() == "val":
        return _DEFAULT_V5P_PER_HEAD_MIN_SEQ_VAL
    return _DEFAULT_V5P_PER_HEAD_MIN_SEQ


def _est_all_h_vmem_bytes(
    h: int,
    d: int,
    s: int,
    bias_bytes: int = 2,
    *,
    block_b: int = 1,
    bwd_b_f32_cache: bool = False,
) -> int:
    # Resident tri_bias[H,S,S] + db_ref[H,S,S] + db_acc[H,S,S] FP32 (+ optional
    # b_f32_cache[H,S,S] FP32 in backward) + 4 FP32 (S,S) scratch matrices
    # (logits/u/dp/ds) + double-buffered q/k/v/o/do/dq/dk/dv, stat[bb,2*H,S],
    # and sublane-padded mask[1,bb,S] scaled by block_b.
    ss = s * s
    bb = max(1, int(block_b))
    bias_buf = h * ss * (2 * bias_bytes + 4) + (h * ss * 4 if bwd_b_f32_cache else 0)
    work_buf = 16 * ss
    vec_buf = 16 * bb * h * d * s * 2
    stat_buf = 2 * bb * 2 * h * s * 4
    mask_buf = 2 * max(8, bb) * s * 4
    return bias_buf + work_buf + vec_buf + stat_buf + mask_buf


def _est_per_head_vmem_bytes(
    d: int,
    s: int,
    bias_bytes: int = 2,
    *,
    block_b: int = 1,
    bwd_b_f32_cache: bool = False,
) -> int:
    ss = s * s
    bb = max(1, int(block_b))
    bias_buf = ss * (2 * bias_bytes + 4) + (ss * 4 if bwd_b_f32_cache else 0)
    work_buf = 16 * ss
    vec_buf = 16 * bb * d * s * 2
    stat_buf = 2 * bb * 2 * s * 4
    mask_buf = 2 * max(8, bb) * s * 4
    return bias_buf + work_buf + vec_buf + stat_buf + mask_buf


def _est_all_h_fwd_vmem_bytes(
    h: int,
    d: int,
    s: int,
    bias_bytes: int = 2,
    *,
    block_b: int = 1,
) -> int:
    # Forward-only: resident tri_bias[H,S,S] + 2 FP32 (S,S) scratch matrices
    # (logits/p) + double-buffered q/k/v/o, stat[bb,2*H,S], and padded mask[1,bb,S].
    ss = s * s
    bb = max(1, int(block_b))
    bias_buf = h * ss * bias_bytes
    work_buf = 8 * ss
    vec_buf = 8 * bb * h * d * s * 2
    stat_buf = 2 * bb * 2 * h * s * 4
    mask_buf = 2 * max(8, bb) * s * 4
    return bias_buf + work_buf + vec_buf + stat_buf + mask_buf


def _est_per_head_fwd_vmem_bytes(
    d: int,
    s: int,
    bias_bytes: int = 2,
    *,
    block_b: int = 1,
) -> int:
    ss = s * s
    bb = max(1, int(block_b))
    bias_buf = ss * bias_bytes
    work_buf = 8 * ss
    vec_buf = 8 * bb * d * s * 2
    stat_buf = 2 * bb * 2 * s * 4
    mask_buf = 2 * max(8, bb) * s * 4
    return bias_buf + work_buf + vec_buf + stat_buf + mask_buf


def _select_pallas_block_b(
    mode: str,
    batch: int,
    heads: int,
    head_dim: int,
    seq_len: int,
    bias_bytes: int,
    req_bb: int | str,
    *,
    budget_bytes: int,
    vmem_limit_bytes: int,
    is_fwd: bool = False,
    mxu_size: int = _DEFAULT_MXU_SIZE,
    core_v2: bool = False,
) -> int:
    """Select ``block_b`` in ``{1, 2, 4, 8}`` dividing ``batch`` and fitting VMEM."""
    if mode not in ("all_h_1pass", "per_head_1pass") or batch <= 1:
        return 1
    if req_bb == "auto":
        if is_fwd and int(mxu_size) >= 256 and seq_len >= 480:
            cap = _DEFAULT_PALLAS_FWD_BLOCK_B_V6E_LONG
        elif is_fwd:
            cap = _DEFAULT_PALLAS_FWD_BLOCK_B_AUTO
        else:
            cap = _DEFAULT_PALLAS_BWD_BLOCK_B
        vmem_cap = budget_bytes
    else:
        cap = int(req_bb)
        vmem_cap = vmem_limit_bytes
    h_eff = heads if mode == "all_h_1pass" else 1
    for cand in _ALLOWED_PALLAS_BLOCK_B:
        if cand > cap:
            continue
        if batch % cand != 0:
            continue
        if core_v2:
            est = (
                _est_core_v2_fwd_vmem_bytes(
                    h_eff, head_dim, seq_len, bias_bytes, block_b=cand, use_b_cache=(batch > cand)
                )
                if is_fwd
                else _est_core_v2_bwd_vmem_bytes(
                    h_eff, head_dim, seq_len, bias_bytes, block_b=cand, use_b_cache=False
                )
            )
        elif mode == "all_h_1pass":
            est = (
                _est_all_h_fwd_vmem_bytes(heads, head_dim, seq_len, bias_bytes, block_b=cand)
                if is_fwd
                else _est_all_h_vmem_bytes(heads, head_dim, seq_len, bias_bytes, block_b=cand)
            )
        else:
            est = (
                _est_per_head_fwd_vmem_bytes(head_dim, seq_len, bias_bytes, block_b=cand)
                if is_fwd
                else _est_per_head_vmem_bytes(head_dim, seq_len, bias_bytes, block_b=cand)
            )
        if est <= vmem_cap:
            return cand
    return 1


def _select_bwd_b_f32_cache(
    mode: str,
    batch: int,
    heads: int,
    head_dim: int,
    seq_len: int,
    bias_bytes: int,
    pallas_block_b: int,
    req_cache: bool,
    *,
    budget_bytes: int,
    core_v2: bool = False,
) -> bool:
    """Enable serial-backward FP32 bias cache only when beneficial and within VMEM budget."""
    if not req_cache or mode not in ("all_h_1pass", "per_head_1pass"):
        return False
    if batch <= pallas_block_b:
        return False
    if not core_v2 and bias_bytes >= 4:
        return False
    if core_v2:
        h_eff = heads if mode == "all_h_1pass" else 1
        est = _est_core_v2_bwd_vmem_bytes(
            h_eff, head_dim, seq_len, bias_bytes, block_b=pallas_block_b, use_b_cache=True
        )
    elif mode == "all_h_1pass":
        est = _est_all_h_vmem_bytes(
            heads, head_dim, seq_len, bias_bytes, block_b=pallas_block_b, bwd_b_f32_cache=True
        )
    else:
        est = _est_per_head_vmem_bytes(
            head_dim, seq_len, bias_bytes, block_b=pallas_block_b, bwd_b_f32_cache=True
        )
    return est <= budget_bytes


def _select_bchunk_size(h: int, s: int, vmem_bytes: int) -> int:
    # Keep working activations (bb * H * S^2 * 4B FP32) comfortably in VMEM.
    budget = int(vmem_bytes * 0.45)
    bytes_per_row = max(1, h * s * s * 4)
    cap = max(1, budget // bytes_per_row)
    bb = _DEFAULT_BCHUNK_SIZE
    while bb > 1 and bb > cap:
        bb //= 2
    return max(1, bb)


def _resolve_bchunk_block_b(
    h: int,
    s: int,
    vmem_bytes: int,
    bchunk_block_b: int | None = None,
) -> int:
    if bchunk_block_b is not None:
        bb = int(bchunk_block_b)
        if bb <= 0:
            raise ValueError(f"Expected positive bchunk_block_b, got {bchunk_block_b!r}")
        return bb
    raw = _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _select_bchunk_size(h, s, vmem_bytes)


def _tiled_block_size(block_size: int | None = None, *, mxu_size: int | None = None) -> int:
    if block_size is not None:
        bs = int(block_size)
        if bs in (128, 256):
            return bs
        raise ValueError(f"Unsupported tiled block_size={block_size!r}; expected 128 or 256")
    raw = _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_BLOCK_SIZE", "").strip()
    if raw:
        try:
            val = int(raw)
            if val in (128, 256):
                return val
        except ValueError:
            pass
    # v6e (256x256 MXU) full-model tiled_3pass benchmark: bs=256 is 1.65x-2.57x
    # faster end-to-end (N=384/480/640) with faster cold compile and ~0 B extra HBM.
    if mxu_size is None:
        _, mxu_size, _ = _get_tpu_hw()
    return 256 if int(mxu_size) >= 256 else 128


def select_tpu_tri_attn_plan(
    batch: int,
    heads: int,
    head_dim: int,
    seq_len: int,
    *,
    bias_dtype_bytes: int = 2,
    vmem_bytes: int | None = None,
    mxu_size: int | None = None,
    chip: str | None = None,
    impl: str | None = None,
    block_size: int | None = None,
    bchunk_block_b: int | None = None,
    pallas_block_b: int | str | None = None,
    pallas_fwd_block_b: int | str | None = None,
    pallas_bwd_block_b: int | str | None = None,
    lhs_orient: int | str | None = None,
    bwd_b_f32_cache: bool | None = None,
    v5p_per_head_min_seq: int | None = None,
    role: str | None = None,
    core_v2: bool | str | None = None,
) -> TriAttnPlan:
    """Choose immutable strict-O(N^2)-HBM execution plan for TPU triangle attention."""
    if role is None:
        from ariax_formers.tpu import _accel_tpu

        policy = _accel_tpu.active_tpu_runtime_policy()
        role = policy.role if policy is not None else "grad"
    if vmem_bytes is None or mxu_size is None:
        hw_vmem, hw_mxu, hw_chip = _get_tpu_hw()
        vmem_bytes = hw_vmem if vmem_bytes is None else int(vmem_bytes)
        mxu_size = hw_mxu if mxu_size is None else int(mxu_size)
        chip = hw_chip if chip is None else str(chip)
    else:
        chip = "explicit" if chip is None else str(chip)

    mode_req = _normalize_impl(impl)
    req_core_version = _resolve_core_version(core_v2)
    use_core_v2 = req_core_version == "v1.5"
    budget = int(vmem_bytes * _DEFAULT_VMEM_BUDGET_FRAC)
    vmem_limit = int(vmem_bytes * _DEFAULT_KERNEL_VMEM_LIMIT_FRAC)
    small_thr = _small_s_threshold(mxu_size, chip=chip)
    bs = _tiled_block_size(block_size, mxu_size=mxu_size)
    block_q = bs
    block_k = bs
    s_pad = ((seq_len + block_q - 1) // block_q) * block_q
    if use_core_v2:
        est_all_h = _est_core_v2_bwd_vmem_bytes(
            heads, head_dim, seq_len, bias_dtype_bytes, block_b=1, use_b_cache=False
        )
        est_per_h = _est_core_v2_bwd_vmem_bytes(
            1, head_dim, seq_len, bias_dtype_bytes, block_b=1, use_b_cache=False
        )
    else:
        est_all_h = _est_all_h_vmem_bytes(heads, head_dim, seq_len, bias_dtype_bytes)
        est_per_h = _est_per_head_vmem_bytes(head_dim, seq_len, bias_dtype_bytes)
    bb = _resolve_bchunk_block_b(heads, seq_len, vmem_bytes, bchunk_block_b)
    v5p_min_seq = _v5p_per_head_min_seq(v5p_per_head_min_seq, role=role)
    eff_lhs_orient = _resolve_lhs_orient(lhs_orient, mxu_size=mxu_size, seq_len=seq_len)
    b_cache_opt = _resolve_bwd_b_f32_cache_opt(bwd_b_f32_cache)
    req_b_cache = (b_cache_opt is not False) if use_core_v2 else bool(b_cache_opt)
    req_fwd_bb, req_bwd_bb = _parse_pallas_block_b_requests(
        pallas_block_b, pallas_fwd_block_b, pallas_bwd_block_b
    )
    prefer_per_head_megacore = _is_v5p_chip(chip) and seq_len >= v5p_min_seq and heads > 1

    if mode_req == "bchunk":
        mode = "bchunk"
    elif mode_req == "pallas_tiled":
        mode = "tiled_3pass"
    elif mode_req == "pallas_per_head":
        mode = "per_head_1pass" if est_per_h <= vmem_limit else "tiled_3pass"
    elif mode_req == "pallas_all_h":
        if est_all_h <= vmem_limit:
            mode = "all_h_1pass"
        elif est_per_h <= vmem_limit:
            mode = "per_head_1pass"
        else:
            mode = "tiled_3pass"
    elif mode_req == "pallas":
        if prefer_per_head_megacore and est_per_h <= budget:
            mode = "per_head_1pass"
        elif est_all_h <= budget:
            mode = "all_h_1pass"
        elif est_per_h <= budget:
            mode = "per_head_1pass"
        else:
            mode = "tiled_3pass"
    else:  # "auto"
        if seq_len < small_thr:
            mode = "bchunk"
        elif prefer_per_head_megacore and est_per_h <= budget:
            mode = "per_head_1pass"
        elif est_all_h <= budget:
            mode = "all_h_1pass"
        elif est_per_h <= budget:
            mode = "per_head_1pass"
        else:
            mode = "tiled_3pass"

    eff_fwd_bb = _select_pallas_block_b(
        mode,
        batch,
        heads,
        head_dim,
        seq_len,
        bias_dtype_bytes,
        req_fwd_bb,
        budget_bytes=budget,
        vmem_limit_bytes=vmem_limit,
        is_fwd=True,
        mxu_size=mxu_size,
        core_v2=use_core_v2,
    )
    eff_bwd_bb = _select_pallas_block_b(
        mode,
        batch,
        heads,
        head_dim,
        seq_len,
        bias_dtype_bytes,
        req_bwd_bb,
        budget_bytes=budget,
        vmem_limit_bytes=vmem_limit,
        is_fwd=False,
        mxu_size=mxu_size,
        core_v2=use_core_v2,
    )
    eff_b_cache = _select_bwd_b_f32_cache(
        mode,
        batch,
        heads,
        head_dim,
        seq_len,
        bias_dtype_bytes,
        eff_bwd_bb,
        req_b_cache,
        budget_bytes=budget,
        core_v2=use_core_v2,
    )
    if mode == "all_h_1pass":
        if use_core_v2:
            est_all_h = max(
                _est_core_v2_fwd_vmem_bytes(
                    heads, head_dim, seq_len, bias_dtype_bytes,
                    block_b=eff_fwd_bb, use_b_cache=(batch > eff_fwd_bb),
                ),
                _est_core_v2_bwd_vmem_bytes(
                    heads, head_dim, seq_len, bias_dtype_bytes,
                    block_b=eff_bwd_bb, use_b_cache=eff_b_cache,
                ),
            )
            est_per_h = _est_core_v2_bwd_vmem_bytes(
                1, head_dim, seq_len, bias_dtype_bytes, block_b=1, use_b_cache=False
            )
        else:
            est_all_h = max(
                _est_all_h_fwd_vmem_bytes(heads, head_dim, seq_len, bias_dtype_bytes, block_b=eff_fwd_bb),
                _est_all_h_vmem_bytes(
                    heads, head_dim, seq_len, bias_dtype_bytes,
                    block_b=eff_bwd_bb, bwd_b_f32_cache=eff_b_cache,
                ),
            )
            est_per_h = _est_per_head_vmem_bytes(head_dim, seq_len, bias_dtype_bytes)
    elif mode == "per_head_1pass":
        if use_core_v2:
            est_all_h = _est_core_v2_bwd_vmem_bytes(
                heads, head_dim, seq_len, bias_dtype_bytes, block_b=1, use_b_cache=False
            )
            est_per_h = max(
                _est_core_v2_fwd_vmem_bytes(
                    1, head_dim, seq_len, bias_dtype_bytes,
                    block_b=eff_fwd_bb, use_b_cache=(batch > eff_fwd_bb),
                ),
                _est_core_v2_bwd_vmem_bytes(
                    1, head_dim, seq_len, bias_dtype_bytes,
                    block_b=eff_bwd_bb, use_b_cache=eff_b_cache,
                ),
            )
        else:
            est_all_h = _est_all_h_vmem_bytes(heads, head_dim, seq_len, bias_dtype_bytes)
            est_per_h = max(
                _est_per_head_fwd_vmem_bytes(head_dim, seq_len, bias_dtype_bytes, block_b=eff_fwd_bb),
                _est_per_head_vmem_bytes(
                    head_dim, seq_len, bias_dtype_bytes,
                    block_b=eff_bwd_bb, bwd_b_f32_cache=eff_b_cache,
                ),
            )
    elif use_core_v2:
        est_all_h = _est_core_v2_bwd_vmem_bytes(
            heads, head_dim, seq_len, bias_dtype_bytes, block_b=1, use_b_cache=False
        )
        est_per_h = _est_core_v2_bwd_vmem_bytes(
            1, head_dim, seq_len, bias_dtype_bytes, block_b=1, use_b_cache=False
        )
    else:
        est_all_h = _est_all_h_vmem_bytes(heads, head_dim, seq_len, bias_dtype_bytes)
        est_per_h = _est_per_head_vmem_bytes(head_dim, seq_len, bias_dtype_bytes)
    eff_core_version = req_core_version if mode in ("all_h_1pass", "per_head_1pass") else "v1"

    return TriAttnPlan(
        chip=chip,
        mode=mode,
        batch=int(batch),
        heads=int(heads),
        head_dim=int(head_dim),
        seq_len=int(seq_len),
        s_pad=int(s_pad),
        block_b=int(bb),
        block_q=int(block_q),
        block_k=int(block_k),
        small_threshold=int(small_thr),
        vmem_bytes=int(vmem_bytes),
        vmem_limit_bytes=int(vmem_limit),
        est_all_h_vmem_bytes=int(est_all_h),
        est_per_head_vmem_bytes=int(est_per_h),
        mxu_size=int(mxu_size),
        pallas_block_b=int(eff_bwd_bb),
        pallas_fwd_block_b=int(eff_fwd_bb),
        pallas_bwd_block_b=int(eff_bwd_bb),
        lhs_orient=int(eff_lhs_orient),
        bwd_b_f32_cache=bool(eff_b_cache),
        v5p_per_head_min_seq=int(v5p_min_seq),
        core_version=eff_core_version,
    )


def _normalize_seq_mask(seq_mask: jax.Array, batch: int, seq_len: int) -> jax.Array:
    """Normalize ``seq_mask`` to float32 ``[B, 1, S]`` with values in ``{0.0, 1.0}``."""
    m = jnp.asarray(seq_mask)
    if m.ndim == 2:
        m = m[:, None, :]
    elif m.ndim != 3 or m.shape[1] != 1:
        raise ValueError(f"Expected seq_mask shape (B, S) or (B, 1, S), got {m.shape}")
    if m.shape[0] == 1 and batch > 1:
        m = jnp.broadcast_to(m, (batch, 1, m.shape[2]))
    if m.shape[0] != batch or m.shape[2] != seq_len:
        raise ValueError(
            f"seq_mask shape {m.shape} incompatible with batch={batch}, seq_len={seq_len}"
        )
    if m.dtype == jnp.bool_:
        return m.astype(jnp.float32)
    return (m > 0.5).astype(jnp.float32)


def _pad_last_dim_to_multiple(x: jax.Array, multiple: int, value: float = 0.0) -> jax.Array:
    s = int(x.shape[-1])
    pad = (-s) % multiple
    if pad == 0:
        return x
    pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad)]
    return jnp.pad(x, pad_width, constant_values=jnp.asarray(value, dtype=x.dtype))


def _pad_2d_square_to_multiple(tb: jax.Array, multiple: int) -> jax.Array:
    s = int(tb.shape[-1])
    pad = (-s) % multiple
    if pad == 0:
        return tb
    return jnp.pad(tb, ((0, 0), (0, pad), (0, pad)), constant_values=jnp.asarray(0.0, dtype=tb.dtype))


# ---------------------------------------------------------------------------
# Path 1: Batch-chunked XLA attention (strict O(S^2) bounded memory, small S)
# ---------------------------------------------------------------------------


def _bchunk_attention_bhds(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    tri_bias: jax.Array,
    seq_mask_3d: jax.Array,
    scale: float,
    block_b: int,
) -> jax.Array:
    """Batch-chunked ``jax.checkpoint`` XLA attention in ``[B, H, D, S]`` layout."""
    batch = int(q.shape[0])
    s = int(q.shape[3])
    out_dtype = q.dtype
    sc_f32 = jnp.asarray(scale, dtype=jnp.float32)
    tb_f32 = tri_bias.astype(jnp.float32)

    @jax.checkpoint
    def _chunk(qb, kb, vb, mb):
        k_bool = mb > 0.5  # [bb, 1, S]
        has_v = jnp.any(k_bool, axis=-1, keepdims=True)  # [bb, 1, 1]
        valid_mask = k_bool[:, :, None, :]  # [bb, 1, 1, S]
        has_v_4d = has_v[:, :, None, :]  # [bb, 1, 1, 1]
        # Zero q/k/v on dead rows (and k/v on masked keys) before dots and pass
        # explicitly finite 0.0 logits on dead rows into softmax so even finite
        # inputs whose Q@K^T overflows to inf yield exact 0.0 output and exact
        # 0.0 (NaN-free) gradients.
        zero_in = jnp.zeros((), dtype=out_dtype)
        qb_safe = jnp.where(has_v_4d, qb, zero_in)
        kb_safe = jnp.where(valid_mask, kb, zero_in)
        vb_safe = jnp.where(valid_mask, vb, zero_in)
        # Promote dot accumulation and bias addition to FP32 to match Pallas kernels.
        logits = (
            jnp.einsum("bhds,bhdt->bhst", qb_safe, kb_safe, preferred_element_type=jnp.float32) * sc_f32
            + tb_f32[None]
        )
        logits = jnp.where(has_v_4d, jnp.where(valid_mask, logits, -jnp.inf), 0.0)
        w_out = jax.nn.softmax(logits, axis=-1).astype(out_dtype)
        o = jnp.einsum("bhst,bhdt->bhds", w_out, vb_safe, preferred_element_type=jnp.float32).astype(
            out_dtype
        )
        return jnp.where(has_v_4d, o, zero_in)

    if block_b >= batch:
        return _chunk(q, k, v, seq_mask_3d)

    num_full = batch // block_b
    rem = batch - num_full * block_b
    h, d, s = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])

    def _scan_step(_, xs):
        qb, kb, vb, mb = xs
        return None, _chunk(qb, kb, vb, mb)

    n_main = num_full * block_b
    _, out_main = jax.lax.scan(
        _scan_step,
        None,
        (
            q[:n_main].reshape((num_full, block_b, h, d, s)),
            k[:n_main].reshape((num_full, block_b, h, d, s)),
            v[:n_main].reshape((num_full, block_b, h, d, s)),
            seq_mask_3d[:n_main].reshape((num_full, block_b, 1, s)),
        ),
    )
    out_main = out_main.reshape((n_main, h, d, s))
    if rem == 0:
        return out_main
    out_rem = _chunk(q[n_main:], k[n_main:], v[n_main:], seq_mask_3d[n_main:])
    return jnp.concatenate([out_main, out_rem], axis=0)


# ---------------------------------------------------------------------------
# Path 2: Pallas Mosaic all-H 1-pass fused backward (default for S >= 384)
# ---------------------------------------------------------------------------


def _one_head_fwd(qv, kv, vv, bv, k_mask, has_v, sc: float, *, need_lse: bool, lhs_orient: int = 1):
    """Single-head FP32-softmax attention step shared by 1-pass Pallas kernels."""
    logits = jnp.dot(qv.T, kv, preferred_element_type=jnp.float32) * sc + bv
    logits_masked = jnp.where(k_mask, logits, -jnp.inf)
    m = jnp.where(has_v, jnp.max(logits_masked, axis=1, keepdims=True), 0.0)
    safe_diff = jnp.where(k_mask, logits - m, 0.0)
    p = jnp.where(k_mask, jnp.exp2(safe_diff * _LOG2E), 0.0)
    l = jnp.sum(p, axis=1, keepdims=True)
    inv_l = jnp.where(has_v, 1.0 / jnp.where(has_v, l, 1.0), 0.0)
    p_norm = (p * inv_l).astype(jnp.bfloat16)
    if lhs_orient in (1, 2):
        # Put [S, S] on LHS and transpose only [S, D] BF16 output (eliminates [S, S] XLU transpose).
        o = jnp.dot(p_norm, vv.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).T
    else:
        o = jnp.dot(vv, p_norm.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    o = jnp.where(has_v, o, jnp.zeros((), dtype=jnp.bfloat16))
    if need_lse:
        return o, jnp.where(has_v, m, 0.0).T, inv_l.T
    return o


def _one_head_bwd_core(
    qv, kv, vv, ov, dov, bv, k_mask, m_vec, inv_l_vec, sc: float, *, lhs_orient: int = 1
):
    """Shift-invariant 1-pass backward core shared by all-H and per-head kernels."""
    # Factor inv_l out of the [S, S] matrix into [D, S] dov_r:
    # exact shift invariance at -2e9/+1e8 with zero [S, S] inv_l mul and zero log2().
    logits = jnp.dot(qv.T, kv, preferred_element_type=jnp.float32) * sc + bv
    u = jnp.exp2(jnp.where(k_mask, logits - m_vec.T, -jnp.inf) * _LOG2E)
    u_bf = u.astype(jnp.bfloat16)
    dov_r_bf = (dov.astype(jnp.float32) * inv_l_vec).astype(jnp.bfloat16)
    # Match BF16-rounded dov_r on both sides of (dp_r - delta_r) so constant-V /
    # uniform-logit inputs preserve the exact zero-sum softmax gradient invariant.
    delta_r = jnp.sum(dov_r_bf.astype(jnp.float32) * ov, axis=0, keepdims=True)
    if lhs_orient == 1:
        # [S, S] on LHS cuts RHS MXU tile loads on 256x256 v6e MXU.
        dv = jnp.dot(u_bf.T, dov_r_bf.T, preferred_element_type=jnp.float32).T
    else:
        dv = jnp.dot(dov_r_bf, u_bf, preferred_element_type=jnp.float32)
    dp_r = jnp.dot(dov_r_bf.T, vv, preferred_element_type=jnp.float32)
    ds = u * (dp_r - delta_r.T)
    ds_bf = ds.astype(jnp.bfloat16)
    if lhs_orient in (1, 2):
        # Put [S, S] on LHS to eliminate the ds_bf.T [S, S] XLU transpose.
        dq = jnp.dot(ds_bf, kv.T, preferred_element_type=jnp.float32).T * sc
    else:
        dq = jnp.dot(kv, ds_bf.T, preferred_element_type=jnp.float32) * sc
    if lhs_orient == 1:
        dk = jnp.dot(ds_bf.T, qv.T, preferred_element_type=jnp.float32).T * sc
    else:
        dk = jnp.dot(qv, ds_bf, preferred_element_type=jnp.float32) * sc
    return dq, dk, dv, ds


def _tiled_fwd_step(
    q_ref, k_ref, v_ref, b_ref, m_ref, acc_ref, mi_ref, li_ref, kj, sc: float, d_dim: int, bq: int
):
    """Online-softmax tile update shared by tiled_3pass LSE and no-LSE forward kernels."""
    from jax.experimental import pallas as pl

    @pl.when(kj == 0)
    def _init():
        acc_ref[...] = jnp.zeros((d_dim, bq), dtype=jnp.float32)
        mi_ref[...] = jnp.zeros((bq, 1), dtype=jnp.float32)
        li_ref[...] = jnp.zeros((bq, 1), dtype=jnp.float32)

    qv, kv, vv = q_ref[0, 0], k_ref[0, 0], v_ref[0, 0]
    bv = b_ref[0].astype(jnp.float32)
    tile_has_k = jnp.sum(m_ref[0]) > 0.5
    k_mask = m_ref[0] > 0.5
    logits = jnp.dot(qv.T, kv, preferred_element_type=jnp.float32) * sc + bv
    m_ij = jnp.where(tile_has_k, jnp.max(jnp.where(k_mask, logits, -jnp.inf), axis=1, keepdims=True), 0.0)
    m_prev = mi_ref[...]
    prev_valid = li_ref[...] > 0.0
    m_new = jnp.where(prev_valid, jnp.where(tile_has_k, jnp.maximum(m_prev, m_ij), m_prev), m_ij)
    alpha = jnp.where(prev_valid, jnp.exp2(jnp.where(prev_valid, m_prev - m_new, 0.0) * _LOG2E), 0.0)
    p = jnp.where(k_mask, jnp.exp2(jnp.where(k_mask, logits - m_new, 0.0) * _LOG2E), 0.0)
    l_new = li_ref[...] * alpha + jnp.sum(p, axis=1, keepdims=True)
    pv = jnp.dot(vv, p.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)
    acc_ref[...] = acc_ref[...] * alpha.T + pv
    mi_ref[...] = m_new
    li_ref[...] = l_new


def _tiled_bwd_ds(q_ref, k_ref, v_ref, b_ref, m_ref, m_stat_ref, do_ref, d_ref, sc: float):
    """Shared tile prologue for tiled_3pass dKV, dQ, and dBias backward kernels."""
    qv, kv, vv = q_ref[0, 0], k_ref[0, 0], v_ref[0, 0]
    bv = b_ref[0].astype(jnp.float32)
    k_mask = m_ref[0] > 0.5
    m_vec = m_stat_ref[0, 0]
    dov_r = do_ref[0, 0]
    dr_vec = d_ref[0, 0]
    logits = jnp.dot(qv.T, kv, preferred_element_type=jnp.float32) * sc + bv
    u = jnp.exp2(jnp.where(k_mask, logits - m_vec.T, -jnp.inf) * _LOG2E)
    dp_r = jnp.dot(dov_r.T, vv, preferred_element_type=jnp.float32)
    ds = u * (dp_r - dr_vec.T)
    return qv, kv, dov_r, u, ds


def _pack_seq_mask_for_block_b(sm: jax.Array, block_b: int, s_dim: int):
    """Pack ``[B, 1, S]`` mask into ``[B//bb, bb, S]`` when ``bb >= 2`` to avoid 8x sublane waste."""
    if block_b == 1:
        return sm
    nb = int(sm.shape[0]) // block_b
    return sm[:, 0, :].reshape((nb, block_b, s_dim))


@functools.lru_cache(maxsize=64)
def _make_all_h_1pass_op(
    scale: float,
    vmem_limit_bytes: int,
    bias_dtype: jnp.dtype,
    lhs_orient: int = 0,
    bwd_b_f32_cache: bool = False,
    block_b: int = 1,
    bwd_block_b: int | None = None,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    sc = float(scale)
    vlim = int(vmem_limit_bytes)
    orient = _resolve_lhs_orient(lhs_orient)
    bb_fwd = int(block_b)
    bb_bwd = bb_fwd if bwd_block_b is None else int(bwd_block_b)
    if bb_fwd not in _ALLOWED_PALLAS_BLOCK_B:
        raise ValueError(f"Unsupported fwd block_b={block_b!r}; expected one of (1, 2, 4, 8)")
    if bb_bwd not in _ALLOWED_PALLAS_BLOCK_B:
        raise ValueError(f"Unsupported bwd_block_b={bwd_block_b!r}; expected one of (1, 2, 4, 8)")
    cache_b_f32 = bool(bwd_b_f32_cache)
    fwd_suffix = f"_b{bb_fwd}" if bb_fwd > 1 else ""
    bwd_suffix = f"_b{bb_bwd}" if bb_bwd > 1 else ""

    def _fwd_call(q, k, v, tb, sm, *, need_lse: bool):
        bb = bb_fwd
        b_dim, h_dim, d_dim, s_dim = q.shape
        if b_dim % bb != 0:
            raise ValueError(f"all_h_1pass batch={b_dim} is not divisible by fwd_block_b={bb}")
        nb = b_dim // bb
        sm_arg = _pack_seq_mask_for_block_b(sm, bb, s_dim)
        sm_spec = (
            pl.BlockSpec((1, 1, s_dim), lambda bi: (bi, 0, 0))
            if bb == 1
            else pl.BlockSpec((1, bb, s_dim), lambda bi: (bi, 0, 0))
        )
        in_specs = [
            pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            sm_spec,
        ]
        cp = pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )
        o_spec = pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0))
        o_sds = jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)

        if need_lse:
            def kernel(q_ref, k_ref, v_ref, b_ref, m_ref, out_ref, stat_ref):
                masks = []
                for sl in range(bb):
                    mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                    masks.append((mv > 0.5, jnp.sum(mv) > 0.5))
                m_grid = [[None] * h_dim for _ in range(bb)]
                r_grid = [[None] * h_dim for _ in range(bb)]
                for h in range(h_dim):
                    bv = b_ref[h].astype(jnp.float32)
                    for sl in range(bb):
                        k_mask, has_v = masks[sl]
                        o, m_t, r_t = _one_head_fwd(
                            q_ref[sl, h], k_ref[sl, h], v_ref[sl, h], bv,
                            k_mask, has_v, sc, need_lse=True, lhs_orient=orient,
                        )
                        out_ref[sl, h] = o
                        # Pack row max and inverse normalizer into one [B, 2*H, S] tile.
                        m_grid[sl][h] = m_t
                        r_grid[sl][h] = r_t
                for sl in range(bb):
                    stat_ref[sl] = jnp.concatenate(m_grid[sl] + r_grid[sl], axis=0)

            return pl.pallas_call(
                kernel,
                out_shape=(o_sds, jax.ShapeDtypeStruct((b_dim, 2 * h_dim, s_dim), jnp.float32)),
                grid=(nb,),
                in_specs=in_specs,
                out_specs=[o_spec, pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0))],
                compiler_params=cp,
                name=f"tc2_tpu_tri_allh_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}{fwd_suffix}",
            )(q, k, v, tb, sm_arg)

        def kernel(q_ref, k_ref, v_ref, b_ref, m_ref, out_ref):
            masks = []
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                masks.append((mv > 0.5, jnp.sum(mv) > 0.5))
            for h in range(h_dim):
                bv = b_ref[h].astype(jnp.float32)
                for sl in range(bb):
                    k_mask, has_v = masks[sl]
                    out_ref[sl, h] = _one_head_fwd(
                        q_ref[sl, h], k_ref[sl, h], v_ref[sl, h], bv,
                        k_mask, has_v, sc, need_lse=False, lhs_orient=orient,
                    )

        return pl.pallas_call(
            kernel,
            out_shape=o_sds,
            grid=(nb,),
            in_specs=in_specs,
            out_specs=o_spec,
            compiler_params=cp,
            name=f"tc2_tpu_tri_allh_fwd_h{h_dim}_d{d_dim}_s{s_dim}{fwd_suffix}",
        )(q, k, v, tb, sm_arg)

    def _bwd_1pass(q, k, v, tb, sm, out, stat, do):
        bb = bb_bwd
        b_dim, h_dim, d_dim, s_dim = q.shape
        if b_dim % bb != 0:
            raise ValueError(f"all_h_1pass backward batch={b_dim} is not divisible by bwd_block_b={bb}")
        nb = b_dim // bb
        use_b_cache = cache_b_f32 and bias_dtype != jnp.float32 and nb > 1
        sm_arg = _pack_seq_mask_for_block_b(sm, bb, s_dim)
        sm_spec = (
            pl.BlockSpec((1, 1, s_dim), lambda bi: (bi, 0, 0))
            if bb == 1
            else pl.BlockSpec((1, bb, s_dim), lambda bi: (bi, 0, 0))
        )

        def kernel(
            q_ref, k_ref, v_ref, b_ref, m_ref, o_ref, stat_ref, do_ref,
            dq_ref, dk_ref, dv_ref, db_ref, db_acc_ref, *extra_scratch,
        ):
            b_idx = pl.program_id(0)
            b_f32_ref = extra_scratch[0] if use_b_cache else None

            @pl.when(b_idx == 0)
            def _init():
                db_acc_ref[...] = jnp.zeros((h_dim, s_dim, s_dim), dtype=jnp.float32)
                if use_b_cache:
                    # Cast shared BF16 bias -> FP32 once across serial arbitrary axis b_idx.
                    for h_i in range(h_dim):
                        b_f32_ref[h_i] = b_ref[h_i].astype(jnp.float32)

            masks = []
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                masks.append((mv > 0.5, jnp.sum(mv) > 0.5))

            for h in range(h_dim):
                bv = b_f32_ref[h] if use_b_cache else b_ref[h].astype(jnp.float32)
                for sl in range(bb):
                    k_mask, has_v = masks[sl]
                    dov = jnp.where(has_v, do_ref[sl, h], jnp.zeros((), dtype=jnp.bfloat16))
                    dq, dk, dv, ds = _one_head_bwd_core(
                        q_ref[sl, h], k_ref[sl, h], v_ref[sl, h],
                        o_ref[sl, h].astype(jnp.float32), dov, bv,
                        k_mask,
                        stat_ref[sl, h:h + 1, :],
                        stat_ref[sl, h_dim + h:h_dim + h + 1, :],
                        sc,
                        lhs_orient=orient,
                    )
                    dq_ref[sl, h] = dq.astype(jnp.bfloat16)
                    dk_ref[sl, h] = dk.astype(jnp.bfloat16)
                    dv_ref[sl, h] = dv.astype(jnp.bfloat16)
                    db_acc_ref[h] = db_acc_ref[h] + ds

            @pl.when(b_idx == (nb - 1))
            def _flush():
                db_ref[...] = db_acc_ref[...].astype(bias_dtype)

        scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)]
        if use_b_cache:
            scratch.append(pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32))

        return pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((h_dim, s_dim, s_dim), bias_dtype),
            ),
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
                sm_spec,
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
                pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
                pl.BlockSpec((bb, h_dim, d_dim, s_dim), lambda bi: (bi, 0, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            ],
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            ),
            name=f"tc2_tpu_tri_allh_bwd_h{h_dim}_d{d_dim}_s{s_dim}{bwd_suffix}",
        )(q, k, v, tb, sm_arg, out, stat, do)

    @jax.custom_vjp
    def _op(q, k, v, tb, sm):
        return _fwd_call(q, k, v, tb, sm, need_lse=False)

    def _fwd(q, k, v, tb, sm):
        o, stat = _fwd_call(q, k, v, tb, sm, need_lse=True)
        o_s = checkpoint_name(o, "tpu_tri_attn_out")
        stat_s = checkpoint_name(stat, "tpu_tri_attn_out")
        return o_s, (q, k, v, tb, sm, o_s, stat_s)

    def _bwd(res, do):
        q, k, v, tb, sm, o, stat = res
        dq, dk, dv, db = _bwd_1pass(q, k, v, tb, sm, o, stat, do.astype(jnp.bfloat16))
        return dq, dk, dv, db, None

    _op.defvjp(_fwd, _bwd)
    return _op





# ---------------------------------------------------------------------------
# Path 3: Pallas Mosaic per-head 1-pass fused backward (large H / S <= 1800)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _make_per_head_1pass_op(
    scale: float,
    vmem_limit_bytes: int,
    bias_dtype: jnp.dtype,
    lhs_orient: int = 0,
    bwd_b_f32_cache: bool = False,
    block_b: int = 1,
    bwd_block_b: int | None = None,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    sc = float(scale)
    vlim = int(vmem_limit_bytes)
    orient = _resolve_lhs_orient(lhs_orient)
    bb_fwd = int(block_b)
    bb_bwd = bb_fwd if bwd_block_b is None else int(bwd_block_b)
    if bb_fwd not in _ALLOWED_PALLAS_BLOCK_B:
        raise ValueError(f"Unsupported fwd block_b={block_b!r}; expected one of (1, 2, 4, 8)")
    if bb_bwd not in _ALLOWED_PALLAS_BLOCK_B:
        raise ValueError(f"Unsupported bwd_block_b={bwd_block_b!r}; expected one of (1, 2, 4, 8)")
    cache_b_f32 = bool(bwd_b_f32_cache)
    fwd_suffix = f"_b{bb_fwd}" if bb_fwd > 1 else ""
    bwd_suffix = f"_b{bb_bwd}" if bb_bwd > 1 else ""

    def _fwd_call(q, k, v, tb, sm, *, need_lse: bool):
        bb = bb_fwd
        b_dim, h_dim, d_dim, s_dim = q.shape
        if b_dim % bb != 0:
            raise ValueError(f"per_head_1pass batch={b_dim} is not divisible by fwd_block_b={bb}")
        nb = b_dim // bb
        sm_arg = _pack_seq_mask_for_block_b(sm, bb, s_dim)
        sm_spec = (
            pl.BlockSpec((1, 1, s_dim), lambda h, bi: (bi, 0, 0))
            if bb == 1
            else pl.BlockSpec((1, bb, s_dim), lambda h, bi: (bi, 0, 0))
        )
        in_specs = [
            pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
            pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
            pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
            pl.BlockSpec((1, s_dim, s_dim), lambda h, bi: (h, 0, 0)),
            sm_spec,
        ]
        cp = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )
        o_spec = pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0))
        o_sds = jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)

        if need_lse:
            def kernel(q_ref, k_ref, v_ref, b_ref, m_ref, out_ref, stat_ref):
                bv = b_ref[0].astype(jnp.float32)
                for sl in range(bb):
                    mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                    k_mask, has_v = mv > 0.5, jnp.sum(mv) > 0.5
                    o, m_t, r_t = _one_head_fwd(
                        q_ref[sl, 0], k_ref[sl, 0], v_ref[sl, 0], bv,
                        k_mask, has_v, sc, need_lse=True, lhs_orient=orient,
                    )
                    out_ref[sl, 0] = o
                    stat_ref[sl, 0] = jnp.concatenate([m_t, r_t], axis=0)

            return pl.pallas_call(
                kernel,
                out_shape=(o_sds, jax.ShapeDtypeStruct((b_dim, h_dim, 2, s_dim), jnp.float32)),
                grid=(h_dim, nb),
                in_specs=in_specs,
                out_specs=[o_spec, pl.BlockSpec((bb, 1, 2, s_dim), lambda h, bi: (bi, h, 0, 0))],
                compiler_params=cp,
                name=f"tc2_tpu_tri_perh_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}{fwd_suffix}",
            )(q, k, v, tb, sm_arg)

        def kernel(q_ref, k_ref, v_ref, b_ref, m_ref, out_ref):
            bv = b_ref[0].astype(jnp.float32)
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                k_mask, has_v = mv > 0.5, jnp.sum(mv) > 0.5
                out_ref[sl, 0] = _one_head_fwd(
                    q_ref[sl, 0], k_ref[sl, 0], v_ref[sl, 0], bv,
                    k_mask, has_v, sc, need_lse=False, lhs_orient=orient,
                )

        return pl.pallas_call(
            kernel,
            out_shape=o_sds,
            grid=(h_dim, nb),
            in_specs=in_specs,
            out_specs=o_spec,
            compiler_params=cp,
            name=f"tc2_tpu_tri_perh_fwd_h{h_dim}_d{d_dim}_s{s_dim}{fwd_suffix}",
        )(q, k, v, tb, sm_arg)

    def _bwd_1pass(q, k, v, tb, sm, out, stat, do):
        bb = bb_bwd
        b_dim, h_dim, d_dim, s_dim = q.shape
        if b_dim % bb != 0:
            raise ValueError(f"per_head_1pass backward batch={b_dim} is not divisible by bwd_block_b={bb}")
        nb = b_dim // bb
        use_b_cache = cache_b_f32 and bias_dtype != jnp.float32 and nb > 1
        sm_arg = _pack_seq_mask_for_block_b(sm, bb, s_dim)
        sm_spec = (
            pl.BlockSpec((1, 1, s_dim), lambda h, bi: (bi, 0, 0))
            if bb == 1
            else pl.BlockSpec((1, bb, s_dim), lambda h, bi: (bi, 0, 0))
        )

        def kernel(
            q_ref, k_ref, v_ref, b_ref, m_ref, o_ref, stat_ref, do_ref,
            dq_ref, dk_ref, dv_ref, db_ref, db_acc_ref, *extra_scratch,
        ):
            b_idx = pl.program_id(1)
            b_f32_ref = extra_scratch[0] if use_b_cache else None

            @pl.when(b_idx == 0)
            def _init():
                db_acc_ref[...] = jnp.zeros((s_dim, s_dim), dtype=jnp.float32)
                if use_b_cache:
                    # Cast shared BF16 bias -> FP32 once across serial arbitrary axis b_idx.
                    b_f32_ref[...] = b_ref[0].astype(jnp.float32)

            bv = b_f32_ref[...] if use_b_cache else b_ref[0].astype(jnp.float32)
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                k_mask, has_v = mv > 0.5, jnp.sum(mv) > 0.5
                dov = jnp.where(has_v, do_ref[sl, 0], jnp.zeros((), dtype=jnp.bfloat16))
                dq, dk, dv, ds = _one_head_bwd_core(
                    q_ref[sl, 0], k_ref[sl, 0], v_ref[sl, 0],
                    o_ref[sl, 0].astype(jnp.float32), dov, bv,
                    k_mask,
                    stat_ref[sl, 0, 0:1, :],
                    stat_ref[sl, 0, 1:2, :],
                    sc,
                    lhs_orient=orient,
                )
                dq_ref[sl, 0] = dq.astype(jnp.bfloat16)
                dk_ref[sl, 0] = dk.astype(jnp.bfloat16)
                dv_ref[sl, 0] = dv.astype(jnp.bfloat16)
                db_acc_ref[...] = db_acc_ref[...] + ds

            @pl.when(b_idx == (nb - 1))
            def _flush():
                db_ref[0] = db_acc_ref[...].astype(bias_dtype)

        scratch = [pltpu.VMEM((s_dim, s_dim), jnp.float32)]
        if use_b_cache:
            scratch.append(pltpu.VMEM((s_dim, s_dim), jnp.float32))

        return pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((h_dim, s_dim, s_dim), bias_dtype),
            ),
            grid=(h_dim, nb),
            in_specs=[
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((1, s_dim, s_dim), lambda h, bi: (h, 0, 0)),
                sm_spec,
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((bb, 1, 2, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((bb, 1, d_dim, s_dim), lambda h, bi: (bi, h, 0, 0)),
                pl.BlockSpec((1, s_dim, s_dim), lambda h, bi: (h, 0, 0)),
            ],
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            ),
            name=f"tc2_tpu_tri_perh_bwd_h{h_dim}_d{d_dim}_s{s_dim}{bwd_suffix}",
        )(q, k, v, tb, sm_arg, out, stat, do)

    @jax.custom_vjp
    def _op(q, k, v, tb, sm):
        return _fwd_call(q, k, v, tb, sm, need_lse=False)

    def _fwd(q, k, v, tb, sm):
        o, stat = _fwd_call(q, k, v, tb, sm, need_lse=True)
        o_s = checkpoint_name(o, "tpu_tri_attn_out")
        stat_s = checkpoint_name(stat, "tpu_tri_attn_out")
        return o_s, (q, k, v, tb, sm, o_s, stat_s)

    def _bwd(res, do):
        q, k, v, tb, sm, o, stat = res
        dq, dk, dv, db = _bwd_1pass(q, k, v, tb, sm, o, stat, do.astype(jnp.bfloat16))
        return dq, dk, dv, db, None

    _op.defvjp(_fwd, _bwd)
    return _op





# ---------------------------------------------------------------------------
# Path 4: Tiled 128x128 online-softmax + 3-pass zero-atomic backward (huge S)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _make_tiled_3pass_op(
    scale: float,
    block_q: int,
    block_k: int,
    vmem_limit_bytes: int,
    bias_dtype: jnp.dtype,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    sc = float(scale)
    bq = int(block_q)
    bk = int(block_k)
    vlim = int(vmem_limit_bytes)

    def _fwd_kernel_call(q, k, v, tb, sm, *, need_lse: bool):
        b_dim, h_dim, d_dim, s_dim = q.shape
        nq = s_dim // bq
        nk = s_dim // bk

        def _flush_out(hv_ref, out_ref, acc_ref, li_ref):
            has_v = hv_ref[0, 0, 0] > 0.5
            safe_l = jnp.where(has_v, li_ref[...], 1.0)
            inv_l = jnp.where(has_v, 1.0 / safe_l, 0.0)
            o = (acc_ref[...] * inv_l.T).astype(jnp.bfloat16)
            out_ref[0, 0] = jnp.where(has_v, o, jnp.zeros((), dtype=jnp.bfloat16))
            return has_v, inv_l

        def kernel_lse(
            q_ref, k_ref, v_ref, b_ref, m_ref, hv_ref, out_ref, stat_ref, acc_ref, mi_ref, li_ref
        ):
            kj = pl.program_id(3)
            _tiled_fwd_step(q_ref, k_ref, v_ref, b_ref, m_ref, acc_ref, mi_ref, li_ref, kj, sc, d_dim, bq)

            @pl.when(kj == (nk - 1))
            def _flush():
                has_v, inv_l = _flush_out(hv_ref, out_ref, acc_ref, li_ref)
                stat_ref[0, 0] = jnp.concatenate(
                    [jnp.where(has_v, mi_ref[...], 0.0).T, inv_l.T], axis=0
                )

        def kernel_nolse(
            q_ref, k_ref, v_ref, b_ref, m_ref, hv_ref, out_ref, acc_ref, mi_ref, li_ref
        ):
            kj = pl.program_id(3)
            _tiled_fwd_step(q_ref, k_ref, v_ref, b_ref, m_ref, acc_ref, mi_ref, li_ref, kj, sc, d_dim, bq)

            @pl.when(kj == (nk - 1))
            def _flush():
                _flush_out(hv_ref, out_ref, acc_ref, li_ref)

        hv = (jnp.sum(sm, axis=-1, keepdims=True) > 0.5).astype(jnp.float32)  # [B, 1, 1]
        in_specs = [
            pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
            pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, qi, kj: (b, h, 0, kj)),
            pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, qi, kj: (b, h, 0, kj)),
            pl.BlockSpec((1, bq, bk), lambda h, b, qi, kj: (h, qi, kj)),
            pl.BlockSpec((1, 1, bk), lambda h, b, qi, kj: (b, 0, kj)),
            pl.BlockSpec((1, 1, 1), lambda h, b, qi, kj: (b, 0, 0)),
        ]
        scratch = [
            pltpu.VMEM((d_dim, bq), jnp.float32),
            pltpu.VMEM((bq, 1), jnp.float32),
            pltpu.VMEM((bq, 1), jnp.float32),
        ]
        cp = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )
        if need_lse:
            return pl.pallas_call(
                kernel_lse,
                out_shape=(
                    jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                    jax.ShapeDtypeStruct((b_dim, h_dim, 2, s_dim), jnp.float32),
                ),
                grid=(h_dim, b_dim, nq, nk),
                in_specs=in_specs,
                out_specs=[
                    pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
                    pl.BlockSpec((1, 1, 2, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
                ],
                scratch_shapes=scratch,
                compiler_params=cp,
                name=f"tc2_tpu_tri_tiled_fwdlse_d{d_dim}_s{s_dim}_b{bq}",
            )(q, k, v, tb, sm, hv)
        return pl.pallas_call(
            kernel_nolse,
            out_shape=jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
            grid=(h_dim, b_dim, nq, nk),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
            scratch_shapes=scratch,
            compiler_params=cp,
            name=f"tc2_tpu_tri_tiled_fwd_d{d_dim}_s{s_dim}_b{bq}",
        )(q, k, v, tb, sm, hv)

    def _bwd_3pass(q, k, v, tb, sm, out, stat, do):
        b_dim, h_dim, d_dim, s_dim = q.shape
        nq = s_dim // bq
        nk = s_dim // bk
        hv = (jnp.sum(sm, axis=-1, keepdims=True) > 0.5).astype(jnp.float32)  # [B, 1, 1]
        do_masked = jnp.where(hv[:, None, :, :] > 0.5, do, jnp.zeros((), dtype=jnp.bfloat16))
        m_stat = stat[:, :, 0:1, :]
        inv_l = stat[:, :, 1:2, :]
        # Optimization barrier prevents XLA's multi-output multiply-reduce fusion
        # from eliding f32->bf16->f32 inside delta_r_all while dp_r consumes
        # BF16 dov_r_bf, preserving exact zero-sum softmax backward invariance.
        dov_r_bf = jax.lax.optimization_barrier(
            (do_masked.astype(jnp.float32) * inv_l).astype(jnp.bfloat16)
        )
        delta_r_all = jnp.sum(
            dov_r_bf.astype(jnp.float32) * out.astype(jnp.float32),
            axis=2,
            keepdims=True,
        )  # [B, H, 1, S]

        # Pass 1: dK, dV (outer K-block, inner Q-block)
        def dkv_kernel(
            q_ref, k_ref, v_ref, b_ref, m_ref, m_stat_ref, do_ref, d_ref,
            dk_ref, dv_ref, dk_acc_ref, dv_acc_ref,
        ):
            qi = pl.program_id(3)

            @pl.when(qi == 0)
            def _init():
                dk_acc_ref[...] = jnp.zeros((d_dim, bk), dtype=jnp.float32)
                dv_acc_ref[...] = jnp.zeros((d_dim, bk), dtype=jnp.float32)

            qv, _, dov_r, u, ds = _tiled_bwd_ds(q_ref, k_ref, v_ref, b_ref, m_ref, m_stat_ref, do_ref, d_ref, sc)
            dv_acc_ref[...] = dv_acc_ref[...] + jnp.dot(
                dov_r, u.astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )
            dk_acc_ref[...] = dk_acc_ref[...] + jnp.dot(
                qv, ds.astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )

            @pl.when(qi == (nq - 1))
            def _flush():
                dk_ref[0, 0] = (dk_acc_ref[...] * sc).astype(jnp.bfloat16)
                dv_ref[0, 0] = dv_acc_ref[...].astype(jnp.bfloat16)

        cp_bwd = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )
        dk, dv = pl.pallas_call(
            dkv_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
            ),
            grid=(h_dim, b_dim, nk, nq),
            in_specs=[
                pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, kj, qi: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, kj, qi: (b, h, 0, kj)),
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, kj, qi: (b, h, 0, kj)),
                pl.BlockSpec((1, bq, bk), lambda h, b, kj, qi: (h, qi, kj)),
                pl.BlockSpec((1, 1, bk), lambda h, b, kj, qi: (b, 0, kj)),
                pl.BlockSpec((1, 1, 1, bq), lambda h, b, kj, qi: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, kj, qi: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, 1, bq), lambda h, b, kj, qi: (b, h, 0, qi)),
            ],
            out_specs=[
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, kj, qi: (b, h, 0, kj)),
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, kj, qi: (b, h, 0, kj)),
            ],
            scratch_shapes=[
                pltpu.VMEM((d_dim, bk), jnp.float32),
                pltpu.VMEM((d_dim, bk), jnp.float32),
            ],
            compiler_params=cp_bwd,
            name=f"tc2_tpu_tri_tiled_dkv_d{d_dim}_s{s_dim}_b{bq}",
        )(q, k, v, tb, sm, m_stat, dov_r_bf, delta_r_all)

        # Pass 2: dQ (outer Q-block, inner K-block)
        def dq_kernel(
            q_ref, k_ref, v_ref, b_ref, m_ref, m_stat_ref, do_ref, d_ref, dq_ref, dq_acc_ref
        ):
            kj = pl.program_id(3)

            @pl.when(kj == 0)
            def _init():
                dq_acc_ref[...] = jnp.zeros((d_dim, bq), dtype=jnp.float32)

            _, kv, _, _, ds = _tiled_bwd_ds(q_ref, k_ref, v_ref, b_ref, m_ref, m_stat_ref, do_ref, d_ref, sc)
            dq_acc_ref[...] = dq_acc_ref[...] + jnp.dot(
                kv, ds.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32
            )

            @pl.when(kj == (nk - 1))
            def _flush():
                dq_ref[0, 0] = (dq_acc_ref[...] * sc).astype(jnp.bfloat16)

        dq = pl.pallas_call(
            dq_kernel,
            out_shape=jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
            grid=(h_dim, b_dim, nq, nk),
            in_specs=[
                pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, qi, kj: (b, h, 0, kj)),
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, b, qi, kj: (b, h, 0, kj)),
                pl.BlockSpec((1, bq, bk), lambda h, b, qi, kj: (h, qi, kj)),
                pl.BlockSpec((1, 1, bk), lambda h, b, qi, kj: (b, 0, kj)),
                pl.BlockSpec((1, 1, 1, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, 1, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
            ],
            out_specs=pl.BlockSpec((1, 1, d_dim, bq), lambda h, b, qi, kj: (b, h, 0, qi)),
            scratch_shapes=[pltpu.VMEM((d_dim, bq), jnp.float32)],
            compiler_params=cp_bwd,
            name=f"tc2_tpu_tri_tiled_dq_d{d_dim}_s{s_dim}_b{bq}",
        )(q, k, v, tb, sm, m_stat, dov_r_bf, delta_r_all)

        # Pass 3: Batch-reduced dBias (zero HBM atomics; B is innermost arbitrary dim)
        def db_kernel(
            q_ref, k_ref, v_ref, b_ref, m_ref, m_stat_ref, do_ref, d_ref, db_ref, db_acc_ref
        ):
            b_idx = pl.program_id(3)

            @pl.when(b_idx == 0)
            def _init():
                db_acc_ref[...] = jnp.zeros((bq, bk), dtype=jnp.float32)

            _, _, _, _, ds = _tiled_bwd_ds(q_ref, k_ref, v_ref, b_ref, m_ref, m_stat_ref, do_ref, d_ref, sc)
            db_acc_ref[...] = db_acc_ref[...] + ds

            @pl.when(b_idx == (b_dim - 1))
            def _flush():
                db_ref[0] = db_acc_ref[...].astype(bias_dtype)

        db = pl.pallas_call(
            db_kernel,
            out_shape=jax.ShapeDtypeStruct((h_dim, s_dim, s_dim), bias_dtype),
            grid=(h_dim, nq, nk, b_dim),
            in_specs=[
                pl.BlockSpec((1, 1, d_dim, bq), lambda h, qi, kj, b: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, qi, kj, b: (b, h, 0, kj)),
                pl.BlockSpec((1, 1, d_dim, bk), lambda h, qi, kj, b: (b, h, 0, kj)),
                pl.BlockSpec((1, bq, bk), lambda h, qi, kj, b: (h, qi, kj)),
                pl.BlockSpec((1, 1, bk), lambda h, qi, kj, b: (b, 0, kj)),
                pl.BlockSpec((1, 1, 1, bq), lambda h, qi, kj, b: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, d_dim, bq), lambda h, qi, kj, b: (b, h, 0, qi)),
                pl.BlockSpec((1, 1, 1, bq), lambda h, qi, kj, b: (b, h, 0, qi)),
            ],
            out_specs=pl.BlockSpec((1, bq, bk), lambda h, qi, kj, b: (h, qi, kj)),
            scratch_shapes=[pltpu.VMEM((bq, bk), jnp.float32)],
            compiler_params=cp_bwd,
            name=f"tc2_tpu_tri_tiled_db_d{d_dim}_s{s_dim}_b{bq}",
        )(q, k, v, tb, sm, m_stat, dov_r_bf, delta_r_all)

        return dq, dk, dv, db

    @jax.custom_vjp
    def _op(q, k, v, tb, sm):
        return _fwd_kernel_call(q, k, v, tb, sm, need_lse=False)

    def _fwd(q, k, v, tb, sm):
        o, stat = _fwd_kernel_call(q, k, v, tb, sm, need_lse=True)
        o_s = checkpoint_name(o, "tpu_tri_attn_out")
        stat_s = checkpoint_name(stat, "tpu_tri_attn_out")
        return o_s, (q, k, v, tb, sm, o_s, stat_s)

    def _bwd(res, do):
        q, k, v, tb, sm, o, stat = res
        dq, dk, dv, db = _bwd_3pass(q, k, v, tb, sm, o, stat, do.astype(jnp.bfloat16))
        return dq, dk, dv, db, None

    _op.defvjp(_fwd, _bwd)
    return _op





# ---------------------------------------------------------------------------
# Public Entry Points & Self-Test
# ---------------------------------------------------------------------------


def tpu_triangle_attention_bhds(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    tri_bias: jax.Array,
    seq_mask: jax.Array,
    *,
    scale: float | None = None,
    impl: str | None = None,
    block_size: int | None = None,
    bchunk_block_b: int | None = None,
    pallas_block_b: int | str | None = None,
    pallas_fwd_block_b: int | str | None = None,
    pallas_bwd_block_b: int | str | None = None,
    lhs_orient: int | str | None = None,
    bwd_b_f32_cache: bool | None = None,
    fwd_b_cache: bool | None = None,
    core_v2: bool | str | None = None,
) -> jax.Array:
    """Strict-O(N^2)-HBM TPU Triangle Attention taking/returning ``[B, H, D, S]``."""
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"Expected matching 4D [B, H, D, S] q/k/v, got {q.shape}, {k.shape}, {v.shape}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            f"Expected matching q/k/v dtypes, got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )
    b_dim, h_dim, d_dim, s_dim = (int(x) for x in q.shape)
    if tri_bias.shape != (h_dim, s_dim, s_dim):
        raise ValueError(
            f"Expected tri_bias shape ({h_dim}, {s_dim}, {s_dim}), got {tri_bias.shape}"
        )
    sc = float(d_dim) ** (-0.5) if scale is None else float(scale)
    sm = _normalize_seq_mask(seq_mask, b_dim, s_dim)

    override = _active_mode_override()
    eff_impl = impl
    if eff_impl is None and override is not None:
        eff_impl = _MODE_TO_IMPL.get(override, override)

    plan = select_tpu_tri_attn_plan(
        b_dim,
        h_dim,
        d_dim,
        s_dim,
        bias_dtype_bytes=int(jnp.dtype(tri_bias.dtype).itemsize),
        impl=eff_impl,
        block_size=block_size,
        bchunk_block_b=bchunk_block_b,
        pallas_block_b=pallas_block_b,
        pallas_fwd_block_b=pallas_fwd_block_b,
        pallas_bwd_block_b=pallas_bwd_block_b,
        lhs_orient=lhs_orient,
        bwd_b_f32_cache=bwd_b_f32_cache,
        core_v2=core_v2,
    )
    mode = plan["mode"]
    all_bf16 = q.dtype == jnp.bfloat16 and k.dtype == jnp.bfloat16 and v.dtype == jnp.bfloat16
    actual_mode = "bchunk" if (mode == "bchunk" or not all_bf16 or not _is_tpu()) else mode
    use_v2 = (
        plan["core_version"] == "v1.5"
        and actual_mode in ("all_h_1pass", "per_head_1pass")
    )
    event = {
        "requested_impl": _normalize_impl(eff_impl),
        "mode": actual_mode,
        "shape": (b_dim, h_dim, d_dim, s_dim),
        "q_dtype": str(q.dtype),
        "bias_dtype": str(tri_bias.dtype),
        "block_b": plan["block_b"],
        "pallas_block_b": plan["pallas_block_b"],
        "pallas_fwd_block_b": plan["pallas_fwd_block_b"],
        "pallas_bwd_block_b": plan["pallas_bwd_block_b"],
        "lhs_orient": plan["lhs_orient"],
        "bwd_b_f32_cache": plan["bwd_b_f32_cache"],
        "block_q": plan["block_q"],
        "block_k": plan["block_k"],
        "core_version": plan["core_version"] if actual_mode in ("all_h_1pass", "per_head_1pass") else "v1",
    }
    if use_v2:
        event["core_v2"] = True
    _record_dispatch_event(event)
    if actual_mode == "bchunk":
        return checkpoint_name(
            _bchunk_attention_bhds(q, k, v, tri_bias, sm, sc, block_b=plan["block_b"]),
            "tpu_bchunk_tri_fwd",
        )

    tb_dtype = jnp.dtype(tri_bias.dtype)
    if tb_dtype not in (jnp.bfloat16, jnp.float32):
        tri_bias = tri_bias.astype(jnp.bfloat16)
        tb_dtype = jnp.dtype(jnp.bfloat16)

    vlim = plan["vmem_limit_bytes"]
    if use_v2:
        eff_fwd_b_cache = _resolve_fwd_b_cache_opt(fwd_b_cache)
        # Core v1.5 runs unpadded full-S (zero 192->256 or 480->512 padding).
        op = _make_core_v2_1pass_op(
            actual_mode,
            sc,
            vlim,
            tb_dtype,
            block_b=plan["pallas_fwd_block_b"],
            bwd_block_b=plan["pallas_bwd_block_b"],
            bwd_b_f32_cache=plan["bwd_b_f32_cache"],
            fwd_b_cache=eff_fwd_b_cache,
        )
        return op(q, k, v, tri_bias, sm)
    if mode == "all_h_1pass":
        op = _make_all_h_1pass_op(
            sc,
            vlim,
            tb_dtype,
            lhs_orient=plan["lhs_orient"],
            bwd_b_f32_cache=plan["bwd_b_f32_cache"],
            block_b=plan["pallas_fwd_block_b"],
            bwd_block_b=plan["pallas_bwd_block_b"],
        )
        return op(q, k, v, tri_bias, sm)
    if mode == "per_head_1pass":
        op = _make_per_head_1pass_op(
            sc,
            vlim,
            tb_dtype,
            lhs_orient=plan["lhs_orient"],
            bwd_b_f32_cache=plan["bwd_b_f32_cache"],
            block_b=plan["pallas_fwd_block_b"],
            bwd_block_b=plan["pallas_bwd_block_b"],
        )
        return op(q, k, v, tri_bias, sm)

    # tiled_3pass: pad S to multiple of block_q=block_k; zero mask on padded
    # keys & zero q/k/v/out/do beyond s_dim so padding never leaks gradients.
    bq = plan["block_q"]
    bk = plan["block_k"]
    qp = _pad_last_dim_to_multiple(q, bq, 0.0)
    kp = _pad_last_dim_to_multiple(k, bk, 0.0)
    vp = _pad_last_dim_to_multiple(v, bk, 0.0)
    tbp = _pad_2d_square_to_multiple(tri_bias, bq)
    smp = _pad_last_dim_to_multiple(sm, bk, 0.0)
    op = _make_tiled_3pass_op(sc, bq, bk, vlim, tb_dtype)
    out_p = op(qp, kp, vp, tbp, smp)
    return out_p[:, :, :, :s_dim]


# ---------------------------------------------------------------------------
# Path 2b/3b: TriAttn Core v1.5 (unpadded full-S [K, Q] zero-fori_loop)
# Default-on on TPU; opt out via BC2_TPU_TRI_ATTN_CORE_V2=0 or
# BC2_TPU_TRIATTN_CORE=v1 (or core_v2=False).
# ---------------------------------------------------------------------------


def _resolve_core_version(core_v2: bool | None = None) -> str:
    """Resolve 1-pass core version: ``'v1.5'`` (default) or ``'v1'``."""
    if core_v2 is not None:
        return "v1.5" if bool(core_v2) else "v1"
    ctx_override = _CORE_V2_OVERRIDE_CTX.get()
    if ctx_override is not None:
        return "v1.5" if bool(ctx_override) else "v1"
    from ariax_formers.tpu import _accel_tpu

    policy = _accel_tpu.active_tpu_runtime_policy()
    return policy.triattn_core if policy is not None else _core_version_from_env(os.environ)


def _core_version_from_env(env: Mapping[str, str]) -> str:
    """Prefer the explicit boolean switch over the named core selector."""
    raw_v2 = _tpu_env.get_tpu_env("AFM_TPU_TRI_ATTN_CORE_V2", "", env=env).strip().lower()
    if raw_v2 in ("0", "false", "off", "no"):
        return "v1"
    if raw_v2 in ("1", "true", "on", "yes"):
        return "v1.5"
    raw_core = _tpu_env.get_tpu_env("AFM_TPU_TRIATTN_CORE", "", env=env).strip().lower()
    if raw_core in ("v1", "1", "legacy"):
        return "v1"
    if raw_core in ("v1.5", "v15", "v2", "auto"):
        return "v1.5"
    return "v1.5"


def _core_v2_enabled(core_v2: bool | None = None) -> bool:
    return _resolve_core_version(core_v2) == "v1.5"


def _align_up(n: int, m: int) -> int:
    return ((int(n) + m - 1) // m) * m


def _est_core_v2_fwd_vmem_bytes(
    h: int,
    d: int,
    s_dim: int,
    bias_bytes: int,
    *,
    block_b: int,
    use_b_cache: bool,
) -> int:
    s_r = _align_up(s_dim, 8)
    s_c = _align_up(s_dim, 128)
    d_r = _align_up(d, 8)
    h2_r = _align_up(2 * h, 8)
    bb = max(1, int(block_b))
    bb_r = _align_up(bb, 8)
    ss_pad = s_r * s_c
    bias_buf = h * ss_pad * bias_bytes + (h * ss_pad * 4 if use_b_cache else 0)
    vec_buf = 8 * bb * h * d_r * s_c * 2
    stat_buf = 2 * bb * h2_r * s_c * 4
    mask_buf = 2 * bb_r * s_c * 4
    work_buf = 12 * ss_pad  # s_kq/u_kq FP32 + km_kq bool
    return bias_buf + vec_buf + stat_buf + mask_buf + work_buf


def _est_core_v2_bwd_vmem_bytes(
    h: int,
    d: int,
    s_dim: int,
    bias_bytes: int,
    *,
    block_b: int,
    use_b_cache: bool,
) -> int:
    s_r = _align_up(s_dim, 8)
    s_c = _align_up(s_dim, 128)
    d_r = _align_up(d, 8)
    h2_r = _align_up(2 * h, 8)
    bb = max(1, int(block_b))
    bb_r = _align_up(bb, 8)
    ss_pad = s_r * s_c
    # Resident b_ref[H,S,S] + db_ref[H,S,S] + db_acc_t[H,S,S] FP32
    # (+ optional b_log2_t[H,S,S] FP32 cache across B slices).
    bias_buf = h * ss_pad * (2 * bias_bytes + 4) + (h * ss_pad * 4 if use_b_cache else 0)
    vec_buf = 16 * bb * h * d_r * s_c * 2
    stat_buf = 2 * bb * h2_r * s_c * 4
    mask_buf = 2 * bb_r * s_c * 4
    work_buf = 20 * ss_pad  # s_kq/u_kq/dp_r_kq/ds_kq FP32 + km_kq bool
    return bias_buf + vec_buf + stat_buf + mask_buf + work_buf


def _prep_b_log2_t(b_slice: jax.Array) -> jax.Array:
    """Transpose ``[S_q, S_k]`` bias to ``[S_k, S_q]``, center per-query in FP32, then scale by ``log2(e)``."""
    b_t = b_slice.astype(jnp.float32).T  # [S_k, S_q]
    finite = jnp.isfinite(b_t)
    b_max = jnp.max(jnp.where(finite, b_t, -jnp.inf), axis=0, keepdims=True)
    b_shift = jnp.where(jnp.isfinite(b_max), b_max, 0.0)
    b_centered = jnp.where(finite, b_t - b_shift, -jnp.inf)
    return jnp.where(finite, b_centered * _LOG2E, b_t)


def _fold8_sum_axis0(x: jax.Array) -> jax.Array:
    """Pairwise-fold contiguous 8-row VREG tiles before ``axis=0`` sum for tight FP32 cancellation."""
    d_dim = int(x.shape[0])
    if d_dim >= 16 and d_dim % 8 == 0:
        chunks = [x[i * 8 : (i + 1) * 8] for i in range(d_dim // 8)]
        while len(chunks) > 1:
            chunks = [
                chunks[i] + chunks[i + 1] if i + 1 < len(chunks) else chunks[i]
                for i in range(0, len(chunks), 2)
            ]
        x = chunks[0]
    return jnp.sum(x, axis=0, keepdims=True)


def _one_head_fwd_core_v2_ds(
    q_ds, k_ds, v_ds, bv_log2_t, k_valid_k1, has_v, q_scale: float, *,
    need_lse: bool,
):
    """Core v2 full-``S`` forward directly in ``[D, S]`` with ``[S, 1]`` mask and single-``where`` softmax."""
    q_log2_ds = (q_ds.astype(jnp.float32) * q_scale).astype(jnp.bfloat16)  # [D, S_q]
    s_kq = jnp.dot(k_ds.T, q_log2_ds, preferred_element_type=jnp.float32) + bv_log2_t  # [S_k, S_q]
    logits_m = jnp.where(k_valid_k1, s_kq, -jnp.inf)
    m_raw = jnp.max(logits_m, axis=0, keepdims=True)
    m_q = jnp.where(has_v & jnp.isfinite(m_raw), m_raw, 0.0)
    u_kq = jnp.exp2(logits_m - m_q)
    u_bf = u_kq.astype(jnp.bfloat16)
    l_q = jnp.sum(u_bf.astype(jnp.float32), axis=0, keepdims=True)
    valid_l = has_v & (l_q > 0.0)
    inv_l_q = jnp.where(valid_l, 1.0 / jnp.where(valid_l, l_q, 1.0), 0.0)
    o_ds = (jnp.dot(v_ds, u_bf, preferred_element_type=jnp.float32) * inv_l_q).astype(jnp.bfloat16)
    o_ds = jnp.where(has_v, o_ds, jnp.zeros((), dtype=jnp.bfloat16))
    if need_lse:
        return o_ds, m_q, inv_l_q
    return o_ds


def _one_head_bwd_core_v2_ds(
    q_ds, k_ds, v_ds, do_ds, bv_log2_t, k_valid_k1, m_q, inv_l_q, sc: float, q_scale: float, *,
    return_o_ds: bool = False,
):
    """Core v2 full-``S`` backward directly in ``[D, S]``: zero ``[S, S]`` XLU transposes, zero ``o_ref``."""
    q_log2_ds = (q_ds.astype(jnp.float32) * q_scale).astype(jnp.bfloat16)  # [D, S_q]
    q_log2_sd = q_log2_ds.T  # [S_q, D] (reused for dK)
    k_sd = k_ds.T            # [S_k, D] (reused for s_kq)
    v_sd = v_ds.T            # [S_k, D] (reused for dp_r_kq)
    s_kq = jnp.dot(k_sd, q_log2_ds, preferred_element_type=jnp.float32) + bv_log2_t  # [S_k, S_q]
    logits_m = jnp.where(k_valid_k1, s_kq, -jnp.inf)
    u_kq = jnp.exp2(logits_m - m_q)
    u_bf = u_kq.astype(jnp.bfloat16)
    u_f = u_bf.astype(jnp.float32)
    # Recompute FP32 o_unnorm_ds on MXU (15x smaller [D, S] reduction for delta_q vs [S, S] u_f * dp_r_kq;
    # 8-row VREG-aligned pairwise folding + deferred * inv_l_q keeps zero-sum dBias tight in p1_1 & p1_2).
    o_unnorm_ds = jnp.dot(v_ds, u_bf, preferred_element_type=jnp.float32)
    dov_r_ds = (do_ds.astype(jnp.float32) * inv_l_q).astype(jnp.bfloat16)  # [D, S_q]
    # Native contiguous [S, S] @ [S, D]: zero [S, S] XLU transpose & 2x fewer v6e RHS tiles.
    dv_ds = jnp.dot(u_bf, dov_r_ds.T, preferred_element_type=jnp.float32).T  # [D, S_k]
    dp_r_kq = jnp.dot(v_sd, dov_r_ds, preferred_element_type=jnp.float32)    # [S_k, S_q]
    delta_q = _fold8_sum_axis0(o_unnorm_ds * dov_r_ds.astype(jnp.float32)) * inv_l_q  # [1, S_q]
    # u_f is already exact 0.0 on masked keys from exp2(-inf); skip redundant 2nd jnp.where.
    ds_kq = u_f * (dp_r_kq - delta_q)
    ds_bf = ds_kq.astype(jnp.bfloat16)
    dq_ds = jnp.dot(k_ds, ds_bf, preferred_element_type=jnp.float32) * sc    # [D, S_q]
    dk_ds = jnp.dot(ds_bf, q_log2_sd, preferred_element_type=jnp.float32).T * (1.0 / _LOG2E)  # [D, S_k]
    if return_o_ds:
        return dq_ds, dk_ds, dv_ds, ds_kq, o_unnorm_ds * inv_l_q
    return dq_ds, dk_ds, dv_ds, ds_kq


def _one_head_fwd_core_v2(
    q_sd, k_sd, v_sd, bv_log2_t, km_kq, has_v, q_scale: float, *,
    need_lse: bool, o_dq_mode: str = "dot_t",
):
    """Core v2 full-``S`` forward in native ``[S, D]`` layout with single-``where`` softmax."""
    if o_dq_mode == "dot_t":
        res = _one_head_fwd_core_v2_ds(
            q_sd.T, k_sd.T, v_sd.T, bv_log2_t, km_kq, has_v, q_scale, need_lse=need_lse
        )
        if need_lse:
            o_ds, m_q, inv_l_q = res
            return o_ds.T, m_q, inv_l_q
        return res.T
    q_log2_sd = (q_sd.astype(jnp.float32) * q_scale).astype(jnp.bfloat16)  # [S_q, D]
    s_kq = jnp.dot(k_sd, q_log2_sd.T, preferred_element_type=jnp.float32) + bv_log2_t  # [S_k, S_q]
    logits_m = jnp.where(km_kq, s_kq, -jnp.inf)
    m_raw = jnp.max(logits_m, axis=0, keepdims=True)
    m_q = jnp.where(has_v & jnp.isfinite(m_raw), m_raw, 0.0)
    u_kq = jnp.exp2(logits_m - m_q)
    u_bf = u_kq.astype(jnp.bfloat16)
    l_q = jnp.sum(u_bf.astype(jnp.float32), axis=0, keepdims=True)
    valid_l = has_v & (l_q > 0.0)
    inv_l_q = jnp.where(valid_l, 1.0 / jnp.where(valid_l, l_q, 1.0), 0.0)
    o_sd = (
        jax.lax.dot_general(
            u_bf, v_sd, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) * inv_l_q.T
    ).astype(jnp.bfloat16)
    o_sd = jnp.where(has_v, o_sd, jnp.zeros((), dtype=jnp.bfloat16))
    if need_lse:
        return o_sd, m_q, inv_l_q
    return o_sd


def _one_head_bwd_core_v2(
    q_sd, k_sd, v_sd, dov_sd, bv_log2_t, km_kq, m_q, inv_l_q, sc: float, q_scale: float, *,
    o_dq_mode: str = "dot_t",
    return_o_ds: bool = False,
):
    """Core v2 full-``S`` backward in native ``[S, D]`` layout (zero ``[S, S]`` XLU transposes, zero ``o_ref``)."""
    q_log2_sd = (q_sd.astype(jnp.float32) * q_scale).astype(jnp.bfloat16)  # [S_q, D]
    s_kq = jnp.dot(k_sd, q_log2_sd.T, preferred_element_type=jnp.float32) + bv_log2_t  # [S_k, S_q]
    logits_m = jnp.where(km_kq, s_kq, -jnp.inf)
    u_kq = jnp.exp2(logits_m - m_q)
    u_bf = u_kq.astype(jnp.bfloat16)
    u_f = u_bf.astype(jnp.float32)
    o_unnorm_ds = jnp.dot(v_sd.T, u_bf, preferred_element_type=jnp.float32)
    dov_r_sd = (dov_sd.astype(jnp.float32) * inv_l_q.T).astype(jnp.bfloat16)  # [S_q, D]
    # Native contiguous [S, S] @ [S, D]: zero [S, S] XLU transpose & 2x fewer v6e RHS tiles.
    dv_sd = jnp.dot(u_bf, dov_r_sd, preferred_element_type=jnp.float32)  # [S_k, D]
    dp_r_kq = jnp.dot(v_sd, dov_r_sd.T, preferred_element_type=jnp.float32)  # [S_k, S_q]
    delta_q = _fold8_sum_axis0(o_unnorm_ds * dov_r_sd.T.astype(jnp.float32)) * inv_l_q  # [1, S_q]
    ds_kq = u_f * (dp_r_kq - delta_q)
    ds_bf = ds_kq.astype(jnp.bfloat16)
    if o_dq_mode == "contract0":
        dq_sd = (
            jax.lax.dot_general(
                ds_bf, k_sd, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ) * sc
        )
    else:
        dq_sd = jnp.dot(k_sd.T, ds_bf, preferred_element_type=jnp.float32).T * sc
    dk_sd = jnp.dot(ds_bf, q_log2_sd, preferred_element_type=jnp.float32) * (1.0 / _LOG2E)
    if return_o_ds:
        return dq_sd, dk_sd, dv_sd, ds_kq, o_unnorm_ds * inv_l_q
    return dq_sd, dk_sd, dv_sd, ds_kq


def _one_head_fwd_v15(
    qv, kv, vv, bv_log2_t, km_kq, has_v, q_scale: float, *, need_lse: bool, o_dq_mode: str = "dot_t"
):
    """Full-``S`` ``[K, Q]`` Core v2 forward wrapped for ``[D, S]`` standalone callers."""
    if o_dq_mode == "dot_t":
        return _one_head_fwd_core_v2_ds(qv, kv, vv, bv_log2_t, km_kq, has_v, q_scale, need_lse=need_lse)
    res = _one_head_fwd_core_v2(
        qv.T, kv.T, vv.T, bv_log2_t, km_kq, has_v, q_scale, need_lse=need_lse, o_dq_mode=o_dq_mode
    )
    if need_lse:
        o_sd, m_q, inv_l_q = res
        return o_sd.T, m_q, inv_l_q
    return res.T


def _one_head_bwd_v15(
    qv, kv, vv, ov, dov, bv_log2_t, km_kq, m_q, inv_l_q, sc: float, q_scale: float,
    *, o_dq_mode: str = "dot_t",
):
    """Full-``S`` ``[K, Q]`` Core v2 backward wrapped for ``[D, S]`` standalone callers."""
    del ov
    if o_dq_mode == "dot_t":
        return _one_head_bwd_core_v2_ds(qv, kv, vv, dov, bv_log2_t, km_kq, m_q, inv_l_q, sc, q_scale)
    dq_sd, dk_sd, dv_sd, ds_kq = _one_head_bwd_core_v2(
        qv.T, kv.T, vv.T, dov.T, bv_log2_t, km_kq, m_q, inv_l_q, sc, q_scale, o_dq_mode=o_dq_mode
    )
    return dq_sd.T, dk_sd.T, dv_sd.T, ds_kq


@functools.lru_cache(maxsize=64)
def _make_core_v2_1pass_op(
    mode: str,
    scale: float,
    vmem_limit_bytes: int,
    bias_dtype: jnp.dtype,
    block_b: int = 1,
    bwd_block_b: int | None = None,
    bwd_b_f32_cache: bool | None = None,
    fwd_b_cache: bool | None = None,
    o_dq_mode: str = "dot_t",
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if mode not in ("all_h_1pass", "per_head_1pass"):
        raise ValueError(f"Unsupported Core v1.5 mode={mode!r}")
    is_all_h = mode == "all_h_1pass"
    sc = float(scale)
    q_scale = sc * _LOG2E
    vlim = int(vmem_limit_bytes)
    bb_fwd = int(block_b)
    bb_bwd = bb_fwd if bwd_block_b is None else int(bwd_block_b)
    if bb_fwd not in _ALLOWED_PALLAS_BLOCK_B or bb_bwd not in _ALLOWED_PALLAS_BLOCK_B:
        raise ValueError(f"Unsupported Core v1.5 block_b=({bb_fwd}, {bb_bwd})")
    fwd_suffix = f"_b{bb_fwd}" if bb_fwd > 1 else ""
    bwd_suffix = f"_b{bb_bwd}" if bb_bwd > 1 else ""
    mode_tag = "allh" if is_all_h else "perh"
    b_bytes = int(jnp.dtype(bias_dtype).itemsize)
    allow_bwd_b_cache = bwd_b_f32_cache is not False

    def _fwd_call(q, k, v, tb, sm, *, need_lse: bool):
        bb = bb_fwd
        b_dim, h_dim, d_dim, s_dim = q.shape
        if b_dim % bb != 0:
            raise ValueError(f"Core v1.5 {mode} batch={b_dim} not divisible by fwd_block_b={bb}")
        nb = b_dim // bb
        h_eff = h_dim if is_all_h else 1
        # On 1-core chips (v5e/v6e), caching b_log2_t avoids recomputing _prep_b_log2_t nb times;
        # on 2-core Megacore (v5p), keep dim_sem=("parallel",) at N<=256 so both cores stay busy.
        if fwd_b_cache is None:
            num_cores = _get_tpu_num_cores(_get_tpu_hw()[2])
            allow_fwd_cache = (s_dim > 256) if (num_cores > 1) else True
        else:
            allow_fwd_cache = bool(fwd_b_cache)
        use_b_cache = (
            allow_fwd_cache
            and nb > 1
            and _est_core_v2_fwd_vmem_bytes(h_eff, d_dim, s_dim, b_bytes, block_b=bb, use_b_cache=True)
            <= vlim
        )
        sm_arg = _pack_seq_mask_for_block_b(sm, bb, s_dim)
        if is_all_h:
            grid = (nb,)
            dim_sem = ("arbitrary",) if use_b_cache else ("parallel",)
            idx_fn = lambda bi: (bi, 0, 0, 0)
            b_idx_fn = lambda bi: (0, 0, 0)
            sm_idx_fn = lambda bi: (bi, 0, 0)
            stat_idx_fn = lambda bi: (bi, 0, 0)
            b_spec_shape = (h_dim, s_dim, s_dim)
            q_spec_shape = (bb, h_dim, d_dim, s_dim)
            stat_out_shape = (b_dim, 2 * h_dim, s_dim)
            stat_block_shape = (bb, 2 * h_dim, s_dim)
            b_cache_shape = (h_dim, s_dim, s_dim)
        else:
            grid = (h_dim, nb)
            dim_sem = ("parallel", "arbitrary") if use_b_cache else ("parallel", "parallel")
            idx_fn = lambda h, bi: (bi, h, 0, 0)
            b_idx_fn = lambda h, bi: (h, 0, 0)
            sm_idx_fn = lambda h, bi: (bi, 0, 0)
            stat_idx_fn = lambda h, bi: (bi, h, 0, 0)
            b_spec_shape = (1, s_dim, s_dim)
            q_spec_shape = (bb, 1, d_dim, s_dim)
            stat_out_shape = (b_dim, h_dim, 2, s_dim)
            stat_block_shape = (bb, 1, 2, s_dim)
            b_cache_shape = (s_dim, s_dim)

        sm_spec = (
            pl.BlockSpec((1, 1, s_dim), sm_idx_fn)
            if bb == 1
            else pl.BlockSpec((1, bb, s_dim), sm_idx_fn)
        )
        in_specs = [
            pl.BlockSpec(q_spec_shape, idx_fn),
            pl.BlockSpec(q_spec_shape, idx_fn),
            pl.BlockSpec(q_spec_shape, idx_fn),
            pl.BlockSpec(b_spec_shape, b_idx_fn),
            sm_spec,
        ]
        o_spec = pl.BlockSpec(q_spec_shape, idx_fn)
        o_sds = jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
        scratch = [pltpu.VMEM(b_cache_shape, jnp.float32)] if use_b_cache else []
        cp = pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )

        if need_lse:
            def kernel(q_ref, k_ref, v_ref, b_ref, m_ref, out_ref, stat_ref, *extra):
                b_idx = pl.program_id(0) if is_all_h else pl.program_id(1)
                b_log2_t_ref = extra[0] if use_b_cache else None
                if use_b_cache:
                    @pl.when(b_idx == 0)
                    def _init_b():
                        if is_all_h:
                            for h_i in range(h_dim):
                                b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
                        else:
                            b_log2_t_ref[...] = _prep_b_log2_t(b_ref[0])
                masks = []
                for sl in range(bb):
                    mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                    km_kq = jnp.broadcast_to(mv, (s_dim, s_dim)).T > 0.5
                    masks.append((km_kq, jnp.sum(mv) > 0.5))
                m_grid = [[None] * h_eff for _ in range(bb)]
                r_grid = [[None] * h_eff for _ in range(bb)]
                for h in range(h_eff):
                    if use_b_cache:
                        bv_t = b_log2_t_ref[h] if is_all_h else b_log2_t_ref[...]
                    else:
                        bv_t = _prep_b_log2_t(b_ref[h])
                    for sl in range(bb):
                        km_kq, has_v = masks[sl]
                        o, m_t, r_t = _one_head_fwd_v15(
                            q_ref[sl, h], k_ref[sl, h], v_ref[sl, h],
                            bv_t, km_kq, has_v, q_scale, need_lse=True, o_dq_mode=o_dq_mode,
                        )
                        out_ref[sl, h] = o
                        m_grid[sl][h] = m_t
                        r_grid[sl][h] = r_t
                for sl in range(bb):
                    if is_all_h:
                        stat_ref[sl] = jnp.concatenate(m_grid[sl] + r_grid[sl], axis=0)
                    else:
                        stat_ref[sl, 0] = jnp.concatenate([m_grid[sl][0], r_grid[sl][0]], axis=0)

            return pl.pallas_call(
                kernel,
                out_shape=(o_sds, jax.ShapeDtypeStruct(stat_out_shape, jnp.float32)),
                grid=grid,
                in_specs=in_specs,
                out_specs=[o_spec, pl.BlockSpec(stat_block_shape, stat_idx_fn)],
                scratch_shapes=scratch,
                compiler_params=cp,
                name=f"tc2_tpu_tri_v2_{mode_tag}_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}{fwd_suffix}",
            )(q, k, v, tb, sm_arg)

        def kernel(q_ref, k_ref, v_ref, b_ref, m_ref, out_ref, *extra):
            b_idx = pl.program_id(0) if is_all_h else pl.program_id(1)
            b_log2_t_ref = extra[0] if use_b_cache else None
            if use_b_cache:
                @pl.when(b_idx == 0)
                def _init_b():
                    if is_all_h:
                        for h_i in range(h_dim):
                            b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
                    else:
                        b_log2_t_ref[...] = _prep_b_log2_t(b_ref[0])
            masks = []
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                km_kq = jnp.broadcast_to(mv, (s_dim, s_dim)).T > 0.5
                masks.append((km_kq, jnp.sum(mv) > 0.5))
            for h in range(h_eff):
                if use_b_cache:
                    bv_t = b_log2_t_ref[h] if is_all_h else b_log2_t_ref[...]
                else:
                    bv_t = _prep_b_log2_t(b_ref[h])
                for sl in range(bb):
                    km_kq, has_v = masks[sl]
                    out_ref[sl, h] = _one_head_fwd_v15(
                        q_ref[sl, h], k_ref[sl, h], v_ref[sl, h],
                        bv_t, km_kq, has_v, q_scale, need_lse=False, o_dq_mode=o_dq_mode,
                    )

        return pl.pallas_call(
            kernel,
            out_shape=o_sds,
            grid=grid,
            in_specs=in_specs,
            out_specs=o_spec,
            scratch_shapes=scratch,
            compiler_params=cp,
            name=f"tc2_tpu_tri_v2_{mode_tag}_fwd_h{h_dim}_d{d_dim}_s{s_dim}{fwd_suffix}",
        )(q, k, v, tb, sm_arg)

    def _bwd_call(q, k, v, tb, sm, stat, do):
        bb = bb_bwd
        b_dim, h_dim, d_dim, s_dim = q.shape
        if b_dim % bb != 0:
            raise ValueError(f"Core v1.5 {mode} backward batch={b_dim} not divisible by bwd_block_b={bb}")
        nb = b_dim // bb
        h_eff = h_dim if is_all_h else 1
        use_b_cache = (
            allow_bwd_b_cache
            and nb > 1
            and _est_core_v2_bwd_vmem_bytes(h_eff, d_dim, s_dim, b_bytes, block_b=bb, use_b_cache=True)
            <= vlim
        )
        sm_arg = _pack_seq_mask_for_block_b(sm, bb, s_dim)
        if is_all_h:
            grid = (nb,)
            dim_sem = ("arbitrary",)
            idx_fn = lambda bi: (bi, 0, 0, 0)
            b_idx_fn = lambda bi: (0, 0, 0)
            sm_idx_fn = lambda bi: (bi, 0, 0)
            stat_idx_fn = lambda bi: (bi, 0, 0)
            b_spec_shape = (h_dim, s_dim, s_dim)
            q_spec_shape = (bb, h_dim, d_dim, s_dim)
            stat_block_shape = (bb, 2 * h_dim, s_dim)
            b_cache_shape = (h_dim, s_dim, s_dim)
        else:
            grid = (h_dim, nb)
            dim_sem = ("parallel", "arbitrary")
            idx_fn = lambda h, bi: (bi, h, 0, 0)
            b_idx_fn = lambda h, bi: (h, 0, 0)
            sm_idx_fn = lambda h, bi: (bi, 0, 0)
            stat_idx_fn = lambda h, bi: (bi, h, 0, 0)
            b_spec_shape = (1, s_dim, s_dim)
            q_spec_shape = (bb, 1, d_dim, s_dim)
            stat_block_shape = (bb, 1, 2, s_dim)
            b_cache_shape = (s_dim, s_dim)

        sm_spec = (
            pl.BlockSpec((1, 1, s_dim), sm_idx_fn)
            if bb == 1
            else pl.BlockSpec((1, bb, s_dim), sm_idx_fn)
        )

        # Dead o_ref DMA eliminated: Core v2 backward needs only q, k, v, bias, mask, stat, do.
        def kernel(
            q_ref, k_ref, v_ref, b_ref, m_ref, stat_ref, do_ref,
            dq_ref, dk_ref, dv_ref, db_ref, db_acc_t_ref, *extra,
        ):
            b_idx = pl.program_id(0) if is_all_h else pl.program_id(1)
            b_log2_t_ref = extra[0] if use_b_cache else None

            @pl.when(b_idx == 0)
            def _init():
                db_acc_t_ref[...] = jnp.zeros(b_cache_shape, dtype=jnp.float32)
                if use_b_cache:
                    if is_all_h:
                        for h_i in range(h_dim):
                            b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
                    else:
                        b_log2_t_ref[...] = _prep_b_log2_t(b_ref[0])

            masks = []
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                k_valid_k1 = (mv > 0.5).T
                masks.append((k_valid_k1, jnp.sum(mv) > 0.5))

            zero_bf = jnp.zeros((), dtype=jnp.bfloat16)
            for h in range(h_eff):
                if use_b_cache:
                    bv_t = b_log2_t_ref[h] if is_all_h else b_log2_t_ref[...]
                else:
                    bv_t = _prep_b_log2_t(b_ref[h])
                db_acc = db_acc_t_ref[h] if is_all_h else db_acc_t_ref[...]
                for sl in range(bb):
                    km_kq, has_v = masks[sl]
                    dov = jnp.where(has_v, do_ref[sl, h], zero_bf)
                    if is_all_h:
                        m_q = stat_ref[sl, h:h + 1, :]
                        inv_l_q = stat_ref[sl, h_dim + h:h_dim + h + 1, :]
                    else:
                        m_q = stat_ref[sl, 0, 0:1, :]
                        inv_l_q = stat_ref[sl, 0, 1:2, :]
                    dq, dk, dv, ds_kq = _one_head_bwd_v15(
                        q_ref[sl, h], k_ref[sl, h], v_ref[sl, h],
                        None, dov, bv_t,
                        km_kq, m_q, inv_l_q, sc, q_scale, o_dq_mode=o_dq_mode,
                    )
                    dq_ref[sl, h] = dq.astype(jnp.bfloat16)
                    dk_ref[sl, h] = dk.astype(jnp.bfloat16)
                    dv_ref[sl, h] = dv.astype(jnp.bfloat16)
                    db_acc = db_acc + ds_kq
                if is_all_h:
                    db_acc_t_ref[h] = db_acc
                else:
                    db_acc_t_ref[...] = db_acc

            @pl.when(b_idx == (nb - 1))
            def _flush():
                if is_all_h:
                    for h_i in range(h_dim):
                        db_ref[h_i] = db_acc_t_ref[h_i].T.astype(bias_dtype)
                else:
                    db_ref[0] = db_acc_t_ref[...].T.astype(bias_dtype)

        scratch = [pltpu.VMEM(b_cache_shape, jnp.float32)]
        if use_b_cache:
            scratch.append(pltpu.VMEM(b_cache_shape, jnp.float32))

        return pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((h_dim, s_dim, s_dim), bias_dtype),
            ),
            grid=grid,
            in_specs=[
                pl.BlockSpec(q_spec_shape, idx_fn),
                pl.BlockSpec(q_spec_shape, idx_fn),
                pl.BlockSpec(q_spec_shape, idx_fn),
                pl.BlockSpec(b_spec_shape, b_idx_fn),
                sm_spec,
                pl.BlockSpec(stat_block_shape, stat_idx_fn),
                pl.BlockSpec(q_spec_shape, idx_fn),
            ],
            out_specs=[
                pl.BlockSpec(q_spec_shape, idx_fn),
                pl.BlockSpec(q_spec_shape, idx_fn),
                pl.BlockSpec(q_spec_shape, idx_fn),
                pl.BlockSpec(b_spec_shape, b_idx_fn),
            ],
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=dim_sem,
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            ),
            name=f"tc2_tpu_tri_v2_{mode_tag}_bwd_h{h_dim}_d{d_dim}_s{s_dim}{bwd_suffix}",
        )(q, k, v, tb, sm_arg, stat, do)

    @jax.custom_vjp
    def _op(q, k, v, tb, sm):
        return _fwd_call(q, k, v, tb, sm, need_lse=False)

    def _fwd(q, k, v, tb, sm):
        o, stat = _fwd_call(q, k, v, tb, sm, need_lse=True)
        o_s = checkpoint_name(o, "tpu_tri_attn_out")
        stat_s = checkpoint_name(stat, "tpu_triattn_stat")
        return o_s, (q, k, v, tb, sm, stat_s)

    def _bwd(res, do):
        q, k, v, tb, sm, stat = res
        dq, dk, dv, db = _bwd_call(q, k, v, tb, sm, stat, do.astype(jnp.bfloat16))
        return dq, dk, dv, db, None

    _op.defvjp(_fwd, _bwd)
    return _op


# ---------------------------------------------------------------------------
# Path 4: Streaming Fused QKV+Gate + Core v2 + OutProj (+ optional Drop/Res)
# ---------------------------------------------------------------------------

_DEFAULT_TRIATTN_FUSED_V2_O_DQ_MODE = "dot_t"
_DEFAULT_TRIATTN_FUSED_V2_FWD_BB = 4
_DEFAULT_TRIATTN_FUSED_V2_BWD_BB = 4
_TRIATTN_FUSED_V2_V5P_CAP_BYTES = 52 * 1024 * 1024
_TRIATTN_FUSED_V2_V5E_CAP_BYTES = 95 * 1024 * 1024
_TRIATTN_FUSED_V2_V6E_CAP_BYTES = 104 * 1024 * 1024
TRIATTN_FUSED_V2_C64_ENV = "AFM_TPU_TRIATTN_FUSED_V2_C64"


def _triattn_fused_v2_c64_enabled(override: bool | None = None) -> bool:
    """Opt-in gate for narrow-channel ``(C=64, H=4, D=16)`` TemplatePairStack fused TriAttn."""
    if override is not None:
        return bool(override)
    raw = _tpu_env.get_tpu_env(TRIATTN_FUSED_V2_C64_ENV, "").strip().lower()
    return raw in ("1", "true", "t", "yes", "y", "on")


def _triattn_fused_v2_vmem_limit_bytes(vmem_bytes: int, chip_label: str | None) -> int:
    """Apply explicit SKU VMEM caps: 52 MiB (v5p), 95 MiB (v5e), 104 MiB (v6e)."""
    frac_lim = int(int(vmem_bytes) * _DEFAULT_KERNEL_VMEM_LIMIT_FRAC)
    if _is_v5p_chip(chip_label) or int(vmem_bytes) <= (64 * 1024 * 1024):
        return min(frac_lim, _TRIATTN_FUSED_V2_V5P_CAP_BYTES)
    if _is_v5e_chip(chip_label):
        return min(frac_lim, _TRIATTN_FUSED_V2_V5E_CAP_BYTES)
    return min(frac_lim, _TRIATTN_FUSED_V2_V6E_CAP_BYTES)


def _prep_b_log2_t_all_h(tb: jax.Array) -> jax.Array:
    """Precompute per-head centered ``log2(e)``-scaled transposed bias ``[H, S_k, S_q]`` f32."""
    return jax.vmap(_prep_b_log2_t)(tb)


def _est_triattn_fused_v2_fwd_vmem_bytes(
    n: int,
    c: int,
    h: int,
    d: int,
    bias_bytes: int,
    *,
    block_b: int,
    use_b_cache: bool,
    b_precompute: bool = False,
    has_xres: bool = False,
    drop_scale_kind: str = "none",
    x_res_bytes: int = 2,
    drop_scale_bytes: int = 2,
) -> int:
    s_r = _align_up(n, 8)
    s_c = _align_up(n, 128)
    c_c = _align_up(c, 128)
    hd = h * d
    hd_c = _align_up(hd, 128)
    h2_r = _align_up(2 * h, 8)
    bb = max(1, int(block_b))
    bb_r = _align_up(bb, 8)
    ss_pad = s_r * s_c
    ds_b = max(1, int(drop_scale_bytes))
    xr_b = max(1, int(x_res_bytes))
    # Weights resident once (constant BlockSpec index -> single buffer).
    w_buf = c * 4 * hd_c * 2 + hd * c_c * 2 + 8 * (hd_c + c_c) * 2
    if b_precompute:
        bias_buf = h * ss_pad * 4
    else:
        bias_buf = h * ss_pad * bias_bytes + (h * ss_pad * 4 if use_b_cache else 0)
    # Double-buffered x_ln, y (+ optional x_res, drop_scale), stat, seq_mask.
    io_buf = 2 * 2 * bb * s_r * c_c * 2
    if has_xres:
        io_buf += 2 * bb * s_r * c_c * xr_b
    if drop_scale_kind == "nnc":
        io_buf += 2 * bb * s_r * c_c * ds_b
    elif drop_scale_kind == "nn1":
        io_buf += 2 * bb_r * s_c * ds_b
    elif drop_scale_kind in ("1nc", "n1c"):
        io_buf += 2 * max(s_r, bb_r) * c_c * ds_b
    elif drop_scale_kind == "1n1":
        io_buf += 2 * 8 * s_c * ds_b
    elif drop_scale_kind == "n11":
        io_buf += 2 * bb_r * 128 * ds_b
    stat_buf = 2 * bb * h2_r * s_c * 4
    mask_buf = 2 * bb_r * s_c * 4
    # Projected QKV+Gate for one row (or bb rows) + attention working matrices (s_kq, u_kq, km_kq).
    proj_buf = s_r * 4 * hd_c * 2 + 4 * s_r * hd_c * 2
    work_buf = 12 * ss_pad
    return w_buf + bias_buf + io_buf + stat_buf + mask_buf + proj_buf + work_buf


def _est_triattn_fused_v2_bwd_vmem_bytes(
    n: int,
    c: int,
    h: int,
    d: int,
    bias_bytes: int,
    *,
    block_b: int,
    use_b_cache: bool,
    b_precompute: bool = False,
    drop_scale_kind: str = "none",
    drop_scale_bytes: int = 2,
    dy_bytes: int = 2,
    db_partial_bytes: int | None = None,
) -> int:
    s_r = _align_up(n, 8)
    s_c = _align_up(n, 128)
    c_c = _align_up(c, 128)
    hd = h * d
    hd_c = _align_up(hd, 128)
    h2_r = _align_up(2 * h, 8)
    bb = max(1, int(block_b))
    bb_r = _align_up(bb, 8)
    ss_pad = s_r * s_c
    ds_b = max(1, int(drop_scale_bytes))
    dy_b = max(1, int(dy_bytes))
    db_out_b = bias_bytes if db_partial_bytes is None else max(int(bias_bytes), int(db_partial_bytes))
    w_buf = c * 4 * hd_c * 2 + hd * c_c * 2 + 8 * (hd_c + c_c) * 2
    if b_precompute:
        bias_buf = h * ss_pad * (4 + db_out_b + 4)
    else:
        bias_buf = h * ss_pad * (bias_bytes + db_out_b + 4) + (h * ss_pad * 4 if use_b_cache else 0)
    # Double-buffered x_ln, dy, dx_ln (+ optional drop_scale), stat, seq_mask (NO y/o_ref!).
    io_buf = 2 * bb * s_r * c_c * (2 + dy_b + 2)
    if drop_scale_kind == "nnc":
        io_buf += 2 * bb * s_r * c_c * ds_b
    elif drop_scale_kind == "nn1":
        io_buf += 2 * bb_r * s_c * ds_b
    elif drop_scale_kind in ("1nc", "n1c"):
        io_buf += 2 * max(s_r, bb_r) * c_c * ds_b
    elif drop_scale_kind == "1n1":
        io_buf += 2 * 8 * s_c * ds_b
    elif drop_scale_kind == "n11":
        io_buf += 2 * bb_r * 128 * ds_b
    stat_buf = 2 * bb * h2_r * s_c * 4
    mask_buf = 2 * bb_r * s_c * 4
    # Per-row QKV+Gate + dQKVG + d_og buffers + (s_kq, u_kq, dp_r_kq, ds_kq, km_kq).
    proj_buf = 2 * s_r * 4 * hd_c * 2 + 2 * s_r * hd_c * 2
    work_buf = 20 * ss_pad
    return w_buf + bias_buf + io_buf + stat_buf + mask_buf + proj_buf + work_buf


def _round_pair_delta(delta, dtype):
    """Round like the standalone activation before FP32 dropout and residual addition."""
    if dtype == jnp.bfloat16 and jax.default_backend() == "cpu":
        # CPU XLA can elide adjacent f32 -> bf16 -> f32 casts in interpreted Pallas.
        return jax.lax.reduce_precision(delta, exponent_bits=8, mantissa_bits=7)
    return delta.astype(dtype).astype(jnp.float32)


def _classify_drop_scale(drop_scale: jax.Array | None, n: int, c: int) -> str:
    if drop_scale is None:
        return "none"
    sh = tuple(int(x) for x in drop_scale.shape)
    if sh == (n, n, c):
        return "nnc"
    if sh == (n, n, 1):
        return "nn1"
    if sh == (1, n, c):
        return "1nc"
    if sh == (n, 1, c):
        return "n1c"
    if sh == (1, n, 1):
        return "1n1"
    if sh == (n, 1, 1):
        return "n11"
    raise ValueError(
        f"Unsupported drop_scale shape {sh} for (N={n}, C={c}); expected broadcastable to (N, N, C)"
    )


def _pack_drop_scale(drop_scale: jax.Array, kind: str, bb: int, n: int, c: int) -> jax.Array:
    if kind == "nnc":
        return drop_scale
    if kind == "nn1":
        nb = n // bb
        return drop_scale[:, :, 0].reshape((nb, bb, n))
    if kind == "1nc":
        return drop_scale
    if kind == "n1c":
        nb = n // bb
        return drop_scale[:, 0, :].reshape((nb, bb, c))
    if kind == "1n1":
        return drop_scale[:, :, 0]  # (1, N)
    if kind == "n11":
        nb = n // bb
        return drop_scale[:, 0, 0].reshape((nb, bb, 1))
    raise ValueError(f"Unknown drop_scale kind={kind!r}")


def _drop_scale_block_spec(kind: str, bb: int, n: int, c: int):
    from jax.experimental import pallas as pl

    if kind == "nnc":
        return pl.BlockSpec((bb, n, c), lambda bi: (bi, 0, 0))
    if kind == "nn1":
        return pl.BlockSpec((1, bb, n), lambda bi: (bi, 0, 0))
    if kind == "1nc":
        return pl.BlockSpec((1, n, c), lambda bi: (0, 0, 0))
    if kind == "n1c":
        return pl.BlockSpec((1, bb, c), lambda bi: (bi, 0, 0))
    if kind == "1n1":
        return pl.BlockSpec((1, n), lambda bi: (0, 0))
    if kind == "n11":
        return pl.BlockSpec((1, bb, 1), lambda bi: (bi, 0, 0))
    raise ValueError(f"Unknown drop_scale kind={kind!r}")


def _slice_drop_scale_row(ds_ref, kind: str, sl: int, n: int, c: int) -> jax.Array:
    if kind == "nnc":
        return ds_ref[sl]  # [N, C]
    if kind == "nn1":
        return ds_ref[0, sl:sl + 1, :].T  # [N, 1]
    if kind == "1nc":
        return ds_ref[0]  # [N, C]
    if kind == "n1c":
        return ds_ref[0, sl:sl + 1, :]  # [1, C]
    if kind == "1n1":
        return ds_ref[0:1, :].T  # [N, 1]
    if kind == "n11":
        return ds_ref[0, sl:sl + 1, :]  # [1, 1]
    raise ValueError(f"Unknown drop_scale kind={kind!r}")


def _triattn_fused_v2_mc_cores(nb: int, num_cores: int) -> int:
    nc = int(num_cores)
    nb_i = int(nb)
    return nc if (nc > 1 and nb_i >= nc and nb_i % nc == 0) else 1


def _pack_drop_scale_mc(ds_packed: jax.Array, kind: str, mc: int, nb: int, bb: int, n: int, c: int) -> jax.Array:
    del bb
    if kind == "nnc":
        return ds_packed.reshape((mc, n // mc, n, c))
    if kind in ("nn1", "n1c", "n11"):
        return ds_packed.reshape((mc, nb // mc) + ds_packed.shape[1:])
    return ds_packed


def _drop_scale_block_spec_mc(kind: str, bb: int, n: int, c: int):
    from jax.experimental import pallas as pl

    if kind == "nnc":
        return pl.BlockSpec((1, bb, n, c), lambda ci, bi: (ci, bi, 0, 0))
    if kind == "nn1":
        return pl.BlockSpec((1, 1, bb, n), lambda ci, bi: (ci, bi, 0, 0))
    if kind == "1nc":
        return pl.BlockSpec((1, n, c), lambda ci, bi: (0, 0, 0))
    if kind == "n1c":
        return pl.BlockSpec((1, 1, bb, c), lambda ci, bi: (ci, bi, 0, 0))
    if kind == "1n1":
        return pl.BlockSpec((1, n), lambda ci, bi: (0, 0))
    if kind == "n11":
        return pl.BlockSpec((1, 1, bb, 1), lambda ci, bi: (ci, bi, 0, 0))
    raise ValueError(f"Unknown drop_scale kind={kind!r}")


def _slice_drop_scale_row_mc(ds_ref, kind: str, sl: int) -> jax.Array:
    if kind == "nnc":
        return ds_ref[0, sl]  # [N, C]
    if kind == "nn1":
        return ds_ref[0, 0, sl:sl + 1, :].T  # [N, 1]
    if kind == "1nc":
        return ds_ref[0]  # [N, C]
    if kind == "n1c":
        return ds_ref[0, 0, sl:sl + 1, :]  # [1, C]
    if kind == "1n1":
        return ds_ref[0:1, :].T  # [N, 1]
    if kind == "n11":
        return ds_ref[0, 0, sl:sl + 1, :]  # [1, 1]
    raise ValueError(f"Unknown drop_scale kind={kind!r}")


def select_triattn_fused_v2_plan(
    n: int,
    c: int,
    h: int,
    d: int,
    *,
    bias_bytes: int = 2,
    residual_add: bool = False,
    drop_scale_kind: str = "none",
    x_res_bytes: int = 2,
    drop_scale_bytes: int = 2,
    vmem_bytes: int | None = None,
    vmem_limit_bytes: int | None = None,
    chip: str | None = None,
    num_cores: int | None = None,
    block_b: int | None = None,
    fwd_block_b: int | None = None,
    bwd_block_b: int | None = None,
    b_cache: bool | None = None,
    b_precompute: bool = False,
    o_dq_mode: str = "auto",
) -> dict:
    """Compute SKU-VMEM-checked execution plan for ``pallas_triattn_fused_v2``."""
    n_i, c_i, h_i, d_i = int(n), int(c), int(h), int(d)
    hd = h_i * d_i
    hw_vmem, hw_mxu, hw_chip = _get_tpu_hw()
    eff_chip = hw_chip if chip is None else str(chip)
    eff_vmem = hw_vmem if vmem_bytes is None else int(vmem_bytes)
    hw_cap = _triattn_fused_v2_vmem_limit_bytes(eff_vmem, eff_chip)
    if vmem_limit_bytes is not None:
        vlim = min(int(vmem_limit_bytes), hw_cap)
    else:
        vlim = hw_cap
    eff_cores = _get_tpu_num_cores(eff_chip) if num_cores is None else max(1, int(num_cores))

    eff_mode = _DEFAULT_TRIATTN_FUSED_V2_O_DQ_MODE if o_dq_mode == "auto" else str(o_dq_mode)
    if eff_mode not in ("dot_t", "contract0"):
        raise ValueError(f"Unsupported o_dq_mode={o_dq_mode!r}; expected 'auto', 'dot_t', or 'contract0'")

    align_ok = (
        n_i >= 8
        and c_i >= 128
        and c_i % 128 == 0
        and hd >= 128
        and hd % 128 == 0
        and d_i >= 8
        and d_i % 8 == 0
    )
    if not align_ok:
        return {
            "eligible": False,
            "reason": f"alignment(n={n_i}, c={c_i}, h={h_i}, d={d_i})",
            "vmem_limit_bytes": vlim,
            "o_dq_mode": eff_mode,
        }

    # Live-calibrated bb selection: v6e favors bb=4 through N=640 (bb=2 at N>=800);
    # v5e favors bb=4 through N=512 (bb=2 at N>=640).
    auto_bb = (4 if n_i <= 640 else 2) if int(hw_mxu) >= 256 else (4 if n_i <= 512 else 2)
    req_fwd = fwd_block_b if fwd_block_b is not None else (
        block_b if block_b is not None else _DEFAULT_TRIATTN_FUSED_V2_FWD_BB
    )
    req_bwd = bwd_block_b if bwd_block_b is not None else (
        block_b if block_b is not None else auto_bb
    )
    if b_cache is None:
        # Multi-core Megacore keeps ("parallel", "arbitrary") across both cores whenever nb % num_cores == 0.
        req_fwd_cache = True
        req_bwd_cache = True
    else:
        req_fwd_cache = bool(b_cache)
        req_bwd_cache = bool(b_cache)

    def _pick(is_fwd: bool, req_bb: int, req_c: bool):
        has_explicit = (
            (fwd_block_b is not None if is_fwd else bwd_block_b is not None)
            or block_b is not None
        )
        cands = [int(req_bb)] if has_explicit else []
        if not has_explicit:
            for cand in _ALLOWED_PALLAS_BLOCK_B:
                if cand <= int(req_bb) and cand not in cands:
                    cands.append(cand)
            if not cands:
                cands = list(_ALLOWED_PALLAS_BLOCK_B)
            if eff_cores > 1:
                even_cands = [
                    cand for cand in cands
                    if cand > 0 and n_i % cand == 0 and _triattn_fused_v2_mc_cores(n_i // cand, eff_cores) > 1
                ]
                cands = even_cands + [cand for cand in cands if cand not in even_cands]
        # Try cached first (when allowed), then uncached, stepping down bb until it fits vlim.
        cache_opts = (False,) if b_precompute else ((True, False) if req_c else (False,))
        for use_c in cache_opts:
            for cand in cands:
                if cand <= 0 or n_i % cand != 0:
                    continue
                nb_cand = n_i // cand
                mc_cand = _triattn_fused_v2_mc_cores(nb_cand, eff_cores)
                nb_per_core = nb_cand // mc_cand
                if is_fwd and use_c and b_cache is None and eff_cores > 1 and mc_cand == 1:
                    # On 1D odd-nb fallback on multi-core chips, keep ("parallel",) instead of stalling Core 1.
                    continue
                eff_c = bool(use_c and nb_per_core > 1)
                if is_fwd:
                    est = _est_triattn_fused_v2_fwd_vmem_bytes(
                        n_i, c_i, h_i, d_i, bias_bytes,
                        block_b=cand, use_b_cache=eff_c, b_precompute=b_precompute,
                        has_xres=residual_add, drop_scale_kind=drop_scale_kind,
                        x_res_bytes=x_res_bytes, drop_scale_bytes=drop_scale_bytes,
                    )
                    if est <= vlim:
                        return cand, eff_c, est, mc_cand, 0
                else:
                    if mc_cand > 1:
                        db_p_opts = (4,) if int(bias_bytes) >= 4 else (4, int(bias_bytes))
                    else:
                        db_p_opts = (int(bias_bytes),)
                    eff_dy_bytes = 4 if (drop_scale_kind != "none" and residual_add and int(x_res_bytes) >= 4) else 2
                    for db_pb in db_p_opts:
                        est = _est_triattn_fused_v2_bwd_vmem_bytes(
                            n_i, c_i, h_i, d_i, bias_bytes,
                            block_b=cand, use_b_cache=eff_c, b_precompute=b_precompute,
                            drop_scale_kind=drop_scale_kind, drop_scale_bytes=drop_scale_bytes,
                            dy_bytes=eff_dy_bytes,
                            db_partial_bytes=db_pb,
                        )
                        if est <= vlim:
                            return cand, eff_c, est, mc_cand, (db_pb if mc_cand > 1 else 0)
        return None, False, None, 1, 0

    bb_f, cache_f, est_f, mc_f, _ = _pick(True, int(req_fwd), req_fwd_cache)
    bb_b, cache_b, est_b, mc_b, db_pb_b = _pick(False, int(req_bwd), req_bwd_cache)
    if bb_f is None or bb_b is None:
        return {
            "eligible": False,
            "reason": f"vmem_exceeded(n={n_i}, vlim={vlim})",
            "vmem_limit_bytes": vlim,
            "o_dq_mode": eff_mode,
        }
    return {
        "eligible": True,
        "reason": "ok",
        "fwd_block_b": bb_f,
        "bwd_block_b": bb_b,
        "fwd_b_cache": cache_f,
        "bwd_b_cache": cache_b,
        "b_precompute": bool(b_precompute),
        "o_dq_mode": eff_mode,
        "num_cores": eff_cores,
        "fwd_megacore_cores": mc_f,
        "bwd_megacore_cores": mc_b,
        "megacore_cores": min(mc_f, mc_b),
        "bwd_db_partial_bytes": db_pb_b,
        "est_fwd_vmem_bytes": est_f,
        "est_bwd_vmem_bytes": est_b,
        "vmem_limit_bytes": vlim,
    }


def can_use_triattn_fused_v2(
    n: int,
    c: int,
    h: int,
    d: int,
    *,
    bias_bytes: int = 2,
    residual_add: bool = False,
    drop_scale_kind: str = "none",
    x_res_bytes: int = 2,
    drop_scale_bytes: int = 2,
    vmem_bytes: int | None = None,
    vmem_limit_bytes: int | None = None,
    chip: str | None = None,
) -> bool:
    """Return True if ``pallas_triattn_fused_v2`` is alignment- and VMEM-eligible."""
    return bool(
        select_triattn_fused_v2_plan(
            n, c, h, d,
            bias_bytes=bias_bytes,
            residual_add=residual_add,
            drop_scale_kind=drop_scale_kind,
            x_res_bytes=x_res_bytes,
            drop_scale_bytes=drop_scale_bytes,
            vmem_bytes=vmem_bytes,
            vmem_limit_bytes=vmem_limit_bytes,
            chip=chip,
        )["eligible"]
    )


def reference_triattn_fused_v2(
    x_ln: jax.Array,
    bias: jax.Array,
    seq_mask: jax.Array,
    w_q: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_g: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    *,
    b_g: jax.Array | None = None,
    x_res: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    residual_add: bool = False,
    scale: float | None = None,
) -> jax.Array:
    """Pure-JAX exact reference matching AF2 ``TriangleAttention`` (+ optional drop/res)."""
    d = int(w_q.shape[2])
    sc = float(d) ** (-0.5) if scale is None else float(scale)
    out_dtype = x_res.dtype if (residual_add and x_res is not None) else x_ln.dtype

    x_f = x_ln.astype(jnp.float32)
    q = jnp.einsum("bqa,ahd->bqhd", x_f, w_q.astype(jnp.float32)) * sc
    k = jnp.einsum("bka,ahd->bkhd", x_f, w_k.astype(jnp.float32))
    v = jnp.einsum("bka,ahd->bkhd", x_f, w_v.astype(jnp.float32))

    # Center FP32 bias per-query over finite entries before adding Q@K so huge constant
    # shifts (-2e9/+1e8) never destroy Q@K mantissas in fwd or param gradients.
    b_f = bias.astype(jnp.float32)
    b_fin = jnp.isfinite(b_f)
    b_max = jnp.max(jnp.where(b_fin, b_f, -jnp.inf), axis=-1, keepdims=True)
    b_shift = jax.lax.stop_gradient(jnp.where(jnp.isfinite(b_max), b_max, 0.0))
    b_centered = jnp.where(b_fin, b_f - b_shift, -jnp.inf)

    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) + b_centered[None]
    k_bool = (seq_mask > 0.5) if seq_mask.dtype != jnp.bool_ else seq_mask
    has_v = jnp.any(k_bool, axis=-1)  # [N]
    safe_m = jnp.where(has_v[:, None], k_bool, True)
    valid_k = safe_m[:, None, None, :] & jnp.isfinite(logits)
    has_fin = jnp.any(valid_k, axis=-1, keepdims=True)
    logits_safe = jnp.where(valid_k, logits, -jnp.inf)
    m_raw = jax.lax.stop_gradient(jnp.max(logits_safe, axis=-1, keepdims=True))
    m_safe = jnp.where(has_fin, m_raw, 0.0)
    # Double-where keeps exp input finite on all-(-inf) rows so reverse-mode AD yields exact 0 (zero NaN).
    diff_safe = jnp.where(valid_k, logits - m_safe, 0.0)
    p = jnp.where(valid_k, jnp.exp(diff_safe), 0.0)
    denom = jnp.sum(p, axis=-1, keepdims=True)
    valid_row = has_v[:, None, None, None] & has_fin
    p = jnp.where(valid_row, p / jnp.where(denom > 0.0, denom, 1.0), 0.0)
    o = jnp.where(
        jnp.transpose(valid_row, (0, 2, 1, 3)),
        jnp.einsum("bhqk,bkhd->bqhd", p, v),
        0.0,
    )

    g_raw = jnp.einsum("bqa,ahd->bqhd", x_f, w_g.astype(jnp.float32))
    if b_g is not None:
        g_raw = g_raw + b_g.astype(jnp.float32)[None, None, :, :]
    og = o * jax.nn.sigmoid(g_raw)
    delta = jnp.einsum("bqhd,hdc->bqc", og, w_o.astype(jnp.float32)) + b_o.astype(jnp.float32)
    if residual_add:
        delta = _round_pair_delta(delta, out_dtype)

    if drop_scale is not None:
        delta = delta * drop_scale.astype(jnp.float32)
    if residual_add:
        if x_res is None:
            raise ValueError("x_res must be provided when residual_add=True")
        return (x_res.astype(jnp.float32) + delta).astype(out_dtype)
    return delta.astype(out_dtype)


def _chunked_triattn_fused_v2_fallback(
    x_ln: jax.Array,
    bias: jax.Array,
    seq_mask: jax.Array,
    w_q: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_g: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    *,
    b_g: jax.Array | None = None,
    x_res: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    residual_add: bool = False,
    scale: float | None = None,
) -> jax.Array:
    """Strict-O(N^2)-HBM chunked fallback via ``lax.scan`` + ``tpu_triangle_attention_bhds``."""
    s_dim, _, c_dim = (int(v) for v in x_ln.shape)
    d_dim = int(w_q.shape[2])
    sc = float(d_dim) ** (-0.5) if scale is None else float(scale)
    out_dtype = x_res.dtype if (residual_add and x_res is not None) else x_ln.dtype
    ds_kind = _classify_drop_scale(drop_scale, s_dim, c_dim)
    chunk_b = next(g for g in (32, 16, 8, 4, 2, 1) if s_dim % g == 0)
    num_chunks = s_dim // chunk_b
    use_res = bool(residual_add and x_res is not None)

    x_chunks = x_ln.reshape((num_chunks, chunk_b, s_dim, c_dim))
    m_chunks = seq_mask.reshape((num_chunks, chunk_b, s_dim))
    xr_chunks = x_res.reshape((num_chunks, chunk_b, s_dim, c_dim)) if use_res else None
    ds_row_sliced = ds_kind in ("nnc", "nn1", "n1c", "n11")
    ds_chunks = (
        drop_scale.reshape((num_chunks, chunk_b) + drop_scale.shape[1:])
        if (drop_scale is not None and ds_row_sliced)
        else None
    )
    scan_inputs = (
        x_chunks,
        m_chunks,
        xr_chunks if xr_chunks is not None else jnp.zeros((num_chunks,), dtype=jnp.bool_),
        ds_chunks if ds_chunks is not None else jnp.zeros((num_chunks,), dtype=jnp.bool_),
    )

    def _step(_carry, inp):
        xc, mc, xrc, dsc = inp
        q = jnp.einsum("bqa,ahd->bhqd", xc, w_q.astype(xc.dtype))
        k = jnp.einsum("bka,ahd->bhkd", xc, w_k.astype(xc.dtype))
        v = jnp.einsum("bka,ahd->bhkd", xc, w_v.astype(xc.dtype))
        o_bhds = tpu_triangle_attention_bhds(
            jnp.swapaxes(q, -1, -2),
            jnp.swapaxes(k, -1, -2),
            jnp.swapaxes(v, -1, -2),
            bias,
            mc,
            scale=sc,
        )
        o_bqhd = jnp.transpose(o_bhds, (0, 3, 1, 2)).astype(jnp.float32)
        g_raw = jnp.einsum("bqa,ahd->bqhd", xc.astype(jnp.float32), w_g.astype(jnp.float32))
        if b_g is not None:
            g_raw = g_raw + b_g.astype(jnp.float32)[None, None, :, :]
        og = o_bqhd * jax.nn.sigmoid(g_raw)
        delta = jnp.einsum("bqhd,hdc->bqc", og, w_o.astype(jnp.float32)) + b_o.astype(jnp.float32)
        if use_res:
            delta = _round_pair_delta(delta, out_dtype)
        if drop_scale is not None:
            ds_cur = dsc if ds_row_sliced else drop_scale
            delta = delta * ds_cur.astype(jnp.float32)
        if use_res:
            yc = (xrc.astype(jnp.float32) + delta).astype(out_dtype)
        else:
            yc = delta.astype(out_dtype)
        return None, yc

    _, ys = jax.lax.scan(_step, None, scan_inputs)
    return ys.reshape((s_dim, s_dim, c_dim))


@functools.lru_cache(maxsize=128)
def _make_triattn_fused_v2_op(
    scale: float,
    vmem_limit_bytes: int,
    bias_dtype: jnp.dtype,
    c_dim: int,
    h_dim: int,
    d_dim: int,
    s_dim: int,
    bb_fwd: int,
    bb_bwd: int,
    fwd_b_cache: bool,
    bwd_b_cache: bool,
    b_precompute: bool,
    o_dq_mode: str,
    has_bg: bool,
    has_xres: bool,
    drop_scale_kind: str,
    residual_add: bool,
    out_dtype: jnp.dtype,
    proj_mode: str = "per_row",
    num_cores: int = 1,
    bwd_db_partial_bytes: int | None = None,
    full_param_min_n: int = 0,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    sc = float(scale)
    q_scale = sc * _LOG2E
    vlim = int(vmem_limit_bytes)
    hd_dim = h_dim * d_dim
    nb_fwd = s_dim // bb_fwd
    nb_bwd = s_dim // bb_bwd
    use_bg = bool(has_bg)
    use_xres = bool(has_xres and residual_add)
    use_ds = drop_scale_kind != "none"
    batched_proj = proj_mode == "batched_bb"
    mc_req = max(1, int(num_cores))
    mc_fwd = _triattn_fused_v2_mc_cores(nb_fwd, mc_req)
    mc_bwd = _triattn_fused_v2_mc_cores(nb_bwd, mc_req)
    bias_bytes_i = int(jnp.dtype(bias_dtype).itemsize)
    if mc_bwd > 1:
        if bwd_db_partial_bytes is None:
            eff_dy_bytes = 4 if (use_ds and jnp.dtype(out_dtype) == jnp.float32) else 2
            est_f32_p = _est_triattn_fused_v2_bwd_vmem_bytes(
                s_dim, c_dim, h_dim, d_dim, bias_bytes_i,
                block_b=bb_bwd,
                use_b_cache=bool(bwd_b_cache and not b_precompute and (nb_bwd // mc_bwd) > 1),
                b_precompute=b_precompute,
                drop_scale_kind=drop_scale_kind,
                dy_bytes=eff_dy_bytes,
                db_partial_bytes=4,
            )
            db_p_bytes = 4 if est_f32_p <= vlim else bias_bytes_i
        else:
            db_p_bytes = int(bwd_db_partial_bytes)
        db_partial_dtype = jnp.float32 if db_p_bytes >= 4 else bias_dtype
    else:
        db_partial_dtype = bias_dtype

    def _row_qkvg_heads(x_sl, w_qkvg_mat, b_g_row):
        qkvg = jnp.dot(x_sl, w_qkvg_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        q_t = qkvg[:, 0:hd_dim].T
        k_t = qkvg[:, hd_dim:2 * hd_dim].T
        v_t = qkvg[:, 2 * hd_dim:3 * hd_dim].T
        g_raw = qkvg[:, 3 * hd_dim:4 * hd_dim].astype(jnp.float32)
        if use_bg:
            g_raw = g_raw + b_g_row.astype(jnp.float32)
        sig_g_t = jax.nn.sigmoid(g_raw).T
        return q_t, k_t, v_t, sig_g_t

    def _fwd_call(x_ln, tb, sm_f32, w_qkvg, w_o_2d, b_g_2d, b_o_2d, x_res, ds_packed, *, need_lse: bool):
        bb = bb_fwd
        nb = nb_fwd
        if mc_fwd > 1:
            mc = mc_fwd
            nb_c = nb // mc
            s_c = s_dim // mc
            use_cache = bool(fwd_b_cache and not b_precompute and nb_c > 1)
            b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
            dim_sem = ("parallel", "arbitrary") if use_cache else ("parallel", "parallel")
            sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim).reshape(
                (mc, nb_c, 1 if bb == 1 else bb, s_dim)
            )
            x_mc = x_ln.reshape((mc, s_c, s_dim, c_dim))
            in_specs = [
                pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((1, 1, 1 if bb == 1 else bb, s_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((c_dim, 4 * hd_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((hd_dim, c_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((8, hd_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((8, c_dim), lambda ci, bi: (0, 0)),
            ]
            dyn_args = [x_mc, b_arg, sm_arg, w_qkvg, w_o_2d, b_g_2d, b_o_2d]
            if use_xres:
                in_specs.append(pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)))
                dyn_args.append(x_res.reshape((mc, s_c, s_dim, c_dim)))
            if use_ds:
                in_specs.append(_drop_scale_block_spec_mc(drop_scale_kind, bb, s_dim, c_dim))
                dyn_args.append(_pack_drop_scale_mc(ds_packed, drop_scale_kind, mc, nb, bb, s_dim, c_dim))
            y_spec = pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0))
            y_sds = jax.ShapeDtypeStruct((mc, s_c, s_dim, c_dim), out_dtype)
            scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)] if use_cache else []
            cp = pltpu.CompilerParams(
                dimension_semantics=dim_sem,
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            )
            n_extra_in = int(use_xres) + int(use_ds)

            def _body_mc(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, out_refs, tail):
                opt_in = tail[:n_extra_in]
                sc_refs = tail[n_extra_in:]
                x_res_ref = opt_in[0] if use_xres else None
                ds_ref = opt_in[int(use_xres)] if use_ds else None
                y_ref = out_refs[0]
                stat_ref = out_refs[1] if need_lse else None
                bi_local = pl.program_id(1)
                b_log2_t_ref = sc_refs[0] if use_cache else None
                if use_cache:
                    @pl.when(bi_local == 0)
                    def _init_b():
                        for h_i in range(h_dim):
                            b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
                w_qkvg_mat = wqkvg_ref[...]
                w_o_mat = wo_ref[...]
                b_g_row = bg_ref[0:1, :]
                b_o_row = bo_ref[0:1, :].astype(jnp.float32)

                if batched_proj and bb > 1:
                    x_all = x_ref[0].reshape((bb * s_dim, c_dim))
                    qkvg_all = jnp.dot(x_all, w_qkvg_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                    qkvg_all = qkvg_all.reshape((bb, s_dim, 4 * hd_dim))
                else:
                    qkvg_all = None

                for sl in range(bb):
                    mv = m_ref[0, 0] if bb == 1 else m_ref[0, 0, sl:sl + 1, :]
                    km_kq = jnp.broadcast_to(mv, (s_dim, s_dim)).T > 0.5
                    has_v = jnp.sum(mv) > 0.5
                    if qkvg_all is not None:
                        qkvg = qkvg_all[sl]
                        q_t = qkvg[:, 0:hd_dim].T
                        k_t = qkvg[:, hd_dim:2 * hd_dim].T
                        v_t = qkvg[:, 2 * hd_dim:3 * hd_dim].T
                        g_raw = qkvg[:, 3 * hd_dim:4 * hd_dim].astype(jnp.float32)
                        if use_bg:
                            g_raw = g_raw + b_g_row.astype(jnp.float32)
                        sig_g_t = jax.nn.sigmoid(g_raw).T
                    else:
                        q_t, k_t, v_t, sig_g_t = _row_qkvg_heads(x_ref[0, sl], w_qkvg_mat, b_g_row)

                    og_list = []
                    m_list = []
                    r_list = []
                    for h in range(h_dim):
                        lo, hi = h * d_dim, (h + 1) * d_dim
                        o_sd, m_q, inv_l_q = _one_head_fwd_core_v2(
                            q_t[lo:hi].T, k_t[lo:hi].T, v_t[lo:hi].T,
                            (b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))), km_kq, has_v, q_scale,
                            need_lse=True, o_dq_mode=o_dq_mode,
                        )
                        og_list.append((o_sd.T.astype(jnp.float32) * sig_g_t[lo:hi]).astype(jnp.bfloat16))
                        if need_lse:
                            m_list.append(m_q)
                            r_list.append(inv_l_q)
                    og_all = jnp.concatenate(og_list, axis=0).T  # [S, H*D]
                    delta = jnp.dot(og_all, w_o_mat, preferred_element_type=jnp.float32) + b_o_row
                    if use_xres:
                        delta = _round_pair_delta(delta, out_dtype)
                    if use_ds:
                        delta = delta * _slice_drop_scale_row_mc(ds_ref, drop_scale_kind, sl).astype(jnp.float32)
                    if use_xres:
                        y_ref[0, sl] = (x_res_ref[0, sl].astype(jnp.float32) + delta).astype(out_dtype)
                    else:
                        y_ref[0, sl] = delta.astype(out_dtype)
                    if need_lse:
                        stat_ref[0, sl] = jnp.concatenate(m_list + r_list, axis=0)

            if need_lse:
                def kernel_lse_mc(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, *rest):
                    opt_in = rest[:n_extra_in]
                    y_ref, stat_ref = rest[n_extra_in:n_extra_in + 2]
                    sc_refs = rest[n_extra_in + 2:]
                    _body_mc(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, (y_ref, stat_ref), opt_in + sc_refs)

                y_mc, stat_mc = pl.pallas_call(
                    kernel_lse_mc,
                    out_shape=(y_sds, jax.ShapeDtypeStruct((mc, s_c, 2 * h_dim, s_dim), jnp.float32)),
                    grid=(mc, nb_c),
                    in_specs=in_specs,
                    out_specs=[y_spec, pl.BlockSpec((1, bb, 2 * h_dim, s_dim), lambda ci, bi: (ci, bi, 0, 0))],
                    scratch_shapes=scratch,
                    compiler_params=cp,
                    name=f"tc2_tpu_tri_fused_v2_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
                )(*dyn_args)
                return y_mc.reshape((s_dim, s_dim, c_dim)), stat_mc.reshape((s_dim, 2 * h_dim, s_dim))

            def kernel_fwd_mc(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, *rest):
                opt_in = rest[:n_extra_in]
                y_ref = rest[n_extra_in]
                sc_refs = rest[n_extra_in + 1:]
                _body_mc(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, (y_ref,), opt_in + sc_refs)

            y_mc = pl.pallas_call(
                kernel_fwd_mc,
                out_shape=y_sds,
                grid=(mc, nb_c),
                in_specs=in_specs,
                out_specs=y_spec,
                scratch_shapes=scratch,
                compiler_params=cp,
                name=f"tc2_tpu_tri_fused_v2_fwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
            )(*dyn_args)
            return y_mc.reshape((s_dim, s_dim, c_dim))

        use_cache = bool(fwd_b_cache and not b_precompute and nb > 1)
        b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
        dim_sem = ("arbitrary",) if use_cache else ("parallel",)
        sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim)

        in_specs = [
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((1, 1 if bb == 1 else bb, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((c_dim, 4 * hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((hd_dim, c_dim), lambda bi: (0, 0)),
            pl.BlockSpec((8, hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((8, c_dim), lambda bi: (0, 0)),
        ]
        dyn_args = [x_ln, b_arg, sm_arg, w_qkvg, w_o_2d, b_g_2d, b_o_2d]
        if use_xres:
            in_specs.append(pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)))
            dyn_args.append(x_res)
        if use_ds:
            in_specs.append(_drop_scale_block_spec(drop_scale_kind, bb, s_dim, c_dim))
            dyn_args.append(ds_packed)

        y_spec = pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0))
        y_sds = jax.ShapeDtypeStruct((s_dim, s_dim, c_dim), out_dtype)
        scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)] if use_cache else []
        cp = pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )
        n_extra_in = int(use_xres) + int(use_ds)

        def _body(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, out_refs, tail):
            opt_in = tail[:n_extra_in]
            sc_refs = tail[n_extra_in:]
            x_res_ref = opt_in[0] if use_xres else None
            ds_ref = opt_in[int(use_xres)] if use_ds else None
            y_ref = out_refs[0]
            stat_ref = out_refs[1] if need_lse else None
            bi = pl.program_id(0)
            b_log2_t_ref = sc_refs[0] if use_cache else None
            if use_cache:
                @pl.when(bi == 0)
                def _init_b():
                    for h_i in range(h_dim):
                        b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
            w_qkvg_mat = wqkvg_ref[...]
            w_o_mat = wo_ref[...]
            b_g_row = bg_ref[0:1, :]
            b_o_row = bo_ref[0:1, :].astype(jnp.float32)

            if batched_proj and bb > 1:
                x_all = x_ref[...].reshape((bb * s_dim, c_dim))
                qkvg_all = jnp.dot(x_all, w_qkvg_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                qkvg_all = qkvg_all.reshape((bb, s_dim, 4 * hd_dim))
            else:
                qkvg_all = None


            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                km_kq = jnp.broadcast_to(mv, (s_dim, s_dim)).T > 0.5
                has_v = jnp.sum(mv) > 0.5
                if qkvg_all is not None:
                    qkvg = qkvg_all[sl]
                    q_t = qkvg[:, 0:hd_dim].T
                    k_t = qkvg[:, hd_dim:2 * hd_dim].T
                    v_t = qkvg[:, 2 * hd_dim:3 * hd_dim].T
                    g_raw = qkvg[:, 3 * hd_dim:4 * hd_dim].astype(jnp.float32)
                    if use_bg:
                        g_raw = g_raw + b_g_row.astype(jnp.float32)
                    sig_g_t = jax.nn.sigmoid(g_raw).T
                else:
                    q_t, k_t, v_t, sig_g_t = _row_qkvg_heads(x_ref[sl], w_qkvg_mat, b_g_row)

                og_list = []
                m_list = []
                r_list = []
                for h in range(h_dim):
                    lo, hi = h * d_dim, (h + 1) * d_dim
                    o_sd, m_q, inv_l_q = _one_head_fwd_core_v2(
                        q_t[lo:hi].T, k_t[lo:hi].T, v_t[lo:hi].T,
                        (b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))), km_kq, has_v, q_scale,
                        need_lse=True, o_dq_mode=o_dq_mode,
                    )
                    og_list.append((o_sd.T.astype(jnp.float32) * sig_g_t[lo:hi]).astype(jnp.bfloat16))
                    if need_lse:
                        m_list.append(m_q)
                        r_list.append(inv_l_q)
                og_all = jnp.concatenate(og_list, axis=0).T  # [S, H*D]
                delta = jnp.dot(og_all, w_o_mat, preferred_element_type=jnp.float32) + b_o_row
                if use_xres:
                    delta = _round_pair_delta(delta, out_dtype)
                if use_ds:
                    delta = delta * _slice_drop_scale_row(ds_ref, drop_scale_kind, sl, s_dim, c_dim).astype(jnp.float32)
                if use_xres:
                    y_ref[sl] = (x_res_ref[sl].astype(jnp.float32) + delta).astype(out_dtype)
                else:
                    y_ref[sl] = delta.astype(out_dtype)
                if need_lse:
                    stat_ref[sl] = jnp.concatenate(m_list + r_list, axis=0)

        if need_lse:
            def kernel_lse(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, *rest):
                opt_in = rest[:n_extra_in]
                y_ref, stat_ref = rest[n_extra_in:n_extra_in + 2]
                sc_refs = rest[n_extra_in + 2:]
                _body(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, (y_ref, stat_ref), opt_in + sc_refs)

            return pl.pallas_call(
                kernel_lse,
                out_shape=(y_sds, jax.ShapeDtypeStruct((s_dim, 2 * h_dim, s_dim), jnp.float32)),
                grid=(nb,),
                in_specs=in_specs,
                out_specs=[y_spec, pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0))],
                scratch_shapes=scratch,
                compiler_params=cp,
                name=f"tc2_tpu_tri_fused_v2_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
            )(*dyn_args)

        def kernel_fwd(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, *rest):
            opt_in = rest[:n_extra_in]
            y_ref = rest[n_extra_in]
            sc_refs = rest[n_extra_in + 1:]
            _body(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, (y_ref,), opt_in + sc_refs)

        return pl.pallas_call(
            kernel_fwd,
            out_shape=y_sds,
            grid=(nb,),
            in_specs=in_specs,
            out_specs=y_spec,
            scratch_shapes=scratch,
            compiler_params=cp,
            name=f"tc2_tpu_tri_fused_v2_fwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
        )(*dyn_args)

    def _bwd_call(x_ln, tb, sm_f32, w_qkvg, w_o_2d, b_g_2d, ds_packed, stat, dy):
        bb = bb_bwd
        nb = nb_bwd
        if mc_bwd > 1:
            mc = mc_bwd
            nb_c = nb // mc
            s_c = s_dim // mc
            use_cache = bool(bwd_b_cache and not b_precompute and nb_c > 1)
            b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
            sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim).reshape(
                (mc, nb_c, 1 if bb == 1 else bb, s_dim)
            )
            in_specs = [
                pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((1, 1, 1 if bb == 1 else bb, s_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((c_dim, 4 * hd_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((hd_dim, c_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((8, hd_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((1, bb, 2 * h_dim, s_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
            ]
            dyn_args = [
                x_ln.reshape((mc, s_c, s_dim, c_dim)),
                b_arg,
                sm_arg,
                w_qkvg,
                w_o_2d,
                b_g_2d,
                stat.reshape((mc, s_c, 2 * h_dim, s_dim)),
                dy.reshape((mc, s_c, s_dim, c_dim)),
            ]
            if use_ds:
                in_specs.append(_drop_scale_block_spec_mc(drop_scale_kind, bb, s_dim, c_dim))
                dyn_args.append(_pack_drop_scale_mc(ds_packed, drop_scale_kind, mc, nb, bb, s_dim, c_dim))

            n_extra_in = int(use_ds)
            scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)]
            if use_cache:
                scratch.append(pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32))

            def kernel_bwd_mc(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, stat_ref, dy_ref, *rest):
                opt_in = rest[:n_extra_in]
                dx_ref, db_ref = rest[n_extra_in:n_extra_in + 2]
                sc_refs = rest[n_extra_in + 2:]
                ds_ref = opt_in[0] if use_ds else None
                db_acc_t_ref = sc_refs[0]
                b_log2_t_ref = sc_refs[1] if use_cache else None
                bi_local = pl.program_id(1)

                @pl.when(bi_local == 0)
                def _init():
                    db_acc_t_ref[...] = jnp.zeros((h_dim, s_dim, s_dim), dtype=jnp.float32)
                    if use_cache:
                        for h_i in range(h_dim):
                            b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])

                w_qkvg_mat = wqkvg_ref[...]
                w_o_mat = wo_ref[...]
                b_g_row = bg_ref[0:1, :]

                if batched_proj and bb > 1:
                    x_all = x_ref[0].reshape((bb * s_dim, c_dim))
                    qkvg_all = jnp.dot(x_all, w_qkvg_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                    qkvg_all = qkvg_all.reshape((bb, s_dim, 4 * hd_dim))
                else:
                    qkvg_all = None

                for sl in range(bb):
                    mv = m_ref[0, 0] if bb == 1 else m_ref[0, 0, sl:sl + 1, :]
                    km_kq = jnp.broadcast_to(mv, (s_dim, s_dim)).T > 0.5
                    has_v = jnp.sum(mv) > 0.5
                    if qkvg_all is not None:
                        qkvg = qkvg_all[sl]
                        q_t = qkvg[:, 0:hd_dim].T
                        k_t = qkvg[:, hd_dim:2 * hd_dim].T
                        v_t = qkvg[:, 2 * hd_dim:3 * hd_dim].T
                        g_raw = qkvg[:, 3 * hd_dim:4 * hd_dim].astype(jnp.float32)
                        if use_bg:
                            g_raw = g_raw + b_g_row.astype(jnp.float32)
                        sig_g_t = jax.nn.sigmoid(g_raw).T
                    else:
                        q_t, k_t, v_t, sig_g_t = _row_qkvg_heads(x_ref[0, sl], w_qkvg_mat, b_g_row)

                    dy_delta = dy_ref[0, sl].astype(jnp.float32)
                    if use_ds:
                        dy_delta = dy_delta * _slice_drop_scale_row_mc(ds_ref, drop_scale_kind, sl).astype(jnp.float32)
                    d_og_all_t = jnp.dot(dy_delta.astype(jnp.bfloat16), w_o_mat.T, preferred_element_type=jnp.float32).T

                    dq_list = []
                    dk_list = []
                    dv_list = []
                    dg_list = []
                    for h in range(h_dim):
                        lo, hi = h * d_dim, (h + 1) * d_dim
                        sig_h = sig_g_t[lo:hi]
                        d_og_h = jnp.where(has_v, d_og_all_t[lo:hi], 0.0)
                        do_h_sd = (d_og_h * sig_h).T
                        m_q = stat_ref[0, sl, h:h + 1, :]
                        inv_l_q = stat_ref[0, sl, h_dim + h:h_dim + h + 1, :]
                        dq_sd, dk_sd, dv_sd, ds_kq, o_ds = _one_head_bwd_core_v2(
                            q_t[lo:hi].T, k_t[lo:hi].T, v_t[lo:hi].T,
                            do_h_sd, (b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))), km_kq, m_q, inv_l_q,
                            sc, q_scale, o_dq_mode=o_dq_mode, return_o_ds=True,
                        )
                        dg_h = jnp.where(
                            has_v,
                            d_og_h * o_ds.astype(jnp.bfloat16).astype(jnp.float32) * sig_h * (1.0 - sig_h),
                            0.0,
                        )
                        dq_list.append(dq_sd.T.astype(jnp.bfloat16))
                        dk_list.append(dk_sd.T.astype(jnp.bfloat16))
                        dv_list.append(dv_sd.T.astype(jnp.bfloat16))
                        dg_list.append(dg_h.astype(jnp.bfloat16))
                        db_acc_t_ref[h] = db_acc_t_ref[h] + ds_kq

                    dqkvg = jnp.concatenate(
                        [
                            jnp.concatenate(dq_list, axis=0).T,
                            jnp.concatenate(dk_list, axis=0).T,
                            jnp.concatenate(dv_list, axis=0).T,
                            jnp.concatenate(dg_list, axis=0).T,
                        ],
                        axis=1,
                    )
                    dx_ref[0, sl] = jnp.dot(dqkvg, w_qkvg_mat.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

                @pl.when(bi_local == (nb_c - 1))
                def _flush():
                    for h_i in range(h_dim):
                        db_ref[0, h_i] = db_acc_t_ref[h_i].T.astype(db_partial_dtype)

            dx_mc, db_partial = pl.pallas_call(
                kernel_bwd_mc,
                out_shape=(
                    jax.ShapeDtypeStruct((mc, s_c, s_dim, c_dim), jnp.bfloat16),
                    jax.ShapeDtypeStruct((mc, h_dim, s_dim, s_dim), db_partial_dtype),
                ),
                grid=(mc, nb_c),
                in_specs=in_specs,
                out_specs=[
                    pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
                    pl.BlockSpec((1, h_dim, s_dim, s_dim), lambda ci, bi: (ci, 0, 0, 0)),
                ],
                scratch_shapes=scratch,
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "arbitrary"),
                    vmem_limit_bytes=vlim,
                    disable_bounds_checks=True,
                ),
                name=f"tc2_tpu_tri_fused_v2_bwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
            )(*dyn_args)
            return (
                dx_mc.reshape((s_dim, s_dim, c_dim)),
                jnp.sum(db_partial.astype(jnp.float32), axis=0).astype(bias_dtype),
            )

        use_cache = bool(bwd_b_cache and not b_precompute and nb > 1)
        b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
        sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim)

        in_specs = [
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((1, 1 if bb == 1 else bb, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((c_dim, 4 * hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((hd_dim, c_dim), lambda bi: (0, 0)),
            pl.BlockSpec((8, hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
        ]
        dyn_args = [x_ln, b_arg, sm_arg, w_qkvg, w_o_2d, b_g_2d, stat, dy]
        if use_ds:
            in_specs.append(_drop_scale_block_spec(drop_scale_kind, bb, s_dim, c_dim))
            dyn_args.append(ds_packed)

        n_extra_in = int(use_ds)
        scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)]
        if use_cache:
            scratch.append(pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32))

        def kernel_bwd(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, stat_ref, dy_ref, *rest):
            opt_in = rest[:n_extra_in]
            dx_ref, db_ref = rest[n_extra_in:n_extra_in + 2]
            sc_refs = rest[n_extra_in + 2:]
            ds_ref = opt_in[0] if use_ds else None
            db_acc_t_ref = sc_refs[0]
            b_log2_t_ref = sc_refs[1] if use_cache else None
            bi = pl.program_id(0)

            @pl.when(bi == 0)
            def _init():
                db_acc_t_ref[...] = jnp.zeros((h_dim, s_dim, s_dim), dtype=jnp.float32)
                if use_cache:
                    for h_i in range(h_dim):
                        b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])

            w_qkvg_mat = wqkvg_ref[...]
            w_o_mat = wo_ref[...]
            b_g_row = bg_ref[0:1, :]


            if batched_proj and bb > 1:
                x_all = x_ref[...].reshape((bb * s_dim, c_dim))
                qkvg_all = jnp.dot(x_all, w_qkvg_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                qkvg_all = qkvg_all.reshape((bb, s_dim, 4 * hd_dim))
            else:
                qkvg_all = None

            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                km_kq = jnp.broadcast_to(mv, (s_dim, s_dim)).T > 0.5
                has_v = jnp.sum(mv) > 0.5
                if qkvg_all is not None:
                    qkvg = qkvg_all[sl]
                    q_t = qkvg[:, 0:hd_dim].T
                    k_t = qkvg[:, hd_dim:2 * hd_dim].T
                    v_t = qkvg[:, 2 * hd_dim:3 * hd_dim].T
                    g_raw = qkvg[:, 3 * hd_dim:4 * hd_dim].astype(jnp.float32)
                    if use_bg:
                        g_raw = g_raw + b_g_row.astype(jnp.float32)
                    sig_g_t = jax.nn.sigmoid(g_raw).T
                else:
                    q_t, k_t, v_t, sig_g_t = _row_qkvg_heads(x_ref[sl], w_qkvg_mat, b_g_row)

                dy_delta = dy_ref[sl].astype(jnp.float32)
                if use_ds:
                    dy_delta = dy_delta * _slice_drop_scale_row(ds_ref, drop_scale_kind, sl, s_dim, c_dim).astype(jnp.float32)
                d_og_all_t = jnp.dot(dy_delta.astype(jnp.bfloat16), w_o_mat.T, preferred_element_type=jnp.float32).T

                dq_list = []
                dk_list = []
                dv_list = []
                dg_list = []
                for h in range(h_dim):
                    lo, hi = h * d_dim, (h + 1) * d_dim
                    sig_h = sig_g_t[lo:hi]
                    d_og_h = jnp.where(has_v, d_og_all_t[lo:hi], 0.0)
                    do_h_sd = (d_og_h * sig_h).T
                    m_q = stat_ref[sl, h:h + 1, :]
                    inv_l_q = stat_ref[sl, h_dim + h:h_dim + h + 1, :]
                    dq_sd, dk_sd, dv_sd, ds_kq, o_ds = _one_head_bwd_core_v2(
                        q_t[lo:hi].T, k_t[lo:hi].T, v_t[lo:hi].T,
                        do_h_sd, (b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))), km_kq, m_q, inv_l_q,
                        sc, q_scale, o_dq_mode=o_dq_mode, return_o_ds=True,
                    )
                    dg_h = jnp.where(
                        has_v,
                        d_og_h * o_ds.astype(jnp.bfloat16).astype(jnp.float32) * sig_h * (1.0 - sig_h),
                        0.0,
                    )
                    dq_list.append(dq_sd.T.astype(jnp.bfloat16))
                    dk_list.append(dk_sd.T.astype(jnp.bfloat16))
                    dv_list.append(dv_sd.T.astype(jnp.bfloat16))
                    dg_list.append(dg_h.astype(jnp.bfloat16))
                    db_acc_t_ref[h] = db_acc_t_ref[h] + ds_kq

                dqkvg = jnp.concatenate(
                    [
                        jnp.concatenate(dq_list, axis=0).T,
                        jnp.concatenate(dk_list, axis=0).T,
                        jnp.concatenate(dv_list, axis=0).T,
                        jnp.concatenate(dg_list, axis=0).T,
                    ],
                    axis=1,
                )
                dx_ref[sl] = jnp.dot(dqkvg, w_qkvg_mat.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

            @pl.when(bi == (nb - 1))
            def _flush():
                for h_i in range(h_dim):
                    db_ref[h_i] = db_acc_t_ref[h_i].T.astype(bias_dtype)

        return pl.pallas_call(
            kernel_bwd,
            out_shape=(
                jax.ShapeDtypeStruct((s_dim, s_dim, c_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((h_dim, s_dim, s_dim), bias_dtype),
            ),
            grid=(nb,),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            ],
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            ),
            name=f"tc2_tpu_tri_fused_v2_bwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
        )(*dyn_args)

    # Head-outer Rev 2 supports exact 128-aligned W_qkvg_h [H, C, 4*D] and W_o_h [H, D, C].
    use_h_outer = (proj_mode == "h_outer") and ((4 * d_dim) % 128 == 0)

    def _fwd_call_h_outer(x_ln, tb, sm_f32, w_qkvg_h, w_o_h, b_g_2d, b_o_2d, x_res, ds_packed, *, need_lse: bool):
        bb = bb_fwd
        nb = nb_fwd
        if mc_fwd > 1:
            mc = mc_fwd
            nb_c = nb // mc
            s_c = s_dim // mc
            use_cache = bool(fwd_b_cache and not b_precompute and nb_c > 1)
            b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
            dim_sem = ("parallel", "arbitrary") if use_cache else ("parallel", "parallel")
            sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim).reshape(
                (mc, nb_c, 1 if bb == 1 else bb, s_dim)
            )
            in_specs = [
                pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((1, 1, 1 if bb == 1 else bb, s_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((h_dim, c_dim, 4 * d_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((h_dim, d_dim, c_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((8, hd_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((8, c_dim), lambda ci, bi: (0, 0)),
            ]
            dyn_args = [
                x_ln.reshape((mc, s_c, s_dim, c_dim)),
                b_arg,
                sm_arg,
                w_qkvg_h,
                w_o_h,
                b_g_2d,
                b_o_2d,
            ]
            if use_xres:
                in_specs.append(pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)))
                dyn_args.append(x_res.reshape((mc, s_c, s_dim, c_dim)))
            if use_ds:
                in_specs.append(_drop_scale_block_spec_mc(drop_scale_kind, bb, s_dim, c_dim))
                dyn_args.append(_pack_drop_scale_mc(ds_packed, drop_scale_kind, mc, nb, bb, s_dim, c_dim))

            y_spec = pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0))
            y_sds = jax.ShapeDtypeStruct((mc, s_c, s_dim, c_dim), out_dtype)
            scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)] if use_cache else []
            cp = pltpu.CompilerParams(
                dimension_semantics=dim_sem,
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            )
            n_extra_in = int(use_xres) + int(use_ds)

            def _body_ho_mc(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, out_refs, tail):
                opt_in = tail[:n_extra_in]
                sc_refs = tail[n_extra_in:]
                x_res_ref = opt_in[0] if use_xres else None
                ds_ref = opt_in[int(use_xres)] if use_ds else None
                y_ref = out_refs[0]
                stat_ref = out_refs[1] if need_lse else None
                bi_local = pl.program_id(1)
                b_log2_t_ref = sc_refs[0] if use_cache else None
                if use_cache:
                    @pl.when(bi_local == 0)
                    def _init_b():
                        for h_i in range(h_dim):
                            b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
                x_all = x_ref[0].reshape((bb * s_dim, c_dim))
                b_g_t = bg_ref[...].T.astype(jnp.float32)  # [H*D, 8]
                b_o_row = bo_ref[0:1, :].astype(jnp.float32)
                delta_acc = jnp.broadcast_to(b_o_row, (bb * s_dim, c_dim))
                masks = []
                for sl in range(bb):
                    mv = m_ref[0, 0] if bb == 1 else m_ref[0, 0, sl:sl + 1, :]
                    masks.append(((mv > 0.5).T, jnp.sum(mv) > 0.5))
                m_grid = [[None] * h_dim for _ in range(bb)]
                r_grid = [[None] * h_dim for _ in range(bb)]
                for h in range(h_dim):
                    bv_t = b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))
                    qkvg_h = jnp.dot(x_all, wqkvgh_ref[h], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                    qkvg_h_b = qkvg_h.reshape((bb, s_dim, 4 * d_dim))
                    b_g_col = b_g_t[h * d_dim:(h + 1) * d_dim, 0:1]
                    og_slices = []
                    for sl in range(bb):
                        k_valid_k1, has_v = masks[sl]
                        qt = qkvg_h_b[sl].T
                        q_ds = qt[0:d_dim]
                        k_ds = qt[d_dim:2 * d_dim]
                        v_ds = qt[2 * d_dim:3 * d_dim]
                        g_ds = qt[3 * d_dim:4 * d_dim]
                        res = _one_head_fwd_core_v2_ds(
                            q_ds, k_ds, v_ds, bv_t, k_valid_k1, has_v, q_scale, need_lse=need_lse
                        )
                        if need_lse:
                            o_ds, m_q, inv_l_q = res
                            m_grid[sl][h] = m_q
                            r_grid[sl][h] = inv_l_q
                        else:
                            o_ds = res
                        if use_bg:
                            sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32) + b_g_col)
                        else:
                            sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32))
                        og_slices.append((o_ds.astype(jnp.float32) * sig_h).astype(jnp.bfloat16).T)
                    og_h_all = og_slices[0] if bb == 1 else jnp.concatenate(og_slices, axis=0)
                    delta_acc = delta_acc + jnp.dot(og_h_all, woh_ref[h], preferred_element_type=jnp.float32)
                delta_b = delta_acc.reshape((bb, s_dim, c_dim))
                for sl in range(bb):
                    d_sl = delta_b[sl]
                    if use_xres:
                        d_sl = _round_pair_delta(d_sl, out_dtype)
                    if use_ds:
                        d_sl = d_sl * _slice_drop_scale_row_mc(ds_ref, drop_scale_kind, sl).astype(jnp.float32)
                    if use_xres:
                        y_ref[0, sl] = (x_res_ref[0, sl].astype(jnp.float32) + d_sl).astype(out_dtype)
                    else:
                        y_ref[0, sl] = d_sl.astype(out_dtype)
                    if need_lse:
                        stat_ref[0, sl] = jnp.concatenate(m_grid[sl] + r_grid[sl], axis=0)

            if need_lse:
                def kernel_lse_ho_mc(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, *rest):
                    opt_in = rest[:n_extra_in]
                    y_ref, stat_ref = rest[n_extra_in:n_extra_in + 2]
                    sc_refs = rest[n_extra_in + 2:]
                    _body_ho_mc(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, (y_ref, stat_ref), opt_in + sc_refs)

                y_mc, stat_mc = pl.pallas_call(
                    kernel_lse_ho_mc,
                    out_shape=(y_sds, jax.ShapeDtypeStruct((mc, s_c, 2 * h_dim, s_dim), jnp.float32)),
                    grid=(mc, nb_c),
                    in_specs=in_specs,
                    out_specs=[y_spec, pl.BlockSpec((1, bb, 2 * h_dim, s_dim), lambda ci, bi: (ci, bi, 0, 0))],
                    scratch_shapes=scratch,
                    compiler_params=cp,
                    name=f"tc2_tpu_tri_fused_v2_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
                )(*dyn_args)
                return y_mc.reshape((s_dim, s_dim, c_dim)), stat_mc.reshape((s_dim, 2 * h_dim, s_dim))

            def kernel_fwd_ho_mc(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, *rest):
                opt_in = rest[:n_extra_in]
                y_ref = rest[n_extra_in]
                sc_refs = rest[n_extra_in + 1:]
                _body_ho_mc(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, (y_ref,), opt_in + sc_refs)

            y_mc = pl.pallas_call(
                kernel_fwd_ho_mc,
                out_shape=y_sds,
                grid=(mc, nb_c),
                in_specs=in_specs,
                out_specs=y_spec,
                scratch_shapes=scratch,
                compiler_params=cp,
                name=f"tc2_tpu_tri_fused_v2_fwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
            )(*dyn_args)
            return y_mc.reshape((s_dim, s_dim, c_dim))

        use_cache = bool(fwd_b_cache and not b_precompute and nb > 1)
        b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
        dim_sem = ("arbitrary",) if use_cache else ("parallel",)
        sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim)

        in_specs = [
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((1, 1 if bb == 1 else bb, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, c_dim, 4 * d_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((h_dim, d_dim, c_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((8, hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((8, c_dim), lambda bi: (0, 0)),
        ]
        dyn_args = [x_ln, b_arg, sm_arg, w_qkvg_h, w_o_h, b_g_2d, b_o_2d]
        if use_xres:
            in_specs.append(pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)))
            dyn_args.append(x_res)
        if use_ds:
            in_specs.append(_drop_scale_block_spec(drop_scale_kind, bb, s_dim, c_dim))
            dyn_args.append(ds_packed)

        y_spec = pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0))
        y_sds = jax.ShapeDtypeStruct((s_dim, s_dim, c_dim), out_dtype)
        scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)] if use_cache else []
        cp = pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )
        n_extra_in = int(use_xres) + int(use_ds)

        def _body_ho(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, out_refs, tail):
            opt_in = tail[:n_extra_in]
            sc_refs = tail[n_extra_in:]
            x_res_ref = opt_in[0] if use_xres else None
            ds_ref = opt_in[int(use_xres)] if use_ds else None
            y_ref = out_refs[0]
            stat_ref = out_refs[1] if need_lse else None
            bi = pl.program_id(0)
            b_log2_t_ref = sc_refs[0] if use_cache else None
            if use_cache:
                @pl.when(bi == 0)
                def _init_b():
                    for h_i in range(h_dim):
                        b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
            x_all = x_ref[...].reshape((bb * s_dim, c_dim))
            b_g_t = bg_ref[...].T.astype(jnp.float32)  # [H*D, 8]
            b_o_row = bo_ref[0:1, :].astype(jnp.float32)
            delta_acc = jnp.broadcast_to(b_o_row, (bb * s_dim, c_dim))
            masks = []
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                masks.append(((mv > 0.5).T, jnp.sum(mv) > 0.5))
            m_grid = [[None] * h_dim for _ in range(bb)]
            r_grid = [[None] * h_dim for _ in range(bb)]
            for h in range(h_dim):
                bv_t = b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))
                qkvg_h = jnp.dot(x_all, wqkvgh_ref[h], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                qkvg_h_b = qkvg_h.reshape((bb, s_dim, 4 * d_dim))
                b_g_col = b_g_t[h * d_dim:(h + 1) * d_dim, 0:1]
                og_slices = []
                for sl in range(bb):
                    k_valid_k1, has_v = masks[sl]
                    qt = qkvg_h_b[sl].T  # [4*D, S] (1 transpose per (h, sl))
                    q_ds = qt[0:d_dim]
                    k_ds = qt[d_dim:2 * d_dim]
                    v_ds = qt[2 * d_dim:3 * d_dim]
                    g_ds = qt[3 * d_dim:4 * d_dim]
                    res = _one_head_fwd_core_v2_ds(
                        q_ds, k_ds, v_ds, bv_t, k_valid_k1, has_v, q_scale, need_lse=need_lse
                    )
                    if need_lse:
                        o_ds, m_q, inv_l_q = res
                        m_grid[sl][h] = m_q
                        r_grid[sl][h] = inv_l_q
                    else:
                        o_ds = res
                    if use_bg:
                        sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32) + b_g_col)
                    else:
                        sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32))
                    og_slices.append((o_ds.astype(jnp.float32) * sig_h).astype(jnp.bfloat16).T)
                og_h_all = og_slices[0] if bb == 1 else jnp.concatenate(og_slices, axis=0)
                delta_acc = delta_acc + jnp.dot(og_h_all, woh_ref[h], preferred_element_type=jnp.float32)
            delta_b = delta_acc.reshape((bb, s_dim, c_dim))
            for sl in range(bb):
                d_sl = delta_b[sl]
                if use_xres:
                    d_sl = _round_pair_delta(d_sl, out_dtype)
                if use_ds:
                    d_sl = d_sl * _slice_drop_scale_row(ds_ref, drop_scale_kind, sl, s_dim, c_dim).astype(jnp.float32)
                if use_xres:
                    y_ref[sl] = (x_res_ref[sl].astype(jnp.float32) + d_sl).astype(out_dtype)
                else:
                    y_ref[sl] = d_sl.astype(out_dtype)
                if need_lse:
                    stat_ref[sl] = jnp.concatenate(m_grid[sl] + r_grid[sl], axis=0)

        if need_lse:
            def kernel_lse_ho(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, *rest):
                opt_in = rest[:n_extra_in]
                y_ref, stat_ref = rest[n_extra_in:n_extra_in + 2]
                sc_refs = rest[n_extra_in + 2:]
                _body_ho(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, (y_ref, stat_ref), opt_in + sc_refs)

            return pl.pallas_call(
                kernel_lse_ho,
                out_shape=(y_sds, jax.ShapeDtypeStruct((s_dim, 2 * h_dim, s_dim), jnp.float32)),
                grid=(nb,),
                in_specs=in_specs,
                out_specs=[y_spec, pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0))],
                scratch_shapes=scratch,
                compiler_params=cp,
                name=f"tc2_tpu_tri_fused_v2_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
            )(*dyn_args)

        def kernel_fwd_ho(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, *rest):
            opt_in = rest[:n_extra_in]
            y_ref = rest[n_extra_in]
            sc_refs = rest[n_extra_in + 1:]
            _body_ho(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, bo_ref, (y_ref,), opt_in + sc_refs)

        return pl.pallas_call(
            kernel_fwd_ho,
            out_shape=y_sds,
            grid=(nb,),
            in_specs=in_specs,
            out_specs=y_spec,
            scratch_shapes=scratch,
            compiler_params=cp,
            name=f"tc2_tpu_tri_fused_v2_fwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
        )(*dyn_args)

    def _bwd_call_h_outer(x_ln, tb, sm_f32, w_qkvg_h, w_o_h, b_g_2d, ds_packed, stat, dy):
        bb = bb_bwd
        nb = nb_bwd
        if mc_bwd > 1:
            mc = mc_bwd
            nb_c = nb // mc
            s_c = s_dim // mc
            use_cache = bool(bwd_b_cache and not b_precompute and nb_c > 1)
            b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
            sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim).reshape(
                (mc, nb_c, 1 if bb == 1 else bb, s_dim)
            )
            in_specs = [
                pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((1, 1, 1 if bb == 1 else bb, s_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((h_dim, c_dim, 4 * d_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((h_dim, d_dim, c_dim), lambda ci, bi: (0, 0, 0)),
                pl.BlockSpec((8, hd_dim), lambda ci, bi: (0, 0)),
                pl.BlockSpec((1, bb, 2 * h_dim, s_dim), lambda ci, bi: (ci, bi, 0, 0)),
                pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
            ]
            dyn_args = [
                x_ln.reshape((mc, s_c, s_dim, c_dim)),
                b_arg,
                sm_arg,
                w_qkvg_h,
                w_o_h,
                b_g_2d,
                stat.reshape((mc, s_c, 2 * h_dim, s_dim)),
                dy.reshape((mc, s_c, s_dim, c_dim)),
            ]
            if use_ds:
                in_specs.append(_drop_scale_block_spec_mc(drop_scale_kind, bb, s_dim, c_dim))
                dyn_args.append(_pack_drop_scale_mc(ds_packed, drop_scale_kind, mc, nb, bb, s_dim, c_dim))

            n_extra_in = int(use_ds)
            scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)]
            if use_cache:
                scratch.append(pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32))

            def kernel_bwd_ho_mc(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, stat_ref, dy_ref, *rest):
                opt_in = rest[:n_extra_in]
                dx_ref, db_ref = rest[n_extra_in:n_extra_in + 2]
                sc_refs = rest[n_extra_in + 2:]
                ds_ref = opt_in[0] if use_ds else None
                db_acc_t_ref = sc_refs[0]
                b_log2_t_ref = sc_refs[1] if use_cache else None
                bi_local = pl.program_id(1)

                @pl.when(bi_local == 0)
                def _init():
                    db_acc_t_ref[...] = jnp.zeros((h_dim, s_dim, s_dim), dtype=jnp.float32)
                    if use_cache:
                        for h_i in range(h_dim):
                            b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])

                x_all = x_ref[0].reshape((bb * s_dim, c_dim))
                b_g_t = bg_ref[...].T.astype(jnp.float32)
                if use_ds:
                    dy_slices = [
                        (dy_ref[0, sl].astype(jnp.float32) * _slice_drop_scale_row_mc(ds_ref, drop_scale_kind, sl).astype(jnp.float32)).astype(jnp.bfloat16)
                        for sl in range(bb)
                    ]
                    dy_delta_all = dy_slices[0] if bb == 1 else jnp.concatenate(dy_slices, axis=0)
                else:
                    dy_delta_all = dy_ref[0].reshape((bb * s_dim, c_dim))

                masks = []
                for sl in range(bb):
                    mv = m_ref[0, 0] if bb == 1 else m_ref[0, 0, sl:sl + 1, :]
                    masks.append(((mv > 0.5).T, jnp.sum(mv) > 0.5))

                dx_acc = jnp.zeros((bb * s_dim, c_dim), dtype=jnp.float32)
                for h in range(h_dim):
                    bv_t = b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))
                    db_acc = db_acc_t_ref[h]
                    w_qkvg_h_mat = wqkvgh_ref[h]
                    qkvg_h_b = jnp.dot(x_all, w_qkvg_h_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape((bb, s_dim, 4 * d_dim))
                    d_og_h_b = jnp.dot(dy_delta_all, woh_ref[h].T, preferred_element_type=jnp.float32).reshape((bb, s_dim, d_dim))
                    b_g_col = b_g_t[h * d_dim:(h + 1) * d_dim, 0:1]
                    dqkvg_slices = []
                    for sl in range(bb):
                        k_valid_k1, has_v = masks[sl]
                        qt = qkvg_h_b[sl].T
                        q_ds = qt[0:d_dim]
                        k_ds = qt[d_dim:2 * d_dim]
                        v_ds = qt[2 * d_dim:3 * d_dim]
                        g_ds = qt[3 * d_dim:4 * d_dim]
                        if use_bg:
                            sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32) + b_g_col)
                        else:
                            sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32))
                        d_og_h = jnp.where(has_v, d_og_h_b[sl].T, 0.0)
                        do_h_ds = d_og_h * sig_h
                        m_q = stat_ref[0, sl, h:h + 1, :]
                        inv_l_q = stat_ref[0, sl, h_dim + h:h_dim + h + 1, :]
                        dq_ds, dk_ds, dv_ds, ds_kq, o_ds = _one_head_bwd_core_v2_ds(
                            q_ds, k_ds, v_ds, do_h_ds, bv_t, k_valid_k1, m_q, inv_l_q,
                            sc, q_scale, return_o_ds=True,
                        )
                        dg_ds = jnp.where(
                            has_v,
                            d_og_h * o_ds.astype(jnp.bfloat16).astype(jnp.float32) * sig_h * (1.0 - sig_h),
                            0.0,
                        )
                        db_acc = db_acc + ds_kq
                        dqkvg_slices.append(jnp.concatenate([dq_ds, dk_ds, dv_ds, dg_ds], axis=0).T.astype(jnp.bfloat16))
                    db_acc_t_ref[h] = db_acc
                    dqkvg_h_all = dqkvg_slices[0] if bb == 1 else jnp.concatenate(dqkvg_slices, axis=0)
                    dx_acc = dx_acc + jnp.dot(dqkvg_h_all, w_qkvg_h_mat.T, preferred_element_type=jnp.float32)

                dx_ref[0] = dx_acc.reshape((bb, s_dim, c_dim)).astype(jnp.bfloat16)

                @pl.when(bi_local == (nb_c - 1))
                def _flush():
                    for h_i in range(h_dim):
                        db_ref[0, h_i] = db_acc_t_ref[h_i].T.astype(db_partial_dtype)

            dx_mc, db_partial = pl.pallas_call(
                kernel_bwd_ho_mc,
                out_shape=(
                    jax.ShapeDtypeStruct((mc, s_c, s_dim, c_dim), jnp.bfloat16),
                    jax.ShapeDtypeStruct((mc, h_dim, s_dim, s_dim), db_partial_dtype),
                ),
                grid=(mc, nb_c),
                in_specs=in_specs,
                out_specs=[
                    pl.BlockSpec((1, bb, s_dim, c_dim), lambda ci, bi: (ci, bi, 0, 0)),
                    pl.BlockSpec((1, h_dim, s_dim, s_dim), lambda ci, bi: (ci, 0, 0, 0)),
                ],
                scratch_shapes=scratch,
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "arbitrary"),
                    vmem_limit_bytes=vlim,
                    disable_bounds_checks=True,
                ),
                name=f"tc2_tpu_tri_fused_v2_bwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
            )(*dyn_args)
            return (
                dx_mc.reshape((s_dim, s_dim, c_dim)),
                jnp.sum(db_partial.astype(jnp.float32), axis=0).astype(bias_dtype),
            )

        use_cache = bool(bwd_b_cache and not b_precompute and nb > 1)
        b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
        sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim)

        in_specs = [
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((1, 1 if bb == 1 else bb, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, c_dim, 4 * d_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((h_dim, d_dim, c_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((8, hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
        ]
        dyn_args = [x_ln, b_arg, sm_arg, w_qkvg_h, w_o_h, b_g_2d, stat, dy]
        if use_ds:
            in_specs.append(_drop_scale_block_spec(drop_scale_kind, bb, s_dim, c_dim))
            dyn_args.append(ds_packed)

        n_extra_in = int(use_ds)
        scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)]
        if use_cache:
            scratch.append(pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32))

        def kernel_bwd_ho(x_ref, b_ref, m_ref, wqkvgh_ref, woh_ref, bg_ref, stat_ref, dy_ref, *rest):
            opt_in = rest[:n_extra_in]
            dx_ref, db_ref = rest[n_extra_in:n_extra_in + 2]
            sc_refs = rest[n_extra_in + 2:]
            ds_ref = opt_in[0] if use_ds else None
            db_acc_t_ref = sc_refs[0]
            b_log2_t_ref = sc_refs[1] if use_cache else None
            bi = pl.program_id(0)

            @pl.when(bi == 0)
            def _init():
                db_acc_t_ref[...] = jnp.zeros((h_dim, s_dim, s_dim), dtype=jnp.float32)
                if use_cache:
                    for h_i in range(h_dim):
                        b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])

            x_all = x_ref[...].reshape((bb * s_dim, c_dim))
            b_g_t = bg_ref[...].T.astype(jnp.float32)
            if use_ds:
                dy_slices = [
                    (dy_ref[sl].astype(jnp.float32) * _slice_drop_scale_row(ds_ref, drop_scale_kind, sl, s_dim, c_dim).astype(jnp.float32)).astype(jnp.bfloat16)
                    for sl in range(bb)
                ]
                dy_delta_all = dy_slices[0] if bb == 1 else jnp.concatenate(dy_slices, axis=0)
            else:
                dy_delta_all = dy_ref[...].reshape((bb * s_dim, c_dim))

            masks = []
            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                masks.append(((mv > 0.5).T, jnp.sum(mv) > 0.5))

            dx_acc = jnp.zeros((bb * s_dim, c_dim), dtype=jnp.float32)
            for h in range(h_dim):
                # Single head load of b_log2_t and single R+W of db_acc per bb rows (zero b_cached_list spill!).
                bv_t = b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))
                db_acc = db_acc_t_ref[h]
                w_qkvg_h_mat = wqkvgh_ref[h]
                qkvg_h_b = jnp.dot(x_all, w_qkvg_h_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape((bb, s_dim, 4 * d_dim))
                d_og_h_b = jnp.dot(dy_delta_all, woh_ref[h].T, preferred_element_type=jnp.float32).reshape((bb, s_dim, d_dim))
                b_g_col = b_g_t[h * d_dim:(h + 1) * d_dim, 0:1]
                dqkvg_slices = []
                for sl in range(bb):
                    k_valid_k1, has_v = masks[sl]
                    qt = qkvg_h_b[sl].T
                    q_ds = qt[0:d_dim]
                    k_ds = qt[d_dim:2 * d_dim]
                    v_ds = qt[2 * d_dim:3 * d_dim]
                    g_ds = qt[3 * d_dim:4 * d_dim]
                    if use_bg:
                        sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32) + b_g_col)
                    else:
                        sig_h = jax.nn.sigmoid(g_ds.astype(jnp.float32))
                    d_og_h = jnp.where(has_v, d_og_h_b[sl].T, 0.0)
                    do_h_ds = d_og_h * sig_h
                    m_q = stat_ref[sl, h:h + 1, :]
                    inv_l_q = stat_ref[sl, h_dim + h:h_dim + h + 1, :]
                    dq_ds, dk_ds, dv_ds, ds_kq, o_ds = _one_head_bwd_core_v2_ds(
                        q_ds, k_ds, v_ds, do_h_ds, bv_t, k_valid_k1, m_q, inv_l_q,
                        sc, q_scale, return_o_ds=True,
                    )
                    dg_ds = jnp.where(
                        has_v,
                        d_og_h * o_ds.astype(jnp.bfloat16).astype(jnp.float32) * sig_h * (1.0 - sig_h),
                        0.0,
                    )
                    db_acc = db_acc + ds_kq
                    dqkvg_slices.append(jnp.concatenate([dq_ds, dk_ds, dv_ds, dg_ds], axis=0).T.astype(jnp.bfloat16))
                db_acc_t_ref[h] = db_acc
                dqkvg_h_all = dqkvg_slices[0] if bb == 1 else jnp.concatenate(dqkvg_slices, axis=0)
                dx_acc = dx_acc + jnp.dot(dqkvg_h_all, w_qkvg_h_mat.T, preferred_element_type=jnp.float32)

            dx_ref[...] = dx_acc.reshape((bb, s_dim, c_dim)).astype(jnp.bfloat16)

            @pl.when(bi == (nb - 1))
            def _flush():
                for h_i in range(h_dim):
                    db_ref[h_i] = db_acc_t_ref[h_i].T.astype(bias_dtype)

        return pl.pallas_call(
            kernel_bwd_ho,
            out_shape=(
                jax.ShapeDtypeStruct((s_dim, s_dim, c_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((h_dim, s_dim, s_dim), bias_dtype),
            ),
            grid=(nb,),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            ],
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            ),
            name=f"tc2_tpu_tri_fused_v2_bwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
        )(*dyn_args)

    def _pack_params_h_outer(w_q, w_k, w_v, w_g, w_o, b_o, b_g):
        # [H, C, 4*D] 128-aligned per head!
        wq_h = jnp.transpose(w_q, (1, 0, 2))
        wk_h = jnp.transpose(w_k, (1, 0, 2))
        wv_h = jnp.transpose(w_v, (1, 0, 2))
        wg_h = jnp.transpose(w_g, (1, 0, 2))
        w_qkvg_h = jnp.concatenate([wq_h, wk_h, wv_h, wg_h], axis=2).astype(jnp.bfloat16)
        w_o_h = w_o.astype(jnp.bfloat16)
        b_g_2d = jnp.broadcast_to(b_g.reshape((1, hd_dim)).astype(jnp.bfloat16), (8, hd_dim))
        b_o_2d = jnp.broadcast_to(b_o.reshape((1, c_dim)).astype(jnp.bfloat16), (8, c_dim))
        return w_qkvg_h, w_o_h, b_g_2d, b_o_2d

    def _pack_params(w_q, w_k, w_v, w_g, w_o, b_o, b_g):
        w_qkvg = jnp.concatenate(
            [
                w_q.reshape((c_dim, hd_dim)),
                w_k.reshape((c_dim, hd_dim)),
                w_v.reshape((c_dim, hd_dim)),
                w_g.reshape((c_dim, hd_dim)),
            ],
            axis=1,
        ).astype(jnp.bfloat16)
        w_o_2d = w_o.reshape((hd_dim, c_dim)).astype(jnp.bfloat16)
        b_g_2d = jnp.broadcast_to(b_g.reshape((1, hd_dim)).astype(jnp.bfloat16), (8, hd_dim))
        b_o_2d = jnp.broadcast_to(b_o.reshape((1, c_dim)).astype(jnp.bfloat16), (8, c_dim))
        return w_qkvg, w_o_2d, b_g_2d, b_o_2d

    def _pure_param_grads(x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, dy):
        # Pure-JAX VJP helper: 100% DCE'd by JAX/XLA whenever only activation grads are requested.
        def _ref_fn(wq_, wk_, wv_, wg_, wo_, bo_, bg_, ds_):
            return reference_triattn_fused_v2(
                x_ln, tb, sm_f32, wq_, wk_, wv_, wg_, wo_, bo_,
                b_g=bg_ if use_bg else None,
                x_res=x_res if use_xres else None,
                drop_scale=ds_ if use_ds else None,
                residual_add=use_xres,
                scale=sc,
            )

        _, vj = jax.vjp(_ref_fn, w_q, w_k, w_v, w_g, w_o, b_o, b_g, drop_scale)
        return vj(dy.astype(out_dtype))

    def _xla_full_fn(x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale):
        if s_dim > 256:
            return _chunked_triattn_fused_v2_fallback(
                x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o,
                b_g=b_g if use_bg else None,
                x_res=x_res if use_xres else None,
                drop_scale=drop_scale if use_ds else None,
                residual_add=use_xres,
                scale=sc,
            )
        return reference_triattn_fused_v2(
            x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o,
            b_g=b_g if use_bg else None,
            x_res=x_res if use_xres else None,
            drop_scale=drop_scale if use_ds else None,
            residual_add=use_xres,
            scale=sc,
        )

    eff_fp_min_n = int(full_param_min_n)

    def _is_sym_zero(val) -> bool:
        return isinstance(val, jax.custom_derivatives.SymbolicZero)

    def _sym_zero_for(arr):
        if arr.dtype == jnp.bool_:
            return jnp.zeros(arr.shape, dtype=jax.dtypes.float0)
        return jax.custom_derivatives.SymbolicZero(jax.core.ShapedArray(arr.shape, arr.dtype))

    @jax.custom_vjp
    def _op(x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale):
        ds_p = _pack_drop_scale(drop_scale, drop_scale_kind, bb_fwd, s_dim, c_dim) if use_ds else drop_scale
        if use_h_outer:
            w_qkvg_h, w_o_h, b_g_2d, b_o_2d = _pack_params_h_outer(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
            return _fwd_call_h_outer(x_ln, tb, sm_f32, w_qkvg_h, w_o_h, b_g_2d, b_o_2d, x_res, ds_p, need_lse=False)
        w_qkvg, w_o_2d, b_g_2d, b_o_2d = _pack_params(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
        return _fwd_call(x_ln, tb, sm_f32, w_qkvg, w_o_2d, b_g_2d, b_o_2d, x_res, ds_p, need_lse=False)

    def _fwd(
        x_ln_p, tb_p, sm_f32_p, w_q_p, w_k_p, w_v_p, w_g_p, w_o_p, b_o_p, b_g_p, x_res_p, drop_scale_p
    ):
        x_ln, tb, sm_f32 = x_ln_p.value, tb_p.value, sm_f32_p.value
        w_q, w_k, w_v, w_g = w_q_p.value, w_k_p.value, w_v_p.value, w_g_p.value
        w_o, b_o, b_g = w_o_p.value, b_o_p.value, b_g_p.value
        x_res, drop_scale = x_res_p.value, drop_scale_p.value
        pert = (
            x_ln_p.perturbed, tb_p.perturbed, sm_f32_p.perturbed,
            w_q_p.perturbed, w_k_p.perturbed, w_v_p.perturbed, w_g_p.perturbed,
            w_o_p.perturbed, b_o_p.perturbed, b_g_p.perturbed,
            x_res_p.perturbed, drop_scale_p.perturbed,
        )
        _, _, _, pwq, pwk, pwv, pwg, pwo, pbo, pbg, _, pds = pert
        need_param_grads = (
            pwq or pwk or pwv or pwg or pwo or pbo or (use_bg and pbg) or (use_ds and pds)
        )
        # When full-param dW is active below the v6e crossover (L < 384), route fwd+bwd
        # to a single-pass XLA VJP to avoid paying Pallas fwd/bwd + duplicate ref VJP.
        # Frozen-weight design (argnums=0) and inference always remain on Pallas Mosaic.
        if need_param_grads and s_dim < eff_fp_min_n:
            def _xla_diff_fn(xl_, tb_, wq_, wk_, wv_, wg_, wo_, bo_, bg_, xr_, ds_):
                return _xla_full_fn(xl_, tb_, sm_f32, wq_, wk_, wv_, wg_, wo_, bo_, bg_, xr_, ds_)

            y, xla_vjp_fn = jax.vjp(
                _xla_diff_fn, x_ln, tb, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale
            )
            y_s = checkpoint_name(y, "tpu_triattn_out")
            return y_s, (x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, None, pert, xla_vjp_fn, True)
        ds_p = _pack_drop_scale(drop_scale, drop_scale_kind, bb_fwd, s_dim, c_dim) if use_ds else drop_scale
        if use_h_outer:
            w_qkvg_h, w_o_h, b_g_2d, b_o_2d = _pack_params_h_outer(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
            y, stat = _fwd_call_h_outer(x_ln, tb, sm_f32, w_qkvg_h, w_o_h, b_g_2d, b_o_2d, x_res, ds_p, need_lse=True)
        else:
            w_qkvg, w_o_2d, b_g_2d, b_o_2d = _pack_params(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
            y, stat = _fwd_call(x_ln, tb, sm_f32, w_qkvg, w_o_2d, b_g_2d, b_o_2d, x_res, ds_p, need_lse=True)
        # Tag BOTH y and stat (plus fwdlse pallas_call matched in _tpu_remat.py)
        # so remat policies keep zero fwdlse replay even with nonlinear downstream ops.
        y_s = checkpoint_name(y, "tpu_triattn_out")
        stat_s = checkpoint_name(stat, "tpu_triattn_stat")
        return y_s, (x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, stat_s, pert, None, False)

    def _bwd(res, dy):
        x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, stat, pert, xla_vjp_fn, use_xla_route = res
        px, ptb, psm, pwq, pwk, pwv, pwg, pwo, pbo, pbg, pxr, pds = pert
        if _is_sym_zero(dy):
            return (
                _sym_zero_for(x_ln) if px else None,
                _sym_zero_for(tb) if ptb else None,
                _sym_zero_for(sm_f32) if psm else None,
                _sym_zero_for(w_q) if pwq else None,
                _sym_zero_for(w_k) if pwk else None,
                _sym_zero_for(w_v) if pwv else None,
                _sym_zero_for(w_g) if pwg else None,
                _sym_zero_for(w_o) if pwo else None,
                _sym_zero_for(b_o) if pbo else None,
                _sym_zero_for(b_g) if (use_bg and pbg) else None,
                _sym_zero_for(x_res) if (use_xres and pxr) else None,
                _sym_zero_for(drop_scale) if (use_ds and pds) else None,
            )
        if use_xla_route and xla_vjp_fn is not None:
            dx_ln, db, dw_q, dw_k, dw_v, dw_g, dw_o, db_o, db_g, dx_res, d_ds = xla_vjp_fn(
                dy.astype(out_dtype)
            )
            return (
                dx_ln.astype(x_ln.dtype) if px else None,
                db.astype(tb.dtype) if ptb else None,
                _sym_zero_for(sm_f32) if psm else None,
                dw_q if pwq else None,
                dw_k if pwk else None,
                dw_v if pwv else None,
                dw_g if pwg else None,
                dw_o if pwo else None,
                db_o if pbo else None,
                db_g if (use_bg and pbg) else None,
                dx_res.astype(x_res.dtype) if (use_xres and pxr) else None,
                d_ds if (use_ds and pds) else None,
            )
        if px or ptb:
            ds_p = _pack_drop_scale(drop_scale, drop_scale_kind, bb_bwd, s_dim, c_dim) if use_ds else drop_scale
            # Preserve FP32 dy through dy * drop_scale before BF16 projection cast.
            dy_in = dy if (use_ds and dy.dtype == jnp.float32) else dy.astype(jnp.bfloat16)
            if use_h_outer:
                w_qkvg_h, w_o_h, b_g_2d, _ = _pack_params_h_outer(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
                dx_ln, db = _bwd_call_h_outer(
                    x_ln, tb, sm_f32, w_qkvg_h, w_o_h, b_g_2d, ds_p, stat, dy_in
                )
            else:
                w_qkvg, w_o_2d, b_g_2d, _ = _pack_params(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
                dx_ln, db = _bwd_call(
                    x_ln, tb, sm_f32, w_qkvg, w_o_2d, b_g_2d, ds_p, stat, dy_in
                )
            dx_ln_out = dx_ln.astype(x_ln.dtype) if px else None
            db_out = db.astype(tb.dtype) if ptb else None
        else:
            dx_ln_out = None
            db_out = None
        need_param_grads = (
            pwq or pwk or pwv or pwg or pwo or pbo or (use_bg and pbg) or (use_ds and pds)
        )
        if need_param_grads:
            dw_q, dw_k, dw_v, dw_g, dw_o, db_o, db_g, d_ds = _pure_param_grads(
                x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, dy
            )
            dw_q_out = dw_q if pwq else None
            dw_k_out = dw_k if pwk else None
            dw_v_out = dw_v if pwv else None
            dw_g_out = dw_g if pwg else None
            dw_o_out = dw_o if pwo else None
            db_o_out = db_o if pbo else None
            db_g_out = db_g if (use_bg and pbg) else None
            d_ds_out = d_ds if (use_ds and pds) else None
        else:
            dw_q_out = dw_k_out = dw_v_out = dw_g_out = None
            dw_o_out = db_o_out = db_g_out = d_ds_out = None
        dsm_out = _sym_zero_for(sm_f32) if psm else None
        dx_res = dy.astype(x_res.dtype) if (use_xres and pxr) else None
        return (
            dx_ln_out,
            db_out,
            dsm_out,
            dw_q_out,
            dw_k_out,
            dw_v_out,
            dw_g_out,
            dw_o_out,
            db_o_out,
            db_g_out,
            dx_res,
            d_ds_out,
        )

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    return _op


def pallas_triattn_fused_v2(
    x_ln: jax.Array,
    bias: jax.Array,
    seq_mask: jax.Array,
    w_q: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_g: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    *,
    b_g: jax.Array | None = None,
    x_res: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    residual_add: bool = False,
    scale: float | None = None,
    block_b: int | None = None,
    fwd_block_b: int | None = None,
    bwd_block_b: int | None = None,
    o_dq_mode: str = "auto",
    b_cache: bool | None = None,
    b_precompute: bool = False,
    proj_mode: str = "h_outer",
    vmem_limit_bytes: int | None = None,
    num_cores: int | None = None,
    full_param_min_n: int | None = None,
) -> jax.Array:
    """Streaming row-fused TPU Mosaic ``TriangleAttention`` (QKV+Gate + Core v2 + OutProj + optional Drop/Res).

    Eliminates intermediate HBM round-trips for ``Q, K, V, Gate, AttnOut, dQ, dK, dV, dGate, dAttnOut``
    and ``[B,N,H,D] <-> [B,H,D,N]`` layout transposes. Its ``custom_vjp`` backward executes only
    ``(dx_ln, db)`` in Pallas while computing parameter grads in pure JAX (100% DCE'd under ``argnums=0``),
    and tags both ``y`` (``"tpu_triattn_out"``) and ``stat`` (``"tpu_triattn_stat"``) for zero-replay remat.
    """
    if x_ln.ndim != 3 or x_ln.shape[0] != x_ln.shape[1]:
        raise ValueError(f"Expected square 3D x_ln [N, N, C], got {x_ln.shape}")
    s_dim, _, c_dim = (int(x) for x in x_ln.shape)
    h_dim = int(w_q.shape[1])
    d_dim = int(w_q.shape[2])
    if bias.shape != (h_dim, s_dim, s_dim):
        raise ValueError(f"Expected bias ({h_dim}, {s_dim}, {s_dim}), got {bias.shape}")
    if seq_mask.shape != (s_dim, s_dim):
        raise ValueError(f"Expected seq_mask ({s_dim}, {s_dim}), got {seq_mask.shape}")
    if w_q.shape != (c_dim, h_dim, d_dim) or w_k.shape != w_q.shape or w_v.shape != w_q.shape or w_g.shape != w_q.shape:
        raise ValueError(f"Expected w_q/k/v/g shape ({c_dim}, {h_dim}, {d_dim})")
    if w_o.shape != (h_dim, d_dim, c_dim) or b_o.shape != (c_dim,):
        raise ValueError(f"Expected w_o ({h_dim}, {d_dim}, {c_dim}), b_o ({c_dim},)")
    if b_g is not None and b_g.shape != (h_dim, d_dim):
        raise ValueError(f"Expected b_g ({h_dim}, {d_dim}), got {b_g.shape}")
    if residual_add and (x_res is None or x_res.shape != x_ln.shape):
        raise ValueError(f"residual_add=True requires x_res shape {x_ln.shape}")

    sc = float(d_dim) ** (-0.5) if scale is None else float(scale)
    ds_kind = _classify_drop_scale(drop_scale, s_dim, c_dim)
    ds_bytes = int(jnp.dtype(drop_scale.dtype).itemsize) if drop_scale is not None else 2
    xr_bytes = int(jnp.dtype(x_res.dtype).itemsize) if (residual_add and x_res is not None) else 2
    tb_dtype = jnp.dtype(bias.dtype)
    if tb_dtype not in (jnp.bfloat16, jnp.float32):
        bias = bias.astype(jnp.bfloat16)
        tb_dtype = jnp.dtype(jnp.bfloat16)
    out_dtype = x_res.dtype if (residual_add and x_res is not None) else x_ln.dtype

    if (c_dim, h_dim, d_dim) == (64, 4, 16) and _triattn_fused_v2_c64_enabled():
        return pallas_triattn_fused_v2_c64(
            x_ln, bias, seq_mask, w_q, w_k, w_v, w_g, w_o, b_o,
            b_g=b_g, x_res=x_res, drop_scale=drop_scale, residual_add=residual_add,
            scale=sc, block_b=block_b, fwd_block_b=fwd_block_b, bwd_block_b=bwd_block_b,
            b_cache=b_cache, b_precompute=b_precompute, vmem_limit_bytes=vmem_limit_bytes,
        )

    plan = select_triattn_fused_v2_plan(
        s_dim, c_dim, h_dim, d_dim,
        bias_bytes=int(tb_dtype.itemsize),
        residual_add=residual_add,
        drop_scale_kind=ds_kind,
        x_res_bytes=xr_bytes,
        drop_scale_bytes=ds_bytes,
        vmem_limit_bytes=vmem_limit_bytes,
        num_cores=num_cores,
        block_b=block_b,
        fwd_block_b=fwd_block_b,
        bwd_block_b=bwd_block_b,
        b_cache=b_cache,
        b_precompute=b_precompute,
        o_dq_mode=o_dq_mode,
    )
    if x_ln.dtype != jnp.bfloat16 or not _is_tpu() or not plan["eligible"]:
        # Never materialize cubic [N, H, N, N] logits when ineligible on TPU or at large N.
        if _is_tpu() or s_dim > 256:
            return _chunked_triattn_fused_v2_fallback(
                x_ln, bias, seq_mask, w_q, w_k, w_v, w_g, w_o, b_o,
                b_g=b_g, x_res=x_res, drop_scale=drop_scale, residual_add=residual_add, scale=sc,
            )
        return reference_triattn_fused_v2(
            x_ln, bias, seq_mask, w_q, w_k, w_v, w_g, w_o, b_o,
            b_g=b_g, x_res=x_res, drop_scale=drop_scale, residual_add=residual_add, scale=sc,
        )

    sm_f32 = seq_mask.astype(jnp.float32) if seq_mask.dtype == jnp.bool_ else (seq_mask > 0.5).astype(jnp.float32)
    b_g_arg = jnp.zeros((h_dim, d_dim), dtype=jnp.bfloat16) if b_g is None else b_g
    x_res_arg = jnp.zeros((1,), dtype=out_dtype) if not residual_add else x_res
    ds_arg = jnp.zeros((1,), dtype=jnp.float32) if drop_scale is None else drop_scale

    if full_param_min_n is None:
        from ariax_formers.tpu import _tpu_tuning

        _, hw_mxu, hw_chip = _get_tpu_hw()
        eff_full_param_min_n = _tpu_tuning.recommended_triattn_full_param_min_n(
            chip_version=hw_chip, mxu_column_size=hw_mxu
        )
    else:
        eff_full_param_min_n = int(full_param_min_n)

    op = _make_triattn_fused_v2_op(
        sc,
        int(plan["vmem_limit_bytes"]),
        tb_dtype,
        c_dim,
        h_dim,
        d_dim,
        s_dim,
        int(plan["fwd_block_b"]),
        int(plan["bwd_block_b"]),
        bool(plan["fwd_b_cache"]),
        bool(plan["bwd_b_cache"]),
        bool(plan["b_precompute"]),
        str(plan["o_dq_mode"]),
        b_g is not None,
        bool(residual_add),
        ds_kind,
        bool(residual_add),
        out_dtype,
        str(proj_mode),
        int(plan["num_cores"]),
        int(plan["bwd_db_partial_bytes"]),
        eff_full_param_min_n,
    )
    return op(x_ln, bias, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g_arg, x_res_arg, ds_arg)


def select_triattn_fused_v2_c64_plan(
    n: int,
    c: int = 64,
    h: int = 4,
    d: int = 16,
    *,
    bias_bytes: int = 2,
    residual_add: bool = False,
    drop_scale_kind: str = "none",
    x_res_bytes: int = 2,
    drop_scale_bytes: int = 2,
    vmem_bytes: int | None = None,
    vmem_limit_bytes: int | None = None,
    chip: str | None = None,
    block_b: int | None = None,
    fwd_block_b: int | None = None,
    bwd_block_b: int | None = None,
    b_cache: bool | None = None,
    b_precompute: bool = False,
) -> dict:
    """Explicit narrow-channel SKU-VMEM-checked plan strictly for ``(C=64, H=4, D=16)``."""
    n_i, c_i, h_i, d_i = int(n), int(c), int(h), int(d)
    hw_vmem, hw_mxu, hw_chip = _get_tpu_hw()
    eff_chip = hw_chip if chip is None else str(chip)
    eff_vmem = hw_vmem if vmem_bytes is None else int(vmem_bytes)
    hw_cap = _triattn_fused_v2_vmem_limit_bytes(eff_vmem, eff_chip)
    if vmem_limit_bytes is not None:
        vlim = min(int(vmem_limit_bytes), hw_cap)
    else:
        vlim = hw_cap

    if n_i < 8 or (c_i, h_i, d_i) != (64, 4, 16):
        return {
            "eligible": False,
            "reason": f"narrow_c64_gate(n={n_i}, c={c_i}, h={h_i}, d={d_i})",
            "vmem_limit_bytes": vlim,
        }

    auto_bb = (4 if n_i <= 640 else 2) if int(hw_mxu) >= 256 else (4 if n_i <= 512 else 2)
    req_fwd = fwd_block_b if fwd_block_b is not None else (block_b if block_b is not None else _DEFAULT_TRIATTN_FUSED_V2_FWD_BB)
    req_bwd = bwd_block_b if bwd_block_b is not None else (block_b if block_b is not None else auto_bb)
    req_cache = True if b_cache is None else bool(b_cache)

    def _pick(is_fwd: bool, req_bb: int):
        has_explicit = (fwd_block_b is not None if is_fwd else bwd_block_b is not None) or block_b is not None
        cands = [int(req_bb)] if has_explicit else [cand for cand in _ALLOWED_PALLAS_BLOCK_B if cand <= int(req_bb)]
        if not cands:
            cands = list(_ALLOWED_PALLAS_BLOCK_B)
        cache_opts = (False,) if b_precompute else ((True, False) if req_cache else (False,))
        for use_c in cache_opts:
            for cand in cands:
                if cand <= 0 or n_i % cand != 0:
                    continue
                eff_c = bool(use_c and (n_i // cand) > 1)
                if is_fwd:
                    est = _est_triattn_fused_v2_fwd_vmem_bytes(
                        n_i, 128, h_i, d_i, bias_bytes,
                        block_b=cand, use_b_cache=eff_c, b_precompute=b_precompute,
                        has_xres=residual_add, drop_scale_kind=drop_scale_kind,
                        x_res_bytes=x_res_bytes, drop_scale_bytes=drop_scale_bytes,
                    )
                else:
                    eff_dy_bytes = 4 if (drop_scale_kind != "none" and residual_add and int(x_res_bytes) >= 4) else 2
                    est = _est_triattn_fused_v2_bwd_vmem_bytes(
                        n_i, 128, h_i, d_i, bias_bytes,
                        block_b=cand, use_b_cache=eff_c, b_precompute=b_precompute,
                        drop_scale_kind=drop_scale_kind, drop_scale_bytes=drop_scale_bytes,
                        dy_bytes=eff_dy_bytes,
                    )
                if est <= vlim:
                    return cand, eff_c, est
        return None, False, None

    bb_f, cache_f, est_f = _pick(True, int(req_fwd))
    bb_b, cache_b, est_b = _pick(False, int(req_bwd))
    if bb_f is None or bb_b is None:
        return {
            "eligible": False,
            "reason": f"vmem_exceeded(n={n_i}, vlim={vlim})",
            "vmem_limit_bytes": vlim,
        }
    return {
        "eligible": True,
        "reason": "ok",
        "fwd_block_b": bb_f,
        "bwd_block_b": bb_b,
        "fwd_b_cache": cache_f,
        "bwd_b_cache": cache_b,
        "b_precompute": bool(b_precompute),
        "est_fwd_vmem_bytes": est_f,
        "est_bwd_vmem_bytes": est_b,
        "vmem_limit_bytes": vlim,
    }


def _pad_cols_to(arr: jax.Array, target: int) -> jax.Array:
    cur = int(arr.shape[-1])
    if cur >= target:
        return arr
    return jnp.concatenate([arr, jnp.zeros(arr.shape[:-1] + (target - cur,), dtype=arr.dtype)], axis=-1)


@functools.lru_cache(maxsize=64)
def _make_triattn_fused_v2_c64_op(
    scale: float,
    vmem_limit_bytes: int,
    bias_dtype: jnp.dtype,
    s_dim: int,
    bb_fwd: int,
    bb_bwd: int,
    fwd_b_cache: bool,
    bwd_b_cache: bool,
    b_precompute: bool,
    has_bg: bool,
    has_xres: bool,
    drop_scale_kind: str,
    residual_add: bool,
    out_dtype: jnp.dtype,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    c_dim, h_dim, d_dim, hd_dim = 64, 4, 16, 64
    c_pad, hd_pad = 128, 128
    sc = float(scale)
    q_scale = sc * _LOG2E
    vlim = int(vmem_limit_bytes)
    nb_fwd = s_dim // bb_fwd
    nb_bwd = s_dim // bb_bwd
    use_bg = bool(has_bg)
    use_xres = bool(has_xres and residual_add)
    use_ds = drop_scale_kind != "none"

    def _pack_params_c64(w_q, w_k, w_v, w_g, w_o, b_o, b_g):
        w_qkvg = jnp.concatenate(
            [
                w_q.reshape((c_dim, hd_dim)),
                w_k.reshape((c_dim, hd_dim)),
                w_v.reshape((c_dim, hd_dim)),
                w_g.reshape((c_dim, hd_dim)),
            ],
            axis=1,
        ).astype(jnp.bfloat16)
        w_qkvg_pad = jnp.concatenate(
            [w_qkvg, jnp.zeros((c_pad - c_dim, 4 * hd_dim), dtype=jnp.bfloat16)], axis=0
        )
        w_o_2d = w_o.reshape((hd_dim, c_dim)).astype(jnp.bfloat16)
        w_o_pad = jnp.concatenate(
            [
                jnp.concatenate([w_o_2d, jnp.zeros((hd_dim, c_pad - c_dim), dtype=jnp.bfloat16)], axis=1),
                jnp.zeros((hd_pad - hd_dim, c_pad), dtype=jnp.bfloat16),
            ],
            axis=0,
        )
        b_g_pad = _pad_cols_to(
            jnp.broadcast_to(b_g.reshape((1, hd_dim)).astype(jnp.bfloat16), (8, hd_dim)), hd_pad
        )
        b_o_pad = _pad_cols_to(
            jnp.broadcast_to(b_o.reshape((1, c_dim)).astype(jnp.bfloat16), (8, c_dim)), c_pad
        )
        return w_qkvg_pad, w_o_pad, b_g_pad, b_o_pad

    def _fwd_call(x_ln, tb, sm_f32, w_qkvg_pad, w_o_pad, b_g_pad, b_o_pad, x_res, ds_packed, *, need_lse: bool):
        bb, nb = bb_fwd, nb_fwd
        use_cache = bool(fwd_b_cache and not b_precompute and nb > 1)
        b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
        dim_sem = ("arbitrary",) if use_cache else ("parallel",)
        sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim)

        in_specs = [
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((1, 1 if bb == 1 else bb, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((c_pad, 4 * hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((hd_pad, c_pad), lambda bi: (0, 0)),
            pl.BlockSpec((8, hd_pad), lambda bi: (0, 0)),
            pl.BlockSpec((8, c_pad), lambda bi: (0, 0)),
        ]
        dyn_args = [x_ln, b_arg, sm_arg, w_qkvg_pad, w_o_pad, b_g_pad, b_o_pad]
        if use_xres:
            in_specs.append(pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)))
            dyn_args.append(x_res)
        if use_ds:
            in_specs.append(_drop_scale_block_spec(drop_scale_kind, bb, s_dim, c_dim))
            dyn_args.append(ds_packed)

        y_spec = pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0))
        y_sds = jax.ShapeDtypeStruct((s_dim, s_dim, c_dim), out_dtype)
        scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)] if use_cache else []
        cp = pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vlim,
            disable_bounds_checks=True,
        )
        n_extra_in = int(use_xres) + int(use_ds)

        def _body(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, out_refs, tail):
            opt_in = tail[:n_extra_in]
            sc_refs = tail[n_extra_in:]
            x_res_ref = opt_in[0] if use_xres else None
            ds_ref = opt_in[int(use_xres)] if use_ds else None
            y_ref = out_refs[0]
            stat_ref = out_refs[1] if need_lse else None
            bi = pl.program_id(0)
            b_log2_t_ref = sc_refs[0] if use_cache else None
            if use_cache:
                @pl.when(bi == 0)
                def _init_b():
                    for h_i in range(h_dim):
                        b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])
            w_qkvg_mat = wqkvg_ref[...]
            w_o_mat = wo_ref[...]
            b_g_row = bg_ref[0:1, :hd_dim].astype(jnp.float32)
            b_o_row = bo_ref[0:1, :c_dim].astype(jnp.float32)

            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                k_valid_k1 = (mv > 0.5).T
                has_v = jnp.sum(mv) > 0.5
                x_pad = _pad_cols_to(x_ref[sl], c_pad)
                qkvg = jnp.dot(x_pad, w_qkvg_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                q_t = qkvg[:, 0:hd_dim].T
                k_t = qkvg[:, hd_dim:2 * hd_dim].T
                v_t = qkvg[:, 2 * hd_dim:3 * hd_dim].T
                g_raw = qkvg[:, 3 * hd_dim:4 * hd_dim].astype(jnp.float32)
                if use_bg:
                    g_raw = g_raw + b_g_row
                sig_g_t = jax.nn.sigmoid(g_raw).T

                og_list = []
                m_list = []
                r_list = []
                for h in range(h_dim):
                    lo, hi = h * d_dim, (h + 1) * d_dim
                    bv_t = b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))
                    res = _one_head_fwd_core_v2_ds(
                        q_t[lo:hi], k_t[lo:hi], v_t[lo:hi], bv_t, k_valid_k1, has_v, q_scale, need_lse=need_lse
                    )
                    if need_lse:
                        o_ds, m_q, inv_l_q = res
                        m_list.append(m_q)
                        r_list.append(inv_l_q)
                    else:
                        o_ds = res
                    og_list.append((o_ds.astype(jnp.float32) * sig_g_t[lo:hi]).astype(jnp.bfloat16))
                og_pad = _pad_cols_to(jnp.concatenate(og_list, axis=0).T, hd_pad)
                delta = jnp.dot(og_pad, w_o_mat, preferred_element_type=jnp.float32)[:, :c_dim] + b_o_row
                if use_xres:
                    delta = _round_pair_delta(delta, out_dtype)
                if use_ds:
                    delta = delta * _slice_drop_scale_row(ds_ref, drop_scale_kind, sl, s_dim, c_dim).astype(jnp.float32)
                if use_xres:
                    y_ref[sl] = (x_res_ref[sl].astype(jnp.float32) + delta).astype(out_dtype)
                else:
                    y_ref[sl] = delta.astype(out_dtype)
                if need_lse:
                    stat_ref[sl] = jnp.concatenate(m_list + r_list, axis=0)

        if need_lse:
            def kernel_lse(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, *rest):
                opt_in = rest[:n_extra_in]
                y_ref, stat_ref = rest[n_extra_in:n_extra_in + 2]
                sc_refs = rest[n_extra_in + 2:]
                _body(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, (y_ref, stat_ref), opt_in + sc_refs)

            return pl.pallas_call(
                kernel_lse,
                out_shape=(y_sds, jax.ShapeDtypeStruct((s_dim, 2 * h_dim, s_dim), jnp.float32)),
                grid=(nb,),
                in_specs=in_specs,
                out_specs=[y_spec, pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0))],
                scratch_shapes=scratch,
                compiler_params=cp,
                interpret=interpret,
                name=f"tc2_tpu_tri_fused_v2_c64_fwdlse_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
            )(*dyn_args)

        def kernel_fwd(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, *rest):
            opt_in = rest[:n_extra_in]
            y_ref = rest[n_extra_in]
            sc_refs = rest[n_extra_in + 1:]
            _body(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, bo_ref, (y_ref,), opt_in + sc_refs)

        return pl.pallas_call(
            kernel_fwd,
            out_shape=y_sds,
            grid=(nb,),
            in_specs=in_specs,
            out_specs=y_spec,
            scratch_shapes=scratch,
            compiler_params=cp,
            interpret=interpret,
            name=f"tc2_tpu_tri_fused_v2_c64_fwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
        )(*dyn_args)

    def _bwd_call(x_ln, tb, sm_f32, w_qkvg_pad, w_o_pad, b_g_pad, ds_packed, stat, dy):
        bb, nb = bb_bwd, nb_bwd
        use_cache = bool(bwd_b_cache and not b_precompute and nb > 1)
        b_arg = _prep_b_log2_t_all_h(tb) if b_precompute else tb
        sm_arg = _pack_seq_mask_for_block_b(sm_f32[:, None, :], bb, s_dim)

        in_specs = [
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            pl.BlockSpec((1, 1 if bb == 1 else bb, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((c_pad, 4 * hd_dim), lambda bi: (0, 0)),
            pl.BlockSpec((hd_pad, c_pad), lambda bi: (0, 0)),
            pl.BlockSpec((8, hd_pad), lambda bi: (0, 0)),
            pl.BlockSpec((bb, 2 * h_dim, s_dim), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
        ]
        dyn_args = [x_ln, b_arg, sm_arg, w_qkvg_pad, w_o_pad, b_g_pad, stat, dy]
        if use_ds:
            in_specs.append(_drop_scale_block_spec(drop_scale_kind, bb, s_dim, c_dim))
            dyn_args.append(ds_packed)

        n_extra_in = int(use_ds)
        scratch = [pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32)]
        if use_cache:
            scratch.append(pltpu.VMEM((h_dim, s_dim, s_dim), jnp.float32))

        def kernel_bwd(x_ref, b_ref, m_ref, wqkvg_ref, wo_ref, bg_ref, stat_ref, dy_ref, *rest):
            opt_in = rest[:n_extra_in]
            dx_ref, db_ref = rest[n_extra_in:n_extra_in + 2]
            sc_refs = rest[n_extra_in + 2:]
            ds_ref = opt_in[0] if use_ds else None
            db_acc_t_ref = sc_refs[0]
            b_log2_t_ref = sc_refs[1] if use_cache else None
            bi = pl.program_id(0)

            @pl.when(bi == 0)
            def _init():
                db_acc_t_ref[...] = jnp.zeros((h_dim, s_dim, s_dim), dtype=jnp.float32)
                if use_cache:
                    for h_i in range(h_dim):
                        b_log2_t_ref[h_i] = _prep_b_log2_t(b_ref[h_i])

            w_qkvg_mat = wqkvg_ref[...]
            w_o_mat = wo_ref[...]
            b_g_row = bg_ref[0:1, :hd_dim].astype(jnp.float32)

            for sl in range(bb):
                mv = m_ref[0] if bb == 1 else m_ref[0, sl:sl + 1, :]
                k_valid_k1 = (mv > 0.5).T
                has_v = jnp.sum(mv) > 0.5
                x_pad = _pad_cols_to(x_ref[sl], c_pad)
                qkvg = jnp.dot(x_pad, w_qkvg_mat, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                q_t = qkvg[:, 0:hd_dim].T
                k_t = qkvg[:, hd_dim:2 * hd_dim].T
                v_t = qkvg[:, 2 * hd_dim:3 * hd_dim].T
                g_raw = qkvg[:, 3 * hd_dim:4 * hd_dim].astype(jnp.float32)
                if use_bg:
                    g_raw = g_raw + b_g_row
                sig_g_t = jax.nn.sigmoid(g_raw).T

                dy_delta = dy_ref[sl].astype(jnp.float32)
                if use_ds:
                    dy_delta = dy_delta * _slice_drop_scale_row(ds_ref, drop_scale_kind, sl, s_dim, c_dim).astype(jnp.float32)
                dy_pad = _pad_cols_to(dy_delta.astype(jnp.bfloat16), c_pad)
                d_og_all_t = jnp.dot(dy_pad, w_o_mat.T, preferred_element_type=jnp.float32).T[:hd_dim]

                dq_list = []
                dk_list = []
                dv_list = []
                dg_list = []
                for h in range(h_dim):
                    lo, hi = h * d_dim, (h + 1) * d_dim
                    bv_t = b_ref[h] if b_precompute else (b_log2_t_ref[h] if use_cache else _prep_b_log2_t(b_ref[h]))
                    sig_h = sig_g_t[lo:hi]
                    d_og_h = jnp.where(has_v, d_og_all_t[lo:hi], 0.0)
                    do_h_ds = d_og_h * sig_h
                    m_q = stat_ref[sl, h:h + 1, :]
                    inv_l_q = stat_ref[sl, h_dim + h:h_dim + h + 1, :]
                    dq_ds, dk_ds, dv_ds, ds_kq, o_ds = _one_head_bwd_core_v2_ds(
                        q_t[lo:hi], k_t[lo:hi], v_t[lo:hi],
                        do_h_ds, bv_t, k_valid_k1, m_q, inv_l_q,
                        sc, q_scale, return_o_ds=True,
                    )
                    dg_ds = jnp.where(
                        has_v,
                        d_og_h * o_ds.astype(jnp.bfloat16).astype(jnp.float32) * sig_h * (1.0 - sig_h),
                        0.0,
                    )
                    dq_list.append(dq_ds.astype(jnp.bfloat16))
                    dk_list.append(dk_ds.astype(jnp.bfloat16))
                    dv_list.append(dv_ds.astype(jnp.bfloat16))
                    dg_list.append(dg_ds.astype(jnp.bfloat16))
                    db_acc_t_ref[h] = db_acc_t_ref[h] + ds_kq

                dqkvg = jnp.concatenate(
                    [
                        jnp.concatenate(dq_list, axis=0).T,
                        jnp.concatenate(dk_list, axis=0).T,
                        jnp.concatenate(dv_list, axis=0).T,
                        jnp.concatenate(dg_list, axis=0).T,
                    ],
                    axis=1,
                )
                dx_ref[sl] = jnp.dot(dqkvg, w_qkvg_mat.T, preferred_element_type=jnp.float32)[:, :c_dim].astype(jnp.bfloat16)

            @pl.when(bi == (nb - 1))
            def _flush():
                for h_i in range(h_dim):
                    db_ref[h_i] = db_acc_t_ref[h_i].T.astype(bias_dtype)

        return pl.pallas_call(
            kernel_bwd,
            out_shape=(
                jax.ShapeDtypeStruct((s_dim, s_dim, c_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((h_dim, s_dim, s_dim), bias_dtype),
            ),
            grid=(nb,),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec((bb, s_dim, c_dim), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((h_dim, s_dim, s_dim), lambda bi: (0, 0, 0)),
            ],
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vlim,
                disable_bounds_checks=True,
            ),
            interpret=interpret,
            name=f"tc2_tpu_tri_fused_v2_c64_bwd_h{h_dim}_d{d_dim}_s{s_dim}_b{bb}",
        )(*dyn_args)

    def _pure_param_grads(x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, dy):
        # Strict O(N^2)-HBM row-chunked analytic VJP replaying the exact fused BF16
        # rounding boundaries of _fwd_call / _one_head_bwd_core_v2_ds so zero fused
        # output yields exact zero dWq / dDropScale and N=1280 never materializes [N,4,N,N].
        del x_res
        chunk_b = 1 if s_dim >= 512 else next(g for g in (8, 4, 2, 1) if s_dim % g == 0)
        num_c = s_dim // chunk_b
        wq_bf_f = w_q.astype(jnp.bfloat16).astype(jnp.float32)
        wk_bf_f = w_k.astype(jnp.bfloat16).astype(jnp.float32)
        wv_bf_f = w_v.astype(jnp.bfloat16).astype(jnp.float32)
        wg_bf_f = w_g.astype(jnp.bfloat16).astype(jnp.float32)
        wo_bf_f = w_o.astype(jnp.bfloat16).astype(jnp.float32)
        bo_bf_f = b_o.astype(jnp.bfloat16).astype(jnp.float32)
        bg_bf_f = b_g.astype(jnp.bfloat16).astype(jnp.float32)
        b_log2_qk = _prep_b_log2_t_all_h(tb).swapaxes(-1, -2)  # [H, S_q, S_k] f32

        x_ch = x_ln.reshape((num_c, chunk_b, s_dim, c_dim))
        m_ch = sm_f32.reshape((num_c, chunk_b, s_dim))
        dy_ch = dy.astype(out_dtype).reshape((num_c, chunk_b, s_dim, c_dim))

        ds_row_sliced = use_ds and drop_scale_kind in ("nnc", "nn1", "n1c", "n11")
        ds_ch = (
            drop_scale.reshape((num_c, chunk_b) + tuple(drop_scale.shape[1:]))
            if ds_row_sliced
            else jnp.zeros((num_c,), dtype=jnp.bool_)
        )
        ds_acc_init = (
            jnp.zeros((1, s_dim, c_dim), jnp.float32)
            if (use_ds and drop_scale_kind == "1nc")
            else (
                jnp.zeros((1, s_dim, 1), jnp.float32)
                if (use_ds and drop_scale_kind == "1n1")
                else jnp.zeros((), jnp.float32)
            )
        )

        init_carry = (
            jnp.zeros((c_dim, h_dim, d_dim), jnp.float32),
            jnp.zeros((c_dim, h_dim, d_dim), jnp.float32),
            jnp.zeros((c_dim, h_dim, d_dim), jnp.float32),
            jnp.zeros((c_dim, h_dim, d_dim), jnp.float32),
            jnp.zeros((h_dim, d_dim, c_dim), jnp.float32),
            jnp.zeros((c_dim,), jnp.float32),
            jnp.zeros((h_dim, d_dim), jnp.float32),
            ds_acc_init,
        )

        def _scan_step(carry, inp):
            dwq_a, dwk_a, dwv_a, dwg_a, dwo_a, dbo_a, dbg_a, dds_a = carry
            xc, mc, dyc, dsc = inp
            xc_f = xc.astype(jnp.float32)
            q_bf = jnp.einsum("bqa,ahd->bqhd", xc_f, wq_bf_f).astype(jnp.bfloat16)
            k_bf = jnp.einsum("bka,ahd->bkhd", xc_f, wk_bf_f).astype(jnp.bfloat16)
            v_bf = jnp.einsum("bka,ahd->bkhd", xc_f, wv_bf_f).astype(jnp.bfloat16)
            g_bf = jnp.einsum("bqa,ahd->bqhd", xc_f, wg_bf_f).astype(jnp.bfloat16)
            q_log2_bf = (q_bf.astype(jnp.float32) * q_scale).astype(jnp.bfloat16)

            q_log2_f = q_log2_bf.astype(jnp.float32)
            k_f = k_bf.astype(jnp.float32)
            v_f = v_bf.astype(jnp.float32)

            s_bhqk = jnp.einsum("bqhd,bkhd->bhqk", q_log2_f, k_f) + b_log2_qk[None]
            k_bool = mc > 0.5
            has_v = jnp.any(k_bool, axis=-1)
            safe_m = jnp.where(has_v[:, None], k_bool, True)
            valid_k = safe_m[:, None, None, :] & jnp.isfinite(s_bhqk)
            has_fin = jnp.any(valid_k, axis=-1, keepdims=True)
            logits_m = jnp.where(valid_k, s_bhqk, -jnp.inf)
            m_raw = jnp.max(logits_m, axis=-1, keepdims=True)
            m_q = jnp.where(has_v[:, None, None, None] & has_fin, m_raw, 0.0)
            diff_safe = jnp.where(valid_k, s_bhqk - m_q, 0.0)
            u_bf = jnp.where(valid_k, jnp.exp2(diff_safe), 0.0).astype(jnp.bfloat16)
            u_f = u_bf.astype(jnp.float32)
            l_q = jnp.sum(u_f, axis=-1, keepdims=True)
            valid_l = has_v[:, None, None, None] & (l_q > 0.0)
            inv_l_q = jnp.where(valid_l, 1.0 / jnp.where(valid_l, l_q, 1.0), 0.0)

            o_unnorm = jnp.einsum("bhqk,bkhd->bqhd", u_f, v_f)
            inv_l_bq = inv_l_q.swapaxes(1, 2)  # [cb, S_q, H, 1]
            o_bf = jnp.where(
                has_v[:, None, None, None],
                (o_unnorm * inv_l_bq).astype(jnp.bfloat16),
                jnp.zeros((), dtype=jnp.bfloat16),
            )
            o_bf_f = o_bf.astype(jnp.float32)

            g_raw = g_bf.astype(jnp.float32)
            if use_bg:
                g_raw = g_raw + bg_bf_f[None, None, :, :]
            sig_g = jax.nn.sigmoid(g_raw)
            og_bf_f = (o_bf_f * sig_g).astype(jnp.bfloat16).astype(jnp.float32)

            delta_f = jnp.einsum("bqhd,hdc->bqc", og_bf_f, wo_bf_f) + bo_bf_f
            if use_xres:
                delta_f = _round_pair_delta(delta_f, out_dtype)

            dy_f = dyc.astype(jnp.float32)
            if use_ds:
                ds_cur = dsc if ds_row_sliced else drop_scale
                ds_cur_f = ds_cur.astype(jnp.float32)
                dds_full = dy_f * delta_f
                if drop_scale_kind == "nnc":
                    dds_out = dds_full
                elif drop_scale_kind == "nn1":
                    dds_out = jnp.sum(dds_full, axis=-1, keepdims=True)
                elif drop_scale_kind == "n1c":
                    dds_out = jnp.sum(dds_full, axis=1, keepdims=True)
                elif drop_scale_kind == "n11":
                    dds_out = jnp.sum(dds_full, axis=(1, 2), keepdims=True)
                elif drop_scale_kind == "1nc":
                    dds_a = dds_a + jnp.sum(dds_full, axis=0, keepdims=True)
                    dds_out = None
                else:  # "1n1"
                    dds_a = dds_a + jnp.sum(dds_full, axis=(0, 2), keepdims=True)
                    dds_out = None
                dy_delta = dy_f * ds_cur_f
            else:
                dds_out = None
                dy_delta = dy_f

            dbo_c = jnp.sum(dy_delta, axis=(0, 1))
            dwo_c = jnp.einsum("bqhd,bqc->hdc", og_bf_f, dy_delta)
            d_og = jnp.einsum("bqc,hdc->bqhd", dy_delta, wo_bf_f)
            d_og = jnp.where(has_v[:, None, None, None], d_og, 0.0)
            d_o = d_og * sig_g
            d_g = d_og * o_bf_f * sig_g * (1.0 - sig_g)
            dbg_c = jnp.sum(d_g, axis=(0, 1)) if use_bg else jnp.zeros_like(dbg_a)
            dwg_c = jnp.einsum("bqa,bqhd->ahd", xc_f, d_g)

            dov_r = (d_o * inv_l_bq).astype(jnp.bfloat16).astype(jnp.float32)
            d_v = jnp.einsum("bhqk,bqhd->bkhd", u_f, dov_r)
            dp_r = jnp.einsum("bkhd,bqhd->bhqk", v_f, dov_r)
            delta_q = jnp.sum(o_unnorm * dov_r, axis=-1, keepdims=True).swapaxes(1, 2) * inv_l_q
            ds = u_f * (dp_r - delta_q)
            ds_bf_f = ds.astype(jnp.bfloat16).astype(jnp.float32)
            d_q = jnp.einsum("bhqk,bkhd->bqhd", ds_bf_f, k_f) * sc
            d_k = jnp.einsum("bhqk,bqhd->bkhd", ds_bf_f, q_log2_f) * (1.0 / _LOG2E)
            dwq_c = jnp.einsum("bqa,bqhd->ahd", xc_f, d_q)
            dwk_c = jnp.einsum("bka,bkhd->ahd", xc_f, d_k)
            dwv_c = jnp.einsum("bka,bkhd->ahd", xc_f, d_v)

            new_carry = (
                dwq_a + dwq_c,
                dwk_a + dwk_c,
                dwv_a + dwv_c,
                dwg_a + dwg_c,
                dwo_a + dwo_c,
                dbo_a + dbo_c,
                dbg_a + dbg_c,
                dds_a,
            )
            return new_carry, dds_out

        final_carry, dds_chunks = jax.lax.scan(_scan_step, init_carry, (x_ch, m_ch, dy_ch, ds_ch))
        dw_q, dw_k, dw_v, dw_g, dw_o, db_o, db_g, dds_acc = final_carry
        if not use_ds:
            d_ds = jnp.zeros_like(drop_scale)
        elif ds_row_sliced:
            d_ds = dds_chunks.reshape(drop_scale.shape).astype(drop_scale.dtype)
        else:
            d_ds = dds_acc.astype(drop_scale.dtype)
        return (
            dw_q.astype(w_q.dtype),
            dw_k.astype(w_k.dtype),
            dw_v.astype(w_v.dtype),
            dw_g.astype(w_g.dtype),
            dw_o.astype(w_o.dtype),
            db_o.astype(b_o.dtype),
            (db_g.astype(b_g.dtype) if use_bg else jnp.zeros_like(b_g)),
            d_ds,
        )

    def _is_sym_zero(val) -> bool:
        return isinstance(val, jax.custom_derivatives.SymbolicZero)

    def _sym_zero_for(arr):
        if arr.dtype == jnp.bool_:
            return jnp.zeros(arr.shape, dtype=jax.dtypes.float0)
        return jax.custom_derivatives.SymbolicZero(jax.core.ShapedArray(arr.shape, arr.dtype))

    @jax.custom_vjp
    def _op(x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale):
        ds_p = _pack_drop_scale(drop_scale, drop_scale_kind, bb_fwd, s_dim, c_dim) if use_ds else drop_scale
        w_qkvg_pad, w_o_pad, b_g_pad, b_o_pad = _pack_params_c64(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
        return _fwd_call(x_ln, tb, sm_f32, w_qkvg_pad, w_o_pad, b_g_pad, b_o_pad, x_res, ds_p, need_lse=False)

    def _fwd(x_ln_p, tb_p, sm_f32_p, w_q_p, w_k_p, w_v_p, w_g_p, w_o_p, b_o_p, b_g_p, x_res_p, drop_scale_p):
        x_ln, tb, sm_f32 = x_ln_p.value, tb_p.value, sm_f32_p.value
        w_q, w_k, w_v, w_g = w_q_p.value, w_k_p.value, w_v_p.value, w_g_p.value
        w_o, b_o, b_g = w_o_p.value, b_o_p.value, b_g_p.value
        x_res, drop_scale = x_res_p.value, drop_scale_p.value
        pert = (
            x_ln_p.perturbed, tb_p.perturbed, sm_f32_p.perturbed,
            w_q_p.perturbed, w_k_p.perturbed, w_v_p.perturbed, w_g_p.perturbed,
            w_o_p.perturbed, b_o_p.perturbed, b_g_p.perturbed,
            x_res_p.perturbed, drop_scale_p.perturbed,
        )
        ds_p = _pack_drop_scale(drop_scale, drop_scale_kind, bb_fwd, s_dim, c_dim) if use_ds else drop_scale
        w_qkvg_pad, w_o_pad, b_g_pad, b_o_pad = _pack_params_c64(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
        y, stat = _fwd_call(x_ln, tb, sm_f32, w_qkvg_pad, w_o_pad, b_g_pad, b_o_pad, x_res, ds_p, need_lse=True)
        y_s = checkpoint_name(y, "tpu_triattn_out")
        stat_s = checkpoint_name(stat, "tpu_triattn_stat")
        return y_s, (x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, stat_s, pert)

    def _bwd(res, dy):
        x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, stat, pert = res
        px, ptb, psm, pwq, pwk, pwv, pwg, pwo, pbo, pbg, pxr, pds = pert
        if _is_sym_zero(dy):
            return (
                _sym_zero_for(x_ln) if px else None,
                _sym_zero_for(tb) if ptb else None,
                _sym_zero_for(sm_f32) if psm else None,
                _sym_zero_for(w_q) if pwq else None,
                _sym_zero_for(w_k) if pwk else None,
                _sym_zero_for(w_v) if pwv else None,
                _sym_zero_for(w_g) if pwg else None,
                _sym_zero_for(w_o) if pwo else None,
                _sym_zero_for(b_o) if pbo else None,
                _sym_zero_for(b_g) if (use_bg and pbg) else None,
                _sym_zero_for(x_res) if (use_xres and pxr) else None,
                _sym_zero_for(drop_scale) if (use_ds and pds) else None,
            )
        if px or ptb:
            ds_p = _pack_drop_scale(drop_scale, drop_scale_kind, bb_bwd, s_dim, c_dim) if use_ds else drop_scale
            dy_in = dy if (use_ds and dy.dtype == jnp.float32) else dy.astype(jnp.bfloat16)
            w_qkvg_pad, w_o_pad, b_g_pad, _ = _pack_params_c64(w_q, w_k, w_v, w_g, w_o, b_o, b_g)
            dx_ln, db = _bwd_call(x_ln, tb, sm_f32, w_qkvg_pad, w_o_pad, b_g_pad, ds_p, stat, dy_in)
            dx_ln_out = dx_ln.astype(x_ln.dtype) if px else None
            db_out = db.astype(tb.dtype) if ptb else None
        else:
            dx_ln_out = None
            db_out = None
        need_param_grads = (
            pwq or pwk or pwv or pwg or pwo or pbo or (use_bg and pbg) or (use_ds and pds)
        )
        if need_param_grads:
            dw_q, dw_k, dw_v, dw_g, dw_o, db_o, db_g, d_ds = _pure_param_grads(
                x_ln, tb, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g, x_res, drop_scale, dy
            )
            dw_q_out = dw_q if pwq else None
            dw_k_out = dw_k if pwk else None
            dw_v_out = dw_v if pwv else None
            dw_g_out = dw_g if pwg else None
            dw_o_out = dw_o if pwo else None
            db_o_out = db_o if pbo else None
            db_g_out = db_g if (use_bg and pbg) else None
            d_ds_out = d_ds if (use_ds and pds) else None
        else:
            dw_q_out = dw_k_out = dw_v_out = dw_g_out = None
            dw_o_out = db_o_out = db_g_out = d_ds_out = None
        dsm_out = _sym_zero_for(sm_f32) if psm else None
        dx_res = dy.astype(x_res.dtype) if (use_xres and pxr) else None
        return (
            dx_ln_out, db_out, dsm_out,
            dw_q_out, dw_k_out, dw_v_out, dw_g_out,
            dw_o_out, db_o_out, db_g_out, dx_res, d_ds_out,
        )

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    return _op


def pallas_triattn_fused_v2_c64(
    x_ln: jax.Array,
    bias: jax.Array,
    seq_mask: jax.Array,
    w_q: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_g: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    *,
    b_g: jax.Array | None = None,
    x_res: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    residual_add: bool = False,
    scale: float | None = None,
    block_b: int | None = None,
    fwd_block_b: int | None = None,
    bwd_block_b: int | None = None,
    b_cache: bool | None = None,
    b_precompute: bool = False,
    vmem_limit_bytes: int | None = None,
    interpret: bool | None = None,
) -> jax.Array:
    """Narrow-channel ``(C=64, H=4, D=16)`` 128-lane-padded fused Mosaic ``TriangleAttention``.

    Kept separate from the ``C=128`` gate in ``can_use_triattn_fused_v2`` and opted into
    via ``BC2_TPU_TRIATTN_FUSED_V2_C64=1`` (default ``"0"``) until live Stage-1 TPU proof.
    """
    if x_ln.ndim != 3 or int(x_ln.shape[0]) != int(x_ln.shape[1]):
        raise ValueError(f"Expected square 3D x_ln [N, N, 64], got {x_ln.shape}")
    s_dim, _, c_dim = (int(x) for x in x_ln.shape)
    h_dim = int(w_q.shape[1])
    d_dim = int(w_q.shape[2])
    if (c_dim, h_dim, d_dim) != (64, 4, 16):
        raise ValueError(f"pallas_triattn_fused_v2_c64 expects (C=64, H=4, D=16), got ({c_dim}, {h_dim}, {d_dim})")
    if bias.shape != (h_dim, s_dim, s_dim):
        raise ValueError(f"Expected bias ({h_dim}, {s_dim}, {s_dim}), got {bias.shape}")
    if seq_mask.shape != (s_dim, s_dim):
        raise ValueError(f"Expected seq_mask ({s_dim}, {s_dim}), got {seq_mask.shape}")
    if w_q.shape != (c_dim, h_dim, d_dim) or w_k.shape != w_q.shape or w_v.shape != w_q.shape or w_g.shape != w_q.shape:
        raise ValueError(f"Expected w_q/k/v/g shape ({c_dim}, {h_dim}, {d_dim})")
    if w_o.shape != (h_dim, d_dim, c_dim) or b_o.shape != (c_dim,):
        raise ValueError(f"Expected w_o ({h_dim}, {d_dim}, {c_dim}), b_o ({c_dim},)")
    if b_g is not None and b_g.shape != (h_dim, d_dim):
        raise ValueError(f"Expected b_g ({h_dim}, {d_dim}), got {b_g.shape}")
    if residual_add and (x_res is None or x_res.shape != x_ln.shape):
        raise ValueError(f"residual_add=True requires x_res shape {x_ln.shape}")

    sc = float(d_dim) ** (-0.5) if scale is None else float(scale)
    ds_kind = _classify_drop_scale(drop_scale, s_dim, c_dim)
    ds_bytes = int(jnp.dtype(drop_scale.dtype).itemsize) if drop_scale is not None else 2
    xr_bytes = int(jnp.dtype(x_res.dtype).itemsize) if (residual_add and x_res is not None) else 2
    tb_dtype = jnp.dtype(bias.dtype)
    if tb_dtype not in (jnp.bfloat16, jnp.float32):
        bias = bias.astype(jnp.bfloat16)
        tb_dtype = jnp.dtype(jnp.bfloat16)
    out_dtype = x_res.dtype if (residual_add and x_res is not None) else x_ln.dtype

    use_interp = (not _is_tpu()) if interpret is None else bool(interpret)
    plan = select_triattn_fused_v2_c64_plan(
        s_dim, c_dim, h_dim, d_dim,
        bias_bytes=int(tb_dtype.itemsize),
        residual_add=residual_add,
        drop_scale_kind=ds_kind,
        x_res_bytes=xr_bytes,
        drop_scale_bytes=ds_bytes,
        vmem_limit_bytes=vmem_limit_bytes,
        block_b=block_b,
        fwd_block_b=fwd_block_b,
        bwd_block_b=bwd_block_b,
        b_cache=b_cache,
        b_precompute=b_precompute,
    )
    if x_ln.dtype != jnp.bfloat16 or not plan["eligible"] or (not _is_tpu() and interpret is None):
        if _is_tpu() or s_dim > 256:
            return _chunked_triattn_fused_v2_fallback(
                x_ln, bias, seq_mask, w_q, w_k, w_v, w_g, w_o, b_o,
                b_g=b_g, x_res=x_res, drop_scale=drop_scale, residual_add=residual_add, scale=sc,
            )
        return reference_triattn_fused_v2(
            x_ln, bias, seq_mask, w_q, w_k, w_v, w_g, w_o, b_o,
            b_g=b_g, x_res=x_res, drop_scale=drop_scale, residual_add=residual_add, scale=sc,
        )

    sm_f32 = seq_mask.astype(jnp.float32) if seq_mask.dtype == jnp.bool_ else (seq_mask > 0.5).astype(jnp.float32)
    b_g_arg = jnp.zeros((h_dim, d_dim), dtype=jnp.bfloat16) if b_g is None else b_g
    x_res_arg = jnp.zeros((1,), dtype=out_dtype) if not residual_add else x_res
    ds_arg = jnp.zeros((1,), dtype=jnp.float32) if drop_scale is None else drop_scale

    op = _make_triattn_fused_v2_c64_op(
        sc,
        int(plan["vmem_limit_bytes"]),
        tb_dtype,
        s_dim,
        int(plan["fwd_block_b"]),
        int(plan["bwd_block_b"]),
        bool(plan["fwd_b_cache"]),
        bool(plan["bwd_b_cache"]),
        bool(plan["b_precompute"]),
        b_g is not None,
        bool(residual_add),
        ds_kind,
        bool(residual_add),
        out_dtype,
        use_interp,
    )
    return op(x_ln, bias, sm_f32, w_q, w_k, w_v, w_g, w_o, b_o, b_g_arg, x_res_arg, ds_arg)


def _cos_sim_np(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _rel_l2_np(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    nb = float(np.linalg.norm(bf))
    diff = float(np.linalg.norm(af - bf))
    if nb == 0.0:
        return 0.0 if diff == 0.0 else float("inf")
    return diff / nb


def _norm_ratio_np(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if nb == 0.0:
        return 1.0 if na == 0.0 else float("inf")
    return na / nb


def _grad_metrics_ok(
    actual,
    ref,
    *,
    min_cos: float = 0.99,
    max_rel_l2: float = 0.12,
    min_norm_ratio: float = 0.88,
    max_norm_ratio: float = 1.12,
) -> bool:
    af = np.asarray(jnp.asarray(actual).astype(jnp.float32), dtype=np.float64)
    rf = np.asarray(jnp.asarray(ref).astype(jnp.float32), dtype=np.float64)
    if not (np.all(np.isfinite(af)) and np.all(np.isfinite(rf))):
        return False
    cos = _cos_sim_np(af, rf)
    rel = _rel_l2_np(af, rf)
    ratio = _norm_ratio_np(af, rf)
    return (
        np.isfinite(cos)
        and cos > min_cos
        and np.isfinite(rel)
        and rel <= max_rel_l2
        and np.isfinite(ratio)
        and min_norm_ratio <= ratio <= max_norm_ratio
    )


def _in_non_eval_trace() -> bool:
    try:
        from jax._src import core as jax_core

        if hasattr(jax_core, "trace_ctx") and hasattr(jax_core, "eval_trace"):
            return jax_core.trace_ctx.trace is not jax_core.eval_trace
    except Exception:
        pass
    return False


def _top_level_eval_ctx():
    """Temporarily restore top-level eager evaluation if called during JAX tracing."""
    try:
        from jax._src import core as jax_core

        if hasattr(jax_core, "set_current_trace") and hasattr(jax_core, "eval_trace"):
            return jax_core.set_current_trace(jax_core.eval_trace)
    except Exception:
        pass
    return contextlib.nullcontext()


def _resolve_qualify_1pass_opts(
    canonical_mode: str,
    head_dim: int,
    bias_dtype: jnp.dtype,
    *,
    lhs_orient: int | str | None = None,
    bwd_b_f32_cache: bool | None = None,
    pallas_block_b: int | None = None,
    pallas_fwd_block_b: int | None = None,
    pallas_bwd_block_b: int | None = None,
    core_v2: bool | None = None,
) -> tuple[int, bool, int, int]:
    """Resolve effective ``(lhs_orient, bwd_b_f32_cache, fwd_block_b, bwd_block_b)`` for qualification."""
    if canonical_mode not in ("all_h_1pass", "per_head_1pass"):
        return 0, False, 1, 1
    bias_bytes = int(jnp.dtype(bias_dtype).itemsize)
    use_core_v2 = _core_v2_enabled(core_v2)
    hw_vmem, hw_mxu, _ = _get_tpu_hw()
    eff_orient = _resolve_lhs_orient(lhs_orient, mxu_size=hw_mxu, seq_len=32)
    req_fwd_bb, req_bwd_bb = _parse_pallas_block_b_requests(
        pallas_block_b, pallas_fwd_block_b, pallas_bwd_block_b
    )
    if pallas_fwd_block_b is not None or pallas_block_b is not None:
        eff_fwd_bb = int(pallas_fwd_block_b if pallas_fwd_block_b is not None else pallas_block_b)
        if eff_fwd_bb not in _ALLOWED_PALLAS_BLOCK_B:
            raise ValueError(
                f"Unsupported pallas_fwd_block_b={eff_fwd_bb!r}; expected one of (1, 2, 4, 8)"
            )
    else:
        eff_fwd_bb = _select_pallas_block_b(
            canonical_mode,
            16,
            4,
            int(head_dim),
            32,
            bias_bytes,
            req_fwd_bb,
            budget_bytes=int(hw_vmem * _DEFAULT_VMEM_BUDGET_FRAC),
            vmem_limit_bytes=int(hw_vmem * _DEFAULT_KERNEL_VMEM_LIMIT_FRAC),
            is_fwd=True,
            mxu_size=hw_mxu,
            core_v2=use_core_v2,
        )
    if pallas_bwd_block_b is not None or pallas_block_b is not None:
        eff_bwd_bb = int(pallas_bwd_block_b if pallas_bwd_block_b is not None else pallas_block_b)
        if eff_bwd_bb not in _ALLOWED_PALLAS_BLOCK_B:
            raise ValueError(
                f"Unsupported pallas_bwd_block_b={eff_bwd_bb!r}; expected one of (1, 2, 4, 8)"
            )
    else:
        eff_bwd_bb = _select_pallas_block_b(
            canonical_mode,
            16,
            4,
            int(head_dim),
            32,
            bias_bytes,
            req_bwd_bb,
            budget_bytes=int(hw_vmem * _DEFAULT_VMEM_BUDGET_FRAC),
            vmem_limit_bytes=int(hw_vmem * _DEFAULT_KERNEL_VMEM_LIMIT_FRAC),
            is_fwd=False,
            mxu_size=hw_mxu,
            core_v2=use_core_v2,
        )
    b_cache_opt = _resolve_bwd_b_f32_cache_opt(bwd_b_f32_cache)
    req_cache = (b_cache_opt is not False) if use_core_v2 else bool(b_cache_opt)
    if bwd_b_f32_cache is not None:
        eff_cache = bool(
            bwd_b_f32_cache and (use_core_v2 or bias_bytes < 4) and 16 > eff_bwd_bb
        )
    else:
        eff_cache = _select_bwd_b_f32_cache(
            canonical_mode,
            16,
            4,
            int(head_dim),
            32,
            bias_bytes,
            eff_bwd_bb,
            req_cache,
            budget_bytes=int(hw_vmem * _DEFAULT_VMEM_BUDGET_FRAC),
            core_v2=use_core_v2,
        )
    return eff_orient, eff_cache, eff_fwd_bb, eff_bwd_bb


def _qualify_single_tri_attn_mode(
    canonical_mode: str,
    *,
    block_size: int = 128,
    bias_dtype: jnp.dtype = jnp.bfloat16,
    head_dim: int = 32,
    lhs_orient: int | str | None = None,
    bwd_b_f32_cache: bool | None = None,
    pallas_block_b: int | None = None,
    pallas_fwd_block_b: int | None = None,
    pallas_bwd_block_b: int | None = None,
) -> bool:
    test_impl = _MODE_TO_IMPL[canonical_mode]
    bs = _tiled_block_size(block_size)
    tb_dtype = jnp.dtype(bias_dtype)
    d_dim = int(head_dim)
    b_dim, h_dim = 16, 4
    real_b = 12
    eff_orient, eff_cache, eff_fwd_bb, eff_bwd_bb = _resolve_qualify_1pass_opts(
        canonical_mode,
        d_dim,
        tb_dtype,
        lhs_orient=lhs_orient,
        bwd_b_f32_cache=bwd_b_f32_cache,
        pallas_block_b=pallas_block_b,
        pallas_fwd_block_b=pallas_fwd_block_b,
        pallas_bwd_block_b=pallas_bwd_block_b,
    )
    if canonical_mode == "tiled_3pass":
        # S=384 exercises at least two live 256-key tiles (padded to 512) and
        # three 128-key tiles, with noncontiguous holes and dead first/middle/last tiles.
        s_dim = 384
        sm_np = np.zeros((b_dim, s_dim), dtype=bool)
        # Rows 0..5: live across [0:300] with noncontiguous holes
        sm_np[:6, :300] = True
        sm_np[:6, 10:20] = False
        sm_np[:6, 128:136] = False
        sm_np[:6, 270:275] = False
        # Rows 6..7: dead first tile ([0:256] dead, [256:300] live)
        sm_np[6:8, 256:300] = True
        # Rows 8..9: dead middle 128-tile ([100:260] dead)
        sm_np[8:10, :100] = True
        sm_np[8:10, 260:300] = True
        # Rows 10..11: dead final tile ([120:384] dead)
        sm_np[10:12, :120] = True
        # Rows 12..15: completely dead batch rows
        valid_a, valid_b = 1, bs + 2
    else:
        s_dim = 32
        sm_np = np.zeros((b_dim, s_dim), dtype=bool)
        sm_np[:real_b, :12] = True
        sm_np[:real_b, 5:7] = False
        valid_a, valid_b = 1, 17

    sc = float(d_dim) ** (-0.5)
    q = jax.random.normal(jax.random.PRNGKey(0), (b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
    k = jax.random.normal(jax.random.PRNGKey(1), (b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
    v = jax.random.normal(jax.random.PRNGKey(2), (b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
    tb = jax.random.normal(jax.random.PRNGKey(3), (h_dim, s_dim, s_dim), tb_dtype)
    do = jax.random.normal(jax.random.PRNGKey(4), (b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
    sm = jnp.asarray(sm_np)

    def _run_test(q_, k_, v_, tb_, sm_, do_):
        extra_kw = (
            {
                "lhs_orient": eff_orient,
                "bwd_b_f32_cache": eff_cache,
                "pallas_fwd_block_b": eff_fwd_bb,
                "pallas_bwd_block_b": eff_bwd_bb,
            }
            if canonical_mode in ("all_h_1pass", "per_head_1pass")
            else {}
        )
        o, vjp_fn = jax.vjp(
            lambda q0, k0, v0, b0: tpu_triangle_attention_bhds(
                q0, k0, v0, b0, sm_, scale=sc, impl=test_impl, block_size=bs, **extra_kw
            ),
            q_, k_, v_, tb_,
        )
        dq, dk, dv, db = vjp_fn(do_)
        return o, dq, dk, dv, db

    def _run_ref(q_, k_, v_, tb_, sm_, do_):
        def ref_fn(q0, k0, v0, b0):
            logits = jnp.einsum("bhds,bhdt->bhst", q0, k0) * sc + b0[None]
            has_v = jnp.any(sm_, axis=-1)
            safe_m = jnp.where(has_v[:, None], sm_, True)
            logits = jnp.where(safe_m[:, None, None, :], logits, -jnp.inf)
            m = jax.lax.stop_gradient(jnp.max(logits, axis=-1, keepdims=True))
            p = jnp.where(safe_m[:, None, None, :], jnp.exp(logits - m), 0.0)
            p = p / jnp.maximum(jnp.sum(p, axis=-1, keepdims=True), 1e-30)
            o = jnp.einsum("bhst,bhdt->bhds", p, v0)
            return jnp.where(has_v[:, None, None, None], o, 0.0)

        o, vjp_fn = jax.vjp(ref_fn, q_, k_, v_, tb_)
        dq, dk, dv, db = vjp_fn(do_)
        return o, dq, dk, dv, db

    run_jit = jax.jit(_run_test)
    o, dq, dk, dv, db = run_jit(q, k, v, tb, sm, do)
    ro, rdq, rdk, rdv, rdb = jax.jit(_run_ref)(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        tb.astype(jnp.float32),
        sm,
        do.astype(jnp.float32),
    )
    o_np = np.asarray(o.astype(jnp.float32))
    ro_np = np.asarray(ro)
    dq_np = np.asarray(dq.astype(jnp.float32))
    dk_np = np.asarray(dk.astype(jnp.float32))
    dv_np = np.asarray(dv.astype(jnp.float32))
    db_np = np.asarray(db.astype(jnp.float32))

    globally_masked = ~np.any(sm_np, axis=0)
    per_row_masked = (~sm_np)[:, None, None, :]
    if not (
        bool(np.all(np.isfinite(o_np)))
        and float(np.max(np.abs(o_np - ro_np))) <= 5e-2
        and _rel_l2_np(o_np, ro_np) <= 5e-2
        and float(np.max(np.abs(o_np[real_b:]))) == 0.0
        and float(np.max(np.abs(dq_np[real_b:]))) == 0.0
        and float(np.max(np.abs(np.where(per_row_masked, dk_np, 0.0)))) == 0.0
        and float(np.max(np.abs(np.where(per_row_masked, dv_np, 0.0)))) == 0.0
        and (
            not np.any(globally_masked)
            or float(np.max(np.abs(db_np[:, :, globally_masked]))) == 0.0
        )
        and _grad_metrics_ok(dq_np, rdq)
        and _grad_metrics_ok(dk_np, rdk)
        and _grad_metrics_ok(dv_np, rdv)
        and _grad_metrics_ok(db_np, rdb)
    ):
        return False

    if canonical_mode == "tiled_3pass" and float(np.max(np.abs(db_np[:, :, 256:300]))) == 0.0:
        return False

    # Two-valid-key common-offset invariance probe (reuses compiled shape).
    q_z = jnp.zeros_like(q)
    k_z = jnp.zeros_like(k)
    v_2k_np = np.ones((b_dim, h_dim, d_dim, s_dim), dtype=np.float32)
    v_2k_np[:, :, :, valid_a] = 0.0
    v_2k_np[:, :, :, valid_b] = 1.0
    v_2k = jnp.asarray(v_2k_np, dtype=jnp.bfloat16)
    sm_2k_np = np.zeros((b_dim, s_dim), dtype=bool)
    sm_2k_np[:real_b, valid_a] = True
    sm_2k_np[:real_b, valid_b] = True
    sm_2k = jnp.asarray(sm_2k_np)
    do_1 = jnp.ones_like(do)
    expected_dv = 0.5 * float(s_dim)
    expected_db_a = -0.25 * float(d_dim) * float(real_b)
    expected_db_b = 0.25 * float(d_dim) * float(real_b)

    for offset in (-2e9, 1e8):
        tb_off = jnp.full((h_dim, s_dim, s_dim), offset, dtype=tb_dtype)
        o2, dq2, dk2, dv2, db2 = run_jit(q_z, k_z, v_2k, tb_off, sm_2k, do_1)
        o2_np = np.asarray(o2.astype(jnp.float32))
        dq2_np = np.asarray(dq2.astype(jnp.float32))
        dk2_np = np.asarray(dk2.astype(jnp.float32))
        dv2_np = np.asarray(dv2.astype(jnp.float32))
        db2_np = np.asarray(db2.astype(jnp.float32))
        if not (
            np.all(np.isfinite(o2_np))
            and np.all(np.isfinite(dq2_np))
            and np.all(np.isfinite(dk2_np))
            and np.all(np.isfinite(dv2_np))
            and np.all(np.isfinite(db2_np))
        ):
            return False
        if float(np.max(np.abs(dq2_np))) != 0.0 or float(np.max(np.abs(dk2_np))) != 0.0:
            return False
        if float(np.max(np.abs(o2_np[:real_b] - 0.5))) > 1e-3:
            return False
        if float(np.max(np.abs(o2_np[real_b:]))) != 0.0:
            return False
        if float(np.max(np.abs(dv2_np[:real_b, :, :, valid_a] - expected_dv))) > 1e-2:
            return False
        if float(np.max(np.abs(dv2_np[:real_b, :, :, valid_b] - expected_dv))) > 1e-2:
            return False
        dv2_masked = dv2_np.copy()
        dv2_masked[:real_b, :, :, valid_a] = 0.0
        dv2_masked[:real_b, :, :, valid_b] = 0.0
        if float(np.max(np.abs(dv2_masked))) != 0.0:
            return False
        if float(np.max(np.abs(db2_np[:, :, valid_a] - expected_db_a))) > 1e-2:
            return False
        if float(np.max(np.abs(db2_np[:, :, valid_b] - expected_db_b))) > 1e-2:
            return False
        db2_masked = db2_np.copy()
        db2_masked[:, :, valid_a] = 0.0
        db2_masked[:, :, valid_b] = 0.0
        if float(np.max(np.abs(db2_masked))) != 0.0:
            return False

    # Constant-V, uniform-logit zero-sum softmax gradient invariant probe (reuses compiled shape).
    k_nz = k_z.at[:, :, :, 0].set(jnp.asarray(1.0, dtype=jnp.bfloat16))
    v_ones = jnp.ones_like(v)
    tb_zero = jnp.zeros((h_dim, s_dim, s_dim), dtype=tb_dtype)
    sm_all = jnp.ones((b_dim, s_dim), dtype=bool)
    o3, dq3, dk3, _dv3, db3 = run_jit(q_z, k_nz, v_ones, tb_zero, sm_all, do_1)
    o3_np = np.asarray(o3.astype(jnp.float32))
    dq3_np = np.asarray(dq3.astype(jnp.float32))
    dk3_np = np.asarray(dk3.astype(jnp.float32))
    db3_np = np.asarray(db3.astype(jnp.float32))
    if not (
        np.all(np.isfinite(o3_np))
        and np.all(np.isfinite(dq3_np))
        and np.all(np.isfinite(dk3_np))
        and np.all(np.isfinite(db3_np))
    ):
        return False
    if float(np.max(np.abs(o3_np - 1.0))) > 1e-3:
        return False
    if float(np.max(np.abs(db3_np))) > 1e-6 or float(np.max(np.abs(dq3_np))) > 1e-6 or float(np.max(np.abs(dk3_np))) > 1e-6:
        return False
    return True


def qualify_tpu_tri_attn_mode(
    mode: str,
    *,
    block_size: int = 128,
    bias_dtype: jnp.dtype = jnp.bfloat16,
    head_dim: int = 32,
    lhs_orient: int | str | None = None,
    bwd_b_f32_cache: bool | None = None,
    pallas_block_b: int | None = None,
    pallas_fwd_block_b: int | None = None,
    pallas_bwd_block_b: int | None = None,
    core_v2: bool | None = None,
) -> bool:
    """Independently qualify one TPU triangle-attention mode.

    Each ``(mode, block_size, bias_dtype, head_dim, lhs_orient, bwd_b_f32_cache,
    pallas_fwd_block_b, pallas_bwd_block_b, core_version, device_kind, jax,
    libtpu)`` entry is cached separately so distinct resolved plans, core
    versions, and modes never mask each other.
    """
    raw_mode = str(mode).strip().lower()
    canonical = _CANONICAL_MODE_MAP.get(raw_mode)
    if canonical is None:
        raise ValueError(
            f"Unknown TPU triangle-attention mode {mode!r}; expected one of "
            f"{sorted(_MODE_TO_IMPL.keys())}"
        )
    if not _is_tpu():
        return False
    bs = _tiled_block_size(block_size)
    tb_dtype = jnp.dtype(bias_dtype)
    d_dim = int(head_dim)
    eff_core_version = (
        _resolve_core_version(core_v2)
        if canonical in ("all_h_1pass", "per_head_1pass")
        else "v1"
    )
    eff_core_v2 = eff_core_version == "v1.5"
    eff_orient, eff_cache, eff_fwd_bb, eff_bwd_bb = _resolve_qualify_1pass_opts(
        canonical,
        d_dim,
        tb_dtype,
        lhs_orient=lhs_orient,
        bwd_b_f32_cache=bwd_b_f32_cache,
        pallas_block_b=pallas_block_b,
        pallas_fwd_block_b=pallas_fwd_block_b,
        pallas_bwd_block_b=pallas_bwd_block_b,
        core_v2=eff_core_v2,
    )
    key = _mode_cache_key(
        canonical,
        bs,
        tb_dtype,
        d_dim,
        lhs_orient=eff_orient,
        bwd_b_f32_cache=eff_cache,
        pallas_fwd_block_b=eff_fwd_bb,
        pallas_bwd_block_b=eff_bwd_bb,
        core_version=eff_core_version,
    )
    with _SELFTEST_LOCK:
        if key in _SELFTEST_CACHE:
            return _SELFTEST_CACHE[key]
        # The two tiled kernels have different qualification probes.
        namespace = f"tri_attn_tiled_{bs}" if canonical == "tiled_3pass" else "tri_attn"
        disk_key = _disk_qual_key(
            namespace,
            (
                canonical,
                d_dim,
                str(tb_dtype),
                eff_orient,
                eff_cache,
                eff_fwd_bb,
                eff_bwd_bb,
                eff_core_version,
            ),
        )
        if disk_key is not None:
            cached = _tpu.read_tpu_qual_cache(disk_key)
            if cached is not None:
                _SELFTEST_CACHE[key] = cached
                return cached
        tracing = _in_non_eval_trace()
        if tracing:
            warnings.warn(
                f"qualify_tpu_tri_attn_mode(mode={canonical!r}) invoked during JAX tracing; "
                "call eagerly outside jit/vjp to avoid private eval-trace fallback.",
                RuntimeWarning,
            )
        ctx = _top_level_eval_ctx() if tracing else contextlib.nullcontext()
        tok = _CORE_V2_OVERRIDE_CTX.set(eff_core_v2)
        try:
            with ctx:
                ok = bool(
                    _qualify_single_tri_attn_mode(
                        canonical,
                        block_size=bs,
                        bias_dtype=tb_dtype,
                        head_dim=d_dim,
                        lhs_orient=eff_orient,
                        bwd_b_f32_cache=eff_cache,
                        pallas_fwd_block_b=eff_fwd_bb,
                        pallas_bwd_block_b=eff_bwd_bb,
                    )
                )
        except Exception as exc:
            warnings.warn(
                f"Pallas TPU triangle attention qualification failed "
                f"(mode={canonical!r}, core_version={eff_core_version!r}, block_size={bs}, "
                f"bias_dtype={tb_dtype}, head_dim={d_dim}, lhs_orient={eff_orient}, "
                f"bwd_b_f32_cache={eff_cache}, pallas_fwd_block_b={eff_fwd_bb}, "
                f"pallas_bwd_block_b={eff_bwd_bb}): {exc}",
                RuntimeWarning,
            )
            _SELFTEST_CACHE[key] = False
            return False
        finally:
            _CORE_V2_OVERRIDE_CTX.reset(tok)
        # A compiler/runtime exception is not a reproducible numerical verdict.
        if disk_key is not None:
            _tpu.write_tpu_qual_cache(disk_key, ok)
        _SELFTEST_CACHE[key] = ok
        return ok


def qualify_tpu_tri_attn_for_plan(
    plan: Mapping,
    *,
    bias_dtype: jnp.dtype = jnp.bfloat16,
) -> bool:
    """Qualify the exact resolved configuration of ``plan``.

    Unlike aggregate ``qualify_tpu_tri_attn()``, this checks only the resolved
    plan target (including ``core_version``, ``lhs_orient``, ``bwd_b_f32_cache``,
    ``pallas_fwd_block_b``, and ``pallas_bwd_block_b``) so a failing
    ``tiled_3pass`` or distinct 1-pass config never masks another.
    """
    mode = str(plan["mode"])
    bs = int(plan["block_q"]) if mode == "tiled_3pass" else 128
    d_dim = int(plan["head_dim"])
    fwd_bb = (
        int(plan["pallas_fwd_block_b"])
        if "pallas_fwd_block_b" in plan
        else (int(plan["pallas_block_b"]) if "pallas_block_b" in plan else None)
    )
    bwd_bb = (
        int(plan["pallas_bwd_block_b"])
        if "pallas_bwd_block_b" in plan
        else (int(plan["pallas_block_b"]) if "pallas_block_b" in plan else None)
    )
    plan_core_v2 = (
        (str(plan["core_version"]) == "v1.5") if "core_version" in plan else None
    )
    return qualify_tpu_tri_attn_mode(
        mode,
        block_size=bs,
        bias_dtype=bias_dtype,
        head_dim=d_dim,
        lhs_orient=int(plan["lhs_orient"]) if "lhs_orient" in plan else None,
        bwd_b_f32_cache=bool(plan["bwd_b_f32_cache"]) if "bwd_b_f32_cache" in plan else None,
        pallas_fwd_block_b=fwd_bb,
        pallas_bwd_block_b=bwd_bb,
        core_v2=plan_core_v2,
    )


def _eager_tri_attn_variants(mode: str, mxu_size: int) -> tuple[tuple[int | None, int | None], ...]:
    """Cover the v6e+ all-head plans that the short qualification probe cannot infer."""
    if mode != "all_h_1pass" or mxu_size < 256:
        return ((None, None),)
    lhs = _parse_lhs_orient_request()
    fwd, _ = _parse_pallas_block_b_requests()
    orientations = (0, 2) if lhs == "auto" else (int(lhs),)
    blocks = (
        (_DEFAULT_PALLAS_FWD_BLOCK_B_AUTO, _DEFAULT_PALLAS_FWD_BLOCK_B_V6E_LONG)
        if fwd == "auto" else (int(fwd),)
    )
    return tuple((orient, block) for block in blocks for orient in orientations)


def qualify_tpu_tri_attn(
    req: str | None = None,
    *,
    block_size: int | None = None,
    bias_dtype: jnp.dtype = jnp.bfloat16,
    head_dim: int | None = None,
    require_all: bool = True,
) -> bool:
    """Eagerly qualify relevant Pallas Mosaic TPU attention modes independently.

    When ``head_dim`` is ``None``, qualifies both ``D=32`` and ``D=16`` (the two
    head dimensions present in AF2 Evoformer/MSA attention) and includes
    ``bchunk`` for ``"auto"`` requests. For per-plan gating that never lets one
    failing mode disable another, prefer ``qualify_tpu_tri_attn_for_plan(plan)``;
    for startup availability checks where any passing mode keeps per-plan Pallas
    eligible, pass ``require_all=False``.
    """
    if not _is_tpu():
        return False
    eff_req = _requested_impl_env() if req is None else (str(req).strip().lower() or "auto")
    if eff_req in _FALLBACK_ENV_IMPLS:
        return False
    mxu_size = _get_tpu_hw()[1]
    bs = _tiled_block_size(block_size, mxu_size=mxu_size)
    head_dims = (32, 16) if head_dim is None else (int(head_dim),)
    requested_mode = _CANONICAL_MODE_MAP.get(eff_req)
    modes = (requested_mode,) if requested_mode else tuple(_MODE_TO_IMPL)
    # Populate every key before applying all/any so tracing never has to
    # qualify a later variant just because an earlier one passed or failed.
    results = [
        qualify_tpu_tri_attn_mode(
            m,
            block_size=(bs if m == "tiled_3pass" else 128),
            bias_dtype=bias_dtype,
            head_dim=d_dim,
            lhs_orient=orient,
            pallas_fwd_block_b=fwd_bb,
        )
        for m in modes
        for orient, fwd_bb in _eager_tri_attn_variants(m, mxu_size)
        for d_dim in head_dims
    ]
    return all(results) if require_all else any(results)


def tpu_tri_attn_selftest_ok() -> bool:
    """Return cached qualification status for Pallas Mosaic TPU attention."""
    return qualify_tpu_tri_attn()
