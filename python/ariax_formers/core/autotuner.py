# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Persistent auto-tuner, weight-stationary B>1 multi-binder batcher, and
L=2048..4096 big-mode streaming VRAM planner for ``ariax-formers``.

Zero CUDA/JAX/PyTorch imports required at import time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from ariax_formers.core.env import cache_root

_GIB = 1 << 30
_MIB = 1 << 20
_ALIGN_BYTES = 256
_AUTOTUNE_SCHEMA = "ariax_formers.autotune.v1"
_DEFAULT_AUTOTUNE_FILENAME = "autotune_v1.json"


def _align256(n: int) -> int:
    return (int(n) + (_ALIGN_BYTES - 1)) & ~(_ALIGN_BYTES - 1)


def pad_to_bucket(length: int, bucket_size: int = 16) -> int:
    """Round sequence length up to a Blackwell-friendly multiple of *bucket_size*."""
    if length <= 0:
        raise ValueError(f"length must be > 0, got {length}")
    if bucket_size <= 0:
        raise ValueError(f"bucket_size must be > 0, got {bucket_size}")
    return ((int(length) + int(bucket_size) - 1) // int(bucket_size)) * int(bucket_size)


# ============================================================================
# 1. Persistent Auto-Tuner (AfmAutoTuner)
# ============================================================================

@dataclass(frozen=True)
class AutoTuneKey:
    """Cache key uniquely identifying a tuned kernel configuration."""

    gpu_name: str
    arch_id: int
    core_digest: str
    op_name: str
    L_bucket: int
    C_z: int
    N_msa: int = 0

    def to_str(self) -> str:
        gpu = self.gpu_name.strip().replace("|", "_")
        digest = self.core_digest.strip().replace("|", "_")
        op = self.op_name.strip().replace("|", "_")
        return f"{gpu}|{int(self.arch_id)}|{digest}|{op}|{int(self.L_bucket)}|{int(self.C_z)}|{int(self.N_msa)}"

    @classmethod
    def from_str(cls, raw: str) -> AutoTuneKey:
        parts = raw.split("|")
        if len(parts) != 7:
            raise ValueError(f"Malformed AutoTuneKey string: {raw!r}")
        return cls(
            gpu_name=parts[0],
            arch_id=int(parts[1]),
            core_digest=parts[2],
            op_name=parts[3],
            L_bucket=int(parts[4]),
            C_z=int(parts[5]),
            N_msa=int(parts[6]),
        )


@dataclass(frozen=True)
class AutoTuneEntry:
    """Persisted optimal tile, precision, and tape decision for one AutoTuneKey."""

    tile_m: int
    tile_n: int
    tile_k: int
    num_warps: int = 4
    precision: str = "bf16"
    tape_tier: int = 0
    k_ckpt: int = 0
    t_chunk: int = 0
    latency_ms: float = 0.0
    tflops: float = 0.0
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AutoTuneEntry:
        return cls(
            tile_m=int(data["tile_m"]),
            tile_n=int(data["tile_n"]),
            tile_k=int(data["tile_k"]),
            num_warps=int(data.get("num_warps", 4)),
            precision=str(data.get("precision", "bf16")),
            tape_tier=int(data.get("tape_tier", 0)),
            k_ckpt=int(data.get("k_ckpt", 0)),
            t_chunk=int(data.get("t_chunk", 0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            tflops=float(data.get("tflops", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


class AfmAutoTuner:
    """Thread-safe, atomically persisted kernel auto-tuning cache.

    Default cache location: ``~/.cache/ariax_formers/autotune_v1.json``
    (respecting ``AFM_CACHE_DIR`` / ``XDG_CACHE_HOME`` via ``cache_root()``).
    Cache hits are pure in-memory dictionary lookups with zero disk I/O.
    """

    def __init__(self, cache_path: str | Path | None = None) -> None:
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else Path(cache_root()) / _DEFAULT_AUTOTUNE_FILENAME
        )
        self._lock = threading.RLock()
        self._entries: dict[str, AutoTuneEntry] = {}
        self._loaded = False
        self._dirty = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._load_locked()
            self._loaded = True

    def _load_locked(self) -> None:
        self._entries = {}
        if not self.cache_path.is_file():
            return
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # Fail open on corrupt cache rather than crashing inference.
            return
        if not isinstance(payload, Mapping) or payload.get("schema") != _AUTOTUNE_SCHEMA:
            return
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, Mapping):
            return
        for k, v in raw_entries.items():
            if not isinstance(k, str) or not isinstance(v, Mapping):
                continue
            try:
                self._entries[k] = AutoTuneEntry.from_dict(v)
            except (KeyError, TypeError, ValueError):
                continue

    def get(self, key: AutoTuneKey) -> AutoTuneEntry | None:
        """Return cached decision in O(1) with zero disk I/O after first load."""
        self._ensure_loaded()
        return self._entries.get(key.to_str())

    def put(self, key: AutoTuneKey, entry: AutoTuneEntry, *, persist: bool = True) -> None:
        """Insert or update an entry; atomically persists when *persist* is True."""
        self._ensure_loaded()
        with self._lock:
            self._entries[key.to_str()] = entry
            self._dirty = True
            if persist:
                self._flush_locked()

    def flush(self) -> None:
        """Atomically persist all in-memory entries to disk."""
        self._ensure_loaded()
        with self._lock:
            if self._dirty or not self.cache_path.is_file():
                self._flush_locked()

    def _flush_locked(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.cache_path.with_suffix(self.cache_path.suffix + ".lock")
        payload = {
            "schema": _AUTOTUNE_SCHEMA,
            "updated_at": time.time(),
            "entries": {k: self._entries[k].to_dict() for k in sorted(self._entries)},
        }
        encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        with lock_path.open("a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{self.cache_path.name}.",
                    suffix=".tmp",
                    dir=str(self.cache_path.parent),
                )
                try:
                    with os.fdopen(fd, "wb") as tmp_fh:
                        tmp_fh.write(encoded)
                        tmp_fh.flush()
                        os.fsync(tmp_fh.fileno())
                    os.replace(tmp_name, self.cache_path)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        self._dirty = False

    def clear(self, *, remove_file: bool = False) -> None:
        """Clear in-memory entries and optionally delete the backing JSON file."""
        with self._lock:
            self._entries.clear()
            self._loaded = True
            self._dirty = False
            if remove_file and self.cache_path.exists():
                try:
                    self.cache_path.unlink()
                except OSError:
                    pass

    def __len__(self) -> int:
        self._ensure_loaded()
        return len(self._entries)

    def benchmark_and_select(
        self,
        key: AutoTuneKey,
        candidates: Sequence[AutoTuneEntry],
        bench_fn: Callable[[AutoTuneEntry], float],
        *,
        warmup: int = 1,
        repeats: int = 3,
        force_retune: bool = False,
        persist: bool = True,
    ) -> AutoTuneEntry:
        """Return cached best config or benchmark *candidates* and persist winner.

        ``bench_fn(candidate)`` must return measured latency in milliseconds (> 0).
        """
        if not force_retune:
            cached = self.get(key)
            if cached is not None:
                return cached
        if not candidates:
            raise ValueError("candidates must be non-empty")
        if repeats <= 0:
            raise ValueError(f"repeats must be > 0, got {repeats}")
        best_cand: AutoTuneEntry | None = None
        best_lat = math.inf
        for cand in candidates:
            for _ in range(max(0, warmup)):
                bench_fn(cand)
            samples = [float(bench_fn(cand)) for _ in range(repeats)]
            samples.sort()
            median_ms = samples[len(samples) // 2]
            if not math.isfinite(median_ms) or median_ms <= 0.0:
                continue
            if median_ms < best_lat:
                best_lat = median_ms
                best_cand = AutoTuneEntry(
                    tile_m=cand.tile_m,
                    tile_n=cand.tile_n,
                    tile_k=cand.tile_k,
                    num_warps=cand.num_warps,
                    precision=cand.precision,
                    tape_tier=cand.tape_tier,
                    k_ckpt=cand.k_ckpt,
                    t_chunk=cand.t_chunk,
                    latency_ms=median_ms,
                    tflops=cand.tflops,
                    updated_at=time.time(),
                    metadata=dict(cand.metadata),
                )
        if best_cand is None:
            raise RuntimeError(f"All auto-tune candidates failed or returned invalid latency for {key.to_str()}")
        self.put(key, best_cand, persist=persist)
        return best_cand


# ============================================================================
# 2. Weight-Stationary B>1 Multi-Binder Batcher (MultiBinderBatchScheduler)
# ============================================================================

@dataclass(frozen=True)
class BinderCandidate:
    """Single candidate binder paired with a target protein/complex."""

    candidate_id: str
    target_hash: str
    binder_seq: str
    target_len: int
    binder_len: int
    msa_depth: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_len(self) -> int:
        return int(self.target_len) + int(self.binder_len)


@dataclass(frozen=True)
class BatchBucketKey:
    """Grouping key ensuring shared target/MSA features and uniform CUDA Graph shape."""

    target_hash: str
    L_bucket: int
    msa_depth: int


@dataclass(frozen=True)
class BinderBatch:
    """Length-bucketed multi-binder diffusion batch sharing one target trunk pass."""

    target_hash: str
    L_bucket: int
    msa_depth: int
    candidates: tuple[BinderCandidate, ...]
    b_samples: int
    padded_lengths: tuple[int, ...]
    share_target_features: bool
    cuda_graph_key: tuple[str, int, int]
    estimated_diffusion_speedup: float

    @property
    def bucket_key(self) -> BatchBucketKey:
        return BatchBucketKey(self.target_hash, self.L_bucket, self.msa_depth)


def estimate_screening_speedup(
    num_candidates: int,
    *,
    b_samples: int,
    target_frac: float = 0.65,
    diffusion_batch_eff: float = 0.85,
) -> float:
    """Estimate end-to-end screening speedup from shared-target reuse + batched diffusion.

    Baseline runs full ``target + diffusion`` independently for each candidate (cost = ``N``).
    Weight-stationary batching runs target trunk ONCE and batches diffusion at ``b_samples``:
    ``cost = target_frac + (1 - target_frac) * N / (b_samples * diffusion_batch_eff)``.
    For typical 96 GB Blackwell runs (e.g. ``N=16, B=16``), yields ~15x;
    for larger ``N=64, B=32`` libraries without memory-bandwidth throttling,
    the ideal analytical ceiling scales higher toward ``N / target_frac``.
    """
    n = max(1, int(num_candidates))
    b = max(1, int(b_samples))
    tf = min(0.95, max(0.0, float(target_frac)))
    eff = min(1.0, max(0.1, float(diffusion_batch_eff)))
    baseline_cost = float(n)
    batched_cost = tf + (1.0 - tf) * (float(n) / (float(b) * eff))
    return baseline_cost / max(1e-9, batched_cost)


class MultiBinderBatchScheduler:
    """Groups binder candidates by ``(target_hash, L_bucket, msa_depth)`` for
    weight-stationary target reuse and length-bucketed ``B>1`` diffusion execution.
    """

    def __init__(
        self,
        *,
        bucket_size: int = 16,
        min_b_samples: int = 5,
        max_b_samples: int = 64,
        pad_batch_to: int | None = None,
    ) -> None:
        if bucket_size <= 0:
            raise ValueError(f"bucket_size must be > 0, got {bucket_size}")
        if min_b_samples <= 0:
            raise ValueError(f"min_b_samples must be > 0, got {min_b_samples}")
        if max_b_samples < min_b_samples or max_b_samples > 64:
            raise ValueError(
                f"max_b_samples must be in [min_b_samples={min_b_samples}, 64], got {max_b_samples}"
            )
        if pad_batch_to is not None and (pad_batch_to <= 0 or pad_batch_to > max_b_samples):
            raise ValueError(
                f"pad_batch_to must be in [1, max_b_samples={max_b_samples}], got {pad_batch_to}"
            )
        self.bucket_size = int(bucket_size)
        self.min_b_samples = int(min_b_samples)
        self.max_b_samples = int(max_b_samples)
        self.pad_batch_to = int(pad_batch_to) if pad_batch_to is not None else None

    def _bucket_for(self, cand: BinderCandidate) -> BatchBucketKey:
        if cand.target_len <= 0 or cand.binder_len <= 0:
            raise ValueError(
                f"Candidate {cand.candidate_id!r} must have positive target_len and binder_len"
            )
        return BatchBucketKey(
            target_hash=cand.target_hash,
            L_bucket=pad_to_bucket(cand.total_len, self.bucket_size),
            msa_depth=int(cand.msa_depth),
        )

    def schedule(self, candidates: Sequence[BinderCandidate]) -> list[BinderBatch]:
        """Group candidates into deterministic length-bucketed ``B>1`` batches."""
        if not candidates:
            return []
        groups: dict[BatchBucketKey, list[BinderCandidate]] = {}
        for cand in candidates:
            bkey = self._bucket_for(cand)
            groups.setdefault(bkey, []).append(cand)

        # Deterministic priority: largest shared-target groups first, then key tuple.
        ordered_keys = sorted(
            groups.keys(),
            key=lambda k: (-len(groups[k]), k.target_hash, k.L_bucket, k.msa_depth),
        )
        batches: list[BinderBatch] = []
        for bkey in ordered_keys:
            members = sorted(groups[bkey], key=lambda c: (c.total_len, c.candidate_id))
            total_group = len(members)
            for start in range(0, total_group, self.max_b_samples):
                chunk = tuple(members[start : start + self.max_b_samples])
                raw_b = len(chunk)
                b_eff = raw_b
                if self.pad_batch_to is not None:
                    b_eff = min(self.max_b_samples, max(raw_b, pad_to_bucket(raw_b, self.pad_batch_to)))
                # Share target features whenever >= 2 candidates share the target trunk pass.
                speedup = estimate_screening_speedup(
                    total_group,
                    b_samples=max(1, min(total_group, self.max_b_samples)),
                )
                batches.append(
                    BinderBatch(
                        target_hash=bkey.target_hash,
                        L_bucket=bkey.L_bucket,
                        msa_depth=bkey.msa_depth,
                        candidates=chunk,
                        b_samples=b_eff,
                        padded_lengths=tuple(bkey.L_bucket for _ in chunk),
                        share_target_features=(total_group >= 2),
                        cuda_graph_key=(bkey.target_hash, bkey.L_bucket, b_eff),
                        estimated_diffusion_speedup=speedup,
                    )
                )
        return batches

    def execute(
        self,
        candidates: Sequence[BinderCandidate],
        compute_target_fn: Callable[[str, int, int, BinderCandidate], Any],
        run_diffusion_batch_fn: Callable[[Any, BinderBatch, Any], Any],
        *,
        graph_cache: dict[tuple[str, int, int], Any] | None = None,
    ) -> dict[str, Any]:
        """Compute shared target/MSA features once per bucket and run batched diffusion."""
        batches = self.schedule(candidates)
        target_cache: dict[BatchBucketKey, Any] = {}
        graphs = graph_cache if graph_cache is not None else {}
        results: list[Any] = []
        unique_target_calls = 0

        for batch in batches:
            bkey = batch.bucket_key
            if bkey not in target_cache:
                target_cache[bkey] = compute_target_fn(
                    batch.target_hash,
                    batch.L_bucket,
                    batch.msa_depth,
                    batch.candidates[0],
                )
                unique_target_calls += 1
            graph_handle = graphs.get(batch.cuda_graph_key)
            out = run_diffusion_batch_fn(target_cache[bkey], batch, graph_handle)
            if isinstance(out, tuple) and len(out) == 2 and batch.cuda_graph_key not in graphs:
                batch_out, new_graph = out
                graphs[batch.cuda_graph_key] = new_graph
                results.append(batch_out)
            else:
                results.append(out)

        total_cands = len(candidates)
        return {
            "batches": batches,
            "outputs": results,
            "graph_keys": sorted(graphs.keys()),
            "stats": {
                "total_candidates": total_cands,
                "unique_target_calls": unique_target_calls,
                "num_batches": len(batches),
                "target_reuse_ratio": (
                    float(total_cands) / float(unique_target_calls) if unique_target_calls else 0.0
                ),
            },
        }


# ============================================================================
# 3. L=2048..4096 Big-Mode Streaming Memory Planner
# ============================================================================

@dataclass(frozen=True)
class BigModePlan:
    """Analytical VRAM plan preventing OOM on long-sequence trunks (L=2048..4096)."""

    L: int
    C_z: int
    num_blocks: int
    training: bool
    budget_bytes: int
    usable_budget_bytes: int
    # Exact pair-state accounting.
    pair_bf16_bytes: int
    pair_payload_bytes: int
    pair_scale_bytes: int
    pair_state_bytes: int
    resident_pair_bytes: int
    compressed_pair_e4m3: bool
    compressed_savings_bytes: int
    # Auxiliary / transient / checkpoint accounting.
    single_msa_bytes: int
    t_chunk: int
    transient_scratch_bytes: int
    k_ckpt: int
    num_ckpt_slots: int
    ckpt_bytes: int
    fixed_overhead_bytes: int
    total_estimated_bytes: int
    headroom_remaining_bytes: int
    # Verdict.
    feasible: bool
    verdict: str
    recommended_e4m3: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pair_bytes_exact(
    seq_len: int,
    c_z: int,
    *,
    compressed_e4m3: bool,
) -> tuple[int, int, int, int]:
    """Return ``(bf16_bytes, payload_bytes, scale_bytes, total_state_bytes)``."""
    elems = int(seq_len) * int(seq_len) * int(c_z)
    bf16_bytes = elems * 2
    if not compressed_e4m3:
        return bf16_bytes, bf16_bytes, 0, bf16_bytes
    payload_bytes = elems  # Exact 50% cut vs BF16 (1 byte E4M3 per element).
    scale_groups = math.ceil(int(c_z) / 32)
    scale_bytes = int(seq_len) * int(seq_len) * scale_groups  # 1 byte UE8M0 per 32 elements.
    return bf16_bytes, payload_bytes, scale_bytes, payload_bytes + scale_bytes


def _qkvg_scratch_bytes(seq_len: int, c_z: int, t_chunk: int, n_heads_tri: int) -> int:
    """Transient chunked TriangleAttention QKVG + FP32 score-row scratch (256B-aligned)."""
    qkvg = 4 * int(t_chunk) * int(seq_len) * int(c_z) * 2  # BF16 Q, K, V, G for T_chunk rows
    logits = int(t_chunk) * int(seq_len) * max(1, int(n_heads_tri)) * 4  # FP32 scores/stats tile
    return _align256(qkvg + logits)


def _candidate_t_chunks(seq_len: int) -> list[int]:
    tiles = [2048, 1024, 512, 256, 128, 64, 32, 16]
    out: list[int] = []
    for t in tiles:
        if t <= seq_len:
            out.append(t)
    if not out:
        out.append(max(1, int(seq_len)))
    elif out[-1] != 1 and seq_len < 16:
        out.append(1)
    return out


def _candidate_k_ckpts(num_blocks: int) -> list[int]:
    base = [1, 2, 4, 6, 8, 12, 16, 24, 48]
    out = [k for k in base if k <= num_blocks]
    if not out or out[-1] != num_blocks:
        out.append(int(num_blocks))
    return out


def plan_big_mode_execution(
    *,
    L: int,
    C_z: int,
    budget_bytes: int,
    num_blocks: int = 48,
    training: bool = False,
    compressed_pair_e4m3: bool | None = False,
    c_s: int = 384,
    n_msa: int = 0,
    c_m: int = 0,
    b_samples: int = 1,
    n_heads_tri: int = 4,
    num_pair_buffers: int = 2,
    headroom_bytes: int = 2 * _GIB,
    reserve_weights_bytes: int = 512 * _MIB,
    reserve_runtime_bytes: int = 2 * _GIB,
    scratch_budget_bytes: int | None = None,
) -> BigModePlan:
    """Compute an exact streaming execution plan for ``L in [2048..4096]`` trunks.

    Key exact checks:
      - ``L=4096, C_z=256, BF16`` -> single pair tensor = ``8 GiB`` (8,589,934,592 B).
      - ``L=4096, C_z=256, E4M3+UE8M0`` -> ``4 GiB`` payload (50% cut) + ``128 MiB`` scales.
      - ``L=2048, C_z=256, BF16`` -> single pair tensor = ``2 GiB``.
      - ``L=2048, C_z=128, BF16`` -> single pair tensor = ``1 GiB``.
      - ``L=4096, C_z=128, BF16`` -> single pair tensor = ``4 GiB``.

    Passing ``compressed_pair_e4m3=None`` enables automatic fallback from BF16 to
    E4M3+UE8M0 when BF16 exceeds *budget_bytes*.
    """
    seq_len = int(L)
    cz = int(C_z)
    nb = int(num_blocks)
    if seq_len <= 0:
        raise ValueError(f"L must be > 0, got {L}")
    if cz not in (64, 128, 256):
        raise ValueError(f"C_z must be in {{64, 128, 256}}, got {C_z}")
    if nb <= 0 or nb > 64:
        raise ValueError(f"num_blocks must be in [1, 64], got {num_blocks}")
    if budget_bytes <= 0:
        raise ValueError(f"budget_bytes must be > 0, got {budget_bytes}")
    if num_pair_buffers <= 0:
        raise ValueError(f"num_pair_buffers must be >= 1, got {num_pair_buffers}")
    if headroom_bytes < 0 or reserve_weights_bytes < 0 or reserve_runtime_bytes < 0:
        raise ValueError("headroom and reserve byte counts must be non-negative")

    usable_budget = int(budget_bytes) - int(headroom_bytes)
    fixed_overhead = int(reserve_weights_bytes) + int(reserve_runtime_bytes)
    single_bytes = int(b_samples) * seq_len * max(0, int(c_s)) * 2 * 2  # ping-pong
    msa_bytes = max(0, int(n_msa)) * seq_len * max(0, int(c_m)) * 2 * 2  # ping-pong
    single_msa_bytes = _align256(single_bytes + msa_bytes)

    def _try_plan(use_e4m3: bool) -> BigModePlan:
        bf16_b, payload_b, scale_b, state_b = _pair_bytes_exact(
            seq_len, cz, compressed_e4m3=use_e4m3
        )
        resident_pair_b = int(num_pair_buffers) * state_b
        savings_b = bf16_b - state_b

        base_used = fixed_overhead + single_msa_bytes + resident_pair_b
        remaining_for_dyn = usable_budget - base_used

        eff_scratch_cap = (
            int(scratch_budget_bytes)
            if scratch_budget_bytes is not None
            else max(0, remaining_for_dyn if not training else remaining_for_dyn // 2)
        )

        t_candidates = _candidate_t_chunks(seq_len)
        chosen_t = t_candidates[-1]
        chosen_scratch = _qkvg_scratch_bytes(seq_len, cz, chosen_t, n_heads_tri)
        scratch_fits = chosen_scratch <= eff_scratch_cap
        for t in t_candidates:
            sc = _qkvg_scratch_bytes(seq_len, cz, t, n_heads_tri)
            if sc <= eff_scratch_cap:
                chosen_t = t
                chosen_scratch = sc
                scratch_fits = True
                break

        # If training, choose smallest k_ckpt whose checkpoint memory fits remaining budget.
        k_ckpt = 0
        num_slots = 0
        ckpt_b = 0
        ckpt_fits = True
        if training:
            rem_for_ckpt = usable_budget - (base_used + chosen_scratch)
            # Re-try smallest T_chunk if training scratch squeeze prevents even max k_ckpt.
            best_k_candidates = _candidate_k_ckpts(nb)
            slot_bytes = state_b + _align256(int(b_samples) * seq_len * max(0, int(c_s)) * 2)
            ckpt_fits = False
            for k in best_k_candidates:
                slots = math.ceil(nb / k)
                cb = slots * slot_bytes
                if cb <= rem_for_ckpt:
                    k_ckpt = k
                    num_slots = slots
                    ckpt_b = cb
                    ckpt_fits = True
                    break
            if not ckpt_fits:
                # Try minimizing scratch tile to free room for sparse checkpoints.
                min_t = t_candidates[-1]
                min_sc = _qkvg_scratch_bytes(seq_len, cz, min_t, n_heads_tri)
                rem_min = usable_budget - (base_used + min_sc)
                for k in best_k_candidates:
                    slots = math.ceil(nb / k)
                    cb = slots * slot_bytes
                    if cb <= rem_min:
                        chosen_t = min_t
                        chosen_scratch = min_sc
                        scratch_fits = (
                            scratch_budget_bytes is None or min_sc <= int(scratch_budget_bytes)
                        )
                        k_ckpt = k
                        num_slots = slots
                        ckpt_b = cb
                        ckpt_fits = True
                        break
                if not ckpt_fits:
                    k_ckpt = nb
                    num_slots = 1
                    ckpt_b = slot_bytes

        total_est = base_used + chosen_scratch + ckpt_b
        headroom_left = usable_budget - total_est
        feasible = (total_est <= usable_budget) and scratch_fits and ckpt_fits

        if not feasible:
            deficit_gib = (total_est - usable_budget) / float(_GIB)
            hint = (
                "enable compressed_pair_e4m3=True (cuts pair payload 50%)"
                if not use_e4m3
                else f"reduce L/C_z, shrink num_pair_buffers={num_pair_buffers}, or increase GPU VRAM by >= {max(0.0, deficit_gib):.2f} GiB"
            )
            verdict = "OOM"
            reason = (
                f"OOM: estimated {total_est / _GIB:.2f} GiB exceeds usable budget "
                f"{usable_budget / _GIB:.2f} GiB (pair={state_b / _GIB:.2f} GiB x{num_pair_buffers}, "
                f"T_chunk={chosen_t}, k_ckpt={k_ckpt}); {hint}."
            )
        elif training:
            verdict = "OK_CKPT"
            reason = (
                f"Feasible with sparse checkpointing (k_ckpt={k_ckpt}, slots={num_slots}, "
                f"T_chunk={chosen_t}, e4m3={use_e4m3})."
            )
        elif use_e4m3:
            verdict = "OK_COMPRESSED"
            reason = (
                f"Feasible with E4M3+UE8M0 compressed pair state "
                f"(saved {savings_b / _GIB:.2f} GiB/buffer, T_chunk={chosen_t})."
            )
        elif chosen_t < seq_len:
            verdict = "OK_CHUNKED"
            reason = f"Feasible with chunked QKVG streaming (T_chunk={chosen_t})."
        else:
            verdict = "OK"
            reason = f"Feasible unchunked BF16 (T_chunk={chosen_t})."

        return BigModePlan(
            L=seq_len,
            C_z=cz,
            num_blocks=nb,
            training=bool(training),
            budget_bytes=int(budget_bytes),
            usable_budget_bytes=usable_budget,
            pair_bf16_bytes=bf16_b,
            pair_payload_bytes=payload_b,
            pair_scale_bytes=scale_b,
            pair_state_bytes=state_b,
            resident_pair_bytes=resident_pair_b,
            compressed_pair_e4m3=use_e4m3,
            compressed_savings_bytes=savings_b,
            single_msa_bytes=single_msa_bytes,
            t_chunk=chosen_t,
            transient_scratch_bytes=chosen_scratch,
            k_ckpt=k_ckpt,
            num_ckpt_slots=num_slots,
            ckpt_bytes=ckpt_b,
            fixed_overhead_bytes=fixed_overhead,
            total_estimated_bytes=total_est,
            headroom_remaining_bytes=headroom_left,
            feasible=feasible,
            verdict=verdict,
            recommended_e4m3=(not use_e4m3 and not feasible),
            reason=reason,
        )

    if compressed_pair_e4m3 is None:
        bf16_plan = _try_plan(False)
        if bf16_plan.feasible:
            return bf16_plan
        e4m3_plan = _try_plan(True)
        return e4m3_plan
    return _try_plan(bool(compressed_pair_e4m3))


__all__ = [
    "AfmAutoTuner",
    "AutoTuneEntry",
    "AutoTuneKey",
    "BatchBucketKey",
    "BigModePlan",
    "BinderBatch",
    "BinderCandidate",
    "MultiBinderBatchScheduler",
    "estimate_screening_speedup",
    "pad_to_bucket",
    "plan_big_mode_execution",
]
