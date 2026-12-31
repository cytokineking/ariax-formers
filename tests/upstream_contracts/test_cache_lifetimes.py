# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Suite 4: 20-step denoising cache-lifetime tests for ``PairBiasHoistCache``."""
from __future__ import annotations

import gc

import torch

from ariax_formers.torch.diffusion_graph import PairBiasHoistCache, make_pair_epoch


class _MockDenoiserOwner:
    """Weakref-able mock denoiser instance representing a single model."""


def test_20_step_tracked_z_hits_19_of_20_with_zero_invalidations() -> None:
    cache = PairBiasHoistCache(max_entries=8)
    owner = _MockDenoiserOwner()
    # FP32 upstream z in Protenix enable_efficient_fusion=True layout [B, C_z, L, L].
    z_fp32 = torch.randn(1, 16, 12, 12, dtype=torch.float32)
    compute_calls = 0

    def _compute() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal compute_calls
        compute_calls += 1
        return (z_fp32.to(torch.bfloat16).contiguous(), torch.empty(0))

    for _step in range(20):
        _ = cache.get_or_compute_token_bias(owner, z_fp32, _compute, n_blocks=2, h_s=4)

    stats = cache.stats()
    assert compute_calls == 1
    assert stats["misses"] == 1
    assert stats["hits"] == 19
    assert stats["invalidations"] == 0


def test_20_step_inference_mode_with_generation_token_hits_19_of_20() -> None:
    """Under torch.inference_mode(), explicit rollout generation enables safe 19/20 hoist hits."""
    cache = PairBiasHoistCache(max_entries=8)
    owner = _MockDenoiserOwner()
    compute_calls = 0

    with torch.inference_mode():
        z_fp32 = torch.randn(1, 16, 12, 12, dtype=torch.float32)

        def _compute_inf() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal compute_calls
            compute_calls += 1
            return (z_fp32.clone(), torch.empty(0))

        for _step in range(20):
            # Passing stable root z + explicit rollout generation avoids versionless misses.
            _ = cache.get_or_compute_token_bias(
                owner,
                z_fp32,
                _compute_inf,
                n_blocks=2,
                h_s=4,
                generation="rollout_0",
            )

    stats = cache.stats()
    assert compute_calls == 1
    assert stats["misses"] == 1
    assert stats["hits"] == 19
    assert stats["invalidations"] == 0


def test_20_step_inference_mode_without_generation_fails_closed_safely() -> None:
    """Documents ef24bed contract: versionless InferenceTensor without generation= never stale-replays."""
    cache = PairBiasHoistCache(max_entries=8)
    owner = _MockDenoiserOwner()
    with torch.inference_mode():
        z_inf = torch.randn(1, 16, 8, 8, dtype=torch.float32)
        assert make_pair_epoch(z_inf) is None
        for _ in range(20):
            _ = cache.get_or_compute_token_bias(
                owner, z_inf, lambda: (torch.zeros(2, 4, 8, 8), torch.empty(0)), n_blocks=2, h_s=4
            )
    stats = cache.stats()
    assert stats["misses"] == 20
    assert stats["hits"] == 0
    assert stats["entries"] == 0


def test_20_step_efficient_fusion_root_z_vs_ephemeral_transpose() -> None:
    """Keying on transformed per-step temporary thrashes; keying on root pair_z hits 19/20."""
    # Stable root pair_z (FP32 upstream) with enable_efficient_fusion=True per-step transform.
    cache_root = PairBiasHoistCache(max_entries=8)
    owner = _MockDenoiserOwner()
    z_root = torch.randn(1, 12, 12, 16, dtype=torch.float32)
    root_computes = 0
    for _ in range(20):
        # Simulate upstream clone + channels-first transpose on every denoising step.
        z_step_cf = z_root.clone().permute(0, 3, 1, 2).contiguous()
        assert z_step_cf.shape == (1, 16, 12, 12)
        def _build_root() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal root_computes
            root_computes += 1
            return (z_step_cf.clone(), torch.empty(0))
        _ = cache_root.get_or_compute_token_bias(owner, z_root, _build_root, n_blocks=2, h_s=4)

    s_root = cache_root.stats()
    assert root_computes == 1
    assert s_root["hits"] == 19
    assert s_root["misses"] == 1
    assert s_root["invalidations"] == 0

    # Contrast: keying directly on the fresh per-step temporary guarantees 0 hits.
    cache_ephemeral = PairBiasHoistCache(max_entries=8)
    eph_computes = 0
    for _ in range(5):
        z_tmp = z_root.clone().permute(0, 3, 1, 2).contiguous()
        def _build_eph() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal eph_computes
            eph_computes += 1
            return (z_tmp.clone(), torch.empty(0))
        _ = cache_ephemeral.get_or_compute_token_bias(owner, z_tmp, _build_eph, n_blocks=2, h_s=4)
    assert eph_computes == 5
    assert cache_ephemeral.stats()["hits"] == 0


def test_cache_invalidates_on_mutation_slab_mask_and_extra_bias() -> None:
    cache = PairBiasHoistCache(max_entries=8)
    owner = _MockDenoiserOwner()
    z = torch.randn(1, 8, 8, 16, dtype=torch.float32)
    slab_a = torch.randn(16, dtype=torch.float32)
    slab_b = torch.randn(16, dtype=torch.float32)
    mask_a = torch.ones(1, 8)
    mask_b = torch.zeros(1, 8)
    eb_a = torch.zeros(1, 4, 8, 8)
    eb_b = torch.ones(1, 4, 8, 8)

    def _make() -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.zeros(2, 4, 8, 8), torch.empty(0))

    cache.get_or_compute_token_bias(owner, z, _make, slab=slab_a, seq_mask=mask_a, extra_attn_bias=eb_a, n_blocks=2, h_s=4)
    cache.get_or_compute_token_bias(owner, z, _make, slab=slab_a, seq_mask=mask_a, extra_attn_bias=eb_a, n_blocks=2, h_s=4)
    assert cache.stats()["hits"] == 1
    assert cache.stats()["invalidations"] == 0

    # 1. In-place mutation of z invalidates.
    z.add_(1.0)
    cache.get_or_compute_token_bias(owner, z, _make, slab=slab_a, seq_mask=mask_a, extra_attn_bias=eb_a, n_blocks=2, h_s=4)
    assert cache.stats()["invalidations"] == 1

    # 2. Slab replacement invalidates.
    cache.get_or_compute_token_bias(owner, z, _make, slab=slab_b, seq_mask=mask_a, extra_attn_bias=eb_a, n_blocks=2, h_s=4)
    assert cache.stats()["invalidations"] == 2

    # 3. Mask change invalidates.
    cache.get_or_compute_token_bias(owner, z, _make, slab=slab_b, seq_mask=mask_b, extra_attn_bias=eb_a, n_blocks=2, h_s=4)
    assert cache.stats()["invalidations"] == 3

    # 4. Extra attention bias change invalidates.
    cache.get_or_compute_token_bias(owner, z, _make, slab=slab_b, seq_mask=mask_b, extra_attn_bias=eb_b, n_blocks=2, h_s=4)
    assert cache.stats()["invalidations"] == 4


def test_cache_eviction_budget_oversize_and_weakref_cleanup() -> None:
    # Each cached tensor: 1024 float32 elems = 4096 bytes.
    elem_bytes = 1024 * 4
    cache = PairBiasHoistCache(max_entries=2, max_bytes=elem_bytes * 2)
    owner = _MockDenoiserOwner()
    zs = [torch.randn(8, 8) for _ in range(4)]

    for i in range(3):
        cache.get_or_compute(
            owner, f"slot_{i}", zs[i], lambda: torch.zeros(1024, dtype=torch.float32)
        )
    st = cache.stats()
    assert st["evictions"] >= 1
    assert st["entries"] <= 2
    assert st["bytes"] <= elem_bytes * 2

    # Oversized entry returns computed result safely without crashing or exceeding budget.
    big = cache.get_or_compute(
        owner, "oversize", zs[3], lambda: torch.ones(4096, dtype=torch.float32)
    )
    assert big.shape == (4096,)
    assert cache.stats()["bytes"] <= elem_bytes * 2

    # Weakref owner garbage collection drops live entries to zero.
    del owner
    gc.collect()
    assert cache.stats()["entries"] == 0
    assert cache.stats()["bytes"] == 0

    # Explicit reset/clear safety.
    owner2 = _MockDenoiserOwner()
    cache.get_or_compute(owner2, "k", zs[0], lambda: torch.zeros(64, dtype=torch.float32))
    assert cache.stats()["entries"] == 1
    cache.reset(owner2)
    assert cache.stats()["entries"] == 0
    cache.clear()
    assert cache.stats()["bytes"] == 0
