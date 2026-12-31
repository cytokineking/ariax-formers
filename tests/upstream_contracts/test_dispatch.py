# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Suite 3: Trigger Hygiene and No-Silent-Decline invariants."""
from __future__ import annotations

import pytest
import torch

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core.contract import (
    bind_strict_reason,
    get_dispatch_stats,
    record_decline,
    reset_dispatch_stats,
)
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.plugins import ordered_trigger_map

from .registry import (
    SNAPSHOT_DIR,
    SnapshotHfEsmFold2DiffusionTransformer,
    load_all_snapshots,
    make_signature_callable,
)

# Triggers not directly listed in any of the 17 harvested snapshot JSONs' trigger_modules.
# Adding a brand-new trigger string to sitecustomize._STATIC_TRIGGER_NAMES without either
# (a) adding it to a harvested snapshot JSON or (b) documenting it here fails CI immediately.
# Also asserted disjoint from snapshot-covered triggers so no redundant entries remain.
_EXPLICIT_NON_CORE_TRIGGERS: frozenset[str] = frozenset(
    {
        # External / uncloned HF & Biohub ESM modules
        "esm.layers.transformer_stack",
        "esm.model.esm2",
        "esm.models.esm3",
        "esm.models.esmfold2",
        "transformers.models.esm.modeling_esm",
        "transformers.models.esm.modeling_esmfold",
        # BoltzGen & OpenFold3 secondary submodules not listed in snapshot trigger_modules
        "boltzgen.model.layers.transition",
        "boltzgen.model.layers.triangular",
        "boltzgen.model.loss.diffusion",
        "boltzgen.model.modules.encoders",
        "openfold3.core.model.layers.msa",
        # Wave 16-E ecosystem plugin secondary module triggers outside snapshot trigger_modules
        "bioemu2.biomoa.modules.transformer",
        "mol.model.mol",
        "promera2.model.model",
        "proteinfoundation.nn.local_latents_transformer_v2",
        "rf3.model.RF3_structure",
        "rfd3.model.RFD3_diffusion_module",
        "rfd3.model.layers.blocks",
        "rfd3na.model.RFD3_diffusion_module",
        "rfd3na.model.layers.blocks",
        "rfd3na.model.layers.pairformer_layers",
    }
)


def test_static_trigger_table_matches_ordered_trigger_map_exactly() -> None:
    """sitecustomize._STATIC_TRIGGER_NAMES must stay in exact 1:1 lockstep with plugins registry."""
    static_map = {k: tuple(v) for k, v in afm_hook._STATIC_TRIGGER_NAMES.items()}
    dynamic_map = {
        k: tuple(name for name, _ in pairs)
        for k, pairs in ordered_trigger_map().items()
    }
    assert static_map == dynamic_map, (
        f"Drift detected between sitecustomize._STATIC_TRIGGER_NAMES and ordered_trigger_map()!\n"
        f"  only_static={sorted(set(static_map) - set(dynamic_map))}\n"
        f"  only_dynamic={sorted(set(dynamic_map) - set(static_map))}\n"
        f"  mismatched={sorted(k for k in set(static_map) & set(dynamic_map) if static_map[k] != dynamic_map[k])}"
    )


def test_every_static_trigger_has_snapshot_or_explicit_tier2_entry() -> None:
    """Reject speculative trigger modules added without a snapshot or explicit Tier-2 tracking."""
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    covered: set[str] = set()
    for snap in snaps.values():
        covered.update(snap.trigger_modules)

    static_keys = set(afm_hook._STATIC_TRIGGER_NAMES.keys())
    unaccounted = sorted(static_keys - covered - _EXPLICIT_NON_CORE_TRIGGERS)
    assert not unaccounted, (
        "Static trigger module(s) lack both a harvested snapshot JSON and an explicit "
        f"Tier-2/JAX allowlist entry: {unaccounted}"
    )
    # Also ensure allowlist stays tidy (no stale or snapshot-covered redundant entries).
    stale_allowlist = sorted(_EXPLICIT_NON_CORE_TRIGGERS - static_keys)
    assert not stale_allowlist, f"Stale entries in _EXPLICIT_NON_CORE_TRIGGERS: {stale_allowlist}"
    redundant_allowlist = sorted(_EXPLICIT_NON_CORE_TRIGGERS & covered)
    assert not redundant_allowlist, (
        f"Redundant snapshot-covered entries in _EXPLICIT_NON_CORE_TRIGGERS: {redundant_allowlist}"
    )


def test_no_silent_decline_on_esmfold2_precomputed_bias() -> None:
    """Every detected frozen HF EsmFold2DiffusionTransformer call must dispatch OR record a reason."""
    reset_dispatch_stats()
    mod = (
        SnapshotHfEsmFold2DiffusionTransformer(c_a=128, c_s_cond=128, n_blocks=2, n_heads=4, c_z=0)
        .eval()
        .requires_grad_(False)
    )
    a = torch.randn(1, 8, 128)
    s_cond = torch.randn(1, 8, 128)
    biases = [torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)]

    handled, out = esmfold2_plugin._dispatch_esmfold2_diff_call(
        mod,
        type(mod).forward,
        (),
        {"token_hidden_states": a, "single_states": s_cond, "attention_biases": biases},
        plugin_name="esmfold2",
    )
    assert isinstance(out, torch.Tensor)
    stats = get_dispatch_stats()
    if handled:
        assert stats["total_dispatches"] > 0
    else:
        assert stats["total_declines"] > 0, (
            f"Silent decline! handled=False with stats={stats}"
        )
        for key, count in stats["declines"].items():
            assert count > 0
            reason = key.split(":", 2)[-1]
            assert reason.strip() != "", f"Empty decline reason in {key!r}"


def test_no_silent_decline_on_esmfold2_eval_with_requires_grad_params() -> None:
    reset_dispatch_stats()
    mod = SnapshotHfEsmFold2DiffusionTransformer(c_a=128, c_s_cond=128, n_blocks=2, n_heads=4, c_z=0).eval()
    a = torch.randn(1, 8, 128)
    s_cond = torch.randn(1, 8, 128)
    biases = [torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)]

    handled, _ = esmfold2_plugin._dispatch_esmfold2_diff_call(
        mod,
        type(mod).forward,
        (),
        {"token_hidden_states": a, "single_states": s_cond, "attention_biases": biases},
        plugin_name="esmfold2",
    )
    stats = get_dispatch_stats()
    assert handled or stats["total_declines"] > 0, f"Silent decline: {stats}"


def test_no_silent_decline_on_esmfold2_with_pair_bias_proj_and_list_bias() -> None:
    """Turns strictly green as soon as Track W14.5-A decouples list[Tensor] from z_lin."""
    reset_dispatch_stats()
    mod = (
        SnapshotHfEsmFold2DiffusionTransformer(c_a=128, c_s_cond=128, n_blocks=2, n_heads=4, c_z=32)
        .eval()
        .requires_grad_(False)
    )
    a = torch.randn(1, 8, 128)
    s_cond = torch.randn(1, 8, 128)
    biases = [torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)]

    handled, _ = esmfold2_plugin._dispatch_esmfold2_diff_call(
        mod,
        type(mod).forward,
        (),
        {"token_hidden_states": a, "single_states": s_cond, "attention_biases": biases},
        plugin_name="esmfold2",
    )
    stats = get_dispatch_stats()
    assert handled or stats["total_declines"] > 0, (
        f"Silent decline on HF EsmFold2DiffusionTransformer(c_z=32) + list[Tensor]: {stats}"
    )


def test_bind_strict_reason_and_record_decline_never_emit_empty_reason() -> None:
    reset_dispatch_stats()
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    dt_spec = snaps["protenix"].get_class("DiffusionTransformer")
    assert dt_spec.forward_signature is not None
    fn = make_signature_callable(dt_spec.forward_signature)
    t = torch.zeros(1, 4, 8)
    z = torch.zeros(1, 8, 4, 4)

    bound, reason = bind_strict_reason(
        fn, object(), (), {"a": t, "s": t, "z": z, "bogus_drift_kw": 1},
        contract=boltz2_plugin._DIFF_TRANSFORMER_CONTRACT,
    )
    assert bound is None
    assert isinstance(reason, str) and reason.strip() != ""
    record_decline("protenix", "diff_transformer_fwd", reason)

    stats = get_dispatch_stats()
    assert stats["total_declines"] == 1
    assert f"protenix:diff_transformer_fwd:{reason}" in stats["declines"]
