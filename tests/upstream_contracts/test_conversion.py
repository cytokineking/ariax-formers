# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Suite 2: Structural detection and ``convert(verify=True)`` on snapshot-reconstructed modules."""
from __future__ import annotations

import importlib

import pytest
import torch

from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.plugins import ipa_models as ipa_plugin
from ariax_formers.plugins import sparse_models as sparse_plugin

afm_convert = importlib.import_module("ariax_formers.torch.convert")

from .registry import (
    OpenFoldLayerNorm,
    SNAPSHOT_DIR,
    SnapshotBioEmuSAAttention,
    SnapshotBoltzDiffTransformer,
    SnapshotHfEsmFold2DiffusionTransformer,
    SnapshotIgFoldIPA,
    SnapshotLigandMPNNFeatures,
    SnapshotMPNNDecLayer,
    SnapshotMPNNEncLayer,
    SnapshotOpenDDEDiffTransformer,
    SnapshotOpenFoldIPA,
    load_all_snapshots,
)


def test_opendde_openfold_layernorm_helper_and_structure() -> None:
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    ln_spec = snaps["opendde"].get_class("OpenFoldLayerNorm")
    assert ln_spec.forward_signature is not None
    ln_no_offset = OpenFoldLayerNorm(32, create_scale=True, create_offset=False)
    assert not afm_convert._is_rms_norm_module(ln_no_offset)

    # Asymmetric conditioning (c_a=128, c_s_cond=64) mirroring OpenDDE-v2 (768/512).
    mod = SnapshotOpenDDEDiffTransformer(c_a=128, c_s=64, c_z=32, n_blocks=2, n_heads=4, trans_factor=2).eval()
    descriptors = afm_convert.inspect_model(mod)
    assert descriptors, "expected OpenDDE DiffusionTransformer to be detected"
    desc = descriptors[0]
    assert desc.arch.family == "diffusion_transformer"
    assert desc.arch.norm_has_offset is False
    assert desc.arch.C_s == 128
    assert desc.arch.C_s_cond == 64


def test_opendde_openfold_layernorm_classified_as_adaln_not_rmsnorm() -> None:
    mod = SnapshotOpenDDEDiffTransformer(c_a=128, c_s=64, c_z=32, n_blocks=2, n_heads=4, trans_factor=2).eval()
    desc = afm_convert.inspect_model(mod)[0]
    assert desc.arch.norm_kind == "AdaLN", (
        f"detector={desc.detector} misclassified OpenFoldLayerNorm as {desc.arch.norm_kind}"
    )


def test_asymmetric_single_trans_factor_4_detected() -> None:
    odde_tf4 = SnapshotOpenDDEDiffTransformer(c_a=128, c_s=64, c_z=32, n_blocks=2, n_heads=4, trans_factor=4).eval()
    descriptors_odde = afm_convert.inspect_model(odde_tf4)
    assert descriptors_odde
    desc_odde = descriptors_odde[0]
    assert desc_odde.arch.trans_factor == 4
    assert desc_odde.arch.single_trans_hidden == 512

    ef2_tf4 = SnapshotHfEsmFold2DiffusionTransformer(c_a=128, c_s_cond=96, n_blocks=2, n_heads=4, trans_factor=4).eval()
    spec_ef2 = esmfold2_plugin.detect_esmfold2_diff_module(ef2_tf4)
    assert spec_ef2 is not None
    assert spec_ef2.trans_factor == 4
    assert spec_ef2.single_trans_hidden == 512
    assert spec_ef2.c_s_cond == 96
    assert spec_ef2.precomputed_bias is True


def test_protenix_efficient_fusion_layout_contract_detection() -> None:
    """Protenix enable_efficient_fusion=True passes [B, C_z, L, L] channels-first z."""
    mod = SnapshotOpenDDEDiffTransformer(c_a=128, c_s=64, c_z=32, n_blocks=2, n_heads=4).eval()
    a = torch.randn(1, 8, 128)
    s = torch.randn(1, 8, 64)
    z_cf = torch.randn(1, 32, 8, 8)
    contract = afm_convert._CALL_CONTRACTS["diffusion"]
    bound = contract.bind(type(mod).forward, mod, (a, s, z_cf), {"enable_efficient_fusion": True, "chunk_size": 16})
    assert bound is not None
    assert bound.values["z_bias"].shape == (1, 32, 8, 8)
    assert bound.noop_values["enable_efficient_fusion"] is True


def test_esmfold2_hf_list_bias_detection_and_conversion_cpu() -> None:
    # Precomputed-bias layout (no pair_bias_proj): detected cleanly today.
    mod = SnapshotHfEsmFold2DiffusionTransformer(c_a=128, c_s_cond=128, n_blocks=2, n_heads=4, c_z=0).eval()
    spec = esmfold2_plugin.detect_esmfold2_diff_module(mod)
    assert spec is not None
    assert spec.dialect == "hf"
    assert spec.precomputed_bias is True
    assert spec.c_z == 0

    # With pair_bias_proj present, verify current spec reflects it cleanly (W14.5-A decouples list[Tensor]).
    mod_with_proj = SnapshotHfEsmFold2DiffusionTransformer(c_a=128, c_s_cond=128, n_blocks=2, n_heads=4, c_z=32).eval()
    spec_proj = esmfold2_plugin.detect_esmfold2_diff_module(mod_with_proj)
    assert spec_proj is not None
    assert spec_proj.dialect == "hf"
    assert spec_proj.h_s == 4


def test_boltz2_diffusion_transformer_detected_and_cpu_convert_safe() -> None:
    mod = SnapshotBoltzDiffTransformer(depth=2, heads=4, dim=128, dim_single_cond=128).eval()
    spec = boltz2_plugin.detect_diffusion_transformer_module(mod)
    assert spec is not None
    assert spec.n_blocks == 2
    assert spec.h_s == 4
    assert spec.c_s == 128

    # convert(verify=True) on CPU without CUDA must fail open safely (zero crash) and preserve parity.
    a = torch.randn(1, 8, 128)
    s = torch.randn(1, 8, 128)
    bias = torch.randn(1, 8, 8, 2 * 4)
    with torch.no_grad():
        ref = mod(a, s, bias=bias)
        report = afm_convert.convert(mod, verify=True)
        out = mod(a, s, bias=bias)
    assert report is not None
    assert torch.allclose(ref, out)


def test_opendde_convert_verify_cpu_roundtrip() -> None:
    mod = SnapshotOpenDDEDiffTransformer(c_a=128, c_s=64, c_z=32, n_blocks=2, n_heads=4).eval()
    a = torch.randn(1, 8, 128)
    s = torch.randn(1, 8, 64)
    z = torch.randn(1, 8, 8, 32)
    with torch.no_grad():
        ref = mod(a, s, z)
        report = afm_convert.convert(mod, verify=True)
        out = mod(a, s, z)
    assert report is not None
    assert torch.allclose(ref, out)


def test_ipa_and_ligandmpnn_structural_detectors_match_snapshots() -> None:
    assert ipa_plugin.detect_ipa_dialect(SnapshotOpenFoldIPA(two_arg_point_proj=False)) == "openfold"
    assert ipa_plugin.detect_ipa_dialect(SnapshotBioEmuSAAttention()) == "bioemu"
    assert ipa_plugin.detect_ipa_dialect(SnapshotIgFoldIPA()) == "igfold"

    assert sparse_plugin.detect_sparse_dialect(SnapshotLigandMPNNFeatures()) == "ligandmpnn_features"
    assert sparse_plugin.detect_sparse_dialect(SnapshotMPNNEncLayer()) == "ligandmpnn_enc"
    assert sparse_plugin.detect_sparse_dialect(SnapshotMPNNDecLayer()) == "ligandmpnn_dec"
