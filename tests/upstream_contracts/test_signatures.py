# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Suite 1: Real harvested upstream ``forward()`` signature vs ``CallContract`` binding."""
from __future__ import annotations

import importlib
import inspect
from typing import Any

import pytest
import torch

from ariax_formers.core.contract import CallContract, bind_strict_reason
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmfold2 as esmfold2_plugin
from ariax_formers.plugins import ipa_models as ipa_plugin
from ariax_formers.plugins import protenix as protenix_plugin

afm_convert = importlib.import_module("ariax_formers.torch.convert")

from .registry import (
    SNAPSHOT_DIR,
    SnapshotBioEmuSAAttention,
    SnapshotIgFoldIPA,
    SnapshotOpenFoldIPA,
    SnapshotRigid,
    build_signature_from_spec,
    load_all_snapshots,
    make_signature_callable,
)

_EXPECTED_FAMILIES = frozenset(
    {
        "alphafold3",
        "bioemu2_promera_mol1",
        "biohub_esm",
        "boltz2",
        "boltz_community",
        "boltz_protein_hunter",
        "boltzgen",
        "disco",
        "esmfold2_hf",
        "foundry_rfd4_proteina",
        "ipa_ecosystem",
        "jax_af2_variants",
        "ligandmpnn",
        "mpnn_variants",
        "opendde",
        "openfold3",
        "protenix",
    }
)
_VALID_DISPOSITIONS = frozenset(
    {"native_candidate", "structural_component", "expected_reference", "decline_verified"}
)

_CONTRACT_LOOKUP: dict[str, CallContract] = {
    **{v.name: v for v in afm_convert._CALL_CONTRACTS.values()},
    boltz2_plugin._BOLTZ2_PAIRFORMER_CONTRACT.name: boltz2_plugin._BOLTZ2_PAIRFORMER_CONTRACT,
    boltz2_plugin._BOLTZ2_PAIRFORMER_NOSEQ_CONTRACT.name: boltz2_plugin._BOLTZ2_PAIRFORMER_NOSEQ_CONTRACT,
    boltz2_plugin._BOLTZ2_MSA_DICT_CONTRACT.name: boltz2_plugin._BOLTZ2_MSA_DICT_CONTRACT,
    boltz2_plugin._BOLTZ2_MSA_DIRECT_CONTRACT.name: boltz2_plugin._BOLTZ2_MSA_DIRECT_CONTRACT,
    boltz2_plugin._DIFF_TRANSFORMER_CONTRACT.name: boltz2_plugin._DIFF_TRANSFORMER_CONTRACT,
    boltz2_plugin._ATOM_TRANSFORMER_CONTRACT.name: boltz2_plugin._ATOM_TRANSFORMER_CONTRACT,
    protenix_plugin._PX_PAIRFORMER_CONTRACT.name: protenix_plugin._PX_PAIRFORMER_CONTRACT,
    protenix_plugin._PX_PAIRFORMER_NOSEQ_CONTRACT.name: protenix_plugin._PX_PAIRFORMER_NOSEQ_CONTRACT,
    protenix_plugin._PX_MSA_DICT_CONTRACT.name: protenix_plugin._PX_MSA_DICT_CONTRACT,
    protenix_plugin._PX_MSA_DIRECT_CONTRACT.name: protenix_plugin._PX_MSA_DIRECT_CONTRACT,
    esmfold2_plugin._ESMFOLD2_TRUNK_CONTRACT.name: esmfold2_plugin._ESMFOLD2_TRUNK_CONTRACT,
    esmfold2_plugin._EF2_DIFF_TRANSFORMER_CONTRACT.name: esmfold2_plugin._EF2_DIFF_TRANSFORMER_CONTRACT,
    esmfold2_plugin._EF2_DIFF_TRANSFORMER_TOKEN_A_CONTRACT.name: esmfold2_plugin._EF2_DIFF_TRANSFORMER_TOKEN_A_CONTRACT,
    esmfold2_plugin._EF2_ATOM_SWA_CONTRACT.name: esmfold2_plugin._EF2_ATOM_SWA_CONTRACT,
}


def _dummy_kwargs_for_class(cls_name: str, family: str) -> dict[str, Any]:
    t = torch.zeros(1, 4, 8)
    z = torch.zeros(1, 4, 4, 8)
    m1 = torch.ones(1, 4)
    m2 = torch.ones(1, 4, 4)
    if family == "opendde" and cls_name in ("DiffusionTransformer", "DiffusionTransformerBlock", "AttentionPairBias"):
        return {
            "a": t,
            "s": t,
            "z": z,
            "n_queries": None,
            "n_keys": None,
            "chunk_size": 16,
            "enable_efficient_fusion": True,
            "extra_attn_bias": None,
        }
    if family == "opendde" and cls_name == "AtomTransformer":
        return {"q": t, "c": t, "p": torch.zeros(1, 2, 32, 128, 8), "chunk_size": 8}
    if family == "opendde" and cls_name == "PairformerStack":
        return {"s": t, "z": z, "pair_mask": m2, "chunk_size": 16}
    if family == "opendde" and cls_name == "MSAModule":
        return {"input_feature_dict": {}, "z": z, "s_inputs": t, "pair_mask": m2, "chunk_size": 16}
    if family == "boltz2" and cls_name == "PairformerModule":
        return {"s": t, "z": z, "mask": m1, "pair_mask": m2, "use_kernels": False}
    if family == "boltz2" and cls_name == "PairformerNoSeqModule":
        return {"z": z, "pair_mask": m2, "use_kernels": False}
    if family == "boltz2" and cls_name == "MSAModule":
        return {"z": z, "emb": t, "feats": {}, "use_kernels": False}
    if family == "boltz2" and cls_name in ("DiffusionTransformer", "DiffusionTransformerLayer"):
        return {"a": t, "s": t, "bias": torch.zeros(1, 4, 4, 8), "mask": m1, "to_keys": None, "multiplicity": 1}
    if family == "boltz2" and cls_name == "AtomTransformer":
        return {"q": t, "c": t, "bias": torch.zeros(1, 32, 128, 8), "to_keys": lambda x: x, "mask": m1, "multiplicity": 1}
    if family == "esmfold2_hf" and cls_name == "EsmFold2DiffusionTransformer":
        return {
            "token_hidden_states": t,
            "single_states": t,
            "attention_biases": [torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4)],
        }
    if family == "esmfold2_hf" and cls_name == "EsmFold2Trunk":
        return {"z": z, "pair_mask": m2, "no_recycles": 3}
    if family == "protenix" and cls_name == "PairformerStack":
        return {"s": t, "z": z, "pair_mask": m2, "inplace_safe": True, "chunk_size": 16}
    if family == "protenix" and cls_name == "PairformerNoSeq":
        return {"z": z, "pair_mask": m2, "inplace_safe": True, "chunk_size": 16}
    if family == "protenix" and cls_name == "MSAModule":
        return {"input_feature_dict": {}, "z": z, "s_inputs": t, "pair_mask": m2, "inplace_safe": True, "chunk_size": 16}
    if family == "protenix" and cls_name == "DiffusionTransformer":
        return {"a": t, "s": t, "z": torch.zeros(1, 8, 4, 4), "inplace_safe": True, "chunk_size": 16, "enable_efficient_fusion": True}
    if family == "protenix" and cls_name == "AtomTransformer":
        return {"q": t, "c": t, "p": torch.zeros(1, 2, 32, 128, 8), "inplace_safe": True, "chunk_size": 8}
    raise AssertionError(f"Missing fixture kwargs for {family}.{cls_name}")


def test_all_six_core_snapshots_present_and_clean() -> None:
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    assert len(snaps) == 17
    assert set(snaps.keys()) == _EXPECTED_FAMILIES
    for fam, snap in snaps.items():
        assert snap.classes, f"empty snapshot: {fam}"
        assert snap.trigger_modules, f"missing trigger_modules: {fam}"
        text = (SNAPSHOT_DIR / f"{fam}.json").read_text(encoding="utf-8")
        assert "verified_reference_spec" not in text, f"legacy disposition in {fam}.json"
        for cls in snap.classes:
            assert cls.disposition in _VALID_DISPOSITIONS, (
                f"invalid disposition {cls.disposition!r} in {fam}.{cls.class_name}"
            )
        for p in text.splitlines():
            assert "/Users/" not in p and "/home/" not in p, f"local path leak in {fam}.json: {p}"


def test_core_contract_signatures_bind_strictly() -> None:
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    cases: list[tuple[str, str, str]] = [
        ("opendde", "DiffusionTransformer", "torch.convert.diffusion"),
        ("opendde", "AtomTransformer", "torch.convert.atom_transformer"),
        ("opendde", "MSAModule", "torch.convert.opendde_msa"),
        ("boltz2", "PairformerModule", "boltz2.PairformerModule.forward"),
        ("boltz2", "PairformerNoSeqModule", "boltz2.PairformerNoSeqModule.forward"),
        ("boltz2", "MSAModule", "boltz2.MSAModule.forward[dict]"),
        ("boltz2", "DiffusionTransformer", "DiffusionTransformer.forward"),
        ("boltz2", "AtomTransformer", "AtomTransformer.forward"),
        ("esmfold2_hf", "EsmFold2DiffusionTransformer", "esmfold2.diff_transformer.token_a"),
        ("esmfold2_hf", "EsmFold2Trunk", "esmfold2.trunk"),
        ("protenix", "PairformerStack", "protenix.PairformerStack.forward"),
        ("protenix", "MSAModule", "protenix.MSAModule.forward[dict]"),
        ("protenix", "DiffusionTransformer", "DiffusionTransformer.forward"),
        ("protenix", "AtomTransformer", "AtomTransformer.forward"),
    ]
    for family, cls_name, contract_name in cases:
        cls_spec = snaps[family].get_class(cls_name)
        assert cls_spec.forward_signature is not None
        fn = make_signature_callable(cls_spec.forward_signature)
        contract = _CONTRACT_LOOKUP[contract_name]
        kwargs = _dummy_kwargs_for_class(cls_name, family)
        bound, reason = bind_strict_reason(fn, object(), (), kwargs, contract=contract)
        assert bound is not None, (
            f"{family}.{cls_name} failed to bind against {contract_name}: reason={reason} "
            f"sig={cls_spec.forward_signature['raw']}"
        )
        assert reason == "ok"


def test_opendde_pairformer_stack_triangle_backend_kwargs_audit() -> None:
    """OpenDDE PairformerStack exposes triangle_multiplicative/triangle_attention/extra_attn_bias."""
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    cls_spec = snaps["opendde"].get_class("PairformerStack")
    assert cls_spec.forward_signature is not None
    sig = build_signature_from_spec(cls_spec.forward_signature)
    for expected_kw in ("s", "z", "pair_mask", "triangle_multiplicative", "triangle_attention", "chunk_size", "extra_attn_bias"):
        assert expected_kw in sig.parameters
    fn = make_signature_callable(cls_spec.forward_signature)
    contract = _CONTRACT_LOOKUP["torch.convert.protenix_pf"]
    kwargs = _dummy_kwargs_for_class("PairformerStack", "opendde")
    bound, reason = bind_strict_reason(fn, object(), (), kwargs, contract=contract)
    # Audit exact contract behavior: either binds cleanly or reports explicit non-empty decline reason.
    if bound is None:
        assert reason and ("triangle_" in reason or "extra_attn_bias" in reason or "unknown" in reason), reason
    else:
        assert reason == "ok"


def test_esmfold2_hf_selector_picks_token_a_contract_and_preserves_atom_sigs() -> None:
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    dt_spec = snaps["esmfold2_hf"].get_class("EsmFold2DiffusionTransformer")
    assert dt_spec.forward_signature is not None
    fn = make_signature_callable(dt_spec.forward_signature)
    selected = esmfold2_plugin._select_ef2_diff_contract(fn)
    assert selected.name == "esmfold2.diff_transformer.token_a"

    kwargs = _dummy_kwargs_for_class("EsmFold2DiffusionTransformer", "esmfold2_hf")
    bound, reason = bind_strict_reason(fn, object(), (), kwargs, contract=selected)
    assert bound is not None and reason == "ok"
    assert isinstance(bound.values["z_bias"], list)
    assert len(bound.values["z_bias"]) == 2

    # Ensure real HF atom encoder/decoder/layer/attention signatures stay locked.
    enc_sig = build_signature_from_spec(snaps["esmfold2_hf"].get_class("EsmFold2AtomEncoder").forward_signature or {})
    assert {"hidden_states", "atom_conditioning", "attention_mask", "position_embeddings", "atom_mask", "atom_to_token", "num_tokens"}.issubset(enc_sig.parameters)
    dec_sig = build_signature_from_spec(snaps["esmfold2_hf"].get_class("EsmFold2AtomDecoder").forward_signature or {})
    assert {"token_hidden_states", "hidden_states", "atom_conditioning", "position_embeddings", "atom_to_token"}.issubset(dec_sig.parameters)
    layer_sig = build_signature_from_spec(snaps["esmfold2_hf"].get_class("EsmFold2AtomLayer").forward_signature or {})
    assert {"hidden_states", "atom_conditioning", "attention_mask", "position_embeddings"}.issubset(layer_sig.parameters)
    layer_init = build_signature_from_spec(snaps["esmfold2_hf"].get_class("EsmFold2AtomLayer").init_signature or {})
    assert "atom_config" in layer_init.parameters


def test_unknown_kwarg_and_extra_positional_fail_closed_with_reason() -> None:
    snaps = load_all_snapshots(SNAPSHOT_DIR)
    dt_spec = snaps["protenix"].get_class("DiffusionTransformer")
    assert dt_spec.forward_signature is not None
    fn = make_signature_callable(dt_spec.forward_signature)
    contract = boltz2_plugin._DIFF_TRANSFORMER_CONTRACT

    t = torch.zeros(1, 4, 8)
    z = torch.zeros(1, 8, 4, 4)
    bound, reason = bind_strict_reason(
        fn, object(), (), {"a": t, "s": t, "z": z, "unexpected_future_kw": True}, contract=contract
    )
    assert bound is None
    assert reason != ""

    bound_pos, reason_pos = bind_strict_reason(
        fn, object(), (t, t, z, None, None, False), {}, contract=contract
    )
    assert bound_pos is None
    assert "positional" in reason_pos or "bind_type_error" in reason_pos


def test_ipa_and_ligandmpnn_harvested_signatures() -> None:
    snaps = load_all_snapshots(SNAPSHOT_DIR)

    # OpenFold snapshot explicitly records 2-arg PointProjection(activations, rigids).
    of_spec = snaps["ipa_ecosystem"].get_class("InvariantPointAttention", module_path="openfold.model.structure_module")
    assert of_spec.attributes["point_projection_arity"] == "2"
    of_mod_2arg = SnapshotOpenFoldIPA(two_arg_point_proj=True)
    assert not ipa_plugin._accepts_single_arg(of_mod_2arg.linear_q_points)
    of_mod_1arg = SnapshotOpenFoldIPA(two_arg_point_proj=False)
    assert ipa_plugin._accepts_single_arg(of_mod_1arg.linear_q_points)

    # IPA call parser accepts all verified upstream call conventions.
    s = torch.zeros(1, 4, 32)
    z = torch.zeros(1, 4, 4, 16)
    r = SnapshotRigid(torch.eye(3).expand(1, 4, 3, 3), torch.zeros(1, 4, 3))
    m = torch.ones(1, 4)
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m), {}) is not None
    assert ipa_plugin._parse_ipa_call("bioemu", (s, r, m), {}) is not None
    assert ipa_plugin._parse_ipa_call("igfold", (s, r, m), {}) is not None
    assert isinstance(SnapshotBioEmuSAAttention(), torch.nn.Module)
    assert isinstance(SnapshotIgFoldIPA(), torch.nn.Module)

    # LigandMPNN real harvested AST signatures (model_utils.ProteinMPNN defines sample(feature_dict);
    # tied_sample lives in standalone ProteinMPNN protein_mpnn_utils.py).
    mpnn_cls = snaps["ligandmpnn"].get_class("ProteinMPNN")
    assert "sample" in mpnn_cls.extra_methods
    assert "feature_dict" in mpnn_cls.extra_methods["sample"]["raw"]
    enc_sig = build_signature_from_spec(snaps["ligandmpnn"].get_class("EncLayer").forward_signature or {})
    assert list(enc_sig.parameters.keys()) == ["self", "h_V", "h_E", "E_idx", "mask_V", "mask_attend"]
    dec_sig = build_signature_from_spec(snaps["ligandmpnn"].get_class("DecLayer").forward_signature or {})
    assert list(dec_sig.parameters.keys()) == ["self", "h_V", "h_E", "mask_V", "mask_attend"]
    # Verify OpenFold signature itself parses cleanly.
    assert "inplace_safe" in inspect.signature(of_mod_2arg.forward).parameters
