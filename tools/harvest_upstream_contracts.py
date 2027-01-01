#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-GPU upstream API contract harvester and drift verifier for ``ariax-formers``.

Extracts deterministic JSON contract snapshots (module paths, class names,
``forward``/``__init__`` parameter signatures, child module trees, and key
structural attributes) from:

  1. ``--from-source PATH``: importless static Python AST extraction from a local
     upstream repository checkout (zero package installation, zero weights).
  2. ``--source-root-dir PATH``: importless static AST extraction across single-
     and multi-repo families from a directory of ``<owner>__<repo>`` checkouts.
  3. ``--from-env``: live ``inspect.signature`` + optional ``torch.device("meta")``
     tiny-config instantiation inside the active Python / ephemeral ``uv`` venv
     (zero multi-GB weight downloads).
  4. ``--parse-inspect-log PATH``: deterministic parsing of live signature
     inspection logs (e.g. ``ef2_classes_inspect.log``).
  5. ``--verify-snapshots``: structural diff of freshly harvested specs against
     committed snapshots under ``tests/contracts/snapshots/*.json`` for weekly
     drift detection.

Supported ``disposition`` values: ``native_candidate``,
``structural_component``, ``expected_reference``, and ``decline_verified``.

Leak hygiene: absolute local filesystem paths (e.g. home directories) are
never recorded in generated snapshots. Source locations are stored solely as
relative logical module paths such as ``opendde/model/modules/transformer.py``.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

SCHEMA_VERSION = 1

_DEFAULT_EXTRA_METHODS: tuple[str, ...] = ("sample", "tied_sample")
_VALID_DISPOSITIONS: frozenset[str] = frozenset(
    {
        "native_candidate",
        "structural_component",
        "expected_reference",
        "decline_verified",
    }
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SNAPSHOT_DIR = _REPO_ROOT / "tests" / "contracts" / "snapshots"

_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/Users/[^/\s\"']+"),
    re.compile(r"/home/[^/\s\"']+"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+"),
    re.compile(r"[A-Za-z]:/Users/[^/\s\"']+"),
    re.compile(r"/private/tmp/"),
    re.compile(r"(?:^|[\s\"'])/tmp/"),
    re.compile(r"/var/folders/"),
)

_WINDOWS_ABS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass(frozen=True)
class TargetClassSpec:
    """Declarative specification for harvesting a single upstream class or function."""

    module_path: str
    rel_file: str
    class_name: str
    plugin: str
    contract_key: str
    expected_op: str
    disposition: str = "native_candidate"
    notes: str = ""
    tiny_factory_hint: str = ""
    source_repo: str = ""
    source_subdir: str = ""
    entity_kind: str = "class"
    extra_method_names: tuple[str, ...] = _DEFAULT_EXTRA_METHODS
    inherit_forward_from: tuple[str, str] = ()
    static_attrs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class FamilySpec:
    """Declarative specification for an upstream model family."""

    family: str
    package: str
    upstream_repo: str
    default_version: str
    trigger_modules: tuple[str, ...]
    targets: tuple[TargetClassSpec, ...]
    default_source_repo: str = ""
    default_source_subdir: str = ""
    ast_harvestable: bool = True


def _boltz2_targets(
    *,
    plugin: str = "boltz2",
    contract_prefix: str = "boltz2",
    source_repo: str = "",
    source_subdir: str = "",
    notes_suffix: str = "",
    sample_notes: str = "",
) -> tuple[TargetClassSpec, ...]:
    suffix = f" {notes_suffix}" if notes_suffix else ""
    return (
        TargetClassSpec(
            module_path="boltz.model.layers.pairformer",
            rel_file="src/boltz/model/layers/pairformer.py",
            class_name="PairformerModule",
            plugin=plugin,
            contract_key=f"{contract_prefix}.PairformerModule.forward",
            expected_op="pairformer_fwd",
            notes=notes_suffix,
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.layers.pairformer",
            rel_file="src/boltz/model/layers/pairformer.py",
            class_name="PairformerNoSeqModule",
            plugin=plugin,
            contract_key=f"{contract_prefix}.PairformerNoSeqModule.forward",
            expected_op="pair_only_fwd",
            notes=notes_suffix,
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.modules.trunkv2",
            rel_file="src/boltz/model/modules/trunkv2.py",
            class_name="MSAModule",
            plugin=plugin,
            contract_key=f"{contract_prefix}.MSAModule.forward[dict]",
            expected_op="msa_module_fwd",
            notes=notes_suffix,
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.modules.transformersv2",
            rel_file="src/boltz/model/modules/transformersv2.py",
            class_name="DiffusionTransformer",
            plugin=plugin,
            contract_key="DiffusionTransformer.forward",
            expected_op="diff_transformer_fwd",
            notes=f"Uses precomputed packed bias [B, N, M, L*H] sliced per layer.{suffix}",
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.modules.transformersv2",
            rel_file="src/boltz/model/modules/transformersv2.py",
            class_name="DiffusionTransformerLayer",
            plugin=plugin,
            contract_key="DiffusionTransformer.forward",
            expected_op="diff_transformer_fwd",
            notes=notes_suffix,
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.modules.transformersv2",
            rel_file="src/boltz/model/modules/transformersv2.py",
            class_name="AtomTransformer",
            plugin=plugin,
            contract_key="AtomTransformer.forward",
            expected_op="atom_transformer_fwd",
            notes=f"Local window atom transformer accepting (q, c, bias, to_keys, mask, multiplicity).{suffix}",
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.modules.diffusionv2",
            rel_file="src/boltz/model/modules/diffusionv2.py",
            class_name="AtomDiffusion",
            plugin=plugin,
            contract_key="upstream_only",
            expected_op="diff_edm_step_update",
            disposition="expected_reference",
            notes=sample_notes or "Outer diffusion sampler invoking DiffusionModule across denoising steps.",
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.modules.transformersv2",
            rel_file="src/boltz/model/modules/transformersv2.py",
            class_name="AdaLN",
            plugin=plugin,
            contract_key="torch.convert.norm_detector",
            expected_op="norm_detect_adaln",
            disposition="structural_component",
            notes="AF3 Alg. 26 AdaLN with a_norm(elementwise_affine=False, bias=False) and s_norm(bias=False).",
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
        TargetClassSpec(
            module_path="boltz.model.modules.transformersv2",
            rel_file="src/boltz/model/modules/transformersv2.py",
            class_name="ConditionedTransitionBlock",
            plugin=plugin,
            contract_key="DiffusionTransformer.forward",
            expected_op="diff_transformer_fwd",
            disposition="structural_component",
            source_repo=source_repo,
            source_subdir=source_subdir,
        ),
    )


_BOLTZ2_TRIGGER_MODULES: tuple[str, ...] = (
    "boltz.model.layers.pairformer",
    "boltz.model.loss.diffusionv2",
    "boltz.model.modules.affinity",
    "boltz.model.modules.diffusionv2",
    "boltz.model.modules.encoders",
    "boltz.model.modules.encodersv2",
    "boltz.model.modules.transformers",
    "boltz.model.modules.transformersv2",
    "boltz.model.modules.trunk",
    "boltz.model.modules.trunkv2",
)


FAMILY_SPECS: dict[str, FamilySpec] = {
    "opendde": FamilySpec(
        family="opendde",
        package="opendde",
        upstream_repo="aurekaresearch/OpenDDE",
        default_version="2.0.1",
        default_source_repo="aurekaresearch__OpenDDE",
        trigger_modules=(
            "opendde.model.modules.pairformer",
            "opendde.model.modules.transformer",
            "opendde.model.modules.diffusion",
            "opendde.model.opendde",
            "opendde.model.utils",
            "opendde.metrics.rmsd",
        ),
        targets=(
            TargetClassSpec(
                module_path="opendde.model.modules.transformer",
                rel_file="opendde/model/modules/transformer.py",
                class_name="DiffusionTransformer",
                plugin="opendde",
                contract_key="torch.convert.diffusion",
                expected_op="diff_transformer_fwd",
                notes="AF3 Alg. 23 diffusion transformer stack with enable_efficient_fusion and extra_attn_bias.",
            ),
            TargetClassSpec(
                module_path="opendde.model.modules.transformer",
                rel_file="opendde/model/modules/transformer.py",
                class_name="DiffusionTransformerBlock",
                plugin="opendde",
                contract_key="torch.convert.diffusion",
                expected_op="diff_transformer_fwd",
                notes="Single block using AttentionPairBias(create_offset_ln_z=False) and ConditionedTransitionBlock(n=2).",
            ),
            TargetClassSpec(
                module_path="opendde.model.modules.transformer",
                rel_file="opendde/model/modules/transformer.py",
                class_name="AttentionPairBias",
                plugin="opendde",
                contract_key="torch.convert.diffusion",
                expected_op="diff_transformer_fwd",
                notes="Uses OpenFoldLayerNorm(create_offset=False) for layernorm_z by default; must classify as AdaLN not RMSNorm.",
            ),
            TargetClassSpec(
                module_path="opendde.model.modules.transformer",
                rel_file="opendde/model/modules/transformer.py",
                class_name="ConditionedTransitionBlock",
                plugin="opendde",
                contract_key="torch.convert.diffusion",
                expected_op="diff_transformer_fwd",
                notes="AF3 Alg. 25 conditioned SwiGLU transition (default expansion n=2; asymmetric c_a vs c_s supported).",
            ),
            TargetClassSpec(
                module_path="opendde.model.modules.transformer",
                rel_file="opendde/model/modules/transformer.py",
                class_name="AtomTransformer",
                plugin="opendde",
                contract_key="torch.convert.atom_transformer",
                expected_op="atom_transformer_fwd",
                notes="Local window atom transformer wrapping DiffusionTransformer(cross_attention_mode=True).",
            ),
            TargetClassSpec(
                module_path="opendde.model.triangular.layers",
                rel_file="opendde/model/triangular/layers.py",
                class_name="OpenFoldLayerNorm",
                plugin="opendde",
                contract_key="torch.convert.norm_detector",
                expected_op="norm_detect_adaln",
                disposition="structural_component",
                notes="LayerNorm supporting create_offset=False (no additive bias); must NOT be misclassified as RMSNorm.",
            ),
            TargetClassSpec(
                module_path="opendde.model.modules.pairformer",
                rel_file="opendde/model/modules/pairformer.py",
                class_name="PairformerStack",
                plugin="opendde",
                contract_key="torch.convert.protenix_pf",
                expected_op="pairformer_fwd",
                notes="Main OpenDDE-v2 Pairformer trunk (C_z=512 in v2).",
            ),
            TargetClassSpec(
                module_path="opendde.model.modules.pairformer",
                rel_file="opendde/model/modules/pairformer.py",
                class_name="MSAModule",
                plugin="opendde",
                contract_key="torch.convert.opendde_msa",
                expected_op="msa_module_fwd",
                notes="OpenDDE MSAModule accepting (input_feature_dict, z, s_inputs, pair_mask).",
            ),
            TargetClassSpec(
                module_path="opendde.model.modules.structural_tokens",
                rel_file="opendde/model/modules/structural_tokens.py",
                class_name="StructuralTokenExpander",
                plugin="opendde",
                contract_key="upstream_only",
                expected_op="none",
                disposition="expected_reference",
                notes="OpenDDE 2.0.1 ships StructuralTokenExpander (no StructuralTokenRefiner class in this checkout).",
            ),
            TargetClassSpec(
                module_path="opendde.metrics.rmsd",
                rel_file="opendde/metrics/rmsd.py",
                class_name="weighted_rigid_align",
                plugin="opendde",
                contract_key="opendde.weighted_rigid_align",
                expected_op="weighted_rigid_align",
                entity_kind="function",
                notes="Arg 4 is stop_gradient: bool = True (NOT a tensor mask); returns identity rotation on zero-weight inputs.",
                static_attrs=(("zero_weight_behavior", "identity_rotation"),),
            ),
        ),
    ),
    "boltz2": FamilySpec(
        family="boltz2",
        package="boltz",
        upstream_repo="jwohlwend/boltz",
        default_version="2.2.1",
        default_source_repo="jwohlwend__boltz",
        trigger_modules=_BOLTZ2_TRIGGER_MODULES,
        targets=_boltz2_targets(
            notes_suffix="",
            sample_notes="Vanilla jwohlwend/boltz AtomDiffusion sampler (no Protein-Hunter logmd/structure kwargs).",
        ),
    ),
    "boltz_community": FamilySpec(
        family="boltz_community",
        package="boltz",
        upstream_repo="Novel-Therapeutics/boltz-community",
        default_version="2.16.3",
        default_source_repo="Novel-Therapeutics__boltz-community",
        trigger_modules=_BOLTZ2_TRIGGER_MODULES,
        targets=_boltz2_targets(
            notes_suffix="boltz-community fork adds use_flash_attn and conditioning_cache kwargs.",
            sample_notes="boltz-community AtomDiffusion sampler.",
        ),
    ),
    "boltz_protein_hunter": FamilySpec(
        family="boltz_protein_hunter",
        package="boltz",
        upstream_repo="yehlincho/Protein-Hunter",
        default_version="2.2.1",
        default_source_repo="yehlincho__Protein-Hunter",
        default_source_subdir="boltz_ph",
        trigger_modules=_BOLTZ2_TRIGGER_MODULES,
        targets=_boltz2_targets(
            source_subdir="boltz_ph",
            notes_suffix="Protein-Hunter fork (boltz_ph/ subdir).",
            sample_notes="Protein-Hunter AtomDiffusion.sample adds logmd=False and structure=None.",
        ),
    ),
    "ligandmpnn": FamilySpec(
        family="ligandmpnn",
        package="ligandmpnn",
        upstream_repo="dauparas/LigandMPNN",
        default_version="0.0.0",
        default_source_repo="dauparas__LigandMPNN",
        trigger_modules=(
            "LigandMPNN.model_utils",
            "protein_mpnn_utils",
        ),
        targets=(
            TargetClassSpec(
                module_path="LigandMPNN.model_utils",
                rel_file="model_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                extra_method_names=("sample", "tied_sample", "encode", "score"),
                notes="Standalone LigandMPNN run.py/score.py imports bare 'model_utils' (checked via sys.modules in mpnn.py).",
            ),
            TargetClassSpec(
                module_path="LigandMPNN.model_utils",
                rel_file="model_utils.py",
                class_name="ProteinFeaturesLigand",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_features",
                expected_op="edge_knn_build",
                extra_method_names=("_dist",),
                notes="Explicit sparse_models activation owns ProteinFeaturesLigand cross-kNN acceleration; mpnn owns default trigger.",
            ),
            TargetClassSpec(
                module_path="LigandMPNN.model_utils",
                rel_file="model_utils.py",
                class_name="EncLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_enc",
                expected_op="edge_message_reduce_fwd",
            ),
            TargetClassSpec(
                module_path="LigandMPNN.model_utils",
                rel_file="model_utils.py",
                class_name="DecLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_dec",
                expected_op="edge_message_reduce_fwd",
            ),
        ),
    ),
    "esmfold2_hf": FamilySpec(
        family="esmfold2_hf",
        package="transformers",
        upstream_repo="transformers",
        default_version="5.27.1",
        ast_harvestable=False,
        trigger_modules=(
            "transformers.models.esmfold2.modeling_esmfold2",
            "transformers.models.esmfold2.modeling_esmfold2_common",
            "transformers.models.esmfold2.generation_esmfold2",
            "transformers.models.esmc.modeling_esmc",
            "esmfold2.model.trunk",
        ),
        targets=(
            TargetClassSpec(
                module_path="transformers.models.esmfold2.modeling_esmfold2",
                rel_file="transformers/models/esmfold2/modeling_esmfold2.py",
                class_name="EsmFold2DiffusionTransformer",
                plugin="esmfold2",
                contract_key="esmfold2.diff_transformer.token_a",
                expected_op="diff_transformer_fwd",
                notes="HF signature uses (token_hidden_states, single_states, attention_biases: list[torch.Tensor]).",
            ),
            TargetClassSpec(
                module_path="transformers.models.esmfold2.modeling_esmfold2",
                rel_file="transformers/models/esmfold2/modeling_esmfold2.py",
                class_name="EsmFold2AtomEncoder",
                plugin="esmfold2",
                contract_key="esmfold2.atom_swa",
                expected_op="atom_swa_transformer_fwd",
                disposition="expected_reference",
                notes="Fuses atom_to_token pooling and expects atom_conditioning + position_embeddings tuple; deferred to Wave 15 adapter.",
            ),
            TargetClassSpec(
                module_path="transformers.models.esmfold2.modeling_esmfold2",
                rel_file="transformers/models/esmfold2/modeling_esmfold2.py",
                class_name="EsmFold2AtomDecoder",
                plugin="esmfold2",
                contract_key="esmfold2.atom_swa",
                expected_op="atom_swa_transformer_fwd",
                disposition="expected_reference",
                notes="Fuses atom_to_token unpooling and expects atom_conditioning + position_embeddings tuple; deferred to Wave 15 adapter.",
            ),
            TargetClassSpec(
                module_path="transformers.models.esmfold2.modeling_esmfold2",
                rel_file="transformers/models/esmfold2/modeling_esmfold2.py",
                class_name="EsmFold2AtomLayer",
                plugin="esmfold2",
                contract_key="esmfold2.atom_swa",
                expected_op="atom_swa_transformer_fwd",
                disposition="expected_reference",
                notes="Uses atom_config instead of config and 4-arg forward(hidden_states, atom_conditioning, attention_mask, position_embeddings).",
            ),
            TargetClassSpec(
                module_path="transformers.models.esmfold2.modeling_esmfold2",
                rel_file="transformers/models/esmfold2/modeling_esmfold2.py",
                class_name="EsmFold2AtomAttention",
                plugin="esmfold2",
                contract_key="upstream_only",
                expected_op="none",
                disposition="expected_reference",
                notes="Attention-only sublayer returning (attn_out, attn_weights|None); must NOT be patched as a full transformer layer.",
            ),
            TargetClassSpec(
                module_path="esmfold2.model.trunk",
                rel_file="esmfold2/model/trunk.py",
                class_name="EsmFold2Trunk",
                plugin="esmfold2",
                contract_key="esmfold2.trunk",
                expected_op="pair_only_fwd",
                notes="C_z=256 TriMul+SwiGLU pair-only trunk (no TriAttn).",
            ),
            TargetClassSpec(
                module_path="transformers.models.esmc.modeling_esmc",
                rel_file="transformers/models/esmc/modeling_esmc.py",
                class_name="EsmcModel",
                plugin="esmc",
                contract_key="esmc.hf_esmc_model",
                expected_op="esmc_fwd",
                notes="HF ESMC backbone with rotary embeddings and SwiGLU MLP.",
            ),
        ),
    ),
    "protenix": FamilySpec(
        family="protenix",
        package="protenix",
        upstream_repo="bytedance/Protenix",
        default_version="2.0.0",
        default_source_repo="bytedance__Protenix",
        trigger_modules=(
            "protenix.model.modules.pairformer",
            "protenix.model.modules.diffusion",
            "protenix.model.modules.transformer",
            "protenix.model.utils",
            "protenix.metrics.rmsd",
        ),
        targets=(
            TargetClassSpec(
                module_path="protenix.model.modules.pairformer",
                rel_file="protenix/model/modules/pairformer.py",
                class_name="PairformerStack",
                plugin="protenix",
                contract_key="protenix.PairformerStack.forward",
                expected_op="pairformer_fwd",
                notes="Note: triangle_attention='deepspeed' remains decline_verified pending parity.",
            ),
            TargetClassSpec(
                module_path="protenix.model.modules.pairformer",
                rel_file="protenix/model/modules/pairformer.py",
                class_name="MSAModule",
                plugin="protenix",
                contract_key="protenix.MSAModule.forward[dict]",
                expected_op="msa_module_fwd",
                notes="Lives in protenix.model.modules.pairformer (protenix.model.modules.msa does not exist upstream).",
            ),
            TargetClassSpec(
                module_path="protenix.model.modules.pairformer",
                rel_file="protenix/model/modules/pairformer.py",
                class_name="TemplateEmbedder",
                plugin="protenix",
                contract_key="upstream_only",
                expected_op="pair_only_fwd",
                disposition="expected_reference",
                notes="Pair-only template embedder; PairformerNoSeq does not exist in bytedance/Protenix@85767b81.",
            ),
            TargetClassSpec(
                module_path="protenix.model.modules.transformer",
                rel_file="protenix/model/modules/transformer.py",
                class_name="DiffusionTransformer",
                plugin="protenix",
                contract_key="DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
            ),
            TargetClassSpec(
                module_path="protenix.model.modules.transformer",
                rel_file="protenix/model/modules/transformer.py",
                class_name="AtomTransformer",
                plugin="protenix",
                contract_key="AtomTransformer.forward",
                expected_op="atom_transformer_fwd",
            ),
            TargetClassSpec(
                module_path="protenix.metrics.rmsd",
                rel_file="protenix/metrics/rmsd.py",
                class_name="weighted_rigid_align",
                plugin="protenix",
                contract_key="protenix.weighted_rigid_align",
                expected_op="weighted_rigid_align",
                entity_kind="function",
                notes="Arg 4 is stop_gradient: bool = True (NOT a tensor mask).",
            ),
        ),
    ),
    "ipa_ecosystem": FamilySpec(
        family="ipa_ecosystem",
        package="ipa_ecosystem",
        upstream_repo="openfold+genie2+genie3+Frame2Seq+bioemu+ImmuneBuilder+IgFold",
        default_version="multi",
        trigger_modules=(
            "openfold.model.structure_module",
            "genie.model.modules.invariant_point_attention",
            "genie3.generation.model.module.invariant_point_attention",
            "frame2seq.openfold.model.structure_module",
            "bioemu.structure_module",
            "ImmuneBuilder.models",
            "igfold.model.components.IPABlock",
        ),
        targets=(
            TargetClassSpec(
                module_path="openfold.model.structure_module",
                rel_file="openfold/model/structure_module.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
                source_repo="aqlaboratory__openfold",
                static_attrs=(("dialect", "openfold"),),
                notes="OpenFold monomer IPA (is_multimer=False, 2-arg PointProjection(activations, rigids), _z_reference_list=None).",
            ),
            TargetClassSpec(
                module_path="openfold.model.structure_module",
                rel_file="openfold/model/structure_module.py",
                class_name="InvariantPointAttentionMultimer",
                plugin="ipa_models",
                contract_key="ipa_models.openfold_multimer",
                expected_op="ipa_fwd",
                disposition="decline_verified",
                source_repo="aqlaboratory__openfold",
                static_attrs=(("dialect", "openfold_multimer"), ("is_multimer", "True")),
                notes="OpenFold multimer IPA (is_multimer=True, Rigid3Array / optional z); declined pending multimer adapter.",
            ),
            TargetClassSpec(
                module_path="genie.model.modules.invariant_point_attention",
                rel_file="genie/model/modules/invariant_point_attention.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
                source_repo="aqlaboratory__genie2",
                static_attrs=(("dialect", "openfold"), ("frame_param", "t")),
                notes="Genie-2 OpenFold-dialect IPA with 1-arg linear point projections and (s, z, t, mask).",
            ),
            TargetClassSpec(
                module_path="genie3.generation.model.module.invariant_point_attention",
                rel_file="src/genie3/generation/model/module/invariant_point_attention.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
                source_repo="aqlaboratory__genie3",
                static_attrs=(("dialect", "openfold"), ("frame_param", "t")),
                notes="Genie-3 OpenFold-dialect IPA with 1-arg Linear point projections and T frame param 't'.",
            ),
            TargetClassSpec(
                module_path="genie3.generation.model.module.invariant_point_attention",
                rel_file="src/genie3/generation/model/module/invariant_point_attention.py",
                class_name="ReducedInvariantPointAttention",
                plugin="ipa_models",
                contract_key="upstream_only",
                expected_op="none",
                disposition="decline_verified",
                source_repo="aqlaboratory__genie3",
                notes="No frame/point terms (s, z, mask only); must NOT be dispatched to IPA kernel.",
            ),
            TargetClassSpec(
                module_path="frame2seq.openfold.model.structure_module",
                rel_file="frame2seq/openfold/model/structure_module.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
                source_repo="dakpinaroglu__Frame2Seq",
                static_attrs=(("dialect", "openfold"),),
                notes="OpenFold monomer IPA dialect (NOT frame2seq.models.ipa); allows attn_drop_rate=0.0 and _z_reference_list=None.",
            ),
            TargetClassSpec(
                module_path="bioemu.structure_module",
                rel_file="src/bioemu/structure_module.py",
                class_name="SAAttention",
                plugin="ipa_models",
                contract_key="ipa_models.bioemu",
                expected_op="ipa_fwd",
                disposition="decline_verified",
                source_repo="microsoft__bioemu",
                static_attrs=(("dialect", "bioemu"),),
                notes="Unsquared L2 norm, pair_value term, and inverse rotation IR; declined pending Wave 2 adapter.",
            ),
            TargetClassSpec(
                module_path="ImmuneBuilder.models",
                rel_file="ImmuneBuilder/models.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="upstream_only",
                expected_op="ipa_fwd",
                disposition="decline_verified",
                source_repo="oxpig__ImmuneBuilder",
                static_attrs=(("dialect", "immunebuilder"),),
                notes="No softplus on head weights, unsquared L2 norm, and residual output; declined pending Wave 2 adapter.",
            ),
            TargetClassSpec(
                module_path="igfold.model.components.IPABlock",
                rel_file="igfold/model/components/IPABlock.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.igfold",
                expected_op="ipa_fwd",
                disposition="native_candidate",
                source_repo="Graylab__IgFold",
                static_attrs=(("dialect", "igfold"),),
                notes="Wave 2 igfold_lucidrains Layer-2 adapter: right-multiplied rotations.transpose(-1,-2), interleaved points, raw point_weights, key_padding_mask (padded mask declines with igfold_padded_mask_uniform_row_mismatch).",
            ),
        ),
    ),
    "boltzgen": FamilySpec(
        family="boltzgen",
        package="boltzgen",
        upstream_repo="HannesStark/boltzgen",
        default_version="0.3.2",
        default_source_repo="HannesStark__boltzgen",
        trigger_modules=(
            "boltzgen.model.layers.pairformer",
            "boltzgen.model.layers.miniformer",
            "boltzgen.model.modules.transformers",
            "boltzgen.model.modules.trunk",
        ),
        targets=(
            TargetClassSpec(
                module_path="boltzgen.model.layers.pairformer",
                rel_file="src/boltzgen/model/layers/pairformer.py",
                class_name="PairformerModule",
                plugin="boltzgen",
                contract_key="boltz2.PairformerModule.forward",
                expected_op="pairformer_fwd",
            ),
            TargetClassSpec(
                module_path="boltzgen.model.layers.pairformer",
                rel_file="src/boltzgen/model/layers/pairformer.py",
                class_name="PairformerNoSeqModule",
                plugin="boltzgen",
                contract_key="boltz2.PairformerNoSeqModule.forward",
                expected_op="pair_only_fwd",
            ),
            TargetClassSpec(
                module_path="boltzgen.model.layers.miniformer",
                rel_file="src/boltzgen/model/layers/miniformer.py",
                class_name="MiniformerModule",
                plugin="boltzgen",
                contract_key="boltz2.PairformerModule.forward",
                expected_op="pairformer_fwd",
            ),
            TargetClassSpec(
                module_path="boltzgen.model.layers.miniformer",
                rel_file="src/boltzgen/model/layers/miniformer.py",
                class_name="MiniformerNoSeqModule",
                plugin="boltzgen",
                contract_key="boltz2.PairformerNoSeqModule.forward",
                expected_op="pair_only_fwd",
            ),
            TargetClassSpec(
                module_path="boltzgen.model.modules.transformers",
                rel_file="src/boltzgen/model/modules/transformers.py",
                class_name="DiffusionTransformer",
                plugin="boltzgen",
                contract_key="DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
                notes="Declares use_uniform_bias=False (guarded in boltz2.py; True rejected).",
            ),
            TargetClassSpec(
                module_path="boltzgen.model.modules.transformers",
                rel_file="src/boltzgen/model/modules/transformers.py",
                class_name="AtomTransformer",
                plugin="boltzgen",
                contract_key="AtomTransformer.forward",
                expected_op="atom_transformer_fwd",
            ),
            TargetClassSpec(
                module_path="boltzgen.model.modules.trunk",
                rel_file="src/boltzgen/model/modules/trunk.py",
                class_name="MSAModule",
                plugin="boltzgen",
                contract_key="boltzgen.MSAModule.forward",
                expected_op="msa_module_fwd",
                disposition="native_candidate",
                notes="Wave 2 Layer-2 adapter: dispatches miniformer_blocks=False natively with precomputed=(m, token_mask, msa_mask) support; miniformer_blocks=True explicitly declines with miniformer_blocks_in_msa_unsupported.",
            ),
        ),
    ),
    "openfold3": FamilySpec(
        family="openfold3",
        package="openfold3",
        upstream_repo="aqlaboratory/openfold-3",
        default_version="0.5.1",
        default_source_repo="aqlaboratory__openfold-3",
        trigger_modules=(
            "openfold3.core.model.latent.pairformer",
            "openfold3.core.model.latent.base_stacks",
            "openfold3.core.model.latent.msa_module",
            "openfold3.core.model.layers.diffusion_transformer",
            "openfold3.core.model.layers.triangular_multiplicative_update",
        ),
        targets=(
            TargetClassSpec(
                module_path="openfold3.core.model.latent.pairformer",
                rel_file="openfold3/core/model/latent/pairformer.py",
                class_name="PairFormerStack",
                plugin="openfold3",
                contract_key="openfold3.PairFormerStack.forward",
                expected_op="pairformer_fwd",
                notes="Uses capital F PairFormerStack; use_cueq_triangle_kernels/use_triton_triangle_kernels True remain guarded.",
            ),
            TargetClassSpec(
                module_path="openfold3.core.model.latent.base_stacks",
                rel_file="openfold3/core/model/latent/base_stacks.py",
                class_name="MSAStack",
                plugin="openfold3",
                contract_key="openfold3.MSAModuleStack.forward",
                expected_op="msa_module_fwd",
                notes="Base class defining forward(..., transition_ckpt_chunk_size=None, _mask_trans=True) inherited by MSAModuleStack.",
            ),
            TargetClassSpec(
                module_path="openfold3.core.model.latent.msa_module",
                rel_file="openfold3/core/model/latent/msa_module.py",
                class_name="MSAModuleStack",
                plugin="openfold3",
                contract_key="openfold3.MSAModuleStack.forward",
                expected_op="msa_module_fwd",
                inherit_forward_from=("openfold3/core/model/latent/base_stacks.py", "MSAStack"),
                notes="Inherits forward from base_stacks.MSAStack; transition_ckpt_chunk_size non-None declines.",
            ),
            TargetClassSpec(
                module_path="openfold3.core.model.layers.diffusion_transformer",
                rel_file="openfold3/core/model/layers/diffusion_transformer.py",
                class_name="DiffusionTransformer",
                plugin="openfold3",
                contract_key="DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
                notes="Declares _mask_trans=True, pair_bias_cache=None, use_cueq_triangle_kernels, use_triton_triangle_kernels, use_high_precision_attention.",
            ),
            TargetClassSpec(
                module_path="openfold3.core.model.layers.triangular_multiplicative_update",
                rel_file="openfold3/core/model/layers/triangular_multiplicative_update.py",
                class_name="TriangleMultiplicativeUpdate",
                plugin="openfold3",
                contract_key="openfold3.TriangleMultiplicativeUpdate.forward",
                expected_op="tri_mul_fwd",
                disposition="structural_component",
            ),
        ),
    ),
    "biohub_esm": FamilySpec(
        family="biohub_esm",
        package="esm",
        upstream_repo="Biohub/esm",
        default_version="3.5.1",
        default_source_repo="Biohub__esm",
        trigger_modules=(
            "esm.models.esmc.layers",
            "esm.models.esmc.model",
            "esm.models.esmfold2.layers",
            "esm.models.esmfold2.model",
            "esm.models.esmfold2.fp8",
        ),
        targets=(
            TargetClassSpec(
                module_path="esm.models.esmc.layers",
                rel_file="esm/models/esmc/layers.py",
                class_name="EsmcTransformerStack",
                plugin="esmc",
                contract_key="esmc.transformer_stack",
                expected_op="esmc_fwd",
            ),
            TargetClassSpec(
                module_path="esm.models.esmc.model",
                rel_file="esm/models/esmc/model.py",
                class_name="EsmcModel",
                plugin="esmc",
                contract_key="esmc.model",
                expected_op="esmc_fwd",
            ),
            TargetClassSpec(
                module_path="esm.models.esmfold2.layers",
                rel_file="esm/models/esmfold2/layers.py",
                class_name="FoldingTrunk",
                plugin="esmfold2",
                contract_key="esmfold2.trunk",
                expected_op="pair_only_fwd",
                notes="Declares inplace=False (ConfidenceHead passes inplace=True); guard active rowpair layout.",
            ),
            TargetClassSpec(
                module_path="esm.models.esmfold2.layers",
                rel_file="esm/models/esmfold2/layers.py",
                class_name="DiffusionTransformer",
                plugin="esmfold2",
                contract_key="esmfold2.diff_transformer",
                expected_op="diff_transformer_fwd",
                disposition="native_candidate",
                notes="Wave 2 Layer-2 adapter: functional AdaptiveLayerNorm (1D s_scale, s_gate, s_shift), benign inference_cache dict pass-through (pair_bias_rows and non-Mapping decline), return_intermediates=True declines.",
            ),
            TargetClassSpec(
                module_path="esm.models.esmfold2.layers",
                rel_file="esm/models/esmfold2/layers.py",
                class_name="SWAAtomTransformer",
                plugin="esmfold2",
                contract_key="esmfold2.atom_swa",
                expected_op="atom_swa_transformer_fwd",
                disposition="native_candidate",
                notes="Wave 2 Layer-2 adapter: packed Wqkv/w_up/w_down + parameterless functional qk_norm; supports 2-tuple (cos, sin), unpadded 5-tuple, and prefix-valid tail-padded 5-tuple attention_params (non-prefix/hole padded 5-tuple declines with swa_nonprefix_varlen_unsupported).",
            ),
            TargetClassSpec(
                module_path="esm.models.esmfold2.model",
                rel_file="esm/models/esmfold2/model.py",
                class_name="MSAEncoder",
                plugin="esmfold2",
                contract_key="upstream_only",
                expected_op="msa_module_fwd",
                disposition="decline_verified",
                notes="Distinct 6-arg Biohub MSAEncoder; verified 5 kernel gaps: SKIP_TRIATTN CPU ref, D_m=16, OPM clamp(min=1), PWA -1e5 mask bias, and [B,L,M,C] layout.",
            ),
            TargetClassSpec(
                module_path="esm.models.esmfold2.fp8",
                rel_file="esm/models/esmfold2/fp8.py",
                class_name="Fp8LayerNormLinear",
                plugin="esmfold2",
                contract_key="upstream_only",
                expected_op="none",
                disposition="decline_verified",
                notes="FP8 LayerNorm+Linear wrapper; declined to preserve FP8 quantization semantics.",
            ),
        ),
    ),
    "foundry_rfd4_proteina": FamilySpec(
        family="foundry_rfd4_proteina",
        package="foundry_rfd4_proteina",
        upstream_repo="RosettaCommons/foundry+RosettaCommons/RFD4-Proteina+NVIDIA-BioNeMo/proteina+NVIDIA-BioNeMo/Proteina-Complexa",
        default_version="multi",
        trigger_modules=(
            "rf3.model.RF3",
            "rf3.model.layers.af3_diffusion_transformer",
            "rf3.model.layers.pairformer_layers",
            "rfd3.model.RFD3",
            "rfd3.model.layers.pairformer_layers",
            "rfd3na.model.RFD3",
            "rfproteina.nn.local_latents_transformer",
            "rfproteina.nn.modules.pair_update",
            "rfproteina.nn.modules.openfold_modules.triangular_multiplicative_update",
            "proteinfoundation.nn.protein_transformer",
            "proteinfoundation.nn.pair_bias_attn.pair_bias_attn",
            "proteinfoundation.nn.local_latents_transformer",
            "proteinfoundation.nn.modules.pair_update",
        ),
        targets=(
            TargetClassSpec(
                module_path="rf3.model.RF3",
                rel_file="models/rf3/src/rf3/model/RF3.py",
                class_name="RF3",
                plugin="rf3_rfd3",
                contract_key="upstream_only",
                expected_op="none",
                disposition="expected_reference",
                source_repo="RosettaCommons__foundry",
                notes="Top-level RF3 model orchestrating pairformer and AF3 diffusion transformer.",
            ),
            TargetClassSpec(
                module_path="rf3.model.layers.af3_diffusion_transformer",
                rel_file="models/rf3/src/rf3/model/layers/af3_diffusion_transformer.py",
                class_name="DiffusionTransformer",
                plugin="rf3_rfd3",
                contract_key="rf3.DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__foundry",
                notes="Uses (A_I, S_I, Z_II, Beta_II); block guards must check no_residual_connection_between_attention_and_transition and kq_norm.",
            ),
            TargetClassSpec(
                module_path="rf3.model.layers.af3_diffusion_transformer",
                rel_file="models/rf3/src/rf3/model/layers/af3_diffusion_transformer.py",
                class_name="DiffusionTransformerBlock",
                plugin="rf3_rfd3",
                contract_key="rf3.DiffusionTransformerBlock.forward",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__foundry",
                notes="Exposes no_residual_connection_between_attention_and_transition and full-width kq_norm.",
            ),
            TargetClassSpec(
                module_path="rf3.model.layers.af3_diffusion_transformer",
                rel_file="models/rf3/src/rf3/model/layers/af3_diffusion_transformer.py",
                class_name="AtomTransformer",
                plugin="rf3_rfd3",
                contract_key="rf3.AtomTransformer.forward",
                expected_op="atom_transformer_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__foundry",
            ),
            TargetClassSpec(
                module_path="rf3.model.layers.pairformer_layers",
                rel_file="models/rf3/src/rf3/model/layers/pairformer_layers.py",
                class_name="PairformerBlock",
                plugin="rf3_rfd3",
                contract_key="rf3.PairformerBlock.forward",
                expected_op="pairformer_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__foundry",
            ),
            TargetClassSpec(
                module_path="rf3.model.layers.pairformer_layers",
                rel_file="models/rf3/src/rf3/model/layers/pairformer_layers.py",
                class_name="MSAModule",
                plugin="rf3_rfd3",
                contract_key="rf3.MSAModule.forward",
                expected_op="msa_module_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__foundry",
            ),
            TargetClassSpec(
                module_path="rfd3.model.RFD3",
                rel_file="models/rfd3/src/rfd3/model/RFD3.py",
                class_name="RFD3",
                plugin="rf3_rfd3",
                contract_key="upstream_only",
                expected_op="none",
                disposition="expected_reference",
                source_repo="RosettaCommons__foundry",
            ),
            TargetClassSpec(
                module_path="rfd3.model.layers.pairformer_layers",
                rel_file="models/rfd3/src/rfd3/model/layers/pairformer_layers.py",
                class_name="PairformerBlock",
                plugin="rf3_rfd3",
                contract_key="rfd3.PairformerBlock.forward",
                expected_op="pairformer_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__foundry",
            ),
            TargetClassSpec(
                module_path="rfd3na.model.RFD3",
                rel_file="models/rfd3na/src/rfd3na/model/RFD3.py",
                class_name="RFD3",
                plugin="rf3_rfd3",
                contract_key="upstream_only",
                expected_op="none",
                disposition="expected_reference",
                source_repo="RosettaCommons__foundry",
            ),
            TargetClassSpec(
                module_path="rfproteina.nn.local_latents_transformer",
                rel_file="src/rfproteina/nn/local_latents_transformer.py",
                class_name="LocalLatentsTransformer",
                plugin="rfd4_proteina",
                contract_key="rfd4.LocalLatentsTransformer.forward",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__RFD4-Proteina",
                notes="Takes dict input; distinct DiT/pair-update architecture pending Wave 2 adapter.",
            ),
            TargetClassSpec(
                module_path="rfproteina.nn.modules.pair_update",
                rel_file="src/rfproteina/nn/modules/pair_update.py",
                class_name="PairReprUpdate",
                plugin="rfd4_proteina",
                contract_key="upstream_only",
                expected_op="pair_only_fwd",
                disposition="decline_verified",
                source_repo="RosettaCommons__RFD4-Proteina",
            ),
            TargetClassSpec(
                module_path="rfproteina.nn.modules.openfold_modules.triangular_multiplicative_update",
                rel_file="src/rfproteina/nn/modules/openfold_modules/triangular_multiplicative_update.py",
                class_name="TriangleMultiplicativeUpdate",
                plugin="rfd4_proteina",
                contract_key="upstream_only",
                expected_op="tri_mul_fwd",
                disposition="structural_component",
                source_repo="RosettaCommons__RFD4-Proteina",
            ),
            TargetClassSpec(
                module_path="proteinfoundation.nn.protein_transformer",
                rel_file="proteinfoundation/nn/protein_transformer.py",
                class_name="ProteinTransformerAF3",
                plugin="rfd4_proteina",
                contract_key="proteina.ProteinTransformerAF3.forward",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="NVIDIA-BioNeMo__proteina",
            ),
            TargetClassSpec(
                module_path="proteinfoundation.nn.protein_transformer",
                rel_file="proteinfoundation/nn/protein_transformer.py",
                class_name="MultiheadAttnAndTransition",
                plugin="rfd4_proteina",
                contract_key="upstream_only",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="NVIDIA-BioNeMo__proteina",
            ),
            TargetClassSpec(
                module_path="proteinfoundation.nn.pair_bias_attn.pair_bias_attn",
                rel_file="proteinfoundation/nn/pair_bias_attn/pair_bias_attn.py",
                class_name="PairBiasAttention",
                plugin="rfd4_proteina",
                contract_key="upstream_only",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="NVIDIA-BioNeMo__proteina",
            ),
            TargetClassSpec(
                module_path="proteinfoundation.nn.local_latents_transformer",
                rel_file="src/proteinfoundation/nn/local_latents_transformer.py",
                class_name="LocalLatentsTransformer",
                plugin="rfd4_proteina",
                contract_key="proteina_complexa.LocalLatentsTransformer.forward",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="NVIDIA-BioNeMo__Proteina-Complexa",
            ),
            TargetClassSpec(
                module_path="proteinfoundation.nn.modules.pair_update",
                rel_file="src/proteinfoundation/nn/modules/pair_update.py",
                class_name="PairReprUpdate",
                plugin="rfd4_proteina",
                contract_key="upstream_only",
                expected_op="pair_only_fwd",
                disposition="decline_verified",
                source_repo="NVIDIA-BioNeMo__Proteina-Complexa",
            ),
            TargetClassSpec(
                module_path="proteinfoundation.nn.protein_transformer",
                rel_file="src/proteinfoundation/nn/protein_transformer.py",
                class_name="ProteinTransformerAF3",
                plugin="rfd4_proteina",
                contract_key="proteina_complexa.ProteinTransformerAF3.forward",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="NVIDIA-BioNeMo__Proteina-Complexa",
            ),
        ),
    ),
    "bioemu2_promera_mol1": FamilySpec(
        family="bioemu2_promera_mol1",
        package="bioemu2_promera_mol1",
        upstream_repo="microsoft/bioemu2+DivergenceLabs/promera2+bjing2016/promera+molence/Mol-1+chaidiscovery/chai-lab+oxpig/AntiFold",
        default_version="multi",
        trigger_modules=(
            "bioemu2.biomoa.modules.pairmixer",
            "bioemu2.biomoa.modules.diffusion",
            "promera2.model.trunk",
            "promera2.model.transformers",
            "promera.model.trunk",
            "promera.model.transformers",
            "mol.model.modules.pairformer",
            "mol.model.modules.transformer",
            "chai_lab.chai1",
            "antifold.esm.inverse_folding.gvp_transformer",
        ),
        targets=(
            TargetClassSpec(
                module_path="bioemu2.biomoa.modules.pairmixer",
                rel_file="src/bioemu2/biomoa/modules/pairmixer.py",
                class_name="PairMixerModule",
                plugin="bioemu2",
                contract_key="bioemu2.PairMixerModule.forward",
                expected_op="pair_only_fwd",
                disposition="native_candidate",
                source_repo="microsoft__bioemu2",
                notes="Wave 2 Layer-2 adapter: C_z=256 SKIP_TRIATTN pair_only_fwd, B=1 and B=5..16 batched sampling with 65,536/130,000 range guard and IEEE matmul precision check.",
            ),
            TargetClassSpec(
                module_path="bioemu2.biomoa.modules.pairmixer",
                rel_file="src/bioemu2/biomoa/modules/pairmixer.py",
                class_name="PairMixerLayer",
                plugin="bioemu2",
                contract_key="upstream_only",
                expected_op="pair_only_fwd",
                disposition="decline_verified",
                source_repo="microsoft__bioemu2",
            ),
            TargetClassSpec(
                module_path="bioemu2.biomoa.modules.diffusion",
                rel_file="src/bioemu2/biomoa/modules/diffusion.py",
                class_name="DualStreamDiffusionModule",
                plugin="bioemu2",
                contract_key="upstream_only",
                expected_op="none",
                disposition="decline_verified",
                source_repo="microsoft__bioemu2",
            ),
            TargetClassSpec(
                module_path="promera2.model.trunk",
                rel_file="promera2/model/trunk.py",
                class_name="PairformerModule",
                plugin="promera2",
                contract_key="promera2.PairformerModule.forward",
                expected_op="pair_only_fwd",
                disposition="native_candidate",
                source_repo="DivergenceLabs__promera2",
                notes="Wave 2 Layer-2 adapter: pair-only C_z=256 SKIP_TRIATTN pair_only_fwd taking (z, pair_mask) with packed gate-first fc12/fc3 fused_silu_mul SwiGLU.",
            ),
            TargetClassSpec(
                module_path="promera2.model.trunk",
                rel_file="promera2/model/trunk.py",
                class_name="MSAModule",
                plugin="promera2",
                contract_key="upstream_only",
                expected_op="msa_module_fwd",
                disposition="decline_verified",
                source_repo="DivergenceLabs__promera2",
            ),
            TargetClassSpec(
                module_path="promera2.model.transformers",
                rel_file="promera2/model/transformers.py",
                class_name="DiffusionTransformer",
                plugin="promera2",
                contract_key="promera2.DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="DivergenceLabs__promera2",
            ),
            TargetClassSpec(
                module_path="promera2.model.transformers",
                rel_file="promera2/model/transformers.py",
                class_name="AtomTransformer",
                plugin="promera2",
                contract_key="upstream_only",
                expected_op="atom_transformer_fwd",
                disposition="decline_verified",
                source_repo="DivergenceLabs__promera2",
            ),
            TargetClassSpec(
                module_path="promera.model.trunk",
                rel_file="promera/model/trunk.py",
                class_name="PairformerModule",
                plugin="promera2",
                contract_key="promera.PairformerModule.forward",
                expected_op="pairformer_fwd",
                disposition="decline_verified",
                source_repo="bjing2016__promera",
            ),
            TargetClassSpec(
                module_path="promera.model.trunk",
                rel_file="promera/model/trunk.py",
                class_name="MSAModule",
                plugin="promera2",
                contract_key="upstream_only",
                expected_op="msa_module_fwd",
                disposition="decline_verified",
                source_repo="bjing2016__promera",
            ),
            TargetClassSpec(
                module_path="promera.model.transformers",
                rel_file="promera/model/transformers.py",
                class_name="DiffusionTransformer",
                plugin="promera2",
                contract_key="upstream_only",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="bjing2016__promera",
            ),
            TargetClassSpec(
                module_path="promera.model.transformers",
                rel_file="promera/model/transformers.py",
                class_name="AtomTransformer",
                plugin="promera2",
                contract_key="upstream_only",
                expected_op="atom_transformer_fwd",
                disposition="decline_verified",
                source_repo="bjing2016__promera",
            ),
            TargetClassSpec(
                module_path="mol.model.modules.pairformer",
                rel_file="mol/model/modules/pairformer.py",
                class_name="PairformerWidthAdapter",
                plugin="mol1",
                contract_key="mol1.PairformerWidthAdapter.forward",
                expected_op="none",
                disposition="decline_verified",
                source_repo="molence__Mol-1",
                notes="External heterogeneous pair width adapter invoked unmodified between Stage 1 (C_z=448) and Stage 2 (C_z=320) and after Stage 2 ('after_blocks').",
            ),
            TargetClassSpec(
                module_path="mol.model.modules.pairformer",
                rel_file="mol/model/modules/pairformer.py",
                class_name="PairformerStack",
                plugin="mol1",
                contract_key="mol1.PairformerStack.forward",
                expected_op="pairformer_fwd",
                disposition="native_candidate",
                source_repo="molence__Mol-1",
                notes="Wave 2 split-trunk Layer-2 adapter: Stage 1 (C_z=448 SKIP_TRIATTN) -> before_block_{k} adapter -> Stage 2 (C_z=320 pairformer_fwd, 300,000 FP32 single-track guard) -> after_blocks adapter.",
            ),
            TargetClassSpec(
                module_path="mol.model.modules.pairformer",
                rel_file="mol/model/modules/pairformer.py",
                class_name="MSAModule",
                plugin="mol1",
                contract_key="upstream_only",
                expected_op="msa_module_fwd",
                disposition="decline_verified",
                source_repo="molence__Mol-1",
            ),
            TargetClassSpec(
                module_path="mol.model.modules.transformer",
                rel_file="mol/model/modules/transformer.py",
                class_name="DiffusionTransformer",
                plugin="mol1",
                contract_key="upstream_only",
                expected_op="diff_transformer_fwd",
                disposition="decline_verified",
                source_repo="molence__Mol-1",
            ),
            TargetClassSpec(
                module_path="mol.model.modules.transformer",
                rel_file="mol/model/modules/transformer.py",
                class_name="AtomTransformer",
                plugin="mol1",
                contract_key="upstream_only",
                expected_op="atom_transformer_fwd",
                disposition="decline_verified",
                source_repo="molence__Mol-1",
            ),
            TargetClassSpec(
                module_path="chai_lab.chai1",
                rel_file="chai_lab/chai1.py",
                class_name="ModuleWrapper",
                plugin="chai1_eager",
                contract_key="upstream_only",
                expected_op="none",
                disposition="decline_verified",
                source_repo="chaidiscovery__chai-lab",
                notes="Wraps TorchScript jit_module in chai_lab.chai1; eager PyTorch modules are not exposed directly.",
            ),
            TargetClassSpec(
                module_path="antifold.esm.inverse_folding.gvp_transformer",
                rel_file="antifold/esm/inverse_folding/gvp_transformer.py",
                class_name="GVPTransformerModel",
                plugin="sparse_models",
                contract_key="upstream_only",
                expected_op="none",
                disposition="decline_verified",
                source_repo="oxpig__AntiFold",
                notes="ESM-IF GVPTransformerModel (antifold.models.attention does not exist upstream).",
            ),
        ),
    ),
    "mpnn_variants": FamilySpec(
        family="mpnn_variants",
        package="mpnn_variants",
        upstream_repo="dauparas/ProteinMPNN+Kuhlman-Lab/proteinmpnn+bytedance/PXDesignBench+RosettaCommons/RFantibody+ProteinDesignLab/protpardelle-1c+DISCO-design/DISCO+NVIDIA-BioNeMo/Proteina-Complexa+HannesStark/boltzgen+RosettaCommons/foundry",
        default_version="multi",
        trigger_modules=(
            "protein_mpnn_utils",
            "protein_mpnn.protein_mpnn_utils",
            "run.protein_mpnn.protein_mpnn_utils",
            "pxdbench.tools.protmpnn.protein_mpnn_utils",
            "rfantibody.proteinmpnn.model.protein_mpnn_utils",
            "protpardelle.integrations.protein_mpnn",
            "packages.LigandMPNN.model_utils",
            "community_models.LigandMPNN.model_utils",
            "community_models.ProteinMPNN.protein_mpnn_utils",
            "boltzgen._vendor.ligandmpnn.model_utils",
            "mpnn.model.mpnn",
        ),
        targets=(
            TargetClassSpec(
                module_path="protein_mpnn_utils",
                rel_file="protein_mpnn_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                source_repo="dauparas__ProteinMPNN",
                notes="Canonical upstream ProteinMPNN: tied_sample order is (..., tied_pos, tied_beta, bias_by_res); returns 3-key dict {S, probs, decoding_order}.",
            ),
            TargetClassSpec(
                module_path="protein_mpnn_utils",
                rel_file="protein_mpnn_utils.py",
                class_name="ProteinFeatures",
                plugin="sparse_models",
                contract_key="sparse_models.proteinmpnn_features",
                expected_op="edge_knn_build",
                source_repo="dauparas__ProteinMPNN",
                extra_method_names=("_dist",),
            ),
            TargetClassSpec(
                module_path="protein_mpnn_utils",
                rel_file="protein_mpnn_utils.py",
                class_name="EncLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_enc",
                expected_op="edge_message_reduce_fwd",
                source_repo="dauparas__ProteinMPNN",
            ),
            TargetClassSpec(
                module_path="protein_mpnn_utils",
                rel_file="protein_mpnn_utils.py",
                class_name="DecLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_dec",
                expected_op="edge_message_reduce_fwd",
                source_repo="dauparas__ProteinMPNN",
            ),
            TargetClassSpec(
                module_path="protein_mpnn.protein_mpnn_utils",
                rel_file="run/protein_mpnn/protein_mpnn_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                source_repo="Kuhlman-Lab__proteinmpnn",
                notes="Adds invert_probs to sample() and invert_probs, bidir, bidir_table_dir to tied_sample().",
            ),
            TargetClassSpec(
                module_path="pxdbench.tools.protmpnn.protein_mpnn_utils",
                rel_file="pxdbench/tools/protmpnn/protein_mpnn_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                source_repo="bytedance__PXDesignBench",
            ),
            TargetClassSpec(
                module_path="pxdbench.tools.protmpnn.protein_mpnn_utils",
                rel_file="pxdbench/tools/protmpnn/protein_mpnn_utils.py",
                class_name="EncLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_enc",
                expected_op="edge_message_reduce_fwd",
                source_repo="bytedance__PXDesignBench",
            ),
            TargetClassSpec(
                module_path="pxdbench.tools.protmpnn.protein_mpnn_utils",
                rel_file="pxdbench/tools/protmpnn/protein_mpnn_utils.py",
                class_name="DecLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_dec",
                expected_op="edge_message_reduce_fwd",
                source_repo="bytedance__PXDesignBench",
            ),
            TargetClassSpec(
                module_path="rfantibody.proteinmpnn.model.protein_mpnn_utils",
                rel_file="src/rfantibody/proteinmpnn/model/protein_mpnn_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                source_repo="RosettaCommons__RFantibody",
            ),
            TargetClassSpec(
                module_path="rfantibody.proteinmpnn.model.protein_mpnn_utils",
                rel_file="src/rfantibody/proteinmpnn/model/protein_mpnn_utils.py",
                class_name="EncLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_enc",
                expected_op="edge_message_reduce_fwd",
                source_repo="RosettaCommons__RFantibody",
            ),
            TargetClassSpec(
                module_path="rfantibody.proteinmpnn.model.protein_mpnn_utils",
                rel_file="src/rfantibody/proteinmpnn/model/protein_mpnn_utils.py",
                class_name="DecLayer",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_dec",
                expected_op="edge_message_reduce_fwd",
                source_repo="RosettaCommons__RFantibody",
            ),
            TargetClassSpec(
                module_path="protpardelle.integrations.protein_mpnn",
                rel_file="src/protpardelle/integrations/protein_mpnn.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                source_repo="ProteinDesignLab__protpardelle-1c",
                notes="Adds time_cond_dim/input_S_is_embeddings on __init__ and causal_mask/time_cond/return_node_embs on forward; guard time_cond_dim is not None.",
            ),
            TargetClassSpec(
                module_path="packages.LigandMPNN.model_utils",
                rel_file="packages/LigandMPNN/model_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                disposition="decline_verified",
                source_repo="DISCO-design__DISCO",
                extra_method_names=("sample", "encode", "score"),
                notes="Vendored LigandMPNN adds embed_diffusion_time Fourier embedding of structure_noise_level; guard embed_diffusion_time=True.",
            ),
            TargetClassSpec(
                module_path="community_models.LigandMPNN.model_utils",
                rel_file="community_models/LigandMPNN/model_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                source_repo="NVIDIA-BioNeMo__Proteina-Complexa",
                extra_method_names=("sample", "encode", "score"),
                static_attrs=(("byte_identical_to", "dauparas/LigandMPNN:model_utils.py"),),
                notes="Byte-identical vendored copy of dauparas/LigandMPNN@26ec57ac model_utils.py.",
            ),
            TargetClassSpec(
                module_path="community_models.ProteinMPNN.protein_mpnn_utils",
                rel_file="community_models/ProteinMPNN/protein_mpnn_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                source_repo="NVIDIA-BioNeMo__Proteina-Complexa",
                static_attrs=(("byte_identical_to", "dauparas/ProteinMPNN:protein_mpnn_utils.py"),),
                notes="Byte-identical vendored copy of dauparas/ProteinMPNN@8907e667 protein_mpnn_utils.py.",
            ),
            TargetClassSpec(
                module_path="boltzgen._vendor.ligandmpnn.model_utils",
                rel_file="src/boltzgen/_vendor/ligandmpnn/model_utils.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="mpnn.sample",
                expected_op="mpnn_sample_fwd",
                disposition="decline_verified",
                source_repo="HannesStark__boltzgen",
                extra_method_names=("sample", "encode", "score"),
                static_attrs=(("precision_note", "float64_sampling_logits"),),
                notes="Vendored LigandMPNN casts sampling_logits to float64 (.double()); declined to preserve precision.",
            ),
            TargetClassSpec(
                module_path="mpnn.model.mpnn",
                rel_file="models/mpnn/src/mpnn/model/mpnn.py",
                class_name="ProteinMPNN",
                plugin="mpnn",
                contract_key="upstream_only",
                expected_op="none",
                disposition="decline_verified",
                source_repo="RosettaCommons__foundry",
                extra_method_names=("encode",),
                notes="Distinct Foundry dict-based ProteinMPNN architecture (network_input dict); declined.",
            ),
        ),
    ),
    "jax_af2_variants": FamilySpec(
        family="jax_af2_variants",
        package="jax_af2_variants",
        upstream_repo="sokrypton/ColabDesign+HardyLaboratory/PartialCraft+manifoldbio/mber-open+PacesaLab/BindCraft2+sokrypton/ColabFold+google-deepmind/alphafold",
        default_version="multi",
        trigger_modules=(
            "colabdesign.af.model",
            "colabdesign.af.alphafold.model.model",
            "colabdesign.af.alphafold.model.modules",
            "colabdesign.af.alphafold.model.modules_multimer",
            "custom_design.colabdesign.af.model",
            "src.custom_design.colabdesign.af.model",
            "mber.models.colabdesign.model",
            "mber.models.alphafold.model.model",
            "mber.models.alphafold.model.modules",
            "mber.models.alphafold.model.modules_multimer",
            "bindcraft.af.alphafold.model.model",
            "bindcraft.af.alphafold.model.modules",
            "bindcraft.af.alphafold.model.modules_multimer",
            "colabfold.alphafold.models",
            "alphafold.model.model",
            "alphafold.model.modules",
            "alphafold.model.modules_multimer",
            "alphafold.model.folding",
        ),
        targets=(
            TargetClassSpec(
                module_path="colabdesign.af.model",
                rel_file="colabdesign/af/model.py",
                class_name="mk_af_model",
                plugin="colabdesign",
                contract_key="colabdesign.mk_af_model._get_model",
                expected_op="af2_evoformer_fwd",
                source_repo="sokrypton__ColabDesign",
                extra_method_names=("_get_model",),
            ),
            TargetClassSpec(
                module_path="colabdesign.af.alphafold.model.modules",
                rel_file="colabdesign/af/alphafold/model/modules.py",
                class_name="AlphaFoldIteration",
                plugin="colabdesign",
                contract_key="af2.AlphaFoldIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="sokrypton__ColabDesign",
            ),
            TargetClassSpec(
                module_path="colabdesign.af.alphafold.model.modules",
                rel_file="colabdesign/af/alphafold/model/modules.py",
                class_name="EvoformerIteration",
                plugin="colabdesign",
                contract_key="af2.EvoformerIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="sokrypton__ColabDesign",
            ),
            TargetClassSpec(
                module_path="colabdesign.af.alphafold.model.modules_multimer",
                rel_file="colabdesign/af/alphafold/model/modules_multimer.py",
                class_name="AlphaFoldIteration",
                plugin="colabdesign",
                contract_key="af2.AlphaFoldIterationMultimer",
                expected_op="af2_evoformer_fwd",
                source_repo="sokrypton__ColabDesign",
            ),
            TargetClassSpec(
                module_path="custom_design.colabdesign.af.model",
                rel_file="src/custom_design/colabdesign/af/model.py",
                class_name="mk_custom_af_model",
                plugin="colabdesign",
                contract_key="colabdesign.mk_custom_af_model._get_model",
                expected_op="af2_evoformer_fwd",
                source_repo="HardyLaboratory__PartialCraft",
                extra_method_names=("_get_model",),
                notes="PartialCraft outer hook class defining _get_model(cfg, callback=None).",
            ),
            TargetClassSpec(
                module_path="mber.models.colabdesign.model",
                rel_file="src/mber/models/colabdesign/model.py",
                class_name="AFModel",
                plugin="alphafold2",
                contract_key="mber.AFModel",
                expected_op="af2_evoformer_fwd",
                source_repo="manifoldbio__mber-open",
                notes="Subclasses mk_af_model; vendored AF2 stack lives under mber.models.alphafold.model.*.",
            ),
            TargetClassSpec(
                module_path="mber.models.alphafold.model.modules",
                rel_file="src/mber/models/alphafold/model/modules.py",
                class_name="AlphaFoldIteration",
                plugin="alphafold2",
                contract_key="af2.AlphaFoldIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="manifoldbio__mber-open",
            ),
            TargetClassSpec(
                module_path="mber.models.alphafold.model.modules",
                rel_file="src/mber/models/alphafold/model/modules.py",
                class_name="EvoformerIteration",
                plugin="alphafold2",
                contract_key="af2.EvoformerIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="manifoldbio__mber-open",
            ),
            TargetClassSpec(
                module_path="mber.models.alphafold.model.modules_multimer",
                rel_file="src/mber/models/alphafold/model/modules_multimer.py",
                class_name="AlphaFoldIteration",
                plugin="alphafold2",
                contract_key="af2.AlphaFoldIterationMultimer",
                expected_op="af2_evoformer_fwd",
                source_repo="manifoldbio__mber-open",
            ),
            TargetClassSpec(
                module_path="bindcraft.af.alphafold.model.modules",
                rel_file="bindcraft/af/alphafold/model/modules.py",
                class_name="AlphaFoldIteration",
                plugin="bindcraft2",
                contract_key="af2.AlphaFoldIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="PacesaLab__BindCraft2",
            ),
            TargetClassSpec(
                module_path="bindcraft.af.alphafold.model.modules",
                rel_file="bindcraft/af/alphafold/model/modules.py",
                class_name="EvoformerIteration",
                plugin="bindcraft2",
                contract_key="af2.EvoformerIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="PacesaLab__BindCraft2",
            ),
            TargetClassSpec(
                module_path="bindcraft.af.alphafold.model.modules_multimer",
                rel_file="bindcraft/af/alphafold/model/modules_multimer.py",
                class_name="AlphaFoldIteration",
                plugin="bindcraft2",
                contract_key="af2.AlphaFoldIterationMultimer",
                expected_op="af2_evoformer_fwd",
                source_repo="PacesaLab__BindCraft2",
            ),
            TargetClassSpec(
                module_path="colabfold.alphafold.models",
                rel_file="colabfold/alphafold/models.py",
                class_name="load_models_and_params",
                plugin="colabfold",
                contract_key="colabfold.load_models_and_params",
                expected_op="af2_evoformer_fwd",
                source_repo="sokrypton__ColabFold",
                entity_kind="function",
                notes="Returns list of 3-tuples (name, RunModel, haiku.Params); preload must inspect item[2], not item[1].",
            ),
            TargetClassSpec(
                module_path="alphafold.model.modules",
                rel_file="alphafold/model/modules.py",
                class_name="AlphaFoldIteration",
                plugin="alphafold2",
                contract_key="af2.AlphaFoldIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="google-deepmind__alphafold",
            ),
            TargetClassSpec(
                module_path="alphafold.model.modules",
                rel_file="alphafold/model/modules.py",
                class_name="EvoformerIteration",
                plugin="alphafold2",
                contract_key="af2.EvoformerIteration",
                expected_op="af2_evoformer_fwd",
                source_repo="google-deepmind__alphafold",
            ),
            TargetClassSpec(
                module_path="alphafold.model.modules_multimer",
                rel_file="alphafold/model/modules_multimer.py",
                class_name="AlphaFoldIteration",
                plugin="alphafold2",
                contract_key="af2.AlphaFoldIterationMultimer",
                expected_op="af2_evoformer_fwd",
                source_repo="google-deepmind__alphafold",
            ),
            TargetClassSpec(
                module_path="alphafold.model.folding",
                rel_file="alphafold/model/folding.py",
                class_name="StructureModule",
                plugin="alphafold2",
                contract_key="af2.StructureModule",
                expected_op="ipa_fwd",
                source_repo="google-deepmind__alphafold",
            ),
        ),
    ),
    "alphafold3": FamilySpec(
        family="alphafold3",
        package="alphafold3",
        upstream_repo="google-deepmind/alphafold3",
        default_version="3.0.5",
        default_source_repo="google-deepmind__alphafold3",
        trigger_modules=(
            "alphafold3.model.network.modules",
            "alphafold3.model.network.evoformer",
            "alphafold3.model.network.diffusion_transformer",
        ),
        targets=(
            TargetClassSpec(
                module_path="alphafold3.model.network.modules",
                rel_file="src/alphafold3/model/network/modules.py",
                class_name="PairFormerIteration",
                plugin="alphafold3",
                contract_key="af3.PairFormerIteration",
                expected_op="pairformer_fwd",
                disposition="native_candidate",
                notes=(
                    "Wave 2 Haiku Layer-2 adapter; capital F, pair-first args and (act, single_act) return "
                    "when with_single=True. Requires TRIATTN_END_BIAS_NO_TRANSPOSE (bit 7). Prepacked-weight "
                    "prerequisite: requires _afm_packed_slab, _afm_blocks + _afm_cfg, or an explicit backend; "
                    "stock Haiku instances without prepacked weights decline with 'missing_prepacked_weights'."
                ),
            ),
            TargetClassSpec(
                module_path="alphafold3.model.network.modules",
                rel_file="src/alphafold3/model/network/modules.py",
                class_name="EvoformerIteration",
                plugin="alphafold3",
                contract_key="af3.EvoformerIteration",
                expected_op="msa_module_fwd_jax",
                disposition="native_candidate",
                notes=(
                    "Wave 2 Haiku Layer-2 adapter; dict {'msa', 'pair'} in/out dispatching msa_module_fwd_jax "
                    "with OPM before MSAAttention (opm_after_pwa=0, opm_bias_after_mean=0), "
                    "TRIATTN_END_BIAS_NO_TRANSPOSE (bit 7), OPM_HAS_OUT_BIAS (bit 14), and column-uniform msa_mask. "
                    "Prepacked-weight prerequisite: requires _afm_packed_slab, _afm_blocks + _afm_cfg, or an "
                    "explicit backend; stock Haiku instances without prepacked weights decline with "
                    "'missing_prepacked_weights'."
                ),
            ),
            TargetClassSpec(
                module_path="alphafold3.model.network.evoformer",
                rel_file="src/alphafold3/model/network/evoformer.py",
                class_name="Evoformer",
                plugin="alphafold3",
                contract_key="af3.Evoformer",
                expected_op="pairformer_fwd",
                disposition="decline_verified",
                notes="Whole-trunk Haiku container taking (batch, prev, target_feat, key); intentionally unhooked (Layer-2 boundaries are EvoformerIteration and PairFormerIteration).",
            ),
            TargetClassSpec(
                module_path="alphafold3.model.network.diffusion_transformer",
                rel_file="src/alphafold3/model/network/diffusion_transformer.py",
                class_name="Transformer",
                plugin="alphafold3",
                contract_key="af3.Transformer",
                expected_op="diff_transformer_fwd",
                disposition="native_candidate",
                notes=(
                    "Wave 2 Haiku Layer-2 adapter; maps mask->seq_mask and pair_cond->z_in, expanding 2D [L, C] "
                    "activations to [1, L, C] and squeezing back (pair_cond=None, invalid super_block_size, "
                    "mismatched mask rank, and nonuniform batched masks decline). Prepacked-weight prerequisite: "
                    "requires _afm_packed_slab, _afm_blocks + _afm_cfg, or an explicit backend; stock Haiku "
                    "instances without prepacked weights decline with 'missing_prepacked_weights'."
                ),
            ),
        ),
    ),
    "disco": FamilySpec(
        family="disco",
        package="disco",
        upstream_repo="DISCO-design/DISCO",
        default_version="1.0.0",
        default_source_repo="DISCO-design__DISCO",
        trigger_modules=(
            "disco.model.modules.pairformer",
            "disco.model.modules.transformer",
            "disco.model.modules.diffusion",
        ),
        targets=(
            TargetClassSpec(
                module_path="disco.model.modules.pairformer",
                rel_file="disco/model/modules/pairformer.py",
                class_name="PairformerStack",
                plugin="protenix",
                contract_key="disco.PairformerStack.forward",
                expected_op="pairformer_fwd",
                disposition="native_candidate",
                notes="Wave 2 Layer-2 adapter via protenix plugin (pairformer_fwd; use_deepspeed_evo_attention/use_lma decline).",
            ),
            TargetClassSpec(
                module_path="disco.model.modules.transformer",
                rel_file="disco/model/modules/transformer.py",
                class_name="DiffusionTransformer",
                plugin="protenix",
                contract_key="disco.DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
                disposition="native_candidate",
                notes="Wave 2 Layer-2 adapter via protenix plugin (diff_transformer_fwd).",
            ),
            TargetClassSpec(
                module_path="disco.model.modules.transformer",
                rel_file="disco/model/modules/transformer.py",
                class_name="AtomTransformer",
                plugin="protenix",
                contract_key="disco.AtomTransformer.forward",
                expected_op="atom_transformer_fwd",
                disposition="native_candidate",
                notes="Wave 2 Layer-2 adapter via protenix plugin (atom_transformer_fwd with default_kv_mode='none').",
            ),
            TargetClassSpec(
                module_path="disco.model.modules.diffusion",
                rel_file="disco/model/modules/diffusion.py",
                class_name="DiffusionModule",
                plugin="protenix",
                contract_key="upstream_only",
                expected_op="none",
                disposition="expected_reference",
                notes="DISCO hoist scope wrapper for DiffusionTransformer and AtomTransformer via protenix plugin.",
            ),
            TargetClassSpec(
                module_path="disco.model.modules.diffusion",
                rel_file="disco/model/modules/diffusion.py",
                class_name="JointDiffusionModule",
                plugin="protenix",
                contract_key="upstream_only",
                expected_op="none",
                disposition="expected_reference",
                notes="DISCO JointDiffusionModule hoist scope wrapper for DiffusionTransformer and AtomTransformer via protenix plugin.",
            ),
        ),
    ),
}


# ---------------------------------------------------------------------------
# Leak hygiene helpers
# ---------------------------------------------------------------------------


def _iter_raw_strings(obj: Any, path: str = "$") -> list[tuple[str, str, str]]:
    """Collect ``(path, field_name, value)`` for raw strings without JSON escaping."""
    out: list[tuple[str, str, str]] = []
    stack: list[tuple[Any, str, str]] = [(obj, path, "")]
    while stack:
        cur, cur_path, field = stack.pop()
        if isinstance(cur, str):
            out.append((cur_path, field, cur))
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    out.append((f"{cur_path}<key>", "<key>", k))
                stack.append((v, f"{cur_path}.{k}", k if isinstance(k, str) else ""))
        elif isinstance(cur, (list, tuple, set, frozenset)):
            for idx, item in enumerate(cur):
                stack.append((item, f"{cur_path}[{idx}]", field))
    return out


def assert_no_local_paths(payload: Any, *, context: str = "snapshot") -> None:
    """Raise ``ValueError`` if *payload* embeds any local absolute path."""
    for loc, field, value in _iter_raw_strings(payload):
        if field == "source_file" and (value.startswith("/") or _WINDOWS_ABS_PATH_RE.match(value)):
            raise ValueError(
                f"Leak hygiene violation in {context} at {loc}: absolute source_file {value!r}"
            )
        for pat in _LEAK_PATTERNS:
            m = pat.search(value)
            if m is not None:
                raise ValueError(
                    f"Leak hygiene violation in {context} at {loc}: matched {m.group(0)!r}"
                )


def _sanitize_rel_path(path_str: str) -> str:
    norm = path_str.replace("\\", "/")
    for marker in ("site-packages/", "dist-packages/", "src/"):
        if marker in norm:
            return norm.split(marker, 1)[1].lstrip("/")
    norm = re.sub(r"^[A-Za-z]:/", "", norm)
    norm = re.sub(r"^[A-Za-z]:", "", norm)
    norm = norm.lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) > 4:
        return "/".join(parts[-4:])
    return "/".join(parts)


# ---------------------------------------------------------------------------
# AST signature & child-module extraction (zero imports)
# ---------------------------------------------------------------------------


def _unparse_safe(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _parse_ast_signature(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    args = fn_node.args
    params: list[dict[str, Any]] = []

    posonly = list(args.posonlyargs)
    regular = list(args.args)
    all_pos = posonly + regular
    pos_defaults_offset = len(all_pos) - len(args.defaults)

    for idx, arg in enumerate(all_pos):
        kind = "POSITIONAL_ONLY" if idx < len(posonly) else "POSITIONAL_OR_KEYWORD"
        has_default = idx >= pos_defaults_offset
        default_str = (
            _unparse_safe(args.defaults[idx - pos_defaults_offset]) if has_default else None
        )
        params.append(
            {
                "name": arg.arg,
                "kind": kind,
                "annotation": _unparse_safe(arg.annotation),
                "default": default_str,
                "has_default": has_default,
                "is_required": (not has_default) and arg.arg != "self",
            }
        )

    has_var_pos = args.vararg is not None
    if args.vararg is not None:
        params.append(
            {
                "name": args.vararg.arg,
                "kind": "VAR_POSITIONAL",
                "annotation": _unparse_safe(args.vararg.annotation),
                "default": None,
                "has_default": False,
                "is_required": False,
            }
        )

    for arg, def_node in zip(args.kwonlyargs, args.kw_defaults):
        has_default = def_node is not None
        params.append(
            {
                "name": arg.arg,
                "kind": "KEYWORD_ONLY",
                "annotation": _unparse_safe(arg.annotation),
                "default": _unparse_safe(def_node) if has_default else None,
                "has_default": has_default,
                "is_required": not has_default,
            }
        )

    has_var_kw = args.kwarg is not None
    if args.kwarg is not None:
        params.append(
            {
                "name": args.kwarg.arg,
                "kind": "VAR_KEYWORD",
                "annotation": _unparse_safe(args.kwarg.annotation),
                "default": None,
                "has_default": False,
                "is_required": False,
            }
        )

    raw_parts: list[str] = []
    posonly_done = False
    for idx, p in enumerate(params):
        if not posonly_done and posonly and idx == len(posonly):
            raw_parts.append("/")
            posonly_done = True
        prefix = "*" if p["kind"] == "VAR_POSITIONAL" else ("**" if p["kind"] == "VAR_KEYWORD" else "")
        piece = f"{prefix}{p['name']}"
        if p["annotation"]:
            piece += f": {p['annotation']}"
        if p["has_default"]:
            piece += f" = {p['default']}"
        raw_parts.append(piece)
    if posonly and not posonly_done:
        raw_parts.append("/")
    ret_ann = _unparse_safe(fn_node.returns)
    raw = f"({', '.join(raw_parts)})" + (f" -> {ret_ann}" if ret_ann else "")

    return {
        "raw": raw,
        "return_annotation": ret_ann,
        "has_var_positional": has_var_pos,
        "has_var_keyword": has_var_kw,
        "parameters": params,
    }


def _extract_self_assignments(init_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract child module assignments (``self.foo = Bar(...)``) and scalar attrs."""
    children: list[dict[str, Any]] = []
    attrs: dict[str, Any] = {}
    seen_children: set[str] = set()

    for node in ast.walk(init_node):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        if not (isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self"):
            continue
        attr_name = tgt.attr
        val = node.value
        if isinstance(val, ast.Call):
            callee = _unparse_safe(val.func) or "unknown"
            kw_map: dict[str, str] = {}
            for kw in val.keywords:
                if kw.arg is not None:
                    kw_text = _unparse_safe(kw.value)
                    if kw_text is not None:
                        kw_map[kw.arg] = kw_text
            pos_args = [_unparse_safe(a) or "?" for a in val.args]
            # Heuristic: distinguish submodule construction from nn.init / scalar helpers.
            short = callee.split(".")[-1]
            looks_module = bool(short) and (
                short[0].isupper()
                or callee.startswith(("nn.", "torch.nn."))
                or "norm" in short.lower()
                or "linear" in short.lower()
                or "layer" in short.lower()
                or "block" in short.lower()
                or "attn" in short.lower()
                or "attention" in short.lower()
                or "transformer" in short.lower()
                or "transition" in short.lower()
                or "embed" in short.lower()
                or "module" in short.lower()
            )
            if looks_module and attr_name not in seen_children:
                seen_children.add(attr_name)
                entry: dict[str, Any] = {"name": attr_name, "type": callee}
                if pos_args:
                    entry["args"] = pos_args
                if kw_map:
                    entry["kwargs"] = dict(sorted(kw_map.items()))
                children.append(entry)
            elif attr_name not in attrs:
                attrs[attr_name] = _unparse_safe(val)
        elif attr_name not in attrs:
            val_text = _unparse_safe(val)
            if val_text is not None and len(val_text) <= 80:
                attrs[attr_name] = val_text

    children.sort(key=lambda c: c["name"])
    return children, dict(sorted(attrs.items()))


def _resolve_point_projection_arity(
    tree: ast.Module,
    children: list[dict[str, Any]],
) -> tuple[str, str] | None:
    """Derive ``point_projection_arity`` and optional signature from module AST."""
    pt_child = next((c for c in children if c["name"] in ("linear_q_points", "to_q_points")), None)
    if pt_child is None:
        return None
    callee_short = pt_child["type"].split(".")[-1]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == callee_short:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    sig = _parse_ast_signature(item)
                    non_self = [p for p in sig["parameters"] if p["name"] != "self"]
                    return str(len(non_self)), sig["raw"]
    if callee_short == "Linear":
        return "1", ""
    return None


def _harvest_class_from_file(
    py_file: Path,
    spec: TargetClassSpec,
    source_root: Path,
    *,
    repo_label: str = "",
    commit: str = "",
) -> dict[str, Any]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=spec.rel_file)
    rel_src = py_file.relative_to(source_root).as_posix()

    if spec.entity_kind == "function":
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == spec.class_name:
                fn_node = node
                break
        if fn_node is None:
            raise LookupError(f"Function {spec.class_name!r} not found in {spec.rel_file}")
        attrs: dict[str, Any] = {"entity_kind": "function"}
        for k, v in spec.static_attrs:
            attrs[k] = v
        entry: dict[str, Any] = {
            "module_path": spec.module_path,
            "class_name": spec.class_name,
            "qualname": spec.class_name,
            "source_file": rel_src,
            "plugin": spec.plugin,
            "contract_key": spec.contract_key,
            "expected_op": spec.expected_op,
            "disposition": spec.disposition,
            "bases": [],
            "init_signature": None,
            "forward_signature": _parse_ast_signature(fn_node),
            "child_modules": [],
            "attributes": dict(sorted(attrs.items())),
        }
        if repo_label:
            entry["source_repo"] = repo_label
        if commit:
            entry["source_commit"] = commit
        if spec.notes:
            entry["notes"] = spec.notes
        return entry

    cls_node: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == spec.class_name:
            cls_node = node
            break
    if cls_node is None:
        raise LookupError(f"Class {spec.class_name!r} not found in {spec.rel_file}")

    init_node: ast.FunctionDef | None = None
    fwd_node: ast.FunctionDef | None = None
    call_node: ast.FunctionDef | None = None
    extra_wanted = set(spec.extra_method_names)
    extra_methods: dict[str, dict[str, Any]] = {}
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == "__init__":
                init_node = item
            elif item.name == "forward":
                fwd_node = item
            elif item.name == "__call__":
                call_node = item
                if "__call__" in extra_wanted:
                    extra_methods["__call__"] = _parse_ast_signature(item)
            elif item.name in extra_wanted:
                extra_methods[item.name] = _parse_ast_signature(item)

    if fwd_node is None and call_node is not None and "__call__" not in extra_methods:
        extra_methods["__call__"] = _parse_ast_signature(call_node)

    children: list[dict[str, Any]] = []
    attrs = {}
    if init_node is not None:
        children, attrs = _extract_self_assignments(init_node)

    fwd_sig = _parse_ast_signature(fwd_node) if fwd_node is not None else None
    if fwd_sig is None and spec.inherit_forward_from:
        base_rel, base_cls_name = spec.inherit_forward_from
        base_file = source_root / base_rel
        if not base_file.is_file():
            raise FileNotFoundError(
                f"Inherited forward base file not found for {spec.class_name}: {base_rel}"
            )
        base_tree = ast.parse(base_file.read_text(encoding="utf-8"), filename=base_rel)
        for bnode in base_tree.body:
            if isinstance(bnode, ast.ClassDef) and bnode.name == base_cls_name:
                for bitem in bnode.body:
                    if isinstance(bitem, ast.FunctionDef) and bitem.name == "forward":
                        fwd_sig = _parse_ast_signature(bitem)
                        attrs["forward_inherited_from"] = base_cls_name
                        break
                break
        if fwd_sig is None:
            raise LookupError(f"Inherited forward method not found on {base_cls_name!r} in {base_rel}")

    pt_info = _resolve_point_projection_arity(tree, children)
    if pt_info is not None:
        attrs.setdefault("point_projection_arity", pt_info[0])
        if pt_info[1]:
            attrs.setdefault("point_projection_signature", pt_info[1])
    for k, v in spec.static_attrs:
        attrs[k] = v

    entry = {
        "module_path": spec.module_path,
        "class_name": spec.class_name,
        "qualname": spec.class_name,
        "source_file": rel_src,
        "plugin": spec.plugin,
        "contract_key": spec.contract_key,
        "expected_op": spec.expected_op,
        "disposition": spec.disposition,
        "bases": [_unparse_safe(b) or "?" for b in cls_node.bases],
        "init_signature": _parse_ast_signature(init_node) if init_node is not None else None,
        "forward_signature": fwd_sig,
        "child_modules": children,
        "attributes": dict(sorted(attrs.items())),
    }
    if repo_label:
        entry["source_repo"] = repo_label
    if commit:
        entry["source_commit"] = commit
    if extra_methods:
        entry["extra_methods"] = dict(sorted(extra_methods.items()))
    if spec.notes:
        entry["notes"] = spec.notes
    return entry


def _repo_label_from_dir_name(dir_name: str) -> str:
    return dir_name.replace("__", "/", 1) if "__" in dir_name else dir_name


def _detect_git_commit(repo_dir: Path) -> str:
    for git_dir in (repo_dir, repo_dir.parent):
        if (git_dir / ".git").exists():
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(git_dir), "rev-parse", "--short=8", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                if out:
                    return out
            except (OSError, subprocess.CalledProcessError):
                pass
    return "unknown"


def _detect_source_version_and_commit(source_root: Path, family: FamilySpec) -> tuple[str, str]:
    version = family.default_version

    # Try package version.py files first.
    for cand in (
        source_root / family.package / "version.py",
        source_root / "src" / family.package / "version.py",
        source_root / family.package / "__init__.py",
        source_root / "src" / family.package / "__init__.py",
    ):
        if cand.is_file():
            m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', cand.read_text(encoding="utf-8", errors="replace"))
            if m:
                version = m.group(1)
                break
    else:
        for pp in (source_root / "pyproject.toml", source_root / "boltz_ph" / "pyproject.toml", source_root / "setup.py"):
            if pp.is_file():
                txt = pp.read_text(encoding="utf-8", errors="replace")
                m = re.search(r'^(?:version\s*=\s*"([^"]+)"|\s*version\s*=\s*["\']([^"\']+)["\'])', txt, re.M)
                if m:
                    cand_ver = (m.group(1) or m.group(2) or "").strip()
                    if cand_ver and any(ch.isdigit() for ch in cand_ver):
                        version = cand_ver
                        break

    commit = _detect_git_commit(source_root)
    return version, commit


def _resolve_target_py_file(eff_root: Path, family: str, target: TargetClassSpec) -> Path:
    py_path = eff_root / target.rel_file
    if py_path.is_file():
        return py_path
    alt = eff_root / target.rel_file.removeprefix("src/")
    if alt.is_file():
        return alt
    raise FileNotFoundError(
        f"Source file not found for {family}:{target.class_name}: {target.rel_file}"
    )


def harvest_from_source(family: str, source_root: Path) -> dict[str, Any]:
    """Harvest a single-repo family snapshot statically via AST from a local checkout."""
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family {family!r}; expected one of {sorted(FAMILY_SPECS)}")
    spec = FAMILY_SPECS[family]
    unique_repos = {t.source_repo for t in spec.targets if t.source_repo}
    if len(unique_repos) > 1:
        raise ValueError(
            f"Family {family!r} spans multiple repos {sorted(unique_repos)}; use --source-root-dir."
        )
    eff_root = source_root
    if spec.default_source_subdir and (source_root / spec.default_source_subdir).is_dir():
        eff_root = source_root / spec.default_source_subdir
    version, commit = _detect_source_version_and_commit(eff_root, spec)

    classes: list[dict[str, Any]] = []
    for target in spec.targets:
        py_path = _resolve_target_py_file(eff_root, family, target)
        classes.append(_harvest_class_from_file(py_path, target, eff_root))

    snapshot: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "family": spec.family,
        "package": spec.package,
        "version": version,
        "commit": commit,
        "source_kind": "source_ast",
        "upstream_repo": spec.upstream_repo,
        "trigger_modules": list(spec.trigger_modules),
        "classes": classes,
    }
    assert_no_local_paths(snapshot, context=f"snapshot:{family}")
    return snapshot


def harvest_from_source_root_dir(family: str, source_root_dir: Path) -> dict[str, Any]:
    """Harvest a single- or multi-repo family from a directory of ``<owner>__<repo>`` clones."""
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family {family!r}; expected one of {sorted(FAMILY_SPECS)}")
    spec = FAMILY_SPECS[family]
    repo_names = sorted({t.source_repo or spec.default_source_repo for t in spec.targets})
    if not all(repo_names):
        raise ValueError(f"Family {family!r} lacks source_repo metadata for --source-root-dir.")

    is_multi = len(repo_names) > 1
    repo_commits: dict[str, str] = {}
    classes: list[dict[str, Any]] = []

    for target in spec.targets:
        repo_dir_name = target.source_repo or spec.default_source_repo
        repo_dir = source_root_dir / repo_dir_name
        if not repo_dir.is_dir():
            raise FileNotFoundError(
                f"Upstream repo checkout missing for {family}:{target.class_name}: {repo_dir_name}"
            )
        subdir = target.source_subdir or spec.default_source_subdir
        eff_root = (repo_dir / subdir) if (subdir and (repo_dir / subdir).is_dir()) else repo_dir
        repo_label = _repo_label_from_dir_name(repo_dir_name)
        if repo_label not in repo_commits:
            repo_commits[repo_label] = _detect_git_commit(repo_dir)
        py_path = _resolve_target_py_file(eff_root, family, target)
        classes.append(
            _harvest_class_from_file(
                py_path,
                target,
                eff_root,
                repo_label=repo_label if is_multi else "",
                commit=repo_commits[repo_label] if is_multi else "",
            )
        )

    if is_multi:
        version = spec.default_version
        commit = "multi"
    else:
        sole_dir = source_root_dir / repo_names[0]
        sole_root = (
            (sole_dir / spec.default_source_subdir)
            if (spec.default_source_subdir and (sole_dir / spec.default_source_subdir).is_dir())
            else sole_dir
        )
        version, commit = _detect_source_version_and_commit(sole_root, spec)

    snapshot: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "family": spec.family,
        "package": spec.package,
        "version": version,
        "commit": commit,
        "source_kind": "source_ast",
        "upstream_repo": spec.upstream_repo,
        "trigger_modules": list(spec.trigger_modules),
        "classes": classes,
    }
    if is_multi:
        snapshot["source_commits"] = dict(sorted(repo_commits.items()))
    assert_no_local_paths(snapshot, context=f"snapshot:{family}")
    return snapshot


# ---------------------------------------------------------------------------
# Live environment extractor (--from-env, meta-device safe, zero weight downloads)
# ---------------------------------------------------------------------------


def _serialize_inspect_signature(fn: Any) -> dict[str, Any] | None:
    if fn is None or not callable(fn):
        return None
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params: list[dict[str, Any]] = []
    has_var_pos = False
    has_var_kw = False
    for p in sig.parameters.values():
        kind_name = p.kind.name
        if kind_name == "VAR_POSITIONAL":
            has_var_pos = True
        elif kind_name == "VAR_KEYWORD":
            has_var_kw = True
        ann_str = None
        if p.annotation is not inspect.Parameter.empty:
            ann_str = _format_annotation(p.annotation)
        has_default = p.default is not inspect.Parameter.empty
        def_str = repr(p.default) if has_default else None
        params.append(
            {
                "name": p.name,
                "kind": kind_name,
                "annotation": ann_str,
                "default": def_str,
                "has_default": has_default,
                "is_required": (not has_default) and p.name != "self" and kind_name not in ("VAR_POSITIONAL", "VAR_KEYWORD"),
            }
        )
    ret_ann = None if sig.return_annotation is inspect.Signature.empty else _format_annotation(sig.return_annotation)
    return {
        "raw": str(sig),
        "return_annotation": ret_ann,
        "has_var_positional": has_var_pos,
        "has_var_keyword": has_var_kw,
        "parameters": params,
    }


def _format_annotation(ann: Any) -> str:
    if isinstance(ann, str):
        return ann
    if getattr(ann, "__module__", "") == "builtins" and hasattr(ann, "__name__"):
        return str(ann.__name__)
    text = str(ann)
    return text.replace("<class '", "").replace("'>", "")


def harvest_from_env(family: str, *, allow_missing: bool = False) -> dict[str, Any] | None:
    """Inspect installed upstream Python packages via ``inspect.signature`` + meta device."""
    import importlib
    import importlib.metadata

    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family {family!r}; expected one of {sorted(FAMILY_SPECS)}")
    spec = FAMILY_SPECS[family]
    classes: list[dict[str, Any]] = []
    missing: list[str] = []
    target_counts: dict[str, int] = {}
    for target in spec.targets:
        base = f"{target.module_path}.{target.class_name}"
        target_counts[base] = target_counts.get(base, 0) + 1

    def _missing_key(target: TargetClassSpec) -> str:
        base = f"{target.module_path}.{target.class_name}"
        if target_counts.get(base, 0) > 1 and target.source_repo:
            return f"{_repo_label_from_dir_name(target.source_repo)}:{base}"
        return base

    for target in spec.targets:
        try:
            mod = importlib.import_module(target.module_path)
        except (ImportError, ModuleNotFoundError):
            missing.append(_missing_key(target))
            continue
        obj = getattr(mod, target.class_name, None)
        mod_file = getattr(mod, "__file__", None) or target.rel_file

        if target.entity_kind == "function":
            if not callable(obj) or isinstance(obj, type):
                missing.append(_missing_key(target))
                continue
            attrs: dict[str, Any] = {"entity_kind": "function"}
            for k, v in target.static_attrs:
                attrs[k] = v
            entry: dict[str, Any] = {
                "module_path": target.module_path,
                "class_name": target.class_name,
                "qualname": getattr(obj, "__qualname__", target.class_name),
                "source_file": _sanitize_rel_path(str(mod_file)),
                "plugin": target.plugin,
                "contract_key": target.contract_key,
                "expected_op": target.expected_op,
                "disposition": target.disposition,
                "bases": [],
                "init_signature": None,
                "forward_signature": _serialize_inspect_signature(obj),
                "child_modules": [],
                "attributes": dict(sorted(attrs.items())),
            }
            if target.source_repo:
                entry["source_repo"] = _repo_label_from_dir_name(target.source_repo)
            if target.notes:
                entry["notes"] = target.notes
            classes.append(entry)
            continue

        if not isinstance(obj, type):
            missing.append(_missing_key(target))
            continue

        cls = obj
        entry = {
            "module_path": target.module_path,
            "class_name": target.class_name,
            "qualname": getattr(cls, "__qualname__", target.class_name),
            "source_file": _sanitize_rel_path(str(mod_file)),
            "plugin": target.plugin,
            "contract_key": target.contract_key,
            "expected_op": target.expected_op,
            "disposition": target.disposition,
            "bases": [b.__name__ for b in cls.__bases__],
            "init_signature": _serialize_inspect_signature(getattr(cls, "__init__", None)),
            "forward_signature": _serialize_inspect_signature(getattr(cls, "forward", None)),
            "child_modules": [],
            "attributes": {},
        }
        if target.source_repo:
            entry["source_repo"] = _repo_label_from_dir_name(target.source_repo)
        extra: dict[str, Any] = {}
        method_candidates = list(target.extra_method_names)
        if getattr(cls, "forward", None) is None and "__call__" not in method_candidates:
            method_candidates.append("__call__")
        for mname in method_candidates:
            mfn = getattr(cls, mname, None)
            if callable(mfn):
                msig = _serialize_inspect_signature(mfn)
                if msig is not None:
                    extra[mname] = msig
        if extra:
            entry["extra_methods"] = dict(sorted(extra.items()))
        if target.notes:
            entry["notes"] = target.notes
        classes.append(entry)

    if not classes:
        if allow_missing:
            return None
        raise RuntimeError(f"No classes for family {family!r} are importable in this env: {missing}")

    try:
        pkg_version = importlib.metadata.version(spec.package)
    except importlib.metadata.PackageNotFoundError:
        pkg_version = spec.default_version

    snapshot: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "family": spec.family,
        "package": spec.package,
        "version": pkg_version,
        "commit": "env",
        "source_kind": "live_env_inspect",
        "upstream_repo": spec.upstream_repo,
        "trigger_modules": list(spec.trigger_modules),
        "classes": classes,
    }
    if missing:
        snapshot["missing_classes"] = sorted(missing)
    assert_no_local_paths(snapshot, context=f"env_snapshot:{family}")
    return snapshot


# ---------------------------------------------------------------------------
# Log parser for live inspect captures (e.g. ef2_classes_inspect.log)
# ---------------------------------------------------------------------------


def parse_inspect_log(log_path: Path) -> dict[str, dict[str, Any]]:
    """Parse ``=== ClassName: <class 'mod.Class'> ===`` blocks from a live inspect log."""
    text = log_path.read_text(encoding="utf-8")
    out: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None
    cur_qual: str | None = None
    for line in text.splitlines():
        m_hdr = re.match(r"^===\s+(\w+):\s+<class\s+'([^']+)'>\s+===$", line.strip())
        if m_hdr:
            cur_name = m_hdr.group(1)
            cur_qual = m_hdr.group(2)
            out[cur_name] = {
                "full_path": cur_qual,
                "forward_sig_raw": None,
                "init_sig_raw": None,
            }
            continue
        if line.startswith("=== ") and cur_name is not None:
            cur_name = None
            continue
        if cur_name is not None:
            s = line.strip()
            if s.startswith("forward sig:"):
                out[cur_name]["forward_sig_raw"] = s.split("forward sig:", 1)[1].strip()
            elif s.startswith("init sig:"):
                out[cur_name]["init_sig_raw"] = s.split("init sig:", 1)[1].strip()
    return out


# ---------------------------------------------------------------------------
# Snapshot diff & verification (--verify-snapshots)
# ---------------------------------------------------------------------------


_COMPATIBLE_KIND_CHANGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("KEYWORD_ONLY", "POSITIONAL_OR_KEYWORD"),
        ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"),
    }
)


def _ambiguous_base_keys(*class_lists: list[dict[str, Any]]) -> set[str]:
    """Return ``module_path.class_name`` keys that collide within or across snapshots."""
    ambiguous: set[str] = set()
    repos_by_base: dict[str, set[str]] = {}
    for classes in class_lists:
        counts: dict[str, int] = {}
        for c in classes:
            base = f"{c['module_path']}.{c['class_name']}"
            counts[base] = counts.get(base, 0) + 1
            sr = c.get("source_repo")
            if sr:
                repos_by_base.setdefault(base, set()).add(sr)
        for base, cnt in counts.items():
            if cnt > 1:
                ambiguous.add(base)
    for base, repos in repos_by_base.items():
        if len(repos) > 1:
            ambiguous.add(base)
    return ambiguous


def _entry_key_map(
    classes: list[dict[str, Any]],
    *,
    ambiguous_bases: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    if ambiguous_bases is None:
        ambiguous_bases = _ambiguous_base_keys(classes)
    out: dict[str, dict[str, Any]] = {}
    for c in classes:
        base = f"{c['module_path']}.{c['class_name']}"
        sr = c.get("source_repo")
        key = f"{sr}:{base}" if (base in ambiguous_bases and sr) else base
        out[key] = c
    return out


def _diff_signature(
    cls_key: str,
    method_name: str,
    expected_sig: dict[str, Any] | None,
    actual_sig: dict[str, Any] | None,
    drifts: list[dict[str, Any]],
    *,
    is_forward: bool,
) -> None:
    def _emit(payload: dict[str, Any]) -> None:
        if not is_forward:
            payload = {**payload, "method": method_name}
        drifts.append(payload)

    if (expected_sig is None) != (actual_sig is None):
        _emit(
            {
                "severity": "error",
                "class": cls_key,
                "kind": "forward_presence_changed" if is_forward else "method_presence_changed",
            }
        )
        return
    if expected_sig is None or actual_sig is None:
        return

    ep = [p for p in expected_sig.get("parameters", []) if p["name"] != "self"]
    ap = [p for p in actual_sig.get("parameters", []) if p["name"] != "self"]
    ep_map = {p["name"]: p for p in ep}
    ap_map = {p["name"]: p for p in ap}

    for pname in sorted(ep_map):
        if pname not in ap_map:
            _emit({"severity": "error", "class": cls_key, "kind": "removed_param", "param": pname})
        else:
            if ep_map[pname]["is_required"] != ap_map[pname]["is_required"]:
                _emit(
                    {
                        "severity": "error",
                        "class": cls_key,
                        "kind": "requiredness_changed",
                        "param": pname,
                        "expected": ep_map[pname]["is_required"],
                        "actual": ap_map[pname]["is_required"],
                    }
                )
            if ep_map[pname]["kind"] != ap_map[pname]["kind"]:
                exp_kind = ep_map[pname]["kind"]
                act_kind = ap_map[pname]["kind"]
                sev = "warning" if (exp_kind, act_kind) in _COMPATIBLE_KIND_CHANGES else "error"
                _emit(
                    {
                        "severity": sev,
                        "class": cls_key,
                        "kind": "param_kind_changed",
                        "param": pname,
                        "expected": exp_kind,
                        "actual": act_kind,
                    }
                )
            if (
                ep_map[pname].get("has_default")
                and ap_map[pname].get("has_default")
                and ep_map[pname].get("default") != ap_map[pname].get("default")
            ):
                _emit(
                    {
                        "severity": "warning",
                        "class": cls_key,
                        "kind": "default_changed",
                        "param": pname,
                        "expected": ep_map[pname].get("default"),
                        "actual": ap_map[pname].get("default"),
                    }
                )
    for pname in sorted(ap_map):
        if pname not in ep_map:
            sev = "error" if ap_map[pname]["is_required"] else "warning"
            _emit(
                {
                    "severity": sev,
                    "class": cls_key,
                    "kind": "added_param",
                    "param": pname,
                    "is_required": ap_map[pname]["is_required"],
                    "default": ap_map[pname]["default"],
                }
            )
    exp_pos = [p["name"] for p in ep if p["kind"] in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")]
    act_pos = [p["name"] for p in ap if p["kind"] in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")]
    common_len = min(len(exp_pos), len(act_pos))
    if exp_pos[:common_len] != act_pos[:common_len]:
        _emit(
            {
                "severity": "error",
                "class": cls_key,
                "kind": "positional_order_changed",
                "expected": exp_pos[:common_len],
                "actual": act_pos[:common_len],
            }
        )
    for flag, kind_name in (
        ("has_var_positional", "var_positional_removed"),
        ("has_var_keyword", "var_keyword_removed"),
    ):
        if bool(expected_sig.get(flag)) and not bool(actual_sig.get(flag)):
            _emit({"severity": "error", "class": cls_key, "kind": kind_name})


def diff_snapshots(expected: dict[str, Any], actual: dict[str, Any]) -> list[dict[str, Any]]:
    """Return structured list of API compatibility drifts across ``forward`` and ``extra_methods``."""
    drifts: list[dict[str, Any]] = []
    exp_list = expected.get("classes", [])
    act_list = actual.get("classes", [])
    ambiguous = _ambiguous_base_keys(exp_list, act_list)
    exp_classes = _entry_key_map(exp_list, ambiguous_bases=ambiguous)
    act_classes = _entry_key_map(act_list, ambiguous_bases=ambiguous)
    missing_set = set(actual.get("missing_classes", []))

    for key in sorted(exp_classes):
        if key not in act_classes:
            if key in missing_set:
                drifts.append({"severity": "error", "class": key, "kind": "missing_class"})
            else:
                drifts.append({"severity": "warning", "class": key, "kind": "not_collected"})
            continue
        ec = exp_classes[key]
        ac = act_classes[key]
        _diff_signature(
            key,
            "forward",
            ec.get("forward_signature"),
            ac.get("forward_signature"),
            drifts,
            is_forward=True,
        )
        exp_extra = ec.get("extra_methods") or {}
        act_extra = ac.get("extra_methods") or {}
        for mname in sorted(set(exp_extra) | set(act_extra)):
            if mname not in act_extra:
                drifts.append(
                    {
                        "severity": "error",
                        "class": key,
                        "kind": "missing_method",
                        "method": mname,
                    }
                )
            elif mname not in exp_extra:
                drifts.append(
                    {
                        "severity": "warning",
                        "class": key,
                        "kind": "added_method",
                        "method": mname,
                    }
                )
            else:
                _diff_signature(
                    key,
                    mname,
                    exp_extra[mname],
                    act_extra[mname],
                    drifts,
                    is_forward=False,
                )
    return drifts


def validate_snapshot_schema(snapshot: dict[str, Any]) -> list[str]:
    """Validate required fields, disposition enum, key uniqueness, and leak hygiene."""
    errors: list[str] = []
    for req in ("schema_version", "family", "package", "version", "source_kind", "trigger_modules", "classes"):
        if req not in snapshot:
            errors.append(f"missing top-level key {req!r}")
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version: {snapshot.get('schema_version')!r}")
    if not isinstance(snapshot.get("trigger_modules"), list) or not snapshot["trigger_modules"]:
        errors.append("trigger_modules must be a non-empty list")
    if not isinstance(snapshot.get("classes"), list) or not snapshot["classes"]:
        errors.append("classes must be a non-empty list")
    try:
        assert_no_local_paths(snapshot, context=str(snapshot.get("family", "unknown")))
    except ValueError as exc:
        errors.append(str(exc))
    seen_keys: set[tuple[str, str, str]] = set()
    for cls in snapshot.get("classes", []):
        for req in ("module_path", "class_name", "plugin", "contract_key", "expected_op", "disposition"):
            if req not in cls:
                errors.append(f"class {cls.get('class_name')!r} missing key {req!r}")
        disp = cls.get("disposition")
        if disp is not None and disp not in _VALID_DISPOSITIONS:
            errors.append(
                f"class {cls.get('class_name')!r} has invalid disposition {disp!r}; "
                f"expected one of {sorted(_VALID_DISPOSITIONS)}"
            )
        dedup_key = (cls.get("source_repo", ""), cls.get("module_path", ""), cls.get("class_name", ""))
        if dedup_key in seen_keys:
            errors.append(f"duplicate class entry {dedup_key!r}")
        seen_keys.add(dedup_key)
    return errors


def _write_snapshot(snapshot: dict[str, Any], out_path: Path) -> None:
    assert_no_local_paths(snapshot, context=str(out_path.name))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harvest and verify zero-GPU upstream API contract snapshots for ariax-formers."
    )
    parser.add_argument("--family", action="append", choices=sorted(FAMILY_SPECS), help="Target family (repeatable; defaults to all applicable).")
    parser.add_argument("--from-source", type=Path, help="Local single-repo upstream checkout root for importless AST harvesting.")
    parser.add_argument("--source-root-dir", type=Path, help="Directory of <owner>__<repo> upstream checkouts for single- and multi-repo AST harvesting.")
    parser.add_argument("--from-env", action="store_true", help="Inspect installed upstream packages in the active Python environment.")
    parser.add_argument("--parse-inspect-log", type=Path, help="Parse a live inspect log (used with --family esmfold2_hf).")
    parser.add_argument("--verify-snapshots", action="store_true", help="Diff harvested specs (or validate schema) against committed snapshots.")
    parser.add_argument("--snapshot-dir", type=Path, default=_DEFAULT_SNAPSHOT_DIR, help="Directory containing committed snapshot JSON files.")
    parser.add_argument("--output-dir", type=Path, help="Write harvested snapshot JSON files to this directory.")
    parser.add_argument("--allow-missing", action="store_true", help="Do not fail when optional upstream packages are absent in --from-env mode.")
    parser.add_argument("--report-json", type=Path, help="Optional path to write structured drift/verification report JSON.")
    args = parser.parse_args(argv)

    source_modes = sum(bool(x) for x in (args.from_source, args.source_root_dir, args.from_env))
    if source_modes > 1:
        parser.error("Specify at most one of --from-source, --source-root-dir, or --from-env.")

    families = args.family or sorted(FAMILY_SPECS)
    report: dict[str, Any] = {"mode": "", "families": {}, "errors": 0, "warnings": 0}
    exit_code = 0

    if args.source_root_dir is not None:
        report["mode"] = "source_root_dir"
        if not args.source_root_dir.is_dir():
            print(f"ERROR: --source-root-dir directory does not exist: {args.source_root_dir}", file=sys.stderr)
            return 2
        for fam in families:
            if not FAMILY_SPECS[fam].ast_harvestable:
                if args.family is not None:
                    parser.error(f"Family {fam!r} is not AST-harvestable (uses live inspect log).")
                report["families"][fam] = {"status": "skipped_non_ast", "drifts": []}
                continue
            snap = harvest_from_source_root_dir(fam, args.source_root_dir)
            if args.verify_snapshots:
                snap_path = args.snapshot_dir / f"{fam}.json"
                if not snap_path.is_file():
                    report["families"][fam] = {"status": "missing_snapshot", "drifts": []}
                    report["errors"] += 1
                    exit_code = 1
                    continue
                expected = json.loads(snap_path.read_text(encoding="utf-8"))
                drifts = diff_snapshots(expected, snap)
                errs = sum(1 for d in drifts if d["severity"] == "error")
                warns = sum(1 for d in drifts if d["severity"] == "warning")
                report["families"][fam] = {"status": "drift" if drifts else "ok", "drifts": drifts}
                report["errors"] += errs
                report["warnings"] += warns
                if errs > 0:
                    exit_code = 1
            if args.output_dir is not None:
                _write_snapshot(snap, args.output_dir / f"{fam}.json")
                print(f"Wrote {args.output_dir / f'{fam}.json'} ({len(snap['classes'])} classes)")
            elif not args.verify_snapshots:
                print(json.dumps(snap, indent=2, sort_keys=True))

    elif args.from_source is not None:
        report["mode"] = "from_source"
        if not args.from_source.is_dir():
            print(f"ERROR: --from-source directory does not exist: {args.from_source}", file=sys.stderr)
            return 2
        if args.family is None:
            parser.error("--from-source requires explicit --family.")
        for fam in families:
            snap = harvest_from_source(fam, args.from_source)
            if args.verify_snapshots:
                snap_path = args.snapshot_dir / f"{fam}.json"
                expected = json.loads(snap_path.read_text(encoding="utf-8"))
                drifts = diff_snapshots(expected, snap)
                errs = sum(1 for d in drifts if d["severity"] == "error")
                warns = sum(1 for d in drifts if d["severity"] == "warning")
                report["families"][fam] = {"status": "drift" if drifts else "ok", "drifts": drifts}
                report["errors"] += errs
                report["warnings"] += warns
                if errs > 0:
                    exit_code = 1
            if args.output_dir is not None:
                _write_snapshot(snap, args.output_dir / f"{fam}.json")
                print(f"Wrote {args.output_dir / f'{fam}.json'} ({len(snap['classes'])} classes)")
            elif not args.verify_snapshots:
                print(json.dumps(snap, indent=2, sort_keys=True))

    elif args.parse_inspect_log is not None:
        report["mode"] = "parse_inspect_log"
        parsed = parse_inspect_log(args.parse_inspect_log)
        print(json.dumps(parsed, indent=2, sort_keys=True))

    elif args.from_env:
        report["mode"] = "from_env"
        for fam in families:
            snap = harvest_from_env(fam, allow_missing=args.allow_missing)
            if snap is None:
                report["families"][fam] = {"status": "skipped_missing", "drifts": []}
                continue
            if args.verify_snapshots:
                snap_path = args.snapshot_dir / f"{fam}.json"
                if not snap_path.is_file():
                    report["families"][fam] = {"status": "no_snapshot", "drifts": []}
                    continue
                expected = json.loads(snap_path.read_text(encoding="utf-8"))
                drifts = diff_snapshots(expected, snap)
                errs = sum(1 for d in drifts if d["severity"] == "error")
                warns = sum(1 for d in drifts if d["severity"] == "warning")
                report["families"][fam] = {
                    "status": "drift" if drifts else "ok",
                    "version": snap.get("version"),
                    "drifts": drifts,
                }
                report["errors"] += errs
                report["warnings"] += warns
                if errs > 0:
                    exit_code = 1
            if args.output_dir is not None:
                _write_snapshot(snap, args.output_dir / f"{fam}.json")
                print(f"Wrote {args.output_dir / f'{fam}.json'} ({len(snap['classes'])} classes)")

    elif args.verify_snapshots:
        report["mode"] = "verify_schema"
        for fam in families:
            snap_path = args.snapshot_dir / f"{fam}.json"
            if not snap_path.is_file():
                report["families"][fam] = {"status": "missing_snapshot", "errors": [f"missing {snap_path.name}"]}
                report["errors"] += 1
                exit_code = 1
                continue
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            errs = validate_snapshot_schema(snap)
            report["families"][fam] = {
                "status": "invalid" if errs else "ok",
                "class_count": len(snap.get("classes", [])),
                "errors": errs,
            }
            if errs:
                report["errors"] += len(errs)
                exit_code = 1
    else:
        parser.error("Provide one of --from-source, --source-root-dir, --from-env, --parse-inspect-log, or --verify-snapshots.")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.verify_snapshots:
        print(json.dumps(report, indent=2, sort_keys=True))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
