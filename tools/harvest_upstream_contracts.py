#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Zero-GPU upstream API contract harvester and drift verifier for ``ariax-formers``.

Extracts deterministic JSON contract snapshots (module paths, class names,
``forward``/``__init__`` parameter signatures, child module trees, and key
structural attributes) from:

  1. ``--from-source PATH``: importless static Python AST extraction from a local
     upstream repository checkout (zero package installation, zero weights).
  2. ``--from-env``: live ``inspect.signature`` + optional ``torch.device("meta")``
     tiny-config instantiation inside the active Python / ephemeral ``uv`` venv
     (zero multi-GB weight downloads).
  3. ``--parse-inspect-log PATH``: deterministic parsing of live signature
     inspection logs (e.g. ``ef2_classes_inspect.log``).
  4. ``--verify-snapshots``: structural diff of freshly harvested specs against
     committed snapshots under ``tests/contracts/snapshots/*.json`` for weekly
     drift detection.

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

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SNAPSHOT_DIR = _REPO_ROOT / "tests" / "contracts" / "snapshots"

_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/Users/[^/\s\"']+"),
    re.compile(r"/home/[^/\s\"']+"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+"),
)


@dataclass(frozen=True)
class TargetClassSpec:
    """Declarative specification for harvesting a single upstream class."""

    module_path: str
    rel_file: str
    class_name: str
    plugin: str
    contract_key: str
    expected_op: str
    disposition: str = "native_candidate"
    notes: str = ""
    tiny_factory_hint: str = ""


@dataclass(frozen=True)
class FamilySpec:
    """Declarative specification for an upstream model family."""

    family: str
    package: str
    upstream_repo: str
    default_version: str
    trigger_modules: tuple[str, ...]
    targets: tuple[TargetClassSpec, ...]


FAMILY_SPECS: dict[str, FamilySpec] = {
    "opendde": FamilySpec(
        family="opendde",
        package="opendde",
        upstream_repo="opendde",
        default_version="2.0.0",
        trigger_modules=(
            "opendde.model.modules.pairformer",
            "opendde.model.modules.transformer",
            "opendde.model.modules.diffusion",
            "opendde.model.opendde",
            "opendde.model.utils",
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
                notes="OpenDDE 2.0.0 ships StructuralTokenExpander (no StructuralTokenRefiner class in this checkout).",
            ),
        ),
    ),
    "boltz2": FamilySpec(
        family="boltz2",
        package="boltz",
        upstream_repo="boltz",
        default_version="2.2.1",
        trigger_modules=(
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
        ),
        targets=(
            TargetClassSpec(
                module_path="boltz.model.layers.pairformer",
                rel_file="src/boltz/model/layers/pairformer.py",
                class_name="PairformerModule",
                plugin="boltz2",
                contract_key="boltz2.PairformerModule.forward",
                expected_op="pairformer_fwd",
            ),
            TargetClassSpec(
                module_path="boltz.model.layers.pairformer",
                rel_file="src/boltz/model/layers/pairformer.py",
                class_name="PairformerNoSeqModule",
                plugin="boltz2",
                contract_key="boltz2.PairformerNoSeqModule.forward",
                expected_op="pair_only_fwd",
            ),
            TargetClassSpec(
                module_path="boltz.model.modules.trunkv2",
                rel_file="src/boltz/model/modules/trunkv2.py",
                class_name="MSAModule",
                plugin="boltz2",
                contract_key="boltz2.MSAModule.forward[dict]",
                expected_op="msa_module_fwd",
            ),
            TargetClassSpec(
                module_path="boltz.model.modules.transformersv2",
                rel_file="src/boltz/model/modules/transformersv2.py",
                class_name="DiffusionTransformer",
                plugin="boltz2",
                contract_key="DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
                notes="Uses precomputed packed bias [B, N, M, L*H] sliced per layer.",
            ),
            TargetClassSpec(
                module_path="boltz.model.modules.transformersv2",
                rel_file="src/boltz/model/modules/transformersv2.py",
                class_name="DiffusionTransformerLayer",
                plugin="boltz2",
                contract_key="DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
            ),
            TargetClassSpec(
                module_path="boltz.model.modules.transformersv2",
                rel_file="src/boltz/model/modules/transformersv2.py",
                class_name="AtomTransformer",
                plugin="boltz2",
                contract_key="AtomTransformer.forward",
                expected_op="atom_transformer_fwd",
                notes="Local window atom transformer accepting (q, c, bias, to_keys, mask, multiplicity).",
            ),
            TargetClassSpec(
                module_path="boltz.model.modules.diffusionv2",
                rel_file="src/boltz/model/modules/diffusionv2.py",
                class_name="AtomDiffusion",
                plugin="boltz2",
                contract_key="upstream_only",
                expected_op="diff_edm_step_update",
                disposition="expected_reference",
                notes="Outer diffusion sampler invoking DiffusionModule across denoising steps.",
            ),
            TargetClassSpec(
                module_path="boltz.model.modules.transformersv2",
                rel_file="src/boltz/model/modules/transformersv2.py",
                class_name="AdaLN",
                plugin="boltz2",
                contract_key="torch.convert.norm_detector",
                expected_op="norm_detect_adaln",
                disposition="structural_component",
                notes="AF3 Alg. 26 AdaLN with a_norm(elementwise_affine=False, bias=False) and s_norm(bias=False).",
            ),
            TargetClassSpec(
                module_path="boltz.model.modules.transformersv2",
                rel_file="src/boltz/model/modules/transformersv2.py",
                class_name="ConditionedTransitionBlock",
                plugin="boltz2",
                contract_key="DiffusionTransformer.forward",
                expected_op="diff_transformer_fwd",
                disposition="structural_component",
            ),
        ),
    ),
    "ligandmpnn": FamilySpec(
        family="ligandmpnn",
        package="ligandmpnn",
        upstream_repo="LigandMPNN",
        default_version="0.0.0",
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
                notes="Standalone LigandMPNN run.py/score.py imports bare 'model_utils' (checked via sys.modules in mpnn.py).",
            ),
            TargetClassSpec(
                module_path="LigandMPNN.model_utils",
                rel_file="model_utils.py",
                class_name="ProteinFeaturesLigand",
                plugin="sparse_models",
                contract_key="sparse_models.ligandmpnn_features",
                expected_op="edge_knn_build",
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
        upstream_repo="Protenix",
        default_version="2.0.0",
        trigger_modules=(
            "protenix.model.modules.pairformer",
            "protenix.model.modules.msa",
            "protenix.model.modules.diffusion",
            "protenix.model.modules.transformer",
            "protenix.model.utils",
        ),
        targets=(
            TargetClassSpec(
                module_path="protenix.model.modules.pairformer",
                rel_file="protenix/model/modules/pairformer.py",
                class_name="PairformerStack",
                plugin="protenix",
                contract_key="protenix.PairformerStack.forward",
                expected_op="pairformer_fwd",
            ),
            TargetClassSpec(
                module_path="protenix.model.modules.pairformer",
                rel_file="protenix/model/modules/pairformer.py",
                class_name="PairformerNoSeq",
                plugin="protenix",
                contract_key="protenix.PairformerNoSeq.forward",
                expected_op="pair_only_fwd",
            ),
            TargetClassSpec(
                module_path="protenix.model.modules.msa",
                rel_file="protenix/model/modules/msa.py",
                class_name="MSAModule",
                plugin="protenix",
                contract_key="protenix.MSAModule.forward[dict]",
                expected_op="msa_module_fwd",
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
        ),
    ),
    "ipa_ecosystem": FamilySpec(
        family="ipa_ecosystem",
        package="ipa_ecosystem",
        upstream_repo="openfold+bioemu+genie+rfdiffusion+igfold+ImmuneBuilder",
        default_version="multi",
        trigger_modules=(
            "openfold.model.structure_module",
            "bioemu.denoiser",
            "genie.model.modules.invariant_point_attention",
            "rfdiffusion.Attention_module",
            "rfdiffusion.SE3_network",
            "igfold.model.components.invariant_point_attention",
            "ImmuneBuilder.util",
        ),
        targets=(
            TargetClassSpec(
                module_path="openfold.model.structure_module",
                rel_file="openfold/model/structure_module.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
            ),
            TargetClassSpec(
                module_path="bioemu.denoiser",
                rel_file="bioemu/denoiser.py",
                class_name="SAAttention",
                plugin="ipa_models",
                contract_key="ipa_models.bioemu",
                expected_op="ipa_fwd",
            ),
            TargetClassSpec(
                module_path="genie.model.modules.invariant_point_attention",
                rel_file="genie/model/modules/invariant_point_attention.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
            ),
            TargetClassSpec(
                module_path="rfdiffusion.Attention_module",
                rel_file="rfdiffusion/Attention_module.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
                disposition="expected_reference",
                notes="Upstream RFdiffusion v1 uses SE3Transformer in SE3_network/util_module rather than InvariantPointAttention.",
            ),
            TargetClassSpec(
                module_path="igfold.model.components.invariant_point_attention",
                rel_file="igfold/model/components/invariant_point_attention.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.igfold",
                expected_op="ipa_fwd",
            ),
            TargetClassSpec(
                module_path="ImmuneBuilder.util",
                rel_file="ImmuneBuilder/util.py",
                class_name="InvariantPointAttention",
                plugin="ipa_models",
                contract_key="ipa_models.openfold",
                expected_op="ipa_fwd",
            ),
        ),
    ),
}


# ---------------------------------------------------------------------------
# Leak hygiene helpers
# ---------------------------------------------------------------------------


def assert_no_local_paths(payload: Any, *, context: str = "snapshot") -> None:
    """Raise ``ValueError`` if *payload* embeds any local absolute home path."""
    text = json.dumps(payload, sort_keys=True)
    for pat in _LEAK_PATTERNS:
        m = pat.search(text)
        if m is not None:
            raise ValueError(f"Leak hygiene violation in {context}: matched {m.group(0)!r}")


def _sanitize_rel_path(path_str: str) -> str:
    norm = path_str.replace("\\", "/")
    for marker in ("site-packages/", "dist-packages/", "src/"):
        if marker in norm:
            return norm.split(marker, 1)[1]
    parts = [p for p in norm.split("/") if p]
    if len(parts) > 4:
        return "/".join(parts[-4:])
    return norm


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


def _harvest_class_from_file(py_file: Path, spec: TargetClassSpec, source_root: Path) -> dict[str, Any]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=spec.rel_file)
    cls_node: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == spec.class_name:
            cls_node = node
            break
    if cls_node is None:
        raise LookupError(f"Class {spec.class_name!r} not found in {spec.rel_file}")

    init_node: ast.FunctionDef | None = None
    fwd_node: ast.FunctionDef | None = None
    extra_methods: dict[str, dict[str, Any]] = {}
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == "__init__":
                init_node = item
            elif item.name == "forward":
                fwd_node = item
            elif item.name in ("sample", "tied_sample"):
                extra_methods[item.name] = _parse_ast_signature(item)

    children: list[dict[str, Any]] = []
    attrs: dict[str, Any] = {}
    if init_node is not None:
        children, attrs = _extract_self_assignments(init_node)

    # Record nested helper calls on ProteinMPNN / similar classes whose forward/sample lives on the class.
    rel_src = py_file.relative_to(source_root).as_posix()
    entry: dict[str, Any] = {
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
        "forward_signature": _parse_ast_signature(fwd_node) if fwd_node is not None else None,
        "child_modules": children,
        "attributes": attrs,
    }
    if extra_methods:
        entry["extra_methods"] = dict(sorted(extra_methods.items()))
    if spec.notes:
        entry["notes"] = spec.notes
    return entry


def _detect_source_version_and_commit(source_root: Path, family: FamilySpec) -> tuple[str, str]:
    version = family.default_version
    commit = "unknown"

    # Try package version.py files first.
    for cand in (
        source_root / family.package / "version.py",
        source_root / "src" / family.package / "version.py",
    ):
        if cand.is_file():
            m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', cand.read_text(encoding="utf-8"))
            if m:
                version = m.group(1)
                break
    else:
        for pp in (source_root / "pyproject.toml", source_root / "boltz_ph" / "pyproject.toml"):
            if pp.is_file():
                m = re.search(r'^version\s*=\s*"([^"]+)"', pp.read_text(encoding="utf-8"), re.M)
                if m:
                    version = m.group(1)
                    break

    for git_dir in (source_root, source_root.parent):
        if (git_dir / ".git").exists():
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(git_dir), "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                if out:
                    commit = out
                    break
            except (OSError, subprocess.CalledProcessError):
                pass
    return version, commit


def harvest_from_source(family: str, source_root: Path) -> dict[str, Any]:
    """Harvest a family snapshot statically via AST from a local upstream checkout."""
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family {family!r}; expected one of {sorted(FAMILY_SPECS)}")
    spec = FAMILY_SPECS[family]
    # Support repos nested one directory down (e.g. protein-hunter/boltz_ph).
    eff_root = source_root
    if family == "boltz2" and (source_root / "boltz_ph").is_dir():
        eff_root = source_root / "boltz_ph"
    version, commit = _detect_source_version_and_commit(eff_root, spec)

    classes: list[dict[str, Any]] = []
    for target in spec.targets:
        py_path = eff_root / target.rel_file
        if not py_path.is_file():
            # Fallback for src-stripped layouts.
            alt = eff_root / target.rel_file.removeprefix("src/")
            if alt.is_file():
                py_path = alt
            else:
                raise FileNotFoundError(
                    f"Source file not found for {family}:{target.class_name}: {target.rel_file}"
                )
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

    for target in spec.targets:
        try:
            mod = importlib.import_module(target.module_path)
        except (ImportError, ModuleNotFoundError):
            missing.append(f"{target.module_path}.{target.class_name}")
            continue
        cls = getattr(mod, target.class_name, None)
        if not isinstance(cls, type):
            missing.append(f"{target.module_path}.{target.class_name}")
            continue

        mod_file = getattr(mod, "__file__", None) or target.rel_file
        entry: dict[str, Any] = {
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
        extra: dict[str, Any] = {}
        for mname in ("sample", "tied_sample"):
            mfn = getattr(cls, mname, None)
            if callable(mfn):
                msig = _serialize_inspect_signature(mfn)
                if msig is not None:
                    extra[mname] = msig
        if extra:
            entry["extra_methods"] = extra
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


def _parse_python_sig_string(sig_str: str) -> dict[str, Any]:
    """Parse a Python ``str(inspect.signature(...))`` string using ``ast.parse``."""
    src = f"def _f{sig_str}: pass"
    mod = ast.parse(src)
    fn = mod.body[0]
    assert isinstance(fn, ast.FunctionDef)
    parsed = _parse_ast_signature(fn)
    parsed["raw"] = sig_str
    return parsed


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


def diff_snapshots(expected: dict[str, Any], actual: dict[str, Any]) -> list[dict[str, Any]]:
    """Return structured list of API compatibility drifts between two snapshots."""
    drifts: list[dict[str, Any]] = []
    exp_classes = {f"{c['module_path']}.{c['class_name']}": c for c in expected.get("classes", [])}
    act_classes = {f"{c['module_path']}.{c['class_name']}": c for c in actual.get("classes", [])}

    for key in sorted(exp_classes):
        if key not in act_classes:
            if key in actual.get("missing_classes", []):
                drifts.append({"severity": "error", "class": key, "kind": "missing_class"})
            else:
                drifts.append({"severity": "warning", "class": key, "kind": "not_collected"})
            continue
        ec = exp_classes[key]
        ac = act_classes[key]
        ef = ec.get("forward_signature")
        af = ac.get("forward_signature")
        if (ef is None) != (af is None):
            drifts.append({"severity": "error", "class": key, "kind": "forward_presence_changed"})
            continue
        if ef is not None and af is not None:
            ep = [p for p in ef.get("parameters", []) if p["name"] != "self"]
            ap = [p for p in af.get("parameters", []) if p["name"] != "self"]
            ep_map = {p["name"]: p for p in ep}
            ap_map = {p["name"]: p for p in ap}
            for pname in sorted(ep_map):
                if pname not in ap_map:
                    drifts.append({"severity": "error", "class": key, "kind": "removed_param", "param": pname})
                else:
                    if ep_map[pname]["is_required"] != ap_map[pname]["is_required"]:
                        drifts.append(
                            {
                                "severity": "error",
                                "class": key,
                                "kind": "requiredness_changed",
                                "param": pname,
                                "expected": ep_map[pname]["is_required"],
                                "actual": ap_map[pname]["is_required"],
                            }
                        )
                    if ep_map[pname]["kind"] != ap_map[pname]["kind"]:
                        drifts.append(
                            {
                                "severity": "warning",
                                "class": key,
                                "kind": "param_kind_changed",
                                "param": pname,
                                "expected": ep_map[pname]["kind"],
                                "actual": ap_map[pname]["kind"],
                            }
                        )
            for pname in sorted(ap_map):
                if pname not in ep_map:
                    sev = "error" if ap_map[pname]["is_required"] else "warning"
                    drifts.append(
                        {
                            "severity": sev,
                            "class": key,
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
                drifts.append(
                    {
                        "severity": "error",
                        "class": key,
                        "kind": "positional_order_changed",
                        "expected": exp_pos[:common_len],
                        "actual": act_pos[:common_len],
                    }
                )
    return drifts


def validate_snapshot_schema(snapshot: dict[str, Any]) -> list[str]:
    """Validate required fields and leak hygiene of a committed snapshot dict."""
    errors: list[str] = []
    for req in ("schema_version", "family", "package", "version", "source_kind", "trigger_modules", "classes"):
        if req not in snapshot:
            errors.append(f"missing top-level key {req!r}")
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version: {snapshot.get('schema_version')!r}")
    if not isinstance(snapshot.get("classes"), list) or not snapshot["classes"]:
        errors.append("classes must be a non-empty list")
    try:
        assert_no_local_paths(snapshot, context=str(snapshot.get("family", "unknown")))
    except ValueError as exc:
        errors.append(str(exc))
    for cls in snapshot.get("classes", []):
        for req in ("module_path", "class_name", "plugin", "contract_key", "expected_op", "disposition"):
            if req not in cls:
                errors.append(f"class {cls.get('class_name')!r} missing key {req!r}")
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
    parser.add_argument("--from-source", type=Path, help="Local upstream checkout root for importless AST harvesting.")
    parser.add_argument("--from-env", action="store_true", help="Inspect installed upstream packages in the active Python environment.")
    parser.add_argument("--parse-inspect-log", type=Path, help="Parse a live inspect log (used with --family esmfold2_hf).")
    parser.add_argument("--verify-snapshots", action="store_true", help="Diff harvested specs (or validate schema) against committed snapshots.")
    parser.add_argument("--snapshot-dir", type=Path, default=_DEFAULT_SNAPSHOT_DIR, help="Directory containing committed snapshot JSON files.")
    parser.add_argument("--output-dir", type=Path, help="Write harvested snapshot JSON files to this directory.")
    parser.add_argument("--allow-missing", action="store_true", help="Do not fail when optional upstream packages are absent in --from-env mode.")
    parser.add_argument("--report-json", type=Path, help="Optional path to write structured drift/verification report JSON.")
    args = parser.parse_args(argv)

    if args.from_source and args.from_env:
        parser.error("Specify at most one of --from-source or --from-env.")

    families = args.family or sorted(FAMILY_SPECS)
    report: dict[str, Any] = {"mode": "", "families": {}, "errors": 0, "warnings": 0}
    exit_code = 0

    if args.from_source is not None:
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
        parser.error("Provide one of --from-source, --from-env, --parse-inspect-log, or --verify-snapshots.")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.verify_snapshots:
        print(json.dumps(report, indent=2, sort_keys=True))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
