# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Documentation hygiene, accuracy, visual asset, and hardware-matrix consistency checks."""
from __future__ import annotations

from pathlib import Path
import ast
import importlib
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
EXPECTED_DOC_NAMES = frozenset(
    {
        "ADVANCED_USAGE.md",
        "AI_POLICY_RATIONALE.md",
        "ARCHITECTURE.md",
        "BENCHMARKS_AND_FIDELITY.md",
        "CASE_STUDY_PROTEIN-HUNTER.md",
        "HARDWARE_MATRIX.md",
        "KERNEL_API_REFERENCE.md",
        "PIPELINE_INTEGRATION_GUIDE.md",
    }
)
ALL_DOCS = (
    REPO_ROOT / "README.md",
    *(DOCS_DIR / name for name in sorted(EXPECTED_DOC_NAMES)),
)
CORE_HARDWARE_DOCS = (
    REPO_ROOT / "README.md",
    DOCS_DIR / "BENCHMARKS_AND_FIDELITY.md",
    DOCS_DIR / "HARDWARE_MATRIX.md",
)

_FORBIDDEN_SUBSTRINGS = (
    "/users/",
    "/home/",
    "clean-room",
    "clean room",
    "--preset",
    "afm_preset",
    "freebindcraft",
    "esmfold2_pipeline",
)
_FORBIDDEN_REGEXES = (
    re.compile(r"\bprotein_hunter\b", re.IGNORECASE),
    re.compile(r"\bwave\b", re.IGNORECASE),
    re.compile(r"\bw1[0-9](?:\.[0-9]+)?\b", re.IGNORECASE),
    re.compile(r"\bgate\s+g[0-9]\b", re.IGNORECASE),
    re.compile(r"\btrack\s+(?:h[0-9]|w[0-9])\b", re.IGNORECASE),
    re.compile(r"\bsprint\b", re.IGNORECASE),
)

_FALSE_ZERO_STACK_RE = re.compile(r"0\s*b[`*\s]*(?:static\s+)?stack(?:\s+frame)?", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)#]*)(#[^)]+)?\)")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$")


def _markdown_heading_anchors(text: str) -> set[str]:
    """Return GitHub-Flavored Markdown heading anchor slugs for ``text``."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(line)
        if not m:
            continue
        raw = m.group(1).strip().lower()
        cleaned = re.sub(r"[^\w\s-]", "", raw)
        slug = cleaned.replace(" ", "-")
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        anchors.add(slug if seen == 0 else f"{slug}-{seen}")
    return anchors


def _read(path: Path) -> str:
    assert path.is_file(), f"missing doc: {path}"
    text = path.read_text(encoding="utf-8")
    assert text.strip(), f"empty doc: {path}"
    return text


def test_docs_directory_is_pruned_and_focused() -> None:
    actual = {p.name for p in DOCS_DIR.glob("*.md")}
    assert actual == EXPECTED_DOC_NAMES, f"unexpected docs/ markdown set: {sorted(actual)}"


@pytest.mark.parametrize("doc_path", ALL_DOCS, ids=lambda p: p.name)
def test_docs_exist_and_hygiene_clean(doc_path: Path) -> None:
    text = _read(doc_path)
    low = text.lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        assert bad not in low, f"forbidden substring {bad!r} found in {doc_path.name}"
    sanitized = text.replace("protein_hunter_campaign.png", "")
    for rx in _FORBIDDEN_REGEXES:
        m = rx.search(sanitized)
        assert m is None, f"forbidden internal/sprint pattern {m.group(0)!r} found in {doc_path.name}"
    assert not _FALSE_ZERO_STACK_RE.search(text), (
        f"inaccurate 0 B stack claim found in {doc_path.name}; "
        "state LOCAL:0 with bounded <= 256 B static stack frames instead"
    )


def test_readme_is_crisp_visual_and_leads_with_activate_quickstart() -> None:
    readme = _read(REPO_ROOT / "README.md")
    lines = readme.splitlines()
    assert len(lines) <= 125, f"README.md grew too long ({len(lines)} lines > 125)"

    # Embeds hero banner and both benchmark charts, and every asset exists on disk.
    for asset in (
        "docs/assets/hero.png",
        "docs/assets/speedups_overview.png",
        "docs/assets/protein_hunter_campaign.png",
    ):
        assert asset in readme, f"README.md missing visual asset {asset!r}"
        assert (REPO_ROOT / asset).is_file(), f"missing asset file on disk: {asset}"

    # Quickstart comes near the top and leads with pip install -> activate -> AFM_DISABLE -> deactivate.
    qs_idx = readme.index("## Quickstart")
    why_idx = readme.index("## Why")
    assert qs_idx < why_idx
    qs_block = readme[qs_idx:why_idx]
    i_pip = qs_block.index("pip install ariax-formers")
    i_act = qs_block.index("ariax-formers activate")
    i_dis = qs_block.index("AFM_DISABLE=1")
    i_deact = qs_block.index("ariax-formers deactivate")
    assert i_pip < i_act < i_dis < i_deact

    # Low-level/advanced details and disruptive disclaimers stay out of README.md.
    for keep_out in (
        "LOCAL:0",
        "static stack frame",
        "AFM_SLAB_CACHE_DIR",
        "ariax-formers serve",
        "ariax-formers prebuild",
        "libariax_formers_core_sm",
        "AFM_MPS_EXPERIMENTAL",
        "Capability scope",
    ):
        assert keep_out not in readme, f"keep low-level detail {keep_out!r} out of README.md"


def test_benchmarks_kernel_hygiene_accurate_local_zero() -> None:
    text = _read(DOCS_DIR / "BENCHMARKS_AND_FIDELITY.md")
    assert "LOCAL:0" in text
    assert "3,817" in text
    assert "3,222" in text
    assert "<= 256 B" in text
    assert "163/163" in text
    assert "55/55" in text
    assert "pf_single_fp32" in text


def test_case_study_and_source_install_pins() -> None:
    readme = _read(REPO_ROOT / "README.md")
    adv = _read(DOCS_DIR / "ADVANCED_USAGE.md")
    case = _read(DOCS_DIR / "CASE_STUDY_PROTEIN-HUNTER.md")
    arch = _read(DOCS_DIR / "ARCHITECTURE.md")

    assert "docs/ADVANCED_USAGE.md#installing-and-compiling-from-source-outside-pypi" in readme
    assert "## Installing and Compiling from Source (Outside PyPI)" in adv
    assert "PIPELINE_INTEGRATION_GUIDE.md#3-why-didnt-my-script-accelerate" in adv
    assert "174.47" in case
    assert "1.988" in case
    assert "1,446 ms" in case
    assert "0.0618" in case
    assert "3,817" in arch
    assert "sm_100a deferred" not in arch.lower()


@pytest.mark.parametrize("doc_path", CORE_HARDWARE_DOCS, ids=lambda p: p.name)
def test_sm100a_b200_planned_explicit(doc_path: Path) -> None:
    low = _read(doc_path).lower()
    assert "sm_100a" in low, f"{doc_path.name} must mention sm_100a explicitly"
    assert "b200" in low, f"{doc_path.name} must mention B200 explicitly"
    assert "planned" in low, f"{doc_path.name} must mark sm_100a/B200 as planned"


def test_hardware_matrix_covers_all_platforms() -> None:
    text = _read(DOCS_DIR / "HARDWARE_MATRIX.md")
    for token in (
        "sm_120a",
        "RTX 5090",
        "RTX PRO 6000",
        "sm_90a",
        "H100",
        "H200",
        "sm_89",
        "sm_86",
        "sm_80",
        "A100",
        "L40S",
        "sm_100a",
        "B200",
        "GB200",
        "M1–M5",
        "M5 Max",
        "metaljax",
        "v5e",
        "v5p",
        "v6e",
        "Pallas Mosaic",
        "Certified",
        "Preview",
        "Planned",
        "fail-open",
        "libariax_formers_core_sm{80,86,89,90a,120a}.so.3",
    ):
        assert token in text, f"HARDWARE_MATRIX.md missing {token!r}"


def test_detailed_metrics_present_in_benchmarks_and_advanced_docs() -> None:
    bench = _read(DOCS_DIR / "BENCHMARKS_AND_FIDELITY.md")
    adv = _read(DOCS_DIR / "ADVANCED_USAGE.md")
    for token in (
        "ProteinMPNN",
        "SolubleMPNN",
        "29.5–31.1 ms",
        "5.6–8.4×",
        "1.0000",
        "ariax_formers.jax.mpnn_ops",
        "Protenix v2.0.0",
        "3.91×",
        "621",
        "OpenDDE-v2",
        "9/9",
        "3.11 s",
        "0.026 s",
        "-3.9 GB",
        "0.026–0.030 Å",
        "Biohub ESMFold2-Fast",
        "-11.82 GiB",
        "52.18",
        "52.06 GiB",
        "00:03–00:04",
        "00:09",
        "HF ESMFold",
        "2.24–3.26×",
        "0.010–0.076 Å",
        "Flash-IPA",
        "1.76–2.18×",
        "17.1×",
        "2.3e-6",
        "10.26×",
        "6.84×",
        "edge_attention",
        "6.65–7.07×",
        "edge_knn_build",
        "6.28–6.81×",
        "edge_message_reduce",
        "AFM_SLAB_CACHE_DIR",
        "ariax-formers serve",
        "libariax_formers_core_sm{80,86,89,90a,120a}.so.3",
    ):
        assert token in bench, f"BENCHMARKS_AND_FIDELITY.md missing {token!r}"

    for token in (
        "AFM_SLAB_CACHE_DIR",
        "ariax-formers serve",
        "ariax-formers prebuild",
        "ariax-formers cache",
        "ariax-accel",
        "AFM_MPS",
        "AFM_MPS_EXPERIMENTAL",
    ):
        assert token in adv, f"ADVANCED_USAGE.md missing {token!r}"


@pytest.mark.parametrize("doc_path", ALL_DOCS, ids=lambda p: p.name)
def test_relative_markdown_links_and_images_resolve(doc_path: Path) -> None:
    text = _read(doc_path)
    for target, fragment in _MD_LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if target:
            resolved = (doc_path.parent / target).resolve()
            assert resolved.exists(), f"broken link/image {target!r} in {doc_path.name} -> {resolved}"
        else:
            resolved = doc_path.resolve()
        if fragment and resolved.suffix.lower() == ".md":
            anchor = fragment.lstrip("#").lower()
            anchors = _markdown_heading_anchors(_read(resolved))
            assert anchor in anchors, (
                f"broken anchor {target}{fragment!r} in {doc_path.name}; "
                f"available anchors in {resolved.name}: {sorted(anchors)}"
            )


_QUALIFIED_BRACE_RE = re.compile(
    r"\b(ariax_formers(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\.\{([A-Za-z0-9_,\s]+)\}"
)
_QUALIFIED_SYM_RE = re.compile(
    r"\b(ariax_formers(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b"
)
_FROM_IMPORT_RE = re.compile(
    r"^\s*from\s+(ariax_formers(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s+import\s+\(([^)]+)\)",
    re.M | re.S,
)
_FROM_IMPORT_LINE_RE = re.compile(
    r"^\s*from\s+(ariax_formers(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s+import\s+([^\n(#]+)",
    re.M,
)


def _ast_defines_or_exports(py_path: Path, symbol: str) -> bool:
    """Return True if ``py_path`` defines or explicitly exports ``symbol``."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == symbol:
                return True
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and sub.value == symbol:
                        return True
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == symbol:
                    return True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == symbol:
                return True
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == symbol:
                    return True
    return False


def _verify_module_symbol(mod_name: str, symbol: str) -> None:
    """Assert ``symbol`` exists on ``mod_name`` (AST-verified only if optional jax is absent)."""
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        if exc.name != "jax":
            raise AssertionError(f"failed importing {mod_name!r} for {symbol!r}: {exc}") from exc
        rel = mod_name.replace(".", "/")
        pkg_root = REPO_ROOT / "python"
        candidates = (pkg_root / f"{rel}.py", pkg_root / rel / "__init__.py")
        found = next((p for p in candidates if p.is_file()), None)
        assert found is not None, f"module file missing for {mod_name!r}"
        assert _ast_defines_or_exports(found, symbol), (
            f"symbol {symbol!r} not defined in optional-JAX module {found}"
        )
        return

    try:
        getattr(mod, symbol)
    except ModuleNotFoundError as exc:
        if exc.name != "jax":
            raise AssertionError(
                f"getattr({mod_name!r}, {symbol!r}) failed with unexpected missing module: {exc}"
            ) from exc
        exported = set(getattr(mod, "__all__", ())) | set(dir(mod))
        assert symbol in exported, f"{symbol!r} missing from {mod_name!r} exports"
        # Also verify the underlying source file under python/ariax_formers defines it
        src_matches = [
            p
            for p in (REPO_ROOT / "python" / "ariax_formers").rglob("*.py")
            if _ast_defines_or_exports(p, symbol)
        ]
        assert src_matches, f"optional-JAX symbol {mod_name}.{symbol} has no source definition"
    except AttributeError as exc:
        # Allow submodule reference such as ariax_formers.torch.ops
        sub_mod_name = f"{mod_name}.{symbol}"
        try:
            importlib.import_module(sub_mod_name)
        except ModuleNotFoundError as sub_exc:
            if sub_exc.name == "jax":
                rel = sub_mod_name.replace(".", "/")
                pkg_root = REPO_ROOT / "python"
                assert (pkg_root / f"{rel}.py").is_file() or (pkg_root / rel / "__init__.py").is_file(), (
                    f"missing symbol or module {mod_name}.{symbol}"
                )
                return
            raise AssertionError(f"missing symbol {symbol!r} on {mod_name!r}") from exc


def test_kernel_api_reference_symbols_exist_and_importable() -> None:
    """Every symbol and import documented in KERNEL_API_REFERENCE.md must exist in ariax_formers."""
    doc_text = _read(DOCS_DIR / "KERNEL_API_REFERENCE.md")
    readme_text = _read(REPO_ROOT / "README.md")
    guide_text = _read(DOCS_DIR / "PIPELINE_INTEGRATION_GUIDE.md")

    assert "docs/KERNEL_API_REFERENCE.md" in readme_text
    assert "KERNEL_API_REFERENCE.md" in guide_text

    extracted_pairs: set[tuple[str, str]] = set()

    # 1. Brace-expanded qualified references: ariax_formers.torch.ops.{a,b}
    for mod_name, body in _QUALIFIED_BRACE_RE.findall(doc_text):
        for raw_sym in body.split(","):
            sym = raw_sym.strip()
            if sym:
                extracted_pairs.add((mod_name, sym))

    # 2. Explicit `from ariax_formers... import ...` statements across all Python code blocks
    for mod_name, body in _FROM_IMPORT_RE.findall(doc_text):
        for item in body.split(","):
            tok = item.strip().split(" as ")[0].strip()
            if tok and tok.isidentifier():
                extracted_pairs.add((mod_name, tok))
    for mod_name, body in _FROM_IMPORT_LINE_RE.findall(doc_text):
        for item in body.split(","):
            tok = item.strip().split(" as ")[0].strip()
            if tok and tok.isidentifier():
                extracted_pairs.add((mod_name, tok))

    # 3. Dotted qualified references: ariax_formers.sub.symbol
    for dotted in _QUALIFIED_SYM_RE.findall(doc_text):
        parts = dotted.split(".")
        if len(parts) < 2:
            continue
        parent = ".".join(parts[:-1])
        leaf = parts[-1]
        extracted_pairs.add((parent, leaf))

    # Verify automated extractors independently cover >= 100 module/symbol pairs before merging explicit catalog
    assert len(extracted_pairs) >= 100, (
        f"automated symbol extractors matched too few pairs ({len(extracted_pairs)} < 100)"
    )

    pairs: set[tuple[str, str]] = set(extracted_pairs)

    # 4. Complete explicit catalog of all documented section APIs (including unqualified defs & backend examples)
    explicit_catalog: dict[str, tuple[str, ...]] = {
        "ariax_formers": (
            "activate", "deactivate", "accelerated", "patch_all", "unpatch_all",
            "patch_target", "unpatch_target", "list_plugins", "get_status",
            "patch_ipa_models", "patch_sparse_models", "patch_esmc", "patch_esmfold2",
            "patch_hf_esmfold", "patch_boltz2", "patch_boltzgen", "patch_protenix",
            "patch_openfold3", "patch_opendde", "patch_alphafold2", "patch_alphafold3",
            "patch_colabfold", "patch_colabdesign", "patch_bindcraft2",
            "unpatch_boltzgen", "unpatch_esmc", "unpatch_hf_esmfold",
            "unpatch_ipa_models", "unpatch_opendde", "unpatch_sparse_models",
        ),
        "ariax_formers.core.contract": ("get_dispatch_stats", "reset_dispatch_stats"),
        "ariax_formers.torch": (
            "convert", "inspect_model", "conversion_stats", "unconvert",
            "ConvertReport", "ConvertedModuleDescriptor", "ArchitectureDescriptor",
            "TorchWeightSlabCache", "GLOBAL_TORCH_SLAB_CACHE", "PackedSlabEntry",
            "is_in_graph_capture", "load_torch_ext", "DEFAULT_CUBLAS_WS_BYTES",
            "allocate_cublas_workspace", "capture_guard", "capture_pairformer_graph", "CapturedGraph",
            "ModelKind", "NormKind", "OpFlag", "EsmcFlag", "ESM2_OP_FLAGS",
            "MPS_AUTOGRAD_SUPPORTED",
            "pack_pairformer_slab", "pack_ref_slab", "unpack_ref_slab",
            "pairformer_fwd", "pair_only_fwd", "pairformer_bwd",
            "msa_module_fwd", "diff_transformer_fwd", "esm2_forward",
            "get_native_pf_hit_counts", "reset_native_pf_hit_counts",
            "is_native_ipa_available", "invariant_point_attention", "ipa_fwd",
            "is_native_sparse_edge_available", "edge_knn_build", "edge_attention", "edge_message_reduce",
        ),
        "ariax_formers.torch.diffusion_graph": (
            "DiffusionGraphRunner", "MultiStepRolloutGraph", "PairBiasHoistCache",
            "ParentBiasHoistScope", "hoist_scope_context", "clear_all_diffusion_graphs",
        ),
        "ariax_formers.torch.diffusion_adapters": (
            "DiffusionDenoiserPolicy", "UnifiedAtomSpec", "UnifiedDiffusionSpec",
            "bf16_denoiser_enabled", "detect_unified_atom_transformer",
            "detect_unified_diffusion_transformer", "extract_unified_atom_weights",
            "extract_unified_diffusion_weights", "repack_boltz2_packed_bias",
        ),
        "ariax_formers.torch.ops": (
            "ModelKind", "NormKind", "OpFlag", "EsmcFlag", "EsmcSeqIdKind", "EsmcFp8Mode",
            "EsmcTapeTier", "ESM2_OP_FLAGS", "RouteKind", "FallbackReason",
            "pack_pairformer_slab", "pack_ref_slab", "unpack_ref_slab",
            "query_pairformer_sizes", "resolve_pf_vram_budget_bytes",
            "pairformer_fwd", "pair_only_fwd", "pairformer_bwd", "msa_module_fwd", "diff_transformer_fwd",
            "atom_window_attn_fwd", "atom_transformer_fwd", "atom_swa_transformer_fwd",
            "bias_projection_pack_v2", "diff_precompute_biases_v2", "diff_precompute_biases",
            "kabsch_align_fwd", "diff_edm_pre_v2", "diff_edm_post_v2", "diff_edm_step_update",
            "pf_grad_query_v1", "pf_grad_save_v1", "pf_grad_bwd_v1", "pf_grad_apply_v1",
            "pf_grad_route_stats_v1", "w8_query_v1", "w8_pack_v1", "w8_fwd_v1",
            "pack_esmc_slab", "esmc_fwd", "esmc_bwd", "esm2_forward",
            "mpnn_encode_fwd", "mpnn_decode_sample_fwd", "mpnn_sample_fwd",
            "boltzgen_miniformer_fwd", "boltzgen_mini_trimul_fwd",
            "boltzgen_cond_trans_fwd", "boltzgen_cond_trans_fwd_f32",
            "eco_axial_rope3d", "eco_rfd4_rms_adaln", "eco_chai1_parallel_pair_merge", "eco_esm3_geom_attn",
            "get_native_pf_hit_counts", "reset_native_pf_hit_counts",
            "get_last_pf_route_stats", "clear_last_pf_route_stats", "get_loaded_binary_provenance",
        ),
        "ariax_formers.plugins.mpnn": (
            "SampleMode", "MpnnFlags", "compute_slab_offsets",
            "pack_mpnn_slab", "prepare_mpnn", "sample_mpnn",
        ),
        "ariax_formers.af2": (
            "create_runtime", "Af2Runtime", "Af2ModelBindings", "prepare_host_slabs",
            "slab_trace_scope", "runtime_fingerprint", "release_external_tape_pool",
            "metal_requested", "tpu_requested", "get_metal_af2_backend", "get_tpu_af2_backend",
            "metal_ops", "tpu_ops", "ensure_trunk_registered",
            "pack_model_evoformer_slab", "pack_model_extra_msa_slab",
            "pack_model_tmpl64_slab", "pack_model_sm_slab",
            "pack_monomer_evoformer_slab", "pack_monomer_extra_msa_slab",
            "external_tape_enabled", "external_tape_last_plan", "external_tape_stats",
            "reserve_external_tape_slot",
            "try_run_native_evoformer_stack", "try_run_native_extra_msa_stack",
            "try_run_native_template_stack", "try_run_native_structure_module",
            "try_run_native_monomer_evoformer_stack", "try_run_native_monomer_extra_msa_stack",
        ),
        "ariax_formers.jax.pairformer_ops": (
            "PackedPairformerSlab", "query_pairformer_sizes", "register_pairformer_ffi_capsules",
            "ensure_pairformer_ffi_registered", "pack_pairformer_slab_jax",
            "pairformer_fwd_jax", "pair_only_fwd_jax", "msa_module_fwd_jax",
            "diff_transformer_fwd_jax", "build_af3_packed_slab",
        ),
        "ariax_formers.jax.mpnn_ops": (
            "SampleMode", "MpnnFlags", "is_jax_mpnn_available", "ensure_mpnn_ffi_registered",
            "compute_mpnn_slab_offsets", "compute_mpnn_ws_bytes", "query_mpnn_sizes",
            "mpnn_encode_numpy", "mpnn_decode_sample_numpy", "mpnn_sample_numpy",
            "pack_mpnn_weights", "build_tied_csr", "mpnn_sample_fwd",
        ),
        "ariax_formers.metal": (
            "mps_enabled", "mps_experimental_enabled", "is_mps_native_available", "check_memory_fit",
            "get_metal_af2_backend", "metal_ops",
            "metal_tri_mul_forward", "metal_attention_forward", "metal_transition_forward",
            "metal_flash_ipa", "metal_evo_trunk_grad", "metal_template_pair_stack",
            "pack_evoformer_weights", "pack_extra_msa_weights",
            "pack_template_stack_weights", "pack_template_stack_weights_from_haiku",
        ),
        "ariax_formers.tpu": (
            "tpu_requested", "get_tpu_af2_backend", "tpu_ops",
            "tpu_tri_mul_mosaic_forward", "tpu_triattn_fused_forward",
            "tpu_triangle_attention_bhds", "tpu_transition_forward",
            "tpu_outer_product_mean_forward", "run_tpu_layer_stack",
        ),
        "ariax_formers.tpu.torch_xla_bridge": (
            "is_torch_xla_tpu_available", "can_dispatch_torch_xla_trunk",
            "run_torch_xla_pairformer", "run_torch_xla_msa_module",
        ),
    }
    for mod_name, syms in explicit_catalog.items():
        for sym in syms:
            assert re.search(rf"\b{re.escape(sym)}\b", doc_text), (
                f"expected documented symbol {mod_name}.{sym} missing from KERNEL_API_REFERENCE.md"
            )
            pairs.add((mod_name, sym))

    for mod_name, sym in sorted(pairs):
        _verify_module_symbol(mod_name, sym)
