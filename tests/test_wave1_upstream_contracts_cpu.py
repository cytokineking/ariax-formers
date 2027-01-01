# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Comprehensive offline CPU regression suite for Wave 1 upstream contract fixes.

Covers every Wave 1 workstream (1A–1F):
  1. Harvester ``diff_snapshots()`` (``extra_methods``, positional swaps, missing
     method, default/requiredness drift) & ``validate_snapshot_schema()`` on all 17
     committed snapshots (zero ``verified_reference_spec`` entries).
  2. 1:1 trigger lockstep (lazy proxies AND all real plugins loaded) + zero eager
     ``torch``/``jax``/``numpy`` imports in ``sitecustomize.py`` & ``plugins``.
  3. OpenFold3 ``_mask_trans``, ``pair_bias_cache``, ``transition_ckpt_chunk_size``,
     and kernel flags + ``sanitize_verify_kwargs``.
  4. BoltzGen ``use_uniform_bias`` guard.
  5. ESMFold2 ``return_intermediates``, ``inference_cache``, ``inplace=True``, and
     ``rowpair.current_layout()`` guards on trunk & diffusion.
  6. MPNN positional ``tied_sample`` order, Kuhlman inert/active flags, exact 3-key
     CUDA return dict (no ``log_probs``), DISCO & protpardelle guards, sparse_models
     ``time_block*`` guard, and PXDesignBench/RFantibody/protpardelle triggers.
  7. Kabsch ``weighted_rigid_align`` signature-aware ``stop_gradient`` vs Boltz-2
     tensor ``mask`` and OpenDDE ``sum(w)==0`` vs ``0 < sum(w) <= 1e-12`` guard.
  8. IPA Models (``openfold``, ``Frame2Seq``, ``bioemu``, ``ImmuneBuilder``,
     ``igfold``, ``RFdiffusion``).
  9. RF3/RFD3 & Wave 16-E ecosystem guards (``no_residual_connection_between_*``,
     ``kq_norm``/``ln_q``/``ln_k``, RF3 1/L ``TriangleMultiplication``, RFD4
     ``transformer_layers``/``pair_update_layers``, ``chai_lab.chai1:ModuleWrapper``).
 10. JAX/AF2 ecosystem (ColabFold 3-tuple/2-tuple, ``half_dtype="float16"`` even
     with ``bfloat16=True`` & ``AFM_FORCE_BF16=1``, PartialCraft, BindCraft2
     monomer, and ``mber-open`` coexistence with ``colabfold``).
"""
from __future__ import annotations

import copy
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers import plugins as afm_plugins
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import contract as afm_contract
from ariax_formers.core.contract import (
    bind_strict_reason,
    get_dispatch_stats,
    reset_dispatch_stats,
    sanitize_verify_kwargs,
)
from ariax_formers.plugins import (
    _af2_common,
    alphafold2 as af2_plugin,
    bindcraft2 as bc2_plugin,
    bioemu2 as bioemu2_plugin,
    boltz2 as boltz2_plugin,
    chai1_eager as chai1_plugin,
    colabdesign as cd_plugin,
    colabfold as cf_plugin,
    esmfold2 as ef2_plugin,
    ipa_models as ipa_plugin,
    mpnn as mpnn_plugin,
    opendde as opendde_plugin,
    openfold3 as of3_plugin,
    ordered_trigger_map,
    protenix as protenix_plugin,
    rf3_rfd3 as rf3_plugin,
    rfd4_proteina as rfd4_plugin,
    sparse_models as sparse_plugin,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "tests" / "contracts" / "snapshots"


def _load_harvester():
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    return importlib.import_module("harvest_upstream_contracts")


def _install_fake_mod(monkeypatch: pytest.MonkeyPatch, mod_name: str, **attrs: Any) -> types.ModuleType:
    parts = mod_name.split(".")
    for idx in range(1, len(parts)):
        pkg_name = ".".join(parts[:idx])
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    mod = types.ModuleType(mod_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    return mod


def _freeze(mod: nn.Module, seed: int = 7) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.zero_()
            elif "norm" in name or "ln" in name:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * (0.2 / math.sqrt(max(1, p.shape[-1]))))
            p.requires_grad_(False)
    return mod.eval()


# ---------------------------------------------------------------------------
# 1. Harvester diff_snapshots() & validate_snapshot_schema()
# ---------------------------------------------------------------------------


def test_harvester_diff_snapshots_extra_methods_and_schema_validation() -> None:
    harvester = _load_harvester()

    def _param(name: str, *, kind: str = "POSITIONAL_OR_KEYWORD", req: bool = True, default: Any = None) -> dict[str, Any]:
        return {
            "name": name,
            "kind": kind,
            "is_required": req,
            "has_default": not req,
            "default": default,
            "annotation": None,
        }

    base = {
        "schema_version": 1,
        "family": "demo",
        "package": "demo",
        "version": "1.0",
        "source_kind": "ast",
        "trigger_modules": ["demo.mod"],
        "classes": [
            {
                "module_path": "demo.mod",
                "class_name": "ProteinMPNN",
                "plugin": "mpnn",
                "contract_key": "demo.ProteinMPNN",
                "expected_op": "mpnn_sample_fwd",
                "disposition": "native_candidate",
                "forward_signature": {"parameters": [_param("self"), _param("X")]},
                "extra_methods": {
                    "sample": {
                        "parameters": [
                            _param("self"),
                            _param("X"),
                            _param("temperature", req=False, default="1.0"),
                        ]
                    },
                    "tied_sample": {
                        "parameters": [
                            _param("self"),
                            _param("X"),
                            _param("tied_pos", req=False, default="None"),
                            _param("bias_by_res", req=False, default="None"),
                        ]
                    },
                    "legacy_helper": {
                        "parameters": [_param("self"), _param("x")]
                    },
                },
            }
        ],
    }
    drifted = copy.deepcopy(base)
    em = drifted["classes"][0]["extra_methods"]
    # sample adds logmd & structure
    em["sample"]["parameters"].append(_param("logmd", req=False, default="False"))
    em["sample"]["parameters"].append(_param("structure", req=True))
    # sample changes default of temperature & requiredness of X
    em["sample"]["parameters"][1]["is_required"] = False
    em["sample"]["parameters"][1]["has_default"] = True
    em["sample"]["parameters"][1]["default"] = "None"
    em["sample"]["parameters"][2]["default"] = "0.5"
    # tied_sample swaps positional order of tied_pos and bias_by_res
    em["tied_sample"]["parameters"][2], em["tied_sample"]["parameters"][3] = (
        em["tied_sample"]["parameters"][3],
        em["tied_sample"]["parameters"][2],
    )
    # legacy_helper removed
    del em["legacy_helper"]

    drifts = harvester.diff_snapshots(base, drifted)
    kinds = {(d.get("method"), d["kind"], d.get("param")) for d in drifts}
    assert ("sample", "added_param", "logmd") in kinds
    assert ("sample", "added_param", "structure") in kinds
    assert ("sample", "requiredness_changed", "X") in kinds
    assert ("sample", "default_changed", "temperature") in kinds
    assert ("tied_sample", "positional_order_changed", None) in kinds
    assert ("legacy_helper", "missing_method", None) in kinds

    snap_paths = sorted(SNAPSHOT_DIR.glob("*.json"))
    assert len(snap_paths) == 17
    for p in snap_paths:
        text = p.read_text(encoding="utf-8")
        assert "verified_reference_spec" not in text, p.name
        errs = harvester.validate_snapshot_schema(json.loads(text))
        assert errs == [], f"{p.name}: {errs}"


# ---------------------------------------------------------------------------
# 2. Zero-eager-import subprocess & lazy/real 1:1 trigger lockstep
# ---------------------------------------------------------------------------


def test_zero_eager_imports_and_lazy_real_trigger_lockstep() -> None:
    script = (
        "import importlib.abc, json, sys\n"
        "BLOCKED = {'torch', 'jax', 'jaxlib', 'numpy'}\n"
        "attempts = []\n"
        "class _Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.', 1)[0] in BLOCKED:\n"
        "            attempts.append(fullname)\n"
        "            raise ModuleNotFoundError(fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "from ariax_formers._hook import sitecustomize as sc\n"
        "import ariax_formers.plugins as P\n"
        "lazy_map = {k: tuple(n for n, _ in v) for k, v in P.ordered_trigger_map().items()}\n"
        "assert sc._STATIC_TRIGGER_NAMES == lazy_map, 'lazy proxy trigger mismatch'\n"
        "assert not attempts, f'eager attempts: {attempts}'\n"
        "loaded = sorted(m for m in sys.modules if m.split('.', 1)[0] in BLOCKED)\n"
        "assert not loaded, f'eager loaded: {loaded}'\n"
        "print(json.dumps({'ok': True, 'count': len(lazy_map)}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True

    # Real plugin modules replacing lazy proxies must STILL equal _STATIC_TRIGGER_NAMES 1:1.
    for mod_name in (
        "mpnn",
        "ipa_models",
        "sparse_models",
        "rf3_rfd3",
        "rfd4_proteina",
        "mol1",
        "promera2",
        "bioemu2",
        "chai1_eager",
    ):
        mod = importlib.import_module(f"ariax_formers.plugins.{mod_name}")
        afm_plugins.register_plugin(mod.PLUGIN)

    real_map = {k: tuple(n for n, _ in v) for k, v in ordered_trigger_map().items()}
    assert afm_hook._STATIC_TRIGGER_NAMES == real_map
    assert list(afm_hook._STATIC_TRIGGER_NAMES.keys()) == sorted(afm_hook._STATIC_TRIGGER_NAMES.keys())

    # Required Wave 1 MPNN aliases present; dead bare/RFdiffusion triggers absent.
    for mod_name in (
        "pxdbench.tools.protmpnn.protein_mpnn_utils",
        "rfantibody.proteinmpnn.model.protein_mpnn_utils",
        "protpardelle.integrations.protein_mpnn",
    ):
        assert afm_hook._STATIC_TRIGGER_NAMES[mod_name] == ("mpnn",)
        assert real_map[mod_name] == ("mpnn",)
    assert "model_utils" not in afm_hook._STATIC_TRIGGER_NAMES
    assert "rfdiffusion.Attention_module" not in afm_hook._STATIC_TRIGGER_NAMES
    assert "rfdiffusion.SE3_network" not in afm_hook._STATIC_TRIGGER_NAMES


# ---------------------------------------------------------------------------
# 3. OpenFold3 _mask_trans, pair_bias_cache, kernel flags & sanitize_verify_kwargs
# ---------------------------------------------------------------------------


def test_openfold3_mask_trans_pair_bias_cache_and_kernel_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    def _of3_dt_fwd(self, a, s, z, mask=None, _mask_trans=True, pair_bias_cache=None):
        del self, s, z, mask, _mask_trans, pair_bias_cache
        return a

    t = torch.zeros(1, 4, 16)
    z = torch.zeros(1, 4, 4, 16)

    b_ok, r_ok = bind_strict_reason(
        _of3_dt_fwd, object(), (), {"a": t, "s": t, "z": z, "_mask_trans": True},
        contract=boltz2_plugin._DIFF_TRANSFORMER_CONTRACT,
    )
    assert b_ok is not None and r_ok == "ok"

    b_mt_false, r_mt_false = bind_strict_reason(
        _of3_dt_fwd, object(), (), {"a": t, "s": t, "z": z, "_mask_trans": False},
        contract=boltz2_plugin._DIFF_TRANSFORMER_CONTRACT,
    )
    assert b_mt_false is None and "non_default_param:_mask_trans" in r_mt_false

    b_pbc, r_pbc = bind_strict_reason(
        _of3_dt_fwd, object(), (), {"a": t, "s": t, "z": z, "pair_bias_cache": {}},
        contract=boltz2_plugin._DIFF_TRANSFORMER_CONTRACT,
    )
    assert b_pbc is None and "non_default_param:pair_bias_cache" in r_pbc

    # Full OpenFold3 DiffusionTransformer dispatch: all-valid/None mask accepted, padded declines.
    class _AdaLN(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.a_norm = nn.LayerNorm(c, elementwise_affine=False)
            self.ln_s = nn.LayerNorm(c, elementwise_affine=True)
            self.gamma = nn.Linear(c, c, bias=True)
            self.beta = nn.Linear(c, c, bias=False)

    class _DiffAttn(nn.Module):
        def __init__(self, c: int, h: int, d: int) -> None:
            super().__init__()
            self.num_heads = h
            self.h_s = h
            self.d_s = d
            self.use_qk_norm = False
            self.adaln = _AdaLN(c)
            self.norm_z = nn.LayerNorm(c)
            self.proj_z = nn.Linear(c, h, bias=False)
            self.proj_q = nn.Linear(c, h * d, bias=True)
            self.proj_k = nn.Linear(c, h * d, bias=False)
            self.proj_v = nn.Linear(c, h * d, bias=False)
            self.proj_g = nn.Linear(c, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c, bias=False)
            self.output_projection = nn.Sequential(nn.Linear(c, c, bias=True), nn.Sigmoid())

    class _DiffTrans(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.adaln = _AdaLN(c)
            self.fc1 = nn.Linear(c, c * 2, bias=False)
            self.fc2 = nn.Linear(c, c * 2, bias=False)
            self.fc3 = nn.Linear(c * 2, c, bias=False)
            self.output_projection = nn.Sequential(nn.Linear(c, c, bias=True), nn.Sigmoid())

    class _DTBlock(nn.Module):
        def __init__(self, c: int, h: int, d: int) -> None:
            super().__init__()
            self.attention = _DiffAttn(c, h, d)
            self.transition = _DiffTrans(c)

    class _OF3DT(nn.Module):
        __module__ = "openfold3.core.model.layers.diffusion_transformer"

        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DTBlock(16, 2, 8)])

        def forward(self, a, s, z, mask=None, _mask_trans=True, pair_bias_cache=None):
            del s, z, mask, _mask_trans, pair_bias_cache
            return a + 99.0

    _OF3DT.__name__ = "DiffusionTransformer"
    _install_fake_mod(monkeypatch, "openfold3.core.model.layers.diffusion_transformer", DiffusionTransformer=_OF3DT)
    calls = {"n": 0}
    orig_op = torch.ops.ariax_formers.diff_transformer_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda *a: (calls.__setitem__("n", calls["n"] + 1), orig_op(*a))[1],
    )
    assert of3_plugin.patch_openfold3().active
    try:
        reset_dispatch_stats()
        dt = _freeze(_OF3DT())
        a = torch.randn(1, 4, 16)
        s = torch.randn(1, 4, 16)
        z_t = torch.randn(1, 4, 4, 16)
        dt(a, s, z_t, mask=None, _mask_trans=True)
        assert calls["n"] == 1
        dt(a, s, z_t, mask=torch.ones(1, 4), _mask_trans=True)
        assert calls["n"] == 2
        out_pad = dt(a, s, z_t, mask=torch.tensor([[1.0, 1.0, 0.0, 0.0]]), _mask_trans=True)
        assert calls["n"] == 2
        assert torch.allclose(out_pad, a + 99.0)
        assert any("masked_transition_unsupported" in k for k in get_dispatch_stats()["declines"])
        of3_plugin.unpatch_module(dt)
    finally:
        of3_plugin.unpatch_openfold3()

    # _OF3_PAIRFORMER_CONTRACT kernel flags & transition_ckpt_chunk_size
    def _of3_pf_fwd(
        self,
        si,
        zij,
        single_mask=None,
        zij_mask=None,
        transition_ckpt_chunk_size=None,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_high_precision_attention=False,
    ):
        return si, zij

    b_pf_ok, r_pf_ok = bind_strict_reason(
        _of3_pf_fwd,
        object(),
        (),
        {
            "si": t,
            "zij": z,
            "transition_ckpt_chunk_size": 64,
            "use_cueq_triangle_kernels": False,
            "use_triton_triangle_kernels": False,
            "use_high_precision_attention": False,
        },
        contract=of3_plugin._OF3_PAIRFORMER_CONTRACT,
    )
    assert b_pf_ok is not None and r_pf_ok == "ok"

    for flag in ("use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_high_precision_attention"):
        b_bad, r_bad = bind_strict_reason(
            _of3_pf_fwd, object(), (), {"si": t, "zij": z, flag: True},
            contract=of3_plugin._OF3_PAIRFORMER_CONTRACT,
        )
        assert b_bad is None and f"non_default_param:{flag}" in r_bad

    san = sanitize_verify_kwargs(
        {"use_cueq_triangle_kernels": True, "use_triton_triangle_kernels": True, "other": 1}
    )
    assert san == {"use_cueq_triangle_kernels": False, "use_triton_triangle_kernels": False, "other": 1}


# ---------------------------------------------------------------------------
# 4. BoltzGen use_uniform_bias guard
# ---------------------------------------------------------------------------


def test_boltzgen_use_uniform_bias_guard() -> None:
    def _bg_dt_fwd(self, a, s, bias, mask=None, use_uniform_bias=False):
        return a

    t = torch.zeros(1, 4, 8)
    b = torch.zeros(1, 4, 4, 8)
    for ok_val in (False, None):
        bound, reason = bind_strict_reason(
            _bg_dt_fwd, object(), (), {"a": t, "s": t, "bias": b, "use_uniform_bias": ok_val},
            contract=boltz2_plugin._DIFF_TRANSFORMER_CONTRACT,
        )
        assert bound is not None and reason == "ok"
    bound_bad, reason_bad = bind_strict_reason(
        _bg_dt_fwd, object(), (), {"a": t, "s": t, "bias": b, "use_uniform_bias": True},
        contract=boltz2_plugin._DIFF_TRANSFORMER_CONTRACT,
    )
    assert bound_bad is None and reason_bad == "non_default_param:use_uniform_bias"


# ---------------------------------------------------------------------------
# 5. ESMFold2 P0 guards: return_intermediates, inference_cache, inplace, rowpair
# ---------------------------------------------------------------------------


def test_esmfold2_p0_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeEF2Diff(nn.Module):
        def forward(
            self,
            token_hidden_states,
            single_states,
            attention_biases,
            return_intermediates=False,
            inference_cache=None,
        ):
            del single_states, attention_biases, inference_cache
            return (token_hidden_states + 7.0, ["real_inter"]) if return_intermediates else token_hidden_states + 7.0

    # Stub detector so contract binding & rowpair checks run directly.
    fake_spec = types.SimpleNamespace(n_blocks=2, c_s_cond=16, c_a=16, n_heads=2, d_head=8, c_z=0, precomputed_bias=True)
    monkeypatch.setattr(ef2_plugin, "detect_esmfold2_diff_module", lambda _m: fake_spec)

    mod = _FakeEF2Diff().eval().requires_grad_(False)
    a = torch.zeros(1, 4, 16)
    s = torch.zeros(1, 4, 16)
    biases = [torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 4)]

    reset_dispatch_stats()
    handled_ri, out_ri = ef2_plugin._dispatch_esmfold2_diff_call(
        mod,
        type(mod).forward,
        (),
        {"token_hidden_states": a, "single_states": s, "attention_biases": biases, "return_intermediates": True},
    )
    assert handled_ri is False and isinstance(out_ri, tuple) and out_ri[1] == ["real_inter"]
    assert any("return_intermediates" in k for k in get_dispatch_stats()["declines"])

    # Benign dicts pass contract binding (declined only later by mock detector/CPU path, not inference_cache).
    for benign_cache in ({}, {"z": torch.zeros(1, 2, 4, 4)}):
        b_ok, r_ok = bind_strict_reason(
            type(mod).forward,
            mod,
            (),
            {"token_hidden_states": a, "single_states": s, "attention_biases": biases, "inference_cache": benign_cache},
            contract=ef2_plugin._select_ef2_diff_contract(type(mod).forward),
        )
        assert b_ok is not None and r_ok == "ok"

    # pair_bias_rows and non-Mapping inference_cache values must decline with "inference_cache".
    for bad_cache in ({"pair_bias_rows": []}, "bad", 123):
        reset_dispatch_stats()
        handled_ic, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            mod,
            type(mod).forward,
            (),
            {"token_hidden_states": a, "single_states": s, "attention_biases": biases, "inference_cache": bad_cache},
        )
        assert handled_ic is False
        assert any("inference_cache" in k for k in get_dispatch_stats()["declines"])

    # FoldingTrunk contract binds inplace=True.
    def _trunk_fwd(self, z, pair_mask=None, no_recycles=3, inplace=False):
        return z

    b_tr, r_tr = bind_strict_reason(
        _trunk_fwd, object(), (), {"z": torch.zeros(1, 4, 4, 16), "inplace": True},
        contract=ef2_plugin._ESMFOLD2_TRUNK_CONTRACT,
    )
    assert b_tr is not None and r_tr == "ok"

    # Active rowpair layout declines on BOTH trunk and diffusion.
    _install_fake_mod(monkeypatch, "esm.models.esmfold2.rowpair", current_layout=lambda: object())
    reset_dispatch_stats()
    handled_td, out_td = ef2_plugin._dispatch_esmfold2_trunk_call(
        mod,
        None,  # type: ignore[arg-type]
        (),
        {},
        bind_fn=type(mod).forward,
        wants_self=True,
        fallback=lambda: "trunk_fb",
        active_cache=None,
        slab_op_flags=0,
    )
    assert handled_td is False and out_td == "trunk_fb"
    assert any("rowpair_sharded_layout" in k for k in get_dispatch_stats()["declines"])

    reset_dispatch_stats()
    handled_dd, out_dd = ef2_plugin._dispatch_esmfold2_diff_call(
        mod,
        type(mod).forward,
        (),
        {"token_hidden_states": a, "single_states": s, "attention_biases": biases},
    )
    assert handled_dd is False and torch.allclose(out_dd, a + 7.0)
    assert any("rowpair_sharded_layout" in k for k in get_dispatch_stats()["declines"])


# ---------------------------------------------------------------------------
# 6. MPNN P0 fixes: tied_sample order, Kuhlman flags, 3-key CUDA return, DISCO/protpardelle
# ---------------------------------------------------------------------------


def test_mpnn_tied_sample_order_kuhlman_3key_and_variant_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_args: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _orig_tied(
        self,
        X,
        randn,
        S_true,
        chain_mask,
        chain_encoding_all,
        residue_idx,
        mask=None,
        temperature=1.0,
        omit_AAs_np=None,
        bias_AAs_np=None,
        chain_M_pos=None,
        omit_AA_mask=None,
        pssm_coef=None,
        pssm_bias=None,
        pssm_multi=None,
        pssm_log_odds_flag=None,
        pssm_log_odds_mask=None,
        pssm_bias_flag=None,
        tied_pos=None,
        tied_beta=None,
        bias_by_res=None,
        invert_probs=False,
        bidir=False,
        bidir_table_dir=None,
    ):
        captured_args.append(
            (
                (tied_pos, tied_beta, bias_by_res),
                {"invert_probs": invert_probs, "bidir": bidir, "bidir_table_dir": bidir_table_dir},
            )
        )
        return {"sentinel": (tied_pos, tied_beta, bias_by_res)}

    def _orig_sample(
        self,
        X,
        randn,
        S_true,
        chain_mask,
        chain_encoding_all,
        residue_idx,
        mask=None,
        temperature=1.0,
        omit_AAs_np=None,
        bias_AAs_np=None,
        chain_M_pos=None,
        omit_AA_mask=None,
        pssm_coef=None,
        pssm_bias=None,
        pssm_multi=None,
        pssm_log_odds_flag=None,
        pssm_log_odds_mask=None,
        pssm_bias_flag=None,
        bias_by_res=None,
        invert_probs=False,
    ):
        captured_args.append(((bias_by_res,), {"invert_probs": invert_probs}))
        return {"sentinel": bias_by_res}

    class _FakeMPNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = types.SimpleNamespace(augment_eps=0.0)
            self.ca_only = False
            self.encoder_layers = nn.ModuleList()
            self.decoder_layers = nn.ModuleList()

    model = _FakeMPNN().eval()
    tied_w = mpnn_plugin._protein_mpnn_sample_wrapper(_orig_tied, tied=True)
    samp_w = mpnn_plugin._protein_mpnn_sample_wrapper(_orig_sample, tied=False)

    X = torch.zeros(1, 4, 4, 3)
    randn = torch.zeros(1, 4)
    S_true = torch.zeros(1, 4, dtype=torch.long)
    cm = torch.ones(1, 4)
    ce = torch.ones(1, 4, dtype=torch.long)
    ridx = torch.arange(4).unsqueeze(0)
    bbr = torch.full((1, 4, 21), 0.25)
    tpos = [[0, 1]]
    tbeta = [1.0]

    # 1. Exact positional preservation on fallback (tied_pos, tied_beta, bias_by_res).
    reset_dispatch_stats()
    res = tied_w(
        model, X, randn, S_true, cm, ce, ridx,
        None, 1.0, None, None, None, None, None, None, None, None, None, None,
        tpos, tbeta, bbr,
    )
    assert res["sentinel"] == (tpos, tbeta, bbr)
    assert captured_args[-1][0] == (tpos, tbeta, bbr)
    assert any("non_cuda_device" in k for k in get_dispatch_stats()["declines"])

    # 2. Kuhlman inert defaults reach non_cuda_device; active flags decline with exact reason.
    reset_dispatch_stats()
    samp_w(model, X, randn, S_true, cm, ce, ridx, invert_probs=False)
    assert any("non_cuda_device" in k for k in get_dispatch_stats()["declines"])

    reset_dispatch_stats()
    samp_w(model, X, randn, S_true, cm, ce, ridx, invert_probs=True)
    assert any("invert_probs_unsupported" in k for k in get_dispatch_stats()["declines"])

    reset_dispatch_stats()
    tied_w(model, X, randn, S_true, cm, ce, ridx, invert_probs=False, bidir=False, bidir_table_dir=None)
    assert any("non_cuda_device" in k for k in get_dispatch_stats()["declines"])

    for kw, expected in (
        ({"invert_probs": True}, "invert_probs_unsupported"),
        ({"bidir": True}, "bidir_unsupported"),
        ({"bidir_table_dir": "/tmp"}, "bidir_unsupported"),
    ):
        reset_dispatch_stats()
        tied_w(model, X, randn, S_true, cm, ce, ridx, **kw)
        assert any(expected in k for k in get_dispatch_stats()["declines"])

    # 3. Mocked CUDA dispatch returns EXACT 3 keys {"S", "probs", "decoding_order"} (no "log_probs").
    class _FakeCudaDev:
        type = "cuda"

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.device = _FakeCudaDev()
            self.shape = t.shape

        def float(self):
            return self._t.float()

        def to(self, **_kw):
            return self._t

    s_out_t = torch.zeros(1, 4, dtype=torch.long)
    probs_t = torch.zeros(1, 4, 21)
    log_probs_t = torch.zeros(1, 4, 21)
    order_t = torch.arange(4).unsqueeze(0)
    monkeypatch.setattr(mpnn_plugin, "_get_native_op", lambda _name: object())
    monkeypatch.setattr(mpnn_plugin, "prepare_mpnn", lambda *a, **kw: object())
    monkeypatch.setattr(
        mpnn_plugin,
        "sample_mpnn",
        lambda *a, **kw: {
            "S": s_out_t,
            "probs": probs_t,
            "log_probs": log_probs_t,
            "decoding_order": order_t,
        },
    )
    orig_ones = torch.ones
    orig_zeros = torch.zeros
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: orig_ones(*a, **{k: v for k, v in kw.items() if k != "device"}))
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{k: v for k, v in kw.items() if k != "device"}))
    fake_X = _FakeCudaTensor(X)
    monkeypatch.setattr(torch, "equal", lambda a, b: True)
    cuda_out = tied_w(model, fake_X, randn, S_true, cm, ce, ridx)
    assert set(cuda_out.keys()) == {"S", "probs", "decoding_order"}
    assert "log_probs" not in cuda_out

    # 4. DISCO & protpardelle module guards + sparse_models time_block* guard.
    m_disco1 = _FakeMPNN().eval()
    m_disco1.embed_diffusion_time = True
    assert mpnn_plugin._ineligible_module_reason(m_disco1) == "embed_diffusion_time_unsupported"

    m_disco2 = _FakeMPNN().eval()
    m_disco2.fourier_embedding = nn.Linear(4, 4)
    assert mpnn_plugin._ineligible_module_reason(m_disco2) == "embed_diffusion_time_unsupported"

    lig_w = mpnn_plugin._ligand_mpnn_sample_wrapper(lambda _s, fd: {"fd": fd})
    reset_dispatch_stats()
    lig_w(model, {"structure_noise_level": torch.tensor([0.1])})
    assert any("embed_diffusion_time_unsupported" in k for k in get_dispatch_stats()["declines"])

    m_pp1 = _FakeMPNN().eval()
    m_pp1.time_cond_dim = 16
    assert mpnn_plugin._ineligible_module_reason(m_pp1) == "noise_conditional_mpnn_unsupported"

    m_pp2 = _FakeMPNN().eval()
    m_pp2.time_block = nn.Linear(4, 4)
    assert mpnn_plugin._ineligible_module_reason(m_pp2) == "noise_conditional_mpnn_unsupported"

    m_pp3 = _FakeMPNN().eval()
    blk = nn.Module()
    blk.time_block1 = nn.Linear(4, 4)
    m_pp3.encoder_layers = nn.ModuleList([blk])
    assert mpnn_plugin._ineligible_module_reason(m_pp3) == "noise_conditional_mpnn_unsupported"

    m_pp4 = _FakeMPNN().eval()
    m_pp4.input_S_is_embeddings = True
    assert mpnn_plugin._ineligible_module_reason(m_pp4) == "noise_conditional_mpnn_unsupported"

    assert sparse_plugin._prepare_mpnn_layer(blk, is_enc=True, args=(), kwargs={}) is None


# ---------------------------------------------------------------------------
# 7. Kabsch weighted_rigid_align (Protenix, OpenDDE, Boltz-2)
# ---------------------------------------------------------------------------


def test_kabsch_weighted_rigid_align_signature_stop_grad_and_opendde_zero_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _kabsch_stub(pred: torch.Tensor, true: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        calls.append("native")
        return pred * 0.0 + true * 0.0 + w.sum(dim=-1, keepdim=True).unsqueeze(-1)

    monkeypatch.setattr(boltz2_plugin, "_try_kabsch_align_fwd", _kabsch_stub)

    def _px_wra(x, x_target, atom_weight, stop_gradient=True):
        del x, x_target, atom_weight, stop_gradient
        calls.append("fallback")
        return torch.full((1, 3, 3), -1.0)

    def _b2_wra(pred_coords, true_coords, weights, mask=None):
        del pred_coords, true_coords, weights, mask
        calls.append("fallback")
        return torch.full((1, 3, 3), -2.0)

    px_wrapped = boltz2_plugin._wrap_weighted_rigid_align(_px_wra, "protenix")
    od_wrapped = boltz2_plugin._wrap_weighted_rigid_align(_px_wra, "opendde")
    b2_wrapped = boltz2_plugin._wrap_weighted_rigid_align(_b2_wra, "boltz2")

    p = torch.randn(1, 3, 3, requires_grad=True)
    t = torch.randn(1, 3, 3, requires_grad=True)
    w = torch.ones(1, 3)

    # Default omitted, positional, and kwarg stop_gradient=True detach even when inputs require_grad.
    for out in (
        px_wrapped(p, t, w),
        px_wrapped(p, t, w, True),
        px_wrapped(p, t, w, stop_gradient=True),
    ):
        assert out.requires_grad is False
        assert calls[-1] == "native"

    # stop_gradient=False with requires_grad=True declines.
    out_sg_f = px_wrapped(p, t, w, False)
    assert calls[-1] == "fallback" and out_sg_f[0, 0, 0].item() == -1.0

    # Non-bool stop_gradient declines.
    out_bad = px_wrapped(p, t, w, stop_gradient="yes")
    assert calls[-1] == "fallback" and out_bad[0, 0, 0].item() == -1.0

    # Boltz-2 tensor mask works when grad disabled.
    with torch.no_grad():
        out_b2 = b2_wrapped(p.detach(), t.detach(), w, torch.tensor([[1.0, 1.0, 0.0]]))
    assert calls[-1] == "native" and abs(out_b2[0, 0, 0].item() - 2.0) < 1e-6

    # OpenDDE sum(w) == 0 uses native identity; 0 < sum(w) <= 1e-12 declines cleanly.
    out_zero = od_wrapped(p.detach(), t.detach(), torch.zeros(1, 3))
    assert calls[-1] == "native" and abs(out_zero[0, 0, 0].item() - 0.0) < 1e-6

    out_tiny = od_wrapped(p.detach(), t.detach(), torch.tensor([[1e-13, 0.0, 0.0]]))
    assert calls[-1] == "fallback" and out_tiny[0, 0, 0].item() == -1.0


# ---------------------------------------------------------------------------
# 8. IPA Models (openfold, Frame2Seq, bioemu, ImmuneBuilder, IgFold)
# ---------------------------------------------------------------------------


class _FakeRigid:
    def __init__(self, rot: torch.Tensor, trans: torch.Tensor) -> None:
        self._rot = rot
        self._trans = trans

    def get_rots(self):
        return types.SimpleNamespace(get_rot_mats=lambda: self._rot)

    def get_trans(self):
        return self._trans


class _FakeOpenFoldIPA(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 8, h: int = 2, c_h: int = 8, n_qk: int = 2, n_v: int = 2) -> None:
        super().__init__()
        self.no_heads = h
        self.c_hidden = c_h
        self.no_qk_points = n_qk
        self.no_v_points = n_v
        self.linear_q = nn.Linear(c_s, h * c_h)
        self.linear_kv = nn.Linear(c_s, 2 * h * c_h)
        self.linear_q_points = nn.Linear(c_s, h * n_qk * 3)
        self.linear_kv_points = nn.Linear(c_s, h * (n_qk + n_v) * 3)
        self.linear_b = nn.Linear(c_z, h)
        self.head_weights = nn.Parameter(torch.zeros(h))
        self.linear_out = nn.Linear(h * (c_z + c_h + 4 * n_v), c_s)

    def forward(
        self,
        s,
        z,
        r,
        mask,
        inplace_safe=False,
        _offload_inference=False,
        _z_reference_list=None,
        attn_drop_rate=0.0,
    ):
        del z, r, mask, inplace_safe, _offload_inference, _z_reference_list, attn_drop_rate
        return s + 100.0


def test_ipa_openfold_frame2seq_and_decline_verified_dialects() -> None:
    mod = _freeze(_FakeOpenFoldIPA())
    s = torch.randn(1, 4, 16)
    z = torch.randn(1, 4, 4, 8)
    r = _FakeRigid(torch.eye(3).expand(1, 4, 3, 3).clone(), torch.zeros(1, 4, 3))
    m = torch.ones(1, 4)

    # _z_reference_list=None (kwarg & pos arg 7) + attn_drop_rate=0.0 (kwarg & pos arg 8) parse cleanly.
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m), {"_z_reference_list": None}) is not None
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m, False, False, None), {}) is not None
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m), {"attn_drop_rate": 0.0}) is not None
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m, False, False, None, 0.0), {}) is not None

    # Non-None _z_reference_list, _offload_inference=True, nonzero attn_drop_rate all decline.
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m), {"_z_reference_list": [z]}) is None
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m, False, False, [z]), {}) is None
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m), {"_offload_inference": True}) is None
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m), {"attn_drop_rate": 0.2}) is None
    assert ipa_plugin._parse_ipa_call("openfold", (s, z, r, m, False, False, None, 0.2), {}) is None

    # CPU numerical parity across _z_reference_list=None and attn_drop_rate=0.0.
    plan_kw = ipa_plugin._prepare_ipa_dispatch(
        mod, "openfold", "auto", False, (s, z, r, m), {"_z_reference_list": None, "attn_drop_rate": 0.0}
    )
    plan_pos = ipa_plugin._prepare_ipa_dispatch(
        mod, "openfold", "auto", False, (s, z, r, m, False, False, None, 0.0), {}
    )
    assert plan_kw is not None and plan_pos is not None
    y_kw = ipa_plugin._run_ipa_plan(mod, plan_kw)
    y_pos = ipa_plugin._run_ipa_plan(mod, plan_pos)
    assert y_kw.shape == s.shape
    assert torch.allclose(y_kw, y_pos, atol=1e-6, rtol=1e-6)

    # Multimer IPA, real BioEmu, real ImmuneBuilder, and nn.Identity()-stubbed IgFold decline cleanly.
    mm = type("InvariantPointAttentionMultimer", (_FakeOpenFoldIPA,), {})()
    assert ipa_plugin.detect_ipa_dialect(mm) is None
    mm_flag = _FakeOpenFoldIPA()
    mm_flag.is_multimer = True
    assert ipa_plugin.detect_ipa_dialect(mm_flag) is None

    for attrs in (
        ("dropout", "fc_out", "pair_bias", "pair_value", "point_key", "point_query", "point_value", "scalar_key", "scalar_query", "scalar_value", "trained_point_weight"),
        ("final_linear", "point_weight", "to_scalar_edge_attention_bias", "to_scalar_qkv", "to_vector_qk", "to_vector_v"),
        ("point_weights", "to_out", "to_pairwise_attn_bias", "to_point_k", "to_point_q", "to_point_v", "to_scalar_k", "to_scalar_q", "to_scalar_v"),
    ):
        real_mod = nn.Module()
        for a_name in attrs:
            setattr(real_mod, a_name, nn.Identity())
        real_mod.forward = lambda *_a, **_kw: None  # type: ignore[method-assign]
        assert ipa_plugin.detect_ipa_dialect(real_mod) is None

    # Real IgFold lucidrains IPABlock.InvariantPointAttention shape is detected as "igfold_lucidrains".
    class Rearrange(nn.Module):
        def __init__(self, pattern: str) -> None:
            super().__init__()
            self.pattern = pattern
            self.axes_lengths: dict[str, int] = {}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 3, 1, 2).reshape(x.shape[0] * x.shape[3], x.shape[1], x.shape[2])

    ig_mod = nn.Module()
    ig_mod.heads = 2
    ig_mod.require_pairwise_repr = True
    ig_mod.scalar_attn_logits_scale = 1.0
    ig_mod.point_attn_logits_scale = 1.0
    ig_mod.pairwise_attn_logits_scale = 1.0
    ig_mod.eps = 1e-8
    ig_mod.point_weights = nn.Parameter(torch.zeros(2))
    ig_mod.to_scalar_q = nn.Linear(8, 8, bias=False)
    ig_mod.to_scalar_k = nn.Linear(8, 8, bias=False)
    ig_mod.to_scalar_v = nn.Linear(8, 8, bias=False)
    ig_mod.to_point_q = nn.Linear(8, 12, bias=False)
    ig_mod.to_point_k = nn.Linear(8, 12, bias=False)
    ig_mod.to_point_v = nn.Linear(8, 12, bias=False)
    ig_mod.to_pairwise_attn_bias = nn.Sequential(nn.Linear(4, 2), Rearrange("b ... h -> (b h) ..."))
    ig_mod.to_out = nn.Linear(2 * (4 + 8 + 4), 8)
    ig_mod.forward = lambda *_a, **_kw: None  # type: ignore[method-assign]
    assert ipa_plugin.detect_ipa_dialect(ig_mod) == "igfold_lucidrains"


# ---------------------------------------------------------------------------
# 9. RF3/RFD3 & Wave 16-E Ecosystem Guards
# ---------------------------------------------------------------------------


def test_rf3_rfd4_and_chai1_ecosystem_guards() -> None:
    # 1. no_residual_connection_between_attention_and_transition=True -> dit_no_residual_fallback
    blk_nr = nn.Module()
    blk_nr.no_residual_connection_between_attention_and_transition = True
    m_nr = nn.Module()
    m_nr.layers = nn.ModuleList([blk_nr])
    reset_dispatch_stats()
    assert rf3_plugin._dispatch_rf3_call(m_nr.eval(), lambda: "orig_nr", (), {}) == "orig_nr"
    assert any("dit_no_residual_fallback" in k for k in get_dispatch_stats()["declines"])

    # 2. kq_norm=True and ln_q/ln_k -> dit_qknorm_fallback
    for setup in ("kq_norm", "ln_qk"):
        blk_qk = nn.Module()
        attn = nn.Module()
        if setup == "kq_norm":
            attn.kq_norm = True
        else:
            attn.ln_q = nn.LayerNorm(4)
            attn.ln_k = nn.LayerNorm(4)
        blk_qk.attention_pair_bias = attn
        m_qk = nn.Module()
        m_qk.layers = nn.ModuleList([blk_qk])
        reset_dispatch_stats()
        assert rf3_plugin._dispatch_rf3_call(m_qk.eval(), lambda: "orig_qk", (), {}) == "orig_qk"
        assert any("dit_qknorm_fallback" in k for k in get_dispatch_stats()["declines"])

    # 3. RF3 1/L-scaled TriangleMultiplication -> rf3_trimul_1_over_l_fallback
    tm = nn.Module()
    tm.direction = "outgoing"
    tm.p_in = nn.Linear(8, 8)
    tm.g_in = nn.Linear(8, 8)
    tm.p_out = nn.Linear(8, 8)
    tm.g_out = nn.Linear(8, 8)
    pf_blk = nn.Module()
    pf_blk.tri_mul_out = tm
    pf_blk.tri_mul_in = tm
    pf_blk.tri_att_start = nn.Identity()
    m_pf = nn.Module()
    m_pf.layers = nn.ModuleList([pf_blk])
    reset_dispatch_stats()
    assert rf3_plugin._dispatch_rf3_call(m_pf.eval(), lambda: "orig_tm", (), {}) == "orig_tm"
    assert any("rf3_trimul_1_over_l_fallback" in k for k in get_dispatch_stats()["declines"])

    # 4. RFD4 transformer_layers + pair_update_layers -> awaiting_ecosystem_ext_binding
    m_rfd4 = nn.Module()
    m_rfd4.transformer_layers = nn.ModuleList([nn.Identity()])
    m_rfd4.pair_update_layers = nn.ModuleList([nn.Identity()])
    assert rfd4_plugin.detect_rfd4_dialect(m_rfd4) == "rms_adaln_dit_768"
    reset_dispatch_stats()
    assert rfd4_plugin._dispatch_rfd4_call(m_rfd4.eval(), lambda: "orig_rfd4", (), {}) == "orig_rfd4"
    assert any("awaiting_ecosystem_ext_binding" in k for k in get_dispatch_stats()["declines"])

    # 5. chai_lab.chai1:ModuleWrapper -> torchscript_module_wrapper
    MW = type("ModuleWrapper", (nn.Module,), {"__module__": "chai_lab.chai1"})
    mw = MW().eval()
    reset_dispatch_stats()
    assert chai1_plugin._dispatch_chai1_call(mw, lambda: "orig_mw", (), {}) == "orig_mw"
    assert any("torchscript_module_wrapper" in k for k in get_dispatch_stats()["declines"])
    res_mw = chai1_plugin.convert_chai1_module(mw)
    assert res_mw.active is False and res_mw.reason == "torchscript_module_wrapper"


# ---------------------------------------------------------------------------
# 10. JAX/AF2 Ecosystem (ColabFold 3-tuple, half_dtype=float16, PartialCraft, BindCraft2, mber)
# ---------------------------------------------------------------------------


def test_af2_colabfold_tuples_float16_guard_and_mber_coexistence(monkeypatch: pytest.MonkeyPatch) -> None:
    packed_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        _af2_common,
        "get_or_pack_model_slabs",
        lambda params, **kw: packed_calls.append({"params": params, **kw}),
    )

    runner = types.SimpleNamespace(config={"model": {"global_config": {"bfloat16": True}}})
    p3 = {"w": 3}
    p2 = {"w": 2}
    loader3 = _af2_common._wrap_load_models_and_params(
        lambda: [("model_1", runner, p3)], plugin_name="colabfold", strict=False
    )
    loader3()
    assert packed_calls[-1]["params"] is p3

    loader2 = _af2_common._wrap_load_models_and_params(
        lambda: [("model_1", p2)], plugin_name="colabfold", strict=False
    )
    loader2()
    assert packed_calls[-1]["params"] is p2

    # half_dtype="float16" declines across prepack AND eligibility EVEN with bfloat16=True and AFM_FORCE_BF16=1!
    monkeypatch.setenv("AFM_FORCE_BF16", "1")
    monkeypatch.setattr(_af2_common, "_is_haiku_running_init", lambda: False)
    monkeypatch.setattr(_af2_common, "get_current_haiku_frame", lambda: types.SimpleNamespace(params_frozen=True))
    monkeypatch.setattr(_af2_common.afm_backends, "backend_is_available", lambda _b: True)
    monkeypatch.setattr(_af2_common.afm_backends, "backend_supports_coarse_trunk", lambda _b: True)
    monkeypatch.setattr(_af2_common.afm_backends, "backend_device_supported", lambda _b: (True, "ok"))
    monkeypatch.setattr(_af2_common.afm_backends, "backend_supports_precision", lambda _b: (True, "ok"))
    fake_backend = types.SimpleNamespace(is_native_enabled=lambda: True)

    gc_fp16 = {"bfloat16": True, "half_dtype": "float16", "use_cueq": False}
    reset_dispatch_stats()
    ok_elig, reason_elig, _ = _af2_common._check_base_eligibility(
        global_config=gc_fp16, backend=fake_backend, stage="evo", plugin_name="colabfold"
    )
    assert ok_elig is False and reason_elig == "half_dtype_float16"
    assert _af2_common._default_is_sm_config_eligible(object(), gc_fp16, None, None) is False
    assert any("half_dtype_float16" in k for k in get_dispatch_stats()["declines"])

    # Real get_or_pack_model_slabs & get_or_pack_pair_step_slabs decline float16 too.
    monkeypatch.undo()
    monkeypatch.setenv("AFM_FORCE_BF16", "1")
    monkeypatch.setenv("AFM_STAGE1_PAIR_ONLY", "1")
    reset_dispatch_stats()
    assert _af2_common.get_or_pack_model_slabs({"w": 1}, global_config=gc_fp16, plugin_name="colabfold") is None
    assert _af2_common.get_or_pack_pair_step_slabs({"w": 1}, global_config=gc_fp16, plugin_name="colabfold") is None
    declines = get_dispatch_stats()["declines"]
    assert any("preload:half_dtype_float16" in k for k in declines)
    assert any("pair_steps_preload:half_dtype_float16" in k for k in declines)

    # PartialCraft, BindCraft2 monomer, and mber triggers + hooks.
    for pc_mod in (
        "custom_design.colabdesign.af.model",
        "src.custom_design.colabdesign.af.model",
    ):
        assert pc_mod in cd_plugin.PLUGIN.trigger_modules
        assert (pc_mod, "mk_custom_af_model", "_get_model", "colabdesign_get_model") in cd_plugin.PLUGIN.extra_outer_hooks
        assert afm_hook._STATIC_TRIGGER_NAMES[pc_mod] == ("colabdesign",)
    assert "bindcraft.af.alphafold.model.modules" in bc2_plugin.PLUGIN.trigger_modules
    assert "bindcraft.af.alphafold.model.modules" in afm_hook._STATIC_TRIGGER_NAMES
    for mber_mod in (
        "mber.models.alphafold.model.modules",
        "mber.models.alphafold.model.modules_multimer",
    ):
        assert mber_mod in af2_plugin.PLUGIN.trigger_modules
        assert afm_hook._STATIC_TRIGGER_NAMES[mber_mod] == ("alphafold2",)

    # mber-open coexistence with active colabfold plugin.
    monkeypatch.setattr(af2_plugin, "is_module_available", lambda name: name in ("alphafold", "mber"))
    monkeypatch.setattr(cf_plugin.PLUGIN, "_active", True)
    assert af2_plugin.PLUGIN._precheck_available(strict=False) is None
    captured_seams: dict[str, Any] = {}
    monkeypatch.setattr(af2_plugin.PLUGIN, "_apply_seams_for", lambda **kw: captured_seams.update(kw))
    af2_plugin.PLUGIN._apply_seams(strict=False)
    assert captured_seams["outer_model_module"] == ""
    assert all(m.startswith("mber.") for m in captured_seams["module_names"])
    assert all(h[0].startswith("mber.") for h in captured_seams["extra_outer_hooks"])


# ---------------------------------------------------------------------------
# 11. Wave 1 Audit Regression Tests (#1–#14)
# ---------------------------------------------------------------------------


def test_audit_01_02_kabsch_small_weight_and_fp64_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _opendde_wra(x: torch.Tensor, x_target: torch.Tensor, atom_weight: torch.Tensor, stop_gradient: bool = True):
        # Faithful reproduction of OpenDDE weighted_rigid_align denominator clamp(min=1e-10)
        # and exact zero-weight identity branch.
        def _align() -> torch.Tensor:
            w = atom_weight
            w_sum = torch.sum(w, dim=-1, keepdim=True).unsqueeze(-1)
            w_safe = w_sum.clamp(min=1e-10)
            p_cent = torch.sum(x * w.unsqueeze(-1), dim=-2, keepdim=True) / w_safe
            t_cent = torch.sum(x_target * w.unsqueeze(-1), dim=-2, keepdim=True) / w_safe
            p_c = x - p_cent
            t_c = x_target - t_cent
            h = torch.matmul((p_c * w.unsqueeze(-1)).transpose(-2, -1), t_c)
            u, _, vh = torch.linalg.svd(h)
            u_t = u.transpose(-1, -2)
            v = vh.transpose(-1, -2)
            det = torch.linalg.det(torch.matmul(v, u_t))
            diag = torch.stack([torch.ones_like(det), torch.ones_like(det), det], dim=-1)
            rot = torch.matmul(torch.matmul(v, torch.diag_embed(diag).to(u.device)), u_t)
            out = torch.matmul(p_c, rot.transpose(-1, -2)) + t_cent
            zero_mask = w_sum.squeeze(-1).squeeze(-1) == 0
            if zero_mask.any():
                out = torch.where(zero_mask[..., None, None], x, out)
            return out

        if stop_gradient:
            with torch.no_grad():
                return _align().detach()
        return _align()

    def _protenix_wra(x: torch.Tensor, x_target: torch.Tensor, atom_weight: torch.Tensor, stop_gradient: bool = True):
        del x_target, atom_weight, stop_gradient
        return torch.full_like(x, -3.0)

    def _boltz2_wra(pred_coords: torch.Tensor, true_coords: torch.Tensor, weights: torch.Tensor, mask: Any = None):
        del true_coords, weights, mask
        return pred_coords + 1.0

    # #1: Small-weight Kabsch semantics (OpenDDE 5e-11 -> 1.5 NOT 2.0; Protenix 0 & 5e-11 decline).
    calls: list[str] = []

    def _kabsch_sentinel(pred: torch.Tensor, tgt: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        del tgt, w
        calls.append("native")
        return torch.full_like(pred, 2.0)

    monkeypatch.setattr(boltz2_plugin, "_try_kabsch_align_fwd", _kabsch_sentinel)
    od_w = boltz2_plugin._wrap_weighted_rigid_align(_opendde_wra, "opendde")
    px_w = boltz2_plugin._wrap_weighted_rigid_align(_protenix_wra, "protenix")
    b2_w = boltz2_plugin._wrap_weighted_rigid_align(_boltz2_wra, "boltz2")

    p = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
    t = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]], dtype=torch.float32)
    w_small = torch.tensor([[0.0, 5e-11]], dtype=torch.float32)
    w_zero = torch.zeros((1, 2), dtype=torch.float32)
    w_one = torch.tensor([[0.5, 0.5]], dtype=torch.float32)

    ref_small = _opendde_wra(p, t, w_small)
    assert abs(ref_small[0, 1, 0].item() - 1.5) < 1e-5

    reset_dispatch_stats()
    out_od_small = od_w(p, t, w_small)
    assert calls == []
    assert abs(out_od_small[0, 1, 0].item() - 1.5) < 1e-5
    assert abs(out_od_small[0, 1, 0].item() - 2.0) > 0.4
    assert any("small_weight_range" in k for k in get_dispatch_stats()["declines"])

    for w_ok in (w_zero, w_one):
        calls.clear()
        reset_dispatch_stats()
        out_od_ok = od_w(p, t, w_ok)
        assert calls == ["native"]
        assert torch.allclose(out_od_ok, torch.full_like(p, 2.0))
        assert get_dispatch_stats()["total_dispatches"] == 1

    for w_bad in (w_zero, w_small):
        calls.clear()
        reset_dispatch_stats()
        out_px_bad = px_w(p, t, w_bad)
        assert calls == []
        assert torch.equal(out_px_bad, torch.full_like(p, -3.0))
        assert any("small_weight_range" in k for k in get_dispatch_stats()["declines"])

    calls.clear()
    reset_dispatch_stats()
    out_px_ok = px_w(p, t, w_one)
    assert calls == ["native"]
    assert torch.allclose(out_px_ok, torch.full_like(p, 2.0))
    assert get_dispatch_stats()["total_dispatches"] == 1

    # #2: FP64 inputs decline with unsupported_dtype and preserve FP64 output dtype.
    p64 = torch.randn(1, 3, 3, dtype=torch.float64)
    t64 = torch.randn(1, 3, 3, dtype=torch.float64)
    w64 = torch.ones(1, 3, dtype=torch.float64)
    for name, wrapped in (("opendde", od_w), ("protenix", px_w), ("boltz2", b2_w)):
        calls.clear()
        reset_dispatch_stats()
        with torch.no_grad():
            out64 = wrapped(p64, t64, w64)
        assert calls == []
        assert out64.dtype == torch.float64
        assert f"{name}:kabsch_align_fwd:unsupported_dtype" in get_dispatch_stats()["declines"]

    monkeypatch.undo()
    assert boltz2_plugin._try_kabsch_align_fwd(p64, t64, w64) is None


def test_audit_03_frame2seq_padded_ipa_vs_genie3() -> None:
    class _Frame2SeqRigid(_FakeRigid):
        def apply(self, pts: torch.Tensor) -> torch.Tensor:
            # rot: [B, N, 1, 3, 3], pts: [B, N, K, 3]
            return torch.einsum("bnij,bnkj->bnki", self._rot, pts) + self._trans.unsqueeze(-2)

        def invert_apply(self, pts: torch.Tensor) -> torch.Tensor:
            # rot: [B, N, 3, 3], pts: [B, N, H, P, 3]
            diff = pts - self._trans[:, :, None, None, :]
            return torch.einsum("bnji,bnhpj->bnhpi", self._rot, diff)

    class _FakeFrame2SeqIPA(_FakeOpenFoldIPA):
        __module__ = "frame2seq.openfold.model.structure_module"

        def __init__(self) -> None:
            super().__init__(c_s=16, c_z=8, h=2, c_h=8, n_qk=2, n_v=2)
            self.eps = 1e-8
            self.inf = 1e5
            self.softplus = nn.Softplus()
            self.softmax = nn.Softmax(dim=-1)

        def forward(
            self,
            s,
            z,
            r,
            mask,
            inplace_safe=False,
            _offload_inference=False,
            _z_reference_list=None,
            attn_drop_rate=0.0,
        ):
            del inplace_safe, _offload_inference, _z_reference_list, attn_drop_rate
            z0 = z[0] if isinstance(z, (list, tuple)) else z
            bsz, n_res, _ = s.shape
            h, c_h = self.no_heads, self.c_hidden
            q = self.linear_q(s).view(bsz, n_res, h, c_h)
            k, v = torch.chunk(self.linear_kv(s).view(bsz, n_res, h, 2 * c_h), 2, dim=-1)
            q_pts = self.linear_q_points(s)
            q_pts = torch.stack(torch.split(q_pts, q_pts.shape[-1] // 3, dim=-1), dim=-1)
            q_pts = r.apply(q_pts).view(bsz, n_res, h, self.no_qk_points, 3)
            kv_pts = self.linear_kv_points(s)
            kv_pts = torch.stack(torch.split(kv_pts, kv_pts.shape[-1] // 3, dim=-1), dim=-1)
            kv_pts = r.apply(kv_pts).view(bsz, n_res, h, self.no_qk_points + self.no_v_points, 3)
            k_pts, v_pts = torch.split(kv_pts, [self.no_qk_points, self.no_v_points], dim=-2)

            b = self.linear_b(z0)
            a = torch.matmul(q.permute(0, 2, 1, 3), k.permute(0, 2, 3, 1))
            a = a * math.sqrt(1.0 / (3 * c_h)) + math.sqrt(1.0 / 3) * b.permute(0, 3, 1, 2)
            pt_att = ((q_pts.unsqueeze(-4) - k_pts.unsqueeze(-5)) ** 2).sum(dim=-1)
            hw = self.softplus(self.head_weights).view(1, 1, 1, -1, 1) * math.sqrt(
                1.0 / (3 * (self.no_qk_points * 9.0 / 2))
            )
            pt_att = (pt_att * hw).sum(dim=-1) * (-0.5)
            square_mask = self.inf * (mask.unsqueeze(-1) * mask.unsqueeze(-2) - 1.0)
            a = self.softmax(a + pt_att.permute(0, 3, 1, 2) + square_mask.unsqueeze(-3))

            o = torch.matmul(a, v.transpose(-2, -3)).transpose(-2, -3).reshape(bsz, n_res, -1)
            o_pt = torch.einsum("bhij,bjhpc->bihpc", a, v_pts)
            o_pt = r.invert_apply(o_pt)
            o_pt_norm = torch.sqrt(torch.sum(o_pt ** 2, dim=-1) + self.eps).reshape(bsz, n_res, -1)
            o_pt_flat = o_pt.reshape(bsz, n_res, -1, 3)
            o_pair = torch.matmul(a.transpose(-2, -3), z0).reshape(bsz, n_res, -1)
            return self.linear_out(torch.cat((o, *torch.unbind(o_pt_flat, dim=-1), o_pt_norm, o_pair), dim=-1))

    class _FakeGenie3IPA(_FakeOpenFoldIPA):
        __module__ = "genie3.generation.model.module.invariant_point_attention"

        def forward(self, s, z, t, mask=None):
            del z, t, mask
            return s + 55.0

    g = torch.Generator().manual_seed(19)
    f2s = _freeze(_FakeFrame2SeqIPA(), seed=19)
    g3 = _freeze(_FakeGenie3IPA(), seed=23)
    s = torch.randn(1, 4, 16, generator=g)
    z = torch.randn(1, 4, 4, 8, generator=g)
    r = _Frame2SeqRigid(torch.eye(3).expand(1, 4, 3, 3).clone(), torch.zeros(1, 4, 3))
    m_pad = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    m_all = torch.ones(1, 4)

    f2s_orig = type(f2s).forward
    ref_pad = f2s_orig(f2s, s, z, r, m_pad)
    ref_all = f2s_orig(f2s, s, z, r, m_all)
    f2s_wrapped = ipa_plugin._make_ipa_forward_wrapper(
        f2s_orig, dialect="openfold", pts_layout="auto", raw_head_weights=True
    )

    # Padded Frame2Seq declines with exact finite-mask mismatch reason and zero numerical error.
    reset_dispatch_stats()
    out_pad = f2s_wrapped(f2s, s, z, r, m_pad)
    stats_pad = get_dispatch_stats()
    assert stats_pad["total_dispatches"] == 0
    assert stats_pad["total_declines"] == 1
    assert "ipa_models:ipa_fwd:padded_mask_finite_inf_mismatch" in stats_pad["declines"]
    assert torch.equal(out_pad, ref_pad)

    # All-valid Frame2Seq dispatches with CPU parity.
    reset_dispatch_stats()
    out_all = f2s_wrapped(f2s, s, z, r, m_all)
    stats_all = get_dispatch_stats()
    assert stats_all["total_dispatches"] == 1
    assert stats_all["total_declines"] == 0
    assert torch.allclose(out_all, ref_all, atol=1e-5, rtol=1e-5)

    # Genie3 padded mask still dispatches cleanly.
    g3_wrapped = ipa_plugin._make_ipa_forward_wrapper(
        type(g3).forward, dialect="openfold", pts_layout="auto", raw_head_weights=True
    )
    reset_dispatch_stats()
    _ = g3_wrapped(g3, s, z, r, m_pad)
    stats_g3 = get_dispatch_stats()
    assert stats_g3["total_dispatches"] == 1
    assert stats_g3["total_declines"] == 0


def test_audit_04_08_11_mpnn_tied_semantics_inactive_pssm_and_kuhlman(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeMPNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = types.SimpleNamespace(augment_eps=0.0)
            self.ca_only = False
            self.encoder_layers = nn.ModuleList()
            self.decoder_layers = nn.ModuleList()

    def _orig_tied(
        self,
        X,
        randn,
        S_true,
        chain_mask,
        chain_encoding_all,
        residue_idx,
        mask=None,
        temperature=1.0,
        omit_AAs_np=None,
        bias_AAs_np=None,
        chain_M_pos=None,
        omit_AA_mask=None,
        pssm_coef=None,
        pssm_bias=None,
        pssm_multi=None,
        pssm_log_odds_flag=None,
        pssm_log_odds_mask=None,
        pssm_bias_flag=None,
        tied_pos=None,
        tied_beta=None,
        bias_by_res=None,
    ):
        del (
            self, X, randn, S_true, chain_mask, chain_encoding_all, residue_idx,
            mask, temperature, omit_AAs_np, bias_AAs_np, chain_M_pos, omit_AA_mask,
            pssm_coef, pssm_bias, pssm_multi, pssm_log_odds_flag, pssm_log_odds_mask,
            pssm_bias_flag, tied_pos, tied_beta, bias_by_res,
        )
        return {"fallback": True}

    class _FakeCudaDev:
        type = "cuda"

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.device = _FakeCudaDev()
            self.shape = t.shape

        def float(self):
            return self._t.float()

        def to(self, **_kw):
            return self._t

    captured_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(mpnn_plugin, "_get_native_op", lambda _name: object())
    monkeypatch.setattr(mpnn_plugin, "prepare_mpnn", lambda *a, **kw: object())

    def _fake_sample_mpnn(*_a: Any, **kw: Any) -> dict[str, torch.Tensor]:
        captured_calls.append(kw)
        bsz = int(kw["decoding_order"].shape[0])
        length = int(kw["decoding_order"].shape[1])
        return {
            "S": torch.zeros(bsz, length, dtype=torch.long),
            "probs": torch.zeros(bsz, length, 21),
            "log_probs": torch.zeros(bsz, length, 21),
            "decoding_order": kw["decoding_order"],
        }

    orig_ones = torch.ones
    orig_zeros = torch.zeros
    orig_tensor = torch.tensor
    monkeypatch.setattr(mpnn_plugin, "sample_mpnn", _fake_sample_mpnn)
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: orig_ones(*a, **{k: v for k, v in kw.items() if k != "device"}))
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{k: v for k, v in kw.items() if k != "device"}))
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda *a, **kw: orig_tensor(
            *a,
            **{k: v for k, v in kw.items() if not (k == "device" and isinstance(v, _FakeCudaDev))},
        ),
    )
    monkeypatch.setattr(torch, "equal", lambda _a, _b: True)

    model = _FakeMPNN().eval()
    tied_w = mpnn_plugin._protein_mpnn_sample_wrapper(_orig_tied, tied=True)

    # #4: Mixed designed+fixed tied group declines; tied_pos=[] with bsz>1 declines; all-designed dispatches.
    X1 = _FakeCudaTensor(torch.zeros(1, 4, 4, 3))
    r1 = torch.zeros(1, 4)
    s1 = torch.zeros(1, 4, dtype=torch.long)
    ce1 = torch.ones(1, 4, dtype=torch.long)
    ri1 = torch.arange(4).unsqueeze(0)

    captured_calls.clear()
    reset_dispatch_stats()
    out_mixed = tied_w(
        model, X1, r1, s1, torch.tensor([[1.0, 0.0, 1.0, 1.0]]), ce1, ri1,
        tied_pos=[[0, 1]], tied_beta=[1.0],
    )
    assert out_mixed == {"fallback": True} and not captured_calls
    assert any("tied_group_contains_fixed_position" in k for k in get_dispatch_stats()["declines"])

    X2 = _FakeCudaTensor(torch.zeros(2, 4, 4, 3))
    captured_calls.clear()
    reset_dispatch_stats()
    out_empty = tied_w(
        model, X2, torch.zeros(2, 4), torch.zeros(2, 4, dtype=torch.long),
        torch.ones(2, 4), torch.ones(2, 4, dtype=torch.long), ri1.repeat(2, 1),
        tied_pos=[],
    )
    assert out_empty == {"fallback": True} and not captured_calls
    assert any("tied_empty_pos_order" in k for k in get_dispatch_stats()["declines"])

    captured_calls.clear()
    reset_dispatch_stats()
    out_designed = tied_w(
        model, X1, r1, s1, torch.ones(1, 4), ce1, ri1,
        tied_pos=[[0, 1]], tied_beta=[1.0],
    )
    assert set(out_designed.keys()) == {"S", "probs", "decoding_order"}
    assert len(captured_calls) == 1 and captured_calls[0]["tie_groups"] is True

    # #8: Inactive PSSM tensors dispatch; enabling either flag declines pssm_unsupported.
    dummy_pssm_coef = orig_ones(1, 4)
    dummy_pssm_bias = orig_ones(1, 4, 21)
    dummy_pssm_mask = orig_ones(1, 4, 21)
    captured_calls.clear()
    reset_dispatch_stats()
    out_pssm_off = tied_w(
        model, X1, r1, s1, torch.ones(1, 4), ce1, ri1,
        pssm_coef=dummy_pssm_coef,
        pssm_bias=dummy_pssm_bias,
        pssm_log_odds_mask=dummy_pssm_mask,
        pssm_bias_flag=0,
        pssm_log_odds_flag=0,
    )
    assert set(out_pssm_off.keys()) == {"S", "probs", "decoding_order"}
    assert len(captured_calls) == 1

    for flag_kw in ({"pssm_bias_flag": 1}, {"pssm_log_odds_flag": 1}):
        captured_calls.clear()
        reset_dispatch_stats()
        out_pssm_on = tied_w(
            model, X1, r1, s1, torch.ones(1, 4), ce1, ri1,
            pssm_coef=dummy_pssm_coef,
            pssm_bias=dummy_pssm_bias,
            pssm_log_odds_mask=dummy_pssm_mask,
            **flag_kw,
        )
        assert out_pssm_on == {"fallback": True} and not captured_calls
        assert any("pssm_unsupported" in k for k in get_dispatch_stats()["declines"])

    # #11: Kuhlman protein_mpnn.protein_mpnn_utils trigger registration + patch/unpatch lifecycle.
    kuhlman_mod_name = "protein_mpnn.protein_mpnn_utils"
    assert afm_hook._STATIC_TRIGGER_NAMES[kuhlman_mod_name] == ("mpnn",)
    assert tuple(n for n, _ in ordered_trigger_map()[kuhlman_mod_name]) == ("mpnn",)
    assert kuhlman_mod_name in afm_plugins._LazyMpnnPlugin.trigger_modules
    assert kuhlman_mod_name in mpnn_plugin.PLUGIN.trigger_modules

    class _KuhlmanProteinMPNN(nn.Module):
        def sample(self, *args, **kwargs):
            del args, kwargs
            return {"orig": "sample"}

        def tied_sample(self, *args, **kwargs):
            del args, kwargs
            return {"orig": "tied_sample"}

    orig_sample = _KuhlmanProteinMPNN.sample
    orig_tied_fn = _KuhlmanProteinMPNN.tied_sample
    _install_fake_mod(monkeypatch, kuhlman_mod_name, ProteinMPNN=_KuhlmanProteinMPNN)
    mpnn_plugin.PLUGIN.unpatch()
    try:
        res_patch = mpnn_plugin.PLUGIN.patch()
        assert res_patch.active is True
        assert _KuhlmanProteinMPNN.sample is not orig_sample
        assert _KuhlmanProteinMPNN.tied_sample is not orig_tied_fn
    finally:
        res_unpatch = mpnn_plugin.PLUGIN.unpatch()
        assert res_unpatch.active is False
    assert _KuhlmanProteinMPNN.sample is orig_sample
    assert _KuhlmanProteinMPNN.tied_sample is orig_tied_fn


def test_audit_05_protenix_opendde_late_alias_unpatch(monkeypatch: pytest.MonkeyPatch) -> None:
    def _orig_px_wra(x, x_target, atom_weight, stop_gradient=True):
        del x_target, atom_weight, stop_gradient
        return x

    def _orig_od_wra(x, x_target, atom_weight, stop_gradient=True):
        del x_target, atom_weight, stop_gradient
        return x

    monkeypatch.delitem(sys.modules, "protenix.model.loss", raising=False)
    px_rmsd = _install_fake_mod(monkeypatch, "protenix.metrics.rmsd", weighted_rigid_align=_orig_px_wra)
    protenix_plugin.unpatch_protenix()
    try:
        assert protenix_plugin.patch_protenix().active is True
        assert px_rmsd.weighted_rigid_align is not _orig_px_wra
        px_loss = _install_fake_mod(
            monkeypatch, "protenix.model.loss", weighted_rigid_align=px_rmsd.weighted_rigid_align
        )
    finally:
        protenix_plugin.unpatch_protenix()
    assert px_rmsd.weighted_rigid_align is _orig_px_wra
    assert px_loss.weighted_rigid_align is _orig_px_wra

    monkeypatch.delitem(sys.modules, "opendde.runner.finetune", raising=False)
    od_rmsd = _install_fake_mod(monkeypatch, "opendde.metrics.rmsd", weighted_rigid_align=_orig_od_wra)
    opendde_plugin.unpatch_opendde()
    try:
        assert opendde_plugin.patch_opendde().active is True
        assert od_rmsd.weighted_rigid_align is not _orig_od_wra
        od_ft = _install_fake_mod(
            monkeypatch, "opendde.runner.finetune", weighted_rigid_align=od_rmsd.weighted_rigid_align
        )
    finally:
        opendde_plugin.unpatch_opendde()
    assert od_rmsd.weighted_rigid_align is _orig_od_wra
    assert od_ft.weighted_rigid_align is _orig_od_wra


def test_audit_06_af2_staged_import_incremental_rescan(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. BindCraft2: inner modules_multimer first, outer bindcraft.af.alphafold.model.model later.
    class _BCAlphaFoldIteration:
        def __call__(self, *a, **kw):
            return (a, kw)

    class _BCRunModel:
        def __init__(self, *a, **kw):
            pass

        def predict(self, *a, **kw):
            return (a, kw)

    bc_orig_predict = _BCRunModel.predict
    monkeypatch.delitem(sys.modules, "bindcraft.af.alphafold.model.model", raising=False)
    _install_fake_mod(
        monkeypatch, "bindcraft.af.alphafold.model.modules_multimer", AlphaFoldIteration=_BCAlphaFoldIteration
    )
    bc2_plugin.PLUGIN.unpatch()
    try:
        r1 = bc2_plugin.PLUGIN.patch()
        assert r1.active is True and r1.reason == "patched"
        _install_fake_mod(monkeypatch, "bindcraft.af.alphafold.model.model", RunModel=_BCRunModel)
        r2 = bc2_plugin.PLUGIN.patch()
        assert r2.active is True and r2.reason == "patched"
        assert "bindcraft.af.alphafold.model.model.RunModel.predict" in r2.patched_symbols
        assert _BCRunModel.predict is not bc_orig_predict
    finally:
        bc2_plugin.PLUGIN.unpatch()
    assert _BCRunModel.predict is bc_orig_predict

    # 2. ColabDesign + PartialCraft: inner modules_multimer first, outer (src.)custom_design.colabdesign.af.model later.
    class _CDAlphaFoldIteration:
        def __call__(self, *a, **kw):
            return (a, kw)

    for pc_mod in (
        "custom_design.colabdesign.af.model",
        "src.custom_design.colabdesign.af.model",
    ):
        class _MkCustomAfModel:
            def _get_model(self, cfg, callback=None):
                return (cfg, callback)

        cd_orig_get_model = _MkCustomAfModel._get_model
        monkeypatch.delitem(sys.modules, "custom_design.colabdesign.af.model", raising=False)
        monkeypatch.delitem(sys.modules, "src.custom_design.colabdesign.af.model", raising=False)
        _install_fake_mod(
            monkeypatch, "colabdesign.af.alphafold.model.modules_multimer", AlphaFoldIteration=_CDAlphaFoldIteration
        )
        cd_plugin.PLUGIN.unpatch()
        try:
            r1 = cd_plugin.PLUGIN.patch()
            assert r1.active is True and r1.reason == "patched"
            _install_fake_mod(monkeypatch, pc_mod, mk_custom_af_model=_MkCustomAfModel)
            r2 = cd_plugin.PLUGIN.patch()
            assert r2.active is True and r2.reason == "patched"
            assert f"{pc_mod}.mk_custom_af_model._get_model" in r2.patched_symbols
            assert _MkCustomAfModel._get_model is not cd_orig_get_model
        finally:
            cd_plugin.PLUGIN.unpatch()
        assert _MkCustomAfModel._get_model is cd_orig_get_model

    # 3. mBER: inner modules_multimer first, outer mber.models.alphafold.model.model later.
    class _MberAlphaFoldIteration:
        def __call__(self, *a, **kw):
            return (a, kw)

    class _MberRunModel:
        def __init__(self, *a, **kw):
            pass

        def predict(self, *a, **kw):
            return (a, kw)

    mber_orig_predict = _MberRunModel.predict
    monkeypatch.delitem(sys.modules, "mber.models.alphafold.model.model", raising=False)
    monkeypatch.setattr(af2_plugin, "is_module_available", lambda name: name == "mber")
    monkeypatch.setattr(cf_plugin.PLUGIN, "_active", False)
    _install_fake_mod(
        monkeypatch, "mber.models.alphafold.model.modules_multimer", AlphaFoldIteration=_MberAlphaFoldIteration
    )
    af2_plugin.PLUGIN.unpatch()
    try:
        r1 = af2_plugin.PLUGIN.patch()
        assert r1.active is True and r1.reason == "patched"
        _install_fake_mod(monkeypatch, "mber.models.alphafold.model.model", RunModel=_MberRunModel)
        r2 = af2_plugin.PLUGIN.patch()
        assert r2.active is True and r2.reason == "patched"
        assert "mber.models.alphafold.model.model.RunModel.predict" in r2.patched_symbols
        assert _MberRunModel.predict is not mber_orig_predict
    finally:
        af2_plugin.PLUGIN.unpatch()
    assert _MberRunModel.predict is mber_orig_predict


def test_audit_07_openfold3_pinned_diffusion_transformer_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OF3LayerNorm(nn.Module):
        def __init__(self, c_in: int, create_scale: bool = True, create_offset: bool = True, eps: float = 1e-5) -> None:
            super().__init__()
            self.normalized_shape = (c_in,)
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(c_in)) if create_scale else None
            self.bias = nn.Parameter(torch.zeros(c_in)) if create_offset else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

    class _OF3AdaLN(nn.Module):
        def __init__(self, c_a: int, c_s: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.layer_norm_a = _OF3LayerNorm(c_a, create_scale=False, create_offset=False, eps=eps)
            self.layer_norm_s = _OF3LayerNorm(c_s, create_scale=True, create_offset=False, eps=eps)
            self.sigmoid = nn.Sigmoid()
            self.linear_g = nn.Linear(c_s, c_a, bias=True)
            self.linear_s = nn.Linear(c_s, c_a, bias=False)

        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            a = self.layer_norm_a(a)
            s = self.layer_norm_s(s)
            return self.sigmoid(self.linear_g(s)) * a + self.linear_s(s)

    class _OF3SwiGLU(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.linear_a = nn.Linear(c_in, c_out, bias=False)
            self.linear_b = nn.Linear(c_in, c_out, bias=False)
            self.swish = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.swish(self.linear_a(x)) * self.linear_b(x)

    class _OF3Attention(nn.Module):
        def __init__(self, c_q: int, c_hidden: int, no_heads: int) -> None:
            super().__init__()
            self.no_heads = no_heads
            self.c_hidden = c_hidden
            self.linear_q = nn.Linear(c_q, c_hidden * no_heads, bias=True)
            self.linear_k = nn.Linear(c_q, c_hidden * no_heads, bias=False)
            self.linear_v = nn.Linear(c_q, c_hidden * no_heads, bias=False)
            self.linear_g = nn.Linear(c_q, c_hidden * no_heads, bias=False)
            self.linear_o = nn.Linear(c_hidden * no_heads, c_q, bias=False)
            self.sigmoid = nn.Sigmoid()

        def forward(self, q_x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            bsz, n_res, _ = q_x.shape
            h, d = self.no_heads, self.c_hidden
            q = self.linear_q(q_x).view(bsz, n_res, h, d).transpose(1, 2) / math.sqrt(d)
            k = self.linear_k(q_x).view(bsz, n_res, h, d).transpose(1, 2)
            v = self.linear_v(q_x).view(bsz, n_res, h, d).transpose(1, 2)
            attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) + bias, dim=-1)
            o = torch.matmul(attn, v).transpose(1, 2)
            o = o * self.sigmoid(self.linear_g(q_x).view(bsz, n_res, h, d))
            return self.linear_o(o.reshape(bsz, n_res, h * d))

    class _OF3DiffusionAttentionPairBias(nn.Module):
        def __init__(self, c_a: int, c_s: int, c_z: int, c_hidden: int, no_heads: int) -> None:
            super().__init__()
            self.layer_norm_a = _OF3AdaLN(c_a, c_s)
            self.linear_ada_out = nn.Linear(c_s, c_a, bias=True)
            self.linear_z = nn.Linear(c_z, no_heads, bias=False)
            self.mha = _OF3Attention(c_a, c_hidden, no_heads)
            self.sigmoid = nn.Sigmoid()

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
            a_n = self.layer_norm_a(a, s)
            bias = self.linear_z(z).permute(0, 3, 1, 2)
            if mask is not None:
                bias = bias + (1e9 * (mask - 1.0))[:, None, None, :]
            return self.sigmoid(self.linear_ada_out(s)) * self.mha(a_n, bias)

    class _OF3ConditionedTransitionBlock(nn.Module):
        def __init__(self, c_a: int, c_s: int, n: int = 2) -> None:
            super().__init__()
            self.layer_norm = _OF3AdaLN(c_a, c_s)
            self.swiglu = _OF3SwiGLU(c_a, n * c_a)
            self.sigmoid = nn.Sigmoid()
            self.linear_g = nn.Linear(c_s, c_a, bias=True)
            self.linear_out = nn.Linear(n * c_a, c_a, bias=False)

        def forward(self, a: torch.Tensor, s: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
            h = self.swiglu(self.layer_norm(a, s))
            out = self.sigmoid(self.linear_g(s)) * self.linear_out(h)
            return out if mask is None else out * mask.unsqueeze(-1)

    class _OF3DiffusionTransformerBlock(nn.Module):
        def __init__(self, c_a: int, c_s: int, c_z: int, c_hidden: int, no_heads: int, n: int = 2) -> None:
            super().__init__()
            self.use_cross_attention = False
            self.attention_pair_bias = _OF3DiffusionAttentionPairBias(c_a, c_s, c_z, c_hidden, no_heads)
            self.conditioned_transition = _OF3ConditionedTransitionBlock(c_a, c_s, n=n)

        def forward(
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None = None,
            _mask_trans: bool = True,
        ) -> torch.Tensor:
            a = a + self.attention_pair_bias(a, s, z, mask=mask)
            a = a + self.conditioned_transition(a, s, mask=mask if _mask_trans else None)
            return a

    class _OF3PinnedDiffusionTransformer(nn.Module):
        __module__ = "openfold3.core.model.layers.diffusion_transformer"

        def __init__(self) -> None:
            super().__init__()
            self.layer_norm_z = _OF3LayerNorm(16, create_scale=True, create_offset=False)
            self.blocks = nn.ModuleList([_OF3DiffusionTransformerBlock(16, 16, 16, 8, 2, n=2)])

        def forward(
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None = None,
            _mask_trans: bool = True,
            pair_bias_cache: Any = None,
        ) -> torch.Tensor:
            if pair_bias_cache is not None:
                return a + 77.0
            z_n = self.layer_norm_z(z)
            for blk in self.blocks:
                a = blk(a, s, z_n, mask=mask, _mask_trans=_mask_trans)
            return a

    _OF3PinnedDiffusionTransformer.__name__ = "DiffusionTransformer"
    dt_probe = _freeze(_OF3PinnedDiffusionTransformer(), seed=31)
    spec = boltz2_plugin.detect_diffusion_transformer_module(dt_probe, attn_mask_bias=-1e9)
    assert spec is not None and spec.n_blocks == 1 and spec.has_stacked_ln_z is True

    _install_fake_mod(
        monkeypatch,
        "openfold3.core.model.layers.diffusion_transformer",
        DiffusionTransformer=_OF3PinnedDiffusionTransformer,
    )
    calls = {"n": 0}
    orig_op = torch.ops.ariax_formers.diff_transformer_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda *a: (calls.__setitem__("n", calls["n"] + 1), orig_op(*a))[1],
    )
    orig_fwd = _OF3PinnedDiffusionTransformer.forward
    of3_plugin.unpatch_openfold3()
    assert of3_plugin.patch_openfold3().active is True
    try:
        dt = _freeze(_OF3PinnedDiffusionTransformer(), seed=31)
        g = torch.Generator().manual_seed(37)
        a = torch.randn(1, 4, 16, generator=g)
        s = torch.randn(1, 4, 16, generator=g)
        z = torch.randn(1, 4, 4, 16, generator=g)

        ref_none = orig_fwd(dt, a, s, z, mask=None, _mask_trans=True)
        reset_dispatch_stats()
        out_none = dt(a, s, z, mask=None, _mask_trans=True)
        assert calls["n"] == 1
        assert torch.allclose(out_none, ref_none, atol=1e-5, rtol=1e-5)

        m_all = torch.ones(1, 4)
        ref_all = orig_fwd(dt, a, s, z, mask=m_all, _mask_trans=True)
        out_all = dt(a, s, z, mask=m_all, _mask_trans=True)
        assert calls["n"] == 2
        assert torch.allclose(out_all, ref_all, atol=1e-5, rtol=1e-5)

        m_pad = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        ref_pad = orig_fwd(dt, a, s, z, mask=m_pad, _mask_trans=True)
        reset_dispatch_stats()
        out_pad = dt(a, s, z, mask=m_pad, _mask_trans=True)
        assert calls["n"] == 2
        assert torch.equal(out_pad, ref_pad)
        assert any("masked_transition_unsupported" in k for k in get_dispatch_stats()["declines"])

        ref_mt = orig_fwd(dt, a, s, z, mask=m_all, _mask_trans=False)
        reset_dispatch_stats()
        out_mt = dt(a, s, z, mask=m_all, _mask_trans=False)
        assert calls["n"] == 2
        assert torch.equal(out_mt, ref_mt)
        assert any("non_default_param:_mask_trans" in k for k in get_dispatch_stats()["declines"])

        reset_dispatch_stats()
        out_pbc = dt(a, s, z, mask=None, _mask_trans=True, pair_bias_cache=[torch.zeros(1, 2, 4, 4)])
        assert calls["n"] == 2
        assert torch.allclose(out_pbc, a + 77.0)
        assert any("non_default_param:pair_bias_cache" in k for k in get_dispatch_stats()["declines"])
        of3_plugin.unpatch_module(dt)
    finally:
        of3_plugin.unpatch_openfold3()


def test_audit_09_10_13_14_harvester_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    harvester = _load_harvester()

    # #9: harvest_from_env() handles entity_kind="function" without missing_class.
    def _synth_wra(x, x_target, atom_weight, stop_gradient=True):
        del x_target, atom_weight, stop_gradient
        return x

    _install_fake_mod(monkeypatch, "synth_fn_mod", weighted_rigid_align=_synth_wra)
    fam_name = "_test_synth_fn_family"
    synth_spec = harvester.FamilySpec(
        family=fam_name,
        package="synth_fn_mod",
        upstream_repo="example/synth",
        default_version="1.0",
        trigger_modules=("synth_fn_mod",),
        targets=(
            harvester.TargetClassSpec(
                module_path="synth_fn_mod",
                rel_file="synth_fn_mod.py",
                class_name="weighted_rigid_align",
                plugin="demo",
                contract_key="demo.weighted_rigid_align",
                expected_op="weighted_rigid_align",
                entity_kind="function",
            ),
        ),
    )
    monkeypatch.setitem(harvester.FAMILY_SPECS, fam_name, synth_spec)
    env_snap = harvester.harvest_from_env(fam_name)
    assert env_snap is not None
    assert env_snap.get("missing_classes", []) == []
    assert len(env_snap["classes"]) == 1
    assert env_snap["classes"][0]["attributes"]["entity_kind"] == "function"
    fn_params = [p["name"] for p in env_snap["classes"][0]["forward_signature"]["parameters"]]
    assert fn_params == ["x", "x_target", "atom_weight", "stop_gradient"]

    # #10: Joint collision keying on foundry_rfd4_proteina emits error removed_param, NOT not_collected.
    foundry_exp = json.loads((SNAPSHOT_DIR / "foundry_rfd4_proteina.json").read_text(encoding="utf-8"))
    target_cls = next(
        c for c in foundry_exp["classes"]
        if any(p["is_required"] for p in c["forward_signature"]["parameters"])
    )
    removed_cls = copy.deepcopy(target_cls)
    req_idx = next(i for i, p in enumerate(removed_cls["forward_signature"]["parameters"]) if p["is_required"])
    removed_name = removed_cls["forward_signature"]["parameters"].pop(req_idx)["name"]
    foundry_act = copy.deepcopy(foundry_exp)
    foundry_act["classes"] = [removed_cls]
    foundry_drifts = harvester.diff_snapshots(foundry_exp, foundry_act)
    assert any(
        d["severity"] == "error" and d["kind"] == "removed_param" and d.get("param") == removed_name
        for d in foundry_drifts
    ), foundry_drifts
    target_base = f"{target_cls['module_path']}.{target_cls['class_name']}"
    assert not any(
        d["kind"] == "not_collected" and d["class"].endswith(target_base)
        for d in foundry_drifts
    )

    # #13: param_kind_changed severity (breaking POSITIONAL_OR_KEYWORD -> KEYWORD_ONLY is error).
    def _mk_snap(kind: str) -> dict[str, Any]:
        return {
            "classes": [
                {
                    "module_path": "demo.mod",
                    "class_name": "Foo",
                    "forward_signature": {
                        "parameters": [
                            {
                                "name": "bias_by_res",
                                "kind": kind,
                                "is_required": False,
                                "has_default": True,
                                "default": "None",
                                "annotation": None,
                            }
                        ]
                    },
                }
            ]
        }

    err_drifts = harvester.diff_snapshots(_mk_snap("POSITIONAL_OR_KEYWORD"), _mk_snap("KEYWORD_ONLY"))
    assert any(
        d["kind"] == "param_kind_changed" and d["severity"] == "error" and d["param"] == "bias_by_res"
        for d in err_drifts
    )
    warn_drifts = harvester.diff_snapshots(_mk_snap("KEYWORD_ONLY"), _mk_snap("POSITIONAL_OR_KEYWORD"))
    assert any(
        d["kind"] == "param_kind_changed" and d["severity"] == "warning" and d["param"] == "bias_by_res"
        for d in warn_drifts
    )

    # #14: Leak hygiene strips leading '/' and catches Windows absolute paths before JSON escaping.
    sanitized = harvester._sanitize_rel_path("/tmp/checkout/protein_mpnn_utils.py")
    assert not sanitized.startswith("/")
    assert sanitized == "tmp/checkout/protein_mpnn_utils.py"
    with pytest.raises(ValueError):
        harvester.assert_no_local_paths({"x": r"C:\Users\alice\repo\a.py"})


def test_audit_12_no_silent_declines_kabsch_and_esmfold2_trunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _px_wra(x, x_target, atom_weight, stop_gradient=True):
        del x_target, atom_weight, stop_gradient
        return x

    def _b2_wra(pred_coords, true_coords, weights, mask=None):
        del true_coords, weights, mask
        return pred_coords

    def _odd_sig(x, y):
        del y
        return x

    px_w = boltz2_plugin._wrap_weighted_rigid_align(_px_wra, "protenix")
    b2_w = boltz2_plugin._wrap_weighted_rigid_align(_b2_wra, "boltz2")
    odd_w = boltz2_plugin._wrap_weighted_rigid_align(_odd_sig, "protenix")

    p = torch.randn(1, 3, 3)
    t = torch.randn(1, 3, 3)
    w = torch.ones(1, 3)

    kabsch_cases = [
        ("unsupported_signature", lambda: odd_w(p, t)),
        ("non_tensor_inputs", lambda: px_w(1, 2, 3)),
        ("non_tensor_mask", lambda: b2_w(p, t, w, mask="bad")),
        ("unsupported_dtype", lambda: px_w(p.double(), t.double(), w.double())),
        ("autograd_active", lambda: px_w(p.clone().requires_grad_(True), t, w, False)),
        ("mask_shape_mismatch", lambda: b2_w(p, t, w, mask=torch.ones(1, 9))),
    ]
    for expected_reason, fn in kabsch_cases:
        reset_dispatch_stats()
        fn()
        decl = get_dispatch_stats()["declines"]
        assert decl and all(k.split(":", 2)[-1].strip() != "" for k in decl)
        assert any(expected_reason in k for k in decl), (expected_reason, decl)

    monkeypatch.setattr(boltz2_plugin, "native_trunk_enabled", lambda: False)
    reset_dispatch_stats()
    px_w(p, t, w)
    assert "protenix:kabsch_align_fwd:disabled_by_env" in get_dispatch_stats()["declines"]
    monkeypatch.undo()

    # ESMFold2 trunk eligibility exits record non-empty decline reasons.
    class _FakeTrunk(nn.Module):
        def forward(self, z, pair_mask=None, no_recycles=0):
            del pair_mask, no_recycles
            return z

    trunk = _FakeTrunk().eval()
    z_ok = torch.zeros(1, 4, 4, 16)
    fake_spec = types.SimpleNamespace(
        n_blocks=1, c_z=16, c_z_mid=16, trans_factor=2, eps_norm=1e-5, norm_has_offset=True
    )

    def _call_trunk(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        handled, out = ef2_plugin._dispatch_esmfold2_trunk_call(
            trunk,
            fake_spec,  # type: ignore[arg-type]
            args,
            kwargs,
            bind_fn=type(trunk).forward,
            wants_self=True,
            fallback=lambda: "fb",
            active_cache=None,
            slab_op_flags=0,
        )
        assert handled is False and out == "fb"

    reset_dispatch_stats()
    _call_trunk(("not_a_tensor",), {})
    assert "esmfold2:trunk:non_tensor_z" in get_dispatch_stats()["declines"]

    reset_dispatch_stats()
    _call_trunk((z_ok,), {"pair_mask": "not_a_mask"})
    assert "esmfold2:trunk:non_tensor_pair_mask" in get_dispatch_stats()["declines"]

    reset_dispatch_stats()
    _call_trunk((z_ok,), {"no_recycles": -1})
    assert "esmfold2:trunk:unsupported_recycles" in get_dispatch_stats()["declines"]

    reset_dispatch_stats()
    _call_trunk((z_ok,), {"pair_mask": torch.ones(1, 9, 9)})
    assert "esmfold2:trunk:unsupported_batch_or_mask_shape" in get_dispatch_stats()["declines"]

    reset_dispatch_stats()
    _call_trunk((z_ok,), {"pair_mask": torch.ones(1, 4, 4, requires_grad=True)})
    assert "esmfold2:trunk:pair_mask_requires_grad" in get_dispatch_stats()["declines"]

    monkeypatch.setattr(ef2_plugin, "_can_accelerate_module", lambda *_a, **_kw: (False, "custom_ineligible"))
    reset_dispatch_stats()
    _call_trunk((z_ok,), {})
    assert "esmfold2:trunk:custom_ineligible" in get_dispatch_stats()["declines"]

    monkeypatch.setattr(ef2_plugin, "_can_accelerate_module", lambda *_a, **_kw: (True, "ok"))
    monkeypatch.setattr(ef2_plugin, "_is_pair_mask_supported_for_native", lambda _cls: False)
    reset_dispatch_stats()
    _call_trunk((z_ok,), {})
    assert any(k.startswith("esmfold2:trunk:unsupported_pair_mask:") for k in get_dispatch_stats()["declines"])
