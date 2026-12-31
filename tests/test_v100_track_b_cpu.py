# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for Track B (v1.0.0 plugins, contract/doctor/env/cache, CLI, hooks, packaging)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import types
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.core import env as afm_env
from ariax_formers.core import slab_disk_cache as sdc
from ariax_formers.plugins import boltz2 as b2_plugin
from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import ipa_models as ipa_plugin
from ariax_formers.plugins import mpnn as mpnn_plugin
from ariax_formers.plugins import opendde as opendde_plugin
from ariax_formers.plugins import sparse_models as sparse_plugin
from ariax_formers.torch import diffusion_graph as dg

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Version bump, pyproject extras, release workflow
# ---------------------------------------------------------------------------


def test_v100_version_extras_and_release_workflow() -> None:
    assert afm.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", afm.__version__)
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject["project"]
    assert proj["version"] == afm.__version__

    extras = proj["optional-dependencies"]
    assert extras["tpu"] == ["jax[tpu]>=0.8.0; sys_platform == 'linux'"]
    assert all("python_version" not in dep for dep in extras["tpu"])
    assert extras["jax-cuda13"] == [
        "jax[cuda13]>=0.5.0; sys_platform == 'linux'",
        "dm-haiku>=0.0.12; sys_platform == 'linux'",
    ]

    wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "python-version: \"3.10\"" in wf
    assert "python-version: \"3.12\"" in wf
    for job in ("build-and-verify:", "github-release:", "pypi-publish:"):
        assert job in wf
    assert wf.count("needs: build-and-verify") == 2

    banner = afm_backends.format_startup_banner("cuda", "sm_120a")
    assert f"ariax-formers {afm.__version__}" in banner


# ---------------------------------------------------------------------------
# 2. AFM_VERIFY=1 sanitization & fail-safe ref_error guard
# ---------------------------------------------------------------------------


def test_sanitize_verify_kwargs_and_ref_error_guard(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw = {
        "use_kernels": True,
        "use_cuequiv_mul": True,
        "triangle_attention": "cuequivariance",
        "triangle_multiplicative": "triton",
        "chunk_size": 16,
    }
    clean = afm_contract.sanitize_verify_kwargs(raw)
    assert clean == {
        "use_kernels": False,
        "use_cuequiv_mul": False,
        "triangle_attention": "torch",
        "triangle_multiplicative": "torch",
        "chunk_size": 16,
    }
    assert "use_trifast" not in clean  # never injects absent keys
    assert raw["use_kernels"] is True  # does not mutate caller dict

    afm_contract.reset_verify_cache()
    monkeypatch.setenv("AFM_VERIFY", "1")
    mod = nn.Identity()
    cand = torch.zeros(2, 3)
    calls = {"n": 0}

    def _broken_ref() -> torch.Tensor:
        calls["n"] += 1
        raise ModuleNotFoundError("No module named 'cuequivariance_torch'")

    with caplog.at_level(logging.WARNING, logger="ariax_formers.core.contract"):
        out1 = afm_contract.maybe_verify_output("boltz2", "pairformer_fwd", mod, _broken_ref, cand)
        out2 = afm_contract.maybe_verify_output("boltz2", "pairformer_fwd", mod, _broken_ref, cand)

    assert out1 is cand and out2 is cand
    assert calls["n"] == 1  # cached ref_error skips repeated broken ref calls
    assert afm_contract.is_verify_declined("boltz2", "pairformer_fwd", mod) is False
    assert any("ref" in rec.message.lower() for rec in caplog.records)
    afm_contract.reset_verify_cache()


# ---------------------------------------------------------------------------
# 3. Boltz-2.2.1 & OpenDDE mixed feats overlay + workspace cleanup
# ---------------------------------------------------------------------------


class _OpaqueRecord:
    def __init__(self, tag: str) -> None:
        self.tag = tag


def test_boltz2_and_opendde_mixed_feats_overlay_and_ws_cleanup() -> None:
    def _precond_fn(noised_atom_coords, sigma, feats, network_condition_kwargs=None, training=False):
        del training
        return noised_atom_coords + sigma + feats["t"].sum() + (
            network_condition_kwargs["feats"]["nt"].sum() if network_condition_kwargs else 0
        )

    mod = nn.Module()
    coords = torch.randn(1, 4, 3)
    sigma = torch.tensor([1.0])
    feats = {
        "t": torch.ones(1, 4),
        "record": _OpaqueRecord("r1"),
        "arr": np.zeros((2,), dtype=np.float32),
        "scale": 1.5,
    }
    nc = {
        "s_trunk": torch.ones(1, 4),
        "feats": {"nt": torch.ones(1, 2), "mol": object()},
        "flag": True,
    }

    opaque_map: dict[str, frozenset[Any]] = {}
    part = b2_plugin._partition_preconditioned_inputs(
        _precond_fn, mod, (), {"noised_atom_coords": coords, "sigma": sigma, "feats": feats, "network_condition_kwargs": nc}, torch, opaque_out=opaque_map
    )
    assert part is not None
    dyn_args, dyn_kw, semi_kw, static_kw, pos_order, has_nc = part
    assert "feats" in opaque_map and "nc:feats" in opaque_map
    _, _, _, ok_semi = dg._inspect_tree(semi_kw, is_static=False, rollout_gen=0, semi_static=True)
    _, _, _, ok_static = dg._inspect_tree(static_kw, is_static=True, rollout_gen=0)
    assert ok_semi is True and ok_static is True

    # Unread opaque key succeeds with overlay; read opaque key trips _OpaqueMetadataRead.
    read_log: list[Any] = []
    all_kw = {**dyn_kw, **semi_kw, **static_kw}
    call_args, call_kw = b2_plugin._build_precond_call(
        dyn_args, all_kw, pos_order, has_nc, opaque_map=opaque_map, read_log=read_log
    )
    out = _precond_fn(*call_args, **call_kw)
    assert torch.isfinite(out).all() and read_log == []
    with pytest.raises(b2_plugin._OpaqueMetadataRead):
        _ = call_kw["feats"]["record"]
    assert read_log == ["record"]

    # AtomDiffusion forward partition handles opaque feats too.
    ad_op: dict[str, frozenset[Any]] = {}
    _a, ad_dyn, ad_static = b2_plugin._partition_atom_diffusion_inputs(
        (), {"x_noisy": coords, "feats": feats}, opaque_out=ad_op
    )
    assert "feats" in ad_op
    _, _, _, ad_ok = dg._inspect_tree(ad_static, is_static=True, rollout_gen=0)
    assert ad_ok is True

    # OpenDDE input_feature_dict partition handles opaque leaves cleanly.
    def _opendde_fn(x_noisy, input_feature_dict):
        return x_noisy + input_feature_dict["t"].sum()

    od_op: dict[str, frozenset[Any]] = {}
    od_part = opendde_plugin._partition_opendde_call(
        _opendde_fn, mod, (coords,), {"input_feature_dict": feats}, torch, opaque_out=od_op
    )
    assert od_part is not None and "input_feature_dict" in od_op
    _oda, _odd, ods, odst, od_pos = od_part
    _, _, _, od_ok_s = dg._inspect_tree(ods, is_static=False, rollout_gen=0, semi_static=True)
    _, _, _, od_ok_st = dg._inspect_tree(odst, is_static=True, rollout_gen=0)
    assert od_ok_s is True and od_ok_st is True
    od_log: list[Any] = []
    _ca, od_ck = opendde_plugin._build_opendde_call(
        _oda, {**_odd, **ods, **odst}, od_pos, opaque_map=od_op, read_log=od_log
    )
    with pytest.raises(b2_plugin._OpaqueMetadataRead):
        _ = od_ck["input_feature_dict"].get("arr")
    assert od_log == ["arr"]

    # Workspace cleanup API clears both caches safely.
    with b2_plugin._WS_LOCK:
        b2_plugin._WS_CACHE[(0, 123)] = torch.zeros(4, dtype=torch.uint8)
    with bg_plugin._NON_INF_WS_LOCK:
        bg_plugin._NON_INF_WS_CACHE[(0, 456)] = torch.zeros(4, dtype=torch.uint8)
    assert b2_plugin.clear_boltz2_workspaces() >= 1
    assert bg_plugin.clear_boltzgen_workspaces() >= 1
    assert len(b2_plugin._WS_CACHE) == 0
    assert len(bg_plugin._NON_INF_WS_CACHE) == 0


def test_read_tracking_overlay_traps_enumeration_and_eager_fallback() -> None:
    import copy

    def _make_overlay(opaque_keys: frozenset[Any] = frozenset({"record"})):
        log: list[Any] = []
        ov = b2_plugin._ReadTrackingOverlay({"t": torch.ones(2), "u": 7}, opaque_keys, log)
        return ov, log

    # Direct tensor lookups, containment, and truthiness work with zero trap overhead.
    ov0, log0 = _make_overlay()
    assert torch.equal(ov0["t"], torch.ones(2))
    assert torch.equal(ov0.get("t"), torch.ones(2))
    assert ov0.get("missing", 42) == 42
    assert "record" in ov0
    assert "t" in ov0
    assert "missing" not in ov0
    assert bool(ov0) is True
    assert log0 == []

    # Every enumeration/materialization/comparison/mutation path traps with "<enumerate>".
    ops: list[tuple[str, Any]] = [
        ("dict(ov)", lambda o: dict(o)),
        ("{**ov}", lambda o: {**o}),
        ("len(ov)", lambda o: len(o)),
        ("list(ov)", lambda o: list(o)),
        ("reversed(ov)", lambda o: list(reversed(o))),
        ("keys()", lambda o: o.keys()),
        ("values()", lambda o: o.values()),
        ("items()", lambda o: o.items()),
        ("copy()", lambda o: o.copy()),
        ("copy.copy(ov)", lambda o: copy.copy(o)),
        ("copy.deepcopy(ov)", lambda o: copy.deepcopy(o)),
        ("ov == {}", lambda o: o == {}),
        ("{} == ov", lambda o: {} == o),
        ("ov != {}", lambda o: o != {}),
        ("{} != ov", lambda o: {} != o),
        ("pop(non_opaque)", lambda o: o.pop("t")),
        ("popitem()", lambda o: o.popitem()),
        ("setdefault(non_opaque)", lambda o: o.setdefault("x", 1)),
        ("update()", lambda o: o.update({"x": 1})),
        ("clear()", lambda o: o.clear()),
        ("ov | {}", lambda o: o | {}),
        ("{} | ov", lambda o: {} | o),
        ("ov |= {}", lambda o: _ior(o, {})),
    ]

    def _ior(lhs: Any, rhs: Any) -> Any:
        lhs |= rhs
        return lhs

    for label, fn in ops:
        ov, log = _make_overlay()
        with pytest.raises(b2_plugin._OpaqueMetadataRead):
            fn(ov)
        assert log == ["<enumerate>"], f"expected <enumerate> for {label}, got {log}"

    # Direct opaque key access via pop/setdefault logs the specific key.
    for fn in (lambda o: o.pop("record"), lambda o: o.setdefault("record", None)):
        ov, log = _make_overlay()
        with pytest.raises(b2_plugin._OpaqueMetadataRead):
            fn(ov)
        assert log == ["record"]

    # Empty opaque set preserves ordinary dict behavior.
    ov_empty, log_empty = _make_overlay(frozenset())
    assert len(ov_empty) == 2
    assert set(dict(ov_empty).keys()) == {"t", "u"}
    assert set(ov_empty.items()) == {("t", ov_empty["t"]), ("u", 7)}
    assert ov_empty.copy()["u"] == 7
    assert log_empty == []

    # End-to-end eager fallback through patch_atom_diffusion_module with full original feats.
    for label, access in (
        ("dict", lambda f: dict(f).get("record")),
        ("len", lambda f: f["record"] if len(f) >= 2 else None),
        ("items", lambda f: dict(f.items())["record"]),
        ("copy", lambda f: f.copy()["record"]),
    ):
        seen_records: list[Any] = []
        captures: list[Any] = []

        class _DiffEnum(nn.Module):
            def preconditioned_network_forward(
                self, noised_atom_coords: torch.Tensor, sigma: float, feats: dict[str, Any]
            ) -> torch.Tensor:
                rec = access(feats)
                seen_records.append(rec)
                return noised_atom_coords + sigma + feats["t"].sum()

        class _Handle:
            def __init__(self, out: torch.Tensor) -> None:
                self.out = out

            def replay(self) -> None:
                pass

        def _cap_backend(fn: Any, dyn_bufs: tuple[Any, ...], merged_kw: dict[str, Any], _warmup: int):
            out = fn(*dyn_bufs, **merged_kw)
            h = _Handle(out)
            captures.append(h)
            return h, out

        mod = _DiffEnum().eval()
        b2_plugin.patch_atom_diffusion_module(mod, capture_backend=_cap_backend)
        try:
            rec_obj = _OpaqueRecord(f"orig-{label}")
            feats_in = {"t": torch.ones(1, 2), "record": rec_obj}
            with torch.no_grad():
                out = mod.preconditioned_network_forward(torch.zeros(1, 2, 3), 2.0, feats=feats_in)
            assert seen_records == [rec_obj], f"{label}: expected full original record on fallback"
            assert captures == [], f"{label}: must not commit broken graph capture"
            assert torch.allclose(out, torch.full((1, 2, 3), 4.0))
        finally:
            b2_plugin.unpatch_module(mod)


def test_boltz2_and_boltzgen_workspaces_no_fifo_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.torch import graphs as afm_graphs

    assert not hasattr(b2_plugin, "_MAX_WS_CACHE_ENTRIES")
    assert not hasattr(bg_plugin, "_MAX_NON_INF_WS_CACHE")

    cuda_dev = torch.device("cuda", 0)
    stream_box = {"id": 1}

    def _fake_alloc(dev: Any, nbytes: int = 0) -> Any:
        sid = stream_box["id"]
        return types.SimpleNamespace(
            device=dev,
            numel=lambda: max(64, int(nbytes)),
            is_inference=lambda: True,
            sid=sid,
            detach=lambda: types.SimpleNamespace(
                clone=lambda: types.SimpleNamespace(device=dev, numel=lambda: max(64, int(nbytes)), sid=sid)
            ),
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _idx=0: types.SimpleNamespace(cuda_stream=stream_box["id"]))
    monkeypatch.setattr(afm_graphs, "allocate_cublas_workspace", _fake_alloc)

    b2_plugin.clear_boltz2_workspaces()
    bg_plugin.clear_boltzgen_workspaces()
    try:
        n_streams = 40
        b2_ws = []
        bg_ws = []
        for sid in range(1, n_streams + 1):
            stream_box["id"] = sid
            b2_ws.append(b2_plugin._get_workspace(cuda_dev))
            bg_ws.append(bg_plugin._get_non_inference_workspace(cuda_dev))

        assert len(b2_plugin._WS_CACHE) == n_streams
        assert len(bg_plugin._NON_INF_WS_CACHE) == n_streams
        # Earliest stream workspace pointer is still retained (no FIFO eviction at 32).
        stream_box["id"] = 1
        assert b2_plugin._get_workspace(cuda_dev) is b2_ws[0]
        assert bg_plugin._get_non_inference_workspace(cuda_dev) is bg_ws[0]
    finally:
        assert b2_plugin.clear_boltz2_workspaces() == n_streams
        assert bg_plugin.clear_boltzgen_workspaces() == n_streams
        assert len(b2_plugin._WS_CACHE) == 0
        assert len(bg_plugin._NON_INF_WS_CACHE) == 0


# ---------------------------------------------------------------------------
# 4. transformers 5.x EsmModel, use_cache=True, staged residency, hf_esmfold
# ---------------------------------------------------------------------------


def test_esmc_use_cache_and_transformers5_inputs_embeds_and_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _dummy_enc(*args, **kwargs):
        del args, kwargs

    assert esmc_plugin._ESM2_HF_CONTRACT.bind(_dummy_enc, None, (), {"hidden_states": None, "use_cache": True}) is not None
    assert esmc_plugin._ESM2_HF_MODEL_CONTRACT.bind(_dummy_enc, None, (), {"input_ids": None, "use_cache": True}) is not None
    assert esmc_plugin._HF_ESMC_MODEL_CONTRACT.bind(_dummy_enc, None, (), {"input_ids": None, "use_cache": True}) is not None

    fake_tf = types.ModuleType("transformers")
    fake_tf.__version__ = "5.27.1"
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    assert esmc_plugin._hf_esm2_skips_embeddings_on_inputs_embeds(lambda self, inputs_embeds=None: inputs_embeds) is True

    # transformers 4.x branch exercises types.MethodType and inspect.getsource (no NameError).
    fake_tf4 = types.ModuleType("transformers")
    fake_tf4.__version__ = "4.49.0"
    monkeypatch.setitem(sys.modules, "transformers", fake_tf4)

    class _DummyEsm4:
        def skips(self, inputs_embeds=None):
            if inputs_embeds is None:
                return None
            return inputs_embeds

        def always_embed(self, inputs_embeds=None):
            return inputs_embeds

    inst4 = _DummyEsm4()
    assert esmc_plugin._hf_esm2_skips_embeddings_on_inputs_embeds(inst4.skips) is True
    assert esmc_plugin._hf_esm2_skips_embeddings_on_inputs_embeds(_DummyEsm4.skips) is True
    assert esmc_plugin._hf_esm2_skips_embeddings_on_inputs_embeds(inst4.always_embed) is False
    assert esmc_plugin._hf_esm2_skips_embeddings_on_inputs_embeds(_DummyEsm4.always_embed) is False

    reloaded: list[Any] = []
    monkeypatch.setattr(esmc_plugin, "_ensure_esmc_staged_reloaded", lambda inst: reloaded.append(inst))
    dummy_self = object()
    assert esmc_plugin._call_orig_unbound_or_attr(lambda inst, x: x + 1, dummy_self, (4,), {}) == 5
    assert reloaded == [dummy_self]


def test_hf_esmfold_transformers5_noop_kwargs_and_graph_lock() -> None:
    from ariax_formers.plugins import hf_esmfold as hfe

    assert hasattr(hfe, "_TRUNK_GRAPH_LOCKS")
    source = Path(hfe.__file__).read_text(encoding="utf-8")
    for kw in (
        '"position_embeddings": None',
        '"cache_position": None',
        '"is_causal": one_of(None, False)',
        '"num_items_in_batch": None',
        '"output_router_logits": one_of(None, False)',
        '"tie_last_hidden_states": one_of(None, True)',
    ):
        assert kw in source


# ---------------------------------------------------------------------------
# 5. Apple Silicon .pth pre-exec jax hook
# ---------------------------------------------------------------------------


def test_sitecustomize_prejax_metal_hook_on_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        afm_hook,
        "_maybe_configure_metal_before_jax",
        lambda *, strict=False, allow_auto=False: calls.append({"strict": strict, "allow_auto": allow_auto}),
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    finder = afm_hook._AriaxAutoPatchFinder(triggers={}, strict=False, explicit_targets=None)
    assert finder.find_spec("jax", None) is None
    assert calls == [{"strict": False, "allow_auto": True}]
    # Second import lookup does not repeat setup.
    assert finder.find_spec("jax", None) is None
    assert len(calls) == 1

    # Strictly CUDA-only explicit targets skip Metal pre-JAX hook.
    calls.clear()
    finder_cuda = afm_hook._AriaxAutoPatchFinder(
        triggers={}, strict=False, explicit_targets=frozenset({"boltz2"})
    )
    assert finder_cuda.find_spec("jax", None) is None
    assert calls == []


# ---------------------------------------------------------------------------
# 6. LazyOpsNamespace, _LAZY_SUBMODULES, telemetry, env, slab cache, CLI/doctor
# ---------------------------------------------------------------------------


def test_lazy_ops_namespace_and_lazy_submodules() -> None:
    expected = {"af2", "core", "jax", "metal", "plugins", "serve", "torch", "tpu"}
    assert afm._LAZY_SUBMODULES == expected

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, types; "
                "from ariax_formers.tpu.tpu_ops import compute_per_lane_tpu_hbm_gib; "
                "from ariax_formers.metal.metal_ops import metal_requested; "
                "assert isinstance(sys.modules['ariax_formers.tpu.tpu_ops'], types.ModuleType); "
                "assert isinstance(sys.modules['ariax_formers.metal.metal_ops'], types.ModuleType); "
                "bad = [m for m in ('torch', 'jax', 'jaxlib', 'numpy') if m in sys.modules]; "
                "assert not bad, f'eager heavy imports: {bad}'; "
                "print('LAZY_NS_OK')"
            ),
        ],
        env={**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT / "python")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "LAZY_NS_OK"


def test_mpnn_shared_graph_infer_and_plugin_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    afm_contract.reset_dispatch_stats()
    called_flags: list[int] = []

    def _fake_sample_op(*args):
        called_flags.append(int(args[19]))
        bsz, length = int(args[6].shape[0]), int(args[6].shape[1])
        return (
            torch.zeros(bsz, length, dtype=torch.int32),
            torch.zeros(bsz, length, 21),
            torch.zeros(bsz, length, 21),
        )

    monkeypatch.setattr(mpnn_plugin, "_get_native_op", lambda name: _fake_sample_op if name == "mpnn_sample_fwd" else None)
    plan = mpnn_plugin.MpnnPlan(
        model_type="protein_mpnn",
        slab=torch.zeros(64, dtype=torch.uint8),
        offsets={},
        k_neighbors=4,
        is_bf16=False,
        device=torch.device("cuda", 0),
    )

    def _make_feats(bx: int, bs: int) -> dict[str, torch.Tensor]:
        return {
            "X": torch.zeros(bx, 8, 4, 3),
            "R_idx": torch.zeros(bx, 8, dtype=torch.int32),
            "chain_labels": torch.zeros(bx, 8, dtype=torch.int32),
            "mask": torch.ones(bx, 8),
            "chain_mask": torch.ones(bs, 8),
            "S": torch.zeros(bs, 8, dtype=torch.int64),
        }

    # Test shared_graph auto-inference (override dev.type check via fake CUDA-like plan device).
    fake_dev = types.SimpleNamespace(type="cuda")
    plan_fake = mpnn_plugin.MpnnPlan(
        model_type="protein_mpnn",
        slab=torch.zeros(64, dtype=torch.uint8),
        offsets={},
        k_neighbors=4,
        is_bf16=False,
        device=fake_dev,  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, fill, dtype=None, device=None: torch.ones(shape, dtype=dtype or torch.float32),
    )
    mpnn_plugin.sample_mpnn(plan_fake, _make_feats(1, 3), decoding_order=torch.arange(8).repeat(3, 1))
    mpnn_plugin.sample_mpnn(plan_fake, _make_feats(3, 3), decoding_order=torch.arange(8).repeat(3, 1))
    assert bool(called_flags[0] & int(mpnn_plugin.MpnnFlags.SHARED_GRAPH)) is True
    assert bool(called_flags[1] & int(mpnn_plugin.MpnnFlags.SHARED_GRAPH)) is False

    # IPA and sparse wrappers emit decline/dispatch stats.
    ipa_w = ipa_plugin._make_ipa_forward_wrapper(lambda self, *a, **k: "orig", dialect="openfold", pts_layout="auto", raw_head_weights=True)
    assert ipa_w(object()) == "orig"
    sp_w = sparse_plugin._make_sparse_attn_wrapper(lambda self, *a, **k: "orig")
    assert sp_w(object()) == "orig"
    stats = afm_contract.get_dispatch_stats()
    assert stats["by_plugin"]["mpnn"]["total_dispatches"] == 2
    assert stats["by_plugin"]["ipa_models"]["total_declines"] >= 1
    assert stats["by_plugin"]["sparse_models"]["total_declines"] >= 1
    afm_contract.reset_dispatch_stats()


def test_nvcc_jobs_and_slab_cache_dir_and_cli_cache_symlinks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("AFM_NVCC_JOBS", raising=False)
    monkeypatch.setattr(afm_env, "_available_cpu_count", lambda: 64)
    monkeypatch.setattr(afm_env, "_read_available_memory_gib", lambda: 20.0)
    assert afm_env.nvcc_jobs() == 8  # int(20 // 2.5) == 8

    monkeypatch.setattr(afm_env, "_read_available_memory_gib", lambda: 100.0)
    assert afm_env.nvcc_jobs() == 16  # capped at 16

    monkeypatch.setenv("AFM_NVCC_JOBS", "3")
    assert afm_env.nvcc_jobs() == 3

    custom_cache = tmp_path / "afm_cache"
    monkeypatch.setenv("AFM_CACHE_DIR", str(custom_cache))
    assert sdc.default_slab_cache_dir() == custom_cache / "slabs"

    # Symlink dedupe, dangling symlink removal, .air cleanup, .build.lock preservation.
    core_dir = custom_cache / "cuda_trunk"
    torch_dir = custom_cache / "torch_ext"
    metal_sub = custom_cache / "metal_mps" / "m1_abcd"
    core_dir.mkdir(parents=True)
    torch_dir.mkdir(parents=True)
    metal_sub.mkdir(parents=True)

    real_core = core_dir / "libariax_formers_core_sm120a_abc.so"
    real_core.write_bytes(b"X" * 1024)
    sym_core = torch_dir / "libariax_formers_core_sm120a_abc.so"
    sym_core.symlink_to(real_core)
    dangling = torch_dir / "libariax_formers_core_sm90a_dead.so"
    dangling.symlink_to(core_dir / "does_not_exist.so")
    (metal_sub / "afm_metal_kernels.air").write_bytes(b"A" * 16)
    (metal_sub / ".build.lock").write_bytes(b"")

    st = cli._kernel_cache_stats()
    assert st["total_bytes"] == 1040  # 1024 + 16 (NO symlink double count!)
    assert st["subdirs"]["torch_ext"]["bytes"] == 0

    clr = cli._clear_kernel_cache()
    assert clr["freed_bytes"] == 1040
    assert not sym_core.is_symlink()
    assert not dangling.is_symlink()
    assert not (metal_sub / "afm_metal_kernels.air").exists()
    assert (metal_sub / ".build.lock").is_file()
    assert metal_sub.is_dir()


def test_cli_prebuild_metal_mps_print_env_and_doctor_polish(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # 1. prebuild --backend metal invokes mps_build.build_metal_mps_backend on darwin arm64 + torch.
    from ariax_formers.metal import mps_build as _real_mps_build

    built_calls: list[bool] = []
    monkeypatch.setattr(
        _real_mps_build,
        "build_metal_mps_backend",
        lambda *, force_rebuild=False: (
            built_calls.append(force_rebuild) or types.SimpleNamespace(build_dir=tmp_path / "m1_ok")
        ),
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "torch")
    rc = cli.main(["prebuild", "--backend", "metal", "--force"])
    assert rc == 0 and built_calls == [True]
    capsys.readouterr()

    # 2. ariax-accel --print-env emits full env delta including JAX_PLATFORMS / MLX_*.
    monkeypatch.setattr(
        cli,
        "build_accel_env",
        lambda base, **_kw: {**base, "PYTHONPATH": "/hook", "AFM_AUTO_PATCH": "auto", "JAX_PLATFORMS": "METAL", "MLX_METAL_FAST": "1"},
    )
    assert cli.main_accel(["--print-env"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["JAX_PLATFORMS"] == "METAL"
    assert printed["MLX_METAL_FAST"] == "1"

    # 3. _probe_cuda_entry enriches arch/name from jax_devs, drops jax-cuda plugin version,
    #    restricts sm_86 to ["exact"], and marks missing_nvcc_or_prebuilt_wheel when neither exists.
    class _FakeCudaBackend:
        name = "cuda"
        backend_name = "cuda"

        def is_available(self) -> bool:
            return True

        def describe_hardware(self) -> dict[str, Any]:
            return {
                "available": True,
                "eligible": True,
                "device": "none",
                "details": "ready",
                "reason": "ok",
                "capabilities": {},
                "supported_precisions": ["exact", "fast", "big"],
            }

    monkeypatch.setattr(afm_backends, "_CUDA_BACKEND_FACTORY", lambda: _FakeCudaBackend())
    monkeypatch.setattr(afm_backends, "_dist_version", lambda *names: "99.0" if any("jax-cuda" in n for n in names) else None)
    monkeypatch.setattr(
        afm_backends,
        "_cuda_build_readiness",
        lambda arch, *, torch_installed: {
            "has_prebuilt_core": False,
            "has_nvcc": False,
            "nvcc_path": None,
            "has_prebuilt_torch_ext": False,
            "has_python_h": True,
        },
    )
    jax_dev = types.SimpleNamespace(platform="gpu", device_kind="NVIDIA GeForce RTX 3090", compute_capability="8.6")
    cuda_e = afm_backends._probe_cuda_entry([jax_dev], torch_installed=True)
    assert cuda_e["name"] == "NVIDIA GeForce RTX 3090"
    assert cuda_e["arch"] == "sm_86"
    assert cuda_e["version"] is None  # did NOT use jax-cuda*-plugin
    assert cuda_e["supported_precisions"] == ["exact"]
    assert cuda_e["available"] is False and cuda_e["eligible"] is True
    assert cuda_e["reason"] == "missing_nvcc_or_prebuilt_wheel"

    # 4. discover_tools marks uninstalled tools and shows (Preview) on sm_86 PyTorch tools.
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "boltz")
    rows = {r["tool"]: r for r in afm_backends.discover_tools("cuda", cuda_arch="sm_86")}
    assert rows["boltz"]["mode"] == "native CUDA (Preview)"
    assert rows["protenix"]["status"] == "not installed"

    # 5. doctor renders [WARN] for eligible=True & available=False and recommends CUDA >= 12.8.
    monkeypatch.setattr(
        afm_backends,
        "probe_accelerators",
        lambda: {
            "platform": "linux",
            "machine": "x86_64",
            "jax_installed": False,
            "torch_installed": True,
            "disabled": False,
            "configured_backend": "auto",
            "configured_precision": "exact",
            "active_backend": "cpu",
            "accelerators": [cuda_e],
            "recommendations": ['conda install -c conda-forge "cuda-nvcc>=12.8"'],
        },
    )
    assert cli.main(["doctor"]) == 0
    doc_out = capsys.readouterr().out
    assert "[WARN] cuda" in doc_out

    # 6. Metal doctor never recommends [metal] when missing_metaljax_fbc_kernels_abi or Py < 3.12.
    monkeypatch.undo()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    monkeypatch.setattr(
        afm_backends,
        "_probe_cuda_entry",
        lambda *_a, **_kw: {"kind": "cuda", "available": False, "eligible": False, "name": "CUDA", "arch": None, "version": None, "details": "", "reason": "not_detected", "missing_extras": [], "capabilities": {}, "supported_precisions": []},
    )
    monkeypatch.setattr(
        afm_backends,
        "_probe_metal_entry",
        lambda *_a, **_kw: {
            "kind": "metal",
            "available": False,
            "eligible": True,
            "name": "Apple M5 Max",
            "arch": "arm64",
            "version": "0.12.0",
            "details": "missing_metaljax_fbc_kernels_abi",
            "reason": "missing_metaljax_fbc_kernels_abi",
            "missing_extras": [],
            "capabilities": {},
            "supported_precisions": ["exact"],
            "install_hint": "Install an FBC-enabled metaljax wheel.",
        },
    )
    probe_m = afm_backends.probe_accelerators()
    joined_m = "\n".join(probe_m["recommendations"])
    assert "Install an FBC-enabled metaljax wheel." in joined_m
    assert 'ariax-formers[metal]' not in joined_m


def test_v100_final_polish_boltz2_partial_cgroup_inactive_file_and_tpu_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import functools
    import io

    # D1: Boltz 2.2.1 diffusion_conditioning["to_keys"] functools.partial with tensor
    # routes to semi_part (NOT opaque_keys) and updates across replays without re-capturing.
    def _scale_with_idx(x: torch.Tensor, *, indexing_matrix: torch.Tensor) -> torch.Tensor:
        return x + indexing_matrix

    idx_a = torch.tensor([1.0, 2.0])
    idx_b = torch.tensor([10.0, 20.0])
    mixed = {
        "to_keys": functools.partial(_scale_with_idx, indexing_matrix=idx_a),
        "plain_fn": lambda t: t,
        "opaque_obj": object(),
        "mod_obj": nn.Linear(2, 2),
    }
    semi_p, static_p, op_keys = b2_plugin._split_mixed_mapping_for_graph(mixed, torch)
    assert "to_keys" in semi_p
    assert "plain_fn" in static_p
    assert op_keys == frozenset({"opaque_obj", "mod_obj"})

    class _FakeCapGraph:
        def __init__(self, fn: Any, dyn_args: tuple[Any, ...], kw: dict[str, Any], out: Any) -> None:
            self._fn = fn
            self._dyn_args = dyn_args
            self._kw = kw
            self._out = out

        def replay(self) -> None:
            nxt = self._fn(*self._dyn_args, **self._kw)
            self._out.copy_(nxt)

        def reset(self) -> None:
            pass

    def _cap_backend(fn: Any, dyn_args: tuple[Any, ...], kw: dict[str, Any], _warmup: int):
        out = fn(*dyn_args, **kw)
        return _FakeCapGraph(fn, dyn_args, kw, out), out

    class _DummyAtomDiff(nn.Module):
        def preconditioned_network_forward(
            self,
            noised_atom_coords: torch.Tensor,
            sigma: torch.Tensor,
            network_condition_kwargs: dict[str, Any],
            training: bool = False,
        ) -> torch.Tensor:
            dc = network_condition_kwargs["diffusion_conditioning"]
            return dc["to_keys"](noised_atom_coords) + sigma

    mod = _DummyAtomDiff().eval()
    monkeypatch.setenv("AFM_DIFFUSION_GRAPH", "1")
    b2_plugin.patch_atom_diffusion_module(mod, capture_backend=_cap_backend)
    x_in = torch.tensor([3.0, 4.0])
    sig = torch.tensor([0.5, 0.5])
    with torch.no_grad():
        y1 = mod.preconditioned_network_forward(
            x_in,
            sig,
            network_condition_kwargs={
                "diffusion_conditioning": {
                    "to_keys": functools.partial(_scale_with_idx, indexing_matrix=idx_a),
                    "unused_opaque": object(),
                }
            },
        )
        y2 = mod.preconditioned_network_forward(
            x_in,
            sig,
            network_condition_kwargs={
                "diffusion_conditioning": {
                    "to_keys": functools.partial(_scale_with_idx, indexing_matrix=idx_b),
                    "unused_opaque": object(),
                }
            },
        )
    assert torch.allclose(y1, x_in + idx_a + sig)
    assert torch.allclose(y2, x_in + idx_b + sig)
    runner = b2_plugin._PRECOND_DIFF_GRAPH_RUNNERS[mod]
    st = runner.stats()
    assert st["captures"] == 1
    assert st["replays"] == 1

    # N1: core/env._read_available_memory_gib subtracts reclaimable cgroup-v2 inactive_file.
    gib = 1024 ** 3
    fake_files = {
        "/proc/meminfo": f"MemAvailable: {64 * 1024 * 1024} kB\n",
        "/sys/fs/cgroup/memory.max": f"{32 * gib}\n",
        "/sys/fs/cgroup/memory.current": f"{28 * gib}\n",
        "/sys/fs/cgroup/memory.stat": f"anon {4 * gib}\ninactive_file {20 * gib}\n",
    }
    real_open = open

    def _fake_open(path: Any, *a: Any, **kw: Any):
        s = str(path)
        if s in fake_files:
            return io.StringIO(fake_files[s])
        return real_open(path, *a, **kw)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("builtins.open", _fake_open)
    assert abs(afm_env._read_available_memory_gib() - 24.0) < 1e-6

    # A3: probe_accelerators surfaces TPU unsupported_jax_version install_hint.
    monkeypatch.undo()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.setattr(
        afm_backends,
        "_probe_cuda_entry",
        lambda *_a, **_kw: {"kind": "cuda", "available": False, "eligible": False, "name": "CUDA", "arch": None, "version": None, "details": "", "reason": "not_detected", "missing_extras": [], "capabilities": {}, "supported_precisions": []},
    )
    monkeypatch.setattr(
        afm_backends,
        "_probe_metal_entry",
        lambda *_a, **_kw: {"kind": "metal", "available": False, "eligible": False, "name": "Metal", "arch": None, "version": None, "details": "", "reason": "not_apple_silicon", "missing_extras": [], "capabilities": {}, "supported_precisions": []},
    )
    monkeypatch.setattr(
        afm_backends,
        "_probe_tpu_entry",
        lambda *_a, **_kw: {
            "kind": "tpu",
            "available": False,
            "eligible": True,
            "name": "TPU v6 lite",
            "arch": "v6e",
            "version": "0.6.2",
            "details": "unsupported_jax_version:0.6.2",
            "reason": "unsupported_jax_version:0.6.2",
            "missing_extras": [],
            "capabilities": {},
            "supported_precisions": ["exact"],
            "install_hint": 'Python >= 3.11 and jax >= 0.8.0 required; install `pip install "ariax-formers[tpu]"`.',
        },
    )
    probe_t = afm_backends.probe_accelerators()
    assert any("jax >= 0.8.0" in r for r in probe_t["recommendations"])
