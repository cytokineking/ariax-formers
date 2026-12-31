# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification tests for Track W16-I central ABI, build, bridge, and router integration."""
from __future__ import annotations

import pathlib
import subprocess
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
VENV_PYTHON = sys.executable


def test_afm_core_ver_and_abi_invariants() -> None:
    ver_text = (REPO_ROOT / "csrc/core/abi/afm_core.ver").read_text(encoding="utf-8")
    for pat in ("afm_core_*;", "afm_pf_*;", "afm_esmc_*;", "afm_edge_*;", "afm_eco_*;", "afm_diff_*;"):
        assert pat in ver_text, f"missing {pat} in afm_core.ver"

    core_h = (REPO_ROOT / "csrc/core/abi/afm_core_api.h").read_text(encoding="utf-8")
    pf_h = (REPO_ROOT / "csrc/core/abi/afm_pairformer_v2_api.h").read_text(encoding="utf-8")
    esmc_h = (REPO_ROOT / "csrc/core/abi/afm_esmc_api.h").read_text(encoding="utf-8")
    esmc_cpp = (REPO_ROOT / "csrc/core/engine/esmc_engine.cpp").read_text(encoding="utf-8")

    assert "#define AFM_CORE_API_VERSION 3u" in core_h
    assert "#define AFM_PF_API_VERSION 1u" in pf_h
    assert "#define AFM_PF_EXT_V2 2u" in pf_h
    assert "#define AFM_ESMC_API_VERSION 1u" in esmc_h
    assert "AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcFwdArgs) == 208" in esmc_h
    assert "afm_esmc_fwd_combine(" in esmc_h
    assert "afm_esmc_fwd_combine(" in esmc_cpp
    assert "esmc_fwd_with_combine" in esmc_cpp


def test_capability_bits_and_sm90a_guard() -> None:
    pf_cpp = (REPO_ROOT / "csrc/core/engine/pairformer_engine.cpp").read_text(encoding="utf-8")
    esmc_cpp = (REPO_ROOT / "csrc/core/engine/esmc_engine.cpp").read_text(encoding="utf-8")
    sm90a_tbl = (REPO_ROOT / "csrc/core/ops_tables/sm90a_table.cpp").read_text(encoding="utf-8")

    for tok in (
        "afm_pf_grad_v1.h",
        "afm_w8_v1.h",
        "AFM_PF_CAP_GRAD_PAIRFORMER_SEG_V1",
        "AFM_PF_CAP_GRAD_MSA_V1",
        "AFM_PF_CAP_GRAD_DIFF_V1",
        "AFM_PF_CAP_GRAD_ATOM_WINDOW_V1",
        "AFM_PF_CAP_GRAD_ATOM_SWA_V1",
        "AFM_W8_CAP_BIT_INT8_G128",
        "AFM_W8_CAP_BIT_E4M3_G32",
        "#if AFM_PF_HAS_CUDA",
    ):
        assert tok in pf_cpp, f"missing {tok} in pairformer_engine.cpp"

    assert "#if AFM_ESMC_HAS_CUDA" in esmc_cpp
    assert "AFM_W8_CAP_BIT_INT8_G128" in esmc_cpp
    assert "AFM_W8_CAP_BIT_E4M3_G32" in esmc_cpp

    assert "TC2_ARCH_ID == 90" in sm90a_tbl
    assert "pf_wide_diff_sm90a.cuh" in sm90a_tbl
    assert "afm_sm90a_wide_swiglu_up" in sm90a_tbl
    assert "afm_sm90a_wide_trimul_proj" in sm90a_tbl
    assert "afm_sm90a_diff_ffn" in sm90a_tbl


def test_build_source_discovery_and_sm90a_isolation(tmp_path: pathlib.Path) -> None:
    from ariax_formers.jax import build as jax_build
    from ariax_formers.torch import build as torch_build

    for arch in ("sm80", "sm86", "sm89", "sm120a"):
        hosts, cus = jax_build._discover_trunk_sources(arch)
        host_names = {p.name for p in hosts}
        cu_names = {p.name for p in cus}
        for req_h in ("afm_pf_grad_api.cpp", "pf_grad_v1.cpp", "afm_w8_api.cpp", "w8_v1.cpp"):
            assert req_h in host_names, f"{req_h} missing on {arch}"
        for req_c in ("msa_diff_atom_bwd_tu.cu", "w8a16_dequant_gemm_tu.cu", "ecosystem_ext_tu.cu"):
            assert req_c in cu_names, f"{req_c} missing on {arch}"
        assert "pf_wide_diff_sm90a_tu.cu" not in cu_names, f"sm90a TU leaked into {arch}!"
        assert jax_build.device_tu_extra_flags("ecosystem_ext_tu.cu", arch) == ("-DAFM_ECO_HAS_CUDA=1",)
        assert jax_build.device_tu_extra_flags("pf_wide_diff_sm90a_tu.cu", arch) == ()

    hosts90, cus90 = jax_build._discover_trunk_sources("sm90a")
    cu90_names = {p.name for p in cus90}
    assert "pf_wide_diff_sm90a_tu.cu" in cu90_names
    assert jax_build.device_tu_extra_flags("pf_wide_diff_sm90a_tu.cu", "sm90a") == (
        "-maxrregcount=168",
    )

    plan90 = jax_build.plan_core_object_cache(
        hosts90[:1],
        [p for p in cus90 if p.name in ("ecosystem_ext_tu.cu", "pf_wide_diff_sm90a_tu.cu")],
        arch_tag="sm90a",
        host_flags=("-std=c++20",),
        device_flags=("-std=c++17",),
        cache_root=tmp_path,
    )
    by_name = {item["src"].name: item for item in plan90}
    assert by_name["ecosystem_ext_tu.cu"]["extra_flags"] == ("-DAFM_ECO_HAS_CUDA=1",)
    assert by_name["pf_wide_diff_sm90a_tu.cu"]["extra_flags"] == ("-maxrregcount=168",)

    with pytest.raises(RuntimeError, match="SM100a"):
        jax_build.arch_flags((10, 0))

    _, w16_cus_80 = torch_build.w16_core_sources("sm80")
    _, w16_cus_90 = torch_build.w16_core_sources("sm90a")
    assert all(p.name != "pf_wide_diff_sm90a_tu.cu" for p in w16_cus_80)
    assert any(p.name == "pf_wide_diff_sm90a_tu.cu" for p in w16_cus_90)
    dig = torch_build.torch_ext_source_only_digest(arch_tag="sm80", core_digest="0" * 16)
    assert isinstance(dig, str) and len(dig) == 16


def test_torch_bridge_exports_and_scalar_gate() -> None:
    src = (REPO_ROOT / "csrc/torch_ext/afm_torch_bridge.cpp").read_text(encoding="utf-8")
    for sym in (
        "afm_torch_pf_grad_version_v1",
        "afm_torch_pf_grad_query_v1",
        "afm_torch_pf_grad_save_v1",
        "afm_torch_pf_grad_bwd_v1",
        "afm_torch_pf_grad_route_stats_v1",
        "afm_torch_w8_query_v1",
        "afm_torch_w8_pack_v1",
        "afm_torch_w8_fwd_v1",
        "afm_torch_esmc_fwd_combine",
        "afm_torch_eco_axial_rope3d_fwd",
        "afm_torch_eco_axial_rope3d_bwd",
        "afm_torch_eco_rfd4_rms_adaln_fwd",
        "afm_torch_eco_chai1_parallel_pair_merge",
        "afm_torch_eco_esm3_geom_attn_fwd",
        "afm_edge_message_reduce_fwd_ex",
        "afm_edge_message_reduce_bwd_ex",
    ):
        assert sym in src, f"missing {sym} in afm_torch_bridge.cpp"


def test_env_getters_and_exact_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.core import env as afm_env

    for var in (
        "AFM_DISABLE",
        "AFM_WIDE_BWD_TC",
        "AFM_PF_SEGMENT_BLOCKS",
        "AFM_GRAD_MODULES",
        "AFM_ROLLOUT_STEPS",
        "AFM_DIFF_TILE_CACHE",
        "AFM_HOPPER_WIDE",
        "AFM_W8",
        "AFM_W8_FORMAT",
        "AFM_ESMC_RESIDENCY",
        "AFM_TPU_MSA_FWD",
        "AFM_TPU_TRIMUL_S2_MXU256",
        "AFM_TPU_TORCH_XLA",
        "AFM_MPS",
        "AFM_MPS_EXPERIMENTAL",
    ):
        monkeypatch.delenv(var, raising=False)

    assert afm_env.wide_bwd_tc_mode() == "auto"
    assert afm_env.pf_segment_blocks() == 0
    assert afm_env.grad_modules() == frozenset()
    assert afm_env.grad_module_enabled("msa") is False
    assert afm_env.rollout_steps() == "1"
    assert afm_env.diff_tile_cache_enabled() is True
    assert afm_env.hopper_wide_mode() == "off"
    assert afm_env.w8_scope() == ""
    assert afm_env.w8_format() == "e4m3_g32"
    assert afm_env.esmc_residency_mode() == "auto"
    assert afm_env.tpu_msa_fwd_mode() == "auto"
    assert afm_env.tpu_trimul_s2_mxu256_mode() == "auto"
    assert afm_env.tpu_torch_xla_enabled() is True
    assert afm_env.mps_enabled() is True
    assert afm_env.mps_experimental_enabled() is True
    for opt_out in ("AFM_MPS", "AFM_MPS_EXPERIMENTAL"):
        monkeypatch.setenv(opt_out, "0")
        assert afm_env.mps_enabled() is False
        assert afm_env.mps_experimental_enabled() is False
        monkeypatch.delenv(opt_out)

    monkeypatch.setenv("AFM_WIDE_BWD_TC", "off")
    monkeypatch.setenv("AFM_PF_SEGMENT_BLOCKS", "4")
    monkeypatch.setenv("AFM_GRAD_MODULES", "DT,msa")
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "1")
    assert afm_env.wide_bwd_tc_mode() == "off"
    assert afm_env.pf_segment_blocks() == 4
    assert afm_env.grad_module_enabled("dt") is True
    assert afm_env.grad_module_enabled("msa") is True
    assert afm_env.grad_module_enabled("atom_swa") is False
    assert afm_env.mps_experimental_enabled() is True


def test_plugins_22_and_cuda_only_and_sitecustomize_sync() -> None:
    from ariax_formers._hook import sitecustomize as afm_hook
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.plugins import list_plugins, ordered_trigger_map

    names = list_plugins()
    assert len(names) == 22, f"expected 22 plugins, got {len(names)}: {names}"
    new6 = {"rf3_rfd3", "rfd4_proteina", "mol1", "promera2", "bioemu2", "chai1_eager"}
    assert new6.issubset(set(names))
    assert new6.issubset(afm_backends.CUDA_ONLY_PLUGINS)

    static_map = {k: tuple(v) for k, v in afm_hook._STATIC_TRIGGER_NAMES.items()}
    dynamic_map = {
        k: tuple(name for name, _ in pairs) for k, pairs in ordered_trigger_map().items()
    }
    assert static_map == dynamic_map


def test_zero_eager_framework_imports() -> None:
    code = (
        "import sys\n"
        "import ariax_formers\n"
        "import ariax_formers.metal\n"
        "from ariax_formers.core import backends, env\n"
        "assert 'is_mps_native_available' in ariax_formers.metal.__all__\n"
        "assert 'mps_experimental_enabled' in ariax_formers.metal.__all__\n"
        "assert 'check_memory_fit' in ariax_formers.metal.__all__\n"
        "assert 'mps_build' in ariax_formers.metal._LAZY_SUBMODULES\n"
        "assert '_mps_dispatch' in ariax_formers.metal._LAZY_SUBMODULES\n"
        "for mod in ('torch', 'jax', 'numpy'):\n"
        "    assert mod not in sys.modules, f'eager import of {mod}'\n"
        "import ariax_formers.plugins\n"
        "for mod in ('torch', 'jax'):\n"
        "    assert mod not in sys.modules, f'eager import of {mod} via plugins'\n"
    )
    proc = subprocess.run([VENV_PYTHON, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_convert_wide_h16_and_xla_mps_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    torch = pytest.importorskip("torch")
    afm_convert = importlib.import_module("ariax_formers.torch.convert")
    from ariax_formers.torch import ops as afm_ops

    # Wide H16 TC auto-allow & kill switch
    monkeypatch.delenv("AFM_WIDE_BWD_TC", raising=False)
    monkeypatch.delenv("AFM_ALLOW_WIDE_H16_BWD", raising=False)
    for cz in (128, 256, 320, 384, 448, 512):
        assert afm_convert._allow_auto_bwd_for_h_tri(cz, 16, 0, d_tri=32) is True
    # Unaligned / uncertified tuples stay gated off by default
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 16, 0, d_tri=64) is False
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 17, 0, d_tri=32) is False
    assert afm_convert._allow_auto_bwd_for_h_tri(192, 12, 0, d_tri=32) is False
    # Kill switch
    monkeypatch.setenv("AFM_WIDE_BWD_TC", "off")
    assert afm_convert._allow_auto_bwd_for_h_tri(256, 16, 0, d_tri=32) is False
    monkeypatch.delenv("AFM_WIDE_BWD_TC", raising=False)

    # Mocked XLA routing & fail-open
    class _FakeDev:
        def __init__(self, dev_type: str) -> None:
            self.type = dev_type

    class _FakeTensor:
        def __init__(self, dev_type: str) -> None:
            self.device = _FakeDev(dev_type)
            self._numel = 64

        def numel(self) -> int:
            return self._numel

        def element_size(self) -> int:
            return 2

    fake_state = types.SimpleNamespace(desc="desc", extractor=lambda _m: {"w": 1})
    fake_mod = types.SimpleNamespace(training=False)

    xla_calls: list[str] = []
    from ariax_formers.tpu import torch_xla_bridge

    monkeypatch.setattr(torch_xla_bridge, "is_torch_xla_tpu_available", lambda: True)
    monkeypatch.setattr(
        torch_xla_bridge,
        "run_torch_xla_pairformer",
        lambda *_a, **_kw: (xla_calls.append("pf") or ("s_out", "z_out")),
    )
    monkeypatch.setattr(
        torch_xla_bridge,
        "run_torch_xla_msa_module",
        lambda *_a, **_kw: (xla_calls.append("msa") or ("m_out", "z_out")),
    )

    ok, out, rsn = afm_convert._try_non_cuda_device_dispatch(
        fake_state, "pairformer", fake_mod, {"s": "s", "z": "z"},
        primary_t=_FakeTensor("xla"), grad_on=False,
    )
    assert ok is True and out == ("s_out", "z_out") and rsn == "ok"
    ok, out, rsn = afm_convert._try_non_cuda_device_dispatch(
        fake_state, "pair_only", fake_mod, {"z": "z"},
        primary_t=_FakeTensor("xla"), grad_on=False,
    )
    assert ok is True and out == "z_out" and rsn == "ok"
    ok, out, rsn = afm_convert._try_non_cuda_device_dispatch(
        fake_state, "msa_module", fake_mod, {"m": "m", "z": "z"},
        primary_t=_FakeTensor("xla"), grad_on=False,
    )
    assert ok is True and out == ("m_out", "z_out") and rsn == "ok"
    ok, out, rsn = afm_convert._try_non_cuda_device_dispatch(
        fake_state, "diffusion", fake_mod, {"a": "a"},
        primary_t=_FakeTensor("xla"), grad_on=False,
    )
    assert ok is False and out is None and rsn == "xla_unsupported_kind"
    assert xla_calls == ["pf", "pf", "msa"]

    # Mocked MPS routing checks require_experimental_flag & check_memory_fit and fails open cleanly
    from ariax_formers.metal import _mps_dispatch

    seen_flags: list[tuple[bool, bool]] = []
    for var in ("AFM_BACKEND", "AFM_DISABLE", "AFM_MPS", "AFM_MPS_EXPERIMENTAL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        _mps_dispatch,
        "is_mps_native_available",
        lambda *, auto_build=False, require_experimental_flag=False: (
            seen_flags.append((auto_build, require_experimental_flag)) or True
        ),
    )
    monkeypatch.setattr(
        _mps_dispatch,
        "check_memory_fit",
        lambda _n: {"fits": False},
    )
    ok, _out, rsn = afm_convert._try_non_cuda_device_dispatch(
        fake_state, "pairformer", fake_mod, {"z": "z"},
        primary_t=_FakeTensor("mps"), grad_on=False,
    )
    assert ok is False and rsn == "mps_memory_limit_exceeded"
    assert seen_flags[-1] == (True, True)

    monkeypatch.setenv("AFM_MPS", "0")
    afm_convert._try_non_cuda_device_dispatch(
        fake_state, "pairformer", fake_mod, {"z": "z"},
        primary_t=_FakeTensor("mps"), grad_on=False,
    )
    assert seen_flags[-1] == (False, True)
    monkeypatch.delenv("AFM_MPS")

    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.setattr(_mps_dispatch, "check_memory_fit", lambda _n: {"fits": True})
    ok, _out, rsn = afm_convert._try_non_cuda_device_dispatch(
        fake_state, "pairformer", fake_mod, {"z": "z"},
        primary_t=_FakeTensor("mps"), grad_on=False,
    )
    assert ok is False and rsn == "mps_op_unsupported"
    assert seen_flags[-1] == (True, False)

    # ops.py W8 firewall enforces exact default
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_W8", raising=False)
    with pytest.raises(RuntimeError, match="precision firewall"):
        afm_ops.w8_pack_v1(torch.zeros(4, 4))
    assert "pf_grad_apply_v1" in afm_ops.__all__
    assert "w8_fwd_v1" in afm_ops.__all__
    assert "eco_axial_rope3d" in afm_ops.__all__


def test_esmfold2_combine_helper_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import esmc as esmc_plugin
    from ariax_formers.plugins import esmfold2 as esmfold2_plugin

    seen: list[tuple[bool, object, bool]] = []
    hiddens = torch.randn(4, 1, 5, 16)
    cw = torch.tensor([0.1, 0.2, 0.3, 0.4])
    ref = (hiddens * cw.reshape(-1, 1, 1, 1)).sum(dim=0)

    def _fake_stack(_x, _sid, _slab, _spec, *, collect_all, save_for_bwd, x_out_is_fp32, combine_weights=None, combine_out_is_fp32=True):
        seen.append((collect_all, combine_weights is not None, combine_out_is_fp32))
        if combine_weights is not None:
            return hiddens[-1], ref
        return hiddens[-1], hiddens

    monkeypatch.setattr(esmc_plugin, "_run_esmc_stack_op", _fake_stack)
    x_out, comb = esmfold2_plugin._run_esmfold2_esmc_combine(
        hiddens[0], None, torch.zeros(1), object(), cw, save_for_bwd=False
    )
    assert seen[-1] == (False, True, True)
    assert torch.allclose(comb, ref)
    assert torch.equal(x_out, hiddens[-1])

    _x2, comb2 = esmfold2_plugin._run_esmfold2_esmc_combine(
        hiddens[0], None, torch.zeros(1), object(), cw, save_for_bwd=True
    )
    assert seen[-1] == (True, False, True)
    assert torch.allclose(comb2, ref, atol=1e-5)
