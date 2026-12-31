# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Comprehensive CPU unit tests for Track A (v1.0.0 qualification fixes)."""
from __future__ import annotations

import gc
import importlib
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import types
from typing import Any
import weakref

import pytest
import torch

from ariax_formers.torch import (
    build as afm_build,
    diffusion_graph as afm_dg,
    graphs as afm_graphs,
    ipa_ops as afm_ipa,
    ops as afm_ops,
    weight_cache as afm_wc,
)

ROOT = Path(__file__).resolve().parents[1]


def _compile_and_run(cmd: list[str], binary: Path) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Compile failed:\nCMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Run failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    return run.stdout


# ---------------------------------------------------------------------------
# 1. pf_grad_v1.cpp validation & exact scratch sizing across all 5 kinds
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ required")
def test_pf_grad_v1_strict_validation_and_sizing() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "pf_grad_v100.cpp"
        bin_p = td_p / "pf_grad_v100"
        src.write_text(
            r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "afm_pairformer_v2_api.h"
#include "afm_pf_grad_v1.h"
#include "pairformer_engine.hpp"
#include "pairformer_bwd.cuh"
#include "msa_diff_atom_bwd.cuh"

namespace ariax_formers::pf {
int32_t pf_compute_layout(const AfmPfConfig& cfg, PfBlockLayout* blk, AfmPfSizes* sz, PfBlockTapeLayout*) noexcept {
  *blk = PfBlockLayout{};
  *sz = AfmPfSizes{};
  sz->struct_bytes = sizeof(AfmPfSizes);
  sz->slab_bytes = 4096ULL;
  sz->fwd_scratch_bytes = 256ULL;
  blk->has_tm = (cfg.model_kind != AFM_PF_MODEL_DIFFUSION && (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) == 0ULL) ? 1u : 0u;
  blk->has_ta = (cfg.model_kind != AFM_PF_MODEL_DIFFUSION && (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) == 0ULL) ? 1u : 0u;
  blk->has_pair_trans = (cfg.model_kind != AFM_PF_MODEL_DIFFUSION) ? 1u : 0u;
  blk->has_single = ((cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL) ? 1u : 0u;
  blk->has_msa = (cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER && cfg.N_msa > 0u && cfg.C_m > 0u) ? 1u : 0u;
  blk->single_apb.has_adaln = ((cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL) ? 1u : 0u;
  blk->single_apb.has_z_proj = (cfg.C_z > 0u) ? 1u : 0u;
  blk->single_apb.C_cond = afm_pf_get_c_s_cond(&cfg) ? afm_pf_get_c_s_cond(&cfg) : cfg.C_s;
  blk->pair_trans.C = cfg.C_z;
  blk->pair_trans.H = cfg.C_z * (cfg.trans_factor ? cfg.trans_factor : 4u);
  blk->pair_trans.is_swiglu = 1u;
  blk->single_trans.C = cfg.C_s;
  blk->single_trans.H = cfg.C_s * (cfg.trans_factor ? cfg.trans_factor : 4u);
  blk->single_trans.is_swiglu = 1u;
  blk->single_trans.has_adaln = blk->single_apb.has_adaln;
  blk->single_trans.C_cond = blk->single_apb.C_cond;
  blk->msa_trans.C = cfg.C_m;
  blk->msa_trans.H = cfg.C_m * (cfg.trans_factor ? cfg.trans_factor : 4u);
  blk->msa_trans.is_swiglu = 1u;
  return AFM_PF_OK;
}
int32_t pf_compute_atom_layout(const AfmPfConfig& cfg, bool, bool, bool, PfBlockLayout* blk, AfmPfSizes* sz) noexcept {
  return pf_compute_layout(cfg, blk, sz, nullptr);
}
}  // namespace ariax_formers::pf

static uint64_t align256(uint64_t x) { return (x + 255ULL) & ~255ULL; }

int main() {
  using namespace ariax_formers::pf;
  static_assert(sizeof(AfmPfGradSpecV1) == 56, "ABI frozen at 56 bytes");
  static_assert(alignof(AfmPfGradSpecV1) == 8, "ABI frozen at align 8");

  AfmPfConfig base{};
  base.struct_bytes = sizeof(AfmPfConfig);
  base.arch_id = 120u;
  base.model_kind = AFM_PF_MODEL_BOLTZ2;
  base.num_blocks = 4u;
  base.L = 32u;
  base.B_samples = 1u;
  base.C_z = 32u;
  base.C_z_mid = 32u;
  base.C_s = 64u;
  base.H_tri = 4u;
  base.D_tri = 32u;  // HD = 128 > C_z = 32 (wide TriAttn)
  base.H_s = 2u;
  base.D_s = 32u;
  base.trans_factor = 4u;
  base.op_flags = AFM_PF_OP_SINGLE_APB | AFM_PF_OP_TRANS_SWIGLU;
  base.ln_eps_f32 = 1e-5f;

  // Pairformer wide TriAttn HD > C_z + single trans fwd sub-workspace.
  {
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_PAIRFORMER;
    sp.segment_blocks = 2u;
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &base, &gs) == AFM_PF_OK);
    const uint64_t l2 = static_cast<uint64_t>(base.L) * base.L;
    const uint64_t z_b = align256(l2 * base.C_z * 2ULL);
    const uint64_t s_b = align256(static_cast<uint64_t>(base.L) * base.C_s * 2ULL);
    const uint64_t wide_ta_min = z_b + align256(l2 * (base.H_tri * base.D_tri) * 2ULL);
    assert(gs.fwd_scratch_bytes >= 3ULL * z_b + 2ULL * s_b + wide_ta_min);
    assert(gs.o_res_bytes == 0ULL);
    assert((gs.route_caps & AFM_PF_GRAD_RCAP_O_RES_COMP) == 0u);

    // Reject SAVE_O_RES (field or flag).
    AfmPfGradSpecV1 s_ores = sp;
    s_ores.save_o_res = 1u;
    assert(afm_pf_grad_query_v1(&s_ores, &base, &gs) == AFM_PF_ERR_UNSUPPORTED);
    s_ores = sp;
    s_ores.flags = AFM_PF_GRAD_FLAG_SAVE_O_RES;
    assert(afm_pf_grad_query_v1(&s_ores, &base, &gs) == AFM_PF_ERR_UNSUPPORTED);

    // PAIRFORMER rejects MSA_PAIRFORMER, DIFFUSION, and B_samples != 1.
    AfmPfConfig bad = base;
    bad.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
    assert(afm_pf_grad_query_v1(&sp, &bad, &gs) == AFM_PF_ERR_INVALID_ARG);
    bad = base;
    bad.model_kind = AFM_PF_MODEL_DIFFUSION;
    assert(afm_pf_grad_query_v1(&sp, &bad, &gs) == AFM_PF_ERR_INVALID_ARG);
    bad = base;
    bad.B_samples = 2u;
    assert(afm_pf_grad_query_v1(&sp, &bad, &gs) == AFM_PF_ERR_INVALID_ARG);
  }

  // MSA strict validation & N16 OPM fwd padding.
  {
    AfmPfConfig mc = base;
    mc.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
    mc.N_msa = 19u;
    mc.C_m = 64u;
    mc.C_s = 0u;
    mc.H_s = 0u;
    mc.D_s = 0u;
    mc.H_m = 8u;
    mc.D_m = 32u;
    mc.op_flags = AFM_PF_OP_TRANS_SWIGLU;
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_MSA;
    sp.segment_blocks = 2u;
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &mc, &gs) == AFM_PF_OK);
    const uint64_t z_b = align256(static_cast<uint64_t>(mc.L) * mc.L * mc.C_z * 2ULL);
    const uint64_t m_b = align256(static_cast<uint64_t>(mc.N_msa) * mc.L * mc.C_m * 2ULL);
    const uint64_t n16 = ((static_cast<uint64_t>(mc.N_msa) + 15ULL) / 16ULL) * 16ULL;
    const uint64_t opm_fwd = align256(n16 * mc.L * 32ULL * 2ULL) * 2ULL;
    assert(gs.fwd_scratch_bytes >= 4ULL * z_b + 3ULL * m_b + opm_fwd);
    assert(gs.bwd_scratch_bytes >= 8ULL * z_b + 5ULL * m_b);

    AfmPfConfig bm = mc;
    bm.model_kind = AFM_PF_MODEL_BOLTZ2;
    assert(afm_pf_grad_query_v1(&sp, &bm, &gs) == AFM_PF_ERR_INVALID_ARG);
    bm = mc;
    bm.op_flags |= AFM_PF_OP_SINGLE_APB;
    assert(afm_pf_grad_query_v1(&sp, &bm, &gs) == AFM_PF_ERR_UNSUPPORTED);
    bm = mc;
    bm.C_m = 0u;
    assert(afm_pf_grad_query_v1(&sp, &bm, &gs) == AFM_PF_ERR_INVALID_ARG);
  }

  // DIFF requires model_kind==10 and AdaLN.
  {
    AfmPfConfig dc = base;
    dc.model_kind = AFM_PF_MODEL_DIFFUSION;
    dc.op_flags = AFM_PF_OP_SINGLE_APB | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN;
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_DIFF;
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &dc, &gs) == AFM_PF_OK);
    AfmPfConfig bd = dc;
    bd.model_kind = AFM_PF_MODEL_BOLTZ2;
    assert(afm_pf_grad_query_v1(&sp, &bd, &gs) == AFM_PF_ERR_INVALID_ARG);
    bd = dc;
    bd.op_flags &= ~AFM_PF_OP_SINGLE_ADALN;
    assert(afm_pf_grad_query_v1(&sp, &bd, &gs) == AFM_PF_ERR_INVALID_ARG);
  }

  // ATOM_WINDOW allows BOLTZ2 while enforcing AdaLN; overflow-safe window ceil-div.
  {
    AfmPfConfig ac = base;
    ac.model_kind = AFM_PF_MODEL_BOLTZ2;
    ac.B_samples = 2u;
    ac.op_flags = AFM_PF_OP_SINGLE_APB | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN;
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_ATOM_WINDOW;
    sp.n_atoms = 128u;
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &ac, &gs) == AFM_PF_OK);
    AfmPfConfig ba = ac;
    ba.op_flags &= ~AFM_PF_OP_SINGLE_ADALN;
    assert(afm_pf_grad_query_v1(&sp, &ba, &gs) == AFM_PF_ERR_INVALID_ARG);
    // Verify huge n_atoms=0xFFFFFFFFu does NOT wrap window count to 0:
    // either succeeds with >512 GiB scratch or returns AFM_PF_ERR_OVERFLOW.
    sp.n_atoms = 0xFFFFFFFFu;
    const int32_t huge_rc = afm_pf_grad_query_v1(&sp, &ac, &gs);
    assert(huge_rc == AFM_PF_ERR_OVERFLOW || (huge_rc == AFM_PF_OK && gs.fwd_scratch_bytes > (1ULL << 39)));
    // Huge B_samples definitely overflows uint64_t scratch calculations.
    AfmPfConfig ov = ac;
    ov.B_samples = 0x40000000u;
    sp.n_atoms = 0x40000000u;
    assert(afm_pf_grad_query_v1(&sp, &ov, &gs) == AFM_PF_ERR_OVERFLOW);
  }

  // ATOM_SWA allows BOLTZ2 cleanly.
  {
    AfmPfConfig sc = base;
    sc.model_kind = AFM_PF_MODEL_BOLTZ2;
    sc.B_samples = 2u;
    sc.op_flags = AFM_PF_OP_SINGLE_APB | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN;
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_ATOM_SWA;
    sp.n_atoms = 64u;
    sp.flags = AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP;
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &sc, &gs) == AFM_PF_OK);
  }

  std::puts("PF_GRAD_V100_OK");
  return 0;
}
"""
        )
        out = _compile_and_run(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
                f"-I{ROOT / 'csrc/core'}",
                f"-I{ROOT / 'csrc/core/abi'}",
                f"-I{ROOT / 'csrc/core/core'}",
                f"-I{ROOT / 'csrc/core/engine'}",
                f"-I{ROOT / 'csrc/core/kernels/common'}",
                str(ROOT / "csrc/core/core/afm_pf_grad_api.cpp"),
                str(ROOT / "csrc/core/engine/pf_grad_v1.cpp"),
                str(src),
                "-o", str(bin_p),
            ],
            bin_p,
        )
        assert "PF_GRAD_V100_OK" in out


# ---------------------------------------------------------------------------
# 2. All 5 pure FP8/MXFP8/megafuse .cu TUs stub cleanly for sm_80/86/90
#    (pair_cross_fuse_sm120a_tu.cu is compatible BF16 across sm_80/86/89/120a)
# ---------------------------------------------------------------------------


_STUB_CUS = (
    "mxfp8_sm120a_tu.cu",
    "pairformer_megafuse_sm120a_tu.cu",
    "pairformer_mxfp8_sm120a_tu.cu",
    "pair_trans_fp8_v2_sm120a_tu.cu",
    "trimul_fp8_v2_sm120a_tu.cu",
)


_SM120_ONLY_STUB_CUS = (
    "mxfp8_sm120a_tu.cu",
    "pairformer_megafuse_sm120a_tu.cu",
)


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ required")
@pytest.mark.parametrize("arch_id", [80, 86, 90])
def test_sm120a_fp8_tus_compile_as_stubs(arch_id: int) -> None:
    tus = _STUB_CUS if arch_id < 89 else _SM120_ONLY_STUB_CUS
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for cu_name in tus:
            tu_path = ROOT / "csrc/core/kernels/sm120a" / cu_name
            obj_path = td_p / f"{cu_name}.o"
            cmd = [
                "clang++", "-x", "c++", "-std=c++20", "-c",
                "-UTC2_HAS_CUDA", f"-DTC2_ARCH_ID={arch_id}",
                f"-I{ROOT / 'csrc/core'}",
                f"-I{ROOT / 'csrc/core/abi'}",
                f"-I{ROOT / 'csrc/core/core'}",
                f"-I{ROOT / 'csrc/core/engine'}",
                f"-I{ROOT / 'csrc/core/kernels/common'}",
                f"-I{ROOT / 'csrc/core/kernels/sm120a'}",
                str(tu_path), "-o", str(obj_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"{cu_name} (arch={arch_id}) failed:\n{proc.stderr}"
            assert obj_path.exists() and obj_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 3. afm_torch_bridge.cpp source audits
# ---------------------------------------------------------------------------


def test_bridge_status_str_and_safety_audits() -> None:
    src = (ROOT / "csrc/torch_ext/afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "afm_pf_status_str(" in src
    assert "sm_120a" in src and "sm_89+" in src
    assert "single_trans_factor" in src
    assert "AFM_PF_MODEL_MSA_PAIRFORMER" in src
    assert "at::zeros_like" in src
    # Verify narrowing helpers exist for spec dict parsing.
    assert "get_u32" in src and "get_u8" in src


# ---------------------------------------------------------------------------
# 4. torch/build.py CUDA include discovery, error classification & symlinks
# ---------------------------------------------------------------------------


def test_build_cuda_include_discovery_and_stubs_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda = tmp_path / "cuda_root"
    for sub in ("include", "targets/x86_64-linux/include", "targets/sbsa-linux/include", "lib64", "lib64/stubs"):
        (fake_cuda / sub).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CUDA_HOME", str(fake_cuda))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)

    incs = afm_build._resolve_cuda_include_dirs(include_torch_cpp_ext=False)
    assert str(fake_cuda / "include") in incs
    assert str(fake_cuda / "targets/x86_64-linux/include") in incs
    assert str(fake_cuda / "targets/sbsa-linux/include") in incs
    assert afm_build._is_stubs_lib_dir(fake_cuda / "lib64/stubs") is True
    assert afm_build._is_stubs_lib_dir(fake_cuda / "lib64") is False

    # Lib dirs must exclude stubs/.
    lib_dirs = afm_build._torch_lib_dirs()
    assert not any("stubs" in Path(d).parts for d in lib_dirs)


def test_build_classify_fatal_error_ignores_echoed_cmdline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Echoed compile command containing torch/csrc/api/include must NOT be misclassified as missing_csrc.
    monkeypatch.setattr(afm_build, "find_csrc_root", lambda: Path("/fake/csrc"))
    exc = RuntimeError(
        "compile failed: g++ -I/opt/torch/include/torch/csrc/api/include foo.cpp"
    )
    setattr(exc, "afm_stderr", "fatal error: crt/host_defines.h: No such file or directory")
    info = afm_build._classify_fatal_build_error(exc)
    assert info is not None
    code, msg = info
    assert code != "missing_csrc"
    assert "cuda-nvcc>=12.8" in msg

    # Explicit bundled _csrc missing still classifies as missing_csrc.
    exc2 = RuntimeError("bundled _csrc sources not found in wheel")
    info2 = afm_build._classify_fatal_build_error(exc2)
    assert info2 is not None and info2[0] == "missing_csrc"


def test_build_ensure_colocated_core_repairs_symlink_without_unlinking_regular_file(tmp_path: Path) -> None:
    core_so = tmp_path / "src_core.so"
    core_so.write_bytes(b"CORE")
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    coloc = dest_dir / core_so.name
    # Regular file must NOT be unlinked (raises RuntimeError refusing overwrite).
    coloc.write_bytes(b"REGULAR")
    with pytest.raises(RuntimeError, match="Refusing to overwrite regular file"):
        afm_build._ensure_colocated_core(core_so, dest_dir)
    assert not coloc.is_symlink() and coloc.read_bytes() == b"REGULAR"

    # Stale symlink MUST be repaired atomically.
    coloc.unlink()
    coloc.symlink_to(tmp_path / "nonexistent.so")
    afm_build._ensure_colocated_core(core_so, dest_dir)
    assert coloc.is_symlink() and coloc.resolve() == core_so.resolve()


def test_build_fatal_cache_check_is_after_prebuilt_discovery() -> None:
    src = inspect.getsource(afm_build.load_torch_ext)
    pos_prebuilt = src.find("find_core_library(target_arch, auto_build=False)")
    pos_fatal = src.find("_has_fatal_build_failure(")
    assert pos_prebuilt >= 0 and pos_fatal > pos_prebuilt


# ---------------------------------------------------------------------------
# 5. diffusion_graph.py, graphs.py, weight_cache.py
# ---------------------------------------------------------------------------


def test_diffusion_graph_clear_hook_aliases_stats_and_retire() -> None:
    hook_hits: list[int] = []
    unreg = afm_dg.register_graph_clear_hook(lambda: hook_hits.append(1))
    try:
        afm_dg.clear_all_diffusion_graphs()
        assert hook_hits == [1]
    finally:
        unreg()

    # Alias slots distinguish (x, x) vs (x, y).
    x = torch.randn(4, 4)
    y = torch.randn(4, 4)
    aliases_same: dict[tuple[Any, ...], int] = {}
    aliases_diff: dict[tuple[Any, ...], int] = {}
    ok1, _, _, _ = afm_dg._inspect_tree((x, x), is_static=False, rollout_gen=0, alias_slots=aliases_same)
    ok2, _, _, _ = afm_dg._inspect_tree((x, y), is_static=False, rollout_gen=0, alias_slots=aliases_diff)
    assert ok1 and ok2
    assert len(aliases_same) == 1
    assert len(aliases_diff) == 2

    # Uncacheable tree stats split from stale_epoch_rejections, with offending leaf.
    class _WeirdObj:
        pass

    cache = afm_dg.DiffusionGraphRunner(capture_backend=lambda fn, *a: (object(), fn(*a)))
    with torch.no_grad():
        res = cache.run_step(lambda a, b: a, (x, _WeirdObj()))
    assert torch.equal(res, x)
    st = cache.stats()
    assert st["uncacheable_tree_rejections"] == 1
    assert st["stale_epoch_rejections"] == 0
    assert st["last_uncacheable_leaf"] is not None
    assert "uncacheable_tree" in str(st["last_fallback_reason"])

    # grad_enabled guard stays active and records last_fallback_reason.
    with torch.enable_grad():
        cache.run_step(lambda a: a + 1, (x,))
    assert cache.stats()["last_fallback_reason"] == "grad_enabled"

    # _finalize_retired_entry calls graph_obj.reset() and clears entry refs.
    reset_calls: list[int] = []

    class _FakeGraph:
        def reset(self) -> None:
            reset_calls.append(1)

    entry: dict[str, Any] = {"graph": _FakeGraph(), "buffer": torch.zeros(4)}
    afm_dg._finalize_retired_entry(entry)
    assert reset_calls == [1]
    assert entry == {}

    # _drain_retired_locked keeps CUDA entries without completion event.
    cache._pending_retirements.append({"is_cuda": True, "completion": None, "graph": _FakeGraph()})
    cache._drain_retired_locked(force_sync=False)
    assert len(cache._pending_retirements) == 1
    cache._drain_retired_locked(force_sync=True)
    assert len(cache._pending_retirements) == 0

    # reset() bumps _clear_generation and clears _capture_streams.
    gen0 = cache._clear_generation
    cache._capture_streams[("cpu", 0)] = object()
    cache.reset()
    assert cache._clear_generation == gen0 + 1
    assert not cache._capture_streams


def test_diffusion_graph_weak_owner_gc_and_rollout_lock() -> None:
    src_dg = (ROOT / "python/ariax_formers/torch/diffusion_graph.py").read_text(encoding="utf-8")
    assert "def _owner_gc_cb(" in src_dg
    assert "with self._lock:" in inspect.getsource(afm_dg.MultiStepRolloutGraph)


def test_captured_graph_replay_rejects_broadcast_mismatch() -> None:
    src_g = inspect.getsource(afm_graphs.CapturedGraph.replay)
    assert "shape" in src_g and "dtype" in src_g and "device" in src_g


def test_weight_cache_counters_and_generation_revalidation() -> None:
    wc = afm_wc.TorchWeightSlabCache(max_entries_per_module=4)
    mod = torch.nn.Linear(4, 4)
    params = list(mod.parameters())

    def _build() -> torch.Tensor:
        return torch.zeros(16, dtype=torch.uint8)

    wc.get_or_build(
        mod, params, device=torch.device("cpu"), arch_id=0,
        precision_policy="exact", model_kind=1, op_flags=0, builder=_build,
    )
    wc.record_frozen_local_hit()
    wc.invalidate(mod, reason="load_state_dict")
    st = wc.stats()
    assert st["packs"] == 1
    assert st["frozen_local_hits"] == 1
    assert st["invalidation_reasons"].get("load_state_dict", 0) >= 1

    # Concurrent invalidate during build prevents stale publication.
    entered = threading.Event()
    proceed = threading.Event()

    def _slow_build() -> torch.Tensor:
        entered.set()
        proceed.wait(timeout=5.0)
        return torch.ones(16, dtype=torch.uint8)

    t = threading.Thread(
        target=lambda: wc.get_or_build(
            mod, params, device=torch.device("cpu"), arch_id=0,
            precision_policy="exact", model_kind=1, op_flags=1, builder=_slow_build,
        )
    )
    t.start()
    assert entered.wait(timeout=5.0)
    wc.invalidate(mod, reason="concurrent_test")
    proceed.set()
    t.join(timeout=5.0)
    assert wc.get(mod, params, device=torch.device("cpu"), arch_id=0, precision_policy="exact", model_kind=1, op_flags=1) is None


# ---------------------------------------------------------------------------
# 6. torch/ops.py fixes
# ---------------------------------------------------------------------------


def test_ops_direct_bwd_cpu_no_tls_error() -> None:
    # Pairformer bwd direct CPU call succeeds outside @custom_op TLS.
    w_pf = {
        "b0.tm_out.ln_in.w": torch.ones(8),
        "b0.tm_out.ln_in.b": torch.zeros(8),
        "b0.tm_out.pa.w": torch.randn(8, 8) * 0.1,
        "b0.tm_out.pb.w": torch.randn(8, 8) * 0.1,
        "b0.tm_out.ga.w": torch.randn(8, 8) * 0.1,
        "b0.tm_out.gb.w": torch.randn(8, 8) * 0.1,
        "b0.tm_out.ln_out.w": torch.ones(8),
        "b0.tm_out.ln_out.b": torch.zeros(8),
        "b0.tm_out.o.w": torch.randn(8, 8) * 0.1,
        "b0.tm_out.go.w": torch.randn(8, 8) * 0.1,
        "b0.tm_in.ln_in.w": torch.ones(8),
        "b0.tm_in.ln_in.b": torch.zeros(8),
        "b0.tm_in.pa.w": torch.randn(8, 8) * 0.1,
        "b0.tm_in.pb.w": torch.randn(8, 8) * 0.1,
        "b0.tm_in.ga.w": torch.randn(8, 8) * 0.1,
        "b0.tm_in.gb.w": torch.randn(8, 8) * 0.1,
        "b0.tm_in.ln_out.w": torch.ones(8),
        "b0.tm_in.ln_out.b": torch.zeros(8),
        "b0.tm_in.o.w": torch.randn(8, 8) * 0.1,
        "b0.tm_in.go.w": torch.randn(8, 8) * 0.1,
        "b0.tz.ln.w": torch.ones(8),
        "b0.tz.ln.b": torch.zeros(8),
        "b0.tz.w1.w": torch.randn(16, 8) * 0.1,
        "b0.tz.w2.w": torch.randn(8, 16) * 0.1,
    }
    pf_flags = int(afm_ops.OpFlag.SKIP_TRIATTN)
    pf_slab = afm_ops.pack_ref_slab(w_pf, model_kind=int(afm_ops.ModelKind.AF3), op_flags=pf_flags, n_blocks=1)
    s = torch.empty((0,))
    z = torch.randn(1, 3, 3, 8)
    dz = torch.randn(1, 3, 3, 8)
    sm = torch.ones(1, 3)
    pm = torch.ones(1, 3, 3)
    ws = torch.zeros(64, dtype=torch.uint8)
    tape = torch.zeros(64, dtype=torch.uint8)
    ds_in, dz_in = afm_ops.pairformer_bwd(
        s, dz, s, z, sm, pm, pf_slab, ws, tape,
        int(afm_ops.ModelKind.AF3), pf_flags, 1, 8, 1, 8, 0, 0, 16, 0, 1e-5, -1e9, True,
    )
    assert ds_in.numel() == 0 and dz_in.shape == z.shape and torch.isfinite(dz_in).all()

    # ESMC bwd direct CPU call succeeds outside @custom_op TLS.
    w_esmc = {
        "b0.attn_ln_w": torch.ones(16),
        "b0.q_ln_w": torch.ones(16),
        "b0.k_ln_w": torch.ones(16),
        "b0.w_qkv": torch.randn(48, 16) * 0.1,
        "b0.w_o": torch.randn(16, 16) * 0.1,
        "b0.ffn_ln_w": torch.ones(16),
        "b0.w_12": torch.randn(64, 16) * 0.1,
        "b0.w_3": torch.randn(16, 32) * 0.1,
    }
    esmc_slab = afm_ops.pack_ref_slab(w_esmc, model_kind=0, op_flags=0, n_blocks=1)
    x = torch.randn(1, 4, 16)
    dx = torch.randn(1, 4, 16)
    seq_id = torch.empty((0,), dtype=torch.int32)
    dx_in = afm_ops.esmc_bwd(
        dx, x, seq_id, esmc_slab, ws, tape,
        1, 2, 32, 0, 0, 1.0, 10000.0, 1e-5, False, False, True, 0, 0,
    )
    assert dx_in.shape == x.shape and torch.isfinite(dx_in).all()

    # Direct torch.ops call on CPU without CUDA ext raises clear actionable error.
    with pytest.raises(RuntimeError, match="ariax_formers.torch.ops.pairformer_bwd"):
        torch.ops.ariax_formers.pairformer_bwd(
            s, dz, s, z, sm, pm, pf_slab, ws, tape,
            int(afm_ops.ModelKind.AF3), pf_flags, 1, 8, 1, 8, 0, 0, 16, 0, 1e-5, -1e9, True,
        )
    with pytest.raises(RuntimeError, match="ariax_formers.torch.ops.esmc_bwd"):
        torch.ops.ariax_formers.esmc_bwd(
            dx, x, seq_id, esmc_slab, ws, tape,
            1, 2, 32, 0, 0, 1.0, 10000.0, 1e-5, False, False, True, 0, 0,
        )


def test_ops_status_str_and_cm_guard_and_sm_guards() -> None:
    msg_mxfp8 = afm_ops.afm_pf_status_str(
        int(afm_ops.AfmPfStatus.ERR_UNSUPPORTED_ARCH),
        arch_id=90,
        op_flags=int(afm_ops.OpFlag.FAST_MXFP8),
    )
    assert "UNSUPPORTED_ARCH" in msg_mxfp8 and "sm_120a" in msg_mxfp8
    msg_fp8 = afm_ops.afm_pf_status_str(
        int(afm_ops.AfmPfStatus.ERR_UNSUPPORTED_ARCH),
        arch_id=80,
        op_flags=int(afm_ops.OpFlag.FAST_FP8_F16),
    )
    assert "sm_89+" in msg_fp8

    with pytest.raises(ValueError, match="MSA_PAIRFORMER"):
        afm_ops.pack_pairformer_slab(
            {},
            device="cpu",
            model_kind=int(afm_ops.ModelKind.BOLTZ2),
            op_flags=0,
            n_blocks=1,
            c_z=8,
            c_z_mid=8,
            c_s=8,
            c_m=16,
            h_tri=1,
            d_tri=8,
            h_s=1,
            d_s=8,
            h_m=1,
            d_m=8,
            trans_factor=2,
        )

    with pytest.raises(afm_ops.UnsupportedCudaArchError, match="sm_89"):
        afm_ops._check_esmc_fp8_sm(torch.device("cpu"), int(afm_ops.EsmcFp8Mode.WEIGHT_E4M3), arch_id=80)
    with pytest.raises(afm_ops.UnsupportedCudaArchError, match="sm_120a"):
        afm_ops._check_esmc_fp8_sm(torch.device("cpu"), int(afm_ops.EsmcFp8Mode.MXFP8_BLK32), arch_id=90)


def test_ops_diff_shared_bias_atom_kv_aliases_pf_grad_snapshot_w8_gc_eco_contig(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # diff_transformer_fwd [1, H, L, L] shared bias with n_blocks=2 does NOT set SINGLE_PER_BLOCK_BIAS.
    seen_flags: list[tuple[int, tuple[int, ...]]] = []

    def _fake_diff_fwd(a, s_cond, z_bias, sm_arg, slab, ws, mk, flags, nb, *rest):
        seen_flags.append((int(flags), tuple(z_bias.shape)))
        return a.clone(), torch.zeros((0,), dtype=torch.uint8)

    fake_ext = types.SimpleNamespace(afm_torch_diff_transformer_fwd=_fake_diff_fwd)
    monkeypatch.setattr(afm_ops, "_maybe_cuda_ext", lambda _t: fake_ext)
    a = torch.randn(1, 4, 8)
    z_shared = torch.randn(1, 2, 4, 4)
    ws = torch.zeros(64, dtype=torch.uint8)
    sm = torch.ones(1, 4)
    afm_ops.diff_transformer_fwd(
        a, a, z_shared, sm, ws, ws,
        int(afm_ops.ModelKind.DIFFUSION),
        int(afm_ops.OpFlag.SINGLE_PRECOMPUTED_BIAS),
        2, 2, 4, 16, 1e-5, -1e9, False,
    )
    assert seen_flags
    assert not (seen_flags[0][0] & int(afm_ops.OpFlag.SINGLE_PER_BLOCK_BIAS))
    assert seen_flags[0][1] == (2, 4, 4)

    # _atom_transformer_ref accepts b0.kv_adaln.* with _KV_ADALN_KEY_MAP aliases.
    w_atom = {
        "b0.apb.adaln.ln_s.w": torch.ones(8),
        "b0.apb.adaln.gamma.w": torch.randn(8, 8) * 0.1,
        "b0.apb.adaln.beta.w": torch.randn(8, 8) * 0.1,
        "b0.kv_adaln.s_ln_s": torch.ones(8),
        "b0.kv_adaln.g_w": torch.randn(8, 8) * 0.1,
        "b0.kv_adaln.g_b": torch.zeros(8),
        "b0.kv_adaln.b_w": torch.randn(8, 8) * 0.1,
        "b0.apb.q.w": torch.randn(8, 8) * 0.1,
        "b0.apb.g.w": torch.randn(8, 8) * 0.1,
        "b0.apb.k.w": torch.randn(8, 8) * 0.1,
        "b0.apb.v.w": torch.randn(8, 8) * 0.1,
        "b0.apb.o.w": torch.randn(8, 8) * 0.1,
        "b0.apb.og.w": torch.randn(8, 8) * 0.1,
        "b0.ct.adaln.ln_s.w": torch.ones(8),
        "b0.ct.adaln.gamma.w": torch.randn(8, 8) * 0.1,
        "b0.ct.adaln.beta.w": torch.randn(8, 8) * 0.1,
        "b0.ct.a.w": torch.randn(16, 8) * 0.1,
        "b0.ct.b.w": torch.randn(16, 8) * 0.1,
        "b0.ct.o.w": torch.randn(8, 16) * 0.1,
        "b0.ct.og.w": torch.randn(8, 8) * 0.1,
    }
    a_at = torch.randn(1, 32, 8)
    pb_at = torch.randn(1, 1, 2, 32, 128)
    out_at = afm_ops._atom_transformer_ref(
        a_at, a_at, pb_at, torch.ones(1, 32), w_atom,
        op_flags=int(afm_ops.OpFlag.ATOM_KV_PARALLEL | afm_ops.OpFlag.SINGLE_PRECOMPUTED_BIAS),
        n_blocks=1, h_s=2, d_s=4, w_q=32, w_k=128,
    )
    assert out_at.shape == a_at.shape and torch.isfinite(out_at).all()

    # pf_grad_apply_v1 snapshots spec & cfg dicts across forward/backward.
    seen_bwd_specs: list[dict[str, Any]] = []
    fake_grad_ext = types.SimpleNamespace(
        afm_torch_pf_grad_save_v1=lambda spec, cfg, slab, ws, xp, *rest: (
            xp.clone(), torch.empty((0,)), torch.zeros((16,), dtype=torch.uint8)
        ),
        afm_torch_pf_grad_bwd_v1=lambda spec, cfg, *rest: (
            seen_bwd_specs.append(dict(spec)),
            (torch.ones_like(rest[3]), torch.empty((0,)), torch.empty((0,)), torch.empty((0,))),
        )[1],
    )
    monkeypatch.setattr(afm_ops, "_w16_torch_ext", lambda: fake_grad_ext)
    monkeypatch.setenv("AFM_GRAD_MODULES", "all")
    spec = {"kind": 1, "segment_blocks": 2}
    cfg = {"num_blocks": 4}
    xp = torch.randn(1, 4, 8, requires_grad=True)
    y, _ = afm_ops.pf_grad_apply_v1("pairformer", spec, cfg, ws, ws, xp)
    spec["kind"] = 999
    cfg["num_blocks"] = 999
    y.sum().backward()
    assert seen_bwd_specs and seen_bwd_specs[0]["kind"] == 1

    # W8 slab metadata cleaned up by weakref.finalize.
    slab = torch.zeros(32, dtype=torch.uint8)
    sid = id(slab)
    afm_ops._record_w8_slab_meta(slab, (2, 3, 4, 4, 0, 1, 32))
    assert sid in afm_ops._W8_SLAB_META
    del slab
    gc.collect()
    assert sid not in afm_ops._W8_SLAB_META

    # eco_chai1_parallel_pair_merge forces .contiguous().
    contig_flags: list[bool] = []
    fake_eco_ext = types.SimpleNamespace(
        afm_torch_eco_chai1_parallel_pair_merge=lambda z_in, tm, ta, *rest: (
            contig_flags.extend([z_in.is_contiguous(), tm.is_contiguous(), ta.is_contiguous()]),
            z_in.clone(),
        )[1]
    )
    monkeypatch.setattr(afm_ops, "_w16_torch_ext", lambda: fake_eco_ext)
    nc = torch.randn(4, 3).t()
    assert not nc.is_contiguous()
    afm_ops.eco_chai1_parallel_pair_merge(nc, nc, nc)
    assert contig_flags == [True, True, True]


# ---------------------------------------------------------------------------
# 7. convert.py & ipa_ops.py fixes
# ---------------------------------------------------------------------------


def test_convert_precision_default_contract_sanitize_and_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    conv_mod = importlib.import_module("ariax_formers.torch.convert")
    assert conv_mod._CALL_CONTRACTS["diffusion"].noop_params["use_kernels"](True) is True
    assert conv_mod._CALL_CONTRACTS["diffusion"].noop_params["use_kernels"](False) is True
    assert conv_mod._CALL_CONTRACTS["diffusion"].noop_params["use_kernels"](None) is True

    sanitized = conv_mod._sanitize_optional_kernel_kwargs(
        {
            "use_kernels": True,
            "use_cuequiv_attn": True,
            "use_cuequivariance_attention": True,
            "use_triton_kernel": True,
            "use_deepspeed_evo_attention": True,
            "triangle_multiplicative": "cuequivariance",
            "triangle_attention": "triattention",
            "other_arg": 42,
        }
    )
    assert sanitized["use_kernels"] is False
    assert sanitized["use_cuequiv_attn"] is False
    assert sanitized["use_cuequivariance_attention"] is False
    assert sanitized["use_triton_kernel"] is False
    assert sanitized["use_deepspeed_evo_attention"] is False
    assert sanitized["triangle_multiplicative"] == "torch"
    assert sanitized["triangle_attention"] == "torch"
    assert sanitized["other_arg"] == 42
    # Must not inject keys that weren't present.
    assert "use_kernels" not in conv_mod._sanitize_optional_kernel_kwargs({"x": 1})

    # allow_fp8=None resolves via configured_precision().
    monkeypatch.setattr(conv_mod, "configured_precision", lambda: "fast")
    rep_fast = conv_mod.convert(torch.nn.Identity(), allow_fp8=None)
    assert rep_fast.allow_fp8 is True
    monkeypatch.setattr(conv_mod, "configured_precision", lambda: "exact")
    rep_exact = conv_mod.convert(torch.nn.Identity(), allow_fp8=None)
    assert rep_exact.allow_fp8 is False

    # MPS auto_build=True when opted in and extracted weights passed for pairformer/pair_only/esmfold2.
    seen_mps_calls: list[tuple[bool, bool, dict[str, Any]]] = []
    fake_mps = types.SimpleNamespace(
        is_mps_native_available=lambda *, auto_build=False, require_experimental_flag=True: (
            seen_mps_calls.append((bool(auto_build), bool(require_experimental_flag), {})),
            True,
        )[1],
        check_memory_fit=lambda _bytes: {"fits": True},
        dispatch_converted_module=lambda desc, kind, mod, inp: (
            seen_mps_calls.append((True, True, dict(inp))),
            torch.zeros(1),
        )[1],
    )
    from ariax_formers.core import backends as afm_backends
    from ariax_formers import metal as afm_metal
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setitem(__import__("sys").modules, "ariax_formers.metal._mps_dispatch", fake_mps)
    monkeypatch.setattr(afm_metal, "_mps_dispatch", fake_mps, raising=False)
    fake_state = types.SimpleNamespace(
        desc=object(),
        extractor=lambda _m: {"w": 123},
    )
    handled, out, reason = conv_mod._try_non_cuda_device_dispatch(
        fake_state,
        "pairformer",
        torch.nn.Identity().eval(),
        {"z": torch.zeros(1)},
        primary_t=types.SimpleNamespace(device=torch.device("mps"), numel=lambda: 1, element_size=lambda: 4),
        grad_on=False,
    )
    assert handled is True and reason == "ok" and isinstance(out, torch.Tensor), f"got {(handled, out, reason)}"
    assert seen_mps_calls[0][0] is True  # auto_build=True
    assert seen_mps_calls[1][2].get("weights") == {"w": 123}


def test_ipa_ops_mps_fp32_forward_only_guards() -> None:
    src_try = inspect.getsource(afm_ipa._try_native_ipa_fwd)
    assert "if not allow_mps:" in src_try
    assert "s_dt not in (torch.float32, torch.bfloat16)" in src_try
    assert "torch.float32" in src_try
    assert "1 <= h <= 32" in src_try
    assert "1 <= c_h <= 64" in src_try
    assert "c_v == c_h" in src_try
    assert "0 <= n_qp <= 16" in src_try
    assert "0 <= n_vp <= 16" in src_try
    assert "0 <= c_z <= 256" in src_try
    assert "mask.ndim != len(lead) + 1" in src_try
    assert "auto_build=True" in src_try
    assert "require_experimental_flag=(afm_backend == \"auto\")" in src_try
    assert 'hasattr(ext, "ipa_fwd_v2")' in src_try
    assert 'if write_lse and not hasattr(ext, "ipa_bwd_v2"):' in src_try

    src_fn = inspect.getsource(afm_ipa._get_ipa_autograd_fn)
    assert "allow_mps=True" in src_fn
    assert "write_lse=needs_any_grad" in src_fn
    assert "ctx.mark_non_differentiable(out_pl, out_pn)" in src_fn
    assert "ipa_bwd_v2_native" in src_fn

    src_fwd = inspect.getsource(afm_ipa.ipa_fwd)
    assert "allow_mps=not any_req_grad" in src_fwd


# ---------------------------------------------------------------------------
# 8. v1.0.0 Polish Lane 1 regression tests
# ---------------------------------------------------------------------------


def test_pair_cross_fuse_restored_no_unsupported_arch_stub() -> None:
    src = (ROOT / "csrc/core/kernels/sm120a/pair_cross_fuse_sm120a_tu.cu").read_text(encoding="utf-8")
    assert "TC2_ERR_UNSUPPORTED_ARCH" not in src
    assert "tc2_w5_fuse_sm120_warmup" in src


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ required")
def test_evoformer_scoped_fork_dag_slot_pool_host_stub() -> None:
    ev_src = (ROOT / "csrc/core/engine/evoformer_48.cpp").read_text(encoding="utf-8")
    start = ev_src.index("struct ForkDagSlot {")
    end = ev_src.index("bool profile_env_enabled() noexcept")
    pool_slice = ev_src[start:end]
    assert "kMinStandby = 16" in pool_slice
    assert "class ScopedForkDagSlot" in pool_slice
    assert "tc2::trunk::fork_pool::prewarm(dev, tc2::trunk::fork_pool::kMinStandby)" in ev_src

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "fork_pool_test.cpp"
        bin_p = td_p / "fork_pool_test"
        src.write_text(
            r"""
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
using Tc2StreamHandle = void*;
constexpr int cudaSuccess = 0;
constexpr int cudaStreamNonBlocking = 1;
constexpr int cudaEventDisableTiming = 2;

static int g_stream_creates = 0;
static int g_event_creates = 0;

struct UniqueCudaStream {
  void* p = nullptr;
  void reset(void* q) noexcept { p = q; }
  static cudaError_t create(UniqueCudaStream* out, int) noexcept {
    ++g_stream_creates;
    out->p = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000 + g_stream_creates));
    return cudaSuccess;
  }
};
struct UniqueCudaEvent {
  void* p = nullptr;
  static cudaError_t create(UniqueCudaEvent* out, int) noexcept {
    ++g_event_creates;
    out->p = reinterpret_cast<void*>(static_cast<uintptr_t>(0x2000 + g_event_creates));
    return cudaSuccess;
  }
};
cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) noexcept { *lo = 0; *hi = 0; return cudaSuccess; }
cudaError_t cudaStreamCreateWithPriority(cudaStream_t*, int, int) noexcept { return 1; }
inline bool aux_low_prio_enabled() noexcept { return false; }

"""
            + pool_slice
            + r"""

int main() {
  assert(fork_pool::prewarm(0, fork_pool::kMinStandby));
  assert(g_stream_creates == 16);
  assert(g_event_creates == 32);

  // Rotate across 32 distinct caller_stream handles while capturing=true: zero new streams created!
  for (uintptr_t sid = 1; sid <= 32; ++sid) {
    auto slot = acquire_fork_dag_slot(0, reinterpret_cast<Tc2StreamHandle>(sid), /*capturing=*/true);
    assert(slot && slot->ready.load(std::memory_order_acquire));
  }
  assert(g_stream_creates == 16);

  // Hold all 16 slots concurrently: 17th fails closed under capturing=true, grows under capturing=false.
  std::vector<ScopedForkDagSlot> held;
  for (size_t i = 0; i < 16; ++i) {
    auto s = acquire_fork_dag_slot(0, reinterpret_cast<Tc2StreamHandle>(i + 100), /*capturing=*/true);
    assert(s);
    held.push_back(std::move(s));
  }
  {
    auto extra_cap = acquire_fork_dag_slot(0, reinterpret_cast<Tc2StreamHandle>(999), /*capturing=*/true);
    assert(!extra_cap);
    assert(g_stream_creates == 16);
  }
  {
    auto extra_eager = acquire_fork_dag_slot(0, reinterpret_cast<Tc2StreamHandle>(999), /*capturing=*/false);
    assert(extra_eager && extra_eager->ready.load(std::memory_order_acquire));
    assert(g_stream_creates == 17);
  }
  // Returning extra_eager makes it immediately reusable even when capturing=true.
  {
    auto reuse = acquire_fork_dag_slot(0, reinterpret_cast<Tc2StreamHandle>(1000), /*capturing=*/true);
    assert(reuse);
    assert(g_stream_creates == 17);
  }
  held.clear();
  std::puts("FORK_POOL_OK");
  return 0;
}
""",
            encoding="utf-8",
        )
        out = _compile_and_run(
            ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(bin_p)],
            bin_p,
        )
        assert "FORK_POOL_OK" in out


def test_ipa_ops_mps_5d_flatten_and_ipa_fwd_grad_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.metal import _mps_dispatch

    seen_calls: list[tuple[tuple[int, ...], bool, int, bool]] = []

    class _FakeMpsDev:
        type = "mps"

        def __eq__(self, other: object) -> bool:
            return getattr(other, "type", None) == "mps"

    fake_dev = _FakeMpsDev()

    class _FakeMpsTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.device = fake_dev
            self.dtype = t.dtype
            self.ndim = t.ndim
            self.shape = t.shape

        def contiguous(self) -> "_FakeMpsTensor":
            return _FakeMpsTensor(self._t.contiguous())

        def reshape(self, *shape: int) -> "_FakeMpsTensor":
            return _FakeMpsTensor(self._t.reshape(*shape))

        def is_floating_point(self) -> bool:
            return self._t.is_floating_point()

        def to(self, dtype: Any) -> "_FakeMpsTensor":
            return _FakeMpsTensor(self._t.to(dtype))

        def __gt__(self, other: object) -> "_FakeMpsTensor":
            rhs = other._t if isinstance(other, _FakeMpsTensor) else other
            return _FakeMpsTensor(self._t > rhs)

        def __and__(self, other: object) -> "_FakeMpsTensor":
            rhs = other._t if isinstance(other, _FakeMpsTensor) else other
            return _FakeMpsTensor(self._t & rhs)

    def _fake_ipa_fwd_v2_native(
        qs, ks, vs, *, q_pts=None, k_pts=None, v_pts=None, rot=None, trans=None,
        head_w=None, pair_bias=None, z=None, mask=None,
        flags=0, s_sc=0.0, s_pt=0.0, s_pr=0.0, eps=1e-8, write_lse=False,
    ):
        del q_pts, k_pts, rot, trans, head_w, pair_bias, mask, s_sc, s_pt, s_pr, eps
        seen_calls.append((tuple(qs.shape), z is not None, int(flags), bool(write_lse)))
        b_flat, n, h, c_v = qs.shape
        n_vp = v_pts.shape[-2] if v_pts is not None else 0
        out_s = _FakeMpsTensor(torch.zeros((b_flat, n, h, c_v), dtype=torch.float32))
        out_pl = _FakeMpsTensor(torch.zeros((b_flat, n, h, n_vp, 3), dtype=torch.float32))
        out_pn = _FakeMpsTensor(torch.zeros((b_flat, n, h, n_vp), dtype=torch.float32))
        c_z = z.shape[-1] if z is not None else 0
        out_p = _FakeMpsTensor(torch.zeros((b_flat, n, h, c_z), dtype=torch.float32)) if z is not None else None
        return (out_s, out_pl, out_pn, out_p, None)

    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    monkeypatch.setattr(
        _mps_dispatch,
        "_get_ext",
        lambda **_kw: types.SimpleNamespace(ipa_fwd_v2=object(), ipa_bwd_v2=object()),
    )
    monkeypatch.setattr(_mps_dispatch, "ipa_fwd_v2_native", _fake_ipa_fwd_v2_native)
    monkeypatch.setattr(torch, "Tensor", _FakeMpsTensor)

    # Restore real torch.Tensor for allocation via tensor_ctor captured before patch.
    real_tensor_cls = type(torch.zeros(1))
    monkeypatch.setattr(torch, "Tensor", real_tensor_cls)

    lead = (2, 3)
    n, h, c_h, n_qp, n_vp, c_z = 4, 2, 8, 2, 1, 6
    qs = _FakeMpsTensor(torch.randn(*lead, n, h, c_h))
    ks = _FakeMpsTensor(torch.randn(*lead, n, h, c_h))
    vs = _FakeMpsTensor(torch.randn(*lead, n, h, c_h))
    qp = _FakeMpsTensor(torch.randn(*lead, n, h, n_qp, 3))
    kp = _FakeMpsTensor(torch.randn(*lead, n, h, n_qp, 3))
    vp = _FakeMpsTensor(torch.randn(*lead, n, h, n_vp, 3))
    rot = _FakeMpsTensor(torch.randn(*lead, n, 3, 3))
    trans = _FakeMpsTensor(torch.randn(*lead, n, 3))
    hw = _FakeMpsTensor(torch.randn(h))
    pb = _FakeMpsTensor(torch.randn(*lead, n, n, h))
    z = _FakeMpsTensor(torch.randn(*lead, n, n, c_z))
    mask = _FakeMpsTensor(torch.ones(*lead, n))

    # Temporarily match isinstance(t, torch.Tensor) inside _unflat.
    class _DualMeta(type):
        def __instancecheck__(cls, inst: object) -> bool:
            return isinstance(inst, (real_tensor_cls, _FakeMpsTensor))

    class _AnyTensor(metaclass=_DualMeta):
        pass

    orig_req = afm_ipa._require_torch
    real_isfinite = torch.isfinite
    fake_torch_mod = types.SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        float16=torch.float16,
        bool=torch.bool,
        isfinite=lambda x: _FakeMpsTensor(real_isfinite(x._t)) if isinstance(x, _FakeMpsTensor) else real_isfinite(x),
        Tensor=_AnyTensor,
        is_grad_enabled=torch.is_grad_enabled,
    )
    monkeypatch.setattr(afm_ipa, "_require_torch", lambda: fake_torch_mod)
    res = afm_ipa._try_native_ipa_fwd(
        qs, ks, vs, qp, kp, vp, rot, trans, hw, pb, z, mask,
        logit_scale_scalar=1.0, logit_scale_point=1.0, logit_scale_pair=1.0,
        raw_head_weights=False, eps=1e-8, allow_mps=True,
    )
    monkeypatch.setattr(afm_ipa, "_require_torch", orig_req)
    expected_flags = (
        _mps_dispatch.IPA_V2_FLAG_HAS_PAIR_BIAS
        | _mps_dispatch.IPA_V2_FLAG_HAS_PAIR_VAL
        | _mps_dispatch.IPA_V2_FLAG_HAS_MASK
    )
    assert seen_calls == [((6, n, h, c_h), True, expected_flags, False)]
    assert res is not None and len(res) == 8
    assert res[0] == "mps_v2"
    assert res[1] == expected_flags
    assert res[2] is not None and res[2].dtype == torch.float32 and tuple(res[2].shape) == (6, n)
    assert tuple(res[3].shape) == (2, 3, n, h, c_h)
    assert tuple(res[4].shape) == (2, 3, n, h, n_vp, 3)
    assert tuple(res[5].shape) == (2, 3, n, h, n_vp)
    assert tuple(res[6].shape) == (2, 3, n, h, c_z)
    assert res[7] is None

    # ipa_fwd() must pass allow_mps=False when grad is enabled & any input requires_grad.
    allow_flags: list[bool] = []
    monkeypatch.setattr(
        afm_ipa,
        "_try_native_ipa_fwd",
        lambda *_a, **kw: (allow_flags.append(bool(kw.get("allow_mps", True))), None)[1],
    )
    q_c = torch.randn(1, 3, 2, 4, requires_grad=True)
    k_c = torch.randn(1, 3, 2, 4)
    v_c = torch.randn(1, 3, 2, 4)
    qp_c = torch.randn(1, 3, 2, 1, 3)
    kp_c = torch.randn(1, 3, 2, 1, 3)
    vp_c = torch.randn(1, 3, 2, 1, 3)
    rot_c = torch.eye(3).view(1, 1, 3, 3).expand(1, 3, 3, 3).clone()
    tr_c = torch.zeros(1, 3, 3)
    hw_c = torch.zeros(2)
    with torch.enable_grad():
        afm_ipa.ipa_fwd(q_c, k_c, v_c, qp_c, kp_c, vp_c, rot_c, tr_c, hw_c)
    with torch.no_grad():
        afm_ipa.ipa_fwd(q_c, k_c, v_c, qp_c, kp_c, vp_c, rot_c, tr_c, hw_c)
    assert allow_flags == [False, True]


def test_convert_and_mps_guards_recycles_extra_bias_and_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.metal import _mps_dispatch

    conv_src = (ROOT / "python/ariax_formers/torch/convert.py").read_text(encoding="utf-8")
    assert "_logger.debug(" not in conv_src
    assert conv_src.count("logger.debug(") >= 3

    # ESMFold2 recycle check must execute before non-CUDA device dispatch.
    pos_rec = conv_src.index("inputs[\"_n_passes\"] = int(n_passes)")
    pos_nc = conv_src.index("elif z.device.type in (\"xla\", \"mps\"):")
    assert pos_rec < pos_nc

    conv_mod = importlib.import_module("ariax_formers.torch.convert")
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    monkeypatch.setattr(_mps_dispatch, "check_memory_fit", lambda _b: {"fits": True})
    fake_state = types.SimpleNamespace(desc=object(), extractor=lambda _m: {"w": 1})
    fake_pt = types.SimpleNamespace(device=torch.device("mps"), numel=lambda: 1, element_size=lambda: 4)

    for bias_key in ("extra_attn_bias", "extra_single_attn_bias"):
        handled, out, reason = conv_mod._try_non_cuda_device_dispatch(
            fake_state,
            "pairformer",
            torch.nn.Identity().eval(),
            {"z": torch.zeros(1), bias_key: torch.zeros(1)},
            primary_t=fake_pt,
            grad_on=False,
        )
        assert not handled and out is None and reason == "mps_extra_attn_bias_unsupported"

    # The converter chains single-pass calls while the native stack stays single-pass.
    def _run_pass(_desc, _kind, _mod, inputs):
        assert inputs["_n_passes"] == 1
        return inputs["z"] + 1

    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _run_pass)
    handled_r, out_r, reason_r = conv_mod._try_non_cuda_device_dispatch(
        fake_state,
        "esmfold2",
        torch.nn.Identity().eval(),
        {"z": torch.zeros(1), "_n_passes": 2},
        primary_t=fake_pt,
        grad_on=False,
    )
    assert handled_r and reason_r == "ok"
    assert out_r.item() == 2

    # Direct defense-in-depth guards in _mps_dispatch._dispatch_coarse_stack.
    assert _mps_dispatch._dispatch_coarse_stack(
        fake_state.desc, "pairformer", torch.nn.Identity().eval(),
        {"z": torch.zeros(1), "extra_attn_bias": torch.zeros(1)},
        state=fake_state, weights={"w": 1},
    ) is None
    assert _mps_dispatch._dispatch_coarse_stack(
        fake_state.desc, "esmfold2", torch.nn.Identity().eval(),
        {"z": torch.zeros(1), "_n_passes": 2},
        state=fake_state, weights={"w": 1},
    ) is None


def test_diffusion_graph_callable_identity_and_rollout_stream_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = torch.tensor([1.0, 2.0, 3.0])

    # Distinct lambdas produce distinct build_key() keys and never collide in run_step() or fast-path.
    fn_add = lambda t: t + 1.0  # noqa: E731
    fn_mul = lambda t: t * 2.0  # noqa: E731
    class _FakeCapGraph:
        def __init__(self, fn: Any, dyn_bufs: tuple[Any, ...], kw: dict[str, Any], out: Any) -> None:
            self._fn = fn
            self._dyn_bufs = dyn_bufs
            self._kw = kw
            self._out = out
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            nxt = self._fn(*self._dyn_bufs, **self._kw)
            if isinstance(self._out, torch.Tensor) and isinstance(nxt, torch.Tensor):
                self._out.copy_(nxt)

        def reset(self) -> None:
            pass

    def _cap_step(fn: Any, dyn_bufs: tuple[Any, ...], kw: dict[str, Any], _warmup: int):
        out = fn(*dyn_bufs, **kw)
        return _FakeCapGraph(fn, dyn_bufs, kw, out), out

    runner = afm_dg.DiffusionGraphRunner(capture_backend=_cap_step)
    k_add = runner.build_key((x,), step_fn=fn_add)
    k_mul = runner.build_key((x,), step_fn=fn_mul)
    assert k_add != k_mul

    runner.begin_sample_rollout()
    try:
        with torch.no_grad():
            y1 = runner.run_step(fn_add, (x,))
            y2 = runner.run_step(fn_mul, (x,))
            assert torch.equal(y1, x + 1.0)
            assert torch.equal(y2, x * 2.0)
            assert runner.stats()["captures"] == 2

            # Fresh closures with the SAME __code__ object MUST hit the same cache entry!
            def _make_plugin_closure():
                def _step(t: torch.Tensor) -> torch.Tensor:
                    return t + 10.0
                return _step

            c1 = _make_plugin_closure()
            c2 = _make_plugin_closure()
            assert c1 is not c2 and c1.__code__ is c2.__code__
            assert runner.build_key((x,), step_fn=c1) == runner.build_key((x,), step_fn=c2)
            r1 = runner.run_step(c1, (x,))
            r2 = runner.run_step(c2, (x,))
            assert torch.equal(r1, x + 10.0)
            assert torch.equal(r2, x + 10.0)
            st = runner.stats()
            assert st["captures"] == 3
            assert st["rollout_fast_hits"] >= 1
    finally:
        runner.end_sample_rollout()

    # MultiStepRolloutGraph keys cache entries by current CUDA stream and syncs completion events.
    ev_log: list[str] = []

    class _FakeStream:
        def __init__(self, sid: int) -> None:
            self.cuda_stream = sid

        def wait_event(self, _ev: Any) -> None:
            ev_log.append(f"wait:{self.cuda_stream}")

    class _FakeEvent:
        def record(self, stream: Any) -> None:
            ev_log.append(f"record:{stream.cuda_stream}")

        def synchronize(self) -> None:
            ev_log.append("sync")

    cur_sid = {"v": 101}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: _FakeStream(cur_sid["v"]))
    monkeypatch.setattr(torch.cuda, "Event", lambda: _FakeEvent())

    class _FakeCudaInit:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.is_cuda = True
            self.requires_grad = False
            self.device = torch.device("cpu")
            self.dtype = t.dtype
            self.shape = t.shape
            self.stride = t.stride
            self.is_contiguous = t.is_contiguous
            self.ndim = t.ndim

        def detach(self) -> "_FakeCudaInit":
            return _FakeCudaInit(self._t.detach())

        def clone(self) -> "_FakeCudaInit":
            return _FakeCudaInit(self._t.clone())

        def copy_(self, src: Any) -> None:
            self._t.copy_(src._t if isinstance(src, _FakeCudaInit) else src)

        def __add__(self, val: float) -> "_FakeCudaInit":
            return _FakeCudaInit(self._t + val)

    rg = afm_dg.MultiStepRolloutGraph(
        rollout_steps=2,
        capture_backend=lambda body, *_a: (_FakeCapGraph(body, (), {}, None), body()),
    )
    step = lambda t: t + 1.0  # noqa: E731
    with torch.no_grad():
        cur_sid["v"] = 101
        rg.run_rollout(step, _FakeCudaInit(torch.zeros(2)), total_steps=2)
        cur_sid["v"] = 202
        rg.run_rollout(step, _FakeCudaInit(torch.zeros(2)), total_steps=2)
    assert rg.stats()["captures"] == 2
    assert rg.stats()["entries"] == 2
    assert "wait:101" in ev_log and "record:101" in ev_log
    assert "wait:202" in ev_log and "record:202" in ev_log
    rg.reset()
    assert ev_log.count("sync") == 2


def test_v100_final_polish_convert_fast_mode_esmc_export_and_swa_qknorm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ariax_formers.torch as afm_torch
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    # N3: esmc_bwd re-exported cleanly at ariax_formers.torch top level.
    assert "esmc_bwd" in afm_torch.__all__
    assert afm_torch.esmc_bwd is afm_ops.esmc_bwd

    # D2: convert(..., mode="auto") honors AFM_PRECISION=fast when allow_fp8=True.
    monkeypatch.setattr(conv_mod, "configured_precision", lambda: "fast")
    monkeypatch.setattr(conv_mod, "detect_cuda_arch_id", lambda: 120)
    assert conv_mod._resolve_mode_flags("auto", allow_fp8=True) == (int(afm_ops.OpFlag.FAST_MXFP8), False)
    assert conv_mod._resolve_mode_flags("auto", allow_fp8=False) == (0, True)

    monkeypatch.setattr(conv_mod, "detect_cuda_arch_id", lambda: 90)
    assert conv_mod._resolve_mode_flags("auto", allow_fp8=True) == (int(afm_ops.OpFlag.FAST_FP8_F16), False)

    monkeypatch.setattr(conv_mod, "detect_cuda_arch_id", lambda: 80)
    assert conv_mod._resolve_mode_flags("auto", allow_fp8=True) == (0, True)

    monkeypatch.setattr(conv_mod, "configured_precision", lambda: "exact")
    monkeypatch.setattr(conv_mod, "detect_cuda_arch_id", lambda: 120)
    assert conv_mod._resolve_mode_flags("auto", allow_fp8=True) == (0, True)

    # N2: SWA RoPE slab normalization preserves kAfmOpDiffQkNorm.
    bridge_src = (ROOT / "csrc" / "torch_ext" / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    idx = bridge_src.index("kKeepSwaSlabFlags")
    assert "kAfmOpDiffQkNorm" in bridge_src[idx : idx + 240]
