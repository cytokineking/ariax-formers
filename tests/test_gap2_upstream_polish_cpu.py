# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Regression tests for Gap-2 real-upstream & production polish fixes (CPU).

Covers:
  1. Real Protenix v1 (C_z=128) & v2 (C_z=256, hidden_scale_up=True) detection,
     weight extraction, non-zero-weight parity, c_z_mid guard, and class-hook
     deduplication (plus confirming hidden_scale_up=False at C_z=256 fails open
     because H_tri * D_tri = 128 != 256).
  2. Boltz-2 class-level patch_boltz2() covering trunk & trunkv2
     PairformerModule / PairformerNoSeqModule with id(cls) deduplication.
  3. Capture-safe per-device fallback handle in PfScopedCublas (C++20 and C++17
     -Wall -Wextra -Werror stub test with operator new tracking).
  4. extra_msa_populated_tu.cu pwa_direct_weighted_sum_gate_kernel spill-fix
     verification (zero runtime division, zero local arrays, 5-arch C++20
     -Werror header compile, and pow2 + non-pow2 head-mapping parity).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core.paths import csrc_root
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import protenix as protenix_plugin
from ariax_formers.torch.ops import ModelKind
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


def _available_cxx_compilers() -> list[str]:
    found: list[str] = []
    for name in ("clang++", "g++-16"):
        p = shutil.which(name)
        if p:
            found.append(p)
    if not found:
        fb = shutil.which("g++")
        if fb:
            found.append(fb)
    assert found, "Need at least one C++ host compiler"
    return found


def _load_real_protenix_pairformer(monkeypatch: pytest.MonkeyPatch):
    px_env = os.environ.get("AFM_TEST_PROTENIX_ROOT") or ""
    px_root = Path(px_env) if px_env else None
    if px_root is None or not (px_root / "protenix" / "model" / "modules" / "pairformer.py").is_file():
        pytest.skip("Optional Protenix checkout not available (set AFM_TEST_PROTENIX_ROOT)")

    # Isolate minimal stubs only for optional non-trunk deps (rdkit/scipy/optree/fused_ops).
    for mod_name in (
        "protenix.data",
        "protenix.data.constants",
        "protenix.model.modules.fused_ops",
        "scipy",
        "scipy.stats",
        "scipy.spatial",
        "scipy.spatial.transform",
        "optree",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, mod_name, m)

    if not hasattr(sys.modules["protenix.data.constants"], "STD_RESIDUES_WITH_GAP"):
        monkeypatch.setattr(sys.modules["protenix.data.constants"], "STD_RESIDUES_WITH_GAP", {}, raising=False)
    if not hasattr(sys.modules["protenix.model.modules.fused_ops"], "dropout_add_rowwise"):
        monkeypatch.setattr(
            sys.modules["protenix.model.modules.fused_ops"],
            "dropout_add_rowwise",
            lambda x, y, _p, _tr: x + y,
            raising=False,
        )
    if not hasattr(sys.modules["scipy.stats"], "truncnorm"):
        class _TruncNormStub:
            @staticmethod
            def rvs(a, b, loc=0.0, scale=1.0, size=()):
                sh = (size,) if isinstance(size, int) else size
                return np.clip(np.random.randn(*sh), a, b) * scale + loc

            @staticmethod
            def std(a, b, loc=0.0, scale=1.0):
                _ = (a, b, loc, scale)
                return 0.87962566103423978

        monkeypatch.setattr(sys.modules["scipy.stats"], "truncnorm", _TruncNormStub, raising=False)
        monkeypatch.setattr(sys.modules["scipy"], "stats", sys.modules["scipy.stats"], raising=False)
    if not hasattr(sys.modules["scipy.spatial.transform"], "Rotation"):
        monkeypatch.setattr(sys.modules["scipy.spatial.transform"], "Rotation", object, raising=False)
        monkeypatch.setattr(sys.modules["scipy.spatial"], "transform", sys.modules["scipy.spatial.transform"], raising=False)
        monkeypatch.setattr(sys.modules["scipy"], "spatial", sys.modules["scipy.spatial"], raising=False)

    monkeypatch.syspath_prepend(str(px_root))
    from protenix.model.modules.pairformer import PairformerStack

    return PairformerStack


# ---------------------------------------------------------------------------
# 1. Real Protenix v1 (C_z=128) & v2 (C_z=256, hidden_scale_up=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("c_z", "hidden_scale_up", "expected_variant", "expected_kind", "expected_h_tri"),
    [
        (128, False, "v1", int(ModelKind.PROTENIX_V1), 4),
        (256, True, "v2", int(ModelKind.PROTENIX_V2), 8),
    ],
)
def test_real_protenix_v1_v2_nonzero_weight_parity(
    monkeypatch: pytest.MonkeyPatch,
    c_z: int,
    hidden_scale_up: bool,
    expected_variant: str,
    expected_kind: int,
    expected_h_tri: int,
):
    PairformerStack = _load_real_protenix_pairformer(monkeypatch)
    mod = PairformerStack(
        n_blocks=2,
        n_heads=16,
        c_z=c_z,
        c_s=384,
        blocks_per_ckpt=None,
        hidden_scale_up=hidden_scale_up,
    ).eval()
    # Replace zero-init output projections with deterministic non-zero weights so parity is non-trivial.
    g = torch.Generator().manual_seed(101 + c_z)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if p.ndim == 2:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
            elif p.ndim == 1 and "bias" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            elif p.ndim == 1 and "weight" in name:
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.02)
            p.requires_grad_(False)

    spec = protenix_plugin.detect_protenix_module(mod)
    assert spec is not None
    assert spec.kind == "pairformer"
    assert spec.variant == expected_variant
    assert spec.model_kind == expected_kind
    assert spec.c_z == c_z
    assert spec.c_z_mid == c_z
    assert spec.h_tri == expected_h_tri
    assert spec.d_tri == 32
    assert spec.trans_factor == 4

    s = torch.randn(4, 384, generator=g) * 0.2
    z = torch.randn(4, 4, c_z, generator=g) * 0.2
    pm = torch.ones(4, 4)
    ref_s, ref_z = mod(s, z, pair_mask=pm)

    cache = TorchWeightSlabCache()
    res = protenix_plugin.patch_module(mod, cache=cache)
    assert res.active is True
    assert res.reason == f"patched_{expected_variant}_pairformer"
    try:
        got_s, got_z = mod(s, z, pair_mask=pm)
        assert float((got_s - ref_s).abs().max().item()) > 0.0 or float(ref_s.norm().item()) > 0.0
        s_rel = float((got_s - ref_s).norm().item()) / (float(ref_s.norm().item()) + 1e-12)
        z_rel = float((got_z - ref_z).norm().item()) / (float(ref_z.norm().item()) + 1e-12)
        assert s_rel < 1e-5, s_rel
        assert z_rel < 1e-5, z_rel
        # Also verify non-trivial delta relative to inputs (proves output projections are NOT zero-init).
        assert float((ref_s - s).norm().item()) > 1e-2
        assert float((ref_z - z).norm().item()) > 1e-2
    finally:
        protenix_plugin.unpatch_module(mod)


def test_real_protenix_v2_without_hidden_scale_up_and_bad_cz_mid_fail_open(monkeypatch: pytest.MonkeyPatch):
    PairformerStack = _load_real_protenix_pairformer(monkeypatch)
    # Gate 5 repro omitted hidden_scale_up=True: c_z=256, c_z_mid=128, h_tri=4, d_tri=32.
    # Engine strictly enforces H_tri * D_tri == C_z, so detect_protenix_module MUST return None.
    mod_no_scale = PairformerStack(
        n_blocks=1, n_heads=16, c_z=256, c_s=384, blocks_per_ckpt=None, hidden_scale_up=False
    ).eval()
    assert protenix_plugin.detect_protenix_module(mod_no_scale) is None

    # Unsupported c_z_mid (e.g., 96) with v2 h_tri=8, d_tri=32 must also fail open cleanly.
    mod_bad_mid = PairformerStack(
        n_blocks=1, n_heads=16, c_z=256, c_s=384, blocks_per_ckpt=None, hidden_scale_up=True
    ).eval()
    mod_bad_mid.blocks[0].tri_mul_out.linear_z = nn.Linear(96, 256, bias=False)
    assert protenix_plugin.detect_protenix_module(mod_bad_mid) is None


def test_protenix_plugin_deduplicates_aliased_msa_class(monkeypatch: pytest.MonkeyPatch):
    class _PF:
        def forward(self, s, z, pair_mask=None):
            return s, z

    class _MSA:
        def forward(self, m, z):
            return m, z

    orig_msa_fwd = _MSA.forward
    pf_mod = types.ModuleType("protenix.model.modules.pairformer")
    pf_mod.PairformerStack = _PF
    pf_mod.MSAModule = _MSA
    msa_mod = types.ModuleType("protenix.model.modules.msa")
    msa_mod.MSAModule = _MSA  # Exact alias to pairformer.MSAModule

    monkeypatch.setitem(sys.modules, "protenix.model.modules.pairformer", pf_mod)
    monkeypatch.setitem(sys.modules, "protenix.model.modules.msa", msa_mod)

    protenix_plugin.unpatch_protenix()
    res = protenix_plugin.patch_protenix()
    try:
        assert res.active is True
        assert res.patched_symbols == (
            "protenix.model.modules.pairformer.PairformerStack.forward",
            "protenix.model.modules.pairformer.MSAModule.forward",
        )
        assert _MSA.forward.__wrapped__ is orig_msa_fwd  # type: ignore[attr-defined]
    finally:
        protenix_plugin.unpatch_protenix()
    assert _MSA.forward is orig_msa_fwd


# ---------------------------------------------------------------------------
# 2. Boltz-2 class-level patch_boltz2() trunk & trunkv2 hooks + deduplication
# ---------------------------------------------------------------------------


def test_boltz2_class_hooks_patch_trunk_and_trunkv2_with_dedup(monkeypatch: pytest.MonkeyPatch):
    class _LayersPF:
        def forward(self, s, z, mask=None, pair_mask=None):
            return s, z

    class _LayersPFNoSeq:
        def forward(self, z, pair_mask=None):
            return z

    class _TrunkPF:
        def forward(self, s, z, mask=None, pair_mask=None):
            return s, z

    class _TrunkPFNoSeq:
        def forward(self, z, pair_mask=None):
            return z

    class _TrunkMSA:
        def forward(self, z, m, msa_mask=None, pair_mask=None):
            return z, m

    class _TrunkV2MSA:
        def forward(self, z, m, msa_mask=None, pair_mask=None):
            return z, m

    orig_fwds = {
        cls: cls.forward
        for cls in (_LayersPF, _LayersPFNoSeq, _TrunkPF, _TrunkPFNoSeq, _TrunkMSA, _TrunkV2MSA)
    }

    layers_mod = types.ModuleType("boltz.model.layers.pairformer")
    layers_mod.PairformerModule = _LayersPF
    layers_mod.PairformerNoSeqModule = _LayersPFNoSeq

    trunk_mod = types.ModuleType("boltz.model.modules.trunk")
    trunk_mod.PairformerModule = _TrunkPF          # Distinct class (matches boltz_ph!)
    trunk_mod.PairformerNoSeqModule = _TrunkPFNoSeq
    trunk_mod.MSAModule = _TrunkMSA

    trunkv2_mod = types.ModuleType("boltz.model.modules.trunkv2")
    trunkv2_mod.PairformerModule = _LayersPF       # Aliased to layers.pairformer (must dedup!)
    trunkv2_mod.PairformerNoSeqModule = _LayersPFNoSeq
    trunkv2_mod.MSAModule = _TrunkV2MSA

    monkeypatch.setitem(sys.modules, "boltz.model.layers.pairformer", layers_mod)
    monkeypatch.setitem(sys.modules, "boltz.model.modules.trunk", trunk_mod)
    monkeypatch.setitem(sys.modules, "boltz.model.modules.trunkv2", trunkv2_mod)

    boltz2_plugin.unpatch_boltz2()
    res = boltz2_plugin.patch_boltz2()
    try:
        assert res.active is True
        assert res.patched_symbols == (
            "boltz.model.layers.pairformer.PairformerModule.forward",
            "boltz.model.layers.pairformer.PairformerNoSeqModule.forward",
            "boltz.model.modules.trunk.PairformerModule.forward",
            "boltz.model.modules.trunk.PairformerNoSeqModule.forward",
            "boltz.model.modules.trunkv2.MSAModule.forward",
            "boltz.model.modules.trunk.MSAModule.forward",
        )
        # Every patched class must wrap the original directly (never double-wrapped!).
        for cls, orig_fn in orig_fwds.items():
            assert cls.forward is not orig_fn
            assert cls.forward.__wrapped__ is orig_fn  # type: ignore[attr-defined]
    finally:
        boltz2_plugin.unpatch_boltz2()
    for cls, orig_fn in orig_fwds.items():
        assert cls.forward is orig_fn


# ---------------------------------------------------------------------------
# 3. Capture-safe per-device fallback handle in PfScopedCublas
# ---------------------------------------------------------------------------


def test_pf_scoped_cublas_capture_fallback_cxx20_zero_alloc_zero_create(tmp_path: Path):
    root = csrc_root()
    abi_dir = root / "core" / "abi"
    common_dir = root / "core" / "kernels" / "common"
    stub_dir = tmp_path / "cublas_stub"
    stub_dir.mkdir()

    (stub_dir / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\nstruct __nv_bfloat16 { uint16_t raw; };\n",
        encoding="utf-8",
    )
    (stub_dir / "cuda_runtime.h").write_text(
        r"""#pragma once
#include <atomic>
#include <cstdint>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef int cudaStreamCaptureStatus;
enum {
  cudaSuccess = 0,
  cudaStreamCaptureStatusNone = 0,
  cudaStreamCaptureStatusActive = 1,
  cudaStreamCaptureStatusInvalidated = 2
};
inline std::atomic<int> g_stream_capture_status{0};
inline std::atomic<int> g_capture_query_err{0};
inline cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* st) {
  if (g_capture_query_err.load() != 0) return 1;
  // Encode capture status by stream pointer tag (bit 0 = 1 -> capturing) OR global flag.
  const uintptr_t p = reinterpret_cast<uintptr_t>(s);
  if (st) {
    *st = ((p & 1ULL) != 0ULL) ? cudaStreamCaptureStatusActive : g_stream_capture_status.load();
  }
  return cudaSuccess;
}
""",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        r"""#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_STATUS_EXECUTION_FAILED = 13,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
inline std::atomic<int> g_cublas_create_calls{0};
inline std::atomic<int> g_set_stream_calls{0};
inline std::atomic<int> g_set_ws_calls{0};
inline std::atomic<int> g_fail_set_stream{0};
inline std::atomic<int> g_fail_set_ws{0};
inline std::atomic<uintptr_t> g_last_handle{0};
inline std::atomic<uintptr_t> g_last_stream{0};
inline std::atomic<uintptr_t> g_last_ws{0};
inline std::atomic<size_t> g_last_ws_bytes{0};
inline std::atomic<uintptr_t> g_next_handle_id{0x1000};
struct StubHandleState {
  uintptr_t handle = 0;
  uintptr_t stream = 0;
  uintptr_t ws = 0;
  size_t ws_bytes = 0;
};
inline StubHandleState g_handle_states[64]{};
inline StubHandleState* stub_find_state(cublasHandle_t h, bool create) {
  const uintptr_t hv = reinterpret_cast<uintptr_t>(h);
  for (auto& st : g_handle_states) {
    if (st.handle == hv) return &st;
  }
  if (create) {
    for (auto& st : g_handle_states) {
      if (st.handle == 0) {
        st.handle = hv;
        return &st;
      }
    }
  }
  return nullptr;
}
inline uintptr_t stub_handle_ws(cublasHandle_t h) {
  StubHandleState* st = stub_find_state(h, false);
  return st ? st->ws : 0;
}
inline size_t stub_handle_ws_bytes(cublasHandle_t h) {
  StubHandleState* st = stub_find_state(h, false);
  return st ? st->ws_bytes : 0;
}

inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
  g_cublas_create_calls.fetch_add(1);
  *h = reinterpret_cast<cublasHandle_t>(g_next_handle_id.fetch_add(0x100));
  (void)stub_find_state(*h, true);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t h, void* s) {
  g_set_stream_calls.fetch_add(1);
  if (g_fail_set_stream.load() != 0) return CUBLAS_STATUS_EXECUTION_FAILED;
  // Real NVIDIA cuBLAS unconditionally resets handle workspace to the default pool on cublasSetStream().
  if (StubHandleState* st = stub_find_state(h, true)) {
    st->stream = reinterpret_cast<uintptr_t>(s);
    st->ws = 0;
    st->ws_bytes = 0;
  }
  g_last_handle.store(reinterpret_cast<uintptr_t>(h));
  g_last_stream.store(reinterpret_cast<uintptr_t>(s));
  g_last_ws.store(0);
  g_last_ws_bytes.store(0);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t h, void* ws, size_t n) {
  g_set_ws_calls.fetch_add(1);
  if (g_fail_set_ws.load() != 0) return CUBLAS_STATUS_EXECUTION_FAILED;
  if (StubHandleState* st = stub_find_state(h, true)) {
    st->ws = reinterpret_cast<uintptr_t>(ws);
    st->ws_bytes = n;
  }
  g_last_handle.store(reinterpret_cast<uintptr_t>(h));
  g_last_ws.store(reinterpret_cast<uintptr_t>(ws));
  g_last_ws_bytes.store(n);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    int, int) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )

    test_cpp = tmp_path / "test_cublas_fallback.cpp"
    test_cpp.write_text(
        r"""#include <atomic>
#include <cassert>
#include <cstdlib>
#include <new>
#include <thread>
#define TC2_HAS_CUDA 1
#include "pair_swiglu.cuh"

static std::atomic<int> g_new_calls{0};
static std::atomic<bool> g_track_new{false};

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_track_new.load(std::memory_order_relaxed)) {
    g_new_calls.fetch_add(1, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  using ariax_formers::pf::PfScopedCublas;
  alignas(256) uint8_t wsA[64];
  alignas(256) uint8_t wsB[64];
  alignas(256) uint8_t wsC[64];
  constexpr uint64_t kWsBytes = AFM_PF_CUBLAS_WS_BYTES;

  auto sA = reinterpret_cast<cudaStream_t>(0x1000);  // non-capturing
  auto sB = reinterpret_cast<cudaStream_t>(0x2001);  // capturing (tag bit 0 == 1)
  auto sC = reinterpret_cast<cudaStream_t>(0x3001);  // capturing (brand-new stream C)
  auto sD = reinterpret_cast<cudaStream_t>(0x4001);  // capturing (concurrent test)

  // 1. Cold capture on unwarmed device 1 MUST fail closed (0 creates, 0 allocs).
  g_new_calls.store(0);
  g_track_new.store(true);
  {
    PfScopedCublas cold(1, sB, wsB, kWsBytes);
    assert(!cold);
    assert(cold.get() == nullptr);
  }
  g_track_new.store(false);
  assert(g_cublas_create_calls.load() == 0);
  assert(g_new_calls.load() == 0);

  // 2. Non-capturing warmup on device 0, stream A creates stream-A handle + dev-0 fallback.
  cublasHandle_t hA = nullptr;
  {
    PfScopedCublas warm(0, sA, wsA, kWsBytes);
    assert(warm);
    hA = warm.get();
    assert(hA != nullptr);
  }
  const int creates_after_warm = g_cublas_create_calls.load();
  assert(creates_after_warm == 2);

  // 3. P1-05 regression: capture on unwarmed stream B with the SAME workspace wsA
  // used to warm stream A. Real cublasSetStream() resets the handle's workspace to
  // nullptr/0, so PfScopedCublas MUST still call cublasSetWorkspace(hB, wsA, kWsBytes).
  cublasHandle_t hB = nullptr;
  g_new_calls.store(0);
  g_set_stream_calls.store(0);
  g_set_ws_calls.store(0);
  g_track_new.store(true);
  {
    PfScopedCublas capB_same_ws(0, sB, wsA, kWsBytes);
    assert(capB_same_ws);
    hB = capB_same_ws.get();
    assert(hB != nullptr);
    assert(hB != hA);
  }
  g_track_new.store(false);
  assert(g_cublas_create_calls.load() == creates_after_warm);
  assert(g_new_calls.load() == 0);
  assert(g_set_stream_calls.load() == 1);
  assert(g_set_ws_calls.load() == 1);
  assert(g_last_stream.load() == reinterpret_cast<uintptr_t>(sB));
  assert(g_last_ws.load() == reinterpret_cast<uintptr_t>(wsA));
  assert(g_last_ws_bytes.load() == kWsBytes);
  assert(stub_handle_ws(hB) == reinterpret_cast<uintptr_t>(wsA));
  assert(stub_handle_ws_bytes(hB) == kWsBytes);
  assert(stub_handle_ws(hA) == reinterpret_cast<uintptr_t>(wsA));
  assert(stub_handle_ws_bytes(hA) == kWsBytes);

  // Repeat borrow on already-bound stream B + wsA skips redundant stream/ws calls.
  g_set_stream_calls.store(0);
  g_set_ws_calls.store(0);
  {
    PfScopedCublas capB_repeat(0, sB, wsA, kWsBytes);
    assert(capB_repeat && capB_repeat.get() == hB);
  }
  assert(g_set_stream_calls.load() == 0);
  assert(g_set_ws_calls.load() == 0);
  assert(stub_handle_ws(hB) == reinterpret_cast<uintptr_t>(wsA));

  // 4. Capture on brand-new unwarmed stream C rebinds fallback cleanly (0 creates, 0 allocs).
  g_new_calls.store(0);
  g_set_stream_calls.store(0);
  g_set_ws_calls.store(0);
  g_track_new.store(true);
  {
    PfScopedCublas capC(0, sC, wsC, kWsBytes + 256ULL);
    assert(capC);
    assert(capC.get() == hB);
  }
  g_track_new.store(false);
  assert(g_cublas_create_calls.load() == creates_after_warm);
  assert(g_new_calls.load() == 0);
  assert(g_set_stream_calls.load() == 1);
  assert(g_set_ws_calls.load() == 1);
  assert(g_last_stream.load() == reinterpret_cast<uintptr_t>(sC));
  assert(g_last_ws.load() == reinterpret_cast<uintptr_t>(wsC));
  assert(g_last_ws_bytes.load() == kWsBytes + 256ULL);
  assert(stub_handle_ws(hB) == reinterpret_cast<uintptr_t>(wsC));
  assert(stub_handle_ws_bytes(hB) == kWsBytes + 256ULL);

  // 5. Capture on already-warmed stream A reuses dedicated handle hA (0 creates, 0 allocs).
  g_stream_capture_status.store(cudaStreamCaptureStatusActive);
  g_new_calls.store(0);
  g_track_new.store(true);
  {
    PfScopedCublas capA(0, sA, wsA, kWsBytes);
    assert(capA);
    assert(capA.get() == hA);
  }
  g_track_new.store(false);
  g_stream_capture_status.store(cudaStreamCaptureStatusNone);
  assert(g_cublas_create_calls.load() == creates_after_warm);
  assert(g_new_calls.load() == 0);

  // 6. Concurrent non-capturing stream A and capturing stream D (no deadlock, zero extra creates).
  std::atomic<bool> ok1{false}, ok2{false};
  std::thread t1([&]() {
    for (int i = 0; i < 64; ++i) {
      PfScopedCublas g(0, sA, wsA, kWsBytes);
      if (!g || g.get() != hA) return;
    }
    ok1.store(true);
  });
  std::thread t2([&]() {
    for (int i = 0; i < 64; ++i) {
      PfScopedCublas g(0, sD, wsB, kWsBytes);
      if (!g || g.get() != hB) return;
    }
    ok2.store(true);
  });
  t1.join();
  t2.join();
  assert(ok1.load() && ok2.load());
  assert(g_cublas_create_calls.load() == creates_after_warm);

  // 7. Fail closed on cublasSetStream / cublasSetWorkspace / cudaStreamIsCapturing failures.
  g_fail_set_stream.store(1);
  {
    PfScopedCublas bad(0, sB, wsB, kWsBytes);
    assert(!bad);
  }
  g_fail_set_stream.store(0);
  g_fail_set_ws.store(1);
  {
    PfScopedCublas bad(0, sB, wsC, kWsBytes);
    assert(!bad);
  }
  g_fail_set_ws.store(0);
  g_capture_query_err.store(1);
  {
    PfScopedCublas bad(0, sA, wsA, kWsBytes);
    assert(!bad);
  }
  g_capture_query_err.store(0);
  // Recovery after transient errors still rebinds cleanly with zero new handles.
  {
    PfScopedCublas rec(0, sB, wsB, kWsBytes);
    assert(rec && rec.get() == hB);
    assert(stub_handle_ws(hB) == reinterpret_cast<uintptr_t>(wsB));
    assert(stub_handle_ws_bytes(hB) == kWsBytes);
  }
  assert(g_cublas_create_calls.load() == creates_after_warm);
  return 0;
}
""",
        encoding="utf-8",
    )

    for cxx in _available_cxx_compilers():
        for std in ("c++20", "c++17"):
            out_bin = tmp_path / f"cublas_fb_{Path(cxx).name}_{std}"
            cmd = [
                cxx, f"-std={std}", "-Wall", "-Wextra", "-Werror", "-O2", "-pthread",
                f"-I{abi_dir}", f"-I{common_dir}", f"-I{stub_dir}",
                str(test_cpp), "-o", str(out_bin),
            ]
            subprocess.run(cmd, check=True)
            subprocess.run([str(out_bin)], check=True)


# ---------------------------------------------------------------------------
# 4. extra_msa_populated_tu.cu spill elimination & 5-arch C++20 -Werror check
# ---------------------------------------------------------------------------


def test_extra_msa_pwa_direct_weighted_sum_spill_fix_and_5arch_cxx20(tmp_path: Path):
    root = csrc_root()
    tu_path = root / "core" / "kernels" / "common" / "extra_msa_populated_tu.cu"
    tu_src = tu_path.read_text(encoding="utf-8")

    # Isolate pwa_direct_weighted_sum_gate_kernel body (comment-safe brace scan).
    start = tu_src.find("pwa_direct_weighted_sum_gate_kernel(")
    assert start != -1, "Could not locate pwa_direct_weighted_sum_gate_kernel"
    open_brace = tu_src.find("{", tu_src.find("uint32_t D_m)", start))
    assert open_brace != -1
    depth = 0
    end_brace = -1
    for idx in range(open_brace, len(tu_src)):
        ch = tu_src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_brace = idx
                break
    assert end_brace != -1
    body = tu_src[open_brace + 1 : end_brace]
    body = re.sub(r"//.*", "", body)
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)

    # Zero runtime division/modulo operators and zero thread-local arrays (shared mem allowed).
    body_no_smem = re.sub(r"__shared__[^;]*;", "", body)
    assert "/" not in body, f"Unexpected division in pwa_direct_weighted_sum_gate_kernel: {body}"
    assert "%" not in body, f"Unexpected modulo in pwa_direct_weighted_sum_gate_kernel: {body}"
    assert not re.search(r"\b(?:float|double|bf|uint32_t|int|uint64_t)\s+\w+\s*\[", body_no_smem), (
        f"Unexpected local array in pwa_direct_weighted_sum_gate_kernel: {body}"
    )
    assert "__ffs(" in body
    assert "#pragma unroll 4" in body
    assert "vp += two_hd;" in body
    assert "__shared__ bf s_w[kPwaV2MaxHm][64];" in body

    # 5-arch C++20 -Wall -Wextra -Werror header compile (both TC2_HAS_CUDA=0 and stubbed 1).
    abi_dir = root / "core" / "abi"
    common_dir = root / "core" / "kernels" / "common"
    stub_dir = tmp_path / "cuda_stub"
    stub_dir.mkdir()
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef int cudaStreamCaptureStatus;
enum { cudaSuccess = 0, cudaStreamCaptureStatusNone = 0 };
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  if (s) *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaGetLastError(void) { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\nstruct __nv_bfloat16 { uint16_t raw; };\n",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """#pragma once
#include <stddef.h>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    int, int) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )
    probe = tmp_path / "hdr_probe.cpp"
    probe.write_text('#include "extra_msa_populated.cuh"\nint main() { return 0; }\n', encoding="utf-8")
    for cxx in _available_cxx_compilers():
        for arch in (80, 86, 89, 90, 120):
            for has_cuda in (0, 1):
                out_bin = tmp_path / f"extra_hdr_{Path(cxx).name}_{arch}_{has_cuda}"
                cmd = [
                    cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
                    f"-DTC2_ARCH_ID={arch}",
                    f"-I{abi_dir}", f"-I{common_dir}",
                ]
                if has_cuda:
                    cmd += [f"-I{stub_dir}", "-DTC2_HAS_CUDA=1"]
                cmd += [str(probe), "-o", str(out_bin)]
                subprocess.run(cmd, check=True)

    # Exact math check for pow2 + non-pow2 D_m head-mapping & NaN-safe tiled accumulation.
    torch.manual_seed(13)
    for H_m, D_m, L, R in (
        (8, 8, 65, 3),    # pow2, tail tile
        (8, 32, 64, 2),   # pow2, exact full tile (nj == 64)
        (4, 1, 130, 2),   # pow2 D_m == 1
        (6, 3, 66, 2),    # non-pow2 D_m == 3
        (5, 7, 17, 2),    # non-pow2 D_m == 7
        (3, 12, 63, 2),   # non-pow2 D_m == 12
    ):
        HD = H_m * D_m
        w = torch.randn(H_m, L, L, dtype=torch.bfloat16)
        vg = torch.randn(R, L, 2 * HD, dtype=torch.bfloat16)
        vg[0, 0, 0] = float("nan")
        vg[0, 0, HD] = float("nan")

        # Dense reference matching kernel NaN->0 semantics.
        v = vg[:, :, :HD].float()
        v = torch.where(torch.isfinite(v), v, torch.zeros_like(v)).view(R, L, H_m, D_m)
        g = vg[:, :, HD:].float()
        g = torch.where(torch.isfinite(g), g, torch.zeros_like(g)).view(R, L, H_m, D_m)
        ref = (torch.einsum("hij,rjhd->rihd", w.float(), v) * torch.sigmoid(g)).reshape(R, L, HD).to(torch.bfloat16)

        # Kernel-equivalent head index mapping (d_pow2 fast path vs subtraction loop).
        d_pow2 = (D_m & (D_m - 1)) == 0
        d_shift = (D_m & -D_m).bit_length() - 1 if d_pow2 else 0
        out = torch.empty((R, L, HD), dtype=torch.bfloat16)
        for hd in range(HD):
            if d_pow2:
                h = hd >> d_shift
            else:
                h = 0
                d_rem = hd
                while d_rem >= D_m and h + 1 < H_m:
                    d_rem -= D_m
                    h += 1
            assert h == hd // D_m
            acc = torch.zeros((R, L), dtype=torch.float32)
            for j0 in range(0, L, 64):
                nj = min(64, L - j0)
                vv = vg[:, j0 : j0 + nj, hd].float()
                vv = torch.where(torch.isfinite(vv), vv, torch.zeros_like(vv))
                acc = acc + torch.matmul(vv, w[h, :, j0 : j0 + nj].float().T)
            gf = vg[:, :, HD + hd].float()
            gf = torch.where(torch.isfinite(gf), gf, torch.zeros_like(gf))
            out[:, :, hd] = (acc * torch.sigmoid(gf)).to(torch.bfloat16)

        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
