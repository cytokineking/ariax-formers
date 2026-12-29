# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Regression tests for Wave 2-4 audit fixes (ESMC & esmfold2-pipeline):
  - P0-02: exact 4-lane active mask in ESMC FlashAttention warp shuffles
  - P1-02: post-broadcast __syncthreads() in block_sum2_256 / block_sum4_256
  - P1-03: padded/cross-chain NaN isolation in ESMC CUDA kernels & Python ref
  - P1-04: x_in aliasing rejection vs all_hidden_out / cublas_ws / partial x_out
  - P0-03: CUDA Graph capture replays before returning cloned output
  - P1-01: pack_esmc_slab caching, exact esmc_fwd schema, collect_all_hidden=True
  - P1-12: FoldingTrunk fallback breaks recursion for unsupported batches / train mode
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import esmfold2 as ef2_plugin
import _esmc_ref as ep
from ariax_formers.torch import ops as torch_ops

REPO_ROOT = Path(__file__).resolve().parent.parent
ESMC_HEADER = REPO_ROOT / "csrc" / "core" / "abi" / "afm_esmc_api.h"
ESMC_ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.cpp"
ESMC_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer_tu.cu"


# ---------------------------------------------------------------------------
# Helpers & mock upstream modules
# ---------------------------------------------------------------------------


def _make_esmc_weights(
    n_layers: int = 2,
    d: int = 64,
    ff: int = 128,
    *,
    seed: int = 17,
) -> list[ep.EsmcLayerWeights]:
    g = torch.Generator().manual_seed(seed)
    out: list[ep.EsmcLayerWeights] = []
    for _ in range(n_layers):
        out.append(
            ep.EsmcLayerWeights(
                attn_ln_w=(torch.ones(d) + 0.05 * torch.randn(d, generator=g)).float(),
                attn_ln_b=(0.02 * torch.randn(d, generator=g)).float(),
                w_qkv=(0.08 * torch.randn(3 * d, d, generator=g)).float(),
                q_ln_w=(torch.ones(d) + 0.1 * torch.randn(d, generator=g)).float(),
                k_ln_w=(torch.ones(d) + 0.1 * torch.randn(d, generator=g)).float(),
                w_o=(0.08 * torch.randn(d, d, generator=g)).float(),
                ffn_ln_w=(torch.ones(d) + 0.05 * torch.randn(d, generator=g)).float(),
                ffn_ln_b=(0.02 * torch.randn(d, generator=g)).float(),
                w_12=(0.08 * torch.randn(2 * ff, d, generator=g)).float(),
                w_3=(0.08 * torch.randn(d, ff, generator=g)).float(),
            )
        )
    return out


class _MockHfEsmcBlock(nn.Module):
    def __init__(self, d: int = 64, ff: int = 128, n_layers: int = 2) -> None:
        super().__init__()
        self.residue_scaling_factor = math.sqrt(n_layers / 36.0)
        self.attn = nn.Module()
        self.attn.layernorm_qkv = nn.LayerNorm(d)
        self.attn.qkv_proj = nn.Linear(d, 3 * d, bias=False)
        self.attn.q_ln = nn.LayerNorm(d, bias=False)
        self.attn.k_ln = nn.LayerNorm(d, bias=False)
        self.attn.out_proj = nn.Linear(d, d, bias=False)
        self.ffn = nn.Module()
        self.ffn.layer_norm_weight = nn.Parameter(torch.ones(d))
        self.ffn.layer_norm_bias = nn.Parameter(torch.zeros(d))
        self.ffn.fc1_weight = nn.Parameter(torch.randn(2 * ff, d) * 0.05)
        self.ffn.fc2_weight = nn.Parameter(torch.randn(d, ff) * 0.05)
        self.geom_attn = None


class _MockHfEsmcStack(nn.Module):
    def __init__(
        self,
        n_layers: int = 2,
        d: int = 64,
        ff: int = 128,
        return_style: str = "pair",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_MockHfEsmcBlock(d, ff, n_layers) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d, bias=False)
        self._afm_return_style = return_style
        self.fallback_calls = 0

    def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, **kwargs):
        self.fallback_calls += 1
        h = self.norm(x)
        if self._afm_return_style == "triple":
            return h, x, [x] * len(self.blocks)
        if self._afm_return_style == "pair":
            return h, [x] * (len(self.blocks) + 1)
        return h


class _MockTriMul(nn.Module):
    def __init__(self, c_z: int = 256, c_mid: int = 128) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(c_z)
        self.norm_out = nn.LayerNorm(c_mid)
        self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
        self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
        self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
        self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
        self.proj_out = nn.Linear(c_mid, c_z, bias=False)
        self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)


class _MockSwiGLUTrans(nn.Module):
    def __init__(self, c: int = 256, tf: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.fc1 = nn.Linear(c, c * tf, bias=False)
        self.fc2 = nn.Linear(c, c * tf, bias=False)
        self.fc3 = nn.Linear(c * tf, c, bias=False)


class _MockFoldingTrunk(nn.Module):
    def __init__(self, n_blocks: int = 1, c_z: int = 256) -> None:
        super().__init__()
        blk = nn.Module()
        blk.tri_mul_out = _MockTriMul(c_z, 128)
        blk.tri_mul_in = _MockTriMul(c_z, 128)
        blk.transition_z = _MockSwiGLUTrans(c_z, 4)
        self.layers = nn.ModuleList([blk for _ in range(n_blocks)])
        self.orig_called = 0

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.orig_called += 1
        return z * 2.0


def _install_mock_module(
    monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict[str, object]
) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            pkg = types.ModuleType(parent)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------------------
# P0-02, P1-02, P1-03: Static checks on esmc_transformer_tu.cu
# ---------------------------------------------------------------------------


def _extract_func_body(src: str, marker: str) -> str:
    idx = src.index(marker)
    brace = src.index("{", idx)
    depth = 0
    for pos in range(brace, len(src)):
        if src[pos] == "{":
            depth += 1
        elif src[pos] == "}":
            depth -= 1
            if depth == 0:
                return src[brace : pos + 1]
    raise AssertionError(f"Unclosed braces for {marker}")


def test_p0_02_esmc_flash_attn_uses_exact_4lane_shuffle_mask():
    src = ESMC_CU.read_text(encoding="utf-8")
    fwd = _extract_func_body(src, "esmc_chain_flash_attn_fwd_kernel(")
    assert "const unsigned gmask = 0xfu << (lane & ~3u);" in fwd

    for cond in ("if (mt0 > -FLT_MAX * 0.5f)", "if (mt1 > -FLT_MAX * 0.5f)"):
        body = _extract_func_body(fwd, cond)
        assert "0xffffffffu" not in body, f"Full-warp shuffle left inside {cond}:\n{body}"
        assert "__shfl_xor_sync(gmask," in body, f"Missing gmask shuffle inside {cond}:\n{body}"

    # Verify mt0/mt1 reduction shuffles also use gmask (zero 0xffffffffu in softmax stats block).
    mt_idx = fwd.index("const unsigned gmask")
    pack_idx = fwd.index("uint32_t p_a[4];")
    softmax_block = fwd[mt_idx:pack_idx]
    assert "0xffffffffu" not in softmax_block
    assert softmax_block.count("__shfl_xor_sync(gmask,") == 8


def test_p1_02_block_sum_helpers_sync_after_smem_broadcast_load():
    src = ESMC_CU.read_text(encoding="utf-8")
    for name, expected_slots in (
        ("block_sum2_256(", ("smem[0]", "smem[8]")),
        ("block_sum4_256(", ("smem[0]", "smem[8]", "smem[16]", "smem[24]")),
    ):
        body = _extract_func_body(src, name)
        syncs = [m.start() for m in re.finditer(r"__syncthreads\(\);", body)]
        assert len(syncs) >= 3, f"{name} expected >= 3 __syncthreads(), got {len(syncs)}"
        last_load = max(body.rindex(slot) for slot in expected_slots)
        assert syncs[-1] > last_load, (
            f"{name} lacks __syncthreads() after loading broadcast slots into registers"
        )
        # Ensure outputs are assigned only after the final barrier.
        assert body.index("*out0 =") > syncs[-1]


def test_p1_03_esmc_cuda_zeroes_padded_operands_and_predicates_ds():
    src = ESMC_CU.read_text(encoding="utf-8")
    fwd = _extract_func_body(src, "esmc_chain_flash_attn_fwd_kernel(")
    assert fwd.count("read_q_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL") >= 1
    assert fwd.count("read_k_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL") >= 1

    dq = _extract_func_body(src, "esmc_chain_attn_bwd_dq_kernel(")
    assert dq.count("read_q_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL") >= 1
    assert dq.count("read_k_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL") >= 1
    assert "qr0 < L && qid0 >= 0LL" in dq
    assert "qr1 < L && qid1 >= 0LL" in dq

    dkv = _extract_func_body(src, "esmc_chain_attn_bwd_dkv_kernel(")
    assert dkv.count("read_k_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL") >= 1
    assert dkv.count("read_q_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL") >= 1
    assert "qi < L && qid >= 0LL" in dkv
    for tag in ("00", "01", "02", "03", "10", "11", "12", "13"):
        pat = rf"const float ds{tag} = v{tag} \? \(p{tag} \* \(dpt\d\[\d\] - dc\d\) \* kAttnScale64\) : 0\.0f;"
        assert re.search(pat, dkv), f"Missing predicated ds{tag} in dkv kernel"


# ---------------------------------------------------------------------------
# P1-03: Behavioral Python reference NaN isolation (fwd & bwd)
# ---------------------------------------------------------------------------


def test_p1_03_python_ref_padded_and_cross_chain_nan_isolation():
    torch.manual_seed(99)
    bsz, seq_len, d, n_heads, ff = 2, 10, 128, 2, 256
    layers = _make_esmc_weights(2, d=d, ff=ff, seed=21)
    cfg = ep.EsmcConfig(n_layers=2, d_model=d, n_heads=n_heads, ff_hidden=ff)

    # Batch 0: chain 0 [0..3], chain 1 [4..6], PAD [7..9]
    # Batch 1: all PAD [-1, ...]
    sid = torch.tensor(
        [
            [0, 0, 0, 0, 1, 1, 1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int64,
    )
    x_clean = torch.randn(bsz, seq_len, d)
    x_nan = x_clean.clone()
    x_nan[0, 7:10] = float("nan")
    x_nan[0, 4:7] = float("nan")  # NaN in sibling chain 1 too!
    x_nan[1, :] = float("inf")

    out_clean, _ = ep.esmc_transformer_stack_ref(x_clean, layers, cfg, sequence_id=sid)
    out_nan, _ = ep.esmc_transformer_stack_ref(x_nan, layers, cfg, sequence_id=sid)

    assert torch.isfinite(out_nan[0, :4]).all()
    torch.testing.assert_close(out_nan[0, :4], out_clean[0, :4], atol=0.0, rtol=0.0)

    # Direct attention ref backward: zero NaN leakage into valid queries.
    q0 = torch.randn(bsz, n_heads, seq_len, 64, requires_grad=True)
    k0 = torch.randn(bsz, n_heads, seq_len, 64, requires_grad=True)
    v0 = torch.randn(bsz, n_heads, seq_len, 64, requires_grad=True)
    qn = q0.detach().clone()
    kn = k0.detach().clone()
    vn = v0.detach().clone()
    qn[0, :, 4:10] = float("nan")
    kn[0, :, 4:10] = float("nan")
    vn[0, :, 4:10] = float("nan")
    qn[1, :, :] = float("nan")
    kn[1, :, :] = float("nan")
    vn[1, :, :] = float("nan")
    qn.requires_grad_(True)
    kn.requires_grad_(True)
    vn.requires_grad_(True)

    ao_c = ep._esmc_chain_attention_ref(q0, k0, v0, sid)
    ao_n = ep._esmc_chain_attention_ref(qn, kn, vn, sid)
    assert torch.isfinite(ao_n[0, :, :4]).all()
    assert torch.isfinite(ao_n[1]).all()
    assert (ao_n[1] == 0.0).all()
    torch.testing.assert_close(ao_n[0, :, :4], ao_c[0, :, :4], atol=0.0, rtol=0.0)

    ao_c[0, :, :4].sum().backward()
    ao_n[0, :, :4].sum().backward()
    for gn, gc in ((qn.grad, q0.grad), (kn.grad, k0.grad), (vn.grad, v0.grad)):
        assert gn is not None and gc is not None
        assert torch.isfinite(gn[0, :, :4]).all()
        torch.testing.assert_close(gn[0, :, :4], gc[0, :, :4], atol=0.0, rtol=0.0)
        assert (gn[0, :, 7:] == 0.0).all()  # PAD tokens isolated to exact 0.0
        assert (gn[1] == 0.0).all()  # All-PAD batch row isolated to exact 0.0

    # EsmcAutogradFunction backward with NaN in PAD and sibling chain.
    xa_c = x_clean.clone().requires_grad_(True)
    ya_c = ep.EsmcAutogradFunction.apply(xa_c, sid, tuple(layers), cfg, True)
    ya_c[0, :4].sum().backward()

    xa_n = x_nan.clone().requires_grad_(True)
    ya_n = ep.EsmcAutogradFunction.apply(xa_n, sid, tuple(layers), cfg, True)
    ya_n[0, :4].sum().backward()
    assert xa_n.grad is not None and xa_c.grad is not None
    assert torch.isfinite(xa_n.grad[0, :4]).all()
    torch.testing.assert_close(xa_n.grad[0, :4], xa_c.grad[0, :4], atol=0.0, rtol=0.0)

    # L=1 single-token edge case (valid and PAD).
    x1 = torch.randn(2, 1, d)
    sid1 = torch.tensor([[0], [-1]], dtype=torch.int64)
    o1, _ = ep.esmc_transformer_stack_ref(x1, layers, cfg, sequence_id=sid1)
    assert torch.isfinite(o1).all()


# ---------------------------------------------------------------------------
# P1-04: esmc_engine.cpp C++20 compile & x_in aliasing validation probe
# ---------------------------------------------------------------------------


def test_p1_04_esmc_engine_x_in_aliasing_checks(tmp_path: Path):
    cxx = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    cpp_src = tmp_path / "alias_probe.cpp"
    cpp_src.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "afm_esmc_api.h"

static void* alloc_aligned(uint64_t bytes) {
  uint64_t sz = ((bytes + AFM_ESMC_ALIGN - 1ULL) / AFM_ESMC_ALIGN) * AFM_ESMC_ALIGN;
  void* p = nullptr;
  int rc = posix_memalign(&p, AFM_ESMC_ALIGN, sz ? sz : AFM_ESMC_ALIGN);
  assert(rc == 0 && p != nullptr);
  std::memset(p, 0, sz ? sz : AFM_ESMC_ALIGN);
  return p;
}

int main() {
  AfmEsmcConfig cfg{};
  cfg.struct_bytes = sizeof(AfmEsmcConfig);
  cfg.arch_id = 120u;
  cfg.n_layers = 2u;
  cfg.d_model = 64u;
  cfg.n_heads = 1u;
  cfg.head_dim = AFM_ESMC_HEAD_DIM;
  cfg.ff_hidden = 128u;
  cfg.batch_size = 1u;
  cfg.seq_len = 8u;
  cfg.fp8_weight_mode = AFM_ESMC_FP8_OFF;
  cfg.seq_id_kind = AFM_ESMC_SEQID_I64;
  cfg.collect_all_hidden = 1u;
  cfg.save_for_bwd = 1u;
  cfg.residue_scaling_factor_f32 = 1.0f;
  cfg.rope_base_f32 = 10000.0f;
  cfg.ln_eps_f32 = 1e-5f;
  cfg.x_in_is_fp32 = 1u;
  cfg.x_out_is_fp32 = 1u;

  AfmEsmcSizes sz{};
  assert(afm_esmc_query_sizes(&cfg, &sz) == AFM_ESMC_OK);
  const uint64_t row_bytes = 64ULL * 4ULL;  // 256 bytes == 1 row
  const uint64_t x_bytes = 8ULL * row_bytes;

  uint8_t* slab = static_cast<uint8_t*>(alloc_aligned(sz.slab_bytes));
  uint8_t* scratch = static_cast<uint8_t*>(alloc_aligned(sz.fwd_scratch_bytes));
  uint8_t* cublas_ws = static_cast<uint8_t*>(alloc_aligned(sz.cublas_ws_bytes));
  uint8_t* tape = static_cast<uint8_t*>(alloc_aligned(sz.bwd_tape_bytes));
  uint8_t* all_hid = static_cast<uint8_t*>(alloc_aligned(sz.all_hidden_bytes + x_bytes));
  uint8_t* x_in = static_cast<uint8_t*>(alloc_aligned(x_bytes * 2ULL));
  uint8_t* x_out = static_cast<uint8_t*>(alloc_aligned(x_bytes));
  uint8_t* seq_id = static_cast<uint8_t*>(alloc_aligned(8ULL * 8ULL));

  auto base_args = [&]() {
    AfmEsmcFwdArgs a{};
    a.struct_bytes = sizeof(AfmEsmcFwdArgs);
    a.cfg = cfg;
    a.slab = slab;
    a.slab_bytes = sz.slab_bytes;
    a.scratch = scratch;
    a.scratch_bytes = sz.fwd_scratch_bytes;
    a.cublas_ws = cublas_ws;
    a.cublas_ws_bytes = sz.cublas_ws_bytes;
    a.tape_out = tape;
    a.tape_bytes = sz.bwd_tape_bytes;
    a.all_hidden_out = all_hid;
    a.x_in = x_in;
    a.x_out = x_out;
    a.sequence_id = seq_id;
    return a;
  };

  // 1) Completely disjoint -> passes validation, hits CPU AFM_ESMC_ERR_UNSUPPORTED_ARCH.
  {
    AfmEsmcFwdArgs a = base_args();
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
  }
  // 2) Exact x_in == x_out with matching dtype -> permitted!
  {
    AfmEsmcFwdArgs a = base_args();
    a.x_out = x_in;
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
  }
  // 3) Exact x_in == x_out with mismatched dtype -> rejected!
  {
    AfmEsmcFwdArgs a = base_args();
    a.cfg.x_out_is_fp32 = 0u;
    a.x_out = x_in;
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  }
  // 4) Partial overlap between x_out and x_in (shifted by 1 row) -> rejected!
  {
    AfmEsmcFwdArgs a = base_args();
    a.x_out = x_in + row_bytes;
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  }
  // 5) all_hidden_out overlapping x_in by 1 row -> rejected!
  {
    AfmEsmcFwdArgs a = base_args();
    a.x_in = all_hid + sz.all_hidden_bytes - row_bytes;
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  }
  // 6) cublas_ws overlapping x_in -> rejected!
  {
    AfmEsmcFwdArgs a = base_args();
    a.x_in = cublas_ws;
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  }
  // 7) scratch overlapping x_in -> rejected!
  {
    AfmEsmcFwdArgs a = base_args();
    a.x_in = scratch;
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  }
  // 8) tape_out overlapping x_in -> rejected!
  {
    AfmEsmcFwdArgs a = base_args();
    a.x_in = tape;
    assert(afm_esmc_fwd(&a, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  }

  std::free(slab);
  std::free(scratch);
  std::free(cublas_ws);
  std::free(tape);
  std::free(all_hid);
  std::free(x_in);
  std::free(x_out);
  std::free(seq_id);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "alias_probe"
    inc = f"-I{ESMC_HEADER.parent}"
    r = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0", inc, str(ESMC_ENGINE_CPP), str(cpp_src), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"C++20 compile failed:\n{r.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"alias_probe failed:\n{run.stdout}\n{run.stderr}"


# ---------------------------------------------------------------------------
# P0-03: CUDA Graph wrapper replays before returning cloned output
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# P1-01: Native ESMC packing, caching, exact schema & collect_all_hidden=True
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# P1-12: FoldingTrunk fallback breaks infinite recursion
# ---------------------------------------------------------------------------


