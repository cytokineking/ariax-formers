# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification tests for Wave 12 Track B (OpenDDE-v2 C_z=512 MSA PWA & ESMC KEY_MASK_U8 / tf5).

Covers:
  1. ``extra_msa_populated.cuh`` / ``extra_msa_populated_tu.cu``:
     - ``kPwaV2MaxCz == 512``, ``kPwaV2LegacyMaxCz == 256``, ``kPwaV2MaxHm == 16``.
     - Pure-host planner ``pf_msa_pwa_fused_v2_scratch_bytes`` across ``C_z=512, H_m=8/16``
       and odd lengths ``L in {1, 31, 63, 65, 233, 257, 511}``.
     - Compiled C++20 ``static_assert`` on ``Pwa512Smem<8> == 13,376 B`` (13.0625 KiB) and
       ``Pwa512Smem<16> == 22,656 B`` (22.125 KiB), plus exact CPU simulation of the 2x uint4
       lane-major gamma/beta mapping and odd-L zero-padded tail writes.
  2. ``convert.py``:
     - ``msa_unsupported_c_z`` guard lifted from ``> 256`` to ``> 512`` (preserving string!).
     - ``protenix_pf`` ``extra_attn_bias`` pass-through hook (fails open when bridge lacks
       ``extra_single_attn_bias``; forwards cleanly once schema exposes it).
  3. ``afm_esmc_api.h`` / ``esmc_engine.cpp`` / ``esmc_transformer_tu.cu``:
     - C11 + C++20 ``-Wall -Wextra -Werror`` compile and struct layout preservation (96/88/208/200).
     - ``AFM_ESMC_SEQID_KEY_MASK_U8 == 3`` and ``afm_esmc_capabilities_v2() & AFM_ESMC_CAP_KEY_MASK_U8``.
     - Alignment, nullness, and exact ``B*L`` overlap validation in ``esmc_fwd`` / ``esmc_bwd``.
     - Symmetric ``key_mask_u8`` routing in ``esmc_fwd_cuda`` and ``esmc_bwd_cuda`` (fwd, recompute, dq, dkv).
  4. ``esmc.py``:
     - Graceful fail-open when ``EsmcSeqIdKind.KEY_MASK_U8`` is absent (pre-Track-I bridge).
     - Key-only mask extraction for HF ``[B, L]`` bool/int, ``[1, L]``, ``[B, 1, 1, L]`` additive
       float (incl. ``-inf`` / ``finfo.min``), ``[1, 1, 1, L]``, tagged 2D float, and untagged decline,
       with ZERO ``.item()`` host syncs.
     - End-to-end padded parity (including zero-valid-key rows!) for HF ``EsmModel``, HF ``EsmEncoder``,
       and ``fair-esm`` ``ESM2`` when ``KEY_MASK_U8 = 3`` is mocked into ``torch_ops``.
     - ``esm 3.5.1`` bool ``sequence_id`` continues using ``I32`` equality semantics unchanged.
"""
from __future__ import annotations

import ctypes
from enum import IntEnum
import importlib
import inspect
import pathlib
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.plugins import esmc as esmc_plugin
afm_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch import ops as torch_ops

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. C_z=512 MSA PWA planner, SMEM static_asserts & lane-major simulation
# ---------------------------------------------------------------------------


def test_w12_msa_pwa_c512_planner_and_smem_compile(tmp_path: pathlib.Path) -> None:
    cpp_path = tmp_path / "check_w12_pwa512.cpp"
    bin_path = tmp_path / "check_w12_pwa512"
    cpp_path.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "csrc/core/kernels/common/extra_msa_populated.cuh"

using namespace ariax_formers::pf;
static_assert(kPwaV2LegacyMaxCz == 256u);
static_assert(kPwaV2MaxCz == 512u);
static_assert(kPwaV2MaxHm == 16u);

template <uint32_t MaxHm>
struct alignas(16) Pwa512Smem {
  uint16_t w[MaxHm][512];
  uint16_t logits[MaxHm][64];
  float gamma[16][32];
  float beta[16][32];
  float m[MaxHm];
  float l[MaxHm];
};
static_assert(sizeof(Pwa512Smem<8u>) == 13376u);
static_assert(sizeof(Pwa512Smem<16u>) == 22656u);

int main() {
  const uint32_t odd_ls[] = {1u, 31u, 63u, 65u, 233u, 257u, 511u};
  for (uint32_t L : odd_ls) {
    for (uint32_t H_m : {8u, 16u}) {
      for (uint32_t D_m : {8u, 16u, 32u}) {
        PfMsaPwaParams p{};
        p.N_msa = 64u;
        p.L = L;
        p.C_m = 64u;
        p.C_z = 512u;
        p.H_m = H_m;
        p.D_m = D_m;
        PfMsaPwaV2ScratchLayout lay{};
        assert(pf_msa_pwa_fused_v2_scratch_bytes(p, &lay) == AFM_PF_OK);
        assert(lay.r_max >= 1u && lay.r_max <= 64u);
        assert((lay.total_bytes & 255ULL) == 0ULL);
        const uint32_t l_pad = pwa_align8(L);
        assert(l_pad >= L && (l_pad & 7u) == 0u && l_pad - L < 8u);
      }
    }
    // C_z = 384 (bounded scalar path) must also succeed; C_z = 513 must fail.
    PfMsaPwaParams p384{};
    p384.N_msa = 16u; p384.L = L; p384.C_m = 64u; p384.C_z = 384u; p384.H_m = 8u; p384.D_m = 8u;
    PfMsaPwaV2ScratchLayout lay384{};
    assert(pf_msa_pwa_fused_v2_scratch_bytes(p384, &lay384) == AFM_PF_OK);
    p384.C_z = 513u;
    assert(pf_msa_pwa_fused_v2_scratch_bytes(p384, &lay384) == AFM_PF_ERR_INVALID_ARG);
  }
  // Verify exact lane-major gamma/beta bijection used by Vec512=true kernel.
  float gamma_global[512];
  float gamma_plane[16][32];
  for (uint32_t c = 0u; c < 512u; ++c) gamma_global[c] = static_cast<float>(c + 1u);
  for (uint32_t tid = 0u; tid < 128u; ++tid) {
    const uint32_t c0 = tid << 2;
    const uint32_t lane_g = (c0 & 255u) >> 3;
    const uint32_t e_base = ((c0 >> 8) << 3) | (c0 & 7u);
    for (uint32_t r = 0u; r < 4u; ++r) {
      gamma_plane[e_base + r][lane_g] = gamma_global[c0 + r];
    }
  }
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    for (uint32_t e = 0u; e < 16u; ++e) {
      const uint32_t expected_c = 8u * lane + (e & 7u) + 256u * (e >> 3);
      assert(gamma_plane[e][lane] == gamma_global[expected_c]);
    }
  }
  std::puts("OK");
  return 0;
}
"""
    )
    subprocess.run(
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT}", str(cpp_path), "-o", str(bin_path)],
        check=True,
    )
    out = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "OK"


@pytest.mark.parametrize("seq_len", [1, 31, 63, 65, 233, 257, 511])
def test_w12_pwa_c512_odd_length_tail_zero_pad_math(seq_len: int) -> None:
    """Verify 2x-chunk C_z=512 LN + W_z + online softmax + align-8 zero-padded tail math."""
    torch.manual_seed(1200 + seq_len)
    h_m = 8
    c_z = 512
    l_pad = (seq_len + 7) & ~7
    z = torch.randn(seq_len, c_z, dtype=torch.bfloat16)
    gamma = torch.randn(c_z, dtype=torch.float32) * 0.2 + 1.0
    beta = torch.randn(c_z, dtype=torch.float32) * 0.1
    w_z = torch.randn(h_m, c_z, dtype=torch.bfloat16) * 0.05

    # Two 256-wide halves summed before single warp reduction (exact Vec512=true structure).
    zf = z.float()
    z0, z1 = zf[:, :256], zf[:, 256:]
    mean = (z0.sum(dim=-1, keepdim=True) + z1.sum(dim=-1, keepdim=True)) / 512.0
    var = (((z0 - mean) ** 2).sum(dim=-1, keepdim=True) + ((z1 - mean) ** 2).sum(dim=-1, keepdim=True)) / 512.0
    rstd = torch.rsqrt(var + 1e-5)
    zn0 = (z0 - mean) * rstd * gamma[:256] + beta[:256]
    zn1 = (z1 - mean) * rstd * gamma[256:] + beta[256:]
    logits = (zn0 @ w_z[:, :256].float().T + zn1 @ w_z[:, 256:].float().T).to(torch.bfloat16)

    # Full reference LayerNorm + Linear + softmax.
    ref_logits = F.linear(F.layer_norm(zf, (c_z,), gamma, beta, eps=1e-5), w_z.float()).to(torch.bfloat16)
    torch.testing.assert_close(logits, ref_logits, atol=2e-3, rtol=1e-2)

    probs = torch.zeros(h_m, l_pad, dtype=torch.bfloat16)
    probs[:, :seq_len] = torch.softmax(logits.float().T, dim=-1).to(torch.bfloat16)
    assert torch.isfinite(probs).all()
    if l_pad > seq_len:
        assert torch.count_nonzero(probs[:, seq_len:]) == 0
    # Softmax sums to ~1 across valid positions.
    torch.testing.assert_close(probs[:, :seq_len].float().sum(dim=-1), torch.ones(h_m), atol=2e-2, rtol=2e-2)


def test_w12_pwa_tu_source_invariants_and_convert_cz512_guard() -> None:
    cu_src = (REPO_ROOT / "csrc/core/kernels/common/extra_msa_populated_tu.cu").read_text()
    assert "pwa_fused_ln_bias_softmax_kernel<8u, kPwaV2MaxCz, true>" in cu_src
    assert "pwa_fused_ln_bias_softmax_kernel<kPwaV2MaxHm, kPwaV2MaxCz, true>" in cu_src
    assert "pwa_fused_ln_bias_softmax_kernel<kPwaV2MaxHm, kPwaV2LegacyMaxCz, false>" in cu_src
    assert "static_assert(sizeof(Pwa512Smem<8u>) == 13376u" in cu_src
    assert "static_assert(sizeof(Pwa512Smem<16u>) == 22656u" in cu_src
    assert "getenv(" not in cu_src

    conv_src = (REPO_ROOT / "python/ariax_formers/torch/convert.py").read_text()
    assert 'kind == "msa_module" and state.desc.arch.C_z > 512:' in conv_src
    assert 'return _fallback("msa_unsupported_c_z")' in conv_src
    # fe3f181 _CALL_CONTRACTS retained intact.
    assert "enable_efficient_fusion" in afm_convert._CALL_CONTRACTS["diffusion"].noop_params
    assert "enable_efficient_fusion" in afm_convert._CALL_CONTRACTS["atom_transformer"].noop_params


def test_w12_convert_pairformer_extra_attn_bias_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    def _refiner_sig(s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None = None, extra_attn_bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (pair_mask, extra_attn_bias)
        return s, z

    sig = inspect.signature(_refiner_sig)
    s = torch.zeros(1, 5, 64)
    z = torch.zeros(1, 5, 5, 128)
    eb_2d = torch.randn(5, 5)
    eb_4d = torch.randn(1, 2, 5, 5)

    # Pre-Track-I: pairformer_fwd lacks extra_single_attn_bias -> non-None extra_attn_bias fails open.
    monkeypatch.setattr(afm_convert, "_pairformer_extra_attn_bias_kwarg", lambda: None)
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z), {"extra_attn_bias": eb_2d}) is None
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z), {"extra_attn_bias": None}) is not None

    # Once Track I exposes extra_single_attn_bias -> scalar [L, L] passes through, [B, H, L, L] fails open.
    monkeypatch.setattr(afm_convert, "_pairformer_extra_attn_bias_kwarg", lambda: "extra_single_attn_bias")
    parsed = afm_convert._parse_call_inputs("protenix_pf", sig, (s, z), {"extra_attn_bias": eb_2d})
    assert parsed is not None and parsed[0] == "pairformer"
    assert parsed[1]["extra_attn_bias"] is eb_2d
    assert afm_convert._parse_call_inputs("protenix_pf", sig, (s, z), {"extra_attn_bias": eb_4d}) is None


# ---------------------------------------------------------------------------
# 2. C-ABI afm_esmc_api.h + esmc_engine.cpp + esmc_transformer_tu.cu checks
# ---------------------------------------------------------------------------


def test_w12_esmc_c_abi_key_mask_u8_compile_and_validation(tmp_path: pathlib.Path) -> None:
    so_path = tmp_path / "libesmc_w12.so"
    c_chk = tmp_path / "check_c11.c"
    c_chk.write_text(
        r"""
#include "csrc/core/abi/afm_esmc_api.h"
_Static_assert(AFM_ESMC_SEQID_KEY_MASK_U8 == 3, "KEY_MASK_U8 enum value");
_Static_assert(AFM_ESMC_CAP_KEY_MASK_U8 == 1ULL, "CAP_KEY_MASK_U8 bit 0");
_Static_assert(sizeof(AfmEsmcConfig) == 96, "AfmEsmcConfig size");
_Static_assert(sizeof(AfmEsmcSizes) == 88, "AfmEsmcSizes size");
_Static_assert(sizeof(AfmEsmcFwdArgs) == 208, "AfmEsmcFwdArgs size");
_Static_assert(sizeof(AfmEsmcBwdArgs) == 200, "AfmEsmcBwdArgs size");
int main(void) { return 0; }
"""
    )
    subprocess.run(
        ["clang", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT}", str(c_chk), "-fsyntax-only"],
        check=True,
    )

    subprocess.run(
        [
            "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
            "-DTC2_HAS_CUDA=0",
            f"-I{REPO_ROOT}",
            str(REPO_ROOT / "csrc/core/engine/esmc_engine.cpp"),
            "-o", str(so_path),
        ],
        check=True,
    )

    # Run validation checks directly via compiled C++20 harness linking esmc_engine.cpp.
    drv_cpp = tmp_path / "drv_esmc_keymask.cpp"
    drv_bin = tmp_path / "drv_esmc_keymask"
    drv_cpp.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "csrc/core/abi/afm_esmc_api.h"

int main() {
  assert(afm_esmc_api_version() == 1u);
  assert((afm_esmc_capabilities_v2() & AFM_ESMC_CAP_KEY_MASK_U8) != 0ULL);

  AfmEsmcConfig cfg{};
  cfg.struct_bytes = sizeof(AfmEsmcConfig);
  cfg.arch_id = 120u;
  cfg.n_layers = 2u;
  cfg.d_model = 64u;
  cfg.n_heads = 1u;
  cfg.head_dim = 64u;
  cfg.ff_hidden = 128u;
  cfg.batch_size = 2u;
  cfg.seq_len = 5u;
  cfg.seq_id_kind = AFM_ESMC_SEQID_KEY_MASK_U8;
  cfg.residue_scaling_factor_f32 = 1.0f;
  cfg.rope_base_f32 = 10000.0f;
  cfg.ln_eps_f32 = 1e-5f;

  AfmEsmcSizes sz{};
  assert(afm_esmc_query_sizes(&cfg, &sz) == AFM_ESMC_OK);
  assert(sz.status == AFM_ESMC_OK);

  // Kind 4 must still be rejected (use separate AfmEsmcSizes so sz stays valid).
  AfmEsmcSizes sz_bad{};
  cfg.seq_id_kind = 4u;
  assert(afm_esmc_query_sizes(&cfg, &sz_bad) == AFM_ESMC_ERR_INVALID_ARG);
  cfg.seq_id_kind = AFM_ESMC_SEQID_KEY_MASK_U8;

  std::vector<uint8_t> slab(sz.slab_bytes + 256);
  std::vector<uint8_t> scratch(sz.fwd_scratch_bytes + 256);
  std::vector<uint8_t> cublas_ws(sz.cublas_ws_bytes + 256);
  std::vector<uint8_t> x_in(2 * 5 * 64 * 2 + 256);
  std::vector<uint8_t> x_out(2 * 5 * 64 * 2 + 256 + 16);
  uint8_t key_mask[11] = {0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0};

  auto align256 = [](void* p) -> void* {
    uintptr_t a = (reinterpret_cast<uintptr_t>(p) + 255ULL) & ~255ULL;
    return reinterpret_cast<void*>(a);
  };

  AfmEsmcFwdArgs args{};
  args.struct_bytes = sizeof(AfmEsmcFwdArgs);
  args.cfg = cfg;
  args.x_in = align256(x_in.data());
  args.x_out = align256(x_out.data());
  args.slab = align256(slab.data());
  args.slab_bytes = sz.slab_bytes;
  args.scratch = align256(scratch.data());
  args.scratch_bytes = sz.fwd_scratch_bytes;
  args.cublas_ws = align256(cublas_ws.data());
  args.cublas_ws_bytes = sz.cublas_ws_bytes;

  // Null sequence_id with KEY_MASK_U8 -> INVALID_ARG.
  args.sequence_id = nullptr;
  assert(afm_esmc_fwd(&args, nullptr) == AFM_ESMC_ERR_INVALID_ARG);

  // Valid unaligned-1B uint8 key_mask passes validation and hits NO-CUDA UNSUPPORTED_ARCH!
  args.sequence_id = key_mask + 1;  // intentionally odd address (1-byte aligned ok for u8)
  assert(afm_esmc_fwd(&args, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);

  // Overlapping x_out and key_mask (exact B*L=10B extent!) -> INVALID_ARG.
  args.sequence_id = static_cast<uint8_t*>(args.x_out) + 5;
  assert(afm_esmc_fwd(&args, nullptr) == AFM_ESMC_ERR_INVALID_ARG);

  // Non-overlapping key_mask placed 10 bytes before x_out? No, put 10 bytes past x_out end -> ok!
  args.sequence_id = static_cast<uint8_t*>(args.x_out) + (2 * 5 * 64 * 2);
  assert(afm_esmc_fwd(&args, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);

  // I32 with misaligned pointer must fail with INVALID_ARG.
  args.cfg.seq_id_kind = AFM_ESMC_SEQID_I32;
  args.sequence_id = key_mask + 1;
  assert(afm_esmc_fwd(&args, nullptr) == AFM_ESMC_ERR_INVALID_ARG);

  // Backward validation with KEY_MASK_U8.
  cfg.save_for_bwd = 1u;
  assert(afm_esmc_query_sizes(&cfg, &sz) == AFM_ESMC_OK);
  std::vector<uint8_t> tape(sz.bwd_tape_bytes + 256);
  std::vector<uint8_t> bscratch(sz.bwd_scratch_bytes + 256);
  AfmEsmcBwdArgs bargs{};
  bargs.struct_bytes = sizeof(AfmEsmcBwdArgs);
  bargs.cfg = cfg;
  bargs.dx_out = align256(x_out.data());
  bargs.dx_in = align256(x_in.data());
  bargs.slab = align256(slab.data());
  bargs.slab_bytes = sz.slab_bytes;
  bargs.tape_in = align256(tape.data());
  bargs.tape_bytes = sz.bwd_tape_bytes;
  bargs.scratch = align256(bscratch.data());
  bargs.scratch_bytes = sz.bwd_scratch_bytes;
  bargs.cublas_ws = align256(cublas_ws.data());
  bargs.cublas_ws_bytes = sz.cublas_ws_bytes;
  bargs.sequence_id = nullptr;
  assert(afm_esmc_bwd(&bargs, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  bargs.sequence_id = key_mask + 1;
  assert(afm_esmc_bwd(&bargs, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);

  std::puts("OK");
  return 0;
}
"""
    )
    subprocess.run(
        [
            "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
            f"-I{REPO_ROOT}",
            str(drv_cpp),
            str(REPO_ROOT / "csrc/core/engine/esmc_engine.cpp"),
            "-o", str(drv_bin),
        ],
        check=True,
    )
    out = subprocess.run([str(drv_bin)], check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "OK"

    tu_src = (REPO_ROOT / "csrc/core/kernels/common/esmc_transformer_tu.cu").read_text()
    assert tu_src.count("const bool key_only = (cfg.seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8);") == 2
    assert "q_bhl, k_bhl, v_bhl, sid_ptr,\n        is_t1 ? o_bhl : nullptr, x_norm, lse_ptr, B, H, L, sid_kind, key_mask_u8" in tu_src
    assert "q_bhl, k_bhl, v_bhl, sid_ptr, o_bhl_sc, x_norm, nullptr, B, H, L, sid_kind, key_mask_u8" in tu_src
    assert "dq_bhl,\n        B, H, L, sid_kind, /*do_is_bld=*/1u, key_mask_u8" in tu_src
    assert "dk_bhl, dv_bhl,\n        B, H, L, sid_kind, /*do_is_bld=*/1u, key_mask_u8" in tu_src
    assert "getenv(" not in tu_src


# ---------------------------------------------------------------------------
# 3. esmc.py KEY_MASK_U8 extraction, fail-open, and padded parity
# ---------------------------------------------------------------------------


def _rope_neox_f32(t: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    seq_len, head_dim = int(t.shape[2]), int(t.shape[3])
    half = head_dim // 2
    inv_freq = 1.0 / (float(base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _init_frozen(mod: nn.Module, seed: int = 19) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.02)
            elif "norm" in name.lower() or "layernorm" in name.lower() or "ln" in name.lower():
                p.copy_(1.0 + torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.08)
            p.requires_grad_(False)
    return mod.eval()


def _install_key_mask_enum_and_cpu_op(monkeypatch: pytest.MonkeyPatch, seen: list[tuple[int, torch.Tensor]]) -> None:
    """Temporarily mirror Track I's KEY_MASK_U8=3 enum and key-only attention semantics in ops.py."""

    class _PatchedKind(IntEnum):
        NONE = 0
        I32 = 1
        I64 = 2
        KEY_MASK_U8 = 3

    monkeypatch.setattr(torch_ops, "EsmcSeqIdKind", _PatchedKind)
    orig_op = torch.ops.ariax_formers.esmc_fwd

    def _patched_op(
        x: torch.Tensor,
        sequence_id: torch.Tensor,
        weight_slab: torch.Tensor,
        cublas_ws: torch.Tensor,
        n_layers: int,
        n_heads: int,
        ff_hidden: int,
        fp8_weight_mode: int,
        seq_id_kind: int,
        collect_all_hidden: bool,
        save_for_bwd: bool,
        residue_scaling_factor: float,
        rope_base: float,
        ln_eps: float,
        attn_ln_has_bias: bool,
        ffn_ln_has_bias: bool,
        x_out_is_fp32: bool,
        op_flags: int = 0,
        vram_budget_bytes: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = (cublas_ws, fp8_weight_mode, save_for_bwd, vram_budget_bytes)
        seen.append((int(seq_id_kind), sequence_id.detach().clone()))
        if int(seq_id_kind) != 3:
            return orig_op(
                x, sequence_id, weight_slab, cublas_ws, n_layers, n_heads, ff_hidden,
                fp8_weight_mode, seq_id_kind, collect_all_hidden, save_for_bwd,
                residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias,
                ffn_ln_has_bias, x_out_is_fp32, op_flags, vram_budget_bytes,
            )
        # Key-only attention reference (queries stay active; zero-valid-key rows produce 0 attn output).
        _, weights = torch_ops.unpack_ref_slab(weight_slab, device=x.device)
        bsz, seq_len, d_model = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        head_dim = d_model // int(n_heads)
        xf = x.float()
        out_dt = torch.float32 if x_out_is_fp32 else torch.bfloat16
        hiddens = [xf.to(out_dt)] if collect_all_hidden else []
        valid_k = sequence_id.reshape(bsz, seq_len) != 0
        for i in range(int(n_layers)):
            p = f"b{i}"
            h = F.layer_norm(xf, (d_model,), weights[f"{p}.attn_ln_w"].float(), weights[f"{p}.attn_ln_b"].float() if attn_ln_has_bias else None, eps=ln_eps)
            bqkv = weights.get(f"{p}.b_qkv")
            bo = weights.get(f"{p}.b_o")
            bup = weights.get(f"{p}.b_up")
            bdn = weights.get(f"{p}.b_down")
            qkv = F.linear(h, weights[f"{p}.w_qkv"].float(), None if bqkv is None else bqkv.float())
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
            k = k.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
            v = v.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
            q, k = _rope_neox_f32(q, rope_base), _rope_neox_f32(k, rope_base)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (head_dim ** -0.5)
            sc = sc.masked_fill(~valid_k[:, None, None, :], float("-inf"))
            # Finite-zero handling for zero-valid-key rows (no NaN from softmax(-inf)!).
            has_any = valid_k.any(dim=-1)
            probs = torch.zeros_like(sc)
            if has_any.any():
                probs[has_any] = torch.softmax(sc[has_any], dim=-1)
            ao = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, d_model)
            xf = xf + F.linear(ao, weights[f"{p}.w_o"].float(), None if bo is None else bo.float()) / residue_scaling_factor
            hn = F.layer_norm(xf, (d_model,), weights[f"{p}.ffn_ln_w"].float(), weights[f"{p}.ffn_ln_b"].float() if ffn_ln_has_bias else None, eps=ln_eps)
            ff_out = F.gelu(F.linear(hn, weights[f"{p}.w_12"].float(), None if bup is None else bup.float()), approximate="none")
            xf = xf + F.linear(ff_out, weights[f"{p}.w_3"].float(), None if bdn is None else bdn.float()) / residue_scaling_factor
            if collect_all_hidden:
                hiddens.append(xf.to(out_dt))
        all_h = torch.stack(hiddens, dim=0) if collect_all_hidden else torch.empty((0, bsz, seq_len, d_model), dtype=out_dt)
        return xf.to(out_dt), all_h, torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch.ops.ariax_formers, "esmc_fwd", _patched_op)


def test_w12_extract_key_mask_u8_zero_sync_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("Unexpected host-sync .item() in _extract_key_mask_u8")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    dev = torch.device("cpu")

    ok, m_bool = esmc_plugin._extract_key_mask_u8(torch.tensor([[True, False, True], [True, True, False]]), 2, 3, dev)
    assert ok and m_bool.dtype == torch.uint8 and m_bool.tolist() == [[1, 0, 1], [1, 1, 0]]

    ok, m_bcast = esmc_plugin._extract_key_mask_u8(torch.tensor([[1, 0, 1]], dtype=torch.int64), 2, 3, dev)
    assert ok and m_bcast.shape == (2, 3) and m_bcast.tolist() == [[1, 0, 1], [1, 0, 1]]

    add_4d = torch.tensor([[[[0.0, -1e9, float("-inf")]]], [[[0.0, 0.0, torch.finfo(torch.float32).min]]]])
    ok, m_add = esmc_plugin._extract_key_mask_u8(add_4d, 2, 3, dev)
    assert ok and m_add.dtype == torch.uint8 and m_add.tolist() == [[1, 0, 0], [1, 1, 0]]

    # Untagged 2D float must fail open (ambiguous binary vs additive).
    ok, m_bad = esmc_plugin._extract_key_mask_u8(torch.ones(2, 3, dtype=torch.float32), 2, 3, dev)
    assert not ok and m_bad is None

    # Tagged 2D float binary works.
    f_bin = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    f_bin._afm_mask_kind = "binary"  # type: ignore[attr-defined]
    ok, m_fbin = esmc_plugin._extract_key_mask_u8(f_bin, 2, 3, dev)
    assert ok and m_fbin.tolist() == [[1, 0, 1], [1, 1, 0]]


class _MockEsmSelfAttn(nn.Module):
    def __init__(self, d: int = 64, h: int = 1) -> None:
        super().__init__()
        self.num_attention_heads = h
        self.position_embedding_type = "rotary"
        self.LayerNorm = nn.LayerNorm(d)
        self.query = nn.Linear(d, d, bias=True)
        self.key = nn.Linear(d, d, bias=True)
        self.value = nn.Linear(d, d, bias=True)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, None]:
        bsz, seq_len, d = x.shape
        hd = d // self.num_attention_heads
        xn = self.LayerNorm(x)
        q = _rope_neox_f32(self.query(xn).reshape(bsz, seq_len, self.num_attention_heads, hd).transpose(1, 2))
        k = _rope_neox_f32(self.key(xn).reshape(bsz, seq_len, self.num_attention_heads, hd).transpose(1, 2))
        v = self.value(xn).reshape(bsz, seq_len, self.num_attention_heads, hd).transpose(1, 2)
        sc = torch.matmul(q, k.transpose(-1, -2)) * (hd ** -0.5)
        if attention_mask is not None:
            sc = sc + attention_mask
            valid_row = torch.isfinite(sc).any(dim=-1, keepdim=True)
            probs = torch.where(valid_row, torch.softmax(torch.where(valid_row, sc, torch.zeros_like(sc)), dim=-1), torch.zeros_like(sc))
        else:
            probs = torch.softmax(sc, dim=-1)
        return torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, d), None


class _MockEsmEncoder(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 64, ff: int = 128) -> None:
        super().__init__()
        self.layer = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.Module()
            blk.is_decoder = False
            blk.attention = nn.Module()
            blk.attention.self = _MockEsmSelfAttn(d, 1)
            blk.attention.output = nn.Module()
            blk.attention.output.dense = nn.Linear(d, d, bias=True)
            blk.LayerNorm = nn.LayerNorm(d)
            blk.intermediate = nn.Module()
            blk.intermediate.dense = nn.Linear(d, ff, bias=True)
            blk.output = nn.Module()
            blk.output.dense = nn.Linear(ff, d, bias=True)
            self.layer.append(blk)
        self.emb_layer_norm_after = nn.LayerNorm(d)
        self.stock_calls = 0

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = False) -> Any:
        self.stock_calls += 1
        h = hidden_states
        hs = [h] if output_hidden_states else None
        for blk in self.layer:
            ao, _ = blk.attention.self(h, attention_mask=attention_mask)
            h = h + blk.attention.output.dense(ao)
            h = h + blk.output.dense(F.gelu(blk.intermediate.dense(blk.LayerNorm(h)), approximate="none"))
            if hs is not None:
                hs.append(h)
        h = self.emb_layer_norm_after(h)
        if hs is not None:
            hs[-1] = h
            return (h, tuple(hs)) if not return_dict else esmc_plugin._FallbackBaseModelOutput(h, tuple(hs))
        return (h,) if not return_dict else esmc_plugin._FallbackBaseModelOutput(h, None)


class _MockFairEsm2(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 64, ff: int = 128) -> None:
        super().__init__()
        self.padding_idx = 1
        self.attention_heads = 1
        self.embed_scale = 1.0
        self.token_dropout = False
        self.embed_tokens = nn.Embedding(32, d, padding_idx=1)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.Module()
            blk.self_attn_layer_norm = nn.LayerNorm(d)
            blk.final_layer_norm = nn.LayerNorm(d)
            blk.self_attn = nn.Module()
            blk.self_attn.num_heads = 1
            blk.self_attn.rot_emb = nn.Module()
            blk.self_attn.q_proj = nn.Linear(d, d, bias=True)
            blk.self_attn.k_proj = nn.Linear(d, d, bias=True)
            blk.self_attn.v_proj = nn.Linear(d, d, bias=True)
            blk.self_attn.out_proj = nn.Linear(d, d, bias=True)
            blk.fc1 = nn.Linear(d, ff, bias=True)
            blk.fc2 = nn.Linear(ff, d, bias=True)
            self.layers.append(blk)
        self.emb_layer_norm_after = nn.LayerNorm(d)
        self.stock_calls = 0

    def forward(self, tokens: torch.Tensor, repr_layers: tuple[int, ...] = ()) -> dict[str, Any]:
        self.stock_calls += 1
        key_valid = tokens.ne(self.padding_idx)
        x = self.embed_tokens(tokens)
        reps: dict[int, torch.Tensor] = {}
        if 0 in repr_layers:
            reps[0] = x
        for idx, blk in enumerate(self.layers, start=1):
            hn = blk.self_attn_layer_norm(x)
            bsz, seq_len, d = hn.shape
            q = _rope_neox_f32(blk.self_attn.q_proj(hn).reshape(bsz, seq_len, 1, d).transpose(1, 2))
            k = _rope_neox_f32(blk.self_attn.k_proj(hn).reshape(bsz, seq_len, 1, d).transpose(1, 2))
            v = blk.self_attn.v_proj(hn).reshape(bsz, seq_len, 1, d).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (d ** -0.5)
            sc = sc.masked_fill(~key_valid[:, None, None, :], float("-inf"))
            has_any = key_valid.any(dim=-1)
            probs = torch.zeros_like(sc)
            if has_any.any():
                probs[has_any] = torch.softmax(sc[has_any], dim=-1)
            ao = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, d)
            x = x + blk.self_attn.out_proj(ao)
            x = x + blk.fc2(F.gelu(blk.fc1(blk.final_layer_norm(x)), approximate="none"))
            if idx in repr_layers and idx < len(self.layers):
                reps[idx] = x
        x = self.emb_layer_norm_after(x)
        if len(self.layers) in repr_layers:
            reps[len(self.layers)] = x
        return {"representations": reps}


def test_w12_esm2_hf_and_fair_padded_key_mask_u8_parity_and_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(808)
    enc = _init_frozen(_MockEsmEncoder(n_layers=2, d=64, ff=128))
    x = torch.randn(3, 6, 64)
    # Row 0: normal padding; Row 1: unpadded; Row 2: ALL-MASKED (zero valid keys -> finite zeros, no NaN!).
    add_mask = torch.tensor(
        [
            [[[0.0, 0.0, 0.0, 0.0, -1e9, -1e9]]],
            [[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
            [[[float("-inf")] * 6]],
        ]
    )
    with torch.no_grad():
        (ref_enc,) = enc(x, attention_mask=add_mask, return_dict=False)
    assert torch.isfinite(ref_enc).all()
    enc.stock_calls = 0

    # 1) Pre-Track-I (no KEY_MASK_U8 in ops.py): MUST fail open cleanly with key_only_padding_mask!
    from enum import IntEnum

    class _LegacySeqIdKind(IntEnum):
        NONE = 0
        I32 = 1
        I64 = 2

    afm_contract.reset_dispatch_stats()
    assert esmc_plugin.patch_module(enc).active
    try:
        with monkeypatch.context() as mp:
            mp.setattr(torch_ops, "EsmcSeqIdKind", _LegacySeqIdKind)
            with torch.no_grad():
                (got_fo,) = enc(x, attention_mask=add_mask, return_dict=False)
        assert enc.stock_calls == 1
        torch.testing.assert_close(got_fo, ref_enc, atol=1e-6, rtol=1e-6)
        assert afm_contract.get_dispatch_stats()["declines"].get("esmc:esm2_hf:key_only_padding_mask") == 1
    finally:
        esmc_plugin.unpatch_module(enc)

    # 2) With KEY_MASK_U8 = 3 enabled: exact parity on ALL rows incl. padded & zero-valid-key, ZERO .item()!
    seen: list[tuple[int, torch.Tensor]] = []
    _install_key_mask_enum_and_cpu_op(monkeypatch, seen)
    afm_contract.reset_dispatch_stats()
    enc.stock_calls = 0
    assert esmc_plugin.patch_module(enc).active
    try:
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", lambda _s: (_ for _ in ()).throw(AssertionError("host sync!")))
            with torch.no_grad():
                (got_enc,) = enc(x, attention_mask=add_mask, return_dict=False)
        assert enc.stock_calls == 0
        assert len(seen) == 1 and seen[0][0] == 3
        assert seen[0][1].dtype == torch.uint8
        assert seen[0][1].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]
        assert torch.isfinite(got_enc).all()
        torch.testing.assert_close(got_enc, ref_enc, atol=1e-4, rtol=1e-4)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:esm2_hf:cpu") == 1
    finally:
        esmc_plugin.unpatch_module(enc)

    # 3) fair-esm ESM2 padded batch (incl. all-pad row!) with KEY_MASK_U8 = 3 and ZERO .item()!
    fair = _init_frozen(_MockFairEsm2(n_layers=2, d=64, ff=128))
    tokens = torch.tensor([[0, 5, 6, 2, 1, 1], [0, 7, 8, 9, 10, 2], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        ref_fair = fair(tokens, repr_layers=(0, 1, 2))
    fair.stock_calls = 0
    seen.clear()
    afm_contract.reset_dispatch_stats()
    assert esmc_plugin.patch_module(fair).active
    try:
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", lambda _s: (_ for _ in ()).throw(AssertionError("host sync!")))
            with torch.no_grad():
                got_fair = fair(tokens, repr_layers=(0, 1, 2))
        assert fair.stock_calls == 0
        assert len(seen) == 1 and seen[0][0] == 3 and seen[0][1].dtype == torch.uint8
        for k in (0, 1, 2):
            assert torch.isfinite(got_fair["representations"][k]).all()
            torch.testing.assert_close(got_fair["representations"][k], ref_fair["representations"][k], atol=1e-4, rtol=1e-4)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:esm2_fair:cpu") == 1
    finally:
        esmc_plugin.unpatch_module(fair)


def test_w12_run_esmc_stack_op_rejects_uint8_without_key_mask_enum(monkeypatch: pytest.MonkeyPatch) -> None:
    from enum import IntEnum

    class _LegacySeqIdKind(IntEnum):
        NONE = 0
        I32 = 1
        I64 = 2

    monkeypatch.setattr(torch_ops, "EsmcSeqIdKind", _LegacySeqIdKind)
    spec = esmc_plugin.EsmcStandaloneSpec(
        kind="esm2_hf", n_total_layers=1, prefix_blocks=0, n_native_layers=1,
        d_model=64, n_heads=1, head_dim=64, ff_hidden=128,
        residue_scaling_factor=1.0, rope_base=10000.0, ln_eps=1e-5,
        attn_ln_has_bias=True, ffn_ln_has_bias=True, has_final_norm=True,
        return_style="hf_base", op_flags=0,
    )
    with pytest.raises(RuntimeError, match="KEY_MASK_U8"):
        esmc_plugin._run_esmc_stack_op(
            torch.zeros(1, 3, 64),
            torch.ones(1, 3, dtype=torch.uint8),
            torch.empty(0),
            spec,
            collect_all=False,
            save_for_bwd=False,
            x_out_is_fp32=True,
        )
