# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification for W6B-Worker-4: real ESM2-3B/650M C-ABI + wrapper & ESMC-600M wrapper fixes."""
from __future__ import annotations

import gc
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import _esmc_ref as ef2p
from ariax_formers.plugins import hf_esmfold
from ariax_formers.torch import ops as torch_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
ESMC_API_H = REPO_ROOT / "csrc" / "core" / "abi" / "afm_esmc_api.h"
ESMC_ENGINE_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.hpp"
ESMC_ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.cpp"
ESMC_TU_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer_tu.cu"


def _find_compiler(candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


# ---------------------------------------------------------------------------
# P1.1a — C-ABI layout, query_sizes, pack_slab_v2 validation, slab headers
# ---------------------------------------------------------------------------


def test_c11_header_syntax_and_no_forbidden_tokens() -> None:
    cc = _find_compiler(("clang", "gcc"))
    if cc is None:
        pytest.skip("No C compiler available")
    proc = subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(ESMC_API_H)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C11 header syntax failed:\n{proc.stderr}"

    tu_src = ESMC_TU_CU.read_text(encoding="utf-8")
    for bad in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize(", "getenv("):
        assert bad not in tu_src, f"Forbidden token {bad!r} in esmc_transformer_tu.cu"
    assert "erff(" in tu_src, "Expected exact erff GELU in esmc_transformer_tu.cu"


def test_cpp20_abi_layout_sizes_and_pack_v2_validation() -> None:
    cxx = _find_compiler(("clang++", "g++-16", "g++"))
    if cxx is None:
        pytest.skip("No C++20 compiler available")

    driver = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "csrc/core/abi/afm_esmc_api.h"
#include "csrc/core/engine/esmc_engine.hpp"

using namespace ariax_formers::esmc;

static AfmEsmcConfig make_cfg(
    uint32_t n_layers, uint32_t d_model, uint32_t n_heads, uint32_t ff_hidden,
    uint32_t B, uint32_t L, uint64_t op_flags, float rs = 1.0f,
    uint8_t attn_b = 1, uint8_t ffn_b = 1, uint8_t fp8 = 0) {
  AfmEsmcConfig cfg{};
  cfg.struct_bytes = sizeof(AfmEsmcConfig);
  cfg.arch_id = 120;
  cfg.n_layers = n_layers;
  cfg.d_model = d_model;
  cfg.n_heads = n_heads;
  cfg.head_dim = AFM_ESMC_HEAD_DIM;
  cfg.ff_hidden = ff_hidden;
  cfg.batch_size = B;
  cfg.seq_len = L;
  cfg.fp8_weight_mode = fp8;
  cfg.seq_id_kind = AFM_ESMC_SEQID_NONE;
  cfg.collect_all_hidden = 0;
  cfg.save_for_bwd = 1;
  cfg.residue_scaling_factor_f32 = rs;
  cfg.rope_base_f32 = 10000.0f;
  cfg.ln_eps_f32 = 1e-5f;
  cfg.attn_ln_has_bias = attn_b;
  cfg.ffn_ln_has_bias = ffn_b;
  cfg.x_in_is_fp32 = 0;
  cfg.x_out_is_fp32 = 0;
  cfg.op_flags = op_flags;
  return cfg;
}

int main() {
  static_assert(sizeof(AfmEsmcConfig) == 96 && alignof(AfmEsmcConfig) == 8);
  static_assert(sizeof(AfmEsmcSizes) == 88 && alignof(AfmEsmcSizes) == 8);
  static_assert(sizeof(AfmEsmcLayerRaw) == 80 && alignof(AfmEsmcLayerRaw) == 8);
  static_assert(sizeof(AfmEsmcLayerRawV2) == 112 && alignof(AfmEsmcLayerRawV2) == 8);
  static_assert(offsetof(AfmEsmcLayerRawV2, b_qkv) == 80);
  static_assert(offsetof(AfmEsmcLayerRawV2, b_o) == 88);
  static_assert(offsetof(AfmEsmcLayerRawV2, b_up) == 96);
  static_assert(offsetof(AfmEsmcLayerRawV2, b_down) == 104);
  static_assert(sizeof(AfmEsmcPackSlabArgs) == 168 && alignof(AfmEsmcPackSlabArgs) == 8);
  static_assert(sizeof(AfmEsmcPackSlabV2Args) == 168 && alignof(AfmEsmcPackSlabV2Args) == 8);
  static_assert(sizeof(AfmEsmcFwdArgs) == 208 && alignof(AfmEsmcFwdArgs) == 8);
  static_assert(sizeof(AfmEsmcBwdArgs) == 200 && alignof(AfmEsmcBwdArgs) == 8);
  static_assert(sizeof(EsmcSlabHeader) == 256);

  static_assert(AFM_ESM2_650M_D_MODEL == 1280u && AFM_ESM2_650M_N_HEADS == 20u);
  static_assert(AFM_ESM2_650M_N_LAYERS == 33u && AFM_ESM2_650M_FF_HIDDEN == 5120u);
  static_assert(AFM_ESM2_3B_D_MODEL == 2560u && AFM_ESM2_3B_N_HEADS == 40u);
  static_assert(AFM_ESM2_3B_N_LAYERS == 36u && AFM_ESM2_3B_FF_HIDDEN == 10240u);
  static_assert(AFM_ESMC_FLAG_GELU_EXACT == AFM_ESMC_FLAG_ACT_GELU);
  static_assert(AFM_ESMC_FLAG_NO_QK_LN == (1ULL << 7));
  static_assert(AFM_ESMC_FLAG_PROJ_BIAS == (1ULL << 8));
  assert(afm_esmc_api_version() == AFM_ESMC_API_VERSION);

  const uint64_t esm2_flags =
      AFM_ESMC_FLAG_ACT_GELU | AFM_ESMC_FLAG_LN_BIAS |
      AFM_ESMC_FLAG_NO_QK_LN | AFM_ESMC_FLAG_PROJ_BIAS |
      AFM_ESMC_FLAG_TAPE_RESIDENT;
  const uint64_t esm2_no_pb_flags =
      AFM_ESMC_FLAG_ACT_GELU | AFM_ESMC_FLAG_LN_BIAS |
      AFM_ESMC_FLAG_NO_QK_LN | AFM_ESMC_FLAG_TAPE_RESIDENT;
  const uint64_t esmc_gelu_qk_flags =
      AFM_ESMC_FLAG_ACT_GELU | AFM_ESMC_FLAG_LN_BIAS | AFM_ESMC_FLAG_TAPE_RESIDENT;
  const uint64_t esmc_swiglu_flags =
      AFM_ESMC_FLAG_LN_BIAS | AFM_ESMC_FLAG_TAPE_RESIDENT;

  // Query sizes for ESM2-3B and ESM2-650M.
  AfmEsmcConfig c3b_esm2 = make_cfg(36, 2560, 40, 10240, 2, 128, esm2_flags);
  AfmEsmcConfig c3b_nopb = make_cfg(36, 2560, 40, 10240, 2, 128, esm2_no_pb_flags);
  AfmEsmcConfig c3b_qkln = make_cfg(36, 2560, 40, 10240, 2, 128, esmc_gelu_qk_flags);
  AfmEsmcConfig c3b_swi  = make_cfg(36, 2560, 40, 10240, 2, 128, esmc_swiglu_flags);
  AfmEsmcConfig c650     = make_cfg(33, 1280, 20, 5120,  2, 128, esm2_flags);

  auto make_sizes = []() {
    AfmEsmcSizes s{};
    s.struct_bytes = sizeof(AfmEsmcSizes);
    return s;
  };
  AfmEsmcSizes s3b_esm2 = make_sizes(), s3b_nopb = make_sizes();
  AfmEsmcSizes s3b_qkln = make_sizes(), s3b_swi = make_sizes();
  AfmEsmcSizes s650 = make_sizes();
  assert(afm_esmc_query_sizes(&c3b_esm2, &s3b_esm2) == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&c3b_nopb, &s3b_nopb) == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&c3b_qkln, &s3b_qkln) == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&c3b_swi,  &s3b_swi)  == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&c650,     &s650)     == AFM_ESMC_OK);

  // NO_QK_LN shrinks slab stride (when no proj bias); PROJ_BIAS adds b_qkv+b_o+b_up+b_down.
  assert(s3b_nopb.block_stride_bytes < s3b_qkln.block_stride_bytes);
  assert(s3b_esm2.block_stride_bytes > s3b_nopb.block_stride_bytes);
  // GELU T1_RESIDENT tape is strictly smaller than SwiGLU T1_RESIDENT tape at same ff_hidden.
  assert(s3b_esm2.bwd_tape_bytes < s3b_swi.bwd_tape_bytes);
  assert(s650.slab_bytes > 0 && s650.slab_bytes % AFM_ESMC_ALIGN == 0);

  // Check exact block offsets & slab header mismatch rejection.
  EsmcBlockOffsets blk_esm2{}, blk_qkln{}, blk_nopb{};
  assert(esmc_compute_block_offsets(c3b_esm2, 0, &blk_esm2) == AFM_ESMC_OK);
  assert(esmc_compute_block_offsets(c3b_qkln, 0, &blk_qkln) == AFM_ESMC_OK);
  assert(esmc_compute_block_offsets(c3b_nopb, 0, &blk_nopb) == AFM_ESMC_OK);
  assert(blk_esm2.no_qk_ln == 1 && blk_esm2.has_proj_bias == 1);
  assert(blk_qkln.no_qk_ln == 0 && blk_qkln.has_proj_bias == 0);
  assert(blk_esm2.b_qkv > 0 && blk_esm2.b_o > blk_esm2.b_qkv &&
         blk_esm2.b_up > blk_esm2.b_o && blk_esm2.b_down > blk_esm2.b_up);
  // q_ln_w and k_ln_w occupy 0 bytes (offset 0) when no_qk_ln == 1; biases are 0 when !has_proj_bias.
  assert(blk_esm2.q_ln_w == 0 && blk_esm2.k_ln_w == 0 && blk_esm2.w_o > blk_esm2.w_qkv);
  assert(blk_nopb.b_qkv == 0 && blk_nopb.b_o == 0 && blk_nopb.b_up == 0 && blk_nopb.b_down == 0);

  // Check FP8 endpoint BF16 block offsets also retain no_qk_ln / has_proj_bias.
  AfmEsmcConfig c3b_ep = make_cfg(
      36, 2560, 40, 10240, 1, 64,
      esm2_flags | AFM_ESMC_FLAG_FP8_BF16_ENDPOINTS, 1.0f, 1, 1, AFM_ESMC_FP8_WEIGHT_E4M3);
  EsmcBlockOffsets blk_ep_fp8{}, blk_ep_bf16{};
  assert(esmc_compute_block_offsets(c3b_ep, AFM_ESMC_FP8_WEIGHT_E4M3, &blk_ep_fp8) == AFM_ESMC_OK);
  assert(esmc_compute_block_offsets(c3b_ep, AFM_ESMC_FP8_OFF, &blk_ep_bf16) == AFM_ESMC_OK);
  assert(blk_ep_fp8.no_qk_ln == 1 && blk_ep_fp8.has_proj_bias == 1);
  assert(blk_ep_bf16.no_qk_ln == 1 && blk_ep_bf16.has_proj_bias == 1);

  EsmcSlabHeader hdr{};
  hdr.magic = kEsmcSlabMagic;
  hdr.api_version = AFM_ESMC_API_VERSION;
  hdr.arch_id = c3b_esm2.arch_id;
  hdr.n_layers = c3b_esm2.n_layers;
  hdr.d_model = c3b_esm2.d_model;
  hdr.n_heads = c3b_esm2.n_heads;
  hdr.head_dim = c3b_esm2.head_dim;
  hdr.ff_hidden = c3b_esm2.ff_hidden;
  hdr.eff_fp8_mode = c3b_esm2.fp8_weight_mode;
  hdr.attn_ln_has_bias = 1;
  hdr.ffn_ln_has_bias = 1;
  hdr.act_is_gelu = 1;
  hdr.fp8_bf16_endpoints = 0;
  hdr.no_qk_ln = 1;
  hdr.has_proj_bias = 1;
  hdr.data_offset = blk_esm2.data_offset;
  hdr.block_stride_bytes = blk_esm2.block_stride_bytes;
  hdr.total_slab_bytes = blk_esm2.total_slab_bytes;
  assert(esmc_slab_header_matches(hdr, c3b_esm2, blk_esm2));
  hdr.no_qk_ln = 0;
  assert(!esmc_slab_header_matches(hdr, c3b_esm2, blk_esm2));
  hdr.no_qk_ln = 1;
  hdr.has_proj_bias = 0;
  assert(!esmc_slab_header_matches(hdr, c3b_esm2, blk_esm2));
  assert(!esmc_slab_header_matches(hdr, c3b_qkln, blk_qkln));

  // Pack validation (AFM_ESMC_HAS_CUDA=0 returns UNSUPPORTED_ARCH iff args pass validation).
  alignas(256) uint8_t dummy_slab[256] = {};
  uint8_t dummy_buf[64] = {};
  auto* df = reinterpret_cast<const float*>(dummy_buf);

  AfmEsmcLayerRaw leg_layer{};
  leg_layer.attn_ln_w = df;
  leg_layer.attn_ln_b = df;
  leg_layer.w_qkv = dummy_buf;
  leg_layer.q_ln_w = df;
  leg_layer.k_ln_w = df;
  leg_layer.w_o = dummy_buf;
  leg_layer.ffn_ln_w = df;
  leg_layer.ffn_ln_b = df;
  leg_layer.w_12 = dummy_buf;
  leg_layer.w_3 = dummy_buf;

  // Legacy pack_slab MUST reject PROJ_BIAS.
  AfmEsmcPackSlabArgs leg_args{};
  leg_args.struct_bytes = sizeof(AfmEsmcPackSlabArgs);
  leg_args.cfg = make_cfg(1, 64, 1, 128, 1, 8, esm2_flags);
  leg_args.layers = &leg_layer;
  leg_args.layer_start = 0;
  leg_args.layer_count = 1;
  leg_args.out_slab = dummy_slab;
  AfmEsmcSizes s_small = make_sizes();
  assert(afm_esmc_query_sizes(&leg_args.cfg, &s_small) == AFM_ESMC_OK);
  std::vector<uint8_t> slab_vec(s_small.slab_bytes + 256);
  uintptr_t addr = reinterpret_cast<uintptr_t>(slab_vec.data());
  void* aligned_slab = reinterpret_cast<void*>((addr + 255ULL) & ~255ULL);
  leg_args.out_slab = aligned_slab;
  leg_args.out_slab_bytes = s_small.slab_bytes;
  assert(afm_esmc_pack_slab(&leg_args, nullptr) == AFM_ESMC_ERR_INVALID_ARG);

  // V2 pack_slab allows NULL q_ln_w/k_ln_w under NO_QK_LN (passes arg validation -> UNSUPPORTED_ARCH).
  AfmEsmcLayerRawV2 v2_layer{};
  v2_layer.attn_ln_w = df;
  v2_layer.attn_ln_b = df;
  v2_layer.w_qkv = dummy_buf;
  v2_layer.q_ln_w = nullptr;
  v2_layer.k_ln_w = nullptr;
  v2_layer.w_o = dummy_buf;
  v2_layer.ffn_ln_w = df;
  v2_layer.ffn_ln_b = df;
  v2_layer.w_12 = dummy_buf;
  v2_layer.w_3 = dummy_buf;
  v2_layer.b_qkv = df;
  v2_layer.b_o = df;
  v2_layer.b_up = nullptr;  // individually nullable under PROJ_BIAS
  v2_layer.b_down = df;

  AfmEsmcPackSlabV2Args v2_args{};
  v2_args.struct_bytes = sizeof(AfmEsmcPackSlabV2Args);
  v2_args.cfg = leg_args.cfg;
  v2_args.layers = &v2_layer;
  v2_args.layer_start = 0;
  v2_args.layer_count = 1;
  v2_args.out_slab = aligned_slab;
  v2_args.out_slab_bytes = s_small.slab_bytes;
  assert(afm_esmc_pack_slab_v2(&v2_args, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);

  // Without NO_QK_LN, NULL q_ln_w/k_ln_w MUST be rejected.
  AfmEsmcConfig cfg_req_qk = make_cfg(1, 64, 1, 128, 1, 8, esmc_gelu_qk_flags | AFM_ESMC_FLAG_PROJ_BIAS);
  AfmEsmcSizes s_qk = make_sizes();
  assert(afm_esmc_query_sizes(&cfg_req_qk, &s_qk) == AFM_ESMC_OK);
  v2_args.cfg = cfg_req_qk;
  v2_args.out_slab_bytes = s_qk.slab_bytes;
  assert(afm_esmc_pack_slab_v2(&v2_args, nullptr) == AFM_ESMC_ERR_INVALID_ARG);

  // Without PROJ_BIAS, non-null biases MUST be rejected.
  AfmEsmcConfig cfg_no_pb = make_cfg(1, 64, 1, 128, 1, 8, esm2_no_pb_flags);
  AfmEsmcSizes s_nopb = make_sizes();
  assert(afm_esmc_query_sizes(&cfg_no_pb, &s_nopb) == AFM_ESMC_OK);
  v2_args.cfg = cfg_no_pb;
  v2_args.out_slab_bytes = s_nopb.slab_bytes;
  assert(afm_esmc_pack_slab_v2(&v2_args, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  v2_layer.b_qkv = nullptr;
  v2_layer.b_o = nullptr;
  v2_layer.b_up = nullptr;
  v2_layer.b_down = nullptr;
  assert(afm_esmc_pack_slab_v2(&v2_args, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);

  std::printf("OK\n");
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "probe.cpp"
        bin_path = Path(td) / "probe"
        src_path.write_text(driver, encoding="utf-8")
        cmd = [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
            "-DAFM_ESMC_HAS_CUDA=0",
            f"-I{REPO_ROOT}",
            str(src_path),
            str(ESMC_ENGINE_CPP),
            "-o", str(bin_path),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C++20 compile failed:\n{comp.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"Probe failed:\n{run.stdout}\n{run.stderr}"
        assert run.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# P1.1a — Mock HuggingFace ESM2 (exact facebook/esm2_t36_3B_UR50D layout)
# ---------------------------------------------------------------------------


def _hf_esm2_rope(x_bhl: torch.Tensor, rope_base: float = 10000.0) -> torch.Tensor:
    xf = x_bhl.float()
    seq_len = int(xf.shape[2])
    hd = int(xf.shape[3])
    half = hd // 2
    pos = torch.arange(seq_len, device=xf.device, dtype=torch.float32)
    inv_freq = 1.0 / (float(rope_base) ** (torch.arange(0, hd, 2, device=xf.device, dtype=torch.float32) / float(hd)))
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().view(1, 1, seq_len, half)
    sin = freqs.sin().view(1, 1, seq_len, half)
    x0, x1 = xf[..., :half], xf[..., half:]
    return torch.cat((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1)


class _MockEsmSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, bias: bool = True, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.num_attention_heads = n_heads
        self.attention_head_size = d_model // n_heads
        self.all_head_size = d_model
        self.query = nn.Linear(d_model, d_model, bias=bias)
        self.key = nn.Linear(d_model, d_model, bias=bias)
        self.value = nn.Linear(d_model, d_model, bias=bias)
        self.rotary_embeddings = SimpleNamespace(base=rope_base)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, d = hidden_states.shape
        q = self.query(hidden_states).view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        k = self.key(hidden_states).view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        v = self.value(hidden_states).view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        q = _hf_esm2_rope(q, rope_base=float(self.rotary_embeddings.base))
        k = _hf_esm2_rope(k, rope_base=float(self.rotary_embeddings.base))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.attention_head_size))
        if attention_mask is not None:
            # Match real HuggingFace EsmSelfAttention: masks KEYS only (queries stay active).
            if attention_mask.ndim == 2:
                valid_k = attention_mask if attention_mask.dtype == torch.bool else (attention_mask > 0)
                scores = scores.masked_fill(~valid_k[:, None, None, :], -1e9)
            elif attention_mask.ndim == 4:
                if attention_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attention_mask, -1e9)
                elif attention_mask.is_floating_point():
                    scores = scores + attention_mask.to(dtype=scores.dtype)
                else:
                    scores = scores.masked_fill(~(attention_mask > 0), -1e9)
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d)
        return ctx


class _MockEsmSelfOutput(nn.Module):
    def __init__(self, d_model: int, *, bias: bool = True) -> None:
        super().__init__()
        self.dense = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.dense(hidden_states) + input_tensor


class _MockEsmAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, bias: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.self = _MockEsmSelfAttention(d_model, n_heads, bias=bias)
        self.output = _MockEsmSelfOutput(d_model, bias=bias)
        self.LayerNorm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        ln_out = self.LayerNorm(hidden_states)
        ctx = self.self(ln_out, attention_mask=attention_mask)
        return self.output(ctx, hidden_states)


class _MockEsmIntermediate(nn.Module):
    def __init__(self, d_model: int, ff_hidden: int, *, bias: bool = True) -> None:
        super().__init__()
        self.dense = nn.Linear(d_model, ff_hidden, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(hidden_states), approximate="none")


class _MockEsmOutput(nn.Module):
    def __init__(self, ff_hidden: int, d_model: int, *, bias: bool = True) -> None:
        super().__init__()
        self.dense = nn.Linear(ff_hidden, d_model, bias=bias)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.dense(hidden_states) + input_tensor


class _MockEsmLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_hidden: int, *, bias: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.attention = _MockEsmAttention(d_model, n_heads, bias=bias, eps=eps)
        self.intermediate = _MockEsmIntermediate(d_model, ff_hidden, bias=bias)
        self.output = _MockEsmOutput(ff_hidden, d_model, bias=bias)
        self.LayerNorm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.attention(hidden_states, attention_mask=attention_mask)
        return self.output(self.intermediate(self.LayerNorm(h)), h)


class _MockEsmEncoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, ff_hidden: int, *, bias: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=n_layers,
            hidden_size=d_model,
            num_attention_heads=n_heads,
            intermediate_size=ff_hidden,
            layer_norm_eps=eps,
            emb_layer_norm_before=False,
            position_embedding_type="rotary",
            hidden_act="gelu",
        )
        self.layer = nn.ModuleList([_MockEsmLayer(d_model, n_heads, ff_hidden, bias=bias, eps=eps) for _ in range(n_layers)])
        self.emb_layer_norm_after = nn.LayerNorm(d_model, eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: Any = None,
        encoder_hidden_states: Any = None,
        encoder_attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: Any = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> Any:
        _ = (head_mask, encoder_hidden_states, encoder_attention_mask, past_key_values, use_cache, output_attentions)
        all_h: list[torch.Tensor] | None = [] if output_hidden_states else None
        h = hidden_states
        for blk in self.layer:
            if all_h is not None:
                all_h.append(h)
            h = blk(h, attention_mask=attention_mask)
        h = self.emb_layer_norm_after(h)
        if all_h is not None:
            all_h.append(h)
            h_tup = tuple(all_h)
        else:
            h_tup = None
        if not return_dict:
            return (h, h_tup) if h_tup is not None else (h,)
        return hf_esmfold._Esm2EncoderOutput(last_hidden_state=h, hidden_states=h_tup)


class _MockEsmModel(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, ff_hidden: int, *, bias: bool = True) -> None:
        super().__init__()
        self.encoder = _MockEsmEncoder(n_layers, d_model, n_heads, ff_hidden, bias=bias)
        self.config = self.encoder.config


def _init_mock_esm2(model: _MockEsmModel, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "bias" in name:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.25)
            elif "LayerNorm.weight" in name or "emb_layer_norm_after.weight" in name:
                p.copy_(1.0 + torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.1)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)


def test_esm2_extract_weights_and_forward_backward_parity() -> None:
    torch.manual_seed(7)
    # 2-layer head_dim=64 ESM2 mock (same per-head geometry as esm2_t36_3B & esm2_t33_650M).
    model = _MockEsmModel(n_layers=2, d_model=128, n_heads=2, ff_hidden=512, bias=True).eval()
    _init_mock_esm2(model, seed=11)
    for p in model.parameters():
        p.requires_grad_(False)

    spec = hf_esmfold.detect_hf_esm2_encoder(model)
    assert spec is not None
    assert spec.native_compatible is True
    assert (spec.n_layers, spec.d_model, spec.n_heads, spec.head_dim, spec.ff_hidden) == (2, 128, 2, 64, 512)
    assert spec.has_emb_layer_norm_after is True

    layers = hf_esmfold.extract_hf_esm2_weights(model)
    assert len(layers) == 2
    blk0 = model.encoder.layer[0]
    assert torch.equal(layers[0]["attn_ln_w"], blk0.attention.LayerNorm.weight)
    assert torch.equal(layers[0]["attn_ln_b"], blk0.attention.LayerNorm.bias)
    assert torch.equal(layers[0]["ffn_ln_w"], blk0.LayerNorm.weight)
    assert torch.equal(layers[0]["ffn_ln_b"], blk0.LayerNorm.bias)
    assert torch.equal(
        layers[0]["w_qkv"],
        torch.cat((blk0.attention.self.query.weight, blk0.attention.self.key.weight, blk0.attention.self.value.weight), dim=0),
    )
    assert torch.equal(
        layers[0]["b_qkv"],
        torch.cat((blk0.attention.self.query.bias, blk0.attention.self.key.bias, blk0.attention.self.value.bias), dim=0),
    )
    assert torch.equal(layers[0]["w_o"], blk0.attention.output.dense.weight)
    assert torch.equal(layers[0]["b_o"], blk0.attention.output.dense.bias)
    assert torch.equal(layers[0]["w_12"], blk0.intermediate.dense.weight)
    assert torch.equal(layers[0]["b_up"], blk0.intermediate.dense.bias)
    assert torch.equal(layers[0]["w_3"], blk0.output.dense.weight)
    assert torch.equal(layers[0]["b_down"], blk0.output.dense.bias)

    x0 = torch.randn(2, 9, 128, dtype=torch.float32)
    mask_2d_all1 = torch.ones((2, 9), dtype=torch.int64)
    mask_4d_all0 = torch.zeros((2, 1, 1, 9), dtype=torch.float32)
    g_out = torch.randn_like(x0)

    # Unpatched reference forward & backward (all-1s unmasked).
    x_ref = x0.clone().requires_grad_(True)
    ref_out = model.encoder(x_ref, attention_mask=mask_2d_all1, output_hidden_states=True, return_dict=True)
    ref_out.last_hidden_state.backward(g_out)
    dx_ref = x_ref.grad.detach().clone()

    # Patch via accelerate_hf_esm2.
    orig_fwd = model.encoder.forward
    hf_esmfold.reset_hf_esmfold_stats()
    res = hf_esmfold.accelerate_hf_esm2(model, strict=True)
    assert res.active is True and res.reason == "patched_esm2_encoder"
    assert model.encoder.forward is not orig_fwd

    try:
        # Unmasked 2D all-1s mask, output_hidden_states=False, F+B runs natively.
        x_pat = x0.clone().requires_grad_(True)
        pat_fb = model.encoder(x_pat, attention_mask=mask_2d_all1, output_hidden_states=False, return_dict=True)
        assert pat_fb.hidden_states is None
        assert torch.allclose(pat_fb.last_hidden_state, ref_out.last_hidden_state, atol=1e-4, rtol=1e-4)
        pat_fb.last_hidden_state.backward(g_out)
        assert x_pat.grad is not None
        assert torch.allclose(x_pat.grad, dx_ref, atol=1e-4, rtol=1e-4)
        assert _cos_sim(x_pat.grad, dx_ref) > 0.99999
        st = hf_esmfold.get_hf_esmfold_stats()
        assert st["esm2_native_calls"] == 1
        assert st["esm2_bwd_calls"] == 1
        assert st["esm2_fallbacks"] == 0

        # output_hidden_states=True under no_grad runs natively (all intermediate states match).
        with torch.no_grad():
            pat_hid = model.encoder(x0, attention_mask=mask_2d_all1, output_hidden_states=True, return_dict=True)
            assert pat_hid.hidden_states is not None and len(pat_hid.hidden_states) == 3
            assert torch.allclose(pat_hid.last_hidden_state, ref_out.last_hidden_state, atol=1e-4, rtol=1e-4)
            for h_p, h_r in zip(pat_hid.hidden_states, ref_out.hidden_states):
                assert torch.allclose(h_p, h_r, atol=1e-4, rtol=1e-4)

            # 4D all-0.0 float mask, return_dict=False, and None mask all run natively.
            t4 = model.encoder(x0, attention_mask=mask_4d_all0, output_hidden_states=False, return_dict=False)
            assert isinstance(t4, tuple) and len(t4) == 1
            assert torch.allclose(t4[0], ref_out.last_hidden_state, atol=1e-4, rtol=1e-4)

            t_nomask = model.encoder(x0, attention_mask=None, output_hidden_states=True, return_dict=False)
            assert isinstance(t_nomask, tuple) and len(t_nomask) == 2 and len(t_nomask[1]) == 3

            # Verify BF16 forward stays finite and close natively.
            bf_out = model.encoder(x0.bfloat16(), attention_mask=mask_2d_all1, return_dict=True).last_hidden_state
            assert bf_out.dtype == torch.bfloat16 and torch.isfinite(bf_out).all()
            assert _cos_sim(bf_out, ref_out.last_hidden_state) > 0.999

        st_nat = hf_esmfold.get_hf_esmfold_stats()
        assert st_nat["esm2_native_calls"] == 5
        assert st_nat["esm2_fallbacks"] == 0

        # Verify fail-open when grad is required on encoder weights.
        model.encoder.layer[0].attention.self.query.weight.requires_grad_(True)
        out_wgrad = model.encoder(x0, attention_mask=mask_2d_all1, return_dict=True).last_hidden_state
        assert out_wgrad.requires_grad is True
        model.encoder.layer[0].attention.self.query.weight.requires_grad_(False)
        assert hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"] == 1
    finally:
        u = hf_esmfold.unpatch_module(model)
        assert u.active is False and u.reason == "unpatched"
        assert model.encoder.forward == orig_fwd
        assert not hasattr(model.encoder, "_afm_esm2_slab_cache")


def _make_frozen_mock_esm2(seed: int = 13) -> _MockEsmModel:
    model = _MockEsmModel(n_layers=2, d_model=128, n_heads=2, ff_hidden=512, bias=True).eval()
    _init_mock_esm2(model, seed=seed)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _unpatched_esm2_ref(model: _MockEsmModel, x: torch.Tensor, **kwargs: Any) -> Any:
    return type(model.encoder).forward(model.encoder, x, **kwargs)


def test_esm2_p0_1_stale_weights_reload_mutation_stride_and_inference_param() -> None:
    torch.manual_seed(21)
    model = _make_frozen_mock_esm2(seed=19)
    x = torch.randn(1, 7, 128, dtype=torch.float32)

    hf_esmfold.reset_hf_esmfold_stats()
    assert hf_esmfold.accelerate_hf_esm2(model, strict=True).active is True
    try:
        with torch.no_grad():
            y0 = model.encoder(x).last_hidden_state
            r0 = _unpatched_esm2_ref(model, x).last_hidden_state
            assert torch.allclose(y0, r0, atol=1e-4, rtol=1e-4)
            assert len(model.encoder._afm_esm2_slab_cache) == 1

            # 1) Full parent model.load_state_dict reload (epoch bump + cache invalidation).
            model2 = _make_frozen_mock_esm2(seed=99)
            epoch_before = getattr(model.encoder, "_afm_weight_epoch", 0)
            model.load_state_dict(model2.state_dict(), strict=True)
            assert getattr(model.encoder, "_afm_weight_epoch", 0) == epoch_before + 1
            y1 = model.encoder(x).last_hidden_state
            r1 = _unpatched_esm2_ref(model, x).last_hidden_state
            assert not torch.allclose(y1, y0)
            assert torch.allclose(y1, r1, atol=1e-4, rtol=1e-4)
            assert len(model.encoder._afm_esm2_slab_cache) == 1

            # 2) Direct encoder.load_state_dict(..., assign=True).
            model3 = _make_frozen_mock_esm2(seed=123)
            model.encoder.load_state_dict(model3.encoder.state_dict(), strict=True, assign=True)
            assert getattr(model.encoder, "_afm_weight_epoch", 0) == epoch_before + 2
            y2 = model.encoder(x).last_hidden_state
            r2 = _unpatched_esm2_ref(model, x).last_hidden_state
            assert not torch.allclose(y2, y1)
            assert torch.allclose(y2, r2, atol=1e-4, rtol=1e-4)

            # 3) In-place weight mutation (normal & inside torch.inference_mode()).
            model.encoder.layer[0].attention.self.query.weight.add_(0.2)
            y3 = model.encoder(x).last_hidden_state
            r3 = _unpatched_esm2_ref(model, x).last_hidden_state
            assert not torch.allclose(y3, y2)
            assert torch.allclose(y3, r3, atol=1e-4, rtol=1e-4)

            with torch.inference_mode():
                model.encoder.layer[1].output.dense.weight.add_(-0.15)
                y4 = model.encoder(x).last_hidden_state
                r4 = _unpatched_esm2_ref(model, x).last_hidden_state
            assert not torch.allclose(y4, y3)
            assert torch.allclose(y4, r4, atol=1e-4, rtol=1e-4)

            # 4) Stride-only change on a weight parameter (non-contiguous transposed layout).
            orig_w = model.encoder.layer[0].attention.output.dense.weight.detach().clone()
            t_view = orig_w.t().contiguous().t()
            assert t_view.shape == orig_w.shape and t_view.stride() != orig_w.stride()
            t_view.add_(0.1)
            model.encoder.layer[0].attention.output.dense.weight = nn.Parameter(t_view, requires_grad=False)
            y5 = model.encoder(x).last_hidden_state
            r5 = _unpatched_esm2_ref(model, x).last_hidden_state
            assert not torch.allclose(y5, y4)
            assert torch.allclose(y5, r5, atol=1e-4, rtol=1e-4)

            # 5) Inference-mode created parameter MUST bypass slab caching cleanly.
            model.encoder._afm_esm2_slab_cache.clear()
            with torch.inference_mode():
                inf_w = nn.Parameter(torch.randn_like(orig_w) * 0.05, requires_grad=False)
                assert inf_w.is_inference()
                model.encoder.layer[0].attention.self.value.weight = inf_w
                y_inf1 = model.encoder(x).last_hidden_state
                r_inf1 = _unpatched_esm2_ref(model, x).last_hidden_state
                assert torch.allclose(y_inf1, r_inf1, atol=1e-4, rtol=1e-4)
                assert len(model.encoder._afm_esm2_slab_cache) == 0

                inf_w.add_(0.25)
                y_inf2 = model.encoder(x).last_hidden_state
                r_inf2 = _unpatched_esm2_ref(model, x).last_hidden_state
                assert not torch.allclose(y_inf2, y_inf1)
                assert torch.allclose(y_inf2, r_inf2, atol=1e-4, rtol=1e-4)
                assert len(model.encoder._afm_esm2_slab_cache) == 0
    finally:
        hf_esmfold.unpatch_module(model)


def test_esm2_p0_2_backward_after_inference_warmup() -> None:
    from ariax_formers.plugins import boltz2, boltzgen

    torch.manual_seed(31)
    model = _make_frozen_mock_esm2(seed=29)
    x0 = torch.randn(1, 6, 128, dtype=torch.float32)
    g = torch.randn_like(x0)
    x_ref = x0.clone().requires_grad_(True)
    _unpatched_esm2_ref(model, x_ref).last_hidden_state.backward(g)
    dx_ref = x_ref.grad.detach().clone()

    saved_ws = dict(boltz2._WS_CACHE)
    saved_ni = dict(boltzgen._NON_INF_WS_CACHE)
    hf_esmfold.reset_hf_esmfold_stats()
    assert hf_esmfold.accelerate_hf_esm2(model, strict=True).active is True
    try:
        # Case A: Fresh workspace warmup inside torch.inference_mode() -> F+B outside.
        boltz2._WS_CACHE.clear()
        boltzgen._NON_INF_WS_CACHE.clear()
        with torch.inference_mode():
            _ = model.encoder(x0).last_hidden_state
        x_a = x0.clone().requires_grad_(True)
        model.encoder(x_a).last_hidden_state.backward(g)
        assert x_a.grad is not None and torch.allclose(x_a.grad, dx_ref, atol=1e-4, rtol=1e-4)

        # Case B: Pre-poisoned boltz2._WS_CACHE holding an InferenceTensor -> F+B still works.
        boltz2._WS_CACHE.clear()
        boltzgen._NON_INF_WS_CACHE.clear()
        with torch.inference_mode():
            poisoned = boltz2._get_workspace(torch.device("cpu"))
            assert poisoned.is_inference()
        x_b = x0.clone().requires_grad_(True)
        model.encoder(x_b).last_hidden_state.backward(g)
        assert x_b.grad is not None and torch.allclose(x_b.grad, dx_ref, atol=1e-4, rtol=1e-4)

        # Case C: Direct torch_ops.esm2_forward with inference-mode slab/ws/sequence_id.
        layers = hf_esmfold.extract_hf_esm2_weights(model)
        with torch.inference_mode():
            inf_slab = torch_ops.pack_esmc_slab(
                layers, device="cpu", d_model=128, n_heads=2, ff_hidden=512,
                residue_scaling_factor=1.0, attn_ln_has_bias=True, ffn_ln_has_bias=True,
                op_flags=torch_ops.ESM2_OP_FLAGS,
            )
            inf_ws = torch.empty((256,), dtype=torch.uint8)
            inf_sid = torch.zeros((1, 6), dtype=torch.int32)
            assert inf_ws.is_inference() and inf_sid.is_inference()
        x_c = x0.clone().requires_grad_(True)
        y_c, _, _ = torch_ops.esm2_forward(
            x_c, inf_slab, inf_ws,
            n_layers=2, n_heads=2, ff_hidden=512,
            sequence_id=inf_sid, save_for_bwd=True, x_out_is_fp32=True,
        )
        y_c.backward(g)
        assert x_c.grad is not None and torch.isfinite(x_c.grad).all()
    finally:
        hf_esmfold.unpatch_module(model)
        boltz2._WS_CACHE.clear()
        boltz2._WS_CACHE.update(saved_ws)
        boltzgen._NON_INF_WS_CACHE.clear()
        boltzgen._NON_INF_WS_CACHE.update(saved_ni)


def test_esm2_p0_3_output_hidden_states_grad_falls_back_cleanly() -> None:
    torch.manual_seed(41)
    model = _make_frozen_mock_esm2(seed=37)
    x0 = torch.randn(1, 7, 128, dtype=torch.float32)

    x_ref = x0.clone().requires_grad_(True)
    ref_out = _unpatched_esm2_ref(model, x_ref, output_hidden_states=True, return_dict=True)
    # Loss ONLY on intermediate hidden states (would silently drop to zero without fallback).
    ref_loss = sum(h.pow(2).mean() for h in ref_out.hidden_states[:-1])
    ref_loss.backward()
    dx_ref = x_ref.grad.detach().clone()
    assert float(dx_ref.abs().sum().item()) > 0.0

    hf_esmfold.reset_hf_esmfold_stats()
    assert hf_esmfold.accelerate_hf_esm2(model, strict=True).active is True
    try:
        x_pat = x0.clone().requires_grad_(True)
        pat_out = model.encoder(x_pat, output_hidden_states=True, return_dict=True)
        assert pat_out.hidden_states is not None and len(pat_out.hidden_states) == 3
        pat_loss = sum(h.pow(2).mean() for h in pat_out.hidden_states[:-1])
        pat_loss.backward()
        assert x_pat.grad is not None
        assert torch.allclose(x_pat.grad, dx_ref, atol=1e-6, rtol=1e-6)
        st = hf_esmfold.get_hf_esmfold_stats()
        assert st["esm2_fallbacks"] == 1
        assert st["esm2_native_calls"] == 0

        # Without grads, output_hidden_states=True still takes the native path.
        with torch.no_grad():
            _ = model.encoder(x0, output_hidden_states=True, return_dict=True)
        st2 = hf_esmfold.get_hf_esmfold_stats()
        assert st2["esm2_native_calls"] == 1
        assert st2["esm2_fallbacks"] == 1
    finally:
        hf_esmfold.unpatch_module(model)


def test_esm2_p0_4_padding_mask_key_only_and_additive_bias_fallback() -> None:
    torch.manual_seed(53)
    model = _make_frozen_mock_esm2(seed=47)
    x0 = torch.randn(2, 8, 128, dtype=torch.float32)

    # Sanity: confirm mock models real HF key-only masking (padded query still has non-zero grad).
    mask_2d_part = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.int64)
    x_chk = x0.clone().requires_grad_(True)
    y_chk = _unpatched_esm2_ref(model, x_chk, attention_mask=mask_2d_part).last_hidden_state
    y_chk[:, 6:, :].sum().backward()
    assert float(x_chk.grad[:, :4, :].abs().sum().item()) > 0.0

    native_masks: list[Any] = [
        None,
        torch.ones((2, 8), dtype=torch.int64),
        torch.ones((2, 8), dtype=torch.bool),
        torch.zeros((2, 1, 1, 8), dtype=torch.float32),
        torch.zeros((2, 1, 1, 8), dtype=torch.bfloat16),
        torch.ones((2, 1, 1, 8), dtype=torch.bool),
    ]
    m_bias = torch.zeros((2, 1, 1, 8), dtype=torch.float32)
    m_bias[0, 0, 0, 7] = -0.5
    m_pos = torch.zeros((2, 1, 1, 8), dtype=torch.float32)
    m_pos[1, 0, 0, 3] = 0.5
    m_nan = torch.zeros((2, 1, 1, 8), dtype=torch.float32)
    m_nan[0, 0, 0, 2] = float("nan")
    m_2d_nonbin = torch.ones((2, 8), dtype=torch.float32)
    m_2d_nonbin[0, 5] = 0.5
    fallback_masks: list[Any] = [
        mask_2d_part,
        mask_2d_part.bool(),
        torch.where(mask_2d_part[:, None, None, :] > 0, 0.0, -1e4).float(),
        torch.where(mask_2d_part[:, None, None, :] > 0, 0.0, float("-inf")).float(),
        m_bias,
        m_pos,
        m_nan,
        torch.ones((2, 1, 1, 8), dtype=torch.int64),
        m_2d_nonbin,
        torch.ones((2, 1, 8, 8), dtype=torch.float32),
    ]

    hf_esmfold.reset_hf_esmfold_stats()
    assert hf_esmfold.accelerate_hf_esm2(model, strict=True).active is True
    try:
        # All unmasked masks run natively.
        with torch.no_grad():
            for i, m in enumerate(native_masks):
                ref = _unpatched_esm2_ref(model, x0, attention_mask=m).last_hidden_state
                pat = model.encoder(x0, attention_mask=m).last_hidden_state
                assert torch.allclose(pat, ref, atol=1e-4, rtol=1e-4), f"native mask idx {i}"
        st_nat = hf_esmfold.get_hf_esmfold_stats()
        assert st_nat["esm2_native_calls"] == len(native_masks)
        assert st_nat["esm2_fallbacks"] == 0

        # Every masked / biased / ambiguous mask falls back cleanly with exact parity.
        for i, m in enumerate(fallback_masks):
            with torch.no_grad():
                ref = _unpatched_esm2_ref(model, x0, attention_mask=m).last_hidden_state
                pat = model.encoder(x0, attention_mask=m).last_hidden_state
                assert torch.equal(pat, ref) or torch.allclose(pat, ref, atol=1e-6, rtol=1e-6, equal_nan=True), (
                    f"fallback mask idx {i}"
                )
        st_fb = hf_esmfold.get_hf_esmfold_stats()
        assert st_fb["esm2_native_calls"] == len(native_masks)
        assert st_fb["esm2_fallbacks"] == len(fallback_masks)

        # Partial 2D mask F+B also falls back and matches real HF key-only gradients exactly.
        g = torch.randn_like(x0)
        x_r = x0.clone().requires_grad_(True)
        _unpatched_esm2_ref(model, x_r, attention_mask=mask_2d_part).last_hidden_state.backward(g)
        x_p = x0.clone().requires_grad_(True)
        model.encoder(x_p, attention_mask=mask_2d_part).last_hidden_state.backward(g)
        assert torch.allclose(x_p.grad, x_r.grad, atol=1e-6, rtol=1e-6)
        assert hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"] == len(fallback_masks) + 1
        assert hf_esmfold.get_hf_esmfold_stats()["esm2_native_calls"] == len(native_masks)
    finally:
        hf_esmfold.unpatch_module(model)


def test_esm2_p1_3_head_mask_none_list_runs_native() -> None:
    torch.manual_seed(61)
    model = _make_frozen_mock_esm2(seed=59)
    x0 = torch.randn(1, 7, 128, dtype=torch.float32)

    hf_esmfold.reset_hf_esmfold_stats()
    assert hf_esmfold.accelerate_hf_esm2(model, strict=True).active is True
    try:
        with torch.no_grad():
            ref = _unpatched_esm2_ref(model, x0).last_hidden_state
            out_list = model.encoder(x0, head_mask=[None, None]).last_hidden_state
            out_tup = model.encoder(x0, head_mask=(None, None)).last_hidden_state
            assert torch.allclose(out_list, ref, atol=1e-4, rtol=1e-4)
            assert torch.allclose(out_tup, ref, atol=1e-4, rtol=1e-4)
            assert hf_esmfold.get_hf_esmfold_stats()["esm2_native_calls"] == 2
            assert hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"] == 0

            # Non-None head_mask falls back cleanly.
            _ = model.encoder(x0, head_mask=[None, torch.ones(2)])
            _ = model.encoder(x0, head_mask=torch.ones(2, 2))
            assert hf_esmfold.get_hf_esmfold_stats()["esm2_native_calls"] == 2
            assert hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"] == 2
    finally:
        hf_esmfold.unpatch_module(model)


def test_esm2_p1_4_model_and_slab_gc_no_leak() -> None:
    def _build_patch_and_run() -> tuple[weakref.ReferenceType[Any], weakref.ReferenceType[Any], weakref.ReferenceType[Any]]:
        m = _make_frozen_mock_esm2(seed=67)
        assert hf_esmfold.accelerate_hf_esm2(m, strict=True).active is True
        x = torch.randn(1, 5, 128, dtype=torch.float32)
        with torch.no_grad():
            _ = m.encoder(x)
        assert len(m.encoder._afm_esm2_slab_cache) == 1
        _param_sig, slab = next(iter(m.encoder._afm_esm2_slab_cache.values()))
        # Trigger load_state_dict post-hook and re-populate slab to confirm hook creates no cycle.
        m.load_state_dict(m.state_dict(), strict=True)
        with torch.no_grad():
            _ = m.encoder(x)
        _param_sig2, slab2 = next(iter(m.encoder._afm_esm2_slab_cache.values()))
        assert slab2 is not slab
        return weakref.ref(m), weakref.ref(m.encoder), weakref.ref(slab2)

    m_ref, enc_ref, slab_ref = _build_patch_and_run()
    gc.collect()
    assert m_ref() is None, "ESM2 model leaked after del model; gc.collect()"
    assert enc_ref() is None, "ESM2 encoder leaked after del model; gc.collect()"
    assert slab_ref() is None, "ESM2 cached slab leaked after del model; gc.collect()"

    # Confirm unpatch_module detaches the load_state_dict post-hook cleanly too.
    m2 = _make_frozen_mock_esm2(seed=71)
    assert hf_esmfold.accelerate_hf_esm2(m2, strict=True).active is True
    assert len(m2.encoder._load_state_dict_post_hooks) == 1
    hf_esmfold.unpatch_module(m2)
    assert len(m2.encoder._load_state_dict_post_hooks) == 0


def test_esm2_head_dim_mismatch_and_direct_esm2_forward() -> None:
    # esm2_t30_150M (head_dim=32) and esm2_t6_8M (head_dim=16): extract succeeds, patch fails open / raises.
    for d_model, n_heads, ff_hidden in ((640, 20, 2560), (320, 20, 1280)):
        m = _MockEsmModel(n_layers=1, d_model=d_model, n_heads=n_heads, ff_hidden=ff_hidden, bias=True).eval()
        spec = hf_esmfold.detect_hf_esm2_encoder(m)
        assert spec is not None and spec.native_compatible is False
        assert spec.head_dim == d_model // n_heads
        ws = hf_esmfold.extract_hf_esm2_weights(m)
        assert len(ws) == 1 and tuple(ws[0]["b_qkv"].shape) == (3 * d_model,)
        res = hf_esmfold.accelerate_hf_esm2(m, strict=False)
        assert res.active is False and res.reason == f"unsupported_head_dim_{d_model // n_heads}"
        with pytest.raises(ValueError, match="unsupported_head_dim"):
            hf_esmfold.accelerate_hf_esm2(m, strict=True)

    # Bias-free optional branches & direct esm2_forward with i32 / i64 / None sequence_id.
    m_nobias = _MockEsmModel(n_layers=2, d_model=64, n_heads=1, ff_hidden=128, bias=False).eval()
    _init_mock_esm2(m_nobias, seed=3)
    w_nb = hf_esmfold.extract_hf_esm2_weights(m_nobias)
    assert w_nb[0]["b_qkv"] is None and w_nb[0]["b_o"] is None
    assert w_nb[0]["b_up"] is None and w_nb[0]["b_down"] is None

    m2 = _MockEsmModel(n_layers=2, d_model=64, n_heads=1, ff_hidden=128, bias=True).eval()
    _init_mock_esm2(m2, seed=5)
    layers = hf_esmfold.extract_hf_esm2_weights(m2)
    slab = torch_ops.pack_esmc_slab(
        layers,
        device="cpu",
        d_model=64,
        n_heads=1,
        ff_hidden=128,
        residue_scaling_factor=1.0,
        attn_ln_has_bias=True,
        ffn_ln_has_bias=True,
        op_flags=torch_ops.ESM2_OP_FLAGS,
    )
    ws_buf = torch.empty((1,), dtype=torch.uint8)
    x = torch.randn(1, 6, 64, dtype=torch.float32, requires_grad=True)
    sid_i32 = torch.tensor([[0, 0, 0, 1, 1, -1]], dtype=torch.int32)
    sid_i64 = sid_i32.to(torch.int64)

    y_none, _, _ = torch_ops.esm2_forward(x, slab, ws_buf, n_layers=2, n_heads=1, ff_hidden=128, sequence_id=None, x_out_is_fp32=True)
    y_i32, _, _ = torch_ops.esm2_forward(x, slab, ws_buf, n_layers=2, n_heads=1, ff_hidden=128, sequence_id=sid_i32, x_out_is_fp32=True)
    y_i64, _, _ = torch_ops.esm2_forward(x, slab, ws_buf, n_layers=2, n_heads=1, ff_hidden=128, sequence_id=sid_i64, x_out_is_fp32=True)
    assert torch.allclose(y_i32, y_i64, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y_i32, y_none)

    # Verify -1 PAD isolation: mutating padded token does not change valid tokens.
    x_pert = x.detach().clone()
    x_pert[0, 5] += 50.0
    y_pert, _, _ = torch_ops.esm2_forward(x_pert, slab, ws_buf, n_layers=2, n_heads=1, ff_hidden=128, sequence_id=sid_i32, x_out_is_fp32=True)
    assert torch.allclose(y_i32[0, :5], y_pert[0, :5], atol=1e-5, rtol=1e-5)

    # Backward through esm2_forward works cleanly.
    g = torch.randn_like(y_i32)
    y_i32.backward(g)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# P1.1b — Real esm.layers.transformer_stack.TransformerStack wrapper fixes
# ---------------------------------------------------------------------------


def _make_mock_esm_transformer_stack(n_layers: int = 2, d_model: int = 128, ff_hidden: int = 256) -> nn.Module:
    class _SwiGLU(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layernorm_qkv = nn.Sequential(
                nn.LayerNorm(d_model, eps=1e-5, bias=True),
                nn.Linear(d_model, 3 * d_model, bias=False),
            )
            self.q_ln = nn.LayerNorm(d_model, eps=1e-5, bias=False)
            self.k_ln = nn.LayerNorm(d_model, eps=1e-5, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            self.rotary = SimpleNamespace(base=10000.0)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _Attn()
            self.ffn = nn.Sequential(
                nn.LayerNorm(d_model, eps=1e-5, bias=True),
                nn.Linear(d_model, 2 * ff_hidden, bias=False),
                _SwiGLU(),
                nn.Linear(ff_hidden, d_model, bias=False),
            )
            self.residue_scaling_factor = math.sqrt(float(n_layers) / 36.0)

        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            affine: Any = None,
            affine_mask: Any = None,
            chain_id: Any = None,
        ) -> torch.Tensor:
            _ = (affine, affine_mask, chain_id)
            inv_rs = 1.0 / self.residue_scaling_factor
            qkv = self.attn.layernorm_qkv(x).float()
            q, k, v = qkv.split(d_model, dim=-1)
            q = F.layer_norm(q, (d_model,), self.attn.q_ln.weight.float(), None, 1e-5)
            k = F.layer_norm(k, (d_model,), self.attn.k_ln.weight.float(), None, 1e-5)
            bsz, seq_len, _ = q.shape
            n_heads = d_model // 64
            q = _hf_esm2_rope(q.view(bsz, seq_len, n_heads, 64).transpose(1, 2))
            k = _hf_esm2_rope(k.view(bsz, seq_len, n_heads, 64).transpose(1, 2))
            v = v.view(bsz, seq_len, n_heads, 64).transpose(1, 2)
            ao = ef2p._esmc_chain_attention_ref(q, k, v, sequence_id)
            ao_bld = ao.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
            x_mid = x.float() + self.attn.out_proj(ao_bld.to(x.dtype)).float() * inv_rs
            ffn_h = self.ffn(x_mid.to(x.dtype)).float()
            return (x_mid + ffn_h * inv_rs).to(x.dtype)

    def _stack_init(self: nn.Module) -> None:
        nn.Module.__init__(self)
        self.blocks = nn.ModuleList([_Block() for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, eps=1e-5, bias=False)

    def _stack_fwd(
        self: nn.Module,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        affine: Any = None,
        affine_mask: Any = None,
        chain_id: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], None]:
        hiddens: list[torch.Tensor] = []
        h = x
        for blk in self.blocks:
            h = blk(h, sequence_id=sequence_id, affine=affine, affine_mask=affine_mask, chain_id=chain_id)
            hiddens.append(h)
        return self.norm(h), h, tuple(hiddens), None

    stack_cls = type(
        "TransformerStack",
        (nn.Module,),
        {
            "__module__": "esm.layers.transformer_stack",
            "__init__": _stack_init,
            "forward": _stack_fwd,
        },
    )
    mod = stack_cls()
    gen = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
            elif "norm" in name or "q_ln" in name or "k_ln" in name or ".0.weight" in name:
                p.copy_(1.0 + torch.randn(p.shape, generator=gen) * 0.1)
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
    return mod


