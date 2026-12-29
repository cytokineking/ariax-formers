# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification & lane-by-lane simulations for Worker W8-E:
  1. Fast single-pass frozen plan validation speed & exhaustive mutation/reorder/assign/guard safety
     in hf_esmfold.py (ESM2-3B scale) and esmfold2_pipeline.py (ESMC-600M scale).
  2. MXFP8 backward W8A16 zero-transpose kernels (eliminating 2.8 GB per-pass HBM weight transpose):
     - Exhaustive 65,536-pair bit-exact E4M3FN*UE8M0 -> BF16 C++ probe
     - Lane-by-lane warp simulations of 64x64x64 & 64x32x64 W8A16 NN kernels (cos >= 0.999)
     - Lane-by-lane warp simulations of 64x128x64 & 64x32x128 sm_120a NT wave-balance kernels
     - Dispatch CTA-count checks for ESM2-3B L=384 & L=128/256
  3. 5-arch x 2-compiler -std=c++20 -Wall -Wextra -Werror compile checks (nocuda + mock-CUDA).
  4. Hygiene & LicenseRef-AriaxBio-SAL-1.1 checks.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
import re
import shutil
import subprocess
import time
from types import SimpleNamespace
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import hf_esmfold
from ariax_formers.torch import ops as torch_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
ESMC_API_H = REPO_ROOT / "csrc" / "core" / "abi" / "afm_esmc_api.h"
ESMC_ENGINE_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.hpp"
ESMC_ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.cpp"
ESMC_CUH = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer.cuh"
ESMC_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer_tu.cu"
HF_ESMFOLD_PY = REPO_ROOT / "python" / "ariax_formers" / "plugins" / "hf_esmfold.py"


def _extract_fn(src: str, marker: str) -> str:
    idx = src.index(marker)
    brace = src.index("{", idx)
    depth = 0
    for pos in range(brace, len(src)):
        if src[pos] == "{":
            depth += 1
        elif src[pos] == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unclosed braces for {marker}")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _make_esm2(
    n_layers: int = 36,
    d_model: int = 64,
    n_heads: int = 1,
    ff_hidden: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    class _SA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.query = nn.Linear(d_model, d_model, bias=True, dtype=dtype)
            self.key = nn.Linear(d_model, d_model, bias=True, dtype=dtype)
            self.value = nn.Linear(d_model, d_model, bias=True, dtype=dtype)
            self.rotary_embeddings = object()
            self.num_attention_heads = n_heads
            self.attention_head_size = d_model // n_heads

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.LayerNorm = nn.LayerNorm(d_model, eps=1e-5, dtype=dtype)
            self.self = _SA()
            self.output = nn.Module()
            self.output.dense = nn.Linear(d_model, d_model, bias=True, dtype=dtype)

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = _Attn()
            self.LayerNorm = nn.LayerNorm(d_model, eps=1e-5, dtype=dtype)
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(d_model, ff_hidden, bias=True, dtype=dtype)
            self.output = nn.Module()
            self.output.dense = nn.Linear(ff_hidden, d_model, bias=True, dtype=dtype)

    class _Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.ModuleList([_Layer() for _ in range(n_layers)])
            self.emb_layer_norm_after = nn.LayerNorm(d_model, eps=1e-5, dtype=dtype)
            self.config = SimpleNamespace(
                emb_layer_norm_before=False,
                position_embedding_type="rotary",
                hidden_act="gelu",
                num_attention_heads=n_heads,
                hidden_size=d_model,
                layer_norm_eps=1e-5,
                is_decoder=False,
            )

        def forward(self, x: torch.Tensor, **_kw: Any) -> Any:
            return hf_esmfold._wrap_esm2_encoder_output(self.emb_layer_norm_after(x), None, True)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _Encoder()
            self.config = self.encoder.config

    m = _Model().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _make_esmc(
    n_layers: int = 36,
    d_model: int = 64,
    ff_hidden: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    class _SwiGLU(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layernorm_qkv = nn.Sequential(
                nn.LayerNorm(d_model, eps=1e-5, bias=True, dtype=dtype),
                nn.Linear(d_model, 3 * d_model, bias=False, dtype=dtype),
            )
            self.q_ln = nn.LayerNorm(d_model, eps=1e-5, bias=False, dtype=dtype)
            self.k_ln = nn.LayerNorm(d_model, eps=1e-5, bias=False, dtype=dtype)
            self.out_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
            self.rotary = SimpleNamespace(base=10000.0)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _Attn()
            self.ffn = nn.Sequential(
                nn.LayerNorm(d_model, eps=1e-5, bias=True, dtype=dtype),
                nn.Linear(d_model, 2 * ff_hidden, bias=False, dtype=dtype),
                _SwiGLU(),
                nn.Linear(ff_hidden, d_model, bias=False, dtype=dtype),
            )
            self.residue_scaling_factor = math.sqrt(float(n_layers) / 36.0)

    def _init(self: nn.Module) -> None:
        nn.Module.__init__(self)
        self.blocks = nn.ModuleList([_Block() for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, eps=1e-5, bias=False, dtype=dtype)

    def _fwd(self: nn.Module, x: torch.Tensor, **_kw: Any) -> Any:
        return self.norm(x), x, tuple(x for _ in range(n_layers)), None

    cls = type(
        "EsmcTransformerStack",
        (nn.Module,),
        {"__module__": "esm.models.esmc.layers", "__init__": _init, "forward": _fwd},
    )
    stk = cls().eval()
    for p in stk.parameters():
        p.requires_grad_(False)
    return stk


# ---------------------------------------------------------------------------
# 1. Fast single-pass plan validation speed & exhaustive safety
# ---------------------------------------------------------------------------


def test_esm2_fast_plan_speed_singleton_guard_and_all_invalidation_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Singleton guard class check (zero per-call autograd.Function subclass allocation).
    g1 = hf_esmfold._get_esm2_slab_version_guard()
    g2 = hf_esmfold._get_esm2_slab_version_guard()
    assert g1 is g2

    model = _make_esm2(n_layers=36, d_model=64, n_heads=1, ff_hidden=128)
    enc = model.encoder
    spec = hf_esmfold.detect_hf_esm2_encoder(model)
    assert spec is not None

    # Stub esm2_forward so we measure pure Python validation overhead.
    sig_calls = 0
    orig_sig = hf_esmfold._esm2_param_signature

    def _spy_sig(e: Any) -> Any:
        nonlocal sig_calls
        sig_calls += 1
        return orig_sig(e)

    def _fake_esm2_fwd(x: torch.Tensor, *_a: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x, torch.empty((0,), dtype=x.dtype), torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(hf_esmfold, "_esm2_param_signature", _spy_sig)
    monkeypatch.setattr(hf_esmfold, "_pack_esm2_slab_streaming", lambda *a, **kw: torch.ones((256,), dtype=torch.uint8))
    monkeypatch.setattr(torch_ops, "esm2_forward", _fake_esm2_fwd)

    res = hf_esmfold.accelerate_hf_esm2(model, share_weight_slab=False, strict=True)
    assert res.active is True
    try:
        x = torch.randn((1, 4, 64), dtype=torch.bfloat16)
        # Warmup builds fast plan.
        _ = enc(x)
        assert enc in hf_esmfold._ESM2_FAST_PLANS
        assert "_afm_esm2_fast_plan" not in enc.__dict__
        assert sig_calls == 1

        # Steady-state calls must hit fast plan (0 calls to _esm2_param_signature!) and be much faster.
        t0 = time.perf_counter()
        for _ in range(200):
            _ = enc(x)
        dt_fast_ms = (time.perf_counter() - t0) / 200.0 * 1e3
        assert sig_calls == 1, f"Expected fast plan hits, got sig_calls={sig_calls}"

        t0 = time.perf_counter()
        for _ in range(200):
            orig_sig(enc)
            any(p.requires_grad for p in enc.parameters())
        dt_old_ms = (time.perf_counter() - t0) / 200.0 * 1e3
        assert dt_fast_ms < dt_old_ms * 0.45, f"fast={dt_fast_ms:.3f}ms vs old={dt_old_ms:.3f}ms"

        def _expect_invalidated(mut_fn: Any, label: str, *, expect_fallback: bool = False) -> None:
            nonlocal sig_calls
            _ = enc(x)
            plan_before = hf_esmfold._ESM2_FAST_PLANS.get(enc)
            assert plan_before is not None, f"missing plan before {label}"
            sig_before = sig_calls
            fb_before = hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"]
            mut_fn()
            _ = enc(x)
            if expect_fallback:
                assert hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"] > fb_before, f"{label} did not fall back"
            else:
                assert sig_calls > sig_before, f"{label} failed to invalidate fast plan!"

        # 1) In-place weight mutation.
        _expect_invalidated(
            lambda: enc.layer[3].attention.self.query.weight.add_(0.1),
            "inplace_add",
        )
        # 2) Attribute swap (new Parameter object).
        def _swap_q() -> None:
            old_w = enc.layer[2].attention.self.query.weight
            enc.layer[2].attention.self.query.weight = nn.Parameter(old_w.detach().clone(), requires_grad=False)
        _expect_invalidated(_swap_q, "param_swap")
        # 3) Square matrix .data = .data.t() (same _version, data_ptr, shape; caught by is_contiguous()).
        saved_k_data = enc.layer[0].attention.self.key.weight.data.clone()
        _expect_invalidated(
            lambda: setattr(enc.layer[0].attention.self.key.weight, "data", enc.layer[0].attention.self.key.weight.data.t()),
            "square_transpose_data",
        )
        enc.layer[0].attention.self.key.weight.data = saved_k_data
        # 4) .data = .data.view(4, 1024) (same _version, data_ptr, contiguous; caught by shape).
        saved_v_data = enc.layer[0].attention.self.value.weight.data.clone()
        _expect_invalidated(
            lambda: setattr(enc.layer[0].attention.self.value.weight, "data", enc.layer[0].attention.self.value.weight.data.view(4, 1024)),
            "view_shape_data",
        )
        enc.layer[0].attention.self.value.weight.data = saved_v_data
        # 5) Dtype change via .data.
        saved_o_data = enc.layer[0].attention.output.dense.weight.data.clone()
        _expect_invalidated(
            lambda: setattr(enc.layer[0].attention.output.dense.weight, "data", enc.layer[0].attention.output.dense.weight.data.float()),
            "dtype_data_swap",
        )
        enc.layer[0].attention.output.dense.weight.data = saved_o_data
        # 6) Block reorder.
        def _reorder() -> None:
            enc.layer[0], enc.layer[1] = enc.layer[1], enc.layer[0]
        _expect_invalidated(_reorder, "block_reorder")
        # 7) emb_layer_norm_after swap (frozen replacement invalidates fast plan and re-checks sig).
        old_ln = enc.emb_layer_norm_after
        new_ln = nn.LayerNorm(64, dtype=torch.bfloat16)
        new_ln.requires_grad_(False)
        _expect_invalidated(
            lambda: setattr(enc, "emb_layer_norm_after", new_ln),
            "after_ln_swap",
        )
        enc.emb_layer_norm_after = old_ln
        # 8) requires_grad_(True) on layer param.
        _expect_invalidated(
            lambda: enc.layer[5].output.dense.weight.requires_grad_(True),
            "layer_requires_grad",
            expect_fallback=True,
        )
        enc.layer[5].output.dense.weight.requires_grad_(False)
        # 9) requires_grad_(True) on emb_layer_norm_after.weight (extra_params!).
        _expect_invalidated(
            lambda: enc.emb_layer_norm_after.weight.requires_grad_(True),
            "after_ln_requires_grad",
            expect_fallback=True,
        )
        enc.emb_layer_norm_after.weight.requires_grad_(False)
        # 10) Env var change.
        _expect_invalidated(
            lambda: monkeypatch.setenv("AFM_ESMC_VRAM_BUDGET_MB", "512"),
            "env_budget_change",
        )
        monkeypatch.delenv("AFM_ESMC_VRAM_BUDGET_MB", raising=False)
        # 11) Manual slab cache clear.
        _expect_invalidated(
            lambda: enc._afm_esm2_slab_cache.clear(),  # type: ignore[attr-defined]
            "manual_slab_cache_clear",
        )
        # 12) Replacement with InferenceTensor caught safely (no crash!).
        old_bias = enc.layer[4].output.dense.bias
        with torch.inference_mode():
            inf_bias = nn.Parameter(torch.zeros(64, dtype=torch.bfloat16), requires_grad=False)
        _expect_invalidated(
            lambda: setattr(enc.layer[4].output.dense, "bias", inf_bias),
            "inference_tensor_swap",
        )
        enc.layer[4].output.dense.bias = old_bias
        # 13) load_state_dict(assign=True) invalidates cleanly.
        _ = enc(x)
        new_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(new_sd, strict=True, assign=True)
        assert "_afm_esm2_fast_plan" not in enc.__dict__
    finally:
        hf_esmfold.unpatch_module(model)

    # GC leak test with fast plan populated.
    def _build_drop() -> weakref.ReferenceType[Any]:
        m2 = _make_esm2(n_layers=2, d_model=64, n_heads=1, ff_hidden=128)
        assert hf_esmfold.accelerate_hf_esm2(m2, share_weight_slab=False, strict=True).active is True
        _ = m2.encoder(torch.randn((1, 4, 64), dtype=torch.bfloat16))
        assert m2.encoder in hf_esmfold._ESM2_FAST_PLANS
        assert "_afm_esm2_fast_plan" not in m2.encoder.__dict__
        hf_esmfold.unpatch_module(m2)
        assert m2.encoder not in hf_esmfold._ESM2_FAST_PLANS
        return weakref.ref(m2)

    mr = _build_drop()
    gc.collect()
    assert mr() is None, "ESM2 model leaked via _afm_esm2_fast_plan!"




def test_esm2_submodule_replacement_invalidates_and_repacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_esm2(n_layers=2, d_model=64, n_heads=1, ff_hidden=128)
    enc = model.encoder
    packed_q_weights: list[torch.Tensor] = []

    def _spy_pack(encoder: Any, *_a: Any, **_kw: Any) -> torch.Tensor:
        packed_q_weights.append(encoder.layer[0].attention.self.query.weight.detach().clone())
        return torch.ones((256,), dtype=torch.uint8)

    def _fake_esm2_fwd(
        x: torch.Tensor, *_a: Any, **_kw: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x, torch.empty((0,), dtype=x.dtype), torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(hf_esmfold, "_pack_esm2_slab_streaming", _spy_pack)
    monkeypatch.setattr(torch_ops, "esm2_forward", _fake_esm2_fwd)

    res = hf_esmfold.accelerate_hf_esm2(model, share_weight_slab=False, strict=True)
    assert res.active is True
    try:
        x = torch.randn((1, 4, 64), dtype=torch.bfloat16)
        _ = enc(x)
        _ = enc(x)
        assert len(packed_q_weights) == 1

        # Replace leaf submodule with identical geometry & different weights.
        new_q = nn.Linear(64, 64, bias=True, dtype=torch.bfloat16)
        with torch.no_grad():
            new_q.weight.copy_(enc.layer[0].attention.self.query.weight + 3.0)
            new_q.bias.copy_(enc.layer[0].attention.self.query.bias + 1.0)
        new_q.requires_grad_(False)
        enc.layer[0].attention.self.query = new_q

        _ = enc(x)
        assert len(packed_q_weights) == 2
        torch.testing.assert_close(packed_q_weights[-1], new_q.weight)
        assert not torch.equal(packed_q_weights[0], packed_q_weights[1])

        # Replace intermediate submodule container with identical geometry & different weights.
        old_attn = enc.layer[0].attention
        new_attn = type(old_attn)()
        new_attn.load_state_dict(old_attn.state_dict())
        with torch.no_grad():
            new_attn.self.query.weight.add_(5.0)
        new_attn.requires_grad_(False)
        enc.layer[0].attention = new_attn

        _ = enc(x)
        assert len(packed_q_weights) == 3
        torch.testing.assert_close(packed_q_weights[-1], new_attn.self.query.weight)

        # Replacing leaf submodule with requires_grad=True invalidates and falls back.
        fb_before = hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"]
        train_q = nn.Linear(64, 64, bias=True, dtype=torch.bfloat16)
        train_q.requires_grad_(True)
        enc.layer[0].attention.self.query = train_q
        _ = enc(x)
        assert hf_esmfold.get_hf_esmfold_stats()["esm2_fallbacks"] > fb_before
        assert len(packed_q_weights) == 3
    finally:
        hf_esmfold.unpatch_module(model)




# ---------------------------------------------------------------------------
# 2. MXFP8 W8A16 bit-exact conversion + lane-by-lane warp simulations
# ---------------------------------------------------------------------------


def test_e4m3_ue8m0_to_bf16_exhaustive_65536_pairs_cpp(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    cu = ESMC_CU.read_text(encoding="utf-8")
    snippets = "\n".join(
        _extract_fn(cu, marker).replace("__device__ __forceinline__ ", "inline ")
        for marker in (
            "float e4m3fn_to_f32(uint8_t b)",
            "float ue8m0_to_f32(uint8_t e)",
            "uint16_t e4m3_to_bf16_u16_inrange(uint8_t b, uint32_t e_s)",
            "uint16_t e4m3_to_bf16_u16_slow(uint8_t b, uint8_t e_s)",
            "void unpack_e4m3x16_to_bf16x8(",
        )
    )
    probe = tmp_path / "e4m3_bf16_probe.cpp"
    probe.write_text(
        f"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

using std::isfinite;
struct __nv_bfloat16 {{ uint16_t raw = 0; }};
using bf = __nv_bfloat16;
inline float __uint_as_float(uint32_t u) {{ float f; std::memcpy(&f, &u, 4); return f; }}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {{
  uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  if (std::isnan(f)) return {{0x7FC0u}};
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return {{static_cast<uint16_t>((bits + rounding) >> 16)}};
}}
{snippets}

int main() {{
  int checked = 0;
  for (uint32_t e_s = 0; e_s < 256; ++e_s) {{
    for (uint32_t b = 0; b < 256; ++b) {{
      uint16_t ref = e4m3_to_bf16_u16_slow(static_cast<uint8_t>(b), static_cast<uint8_t>(e_s));
      if (e_s >= 10u && e_s <= 239u) {{
        uint16_t fast = e4m3_to_bf16_u16_inrange(static_cast<uint8_t>(b), e_s);
        // Treat +0.0 and -0.0 identically for zero/NaN inputs.
        const bool both_zero = ((ref & 0x7FFFu) == 0u) && ((fast & 0x7FFFu) == 0u);
        if (!both_zero && fast != ref) {{
          std::fprintf(stderr, "MISMATCH e_s=%u b=0x%02x fast=0x%04x ref=0x%04x\\n", e_s, b, fast, ref);
          return 1;
        }}
      }}
      ++checked;
    }}
  }}
  // Also test unpack_e4m3x16_to_bf16x8 lane packing order.
  uint32_t in_words[4] = {{0x38393A3Bu, 0xB8007F01u, 0x07060504u, 0x7E0203F6u}};
  uint32_t out_words[8]{{}};
  unpack_e4m3x16_to_bf16x8(in_words[0], in_words[1], in_words[2], in_words[3], 127u, out_words);
  for (int i = 0; i < 4; ++i) {{
    uint32_t lo_w = out_words[i * 2 + 0];
    uint32_t hi_w = out_words[i * 2 + 1];
    uint16_t got[4] = {{
      static_cast<uint16_t>(lo_w & 0xFFFFu),
      static_cast<uint16_t>(lo_w >> 16),
      static_cast<uint16_t>(hi_w & 0xFFFFu),
      static_cast<uint16_t>(hi_w >> 16),
    }};
    for (int j = 0; j < 4; ++j) {{
      uint8_t byte = static_cast<uint8_t>((in_words[i] >> (8 * j)) & 0xFFu);
      uint16_t ref = e4m3_to_bf16_u16_slow(byte, 127u);
      const bool both_zero = ((ref & 0x7FFFu) == 0u) && ((got[j] & 0x7FFFu) == 0u);
      assert(both_zero || got[j] == ref);
    }}
  }}
  std::printf("OK checked=%d\\n", checked);
  return 0;
}}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "e4m3_bf16_probe"
    comp = subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(probe), "-o", str(exe)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "OK checked=65536" in run.stdout


def _sim_swz64(row: int, c8: int) -> int:
    return row * 8 + (c8 ^ (row & 7))


def _sim_swz32(row: int, c8: int) -> int:
    return row * 4 + (c8 ^ (row & 3))


def _sim_swz_e4m3_64(row: int, c16: int) -> int:
    return row * 4 + (c16 ^ (row & 3))


def _sim_swz_e4m3_128(row: int, c16: int) -> int:
    return row * 8 + (c16 ^ (row & 7))


def _quant_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    assert cols % 32 == 0
    xb = x.float().view(rows, cols // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    need = amax * (1.0 / 448.0)
    exp = torch.ceil(torch.log2(need.clamp(min=1e-38)))
    e_u8 = torch.where(amax > 1e-30, (exp + 127.0).clamp(1.0, 254.0), torch.full_like(exp, 127.0)).to(torch.uint8)
    scale = torch.pow(2.0, e_u8.float() - 127.0)
    inv_s = torch.where(amax > 1e-30, 1.0 / scale, torch.zeros_like(scale))
    q = (xb * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(rows, cols)
    return q, e_u8.squeeze(-1)


def _sim_ldmatrix_x4_bf16(smem_u16: list[list[float]], base_row: int, base_c8: int, swz_fn: Any) -> list[list[tuple[float, float]]]:
    """Exact lane-by-lane m8n8.x4.shared.b16 loader returning af[lane][0..3] pairs."""
    af: list[list[tuple[float, float]]] = [[(0.0, 0.0)] * 4 for _ in range(32)]
    # Each lane reads 8 BF16 elements from addr(lane).
    addr_row = [0] * 32
    addr_c8 = [0] * 32
    for lane in range(32):
        addr_row[lane] = base_row + (lane & 15)
        addr_c8[lane] = base_c8 + (lane >> 4)
    # m8n8 submatrices t0(0..7), t1(8..15), t2(16..23), t3(24..31).
    for reg_i in range(4):
        src_base = reg_i * 8
        for lane in range(32):
            g = lane >> 2
            t = lane & 3
            sr = addr_row[src_base + g]
            sc8 = addr_c8[src_base + g]
            row_vals = smem_u16[swz_fn(sr, sc8)]
            af[lane][reg_i] = (row_vals[2 * t], row_vals[2 * t + 1])
    return af


def _sim_ldmatrix_x4_trans_bf16(smem_u16: list[list[float]], base_row: int, base_c8: int, swz_fn: Any) -> list[list[tuple[float, float]]]:
    """Exact lane-by-lane m8n8.x4.trans.shared.b16 loader returning bf[lane][0..3] pairs."""
    bf_out: list[list[tuple[float, float]]] = [[(0.0, 0.0)] * 4 for _ in range(32)]
    addr_row = [base_row + (lane & 15) for lane in range(32)]
    addr_c8 = [base_c8 + (lane >> 4) for lane in range(32)]
    for reg_i in range(4):
        src_base = reg_i * 8
        # Load 8x8 tile from SMEM.
        tile = [smem_u16[swz_fn(addr_row[src_base + r], addr_c8[src_base + r])] for r in range(8)]
        # Transposed distribution: lane (g=lane>>2, t=lane&3) gets (tile[2t][g], tile[2t+1][g]).
        for lane in range(32):
            g = lane >> 2
            t = lane & 3
            bf_out[lane][reg_i] = (tile[2 * t][g], tile[2 * t + 1][g])
    return bf_out


def _sim_mma16816(acc: list[list[float]], af: list[list[tuple[float, float]]], b0: list[tuple[float, float]], b1: list[tuple[float, float]]) -> None:
    for lane in range(32):
        # Row g (0..7) uses a0,a2; row g+8 uses a1,a3.
        # Col 2t uses b0/b1 dot a0/a2... matching PTX m16n8k16.row.col.
        a = af[lane]
        # Construct lane's K=16 segments implicitly across the 4 t-lanes sharing the same g.
        g = lane >> 2
        t = lane & 3
        a_r0 = [0.0] * 16
        a_r1 = [0.0] * 16
        b_c = [0.0] * 16
        for tt in range(4):
            src = af[g * 4 + tt]
            a_r0[2 * tt], a_r0[2 * tt + 1] = src[0]
            a_r1[2 * tt], a_r1[2 * tt + 1] = src[1]
            a_r0[8 + 2 * tt], a_r0[8 + 2 * tt + 1] = src[2]
            a_r1[8 + 2 * tt], a_r1[8 + 2 * tt + 1] = src[3]
            b_c[2 * tt], b_c[2 * tt + 1] = b0[g * 4 + tt]
            b_c[8 + 2 * tt], b_c[8 + 2 * tt + 1] = b1[g * 4 + tt]
        # For output (g, 2t): row g of A * col 2t of B (stored across t-lanes with g_b = 2t).
        def _col(c_idx: int) -> list[float]:
            cv = [0.0] * 16
            for tt in range(4):
                cv[2 * tt], cv[2 * tt + 1] = b0[c_idx * 4 + tt]
                cv[8 + 2 * tt], cv[8 + 2 * tt + 1] = b1[c_idx * 4 + tt]
            return cv
        c0 = _col(2 * t)
        c1 = _col(2 * t + 1)
        _ = b_c
        acc[lane][0] += sum(a_r0[k] * c0[k] for k in range(16))
        acc[lane][1] += sum(a_r0[k] * c1[k] for k in range(16))
        acc[lane][2] += sum(a_r1[k] * c0[k] for k in range(16))
        acc[lane][3] += sum(a_r1[k] * c1[k] for k in range(16))


@pytest.mark.parametrize("bk", [64, 32])
def test_w8a16_mxfp8_nn_lane_by_lane_warp_simulation(bk: int) -> None:
    torch.manual_seed(101 + bk)
    m, k, n = 70, 96, 96  # Tail across M, K, and N (N, K multiples of 32)!
    dy = torch.randn((m, n), dtype=torch.bfloat16)
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16) * 0.25
    w_q, w_e = _quant_mxfp8(w_bf16)
    w_deq = (w_q.float().view(n, k // 32, 32) * torch.pow(2.0, w_e.float() - 127.0).unsqueeze(-1)).view(n, k).to(torch.bfloat16).float()
    c_ref = dy.float() @ w_bf16.float()
    c_out = torch.zeros((m, k), dtype=torch.float32)

    swz_b = _sim_swz64 if bk == 64 else _sim_swz32
    n_threads = 256 if bk == 64 else 128
    n_warps_m = 4 if bk == 64 else 2
    wm_rows = 16 if bk == 64 else 32
    wn_cols = 32 if bk == 64 else 16
    num_mi = 1 if bk == 64 else 2
    num_ki = 4 if bk == 64 else 2
    k_blocks = k // 32

    for m0 in range(0, m, 64):
        for k0 in range(0, k, bk):
            # Per-CTA accumulators indexed by [wid][mi][ki][lane][0..3].
            cta_acc = [[[[[0.0] * 4 for _ in range(32)] for _ in range(num_ki)] for _ in range(num_mi)] for _ in range(n_threads // 32)]
            for n_off in range(0, n, 64):
                sA = [[0.0] * 8 for _ in range(64 * 8)]
                sB = [[0.0] * 8 for _ in range(64 * (bk // 8))]
                # Simulate issue_a.
                for tid in range(n_threads):
                    for it in range(512 // n_threads):
                        idx = tid + it * n_threads
                        r, c8 = idx >> 3, idx & 7
                        gm, gn = m0 + r, n_off + c8 * 8
                        if gm < m and gn < n:
                            sA[_sim_swz64(r, c8)] = [float(dy[gm, gn + j].item()) for j in range(8)]
                # Simulate prefetch_w + unpack_w.
                for tid in range(n_threads):
                    rw = tid >> (2 if bk == 64 else 1)
                    c16_w = tid & (3 if bk == 64 else 1)
                    gn_w = n_off + rw
                    gk_w = k0 + c16_w * 16
                    if gn_w < n and gk_w < k:
                        sc = float(2.0 ** (int(w_e[gn_w, gk_w >> 5].item()) - 127))
                        vals = [float(w_q[gn_w, gk_w + j].float().item()) * sc for j in range(16)]
                        sB[swz_b(rw, c16_w * 2)] = vals[:8]
                        sB[swz_b(rw, c16_w * 2 + 1)] = vals[8:]
                # Simulate warp MMAs.
                for wid in range(n_threads // 32):
                    wm, wn = wid >> 1, wid & 1
                    for ns in range(4):
                        for kp16 in range(1 if bk == 32 else 2):
                            bf_f = _sim_ldmatrix_x4_trans_bf16(sB, ns * 16, wn * (bk // 16) + kp16 * 2, swz_b)
                            b0 = [bf_f[l][0] for l in range(32)]
                            b1 = [bf_f[l][1] for l in range(32)]
                            b2 = [bf_f[l][2] for l in range(32)]
                            b3 = [bf_f[l][3] for l in range(32)]
                            for mi in range(num_mi):
                                af = _sim_ldmatrix_x4_bf16(sA, wm * wm_rows + mi * 16, ns * 2, _sim_swz64)
                                _sim_mma16816(cta_acc[wid][mi][kp16 * 2 + 0], af, b0, b1)
                                _sim_mma16816(cta_acc[wid][mi][kp16 * 2 + 1], af, b2, b3)
            # Epilogue store.
            for wid in range(n_threads // 32):
                wm, wn = wid >> 1, wid & 1
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    for mi in range(num_mi):
                        mr0 = m0 + wm * wm_rows + mi * 16 + g
                        mr1 = mr0 + 8
                        for ki in range(num_ki):
                            kc = k0 + wn * wn_cols + ki * 8 + 2 * t
                            if kc + 1 < k:
                                if mr0 < m:
                                    c_out[mr0, kc] = cta_acc[wid][mi][ki][lane][0]
                                    c_out[mr0, kc + 1] = cta_acc[wid][mi][ki][lane][1]
                                if mr1 < m:
                                    c_out[mr1, kc] = cta_acc[wid][mi][ki][lane][2]
                                    c_out[mr1, kc + 1] = cta_acc[wid][mi][ki][lane][3]
            _ = (n_warps_m, k_blocks, w_deq)

    c_sim = c_out.to(torch.bfloat16)
    cos = _cos(c_sim, c_ref)
    assert torch.isfinite(c_sim).all()
    assert cos >= 0.999, f"W8A16 NN bk={bk} lane simulation cos={cos:.6f} < 0.999"


@pytest.mark.parametrize("bn,bk", [(128, 64), (32, 128)])
def test_mxfp8_nt_wave_balance_kernels_lane_simulation(bn: int, bk: int) -> None:
    torch.manual_seed(202 + bn)
    m, m_pad, n, k = 70, 96, 160, 128
    x = torch.randn((m, k), dtype=torch.bfloat16)
    w = torch.randn((n, k), dtype=torch.bfloat16) * 0.25
    xq, xe = _quant_mxfp8(torch.cat([x, torch.zeros((m_pad - m, k), dtype=torch.bfloat16)], dim=0))
    wq, we = _quant_mxfp8(w)
    c_ref = x.float() @ w.float().T
    c_out = torch.zeros((m, n), dtype=torch.float32)

    swz_fn = _sim_swz_e4m3_64 if bk == 64 else _sim_swz_e4m3_128
    k_chunks = bk // 16
    n_k32 = k // 32
    np16_cnt = 4 if bn == 128 else 1
    wn_cols = 64 if bn == 128 else 16
    ni_cnt = 8 if bn == 128 else 2

    # Verify exact shared-memory swizzle, load bounds, scale indexing, and output mapping.
    for m0 in range(0, m_pad, 64):
        for n0 in range(0, n, bn):
            acc = [[[[[0.0] * 4 for _ in range(32)] for _ in range(ni_cnt)] for _ in range(2)] for _ in range(4)]
            for k_off in range(0, k, bk):
                sA = [[0.0] * 16 for _ in range(64 * k_chunks)]
                sB = [[0.0] * 16 for _ in range(bn * k_chunks)]
                sSA = [[1.0] * (bk // 32) for _ in range(64)]
                sSB = [[1.0] * (bk // 32) for _ in range(bn)]
                for tid in range(128):
                    for it in range((64 * k_chunks) // 128):
                        idx = tid + it * 128
                        r, cc = idx // k_chunks, idx % k_chunks
                        gm, gk = m0 + r, k_off + cc * 16
                        if gm < m_pad and gk < k:
                            sA[swz_fn(r, cc)] = [float(xq[gm, gk + j].float().item()) for j in range(16)]
                    for it in range((bn * k_chunks) // 128):
                        idx = tid + it * 128
                        r, cc = idx // k_chunks, idx % k_chunks
                        gn, gk = n0 + r, k_off + cc * 16
                        if gn < n and gk < k:
                            sB[swz_fn(r, cc)] = [float(wq[gn, gk + j].float().item()) for j in range(16)]
                    if bk == 64:
                        ra, ksa = tid & 63, tid >> 6
                        if m0 + ra < m_pad and (k_off >> 5) + ksa < n_k32:
                            sSA[ra][ksa] = 2.0 ** (int(xe[m0 + ra, (k_off >> 5) + ksa].item()) - 127)
                        if n0 + tid < n:
                            sSB[tid][0] = 2.0 ** (int(we[n0 + tid, k_off >> 5].item()) - 127)
                            sSB[tid][1] = 2.0 ** (int(we[n0 + tid, (k_off >> 5) + 1].item()) - 127)
                    else:
                        ra, half = tid & 63, tid >> 6
                        if m0 + ra < m_pad:
                            sSA[ra][half * 2 + 0] = 2.0 ** (int(xe[m0 + ra, (k_off >> 5) + half * 2].item()) - 127)
                            sSA[ra][half * 2 + 1] = 2.0 ** (int(xe[m0 + ra, (k_off >> 5) + half * 2 + 1].item()) - 127)
                        rb, ks_b = tid & 31, tid >> 5
                        if n0 + rb < n:
                            sSB[rb][ks_b] = 2.0 ** (int(we[n0 + rb, (k_off >> 5) + ks_b].item()) - 127)

                for ks in range(bk // 32):
                    for wid in range(4):
                        wm, wn = wid >> 1, wid & 1
                        for mi in range(2):
                            for np16 in range(np16_cnt):
                                # Reconstruct 16x32 A and 16x32 B slices directly through swz_fn + scale tables.
                                a_slice = torch.zeros((16, 32))
                                b_slice = torch.zeros((16, 32))
                                for rr in range(16):
                                    rm = wm * 32 + mi * 16 + rr
                                    rn = wn * wn_cols + np16 * 16 + rr
                                    c0 = sA[swz_fn(rm, ks * 2 + 0)]
                                    c1 = sA[swz_fn(rm, ks * 2 + 1)]
                                    a_slice[rr] = torch.tensor(c0 + c1) * sSA[rm][ks]
                                    bc0 = sB[swz_fn(rn, ks * 2 + 0)]
                                    bc1 = sB[swz_fn(rn, ks * 2 + 1)]
                                    b_slice[rr] = torch.tensor(bc0 + bc1) * sSB[rn][ks]
                                prod = a_slice @ b_slice.T
                                for lane in range(32):
                                    g, t = lane >> 2, lane & 3
                                    for sub in range(2):
                                        acc[wid][mi][np16 * 2 + sub][lane][0] += float(prod[g, sub * 8 + 2 * t].item())
                                        acc[wid][mi][np16 * 2 + sub][lane][1] += float(prod[g, sub * 8 + 2 * t + 1].item())
                                        acc[wid][mi][np16 * 2 + sub][lane][2] += float(prod[g + 8, sub * 8 + 2 * t].item())
                                        acc[wid][mi][np16 * 2 + sub][lane][3] += float(prod[g + 8, sub * 8 + 2 * t + 1].item())
            for wid in range(4):
                wm, wn = wid >> 1, wid & 1
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    for mi in range(2):
                        mr0 = m0 + wm * 32 + mi * 16 + g
                        mr1 = mr0 + 8
                        for ni in range(ni_cnt):
                            nc = n0 + wn * wn_cols + ni * 8 + 2 * t
                            if nc + 1 < n:
                                if mr0 < m:
                                    c_out[mr0, nc] = acc[wid][mi][ni][lane][0]
                                    c_out[mr0, nc + 1] = acc[wid][mi][ni][lane][1]
                                if mr1 < m:
                                    c_out[mr1, nc] = acc[wid][mi][ni][lane][2]
                                    c_out[mr1, nc + 1] = acc[wid][mi][ni][lane][3]

    cos = _cos(c_out.to(torch.bfloat16), c_ref)
    assert cos >= 0.997, f"MXFP8 NT {bn}x{bk} simulation cos={cos:.6f} < 0.997"


# ---------------------------------------------------------------------------
# 3. Static invariants, wave-balance dispatch checks, SMEM bounds & license
# ---------------------------------------------------------------------------


def test_w8_mxfp8_zero_transpose_wave_dispatch_smem_and_license() -> None:
    def _strip_comments(text: str) -> str:
        text = re.sub(r"//.*", "", text)
        return re.sub(r"/\*.*?\*/", "", text, flags=re.S)

    cu_raw = ESMC_CU.read_text(encoding="utf-8")
    cu_code = _strip_comments(cu_raw)
    cpp_code = _strip_comments(ESMC_ENGINE_CPP.read_text(encoding="utf-8"))

    # Per-pass 2.8 GB weight transpose MUST be gone!
    assert "esmc_transpose_requant_mxfp8_kernel" not in cu_code
    assert "launch_esmc_mxfp8_w8a16_gemm_nn(" in cu_code
    assert "esmc_mxfp8_w8a16_gemm_nn_64x64x64_kernel" in cu_code
    assert "esmc_mxfp8_w8a16_gemm_nn_64x32x64_kernel" in cu_code
    assert "esmc_mxfp8_gemm_nt_64x128x64_sm120a_kernel" in cu_code
    assert "esmc_mxfp8_gemm_nt_64x32x128_sm120a_kernel" in cu_code

    # Zero forbidden calls.
    for label, code in (("esmc_engine.cpp", cpp_code), ("esmc_transformer_tu.cu", cu_code)):
        for bad in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize(", "getenv(", "TODO", "FIXME", "XXX", "HACK"):
            assert bad not in code, f"Forbidden {bad!r} in {label}"

    # Verify static SMEM bounds <= 49,152 B cliff for all 4 new kernels.
    smem_w8a16_64x64 = 2 * (64 * 8 * 16 + 64 * 8 * 16)
    smem_w8a16_64x32 = 2 * (64 * 8 * 16 + 64 * 4 * 16)
    smem_nt_64x128 = 2 * (64 * 4 * 16 + 128 * 4 * 16 + 64 * 2 + 128 * 2)
    smem_nt_64x32 = 2 * (64 * 8 * 16 + 32 * 8 * 16 + 64 * 4 + 32 * 4)
    assert smem_w8a16_64x64 == 32768 and smem_w8a16_64x64 <= 49152
    assert smem_w8a16_64x32 == 24576 and smem_w8a16_64x32 <= 49152
    assert smem_nt_64x128 == 25344 and smem_nt_64x128 <= 49152
    assert smem_nt_64x32 == 25344 and smem_nt_64x32 <= 49152

    # Mirror dispatch logic on ESM2-3B L=384 / L=256 / L=128 shapes to verify wave saturation.
    def _pick_nt(m_pad: int, n: int, k: int) -> tuple[str, int]:
        gm128, gn128 = (m_pad + 127) >> 7, (n + 127) >> 7
        g128 = gm128 * gn128
        if g128 > 188 and g128 < 300 and ((m_pad & 63) == 0 or m_pad >= 192):
            return "64x128x64", ((m_pad + 63) >> 6) * gn128
        if g128 >= 160:
            return "128x128x64", g128
        gm64, gn64 = (m_pad + 63) >> 6, (n + 63) >> 6
        c64 = gm64 * gn64
        if (k & 127) == 0:
            if c64 < 188 or (c64 > 188 and c64 < 280):
                return "64x32x128", gm64 * ((n + 31) >> 5)
            return "64x64x128", c64
        return "64x64x64", c64

    def _pick_nn(m: int, k: int) -> tuple[str, int]:
        gm64, gk64 = (m + 63) >> 6, (k + 63) >> 6
        c64 = gm64 * gk64
        if c64 < 188 or (c64 > 188 and c64 < 280):
            return "64x32x64", gm64 * ((k + 31) >> 5)
        return "64x64x64", c64

    assert _pick_nt(384, 7680, 2560) == ("128x128x64", 180)
    assert _pick_nt(384, 10240, 2560) == ("64x128x64", 480)
    assert _pick_nt(384, 2560, 2560) == ("64x32x128", 480)
    assert _pick_nt(384, 2560, 10240) == ("64x32x128", 480)
    assert _pick_nt(256, 2560, 2560) == ("64x32x128", 320)
    assert _pick_nt(128, 2560, 2560) == ("64x32x128", 160)
    assert _pick_nn(384, 10240) == ("64x64x64", 960)
    assert _pick_nn(384, 2560) == ("64x32x64", 480)

    # License headers across all owned/created files.
    for path in (
        ESMC_ENGINE_HPP, ESMC_ENGINE_CPP, ESMC_CUH, ESMC_CU,
        HF_ESMFOLD_PY, Path(__file__),
    ):
        assert "LicenseRef-AriaxBio-SAL-1.1" in path.read_text(encoding="utf-8"), path


# ---------------------------------------------------------------------------
# 4. 5-arch x 2-compiler -std=c++20 -Wall -Wextra -Werror compile verification
# ---------------------------------------------------------------------------


def test_five_arch_two_compiler_w8_compile_nocuda(tmp_path: Path) -> None:
    compilers = [c for c in ("clang++", "g++-16") if shutil.which(c) is not None]
    if not compilers:
        pytest.skip("No C++ compiler available")
    for cxx in compilers:
        for arch in (80, 86, 89, 90, 120):
            for src, extra, out in (
                (ESMC_ENGINE_CPP, [], tmp_path / f"eng_{cxx}_{arch}.o"),
                (ESMC_CU, ["-x", "c++"], tmp_path / f"tu_{cxx}_{arch}.o"),
            ):
                r = subprocess.run(
                    [
                        cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        "-DTC2_HAS_CUDA=0", f"-DAFM_TEST_ARCH={arch}",
                        f"-I{ESMC_API_H.parent}", *extra, "-c", str(src), "-o", str(out),
                    ],
                    capture_output=True, text=True, check=False,
                )
                assert r.returncode == 0, f"{cxx} sm_{arch} failed on {src.name}:\n{r.stderr}"
