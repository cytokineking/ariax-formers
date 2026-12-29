# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification for Worker W7-F: ESMC/ESM2 speed, -5.4 GiB slab ownership,
frozen execution plans, zero-sync masking, and CUDA kernel hygiene."""
from __future__ import annotations

import gc
import math
from pathlib import Path
import re
import shutil
import subprocess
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


def _make_mock_esm2_model(
    n_layers: int = 2,
    d_model: int = 128,
    n_heads: int = 2,
    ff_hidden: int = 512,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 17,
) -> nn.Module:
    class _SelfAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.query = nn.Linear(d_model, d_model, bias=True, dtype=dtype)
            self.key = nn.Linear(d_model, d_model, bias=True, dtype=dtype)
            self.value = nn.Linear(d_model, d_model, bias=True, dtype=dtype)
            self.rotary_embeddings = object()
            self.num_attention_heads = n_heads
            self.attention_head_size = d_model // n_heads

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, d = h.shape
            hd = d // n_heads
            q = self.query(h).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
            k = self.key(h).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
            v = self.value(h).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (float(hd) ** -0.5)
            pr = torch.softmax(sc.float(), dim=-1).to(dtype=v.dtype)
            return torch.matmul(pr, v).transpose(1, 2).contiguous().view(bsz, seq_len, d)

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.LayerNorm = nn.LayerNorm(d_model, eps=1e-5, dtype=dtype)
            self.self = _SelfAttn()
            self.output = nn.Module()
            self.output.dense = nn.Linear(d_model, d_model, bias=True, dtype=dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.output.dense(self.self(self.LayerNorm(x)))

    class _Inter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(d_model, ff_hidden, bias=True, dtype=dtype)

    class _Out(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(ff_hidden, d_model, bias=True, dtype=dtype)

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = _Attn()
            self.LayerNorm = nn.LayerNorm(d_model, eps=1e-5, dtype=dtype)
            self.intermediate = _Inter()
            self.output = _Out()

        def forward(self, x: torch.Tensor, **_kw: Any) -> torch.Tensor:
            h = self.attention(x)
            return h + self.output.dense(F.gelu(self.intermediate.dense(self.LayerNorm(h)), approximate="none"))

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
            h = x
            for blk in self.layer:
                h = blk(h)
            return hf_esmfold._wrap_esm2_encoder_output(self.emb_layer_norm_after(h), None, True)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _Encoder()
            self.config = self.encoder.config

    m = _Model().eval()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "bias" in name:
                p.copy_((torch.randn(p.shape, generator=gen) * 0.1).to(dtype))
            elif "LayerNorm" in name:
                p.copy_((1.0 + torch.randn(p.shape, generator=gen) * 0.05).to(dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=gen) * 0.05).to(dtype))
            p.requires_grad_(False)
    return m


def _pack_raw_bf16_esm2_slab_cpu(model: nn.Module, spec: hf_esmfold.Esm2EncoderSpec) -> torch.Tensor:
    offs = hf_esmfold._compute_esmc_bf16_block_offsets(
        spec.d_model,
        spec.ff_hidden,
        attn_ln_has_bias=True,
        ffn_ln_has_bias=True,
        act_is_gelu=True,
        no_qk_ln=True,
        has_proj_bias=True,
    )
    total = offs["data_offset"] + spec.n_layers * offs["block_stride_bytes"]
    slab = hf_esmfold._alloc_aligned_u8(total, torch.device("cpu"))
    slab.zero_()
    d, ff = spec.d_model, spec.ff_hidden
    with torch.no_grad():
        for i, blk in enumerate(model.encoder.layer):
            base = offs["data_offset"] + i * offs["block_stride_bytes"]
            qkv = torch.cat(
                (
                    blk.attention.self.query.weight.detach(),
                    blk.attention.self.key.weight.detach(),
                    blk.attention.self.value.weight.detach(),
                ),
                dim=0,
            ).contiguous()
            slab.narrow(0, base + offs["w_qkv"], 3 * d * d * 2).view(torch.bfloat16).view(3 * d, d).copy_(qkv)
            slab.narrow(0, base + offs["w_o"], d * d * 2).view(torch.bfloat16).view(d, d).copy_(
                blk.attention.output.dense.weight.detach()
            )
            slab.narrow(0, base + offs["w_12"], ff * d * 2).view(torch.bfloat16).view(ff, d).copy_(
                blk.intermediate.dense.weight.detach()
            )
            slab.narrow(0, base + offs["w_3"], d * ff * 2).view(torch.bfloat16).view(d, ff).copy_(
                blk.output.dense.weight.detach()
            )
    return slab


def _make_mock_esmc_stack(
    *,
    n_layers: int = 2,
    d_model: int = 128,
    ff_hidden: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    module_name: str = "esm.models.esmc.layers",
    cls_name: str = "EsmcTransformerStack",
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

    def _fwd(self: nn.Module, x: torch.Tensor, sequence_id: torch.Tensor | None = None, **_kw: Any) -> Any:
        _ = sequence_id
        return self.norm(x), x, tuple(x for _ in range(n_layers)), None

    stack_cls = type(
        cls_name,
        (nn.Module,),
        {"__module__": module_name, "__init__": _init, "forward": _fwd},
    )
    mod = stack_cls().eval()
    gen = torch.Generator().manual_seed(29)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.copy_((torch.randn(p.shape, generator=gen) * 0.05).to(dtype))
            elif "norm" in name or "q_ln" in name or "k_ln" in name or ".0.weight" in name:
                p.copy_((1.0 + torch.randn(p.shape, generator=gen) * 0.05).to(dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=gen) * 0.05).to(dtype))
            p.requires_grad_(False)
    return mod


# ---------------------------------------------------------------------------
# 1. C++20 Exact Slab Offset Parity + EsmcScratchLayout RoPE/dO check
# ---------------------------------------------------------------------------


def test_esm2_bf16_slab_offsets_match_cpp_and_scratch_layout(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    py_offs = hf_esmfold._compute_esmc_bf16_block_offsets(
        2560, 10240,
        attn_ln_has_bias=True, ffn_ln_has_bias=True,
        act_is_gelu=True, no_qk_ln=True, has_proj_bias=True,
    )
    probe = tmp_path / "w7_offset_probe.cpp"
    probe.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "csrc/core/abi/afm_esmc_api.h"
#include "csrc/core/engine/esmc_engine.hpp"

int main() {
  using namespace ariax_formers::esmc;
  AfmEsmcConfig cfg{};
  cfg.struct_bytes = sizeof(AfmEsmcConfig);
  cfg.arch_id = 120u;
  cfg.n_layers = AFM_ESM2_3B_N_LAYERS;
  cfg.d_model = AFM_ESM2_3B_D_MODEL;
  cfg.n_heads = AFM_ESM2_3B_N_HEADS;
  cfg.head_dim = AFM_ESMC_HEAD_DIM;
  cfg.ff_hidden = AFM_ESM2_3B_FF_HIDDEN;
  cfg.batch_size = 1u;
  cfg.seq_len = 384u;
  cfg.save_for_bwd = 1u;
  cfg.residue_scaling_factor_f32 = 1.0f;
  cfg.rope_base_f32 = 10000.0f;
  cfg.ln_eps_f32 = 1e-5f;
  cfg.attn_ln_has_bias = 1u;
  cfg.ffn_ln_has_bias = 1u;
  cfg.op_flags = AFM_ESMC_FLAG_ACT_GELU | AFM_ESMC_FLAG_LN_BIAS |
                 AFM_ESMC_FLAG_NO_QK_LN | AFM_ESMC_FLAG_PROJ_BIAS |
                 AFM_ESMC_FLAG_TAPE_AUTO;

  EsmcBlockOffsets blk{};
  EsmcScratchLayout sc{};
  AfmEsmcSizes sz{};
  assert(esmc_compute_layout(cfg, &blk, nullptr, &sc, &sz) == AFM_ESMC_OK);
  assert(sz.reserved[0] == AFM_ESMC_TAPE_T1_RESIDENT);
  assert(sc.rope_cos_sin > 0ULL && sc.rope_cos_sin % AFM_ESMC_ALIGN == 0ULL);
  assert(sc.bwd_rope_cos_sin > 0ULL && sc.bwd_rope_cos_sin % AFM_ESMC_ALIGN == 0ULL);
  assert(sc.bwd_do_bhl == 0ULL);  // dO fused directly from [B, L, H*64]!
  std::printf("%llu %llu %llu %llu %llu %llu\n",
      static_cast<unsigned long long>(blk.data_offset),
      static_cast<unsigned long long>(blk.block_stride_bytes),
      static_cast<unsigned long long>(blk.w_qkv),
      static_cast<unsigned long long>(blk.w_o),
      static_cast<unsigned long long>(blk.w_12),
      static_cast<unsigned long long>(blk.w_3));
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "w7_offset_probe"
    comp = subprocess.run(
        [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
            f"-I{REPO_ROOT}", str(ESMC_ENGINE_CPP), str(probe), "-o", str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    vals = [int(x) for x in run.stdout.strip().split()]
    assert vals == [
        py_offs["data_offset"],
        py_offs["block_stride_bytes"],
        py_offs["w_qkv"],
        py_offs["w_o"],
        py_offs["w_12"],
        py_offs["w_3"],
    ]


# ---------------------------------------------------------------------------
# 2. Zero-copy share_weight_slab lifecycle + tied refusal + GC + streaming pack
# ---------------------------------------------------------------------------


def test_share_weight_slab_zero_copy_state_dict_rematerialize_and_invalidation() -> None:
    model = _make_mock_esm2_model(n_layers=2, d_model=128, n_heads=2, ff_hidden=512, dtype=torch.bfloat16)
    spec = hf_esmfold.detect_hf_esm2_encoder(model)
    assert spec is not None
    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 1) Tied weight refusal: must NOT rebind when two weights share storage.
    tied = _make_mock_esm2_model(n_layers=2, d_model=128, n_heads=2, ff_hidden=512, dtype=torch.bfloat16)
    tied.encoder.layer[1].attention.self.query.weight = tied.encoder.layer[0].attention.self.query.weight
    tied_slab = _pack_raw_bf16_esm2_slab_cpu(tied, spec)
    assert hf_esmfold._bind_esm2_slab_views(tied.encoder, tied_slab, spec, root_model=tied) is False

    # 2) Valid frozen BF16 non-tied model: exact zero-copy slab view binding.
    slab = _pack_raw_bf16_esm2_slab_cpu(model, spec)
    assert hf_esmfold._bind_esm2_slab_views(model.encoder, slab, spec, root_model=model) is True
    slab_sptr = int(slab.untyped_storage().data_ptr())
    for _li, _tag, p in hf_esmfold._iter_esm2_linear_weights(model.encoder):
        assert int(p.untyped_storage().data_ptr()) == slab_sptr
        assert p.is_contiguous()
    # q, k, v are contiguous contiguous slices of [3*d, d] w_qkv!
    blk0 = model.encoder.layer[0]
    assert blk0.attention.self.key.weight.data_ptr() - blk0.attention.self.query.weight.data_ptr() == 128 * 128 * 2
    assert blk0.attention.self.value.weight.data_ptr() - blk0.attention.self.key.weight.data_ptr() == 128 * 128 * 2

    # 3) state_dict() returns bit-identical exact values.
    rebound_sd = model.state_dict()
    assert set(rebound_sd.keys()) == set(orig_sd.keys())
    for k in orig_sd:
        assert torch.equal(rebound_sd[k], orig_sd[k]), f"Mismatch on {k}"

    # 4) In-place mutation preserved through rematerialization.
    with torch.no_grad():
        blk0.attention.self.query.weight.add_(0.25)
    mutated_q = blk0.attention.self.query.weight.detach().clone()
    restored = hf_esmfold._rematerialize_esm2_slab_backing(model.encoder)
    assert restored == 2 * 6
    assert torch.equal(blk0.attention.self.query.weight, mutated_q)
    for _li, _tag, p in hf_esmfold._iter_esm2_linear_weights(model.encoder):
        assert int(p.untyped_storage().data_ptr()) != slab_sptr

    # 5) requires_grad_(True) triggers rematerialization on forward and keeps requires_grad=True.
    slab2 = _pack_raw_bf16_esm2_slab_cpu(model, spec)
    assert hf_esmfold._bind_esm2_slab_views(model.encoder, slab2, spec, root_model=model) is True
    assert hf_esmfold.accelerate_hf_esm2(model, strict=True).active is True
    try:
        model.encoder.layer[0].output.dense.weight.requires_grad_(True)
        x = torch.randn(1, 5, 128, dtype=torch.bfloat16)
        _ = model.encoder(x)
        assert getattr(model.encoder, "_afm_esm2_slab_backing", None) is None
        assert model.encoder.layer[0].output.dense.weight.requires_grad is True
        assert int(model.encoder.layer[0].output.dense.weight.untyped_storage().data_ptr()) != int(
            slab2.untyped_storage().data_ptr()
        )
    finally:
        hf_esmfold.unpatch_module(model)

    # 6) load_state_dict hook rematerializes & frees old slab cleanly (zero GC leak).
    def _lifecycle_gc() -> tuple[weakref.ReferenceType[Any], weakref.ReferenceType[Any]]:
        m2 = _make_mock_esm2_model(n_layers=2, d_model=128, n_heads=2, ff_hidden=512, dtype=torch.bfloat16, seed=99)
        s2 = _pack_raw_bf16_esm2_slab_cpu(m2, spec)
        assert hf_esmfold._bind_esm2_slab_views(m2.encoder, s2, spec, root_model=m2) is True
        assert hf_esmfold.accelerate_hf_esm2(m2, strict=True).active is True
        m2.load_state_dict(orig_sd, strict=True)
        assert getattr(m2.encoder, "_afm_esm2_slab_backing", None) is None
        for k in orig_sd:
            assert torch.equal(m2.state_dict()[k], orig_sd[k])
        hf_esmfold.unpatch_module(m2)
        return weakref.ref(m2), weakref.ref(s2)

    m_ref, s_ref = _lifecycle_gc()
    gc.collect()
    assert m_ref() is None and s_ref() is None


def test_esm2_streaming_layer_pack_and_tape_auto_default(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_mock_esm2_model(n_layers=3, d_model=128, n_heads=2, ff_hidden=512, dtype=torch.bfloat16)
    spec = hf_esmfold.detect_hf_esm2_encoder(model)
    assert spec is not None

    monkeypatch.delenv("AFM_ESMC_VRAM_BUDGET_MB", raising=False)
    flags, budget = hf_esmfold._resolve_esm2_flags_and_budget(0, 0, torch.device("cpu"))
    assert flags & int(torch_ops.EsmcFlag.TAPE_AUTO)
    assert flags & torch_ops.ESM2_OP_FLAGS
    assert budget == (3 << 30)

    monkeypatch.setenv("AFM_ESMC_VRAM_BUDGET_MB", "0")
    flags_t0, budget_t0 = hf_esmfold._resolve_esm2_flags_and_budget(0, 0, torch.device("cpu"))
    assert (flags_t0 & int(torch_ops.EsmcFlag.TAPE_AUTO)) == 0
    assert budget_t0 == 0

    flags_res, budget_res = hf_esmfold._resolve_esm2_flags_and_budget(
        int(torch_ops.EsmcFlag.TAPE_RESIDENT), 123456, torch.device("cpu")
    )
    assert flags_res & int(torch_ops.EsmcFlag.TAPE_RESIDENT)
    assert budget_res == 0

    # Verify streaming pack sends 1 layer at a time with layer_start=0,1,2.
    calls: list[tuple[int, int]] = []
    offs = hf_esmfold._compute_esmc_bf16_block_offsets(128, 512)
    need = offs["data_offset"] + 3 * offs["block_stride_bytes"]

    class _FakeExt:
        @staticmethod
        def afm_torch_has_cuda() -> int:
            return 1

        @staticmethod
        def afm_torch_esmc_query_sizes(*_args: Any) -> dict[str, int]:
            return {"slab_bytes": need}

        @staticmethod
        def afm_torch_esmc_pack_slab_v2(layers_list: list[Any], _slab: Any, layer_start: int, *_args: Any) -> None:
            calls.append((int(layer_start), len(layers_list)))

    orig_torch_dev = torch.device

    class _FakeDev:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    monkeypatch.setattr(hf_esmfold, "_alloc_aligned_u8", lambda n, _dev: torch.empty((n,), dtype=torch.uint8))
    monkeypatch.setattr("ariax_formers.torch.build.load_torch_ext", lambda allow_build=True: _FakeExt())
    monkeypatch.setattr("ariax_formers.torch.build.detect_cuda_arch_id", lambda _dev=None: 120)
    monkeypatch.setattr(torch, "device", lambda d: _FakeDev() if d == "cuda:0" else orig_torch_dev(d))
    monkeypatch.setattr(
        hf_esmfold,
        "_extract_one_hf_esm2_layer",
        lambda blk, s, device=None, cast_for_native=False: {"ok": torch.zeros(1)},
    )
    monkeypatch.setattr("ariax_formers.torch.weight_cache._ensure_non_inference_slab", lambda t: t)
    _ = hf_esmfold._pack_esm2_slab_streaming(
        model.encoder, spec, "cuda:0", fp8_weight_mode=0, op_flags=flags, vram_budget_bytes=budget
    )
    assert calls == [(0, 1), (1, 1), (2, 1)]


# ---------------------------------------------------------------------------
# 3. Zero-sync mask cache (0 .item() syncs + version + weakref stale-addr safety)
# ---------------------------------------------------------------------------


def test_esm2_zero_sync_mask_cache_and_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    cache: dict[Any, Any] = {}
    mask = torch.ones((2, 8), dtype=torch.int64)
    item_calls = 0
    orig_item = torch.Tensor.item

    def _spy_item(self: torch.Tensor) -> Any:
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    ok1, sid1 = hf_esmfold._hf_esm2_mask_to_seq_id(mask, 2, 8, mask.device, mask_cache=cache)
    assert ok1 is True and sid1 is None and item_calls == 1

    # Repeated calls with same live tensor perform ZERO .item() host syncs!
    ok2, _ = hf_esmfold._hf_esm2_mask_to_seq_id(mask, 2, 8, mask.device, mask_cache=cache)
    ok3, _ = hf_esmfold._hf_esm2_mask_to_seq_id(mask, 2, 8, mask.device, mask_cache=cache)
    assert ok2 is True and ok3 is True and item_calls == 1

    # In-place mutation bumps _version and invalidates immediately.
    mask[0, 7] = 0
    ok4, _ = hf_esmfold._hf_esm2_mask_to_seq_id(mask, 2, 8, mask.device, mask_cache=cache)
    assert ok4 is False and item_calls == 2

    # Different tensor object always checks fresh (never collides with freed/reallocated address).
    mask_new = torch.zeros((2, 8), dtype=torch.int64)
    ok5, _ = hf_esmfold._hf_esm2_mask_to_seq_id(mask_new, 2, 8, mask_new.device, mask_cache=cache)
    assert ok5 is False and item_calls == 3


# ---------------------------------------------------------------------------
# 4. ESMC EsmcExecutionPlan caching, TAPE_AUTO default, bulk cast & contracts
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 5. Kernel hygiene, license headers, and diagnostic script CPU dry-run
# ---------------------------------------------------------------------------


def test_w7_kernel_upgrades_hygiene_and_license() -> None:
    def _strip_comments(text: str) -> str:
        text = re.sub(r"//.*", "", text)
        return re.sub(r"/\*.*?\*/", "", text, flags=re.S)

    for path in (
        ESMC_ENGINE_HPP,
        ESMC_ENGINE_CPP,
        ESMC_CUH,
        ESMC_CU,
        REPO_ROOT / "python" / "ariax_formers" / "plugins" / "hf_esmfold.py",
    ):
        txt = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in txt, f"Missing license header in {path}"

    cu_code = _strip_comments(ESMC_CU.read_text(encoding="utf-8"))
    cpp_code = _strip_comments(ESMC_ENGINE_CPP.read_text(encoding="utf-8"))
    for label, code in (("esmc_engine.cpp", cpp_code), ("esmc_transformer_tu.cu", cu_code)):
        for bad in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize(", "getenv(", "w_deq", "TODO", "FIXME", "XXX", "HACK"):
            assert bad not in code, f"Forbidden token {bad!r} in {label}"

    # Verify all W7-F kernel upgrades are present.
    assert "esmc_build_rope_table_kernel" in cu_code
    assert "esmc_rope_transpose_vec_no_qkln_kernel" in cu_code
    assert "esmc_rope_bwd_vec_no_qkln_kernel" in cu_code
    assert "esmc_transpose_bhl_bld_kernel" not in cu_code
    assert "esmc_f4 reg_v[kMaxVec4]" in cu_code
    assert "sA[2][32 * 8]" in cu_code and "sB[2][32 * 8]" in cu_code
    assert "key_mask_u8" in cu_code and "read_q_id(" in cu_code and "read_k_id(" in cu_code
    assert "rope_cos_sin" in cpp_code and "bwd_rope_cos_sin" in cpp_code


# ---------------------------------------------------------------------------
# 6. Pre-GPU Audit P1 Regression Tests (#9b, #10, #11, #12, #14)
# ---------------------------------------------------------------------------


def test_regression_9b_esm2_tape_flags_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tape_auto = int(torch_ops.EsmcFlag.TAPE_AUTO)
    tape_res = int(torch_ops.EsmcFlag.TAPE_RESIDENT)
    tape_mask = tape_auto | tape_res
    base_arch = int(torch_ops.ESM2_OP_FLAGS) & ~tape_mask

    # T0: AFM_ESMC_VRAM_BUDGET_MB=0 -> neither TAPE_AUTO nor TAPE_RESIDENT, budget=0.
    monkeypatch.setenv("AFM_ESMC_VRAM_BUDGET_MB", "0")
    f_t0, b_t0 = hf_esmfold._resolve_esm2_flags_and_budget(tape_auto, 0, torch.device("cpu"))
    assert f_t0 == base_arch
    assert (f_t0 & tape_mask) == 0 and b_t0 == 0

    # T1: TAPE_RESIDENT (even if caller/ESM2_OP_FLAGS includes TAPE_AUTO) -> TAPE_RESIDENT alone, budget=0.
    monkeypatch.delenv("AFM_ESMC_VRAM_BUDGET_MB", raising=False)
    f_t1, b_t1 = hf_esmfold._resolve_esm2_flags_and_budget(tape_auto | tape_res, 9999, torch.device("cpu"))
    assert f_t1 == (base_arch | tape_res)
    assert (f_t1 & tape_res) != 0 and (f_t1 & tape_auto) == 0 and b_t1 == 0

    # AUTO: default -> TAPE_AUTO alone (no TAPE_RESIDENT), budget > 0.
    f_auto, b_auto = hf_esmfold._resolve_esm2_flags_and_budget(0, 0, torch.device("cpu"))
    assert f_auto == (base_arch | tape_auto)
    assert (f_auto & tape_auto) != 0 and (f_auto & tape_res) == 0 and b_auto > 0


def test_regression_10_shared_slab_inplace_mutation_and_load_state_dict_during_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _setup_bound_model(seed: int = 11) -> tuple[nn.Module, hf_esmfold.Esm2EncoderSpec, torch.Tensor]:
        model = _make_mock_esm2_model(n_layers=2, d_model=128, n_heads=2, ff_hidden=512, dtype=torch.bfloat16, seed=seed)
        spec = hf_esmfold.detect_hf_esm2_encoder(model)
        assert spec is not None
        slab = _pack_raw_bf16_esm2_slab_cpu(model, spec)
        assert hf_esmfold._bind_esm2_slab_views(model.encoder, slab, spec, root_model=model) is True
        assert hf_esmfold.accelerate_hf_esm2(model, share_weight_slab=True, strict=True).active is True
        # Populate the cache entry matching the rebound CPU slab so _get_slab keeps backing alive.
        eff_flags, _eff_budget = hf_esmfold._resolve_esm2_flags_and_budget(0, 0, torch.device("cpu"))
        tape_mask = int(torch_ops.EsmcFlag.TAPE_AUTO) | int(torch_ops.EsmcFlag.TAPE_RESIDENT)
        cfg_key = ("cpu", 0, int(eff_flags) & ~tape_mask)
        param_sig, _has_inf = hf_esmfold._esm2_param_signature(model.encoder)
        model.encoder._afm_esm2_slab_cache[cfg_key] = (param_sig, slab)  # type: ignore[attr-defined]
        return model, spec, slab

    # Fake minimal esm2_forward that differentiates w.r.t. x using slab bytes directly (mirrors CUDA kernel).
    def _slab_sensitive_esm2_fwd(
        x: torch.Tensor,
        slab: torch.Tensor,
        _ws: torch.Tensor,
        *,
        n_layers: int,
        n_heads: int,
        ff_hidden: int,
        **_kw: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = int(x.shape[-1])
        offs = hf_esmfold._compute_esmc_bf16_block_offsets(
            d, ff_hidden, attn_ln_has_bias=True, ffn_ln_has_bias=True,
            act_is_gelu=True, no_qk_ln=True, has_proj_bias=True,
        )
        _ = (n_layers, n_heads)
        base = offs["data_offset"]
        w_q = slab.narrow(0, base + offs["w_qkv"], d * d * 2).view(torch.bfloat16).view(d, d)

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, xi: torch.Tensor, sl: torch.Tensor) -> torch.Tensor:
                ctx.save_for_backward(sl)
                wq = sl.narrow(0, base + offs["w_qkv"], d * d * 2).view(torch.bfloat16).view(d, d)
                return F.linear(xi.float(), wq.float()).to(dtype=xi.dtype)

            @staticmethod
            def backward(ctx: Any, go: torch.Tensor) -> tuple[torch.Tensor, None]:
                (sl,) = ctx.saved_tensors
                wq = sl.narrow(0, base + offs["w_qkv"], d * d * 2).view(torch.bfloat16).view(d, d)
                dx = go.float() @ wq.float()
                return dx.to(dtype=go.dtype), None

        _ = w_q
        return _Fn.apply(x, slab), torch.empty((0,), dtype=x.dtype), torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch_ops, "esm2_forward", _slab_sensitive_esm2_fwd)

    # 1) Raw query.weight.zero_() between fwd and bwd MUST raise RuntimeError (no silent wrong grad!).
    m1, _sp1, _sl1 = _setup_bound_model(seed=11)
    try:
        x1 = torch.randn((1, 4, 128), dtype=torch.bfloat16, requires_grad=True)
        out1 = m1.encoder(x1)
        loss1 = out1.last_hidden_state.float().sum()
        with torch.no_grad():
            m1.encoder.layer[0].attention.self.query.weight.zero_()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss1.backward()
    finally:
        hf_esmfold.unpatch_module(m1)

    # 2) load_state_dict between fwd and bwd MUST rematerialize BEFORE mutating the slab,
    #    keeping the old slab byte-identical and yielding exact original-weight dx!
    m2, _sp2, sl2 = _setup_bound_model(seed=23)
    try:
        slab_before = sl2.detach().clone()
        orig_w_q = m2.encoder.layer[0].attention.self.query.weight.detach().clone()
        # Disable emb_layer_norm_after before snapshotting new_sd so PyTorch's own
        # LayerNorm.weight copy_() in load_state_dict(assign=False) doesn't mask
        # testing _Esm2SlabVersionGuard + untouched live slab bytes.
        m2.encoder.emb_layer_norm_after = nn.Identity()
        new_sd = {k: (v.detach().clone() + 0.5) if "query.weight" in k else v.detach().clone() for k, v in m2.state_dict().items()}
        x2 = torch.randn((1, 4, 128), dtype=torch.bfloat16, requires_grad=True)
        out2 = m2.encoder(x2)
        loss2 = out2.last_hidden_state.float().sum()

        # Run load_state_dict(assign=False) BEFORE backward!
        m2.load_state_dict(new_sd, strict=True, assign=False)
        assert getattr(m2.encoder, "_afm_esm2_slab_backing", None) is None
        assert torch.equal(sl2, slab_before), "load_state_dict overwrote the live slab!"
        assert torch.equal(
            m2.encoder.layer[0].attention.self.query.weight,
            new_sd["encoder.layer.0.attention.self.query.weight"],
        )

        # In-flight backward computes exact original-weight dx (NOT corrupted by new_sd)!
        loss2.backward()
        assert x2.grad is not None
        x_ref = x2.detach().clone().requires_grad_(True)
        y_ref = F.linear(x_ref.float(), orig_w_q.float()).to(torch.bfloat16)
        y_ref.float().sum().backward()
        assert torch.allclose(x2.grad.float(), x_ref.grad.float(), atol=1e-2, rtol=1e-2)
    finally:
        hf_esmfold.unpatch_module(m2)

    # 3) p.zero_() BEFORE load_state_dict between fwd and bwd MUST still raise RuntimeError!
    m3, _sp3, _sl3 = _setup_bound_model(seed=37)
    try:
        new_sd3 = {k: v.detach().clone() for k, v in m3.state_dict().items()}
        x3 = torch.randn((1, 4, 128), dtype=torch.bfloat16, requires_grad=True)
        out3 = m3.encoder(x3)
        loss3 = out3.last_hidden_state.float().sum()
        with torch.no_grad():
            m3.encoder.layer[0].attention.self.query.weight.zero_()
        m3.load_state_dict(new_sd3, strict=True)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss3.backward()
    finally:
        hf_esmfold.unpatch_module(m3)








