"""Targeted CPU regression tests for Wave 13 Astra audit P0/P1 surgical fixes."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys
import types
from typing import Any
import weakref

import numpy as np
import pytest
import torch
import torch.nn as nn

from ariax_formers.jax import mpnn_ops as jmpnn
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.torch import diffusion_graph as dgraph
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, OpFlag
from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_ROOT = REPO_ROOT / "csrc"


def _freeze(mod: nn.Module) -> nn.Module:
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def _install_fake_mod(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent_name = ".".join(parts[:i])
        if parent_name not in sys.modules:
            pkg = types.ModuleType(parent_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent_name, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------------------
# A. Core CUDA / Bridge / ops.py
# ---------------------------------------------------------------------------

def test_p0_1_trimul_padding_zeroed_before_seam1() -> None:
    src = (CSRC_ROOT / "core" / "engine" / "pairformer_engine.cpp").read_text(encoding="utf-8")
    seam1_idx = src.index("} else if (seam1_ok) {")
    launch_idx = src.index("megafuse::launch_seam1_tm_out_k3_to_tm_in_k1(", seam1_idx)
    window = src[seam1_idx:launch_idx]
    assert "if (np_out > cfg.L)" in window
    assert "cudaMemsetAsync(a_in_pl, 0, static_cast<size_t>(2ULL * m_s1_b), stream) != cudaSuccess" in window
    assert "return AFM_PF_ERR_CUDA;" in window
    # Ensure tm_mxfp8_ok branch (which requires L % 8 == 0 and has no np_out) was untouched.
    mx_idx = src.index("if (tm_mxfp8_ok) {")
    assert "np_out" not in src[mx_idx:seam1_idx]


def test_p0_3_edm_pre_no_output_aliasing() -> None:
    src = (CSRC_ROOT / "torch_ext" / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    fn_idx = src.index("py_diff_edm_pre_v2(")
    end_idx = src.index("py_diff_edm_post_v2(", fn_idx)
    body = src[fn_idx:end_idx]
    assert "at::Tensor x_noisy_in = at::empty(x_f.sizes(), x_f.options());" in body
    assert ": x_aug;" not in body


def test_p1_2_edm_int_step_idx_uses_torch_full_i32(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_pre: list[torch.Tensor] = []
    seen_post: list[torch.Tensor] = []

    def _fake_pre(x, noise, sigma_sched, step_idx, *rest):
        _ = (noise, sigma_sched, rest)
        seen_pre.append(step_idx)
        return x, x.clone(), torch.zeros((1,), dtype=torch.float32)

    def _fake_post(x_aug, x_denoised, sigma_sched, step_idx, *rest):
        _ = (x_denoised, sigma_sched, rest)
        seen_post.append(step_idx)
        return x_aug

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_edm_pre_v2", _fake_pre)
    monkeypatch.setattr(torch.ops.ariax_formers, "diff_edm_post_v2", _fake_post)

    x = torch.zeros((1, 4, 3), dtype=torch.float32)
    sched = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float32)
    torch_ops.diff_edm_pre_v2(x, None, sched, 1)
    torch_ops.diff_edm_post_v2(x, x, sched, 1)

    assert len(seen_pre) == 1 and seen_pre[0].dtype == torch.int32 and seen_pre[0].ndim == 0 and int(seen_pre[0].item()) == 1
    assert len(seen_post) == 1 and seen_post[0].dtype == torch.int32 and seen_post[0].ndim == 0 and int(seen_post[0].item()) == 1
    for fn in (torch_ops.diff_edm_pre_v2, torch_ops.diff_edm_post_v2):
        fn_src = inspect.getsource(fn)
        assert "torch.full((), int(step_idx), dtype=torch.int32, device=sigma_sched.device)" in fn_src
        assert "dtype=torch.int64" not in fn_src


def test_p1_3_edm_centering_fp64_mean_subtraction() -> None:
    src = (CSRC_ROOT / "core" / "kernels" / "common" / "diffusion_200step_tu.cu").read_text(encoding="utf-8")
    assert "__shared__ double s_mean[3];" in src
    assert "const double mean_x = s_mean[0], mean_y = s_mean[1], mean_z = s_mean[2];" in src
    assert "static_cast<float>(static_cast<double>(x_in[off + 0ULL]) - mean_x)" in src
    assert "static_cast<float>(static_cast<double>(x_in[off + 1ULL]) - mean_y)" in src
    assert "static_cast<float>(static_cast<double>(x_in[off + 2ULL]) - mean_z)" in src
    # Verify exact cancellation behavior on [2^24, 2^24 + 2].
    vals = np.array([16777216.0, 16777218.0], dtype=np.float32)
    mean_d = float(np.sum(vals.astype(np.float64)) / 2.0)
    centered = (vals.astype(np.float64) - mean_d).astype(np.float32)
    assert centered.tolist() == [-1.0, 1.0]


# ---------------------------------------------------------------------------
# B. Layer-2 Plugins & convert.py
# ---------------------------------------------------------------------------

class _AdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int) -> None:
        super().__init__()
        self.layernorm_a = nn.LayerNorm(c_a, elementwise_affine=False)
        self.layernorm_s = nn.LayerNorm(c_s, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_s_nobias = nn.Linear(c_s, c_a, bias=False)


class _RawBiohubEf2Diff(nn.Module):
    def __init__(self, c_s: int = 64, c_s_cond: int = 32, c_z: int = 16, h_s: int = 4, tf: int = 2) -> None:
        super().__init__()
        ab = nn.Module()
        ab.num_heads = h_s
        ab.adaln = _AdaLN(c_s, c_s_cond)
        ab.norm_z = nn.LayerNorm(c_z, bias=False)
        ab.proj_z = nn.Linear(c_z, h_s, bias=False)
        ab.q_proj = nn.Linear(c_s, c_s, bias=True)
        ab.kv_proj = nn.Linear(c_s, 2 * c_s, bias=False)
        ab.g_proj = nn.Linear(c_s, c_s, bias=False)
        ab.out_proj = nn.Linear(c_s, c_s, bias=False)
        ab.out_gate = nn.Linear(c_s_cond, c_s, bias=True)
        tb = nn.Module()
        tb.adaln = _AdaLN(c_s, c_s_cond)
        tb.lin_swish = nn.Linear(c_s, 2 * c_s * tf, bias=False)
        tb.lin_out = nn.Linear(c_s * tf, c_s, bias=False)
        tb.output_gate = nn.Linear(c_s_cond, c_s, bias=True)
        self.attn_blocks = nn.ModuleList([ab])
        self.transition_blocks = nn.ModuleList([tb])

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_hidden_states: torch.Tensor,
        attention_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, list[Any]]:
        _ = (token_hidden_states, attention_bias)
        return hidden_states, []


def test_p0_2_and_p1_5_esmfold2_raw_z_hoist_uses_stripped_cz0_slab_and_c_s_cond(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    fwd_calls: list[tuple[torch.Tensor, int]] = []

    def _fake_pack(w_dict: dict[str, Any], **kw: Any) -> torch.Tensor:
        pack_calls.append((dict(w_dict), dict(kw)))
        marker = 2 if int(kw["c_z"]) == 0 else 1
        return torch.full((16,), marker, dtype=torch.uint8)

    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", _fake_pack)
    monkeypatch.setattr(ef2_plugin, "_has_diff_precompute_op", lambda: True)
    monkeypatch.setattr(
        ef2_plugin,
        "_try_diff_precompute_biases",
        lambda *args, **kw: torch.zeros((1, 4, 4, 4), dtype=torch.float32),
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda *args: (fwd_calls.append((args[4], int(args[7]))), (args[0] + 1.0, torch.empty((0,), dtype=torch.uint8)))[1],
    )

    mod = _freeze(_RawBiohubEf2Diff(c_s=64, c_s_cond=32, c_z=16, h_s=4, tf=2))
    h = torch.randn(1, 4, 64)
    s = torch.randn(1, 4, 32)
    z = torch.randn(1, 4, 4, 16)
    handled, out = ef2_plugin._dispatch_esmfold2_diff_call(mod, type(mod).forward, (h, s, z), {})
    assert handled is True
    assert torch.allclose(out[0], h + 1.0)

    # First pack is raw (c_z=16, c_s_cond=32); second is stripped precomputed (c_z=0, c_s_cond=32).
    assert len(pack_calls) == 2
    assert int(pack_calls[0][1]["c_z"]) == 16
    assert int(pack_calls[0][1]["c_s_cond"]) == 32
    stripped_w, stripped_kw = pack_calls[1]
    assert int(stripped_kw["c_z"]) == 0
    assert int(stripped_kw["c_s_cond"]) == 32
    assert stripped_kw["op_flags"] & int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
    assert not any(k.endswith((".apb.z.w", ".apb.z.b", ".apb.ln_z.w", ".apb.ln_z.b")) for k in stripped_w)

    # diff_transformer_fwd received the stripped slab (marker==2) and precomputed flags!
    assert len(fwd_calls) == 1
    assert int(fwd_calls[0][0][0].item()) == 2
    assert fwd_calls[0][1] & int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)


def test_p0_2_boltz2_and_convert_stripped_slab_helper() -> None:
    class _Owner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))

    owner = _Owner()
    seen_kw: list[tuple[dict[str, Any], dict[str, Any]]] = []
    weights = {
        "b0.apb.ln_z.w": torch.ones(4),
        "b0.apb.ln_z.b": torch.zeros(4),
        "b0.apb.z.w": torch.ones(2, 4),
        "b0.apb.z.b": torch.zeros(2),
        "b0.apb.q.w": torch.ones(8, 8),
    }
    precomp_flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
    entry = boltz2_plugin._get_or_build_stripped_diff_precomp_slab(
        owner,
        list(owner.parameters()),
        lambda: weights,
        cache=GLOBAL_TORCH_SLAB_CACHE,
        pack_fn=lambda w, **kw: (seen_kw.append((dict(w), dict(kw))), torch.zeros(16, dtype=torch.uint8))[1],
        pack_kwargs={"c_z": 4, "op_flags": int(OpFlag.SINGLE_APB), "c_s_cond": 32},
        device=torch.device("cpu"),
        arch_id=0,
        precision_policy="bf16_ref",
        model_kind=int(ModelKind.DIFFUSION),
        precomp_slab_flags=precomp_flags,
    )
    assert entry is not None
    assert len(seen_kw) == 1
    assert list(seen_kw[0][0].keys()) == ["b0.apb.q.w"]
    assert int(seen_kw[0][1]["c_z"]) == 0
    assert int(seen_kw[0][1]["op_flags"]) == precomp_flags
    assert int(seen_kw[0][1]["c_s_cond"]) == 32

    conv_src = (REPO_ROOT / "python" / "ariax_formers" / "torch" / "convert.py").read_text(encoding="utf-8")
    assert "_get_or_build_stripped_diff_precomp_slab(" in conv_src
    assert "dispatch_slab = stripped_entry.slab" in conv_src


def test_p0_4_and_p1_4_esmc_zero_spike_inference_mode_and_deferred_rollback() -> None:
    d, ff, n_layers = 8, 16, 2
    offs = {
        "data_offset": 0,
        "block_stride_bytes": 4096,
        "w_qkv": 0,
        "w_o": 512,
        "w_12": 1024,
        "w_3": 2048,
        "attn_ln_w": 2560,
        "attn_ln_b": 2688,
        "q_ln_w": 2816,
        "k_ln_w": 2944,
        "ffn_ln_w": 3072,
        "ffn_ln_b": 3200,
    }
    slab_bytes = n_layers * offs["block_stride_bytes"]

    def _make_fake_esmc() -> tuple[nn.Module, esmc_plugin.EsmcStandaloneSpec, list[torch.Tensor]]:
        mod = nn.Module()
        layers = nn.ModuleList()
        orig_snaps: list[torch.Tensor] = []
        for i in range(n_layers):
            blk = nn.Module()
            blk.attn = nn.Module()
            blk.attn.layernorm_qkv = nn.Module()
            blk.attn.layernorm_qkv.weight = nn.Parameter(torch.full((d,), float(i + 1), dtype=torch.float32))
            blk.attn.layernorm_qkv.bias = nn.Parameter(torch.full((d,), float(i + 0.5), dtype=torch.float32))
            blk.attn.q_ln = nn.Module()
            blk.attn.q_ln.weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
            blk.attn.k_ln = nn.Module()
            blk.attn.k_ln.weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
            blk.attn.out_proj = nn.Module()
            blk.attn.out_proj.weight = nn.Parameter(torch.randn(d, d, dtype=torch.bfloat16))
            blk.ffn = nn.Module()
            blk.ffn.norm = nn.Module()
            blk.ffn.norm.weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
            blk.ffn.norm.bias = nn.Parameter(torch.zeros(d, dtype=torch.float32))
            blk.ffn.w1 = nn.Module()
            blk.ffn.w1.weight = nn.Parameter(torch.randn(2 * ff, d, dtype=torch.bfloat16))
            blk.ffn.w2 = nn.Module()
            blk.ffn.w2.weight = nn.Parameter(torch.randn(d, ff, dtype=torch.bfloat16))
            # Build minimal flat view plan directly via patched helper below.
            layers.append(blk)
            for p in blk.parameters():
                orig_snaps.append(p.detach().clone())
        mod.layers = layers
        spec = esmc_plugin.EsmcStandaloneSpec(
            kind="hf_esmc",
            n_total_layers=n_layers,
            prefix_blocks=0,
            n_native_layers=n_layers,
            d_model=d,
            n_heads=2,
            head_dim=4,
            ff_hidden=ff,
            residue_scaling_factor=1.0,
            rope_base=10000.0,
            ln_eps=1e-5,
            attn_ln_has_bias=True,
            ffn_ln_has_bias=True,
            has_final_norm=False,
            return_style="tuple",
            op_flags=0,
            is_hf_esmc=True,
        )
        return mod, spec, orig_snaps

    orig_collect = esmc_plugin._collect_hf_esmc_view_plan

    def _fake_plan(mod: Any, spec: Any, offs_d: Any, expected_device: Any = None):
        _ = (spec, expected_device)
        flat: list[tuple[Any, int, tuple[int, ...], Any]] = []
        per_layer: list[list[tuple[Any, int, tuple[int, ...], Any]]] = []
        for i, blk in enumerate(mod.layers):
            base = int(offs_d["data_offset"]) + i * int(offs_d["block_stride_bytes"])
            cur_l = [
                (blk.attn.layernorm_qkv.weight, base + offs_d["attn_ln_w"], (d,), torch.float32),
                (blk.attn.layernorm_qkv.bias, base + offs_d["attn_ln_b"], (d,), torch.float32),
                (blk.attn.q_ln.weight, base + offs_d["q_ln_w"], (d,), torch.float32),
                (blk.attn.k_ln.weight, base + offs_d["k_ln_w"], (d,), torch.float32),
                (blk.attn.out_proj.weight, base + offs_d["w_o"], (d, d), torch.bfloat16),
                (blk.ffn.norm.weight, base + offs_d["ffn_ln_w"], (d,), torch.float32),
                (blk.ffn.norm.bias, base + offs_d["ffn_ln_b"], (d,), torch.float32),
                (blk.ffn.w1.weight, base + offs_d["w_12"], (2 * ff, d), torch.bfloat16),
                (blk.ffn.w2.weight, base + offs_d["w_3"], (d, ff), torch.bfloat16),
            ]
            flat.extend(cur_l)
            per_layer.append(cur_l)
        return flat, per_layer

    esmc_plugin._collect_hf_esmc_view_plan = _fake_plan  # type: ignore[assignment]
    try:
        # 1) Calling inside torch.inference_mode() must allocate a non-inference slab and succeed!
        mod1, spec1, _ = _make_fake_esmc()
        with torch.inference_mode():
            slab = esmc_plugin._pack_hf_esmc_host_staged_slab(
                mod1,
                spec1,
                torch.device("cpu"),
                offs=offs,
                slab_bytes=slab_bytes,
                alloc_slab_fn=lambda n, dev: torch.zeros(int(n) + 256, dtype=torch.uint8, device=dev),
                pack_layer_fn=lambda ld, dst, idx: None,
            )
        assert not slab.is_inference()
        assert int(slab.storage_offset()) >= 0

        # 2) Mid-pack failure on layer 1 must NOT have bound layer 0 params to target_slab, and restores all params.
        mod2, spec2, snaps2 = _make_fake_esmc()
        l0_param = mod2.layers[0].attn.out_proj.weight
        seen_l0_numel_during_l1: list[int] = []

        def _fail_on_l1(ld: Any, dst: torch.Tensor, idx: int) -> None:
            _ = (ld, dst)
            if idx == 1:
                seen_l0_numel_during_l1.append(int(l0_param.numel()))
                raise RuntimeError("simulated_oom_layer_1")

        with pytest.raises(RuntimeError, match="simulated_oom_layer_1"):
            esmc_plugin._pack_hf_esmc_host_staged_slab(
                mod2,
                spec2,
                torch.device("cpu"),
                offs=offs,
                slab_bytes=slab_bytes,
                alloc_slab_fn=lambda n, dev: torch.zeros(int(n) + 256, dtype=torch.uint8, device=dev),
                pack_layer_fn=_fail_on_l1,
            )
        # Layer 0 remained empty (NOT bound to target_slab!) while layer 1 packed.
        assert seen_l0_numel_during_l1 == [0]
        for p, snap in zip(mod2.parameters(), snaps2):
            assert torch.equal(p.detach(), snap)
        assert ".clone().contiguous()" not in inspect.getsource(esmc_plugin._pack_hf_esmc_host_staged_slab)
    finally:
        esmc_plugin._collect_hf_esmc_view_plan = orig_collect  # type: ignore[assignment]


class _ConfigurableSwa(nn.Module):
    def __init__(self, mode: str = "qkvg_nobias", kv_bias: bool = False, c_atom: int = 64, h_s: int = 2) -> None:
        super().__init__()
        self.half_window = 64
        blk = nn.Module()
        blk.adaln_modulation = nn.Linear(384, 6 * c_atom, bias=True)
        attn = nn.Module()
        attn.num_heads = h_s
        if mode == "qkvg_nobias":
            attn.qkvg_proj = nn.Linear(c_atom, 4 * c_atom, bias=kv_bias)
        elif mode == "qkv_gated":
            attn.qkv_proj = nn.Linear(c_atom, 3 * c_atom, bias=kv_bias)
            attn.gate_proj = nn.Linear(c_atom, c_atom, bias=False)
        elif mode == "qkv_ungated":
            attn.qkv_proj = nn.Linear(c_atom, 3 * c_atom, bias=kv_bias)
        elif mode == "split_kv_bias":
            attn.q_proj = nn.Linear(c_atom, c_atom, bias=False)
            attn.k_proj = nn.Linear(c_atom, c_atom, bias=kv_bias)
            attn.v_proj = nn.Linear(c_atom, c_atom, bias=False)
        attn.out_proj = nn.Linear(c_atom, c_atom, bias=False)
        blk.self_attn = attn
        mlp = nn.Module()
        mlp.gate_up_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
        mlp.down_proj = nn.Linear(2 * c_atom, c_atom, bias=False)
        blk.mlp = mlp
        self.layers = nn.ModuleList([blk])

    def forward(
        self,
        a: torch.Tensor,
        mod_6way: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (mod_6way, rope_cos, rope_sin, atom_mask)
        return a


def test_p0_5_esmfold2_swa_has_gate_and_rejects_kv_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    gated_qkvg = _freeze(_ConfigurableSwa("qkvg_nobias", kv_bias=False))
    gated_sep = _freeze(_ConfigurableSwa("qkv_gated", kv_bias=False))
    ungated = _freeze(_ConfigurableSwa("qkv_ungated", kv_bias=False))
    spec_qkvg = ef2_plugin.detect_esmfold2_atom_swa_module(gated_qkvg)
    spec_sep = ef2_plugin.detect_esmfold2_atom_swa_module(gated_sep)
    spec_ung = ef2_plugin.detect_esmfold2_atom_swa_module(ungated)
    assert spec_qkvg is not None and spec_qkvg.has_gate is True
    assert spec_sep is not None and spec_sep.has_gate is True
    assert spec_ung is not None and spec_ung.has_gate is False

    # Reject any SWA block carrying K/V biases.
    assert ef2_plugin.detect_esmfold2_atom_swa_module(_ConfigurableSwa("qkvg_nobias", kv_bias=True)) is None
    assert ef2_plugin.detect_esmfold2_atom_swa_module(_ConfigurableSwa("qkv_ungated", kv_bias=True)) is None
    assert ef2_plugin.detect_esmfold2_atom_swa_module(_ConfigurableSwa("split_kv_bias", kv_bias=True)) is None

    seen_gates: list[bool] = []
    monkeypatch.setattr(
        torch_ops,
        "atom_swa_transformer_fwd",
        lambda a, *args, **kw: (seen_gates.append(bool(kw["has_gate"])), a)[1],
    )
    a = torch.randn(1, 8, 64)
    m = torch.randn(1, 8, 384)
    rc = torch.ones(1, 8, 32)
    rs = torch.zeros(1, 8, 32)
    assert ef2_plugin._dispatch_esmfold2_atom_swa_call(gated_qkvg, type(gated_qkvg).forward, (a, m, rc, rs), {})[0] is True
    assert ef2_plugin._dispatch_esmfold2_atom_swa_call(ungated, type(ungated).forward, (a, m, rc, rs), {})[0] is True
    assert seen_gates == [True, False]


def test_p1_6_esmfold2_no_duplicate_upstream_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    diff_calls = 0
    swa_calls = 0

    class _BoomDiff(_RawBiohubEf2Diff):
        def forward(self, hidden_states, token_hidden_states, attention_bias):
            nonlocal diff_calls
            diff_calls += 1
            raise RuntimeError("upstream_diff_boom")

    class _BoomSwa(_ConfigurableSwa):
        def forward(self, a, mod_6way, rope_cos, rope_sin, atom_mask=None):
            nonlocal swa_calls
            swa_calls += 1
            raise RuntimeError("upstream_swa_boom")

    _install_fake_mod(
        monkeypatch,
        "transformers.models.esmfold2.modeling_esmfold2",
        EsmFold2DiffusionTransformer=_BoomDiff,
        EsmFold2SWAAtomTransformer=_BoomSwa,
    )
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda *args: (_ for _ in ()).throw(RuntimeError("native_diff_fail")),
    )
    monkeypatch.setattr(
        torch_ops,
        "atom_swa_transformer_fwd",
        lambda *args, **kw: (_ for _ in ()).throw(RuntimeError("native_swa_fail")),
    )

    res = ef2_plugin.patch_esmfold2()
    assert res.active is True
    try:
        dm = _freeze(_BoomDiff())
        with pytest.raises(RuntimeError, match="upstream_diff_boom"):
            dm(torch.randn(1, 4, 64), torch.randn(1, 4, 32), torch.randn(1, 4, 4, 16))
        assert diff_calls == 1

        sm = _freeze(_BoomSwa("qkv_ungated", kv_bias=False))
        with pytest.raises(RuntimeError, match="upstream_swa_boom"):
            sm(torch.randn(1, 8, 64), torch.randn(1, 8, 384), torch.ones(1, 8, 32), torch.zeros(1, 8, 32))
        assert swa_calls == 1
    finally:
        ef2_plugin.unpatch_esmfold2()


def test_p1_1_boltz2_precomputed_atom_transformer_sets_flags_before_slab_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_flags: list[int] = []
    fake_spec = boltz2_plugin.AtomTransformerSpec(
        n_blocks=1,
        c_s=64,
        c_s_cond=64,
        c_z=0,
        h_s=4,
        d_s=16,
        w_q=32,
        w_k=128,
        single_trans_hidden=128,
        trans_factor=2,
        eps_norm=1e-5,
        precomputed_bias=True,
        attn_mask_bias=-1e9,
    )

    class _FakeAtomTrans(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))

        def forward(self, q, c, p, mask=None):
            _ = (c, p, mask)
            return q

    monkeypatch.setattr(boltz2_plugin, "detect_atom_transformer_module", lambda m, **kw: fake_spec)
    monkeypatch.setattr(boltz2_plugin, "_extract_atom_transformer_tensors", lambda m, s: {})
    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", lambda w, **kw: torch.zeros(16, dtype=torch.uint8))
    monkeypatch.setattr(
        boltz2_plugin,
        "_try_atom_transformer_fwd",
        lambda *args, **kw: (seen_flags.append(int(kw["op_flags"])), args[0])[1],
    )
    monkeypatch.setattr(boltz2_plugin, "_resolve_cuda_arch_for_device", lambda dev: 0)

    mod = _freeze(_FakeAtomTrans())
    res = boltz2_plugin.patch_atom_transformer_module(
        mod, plugin_name="boltz2", orig_registry=weakref.WeakKeyDictionary()
    )
    assert res.active is True
    q = torch.randn(1, 32, 64)
    c = torch.randn(1, 32, 64)
    p = torch.randn(1, 1, 4, 32, 128)
    _ = mod(q, c, p)
    assert len(seen_flags) == 1
    req = int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
    assert (seen_flags[0] & req) == req


def test_p0_6_boltz2_versionless_tensor_kwargs_are_dynamic() -> None:
    normal_t = torch.ones((2, 3))
    with torch.inference_mode():
        inf_t = torch.ones((2, 3))
    _args, dyn_kw, static_kw = boltz2_plugin._partition_atom_diffusion_inputs(
        (),
        {"cond": inf_t, "nested": {"x": inf_t}, "stable": normal_t, "step_idx": 0},
    )
    assert "cond" in dyn_kw and "nested" in dyn_kw and "step_idx" in dyn_kw
    assert "stable" in static_kw and "cond" not in static_kw and "nested" not in static_kw

    # End-to-end replay check: updating an inference conditioning tensor refreshes output!
    def _fake_backend(fn, dyn_args, static_kw_merged, warmup_iters):
        _ = warmup_iters
        static_out = fn(*dyn_args, **static_kw_merged)

        class _G:
            def replay(self) -> None:
                res = fn(*dyn_args, **static_kw_merged)
                static_out.copy_(res)

        return _G(), static_out

    runner = dgraph.DiffusionGraphRunner(capture_backend=_fake_backend, warmup_iters=0)
    with torch.inference_mode():
        x = torch.zeros((2, 3))
        cond = torch.full((2, 3), 1.0)
        _, dkw1, skw1 = boltz2_plugin._partition_atom_diffusion_inputs((x,), {"cond": cond})
        out1 = runner.run_step(lambda a, cond: a + cond, (x,), dynamic_kwargs=dkw1, static_kwargs=skw1, epoch_key=(1, 0), clone_output=True)
        cond_v2 = torch.full((2, 3), 5.0)
        _, dkw2, skw2 = boltz2_plugin._partition_atom_diffusion_inputs((x,), {"cond": cond_v2})
        out2 = runner.run_step(lambda a, cond: a + cond, (x,), dynamic_kwargs=dkw2, static_kwargs=skw2, epoch_key=(1, 0), clone_output=True)
    assert torch.allclose(out1, torch.full((2, 3), 1.0))
    assert torch.allclose(out2, torch.full((2, 3), 5.0))


def test_p1_7_boltz2_proj_slab_cache_key_invalidates_on_inplace_weight_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack_calls = 0

    def _fake_pack_v2(*args, **kw):
        nonlocal pack_calls
        pack_calls += 1
        return torch.full((8,), pack_calls, dtype=torch.uint8)

    monkeypatch.setattr(torch_ops, "bias_projection_pack_v2", _fake_pack_v2, raising=False)

    class _ProjOwner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 2, bias=False)

    owner = _ProjOwner()
    weights_fn = lambda: {"b0.apb.z.w": owner.proj.weight}

    r1 = boltz2_plugin._get_or_build_diff_bias_proj_slab_v2(
        owner, weights_fn, n_blocks=1, c_z=4, h_s=2, device=torch.device("cpu")
    )
    r2 = boltz2_plugin._get_or_build_diff_bias_proj_slab_v2(
        owner, weights_fn, n_blocks=1, c_z=4, h_s=2, device=torch.device("cpu")
    )
    assert r1 is not None and r2 is not None and pack_calls == 1
    assert int(r1[0][0].item()) == int(r2[0][0].item()) == 1

    with torch.no_grad():
        owner.proj.weight.add_(1.0)
    r3 = boltz2_plugin._get_or_build_diff_bias_proj_slab_v2(
        owner, weights_fn, n_blocks=1, c_z=4, h_s=2, device=torch.device("cpu")
    )
    assert r3 is not None and pack_calls == 2
    assert int(r3[0][0].item()) == 2


# ---------------------------------------------------------------------------
# C. JAX MPNN & Pairformer Sync
# ---------------------------------------------------------------------------

def test_p0_7_jax_mpnn_csr_validation_and_kernel_guard() -> None:
    slab_bytes = jmpnn.compute_mpnn_slab_offsets(is_bf16=False)["slab_bytes"]
    slab = np.zeros((slab_bytes,), dtype=np.uint8)
    length = 6
    x = np.zeros((1, length, 4, 3), dtype=np.float32)
    mask = np.ones((1, length), dtype=np.float32)
    r_idx = np.arange(length, dtype=np.int32)[None, :]
    c_lbl = np.zeros((1, length), dtype=np.int32)
    cm = np.ones((1, length), dtype=np.float32)
    s_true = np.zeros((1, length), dtype=np.int32)

    bad_cases = [
        (np.array([1, 3, 6], dtype=np.int32), np.arange(6, dtype=np.int32)),        # bad start != 0
        (np.array([0, 3, 5], dtype=np.int32), np.arange(6, dtype=np.int32)),        # bad end L-1
        (np.array([0, 0, 6], dtype=np.int32), np.arange(6, dtype=np.int32)),        # empty group
        (np.array([0, 4, 2, 6], dtype=np.int32), np.arange(6, dtype=np.int32)),     # non-monotonic
        (np.array([0, 3, 6], dtype=np.int32), np.array([0, 1, 1, 3, 4, 5], dtype=np.int32)),  # duplicate node
        (np.array([0, 3, 6], dtype=np.int32), np.array([0, 1, 2, 3, 4, 6], dtype=np.int32)),  # OOB node
    ]
    for off, nod in bad_cases:
        with pytest.raises(ValueError, match="group_"):
            jmpnn.mpnn_sample_fwd(
                slab, x, mask, r_idx, c_lbl, cm, s_true,
                group_offsets=off, group_nodes=nod, tie_groups=True, use_ffi=False,
            )

    # Tracer objects must skip host validation without syncing.
    class _FakeTracer:
        pass

    fake_jax = types.ModuleType("jax")
    fake_core = types.ModuleType("jax.core")
    fake_core.Tracer = _FakeTracer  # type: ignore[attr-defined]
    fake_jax.core = fake_core  # type: ignore[attr-defined]
    old_jax = sys.modules.get("jax")
    sys.modules["jax"] = fake_jax
    try:
        jmpnn._validate_tied_csr_host(_FakeTracer(), _FakeTracer(), length=6, num_groups=2)
    finally:
        if old_jax is None:
            sys.modules.pop("jax", None)
        else:
            sys.modules["jax"] = old_jax

    cu_src = (CSRC_ROOT / "core" / "kernels" / "common" / "mpnn_sample_tu.cu").read_text(encoding="utf-8")
    assert "rank_out[b_off + i] = static_cast<int32_t>(L);" in cu_src
    assert "atomicMin(addr, val);" in cu_src
    assert "mpnn_atomic_min_i32(&rank_out[b_off + static_cast<uint32_t>(node)], static_cast<int32_t>(g));" in cu_src
    assert "p.S_out[b_node_base + i] = static_cast<int32_t>(AFM_MPNN_SENTINEL_AA);" in cu_src


def test_p1_8_jax_mpnn_selects_matching_arch_and_jax_so() -> None:
    matches = [
        "/cache/libariax_formers_jax_ffi_sm120a_jax050_aaa111.so",
        "/cache/libariax_formers_jax_ffi_sm120a_jax049_zzz999.so",
        "/cache/libariax_formers_jax_ffi_sm90a_jax050_bbb222.so",
    ]
    # Lexicographically sm90a sorts AFTER sm120a; arch+ABI filter must select sm120a_jax050.
    picked = jmpnn._select_jax_ffi_so(matches, arch_tag="sm120a", jax_tag="jax050")
    assert picked is not None and picked.name == "libariax_formers_jax_ffi_sm120a_jax050_aaa111.so"
    assert jmpnn._select_jax_ffi_so(matches, arch_tag="sm80", jax_tag="jax050") is None
    assert jmpnn._select_jax_ffi_so(matches, arch_tag="sm120a", jax_tag="jax060") is None
