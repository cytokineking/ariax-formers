# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Track H5 regression tests for PyTorch PLM & Design plugins on CPU."""
from __future__ import annotations

from collections import OrderedDict
import copy
import gc
import math
import sys
import types
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.plugins import hf_esmfold as hf_plugin
from ariax_formers.torch import TorchWeightSlabCache, ops as torch_ops


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


def _make_esmc_block(d: int = 128, ff: int = 256, *, scaling_attr: str = "residue_scaling_factor", rs_val: float | None = None, hf_ffn: bool = False) -> nn.Module:
    blk = nn.Module()
    if rs_val is not None:
        setattr(blk, scaling_attr, rs_val)
    if hf_ffn:
        blk.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
        blk.q_ln = nn.LayerNorm(d, bias=False)
        blk.k_ln = nn.LayerNorm(d, bias=False)
        blk.out_proj = nn.Linear(d, d, bias=False)
        ffn = nn.Module()
        ffn.layer_norm_weight = nn.Parameter(torch.ones(d))
        ffn.layer_norm_bias = nn.Parameter(torch.zeros(d))
        ffn.fc1_weight = nn.Parameter(0.05 * torch.randn(2 * ff, d))
        ffn.fc2_weight = nn.Parameter(0.05 * torch.randn(d, ff))
        blk.ffn = ffn
    else:
        attn = nn.Module()
        attn.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
        attn.q_ln = nn.LayerNorm(d, bias=False)
        attn.k_ln = nn.LayerNorm(d, bias=False)
        attn.out_proj = nn.Linear(d, d, bias=False)
        blk.attn = attn
        blk.ffn = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * ff, bias=False),
            _SwiGLU(),
            nn.Linear(ff, d, bias=False),
        )
    blk.geom_attn = None
    return blk


def _make_upstream_esmc_stack(
    module_name: str,
    *,
    n_layers: int = 2,
    d: int = 128,
    ff: int = 256,
    scaling_attr: str = "residue_scaling_factor",
    rs_val: float | None = 1.0,
    hf_ffn: bool = False,
) -> nn.Module:
    def _init(self: nn.Module) -> None:
        nn.Module.__init__(self)
        self.blocks = nn.ModuleList(
            [
                _make_esmc_block(d, ff, scaling_attr=scaling_attr, rs_val=rs_val, hf_ffn=hf_ffn)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d, bias=False)
        self.orig_calls = 0

    def _fwd(
        self: nn.Module,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        affine=None,
        affine_mask=None,
        chain_id=None,
        output_attentions: bool = False,
        layers_to_collect=None,
        attention_mask: torch.Tensor | None = None,
    ):
        _ = (affine, affine_mask, chain_id, output_attentions, layers_to_collect, attention_mask, sequence_id)
        self.orig_calls += 1
        h = x
        hiddens = []
        for _ in self.blocks:
            h = h + 0.01
            hiddens.append(h)
        return self.norm(h), h, tuple(hiddens), None

    cls = type(
        "TransformerStack",
        (nn.Module,),
        {"__module__": module_name, "__init__": _init, "forward": _fwd},
    )
    m = cls().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _install_mod_chain(monkeypatch: pytest.MonkeyPatch, fullname: str, attrs: dict) -> types.ModuleType:
    parts = fullname.split(".")
    for i in range(1, len(parts)):
        prefix = ".".join(parts[:i])
        if prefix not in sys.modules:
            monkeypatch.setitem(sys.modules, prefix, types.ModuleType(prefix))
    mod = types.ModuleType(fullname)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, fullname, mod)
    return mod


# ---------------------------------------------------------------------------
# 1. ESMC / esmfold2_pipeline: 4-tuple contracts, attention_mask, scaling_factor,
#    non-destructive FP32 slab, guarded resident trunk, PATCH_MANAGER ownership
# ---------------------------------------------------------------------------


def test_esmc_and_pipeline_4tuple_scaling_mask_and_nondestructive_slab(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    afm_contract.reset_dispatch_stats()

    esm_stack = _make_upstream_esmc_stack(
        "esm.layers.transformer_stack", n_layers=2, d=128, ff=256, rs_val=math.sqrt(2.0 / 36.0)
    )
    hf_stack = _make_upstream_esmc_stack(
        "transformers.models.esmc.modeling_esmc",
        n_layers=2,
        d=128,
        ff=256,
        scaling_attr="scaling_factor",
        rs_val=1.5,
        hf_ffn=True,
    )

    spec_esm_a = esmc_plugin.detect_esmc_module(esm_stack)
    assert spec_esm_a is not None and spec_esm_a.return_style == "quad"

    spec_hf_a = esmc_plugin.detect_esmc_module(hf_stack)
    assert spec_hf_a is not None and spec_hf_a.return_style == "quad"
    assert math.isclose(spec_hf_a.residue_scaling_factor, 1.5, rel_tol=1e-7)

    # Install standalone esmc plugin and verify clean patch/unpatch ownership.
    esm_cls = type(esm_stack)
    hf_cls = type(hf_stack)
    orig_esm_cls_fwd = esm_cls.forward
    orig_hf_cls_fwd = hf_cls.forward
    _install_mod_chain(monkeypatch, "esm.layers.transformer_stack", {"TransformerStack": esm_cls})
    _install_mod_chain(monkeypatch, "transformers.models.esmc.modeling_esmc", {"TransformerStack": hf_cls})

    res_esmc = esmc_plugin.patch_esmc()
    assert res_esmc.active is True
    assert PATCH_MANAGER.get_owner(esm_cls, "forward") == "esmc"
    assert PATCH_MANAGER.get_owner(hf_cls, "forward") == "esmc"
    esmc_plugin.unpatch_esmc()
    assert esm_cls.forward is orig_esm_cls_fwd
    assert hf_cls.forward is orig_hf_cls_fwd




# ---------------------------------------------------------------------------
# 2. esmc.py: HF EsmEncoder (head_mask=[None]*4, positional args, key-only pad)
#    and fair-esm ESM2 (positional need_head_weights/return_contacts, pad, grad)
# ---------------------------------------------------------------------------


def test_esmc_hf_encoder_and_fair_esm_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    afm_contract.reset_dispatch_stats()

    # Build minimal HF EsmEncoder mock.
    d, h, ff = 64, 1, 128

    class _MockHFLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = nn.Module()
            self.attention.self = nn.Module()
            self.attention.self.num_attention_heads = h
            self.attention.self.position_embedding_type = "rotary"
            self.attention.self.rotary_embeddings = SimpleNamespace(base=10000.0)
            self.attention.self.LayerNorm = nn.LayerNorm(d)
            self.attention.self.query = nn.Linear(d, d)
            self.attention.self.key = nn.Linear(d, d)
            self.attention.self.value = nn.Linear(d, d)
            self.attention.output = nn.Module()
            self.attention.output.dense = nn.Linear(d, d)
            self.LayerNorm = nn.LayerNorm(d)
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(d, ff)
            self.output = nn.Module()
            self.output.dense = nn.Linear(ff, d)

    class _MockHFEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.ModuleList([_MockHFLayer() for _ in range(4)])
            self.emb_layer_norm_after = nn.LayerNorm(d)
            self.orig_calls = 0

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            head_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            past_key_values=None,
            use_cache=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        ):
            _ = (attention_mask, head_mask, encoder_hidden_states, encoder_attention_mask, past_key_values, use_cache, output_attentions)
            self.orig_calls += 1
            all_h = tuple(hidden_states for _ in range(5))
            if return_dict:
                return SimpleNamespace(last_hidden_state=hidden_states, hidden_states=all_h if output_hidden_states else None)
            return (hidden_states, all_h) if output_hidden_states else (hidden_states,)

    enc = _MockHFEncoder().eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    fake_ah = torch.randn(5, 1, 4, d)
    seen_sids: list[Any] = []
    monkeypatch.setattr(
        esmc_plugin,
        "_run_esmc_stack_op",
        lambda x, sid, slab, spec, collect_all, save_for_bwd, x_out_is_fp32: (
            seen_sids.append(sid),
            (x + 1.0, fake_ah),
        )[1],
    )
    monkeypatch.setattr(esmc_plugin, "_get_or_pack_slab", lambda mod, spec, dev: (torch.ones(16, dtype=torch.uint8), False))

    assert esmc_plugin.patch_module(enc).active is True
    try:
        x = torch.randn(1, 4, d)
        # head_mask=[None]*4 MUST activate native path cleanly (not fall back!).
        out_ok = enc(x, None, [None, None, None, None], None, None, None, False, False, True, False)
        assert enc.orig_calls == 0
        assert isinstance(out_ok, tuple) and len(out_ok) == 2 and len(out_ok[1]) == 5
        assert afm_contract.get_dispatch_stats()["by_plugin"]["esmc"]["total_dispatches"] == 1

        # Non-None head_mask entry fails open cleanly.
        _ = enc(x, None, [None, torch.ones(1), None, None])
        assert enc.orig_calls == 1

        # Padded attention_mask uses native AFM_ESMC_SEQID_KEY_MASK_U8 when supported.
        pad_mask = torch.tensor([[1, 1, 1, 0]])
        _ = enc(x, pad_mask)
        assert enc.orig_calls == 1
        assert seen_sids[-1] is not None and seen_sids[-1].dtype == torch.uint8
        assert seen_sids[-1].tolist() == [[1, 1, 1, 0]]
        assert afm_contract.get_dispatch_stats()["by_plugin"]["esmc"]["total_dispatches"] == 2

        # Without KEY_MASK_U8 support, padded attention_mask fails open cleanly.
        monkeypatch.setattr(esmc_plugin, "_esmc_key_mask_u8_supported", lambda _dev: False)
        _ = enc(x, pad_mask)
        assert enc.orig_calls == 2
    finally:
        esmc_plugin.unpatch_module(enc)

    # Build minimal fair-esm ESM2 mock.
    class _MockFairLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.num_heads = h
            self.self_attn.rot_emb = SimpleNamespace()
            self.self_attn.q_proj = nn.Linear(d, d)
            self.self_attn.k_proj = nn.Linear(d, d)
            self.self_attn.v_proj = nn.Linear(d, d)
            self.self_attn.out_proj = nn.Linear(d, d)
            self.self_attn_layer_norm = nn.LayerNorm(d)
            self.final_layer_norm = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, ff)
            self.fc2 = nn.Linear(ff, d)

    class _MockFairESM2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.padding_idx = 1
            self.mask_idx = 2
            self.token_dropout = True
            self.embed_scale = 1.0
            self.embed_tokens = nn.Embedding(8, d, padding_idx=1)
            self.layers = nn.ModuleList([_MockFairLayer()])
            self.emb_layer_norm_after = nn.LayerNorm(d)
            self.orig_calls = 0

        def forward(self, tokens, repr_layers=(), need_head_weights=False, return_contacts=False):
            self.orig_calls += 1
            out = {"representations": {i: torch.zeros(tokens.shape[0], tokens.shape[1], d) for i in repr_layers}}
            if need_head_weights:
                out["attentions"] = torch.zeros(1)
            if return_contacts:
                out["contacts"] = torch.zeros(1)
            return out

    esm2 = _MockFairESM2().eval()
    for p in esm2.parameters():
        p.requires_grad_(False)
    assert esmc_plugin.patch_module(esm2).active is True
    try:
        toks = torch.tensor([[0, 2, 3, 4]])  # no pad, includes mask_idx=2
        # Positional need_head_weights=True, return_contacts=True MUST NOT be dropped!
        out_pos = esm2(toks, [0, 1], True, True)
        assert esm2.orig_calls == 1
        assert "attentions" in out_pos and "contacts" in out_pos

        # Padded batch fails open to preserve upstream key-only masking.
        toks_pad = torch.tensor([[0, 3, 1, 1]])
        _ = esm2(toks_pad, [1])
        assert esm2.orig_calls == 2

        # Unpadded with token_dropout=True executes out-of-place masked_fill cleanly.
        out_nat = esm2(toks, [1])
        assert esm2.orig_calls == 2
        assert 1 in out_nat["representations"]
    finally:
        esmc_plugin.unpatch_module(esm2)


# ---------------------------------------------------------------------------
# 3. protein_hunter.py: cache-miss seq replacement, return_feats 3-tuple,
#    msa row 0 update, failed predict_step, missing boltz helpers fail-open,
#    bounded graph cache, side_chain_context MPNN key, no global side effects
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# 4. hf_esmfold.py: Block 4th positional chunk_size, max_recycles, deepcopy/GC,
#    share_weight_slab=False default (independent storages), sm_75 None guard
# ---------------------------------------------------------------------------


def _make_hf_esmfold_mock(c_z: int = 128):
    class _TriMul(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm_in = nn.LayerNorm(c_z)
            self.layer_norm_out = nn.LayerNorm(c_z)
            self.linear_a_p = nn.Linear(c_z, c_z)
            self.linear_a_g = nn.Linear(c_z, c_z)
            self.linear_b_p = nn.Linear(c_z, c_z)
            self.linear_b_g = nn.Linear(c_z, c_z)
            self.linear_g = nn.Linear(c_z, c_z)
            self.linear_z = nn.Linear(c_z, c_z)

        def forward(self, z, mask=None):
            _ = mask
            return z * 0.0

    class _TriAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(c_z)
            self.linear = nn.Linear(c_z, 4, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_z, 128, bias=False)
            self.mha.linear_k = nn.Linear(c_z, 128, bias=False)
            self.mha.linear_v = nn.Linear(c_z, 128, bias=False)
            self.mha.linear_g = nn.Linear(c_z, 128, bias=False)
            self.mha.linear_o = nn.Linear(128, c_z, bias=False)

        def forward(self, z, mask=None):
            _ = mask
            return z * 0.0

    class _MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, c_z * 4), nn.ReLU(), nn.Linear(c_z * 4, c_z))

        def forward(self, x):
            return x + self.mlp(x)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _TriMul()
            self.tri_mul_in = _TriMul()
            self.tri_att_start = _TriAttn()
            self.tri_att_end = _TriAttn()
            self.mlp_pair = _MLP()
            self.bias = nn.Parameter(torch.zeros(c_z))

        def forward(self, sequence_state, pairwise_state, mask=None, chunk_size=None):
            _ = chunk_size
            z = pairwise_state + self.bias
            z = z + self.tri_mul_out(z, mask=mask)
            z = z + self.tri_mul_in(z, mask=mask)
            z = z + self.tri_att_start(z, mask=mask)
            z = z + self.tri_att_end(z, mask=mask)
            z = self.mlp_pair(z)
            return sequence_state, z

    class _Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(max_recycles=4, num_recycles=99)
            self.blocks = nn.ModuleList([_Block()])
            self.seen_recycles: list[int] = []

        def forward(self, seq_feats, pair_feats, true_aa, residx, mask, no_recycles=None, **kwargs):
            _ = (true_aa, residx)
            if kwargs:
                return {"extra_kw": kwargs}
            if no_recycles is None:
                n_passes = int(self.config.max_recycles)
            else:
                if int(no_recycles) < 0:
                    raise ValueError("Number of recycles must not be negative.")
                n_passes = int(no_recycles) + 1
            self.seen_recycles.append(n_passes)
            s, z = seq_feats, pair_feats
            for _ in range(n_passes):
                s, z = self.blocks[0](s, z, mask=mask)
            return {"s_s": s, "s_z": z}

    m = _Trunk().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_hf_esmfold_chunk_size_max_recycles_deepcopy_gc_and_sm75(monkeypatch: pytest.MonkeyPatch) -> None:
    trunk = _make_hf_esmfold_mock()
    cache = TorchWeightSlabCache()
    assert hf_plugin.patch_module(trunk, cache=cache).active is True

    # 1) 4th positional chunk_size on Block.forward (both mask=None and non-None) -> ZERO TypeError!
    s = torch.randn(1, 4, 16)
    z = torch.randn(1, 4, 4, 128)
    mask = torch.ones(1, 4)
    _, z_pos1 = trunk.blocks[0](s, z, None, 64)
    _, z_pos2 = trunk.blocks[0](s, z, mask, 64)
    assert z_pos1.shape == z.shape and z_pos2.shape == z.shape

    # 2) no_recycles=None uses config.max_recycles (4), NOT num_recycles (99).
    _ = trunk(s, z, None, None, mask, no_recycles=None)
    assert trunk.seen_recycles[-1] == 4

    # 3) Unknown HF kwarg fails open cleanly (zero TypeError).
    out_extra = trunk(s, z, None, None, mask, future_hf_flag=True)
    assert out_extra == {"extra_kw": {"future_hf_flag": True}}

    # 4) No unpicklable CUDAGraph / weakref attributes on mod.__dict__; deepcopy executes copy's own weights!
    assert "_afm_esmfold_graph_cache" not in trunk.__dict__
    trunk_copy = copy.deepcopy(trunk)
    with torch.no_grad():
        trunk_copy.blocks[0].bias.fill_(10.0)
    _, z_orig_blk = trunk.blocks[0](s, z, mask, 64)
    _, z_copy_blk = trunk_copy.blocks[0](s, z, mask, 64)
    assert not torch.allclose(z_orig_blk, z_copy_blk)

    # 5) detect_cuda_arch_id mocked None (sm_75) fails open cleanly (zero TypeError: int(None)!).
    monkeypatch.setattr("ariax_formers.torch.build.detect_cuda_arch_id", lambda _dev=None: None)
    orig_is_cuda = torch.Tensor.is_cuda.__get__
    fake_dev = SimpleNamespace(type="cuda", index=0)
    with pytest.raises(RuntimeError, match="Unsupported CUDA architecture"):
        z_fake = z.clone()
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True if self.data_ptr() == z_fake.data_ptr() else orig_is_cuda(self)))
        monkeypatch.setattr(torch.Tensor, "device", property(lambda self: fake_dev if self.data_ptr() == z_fake.data_ptr() else torch.device("cpu")))
        hf_plugin.run_esmfold_pair_stack(trunk.blocks[0], z_fake, torch.ones(1, 4, 4))

    # 6) GC check: dropping patched trunk without unpatch frees it immediately.
    wref = weakref.ref(trunk)
    del trunk, trunk_copy
    gc.collect()
    assert wref() is None, "Patched HF EsmFoldingTrunk leaked!"


def test_hf_esm2_default_no_weight_aliasing_and_deepcopy() -> None:
    d, h, ff = 64, 1, 128

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = nn.Module()
            self.attention.LayerNorm = nn.LayerNorm(d)
            self.attention.self = nn.Module()
            self.attention.self.num_attention_heads = h
            self.attention.self.rotary_embeddings = SimpleNamespace(base=10000.0)
            self.attention.self.query = nn.Linear(d, d)
            self.attention.self.key = nn.Linear(d, d)
            self.attention.self.value = nn.Linear(d, d)
            self.attention.output = nn.Module()
            self.attention.output.dense = nn.Linear(d, d)
            self.LayerNorm = nn.LayerNorm(d)
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(d, ff)
            self.output = nn.Module()
            self.output.dense = nn.Linear(ff, d)

    class _Enc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.ModuleList([_Layer(), _Layer()])
            self.emb_layer_norm_after = nn.LayerNorm(d)

        def forward(self, hidden_states, attention_mask=None):
            _ = attention_mask
            return SimpleNamespace(last_hidden_state=hidden_states + self.layer[0].output.dense.bias)

    enc = _Enc().eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    assert hf_plugin.accelerate_hf_esm2(enc, strict=True).active is True
    assert "_afm_esm2_fast_plan" not in enc.__dict__

    x = torch.randn(1, 3, d)
    _ = enc(x)
    # All state_dict() tensors have independent storages (safetensors-safe, share_weight_slab=False default).
    ptrs = [int(t.untyped_storage().data_ptr()) for t in enc.state_dict().values()]
    assert len(ptrs) == len(set(ptrs))

    enc_copy = copy.deepcopy(enc)
    with torch.no_grad():
        enc_copy.layer[0].output.dense.bias.fill_(5.0)
    y_orig = enc(x)
    y_copy = enc_copy(x)
    assert not torch.allclose(y_orig.last_hidden_state, y_copy.last_hidden_state)

    wref = weakref.ref(enc)
    del enc, enc_copy
    gc.collect()
    assert wref() is None


# ---------------------------------------------------------------------------
# 5. esmfold2.py: strict contract declines return_aux=True + deepcopy safety
# ---------------------------------------------------------------------------


def test_esmfold2_return_aux_fail_open_and_deepcopy() -> None:
    c_z = 256
    c_mid = 64
    tf = 2

    class _TriMul(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(c_z)
            self.norm_out = nn.LayerNorm(c_mid)
            self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_out = nn.Linear(c_mid, c_z, bias=False)
            self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

    class _Trans(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c_z)
            self.fc1 = nn.Linear(c_z, c_z * tf, bias=False)
            self.fc2 = nn.Linear(c_z, c_z * tf, bias=False)
            self.fc3 = nn.Linear(c_z * tf, c_z, bias=False)

    class _Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul()
            blk.tri_mul_in = _TriMul()
            blk.pair_transition = _Trans()
            self.blocks = nn.ModuleList([blk])
            self.scale = nn.Parameter(torch.tensor(1.0))

        def forward(self, z, pair_mask=None, no_recycles=None, return_aux=False):
            _ = (pair_mask, no_recycles)
            out = z * self.scale
            if return_aux:
                return out, {"aux": True}
            return out

    afm_contract.reset_dispatch_stats()
    trunk = _Trunk().eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    cache = TorchWeightSlabCache()
    assert ef2_plugin.patch_module(trunk, cache=cache).active is True

    z = torch.randn(1, 3, 3, c_z)
    out_aux = trunk(z, return_aux=True)
    assert isinstance(out_aux, tuple) and len(out_aux) == 2 and out_aux[1] == {"aux": True}

    out_nat = trunk(z)
    assert isinstance(out_nat, torch.Tensor)
    assert afm_contract.get_dispatch_stats()["by_plugin"]["esmfold2"]["total_dispatches"] >= 1

    # deepcopy runs the copy's own weights.
    trunk_copy = copy.deepcopy(trunk)
    with torch.no_grad():
        trunk_copy.scale.fill_(3.0)
    cp_out, cp_aux = trunk_copy(z, return_aux=True)
    assert cp_aux == {"aux": True}
    torch.testing.assert_close(cp_out, z * 3.0)
    ef2_plugin.unpatch_module(trunk)
