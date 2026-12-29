# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU regression tests for Lane V1 / V2 live-Blackwell polish fixes."""
from __future__ import annotations

import functools
import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn

from ariax_formers.core.contract import bind_strict_reason
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    patch_instance_method,
    unpatch_instance_method,
)


def test_v2_bug1_esmfold2_cls_forward_yields_to_torch_convert_owner() -> None:
    """ESMFold2Plugin class wrapper must yield when torch.convert already owns inst.forward."""
    from ariax_formers.plugins import esmfold2 as ef2

    calls: list[str] = []

    class FakeTrunk(nn.Module):
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            calls.append("orig")
            return z + 1.0

    mod = FakeTrunk()

    # Simulate class-level lazy wrapper installed by ESMFold2Plugin (`ariax-accel`).
    def _make_cls_wrapper(orig_fn):
        @functools.wraps(orig_fn)
        def _cls_forward(inst, *args, **kwargs):
            target = ef2._unwrap_esmfold2_target(inst)
            if (
                ef2.detect_esmfold2_module(inst) is not None
                and target not in ef2._ORIGINAL_INST_FORWARDS
                and not ef2.is_instance_method_patched(target, "forward")
            ):
                res = ef2.patch_module(inst)
                if res.active:
                    return inst.forward(*args, **kwargs)
            return orig_fn(inst, *args, **kwargs)

        return _cls_forward

    PATCH_MANAGER.patch_attr_with(
        FakeTrunk, "forward", _make_cls_wrapper, owner_plugin="esmfold2", allow_same_owner=True
    )
    try:
        # Simulate torch.convert owning mod.forward and invoking orig_attr during verify=True.
        def _make_convert_wrapper(orig_attr):
            def _wrapped(self, *args, **kwargs):
                calls.append("convert")
                return orig_attr(self, *args, **kwargs)

            return _wrapped

        assert patch_instance_method(mod, "forward", _make_convert_wrapper, owner_plugin="torch.convert")
        try:
            with mock.patch.object(ef2, "detect_esmfold2_module", return_value=object()):
                out = mod(torch.zeros(1))
                # Also verify direct patch_module returns inactive instead of raising PatchOwnershipError.
                res = ef2.patch_module(mod)
                assert not res.active
                assert res.reason == "already_owned_by_other_plugin"
            assert torch.allclose(out, torch.ones(1))
            assert calls == ["convert", "orig"]
        finally:
            unpatch_instance_method(mod, "forward", "torch.convert")
    finally:
        PATCH_MANAGER.unpatch_plugin("esmfold2")




def test_v1_acc1_boltz2_fp32_seq_default_on_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """AFM_BOLTZ2_FP32_SEQ defaults to ON (1) and respects explicit opt-out (0)."""
    from ariax_formers.plugins import boltz2

    monkeypatch.delenv("AFM_BOLTZ2_FP32_SEQ", raising=False)
    assert boltz2._boltz2_fp32_seq_enabled() is True

    monkeypatch.setenv("AFM_BOLTZ2_FP32_SEQ", "0")
    assert boltz2._boltz2_fp32_seq_enabled() is False

    monkeypatch.setenv("AFM_BOLTZ2_FP32_SEQ", "1")
    assert boltz2._boltz2_fp32_seq_enabled() is True


def test_v1_perf2_boltz2_subsample_msa_single_seq_allowed_multi_seq_declined() -> None:
    """subsample_msa=True is an exact no-op for n_msa==1, and still fails open for n_msa>1."""
    from ariax_formers.plugins import boltz2

    class DummyMsaMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.subsample_msa = True
            self.num_subsampled_msa = 1024
            self.msa_proj = nn.Linear(33, 64, bias=False)
            self.s_proj = nn.Linear(384, 64, bias=False)

    mod = DummyMsaMod().eval()
    z = torch.zeros((1, 8, 8, 128), dtype=torch.bfloat16)
    emb = torch.zeros((1, 8, 384), dtype=torch.bfloat16)

    # Single-sequence MSA (n_msa == 1): exact no-op -> accepted.
    feats_1 = {
        "msa": torch.zeros((1, 1, 8), dtype=torch.long),
        "msa_mask": torch.ones((1, 1, 8), dtype=torch.float32),
    }
    prep_1 = boltz2._prepare_dict_msa_inputs(
        mod, feats_1, z, emb, msa_proj_names=("msa_proj",), s_proj_names=("s_proj",)
    )
    assert prep_1 is not None
    assert tuple(prep_1[0].shape) == (1, 1, 8, 64)

    # Multi-sequence MSA (n_msa == 4 > 1): randperm would reorder rows -> fail open (None).
    feats_4 = {
        "msa": torch.zeros((1, 4, 8), dtype=torch.long),
        "msa_mask": torch.ones((1, 4, 8), dtype=torch.float32),
    }
    prep_4 = boltz2._prepare_dict_msa_inputs(
        mod, feats_4, z, emb, msa_proj_names=("msa_proj",), s_proj_names=("s_proj",)
    )
    assert prep_4 is None


def test_v1_bug2_esmc_esm2_hf_contract_accepts_transformers5_kwargs() -> None:
    """transformers 5.27.1 @merge_with_config_defaults injects is_causal=False into EsmEncoder.forward."""
    from ariax_formers.plugins.esmc import _ESM2_HF_CONTRACT

    class FakeEsmEncoder:
        def forward(
            self,
            hidden_states,
            attention_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            position_embeddings=None,
            **kwargs,
        ):
            pass

    enc = FakeEsmEncoder()
    b_ok, r_ok = bind_strict_reason(
        FakeEsmEncoder.forward,
        enc,
        ("x",),
        {
            "attention_mask": None,
            "encoder_hidden_states": None,
            "encoder_attention_mask": None,
            "position_embeddings": None,
            "is_causal": False,
            "cache_position": None,
            "num_items_in_batch": None,
            "output_router_logits": False,
            "tie_last_hidden_states": True,
        },
        contract=_ESM2_HF_CONTRACT,
    )
    assert b_ok is not None, r_ok

    # Causal attention must still be rejected cleanly.
    b_bad, r_bad = bind_strict_reason(
        FakeEsmEncoder.forward,
        enc,
        ("x",),
        {"is_causal": True},
        contract=_ESM2_HF_CONTRACT,
    )
    assert b_bad is None
    assert r_bad == "disallowed_noop_kwarg:is_causal"


def test_v2_bug2_convert_msa_cz_guard_present() -> None:
    """convert.py cleanly declines CUDA msa_module with C_z > 512 (W12 C_z=512 MSA PWA)."""
    import importlib
    import inspect

    conv = importlib.import_module("ariax_formers.torch.convert")
    src = inspect.getsource(conv)
    assert "msa_unsupported_c_z" in src
    assert "state.desc.arch.C_z > 512" in src
