# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 12 Astra Audit Cherry-Pick CPU verification suite (13 P0/P1 fixes + EF2 add-on)."""
from __future__ import annotations

import importlib
from pathlib import Path
import re
import types
from typing import Any

import pytest
import torch
import torch.nn as nn

from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.plugins import mpnn as mpnn_plugin
from ariax_formers.torch import diffusion_graph as dg_mod
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, OpFlag

convert_mod = importlib.import_module("ariax_formers.torch.convert")


REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_ROOT = REPO_ROOT / "csrc"
COMMON_DIR = CSRC_ROOT / "core" / "kernels" / "common"
ENGINE_DIR = CSRC_ROOT / "core" / "engine"
TORCH_EXT_DIR = CSRC_ROOT / "torch_ext"


def test_astra_mpnn_cuda_guards_layernorm_nan_and_csr():
    src = (COMMON_DIR / "mpnn_sample_tu.cu").read_text(encoding="utf-8")

    # P0 #3: unconditional __syncthreads() between mean read and variance write to s_red.
    m_ln = re.search(
        r"void mpnn_layernorm128_block\(.*?^\}", src, re.S | re.M
    )
    assert m_ln is not None
    ln_body = m_ln.group(0)
    assert "mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f);" in ln_body
    idx_mean = ln_body.index("mean = (s_red[0]")
    idx_var_w = ln_body.index("if (lane == 0) s_red[warp] = sq;")
    assert "__syncthreads();" in ln_body[idx_mean:idx_var_w]

    # P0 #4: nonfinite distance filtering & exhausted-selection sentinel guard.
    assert "const bool dist_ok = isfinite(dist);" in src
    assert "const bool dj_ok = isfinite(dj) && dj >= 0.0f;" in src
    assert "if (gbest == 0xFFFFFFFFFFFFFFFFULL || bj >= L)" in src

    # P0 #5: capture-safe device-side CSR/decoder bounds guards (no host sync).
    assert "if (p_end <= p_start) {" in src
    assert "if (raw_t < 0 || static_cast<uint32_t>(raw_t) >= p.L) continue;" in src
    assert "const uint32_t j = (raw_j >= 0 && static_cast<uint32_t>(raw_j) < p.L)" in src
    assert "cudaMemcpy(" not in src[src.index("mpnn_dec_init_rank_kernel"):src.index("mpnn_dec_persistent_kernel")]


def test_astra_masked_azp2_e4m3_rejected_or_forced_bf16():
    eng = (ENGINE_DIR / "pairformer_engine.cpp").read_text(encoding="utf-8")
    assert "if (args->out_is_e4m3 != 0u && has_mask)" in eng
    assert "return AFM_PF_ERR_UNSUPPORTED;" in eng

    bridge = (TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert bridge.count("const bool eff_use_e4m3 = use_e4m3 && !has_mask;") == 2
    assert "args.out_is_e4m3 = eff_use_e4m3 ? 1u : 0u;" in bridge


def test_astra_bridge_rope_edm_and_cublaslt_mutex():
    bridge = (TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    # P1 #2: full-width interleaved RoPE slices every 2nd entry to match D/2 kernel stride.
    assert "rope_cos.slice(/*dim=*/-1, /*start=*/0, /*end=*/d_s, /*step=*/2).contiguous()" in bridge
    assert "rope_sin.slice(/*dim=*/-1, /*start=*/0, /*end=*/d_s, /*step=*/2).contiguous()" in bridge
    # P0 #6: strict mod_6way shape validation rejecting raw [B, N, C] conditioning.
    assert "const int64_t mod_last = 6 * c_atom;" in bridge
    assert "mod_6way must be precomputed with last dim 6*C_atom" in bridge
    # P1 #9: absent noise sets noise_scale to 0.0f.
    assert "pre_v2.base.noise_scale = noise_ptr ? static_cast<float>(noise_scale) : 0.0f;" in bridge

    # P1 #10: mutex acquired before unlocked reads of handles[dev] / dev_cc_major[dev].
    sw_src = (COMMON_DIR / "pair_swiglu_tu.cu").read_text(encoding="utf-8")
    m_ready = re.search(r"bool ensure_dev_ready\(.*?^\s{2}\}", sw_src, re.S | re.M)
    assert m_ready is not None
    body = m_ready.group(0)
    assert body.index("std::lock_guard<std::mutex> lk(mu);") < body.index("if (handles[dev] != nullptr && dev_cc_major[dev] != 0)")


def test_astra_ops_rope_slice_and_pairformer_extra_bias_bwd(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, Any] = {}

    class _FakeExt:
        def afm_torch_atom_swa_transformer_fwd(self, *args: Any):
            captured["rc_shape"] = tuple(args[2].shape)
            captured["rs_shape"] = tuple(args[3].shape)
            captured["rc_vals"] = args[2].clone()
            return torch.zeros_like(args[0])

        def afm_torch_pairformer_fwd(self, *args: Any):
            raise AssertionError("should not reach CUDA fwd when save_for_bwd=True with extra bias")

        def afm_torch_pairformer_bwd(self, *args: Any):
            raise AssertionError("should not reach CUDA bwd when extra bias saved")

    fake_ext = _FakeExt()
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: fake_ext)

    a = torch.zeros((1, 4, 16), dtype=torch.bfloat16)
    mod6 = torch.zeros((1, 4, 96), dtype=torch.bfloat16)
    rc = torch.arange(1 * 4 * 8, dtype=torch.float32).reshape(1, 4, 8)
    rs = -rc
    am = torch.ones((1, 4), dtype=torch.uint8)
    slab = torch.zeros((64,), dtype=torch.uint8)
    ws = torch.zeros((64,), dtype=torch.uint8)
    torch_ops.atom_swa_transformer_fwd(
        a, mod6, rc, rs, am, slab, ws,
        op_flags=0, n_blocks=1, h_s=2, d_s=8, rope_interleaved=True,
    )
    assert captured["rc_shape"] == (1, 4, 4)
    assert captured["rs_shape"] == (1, 4, 4)
    assert torch.equal(captured["rc_vals"], rc[..., ::2])

    s = torch.zeros((4, 16), dtype=torch.bfloat16)
    z = torch.zeros((4, 4, 16), dtype=torch.bfloat16)
    sm = torch.ones((4,), dtype=torch.uint8)
    pm = torch.ones((4, 4), dtype=torch.uint8)
    eb = torch.ones((4, 4), dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="extra_single_attn_bias"):
        torch_ops.pairformer_fwd(
            s, z, sm, pm, slab, ws,
            int(ModelKind.BOLTZ2), int(OpFlag.SINGLE_APB), 1, 8, 2, 8, 2, 8, 16, 16,
            1e-5, -1e6, False, True, 0, eb,
        )

    class _DummyCtx:
        needs_input_grad = (True, True)
        saved_tensors = (s, z, sm, pm, slab, ws, torch.zeros((16,), dtype=torch.uint8), eb)
        meta = (int(ModelKind.BOLTZ2), int(OpFlag.SINGLE_APB), 1, 8, 2, 8, 2, 8, 16, 16, 1e-5, -1e6, False, 0)

    with pytest.raises(NotImplementedError, match="extra_single_attn_bias"):
        torch_ops._pf_backward(_DummyCtx(), torch.ones_like(s), torch.ones_like(z), None)


def test_astra_convert_swa_raw_cond_declined_and_pf_extra_bias_bwd_declined():
    from test_w11_torch_diffusion_cpu import _MockSWAAtomTransformer

    swa = _MockSWAAtomTransformer(c_atom=32, heads=2, depth=2, half_window=64).eval()
    for p in swa.parameters():
        p.requires_grad_(False)
    rep = convert_mod.convert(swa, mode="auto", verify=False)
    assert rep.total_converted >= 1
    a = torch.randn(1, 4, 32)
    raw_cond = torch.randn(1, 4, 32)
    out = swa(a, raw_cond, torch.zeros(1, 4, 8), torch.zeros(1, 4, 8))
    assert torch.allclose(out, a)
    stats = rep.stats()["modules"]
    assert any(v.get("fallback_hits", 0) >= 1 for v in stats.values())

    # Convert Pairformer extra_attn_bias + requires_grad check exists directly before native bwd path.
    conv_src = (REPO_ROOT / "python" / "ariax_formers" / "torch" / "convert.py").read_text(encoding="utf-8")
    assert 'if eb_opt is not None:\n                        return _fallback("extra_attn_bias_bwd_unsupported")' in conv_src


def test_astra_convert_raw_atom_pair_bias_projection_matches_ref():
    from test_w11_torch_diffusion_cpu import _MockAtomTransformer

    torch.manual_seed(0)
    mod = _MockAtomTransformer(c_atom=32, c_cond=32, c_ap=8, heads=2, depth=2, kv_mode="chained").eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    a = torch.randn(1, 40, 32) * 0.2
    s = torch.randn(1, 40, 32) * 0.2
    pb = torch.randn(1, 2, 32, 128, 8) * 0.2
    ref = mod(a, s, pb)

    rep = convert_mod.convert(mod, mode="auto", verify=False)
    assert rep.total_converted >= 1
    got = mod(a, s, pb)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
    assert all(v.get("fallback_hits", 0) == 0 for v in rep.stats()["modules"].values())

    # Incompatible batch dim B=2 on raw atom pair bias fails open cleanly (no crash in atom_transformer_fwd).
    bad_pb = torch.randn(2, 2, 32, 128, 8)
    state = types.SimpleNamespace(extractor=lambda m: {})
    assert convert_mod._project_raw_atom_pair_bias(mod, state, bad_pb, rep.converted[0].arch) is None


def test_astra_diffusion_graph_stream_key_and_event_after_clone(monkeypatch: pytest.MonkeyPatch):
    events_log: list[str] = []
    cur_stream_holder = {"id": 11}

    class _FakeStream:
        def __init__(self, sid: int) -> None:
            self.cuda_stream = sid

        def wait_event(self, ev: Any) -> None:
            events_log.append(f"wait:{ev.name}:{self.cuda_stream}")

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            events_log.append(f"record:{self.name}:{stream.cuda_stream}")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: _FakeStream(cur_stream_holder["id"]))

    orig_clone = dg_mod._clone_tree

    def _logged_clone(x: Any):
        events_log.append("clone")
        return orig_clone(x)

    monkeypatch.setattr(dg_mod, "_clone_tree", _logged_clone)

    captures = 0

    def _fake_backend(step_fn, dyn_bufs, static_kw, _warmup):
        nonlocal captures
        captures += 1
        out_buf = step_fn(*dyn_bufs, **static_kw)

        class _G:
            def replay(self_g):
                events_log.append("replay")
                out_buf.copy_(dyn_bufs[0] + 1.0)

        return _G(), out_buf

    runner = dg_mod.DiffusionGraphRunner(capture_backend=_fake_backend)

    def _step(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    with torch.no_grad():
        k1, _, _ = runner._build_key_and_static_state((torch.ones(2),))
        # Verify event ordering on replay path (wait -> replay -> clone -> record).
        out1 = runner.run_step(_step, (torch.ones(2),), clone_output=True)
        assert torch.allclose(out1, torch.full((2,), 2.0))
        entry = next(iter(runner._graphs.values()))
        entry["is_cuda"] = True
        entry["device"] = torch.device("cpu")
        entry["completion"] = _FakeEvent("e1")
        events_log.clear()
        out2 = runner.run_step(_step, (torch.full((2,), 5.0),), clone_output=True)
        assert torch.allclose(out2, torch.full((2,), 6.0))
        assert events_log == ["wait:e1:11", "replay", "clone", "record:e1:11"]
        assert 0 in k1
        # Verify stream_id changes key when tensor.is_cuda is True (without assuming tuple index).
        t_cuda = torch.ones(2)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        cur_stream_holder["id"] = 101
        ka, _, _ = runner._build_key_and_static_state((t_cuda,))
        cur_stream_holder["id"] = 202
        kb, _, _ = runner._build_key_and_static_state((t_cuda,))
        assert ka[-2] == 101 and kb[-2] == 202 and ka != kb




def test_astra_mpnn_shared_graph_and_flat_tied_beta():
    # Flat [L] tied_beta maps residue indices cleanly without iterating scalar weights.
    g_off, g_nod, g_wt, flat = mpnn_plugin._build_tied_csr(
        [0, 1, 2, 3],
        [[0, 2], [1, 3]],
        torch.tensor([1.0, 2.0, 3.0, 4.0]),
        4,
        divide_by_group_size=False,
        device=torch.device("cpu"),
    )
    assert g_off.tolist() == [0, 2, 4]
    assert g_nod.tolist() == [0, 2, 1, 3]
    assert g_wt.tolist() == [1.0, 3.0, 2.0, 4.0]
    assert flat.tolist() == [0, 2, 1, 3]

    # Flat Python list works too; nested per-group list preserves existing behavior.
    _, _, g_wt_list, _ = mpnn_plugin._build_tied_csr(
        [0, 1, 2, 3], [[0, 2], [1, 3]], [0.5, 1.5, 2.5, 3.5], 4, device=torch.device("cpu")
    )
    assert g_wt_list.tolist() == [0.5, 2.5, 1.5, 3.5]
    _, _, g_wt_nested, _ = mpnn_plugin._build_tied_csr(
        [0, 1, 2, 3], [[0, 2], [1, 3]], [[0.2, 0.8], [0.4, 0.6]], 4, device=torch.device("cpu")
    )
    assert torch.allclose(g_wt_nested, torch.tensor([0.2, 0.8, 0.4, 0.6]))

    mpnn_src = (REPO_ROOT / "python" / "ariax_formers" / "plugins" / "mpnn.py").read_text(encoding="utf-8")
    assert "torch.equal(residue_idx, residue_idx[:1].expand_as(residue_idx))" in mpnn_src
    assert "torch.equal(chain_encoding_all, chain_encoding_all[:1].expand_as(chain_encoding_all))" in mpnn_src


def test_astra_esmfold2_diff_contract_and_no_inner_graph_runner():
    # Accepted: beta=0.0, num_diffusion_samples=1, inference_cache=None.
    def _dummy_fwd(
        self, a, s_cond, z_bias, mask=None, beta=0.0, num_diffusion_samples=1, inference_cache=None
    ):
        return a

    ok_vals, ok_reason = ef2_plugin.bind_strict_reason(
        _dummy_fwd,
        object(),
        (torch.zeros(1, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 2, 4)),
        {"beta": 0.0, "num_diffusion_samples": 2, "inference_cache": None},
        contract=ef2_plugin._EF2_DIFF_TRANSFORMER_CONTRACT,
    )
    assert ok_vals is not None, f"expected accepted, got {ok_reason}"

    bad_beta, _ = ef2_plugin.bind_strict_reason(
        _dummy_fwd,
        object(),
        (torch.zeros(1, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 2, 4)),
        {"beta": 0.5, "num_diffusion_samples": 1, "inference_cache": None},
        contract=ef2_plugin._EF2_DIFF_TRANSFORMER_CONTRACT,
    )
    assert bad_beta is None

    empty_cache, empty_reason = ef2_plugin.bind_strict_reason(
        _dummy_fwd,
        object(),
        (torch.zeros(1, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 2, 4)),
        {"beta": 0.0, "num_diffusion_samples": 1, "inference_cache": {}},
        contract=ef2_plugin._EF2_DIFF_TRANSFORMER_CONTRACT,
    )
    assert empty_cache is not None, f"expected empty cache accepted, got {empty_reason}"

    bad_cache, _ = ef2_plugin.bind_strict_reason(
        _dummy_fwd,
        object(),
        (torch.zeros(1, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 2, 4)),
        {"beta": 0.0, "num_diffusion_samples": 1, "inference_cache": {"pair_bias_rows": torch.zeros(1)}},
        contract=ef2_plugin._EF2_DIFF_TRANSFORMER_CONTRACT,
    )
    assert bad_cache is None

    # Inner DiffusionGraphRunner.run_step removed from single-op EF2 diff dispatch.
    ef2_src = (REPO_ROOT / "python" / "ariax_formers" / "plugins" / "esmfold2.py").read_text(
        encoding="utf-8"
    )
    assert "_EF2_DIFF_INSTANCES.add(inst)" not in ef2_src
    assert "runner = _get_diff_graph_runner(inst)" not in ef2_src
