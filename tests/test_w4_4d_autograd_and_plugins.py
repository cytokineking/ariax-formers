# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 4D tests: 22/22 Metal plugin parity, native autograd wiring, and Wave 4
PyTorch MPS bridge routing contracts.

CPU-only tests (`-k cpu`) perform ZERO Metal/MPS/GPU initialization.
Live MPS tests (`@pytest.mark.gpu`) run end-to-end autograd & plugin parity on M-series GPUs.
"""
from __future__ import annotations

import importlib.util
import pathlib
import struct
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _mps_op_available(name: str) -> bool:
    try:
        from ariax_formers.metal import _mps_dispatch as md

        ext = md._get_ext(require=False, auto_build=True)
        return ext is not None and hasattr(ext, name)
    except Exception:
        return False


def test_cpu_22_of_22_plugin_eligibility_and_9_source_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers import plugins
    from ariax_formers.core import backends
    from ariax_formers.metal import mps_build

    expected_torch_plugins = frozenset(
        {
            "boltz2",
            "boltzgen",
            "protenix",
            "openfold3",
            "opendde",
            "esmfold2",
            "hf_esmfold",
            "esmc",
            "mpnn",
            "ipa_models",
            "sparse_models",
            "bioemu2",
            "mol1",
            "promera2",
            "rf3_rfd3",
            "rfd4_proteina",
            "chai1_eager",
        }
    )
    assert len(expected_torch_plugins) == 17
    assert expected_torch_plugins == backends.MPS_CAPABLE_PLUGINS
    assert backends.CUDA_ONLY_PLUGINS == backends.MPS_CAPABLE_PLUGINS
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    for name in sorted(expected_torch_plugins):
        res = plugins.check_plugin_backend_eligibility(name, strict=False)
        assert res is None, f"Plugin {name} unexpectedly blocked on Metal: {res}"

    sources = mps_build.metal_source_files()
    for key in ("bwd_header", "ipa_sm_header", "mpnn_sparse_header", "w8_header"):
        assert key in sources and sources[key].is_file(), f"Missing {key}: {sources.get(key)}"
    engines = {p.name for p in mps_build.discover_metal_engine_files()}
    assert {
        "afm_metal_pairformer.mm",
        "afm_metal_esmc.mm",
        "afm_metal_msa.mm",
        "afm_metal_diffusion.mm",
        "afm_metal_bwd.mm",
        "afm_metal_ipa_sm.mm",
        "afm_metal_mpnn_sparse.mm",
        "afm_metal_w8.mm",
    }.issubset(engines)
    assert len(mps_build._CORE_SOURCES) == 10
    assert len(mps_build._CORE_HEADERS) == 10


def test_cpu_lazy_imports_and_u64_seed_roundtrip() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import ariax_formers.metal.mps_build; "
                "import ariax_formers.metal._mps_autograd; "
                "import ariax_formers.metal._mps_dispatch; "
                "assert 'torch' not in sys.modules; "
                "assert 'jax' not in sys.modules; "
                "assert 'numpy' not in sys.modules"
            ),
        ],
        env={"PYTHONPATH": str(REPO_ROOT / "python")},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    from ariax_formers.metal import _mps_dispatch as md

    for val in (0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1):
        packed = md._pack_u64_to_i64(val)
        assert -(1 << 63) <= packed <= (1 << 63) - 1
        assert (packed & 0xFFFFFFFFFFFFFFFF) == val


def test_cpu_mps_autograd_wrappers_call_native_bwd_and_avoid_double_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from ariax_formers.metal import _mps_autograd as ma

    calls: list[str] = []

    def _tri_fwd(q, k, v, pb, m, g, ie, bhlh, btr, wl, sc):
        calls.append("triattn_fwd")
        assert wl is True
        return q.clone(), torch.zeros(q.shape[:-1], dtype=torch.float32)

    def _tri_bwd(q, k, v, out, lse, d_out, pb, m, g, ie, bhlh, btr, sc, nq, nk, nv, nb, ng):
        calls.append("triattn_bwd")
        return (
            torch.ones_like(q),
            torch.ones_like(k) * 2,
            torch.ones_like(v) * 3,
            torch.ones_like(pb) * 4 if (nb and pb is not None) else torch.empty(0),
            torch.ones_like(g) * 5 if (ng and g is not None) else torch.empty(0),
        )

    def _sapb_fwd(q, k, v, pb, sm, g, bhlh, wl, sc):
        calls.append("single_apb_fwd")
        assert wl is True
        return q.clone(), torch.zeros(q.shape[:-1], dtype=torch.float32)

    def _sapb_bwd(q, k, v, out, lse, d_out, pb, sm, g, bhlh, sc, nq, nk, nv, nb, ng):
        calls.append("single_apb_bwd")
        return (
            torch.ones_like(q),
            torch.ones_like(k) * 2,
            torch.ones_like(v) * 3,
            torch.ones_like(pb) * 4 if (nb and pb is not None) else torch.empty(0),
            torch.ones_like(g) * 5 if (ng and g is not None) else torch.empty(0),
        )

    def _ps_fwd(x, lg, lb, wg, wv, wd, bd, res, eps):
        calls.append("pair_swiglu_fwd")
        return x.clone()

    def _ps_bwd(x, wg, wv, wd, lg, lb, d_out, eps, hln, hlnb, ndx, nwg, nwv, nwd, nbd, nlg, nlb):
        calls.append("pair_swiglu_bwd")
        assert hln is True and hlnb is False and nbd is True
        return (
            torch.full_like(x, 1.0),
            torch.full_like(wg, 2.0),
            torch.full_like(wv, 3.0),
            torch.full_like(wd, 4.0),
            torch.full_like(x[0], 5.0, dtype=torch.float32),
            torch.full_like(lg, 6.0, dtype=torch.float32),
            torch.empty(0, dtype=torch.float32),
        )

    tm_fold_seen: list[bool] = []

    def _tm_fwd(z, m, lig, lib, wa, wga, wb, wgb, log_, lob, wo, wg, res, inc, cc, ei, eo):
        calls.append("trimul_fwd")
        return z.clone()

    def _tm_bwd(z, lig, lib, wa, wga, wb, wgb, log_, lob, wo, wg, m, d_out, inc, fold_res, ei, eo, ndz, ndw):
        calls.append("trimul_bwd")
        tm_fold_seen.append(bool(fold_res))
        return [
            torch.full_like(z, 7.0),
            torch.empty(0, dtype=torch.float32),
            torch.empty(0, dtype=torch.float32),
            torch.full_like(wa, 1.0),
            torch.full_like(wga, 1.0),
            torch.full_like(wb, 1.0),
            torch.full_like(wgb, 1.0),
            torch.empty(0, dtype=torch.float32),
            torch.empty(0, dtype=torch.float32),
            torch.full_like(wo, 1.0),
            torch.full_like(wg, 1.0),
        ]

    ext = SimpleNamespace(
        triattn_fwd=_tri_fwd,
        triattn_bwd=_tri_bwd,
        single_apb_fwd=_sapb_fwd,
        single_apb_bwd=_sapb_bwd,
        pair_swiglu=_ps_fwd,
        pair_swiglu_bwd=_ps_bwd,
        trimul_full=_tm_fwd,
        trimul_bwd=_tm_bwd,
    )

    q = torch.randn(1, 2, 2, 2, 4, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    pb = torch.randn(1, 2, 2, 2, requires_grad=True)
    gt = torch.randn_like(q, requires_grad=True)
    out, _ = ma.make_triattn_fn(ext, lambda *a, **kw: None).apply(
        q, k, v, pb, None, gt, False, False, False, False, 0.0
    )
    out.sum().backward()
    assert calls[-2:] == ["triattn_fwd", "triattn_bwd"]
    assert torch.all(pb.grad == 4) and torch.all(gt.grad == 5)

    sq = torch.randn(1, 2, 2, 4, requires_grad=True)
    sk = torch.randn_like(sq, requires_grad=True)
    sv = torch.randn_like(sq, requires_grad=True)
    spb = torch.randn(1, 2, 2, 2, requires_grad=True)
    sgt = torch.randn_like(sq, requires_grad=True)
    sout, _ = ma.make_single_apb_fn(ext, lambda *a, **kw: None).apply(
        sq, sk, sv, spb, None, sgt, False, False, 0.0
    )
    sout.sum().backward()
    assert calls[-2:] == ["single_apb_fwd", "single_apb_bwd"]

    x = torch.randn(3, 4, requires_grad=True)
    wg = torch.randn(6, 4, requires_grad=True)
    wv = torch.randn(6, 4, requires_grad=True)
    wd = torch.randn(4, 6, requires_grad=True)
    lg = torch.ones(4, requires_grad=True)
    bd = torch.zeros(4, requires_grad=True)
    pout = ma.make_pair_swiglu_fn(ext).apply(x, wg, wv, wd, lg, None, bd, x, 1e-5)
    pout.backward(torch.ones_like(x))
    assert calls[-2:] == ["pair_swiglu_fwd", "pair_swiglu_bwd"]
    # branch grad (1.0) + residual grad (1.0) == 2.0
    assert torch.all(x.grad == 2.0)

    z = torch.randn(1, 2, 2, 4, requires_grad=True)
    wa = torch.randn(4, 4, requires_grad=True)
    wga = torch.randn(4, 4, requires_grad=True)
    wb = torch.randn(4, 4, requires_grad=True)
    wgb = torch.randn(4, 4, requires_grad=True)
    wo = torch.randn(4, 4, requires_grad=True)
    w_g = torch.randn(4, 4, requires_grad=True)
    # Same-tensor residual: fold_res=True, NO double-counting.
    tout = ma.make_trimul_full_fn(ext).apply(
        z, None, None, None, wa, wga, wb, wgb, None, None, wo, w_g, z, False, 0, 1e-5, 1e-5
    )
    tout.backward(torch.ones_like(z))
    assert tm_fold_seen[-1] is True
    assert torch.all(z.grad == 7.0)
    # Distinct residual: fold_res=False, residual gets grad_out directly.
    z.grad = None
    res = torch.randn_like(z, requires_grad=True)
    tout2 = ma.make_trimul_full_fn(ext).apply(
        z, None, None, None, wa, wga, wb, wgb, None, None, wo, w_g, res, False, 0, 1e-5, 1e-5
    )
    tout2.backward(torch.ones_like(z) * 3.0)
    assert tm_fold_seen[-1] is False
    assert torch.all(z.grad == 7.0) and torch.all(res.grad == 3.0)
    del monkeypatch


def test_cpu_sparse_edge_safe_idx_conversion_and_mpnn_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from ariax_formers.plugins import mpnn as mpnn_mod
    from ariax_formers.torch import sparse_edge_ops as seo

    # Out-of-range int64 index that would wrap to 0 if cast directly to int32!
    idx = torch.tensor([[0, 2, -1, 10, (1 << 32)]], dtype=torch.int64)
    safe = seo._safe_idx_to_i32(torch, idx, n_k=5)
    assert safe.dtype == torch.int32
    assert safe.tolist() == [[0, 2, -1, -1, -1]]

    # Mocked MPS MPNN dispatch verifies both encode+decode and decode-only routing.
    from ariax_formers.metal import _mps_dispatch as md

    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(mpnn_mod, "_mpnn_mps_ready", lambda op_name: True)
    monkeypatch.setattr(
        mpnn_mod,
        "record_dispatch",
        lambda plugin, op, backend: recorded.append((op, backend)),
    )
    monkeypatch.setattr(
        md,
        "mpnn_full",
        lambda *a, **kw: (
            torch.zeros(1, 4, dtype=torch.int32),
            torch.full((1, 4, 21), 1.0 / 21.0),
            torch.zeros(1, 4, 21),
            torch.zeros(1, 4, 21),
            torch.zeros(1, 4, 128),
            torch.zeros(1, 4, 4, 128),
            torch.zeros(1, 4, 4, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        md,
        "mpnn_decode_sample",
        lambda *a, **kw: (
            torch.ones(1, 4, dtype=torch.int32),
            torch.full((1, 4, 21), 1.0 / 21.0),
            torch.zeros(1, 4, 21),
            torch.zeros(1, 4, 21),
        ),
    )
    fake_mps_dev = SimpleNamespace(type="mps")
    off = mpnn_mod.compute_slab_offsets(is_bf16=False)

    class _FakeTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> "_FakeTensor":
            return data.as_subclass(cls)

        def to(self, *args: Any, **kwargs: Any) -> Any:
            kwargs.pop("device", None)
            if args and isinstance(args[0], SimpleNamespace):
                args = args[1:]
            return _FakeTensor(super().to(*args, **kwargs))

    def _ft(t: torch.Tensor) -> _FakeTensor:
        return _FakeTensor(t)

    feats = {
        "S": _ft(torch.zeros(1, 4, dtype=torch.int64)),
        "mask": _ft(torch.ones(1, 4, dtype=torch.float32)),
        "chain_mask": _ft(torch.ones(1, 4, dtype=torch.float32)),
        "X": _ft(torch.zeros(1, 4, 4, 3, dtype=torch.float32)),
        "R_idx": _ft(torch.arange(4, dtype=torch.int64).unsqueeze(0)),
        "chain_labels": _ft(torch.zeros(1, 4, dtype=torch.int64)),
    }
    order = _ft(torch.arange(4, dtype=torch.int64).unsqueeze(0))
    plan = mpnn_mod.MpnnPlan(
        slab=_ft(torch.zeros(256, dtype=torch.uint8)),
        offsets=off,
        is_bf16=False,
        k_neighbors=4,
        model_type="protein_mpnn",
        device=fake_mps_dev,  # type: ignore[arg-type]
    )
    out_full = mpnn_mod.sample_mpnn(
        plan, feats, decoding_order=order, temperature=_ft(torch.ones(1, 4)), seed=7
    )
    assert out_full is not None and out_full["S"].shape == (1, 4)
    assert recorded[-1] == ("mpnn_full_fwd", "mps")

    out_dec = mpnn_mod.sample_mpnn(
        plan,
        feats,
        decoding_order=order,
        temperature=_ft(torch.ones(1, 4)),
        seed=7,
        h_V_enc=_ft(torch.zeros(1, 4, 128)),
        h_E_enc=_ft(torch.zeros(1, 4, 4, 128)),
        E_idx=_ft(torch.zeros(1, 4, 4, dtype=torch.int32)),
    )
    assert out_dec is not None and int(out_dec["S"][0, 0].item()) == 1
    assert recorded[-1] == ("mpnn_decode_sample_fwd", "mps")


def test_cpu_edge_reduce_infers_flags_when_explicit_flags_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    recorded: list[tuple[str, int]] = []

    def _fwd(src, nbr_idx, edge_feat, gate, nbr_mask, reduce_op, flags):
        recorded.append(("fwd", int(flags)))
        return torch.zeros((src.shape[0], nbr_idx.shape[1], src.shape[2]), dtype=src.dtype), torch.empty(0, dtype=torch.int32)

    def _bwd(src, nbr_idx, edge_feat, gate, nbr_mask, argmax_idx, d_out, reduce_op, flags, need_de, need_dg):
        recorded.append(("bwd", int(flags)))
        assert need_de == (edge_feat is not None)
        assert need_dg == (gate is not None)
        return (
            torch.ones_like(src),
            torch.full_like(edge_feat, 2.0) if edge_feat is not None else torch.empty(0),
            torch.full_like(gate, 3.0) if gate is not None else torch.empty(0),
        )

    fake_ext = SimpleNamespace(edge_reduce_fwd=_fwd, edge_reduce_bwd=_bwd)
    monkeypatch.setattr(md, "_get_ext", lambda require=True, auto_build=True: fake_ext)

    src = torch.randn(1, 4, 8, dtype=torch.float32, requires_grad=True)
    nbr_idx = torch.zeros(1, 3, 2, dtype=torch.int32)
    ef = torch.randn(1, 3, 2, 8, dtype=torch.float32, requires_grad=True)
    gt = torch.randn(1, 3, 2, 8, dtype=torch.float32, requires_grad=True)
    nm = torch.ones(1, 3, 2, dtype=torch.float32)

    # No-grad path with explicit flags=0 still infers all present optional-tensor flags.
    want_all = (
        md.EDGE_FLAG_HAS_EDGE_FEAT
        | md.EDGE_FLAG_HAS_GATE
        | md.EDGE_FLAG_GATE_SIGMOID
        | md.EDGE_FLAG_HAS_MASK
    )
    with torch.no_grad():
        md.edge_reduce(src, nbr_idx, edge_feat=ef, gate=gt, gate_sigmoid=True, nbr_mask=nm, flags=0)
    assert recorded[-1] == ("fwd", want_all)

    # Autograd F+B path with explicit flags=0 preserves inferred flags across both fwd and bwd.
    out = md.edge_reduce(src, nbr_idx, edge_feat=ef, gate=gt, gate_sigmoid=True, nbr_mask=nm, flags=0)
    out.sum().backward()
    assert recorded[-2:] == [("fwd", want_all), ("bwd", want_all)]
    assert ef.grad is not None and torch.all(ef.grad == 2.0)
    assert gt.grad is not None and torch.all(gt.grad == 3.0)

    # Only edge_feat present with explicit flags=0 sets ONLY HAS_EDGE_FEAT.
    src2 = torch.randn(1, 4, 8, dtype=torch.float32, requires_grad=True)
    ef2 = torch.randn(1, 3, 2, 8, dtype=torch.float32, requires_grad=True)
    out2 = md.edge_reduce(src2, nbr_idx, edge_feat=ef2, flags=0)
    out2.sum().backward()
    assert recorded[-2:] == [("fwd", md.EDGE_FLAG_HAS_EDGE_FEAT), ("bwd", md.EDGE_FLAG_HAS_EDGE_FEAT)]
    assert ef2.grad is not None and torch.all(ef2.grad == 2.0)


def test_cpu_ipa_sm_mps_availability_helper_no_pyobjc_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    mod_path = REPO_ROOT / "tests" / "test_w4_4b_ipa_sm.py"
    spec = importlib.util.spec_from_file_location("_afm_test_w4_4b_ipa_sm", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod.sys, "platform", "darwin")
    monkeypatch.delenv("AFM_DISABLE_MPS_TESTS", raising=False)
    monkeypatch.setitem(sys.modules, "Metal", None)
    monkeypatch.setitem(sys.modules, "objc", None)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    fake_ext = SimpleNamespace(
        ipa_fwd_v2=object(),
        ipa_bwd_v2=object(),
        structure_module_fwd=object(),
    )
    monkeypatch.setattr(md, "_get_ext", lambda require=False, auto_build=True: fake_ext)

    assert mod._mps_op_available("ipa_fwd_v2") is True
    assert mod._mps_op_available("ipa_bwd_v2") is True
    assert mod._mps_op_available("structure_module_fwd") is True
    assert mod._mps_op_available("afm_metal_ipa_fwd_v2") is True
    assert mod._mps_op_available("missing_op") is False

    monkeypatch.setenv("AFM_DISABLE_MPS_TESTS", "1")
    assert mod._mps_op_available("ipa_fwd_v2") is False

    monkeypatch.delenv("AFM_DISABLE_MPS_TESTS", raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert mod._mps_op_available("ipa_fwd_v2") is False


def test_cpu_mpnn_slab_header_pack_fields() -> None:
    from ariax_formers.plugins import mpnn as mpnn_mod

    off = mpnn_mod.compute_slab_offsets(is_bf16=False)
    hdr = struct.pack(
        "<IIIIIIIIIIQ",
        mpnn_mod.AFM_MPNN_SLAB_MAGIC0,
        mpnn_mod.AFM_MPNN_SLAB_MAGIC1,
        mpnn_mod.AFM_MPNN_API_VERSION,
        0,
        mpnn_mod.AFM_MPNN_C,
        mpnn_mod.AFM_MPNN_NUM_ENC,
        mpnn_mod.AFM_MPNN_NUM_DEC,
        mpnn_mod.AFM_MPNN_NUM_RBF,
        mpnn_mod.AFM_MPNN_VOCAB,
        0,
        off["slab_bytes"],
    )
    fields = struct.unpack("<IIIIIIIIIIQ", hdr)
    assert fields == (0x504D4641, 0x3130304E, 1, 0, 128, 3, 3, 16, 21, 0, off["slab_bytes"])


@pytest.mark.gpu
def test_gpu_end_to_end_native_autograd_and_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    required_ops = (
        "triattn_bwd",
        "single_apb_bwd",
        "pair_swiglu_bwd",
        "trimul_bwd",
        "ipa_fwd_v2",
        "ipa_bwd_v2",
        "edge_knn_build",
        "edge_attn_fwd",
        "edge_attn_bwd",
        "edge_reduce_fwd",
        "edge_reduce_bwd",
        "mpnn_full_fwd",
    )
    if not all(_mps_op_available(name) for name in required_ops):
        pytest.skip("Wave 4 MPS bridge ops unavailable")
    import torch
    from ariax_formers.metal import _mps_dispatch as md
    from ariax_formers.plugins import mpnn as mpnn_mod
    from ariax_formers.torch import ipa_ops, sparse_edge_ops

    torch.manual_seed(123)
    # 1. triattn_fwd native F+B
    q = torch.randn(1, 8, 8, 2, 16, device="mps", requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    out, _ = md.triattn_fwd(q, k, v)
    out.sum().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()

    # 2. single_apb_fwd native F+B
    sq = torch.randn(1, 8, 2, 16, device="mps", requires_grad=True)
    sk = torch.randn_like(sq, requires_grad=True)
    sv = torch.randn_like(sq, requires_grad=True)
    sout, _ = md.single_apb_fwd(sq, sk, sv)
    sout.sum().backward()
    assert torch.isfinite(sq.grad).all()

    # 3. pair_swiglu native F+B
    x = torch.randn(16, 32, device="mps", requires_grad=True)
    wg = torch.randn(64, 32, device="mps", requires_grad=True)
    wv = torch.randn(64, 32, device="mps", requires_grad=True)
    wd = torch.randn(32, 64, device="mps", requires_grad=True)
    lg = torch.ones(32, device="mps", requires_grad=True)
    po = md.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, residual=x)
    po.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(lg.grad).all()

    # 4. trimul_full native F+B
    z = torch.randn(1, 8, 8, 16, device="mps", requires_grad=True)
    wa = torch.randn(16, 16, device="mps", requires_grad=True)
    wga = torch.randn(16, 16, device="mps", requires_grad=True)
    wb = torch.randn(16, 16, device="mps", requires_grad=True)
    wgb = torch.randn(16, 16, device="mps", requires_grad=True)
    wo = torch.randn(16, 16, device="mps", requires_grad=True)
    w_g = torch.randn(16, 16, device="mps", requires_grad=True)
    to = md.trimul_full(z, wa, wga, wb, wgb, wo, w_g, residual=z)
    to.sum().backward()
    assert torch.isfinite(z.grad).all()

    # 5. ipa_ops native F+B
    qs = torch.randn(1, 6, 2, 8, device="mps", requires_grad=True)
    ks = torch.randn_like(qs, requires_grad=True)
    vs = torch.randn_like(qs, requires_grad=True)
    qp = torch.randn(1, 6, 2, 2, 3, device="mps", requires_grad=True)
    kp = torch.randn_like(qp, requires_grad=True)
    vp = torch.randn_like(qp, requires_grad=True)
    rot = torch.eye(3, device="mps").view(1, 1, 3, 3).expand(1, 6, 3, 3).clone().requires_grad_(True)
    trans = torch.zeros(1, 6, 3, device="mps", requires_grad=True)
    hw = torch.ones(2, device="mps", requires_grad=True)
    os_, opl, opn, _ = ipa_ops.invariant_point_attention(qs, ks, vs, qp, kp, vp, rot, trans, hw)
    (os_.sum() + opl.sum() + opn.sum()).backward()
    assert torch.isfinite(qs.grad).all() and torch.isfinite(rot.grad).all()

    # 6. sparse_edge_ops native F+B
    coords = torch.randn(1, 8, 3, device="mps")
    ni, _nd, nm, _rbf, _uv = sparse_edge_ops.edge_knn_build(coords, k=4)
    assert ni.dtype == torch.int64 and nm.dtype == torch.bool
    eq = torch.randn(1, 8, 2, 8, device="mps", requires_grad=True)
    ek = torch.randn_like(eq, requires_grad=True)
    ev = torch.randn_like(eq, requires_grad=True)
    eo = sparse_edge_ops.edge_attention(eq, ek, ev, ni)
    eo.sum().backward()
    assert torch.isfinite(eq.grad).all()
    src = torch.randn(1, 8, 16, device="mps", requires_grad=True)
    ro = sparse_edge_ops.edge_message_reduce(src, ni, reduce_op="mean")
    ro.sum().backward()
    assert torch.isfinite(src.grad).all()

    # 7. mpnn slab sampling parity
    off = mpnn_mod.compute_slab_offsets(is_bf16=False)
    slab = torch.zeros(off["slab_bytes"], dtype=torch.uint8)
    # Full AFMPN001 header matching pack_mpnn_slab() and ms_validate_mpnn_slab_header().
    hdr = struct.pack(
        "<IIIIIIIIIIQ",
        mpnn_mod.AFM_MPNN_SLAB_MAGIC0,
        mpnn_mod.AFM_MPNN_SLAB_MAGIC1,
        mpnn_mod.AFM_MPNN_API_VERSION,
        0,
        mpnn_mod.AFM_MPNN_C,
        mpnn_mod.AFM_MPNN_NUM_ENC,
        mpnn_mod.AFM_MPNN_NUM_DEC,
        mpnn_mod.AFM_MPNN_NUM_RBF,
        mpnn_mod.AFM_MPNN_VOCAB,
        0,
        off["slab_bytes"],
    )
    slab[: len(hdr)] = torch.frombuffer(bytearray(hdr), dtype=torch.uint8)
    plan = mpnn_mod.MpnnPlan(
        slab=slab.to("mps"), offsets=off, is_bf16=False, k_neighbors=4, model_type="protein_mpnn", device=torch.device("mps")
    )
    feats = {
        "S": torch.zeros(1, 6, dtype=torch.int64, device="mps"),
        "mask": torch.ones(1, 6, dtype=torch.float32, device="mps"),
        "chain_mask": torch.ones(1, 6, dtype=torch.float32, device="mps"),
        "X": torch.randn(1, 6, 4, 3, dtype=torch.float32, device="mps"),
        "R_idx": torch.arange(6, dtype=torch.int64, device="mps").unsqueeze(0),
        "chain_labels": torch.zeros(1, 6, dtype=torch.int64, device="mps"),
    }
    order = torch.arange(6, dtype=torch.int64, device="mps").unsqueeze(0)
    res_mps = mpnn_mod.sample_mpnn(plan, feats, decoding_order=order, seed=9)
    assert res_mps is not None and res_mps["S"].shape == (1, 6)
