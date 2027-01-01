# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU-only unit tests for Wave 0 Track 0A:
  - MPS_CAPABLE_PLUGINS / is_plugin_eligible_for_backend eligibility matrix
  - Ecosystem plugins delegating Metal/TPU checks cleanly to backends
  - Truthful MPS/CPU/CUDA telemetry counters in torch.convert
  - Non-CUDA mask classification, verify=True mask propagation, and
    multi-recycle ESMFold2 dispatch on mocked MPS (zero GPU contention).
"""
from __future__ import annotations

import importlib
import inspect
import threading
import types
import weakref

import pytest

from ariax_formers.core import backends as afm_backends
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.plugins import check_plugin_backend_eligibility


_EXPECTED_MPS_CAPABLE = frozenset(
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
_EXPECTED_CUDA_ONLY_BLOCKED_ON_METAL: frozenset[str] = frozenset()
_JAX_PLUGINS = ("alphafold2", "alphafold3", "colabfold", "colabdesign", "bindcraft2")
_ECOSYSTEM_PLUGINS = (
    "bioemu2",
    "mol1",
    "promera2",
    "rf3_rfd3",
    "rfd4_proteina",
    "chai1_eager",
)


def _make_fake_backend(name: str):
    return types.SimpleNamespace(
        name=name,
        backend_name=name,
        is_available=lambda: True,
    )


def _make_mock_state(conv_mod, *, family: str = "pairformer", report=None):
    desc = types.SimpleNamespace(
        module_type="mock",
        resolve_source="mock",
        arch=types.SimpleNamespace(family=family, fingerprint="fp_mock", n_blocks=1),
    )
    class _DummyMod:
        pass

    mod = _DummyMod()
    state = types.SimpleNamespace(
        path="trunk",
        mod_ref=lambda: mod,
        desc=desc,
        extractor=lambda _m: {"w": 1},
        report_ref=weakref.ref(report) if report is not None else None,
        lock=threading.RLock(),
        active=True,
        native_hits=0,
        cuda_kernel_hits=0,
        mps_kernel_hits=0,
        cpu_kernel_hits=0,
        fallback_hits=0,
        last_fallback_reason="",
        verify_status="pending",
        verify_mode="skipped",
        fp32_metrics={},
        direct_metrics={},
        verified_keys=set(),
    )
    return state, mod


def test_mps_capable_plugins_set_and_eligibility_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    assert afm_backends.MPS_CAPABLE_PLUGINS == _EXPECTED_MPS_CAPABLE
    assert (
        afm_backends.CUDA_ONLY_PLUGINS - afm_backends.MPS_CAPABLE_PLUGINS
        == _EXPECTED_CUDA_ONLY_BLOCKED_ON_METAL
    )

    # Explicit AFM_BACKEND=metal and resolved_backend="metal".
    monkeypatch.setenv("AFM_BACKEND", "metal")
    for name in sorted(_EXPECTED_MPS_CAPABLE):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (True, "ok")
        assert afm_backends.is_plugin_eligible_for_backend(name, resolved_backend="metal") == (
            True,
            "ok",
        )
        assert check_plugin_backend_eligibility(name, strict=True) is None

    for name in sorted(_EXPECTED_CUDA_ONLY_BLOCKED_ON_METAL):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (
            False,
            "cuda_only_plugin_on_metal",
        )
        assert afm_backends.is_plugin_eligible_for_backend(name, resolved_backend="metal") == (
            False,
            "cuda_only_plugin_on_metal",
        )
        res = check_plugin_backend_eligibility(name, strict=False)
        assert res is not None and res.active is False and res.reason == "cuda_only_plugin_on_metal"
        with pytest.raises(RuntimeError, match="cuda_only_plugin_on_metal"):
            check_plugin_backend_eligibility(name, strict=True)

    # Auto mode resolving to mocked Metal backend.
    monkeypatch.setenv("AFM_BACKEND", "auto")
    monkeypatch.setattr(
        afm_backends, "select_af2_backend", lambda **_kw: _make_fake_backend("metal")
    )
    for name in sorted(_EXPECTED_MPS_CAPABLE):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (True, "ok")
    for name in sorted(_EXPECTED_CUDA_ONLY_BLOCKED_ON_METAL):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (
            False,
            "cuda_only_plugin_on_metal",
        )

    # CUDA allows all plugins.
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    for name in sorted(afm_backends.CUDA_ONLY_PLUGINS):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (True, "ok")

    # TPU still blocks all CUDA_ONLY_PLUGINS (including MPS-capable ones).
    monkeypatch.setenv("AFM_BACKEND", "tpu")
    for name in sorted(afm_backends.CUDA_ONLY_PLUGINS):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (
            False,
            "cuda_only_plugin_on_tpu",
        )
        assert afm_backends.is_plugin_eligible_for_backend(name, resolved_backend="tpu") == (
            False,
            "cuda_only_plugin_on_tpu",
        )

    # Auto mode resolving to mocked TPU backend.
    monkeypatch.setenv("AFM_BACKEND", "auto")
    monkeypatch.setenv("TPU_NAME", "mock-tpu")
    monkeypatch.setattr(
        afm_backends, "select_af2_backend", lambda **_kw: _make_fake_backend("tpu")
    )
    for name in sorted(afm_backends.CUDA_ONLY_PLUGINS):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (
            False,
            "cuda_only_plugin_on_tpu",
        )

    # JAX plugins remain eligible on auto, metal, cuda, tpu.
    for req in ("auto", "metal", "cuda", "tpu"):
        monkeypatch.setenv("AFM_BACKEND", req)
        for name in _JAX_PLUGINS:
            assert afm_backends.is_plugin_eligible_for_backend(name) == (True, "ok")

    # Explicit AFM_BACKEND=cpu cleanly opts out of all plugins and MPS routing.
    monkeypatch.setenv("AFM_BACKEND", "cpu")
    for name in (*sorted(afm_backends.CUDA_ONLY_PLUGINS), *_JAX_PLUGINS):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (False, "cpu_backend_selected")
    assert afm_backends.is_mps_torch_routing_enabled() is False

    # AFM_DISABLE=1 blocks everything.
    monkeypatch.setenv("AFM_DISABLE", "1")
    for name in (*sorted(afm_backends.CUDA_ONLY_PLUGINS), *_JAX_PLUGINS):
        assert afm_backends.is_plugin_eligible_for_backend(name) == (False, "disabled_by_env")
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    # Default-ON MPS routing under auto + explicit AFM_MPS=0 / AFM_MPS_EXPERIMENTAL=0 opt-outs.
    from ariax_formers.metal import _mps_dispatch

    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL", raising=False)
    assert afm_backends.is_mps_torch_routing_enabled() is True
    monkeypatch.setenv("AFM_MPS", "0")
    assert afm_backends.is_mps_torch_routing_enabled() is False
    monkeypatch.setenv("AFM_BACKEND", "metal")
    assert afm_backends.is_mps_torch_routing_enabled() is False
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "auto")
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "0")
    assert afm_backends.is_mps_torch_routing_enabled() is False
    monkeypatch.setenv("AFM_BACKEND", "metal")
    assert afm_backends.is_mps_torch_routing_enabled() is True


@pytest.mark.parametrize("plugin_name", _ECOSYSTEM_PLUGINS)
def test_ecosystem_plugins_delegate_metal_and_preserve_tpu_decline(
    monkeypatch: pytest.MonkeyPatch, plugin_name: str
) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    mod = importlib.import_module(f"ariax_formers.plugins.{plugin_name}")

    for backend in ("metal", "cuda", "auto"):
        monkeypatch.setenv("AFM_BACKEND", backend)
        if backend == "auto":
            monkeypatch.setattr(
                afm_backends, "select_af2_backend", lambda **_kw: _make_fake_backend("metal")
            )
        assert mod._backend_ok(strict=False) is None
        assert mod._backend_ok(strict=True) is None

    monkeypatch.setenv("AFM_BACKEND", "metal")
    patch_res = mod.PLUGIN.patch(strict=False)
    assert patch_res.reason != "cuda_only_plugin_on_metal"

    monkeypatch.setenv("AFM_BACKEND", "tpu")
    res_tpu = mod._backend_ok(strict=False)
    assert res_tpu is not None and res_tpu.active is False
    assert res_tpu.reason == "cuda_only_plugin_on_tpu"
    with pytest.raises(RuntimeError, match="cuda_only_plugin_on_tpu"):
        mod._backend_ok(strict=True)


def test_record_native_hit_telemetry_truthful_per_device(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    reset_dispatch_stats()
    monkeypatch.setattr(conv_mod, "_cuda_ext_available", lambda: True)

    class _FakeDevTensor:
        def __init__(self, dev_type: str) -> None:
            self.device = types.SimpleNamespace(type=dev_type)

    # MPS hits: mps_kernel_hits increments, cuda_kernel_hits and cpu_kernel_hits stay 0.
    rep_mps = conv_mod.ConvertReport(mode="exact")
    st_mps, _ = _make_mock_state(conv_mod, family="pairformer", report=rep_mps)
    conv_mod._record_native_hit(st_mps, _FakeDevTensor("mps"), 2)
    conv_mod._record_native_hit(st_mps, _FakeDevTensor("mps"), 0)
    assert st_mps.native_hits == 3
    assert st_mps.mps_kernel_hits == 2
    assert st_mps.cpu_kernel_hits == 0
    assert st_mps.cuda_kernel_hits == 0
    assert rep_mps.native_dispatch_hits == 2
    assert rep_mps.mps_dispatch_hits == 2
    assert rep_mps.cpu_dispatch_hits == 0
    assert rep_mps.cuda_dispatch_hits == 0
    mps_stats = rep_mps.stats()
    assert mps_stats["native_hits"] == 3
    assert mps_stats["mps_kernel_hits"] == 2
    assert mps_stats["cpu_kernel_hits"] == 0
    assert mps_stats["cuda_kernel_hits"] == 0

    # CPU hits: cpu_kernel_hits increments, cuda_kernel_hits and mps_kernel_hits stay 0.
    rep_cpu = conv_mod.ConvertReport(mode="exact")
    st_cpu, _ = _make_mock_state(conv_mod, family="pairformer", report=rep_cpu)
    conv_mod._record_native_hit(st_cpu, _FakeDevTensor("cpu"), 3)
    assert st_cpu.native_hits == 3
    assert st_cpu.cpu_kernel_hits == 3
    assert st_cpu.mps_kernel_hits == 0
    assert st_cpu.cuda_kernel_hits == 0
    assert rep_cpu.cpu_dispatch_hits == 3
    assert rep_cpu.cuda_dispatch_hits == 0
    assert rep_cpu.stats()["cuda_kernel_hits"] == 0

    # CUDA hits: cuda_kernel_hits increments, mps/cpu stay 0.
    rep_cuda = conv_mod.ConvertReport(mode="exact")
    st_cuda, _ = _make_mock_state(conv_mod, family="pairformer", report=rep_cuda)
    conv_mod._record_native_hit(st_cuda, _FakeDevTensor("cuda"), 4)
    assert st_cuda.native_hits == 4
    assert st_cuda.cuda_kernel_hits == 4
    assert st_cuda.mps_kernel_hits == 0
    assert st_cuda.cpu_kernel_hits == 0
    assert rep_cuda.cuda_dispatch_hits == 4
    assert rep_cuda.mps_dispatch_hits == 0
    assert rep_cuda.cpu_dispatch_hits == 0
    assert rep_cuda.stats()["cuda_kernel_hits"] == 4

    # XLA hits: never misattributed to cuda/mps/cpu.
    rep_xla = conv_mod.ConvertReport(mode="exact")
    st_xla, _ = _make_mock_state(conv_mod, family="pairformer", report=rep_xla)
    conv_mod._record_native_hit(st_xla, _FakeDevTensor("xla"), 1)
    assert st_xla.native_hits == 1
    assert st_xla.cuda_kernel_hits == 0
    assert st_xla.mps_kernel_hits == 0
    assert st_xla.cpu_kernel_hits == 0

    dstats = get_dispatch_stats()
    dispatches = dstats.get("dispatches", {})
    assert any("mps" in str(k) for k in dispatches)
    assert any("cpu" in str(k) for k in dispatches)
    assert any("cuda" in str(k) for k in dispatches)
    assert any("xla" in str(k) for k in dispatches)


def test_verify_non_cuda_output_propagates_real_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    st, _ = _make_mock_state(conv_mod, family="pair_only")

    # 1. Verify _check_parity_tensor catches masked-region mismatch when real mask is propagated.
    z_ref = torch.ones((1, 4, 4, 2), dtype=torch.float32)
    z_bad_masked = z_ref.clone()
    z_bad_masked[:, 3, :, :] = 0.0  # mismatch only in masked-out row/col
    z_bad_masked[:, :, 3, :] = 0.0
    pm_sep = torch.tensor(
        [[[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]]],
        dtype=torch.float32,
    )
    ok_m, _ret_m, rsn_m, metrics_m = conv_mod._verify_non_cuda_output(
        st,
        "pair_only",
        {"z": z_ref, "pair_mask": pm_sep},
        z_ref,
        z_bad_masked,
        primary_t=z_ref,
        ver_tuple=(0,),
        args=(),
        kwargs={},
    )
    assert ok_m is False
    assert rsn_m == "out_masked_region_mismatch"
    assert "out_valid_cos" in metrics_m and "out_masked_cos" in metrics_m

    # 2. Verify mask propagation for all supported module kinds via spy on _check_parity_tensor.
    seen_masks: list[tuple[str, object]] = []
    orig_chk = conv_mod._check_parity_tensor

    def _spy(name, ref, got, mask, **kw):
        seen_masks.append((name, mask))
        return orig_chk(name, ref, got, mask, **kw)

    monkeypatch.setattr(conv_mod, "_check_parity_tensor", _spy)

    s = torch.ones((1, 4, 2), dtype=torch.float32)
    m = torch.ones((1, 2, 4, 2), dtype=torch.float32)
    sm = torch.tensor([[1, 1, 1, 0]], dtype=torch.float32)
    mm = torch.tensor([[[1, 1, 1, 0], [1, 1, 0, 0]]], dtype=torch.float32)
    am = torch.tensor([[1, 1, 0, 0]], dtype=torch.float32)
    sm_1d_pm = torch.tensor([[1, 1, 1, 0]], dtype=torch.float32)

    seen_masks.clear()
    ok, _, _, _ = conv_mod._verify_non_cuda_output(
        st, "pairformer", {"s": s, "z": z_ref, "seq_mask": sm, "pair_mask": pm_sep},
        (s, z_ref), (s, z_ref), primary_t=z_ref, ver_tuple=(1,), args=(), kwargs={},
    )
    assert ok is True and seen_masks == [("out0", sm), ("out1", pm_sep)]

    seen_masks.clear()
    ok, _, _, _ = conv_mod._verify_non_cuda_output(
        st, "esmfold2", {"z": z_ref, "pair_mask": sm_1d_pm, "return_none_s_tuple": True},
        (None, z_ref), (None, z_ref), primary_t=z_ref, ver_tuple=(2,), args=(), kwargs={},
    )
    assert ok is True and len(seen_masks) == 1
    assert isinstance(seen_masks[0][1], torch.Tensor)
    assert tuple(seen_masks[0][1].shape) == (1, 4, 4)

    seen_masks.clear()
    ok, _, _, _ = conv_mod._verify_non_cuda_output(
        st, "diffusion", {"a": s, "s_cond": s, "z_bias": z_ref, "seq_mask": sm},
        s, s, primary_t=s, ver_tuple=(3,), args=(), kwargs={},
    )
    assert ok is True and seen_masks == [("out", sm)]

    seen_masks.clear()
    ok, _, _, _ = conv_mod._verify_non_cuda_output(
        st, "atom_swa_transformer", {"a": s, "mod_6way": s, "atom_mask": am},
        s, s, primary_t=s, ver_tuple=(4,), args=(), kwargs={},
    )
    assert ok is True and seen_masks == [("out", am)]

    seen_masks.clear()
    ok, _, _, _ = conv_mod._verify_non_cuda_output(
        st, "msa_module", {"m": m, "z": z_ref, "msa_mask": mm, "pair_mask": pm_sep, "return_z_first": True},
        (z_ref, m), (z_ref, m), primary_t=z_ref, ver_tuple=(5,), args=(), kwargs={},
    )
    assert ok is True and seen_masks == [("out0", pm_sep), ("out1", mm)]


def test_non_cuda_wrapper_enforces_mask_classification_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    class _FakePairOnly(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, z, pair_mask=None):
            return z + 1.0

    mod = _FakePairOnly().eval()
    st = conv_mod._ConvertedModuleState(
        path="pair",
        mod_ref=weakref.ref(mod),
        saved_orig_forward=("cls", _FakePairOnly.forward),
        orig_forward_ref=lambda: _FakePairOnly.forward,
        desc=types.SimpleNamespace(
            module_type="mock",
            resolve_source="mock",
            arch=types.SimpleNamespace(family="pairformer_noseq", fingerprint="fp_po", n_blocks=1),
        ),
        extractor=lambda _m: {},
        arg_style="pair_only",
        slab_op_flags=0,
        cache=None,  # type: ignore[arg-type]
        report_ref=None,
        verify=False,
        enable_frozen_bwd=False,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=inspect.signature(mod.forward),
    )
    assert conv_mod._install_wrapper(st) is True

    # Construct a CPU tensor wrapper pretending device.type == "mps" (no Metal/GPU access!).
    dispatch_calls: list[str] = []
    monkeypatch.setattr(
        conv_mod,
        "_try_non_cuda_device_dispatch",
        lambda *_a, **_kw: (dispatch_calls.append("called") or (True, torch.zeros(1), "ok")),
    )
    monkeypatch.setattr(conv_mod, "_record_native_hit", lambda *_a, **_kw: None)

    z = torch.zeros((1, 4, 4, 2), dtype=torch.float32)
    # Force non-CUDA branch in _parse_call_inputs + wrapper using a lightweight subclass.
    class _MockMpsTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return data.as_subclass(cls)

        @property
        def device(self):  # type: ignore[override]
            return types.SimpleNamespace(type="mps")

    hole_mask = torch.ones((1, 4, 4), dtype=torch.float32)
    hole_mask[0, 0, 2] = 0.0  # non-separable hole!
    z_fake_mps = _MockMpsTensor(z)

    out_hole = mod.forward(z_fake_mps, hole_mask)
    assert dispatch_calls == []
    assert st.last_fallback_reason == "non_separable_2d_mask"
    assert torch.equal(out_hole, z + 1.0)

    sep_mask = torch.tensor(
        [[[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]],
        dtype=torch.float32,
    )
    _ = mod.forward(z_fake_mps, sep_mask)
    assert dispatch_calls == ["called"]


def test_mps_esmfold2_multi_recycle_loop_and_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.metal import _mps_dispatch
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    monkeypatch.setattr(_mps_dispatch, "check_memory_fit", lambda _b: {"fits": True})

    extract_calls = 0

    def _extractor(_m):
        nonlocal extract_calls
        extract_calls += 1
        return {"w": 1}

    fake_state = types.SimpleNamespace(desc=object(), extractor=_extractor)
    fake_mod = types.SimpleNamespace(training=False)
    fake_pt = types.SimpleNamespace(
        device=torch.device("mps"),
        numel=lambda: 8,
        element_size=lambda: 4,
    )

    seen_calls: list[tuple[int, float, tuple[int, ...]]] = []

    def _runner(_desc, kind, _cur_mod, inp):
        assert kind == "esmfold2"
        assert inp["_n_passes"] == 1
        assert inp["return_none_s_tuple"] is False
        pm = inp["pair_mask"]
        seen_calls.append((inp["_n_passes"], float(inp["z"].mean().item()), tuple(pm.shape)))
        return inp["z"] + 10.0

    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _runner)

    z0 = torch.zeros((1, 4, 4, 2), dtype=torch.float32)
    pm_2d = torch.ones((1, 4), dtype=torch.float32)
    ok, out, rsn = conv_mod._try_non_cuda_device_dispatch(
        fake_state,
        "esmfold2",
        fake_mod,
        {"z": z0, "pair_mask": pm_2d, "_n_passes": 3, "return_none_s_tuple": True},
        primary_t=fake_pt,
        grad_on=False,
    )
    assert ok is True and rsn == "ok"
    assert isinstance(out, tuple) and len(out) == 2 and out[0] is None
    assert torch.allclose(out[1], torch.full_like(z0, 30.0))
    assert seen_calls == [(1, 0.0, (1, 4, 4)), (1, 10.0, (1, 4, 4)), (1, 20.0, (1, 4, 4))]
    assert extract_calls == 1

    # Fail open cleanly if recycle step returns None.
    step_idx = 0

    def _runner_fail_step2(_desc, _kind, _cur_mod, inp):
        nonlocal step_idx
        step_idx += 1
        return None if step_idx == 2 else inp["z"] + 1.0

    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", _runner_fail_step2)
    ok_f, out_f, rsn_f = conv_mod._try_non_cuda_device_dispatch(
        fake_state,
        "esmfold2",
        fake_mod,
        {"z": z0, "_n_passes": 3},
        primary_t=fake_pt,
        grad_on=False,
    )
    assert ok_f is False and out_f is None and rsn_f == "mps_op_unsupported"


def test_pair_swiglu_ref_bias_free_ln_and_beta_without_gamma() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from ariax_formers.metal import _mps_dispatch

    torch.manual_seed(0)
    x = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)
    ln_gamma = torch.randn(4, dtype=torch.float32, requires_grad=True)
    w_gate = torch.randn(6, 4, dtype=torch.float32, requires_grad=True)
    w_value = torch.randn(6, 4, dtype=torch.float32, requires_grad=True)
    w_down = torch.randn(4, 6, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(2, 3, 4, dtype=torch.float32)

    out = _mps_dispatch._pair_swiglu_ref(
        x, ln_gamma, None, w_gate, w_value, w_down, None, x, 1e-5
    )
    grads = torch.autograd.grad(out, (x, ln_gamma, w_gate, w_value, w_down), grad_out)

    x_ref = x.detach().clone().requires_grad_(True)
    g_ref = ln_gamma.detach().clone().requires_grad_(True)
    wg_ref = w_gate.detach().clone().requires_grad_(True)
    wv_ref = w_value.detach().clone().requires_grad_(True)
    wd_ref = w_down.detach().clone().requires_grad_(True)
    xf = F.layer_norm(x_ref.float(), (4,), g_ref.float(), None, 1e-5)
    expected = F.linear(F.silu(F.linear(xf, wg_ref.float())) * F.linear(xf, wv_ref.float()), wd_ref.float()) + x_ref.float()
    expected_grads = torch.autograd.grad(expected, (x_ref, g_ref, wg_ref, wv_ref, wd_ref), grad_out)

    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)
    for got_g, exp_g in zip(grads, expected_grads):
        assert got_g is not None
        assert torch.allclose(got_g, exp_g, atol=1e-6, rtol=1e-6)

    # Also verify non-identity gamma actually changes output (LayerNorm was NOT skipped).
    out_no_ln = _mps_dispatch._pair_swiglu_ref(x.detach(), None, None, w_gate.detach(), w_value.detach(), w_down.detach(), None, x.detach(), 1e-5)
    assert not torch.allclose(out.detach(), out_no_ln)

    # Reject ln_beta without ln_gamma in both ref and wrapper.
    ln_beta = torch.zeros(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="ln_beta"):
        _mps_dispatch._pair_swiglu_ref(x.detach(), None, ln_beta, w_gate.detach(), w_value.detach(), w_down.detach(), None, None, 1e-5)
    with pytest.raises(ValueError, match="ln_beta"):
        _mps_dispatch.pair_swiglu(x.detach(), w_gate.detach(), w_value.detach(), w_down.detach(), ln_beta=ln_beta)


def test_mps_padded_seq_mask_routes_multi_recycle_and_batched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    class _MockMpsTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return data.as_subclass(cls)

        @property
        def device(self):  # type: ignore[override]
            return types.SimpleNamespace(type="mps")

    class _FakeEsmFold2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1), requires_grad=False)
            self.orig_calls = 0

        def forward(self, z, pair_mask=None, no_recycles=2):
            self.orig_calls += 1
            return z.as_subclass(torch.Tensor) + float(no_recycles + 1)

    mod = _FakeEsmFold2().eval()
    st = conv_mod._ConvertedModuleState(
        path="trunk",
        mod_ref=weakref.ref(mod),
        saved_orig_forward=("cls", _FakeEsmFold2.forward),
        orig_forward_ref=lambda: _FakeEsmFold2.forward,
        desc=types.SimpleNamespace(
            module_type="mock",
            resolve_source="mock",
            arch=types.SimpleNamespace(family="esmfold2", fingerprint="fp_ef2", n_blocks=1),
        ),
        extractor=lambda _m: {},
        arg_style="esmfold2",
        slab_op_flags=0,
        cache=None,  # type: ignore[arg-type]
        report_ref=None,
        verify=True,
        enable_frozen_bwd=False,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=inspect.signature(mod.forward),
    )
    assert conv_mod._install_wrapper(st) is True

    dispatched: list[tuple[int, object]] = []
    verified: list[object] = []

    def _fake_dispatch(_state, kind, _cur_mod, inp, **_kw):
        assert kind == "esmfold2"
        dispatched.append((int(inp["_n_passes"]), inp["pair_mask"]))
        return True, inp["z"].as_subclass(torch.Tensor) + float(inp["_n_passes"]), "ok"

    orig_verify = conv_mod._verify_non_cuda_output

    def _spy_verify(state, kind, inp, ref_out, nat_out, **kw):
        verified.append(inp["pair_mask"])
        return orig_verify(state, kind, inp, ref_out, nat_out, **kw)

    monkeypatch.setattr(conv_mod, "_try_non_cuda_device_dispatch", _fake_dispatch)
    monkeypatch.setattr(conv_mod, "_verify_non_cuda_output", _spy_verify)
    monkeypatch.setattr(conv_mod, "_record_native_hit", lambda *_a, **_kw: None)

    # Direct _resolve_call_mask_flags_and_class: MPS classifies padded 2D mask as separable_2d, CPU stays non_separable.
    z_cpu = torch.zeros((1, 4, 4, 2), dtype=torch.float32)
    z_mps = _MockMpsTensor(z_cpu)
    pm_2d = torch.tensor([[1, 1, 0, 0]], dtype=torch.float32)
    assert conv_mod._resolve_call_mask_flags_and_class("esmfold2", {"z": z_mps, "pair_mask": pm_2d}) == (0, "separable_2d")
    assert conv_mod._resolve_call_mask_flags_and_class("esmfold2", {"z": z_cpu, "pair_mask": pm_2d}) == (0, "non_separable")

    # End-to-end wrapper: 2D padded mask routes to multi-recycle dispatch and reuses promoted tensor in verify.
    out1 = mod.forward(z_mps, pm_2d, no_recycles=2)
    assert torch.allclose(out1, torch.full_like(z_cpu, 3.0))
    assert len(dispatched) == 1 and dispatched[0][0] == 3
    assert isinstance(dispatched[0][1], torch.Tensor) and tuple(dispatched[0][1].shape) == (1, 4, 4)
    assert len(verified) == 1 and verified[0] is dispatched[0][1]
    assert st.verify_status == "passed"
    assert st.last_fallback_reason == ""
    assert mod.orig_calls == 1

    # Second call with same shape hits verified_keys cache (no redundant orig_caller call).
    _ = mod.forward(z_mps, pm_2d, no_recycles=2)
    assert len(dispatched) == 2
    assert mod.orig_calls == 1

    # Unbatched [L, L, C] with 1D padded mask [L] also routes cleanly.
    z_3d_mps = _MockMpsTensor(torch.zeros((4, 4, 2), dtype=torch.float32))
    pm_1d = torch.tensor([1, 1, 1, 0], dtype=torch.float32)
    _ = mod.forward(z_3d_mps, pm_1d, no_recycles=1)
    assert len(dispatched) == 3 and dispatched[2][0] == 2
    assert tuple(dispatched[2][1].shape) == (4, 4)  # type: ignore[union-attr]
    assert verified[-1] is dispatched[2][1]

    # Batched B=2 MPS tensor with padded (2, 4) sequence mask passes validation and routes.
    z_b2_mps = _MockMpsTensor(torch.zeros((2, 4, 4, 2), dtype=torch.float32))
    pm_b2 = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.float32)
    _ = mod.forward(z_b2_mps, pm_b2, no_recycles=3)
    assert len(dispatched) == 4 and dispatched[3][0] == 4
    assert tuple(dispatched[3][1].shape) == (2, 4, 4)  # type: ignore[union-attr]
    assert verified[-1] is dispatched[3][1]
    assert st.last_fallback_reason == ""


def test_check_parity_tensor_and_verify_non_cuda_singleton_batch_alignment() -> None:
    torch = pytest.importorskip("torch")
    conv_mod = importlib.import_module("ariax_formers.torch.convert")
    st, _ = _make_mock_state(conv_mod, family="pair_only")

    # Case 1: ref [L, L, C] + mask [1, L, L]
    ref_3d = torch.ones((4, 4, 2), dtype=torch.float32)
    got_3d_bad = ref_3d.clone()
    got_3d_bad[3, :, :] = 0.0
    got_3d_bad[:, 3, :] = 0.0
    mask_3d = torch.tensor([[[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]]], dtype=torch.float32)

    ok_match, m_match = conv_mod._check_parity_tensor("out", ref_3d, ref_3d, mask_3d)
    assert ok_match is True and "out_valid_cos" in m_match and "out_masked_cos" in m_match
    ok_bad, _, rsn_bad, m_bad = conv_mod._verify_non_cuda_output(
        st, "pair_only", {"z": ref_3d, "pair_mask": mask_3d}, ref_3d, got_3d_bad,
        primary_t=ref_3d, ver_tuple=(10,), args=(), kwargs={},
    )
    assert ok_bad is False and rsn_bad == "out_masked_region_mismatch"
    assert "out_valid_cos" in m_bad and "out_masked_cos" in m_bad

    # Case 2: ref [1, L, L, C] + mask [L, L]
    ref_4d = torch.ones((1, 4, 4, 2), dtype=torch.float32)
    got_4d_bad = ref_4d.clone()
    got_4d_bad[:, 3, :, :] = 0.0
    got_4d_bad[:, :, 3, :] = 0.0
    mask_2d = mask_3d.squeeze(0)

    ok_match2, m_match2 = conv_mod._check_parity_tensor("out", ref_4d, ref_4d, mask_2d)
    assert ok_match2 is True and "out_valid_cos" in m_match2 and "out_masked_cos" in m_match2
    ok_bad2, _, rsn_bad2, m_bad2 = conv_mod._verify_non_cuda_output(
        st, "pair_only", {"z": ref_4d, "pair_mask": mask_2d}, ref_4d, got_4d_bad,
        primary_t=ref_4d, ver_tuple=(11,), args=(), kwargs={},
    )
    assert ok_bad2 is False and rsn_bad2 == "out_masked_region_mismatch"
    assert "out_valid_cos" in m_bad2 and "out_masked_cos" in m_bad2

    # Case 3: batched ref [2, L, L, C] + broadcast mask [L, L] and [1, L, L]
    ref_b2 = torch.ones((2, 4, 4, 2), dtype=torch.float32)
    got_b2_bad = ref_b2.clone()
    got_b2_bad[:, 3, :, :] = 0.0
    got_b2_bad[:, :, 3, :] = 0.0
    for m_bcast in (mask_2d, mask_3d):
        ok_b2, m_b2 = conv_mod._check_parity_tensor("out", ref_b2, got_b2_bad, m_bcast)
        assert ok_b2 is False and m_b2.get("reason") == "out_masked_region_mismatch"


def test_mol1_autocast_preserves_mps_device_type(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import mol1

    assert mol1._autocast_device_type(types.SimpleNamespace(device=types.SimpleNamespace(type="mps"))) == "mps"
    assert mol1._autocast_device_type(types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))) == "cuda"
    assert mol1._autocast_device_type(types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"))) == "cpu"
    assert mol1._autocast_device_type(types.SimpleNamespace(device=types.SimpleNamespace(type="xla"))) == "cpu"

    class _MockMpsTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return data.as_subclass(cls)

        @property
        def device(self):  # type: ignore[override]
            return types.SimpleNamespace(type="mps")

    autocast_calls: list[tuple[str, bool]] = []

    class _FakeAutocastCtx:
        def __init__(self, device_type: str, enabled: bool = True) -> None:
            autocast_calls.append((device_type, enabled))

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(torch.amp, "autocast", _FakeAutocastCtx)
    s_mps = _MockMpsTensor(torch.ones((1, 2, 4), dtype=torch.float32))
    z_mps = _MockMpsTensor(torch.ones((1, 2, 2, 4), dtype=torch.float32))
    parts = {
        "stage1_blocks": [lambda s, z: (s, z)],
        "down_adapter": lambda z: z,
        "stage2_blocks": [lambda s, z: (s, z)],
        "up_adapter": lambda z: z,
    }
    mol1._run_mol1_split_forward(object(), parts, s_mps, z_mps)
    assert autocast_calls == [("mps", False)]

    # Verify _dispatch_mol1_call checks MPS autocast (not CPU) and declines FP16 autocast.
    seen_enabled_devs: list[str] = []
    seen_dtype_devs: list[str] = []
    monkeypatch.setenv("AFM_DISABLE", "0")
    monkeypatch.setattr(mol1, "split_mol1_submodules", lambda _inst: (parts, "ok"))
    monkeypatch.setattr(mol1, "_has_live_hooks", lambda _inst: False)
    monkeypatch.setattr(
        torch,
        "is_autocast_enabled",
        lambda dev=None: (seen_enabled_devs.append(dev) or dev == "mps"),
    )
    monkeypatch.setattr(
        torch,
        "get_autocast_dtype",
        lambda dev=None: (seen_dtype_devs.append(dev) or torch.float16),
    )

    reset_dispatch_stats()
    orig_called = False

    def _orig_fn(*_a, **_kw):
        nonlocal orig_called
        orig_called = True
        return "orig"

    inst = types.SimpleNamespace(training=False)
    assert mol1._dispatch_mol1_call(inst, _orig_fn, (), {"s": s_mps, "z": z_mps}) == "orig"
    assert orig_called is True
    assert seen_enabled_devs == ["mps"]
    assert seen_dtype_devs == ["mps"]
    declines = get_dispatch_stats().get("declines", {})
    assert any("incompatible_autocast:torch.float16" in str(k) for k in declines)

    # Older torch TypeError fallback checks MPS helper instead of CPU.
    def _raise_type_error(_dev=None):
        raise TypeError("takes no arguments")

    monkeypatch.setattr(torch, "is_autocast_enabled", _raise_type_error)
    monkeypatch.setattr(torch, "is_autocast_mps_enabled", lambda: True, raising=False)
    monkeypatch.setattr(torch, "get_autocast_dtype", _raise_type_error)
    monkeypatch.setattr(torch, "get_autocast_mps_dtype", lambda: torch.float16, raising=False)
    orig_called = False
    assert mol1._dispatch_mol1_call(inst, _orig_fn, (), {"s": s_mps, "z": z_mps}) == "orig"
    assert orig_called is True
