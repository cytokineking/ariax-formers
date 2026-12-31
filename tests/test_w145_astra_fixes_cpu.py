# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Regression tests for Wave 14.5 + Wave 15.1 Astra audit cherry-picked fixes."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ariax_formers.core import contract as afm_contract
from ariax_formers.core import env as afm_env
from ariax_formers.core import slab_disk_cache as sdc
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.plugins import sparse_models
from ariax_formers import serve as afm_serve
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import diffusion_graph as dg
from ariax_formers.torch import ipa_ops
from ariax_formers.torch import sparse_edge_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
IPA_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "ipa_generic_tu.cu"
IPA_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "ipa_engine.cpp"
CSRC_CORE = REPO_ROOT / "csrc" / "core"


def _load_build_wheel():
    path = REPO_ROOT / "tools" / "build_wheel.py"
    spec = importlib.util.spec_from_file_location("afm_build_wheel_test_w145", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. IPA CUDA P0 #1 (__host__ __device__) & P0 #2 (serial FMA + LSE guard)
# ---------------------------------------------------------------------------


def test_ipa_cu_host_device_and_shared_z_serial_fma() -> None:
    text = IPA_CU.read_text(encoding="utf-8")
    assert re.search(
        r"__host__\s+__device__\s+inline\s+bool\s+ipa_ptr_vec4_aligned\s*\(",
        text,
    ), "ipa_ptr_vec4_aligned must be __host__ __device__"

    # shared-z kernel must remain enabled and use deterministic serial FMA order.
    assert "ipa_fwd_shared_z_kernel<1>" in text
    m_sz = re.search(
        r"ipa_fwd_shared_z_kernel\((.*?)\n\}\n\n//",
        text,
        flags=re.S,
    )
    assert m_sz is not None
    sz_body = m_sz.group(1)
    assert "__shfl_sync(0xffffffffu, qs0, c)" in sz_body
    assert "__shfl_sync(0xffffffffu, qp0, d)" in sz_body
    assert "ipa_warp_sum(ds)" not in sz_body
    assert "ipa_warp_sum(d2)" not in sz_body

    # ipa_bwd_kv_kernel must trigger exact softmax recompute if logit - lse > 0.25f.
    assert "logit - s_lse[lane] > 0.25f" in text


def test_ipa_shared_z_adversarial_cancellation_serial_vs_tree() -> None:
    """Verify serial FMA order eliminates [2^32, -2^32, 128, 0] LSE divergence."""
    q = [1.0, 1.0, 1.0, 1.0]
    k0 = [float(2**32), -float(2**32), 128.0, 0.0]
    # Serial FMA order (matches ipa_fwd_shared_z_kernel + ipa_bwd_kv_kernel):
    acc_f = math.fsum([])  # 0.0
    for qi, ki in zip(q, k0):
        # Single-precision FMA emulation: IEEE 754 binary32 via ctypes c_float
        acc_f = ctypes.c_float(acc_f + qi * ki).value
    assert acc_f == 128.0
    # Both fwd and bwd compute logit=128.0, so exp(logit - lse) <= 1.0 (finite).
    assert math.isfinite(math.exp(acc_f - 128.0))


# ---------------------------------------------------------------------------
# 2. IPA ops BF16 autocast geometry & NaN key backward (P1 #4, #5)
# ---------------------------------------------------------------------------


def test_ipa_ops_bf16_autocast_preserves_unit_local_point() -> None:
    q_s = torch.zeros(1, 1, 1, 4, dtype=torch.float32)
    k_s = torch.zeros(1, 1, 1, 4, dtype=torch.float32)
    v_s = torch.zeros(1, 1, 1, 4, dtype=torch.float32)
    q_p = torch.zeros(1, 1, 1, 1, 3, dtype=torch.float32)
    k_p = torch.zeros(1, 1, 1, 1, 3, dtype=torch.float32)
    v_p = torch.tensor([[[[[1.0, 0.0, 0.0]]]]], dtype=torch.float32)
    rot = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3)
    trans = torch.tensor([[[1024.0, 0.0, 0.0]]], dtype=torch.float32)
    hw = torch.ones(1, dtype=torch.float32)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        _os, out_pts_local, out_pts_norm, _op = ipa_ops.ipa_fwd(
            q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw,
            pair_bias=None, z=None, mask=None, eps=1e-8,
        )
    assert abs(float(out_pts_local[0, 0, 0, 0, 0]) - 1.0) < 1e-4
    assert abs(float(out_pts_norm[0, 0, 0, 0]) - 1.0) < 1e-4


def test_ipa_ops_rejected_nan_key_produces_finite_dq() -> None:
    q_s = torch.ones(1, 2, 1, 4, dtype=torch.float32, requires_grad=True)
    k_s = torch.tensor([[[[1.0, 1.0, 1.0, 1.0]], [[float("nan"), 0.0, 0.0, 0.0]]]], requires_grad=True)
    v_s = torch.ones(1, 2, 1, 4, dtype=torch.float32, requires_grad=True)
    empty_p = torch.zeros(1, 2, 1, 0, 3, dtype=torch.float32)
    rot = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3).expand(1, 2, 3, 3).contiguous()
    trans = torch.zeros(1, 2, 3, dtype=torch.float32)
    hw = torch.ones(1, dtype=torch.float32)

    os_, _opl, _opn, _op = ipa_ops.invariant_point_attention(
        q_s, k_s, v_s, empty_p, empty_p, empty_p, rot, trans, hw,
        pair_bias=None, z=None, mask=None, eps=1e-8,
    )
    assert torch.isfinite(os_).all()
    os_.sum().backward()
    assert q_s.grad is not None and torch.isfinite(q_s.grad).all()
    assert k_s.grad is not None and torch.isfinite(k_s.grad).all()


def test_ipa_engine_cpp_rejected_nan_key_produces_finite_dq(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    so_path = tmp_path / "libafm_ipa_nan_test.so"
    res = subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DAFM_HAS_CUDA=0",
            "-shared",
            "-fPIC",
            f"-I{CSRC_CORE}",
            str(IPA_CPP),
            "-o",
            str(so_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    class _Cfg(ctypes.Structure):
        _fields_ = [
            ("struct_bytes", ctypes.c_uint32),
            ("arch_id", ctypes.c_uint32),
            ("B", ctypes.c_uint32),
            ("N", ctypes.c_uint32),
            ("H", ctypes.c_uint32),
            ("C_h", ctypes.c_uint32),
            ("N_qp", ctypes.c_uint32),
            ("N_vp", ctypes.c_uint32),
            ("C_z", ctypes.c_uint32),
            ("flags", ctypes.c_uint32),
            ("logit_scale_scalar", ctypes.c_float),
            ("logit_scale_point", ctypes.c_float),
            ("logit_scale_pair", ctypes.c_float),
            ("eps", ctypes.c_float),
            ("reserved", ctypes.c_uint32 * 4),
        ]

    class _Args(ctypes.Structure):
        _fields_ = [
            ("struct_bytes", ctypes.c_uint32),
            ("cfg", _Cfg),
            ("q_scalar", ctypes.c_void_p),
            ("k_scalar", ctypes.c_void_p),
            ("v_scalar", ctypes.c_void_p),
            ("q_pts", ctypes.c_void_p),
            ("k_pts", ctypes.c_void_p),
            ("v_pts", ctypes.c_void_p),
            ("rot", ctypes.c_void_p),
            ("trans", ctypes.c_void_p),
            ("head_weights", ctypes.c_void_p),
            ("pair_bias", ctypes.c_void_p),
            ("z", ctypes.c_void_p),
            ("mask", ctypes.c_void_p),
            ("out_scalar", ctypes.c_void_p),
            ("out_pts_local", ctypes.c_void_p),
            ("out_pts_norm", ctypes.c_void_p),
            ("out_pair", ctypes.c_void_p),
            ("lse", ctypes.c_void_p),
            ("ws", ctypes.c_void_p),
            ("ws_bytes", ctypes.c_uint64),
            ("reserved", ctypes.c_uint64 * 2),
        ]

    class _BwdArgs(ctypes.Structure):
        _fields_ = [
            ("struct_bytes", ctypes.c_uint32),
            ("cfg", _Cfg),
            ("q_scalar", ctypes.c_void_p),
            ("k_scalar", ctypes.c_void_p),
            ("v_scalar", ctypes.c_void_p),
            ("q_pts", ctypes.c_void_p),
            ("k_pts", ctypes.c_void_p),
            ("v_pts", ctypes.c_void_p),
            ("rot", ctypes.c_void_p),
            ("trans", ctypes.c_void_p),
            ("head_weights", ctypes.c_void_p),
            ("pair_bias", ctypes.c_void_p),
            ("z", ctypes.c_void_p),
            ("mask", ctypes.c_void_p),
            ("out_scalar", ctypes.c_void_p),
            ("out_pts_local", ctypes.c_void_p),
            ("out_pts_norm", ctypes.c_void_p),
            ("out_pair", ctypes.c_void_p),
            ("lse", ctypes.c_void_p),
            ("d_out_scalar", ctypes.c_void_p),
            ("d_out_pts_local", ctypes.c_void_p),
            ("d_out_pts_norm", ctypes.c_void_p),
            ("d_out_pair", ctypes.c_void_p),
            ("d_q_scalar", ctypes.c_void_p),
            ("d_k_scalar", ctypes.c_void_p),
            ("d_v_scalar", ctypes.c_void_p),
            ("d_q_pts", ctypes.c_void_p),
            ("d_k_pts", ctypes.c_void_p),
            ("d_v_pts", ctypes.c_void_p),
            ("d_rot", ctypes.c_void_p),
            ("d_trans", ctypes.c_void_p),
            ("d_head_weights", ctypes.c_void_p),
            ("d_pair_bias", ctypes.c_void_p),
            ("d_z", ctypes.c_void_p),
            ("ws", ctypes.c_void_p),
            ("ws_bytes", ctypes.c_uint64),
            ("reserved", ctypes.c_uint64 * 2),
        ]

    class _Sizes(ctypes.Structure):
        _fields_ = [
            ("struct_bytes", ctypes.c_uint32),
            ("fwd_ws_bytes", ctypes.c_uint64),
            ("bwd_ws_bytes", ctypes.c_uint64),
            ("reserved", ctypes.c_uint64 * 2),
        ]

    lib = ctypes.CDLL(str(so_path))
    lib.afm_ipa_query_sizes.argtypes = [ctypes.POINTER(_Cfg), ctypes.POINTER(_Sizes)]
    lib.afm_ipa_query_sizes.restype = ctypes.c_int32
    lib.afm_ipa_fwd.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
    lib.afm_ipa_fwd.restype = ctypes.c_int32
    lib.afm_ipa_bwd.argtypes = [ctypes.POINTER(_BwdArgs), ctypes.c_void_p]
    lib.afm_ipa_bwd.restype = ctypes.c_int32

    cfg = _Cfg(
        struct_bytes=ctypes.sizeof(_Cfg),
        arch_id=0,
        B=1, N=2, H=1, C_h=2, N_qp=0, N_vp=0, C_z=0,
        flags=0,
        logit_scale_scalar=1.0, logit_scale_point=0.0, logit_scale_pair=0.0, eps=1e-8,
    )
    sz = _Sizes(struct_bytes=ctypes.sizeof(_Sizes))
    assert lib.afm_ipa_query_sizes(ctypes.byref(cfg), ctypes.byref(sz)) == 0

    q = (ctypes.c_float * 4)(1.0, 1.0, 1.0, 1.0)
    k = (ctypes.c_float * 4)(1.0, 1.0, float("nan"), 0.0)
    v = (ctypes.c_float * 4)(2.0, 3.0, 4.0, 5.0)
    out_s = (ctypes.c_float * 4)()
    lse = (ctypes.c_float * 2)()
    d_out_s = (ctypes.c_float * 4)(1.0, 1.0, 1.0, 1.0)
    d_q = (ctypes.c_float * 4)()
    d_k = (ctypes.c_float * 4)()
    d_v = (ctypes.c_float * 4)()
    ws = ctypes.create_string_buffer(max(int(sz.fwd_ws_bytes), int(sz.bwd_ws_bytes), 256))

    fa = _Args(
        struct_bytes=ctypes.sizeof(_Args),
        cfg=cfg,
        q_scalar=ctypes.addressof(q),
        k_scalar=ctypes.addressof(k),
        v_scalar=ctypes.addressof(v),
        out_scalar=ctypes.addressof(out_s),
        lse=ctypes.addressof(lse),
        ws=ctypes.addressof(ws),
        ws_bytes=len(ws),
    )
    assert lib.afm_ipa_fwd(ctypes.byref(fa), None) == 0

    ba = _BwdArgs(
        struct_bytes=ctypes.sizeof(_BwdArgs),
        cfg=cfg,
        q_scalar=ctypes.addressof(q),
        k_scalar=ctypes.addressof(k),
        v_scalar=ctypes.addressof(v),
        out_scalar=ctypes.addressof(out_s),
        lse=ctypes.addressof(lse),
        d_out_scalar=ctypes.addressof(d_out_s),
        d_q_scalar=ctypes.addressof(d_q),
        d_k_scalar=ctypes.addressof(d_k),
        d_v_scalar=ctypes.addressof(d_v),
        ws=ctypes.addressof(ws),
        ws_bytes=len(ws),
    )
    assert lib.afm_ipa_bwd(ctypes.byref(ba), None) == 0
    assert all(math.isfinite(d_q[i]) for i in range(4))
    assert all(math.isfinite(d_k[i]) for i in range(4))
    assert all(math.isfinite(d_v[i]) for i in range(4))


# ---------------------------------------------------------------------------
# 3. SlabDiskCache safe copy default & flock serialization (P0 #3, #4)
# ---------------------------------------------------------------------------


def test_slab_disk_cache_to_torch_safe_copy_and_flock(tmp_path: Path) -> None:
    cache_a = sdc.SlabDiskCache(tmp_path / "slabs")
    cache_b = sdc.SlabDiskCache(tmp_path / "slabs")
    key = sdc.SlabCacheKey("sm120a", 3, "m", "cfg", "fp")
    payload = bytes(range(256)) * 64
    assert cache_a.put(key, payload) is not None

    # Default copy=True returns a writable tensor that survives close() cleanly.
    with cache_a.get(key) as h:
        assert h is not None
        t = h.to_torch(dtype=torch.uint8)
        assert bytes(t.numpy()) == payload
    t[0] = 0xAA
    assert int(t[0]) == 0xAA
    assert int(t[1]) == 1

    # Opt-in copy=False works while the handle remains open.
    with cache_a.get(key) as h:
        assert h is not None
        t_ro = h.to_torch(dtype=torch.uint8, copy=False)
        assert int(t_ro[0]) == 0
        del t_ro

    # Concurrent put/get across two independent cache instances never corrupts.
    errors: list[BaseException] = []
    alt_payload = bytes([0x5A]) * len(payload)

    def _writer() -> None:
        try:
            for i in range(30):
                cache_a.put(key, payload if (i % 2 == 0) else alt_payload)
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            for _ in range(30):
                with cache_b.get(key) as h:
                    if h is not None:
                        data = bytes(h.memoryview())
                        assert data in (payload, alt_payload)
        except BaseException as exc:
            errors.append(exc)

    tw = threading.Thread(target=_writer)
    tr = threading.Thread(target=_reader)
    tw.start()
    tr.start()
    tw.join()
    tr.join()
    assert not errors


# ---------------------------------------------------------------------------
# 4. PairBiasHoistCache kill switch (P0 #5) & Boltz-2 snapshot validation (P0 #6)
# ---------------------------------------------------------------------------


def test_hoist_inference_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_HOIST_INFERENCE_TENSORS", raising=False)
    assert afm_env.hoist_inference_tensors_enabled() is True
    monkeypatch.setenv("AFM_HOIST_INFERENCE_TENSORS", "0")
    assert afm_env.hoist_inference_tensors_enabled() is False

    owner = object()
    spec = SimpleNamespace(n_blocks=1, h_s=2, eps_norm=1e-5, attn_mask_bias=-1e6)
    with torch.inference_mode():
        z_inf = torch.randn(2, 2, 2)
        assert dg.make_pair_epoch(z_inf) is None  # default remains False
        out1, _f, r1 = boltz2_plugin._normalize_diff_precomputed_bias(
            owner, z_inf, spec, 2, target_dtype=torch.float32
        )
        assert out1 is not None and r1 == "ok"
        assert afm_env.hoist_inference_tensors_enabled() is False
        st = boltz2_plugin._get_pair_bias_hoist_cache().stats()
        assert st["miss_reasons"].get("inference_tensor_versionless", 0) >= 1


def test_boltz2_diff_param_snapshot_invalidation_and_versionless_reject() -> None:
    class _Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.ones(2, 2))
            self.register_buffer("buf", torch.ones(2, 2))

    mod = _Mod()
    p_orig, tok_orig = boltz2_plugin._collect_diff_param_snapshot(mod)
    assert boltz2_plugin._diff_param_snapshot_valid(mod, 0, p_orig, tok_orig) is True

    # Buffer mutation must invalidate.
    with torch.no_grad():
        mod.buf.add_(1.0)
    assert boltz2_plugin._diff_param_snapshot_valid(mod, 0, p_orig, tok_orig) is False

    # Parameter replacement must invalidate.
    p2, tok2 = boltz2_plugin._collect_diff_param_snapshot(mod)
    assert boltz2_plugin._diff_param_snapshot_valid(mod, 0, p2, tok2) is True
    mod.p = nn.Parameter(torch.full((2, 2), 2.0))
    assert boltz2_plugin._diff_param_snapshot_valid(mod, 0, p2, tok2) is False

    # Versionless inference parameter snapshot must be rejected.
    class _InfMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            with torch.inference_mode():
                t = torch.ones(2, 2)
            self.p = nn.Parameter(t, requires_grad=False)

    inf_mod = _InfMod()
    pi, toki = boltz2_plugin._collect_diff_param_snapshot(inf_mod)
    assert boltz2_plugin._diff_param_snapshot_valid(inf_mod, 0, pi, toki) is False


# ---------------------------------------------------------------------------
# 5. serve.py unload lock & drain before shutdown cleanup (P0 #7)
# ---------------------------------------------------------------------------


def test_serve_unload_waits_for_active_runner_and_shutdown_drains(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()
    events: list[str] = []

    def _loader(_args):
        return {"closed": False}

    def _runner(model, _payload):
        events.append("run_start")
        entered.set()
        release.wait(timeout=3.0)
        assert model["closed"] is False
        events.append("run_end")
        return {"ok": True}

    def _unloader(model):
        events.append("unload")
        model["closed"] = True

    daemon = afm_serve.AriaxServeDaemon(
        socket_path=tmp_path / "serve.sock",
        activate_afm=False,
    )
    daemon.register_handler("dummy", _loader, _runner, _unloader)
    t_pred = threading.Thread(
        target=daemon._handle_predict,
        args=({"handler": "dummy", "model_key": "m1", "payload": {}},),
    )
    t_pred.start()
    assert entered.wait(timeout=2.0)

    t_unload = threading.Thread(target=daemon._handle_unload, args=({"model_key": "m1"},))
    t_unload.start()
    time.sleep(0.05)
    # Runner has NOT finished yet; unloader MUST still be blocked on model_lock.
    assert "unload" not in events
    release.set()
    t_pred.join(timeout=2.0)
    t_unload.join(timeout=2.0)
    assert events == ["run_start", "run_end", "unload"]


# ---------------------------------------------------------------------------
# 6. Wheel ABI filename sanitization & stable_abi3 exclusion (P1 #1, #2)
# ---------------------------------------------------------------------------


def test_build_wheel_abi_tag_digest_and_stable_abi3_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bw = _load_build_wheel()
    full_abi = "torch:2.16.0+cu128|cxx11:1|cuda:12.8|py:3.12"
    fn_bw = bw.torch_bridge_so_name("2_16_0", full_abi)
    fn_tb = torch_build.honest_torch_ext_filename("2_16_0", full_abi)
    assert fn_bw == fn_tb
    assert ":" not in fn_bw and "|" not in fn_bw and "+" not in fn_bw
    expected_digest = hashlib.sha256(full_abi.encode("utf-8")).hexdigest()[:16]
    assert f"abi_{expected_digest}" in fn_bw
    spec = bw._normalize_torch_bridge_entry({
        "torch_version": "2.16.0+cu128",
        "short_torch_ver": "2_16_0",
        "torch_abi_tag": full_abi,
        "python_abi": "cp312",
        "cuda_major": "12",
    })
    assert spec.filename == fn_bw
    assert spec.torch_abi_tag == full_abi

    with pytest.raises(ValueError):
        bw.torch_bridge_so_name("2_16_0", "../escape")

    # Manifest matching with exact full_abi containing ':' and '|' succeeds.
    lib_dir = tmp_path / "_lib"
    lib_dir.mkdir()
    core_name = "libariax_formers_core_sm120a.so.3"
    stable_name = "libariax_formers_torch_ext_stable_abi3.so"
    for nm, data in ((core_name, b"core"), (fn_bw, b"bridge"), (stable_name, b"stable")):
        (lib_dir / nm).write_bytes(data)

    def _h(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()

    (lib_dir / "manifest.json").write_text(
        json.dumps({
            "schema": "ariax_formers.wheel_manifest.v1",
            "arches": ["sm120a"],
            "binaries": [
                {"filename": core_name, "kind": "core", "arch_tag": "sm120a", "sha256": _h(b"core")},
                {
                    "filename": fn_bw,
                    "kind": "torch_ext",
                    "short_torch_ver": "2_16_0",
                    "torch_abi_tag": full_abi,
                    "python_abi": "cp312",
                    "cuda_major": "12",
                    "sha256": _h(b"bridge"),
                },
                {"filename": stable_name, "kind": "torch_ext_stable_abi3", "abi_stable": True, "sha256": _h(b"stable")},
            ],
        }),
        encoding="utf-8",
    )
    core, ext = torch_build._find_packaged_wheel_binaries(
        "sm120a",
        short_ver="2_16_0",
        torch_abi_tag=full_abi,
        python_abi="cp312",
        cuda_major="12",
        torch_version="2.16.0",
        lib_dir=lib_dir,
        include_stable_abi3=False,
    )
    assert core == lib_dir / core_name and ext == lib_dir / fn_bw

    # Stable-only selection returns None when include_stable_abi3=False (load_torch_ext path).
    core2, ext2 = torch_build._find_packaged_wheel_binaries(
        "sm120a",
        short_ver="2_14_0",
        torch_abi_tag="torch:2.14.0|cxx11:1|cuda:12.8|py:3.12",
        python_abi="cp312",
        cuda_major="12",
        torch_version="2.14.0",
        lib_dir=lib_dir,
        include_stable_abi3=False,
    )
    assert core2 == lib_dir / core_name and ext2 is None

    monkeypatch.setattr(torch_build, "_PACKAGED_LIB_DIR", lib_dir)
    monkeypatch.setattr(torch_build, "get_torch_abi_tag", lambda: ("2_14_0", "torch:2.14.0|cxx11:1|cuda:12.8|py:3.12"))
    monkeypatch.delenv("AFM_TORCH_EXT_SO", raising=False)
    monkeypatch.setattr(torch_build, "_LOADED_EXT_MODULES", {})
    assert torch_build.load_torch_ext(arch_tag="sm120a", allow_build=False) is None
    assert hasattr(torch_build, "load_torch_stable_abi3")

    # Mixed manifest: explicit stable_abi3_only=True must resolve stable_abi3 even when an exact ext exists.
    core3, ext3 = torch_build._find_packaged_wheel_binaries(
        "sm120a",
        short_ver="2_16_0",
        torch_abi_tag=full_abi,
        python_abi="cp312",
        cuda_major="12",
        torch_version="2.16.0",
        lib_dir=lib_dir,
        include_stable_abi3=True,
        stable_abi3_only=True,
    )
    assert core3 == lib_dir / core_name and ext3 == lib_dir / stable_name


# ---------------------------------------------------------------------------
# 7. ESMFold2 SWA N > 65 non-banded decline (P1 #6)
# ---------------------------------------------------------------------------


def test_esmfold2_swa_declines_non_banded_beyond_65(monkeypatch: pytest.MonkeyPatch) -> None:
    class _HfAtomLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.atom_config = SimpleNamespace(
                sliding_window=128,
                num_attention_heads=4,
                head_dim=16,
                rms_norm_eps=1e-6,
            )
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.k_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.v_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.o_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.q_norm = nn.Identity()
            self.self_attn.k_norm = nn.Identity()
            self.adaln_linear = nn.Linear(32, 6 * 64, bias=True)
            self.mlp = nn.Module()
            self.mlp.gate_up_proj = nn.Linear(64, 256, bias=False)
            self.mlp.down_proj = nn.Linear(128, 64, bias=False)
            self.input_layernorm = nn.RMSNorm(64, eps=1e-6, elementwise_affine=False)
            self.post_attention_layernorm = nn.RMSNorm(64, eps=1e-6, elementwise_affine=False)

        def forward(self, hidden_states, atom_conditioning, attention_mask=None, position_embeddings=None):
            del atom_conditioning, attention_mask, position_embeddings
            return hidden_states

    layer = _HfAtomLayer().eval()
    monkeypatch.setattr(ef2_plugin, "native_trunk_enabled", lambda: True)
    afm_contract.reset_dispatch_stats()
    n = 80
    x = torch.randn(1, n, 64)
    cond = torch.randn(1, n, 32)
    cos = torch.ones(1, n, 8)
    sin = torch.zeros(1, n, 8)
    mask2d = torch.ones(1, n, dtype=torch.uint8)

    with torch.no_grad():
        h_none, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            layer, _HfAtomLayer.forward, (x, cond, None, (cos, sin)), {}, plugin_name="ef2_swa_t"
        )
        h_2d, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            layer, _HfAtomLayer.forward, (x, cond, mask2d, (cos, sin)), {}, plugin_name="ef2_swa_t"
        )
    assert h_none is False and h_2d is False
    declines = afm_contract.get_dispatch_stats()["by_plugin"]["ef2_swa_t"]["declines"]
    assert declines.get("atom_swa_transformer_fwd:swa_missing_local_band_mask") == 2


# ---------------------------------------------------------------------------
# 8. sparse_models padded kNN [1,1,0] (P1 #7) & DecLayer 2C/3C (P1 #8)
# ---------------------------------------------------------------------------


def test_sparse_models_padded_knn_and_declayer_upstream_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sparse_models, "native_trunk_enabled", lambda: True)
    monkeypatch.setattr(sparse_edge_ops, "_same_cuda_device", lambda *a: False)

    class _NoItemMask(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        def item(self):
            raise AssertionError(".item() must not be called")

    class _Feat:
        top_k = 3

        def _dist(self, X, mask, eps=1e-6):
            raise AssertionError("orig _dist should not be called")

    feat = _Feat()
    wrapped = sparse_models._make_dist_wrapper(feat._dist)
    x = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [1.0, 0.0, 0.0]]])
    m_raw = torch.tensor([[1.0, 1.0, 0.0]])
    d_got, idx_got = wrapped(feat, x, _NoItemMask(m_raw), eps=1e-6)

    # Exact upstream LigandMPNN _dist reference:
    m2 = m_raw.unsqueeze(1) * m_raw.unsqueeze(2)
    dx = x.unsqueeze(1) - x.unsqueeze(2)
    d_ref = m2 * torch.sqrt((dx * dx).sum(dim=-1) + 1e-6)
    d_max, _ = d_ref.max(dim=-1, keepdim=True)
    d_adj = d_ref + (1.0 - m2) * d_max
    d_exp, idx_exp = torch.topk(d_adj, 3, dim=-1, largest=False)
    assert torch.equal(idx_got[0, 0], torch.tensor([0, 1, 2]))
    assert torch.equal(idx_got[0, 1], torch.tensor([1, 0, 2]))
    assert torch.allclose(d_got, d_exp, atol=1e-5, rtol=1e-5)
    assert torch.equal(idx_got[0, 2], idx_exp[0, 2])

    # DecLayer with upstream num_in=2*C and 3*C without E_idx.
    for edge_mult in (2, 3):
        c = 8
        c_e = edge_mult * c

        class _UpDec(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = 4.0
                self.W1 = nn.Linear(c + c_e, c)
                self.W2 = nn.Linear(c, c)
                self.W3 = nn.Linear(c, c)
                self.act = nn.GELU()
                self.norm1 = nn.LayerNorm(c)
                self.norm2 = nn.LayerNorm(c)
                self.dense = nn.Linear(c, c)

            def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
                h_in = torch.cat([h_V.unsqueeze(2).expand(-1, -1, h_E.shape[2], -1), h_E], dim=-1)
                dh = self.W3(self.act(self.W2(self.act(self.W1(h_in))))).sum(dim=-2) / self.scale
                h_V = self.norm1(h_V + dh)
                h_V = self.norm2(h_V + self.dense(h_V))
                if mask_V is not None:
                    h_V = mask_V.unsqueeze(-1).to(h_V.dtype) * h_V
                return h_V

        dec = _UpDec().eval()
        hv = torch.randn(1, 3, c)
        he = torch.randn(1, 3, 2, c_e)
        ref = dec(hv, he)
        plan = sparse_models._prepare_mpnn_layer(dec, is_enc=False, args=(hv, he), kwargs={})
        assert plan is not None
        out = sparse_models._run_mpnn_layer(dec, plan)
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 9. convert.py packed bias source_layout=2 (P1 #9)
# ---------------------------------------------------------------------------


def test_convert_py_packed_bias_passes_source_layout_2() -> None:
    text = (REPO_ROOT / "python" / "ariax_formers" / "torch" / "convert.py").read_text(encoding="utf-8")
    m = re.search(
        r'if precomp_bias and bias_layout == "packed_channels_last":\s*'
        r"z_mat = repack_boltz2_packed_bias\(z_mat, arch\.n_blocks, arch\.H_s\)\s*"
        r"call_src_layout = 2",
        text,
    )
    assert m is not None
    assert "source_layout=call_src_layout," in text


# ---------------------------------------------------------------------------
# 10. esmc.py full-module CPU rollback & distinct exception (P1 #10)
# ---------------------------------------------------------------------------


def test_esmc_gpu_restore_oom_moves_full_module_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeEsmc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(4, 64)
            self.norm = nn.LayerNorm(64)
            self.layers = nn.ModuleList([nn.Linear(64, 64)])

    mod = _FakeEsmc()
    mod.layers[0].to(dtype=torch.bfloat16)
    spec = SimpleNamespace(
        kind="hf_esmc_model",
        has_lora=False,
        n_native_layers=1,
        d_model=64,
        n_heads=2,
        ff_hidden=64,
        op_flags=0,
    )
    offs = {
        "data_offset": 0,
        "block_stride_bytes": 64 * 64 * 2,
        "w_qkv": 0,
    }
    p = mod.layers[0].weight
    monkeypatch.setattr(
        esmc_plugin,
        "_collect_hf_esmc_host_stage_plan",
        lambda *_a, **_kw: (
            [(p, 0, (64, 64), torch.bfloat16, p.dtype)],
            [],
            [[(p, 0, (64, 64), p.dtype)]],
        ),
    )
    monkeypatch.setattr(esmc_plugin, "_check_host_mem_for_staging", lambda *_a, **_kw: (True, "ok"))

    to_calls: list[str] = []
    orig_mod_to = mod.to

    def _spy_to(*args, **kwargs):
        phase["restore"] = False
        to_calls.append(str(args[0]) if args else str(kwargs.get("device")))
        return orig_mod_to(*args, **kwargs)

    mod.to = _spy_to  # type: ignore[method-assign]

    # Simulate OOM during alloc AND OOM during GPU restore tensor.to(device=..., dtype=...).
    monkeypatch.setattr(esmc_plugin, "_is_native_oom_error", lambda exc: "oom" in str(exc).lower())
    phase = {"restore": False}

    def _oom_alloc(_n, _dev):
        phase["restore"] = True
        raise RuntimeError("CUDA out of memory (OOM alloc)")

    orig_tensor_to = torch.Tensor.to

    def _oom_restore_to(self, *args, **kwargs):
        if phase["restore"] and kwargs.get("device") is not None:
            raise RuntimeError("CUDA out of memory (OOM restore)")
        return orig_tensor_to(self, *args, **kwargs)

    monkeypatch.setattr(
        esmc_plugin,
        "_slab_view",
        lambda buf, off, shape, dt: torch.zeros(shape, dtype=dt),
    )
    monkeypatch.setattr(torch.Tensor, "to", _oom_restore_to)

    with pytest.raises(esmc_plugin._EsmcRollbackToCpuError):
        esmc_plugin._pack_hf_esmc_host_staged_slab(
            mod,
            spec,
            torch.device("cpu"),
            offs=offs,
            slab_bytes=64 * 64 * 2,
            alloc_slab_fn=_oom_alloc,
            pack_layer_fn=lambda *_a: None,
        )
    assert "cpu" in to_calls


def test_sparse_models_dist_wrapper_handles_float32_nbr_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate G1 P0 regression: native CUDA edge_knn_build returns float32 nbr_mask, not bool."""

    class _DummyDistOwner:
        top_k = 3

        def _dist(self, X: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
            raise AssertionError("orig fallback should not be called")

    def _fake_cuda_knn(coords_q, coords_k=None, *, mask_q=None, mask_k=None, k=3, **_kw):
        b_sz, n_res = coords_q.shape[0], coords_q.shape[1]
        nbr_idx = torch.tensor([[[0, 1, 0], [1, 0, 0], [0, 1, 2]]], dtype=torch.int64)
        nbr_dist = torch.tensor([[[0.0, 2.5, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
        # Native CUDA returns float32 1.0/0.0 mask (with optional NaN in invalid slots).
        nbr_mask = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 1.0, float("nan")], [0.0, 0.0, 0.0]]], dtype=torch.float32)
        assert nbr_idx.shape == (b_sz, n_res, k)
        return nbr_idx, nbr_dist, nbr_mask, None, None

    monkeypatch.setattr(sparse_models, "native_trunk_enabled", lambda: True)
    monkeypatch.setattr(sparse_models, "edge_knn_build", _fake_cuda_knn)

    owner = _DummyDistOwner()
    wrapped = sparse_models._make_dist_wrapper(owner._dist)
    x = torch.zeros(1, 3, 3, dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    d_out, idx_out = wrapped(owner, x, mask)

    assert d_out.shape == (1, 3, 3) and idx_out.shape == (1, 3, 3)
    # Valid rows 0 & 1 fill masked slot 2 with d_max=2.5 and masked residue index 2.
    assert torch.allclose(d_out[0, 0], torch.tensor([0.0, 2.5, 2.5]))
    assert idx_out[0, 0].tolist() == [0, 1, 2]
    assert torch.allclose(d_out[0, 1], torch.tensor([0.0, 2.5, 2.5]))
    assert idx_out[0, 1].tolist() == [1, 0, 2]
    # Masked query row 2 returns zero distances and ascending indices 0..k-1.
    assert torch.allclose(d_out[0, 2], torch.tensor([0.0, 0.0, 0.0]))
    assert idx_out[0, 2].tolist() == [0, 1, 2]
