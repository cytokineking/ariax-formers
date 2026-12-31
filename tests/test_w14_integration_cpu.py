# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 14 Track W14-I integration tests: C-ABI exports, bridge, schemas, triggers & parity."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils import cpp_extension

import ariax_formers as afm
from ariax_formers import plugins as afm_plugins
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core.paths import csrc_root
import ariax_formers.torch as afm_torch
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ipa_ops, ops as torch_ops, sparse_edge_ops

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cuda_stub_dir(base: Path) -> Path:
    stub = base / "cuda_stub"
    (stub / "ATen" / "cuda").mkdir(parents=True, exist_ok=True)
    (stub / "c10" / "cuda").mkdir(parents=True, exist_ok=True)
    (stub / "cuda_runtime.h").write_text(
        "#pragma once\n"
        "struct cudaDeviceProp { int major; int minor; char name[256]; };\n"
        "typedef void* cudaStream_t;\n",
        encoding="utf-8",
    )
    (stub / "c10" / "cuda" / "CUDAStream.h").write_text(
        '#pragma once\n#include <c10/core/Device.h>\n#include "cuda_runtime.h"\n'
        "namespace c10::cuda {\n"
        "struct CUDAStream { cudaStream_t stream() const noexcept { return nullptr; } };\n"
        "inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) noexcept { return {}; }\n"
        "}\n",
        encoding="utf-8",
    )
    (stub / "c10" / "cuda" / "CUDAGuard.h").write_text(
        "#pragma once\n#include <c10/core/Device.h>\n"
        "namespace c10::cuda {\n"
        "struct CUDAGuard { explicit CUDAGuard(c10::DeviceIndex) noexcept {} };\n"
        "}\n",
        encoding="utf-8",
    )
    (stub / "ATen" / "cuda" / "CUDAContext.h").write_text(
        '#pragma once\n#include <c10/core/Device.h>\n#include "cuda_runtime.h"\n'
        "namespace at::cuda {\n"
        "inline const cudaDeviceProp* getDeviceProperties(c10::DeviceIndex) noexcept {\n"
        '  static const cudaDeviceProp p{12, 0, "Stub"};\n'
        "  return &p;\n"
        "}\n"
        "inline const cudaDeviceProp* getCurrentDeviceProperties() noexcept {\n"
        "  return getDeviceProperties(0);\n"
        "}\n"
        "}\n",
        encoding="utf-8",
    )
    return stub


def test_w14_core_version_script_and_build_wiring() -> None:
    root = csrc_root()
    ver_text = (root / "core" / "abi" / "afm_core.ver").read_text(encoding="utf-8")
    assert "afm_ipa_*;" in ver_text
    assert "afm_edge_*;" in ver_text
    assert ver_text.index("afm_mpnn_*;") < ver_text.index("afm_ipa_*;") < ver_text.index("afm_edge_*;")

    assert torch_build.W14_CORE_HOST_SOURCES == (
        "core/engine/ipa_engine.cpp",
        "core/engine/sparse_edge_engine.cpp",
    )
    assert torch_build.W14_CORE_CUDA_SOURCES == (
        "core/kernels/common/ipa_generic_tu.cu",
        "core/kernels/common/sparse_edge_tu.cu",
    )
    assert "-DAFM_IPA_HAS_CUDA=1" in torch_build.W14_CORE_CUDA_DEFINES
    assert "-DAFM_EDGE_HAS_CUDA=1" in torch_build.W14_CORE_CUDA_DEFINES
    assert tuple(torch_build.W14_SUPPORTED_CUDA_ARCHS) == ("sm80", "sm86", "sm89", "sm90a", "sm120a")

    host_paths, cu_paths = torch_build.w14_core_sources(root)
    assert len(host_paths) == 2 and all(p.is_file() for p in host_paths)
    assert len(cu_paths) == 2 and all(p.is_file() for p in cu_paths)

    cuda_cflags = torch_build._torch_compile_flags(has_cuda=True, module_name="ariax_formers_torch_ext")
    assert "-DAFM_TORCH_HAS_CUDA=1" in cuda_cflags
    assert "-DAFM_IPA_HAS_CUDA=1" in cuda_cflags
    assert "-DAFM_EDGE_HAS_CUDA=1" in cuda_cflags

    tb_text = (REPO_ROOT / "python" / "ariax_formers" / "torch" / "build.py").read_text(encoding="utf-8")
    assert tb_text.count("afm_ipa_api.h") >= 2
    assert tb_text.count("afm_sparse_edge_api.h") >= 2


def test_w14_bridge_hygiene_and_exports() -> None:
    bridge_text = (csrc_root() / "torch_ext" / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "TORCH_LIBRARY" not in bridge_text
    assert "cudaMalloc(" not in bridge_text
    assert '#include "abi/afm_ipa_api.h"' in bridge_text
    assert '#include "abi/afm_sparse_edge_api.h"' in bridge_text
    for sym in (
        "afm_torch_ipa_query_sizes",
        "afm_torch_ipa_fwd",
        "afm_torch_ipa_bwd",
        "afm_torch_edge_query_sizes",
        "afm_torch_edge_knn_build",
        "afm_torch_edge_attn_fwd",
        "afm_torch_edge_attn_bwd",
        "afm_torch_edge_message_reduce_fwd",
        "afm_torch_edge_message_reduce_bwd",
    ):
        assert f'"{sym}"' in bridge_text, f"Missing pybind11 export {sym}"

    for name in (
        "ipa_fwd",
        "invariant_point_attention",
        "is_native_ipa_available",
        "edge_knn_build",
        "edge_attention",
        "edge_message_reduce",
        "is_native_sparse_edge_available",
    ):
        assert hasattr(afm_torch, name), name
        assert name in afm_torch.__all__, name

    assert ipa_ops.is_native_ipa_available() is True
    assert sparse_edge_ops.is_native_sparse_edge_available() is True


def test_w14_bridge_compiles_cpu_and_cuda_stub() -> None:
    root = csrc_root()
    torch_ext = root / "torch_ext"
    core_dir = root / "core"
    bridge = torch_ext / "afm_torch_bridge.cpp"

    inc_flags: list[str] = []
    for inc in cpp_extension.include_paths(device_type="cpu"):
        inc_flags.extend(["-isystem", str(inc)])
    py_inc = sysconfig.get_path("include")
    if py_inc:
        inc_flags.extend(["-isystem", str(py_inc)])

    base = [
        "clang++",
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DTORCH_EXTENSION_NAME=ariax_formers_torch_ext",
    ]
    r_cpu = subprocess.run(
        [*base, f"-I{torch_ext}", f"-I{core_dir}", *inc_flags, "-fsyntax-only", str(bridge)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cpu.returncode == 0, r_cpu.stderr

    with tempfile.TemporaryDirectory() as td:
        stub = _cuda_stub_dir(Path(td))
        r_cuda = subprocess.run(
            [
                *base,
                "-DAFM_TORCH_HAS_CUDA=1",
                "-DAFM_IPA_HAS_CUDA=1",
                "-DAFM_EDGE_HAS_CUDA=1",
                f"-I{stub}",
                f"-I{torch_ext}",
                f"-I{core_dir}",
                *inc_flags,
                "-fsyntax-only",
                str(bridge),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_cuda.returncode == 0, r_cuda.stderr


def test_w14_custom_op_schemas_and_fake_tensor_mode() -> None:
    expected_ops = (
        "ipa_fwd",
        "ipa_bwd",
        "edge_knn_build",
        "edge_attn_fwd",
        "edge_attn_bwd",
        "edge_message_reduce_fwd",
        "edge_message_reduce_bwd",
    )
    for op_name in expected_ops:
        schemas = torch._C._jit_get_schemas_for_operator(f"ariax_formers::{op_name}")
        assert schemas, f"Missing schema for {op_name}"
        schema = schemas[0]
        assert not schema.is_mutable, f"{op_name} must have mutates_args=()"

    ipa_fwd_args = [a.name for a in torch._C._jit_get_schemas_for_operator("ariax_formers::ipa_fwd")[0].arguments]
    assert ipa_fwd_args == [
        "q_scalar", "k_scalar", "v_scalar", "q_pts", "k_pts", "v_pts",
        "rot", "trans", "head_weights", "pair_bias", "z", "mask",
        "logit_scale_scalar", "logit_scale_point", "logit_scale_pair",
        "raw_head_weights", "eps",
    ]
    ipa_bwd_args = [a.name for a in torch._C._jit_get_schemas_for_operator("ariax_formers::ipa_bwd")[0].arguments]
    assert ipa_bwd_args == [
        "grad_out_scalar", "grad_out_pts_local", "grad_out_pts_norm", "grad_out_pair",
        "q_scalar", "k_scalar", "v_scalar", "q_pts", "k_pts", "v_pts",
        "rot", "trans", "head_weights", "pair_bias", "z", "mask",
        "out_scalar", "out_pts_local", "out_pts_norm", "out_pair", "lse",
        "logit_scale_scalar", "logit_scale_point", "logit_scale_pair",
        "raw_head_weights", "eps",
    ]
    assert [a.name for a in torch._C._jit_get_schemas_for_operator("ariax_formers::edge_knn_build")[0].arguments] == [
        "coords_q", "coords_k", "mask_q", "mask_k", "k", "exclude_self",
        "num_rbf", "rbf_min", "rbf_max", "rbf_sigma", "compute_unit_vec", "eps",
    ]
    assert [a.name for a in torch._C._jit_get_schemas_for_operator("ariax_formers::edge_attn_fwd")[0].arguments] == [
        "q", "k", "v", "nbr_idx", "edge_bias", "nbr_mask", "scale",
    ]
    assert [a.name for a in torch._C._jit_get_schemas_for_operator("ariax_formers::edge_attn_bwd")[0].arguments] == [
        "grad_out", "q", "k", "v", "nbr_idx", "edge_bias", "nbr_mask", "out", "lse", "scale",
    ]
    assert [
        a.name for a in torch._C._jit_get_schemas_for_operator("ariax_formers::edge_message_reduce_fwd")[0].arguments
    ] == ["src_nodes", "nbr_idx", "edge_feat", "gate", "gate_sigmoid", "nbr_mask", "reduce_op"]
    assert [
        a.name for a in torch._C._jit_get_schemas_for_operator("ariax_formers::edge_message_reduce_bwd")[0].arguments
    ] == [
        "grad_out", "src_nodes", "nbr_idx", "edge_feat", "gate", "gate_sigmoid",
        "nbr_mask", "reduce_op", "out", "argmax_idx",
    ]

    with FakeTensorMode():
        b, n, h, c_h, n_qp, n_vp, c_z = 2, 5, 4, 8, 3, 2, 6
        qs = torch.empty((b, n, h, c_h))
        ks = torch.empty((b, n, h, c_h))
        vs = torch.empty((b, n, h, c_h))
        qp = torch.empty((b, n, h, n_qp, 3))
        kp = torch.empty((b, n, h, n_qp, 3))
        vp = torch.empty((b, n, h, n_vp, 3))
        rot = torch.empty((b, n, 3, 3))
        tr = torch.empty((b, n, 3))
        hw = torch.empty((h,))
        pb = torch.empty((b, n, n, h))
        z = torch.empty((b, n, n, c_z))
        mask = torch.empty((b, n))

        os_, opl, opn, op_, op_sv, lse = torch.ops.ariax_formers.ipa_fwd(
            qs, ks, vs, qp, kp, vp, rot, tr, hw, pb, z, mask, 0.0, 0.0, 0.0, False, 1e-8
        )
        assert tuple(os_.shape) == (b, n, h, c_h)
        assert tuple(opl.shape) == (b, n, h, n_vp, 3)
        assert tuple(opn.shape) == (b, n, h, n_vp)
        assert op_ is not None and tuple(op_.shape) == (b, n, h, c_z)
        assert op_sv is not None and tuple(op_sv.shape) == (b, n, h, c_z)
        assert tuple(lse.shape) == (b, h, n) and lse.dtype == torch.float32

        grads_ipa = torch.ops.ariax_formers.ipa_bwd(
            os_, opl, opn, op_, qs, ks, vs, qp, kp, vp, rot, tr, hw, pb, z, mask,
            os_, opl, opn, op_sv, lse, 0.0, 0.0, 0.0, False, 1e-8,
        )
        assert len(grads_ipa) == 11 and grads_ipa[9] is not None and grads_ipa[10] is not None

        # Without optional pair_bias/z/mask:
        _, _, _, op_none, op_sv_none, _ = torch.ops.ariax_formers.ipa_fwd(
            qs, ks, vs, qp, kp, vp, rot, tr, hw, None, None, None, 0.0, 0.0, 0.0, False, 1e-8
        )
        assert op_none is None and op_sv_none is None
        grads_no_opt = torch.ops.ariax_formers.ipa_bwd(
            os_, None, None, None, qs, ks, vs, qp, kp, vp, rot, tr, hw, None, None, None,
            os_, opl, opn, None, lse, 0.0, 0.0, 0.0, False, 1e-8,
        )
        assert grads_no_opt[9] is None and grads_no_opt[10] is None

        # Sparse-edge FakeTensorMode checks.
        cq = torch.empty((b, n, 3))
        idx, dist, nm, rbf, uv = torch.ops.ariax_formers.edge_knn_build(
            cq, None, None, None, 4, True, 8, 2.0, 22.0, 0.0, True, 1e-6
        )
        assert tuple(idx.shape) == (b, n, 4)
        assert tuple(dist.shape) == (b, n, 4)
        assert tuple(nm.shape) == (b, n, 4)
        assert rbf is not None and tuple(rbf.shape) == (b, n, 4, 8)
        assert uv is not None and tuple(uv.shape) == (b, n, 4, 3)

        eb = torch.empty((b, n, 4, h))
        a_out, a_lse = torch.ops.ariax_formers.edge_attn_fwd(qs, ks, vs, idx, eb, nm, 0.0)
        assert tuple(a_out.shape) == (b, n, h, c_h) and tuple(a_lse.shape) == (b, n, h)
        ag = torch.ops.ariax_formers.edge_attn_bwd(a_out, qs, ks, vs, idx, eb, nm, a_out, a_lse, 0.0)
        assert len(ag) == 4 and ag[3] is not None and tuple(ag[3].shape) == (b, n, 4, h)

        src = torch.empty((b, n, 12))
        ef = torch.empty((b, n, 4, 12))
        gt = torch.empty((b, n, 4, 12))
        r_out, argmax = torch.ops.ariax_formers.edge_message_reduce_fwd(src, idx, ef, gt, True, nm, "max")
        assert tuple(r_out.shape) == (b, n, 12) and tuple(argmax.shape) == (b, n, 12)
        rg = torch.ops.ariax_formers.edge_message_reduce_bwd(r_out, src, idx, ef, gt, True, nm, "max", r_out, argmax)
        assert len(rg) == 3 and rg[1] is not None and rg[2] is not None

        r_sum, am_sum = torch.ops.ariax_formers.edge_message_reduce_fwd(src, idx, None, None, False, None, "sum")
        assert tuple(r_sum.shape) == (b, n, 12) and am_sum.numel() == 0
        rg_sum = torch.ops.ariax_formers.edge_message_reduce_bwd(r_sum, src, idx, None, None, False, None, "sum", r_sum, am_sum)
        assert rg_sum[1] is None and rg_sum[2] is None


def test_w14_custom_ops_cpu_numerical_parity() -> None:
    torch.manual_seed(7)
    gen = torch.Generator().manual_seed(7)
    b, n, h, c_h, n_qp, n_vp, c_z = 2, 4, 2, 4, 2, 2, 3
    qs = torch.randn(b, n, h, c_h, generator=gen, requires_grad=True)
    ks = torch.randn(b, n, h, c_h, generator=gen, requires_grad=True)
    vs = torch.randn(b, n, h, c_h, generator=gen, requires_grad=True)
    qp = torch.randn(b, n, h, n_qp, 3, generator=gen, requires_grad=True)
    kp = torch.randn(b, n, h, n_qp, 3, generator=gen, requires_grad=True)
    vp = torch.randn(b, n, h, n_vp, 3, generator=gen, requires_grad=True)
    rot_m = torch.linalg.qr(torch.randn(b, n, 3, 3, generator=gen)).Q
    rot = rot_m.clone().detach().requires_grad_(True)
    tr = torch.randn(b, n, 3, generator=gen, requires_grad=True)
    hw = torch.randn(h, generator=gen, requires_grad=True)
    pb = torch.randn(b, n, n, h, generator=gen, requires_grad=True)
    z = torch.randn(b, n, n, c_z, generator=gen, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])

    ref_out = ipa_ops.invariant_point_attention(
        qs, ks, vs, qp, kp, vp, rot, tr, hw, pair_bias=pb, z=z, mask=mask, raw_head_weights=True, eps=1e-8
    )
    go = [torch.randn_like(t) for t in ref_out]
    loss_ref = sum((t * g).sum() for t, g in zip(ref_out, go))
    loss_ref.backward()

    op_out = torch.ops.ariax_formers.ipa_fwd(
        qs.detach(), ks.detach(), vs.detach(), qp.detach(), kp.detach(), vp.detach(),
        rot.detach(), tr.detach(), hw.detach(), pb.detach(), z.detach(), mask,
        0.0, 0.0, 0.0, True, 1e-8,
    )
    for a, r in zip(op_out[:4], ref_out):
        assert torch.allclose(a, r.detach(), atol=1e-5, rtol=1e-5)

    op_grads = torch.ops.ariax_formers.ipa_bwd(
        go[0], go[1], go[2], go[3],
        qs.detach(), ks.detach(), vs.detach(), qp.detach(), kp.detach(), vp.detach(),
        rot.detach(), tr.detach(), hw.detach(), pb.detach(), z.detach(), mask,
        op_out[0], op_out[1], op_out[2], op_out[4], op_out[5],
        0.0, 0.0, 0.0, True, 1e-8,
    )
    for og, t in zip(op_grads, (qs, ks, vs, qp, kp, vp, rot, tr, hw, pb, z)):
        assert og is not None and t.grad is not None
        assert torch.allclose(og, t.grad, atol=1e-4, rtol=1e-4)

    # Sparse-edge CPU parity
    cq = torch.randn(b, 5, 3, generator=gen)
    ck = torch.randn(b, 6, 3, generator=gen)
    k_ref = sparse_edge_ops.edge_knn_build(cq, ck, k=3, exclude_self=False, num_rbf=4, compute_unit_vec=True)
    k_op = torch.ops.ariax_formers.edge_knn_build(cq, ck, None, None, 3, False, 4, 2.0, 22.0, 0.0, True, 1e-6)
    assert torch.equal(k_ref[0], k_op[0])
    assert torch.allclose(k_ref[1], k_op[1], atol=1e-6)
    assert torch.equal(k_ref[2], k_op[2])
    assert torch.allclose(k_ref[3], k_op[3], atol=1e-6)
    assert torch.allclose(k_ref[4], k_op[4], atol=1e-6)

    q_e = torch.randn(b, 5, 2, 4, generator=gen, requires_grad=True)
    k_e = torch.randn(b, 6, 2, 4, generator=gen, requires_grad=True)
    v_e = torch.randn(b, 6, 2, 4, generator=gen, requires_grad=True)
    eb = torch.randn(b, 5, 3, 2, generator=gen, requires_grad=True)
    a_ref = sparse_edge_ops.edge_attention(q_e, k_e, v_e, k_ref[0], edge_bias=eb, nbr_mask=k_ref[2])
    ga = torch.randn_like(a_ref)
    (a_ref * ga).sum().backward()
    a_op, a_lse = torch.ops.ariax_formers.edge_attn_fwd(
        q_e.detach(), k_e.detach(), v_e.detach(), k_ref[0], eb.detach(), k_ref[2], 0.0
    )
    assert torch.allclose(a_op, a_ref.detach(), atol=1e-5, rtol=1e-5)
    ag = torch.ops.ariax_formers.edge_attn_bwd(
        ga, q_e.detach(), k_e.detach(), v_e.detach(), k_ref[0], eb.detach(), k_ref[2], a_op, a_lse, 0.0
    )
    for g_op, t in zip(ag, (q_e, k_e, v_e, eb)):
        assert g_op is not None and t.grad is not None
        assert torch.allclose(g_op, t.grad, atol=1e-5, rtol=1e-4)

    for red in ("sum", "mean", "max"):
        src = torch.randn(b, 6, 8, generator=gen, requires_grad=True)
        ef = torch.randn(b, 5, 3, 8, generator=gen, requires_grad=True)
        gt = torch.randn(b, 5, 3, 8, generator=gen, requires_grad=True)
        r_ref = sparse_edge_ops.edge_message_reduce(
            src, k_ref[0], edge_feat=ef, gate=gt, gate_sigmoid=True, nbr_mask=k_ref[2], reduce_op=red
        )
        gr = torch.randn_like(r_ref)
        (r_ref * gr).sum().backward()
        r_op, am_op = torch.ops.ariax_formers.edge_message_reduce_fwd(
            src.detach(), k_ref[0], ef.detach(), gt.detach(), True, k_ref[2], red
        )
        assert torch.allclose(r_op, r_ref.detach(), atol=1e-5, rtol=1e-5)
        rg = torch.ops.ariax_formers.edge_message_reduce_bwd(
            gr, src.detach(), k_ref[0], ef.detach(), gt.detach(), True, k_ref[2], red, r_op, am_op
        )
        for g_op, t in zip(rg, (src, ef, gt)):
            assert g_op is not None and t.grad is not None
            assert torch.allclose(g_op, t.grad, atol=1e-5, rtol=1e-4)


def test_w14_registry_triggers_and_lazy_import_hygiene() -> None:
    assert "ipa_models" in afm_plugins.list_plugins()
    assert "sparse_models" in afm_plugins.list_plugins()
    assert "ipa_models" in afm_backends.CUDA_ONLY_PLUGINS
    assert "sparse_models" in afm_backends.CUDA_ONLY_PLUGINS
    assert afm_plugins.get_plugin("ipa_models").layer == 2
    assert afm_plugins.get_plugin("sparse_models").layer == 2

    static = afm_hook._STATIC_TRIGGER_NAMES
    live = {k: tuple(n for n, _ in v) for k, v in afm_plugins.ordered_trigger_map().items()}
    assert static == live
    assert static["LigandMPNN.model_utils"] == ("mpnn",)
    assert static["protein_mpnn_utils"] == ("mpnn",)
    assert static["openfold.model.structure_module"] == ("ipa_models",)
    assert static["bioemu.structure_module"] == ("ipa_models",)
    for dead_sparse in (
        "rf3.models.attention",
        "rfd3.models.attention",
        "promera.models.attention",
        "proteina.models.attention",
        "antifold.models.attention",
    ):
        assert dead_sparse not in static, dead_sparse
    for forbidden in ("model", "utils", "attention", "model_utils"):
        assert forbidden not in static

    for fn_name in ("patch_ipa_models", "unpatch_ipa_models", "patch_sparse_models", "unpatch_sparse_models"):
        assert fn_name in afm.__all__
        assert callable(getattr(afm, fn_name))

    # Isolated subprocess: importing ariax_formers must NOT import jax/torch/numpy.
    script = (
        "import importlib.abc, json, sys\n"
        "BLOCKED = {'jax', 'jaxlib', 'torch', 'numpy'}\n"
        "attempts = []\n"
        "class _B(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.', 1)[0] in BLOCKED:\n"
        "            attempts.append(fullname)\n"
        "            raise ModuleNotFoundError(fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _B())\n"
        "import ariax_formers as afm\n"
        "assert 'patch_ipa_models' in afm.__all__\n"
        "assert 'patch_sparse_models' in afm.__all__\n"
        "assert not attempts, f'eager attempts: {attempts}'\n"
        "loaded = sorted(k for k in sys.modules if k.split('.', 1)[0] in BLOCKED)\n"
        "assert not loaded, f'eager loaded: {loaded}'\n"
        "print(json.dumps({'ok': True}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True
