# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Wave 14 Track W14-C (IPA & sparse-edge ops + Layer-2 plugins)."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import ipa_models, sparse_models
from ariax_formers.torch import ipa_ops, sparse_edge_ops

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _isolated_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = ""
    env["TPU_VISIBLE_CHIPS"] = ""
    py_root = str(REPO_ROOT / "python")
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != py_root]
    env["PYTHONPATH"] = os.pathsep.join([py_root, *parts])
    return env


def _random_so3(shape: tuple[int, ...], *, dtype: torch.dtype = torch.float64, gen: torch.Generator) -> torch.Tensor:
    mat = torch.randn((*shape, 3, 3), dtype=dtype, generator=gen)
    q, r = torch.linalg.qr(mat)
    sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    q = q * sign.unsqueeze(-2)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q_fixed = q.clone()
    q_fixed[..., :, 0] = q_fixed[..., :, 0] * flip.unsqueeze(-1)
    return q_fixed


def _manual_ipa_ref(
    q_s: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    rot: torch.Tensor,
    trans: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    pair_bias: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    logit_scale_scalar: float | None = None,
    logit_scale_point: float | None = None,
    logit_scale_pair: float | None = None,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    _, n, h, c_h = q_s.shape
    n_qp = q_pts.shape[-2]
    w_l = math.sqrt(1.0 / 3.0) if pair_bias is not None else math.sqrt(1.0 / 2.0)
    s_s = logit_scale_scalar if logit_scale_scalar is not None else w_l / math.sqrt(c_h)
    s_p = logit_scale_point if logit_scale_point is not None else (w_l * math.sqrt(2.0 / (9.0 * n_qp)) if n_qp > 0 else 0.0)
    s_b = logit_scale_pair if logit_scale_pair is not None else (w_l if pair_bias is not None else 0.0)
    w_h = F.softplus(head_weights) if raw_head_weights else head_weights

    logits = s_s * torch.einsum("bihc,bjhc->bijh", q_s, k_s)
    q_g = torch.einsum("bide,bihpe->bihpd", rot, q_pts) + trans[:, :, None, None, :]
    k_g = torch.einsum("bide,bihpe->bihpd", rot, k_pts) + trans[:, :, None, None, :]
    v_g = torch.einsum("bide,bihpe->bihpd", rot, v_pts) + trans[:, :, None, None, :]
    if n_qp > 0:
        diff = q_g.unsqueeze(2) - k_g.unsqueeze(1)
        sq = (diff * diff).sum(dim=(-1, -2))
        logits = logits - 0.5 * s_p * w_h.view(1, 1, 1, h) * sq
    if pair_bias is not None:
        logits = logits + s_b * pair_bias
    if mask is not None:
        if mask.ndim == 2:
            mb = (mask != 0)
            pm = (mb.unsqueeze(2) & mb.unsqueeze(1)).unsqueeze(-1)
        else:
            pm = (mask != 0).unsqueeze(-1)
        rv = pm.any(dim=2, keepdim=True)
        sl = torch.where(pm, logits, logits.new_full((), float("-inf")))
        sl = torch.where(rv, sl, logits.new_zeros(()))
        a = torch.softmax(sl, dim=2)
        a = torch.where(pm & rv, a, logits.new_zeros(()))
    else:
        a = torch.softmax(logits, dim=2)

    o_s = torch.einsum("bijh,bjhc->bihc", a, v_s)
    o_g = torch.einsum("bijh,bjhpd->bihpd", a, v_g)
    o_pl = torch.einsum("bide,bihpd->bihpe", rot, o_g - trans[:, :, None, None, :])
    if mask is not None:
        rq = pm.any(dim=2)
        o_pl = torch.where(rq.unsqueeze(-1).unsqueeze(-1), o_pl, o_pl.new_zeros(()))
    o_pn = torch.sqrt((o_pl * o_pl).sum(dim=-1) + eps)
    if mask is not None:
        o_pn = torch.where(rq.unsqueeze(-1), o_pn, o_pn.new_zeros(()))
    o_p = torch.einsum("bijh,bijc->bihc", a, z) if (z is not None and z.shape[-1] > 0) else None
    return o_s, o_pl, o_pn, o_p


def _assert_grad_match(a: torch.Tensor | None, b: torch.Tensor | None, *, atol: float = 1e-5, rtol: float = 1e-4) -> None:
    if a is None or b is None:
        assert a is b
        return
    assert torch.allclose(a, b, atol=atol, rtol=rtol), (
        f"max_abs={(a - b).abs().max().item():.3e} (atol={atol}, rtol={rtol})"
    )


# ---------------------------------------------------------------------------
# 1. Zero eager torch / jax / numpy import & zero CUDA probe tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mod_name", "rel_path"),
    [
        ("ariax_formers.torch.ipa_ops", "python/ariax_formers/torch/ipa_ops.py"),
        ("ariax_formers.torch.sparse_edge_ops", "python/ariax_formers/torch/sparse_edge_ops.py"),
        ("ariax_formers.plugins.ipa_models", "python/ariax_formers/plugins/ipa_models.py"),
        ("ariax_formers.plugins.sparse_models", "python/ariax_formers/plugins/sparse_models.py"),
    ],
)
def test_zero_eager_framework_imports(mod_name: str, rel_path: str):
    file_path = str(REPO_ROOT / rel_path)
    # Note: load target module directly with lightweight namespace parent packages so
    # pre-existing eager imports in torch/__init__.py (convert.py->torch) and
    # plugins/__init__.py (_af2_common.py->numpy), owned by Track W14-I, do not mask
    # whether our W14-C modules themselves eagerly import torch/jax/numpy.
    code = f"""
import ast, importlib.abc, importlib.util, json, pathlib, sys, types

BLOCKED = {{"jax", "jaxlib", "jax_metal", "libtpu", "torch", "numpy"}}
src_path = pathlib.Path({file_path!r})
tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
for node in tree.body:
    if isinstance(node, ast.Import):
        for a in node.names:
            assert a.name.split(".", 1)[0] not in BLOCKED, f"top-level import {{a.name}}"
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        assert node.module.split(".", 1)[0] not in BLOCKED, f"top-level from {{node.module}}"

attempts = []
class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())

# Stub parent packages (ariax_formers.torch / ariax_formers.plugins) with minimal API.
py_root = pathlib.Path({str(REPO_ROOT / "python")!r})
import ariax_formers  # must be completely lazy per hygiene suite
if {mod_name!r}.startswith("ariax_formers.torch."):
    pkg = types.ModuleType("ariax_formers.torch")
    pkg.__path__ = [str(py_root / "ariax_formers" / "torch")]
    sys.modules["ariax_formers.torch"] = pkg
elif {mod_name!r}.startswith("ariax_formers.plugins."):
    torch_pkg = types.ModuleType("ariax_formers.torch")
    torch_pkg.__path__ = [str(py_root / "ariax_formers" / "torch")]
    sys.modules["ariax_formers.torch"] = torch_pkg
    plugins_pkg = types.ModuleType("ariax_formers.plugins")
    plugins_pkg.__path__ = [str(py_root / "ariax_formers" / "plugins")]
    class _PatchResult:
        def __init__(self, target, active, reason="", patched_symbols=()):
            self.target, self.active, self.reason, self.patched_symbols = target, active, reason, patched_symbols
    class _UpstreamPlugin:
        def __init__(self):
            self._active = False
            self._patched_symbols = []
    plugins_pkg.PatchResult = _PatchResult
    plugins_pkg.UpstreamPlugin = _UpstreamPlugin
    plugins_pkg.check_plugin_backend_eligibility = lambda *a, **kw: None
    sys.modules["ariax_formers.plugins"] = plugins_pkg

spec = importlib.util.spec_from_file_location({mod_name!r}, src_path)
mod = importlib.util.module_from_spec(spec)
sys.modules[{mod_name!r}] = mod
spec.loader.exec_module(mod)
if hasattr(mod, "is_native_ipa_available"):
    assert mod.is_native_ipa_available() is False
if hasattr(mod, "is_native_sparse_edge_available"):
    assert mod.is_native_sparse_edge_available() is False
loaded = sorted(k for k in sys.modules if k.split(".", 1)[0] in BLOCKED)
assert not attempts, f"eager imports attempted: {{attempts}}"
assert not loaded, f"frameworks loaded: {{loaded}}"
print(json.dumps({{"ok": True}}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_isolated_env(),
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True


def test_availability_checks_never_touch_torch_cuda():
    py_root = str(REPO_ROOT / "python")
    code = f"""
import importlib.util, json, pathlib, sys, types

calls = []
fake_torch = types.ModuleType("torch")
class _ForbidCuda:
    def __getattr__(self, name):
        calls.append(f"torch.cuda.{{name}}")
        raise AssertionError(f"torch.cuda.{{name}} must not be accessed")
fake_torch.cuda = _ForbidCuda()
fake_ops = types.ModuleType("torch.ops")
fake_ops.ariax_formers = types.SimpleNamespace()
fake_torch.ops = fake_ops
sys.modules["torch"] = fake_torch

py_root = pathlib.Path({py_root!r})
pkg = types.ModuleType("ariax_formers.torch")
pkg.__path__ = [str(py_root / "ariax_formers" / "torch")]
sys.modules["ariax_formers.torch"] = pkg

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, py_root / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

ipa_ops = _load("ariax_formers.torch.ipa_ops", "ariax_formers/torch/ipa_ops.py")
se_ops = _load("ariax_formers.torch.sparse_edge_ops", "ariax_formers/torch/sparse_edge_ops.py")
assert ipa_ops.is_native_ipa_available() is False
assert se_ops.is_native_sparse_edge_available() is False
assert not calls, f"cuda accessed: {{calls}}"
print(json.dumps({{"ok": True}}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_isolated_env(),
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True


def test_native_op_feature_detection():
    # After W14-I registers torch.ops.ariax_formers.{ipa_*,edge_*}, feature
    # detection returns True when torch.ops.ariax_formers is loaded (without
    # touching CUDA); returns False when torch is absent in isolated check above.
    assert ipa_ops.is_native_ipa_available() is True
    assert sparse_edge_ops.is_native_sparse_edge_available() is True


# ---------------------------------------------------------------------------
# 2. IPA ops: gradcheck, reference parity, masking, SE(3) invariance, chunking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_pair", [True, False])
@pytest.mark.parametrize("raw_hw", [True, False])
@pytest.mark.parametrize("mask_mode", ["none", "1d", "2d_all_masked_row"])
def test_ipa_gradcheck_fp64(with_pair: bool, raw_hw: bool, mask_mode: str):
    gen = torch.Generator().manual_seed(1234)
    b, n, h, c_h, n_qp, n_vp, c_z = 2, 4, 3, 4, 2, 2, 4

    q_s = torch.randn(b, n, h, c_h, dtype=torch.float64, generator=gen, requires_grad=True)
    k_s = torch.randn(b, n, h, c_h, dtype=torch.float64, generator=gen, requires_grad=True)
    v_s = torch.randn(b, n, h, c_h, dtype=torch.float64, generator=gen, requires_grad=True)
    q_p = torch.randn(b, n, h, n_qp, 3, dtype=torch.float64, generator=gen, requires_grad=True)
    k_p = torch.randn(b, n, h, n_qp, 3, dtype=torch.float64, generator=gen, requires_grad=True)
    v_p = torch.randn(b, n, h, n_vp, 3, dtype=torch.float64, generator=gen, requires_grad=True)
    rot = _random_so3((b, n), dtype=torch.float64, gen=gen).detach().requires_grad_(True)
    trans = torch.randn(b, n, 3, dtype=torch.float64, generator=gen, requires_grad=True)
    hw_init = torch.randn(h, dtype=torch.float64, generator=gen) if raw_hw else torch.rand(h, dtype=torch.float64, generator=gen) + 0.2
    hw = hw_init.detach().requires_grad_(True)

    pb = torch.randn(b, n, n, h, dtype=torch.float64, generator=gen, requires_grad=True) if with_pair else None
    z = torch.randn(b, n, n, c_z, dtype=torch.float64, generator=gen, requires_grad=True) if with_pair else None

    mask = None
    if mask_mode == "1d":
        mask = torch.tensor([[True, True, True, False], [True, False, True, True]])
    elif mask_mode == "2d_all_masked_row":
        mask = torch.ones((b, n, n), dtype=torch.bool)
        mask[0, 2, :] = False  # all-masked query row
        mask[1, :, 1] = False

    if with_pair:
        def fn(qs, ks, vs, qp, kp, vp, r, t, w, b_t, z_t):
            os_, opl, opn, op = ipa_ops.invariant_point_attention(
                qs, ks, vs, qp, kp, vp, r, t, w,
                pair_bias=b_t, z=z_t, mask=mask, raw_head_weights=raw_hw, eps=1e-6,
            )
            return os_, opl, opn, op

        assert torch.autograd.gradcheck(
            fn, (q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw, pb, z), eps=1e-6, atol=1e-4, rtol=1e-3
        )
    else:
        def fn_nopair(qs, ks, vs, qp, kp, vp, r, t, w):
            os_, opl, opn, op = ipa_ops.invariant_point_attention(
                qs, ks, vs, qp, kp, vp, r, t, w,
                pair_bias=None, z=None, mask=mask, raw_head_weights=raw_hw, eps=1e-6,
            )
            assert op is None
            return os_, opl, opn

        assert torch.autograd.gradcheck(
            fn_nopair, (q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw), eps=1e-6, atol=1e-4, rtol=1e-3
        )


def test_ipa_cz32_parity_scales_chunking_and_se3_invariance(monkeypatch):
    gen = torch.Generator().manual_seed(7)
    b, n, h, c_h, n_qp, n_vp, c_z = 2, 6, 4, 8, 4, 4, 32

    q_s = torch.randn(b, n, h, c_h, dtype=torch.float32, generator=gen, requires_grad=True)
    k_s = torch.randn(b, n, h, c_h, dtype=torch.float32, generator=gen, requires_grad=True)
    v_s = torch.randn(b, n, h, c_h, dtype=torch.float32, generator=gen, requires_grad=True)
    q_p = torch.randn(b, n, h, n_qp, 3, dtype=torch.float32, generator=gen, requires_grad=True)
    k_p = torch.randn(b, n, h, n_qp, 3, dtype=torch.float32, generator=gen, requires_grad=True)
    v_p = torch.randn(b, n, h, n_vp, 3, dtype=torch.float32, generator=gen, requires_grad=True)
    rot = _random_so3((b, n), dtype=torch.float32, gen=gen).detach().requires_grad_(True)
    trans = torch.randn(b, n, 3, dtype=torch.float32, generator=gen, requires_grad=True)
    hw = torch.randn(h, dtype=torch.float32, generator=gen, requires_grad=True)
    pb = torch.randn(b, n, n, h, dtype=torch.float32, generator=gen, requires_grad=True)
    z = torch.randn(b, n, n, c_z, dtype=torch.float32, generator=gen, requires_grad=True)

    # Custom scale overrides matching Genie-3 / non-AF2 variants.
    scales = dict(logit_scale_scalar=0.25, logit_scale_point=0.4, logit_scale_pair=0.8, raw_head_weights=True, eps=1e-8)

    # Force chunked squared-distance codepath too.
    monkeypatch.setattr(ipa_ops, "_MAX_DIST_CHUNK_ELEMS", 64)
    out = ipa_ops.invariant_point_attention(
        q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw, pair_bias=pb, z=z, **scales
    )
    fwd_out = ipa_ops.ipa_fwd(
        q_s.detach(), k_s.detach(), v_s.detach(), q_p.detach(), k_p.detach(), v_p.detach(),
        rot.detach(), trans.detach(), hw.detach(), pair_bias=pb.detach(), z=z.detach(), **scales,
    )
    ref_inputs = [t.detach().clone().requires_grad_(True) for t in (q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw, pb, z)]
    ref = _manual_ipa_ref(
        ref_inputs[0], ref_inputs[1], ref_inputs[2], ref_inputs[3], ref_inputs[4], ref_inputs[5],
        ref_inputs[6], ref_inputs[7], ref_inputs[8], pair_bias=ref_inputs[9], z=ref_inputs[10], **scales,
    )
    for o_t, f_t, r_t in zip(out, fwd_out, ref):
        assert torch.allclose(o_t, r_t, atol=1e-5, rtol=1e-5)
        assert torch.allclose(f_t, r_t, atol=1e-5, rtol=1e-5)

    w_grads = [torch.randn_like(o_t, generator=gen) for o_t in out]
    loss = sum((o_t * g_t).sum() for o_t, g_t in zip(out, w_grads))
    ref_loss = sum((r_t * g_t).sum() for r_t, g_t in zip(ref, w_grads))
    loss.backward()
    ref_loss.backward()
    for actual_t, ref_t in zip((q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw, pb, z), ref_inputs):
        _assert_grad_match(actual_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4)

    # SE(3) invariance under random rotation + large translation (1000, -500, 750).
    # In IEEE-754 float32, 1 ULP at 1000.0 is 1.22e-4, so ~2e-4 is <2 ULPs.
    r0 = _random_so3((1, 1), dtype=torch.float32, gen=gen)
    t0 = torch.tensor([[[1000.0, -500.0, 750.0]]], dtype=torch.float32)
    rot_tf = torch.matmul(r0, rot.detach())
    trans_tf = torch.einsum("bij,bnj->bni", r0.squeeze(1).expand(b, 3, 3), trans.detach()) + t0
    out_tf = ipa_ops.ipa_fwd(
        q_s.detach(), k_s.detach(), v_s.detach(), q_p.detach(), k_p.detach(), v_p.detach(),
        rot_tf, trans_tf, hw.detach(), pair_bias=pb.detach(), z=z.detach(), **scales,
    )
    for base_t, tf_t in zip(fwd_out, out_tf):
        assert torch.allclose(base_t, tf_t, atol=5e-4, rtol=2e-4), (
            f"SE(3) drift max_abs={(base_t - tf_t).abs().max().item():.3e}"
        )

    # Exact FP64 SE(3) invariance (<1e-11) with genuinely orthonormal FP64 SO(3) matrices.
    r0_64 = _random_so3((1, 1), dtype=torch.float64, gen=gen)
    t0_64 = t0.to(torch.float64)
    rot_64 = _random_so3((b, n), dtype=torch.float64, gen=gen)
    trans_64 = trans.detach().to(torch.float64)
    out_64 = ipa_ops.ipa_fwd(
        q_s.detach().double(), k_s.detach().double(), v_s.detach().double(),
        q_p.detach().double(), k_p.detach().double(), v_p.detach().double(),
        rot_64, trans_64, hw.detach().double(), pair_bias=pb.detach().double(), z=z.detach().double(), **scales,
    )
    out_64_tf = ipa_ops.ipa_fwd(
        q_s.detach().double(), k_s.detach().double(), v_s.detach().double(),
        q_p.detach().double(), k_p.detach().double(), v_p.detach().double(),
        torch.matmul(r0_64, rot_64),
        torch.einsum("bij,bnj->bni", r0_64.squeeze(1).expand(b, 3, 3), trans_64) + t0_64,
        hw.detach().double(), pair_bias=pb.detach().double(), z=z.detach().double(), **scales,
    )
    for base_t, tf_t in zip(out_64, out_64_tf):
        assert torch.allclose(base_t, tf_t, atol=1e-11, rtol=1e-11)


def test_ipa_empty_and_zero_qk_points_and_all_masked_nan_free():
    # Empty N=0
    out_empty = ipa_ops.invariant_point_attention(
        torch.zeros(2, 0, 2, 4, requires_grad=True),
        torch.zeros(2, 0, 2, 4, requires_grad=True),
        torch.zeros(2, 0, 2, 4, requires_grad=True),
        torch.zeros(2, 0, 2, 2, 3, requires_grad=True),
        torch.zeros(2, 0, 2, 2, 3, requires_grad=True),
        torch.zeros(2, 0, 2, 2, 3, requires_grad=True),
        torch.zeros(2, 0, 3, 3, requires_grad=True),
        torch.zeros(2, 0, 3, requires_grad=True),
        torch.zeros(2, requires_grad=True),
        z=torch.zeros(2, 0, 0, 8, requires_grad=True),
    )
    assert out_empty[0].shape == (2, 0, 2, 4)
    assert out_empty[3].shape == (2, 0, 2, 8)

    # All-masked query row produces exact zero and finite zero grads.
    gen = torch.Generator().manual_seed(99)
    q_s = torch.randn(1, 3, 2, 4, generator=gen, requires_grad=True)
    k_s = torch.randn(1, 3, 2, 4, generator=gen, requires_grad=True)
    v_s = torch.randn(1, 3, 2, 4, generator=gen, requires_grad=True)
    q_p = torch.randn(1, 3, 2, 0, 3, generator=gen, requires_grad=True)
    k_p = torch.randn(1, 3, 2, 0, 3, generator=gen, requires_grad=True)
    v_p = torch.randn(1, 3, 2, 2, 3, generator=gen, requires_grad=True)
    rot = _random_so3((1, 3), dtype=torch.float32, gen=gen).detach().requires_grad_(True)
    trans = torch.randn(1, 3, 3, generator=gen, requires_grad=True)
    hw = torch.randn(2, generator=gen, requires_grad=True)
    mask = torch.tensor([[True, False, True]])

    os_, opl, opn, op = ipa_ops.invariant_point_attention(
        q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw, mask=mask
    )
    assert op is None
    assert torch.equal(os_[0, 1], torch.zeros_like(os_[0, 1]))
    assert torch.equal(opl[0, 1], torch.zeros_like(opl[0, 1]))
    assert torch.equal(opn[0, 1], torch.zeros_like(opn[0, 1]))
    (os_.sum() + opl.sum() + opn.sum()).backward()
    for t in (q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw):
        assert torch.isfinite(t.grad).all()


# ---------------------------------------------------------------------------
# 3. Sparse-edge ops: edge_knn_build, edge_attention, edge_message_reduce
# ---------------------------------------------------------------------------


def test_edge_knn_build_self_cross_padding_and_nan_safety():
    gen = torch.Generator().manual_seed(321)
    # Self-kNN with NaN atom.
    coords = torch.randn(2, 10, 3, dtype=torch.float32, generator=gen) * 6.0
    coords[0, 3, 1] = float("nan")
    coords[1, 7, 0] = float("inf")
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 9] = False

    idx, dist, nm, rbf, uvec = sparse_edge_ops.edge_knn_build(
        coords, None, mask_q=mask, k=4, exclude_self=True, num_rbf=16, rbf_min=2.0, rbf_max=22.0, compute_unit_vec=True
    )
    assert idx.shape == (2, 10, 4)
    assert dist.shape == (2, 10, 4)
    assert nm.shape == (2, 10, 4)
    assert rbf.shape == (2, 10, 4, 16)
    assert uvec.shape == (2, 10, 4, 3)
    assert torch.isfinite(dist).all()
    assert torch.isfinite(rbf).all()
    assert torch.isfinite(uvec).all()
    # Invalid query rows must have all-false mask and zero features.
    assert not nm[0, 3].any()
    assert not nm[0, 9].any()
    assert not nm[1, 7].any()
    # NaN/Inf/masked atoms must never appear as valid neighbors of valid rows.
    assert ((idx[0, :3] != 3) & (idx[0, :3] != 9)).all()
    assert (idx[1, :7] != 7).all()
    # Self excluded for all valid rows.
    for i in range(10):
        if nm[0, i].any():
            assert (idx[0, i, nm[0, i]] != i).all()
    # Unit vector norm == 1 for valid non-overlapping pairs.
    valid_uvec = uvec[nm]
    assert torch.allclose(valid_uvec.norm(dim=-1), torch.ones(valid_uvec.shape[0]), atol=1e-4)

    # Cross-kNN (N_q != N_k) and k > N_k padding.
    cq = torch.randn(2, 7, 3, generator=gen) * 5.0
    ck = torch.randn(2, 3, 3, generator=gen) * 5.0
    idx_c, dist_c, nm_c, rbf_c, uvec_c = sparse_edge_ops.edge_knn_build(
        cq, ck, k=5, exclude_self=True, num_rbf=8, compute_unit_vec=False
    )
    assert idx_c.shape == (2, 7, 5)
    assert uvec_c is None
    assert nm_c[:, :, :3].all()
    assert not nm_c[:, :, 3:].any()
    assert torch.equal(idx_c[:, :, 3:], torch.zeros_like(idx_c[:, :, 3:]))
    assert torch.equal(rbf_c[:, :, 3:], torch.zeros_like(rbf_c[:, :, 3:]))
    # Verify exact distance sorting against cdist.
    cd = torch.cdist(cq, ck)
    top_d, top_i = torch.topk(cd, k=3, dim=-1, largest=False)
    assert torch.allclose(dist_c[:, :, :3], top_d, atol=1e-5)
    assert torch.equal(idx_c[:, :, :3], top_i)


@pytest.mark.parametrize("with_bias", [True, False])
def test_edge_attention_gradcheck_and_all_masked_row(with_bias: bool):
    gen = torch.Generator().manual_seed(42)
    b, n_q, n_k, k_nbr, h, d = 2, 5, 6, 8, 3, 4

    q = torch.randn(b, n_q, h, d, dtype=torch.float64, generator=gen, requires_grad=True)
    k = torch.randn(b, n_k, h, d, dtype=torch.float64, generator=gen, requires_grad=True)
    v = torch.randn(b, n_k, h, d, dtype=torch.float64, generator=gen, requires_grad=True)
    nbr_idx = torch.randint(0, n_k, (b, n_q, k_nbr), generator=gen)
    nbr_idx[0, 2, 0] = -1  # negative sentinel
    nbr_idx[1, 4, 3] = n_k + 2  # OOB sentinel
    nbr_mask = torch.rand(b, n_q, k_nbr, generator=gen) > 0.25
    nbr_mask[0, 1, :] = False  # all-masked query row
    nbr_mask[1, 0, 0] = True  # ensure row 0 has at least one valid entry

    if with_bias:
        bias = torch.randn(b, n_q, k_nbr, h, dtype=torch.float64, generator=gen, requires_grad=True)
        def fn(q_, k_, v_, b_):
            return sparse_edge_ops.edge_attention(q_, k_, v_, nbr_idx, edge_bias=b_, nbr_mask=nbr_mask)
        assert torch.autograd.gradcheck(fn, (q, k, v, bias), eps=1e-6, atol=1e-4, rtol=1e-3)
        out = fn(q, k, v, bias)
    else:
        def fn(q_, k_, v_):
            return sparse_edge_ops.edge_attention(q_, k_, v_, nbr_idx, nbr_mask=nbr_mask)
        assert torch.autograd.gradcheck(fn, (q, k, v), eps=1e-6, atol=1e-4, rtol=1e-3)
        out = fn(q, k, v)

    assert torch.equal(out[0, 1], torch.zeros_like(out[0, 1]))
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("reduce_op", ["sum", "mean", "max"])
@pytest.mark.parametrize("gate_mode", ["none", "linear_chan", "sigmoid_scalar"])
def test_edge_message_reduce_gradcheck_and_masked_rows(reduce_op: str, gate_mode: str):
    gen = torch.Generator().manual_seed(77)
    b, n_q, n_k, k_nbr, c = 2, 5, 6, 4, 3

    src = torch.randn(b, n_k, c, dtype=torch.float64, generator=gen, requires_grad=True)
    ef = torch.randn(b, n_q, k_nbr, c, dtype=torch.float64, generator=gen, requires_grad=True)
    nbr_idx = torch.randint(0, n_k, (b, n_q, k_nbr), generator=gen)
    nbr_idx[0, 0, 2] = -1  # sentinel
    nbr_mask = torch.rand(b, n_q, k_nbr, generator=gen) > 0.2
    nbr_mask[0, 3, :] = False  # all-masked row
    nbr_mask[1, 0, 0] = True

    if gate_mode == "none":
        def fn(s_, e_):
            return sparse_edge_ops.edge_message_reduce(
                s_, nbr_idx, edge_feat=e_, nbr_mask=nbr_mask, reduce_op=reduce_op
            )
        assert torch.autograd.gradcheck(fn, (src, ef), eps=1e-6, atol=1e-4, rtol=1e-3)
        out = fn(src, ef)
    elif gate_mode == "linear_chan":
        gate = torch.randn(b, n_q, k_nbr, c, dtype=torch.float64, generator=gen, requires_grad=True)
        def fn(s_, e_, g_):
            return sparse_edge_ops.edge_message_reduce(
                s_, nbr_idx, edge_feat=e_, gate=g_, gate_sigmoid=False, nbr_mask=nbr_mask, reduce_op=reduce_op
            )
        assert torch.autograd.gradcheck(fn, (src, ef, gate), eps=1e-6, atol=1e-4, rtol=1e-3)
        out = fn(src, ef, gate)
    else:
        gate = torch.randn(b, n_q, k_nbr, dtype=torch.float64, generator=gen, requires_grad=True)
        def fn(s_, e_, g_):
            return sparse_edge_ops.edge_message_reduce(
                s_, nbr_idx, edge_feat=e_, gate=g_, gate_sigmoid=True, nbr_mask=nbr_mask, reduce_op=reduce_op
            )
        assert torch.autograd.gradcheck(fn, (src, ef, gate), eps=1e-6, atol=1e-4, rtol=1e-3)
        out = fn(src, ef, gate)

    assert torch.equal(out[0, 3], torch.zeros_like(out[0, 3]))
    assert torch.isfinite(out).all()


def test_edge_message_reduce_max_tie_lowest_slot():
    src = torch.tensor([[[2.0, 5.0], [2.0, 1.0]]], requires_grad=True)
    idx = torch.tensor([[[0, 1]]])
    out = sparse_edge_ops.edge_message_reduce(src, idx, reduce_op="max")
    assert torch.equal(out, torch.tensor([[[2.0, 5.0]]]))
    out.sum().backward()
    # Matches CUDA lowest-slot argmax tie-breaking.
    assert torch.allclose(src.grad, torch.tensor([[[1.0, 1.0], [0.0, 0.0]]]))


# ---------------------------------------------------------------------------
# 4. Mock upstream modules: OpenFold IPA, BioEmu SAAttention, IgFold IPA,
#    LigandMPNN ProteinFeaturesLigand + EncLayer/DecLayer, RF3/ProMera-2 Attn
# ---------------------------------------------------------------------------


class _MockRots:
    def __init__(self, rot_mats: torch.Tensor):
        self._rot_mats = rot_mats

    def get_rot_mats(self) -> torch.Tensor:
        return self._rot_mats


class _MockRigid:
    def __init__(self, rot_mats: torch.Tensor, trans: torch.Tensor):
        self._rots = _MockRots(rot_mats)
        self._trans = trans

    def get_rots(self) -> _MockRots:
        return self._rots

    def get_trans(self) -> torch.Tensor:
        return self._trans


class _MockOpenFoldIPA(nn.Module):
    def __init__(self, c_s: int = 24, c_z: int = 12, c_hidden: int = 8, no_heads: int = 3, no_qk_points: int = 2, no_v_points: int = 2):
        super().__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.eps = 1e-8
        self.call_count = 0

        self.linear_q = nn.Linear(c_s, no_heads * c_hidden)
        self.linear_kv = nn.Linear(c_s, 2 * no_heads * c_hidden)
        self.linear_q_points = nn.Linear(c_s, no_heads * no_qk_points * 3)
        self.linear_kv_points = nn.Linear(c_s, no_heads * (no_qk_points + no_v_points) * 3)
        self.linear_b = nn.Linear(c_z, no_heads)
        self.head_weights = nn.Parameter(torch.zeros(no_heads))
        self.linear_out = nn.Linear(no_heads * (c_hidden + 4 * no_v_points + c_z), c_s)

    def forward(self, s, z, r, mask=None, inplace_safe=False, _offload_inference=False):
        del inplace_safe, _offload_inference
        self.call_count += 1
        b, n, _ = s.shape
        h, c_h, qp, vp = self.no_heads, self.c_hidden, self.no_qk_points, self.no_v_points
        rot = r.get_rots().get_rot_mats() if hasattr(r, "get_rots") else r[0]
        trans = r.get_trans() if hasattr(r, "get_trans") else r[1]
        q = self.linear_q(s).view(b, n, h, c_h)
        k, v = torch.split(self.linear_kv(s).view(b, n, h, 2 * c_h), c_h, dim=-1)
        q_raw = self.linear_q_points(s)
        q_pts = torch.stack(torch.split(q_raw, q_raw.shape[-1] // 3, dim=-1), dim=-1).view(b, n, h, qp, 3)
        kv_raw = self.linear_kv_points(s)
        kv_pts = torch.stack(torch.split(kv_raw, kv_raw.shape[-1] // 3, dim=-1), dim=-1).view(b, n, h, qp + vp, 3)
        k_pts, v_pts = torch.split(kv_pts, [qp, vp], dim=-2)
        pb = self.linear_b(z)
        o_s, o_pl, o_pn, o_p = _manual_ipa_ref(
            q, k, v, q_pts, k_pts, v_pts, rot, trans, self.head_weights,
            pair_bias=pb, z=z, mask=mask, raw_head_weights=True, eps=self.eps,
        )
        cat = torch.cat((o_s.reshape(b, n, -1), *[x.reshape(b, n, -1) for x in torch.unbind(o_pl, dim=-1)], o_pn.reshape(b, n, -1), o_p.reshape(b, n, -1)), dim=-1)
        return self.linear_out(cat)


class _MockBioEmuSAAttention(nn.Module):
    def __init__(self, c_s: int = 16, c_hidden: int = 4, no_heads: int = 3, no_qk_points: int = 2, no_v_points: int = 2):
        super().__init__()
        self.no_heads = no_heads
        self.c_hidden = c_hidden
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.eps = 1e-8
        self.call_count = 0

        self.linear_q = nn.Linear(c_s, no_heads * c_hidden)
        self.linear_k = nn.Linear(c_s, no_heads * c_hidden)
        self.linear_v = nn.Linear(c_s, no_heads * c_hidden)
        self.linear_q_points = nn.Linear(c_s, no_heads * no_qk_points * 3)
        self.linear_k_points = nn.Linear(c_s, no_heads * no_qk_points * 3)
        self.linear_v_points = nn.Linear(c_s, no_heads * no_v_points * 3)
        self.head_weights = nn.Parameter(torch.zeros(no_heads))
        self.linear_out = nn.Linear(no_heads * (c_hidden + 4 * no_v_points), c_s)

    def forward(self, s, r, mask=None):
        self.call_count += 1
        b, n, _ = s.shape
        h, c_h, qp, vp = self.no_heads, self.c_hidden, self.no_qk_points, self.no_v_points
        rot, trans = r
        q = self.linear_q(s).view(b, n, h, c_h)
        k = self.linear_k(s).view(b, n, h, c_h)
        v = self.linear_v(s).view(b, n, h, c_h)
        q_pts = self.linear_q_points(s).view(b, n, h, qp, 3)
        k_pts = self.linear_k_points(s).view(b, n, h, qp, 3)
        v_pts = self.linear_v_points(s).view(b, n, h, vp, 3)
        o_s, o_pl, o_pn, _ = _manual_ipa_ref(
            q, k, v, q_pts, k_pts, v_pts, rot, trans, self.head_weights,
            pair_bias=None, z=None, mask=mask, raw_head_weights=True, eps=self.eps,
        )
        cat = torch.cat((o_s.reshape(b, n, -1), *[x.reshape(b, n, -1) for x in torch.unbind(o_pl, dim=-1)], o_pn.reshape(b, n, -1)), dim=-1)
        return self.linear_out(cat)


class _MockIgFoldIPA(nn.Module):
    def __init__(self, c_s: int = 16, c_hidden: int = 4, num_heads: int = 2, n_qp: int = 2, n_vp: int = 2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = c_hidden
        self.no_qk_points = n_qp
        self.no_v_points = n_vp
        self.eps = 1e-8
        self.to_q = nn.Linear(c_s, num_heads * c_hidden)
        self.to_kv = nn.Linear(c_s, 2 * num_heads * c_hidden)
        self.to_q_points = nn.Linear(c_s, num_heads * n_qp * 3)
        self.to_kv_points = nn.Linear(c_s, num_heads * (n_qp + n_vp) * 3)
        self.point_weights = nn.Parameter(torch.zeros(num_heads))
        self.to_out = nn.Linear(num_heads * (c_hidden + 4 * n_vp), c_s)

    def forward(self, s, r, mask=None):
        b, n, _ = s.shape
        h, c_h, qp, vp = self.num_heads, self.head_dim, self.no_qk_points, self.no_v_points
        rot, trans = r
        q = self.to_q(s).view(b, n, h, c_h)
        k, v = torch.split(self.to_kv(s).view(b, n, h, 2 * c_h), c_h, dim=-1)
        q_pts = self.to_q_points(s).view(b, n, h, qp, 3)
        k_pts, v_pts = torch.split(self.to_kv_points(s).view(b, n, h, qp + vp, 3), [qp, vp], dim=-2)
        o_s, o_pl, o_pn, _ = _manual_ipa_ref(
            q, k, v, q_pts, k_pts, v_pts, rot, trans, self.point_weights,
            pair_bias=None, z=None, mask=mask, raw_head_weights=True, eps=self.eps,
        )
        cat = torch.cat((o_s.reshape(b, n, -1), *[x.reshape(b, n, -1) for x in torch.unbind(o_pl, dim=-1)], o_pn.reshape(b, n, -1)), dim=-1)
        return self.to_out(cat)


class _MockProteinFeaturesLigand(nn.Module):
    def __init__(self, top_k: int = 4, num_rbf: int = 8):
        super().__init__()
        self.top_k = top_k
        self.num_rbf = num_rbf
        self.rbf_min = 2.0
        self.rbf_max = 22.0
        self.orig_dist_calls = 0
        self.orig_cross_calls = 0

    def _dist(self, X, mask, eps=1e-6):
        self.orig_dist_calls += 1
        m2 = mask.unsqueeze(1) * mask.unsqueeze(2)
        dx = X.unsqueeze(1) - X.unsqueeze(2)
        d = m2 * torch.sqrt((dx * dx).sum(dim=-1) + eps)
        d_max, _ = d.max(dim=-1, keepdim=True)
        d_adj = d + (1.0 - m2) * d_max
        return torch.topk(d_adj, min(self.top_k, X.shape[1]), dim=-1, largest=False)

    def cross_knn(self, coords_q, coords_k, mask_q=None, mask_k=None):
        self.orig_cross_calls += 1
        return sparse_edge_ops.edge_knn_build(
            coords_q, coords_k, mask_q=mask_q, mask_k=mask_k,
            k=self.top_k, exclude_self=False, num_rbf=self.num_rbf,
            rbf_min=self.rbf_min, rbf_max=self.rbf_max,
        )


def _cat_neighbors_nodes(h_nodes: torch.Tensor, h_neighbors: torch.Tensor, e_idx: torch.Tensor) -> torch.Tensor:
    idx_flat = e_idx.reshape(e_idx.shape[0], -1, 1).expand(-1, -1, h_nodes.shape[-1])
    h_nn = torch.gather(h_nodes, 1, idx_flat).reshape(e_idx.shape[0], e_idx.shape[1], e_idx.shape[2], h_nodes.shape[-1])
    return torch.cat((h_neighbors, h_nn), dim=-1)


class _MockEncLayer(nn.Module):
    def __init__(self, c: int = 12, scale: float = 30.0):
        super().__init__()
        self.scale = scale
        self.W1 = nn.Linear(3 * c, c)
        self.W2 = nn.Linear(c, c)
        self.W3 = nn.Linear(c, c)
        self.W11 = nn.Linear(3 * c, c)
        self.W12 = nn.Linear(c, c)
        self.W13 = nn.Linear(c, c)
        self.norm1 = nn.LayerNorm(c)
        self.norm2 = nn.LayerNorm(c)
        self.norm3 = nn.LayerNorm(c)
        self.dense = nn.Sequential(nn.Linear(c, c * 2), nn.GELU(), nn.Linear(c * 2, c))
        self.act = nn.GELU()
        self.call_count = 0

    def forward(self, h_V, h_E, E_idx, mask_V=None, mask_attend=None):
        self.call_count += 1
        h_ev = _cat_neighbors_nodes(h_V, h_E, E_idx)
        h_ev = torch.cat((h_V.unsqueeze(-2).expand(-1, -1, h_ev.shape[-2], -1), h_ev), dim=-1)
        h_msg = self.W3(self.act(self.W2(self.act(self.W1(h_ev)))))
        if mask_attend is not None:
            h_msg = mask_attend.unsqueeze(-1).to(h_msg.dtype) * h_msg
        dh = h_msg.sum(dim=-2) / self.scale
        h_V = self.norm1(h_V + dh)
        h_V = self.norm2(h_V + self.dense(h_V))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1).to(h_V.dtype) * h_V
        h_ev = _cat_neighbors_nodes(h_V, h_E, E_idx)
        h_ev = torch.cat((h_V.unsqueeze(-2).expand(-1, -1, h_ev.shape[-2], -1), h_ev), dim=-1)
        h_e_msg = self.W13(self.act(self.W12(self.act(self.W11(h_ev)))))
        h_E = self.norm3(h_E + h_e_msg)
        return h_V, h_E


class _MockDecLayer(nn.Module):
    def __init__(self, c: int = 12, scale: float = 30.0):
        super().__init__()
        self.scale = scale
        self.W1 = nn.Linear(2 * c, c)
        self.W2 = nn.Linear(c, c)
        self.W3 = nn.Linear(c, c)
        self.norm1 = nn.LayerNorm(c)
        self.norm2 = nn.LayerNorm(c)
        self.dense = nn.Sequential(nn.Linear(c, c * 2), nn.GELU(), nn.Linear(c * 2, c))
        self.act = nn.GELU()

    def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
        h_ev = torch.cat((h_V.unsqueeze(-2).expand(-1, -1, h_E.shape[-2], -1), h_E), dim=-1)
        h_msg = self.W3(self.act(self.W2(self.act(self.W1(h_ev)))))
        if mask_attend is not None:
            h_msg = mask_attend.unsqueeze(-1).to(h_msg.dtype) * h_msg
        h_V = self.norm1(h_V + h_msg.sum(dim=-2) / self.scale)
        h_V = self.norm2(h_V + self.dense(h_V))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1).to(h_V.dtype) * h_V
        return h_V


class _MockSparseKNNAttn(nn.Module):
    def __init__(self, d_model: int = 12, num_heads: int = 3):
        super().__init__()
        self.num_heads = num_heads
        self.scale = 1.0 / math.sqrt(d_model // num_heads)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.call_count = 0

    def forward(self, x, nbr_idx, edge_bias=None, nbr_mask=None):
        self.call_count += 1
        b, n, dm = x.shape
        h = self.num_heads
        d = dm // h
        k_nbr = nbr_idx.shape[-1]
        q = self.q_proj(x).view(b, n, h, d)
        k = self.k_proj(x).view(b, n, h, d)
        v = self.v_proj(x).view(b, n, h, d)
        idx_f = nbr_idx.reshape(b, n * k_nbr, 1).expand(b, n * k_nbr, h * d)
        kn = torch.gather(k.reshape(b, n, h * d), 1, idx_f).view(b, n, k_nbr, h, d)
        vn = torch.gather(v.reshape(b, n, h * d), 1, idx_f).view(b, n, k_nbr, h, d)
        logits = self.scale * (q.unsqueeze(2) * kn).sum(dim=-1)
        if edge_bias is not None:
            logits = logits + edge_bias
        if nbr_mask is not None:
            m = (nbr_mask != 0).unsqueeze(-1)
            logits = logits.masked_fill(~m, float("-inf"))
        a = torch.softmax(logits, dim=2)
        out = (a.unsqueeze(-1) * vn).sum(dim=2).reshape(b, n, dm)
        return self.out_proj(out)


def test_ipa_models_parity_openfold_bioemu_igfold_and_deepcopy():
    torch.manual_seed(11)
    gen = torch.Generator().manual_seed(11)
    b, n = 2, 5
    rot = _random_so3((b, n), dtype=torch.float32, gen=gen)
    trans = torch.randn(b, n, 3, generator=gen)
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0, 1.0]])

    # 1. OpenFold / Genie-3 / RFDiffusion / ImmuneBuilder
    of_mod = _MockOpenFoldIPA()
    assert ipa_models.detect_ipa_dialect(of_mod) == "openfold"
    s = torch.randn(b, n, 24, generator=gen, requires_grad=True)
    z = torch.randn(b, n, n, 12, generator=gen, requires_grad=True)
    rigid = _MockRigid(rot.clone().requires_grad_(True), trans.clone().requires_grad_(True))
    y_stock = of_mod(s, z, rigid, mask=mask)
    y_stock.sum().backward()
    stock_grads = [s.grad.clone(), z.grad.clone(), of_mod.linear_out.weight.grad.clone(), of_mod.head_weights.grad.clone()]
    assert of_mod.call_count == 1

    of_mod.zero_grad()
    s2 = s.detach().clone().requires_grad_(True)
    z2 = z.detach().clone().requires_grad_(True)
    r2 = _MockRigid(rot.clone().requires_grad_(True), trans.clone().requires_grad_(True))
    res = ipa_models.patch_ipa_module(of_mod)
    assert res.active is True
    try:
        y_pat = of_mod(s2, z2, r2, mask=mask)
        assert of_mod.call_count == 1  # accelerated path bypassed orig_fn
        assert torch.allclose(y_pat, y_stock.detach(), atol=1e-5, rtol=1e-5)
        y_pat.sum().backward()
        _assert_grad_match(s2.grad, stock_grads[0], atol=1e-4, rtol=1e-4)
        _assert_grad_match(z2.grad, stock_grads[1], atol=1e-4, rtol=1e-4)
        _assert_grad_match(of_mod.linear_out.weight.grad, stock_grads[2], atol=1e-4, rtol=1e-4)
        _assert_grad_match(of_mod.head_weights.grad, stock_grads[3], atol=1e-4, rtol=1e-4)

        # deepcopy on patched instance executes copied weights cleanly
        of_copy = copy.deepcopy(of_mod)
        assert torch.allclose(of_copy(s.detach(), z.detach(), (rot, trans), mask=mask), y_stock.detach(), atol=1e-5)

        # Fail-open on unknown kwarg & bad frame without double execution
        with pytest.raises(TypeError, match="unknown_flag"):
            of_mod(s.detach(), z.detach(), (rot, trans), mask=mask, unknown_flag=True)
        # orig_fn was NOT incremented because Python rejected the kwarg on entry; verify bad frame hits orig_fn once:
        with pytest.raises((TypeError, IndexError, ValueError)):
            of_mod(s.detach(), z.detach(), "not_a_frame", mask=mask)
        assert of_mod.call_count == 2
    finally:
        ipa_models.unpatch_ipa_module(of_mod)
    of_mod(s.detach(), z.detach(), (rot, trans), mask=mask)
    assert of_mod.call_count == 3

    # 2. BioEmu SAAttention (pair-free)
    be_mod = _MockBioEmuSAAttention()
    assert ipa_models.detect_ipa_dialect(be_mod) == "bioemu"
    sb = torch.randn(b, n, 16, generator=gen, requires_grad=True)
    yb_stock = be_mod(sb, (rot, trans), mask=mask)
    yb_stock.sum().backward()
    gb_stock = (sb.grad.clone(), be_mod.head_weights.grad.clone())
    be_mod.zero_grad()
    sb2 = sb.detach().clone().requires_grad_(True)
    assert ipa_models.patch_ipa_module(be_mod).active is True
    try:
        yb_pat = be_mod(sb2, (rot, trans), mask=mask)
        assert be_mod.call_count == 1
        assert torch.allclose(yb_pat, yb_stock.detach(), atol=1e-5, rtol=1e-5)
        yb_pat.sum().backward()
        _assert_grad_match(sb2.grad, gb_stock[0], atol=1e-4, rtol=1e-4)
        _assert_grad_match(be_mod.head_weights.grad, gb_stock[1], atol=1e-4, rtol=1e-4)
    finally:
        ipa_models.unpatch_ipa_module(be_mod)

    # 3. IgFold / Frame2Seq IPA
    ig_mod = _MockIgFoldIPA()
    assert ipa_models.detect_ipa_dialect(ig_mod) == "igfold"
    si = torch.randn(b, n, 16, generator=gen, requires_grad=True)
    yi_stock = ig_mod(si, (rot, trans), mask=mask)
    yi_stock.sum().backward()
    gi_stock = (si.grad.clone(), ig_mod.point_weights.grad.clone())
    ig_mod.zero_grad()
    si2 = si.detach().clone().requires_grad_(True)
    assert ipa_models.patch_ipa_module(ig_mod).active is True
    try:
        yi_pat = ig_mod(si2, (rot, trans), mask=mask)
        assert torch.allclose(yi_pat, yi_stock.detach(), atol=1e-5, rtol=1e-5)
        yi_pat.sum().backward()
        _assert_grad_match(si2.grad, gi_stock[0], atol=1e-4, rtol=1e-4)
        _assert_grad_match(ig_mod.point_weights.grad, gi_stock[1], atol=1e-4, rtol=1e-4)
    finally:
        ipa_models.unpatch_ipa_module(ig_mod)


def test_sparse_models_parity_ligandmpnn_and_rf3_attn():
    torch.manual_seed(23)
    gen = torch.Generator().manual_seed(23)
    b, n, k_nbr, c = 2, 6, 4, 12

    # 1. ProteinFeaturesLigand (_dist + cross_knn)
    feat = _MockProteinFeaturesLigand(top_k=4, num_rbf=8)
    assert sparse_models.detect_sparse_dialect(feat) == "ligandmpnn_features"
    x_prot = torch.randn(b, n, 3, generator=gen) * 5.0
    x_lig = torch.randn(b, 9, 3, generator=gen) * 5.0
    m_prot = torch.ones(b, n)
    d_stock, idx_stock = feat._dist(x_prot, m_prot)
    ck_stock = feat.cross_knn(x_prot, x_lig)
    assert feat.orig_dist_calls == 1 and feat.orig_cross_calls == 1
    assert sparse_models.patch_sparse_module(feat).active is True
    try:
        d_pat, idx_pat = feat._dist(x_prot, m_prot)
        ck_pat = feat.cross_knn(x_prot, x_lig)
        assert feat.orig_dist_calls == 1 and feat.orig_cross_calls == 1
        assert torch.allclose(d_pat, d_stock, atol=1e-5)
        assert torch.equal(idx_pat, idx_stock)
        assert torch.equal(ck_pat[0], ck_stock[0])
        assert torch.allclose(ck_pat[1], ck_stock[1], atol=1e-5)
        assert torch.allclose(ck_pat[3], ck_stock[3], atol=1e-5)
    finally:
        sparse_models.unpatch_sparse_module(feat)

    # 2. LigandMPNN EncLayer
    enc = _MockEncLayer(c=c)
    assert sparse_models.detect_sparse_dialect(enc) == "ligandmpnn_enc"
    hv = torch.randn(b, n, c, generator=gen, requires_grad=True)
    he = torch.randn(b, n, k_nbr, c, generator=gen, requires_grad=True)
    e_idx = torch.randint(0, n, (b, n, k_nbr), generator=gen)
    mv = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    ma = (torch.rand(b, n, k_nbr, generator=gen) > 0.2).float()
    hv_s, he_s = enc(hv, he, e_idx, mask_V=mv, mask_attend=ma)
    (hv_s.sum() + he_s.sum()).backward()
    g_enc_stock = (hv.grad.clone(), he.grad.clone(), enc.W1.weight.grad.clone(), enc.W11.weight.grad.clone())
    enc.zero_grad()
    hv2 = hv.detach().clone().requires_grad_(True)
    he2 = he.detach().clone().requires_grad_(True)
    assert sparse_models.patch_sparse_module(enc).active is True
    try:
        hv_p, he_p = enc(hv2, he2, e_idx, mask_V=mv, mask_attend=ma)
        assert enc.call_count == 1
        assert torch.allclose(hv_p, hv_s.detach(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(he_p, he_s.detach(), atol=1e-5, rtol=1e-5)
        (hv_p.sum() + he_p.sum()).backward()
        _assert_grad_match(hv2.grad, g_enc_stock[0], atol=1e-4, rtol=1e-4)
        _assert_grad_match(he2.grad, g_enc_stock[1], atol=1e-4, rtol=1e-4)
        _assert_grad_match(enc.W1.weight.grad, g_enc_stock[2], atol=1e-4, rtol=1e-4)
        _assert_grad_match(enc.W11.weight.grad, g_enc_stock[3], atol=1e-4, rtol=1e-4)
    finally:
        sparse_models.unpatch_sparse_module(enc)

    # 3. LigandMPNN DecLayer
    dec = _MockDecLayer(c=c)
    assert sparse_models.detect_sparse_dialect(dec) == "ligandmpnn_dec"
    hv_d = torch.randn(b, n, c, generator=gen, requires_grad=True)
    he_d = torch.randn(b, n, k_nbr, c, generator=gen, requires_grad=True)
    yd_s = dec(hv_d, he_d, mv, ma)
    yd_s.sum().backward()
    gd_stock = hv_d.grad.clone()
    dec.zero_grad()
    hv_d2 = hv_d.detach().clone().requires_grad_(True)
    assert sparse_models.patch_sparse_module(dec).active is True
    try:
        yd_p = dec(hv_d2, he_d.detach(), mv, ma)
        assert torch.allclose(yd_p, yd_s.detach(), atol=1e-5, rtol=1e-5)
        yd_p.sum().backward()
        _assert_grad_match(hv_d2.grad, gd_stock, atol=1e-4, rtol=1e-4)
    finally:
        sparse_models.unpatch_sparse_module(dec)

    # 4. RF3 / ProMera-2 Sparse kNN Attention
    sa = _MockSparseKNNAttn(d_model=12, num_heads=3)
    assert sparse_models.detect_sparse_dialect(sa) == "sparse_knn_attn"
    x = torch.randn(b, n, 12, generator=gen, requires_grad=True)
    eb = torch.randn(b, n, k_nbr, 3, generator=gen, requires_grad=True)
    nm = (torch.rand(b, n, k_nbr, generator=gen) > 0.15)
    nm[:, :, 0] = True
    ys_s = sa(x, e_idx, edge_bias=eb, nbr_mask=nm)
    ys_s.sum().backward()
    gs_stock = (x.grad.clone(), eb.grad.clone(), sa.q_proj.weight.grad.clone())
    sa.zero_grad()
    x2 = x.detach().clone().requires_grad_(True)
    eb2 = eb.detach().clone().requires_grad_(True)
    assert sparse_models.patch_sparse_module(sa).active is True
    try:
        ys_p = sa(x2, e_idx, edge_bias=eb2, nbr_mask=nm)
        assert sa.call_count == 1
        assert torch.allclose(ys_p, ys_s.detach(), atol=1e-5, rtol=1e-5)
        ys_p.sum().backward()
        _assert_grad_match(x2.grad, gs_stock[0], atol=1e-4, rtol=1e-4)
        _assert_grad_match(eb2.grad, gs_stock[1], atol=1e-4, rtol=1e-4)
        _assert_grad_match(sa.q_proj.weight.grad, gs_stock[2], atol=1e-4, rtol=1e-4)
    finally:
        sparse_models.unpatch_sparse_module(sa)


def test_explicit_api_opt_out_env_disable_and_no_double_exec(monkeypatch):
    # Package declaring __ariax_formers_explicit_api__ = 1 must never be patched.
    fake_pkg = types.ModuleType("_fake_explicit_ipa_pkg")
    fake_pkg.__ariax_formers_explicit_api__ = 1
    monkeypatch.setitem(sys.modules, "_fake_explicit_ipa_pkg", fake_pkg)

    class _ExplicitIPA(_MockOpenFoldIPA):
        __module__ = "_fake_explicit_ipa_pkg"

    class _ExplicitSparse(_MockSparseKNNAttn):
        __module__ = "_fake_explicit_ipa_pkg"

    ei = _ExplicitIPA()
    es = _ExplicitSparse()
    assert ipa_models.patch_ipa_module(ei).active is False
    assert ipa_models.patch_ipa_module(ei).reason == "explicit_api"
    assert sparse_models.patch_sparse_module(es).active is False
    assert sparse_models.patch_sparse_module(es).reason == "explicit_api"

    # AFM_DISABLE=1 cleanly disables patching.
    monkeypatch.setenv("AFM_DISABLE", "1")
    of = _MockOpenFoldIPA()
    sa = _MockSparseKNNAttn()
    assert ipa_models.patch_ipa_module(of).reason == "disabled_by_env"
    assert sparse_models.patch_sparse_module(sa).reason == "disabled_by_env"
    monkeypatch.delenv("AFM_DISABLE")

    # Upstream exception must propagate WITHOUT double execution (also on unknown kwarg & bad shape).
    class _BoomIPA(_MockOpenFoldIPA):
        def forward(self, s, z, r, mask=None, **kw):
            self.call_count += 1
            raise ValueError("upstream boom")

    boom = _BoomIPA()
    assert ipa_models.patch_ipa_module(boom).active is True
    try:
        with pytest.raises(ValueError, match="upstream boom"):
            boom(torch.zeros(1, 2, 24), torch.zeros(1, 2, 2, 12), (torch.eye(3).expand(1, 2, 3, 3), torch.zeros(1, 2, 3)), bad_kw=1)
        assert boom.call_count == 1
    finally:
        ipa_models.unpatch_ipa_module(boom)

    class _BoomSparse(_MockSparseKNNAttn):
        def forward(self, x, nbr_idx, edge_bias=None, nbr_mask=None, **kw):
            self.call_count += 1
            raise ValueError("sparse boom")

    booms = _BoomSparse()
    assert sparse_models.patch_sparse_module(booms).active is True
    try:
        with pytest.raises(ValueError, match="sparse boom"):
            booms(torch.zeros(1, 2, 12), torch.zeros(1, 2, 2, dtype=torch.long), bad_kw=1)
        assert booms.call_count == 1
    finally:
        sparse_models.unpatch_sparse_module(booms)

    # Unsupported H > 64 fails open cleanly without double execution.
    big = _MockOpenFoldIPA(c_s=260, c_z=4, c_hidden=4, no_heads=65, no_qk_points=1, no_v_points=1)
    assert ipa_models.patch_ipa_module(big).active is True
    try:
        big(
            torch.zeros(1, 2, 260),
            torch.zeros(1, 2, 2, 4),
            (torch.eye(3).expand(1, 2, 3, 3), torch.zeros(1, 2, 3)),
        )
        assert big.call_count == 1
    finally:
        ipa_models.unpatch_ipa_module(big)
