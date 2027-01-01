# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 1 Phase 1 — Track 1A CPU-only tests for frozen-weight differentiable MPS stacks.

Runs 100% offline on CPU with zero Metal/MPS hardware initialization using a
CPU-backed Tensor subclass advertising ``device.type == "mps"`` and a mocked
native extension implementing ``trimul_full`` / ``trimul_bwd`` and
``pair_swiglu`` / ``pair_swiglu_bwd`` with exact PyTorch math.
"""
from __future__ import annotations

import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import backends as afm_backends
from ariax_formers.metal import _mps_autograd as mps_autograd
from ariax_formers.metal import _mps_dispatch as mps_dispatch


_FAKE_MPS_DEV = types.SimpleNamespace(type="mps", index=0)


class _FakeMpsTensor(torch.Tensor):
    """CPU-backed Tensor subclass presenting ``device.type == 'mps'``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeMpsTensor:
        return data.as_subclass(cls)

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FAKE_MPS_DEV

    @property
    def is_mps(self) -> bool:  # type: ignore[override]
        return True

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return False

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        kw = dict(kwargs)
        dev = kw.pop("device", None)
        if args and (args[0] is _FAKE_MPS_DEV or getattr(args[0], "type", None) == "mps"):
            args = args[1:]
        if dev is _FAKE_MPS_DEV or getattr(dev, "type", None) == "mps":
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt, **kw) if dt is not None else base
            return _FakeMpsTensor(out)
        if dev is not None and getattr(dev, "type", None) == "cpu":
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            return base.to(dtype=dt, **kw) if dt is not None else base
        return super().to(*args, **kwargs)

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types_: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs
        out = super().__torch_function__(func, types_, args, kw)
        return out


def _as_cpu(t: Any | None) -> torch.Tensor | None:
    if t is None:
        return None
    if isinstance(t, _FakeMpsTensor):
        return t.as_subclass(torch.Tensor)
    return t


def _as_mps(t: torch.Tensor) -> _FakeMpsTensor:
    return _FakeMpsTensor(t)


def _as_mps_opt(t: torch.Tensor | None) -> _FakeMpsTensor | None:
    if t is None:
        return None
    return _FakeMpsTensor(t)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = _as_cpu(a).detach().float().reshape(-1)
    bf = _as_cpu(b).detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


def _trimul_cpu_ref(
    z: torch.Tensor,
    mask: torch.Tensor | None,
    ln_in_g: torch.Tensor | None,
    ln_in_b: torch.Tensor | None,
    w_a: torch.Tensor,
    w_ga: torch.Tensor,
    w_b: torch.Tensor,
    w_gb: torch.Tensor,
    ln_out_g: torch.Tensor | None,
    ln_out_b: torch.Tensor | None,
    w_out: torch.Tensor,
    w_g: torch.Tensor,
    residual: torch.Tensor | None,
    is_incoming: bool,
    eps_in: float,
    eps_out: float,
) -> torch.Tensor:
    orig_dt = z.dtype
    zf = z.float()
    xn = zf
    if ln_in_g is not None:
        xn = F.layer_norm(
            zf,
            (zf.shape[-1],),
            ln_in_g.float(),
            ln_in_b.float() if ln_in_b is not None else None,
            eps_in,
        )
    a = F.linear(xn, w_a.float()) * torch.sigmoid(F.linear(xn, w_ga.float()))
    b = F.linear(xn, w_b.float()) * torch.sigmoid(F.linear(xn, w_gb.float()))
    if mask is not None:
        mf = mask.float().unsqueeze(-1)
        a = a * mf
        b = b * mf
    if is_incoming:
        y = torch.einsum("bkic,bkjc->bijc", a, b)
    else:
        y = torch.einsum("bikc,bjkc->bijc", a, b)
    if ln_out_g is not None:
        y = F.layer_norm(
            y,
            (y.shape[-1],),
            ln_out_g.float(),
            ln_out_b.float() if ln_out_b is not None else None,
            eps_out,
        )
    out = F.linear(y, w_out.float()) * torch.sigmoid(F.linear(xn, w_g.float()))
    if residual is not None:
        out = out + residual.float()
    return out.to(orig_dt)


def _pair_swiglu_cpu_ref(
    x: torch.Tensor,
    ln_gamma: torch.Tensor | None,
    ln_beta: torch.Tensor | None,
    w_gate: torch.Tensor,
    w_value: torch.Tensor,
    w_down: torch.Tensor,
    b_down: torch.Tensor | None,
    residual: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    orig_dt = x.dtype
    xf = x.float()
    if ln_gamma is not None:
        xf = F.layer_norm(
            xf,
            (xf.shape[-1],),
            ln_gamma.float(),
            ln_beta.float() if ln_beta is not None else None,
            eps,
        )
    h = F.silu(F.linear(xf, w_gate.float())) * F.linear(xf, w_value.float())
    out = F.linear(h, w_down.float(), b_down.float() if b_down is not None else None)
    if residual is not None:
        out = out + residual.float()
    return out.to(orig_dt)


class _FakeMpsNativeExt:
    """Mock Metal extension running exact CPU math with native ABI signatures."""

    def __init__(self, *, include_trimul_bwd: bool = True, include_swiglu_bwd: bool = True) -> None:
        self.calls: dict[str, int] = {
            "trimul_full": 0,
            "trimul_bwd": 0,
            "pair_swiglu": 0,
            "pair_swiglu_bwd": 0,
            "pairformer_stack_fwd": 0,
        }
        self.trimul_bwd_tag_trace: list[float] = []
        if include_trimul_bwd:
            self.trimul_bwd = self._trimul_bwd
        if include_swiglu_bwd:
            self.pair_swiglu_bwd = self._pair_swiglu_bwd

    def pairformer_stack_fwd(self, *_args: Any, **_kwargs: Any) -> Any:
        self.calls["pairformer_stack_fwd"] += 1
        raise AssertionError("inference pairformer_stack_fwd must not run in frozen-bwd mode")

    def trimul_full(
        self,
        z: Any,
        mask: Any | None,
        ln_in_g: Any | None,
        ln_in_b: Any | None,
        w_a: Any,
        w_ga: Any,
        w_b: Any,
        w_gb: Any,
        ln_out_g: Any | None,
        ln_out_b: Any | None,
        w_out: Any,
        w_g: Any,
        residual: Any | None,
        is_incoming: bool,
        c_chunk: int,
        eps_in: float,
        eps_out: float,
    ) -> _FakeMpsTensor:
        del c_chunk
        self.calls["trimul_full"] += 1
        out = _trimul_cpu_ref(
            _as_cpu(z),
            _as_cpu(mask),
            _as_cpu(ln_in_g),
            _as_cpu(ln_in_b),
            _as_cpu(w_a),
            _as_cpu(w_ga),
            _as_cpu(w_b),
            _as_cpu(w_gb),
            _as_cpu(ln_out_g),
            _as_cpu(ln_out_b),
            _as_cpu(w_out),
            _as_cpu(w_g),
            _as_cpu(residual),
            bool(is_incoming),
            float(eps_in),
            float(eps_out),
        )
        return _as_mps(out)

    def _trimul_bwd(
        self,
        z: Any,
        ln_in_g: Any | None,
        ln_in_b: Any | None,
        w_a: Any,
        w_ga: Any,
        w_b: Any,
        w_gb: Any,
        ln_out_g: Any | None,
        ln_out_b: Any | None,
        w_out: Any,
        w_g: Any,
        mask: Any | None,
        d_out: Any,
        is_incoming: bool,
        fold_res: bool,
        eps_in: float,
        eps_out: float,
        need_dz: bool,
        need_dw: bool,
    ) -> list[Any]:
        self.calls["trimul_bwd"] += 1
        # Record a distinctive per-weight fingerprint to detect any closure late-binding.
        self.trimul_bwd_tag_trace.append(float(_as_cpu(w_a).detach()[0, 0].item()))
        with torch.enable_grad():
            z_c = _as_cpu(z).detach().requires_grad_(bool(need_dz))
            w_tensors = [ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb, ln_out_g, ln_out_b, w_out, w_g]
            w_c = [
                _as_cpu(t).detach().requires_grad_(bool(need_dw)) if t is not None else None
                for t in w_tensors
            ]
            # Match native ABI: fold_res=True includes skip grad in dz; fold_res=False omits it.
            res_c = z_c if fold_res else None
            out = _trimul_cpu_ref(
                z_c,
                _as_cpu(mask),
                w_c[0],
                w_c[1],
                w_c[2],
                w_c[3],
                w_c[4],
                w_c[5],
                w_c[6],
                w_c[7],
                w_c[8],
                w_c[9],
                res_c,
                bool(is_incoming),
                float(eps_in),
                float(eps_out),
            )
            req = ([z_c] if need_dz else []) + [t for t in w_c if need_dw and t is not None]
            grads = torch.autograd.grad(out, req, _as_cpu(d_out).detach(), allow_unused=True) if req else ()
        gi = 0
        empty = _as_mps(torch.empty((0,), dtype=_as_cpu(z).dtype))
        res: list[Any] = []
        if need_dz:
            res.append(_as_mps(grads[gi]) if grads[gi] is not None else empty)
            gi += 1
        else:
            res.append(empty)
        for t in w_c:
            if need_dw and t is not None:
                res.append(_as_mps(grads[gi]) if grads[gi] is not None else empty)
                gi += 1
            else:
                res.append(empty)
        return res

    def pair_swiglu(
        self,
        x: Any,
        ln_gamma: Any | None,
        ln_beta: Any | None,
        w_gate: Any,
        w_value: Any,
        w_down: Any,
        b_down: Any | None,
        residual: Any | None,
        eps: float,
    ) -> _FakeMpsTensor:
        self.calls["pair_swiglu"] += 1
        out = _pair_swiglu_cpu_ref(
            _as_cpu(x),
            _as_cpu(ln_gamma),
            _as_cpu(ln_beta),
            _as_cpu(w_gate),
            _as_cpu(w_value),
            _as_cpu(w_down),
            _as_cpu(b_down),
            _as_cpu(residual),
            float(eps),
        )
        return _as_mps(out)

    def _pair_swiglu_bwd(
        self,
        x: Any,
        w_gate: Any,
        w_value: Any,
        w_down: Any,
        ln_gamma: Any | None,
        ln_beta: Any | None,
        d_out: Any,
        eps: float,
        has_ln: bool,
        has_ln_bias: bool,
        need_dx: bool,
        need_dwg: bool,
        need_dwv: bool,
        need_dwd: bool,
        need_dbd: bool,
        need_dlng: bool,
        need_dlnb: bool,
    ) -> tuple[Any, ...]:
        self.calls["pair_swiglu_bwd"] += 1
        with torch.enable_grad():
            x_c = _as_cpu(x).detach().requires_grad_(bool(need_dx))
            wg_c = _as_cpu(w_gate).detach().requires_grad_(bool(need_dwg))
            wv_c = _as_cpu(w_value).detach().requires_grad_(bool(need_dwv))
            wd_c = _as_cpu(w_down).detach().requires_grad_(bool(need_dwd))
            lg_c = (
                _as_cpu(ln_gamma).detach().requires_grad_(bool(need_dlng))
                if (has_ln and ln_gamma is not None)
                else None
            )
            lb_c = (
                _as_cpu(ln_beta).detach().requires_grad_(bool(has_ln_bias and need_dlnb))
                if (has_ln_bias and ln_beta is not None)
                else None
            )
            bd_c = (
                torch.zeros((wd_c.shape[0],), dtype=torch.float32, requires_grad=True)
                if need_dbd
                else None
            )
            # Match native ABI: dx excludes external residual skip gradient.
            out = _pair_swiglu_cpu_ref(x_c, lg_c, lb_c, wg_c, wv_c, wd_c, bd_c, None, float(eps))
            items = [
                (x_c, need_dx),
                (wg_c, need_dwg),
                (wv_c, need_dwv),
                (wd_c, need_dwd),
                (bd_c, need_dbd),
                (lg_c, need_dlng),
                (lb_c, need_dlnb),
            ]
            req = [t for t, need in items if need and t is not None]
            grads = torch.autograd.grad(out, req, _as_cpu(d_out).detach(), allow_unused=True) if req else ()
        gi = 0
        out_g: list[Any] = []
        for t, need in items:
            if need and t is not None:
                out_g.append(_as_mps_opt(grads[gi]))
                gi += 1
            else:
                out_g.append(None)
        return tuple(out_g)


class _DummyPairModule(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.p = nn.ParameterList([nn.Parameter(t, requires_grad=False) for t in weights.values()])
        self.weights = weights


def _build_pair_stack_weights(
    n_blocks: int,
    c_z: int = 8,
    c_mid: int = 4,
    h_ff: int = 16,
    *,
    seed: int = 123,
    include_tz_out_bias: bool = False,
) -> tuple[_DummyPairModule, dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    w: dict[str, torch.Tensor] = {}
    for idx in range(n_blocks):
        p = f"b{idx}"
        scale = 0.15 + 0.05 * idx
        for tm_name in ("tm_out", "tm_in"):
            tp = f"{p}.{tm_name}"
            w[f"{tp}.ln_in.w"] = (1.0 + 0.1 * torch.randn((c_z,), generator=gen)).detach()
            w[f"{tp}.ln_in.b"] = (0.05 * torch.randn((c_z,), generator=gen)).detach()
            w[f"{tp}.ln_out.w"] = (1.0 + 0.1 * torch.randn((c_mid,), generator=gen)).detach()
            w[f"{tp}.ln_out.b"] = (0.05 * torch.randn((c_mid,), generator=gen)).detach()
            for wn, shape in (
                ("pa.w", (c_mid, c_z)),
                ("ga.w", (c_mid, c_z)),
                ("pb.w", (c_mid, c_z)),
                ("gb.w", (c_mid, c_z)),
                ("o.w", (c_z, c_mid)),
                ("go.w", (c_z, c_z)),
            ):
                tensor = (scale * torch.randn(shape, generator=gen)).detach()
                w[f"{tp}.{wn}"] = tensor
            # Distinct tag at [0, 0] for tm_out / tm_in pa.w to verify replay order.
            w[f"{tp}.pa.w"][0, 0] = float(idx * 10 + (1 if tm_name == "tm_out" else 2)) * 0.1
        tz = f"{p}.tz"
        w[f"{tz}.ln.w"] = (1.0 + 0.1 * torch.randn((c_z,), generator=gen)).detach()
        w[f"{tz}.ln.b"] = (0.05 * torch.randn((c_z,), generator=gen)).detach()
        w[f"{tz}.a.w"] = (scale * torch.randn((h_ff, c_z), generator=gen)).detach()
        w[f"{tz}.b.w"] = (scale * torch.randn((h_ff, c_z), generator=gen)).detach()
        w[f"{tz}.o.w"] = (scale * torch.randn((c_z, h_ff), generator=gen)).detach()
        if include_tz_out_bias:
            w[f"{tz}.o.b"] = (0.05 * torch.randn((c_z,), generator=gen)).detach()
    mod = _DummyPairModule(w).eval()
    w_mps = {k: _as_mps(v) for k, v in w.items()}
    return mod, w_mps


def _run_cpu_stack_ref(
    z: torch.Tensor,
    pair_mask: torch.Tensor | None,
    w: dict[str, torch.Tensor],
    *,
    n_blocks: int,
    n_passes: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    z_sq = z.ndim == 3
    z_cur = z.unsqueeze(0) if z_sq else z
    pm3 = pair_mask.float() if pair_mask is not None else None
    if pm3 is not None and pm3.ndim == 2:
        pm3 = pm3.unsqueeze(0)
    for _pass in range(n_passes):
        for idx in range(n_blocks):
            p = f"b{idx}"
            for tm_name, is_inc in (("tm_out", False), ("tm_in", True)):
                tp = f"{p}.{tm_name}"
                z_cur = _trimul_cpu_ref(
                    z_cur,
                    pm3,
                    _as_cpu(w[f"{tp}.ln_in.w"]),
                    _as_cpu(w[f"{tp}.ln_in.b"]),
                    _as_cpu(w[f"{tp}.pa.w"]),
                    _as_cpu(w[f"{tp}.ga.w"]),
                    _as_cpu(w[f"{tp}.pb.w"]),
                    _as_cpu(w[f"{tp}.gb.w"]),
                    _as_cpu(w[f"{tp}.ln_out.w"]),
                    _as_cpu(w[f"{tp}.ln_out.b"]),
                    _as_cpu(w[f"{tp}.o.w"]),
                    _as_cpu(w[f"{tp}.go.w"]),
                    z_cur,
                    is_inc,
                    eps,
                    eps,
                )
            tz = f"{p}.tz"
            z_cur = _pair_swiglu_cpu_ref(
                z_cur,
                _as_cpu(w[f"{tz}.ln.w"]),
                _as_cpu(w[f"{tz}.ln.b"]),
                _as_cpu(w[f"{tz}.a.w"]),
                _as_cpu(w[f"{tz}.b.w"]),
                _as_cpu(w[f"{tz}.o.w"]),
                _as_cpu(w.get(f"{tz}.o.b")),
                z_cur,
                eps,
            )
    return z_cur.squeeze(0) if z_sq else z_cur


def _setup_mock_mps_env(monkeypatch: pytest.MonkeyPatch, ext: _FakeMpsNativeExt) -> list[int]:
    mem_calls: list[int] = []
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **_kw: ext)

    def _mem_fit(requested_bytes: int, headroom_bytes: int = 0) -> dict[str, int | bool]:
        del headroom_bytes
        mem_calls.append(int(requested_bytes))
        return {"fits": True, "recommend_chunked": False, "status": 0}

    monkeypatch.setattr(mps_dispatch, "check_memory_fit", _mem_fit)
    # PyTorch checkpoint(use_reentrant=False) compares Python x.device in forward
    # against C++ Tensor::device() during recompute; normalize only our fake MPS
    # sentinel to cpu while keeping shape/dtype metadata checks strict.
    orig_frame_init = torch.utils.checkpoint._CheckpointFrame.__init__

    def _patched_frame_init(self: Any, recompute_fn: Any, early_stop: Any, unpack_error_cb: Any, metadata_fn: Any) -> None:
        def _norm_meta(t: Any) -> dict[str, Any]:
            meta = dict(metadata_fn(t))
            if meta.get("device") is _FAKE_MPS_DEV:
                meta["device"] = torch.device("cpu")
            return meta

        orig_frame_init(self, recompute_fn, early_stop, unpack_error_cb, _norm_meta)

    monkeypatch.setattr(torch.utils.checkpoint._CheckpointFrame, "__init__", _patched_frame_init)
    return mem_calls


@pytest.fixture(autouse=True)
def _reset_stats() -> Any:
    mps_dispatch.reset_mps_frozen_bwd_stats()
    mps_dispatch.reset_mps_autograd_stats()
    yield
    mps_dispatch.reset_mps_frozen_bwd_stats()
    mps_dispatch.reset_mps_autograd_stats()


def _base_op_flags() -> int:
    return mps_dispatch._OP_SKIP_TRIATTN | mps_dispatch._OP_TRANS_SWIGLU


def test_default_disallows_frozen_input_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    ext = _FakeMpsNativeExt()
    _setup_mock_mps_env(monkeypatch, ext)
    mod, w = _build_pair_stack_weights(n_blocks=2)
    z = _as_mps(torch.randn(1, 4, 4, 8, requires_grad=True))
    pm = _as_mps(torch.ones(1, 4, 4))

    out_plugin = mps_dispatch.dispatch_plugin_pair_stack(
        "esmfold2",
        mod,
        {"z": z, "pair_mask": pm, "_n_passes": 2},
        weights=w,
        n_blocks=2,
        op_flags=_base_op_flags(),
    )
    assert out_plugin is None

    desc = types.SimpleNamespace(
        arch=types.SimpleNamespace(
            op_flags=_base_op_flags(),
            n_blocks=2,
            H_tri=0,
            D_tri=0,
            H_s=0,
            D_s=0,
            eps=1e-5,
            norm_has_offset=True,
            attn_mask_bias=-1e9,
            trans_kind="swiglu",
            tri_in_swap_ab=False,
            end_bias_no_transpose=False,
        )
    )
    out_conv = mps_dispatch.dispatch_converted_module(
        desc,
        "esmfold2",
        mod,
        {"z": z, "pair_mask": pm, "_n_passes": 2},
        weights=w,
    )
    assert out_conv is None
    assert ext.calls == {
        "trimul_full": 0,
        "trimul_bwd": 0,
        "pair_swiglu": 0,
        "pair_swiglu_bwd": 0,
        "pairformer_stack_fwd": 0,
    }
    assert mps_dispatch.get_mps_frozen_bwd_stats() == {"stacks_dispatched": 0, "declines": {}}


@pytest.mark.parametrize(
    "case,expected_reason",
    [
        ("training", "training_mode"),
        ("trainable_param", "trainable_param"),
        ("trainable_weight", "trainable_weight"),
        ("swap_ab_in", "swap_ab_in"),
        ("trimul_bias_out", "trimul_bias_unsupported"),
        ("trimul_bias_in", "trimul_bias_unsupported"),
        ("swiglu_bias_a", "swiglu_up_bias_unsupported"),
        ("swiglu_bias_b", "swiglu_up_bias_unsupported"),
        ("skip_ta_false", "triattn_not_skipped"),
        ("skip_tm_true", "trimul_skipped"),
        ("non_swiglu", "non_swiglu"),
        ("has_single", "has_single"),
        ("pair_mask_grad", "pair_mask_requires_grad"),
        ("z_no_grad", "z_no_grad"),
        ("missing_trimul_bwd", "missing_trimul_bwd"),
        ("missing_swiglu_bwd", "missing_pair_swiglu_bwd"),
    ],
)
def test_preflight_declines_cleanly_with_reason(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_reason: str,
) -> None:
    ext = _FakeMpsNativeExt(
        include_trimul_bwd=(case != "missing_trimul_bwd"),
        include_swiglu_bwd=(case != "missing_swiglu_bwd"),
    )
    _setup_mock_mps_env(monkeypatch, ext)
    mod, w = _build_pair_stack_weights(n_blocks=2)
    z = _as_mps(torch.randn(1, 4, 4, 8, requires_grad=(case != "z_no_grad")))
    pm = _as_mps(torch.ones(1, 4, 4, requires_grad=(case == "pair_mask_grad")))
    kind = "esmfold2"
    op_flags = _base_op_flags()
    swap_ab_in = False
    inputs: dict[str, Any] = {"z": z, "pair_mask": pm, "_n_passes": 2}

    if case == "training":
        mod.train()
    elif case == "trainable_param":
        mod.p[0].requires_grad_(True)
    elif case == "trainable_weight":
        w = dict(w)
        w["b0.tz.o.w"] = w["b0.tz.o.w"].detach().clone().requires_grad_(True)
    elif case == "swap_ab_in":
        swap_ab_in = True
    elif case == "trimul_bias_out":
        w["b1.tm_out.pa.b"] = torch.zeros(4)
    elif case == "trimul_bias_in":
        w["b0.tm_in.go.b"] = torch.zeros(8)
    elif case == "swiglu_bias_a":
        w["b1.tz.a.b"] = torch.zeros(16)
    elif case == "swiglu_bias_b":
        w["b0.tz.b.b"] = torch.zeros(16)
    elif case == "skip_ta_false":
        op_flags &= ~mps_dispatch._OP_SKIP_TRIATTN
    elif case == "skip_tm_true":
        op_flags |= mps_dispatch._OP_SKIP_TRIMUL
    elif case == "non_swiglu":
        op_flags &= ~mps_dispatch._OP_TRANS_SWIGLU
    elif case == "has_single":
        kind = "pairformer"
        inputs["s"] = _as_mps(torch.randn(1, 4, 8))

    out = mps_dispatch.dispatch_plugin_pair_stack(
        kind,
        mod,
        inputs,
        weights=w,
        n_blocks=2,
        op_flags=op_flags,
        tri_in_swap_ab=swap_ab_in,
        allow_frozen_input_grad=True,
    )
    assert out is None
    assert ext.calls["pairformer_stack_fwd"] == 0
    stats = mps_dispatch.get_mps_frozen_bwd_stats()
    assert stats["stacks_dispatched"] == 0
    assert stats["declines"].get(expected_reason) == 1


def test_memory_check_accounts_for_checkpoint_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    ext = _FakeMpsNativeExt()
    mem_calls = _setup_mock_mps_env(monkeypatch, ext)
    mod, w = _build_pair_stack_weights(n_blocks=3)
    z = _as_mps(torch.randn(1, 4, 4, 8, requires_grad=True))
    z_bytes = int(z.numel()) * max(int(z.element_size()), 2)

    out = mps_dispatch.dispatch_plugin_pair_stack(
        "esmfold2",
        mod,
        {"z": z, "_n_passes": 2},
        weights=w,
        n_blocks=3,
        op_flags=_base_op_flags(),
        allow_frozen_input_grad=True,
    )
    assert out is not None
    assert mem_calls == [max(z_bytes * 8, z_bytes * (3 * 2 + 6))]

    mps_dispatch.reset_mps_frozen_bwd_stats()
    monkeypatch.setattr(
        mps_dispatch,
        "check_memory_fit",
        lambda _req, _headroom=0: {"fits": False, "recommend_chunked": True, "status": 1},
    )
    out_oom = mps_dispatch.dispatch_plugin_pair_stack(
        "esmfold2",
        mod,
        {"z": z, "_n_passes": 2},
        weights=w,
        n_blocks=3,
        op_flags=_base_op_flags(),
        allow_frozen_input_grad=True,
    )
    assert out_oom is None
    assert mps_dispatch.get_mps_frozen_bwd_stats()["declines"].get("memory_limit") == 1


def test_multiblock_multipass_checkpointed_fwd_bwd_exactness_and_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ext = _FakeMpsNativeExt()
    _setup_mock_mps_env(monkeypatch, ext)
    n_blocks = 3
    n_passes = 2
    mod, w = _build_pair_stack_weights(n_blocks=n_blocks, include_tz_out_bias=True)
    # Use a non-trivial binary mask so mask routing is exercised too.
    pm_raw = torch.ones(1, 4, 4)
    pm_raw[:, 3, :] = 0.0
    pm_raw[:, :, 3] = 0.0

    gen = torch.Generator().manual_seed(999)
    z_base = torch.randn(1, 4, 4, 8, generator=gen)
    grad_out_raw = torch.randn(1, 4, 4, 8, generator=gen)

    z_ref = z_base.clone().requires_grad_(True)
    out_ref = _run_cpu_stack_ref(z_ref, pm_raw, w, n_blocks=n_blocks, n_passes=n_passes)
    out_ref.backward(grad_out_raw)
    assert z_ref.grad is not None

    z_leaf = z_base.clone().requires_grad_(True)
    z_mps = _as_mps(z_leaf)
    pm_mps = _as_mps(pm_raw.clone())
    out_mps = mps_dispatch.dispatch_plugin_pair_stack(
        "esmfold2",
        mod,
        {"z": z_mps, "pair_mask": pm_mps, "_n_passes": n_passes},
        weights=w,
        n_blocks=n_blocks,
        op_flags=_base_op_flags(),
        allow_frozen_input_grad=True,
    )
    assert out_mps is not None
    assert out_mps.requires_grad
    assert _cos_sim(out_mps, out_ref) >= 0.9999
    assert float((_as_cpu(out_mps) - out_ref).abs().max().item()) < 1e-5

    expected_tm = n_passes * n_blocks * 2
    expected_sw = n_passes * n_blocks * 1
    # PyTorch checkpoint(use_reentrant=False) executes forward with saved_tensors_hooks
    # enabled (1x native autograd fwd) and recomputes during backward (+1x fwd, +1x bwd).
    assert mps_autograd.get_mps_autograd_stats() == {
        "pair_swiglu_fwd": expected_sw,
        "pair_swiglu_bwd": 0,
        "trimul_full_fwd": expected_tm,
        "trimul_bwd": 0,
        "esmc_frozen_bwd_fwd": 0,
        "esmc_frozen_bwd_bwd": 0,
    }

    out_mps.backward(_as_mps(grad_out_raw.clone()))
    assert z_leaf.grad is not None
    assert _cos_sim(z_leaf.grad, z_ref.grad) >= 0.9995
    assert float((_as_cpu(z_leaf.grad) - z_ref.grad).abs().max().item()) < 1e-5

    # All module parameters remain frozen with zero grad.
    for param in mod.parameters():
        assert param.grad is None

    # Exact native autograd counter deltas (2x fwd = initial + recompute, 1x bwd).
    assert mps_dispatch.get_mps_autograd_stats() == {
        "pair_swiglu_fwd": expected_sw * 2,
        "pair_swiglu_bwd": expected_sw,
        "trimul_full_fwd": expected_tm * 2,
        "trimul_bwd": expected_tm,
        "esmc_frozen_bwd_fwd": 0,
        "esmc_frozen_bwd_bwd": 0,
    }
    assert mps_dispatch.get_mps_frozen_bwd_stats() == {
        "stacks_dispatched": 1,
        "declines": {},
    }

    # Raw extension calls reflect 2x fwd (initial no_grad + checkpoint recompute) and 1x bwd.
    assert ext.calls == {
        "trimul_full": expected_tm * 2,
        "trimul_bwd": expected_tm,
        "pair_swiglu": expected_sw * 2,
        "pair_swiglu_bwd": expected_sw,
        "pairformer_stack_fwd": 0,
    }

    # Verify backward replay stepped through distinct blocks in exact reverse order per pass:
    # blk 2 (tm_in, tm_out), blk 1 (tm_in, tm_out), blk 0 (tm_in, tm_out), repeated for pass 0.
    expected_tags = [
        round(t * 0.1, 4)
        for t in ([22, 21, 12, 11, 2, 1] * n_passes)
    ]
    got_tags = [round(t, 4) for t in ext.trimul_bwd_tag_trace]
    assert got_tags == expected_tags


def test_3d_input_and_dispatch_converted_module_pair_only(monkeypatch: pytest.MonkeyPatch) -> None:
    ext = _FakeMpsNativeExt()
    _setup_mock_mps_env(monkeypatch, ext)
    mod, w = _build_pair_stack_weights(n_blocks=2, seed=456)
    z_base = torch.randn(4, 4, 8)
    grad_out = torch.randn(4, 4, 8)

    z_ref = z_base.clone().requires_grad_(True)
    out_ref = _run_cpu_stack_ref(z_ref, None, w, n_blocks=2, n_passes=1)
    out_ref.backward(grad_out)

    desc = types.SimpleNamespace(
        arch=types.SimpleNamespace(
            op_flags=_base_op_flags(),
            n_blocks=2,
            H_tri=0,
            D_tri=0,
            H_s=0,
            D_s=0,
            eps=1e-5,
            norm_has_offset=True,
            attn_mask_bias=-1e9,
            trans_kind="swiglu",
            tri_in_swap_ab=False,
            end_bias_no_transpose=False,
        )
    )
    z_leaf = z_base.clone().requires_grad_(True)
    z_mps = _as_mps(z_leaf)
    res = mps_dispatch.dispatch_converted_module(
        desc,
        "pair_only",
        mod,
        {"z": z_mps, "return_none_s_tuple": True},
        weights=w,
        allow_frozen_input_grad=True,
    )
    assert isinstance(res, tuple) and res[0] is None
    out_mps = res[1]
    assert tuple(out_mps.shape) == (4, 4, 8)
    out_mps.backward(_as_mps(grad_out.clone()))
    assert z_leaf.grad is not None
    assert _cos_sim(out_mps, out_ref) >= 0.9999
    assert _cos_sim(z_leaf.grad, z_ref.grad) >= 0.9995
    assert mps_dispatch.get_mps_autograd_stats() == {
        "pair_swiglu_fwd": 4,
        "pair_swiglu_bwd": 2,
        "trimul_full_fwd": 8,
        "trimul_bwd": 4,
        "esmc_frozen_bwd_fwd": 0,
        "esmc_frozen_bwd_bwd": 0,
    }
    assert mps_dispatch.get_mps_frozen_bwd_stats()["stacks_dispatched"] == 1


def test_frozen_bwd_snapshots_mask_against_inplace_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ext = _FakeMpsNativeExt()
    _setup_mock_mps_env(monkeypatch, ext)
    mod, w = _build_pair_stack_weights(n_blocks=2, seed=789)
    pm_raw = torch.ones(1, 4, 4, dtype=torch.float32)
    pm_raw[:, 3, :] = 0.0
    pm_raw[:, :, 3] = 0.0
    gen = torch.Generator().manual_seed(321)
    z_base = torch.randn(1, 4, 4, 8, generator=gen)
    grad_out = torch.randn(1, 4, 4, 8, generator=gen)

    z_ref = z_base.clone().requires_grad_(True)
    out_ref = _run_cpu_stack_ref(z_ref, pm_raw.clone(), w, n_blocks=2, n_passes=2)
    out_ref.backward(grad_out)
    assert z_ref.grad is not None

    pm_mut = pm_raw.clone()
    z_leaf = z_base.clone().requires_grad_(True)
    out_mps = mps_dispatch.dispatch_plugin_pair_stack(
        "esmfold2",
        mod,
        {"z": _as_mps(z_leaf), "pair_mask": _as_mps(pm_mut), "_n_passes": 2},
        weights=w,
        n_blocks=2,
        op_flags=_base_op_flags(),
        allow_frozen_input_grad=True,
    )
    assert out_mps is not None
    # Mutate caller's mask storage in place between forward and backward.
    pm_mut.zero_()
    out_mps.backward(_as_mps(grad_out.clone()))
    assert z_leaf.grad is not None
    assert _cos_sim(z_leaf.grad, z_ref.grad) >= 0.9995
    assert float((_as_cpu(z_leaf.grad) - z_ref.grad).abs().max().item()) < 1e-5
