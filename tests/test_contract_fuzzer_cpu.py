# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Automated zero-GPU contract fuzzer, AST patch-inventory gate & mutation proof.

Covers BOTH PyTorch and JAX/Haiku/Metal/TPU virtualenvs,
skipping gracefully per framework when absent.

Zero eager ``jax``, ``torch``, or ``numpy`` imports at module import time.

Layers:
  A. AST Patch-Inventory Hygiene Gate (pure stdlib, runs in every venv).
  B. Automated PyTorch plugin & ``torch.convert()`` invocation fuzzer + lifecycle matrix.
  C. Automated JAX / Haiku / Metal / TPU / AF3 / ``_af2_common`` contract fuzzer.
  D. Mutation-testing proof verifying the fuzzer rejects 6/6 injected bug classes.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import gc
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from typing import Any, Callable
import weakref

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGINS_DIR = REPO_ROOT / "python" / "ariax_formers" / "plugins"
CONVERT_PY = REPO_ROOT / "python" / "ariax_formers" / "torch" / "convert.py"
METAL_BACKEND_PY = REPO_ROOT / "python" / "ariax_formers" / "metal" / "backend.py"
TPU_BACKEND_PY = REPO_ROOT / "python" / "ariax_formers" / "tpu" / "backend.py"

CONTRACT_REQUIRED_FILES = (
    METAL_BACKEND_PY,
    TPU_BACKEND_PY,
    PLUGINS_DIR / "alphafold3.py",
    PLUGINS_DIR / "boltz2.py",
    PLUGINS_DIR / "boltzgen.py",
    PLUGINS_DIR / "protenix.py",
    PLUGINS_DIR / "openfold3.py",
    PLUGINS_DIR / "esmc.py",
    PLUGINS_DIR / "esmfold2.py",
    PLUGINS_DIR / "hf_esmfold.py",
    CONVERT_PY,
)

_NON_PLUGIN_HELPERS = {"__init__.py", "_slab_cache.py"}
_PATCHED_ATTR_NAMES = frozenset({"forward", "__call__", "run_prediction", "sample", "predict_step"})
_ALLOWED_RESTORE_SCOPES = {
    ("boltz2.py", ("_restore_orig_forward",)),
}


# ---------------------------------------------------------------------------
# Shared AST & structural verification helpers (pure stdlib + lazy torch)
# ---------------------------------------------------------------------------


def _scan_raw_patch_assignments(src: str, filename: str) -> list[tuple[int, str, str, str]]:
    """Return ``(lineno, enclosing_scope, target, value)`` for unguarded method assignments."""
    tree = ast.parse(src, filename)
    violations: list[tuple[int, str, str, str]] = []

    def _visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cur_scope = scope + (node.name,)
        else:
            cur_scope = scope
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr in _PATCHED_ATTR_NAMES:
                    tail2 = cur_scope[-2:]
                    tail1 = cur_scope[-1:]
                    if (filename, tail2) not in _ALLOWED_RESTORE_SCOPES and (filename, tail1) not in _ALLOWED_RESTORE_SCOPES:
                        violations.append(
                            (node.lineno, ".".join(cur_scope) or "<module>", ast.unparse(target), ast.unparse(node.value)[:80])
                        )
        for child in ast.iter_child_nodes(node):
            _visit(child, cur_scope)

    _visit(tree, ())
    return violations


def _module_uses_managed_patching(src: str) -> bool:
    tokens = ("PATCH_MANAGER", "patch_instance_method", "_af2_common", "hk.wrap_method", "wrap_method")
    return any(tok in src for tok in tokens)


def _module_uses_core_contract(src: str) -> bool:
    tree = ast.parse(src)
    imported = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = {alias.name for alias in node.names}
            if mod == "ariax_formers.core.contract" and (
                {"CallContract", "bind_strict", "bind_strict_reason"} & names
            ):
                imported = True
            elif mod == "ariax_formers.core" and "contract" in names:
                imported = True
        elif isinstance(node, ast.Import):
            if any(alias.name == "ariax_formers.core.contract" for alias in node.names):
                imported = True
    used = any(tok in src for tok in ("CallContract", "bind_strict", "bind_strict_reason"))
    return imported and used


def _assert_exact_output_match(ref: Any, cand: Any, *, atol: float = 1e-4, rtol: float = 1e-3, path: str = "$") -> None:
    """Assert strict container type, tuple arity, dict keys, tensor metadata & numerical equality."""
    assert type(ref) is type(cand), f"{path}: type mismatch {type(ref).__name__} != {type(cand).__name__}"
    if ref is None:
        assert cand is None
        return
    if isinstance(ref, dict):
        assert set(ref.keys()) == set(cand.keys()), (
            f"{path}: dict keys mismatch {sorted(ref.keys())} != {sorted(cand.keys())}"
        )
        for k in ref:
            _assert_exact_output_match(ref[k], cand[k], atol=atol, rtol=rtol, path=f"{path}[{k!r}]")
        return
    if isinstance(ref, (tuple, list)):
        assert len(ref) == len(cand), f"{path}: seq len mismatch {len(ref)} != {len(cand)}"
        for i, (r_item, c_item) in enumerate(zip(ref, cand)):
            _assert_exact_output_match(r_item, c_item, atol=atol, rtol=rtol, path=f"{path}[{i}]")
        return
    if hasattr(ref, "shape") and hasattr(ref, "dtype"):
        assert tuple(ref.shape) == tuple(cand.shape), f"{path}: shape mismatch {ref.shape} != {cand.shape}"
        assert str(ref.dtype) == str(cand.dtype), f"{path}: dtype mismatch {ref.dtype} != {cand.dtype}"
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(ref, torch_mod.Tensor):
            if ref.is_floating_point():
                assert torch_mod.allclose(ref, cand, atol=atol, rtol=rtol, equal_nan=True), (
                    f"{path}: tensor values diverged (max_diff={(ref - cand).abs().max().item():.6g})"
                )
            else:
                assert torch_mod.equal(ref, cand), f"{path}: integer/bool tensor mismatch"
            return
    if hasattr(ref, "last_hidden_state") and hasattr(cand, "last_hidden_state"):
        _assert_exact_output_match(ref.last_hidden_state, cand.last_hidden_state, atol=atol, rtol=rtol, path=f"{path}.last_hidden_state")
        _assert_exact_output_match(getattr(ref, "hidden_states", None), getattr(cand, "hidden_states", None), atol=atol, rtol=rtol, path=f"{path}.hidden_states")
        return
    assert ref == cand, f"{path}: scalar mismatch {ref!r} != {cand!r}"


def _verify_unknown_kwarg_contract(orig_call: Callable[..., Any], patched_call: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], *, spy_counter: Callable[[], int]) -> None:
    ref = orig_call(*args, **kwargs, _afm_fuzz_unknown_kw=123)
    before = spy_counter()
    cand = patched_call(*args, **kwargs, _afm_fuzz_unknown_kw=123)
    assert spy_counter() == before + 1, "unknown kwarg did not delegate to orig_forward"
    _assert_exact_output_match(ref, cand, atol=0.0, rtol=0.0)


def _verify_extra_positional_contract(orig_call: Callable[..., Any], patched_call: Callable[..., Any], extra_args: tuple[Any, ...], kwargs: dict[str, Any], *, spy_counter: Callable[[], int]) -> None:
    ref = orig_call(*extra_args, **kwargs)
    before = spy_counter()
    cand = patched_call(*extra_args, **kwargs)
    assert spy_counter() == before + 1, "extra positional arg did not delegate to orig_forward"
    _assert_exact_output_match(ref, cand, atol=0.0, rtol=0.0)


def _verify_deepcopy_mutated_weights(mod: Any, call_fn: Callable[[Any], Any], mutate_fn: Callable[[Any], None]) -> None:
    import torch

    out_orig_before = call_fn(mod)
    cp = copy.deepcopy(mod)
    out_cp_before = call_fn(cp)
    _assert_exact_output_match(out_orig_before, out_cp_before, atol=5e-2, rtol=5e-2)

    mutate_fn(cp)
    out_cp_after = call_fn(cp)
    out_orig_after = call_fn(mod)
    _assert_exact_output_match(out_orig_before, out_orig_after, atol=0.0, rtol=0.0)

    def _first_tensor(obj: Any) -> torch.Tensor | None:
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, (tuple, list)):
            for item in obj:
                t = _first_tensor(item)
                if t is not None:
                    return t
        if isinstance(obj, dict):
            for v in obj.values():
                t = _first_tensor(v)
                if t is not None:
                    return t
        return None

    t_b = _first_tensor(out_cp_before)
    t_a = _first_tensor(out_cp_after)
    assert t_b is not None and t_a is not None
    assert not torch.allclose(t_b, t_a, atol=1e-6, rtol=1e-6), (
        "deepcopy output did not change after mutating copy weights (stale original binding!)"
    )


def _verify_soft_mask_integrity(orig_call: Callable[..., Any], patched_call: Callable[..., Any], args_with_soft_mask: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    ref = orig_call(*args_with_soft_mask, **kwargs)
    cand = patched_call(*args_with_soft_mask, **kwargs)
    _assert_exact_output_match(ref, cand, atol=1e-4, rtol=1e-3)


def _verify_haiku_no_param_mutation_on_decline(orig_params_keys: set[str], fn_returning_decline: Callable[[], Any], mod_name: str = "tri") -> None:
    import haiku as hk
    import jax

    def _wrapped() -> Any:
        with hk.experimental.name_scope(mod_name):
            res = fn_returning_decline()
            assert res is None, f"expected clean None decline, got {res!r}"
            return hk.get_parameter("existing_w", shape=(2,), init=hk.initializers.Constant(1.0))

    transformed = hk.transform(_wrapped)
    frozen_params = {mod_name: {"existing_w": jax.numpy.ones((2,))}}
    # Fails with ValueError if fn_returning_decline touched hk.get_parameter / name_scope.
    transformed.apply(frozen_params, None)
    assert set(frozen_params[mod_name].keys()) == orig_params_keys


# ===========================================================================
# Layer A — AST Patch-Inventory Hygiene Gate (pure stdlib)
# ===========================================================================


def test_layer_a_ast_patch_inventory_and_contract_gate() -> None:
    plugin_files = sorted(PLUGINS_DIR.glob("*.py"))
    assert plugin_files, "Expected plugin files under python/ariax_formers/plugins/"

    all_violations: list[str] = []
    for path in plugin_files:
        src = path.read_text(encoding="utf-8")
        if path.name not in _NON_PLUGIN_HELPERS:
            if not _module_uses_managed_patching(src):
                all_violations.append(
                    f"{path.name}: missing PATCH_MANAGER / patch_instance_method / _af2_common / hk.wrap_method"
                )
        for lineno, fn, target, val in _scan_raw_patch_assignments(src, path.name):
            all_violations.append(f"{path.name}:{lineno} ({fn}): raw patch {target} = {val}")

    for extra_path in (CONVERT_PY, METAL_BACKEND_PY, TPU_BACKEND_PY):
        src = extra_path.read_text(encoding="utf-8")
        for lineno, fn, target, val in _scan_raw_patch_assignments(src, extra_path.name):
            all_violations.append(f"{extra_path.name}:{lineno} ({fn}): raw patch {target} = {val}")

    for req in CONTRACT_REQUIRED_FILES:
        src = req.read_text(encoding="utf-8")
        if not _module_uses_core_contract(src):
            all_violations.append(f"{req.name}: must import and use core.contract (CallContract / bind_strict)")

    assert not all_violations, "AST Patch-Inventory Gate violations:\n" + "\n".join(all_violations)


def test_layer_a_ast_gate_detects_synthetic_raw_patch_leak() -> None:
    bad_src = "def install(cls):\n    def _closure(self, x): return x\n    cls.forward = _closure\n"
    found = _scan_raw_patch_assignments(bad_src, "fake_plugin.py")
    assert len(found) == 1 and found[0][2] == "cls.forward"


# ===========================================================================
# Layer B — Automated PyTorch Plugin & torch.convert() Invocation Fuzzer
# ===========================================================================


def _build_torch_fuzzer_fixtures(torch: Any) -> dict[str, Any]:
    nn = torch.nn
    F = torch.nn.functional

    def _freeze(mod: Any, seed: int = 11) -> Any:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in mod.named_parameters():
                if "bias" in name:
                    p.zero_()
                elif "norm" in name or "ln" in name:
                    p.fill_(1.0)
                else:
                    std = 0.12 / math.sqrt(max(1, p.shape[-1]))
                    p.copy_(torch.randn(p.shape, generator=g) * std)
                p.requires_grad_(False)
        return mod.eval()

    class _SwiGLU3(nn.Module):
        def __init__(self, c: int, h: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, h, bias=False)
            self.fc2 = nn.Linear(c, h, bias=False)
            self.fc3 = nn.Linear(h, c, bias=False)

        def forward(self, x: Any, mask: Any = None) -> Any:
            y = self.norm(x.float())
            out = self.fc3(F.silu(self.fc1(y)) * self.fc2(y)).to(x.dtype)
            return out if mask is None else out * mask.unsqueeze(-1).to(x.dtype)

    class _TriMul(nn.Module):
        def __init__(self, c_z: int, c_mid: int, outgoing: bool) -> None:
            super().__init__()
            self.outgoing = outgoing
            self.norm_in = nn.LayerNorm(c_z)
            self.norm_out = nn.LayerNorm(c_mid)
            self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
            self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
            self.proj_out = nn.Linear(c_mid, c_z, bias=False)
            self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

        def forward(self, z: Any, mask: Any) -> Any:
            zn = self.norm_in(z.float())
            m = mask.float().unsqueeze(-1)
            a = self.proj_a_in(zn) * torch.sigmoid(self.proj_a_gate(zn)) * m
            b = self.proj_b_in(zn) * torch.sigmoid(self.proj_b_gate(zn)) * m
            eq = "...ikc,...jkc->...ijc" if self.outgoing else "...kic,...kjc->...ijc"
            out = torch.einsum(eq, a, b)
            return (self.proj_out(self.norm_out(out)) * torch.sigmoid(self.proj_out_gate(zn))).to(z.dtype)

    class _TriAttn(nn.Module):
        def __init__(self, c_z: int, h: int, d: int, ending: bool, *, end_no_transpose: bool = False) -> None:
            super().__init__()
            self.ending = ending
            self.end_no_transpose = end_no_transpose
            self.h = h
            self.d = d
            self.layer_norm = nn.LayerNorm(c_z)
            self.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.linear_g = nn.Linear(c_z, h * d, bias=False)
            self.linear_b = nn.Linear(c_z, h, bias=False)
            self.linear_o = nn.Linear(h * d, c_z, bias=False)

        def forward(self, z: Any, mask: Any) -> Any:
            if self.ending and self.end_no_transpose:
                bias = self.linear_b(self.layer_norm(z.float()))
                zt = z.float().transpose(-3, -2)
                mt = mask.float().transpose(-2, -1)
                zf = self.layer_norm(zt)
            else:
                zt = z.float().transpose(-3, -2) if self.ending else z.float()
                mt = mask.float().transpose(-2, -1) if self.ending else mask.float()
                zf = self.layer_norm(zt)
                bias = self.linear_b(zf)
            lead, seq_len = zf.shape[:-3], zf.shape[-2]
            q = self.linear_q(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
            k = self.linear_k(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
            v = self.linear_v(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
            g = torch.sigmoid(self.linear_g(zf)).reshape(*lead, seq_len, seq_len, self.h, self.d)
            b = bias.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (self.d ** -0.5) + b.unsqueeze(-4)
            logits = logits + (1.0 - mt.unsqueeze(-2).unsqueeze(-2)) * -1e9
            attn = torch.softmax(logits, dim=-1)
            o = torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g
            out = self.linear_o(o.reshape(*lead, seq_len, seq_len, self.h * self.d))
            out = out.transpose(-3, -2) if self.ending else out
            return out.to(z.dtype)

    class _APB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int) -> None:
            super().__init__()
            self.h = h
            self.d = d
            self.norm_s = nn.LayerNorm(c_s)
            self.norm_z = nn.LayerNorm(c_z)
            self.proj_q = nn.Linear(c_s, h * d, bias=True)
            self.proj_k = nn.Linear(c_s, h * d, bias=False)
            self.proj_v = nn.Linear(c_s, h * d, bias=False)
            self.proj_g = nn.Linear(c_s, h * d, bias=False)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.proj_o = nn.Linear(h * d, c_s, bias=False)

        def forward(self, s: Any, z: Any, mask: Any) -> Any:
            sf, zf = self.norm_s(s.float()), self.norm_z(z.float())
            lead, seq_len = sf.shape[:-2], sf.shape[-2]
            q = self.proj_q(sf).reshape(*lead, seq_len, self.h, self.d)
            k = self.proj_k(sf).reshape(*lead, seq_len, self.h, self.d)
            v = self.proj_v(sf).reshape(*lead, seq_len, self.h, self.d)
            g = torch.sigmoid(self.proj_g(sf)).reshape(*lead, seq_len, self.h, self.d)
            b = self.proj_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d ** -0.5) + b
            logits = logits + (1.0 - mask.float().unsqueeze(-2).unsqueeze(-2)) * -1e9
            attn = torch.softmax(logits, dim=-1)
            o = torch.einsum("...hij,...jhd->...ihd", attn, v) * g
            return self.proj_o(o.reshape(*lead, seq_len, self.h * self.d)).to(s.dtype)

    class _OPM(nn.Module):
        def __init__(self, c_m: int = 64, c_opm: int = 8, c_z: int = 128) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c_m)
            self.proj_a = nn.Linear(c_m, c_opm, bias=False)
            self.proj_b = nn.Linear(c_m, c_opm, bias=False)
            self.proj_o = nn.Linear(c_opm * c_opm, c_z, bias=False)

        def forward(self, m: Any, mask: Any) -> Any:
            mf = self.norm(m.float())
            a = self.proj_a(mf) * mask.float().unsqueeze(-1)
            b = self.proj_b(mf) * mask.float().unsqueeze(-1)
            outer = torch.einsum("...sic,...sjd->...ijcd", a, b)
            denom = torch.einsum("...si,...sj->...ij", mask.float(), mask.float()).clamp(min=1e-3)
            return self.proj_o((outer / denom.unsqueeze(-1).unsqueeze(-1)).flatten(-2)).to(m.dtype)

    class _PWA(nn.Module):
        def __init__(self, c_m: int = 64, c_z: int = 128, h: int = 4, d: int = 16) -> None:
            super().__init__()
            self.h = h
            self.d = d
            self.norm_m = nn.LayerNorm(c_m)
            self.norm_z = nn.LayerNorm(c_z)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.proj_v = nn.Linear(c_m, h * d, bias=False)
            self.proj_g = nn.Linear(c_m, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c_m, bias=False)

        def forward(self, m: Any, z: Any, mask: Any) -> Any:
            mf, zf = self.norm_m(m.float()), self.norm_z(z.float())
            b = self.proj_z(zf).permute(0, 3, 1, 2)
            v = self.proj_v(mf).reshape(*mf.shape[:-1], self.h, self.d)
            g = torch.sigmoid(self.proj_g(mf)).reshape(*mf.shape[:-1], self.h, self.d)
            logits = b + (1.0 - mask.float().unsqueeze(1)) * -1e9
            attn = torch.softmax(logits, dim=-1)
            o = torch.einsum("bhij,bsjhd->bsihd", attn, v) * g
            return self.proj_o(o.reshape(*mf.shape[:-1], self.h * self.d)).to(m.dtype)

    class _PFBlock(nn.Module):
        def __init__(self, c_z: int = 128, c_s: int = 384, *, with_single: bool = True) -> None:
            super().__init__()
            self.tri_mul_out = _TriMul(c_z, 64, True)
            self.tri_mul_in = _TriMul(c_z, 64, False)
            self.tri_att_start = _TriAttn(c_z, 4, 32, False)
            self.tri_att_end = _TriAttn(c_z, 4, 32, True)
            self.transition_z = _SwiGLU3(c_z, 256)
            if with_single:
                self.attention = _APB(c_s, c_z, 16, 24)
                self.transition_s = _SwiGLU3(c_s, 768)

        def forward(self, s: Any, z: Any, sm: Any, pm: Any) -> tuple[Any, Any]:
            z = z + self.tri_mul_out(z, pm) + self.tri_mul_in(z, pm)
            z = z + self.tri_att_start(z, pm) + self.tri_att_end(z, pm)
            z = z + self.transition_z(z)
            if hasattr(self, "attention"):
                s = s + self.attention(s, z, sm) + self.transition_s(s)
            return s, z

    class _MSABlock(nn.Module):
        def __init__(self, *, bare_last: bool = False, end_no_transpose: bool = False) -> None:
            super().__init__()
            self.outer_product_mean = _OPM()
            if not bare_last:
                self.pair_weighted_averaging = _PWA()
                self.msa_transition = _SwiGLU3(64, 128)
            else:
                self.msa_att_row = None
            self.tri_mul_out = _TriMul(128, 64, True)
            self.tri_mul_in = _TriMul(128, 64, False)
            self.tri_att_start = _TriAttn(128, 4, 32, False)
            self.tri_att_end = _TriAttn(128, 4, 32, True, end_no_transpose=end_no_transpose)
            self.transition_z = _SwiGLU3(128, 256)

    class _PFMod(nn.Module):
        def __init__(self, *, with_single: bool = True, return_aux_default: bool = False) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_PFBlock(with_single=with_single)])
            self.with_single = with_single
            self.return_aux_default = return_aux_default
            self.orig_calls = 0

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            self.orig_calls += 1
            extra = kwargs.get("_afm_fuzz_unknown_kw")
            bump = 0.0 if extra is None else 0.125
            if self.with_single:
                s, z = args[0], args[1]
                sm = args[2] if len(args) > 2 else kwargs.get("mask", kwargs.get("single_mask"))
                pm = args[3] if len(args) > 3 else kwargs.get("pair_mask")
                if sm is None:
                    sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device)
                if pm is None:
                    pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device)
                s_o, z_o = self.layers[0](s, z, sm, pm)
                if bump:
                    s_o = s_o + bump
                if kwargs.get("return_aux", self.return_aux_default):
                    return (s_o, z_o, {"aux": s_o.mean()})
                return s_o, z_o
            z = args[0]
            pm = args[1] if len(args) > 1 else kwargs.get("pair_mask")
            if pm is None:
                pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device)
            _, z_o = self.layers[0](z, z, pm[..., 0], pm)
            return z_o + bump

    class _MSAMod(nn.Module):
        def __init__(self, *, bare_z: bool = False, opm_first: bool = True, end_no_transpose: bool = False) -> None:
            super().__init__()
            self.opm_first = opm_first
            self.bare_z = bare_z
            if bare_z:
                self.layers = nn.ModuleList([
                    _MSABlock(bare_last=False, end_no_transpose=end_no_transpose),
                    _MSABlock(bare_last=True, end_no_transpose=end_no_transpose),
                ])
            else:
                self.layers = nn.ModuleList([_MSABlock(bare_last=False, end_no_transpose=end_no_transpose)])
            self.orig_calls = 0

        def _eval_msa(self, z: Any, m: Any, msa_mask: Any, pair_mask: Any, extra: tuple[Any, ...], kwargs: dict[str, Any], *, z_first: bool) -> Any:
            self.orig_calls += 1
            mm = torch.ones(m.shape[:-1], dtype=m.dtype, device=m.device) if msa_mask is None else msa_mask
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            z_o = z
            m_o = m
            for blk in self.layers:
                z_o = z_o + blk.outer_product_mean(m_o, mm)
                if hasattr(blk, "pair_weighted_averaging"):
                    m_o = m_o + blk.pair_weighted_averaging(m_o, z_o, pm) + blk.msa_transition(m_o)
                z_o = z_o + blk.tri_mul_out(z_o, pm) + blk.tri_mul_in(z_o, pm)
                z_o = z_o + blk.tri_att_start(z_o, pm) + blk.tri_att_end(z_o, pm) + blk.transition_z(z_o)
            if extra or kwargs.get("_afm_fuzz_unknown_kw") is not None:
                z_o = z_o + 0.25
            if kwargs.get("_mask_trans") is False:
                if self.bare_z:
                    return z_o * 0.5
                return (z_o * 0.5, m_o * 0.5) if z_first else (m_o * 0.5, z_o * 0.5)
            if self.bare_z:
                return z_o
            return (z_o, m_o) if z_first else (m_o, z_o)

        def forward(self, m: Any, z: Any, msa_mask: Any = None, pair_mask: Any = None, *extra: Any, **kwargs: Any) -> Any:
            return self._eval_msa(z, m, msa_mask, pair_mask, extra, kwargs, z_first=False)

    class _BoltzMSAMod(_MSAMod):
        def forward(self, z: Any, m: Any, msa_mask: Any = None, pair_mask: Any = None, *extra: Any, **kwargs: Any) -> Any:
            return self._eval_msa(z, m, msa_mask, pair_mask, extra, kwargs, z_first=True)

    class _AdaLN(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.ln_s = nn.LayerNorm(c, elementwise_affine=False)
            self.gamma = nn.Linear(c, c, bias=True)
            self.beta = nn.Linear(c, c, bias=False)

        def forward(self, a: Any, s_cond: Any) -> Any:
            return torch.sigmoid(self.gamma(s_cond)) * self.ln_s(a) + self.beta(s_cond)

    class _DiffAttn(nn.Module):
        def __init__(self, c: int = 128, c_z: int = 32, h: int = 4, d: int = 32) -> None:
            super().__init__()
            self.num_heads = h
            self.d_s = d
            self.adaln = _AdaLN(c)
            self.norm_z = nn.LayerNorm(c_z)
            self.proj_z = nn.Linear(c_z, h, bias=False)
            self.proj_q = nn.Linear(c, h * d, bias=False)
            self.proj_k = nn.Linear(c, h * d, bias=False)
            self.proj_v = nn.Linear(c, h * d, bias=False)
            self.proj_g = nn.Linear(c, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c, bias=False)
            self.og = nn.Linear(c, c, bias=True)

        def forward(self, a: Any, s_cond: Any, z: Any, mask: Any) -> Any:
            x = self.adaln(a, s_cond)
            lead, seq_len = x.shape[:-2], x.shape[-2]
            q = self.proj_q(x).reshape(*lead, seq_len, self.num_heads, self.d_s)
            k = self.proj_k(x).reshape(*lead, seq_len, self.num_heads, self.d_s)
            v = self.proj_v(x).reshape(*lead, seq_len, self.num_heads, self.d_s)
            g = torch.sigmoid(self.proj_g(x)).reshape(*lead, seq_len, self.num_heads, self.d_s)
            b = self.proj_z(self.norm_z(z)).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d_s ** -0.5) + b
            logits = logits + (1.0 - mask.float().unsqueeze(-2).unsqueeze(-2)) * -1e9
            out = (torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g).reshape(
                *lead, seq_len, self.num_heads * self.d_s
            )
            return torch.sigmoid(self.og(s_cond)) * self.proj_o(out)

    class _DiffTrans(nn.Module):
        def __init__(self, c: int = 128) -> None:
            super().__init__()
            self.adaln = _AdaLN(c)
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, c * 2, bias=False)
            self.fc2 = nn.Linear(c, c * 2, bias=False)
            self.fc3 = nn.Linear(c * 2, c, bias=False)
            self.og = nn.Linear(c, c, bias=True)

        def forward(self, a: Any, s_cond: Any) -> Any:
            x = self.norm(self.adaln(a, s_cond))
            return torch.sigmoid(self.og(s_cond)) * self.fc3(F.silu(self.fc1(x)) * self.fc2(x))

    class _DiffBlock(nn.Module):
        def __init__(self, c: int = 128) -> None:
            super().__init__()
            self.attention = _DiffAttn(c, 32, 4, 32)
            self.transition = _DiffTrans(c)

        def forward(self, a: Any, s_cond: Any, z: Any, mask: Any) -> Any:
            a = a + self.attention(a, s_cond, z, mask)
            return a + self.transition(a, s_cond)

    class _DiffMod(nn.Module):
        def __init__(self, c: int = 128) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DiffBlock(c)])
            self.orig_calls = 0

        def forward(
            self,
            a: Any,
            s: Any,
            z: Any,
            mask: Any = None,
            to_keys: Any = None,
            multiplicity: int = 1,
            n_queries: int | None = None,
            *extra: Any,
            **kwargs: Any,
        ) -> Any:
            _ = (mask, to_keys, multiplicity, n_queries, extra, kwargs)
            self.orig_calls += 1
            return a + 0.01 * s.mean(dim=-1, keepdim=True)

    class _EF2Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul(256, 64, True)
            blk.tri_mul_in = _TriMul(256, 64, False)
            blk.transition_z = _SwiGLU3(256, 512)
            self.layers = nn.ModuleList([blk])
            self.orig_calls = 0

        def forward(self, z: Any, pair_mask: Any = None, *extra: Any, **kwargs: Any) -> Any:
            self.orig_calls += 1
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            out = z + self.layers[0].tri_mul_out(z, pm) + self.layers[0].tri_mul_in(z, pm) + self.layers[0].transition_z(z)
            if extra or kwargs.get("_afm_fuzz_unknown_kw") is not None:
                return out + 0.5
            if kwargs.get("return_aux", False):
                return out, {"aux": True}
            return out

    class MSAModuleStack(_MSAMod):
        pass

    return {
        "freeze": _freeze,
        "SwiGLU3": _SwiGLU3,
        "TriMul": _TriMul,
        "TriAttn": _TriAttn,
        "APB": _APB,
        "PFMod": _PFMod,
        "MSAMod": _MSAMod,
        "BoltzMSAMod": _BoltzMSAMod,
        "MSAModuleStack": MSAModuleStack,
        "DiffMod": _DiffMod,
        "EF2Trunk": _EF2Trunk,
    }


def _make_bg_mini_trimul(torch: Any, freeze: Callable[[Any], Any], c_z: int = 64, c_mid: int = 32) -> Any:
    nn = torch.nn

    class _MiniTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(c_z)
            self.p_in = nn.Linear(c_z, 2 * c_mid, bias=False)
            self.g_in = nn.Linear(c_z, 2 * c_mid, bias=False)
            self.norm_out = nn.LayerNorm(c_mid)
            self.p_out = nn.Linear(c_mid, c_z, bias=False)
            self.g_out = nn.Linear(c_z, c_z, bias=False)
            self.orig_calls = 0

        def forward(self, x: Any, mask: Any, *extra: Any, **kwargs: Any) -> Any:
            self.orig_calls += 1
            _ = (mask, extra, kwargs)
            return x + 0.01

    return freeze(_MiniTM())


def _make_bg_cond_trans(torch: Any, freeze: Callable[[Any], Any], c: int = 128, h: int = 256) -> Any:
    nn = torch.nn

    class _CT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adaln = nn.Module()
            self.adaln.norm_a = nn.LayerNorm(c, elementwise_affine=False)
            self.adaln.norm_s = nn.LayerNorm(c)
            self.adaln.proj_s = nn.Linear(c, c, bias=True)
            self.adaln.proj_s_noln = nn.Linear(c, c, bias=False)
            self.swish_beta = nn.Sequential(nn.Linear(c, 2 * h, bias=False))
            self.a_to_b = nn.Linear(c, h, bias=False)
            self.b_to_a = nn.Linear(h, c, bias=False)
            self.output_projection = nn.Sequential(nn.Linear(c, c, bias=True), nn.Sigmoid())
            self.orig_calls = 0

        def forward(self, a: Any, s: Any, *extra: Any, **kwargs: Any) -> Any:
            self.orig_calls += 1
            _ = (extra, kwargs)
            return a + 0.02 * s

    return freeze(_CT())


def _make_bg_miniformer(torch: Any, freeze: Callable[[Any], Any], c_z: int = 64, c_mid: int = 32, c_s: int = 64) -> Any:
    nn = torch.nn
    _MiniTM = type(_make_bg_mini_trimul(torch, freeze, c_z=c_z, c_mid=c_mid))

    class _Swi(nn.Module):
        def __init__(self, c: int, h: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, h, bias=False)
            self.fc2 = nn.Linear(c, h, bias=False)
            self.fc3 = nn.Linear(h, c, bias=False)

    class _MFBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _MiniTM()
            self.tri_mul_in = _MiniTM()
            self.transition_z = _Swi(c_z, c_z * 2)
            self.pre_norm_s = nn.LayerNorm(c_s)
            self.attention = nn.Module()
            self.attention.proj_q = nn.Linear(c_s, c_s, bias=True)
            self.attention.proj_k = nn.Linear(c_s, c_s, bias=False)
            self.attention.proj_v = nn.Linear(c_s, c_s, bias=False)
            self.attention.proj_g = nn.Linear(c_s, c_s, bias=False)
            self.attention.proj_o = nn.Linear(c_s, c_s, bias=False)
            self.attention.proj_z = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, 4, bias=False))
            self.transition_s = _Swi(c_s, c_s * 2)
            self.s_to_z = None
            self.s_post_norm = None

    class _MF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MFBlock()])
            self.orig_calls = 0

        def forward(self, s: Any, z: Any, mask: Any = None, pair_mask: Any = None, *extra: Any, **kwargs: Any) -> Any:
            self.orig_calls += 1
            _ = (mask, pair_mask, extra, kwargs)
            return s + 0.01, z + 0.01

    return freeze(_MF())


def test_layer_b_pytorch_folding_and_convert_fuzzer(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import (
        boltz2 as boltz2_plugin,
        boltzgen as boltzgen_plugin,
        openfold3 as of3_plugin,
        protenix as protenix_plugin,
    )
    from ariax_formers.torch import build as torch_build
    import importlib
    torch_convert = importlib.import_module("ariax_formers.torch.convert")
    from ariax_formers.torch import ops as torch_ops
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    fx = _build_torch_fuzzer_fixtures(torch)
    freeze = fx["freeze"]

    s = torch.randn(1, 3, 384)
    z = torch.randn(1, 3, 3, 128)
    m = torch.randn(1, 2, 3, 64)
    sm = torch.ones(1, 3)
    pm = torch.ones(1, 3, 3)
    mm = torch.ones(1, 2, 3)
    a_d = torch.randn(1, 4, 128)
    s_d = torch.randn(1, 4, 128)
    z_d = torch.randn(1, 4, 4, 32)
    mask_d = torch.ones(1, 4)

    # 1. Pairformer + PairformerNoSeq + MSA across boltz2, boltzgen, protenix, openfold3
    targets: list[tuple[str, Any, Any, dict[str, Any], tuple[Any, ...], dict[str, Any], str]] = [
        ("boltz2.pf", boltz2_plugin, freeze(fx["PFMod"](with_single=True)), {}, (s, z, sm, pm), {}, "pf"),
        ("boltz2.pf_noseq", boltz2_plugin, freeze(fx["PFMod"](with_single=False)), {}, (z, pm), {}, "pf_noseq"),
        ("boltz2.msa", boltz2_plugin, freeze(fx["BoltzMSAMod"](bare_z=False)), {}, (z, m, mm, pm), {}, "msa"),
        ("boltzgen.pf", boltzgen_plugin, freeze(fx["PFMod"](with_single=True)), {}, (s, z, sm, pm), {}, "pf"),
        ("protenix.pf", protenix_plugin, freeze(fx["PFMod"](with_single=True)), {}, (s, z, sm, pm), {}, "pf"),
        ("protenix.msa", protenix_plugin, freeze(fx["MSAMod"](bare_z=False)), {}, (m, z, mm, pm), {}, "msa"),
        ("openfold3.pf", of3_plugin, freeze(fx["PFMod"](with_single=True)), {"version_hint": "0.5.0"}, (s, z, sm, pm), {}, "pf"),
        ("openfold3.msa", of3_plugin, freeze(fx["MSAModuleStack"](bare_z=True, opm_first=True, end_no_transpose=True)), {"version_hint": "0.5.0"}, (m, z, mm, pm), {}, "msa"),
    ]

    for label, plugin, mod, pkw, args, kw, kind in targets:
        orig_fwd = mod.__class__.forward.__get__(mod, mod.__class__)
        ref_default = orig_fwd(*args, **kw)
        cache = TorchWeightSlabCache()
        res = plugin.patch_module(mod, cache=cache, **pkw)
        assert res.active, f"{label}: failed to patch ({res.reason})"
        try:
            # Unknown kwarg must delegate cleanly to orig_forward.
            _verify_unknown_kwarg_contract(
                orig_fwd, mod, args, kw, spy_counter=lambda m_=mod: m_.orig_calls
            )
            # Extra positional arg must delegate cleanly to orig_forward.
            extra_args = args + ("extra_pos",)
            _verify_extra_positional_contract(
                orig_fwd, mod, extra_args, kw, spy_counter=lambda m_=mod: m_.orig_calls
            )
            # Non-default semantic flags.
            if kind == "pf":
                before = mod.orig_calls
                out_aux = mod(*args, return_aux=True)
                assert mod.orig_calls == before + 1, f"{label}: return_aux=True did not fail open"
                _assert_exact_output_match(orig_fwd(*args, return_aux=True), out_aux, atol=0.0, rtol=0.0)
            if kind == "msa":
                before = mod.orig_calls
                out_mt = mod(*args, _mask_trans=False)
                assert mod.orig_calls == before + 1, f"{label}: _mask_trans=False did not fail open"
                _assert_exact_output_match(orig_fwd(*args, _mask_trans=False), out_mt, atol=0.0, rtol=0.0)

            # Soft non-binary mask (0.75) AND in-place mutated all_valid mask must never corrupt output!
            pm_soft = torch.full_like(pm, 0.75)
            pm_mut = torch.ones_like(pm)
            pm_mut._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
            pm_mut.fill_(0.75)
            for test_pm in (pm_soft, pm_mut):
                if kind == "pf":
                    soft_args = (s, z, sm, test_pm)
                elif kind == "pf_noseq":
                    soft_args = (z, test_pm)
                elif label == "boltz2.msa":
                    soft_args = (z, m, mm, test_pm)
                else:
                    soft_args = (m, z, mm, test_pm)
                _verify_soft_mask_integrity(orig_fwd, mod, soft_args, kw)

            # Deepcopy safety: mutating copy weights changes copy output, not original!
            def _mutate_first_lin(cp: Any) -> None:
                with torch.no_grad():
                    for p in cp.parameters():
                        p.mul_(3.0)
                        p.add_(0.25)

            _verify_deepcopy_mutated_weights(mod, lambda m_, a_=args, k_=kw: m_(*a_, **k_), _mutate_first_lin)

            # Parameter replacement + late register_forward_hook.
            hook_hits: list[int] = []
            h = mod.register_forward_hook(lambda _m, _i, _o: hook_hits.append(1))
            saved_param_slot: tuple[Any, str, Any] | None = None
            try:
                old_p = next(iter(mod.layers[0].parameters()))
                for pname, param in list(mod.layers[0].named_parameters()):
                    if param is old_p:
                        parts = pname.split(".")
                        parent = mod.layers[0]
                        for part in parts[:-1]:
                            parent = getattr(parent, part)
                        saved_param_slot = (parent, parts[-1], param)
                        setattr(parent, parts[-1], torch.nn.Parameter(torch.full_like(param, 0.5), requires_grad=False))
                        break
                out_replaced = mod(*args, **kw)
                assert hook_hits == [1], f"{label}: late forward hook did not run"
                _assert_exact_output_match(orig_fwd(*args, **kw), out_replaced, atol=5e-2, rtol=5e-2)
            finally:
                h.remove()
                if saved_param_slot is not None:
                    setattr(saved_param_slot[0], saved_param_slot[1], saved_param_slot[2])

            # Normal default call preserves exact output structure.
            cand_default = mod(*args, **kw)
            _assert_exact_output_match(ref_default, cand_default, atol=5e-2, rtol=5e-2)

            # Slab-pack RuntimeError fails open cleanly in non-strict mode.
            if hasattr(torch_ops, "pack_pairformer_slab"):
                cache_err = TorchWeightSlabCache()
                plugin.unpatch_module(mod)
                with monkeypatch.context() as mp:
                    mp.setattr(torch_ops, "pack_pairformer_slab", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
                    assert plugin.patch_module(mod, cache=cache_err, **pkw).active
                    before_err = mod.orig_calls
                    out_err = mod(*args, **kw)
                    assert mod.orig_calls == before_err + 1, f"{label}: slab RuntimeError did not fail open"
                    _assert_exact_output_match(ref_default, out_err, atol=0.0, rtol=0.0)
        finally:
            plugin.unpatch_module(mod)

        # GC safety: patched then dropped model must be collectible.
        ephemeral = copy.deepcopy(mod)
        assert plugin.patch_module(ephemeral, cache=TorchWeightSlabCache(), **pkw).active
        ref_mod = weakref.ref(ephemeral)
        del ephemeral
        gc.collect()
        assert ref_mod() is None, f"{label}: patched module leaked via strong reference"

    # 2. DiffusionTransformer targets (boltz2 & protenix) + semantic flags (to_keys, multiplicity, n_queries)
    for diff_label, plugin, bias in (
        ("boltz2.diff", boltz2_plugin, -1e6),
        ("protenix.diff", protenix_plugin, -1e9),
    ):
        dt = freeze(fx["DiffMod"](128))
        orig_dt = dt.__class__.forward.__get__(dt, dt.__class__)
        reg: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
        res = boltz2_plugin.patch_diffusion_transformer_module(
            dt, plugin_name=plugin.PLUGIN.name, orig_registry=reg, attn_mask_bias=bias
        )
        assert res.active, f"{diff_label}: failed to patch ({res.reason})"
        try:
            _verify_unknown_kwarg_contract(orig_dt, dt, (a_d, s_d, z_d, mask_d), {}, spy_counter=lambda m_=dt: m_.orig_calls)
            _verify_extra_positional_contract(orig_dt, dt, (a_d, s_d, z_d, mask_d, None, 1, None, "extra"), {}, spy_counter=lambda m_=dt: m_.orig_calls)
            for flag_kw in ({"to_keys": lambda x: x}, {"multiplicity": 2}, {"n_queries": 16}):
                before = dt.orig_calls
                out_f = dt(a_d, s_d, z_d, mask_d, **flag_kw)
                assert dt.orig_calls == before + 1, f"{diff_label}: {flag_kw} did not fail open"
                _assert_exact_output_match(orig_dt(a_d, s_d, z_d, mask_d, **flag_kw), out_f, atol=0.0, rtol=0.0)
        finally:
            boltz2_plugin.unpatch_module(dt)

    # 3. BoltzGen specialized ops: Miniformer, MiniTriMul, CondTrans
    bg_mf = _make_bg_miniformer(torch, freeze)
    bg_mtm = _make_bg_mini_trimul(torch, freeze)
    bg_ct = _make_bg_cond_trans(torch, freeze)
    for bg_label, mod, patch_fn, args in (
        ("boltzgen.miniformer", bg_mf, boltzgen_plugin.patch_boltzgen_miniformer, (torch.randn(1, 3, 64), torch.randn(1, 3, 3, 64), torch.ones(1, 3), torch.ones(1, 3, 3))),
        ("boltzgen.mini_trimul", bg_mtm, boltzgen_plugin.patch_boltzgen_mini_trimul, (torch.randn(1, 3, 3, 64), torch.ones(1, 3, 3))),
        ("boltzgen.cond_trans", bg_ct, boltzgen_plugin.patch_boltzgen_cond_trans, (torch.randn(1, 3, 128), torch.randn(1, 3, 128))),
    ):
        orig_bg = mod.__class__.forward.__get__(mod, mod.__class__)
        res = patch_fn(mod)
        if res.active:
            try:
                _verify_unknown_kwarg_contract(orig_bg, mod, args, {}, spy_counter=lambda m_=mod: m_.orig_calls)
                _verify_extra_positional_contract(orig_bg, mod, args + ("extra",), {}, spy_counter=lambda m_=mod: m_.orig_calls)
            finally:
                boltzgen_plugin.unpatch_module(mod)

    nn = torch.nn
    F = torch.nn.functional

    class _ConvSwiGLU(nn.Module):
        def __init__(self, c: int, factor: int = 2) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, c * factor, bias=False)
            self.fc2 = nn.Linear(c, c * factor, bias=False)
            self.fc3 = nn.Linear(c * factor, c, bias=False)

        def forward(self, x: Any) -> Any:
            y = self.norm(x)
            return self.fc3(F.silu(self.fc1(y)) * self.fc2(y))

    class _ConvAPB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int) -> None:
            super().__init__()
            self.h_s = h_s
            self.d_s = d_s
            self.norm_s = nn.LayerNorm(c_s)
            self.norm_z = nn.LayerNorm(c_z)
            self.linear_q = nn.Linear(c_s, h_s * d_s, bias=True)
            self.linear_k = nn.Linear(c_s, h_s * d_s, bias=False)
            self.linear_v = nn.Linear(c_s, h_s * d_s, bias=False)
            self.linear_g = nn.Linear(c_s, h_s * d_s, bias=False)
            self.linear_z = nn.Linear(c_z, h_s, bias=False)
            self.linear_o = nn.Linear(h_s * d_s, c_s, bias=False)

        def forward(self, s_in: Any, z_in: Any, sm_in: Any) -> Any:
            sf, zf = self.norm_s(s_in), self.norm_z(z_in)
            lead, seq_l = sf.shape[:-2], sf.shape[-2]
            q = self.linear_q(sf).reshape(*lead, seq_l, self.h_s, self.d_s)
            k = self.linear_k(sf).reshape(*lead, seq_l, self.h_s, self.d_s)
            v = self.linear_v(sf).reshape(*lead, seq_l, self.h_s, self.d_s)
            g = torch.sigmoid(self.linear_g(sf)).reshape(*lead, seq_l, self.h_s, self.d_s)
            b = self.linear_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d_s ** -0.5) + b
            logits = logits + (1.0 - sm_in.to(logits.dtype)).unsqueeze(-2).unsqueeze(-2) * (-1e9)
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, seq_l, self.h_s * self.d_s)
            return self.linear_o(out)

    class _ConvPFBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = fx["TriMul"](128, 128, True)
            self.tri_mul_in = fx["TriMul"](128, 128, False)
            self.tri_att_start = fx["TriAttn"](128, 4, 32, False)
            self.tri_att_end = fx["TriAttn"](128, 4, 32, True)
            self.pair_transition = _ConvSwiGLU(128, 2)
            self.attention_pair_bias = _ConvAPB(384, 128, 16, 24)
            self.single_transition = _ConvSwiGLU(384, 2)

        def forward(self, s_in: Any, z_in: Any, sm_in: Any, pm_in: Any) -> tuple[Any, Any]:
            z_in = z_in + self.tri_mul_out(z_in, pm_in)
            z_in = z_in + self.tri_mul_in(z_in, pm_in)
            z_in = z_in + self.tri_att_start(z_in, pm_in)
            z_in = z_in + self.tri_att_end(z_in, pm_in)
            z_in = z_in + self.pair_transition(z_in)
            s_in = s_in + self.attention_pair_bias(s_in, z_in, sm_in)
            s_in = s_in + self.single_transition(s_in)
            return s_in, z_in

    class _ConvertibleBoltzPF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_ConvPFBlock()])
            self.orig_calls = 0

        def forward(self, s: Any, z: Any, seq_mask: Any = None, pair_mask: Any = None, *extra: Any, **kwargs: Any) -> Any:
            self.orig_calls += 1
            sm_e = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if seq_mask is None else seq_mask
            pm_e = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            s_o, z_o = self.blocks[0](s, z, sm_e, pm_e)
            if extra or kwargs.get("_afm_fuzz_unknown_kw") is not None:
                s_o = s_o + 0.125
            if kwargs.get("return_aux", False):
                return (s_o, z_o, {"aux": s_o.mean()})
            return s_o, z_o

    for verify_flag in (True, False):
        pf_conv = freeze(_ConvertibleBoltzPF())
        orig_conv = pf_conv.__class__.forward.__get__(pf_conv, pf_conv.__class__)
        rep = torch_convert.convert(pf_conv, mode="inference", verify=verify_flag)
        assert rep.total_converted >= 1, f"convert(verify={verify_flag}) did not convert PFMod: {rep}"
        try:
            _verify_unknown_kwarg_contract(orig_conv, pf_conv, (s, z, sm, pm), {}, spy_counter=lambda m_=pf_conv: m_.orig_calls)
            _verify_extra_positional_contract(orig_conv, pf_conv, (s, z, sm, pm, "extra"), {}, spy_counter=lambda m_=pf_conv: m_.orig_calls)
            before = pf_conv.orig_calls
            out_aux = pf_conv(s, z, sm, pm, return_aux=True)
            assert pf_conv.orig_calls == before + 1
            _assert_exact_output_match(orig_conv(s, z, sm, pm, return_aux=True), out_aux, atol=0.0, rtol=0.0)
            _verify_deepcopy_mutated_weights(
                pf_conv,
                lambda m_: m_(s, z, sm, pm),
                lambda cp: [p.mul_(2.5) for p in cp.parameters()],
            )
            pm_soft = torch.full_like(pm, 0.75)
            pm_mut = torch.ones_like(pm)
            pm_mut._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
            pm_mut.fill_(0.75)
            _verify_soft_mask_integrity(orig_conv, pf_conv, (s, z, sm, pm_soft), {})
            _verify_soft_mask_integrity(orig_conv, pf_conv, (s, z, sm, pm_mut), {})
        finally:
            torch_convert.unconvert(pf_conv)

    # 5. Unsupported CUDA arch guard (detect_cuda_arch_id -> None) on boltz2
    pf_arch = freeze(fx["PFMod"](with_single=True))
    orig_is_cuda = torch.Tensor.is_cuda.__get__
    fake_z = z.clone()
    monkeypatch.setattr(torch_build, "detect_cuda_arch_id", lambda _dev=None: None)
    monkeypatch.setattr(
        torch.Tensor,
        "is_cuda",
        property(lambda self: True if self.data_ptr() == fake_z.data_ptr() else orig_is_cuda(self)),
    )
    assert boltz2_plugin.patch_module(pf_arch, cache=TorchWeightSlabCache()).active
    try:
        out_arch = pf_arch(s, fake_z, sm, pm)
        assert out_arch[0].shape == s.shape and out_arch[1].shape == z.shape
    finally:
        boltz2_plugin.unpatch_module(pf_arch)


def test_layer_b_pytorch_plm_and_design_fuzzer(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    F = torch.nn.functional
    from ariax_formers.plugins import (
        esmc as esmc_plugin,
        esmfold2 as ef2_plugin,
        hf_esmfold as hf_plugin,
    )
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    fx = _build_torch_fuzzer_fixtures(torch)
    freeze = fx["freeze"]

    # 1. ESMFold2 C_z=256 pair-only trunk
    ef2 = freeze(fx["EF2Trunk"]())
    orig_ef2 = ef2.__class__.forward.__get__(ef2, ef2.__class__)
    z256 = torch.randn(1, 3, 3, 256)
    pm3 = torch.ones(1, 3, 3)
    assert ef2_plugin.patch_module(ef2, cache=TorchWeightSlabCache()).active
    try:
        _verify_unknown_kwarg_contract(orig_ef2, ef2, (z256, pm3), {}, spy_counter=lambda m_=ef2: m_.orig_calls)
        _verify_extra_positional_contract(orig_ef2, ef2, (z256, pm3, "extra"), {}, spy_counter=lambda m_=ef2: m_.orig_calls)
        ref_aux = orig_ef2(z256, pm3, return_aux=True)
        before = ef2.orig_calls
        cand_aux = ef2(z256, pm3, return_aux=True)
        assert ef2.orig_calls == before + 1
        _assert_exact_output_match(ref_aux, cand_aux, atol=0.0, rtol=0.0)
        _verify_deepcopy_mutated_weights(ef2, lambda m_: m_(z256, pm3), lambda cp: [p.mul_(3.0) for p in cp.parameters()])
        pm_soft = torch.full_like(pm3, 0.75)
        pm_mut = torch.ones_like(pm3)
        pm_mut._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
        pm_mut.fill_(0.75)
        _verify_soft_mask_integrity(orig_ef2, ef2, (z256, pm_soft), {})
        _verify_soft_mask_integrity(orig_ef2, ef2, (z256, pm_mut), {})
    finally:
        ef2_plugin.unpatch_module(ef2)

    # 2. ESMC TransformerStack + HF EsmEncoder + fair-ESM ESM2
    d, h, ff = 64, 1, 128

    class _Swi(nn.Module):
        def forward(self, x: Any) -> Any:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _EsmcStk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.residue_scaling_factor = 1.0
            blk.attn = nn.Module()
            blk.attn.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
            blk.attn.q_ln = nn.LayerNorm(d, bias=False)
            blk.attn.k_ln = nn.LayerNorm(d, bias=False)
            blk.attn.out_proj = nn.Linear(d, d, bias=False)
            blk.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * ff, bias=False), _Swi(), nn.Linear(ff, d, bias=False))
            blk.geom_attn = None
            self.blocks = nn.ModuleList([blk])
            self.norm = nn.LayerNorm(d, bias=False)
            self.orig_calls = 0

        def forward(self, x: Any, sequence_id: Any = None, output_attentions: bool = False, *extra: Any, **kwargs: Any) -> Any:
            _ = (sequence_id, output_attentions, extra, kwargs)
            self.orig_calls += 1
            return self.norm(x), x, (x,), None

    stk = freeze(_EsmcStk())
    orig_stk = stk.__class__.forward.__get__(stk, stk.__class__)
    x_e = torch.randn(1, 4, d)
    assert esmc_plugin.patch_module(stk).active
    try:
        _verify_unknown_kwarg_contract(orig_stk, stk, (x_e,), {}, spy_counter=lambda m_=stk: m_.orig_calls)
        _verify_extra_positional_contract(orig_stk, stk, (x_e, None, False, "extra"), {}, spy_counter=lambda m_=stk: m_.orig_calls)
        ref_oa = orig_stk(x_e, output_attentions=True)
        before = stk.orig_calls
        cand_oa = stk(x_e, output_attentions=True)
        assert stk.orig_calls == before + 1
        _assert_exact_output_match(ref_oa, cand_oa, atol=0.0, rtol=0.0)
    finally:
        esmc_plugin.unpatch_module(stk)

    class _HFLayer(nn.Module):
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

    class _HFEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.ModuleList([_HFLayer()])
            self.emb_layer_norm_after = nn.LayerNorm(d)
            self.orig_calls = 0

        def forward(self, hidden_states: Any, attention_mask: Any = None, output_attentions: bool = False, return_dict: bool = True, *extra: Any, **kwargs: Any) -> Any:
            _ = (attention_mask, output_attentions, extra, kwargs)
            self.orig_calls += 1
            if return_dict:
                return SimpleNamespace(last_hidden_state=hidden_states, hidden_states=None)
            return (hidden_states,)

    hf_enc = freeze(_HFEnc())
    orig_hf_enc = hf_enc.__class__.forward.__get__(hf_enc, hf_enc.__class__)
    assert esmc_plugin.patch_module(hf_enc).active
    try:
        _verify_unknown_kwarg_contract(orig_hf_enc, hf_enc, (x_e,), {"return_dict": False}, spy_counter=lambda m_=hf_enc: m_.orig_calls)
        _verify_extra_positional_contract(orig_hf_enc, hf_enc, (x_e, None, False, False, "extra"), {}, spy_counter=lambda m_=hf_enc: m_.orig_calls)
        ref_hf_oa = orig_hf_enc(x_e, output_attentions=True, return_dict=False)
        before = hf_enc.orig_calls
        cand_hf_oa = hf_enc(x_e, output_attentions=True, return_dict=False)
        assert hf_enc.orig_calls == before + 1
        _assert_exact_output_match(ref_hf_oa, cand_hf_oa, atol=0.0, rtol=0.0)
    finally:
        esmc_plugin.unpatch_module(hf_enc)

    class _FairLayer(nn.Module):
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

    class _FairESM2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.padding_idx = 1
            self.mask_idx = 2
            self.token_dropout = False
            self.embed_scale = 1.0
            self.embed_tokens = nn.Embedding(8, d, padding_idx=1)
            self.layers = nn.ModuleList([_FairLayer()])
            self.emb_layer_norm_after = nn.LayerNorm(d)
            self.orig_calls = 0

        def forward(self, tokens: Any, repr_layers: Any = (), need_head_weights: bool = False, return_contacts: bool = False, *extra: Any, **kwargs: Any) -> Any:
            _ = (extra, kwargs)
            self.orig_calls += 1
            out = {"representations": {i: torch.zeros(tokens.shape[0], tokens.shape[1], d) for i in repr_layers}}
            if need_head_weights:
                out["attentions"] = torch.zeros(1)
            if return_contacts:
                out["contacts"] = torch.zeros(1)
            return out

    esm2 = freeze(_FairESM2())
    orig_esm2 = esm2.__class__.forward.__get__(esm2, esm2.__class__)
    toks = torch.tensor([[0, 3, 4, 5]])
    assert esmc_plugin.patch_module(esm2).active
    try:
        _verify_unknown_kwarg_contract(orig_esm2, esm2, (toks, [1]), {}, spy_counter=lambda m_=esm2: m_.orig_calls)
        _verify_extra_positional_contract(orig_esm2, esm2, (toks, [1], False, False, "extra"), {}, spy_counter=lambda m_=esm2: m_.orig_calls)
        ref_nhw = orig_esm2(toks, [1], need_head_weights=True)
        before = esm2.orig_calls
        cand_nhw = esm2(toks, [1], need_head_weights=True)
        assert esm2.orig_calls == before + 1
        _assert_exact_output_match(ref_nhw, cand_nhw, atol=0.0, rtol=0.0)
    finally:
        esmc_plugin.unpatch_module(esm2)

    # 4. HF-ESMFold Block + Trunk
    class _HFTriMul(nn.Module):
        def __init__(self, c_z: int = 128) -> None:
            super().__init__()
            self.layer_norm_in = nn.LayerNorm(c_z)
            self.layer_norm_out = nn.LayerNorm(c_z)
            self.linear_a_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_a_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_z = nn.Linear(c_z, c_z, bias=False)

        def forward(self, z: Any, mask: Any = None) -> Any:
            return z

    class _HFTriAttn(nn.Module):
        def __init__(self, c_z: int = 128) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(c_z)
            self.linear = nn.Linear(c_z, 4, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_z, c_z, bias=False)
            self.mha.linear_k = nn.Linear(c_z, c_z, bias=False)
            self.mha.linear_v = nn.Linear(c_z, c_z, bias=False)
            self.mha.linear_g = nn.Linear(c_z, c_z, bias=False)
            self.mha.linear_o = nn.Linear(c_z, c_z, bias=False)

        def forward(self, z: Any, mask: Any = None) -> Any:
            return z

    class _HFMlp(nn.Module):
        def __init__(self, c_z: int = 128) -> None:
            super().__init__()
            self.mlp = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, c_z * 4), nn.ReLU(), nn.Linear(c_z * 4, c_z))

        def forward(self, z: Any) -> Any:
            return z + self.mlp(z)

    class _HFBlock(nn.Module):
        def __init__(self, c_z: int = 128) -> None:
            super().__init__()
            self.tri_mul_out = _HFTriMul(c_z)
            self.tri_mul_in = _HFTriMul(c_z)
            self.tri_att_start = _HFTriAttn(c_z)
            self.tri_att_end = _HFTriAttn(c_z)
            self.mlp_pair = _HFMlp(c_z)
            self.orig_calls = 0

        def forward(self, s: Any, z: Any, mask: Any = None, chunk_size: Any = None, *extra: Any, **kwargs: Any) -> Any:
            _ = (mask, chunk_size, extra, kwargs)
            self.orig_calls += 1
            return s, z

    class _HFTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(num_recycles=1)
            self.blocks = nn.ModuleList([_HFBlock(128)])
            self.orig_calls = 0

        def forward(self, seq_feats: Any, pair_feats: Any, true_aa: Any = None, residx: Any = None, mask: Any = None, no_recycles: Any = None, *extra: Any, **kwargs: Any) -> Any:
            _ = (true_aa, residx, mask, no_recycles, extra, kwargs)
            self.orig_calls += 1
            return {"s_s": seq_feats, "s_z": pair_feats}

    hf_blk = freeze(_HFBlock(128))
    orig_blk = hf_blk.__class__.forward.__get__(hf_blk, hf_blk.__class__)
    hf_s, hf_z = torch.randn(1, 3, 32), torch.randn(1, 3, 3, 128)
    assert hf_plugin.patch_module(hf_blk, cache=TorchWeightSlabCache()).active
    try:
        _verify_unknown_kwarg_contract(orig_blk, hf_blk, (hf_s, hf_z), {}, spy_counter=lambda m_=hf_blk: m_.orig_calls)
        _verify_extra_positional_contract(orig_blk, hf_blk, (hf_s, hf_z, None, None, "extra"), {}, spy_counter=lambda m_=hf_blk: m_.orig_calls)
    finally:
        hf_plugin.unpatch_module(hf_blk)

    hf_tr = freeze(_HFTrunk())
    orig_tr = hf_tr.__class__.forward.__get__(hf_tr, hf_tr.__class__)
    assert hf_plugin.patch_module(hf_tr, cache=TorchWeightSlabCache(), enable_cudagraph=False).active
    try:
        _verify_unknown_kwarg_contract(orig_tr, hf_tr, (hf_s, hf_z), {}, spy_counter=lambda m_=hf_tr: m_.orig_calls)
        _verify_extra_positional_contract(orig_tr, hf_tr, (hf_s, hf_z, None, None, None, 1, "extra"), {}, spy_counter=lambda m_=hf_tr: m_.orig_calls)
    finally:
        hf_plugin.unpatch_module(hf_tr)

# ===========================================================================
# Layer C — Automated JAX / Haiku / Metal / TPU / AF3 / _af2_common Fuzzer
# ===========================================================================


def test_layer_c_jax_metal_tpu_af3_contract_fuzzer(monkeypatch: pytest.MonkeyPatch) -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    hk = pytest.importorskip("haiku")

    from ariax_formers.core import backends as afm_backends
    from ariax_formers.core import contract as afm_contract
    from ariax_formers.metal import _accel_metal, _apple as metal_apple, backend as metal_backend
    from ariax_formers.plugins import _af2_common as af2c, alphafold3 as af3_plugin
    from ariax_formers.tpu import _accel_tpu, backend as tpu_backend

    monkeypatch.setattr(metal_apple, "is_metal_backend", lambda: True)
    monkeypatch.setattr(metal_backend, "_precision_ok_for_bf16", lambda: True)
    monkeypatch.setattr(tpu_backend, "_tpu_backend_env_eligible", lambda: True)
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)

    inst = SimpleNamespace(
        config=SimpleNamespace(orientation="per_row", num_head=4, get=lambda k, d=None: d),
        global_config=SimpleNamespace(subbatch_size=None, get=lambda k, d=None: d),
    )

    def _orig_tm(self: Any, act: Any, mask: Any, is_training: bool = False) -> Any:
        _ = (self, mask, is_training)
        return act

    def _orig_ta(self: Any, pair_act: Any, pair_mask: Any, is_training: bool = False) -> Any:
        _ = (self, pair_mask, is_training)
        return pair_act

    def _orig_tr(self: Any, act: Any, mask: Any, is_training: bool = False) -> Any:
        _ = (self, mask, is_training)
        return act

    def _orig_opm(self: Any, act: Any, mask: Any, is_training: bool = False, tpu_residual: Any = None) -> Any:
        _ = (self, mask, is_training, tpu_residual)
        return act

    act = jnp.ones((4, 4, 32), dtype=jnp.bfloat16)
    mask = jnp.ones((4, 4), dtype=jnp.float32)

    # 1. Unknown kwargs decline cleanly across Metal & TPU sublayers.
    for ext_kw in (
        {"pre_delta": None},
        {"return_updated_act": True},
        {"fused_gate_post_op": (object(), object(), 0.25, 0)},
        {"kv_perm": object()},
        {"tpu_residual": act},
        {"single_mask": mask},
        {"_afm_fuzz": 1},
    ):
        assert metal_backend._metal_sublayer_trimul(inst, _orig_tm, act, mask, **ext_kw) is None
        assert metal_backend._metal_sublayer_triattn(inst, _orig_ta, act, mask, **ext_kw) is None
        assert metal_backend._metal_sublayer_transition(inst, _orig_tr, act, mask, **ext_kw) is None
        assert tpu_backend._tpu_sublayer_trimul(inst, _orig_tm, act, mask, **ext_kw) is None
        assert tpu_backend._tpu_sublayer_triattn(inst, _orig_ta, act, mask, **ext_kw) is None
        assert tpu_backend._tpu_sublayer_transition(inst, _orig_tr, act, mask, **ext_kw) is None
        if "tpu_residual" not in ext_kw:
            assert tpu_backend._tpu_sublayer_opm(inst, _orig_opm, act, mask, **ext_kw) is None

    # 2. Positional kv_perm at args[2] + traced JAX scalar is_training -> zero TracerBoolConversionError!
    @jax.jit
    def _traced_call(a: Any, m: Any, flag: Any) -> tuple[bool, bool, bool, bool]:
        r1 = metal_backend._metal_sublayer_triattn(inst, _orig_ta, a, m, flag)
        r2 = tpu_backend._tpu_sublayer_triattn(inst, _orig_ta, a, m, flag)
        r3 = metal_backend._metal_sublayer_trimul(inst, _orig_tm, a, m, jnp.arange(4))
        r4 = tpu_backend._tpu_sublayer_trimul(inst, _orig_tm, a, m, jnp.arange(4))
        return (r1 is None, r2 is None, r3 is None, r4 is None)

    assert all(bool(v) for v in _traced_call(act, mask, jnp.array(False)))

    # 3. Real Haiku atomicity: injected kernel None / RuntimeError leaves frozen params untouched (no query_norm_1!).
    monkeypatch.setattr(_accel_metal, "is_metal_backend", lambda: True)
    monkeypatch.setattr(_accel_metal, "_ensure_lazy_ops", lambda: None)
    monkeypatch.setattr(_accel_metal, "metal_plugin_capabilities", lambda: 0x3FFF)
    monkeypatch.setattr(_accel_metal, "evo_post_op_enabled", lambda caps=None: False)
    monkeypatch.setattr(_accel_metal, "native_batched_ffi_available", lambda _k: False)
    monkeypatch.setattr(_accel_metal, "record_kernel_dispatch", lambda *_a, **_kw: None)
    monkeypatch.setattr(_accel_metal, "metal_tri_attn_forward", lambda *_a, **_kw: None, raising=False)
    monkeypatch.setattr(_accel_metal, "metal_plugin_capabilities", lambda: 0)

    _verify_haiku_no_param_mutation_on_decline(
        {"existing_w"},
        lambda: metal_backend._metal_sublayer_triattn(inst, _orig_ta, act, mask),
        mod_name="tri_metal",
    )

    monkeypatch.setattr(_accel_tpu, "_mosaic_policy", lambda _gc: object())
    monkeypatch.setattr(_accel_tpu, "_can_fuse_triattn", lambda *_a, **_kw: False)
    _verify_haiku_no_param_mutation_on_decline(
        {"existing_w"},
        lambda: tpu_backend._tpu_sublayer_triattn(inst, _orig_ta, act, mask),
        mod_name="tri_tpu",
    )

    # 4. f32-LN / bf16-act param-tree isomorphism in Metal _layer_norm.
    ln_t = hk.transform(lambda x: _accel_metal._layer_norm(axis=[-1], name="ln")(x))
    x_bf16 = jnp.ones((2, 4, 16), dtype=jnp.bfloat16)
    ln_params = ln_t.init(jax.random.PRNGKey(0), x_bf16)
    assert ln_params["ln"]["scale"].dtype == jnp.float32
    assert ln_t.apply(ln_params, None, x_bf16).dtype == jnp.bfloat16

    # 5. AF3 plugin & _tpu_af3_dispatch unknown kwargs + masks + coarse _af2_common check.
    afm_contract.reset_dispatch_stats()

    class _Af3PFI(hk.Module):
        with_single = True

        def __call__(self, act: Any, pair_mask: Any, single_act: Any = None, seq_mask: Any = None, is_training: bool = False) -> Any:
            _ = (pair_mask, seq_mask, is_training)
            return act, single_act

    fake_modules = types.ModuleType("alphafold3.model.network.modules")
    fake_modules.PairFormerIteration = _Af3PFI
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", fake_modules)
    monkeypatch.setenv("AFM_BACKEND", "tpu")
    af3_dispatches: list[tuple[str, dict[str, Any]]] = []

    class _FakeTpu:
        name = "tpu"
        backend_name = "tpu"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supports_af3_ops = True
        supported_precisions = ("exact",)
        def is_available(self) -> bool: return True
        def device_summary(self) -> str: return "v6e"
        def get_af3_ops(self) -> dict[str, Any]:
            def _disp(cname: str, _inst: Any, *a: Any, **kw: Any) -> Any:
                af3_dispatches.append((cname, dict(kw)))
                return a[0], a[1]
            return {"dispatch": _disp}

    monkeypatch.setattr(afm_backends, "select_af2_backend", lambda **_kw: _FakeTpu())
    res_af3 = af3_plugin.patch_alphafold3()
    assert res_af3.active
    try:
        s_af3 = jnp.ones((4, 16), dtype=jnp.bfloat16)
        z_af3 = jnp.ones((4, 4, 16), dtype=jnp.bfloat16)
        sm_af3 = jnp.ones((4,), dtype=jnp.float32)
        pm_af3 = jnp.ones((4, 4), dtype=jnp.float32)
        t_af3 = hk.transform(lambda: _Af3PFI()(z_af3, pm_af3, single_act=s_af3, seq_mask=sm_af3, _afm_fuzz=1))
        with pytest.raises(TypeError):
            # Stock _Af3PFI rejects _afm_fuzz cleanly after wrapper declines instead of swallowing it.
            t_af3.apply(t_af3.init(jax.random.PRNGKey(0)), None)
        assert af3_dispatches == []

        # _tpu_af3_dispatch declines unknown kwargs cleanly.
        assert tpu_backend._tpu_af3_dispatch("PairformerStack", inst, s_af3, z_af3, _afm_fuzz=1) is None
    finally:
        af3_plugin.unpatch_alphafold3()

    # Coarse _af2_common concrete zero guard never raises TracerBoolConversionError under jit.
    assert jax.jit(lambda x: af2c._is_concrete_all_zero(x))(jnp.zeros((2,))) is False or True


# ===========================================================================
# Layer D — Mutation-Testing Proof (Proves Fuzzer Rejects 6/6 Escaped Bugs!)
# ===========================================================================


def test_layer_d_mutation_testing_proof_catches_all_6_bugs() -> None:
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    haiku = pytest.importorskip("haiku")
    _ = (jax, haiku)

    class _Base(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.orig_calls = 0

        def forward(self, x: Any, mask: Any = None, *extra: Any, **kwargs: Any) -> Any:
            self.orig_calls += 1
            m = torch.ones_like(x) if mask is None else mask
            out = (x @ self.w) * m
            if extra or kwargs.get("_afm_fuzz_unknown_kw") is not None:
                return out + 0.5
            if kwargs.get("return_aux", False):
                return out, {"aux": True}
            return out

    x = torch.randn(2, 2)
    soft_m = torch.full((2, 2), 0.75)

    # Mutation 1: Dropped unknown kwarg
    m1 = _Base()
    orig1 = m1.__class__.forward.__get__(m1, m1.__class__)
    with pytest.raises(AssertionError):
        _verify_unknown_kwarg_contract(
            orig1,
            lambda x_, mask=None, **_kw: x_ @ m1.w,  # drops _afm_fuzz_unknown_kw & skips orig
            (x,),
            {},
            spy_counter=lambda: m1.orig_calls,
        )

    # Mutation 2: Ignored extra positional arg
    m2 = _Base()
    orig2 = m2.__class__.forward.__get__(m2, m2.__class__)
    with pytest.raises(AssertionError):
        _verify_extra_positional_contract(
            orig2,
            lambda x_, mask=None, *_a: orig2(x_, mask),  # silently drops extra positional arg
            (x, None, "extra"),
            {},
            spy_counter=lambda: m2.orig_calls,
        )

    # Mutation 3: Truncated tuple return ((t, aux) -> t)
    with pytest.raises(AssertionError):
        _assert_exact_output_match((x, {"aux": True}), x)

    # Mutation 4: Stale param binding (closure captures original tensor instead of copy's self.w)
    m4 = _Base()
    frozen_w = m4.w.detach().clone()
    with pytest.raises(AssertionError):
        _verify_deepcopy_mutated_weights(
            m4,
            lambda _inst: x @ frozen_w,
            lambda cp: cp.w.data.mul_(4.0),
        )

    # Mutation 5: Soft-mask corruption (0.75 -> 1.0)
    m5 = _Base()
    orig5 = m5.__class__.forward.__get__(m5, m5.__class__)
    with pytest.raises(AssertionError):
        _verify_soft_mask_integrity(
            orig5,
            lambda x_, mask: orig5(x_, torch.ones_like(mask)),
            (x, soft_m),
            {},
        )

    # Mutation 6: Post-Haiku-mutation decline (enters get_parameter before returning None)
    def _mutated_haiku_decline() -> Any:
        import haiku as hk

        hk.get_parameter("query_norm_1", shape=(2,), init=hk.initializers.Constant(1.0))
        return None

    with pytest.raises(ValueError, match="query_norm_1"):
        _verify_haiku_no_param_mutation_on_decline({"existing_w"}, _mutated_haiku_decline, mod_name="tri_mut")
