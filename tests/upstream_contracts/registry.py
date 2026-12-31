# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Snapshot loader and faithful ``nn.Module`` reconstruction registry.

Loads frozen upstream contract JSON snapshots from ``tests/contracts/snapshots/``
and reconstructs lightweight CPU/meta ``nn.Module`` instances whose child names,
normalization classes (e.g. ``OpenFoldLayerNorm(create_offset=False)``),
asymmetric conditioning dimensions, ``forward`` signatures, and calling
conventions match the harvested upstream packages without downloading weights.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "contracts" / "snapshots"

_KIND_MAP: dict[str, inspect._ParameterKind] = {
    "POSITIONAL_ONLY": inspect.Parameter.POSITIONAL_ONLY,
    "POSITIONAL_OR_KEYWORD": inspect.Parameter.POSITIONAL_OR_KEYWORD,
    "VAR_POSITIONAL": inspect.Parameter.VAR_POSITIONAL,
    "KEYWORD_ONLY": inspect.Parameter.KEYWORD_ONLY,
    "VAR_KEYWORD": inspect.Parameter.VAR_KEYWORD,
}


@dataclass(frozen=True)
class SnapshotClass:
    """Single upstream class entry loaded from a contract snapshot JSON."""

    family: str
    package: str
    version: str
    module_path: str
    class_name: str
    qualname: str
    source_file: str
    plugin: str
    contract_key: str
    expected_op: str
    disposition: str
    init_signature: dict[str, Any] | None
    forward_signature: dict[str, Any] | None
    child_modules: tuple[dict[str, Any], ...]
    attributes: dict[str, Any]
    extra_methods: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.module_path}.{self.class_name}"


@dataclass(frozen=True)
class FamilySnapshot:
    """Top-level snapshot record for an upstream model family."""

    family: str
    package: str
    version: str
    commit: str
    source_kind: str
    upstream_repo: str
    trigger_modules: tuple[str, ...]
    classes: tuple[SnapshotClass, ...]

    def get_class(self, class_name: str, *, module_path: str | None = None) -> SnapshotClass:
        for cls in self.classes:
            if cls.class_name == class_name and (module_path is None or cls.module_path == module_path):
                return cls
        raise KeyError(f"Class {class_name!r} (module={module_path!r}) not found in {self.family!r}")


def load_snapshot(path: Path) -> FamilySnapshot:
    raw = json.loads(path.read_text(encoding="utf-8"))
    classes = tuple(
        SnapshotClass(
            family=raw["family"],
            package=raw["package"],
            version=raw["version"],
            module_path=c["module_path"],
            class_name=c["class_name"],
            qualname=c.get("qualname", c["class_name"]),
            source_file=c.get("source_file", ""),
            plugin=c["plugin"],
            contract_key=c["contract_key"],
            expected_op=c["expected_op"],
            disposition=c["disposition"],
            init_signature=c.get("init_signature"),
            forward_signature=c.get("forward_signature"),
            child_modules=tuple(c.get("child_modules", ())),
            attributes=dict(c.get("attributes", {})),
            extra_methods=dict(c.get("extra_methods", {})),
            notes=c.get("notes", ""),
        )
        for c in raw["classes"]
    )
    return FamilySnapshot(
        family=raw["family"],
        package=raw["package"],
        version=raw["version"],
        commit=raw.get("commit", "unknown"),
        source_kind=raw["source_kind"],
        upstream_repo=raw.get("upstream_repo", raw["package"]),
        trigger_modules=tuple(raw.get("trigger_modules", ())),
        classes=classes,
    )


def load_all_snapshots(snapshot_dir: Path = SNAPSHOT_DIR) -> dict[str, FamilySnapshot]:
    out: dict[str, FamilySnapshot] = {}
    for path in sorted(snapshot_dir.glob("*.json")):
        snap = load_snapshot(path)
        out[snap.family] = snap
    return out


def iter_snapshot_classes(snapshot_dir: Path = SNAPSHOT_DIR) -> list[SnapshotClass]:
    items: list[SnapshotClass] = []
    for snap in load_all_snapshots(snapshot_dir).values():
        items.extend(snap.classes)
    return items


def _eval_default(default_str: str | None) -> Any:
    if default_str is None:
        return None
    try:
        return ast.literal_eval(default_str)
    except (ValueError, SyntaxError):
        return default_str


def build_signature_from_spec(sig_spec: dict[str, Any]) -> inspect.Signature:
    """Reconstruct a real ``inspect.Signature`` from a serialized snapshot dict."""
    params: list[inspect.Parameter] = []
    for p in sig_spec.get("parameters", []):
        kind = _KIND_MAP[p["kind"]]
        default = _eval_default(p["default"]) if p.get("has_default") else inspect.Parameter.empty
        params.append(
            inspect.Parameter(
                name=p["name"],
                kind=kind,
                default=default,
            )
        )
    return inspect.Signature(params)


def make_signature_callable(sig_spec: dict[str, Any]) -> Any:
    """Create a lightweight callable exposing the exact harvested ``inspect.Signature``."""
    sig = build_signature_from_spec(sig_spec)

    def _stub(*args: Any, **kwargs: Any) -> None:
        del args, kwargs

    _stub.__signature__ = sig  # type: ignore[attr-defined]
    return _stub


# ---------------------------------------------------------------------------
# Faithful tiny nn.Module reconstructions grounded in harvested snapshots
# ---------------------------------------------------------------------------


class OpenFoldLayerNorm(nn.Module):
    """Exact OpenDDE ``OpenFoldLayerNorm`` mirroring ``create_offset=False``."""

    def __init__(
        self,
        c_in: int,
        create_scale: bool = True,
        create_offset: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.create_scale = bool(create_scale)
        self.create_offset = bool(create_offset)
        self.eps = float(eps)
        if self.create_scale:
            self.weight = nn.Parameter(torch.ones(c_in))
        else:
            self.register_parameter("weight", None)
        if self.create_offset:
            self.bias = nn.Parameter(torch.zeros(c_in))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.c_in,), self.weight, self.bias, self.eps)


class _SnapshotAdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int, *, use_openfold_ln: bool = False, eps: float = 1e-5) -> None:
        super().__init__()
        if use_openfold_ln:
            self.layernorm_a = OpenFoldLayerNorm(c_a, create_scale=False, create_offset=False, eps=eps)
            self.layernorm_s = OpenFoldLayerNorm(c_s, create_scale=True, create_offset=False, eps=eps)
        else:
            self.layernorm_a = nn.LayerNorm(c_a, elementwise_affine=False, eps=eps)
            self.layernorm_s = nn.LayerNorm(c_s, elementwise_affine=True, bias=False, eps=eps)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a = self.layernorm_a(a)
        s = self.layernorm_s(s)
        return torch.sigmoid(self.linear_s(s)) * a + self.linear_nobias_s(s)


class _SnapshotOpenDDEAttn(nn.Module):
    def __init__(self, c_a: int, n_heads: int) -> None:
        super().__init__()
        self.c_q = c_a
        self.c_k = c_a
        self.c_v = c_a
        self.no_heads = n_heads
        self.c_hidden = c_a // n_heads
        self.linear_q = nn.Linear(c_a, c_a, bias=True)
        self.linear_k = nn.Linear(c_a, c_a, bias=False)
        self.linear_v = nn.Linear(c_a, c_a, bias=False)
        self.linear_o = nn.Linear(c_a, c_a, bias=False)
        self.linear_g = nn.Linear(c_a, c_a, bias=False)

    def forward(self, q_x: torch.Tensor, kv_x: torch.Tensor, biases: list[torch.Tensor]) -> torch.Tensor:
        del kv_x, biases
        return self.linear_o(torch.sigmoid(self.linear_g(q_x)) * self.linear_q(q_x))


class _SnapshotOpenDDEAPB(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int) -> None:
        super().__init__()
        self.has_s = True
        self.n_heads = n_heads
        self.adaln = _SnapshotAdaLN(c_a, c_s, use_openfold_ln=True)
        self.layernorm_z = OpenFoldLayerNorm(c_z, create_scale=True, create_offset=False)
        self.linear_nobias_z = nn.Linear(c_z, n_heads, bias=False)
        self.attention = _SnapshotOpenDDEAttn(c_a, n_heads)
        self.linear_a_last = nn.Linear(c_s, c_a, bias=True)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        n_queries: int | None = None,
        n_keys: int | None = None,
        chunk_size: int | None = None,
        enable_efficient_fusion: bool = False,
        extra_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del n_queries, n_keys, chunk_size, enable_efficient_fusion, extra_attn_bias
        h = self.adaln(a, s)
        b = self.linear_nobias_z(self.layernorm_z(z))
        return torch.sigmoid(self.linear_a_last(s)) * self.attention(h, h, [b])


class _SnapshotOpenDDECondTrans(nn.Module):
    def __init__(self, c_a: int, c_s: int, n: int = 2) -> None:
        super().__init__()
        self.adaln = _SnapshotAdaLN(c_a, c_s, use_openfold_ln=True)
        self.linear_nobias_a1 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_a2 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_b = nn.Linear(n * c_a, c_a, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(a, s)
        b = F.silu(self.linear_nobias_a1(h)) * self.linear_nobias_a2(h)
        return torch.sigmoid(self.linear_s(s)) * self.linear_nobias_b(b)


class _SnapshotOpenDDEDiffBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int, trans_factor: int = 2) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.c_a = c_a
        self.c_s = c_s
        self.c_z = c_z
        self.attention_pair_bias = _SnapshotOpenDDEAPB(c_a, c_s, c_z, n_heads)
        self.conditioned_transition_block = _SnapshotOpenDDECondTrans(c_a, c_s, n=trans_factor)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        n_queries: int | None = None,
        n_keys: int | None = None,
        chunk_size: int | None = None,
        enable_efficient_fusion: bool = False,
        extra_attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a = a + self.attention_pair_bias(
            a, s, z,
            n_queries=n_queries,
            n_keys=n_keys,
            chunk_size=chunk_size,
            enable_efficient_fusion=enable_efficient_fusion,
            extra_attn_bias=extra_attn_bias,
        )
        a = a + self.conditioned_transition_block(a, s)
        return a, s, z


class SnapshotOpenDDEDiffTransformer(nn.Module):
    """Snapshot-faithful OpenDDE DiffusionTransformer (OpenFoldLayerNorm, asymmetric AdaLN)."""

    def __init__(
        self,
        c_a: int = 128,
        c_s: int = 64,
        c_z: int = 32,
        n_blocks: int = 2,
        n_heads: int = 4,
        trans_factor: int = 2,
    ) -> None:
        super().__init__()
        self.c_a = c_a
        self.c_s = c_s
        self.c_z = c_z
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.blocks = nn.ModuleList(
            [_SnapshotOpenDDEDiffBlock(c_a, c_s, c_z, n_heads, trans_factor=trans_factor) for _ in range(n_blocks)]
        )

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        n_queries: int | None = None,
        n_keys: int | None = None,
        chunk_size: int | None = None,
        enable_efficient_fusion: bool = False,
        extra_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for blk in self.blocks:
            a, s, z = blk(
                a, s, z,
                n_queries=n_queries,
                n_keys=n_keys,
                chunk_size=chunk_size,
                enable_efficient_fusion=enable_efficient_fusion,
                extra_attn_bias=extra_attn_bias,
            )
        return a


class _SnapshotHfAdaLN(nn.Module):
    def __init__(self, c_a: int, c_s_cond: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm_a = nn.LayerNorm(c_a, elementwise_affine=False, eps=eps)
        self.norm_s = nn.LayerNorm(c_s_cond, elementwise_affine=True, bias=False, eps=eps)
        self.gamma = nn.Linear(c_s_cond, c_a, bias=True)
        self.beta = nn.Linear(c_s_cond, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s_n = self.norm_s(s)
        return torch.sigmoid(self.gamma(s_n)) * self.norm_a(a) + self.beta(s_n)


class _SnapshotHfSelfAttn(nn.Module):
    def __init__(self, c_a: int, n_heads: int) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.q_proj = nn.Linear(c_a, c_a, bias=True)
        self.k_proj = nn.Linear(c_a, c_a, bias=False)
        self.v_proj = nn.Linear(c_a, c_a, bias=False)
        self.gate_proj = nn.Linear(c_a, c_a, bias=False)
        self.o_proj = nn.Linear(c_a, c_a, bias=False)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        del bias
        return self.o_proj(torch.sigmoid(self.gate_proj(x)) * self.q_proj(x))


class _SnapshotHfMLP(nn.Module):
    def __init__(self, c_a: int, trans_factor: int = 2) -> None:
        super().__init__()
        hidden = c_a * trans_factor
        self.gate_up_proj = nn.Linear(c_a, 2 * hidden, bias=False)
        self.down_proj = nn.Linear(hidden, c_a, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(g) * u)


class _SnapshotHfEsmFold2Block(nn.Module):
    def __init__(
        self,
        c_a: int,
        c_s_cond: int,
        n_heads: int,
        *,
        trans_factor: int = 2,
        c_z: int = 0,
    ) -> None:
        super().__init__()
        self.input_layernorm = _SnapshotHfAdaLN(c_a, c_s_cond)
        self.self_attn = _SnapshotHfSelfAttn(c_a, n_heads)
        self.attn_gate = nn.Linear(c_s_cond, c_a, bias=True)
        self.post_attention_layernorm = _SnapshotHfAdaLN(c_a, c_s_cond)
        self.mlp = _SnapshotHfMLP(c_a, trans_factor=trans_factor)
        self.mlp_gate = nn.Linear(c_s_cond, c_a, bias=True)
        if c_z > 0:
            self.pair_bias_proj = nn.Linear(c_z, n_heads, bias=False)

    def forward(self, token_hidden_states: torch.Tensor, single_states: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(token_hidden_states, single_states)
        a = token_hidden_states + torch.sigmoid(self.attn_gate(single_states)) * self.self_attn(h, bias)
        h2 = self.post_attention_layernorm(a, single_states)
        return a + torch.sigmoid(self.mlp_gate(single_states)) * self.mlp(h2)


class SnapshotHfEsmFold2DiffusionTransformer(nn.Module):
    """Snapshot-faithful HF ``transformers 5.27.1`` ``EsmFold2DiffusionTransformer``."""

    def __init__(
        self,
        c_a: int = 128,
        c_s_cond: int = 128,
        n_blocks: int = 2,
        n_heads: int = 4,
        *,
        trans_factor: int = 2,
        c_z: int = 0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                _SnapshotHfEsmFold2Block(
                    c_a, c_s_cond, n_heads, trans_factor=trans_factor, c_z=c_z
                )
                for _ in range(n_blocks)
            ]
        )

    def forward(
        self,
        token_hidden_states: torch.Tensor,
        single_states: torch.Tensor,
        attention_biases: list[torch.Tensor],
    ) -> torch.Tensor:
        out = token_hidden_states
        for layer, bias in zip(self.layers, attention_biases):
            out = layer(out, single_states, bias)
        return out


class _SnapshotBoltzAdaLN(nn.Module):
    def __init__(self, dim: int, dim_single_cond: int) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(dim, elementwise_affine=False, bias=False)
        self.s_norm = nn.LayerNorm(dim_single_cond, bias=False)
        self.s_scale = nn.Linear(dim_single_cond, dim)
        self.s_bias = nn.Linear(dim_single_cond, dim, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s = self.s_norm(s)
        return torch.sigmoid(self.s_scale(s)) * self.a_norm(a) + self.s_bias(s)


class _SnapshotBoltzAPB(nn.Module):
    def __init__(self, c_s: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.proj_q = nn.Linear(c_s, c_s, bias=True)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.proj_o = nn.Linear(c_s, c_s, bias=False)

    def forward(self, s: torch.Tensor, z: torch.Tensor | None = None, mask: torch.Tensor | None = None, multiplicity: int = 1, k_in: torch.Tensor | None = None) -> torch.Tensor:
        del z, mask, multiplicity, k_in
        return self.proj_o(torch.sigmoid(self.proj_g(s)) * self.proj_q(s))


class SwiGLU(nn.Module):
    """Matches upstream Boltz-2 ``boltz.model.modules.utils.SwiGLU``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(x1) * x2


class _SnapshotBoltzCondTrans(nn.Module):
    def __init__(self, dim_single: int, dim_single_cond: int, expansion_factor: int = 2) -> None:
        super().__init__()
        self.adaln = _SnapshotBoltzAdaLN(dim_single, dim_single_cond)
        dim_inner = dim_single * expansion_factor
        self.swish_gate = nn.Sequential(nn.Linear(dim_single, dim_inner * 2, bias=False), SwiGLU())
        self.a_to_b = nn.Linear(dim_single, dim_inner, bias=False)
        self.b_to_a = nn.Linear(dim_inner, dim_single, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(dim_single_cond, dim_single), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.adaln(a, s)
        b = self.swish_gate(h) * self.a_to_b(h)
        return self.output_projection(s) * self.b_to_a(b)


class _SnapshotBoltzDiffLayer(nn.Module):
    def __init__(self, heads: int, dim: int, dim_single_cond: int, expansion_factor: int = 2) -> None:
        super().__init__()
        self.adaln = _SnapshotBoltzAdaLN(dim, dim_single_cond)
        self.pair_bias_attn = _SnapshotBoltzAPB(dim, heads)
        self.output_projection = nn.Sequential(nn.Linear(dim_single_cond, dim), nn.Sigmoid())
        self.transition = _SnapshotBoltzCondTrans(dim, dim_single_cond, expansion_factor=expansion_factor)
        self.post_lnorm = nn.Identity()

    def forward(self, a: torch.Tensor, s: torch.Tensor, bias: torch.Tensor | None = None, mask: torch.Tensor | None = None, to_keys: Any = None, multiplicity: int = 1) -> torch.Tensor:
        del to_keys
        h = self.adaln(a, s)
        b = self.pair_bias_attn(s=h, z=bias, mask=mask, multiplicity=multiplicity, k_in=h)
        a = a + self.output_projection(s) * b
        a = a + self.transition(a, s)
        return self.post_lnorm(a)


class SnapshotBoltzDiffTransformer(nn.Module):
    """Snapshot-faithful Boltz-2 v2 ``DiffusionTransformer``."""

    def __init__(
        self,
        depth: int = 2,
        heads: int = 4,
        dim: int = 128,
        dim_single_cond: int = 128,
        expansion_factor: int = 2,
    ) -> None:
        super().__init__()
        self.pair_bias_attn = True
        self.layers = nn.ModuleList(
            [_SnapshotBoltzDiffLayer(heads, dim, dim_single_cond, expansion_factor=expansion_factor) for _ in range(depth)]
        )

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        bias: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        to_keys: Any = None,
        multiplicity: int = 1,
    ) -> torch.Tensor:
        if bias is not None and bias.ndim == 4:
            b_sz, n, m, d = bias.shape
            n_l = len(self.layers)
            bias_l_all = bias.view(b_sz, n, m, n_l, d // n_l)
        else:
            bias_l_all = None
        for i, layer in enumerate(self.layers):
            bl = bias_l_all[:, :, :, i] if bias_l_all is not None else None
            a = layer(a, s, bl, mask, to_keys, multiplicity)
        return a


class _SnapshotRots:
    def __init__(self, rot_mats: torch.Tensor) -> None:
        self._rot_mats = rot_mats

    def get_rot_mats(self) -> torch.Tensor:
        return self._rot_mats


class SnapshotRigid:
    """Minimal rigid-frame container matching OpenFold ``Rigid`` API."""

    def __init__(self, rots: torch.Tensor, trans: torch.Tensor) -> None:
        self._rots = _SnapshotRots(rots)
        self._trans = trans

    def get_rots(self) -> _SnapshotRots:
        return self._rots

    def get_trans(self) -> torch.Tensor:
        return self._trans


class _TwoArgPointProjection(nn.Module):
    """Matches upstream OpenFold ``PointProjection.forward(activations, rigids)``."""

    def __init__(self, c_in: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(c_in, out_features)

    def forward(self, activations: torch.Tensor, rigids: SnapshotRigid) -> torch.Tensor:
        del rigids
        return self.linear(activations)


class SnapshotOpenFoldIPA(nn.Module):
    """Snapshot-faithful OpenFold ``InvariantPointAttention``."""

    def __init__(
        self,
        c_s: int = 32,
        c_z: int = 16,
        c_hidden: int = 8,
        no_heads: int = 4,
        no_qk_points: int = 2,
        no_v_points: int = 2,
        *,
        two_arg_point_proj: bool = True,
    ) -> None:
        super().__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.linear_q = nn.Linear(c_s, c_hidden * no_heads)
        self.linear_kv = nn.Linear(c_s, 2 * c_hidden * no_heads)
        q_dim = 3 * no_heads * no_qk_points
        kv_dim = 3 * no_heads * (no_qk_points + no_v_points)
        if two_arg_point_proj:
            self.linear_q_points: nn.Module = _TwoArgPointProjection(c_s, q_dim)
            self.linear_kv_points: nn.Module = _TwoArgPointProjection(c_s, kv_dim)
        else:
            self.linear_q_points = nn.Linear(c_s, q_dim)
            self.linear_kv_points = nn.Linear(c_s, kv_dim)
        self.linear_b = nn.Linear(c_z, no_heads)
        self.head_weights = nn.Parameter(torch.zeros(no_heads))
        self.linear_out = nn.Linear(no_heads * c_z + no_heads * c_hidden + no_heads * no_v_points * 4, c_s)

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor | None,
        r: SnapshotRigid,
        mask: torch.Tensor,
        inplace_safe: bool = False,
        _offload_inference: bool = False,
        _z_reference_list: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        del z, r, mask, inplace_safe, _offload_inference, _z_reference_list
        return s


class SnapshotBioEmuSAAttention(nn.Module):
    def __init__(self, c_s: int = 32, c_hidden: int = 8, no_heads: int = 4, no_qk_points: int = 2, no_v_points: int = 2) -> None:
        super().__init__()
        self.c_s = c_s
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.linear_q = nn.Linear(c_s, c_hidden * no_heads)
        self.linear_k = nn.Linear(c_s, c_hidden * no_heads)
        self.linear_v = nn.Linear(c_s, c_hidden * no_heads)
        self.linear_q_points = nn.Linear(c_s, 3 * no_heads * no_qk_points)
        self.linear_k_points = nn.Linear(c_s, 3 * no_heads * no_qk_points)
        self.linear_v_points = nn.Linear(c_s, 3 * no_heads * no_v_points)
        self.head_weights = nn.Parameter(torch.zeros(no_heads))
        self.linear_out = nn.Linear(no_heads * c_hidden + no_heads * no_v_points * 4, c_s)

    def forward(self, s: torch.Tensor, r: SnapshotRigid, mask: torch.Tensor | None = None) -> torch.Tensor:
        del r, mask
        return s


class SnapshotIgFoldIPA(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 4, dim_head: int = 8, point_key_dim: int = 2, point_value_dim: int = 2) -> None:
        super().__init__()
        self.no_heads = heads
        self.c_hidden = dim_head
        self.no_qk_points = point_key_dim
        self.no_v_points = point_value_dim
        self.to_q = nn.Linear(dim, heads * dim_head)
        self.to_kv = nn.Linear(dim, 2 * heads * dim_head)
        self.to_q_points = nn.Linear(dim, 3 * heads * point_key_dim)
        self.to_kv_points = nn.Linear(dim, 3 * heads * (point_key_dim + point_value_dim))
        self.point_weights = nn.Parameter(torch.zeros(heads))
        self.to_out = nn.Linear(heads * dim_head + heads * point_value_dim * 4, dim)

    def forward(self, s: torch.Tensor, r: SnapshotRigid, mask: torch.Tensor | None = None) -> torch.Tensor:
        del r, mask
        return s


class SnapshotLigandMPNNFeatures(nn.Module):
    def __init__(self, top_k: int = 8, num_rbf: int = 16) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_rbf = num_rbf

    def _dist(self, X: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
        del eps
        b, n, _ = X.shape
        k = min(self.top_k, n)
        d = torch.cdist(X, X)
        idx = d.topk(k, dim=-1, largest=False).indices
        del mask
        return d.gather(-1, idx), idx

    def forward(self, input_features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return input_features


class SnapshotMPNNEncLayer(nn.Module):
    def __init__(self, num_hidden: int = 32, num_in: int = 64, dropout: float = 0.0, scale: float = 30.0) -> None:
        super().__init__()
        self.scale = scale
        self.act = nn.GELU()
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W2 = nn.Linear(num_hidden, num_hidden)
        self.W3 = nn.Linear(num_hidden, num_hidden)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W12 = nn.Linear(num_hidden, num_hidden)
        self.W13 = nn.Linear(num_hidden, num_hidden)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)
        self.dense = nn.Linear(num_hidden, num_hidden)
        self.dropout1 = nn.Dropout(dropout)

    def forward(
        self,
        h_V: torch.Tensor,
        h_E: torch.Tensor,
        E_idx: torch.Tensor,
        mask_V: torch.Tensor | None = None,
        mask_attend: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del E_idx, mask_V, mask_attend
        return h_V, h_E


class SnapshotMPNNDecLayer(nn.Module):
    def __init__(self, num_hidden: int = 32, num_in: int = 64, dropout: float = 0.0, scale: float = 30.0) -> None:
        super().__init__()
        self.scale = scale
        self.act = nn.GELU()
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W2 = nn.Linear(num_hidden, num_hidden)
        self.W3 = nn.Linear(num_hidden, num_hidden)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.dense = nn.Linear(num_hidden, num_hidden)
        self.dropout1 = nn.Dropout(dropout)

    def forward(
        self,
        h_V: torch.Tensor,
        h_E: torch.Tensor,
        mask_V: torch.Tensor | None = None,
        mask_attend: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del h_E, mask_V, mask_attend
        return h_V
