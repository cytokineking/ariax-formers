# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch ProteinMPNN / SolubleMPNN / MembraneMPNN / LigandMPNN plugin.

Targets:
  - ``dauparas/LigandMPNN`` (``model_utils.ProteinMPNN.sample``) — also used
    directly by ``Protein-Hunter``'s ``_run_mpnn_in_process``.
  - ``dauparas/ProteinMPNN`` (``protein_mpnn_utils.ProteinMPNN.sample`` and
    ``.tied_sample``).

Features:
  - Exact 256B-aligned slab packer matching ``csrc/core/abi/afm_mpnn_api.h``
    (including pre-evaluated ``pos_lut[66, 16]``, split ``W1``/``W11`` blocks,
    and precomputed ``L_s[3, 22, 128] = [W1_s @ W_s; 0]`` LUT).
  - Caches packed slabs in ``GLOBAL_TORCH_SLAB_CACHE`` keyed by module identity,
    parameter ``_version`` snapshot, device, and precision policy.
  - Exact PyTorch CPU/GPU reference implementation of the 96x ``W1``-factorized
    algorithm (all 3 sampling modes, sequential & simultaneous tied groups,
    external deterministic noise & bit-exact Philox4x32-10).
  - Fails open cleanly to the unmodified upstream implementation whenever the
    native CUDA op (bound by Track I in ``ariax_formers.torch.ops``) is not yet
    loaded or an input lies outside the native eligibility envelope.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag
import functools
import inspect
import itertools
import math
import struct
import threading
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import env as afm_env
from ariax_formers.core.contract import record_decline, record_dispatch
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    check_plugin_backend_eligibility,
    register_plugin,
)
from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

AFM_MPNN_API_VERSION = 1
AFM_MPNN_ALIGN = 256
AFM_MPNN_MAX_BATCH = 64
AFM_MPNN_MAX_L = 2048
AFM_MPNN_MAX_K = 64
AFM_MPNN_C = 128
AFM_MPNN_FF = 512
AFM_MPNN_NUM_ENC = 3
AFM_MPNN_NUM_DEC = 3
AFM_MPNN_NUM_RBF = 16
AFM_MPNN_POS_BINS = 66
AFM_MPNN_EDGE_IN = 416
AFM_MPNN_VOCAB = 21
AFM_MPNN_SENTINEL_AA = 21
AFM_MPNN_LS_ROWS = 22

AFM_MPNN_SLAB_MAGIC0 = 0x504D4641  # "AFMP"
AFM_MPNN_SLAB_MAGIC1 = 0x3130304E  # "N001"
_SLAB_HEADER_BYTES = 256
_SLAB_CACHE_MODEL_KIND = 100

_PAIR_U: tuple[int, ...] = (
    1, 0, 2, 3, 4, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2
)
_PAIR_V: tuple[int, ...] = (
    1, 0, 2, 3, 4, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3
)


class SampleMode(IntEnum):
    """Exact mirror of ``AfmMpnnSampleMode`` in ``afm_mpnn_api.h``."""

    LIGAND = 0
    PROTEIN = 1
    JAX_GUMBEL = 2


class MpnnFlags(IntFlag):
    """Exact mirror of ``AFM_MPNN_FLAG_*`` in ``afm_mpnn_api.h``."""

    PRECISE_FP32 = 0
    SHARED_GRAPH = 1 << 0
    TIE_GROUPS = 1 << 1
    SIMULTANEOUS_GROUPS = 1 << 2
    EXTERNAL_NOISE = 1 << 3
    LIGAND_MODE = 1 << 4
    RETURN_LOG_PROBS = 1 << 5
    RETURN_PROBS = 1 << 6
    FAST_BF16 = 1 << 7


def _align256(n: int) -> int:
    return (int(n) + 255) & ~255


def compute_slab_offsets(*, is_bf16: bool = False) -> dict[str, Any]:
    """Return exact 256B-aligned offsets matching ``afm_mpnn_slab_offsets()``."""
    mb = 2 if is_bf16 else 4
    cur = _SLAB_HEADER_BYTES

    def alloc(nbytes: int) -> int:
        nonlocal cur
        off = cur
        cur += _align256(nbytes)
        return off

    out: dict[str, Any] = {
        "is_bf16": bool(is_bf16),
        "pos_lut": alloc(AFM_MPNN_POS_BINS * AFM_MPNN_NUM_RBF * 4),
        "edge_embed_w": alloc(AFM_MPNN_EDGE_IN * AFM_MPNN_C * mb),
        "norm_edges_w": alloc(AFM_MPNN_C * 4),
        "norm_edges_b": alloc(AFM_MPNN_C * 4),
        "w_e_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
        "w_e_b": alloc(AFM_MPNN_C * 4),
        "w_s": alloc(AFM_MPNN_VOCAB * AFM_MPNN_C * 4),
        "enc": [],
        "dec": [],
    }
    for _ in range(AFM_MPNN_NUM_ENC):
        out["enc"].append(
            {
                "w1_self_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_edge_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_nbr_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b1": alloc(AFM_MPNN_C * 4),
                "w2_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b2": alloc(AFM_MPNN_C * 4),
                "w3_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b3": alloc(AFM_MPNN_C * 4),
                "norm1_w": alloc(AFM_MPNN_C * 4),
                "norm1_b": alloc(AFM_MPNN_C * 4),
                "dense_in_w": alloc(AFM_MPNN_C * AFM_MPNN_FF * mb),
                "dense_in_b": alloc(AFM_MPNN_FF * 4),
                "dense_out_w": alloc(AFM_MPNN_FF * AFM_MPNN_C * mb),
                "dense_out_b": alloc(AFM_MPNN_C * 4),
                "norm2_w": alloc(AFM_MPNN_C * 4),
                "norm2_b": alloc(AFM_MPNN_C * 4),
                "w11_self_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w11_edge_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w11_nbr_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b11": alloc(AFM_MPNN_C * 4),
                "w12_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b12": alloc(AFM_MPNN_C * 4),
                "w13_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b13": alloc(AFM_MPNN_C * 4),
                "norm3_w": alloc(AFM_MPNN_C * 4),
                "norm3_b": alloc(AFM_MPNN_C * 4),
            }
        )
    for _ in range(AFM_MPNN_NUM_DEC):
        out["dec"].append(
            {
                "w1_vi_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_e_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_vj_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b1": alloc(AFM_MPNN_C * 4),
                "l_s": alloc(AFM_MPNN_LS_ROWS * AFM_MPNN_C * mb),
                "w2_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b2": alloc(AFM_MPNN_C * 4),
                "w3_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b3": alloc(AFM_MPNN_C * 4),
                "norm1_w": alloc(AFM_MPNN_C * 4),
                "norm1_b": alloc(AFM_MPNN_C * 4),
                "dense_in_w": alloc(AFM_MPNN_C * AFM_MPNN_FF * mb),
                "dense_in_b": alloc(AFM_MPNN_FF * 4),
                "dense_out_w": alloc(AFM_MPNN_FF * AFM_MPNN_C * mb),
                "dense_out_b": alloc(AFM_MPNN_C * 4),
                "norm2_w": alloc(AFM_MPNN_C * 4),
                "norm2_b": alloc(AFM_MPNN_C * 4),
            }
        )
    out["w_out_w"] = alloc(AFM_MPNN_C * AFM_MPNN_VOCAB * mb)
    out["w_out_b"] = alloc(AFM_MPNN_VOCAB * 4)
    out["slab_bytes"] = cur
    return out


_REQUIRED_STATE_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("features.embeddings.linear.weight", (16, 66)),
    ("features.embeddings.linear.bias", (16,)),
    ("features.edge_embedding.weight", (128, 416)),
    ("features.norm_edges.weight", (128,)),
    ("features.norm_edges.bias", (128,)),
    ("W_e.weight", (128, 128)),
    ("W_e.bias", (128,)),
    ("W_s.weight", (21, 128)),
    ("W_out.weight", (21, 128)),
    ("W_out.bias", (21,)),
)


def _layer_state_specs() -> list[tuple[str, tuple[int, ...]]]:
    specs: list[tuple[str, tuple[int, ...]]] = list(_REQUIRED_STATE_SPECS)
    for l in range(AFM_MPNN_NUM_ENC):
        p = f"encoder_layers.{l}"
        specs.extend(
            [
                (f"{p}.W1.weight", (128, 384)),
                (f"{p}.W1.bias", (128,)),
                (f"{p}.W2.weight", (128, 128)),
                (f"{p}.W2.bias", (128,)),
                (f"{p}.W3.weight", (128, 128)),
                (f"{p}.W3.bias", (128,)),
                (f"{p}.norm1.weight", (128,)),
                (f"{p}.norm1.bias", (128,)),
                (f"{p}.dense.W_in.weight", (512, 128)),
                (f"{p}.dense.W_in.bias", (512,)),
                (f"{p}.dense.W_out.weight", (128, 512)),
                (f"{p}.dense.W_out.bias", (128,)),
                (f"{p}.norm2.weight", (128,)),
                (f"{p}.norm2.bias", (128,)),
                (f"{p}.W11.weight", (128, 384)),
                (f"{p}.W11.bias", (128,)),
                (f"{p}.W12.weight", (128, 128)),
                (f"{p}.W12.bias", (128,)),
                (f"{p}.W13.weight", (128, 128)),
                (f"{p}.W13.bias", (128,)),
                (f"{p}.norm3.weight", (128,)),
                (f"{p}.norm3.bias", (128,)),
            ]
        )
    for l in range(AFM_MPNN_NUM_DEC):
        p = f"decoder_layers.{l}"
        specs.extend(
            [
                (f"{p}.W1.weight", (128, 512)),
                (f"{p}.W1.bias", (128,)),
                (f"{p}.W2.weight", (128, 128)),
                (f"{p}.W2.bias", (128,)),
                (f"{p}.W3.weight", (128, 128)),
                (f"{p}.W3.bias", (128,)),
                (f"{p}.norm1.weight", (128,)),
                (f"{p}.norm1.bias", (128,)),
                (f"{p}.dense.W_in.weight", (512, 128)),
                (f"{p}.dense.W_in.bias", (512,)),
                (f"{p}.dense.W_out.weight", (128, 512)),
                (f"{p}.dense.W_out.bias", (128,)),
                (f"{p}.norm2.weight", (128,)),
                (f"{p}.norm2.bias", (128,)),
            ]
        )
    return specs


_ALL_STATE_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = tuple(_layer_state_specs())


def _extract_named_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    params = dict(model.named_parameters())
    missing = [name for name, _ in _ALL_STATE_SPECS if name not in params]
    if missing:
        raise ValueError(f"MPNN module missing required parameters: {missing[:4]}")
    out: dict[str, torch.Tensor] = {}
    for name, expected_shape in _ALL_STATE_SPECS:
        t = params[name]
        if tuple(int(d) for d in t.shape) != expected_shape:
            raise ValueError(
                f"MPNN param {name!r} has shape {tuple(t.shape)}, expected {expected_shape}"
            )
        if not t.is_floating_point():
            raise ValueError(f"MPNN param {name!r} has non-float dtype {t.dtype}")
        if not bool(torch.isfinite(t.detach()).all()):
            raise ValueError(f"MPNN param {name!r} contains non-finite values")
        out[name] = t
    return out


def _write_bytes(slab: torch.Tensor, off: int, tensor: torch.Tensor) -> None:
    raw = tensor.contiguous().view(torch.uint8).reshape(-1)
    slab[off : off + raw.numel()].copy_(raw)


def _write_f32(slab: torch.Tensor, off: int, tensor: torch.Tensor) -> None:
    _write_bytes(slab, off, tensor.detach().to(dtype=torch.float32, device=slab.device))


def _write_mat(
    slab: torch.Tensor, off: int, mat_out_in: torch.Tensor, *, is_bf16: bool
) -> None:
    """Write ``[out, in]`` matrix in slab layout (``[in, out]`` FP32 or ``[out, in]`` BF16)."""
    if is_bf16:
        t = mat_out_in.detach().to(dtype=torch.bfloat16, device=slab.device).contiguous()
    else:
        t = mat_out_in.detach().to(dtype=torch.float32, device=slab.device).t().contiguous()
    _write_bytes(slab, off, t)


def _read_f32(slab: torch.Tensor, off: int, shape: tuple[int, ...]) -> torch.Tensor:
    n = math.prod(shape)
    return slab[off : off + n * 4].view(torch.float32).reshape(shape)


def _read_mat_out_in(
    slab: torch.Tensor, off: int, out_dim: int, in_dim: int, *, is_bf16: bool
) -> torch.Tensor:
    """Read slab matrix back as FP32 ``[out_dim, in_dim]``."""
    if is_bf16:
        n = out_dim * in_dim
        return slab[off : off + n * 2].view(torch.bfloat16).reshape(out_dim, in_dim).float()
    n = in_dim * out_dim
    return slab[off : off + n * 4].view(torch.float32).reshape(in_dim, out_dim).t()


def _read_rows_mat(
    slab: torch.Tensor, off: int, rows: int, cols: int, *, is_bf16: bool
) -> torch.Tensor:
    """Read row-major LUT (``L_s[22, 128]``) back as FP32 ``[rows, cols]``."""
    n = rows * cols
    if is_bf16:
        return slab[off : off + n * 2].view(torch.bfloat16).reshape(rows, cols).float()
    return slab[off : off + n * 4].view(torch.float32).reshape(rows, cols)


def _infer_model_type(model: nn.Module) -> str:
    mt = getattr(model, "model_type", None)
    if isinstance(mt, str) and mt:
        return mt
    return "protein_mpnn"


def _infer_k_neighbors(model: nn.Module, default: int = 48) -> int:
    feats = getattr(model, "features", None)
    top_k = getattr(feats, "top_k", None)
    if top_k is not None:
        return int(top_k)
    return int(default)


def pack_mpnn_slab(
    model: nn.Module,
    *,
    is_bf16: bool = False,
    device: torch.device | str | None = None,
    use_cache: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Pack a ``dauparas/LigandMPNN`` or ``dauparas/ProteinMPNN`` module into a 256B-aligned slab."""
    tensors = _extract_named_tensors(model)
    target_dev = (
        torch.device(device)
        if device is not None
        else tensors["W_out.weight"].device
    )
    offsets = compute_slab_offsets(is_bf16=is_bf16)
    ordered_params = [tensors[name] for name, _ in _ALL_STATE_SPECS]

    def _build() -> torch.Tensor:
        slab = torch.zeros((offsets["slab_bytes"],), dtype=torch.uint8, device=target_dev)
        hdr = struct.pack(
            "<IIIIIIIIIIQ",
            AFM_MPNN_SLAB_MAGIC0,
            AFM_MPNN_SLAB_MAGIC1,
            AFM_MPNN_API_VERSION,
            1 if is_bf16 else 0,
            AFM_MPNN_C,
            AFM_MPNN_NUM_ENC,
            AFM_MPNN_NUM_DEC,
            AFM_MPNN_NUM_RBF,
            AFM_MPNN_VOCAB,
            0,
            offsets["slab_bytes"],
        )
        hdr_t = torch.frombuffer(bytearray(hdr), dtype=torch.uint8).to(device=target_dev)
        slab[: len(hdr)] = hdr_t

        w_pos = tensors["features.embeddings.linear.weight"].detach().float()
        b_pos = tensors["features.embeddings.linear.bias"].detach().float()
        pos_lut = w_pos.t() + b_pos.unsqueeze(0)  # [66, 16]
        _write_f32(slab, offsets["pos_lut"], pos_lut)
        _write_mat(slab, offsets["edge_embed_w"], tensors["features.edge_embedding.weight"], is_bf16=is_bf16)
        _write_f32(slab, offsets["norm_edges_w"], tensors["features.norm_edges.weight"])
        _write_f32(slab, offsets["norm_edges_b"], tensors["features.norm_edges.bias"])
        _write_mat(slab, offsets["w_e_w"], tensors["W_e.weight"], is_bf16=is_bf16)
        _write_f32(slab, offsets["w_e_b"], tensors["W_e.bias"])
        w_s = tensors["W_s.weight"].detach().float()
        _write_f32(slab, offsets["w_s"], w_s)

        for l in range(AFM_MPNN_NUM_ENC):
            p = f"encoder_layers.{l}"
            eo = offsets["enc"][l]
            w1 = tensors[f"{p}.W1.weight"].detach().float()
            _write_mat(slab, eo["w1_self_w"], w1[:, 0:128], is_bf16=is_bf16)
            _write_mat(slab, eo["w1_edge_w"], w1[:, 128:256], is_bf16=is_bf16)
            _write_mat(slab, eo["w1_nbr_w"], w1[:, 256:384], is_bf16=is_bf16)
            _write_f32(slab, eo["b1"], tensors[f"{p}.W1.bias"])
            _write_mat(slab, eo["w2_w"], tensors[f"{p}.W2.weight"], is_bf16=is_bf16)
            _write_f32(slab, eo["b2"], tensors[f"{p}.W2.bias"])
            _write_mat(slab, eo["w3_w"], tensors[f"{p}.W3.weight"], is_bf16=is_bf16)
            _write_f32(slab, eo["b3"], tensors[f"{p}.W3.bias"])
            _write_f32(slab, eo["norm1_w"], tensors[f"{p}.norm1.weight"])
            _write_f32(slab, eo["norm1_b"], tensors[f"{p}.norm1.bias"])
            _write_mat(slab, eo["dense_in_w"], tensors[f"{p}.dense.W_in.weight"], is_bf16=is_bf16)
            _write_f32(slab, eo["dense_in_b"], tensors[f"{p}.dense.W_in.bias"])
            _write_mat(slab, eo["dense_out_w"], tensors[f"{p}.dense.W_out.weight"], is_bf16=is_bf16)
            _write_f32(slab, eo["dense_out_b"], tensors[f"{p}.dense.W_out.bias"])
            _write_f32(slab, eo["norm2_w"], tensors[f"{p}.norm2.weight"])
            _write_f32(slab, eo["norm2_b"], tensors[f"{p}.norm2.bias"])

            w11 = tensors[f"{p}.W11.weight"].detach().float()
            _write_mat(slab, eo["w11_self_w"], w11[:, 0:128], is_bf16=is_bf16)
            _write_mat(slab, eo["w11_edge_w"], w11[:, 128:256], is_bf16=is_bf16)
            _write_mat(slab, eo["w11_nbr_w"], w11[:, 256:384], is_bf16=is_bf16)
            _write_f32(slab, eo["b11"], tensors[f"{p}.W11.bias"])
            _write_mat(slab, eo["w12_w"], tensors[f"{p}.W12.weight"], is_bf16=is_bf16)
            _write_f32(slab, eo["b12"], tensors[f"{p}.W12.bias"])
            _write_mat(slab, eo["w13_w"], tensors[f"{p}.W13.weight"], is_bf16=is_bf16)
            _write_f32(slab, eo["b13"], tensors[f"{p}.W13.bias"])
            _write_f32(slab, eo["norm3_w"], tensors[f"{p}.norm3.weight"])
            _write_f32(slab, eo["norm3_b"], tensors[f"{p}.norm3.bias"])

        for l in range(AFM_MPNN_NUM_DEC):
            p = f"decoder_layers.{l}"
            do = offsets["dec"][l]
            w1 = tensors[f"{p}.W1.weight"].detach().float()
            w1_vi = w1[:, 0:128]
            w1_e = w1[:, 128:256]
            w1_s = w1[:, 256:384]
            w1_vj = w1[:, 384:512]
            _write_mat(slab, do["w1_vi_w"], w1_vi, is_bf16=is_bf16)
            _write_mat(slab, do["w1_e_w"], w1_e, is_bf16=is_bf16)
            _write_mat(slab, do["w1_vj_w"], w1_vj, is_bf16=is_bf16)
            _write_f32(slab, do["b1"], tensors[f"{p}.W1.bias"])

            # Precompute L_s[22, 128]: rows 0..20 = W_s @ W1_s.T, row 21 = zeros sentinel.
            l_s = torch.zeros((AFM_MPNN_LS_ROWS, AFM_MPNN_C), dtype=torch.float32, device=w_s.device)
            l_s[:AFM_MPNN_VOCAB] = w_s @ w1_s.t()
            if is_bf16:
                _write_bytes(slab, do["l_s"], l_s.to(dtype=torch.bfloat16, device=target_dev))
            else:
                _write_f32(slab, do["l_s"], l_s)

            _write_mat(slab, do["w2_w"], tensors[f"{p}.W2.weight"], is_bf16=is_bf16)
            _write_f32(slab, do["b2"], tensors[f"{p}.W2.bias"])
            _write_mat(slab, do["w3_w"], tensors[f"{p}.W3.weight"], is_bf16=is_bf16)
            _write_f32(slab, do["b3"], tensors[f"{p}.W3.bias"])
            _write_f32(slab, do["norm1_w"], tensors[f"{p}.norm1.weight"])
            _write_f32(slab, do["norm1_b"], tensors[f"{p}.norm1.bias"])
            _write_mat(slab, do["dense_in_w"], tensors[f"{p}.dense.W_in.weight"], is_bf16=is_bf16)
            _write_f32(slab, do["dense_in_b"], tensors[f"{p}.dense.W_in.bias"])
            _write_mat(slab, do["dense_out_w"], tensors[f"{p}.dense.W_out.weight"], is_bf16=is_bf16)
            _write_f32(slab, do["dense_out_b"], tensors[f"{p}.dense.W_out.bias"])
            _write_f32(slab, do["norm2_w"], tensors[f"{p}.norm2.weight"])
            _write_f32(slab, do["norm2_b"], tensors[f"{p}.norm2.bias"])

        _write_mat(slab, offsets["w_out_w"], tensors["W_out.weight"], is_bf16=is_bf16)
        _write_f32(slab, offsets["w_out_b"], tensors["W_out.bias"])
        return slab

    if not use_cache:
        with torch.inference_mode(False), torch.no_grad():
            return _build(), offsets

    entry = GLOBAL_TORCH_SLAB_CACHE.get_or_build(
        model,
        ordered_params,
        device=target_dev,
        arch_id=0,
        precision_policy="bf16" if is_bf16 else "fp32",
        model_kind=_SLAB_CACHE_MODEL_KIND,
        op_flags=int(MpnnFlags.FAST_BF16 if is_bf16 else MpnnFlags.PRECISE_FP32),
        builder=_build,
    )
    return entry.slab, offsets


# ============================================================================
# Bit-exact Philox4x32-10 PRNG + exact W1-factorized CPU/PyTorch reference
# ============================================================================

def _philox4x32_10(
    c0: int, c1: int, c2: int, c3: int, k0: int, k1: int
) -> tuple[int, int, int, int]:
    m0 = 0xD2511F53
    m1 = 0xCD9E8D57
    w0 = 0x9E3779B9
    w1 = 0xBB67AE85
    mask32 = 0xFFFFFFFF
    c0 &= mask32
    c1 &= mask32
    c2 &= mask32
    c3 &= mask32
    k0 &= mask32
    k1 &= mask32
    for _ in range(10):
        p0 = m0 * c0
        p1 = m1 * c2
        hi0 = (p0 >> 32) & mask32
        lo0 = p0 & mask32
        hi1 = (p1 >> 32) & mask32
        lo1 = p1 & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + w0) & mask32
        k1 = (k1 + w1) & mask32
    return c0, c1, c2, c3


def _philox_noise_row(b: int, grp: int, seed: int, rng_offset: int) -> torch.Tensor:
    k0 = seed & 0xFFFFFFFF
    k1 = (seed >> 32) & 0xFFFFFFFF
    off_lo = rng_offset & 0xFFFFFFFF
    off_hi = (rng_offset >> 32) & 0xFFFFFFFF
    vals: list[float] = []
    for chunk in range(6):
        r0, r1, r2, r3 = _philox4x32_10(b, grp, off_lo + chunk, off_hi, k0, k1)
        for r in (r0, r1, r2, r3):
            if len(vals) < AFM_MPNN_VOCAB:
                vals.append(((r >> 8) + 0.5) * (1.0 / 16777216.0))
    return torch.tensor(vals, dtype=torch.float32)


def _rbf_f32(dist: torch.Tensor) -> torch.Tensor:
    mu = torch.linspace(2.0, 22.0, AFM_MPNN_NUM_RBF, dtype=torch.float32, device=dist.device)
    z = (dist.unsqueeze(-1) - mu) * 0.8
    return torch.exp(-(z * z))


def _deterministic_knn(ca: torch.Tensor, mask: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic ascending-j top-K Ca kNN matching ``mpnn_knn_kernel``."""
    g_sz, length, _ = ca.shape
    device = ca.device
    d_nbr_out = torch.empty((g_sz, length, k), dtype=torch.float32, device=device)
    e_idx_out = torch.empty((g_sz, length, k), dtype=torch.int64, device=device)
    for g in range(g_sz):
        ca_g = ca[g]
        m_g = mask[g]
        d2 = torch.sum((ca_g[:, None, :] - ca_g[None, :, :]) ** 2, dim=-1)
        m2 = m_g[:, None] * m_g[None, :]
        d_raw = m2 * torch.sqrt(d2 + 1e-6)
        d_max = d_raw.max(dim=-1, keepdim=True).values
        d_adj = d_raw + (1.0 - m2) * d_max
        # Ascending-j stable sort matches CUDA uint64_t (dist_bits, j) tie-break.
        for i in range(length):
            if float(m_g[i]) == 0.0:
                e_idx_out[g, i] = torch.arange(k, device=device, dtype=torch.int64)
                d_nbr_out[g, i] = 0.0
            else:
                row = d_adj[i]
                order = torch.argsort(row, stable=True)[:k]
                e_idx_out[g, i] = order
                d_nbr_out[g, i] = row[order]
    return d_nbr_out, e_idx_out


def mpnn_encode_ref(
    slab: torch.Tensor,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    residue_idx: torch.Tensor,
    chain_labels: torch.Tensor,
    *,
    k_neighbors: int = 48,
    is_bf16: bool = False,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact reference execution of Stage 1+2 directly from a packed MPNN slab."""
    off = compute_slab_offsets(is_bf16=is_bf16)
    x = X_backbone.detach().float()
    m = mask.detach().float()
    r_idx = residue_idx.detach().long()
    c_lbl = chain_labels.detach().long()
    g_sz, length, _, _ = x.shape
    k = min(int(k_neighbors), length)
    dev = x.device

    n_a, ca, c_a, o_a = x[:, :, 0, :], x[:, :, 1, :], x[:, :, 2, :], x[:, :, 3, :]
    b_vec = ca - n_a
    c_vec = c_a - ca
    a_vec = torch.cross(b_vec, c_vec, dim=-1)
    cb = -0.58273431 * a_vec + 0.56802827 * b_vec - 0.54067466 * c_vec + ca
    atoms = (n_a, ca, c_a, o_a, cb)

    d_nbr, e_idx = _deterministic_knn(ca, m, k)

    rbf_list: list[torch.Tensor] = [_rbf_f32(d_nbr)]
    e_exp = e_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
    for p in range(1, 25):
        src = atoms[_PAIR_U[p]]
        dst_all = atoms[_PAIR_V[p]]
        dst_nbr = torch.gather(
            dst_all[:, None, :, :].expand(-1, length, -1, -1), 2, e_exp
        )
        dist = torch.sqrt(torch.sum((src[:, :, None, :] - dst_nbr) ** 2, dim=-1) + 1e-6)
        rbf_list.append(_rbf_f32(dist))
    rbf_all = torch.cat(rbf_list, dim=-1)

    r_j = torch.gather(r_idx[:, None, :].expand(-1, length, -1), 2, e_idx)
    c_j = torch.gather(c_lbl[:, None, :].expand(-1, length, -1), 2, e_idx)
    same_chain = (c_lbl[:, :, None] == c_j).long()
    pos_bin = torch.clamp(r_idx[:, :, None] - r_j + 32, 0, 64) * same_chain + (1 - same_chain) * 65
    pos_lut = _read_f32(slab, off["pos_lut"], (AFM_MPNN_POS_BINS, AFM_MPNN_NUM_RBF)).to(dev)
    e_pos = pos_lut[pos_bin]

    e_raw = torch.cat([e_pos, rbf_all], dim=-1)
    w_ee = _read_mat_out_in(slab, off["edge_embed_w"], 128, AFM_MPNN_EDGE_IN, is_bf16=is_bf16).to(dev)
    ne_w = _read_f32(slab, off["norm_edges_w"], (128,)).to(dev)
    ne_b = _read_f32(slab, off["norm_edges_b"], (128,)).to(dev)
    w_e = _read_mat_out_in(slab, off["w_e_w"], 128, 128, is_bf16=is_bf16).to(dev)
    b_e = _read_f32(slab, off["w_e_b"], (128,)).to(dev)

    e_emb = F.linear(e_raw, w_ee)
    e_norm = F.layer_norm(e_emb, (128,), ne_w, ne_b, eps)
    h_e = F.linear(e_norm, w_e, b_e)
    h_v = torch.zeros((g_sz, length, 128), dtype=torch.float32, device=dev)
    if is_bf16:
        h_e = h_e.bfloat16().float()

    m_j = torch.gather(m[:, None, :].expand(-1, length, -1), 2, e_idx)
    m_att = (m[:, :, None] * m_j).unsqueeze(-1)
    e_idx_h = e_idx.unsqueeze(-1).expand(-1, -1, -1, 128)

    for l in range(AFM_MPNN_NUM_ENC):
        eo = off["enc"][l]
        w1_s = _read_mat_out_in(slab, eo["w1_self_w"], 128, 128, is_bf16=is_bf16).to(dev)
        w1_e = _read_mat_out_in(slab, eo["w1_edge_w"], 128, 128, is_bf16=is_bf16).to(dev)
        w1_n = _read_mat_out_in(slab, eo["w1_nbr_w"], 128, 128, is_bf16=is_bf16).to(dev)
        b1 = _read_f32(slab, eo["b1"], (128,)).to(dev)
        w2 = _read_mat_out_in(slab, eo["w2_w"], 128, 128, is_bf16=is_bf16).to(dev)
        b2 = _read_f32(slab, eo["b2"], (128,)).to(dev)
        w3 = _read_mat_out_in(slab, eo["w3_w"], 128, 128, is_bf16=is_bf16).to(dev)
        b3 = _read_f32(slab, eo["b3"], (128,)).to(dev)
        n1_w = _read_f32(slab, eo["norm1_w"], (128,)).to(dev)
        n1_b = _read_f32(slab, eo["norm1_b"], (128,)).to(dev)
        din_w = _read_mat_out_in(slab, eo["dense_in_w"], 512, 128, is_bf16=is_bf16).to(dev)
        din_b = _read_f32(slab, eo["dense_in_b"], (512,)).to(dev)
        dout_w = _read_mat_out_in(slab, eo["dense_out_w"], 128, 512, is_bf16=is_bf16).to(dev)
        dout_b = _read_f32(slab, eo["dense_out_b"], (128,)).to(dev)
        n2_w = _read_f32(slab, eo["norm2_w"], (128,)).to(dev)
        n2_b = _read_f32(slab, eo["norm2_b"], (128,)).to(dev)

        if l == 0:
            z1 = F.linear(h_e, w1_e, b1)
        else:
            p_self = F.linear(h_v, w1_s)
            p_nbr = F.linear(h_v, w1_n)
            p_nbr_j = torch.gather(p_nbr[:, None, :, :].expand(-1, length, -1, -1), 2, e_idx_h)
            z1 = F.linear(h_e, w1_e, b1) + p_self[:, :, None, :] + p_nbr_j
        z1 = F.gelu(z1)
        if is_bf16:
            z1 = z1.bfloat16().float()
        z2 = F.gelu(F.linear(z1, w2, b2))
        if is_bf16:
            z2 = z2.bfloat16().float()
        msg = m_att * F.linear(z2, w3, b3)
        dh = msg.sum(dim=2) / scale
        h_v = F.layer_norm(h_v + dh, (128,), n1_w, n1_b, eps)
        ff = F.linear(F.gelu(F.linear(h_v, din_w, din_b)), dout_w, dout_b)
        h_v = m[:, :, None] * F.layer_norm(h_v + ff, (128,), n2_w, n2_b, eps)
        if is_bf16:
            h_v = h_v.bfloat16().float()

        w11_s = _read_mat_out_in(slab, eo["w11_self_w"], 128, 128, is_bf16=is_bf16).to(dev)
        w11_e = _read_mat_out_in(slab, eo["w11_edge_w"], 128, 128, is_bf16=is_bf16).to(dev)
        w11_n = _read_mat_out_in(slab, eo["w11_nbr_w"], 128, 128, is_bf16=is_bf16).to(dev)
        b11 = _read_f32(slab, eo["b11"], (128,)).to(dev)
        w12 = _read_mat_out_in(slab, eo["w12_w"], 128, 128, is_bf16=is_bf16).to(dev)
        b12 = _read_f32(slab, eo["b12"], (128,)).to(dev)
        w13 = _read_mat_out_in(slab, eo["w13_w"], 128, 128, is_bf16=is_bf16).to(dev)
        b13 = _read_f32(slab, eo["b13"], (128,)).to(dev)
        n3_w = _read_f32(slab, eo["norm3_w"], (128,)).to(dev)
        n3_b = _read_f32(slab, eo["norm3_b"], (128,)).to(dev)

        p11_self = F.linear(h_v, w11_s)
        p11_nbr = F.linear(h_v, w11_n)
        p11_nbr_j = torch.gather(p11_nbr[:, None, :, :].expand(-1, length, -1, -1), 2, e_idx_h)
        ze1 = F.gelu(F.linear(h_e, w11_e, b11) + p11_self[:, :, None, :] + p11_nbr_j)
        if is_bf16:
            ze1 = ze1.bfloat16().float()
        ze2 = F.gelu(F.linear(ze1, w12, b12))
        if is_bf16:
            ze2 = ze2.bfloat16().float()
        h_e = F.layer_norm(h_e + F.linear(ze2, w13, b13), (128,), n3_w, n3_b, eps)
        if is_bf16:
            h_e = h_e.bfloat16().float()

    return h_v, h_e, e_idx


def mpnn_decode_sample_ref(
    slab: torch.Tensor,
    h_V_enc: torch.Tensor,
    h_E_enc: torch.Tensor,
    E_idx: torch.Tensor,
    mask: torch.Tensor,
    chain_mask: torch.Tensor,
    S_true: torch.Tensor,
    *,
    decoding_order: torch.Tensor | None = None,
    bias_per_res: torch.Tensor | None = None,
    temperature_per_res: torch.Tensor | None = None,
    omit_mask: torch.Tensor | None = None,
    group_offsets: torch.Tensor | None = None,
    group_nodes: torch.Tensor | None = None,
    group_weights: torch.Tensor | None = None,
    external_u_or_gumbel: torch.Tensor | None = None,
    seed: int = 0,
    rng_offset: int = 0,
    sample_mode: SampleMode | int = SampleMode.LIGAND,
    tie_groups: bool = False,
    simultaneous_groups: bool = False,
    shared_graph: bool = True,
    is_bf16: bool = False,
    scale: float = 30.0,
    eps: float = 1e-5,
    return_probs: bool = True,
    return_log_probs: bool = True,
) -> dict[str, torch.Tensor | None]:
    """Exact CPU/PyTorch reference of our 96x ``W1``-factorized persistent decoder."""
    off = compute_slab_offsets(is_bf16=is_bf16)
    hv_enc = h_V_enc.detach().float()
    he_enc = h_E_enc.detach().float()
    e_idx = E_idx.detach().long()
    m = mask.detach().float()
    cm = chain_mask.detach().float()
    s_true = S_true.detach().long()
    dev = hv_enc.device
    mode = SampleMode(int(sample_mode))
    bsz, length = s_true.shape
    k = int(e_idx.shape[2])
    g_sz = 1 if shared_graph else bsz

    dec_w = []
    for l in range(AFM_MPNN_NUM_DEC):
        do = off["dec"][l]
        dec_w.append(
            {
                "w1_vi": _read_mat_out_in(slab, do["w1_vi_w"], 128, 128, is_bf16=is_bf16).to(dev),
                "w1_e": _read_mat_out_in(slab, do["w1_e_w"], 128, 128, is_bf16=is_bf16).to(dev),
                "w1_vj": _read_mat_out_in(slab, do["w1_vj_w"], 128, 128, is_bf16=is_bf16).to(dev),
                "b1": _read_f32(slab, do["b1"], (128,)).to(dev),
                "l_s": _read_rows_mat(slab, do["l_s"], AFM_MPNN_LS_ROWS, 128, is_bf16=is_bf16).to(dev),
                "w2": _read_mat_out_in(slab, do["w2_w"], 128, 128, is_bf16=is_bf16).to(dev),
                "b2": _read_f32(slab, do["b2"], (128,)).to(dev),
                "w3": _read_mat_out_in(slab, do["w3_w"], 128, 128, is_bf16=is_bf16).to(dev),
                "b3": _read_f32(slab, do["b3"], (128,)).to(dev),
                "n1_w": _read_f32(slab, do["norm1_w"], (128,)).to(dev),
                "n1_b": _read_f32(slab, do["norm1_b"], (128,)).to(dev),
                "din_w": _read_mat_out_in(slab, do["dense_in_w"], 512, 128, is_bf16=is_bf16).to(dev),
                "din_b": _read_f32(slab, do["dense_in_b"], (512,)).to(dev),
                "dout_w": _read_mat_out_in(slab, do["dense_out_w"], 128, 512, is_bf16=is_bf16).to(dev),
                "dout_b": _read_f32(slab, do["dense_out_b"], (128,)).to(dev),
                "n2_w": _read_f32(slab, do["norm2_w"], (128,)).to(dev),
                "n2_b": _read_f32(slab, do["norm2_b"], (128,)).to(dev),
            }
        )
    w_out_w = _read_mat_out_in(slab, off["w_out_w"], 21, 128, is_bf16=is_bf16).to(dev)
    w_out_b = _read_f32(slab, off["w_out_b"], (21,)).to(dev)

    # Precompute P_e[3, G, L, K, 128] and P_v0[3, G, L, 128] ONCE before decoding loop.
    p_e = [F.linear(he_enc, dec_w[l]["w1_e"], dec_w[l]["b1"]) for l in range(3)]
    p_v0 = [F.linear(hv_enc, dec_w[l]["w1_vj"]) for l in range(3)]

    s_out = torch.full((bsz, length), AFM_MPNN_SENTINEL_AA, dtype=torch.int64, device=dev)
    probs_out = torch.zeros((bsz, length, 21), dtype=torch.float32, device=dev) if return_probs else None
    lp_out = torch.zeros((bsz, length, 21), dtype=torch.float32, device=dev) if return_log_probs else None

    if tie_groups:
        assert group_offsets is not None and group_nodes is not None
        g_off = group_offsets.detach().cpu().tolist()
        g_nod = group_nodes.detach().cpu().tolist()
        g_wt = (
            group_weights.detach().cpu().tolist()
            if group_weights is not None
            else [1.0] * length
        )
        n_grp = len(g_off) - 1
    else:
        assert decoding_order is not None
        d_ord_cpu = decoding_order.detach().cpu().tolist()
        n_grp = length

    for b in range(bsz):
        g_idx = 0 if shared_graph else b
        rank = [0] * length
        if tie_groups:
            for grp in range(n_grp):
                for pos in range(g_off[grp], g_off[grp + 1]):
                    rank[int(g_nod[pos])] = grp if simultaneous_groups else pos
        else:
            for pos in range(length):
                rank[int(d_ord_cpu[b][pos])] = pos

        s_cur = [AFM_MPNN_SENTINEL_AA] * length
        h_v_stack = [torch.zeros((length, 128), dtype=torch.float32, device=dev) for _ in range(3)]
        p_v = [torch.zeros((length, 128), dtype=torch.float32, device=dev) for _ in range(2)]

        for grp in range(n_grp):
            if tie_groups:
                p_start, p_end = int(g_off[grp]), int(g_off[grp + 1])
                t_first = int(g_nod[p_start])
                t_last = int(g_nod[p_end - 1])
            else:
                p_start, p_end = grp, grp + 1
                t_first = int(d_ord_cpu[b][grp])
                t_last = t_first

            group_logits = torch.zeros((21,), dtype=torch.float32, device=dev)
            for pos in range(p_start, p_end):
                t = int(g_nod[pos]) if tie_groups else t_first
                w_t = float(g_wt[pos]) if tie_groups else 1.0
                m_t = float(m[g_idx, t])
                cm_t = m_t * float(cm[b, t])
                rank_t = rank[t]

                if m_t == 0.0:
                    h_v_t = torch.zeros((128,), dtype=torch.float32, device=dev)
                    for l in range(3):
                        h_v_stack[l][t] = 0.0
                    for l in range(2):
                        p_v[l][t] = 0.0
                else:
                    nbrs = e_idx[g_idx, t]
                    nbrs_list = nbrs.tolist()
                    bw_mask = torch.tensor(
                        [1.0 if rank[j] < rank_t else 0.0 for j in nbrs_list],
                        dtype=torch.float32,
                        device=dev,
                    ).unsqueeze(-1)
                    aa_j = torch.tensor(
                        [s_cur[j] if 0 <= s_cur[j] <= 21 else 21 for j in nbrs_list],
                        dtype=torch.int64,
                        device=dev,
                    )

                    for l in range(3):
                        dw = dec_w[l]
                        h_cur = hv_enc[g_idx, t] if l == 0 else h_v_stack[l - 1][t]
                        p_vi = F.linear(h_cur, dw["w1_vi"])
                        ls_j = dw["l_s"][aa_j]
                        pv_j = p_v0[0][g_idx, nbrs] if l == 0 else p_v[l - 1][nbrs]
                        pv0_j = p_v0[l][g_idx, nbrs]
                        z1 = (
                            p_e[l][g_idx, t]
                            + p_vi.unsqueeze(0)
                            + bw_mask * (ls_j + pv_j)
                            + (1.0 - bw_mask) * pv0_j
                        )
                        z1 = F.gelu(z1)
                        if is_bf16:
                            z1 = z1.bfloat16().float()
                        z2 = F.gelu(F.linear(z1, dw["w2"], dw["b2"]))
                        if is_bf16:
                            z2 = z2.bfloat16().float()
                        dh = F.linear(z2, dw["w3"], dw["b3"]).sum(dim=0) / scale
                        h_cur = F.layer_norm(h_cur + dh, (128,), dw["n1_w"], dw["n1_b"], eps)
                        ff = F.linear(
                            F.gelu(F.linear(h_cur, dw["din_w"], dw["din_b"])),
                            dw["dout_w"],
                            dw["dout_b"],
                        )
                        h_cur = m_t * F.layer_norm(h_cur + ff, (128,), dw["n2_w"], dw["n2_b"], eps)
                        h_v_stack[l][t] = h_cur
                        if l + 1 < 3:
                            p_v[l][t] = F.linear(h_cur, dec_w[l + 1]["w1_vj"])
                    h_v_t = h_v_stack[2][t]

                logits = F.linear(h_v_t, w_out_w, w_out_b)
                if lp_out is not None:
                    lp_out[b, t] = cm_t * F.log_softmax(logits, dim=-1)

                if mode == SampleMode.LIGAND:
                    group_logits = group_logits + w_t * logits
                elif mode == SampleMode.PROTEIN:
                    temp_t = float(temperature_per_res[b, t]) if temperature_per_res is not None else 1.0
                    group_logits = group_logits + w_t * (logits / temp_t)
                else:
                    bias_t = (
                        bias_per_res[b, t].float()
                        if bias_per_res is not None
                        else torch.zeros((21,), dtype=torch.float32, device=dev)
                    )
                    group_logits = group_logits + w_t * (logits + bias_t)

            temp_first = float(temperature_per_res[b, t_first]) if temperature_per_res is not None else 1.0
            temp_last = float(temperature_per_res[b, t_last]) if temperature_per_res is not None else 1.0
            bias_last = (
                bias_per_res[b, t_last].float()
                if bias_per_res is not None
                else torch.zeros((21,), dtype=torch.float32, device=dev)
            )
            omit_last = (
                omit_mask[b, t_last].float()
                if omit_mask is not None
                else torch.zeros((21,), dtype=torch.float32, device=dev)
            )

            if external_u_or_gumbel is not None:
                noise = external_u_or_gumbel[b, t_first].float()
            else:
                noise = _philox_noise_row(b, grp, seed, rng_offset).to(dev)

            s_draw = 0
            if mode == SampleMode.LIGAND:
                p21 = F.softmax((group_logits + bias_last) / temp_first, dim=-1)
                sum20 = float(p21[:20].sum())
                probs = torch.zeros((21,), dtype=torch.float32, device=dev)
                if sum20 > 0.0:
                    probs[:20] = p21[:20] / sum20
                best_sc = -1.0
                for c in range(20):
                    pc = float(probs[c])
                    if pc <= 0.0:
                        continue
                    u = max(min(float(noise[c]), 1.0 - 1e-7), 1e-7)
                    sc = pc / (-math.log(u))
                    if sc > best_sc:
                        best_sc = sc
                        s_draw = c
            elif mode == SampleMode.PROTEIN:
                adj = group_logits + bias_last / temp_last - 1e8 * omit_last
                probs = F.softmax(adj, dim=-1)
                best_sc = -1.0
                for c in range(21):
                    pc = float(probs[c])
                    if pc <= 0.0:
                        continue
                    u = max(min(float(noise[c]), 1.0 - 1e-7), 1e-7)
                    sc = pc / (-math.log(u))
                    if sc > best_sc:
                        best_sc = sc
                        s_draw = c
            else:
                scaled = group_logits / temp_first
                probs = torch.zeros((21,), dtype=torch.float32, device=dev)
                probs[:20] = F.softmax(scaled[:20], dim=-1)
                best_val = -float("inf")
                for c in range(20):
                    if external_u_or_gumbel is not None:
                        gv = float(noise[c])
                    else:
                        u = max(min(float(noise[c]), 1.0 - 1e-7), 1e-7)
                        gv = -math.log(-math.log(u))
                    val = float(scaled[c]) + gv
                    if c == 0 or val > best_val:
                        best_val = val
                        s_draw = c

            for pos in range(p_start, p_end):
                t = int(g_nod[pos]) if tie_groups else t_first
                cm_t = float(m[g_idx, t]) * float(cm[b, t])
                if probs_out is not None:
                    probs_out[b, t] = cm_t * probs
                if cm_t == 0.0:
                    s_draw = int(s_true[b, t])
                s_cur[t] = s_draw
                s_out[b, t] = s_draw

    return {"S": s_out, "probs": probs_out, "log_probs": lp_out}


def mpnn_sample_ref(
    slab: torch.Tensor,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    residue_idx: torch.Tensor,
    chain_labels: torch.Tensor,
    chain_mask: torch.Tensor,
    S_true: torch.Tensor,
    *,
    k_neighbors: int = 48,
    **kwargs: Any,
) -> dict[str, torch.Tensor | None]:
    """Fused CPU/PyTorch reference: ``mpnn_encode_ref`` + ``mpnn_decode_sample_ref``."""
    is_bf16 = bool(kwargs.get("is_bf16", False))
    scale = float(kwargs.get("scale", 30.0))
    eps = float(kwargs.get("eps", 1e-5))
    h_v, h_e, e_idx = mpnn_encode_ref(
        slab,
        X_backbone,
        mask,
        residue_idx,
        chain_labels,
        k_neighbors=k_neighbors,
        is_bf16=is_bf16,
        scale=scale,
        eps=eps,
    )
    return mpnn_decode_sample_ref(slab, h_v, h_e, e_idx, mask, chain_mask, S_true, **kwargs)


# ============================================================================
# High-level plan API + optional native CUDA dispatch (bound by Track I)
# ============================================================================

@dataclass(frozen=True)
class MpnnPlan:
    """Prepared weight slab and metadata for one MPNN module instance."""

    model_type: str
    slab: torch.Tensor
    offsets: dict[str, Any]
    k_neighbors: int
    is_bf16: bool
    device: torch.device


def prepare_mpnn(
    model: nn.Module,
    *,
    model_type: str | None = None,
    device: torch.device | str | None = None,
    is_bf16: bool = False,
    strict: bool = False,
) -> MpnnPlan:
    """Validate and pack *model* into a cached 256B-aligned MPNN slab."""
    mt = model_type or _infer_model_type(model)
    try:
        slab, offsets = pack_mpnn_slab(model, is_bf16=is_bf16, device=device)
    except Exception:
        if strict:
            raise
        raise
    return MpnnPlan(
        model_type=mt,
        slab=slab,
        offsets=offsets,
        k_neighbors=_infer_k_neighbors(model),
        is_bf16=bool(is_bf16),
        device=slab.device,
    )


def _get_native_op(name: str) -> Any | None:
    try:
        from ariax_formers.torch import ops as afm_ops
    except Exception:
        return None
    fn = getattr(afm_ops, name, None)
    return fn if callable(fn) else None


def _build_tied_csr(
    decoding_order_row0: Sequence[int],
    groups: Sequence[Sequence[int]],
    weights_map: Mapping[int, float] | Sequence[Sequence[float]] | None,
    length: int,
    *,
    divide_by_group_size: bool = False,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match upstream LigandMPNN / ProteinMPNN tied decoding group construction."""
    weight_by_res = [1.0] * length
    if isinstance(weights_map, Mapping):
        for res_i, w in weights_map.items():
            if 0 <= int(res_i) < length:
                weight_by_res[int(res_i)] = float(w)
    elif weights_map is not None:
        if (
            getattr(weights_map, "ndim", None) == 1
            or (
                isinstance(weights_map, Sequence)
                and not isinstance(weights_map, (str, bytes))
                and len(weights_map) > 0
                and not isinstance(weights_map[0], (Sequence, Mapping))
                and getattr(weights_map[0], "ndim", 0) == 0
            )
        ):
            for res_i, w in enumerate(weights_map):
                if 0 <= res_i < length:
                    weight_by_res[res_i] = float(w)
        else:
            for grp, w_grp in zip(groups, weights_map):
                for res_i, w in zip(grp, w_grp):
                    if 0 <= int(res_i) < length:
                        weight_by_res[int(res_i)] = float(w)

    seen: set[int] = set()
    new_groups: list[list[int]] = []
    for t_dec in decoding_order_row0:
        t_int = int(t_dec)
        if t_int in seen:
            continue
        matched = next((list(g) for g in groups if t_int in g), None)
        grp_list = [int(x) for x in matched] if matched is not None else [t_int]
        new_groups.append(grp_list)
        seen.update(grp_list)

    offsets = [0]
    nodes: list[int] = []
    weights: list[float] = []
    for g_list in new_groups:
        denom = float(len(g_list)) if (divide_by_group_size and len(g_list) > 0) else 1.0
        for idx in g_list:
            nodes.append(idx)
            weights.append(weight_by_res[idx] / denom)
        offsets.append(len(nodes))

    return (
        torch.tensor(offsets, dtype=torch.int32, device=device),
        torch.tensor(nodes, dtype=torch.int32, device=device),
        torch.tensor(weights, dtype=torch.float32, device=device),
        torch.tensor(list(itertools.chain(*new_groups)), dtype=torch.int64, device=device),
    )


def _mpnn_mps_ready(op_name: str) -> bool:
    """Lazy check whether native Metal MPNN MPS op is enabled and registered."""
    if afm_env.is_disabled():
        return False
    try:
        from ariax_formers.core import backends as afm_backends
        from ariax_formers.metal import _mps_dispatch

        backend = afm_backends.configured_backend()
        if backend in ("cuda", "tpu", "cpu"):
            return False
        if not _mps_dispatch.is_mps_native_available(
            auto_build=True,
            require_experimental_flag=(backend == "auto"),
        ):
            return False
        ext = _mps_dispatch._get_ext(require=False, auto_build=False)
        return ext is not None and hasattr(ext, op_name)
    except Exception:
        return False


def sample_mpnn(
    plan: MpnnPlan,
    features: Mapping[str, torch.Tensor],
    *,
    decoding_order: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
    seed: int = 0,
    rng_offset: int = 0,
    uniform: torch.Tensor | None = None,
    gumbel: torch.Tensor | None = None,
    sample_mode: SampleMode = SampleMode.LIGAND,
    bias_per_res: torch.Tensor | None = None,
    omit_mask: torch.Tensor | None = None,
    group_offsets: torch.Tensor | None = None,
    group_nodes: torch.Tensor | None = None,
    group_weights: torch.Tensor | None = None,
    tie_groups: bool = False,
    simultaneous_groups: bool = False,
    shared_graph: bool | None = None,
    h_V_enc: torch.Tensor | None = None,
    h_E_enc: torch.Tensor | None = None,
    E_idx: torch.Tensor | None = None,
    use_ref_on_cpu: bool = False,
) -> dict[str, torch.Tensor] | None:
    """Dispatch MPNN sampling via Track I native CUDA op, or CPU ref when requested."""
    s_true = features["S"]
    mask = features["mask"]
    cm = features["chain_mask"]
    bsz, length = int(s_true.shape[0]), int(s_true.shape[1])
    if shared_graph is None:
        x_feat = features.get("X")
        if x_feat is not None and hasattr(x_feat, "shape") and len(x_feat.shape) >= 1:
            shared_graph = int(x_feat.shape[0]) == 1
        else:
            shared_graph = bsz == 1
    if bsz <= 0 or bsz > AFM_MPNN_MAX_BATCH or length <= 0 or length > AFM_MPNN_MAX_L:
        record_decline("mpnn", "mpnn_sample_fwd", "shape_out_of_bounds")
        return None
    k = min(plan.k_neighbors, length)
    if k <= 0 or k > AFM_MPNN_MAX_K:
        record_decline("mpnn", "mpnn_sample_fwd", "k_out_of_bounds")
        return None

    dev = plan.device
    if isinstance(temperature, torch.Tensor):
        temp_res = temperature.to(dtype=torch.float32, device=dev)
    else:
        temp_res = torch.full((bsz, length), float(temperature), dtype=torch.float32, device=dev)

    ext_noise = gumbel if sample_mode == SampleMode.JAX_GUMBEL else uniform
    flags = int(MpnnFlags.RETURN_PROBS | MpnnFlags.RETURN_LOG_PROBS)
    if shared_graph:
        flags |= int(MpnnFlags.SHARED_GRAPH)
    if tie_groups:
        flags |= int(MpnnFlags.TIE_GROUPS)
    if simultaneous_groups:
        flags |= int(MpnnFlags.SIMULTANEOUS_GROUPS)
    if ext_noise is not None:
        flags |= int(MpnnFlags.EXTERNAL_NOISE)
    if plan.is_bf16:
        flags |= int(MpnnFlags.FAST_BF16)
    if h_V_enc is not None:
        flags |= int(MpnnFlags.LIGAND_MODE)

    if dev.type == "cuda":
        if h_V_enc is not None and h_E_enc is not None and E_idx is not None:
            native_fn = _get_native_op("mpnn_decode_sample_fwd")
            if native_fn is not None:
                s_out, probs, log_probs = native_fn(
                    plan.slab,
                    h_V_enc,
                    h_E_enc,
                    E_idx.to(torch.int32),
                    mask.float(),
                    cm.float(),
                    s_true.to(torch.int32),
                    decoding_order.to(torch.int32),
                    bias_per_res,
                    temp_res,
                    omit_mask,
                    group_offsets,
                    group_nodes,
                    group_weights,
                    ext_noise,
                    int(seed),
                    int(rng_offset),
                    int(sample_mode),
                    int(flags),
                    30.0,
                    1e-5,
                )
                record_dispatch("mpnn", "mpnn_decode_sample_fwd", "cuda")
                return {
                    "S": s_out.long(),
                    "probs": probs,
                    "sampling_probs": probs[:, :, :20],
                    "log_probs": log_probs,
                    "decoding_order": decoding_order.long(),
                }
        else:
            native_fn = _get_native_op("mpnn_sample_fwd")
            if native_fn is not None:
                s_out, probs, log_probs = native_fn(
                    plan.slab,
                    features["X"].float(),
                    mask.float(),
                    features["R_idx"].to(torch.int32),
                    features["chain_labels"].to(torch.int32),
                    cm.float(),
                    s_true.to(torch.int32),
                    decoding_order.to(torch.int32),
                    bias_per_res,
                    temp_res,
                    omit_mask,
                    group_offsets,
                    group_nodes,
                    group_weights,
                    ext_noise,
                    int(seed),
                    int(rng_offset),
                    int(k),
                    int(sample_mode),
                    int(flags),
                    30.0,
                    1e-5,
                )
                record_dispatch("mpnn", "mpnn_sample_fwd", "cuda")
                return {
                    "S": s_out.long(),
                    "probs": probs,
                    "sampling_probs": probs[:, :, :20],
                    "log_probs": log_probs,
                    "decoding_order": decoding_order.long(),
                }
        record_decline("mpnn", "mpnn_sample_fwd", "native_op_unavailable")
        return None

    if dev.type == "mps":
        from ariax_formers.metal import _mps_dispatch

        use_decode = h_V_enc is not None and h_E_enc is not None and E_idx is not None
        op_name = "mpnn_decode_sample_fwd" if use_decode else "mpnn_full_fwd"
        if decoding_order is None and not tie_groups:
            record_decline("mpnn", op_name, "missing_decoding_order")
            return None
        if not _mpnn_mps_ready(op_name):
            record_decline("mpnn", op_name, "native_op_unavailable")
            return None
        try:
            h_dt = torch.bfloat16 if plan.is_bf16 else torch.float32
            slab_mps = plan.slab if plan.slab.device == dev else plan.slab.to(device=dev)
            mask_f = mask.to(device=dev, dtype=torch.float32)
            cm_f = cm.to(device=dev, dtype=torch.float32)
            s_i32 = s_true.to(device=dev, dtype=torch.int32)
            order_i32 = decoding_order.to(device=dev, dtype=torch.int32) if decoding_order is not None else None
            bias_f = bias_per_res.to(device=dev, dtype=torch.float32) if bias_per_res is not None else None
            temp_f = temp_res.to(device=dev, dtype=torch.float32) if temp_res is not None else None
            omit_u8 = omit_mask.to(device=dev, dtype=torch.uint8) if omit_mask is not None else None
            go_i32 = group_offsets.to(device=dev, dtype=torch.int32) if group_offsets is not None else None
            gn_i32 = group_nodes.to(device=dev, dtype=torch.int32) if group_nodes is not None else None
            gw_f = group_weights.to(device=dev, dtype=torch.float32) if group_weights is not None else None
            noise_f = ext_noise.to(device=dev, dtype=torch.float32) if ext_noise is not None else None

            if use_decode:
                s_out, probs, log_probs, _logits = _mps_dispatch.mpnn_decode_sample(
                    slab_mps,
                    h_V_enc.to(device=dev, dtype=h_dt),
                    h_E_enc.to(device=dev, dtype=h_dt),
                    E_idx.to(device=dev, dtype=torch.int32),
                    mask_f,
                    cm_f,
                    s_i32,
                    decoding_order=order_i32,
                    bias=bias_f,
                    temperature=temp_f,
                    omit_aa_mask=omit_u8,
                    group_offsets=go_i32,
                    group_nodes=gn_i32,
                    group_weights=gw_f,
                    u_or_gumbel=noise_f,
                    seed=int(seed),
                    rng_offset=int(rng_offset),
                    sample_mode=int(sample_mode),
                    flags=int(flags),
                    scale=30.0,
                    eps=1e-5,
                )
            else:
                s_out, probs, log_probs, _logits, _hv, _he, _ei = _mps_dispatch.mpnn_full(
                    slab_mps,
                    mask_f,
                    cm_f,
                    s_i32,
                    X_backbone=features["X"].to(device=dev, dtype=torch.float32),
                    residue_idx=features["R_idx"].to(device=dev, dtype=torch.int32),
                    chain_labels=features["chain_labels"].to(device=dev, dtype=torch.int32),
                    decoding_order=order_i32,
                    bias=bias_f,
                    temperature=temp_f,
                    omit_aa_mask=omit_u8,
                    group_offsets=go_i32,
                    group_nodes=gn_i32,
                    group_weights=gw_f,
                    u_or_gumbel=noise_f,
                    K=int(k),
                    seed=int(seed),
                    rng_offset=int(rng_offset),
                    sample_mode=int(sample_mode),
                    flags=int(flags),
                    scale=30.0,
                    eps=1e-5,
                )
            res_dict = {
                "S": s_out.long(),
                "probs": probs,
                "sampling_probs": probs[:, :, :20],
                "log_probs": log_probs,
                "decoding_order": decoding_order.long() if decoding_order is not None else None,
            }
            record_dispatch("mpnn", op_name, "mps")
            return res_dict
        except Exception:
            record_decline("mpnn", op_name, "mps_dispatch_error")
            return None

    if not use_ref_on_cpu:
        record_decline("mpnn", "mpnn_sample_fwd", "non_cuda_device")
        return None

    if h_V_enc is not None and h_E_enc is not None and E_idx is not None:
        out = mpnn_decode_sample_ref(
            plan.slab,
            h_V_enc,
            h_E_enc,
            E_idx,
            mask,
            cm,
            s_true,
            decoding_order=decoding_order,
            bias_per_res=bias_per_res,
            temperature_per_res=temp_res,
            omit_mask=omit_mask,
            group_offsets=group_offsets,
            group_nodes=group_nodes,
            group_weights=group_weights,
            external_u_or_gumbel=ext_noise,
            seed=seed,
            rng_offset=rng_offset,
            sample_mode=sample_mode,
            tie_groups=tie_groups,
            simultaneous_groups=simultaneous_groups,
            shared_graph=shared_graph,
            is_bf16=plan.is_bf16,
        )
    else:
        out = mpnn_sample_ref(
            plan.slab,
            features["X"],
            mask,
            features["R_idx"],
            features["chain_labels"],
            cm,
            s_true,
            k_neighbors=k,
            decoding_order=decoding_order,
            bias_per_res=bias_per_res,
            temperature_per_res=temp_res,
            omit_mask=omit_mask,
            group_offsets=group_offsets,
            group_nodes=group_nodes,
            group_weights=group_weights,
            external_u_or_gumbel=ext_noise,
            seed=seed,
            rng_offset=rng_offset,
            sample_mode=sample_mode,
            tie_groups=tie_groups,
            simultaneous_groups=simultaneous_groups,
            shared_graph=shared_graph,
            is_bf16=plan.is_bf16,
        )
    probs_t = out["probs"]
    lp_t = out["log_probs"]
    assert probs_t is not None and lp_t is not None
    return {
        "S": out["S"].long(),  # type: ignore[union-attr]
        "probs": probs_t,
        "sampling_probs": probs_t[:, :, :20],
        "log_probs": lp_t,
        "decoding_order": decoding_order.long(),
    }


# ============================================================================
# Zero-patch hooks for dauparas/LigandMPNN & dauparas/ProteinMPNN
# ============================================================================

_STATE_LOCK = threading.RLock()


def _ineligible_module_reason(model: nn.Module) -> str | None:
    if model.training:
        return "ineligible_module"
    feats = getattr(model, "features", None)
    if feats is None:
        return "ineligible_module"
    if float(getattr(feats, "augment_eps", 0.0)) > 0.0:
        return "ineligible_module"
    if bool(getattr(model, "ca_only", False)):
        return "ineligible_module"
    if bool(getattr(model, "embed_diffusion_time", False)) or hasattr(model, "fourier_embedding"):
        return "embed_diffusion_time_unsupported"
    if (
        getattr(model, "time_cond_dim", None) is not None
        or hasattr(model, "time_block")
        or bool(getattr(model, "input_S_is_embeddings", False))
        or any(
            hasattr(layer, "time_block1") or hasattr(layer, "time_block2") or hasattr(layer, "time_block")
            for layer in (
                *tuple(getattr(model, "encoder_layers", ()) or ()),
                *tuple(getattr(model, "decoder_layers", ()) or ()),
            )
        )
    ):
        return "noise_conditional_mpnn_unsupported"
    return None


def _is_eligible_module(model: nn.Module) -> bool:
    return _ineligible_module_reason(model) is None


_MPNN_BASE_PARAMS: frozenset[str] = frozenset(
    {
        "X",
        "randn",
        "S_true",
        "chain_mask",
        "chain_encoding_all",
        "residue_idx",
        "mask",
        "temperature",
        "omit_AAs_np",
        "bias_AAs_np",
        "chain_M_pos",
        "omit_AA_mask",
        "pssm_coef",
        "pssm_bias",
        "pssm_multi",
        "pssm_log_odds_flag",
        "pssm_log_odds_mask",
        "pssm_bias_flag",
        "bias_by_res",
    }
)
_MPNN_TIED_PARAMS: frozenset[str] = _MPNN_BASE_PARAMS | frozenset({"tied_pos", "tied_beta"})
_MPNN_INERT_KUHLMAN_PARAMS: frozenset[str] = frozenset({"invert_probs", "bidir", "bidir_table_dir"})


def _ligand_mpnn_sample_wrapper(orig_sample: Any) -> Any:
    def wrapped(self: nn.Module, feature_dict: dict[str, Any]) -> dict[str, Any]:
        inelig_reason = _ineligible_module_reason(self)
        if inelig_reason is not None:
            record_decline("mpnn", "ligand_mpnn_sample", inelig_reason)
            return orig_sample(self, feature_dict)
        if not isinstance(feature_dict, Mapping):
            record_decline("mpnn", "ligand_mpnn_sample", "invalid_feature_dict")
            return orig_sample(self, feature_dict)
        if feature_dict.get("structure_noise_level") is not None:
            record_decline("mpnn", "ligand_mpnn_sample", "embed_diffusion_time_unsupported")
            return orig_sample(self, feature_dict)
        if "S" not in feature_dict or not isinstance(feature_dict["S"], torch.Tensor):
            record_decline("mpnn", "ligand_mpnn_sample", "missing_or_invalid_S")
            return orig_sample(self, feature_dict)
        s_true_in = feature_dict["S"]
        if s_true_in.ndim != 2:
            record_decline("mpnn", "ligand_mpnn_sample", "shape_out_of_bounds")
            return orig_sample(self, feature_dict)
        dev_type = s_true_in.device.type
        model_type = _infer_model_type(self)
        needs_encode = model_type not in ("protein_mpnn", "soluble_mpnn")
        if dev_type == "cuda":
            native_sample = _get_native_op("mpnn_sample_fwd")
            native_decode = _get_native_op("mpnn_decode_sample_fwd")
            if (native_decode is None) if needs_encode else (native_sample is None):
                record_decline("mpnn", "ligand_mpnn_sample", "native_op_unavailable")
                return orig_sample(self, feature_dict)
        elif dev_type == "mps":
            needed_op = "mpnn_decode_sample_fwd" if needs_encode else "mpnn_full_fwd"
            if not _mpnn_mps_ready(needed_op):
                record_decline("mpnn", "ligand_mpnn_sample", "native_op_unavailable")
                return orig_sample(self, feature_dict)
        else:
            record_decline("mpnn", "ligand_mpnn_sample", "non_cuda_device")
            return orig_sample(self, feature_dict)

        raw_b_dec = feature_dict.get("batch_size")
        if raw_b_dec is None or isinstance(raw_b_dec, bool):
            record_decline("mpnn", "ligand_mpnn_sample", "missing_or_invalid_batch_size")
            return orig_sample(self, feature_dict)
        try:
            b_dec = int(raw_b_dec)
        except Exception:
            record_decline("mpnn", "ligand_mpnn_sample", "missing_or_invalid_batch_size")
            return orig_sample(self, feature_dict)
        b_enc, length = int(s_true_in.shape[0]), int(s_true_in.shape[1])
        shared_graph = b_enc == 1
        if (
            b_dec <= 0
            or b_enc <= 0
            or length <= 0
            or (not shared_graph and b_enc != b_dec)
            or b_dec > AFM_MPNN_MAX_BATCH
            or length > AFM_MPNN_MAX_L
        ):
            record_decline("mpnn", "ligand_mpnn_sample", "shape_out_of_bounds")
            return orig_sample(self, feature_dict)

        req_tensor_keys: tuple[str, ...] = (
            ("mask", "chain_mask", "randn", "bias")
            if needs_encode
            else ("mask", "chain_mask", "randn", "bias", "X", "R_idx", "chain_labels")
        )
        for req_k in req_tensor_keys:
            if not isinstance(feature_dict.get(req_k), torch.Tensor):
                record_decline("mpnn", "ligand_mpnn_sample", f"missing_or_invalid_{req_k}")
                return orig_sample(self, feature_dict)
        if feature_dict["bias"].ndim != 3 or int(feature_dict["bias"].shape[0]) <= 0:
            record_decline("mpnn", "ligand_mpnn_sample", "missing_or_invalid_bias")
            return orig_sample(self, feature_dict)
        raw_temp = feature_dict.get("temperature")
        if raw_temp is None or isinstance(raw_temp, bool):
            record_decline("mpnn", "ligand_mpnn_sample", "missing_or_invalid_temperature")
            return orig_sample(self, feature_dict)
        try:
            temp_val = float(raw_temp)
        except Exception:
            record_decline("mpnn", "ligand_mpnn_sample", "missing_or_invalid_temperature")
            return orig_sample(self, feature_dict)
        raw_temp_res = feature_dict.get("temperature_per_residue")
        if raw_temp_res is not None and (
            not isinstance(raw_temp_res, torch.Tensor)
            or raw_temp_res.ndim != 2
            or int(raw_temp_res.shape[0]) <= 0
        ):
            record_decline("mpnn", "ligand_mpnn_sample", "invalid_temperature_per_residue")
            return orig_sample(self, feature_dict)

        try:
            plan = prepare_mpnn(self, model_type=model_type, device=s_true_in.device)
        except Exception:
            record_decline("mpnn", "ligand_mpnn_sample", "prepare_error")
            return orig_sample(self, feature_dict)

        mask = feature_dict["mask"].float()
        cm_eff = (mask * feature_dict["chain_mask"].float()).repeat(b_dec // b_enc, 1)
        s_true = s_true_in.repeat(b_dec // b_enc, 1)
        randn = feature_dict["randn"]
        decoding_order = torch.argsort((cm_eff + 1e-4) * torch.abs(randn), dim=-1)
        temp_res = raw_temp_res
        if temp_res is None:
            temp_res = torch.full((b_dec, length), temp_val, dtype=torch.float32, device=s_true.device)
        else:
            temp_res = temp_res.float().repeat(b_dec // int(temp_res.shape[0]), 1)
        bias = feature_dict["bias"].float()
        bias = bias.repeat(b_dec // int(bias.shape[0]), 1, 1)

        sym_res = feature_dict.get("symmetry_residues", [[]])
        sym_wts = feature_dict.get("symmetry_weights", [[]])
        tie = not (len(sym_res) == 1 and len(sym_res[0]) == 0)
        g_off = g_nod = g_wt = None
        if tie:
            g_off, g_nod, g_wt, flat_order = _build_tied_csr(
                decoding_order[0].detach().cpu().tolist(),
                sym_res,
                sym_wts,
                length,
                divide_by_group_size=False,
                device=s_true.device,
            )
            decoding_order = flat_order.unsqueeze(0).repeat(b_dec, 1)

        seed = int(torch.randint(0, (1 << 63) - 1, (1,), device="cpu").item())
        call_feats: dict[str, torch.Tensor] = {
            "S": s_true,
            "mask": mask,
            "chain_mask": cm_eff,
        }
        h_v = h_e = e_idx = None
        if needs_encode:
            h_v, h_e, e_idx = self.encode(feature_dict)  # type: ignore[attr-defined]
        else:
            call_feats["X"] = feature_dict["X"]
            call_feats["R_idx"] = feature_dict["R_idx"]
            call_feats["chain_labels"] = feature_dict["chain_labels"]

        out = sample_mpnn(
            plan,
            call_feats,
            decoding_order=decoding_order,
            temperature=temp_res,
            seed=seed,
            sample_mode=SampleMode.LIGAND,
            bias_per_res=bias,
            group_offsets=g_off,
            group_nodes=g_nod,
            group_weights=g_wt,
            tie_groups=tie,
            shared_graph=shared_graph,
            h_V_enc=h_v,
            h_E_enc=h_e,
            E_idx=e_idx,
        )
        if out is None:
            return orig_sample(self, feature_dict)
        return {
            "S": out["S"],
            "sampling_probs": out["sampling_probs"],
            "log_probs": out["log_probs"],
            "decoding_order": out["decoding_order"],
        }

    wrapped.__afm_mpnn_orig__ = orig_sample  # type: ignore[attr-defined]
    return wrapped


def _pssm_flag_enabled(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, (bool, int, float)):
        return bool(val)
    if isinstance(val, torch.Tensor) and val.device.type == "cuda":
        return True
    try:
        return bool(val)
    except Exception:
        return True


def _protein_mpnn_sample_wrapper(orig_sample: Any, *, tied: bool) -> Any:
    op_name = "protein_mpnn_tied_sample" if tied else "protein_mpnn_sample"
    try:
        orig_sig: inspect.Signature | None = inspect.signature(orig_sample)
    except (TypeError, ValueError):
        orig_sig = None
    params_list = list(orig_sig.parameters.values()) if orig_sig is not None else []
    self_param = params_list[0].name if params_list else None
    known_params = _MPNN_TIED_PARAMS if tied else _MPNN_BASE_PARAMS

    def wrapped(self: nn.Module, *args: Any, **kwargs: Any) -> dict[str, Any]:
        def _fallback(reason: str) -> Any:
            record_decline("mpnn", op_name, reason)
            return orig_sample(self, *args, **kwargs)

        if orig_sig is None:
            return _fallback("signature_unavailable")
        try:
            bound = orig_sig.bind(self, *args, **kwargs)
        except TypeError:
            return _fallback("signature_bind_error")
        bound.apply_defaults()
        ba = bound.arguments

        for p in params_list:
            if p.kind == inspect.Parameter.VAR_POSITIONAL and ba.get(p.name):
                return _fallback("unsupported_var_positional")
            if p.kind == inspect.Parameter.VAR_KEYWORD and ba.get(p.name):
                return _fallback("unsupported_var_keyword")

        inelig_reason = _ineligible_module_reason(self)
        if inelig_reason is not None:
            return _fallback(inelig_reason)

        if "invert_probs" in ba and ba["invert_probs"] is not False and ba["invert_probs"] is not None:
            return _fallback("invert_probs_unsupported")
        if "bidir" in ba and ba["bidir"] is not False and ba["bidir"] is not None:
            return _fallback("bidir_unsupported")
        if "bidir_table_dir" in ba and ba["bidir_table_dir"] is not None:
            return _fallback("bidir_unsupported")

        for p_name, val in ba.items():
            if p_name == self_param or p_name in known_params or p_name in _MPNN_INERT_KUHLMAN_PARAMS:
                continue
            if val is not False and val is not None:
                return _fallback(f"unknown_param:{p_name}")

        for req in ("X", "randn", "S_true", "chain_mask", "chain_encoding_all", "residue_idx"):
            if req not in ba:
                return _fallback(f"missing_arg:{req}")

        X = ba["X"]
        randn = ba["randn"]
        S_true = ba["S_true"]
        chain_mask = ba["chain_mask"]
        chain_encoding_all = ba["chain_encoding_all"]
        residue_idx = ba["residue_idx"]
        mask = ba.get("mask")
        temperature = ba.get("temperature", 1.0)
        omit_AAs_np = ba.get("omit_AAs_np")
        bias_AAs_np = ba.get("bias_AAs_np")
        chain_M_pos = ba.get("chain_M_pos")
        omit_AA_mask = ba.get("omit_AA_mask")
        pssm_coef = ba.get("pssm_coef")
        pssm_bias = ba.get("pssm_bias")
        pssm_log_odds_flag = ba.get("pssm_log_odds_flag")
        pssm_bias_flag = ba.get("pssm_bias_flag")
        bias_by_res = ba.get("bias_by_res")
        tied_pos = ba.get("tied_pos") if tied else None
        tied_beta = ba.get("tied_beta") if tied else None

        has_pssm = _pssm_flag_enabled(pssm_bias_flag) or _pssm_flag_enabled(pssm_log_odds_flag)
        if has_pssm:
            return _fallback("pssm_unsupported")
        dev_type = getattr(getattr(X, "device", None), "type", None)
        if dev_type == "cuda":
            if _get_native_op("mpnn_sample_fwd") is None:
                return _fallback("native_op_unavailable")
        elif dev_type == "mps":
            if not _mpnn_mps_ready("mpnn_full_fwd"):
                return _fallback("native_op_unavailable")
        else:
            return _fallback("non_cuda_device")

        bsz, length = int(X.shape[0]), int(X.shape[1])
        m = mask.float() if mask is not None else torch.ones((bsz, length), dtype=torch.float32, device=X.device)
        cm = chain_mask.float() * m
        if chain_M_pos is not None:
            cm = cm * chain_M_pos.float()

        nonempty_tied_groups: list[Any] = []
        if tied:
            if tied_pos is not None:
                try:
                    nonempty_tied_groups = [grp for grp in tied_pos if len(grp) > 0]
                except TypeError:
                    return _fallback("tied_pos_invalid")
            if not nonempty_tied_groups:
                if bsz > 1:
                    return _fallback("tied_empty_pos_order")
            else:
                # Upstream tied_sample overwrites the entire group with the final member's
                # fixed S_true choice and leaves all_probs non-zero on fixed unmasked rows;
                # decline any tied group containing a fixed/masked position.
                cm_cpu = cm.detach().cpu()
                for grp in nonempty_tied_groups:
                    try:
                        members = list(grp)
                    except TypeError:
                        return _fallback("tied_pos_invalid")
                    for idx in members:
                        try:
                            i_idx = int(idx)
                        except (TypeError, ValueError):
                            return _fallback("tied_pos_invalid")
                        if i_idx < 0 or i_idx >= length:
                            return _fallback("tied_group_out_of_bounds")
                        if bool((cm_cpu[:, i_idx] == 0).any()):
                            return _fallback("tied_group_contains_fixed_position")

        shared_graph = (
            bsz > 1
            and bool(torch.equal(X, X[:1].expand_as(X)))
            and bool(torch.equal(m, m[:1].expand_as(m)))
            and bool(torch.equal(residue_idx, residue_idx[:1].expand_as(residue_idx)))
            and bool(torch.equal(chain_encoding_all, chain_encoding_all[:1].expand_as(chain_encoding_all)))
        )
        try:
            plan = prepare_mpnn(self, model_type="protein_mpnn", device=X.device)
        except Exception:
            return _fallback("prepare_error")

        decoding_order = torch.argsort((cm + 1e-4) * torch.abs(randn), dim=-1)
        omit_t = torch.zeros((bsz, length, 21), dtype=torch.uint8, device=X.device)
        if omit_AAs_np is not None:
            oa = torch.as_tensor(omit_AAs_np, dtype=torch.uint8, device=X.device).reshape(1, 1, 21)
            omit_t = omit_t | oa
        if omit_AA_mask is not None:
            omit_t = omit_t | (omit_AA_mask.to(device=X.device) != 0).to(torch.uint8)

        bias_t = torch.zeros((bsz, length, 21), dtype=torch.float32, device=X.device)
        if bias_AAs_np is not None:
            bias_t = bias_t + torch.as_tensor(bias_AAs_np, dtype=torch.float32, device=X.device).reshape(1, 1, 21)
        if bias_by_res is not None:
            bias_t = bias_t + bias_by_res.to(dtype=torch.float32, device=X.device)

        g_off = g_nod = g_wt = None
        is_tied = bool(tied and nonempty_tied_groups)
        if is_tied:
            g_off, g_nod, g_wt, flat_order = _build_tied_csr(
                decoding_order[0].detach().cpu().tolist(),
                nonempty_tied_groups,
                tied_beta,
                length,
                divide_by_group_size=True,
                device=X.device,
            )
            decoding_order = flat_order.unsqueeze(0).repeat(bsz, 1)
        elif tied:
            decoding_order = decoding_order[:1].repeat(bsz, 1)

        seed = int(torch.randint(0, (1 << 63) - 1, (1,), device="cpu").item())
        feats = {
            "X": X[:1] if shared_graph else X,
            "mask": m[:1] if shared_graph else m,
            "R_idx": residue_idx[:1] if shared_graph else residue_idx,
            "chain_labels": chain_encoding_all[:1] if shared_graph else chain_encoding_all,
            "chain_mask": cm,
            "S": S_true,
        }
        out = sample_mpnn(
            plan,
            feats,
            decoding_order=decoding_order,
            temperature=float(temperature),
            seed=seed,
            sample_mode=SampleMode.PROTEIN,
            bias_per_res=bias_t,
            omit_mask=omit_t,
            group_offsets=g_off,
            group_nodes=g_nod,
            group_weights=g_wt,
            tie_groups=is_tied,
            shared_graph=shared_graph,
        )
        if out is None:
            return orig_sample(self, *args, **kwargs)
        return {
            "S": out["S"],
            "probs": out["probs"],
            "decoding_order": out["decoding_order"],
        }

    try:
        functools.update_wrapper(wrapped, orig_sample)
    except Exception:
        pass
    wrapped.__afm_mpnn_orig__ = orig_sample  # type: ignore[attr-defined]
    return wrapped


def patch_module(cls: type, *, flavor: str = "ligand_mpnn") -> list[str]:
    """Reversibly patch one ``ProteinMPNN`` class (``ligand_mpnn`` or ``protein_mpnn``)."""
    patched: list[str] = []
    with _STATE_LOCK:
        if flavor == "ligand_mpnn":
            specs = (("sample", lambda orig: _ligand_mpnn_sample_wrapper(orig)),)
        elif flavor == "protein_mpnn":
            specs = (
                ("sample", lambda orig: _protein_mpnn_sample_wrapper(orig, tied=False)),
                ("tied_sample", lambda orig: _protein_mpnn_sample_wrapper(orig, tied=True)),
            )
        else:
            raise ValueError(f"Unknown MPNN flavor: {flavor!r}")
        for method_name, factory in specs:
            if not hasattr(cls, method_name):
                continue
            cur_owner = PATCH_MANAGER.get_owner(cls, method_name)
            if cur_owner is not None:
                continue
            PATCH_MANAGER.patch_attr_with(
                cls,
                method_name,
                factory,
                owner_plugin="mpnn",
                allow_same_owner=True,
            )
            patched.append(f"{cls.__module__}.{cls.__qualname__}.{method_name}")
    return patched


def unpatch_module(cls: type) -> None:
    """Restore any patched methods on *cls*."""
    with _STATE_LOCK:
        for method_name in ("sample", "tied_sample"):
            PATCH_MANAGER.unpatch_attr(cls, method_name, owner_plugin="mpnn")


class MpnnPlugin(UpstreamPlugin):
    """Zero-patch Layer-2 plugin for ``dauparas/LigandMPNN`` and ``dauparas/ProteinMPNN``."""

    name = "mpnn"
    trigger_modules = (
        "protein_mpnn_utils",
        "LigandMPNN.model_utils",
        "pxdbench.tools.protmpnn.protein_mpnn_utils",
        "rfantibody.proteinmpnn.model.protein_mpnn_utils",
        "protpardelle.integrations.protein_mpnn",
        "protein_mpnn.protein_mpnn_utils",
    )
    layer = 2

    def patch(self, *, strict: bool = False) -> PatchResult:
        import importlib
        import sys
        import types

        if not afm_env.native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig

        patched: list[str] = []
        saw_explicit_api = False

        # Never eagerly import bare "model_utils" (could resolve to an unrelated CWD module).
        # Inspect it ONLY if already loaded in sys.modules and defining ProteinMPNN.sample.
        loaded_mu = sys.modules.get("model_utils")
        if loaded_mu is not None:
            try:
                cls = (
                    object.__getattribute__(loaded_mu, "__dict__").get("ProteinMPNN")
                    if isinstance(loaded_mu, types.ModuleType)
                    else getattr(loaded_mu, "ProteinMPNN", None)
                )
            except Exception:
                cls = None
            if isinstance(cls, type) and hasattr(cls, "sample"):
                if afm_env.package_uses_explicit_api("model_utils") or afm_env.package_uses_explicit_api(
                    getattr(cls, "__module__", "")
                ):
                    saw_explicit_api = True
                else:
                    patched.extend(patch_module(cls, flavor="ligand_mpnn"))

        for mod_name, flavor in (
            ("LigandMPNN.model_utils", "ligand_mpnn"),
            ("protein_mpnn_utils", "protein_mpnn"),
            ("pxdbench.tools.protmpnn.protein_mpnn_utils", "protein_mpnn"),
            ("rfantibody.proteinmpnn.model.protein_mpnn_utils", "protein_mpnn"),
            ("protpardelle.integrations.protein_mpnn", "protein_mpnn"),
            ("protein_mpnn.protein_mpnn_utils", "protein_mpnn"),
        ):
            if afm_env.package_uses_explicit_api(mod_name):
                saw_explicit_api = True
                continue
            try:
                mod = importlib.import_module(mod_name)
            except (ImportError, ModuleNotFoundError):
                continue
            cls = getattr(mod, "ProteinMPNN", None)
            if isinstance(cls, type):
                if afm_env.package_uses_explicit_api(getattr(cls, "__module__", "")):
                    saw_explicit_api = True
                    continue
                patched.extend(patch_module(cls, flavor=flavor))

        has_owned = any(entry.get("owner_plugin") == self.name for entry in PATCH_MANAGER.snapshot())
        if not patched and not has_owned:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            reason = "mpnn_upstream_not_installed"
            if strict:
                raise RuntimeError(f"MPNN plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)
        if patched:
            self._patched_symbols = sorted(set(self._patched_symbols) | set(patched))
        self._active = True
        return PatchResult(
            self.name,
            active=True,
            reason="patched" if patched else "already_patched",
            patched_symbols=tuple(self._patched_symbols),
        )

    def unpatch(self) -> PatchResult:
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(MpnnPlugin())

__all__ = [
    "AFM_MPNN_API_VERSION",
    "MpnnFlags",
    "MpnnPlan",
    "MpnnPlugin",
    "PLUGIN",
    "SampleMode",
    "compute_slab_offsets",
    "mpnn_decode_sample_ref",
    "mpnn_encode_ref",
    "mpnn_sample_ref",
    "pack_mpnn_slab",
    "patch_module",
    "prepare_mpnn",
    "sample_mpnn",
    "unpatch_module",
]
