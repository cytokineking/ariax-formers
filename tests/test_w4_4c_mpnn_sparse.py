# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 4C tests: Full 3-Enc/3-Dec ProteinMPNN/LigandMPNN + Sparse kNN /
Edge-Attention / Edge-Reduce Metal engine.

CPU tests (`-k cpu`) NEVER initialize Metal/MPS or touch the GPU.
GPU tests (`@pytest.mark.gpu`) are gated by `_mps_op_available(...)` and skipped
under `-k cpu`.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _metal_core_dir() -> Path:
    return _repo_root() / "csrc" / "metal_core"


def _has_live_mps() -> bool:
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def _mps_op_available(name: str) -> bool:
    try:
        from ariax_formers.metal import _mps_dispatch as md

        ext = md._get_ext(require=False, auto_build=True)
        return ext is not None and hasattr(ext, name)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# ctypes mirror of csrc/metal_core/afm_metal_mpnn_sparse_v1.h
# ---------------------------------------------------------------------------
AFM_METAL_VERSION = 1

AFM_METAL_MPNN_C = 128
AFM_METAL_MPNN_FF = 512
AFM_METAL_MPNN_NUM_ENC = 3
AFM_METAL_MPNN_NUM_DEC = 3
AFM_METAL_MPNN_NUM_RBF = 16
AFM_METAL_MPNN_VOCAB = 21

AFM_METAL_MPNN_SAMPLE_LIGAND = 0
AFM_METAL_MPNN_SAMPLE_PROTEIN = 1
AFM_METAL_MPNN_SAMPLE_JAX_GUMBEL = 2

AFM_METAL_MPNN_FLAG_SHARED_GRAPH = 1 << 0
AFM_METAL_MPNN_FLAG_TIE_GROUPS = 1 << 1
AFM_METAL_MPNN_FLAG_SIMULTANEOUS_GROUPS = 1 << 2
AFM_METAL_MPNN_FLAG_EXTERNAL_NOISE = 1 << 3
AFM_METAL_MPNN_FLAG_LIGAND_MODE = 1 << 4
AFM_METAL_MPNN_FLAG_RETURN_LOG_PROBS = 1 << 5
AFM_METAL_MPNN_FLAG_RETURN_PROBS = 1 << 6
AFM_METAL_MPNN_FLAG_FAST_BF16 = 1 << 7
AFM_METAL_MPNN_FLAG_RETURN_LOGITS = 1 << 8

AFM_METAL_EDGE_OP_KNN = 0
AFM_METAL_EDGE_OP_ATTN_FWD = 1
AFM_METAL_EDGE_OP_ATTN_BWD = 2
AFM_METAL_EDGE_OP_REDUCE_FWD = 3
AFM_METAL_EDGE_OP_REDUCE_BWD = 4

AFM_METAL_EDGE_REDUCE_SUM = 0
AFM_METAL_EDGE_REDUCE_MEAN = 1
AFM_METAL_EDGE_REDUCE_MAX = 2

AFM_METAL_EDGE_KNN_EXCLUDE_SELF = 1 << 0
AFM_METAL_EDGE_KNN_COMPUTE_RBF = 1 << 1
AFM_METAL_EDGE_KNN_COMPUTE_UNIT = 1 << 2

AFM_METAL_EDGE_FLAG_BF16_IO = 1 << 0
AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS = 1 << 1
AFM_METAL_EDGE_FLAG_HAS_MASK = 1 << 2
AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT = 1 << 3
AFM_METAL_EDGE_FLAG_HAS_GATE = 1 << 4
AFM_METAL_EDGE_FLAG_GATE_SIGMOID = 1 << 5


class AfmMetalSpanV1(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class AfmMetalMpnnDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("num_enc", ctypes.c_uint32),
        ("num_dec", ctypes.c_uint32),
        ("num_rbf", ctypes.c_uint32),
        ("vocab", ctypes.c_uint32),
        ("sample_mode", ctypes.c_uint32),
        ("num_groups", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("rng_offset", ctypes.c_uint64),
        ("slab", AfmMetalSpanV1),
        ("X_backbone", AfmMetalSpanV1),
        ("mask", AfmMetalSpanV1),
        ("residue_idx", AfmMetalSpanV1),
        ("chain_labels", AfmMetalSpanV1),
        ("h_V_enc", AfmMetalSpanV1),
        ("h_E_enc", AfmMetalSpanV1),
        ("E_idx", AfmMetalSpanV1),
        ("chain_mask", AfmMetalSpanV1),
        ("S_in", AfmMetalSpanV1),
        ("decoding_order", AfmMetalSpanV1),
        ("bias", AfmMetalSpanV1),
        ("temperature", AfmMetalSpanV1),
        ("omit_aa_mask", AfmMetalSpanV1),
        ("group_offsets", AfmMetalSpanV1),
        ("group_nodes", AfmMetalSpanV1),
        ("group_weights", AfmMetalSpanV1),
        ("u_or_gumbel", AfmMetalSpanV1),
        ("S_out", AfmMetalSpanV1),
        ("logits_out", AfmMetalSpanV1),
        ("probs_out", AfmMetalSpanV1),
        ("log_probs_out", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalEdgeQueryV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("op_kind", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D_or_C", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class AfmMetalEdgeKnnDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("num_rbf", ctypes.c_uint32),
        ("rbf_min", ctypes.c_float),
        ("rbf_max", ctypes.c_float),
        ("rbf_sigma", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
        ("coords_q", AfmMetalSpanV1),
        ("coords_k", AfmMetalSpanV1),
        ("mask_q", AfmMetalSpanV1),
        ("mask_k", AfmMetalSpanV1),
        ("nbr_idx", AfmMetalSpanV1),
        ("nbr_dist", AfmMetalSpanV1),
        ("nbr_mask", AfmMetalSpanV1),
        ("rbf_out", AfmMetalSpanV1),
        ("unit_vec_out", AfmMetalSpanV1),
    ]


class AfmMetalEdgeAttnFwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
        ("q", AfmMetalSpanV1),
        ("k", AfmMetalSpanV1),
        ("v", AfmMetalSpanV1),
        ("nbr_idx", AfmMetalSpanV1),
        ("edge_bias", AfmMetalSpanV1),
        ("nbr_mask", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
    ]


class AfmMetalEdgeAttnBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
        ("d_out", AfmMetalSpanV1),
        ("q", AfmMetalSpanV1),
        ("k", AfmMetalSpanV1),
        ("v", AfmMetalSpanV1),
        ("nbr_idx", AfmMetalSpanV1),
        ("edge_bias", AfmMetalSpanV1),
        ("nbr_mask", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
        ("d_q", AfmMetalSpanV1),
        ("d_k", AfmMetalSpanV1),
        ("d_v", AfmMetalSpanV1),
        ("d_edge_bias", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalEdgeReduceFwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reduce_op", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("src_nodes", AfmMetalSpanV1),
        ("nbr_idx", AfmMetalSpanV1),
        ("edge_feat", AfmMetalSpanV1),
        ("gate", AfmMetalSpanV1),
        ("nbr_mask", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("argmax_idx", AfmMetalSpanV1),
    ]


class AfmMetalEdgeReduceBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reduce_op", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("d_out", AfmMetalSpanV1),
        ("src_nodes", AfmMetalSpanV1),
        ("nbr_idx", AfmMetalSpanV1),
        ("edge_feat", AfmMetalSpanV1),
        ("gate", AfmMetalSpanV1),
        ("nbr_mask", AfmMetalSpanV1),
        ("argmax_idx", AfmMetalSpanV1),
        ("d_src_nodes", AfmMetalSpanV1),
        ("d_edge_feat", AfmMetalSpanV1),
        ("d_gate", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


def _align256(n: int) -> int:
    return (int(n) + 255) & ~255


def _expected_mpnn_scratch(B: int, L: int, K: int, shared_graph: bool) -> int:
    G = 1 if shared_graph else B
    enc_s = 2 * _align256(G * L * 128 * 4)
    dec_s = (
        _align256(3 * G * L * K * 128 * 4)
        + _align256(3 * G * L * 128 * 4)
        + _align256(2 * B * L * 128 * 4)
        + 2 * _align256(B * L * 4)
    )
    return max(enc_s, dec_s)


def _expected_edge_attn_bwd_scratch(B: int, N_q: int, N_k: int, K: int, H: int) -> int:
    return (
        2 * _align256(B * (N_k + 1) * 4)
        + _align256(B * N_k * 4)
        + _align256(B * N_q * K * 4)
        + 2 * _align256(B * N_q * K * H * 4)
    )


def _expected_edge_reduce_bwd_scratch(B: int, N_q: int, N_k: int, K: int, C: int) -> int:
    return (
        2 * _align256(B * (N_k + 1) * 4)
        + _align256(B * N_k * 4)
        + _align256(B * N_q * K * 4)
        + _align256(B * N_q * 4)
        + _align256(B * N_q * C * 4)
    )


EXPECTED_EXPORTS = (
    "afm_metal_mpnn_sparse_last_error_v1",
    "afm_metal_mpnn_scratch_bytes_v1",
    "afm_metal_mpnn_encode_v1",
    "afm_metal_mpnn_decode_sample_v1",
    "afm_metal_mpnn_full_v1",
    "afm_metal_edge_scratch_bytes_v1",
    "afm_metal_edge_knn_build_v1",
    "afm_metal_edge_attn_fwd_v1",
    "afm_metal_edge_attn_bwd_v1",
    "afm_metal_edge_reduce_fwd_v1",
    "afm_metal_edge_reduce_bwd_v1",
)


def _compile_all_core_dylib(out_path: Path) -> None:
    mc = _metal_core_dir()
    srcs = [
        mc / "afm_metal_caps.mm",
        mc / "afm_metal_core.mm",
        mc / "engine" / "afm_metal_pairformer.mm",
        mc / "engine" / "afm_metal_esmc.mm",
        mc / "engine" / "afm_metal_msa.mm",
        mc / "engine" / "afm_metal_diffusion.mm",
        mc / "engine" / "afm_metal_mpnn_sparse.mm",
    ]
    cmd = [
        "clang++",
        "-std=c++20",
        "-ObjC++",
        "-fobjc-arc",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I" + str(mc),
        *[str(s) for s in srcs],
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-o",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"clang++ failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _make_mpnn_desc(
    *,
    B: int = 4,
    L: int = 32,
    K: int = 16,
    flags: int = AFM_METAL_MPNN_FLAG_SHARED_GRAPH,
    sample_mode: int = AFM_METAL_MPNN_SAMPLE_LIGAND,
    num_groups: int = 0,
) -> AfmMetalMpnnDescV1:
    d = AfmMetalMpnnDescV1()
    d.struct_bytes = ctypes.sizeof(AfmMetalMpnnDescV1)
    d.version = AFM_METAL_VERSION
    d.flags = flags
    d.B = B
    d.L = L
    d.K = K
    d.C = AFM_METAL_MPNN_C
    d.num_enc = AFM_METAL_MPNN_NUM_ENC
    d.num_dec = AFM_METAL_MPNN_NUM_DEC
    d.num_rbf = AFM_METAL_MPNN_NUM_RBF
    d.vocab = AFM_METAL_MPNN_VOCAB
    d.sample_mode = sample_mode
    d.num_groups = num_groups
    d.scale = 30.0
    d.eps = 1e-5
    return d


# ---------------------------------------------------------------------------
# CPU-only verification suite (ZERO Metal / MPS / GPU calls)
# ---------------------------------------------------------------------------
def test_cpu_abi_sizes_and_offsets() -> None:
    assert ctypes.sizeof(AfmMetalMpnnDescV1) == 632
    assert AfmMetalMpnnDescV1.seed.offset == 64
    assert AfmMetalMpnnDescV1.slab.offset == 80
    assert AfmMetalMpnnDescV1.h_V_enc.offset == 200
    assert AfmMetalMpnnDescV1.S_out.offset == 512
    assert AfmMetalMpnnDescV1.scratch.offset == 608

    assert ctypes.sizeof(AfmMetalEdgeQueryV1) == 40
    assert ctypes.sizeof(AfmMetalEdgeKnnDescV1) == 264
    assert AfmMetalEdgeKnnDescV1.coords_q.offset == 48
    assert AfmMetalEdgeKnnDescV1.unit_vec_out.offset == 240
    assert ctypes.sizeof(AfmMetalEdgeAttnFwdDescV1) == 232
    assert AfmMetalEdgeAttnFwdDescV1.q.offset == 40
    assert AfmMetalEdgeAttnFwdDescV1.lse.offset == 208
    assert ctypes.sizeof(AfmMetalEdgeAttnBwdDescV1) == 352
    assert AfmMetalEdgeAttnBwdDescV1.d_out.offset == 40
    assert AfmMetalEdgeAttnBwdDescV1.scratch.offset == 328
    assert ctypes.sizeof(AfmMetalEdgeReduceFwdDescV1) == 200
    assert AfmMetalEdgeReduceFwdDescV1.src_nodes.offset == 32
    assert AfmMetalEdgeReduceFwdDescV1.argmax_idx.offset == 176
    assert ctypes.sizeof(AfmMetalEdgeReduceBwdDescV1) == 296
    assert AfmMetalEdgeReduceBwdDescV1.d_out.offset == 32
    assert AfmMetalEdgeReduceBwdDescV1.scratch.offset == 272


def test_cpu_c99_header_strict_syntax() -> None:
    mc = _metal_core_dir()
    hdr = mc / "afm_metal_mpnn_sparse_v1.h"
    res = subprocess.run(
        [
            "clang",
            "-x",
            "c",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsyntax-only",
            "-I" + str(mc),
            str(hdr),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"C99 header check failed:\n{res.stderr}"


def test_cpu_compile_link_exports_and_scratch_sizing() -> None:
    if sys.platform != "darwin":
        pytest.skip("ObjC++ Metal link check requires macOS")
    with tempfile.TemporaryDirectory(prefix="afm_w4c_") as td:
        dylib = Path(td) / "libafm_w4c_check.dylib"
        _compile_all_core_dylib(dylib)

        nm = subprocess.run(["nm", "-gU", str(dylib)], capture_output=True, text=True)
        assert nm.returncode == 0, nm.stderr
        exported = set(nm.stdout.split())
        for sym in EXPECTED_EXPORTS:
            assert ("_" + sym) in exported, f"Missing exported symbol: {sym}"

        lib = ctypes.CDLL(str(dylib))
        lib.afm_metal_mpnn_sparse_last_error_v1.restype = ctypes.c_char_p
        lib.afm_metal_mpnn_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalMpnnDescV1)]
        lib.afm_metal_mpnn_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_edge_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalEdgeQueryV1)]
        lib.afm_metal_edge_scratch_bytes_v1.restype = ctypes.c_uint64

        d_shared = _make_mpnn_desc(B=8, L=64, K=32, flags=AFM_METAL_MPNN_FLAG_SHARED_GRAPH)
        got_shared = lib.afm_metal_mpnn_scratch_bytes_v1(ctypes.byref(d_shared))
        assert got_shared == _expected_mpnn_scratch(8, 64, 32, True)
        assert got_shared % 256 == 0

        d_unshared = _make_mpnn_desc(B=4, L=32, K=16, flags=AFM_METAL_MPNN_FLAG_FAST_BF16)
        got_unshared = lib.afm_metal_mpnn_scratch_bytes_v1(ctypes.byref(d_unshared))
        assert got_unshared == _expected_mpnn_scratch(4, 32, 16, False)
        assert got_unshared % 256 == 0

        d_bad = _make_mpnn_desc(B=4, L=16, K=32)  # K > L invalid
        assert lib.afm_metal_mpnn_scratch_bytes_v1(ctypes.byref(d_bad)) == 0
        assert len(lib.afm_metal_mpnn_sparse_last_error_v1()) > 0

        d_bad_tie = _make_mpnn_desc(
            B=2, L=16, K=8, flags=AFM_METAL_MPNN_FLAG_TIE_GROUPS, num_groups=0
        )
        assert lib.afm_metal_mpnn_scratch_bytes_v1(ctypes.byref(d_bad_tie)) == 0

        # Edge queries: FWD / KNN = 0; BWD > 0 and 256B aligned.
        for op in (
            AFM_METAL_EDGE_OP_KNN,
            AFM_METAL_EDGE_OP_ATTN_FWD,
            AFM_METAL_EDGE_OP_REDUCE_FWD,
        ):
            q = AfmMetalEdgeQueryV1(ctypes.sizeof(AfmMetalEdgeQueryV1), op, 2, 64, 64, 16, 4, 32, 0, 0)
            assert lib.afm_metal_edge_scratch_bytes_v1(ctypes.byref(q)) == 0

        q_ab = AfmMetalEdgeQueryV1(
            ctypes.sizeof(AfmMetalEdgeQueryV1), AFM_METAL_EDGE_OP_ATTN_BWD,
            2, 64, 48, 16, 8, 32, AFM_METAL_EDGE_FLAG_BF16_IO, 0,
        )
        got_ab = lib.afm_metal_edge_scratch_bytes_v1(ctypes.byref(q_ab))
        assert got_ab == _expected_edge_attn_bwd_scratch(2, 64, 48, 16, 8)
        assert got_ab % 256 == 0

        q_rb = AfmMetalEdgeQueryV1(
            ctypes.sizeof(AfmMetalEdgeQueryV1), AFM_METAL_EDGE_OP_REDUCE_BWD,
            3, 32, 40, 12, 1, 128, AFM_METAL_EDGE_FLAG_HAS_GATE, 0,
        )
        got_rb = lib.afm_metal_edge_scratch_bytes_v1(ctypes.byref(q_rb))
        assert got_rb == _expected_edge_reduce_bwd_scratch(3, 32, 40, 12, 128)
        assert got_rb % 256 == 0


def _strip_c_comments(src: str) -> str:
    src = re.sub(r"//.*", "", src)
    return re.sub(r"/\*.*?\*/", "", src, flags=re.S)


def test_cpu_msl_and_engine_hygiene_audit() -> None:
    mc = _metal_core_dir()
    mpnn_msl = (mc / "kernels" / "afm_mpnn_full.metal").read_text()
    edge_msl = (mc / "kernels" / "afm_sparse_edge.metal").read_text()
    eng_mm = (mc / "engine" / "afm_metal_mpnn_sparse.mm").read_text()
    mpnn_code = _strip_c_comments(mpnn_msl)
    edge_code = _strip_c_comments(edge_msl)

    # Zero fast:: math anywhere in code.
    for name, code in (("afm_mpnn_full.metal", mpnn_code), ("afm_sparse_edge.metal", edge_code)):
        assert "fast::" not in code, f"Forbidden fast:: call in {name}"
        assert "metal_tensor" not in code, f"Unexpected MSL 4 dependency in {name}"
        # Check threadgroup array sizes strictly <= 28 KiB (in fact <= 4 KiB).
        tg_bytes = 0
        for m in re.finditer(r"threadgroup\s+(float|uint|int|ushort|uchar|ulong)\s+\w+\s*\[(\d+)\]", code):
            ty, cnt = m.group(1), int(m.group(2))
            esz = {"uchar": 1, "ushort": 2, "float": 4, "uint": 4, "int": 4, "ulong": 8}[ty]
            assert esz * cnt <= 28 * 1024, f"Oversized TG array in {name}: {m.group(0)}"
            tg_bytes = max(tg_bytes, esz * cnt)
        assert tg_bytes <= 4096

    # Zero float atomics in sparse edge kernel (deterministic inverted-CSR backward).
    assert "atomic_float" not in edge_code
    assert "atomic_compare_exchange" not in edge_code
    # Bounds check present on nbr_idx.
    assert "afm_edge_valid_idx_mask" in edge_code
    assert "uint(idx_raw) >= N_k" in edge_code
    assert "uint(j_raw) >= p.L" in mpnn_code

    # Engine invariants: safe_math=true, concurrent barriers, no commit/wait/endEncoding.
    assert "/*safe_math=*/true" in eng_mm
    assert "maybe_concurrent_barrier(enc)" in eng_mm
    # Strip comments before checking forbidden command-buffer calls.
    eng_code = _strip_c_comments(eng_mm)
    assert "[enc endEncoding]" not in eng_code
    assert "waitUntilCompleted" not in eng_code
    assert " commit]" not in eng_code

    # Ensure parallel grid dispatches (never 1 TG per batch for encoder!).
    assert "ms_dispatch(enc, gl, 128)" in eng_mm
    assert "ms_dispatch(enc, glk, 128)" in eng_mm


def test_cpu_philox4x32_10_and_erff_reference() -> None:
    from ariax_formers.plugins import mpnn as mpnn_mod

    # Standard Salmon et al. (SC11) Philox4x32-10 test vectors:
    # ctr=(0,0,0,0), key=(0,0) -> (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)
    got0 = mpnn_mod._philox4x32_10(0, 0, 0, 0, 0, 0)
    assert got0 == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    got1 = mpnn_mod._philox4x32_10(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
    assert got1 == (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)

    # Verify the exact MSL erf/GELU approximation matches math.erf within ~1.6e-7.
    def _msl_erff(x: float) -> float:
        sign = -1.0 if x < 0.0 else 1.0
        ax = abs(x)
        if ax >= 4.0:
            return sign
        t = 1.0 / (1.0 + 0.3275911 * ax)
        p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
        return sign * (1.0 - p * math.exp(-(ax * ax)))

    xs = np.linspace(-6.0, 6.0, 2001)
    max_err = max(abs(_msl_erff(float(x)) - math.erf(float(x))) for x in xs)
    assert max_err < 2.0e-7, f"erff max error too large: {max_err}"

    # Verify slab offset layout matches plugins/mpnn.py (both FP32 and BF16).
    for is_bf16 in (False, True):
        off = mpnn_mod.compute_slab_offsets(is_bf16=is_bf16)
        assert off["pos_lut"] == 256
        assert off["slab_bytes"] % 256 == 0
        assert len(off["enc"]) == 3
        assert len(off["dec"]) == 3


# ---------------------------------------------------------------------------
# Live MPS parity tests (skipped under `-k cpu`)
# ---------------------------------------------------------------------------
@pytest.mark.gpu
def test_gpu_mpnn_full_parity_all_modes() -> None:
    if not _has_live_mps() or not (
        _mps_op_available("mpnn_encode_fwd")
        and _mps_op_available("mpnn_decode_sample_fwd")
        and _mps_op_available("mpnn_full_fwd")
    ):
        pytest.skip("Live MPS mpnn_* ops unavailable")
    import torch
    from ariax_formers.metal import _mps_dispatch as md
    from ariax_formers.plugins import mpnn as mpnn_mod

    torch.manual_seed(0)
    B, L, K = 2, 8, 4
    off = mpnn_mod.compute_slab_offsets(is_bf16=False)
    slab_cpu = torch.zeros((off["slab_bytes"],), dtype=torch.uint8)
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
    slab_cpu[: len(hdr)] = torch.frombuffer(bytearray(hdr), dtype=torch.uint8)
    slab_mps = slab_cpu.to("mps")
    X = torch.randn(B, L, 4, 3, dtype=torch.float32)
    mask = torch.ones(B, L, dtype=torch.float32)
    r_idx = torch.arange(L, dtype=torch.int32).unsqueeze(0).expand(B, L).contiguous()
    c_lbl = torch.zeros(B, L, dtype=torch.int32)
    cm = torch.ones(B, L, dtype=torch.float32)
    s_in = torch.zeros(B, L, dtype=torch.int32)
    order = torch.arange(L, dtype=torch.int32).unsqueeze(0).expand(B, L).contiguous()
    flags = int(md.MPNN_FLAG_RETURN_PROBS | md.MPNN_FLAG_RETURN_LOG_PROBS | md.MPNN_FLAG_RETURN_LOGITS)
    s_out, probs, lps, logits, hv, he, ei = md.mpnn_full(
        slab_mps, mask.to("mps"), cm.to("mps"), s_in.to("mps"),
        X_backbone=X.to("mps"), residue_idx=r_idx.to("mps"), chain_labels=c_lbl.to("mps"),
        decoding_order=order.to("mps"), K=K, seed=123, rng_offset=0,
        sample_mode=int(mpnn_mod.SampleMode.LIGAND), flags=flags,
    )
    assert s_out.shape == (B, L)
    assert probs.shape == (B, L, 21) and torch.isfinite(probs).all()
    assert lps.shape == (B, L, 21) and torch.isfinite(lps).all()
    assert logits.shape == (B, L, 21) and torch.isfinite(logits).all()
    assert hv.shape == (B, L, 128) and he.shape == (B, L, K, 128) and ei.shape == (B, L, K)
    # Split encode + decode parity with single-encoder full_fwd
    hv2, he2, ei2 = md.mpnn_encode(
        slab_mps, mask.to("mps"),
        X_backbone=X.to("mps"), residue_idx=r_idx.to("mps"), chain_labels=c_lbl.to("mps"),
        B=B, L=L, K=K, flags=0,
    )
    s2, p2, lp2, lg2 = md.mpnn_decode_sample(
        slab_mps, hv2, he2, ei2, mask.to("mps"), cm.to("mps"), s_in.to("mps"),
        decoding_order=order.to("mps"), seed=123, rng_offset=0,
        sample_mode=int(mpnn_mod.SampleMode.LIGAND), flags=flags,
    )
    assert torch.equal(s_out, s2)
    assert torch.allclose(probs, p2, atol=1e-6)
    assert torch.allclose(lps, lp2, atol=1e-6)
    assert torch.allclose(logits, lg2, atol=1e-6)
    ref = mpnn_mod.mpnn_sample_ref(
        slab_cpu, X, mask, r_idx, c_lbl, cm, s_in,
        k_neighbors=K, decoding_order=order, seed=123, rng_offset=0,
        sample_mode=mpnn_mod.SampleMode.LIGAND, is_bf16=False,
    )
    assert torch.equal(s_out.cpu().long(), ref["S"].long())
    assert torch.allclose(probs.cpu(), ref["probs"], atol=1e-5)


@pytest.mark.gpu
def test_gpu_sparse_edge_knn_parity() -> None:
    if not _has_live_mps() or not _mps_op_available("edge_knn_build"):
        pytest.skip("Live MPS ariax_formers_mps.edge_knn_build unavailable")
    import torch
    from ariax_formers.metal import _mps_dispatch as md
    from ariax_formers.torch import sparse_edge_ops

    torch.manual_seed(1)
    coords_q = torch.randn(2, 16, 3, dtype=torch.float32)
    coords_q[0, 3, 0] = float("nan")
    flags = md.EDGE_KNN_FLAG_EXCLUDE_SELF | md.EDGE_KNN_FLAG_COMPUTE_RBF | md.EDGE_KNN_FLAG_COMPUTE_UNIT
    got = md.edge_knn_build(
        coords_q.to("mps"), coords_q.to("mps"), K=6, num_rbf=16, flags=flags
    )
    ref = sparse_edge_ops.edge_knn_build(
        coords_q, k=6, exclude_self=True, num_rbf=16, compute_unit_vec=True
    )
    assert got[0].shape == (2, 16, 6) and got[0].dtype == torch.int32
    assert torch.equal((got[2].cpu() > 0), ref[2])
    valid = ref[2]
    assert torch.allclose(got[1].cpu()[valid], ref[1][valid], atol=1e-5)
    assert torch.allclose(got[3].cpu()[valid], ref[3][valid], atol=1e-5)
    assert torch.allclose(got[4].cpu()[valid], ref[4][valid], atol=1e-5)


@pytest.mark.gpu
def test_gpu_sparse_edge_attn_and_reduce_fb_parity() -> None:
    if not _has_live_mps() or not (
        _mps_op_available("edge_attn_fwd")
        and _mps_op_available("edge_attn_bwd")
        and _mps_op_available("edge_reduce_fwd")
        and _mps_op_available("edge_reduce_bwd")
    ):
        pytest.skip("Live MPS sparse edge ops unavailable")
    import torch
    from ariax_formers.torch import sparse_edge_ops

    torch.manual_seed(2)
    q = torch.randn(2, 8, 4, 16, dtype=torch.float32)
    k = torch.randn(2, 10, 4, 16, dtype=torch.float32)
    v = torch.randn(2, 10, 4, 16, dtype=torch.float32)
    eb = torch.randn(2, 8, 6, 4, dtype=torch.float32)
    nbr_idx = torch.randint(-1, 13, (2, 8, 6), dtype=torch.int32)
    d_out = torch.randn(2, 8, 4, 16, dtype=torch.float32)

    mq, mk, mv, meb = (t.to("mps").requires_grad_(True) for t in (q, k, v, eb))
    mout = sparse_edge_ops.edge_attention(mq, mk, mv, nbr_idx.to("mps"), edge_bias=meb)
    mout.backward(d_out.to("mps"))

    rq, rk, rv, reb = (t.clone().requires_grad_(True) for t in (q, k, v, eb))
    rout = sparse_edge_ops.edge_attention(rq, rk, rv, nbr_idx, edge_bias=reb)
    rout.backward(d_out)
    assert torch.isfinite(mout).all()
    assert torch.allclose(mout.cpu(), rout, atol=1e-5, rtol=1e-4)
    for g, r in ((mq.grad, rq.grad), (mk.grad, rk.grad), (mv.grad, rv.grad), (meb.grad, reb.grad)):
        assert torch.allclose(g.cpu(), r, atol=1e-4, rtol=1e-4)

    for reduce_op in ("sum", "mean", "max"):
        src = torch.randn(2, 10, 32, dtype=torch.float32)
        ef = torch.randn(2, 8, 6, 32, dtype=torch.float32)
        gt = torch.randn(2, 8, 6, 32, dtype=torch.float32)
        do = torch.randn(2, 8, 32, dtype=torch.float32)
        ms, me, mg = (t.to("mps").requires_grad_(True) for t in (src, ef, gt))
        mo = sparse_edge_ops.edge_message_reduce(
            ms, nbr_idx.to("mps"), edge_feat=me, gate=mg, gate_sigmoid=True, reduce_op=reduce_op
        )
        mo.backward(do.to("mps"))
        rs, re_, rg = (t.clone().requires_grad_(True) for t in (src, ef, gt))
        ro = sparse_edge_ops.edge_message_reduce(
            rs, nbr_idx, edge_feat=re_, gate=rg, gate_sigmoid=True, reduce_op=reduce_op
        )
        ro.backward(do)
        assert torch.allclose(mo.cpu(), ro, atol=1e-5, rtol=1e-4)
        for g, r in ((ms.grad, rs.grad), (me.grad, re_.grad), (mg.grad, rg.grad)):
            assert torch.allclose(g.cpu(), r, atol=1e-4, rtol=1e-4)
