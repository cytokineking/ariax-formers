# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave 12 Track C CPU/ABI/compile & numerical-parity verification for MPNN."""

from __future__ import annotations

import ctypes
import importlib.util
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core.paths import csrc_root
from ariax_formers.plugins import mpnn as afm_mpnn
from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

AFM_MPNN_OK = 0
AFM_MPNN_ERR_INVALID_ARG = 1
AFM_MPNN_ERR_UNSUPPORTED_ARCH = 2
AFM_MPNN_API_VERSION = 1

_LIGAND_MPNN_MODEL_UTILS_ENV = os.environ.get("AFM_LIGAND_MPNN_MODEL_UTILS", "").strip()
_LIGAND_MPNN_MODEL_UTILS = Path(_LIGAND_MPNN_MODEL_UTILS_ENV) if _LIGAND_MPNN_MODEL_UTILS_ENV else None


def _compilers() -> list[str]:
    out: list[str] = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16", shutil.which("g++")):
        if cand and cand not in out and Path(cand).exists():
            out.append(cand)
    assert out, "Need a C++20 compiler (clang++ or g++-16)"
    return out


def _c_compiler() -> str:
    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    assert cc, "Need a C compiler"
    return cc


def _write_cuda_stubs(stub_inc: Path) -> None:
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
#include <stdint.h>
#include <math.h>
typedef int cudaError_t;
typedef void* cudaStream_t;
enum { cudaSuccess = 0 };
struct dim3 {
  unsigned int x, y, z;
  dim3(unsigned int vx = 1u, unsigned int vy = 1u, unsigned int vz = 1u) : x(vx), y(vy), z(vz) {}
};
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
#define __launch_bounds__(a, b)
struct _mpnn_idx3 { unsigned int x = 0, y = 0, z = 0; };
static constexpr _mpnn_idx3 blockIdx{};
static constexpr _mpnn_idx3 threadIdx{};
static constexpr _mpnn_idx3 blockDim{256, 1, 1};
inline void __syncthreads() {}
inline void __syncwarp() {}
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )


class AfmMpnnConfig(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("num_enc", ctypes.c_uint32),
        ("num_dec", ctypes.c_uint32),
        ("num_rbf", ctypes.c_uint32),
        ("vocab", ctypes.c_uint32),
        ("sample_mode", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("flags", ctypes.c_uint64),
    ]


class AfmMpnnEncLayerOffsets(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "w1_self_w",
            "w1_edge_w",
            "w1_nbr_w",
            "b1",
            "w2_w",
            "b2",
            "w3_w",
            "b3",
            "norm1_w",
            "norm1_b",
            "dense_in_w",
            "dense_in_b",
            "dense_out_w",
            "dense_out_b",
            "norm2_w",
            "norm2_b",
            "w11_self_w",
            "w11_edge_w",
            "w11_nbr_w",
            "b11",
            "w12_w",
            "b12",
            "w13_w",
            "b13",
            "norm3_w",
            "norm3_b",
        )
    ]


class AfmMpnnDecLayerOffsets(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "w1_vi_w",
            "w1_e_w",
            "w1_vj_w",
            "b1",
            "l_s",
            "w2_w",
            "b2",
            "w3_w",
            "b3",
            "norm1_w",
            "norm1_b",
            "dense_in_w",
            "dense_in_b",
            "dense_out_w",
            "dense_out_b",
            "norm2_w",
            "norm2_b",
        )
    ]


class AfmMpnnSlabOffsets(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("is_bf16", ctypes.c_uint32),
        ("slab_bytes", ctypes.c_uint64),
        ("pos_lut", ctypes.c_uint64),
        ("edge_embed_w", ctypes.c_uint64),
        ("norm_edges_w", ctypes.c_uint64),
        ("norm_edges_b", ctypes.c_uint64),
        ("w_e_w", ctypes.c_uint64),
        ("w_e_b", ctypes.c_uint64),
        ("w_s", ctypes.c_uint64),
        ("enc", AfmMpnnEncLayerOffsets * 3),
        ("dec", AfmMpnnDecLayerOffsets * 3),
        ("w_out_w", ctypes.c_uint64),
        ("w_out_b", ctypes.c_uint64),
    ]


def _make_cfg(**overrides: Any) -> AfmMpnnConfig:
    cfg = AfmMpnnConfig()
    cfg.struct_bytes = ctypes.sizeof(AfmMpnnConfig)
    cfg.version = AFM_MPNN_API_VERSION
    cfg.arch_id = 120
    cfg.B = 2
    cfg.L = 32
    cfg.K = 16
    cfg.C = 128
    cfg.num_enc = 3
    cfg.num_dec = 3
    cfg.num_rbf = 16
    cfg.vocab = 21
    cfg.sample_mode = int(afm_mpnn.SampleMode.LIGAND)
    cfg.scale = 30.0
    cfg.eps = 1e-5
    cfg.flags = int(afm_mpnn.MpnnFlags.SHARED_GRAPH)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _build_host_so(tmp_path: Path, cxx: str) -> ctypes.CDLL:
    root = csrc_root()
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    so_path = tmp_path / "libafm_mpnn_host.so"
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-shared",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DTC2_HAS_CUDA=1",
            "-DTC2_ARCH_ID=120",
            f"-I{stub_inc}",
            "-x",
            "c++",
            str(root / "core" / "kernels" / "common" / "mpnn_sample_tu.cu"),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    return ctypes.CDLL(str(so_path))


def _load_upstream_ligand_mpnn_module() -> Any:
    if _LIGAND_MPNN_MODEL_UTILS is None or not _LIGAND_MPNN_MODEL_UTILS.exists():
        pytest.skip("Set AFM_LIGAND_MPNN_MODEL_UTILS to run upstream LigandMPNN reference test")
    spec = importlib.util.spec_from_file_location("w12_upstream_mpnn_model_utils", _LIGAND_MPNN_MODEL_UTILS)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_backbone_features(
    bsz: int,
    length: int,
    *,
    seed: int = 0,
    mask_holes: tuple[int, ...] = (),
    chain_split: int | None = None,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ca = torch.zeros((bsz, length, 3), dtype=torch.float32)
    for i in range(length):
        angle = 0.7 * i
        ca[:, i, 0] = 2.3 * math.cos(angle)
        ca[:, i, 1] = 2.3 * math.sin(angle)
        ca[:, i, 2] = 1.5 * i
    ca = ca + 0.15 * torch.randn((bsz, length, 3), generator=g)
    n_at = ca + torch.tensor([-1.2, -0.6, -0.4]) + 0.05 * torch.randn((bsz, length, 3), generator=g)
    c_at = ca + torch.tensor([1.1, 0.5, 0.6]) + 0.05 * torch.randn((bsz, length, 3), generator=g)
    o_at = c_at + torch.tensor([0.3, -1.1, 0.2]) + 0.05 * torch.randn((bsz, length, 3), generator=g)
    x = torch.stack([n_at, ca, c_at, o_at], dim=2)
    mask = torch.ones((bsz, length), dtype=torch.float32)
    for idx in mask_holes:
        if 0 <= idx < length:
            mask[:, idx] = 0.0
    r_idx = torch.arange(length, dtype=torch.int64).unsqueeze(0).repeat(bsz, 1)
    c_lbl = torch.zeros((bsz, length), dtype=torch.int64)
    if chain_split is not None and 0 < chain_split < length:
        c_lbl[:, chain_split:] = 1
        r_idx[:, chain_split:] = torch.arange(length - chain_split, dtype=torch.int64)
    s_true = torch.randint(0, 20, (bsz, length), generator=g, dtype=torch.int64)
    return {"X": x, "mask": mask, "R_idx": r_idx, "chain_labels": c_lbl, "S": s_true}


# ============================================================================
# 1. C11 / C++20 ABI compile, 5-arch stub compile, & exact layout parity
# ============================================================================

def test_w12_mpnn_abi_compile_5arch_and_static_hygiene(tmp_path: Path) -> None:
    root = csrc_root()
    hdr = root / "core" / "abi" / "afm_mpnn_api.h"
    tu = root / "core" / "kernels" / "common" / "mpnn_sample_tu.cu"
    assert ctypes.sizeof(AfmMpnnConfig) == 64

    cc = _c_compiler()
    c_chk = tmp_path / "chk.c"
    c_chk.write_text(
        """#include "afm_mpnn_api.h"
int check_c(void) {
  AfmMpnnConfig cfg;
  cfg.struct_bytes = (uint32_t)sizeof(AfmMpnnConfig);
  cfg.version = AFM_MPNN_API_VERSION;
  return (int)(cfg.struct_bytes == 64u && AFM_MPNN_API_VERSION == 1u);
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-std=c11", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", f"-I{root / 'core' / 'abi'}", str(c_chk)],
        check=True,
    )

    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    for idx, cxx in enumerate(_compilers()):
        subprocess.run(
            [cxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", f"-I{root / 'core' / 'abi'}", "-x", "c++", str(hdr)],
            check=True,
        )
        for arch in (80, 86, 89, 90, 120):
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={arch}",
                    f"-I{stub_inc}", "-x", "c++", "-c", str(tu),
                    "-o", str(tmp_path / f"mpnn_{idx}_{arch}.o"),
                ],
                check=True,
            )

    src = tu.read_text(encoding="utf-8")
    for forbidden in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize(", "cudaStreamSynchronize(", "<torch/", "jax/"):
        assert forbidden not in src, f"Forbidden token in pure CUDA core: {forbidden}"
    assert "static_cast<unsigned long long>(v)" in src, "LP64 __shfl_xor_sync overload cast missing"
    assert re.search(r"__shared__\s+[^;]+=", src) is None, "Initialized __shared__ variable forbidden"
    for sym in (
        "afm_mpnn_api_version",
        "afm_mpnn_validate_config",
        "afm_mpnn_slab_offsets",
        "afm_mpnn_query_sizes",
        "afm_mpnn_encode_fwd",
        "afm_mpnn_decode_sample_fwd",
        "afm_mpnn_sample_fwd",
    ):
        assert f"AFM_MPNN_EXPORT" in src and sym in src


def test_w12_mpnn_c_abi_layout_validation_and_philox(tmp_path: Path) -> None:
    cxx = _compilers()[0]
    lib = _build_host_so(tmp_path, cxx)
    lib.afm_mpnn_api_version.restype = ctypes.c_uint32
    lib.afm_mpnn_validate_config.argtypes = [ctypes.POINTER(AfmMpnnConfig)]
    lib.afm_mpnn_validate_config.restype = ctypes.c_int32
    lib.afm_mpnn_slab_offsets.argtypes = [ctypes.POINTER(AfmMpnnConfig), ctypes.POINTER(AfmMpnnSlabOffsets)]
    lib.afm_mpnn_slab_offsets.restype = ctypes.c_int32
    lib.afm_mpnn_query_sizes.argtypes = [
        ctypes.POINTER(AfmMpnnConfig),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.afm_mpnn_query_sizes.restype = ctypes.c_int32

    assert lib.afm_mpnn_api_version() == 1

    # Byte-for-byte slab offset parity between C++ ABI and Python packer (FP32 and BF16).
    for is_bf16 in (False, True):
        flags = int(afm_mpnn.MpnnFlags.SHARED_GRAPH | (afm_mpnn.MpnnFlags.FAST_BF16 if is_bf16 else 0))
        cfg = _make_cfg(flags=flags)
        c_off = AfmMpnnSlabOffsets()
        assert lib.afm_mpnn_slab_offsets(ctypes.byref(cfg), ctypes.byref(c_off)) == AFM_MPNN_OK
        py_off = afm_mpnn.compute_slab_offsets(is_bf16=is_bf16)

        assert c_off.is_bf16 == (1 if is_bf16 else 0)
        assert c_off.slab_bytes == py_off["slab_bytes"]
        for k in ("pos_lut", "edge_embed_w", "norm_edges_w", "norm_edges_b", "w_e_w", "w_e_b", "w_s", "w_out_w", "w_out_b"):
            assert getattr(c_off, k) == py_off[k], f"Mismatch on {k} (is_bf16={is_bf16})"
            assert getattr(c_off, k) % 256 == 0
        for l in range(3):
            for name, _ in AfmMpnnEncLayerOffsets._fields_:
                assert getattr(c_off.enc[l], name) == py_off["enc"][l][name], f"enc[{l}].{name}"
                assert getattr(c_off.enc[l], name) % 256 == 0
            for name, _ in AfmMpnnDecLayerOffsets._fields_:
                assert getattr(c_off.dec[l], name) == py_off["dec"][l][name], f"dec[{l}].{name}"
                assert getattr(c_off.dec[l], name) % 256 == 0

        slab_b = ctypes.c_uint64(0)
        ws_b = ctypes.c_uint64(0)
        assert lib.afm_mpnn_query_sizes(ctypes.byref(cfg), ctypes.byref(slab_b), ctypes.byref(ws_b)) == AFM_MPNN_OK
        assert slab_b.value == c_off.slab_bytes
        assert ws_b.value > 0 and ws_b.value % 256 == 0

    # Config rejection checks.
    bad_cases = [
        ({"B": 0}, AFM_MPNN_ERR_INVALID_ARG),
        ({"B": 65}, AFM_MPNN_ERR_INVALID_ARG),
        ({"L": 0}, AFM_MPNN_ERR_INVALID_ARG),
        ({"L": 2049}, AFM_MPNN_ERR_INVALID_ARG),
        ({"K": 0}, AFM_MPNN_ERR_INVALID_ARG),
        ({"K": 65}, AFM_MPNN_ERR_INVALID_ARG),
        ({"L": 10, "K": 11}, AFM_MPNN_ERR_INVALID_ARG),
        ({"C": 64}, AFM_MPNN_ERR_INVALID_ARG),
        ({"num_enc": 2}, AFM_MPNN_ERR_INVALID_ARG),
        ({"num_dec": 4}, AFM_MPNN_ERR_INVALID_ARG),
        ({"arch_id": 75}, AFM_MPNN_ERR_UNSUPPORTED_ARCH),
        ({"sample_mode": 3}, AFM_MPNN_ERR_INVALID_ARG),
        ({"scale": 0.0}, AFM_MPNN_ERR_INVALID_ARG),
        ({"eps": float("nan")}, AFM_MPNN_ERR_INVALID_ARG),
        ({"flags": 1 << 20}, AFM_MPNN_ERR_INVALID_ARG),
    ]
    for overrides, expected_rc in bad_cases:
        cfg = _make_cfg(**overrides)
        assert lib.afm_mpnn_validate_config(ctypes.byref(cfg)) == expected_rc

    # Reject NULL pointers & bad slab header cleanly.
    cfg = _make_cfg()
    lib.afm_mpnn_encode_fwd.restype = ctypes.c_int32
    assert lib.afm_mpnn_encode_fwd(None, ctypes.byref(cfg), None, None, None, None, None, None, None, None, None) == AFM_MPNN_ERR_INVALID_ARG
    bad_slab = (ctypes.c_uint8 * 256)()
    assert lib.afm_mpnn_encode_fwd(None, ctypes.byref(cfg), ctypes.byref(bad_slab), None, None, None, None, None, None, None, None) == AFM_MPNN_ERR_INVALID_ARG

    # Bit-exact Philox4x32-10 parity between CUDA source function and Python reference.
    tu_src = (csrc_root() / "core" / "kernels" / "common" / "mpnn_sample_tu.cu").read_text(encoding="utf-8")
    m_fn = re.search(r"(__device__ __forceinline__ void mpnn_philox4x32_10\(.*?^\})", tu_src, re.S | re.M)
    assert m_fn is not None
    philox_cpp = tmp_path / "philox_chk.cpp"
    philox_cpp.write_text(
        f"""#include <cstdint>
#define __device__
#define __forceinline__ inline
static inline uint32_t mpnn_umulhi(uint32_t a, uint32_t b) {{
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}}
{m_fn.group(1)}
extern "C" void run_philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                           uint32_t k0, uint32_t k1, uint32_t* out) {{
  mpnn_philox4x32_10(c0, c1, c2, c3, k0, k1, out, out+1, out+2, out+3);
}}
""",
        encoding="utf-8",
    )
    philox_so = tmp_path / "libphilox.so"
    subprocess.run([cxx, "-std=c++20", "-O2", "-fPIC", "-shared", str(philox_cpp), "-o", str(philox_so)], check=True)
    plib = ctypes.CDLL(str(philox_so))
    plib.run_philox.argtypes = [ctypes.c_uint32] * 6 + [ctypes.POINTER(ctypes.c_uint32)]
    out4 = (ctypes.c_uint32 * 4)()
    for c0, c1, c2, c3, k0, k1 in [(0, 0, 0, 0, 0, 0), (3, 17, 9, 1, 0xDEADBEEF, 0xCAFEBABE)]:
        plib.run_philox(c0, c1, c2, c3, k0, k1, out4)
        assert tuple(int(out4[i]) for i in range(4)) == afm_mpnn._philox4x32_10(c0, c1, c2, c3, k0, k1)


# ============================================================================
# 2. Exact mathematical parity vs verbatim upstream dauparas/LigandMPNN
# ============================================================================

def _sample_with_fixed_exp_race(probs_ref: torch.Tensor, noise_u: torch.Tensor) -> torch.Tensor:
    """Deterministic Exp(1) race matching our reference/CUDA sampler."""
    u = noise_u.clamp(1e-7, 1.0 - 1e-7)
    q = -torch.log(u)
    n_aa = probs_ref.shape[-1]
    scores = torch.where(probs_ref > 0, probs_ref / q[..., :n_aa], torch.full_like(probs_ref, -1.0))
    return scores.argmax(dim=-1)


@pytest.mark.parametrize("k_neighbors,length", [(12, 24), (17, 17), (1, 1)])
def test_w12_mpnn_exact_parity_vs_upstream_ligand_mpnn_untied(k_neighbors: int, length: int) -> None:
    mu = _load_upstream_ligand_mpnn_module()
    torch.manual_seed(1234 + length)
    model = mu.ProteinMPNN(
        k_neighbors=k_neighbors,
        dropout=0.0,
        model_type="protein_mpnn",
    ).eval()

    holes = (3, 11) if length > 12 else ()
    split = length // 2 if length > 4 else None
    feat = _make_backbone_features(1, length, seed=7 + length, mask_holes=holes, chain_split=split)
    cm = torch.ones((1, length), dtype=torch.float32)
    if length > 6:
        cm[:, [0, 5]] = 0.0
    feat["chain_mask"] = cm
    b_dec = 2 if length > 1 else 1
    feat["batch_size"] = b_dec
    feat["temperature"] = 0.3
    temp_res = torch.linspace(0.2, 0.8, length).unsqueeze(0)
    feat["temperature_per_residue"] = temp_res
    bias = 0.25 * torch.randn((1, length, 21))
    bias[:, :, 4] = -1e8  # omit C
    feat["bias"] = bias
    feat["randn"] = torch.randn((b_dec, length))
    feat["symmetry_residues"] = [[]]
    feat["symmetry_weights"] = [[]]

    # Run exact upstream encode + decoder with injected noise (Monkeypatch torch.multinomial cleanly).
    orig_multinomial = torch.multinomial
    # Note: upstream LigandMPNN model_utils.py:316 passes 1D mask_t ([B]) into
    # DecLayer (mask_t.unsqueeze(-1) -> [B, 1]), which broadcasts with [B, 1, 128]
    # to [B, B, 128] so scatter_ accidentally applies sample 0's mask to all samples
    # when batch_size > 1 and mask contains holes! Compare per-sample (batch_size=1)
    # when holes are present, and also verify batched (batch_size=2) with no holes.
    b_run = 1 if holes else b_dec
    feat_up = dict(feat)
    feat_up["batch_size"] = b_run
    feat_up["randn"] = feat["randn"][:b_run]
    noise_u = torch.rand((b_run, length, 21), generator=torch.Generator().manual_seed(99)).clamp(1e-5, 1.0 - 1e-5)
    cm_eff = (feat["mask"] * feat["chain_mask"]).repeat(b_run, 1)
    d_order = torch.argsort((cm_eff + 1e-4) * torch.abs(feat_up["randn"]), dim=-1)
    step_counter = {"t": 0}

    def _det_multinomial(probs: torch.Tensor, num_samples: int) -> torch.Tensor:
        assert num_samples == 1
        t_pos = step_counter["t"]
        step_counter["t"] += 1
        t_nodes = d_order[:, t_pos]
        u_row = torch.stack([noise_u[b, int(t_nodes[b]), :20] for b in range(b_run)], dim=0)
        return _sample_with_fixed_exp_race(probs, u_row).unsqueeze(-1)

    torch.multinomial = _det_multinomial  # type: ignore[assignment]
    try:
        with torch.no_grad():
            h_v_up, h_e_up, e_idx_up = model.encode(feat_up)
            up_out = model.sample(feat_up)
    finally:
        torch.multinomial = orig_multinomial  # type: ignore[assignment]

    slab, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=False, use_cache=False)
    h_v_ref, h_e_ref, e_idx_ref = afm_mpnn.mpnn_encode_ref(
        slab, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], k_neighbors=k_neighbors
    )
    assert (h_v_ref - h_v_up).abs().max().item() < 1e-5
    # Exact E_idx/h_E parity on valid unmasked neighbors (multiple masked residues
    # tie at D_max, where torch.topk is unstable while our kernel breaks ties by ascending j).
    m0 = feat["mask"][0]
    for i in range(length):
        if float(m0[i]) == 0.0:
            continue
        r_list = e_idx_ref[0, i].tolist()
        u_list = e_idx_up[0, i].tolist()
        assert set(r_list) == set(u_list), f"Neighbor set mismatch at row {i}"
        u_pos = {j: pos for pos, j in enumerate(u_list)}
        for pos_r, j in enumerate(r_list):
            if float(m0[j]) > 0.0:
                assert pos_r == u_pos[j] or (
                    k_neighbors == length
                ), f"Unmasked neighbor order mismatch at row {i}, j={j}"
                assert (h_e_ref[0, i, pos_r] - h_e_up[0, i, u_pos[j]]).abs().max().item() < 1e-5

    ref_out = afm_mpnn.mpnn_sample_ref(
        slab,
        feat["X"],
        feat["mask"],
        feat["R_idx"],
        feat["chain_labels"],
        cm_eff,
        feat["S"].repeat(b_run, 1),
        k_neighbors=k_neighbors,
        decoding_order=d_order,
        bias_per_res=bias.repeat(b_run, 1, 1),
        temperature_per_res=temp_res.repeat(b_run, 1),
        external_u_or_gumbel=noise_u,
        sample_mode=afm_mpnn.SampleMode.LIGAND,
        shared_graph=True,
    )
    assert torch.equal(ref_out["S"], up_out["S"]), "Sampled tokens mismatch!"
    assert (ref_out["log_probs"] - up_out["log_probs"]).abs().max().item() < 1e-5
    assert (ref_out["probs"][:, :, :20] - up_out["sampling_probs"]).abs().max().item() < 1e-5


def test_w12_mpnn_exact_parity_tied_homo_oligomer_and_carryover() -> None:
    mu = _load_upstream_ligand_mpnn_module()
    torch.manual_seed(42)
    model = mu.ProteinMPNN(k_neighbors=12, dropout=0.0, model_type="soluble_mpnn").eval()
    length = 20
    feat = _make_backbone_features(1, length, seed=31, chain_split=10)
    # Mix fixed + designed inside the SAME tied group [0, 1] to verify exact S_t carryover!
    # Also tie adjacent residues [4, 5] (guaranteed within k=12 neighbors) to test L_s[21]==0 sentinel!
    cm = torch.ones((1, length), dtype=torch.float32)
    cm[:, 0] = 0.0
    feat["chain_mask"] = cm
    b_dec = 2
    feat["batch_size"] = b_dec
    feat["temperature"] = 0.5
    feat["temperature_per_residue"] = torch.linspace(0.25, 0.9, length).unsqueeze(0)
    feat["bias"] = 0.2 * torch.randn((1, length, 21))
    feat["randn"] = torch.randn((b_dec, length))
    sym_res = [[0, 1], [4, 5], [7, 17], [9, 19]]
    sym_wts = [[1.2, 0.8], [1.0, 1.0], [0.5, 1.5], [1.0, 1.0]]
    feat["symmetry_residues"] = sym_res
    feat["symmetry_weights"] = sym_wts

    cm_eff = (feat["mask"] * feat["chain_mask"]).repeat(b_dec, 1)
    d_order_init = torch.argsort((cm_eff + 1e-4) * torch.abs(feat["randn"]), dim=-1)
    g_off, g_nod, g_wt, flat_ord = afm_mpnn._build_tied_csr(
        d_order_init[0].tolist(), sym_res, sym_wts, length, divide_by_group_size=False, device=torch.device("cpu")
    )
    noise_u = torch.rand((b_dec, length, 21), generator=torch.Generator().manual_seed(77)).clamp(1e-5, 1.0 - 1e-5)

    orig_multinomial = torch.multinomial
    grp_counter = {"g": 0}

    def _det_multinomial(probs: torch.Tensor, num_samples: int) -> torch.Tensor:
        g_idx = grp_counter["g"]
        grp_counter["g"] += 1
        t_first = int(g_nod[int(g_off[g_idx])])
        u_row = noise_u[:, t_first, :20]
        return _sample_with_fixed_exp_race(probs, u_row).unsqueeze(-1)

    torch.multinomial = _det_multinomial  # type: ignore[assignment]
    try:
        with torch.no_grad():
            up_out = model.sample(feat)
    finally:
        torch.multinomial = orig_multinomial  # type: ignore[assignment]

    slab, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=False, use_cache=False)
    ref_out = afm_mpnn.mpnn_sample_ref(
        slab,
        feat["X"],
        feat["mask"],
        feat["R_idx"],
        feat["chain_labels"],
        cm_eff,
        feat["S"].repeat(b_dec, 1),
        k_neighbors=12,
        bias_per_res=feat["bias"].repeat(b_dec, 1, 1),
        temperature_per_res=feat["temperature_per_residue"].repeat(b_dec, 1),
        group_offsets=g_off,
        group_nodes=g_nod,
        group_weights=g_wt,
        external_u_or_gumbel=noise_u,
        sample_mode=afm_mpnn.SampleMode.LIGAND,
        tie_groups=True,
        shared_graph=True,
    )
    assert torch.equal(ref_out["S"], up_out["S"])
    assert (ref_out["log_probs"] - up_out["log_probs"]).abs().max().item() < 1e-5
    assert (ref_out["probs"][:, :, :20] - up_out["sampling_probs"]).abs().max().item() < 1e-5
    # Confirm fixed token S_true[0] carried over into tied partner 1.
    assert torch.equal(ref_out["S"][:, 0], ref_out["S"][:, 1])


def test_w12_mpnn_ligand_and_membrane_decode_parity() -> None:
    mu = _load_upstream_ligand_mpnn_module()
    torch.manual_seed(7)
    length, m_ctx = 16, 8
    for model_type in ("ligand_mpnn", "per_residue_label_membrane_mpnn"):
        model = mu.ProteinMPNN(
            k_neighbors=8,
            dropout=0.0,
            atom_context_num=m_ctx if model_type == "ligand_mpnn" else 0,
            model_type=model_type,
        ).eval()
        feat = _make_backbone_features(1, length, seed=19)
        feat["chain_mask"] = torch.ones((1, length), dtype=torch.float32)
        feat["batch_size"] = 2
        feat["temperature"] = 0.4
        feat["bias"] = 0.1 * torch.randn((1, length, 21))
        feat["randn"] = torch.randn((2, length))
        feat["symmetry_residues"] = [[]]
        feat["symmetry_weights"] = [[]]
        if model_type == "ligand_mpnn":
            feat["Y"] = torch.randn((1, length, m_ctx, 3))
            feat["Y_t"] = torch.randint(1, 10, (1, length, m_ctx))
            feat["Y_m"] = torch.ones((1, length, m_ctx), dtype=torch.float32)
        else:
            feat["membrane_per_residue_labels"] = torch.randint(0, 3, (1, length))

        noise_u = torch.rand((2, length, 21), generator=torch.Generator().manual_seed(55)).clamp(1e-5, 1.0 - 1e-5)
        cm_eff = (feat["mask"] * feat["chain_mask"]).repeat(2, 1)
        d_order = torch.argsort((cm_eff + 1e-4) * torch.abs(feat["randn"]), dim=-1)
        step = {"t": 0}
        orig_mult = torch.multinomial

        def _det(probs: torch.Tensor, num_samples: int) -> torch.Tensor:
            t_pos = step["t"]
            step["t"] += 1
            u_row = torch.stack([noise_u[b, int(d_order[b, t_pos]), :20] for b in range(2)], dim=0)
            return _sample_with_fixed_exp_race(probs, u_row).unsqueeze(-1)

        torch.multinomial = _det  # type: ignore[assignment]
        try:
            with torch.no_grad():
                h_v, h_e, e_idx = model.encode(feat)
                up_out = model.sample(feat)
        finally:
            torch.multinomial = orig_mult  # type: ignore[assignment]

        slab, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=False, use_cache=False)
        temp_res = torch.full((2, length), 0.4, dtype=torch.float32)
        ref_out = afm_mpnn.mpnn_decode_sample_ref(
            slab,
            h_v,
            h_e,
            e_idx,
            feat["mask"],
            cm_eff,
            feat["S"].repeat(2, 1),
            decoding_order=d_order,
            bias_per_res=feat["bias"].repeat(2, 1, 1),
            temperature_per_res=temp_res,
            external_u_or_gumbel=noise_u,
            sample_mode=afm_mpnn.SampleMode.LIGAND,
            shared_graph=True,
        )
        assert torch.equal(ref_out["S"], up_out["S"]), f"Token mismatch in {model_type}"
        assert (ref_out["log_probs"] - up_out["log_probs"]).abs().max().item() < 1e-4
        assert (ref_out["probs"][:, :, :20] - up_out["sampling_probs"]).abs().max().item() < 1e-4


# ============================================================================
# 3. PROTEIN mode, JAX_GUMBEL simultaneous tied mode, and FAST_BF16 sanity
# ============================================================================

def test_w12_mpnn_protein_mode_and_jax_gumbel_and_bf16() -> None:
    mu = _load_upstream_ligand_mpnn_module()
    torch.manual_seed(999)
    model = mu.ProteinMPNN(k_neighbors=10, dropout=0.0, model_type="protein_mpnn").eval()
    length = 12
    feat = _make_backbone_features(1, length, seed=101, chain_split=6)
    cm = torch.ones((1, length), dtype=torch.float32)
    slab_f32, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=False, use_cache=False)
    h_v, h_e, e_idx = afm_mpnn.mpnn_encode_ref(
        slab_f32, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], k_neighbors=10
    )

    # PROTEIN mode with omit_mask (omit index 0 and 20) & per-res temp & bias.
    d_order = torch.arange(length, dtype=torch.int64).unsqueeze(0)
    omit = torch.zeros((1, length, 21), dtype=torch.uint8)
    omit[:, :, 0] = 1
    omit[:, :, 20] = 1
    bias = 0.2 * torch.randn((1, length, 21))
    temp = torch.full((1, length), 0.7, dtype=torch.float32)
    noise_u = torch.rand((1, length, 21), generator=torch.Generator().manual_seed(13)).clamp(1e-5, 1.0 - 1e-5)
    out_p = afm_mpnn.mpnn_decode_sample_ref(
        slab_f32, h_v, h_e, e_idx, feat["mask"], cm, feat["S"],
        decoding_order=d_order, bias_per_res=bias, temperature_per_res=temp,
        omit_mask=omit, external_u_or_gumbel=noise_u,
        sample_mode=afm_mpnn.SampleMode.PROTEIN, shared_graph=True,
    )
    assert (out_p["probs"][:, :, 0].abs().max().item()) < 1e-12
    assert (out_p["probs"][:, :, 20].abs().max().item()) < 1e-12
    assert (out_p["S"] != 0).all() and (out_p["S"] != 20).all()

    # JAX_GUMBEL simultaneous tied mode vs direct verbatim naive DecLayer loop.
    groups = [[i, i + 6] for i in range(6)]
    g_off = torch.tensor([0, 2, 4, 6, 8, 10, 12], dtype=torch.int32)
    g_nod = torch.tensor([0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11], dtype=torch.int32)
    g_wt = torch.full((length,), 0.5, dtype=torch.float32)
    gumbel = torch.randn((1, length, 21), generator=torch.Generator().manual_seed(29))
    temp_j = torch.full((1, length), 0.5, dtype=torch.float32)

    out_j = afm_mpnn.mpnn_decode_sample_ref(
        slab_f32, h_v, h_e, e_idx, feat["mask"], cm, feat["S"],
        bias_per_res=bias, temperature_per_res=temp_j,
        group_offsets=g_off, group_nodes=g_nod, group_weights=g_wt,
        external_u_or_gumbel=gumbel, sample_mode=afm_mpnn.SampleMode.JAX_GUMBEL,
        tie_groups=True, simultaneous_groups=True, shared_graph=True,
    )
    # Naive verbatim BindCraft2/ColabDesign simultaneous-group decoder:
    with torch.no_grad():
        ar_mask = torch.zeros((1, length, length), dtype=torch.float32)
        for g1 in range(6):
            for g2 in range(g1 + 1, 6):
                for a in groups[g1]:
                    for b in groups[g2]:
                        ar_mask[0, b, a] = 1.0  # b attends to earlier group a
        mask_att = torch.gather(ar_mask, 2, e_idx).unsqueeze(-1)
        m_1d = feat["mask"].view(1, length, 1, 1)
        m_bw = m_1d * mask_att
        m_fw = m_1d * (1.0 - mask_att)
        h_s = torch.zeros_like(h_v)
        h_ex = mu.cat_neighbors_nodes(torch.zeros_like(h_s), h_e, e_idx)
        h_exv_fw = m_fw * mu.cat_neighbors_nodes(h_v, h_ex, e_idx)
        h_stack = [h_v.clone()] + [torch.zeros_like(h_v) for _ in range(3)]
        s_naive = torch.zeros((1, length), dtype=torch.int64)
        for g_idx, grp in enumerate(groups):
            idx_t = torch.tensor(grp, dtype=torch.int64)
            e_t = e_idx[:, idx_t]
            h_es_t = mu.cat_neighbors_nodes(h_s, h_e[:, idx_t], e_t)
            for l, layer in enumerate(model.decoder_layers):
                h_esv = m_bw[:, idx_t] * mu.cat_neighbors_nodes(h_stack[l], h_es_t, e_t) + h_exv_fw[:, idx_t]
                h_stack[l + 1][:, idx_t] = layer(h_stack[l][:, idx_t], h_esv, mask_V=feat["mask"][:, idx_t])
            logits_t = model.W_out(h_stack[-1][:, idx_t]) + bias[:, idx_t]
            score = logits_t.mean(dim=1) / 0.5 + gumbel[:, grp[0]]
            aa = int(score[0, :20].argmax(-1))
            s_naive[0, grp] = aa
            h_s[0, grp] = model.W_s(torch.tensor([aa]))
        assert torch.equal(out_j["S"], s_naive), "JAX_GUMBEL simultaneous tied mismatch!"

    # FAST_BF16 slab parity sanity.
    slab_bf16, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=True, use_cache=False)
    h_v_bf, h_e_bf, e_idx_bf = afm_mpnn.mpnn_encode_ref(
        slab_bf16, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"],
        k_neighbors=10, is_bf16=True,
    )
    assert torch.equal(e_idx_bf, e_idx)
    assert torch.isfinite(h_v_bf).all() and torch.isfinite(h_e_bf).all()
    cos_v = F.cosine_similarity(h_v_bf.reshape(-1), h_v.reshape(-1), dim=0).item()
    assert cos_v > 0.999, f"BF16 encoder cosine too low: {cos_v}"


# ============================================================================
# 4. Slab cache invalidation + zero-patch hook reversibility
# ============================================================================

def test_w12_mpnn_slab_cache_and_plugin_hooks() -> None:
    mu = _load_upstream_ligand_mpnn_module()
    torch.manual_seed(3)
    model = mu.ProteinMPNN(k_neighbors=8, dropout=0.0, model_type="protein_mpnn").eval()
    GLOBAL_TORCH_SLAB_CACHE.evict_module(model)
    s1, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=False, use_cache=True)
    s2, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=False, use_cache=True)
    assert s1.data_ptr() == s2.data_ptr(), "Expected slab cache hit"

    with torch.no_grad():
        model.W_out.bias.add_(0.25)
    s3, _ = afm_mpnn.pack_mpnn_slab(model, is_bf16=False, use_cache=True)
    assert s3.data_ptr() != s1.data_ptr(), "Expected slab repack after weight mutation"
    GLOBAL_TORCH_SLAB_CACHE.evict_module(model)

    class _DummyMpnn:
        def sample(self, feature_dict: dict[str, Any]) -> dict[str, Any]:
            return {"orig": True}

        def tied_sample(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"orig_tied": True}

    orig_sample = _DummyMpnn.sample
    orig_tied = _DummyMpnn.tied_sample
    p_lig = afm_mpnn.patch_module(_DummyMpnn, flavor="ligand_mpnn")
    assert len(p_lig) == 1 and _DummyMpnn.sample is not orig_sample
    afm_mpnn.unpatch_module(_DummyMpnn)
    assert _DummyMpnn.sample is orig_sample

    p_prot = afm_mpnn.patch_module(_DummyMpnn, flavor="protein_mpnn")
    assert len(p_prot) == 2
    assert _DummyMpnn.sample is not orig_sample and _DummyMpnn.tied_sample is not orig_tied
    afm_mpnn.unpatch_module(_DummyMpnn)
    assert _DummyMpnn.sample is orig_sample and _DummyMpnn.tied_sample is orig_tied
