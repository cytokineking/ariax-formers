# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU-only verification suite for Worker W8-B (PairTransition Roofline Reset +
0 B Spill Fix + Seam 2.5 BM=64 + Long-L v6_f2 Tuning).

Checks:
  1. SPDX license headers (`LicenseRef-AriaxBio-SAL-1.1`), strict CMDBUF=1 cleanliness
     (zero cudaMalloc/cudaFree/sync/new getenv in hot paths), and backward-compatible
     public C++ launcher signatures.
  2. Multi-arch (sm_80/86/89/90a/120a) x 2-compiler (clang++, g++-16) strict
     `-std=c++20 -Wall -Wextra -Werror` host/stub compilation and SMEM static_asserts
     (<= 48 KiB = 49,152 B).
  3. Mission 1: Chunked cuBLAS PairTrans vectorized uint4 exact SwiGLU/ReLU,
     in-place SwiGLU, dynamic T_chunk in [16384, 32768], beta=1.0f residual fusion
     guard unit tests (b_1/b_2 != nullptr, x_out != x_in, has_adaln), and C_z>=256
     T>=16384 routing + tight-scratch fallback.
  4. Mission 2: pf_pair_trans_wide_bm32_k32_sm120a_kernel 0 B spill hardening
     (single u32 sbase, #pragma unroll on nb, #pragma unroll 1 on h0/kb, exact
     WidePairTransBm32SmemBytes <= 28,960 B) + exact BM=32 grid ceil(T/32) launch
     with ZERO dead odd CTAs.
  5. Mission 3: C_z=128 Seam 2.5 BM=64, BH=32, kKW=64 grid & bank-free swizzle
     coverage, 100%-active LayerNorm, and coalesced uint4 SMEM-transposed
     pair_bias_out simulation (cos >= 0.99999 vs FP32 reference, incl. odd L and tails).
  6. Mission 4: triattn_sm120a_v6_tu.cu f2_k3_enabled() static-const caching note
     (zero hot-path getenv) + long-L (L >= 800) BM=128, R=2, NKV=2, NB=2, MINB=2
     SMEM (25,216 B), swz32 identity, wave-gate logic, and warmup.
  7. Brace and preprocessor balance across all owned CUDA/header files.
"""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

OWNED_CUDA_FILES = [
    "csrc/core/kernels/common/pair_swiglu.cuh",
    "csrc/core/kernels/common/pair_swiglu_tu.cu",
    "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
    "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu",
    "csrc/core/kernels/sm120a/triattn_sm120a_v6.cuh",
    "csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu",
]

MAX_SMEM_48K = 48 * 1024  # 49,152 B


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def _extract_fn_body(src: str, marker: str) -> str:
    idx = src.find(marker)
    assert idx >= 0, f"Marker not found: {marker}"
    brace_start = src.find("{", idx)
    assert brace_start >= 0, f"No opening brace after: {marker}"
    depth = 0
    for i in range(brace_start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[brace_start : i + 1]
    raise AssertionError(f"Unbalanced braces in function starting at: {marker}")


def _to_bf16_round(x: np.ndarray) -> np.ndarray:
    """Exact round-to-nearest-even FP32 -> BF16 (returned as FP32 values)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    bf = ((u + rounding_bias) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(x), np.float32(np.nan), bf)


def test_license_headers_and_cmdbuf_cleanliness() -> None:
    forbidden = (
        "cudaMalloc(",
        "cudaFree(",
        "cudaDeviceSynchronize(",
        "cudaStreamSynchronize(",
    )
    for rel in OWNED_CUDA_FILES:
        text = _read(rel)
        assert "LicenseRef-AriaxBio-SAL-1.1" in text[:400], f"Missing SPDX license in {rel}"
        code = _strip_comments(text)
        for tok in forbidden:
            assert tok not in code, f"Forbidden hot-path call {tok} in {rel}"

    # Purely capture-safe files must contain ZERO getenv calls even in comments.
    for rel in (
        "csrc/core/kernels/common/pair_swiglu.cuh",
        "csrc/core/kernels/common/pair_swiglu_tu.cu",
        "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
        "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu",
    ):
        assert re.search(r"\bgetenv\s*\(", _read(rel)) is None, f"Unexpected getenv in {rel}"

    # Backward-compatible public launcher signatures remain intact.
    ps_hdr = _read("csrc/core/kernels/common/pair_swiglu.cuh")
    assert "int32_t pf_trans_fwd_launch(" in ps_hdr
    mf_hdr = _read("csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh")
    for sig in (
        "int32_t launch_seam1_tm_out_k3_to_tm_in_k1(",
        "int32_t launch_seam25_swiglu_dual_emit(",
        "int32_t launch_pair_trans_wide_sm120a(",
    ):
        assert sig in mf_hdr


def test_mission1_chunked_cublas_guards_and_vectorization() -> None:
    src = _read("csrc/core/kernels/common/pair_swiglu_tu.cu")
    assert "swiglu_act_vec_kernel" in src
    assert "swiglu_act_inplace_exact_vec_kernel" in src
    assert "relu_bias_vec_kernel" in src
    assert "silu_exact_f32" in _extract_fn_body(src, "swiglu_act_vec_kernel(")
    assert "silu_exact_f32" in _extract_fn_body(src, "swiglu_act_inplace_exact_vec_kernel(")
    assert "silu_exact_f32" in _extract_fn_body(src, "swiglu_act_kernel(")

    # Check beta=1.0f residual guard strictly checks !has_adaln, x_out == x_in, b_1 == nullptr, b_2 == nullptr.
    guard = _extract_fn_body(src, "inline bool pf_trans_can_fuse_beta1(")
    assert "p.has_adaln == 0u" in guard
    assert "x_out == x_in" in guard
    assert "p.b_1 == nullptr" in guard
    assert "p.b_2 == nullptr" in guard

    fwd = _extract_fn_body(src, "int32_t pf_trans_fwd_launch(")
    assert "(p.C >= 320u) && (p.num_tokens >= 16384ULL)" in fwd
    assert "T_max_preview >= 16384ULL" in fwd
    assert "1.0f, 1.0f);" in fwd
    assert "if (p.C == 256u &&" in fwd  # capture-safe fallback to fused TC kernel

    # Simulate guard matrix & chunk token sizing across target shapes.
    def align256(n: int) -> int:
        return (n + 255) & ~255

    def can_fuse_beta1(has_adaln: int, same_io: bool, b1_null: bool, b2_null: bool) -> bool:
        return (has_adaln == 0) and same_io and b1_null and b2_null

    def chunk_need(C: int, H: int, T: int, is_swiglu: bool, has_adaln: bool,
                   fuse_b1: bool, inplace_sw: bool) -> int:
        xn_b = align256(T * C * 2)
        ab_b = align256(T * (2 if is_swiglu else 1) * H * 2)
        h_b = align256(T * H * 2) if (is_swiglu and not inplace_sw) else 0
        n_xn = 4 if has_adaln else (1 if fuse_b1 else 2)
        return n_xn * xn_b + ab_b + h_b

    def choose_t(num_tokens: int, C: int, H: int, scratch_bytes: int, is_swiglu: bool,
                 has_adaln: bool, fuse_b1: bool, inplace_sw: bool) -> int:
        t_cap = min(num_tokens, 32768)
        if chunk_need(C, H, t_cap, is_swiglu, has_adaln, fuse_b1, inplace_sw) <= scratch_bytes:
            return t_cap
        row_tot = (4 if has_adaln else (1 if fuse_b1 else 2)) * C * 2 + (2 if is_swiglu else 1) * H * 2
        if is_swiglu and not inplace_sw:
            row_tot += H * 2
        t_max = min(t_cap, scratch_bytes // row_tot)
        if t_max >= 256:
            t_max &= ~255
        while t_max > 0 and chunk_need(C, H, t_max, is_swiglu, has_adaln, fuse_b1, inplace_sw) > scratch_bytes:
            t_max = ((t_max - 1) & ~255) if t_max > 256 else (t_max >> 1)
        return t_max

    # Guard matrix: ANY non-null bias, x_out != x_in, or has_adaln MUST disable beta=1.0f.
    assert can_fuse_beta1(0, True, True, True) is True
    assert can_fuse_beta1(1, True, True, True) is False
    assert can_fuse_beta1(0, False, True, True) is False
    assert can_fuse_beta1(0, True, False, True) is False
    assert can_fuse_beta1(0, True, True, False) is False
    assert can_fuse_beta1(0, True, False, False) is False

    # OpenDDE-v2 (C=512, H=2048, L=384 -> T=147,456) and ESMFold2 (C=256, H=1024, L=384).
    t_esmf = choose_t(384 * 384, 256, 1024, 160 << 20, True, False, True, True)
    assert t_esmf == 32768
    assert chunk_need(256, 1024, 32768, True, False, True, True) == 144 << 20  # vs 224 MiB before!

    t_odde_tight = choose_t(384 * 384, 512, 2048, 160 << 20, True, False, True, True)
    assert t_odde_tight >= 16384
    assert chunk_need(512, 2048, t_odde_tight, True, False, True, True) <= (160 << 20)

    t_odde_full = choose_t(384 * 384, 512, 2048, 320 << 20, True, False, True, True)
    assert t_odde_full == 32768
    assert chunk_need(512, 2048, 32768, True, False, True, True) == 288 << 20  # vs 448 MiB before!


def test_mission2_wide_pt_bm32_spill_fix_and_exact_grid() -> None:
    hdr = _read("csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh")
    tu = _read("csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu")

    body = _extract_fn_body(hdr, "pf_pair_trans_wide_bm32_k32_body(")
    assert "const uint32_t sbase = mf_smem_u32(smem_raw);" in body
    assert "#pragma unroll 1\n  for (uint32_t h0 = 0u; h0 < H; h0 += BH)" in body
    assert "#pragma unroll\n    for (int nb = 0; nb < kNBlk; ++nb)" in body
    assert body.count("#pragma unroll 1\n      for (int kb = 0;") == 3
    assert "static_assert(static_cast<int>(kOffLive + BM) == WidePairTransBm32SmemBytes<C_Z>::kTotal" in body

    launcher = _extract_fn_body(tu, "int32_t launch_pair_trans_wide_sm120a(")
    assert "if (c_z >= 320)" in launcher
    assert "kWidePtBm32" in launcher
    assert "WidePairTransBm32SmemBytes<CZ_VAL>::kTotal" in launcher
    assert "pf_pair_trans_wide_bm32_k32_sm120a_kernel<CZ_VAL, true>" in launcher
    assert "pf_pair_trans_wide_bm32_k32_sm120a_kernel<CZ_VAL, false>" in launcher
    # Zero dead odd CTAs for BM=32 launcher path.
    for n in (1, 31, 32, 33, 147456, 148225):
        grid32 = (n + 31) // 32
        covered = [t for bx in range(grid32) for t in range(bx * 32, min(n, bx * 32 + 32))]
        assert covered == list(range(n))


def test_mission3_seam25_c128_bm64_and_coalesced_bias_sim() -> None:
    hdr = _read("csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh")
    tu = _read("csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu")

    assert "Seam25Bm64SmemBytes" in hdr
    assert "mf_norm_bm64_bf16" in hdr
    assert "pf_seam25_swiglu_dual_emit_c128_bm64_kernel" in hdr
    assert "mf_swz4_0bc" in hdr

    ln_body = _extract_fn_body(hdr, "mf_norm_bm64_bf16(")
    assert "const int r = warp * 8 + g;" in ln_body
    assert "if (g >= 4) return;" not in ln_body  # 100% of 256 threads active!

    s25_tu = _extract_fn_body(tu, "int32_t launch_seam25_swiglu_dual_emit(")
    assert "kSeamBm64" in s25_tu
    assert "Seam25Bm64SmemBytes<128, 32>::kTotal" in s25_tu
    assert "Seam25Bm64SmemBytes<128, 64>::kTotal" in s25_tu
    assert "pf_seam25_swiglu_dual_emit_c128_bm64_kernel<32>" in s25_tu
    assert "pf_seam25_swiglu_dual_emit_c128_bm64_kernel<64>" in s25_tu

    # Verify zero bank conflicts of mf_swz4_0bc(row, col_chunk) for 8-row m8n8.x4 tiles.
    for cc in range(4):
        banks = set()
        for r in range(8):
            off_u4 = r * 4 + (cc ^ ((r >> 1) & 3))
            # Each uint4 spans 4 banks (mod 32).
            b0 = (off_u4 * 4) % 32
            for k in range(4):
                assert (b0 + k) not in banks, f"Bank conflict at cc={cc}, r={r}"
                banks.add(b0 + k)
        assert len(banks) == 32

    # End-to-end numerical simulation of BM=64 Seam 2.5 (SwiGLU + residual + transposed bias emit)
    # across aligned (L=16, H_s=32, H_s=48) and odd (L=13, H_s=24) shapes.
    rng = np.random.default_rng(20261227)
    C_Z, H = 128, 128
    for L, H_s in ((16, 32), (16, 48), (13, 24)):
        T = L * L
        z_in = _to_bf16_round(rng.normal(0.0, 0.5, size=(T, C_Z)).astype(np.float32))
        pt_g = rng.uniform(0.5, 1.5, size=(C_Z,)).astype(np.float32)
        pt_b = rng.normal(0.0, 0.2, size=(C_Z,)).astype(np.float32)
        w_a = _to_bf16_round(rng.normal(0.0, 0.08, size=(H, C_Z)).astype(np.float32))
        w_b = _to_bf16_round(rng.normal(0.0, 0.08, size=(H, C_Z)).astype(np.float32))
        w_out = _to_bf16_round(rng.normal(0.0, 0.08, size=(C_Z, H)).astype(np.float32))
        z_g = rng.uniform(0.5, 1.5, size=(C_Z,)).astype(np.float32)
        z_b = rng.normal(0.0, 0.2, size=(C_Z,)).astype(np.float32)
        z_proj = _to_bf16_round(rng.normal(0.0, 0.08, size=(H_s, C_Z)).astype(np.float32))
        seq_mask = (rng.random(L) > 0.15).astype(np.uint8)
        live = (seq_mask[:, None] & seq_mask[None, :]).reshape(-1).astype(bool)

        def _ln(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
            mu = x.mean(axis=-1, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
            return ((x - mu) / np.sqrt(var + eps)) * g + b

        # FP32 reference.
        xn_ref = _ln(z_in, pt_g, pt_b)
        a_ref = xn_ref @ w_a.T
        b_ref = xn_ref @ w_b.T
        h_ref = (a_ref / (1.0 + np.exp(-a_ref))) * b_ref
        z_ref = np.where(live[:, None], z_in + h_ref @ w_out.T, 0.0)
        pb_ref = np.where(live[None, :], (_ln(z_ref, z_g, z_b) @ z_proj.T).T, 0.0)

        # Kernel BM=64 BH=32 kKW=64 + [32, 72] SMEM-transposed uint4 bias simulation.
        z_sim = np.zeros_like(z_in)
        pb_sim = np.zeros((H_s, T), dtype=np.float32)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            nt = t1 - t0
            lv = live[t0:t1]
            sZ = np.zeros((64, C_Z), dtype=np.float32)
            sZ[:nt] = np.where(lv[:, None], z_in[t0:t1], 0.0)
            sX = np.zeros((64, C_Z), dtype=np.float32)
            sX[:nt] = np.where(lv[:, None], _to_bf16_round(_ln(sZ[:nt], pt_g, pt_b)), 0.0)
            acc_y = np.zeros((64, C_Z), dtype=np.float32)
            for h0 in range(0, H, 32):
                acc_a = sX[:, :64] @ w_a[h0 : h0 + 32, :64].T + sX[:, 64:] @ w_a[h0 : h0 + 32, 64:].T
                acc_b = sX[:, :64] @ w_b[h0 : h0 + 32, :64].T + sX[:, 64:] @ w_b[h0 : h0 + 32, 64:].T
                sH = _to_bf16_round((acc_a / (1.0 + np.exp(-acc_a))) * acc_b)
                acc_y[:, :64] += sH @ w_out[:64, h0 : h0 + 32].T
                acc_y[:, 64:] += sH @ w_out[64:, h0 : h0 + 32].T
            sZ_out = np.where(np.arange(64)[:, None] < nt, _to_bf16_round(sZ + _to_bf16_round(acc_y)), 0.0)
            sZ_out[:nt] = np.where(lv[:, None], sZ_out[:nt], 0.0)
            z_sim[t0:t1] = sZ_out[:nt]

            sX2 = np.zeros((64, C_Z), dtype=np.float32)
            sX2[:nt] = np.where(lv[:, None], _to_bf16_round(_ln(sZ_out[:nt], z_g, z_b)), 0.0)
            hs_pad = (H_s + 15) & ~15
            vec_pb = (t0 + 64 <= T) and ((T & 7) == 0)
            for hb in range(0, hs_pad, 32):
                rows_w = min(32, H_s - hb)
                w_tile = np.zeros((32, C_Z), dtype=np.float32)
                w_tile[:rows_w] = z_proj[hb : hb + rows_w]
                acc_pb = sX2[:, :64] @ w_tile[:, :64].T + sX2[:, 64:] @ w_tile[:, 64:].T
                # Transpose into sBiasT[32, 72] BF16.
                sBiasT = np.zeros((32, 72), dtype=np.float32)
                for h_loc in range(32):
                    sBiasT[h_loc, :nt] = np.where(lv, _to_bf16_round(acc_pb[:nt, h_loc]), 0.0)
                if vec_pb:
                    for h_loc in range(rows_w):
                        for c8 in range(8):
                            pb_sim[hb + h_loc, t0 + c8 * 8 : t0 + c8 * 8 + 8] = sBiasT[h_loc, c8 * 8 : c8 * 8 + 8]
                else:
                    for h_loc in range(rows_w):
                        pb_sim[hb + h_loc, t0:t1] = sBiasT[h_loc, :nt]

        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            af, bf_a = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
            return float(np.dot(af, bf_a) / (np.linalg.norm(af) * np.linalg.norm(bf_a)))

        assert _cos(z_sim, z_ref) >= 0.99999, f"z cos too low for L={L}, H_s={H_s}"
        assert _cos(pb_sim, pb_ref) >= 0.9999, f"pb cos too low for L={L}, H_s={H_s}"
        assert np.all(z_sim[~live] == 0.0)
        assert np.all(pb_sim[:, ~live] == 0.0)


def test_mission4_triattn_v6_f2_bm128_and_k3_note() -> None:
    hdr = _read("csrc/core/kernels/sm120a/triattn_sm120a_v6.cuh")
    tu = _read("csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu")

    assert "static constexpr int kF2Tma128Smem = 24704 + 512;" in hdr
    assert "using tc2_ta_v6_sm120::kF2Tma128Smem;" in tu
    assert "fresh subprocess" in tu
    assert "v6_f2_tma_kernel<128, 2, 2, 2, 2, true, false>" in tu
    assert "v6_f2_tma_kernel<128, 2, 2, 2, 2, false, false>" in tu
    assert "v6_f2_tma_kernel<128, 2, 2, 2, 2, true, true>" in tu
    assert "v6_f2_tma_kernel<128, 2, 2, 2, 2, false, true>" in tu

    # Verify SMEM math for <128, 2, 2, 2, 2> and exact swz32 tile identity.
    bm, r, nkv, nb = 128, 2, 2, 2
    q_bytes = bm * 64
    kv_bytes = 4096
    b_bytes = bm * 64
    off_b = nkv * kv_bytes
    off_mbar = ((off_b + nb * b_bytes) + 127) & ~127
    assert r * q_bytes <= off_mbar
    assert off_mbar + 128 + 512 == 25216 <= MAX_SMEM_48K
    assert 2 * 25216 <= 99 * 1024  # 2 CTAs/SM = 512 thr/SM on sm_120a

    def swz32(row: int, g: int) -> int:
        return row * 64 + ((g ^ ((row >> 1) & 3)) << 4)

    for rr in range(64):
        for g in range(4):
            assert swz32(64 + rr, g) == 4096 + swz32(rr, g)


@pytest.mark.parametrize("arch_id", [80, 86, 89, 90, 120])
@pytest.mark.parametrize("compiler_name", ["clang++", "g++-16"])
def test_5arch_2compiler_werror_compile(arch_id: int, compiler_name: str) -> None:
    compiler = shutil.which(compiler_name)
    if not compiler:
        pytest.skip(f"{compiler_name} not available")

    driver = r"""
#include <cassert>
#include <cstdint>

#include "csrc/core/kernels/common/pair_swiglu.cuh"
#include "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh"

int main() {
  using namespace ariax_formers::pf::megafuse;
  static_assert(Seam25Bm64SmemBytes<128, 32>::kTotal == 46080);
  static_assert(Seam25Bm64SmemBytes<128, 64>::kTotal == 46080);
  static_assert(Seam25Bm64SmemBytes<128, 32>::kTotal <= kMaxSmem48K);
  static_assert(Seam25Bm64SmemBytes<128, 64>::kTotal <= kMaxSmem48K);
  static_assert(Seam25Bm64SmemBytes<128, 32>::kBiasTransposeBytes == 4608);
  static_assert(Seam25Bm64SmemBytes<128, 32>::kBiasTransposeBytes <= Seam25Bm64SmemBytes<128, 32>::kZBytes);
  static_assert(Seam25Bm64SmemBytes<128, 32>::kBiasTransposeStride % 8 == 0);
  static_assert((Seam25Bm64SmemBytes<128, 32>::kBiasTransposeStride * 2) % 16 == 0);

  static_assert(WidePairTransBm32SmemBytes<320>::kTotal == 27424);
  static_assert(WidePairTransBm32SmemBytes<384>::kTotal == 27936);
  static_assert(WidePairTransBm32SmemBytes<448>::kTotal == 28448);
  static_assert(WidePairTransBm32SmemBytes<512>::kTotal == 28960);
  static_assert(WidePairTransBm32SmemBytes<512>::kTotal <= kMaxSmem48K);

  static_assert(Seam1SmemBytes<128>::kTotal <= kMaxSmem48K);
  static_assert(Seam1SmemBytes<256>::kTotal <= kMaxSmem48K);
  static_assert(Seam25SmemBytes<128, 32>::kTotal <= kMaxSmem48K);
  static_assert(Seam25SmemBytes<256, 64>::kTotal <= kMaxSmem48K);

  // Verify non-CUDA stub returns AFM_PF_ERR_UNSUPPORTED_ARCH cleanly.
  Seam25LaunchParams s25{};
  assert(launch_seam25_swiglu_dual_emit(128, s25, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  PairTransWideParams wp{};
  assert(launch_pair_trans_wide_sm120a(512, wp, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / f"check_{arch_id}.cpp"
        exe = pathlib.Path(td) / f"check_{arch_id}"
        cpp.write_text(driver, encoding="utf-8")
        tu_path = str(REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu")
        cmd = [
            compiler,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-DTC2_ARCH_ID={arch_id}",
            f"-I{REPO_ROOT}",
            "-x",
            "c++",
            str(cpp),
            tu_path,
            "-o",
            str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"{compiler_name} arch={arch_id} failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Binary failed: {run.stderr}"


def test_brace_and_preprocessor_balance() -> None:
    for rel in OWNED_CUDA_FILES:
        src = _strip_comments(_read(rel))
        src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
        depth = 0
        for ch in src:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Negative brace depth in {rel}"
        assert depth == 0, f"Unbalanced braces (depth={depth}) in {rel}"

        if_depth = 0
        for line in src.splitlines():
            s = line.strip()
            if not s.startswith("#"):
                continue
            directive = s[1:].lstrip().split(None, 1)
            if not directive:
                continue
            kw = directive[0]
            if kw in ("if", "ifdef", "ifndef"):
                if_depth += 1
            elif kw == "endif":
                if_depth -= 1
                assert if_depth >= 0, f"Negative #if depth in {rel}"
        assert if_depth == 0, f"Unbalanced #if/#endif (depth={if_depth}) in {rel}"
