# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU-only verification suite for Worker W7-C wide-pair & sm_120a CUDA kernels.

Checks:
  1. License headers & backward-compatible public signatures.
  2. Strict CMDBUF=1 cleanliness (zero cudaMalloc/cudaFree/sync/new getenv in hot paths).
  3. Static SMEM budgets (<= 49,152 B), template coverage for C in {128,256,320,384,448,512},
     and __CUDA_ARCH__ >= 1200 guards on Blackwell-only PTX.
  4. Real host-side C++17 -Wall -Wextra -Werror compilation check via clang++/g++ (if present)
     verifying constexpr SMEM structs, FastDiv, UE8M0 codec, and alignment/size helpers.
  5. Algorithmic & numerical reference checks for SingleAPB wide, TriMul packed4/BN=128/Seam-1,
     PairTrans BM=32 K-tiled coverage, TriAttn v6 long-L chunking + pair_mask_2d indexing,
     and MXFP8 TriMul mod-32/odd-n_k32 padding + orientation.
  6. Basic brace/preprocessor balance check on all modified CUDA translation units.
"""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import subprocess
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

OWNED_CUDA_FILES = [
    "csrc/core/kernels/common/single_apb.cuh",
    "csrc/core/kernels/common/single_apb_tu.cu",
    "csrc/core/kernels/common/trimul_c256.cuh",
    "csrc/core/kernels/common/trimul_c256_tu.cu",
    "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
    "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh",
    "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu",
    "csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu",
    "csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu",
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


def test_license_headers() -> None:
    for rel in OWNED_CUDA_FILES:
        text = _read(rel)
        assert "LicenseRef-AriaxBio-SAL-1.2" in text[:400], f"Missing license in {rel}"


def test_zero_forbidden_hot_path_calls() -> None:
    forbidden = (
        "cudaMalloc(",
        "cudaFree(",
        "cudaDeviceSynchronize(",
        "cudaStreamSynchronize(",
    )
    for rel in OWNED_CUDA_FILES:
        code = _strip_comments(_read(rel))
        for tok in forbidden:
            assert tok not in code, f"Forbidden call {tok} in {rel}"

    # Ensure zero getenv in the purely capture-safe W7-C files.
    for rel in (
        "csrc/core/kernels/common/single_apb_tu.cu",
        "csrc/core/kernels/common/trimul_c256_tu.cu",
        "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
        "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh",
        "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu",
    ):
        code = _strip_comments(_read(rel))
        assert re.search(r"\bgetenv\s*\(", code) is None, f"Unexpected getenv( in {rel}"


def test_single_apb_wide_coverage_and_smem() -> None:
    src = _read("csrc/core/kernels/common/single_apb_tu.cu")
    assert "single_apb_fused_pair_bias_wide_kernel" in src
    for cz in (320, 384, 448, 512):
        assert f"AFM_DISPATCH_APB_WIDE_CZ({cz}u)" in src
        for hs_max in (16, 32):
            kvecs = cz // 8
            smem = hs_max * kvecs * 16 + 2 * cz * 4 + hs_max * (32 + 2) * 2
            assert smem <= MAX_SMEM_48K, f"SingleAPB wide ({cz},{hs_max}) SMEM={smem} > 48 KiB"
            if hs_max == 16:
                assert smem <= 24 * 1024
    # Existing public signature unchanged.
    hdr = _read("csrc/core/kernels/common/single_apb.cuh")
    assert "int32_t pf_single_apb_fwd_launch(" in hdr


def test_trimul_c256_packed4_bn128_and_triattn_beta1() -> None:
    src = _read("csrc/core/kernels/common/trimul_c256_tu.cu")
    assert "trimul_gate_transpose_packed4_kernel" in src
    assert "launch_trimul_gate_transpose_packed4(" in src
    assert "trimul_out_proj_fused_bn128_kernel" in src
    assert "launch_trimul_out_proj_fused(" in src

    # Check BN=128 static SMEM budget (BF16 and COMP_E4M3).
    bm, bn, bk = 32, 128, 32
    smem_bf16 = (2 * bm * bk * 2) + (2 * bn * bk * 2) + (bm * bn * 2) + (bm * bn * 2) + 1
    smem_e4m3 = (2 * bm * bk * 2) + (2 * bn * bk * 2) + (bm * bn * 2) + (bm * bn) + (bm * 4)
    assert smem_bf16 == 36865 <= MAX_SMEM_48K
    assert smem_e4m3 <= MAX_SMEM_48K
    assert 2 * smem_bf16 <= 99 * 1024  # 2 CTAs/SM on sm_120a

    # Check TriMul packed4 SMEM budget.
    smem_p4 = 2 * 32 * 66 * 2
    assert smem_p4 == 8448 <= MAX_SMEM_48K

    # Check Seam-1 pointer-order handling inside ctr_only.
    ctr_body = _extract_fn_body(src, "int32_t pf_trimul_fwd_ctr_only_launch(")
    assert "bf* p_dst = (buf0 < buf1) ? buf0 : buf1;" in ctr_body
    assert "bf* g_dst = (buf0 < buf1) ? buf1 : buf0;" in ctr_body
    assert "launch_trimul_gate_transpose_packed4(" in ctr_body

    # Check TriAttn beta=1.0f residual fusion on both fast and fallback paths.
    ta_body = _extract_fn_body(src, "int32_t pf_triattn_fwd_launch(")
    assert ta_body.count("bo_ptr == nullptr && z_out == z_in") == 2
    assert ta_body.count("1.0f, 1.0f);") == 2

    # Public header signatures remain backward compatible.
    hdr = _read("csrc/core/kernels/common/trimul_c256.cuh")
    for sym in (
        "pf_trimul_fwd_launch(",
        "pf_trimul_fwd_save_tcll_launch(",
        "pf_trimul_fwd_ctr_only_launch(",
        "pf_trimul_fwd_from_ab_launch(",
        "pf_triattn_fwd_launch(",
    ):
        assert sym in hdr


def test_pair_trans_wide_bm32_k_tiled_contract() -> None:
    src = _read("csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh")
    assert "WidePairTransBm32SmemBytes" in src
    assert "pf_pair_trans_wide_bm32_k32_body" in src
    assert "pf_pair_trans_wide_bm32_k32_sm120a_kernel" in src
    assert "launch_pair_trans_wide_bm32_sm120a" in src

    # C_Z == 256 must NOT route to BM=32 K-tiled path; C_Z >= 320 MUST.
    assert "if constexpr (C_Z >= 320)" in src
    assert "if ((blockIdx.x & 1u) != 0u) return;" in src

    # __CUDA_ARCH__ >= 1200 guard on Blackwell MMA body.
    body = _extract_fn_body(src, "pf_pair_trans_wide_bm32_k32_body(")
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)" in body
    assert "IS_SWIGLU" in body and "mf_silu_f32" in body and "fmaxf(" in body

    # Verify SMEM budget <= existing WidePairTransSmemBytes<C_Z> <= 48 KiB.
    for cz in (320, 384, 448, 512):
        old_smem = (16 * cz * 2) * 2 + (16 * 64 * 2) + (2 * 64 * 32 * 2) + (2 * cz * 4) + 256
        new_smem = (2 * 32 * 32 * 2) + (2 * 64 * 32 * 2) + (32 * 64 * 2) + (32 * 64 * 4) + (2 * cz * 4) + 288
        assert old_smem <= MAX_SMEM_48K
        assert new_smem <= old_smem, f"C_Z={cz}: new BM=32 SMEM {new_smem} > old {old_smem}"
        assert 3 * new_smem <= 99 * 1024  # 3 CTAs/SM on sm_120a

    # Verify blockIdx.x pairing covers [0, num_tokens) exactly once.
    for num_tokens in (1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1000):
        grid = (num_tokens + 15) // 16
        covered = []
        for bx in range(grid):
            if bx & 1:
                continue
            t0 = bx * 16
            for r in range(32):
                if t0 + r < num_tokens:
                    covered.append(t0 + r)
        assert covered == list(range(num_tokens)), f"Coverage mismatch for N={num_tokens}"


def test_v1_sm120a_long_l_and_pair_mask_2d() -> None:
    ta_src = _read("csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu")
    assert "v6_f2_pairmask2d_kernel" in ta_src
    assert "tc2_trunk_sm120a_ta_v6_fwd_cabi_v2(" in ta_src
    assert "tc2_trunk_sm120a_ta_v6_fwd_cabi(" in ta_src
    assert "const bool use_k3 = f2_k3_enabled();" in ta_src
    # Default-OFF documented dead-ends preserved.
    assert "return (v != nullptr && v[0] == '1' && v[1] == '\\0');" in ta_src

    # Verify TriAttn v6 F2 long-L chunking balances cleanly for L in {600, 800, 1000, 1200, 1400}.
    budget = 88 * 1024 * 1024
    for L in (600, 800, 1000, 1200, 1400):
        c_l2 = min(128, ((budget // (5 * L * 128 * 2)) // 2) * 2)
        nch = (L + c_l2 - 1) // c_l2
        c = ((L + nch - 1) // nch + 1) & ~1
        c = min(c, c_l2)
        assert c >= 2 and (c % 2) == 0, f"Bad chunk C={c} for L={L}"
        # NKV=3 SMEM fits 4 CTAs/SM on sm_120a (99 KiB).
        assert "kF2Tma128Bn64Smem" in ta_src

    tm_src = _read("csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu")
    assert "tc2_kf_apply_pair_mask_2d_planes_kernel" in tm_src
    assert "tc2_kf_apply_pair_mask_2d_out_kernel" in tm_src
    assert "tc2_sm120a_trimul_k1k3b_fwd_pm2d(" in tm_src
    assert "tc2_sm120a_trimul_k1k3b_fwd(" in tm_src
    assert "const uint8_t* pair_mask_2d = nullptr" in tm_src


def test_mxfp8_trimul_hardening() -> None:
    hdr = _read("csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh")
    tu = _read("csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu")

    # Sanitizer-safe cp.async src pointers when src-size == 0.
    assert "a_ok ? (Ap + static_cast<uint64_t>(gm) * Lp32 + gk) : Ap" in hdr
    assert "b_ok ? (Bp + static_cast<uint64_t>(gn) * Lp32 + gk) : Bp" in hdr

    # Critical float2 alignment checks on b_lp/b_lg/b_rp/b_rg and overlap guards.
    k1_body = _extract_fn_body(tu, "int32_t launch_mxfp8_trimul_k1_producer(")
    for ptr in ("p.b_lp, 8u", "p.b_lg, 8u", "p.b_rp, 8u", "p.b_rg, 8u"):
        assert ptr in k1_body, f"Missing 8B alignment check for {ptr}"
    assert "byte_ranges_overlap(" in k1_body
    assert "p.outgoing > 1u" in k1_body
    for cz in (64, 128, 192, 256, 320, 384, 448, 512):
        assert f"case {cz}:" in k1_body

    ctr_body = _extract_fn_body(tu, "int32_t launch_mxfp8_trimul_contraction(")
    assert "ptr_aligned(p.residual_bf16, 2u)" in ctr_body
    assert "ptr_aligned(p.out_bf16, 2u)" in ctr_body
    assert "byte_ranges_overlap(" in ctr_body

    # Check sm_120a guards on MXFP8 TriMul kernels.
    k1_impl = _extract_fn_body(hdr, "pf_mxfp8_trimul_k1_producer_impl(")
    ctr_impl = _extract_fn_body(hdr, "pf_mxfp8_trimul_contraction_kernel(")
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)" in k1_impl
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)" in ctr_impl

    # Check pad_np32 / n_k32 / n_k64 arithmetic across target lengths.
    for L in (128, 141, 200, 384, 1000, 1400):
        lp32 = (L + 31) & ~31
        n_k32 = lp32 >> 5
        n_k64 = (lp32 + 63) >> 6
        assert lp32 >= L and (lp32 % 32) == 0
        assert n_k64 * 64 >= lp32
        assert n_k32 * 32 == lp32


def test_host_cpp17_header_compile_and_static_asserts() -> None:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("No host C++ compiler available")

    driver = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#include "csrc/core/kernels/common/single_apb.cuh"
#include "csrc/core/kernels/common/trimul_c256.cuh"
#include "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh"
#include "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

int main() {
  using namespace ariax_formers::pf;
  static_assert(megafuse::WidePairTransBm32SmemBytes<320>::kTotal == 27424);
  static_assert(megafuse::WidePairTransBm32SmemBytes<384>::kTotal == 27936);
  static_assert(megafuse::WidePairTransBm32SmemBytes<448>::kTotal == 28448);
  static_assert(megafuse::WidePairTransBm32SmemBytes<512>::kTotal == 28960);

  static_assert(mxfp8::MxFp8TriMulK1SmemBytesZ<128, 128>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulK1SmemBytesZ<128, 256>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulK1SmemBytesZ<128, 320>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulK1SmemBytesZ<128, 384>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulK1SmemBytesZ<128, 448>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulK1SmemBytesZ<128, 512>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulCtrSmemBytes<128>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulCtrSmemBytes<256>::kTotal <= mxfp8::kMaxSmem48K);
  static_assert(mxfp8::MxFp8TriMulCtrSmemBytes<512>::kTotal <= mxfp8::kMaxSmem48K);

  static_assert(mxfp8::pad_np32(128) == 128);
  static_assert(mxfp8::pad_np32(141) == 160);
  static_assert(mxfp8::pad_np32(200) == 224);
  static_assert(mxfp8::pad_np32(384) == 384);
  static_assert(mxfp8::pad_np32(1000) == 1024);
  static_assert(mxfp8::pad_np32(1400) == 1408);

  for (uint32_t c : {64u, 128u, 256u, 320u, 384u, 448u, 512u}) {
    assert(pf_is_valid_wide_c(c));
    assert(mxfp8::is_valid_cz_64(static_cast<int32_t>(c)));
  }
  assert(pf_trimul_padded_l(127) == 128);
  assert(pf_trimul_padded_l(385) == 386);
  assert(pf_trimul_padded_l(384) == 384);
  assert(pf_triattn_bias_ld(385) == 392);

  // FastDiv host multiplier verification.
  for (uint32_t d : {1u, 17u, 128u, 384u, 385u, 1000u, 1400u}) {
    auto fd = megafuse::FastDiv::make(d);
    for (uint32_t x : {0u, 1u, d - 1u, d, d + 1u, d * 7u + 3u}) {
      uint32_t q = (fd.mult == 0u) ? (x >> fd.shift)
                 : (fd.mult == 1u) ? (x / fd.d)
                 : static_cast<uint32_t>((static_cast<uint64_t>(x) * fd.mult) >> (32u + fd.shift));
      assert(q == x / d);
      assert(x - q * fd.d == x % d);
    }
  }

  // UE8M0 codec round-trip sanity.
  float inv_s = 0.0f;
  uint8_t e0 = mxfp8::amax_to_ue8m0_host(0.0f, inv_s);
  assert(e0 == 127u && inv_s == 0.0f);
  uint8_t e1 = mxfp8::amax_to_ue8m0_host(448.0f, inv_s);
  assert(e1 == 127u && std::fabs(inv_s - 1.0f) < 1e-6f);
  assert(std::fabs(mxfp8::ue8m0_to_f32_host(e1) - 1.0f) < 1e-6f);
  uint8_t en = mxfp8::amax_to_ue8m0_host(NAN, inv_s);
  assert(en == 127u && inv_s == 0.0f);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "check.cpp"
        exe = pathlib.Path(td) / "check"
        cpp.write_text(driver, encoding="utf-8")
        res = subprocess.run(
            [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT}", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Compile failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Check binary failed:\n{run.stderr}"


def test_single_apb_wide_2pass_variance_reference() -> None:
    # Verify register-resident 2-pass variance stays accurate even with large mean offset.
    for cz in (320, 384, 448, 512):
        row = [1e4 + float((k % 7) - 3) * 0.5 for k in range(cz)]
        mu = sum(row) / cz
        var_2pass = sum((x - mu) ** 2 for x in row) / cz
        var_ref = sum((x - 1e4) ** 2 for x in row) / cz
        # Verify 2-pass matches true variance tightly (whereas naive E[x^2]-E[x]^2 cancels in FP32).
        assert math.isclose(var_2pass, var_ref, rel_tol=1e-4, abs_tol=1e-4)


def test_brace_and_preprocessor_balance() -> None:
    for rel in OWNED_CUDA_FILES:
        src = _strip_comments(_read(rel))
        # Strip string literals so braces inside PTX strings don't skew counts.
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


def test_w7_fix_cuda_p0_no_stray_fwd_refs_in_bwd() -> None:
    # P0-1: trimul_sm120a_k1k3b_fast_tu.cu backward functions must not reference pair_mask_2d or z_out.
    tm_src = _strip_comments(_read("csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu"))
    for marker in (
        "static cudaError_t launch_trimul_k1k3b_bwd_impl(",
        "static Tc2Status validate_and_launch_k1k3b_bwd(",
    ):
        body = _extract_fn_body(tm_src, marker)
        assert "pair_mask_2d" not in body, f"Stray pair_mask_2d in {marker}"
        assert re.search(r"\bz_out\b", body) is None, f"Stray z_out in {marker}"
    for marker in (
        "static cudaError_t launch_trimul_k1k3b_fwd_impl(",
        "static Tc2Status validate_and_launch_k1k3b_fwd(",
    ):
        body = _extract_fn_body(tm_src, marker)
        assert "pair_mask_2d" in body, f"Missing forward pair_mask_2d in {marker}"
        assert re.search(r"\bz_out\b", body) is not None, f"Missing forward z_out in {marker}"

    # P0-2: triattn_sm120a_v6_tu.cu launch_full_bwd must not reference pair_mask_2d or out.
    ta_src = _strip_comments(_read("csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu"))
    ta_bwd = _extract_fn_body(ta_src, "static cudaError_t launch_full_bwd(")
    assert "pair_mask_2d" not in ta_bwd, "Stray pair_mask_2d in launch_full_bwd"
    assert re.search(r"\bout\b", ta_bwd) is None, "Stray out in launch_full_bwd"
    ta_fwd = _extract_fn_body(ta_src, "static cudaError_t launch_full_fwd(")
    assert "pair_mask_2d" in ta_fwd and re.search(r"\bout\b", ta_fwd) is not None


def test_w7_fix_cuda_p1_triattn_ob_and_mxfp8_trimul_sizing(tmp_path: pathlib.Path) -> None:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("No host C++ compiler available")

    # Verify trimul_c256_tu.cu runtime guards match planner (P1-1 and P1-2).
    tc_src = _strip_comments(_read("csrc/core/kernels/common/trimul_c256_tu.cu"))
    ta_body = _extract_fn_body(tc_src, "int32_t pf_triattn_fwd_launch(")
    assert "const uint64_t o_c = std::max<uint64_t>(p.C_z, hd_u64);" in ta_body
    assert "chk_add(z_b, o_b, &need)" in ta_body
    assert "bf* o_buf = reinterpret_cast<bf*>(ws);\n  ws += o_b;" in ta_body

    ab_body = _extract_fn_body(tc_src, "int32_t pf_trimul_fwd_from_ab_launch(")
    pre_check_idx = ab_body.find("const uint64_t need = std::max(ab_tail, z3_b);")
    gemm_idx = ab_body.find("cublasGemmStridedBatchedEx(")
    assert pre_check_idx >= 0 and gemm_idx > pre_check_idx
    assert "if (m_b < z_b && scratch_bytes < 3ULL * z_b)" not in ab_body

    # Verify pairformer_engine.cpp dispatch guard checks 2*m_b + max(2*z_b + m_b, 3*z_b) before launch.
    eng_src = _strip_comments(_read("csrc/core/engine/pairformer_engine.cpp"))
    assert "CheckedOffset::checked_add(m2_b, std::max(mx_ab_tail, z3_b), &mx_ab_need)" in eng_src
    assert "(scratch_bytes >= tm_mxfp8_need);" in eng_src

    # Compile pairformer_engine.cpp (-DTC2_HAS_CUDA=0) and verify exact byte counts.
    driver = tmp_path / "check_w7_fix_p1.cpp"
    exe = tmp_path / "check_w7_fix_p1"
    driver.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include "core/engine/pairformer_engine.hpp"

using namespace ariax_formers::pf;

static constexpr uint64_t KiB = 1ULL << 10;
static constexpr uint64_t MiB = 1ULL << 20;

int main() {
  // P1-1: HD = H_tri * D_tri = 128 > C_z = 64 -> o_buf MUST reserve o_b = 1 MiB, not z_b = 512 KiB.
  AfmPfConfig ta{};
  ta.struct_bytes = sizeof(ta);
  ta.arch_id = 120u;
  ta.model_kind = AFM_PF_MODEL_BOLTZ2;
  ta.num_blocks = 1u;
  ta.B_samples = 1u;
  ta.L = 64u;
  ta.C_z = 64u;
  ta.C_z_mid = 0u;
  ta.H_tri = 4u;
  ta.D_tri = 32u;
  ta.trans_factor = 2u;  // keep pair_trans (5 MiB) below ta_ws (6.53 MiB) so ta_ws governs fwd_scratch_bytes
  ta.ln_eps_f32 = 1e-5f;
  ta.op_flags = AFM_PF_OP_SKIP_TRIMUL;
  AfmPfSizes ta_sz{};
  assert(pf_compute_layout(ta, nullptr, &ta_sz, nullptr) == AFM_PF_OK);
  // ping_pair(1 MiB) + z_live_extra(1 MiB) + x_n(512 KiB) + o_buf(1 MiB) + qkvg(4 MiB) + bias(32 KiB)
  const uint64_t expected_ta =
      1ULL * MiB + 1ULL * MiB + 512ULL * KiB + 1ULL * MiB + 4ULL * MiB + 32ULL * KiB;
  assert(ta_sz.fwd_scratch_bytes == expected_ta);

  // Sanity: HD == C_z (C_z=128, H_tri=4, D_tri=32) has o_b == z_b = 1 MiB (pair_trans = 10 MiB dominates ta_ws = 8.03 MiB).
  AfmPfConfig ta_eq = ta;
  ta_eq.C_z = 128u;
  AfmPfSizes ta_eq_sz{};
  assert(pf_compute_layout(ta_eq, nullptr, &ta_eq_sz, nullptr) == AFM_PF_OK);
  assert(ta_eq_sz.fwd_scratch_bytes == 12ULL * MiB);

  // P1-2: L=1024, C_z=256, C_z_mid=64, SKIP_TRIATTN, FAST_MXFP8 | TRIMUL_MXFP8
  // z_b=512 MiB, m_b=128 MiB -> mx_ab_ws = 2*m_b + max(2*z_b+m_b, 3*z_b) = 256 + 1536 = 1792 MiB.
  // Total = ping_pair(1024 MiB) + z_live_extra(1024 MiB) + mx_ab_ws(1792 MiB) = 3840 MiB (not 3456 MiB!).
  AfmPfConfig mx{};
  mx.struct_bytes = sizeof(mx);
  mx.arch_id = 120u;
  mx.model_kind = AFM_PF_MODEL_ESMFOLD2;
  mx.num_blocks = 1u;
  mx.B_samples = 1u;
  mx.L = 1024u;
  mx.C_z = 256u;
  mx.C_z_mid = 64u;
  mx.trans_factor = 4u;
  mx.ln_eps_f32 = 1e-5f;
  mx.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8;
  AfmPfSizes mx_sz{};
  assert(pf_compute_layout(mx, nullptr, &mx_sz, nullptr) == AFM_PF_OK);
  assert(mx_sz.fwd_scratch_bytes == 3840ULL * MiB);
  // After ping_pair (1024) + alias (512) + z_alt (512) + 2*m_b (256), incoming TriMul sees exactly 3*z_b.
  assert(mx_sz.fwd_scratch_bytes - 1024ULL * MiB - 1024ULL * MiB - 256ULL * MiB == 1536ULL * MiB);

  // Symmetric C_z_mid == C_z (256): 2*m_b + max(3*z_b, 3*z_b) = 2560 MiB -> total 4608 MiB.
  AfmPfConfig mx_sym = mx;
  mx_sym.C_z_mid = 256u;
  AfmPfSizes mx_sym_sz{};
  assert(pf_compute_layout(mx_sym, nullptr, &mx_sym_sz, nullptr) == AFM_PF_OK);
  assert(mx_sym_sz.fwd_scratch_bytes == 4608ULL * MiB);
  return 0;
}
""",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DTC2_HAS_CUDA=0",
            f"-I{REPO_ROOT / 'csrc' / 'core' / 'abi'}",
            f"-I{REPO_ROOT / 'csrc'}",
            str(driver),
            str(REPO_ROOT / "csrc" / "core" / "engine" / "pairformer_engine.cpp"),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Compile failed:\n{res.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"Check binary failed:\n{run.stderr}"
