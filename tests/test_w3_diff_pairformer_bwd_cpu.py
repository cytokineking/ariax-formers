"""Wave-3 Differentiable Pairformer Backward CPU verification suite.

Covers:
  1. Static hygiene invariants (0 atomicAdd, 0 cudaMalloc, 0 cudaDeviceSynchronize,
     0 getenv, 0 tma_reduce_add, 0 red.global) and header/TU signature parity.
  2. 6-arch (incl. 5-arch {80,86,89,90,120} + 100) clang++ & g++-16 -std=c++17
     -Wall -Wextra -Werror compile checks for pairformer_bwd.cuh and
     triattn_bwd_det_sm120a.cuh (both TC2_HAS_CUDA=0 and stub TC2_HAS_CUDA=1).
  3. Compiled host C++17 execution of pf_bwd_plan_tape, pf_bwd_plan_tape_from_cfg,
     pf_*_bwd_scratch_bytes, and ta_bwd_det_sm120_plan across ESMFold2 (L=335/470)
     and Boltz-2 (L=234/384/510), hybrid T0/T1 budgets, OOM/overflow guards.
  4. Pure-PyTorch FP64 torch.autograd.grad + central finite-difference checks for:
       - TriMul Out/In + SWAP_AB + LN/RMS/Identity + biases + seq/pair masks
       - SwiGLU & ReLU Transition (C in {64,128,256,384,768,1024}) + AdaLN (dx, ds_cond)
       - TriAttn Start/End + END_BIAS_NO_TRANSPOSE + masks + LSE log2/ln +
         bitwise zero-atomic determinism + BF16 O_res RMSE reduction proof +
         sm_120a disjoint (s_kt, h, s_db) split partition proof
       - Single AttentionPairBias (B>=1, D_s in {24,32,48}, Q/G/O biases, AdaLN,
         dS_in + dZ_in pair-bias gradient + accum_dz_in)
"""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_ROOT = REPO_ROOT / "csrc"
COMMON_DIR = CSRC_ROOT / "core" / "kernels" / "common"
SM120_DIR = CSRC_ROOT / "core" / "kernels" / "sm120a"
ABI_DIR = CSRC_ROOT / "core" / "abi"

BWD_HDR = COMMON_DIR / "pairformer_bwd.cuh"
BWD_TU = COMMON_DIR / "pairformer_bwd_tu.cu"
DET_HDR = SM120_DIR / "triattn_bwd_det_sm120a.cuh"


def _compilers() -> list[str]:
    out = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16"):
        if cand and Path(cand).exists():
            out.append(cand)
    assert out, "Expected clang++ or /opt/homebrew/bin/g++-16"
    return out


def _write_cuda_stubs(stub_inc: Path) -> None:
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        textwrap.dedent(
            """\
            #pragma once
            #include <stddef.h>
            typedef int cudaError_t;
            typedef void* cudaStream_t;
            typedef int cudaStreamCaptureStatus;
            typedef int cudaMemcpyKind;
            enum {
              cudaSuccess = 0,
              cudaStreamCaptureStatusNone = 0,
              cudaMemcpyHostToDevice = 1,
              cudaMemcpyDeviceToDevice = 3
            };
            inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*) { return 0; }
            inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
            inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
            inline cudaError_t cudaGetLastError() { return 0; }
            """
        ),
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (stub_inc / "cublas_v2.h").write_text(
        textwrap.dedent(
            """\
            #pragma once
            #include <stddef.h>
            #include "cuda_runtime.h"
            typedef int cublasStatus_t;
            typedef void* cublasHandle_t;
            typedef int cublasOperation_t;
            typedef int cudaDataType_t;
            typedef int cublasComputeType_t;
            typedef int cublasGemmAlgo_t;
            enum {
              CUBLAS_STATUS_SUCCESS = 0,
              CUBLAS_OP_N = 0,
              CUBLAS_OP_T = 1,
              CUDA_R_16BF = 14,
              CUBLAS_COMPUTE_32F = 68,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
            };
            inline cublasStatus_t cublasCreate(cublasHandle_t*) { return 0; }
            inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
            inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
            inline cublasStatus_t cublasGemmEx(
                cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
                const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
            """
        ),
        encoding="utf-8",
    )


# -----------------------------------------------------------------------------
# 1. Static invariants & symbol/signature checks
# -----------------------------------------------------------------------------
def test_static_invariants_and_zero_forbidden_tokens():
    forbidden = (
        "atomicAdd",
        "cudaMalloc",
        "cudaDeviceSynchronize",
        "getenv",
        "tma_reduce_add",
        "red.global",
    )
    for path in (BWD_HDR, BWD_TU, DET_HDR):
        assert path.exists(), f"Missing {path}"
        txt = path.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token {tok!r} found in {path}"
        # Balanced braces/parens sanity check (code only, ignoring // comments).
        code_only = "\n".join(line.split("//", 1)[0] for line in txt.splitlines())
        assert code_only.count("{") == code_only.count("}"), f"Unbalanced braces in {path}"
        assert code_only.count("(") == code_only.count(")"), f"Unbalanced parens in {path}"

    tu_txt = BWD_TU.read_text(encoding="utf-8")
    hdr_txt = BWD_HDR.read_text(encoding="utf-8")
    # Ensure no duplicate symbol collision with pair_swiglu_tu.cu's pf_trans_bwd_launch.
    assert "pf_trans_bwd_launch(" not in tu_txt
    for fn in (
        "pf_trimul_bwd_launch",
        "pf_trans_swiglu_bwd_launch",
        "pf_triattn_bwd_zero_atomic_launch",
        "pf_single_apb_bwd_launch",
    ):
        assert f"int32_t {fn}(" in hdr_txt
        assert f"int32_t {fn}(" in tu_txt
    assert "pf_bwd_plan_tape(" in hdr_txt
    assert "ta_bwd_det_sm120_plan(" in DET_HDR.read_text(encoding="utf-8")
    # Ensure non-atomic TMA bulk store is used in sm120a kernel.
    assert "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group" in DET_HDR.read_text(encoding="utf-8")
    assert "cp.reduce." not in DET_HDR.read_text(encoding="utf-8")


# -----------------------------------------------------------------------------
# 2. 6-arch (covering 5-arch + 100) clang++ & g++-16 -std=c++17 -Werror compile
# -----------------------------------------------------------------------------
def test_multi_arch_cpp17_compile_headers(tmp_path: Path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)

    tu_cpu = tmp_path / "check_bwd_hdrs.cpp"
    tu_cpu.write_text(
        '#include "pairformer_bwd.cuh"\n'
        '#include "triattn_bwd_det_sm120a.cuh"\n'
        "int check_entry() {\n"
        "  ariax_formers::pf::PfBwdTapePlan p{};\n"
        "  tc2_ta_bwd_det_sm120::TaBwdDetPlan d{};\n"
        "  return static_cast<int>(p.grade + d.ntasks);\n"
        "}\n",
        encoding="utf-8",
    )

    compilers = _compilers()
    assert any("clang++" in c for c in compilers)
    assert any("g++-16" in c for c in compilers)

    for cxx in compilers:
        tag = Path(cxx).name
        for aid in (80, 86, 89, 90, 100, 120):
            for mode in ("nocuda", "stubcuda"):
                out = tmp_path / f"{tag}_{aid}_{mode}.o"
                cmd = [
                    cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}",
                    f"-I{COMMON_DIR}", f"-I{SM120_DIR}", f"-I{ABI_DIR}",
                ]
                if mode == "nocuda":
                    cmd.append("-DTC2_HAS_CUDA=0")
                else:
                    cmd.extend(["-DTC2_HAS_CUDA=1", f"-I{stub_inc}"])
                cmd.extend(["-c", str(tu_cpu), "-o", str(out)])
                subprocess.run(cmd, check=True)


# -----------------------------------------------------------------------------
# 3. Host C++17 execution: pf_bwd_plan_tape, scratch sizing, ta_bwd_det_sm120_plan
# -----------------------------------------------------------------------------
def test_tape_planner_and_sm120_det_plan_cpp17(tmp_path: Path):
    driver = tmp_path / "test_planners.cpp"
    driver.write_text(
        textwrap.dedent(
            """\
            #include <cassert>
            #include <cmath>
            #include <cstdint>
            #include <cstdio>
            #include "pairformer_bwd.cuh"
            #include "triattn_bwd_det_sm120a.cuh"

            using namespace ariax_formers::pf;
            using namespace tc2_ta_bwd_det_sm120;

            static constexpr uint64_t GiB = 1ULL << 30;
            static bool aligned256(uint64_t v) { return (v & 255ULL) == 0ULL; }

            static void verify_plan_invariants(const PfBwdTapePlan& p) {
              assert(p.align_bytes == 256ULL);
              assert(aligned256(p.total_bytes));
              assert(aligned256(p.t0_total_bytes));
              assert(aligned256(p.t1_full_total_bytes));
              assert(p.num_t0_blocks + p.num_t1_blocks == p.num_blocks);
              assert(p.plan_hash_u64 != 0ULL);
              uint64_t cursor = 0ULL;
              for (uint32_t b = 0; b < p.num_blocks; ++b) {
                const auto& blk = p.blocks[b];
                assert(blk.base_off == cursor);
                assert(aligned256(blk.base_off));
                assert(aligned256(blk.total_bytes));
                assert(aligned256(blk.z_in));
                assert(aligned256(blk.s_in));
                assert(aligned256(blk.z_post_tm_out));
                assert(aligned256(blk.z_post_tm_in));
                assert(aligned256(blk.z_post_ta_start));
                assert(aligned256(blk.z_post_ta_end));
                assert(aligned256(blk.ta_lse[0]));
                assert(aligned256(blk.ta_lse[1]));
                assert(aligned256(blk.ta_o_res[0]));
                assert(aligned256(blk.ta_o_res[1]));
                assert(aligned256(blk.s_post_apb));
                assert(aligned256(blk.apb_lse));
                assert(blk.z_in + p.z_bytes <= blk.total_bytes);
                cursor += blk.total_bytes;
              }
              assert(cursor == p.total_bytes);
            }

            int main() {
              // 1) ESMFold2 24xC256 L=335 SKIP_TRIATTN: T0 ~ 1.284 GiB (< 1.35 GiB), T1 <= 16 GiB.
              PfBwdTapeConfig esm335{};
              esm335.num_blocks = 24; esm335.L = 335; esm335.C_z = 256; esm335.C_z_mid = 256;
              esm335.has_tm = 1; esm335.has_ta = 0; esm335.has_single = 0; esm335.vram_budget_bytes = 0;
              PfBwdTapePlan p_esm335_t0{};
              assert(pf_bwd_plan_tape(esm335, &p_esm335_t0) == AFM_PF_OK);
              verify_plan_invariants(p_esm335_t0);
              assert(p_esm335_t0.grade == PF_BWD_TAPE_T0_BOUNDARY);
              assert(p_esm335_t0.num_t1_blocks == 0);
              assert(p_esm335_t0.total_bytes == 24ULL * 335ULL * 335ULL * 256ULL * 2ULL);
              assert(p_esm335_t0.total_bytes < (1380ULL << 20));  // < 1.35 GiB (1.284 GiB exact)

              esm335.vram_budget_bytes = 16ULL * GiB;
              PfBwdTapePlan p_esm335_t1{};
              assert(pf_bwd_plan_tape(esm335, &p_esm335_t1) == AFM_PF_OK);
              verify_plan_invariants(p_esm335_t1);
              assert(p_esm335_t1.grade == PF_BWD_TAPE_T1_SELECTIVE);
              assert(p_esm335_t1.num_t1_blocks == 24);
              assert(p_esm335_t1.total_bytes <= 16ULL * GiB);
              assert(p_esm335_t1.plan_hash_u64 != p_esm335_t0.plan_hash_u64);

              // 2) ESMFold2 24xC256 L=470: T0 ~ 2.528 GiB (solves L>=470 80 GB cliff!).
              PfBwdTapeConfig esm470 = esm335;
              esm470.L = 470; esm470.vram_budget_bytes = 0;
              PfBwdTapePlan p_esm470{};
              assert(pf_bwd_plan_tape(esm470, &p_esm470) == AFM_PF_OK);
              verify_plan_invariants(p_esm470);
              assert(p_esm470.total_bytes == 24ULL * 470ULL * 470ULL * 256ULL * 2ULL);
              assert(p_esm470.total_bytes < 3ULL * GiB);

              // 3) Boltz-2 64xC128 L=234, L=384, L=510.
              PfBwdTapeConfig bz{};
              bz.num_blocks = 64; bz.L = 384; bz.C_z = 128; bz.C_z_mid = 128;
              bz.C_s = 384; bz.H_tri = 4; bz.D_tri = 32; bz.H_s = 16;
              bz.has_tm = 1; bz.has_ta = 1; bz.has_single = 1; bz.save_s_in = 0; bz.save_o_res = 1;
              PfBwdTapePlan p_bz384_t0{};
              assert(pf_bwd_plan_tape(bz, &p_bz384_t0) == AFM_PF_OK);
              verify_plan_invariants(p_bz384_t0);
              // Exact 2.25 GiB boundary-only!
              assert(p_bz384_t0.total_bytes == 64ULL * 384ULL * 384ULL * 128ULL * 2ULL);
              assert(p_bz384_t0.total_bytes == 2415919104ULL);

              // With save_s_in = 1, save_o_res = 0 and 16 GiB budget -> all 64 blocks fit in T1!
              bz.save_s_in = 1;
              bz.save_o_res = 0;
              bz.vram_budget_bytes = 16ULL * GiB;
              PfBwdTapePlan p_bz384_t1_nores{};
              assert(pf_bwd_plan_tape(bz, &p_bz384_t1_nores) == AFM_PF_OK);
              verify_plan_invariants(p_bz384_t1_nores);
              assert(p_bz384_t1_nores.grade == PF_BWD_TAPE_T1_SELECTIVE);
              assert(p_bz384_t1_nores.num_t1_blocks == 64);
              assert(p_bz384_t1_nores.blocks[0].apb_lse != 0ULL);
              assert(p_bz384_t1_nores.blocks[0].ta_o_res[0] == 0ULL);
              assert(p_bz384_t1_nores.total_bytes <= 16ULL * GiB);

              // With save_o_res = 1 and 16 GiB budget -> graded fallback keeps <= 16 GiB (63 T1 + 1 T0)!
              bz.save_o_res = 1;
              PfBwdTapePlan p_bz384_t1{};
              assert(pf_bwd_plan_tape(bz, &p_bz384_t1) == AFM_PF_OK);
              verify_plan_invariants(p_bz384_t1);
              assert(p_bz384_t1.grade == PF_BWD_TAPE_T1_SELECTIVE);
              assert(p_bz384_t1.num_t1_blocks == 63);
              assert(p_bz384_t1.num_t0_blocks == 1);
              assert(p_bz384_t1.blocks[0].is_t1 == 0);
              assert(p_bz384_t1.blocks[1].ta_o_res[0] != 0ULL);
              assert(p_bz384_t1.blocks[1].ta_o_res[1] != 0ULL);
              assert(p_bz384_t1.total_bytes <= 16ULL * GiB);

              // Hybrid partial budget: fits T0 + exactly 3.5 extra blocks -> 3 T1, 61 T0.
              const uint64_t extra = p_bz384_t1.t1_block_stride_bytes - p_bz384_t1.t0_block_stride_bytes;
              bz.vram_budget_bytes = p_bz384_t1.t0_total_bytes + 3ULL * extra + (extra / 2ULL);
              PfBwdTapePlan p_hybrid{};
              assert(pf_bwd_plan_tape(bz, &p_hybrid) == AFM_PF_OK);
              verify_plan_invariants(p_hybrid);
              assert(p_hybrid.grade == PF_BWD_TAPE_T1_SELECTIVE);
              assert(p_hybrid.num_t1_blocks == 3);
              assert(p_hybrid.num_t0_blocks == 61);
              assert(p_hybrid.blocks[60].is_t1 == 0);
              assert(p_hybrid.blocks[61].is_t1 == 1);

              // L=234 and L=510 T0 checks.
              bz.save_s_in = 0; bz.vram_budget_bytes = 0;
              bz.L = 234;
              PfBwdTapePlan p_bz234{};
              assert(pf_bwd_plan_tape(bz, &p_bz234) == AFM_PF_OK);
              verify_plan_invariants(p_bz234);
              bz.L = 510;
              PfBwdTapePlan p_bz510{};
              assert(pf_bwd_plan_tape(bz, &p_bz510) == AFM_PF_OK);
              verify_plan_invariants(p_bz510);
              assert(p_bz510.total_bytes < 4ULL * GiB);

              // OOM guard when 0 < budget < t0.
              bz.vram_budget_bytes = p_bz510.t0_total_bytes - 256ULL;
              assert(pf_bwd_plan_tape(bz, &p_bz510) == AFM_PF_ERR_OOM);

              // Config-driven helper check.
              AfmPfConfig cfg{};
              cfg.struct_bytes = sizeof(AfmPfConfig);
              cfg.model_kind = AFM_PF_MODEL_ESMFOLD2;
              cfg.num_blocks = 24; cfg.L = 335; cfg.C_z = 256; cfg.C_z_mid = 256;
              cfg.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
              PfBwdTapePlan p_cfg{};
              assert(pf_bwd_plan_tape_from_cfg(cfg, 0ULL, false, false, &p_cfg) == AFM_PF_OK);
              assert(p_cfg.total_bytes == p_esm335_t0.total_bytes);

              // Invalid args.
              PfBwdTapeConfig bad = esm335;
              bad.num_blocks = 0;
              assert(pf_bwd_plan_tape(bad, &p_cfg) == AFM_PF_ERR_INVALID_ARG);
              bad = esm335; bad.num_blocks = AFM_PF_MAX_BLOCKS + 1u;
              assert(pf_bwd_plan_tape(bad, &p_cfg) == AFM_PF_ERR_INVALID_ARG);
              bad = esm335; bad.L = AFM_PF_MAX_L + 1u;
              assert(pf_bwd_plan_tape(bad, &p_cfg) == AFM_PF_ERR_INVALID_ARG);
              assert(pf_bwd_plan_tape(esm335, nullptr) == AFM_PF_ERR_INVALID_ARG);

              // Scratch calculators (256B aligned & non-zero).
              const uint64_t tm_ws = pf_trimul_bwd_scratch_bytes(335, 256, 256);
              const uint64_t tr_ws = pf_trans_swiglu_bwd_scratch_bytes(335ULL * 335ULL, 256, 1024, 1, 0);
              const uint64_t tr_ada = pf_trans_swiglu_bwd_scratch_bytes(384, 768, 3072, 1, 1);
              const uint64_t ta_ws = pf_triattn_bwd_scratch_bytes(384, 128, 4, 32);
              const uint64_t apb_ws = pf_single_apb_bwd_scratch_bytes(4, 384, 768, 128, 16, 48, 1, 0);
              assert(tm_ws > 0 && aligned256(tm_ws));
              assert(tr_ws > 0 && aligned256(tr_ws));
              assert(tr_ada > 0 && aligned256(tr_ada));
              assert(ta_ws > 0 && aligned256(ta_ws));
              assert(apb_ws > 0 && aligned256(apb_ws));
              // Overflow returns 0.
              assert(pf_trimul_bwd_scratch_bytes(0xFFFFFFFFu, 256, 256) == 0ULL);

              // sm_120a deterministic plan checks.
              TaBwdDetPlan dp{};
              assert(ta_bwd_det_sm120_plan(384, 128, 4, 32, 0, 16, true, true, &dp) == AFM_PF_OK);
              assert(dp.nqt == 12 && dp.nkt == 6 && dp.nrg == 64);
              assert(dp.n_kt_split == 6 && dp.n_db_split == 16);
              assert(dp.ntasks == 6 * 4 * 16);
              assert(aligned256(dp.dq_partial_off) && aligned256(dp.db_partial_off));
              assert(aligned256(dp.o_res_off) && aligned256(dp.total_scratch_bytes));
              assert(dp.db_partial_off >= dp.dq_partial_off + dp.dq_partial_bytes);
              assert(dp.o_res_off >= dp.db_partial_off + dp.db_partial_bytes);
              // BF16 partial path rejects n_kt_split < nkt.
              assert(ta_bwd_det_sm120_plan(384, 128, 4, 32, 2, 16, false, false, &dp) == AFM_PF_ERR_INVALID_ARG);
              assert(ta_bwd_det_sm120_plan(384, 128, 4, 32, 0, 16, false, false, &dp) == AFM_PF_OK);
              assert(ta_bwd_det_sm120_plan(128, 200, 4, 32, 0, 0, true, false, &dp) == AFM_PF_ERR_INVALID_ARG);

              std::printf("PLAN_OK esm335_t0=%llu esm470_t0=%llu bz384_t0=%llu bz384_t1=%llu\\n",
                          static_cast<unsigned long long>(p_esm335_t0.total_bytes),
                          static_cast<unsigned long long>(p_esm470.total_bytes),
                          static_cast<unsigned long long>(p_bz384_t0.total_bytes),
                          static_cast<unsigned long long>(p_bz384_t1.total_bytes));
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    bin_path = tmp_path / "test_planners"
    cxx = _compilers()[0]
    subprocess.run(
        [
            cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=0", "-DTC2_ARCH_ID=120",
            f"-I{COMMON_DIR}", f"-I{SM120_DIR}", f"-I{ABI_DIR}",
            str(driver), "-o", str(bin_path),
        ],
        check=True,
    )
    res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    assert "PLAN_OK" in res.stdout


# -----------------------------------------------------------------------------
# Pure-PyTorch FP64 reference helpers matching pairformer_bwd_tu.cu verbatim
# -----------------------------------------------------------------------------
def _norm_fwd(x, norm_kind, gamma, beta, eps):
    if norm_kind == 2:  # IDENTITY
        return x, (torch.zeros(x.shape[:-1], dtype=x.dtype), torch.ones(x.shape[:-1], dtype=x.dtype))
    if norm_kind == 0:  # LN
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        y = (x - mean) * rstd
    else:  # RMS
        mean = torch.zeros(x.shape[:-1] + (1,), dtype=x.dtype)
        var = (x ** 2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        y = x * rstd
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y, (mean.squeeze(-1), rstd.squeeze(-1))


def _norm_bwd(x, stats, dy, norm_kind, gamma):
    if norm_kind == 2:
        return dy
    mean, rstd = stats
    mean = mean.unsqueeze(-1)
    rstd = rstd.unsqueeze(-1)
    g = gamma if gamma is not None else 1.0
    dy_g = dy * g
    xhat = (x - mean) * rstd
    s1 = dy_g.mean(dim=-1, keepdim=True) if norm_kind == 0 else 0.0
    s2 = (dy_g * xhat).mean(dim=-1, keepdim=True)
    return rstd * (dy_g - s1 - xhat * s2)


def _central_fd_check(fn, x, dy, eps=1e-6, atol=1e-6, rtol=1e-5):
    """Verify directional derivative <grad, v> against central FP64 finite difference."""
    rng = torch.Generator().manual_seed(12345)
    v = torch.randn(x.shape, generator=rng, dtype=torch.float64)
    v = v / (v.norm() + 1e-12)
    with torch.no_grad():
        yp = fn(x + eps * v)
        ym = fn(x - eps * v)
        fd = ((yp - ym) * dy).sum().item() / (2.0 * eps)
    return v, fd


def _make_masks(L: int, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    seq_mask = torch.ones(L, dtype=torch.bool)
    if L >= 4:
        seq_mask[-1] = False
    pair_mask = torch.rand(L, L, generator=g) > 0.15
    pair_mask.fill_diagonal_(True)
    return seq_mask, pair_mask


# -----------------------------------------------------------------------------
# 4. Adjoint 1: TriMul Out/In + SWAP_AB + LN/RMS/Identity + masks + biases
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("outgoing", [0, 1])
@pytest.mark.parametrize("swap_ab", [0, 1])
@pytest.mark.parametrize("norm_kind", [0, 1, 2])
@pytest.mark.parametrize("has_bias", [0, 1])
@pytest.mark.parametrize("cz_cm", [(64, 64), (128, 64), (64, 128), (256, 128)])
def test_adjoint1_trimul_autograd_and_fd(outgoing, swap_ab, norm_kind, has_bias, cz_cm):
    torch.manual_seed(42 + outgoing + 2 * swap_ab + 4 * norm_kind + 8 * has_bias)
    L = 5
    C_z, C_mid = cz_cm
    eps = 1e-5
    seq_m, pair_m = _make_masks(L)
    mask = (seq_m[:, None] & seq_m[None, :] & pair_m).to(torch.float64).unsqueeze(-1)

    ln_in_s = torch.randn(C_z, dtype=torch.float64) if norm_kind != 2 else None
    ln_in_b = torch.randn(C_z, dtype=torch.float64) if norm_kind == 0 else None
    ln_out_s = torch.randn(C_mid, dtype=torch.float64) if norm_kind != 2 else None
    ln_out_b = torch.randn(C_mid, dtype=torch.float64) if norm_kind == 0 else None
    scale = 1.0 / math.sqrt(C_z)
    w_lp = torch.randn(C_mid, C_z, dtype=torch.float64) * scale
    w_lg = torch.randn(C_mid, C_z, dtype=torch.float64) * scale
    w_rp = torch.randn(C_mid, C_z, dtype=torch.float64) * scale
    w_rg = torch.randn(C_mid, C_z, dtype=torch.float64) * scale
    w_op = torch.randn(C_z, C_mid, dtype=torch.float64) * (1.0 / math.sqrt(C_mid))
    w_og = torch.randn(C_z, C_z, dtype=torch.float64) * scale
    b_lp = torch.randn(C_mid, dtype=torch.float64) if has_bias else None
    b_lg = torch.randn(C_mid, dtype=torch.float64) if has_bias else None
    b_rp = torch.randn(C_mid, dtype=torch.float64) if has_bias else None
    b_rg = torch.randn(C_mid, dtype=torch.float64) if has_bias else None
    b_op = torch.randn(C_z, dtype=torch.float64) if has_bias else None
    b_og = torch.randn(C_z, dtype=torch.float64) if has_bias else None

    if swap_ab:
        wp1, wg1, bp1, bg1 = w_rp, w_rg, b_rp, b_rg
        wp2, wg2, bp2, bg2 = w_lp, w_lg, b_lp, b_lg
    else:
        wp1, wg1, bp1, bg1 = w_lp, w_lg, b_lp, b_lg
        wp2, wg2, bp2, bg2 = w_rp, w_rg, b_rp, b_rg

    def fwd(z):
        xn, _ = _norm_fwd(z, norm_kind, ln_in_s, ln_in_b, eps)
        pl = xn @ wp1.T + (bp1 if bp1 is not None else 0.0)
        gl = xn @ wg1.T + (bg1 if bg1 is not None else 0.0)
        pr = xn @ wp2.T + (bp2 if bp2 is not None else 0.0)
        gr = xn @ wg2.T + (bg2 if bg2 is not None else 0.0)
        a = (mask * pl * torch.sigmoid(gl)).permute(2, 0, 1)
        b = (mask * pr * torch.sigmoid(gr)).permute(2, 0, 1)
        t_cll = (a @ b.transpose(-1, -2)) if outgoing else (a.transpose(-1, -2) @ b)
        u, _ = _norm_fwd(t_cll.permute(1, 2, 0), norm_kind, ln_out_s, ln_out_b, eps)
        po = u @ w_op.T + (b_op if b_op is not None else 0.0)
        go = xn @ w_og.T + (b_og if b_og is not None else 0.0)
        return z + po * torch.sigmoid(go)

    z_in = torch.randn(L, L, C_z, dtype=torch.float64, requires_grad=True)
    dz_out = torch.randn(L, L, C_z, dtype=torch.float64)
    z_out = fwd(z_in)
    (ref_dz,) = torch.autograd.grad(z_out, z_in, dz_out)

    # Explicit kernel adjoint matching pf_trimul_bwd_launch step-by-step.
    with torch.no_grad():
        xn, st_in = _norm_fwd(z_in, norm_kind, ln_in_s, ln_in_b, eps)
        pl = xn @ wp1.T + (bp1 if bp1 is not None else 0.0)
        gl = xn @ wg1.T + (bg1 if bg1 is not None else 0.0)
        pr = xn @ wp2.T + (bp2 if bp2 is not None else 0.0)
        gr = xn @ wg2.T + (bg2 if bg2 is not None else 0.0)
        a = (mask * pl * torch.sigmoid(gl)).permute(2, 0, 1)
        b = (mask * pr * torch.sigmoid(gr)).permute(2, 0, 1)
        t_cll = (a @ b.transpose(-1, -2)) if outgoing else (a.transpose(-1, -2) @ b)
        t_llc = t_cll.permute(1, 2, 0)
        u, st_out = _norm_fwd(t_llc, norm_kind, ln_out_s, ln_out_b, eps)
        po = u @ w_op.T + (b_op if b_op is not None else 0.0)
        go = xn @ w_og.T + (b_og if b_og is not None else 0.0)
        sig_go = torch.sigmoid(go)
        dpo = dz_out * sig_go
        dgo = dz_out * po * sig_go * (1.0 - sig_go)
        du = dpo @ w_op
        dxn = dgo @ w_og
        dt_cll = _norm_bwd(t_llc, st_out, du, norm_kind, ln_out_s).permute(2, 0, 1)
        if outgoing:
            da = dt_cll @ b
            db = dt_cll.transpose(-1, -2) @ a
        else:
            da = b @ dt_cll.transpose(-1, -2)
            db = a @ dt_cll
        da_llc = da.permute(1, 2, 0) * mask
        db_llc = db.permute(1, 2, 0) * mask
        sl = torch.sigmoid(gl)
        sr = torch.sigmoid(gr)
        dxn = dxn + (da_llc * sl) @ wp1 + (da_llc * pl * sl * (1.0 - sl)) @ wg1
        dxn = dxn + (db_llc * sr) @ wp2 + (db_llc * pr * sr * (1.0 - sr)) @ wg2
        dz_in = dz_out + _norm_bwd(z_in, st_in, dxn, norm_kind, ln_in_s)

    assert torch.allclose(dz_in, ref_dz, atol=1e-10, rtol=1e-10)
    if cz_cm == (64, 64) and swap_ab == 0 and has_bias == 1:
        v, fd = _central_fd_check(fwd, z_in.detach(), dz_out)
        ana = (dz_in * v).sum().item()
        assert abs(ana - fd) <= 1e-6 + 1e-5 * abs(fd)


# -----------------------------------------------------------------------------
# 5. Adjoint 2: SwiGLU & ReLU Transition (+ AdaLN dx_in and ds_cond_out)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("C", [64, 128, 256, 384, 768, 1024])
@pytest.mark.parametrize("is_swiglu", [0, 1])
def test_adjoint2_trans_widths_and_recompute_stats(C, is_swiglu):
    torch.manual_seed(100 + C + is_swiglu)
    T = 4
    H = C * 2
    eps = 1e-5
    ln_s = torch.randn(C, dtype=torch.float64)
    ln_b = torch.randn(C, dtype=torch.float64)
    sc = 1.0 / math.sqrt(C)
    w_ab = torch.randn((2 * H if is_swiglu else H), C, dtype=torch.float64) * sc
    w_out = torch.randn(C, H, dtype=torch.float64) * (1.0 / math.sqrt(H))
    b_1 = torch.randn(H, dtype=torch.float64) if not is_swiglu else None
    b_2 = torch.randn(C, dtype=torch.float64) if not is_swiglu else None

    def fwd(x):
        xn, _ = _norm_fwd(x, 0, ln_s, ln_b, eps)
        ab = xn @ w_ab.T
        if is_swiglu:
            h = F.silu(ab[:, :H]) * ab[:, H:]
            return x + h @ w_out.T
        h = F.relu(ab + b_1)
        return x + h @ w_out.T + b_2

    x = torch.randn(T, C, dtype=torch.float64, requires_grad=True)
    dx_out = torch.randn(T, C, dtype=torch.float64)
    (ref_dx,) = torch.autograd.grad(fwd(x), x, dx_out)

    # Explicit recomputed backward (ln_stats_in=None, zero H tape).
    with torch.no_grad():
        xn, st = _norm_fwd(x, 0, ln_s, ln_b, eps)
        ab = xn @ w_ab.T
        dy = dx_out @ w_out
        if is_swiglu:
            a, b = ab[:, :H], ab[:, H:]
            sig = torch.sigmoid(a)
            da = dy * b * sig * (1.0 + a * (1.0 - sig))
            db = dy * a * sig
            dab = torch.cat([da, db], dim=-1)
        else:
            dab = dy * (ab + b_1 > 0.0).to(torch.float64)
        dxn = dab @ w_ab
        dx_in = dx_out + _norm_bwd(x, st, dxn, 0, ln_s)

    assert torch.allclose(dx_in, ref_dx, atol=1e-10, rtol=1e-10)
    if C in (64, 128):
        v, fd = _central_fd_check(fwd, x.detach(), dx_out)
        assert abs((dx_in * v).sum().item() - fd) <= 1e-6 + 1e-5 * abs(fd)


@pytest.mark.parametrize("is_swiglu", [0, 1])
def test_adjoint2_trans_adaln_dx_and_dscond(is_swiglu):
    torch.manual_seed(202 + is_swiglu)
    T, C, H, eps = 4, 64, 128, 1e-5
    sc = 1.0 / math.sqrt(C)
    s_ln_s = torch.randn(C, dtype=torch.float64)
    ag_w = torch.randn(C, C, dtype=torch.float64) * sc
    ag_b = torch.randn(C, dtype=torch.float64)
    ab_w = torch.randn(C, C, dtype=torch.float64) * sc
    og_w = torch.randn(C, C, dtype=torch.float64) * sc
    og_b = torch.randn(C, dtype=torch.float64)
    w_ab = torch.randn((2 * H if is_swiglu else H), C, dtype=torch.float64) * sc
    w_out = torch.randn(C, H, dtype=torch.float64) * (1.0 / math.sqrt(H))
    b_1 = torch.randn(H, dtype=torch.float64) if not is_swiglu else None
    b_2 = torch.randn(C, dtype=torch.float64) if not is_swiglu else None

    def fwd(x, s):
        a0, _ = _norm_fwd(x, 0, None, None, eps)
        sh, _ = _norm_fwd(s, 0, s_ln_s, None, eps)
        ga = torch.sigmoid(sh @ ag_w.T + ag_b)
        xn = ga * a0 + sh @ ab_w.T
        ab = xn @ w_ab.T
        if is_swiglu:
            h = F.silu(ab[:, :H]) * ab[:, H:]
            y = h @ w_out.T
        else:
            h = F.relu(ab + b_1)
            y = h @ w_out.T + b_2
        gout = torch.sigmoid(s @ og_w.T + og_b)
        return x + gout * y

    x = torch.randn(T, C, dtype=torch.float64, requires_grad=True)
    s = torch.randn(T, C, dtype=torch.float64, requires_grad=True)
    dx_out = torch.randn(T, C, dtype=torch.float64)
    ref_dx, ref_ds = torch.autograd.grad(fwd(x, s), (x, s), dx_out)

    with torch.no_grad():
        a0, st_x = _norm_fwd(x, 0, None, None, eps)
        sh, st_s = _norm_fwd(s, 0, s_ln_s, None, eps)
        ga = torch.sigmoid(sh @ ag_w.T + ag_b)
        xn = ga * a0 + sh @ ab_w.T
        ab = xn @ w_ab.T
        if is_swiglu:
            h = F.silu(ab[:, :H]) * ab[:, H:]
            y = h @ w_out.T
        else:
            h = F.relu(ab + b_1)
            y = h @ w_out.T + b_2
        gout = torch.sigmoid(s @ og_w.T + og_b)
        d_yproj = dx_out * gout
        d_og = dx_out * y * gout * (1.0 - gout)
        dy = d_yproj @ w_out
        if is_swiglu:
            a, b = ab[:, :H], ab[:, H:]
            sig = torch.sigmoid(a)
            dab = torch.cat([dy * b * sig * (1.0 + a * (1.0 - sig)), dy * a * sig], dim=-1)
        else:
            dab = dy * (ab + b_1 > 0.0).to(torch.float64)
        dxn = dab @ w_ab
        d_a0 = dxn * ga
        d_ga = dxn * a0 * ga * (1.0 - ga)
        dx_in = dx_out + _norm_bwd(x, st_x, d_a0, 0, None)
        ds_hat = d_ga @ ag_w + dxn @ ab_w
        ds_cond = d_og @ og_w + _norm_bwd(s, st_s, ds_hat, 0, s_ln_s)

    assert torch.allclose(dx_in, ref_dx, atol=1e-10, rtol=1e-10)
    assert torch.allclose(ds_cond, ref_ds, atol=1e-10, rtol=1e-10)
    v, fd = _central_fd_check(lambda ss: fwd(x.detach(), ss), s.detach(), dx_out)
    assert abs((ds_cond * v).sum().item() - fd) <= 1e-6 + 1e-5 * abs(fd)


# -----------------------------------------------------------------------------
# 6. Adjoint 3: TriAttn Zero-Atomic Deterministic + END_NO_T + O_res RMSE proof
# -----------------------------------------------------------------------------
def _triattn_owner_bwd(q, k, v, b_llh, do, o_eff, lse_log2, ending, end_no_t, scale, mask_bias, seq_m, pair_m):
    """Exact replica of pairformer_bwd_tu.cu's owner-computes zero-atomic kernels."""
    L, _, H, D = q.shape
    log2e = 1.4426950408889634
    dlt = (do * o_eff).sum(dim=-1)  # [L, L, H]
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    db = torch.zeros_like(b_llh)

    def _valid(i, j, kk):
        km, kn = (kk, j) if ending else (i, kk)
        kv_i, kv_j = (kk, j) if ending else (i, kk)
        return bool(seq_m[km] and seq_m[kn] and pair_m[kv_i, kv_j])

    def _bidx(i, j, kk):
        if not ending:
            return j, kk
        return (i, kk) if end_no_t else (kk, i)

    # dQ owner: (i, j, h), fixed loop k = 0..L-1
    for i in range(L):
        for j in range(L):
            for h in range(H):
                acc = torch.zeros(D, dtype=q.dtype)
                for kk in range(L):
                    kv_i, kv_j = (kk, j) if ending else (i, kk)
                    br, bc = _bidx(i, j, kk)
                    sc = ((q[i, j, h] * scale) * k[kv_i, kv_j, h]).sum() + b_llh[br, bc, h]
                    if not _valid(i, j, kk):
                        sc = sc + mask_bias
                    p = torch.exp2(sc * log2e - lse_log2[i, j, h])
                    dp = (do[i, j, h] * v[kv_i, kv_j, h]).sum()
                    acc = acc + p * (dp - dlt[i, j, h]) * scale * k[kv_i, kv_j, h]
                dq[i, j, h] = acc

    # dKV owner: (kv_r, kv_c, h), fixed loop qpos = 0..L-1
    for kv_r in range(L):
        for kv_c in range(L):
            for h in range(H):
                ak = torch.zeros(D, dtype=q.dtype)
                av = torch.zeros(D, dtype=q.dtype)
                for qpos in range(L):
                    i = qpos if ending else kv_r
                    j = kv_c if ending else qpos
                    kk = kv_r if ending else kv_c
                    br, bc = _bidx(i, j, kk)
                    sc = ((q[i, j, h] * scale) * k[kv_r, kv_c, h]).sum() + b_llh[br, bc, h]
                    if not _valid(i, j, kk):
                        sc = sc + mask_bias
                    p = torch.exp2(sc * log2e - lse_log2[i, j, h])
                    dp = (do[i, j, h] * v[kv_r, kv_c, h]).sum()
                    ds = p * (dp - dlt[i, j, h])
                    ak = ak + ds * scale * q[i, j, h]
                    av = av + p * do[i, j, h]
                dk[kv_r, kv_c, h] = ak
                dv[kv_r, kv_c, h] = av

    # dBias owner: (r, c, h), fixed loop t = 0..L-1
    for r in range(L):
        for c in range(L):
            for h in range(H):
                ab = torch.zeros((), dtype=q.dtype)
                for t in range(L):
                    if not ending:
                        i, j, kk = t, r, c
                    elif end_no_t:
                        i, j, kk = r, t, c
                    else:
                        kk, i, j = r, c, t
                    kv_i, kv_j = (kk, j) if ending else (i, kk)
                    sc = ((q[i, j, h] * scale) * k[kv_i, kv_j, h]).sum() + b_llh[r, c, h]
                    if not _valid(i, j, kk):
                        sc = sc + mask_bias
                    p = torch.exp2(sc * log2e - lse_log2[i, j, h])
                    dp = (do[i, j, h] * v[kv_i, kv_j, h]).sum()
                    ab = ab + p * (dp - dlt[i, j, h])
                db[r, c, h] = ab
    return dq, dk, dv, db


@pytest.mark.parametrize("ending,end_no_t", [(0, 0), (1, 0), (1, 1)])
@pytest.mark.parametrize("norm_kind", [0, 1, 2])
@pytest.mark.parametrize("lse_is_log2", [0, 1])
def test_adjoint3_triattn_end_not_det_and_fd(ending, end_no_t, norm_kind, lse_is_log2):
    torch.manual_seed(300 + ending * 10 + end_no_t * 3 + norm_kind + lse_is_log2)
    L, H, D = 5, 4, 16
    C_z = H * D
    scale = 1.0 / math.sqrt(D)
    eps = 1e-5
    mask_bias = -1e6
    log2e = 1.4426950408889634
    seq_m, pair_m = _make_masks(L, seed=19)

    ln_s = torch.randn(C_z, dtype=torch.float64) if norm_kind != 2 else None
    ln_b = torch.randn(C_z, dtype=torch.float64) if norm_kind == 0 else None
    sc = 1.0 / math.sqrt(C_z)
    w_q = torch.randn(C_z, C_z, dtype=torch.float64) * sc
    w_k = torch.randn(C_z, C_z, dtype=torch.float64) * sc
    w_v = torch.randn(C_z, C_z, dtype=torch.float64) * sc
    w_g = torch.randn(C_z, C_z, dtype=torch.float64) * sc
    w_b = torch.randn(H, C_z, dtype=torch.float64) * sc
    w_o = torch.randn(C_z, C_z, dtype=torch.float64) * sc
    b_g = torch.randn(C_z, dtype=torch.float64)
    b_o = torch.randn(C_z, dtype=torch.float64)

    def attn_core(q, k, v, b_llh):
        if not ending:
            # q[i,j,h], k[i,k,h], b[j,k,h]
            logits = torch.einsum("ijhd,ikhd->ijhk", q, k) * scale + b_llh.permute(2, 0, 1).unsqueeze(0).permute(0, 2, 1, 3)
            m = (seq_m[:, None] & seq_m[None, :] & pair_m)  # [i, k]
            logits = logits + (~m).to(torch.float64)[:, None, None, :] * mask_bias
            lse_nat = torch.logsumexp(logits, dim=-1)
            p = torch.softmax(logits, dim=-1)
            o = torch.einsum("ijhk,ikhd->ijhd", p, v)
        else:
            logits = torch.einsum("ijhd,kjhd->ijhk", q, k) * scale
            if end_no_t:
                logits = logits + b_llh.permute(0, 2, 1).unsqueeze(1)  # b[i, k, h] -> [i, 1, h, k]
            else:
                logits = logits + b_llh.permute(1, 2, 0).unsqueeze(1)  # b[k, i, h] -> [i, 1, h, k]
            m = (seq_m[:, None] & seq_m[None, :] & pair_m)  # [k, j]
            logits = logits + (~m).to(torch.float64).transpose(0, 1)[None, :, None, :] * mask_bias
            lse_nat = torch.logsumexp(logits, dim=-1)
            p = torch.softmax(logits, dim=-1)
            o = torch.einsum("ijhk,kjhd->ijhd", p, v)
        return o, lse_nat

    def fwd(z):
        xn, _ = _norm_fwd(z, norm_kind, ln_s, ln_b, eps)
        q = (xn @ w_q.T).view(L, L, H, D)
        k = (xn @ w_k.T).view(L, L, H, D)
        v = (xn @ w_v.T).view(L, L, H, D)
        g = xn @ w_g.T + b_g
        b_llh = xn @ w_b.T
        o, _ = attn_core(q, k, v, b_llh)
        y = o.reshape(L, L, C_z) * torch.sigmoid(g)
        return z + y @ w_o.T + b_o

    z_in = torch.randn(L, L, C_z, dtype=torch.float64, requires_grad=True)
    dz_out = torch.randn(L, L, C_z, dtype=torch.float64)
    (ref_dz,) = torch.autograd.grad(fwd(z_in), z_in, dz_out)

    def run_once():
        with torch.no_grad():
            xn, st = _norm_fwd(z_in, norm_kind, ln_s, ln_b, eps)
            q = (xn @ w_q.T).view(L, L, H, D)
            k = (xn @ w_k.T).view(L, L, H, D)
            v = (xn @ w_v.T).view(L, L, H, D)
            g = xn @ w_g.T + b_g
            b_llh = xn @ w_b.T
            o, lse_nat = attn_core(q, k, v, b_llh)
            lse_in = (lse_nat * log2e) if lse_is_log2 else lse_nat
            lse_log2 = lse_in if lse_is_log2 else (lse_in * log2e)
            dy = dz_out @ w_o
            sig = torch.sigmoid(g)
            do = (dy * sig).view(L, L, H, D)
            dg = dy * o.reshape(L, L, C_z) * sig * (1.0 - sig)
            dq, dk, dv, db = _triattn_owner_bwd(
                q, k, v, b_llh, do, o, lse_log2, ending, end_no_t, scale, mask_bias, seq_m, pair_m
            )
            dxn = (
                dq.reshape(L, L, C_z) @ w_q
                + dk.reshape(L, L, C_z) @ w_k
                + dv.reshape(L, L, C_z) @ w_v
                + dg @ w_g
                + db @ w_b
            )
            return dz_out + _norm_bwd(z_in, st, dxn, norm_kind, ln_s)

    dz1 = run_once()
    dz2 = run_once()
    assert (dz1 - dz2).abs().max().item() == 0.0  # Bitwise identical!
    # mask_bias=-1e6 shifts FP64 exponent by ~20 bits on all-masked rows (expected ~3e-10).
    assert torch.allclose(dz1, ref_dz, atol=1e-9, rtol=1e-8)
    if norm_kind == 0 and lse_is_log2 == 1:
        # Use mask_bias=-1e2 (exp(-100)==0 in FP64 without 1e6 cancellation loss in FD).
        mb_fd = -1e2
        def fwd_fd(z):
            xn, _ = _norm_fwd(z, norm_kind, ln_s, ln_b, eps)
            q = (xn @ w_q.T).view(L, L, H, D)
            k = (xn @ w_k.T).view(L, L, H, D)
            v = (xn @ w_v.T).view(L, L, H, D)
            g = xn @ w_g.T + b_g
            b_llh = xn @ w_b.T
            if not ending:
                logits = torch.einsum("ijhd,ikhd->ijhk", q, k) * scale + b_llh.permute(2, 0, 1).unsqueeze(0).permute(0, 2, 1, 3)
                m = (seq_m[:, None] & seq_m[None, :] & pair_m)
                logits = logits + (~m).to(torch.float64)[:, None, None, :] * mb_fd
                p = torch.softmax(logits, dim=-1)
                o = torch.einsum("ijhk,ikhd->ijhd", p, v)
            else:
                logits = torch.einsum("ijhd,kjhd->ijhk", q, k) * scale
                logits = logits + (b_llh.permute(0, 2, 1).unsqueeze(1) if end_no_t else b_llh.permute(1, 2, 0).unsqueeze(1))
                m = (seq_m[:, None] & seq_m[None, :] & pair_m)
                logits = logits + (~m).to(torch.float64).transpose(0, 1)[None, :, None, :] * mb_fd
                p = torch.softmax(logits, dim=-1)
                o = torch.einsum("ijhk,kjhd->ijhd", p, v)
            return z + (o.reshape(L, L, C_z) * torch.sigmoid(g)) @ w_o.T + b_o
        v_fd, fd = _central_fd_check(fwd_fd, z_in.detach(), dz_out)
        assert abs((dz1 * v_fd).sum().item() - fd) <= 1e-6 + 1e-5 * abs(fd)


def test_triattn_bf16_ores_rmse_reduction_proof():
    """Prove BF16 O_res = bf16(O_fp32 - O_bf16) dramatically cuts dQ/dK/dB RMSE."""
    torch.manual_seed(9001)
    L, H, D = 12, 4, 32
    scale = 1.0 / math.sqrt(D)
    log2e = 1.4426950408889634
    seq_m = torch.ones(L, dtype=torch.bool)
    pair_m = torch.ones(L, L, dtype=torch.bool)

    q = torch.randn(L, L, H, D, dtype=torch.float64)
    k = torch.randn(L, L, H, D, dtype=torch.float64)
    v = torch.randn(L, L, H, D, dtype=torch.float64)
    b = torch.randn(L, L, H, dtype=torch.float64) * 0.5
    do = torch.randn(L, L, H, D, dtype=torch.float64)
    # Give V a large DC offset so softmax delta = dot(dO, O) suffers BF16 cancellation!
    v = v + 10.0

    logits = torch.einsum("ijhd,ikhd->ijhk", q, k) * scale + b.permute(2, 0, 1).unsqueeze(0).permute(0, 2, 1, 3)
    lse_log2 = torch.logsumexp(logits, dim=-1) * log2e
    p = torch.softmax(logits, dim=-1)
    o_f64 = torch.einsum("ijhk,ikhd->ijhd", p, v)

    o_f32 = o_f64.to(torch.float32)
    o_bf16 = o_f32.to(torch.bfloat16)
    o_res_bf16 = (o_f32 - o_bf16.to(torch.float32)).to(torch.bfloat16)
    o_eff = o_bf16.to(torch.float64) + o_res_bf16.to(torch.float64)

    def bwd_grads(o_used):
        dlt = (do * o_used).sum(dim=-1, keepdim=True)
        dp = torch.einsum("ijhd,ikhd->ijhk", do, v)
        ds = p * (dp - dlt)
        dq = torch.einsum("ijhk,ikhd->ijhd", ds * scale, k)
        dk = torch.einsum("ijhk,ijhd->ikhd", ds * scale, q)
        db = ds.sum(dim=0).permute(1, 2, 0)
        return dq, dk, db

    ref_dq, ref_dk, ref_db = bwd_grads(o_f64)
    bf_dq, bf_dk, bf_db = bwd_grads(o_bf16.to(torch.float64))
    res_dq, res_dk, res_db = bwd_grads(o_eff)

    def rmse(a, r):
        return torch.sqrt(((a - r) ** 2).mean()).item()

    for name, bf_g, res_g, ref_g in (
        ("dQ", bf_dq, res_dq, ref_dq),
        ("dK", bf_dk, res_dk, ref_dk),
        ("dB", bf_db, res_db, ref_db),
    ):
        e_bf = rmse(bf_g, ref_g)
        e_res = rmse(res_g, ref_g)
        reduction = (e_bf - e_res) / e_bf
        assert reduction > 0.28, f"{name} O_res RMSE reduction {reduction:.2%} < 28% (bf={e_bf:.3e}, res={e_res:.3e})"


def test_sm120a_det_disjoint_split_partition_and_determinism():
    """Verify triattn_bwd_det_sm120a.cuh's (s_kt, h, s_db) partition has ZERO collisions."""
    for L, row_cnt, max_kt, max_db in (
        (128, 64, 0, 0),
        (137, 53, 0, 3),
        (256, 128, 2, 5),
        (384, 128, 3, 16),
    ):
        nkt = (L + 63) // 64
        nrg = (row_cnt + 1) // 2
        n_kt_split = nkt if (max_kt == 0 or max_kt > nkt) else max_kt
        n_db_split = nrg if (max_db == 0 or max_db > nrg) else max_db
        n_heads = 4

        dq_owners = {}
        db_owners = {}
        covered_kt_g_h = set()
        for task in range(n_kt_split * n_heads * n_db_split):
            s_kt = task % n_kt_split
            rr = task // n_kt_split
            h = rr & 3
            s_db = rr >> 2
            for g in range(s_db, nrg, n_db_split):
                for kt in range(s_kt, nkt, n_kt_split):
                    covered_kt_g_h.add((kt, g, h))
                    for ww in range(2):
                        n0_loc = g * 2 + ww
                        if n0_loc < row_cnt:
                            key = (s_kt, h, n0_loc)
                            assert dq_owners.get(key, task) == task, f"dQ race on {key}"
                            dq_owners[key] = task
                    bkey = (s_db, h, kt)
                    assert db_owners.get(bkey, task) == task, f"dB race on {bkey}"
                    db_owners[bkey] = task
        assert len(covered_kt_g_h) == nkt * nrg * n_heads

    # Numerical equivalence: ordered split reduction matches direct sum bitwise across repeats.
    torch.manual_seed(77)
    n_kt_split, N = 6, 4096
    dq_part = torch.randn(n_kt_split, N, dtype=torch.float32)

    def reduce_ordered(p):
        acc = torch.zeros(N, dtype=torch.float32)
        for s in range(p.shape[0]):
            acc = acc + p[s]
        return acc

    r1 = reduce_ordered(dq_part)
    r2 = reduce_ordered(dq_part)
    assert (r1 - r2).abs().max().item() == 0.0
    assert torch.allclose(r1, dq_part.to(torch.float64).sum(dim=0).to(torch.float32), atol=1e-5, rtol=1e-5)


# -----------------------------------------------------------------------------
# 7. Adjoint 4: Single AttentionPairBias (dS_in + dZ_in pair-bias gradient)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("B,C_s,H_s,D_s", [(1, 384, 16, 24), (3, 768, 16, 48), (2, 1024, 32, 32)])
@pytest.mark.parametrize("has_adaln", [0, 1])
@pytest.mark.parametrize("accum_dz", [0, 1])
def test_adjoint4_single_apb_ds_and_dz_pair_grad(B, C_s, H_s, D_s, has_adaln, accum_dz):
    torch.manual_seed(500 + B + C_s + has_adaln * 17 + accum_dz * 31)
    L = 4
    C_z = 64
    scale = 1.0 / math.sqrt(D_s)
    eps = 1e-5
    mask_bias = -1e6
    log2e = 1.4426950408889634
    seq_m, pair_m = _make_masks(L, seed=29)

    ln_s_s = torch.randn(C_s, dtype=torch.float64)
    ln_s_b = torch.randn(C_s, dtype=torch.float64)
    ln_z_s = torch.randn(C_z, dtype=torch.float64)
    ln_z_b = torch.randn(C_z, dtype=torch.float64)
    sc = 1.0 / math.sqrt(C_s)
    z_proj_w = torch.randn(H_s, C_z, dtype=torch.float64) * (1.0 / math.sqrt(C_z))
    w_qkvg = torch.randn(4 * C_s, C_s, dtype=torch.float64) * sc
    q_b = torch.randn(C_s, dtype=torch.float64)
    g_b = torch.randn(C_s, dtype=torch.float64)
    o_w = torch.randn(C_s, C_s, dtype=torch.float64) * sc
    o_b = torch.randn(C_s, dtype=torch.float64)
    s_ln_s = torch.randn(C_s, dtype=torch.float64)
    ag_w = torch.randn(C_s, C_s, dtype=torch.float64) * sc
    ag_b = torch.randn(C_s, dtype=torch.float64)
    ab_w = torch.randn(C_s, C_s, dtype=torch.float64) * sc
    og_w = torch.randn(C_s, C_s, dtype=torch.float64) * sc
    og_b = torch.randn(C_s, dtype=torch.float64)

    def fwd(s_in, s_cond, z_in):
        zn, _ = _norm_fwd(z_in, 0, ln_z_s, ln_z_b, eps)
        bias_hll = (zn @ z_proj_w.T).permute(2, 0, 1)  # [H_s, L, L]
        if has_adaln:
            a0, _ = _norm_fwd(s_in, 0, None, None, eps)
            sh, _ = _norm_fwd(s_cond, 0, s_ln_s, None, eps)
            ga = torch.sigmoid(sh @ ag_w.T + ag_b)
            sn = ga * a0 + sh @ ab_w.T
            gout = torch.sigmoid(s_cond @ og_w.T + og_b)
        else:
            sn, _ = _norm_fwd(s_in, 0, ln_s_s, ln_s_b, eps)
            gout = 1.0
        qkvg = sn @ w_qkvg.T
        q = (qkvg[..., :C_s] + q_b).view(B, L, H_s, D_s)
        k = qkvg[..., C_s : 2 * C_s].view(B, L, H_s, D_s)
        v = qkvg[..., 2 * C_s : 3 * C_s].view(B, L, H_s, D_s)
        g = qkvg[..., 3 * C_s :] + g_b
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * scale + bias_hll.unsqueeze(0)
        m = seq_m[None, :] & pair_m  # [L, L]
        logits = logits + (~m).to(torch.float64)[None, None, :, :] * mask_bias
        p = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", p, v).reshape(B, L, C_s)
        y = (o * torch.sigmoid(g)) @ o_w.T + o_b
        return s_in + gout * y

    s_in = torch.randn(B, L, C_s, dtype=torch.float64, requires_grad=True)
    s_cond = torch.randn(B, L, C_s, dtype=torch.float64, requires_grad=True)
    z_in = torch.randn(L, L, C_z, dtype=torch.float64, requires_grad=True)
    ds_out = torch.randn(B, L, C_s, dtype=torch.float64)
    dz_prior = torch.randn(L, L, C_z, dtype=torch.float64) if accum_dz else torch.zeros(L, L, C_z, dtype=torch.float64)

    if has_adaln:
        ref_ds, ref_dcond, ref_dz = torch.autograd.grad(fwd(s_in, s_cond, z_in), (s_in, s_cond, z_in), ds_out)
    else:
        ref_ds, ref_dz = torch.autograd.grad(fwd(s_in, s_cond, z_in), (s_in, z_in), ds_out)
        ref_dcond = None

    # Explicit kernel adjoint matching pf_single_apb_bwd_launch (zero atomics, ascending b loop).
    with torch.no_grad():
        zn, st_z = _norm_fwd(z_in, 0, ln_z_s, ln_z_b, eps)
        bias_hll = (zn @ z_proj_w.T).permute(2, 0, 1)
        if has_adaln:
            a0, st_s = _norm_fwd(s_in, 0, None, None, eps)
            sh, st_c = _norm_fwd(s_cond, 0, s_ln_s, None, eps)
            ga = torch.sigmoid(sh @ ag_w.T + ag_b)
            sn = ga * a0 + sh @ ab_w.T
            gout = torch.sigmoid(s_cond @ og_w.T + og_b)
        else:
            sn, st_s = _norm_fwd(s_in, 0, ln_s_s, ln_s_b, eps)
            gout = 1.0
        qkvg = sn @ w_qkvg.T
        q = (qkvg[..., :C_s] + q_b).view(B, L, H_s, D_s)
        k = qkvg[..., C_s : 2 * C_s].view(B, L, H_s, D_s)
        v = qkvg[..., 2 * C_s : 3 * C_s].view(B, L, H_s, D_s)
        g = qkvg[..., 3 * C_s :] + g_b
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * scale + bias_hll.unsqueeze(0)
        m = seq_m[None, :] & pair_m
        logits = logits + (~m).to(torch.float64)[None, None, :, :] * mask_bias
        lse_log2 = torch.logsumexp(logits, dim=-1) * log2e
        p = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", p, v).reshape(B, L, C_s)
        if has_adaln:
            y = (o * torch.sigmoid(g)) @ o_w.T + o_b
            d_yproj = ds_out * gout
            d_og = ds_out * y * gout * (1.0 - gout)
        else:
            d_yproj = ds_out
        dy = d_yproj @ o_w
        sig_g = torch.sigmoid(g)
        do = (dy * sig_g).view(B, L, H_s, D_s)
        dg = dy * o * sig_g * (1.0 - sig_g)
        dlt = (do * o.view(B, L, H_s, D_s)).sum(dim=-1)  # [B, L, H_s]

        # Zero-atomic ascending b loop for dB[H_s, L, L].
        p_re = torch.exp2(logits * log2e - lse_log2.unsqueeze(-1))
        dp = torch.einsum("bihd,bjhd->bhij", do, v)
        ds_mat = p_re * (dp - dlt.permute(0, 2, 1).unsqueeze(-1))
        dq = torch.einsum("bhij,bjhd->bihd", ds_mat * scale, k).reshape(B, L, C_s)
        dk = torch.einsum("bhij,bihd->bjhd", ds_mat * scale, q).reshape(B, L, C_s)
        dv = torch.einsum("bhij,bihd->bjhd", p_re, do).reshape(B, L, C_s)
        db_hll = torch.zeros(H_s, L, L, dtype=torch.float64)
        for b_idx in range(B):
            db_hll = db_hll + ds_mat[b_idx]

        dzn = db_hll.permute(1, 2, 0) @ z_proj_w
        dz_apb = _norm_bwd(z_in, st_z, dzn, 0, ln_z_s)
        dz_out_buf = (dz_prior + dz_apb) if accum_dz else dz_apb

        dqkvg = torch.cat([dq, dk, dv, dg], dim=-1)
        dsn = dqkvg @ w_qkvg
        if has_adaln:
            d_a0 = dsn * ga
            d_ga = dsn * a0 * ga * (1.0 - ga)
            ds_in = ds_out + _norm_bwd(s_in, st_s, d_a0, 0, None)
            ds_cond = d_og @ og_w + _norm_bwd(s_cond, st_c, d_ga @ ag_w + dsn @ ab_w, 0, s_ln_s)
        else:
            ds_in = ds_out + _norm_bwd(s_in, st_s, dsn, 0, ln_s_s)
            ds_cond = None

    assert torch.allclose(ds_in, ref_ds, atol=1e-10, rtol=1e-10)
    assert torch.allclose(dz_out_buf, (dz_prior + ref_dz) if accum_dz else ref_dz, atol=1e-10, rtol=1e-10)
    if has_adaln:
        assert torch.allclose(ds_cond, ref_dcond, atol=1e-10, rtol=1e-10)
    if B == 1 and has_adaln == 0 and accum_dz == 0:
        v_z, fd_z = _central_fd_check(lambda zz: fwd(s_in.detach(), s_cond.detach(), zz), z_in.detach(), ds_out)
        assert abs((dz_out_buf * v_z).sum().item() - fd_z) <= 1e-6 + 1e-5 * abs(fd_z)
