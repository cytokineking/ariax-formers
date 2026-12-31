# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Track W165-A:
  1. ABI v2.x: AFM_PF_OP_SINGLE_SEQ_FP32 (1ULL << 38) and AFM_PF_OP_VALID_MASK.
  2. Host C++20 engine tests: pf_validate_config, pf_compute_layout slab/scratch/ping-pong
     sizing for SINGLE_SEQ_FP32, SINGLE_TRANS_FP32, and flag==0 invariance, plus
     bwd/atom/diff/msa rejection checks.
  3. Kernel & bridge audits: pf_single_fp32.{cuh,_tu.cu} portability (zero wgmma/tcgen05),
     capture safety, IEEE FP32 (CUBLAS_COMPUTE_32F_PEDANTIC, exact expf, 2-pass norm),
     and afm_torch_bridge.cpp FP32 weight packing & auto-promote.
  4. Hopper sm_90a wide/diff dispatch wiring: strict TC2_HAS_CUDA && TC2_ARCH_ID==90
     guards with zero sm90a symbol leakage on sm_80/86/89/120a/CPU builds, and all
     three call sites (wide_swiglu_up, wide_trimul_proj, diff_ffn) with fallback.
  5. Python ops.py tests: OpFlag.SINGLE_SEQ_FP32, FP32 single-track packing,
     _is_native_pf_bwd_supported, fake meta dtype, CPU ref FP32 output parity.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

import pytest
import torch

from ariax_formers.torch import ops as torch_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
API_H = REPO_ROOT / "csrc" / "core" / "abi" / "afm_pairformer_v2_api.h"
PF_FP32_CUH = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "pf_single_fp32.cuh"
PF_FP32_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "pf_single_fp32_tu.cu"
ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "pairformer_engine.cpp"
BRIDGE_CPP = REPO_ROOT / "csrc" / "torch_ext" / "afm_torch_bridge.cpp"
CORE_DIR = REPO_ROOT / "csrc" / "core"


def _make_pairformer_weights(
    n_blocks: int,
    c_z: int,
    c_z_mid: int,
    c_s: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    trans_factor: int = 2,
    *,
    swiglu: bool = True,
    with_q_bias: bool = False,
    seed: int = 7,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    hd_tri = h_tri * d_tri
    hd_s = h_s * d_s
    h_z = c_z * trans_factor
    h_s_t = c_s * trans_factor
    w: dict[str, torch.Tensor] = {}

    def _r(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, dtype=torch.float32) * 0.05)

    for i in range(n_blocks):
        p = f"b{i}"
        for tm in ("tm_out", "tm_in"):
            w[f"{p}.{tm}.ln_in.w"] = torch.ones(c_z)
            w[f"{p}.{tm}.ln_in.b"] = torch.zeros(c_z)
            w[f"{p}.{tm}.ln_out.w"] = torch.ones(c_z_mid)
            w[f"{p}.{tm}.ln_out.b"] = torch.zeros(c_z_mid)
            w[f"{p}.{tm}.pa.w"] = _r(c_z_mid, c_z)
            w[f"{p}.{tm}.ga.w"] = _r(c_z_mid, c_z)
            w[f"{p}.{tm}.pb.w"] = _r(c_z_mid, c_z)
            w[f"{p}.{tm}.gb.w"] = _r(c_z_mid, c_z)
            w[f"{p}.{tm}.o.w"] = _r(c_z, c_z_mid)
            w[f"{p}.{tm}.go.w"] = _r(c_z, c_z)
        for ta in ("ta_start", "ta_end"):
            w[f"{p}.{ta}.ln.w"] = torch.ones(c_z)
            w[f"{p}.{ta}.ln.b"] = torch.zeros(c_z)
            w[f"{p}.{ta}.q.w"] = _r(hd_tri, c_z)
            w[f"{p}.{ta}.k.w"] = _r(hd_tri, c_z)
            w[f"{p}.{ta}.v.w"] = _r(hd_tri, c_z)
            w[f"{p}.{ta}.g.w"] = _r(hd_tri, c_z)
            w[f"{p}.{ta}.b.w"] = _r(h_tri, c_z)
            w[f"{p}.{ta}.o.w"] = _r(c_z, hd_tri)
        w[f"{p}.tz.ln.w"] = torch.ones(c_z)
        w[f"{p}.tz.ln.b"] = torch.zeros(c_z)
        if swiglu:
            w[f"{p}.tz.a.w"] = _r(h_z, c_z)
            w[f"{p}.tz.b.w"] = _r(h_z, c_z)
            w[f"{p}.tz.o.w"] = _r(c_z, h_z)
        else:
            w[f"{p}.tz.w1.w"] = _r(h_z, c_z)
            w[f"{p}.tz.w1.b"] = _r(h_z)
            w[f"{p}.tz.w2.w"] = _r(c_z, h_z)
            w[f"{p}.tz.w2.b"] = _r(c_z)
        w[f"{p}.apb.ln_s.w"] = torch.ones(c_s)
        w[f"{p}.apb.ln_s.b"] = torch.zeros(c_s)
        w[f"{p}.apb.ln_z.w"] = torch.ones(c_z)
        w[f"{p}.apb.ln_z.b"] = torch.zeros(c_z)
        w[f"{p}.apb.z.w"] = _r(h_s, c_z)
        w[f"{p}.apb.q.w"] = _r(hd_s, c_s)
        if with_q_bias:
            w[f"{p}.apb.q.b"] = _r(hd_s)
        w[f"{p}.apb.k.w"] = _r(hd_s, c_s)
        w[f"{p}.apb.v.w"] = _r(hd_s, c_s)
        w[f"{p}.apb.g.w"] = _r(hd_s, c_s)
        w[f"{p}.apb.o.w"] = _r(c_s, hd_s)
        w[f"{p}.ts.ln.w"] = torch.ones(c_s)
        w[f"{p}.ts.ln.b"] = torch.zeros(c_s)
        if swiglu:
            w[f"{p}.ts.a.w"] = _r(h_s_t, c_s)
            w[f"{p}.ts.b.w"] = _r(h_s_t, c_s)
            w[f"{p}.ts.o.w"] = _r(c_s, h_s_t)
        else:
            w[f"{p}.ts.w1.w"] = _r(h_s_t, c_s)
            w[f"{p}.ts.w1.b"] = _r(h_s_t)
            w[f"{p}.ts.w2.w"] = _r(c_s, h_s_t)
            w[f"{p}.ts.w2.b"] = _r(c_s)
    return w


def test_abi_single_seq_fp32_c99_and_cpp20_clean() -> None:
    api_text = API_H.read_text(encoding="utf-8")
    assert "#define AFM_PF_OP_SINGLE_SEQ_FP32               (1ULL << 38)" in api_text
    assert "#define AFM_PF_OP_VALID_MASK ((1ULL << 39) - 1ULL)" in api_text
    assert int(torch_ops.OpFlag.SINGLE_SEQ_FP32) == (1 << 38)
    assert int(torch_ops.OpFlag.SINGLE_TRANS_FP32) == (1 << 25)

    with tempfile.TemporaryDirectory() as td:
        c_src = Path(td) / "check_c99.c"
        c_exe = Path(td) / "check_c99"
        c_src.write_text(
            '#include "abi/afm_pairformer_v2_api.h"\n'
            "int main(void) {\n"
            "  return ((AFM_PF_OP_SINGLE_SEQ_FP32 == (1ULL << 38)) &&\n"
            "          (AFM_PF_OP_VALID_MASK == ((1ULL << 39) - 1ULL))) ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            ["clang", "-std=c99", "-Wall", "-Wextra", "-Werror",
             "-I", str(CORE_DIR), str(c_src), "-o", str(c_exe)],
            check=True,
        )
        subprocess.run([str(c_exe)], check=True)


def test_pf_single_fp32_source_portability_and_ieee_math() -> None:
    cuh = PF_FP32_CUH.read_text(encoding="utf-8")
    cu = PF_FP32_CU.read_text(encoding="utf-8")

    # License headers present on both new files.
    for text in (cuh, cu):
        assert "Copyright (c) 2026 Ariax Bio, LLC. All rights reserved." in text
        assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in text

    # Zero Hopper/Blackwell arch-locked PTX and zero capture-unsafe calls (code lines only).
    cu_code = "\n".join(line for line in cu.splitlines() if not line.lstrip().startswith("//"))
    for forbidden in ("wgmma", "tcgen05", "cudaMalloc", "cudaFree", "cudaDeviceSynchronize", "getenv"):
        assert forbidden not in cu_code, f"Unexpected token {forbidden!r} in pf_single_fp32_tu.cu"

    # True IEEE FP32 (no TF32, no fast __expf approximations) and capture-safe cuBLAS handle.
    assert "CUBLAS_COMPUTE_32F_PEDANTIC" in cu
    assert "PfScopedCublas" in cu
    assert "__expf" not in cu
    assert "expf(" in cu
    assert "1.0f / sqrtf(" in cu
    assert "pf_single_apb_fp32_fwd_launch" in cu
    assert "pf_single_trans_fp32_fwd_launch" in cu
    assert "pf_transpose_mask_lm_to_cll_launch" in cu


def test_host_cpp20_engine_fp32seq_and_fp32trans_contracts() -> None:
    driver = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "abi/afm_pairformer_v2_api.h"
#include "engine/pairformer_engine.hpp"
#include "kernels/common/pf_single_fp32.cuh"

using namespace ariax_formers::pf;

static AfmPfConfig make_cfg(uint32_t arch_id, uint32_t model_kind, uint64_t flags,
                            uint32_t L = 32u, uint32_t C_z = 128u, uint32_t C_s = 384u,
                            uint32_t H_s = 16u, uint32_t D_s = 24u, uint32_t tf = 4u) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(AfmPfConfig);
  c.arch_id = arch_id;
  c.model_kind = model_kind;
  c.num_blocks = 2u;
  c.L = L;
  c.B_samples = 1u;
  c.N_msa = 0u;
  c.C_z = C_z;
  c.C_z_mid = C_z;
  c.C_s = C_s;
  c.C_m = 0u;
  c.H_tri = 4u;
  c.D_tri = 32u;
  c.H_s = H_s;
  c.D_s = D_s;
  c.H_m = 0u;
  c.D_m = 0u;
  c.trans_factor = tf;
  c.op_flags = flags;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 0.0f};
  c.norm_single = {AFM_PF_NORM_LN, 1u, 1u, 0u, 0.0f};
  c.norm_msa = {AFM_PF_NORM_LN, 0u, 0u, 0u, 0.0f};
  return c;
}

int main() {
  // 1. Valid baseline vs SINGLE_TRANS_FP32 vs SINGLE_SEQ_FP32 (SwiGLU).
  const uint64_t base_f = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
  AfmPfConfig c_bf = make_cfg(80u, AFM_PF_MODEL_BOLTZ2, base_f);
  AfmPfConfig c_tr = make_cfg(80u, AFM_PF_MODEL_BOLTZ2, base_f | AFM_PF_OP_SINGLE_TRANS_FP32);
  AfmPfConfig c_sq = make_cfg(80u, AFM_PF_MODEL_BOLTZ2, base_f | AFM_PF_OP_SINGLE_SEQ_FP32);
  AfmPfConfig c_both = make_cfg(80u, AFM_PF_MODEL_BOLTZ2,
                                base_f | AFM_PF_OP_SINGLE_SEQ_FP32 | AFM_PF_OP_SINGLE_TRANS_FP32);

  PfBlockLayout b_bf{}, b_tr{}, b_sq{}, b_both{};
  AfmPfSizes s_bf{}, s_tr{}, s_sq{}, s_both{};
  assert(pf_compute_layout(c_bf, &b_bf, &s_bf) == AFM_PF_OK);
  assert(pf_compute_layout(c_tr, &b_tr, &s_tr) == AFM_PF_OK);
  assert(pf_compute_layout(c_sq, &b_sq, &s_sq) == AFM_PF_OK);
  assert(pf_compute_layout(c_both, &b_both, &s_both) == AFM_PF_OK);

  // Baseline retains bwd support; FP32 single flags are inference-only.
  assert(b_bf.bwd_supported == 1u && s_bf.bwd_tape_bytes > 0ULL);
  assert(b_tr.bwd_supported == 0u && s_tr.bwd_tape_bytes == 0ULL);
  assert(b_sq.bwd_supported == 0u && s_sq.bwd_tape_bytes == 0ULL);
  assert(b_both.bwd_supported == 0u && s_both.bwd_tape_bytes == 0ULL);

  // Pair sublayer offsets stay identical across all modes (z remains BF16).
  assert(b_sq.tm_out.total_bytes == b_bf.tm_out.total_bytes);
  assert(b_sq.tm_in.total_bytes == b_bf.tm_in.total_bytes);
  assert(b_sq.ta_start.total_bytes == b_bf.ta_start.total_bytes);
  assert(b_sq.ta_end.total_bytes == b_bf.ta_end.total_bytes);
  assert(b_sq.pair_trans.total_bytes == b_bf.pair_trans.total_bytes);

  // SINGLE_TRANS_FP32: single_apb stays BF16, single_trans weights double to FP32.
  assert(b_tr.single_apb.total_bytes == b_bf.single_apb.total_bytes);
  assert(b_tr.single_trans.total_bytes > b_bf.single_trans.total_bytes);
  const uint64_t expected_tr_w_delta =
      (b_tr.single_trans.w_out - b_tr.single_trans.w_ab) -
      (b_bf.single_trans.w_out - b_bf.single_trans.w_ab);
  assert(expected_tr_w_delta >= 2ULL * b_bf.single_trans.H * b_bf.single_trans.C * 2ULL);

  // SINGLE_SEQ_FP32: both single_apb and single_trans double linear weights to FP32.
  assert(b_sq.single_apb.total_bytes > b_bf.single_apb.total_bytes);
  assert(b_sq.single_trans.total_bytes == b_tr.single_trans.total_bytes);
  assert(s_sq.block_stride_bytes == s_both.block_stride_bytes);
  assert(s_sq.slab_bytes == s_both.slab_bytes);
  assert(s_sq.fwd_scratch_bytes == s_both.fwd_scratch_bytes);
  assert((s_sq.slab_bytes & 255ULL) == 0ULL);
  assert((s_sq.fwd_scratch_bytes & 255ULL) == 0ULL);
  // Check exact w_qkvg offset delta from z_proj_w doubling (H_s*C_z: 2B -> 4B).
  const uint64_t zp_bf = pf_fp32_align256_const(16ULL * 128ULL * 2ULL);
  const uint64_t zp_sq = pf_fp32_align256_const(16ULL * 128ULL * 4ULL);
  assert((b_sq.single_apb.w_qkvg - b_sq.single_apb.z_proj_w) == zp_sq);
  assert((b_bf.single_apb.w_qkvg - b_bf.single_apb.z_proj_w) == zp_bf);

  // 2. ReLU single_trans with SINGLE_SEQ_FP32 also passes and doubles weights.
  AfmPfConfig c_relu = make_cfg(120u, AFM_PF_MODEL_OPENFOLD3, AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_SEQ_FP32);
  PfBlockLayout b_relu{};
  AfmPfSizes s_relu{};
  assert(pf_compute_layout(c_relu, &b_relu, &s_relu) == AFM_PF_OK);
  assert(b_relu.single_trans.is_swiglu == 0u);
  assert(b_relu.bwd_supported == 0u);

  // 3. Reject invalid combinations cleanly.
  // 3a. SINGLE_SEQ_FP32 without SINGLE_APB.
  AfmPfConfig bad_no_apb = make_cfg(80u, AFM_PF_MODEL_BOLTZ2, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_SEQ_FP32);
  bad_no_apb.C_s = 0u; bad_no_apb.H_s = 0u; bad_no_apb.D_s = 0u;
  assert(pf_validate_config(bad_no_apb) == AFM_PF_ERR_INVALID_ARG);
  // 3b. SINGLE_SEQ_FP32 on Diffusion.
  AfmPfConfig bad_diff = make_cfg(90u, AFM_PF_MODEL_DIFFUSION, base_f | AFM_PF_OP_SINGLE_SEQ_FP32);
  assert(pf_validate_config(bad_diff) == AFM_PF_ERR_UNSUPPORTED);
  // 3c. SINGLE_SEQ_FP32 on MSA_PAIRFORMER.
  AfmPfConfig bad_msa = make_cfg(90u, AFM_PF_MODEL_MSA_PAIRFORMER, base_f | AFM_PF_OP_SINGLE_SEQ_FP32);
  bad_msa.C_m = 64u; bad_msa.H_m = 8u; bad_msa.D_m = 8u;
  assert(pf_validate_config(bad_msa) == AFM_PF_ERR_UNSUPPORTED);
  // 3d. SINGLE_TRANS_FP32 on Diffusion / without SINGLE_APB.
  AfmPfConfig bad_tr_diff = make_cfg(90u, AFM_PF_MODEL_DIFFUSION, base_f | AFM_PF_OP_SINGLE_TRANS_FP32);
  assert(pf_validate_config(bad_tr_diff) == AFM_PF_ERR_UNSUPPORTED);
  AfmPfConfig bad_tr_no_apb = make_cfg(80u, AFM_PF_MODEL_BOLTZ2, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_TRANS_FP32);
  assert(pf_validate_config(bad_tr_no_apb) == AFM_PF_ERR_UNSUPPORTED);
  // 3e. Unknown bit 39 still rejected.
  AfmPfConfig bad_bit39 = make_cfg(80u, AFM_PF_MODEL_BOLTZ2, base_f | (1ULL << 39));
  assert(pf_validate_config(bad_bit39) == AFM_PF_ERR_INVALID_ARG);
  // 3f. Atom layout & pf_atom_query_v2 reject SINGLE_SEQ_FP32 and SINGLE_TRANS_FP32.
  AfmPfSizes s_atom{};
  assert(pf_compute_atom_layout(c_sq, false, false, false, nullptr, &s_atom) == AFM_PF_ERR_INVALID_ARG);
  assert(pf_compute_atom_layout(c_tr, false, false, false, nullptr, &s_atom) == AFM_PF_ERR_INVALID_ARG);
  AfmPfAtomSpecV2 aspec{};
  aspec.struct_bytes = sizeof(aspec);
  aspec.version = AFM_PF_EXT_V2;
  aspec.kind = AFM_PF_ATOM_WINDOW;
  aspec.arch_id = 90u;
  aspec.B = 1u; aspec.N = 128u; aspec.T = 1u; aspec.H = 4u;
  aspec.D = 32u; aspec.C = 128u; aspec.S = 128u; aspec.F = 256u;
  aspec.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN;
  AfmPfAtomLayoutV2 alay{};
  assert(pf_atom_query_v2(&aspec, &alay) == AFM_PF_OK);
  aspec.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_SINGLE_SEQ_FP32;
  assert(pf_atom_query_v2(&aspec, &alay) == AFM_PF_ERR_INVALID_ARG);
  aspec.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_SINGLE_TRANS_FP32;
  assert(pf_atom_query_v2(&aspec, &alay) == AFM_PF_ERR_INVALID_ARG);

  // 3g. pf_pairformer_fwd rejects save_for_bwd=1 on SINGLE_SEQ_FP32.
  alignas(256) uint8_t dummy_buf[256] = {};
  AfmPfPairformerFwdArgs fargs{};
  fargs.struct_bytes = sizeof(fargs);
  fargs.cfg = c_sq;
  fargs.s_in = dummy_buf;
  fargs.s_out = dummy_buf + 64;
  fargs.z_in = dummy_buf;
  fargs.z_out = dummy_buf + 128;
  fargs.slab = dummy_buf;
  fargs.slab_bytes = s_sq.slab_bytes;
  fargs.scratch = dummy_buf;
  fargs.scratch_bytes = s_sq.fwd_scratch_bytes;
  fargs.cublas_ws = dummy_buf;
  fargs.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
  fargs.tape_out = dummy_buf;
  fargs.tape_bytes = 256u;
  fargs.save_for_bwd = 1u;
  assert(pf_pairformer_fwd(&fargs, nullptr) == AFM_PF_ERR_INVALID_ARG);

  // 3h. pf_pairformer_bwd rejects SINGLE_SEQ_FP32 and SINGLE_TRANS_FP32 cleanly.
  AfmPfPairformerBwdArgs bargs{};
  bargs.struct_bytes = sizeof(bargs);
  bargs.cfg = c_sq;
  assert(pf_pairformer_bwd(&bargs, nullptr) == AFM_PF_ERR_INVALID_ARG);
  bargs.cfg = c_tr;
  assert(pf_pairformer_bwd(&bargs, nullptr) == AFM_PF_ERR_INVALID_ARG);

  // 4. Scratch helper checks & overflow safety.
  uint64_t apb_ws = 0ULL, tr_ws = 0ULL;
  assert(pf_single_apb_fp32_scratch_bytes(1u, 384u, 384u, 128u, 16u, 24u, &apb_ws));
  assert(apb_ws > 0ULL && (apb_ws & 255ULL) == 0ULL);
  assert(pf_single_trans_fp32_scratch_bytes(384u, 384u, 1536u, 1u, &tr_ws));
  assert(tr_ws > 0ULL && (tr_ws & 255ULL) == 0ULL);
  assert(!pf_single_apb_fp32_scratch_bytes(64u, UINT32_MAX, 384u, 128u, 16u, 24u, &apb_ws));
  // pf_single_trans_fp32_scratch_bytes clamps chunk tokens T <= 32768 (overflow-free for all uint32_t C, H).
  uint64_t tr_ws_32k = 0ULL;
  assert(pf_single_trans_fp32_scratch_bytes(32768u, 384u, 1536u, 1u, &tr_ws_32k));
  assert(pf_single_trans_fp32_scratch_bytes(UINT64_MAX, 384u, 1536u, 1u, &tr_ws));
  assert(tr_ws == tr_ws_32k);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "test_w165_engine.cpp"
        exe = Path(td) / "test_w165_engine"
        cpp.write_text(driver, encoding="utf-8")
        subprocess.run(
            [
                "clang++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DTC2_HAS_CUDA=0",
                "-I",
                str(CORE_DIR),
                str(cpp),
                str(ENGINE_CPP),
                "-x",
                "c++",
                str(PF_FP32_CU),
                "-o",
                str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


def test_sm90a_wide_diff_wiring_and_arch_guards() -> None:
    eng = ENGINE_CPP.read_text(encoding="utf-8")
    guard = "#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)"
    assert guard in eng
    # Every call to tc2_get_sm90a_wide_diff_ops and every Hopper wide/diff op is wired.
    assert "tc2_get_sm90a_wide_diff_ops()" in eng
    assert "hw_ops->wide_swiglu_up(" in eng
    assert "hw_ops->wide_trimul_proj(" in eng
    assert "hw_ops->diff_ffn(" in eng
    assert "AFM_SM90A_DIFF_FFN_UP_SWIGLU" in eng
    assert "AFM_SM90A_DIFF_FFN_DOWN_GATE_RES" in eng
    assert "ptr_aligned(ao, 16u) && ptr_aligned(a_mid, 16u)" in eng
    assert "pf_transpose_mask_lm_to_cll_launch(" in eng

    # Confirm zero sm90a wide/diff symbols appear after preprocessing for CPU or non-90 archs.
    for arch in (80, 86, 89, 120):
        proc = subprocess.run(
            [
                "clang++",
                "-std=c++20",
                "-E",
                "-DTC2_HAS_CUDA=0",
                f"-DTC2_ARCH_ID={arch}",
                "-I",
                str(CORE_DIR),
                str(ENGINE_CPP),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        for sym in ("tc2_get_sm90a_wide_diff_ops", "afm_sm90a_wide_swiglu_up",
                    "afm_sm90a_wide_trimul_proj", "afm_sm90a_diff_ffn",
                    "Sm90aWideDiffOps"):
            assert sym not in proc.stdout, f"Leaked {sym} for arch={arch}"

    # Verify every occurrence of hw_ops->... sits strictly inside an active TC2_ARCH_ID == 90 guard block.
    lines = eng.splitlines()
    guard_stack: list[bool] = []
    sm90_call_lines = 0
    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if s.startswith("#if"):
            is_sm90 = "TC2_ARCH_ID == 90" in s and "TC2_HAS_CUDA != 0" in s
            guard_stack.append(is_sm90)
        elif s.startswith("#endif") and guard_stack:
            guard_stack.pop()
        if "tc2_get_sm90a_wide_diff_ops" in s and not s.startswith("const Sm90aWideDiffOps*"):
            assert any(guard_stack), f"Unguarded tc2_get_sm90a_wide_diff_ops at line {idx}"
            sm90_call_lines += 1
        if re.search(r"hw_ops->(wide_swiglu_up|wide_trimul_proj|diff_ffn)\(", s):
            assert any(guard_stack), f"Unguarded hw_ops call at line {idx}"
    assert sm90_call_lines == 4  # trimul_proj, wide_swiglu_up, diff_ffn (adaln), diff_ffn (plain)


def test_torch_bridge_single_seq_fp32_contract() -> None:
    bridge = BRIDGE_CPP.read_text(encoding="utf-8")
    assert "AFM_PF_OP_SINGLE_SEQ_FP32" in bridge
    assert "AFM_PF_OP_SINGLE_TRANS_FP32" in bridge
    assert "checked_linear_2d(" in bridge
    assert "fp32_weights ? at::kFloat : at::kBFloat16" in bridge
    assert "SINGLE_SEQ_FP32 / SINGLE_TRANS_FP32 are inference-only" in bridge
    assert "s_exec = s.to(at::kFloat).contiguous();" in bridge
    assert "at::empty(s_exec.sizes(), s_exec.options())" in bridge


@pytest.mark.parametrize("swiglu", [True, False])
def test_python_ops_fp32_packing_meta_and_cpu_ref(swiglu: bool) -> None:
    l_dim, c_z, c_s, h_tri, d_tri, h_s, d_s = 6, 16, 16, 2, 4, 2, 8
    base_flags = int(torch_ops.OpFlag.SINGLE_APB) | (int(torch_ops.OpFlag.TRANS_SWIGLU) if swiglu else 0)
    f_seq = base_flags | int(torch_ops.OpFlag.SINGLE_SEQ_FP32)
    f_tr = base_flags | int(torch_ops.OpFlag.SINGLE_TRANS_FP32)
    weights = _make_pairformer_weights(
        2, c_z, c_z, c_s, h_tri, d_tri, h_s, d_s, trans_factor=2, swiglu=swiglu, with_q_bias=False
    )

    # 1. Packing dtypes per sublayer across flag modes.
    d_bf = torch_ops._map_block_to_pf_pack_dict(
        weights, 0, device=torch.device("cpu"), op_flags=base_flags,
        c_z=c_z, c_z_mid=c_z, c_s=c_s, h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s, c_opm=0,
    )
    d_tr = torch_ops._map_block_to_pf_pack_dict(
        weights, 0, device=torch.device("cpu"), op_flags=f_tr,
        c_z=c_z, c_z_mid=c_z, c_s=c_s, h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s, c_opm=0,
    )
    d_sq = torch_ops._map_block_to_pf_pack_dict(
        weights, 0, device=torch.device("cpu"), op_flags=f_seq,
        c_z=c_z, c_z_mid=c_z, c_s=c_s, h_tri=h_tri, d_tri=d_tri, h_s=h_s, d_s=d_s, c_opm=0,
    )
    st_w_keys = ("single_trans.w_a", "single_trans.w_b", "single_trans.w_out") if swiglu else ("single_trans.w_1", "single_trans.w_2")
    sa_w_keys = ("single_apb.z_proj_w", "single_apb.q_w", "single_apb.k_w", "single_apb.v_w", "single_apb.g_w", "single_apb.o_w")
    for k in sa_w_keys:
        assert d_bf[k].dtype == torch.bfloat16
        assert d_tr[k].dtype == torch.bfloat16
        assert d_sq[k].dtype == torch.float32
    for k in st_w_keys:
        assert d_bf[k].dtype == torch.bfloat16
        assert d_tr[k].dtype == torch.float32
        assert d_sq[k].dtype == torch.float32
    # Pair weights always remain BF16.
    assert d_sq["tm_out.left_p_w"].dtype == torch.bfloat16
    assert d_sq["ta_start.q_w"].dtype == torch.bfloat16
    assert d_sq["pair_trans.w_a" if swiglu else "pair_trans.w_1"].dtype == torch.bfloat16

    # 2. Native backward support rejected cleanly.
    assert torch_ops._is_native_pf_bwd_supported(
        model_kind=int(torch_ops.ModelKind.BOLTZ2), op_flags=base_flags, c_z=c_z, h_tri=h_tri, d_tri=d_tri
    )
    assert not torch_ops._is_native_pf_bwd_supported(
        model_kind=int(torch_ops.ModelKind.BOLTZ2), op_flags=f_seq, c_z=c_z, h_tri=h_tri, d_tri=d_tri
    )
    assert not torch_ops._is_native_pf_bwd_supported(
        model_kind=int(torch_ops.ModelKind.BOLTZ2), op_flags=f_tr, c_z=c_z, h_tri=h_tri, d_tri=d_tri
    )

    # 3. CPU ref & fake meta dtype behavior (BF16 s input -> FP32 s_out when SINGLE_SEQ_FP32).
    z_in = torch.randn(l_dim, l_dim, c_z, dtype=torch.bfloat16)
    s_bf = torch.randn(l_dim, c_s, dtype=torch.bfloat16)
    sm = torch.ones(l_dim, dtype=torch.uint8)
    pm = torch.ones(l_dim, l_dim, dtype=torch.uint8)
    ws = torch.zeros(256, dtype=torch.uint8)
    slab = torch_ops.pack_ref_slab(weights, model_kind=int(torch_ops.ModelKind.BOLTZ2), op_flags=f_seq, n_blocks=2)

    s_out, z_out, tape = torch_ops.pairformer_fwd(
        s_bf, z_in, sm, pm, slab, ws,
        int(torch_ops.ModelKind.BOLTZ2), f_seq, 2, c_z, h_tri, d_tri, h_s, d_s,
        c_z * 2, c_s * 2, 1e-5, -1e6, True, False,
    )
    assert s_out.dtype == torch.float32
    assert z_out.dtype == torch.bfloat16
    assert tape.numel() == 0

    s_fake, z_fake, _ = torch_ops._pairformer_fwd_fake(
        s_bf.to(device="meta"), z_in.to(device="meta"), sm.to(device="meta"), pm.to(device="meta"),
        slab.to(device="meta"), ws.to(device="meta"),
        int(torch_ops.ModelKind.BOLTZ2), f_seq, 2, c_z, h_tri, d_tri, h_s, d_s,
        c_z * 2, c_s * 2, 1e-5, -1e6, True, False,
    )
    assert s_fake.dtype == torch.float32
    assert z_fake.dtype == torch.bfloat16


def test_w165_fix_grad_jax_and_sm90a_layernorm_regressions() -> None:
    grad_cpp = CORE_DIR / "engine" / "pf_grad_v1.cpp"
    jax_ffi_cpp = REPO_ROOT / "csrc" / "jax_ffi" / "pairformer_ffi.cpp"
    sm90_cu = CORE_DIR / "kernels" / "sm90a" / "pf_wide_diff_sm90a_tu.cu"

    # 1. [P1 #5] pf_grad_query_v1 rejects SINGLE_SEQ_FP32 and SINGLE_TRANS_FP32.
    grad_driver = r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include "abi/afm_pf_grad_v1.h"
#include "engine/pf_grad_v1.hpp"
using namespace ariax_formers::pf;
int main() {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = 90u;
  c.model_kind = AFM_PF_MODEL_BOLTZ2;
  c.num_blocks = 2u; c.L = 32u; c.B_samples = 1u;
  c.C_z = 128u; c.C_z_mid = 128u; c.C_s = 384u;
  c.H_tri = 4u; c.D_tri = 32u; c.H_s = 16u; c.D_s = 24u;
  c.trans_factor = 4u; c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 0.0f};
  c.norm_single = {AFM_PF_NORM_LN, 1u, 1u, 0u, 0.0f};
  c.norm_msa = {AFM_PF_NORM_LN, 0u, 0u, 0u, 0.0f};
  AfmPfGradSpecV1 sp{};
  sp.struct_bytes = sizeof(sp);
  sp.kind = AFM_PF_GRAD_KIND_PAIRFORMER;
  AfmPfGradSizesV1 gs{};
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
  assert(pf_grad_query_v1(&sp, &c, &gs) == AFM_PF_OK);
  for (uint64_t bad : {AFM_PF_OP_SINGLE_SEQ_FP32, AFM_PF_OP_SINGLE_TRANS_FP32}) {
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | bad;
    assert(pf_grad_query_v1(&sp, &c, &gs) == AFM_PF_ERR_UNSUPPORTED);
  }
  return 0;
}
"""
    # 2. [P0 #2] JAX FFI build_pf_config rejects SINGLE_SEQ_FP32 and SINGLE_TRANS_FP32.
    ffi_driver = r"""
#include <cassert>
#include <cstdint>
#include <string>
#include "jax_ffi/pairformer_ffi.cpp"
int main() {
  using namespace afm::jax_ffi::pf;
  AfmPfConfig cfg{};
  std::string err;
  auto call = [&](uint64_t flags) {
    err.clear();
    return build_pf_config(
        90, AFM_PF_MODEL_BOLTZ2,
        static_cast<int32_t>(flags & 0xFFFFFFFFULL),
        static_cast<int32_t>((flags >> 32) & 0xFFFFFFFFULL),
        1, 32, 1, 0, 128, 128, 384, 0, 4, 32, 16, 24, 0, 0, 4, 1e-5f,
        AFM_PF_NORM_LN, 1, &cfg, &err);
  };
  const uint64_t base = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
  assert(call(base));
  assert(!call(base | AFM_PF_OP_SINGLE_SEQ_FP32));
  assert(err.find("SINGLE_SEQ_FP32") != std::string::npos);
  assert(!call(base | AFM_PF_OP_SINGLE_TRANS_FP32));
  assert(err.find("SINGLE_TRANS_FP32") != std::string::npos);
  return 0;
}
"""
    # 3. [P1 #6] Hopper sm_90a LayerNorm uses two-pass centered variance (no E[x^2] - E[x]^2 cancellation).
    sm90_text = sm90_cu.read_text(encoding="utf-8")
    assert "tot_sq * inv_k - mean * mean" not in sm90_text
    m_fn = re.search(
        r"(template <uint32_t BM, uint32_t NTHREADS>\s*__device__ __forceinline__ void hw_compute_row_norm_stats\(.*?\n\})",
        sm90_text,
        flags=re.S,
    )
    assert m_fn is not None, "Missing hw_compute_row_norm_stats in pf_wide_diff_sm90a_tu.cu"
    ln_driver = (
        r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __restrict__
#define AFM_PF_NORM_IDENTITY 2
#define AFM_PF_NORM_LN 0
struct uint4 { uint32_t x, y, z, w; };
struct bf { uint16_t raw; };
inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline bf f2bf(float f) { uint32_t u = f2u(f); u += 0x7FFFu + ((u >> 16) & 1u); return {static_cast<uint16_t>(u >> 16)}; }
inline float hw_bf_lo(uint32_t p) { return u2f((p & 0xFFFFu) << 16); }
inline float hw_bf_hi(uint32_t p) { return u2f(p & 0xFFFF0000u); }
inline float hw_warp_sum(float v) { return v; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
"""
        + m_fn.group(1)
        + r"""
int main() {
  constexpr uint32_t K = 8u;  // n_u4 == 1 so lane 0 covers the entire row with identity warp_sum.
  std::vector<bf> row(K, f2bf(16384.0f));
  float mean = -1.0f, rstd = -1.0f;
  hw_compute_row_norm_stats<1u, 32u>(row.data(), 0u, 1u, K, AFM_PF_NORM_LN, 1e-5f, &mean, &rstd, 0u);
  assert(mean == 16384.0f);
  assert(std::fabs(rstd - (1.0f / std::sqrt(1e-5f))) < 1e-2f);
  // Half 16384, half 16512 (exact BF16) -> mean=16448, exact var=64^2=4096.
  for (uint32_t i = 0; i < K; ++i) row[i] = f2bf((i & 1u) ? 16512.0f : 16384.0f);
  hw_compute_row_norm_stats<1u, 32u>(row.data(), 0u, 1u, K, AFM_PF_NORM_LN, 1e-5f, &mean, &rstd, 0u);
  assert(mean == 16448.0f);
  assert(std::fabs(rstd - (1.0f / std::sqrt(4096.0f + 1e-5f))) < 1e-6f);
  // Also test constant non-power-of-two BF16 value where single-pass E[x^2]-E[x]^2 loses precision.
  const bf c_bf = f2bf(100000.0f);
  const float c_f = u2f(static_cast<uint32_t>(c_bf.raw) << 16);
  std::fill(row.begin(), row.end(), c_bf);
  hw_compute_row_norm_stats<1u, 32u>(row.data(), 0u, 1u, K, AFM_PF_NORM_LN, 1e-5f, &mean, &rstd, 0u);
  assert(mean == c_f);
  assert(std::fabs(rstd - (1.0f / std::sqrt(1e-5f))) < 1e-2f);
  return 0;
}
"""
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        g_src = td_p / "test_grad.cpp"
        g_exe = td_p / "test_grad"
        g_src.write_text(grad_driver, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
             "-I", str(CORE_DIR), str(g_src), str(grad_cpp), str(ENGINE_CPP),
             "-x", "c++", str(PF_FP32_CU), "-o", str(g_exe)],
            check=True,
        )
        subprocess.run([str(g_exe)], check=True)

        f_src = td_p / "test_ffi.cpp"
        f_exe = td_p / "test_ffi"
        f_src.write_text(ffi_driver, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
             "-I", str(REPO_ROOT / "csrc"), str(f_src), "-o", str(f_exe)],
            check=True,
        )
        subprocess.run([str(f_exe)], check=True)

        l_src = td_p / "test_ln.cpp"
        l_exe = td_p / "test_ln"
        l_src.write_text(ln_driver, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(l_src), "-o", str(l_exe)],
            check=True,
        )
        subprocess.run([str(l_exe)], check=True)

    # 4. [P1 #4] JAX pairformer_ops rejects SINGLE_SEQ_FP32 and SINGLE_TRANS_FP32 cleanly.
    from ariax_formers.jax import pairformer_ops as jax_pf_ops

    assert jax_pf_ops.AFM_PF_OP_SINGLE_SEQ_FP32 == (1 << 38)
    assert jax_pf_ops.AFM_PF_OP_SINGLE_TRANS_FP32 == (1 << 25)
    for bad_flag in (jax_pf_ops.AFM_PF_OP_SINGLE_SEQ_FP32, jax_pf_ops.AFM_PF_OP_SINGLE_TRANS_FP32):
        cfg = {
            "arch_id": 90,
            "model_kind": jax_pf_ops.AFM_PF_MODEL_BOLTZ2,
            "num_blocks": 1,
            "L": 8,
            "C_z": 16,
            "C_s": 16,
            "H_tri": 2,
            "D_tri": 8,
            "H_s": 2,
            "D_s": 8,
            "trans_factor": 2,
            "op_flags": jax_pf_ops.AFM_PF_OP_TRANS_SWIGLU | jax_pf_ops.AFM_PF_OP_SINGLE_APB | bad_flag,
        }
        with pytest.raises(ValueError, match="SINGLE_SEQ_FP32|SINGLE_TRANS_FP32"):
            jax_pf_ops.pack_pairformer_slab_jax([{}], cfg, use_native=False)
        with pytest.raises(ValueError, match="SINGLE_SEQ_FP32|SINGLE_TRANS_FP32"):
            jax_pf_ops._pack_blocks_native([{}], jax_pf_ops._normalize_cfg(cfg))
        with pytest.raises(ValueError, match="SINGLE_SEQ_FP32|SINGLE_TRANS_FP32"):
            jax_pf_ops._resolve_ffi_and_sizes(
                False, False, jax_pf_ops._normalize_cfg(cfg), {}, L=8
            )


def test_w165b_hopper_wide_default_off_and_fp32_apb_launch_bounds() -> None:
    # Fix 1: AFM_HOPPER_WIDE defaults to OFF on sm_90a; opt-in strictly via on|1|true|profile.
    eng = ENGINE_CPP.read_text(encoding="utf-8")
    assert "pf_hopper_wide_enabled(stream)" in eng
    assert "pf_hopper_wide_enabled(s)" in eng
    assert eng.count("pf_hopper_wide_enabled(") == 5  # 1 def + 4 call sites
    assert 'ariax_formers::afm_getenv("AFM_HOPPER_WIDE", nullptr)' in eng
    assert "cudaStreamIsCapturing(stream, &cap)" in eng

    m_parse = re.search(
        r"(inline bool pf_hopper_wide_eq_ci\(.*?inline bool pf_parse_hopper_wide_enabled\(.*?\n\})",
        eng,
        flags=re.S,
    )
    assert m_parse is not None, "Missing pf_parse_hopper_wide_enabled helper"
    driver = (
        "#include <cassert>\n#include <cstdio>\n"
        + m_parse.group(1)
        + """
int main() {
  // Default OFF (including unset, empty, off, 0, false, auto, unknown).
  assert(!pf_parse_hopper_wide_enabled(nullptr));
  assert(!pf_parse_hopper_wide_enabled(""));
  assert(!pf_parse_hopper_wide_enabled("off"));
  assert(!pf_parse_hopper_wide_enabled("OFF"));
  assert(!pf_parse_hopper_wide_enabled("0"));
  assert(!pf_parse_hopper_wide_enabled("false"));
  assert(!pf_parse_hopper_wide_enabled("auto"));
  assert(!pf_parse_hopper_wide_enabled("AUTO"));
  assert(!pf_parse_hopper_wide_enabled("maybe"));
  // Explicit opt-in only via on|1|true|profile (case-insensitive).
  assert(pf_parse_hopper_wide_enabled("on"));
  assert(pf_parse_hopper_wide_enabled("ON"));
  assert(pf_parse_hopper_wide_enabled("1"));
  assert(pf_parse_hopper_wide_enabled("true"));
  assert(pf_parse_hopper_wide_enabled("True"));
  assert(pf_parse_hopper_wide_enabled("profile"));
  assert(pf_parse_hopper_wide_enabled("PROFILE"));
  std::printf("HOPPER_WIDE_DEFAULT_OFF_OK\\n");
  return 0;
}
"""
    )
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "test_hw_gate.cpp"
        exe = td_p / "test_hw_gate"
        src.write_text(driver, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert "HOPPER_WIDE_DEFAULT_OFF_OK" in out.stdout

    # Fix 3: single_apb_attn_f32_kernel uses __launch_bounds__(128, 6) (80 regs max, 0 B spill on sm_90a).
    cu = PF_FP32_CU.read_text(encoding="utf-8")
    assert "__launch_bounds__(128, 6) single_apb_attn_f32_kernel(" in cu
    assert "__launch_bounds__(128) single_apb_attn_f32_kernel(" not in cu
