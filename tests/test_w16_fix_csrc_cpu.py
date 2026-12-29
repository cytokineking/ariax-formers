# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave 16 Astra Audit Seat A (`csrc/`) regression tests."""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY_ROOT = ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from ariax_formers.metal import mps_build


def _has_live_mps() -> bool:
    if not mps_build.is_macos_arm64():
        return False
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


requires_live_mps = pytest.mark.skipif(not _has_live_mps(), reason="No live Apple Silicon MPS device")


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_seat_a_source_audits_cuda_and_abi() -> None:
    # P0 #1: edge_ptr_aligned_host_or_dev marked __host__ __device__ (guarded for host stubs).
    sparse = _read("csrc/core/kernels/common/sparse_edge_tu.cu")
    assert re.search(
        r"#if\s+defined\(__CUDACC__\)\s*\|\|\s*defined\(__host__\)\s*\n__host__\s+__device__\s*\n#endif\s*\n__forceinline__\s+bool\s+edge_ptr_aligned_host_or_dev",
        sparse,
    )
    # P1 #17: scalar-gate warp shuffle executes BEFORE `if (!has_c) continue;`.
    m_shfl = re.search(r"if\s+constexpr\s*\(HasGate\s*&&\s*ScalarGate\)\s*\{\s*\n\s*g_sc\s*=\s*edge_shfl\(", sparse)
    assert m_shfl is not None
    m_hasc = sparse.find("if (!has_c) continue;", m_shfl.start())
    assert m_hasc > m_shfl.start() and (m_hasc - m_shfl.start()) < 200

    # P0 #2, P1 #19, P1 #20, P1 #22: diffusion_200step.{cuh,cu}.
    diff_h = _read("csrc/core/kernels/common/diffusion_200step.cuh")
    diff_cu = _read("csrc/core/kernels/common/diffusion_200step_tu.cu")
    assert "#if CUDART_VERSION >= 13000\n  e = cudaGraphAddNode(&cond_node, outer, nullptr, nullptr, 0, &cparams);" in diff_cu
    assert "#else\n  e = cudaGraphAddNode(&cond_node, outer, nullptr, 0, &cparams);" in diff_cu
    for field in ("int32_t lda = 0;", "int32_t ldb = 0;", "int32_t ldc = 0;"):
        assert field in diff_h
    assert "lda == o.lda && ldb == o.ldb && ldc == o.ldc" in diff_h
    assert "if (lda != o.lda) return lda < o.lda;" in diff_h
    assert "if (ldb != o.ldb) return ldb < o.ldb;" in diff_h
    assert "return ldc < o.ldc;" in diff_h
    assert "const PfDiffLtAlgoKey key{dev, M, N, K, dtype, transA, transB, arch_id, lda, ldb, ldc};" in diff_cu
    assert "if (cap_status != cudaStreamCaptureStatusNone) return AFM_PF_ERR_CAPTURE_UNSAFE;" in diff_cu
    assert "AFM_PF_EXPORT int32_t afm_diff_while_graph_step_check(" in diff_h
    assert "AFM_PF_EXPORT int32_t afm_diff_while_graph_build_hook(" in diff_h
    assert 'extern "C" AFM_PF_EXPORT int32_t afm_diff_while_graph_step_check(' in diff_cu
    assert 'extern "C" AFM_PF_EXPORT int32_t afm_diff_while_graph_build_hook(' in diff_cu

    # P0 #3: C++20 feature guard for MPSStream::markWorkEncoded().
    mps_mm = _read("csrc/torch_mps_ext/afm_torch_mps_bridge.mm")
    assert "if constexpr (requires { stream->markWorkEncoded(); })" in mps_mm

    # P0 #4, P1 #9, P1 #10, P1 #11, P1 #12, P1 #13, P1 #16: msa_diff_atom_bwd_tu.cu.
    mda = _read("csrc/core/kernels/common/msa_diff_atom_bwd_tu.cu")
    assert "delta_f32[(b * H + h) * T + i] = sum;" in mda
    assert "dy_hd, qkvg_attn_use, o_f32, do_f32, dqkvg, delta_f32, BL, p.L, p.H_s, p.D_s, p.has_gate, 4u);" in mda
    assert "dy_hd, qkvg_use, o_f32, do_f32, dqkvg, delta_f32, BN, p.N_atoms, p.H_a, p.D_a, p.has_gate, 4u);" in mda
    assert "dy_hd, qkv_rope, o_f32, do_f32, dqkv_rope, delta_f32, BN, p.N_atoms, p.H_a, p.D_a, p.has_gate, qkv_mult);" in mda
    assert "if (qkv_mult == 4u) {\n          dqkvg[base_qkvg + 3ULL * HD + d] = mda_f2bf(0.0f);\n        }" in mda
    assert mda.count("p.kv_s_ln_s") >= 3
    assert "mda_copy_mask_zero_rows_kernel" in mda
    assert "if (q_window_start != nullptr) return AFM_PF_ERR_UNSUPPORTED;" in mda
    assert "item < 2ULL * total_qh; item += stride" in mda
    assert "qrow < total; qrow += stride" in mda
    # P1 #6: logical byte counts for caller-owned D2D copies.
    assert "cudaMemcpyAsync(m_out, m_in, static_cast<size_t>(m_raw_b)" in mda
    assert "cudaMemcpyAsync(z_out, zp, static_cast<size_t>(z_raw_b)" in mda
    assert "cudaMemcpyAsync(dz_in, dz_tmp, static_cast<size_t>(z_raw_b)" in mda

    # P1 #9: double-barrier on scratch[0]/smem[0] reductions across CUDA and Metal.
    for path, sym, barrier in (
        ("csrc/core/kernels/common/msa_diff_atom_bwd_tu.cu", "smem[0]", "__syncthreads();"),
        ("csrc/core/kernels/common/pairformer_bwd_tu.cu", "smem[0]", "__syncthreads();"),
        ("csrc/metal_core/afm_metal_kernels.metal", "scratch[0]", "threadgroup_barrier(mem_flags::mem_threadgroup);"),
    ):
        txt = _read(path)
        pat = re.escape(f"const float out = {sym};") if path.endswith(".cu") else re.escape(f"float out = {sym};")
        assert re.search(pat + r"\s*\n\s*" + re.escape(barrier) + r"\s*\n\s*return out;", txt), path

    # P1 #18: missing slab overlap checks in pf_grad_v1.cpp.
    pf_grad = _read("csrc/core/engine/pf_grad_v1.cpp")
    assert "grad_ranges_overlap(call->tape.ptr, call->tape.bytes, call->slab, call->slab_bytes)" in pf_grad
    assert "grad_ranges_overlap(call->cublas_ws.ptr, call->cublas_ws.bytes, call->slab, call->slab_bytes)" in pf_grad
    assert "if (call->dx_cond != nullptr || call->dx_bias != nullptr) return AFM_PF_ERR_UNSUPPORTED;" in pf_grad
    assert "grad_d2d(slot, zi, z_raw_b, s);" in pf_grad
    assert "grad_d2d(slot, mi, m_raw_b, s);" in pf_grad

    # P1 #21: W8 pack mutex spans full clear->kernel->D2H->sync->readback interval.
    w8_cu = _read("csrc/core/kernels/common/w8a16_dequant_gemm_tu.cu")
    m_lk = w8_cu.find("std::lock_guard<std::mutex> lk(slot->mu);")
    m_sync = w8_cu.find("cudaStreamSynchronize(stream)", m_lk)
    m_bad = w8_cu.find("if (host_bad != 0u)", m_sync)
    assert 0 <= m_lk < m_sync < m_bad

    # P0 #5, P1 #23-#27: afm_torch_bridge.cpp.
    bridge = _read("csrc/torch_ext/afm_torch_bridge.cpp")
    assert "validate_pf_grad_tensors(" in bridge
    assert "accum_dx ? at::zeros_like(ref) : at::empty_like(ref)" in bridge
    assert "const bool require_dx_aux_buf = pf_has_single || (spec.kind == AFM_PF_GRAD_KIND_MSA);" in bridge
    assert 'TORCH_CHECK(!src_w.requires_grad(), "W8 precision firewall:' in bridge
    assert 'TORCH_CHECK(!src_bias->requires_grad(), "W8 precision firewall:' in bridge
    assert 'TORCH_CHECK(!x_in.requires_grad(), "W8 precision firewall:' in bridge
    assert 'TORCH_CHECK(in_features > 0 && out_features > 0,' in bridge
    assert "z_in.size(1) == z_in.size(2)" in bridge
    assert "const at::ScalarType io_dt = bf16_io ? at::kBFloat16 : at::kFloat;" in bridge

    # P1 #28: Metal MPNN bounds-checks `node` against `L`.
    metal_k = _read("csrc/metal_core/afm_metal_kernels.metal")
    assert "int node_raw = order[bL + step];\n        if (node_raw < 0 || uint(node_raw) >= L) continue;" in metal_k

    # P1 #30: Metal valid_span verifies MTLBuffer.length.
    metal_mm = _read("csrc/metal_core/afm_metal_core.mm")
    assert "if (s.offset > buf_len || s.bytes > buf_len - s.offset)" in metal_mm


def test_pf_grad_validation_and_msa_workspace_query_cpu() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        src = td_p / "w16_fix_host.cpp"
        bin_p = td_p / "w16_fix_host"
        src.write_text(
            r"""
#include <cassert>
#include <cstdio>
#include <cstdint>
#include "afm_pairformer_v2_api.h"
#include "afm_pf_grad_v1.h"
#include "msa_diff_atom_bwd.cuh"

int main() {
  using namespace ariax_formers::pf;
  // Base valid config.
  AfmPfConfig cfg{};
  cfg.struct_bytes = sizeof(AfmPfConfig);
  cfg.arch_id = 120u;
  cfg.model_kind = AFM_PF_MODEL_BOLTZ2;
  cfg.num_blocks = 4u;
  cfg.L = 32u;
  cfg.B_samples = 2u;
  cfg.N_msa = 8u;
  cfg.C_z = 32u;
  cfg.C_z_mid = 32u;
  cfg.C_s = 64u;
  cfg.C_m = 32u;
  cfg.H_tri = 2u;
  cfg.D_tri = 16u;
  cfg.H_s = 2u;
  cfg.D_s = 32u;
  cfg.H_m = 2u;
  cfg.D_m = 16u;
  cfg.trans_factor = 4u;
  cfg.op_flags = AFM_PF_OP_SINGLE_APB | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN;
  cfg.ln_eps_f32 = 1e-5f;

  // P1 #7: MSA query must include outer 2*z_b + 2*m_b ping-pong allocation + OPM/PWA/trans fwd sub-workspace.
  {
    AfmPfConfig mcfg = cfg;
    mcfg.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
    mcfg.L = 64u;
    mcfg.B_samples = 1u;
    mcfg.N_msa = 19u;  // non-multiple-of-16 depth exercises N16 padding
    mcfg.C_z = 256u;
    mcfg.C_z_mid = 256u;
    mcfg.C_s = 0u;
    mcfg.C_m = 64u;
    mcfg.H_tri = 10u;
    mcfg.D_tri = 32u;
    mcfg.H_s = 0u;
    mcfg.D_s = 0u;
    mcfg.H_m = 8u;
    mcfg.D_m = 32u;
    mcfg.op_flags = AFM_PF_OP_TRANS_SWIGLU;
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_MSA;
    sp.segment_blocks = 2u;
    AfmPfGradSizesV1 gs{};
    const int32_t qrc = afm_pf_grad_query_v1(&sp, &mcfg, &gs);
    if (qrc != AFM_PF_OK) { std::fprintf(stderr, "MSA qrc=%d\n", qrc); return 2; }
    const auto align256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
    const uint64_t z_b = align256(static_cast<uint64_t>(mcfg.L) * mcfg.L * mcfg.C_z * 2ULL);
    const uint64_t m_b = align256(static_cast<uint64_t>(mcfg.N_msa) * mcfg.L * mcfg.C_m * 2ULL);
    const uint64_t n16 = ((static_cast<uint64_t>(mcfg.N_msa) + 15ULL) / 16ULL) * 16ULL;
    const uint64_t opm_fwd = align256(n16 * mcfg.L * 32ULL * 2ULL) * 2ULL;
    const uint64_t opm_bwd = pf_opm_bwd_scratch_bytes(mcfg.L, mcfg.N_msa, mcfg.C_m, mcfg.C_z, 32u);
    const uint64_t pwa_bwd = pf_msa_pwa_bwd_scratch_bytes(mcfg.L, mcfg.N_msa, mcfg.C_m, mcfg.C_z, mcfg.H_m, mcfg.D_m);
    const uint64_t min_bwd_sub = (opm_bwd > pwa_bwd) ? opm_bwd : pwa_bwd;
    assert(gs.fwd_scratch_bytes >= 4ULL * z_b + 3ULL * m_b + opm_fwd);
    assert(gs.bwd_scratch_bytes >= 8ULL * z_b + 5ULL * m_b + min_bwd_sub);
    // Reject non-MSA model_kind and SINGLE_APB on MSA kind.
    AfmPfConfig bad_m = mcfg;
    bad_m.model_kind = AFM_PF_MODEL_BOLTZ2;
    assert(afm_pf_grad_query_v1(&sp, &bad_m, &gs) == AFM_PF_ERR_INVALID_ARG);
    bad_m = mcfg;
    bad_m.op_flags |= AFM_PF_OP_SINGLE_APB;
    assert(afm_pf_grad_query_v1(&sp, &bad_m, &gs) == AFM_PF_ERR_UNSUPPORTED);
  }

  // P1 #8: AtomSWA rejects double-gate mode 1.
  {
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_ATOM_SWA;
    sp.n_atoms = 64u;
    sp.ffn_mode = 1u;
    sp.flags = AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP;
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &cfg, &gs) == AFM_PF_ERR_UNSUPPORTED);
  }

  // P1 #14: Incompatible c_s_cond override & FFN projection count rejected.
  {
    AfmPfConfig dcfg = cfg;
    dcfg.model_kind = AFM_PF_MODEL_DIFFUSION;
    dcfg.N_msa = 0u;
    dcfg.C_m = 0u;
    dcfg.H_m = 0u;
    dcfg.D_m = 0u;
    dcfg.C_z = 256u;
    dcfg.C_z_mid = 256u;
    dcfg.C_s = 768u;
    dcfg.H_tri = 10u;
    dcfg.D_tri = 32u;
    dcfg.H_s = 16u;
    dcfg.D_s = 48u;
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_DIFF;
    sp.c_s_cond = 384u;  // slab built with C_s=768
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &dcfg, &gs) == AFM_PF_ERR_INVALID_ARG);
    sp.c_s_cond = 0u;
    sp.ffn_mode = 1u;  // slab built without DOUBLE_GATE
    assert(afm_pf_grad_query_v1(&sp, &dcfg, &gs) == AFM_PF_ERR_INVALID_ARG);
    sp.ffn_mode = 0u;
    const int32_t drc = afm_pf_grad_query_v1(&sp, &dcfg, &gs);
    if (drc != AFM_PF_OK) { std::fprintf(stderr, "DIFF qrc=%d\n", drc); return 3; }
  }

  // P1 #15: AtomSWA rejects odd head dim and unsupported rope_width.
  {
    AfmPfGradSpecV1 sp{};
    sp.struct_bytes = sizeof(sp);
    sp.kind = AFM_PF_GRAD_KIND_ATOM_SWA;
    sp.n_atoms = 64u;
    sp.flags = AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP;
    sp.rope_width = 1u;  // D_s=32 requires >= 16 (and exact 16 or 32)
    AfmPfGradSizesV1 gs{};
    assert(afm_pf_grad_query_v1(&sp, &cfg, &gs) == AFM_PF_ERR_INVALID_ARG);
    sp.rope_width = 16u;
    sp.rope_layout = 0u;
    assert(afm_pf_grad_query_v1(&sp, &cfg, &gs) == AFM_PF_OK);
    sp.rope_layout = 1u;
    assert(afm_pf_grad_query_v1(&sp, &cfg, &gs) == AFM_PF_ERR_INVALID_ARG);
    sp.rope_width = 32u;
    assert(afm_pf_grad_query_v1(&sp, &cfg, &gs) == AFM_PF_OK);
    AfmPfConfig odd_cfg = cfg;
    odd_cfg.C_s = 66u;  // invalid mod-8 too, use 120 = 8*15? Keep C_s%8==0: H_s=8, D_s=15
    odd_cfg.C_s = 120u;
    odd_cfg.H_s = 8u;
    odd_cfg.D_s = 15u;
    sp.rope_width = 0u;
    assert(afm_pf_grad_query_v1(&sp, &odd_cfg, &gs) == AFM_PF_ERR_INVALID_ARG);
  }

  std::puts("W16_FIX_HOST_OK");
  return 0;
}
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
                f"-I{ROOT / 'csrc/core/abi'}",
                f"-I{ROOT / 'csrc/core/core'}",
                f"-I{ROOT / 'csrc/core/engine'}",
                f"-I{ROOT / 'csrc/core/kernels/common'}",
                str(ROOT / "csrc/core/core/afm_pf_grad_api.cpp"),
                str(ROOT / "csrc/core/engine/pf_grad_v1.cpp"),
                str(ROOT / "csrc/core/engine/pairformer_engine.cpp"),
                str(src),
                "-o",
                str(bin_p),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"compile failed:\n{res.stderr}"
        run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False)
        assert run.returncode == 0 and "W16_FIX_HOST_OK" in run.stdout, run.stderr


@requires_live_mps
def test_metal_mps_zero_width_and_mpnn_guards() -> None:
    import torch

    res = mps_build.build_metal_mps_backend(werror=True)
    mps_build.load_metal_mps_ext()
    op = torch.ops.ariax_formers_mps

    # P1 #27: zero-width trailing dims rejected cleanly before integer division.
    z0 = torch.empty((2, 0), device="mps", dtype=torch.float32)
    w = torch.ones((4, 4), device="mps", dtype=torch.float32)
    ln = torch.ones((4,), device="mps", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="trailing dim"):
        op.pair_swiglu(z0, None, None, w, w, w, None, None, 1e-5)
    with pytest.raises(RuntimeError, match="trailing dim"):
        op.trimul_in_pre(z0, z0, z0, z0, None)
    with pytest.raises(RuntimeError, match="trailing dim"):
        op.trimul_in_fused(z0, None, ln, ln, w, None, w, None, w, None, w, None, False, 1e-5)
    with pytest.raises(RuntimeError, match="trailing dim"):
        op.trimul_out_gate(z0, ln, ln, None, None, z0, None, 1e-5)

    # P1 #28 & #29: MPNN rejects FP32 order tensor and noncontiguous mutable tensors.
    B, L, K, C, FF, V = 1, 4, 2, 8, 16, 4
    h_V = torch.zeros((B, L, C), device="mps", dtype=torch.float32)
    h_E = torch.zeros((B, L, K, C), device="mps", dtype=torch.float32)
    E_idx = torch.zeros((B, L, K), device="mps", dtype=torch.int32)
    h_S = torch.zeros((B, L, C), device="mps", dtype=torch.float32)
    decided = torch.zeros((B, L), device="mps", dtype=torch.uint8)
    order_i32 = torch.tensor([[0, 1, 2, 3]], device="mps", dtype=torch.int32)
    order_f32 = order_i32.float()
    w1 = torch.zeros((C, 4 * C), device="mps", dtype=torch.float32)
    b_c = torch.zeros((C,), device="mps", dtype=torch.float32)
    w_cc = torch.zeros((C, C), device="mps", dtype=torch.float32)
    w_ff1 = torch.zeros((FF, C), device="mps", dtype=torch.float32)
    b_ff = torch.zeros((FF,), device="mps", dtype=torch.float32)
    w_ff2 = torch.zeros((C, FF), device="mps", dtype=torch.float32)
    w_out = torch.zeros((V, C), device="mps", dtype=torch.float32)
    b_v = torch.zeros((V,), device="mps", dtype=torch.float32)
    ln1 = torch.ones((C,), device="mps", dtype=torch.float32)
    ln0 = torch.zeros((C,), device="mps", dtype=torch.float32)

    common = (h_E, E_idx)
    tail = (
        w1, b_c, w_cc, b_c, w_cc, b_c, ln1, ln0,
        w_ff1, b_ff, w_ff2, b_c, ln1, ln0, w_out, b_v,
        None, None, None, None, V, 0, L, 0, False, 1.0, 1.0, 1e-5,
    )
    with pytest.raises(RuntimeError, match="order tensor must be int32"):
        op.mpnn_decode(h_V, *common, h_S, decided, order_f32, *tail)

    h_V_nc = torch.zeros((B, C, L), device="mps", dtype=torch.float32).transpose(1, 2)
    assert not h_V_nc.is_contiguous()
    with pytest.raises(RuntimeError, match="mutable h_V must be a contiguous"):
        op.mpnn_decode(h_V_nc, *common, h_S, decided, order_i32, *tail)

    h_S_nc = torch.zeros((B, C, L), device="mps", dtype=torch.float32).transpose(1, 2)
    with pytest.raises(RuntimeError, match="mutable h_S must be a contiguous"):
        op.mpnn_decode(h_V, *common, h_S_nc, decided, order_i32, *tail)

    dec_nc = torch.zeros((B, L * 2), device="mps", dtype=torch.uint8)[:, ::2]
    assert not dec_nc.is_contiguous()
    with pytest.raises(RuntimeError, match="mutable decided must be a contiguous"):
        op.mpnn_decode(h_V, *common, h_S, dec_nc, order_i32, *tail)

    # P1 #28 live kernel check: OOB order entries are skipped safely without corrupting valid nodes.
    order_oob = torch.tensor([[999, -1, 2, 0]], device="mps", dtype=torch.int32)
    tokens, _ = op.mpnn_decode(h_V, *common, h_S, decided, order_oob, *tail)
    torch.mps.synchronize()
    assert int(decided[0, 0].item()) == 1
    assert int(decided[0, 2].item()) == 1
    assert int(decided[0, 1].item()) == 0
    assert int(decided[0, 3].item()) == 0
    assert tokens.shape == (B, L)

    # P1 #30: Direct native ABI check that valid_span rejects offsets/lengths past MTLBuffer.length.
    assert res.core_dylib.is_file()
    with tempfile.TemporaryDirectory() as td:
        mm_src = pathlib.Path(td) / "span_oob.mm"
        mm_bin = pathlib.Path(td) / "span_oob"
        mm_src.write_text(
            r"""
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include "afm_metal_v1.h"

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    assert(dev != nil);
    assert(afm_metal_init_v1((__bridge void*)dev, nullptr, nullptr) == AFM_METAL_OK);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLBuffer> tiny = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ok = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

    AfmMetalPairSwigluDescV1 d{};
    d.struct_bytes = sizeof(d);
    d.version = AFM_METAL_VERSION;
    d.dtype = AFM_METAL_DTYPE_FP32;
    d.M = 1u; d.C = 4u; d.H = 4u; d.eps = 1e-5f;
    // Declared bytes=64 exceeds tiny.length=16!
    d.x = AfmMetalSpanV1{(__bridge void*)tiny, 0u, 64u};
    d.w_gate = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    d.w_value = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    d.w_down = AfmMetalSpanV1{(__bridge void*)ok, 0u, 64u};
    d.out = AfmMetalSpanV1{(__bridge void*)ok, 0u, 16u};
    assert(afm_metal_pair_swiglu_v1((__bridge void*)enc, &d) == AFM_METAL_ERR_ALIGNMENT);

    // Valid length but offset + bytes exceeds tiny.length=16!
    d.x = AfmMetalSpanV1{(__bridge void*)tiny, 12u, 16u};
    assert(afm_metal_pair_swiglu_v1((__bridge void*)enc, &d) == AFM_METAL_ERR_ALIGNMENT);

    // offset > length!
    d.x = AfmMetalSpanV1{(__bridge void*)tiny, 32u, 16u};
    assert(afm_metal_pair_swiglu_v1((__bridge void*)enc, &d) == AFM_METAL_ERR_ALIGNMENT);

    [enc endEncoding];
    std::puts("SPAN_OOB_OK");
  }
  return 0;
}
""",
            encoding="utf-8",
        )
        c_res = subprocess.run(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                f"-I{ROOT / 'csrc/metal_core'}",
                str(mm_src), str(res.core_dylib),
                f"-Wl,-rpath,{res.core_dylib.parent}",
                "-framework", "Metal", "-framework", "Foundation",
                "-o", str(mm_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert c_res.returncode == 0, f"span_oob compile failed:\n{c_res.stderr}"
        r_run = subprocess.run([str(mm_bin)], capture_output=True, text=True, check=False)
        assert r_run.returncode == 0 and "SPAN_OOB_OK" in r_run.stdout, r_run.stderr
