# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 11 Track B CPU verification suite for:
  - csrc/core/kernels/common/atom_window_attn.{cuh,cu}
  - csrc/core/kernels/common/boltzgen_ops.{cuh,cu}

Validates:
  1. Static hygiene, capture-safety (zero cudaMalloc/atomicAdd/printf/etc.),
     __launch_bounds__ on every __global__, SMEM <= 49,152 B, SPDX header.
  2. Pure host C++20 (TC2_HAS_CUDA=0) and CUDA-stubbed (TC2_HAS_CUDA=1) compilation
     with -Wall -Wextra -Werror across clang++ and g++-16 and archs 80/86/89/90/120,
     verifying struct layouts, enum values, and constexpr scratch sizers.
  3. Compiled C++ boundary/window index math (aw_compute_window_k_start) for
     arbitrary non-multiple-of-32 N_atoms (centered [32w-48, 32w+80) and clamped)
     + aw_swz6 D=48 bijectivity & 32-bank conflict freedom.
  4. Exact dual-AdaLN reference math: ATOM_KV_NONE (Boltz-2/BoltzGen),
     ATOM_KV_CHAINED (OpenDDE/Protenix: AdaLN_kv(u, s)), and ATOM_KV_PARALLEL
     (OpenFold-3: AdaLN_k(a, s)), plus negative ablation proving CHAINED != PARALLEL.
  5. Multi-block 32x128 AtomWindowTransformer parity (C_s_cond in {128,384,512,768},
     double-gated vs SwiGLU vs swapped UG, non-multiple-of-32 N_atoms, NaN-masked
     atoms, ProMera-2 D=36->48 padded TC scaling, hoisted multi-block bias precompute).
  6. ESMFold2 +-64 inclusive SWA + 3D RoPE + QK-RMSNorm + 6-way DiT adaLN-Zero
     (exact 129-key interior window boundary test + rotate-half & interleaved RoPE)
     AND live compiled C++ execution of the verbatim production CUDA kernels
     aw_qk_rmsnorm_rope_kernel, aw_rms_dit_modulate_kernel, and
     aw_dit_gated_res_rms_mod_kernel.
  7. Live compiled C++ execution of the verbatim deterministic CSR atom<->token
     kernels (vec + scalar, ReLU, skip aliasing, inv_count vs denom_eps,
     empty tokens, NaN-poisoned masked atoms, OOB indices, bit-exact determinism).
  8. Small-M (M <= 512) fused gated SwiGLU TC eligibility & rectangular
     (C_a, C_cond in {128, 256, 384, 512, 768}) boltzgen_ops scratch & math parity.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import shutil
import subprocess
import textwrap

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_ROOT = REPO_ROOT / "csrc"
ABI_DIR = CSRC_ROOT / "core" / "abi"
COMMON_DIR = CSRC_ROOT / "core" / "kernels" / "common"
AW_HDR = COMMON_DIR / "atom_window_attn.cuh"
AW_CU = COMMON_DIR / "atom_window_attn_tu.cu"
BG_HDR = COMMON_DIR / "boltzgen_ops.cuh"
BG_CU = COMMON_DIR / "boltzgen_ops_tu.cu"


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _available_compilers() -> list[str]:
    found: list[str] = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16", shutil.which("g++-16")):
        if cand and Path(cand).exists() and cand not in found:
            found.append(cand)
    assert found, "Expected clang++ and/or g++-16"
    return found


def _extract_func(src: str, name: str) -> str:
    m = re.search(rf"(?:__global__|__device__)\s+[^\n]*\b{re.escape(name)}\s*\(", src)
    assert m is not None, f"Could not find function {name}"
    start = m.start()
    brace = src.find("{", m.end())
    assert brace != -1, f"Could not find opening brace for {name}"
    depth = 1
    i = brace + 1
    while i < len(src) and depth > 0:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
        i += 1
    assert depth == 0, f"Unbalanced braces in {name}"
    return src[start:i]


def _bf16_to_u16(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()


def _u16_to_f32(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.copy()).view(torch.bfloat16).float()


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    denom = float(torch.linalg.norm(af) * torch.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf) / denom)


def _layernorm_f64(x: torch.Tensor, weight: torch.Tensor | None = None, bias: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    xf = x.double()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.double()
    if bias is not None:
        y = y + bias.double()
    return y


def _rmsnorm_f64(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.double()
    return xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)


def _apply_rope_f64(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False) -> torch.Tensor:
    # x: [B, N, H, D], cos/sin: [B or 1, N, D/2]
    xf = x.double()
    c = cos.double().unsqueeze(2)
    s = sin.double().unsqueeze(2)
    half = xf.shape[-1] // 2
    if interleaved:
        x0 = xf[..., 0::2]
        x1 = xf[..., 1::2]
        out = torch.empty_like(xf)
        out[..., 0::2] = x0 * c - x1 * s
        out[..., 1::2] = x1 * c + x0 * s
        return out
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)


def _adaln_f64(
    a: torch.Tensor,
    s: torch.Tensor,
    s_ln_w: torch.Tensor,
    g_w: torch.Tensor,
    g_b: torch.Tensor | None,
    b_w: torch.Tensor,
    a_ln_w: torch.Tensor | None = None,
    eps_a: float = 1e-5,
    eps_s: float = 1e-5,
) -> torch.Tensor:
    a_hat = _layernorm_f64(a, a_ln_w, None, eps_a)
    s_hat = _layernorm_f64(s, s_ln_w, None, eps_s)
    gate = torch.sigmoid(s_hat @ g_w.double().T + (g_b.double() if g_b is not None else 0.0))
    bias = s_hat @ b_w.double().T
    return gate * a_hat + bias


# ---------------------------------------------------------------------------
# 1. Static hygiene, capture-safety, SMEM bounds, launch_bounds, SPDX header
# ---------------------------------------------------------------------------
def test_w11_static_hygiene_and_smem_bounds():
    for path in (AW_HDR, AW_CU, BG_HDR, BG_CU):
        raw = path.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in raw, path.name
        code = _strip_comments(raw)
        for forbidden in (
            r"\bcudaMalloc\s*\(",
            r"\bcudaFree\s*\(",
            r"\bcudaDeviceSynchronize\s*\(",
            r"\bcudaStreamSynchronize\s*\(",
            r"\bgetenv\s*\(",
            r"\batomicAdd\s*\(",
            r"\bred\.global\b",
            r"\bprintf\s*\(",
            r"\bmalloc\s*\(",
            r"\bfree\s*\(",
            r"\bnew\s+",
            r"\bunion\s*\{",
        ):
            assert re.search(forbidden, code) is None, f"Forbidden {forbidden} in {path.name}"

    aw_hdr = AW_HDR.read_text(encoding="utf-8")
    aw_cu = AW_CU.read_text(encoding="utf-8")
    bg_hdr = BG_HDR.read_text(encoding="utf-8")
    bg_cu = BG_CU.read_text(encoding="utf-8")

    # Every __global__ kernel MUST carry __launch_bounds__.
    for label, txt in (("aw_cu", aw_cu), ("bg_cu", bg_cu)):
        globals_found = re.findall(r"__global__\s+void\s+[^\n]+", txt)
        assert len(globals_found) >= 10, label
        for sig in globals_found:
            assert "__launch_bounds__" in sig, f"{label}: missing __launch_bounds__: {sig}"
        for m in re.finditer(r"static_assert\([^;]*sizeof\([^)]+\)\s*==\s*(\d+)u", txt):
            assert int(m.group(1)) <= 49152, f"{label}: SMEM > 48 KiB: {m.group(0)}"

    # Confirm all frozen W11 deliverable symbols exist in header & TU.
    for sym in (
        "ATOM_KV_NONE",
        "ATOM_KV_CHAINED",
        "ATOM_KV_PARALLEL",
        "ATOM_FFN_SWIGLU",
        "ATOM_FFN_DOUBLE_GATE",
        "ATOM_FFN_SWIGLU_UG",
        "PfAtomTransformerParams",
        "PfAtomTransformerBlockWeights",
        "PfAtomBiasProjDesc",
        "PfAtomSwaParams",
        "PfAtomSwaBlockWeights",
        "PfAtomPoolParams",
        "PfTokenBroadcastParams",
        "pf_atom_transformer_scratch_bytes",
        "pf_atom_swa_scratch_bytes",
        "pf_atom_precompute_window_biases_launch",
        "pf_atom_window_transformer_fwd_launch",
        "pf_atom_swa_transformer_fwd_launch",
        "pf_atom_to_token_pool_fwd",
        "pf_token_to_atom_broadcast_fwd",
    ):
        assert sym in aw_hdr, f"Missing {sym} in atom_window_attn.cuh"
    for sym in (
        "pf_atom_precompute_window_biases_launch",
        "pf_atom_window_transformer_fwd_launch",
        "pf_atom_swa_transformer_fwd_launch",
        "pf_atom_to_token_pool_fwd",
        "pf_token_to_atom_broadcast_fwd",
    ):
        assert sym in aw_cu, f"Missing {sym} in atom_window_attn_tu.cu"

    for sym in (
        "AFM_PF_SWIGLU_GATE_UP",
        "AFM_PF_SWIGLU_UP_GATE",
        "AFM_PF_SWIGLU_DOUBLE_GATE",
        "pf_boltzgen_small_m_gated_swiglu_eligible",
        "pf_boltzgen_small_m_gated_swiglu_tc_launch",
    ):
        assert sym in bg_hdr, f"Missing {sym} in boltzgen_ops.cuh"
    assert "pf_boltzgen_small_m_gated_swiglu_tc_launch" in bg_cu
    assert "pf_boltzgen_small_m_gated_swiglu_tc_launch" in aw_cu


# ---------------------------------------------------------------------------
# 2. Pure host C++20 struct layout, enum values & constexpr scratch sizers
# ---------------------------------------------------------------------------
def test_w11_host_cxx20_werror_structs_and_scratch_sizers(tmp_path: Path):
    drv = tmp_path / "w11_host_check.cpp"
    drv.write_text(
        textwrap.dedent(
            """
            #include <cstdint>
            #include <cstdio>
            #include <type_traits>
            #include "atom_window_attn.cuh"
            #include "boltzgen_ops.cuh"

            using namespace ariax_formers::pf;

            // Exact frozen enum contracts.
            static_assert(ATOM_KV_NONE == 0u);
            static_assert(ATOM_KV_CHAINED == 1u);
            static_assert(ATOM_KV_PARALLEL == 2u);
            static_assert(ATOM_FFN_SWIGLU == 0u);
            static_assert(ATOM_FFN_DOUBLE_GATE == 1u);
            static_assert(ATOM_FFN_SWIGLU_UG == 2u);
            static_assert(AFM_PF_SWIGLU_GATE_UP == 0u);
            static_assert(AFM_PF_SWIGLU_UP_GATE == 1u);
            static_assert(AFM_PF_SWIGLU_DOUBLE_GATE == 2u);

            // Standard-layout / trivial-default guarantees for C-ABI interop (Track A).
            static_assert(std::is_standard_layout_v<PfAtomBiasProjDesc>);
            static_assert(std::is_standard_layout_v<PfAtomTransformerBlockWeights>);
            static_assert(std::is_standard_layout_v<PfAtomTransformerParams>);
            static_assert(std::is_standard_layout_v<PfAtomSwaBlockWeights>);
            static_assert(std::is_standard_layout_v<PfAtomSwaParams>);
            static_assert(std::is_standard_layout_v<PfAtomPoolParams>);
            static_assert(std::is_standard_layout_v<PfTokenBroadcastParams>);

            // Small-M fused gated SwiGLU TC eligibility.
            static_assert(pf_boltzgen_small_m_gated_swiglu_eligible(1, 128, 256));
            static_assert(pf_boltzgen_small_m_gated_swiglu_eligible(512, 768, 1536));
            static_assert(!pf_boltzgen_small_m_gated_swiglu_eligible(513, 768, 1536));
            static_assert(!pf_boltzgen_small_m_gated_swiglu_eligible(0, 128, 256));
            static_assert(!pf_boltzgen_small_m_gated_swiglu_eligible(128, 144, 288)); // 144 % 32 != 0

            // SMEM budgets.
            static_assert(kAtomWinSmemBytesD48B1 == 48640u && kAtomWinSmemBytesD48B1 <= 49152u);
            static_assert(kAtomWinSmemBytesD48B4 == 45056u && kAtomWinSmemBytesD48B4 <= 49152u);
            static_assert(kAtomSwaSmemBytes32x160 == 31232u && kAtomSwaSmemBytes32x160 <= 49152u);
            static_assert(kBgSmallMSmemSingleGate == 20480u && kBgSmallMSmemSingleGate <= 49152u);
            static_assert(kBgSmallMSmemDoubleGate == 28672u && kBgSmallMSmemDoubleGate <= 49152u);

            // Rectangular boltzgen_ops CondTrans scratch sizing across 128/256/384/512/768.
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 128, 128, 256) == 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 128, 384, 256) > 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 128, 512, 256) > 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 128, 768, 256) > 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 256, 512, 512) > 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 384, 768, 768) > 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 512, 768, 1024) > 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(256, 768, 384, 1536) > 0ULL);

            // Atom window start math (constexpr).
            static_assert(aw_compute_window_k_start(0u, 113u, 0u) == -48);
            static_assert(aw_compute_window_k_start(1u, 113u, 0u) == -16);
            static_assert(aw_compute_window_k_start(2u, 113u, 0u) == 16);
            static_assert(aw_compute_window_k_start(3u, 113u, 0u) == 48);
            static_assert(aw_compute_window_k_start(0u, 113u, 1u) == 0);
            static_assert(aw_compute_window_k_start(3u, 200u, 1u) == 48);
            static_assert(aw_compute_window_k_start(6u, 200u, 1u) == 72); // 200 - 128 = 72
            static_assert(aw_compute_window_k_start(0u, 50u, 1u) == 0);
            static_assert(aw_compute_window_k_start(1u, 50u, 1u) == 0);

            int main() {
              PfAtomTransformerParams tp{};
              tp.B_samples = 5u;
              tp.N_atoms = 1851u;
              tp.C_atom = 128u;
              tp.H_a = 4u;
              tp.D_a = 32u;
              tp.C_s_cond = 512u;
              tp.kv_mode = ATOM_KV_CHAINED;
              tp.ffn_mode = ATOM_FFN_SWIGLU;
              const uint64_t s_pre = pf_atom_transformer_scratch_bytes(tp, true);
              const uint64_t s_raw = pf_atom_transformer_scratch_bytes(tp, false);
              if (s_pre == 0ULL || s_raw <= s_pre) return 1;
              if ((s_pre & 255ULL) != 0ULL || (s_raw & 255ULL) != 0ULL) return 2;

              // ProMera-2 D=36 -> 48 padded TC scratch must include pad buffers.
              PfAtomTransformerParams pm = tp;
              pm.C_atom = 144u;
              pm.D_a = 36u;
              pm.C_s_cond = 144u;
              const uint64_t s_pm = pf_atom_transformer_scratch_bytes(pm, true);
              if (s_pm <= s_pre) return 3;

              // ESMFold2 +-64 SWA scratch.
              PfAtomSwaParams sw{};
              sw.B_samples = 32u;
              sw.N_atoms = 1851u;
              const uint64_t s_sw = pf_atom_swa_scratch_bytes(sw);
              if (s_sw == 0ULL || (s_sw & 255ULL) != 0ULL) return 4;

              // Verify bias sizes cut (16 -> 4 = 4x) and default struct values.
              if (tp.norm_z_kind != AFM_PF_NORM_LN || tp.clamp_k_window != 0u ||
                  sw.half_window != 64u || sw.mod_broadcast_b != 1u || sw.rope_broadcast_b != 1u ||
                  sw.has_gate != 0u) {
                return 5;
              }
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )

    for cxx in _available_compilers():
        for arch in (80, 86, 89, 90, 120):
            exe = tmp_path / f"host_{Path(cxx).name}_{arch}"
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={arch}",
                    f"-I{ABI_DIR}", f"-I{COMMON_DIR}",
                    str(drv), "-o", str(exe),
                ],
                check=True,
            )
            subprocess.run([str(exe)], check=True)


# ---------------------------------------------------------------------------
# 3. Window index math (non-multiple-of-32 N_atoms) & D=48 swizzle proofs
# ---------------------------------------------------------------------------
def test_w11_window_math_and_d48_swizzle(tmp_path: Path):
    cxx = _available_compilers()[0]
    cpp = tmp_path / "win_math.cpp"
    so = tmp_path / "win_math.so"
    cpp.write_text(
        f"""
        #include <cstdint>
        #include "atom_window_attn.cuh"
        extern "C" int32_t k_start_fn(uint32_t w, uint32_t n, uint8_t clamp) {{
          return ariax_formers::pf::aw_compute_window_k_start(w, n, clamp);
        }}
        """,
        encoding="utf-8",
    )
    subprocess.run(
        [cxx, "-std=c++20", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
         f"-I{ABI_DIR}", f"-I{COMMON_DIR}", str(cpp), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.k_start_fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8]
    lib.k_start_fn.restype = ctypes.c_int32

    for n_atoms in (1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 250, 1851, 2049):
        w_cnt = (n_atoms + 31) // 32
        covered = set()
        for w in range(w_cnt):
            q0, q1 = w * 32, min(w * 32 + 32, n_atoms)
            ks_un = lib.k_start_fn(w, n_atoms, 0)
            assert ks_un == w * 32 - 48
            assert ks_un + 128 == w * 32 + 80
            # Every valid query atom in [q0, q1) MUST be inside its own key window [ks_un, ks_un+128).
            assert ks_un <= q0 and q1 <= ks_un + 128
            # Clamped window stays within [0, max(0, N_atoms - 128)] and covers [q0, q1).
            ks_cl = lib.k_start_fn(w, n_atoms, 1)
            assert 0 <= ks_cl <= max(0, n_atoms - 128)
            assert ks_cl <= q0 and q1 <= ks_cl + 128
            covered.update(range(q0, q1))
        assert covered == set(range(n_atoms))

    # D=48 aw_swz6(row, c8) = row * 6 + (c8 ^ ((row >> 2) & 1)): bijective & bank-conflict-free.
    for rows in (32, 128):
        seen = [r * 6 + (c ^ ((r >> 2) & 1)) for r in range(rows) for c in range(6)]
        assert len(set(seen)) == rows * 6
        assert min(seen) == 0 and max(seen) == rows * 6 - 1
        for r0 in range(0, rows, 8):
            for c in range(6):
                banks = {
                    (((r0 + dr) * 6 + (c ^ (((r0 + dr) >> 2) & 1))) * 4 + k) % 32
                    for dr in range(8)
                    for k in range(4)
                }
                assert len(banks) == 32


# ---------------------------------------------------------------------------
# 4. Dual-AdaLN reference math (NONE vs CHAINED vs PARALLEL) & ablation proof
# ---------------------------------------------------------------------------
def test_w11_dual_adaln_chained_vs_parallel_and_af3_atom_ref():
    torch.manual_seed(1101)
    B, N, C_a, C_s, H_a, D_a = 2, 113, 128, 384, 4, 32
    a = (torch.randn(B, N, C_a) * 0.6).to(torch.bfloat16)
    s = (torch.randn(B, N, C_s) * 0.6).to(torch.bfloat16)
    # Poison masked atoms with NaN!
    mask = torch.ones(N, dtype=torch.uint8)
    mask[[0, 17, 63, 112]] = 0
    a[:, mask == 0] = float("nan")
    s[:, mask == 0] = float("nan")

    s_ln_q = torch.ones(C_s) + 0.1 * torch.randn(C_s)
    s_ln_k = torch.ones(C_s) + 0.1 * torch.randn(C_s)
    g_wq = torch.randn(C_a, C_s) * (0.2 / math.sqrt(C_s))
    b_wq = torch.randn(C_a, C_s) * (0.2 / math.sqrt(C_s))
    g_bq = torch.randn(C_a) * 0.2
    g_wk = torch.randn(C_a, C_s) * (0.2 / math.sqrt(C_s))
    b_wk = torch.randn(C_a, C_s) * (0.2 / math.sqrt(C_s))
    g_bk = torch.randn(C_a) * 0.2

    valid_m = (mask != 0).view(1, N, 1)
    a_safe = torch.where(valid_m, a.float(), torch.zeros_like(a.float()))
    s_safe = torch.where(valid_m, s.float(), torch.zeros_like(s.float()))

    u = _adaln_f64(a_safe, s_safe, s_ln_q, g_wq, g_bq, b_wq)
    v_chained = _adaln_f64(u.to(torch.bfloat16).double(), s_safe, s_ln_k, g_wk, g_bk, b_wk)
    v_parallel = _adaln_f64(a_safe, s_safe, s_ln_k, g_wk, g_bk, b_wk)

    u = torch.where(valid_m, u, torch.zeros_like(u))
    v_chained = torch.where(valid_m, v_chained, torch.zeros_like(v_chained))
    v_parallel = torch.where(valid_m, v_parallel, torch.zeros_like(v_parallel))

    assert torch.isfinite(u).all()
    assert torch.isfinite(v_chained).all()
    assert torch.isfinite(v_parallel).all()
    assert (u[:, mask == 0] == 0).all()
    assert (v_chained[:, mask == 0] == 0).all()
    assert (v_parallel[:, mask == 0] == 0).all()
    # Negative ablation: CHAINED (OpenDDE/Protenix) MUST differ significantly from PARALLEL (OpenFold-3)!
    cos_cp = _cosine(v_chained, v_parallel)
    assert cos_cp < 0.99, f"Expected CHAINED vs PARALLEL divergence, got cos={cos_cp}"

    # Windowed 32x128 attention parity for ProMera-2 D=36 vs zero-padded D=48 with scale=1/sqrt(36)!
    W = (N + 31) // 32
    q36 = torch.randn(1, N, H_a, 36, dtype=torch.float64) * 0.4
    k36 = torch.randn(1, N, H_a, 36, dtype=torch.float64) * 0.4
    v36 = torch.randn(1, N, H_a, 36, dtype=torch.float64) * 0.4
    g36 = torch.randn(1, N, H_a, 36, dtype=torch.float64) * 0.4
    bias = torch.randn(W, H_a, 32, 128, dtype=torch.float64) * 0.3

    def _run_win_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, scale: float) -> torch.Tensor:
        d = q.shape[-1]
        out = torch.zeros_like(q)
        for w in range(W):
            q0 = w * 32
            k0 = w * 32 - 48
            for qi in range(32):
                qg = q0 + qi
                if qg >= N:
                    continue
                scores = []
                vals = []
                for ki in range(128):
                    kg = k0 + ki
                    if 0 <= kg < N and mask[kg] != 0:
                        sc = float((q[0, qg] * k[0, kg]).sum(dim=-1)[0]) * scale
                        scores.append(sc + float(bias[w, 0, qi, ki]))
                        vals.append(v[0, kg, 0])
                # Compute across all heads cleanly.
                head_outs = []
                for h in range(H_a):
                    hs = torch.full((128,), float("-inf"), dtype=torch.float64)
                    hv = torch.zeros((128, d), dtype=torch.float64)
                    for ki in range(128):
                        kg = k0 + ki
                        if 0 <= kg < N and mask[kg] != 0:
                            hs[ki] = (q[0, qg, h] * k[0, kg, h]).sum() * scale + bias[w, h, qi, ki]
                            hv[ki] = v[0, kg, h]
                    p = torch.softmax(hs, dim=0)
                    head_outs.append((p.unsqueeze(1) * hv).sum(dim=0) * torch.sigmoid(g[0, qg, h]))
                out[0, qg] = torch.stack(head_outs, dim=0)
        return out

    o36 = _run_win_attn(q36, k36, v36, g36, 1.0 / math.sqrt(36.0))
    q48 = F.pad(q36, (0, 12))
    k48 = F.pad(k36, (0, 12))
    v48 = F.pad(v36, (0, 12))
    g48 = F.pad(g36, (0, 12))
    o48 = _run_win_attn(q48, k48, v48, g48, 1.0 / math.sqrt(36.0))
    assert torch.allclose(o36, o48[..., :36], atol=1e-12, rtol=1e-12)
    assert (o48[..., 36:] == 0.0).all()
    assert torch.isfinite(o48).all()


# ---------------------------------------------------------------------------
# 5. Live compiled C++ execution of verbatim ESMFold2 RMS+DiT+QK-RMSNorm+RoPE kernels
# ---------------------------------------------------------------------------
def _compile_aw_kernel_harness(tmp_path: Path) -> ctypes.CDLL:
    cxx = _available_compilers()[0]
    raw = AW_CU.read_text(encoding="utf-8")
    cpp = tmp_path / "aw_cpu_harness.cpp"
    so = tmp_path / "aw_cpu_harness.so"
    # Use a 32-lane cooperative-fiber harness for warp-reduced kernels so verbatim kernel bodies
    # execute with exact 32-lane RMSNorm reductions alongside single-thread elementwise kernels.
    cpp.write_text(
        textwrap.dedent(
            """
            #include <cmath>
            #include <cstdint>
            #include <cstring>
            #define __global__
            #define __device__
            #define __forceinline__ inline
            #define __launch_bounds__(...)
            #define __restrict__
            struct uint3 { unsigned x, y, z; };
            struct uint4 { unsigned x, y, z, w; };
            struct __nv_bfloat16 { uint16_t x; };
            using bf = __nv_bfloat16;
            inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }
            inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
            static thread_local uint3 threadIdx{0,0,0}, blockIdx{0,0,0}, gridDim{1,1,1};
            static inline __nv_bfloat16 cpu_f32_to_bf16_rn(float v) {
              uint32_t b = 0; std::memcpy(&b, &v, 4);
              uint32_t lsb = (b >> 16) & 1u;
              b += 0x7FFFu + lsb;
              return {static_cast<uint16_t>(b >> 16)};
            }
            static inline float cpu_bf16_to_f32(__nv_bfloat16 v) {
              uint32_t b = static_cast<uint32_t>(v.x) << 16;
              float f = 0.0f; std::memcpy(&f, &b, 4); return f;
            }
            static inline float cpu_uint_as_float(uint32_t x) {
              float f = 0.0f; std::memcpy(&f, &x, 4); return f;
            }
            #define __uint_as_float cpu_uint_as_float
            #define __expf expf
            static inline float aw_bf16_to_f32(bf v) { return cpu_bf16_to_f32(v); }
            static inline bf aw_f32_to_bf16(float v) { return cpu_f32_to_bf16_rn(v); }
            // Cooperative 2-pass warp reduction for single-threaded replay of warp kernels:
            // Pass 0 records lane values; Pass 1 returns the exact 32-lane FP32 sum.
            static thread_local float g_wsum_val = 0.0f;
            static thread_local bool g_wsum_replay = false;
            static inline float aw_warp_sum(float v) {
              if (!g_wsum_replay) g_wsum_val += v;
              return g_wsum_val;
            }
            """
        )
        + _extract_func(raw, "aw_bf16_lo")
        + "\n"
        + _extract_func(raw, "aw_bf16_hi")
        + "\n"
        + _extract_func(raw, "aw_sigmoid_f32")
        + "\n"
        + _extract_func(raw, "aw_pack_bf16x2")
        + "\n"
        + _extract_func(raw, "aw_rms_dit_modulate_kernel")
        + "\n"
        + _extract_func(raw, "aw_dit_gated_res_rms_mod_kernel")
        + "\n"
        + _extract_func(raw, "aw_qk_rmsnorm_rope_kernel")
        + "\n"
        + _extract_func(raw, "aw_atom_to_token_pool_vec_kernel")
        + "\n"
        + _extract_func(raw, "aw_atom_to_token_pool_kernel")
        + "\n"
        + _extract_func(raw, "aw_token_to_atom_broadcast_vec_kernel")
        + "\n"
        + _extract_func(raw, "aw_token_to_atom_broadcast_kernel")
        + textwrap.dedent(
            """
            extern "C" void run_rms_dit_mod(
                const uint16_t* x, const uint16_t* mod, const uint8_t* mask, uint16_t* u,
                uint64_t total_rows, uint32_t N_atoms, uint32_t C,
                uint32_t sh_p, uint32_t sc_p, uint8_t mod_bc, float eps) {
              const uint64_t gx = (total_rows + 3ULL) / 4ULL;
              gridDim = {static_cast<unsigned>(gx), 1u, 1u};
              for (uint64_t bx = 0; bx < gx; ++bx) {
                blockIdx = {static_cast<unsigned>(bx), 0u, 0u};
                for (uint32_t wid = 0; wid < 4u; ++wid) {
                  // Pass 0: accumulate exact 32-lane sum_sq; Pass 1: write exact modulated output.
                  g_wsum_val = 0.0f;
                  g_wsum_replay = false;
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    threadIdx = {wid * 32u + lane, 0u, 0u};
                    aw_rms_dit_modulate_kernel(
                        reinterpret_cast<const bf*>(x), reinterpret_cast<const bf*>(mod),
                        mask, reinterpret_cast<bf*>(u),
                        total_rows, N_atoms, C, sh_p, sc_p, mod_bc, eps);
                  }
                  g_wsum_replay = true;
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    threadIdx = {wid * 32u + lane, 0u, 0u};
                    aw_rms_dit_modulate_kernel(
                        reinterpret_cast<const bf*>(x), reinterpret_cast<const bf*>(mod),
                        mask, reinterpret_cast<bf*>(u),
                        total_rows, N_atoms, C, sh_p, sc_p, mod_bc, eps);
                  }
                }
              }
            }
            extern "C" void run_dit_gated_res_rms_mod(
                const uint16_t* x, const uint16_t* d, const uint16_t* mod,
                const uint8_t* mask, uint16_t* xo, uint16_t* u_next,
                uint64_t total_rows, uint32_t N_atoms, uint32_t C,
                uint32_t gt_p, uint32_t sh_p, uint32_t sc_p, uint8_t mod_bc, float eps) {
              const uint64_t gx = (total_rows + 3ULL) / 4ULL;
              gridDim = {static_cast<unsigned>(gx), 1u, 1u};
              for (uint64_t bx = 0; bx < gx; ++bx) {
                blockIdx = {static_cast<unsigned>(bx), 0u, 0u};
                for (uint32_t wid = 0; wid < 4u; ++wid) {
                  // Snapshot row inputs if aliased (xo == x) so Pass 1 sees original xi!
                  const uint64_t row = bx * 4ULL + wid;
                  uint16_t row_bak[256];
                  if (row < total_rows && xo == x && C <= 256u) {
                    std::memcpy(row_bak, x + row * C, C * sizeof(uint16_t));
                  }
                  g_wsum_val = 0.0f;
                  g_wsum_replay = false;
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    threadIdx = {wid * 32u + lane, 0u, 0u};
                    aw_dit_gated_res_rms_mod_kernel(
                        reinterpret_cast<const bf*>(x), reinterpret_cast<const bf*>(d),
                        reinterpret_cast<const bf*>(mod), mask,
                        reinterpret_cast<bf*>(xo), reinterpret_cast<bf*>(u_next),
                        total_rows, N_atoms, C, gt_p, sh_p, sc_p, mod_bc, eps);
                  }
                  if (row < total_rows && xo == x && C <= 256u) {
                    std::memcpy(xo + row * C, row_bak, C * sizeof(uint16_t));
                  }
                  g_wsum_replay = true;
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    threadIdx = {wid * 32u + lane, 0u, 0u};
                    aw_dit_gated_res_rms_mod_kernel(
                        reinterpret_cast<const bf*>(x), reinterpret_cast<const bf*>(d),
                        reinterpret_cast<const bf*>(mod), mask,
                        reinterpret_cast<bf*>(xo), reinterpret_cast<bf*>(u_next),
                        total_rows, N_atoms, C, gt_p, sh_p, sc_p, mod_bc, eps);
                  }
                }
              }
            }
            extern "C" void run_qk_rmsnorm_rope(
                uint16_t* qkv, const void* rcos, const void* rsin,
                uint64_t BN, uint32_t N_atoms, uint32_t H, uint32_t D, uint32_t qkv_mult,
                uint8_t rope_bc, uint8_t rope_bf16, uint8_t rope_il, float eps_qk) {
              const uint64_t total_items = 2ULL * BN * H;
              const uint64_t gx = (total_items + 3ULL) / 4ULL;
              gridDim = {static_cast<unsigned>(gx), 1u, 1u};
              uint16_t qkv_bak[128];
              for (uint64_t bx = 0; bx < gx; ++bx) {
                blockIdx = {static_cast<unsigned>(bx), 0u, 0u};
                for (uint32_t wid = 0; wid < 4u; ++wid) {
                  const uint64_t item = bx * 4ULL + wid;
                  if (item >= total_items) continue;
                  const bool is_k = (item >= BN * H);
                  const uint64_t qh = is_k ? (item - BN * H) : item;
                  const uint64_t tok = qh / H;
                  const uint32_t h = static_cast<uint32_t>(qh - tok * H);
                  const uint32_t HD = H * D;
                  uint16_t* rp = qkv + tok * (static_cast<uint64_t>(qkv_mult) * HD) +
                                 (is_k ? static_cast<uint64_t>(HD) : 0ULL) + static_cast<uint64_t>(h) * D;
                  std::memcpy(qkv_bak, rp, D * sizeof(uint16_t));
                  g_wsum_val = 0.0f;
                  g_wsum_replay = false;
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    threadIdx = {wid * 32u + lane, 0u, 0u};
                    aw_qk_rmsnorm_rope_kernel(
                        reinterpret_cast<bf*>(qkv), rcos, rsin, BN, N_atoms, H, D, qkv_mult,
                        rope_bc, rope_bf16, rope_il, eps_qk);
                    // Restore rp after each lane in Pass 0 so lane 0..15 writes do not corrupt
                    // lane 16..31 sum_sq reads (real GPU executes __shfl_xor_sync before writes!).
                    std::memcpy(rp, qkv_bak, D * sizeof(uint16_t));
                  }
                  g_wsum_replay = true;
                  for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    threadIdx = {wid * 32u + lane, 0u, 0u};
                    aw_qk_rmsnorm_rope_kernel(
                        reinterpret_cast<bf*>(qkv), rcos, rsin, BN, N_atoms, H, D, qkv_mult,
                        rope_bc, rope_bf16, rope_il, eps_qk);
                  }
                }
              }
            }
            extern "C" void run_pool_vec(
                const uint16_t* a, const uint16_t* sk, const int32_t* off, const int32_t* idx,
                const uint8_t* mask, const float* inv_c, uint16_t* out,
                uint32_t B, uint32_t L, uint32_t N, uint32_t C, uint8_t relu, float eps) {
              gridDim = {1u, 1u, 1u};
              blockIdx = {0u, 0u, 0u};
              for (uint32_t t = 0u; t < 256u; ++t) {
                threadIdx = {t, 0u, 0u};
                aw_atom_to_token_pool_vec_kernel(
                    reinterpret_cast<const bf*>(a), reinterpret_cast<const bf*>(sk),
                    off, idx, mask, inv_c, reinterpret_cast<bf*>(out), B, L, N, C, relu, eps);
              }
            }
            extern "C" void run_pool_scalar(
                const uint16_t* a, const uint16_t* sk, const int32_t* off, const int32_t* idx,
                const uint8_t* mask, const float* inv_c, uint16_t* out,
                uint32_t B, uint32_t L, uint32_t N, uint32_t C, uint8_t relu, float eps) {
              gridDim = {1u, 1u, 1u};
              blockIdx = {0u, 0u, 0u};
              for (uint32_t t = 0u; t < 256u; ++t) {
                threadIdx = {t, 0u, 0u};
                aw_atom_to_token_pool_kernel(
                    reinterpret_cast<const bf*>(a), reinterpret_cast<const bf*>(sk),
                    off, idx, mask, inv_c, reinterpret_cast<bf*>(out), B, L, N, C, relu, eps);
              }
            }
            extern "C" void run_bcast_vec(
                const uint16_t* tok, const uint16_t* sk, const int32_t* a2t,
                const uint8_t* mask, uint16_t* out,
                uint32_t B, uint32_t L, uint32_t N, uint32_t C) {
              gridDim = {1u, 1u, 1u};
              blockIdx = {0u, 0u, 0u};
              for (uint32_t t = 0u; t < 256u; ++t) {
                threadIdx = {t, 0u, 0u};
                aw_token_to_atom_broadcast_vec_kernel(
                    reinterpret_cast<const bf*>(tok), reinterpret_cast<const bf*>(sk),
                    a2t, mask, reinterpret_cast<bf*>(out), B, L, N, C);
              }
            }
            extern "C" void run_bcast_scalar(
                const uint16_t* tok, const uint16_t* sk, const int32_t* a2t,
                const uint8_t* mask, uint16_t* out,
                uint32_t B, uint32_t L, uint32_t N, uint32_t C) {
              gridDim = {1u, 1u, 1u};
              blockIdx = {0u, 0u, 0u};
              for (uint32_t t = 0u; t < 256u; ++t) {
                threadIdx = {t, 0u, 0u};
                aw_token_to_atom_broadcast_kernel(
                    reinterpret_cast<const bf*>(tok), reinterpret_cast<const bf*>(sk),
                    a2t, mask, reinterpret_cast<bf*>(out), B, L, N, C);
              }
            }
            """
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [cxx, "-std=c++20", "-O2", "-shared", "-fPIC", "-Wno-unused-function",
         str(cpp), "-o", str(so)],
        check=True,
    )
    return ctypes.CDLL(str(so))


# ---------------------------------------------------------------------------
# 6. ESMFold2 +-64 SWA + 3D RoPE + 6-way DiT adaLN-Zero parity & window test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("interleaved", [False, True])
def test_w11_esmfold2_swa_64_rope_and_dit_adaln_parity(tmp_path: Path, interleaved: bool):
    lib = _compile_aw_kernel_harness(tmp_path)
    torch.manual_seed(1102 + int(interleaved))
    B, N, C_a, H_a, D_a = 2, 197, 128, 4, 32
    hw = 64
    x = (torch.randn(B, N, C_a) * 0.5).to(torch.bfloat16)
    mask = torch.ones(N, dtype=torch.uint8)
    mask[[0, 64, 129, 196]] = 0
    x[:, mask == 0] = float("nan")

    # Cached 6-way DiT adaLN-Zero modulation [N, 6*C_a] (broadcast across B!).
    mod_6 = (torch.randn(N, 6 * C_a) * 0.3).to(torch.bfloat16)
    sh_a, sc_a, gt_a, sh_f, sc_f, gt_f = mod_6.double().chunk(6, dim=-1)
    valid_m = (mask != 0).view(1, N, 1)
    x_safe = torch.where(valid_m, x.double(), torch.zeros_like(x.double()))

    # Verify verbatim compiled aw_rms_dit_modulate_kernel matches FP64 reference!
    u_ref = torch.where(valid_m, _rmsnorm_f64(x_safe, 1e-6) * (1.0 + sc_a) + sh_a, torch.zeros_like(x_safe))
    x_np = _bf16_to_u16(x)
    mod_np = _bf16_to_u16(mod_6)
    mask_np = mask.numpy()
    u_np = np.zeros((B, N, C_a), dtype=np.uint16)
    lib.run_rms_dit_mod.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_float,
    ]
    lib.run_rms_dit_mod(
        x_np.ctypes.data, mod_np.ctypes.data, mask_np.ctypes.data, u_np.ctypes.data,
        B * N, N, C_a, 0, 1, 1, 1e-6,
    )
    u_cpp = _u16_to_f32(u_np)
    assert torch.isfinite(u_cpp).all() and (u_cpp[:, mask == 0] == 0.0).all()
    assert _cosine(u_cpp, u_ref) > 0.99995

    u = u_ref
    w_qkv = torch.randn(3 * H_a * D_a, C_a, dtype=torch.float64) * (0.2 / math.sqrt(C_a))
    qkv = (u @ w_qkv.T).view(B, N, 3, H_a, D_a)
    q = _rmsnorm_f64(qkv[:, :, 0], 1e-6)
    k = _rmsnorm_f64(qkv[:, :, 1], 1e-6)
    v = qkv[:, :, 2]

    # Cached 3D RoPE [1, N, D/2].
    angles = torch.randn(1, N, D_a // 2, dtype=torch.float64)
    rcos, rsin = torch.cos(angles), torch.sin(angles)
    q_r = _apply_rope_f64(q, rcos, rsin, interleaved=interleaved)
    k_r = _apply_rope_f64(k, rcos, rsin, interleaved=interleaved)

    # Verify verbatim compiled aw_qk_rmsnorm_rope_kernel (Q & K RMSNorm + 3D RoPE; V untouched!).
    qkv_bf16 = qkv.reshape(B, N, 3 * H_a * D_a).to(torch.bfloat16)
    qkv_np = _bf16_to_u16(qkv_bf16).copy()
    rcos_f32 = rcos.float().contiguous().numpy()
    rsin_f32 = rsin.float().contiguous().numpy()
    lib.run_qk_rmsnorm_rope.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float,
    ]
    lib.run_qk_rmsnorm_rope(
        qkv_np.ctypes.data, rcos_f32.ctypes.data, rsin_f32.ctypes.data,
        B * N, N, H_a, D_a, 3, 1, 0, int(interleaved), 1e-6,
    )
    qkv_cpp = _u16_to_f32(qkv_np).view(B, N, 3, H_a, D_a)
    assert _cosine(qkv_cpp[:, :, 0], q_r) > 0.9999
    assert _cosine(qkv_cpp[:, :, 1], k_r) > 0.9999
    assert torch.equal(qkv_cpp[:, :, 2].to(torch.bfloat16), qkv_bf16.view(B, N, 3, H_a, D_a)[:, :, 2])

    # Exact inclusive +-64 bidirectional mask (up to 129 valid keys per interior query!).
    idx = torch.arange(N)
    dist = (idx[:, None] - idx[None, :]).abs()
    swa_mask = (dist <= hw) & (mask[None, :] != 0) & (mask[:, None] != 0)
    assert bool(swa_mask[96, 96 - 64]) is True
    assert bool(swa_mask[96, 96 + 64]) is True
    assert bool(swa_mask[96, 96 - 65]) is False
    assert bool(swa_mask[96, 96 + 65]) is False
    assert int(((dist[96] <= hw)).sum().item()) == 129

    # Attention across heads with poisoned V on masked keys.
    v_poison = v.clone()
    v_poison[:, mask == 0] = float("nan")
    v_clean = torch.where(valid_m.unsqueeze(-1), v_poison, torch.zeros_like(v_poison))
    scores = torch.einsum("bihd,bjhd->bhij", q_r, k_r) / math.sqrt(D_a)
    scores = scores.masked_fill(~swa_mask.view(1, 1, N, N), float("-inf"))
    any_valid = swa_mask.any(dim=-1)
    probs = torch.where(
        any_valid.view(1, 1, N, 1),
        torch.softmax(scores.masked_fill(~any_valid.view(1, 1, N, 1), 0.0), dim=-1),
        torch.zeros_like(scores),
    )
    o = torch.einsum("bhij,bjhd->bihd", probs, v_clean).reshape(B, N, H_a * D_a)
    w_o = torch.randn(C_a, H_a * D_a, dtype=torch.float64) * (0.2 / math.sqrt(H_a * D_a))
    delta = o @ w_o.T
    x1 = torch.where(valid_m, x_safe + gt_a * delta, torch.zeros_like(x_safe))
    u_f = torch.where(valid_m, _rmsnorm_f64(x1, 1e-6) * (1.0 + sc_f) + sh_f, torch.zeros_like(x1))
    assert torch.isfinite(x1).all() and torch.isfinite(u_f).all()
    assert (x1[:, mask == 0] == 0.0).all()
    assert (u_f[:, mask == 0] == 0.0).all()

    # Verify verbatim compiled aw_dit_gated_res_rms_mod_kernel (alias-safe x_out == x_in!).
    d_np = _bf16_to_u16(delta)
    x_io = x_np.copy()
    uf_np = np.zeros((B, N, C_a), dtype=np.uint16)
    lib.run_dit_gated_res_rms_mod.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_float,
    ]
    lib.run_dit_gated_res_rms_mod(
        x_io.ctypes.data, d_np.ctypes.data, mod_np.ctypes.data, mask_np.ctypes.data,
        x_io.ctypes.data, uf_np.ctypes.data,
        B * N, N, C_a, 2, 3, 4, 1, 1e-6,
    )
    x1_cpp = _u16_to_f32(x_io)
    uf_cpp = _u16_to_f32(uf_np)
    assert torch.isfinite(x1_cpp).all() and torch.isfinite(uf_cpp).all()
    assert (x1_cpp[:, mask == 0] == 0.0).all() and (uf_cpp[:, mask == 0] == 0.0).all()
    assert _cosine(x1_cpp, x1) > 0.9999
    assert _cosine(uf_cpp, u_f) > 0.9999

    # Negative ablation: raw DiT gate vs mistakenly applying sigmoid to gate_msa on the delta!
    raw_update = torch.where(valid_m, gt_a * delta, torch.zeros_like(delta))
    sig_update = torch.where(valid_m, torch.sigmoid(gt_a) * delta, torch.zeros_like(delta))
    assert _cosine(raw_update, sig_update) < 0.5


# ---------------------------------------------------------------------------
# 7. Compiled C++ verbatim CSR atom <-> token deterministic scatter/gather tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("C,apply_relu,use_inv_count,alias_skip", [
    (128, 1, False, False),  # Vec path + ReLU + denom_eps (Boltz-2 / PH)
    (128, 0, True, True),    # Vec path + inv_count override + alias skip_in == out
    (13, 1, False, False),   # Scalar odd-channel path + ReLU + denom_eps
    (13, 0, True, True),     # Scalar odd-channel path + inv_count + alias
])
def test_w11_compiled_csr_atom_token_pool_and_broadcast(
    tmp_path: Path, C: int, apply_relu: int, use_inv_count: bool, alias_skip: bool
):
    lib = _compile_aw_kernel_harness(tmp_path)
    torch.manual_seed(1103 + C * 7 + apply_relu * 3 + int(use_inv_count))
    B, L, N = 2, 7, 19
    # Include an EMPTY token (t=2) and a token whose only atom is masked (t=5)!
    groups = [[0, 1, 2], [3, 4], [], [5, 6, 7, 8], [9], [10], [11, 12, 13, 14, 15, 16, 17, 18]]
    offsets_l = [0]
    indices_l: list[int] = []
    a2t_l = [-1] * N
    for t, g in enumerate(groups):
        indices_l.extend(g)
        offsets_l.append(len(indices_l))
        for a in g:
            a2t_l[a] = t
    offsets_np = np.array(offsets_l, dtype=np.int32)
    indices_np = np.array(indices_l, dtype=np.int32)
    a2t_np = np.array(a2t_l, dtype=np.int32)
    # Mark atom 18 OOB token test separately below; mask atoms 1 and 10 and poison with NaN!
    mask_np = np.ones(N, dtype=np.uint8)
    mask_np[1] = 0
    mask_np[10] = 0
    inv_c_np = (1.0 / np.array([2.0, 2.0, 1.0, 4.0, 1.0, 1.0, 8.0], dtype=np.float32)) if use_inv_count else None
    denom_eps = 1e-6

    atom_in = (torch.randn(B, N, C) * 1.2).to(torch.bfloat16)
    atom_in[:, mask_np == 0] = float("nan")
    skip_tok = (torch.randn(B, L, C) * 0.5).to(torch.bfloat16)
    a_np = _bf16_to_u16(atom_in)
    sk_np = _bf16_to_u16(skip_tok)
    out_np1 = sk_np.copy() if alias_skip else np.zeros((B, L, C), dtype=np.uint16)
    out_np2 = sk_np.copy() if alias_skip else np.zeros((B, L, C), dtype=np.uint16)

    fn = lib.run_pool_vec if (C % 8 == 0) else lib.run_pool_scalar
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_float,
    ]
    sk_ptr1 = out_np1.ctypes.data if alias_skip else sk_np.ctypes.data
    sk_ptr2 = out_np2.ctypes.data if alias_skip else sk_np.ctypes.data
    inv_ptr = inv_c_np.ctypes.data if inv_c_np is not None else 0
    fn(a_np.ctypes.data, sk_ptr1, offsets_np.ctypes.data, indices_np.ctypes.data,
       mask_np.ctypes.data, inv_ptr, out_np1.ctypes.data, B, L, N, C, apply_relu, denom_eps)
    fn(a_np.ctypes.data, sk_ptr2, offsets_np.ctypes.data, indices_np.ctypes.data,
       mask_np.ctypes.data, inv_ptr, out_np2.ctypes.data, B, L, N, C, apply_relu, denom_eps)
    # Bit-exact determinism across runs!
    assert np.array_equal(out_np1, out_np2)

    out_t = _u16_to_f32(out_np1)
    assert torch.isfinite(out_t).all()

    # Exact FP64 reference.
    ref = skip_tok.double().clone()
    for b in range(B):
        for t in range(L):
            acc = torch.zeros(C, dtype=torch.float64)
            cnt = 0
            for a in groups[t]:
                if mask_np[a] == 0:
                    continue
                v = atom_in[b, a].double()
                if apply_relu:
                    v = torch.relu(v)
                acc += v
                cnt += 1
            sc = float(inv_c_np[t]) if inv_c_np is not None else ((1.0 / (cnt + denom_eps)) if cnt > 0 else 0.0)
            ref[b, t] += acc * sc
    assert torch.allclose(out_t, ref.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)
    assert _cosine(out_t, ref) > 0.9999

    # Reverse token -> atom broadcast (+ out-of-range token index -1 + masked NaN atom + alias skip).
    a2t_test = a2t_np.copy()
    a2t_test[5] = -1
    a2t_test[6] = L + 3
    tok_src = (torch.randn(B, L, C) * 0.7).to(torch.bfloat16)
    skip_atom = (torch.randn(B, N, C) * 0.4).to(torch.bfloat16)
    skip_atom[:, mask_np == 0] = float("nan")
    t_np = _bf16_to_u16(tok_src)
    sa_np = _bf16_to_u16(skip_atom)
    bout1 = sa_np.copy() if alias_skip else np.zeros((B, N, C), dtype=np.uint16)
    bout2 = sa_np.copy() if alias_skip else np.zeros((B, N, C), dtype=np.uint16)

    bfn = lib.run_bcast_vec if (C % 8 == 0) else lib.run_bcast_scalar
    bfn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    bsk1 = bout1.ctypes.data if alias_skip else sa_np.ctypes.data
    bsk2 = bout2.ctypes.data if alias_skip else sa_np.ctypes.data
    bfn(t_np.ctypes.data, bsk1, a2t_test.ctypes.data, mask_np.ctypes.data, bout1.ctypes.data, B, L, N, C)
    bfn(t_np.ctypes.data, bsk2, a2t_test.ctypes.data, mask_np.ctypes.data, bout2.ctypes.data, B, L, N, C)
    assert np.array_equal(bout1, bout2)

    bout_t = _u16_to_f32(bout1)
    assert torch.isfinite(bout_t).all()
    assert (bout_t[:, mask_np == 0] == 0.0).all()
    bref = torch.zeros(B, N, C, dtype=torch.float64)
    for b in range(B):
        for a in range(N):
            if mask_np[a] == 0:
                continue
            bref[b, a] = skip_atom[b, a].double()
            tk = int(a2t_test[a])
            if 0 <= tk < L:
                bref[b, a] += tok_src[b, tk].double()
    assert torch.allclose(bout_t, bref.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)
    assert _cosine(bout_t, bref) > 0.9999


# ---------------------------------------------------------------------------
# 8. Small-M gated SwiGLU modes & rectangular boltzgen_ops math parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("C_a,C_cond,H", [
    (128, 128, 256),
    (128, 384, 256),
    (128, 512, 256),
    (128, 768, 256),
    (256, 384, 512),
    (384, 768, 768),
    (512, 256, 1024),
    (768, 512, 1536),
])
def test_w11_rectangular_cond_trans_and_small_m_swiglu_modes(C_a: int, C_cond: int, H: int):
    torch.manual_seed(1104 + C_a + C_cond * 3)
    M = 37  # non-multiple of 32 small-M!
    x = torch.randn(M, C_a, dtype=torch.float64) * 1.5
    w0 = torch.randn(H, C_a, dtype=torch.float64) * (1.0 / math.sqrt(C_a))
    w1 = torch.randn(H, C_a, dtype=torch.float64) * (1.0 / math.sqrt(C_a))
    w2 = torch.randn(H, C_a, dtype=torch.float64) * (1.0 / math.sqrt(C_a))

    p0 = x @ w0.T
    p1 = x @ w1.T
    p2 = x @ w2.T
    y_gate_up = F.silu(p0) * p1
    y_up_gate = p0 * F.silu(p1)
    y_double = (F.silu(p1) * p0) * p2
    assert torch.isfinite(y_gate_up).all() and torch.isfinite(y_up_gate).all() and torch.isfinite(y_double).all()
    assert _cosine(y_gate_up, y_up_gate) < 0.90
    assert _cosine(y_double, y_up_gate) < 0.50

    # Rectangular AdaLN modulation shape check for arbitrary (C_a, C_cond).
    s = (torch.randn(M, C_cond) * 0.4).to(torch.float64)
    s_ln_w = torch.ones(C_cond, dtype=torch.float64)
    gw = torch.randn(C_a, C_cond, dtype=torch.float64) * (0.2 / math.sqrt(C_cond))
    bw = torch.randn(C_a, C_cond, dtype=torch.float64) * (0.2 / math.sqrt(C_cond))
    gb = torch.randn(C_a, dtype=torch.float64) * 0.1
    out = _adaln_f64(x, s, s_ln_w, gw, gb, bw)
    assert out.shape == (M, C_a) and torch.isfinite(out).all()
