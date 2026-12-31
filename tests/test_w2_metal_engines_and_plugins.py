# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 2 Track 2C tests: layernorm/SwiGLU ABI, engine build discovery,
single-encoder Metal engine dispatch, and selective PyTorch plugin MPS rollout.

CPU tests (`-k cpu`) NEVER initialize Metal/MPS or touch the GPU.
GPU tests (`@pytest.mark.gpu`) verify live M5 Max parity and plugin smoke runs.
"""
from __future__ import annotations

from pathlib import Path
import types
from typing import Any

import pytest

from ariax_formers.core import backends as afm_backends
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.metal import mps_build
from ariax_formers.metal._mps_weight_cache import MpsWeightCache


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _has_live_mps() -> bool:
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def _rel_l2(a: Any, b: Any) -> float:
    import torch

    af = a.detach().float()
    bf = b.detach().float()
    denom = float(torch.linalg.vector_norm(bf).item())
    if denom == 0.0:
        return float(torch.linalg.vector_norm(af - bf).item())
    return float(torch.linalg.vector_norm(af - bf).item()) / denom


def _cos_sim(a: Any, b: Any) -> float:
    import torch.nn.functional as F

    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


# ---------------------------------------------------------------------------
# CPU-only tests (safe with zero GPU contention)
# ---------------------------------------------------------------------------


def test_cpu_mps_build_discovers_engines_headers_and_esmc_metal(tmp_path: Path) -> None:
    csrc = tmp_path / "csrc"
    core = csrc / "metal_core"
    kdir = core / "kernels"
    edir = core / "engine"
    bdir = csrc / "torch_mps_ext"
    for d in (core, kdir, edir, bdir):
        d.mkdir(parents=True)

    (core / "afm_metal_v1.h").write_text("// abi v1\n", encoding="utf-8")
    (core / "afm_metal_caps.h").write_text("// caps\n", encoding="utf-8")
    (core / "afm_metal_pairformer_v1.h").write_text("// pf v1\n", encoding="utf-8")
    (core / "afm_metal_msa_v1.h").write_text("// msa v1\n", encoding="utf-8")
    (core / "afm_metal_diffusion_v1.h").write_text("// diff v1\n", encoding="utf-8")
    (core / "afm_metal_esmc_v1.h").write_text("// esmc v1\n", encoding="utf-8")
    (core / "afm_metal_bwd_v1.h").write_text("// bwd v1\n", encoding="utf-8")
    (core / "afm_metal_ipa_sm_v1.h").write_text("// ipa_sm v1\n", encoding="utf-8")
    (core / "afm_metal_mpnn_sparse_v1.h").write_text("// mpnn_sparse v1\n", encoding="utf-8")
    (core / "afm_metal_w8_v1.h").write_text("// w8 v1\n", encoding="utf-8")
    (core / "afm_metal_kernels.metal").write_text("// main\n", encoding="utf-8")
    (core / "afm_metal_core.mm").write_text("// core\n", encoding="utf-8")
    (core / "afm_metal_caps.mm").write_text("// caps mm\n", encoding="utf-8")
    (bdir / "afm_torch_mps_bridge.mm").write_text("// bridge\n", encoding="utf-8")
    (kdir / "afm_esmc_m4.metal").write_text("// esmc m4\n", encoding="utf-8")
    (kdir / "afm_w8a16_m4.metal").write_text("// w8 m4\n", encoding="utf-8")
    (kdir / "afm_w8a16_sg.metal").write_text("// w8 sg\n", encoding="utf-8")
    (edir / "afm_metal_pairformer.mm").write_text("// pf engine v1\n", encoding="utf-8")
    (edir / "afm_metal_msa.mm").write_text("// msa engine v1\n", encoding="utf-8")
    (edir / "afm_metal_diffusion.mm").write_text("// diff engine v1\n", encoding="utf-8")
    (edir / "afm_metal_esmc.mm").write_text("// esmc engine v1\n", encoding="utf-8")
    (edir / "afm_metal_bwd.mm").write_text("// bwd engine v1\n", encoding="utf-8")
    (edir / "afm_metal_ipa_sm.mm").write_text("// ipa_sm engine v1\n", encoding="utf-8")
    (edir / "afm_metal_mpnn_sparse.mm").write_text("// mpnn_sparse engine v1\n", encoding="utf-8")
    (edir / "afm_metal_w8.mm").write_text("// w8 engine v1\n", encoding="utf-8")

    kernels = mps_build.discover_metal_kernel_files(csrc)
    assert [p.name for p in kernels] == [
        "afm_esmc_m4.metal",
        "afm_w8a16_m4.metal",
        "afm_w8a16_sg.metal",
    ]

    engines = mps_build.discover_metal_engine_files(csrc)
    assert [p.name for p in engines] == [
        "afm_metal_bwd.mm",
        "afm_metal_diffusion.mm",
        "afm_metal_esmc.mm",
        "afm_metal_ipa_sm.mm",
        "afm_metal_mpnn_sparse.mm",
        "afm_metal_msa.mm",
        "afm_metal_pairformer.mm",
        "afm_metal_w8.mm",
    ]

    files = mps_build.metal_source_files(csrc)
    assert "engine/afm_metal_pairformer.mm" in files
    assert "engine/afm_metal_msa.mm" in files
    assert "engine/afm_metal_diffusion.mm" in files
    assert "engine/afm_metal_esmc.mm" in files
    assert "engine/afm_metal_bwd.mm" in files
    assert "engine/afm_metal_ipa_sm.mm" in files
    assert "engine/afm_metal_mpnn_sparse.mm" in files
    assert "engine/afm_metal_w8.mm" in files
    assert "kernels/afm_esmc_m4.metal" in files
    assert "w8a16_m4_metal" in files
    assert "w8a16_sg_metal" in files
    assert "pairformer_header" in files
    assert "msa_header" in files
    assert "diffusion_header" in files
    assert "esmc_header" in files
    assert "bwd_header" in files
    assert "ipa_sm_header" in files
    assert "mpnn_sparse_header" in files
    assert "w8_header" in files

    base_digest = mps_build._compute_build_digest(
        files, "2.16.0", "source", compiler_path="clang++", compiler_version="v1", mac_version="26", sdk_version="26"
    )
    for target in (
        edir / "afm_metal_pairformer.mm",
        edir / "afm_metal_msa.mm",
        edir / "afm_metal_diffusion.mm",
        edir / "afm_metal_esmc.mm",
        edir / "afm_metal_bwd.mm",
        edir / "afm_metal_ipa_sm.mm",
        edir / "afm_metal_mpnn_sparse.mm",
        edir / "afm_metal_w8.mm",
        core / "afm_metal_pairformer_v1.h",
        core / "afm_metal_msa_v1.h",
        core / "afm_metal_diffusion_v1.h",
        core / "afm_metal_esmc_v1.h",
        core / "afm_metal_bwd_v1.h",
        core / "afm_metal_ipa_sm_v1.h",
        core / "afm_metal_mpnn_sparse_v1.h",
        core / "afm_metal_w8_v1.h",
        kdir / "afm_esmc_m4.metal",
        kdir / "afm_w8a16_m4.metal",
        kdir / "afm_w8a16_sg.metal",
    ):
        orig = target.read_text(encoding="utf-8")
        target.write_text(orig + "// tweak\n", encoding="utf-8")
        changed = mps_build._compute_build_digest(
            files, "2.16.0", "source", compiler_path="clang++", compiler_version="v1", mac_version="26", sdk_version="26"
        )
        assert changed != base_digest, f"digest failed to track changes in {target.name}"
        target.write_text(orig, encoding="utf-8")

    # Sanity-check the real worktree csrc/ tree as well.
    real_files = mps_build.metal_source_files(_repo_root() / "csrc")
    assert "abi_header" in real_files and "core_mm" in real_files and "bridge_mm" in real_files


def test_cpu_c_abi_and_bridge_contract_symbols() -> None:
    csrc = _repo_root() / "csrc"
    hdr = (csrc / "metal_core" / "afm_metal_v1.h").read_text(encoding="utf-8")
    core = (csrc / "metal_core" / "afm_metal_core.mm").read_text(encoding="utf-8")
    bridge = (csrc / "torch_mps_ext" / "afm_torch_mps_bridge.mm").read_text(encoding="utf-8")

    for tok in (
        "AFM_METAL_LN_FLAG_HAS_BIAS",
        "AfmMetalLayerNormDescV1",
        "afm_metal_layernorm_v1",
        "AFM_METAL_ABI_VERSION",
        "AFM_METAL_API",
    ):
        assert tok in hdr, f"missing {tok} in afm_metal_v1.h"

    assert "afm_metal_layernorm_v1(" in core
    assert "afm_pair_swiglu_fused_c128_m4_" in core
    assert "if (C > 128u ||" in core

    for tok in (
        "afm_metal_pairformer_workspace_bytes_v1",
        "afm_metal_pairformer_stack_v1",
        "afm_metal_esmc_workspace_bytes_v1",
        "afm_metal_esmc_stack_v1",
        'm.def("pairformer_stack_fwd(',
        'm.def("esmc_stack_fwd(',
        'm.impl("pairformer_stack_fwd", &op_pairformer_stack_fwd);',
        'm.impl("esmc_stack_fwd", &op_esmc_stack_fwd);',
    ):
        assert tok in bridge, f"missing {tok} in afm_torch_mps_bridge.mm"


def _make_synth_esmc_layers(
    n_layers: int,
    c: int,
    h: int,
    d: int,
    h_ff: int,
    *,
    ffn_gelu: bool,
    with_qk_norm: bool,
    dtype: Any,
    device: Any,
    seed: int = 0,
) -> list[dict[str, Any]]:
    import torch

    gen = torch.Generator().manual_seed(seed)
    layers: list[dict[str, Any]] = []
    for _ in range(n_layers):
        ld: dict[str, Any] = {
            "attn_ln_g": torch.ones((c,), dtype=torch.float32, device=device),
            "attn_ln_b": torch.zeros((c,), dtype=torch.float32, device=device),
            "w_qkv": (torch.randn((3 * h * d, c), generator=gen) * 0.05).to(device=device, dtype=dtype),
            "w_o": (torch.randn((c, h * d), generator=gen) * 0.05).to(device=device, dtype=dtype),
            "ffn_ln_g": torch.ones((c,), dtype=torch.float32, device=device),
            "ffn_ln_b": torch.zeros((c,), dtype=torch.float32, device=device),
            "w_down_or_2": (torch.randn((c, h_ff), generator=gen) * 0.05).to(device=device, dtype=dtype),
        }
        if with_qk_norm:
            ld["q_norm_g"] = (1.0 + 0.05 * torch.randn((h * d,), generator=gen)).to(device=device, dtype=torch.float32)
            ld["k_norm_g"] = (1.0 + 0.05 * torch.randn((h * d,), generator=gen)).to(device=device, dtype=torch.float32)
        if ffn_gelu:
            ld["w_gate_or_1"] = (torch.randn((h_ff, c), generator=gen) * 0.05).to(device=device, dtype=dtype)
            ld["b_qkv"] = (torch.randn((3 * h * d,), generator=gen) * 0.01).to(device=device, dtype=dtype)
            ld["b_o"] = (torch.randn((c,), generator=gen) * 0.01).to(device=device, dtype=dtype)
            ld["b_1"] = (torch.randn((h_ff,), generator=gen) * 0.01).to(device=device, dtype=dtype)
            ld["b_down_or_2"] = (torch.randn((c,), generator=gen) * 0.01).to(device=device, dtype=dtype)
        else:
            ld["w_gate"] = (torch.randn((h_ff, c), generator=gen) * 0.05).to(device=device, dtype=dtype)
            ld["w_val"] = (torch.randn((h_ff, c), generator=gen) * 0.05).to(device=device, dtype=dtype)
        layers.append(ld)
    return layers


def _make_synth_pf_weights(
    n_blocks: int,
    c_z: int,
    c_m: int,
    h_ta: int,
    d_ta: int,
    h_z_ff: int,
    *,
    c_s: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    h_s_ff: int = 0,
    skip_ta: bool = False,
    swiglu: bool = True,
    has_offset: bool = True,
    dtype: Any,
    device: Any,
    seed: int = 7,
) -> dict[str, Any]:
    import torch

    gen = torch.Generator().manual_seed(seed)
    w: dict[str, Any] = {}

    def _mat(rows: int, cols: int, scale: float = 0.05) -> Any:
        return (torch.randn((rows, cols), generator=gen) * scale).to(device=device, dtype=dtype)

    def _ln(prefix: str, width: int) -> None:
        w[f"{prefix}.w"] = (1.0 + 0.05 * torch.randn((width,), generator=gen)).to(device=device, dtype=torch.float32)
        if has_offset:
            w[f"{prefix}.b"] = (0.02 * torch.randn((width,), generator=gen)).to(device=device, dtype=torch.float32)

    for i in range(n_blocks):
        p = f"b{i}"
        for tm in ("tm_out", "tm_in"):
            _ln(f"{p}.{tm}.ln_in", c_z)
            _ln(f"{p}.{tm}.ln_out", c_m)
            for k in ("pa", "ga", "pb", "gb"):
                w[f"{p}.{tm}.{k}.w"] = _mat(c_m, c_z)
            w[f"{p}.{tm}.o.w"] = _mat(c_z, c_m)
            w[f"{p}.{tm}.go.w"] = _mat(c_z, c_z)
        if not skip_ta:
            for ta in ("ta_start", "ta_end"):
                _ln(f"{p}.{ta}.ln", c_z)
                for k in ("q", "k", "v", "g"):
                    w[f"{p}.{ta}.{k}.w"] = _mat(h_ta * d_ta, c_z)
                w[f"{p}.{ta}.b.w"] = _mat(h_ta, c_z)
                w[f"{p}.{ta}.o.w"] = _mat(c_z, h_ta * d_ta)
        _ln(f"{p}.tz.ln", c_z)
        if swiglu:
            w[f"{p}.tz.a.w"] = _mat(h_z_ff, c_z)
            w[f"{p}.tz.b.w"] = _mat(h_z_ff, c_z)
            w[f"{p}.tz.o.w"] = _mat(c_z, h_z_ff)
        else:
            w[f"{p}.tz.w1.w"] = _mat(h_z_ff, c_z)
            w[f"{p}.tz.w2.w"] = _mat(c_z, h_z_ff)
        if c_s > 0:
            _ln(f"{p}.apb.ln_s", c_s)
            _ln(f"{p}.apb.ln_z", c_z)
            for k in ("q", "k", "v", "g"):
                w[f"{p}.apb.{k}.w"] = _mat(h_s * d_s, c_s)
            w[f"{p}.apb.z.w"] = _mat(h_s, c_z)
            w[f"{p}.apb.o.w"] = _mat(c_s, h_s * d_s)
            _ln(f"{p}.ts.ln", c_s)
            if swiglu:
                w[f"{p}.ts.a.w"] = _mat(h_s_ff, c_s)
                w[f"{p}.ts.b.w"] = _mat(h_s_ff, c_s)
                w[f"{p}.ts.o.w"] = _mat(c_s, h_s_ff)
            else:
                w[f"{p}.ts.w1.w"] = _mat(h_s_ff, c_s)
                w[f"{p}.ts.w2.w"] = _mat(c_s, h_s_ff)
    return w


def test_cpu_esmc_stack_ref_parity_and_validation() -> None:
    torch = pytest.importorskip("torch")
    b, l, h, d, h_ff = 2, 11, 2, 64, 128
    c = h * d
    x = torch.randn((b, l, c), dtype=torch.float32)

    # ESM-C SwiGLU + FULL_DIM_LN + s_combine + key_mask
    layers_esmc = _make_synth_esmc_layers(2, c, h, d, h_ff, ffn_gelu=False, with_qk_norm=True, dtype=torch.float32, device="cpu")
    km = torch.ones((b, l), dtype=torch.uint8)
    km[0, -2:] = 0
    cw = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)
    fln_g = torch.ones((c,), dtype=torch.float32)
    out, s_comb = mps_dispatch.esmc_stack_fwd(
        x, layers_esmc, n_heads=h, head_dim=d,
        key_mask_u8=km, final_ln_g=fln_g,
        norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
        rope_interleaved=True, s_combine_weights=cw,
    )
    assert out.shape == (b, l, c) and torch.isfinite(out).all()
    assert s_comb is not None and s_comb.shape == (b, l, c) and s_comb.dtype == torch.float32
    assert torch.isfinite(s_comb).all()

    # ESM2 GELU + NONE QK norm + seq_id_i32
    layers_esm2 = _make_synth_esmc_layers(2, c, h, d, h_ff, ffn_gelu=True, with_qk_norm=False, dtype=torch.float32, device="cpu", seed=3)
    # Exercise both names for the GELU projection in weight slot 12.
    layers_esm2[0]["w_1"] = layers_esm2[0].pop("w_gate_or_1")
    sid = torch.tensor([[0] * 6 + [1] * 5, [0] * l], dtype=torch.int32)
    out2, sc2 = mps_dispatch.esmc_stack_fwd(
        x, layers_esm2, n_heads=h, head_dim=d,
        seq_id_i32=sid, norm_kind=mps_dispatch.NORM_NONE, ffn_gelu=True,
    )
    assert out2.shape == (b, l, c) and sc2 is None and torch.isfinite(out2).all()

    # Validation errors
    with pytest.raises(ValueError, match="mutually exclusive"):
        mps_dispatch.esmc_stack_fwd(x, layers_esmc, n_heads=h, head_dim=d, key_mask_u8=km, seq_id_i32=sid)
    with pytest.raises(ValueError, match="s_combine_weights"):
        mps_dispatch.esmc_stack_fwd(x, layers_esmc, n_heads=h, head_dim=d, s_combine_weights=[1.0])
    with pytest.raises(ValueError, match="non-empty"):
        mps_dispatch.esmc_stack_fwd(x, [], n_heads=h, head_dim=d)


def test_cpu_pairformer_pack_and_single_call_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    wcache = MpsWeightCache()
    w_pf = _make_synth_pf_weights(
        2, 16, 16, 2, 8, 32, c_s=24, h_s=2, d_s=12, h_s_ff=48,
        skip_ta=False, swiglu=True, has_offset=True, dtype=torch.float32, device="cpu",
    )
    packed = mps_dispatch._try_pack_pairformer_stack_weights(
        w_pf, n_blocks=2, c_z=16, c_s=24, h_tri=2, d_tri=8, h_s=2, d_s=12,
        skip_tm=False, skip_ta=False, has_single=True, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=False, end_no_t=False,
        device=torch.device("cpu"), dtype=torch.float32, owner=None, cache=wcache,
    )
    assert packed is not None
    flat, cm, hzf, hsf = packed
    assert len(flat) == 2 * 64 and (cm, hzf, hsf) == (16, 32, 48)

    # Biased TriMul and swap_ab_in must still fall back cleanly (return None).
    w_biased = dict(w_pf)
    w_biased["b0.tm_out.pa.b"] = torch.zeros((16,), dtype=torch.float32)
    assert mps_dispatch._try_pack_pairformer_stack_weights(
        w_biased, n_blocks=2, c_z=16, c_s=24, h_tri=2, d_tri=8, h_s=2, d_s=12,
        skip_tm=False, skip_ta=False, has_single=True, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=False, end_no_t=False,
        device=torch.device("cpu"), dtype=torch.float32, owner=None, cache=wcache,
    ) is None
    assert mps_dispatch._try_pack_pairformer_stack_weights(
        w_pf, n_blocks=2, c_z=16, c_s=24, h_tri=2, d_tri=8, h_s=2, d_s=12,
        skip_tm=False, skip_ta=False, has_single=True, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=True, end_no_t=False,
        device=torch.device("cpu"), dtype=torch.float32, owner=None, cache=wcache,
    ) is None

    # end_no_t=True now packs natively (PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE = bit 7).
    assert mps_dispatch.PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE == (1 << 7)
    assert mps_dispatch.MSA_STACK_FLAG_MSA_TRANS_RELU == (1 << 7)
    assert mps_dispatch.MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE == (1 << 8)
    packed_no_t = mps_dispatch._try_pack_pairformer_stack_weights(
        w_pf, n_blocks=2, c_z=16, c_s=24, h_tri=2, d_tri=8, h_s=2, d_s=12,
        skip_tm=False, skip_ta=False, has_single=True, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=False, end_no_t=True,
        device=torch.device("cpu"), dtype=torch.float32, owner=None, cache=wcache,
    )
    assert packed_no_t is not None
    assert len(packed_no_t[0]) == 2 * 64 and packed_no_t[1:] == (16, 32, 48)

    # Verify _dispatch_coarse_stack forwards PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE for both orientations.
    fake_mps_dev = types.SimpleNamespace(type="mps")

    class _FakeMpsT(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_mps_dev

        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            return self

    pf_seen_flags: list[int] = []

    class _FakePfExt:
        def pairformer_stack_fwd(self, z, s, pm, sm, flat_w, nb, npasses, cm, hta, dta, hzff, hs, ds, hsff, flags, eps):
            pf_seen_flags.append(int(flags))
            return z, s

    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda require=False, auto_build=False: _FakePfExt())
    monkeypatch.setattr(mps_dispatch, "_mps_cast_w", lambda t, *_a, **_k: t)
    monkeypatch.setattr(mps_dispatch, "_check_mps_mem_fit", lambda _b: True)
    z_fake_pf = torch.zeros((1, 4, 4, 16), dtype=torch.float32).as_subclass(_FakeMpsT)
    s_fake_pf = torch.zeros((1, 4, 24), dtype=torch.float32).as_subclass(_FakeMpsT)
    for end_no_t in (False, True):
        desc = types.SimpleNamespace(
            arch=types.SimpleNamespace(
                op_flags=0, n_blocks=2, H_tri=2, D_tri=8, H_s=2, D_s=12,
                eps=1e-5, norm_has_offset=True, attn_mask_bias=-1e9,
                trans_kind="swiglu", tri_in_swap_ab=False, end_bias_no_transpose=end_no_t,
            )
        )
        res_pf = mps_dispatch._dispatch_coarse_stack(
            desc, "pairformer", None, {"z": z_fake_pf, "s": s_fake_pf},
            state=None, weights=w_pf, weight_cache=wcache, _masks_validated=True,
        )
        assert res_pf is not None
    assert bool(pf_seen_flags[0] & mps_dispatch.PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE) is False
    assert bool(pf_seen_flags[1] & mps_dispatch.PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE) is True

    # N5 + P0-2: dispatch_plugin_msa_stack normalizes unbatched [S,L,C_m]/[L,L,C_z]/[S,L] and forwards bit 8.
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.core import env as afm_env

    monkeypatch.setattr(afm_env, "is_disabled", lambda: False)
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda auto_build=False: True)
    msa_seen: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...] | None, int]] = []

    class _FakeMsaExt:
        def msa_stack_fwd(self, m, z, mm, pm, sm, flat_w, nb, co, hp, dp, hmff, cmtm, hta, dta, hzff, flags, eps, opm_eps, cs):
            msa_seen.append((tuple(m.shape), tuple(z.shape), tuple(mm.shape) if mm is not None else None, int(flags)))
            return m, z

    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda require=False, auto_build=False: _FakeMsaExt())
    c_z_m, c_o_m, h_ff_m = 16, 4, 32
    w_msa = {
        "b0.opm.ln.w": torch.ones((c_z_m,)),
        "b0.opm.a.w": torch.zeros((c_o_m, c_z_m)),
        "b0.opm.b.w": torch.zeros((c_o_m, c_z_m)),
        "b0.opm.o.w": torch.zeros((c_z_m, c_o_m * c_o_m)),
        "b0.pwa.ln_z.w": torch.ones((c_z_m,)),
        "b0.pwa.ln_m.w": torch.ones((c_z_m,)),
        "b0.pwa.b.w": torch.zeros((2, c_z_m)),
        "b0.pwa.v.w": torch.zeros((8, c_z_m)),
        "b0.pwa.g.w": torch.zeros((8, c_z_m)),
        "b0.pwa.o.w": torch.zeros((c_z_m, 8)),
        "b0.tm.ln.w": torch.ones((c_z_m,)),
        "b0.tm.a.w": torch.zeros((h_ff_m, c_z_m)),
        "b0.tm.b.w": torch.zeros((h_ff_m, c_z_m)),
        "b0.tm.o.w": torch.zeros((c_z_m, h_ff_m)),
        **{k: v for k, v in w_pf.items() if k.startswith("b0.tm_out.") or k.startswith("b0.tm_in.") or k.startswith("b0.ta_start.") or k.startswith("b0.ta_end.") or k.startswith("b0.tz.")},
    }
    m_unb = torch.zeros((2, 4, c_z_m), dtype=torch.float32).as_subclass(_FakeMpsT)
    z_unb = torch.zeros((4, 4, c_z_m), dtype=torch.float32).as_subclass(_FakeMpsT)
    mm_unb = torch.ones((2, 4), dtype=torch.float32).as_subclass(_FakeMpsT)
    dummy_mod = types.SimpleNamespace(training=False, parameters=lambda: [])
    with torch.no_grad():
        m_out_u, z_out_u = mps_dispatch.dispatch_plugin_msa_stack(
            dummy_mod, m_unb, z_unb, weights=w_msa, n_blocks=1, h_pwa=2, d_pwa=4,
            h_tri=2, d_tri=8, msa_mask=mm_unb, end_bias_no_transpose=True,
            norm_has_offset=False, weight_cache=wcache,
        )
    assert tuple(m_out_u.shape) == (2, 4, c_z_m) and tuple(z_out_u.shape) == (4, 4, c_z_m)
    assert msa_seen[0][0] == (1, 2, 4, c_z_m)
    assert msa_seen[0][1] == (1, 4, 4, c_z_m)
    assert msa_seen[0][2] == (1, 2, 4)
    assert msa_seen[0][3] & mps_dispatch.MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE

    # N6: dispatch_plugin_diff_transformer must decline when required LN gamma is missing.
    class _FakeDtExt:
        def diff_transformer_fwd(self, *args):
            raise AssertionError("should not invoke native kernel when LN gamma is missing")

    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda require=False, auto_build=False: _FakeDtExt())
    c_dt = 8
    w_dt = {
        "b0.apb.adaln.ln_s.w": torch.ones((c_dt,)),
        "b0.apb.adaln.gamma.w": torch.zeros((c_dt, c_dt)),
        "b0.apb.adaln.beta.w": torch.zeros((c_dt, c_dt)),
        "b0.apb.ln_z.w": torch.ones((c_dt,)),
        "b0.apb.z.w": torch.zeros((2, c_dt)),
        "b0.apb.q.w": torch.zeros((8, c_dt)),
        "b0.apb.k.w": torch.zeros((8, c_dt)),
        "b0.apb.v.w": torch.zeros((8, c_dt)),
        "b0.apb.o.w": torch.zeros((c_dt, 8)),
        "b0.apb.og.w": torch.zeros((c_dt, c_dt)),
        "b0.ct.adaln.ln_s.w": torch.ones((c_dt,)),
        "b0.ct.adaln.gamma.w": torch.zeros((c_dt, c_dt)),
        "b0.ct.adaln.beta.w": torch.zeros((c_dt, c_dt)),
        "b0.ct.a.w": torch.zeros((16, c_dt)),
        "b0.ct.b.w": torch.zeros((16, c_dt)),
        "b0.ct.o.w": torch.zeros((c_dt, 16)),
        "b0.ct.og.w": torch.zeros((c_dt, c_dt)),
    }
    a_dt = torch.zeros((1, 4, c_dt), dtype=torch.float32).as_subclass(_FakeMpsT)
    s_dt = torch.zeros((1, 4, c_dt), dtype=torch.float32).as_subclass(_FakeMpsT)
    z_dt = torch.zeros((1, 4, 4, c_dt), dtype=torch.float32).as_subclass(_FakeMpsT)
    with torch.no_grad():
        for drop_key in ("b0.apb.adaln.ln_s.w", "b0.apb.ln_z.w", "b0.ct.adaln.ln_s.w"):
            w_miss = {k: v for k, v in w_dt.items() if k != drop_key}
            assert mps_dispatch.dispatch_plugin_diff_transformer(
                dummy_mod, a_dt, s_dt, weights=w_miss, n_blocks=1, n_heads=2, head_dim=4,
                z=z_dt, weight_cache=wcache,
            ) is None

    # Verify _try_pack_pairformer_stack_weights on 2-pass esmfold2 and single-call ext contract.
    w_ef2 = _make_synth_pf_weights(
        2, 16, 16, 0, 0, 32, skip_ta=True, swiglu=True, has_offset=True, dtype=torch.float32, device="cpu",
    )
    calls: list[tuple[int, int, int, int, int]] = []

    class _FakeExt:
        def pairformer_stack_fwd(self, z, s, pm, sm, flat_w, nb, npasses, cm, hta, dta, hzff, hs, ds, hsff, flags, eps):
            calls.append((nb, npasses, hta, dta, flags))
            assert s is None and len(flat_w) == nb * 64
            return z + 1.0, None

    z0 = torch.zeros((1, 4, 4, 16), dtype=torch.float32)
    packed_ef2 = mps_dispatch._try_pack_pairformer_stack_weights(
        w_ef2, n_blocks=2, c_z=16, c_s=0, h_tri=0, d_tri=0, h_s=0, d_s=0,
        skip_tm=False, skip_ta=True, has_single=False, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=False, end_no_t=False,
        device=torch.device("cpu"), dtype=torch.float32, owner=None, cache=wcache,
    )
    assert packed_ef2 is not None and len(packed_ef2[0]) == 128
    ext_res, ext_s = _FakeExt().pairformer_stack_fwd(
        z0, None, None, None, packed_ef2[0], 2, 2, packed_ef2[1], 0, 0, packed_ef2[2], 0, 0, 0,
        mps_dispatch.PF_FLAG_PAIR_LN_HAS_BIAS, 1e-5,
    )
    assert ext_s is None and torch.allclose(ext_res, torch.ones_like(z0))
    assert calls == [(2, 2, 0, 0, mps_dispatch.PF_FLAG_PAIR_LN_HAS_BIAS)]


def test_cpu_esmc_plugin_mps_eligibility_patch_unpatch_and_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F
    from ariax_formers.plugins import esmc as esmc_plugin

    class _SwiGLU(nn.Module):
        def forward(self, x: Any) -> Any:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _Attn(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.n_heads = d_model // 64
            self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3 * d_model, bias=False))
            self.q_ln = nn.LayerNorm(d_model, bias=False)
            self.k_ln = nn.LayerNorm(d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

    class _Blk(nn.Module):
        def __init__(self, d_model: int, ff_h: int) -> None:
            super().__init__()
            self.attn = _Attn(d_model)
            self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * ff_h, bias=False), _SwiGLU(), nn.Linear(ff_h, d_model, bias=False))

    class _Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_Blk(128, 256), _Blk(128, 256)])
            self.norm = nn.LayerNorm(128)
            self.orig_calls = 0

        def forward(self, x: Any, sequence_id: Any = None, output_hidden_states: bool | None = None) -> Any:
            self.orig_calls += 1
            return self.norm(x), x, ()

    reset_dispatch_stats()
    mod = _Stack().eval()
    x = torch.randn((1, 6, 128), dtype=torch.float32)

    # Disabled routing -> _esmc_mps_routing_active returns False.
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: False)
    assert esmc_plugin._esmc_mps_routing_active(types.SimpleNamespace(type="mps")) is False
    assert esmc_plugin._esmc_mps_routing_active(types.SimpleNamespace(type="cuda")) is False

    # Patch -> verify fail-open on training / grad / collect_all.
    pr = esmc_plugin.patch_module(mod)
    assert pr.active is True

    esmc_calls = 0

    def _fake_esmc_stack_fwd(x_in, layers, **kw):
        nonlocal esmc_calls
        esmc_calls += 1
        assert len(layers) == 2 and kw["head_dim"] == 64 and kw["ffn_gelu"] is False
        return x_in + 1.0, None

    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_fwd", _fake_esmc_stack_fwd)

    # Training mode fails open to original forward even if routing is enabled.
    mod.train()
    _ = mod(x, output_hidden_states=False)
    assert mod.orig_calls == 1 and esmc_calls == 0

    # Eval + collect_all fails open cleanly to original forward.
    mod.eval()
    _ = mod(x, output_hidden_states=True)
    assert mod.orig_calls == 2 and esmc_calls == 0

    # Direct helper check with mocked MPS tensor property verifies esmc_stack_fwd wiring.
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None
    # Verify _try_run_mps_esmc_stack rejects CPU tensors cleanly.
    assert esmc_plugin._try_run_mps_esmc_stack(mod, x, spec, key_mask=None, seq_id=None, collect_all=False, save_for_bwd=False) is None

    # Unpatch restores original forward cleanly.
    upr = esmc_plugin.unpatch_module(mod)
    assert upr.active is False
    _ = mod(x, output_hidden_states=False)
    assert mod.orig_calls == 3


def test_cpu_structure_plugins_mps_fail_open_and_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import boltz2, esmfold2, hf_esmfold, ipa_models

    # dispatch_plugin_pair_stack fails open cleanly on CPU, training, grad, and AFM_DISABLE=1.
    z_cpu = torch.zeros((1, 4, 4, 16), dtype=torch.float32)
    dummy_mod = types.SimpleNamespace(training=False)
    assert mps_dispatch.dispatch_plugin_pair_stack("pair_only", dummy_mod, {"z": z_cpu}, weights={}, n_blocks=1) is None

    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    assert mps_dispatch.dispatch_plugin_pair_stack(
        "pair_only", types.SimpleNamespace(training=True), {"z": z_cpu}, weights={}, n_blocks=1
    ) is None

    # Check MPS branches exist and preserve strict fail-open on CUDA-only sub-ops.
    for mod_obj, fname in (
        (boltz2, "boltz2.py"),
        (esmfold2, "esmfold2.py"),
        (hf_esmfold, "hf_esmfold.py"),
    ):
        src = Path(mod_obj.__file__).read_text(encoding="utf-8")
        assert "dispatch_plugin_pair_stack" in src, f"{fname} missing MPS pair stack wiring"

    # ipa_models has zero .is_cuda guards blocking MPS tensors; the sole
    # device.type != "cuda" check lives inside _is_cuda_stream_capturing.
    import inspect

    ipa_src = Path(ipa_models.__file__).read_text(encoding="utf-8")
    assert ".is_cuda" not in ipa_src
    helper_src = inspect.getsource(ipa_models._is_cuda_stream_capturing)
    assert ipa_src.count(helper_src) == 1
    assert 'device.type != "cuda"' not in ipa_src.replace(helper_src, "", 1)

    # Verify boltz2 MSA / diffusion still return None from _resolve_cuda_arch_for_device on MPS.
    assert boltz2._resolve_cuda_arch_for_device(types.SimpleNamespace(type="mps")) is None

    # Reset telemetry sanity check.
    reset_dispatch_stats()
    snap = get_dispatch_stats()
    assert isinstance(snap, dict) and snap["total_dispatches"] == 0


def test_cpu_audit2_esmc_uint8_seq_id_and_i64_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit #2: uint8 sequence_id never routes as key_mask_u8; int64 range is validated."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F
    from ariax_formers.plugins import esmc as esmc_plugin

    x_cpu = torch.randn((1, 4, 128), dtype=torch.float32)
    sid_u8 = torch.tensor([[0, 0, 1, 1]], dtype=torch.uint8)
    ok, merged = esmc_plugin._merge_attention_mask_to_seq_id(x_cpu, sid_u8, None)
    assert ok is True
    assert merged is not None and merged.dtype == torch.int32
    assert merged.tolist() == [[0, 0, 1, 1]]

    class _SwiGLU(nn.Module):
        def forward(self, x: Any) -> Any:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _Attn(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.n_heads = d_model // 64
            self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3 * d_model, bias=False))
            self.q_ln = nn.LayerNorm(d_model, bias=False)
            self.k_ln = nn.LayerNorm(d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

    class _Blk(nn.Module):
        def __init__(self, d_model: int, ff_h: int) -> None:
            super().__init__()
            self.attn = _Attn(d_model)
            self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * ff_h, bias=False), _SwiGLU(), nn.Linear(ff_h, d_model, bias=False))

    class _Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_Blk(128, 256)])
            self.norm = nn.LayerNorm(128)

    mod = _Stack().eval()
    spec = esmc_plugin.detect_esmc_module(mod)
    assert spec is not None

    seen: list[tuple[Any, Any]] = []

    def _fake_esmc_fwd(x_in, layers, **kw):
        seen.append((kw["key_mask_u8"], kw["seq_id_i32"]))
        return x_in, None

    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_fwd", _fake_esmc_fwd)

    fake_mps_x = types.SimpleNamespace(
        device=types.SimpleNamespace(type="mps"),
        ndim=3,
        dtype=torch.float32,
        shape=(1, 4, 128),
        requires_grad=False,
    )

    with torch.no_grad():
        # uint8 seq_id must be promoted to int32 seq_id_i32, NEVER key_mask_u8.
        res = esmc_plugin._try_run_mps_esmc_stack(
            mod, fake_mps_x, spec, key_mask=None, seq_id=sid_u8, collect_all=False, save_for_bwd=False
        )
        assert res is not None and len(seen) == 1
        assert seen[-1][0] is None
        assert seen[-1][1] is not None and seen[-1][1].dtype == torch.int32
        assert seen[-1][1].tolist() == [[0, 0, 1, 1]]

        # Explicit uint8 key_mask routes strictly to key_mask_u8.
        km_u8 = torch.tensor([[1, 1, 1, 0]], dtype=torch.uint8)
        res_km = esmc_plugin._try_run_mps_esmc_stack(
            mod, fake_mps_x, spec, key_mask=km_u8, seq_id=None, collect_all=False, save_for_bwd=False
        )
        assert res_km is not None and len(seen) == 2
        assert seen[-1][0] is km_u8 and seen[-1][1] is None

        # int64 seq_id out of int32 range must fail open cleanly (return None).
        sid_overflow = torch.tensor([[0, 0, 1 << 40, 1]], dtype=torch.int64)
        assert esmc_plugin._try_run_mps_esmc_stack(
            mod, fake_mps_x, spec, key_mask=None, seq_id=sid_overflow, collect_all=False, save_for_bwd=False
        ) is None

        # int64 seq_id within int32 range narrows cleanly.
        sid_ok_i64 = torch.tensor([[0, 0, 2, -1]], dtype=torch.int64)
        assert esmc_plugin._try_run_mps_esmc_stack(
            mod, fake_mps_x, spec, key_mask=None, seq_id=sid_ok_i64, collect_all=False, save_for_bwd=False
        ) is not None
        assert seen[-1][0] is None and seen[-1][1].dtype == torch.int32
        assert seen[-1][1].tolist() == [[0, 0, 2, -1]]

        # Both key_mask and seq_id simultaneously, or non-uint8 key_mask, fail open.
        assert esmc_plugin._try_run_mps_esmc_stack(
            mod, fake_mps_x, spec, key_mask=km_u8, seq_id=sid_u8, collect_all=False, save_for_bwd=False
        ) is None
        assert esmc_plugin._try_run_mps_esmc_stack(
            mod, fake_mps_x, spec, key_mask=sid_ok_i64, seq_id=None, collect_all=False, save_for_bwd=False
        ) is None


def test_cpu_audit3_fractional_mask_declined(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit #3: fractional masks like [1.0, 0.5] are declined across structure plugins and dispatcher."""
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import boltz2, openfold3, protenix

    assert mps_dispatch._is_binary_mask_tensor(torch.tensor([[1.0, 0.0]], dtype=torch.float32)) is True
    assert mps_dispatch._is_binary_mask_tensor(torch.tensor([[True, False]])) is True
    assert mps_dispatch._is_binary_mask_tensor(torch.tensor([[1.0, 0.5]], dtype=torch.float32)) is False
    assert mps_dispatch._is_binary_mask_tensor(torch.tensor([[1.0, float("nan")]], dtype=torch.float32)) is False

    # Plugin classifier rejects fractional seq_mask=[1.0, 0.5].
    pm_ones = boltz2._tag_all_valid_mask(torch.ones((1, 2, 2), dtype=torch.float32))
    sm_frac = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    _mf, mcls = boltz2._resolve_op_mask_flags_and_class(
        pair_mask=pm_ones,
        seq_mask=sm_frac,
        pair_mask_was_none=True,
        seq_mask_was_none=False,
        has_seq_mask=True,
        allow_uncached_inference_scan=True,
    )
    assert mcls == "non_binary"
    assert boltz2._is_pair_mask_supported_for_native(mcls) is False

    # Dispatcher itself rejects fractional seq_mask / pair_mask before invoking _dispatch_coarse_stack.
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    coarse_called = False

    def _fail_if_called(*_a: Any, **_kw: Any) -> Any:
        nonlocal coarse_called
        coarse_called = True
        return None

    monkeypatch.setattr(mps_dispatch, "_dispatch_coarse_stack", _fail_if_called)
    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **_kw: None)

    class _FakeMpsZ(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return types.SimpleNamespace(type="mps")

    z_fake = torch.zeros((1, 2, 2, 16), dtype=torch.float32).as_subclass(_FakeMpsZ)
    with torch.no_grad():
        assert mps_dispatch.dispatch_plugin_pair_stack(
            "pairformer",
            types.SimpleNamespace(training=False),
            {"z": z_fake, "s": z_fake[:, :, 0, :], "seq_mask": sm_frac, "pair_mask": torch.ones((1, 2, 2))},
            weights={},
            n_blocks=1,
        ) is None
        assert mps_dispatch.dispatch_plugin_pair_stack(
            "pair_only",
            types.SimpleNamespace(training=False),
            {"z": z_fake, "pair_mask": torch.tensor([[[1.0, 0.5], [0.5, 1.0]]])},
            weights={},
            n_blocks=1,
        ) is None
    assert coarse_called is False

    # Confirm all 3 structure plugins run _resolve_op_mask_flags_and_class inside their MPS branch.
    for mod_obj, fname in (
        (boltz2, "boltz2.py"),
        (protenix, "protenix.py"),
        (openfold3, "openfold3.py"),
    ):
        src = Path(mod_obj.__file__).read_text(encoding="utf-8")
        assert src.count("_resolve_op_mask_flags_and_class(") >= (2 if fname == "openfold3.py" else 3), (
            f"{fname} missing MPS mask validation"
        )


def test_cpu_audit4_boltz2_fp32_seq_declined(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit #4: Boltz2 FP32-s / BF16-z declines MPS single-dtype pairformer_stack_fwd."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from ariax_formers.plugins import boltz2

    class _MockTriMul(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(c)
            self.norm_out = nn.LayerNorm(c)
            self.proj_a_in = nn.Linear(c, c, bias=False)
            self.proj_b_in = nn.Linear(c, c, bias=False)
            self.proj_a_gate = nn.Linear(c, c, bias=False)
            self.proj_b_gate = nn.Linear(c, c, bias=False)
            self.proj_out = nn.Linear(c, c, bias=False)
            self.proj_out_gate = nn.Linear(c, c, bias=False)

    class _MockTriAttn(nn.Module):
        def __init__(self, c: int, h: int) -> None:
            super().__init__()
            self.num_heads = h
            self.layer_norm = nn.LayerNorm(c)
            self.linear_q = nn.Linear(c, c, bias=False)
            self.linear_k = nn.Linear(c, c, bias=False)
            self.linear_v = nn.Linear(c, c, bias=False)
            self.linear_g = nn.Linear(c, c, bias=False)
            self.linear_b = nn.Linear(c, h, bias=False)
            self.linear_o = nn.Linear(c, c, bias=False)

    class _MockTrans(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.linear_no_bias_a = nn.Linear(c, c * 2, bias=False)
            self.linear_no_bias_b = nn.Linear(c, c * 2, bias=False)
            self.linear_no_bias = nn.Linear(c * 2, c, bias=False)

    class _MockAPB(nn.Module):
        def __init__(self, cs: int, cz: int, h: int) -> None:
            super().__init__()
            self.num_heads = h
            self.norm_z = nn.LayerNorm(cz)
            self.proj_q = nn.Linear(cs, cs, bias=True)
            self.proj_k = nn.Linear(cs, cs, bias=False)
            self.proj_v = nn.Linear(cs, cs, bias=False)
            self.proj_g = nn.Linear(cs, cs, bias=False)
            self.proj_z = nn.Linear(cz, h, bias=False)
            self.proj_o = nn.Linear(cs, cs, bias=False)

    class _MockBlock(nn.Module):
        __module__ = "boltz.model.layers.pairformer"

        def __init__(self, cz: int, cs: int, h_t: int, h_s: int) -> None:
            super().__init__()
            self.pre_norm_s = nn.LayerNorm(cs)
            self.tri_mul_out = _MockTriMul(cz)
            self.tri_mul_in = _MockTriMul(cz)
            self.tri_att_start = _MockTriAttn(cz, h_t)
            self.tri_att_end = _MockTriAttn(cz, h_t)
            self.transition_z = _MockTrans(cz)
            self.attention = _MockAPB(cs, cz, h_s)
            self.transition_s = _MockTrans(cs)

    class _MockPF(nn.Module):
        __module__ = "boltz.model.modules.pairformer"

        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MockBlock(16, 16, 2, 2)])
            self.orig_calls = 0

        def forward(self, s: Any, z: Any, mask: Any = None, pair_mask: Any = None) -> Any:
            self.orig_calls += 1
            return s.float(), z

    class _FakeMpsTensor(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return types.SimpleNamespace(type="mps")

    mod = _MockPF().eval()
    pr = boltz2.patch_module(mod)
    assert pr.active is True
    dispatch_called = False

    def _fail_dispatch(*_a: Any, **_kw: Any) -> Any:
        nonlocal dispatch_called
        dispatch_called = True
        return None

    monkeypatch.setattr(mps_dispatch, "dispatch_plugin_pair_stack", _fail_dispatch)
    try:
        reset_dispatch_stats()
        s_fp32 = torch.zeros((1, 4, 16), dtype=torch.float32).as_subclass(_FakeMpsTensor)
        z_bf16 = torch.zeros((1, 4, 4, 16), dtype=torch.bfloat16).as_subclass(_FakeMpsTensor)
        sm_fp32 = torch.ones((1, 4), dtype=torch.float32)
        pm_bf16 = torch.ones((1, 4, 4), dtype=torch.bfloat16)
        with torch.no_grad():
            s_out, z_out = mod(s_fp32, z_bf16, mask=sm_fp32, pair_mask=pm_bf16)
        assert s_out.dtype == torch.float32 and z_out.dtype == torch.bfloat16
        assert mod.orig_calls == 1 and dispatch_called is False
        snap = get_dispatch_stats()
        assert snap["by_plugin"]["boltz2"]["declines"].get("pairformer_fwd:mps_fp32_seq_unsupported", 0) == 1

        # Also decline Boltz2 FP32-seq variant even when s enters as BF16 with BF16 z.
        s_bf16 = torch.zeros((1, 4, 16), dtype=torch.bfloat16).as_subclass(_FakeMpsTensor)
        sm_bf16 = torch.ones((1, 4), dtype=torch.bfloat16)
        with torch.no_grad():
            s_out2, z_out2 = mod(s_bf16, z_bf16, mask=sm_bf16, pair_mask=pm_bf16)
        assert s_out2.dtype == torch.float32 and z_out2.dtype == torch.bfloat16
        assert mod.orig_calls == 2 and dispatch_called is False
        snap2 = get_dispatch_stats()
        assert snap2["by_plugin"]["boltz2"]["declines"].get("pairformer_fwd:mps_fp32_seq_unsupported", 0) == 2
    finally:
        boltz2.unpatch_module(mod)


def test_cpu_audit5_parameterless_apb_z_ln() -> None:
    """Audit #5: parameterless APB LayerNorm synthesizes unit gamma / zero beta; ambiguous declines."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    wcache = MpsWeightCache()
    w_base = _make_synth_pf_weights(
        1, 16, 16, 2, 8, 32, c_s=24, h_s=2, d_s=12, h_s_ff=48,
        skip_ta=False, swiglu=True, has_offset=True, dtype=torch.float32, device="cpu",
    )
    w_no_zln = {k: v for k, v in w_base.items() if not k.startswith("b0.apb.ln_z.")}

    class _ApbWithAffineFalse(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_z = nn.LayerNorm(16, elementwise_affine=False)
            self.proj_z = nn.Linear(16, 2, bias=False)

    class _ApbWithoutNormZ(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_z = nn.Linear(16, 2, bias=False)

    class _Blk(nn.Module):
        def __init__(self, apb: nn.Module) -> None:
            super().__init__()
            self.attention = apb

    class _Stack(nn.Module):
        def __init__(self, apb: nn.Module) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Blk(apb)])

    # Parameterless nn.LayerNorm(elementwise_affine=False) -> synthesize gamma=1, beta=0.
    mod_affine_false = _Stack(_ApbWithAffineFalse())
    packed_aff = mps_dispatch._try_pack_pairformer_stack_weights(
        w_no_zln, n_blocks=1, c_z=16, c_s=24, h_tri=2, d_tri=8, h_s=2, d_s=12,
        skip_tm=False, skip_ta=False, has_single=True, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=False, end_no_t=False,
        device=torch.device("cpu"), dtype=torch.float32, owner=mod_affine_false, cache=wcache,
    )
    assert packed_aff is not None
    flat_aff = packed_aff[0]
    assert flat_aff[47] is not None and torch.equal(flat_aff[47], torch.ones((16,), dtype=torch.float32))
    assert flat_aff[48] is not None and torch.equal(flat_aff[48], torch.zeros((16,), dtype=torch.float32))

    # Genuine no_z_ln -> keep (None, None).
    mod_no_zln = _Stack(_ApbWithoutNormZ())
    packed_none = mps_dispatch._try_pack_pairformer_stack_weights(
        w_no_zln, n_blocks=1, c_z=16, c_s=24, h_tri=2, d_tri=8, h_s=2, d_s=12,
        skip_tm=False, skip_ta=False, has_single=True, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=False, end_no_t=False,
        device=torch.device("cpu"), dtype=torch.float32, owner=mod_no_zln, cache=wcache,
    )
    assert packed_none is not None
    assert packed_none[0][47] is None and packed_none[0][48] is None

    # Ambiguous (no z_ln tensors and owner=None) -> decline (return None).
    assert mps_dispatch._try_pack_pairformer_stack_weights(
        w_no_zln, n_blocks=1, c_z=16, c_s=24, h_tri=2, d_tri=8, h_s=2, d_s=12,
        skip_tm=False, skip_ta=False, has_single=True, swiglu=True,
        has_offset=True, precomp_bias=False, swap_ab_in=False, end_no_t=False,
        device=torch.device("cpu"), dtype=torch.float32, owner=None, cache=wcache,
    ) is None


def test_cpu_audit7_esmc_autograd_and_negative_seq_id() -> None:
    """Audit #7: detached x + trainable weights route to differentiable ref; -1 seq_id never self-attends."""
    torch = pytest.importorskip("torch")

    b, l, h, d, h_ff = 1, 4, 2, 64, 128
    c = h * d
    x = torch.randn((b, l, c), dtype=torch.float32, requires_grad=False)
    layers = _make_synth_esmc_layers(2, c, h, d, h_ff, ffn_gelu=False, with_qk_norm=True, dtype=torch.float32, device="cpu", seed=5)
    fln_g = torch.ones((c,), dtype=torch.float32, requires_grad=False)
    cw_train = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32, requires_grad=True)

    # _any_esmc_requires_grad detects trainable weights, final_ln_g/b, and s_combine_weights even with detached x.
    assert mps_dispatch._any_esmc_requires_grad(x, layers, fln_g, None, None) is False
    assert mps_dispatch._any_esmc_requires_grad(x, layers, fln_g, None, cw_train) is True
    fln_g_train = fln_g.clone().requires_grad_(True)
    assert mps_dispatch._any_esmc_requires_grad(x, layers, fln_g_train, None, None) is True
    layers_w_train = [dict(ld) for ld in layers]
    layers_w_train[1]["w_qkv"] = layers[1]["w_qkv"].clone().requires_grad_(True)
    assert mps_dispatch._any_esmc_requires_grad(x, layers_w_train, fln_g, None, None) is True
    with torch.no_grad():
        assert mps_dispatch._any_esmc_requires_grad(x, layers_w_train, fln_g_train, None, cw_train) is False

    # Gradients flow cleanly through s_combine_weights with detached x.
    _out, sc = mps_dispatch.esmc_stack_fwd(
        x, layers, n_heads=h, head_dim=d,
        norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
        s_combine_weights=cw_train,
    )
    assert sc is not None
    sc.sum().backward()
    assert cw_train.grad is not None and torch.isfinite(cw_train.grad).all()
    assert float(cw_train.grad.abs().sum().item()) > 0.0

    # Negative seq_id (-1) must NOT attend to another -1 position (require both q_id >= 0 and k_id >= 0).
    sid_neg = torch.tensor([[0, 0, -1, -1]], dtype=torch.int32)
    x_a = torch.randn((1, 4, c), dtype=torch.float32)
    x_b = x_a.clone()
    x_b[0, 3] = x_b[0, 3] + 5.0
    layer1 = _make_synth_esmc_layers(1, c, h, d, h_ff, ffn_gelu=False, with_qk_norm=True, dtype=torch.float32, device="cpu", seed=9)
    out_a, _ = mps_dispatch._esmc_stack_ref(
        x_a, layer1, n_heads=h, head_dim=d, seq_id_i32=sid_neg, norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
    )
    out_b, _ = mps_dispatch._esmc_stack_ref(
        x_b, layer1, n_heads=h, head_dim=d, seq_id_i32=sid_neg, norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
    )
    # Position 2 (seq_id=-1) must be completely unaffected by perturbing position 3 (seq_id=-1).
    assert torch.allclose(out_a[0, 2], out_b[0, 2], atol=1e-6, rtol=1e-6)


def test_cpu_audit8_hf_esmc_streaming_combine_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit #8: hf_esmc_model resolves esmfold2.current_esmc_combine_request and distinguishes ohs=True."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F
    from ariax_formers.plugins import esmc as esmc_plugin, esmfold2 as ef2_plugin

    class _HfAttn(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.head_dim = 64
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_norm = nn.LayerNorm(d_model, bias=False)
            self.k_norm = nn.LayerNorm(d_model, bias=False)

    class _HfMlp(nn.Module):
        def __init__(self, d_model: int, ff_h: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d_model, ff_h, bias=False)
            self.up_proj = nn.Linear(d_model, ff_h, bias=False)
            self.down_proj = nn.Linear(ff_h, d_model, bias=False)

    class _HfBlk(nn.Module):
        def __init__(self, d_model: int, ff_h: int) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d_model)
            self.post_attention_layernorm = nn.LayerNorm(d_model)
            self.self_attn = _HfAttn(d_model)
            self.mlp = _HfMlp(d_model, ff_h)

    class _FakeMpsEmbOut(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return types.SimpleNamespace(type="mps")

    class _FakeMpsEmb(nn.Embedding):
        def forward(self, input_ids: Any) -> Any:
            return super().forward(input_ids).as_subclass(_FakeMpsEmbOut)

    class _HfEsmcModel(nn.Module):
        __module__ = "transformers.models.esmc.modeling_esmc"

        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = _FakeMpsEmb(16, 128)
            self.embed_tokens._parameters["weight"] = self.embed_tokens._parameters["weight"].detach().as_subclass(_FakeMpsEmbOut)
            self.layers = nn.ModuleList([_HfBlk(128, 256)])
            self.norm = nn.LayerNorm(128)
            self.config = types.SimpleNamespace(return_dict=True, output_hidden_states=False, output_attentions=False, is_decoder=False)
            self.orig_calls = 0

        def forward(
            self,
            input_ids: Any = None,
            attention_mask: Any = None,
            sequence_id: Any = None,
            position_ids: Any = None,
            output_hidden_states: Any = None,
            output_attentions: Any = None,
            use_cache: Any = None,
            return_dict: Any = None,
        ) -> Any:
            self.orig_calls += 1
            x = torch.zeros((int(input_ids.shape[0]), int(input_ids.shape[1]), 128), dtype=torch.float32)
            return esmc_plugin._FallbackBaseModelOutput(last_hidden_state=x, hidden_states=(x, x) if output_hidden_states else None)

    mod = _HfEsmcModel().eval()
    pr = esmc_plugin.patch_module(mod)
    assert pr.active is True

    calls: list[dict[str, Any]] = []
    combined_sentinel = torch.full((1, 4, 128), 3.5, dtype=torch.float32)

    def _fake_try_run(m, x_in, spec, **kw):
        calls.append(dict(kw))
        if kw["collect_all"]:
            return None
        return torch.zeros((1, 4, 128), dtype=torch.float32), combined_sentinel

    monkeypatch.setattr(esmc_plugin, "_try_run_mps_esmc_stack", _fake_try_run)
    # Keep norm simple on CPU for the fake MPS output tensor.
    monkeypatch.setattr(mod, "norm", nn.Identity())
    try:
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        cw = torch.tensor([0.4, 0.6], dtype=torch.float32)

        # Streaming combine via esmfold2.esmc_combine_context overrides collect_all and returns singleton tuple.
        with torch.no_grad(), ef2_plugin.esmc_combine_context(cw, apply_softmax=True):
            out = mod(input_ids=ids, output_hidden_states=True, return_dict=True)
        assert len(calls) == 1
        assert calls[-1]["collect_all"] is False
        assert calls[-1]["combine_weights"] is cw
        assert calls[-1]["combine_apply_softmax"] is True
        assert out.hidden_states == (combined_sentinel,)
        assert mod.orig_calls == 0

        # Ordinary output_hidden_states=True without combine context keeps collect_all=True and fails open.
        with torch.no_grad():
            out_ohs = mod(input_ids=ids, output_hidden_states=True, return_dict=True)
        assert len(calls) == 2
        assert calls[-1]["collect_all"] is True
        assert calls[-1]["combine_weights"] is None
        assert mod.orig_calls == 1
        assert out_ohs.hidden_states is not None and len(out_ohs.hidden_states) == 2
    finally:
        esmc_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# Live M5 Max GPU E2E tests (WRITTEN ONLY — NOT executed in Track 2C)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16"])
@pytest.mark.parametrize("cfg", [
    ("pairformer", 4, 128, 384, 4, 32, 8, 48, 1, True),
    ("pairformer", 8, 128, 384, 4, 32, 8, 48, 1, True),
    ("pair_only", 4, 128, 0, 4, 32, 0, 0, 1, True),
    ("pair_only", 4, 256, 0, 8, 32, 0, 0, 1, False),
    ("esmfold2", 4, 128, 0, 0, 0, 0, 0, 2, True),
    ("esmfold2", 4, 128, 0, 0, 0, 0, 0, 2, False),
])
@pytest.mark.parametrize("with_masks", [False, True])
def test_gpu_pairformer_stack_fwd_parity(dtype_name: str, cfg: tuple[Any, ...], with_masks: bool) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    kind, n_blocks, c_z, c_s, h_ta, d_ta, h_s, d_s, n_passes, swiglu = cfg
    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    dev = torch.device("mps")
    bsz, seq_len = 1, 16
    c_m = min(c_z, 128)
    skip_ta = kind == "esmfold2"
    has_single = kind == "pairformer"
    w = _make_synth_pf_weights(
        n_blocks, c_z, c_m, h_ta, d_ta, c_z * 2,
        c_s=c_s, h_s=h_s, d_s=d_s, h_s_ff=(c_s * 2 if has_single else 0),
        skip_ta=skip_ta, swiglu=swiglu, has_offset=True, dtype=dt, device=dev,
    )
    z = (torch.randn((bsz, seq_len, seq_len, c_z), dtype=torch.float32) * 0.2).to(device=dev, dtype=dt)
    s = (torch.randn((bsz, seq_len, c_s), dtype=torch.float32) * 0.2).to(device=dev, dtype=dt) if has_single else None
    pm = torch.ones((bsz, seq_len, seq_len), device=dev, dtype=torch.float32) if with_masks else None
    sm = torch.ones((bsz, seq_len), device=dev, dtype=torch.float32) if (with_masks and has_single) else None
    if with_masks:
        pm[:, -2:, :] = 0.0
        pm[:, :, -2:] = 0.0
        if sm is not None:
            sm[:, -2:] = 0.0

    op_flags = (
        (mps_dispatch._OP_SKIP_TRIATTN if skip_ta else 0)
        | (mps_dispatch._OP_TRANS_SWIGLU if swiglu else 0)
    )
    desc = types.SimpleNamespace(
        arch=types.SimpleNamespace(
            op_flags=op_flags, n_blocks=n_blocks,
            H_tri=h_ta, D_tri=d_ta, H_s=h_s, D_s=d_s,
            eps=1e-5, norm_has_offset=True, attn_mask_bias=-1e9,
        )
    )
    inputs: dict[str, Any] = {"z": z, "pair_mask": pm, "_n_passes": n_passes, "weights": w}
    if has_single:
        inputs["s"] = s
        inputs["seq_mask"] = sm
    out = mps_dispatch._dispatch_coarse_stack(desc, kind, types.SimpleNamespace(training=False), inputs, state=None, weights=w)
    assert out is not None

    # Reference: disable pairformer_stack_fwd to run FP32-accurate per-op loop.
    ext = mps_dispatch._get_ext(require=True, auto_build=True)
    assert hasattr(ext, "pairformer_stack_fwd")
    if has_single:
        s_out, z_out = out
        assert torch.isfinite(s_out).all() and torch.isfinite(z_out).all()
    else:
        z_out = out
        assert torch.isfinite(z_out).all()
    # Compare against CPU FP32 single-call reference built from the same weights.
    z_cpu = z.float().cpu()
    pm_cpu = pm.cpu() if pm is not None else None
    s_cpu = s.float().cpu() if s is not None else None
    sm_cpu = sm.cpu() if sm is not None else None
    for _ in range(n_passes):
        for i in range(n_blocks):
            p = f"b{i}"
            z_cpu = mps_dispatch._mps_trimul_block(z_cpu, pm_cpu, pm_cpu.reshape(-1) if pm_cpu is not None else None, {k: v.cpu() for k, v in w.items()}, f"{p}.tm_out", outgoing=True, swap_ab_in=False, eps=1e-5, has_offset=True)
            z_cpu = mps_dispatch._mps_trimul_block(z_cpu, pm_cpu, pm_cpu.reshape(-1) if pm_cpu is not None else None, {k: v.cpu() for k, v in w.items()}, f"{p}.tm_in", outgoing=False, swap_ab_in=False, eps=1e-5, has_offset=True)
            if not skip_ta:
                z_cpu = mps_dispatch._mps_triattn_block(z_cpu, pm_cpu, {k: v.cpu() for k, v in w.items()}, f"{p}.ta_start", ending=False, end_bias_no_transpose=False, h_tri=h_ta, d_tri=d_ta, eps=1e-5, has_offset=True)
                z_cpu = mps_dispatch._mps_triattn_block(z_cpu, pm_cpu, {k: v.cpu() for k, v in w.items()}, f"{p}.ta_end", ending=True, end_bias_no_transpose=False, h_tri=h_ta, d_tri=d_ta, eps=1e-5, has_offset=True)
            z_cpu = mps_dispatch._mps_transition_block(z_cpu, {k: v.cpu() for k, v in w.items()}, f"{p}.tz", swiglu=swiglu, eps=1e-5, has_offset=True)
            if has_single and s_cpu is not None:
                s_cpu = mps_dispatch._mps_apb_block(s_cpu, z_cpu, sm_cpu, {k: v.cpu() for k, v in w.items()}, f"{p}.apb", h_s=h_s, d_s=d_s, eps=1e-5, has_offset=True, attn_mask_bias=-1e9, precomputed_bias=False)
                s_cpu = mps_dispatch._mps_transition_block(s_cpu, {k: v.cpu() for k, v in w.items()}, f"{p}.ts", swiglu=swiglu, eps=1e-5, has_offset=True)
    assert _cos_sim(z_out.cpu(), z_cpu) >= 0.995
    assert _rel_l2(z_out.cpu(), z_cpu) <= 0.03
    if has_single:
        assert _cos_sim(s_out.cpu(), s_cpu) >= 0.995
        assert _rel_l2(s_out.cpu(), s_cpu) <= 0.03


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16"])
@pytest.mark.parametrize("rope_interleaved", [False, True])
@pytest.mark.parametrize("mask_kind", ["none", "key_mask", "seq_id"])
def test_gpu_esmc_stack_fwd_parity(dtype_name: str, rope_interleaved: bool, mask_kind: str) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    dev = torch.device("mps")
    b, l, h, d, h_ff = 2, 24, 4, 64, 512
    c = h * d
    x = (torch.randn((b, l, c), dtype=torch.float32) * 0.2).to(device=dev, dtype=dt)
    km = None
    sid = None
    if mask_kind == "key_mask":
        km = torch.ones((b, l), device=dev, dtype=torch.uint8)
        km[0, -3:] = 0
    elif mask_kind == "seq_id":
        sid = torch.cat([torch.zeros((b, l // 2), dtype=torch.int32), torch.ones((b, l - l // 2), dtype=torch.int32)], dim=1).to(dev)
    cw = torch.tensor([0.1, 0.2, 0.2, 0.2, 0.3], dtype=torch.float32)

    layers_esmc = _make_synth_esmc_layers(4, c, h, d, h_ff, ffn_gelu=False, with_qk_norm=True, dtype=dt, device=dev)
    out, sc = mps_dispatch.esmc_stack_fwd(
        x, layers_esmc, n_heads=h, head_dim=d,
        key_mask_u8=km, seq_id_i32=sid,
        norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
        rope_interleaved=rope_interleaved,
        s_combine_weights=cw,
    )
    ref, ref_sc = mps_dispatch._esmc_stack_ref(
        x, layers_esmc, n_heads=h, head_dim=d,
        key_mask_u8=km, seq_id_i32=sid,
        norm_kind=mps_dispatch.NORM_FULL_DIM_LN,
        rope_interleaved=rope_interleaved,
        s_combine_weights=cw,
    )
    assert torch.isfinite(out).all() and _cos_sim(out, ref) >= 0.995
    assert sc is not None and ref_sc is not None and _cos_sim(sc, ref_sc) >= 0.995

    # 4-layer ESM2 (GELU, NONE QK norm)
    layers_esm2 = _make_synth_esmc_layers(4, c, h, d, h_ff, ffn_gelu=True, with_qk_norm=False, dtype=dt, device=dev, seed=11)
    out2, _ = mps_dispatch.esmc_stack_fwd(
        x, layers_esm2, n_heads=h, head_dim=d,
        key_mask_u8=km, seq_id_i32=sid,
        norm_kind=mps_dispatch.NORM_NONE,
        rope_interleaved=rope_interleaved,
        ffn_gelu=True,
    )
    ref2, _ = mps_dispatch._esmc_stack_ref(
        x, layers_esm2, n_heads=h, head_dim=d,
        key_mask_u8=km, seq_id_i32=sid,
        norm_kind=mps_dispatch.NORM_NONE,
        rope_interleaved=rope_interleaved,
        ffn_gelu=True,
    )
    assert torch.isfinite(out2).all() and _cos_sim(out2, ref2) >= 0.995


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16"])
@pytest.mark.parametrize("c", [128, 256, 384])
def test_gpu_pair_swiglu_c128_and_wide_parity(dtype_name: str, c: int) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    dev = torch.device("mps")
    m, h = 128, c * 2
    x = (torch.randn((m, c)) * 0.2).to(device=dev, dtype=dt)
    wg = (torch.randn((h, c)) * 0.1).to(device=dev, dtype=dt)
    wv = (torch.randn((h, c)) * 0.1).to(device=dev, dtype=dt)
    wd = (torch.randn((c, h)) * 0.1).to(device=dev, dtype=dt)
    lg = (1.0 + 0.1 * torch.randn((c,))).to(device=dev, dtype=torch.float32)
    lb = (0.05 * torch.randn((c,))).to(device=dev, dtype=torch.float32)

    out = mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb, residual=x)
    ref = mps_dispatch._pair_swiglu_ref(x, lg, lb, wg, wv, wd, None, x, 1e-5)
    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) >= 0.995
    assert _rel_l2(out, ref) <= 0.03


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["bf16", "f16"])
def test_gpu_pair_swiglu_c128_tail_m67_c96_h150(dtype_name: str) -> None:
    """P2: combined non-multiple tail check for pair_swiglu c128 path (M=67, C=96, H=150)."""
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch

    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    dev = torch.device("mps")
    m, c, h = 67, 96, 150
    x = (torch.randn((m, c)) * 0.2).to(device=dev, dtype=dt)
    wg = (torch.randn((h, c)) * 0.1).to(device=dev, dtype=dt)
    wv = (torch.randn((h, c)) * 0.1).to(device=dev, dtype=dt)
    wd = (torch.randn((c, h)) * 0.1).to(device=dev, dtype=dt)
    lg = (1.0 + 0.1 * torch.randn((c,))).to(device=dev, dtype=torch.float32)
    lb = (0.05 * torch.randn((c,))).to(device=dev, dtype=torch.float32)

    out = mps_dispatch.pair_swiglu(x, wg, wv, wd, ln_gamma=lg, ln_beta=lb, residual=x)
    ref = mps_dispatch._pair_swiglu_ref(x, lg, lb, wg, wv, wd, None, x, 1e-5)
    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) >= 0.995
    assert _rel_l2(out, ref) <= 0.03


@pytest.mark.gpu
def test_gpu_plugins_mps_patch_run_unpatch_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _has_live_mps():
        pytest.skip("MPS device unavailable")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from ariax_formers.plugins import esmc as esmc_plugin

    monkeypatch.setenv("AFM_BACKEND", "metal")
    dev = torch.device("mps")
    dt = torch.bfloat16

    class _SwiGLU(nn.Module):
        def forward(self, x: Any) -> Any:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _Attn(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.n_heads = d_model // 64
            self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3 * d_model, bias=False))
            self.q_ln = nn.LayerNorm(d_model, bias=False)
            self.k_ln = nn.LayerNorm(d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

    class _Blk(nn.Module):
        def __init__(self, d_model: int, ff_h: int) -> None:
            super().__init__()
            self.attn = _Attn(d_model)
            self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * ff_h, bias=False), _SwiGLU(), nn.Linear(ff_h, d_model, bias=False))

    class _Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_Blk(128, 256), _Blk(128, 256)])
            self.norm = nn.LayerNorm(128)

        def forward(self, x: Any, sequence_id: Any = None, output_hidden_states: bool | None = None) -> Any:
            return self.norm(x), x, (), None

    reset_dispatch_stats()
    mod = _Stack().to(device=dev, dtype=dt).eval()
    pr = esmc_plugin.patch_module(mod)
    assert pr.active is True
    try:
        x = (torch.randn((1, 8, 128)) * 0.2).to(device=dev, dtype=dt)
        with torch.no_grad():
            y, _, _, _ = mod(x, output_hidden_states=False)
        assert y.device.type == "mps" and torch.isfinite(y).all()
        snap = get_dispatch_stats()
        mps_hits = sum(v for k, v in snap["dispatches"].items() if k.endswith(":mps"))
        cuda_hits = sum(v for k, v in snap["dispatches"].items() if k.endswith(":cuda"))
        assert mps_hits > 0
        assert cuda_hits == 0
    finally:
        assert esmc_plugin.unpatch_module(mod).active is False
