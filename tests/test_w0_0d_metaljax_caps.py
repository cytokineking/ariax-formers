# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""CPU-only unit tests for 48-bit MetalJAX capability decoding (Waves M1-M11)."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cap_bit_specs_cover_all_48_bits_and_match_constants() -> None:
    from ariax_formers.metal import _accel_metal as am
    from ariax_formers.metal import _metal_dispatch_policy as policy
    from ariax_formers.metal import backend as mb

    assert len(policy.CAP_BIT_SPECS) == 48
    assert [row[0] for row in policy.CAP_BIT_SPECS] == list(range(48))

    seen_keys: set[str] = set()
    for bit, const_name, key, cpp_symbol, wave, status in policy.CAP_BIT_SPECS:
        assert key not in seen_keys, f"duplicate decode key {key!r}"
        seen_keys.add(key)
        assert cpp_symbol
        assert wave in policy._WAVE_ORDER
        assert status
        val = getattr(policy, const_name)
        assert val == (1 << bit), f"{const_name}={hex(val)} != {hex(1 << bit)}"
        if bit >= 23:
            assert getattr(mb, const_name) == val, f"backend.{const_name} mismatch"
            assert getattr(am, const_name) == val, f"_accel_metal.{const_name} mismatch"

    assert policy.CAPS_LEGACY_FBC7_MASK == 0x3FF
    assert policy.CAPS_FBC8_V1_EXPECTED_MASK == 0xDFFFFBFF
    assert policy.CAPS_FBC8_V1_EXPECTED_MASK == (0xFFFFFFFF ^ (1 << 10) ^ (1 << 29))
    assert policy.CAPS_FBC8_V2_EXPECTED_MASK == 0xFFFEDFFFFBFF
    assert policy.CAPS_FBC8_V2_EXPECTED_MASK == (
        ((1 << 48) - 1) ^ (1 << 10) ^ (1 << 29) ^ (1 << 32)
    )


def test_single_bit_decode_and_predicates_0_to_47() -> None:
    from ariax_formers.metal import _metal_dispatch_policy as policy
    from ariax_formers.metal import backend as mb

    predicates = {
        23: policy.caps_has_t25_yt_tape,
        24: policy.caps_has_trimul_v3_static,
        25: policy.caps_has_triattn_mw,
        26: policy.caps_has_msa_s2_fused,
        27: policy.caps_has_monomer_epilogue_m7,
        28: policy.caps_has_nreal_compact_m7,
        29: policy.caps_has_struct_module_m7,
        30: policy.caps_has_template_stack_m7,
        31: policy.caps_has_abi_v2_ext,
        32: policy.caps_has_direct_arena_m7,
        33: policy.caps_has_lowercache_m7,
        34: policy.caps_has_pool_rng_m8,
        35: policy.caps_has_triattn_v2_m8,
        36: policy.caps_has_trimul_post_v3_m8,
        37: policy.caps_has_prep_tape_m8,
        38: policy.caps_has_universal_gov_m9,
        39: policy.caps_has_triattn_strided_dkv_sram_m9,
        40: policy.caps_has_pair_trans_mpp_v2_m9,
        41: policy.caps_has_compact_tpl_budget_m9,
        42: policy.caps_has_triattn_bwd_mpp_m10,
        43: policy.caps_has_kv_coop_exact_mpp_m10,
        44: policy.caps_has_trimul_slc_mpp_m10,
        45: policy.caps_has_postops_v4_mpp_m10,
        46: policy.caps_has_desync_slim_tape_m10,
        47: policy.caps_has_m11_wave,
    }

    for bit, _const_name, key, _cpp_symbol, _wave, _status in policy.CAP_BIT_SPECS:
        mask = 1 << bit
        decoded = mb._decode_caps(mask)
        assert decoded[key] is True, f"bit {bit} ({key}) failed to decode True"
        assert mb.jax_metal_tier_summary(mask)["supports_coarse_trunk_routed"] is (bit in (14, 15))
        for other_bit, _c2, other_key, _s2, _w2, _st2 in policy.CAP_BIT_SPECS:
            if other_bit != bit:
                assert decoded[other_key] is False, f"bit {bit} unexpectedly lit {other_key}"
        if bit in predicates:
            assert predicates[bit](mask) is True
            assert predicates[bit](0) is False


def test_decode_caps_reference_masks() -> None:
    from ariax_formers.metal import _metal_dispatch_policy as policy
    from ariax_formers.metal import backend as mb

    # 1. Generic PyPI metaljax (caps == 0)
    d0 = mb._decode_caps(0)
    assert not any(d0.values())

    # 2. Legacy fbc7 fine-only (caps == 0x3ff)
    d_fbc7 = mb._decode_caps(0x3FF)
    for bit, _c, key, _s, _w, _st in policy.CAP_BIT_SPECS:
        assert d_fbc7[key] is (bit <= 9), f"0x3ff mismatch at bit {bit} ({key})"
    assert d_fbc7["nax_flash"] is True
    assert d_fbc7["r2_nax"] is True
    assert d_fbc7["simdgroup_flash"] is True
    assert d_fbc7["r2_simdgroup_flash"] is True
    assert d_fbc7["drop_res_add_ln"] is False
    assert d_fbc7["lowercache_m7"] is False
    assert d_fbc7["m11_wave"] is False

    # 3. 32-bit v1 fbc8/fbc9 (0xdffffbff)
    d_v1 = mb._decode_caps(0xDFFFFBFF)
    for bit, _c, key, _s, _w, _st in policy.CAP_BIT_SPECS:
        expected = (bit < 32) and (bit not in (10, 29))
        assert d_v1[key] is expected, f"0xdffffbff mismatch at bit {bit} ({key})"
    assert d_v1["reserved_bit10"] is False
    assert d_v1["struct_module_m7"] is False
    assert d_v1["abi_v2_ext"] is True
    assert d_v1["direct_arena_m7"] is False
    assert d_v1["lowercache_m7"] is False
    assert d_v1["m11_wave"] is False

    # 4. 64-bit v2 fbc8/fbc9 (0xfffedffffbff), both 1-arg and 2-arg forms
    d_v2_one = mb._decode_caps(0xFFFEDFFFFBFF)
    d_v2_two = mb._decode_caps(0xDFFFFBFF, 0xFFFEDFFFFBFF)
    assert d_v2_one == d_v2_two
    for bit, _c, key, _s, _w, _st in policy.CAP_BIT_SPECS:
        expected = bit not in (10, 29, 32)
        assert d_v2_two[key] is expected, f"0xfffedffffbff mismatch at bit {bit} ({key})"
    assert d_v2_two["reserved_bit10"] is False
    assert d_v2_two["struct_module_m7"] is False
    assert d_v2_two["direct_arena_m7"] is False
    assert d_v2_two["t25_yt_tape_m6"] is True
    assert d_v2_two["trimul_v3_static_m6"] is True
    assert d_v2_two["triattn_mw_m6"] is True
    assert d_v2_two["msa_s2_fused_m6"] is True
    assert d_v2_two["monomer_epilogue_m7"] is True
    assert d_v2_two["nreal_compact_m7"] is True
    assert d_v2_two["template_stack_m7"] is True
    assert d_v2_two["lowercache_m7"] is True
    assert d_v2_two["pool_rng_m8"] is True
    assert d_v2_two["universal_gov_m9"] is True
    assert d_v2_two["triattn_strided_dkv_sram_m9"] is True
    assert d_v2_two["pair_trans_mpp_v2_m9"] is True
    assert d_v2_two["compact_tpl_budget_m9"] is True
    assert d_v2_two["triattn_bwd_mpp_m10"] is True
    assert d_v2_two["kv_coop_exact_mpp_m10"] is True
    assert d_v2_two["trimul_slc_mpp_m10"] is True
    assert d_v2_two["postops_v4_mpp_m10"] is True
    assert d_v2_two["desync_slim_tape_m10"] is True
    assert d_v2_two["m11_wave"] is True


def test_jax_metal_tier_summary_all_three_tiers() -> None:
    from ariax_formers.metal import backend as mb

    t_pypi = mb.jax_metal_tier_summary(0)
    assert t_pypi["tier"] == "generic_pypi"
    assert t_pypi["abi_scope"] == "none"
    assert t_pypi["has_fbc_abi"] is False
    assert t_pypi["has_abi_v2"] is False
    assert t_pypi["has_m9_to_m11_mpp"] is False
    assert t_pypi["waves_present"] == []
    assert t_pypi["supports_fine_ops"] is False
    assert t_pypi["supports_coarse_trunk_routed"] is False
    assert t_pypi["standard_plugin_routed"] == []
    assert t_pypi["requires_wave1j_coarse_adapters"] == []

    t_fbc7 = mb.jax_metal_tier_summary(0x3FF)
    assert t_fbc7["tier"] == "legacy_fbc7_fine_only"
    assert t_fbc7["abi_scope"] == "v1_only"
    assert t_fbc7["has_fbc_abi"] is True
    assert t_fbc7["has_abi_v2"] is False
    assert t_fbc7["has_m9_to_m11_mpp"] is False
    assert t_fbc7["waves_present"] == ["M1"]
    assert t_fbc7["supports_fine_ops"] is True
    assert t_fbc7["supports_coarse_trunk_routed"] is False
    assert "flash_tri_attn_nax" in t_fbc7["standard_plugin_routed"]
    assert "pair_transition_nax" in t_fbc7["standard_plugin_routed"]
    assert "lowercache_m7" not in t_fbc7["standard_plugin_routed"]
    assert t_fbc7["requires_wave1j_coarse_adapters"] == []

    t_v1 = mb.jax_metal_tier_summary(0xDFFFFBFF)
    assert t_v1["tier"] == "fbc8_fbc9_mpp"
    assert t_v1["abi_scope"] == "v1_only"
    assert t_v1["has_abi_v2"] is True
    assert t_v1["has_m9_to_m11_mpp"] is False
    assert t_v1["waves_present"] == ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    assert t_v1["supports_coarse_trunk_routed"] is True
    assert "lowercache_m7" not in t_v1["standard_plugin_routed"]
    assert "evo_trunk" in t_v1["requires_wave1j_coarse_adapters"]

    t_v2 = mb.jax_metal_tier_summary(0xFFFEDFFFFBFF)
    t_v2_pair = mb.jax_metal_tier_summary(0xDFFFFBFF, 0xFFFEDFFFFBFF)
    assert t_v2 == t_v2_pair
    assert t_v2["tier"] == "fbc8_fbc9_mpp"
    assert t_v2["abi_scope"] == "v2_64bit"
    assert t_v2["caps_v1_hex"] == "0xdffffbff"
    assert t_v2["caps_v2_hex"] == "0xfffedffffbff"
    assert t_v2["has_fbc_abi"] is True
    assert t_v2["has_abi_v2"] is True
    assert t_v2["has_m9_to_m11_mpp"] is True
    assert t_v2["waves_present"] == [
        "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11",
    ]
    assert t_v2["supports_fine_ops"] is True
    assert t_v2["supports_coarse_trunk_routed"] is True
    assert "lowercache_m7" in t_v2["standard_plugin_routed"]
    assert set(t_v2["requires_wave1j_coarse_adapters"]) == {
        "evo_trunk",
        "extra_msa",
        "template_stack",
        "structure_module_flash_ipa",
        "m9_m11_mpp_kernels",
    }
    assert "0x20000000" in t_v2["unavailable_notes"]["struct_module_m7"]
    assert "stub" in t_v2["unavailable_notes"]["struct_module_m7"].lower()
    assert "0x100000000" in t_v2["unavailable_notes"]["direct_arena_m7"]
    assert "unset" in t_v2["unavailable_notes"]["direct_arena_m7"].lower()
    assert "0x400" in t_v2["unavailable_notes"]["reserved_bit10"]


def test_current_dispatch_policy_and_describe_hardware_report_48_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.metal import _metal_dispatch_policy as policy
    from ariax_formers.metal import backend as mb

    dp = policy.current_dispatch_policy(caps=0xDFFFFBFF, caps_v2=0xFFFEDFFFFBFF)
    assert dp["tier"] == "fbc8_fbc9_mpp"
    assert dp["caps"] == "0xdffffbff"
    assert dp["caps_v2"] == "0xfffedffffbff"
    assert dp["has_t25_yt_tape_m6"] is True
    assert dp["has_struct_module_m7"] is False
    assert dp["has_direct_arena_m7"] is False
    assert dp["has_lowercache_m7"] is True
    assert dp["has_universal_gov_m9"] is True
    assert dp["has_m11_wave"] is True

    for key in (
        "AFM_DISABLE", "AFM_METAL_DISABLE", "AFM_METAL_DISABLE_COARSE", "AFM_BACKEND",
        "AFM_PRECISION", "AFM_METAL_TRUNK_T0", "TC2_METAL_TRUNK_T0",
        "AFM_METAL_TRUNK_GRAD", "TC2_METAL_TRUNK_GRAD",
    ):
        monkeypatch.delenv(key, raising=False)
    b = mb.get_metal_af2_backend()
    with (
        mock.patch("ariax_formers.metal._apple._native_apple", return_value=True),
        mock.patch("ariax_formers.metal._apple._plugin_installed", return_value=True),
        mock.patch(
            "ariax_formers.metal.backend._probe_caps_pair",
            return_value=(0xDFFFFBFF, 0xFFFEDFFFFBFF, True, True),
        ),
        mock.patch(
            "ariax_formers.metal._metal_memory_policy.metal_plugin_identity",
            return_value={"loaded": True, "dylib_path": __file__, "caps": "0xdffffbff"},
        ),
        mock.patch.object(b, "is_available", return_value=True),
    ):
        assert b.supports_coarse_trunk is True
        hw = b.describe_hardware()
    assert hw["supports_coarse_trunk"] is True
    assert hw["jax_metal_tier"]["supports_coarse_trunk_routed"] is True
    assert hw["caps_hex"] == "0xdffffbff"
    assert hw["caps_v2_hex"] == "0xfffedffffbff"
    assert hw["jax_metal_tier"]["tier"] == "fbc8_fbc9_mpp"
    assert hw["decoded_caps"]["m11_wave"] is True
    assert hw["decoded_caps"]["struct_module_m7"] is False
    assert hw["decoded_caps"]["direct_arena_m7"] is False
    assert hw["capabilities"]["m11_wave"] is True
    assert "struct_module_m7" in hw["cap_notes"]
    assert "caps_v2 0xfffedffffbff" in hw["details"]


def test_pyproject_metal_extra_syntax_and_comment() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    assert "cytokineking/metaljax" in text
    assert "0.11.9+fbc8" in text

    if sys.version_info >= (3, 11):
        import tomllib

        data = tomllib.loads(text)
        metal_deps = data["project"]["optional-dependencies"]["metal"]
        assert any(dep.startswith("jax>=0.5.0;") for dep in metal_deps)
        assert any(dep.startswith("metaljax>=0.1.0;") for dep in metal_deps)
    else:
        pytest.skip("tomllib requires Python 3.11+")
