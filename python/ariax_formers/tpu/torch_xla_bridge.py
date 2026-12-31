# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Strictly scoped PyTorch-on-TPU (``torch_xla`` / ``TorchTPU``) trunk bridge.

Accelerates ONLY static-shape ``PairformerStack`` (``pairformer``,
``pairformer_noseq``) and ``MSAModule`` (``msa_module``) forward and
differentiable ``F+B`` calls when ``tensor.device.type == "xla"``. Cleanly
fails open on Diffusion, Kabsch SVD, autoregressive MPNN, sparse edge ops,
dynamic/symbolic shapes, training mode, and non-XLA devices to prevent XLA
recompilation traps.

Zero eager imports of ``jax``, ``torch``, ``torch_xla``, ``libtpu``, or ``numpy``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import importlib
import importlib.util
import logging
import sys
from typing import Any

from ariax_formers.tpu import _env

logger = logging.getLogger("ariax_formers.tpu.torch_xla_bridge")

ENV_AFM_TPU_TORCH_XLA = "AFM_TPU_TORCH_XLA"

# Exact mirror of AFM_PF_* constants in ariax_formers.jax.pairformer_ops & csrc ABI.
_MODEL_AF3 = 1
_MODEL_BOLTZ2 = 2
_NORM_LN = 0

_OP_SKIP_TRIATTN = 1 << 0
_OP_SKIP_TRIMUL = 1 << 1
_OP_TRANS_SWIGLU = 1 << 2
_OP_SINGLE_APB = 1 << 3
_OP_TRIMUL_IN_SWAP_AB = 1 << 6
_OP_TRIATTN_END_BIAS_NO_TRANSPOSE = 1 << 7
_OP_OPM_BIAS_AFTER_MEAN = 1 << 8
_OP_SINGLE_Q_BIAS = 1 << 9
_OP_SINGLE_GO_BIAS = 1 << 10
_OP_TRIMUL_HAS_BIAS = 1 << 11
_OP_TRIATTN_HAS_BIAS = 1 << 12
_OP_OPM_HAS_LR_BIAS = 1 << 13
_OP_OPM_HAS_OUT_BIAS = 1 << 14
_OP_MSA_SKIP_LAST_M_UPDATE = 1 << 15
_OP_MSA_OPM_AFTER_PWA = 1 << 20

_SUPPORTED_FAMILIES: frozenset[str] = frozenset(
    {"pairformer", "pairformer_noseq", "msa_module"}
)
_ALLOWED_NORM_KINDS: frozenset[str] = frozenset({"ln", "layernorm", "layer_norm"})

_TRIMUL_MAP: dict[str, str] = {
    "ln_in.w": "ln_in_scale",
    "ln_in.b": "ln_in_offset",
    "ln_out.w": "ln_out_scale",
    "ln_out.b": "ln_out_offset",
    "pa.w": "left_p_w",
    "ga.w": "left_g_w",
    "pb.w": "right_p_w",
    "gb.w": "right_g_w",
    "pa.b": "left_p_b",
    "ga.b": "left_g_b",
    "pb.b": "right_p_b",
    "gb.b": "right_g_b",
    "o.w": "out_p_w",
    "go.w": "out_g_w",
    "o.b": "out_p_b",
    "go.b": "out_g_b",
}
_TRIATTN_MAP: dict[str, str] = {
    "ln.w": "ln_scale",
    "ln.b": "ln_offset",
    "q.w": "q_w",
    "k.w": "k_w",
    "v.w": "v_w",
    "g.w": "g_w",
    "b.w": "b_w",
    "o.w": "o_w",
    "g.b": "g_b",
    "o.b": "o_b",
}
_TRANS_MAP: dict[str, str] = {
    "ln.w": "ln_scale",
    "ln.b": "ln_offset",
    "a.w": "w_a",
    "b.w": "w_b",
    "o.w": "w_out",
    "w1.w": "w_1",
    "w1.b": "b_1",
    "w2.w": "w_2",
    "w2.b": "b_2",
}
_SINGLE_APB_MAP: dict[str, str] = {
    "ln_s.w": "ln_s_scale",
    "ln_s.b": "ln_s_offset",
    "ln_z.w": "ln_z_scale",
    "ln_z.b": "ln_z_offset",
    "z.w": "z_proj_w",
    "q.w": "q_w",
    "q.b": "q_b",
    "k.w": "k_w",
    "v.w": "v_w",
    "g.w": "g_w",
    "g.b": "g_b",
    "o.w": "o_w",
    "o.b": "o_b",
}
_MSA_OPM_MAP: dict[str, str] = {
    "ln.w": "ln_scale",
    "ln.b": "ln_offset",
    "a.w": "left_w",
    "b.w": "right_w",
    "a.b": "left_b",
    "b.b": "right_b",
    "o.w": "out_w",
    "o.b": "out_b",
}
_MSA_PWA_MAP: dict[str, str] = {
    "ln_m.w": "ln_m_scale",
    "ln_m.b": "ln_m_offset",
    "ln_z.w": "ln_z_scale",
    "ln_z.b": "ln_z_offset",
    "b.w": "z_proj_w",
    "v.w": "v_w",
    "g.w": "g_w",
    "g.b": "g_b",
    "o.w": "o_w",
    "o.b": "o_b",
}

_SUBLAYER_TRANSLATIONS: tuple[tuple[tuple[str, ...], str, dict[str, str]], ...] = (
    (("tm_out",), "tm_out", _TRIMUL_MAP),
    (("tm_in",), "tm_in", _TRIMUL_MAP),
    (("ta_start",), "ta_start", _TRIATTN_MAP),
    (("ta_end",), "ta_end", _TRIATTN_MAP),
    (("tz", "pt", "pair_trans"), "pair_trans", _TRANS_MAP),
    (("apb", "single_apb"), "single_apb", _SINGLE_APB_MAP),
    (("ts", "st", "ct", "single_trans"), "single_trans", _TRANS_MAP),
    (("opm", "msa_opm"), "msa_opm", _MSA_OPM_MAP),
    (("pwa", "msa_pwa"), "msa_pwa", _MSA_PWA_MAP),
    (("tm", "mt", "msa_trans"), "msa_trans", _TRANS_MAP),
)

_RUNTIME_OVERRIDE: dict[str, Any] | None = None


def _set_torch_xla_runtime_override(runtime: dict[str, Any] | None) -> None:
    """Test seam to inject or clear a mocked ``torch_xla`` / ``jax_op`` runtime."""
    global _RUNTIME_OVERRIDE
    _RUNTIME_OVERRIDE = runtime


def _env_allows_torch_xla(env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    if _env.is_disabled(env=env):
        return False, "disabled_by_env"
    if not _env.tpu_env_enabled(ENV_AFM_TPU_TORCH_XLA, default="1", env=env):
        return False, "torch_xla_disabled_by_env"
    selected = _env.get_afm_backend(env=env)
    if selected and selected not in ("auto", "tpu"):
        return False, f"backend_selected_{selected}"
    return True, "ok"


def _module_spec_exists(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _probe_torch_xla_runtime() -> dict[str, Any] | None:
    """Lazily detect ``torch.tpu.pallas.jax_op`` or ``torch_xla`` + DLPack TPU bridge."""
    if _RUNTIME_OVERRIDE is not None:
        return _RUNTIME_OVERRIDE

    if not _module_spec_exists("jax"):
        return None

    # Preferred: native TorchTPU jax_op bridge (zero-copy HLO/Pallas lowering).
    torch_mod = sys.modules.get("torch")
    if torch_mod is None and _module_spec_exists("torch"):
        try:
            torch_mod = importlib.import_module("torch")
        except Exception:
            torch_mod = None
    if torch_mod is not None:
        tpu_ns = getattr(torch_mod, "tpu", None)
        pallas_ns = getattr(tpu_ns, "pallas", None) if tpu_ns is not None else None
        jax_op_fn = getattr(pallas_ns, "jax_op", None) if pallas_ns is not None else None
        if callable(jax_op_fn):
            return {"mode": "jax_op", "jax_op_fn": jax_op_fn}

    # Secondary: torch_xla + verified TPU interop path (never ordinary torch.utils.dlpack).
    if not _module_spec_exists("torch_xla"):
        return None
    try:
        txla = importlib.import_module("torch_xla")
        jax = importlib.import_module("jax")
        if str(jax.default_backend()).strip().lower() != "tpu":
            return None
        from ariax_formers.tpu import _tpu  # noqa: PLC0415

        has_gti: bool | None = None
        try:
            pltpu = importlib.import_module("jax.experimental.pallas.tpu")
            has_gti = hasattr(pltpu, "get_tpu_info")
        except Exception:
            has_gti = False
        jax_ok, jax_reason = _tpu.tpu_jax_version_supported(
            jax_version=getattr(jax, "__version__", None),
            has_get_tpu_info=has_gti,
        )
        if not jax_ok:
            logger.debug("torch_xla runtime disabled (%s): failing open to stock XLA", jax_reason)
            return None
        jax_dlpack = importlib.import_module("jax.dlpack")
        ck_mod = None
        if _module_spec_exists("torch_xla.experimental.custom_kernel"):
            ck_mod = importlib.import_module("torch_xla.experimental.custom_kernel")
        guard_fn = getattr(ck_mod, "jax_import_guard", None) if ck_mod is not None else None
        txla_dlpack = None
        if _module_spec_exists("torch_xla.utils.dlpack"):
            cand_dlpack = importlib.import_module("torch_xla.utils.dlpack")
            if callable(getattr(cand_dlpack, "to_dlpack", None)) and callable(
                getattr(cand_dlpack, "from_dlpack", None)
            ):
                txla_dlpack = cand_dlpack
        jax_interop_fn = None
        if _module_spec_exists("torch_xla.experimental.jax_interop"):
            ji_mod = importlib.import_module("torch_xla.experimental.jax_interop")
            cand_ji = getattr(ji_mod, "call_jax", None)
            if callable(cand_ji):
                jax_interop_fn = cand_ji
        if txla_dlpack is None and jax_interop_fn is None:
            return None
        return {
            "mode": "dlpack" if txla_dlpack is not None else "call_jax",
            "torch_xla": txla,
            "torch_xla_dlpack": txla_dlpack,
            "jax_dlpack": jax_dlpack,
            "jax_import_guard": guard_fn,
            "call_jax": jax_interop_fn,
        }
    except Exception as exc:
        logger.debug("torch_xla runtime probe failed open: %s", exc)
        return None


def is_torch_xla_tpu_available(*, env: Mapping[str, str] | None = None) -> bool:
    """Return True iff env permits TPU and a ``torch_xla``/``jax_op`` bridge is usable."""
    ok, _ = _env_allows_torch_xla(env=env)
    if not ok:
        return False
    return _probe_torch_xla_runtime() is not None


def _unwrap_desc(desc: Any) -> dict[str, Any]:
    """Normalize ``ArchitectureDescriptor``, ``ConvertedModuleDescriptor``, or mapping."""
    raw = getattr(desc, "arch", desc)
    if isinstance(raw, Mapping):
        return dict(raw)
    out: dict[str, Any] = {}
    for attr in (
        "family",
        "dialect",
        "model_kind",
        "n_blocks",
        "C_z",
        "C_mid",
        "H_tri",
        "D_tri",
        "C_s",
        "H_s",
        "D_s",
        "C_m",
        "H_m",
        "D_m",
        "C_opm",
        "trans_factor",
        "pair_trans_hidden",
        "single_trans_hidden",
        "msa_trans_hidden",
        "norm_kind",
        "norm_has_offset",
        "eps",
        "opm_eps",
        "use_bias",
        "tri_in_swap_ab",
        "end_bias_no_transpose",
        "trans_kind",
        "opm_after_pwa",
        "has_q_bias",
        "opm_bias_after_mean",
        "skip_last_m_update",
        "attn_mask_bias",
        "op_flags",
        "use_swiglu",
        "skip_triattn",
        "skip_trimul",
        "single_track",
    ):
        if hasattr(raw, attr):
            out[attr] = getattr(raw, attr)
    return out


def _is_static_pos_int(val: Any) -> bool:
    return type(val) is int and val > 0


def _shape_is_static(tensor: Any) -> tuple[bool, tuple[int, ...]]:
    shape = getattr(tensor, "shape", None)
    if shape is None:
        return False, ()
    dims: list[int] = []
    for d in shape:
        if not _is_static_pos_int(d):
            return False, ()
        dims.append(d)
    return True, tuple(dims)


def _dtype_token(tensor: Any) -> str:
    dt = getattr(tensor, "dtype", None)
    if dt is None:
        return ""
    s = str(dt).lower()
    if "bfloat16" in s or s == "bf16":
        return "bfloat16"
    if "float32" in s or s == "fp32":
        return "float32"
    return s


def _device_type(tensor: Any) -> str:
    dev = getattr(tensor, "device", None)
    if dev is None:
        return ""
    dt = getattr(dev, "type", None)
    if dt is not None:
        return str(dt).strip().lower()
    return str(dev).split(":", 1)[0].strip().lower()


def _resolve_flags_from_desc(d: Mapping[str, Any], *, single_track: bool | None = None) -> int:
    raw_flags = int(d.get("op_flags", 0) or 0)
    family = str(d.get("family", "") or "").strip().lower()

    if "use_swiglu" in d:
        if bool(d["use_swiglu"]):
            raw_flags |= _OP_TRANS_SWIGLU
        else:
            raw_flags &= ~_OP_TRANS_SWIGLU
    elif str(d.get("trans_kind", "")).strip().lower() == "swiglu":
        raw_flags |= _OP_TRANS_SWIGLU
    elif str(d.get("trans_kind", "")).strip().lower() == "relu":
        raw_flags &= ~_OP_TRANS_SWIGLU

    if "skip_triattn" in d:
        if bool(d["skip_triattn"]):
            raw_flags |= _OP_SKIP_TRIATTN
        else:
            raw_flags &= ~_OP_SKIP_TRIATTN

    if "skip_trimul" in d:
        if bool(d["skip_trimul"]):
            raw_flags |= _OP_SKIP_TRIMUL
        else:
            raw_flags &= ~_OP_SKIP_TRIMUL

    eff_single = (
        bool(single_track)
        if single_track is not None
        else (
            bool(d["single_track"])
            if "single_track" in d
            else (family == "pairformer" and int(d.get("C_s", 0) or 0) > 0)
        )
    )
    if family == "msa_module" or not eff_single:
        raw_flags &= ~_OP_SINGLE_APB
    else:
        raw_flags |= _OP_SINGLE_APB

    if bool(d.get("use_bias", False)):
        if not (raw_flags & _OP_SKIP_TRIMUL):
            raw_flags |= _OP_TRIMUL_HAS_BIAS
        if not (raw_flags & _OP_SKIP_TRIATTN):
            raw_flags |= _OP_TRIATTN_HAS_BIAS
        if raw_flags & _OP_SINGLE_APB:
            raw_flags |= _OP_SINGLE_GO_BIAS
    if bool(d.get("tri_in_swap_ab", False)):
        raw_flags |= _OP_TRIMUL_IN_SWAP_AB
    if bool(d.get("end_bias_no_transpose", False)):
        raw_flags |= _OP_TRIATTN_END_BIAS_NO_TRANSPOSE
    if bool(d.get("opm_after_pwa", False)):
        raw_flags |= _OP_MSA_OPM_AFTER_PWA
    if bool(d.get("opm_bias_after_mean", False)):
        raw_flags |= _OP_OPM_BIAS_AFTER_MEAN
    if bool(d.get("has_q_bias", False)):
        raw_flags |= _OP_SINGLE_Q_BIAS
    if bool(d.get("skip_last_m_update", False)):
        raw_flags |= _OP_MSA_SKIP_LAST_M_UPDATE
    return raw_flags


def can_dispatch_torch_xla_trunk(
    desc: Any,
    z: Any,
    *,
    s: Any | None = None,
    m: Any | None = None,
    is_training: bool = False,
    require_grad: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Return ``(eligible, reason)`` for routing a PyTorch XLA module to Pallas TPU."""
    _ = require_grad
    env_ok, env_reason = _env_allows_torch_xla(env=env)
    if not env_ok:
        return False, env_reason
    if is_training:
        return False, "training_mode_fail_open"

    d = _unwrap_desc(desc)
    family = str(d.get("family", "") or "").strip().lower()
    if family not in _SUPPORTED_FAMILIES:
        return False, f"unsupported_family:{family or 'unknown'}"

    dev_type = _device_type(z)
    if dev_type != "xla":
        return False, f"device_not_xla:{dev_type or 'unknown'}"

    z_static, z_shape = _shape_is_static(z)
    if not z_static or len(z_shape) != 3 or z_shape[0] != z_shape[1]:
        return False, "non_static_or_non_square_z"
    l_dim, _, c_z_in = z_shape

    if _dtype_token(z) not in ("bfloat16", "float32"):
        return False, f"unsupported_z_dtype:{_dtype_token(z)}"

    n_blocks = int(d.get("n_blocks", 0) or 0)
    c_z = int(d.get("C_z", c_z_in) or 0)
    c_mid = int(d.get("C_mid", c_z) or c_z)
    if n_blocks <= 0 or c_z <= 0 or c_z != c_z_in or c_mid != c_z:
        return False, "unsupported_channel_geometry"

    norm_kind = str(d.get("norm_kind", "LN") or "LN").strip().lower()
    if norm_kind not in _ALLOWED_NORM_KINDS:
        return False, f"unsupported_norm_kind:{norm_kind}"

    trans_kind = str(d.get("trans_kind", "swiglu") or "swiglu").strip().lower()
    if trans_kind == "double_gated":
        return False, "double_gated_transition_unsupported"

    op_flags = _resolve_flags_from_desc(
        d,
        single_track=(s is not None) if family == "pairformer" else False,
    )
    skip_ta = bool(op_flags & _OP_SKIP_TRIATTN)
    if not skip_ta:
        h_tri = int(d.get("H_tri", 0) or 0)
        d_tri = int(d.get("D_tri", 0) or 0)
        if h_tri <= 0 or d_tri <= 0 or h_tri * d_tri != c_z:
            return False, "invalid_triattn_head_dims"

    if family == "msa_module":
        if m is None:
            return False, "missing_msa_tensor"
        if _device_type(m) != "xla":
            return False, f"m_device_not_xla:{_device_type(m)}"
        m_static, m_shape = _shape_is_static(m)
        if not m_static or len(m_shape) != 3 or m_shape[1] != l_dim:
            return False, "non_static_or_mismatched_m"
        if _dtype_token(m) not in ("bfloat16", "float32"):
            return False, f"unsupported_m_dtype:{_dtype_token(m)}"
        c_m = int(d.get("C_m", m_shape[2]) or 0)
        h_m = int(d.get("H_m", 0) or 0)
        d_m = int(d.get("D_m", 0) or 0)
        c_opm = int(d.get("C_opm", 0) or 0)
        if c_m != m_shape[2] or h_m <= 0 or d_m <= 0 or c_opm <= 0:
            return False, "invalid_msa_dims"
    elif s is not None:
        if _device_type(s) != "xla":
            return False, f"s_device_not_xla:{_device_type(s)}"
        s_static, s_shape = _shape_is_static(s)
        if not s_static or len(s_shape) != 2 or s_shape[0] != l_dim:
            return False, "non_static_or_mismatched_s"
        if _dtype_token(s) not in ("bfloat16", "float32"):
            return False, f"unsupported_s_dtype:{_dtype_token(s)}"
        c_s = int(d.get("C_s", s_shape[1]) or 0)
        if c_s != s_shape[1]:
            return False, "invalid_single_dim"

    if not is_torch_xla_tpu_available(env=env):
        return False, "torch_xla_unavailable"
    return True, "ok"


def build_af3_tpu_cfg_from_descriptor(
    desc: Any,
    *,
    seq_len: int | None = None,
    n_msa: int | None = None,
    single_track: bool | None = None,
    weights_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate ``ArchitectureDescriptor`` / mapping flags into an ``_af3_pallas`` cfg dict."""
    d = _unwrap_desc(desc)
    family = str(d.get("family", "") or "").strip().lower()
    op_flags = _resolve_flags_from_desc(d, single_track=single_track)
    if weights_dict is not None:
        if any(k.endswith(("opm.a.b", "opm.b.b", "msa_opm.left_b", "msa_opm.right_b")) for k in weights_dict):
            op_flags |= _OP_OPM_HAS_LR_BIAS
        if any(k.endswith(("opm.o.b", "msa_opm.out_b")) for k in weights_dict):
            op_flags |= _OP_OPM_HAS_OUT_BIAS
        if any(k.endswith(("apb.q.b", "single_apb.q_b")) for k in weights_dict) and (op_flags & _OP_SINGLE_APB):
            op_flags |= _OP_SINGLE_Q_BIAS
        if any(k.endswith(("apb.g.b", "apb.o.b", "single_apb.g_b", "single_apb.o_b")) for k in weights_dict) and (op_flags & _OP_SINGLE_APB):
            op_flags |= _OP_SINGLE_GO_BIAS
    c_z = int(d.get("C_z", 0) or 0)
    opm_after_pwa = bool(op_flags & _OP_MSA_OPM_AFTER_PWA)
    model_kind = _MODEL_BOLTZ2 if (family == "msa_module" and opm_after_pwa) else _MODEL_AF3
    cfg: dict[str, Any] = {
        "model_kind": int(d.get("model_kind", model_kind) or model_kind),
        "op_flags": int(op_flags),
        "norm_kind": _NORM_LN,
        "norm_has_offset": bool(d.get("norm_has_offset", True)),
        "ln_eps_f32": float(d.get("eps", 1e-5)),
        "opm_eps": float(d.get("opm_eps", 1e-3)),
        "attn_mask_bias": float(d.get("attn_mask_bias", -1e9)),
        "num_blocks": int(d.get("n_blocks", 0) or 0),
        "C_z": c_z,
        "C_z_mid": int(d.get("C_mid", c_z) or c_z),
        "H_tri": int(d.get("H_tri", 0) or 0),
        "D_tri": int(d.get("D_tri", 0) or 0),
        "C_s": int(d.get("C_s", 0) or 0),
        "H_s": int(d.get("H_s", 0) or 0),
        "D_s": int(d.get("D_s", 0) or 0),
        "C_m": int(d.get("C_m", 0) or 0),
        "H_m": int(d.get("H_m", 0) or 0),
        "D_m": int(d.get("D_m", 0) or 0),
        "C_opm": int(d.get("C_opm", 0) or 0),
        "trans_factor": int(d.get("trans_factor", 4) or 4),
    }
    if seq_len is not None:
        cfg["L"] = int(seq_len)
    if n_msa is not None:
        cfg["N_msa"] = int(n_msa)
    return cfg


def translate_torch_weights_to_af3_blocks(
    weights_dict: Mapping[str, Any],
    desc: Any,
    *,
    array_converter: Callable[[Any], Any] | None = None,
    zeros_fn: Callable[[tuple[int, ...], str], Any] | None = None,
    single_track: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Translate ``convert.py`` flat ``b{i}.<sublayer>.<field>`` dict into AF3 scan blocks."""
    cfg = build_af3_tpu_cfg_from_descriptor(
        desc, single_track=single_track, weights_dict=weights_dict
    )
    n_blocks = int(cfg["num_blocks"])
    op_flags = int(cfg["op_flags"])
    c_z = int(cfg["C_z"])
    c_mid = int(cfg["C_z_mid"])
    c_s = int(cfg["C_s"])
    c_opm = int(cfg["C_opm"])
    h_tri, d_tri = int(cfg["H_tri"]), int(cfg["D_tri"])
    h_s, d_s = int(cfg["H_s"]), int(cfg["D_s"])
    has_single = bool(op_flags & _OP_SINGLE_APB)
    skip_tm = bool(op_flags & _OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & _OP_SKIP_TRIATTN)

    conv = array_converter if array_converter is not None else (lambda x: x)
    blocks: list[dict[str, Any]] = []
    for blk_idx in range(n_blocks):
        prefix = f"b{blk_idx}."
        blk: dict[str, dict[str, Any]] = {}
        for src_subs, dst_sub, key_map in _SUBLAYER_TRANSLATIONS:
            if dst_sub in ("single_apb", "single_trans") and not has_single:
                continue
            if dst_sub in ("tm_out", "tm_in") and skip_tm:
                continue
            if dst_sub in ("ta_start", "ta_end") and skip_ta:
                continue
            valid_dst = set(key_map.values())
            sub_out: dict[str, Any] = {}
            for src_sub in src_subs:
                sub_prefix = f"{prefix}{src_sub}."
                for k, t in weights_dict.items():
                    if not k.startswith(sub_prefix):
                        continue
                    tail = k[len(sub_prefix) :]
                    if dst_sub in ("tm_out", "tm_in") and tail in ("fused_p_w", "fused_g_w"):
                        arr = conv(t)
                        if tail == "fused_p_w":
                            sub_out.setdefault("left_p_w", arr[:c_mid])
                            sub_out.setdefault("right_p_w", arr[c_mid : 2 * c_mid])
                        else:
                            sub_out.setdefault("left_g_w", arr[:c_mid])
                            sub_out.setdefault("right_g_w", arr[c_mid : 2 * c_mid])
                        continue
                    dst_field = key_map.get(tail)
                    if dst_field is None and tail in valid_dst:
                        dst_field = tail
                    if dst_field is not None and dst_field not in sub_out:
                        sub_out[dst_field] = conv(t)
            if sub_out:
                blk[dst_sub] = sub_out

        def _ensure_zero(sub_name: str, field_name: str, size: int) -> None:
            if zeros_fn is None or size <= 0:
                return
            sub_map = blk.get(sub_name)
            if sub_map is not None and field_name not in sub_map:
                sub_map[field_name] = zeros_fn((size,), "float32")

        if (op_flags & _OP_TRIMUL_HAS_BIAS) and not skip_tm:
            for sub in ("tm_out", "tm_in"):
                for bf in ("left_p_b", "left_g_b", "right_p_b", "right_g_b"):
                    _ensure_zero(sub, bf, c_mid)
                for bf in ("out_p_b", "out_g_b"):
                    _ensure_zero(sub, bf, c_z)
        if (op_flags & _OP_TRIATTN_HAS_BIAS) and not skip_ta:
            for sub in ("ta_start", "ta_end"):
                _ensure_zero(sub, "g_b", h_tri * d_tri)
                _ensure_zero(sub, "o_b", c_z)
        if has_single and (op_flags & _OP_SINGLE_Q_BIAS):
            _ensure_zero("single_apb", "q_b", h_s * d_s)
        if has_single and (op_flags & _OP_SINGLE_GO_BIAS):
            _ensure_zero("single_apb", "g_b", h_s * d_s)
            _ensure_zero("single_apb", "o_b", c_s)
        if op_flags & _OP_OPM_HAS_LR_BIAS:
            _ensure_zero("msa_opm", "left_b", c_opm)
            _ensure_zero("msa_opm", "right_b", c_opm)
        if op_flags & _OP_OPM_HAS_OUT_BIAS:
            _ensure_zero("msa_opm", "out_b", c_z)
        blocks.append(blk)
    _pad_heterogeneous_msa_tail_blocks(blocks, zeros_fn=zeros_fn)
    return blocks, cfg


def _pad_heterogeneous_msa_tail_blocks(
    blocks: list[dict[str, dict[str, Any]]],
    *,
    zeros_fn: Callable[[tuple[int, ...], str], Any] | None = None,
) -> None:
    """Fill omitted ``msa_pwa`` / ``msa_trans`` tail dicts so ``lax.scan`` stacks cleanly."""
    if zeros_fn is None or len(blocks) < 2:
        return
    for sub_name in ("msa_pwa", "msa_trans"):
        template = next((b[sub_name] for b in blocks if b.get(sub_name)), None)
        if not template:
            continue
        for blk in blocks:
            if not blk.get(sub_name):
                blk[sub_name] = {
                    field_name: zeros_fn(
                        tuple(int(d) for d in val.shape),
                        str(getattr(val, "dtype", "float32")),
                    )
                    for field_name, val in template.items()
                }


def _dlpack_to_torch(
    jax_dlpack: Any,
    torch_mod: Any,
    arr: Any,
    *,
    txla_dlpack: Any | None = None,
) -> Any:
    """Convert a JAX array to a PyTorch/XLA tensor via DLPack (supports JAX 0.4–0.11+)."""
    from_fn = txla_dlpack.from_dlpack if txla_dlpack is not None else torch_mod.utils.dlpack.from_dlpack
    if hasattr(arr, "__dlpack__") and txla_dlpack is None:
        return from_fn(arr)
    return from_fn(jax_dlpack.to_dlpack(arr))


def _torch_to_jax_dlpack(
    jax_dlpack: Any,
    torch_mod: Any,
    tensor: Any,
    *,
    txla_dlpack: Any | None = None,
) -> Any:
    """Convert a PyTorch/XLA tensor to a JAX array via DLPack (supports JAX 0.4–0.11+)."""
    if txla_dlpack is not None:
        return jax_dlpack.from_dlpack(txla_dlpack.to_dlpack(tensor))
    try:
        return jax_dlpack.from_dlpack(tensor)
    except TypeError:
        return jax_dlpack.from_dlpack(torch_mod.utils.dlpack.to_dlpack(tensor))


def _pack_flat_blocks(
    blocks: list[dict[str, dict[str, Any]]],
) -> tuple[list[tuple[int, str, str]], list[Any]]:
    spec: list[tuple[int, str, str]] = []
    flat: list[Any] = []
    for idx, blk in enumerate(blocks):
        for sub_name, sub_map in blk.items():
            for field_name, val in sub_map.items():
                spec.append((idx, sub_name, field_name))
                flat.append(val)
    return spec, flat


def _unpack_flat_blocks(
    n_blocks: int,
    spec: list[tuple[int, str, str]],
    flat_vals: tuple[Any, ...] | list[Any],
    *,
    op_flags: int,
    c_z: int,
    c_mid: int,
    c_s: int,
    c_opm: int,
    h_tri: int,
    d_tri: int,
    h_s: int,
    d_s: int,
    zeros_fn: Callable[[tuple[int, ...], str], Any] | None = None,
) -> list[dict[str, dict[str, Any]]]:
    blocks: list[dict[str, dict[str, Any]]] = [{} for _ in range(n_blocks)]
    for (idx, sub_name, field_name), val in zip(spec, flat_vals):
        blocks[idx].setdefault(sub_name, {})[field_name] = val

    if zeros_fn is not None:
        has_single = bool(op_flags & _OP_SINGLE_APB)
        skip_tm = bool(op_flags & _OP_SKIP_TRIMUL)
        skip_ta = bool(op_flags & _OP_SKIP_TRIATTN)
        for blk in blocks:
            def _z(sub_n: str, fld_n: str, sz: int) -> None:
                if sz > 0 and sub_n in blk and fld_n not in blk[sub_n]:
                    blk[sub_n][fld_n] = zeros_fn((sz,), "float32")

            if (op_flags & _OP_TRIMUL_HAS_BIAS) and not skip_tm:
                for sub in ("tm_out", "tm_in"):
                    for bf in ("left_p_b", "left_g_b", "right_p_b", "right_g_b"):
                        _z(sub, bf, c_mid)
                    for bf in ("out_p_b", "out_g_b"):
                        _z(sub, bf, c_z)
            if (op_flags & _OP_TRIATTN_HAS_BIAS) and not skip_ta:
                for sub in ("ta_start", "ta_end"):
                    _z(sub, "g_b", h_tri * d_tri)
                    _z(sub, "o_b", c_z)
            if has_single and (op_flags & _OP_SINGLE_Q_BIAS):
                _z("single_apb", "q_b", h_s * d_s)
            if has_single and (op_flags & _OP_SINGLE_GO_BIAS):
                _z("single_apb", "g_b", h_s * d_s)
                _z("single_apb", "o_b", c_s)
            if op_flags & _OP_OPM_HAS_LR_BIAS:
                _z("msa_opm", "left_b", c_opm)
                _z("msa_opm", "right_b", c_opm)
            if op_flags & _OP_OPM_HAS_OUT_BIAS:
                _z("msa_opm", "out_b", c_z)
    _pad_heterogeneous_msa_tail_blocks(blocks, zeros_fn=zeros_fn)
    return blocks


def _invoke_via_runtime(
    runtime: Mapping[str, Any],
    jax_fn: Callable[..., Any],
    tensor_args: tuple[Any, ...],
    *,
    require_grad: bool = False,
) -> Any:
    mode = runtime.get("mode")
    if mode == "jax_op":
        jax_op_fn = runtime["jax_op_fn"]
        return jax_op_fn(jax_fn, *tensor_args)
    if mode == "call_jax":
        if require_grad:
            return None
        call_jax = runtime.get("call_jax")
        if not callable(call_jax):
            return None
        return call_jax(jax_fn, tensor_args)
    if mode == "dlpack":
        if require_grad:
            return None
        jax = importlib.import_module("jax")
        torch = importlib.import_module("torch")
        jax_dlpack = runtime["jax_dlpack"]
        txla_dlpack = runtime.get("torch_xla_dlpack")
        guard_fn = runtime.get("jax_import_guard")
        if callable(guard_fn):
            guard_fn()
        jax_args = tuple(
            _torch_to_jax_dlpack(jax_dlpack, torch, a, txla_dlpack=txla_dlpack)
            for a in tensor_args
        )
        jax_out = jax.jit(jax_fn)(*jax_args)
        if not isinstance(jax_out, tuple):
            return _dlpack_to_torch(jax_dlpack, torch, jax_out, txla_dlpack=txla_dlpack)
        return tuple(
            _dlpack_to_torch(jax_dlpack, torch, o, txla_dlpack=txla_dlpack)
            if o is not None
            else None
            for o in jax_out
        )
    return None


def _pack_non_none_args(
    named_args: tuple[tuple[str, Any], ...],
) -> tuple[dict[str, int], list[Any]]:
    idx_map: dict[str, int] = {}
    vals: list[Any] = []
    for name, val in named_args:
        if val is not None:
            idx_map[name] = len(vals)
            vals.append(val)
    return idx_map, vals


def run_torch_xla_pairformer(
    desc: Any,
    s: Any | None,
    z: Any,
    weights_dict: Mapping[str, Any],
    *,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    is_inference: bool = False,
    is_training: bool = False,
    require_grad: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[Any | None, Any] | None:
    """Execute static-shape ``PairformerStack`` on Cloud TPU via ``jax_op`` / ``torch_xla``."""
    ok, reason = can_dispatch_torch_xla_trunk(
        desc, z, s=s, is_training=is_training, require_grad=require_grad, env=env
    )
    if not ok:
        logger.debug("torch_xla pairformer declined: %s", reason)
        return None
    runtime = _probe_torch_xla_runtime()
    if runtime is None:
        return None
    try:
        from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

        has_single = s is not None
        raw_blocks, cfg = translate_torch_weights_to_af3_blocks(
            weights_dict, desc, single_track=has_single
        )
        cfg["L"] = int(z.shape[0])
        w_spec, w_flat = _pack_flat_blocks(raw_blocks)
        idx_map, act_args = _pack_non_none_args(
            (("s", s), ("z", z), ("seq_mask", seq_mask), ("pair_mask", pair_mask))
        )
        n_act = len(act_args)

        def _jax_pairformer(*all_args: Any) -> tuple[Any, ...] | Any:
            jnp = importlib.import_module("jax.numpy")
            s_arg = all_args[idx_map["s"]] if "s" in idx_map else None
            z_arg = all_args[idx_map["z"]]
            sm_arg = all_args[idx_map["seq_mask"]] if "seq_mask" in idx_map else None
            pm_arg = all_args[idx_map["pair_mask"]] if "pair_mask" in idx_map else None
            blocks_j = _unpack_flat_blocks(
                int(cfg["num_blocks"]),
                w_spec,
                all_args[n_act:],
                op_flags=int(cfg["op_flags"]),
                c_z=int(cfg["C_z"]),
                c_mid=int(cfg["C_z_mid"]),
                c_s=int(cfg["C_s"]),
                c_opm=int(cfg["C_opm"]),
                h_tri=int(cfg["H_tri"]),
                d_tri=int(cfg["D_tri"]),
                h_s=int(cfg["H_s"]),
                d_s=int(cfg["D_s"]),
                zeros_fn=lambda sh, dt: jnp.zeros(sh, dtype=jnp.float32),
            )
            stacked = _af3_pallas.stack_af3_block_weights(blocks_j)
            s_out, z_out = _af3_pallas.af3_pairformer_scan_tpu(
                s_arg,
                z_arg,
                stacked,
                cfg,
                seq_mask=sm_arg,
                pair_mask=pm_arg,
                is_inference=is_inference,
            )
            return (s_out, z_out) if has_single else z_out

        out = _invoke_via_runtime(
            runtime,
            _jax_pairformer,
            tuple(act_args + w_flat),
            require_grad=require_grad,
        )
        if out is None:
            return None
        if has_single:
            return out[0], out[1]
        return None, out
    except Exception as exc:
        logger.debug("torch_xla pairformer failed open: %s", exc)
        return None


def run_torch_xla_msa_module(
    desc: Any,
    m: Any,
    z: Any,
    weights_dict: Mapping[str, Any],
    *,
    msa_mask: Any | None = None,
    seq_mask: Any | None = None,
    pair_mask: Any | None = None,
    seq_weights: Any | None = None,
    is_inference: bool = False,
    is_training: bool = False,
    require_grad: bool = False,
    msa_fwd_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Any, Any] | None:
    """Execute static-shape ``MSAModule`` on Cloud TPU via ``jax_op`` / ``torch_xla``."""
    ok, reason = can_dispatch_torch_xla_trunk(
        desc, z, m=m, is_training=is_training, require_grad=require_grad, env=env
    )
    if not ok:
        logger.debug("torch_xla msa_module declined: %s", reason)
        return None
    runtime = _probe_torch_xla_runtime()
    if runtime is None:
        return None
    try:
        from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

        raw_blocks, cfg = translate_torch_weights_to_af3_blocks(
            weights_dict, desc, single_track=False
        )
        cfg["N_msa"] = int(m.shape[0])
        cfg["L"] = int(z.shape[0])
        w_spec, w_flat = _pack_flat_blocks(raw_blocks)
        idx_map, act_args = _pack_non_none_args(
            (
                ("m", m),
                ("z", z),
                ("msa_mask", msa_mask),
                ("seq_mask", seq_mask),
                ("pair_mask", pair_mask),
                ("seq_weights", seq_weights),
            )
        )
        n_act = len(act_args)

        def _jax_msa(*all_args: Any) -> tuple[Any, Any]:
            jnp = importlib.import_module("jax.numpy")
            m_arg = all_args[idx_map["m"]]
            z_arg = all_args[idx_map["z"]]
            mm_arg = all_args[idx_map["msa_mask"]] if "msa_mask" in idx_map else None
            sm_arg = all_args[idx_map["seq_mask"]] if "seq_mask" in idx_map else None
            pm_arg = all_args[idx_map["pair_mask"]] if "pair_mask" in idx_map else None
            sw_arg = all_args[idx_map["seq_weights"]] if "seq_weights" in idx_map else None
            blocks_j = _unpack_flat_blocks(
                int(cfg["num_blocks"]),
                w_spec,
                all_args[n_act:],
                op_flags=int(cfg["op_flags"]),
                c_z=int(cfg["C_z"]),
                c_mid=int(cfg["C_z_mid"]),
                c_s=int(cfg["C_s"]),
                c_opm=int(cfg["C_opm"]),
                h_tri=int(cfg["H_tri"]),
                d_tri=int(cfg["D_tri"]),
                h_s=int(cfg["H_s"]),
                d_s=int(cfg["D_s"]),
                zeros_fn=lambda sh, dt: jnp.zeros(sh, dtype=jnp.float32),
            )
            stacked = _af3_pallas.stack_af3_block_weights(blocks_j)
            return _af3_pallas.af3_msa_module_scan_tpu(
                m_arg,
                z_arg,
                stacked,
                cfg,
                msa_mask=mm_arg,
                seq_mask=sm_arg,
                pair_mask=pm_arg,
                seq_weights=sw_arg,
                is_inference=is_inference,
                msa_fwd_mode=msa_fwd_mode,
            )

        out = _invoke_via_runtime(
            runtime,
            _jax_msa,
            tuple(act_args + w_flat),
            require_grad=require_grad,
        )
        if out is None:
            return None
        return out[0], out[1]
    except Exception as exc:
        logger.debug("torch_xla msa_module failed open: %s", exc)
        return None


__all__ = [
    "ENV_AFM_TPU_TORCH_XLA",
    "build_af3_tpu_cfg_from_descriptor",
    "can_dispatch_torch_xla_trunk",
    "is_torch_xla_tpu_available",
    "run_torch_xla_msa_module",
    "run_torch_xla_pairformer",
    "translate_torch_weights_to_af3_blocks",
]
