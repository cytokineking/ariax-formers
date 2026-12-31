# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Exact dual-RNG vectorized JAX PRNG dropout packer for the native CUDA trunk.

Preserves BOTH:
  1. The exact recursive SafeKey carry across embedding -> template -> extra_msa
     (4 sequential splits whose returned carry overwrites outer safe_key at
     modules_multimer.py:418-419) -> main_evoformer (48 sequential splits).
  2. Haiku's implicit hk.maybe_next_rng_key() advancement inside layer_stack.py
     so bypassing any stack leaves StructureModule's Haiku key bit-for-bit identical.

Also provides exact BF16 keep-rate division matching JAX modules.py:168-175
(0 ULP across all 65,536 BF16 values for {0.0, 0.10, 0.15, 0.25, 0.50} in both
forward and VJP backward).
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Default AF2-Multimer / Monomer trunk constants.
DEFAULT_C_Z = 128
DEFAULT_C_M = 256
DEFAULT_C_E = 64
DEFAULT_C_T = 64
DEFAULT_C_S = 384
DEFAULT_NUM_MAIN_BLOCKS = 48
DEFAULT_NUM_EXTRA_BLOCKS = 4
DEFAULT_NUM_TMPL_BLOCKS = 2
DEFAULT_NUM_SM_LAYERS = 8

RATE_MSA_ROW = 0.15
RATE_PAIR = 0.25
RATE_SM = 0.10


def _weak_keep_rate(rate: float, use_dropout: Any) -> jax.Array:
    """Exact keep_rate expression matching modules.py:260 & folding_multimer.py:641."""
    eff_rate = jnp.where(use_dropout, rate, 0)
    return 1.0 - eff_rate


def bf16_keep_divisor(rate: float, use_dropout: Any = True) -> jax.Array:
    """Return the exact BF16 scalar divisor used by JAX ``keep * tensor / keep_rate``."""
    return jnp.asarray(_weak_keep_rate(rate, use_dropout), dtype=jnp.bfloat16)


def _apply_exact_dropout_bf16_impl(
    tensor: jax.Array,
    keep_u8: jax.Array,
    rate: float,
    use_dropout: Any,
    broadcast_dim: int | None,
) -> jax.Array:
    if broadcast_dim is not None and keep_u8.ndim == tensor.ndim - 1:
        keep = jnp.expand_dims(keep_u8, axis=broadcast_dim)
    else:
        keep = keep_u8
    keep_bf16 = keep.astype(jnp.bfloat16)
    kr = _weak_keep_rate(rate, use_dropout)
    return (keep_bf16 * tensor) / kr


def apply_exact_dropout_bf16(
    tensor: jax.Array,
    keep_u8: jax.Array,
    rate: float,
    use_dropout: Any = True,
    broadcast_dim: int | None = None,
) -> jax.Array:
    """Apply dropout matching JAX ``modules.py:168-175`` with 0 ULP in fwd & VJP bwd.

    Wait-free and host-sync-free for traced ``use_dropout`` booleans. For BF16
    tensors, JAX rounds the weakly typed ``1.0 - jnp.where(use_dropout, rate, 0)``
    keep rate to BF16 before division (e.g. ``1.0 - 0.15 -> 0.8515625`` and
    ``1.0 - 0.10 -> 0.8984375``). Keeping the identical BF16 divisor guarantees
    0 ULP mismatches across all 65,536 BF16 bit patterns in forward and backward.
    """
    return _apply_exact_dropout_bf16_impl(tensor, keep_u8, rate, use_dropout, broadcast_dim)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def apply_exact_dropout_bf16_div(
    tensor: jax.Array,
    keep_u8: jax.Array,
    keep_rate_bf16: jax.Array,
    broadcast_dim: int | None = None,
) -> jax.Array:
    """Precomputed BF16-divisor dropout op with exact matching VJP backward."""
    if broadcast_dim is not None and keep_u8.ndim == tensor.ndim - 1:
        keep = jnp.expand_dims(keep_u8, axis=broadcast_dim)
    else:
        keep = keep_u8
    keep_bf = keep.astype(jnp.bfloat16)
    return (keep_bf * tensor) / keep_rate_bf16


def _apply_div_fwd(
    tensor: jax.Array,
    keep_u8: jax.Array,
    keep_rate_bf16: jax.Array,
    broadcast_dim: int | None,
):
    out = apply_exact_dropout_bf16_div(tensor, keep_u8, keep_rate_bf16, broadcast_dim)
    return out, (keep_u8, keep_rate_bf16)


def _apply_div_bwd(broadcast_dim: int | None, res, g: jax.Array):
    keep_u8, keep_rate_bf16 = res
    if broadcast_dim is not None and keep_u8.ndim == g.ndim - 1:
        keep = jnp.expand_dims(keep_u8, axis=broadcast_dim)
    else:
        keep = keep_u8
    keep_bf = keep.astype(jnp.bfloat16)
    dg = (g / keep_rate_bf16) * keep_bf
    return dg, None, None


apply_exact_dropout_bf16_div.defvjp(_apply_div_fwd, _apply_div_bwd)


def advance_haiku_layer_stack_rng(use_rng: bool = True):
    """Consume the single ``hk.maybe_next_rng_key()`` used by ``layer_stack.py:161``."""
    if not use_rng:
        return None
    import haiku as hk
    return hk.maybe_next_rng_key()


def simulate_haiku_rng_after_evoformer(
    *,
    multimer_mode: bool = True,
    template_enabled: bool = True,
    num_templates: int = 1,
    has_extra_msa: bool = True,
    has_main_evoformer: bool = True,
    use_rng: bool = True,
):
    """Advance the active Haiku RNG sequence identically to EmbeddingsAndEvoformer.

    Calling this in a Haiku-transformed function that bypasses the JAX
    template/extra_msa/main layer_stacks ensures StructureModule receives the
    bit-for-bit identical ``hk.next_rng_key()``.
    """
    if not use_rng:
        return None
    import haiku as hk

    # Empirically verified on Haiku 0.0.17:
    # - Multimer TemplateEmbedding uses hk.scan over num_templates, consuming 1 key/template.
    # - Monomer TemplateEmbedding uses sharded_map over TemplatePairStack, consuming 2 keys/template
    #   (1 for TemplatePairStack SafeKey + 1 for its internal layer_stack).
    if multimer_mode and template_enabled and num_templates > 0:
        for _ in range(int(num_templates)):
            _ = hk.maybe_next_rng_key()
    elif (not multimer_mode) and template_enabled and num_templates > 0:
        for _ in range(2 * int(num_templates)):
            _ = hk.maybe_next_rng_key()
    if has_extra_msa:
        advance_haiku_layer_stack_rng(use_rng=True)
    if has_main_evoformer:
        advance_haiku_layer_stack_rng(use_rng=True)
    return None


def derive_haiku_apply_keys(
    apply_rng: jax.Array,
    *,
    multimer_mode: bool = True,
    template_enabled: bool = True,
    num_templates: int = 1,
    has_extra_msa: bool = True,
    has_main_evoformer: bool = True,
    use_rng: bool = True,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Derive ``(evo_root_key, sm_root_key, monomer_tmpl_keys)`` from Haiku apply RNG."""
    import haiku as hk

    seq = hk.PRNGSequence(apply_rng)
    if not use_rng:
        return apply_rng, None, None
    evo_root_key = next(seq)
    monomer_tmpl_keys = None
    if template_enabled and num_templates > 0:
        if multimer_mode:
            for _ in range(int(num_templates)):
                _ = next(seq)
        else:
            # Monomer TemplatePairStack consumes 2 Haiku keys per template:
            # the first is its SafeKey root, the second is consumed by its layer_stack.
            t_roots = []
            for _ in range(int(num_templates)):
                t_roots.append(next(seq))
                _ = next(seq)
            monomer_tmpl_keys = jnp.stack(t_roots, axis=0)
    if has_extra_msa:
        _ = next(seq)
    if has_main_evoformer:
        _ = next(seq)
    sm_root_key = next(seq)
    return evo_root_key, sm_root_key, monomer_tmpl_keys


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Tc2DropoutPack:
    """Compact uint8 Bernoulli keep masks for one forward+backward AF2 pass."""

    keep_main_msa_u8: jax.Array            # [N_blocks, L, C_m]
    keep_main_pair_u8: jax.Array           # [N_blocks, 4, L, C_z] (tm_out, tm_in, ta_start, ta_end)
    keep_extra_pair_u8: jax.Array          # [N_extra, 4, L, C_z]
    keep_extra_msa_u8: jax.Array | None    # [N_extra, L, C_e] or None when empty_extra_msa=True
    keep_tmpl_u8: jax.Array | None         # [N_tmpl, N_tmpl_blk, 4, L, C_t] or None
    keep_sm_u8: jax.Array | None           # [N_sm, 2, L, C_s] (post-residual!) or None
    main_msa_kr_bf16: jax.Array
    pair_kr_bf16: jax.Array
    sm_kr_bf16: jax.Array

    def tree_flatten(self):
        children = (
            self.keep_main_msa_u8,
            self.keep_main_pair_u8,
            self.keep_extra_pair_u8,
            self.keep_extra_msa_u8,
            self.keep_tmpl_u8,
            self.keep_sm_u8,
            self.main_msa_kr_bf16,
            self.pair_kr_bf16,
            self.sm_kr_bf16,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


def _draw_u8(key: jax.Array, keep_rate: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    return jax.random.bernoulli(key, keep_rate, shape=shape).astype(jnp.uint8)


def _pack_evo_stack_keys(
    stack_root_key: jax.Array,
    num_blocks: int,
    *,
    opm_first: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance sequential SafeKey carry identically to layer_stack + EvoformerIteration.

    Returns ``(returned_carry_key, msa_row_keys[num_blocks], pair_keys[num_blocks, 4])``.
    """
    def _step(carry_key: jax.Array, _):
        next_carry, iter_key = jax.random.split(carry_key, 2)
        # EvoformerIteration: safe_key, *sub_keys = safe_split(safe_key, 10)
        # sub_keys corresponds to splits[1..9] (splits[0] is the unused carry).
        splits = jax.random.split(iter_key, 10)
        msa_idx = 2 if opm_first else 1
        msa_k = splits[msa_idx]
        pair_k = jnp.stack([splits[5], splits[6], splits[7], splits[8]], axis=0)
        return next_carry, (msa_k, pair_k)

    returned_carry, (msa_keys, pair_keys) = jax.lax.scan(
        _step, stack_root_key, xs=None, length=num_blocks
    )
    return returned_carry, msa_keys, pair_keys


pack_evo_stack_keys = _pack_evo_stack_keys


def _pack_template_stack_keys(
    tmpl_key: jax.Array,
    num_templates: int,
    num_tmpl_blocks: int,
    *,
    multimer_mode: bool,
) -> jax.Array:
    """Return ``keys[num_templates, num_tmpl_blocks, 4]`` matching TemplateEmbedding."""
    if multimer_mode:
        # TemplateEmbedding.__call__: safe_key, unsafe_key = safe_split(safe_key)
        # unsafe_keys = jax.random.split(unsafe_key._key, num_templates)
        _, unsafe_root = jax.random.split(tmpl_key, 2)
        per_tmpl_keys = jax.random.split(unsafe_root, num_templates)

        def _single_tmpl(t_key: jax.Array):
            # SingleTemplateEmbedding.__call__: safe_key, safe_subkey = safe_split(safe_key)
            _, stack_root = jax.random.split(t_key, 2)

            def _blk_step(carry_key: jax.Array, _):
                next_carry, iter_key = jax.random.split(carry_key, 2)
                # TemplateEmbeddingIteration: 20-way split (modules_multimer.py:761).
                # Active: sub_keys[0..3] = tm_out, tm_in, ta_start, ta_end.
                splits = jax.random.split(iter_key, 20)
                return next_carry, jnp.stack([splits[1], splits[2], splits[3], splits[4]], axis=0)

            _, blk_keys = jax.lax.scan(_blk_step, stack_root, xs=None, length=num_tmpl_blocks)
            return blk_keys

        return jax.vmap(_single_tmpl)(per_tmpl_keys)

    # Monomer TemplatePairStack (modules.py:404): 6-way split, TA before TM!
    # Active: sub_keys[0..3] = ta_start, ta_end, tm_out, tm_in.
    def _single_mono(t_key: jax.Array):
        def _blk_step(carry_key: jax.Array, _):
            splits = jax.random.split(carry_key, 6)
            return splits[0], jnp.stack([splits[1], splits[2], splits[3], splits[4]], axis=0)

        _, blk_keys = jax.lax.scan(_blk_step, t_key, xs=None, length=num_tmpl_blocks)
        return blk_keys

    return jax.vmap(_single_mono)(tmpl_key)


def _pack_sm_keys(sm_root_key: jax.Array, num_sm_layers: int) -> jax.Array:
    """Return ``keys[num_sm_layers, 2]`` matching StructureModule (post-residual!)."""
    layer_keys = jax.random.split(sm_root_key, num_sm_layers)

    def _per_layer(lk: jax.Array):
        # FoldIteration: safe_key, *sub_keys = safe_split(safe_key, 3)
        splits = jax.random.split(lk, 3)
        return jnp.stack([splits[1], splits[2]], axis=0)

    return jax.vmap(_per_layer)(layer_keys)


def _is_typed_prng_key(key: jax.Array) -> bool:
    return bool(jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key))


def _key_is_threefry2x32(key: jax.Array | None) -> bool:
    if key is None:
        return True
    if _is_typed_prng_key(key):
        return str(jax.random.key_impl(key)) == "threefry2x32"
    return True


def _unwrap_prng_key(key: jax.Array) -> tuple[jax.Array, bool, Any]:
    """Return ``(uint32_data, is_typed, key_impl)`` for legacy or typed JAX PRNG keys."""
    if _is_typed_prng_key(key):
        return (
            jnp.asarray(jax.random.key_data(key), dtype=jnp.uint32),
            True,
            jax.random.key_impl(key),
        )
    return jnp.asarray(key, dtype=jnp.uint32), False, None


def _rewrap_prng_key(data_u32: jax.Array, is_typed: bool, impl: Any) -> jax.Array:
    if is_typed:
        return jax.random.wrap_key_data(data_u32, impl=impl)
    return data_u32


def _is_cuda_backend() -> bool:
    try:
        default_dev = getattr(jax.config, "jax_default_device", None)
        if default_dev is not None:
            plat = default_dev if isinstance(default_dev, str) else getattr(default_dev, "platform", "")
            if str(plat or "").strip().lower().split(":", 1)[0] not in ("gpu", "cuda"):
                return False
        return jax.default_backend() == "gpu" and bool(jax.devices("cuda"))
    except Exception:
        return False


def gpu_threefry_enabled() -> bool:
    """Return True when fused CUDA ThreeFry-2x32 mask generation is active.

    Enabled by default when ``trunk_ops.native_trunk_enabled()`` is True on CUDA
    GPU with partitionable threefry2x32 and float32 defaults. Opt out with
    ``BC2_CUDA_GPU_THREEFRY=0`` or force on (on CUDA GPU) with
    ``BC2_CUDA_GPU_THREEFRY=1``.
    """
    from ariax_formers.core import env as _afm_env

    if _afm_env.is_disabled():
        return False
    raw = (_afm_env.get_env_str("AFM_GPU_THREEFRY", ("BC2_CUDA_GPU_THREEFRY",), "") or "").strip()
    if raw == "0":
        return False
    if raw != "1":
        from ariax_formers.jax import trunk_ops

        if not trunk_ops.native_trunk_enabled():
            return False
    if not _is_cuda_backend():
        return False
    if not bool(getattr(jax.config, "jax_threefry_partitionable", False)):
        return False
    if str(getattr(jax.config, "jax_default_prng_impl", "")) != "threefry2x32":
        return False
    if bool(getattr(jax.config, "jax_enable_x64", False)):
        return False
    return True


def _draw_pair_4_jax(p_keys4: jax.Array, pair_kr: jax.Array, L: int, ch: int) -> jax.Array:
    k0 = _draw_u8(p_keys4[0], pair_kr, (1, L, ch))[0]
    k1 = _draw_u8(p_keys4[1], pair_kr, (1, L, ch))[0]
    k2 = _draw_u8(p_keys4[2], pair_kr, (1, L, ch))[0]
    k3 = _draw_u8(p_keys4[3], pair_kr, (L, 1, ch))[:, 0, :]
    return jnp.stack([k0, k1, k2, k3], axis=0)


def draw_single_block_pair_masks(
    k_tm_out: jax.Array,
    k_tm_in: jax.Array,
    k_ta_start: jax.Array,
    k_ta_end: jax.Array,
    l_dim: int,
    use_dropout: Any,
    *,
    tm_rate: float = RATE_PAIR,
    ta_rate: float = RATE_PAIR,
) -> tuple[jax.Array, jax.Array]:
    """Draw single-block pair masks directly from 4 already-split block subkeys.

    Matches upstream AF2 ``hk.dropout`` ThreeFry draws WITHOUT re-splitting a
    stack root key. Returns ``(keep_pair_u8[1, 4, L, 128], pair_kr_f32[2])``
    where ``pair_kr_f32 = [bf16_keep_rate(tm_rate), bf16_keep_rate(ta_rate)]``
    cast to float32 for exact 0-ULP divisor parity.
    """
    tm_kr = _weak_keep_rate(tm_rate, use_dropout)
    ta_kr = _weak_keep_rate(ta_rate, use_dropout)
    L = int(l_dim)
    k0 = _draw_u8(k_tm_out, tm_kr, (1, L, DEFAULT_C_Z))[0]
    k1 = _draw_u8(k_tm_in, tm_kr, (1, L, DEFAULT_C_Z))[0]
    k2 = _draw_u8(k_ta_start, ta_kr, (1, L, DEFAULT_C_Z))[0]
    k3 = _draw_u8(k_ta_end, ta_kr, (L, 1, DEFAULT_C_Z))[:, 0, :]
    keep_pair_u8 = jnp.stack([k0, k1, k2, k3], axis=0)[None, ...]
    pair_kr_f32 = jnp.stack(
        [
            jnp.asarray(tm_kr, dtype=jnp.bfloat16).astype(jnp.float32),
            jnp.asarray(ta_kr, dtype=jnp.bfloat16).astype(jnp.float32),
        ],
        axis=0,
    )
    return keep_pair_u8, pair_kr_f32


def draw_evo_masks(
    root_key: jax.Array,
    *,
    L: int,
    num_blocks: int,
    c_m: int = DEFAULT_C_M,
    c_z: int = DEFAULT_C_Z,
    opm_first: bool = True,
    msa_kr: jax.Array,
    pair_kr: jax.Array,
    write_msa: bool = True,
    write_pair: bool = True,
    cmdbuf: bool = True,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Generate ``(carry_key, keep_msa_u8, keep_pair_u8)`` via 1 fused GPU ThreeFry kernel or JAX."""
    if gpu_threefry_enabled() and _key_is_threefry2x32(root_key) and num_blocks > 0 and L > 0 and L <= 2048:
        from ariax_formers.jax import trunk_ops

        _, arch_tag, dev_ord = trunk_ops.ensure_trunk_registered(cmdbuf=cmdbuf)
        tname = trunk_ops._target_name("tc2_trunk_threefry_evo", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
        rk_raw, is_typed, key_impl = _unwrap_prng_key(root_key)
        rk = rk_raw.reshape((2,))
        mp = jnp.asarray(msa_kr, dtype=jnp.float32).reshape((1,))
        pp = jnp.asarray(pair_kr, dtype=jnp.float32).reshape((1,))
        msa_shape = (int(num_blocks), int(L), int(c_m)) if write_msa else (1,)
        pair_shape = (int(num_blocks), 4, int(L), int(c_z)) if write_pair else (1,)
        carry, km, kp = jax.ffi.ffi_call(
            tname,
            (
                jax.ShapeDtypeStruct((2,), jnp.uint32),
                jax.ShapeDtypeStruct(msa_shape, jnp.uint8),
                jax.ShapeDtypeStruct(pair_shape, jnp.uint8),
            ),
            vmap_method="sequential",
        )(
            rk, mp, pp,
            L=np.int32(L),
            num_blocks=np.int32(num_blocks),
            c_m=np.int32(c_m),
            c_z=np.int32(c_z),
            opm_first=np.int32(1 if opm_first else 0),
            write_msa=np.int32(1 if write_msa else 0),
            write_pair=np.int32(1 if write_pair else 0),
        )
        return _rewrap_prng_key(carry, is_typed, key_impl), (km if write_msa else None), (kp if write_pair else None)

    carry, msa_keys, pair_keys = _pack_evo_stack_keys(root_key, int(num_blocks), opm_first=opm_first)
    keep_msa = jax.vmap(lambda k: _draw_u8(k, msa_kr, (1, L, c_m))[0])(msa_keys) if write_msa else None
    keep_pair = jax.vmap(lambda pk4: _draw_pair_4_jax(pk4, pair_kr, L, c_z))(pair_keys) if write_pair else None
    return carry, keep_msa, keep_pair


def draw_tmpl_masks(
    tmpl_key: jax.Array,
    *,
    L: int,
    num_templates: int,
    num_tmpl_blocks: int,
    c_t: int = DEFAULT_C_T,
    pair_kr: jax.Array,
    multimer_mode: bool = True,
    monomer_tmpl_keys: jax.Array | None = None,
    cmdbuf: bool = True,
) -> jax.Array:
    """Generate ``keep_tmpl_u8[nt, num_tmpl_blocks, 4, L, c_t]`` via 1 fused GPU kernel or JAX."""
    tmpl_key_ok = _key_is_threefry2x32(tmpl_key) if multimer_mode else _key_is_threefry2x32(monomer_tmpl_keys)
    if gpu_threefry_enabled() and tmpl_key_ok and num_templates > 0 and num_tmpl_blocks > 0 and L > 0 and L <= 2048:
        from ariax_formers.jax import trunk_ops

        _, arch_tag, dev_ord = trunk_ops.ensure_trunk_registered(cmdbuf=cmdbuf)
        tname = trunk_ops._target_name("tc2_trunk_threefry_tmpl", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
        tk = _unwrap_prng_key(tmpl_key)[0].reshape((2,)) if multimer_mode else jnp.zeros((2,), dtype=jnp.uint32)
        mk = (
            _unwrap_prng_key(monomer_tmpl_keys)[0].reshape((int(num_templates), 2))
            if (not multimer_mode and monomer_tmpl_keys is not None)
            else jnp.zeros((1, 2), dtype=jnp.uint32)
        )
        pp = jnp.asarray(pair_kr, dtype=jnp.float32).reshape((1,))
        return jax.ffi.ffi_call(
            tname,
            jax.ShapeDtypeStruct((int(num_templates), int(num_tmpl_blocks), 4, int(L), int(c_t)), jnp.uint8),
            vmap_method="sequential",
        )(
            tk, mk, pp,
            L=np.int32(L),
            num_templates=np.int32(num_templates),
            num_tmpl_blocks=np.int32(num_tmpl_blocks),
            c_t=np.int32(c_t),
            multimer_mode=np.int32(1 if multimer_mode else 0),
        )

    tmpl_keys = _pack_template_stack_keys(
        tmpl_key if multimer_mode else monomer_tmpl_keys,
        num_templates,
        num_tmpl_blocks,
        multimer_mode=multimer_mode,
    )
    if multimer_mode:
        return jax.vmap(jax.vmap(lambda pk4: _draw_pair_4_jax(pk4, pair_kr, L, c_t)))(tmpl_keys)

    def _draw_tmpl_mono_4(p_keys4: jax.Array) -> jax.Array:
        k0 = _draw_u8(p_keys4[0], pair_kr, (1, L, c_t))[0]
        k1 = _draw_u8(p_keys4[1], pair_kr, (L, 1, c_t))[:, 0, :]
        k2 = _draw_u8(p_keys4[2], pair_kr, (1, L, c_t))[0]
        k3 = _draw_u8(p_keys4[3], pair_kr, (1, L, c_t))[0]
        return jnp.stack([k0, k1, k2, k3], axis=0)

    return jax.vmap(jax.vmap(_draw_tmpl_mono_4))(tmpl_keys)


def draw_sm_masks(
    sm_root_key: jax.Array,
    *,
    L: int,
    num_sm_layers: int,
    c_s: int = DEFAULT_C_S,
    sm_kr: jax.Array,
    cmdbuf: bool = True,
) -> jax.Array:
    """Generate ``keep_sm_u8[num_sm_layers, 2, L, c_s]`` via 1 fused GPU kernel or JAX."""
    if gpu_threefry_enabled() and _key_is_threefry2x32(sm_root_key) and num_sm_layers > 0 and L > 0 and L <= 2048:
        from ariax_formers.jax import trunk_ops

        _, arch_tag, dev_ord = trunk_ops.ensure_trunk_registered(cmdbuf=cmdbuf)
        tname = trunk_ops._target_name("tc2_trunk_threefry_sm", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf)
        sk = _unwrap_prng_key(sm_root_key)[0].reshape((2,))
        sp = jnp.asarray(sm_kr, dtype=jnp.float32).reshape((1,))
        return jax.ffi.ffi_call(
            tname,
            jax.ShapeDtypeStruct((int(num_sm_layers), 2, int(L), int(c_s)), jnp.uint8),
            vmap_method="sequential",
        )(
            sk, sp,
            L=np.int32(L),
            num_sm_layers=np.int32(num_sm_layers),
            c_s=np.int32(c_s),
        )

    sm_keys = _pack_sm_keys(sm_root_key, int(num_sm_layers))
    return jax.vmap(jax.vmap(lambda k: _draw_u8(k, sm_kr, (L, c_s))))(sm_keys)


def pack_pass_dropouts(
    evo_root_key: jax.Array,
    *,
    L: int,
    use_dropout: Any = True,
    sm_root_key: jax.Array | None = None,
    opm_first: bool = True,
    multimer_mode: bool = True,
    include_alphafold_iteration_split: bool = False,
    template_enabled: bool = True,
    num_templates: int = 1,
    num_tmpl_blocks: int = DEFAULT_NUM_TMPL_BLOCKS,
    num_extra_blocks: int = DEFAULT_NUM_EXTRA_BLOCKS,
    num_main_blocks: int = DEFAULT_NUM_MAIN_BLOCKS,
    num_sm_layers: int = DEFAULT_NUM_SM_LAYERS,
    empty_extra_msa: bool = True,
    c_z: int = DEFAULT_C_Z,
    c_m: int = DEFAULT_C_M,
    c_e: int = DEFAULT_C_E,
    c_t: int = DEFAULT_C_T,
    c_s: int = DEFAULT_C_S,
    msa_row_rate: float = RATE_MSA_ROW,
    pair_rate: float = RATE_PAIR,
    sm_rate: float = RATE_SM,
    monomer_tmpl_keys: jax.Array | None = None,
) -> Tc2DropoutPack:
    """Vectorized exact JAX dropout pack for one recycle pass (280 sites @ multimer defaults).

    When ``include_alphafold_iteration_split=True`` (multimer default when passing the
    key given to ``AlphaFold.__call__``), performs ``AlphaFoldIteration``'s initial
    2-way split before ``EmbeddingsAndEvoformer``. When ``False``, ``evo_root_key``
    is the key entering ``EmbeddingsAndEvoformer``.

    Never calls ``bool()`` on ``use_dropout``: safe under ``jax.jit`` with traced booleans.
    """
    msa_kr = _weak_keep_rate(msa_row_rate, use_dropout)
    pair_kr = _weak_keep_rate(pair_rate, use_dropout)
    sm_kr = _weak_keep_rate(sm_rate, use_dropout)

    keys_ok = (
        _key_is_threefry2x32(evo_root_key)
        and _key_is_threefry2x32(sm_root_key)
        and _key_is_threefry2x32(monomer_tmpl_keys)
    )
    if gpu_threefry_enabled() and keys_ok and L > 0 and L <= 2048 and num_main_blocks > 0 and num_extra_blocks > 0:
        from ariax_formers.core import env as _afm_env
        from ariax_formers.jax import trunk_ops

        cmdbuf = _afm_env.cmdbuf_enabled()
        _, arch_tag, dev_ord = trunk_ops.ensure_trunk_registered(cmdbuf=cmdbuf)
        tname = trunk_ops._target_name(
            "tc2_trunk_gen_all_masks_threefry", arch_tag=arch_tag, dev_ord=dev_ord, cmdbuf=cmdbuf
        )
        has_extra_msa = not bool(empty_extra_msa)
        has_tmpl = bool(
            template_enabled
            and num_tmpl_blocks > 0
            and (
                (multimer_mode and num_templates > 0)
                or ((not multimer_mode) and monomer_tmpl_keys is not None and num_templates > 0)
            )
        )
        has_sm = bool(sm_root_key is not None and num_sm_layers > 0)
        er = _unwrap_prng_key(evo_root_key)[0].reshape((2,))
        sr = _unwrap_prng_key(sm_root_key)[0].reshape((2,)) if has_sm else jnp.zeros((2,), dtype=jnp.uint32)
        mk = (
            _unwrap_prng_key(monomer_tmpl_keys)[0].reshape((int(num_templates), 2))
            if (has_tmpl and not multimer_mode and monomer_tmpl_keys is not None)
            else jnp.zeros((1, 2), dtype=jnp.uint32)
        )
        mp = jnp.asarray(msa_kr, dtype=jnp.float32).reshape((1,))
        pp = jnp.asarray(pair_kr, dtype=jnp.float32).reshape((1,))
        sp = jnp.asarray(sm_kr, dtype=jnp.float32).reshape((1,))
        km, kp, kep, kem, kt, ksm = jax.ffi.ffi_call(
            tname,
            (
                jax.ShapeDtypeStruct((int(num_main_blocks), int(L), int(c_m)), jnp.uint8),
                jax.ShapeDtypeStruct((int(num_main_blocks), 4, int(L), int(c_z)), jnp.uint8),
                jax.ShapeDtypeStruct((int(num_extra_blocks), 4, int(L), int(c_z)), jnp.uint8),
                jax.ShapeDtypeStruct((int(num_extra_blocks), int(L), int(c_e)) if has_extra_msa else (1,), jnp.uint8),
                jax.ShapeDtypeStruct(
                    (int(num_templates), int(num_tmpl_blocks), 4, int(L), int(c_t)) if has_tmpl else (1,),
                    jnp.uint8,
                ),
                jax.ShapeDtypeStruct((int(num_sm_layers), 2, int(L), int(c_s)) if has_sm else (1,), jnp.uint8),
            ),
            vmap_method="sequential",
        )(
            er, sr, mk, mp, pp, sp,
            L=np.int32(L),
            num_main_blocks=np.int32(num_main_blocks),
            num_extra_blocks=np.int32(num_extra_blocks),
            num_templates=np.int32(num_templates),
            num_tmpl_blocks=np.int32(num_tmpl_blocks),
            num_sm_layers=np.int32(num_sm_layers),
            c_m=np.int32(c_m),
            c_z=np.int32(c_z),
            c_e=np.int32(c_e),
            c_t=np.int32(c_t),
            c_s=np.int32(c_s),
            opm_first=np.int32(1 if opm_first else 0),
            multimer_mode=np.int32(1 if multimer_mode else 0),
            include_af_split=np.int32(1 if include_alphafold_iteration_split else 0),
            template_enabled=np.int32(1 if template_enabled else 0),
            has_extra_msa=np.int32(1 if has_extra_msa else 0),
            has_tmpl=np.int32(1 if has_tmpl else 0),
            has_sm=np.int32(1 if has_sm else 0),
        )
        return Tc2DropoutPack(
            keep_main_msa_u8=km,
            keep_main_pair_u8=kp,
            keep_extra_pair_u8=kep,
            keep_extra_msa_u8=kem if has_extra_msa else None,
            keep_tmpl_u8=kt if has_tmpl else None,
            keep_sm_u8=ksm if has_sm else None,
            main_msa_kr_bf16=jnp.asarray(msa_kr, dtype=jnp.bfloat16),
            pair_kr_bf16=jnp.asarray(pair_kr, dtype=jnp.bfloat16),
            sm_kr_bf16=jnp.asarray(sm_kr, dtype=jnp.bfloat16),
        )

    cur_key = evo_root_key
    if multimer_mode and include_alphafold_iteration_split:
        _, cur_key = jax.random.split(cur_key, 2)

    # Vectorize pair draws (3 per_row [1,L,c] + 1 per_column [L,1,c]).
    def _draw_pair_4(p_keys4: jax.Array, ch: int) -> jax.Array:
        k0 = _draw_u8(p_keys4[0], pair_kr, (1, L, ch))[0]
        k1 = _draw_u8(p_keys4[1], pair_kr, (1, L, ch))[0]
        k2 = _draw_u8(p_keys4[2], pair_kr, (1, L, ch))[0]
        k3 = _draw_u8(p_keys4[3], pair_kr, (L, 1, ch))[:, 0, :]
        return jnp.stack([k0, k1, k2, k3], axis=0)

    def _draw_tmpl_mono_4(p_keys4: jax.Array, ch: int) -> jax.Array:
        # Monomer TemplatePairStack: ta_start(per_row), ta_end(per_column), tm_out, tm_in.
        k0 = _draw_u8(p_keys4[0], pair_kr, (1, L, ch))[0]
        k1 = _draw_u8(p_keys4[1], pair_kr, (L, 1, ch))[:, 0, :]
        k2 = _draw_u8(p_keys4[2], pair_kr, (1, L, ch))[0]
        k3 = _draw_u8(p_keys4[3], pair_kr, (1, L, ch))[0]
        return jnp.stack([k0, k1, k2, k3], axis=0)

    # 1. Template stack (multimer consumes one SafeKey split from cur_key).
    keep_tmpl_u8: jax.Array | None = None
    if multimer_mode:
        if template_enabled:
            cur_key, tmpl_key = jax.random.split(cur_key, 2)
            if num_templates > 0 and num_tmpl_blocks > 0:
                tmpl_keys = _pack_template_stack_keys(
                    tmpl_key, num_templates, num_tmpl_blocks, multimer_mode=True
                )
                keep_tmpl_u8 = jax.vmap(
                    jax.vmap(lambda pk4: _draw_pair_4(pk4, c_t))
                )(tmpl_keys)
    elif template_enabled and monomer_tmpl_keys is not None and num_tmpl_blocks > 0:
        tmpl_keys = _pack_template_stack_keys(
            monomer_tmpl_keys, num_templates, num_tmpl_blocks, multimer_mode=False
        )
        keep_tmpl_u8 = jax.vmap(
            jax.vmap(lambda pk4: _draw_tmpl_mono_4(pk4, c_t))
        )(tmpl_keys)

    # 2. Extra-MSA stack (returned carry OVERWRITES outer cur_key!).
    if multimer_mode:
        cur_key, extra_root = jax.random.split(cur_key, 2)
        extra_carry, extra_msa_keys, extra_pair_keys = _pack_evo_stack_keys(
            extra_root, num_extra_blocks, opm_first=opm_first
        )
        cur_key = extra_carry  # modules_multimer.py:418-419 exact overwrite!
    else:
        # Monomer modules.py:2348 passes safe_key directly (no prior split) and overwrites it.
        extra_carry, extra_msa_keys, extra_pair_keys = _pack_evo_stack_keys(
            cur_key, num_extra_blocks, opm_first=opm_first
        )
        cur_key = extra_carry

    keep_extra_pair_u8 = jax.vmap(lambda pk4: _draw_pair_4(pk4, c_z))(extra_pair_keys)
    keep_extra_msa_u8: jax.Array | None = None
    if not empty_extra_msa:
        keep_extra_msa_u8 = jax.vmap(
            lambda k: _draw_u8(k, msa_kr, (1, L, c_e))[0]
        )(extra_msa_keys)

    # 3. Main Evoformer stack (48 sequential splits).
    if multimer_mode:
        _, main_root = jax.random.split(cur_key, 2)
    else:
        # Monomer modules.py:2413 passes safe_key directly (no prior split).
        main_root = cur_key

    _, main_msa_keys, main_pair_keys = _pack_evo_stack_keys(
        main_root, num_main_blocks, opm_first=opm_first
    )
    keep_main_msa_u8 = jax.vmap(
        lambda k: _draw_u8(k, msa_kr, (1, L, c_m))[0]
    )(main_msa_keys)
    keep_main_pair_u8 = jax.vmap(lambda pk4: _draw_pair_4(pk4, c_z))(main_pair_keys)

    # 4. StructureModule post-residual dropouts (8 layers x 2 elementwise [L, C_s]).
    keep_sm_u8: jax.Array | None = None
    if sm_root_key is not None and num_sm_layers > 0:
        sm_keys = _pack_sm_keys(sm_root_key, num_sm_layers)
        keep_sm_u8 = jax.vmap(
            jax.vmap(lambda k: _draw_u8(k, sm_kr, (L, c_s)))
        )(sm_keys)

    return Tc2DropoutPack(
        keep_main_msa_u8=keep_main_msa_u8,
        keep_main_pair_u8=keep_main_pair_u8,
        keep_extra_pair_u8=keep_extra_pair_u8,
        keep_extra_msa_u8=keep_extra_msa_u8,
        keep_tmpl_u8=keep_tmpl_u8,
        keep_sm_u8=keep_sm_u8,
        main_msa_kr_bf16=jnp.asarray(msa_kr, dtype=jnp.bfloat16),
        pair_kr_bf16=jnp.asarray(pair_kr, dtype=jnp.bfloat16),
        sm_kr_bf16=jnp.asarray(sm_kr, dtype=jnp.bfloat16),
    )


def pack_step_dropouts(
    step_key: jax.Array,
    *,
    num_recycle: int = 1,
    L: int,
    use_dropout: Any = True,
    opm_first: bool = True,
    multimer_mode: bool = True,
    template_enabled: bool = True,
    num_templates: int = 1,
    empty_extra_msa: bool = True,
    **kwargs: Any,
) -> tuple[Tc2DropoutPack, ...]:
    """Pack dropout masks for all recycles (rec0..recN) matching af2.py:673 split."""
    recycle_keys = jax.random.split(step_key, num_recycle + 1)
    has_extra = int(kwargs.get("num_extra_blocks", DEFAULT_NUM_EXTRA_BLOCKS)) > 0
    has_main = int(kwargs.get("num_main_blocks", DEFAULT_NUM_MAIN_BLOCKS)) > 0
    packs: list[Tc2DropoutPack] = []
    for r in range(num_recycle + 1):
        evo_root_key, sm_root_key, monomer_tmpl_keys = derive_haiku_apply_keys(
            recycle_keys[r],
            multimer_mode=multimer_mode,
            template_enabled=template_enabled,
            num_templates=num_templates,
            has_extra_msa=has_extra,
            has_main_evoformer=has_main,
            use_rng=True,
        )
        packs.append(
            pack_pass_dropouts(
                evo_root_key,
                L=L,
                use_dropout=use_dropout,
                sm_root_key=sm_root_key,
                opm_first=opm_first,
                multimer_mode=multimer_mode,
                include_alphafold_iteration_split=multimer_mode,
                template_enabled=template_enabled,
                num_templates=num_templates,
                empty_extra_msa=empty_extra_msa,
                monomer_tmpl_keys=monomer_tmpl_keys,
                **kwargs,
            )
        )
    return tuple(packs)
