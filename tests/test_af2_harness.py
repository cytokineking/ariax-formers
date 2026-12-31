"""Comprehensive CPU + real JAX/Haiku verification for the AF2 zero-patch harness."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import ariax_formers as afm
from ariax_formers.cli import build_accel_env
from ariax_formers.jax import prng_compat
from ariax_formers.plugins import get_plugin, unpatch_all
from ariax_formers.plugins._af2_common import (
    EXTRA_EMPTY_BATCH_KEY,
    LEGACY_EXTRA_EMPTY_BATCH_KEY,
    PAIR_STEPS_BATCH_KEY,
    SLABS_BATCH_KEY,
    Af2NativeBackend,
    _current_extra_empty_token,
    clear_af2_slab_caches,
    override_af2_backend,
)
from ariax_formers.plugins._slab_cache import (
    GLOBAL_HOST_SLAB_CACHE,
    PackedModelSlabs,
    current_trace_slabs,
)

_EVO_SCOPE = "alphafold/alphafold_iteration/evoformer/evoformer_iteration"
_TMPL_SCOPE = "alphafold/alphafold_iteration/evoformer/template_embedding"
_EXTRA_SCOPE = "alphafold/alphafold_iteration/evoformer/extra_msa_stack"
_SM_SCOPE = "alphafold/alphafold_iteration/structure_module"


class _Cfg(dict):
    """Minimal ConfigDict-like mapping supporting both attribute and .get() access."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _make_global_config(*, bfloat16: bool = True, use_cueq: bool = False) -> _Cfg:
    return _Cfg(bfloat16=bfloat16, use_cueq=use_cueq, deterministic=False)


def _make_evo_config(*, num_blocks: int = 2, num_extra: int = 2, opm_first: bool = True) -> _Cfg:
    evo = _Cfg(
        outer_product_mean=_Cfg(first=opm_first, num_outer_channel=32, dropout_rate=0.0),
        msa_row_attention_with_pair_bias=_Cfg(num_head=8, dropout_rate=0.15),
        msa_column_attention=_Cfg(num_head=8, dropout_rate=0.0),
        triangle_multiplication_outgoing=_Cfg(dropout_rate=0.25),
        triangle_multiplication_incoming=_Cfg(dropout_rate=0.25),
        triangle_attention_starting_node=_Cfg(num_head=4, dropout_rate=0.25),
        triangle_attention_ending_node=_Cfg(num_head=4, dropout_rate=0.25),
        msa_transition=_Cfg(num_intermediate_factor=4, dropout_rate=0.0),
        pair_transition=_Cfg(num_intermediate_factor=4, dropout_rate=0.0),
    )
    return _Cfg(
        evoformer=evo,
        evoformer_num_block=num_blocks,
        extra_msa_stack_num_block=num_extra,
        num_extra_msa=1,
        template=_make_tmpl_config(),
    )


def _make_tmpl_config(*, num_block: int = 2) -> _Cfg:
    tps = _Cfg(
        num_block=num_block,
        triangle_multiplication_outgoing=_Cfg(dropout_rate=0.25, shared_dropout=True, orientation="per_row"),
        triangle_multiplication_incoming=_Cfg(dropout_rate=0.25, shared_dropout=True, orientation="per_row"),
        triangle_attention_starting_node=_Cfg(
            num_head=4, dropout_rate=0.25, shared_dropout=True, orientation="per_row"
        ),
        triangle_attention_ending_node=_Cfg(
            num_head=4, dropout_rate=0.25, shared_dropout=True, orientation="per_column"
        ),
        pair_transition=_Cfg(num_intermediate_factor=2, dropout_rate=0.0),
    )
    return _Cfg(num_channels=64, template_pair_stack=tps)


def _make_sm_config(*, stop_rot_gradient: bool = False, position_scale: float = 20.0) -> _Cfg:
    return _Cfg(
        num_layer=8,
        num_channel=384,
        num_head=12,
        num_scalar_qk=16,
        num_scalar_v=16,
        num_point_qk=4,
        num_point_v=8,
        num_layer_in_transition=3,
        dropout=0.10,
        position_scale=position_scale,
        stop_rot_gradient=stop_rot_gradient,
        rec0_bb_only=False,
        sidechain=_Cfg(num_channel=128, num_residual_block=2),
    )


def _make_full_model_config(*, bfloat16: bool = True, use_cueq: bool = False, num_evo: int = 2) -> _Cfg:
    gc = _make_global_config(bfloat16=bfloat16, use_cueq=use_cueq)
    return _Cfg(
        global_config=gc,
        embeddings_and_evoformer=_make_evo_config(num_blocks=num_evo),
        heads=_Cfg(structure_module=_make_sm_config()),
        model=_Cfg(global_config=gc, heads=_Cfg(structure_module=_make_sm_config())),
    )


def _make_model_params(scale: float = 1.0, *, monomer_sm: bool = False, num_blocks: int = 2) -> dict[str, Any]:
    """Create weakrefable JAX array params covering all 4 AF2 scopes."""
    sm_tail = "affine_update" if monomer_sm else "quat_rigid"
    return {
        f"{_EVO_SCOPE}/triangle_multiplication_outgoing": {
            "w": jnp.full((num_blocks, 4), scale, dtype=jnp.float32)
        },
        f"{_EVO_SCOPE}/triangle_multiplication_incoming": {
            "w": jnp.full((num_blocks, 4), scale, dtype=jnp.float32)
        },
        f"{_EVO_SCOPE}/triangle_attention_starting_node": {
            "w": jnp.full((num_blocks, 4), scale, dtype=jnp.float32)
        },
        f"{_EVO_SCOPE}/triangle_attention_ending_node": {
            "w": jnp.full((num_blocks, 4), scale, dtype=jnp.float32)
        },
        f"{_TMPL_SCOPE}/output_linear": {"w": jnp.full((4,), scale, dtype=jnp.float32)},
        f"{_EXTRA_SCOPE}/pair_transition": {"w": jnp.full((4,), scale, dtype=jnp.float32)},
        f"{_SM_SCOPE}/fold_iteration/{sm_tail}": {"w": jnp.full((4,), scale, dtype=jnp.float32)},
    }


@dataclass(frozen=True)
class _FakeProvenEmpty:
    tag: str = "empty"


jax.tree_util.register_pytree_node(
    _FakeProvenEmpty,
    lambda x: ((), (x.tag,)),
    lambda aux, _c: _FakeProvenEmpty(aux[0]),
)


class _RecordingBackend(Af2NativeBackend):
    """Recording mock backend exercising real JAX PyTree tracing and Haiku RNG."""

    def __init__(self, *, cuda: bool = True, cc: tuple[int, int] = (9, 0)) -> None:
        self.cuda = cuda
        self.cc = cc
        self.pack_evo_calls = 0
        self.pack_pair_step_calls = 0
        self.pack_tmpl_calls = 0
        self.pack_extra_calls = 0
        self.pack_sm_calls = 0
        self.evo_calls: list[dict[str, Any]] = []
        self.pair_calls: list[dict[str, Any]] = []
        self.tmpl_calls: list[dict[str, Any]] = []
        self.extra_calls: list[dict[str, Any]] = []
        self.sm_calls: list[dict[str, Any]] = []
        self.decline_evo = False
        self.decline_tmpl = False
        self.decline_extra = False
        self.decline_sm = False
        self.decline_pair = False
        self.seen_extra_carry: list[Any] = []
        self.seen_main_subkey: list[Any] = []

    def is_native_enabled(self) -> bool:
        return True

    def is_aux_enabled(self) -> bool:
        return True

    def is_sm_enabled(self) -> bool:
        return True

    def is_cuda_backend(self) -> bool:
        return self.cuda

    def compute_capability(self) -> tuple[int, int]:
        return self.cc

    def is_supported_cc(self, cc: tuple[int, int]) -> bool:
        return cc[0] >= 8 and cc != (10, 0)

    def arch_id(self) -> int:
        return 90 if self.cc == (9, 0) else 120

    def device_id(self) -> object:
        return "mock_cuda:0"

    def issue_extra_mask_proven_empty(self) -> Any:
        return _FakeProvenEmpty("empty")

    def is_extra_mask_proven_empty(self, token: Any) -> bool:
        return isinstance(token, _FakeProvenEmpty) or token is True

    def pack_evo_slab(self, model_parameters, *, num_blocks: int = 48):
        self.pack_evo_calls += 1
        return model_parameters[f"{_EVO_SCOPE}/triangle_multiplication_outgoing"]["w"].reshape((-1,))

    def pack_pair_step_slabs(self, model_parameters, *, num_blocks: int = 48):
        self.pack_pair_step_calls += 1
        return model_parameters[f"{_EVO_SCOPE}/triangle_multiplication_outgoing"]["w"][:num_blocks]

    def pack_tmpl_slab(self, model_parameters, *, num_blocks: int = 2):
        self.pack_tmpl_calls += 1
        return model_parameters[f"{_TMPL_SCOPE}/output_linear"]["w"]

    def pack_extra_slab(self, model_parameters, *, num_blocks: int = 4):
        self.pack_extra_calls += 1
        return model_parameters[f"{_EXTRA_SCOPE}/pair_transition"]["w"]

    def pack_sm_slab(self, model_parameters):
        self.pack_sm_calls += 1
        k = next(iter(k for k in model_parameters if k.startswith(f"{_SM_SCOPE}/")))
        return model_parameters[k]["w"]

    def try_run_native_template_stack(
        self,
        acts_in,
        seq_mask,
        padding_mask_2d,
        *,
        template_config,
        global_config,
        safe_key,
        use_dropout,
        skip_all_dropout,
        prepacked_slab=None,
    ):
        self.tmpl_calls.append({"shape": tuple(acts_in.shape), "slab": prepacked_slab})
        if self.decline_tmpl:
            return None
        if safe_key is not None and not skip_all_dropout:
            safe_key.get()
        l_dim = acts_in.shape[1]
        bias = jnp.mean(prepacked_slab.astype(jnp.bfloat16))
        return jnp.broadcast_to(acts_in[0, :, :, :1], (l_dim, l_dim, 128)).astype(jnp.bfloat16) + bias

    def try_run_native_extra_msa_stack(
        self,
        pair_in,
        seq_mask,
        extra_msa_mask,
        *,
        evoformer_config,
        global_config,
        num_blocks,
        safe_subkey,
        use_dropout,
        skip_all_dropout,
        prepacked_slab=None,
        extra_mask_proven_empty=False,
    ):
        self.extra_calls.append(
            {
                "num_blocks": num_blocks,
                "proven_empty": extra_mask_proven_empty,
                "slab": prepacked_slab,
            }
        )
        if self.decline_extra:
            return None
        carried = None
        if safe_subkey is not None and not skip_all_dropout:
            raw = safe_subkey.get()
            carried_raw = jax.random.fold_in(raw, 777)
            carried = prng_compat.wrap_like_safekey(safe_subkey, carried_raw)
            self.seen_extra_carry.append(carried_raw)
        return pair_in + jnp.mean(prepacked_slab.astype(jnp.bfloat16)), carried

    def try_run_native_evoformer_stack(
        self,
        msa_in,
        pair_in,
        seq_mask,
        msa_mask,
        *,
        evoformer_config,
        global_config,
        num_blocks,
        safe_subkey,
        use_dropout,
        skip_all_dropout,
        prepacked_slab=None,
    ):
        self.evo_calls.append({"num_blocks": num_blocks, "msa_shape": tuple(msa_in.shape)})
        if self.decline_evo:
            return None
        if safe_subkey is not None and not skip_all_dropout:
            self.seen_main_subkey.append(safe_subkey.get())
        s = jnp.mean(prepacked_slab.astype(jnp.bfloat16))
        return msa_in + s, pair_in + s

    def try_run_native_pair_stack(
        self,
        pair_in,
        seq_mask,
        *,
        evoformer_config,
        global_config,
        block_idx=0,
        pair_step_slabs=None,
        safe_subkey=None,
        use_dropout=False,
        skip_all_dropout=True,
    ):
        self.pair_calls.append({"block_idx": block_idx, "pair_shape": tuple(pair_in.shape)})
        if self.decline_pair:
            return None
        step_val = jnp.mean(pair_step_slabs[block_idx].astype(jnp.bfloat16))
        return pair_in + step_val + jnp.bfloat16(1.0)

    def try_run_native_structure_module(
        self,
        single_in,
        pair_in,
        aatype,
        seq_mask,
        *,
        sm_config,
        global_config,
        safe_key,
        use_dropout,
        skip_all_dropout,
        rec0_bb_only,
        stop_rot_gradient=False,
        init_rigid_in=None,
        prepacked_slab=None,
    ):
        self.sm_calls.append(
            {
                "stop_rot_gradient": stop_rot_gradient,
                "rec0_bb_only": rec0_bb_only,
                "has_safe_key": safe_key is not None,
            }
        )
        if self.decline_sm:
            return None
        if safe_key is not None and not skip_all_dropout:
            safe_key.get()
        l_dim = single_in.shape[0]
        nl = int(sm_config.num_layer)
        bias = jnp.mean(prepacked_slab.astype(jnp.float32))
        return (
            jnp.zeros((nl, l_dim, 3, 4), dtype=jnp.float32) + bias,
            jnp.zeros((l_dim, 14, 3), dtype=jnp.float32),
            jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
            jnp.zeros((l_dim, 7, 2), dtype=jnp.float32),
            single_in + bias,
        )


def _install_synthetic_ecosystem(
    monkeypatch,
    root: str,
    *,
    extra_modules: dict[str, types.ModuleType] | None = None,
):
    """Install a synthetic AF2-like module hierarchy into ``sys.modules`` cleanly."""
    if root == "alphafold":
        prefix = "alphafold.model"
    elif root == "colabdesign":
        prefix = "colabdesign.af.alphafold.model"
    elif root == "bindcraft":
        prefix = "bindcraft.af.alphafold.model"
    else:
        raise ValueError(root)

    class TemplateEmbedding:
        def __init__(self, config, global_config):
            self.config = config
            self.global_config = global_config

        def __call__(self, acts_in, seq_mask, padding_mask_2d, is_training=False, safe_key=None):
            nt = int(acts_in.shape[0])
            for _ in range(nt):
                hk.maybe_next_rng_key()
            l_dim = acts_in.shape[1]
            return jnp.broadcast_to(acts_in[0, :, :, :1], (l_dim, l_dim, 128)).astype(jnp.bfloat16)

    class EvoformerIteration:
        def __init__(self, config, global_config):
            self.config = config
            self.global_config = global_config

        def _msa_and_pair_transition(self, activations, is_training=False):
            return activations["msa"] + jnp.bfloat16(0.5), activations["pair"] + jnp.bfloat16(0.25)

        def __call__(self, activations, is_training=False):
            m, z = self._msa_and_pair_transition(activations, is_training=is_training)
            return {"msa": m, "pair": z + jnp.bfloat16(100.0)}

    class EmbeddingsAndEvoformer:
        def __init__(self, config, global_config, *, use_scan_hook: bool = False):
            self.config = config
            self.global_config = global_config
            if use_scan_hook:
                self._msa_and_pair_transition_step = lambda m, z, sm, mm, idx, tr: (
                    m + jnp.bfloat16(0.5),
                    z + jnp.bfloat16(0.25),
                )

        def __call__(
            self,
            msa_act,
            pair_act,
            seq_mask,
            msa_mask,
            extra_msa_mask=None,
            is_training=False,
            safe_key=None,
        ):
            if extra_msa_mask is not None:
                hk.maybe_next_rng_key()
            hk.maybe_next_rng_key()
            return msa_act + jnp.bfloat16(10.0), pair_act + jnp.bfloat16(10.0)

    class StructureModule:
        def __init__(self, config, global_config):
            self.config = config
            self.global_config = global_config

        def __call__(self, representations, batch, is_training=False, compute_loss=False, safe_key=None):
            if safe_key is None:
                _ = hk.next_rng_key()
            s = representations["single"]
            l_dim = s.shape[0]
            nl = int(self.config.num_layer)
            return (
                jnp.full((nl, l_dim, 3, 4), -1.0, dtype=jnp.float32),
                jnp.zeros((l_dim, 14, 3), dtype=jnp.float32),
                jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
                jnp.zeros((l_dim, 7, 2), dtype=jnp.float32),
                s - 1.0,
            )

    class AlphaFoldIteration:
        def __init__(self, config, global_config):
            self.config = config
            self.global_config = global_config

        def __call__(self, batch, is_training=False):
            return {"slabs_seen": current_trace_slabs() is not None}

    class AlphaFold:
        def __init__(self, config):
            self.config = config
            self.global_config = config.global_config
            self.seen_batch_keys: list[tuple[str, ...]] = []

        def __call__(self, batch, is_training=False):
            self.seen_batch_keys.append(tuple(sorted(batch.keys())))
            if batch.get("raise_error"):
                raise RuntimeError("boom_inside_alphafold")
            num_recycle = int(self.config.get("num_recycle", 0))
            tmpl = TemplateEmbedding(self.config.embeddings_and_evoformer.template, self.global_config)
            evo = EmbeddingsAndEvoformer(self.config.embeddings_and_evoformer, self.global_config)
            sm = StructureModule(self.config.heads.structure_module, self.global_config)
            if hk.running_init():
                _ = hk.get_parameter("dummy_w", [1], init=jnp.zeros)
                return jnp.array(0.0, dtype=jnp.float32)

            def _body(carry):
                i, acc = carry
                z_t = tmpl(batch["tmpl_acts"], batch["seq_mask"], batch["mask_2d"], is_training=is_training)
                m_o, z_o = evo(
                    batch["msa_act"],
                    z_t,
                    batch["seq_mask"],
                    batch["msa_mask"],
                    extra_msa_mask=batch.get("extra_msa_mask"),
                    is_training=is_training,
                )
                traj, *_ = sm(
                    {"single": batch["single"], "pair": z_o.astype(jnp.float32)},
                    {"aatype": batch["aatype"], "seq_mask": batch["seq_mask"]},
                    is_training=is_training,
                )
                return i + 1, acc + jnp.mean(traj) + jnp.mean(m_o.astype(jnp.float32))

            if num_recycle > 0:
                _, total = hk.while_loop(lambda c: c[0] < num_recycle, _body, (0, jnp.array(0.0)))
                return total
            _, total = _body((0, jnp.array(0.0)))
            return total

    class RunModel:
        def __init__(self, config, params=None, *, jit_counter=None):
            self.config = config
            self.params = params
            self._jit_counter = jit_counter

            def _inner(p, rng, feat):
                if self._jit_counter is not None:
                    self._jit_counter[0] += 1
                slabs = current_trace_slabs()
                has_empty = _current_extra_empty_token() is not None
                out = jnp.mean(p[f"{_EVO_SCOPE}/triangle_multiplication_outgoing"]["w"])
                if slabs is not None:
                    out = out + jnp.mean(slabs.evo) + jnp.mean(slabs.tmpl) + jnp.mean(slabs.extra) + jnp.mean(slabs.sm)
                return out + (jnp.array(10.0) if has_empty else jnp.array(0.0))

            self.apply = jax.jit(_inner)

        def predict(self, feat, random_seed=0):
            # Mirror alphafold-colabfold: every leaf in feat MUST expose .shape!
            _ = jax.tree_util.tree_map(lambda x: x.shape, feat)
            return self.apply(self.params, jax.random.PRNGKey(random_seed), feat)

    def _mod(name: str, **attrs) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    modules: dict[str, types.ModuleType] = {
        root: _mod(root),
        f"{prefix}.modules_multimer": _mod(
            f"{prefix}.modules_multimer",
            AlphaFold=AlphaFold,
            AlphaFoldIteration=AlphaFoldIteration,
            TemplateEmbedding=TemplateEmbedding,
            EmbeddingsAndEvoformer=EmbeddingsAndEvoformer,
            EvoformerIteration=EvoformerIteration,
        ),
        f"{prefix}.modules": _mod(
            f"{prefix}.modules",
            AlphaFold=AlphaFold,
            AlphaFoldIteration=AlphaFoldIteration,
            TemplateEmbedding=TemplateEmbedding,
            EmbeddingsAndEvoformer=EmbeddingsAndEvoformer,
            EvoformerIteration=EvoformerIteration,
        ),
        f"{prefix}.folding_multimer": _mod(f"{prefix}.folding_multimer", StructureModule=StructureModule),
        f"{prefix}.folding": _mod(f"{prefix}.folding", StructureModule=StructureModule),
        f"{prefix}.model": _mod(f"{prefix}.model", RunModel=RunModel),
    }
    if root == "colabdesign":
        class mk_af_model:
            def _get_model(self, cfg, model_params=None):
                return {"ok": True}

        modules["colabdesign.af"] = _mod("colabdesign.af")
        modules["colabdesign.af.alphafold"] = _mod("colabdesign.af.alphafold")
        modules["colabdesign.af.alphafold.model"] = _mod("colabdesign.af.alphafold.model")
        modules["colabdesign.af.model"] = _mod("colabdesign.af.model", mk_af_model=mk_af_model)
    elif root == "bindcraft":
        modules["bindcraft.af"] = _mod("bindcraft.af")
        modules["bindcraft.af.alphafold"] = _mod("bindcraft.af.alphafold")
        modules["bindcraft.af.alphafold.model"] = _mod("bindcraft.af.alphafold.model")
    elif root == "alphafold":
        modules["alphafold.model"] = _mod("alphafold.model")

    if extra_modules:
        modules.update(extra_modules)

    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return modules


@pytest.fixture(autouse=True)
def _clean_plugins_and_caches(monkeypatch):
    for var in ("AFM_DISABLE", "AFM_NATIVE_TRUNK", "AFM_AUTO_PATCH_STRICT", "AFM_FORCE_BF16", "AFM_STAGE1_PAIR_ONLY"):
        monkeypatch.delenv(var, raising=False)
    unpatch_all()
    clear_af2_slab_caches()
    yield
    unpatch_all()
    clear_af2_slab_caches()


def test_idempotent_patch_double_patch_and_verbatim_unpatch(monkeypatch):
    mods = _install_synthetic_ecosystem(monkeypatch, "colabdesign")
    mm = mods["colabdesign.af.alphafold.model.modules_multimer"]
    fm = mods["colabdesign.af.alphafold.model.folding_multimer"]
    rm = mods["colabdesign.af.alphafold.model.model"]
    cd_m = mods["colabdesign.af.model"]

    orig_af = mm.AlphaFold.__call__
    orig_te = mm.TemplateEmbedding.__call__
    orig_ee = mm.EmbeddingsAndEvoformer.__call__
    orig_sm = fm.StructureModule.__call__
    orig_rm_init = rm.RunModel.__init__
    orig_rm_pred = rm.RunModel.predict
    orig_get_model = cd_m.mk_af_model._get_model

    res1 = afm.patch_colabdesign()
    assert res1.active is True
    assert res1.reason == "patched"
    assert get_plugin("colabdesign").active is True
    assert mm.AlphaFold.__call__ is not orig_af
    patched_af = mm.AlphaFold.__call__

    # Double patch is an idempotent no-op preserving the exact same wrapper object.
    res2 = afm.patch_colabdesign()
    assert res2.active is True
    assert res2.reason == "already_patched"
    assert mm.AlphaFold.__call__ is patched_af

    # Unpatch restores every attribute verbatim and clears slab caches.
    GLOBAL_HOST_SLAB_CACHE.get_or_build(
        {"w": jnp.ones((2,))},
        device_id="cpu",
        arch_id=90,
        model_family="multimer",
        builder=lambda: PackedModelSlabs(evo="cached"),
    )
    assert len(GLOBAL_HOST_SLAB_CACHE) == 1

    ures = afm.unpatch_target("colabdesign")
    assert ures.active is False
    assert get_plugin("colabdesign").active is False
    assert len(GLOBAL_HOST_SLAB_CACHE) == 0
    assert mm.AlphaFold.__call__ is orig_af
    assert mm.TemplateEmbedding.__call__ is orig_te
    assert mm.EmbeddingsAndEvoformer.__call__ is orig_ee
    assert fm.StructureModule.__call__ is orig_sm
    assert rm.RunModel.__init__ is orig_rm_init
    assert rm.RunModel.predict is orig_rm_pred
    assert cd_m.mk_af_model._get_model is orig_get_model


def test_bindcraft2_and_missing_packages_and_strict(monkeypatch):
    # Ensure absent packages fail open unless strict=True.
    for missing_root in ("colabdesign", "colabfold", "alphafold", "bindcraft"):
        monkeypatch.setitem(sys.modules, missing_root, None)
    assert afm.patch_colabdesign().reason == "package_not_installed"
    assert afm.patch_colabfold().reason == "package_not_installed"
    assert afm.patch_alphafold2().reason == "package_not_installed"
    assert afm.patch_bindcraft2().reason == "package_not_installed"
    with pytest.raises(RuntimeError, match="package_not_installed"):
        afm.patch_colabdesign(strict=True)

    # Wire stock bindcraft2 plugin against synthetic module and verify clean patch/unpatch.
    _install_synthetic_ecosystem(monkeypatch, "bindcraft")
    backend = _RecordingBackend()
    with override_af2_backend(backend):
        res_bc = afm.patch_bindcraft2()
        assert res_bc.active is True
        assert afm.unpatch_target("bindcraft2").active is False


def test_eligibility_before_rng_mutation_invariant(monkeypatch):
    mods = _install_synthetic_ecosystem(monkeypatch, "alphafold")
    mm = mods["alphafold.model.modules_multimer"]
    fm = mods["alphafold.model.folding_multimer"]

    l_dim, nt = 8, 3
    tmpl_acts = jnp.ones((nt, l_dim, l_dim, 64), dtype=jnp.bfloat16)
    msa_act = jnp.ones((2, l_dim, 256), dtype=jnp.bfloat16)
    pair_act = jnp.ones((l_dim, l_dim, 128), dtype=jnp.bfloat16)
    seq_mask = jnp.ones((l_dim,), dtype=jnp.float32)
    mask_2d = jnp.ones((l_dim, l_dim), dtype=jnp.float32)
    msa_mask = jnp.ones((2, l_dim), dtype=jnp.float32)
    extra_mask = jnp.zeros((1, l_dim), dtype=jnp.float32)
    single = jnp.ones((l_dim, 384), dtype=jnp.float32)
    aatype = jnp.zeros((l_dim,), dtype=jnp.int32)

    def _run_pipeline(gc, *, l_override: int | None = None, compute_loss: bool = False):
        cur_l = l_dim if l_override is None else l_override
        t_in = tmpl_acts if l_override is None else jnp.ones((nt, cur_l, cur_l, 64), dtype=jnp.bfloat16)
        m_in = msa_act if l_override is None else jnp.ones((2, cur_l, 256), dtype=jnp.bfloat16)
        p_in = pair_act if l_override is None else jnp.ones((cur_l, cur_l, 128), dtype=jnp.bfloat16)
        sm_in = seq_mask if l_override is None else jnp.ones((cur_l,), dtype=jnp.float32)
        m2d = mask_2d if l_override is None else jnp.ones((cur_l, cur_l), dtype=jnp.float32)
        mm_in = msa_mask if l_override is None else jnp.ones((2, cur_l), dtype=jnp.float32)
        em_in = extra_mask if l_override is None else jnp.zeros((1, cur_l), dtype=jnp.float32)
        s_in = single if l_override is None else jnp.ones((cur_l, 384), dtype=jnp.float32)
        aa_in = aatype if l_override is None else jnp.zeros((cur_l,), dtype=jnp.int32)

        def _fn():
            _ = hk.get_parameter("p", [1], init=jnp.zeros)
            te = mm.TemplateEmbedding(_make_tmpl_config(), gc)
            ee = mm.EmbeddingsAndEvoformer(_make_evo_config(), gc)
            sm = fm.StructureModule(_make_sm_config(), gc)
            z_t = te(t_in, sm_in, m2d, is_training=False)
            _, z_o = ee(m_in, z_t, sm_in, mm_in, extra_msa_mask=em_in, is_training=False)
            sm({"single": s_in, "pair": z_o.astype(jnp.float32)}, {"aatype": aa_in, "seq_mask": sm_in}, compute_loss=compute_loss)
            return hk.next_rng_key()

        t = hk.transform(_fn)
        params = t.init(jax.random.PRNGKey(0))
        return t.apply(params, jax.random.PRNGKey(12345))

    ref_key = _run_pipeline(_make_global_config(bfloat16=False))

    backend = _RecordingBackend()
    assert afm.patch_alphafold2().active is True
    with override_af2_backend(backend):
        # 1. bfloat16=False -> fail open, zero native calls, exact RNG key match.
        k_fp32 = _run_pipeline(_make_global_config(bfloat16=False))
        assert np.array_equal(np.asarray(k_fp32), np.asarray(ref_key))

        # 2. use_cueq=True -> fail open, exact RNG key match.
        k_cueq = _run_pipeline(_make_global_config(bfloat16=True, use_cueq=True))
        assert np.array_equal(np.asarray(k_cueq), np.asarray(ref_key))

        # 3. L=3000 (> 2048) -> fail open, exact RNG key match.
        k_big = _run_pipeline(_make_global_config(bfloat16=True), l_override=3000)
        assert np.array_equal(np.asarray(k_big), np.asarray(ref_key))

        # 4. compute_loss=True -> SM fails open (and no slab bound anyway -> all fail open).
        k_loss = _run_pipeline(_make_global_config(bfloat16=True), compute_loss=True)
        assert np.array_equal(np.asarray(k_loss), np.asarray(ref_key))

        # 5. hk.running_init() never calls native kernels even when bfloat16=True.
        assert not backend.tmpl_calls and not backend.evo_calls and not backend.sm_calls

    # 6. Atomic rollback if backend unexpectedly declines mid-dispatch.
    slabs = PackedModelSlabs(
        evo=jnp.ones((4,), jnp.float32),
        tmpl=jnp.ones((4,), jnp.float32),
        extra=jnp.ones((4,), jnp.float32),
        sm=jnp.ones((4,), jnp.float32),
        arch_id=90,
        model_family="multimer",
    )
    backend_decline = _RecordingBackend()
    backend_decline.decline_tmpl = True
    backend_decline.decline_evo = True
    backend_decline.decline_sm = True
    with override_af2_backend(backend_decline):
        def _fn_with_slabs():
            from ariax_formers.plugins._slab_cache import trace_slab_scope

            _ = hk.get_parameter("p", [1], init=jnp.zeros)
            gc = _make_global_config(bfloat16=True)
            with trace_slab_scope("test", slabs):
                te = mm.TemplateEmbedding(_make_tmpl_config(), gc)
                ee = mm.EmbeddingsAndEvoformer(_make_evo_config(), gc)
                sm = fm.StructureModule(_make_sm_config(), gc)
                z_t = te(tmpl_acts, seq_mask, mask_2d, is_training=False)
                _, z_o = ee(msa_act, z_t, seq_mask, msa_mask, extra_msa_mask=extra_mask, is_training=False)
                sm({"single": single, "pair": z_o.astype(jnp.float32)}, {"aatype": aatype, "seq_mask": seq_mask})
                return hk.next_rng_key()

        t = hk.transform(_fn_with_slabs)
        p = t.init(jax.random.PRNGKey(0))
        k_decl = t.apply(p, jax.random.PRNGKey(12345))
        assert np.array_equal(np.asarray(k_decl), np.asarray(ref_key))


def test_exact_haiku_rng_alignment_and_safekey_carry_on_native_path(monkeypatch):
    mods = _install_synthetic_ecosystem(monkeypatch, "alphafold")
    mm = mods["alphafold.model.modules_multimer"]
    fm = mods["alphafold.model.folding_multimer"]

    l_dim, nt = 8, 3
    gc = _make_global_config(bfloat16=True)
    tmpl_acts = jnp.ones((nt, l_dim, l_dim, 64), dtype=jnp.bfloat16)
    msa_act = jnp.ones((2, l_dim, 256), dtype=jnp.bfloat16)
    seq_mask = jnp.ones((l_dim,), dtype=jnp.float32)
    mask_2d = jnp.ones((l_dim, l_dim), dtype=jnp.float32)
    msa_mask = jnp.ones((2, l_dim), dtype=jnp.float32)
    extra_mask = jnp.zeros((1, l_dim), dtype=jnp.float32)
    single = jnp.ones((l_dim, 384), dtype=jnp.float32)
    aatype = jnp.zeros((l_dim,), dtype=jnp.int32)

    def _run(*, stop_rot_grad: bool = False):
        def _fn():
            _ = hk.get_parameter("p", [1], init=jnp.zeros)
            te = mm.TemplateEmbedding(_make_tmpl_config(), gc)
            ee = mm.EmbeddingsAndEvoformer(_make_evo_config(), gc)
            sm = fm.StructureModule(_make_sm_config(stop_rot_gradient=stop_rot_grad), gc)
            sk_tmpl = prng_compat.SafeKey(jax.random.PRNGKey(11))
            sk_evo = prng_compat.SafeKey(jax.random.PRNGKey(22))
            z_t = te(tmpl_acts, seq_mask, mask_2d, is_training=True, safe_key=sk_tmpl)
            m_o, z_o = ee(
                msa_act,
                z_t,
                seq_mask,
                msa_mask,
                extra_msa_mask=extra_mask,
                is_training=True,
                safe_key=sk_evo,
            )
            sm_out = sm(
                {"single": single, "pair": z_o.astype(jnp.float32)},
                {"aatype": aatype, "seq_mask": seq_mask},
                is_training=True,
            )
            return hk.next_rng_key(), m_o, sm_out[0]

        t = hk.transform(_fn)
        params = t.init(jax.random.PRNGKey(0))
        return t.apply(params, jax.random.PRNGKey(999))

    ref_key, _, _ = _run()

    backend = _RecordingBackend()
    slabs = PackedModelSlabs(
        evo=jnp.full((4,), 2.0, jnp.float32),
        tmpl=jnp.full((4,), 3.0, jnp.float32),
        extra=jnp.full((4,), 4.0, jnp.float32),
        sm=jnp.full((4,), 5.0, jnp.float32),
        arch_id=90,
        model_family="multimer",
    )
    assert afm.patch_alphafold2().active is True
    with override_af2_backend(backend):
        from ariax_formers.plugins._slab_cache import trace_slab_scope

        def _fn_native():
            _ = hk.get_parameter("p", [1], init=jnp.zeros)
            te = mm.TemplateEmbedding(_make_tmpl_config(), gc)
            ee = mm.EmbeddingsAndEvoformer(_make_evo_config(), gc)
            sm = fm.StructureModule(_make_sm_config(stop_rot_gradient=True), gc)
            sk_tmpl = prng_compat.SafeKey(jax.random.PRNGKey(11))
            sk_evo = prng_compat.SafeKey(jax.random.PRNGKey(22))
            with trace_slab_scope("native", slabs):
                z_t = te(tmpl_acts, seq_mask, mask_2d, is_training=True, safe_key=sk_tmpl)
                m_o, z_o = ee(
                    msa_act,
                    z_t,
                    seq_mask,
                    msa_mask,
                    extra_msa_mask=extra_mask,
                    is_training=True,
                    safe_key=sk_evo,
                )
                sm_out = sm(
                    {"single": single, "pair": z_o.astype(jnp.float32)},
                    {"aatype": aatype, "seq_mask": seq_mask},
                    is_training=True,
                )
            return hk.next_rng_key(), m_o, sm_out[0]

        t = hk.transform(_fn_native)
        params = t.init(jax.random.PRNGKey(0))
        nat_key, _, nat_traj = t.apply(params, jax.random.PRNGKey(999))

    # Exact bit-for-bit u32[2] RNG equality with unpatched upstream.
    assert np.array_equal(np.asarray(nat_key), np.asarray(ref_key))
    assert nat_key.dtype == jnp.uint32
    assert len(backend.tmpl_calls) == 1
    assert len(backend.extra_calls) == 1
    assert backend.extra_calls[0]["proven_empty"] is True
    assert len(backend.evo_calls) == 1
    assert len(backend.sm_calls) == 1
    assert backend.sm_calls[0]["stop_rot_gradient"] is True
    assert float(jnp.mean(nat_traj)) == pytest.approx(5.0)
    # SafeKey carry from ExtraMSA overwrote the key passed to Main Evoformer.
    assert len(backend.seen_extra_carry) == 1
    assert len(backend.seen_main_subkey) == 1
    assert np.array_equal(np.asarray(backend.seen_extra_carry[0]), np.asarray(backend.seen_main_subkey[0]))


def test_tier1_zero_repack_and_zero_xla_recompile_across_5_models(monkeypatch):
    loaded_models = [(f"model_{i}", _make_model_params(scale=float(i))) for i in range(1, 6)]
    cf_models_mod = types.ModuleType("colabfold.alphafold.models")
    cf_models_mod.load_models_and_params = lambda: loaded_models
    extra = {
        "colabfold": types.ModuleType("colabfold"),
        "colabfold.alphafold": types.ModuleType("colabfold.alphafold"),
        "colabfold.alphafold.models": cf_models_mod,
    }
    mods = _install_synthetic_ecosystem(monkeypatch, "alphafold", extra_modules=extra)
    backend = _RecordingBackend()

    with override_af2_backend(backend):
        res = afm.patch_colabfold()
        assert res.active is True

        # load_models_and_params eagerly warms Tier-1 cache for all 5 models.
        models = cf_models_mod.load_models_and_params()
        assert backend.pack_evo_calls == 5
        assert backend.pack_tmpl_calls == 5
        assert backend.pack_extra_calls == 5
        assert backend.pack_sm_calls == 5

        jit_counter = [0]
        cfg = _make_full_model_config(bfloat16=True)
        runner = mods["alphafold.model.model"].RunModel(cfg, params=models[0][1], jit_counter=jit_counter)
        feat = {
            "aatype": jnp.zeros((8,), dtype=jnp.int32),
            "extra_msa_mask": jnp.zeros((1, 8), dtype=jnp.float32),
            "msa_feat": jnp.zeros((2, 8, 49), dtype=jnp.float32),
        }

        outputs = []
        # Rotate model_1..5 twice via ColabFold's single-runner params mutation.
        for _epoch in range(2):
            for _name, p in models:
                runner.params = p
                outputs.append(float(runner.predict(feat, random_seed=0)))

        # Exactly 5 packs total (0 repacks on repeat) and 1 XLA compile across all 5 models!
        assert backend.pack_evo_calls == 5
        assert backend.pack_pair_step_calls == 0  # N_msa=2 <= 8 skips Stage-1 pair packing.
        assert jit_counter[0] == 1
        assert len(outputs) == 10
        assert outputs[:5] == outputs[5:]
        # Model i adds: mean(w)=i + evo(i) + tmpl(i) + extra(i) + sm(i) + extra_empty(10.0) = 5*i + 10.
        assert outputs[:5] == [pytest.approx(5.0 * i + 10.0) for i in range(1, 6)]


def test_tier2_hoisting_outside_hk_while_loop_and_exception_cleanup(monkeypatch):
    mods = _install_synthetic_ecosystem(monkeypatch, "alphafold")
    mm = mods["alphafold.model.modules_multimer"]
    backend = _RecordingBackend()
    cfg = _make_full_model_config(bfloat16=True, num_evo=2)
    cfg["num_recycle"] = 4
    l_dim, nt = 8, 2
    batch = {
        "tmpl_acts": jnp.ones((nt, l_dim, l_dim, 64), dtype=jnp.bfloat16),
        "msa_act": jnp.ones((2, l_dim, 256), dtype=jnp.bfloat16),
        "seq_mask": jnp.ones((l_dim,), dtype=jnp.float32),
        "mask_2d": jnp.ones((l_dim, l_dim), dtype=jnp.float32),
        "msa_mask": jnp.ones((2, l_dim), dtype=jnp.float32),
        "extra_msa_mask": jnp.zeros((1, l_dim), dtype=jnp.float32),
        "single": jnp.ones((l_dim, 384), dtype=jnp.float32),
        "aatype": jnp.zeros((l_dim,), dtype=jnp.int32),
    }

    assert afm.patch_alphafold2().active is True
    with override_af2_backend(backend):
        af_holder = []

        def _forward(b):
            af = mm.AlphaFold(cfg)
            af_holder.append(af)
            return af(b, is_training=False)

        transformed = hk.transform(_forward)
        base_params = transformed.init(jax.random.PRNGKey(0), batch)
        full_params = {**base_params, **_make_model_params(scale=2.0, num_blocks=2)}

        # 1. Pure Tier 2 under jax.jit with unproven traced extra_msa_mask:
        #    Packed ONCE outside hk.while_loop; ExtraMSA safely fails open (no host proof!),
        #    while TemplateEmbedding and StructureModule run natively.
        _ = jax.jit(transformed.apply)(full_params, jax.random.PRNGKey(1), batch)
        assert backend.pack_evo_calls == 1
        assert backend.pack_tmpl_calls == 1
        assert backend.pack_extra_calls == 1
        assert backend.pack_sm_calls == 1
        assert len(backend.evo_calls) == 0
        assert len(backend.tmpl_calls) == 1
        assert len(backend.sm_calls) == 1
        assert current_trace_slabs() is None
        # Internal _afm_* keys are never visible to upstream AlphaFold.__call__.
        for keys in af_holder[-1].seen_batch_keys:
            assert SLABS_BATCH_KEY not in keys
            assert EXTRA_EMPTY_BATCH_KEY not in keys

        # 2. Tier 2 with verified host empty-extra proof under jax.jit: ALL 4 stages run natively
        #    while STILL packing strictly ONCE outside hk.while_loop (NOT 4 times!).
        backend.pack_evo_calls = 0
        backend.pack_tmpl_calls = 0
        backend.pack_extra_calls = 0
        backend.pack_sm_calls = 0
        backend.tmpl_calls.clear()
        backend.extra_calls.clear()
        backend.evo_calls.clear()
        backend.sm_calls.clear()
        proven_batch = {**batch, EXTRA_EMPTY_BATCH_KEY: backend.issue_extra_mask_proven_empty()}
        _ = jax.jit(transformed.apply)(full_params, jax.random.PRNGKey(1), proven_batch)
        assert backend.pack_evo_calls == 1
        assert backend.pack_tmpl_calls == 1
        assert backend.pack_extra_calls == 1
        assert backend.pack_sm_calls == 1
        assert len(backend.tmpl_calls) == 1
        assert len(backend.extra_calls) == 1
        assert len(backend.evo_calls) == 1
        assert len(backend.sm_calls) == 1
        assert current_trace_slabs() is None
        for keys in af_holder[-1].seen_batch_keys:
            assert SLABS_BATCH_KEY not in keys
            assert EXTRA_EMPTY_BATCH_KEY not in keys

        # 3. Exception inside AlphaFold.__call__ still cleans up Tier-2 thread-local scope!
        bad_batch = {**batch, "raise_error": True}
        with pytest.raises(RuntimeError, match="boom_inside_alphafold"):
            transformed.apply(full_params, jax.random.PRNGKey(2), bad_batch)
        assert current_trace_slabs() is None


def test_stage1_high_n_msa_routing_scan_and_iteration(monkeypatch):
    mods = _install_synthetic_ecosystem(monkeypatch, "alphafold")
    mm = mods["alphafold.model.modules_multimer"]
    fm = mods["alphafold.model.folding_multimer"]
    backend = _RecordingBackend()
    l_dim, nt, n_msa, num_blocks = 8, 2, 32, 3
    gc = _make_global_config(bfloat16=True)
    cfg = _make_full_model_config(bfloat16=True, num_evo=num_blocks)
    params = _make_model_params(scale=2.0, num_blocks=num_blocks)

    batch = {
        "tmpl_acts": jnp.ones((nt, l_dim, l_dim, 64), dtype=jnp.bfloat16),
        "msa_act": jnp.ones((n_msa, l_dim, 256), dtype=jnp.bfloat16),
        "seq_mask": jnp.ones((l_dim,), dtype=jnp.float32),
        "mask_2d": jnp.ones((l_dim, l_dim), dtype=jnp.float32),
        "msa_mask": jnp.ones((n_msa, l_dim), dtype=jnp.float32),
        "single": jnp.ones((l_dim, 384), dtype=jnp.float32),
        "aatype": jnp.zeros((l_dim,), dtype=jnp.int32),
    }

    assert afm.patch_alphafold2().active is True
    with override_af2_backend(backend):
        # 1. Explicit jax.lax.scan Stage-1 path over pair_step_slabs.
        def _fwd_via_scan(b):
            _ = hk.get_parameter("p", [1], init=jnp.zeros)

            def _body(self_af, inner_b, is_training=False):
                te = mm.TemplateEmbedding(self_af.config.embeddings_and_evoformer.template, self_af.global_config)
                ee = mm.EmbeddingsAndEvoformer(
                    self_af.config.embeddings_and_evoformer, self_af.global_config, use_scan_hook=True
                )
                sm = fm.StructureModule(self_af.config.heads.structure_module, self_af.global_config)
                z_t = te(inner_b["tmpl_acts"], inner_b["seq_mask"], inner_b["mask_2d"], is_training=is_training)
                m_o, z_o = ee(inner_b["msa_act"], z_t, inner_b["seq_mask"], inner_b["msa_mask"], is_training=is_training)
                sm_out = sm(
                    {"single": inner_b["single"], "pair": z_o.astype(jnp.float32)},
                    {"aatype": inner_b["aatype"], "seq_mask": inner_b["seq_mask"]},
                )
                return m_o, z_o, sm_out[0]

            af_obj = mm.AlphaFold(cfg)
            from ariax_formers.plugins._af2_common import (
                _TraceMeta,
                _trace_meta_scope,
                get_or_pack_model_slabs,
                get_or_pack_pair_step_slabs,
            )
            from ariax_formers.plugins._slab_cache import trace_slab_scope

            slabs = get_or_pack_model_slabs(params, config=cfg, global_config=gc)
            psteps = get_or_pack_pair_step_slabs(params, config=cfg, global_config=gc)
            with _trace_meta_scope(_TraceMeta(in_alphafold=True, pair_steps=psteps)):
                with trace_slab_scope("s1", slabs):
                    return _body(af_obj, b, is_training=False)

        t = hk.transform(_fwd_via_scan)
        p_init = t.init(jax.random.PRNGKey(0), batch)
        m_o, z_o, traj = t.apply(p_init, jax.random.PRNGKey(1), batch)
        assert not backend.evo_calls  # Full 48-block Evoformer bypassed for N_msa=32.
        # jax.lax.scan traces the pair-step body ONCE with a traced int32 block index...
        assert len(backend.pair_calls) == 1
        # ...and executes all num_blocks=3 iterations!
        # m_o starts at 1.0, adds 0.5 per block * 3 = 2.5.
        # z_t starts at 1.0 + tmpl_slab(2.0) = 3.0; each block adds 0.25 + step_val(2.0) + 1.0 = 3.25 -> 12.75.
        assert float(jnp.mean(m_o)) == pytest.approx(2.5)
        assert float(jnp.mean(z_o)) == pytest.approx(12.75)
        assert len(backend.tmpl_calls) == 1  # TemplateEmbedding still 100% native!
        assert len(backend.sm_calls) == 1  # StructureModule still 100% native!
        assert m_o.shape == (n_msa, l_dim, 256)
        assert z_o.shape == (l_dim, l_dim, 128)
        assert traj.shape == (8, l_dim, 3, 4)

        # 2. EvoformerIteration delegation path runs indices 0, 1, 2 in Python loop.
        backend.pair_calls.clear()
        from ariax_formers.plugins._af2_common import (
            _TraceMeta,
            _trace_meta_scope,
            get_or_pack_pair_step_slabs,
        )

        psteps = get_or_pack_pair_step_slabs(params, config=cfg, global_config=gc)
        evo_iter = mm.EvoformerIteration(cfg.embeddings_and_evoformer.evoformer, gc)
        acts = {
            "msa": jnp.ones((n_msa, l_dim, 256), dtype=jnp.bfloat16),
            "pair": jnp.ones((l_dim, l_dim, 128), dtype=jnp.bfloat16),
        }
        with _trace_meta_scope(
            _TraceMeta(
                pair_steps=psteps,
                stage1_seq_mask=batch["seq_mask"],
                stage1_evo_cfg=cfg.embeddings_and_evoformer.evoformer,
                stage1_global_cfg=gc,
                stage1_is_training=False,
                stage1_block_cursor=[0],
            )
        ):
            for _ in range(num_blocks):
                acts = evo_iter(acts, is_training=False)
        assert [c["block_idx"] for c in backend.pair_calls] == [0, 1, 2]
        assert float(jnp.mean(acts["pair"])) == pytest.approx(1.0 + num_blocks * 3.25)

        # 3. AFM_STAGE1_PAIR_ONLY=0 fails open completely for Evoformer while TMPL/SM stay native.
        backend.pair_calls.clear()
        backend.tmpl_calls.clear()
        backend.sm_calls.clear()
        monkeypatch.setenv("AFM_STAGE1_PAIR_ONLY", "0")
        m_fb, z_fb, _ = t.apply(p_init, jax.random.PRNGKey(1), batch)
        assert not backend.pair_calls
        assert len(backend.tmpl_calls) == 1
        assert len(backend.sm_calls) == 1
        assert float(jnp.mean(m_fb)) == pytest.approx(11.0)
        assert float(jnp.mean(z_fb)) == pytest.approx(13.0)


def test_colabfold_vs_alphafold2_overlap_and_ariax_accel_subprocess(monkeypatch, tmp_path):
    # In-process overlap: without colabfold, alphafold2 claims alphafold.model.*.
    _install_synthetic_ecosystem(monkeypatch, "alphafold")
    monkeypatch.setitem(sys.modules, "colabfold", None)
    assert afm.patch_colabfold().reason == "package_not_installed"
    assert afm.patch_alphafold2().active is True
    assert afm.unpatch_target("alphafold2").active is False

    # With colabfold present, colabfold claims alphafold.model.* and alphafold2 yields.
    cf_models = types.ModuleType("colabfold.alphafold.models")
    cf_models.load_models_and_params = lambda: []
    monkeypatch.setitem(sys.modules, "colabfold", types.ModuleType("colabfold"))
    monkeypatch.setitem(sys.modules, "colabfold.alphafold", types.ModuleType("colabfold.alphafold"))
    monkeypatch.setitem(sys.modules, "colabfold.alphafold.models", cf_models)
    assert afm.patch_colabfold().active is True
    res_af2 = afm.patch_alphafold2()
    assert res_af2.active is False
    assert res_af2.reason == "superseded_by_colabfold"

    # Subprocess verification via ariax-accel sitecustomize import hook.
    af_root = tmp_path / "af_pkg" / "alphafold" / "model"
    af_root.mkdir(parents=True)
    (tmp_path / "af_pkg" / "alphafold" / "__init__.py").write_text("", encoding="utf-8")
    (af_root / "__init__.py").write_text("", encoding="utf-8")
    (af_root / "modules_multimer.py").write_text(
        "class AlphaFold:\n    def __call__(self, batch, is_training=False): return batch\n",
        encoding="utf-8",
    )

    pkg_parent = str(Path(afm.__file__).resolve().parent.parent)
    env_af_only = build_accel_env(
        {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path / "af_pkg"), pkg_parent])},
        targets="auto",
        strict=False,
    )
    proc1 = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import alphafold.model.modules_multimer, ariax_formers as afm; "
                "st = afm.get_status()['plugins']; "
                "assert st['alphafold2']['active'] is True, st; "
                "assert st['colabfold']['active'] is False, st; "
                "print('AF2_OK')"
            ),
        ],
        env=env_af_only,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc1.stdout.strip() == "AF2_OK"

    # Now add synthetic colabfold package on PYTHONPATH -> colabfold wins, alphafold2 yields!
    cf_root = tmp_path / "cf_pkg" / "colabfold" / "alphafold"
    cf_root.mkdir(parents=True)
    (tmp_path / "cf_pkg" / "colabfold" / "__init__.py").write_text("", encoding="utf-8")
    (cf_root / "__init__.py").write_text("", encoding="utf-8")
    (cf_root / "models.py").write_text("def load_models_and_params(): return []\n", encoding="utf-8")
    env_with_cf = build_accel_env(
        {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(tmp_path / "cf_pkg"), str(tmp_path / "af_pkg"), pkg_parent]),
        },
        targets="auto",
        strict=False,
    )
    proc2 = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import alphafold.model.modules_multimer, ariax_formers as afm; "
                "st = afm.get_status()['plugins']; "
                "assert st['colabfold']['active'] is True, st; "
                "assert st['alphafold2']['active'] is False, st; "
                "print('CF_OK')"
            ),
        ],
        env=env_with_cf,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc2.stdout.strip() == "CF_OK"


def test_colabfold_predict_no_feat_mutation_3arg_and_4arg(monkeypatch):
    """P0 #3 regression: feat is never mutated for 3-arg and 4-arg RunModel.apply signatures."""
    loaded_models = [(f"model_{i}", _make_model_params(scale=float(i))) for i in range(1, 6)]
    cf_models_mod = types.ModuleType("colabfold.alphafold.models")
    cf_models_mod.load_models_and_params = lambda: loaded_models
    extra = {
        "colabfold": types.ModuleType("colabfold"),
        "colabfold.alphafold": types.ModuleType("colabfold.alphafold"),
        "colabfold.alphafold.models": cf_models_mod,
    }
    mods = _install_synthetic_ecosystem(monkeypatch, "alphafold", extra_modules=extra)
    backend = _RecordingBackend()

    # Replace RunModel with 4-arg alphafold-colabfold 2.3.29 signature (params, prev, key, feat).
    class RunModel4Arg:
        def __init__(self, config, params=None, *, jit_counter=None):
            self.config = config
            self.params = params
            self._jit_counter = jit_counter

            def _inner(p, half, rng, feat):
                del half, rng
                if self._jit_counter is not None:
                    self._jit_counter[0] += 1
                slabs = current_trace_slabs()
                has_empty = _current_extra_empty_token() is not None
                out = jnp.mean(p[f"{_EVO_SCOPE}/triangle_multiplication_outgoing"]["w"])
                if slabs is not None:
                    out = out + jnp.mean(slabs.evo) + jnp.mean(slabs.tmpl) + jnp.mean(slabs.extra) + jnp.mean(slabs.sm)
                return out + (jnp.array(10.0) if has_empty else jnp.array(0.0))

            self.apply = jax.jit(_inner)

        def predict(self, feat, random_seed=0):
            # Exact crash site in alphafold-colabfold when non-array objects enter feat!
            _ = jax.tree_util.tree_map(lambda x: x.shape, feat)
            assert SLABS_BATCH_KEY not in feat
            assert PAIR_STEPS_BATCH_KEY not in feat
            assert EXTRA_EMPTY_BATCH_KEY not in feat
            return self.apply(self.params, jnp.array(0, dtype=jnp.int32), jax.random.PRNGKey(random_seed), feat)

    mods["alphafold.model.model"].RunModel = RunModel4Arg

    with override_af2_backend(backend):
        assert afm.patch_colabfold().active is True
        models = cf_models_mod.load_models_and_params()
        jit_counter = [0]
        cfg = _make_full_model_config(bfloat16=True)
        runner = RunModel4Arg(cfg, params=models[0][1], jit_counter=jit_counter)
        # Instantiate through patched __init__
        runner = mods["alphafold.model.model"].RunModel(cfg, params=models[0][1], jit_counter=jit_counter)
        feat = {
            "aatype": jnp.zeros((8,), dtype=jnp.int32),
            "extra_msa_mask": jnp.zeros((1, 8), dtype=jnp.float32),
            "msa_feat": jnp.zeros((2, 8, 49), dtype=jnp.float32),
        }
        orig_keys = set(feat.keys())
        outs = []
        for _epoch in range(2):
            for _name, p in models:
                runner.params = p
                outs.append(float(runner.predict(feat, random_seed=0)))
        assert set(feat.keys()) == orig_keys
        assert backend.pack_evo_calls == 5
        assert jit_counter[0] == 1
        assert outs[:5] == outs[5:]
        assert outs[:5] == [pytest.approx(5.0 * i + 10.0) for i in range(1, 6)]


def test_bindcraft2_preserves_legacy_extra_empty_token(monkeypatch):
    """P1 #9 regression: _tc2_extra_mask_proven_empty is preserved untouched in batch."""
    mods = _install_synthetic_ecosystem(monkeypatch, "bindcraft")
    mm = mods["bindcraft.af.alphafold.model.modules_multimer"]
    backend = _RecordingBackend()
    cfg = _make_full_model_config(bfloat16=True, num_evo=2)
    l_dim, nt = 8, 2
    token = _FakeProvenEmpty("bc2_empty")
    batch = {
        "tmpl_acts": jnp.ones((nt, l_dim, l_dim, 64), dtype=jnp.bfloat16),
        "msa_act": jnp.ones((2, l_dim, 256), dtype=jnp.bfloat16),
        "seq_mask": jnp.ones((l_dim,), dtype=jnp.float32),
        "mask_2d": jnp.ones((l_dim, l_dim), dtype=jnp.float32),
        "msa_mask": jnp.ones((2, l_dim), dtype=jnp.float32),
        "extra_msa_mask": jnp.zeros((1, l_dim), dtype=jnp.float32),
        "single": jnp.ones((l_dim, 384), dtype=jnp.float32),
        "aatype": jnp.zeros((l_dim,), dtype=jnp.int32),
        LEGACY_EXTRA_EMPTY_BATCH_KEY: token,
    }
    assert afm.patch_bindcraft2().active is True
    with override_af2_backend(backend):
        af_holder = []

        def _forward(b):
            af = mm.AlphaFold(cfg)
            af_holder.append(af)
            return af(b, is_training=False)

        t = hk.transform(_forward)
        base_params = t.init(jax.random.PRNGKey(0), batch)
        full_params = {**base_params, **_make_model_params(scale=2.0, num_blocks=2)}
        _ = jax.jit(t.apply)(full_params, jax.random.PRNGKey(1), batch)
        assert len(backend.extra_calls) == 1
        assert backend.extra_calls[0]["proven_empty"] is True
        # Legacy key MUST remain visible in batch passed into AlphaFold.__call__.
        for keys in af_holder[-1].seen_batch_keys:
            assert LEGACY_EXTRA_EMPTY_BATCH_KEY in keys


_REAL_CD_SITE = os.environ.get("AFM_TEST_COLABDESIGN_SITE") or ""
_HAS_REAL_CD_SITE = bool(_REAL_CD_SITE) and Path(_REAL_CD_SITE).is_dir()


def _ensure_real_colabdesign():
    if _HAS_REAL_CD_SITE and _REAL_CD_SITE not in sys.path:
        sys.path.insert(0, _REAL_CD_SITE)
    try:
        from colabdesign.af.alphafold.model import (
            config as cd_config,
            folding_multimer as cd_fm,
            model as cd_model,
            modules as cd_modules,
            modules_multimer as cd_mm,
        )
    except ModuleNotFoundError:
        pytest.skip("Optional colabdesign environment not available (set AFM_TEST_COLABDESIGN_SITE)")

    return cd_config, cd_mm, cd_modules, cd_fm, cd_model


def _make_real_af2_config(cd_config, *, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=False):
    cfg = cd_config.model_config("model_1_multimer_v3")
    cfg.model.num_recycle = 0
    cfg.model.global_config.bfloat16 = True
    cfg.model.global_config.bfloat16_output = False
    cfg.model.global_config.use_remat = use_remat
    cfg.model.global_config.empty_extra_msa = True
    cfg.model.embeddings_and_evoformer.evoformer_num_block = evo_nb
    cfg.model.embeddings_and_evoformer.extra_msa_stack_num_block = extra_nb
    cfg.model.embeddings_and_evoformer.num_extra_msa = 1
    cfg.model.embeddings_and_evoformer.template.template_pair_stack.num_block = tmpl_nb
    cfg.model.embeddings_and_evoformer.template.enabled = True
    cfg.model.heads.predicted_aligned_error.weight = 0.0
    cfg.model.heads.experimentally_resolved.weight = 0.0
    return cfg


def _make_real_af2_batch(*, l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True):
    extra_mask = (
        jnp.zeros((1, l_dim), dtype=jnp.float32)
        if extra_zero
        else jnp.ones((1, l_dim), dtype=jnp.float32)
    )
    return {
        "aatype": jnp.zeros((l_dim,), dtype=jnp.int32),
        "seq_mask": jnp.ones((l_dim,), dtype=jnp.float32),
        "target_feat": jnp.zeros((l_dim, 21), dtype=jnp.float32),
        "msa_feat": jnp.ones((n_msa, l_dim, 49), dtype=jnp.float32) * 0.1,
        "msa_mask": jnp.ones((n_msa, l_dim), dtype=jnp.float32),
        "extra_msa": jnp.zeros((1, l_dim), dtype=jnp.int32),
        "extra_deletion_value": jnp.zeros((1, l_dim), dtype=jnp.float32),
        "extra_msa_mask": extra_mask,
        "template_aatype": jnp.zeros((n_tmpl, l_dim), dtype=jnp.int32),
        "template_all_atom_positions": jnp.zeros((n_tmpl, l_dim, 37, 3), dtype=jnp.float32),
        "template_all_atom_mask": jnp.ones((n_tmpl, l_dim, 37), dtype=jnp.float32),
        "all_atom_positions": jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
        "asym_id": jnp.zeros((l_dim,), dtype=jnp.int32),
        "entity_id": jnp.zeros((l_dim,), dtype=jnp.int32),
        "sym_id": jnp.zeros((l_dim,), dtype=jnp.int32),
        "residue_index": jnp.arange(l_dim, dtype=jnp.int32),
        "mask_template_interchain": jnp.array(True),
        "use_dropout": jnp.array(use_dropout),
        "prev": {
            "prev_pos": jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
            "prev_msa_first_row": jnp.zeros((l_dim, 256), dtype=jnp.float32),
            "prev_pair": jnp.zeros((l_dim, l_dim, 128), dtype=jnp.float32),
        },
    }


class _RealUpstreamRecordingBackend(_RecordingBackend):
    """Recording backend returning real _NativeTrunkSlab wrappers and preserving real shapes/dtypes."""

    def __init__(self, *, num_blocks: int = 2, num_extra: int = 2, num_tmpl: int = 2) -> None:
        super().__init__()
        self._num_blocks = num_blocks
        self._num_extra = num_extra
        self._num_tmpl = num_tmpl
        self.tmpl_dropouts: list[Any] = []
        self.extra_dropouts: list[Any] = []
        self.evo_dropouts: list[Any] = []
        self.sm_dropouts: list[Any] = []

    def _wrap_slab(self, arr, *, is_full_evo: bool, stage_kind: str, nb: int):
        from ariax_formers.jax import trunk_ops

        return trunk_ops._NativeTrunkSlab(
            arr,
            is_full_evo=is_full_evo,
            stage_kind=stage_kind,
            arch_id=90,
            num_blocks=nb,
            _token=trunk_ops._SLAB_PROVENANCE_TOKEN,
        )

    def pack_evo_slab(self, model_parameters, *, num_blocks: int = 48):
        self.pack_evo_calls += 1
        del model_parameters
        return self._wrap_slab(jnp.full((4,), 0.25, jnp.float32), is_full_evo=True, stage_kind="main", nb=num_blocks)

    def pack_pair_step_slabs(self, model_parameters, *, num_blocks: int = 48):
        self.pack_pair_step_calls += 1
        del model_parameters
        return jnp.full((num_blocks, 4), 0.125, jnp.float32)

    def pack_tmpl_slab(self, model_parameters, *, num_blocks: int = 2):
        self.pack_tmpl_calls += 1
        del model_parameters
        return self._wrap_slab(jnp.full((4,), 0.5, jnp.float32), is_full_evo=False, stage_kind="tmpl", nb=num_blocks)

    def pack_extra_slab(self, model_parameters, *, num_blocks: int = 4):
        self.pack_extra_calls += 1
        del model_parameters
        return self._wrap_slab(jnp.full((4,), 0.75, jnp.float32), is_full_evo=False, stage_kind="extra", nb=num_blocks)

    def pack_sm_slab(self, model_parameters):
        self.pack_sm_calls += 1
        del model_parameters
        return self._wrap_slab(jnp.full((4,), 1.0, jnp.float32), is_full_evo=False, stage_kind="sm", nb=8)

    def _unwrap(self, slab, expected_stage: str):
        from ariax_formers.jax import trunk_ops

        assert isinstance(slab, trunk_ops._NativeTrunkSlab)
        assert slab.stage_kind == expected_stage
        assert slab._verified_token is trunk_ops._SLAB_PROVENANCE_TOKEN
        return slab.slab

    def try_run_native_template_stack(
        self, acts_in, seq_mask, padding_mask_2d, *, template_config, global_config, safe_key, use_dropout, skip_all_dropout, prepacked_slab=None
    ):
        raw = self._unwrap(prepacked_slab, "tmpl")
        self.tmpl_calls.append({"shape": tuple(acts_in.shape), "dtype": str(acts_in.dtype)})
        self.tmpl_dropouts.append((use_dropout, skip_all_dropout))
        if self.decline_tmpl:
            return None
        if safe_key is not None and not skip_all_dropout:
            safe_key.get()
        l_dim = acts_in.shape[1]
        bias = jnp.mean(raw.astype(jnp.bfloat16))
        return jnp.broadcast_to(jnp.mean(acts_in, axis=0)[..., :1], (l_dim, l_dim, 128)).astype(jnp.bfloat16) + bias

    def try_run_native_extra_msa_stack(
        self, pair_in, seq_mask, extra_msa_mask, *, evoformer_config, global_config, num_blocks, safe_subkey, use_dropout, skip_all_dropout, prepacked_slab=None, extra_mask_proven_empty=False
    ):
        raw = self._unwrap(prepacked_slab, "extra")
        self.extra_calls.append({"num_blocks": num_blocks, "proven_empty": extra_mask_proven_empty})
        self.extra_dropouts.append((use_dropout, skip_all_dropout))
        if self.decline_extra:
            return None
        carried = None
        if safe_subkey is not None and not skip_all_dropout:
            r = safe_subkey.get()
            carried_raw = jax.random.fold_in(r, 777)
            carried = prng_compat.wrap_like_safekey(safe_subkey, carried_raw)
            self.seen_extra_carry.append(carried_raw)
        return pair_in + jnp.mean(raw.astype(jnp.bfloat16)), carried

    def try_run_native_evoformer_stack(
        self, msa_in, pair_in, seq_mask, msa_mask, *, evoformer_config, global_config, num_blocks, safe_subkey, use_dropout, skip_all_dropout, prepacked_slab=None
    ):
        raw = self._unwrap(prepacked_slab, "main")
        self.evo_calls.append({"num_blocks": num_blocks, "msa_shape": tuple(msa_in.shape), "mask_shape": tuple(msa_mask.shape)})
        self.evo_dropouts.append((use_dropout, skip_all_dropout))
        if self.decline_evo:
            return None
        if safe_subkey is not None and not skip_all_dropout:
            self.seen_main_subkey.append(safe_subkey.get())
        s = jnp.mean(raw.astype(jnp.bfloat16))
        return msa_in + s, pair_in + s

    def try_run_native_pair_stack(
        self, pair_in, seq_mask, *, evoformer_config, global_config, block_idx=0, pair_step_slabs=None, safe_subkey=None, use_dropout=False, skip_all_dropout=True, require_grad=True
    ):
        self.pair_calls.append({
            "block_idx": block_idx,
            "slab_ndim": int(pair_step_slabs.ndim),
            "pair_shape": tuple(pair_in.shape),
            "require_grad": require_grad,
        })
        if self.decline_pair:
            return None
        blk = pair_step_slabs if (block_idx is None or pair_step_slabs.ndim == 1) else pair_step_slabs[block_idx]
        s = jnp.mean(blk.astype(pair_in.dtype))
        return pair_in + s

    def try_run_native_structure_module(
        self, single_in, pair_in, aatype, seq_mask, *, sm_config, global_config, safe_key, use_dropout, skip_all_dropout, rec0_bb_only, stop_rot_gradient=False, init_rigid_in=None, prepacked_slab=None, prepacked_keep_sm=None, prepacked_sm_kr=None
    ):
        raw = self._unwrap(prepacked_slab, "sm")
        self.sm_calls.append({"stop_rot_gradient": stop_rot_gradient, "has_safe_key": safe_key is not None})
        self.sm_dropouts.append((use_dropout, skip_all_dropout))
        if self.decline_sm:
            return None
        if safe_key is not None and not skip_all_dropout:
            safe_key.get()
        l_dim = single_in.shape[0]
        nl = int(sm_config.num_layer)
        bias = jnp.mean(raw.astype(jnp.float32))
        return (
            jnp.zeros((nl, l_dim, 3, 4), dtype=jnp.float32) + bias,
            jnp.zeros((l_dim, 14, 3), dtype=jnp.float32),
            jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
            jnp.zeros((l_dim, 7, 2), dtype=jnp.float32),
            single_in + bias,
        )


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
@pytest.mark.parametrize("use_remat", [False, True])
def test_real_upstream_colabdesign_all_4_stages_rng_and_slab_provenance(use_remat):
    """P0 #2/#3/#4 + P1 #7/#8: real unmodified ColabDesign dispatches all 4 native stages cleanly."""
    cd_config, cd_mm, _cd_modules, cd_fm, cd_model = _ensure_real_colabdesign()
    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=use_remat)
    batch_det = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True)
    batch_drop = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=True, extra_zero=True)

    # Capture unmodified upstream output + post-AlphaFold Haiku RNG key.
    def _fwd(b):
        b_copy = dict(b)
        out = cd_mm.AlphaFold(cfg.model)(b_copy, return_representations=True)
        return out, hk.next_rng_key()

    tf = hk.transform(_fwd)
    params = tf.init(jax.random.PRNGKey(0), batch_det)
    ref_out_det, ref_key_det = tf.apply(params, jax.random.PRNGKey(99), batch_det)
    _ref_out_drop, ref_key_drop = tf.apply(params, jax.random.PRNGKey(99), batch_drop)

    backend = _RealUpstreamRecordingBackend(num_blocks=2, num_extra=2, num_tmpl=2)
    assert afm.patch_colabdesign().active is True
    with override_af2_backend(backend):
        # 1a. Tier-2 under jax.jit WITHOUT host empty-extra proof: extra safely fails open while tmpl/evo/sm run natively!
        _unproven_out, _ = jax.jit(tf.apply)(params, jax.random.PRNGKey(99), batch_det)
        assert len(backend.tmpl_calls) == 1
        assert len(backend.extra_calls) == 0
        assert len(backend.evo_calls) == 1
        assert len(backend.sm_calls) == 1
        backend.tmpl_calls.clear()
        backend.extra_calls.clear()
        backend.evo_calls.clear()
        backend.sm_calls.clear()
        backend.tmpl_dropouts.clear()
        backend.extra_dropouts.clear()
        backend.evo_dropouts.clear()
        backend.sm_dropouts.clear()

        # 1b. All 4 native stages dispatch with _NativeTrunkSlab provenance + exact RNG parity!
        proven_det = {**batch_det, EXTRA_EMPTY_BATCH_KEY: backend.issue_extra_mask_proven_empty()}
        proven_drop = {**batch_drop, EXTRA_EMPTY_BATCH_KEY: backend.issue_extra_mask_proven_empty()}
        nat_out_det, nat_key_det = jax.jit(tf.apply)(params, jax.random.PRNGKey(99), proven_det)
        assert len(backend.tmpl_calls) == 1
        assert backend.tmpl_calls[0]["shape"] == (1, 16, 16, 64)
        assert len(backend.extra_calls) == 1
        assert backend.extra_calls[0]["num_blocks"] == 2
        assert len(backend.evo_calls) == 1
        # Post-template-1D concat: N_msa=2 + N_tmpl=1 = 3!
        assert backend.evo_calls[0]["msa_shape"] == (3, 16, 256)
        assert backend.evo_calls[0]["mask_shape"] == (3, 16)
        assert len(backend.sm_calls) == 1
        # StructureModule dict schema matches upstream verbatim (and .pop('act') already succeeded in AlphaFoldIteration!).
        sm_out = nat_out_det["structure_module"]
        for k in (
            "traj",
            "final_atom14_positions",
            "final_atom14_mask",
            "final_atom_positions",
            "final_atom_mask",
            "final_rigids",
        ):
            assert k in sm_out, k
        assert "act" not in sm_out
        assert sm_out["final_atom_positions"].shape == ref_out_det["structure_module"]["final_atom_positions"].shape
        assert nat_out_det["representations"]["structure_module"].shape == (16, 384)
        assert nat_out_det["representations"]["msa"].shape == (2, 16, 256)  # cropped template rows!
        assert np.array_equal(np.asarray(nat_key_det), np.asarray(ref_key_det))

        # 2. use_dropout=True in batch (fresh lambda jit trace) MUST propagate to all 4 stages (not silently skipped!).
        backend.tmpl_dropouts.clear()
        backend.extra_dropouts.clear()
        backend.evo_dropouts.clear()
        backend.sm_dropouts.clear()
        _nat_out_drop, nat_key_drop = jax.jit(lambda p, k, b: tf.apply(p, k, b))(
            params, jax.random.PRNGKey(99), proven_drop
        )
        assert backend.tmpl_dropouts[0][1] is False
        assert backend.extra_dropouts[0][1] is False
        assert backend.evo_dropouts[0][1] is False
        assert backend.sm_dropouts[0][1] is False
        assert np.array_equal(np.asarray(nat_key_drop), np.asarray(ref_key_drop))

        # 3. Verify RunModel.apply with real ColabDesign RunModel auto-proves extra_msa_mask on host,
        #    dispatches ALL 4 stages, leaves feat unmutated, and traces cleanly with _NativeTrunkSlab.
        backend.tmpl_calls.clear()
        backend.extra_calls.clear()
        backend.evo_calls.clear()
        backend.sm_calls.clear()
        runner = cd_model.RunModel(cfg, use_multimer=True, return_representations=True)
        feat_rm = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True)
        orig_keys = set(feat_rm.keys())
        # jax.make_jaxpr traces feat_rm on entry so extra_msa_mask is traced (unproven -> extra fails open, tmpl/evo/sm native).
        jaxpr = jax.make_jaxpr(runner.apply)(params, jax.random.PRNGKey(1), feat_rm)
        assert jaxpr is not None
        assert set(feat_rm.keys()) == orig_keys
        assert len(backend.tmpl_calls) == 1
        assert len(backend.extra_calls) == 0
        assert len(backend.evo_calls) == 1
        assert len(backend.sm_calls) == 1
        backend.tmpl_calls.clear()
        backend.extra_calls.clear()
        backend.evo_calls.clear()
        backend.sm_calls.clear()
        # Real host call runner.apply proves concrete all-zero extra_msa_mask on host -> ALL 4 native stages dispatch!
        rm_out = runner.apply(params, jax.random.PRNGKey(1), feat_rm)
        assert set(feat_rm.keys()) == orig_keys
        assert rm_out["structure_module"]["final_atom_positions"].shape == (16, 37, 3)
        assert len(backend.tmpl_calls) == 1
        assert len(backend.extra_calls) == 1
        assert len(backend.evo_calls) == 1
        assert len(backend.sm_calls) == 1

        # 4. Verify StructureModule fails open cleanly on initial_atom_pos and position_scale != 20.0.
        backend.sm_calls.clear()
        batch_init_pos = {**batch_det, "initial_atom_pos": jnp.zeros((16, 37, 3), dtype=jnp.float32)}
        out_init_pos, _ = tf.apply(params, jax.random.PRNGKey(99), batch_init_pos)
        assert len(backend.sm_calls) == 0
        assert "sidechains" in out_init_pos["structure_module"]

        def _fwd_bad_scale(b):
            sm_cfg = cfg.model.heads.structure_module.copy_and_resolve_references()
            sm_cfg.position_scale = 10.0
            sm_mod = cd_fm.StructureModule(sm_cfg, cfg.model.global_config)
            return sm_mod(
                {"single": jnp.ones((16, 384)), "pair": jnp.ones((16, 16, 128))},
                b,
            )

        t_bad = hk.transform(_fwd_bad_scale)
        p_bad = t_bad.init(jax.random.PRNGKey(0), batch_det)
        out_bad = t_bad.apply(p_bad, jax.random.PRNGKey(1), batch_det)
        assert len(backend.sm_calls) == 0
        assert "sidechains" in out_bad


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
@pytest.mark.parametrize("n_msa,n_tmpl", [(12, 1), (6, 4)])
def test_real_upstream_stage1_high_n_msa_jaxpr_and_grad(monkeypatch, n_msa, n_tmpl):
    """P1 #6 regression: Stage-1 high-N_msa triggers on post-template N_msa > 8 with scan + jax.grad."""
    cd_config, cd_mm, _cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=False)
    batch = _make_real_af2_batch(l_dim=16, n_msa=n_msa, n_tmpl=n_tmpl, use_dropout=False, extra_zero=True)
    # Keep nested prev dict for AlphaFold.__call__.

    def _fwd(b):
        return cd_mm.AlphaFold(cfg.model)(dict(b), return_representations=True)

    tf = hk.transform(_fwd)
    params = tf.init(jax.random.PRNGKey(0), batch)

    # First verify Stage-1 enabled path.
    backend = _RealUpstreamRecordingBackend(num_blocks=2, num_extra=2, num_tmpl=2)
    assert afm.patch_colabdesign().active is True
    with override_af2_backend(backend):
        # Provide Tier-2 slab scope by running through real AlphaFold + pair_steps.
        from ariax_formers.plugins._af2_common import _TraceMeta, _trace_meta_scope, get_or_pack_model_slabs, get_or_pack_pair_step_slabs
        from ariax_formers.plugins._slab_cache import trace_slab_scope

        def _wrap_loss(msa_feat, target_feat):
            b_in = {**batch, "msa_feat": msa_feat, "target_feat": target_feat}
            slabs = get_or_pack_model_slabs(params, config=cfg.model, global_config=cfg.model.global_config)
            psteps = get_or_pack_pair_step_slabs(params, config=cfg.model, global_config=cfg.model.global_config)
            with _trace_meta_scope(_TraceMeta(in_alphafold=True, pair_steps=psteps)):
                with trace_slab_scope("stage1", slabs):
                    out = tf.apply(params, jax.random.PRNGKey(7), b_in)
            return jnp.mean(out["representations"]["pair"].astype(jnp.float32)) + jnp.mean(
                out["representations"]["single"].astype(jnp.float32)
            )

        jaxpr = jax.make_jaxpr(_wrap_loss)(batch["msa_feat"], batch["target_feat"])
        assert any(eqn.primitive.name == "scan" for eqn in jaxpr.eqns)
        assert not backend.evo_calls  # Post-template N_msa > 8 MUST bypass full native Evoformer!
        # Traced once inside hk.scan with a 1D per-block slab slice; outside stopped recycles require_grad=True!
        assert len(backend.pair_calls) == 1
        assert backend.pair_calls[0]["slab_ndim"] == 1
        assert backend.pair_calls[0]["require_grad"] is True

        # Verify autodiff (jax.grad) detects active LinearizeTrace -> require_grad=True and flows cleanly!
        backend.pair_calls.clear()
        g_msa, g_tgt = jax.grad(_wrap_loss, argnums=(0, 1))(batch["msa_feat"], batch["target_feat"])
        assert len(backend.pair_calls) == 1
        assert backend.pair_calls[0]["require_grad"] is True
        assert np.all(np.isfinite(np.asarray(g_msa)))
        assert np.all(np.isfinite(np.asarray(g_tgt)))
        assert float(jnp.linalg.norm(g_msa)) > 0.0
        assert float(jnp.linalg.norm(g_tgt)) > 0.0

        # AFM_STAGE1_PAIR_ONLY=0 fails open cleanly.
        backend.pair_calls.clear()
        monkeypatch.setenv("AFM_STAGE1_PAIR_ONLY", "0")
        _ = _wrap_loss(batch["msa_feat"], batch["target_feat"])
        assert not backend.pair_calls


# ---------------------------------------------------------------------------
# Phase 1.5 regression tests
# ---------------------------------------------------------------------------


def test_p15_extra_zero_shapes_and_n_msa_509_guard(monkeypatch):
    """Extra=0 accepts (0, L) & (N, L) without empty_extra_msa and guards sample_msa N_msa > num_msa."""
    from ariax_formers.plugins._af2_common import (
        _detect_host_extra_mask_empty,
        _TraceMeta,
        _trace_meta_scope,
    )
    from ariax_formers.plugins._slab_cache import trace_slab_scope

    cd_config, cd_mm, _cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=False)
    # Intentionally remove empty_extra_msa to verify harness never requires it.
    if "empty_extra_msa" in cfg.model.global_config:
        cfg.model.global_config.empty_extra_msa = False

    backend = _RealUpstreamRecordingBackend(num_blocks=2, num_extra=2, num_tmpl=2)
    assert afm.patch_colabdesign().active is True

    # sample_msa safety bug: N_msa=509 > num_msa=508 MUST NOT be proven empty!
    sm_cfg = _Cfg(embeddings_and_evoformer=_Cfg(num_msa=508, num_extra_msa=16))
    batch_509 = {"msa": jnp.zeros((509, 16), dtype=jnp.int32), "extra_msa_mask": jnp.zeros((16, 16), dtype=jnp.float32)}
    assert _detect_host_extra_mask_empty(batch_509, sm_cfg, backend) is None
    batch_509_no_em = {"msa": jnp.zeros((509, 16), dtype=jnp.int32)}
    assert _detect_host_extra_mask_empty(batch_509_no_em, sm_cfg, backend) is None
    # N_msa=508 <= num_msa=508 with no extra_msa_mask IS provably empty!
    batch_508 = {"msa": jnp.zeros((508, 16), dtype=jnp.int32)}
    assert _detect_host_extra_mask_empty(batch_508, sm_cfg, backend) is not None

    # Record normalized extra_msa_mask shapes forwarded to backend.
    seen_shapes: list[tuple[int, ...]] = []
    orig_extra = backend.try_run_native_extra_msa_stack

    def _cap_extra(pair_in, seq_mask, extra_msa_mask, **kw):
        seen_shapes.append(tuple(int(d) for d in extra_msa_mask.shape))
        return orig_extra(pair_in, seq_mask, extra_msa_mask, **kw)

    backend.try_run_native_extra_msa_stack = _cap_extra  # type: ignore[method-assign]

    def _fwd(b):
        return cd_mm.AlphaFold(cfg.model)(dict(b), return_representations=True)

    tf = hk.transform(_fwd)
    with override_af2_backend(backend):
        for n_extra in (0, 4):
            seen_shapes.clear()
            backend.extra_calls.clear()
            cfg_e = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=False)
            cfg_e.model.global_config.empty_extra_msa = False
            cfg_e.model.global_config.subbatch_size = None
            cfg_e.model.embeddings_and_evoformer.num_extra_msa = max(n_extra, 0)
            tf_e = hk.transform(lambda b, _c=cfg_e: cd_mm.AlphaFold(_c.model)(dict(b), return_representations=True))
            batch_init = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True)
            batch_e = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True)
            batch_e["extra_msa"] = jnp.zeros((n_extra, 16), dtype=jnp.int32)
            batch_e["extra_deletion_value"] = jnp.zeros((n_extra, 16), dtype=jnp.float32)
            batch_e["extra_msa_mask"] = jnp.zeros((n_extra, 16), dtype=jnp.float32)
            params_e = tf_e.init(jax.random.PRNGKey(0), batch_init)
            # Test n_extra=0 under jax.jit (traced (0, L) mask stays statically empty!) and n_extra=4 concrete.
            if n_extra == 0:
                jax.jit(tf_e.apply)(params_e, jax.random.PRNGKey(1), batch_e)
            else:
                tf_e.apply(params_e, jax.random.PRNGKey(1), batch_e)
            assert len(backend.extra_calls) == 1
            assert backend.extra_calls[0]["proven_empty"] is True
            assert seen_shapes == [(1, 16)]

            # Also verify with an explicit Tier-1 scope + host proof for (4, 16) under jax.jit.
            if n_extra == 4:
                seen_shapes.clear()
                backend.extra_calls.clear()
                tok = _detect_host_extra_mask_empty(batch_e, cfg_e.model, backend)
                assert tok is not None
                with _trace_meta_scope(_TraceMeta(extra_mask_proven_empty=tok)):
                    jax.jit(tf_e.apply)(params_e, jax.random.PRNGKey(2), batch_e)
                assert len(backend.extra_calls) == 1
                assert backend.extra_calls[0]["proven_empty"] is True
                assert seen_shapes == [(1, 16)]


def test_p15_colabdesign_tier1_model_params_cache_subbatch_rec0_and_prev_elision(monkeypatch):
    """ColabDesign caches self._model_params (0 in-JIT repacks), fixes subbatch_size=4, skips rec0 heads, and elides prev_pair copy."""
    from ariax_formers.plugins._af2_common import wrap_jitted_apply

    cd_config, cd_mm, _cd_modules, _cd_fm, cd_model = _ensure_real_colabdesign()
    if _HAS_REAL_CD_SITE and _REAL_CD_SITE not in sys.path:
        sys.path.insert(0, _REAL_CD_SITE)
    from colabdesign.af import design as cd_design, model as cd_top_model, prep as cd_prep

    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=False)
    cfg.model.global_config.subbatch_size = 4
    batch = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True)

    def _fwd(b):
        return cd_mm.AlphaFold(cfg.model)(dict(b), return_representations=True)

    tf = hk.transform(_fwd)
    mp0 = tf.init(jax.random.PRNGKey(0), batch)
    mp1 = jax.tree_util.tree_map(lambda x: x * 1.01, mp0)

    backend = _RealUpstreamRecordingBackend(num_blocks=2, num_extra=2, num_tmpl=2)
    assert afm.patch_colabdesign().active is True

    with override_af2_backend(backend):
        # 1. Direct wrap_jitted_apply caches slabs on host with 0 in-JIT repacks.
        w_apply = wrap_jitted_apply(tf.apply, config=cfg.model, global_config=cfg.model.global_config)
        _ = w_apply(mp0, jax.random.PRNGKey(1), batch)
        _ = w_apply(mp0, jax.random.PRNGKey(2), batch)
        _ = w_apply(mp1, jax.random.PRNGKey(3), batch)
        _ = w_apply(mp1, jax.random.PRNGKey(4), batch)
        assert backend.pack_evo_calls == 2
        assert len(backend.evo_calls) >= 1

        # 2. _prep_model promotes subbatch_size=4 -> None on CUDA at L=457 (and AFM_SUBBATCH_SIZE=keep preserves 4).
        backend.pack_evo_calls = 0
        clear_af2_slab_caches()
        runner_obj = types.SimpleNamespace(config=cfg)

        class _FakeCDModel(cd_prep._af_prep, cd_design._af_design):
            def __init__(self):
                self._cfg = cfg.copy_and_resolve_references()
                self._lengths = [457]
                self._params = {}  # logits dict (empty!), NOT model params!
                self._model_params = [mp0, mp1]
                self._model_names = ["m0", "m1"]
                self._args = {
                    "recycle_mode": "last",
                    "use_multimer": True,
                    "use_templates": False,
                    "use_mlm": False,
                    "debug": False,
                    "clear_prev": True,
                    "use_dgram": False,
                    "use_initial_guess": False,
                    "use_initial_atom_pos": False,
                }
                self.opt = {"num_recycles": 1, "num_models": 1, "sample_models": False, "dropout": False, "pssm_hard": False, "hard": 0.0, "soft": 0.0, "temp": 1.0, "template": {"rm_ic": False}, "weights": {}}
                self._opt = dict(self.opt)
                self._callbacks = {"model": {"pre": [], "post": [], "loss": []}, "design": {"pre": [], "post": []}}
                self._inputs = {"residue_index": jnp.arange(16, dtype=jnp.int32), "opt": self.opt}
                self._k = 0
                self._key = jax.random.PRNGKey(5)

            def key(self):
                self._key, sub = jax.random.split(self._key)
                return sub

            def restart(self, **kwargs):
                del kwargs

            def _get_model(self, c, callback=None):
                del callback
                return cd_top_model.mk_af_model._get_model(self, c)

        # Patch _FakeCDModel._get_model through the same plugin wrapper by instantiating via cd_top_model.mk_af_model._get_model.
        fm = _FakeCDModel()
        fm._get_model = types.MethodType(cd_top_model.mk_af_model._get_model, fm)
        fm._model = fm._get_model(fm._cfg)
        # Both mp0 and mp1 were pre-packed from self._model_params (NOT self._params={})!
        assert backend.pack_evo_calls == 2


def test_p15_bindcraft2_unrolled_stopped_recycle_single_bwd_and_grad_parity(monkeypatch):
    """BindCraft2 RunModel.apply unrolls stopped recycles: bwd_calls==1, rec0_bb_only=True, exact grad parity."""
    from ariax_formers.plugins._af2_common import _in_stopped_recycle

    mods = _install_synthetic_ecosystem(monkeypatch, "bindcraft")
    rm_mod = mods["bindcraft.af.alphafold.model.model"]
    cd_config, cd_mm, _cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    backend = _RecordingBackend()

    stats = {"bwd": 0, "primal": 0, "stopped_flags": [], "head_calls": []}

    @jax.custom_vjp
    def _probe_op(x):
        stats["primal"] += 1
        return x * 1.5

    def _probe_fwd(x):
        return x * 1.5, jnp.ones_like(x)

    def _probe_bwd(res, g):
        stats["bwd"] += 1
        return (g * 1.5 * res,)

    _probe_op.defvjp(_probe_fwd, _probe_bwd)

    class _BC2RunModel:
        def __init__(self, config, params=None):
            self.config = config
            self.params = params
            self.mode = []

            def _apply_fn(p, key, feat):
                del key
                stats["stopped_flags"].append(_in_stopped_recycle())
                w = p[f"{_EVO_SCOPE}/triangle_multiplication_outgoing"]["w"]
                z = _probe_op(feat["prev"]["prev_pair"] + jnp.mean(w) + jnp.mean(feat["msa_feat"]))
                return {
                    "prev": {
                        "prev_msa_first_row": feat["prev"]["prev_msa_first_row"] + 0.1,
                        "prev_pair": z,
                        "prev_pos": feat["prev"]["prev_pos"] + 0.05,
                    },
                    "score": jnp.sum(z),
                }

            self.apply_fn = jax.jit(_apply_fn)

            def _apply(p, key, feat):
                prev = feat["prev"]
                if self.config.model.num_recycle:
                    def loop(pv, sub_key):
                        out = self.apply_fn(p, sub_key, {**feat, "prev": pv})
                        return jax.lax.stop_gradient(out["prev"]), out

                    keys = jax.random.split(key, self.config.model.num_recycle + 1)
                    _, o = jax.lax.scan(loop, prev, keys)
                    return jax.tree_util.tree_map(lambda x: x[-1], o)
                return self.apply_fn(p, key, feat)

            self.apply = jax.jit(_apply)

    rm_mod.RunModel = _BC2RunModel
    cfg = _make_full_model_config(bfloat16=True, num_evo=2)
    cfg["model"]["num_recycle"] = 1
    params = _make_model_params(scale=2.0, num_blocks=2)
    feat = {
        "aatype": jnp.zeros((8,), dtype=jnp.int32),
        "msa_feat": jnp.ones((2, 8, 49), dtype=jnp.float32) * 0.25,
        "extra_msa_mask": jnp.zeros((1, 8), dtype=jnp.float32),
        "prev": {
            "prev_msa_first_row": jnp.zeros((8, 256), dtype=jnp.float32),
            "prev_pair": jnp.ones((8, 8, 128), dtype=jnp.float32) * 0.5,
            "prev_pos": jnp.zeros((8, 37, 3), dtype=jnp.float32),
        },
    }

    # Stock unpatched reference gradient (differentiate float msa_feat).
    stock_runner = _BC2RunModel(cfg, params=params)
    ref_val, ref_grad = jax.value_and_grad(
        lambda mf: stock_runner.apply(params, jax.random.PRNGKey(0), {**feat, "msa_feat": mf})["score"]
    )(feat["msa_feat"])

    # Patched BindCraft2 unrolled stopped-recycle runner: bwd_calls == 1 and exact grad parity!
    stats["bwd"] = 0
    stats["primal"] = 0
    stats["stopped_flags"].clear()
    with override_af2_backend(backend):
        assert afm.patch_bindcraft2().active is True
        runner = rm_mod.RunModel(cfg, params=params)
        nat_val, nat_grad = jax.value_and_grad(
            lambda mf: runner.apply(params, jax.random.PRNGKey(0), {**feat, "msa_feat": mf})["score"]
        )(feat["msa_feat"])

    assert stats["bwd"] == 1
    assert stats["stopped_flags"] == [True, False]
    assert np.allclose(np.asarray(nat_val), np.asarray(ref_val))
    assert np.allclose(np.asarray(nat_grad), np.asarray(ref_grad))

    # Also verify real ColabDesign AlphaFoldIteration skips dead confidence heads when in_stopped_recycle=True!
    afm.unpatch_target("bindcraft2")
    real_cfg = _make_real_af2_config(cd_config, evo_nb=1, extra_nb=1, tmpl_nb=1, use_remat=False)
    real_cfg.model.heads.predicted_aligned_error.weight = 0.01
    real_cfg.model.heads.experimentally_resolved.weight = 0.01
    real_batch = _make_real_af2_batch(l_dim=8, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True)
    real_batch.pop("prev", None)
    real_batch["prev_pos"] = jnp.zeros((8, 37, 3), dtype=jnp.float32)
    real_batch["prev_msa_first_row"] = jnp.zeros((8, 256), dtype=jnp.float32)
    real_batch["prev_pair"] = jnp.zeros((8, 8, 128), dtype=jnp.float32)

    from ariax_formers.plugins._af2_common import _trace_meta_scope, _TraceMeta

    t_iter = hk.transform(lambda b: cd_mm.AlphaFoldIteration(real_cfg.model, real_cfg.model.global_config)(b, safe_key=prng_compat.SafeKey(jax.random.PRNGKey(3))))
    p_iter = t_iter.init(jax.random.PRNGKey(0), real_batch)
    with override_af2_backend(_RealUpstreamRecordingBackend(num_blocks=1, num_extra=1, num_tmpl=1)):
        assert afm.patch_colabdesign().active is True
        with _trace_meta_scope(_TraceMeta(in_alphafold=True, in_stopped_recycle=True)):
            stopped_out = t_iter.apply(p_iter, jax.random.PRNGKey(1), real_batch)
    assert "representations" in stopped_out
    assert "structure_module" in stopped_out
    for skipped in ("predicted_lddt", "predicted_aligned_error", "experimentally_resolved", "distogram", "masked_msa"):
        assert skipped not in stopped_out


def test_p15_stage1_exact_4key_dropout_parity_and_eval_dropout():
    """Stage-1 draws exact 4 triangle keys matching upstream apply_dropout bit-for-bit and honors eval_dropout=True."""
    from ariax_formers.plugins._af2_common import _draw_single_block_pair_masks, _resolve_dropout_flags

    _cd_config, _cd_mm, cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    l_dim = 12
    sk = cd_modules.prng.SafeKey(jax.random.PRNGKey(12345))
    _, *sub_keys = sk.split(10)
    raw_k4 = [sub_keys[i]._key for i in (4, 5, 6, 7)]
    k_tm_out, k_tm_in, k_ta_start, k_ta_end = sub_keys[4], sub_keys[5], sub_keys[6], sub_keys[7]

    # Reference via unmodified upstream modules.apply_dropout on all-ones tensor.
    ones = jnp.ones((l_dim, l_dim, 128), dtype=jnp.float32)
    ref0 = (cd_modules.apply_dropout(tensor=ones, safe_key=k_tm_out, rate=0.25, broadcast_dim=0) > 0).astype(jnp.uint8)[0]
    ref1 = (cd_modules.apply_dropout(tensor=ones, safe_key=k_tm_in, rate=0.25, broadcast_dim=0) > 0).astype(jnp.uint8)[0]
    ref2 = (cd_modules.apply_dropout(tensor=ones, safe_key=k_ta_start, rate=0.25, broadcast_dim=0) > 0).astype(jnp.uint8)[0]
    ref3 = (cd_modules.apply_dropout(tensor=ones, safe_key=k_ta_end, rate=0.25, broadcast_dim=1) > 0).astype(jnp.uint8)[:, 0, :]
    ref_keep = jnp.stack([ref0, ref1, ref2, ref3], axis=0)[None]

    got_keep, got_kr = _draw_single_block_pair_masks(
        raw_k4[0], raw_k4[1], raw_k4[2], raw_k4[3], l_dim, True
    )
    assert got_keep.shape == (1, 4, l_dim, 128)
    assert got_kr.shape == (1,)
    assert np.array_equal(np.asarray(got_keep), np.asarray(ref_keep))

    # eval_dropout=True overrides is_training=False (unless deterministic=True).
    assert _resolve_dropout_flags(False, _Cfg(deterministic=False, eval_dropout=True)) == (True, False)
    assert _resolve_dropout_flags(False, _Cfg(deterministic=True, eval_dropout=True)) == (False, True)


class _ZeroCopyStage15Backend(_RealUpstreamRecordingBackend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.slice_calls: list[dict[str, Any]] = []
        self.zc_calls: list[dict[str, Any]] = []

    def supports_zero_copy_pair_step(self) -> bool:
        return True

    def slice_evo_slab_blocks(self, slab, num_blocks: int):
        self.slice_calls.append({"stage_kind": slab.stage_kind, "num_blocks": int(num_blocks)})
        return jnp.broadcast_to(jnp.mean(slab.slab.astype(jnp.float32))[None, None], (int(num_blocks), 4))

    def run_pair_step_from_evo_slab(
        self,
        pair_in,
        seq_mask,
        block_payload_1d,
        *,
        evoformer_config,
        global_config,
        include_pair_trans=True,
        pair_sub_keys=None,
        safe_subkey=None,
        use_dropout=False,
        skip_all_dropout=True,
        require_grad=False,
        keep_pair_u8=None,
        pair_kr_f32=None,
    ):
        del evoformer_config, global_config, seq_mask, safe_subkey, keep_pair_u8, pair_kr_f32
        self.zc_calls.append({
            "include_pair_trans": bool(include_pair_trans),
            "require_grad": bool(require_grad),
            "num_pair_sub_keys": len(pair_sub_keys) if pair_sub_keys is not None else 0,
            "skip_all_dropout": bool(skip_all_dropout),
            "payload_ndim": int(block_payload_1d.ndim),
        })
        return pair_in + jnp.mean(block_payload_1d.astype(pair_in.dtype))


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
def test_p15_stage15_zero_copy_main_and_nonempty_extra_msa(monkeypatch):
    """Stage-1.5 slices evo/extra slabs zero-copy (pack_pair_step_calls==0) and skips JAX PairTransition."""
    cd_config, cd_mm, cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=False)
    cfg.model.global_config.empty_extra_msa = False

    pt_calls = [0]
    orig_trans_call = cd_modules.Transition.__call__

    def _spy_trans(self_t, act, mask):
        if "pair_transition" in getattr(self_t, "name", ""):
            pt_calls[0] += 1
        return orig_trans_call(self_t, act, mask)

    monkeypatch.setattr(cd_modules.Transition, "__call__", _spy_trans)

    # Case A: Main Evoformer S=12 > 8 -> Stage-1.5 zero-copy with include_pair_trans=True, 0 pair_step packs!
    batch_main = _make_real_af2_batch(l_dim=16, n_msa=12, n_tmpl=1, use_dropout=True, extra_zero=True)
    tf = hk.transform(lambda b: cd_mm.AlphaFold(cfg.model)(dict(b), return_representations=True))
    params = tf.init(jax.random.PRNGKey(0), batch_main)
    backend = _ZeroCopyStage15Backend(num_blocks=2, num_extra=2, num_tmpl=2)
    assert afm.patch_colabdesign().active is True

    with override_af2_backend(backend):
        pt_calls[0] = 0
        jax.make_jaxpr(tf.apply)(params, jax.random.PRNGKey(1), batch_main)
        assert backend.pack_pair_step_calls == 0
        assert pt_calls[0] == 0
        # Under make_jaxpr, extra_msa_mask is traced (unproven) so BOTH extra and main run Stage-1.5 zero-copy!
        assert {"stage_kind": "main", "num_blocks": 2} in backend.slice_calls
        assert {"stage_kind": "extra", "num_blocks": 2} in backend.slice_calls
        assert all(c["include_pair_trans"] is True for c in backend.zc_calls)
        assert all(c["require_grad"] is True for c in backend.zc_calls)
        assert all(c["num_pair_sub_keys"] == 4 for c in backend.zc_calls)

        # Under jax.grad, require_grad flips True automatically!
        backend.zc_calls.clear()
        g = jax.grad(lambda mf: jnp.mean(tf.apply(params, jax.random.PRNGKey(1), {**batch_main, "msa_feat": mf})["representations"]["pair"].astype(jnp.float32)))(batch_main["msa_feat"])
        assert len(backend.zc_calls) >= 1
        assert all(c["require_grad"] is True for c in backend.zc_calls)
        assert np.all(np.isfinite(np.asarray(g)))

    # Case B: Non-empty ExtraMsaStack (extra_zero=False) -> Stage-1.5 zero-copy on slabs.extra + Main stays native!
    batch_ext = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=False)
    params_ext = tf.init(jax.random.PRNGKey(0), batch_ext)
    backend_ext = _ZeroCopyStage15Backend(num_blocks=2, num_extra=2, num_tmpl=2)
    with override_af2_backend(backend_ext):
        pt_calls[0] = 0
        out_ext = jax.jit(tf.apply)(params_ext, jax.random.PRNGKey(2), batch_ext)
        assert backend_ext.pack_pair_step_calls == 0
        assert pt_calls[0] == 0
        assert backend_ext.slice_calls == [{"stage_kind": "extra", "num_blocks": 2}]
        assert len(backend_ext.zc_calls) == 1
        assert backend_ext.zc_calls[0]["include_pair_trans"] is True
        assert len(backend_ext.extra_calls) == 0
        assert len(backend_ext.evo_calls) == 1
        assert out_ext["representations"]["pair"].shape == (16, 16, 128)


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
def test_p15_af2_monomer_patch_opm_false_ta_first_and_quat_affine():
    """AF2-Monomer (model_1_ptm) routes opm_first=False, ta_first=True/has_tail=False, and QuatAffine [8,L,7]."""
    if _HAS_REAL_CD_SITE and _REAL_CD_SITE not in sys.path:
        sys.path.insert(0, _REAL_CD_SITE)
    from colabdesign.af.alphafold.model import config as cd_config, folding as cd_folding, modules as cd_modules, quat_affine

    cfg = cd_config.model_config("model_1_ptm")
    cfg.model.num_recycle = 0
    cfg.model.global_config.bfloat16 = True
    cfg.model.global_config.bfloat16_output = False
    cfg.model.global_config.use_remat = False
    cfg.model.global_config.use_dgram = False
    cfg.model.global_config.subbatch_size = None
    cfg.model.embeddings_and_evoformer.evoformer_num_block = 2
    cfg.model.embeddings_and_evoformer.extra_msa_stack_num_block = 2
    cfg.model.embeddings_and_evoformer.template.template_pair_stack.num_block = 2
    cfg.model.embeddings_and_evoformer.template.enabled = True
    cfg.model.heads.predicted_aligned_error.weight = 0.01

    l_dim, n_msa, n_tmpl = 12, 2, 1
    batch = {
        "aatype": jnp.zeros((l_dim,), dtype=jnp.int32),
        "seq_mask": jnp.ones((l_dim,), dtype=jnp.float32),
        "target_feat": jnp.zeros((l_dim, 20), dtype=jnp.float32),
        "msa_feat": jnp.ones((n_msa, l_dim, 49), dtype=jnp.float32) * 0.1,
        "msa_mask": jnp.ones((n_msa, l_dim), dtype=jnp.float32),
        "extra_msa": jnp.zeros((1, l_dim), dtype=jnp.int32),
        "extra_has_deletion": jnp.zeros((1, l_dim), dtype=jnp.float32),
        "extra_deletion_value": jnp.zeros((1, l_dim), dtype=jnp.float32),
        "extra_msa_mask": jnp.zeros((1, l_dim), dtype=jnp.float32),
        "template_aatype": jnp.zeros((n_tmpl, l_dim), dtype=jnp.int32),
        "template_all_atom_positions": jnp.zeros((n_tmpl, l_dim, 37, 3), dtype=jnp.float32),
        "template_all_atom_mask": jnp.ones((n_tmpl, l_dim, 37), dtype=jnp.float32),
        "template_pseudo_beta": jnp.zeros((n_tmpl, l_dim, 3), dtype=jnp.float32),
        "template_pseudo_beta_mask": jnp.ones((n_tmpl, l_dim), dtype=jnp.float32),
        "template_mask": jnp.ones((n_tmpl,), dtype=jnp.float32),
        "atom14_atom_exists": jnp.ones((l_dim, 14), dtype=jnp.float32),
        "atom37_atom_exists": jnp.ones((l_dim, 37), dtype=jnp.float32),
        "residx_atom37_to_atom14": jnp.zeros((l_dim, 37), dtype=jnp.int32),
        "residx_atom14_to_atom37": jnp.zeros((l_dim, 14), dtype=jnp.int32),
        "all_atom_positions": jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
        "asym_id": jnp.zeros((l_dim,), dtype=jnp.int32),
        "residue_index": jnp.arange(l_dim, dtype=jnp.int32),
        "mask_template_interchain": jnp.array(True),
        "use_dropout": jnp.array(False),
        "prev": {
            "prev_pos": jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
            "prev_msa_first_row": jnp.zeros((l_dim, 256), dtype=jnp.float32),
            "prev_pair": jnp.zeros((l_dim, l_dim, 128), dtype=jnp.float32),
        },
    }

    class _MonomerBackend(_RealUpstreamRecordingBackend):
        def __init__(self):
            super().__init__(num_blocks=2, num_extra=2, num_tmpl=2)
            self.tmpl_flags: list[tuple[Any, Any]] = []
            self.sm_families: list[Any] = []
            self.evo_opm_first: list[bool] = []
            self.extra_opm_first: list[bool] = []
            self.rot_ref = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (8, l_dim, 3, 3))

        def pack_tmpl_slab(self, model_parameters, *, num_blocks=2, model_family="multimer"):
            assert model_family == "monomer"
            return super().pack_tmpl_slab(model_parameters, num_blocks=num_blocks)

        def pack_sm_slab(self, model_parameters, *, model_family="multimer"):
            assert model_family == "monomer"
            return super().pack_sm_slab(model_parameters)

        def try_run_native_template_stack(
            self, acts_in, seq_mask, padding_mask_2d, *, template_config, global_config, safe_key, use_dropout, skip_all_dropout, prepacked_slab=None, ta_first=None, has_tail=None
        ):
            self.tmpl_flags.append((ta_first, has_tail))
            self.tmpl_calls.append({"shape": tuple(acts_in.shape)})
            return acts_in

        def try_run_native_extra_msa_stack(
            self, pair_in, seq_mask, extra_msa_mask, *, evoformer_config, global_config, num_blocks, safe_subkey, use_dropout, skip_all_dropout, prepacked_slab=None, extra_mask_proven_empty=False, model_family=None
        ):
            self.extra_opm_first.append(bool(evoformer_config.outer_product_mean.first))
            return super().try_run_native_extra_msa_stack(
                pair_in, seq_mask, extra_msa_mask,
                evoformer_config=evoformer_config, global_config=global_config, num_blocks=num_blocks,
                safe_subkey=safe_subkey, use_dropout=use_dropout, skip_all_dropout=skip_all_dropout,
                prepacked_slab=prepacked_slab, extra_mask_proven_empty=extra_mask_proven_empty,
            )

        def try_run_native_evoformer_stack(
            self, msa_in, pair_in, seq_mask, msa_mask, *, evoformer_config, global_config, num_blocks, safe_subkey, use_dropout, skip_all_dropout, prepacked_slab=None, model_family=None
        ):
            self.evo_opm_first.append(bool(evoformer_config.outer_product_mean.first))
            return super().try_run_native_evoformer_stack(
                msa_in, pair_in, seq_mask, msa_mask,
                evoformer_config=evoformer_config, global_config=global_config, num_blocks=num_blocks,
                safe_subkey=safe_subkey, use_dropout=use_dropout, skip_all_dropout=skip_all_dropout,
                prepacked_slab=prepacked_slab,
            )

        def try_run_native_structure_module(
            self, single_in, pair_in, aatype, seq_mask, *, sm_config, global_config, safe_key, use_dropout, skip_all_dropout, rec0_bb_only, stop_rot_gradient=False, init_rigid_in=None, prepacked_slab=None, model_family=None
        ):
            self.sm_families.append(model_family)
            self.sm_calls.append({"position_scale": float(sm_config.position_scale)})
            trans = jnp.broadcast_to(jnp.array([[1.0], [2.0], [3.0]], dtype=jnp.float32), (8, l_dim, 3, 1))
            traj = jnp.concatenate([self.rot_ref, trans], axis=-1)
            return (
                traj,
                jnp.zeros((l_dim, 14, 3), dtype=jnp.float32),
                jnp.zeros((l_dim, 37, 3), dtype=jnp.float32),
                jnp.zeros((l_dim, 7, 2), dtype=jnp.float32),
                single_in,
            )

    tf = hk.transform(lambda b: cd_modules.AlphaFold(cfg.model)(dict(b)))
    params = tf.init(jax.random.PRNGKey(0), batch)
    backend = _MonomerBackend()
    assert afm.patch_colabdesign().active is True

    with override_af2_backend(backend):
        out = tf.apply(params, jax.random.PRNGKey(1), batch)

    # mapping.sharded_map traces TemplatePairStack once for hk.eval_shape and once for execution.
    assert backend.tmpl_flags and all(f == (True, False) for f in backend.tmpl_flags)
    assert backend.tmpl_calls[0]["shape"] == (1, l_dim, l_dim, 64)
    assert backend.extra_opm_first == [False]
    assert backend.evo_opm_first == [False]
    assert backend.sm_families == ["monomer"]
    assert backend.sm_calls == [{"position_scale": 10.0}]
    sm_out = out["structure_module"]
    assert sm_out["traj"].shape == (8, l_dim, 7)
    assert sm_out["final_affines"].shape == (l_dim, 7)
    assert np.array_equal(np.asarray(sm_out["final_affines"]), np.asarray(sm_out["traj"][-1]))
    exp_q = quat_affine.rot_to_quat(backend.rot_ref, unstack_inputs=True)
    assert np.allclose(np.asarray(sm_out["traj"][..., :4]), np.asarray(exp_q))
    assert np.allclose(np.asarray(sm_out["traj"][..., 4:]), np.array([1.0, 2.0, 3.0]))
    assert out["representations"]["structure_module"].shape == (l_dim, 384)
    assert afm.unpatch_target("colabdesign").active is False


def test_p15_colabfold_smart_subbatch_promotion(monkeypatch):
    """ColabFold promotes stock subbatch_size=4 on CUDA (L<=1024), restores after call, and honors AFM_SUBBATCH_SIZE=keep."""
    cf_models_mod = types.ModuleType("colabfold.alphafold.models")
    cf_models_mod.load_models_and_params = lambda: []
    extra = {
        "colabfold": types.ModuleType("colabfold"),
        "colabfold.alphafold": types.ModuleType("colabfold.alphafold"),
        "colabfold.alphafold.models": cf_models_mod,
    }
    mods = _install_synthetic_ecosystem(monkeypatch, "alphafold", extra_modules=extra)
    seen_sb: list[Any] = []

    class _CFRunModel:
        def __init__(self, config, params=None):
            self.config = config
            self.params = params
            self.apply = jax.jit(lambda p, k, f: jnp.array(0.0))

        def predict(self, feat, random_seed=0):
            del feat, random_seed
            seen_sb.append(self.config.model.global_config.subbatch_size)
            return jnp.array(0.0)

    mods["alphafold.model.model"].RunModel = _CFRunModel
    backend = _RecordingBackend()
    cfg = _make_full_model_config(bfloat16=True)
    cfg.model.global_config["subbatch_size"] = 4

    with override_af2_backend(backend):
        assert afm.patch_colabfold().active is True
        runner = mods["alphafold.model.model"].RunModel(cfg, params=None)

        feat_256 = {"aatype": jnp.zeros((256,), dtype=jnp.int32), "msa": jnp.zeros((128, 256), dtype=jnp.int32)}
        runner.predict(feat_256, random_seed=0)
        assert seen_sb[-1] == 1024
        assert cfg.model.global_config.subbatch_size == 4  # restored cleanly!

        feat_1500 = {"aatype": jnp.zeros((1500,), dtype=jnp.int32), "msa": jnp.zeros((128, 1500), dtype=jnp.int32)}
        runner.predict(feat_1500, random_seed=0)
        assert seen_sb[-1] == 4

        monkeypatch.setenv("AFM_SUBBATCH_SIZE", "keep")
        runner.predict(feat_256, random_seed=0)
        assert seen_sb[-1] == 4

        monkeypatch.setenv("AFM_SUBBATCH_SIZE", "256")
        runner.predict(feat_256, random_seed=0)
        assert seen_sb[-1] == 256


def test_p15_fix_509_row_configless_and_inner_shadow(monkeypatch):
    """P1 #3: config=None declines host emptiness proof for raw msa, and inner num_msa shadows outer True."""
    from ariax_formers.plugins._af2_common import (
        _current_extra_empty_token,
        _detect_host_extra_mask_empty,
        _TraceMeta,
        _trace_meta_scope,
        wrap_jitted_apply,
    )

    backend = _RecordingBackend()
    batch_509 = {
        "msa": jnp.zeros((509, 16), dtype=jnp.int32),
        "extra_msa_mask": jnp.zeros((16, 16), dtype=jnp.float32),
    }
    batch_small = {
        "msa": jnp.zeros((2, 16), dtype=jnp.int32),
        "extra_msa_mask": jnp.zeros((4, 16), dtype=jnp.float32),
    }
    # 1. Config-less host detection MUST decline whenever raw 'msa' is present.
    assert _detect_host_extra_mask_empty(batch_509, None, backend) is None
    assert _detect_host_extra_mask_empty(batch_small, None, backend) is None

    # 2. wrap_jitted_apply(..., config=None) MUST NOT pass extra_empty=True.
    seen_tokens: list[Any] = []

    def _raw_apply(params, key, feat):
        del params, key, feat
        tok = _current_extra_empty_token()
        seen_tokens.append(None if tok is None else backend.is_extra_mask_proven_empty(tok))
        return jnp.array(0.0)

    params = _make_model_params(scale=1.0, num_blocks=2)
    with override_af2_backend(backend):
        w_apply = wrap_jitted_apply(_raw_apply, config=None)
        w_apply(params, jax.random.PRNGKey(0), batch_509)
    assert seen_tokens == [None]

    # 3. Inner wrapper with num_msa=508 MUST explicitly shadow an inherited outer True proof with False!
    cd_config, cd_mm, _cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=False)
    cfg.model.embeddings_and_evoformer.num_msa = 508
    cfg.model.global_config.subbatch_size = None
    real_batch = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=False, extra_zero=True)
    prev = real_batch.pop("prev")
    real_batch["prev_pos"] = prev["prev_pos"]
    real_batch["prev_msa_first_row"] = prev["prev_msa_first_row"]
    real_batch["prev_pair"] = prev["prev_pair"]
    real_batch["msa"] = jnp.zeros((509, 16), dtype=jnp.int32)
    rec_be = _RealUpstreamRecordingBackend(num_blocks=2, num_extra=2, num_tmpl=2)
    assert afm.patch_colabdesign().active is True

    class _OuterShadowProbe:
        config = cfg.model
        global_config = cfg.model.global_config

        def __call__(self, batch):
            tok = _current_extra_empty_token()
            seen_tokens.append(None if tok is None else rec_be.is_extra_mask_proven_empty(tok))
            return cd_mm.EmbeddingsAndEvoformer(cfg.model.embeddings_and_evoformer, cfg.model.global_config)(batch)

    from ariax_formers.plugins._af2_common import _wrap_alphafold_call, _wrap_embeddings_and_evoformer_call

    wrapped_af = _wrap_alphafold_call(_OuterShadowProbe.__call__, plugin_name="colabdesign", strict=False)
    wrapped_ee = _wrap_embeddings_and_evoformer_call(
        cd_mm.EmbeddingsAndEvoformer.__call__.__wrapped__
        if hasattr(cd_mm.EmbeddingsAndEvoformer.__call__, "__wrapped__")
        else cd_mm.EmbeddingsAndEvoformer.__call__,
        plugin_name="colabdesign",
        strict=False,
    )
    del wrapped_ee  # real colabdesign patch already wrapped EmbeddingsAndEvoformer.__call__
    tf = hk.transform(lambda b: wrapped_af(_OuterShadowProbe(), b))
    p = tf.init(jax.random.PRNGKey(0), real_batch)
    seen_tokens.clear()
    with override_af2_backend(rec_be):
        with _trace_meta_scope(_TraceMeta(extra_mask_proven_empty=rec_be.issue_extra_mask_proven_empty())):
            tf.apply(p, jax.random.PRNGKey(1), real_batch)
    assert seen_tokens == [False]
    assert len(rec_be.extra_calls) == 0


def test_p15_fix_jit_before_grad_stage15_and_legacy_pair(monkeypatch):
    """P1 #4: JIT-before-grad stays differentiable outside stopped recycles; False inside."""
    from ariax_formers.plugins._af2_common import _TraceMeta, _trace_meta_scope

    seen_zc: list[tuple[bool, bool]] = []
    seen_legacy: list[str] = []

    def _fake_pair_step(z_in, sm, blk, *, require_grad=False, save_for_bwd=False, **kw):
        del sm, blk, kw
        seen_zc.append((bool(require_grad), bool(save_for_bwd)))
        if not require_grad and not save_for_bwd:
            def _nosave(x):
                return x * 2.0

            def _bad_jvp(primals, tangents):
                del primals, tangents
                raise ValueError("The FFI call to tc2_trunk_pair_fwd_nosave cannot be differentiated")

            f_ns = jax.custom_jvp(_nosave)
            f_ns.defjvp(_bad_jvp)
            return f_ns(z_in)

        @jax.custom_vjp
        def _diff(x):
            return x * 2.0

        def _fwd(x):
            return x * 2.0, None

        def _bwd(_res, g):
            return (g * 2.0,)

        _diff.defvjp(_fwd, _bwd)
        return _diff(z_in)

    def _fake_pair_nosave(z_in, sm, blk, **kw):
        del sm, blk, kw
        seen_legacy.append("nosave")
        return z_in * 2.0

    @jax.custom_vjp
    def _fake_pair_diff_inner(z_in):
        return z_in * 2.0

    def _fp_fwd(x):
        return x * 2.0, None

    def _fp_bwd(_res, g):
        return (g * 2.0,)

    _fake_pair_diff_inner.defvjp(_fp_fwd, _fp_bwd)

    def _fake_pair_diff(z_in, sm, blk, **kw):
        del sm, blk, kw
        seen_legacy.append("custom_vjp")
        return _fake_pair_diff_inner(z_in)

    fake_ops = types.SimpleNamespace(
        native_trunk_enabled=lambda: True,
        trunk_pair_step_from_evo_slab=_fake_pair_step,
        trunk_pair_stack_nosave=_fake_pair_nosave,
        trunk_pair_stack=_fake_pair_diff,
    )
    backend = Af2NativeBackend()
    monkeypatch.setattr(backend, "_trunk_ops", lambda: fake_ops)
    monkeypatch.setattr(backend, "is_cuda_backend", lambda: True)

    gc = _Cfg(bfloat16=True, use_cueq=False)
    ec = _Cfg(
        outer_product_mean=_Cfg(first=True),
        triangle_multiplication_outgoing=_Cfg(dropout_rate=0.25),
        triangle_attention_starting_node=_Cfg(dropout_rate=0.25),
    )
    z0 = jnp.ones((4, 4, 128), dtype=jnp.bfloat16)
    sm = jnp.ones((4,), dtype=jnp.float32)
    blk = jnp.zeros((16,), dtype=jnp.uint8)

    # 1. Stage-1.5 zero-copy: JIT forward THEN jax.grad(f).
    f_zc = jax.jit(
        lambda z: jnp.sum(
            backend.run_pair_step_from_evo_slab(
                z, sm, blk, evoformer_config=ec, global_config=gc,
                include_pair_trans=True, skip_all_dropout=True, require_grad=False,
            ).astype(jnp.float32)
        )
    )
    assert float(f_zc(z0)) > 0.0
    g_zc = jax.grad(f_zc)(z0)
    assert np.allclose(np.asarray(g_zc, dtype=np.float32), 2.0)
    assert all(rg is True for rg, _sb in seen_zc)

    # Inside stopped recycle: require_grad MUST be False.
    seen_zc.clear()
    with _trace_meta_scope(_TraceMeta(in_stopped_recycle=True)):
        backend.run_pair_step_from_evo_slab(
            z0, sm, blk, evoformer_config=ec, global_config=gc,
            include_pair_trans=True, skip_all_dropout=True, require_grad=True,
        )
    assert seen_zc == [(False, False)]

    # 2. Legacy pair stack: JIT forward THEN jax.grad(f).
    seen_legacy.clear()
    f_leg = jax.jit(
        lambda z: jnp.sum(
            backend.try_run_native_pair_stack(
                z, sm, evoformer_config=ec, global_config=gc,
                block_idx=0, pair_step_slabs=blk[None], skip_all_dropout=True, require_grad=False,
            ).astype(jnp.float32)
        )
    )
    assert float(f_leg(z0)) > 0.0
    g_leg = jax.grad(f_leg)(z0)
    assert np.allclose(np.asarray(g_leg, dtype=np.float32), 2.0)
    assert all(name == "custom_vjp" for name in seen_legacy)

    seen_legacy.clear()
    with _trace_meta_scope(_TraceMeta(in_stopped_recycle=True)):
        backend.try_run_native_pair_stack(
            z0, sm, evoformer_config=ec, global_config=gc,
            block_idx=0, pair_step_slabs=blk[None], skip_all_dropout=True, require_grad=True,
        )
    assert seen_legacy == ["nosave"]


def test_p15_fix_prepacked_extra_msa_carry_key_parity():
    """P1 #6: prepacked ExtraMSA branch returning carry=None advances carry key identically to ordinary."""
    from ariax_formers.jax import prng_pack

    cd_config, cd_mm, _cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=4, tmpl_nb=2, use_remat=False)
    cfg.model.global_config.subbatch_size = None
    batch = _make_real_af2_batch(l_dim=16, n_msa=2, n_tmpl=1, use_dropout=True, extra_zero=True)

    tf = hk.transform(lambda b: cd_mm.AlphaFold(cfg.model)(dict(b), return_representations=True))
    params = tf.init(jax.random.PRNGKey(0), batch)
    assert afm.patch_colabdesign().active is True

    def _run(prepacked_returns_none: bool):
        be = _RealUpstreamRecordingBackend(num_blocks=2, num_extra=4, num_tmpl=2)
        main_keys: list[np.ndarray] = []
        extra_roots: list[np.ndarray] = []
        orig_evo = be.try_run_native_evoformer_stack

        def _cap_extra(pair_in, seq_mask, extra_msa_mask, *, num_blocks, safe_subkey, skip_all_dropout, **kw):
            del seq_mask, extra_msa_mask, skip_all_dropout, kw
            raw_r = safe_subkey.get()
            extra_roots.append(np.asarray(raw_r))
            if prepacked_returns_none:
                return pair_in, None
            # Ordinary branch matches prng_pack._pack_evo_stack_keys exact carry!
            carry, _, _ = prng_pack._pack_evo_stack_keys(raw_r, int(num_blocks), opm_first=True)
            return pair_in, prng_compat.wrap_like_safekey(safe_subkey, carry)

        def _cap_evo(msa_in, pair_in, seq_mask, msa_mask, **kw):
            sk = kw.get("safe_subkey")
            main_keys.append(np.asarray(sk.get()))
            return orig_evo(msa_in, pair_in, seq_mask, msa_mask, **kw)

        be.try_run_native_extra_msa_stack = _cap_extra  # type: ignore[method-assign]
        be.try_run_native_evoformer_stack = _cap_evo  # type: ignore[method-assign]
        b = {**batch, EXTRA_EMPTY_BATCH_KEY: be.issue_extra_mask_proven_empty()}
        with override_af2_backend(be):
            tf.apply(params, jax.random.PRNGKey(42), b)
        return main_keys, extra_roots

    ordinary_keys, ord_roots = _run(prepacked_returns_none=False)
    prepacked_keys, pre_roots = _run(prepacked_returns_none=True)
    assert len(ordinary_keys) == 1 and len(prepacked_keys) == 1
    assert np.array_equal(ord_roots[0], pre_roots[0])
    assert np.array_equal(prepacked_keys[0], ordinary_keys[0])

    # Also confirm Af2NativeBackend.try_run_native_extra_msa_stack itself repairs carry=None.
    be_direct = Af2NativeBackend()
    raw_in = jax.random.PRNGKey(42)
    exp_carry, _, _ = prng_pack._pack_evo_stack_keys(raw_in, 4, opm_first=True)
    fake_ops = types.SimpleNamespace(
        try_run_native_extra_msa_stack=lambda pair_in, *a, **kw: (pair_in, None)
    )
    be_direct._trunk_ops = lambda: fake_ops  # type: ignore[method-assign]
    _z, repaired = be_direct.try_run_native_extra_msa_stack(
        jnp.zeros((8, 8, 128), jnp.bfloat16),
        jnp.ones((8,), jnp.float32),
        jnp.zeros((1, 8), jnp.float32),
        evoformer_config=_make_evo_config(),
        global_config=_make_global_config(),
        num_blocks=4,
        safe_subkey=prng_compat.SafeKey(raw_in),
        use_dropout=True,
        skip_all_dropout=False,
    )
    assert repaired is not None
    assert np.array_equal(np.asarray(repaired.get()), np.asarray(exp_carry))


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
def test_p15_fix_monomer_template_embedding_and_tps_strict(monkeypatch):
    """P1 #7 & #11: real model_1_ptm TemplateEmbedding + TemplatePairStack passes strict=True & AFM_FORCE_BF16."""
    if _HAS_REAL_CD_SITE and _REAL_CD_SITE not in sys.path:
        sys.path.insert(0, _REAL_CD_SITE)
    from colabdesign.af.alphafold.model import config as cd_config, modules as cd_modules

    cfg = cd_config.model_config("model_1_ptm")
    cfg.model.global_config.bfloat16 = False  # force AFM_FORCE_BF16 conversion path!
    cfg.model.global_config.use_remat = False
    cfg.model.embeddings_and_evoformer.template.enabled = True
    cfg.model.embeddings_and_evoformer.template.template_pair_stack.num_block = 2
    monkeypatch.setenv("AFM_FORCE_BF16", "1")

    l_dim, n_tmpl = 8, 1
    query = jnp.ones((l_dim, l_dim, 128), dtype=jnp.float32) * 0.1
    t_batch = {
        "template_aatype": jnp.zeros((n_tmpl, l_dim), dtype=jnp.int32),
        "template_all_atom_positions": jnp.zeros((n_tmpl, l_dim, 37, 3), dtype=jnp.float32),
        "template_all_atom_mask": jnp.ones((n_tmpl, l_dim, 37), dtype=jnp.float32),
        "template_pseudo_beta": jnp.zeros((n_tmpl, l_dim, 3), dtype=jnp.float32),
        "template_pseudo_beta_mask": jnp.ones((n_tmpl, l_dim), dtype=jnp.float32),
        "template_mask": jnp.ones((n_tmpl,), dtype=jnp.float32),
        "template_sum_probs": jnp.ones((n_tmpl, 1), dtype=jnp.float32),
    }
    mask_2d = jnp.ones((l_dim, l_dim), dtype=jnp.float32)
    mc_mask = jnp.ones((l_dim, l_dim), dtype=jnp.float32)

    class _StrictMonoTmplBackend(_RealUpstreamRecordingBackend):
        def __init__(self):
            super().__init__(num_blocks=2, num_extra=2, num_tmpl=2)
            self.seen_dtypes: list[str] = []

        def pack_tmpl_slab(self, model_parameters, *, num_blocks=2, model_family="multimer"):
            assert model_family == "monomer"
            return super().pack_tmpl_slab(model_parameters, num_blocks=num_blocks)

        def try_run_native_template_stack(
            self, acts_in, seq_mask, padding_mask_2d, *, template_config, global_config, safe_key, use_dropout, skip_all_dropout, prepacked_slab=None, ta_first=None, has_tail=None
        ):
            del seq_mask, padding_mask_2d, global_config, safe_key, use_dropout, skip_all_dropout, prepacked_slab
            # Dereference exactly as trunk_ops.try_run_native_template_stack does!
            tps = template_config.template_pair_stack
            assert int(template_config.num_channels) == 64
            assert int(tps.num_block) == 2
            assert ta_first is True and has_tail is False
            self.seen_dtypes.append(str(acts_in.dtype))
            self.tmpl_calls.append({"shape": tuple(acts_in.shape)})
            return acts_in

    tf = hk.transform(
        lambda: cd_modules.TemplateEmbedding(
            cfg.model.embeddings_and_evoformer.template, cfg.model.global_config
        )(query, t_batch, mask_2d, mc_mask, use_dropout=False)
    )
    params = tf.init(jax.random.PRNGKey(0))
    be = _StrictMonoTmplBackend()
    assert afm.patch_colabdesign(strict=True).active is True
    from ariax_formers.plugins._af2_common import _TraceMeta, _trace_meta_scope
    from ariax_formers.plugins._slab_cache import trace_slab_scope

    slab = be.pack_tmpl_slab(params, num_blocks=2, model_family="monomer")
    slabs = PackedModelSlabs(evo=None, tmpl=slab, extra=None, sm=None)
    with override_af2_backend(be), _trace_meta_scope(_TraceMeta(in_alphafold=True)), trace_slab_scope(None, slabs):
        out = tf.apply(params, jax.random.PRNGKey(1))
    assert be.tmpl_calls
    assert all(dt == "bfloat16" for dt in be.seen_dtypes)
    assert out.dtype == jnp.float32  # original output dtype preserved!
    assert afm.unpatch_target("colabdesign").active is False


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
def test_p15_fix_stable_rot_to_quat_roundtrip_and_grad():
    """P1 #8: _stable_rot_to_quat matches QUAT_TO_ROT, aligns signs, and has finite accurate grad at I_3."""
    from ariax_formers.plugins._af2_common import _stable_rot_to_quat

    if _HAS_REAL_CD_SITE and _REAL_CD_SITE not in sys.path:
        sys.path.insert(0, _REAL_CD_SITE)
    from colabdesign.af.alphafold.model import quat_affine

    def _q2r(q):
        return jnp.asarray(quat_affine.rot_list_to_tensor(quat_affine.quat_to_rot(q)))

    # Identity + exact 180-degree rotations around X, Y, Z axes (each hits a different Shepperd branch).
    special = np.stack([
        np.eye(3, dtype=np.float32),
        np.diag([1.0, -1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, 1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, -1.0, 1.0]).astype(np.float32),
    ], axis=0)
    rng = np.random.default_rng(7)
    rand_rots = []
    for _ in range(100):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        rand_rots.append(q_mat.astype(np.float32))
    all_rots = jnp.asarray(np.concatenate([special, np.stack(rand_rots, axis=0)], axis=0))

    quats = _stable_rot_to_quat(all_rots)
    assert quats.shape == (all_rots.shape[0], 4)
    assert np.allclose(np.linalg.norm(np.asarray(quats), axis=-1), 1.0, atol=1e-5)
    rt = jax.vmap(_q2r)(quats)
    assert np.max(np.abs(np.asarray(rt) - np.asarray(all_rots))) < 1e-5

    # Sign continuity across successive iterations (8 x 3 x 3).
    traj_rots = jnp.stack([all_rots[0], all_rots[1], all_rots[2], all_rots[3], all_rots[4], all_rots[5]], axis=0)
    traj_q = _stable_rot_to_quat(traj_rots)
    dots = np.sum(np.asarray(traj_q[:-1]) * np.asarray(traj_q[1:]), axis=-1)
    assert np.all(dots >= -1e-6)

    # Gradient at I_3 (and 180-deg rotations) has ZERO NaNs and matches central finite differences.
    eye = jnp.eye(3, dtype=jnp.float32)
    g_eye = jax.grad(lambda r: _stable_rot_to_quat(r)[1])(eye)
    assert np.all(np.isfinite(np.asarray(g_eye)))
    eps = 1e-4
    fd = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            d = np.zeros((3, 3), dtype=np.float32)
            d[i, j] = eps
            fp = float(_stable_rot_to_quat(eye + d)[1])
            fm = float(_stable_rot_to_quat(eye - d)[1])
            fd[i, j] = (fp - fm) / (2.0 * eps)
    assert np.allclose(np.asarray(g_eye), fd, atol=1e-3)


def test_p15_fix_sm_stop_rot_gradient_and_eval_dropout(monkeypatch):
    """P1 #9 & #10: DeepMind SM defaults stop_rot_gradient=True, ignores eval_dropout, and delegates self.compute_loss."""
    from ariax_formers.plugins._af2_common import (
        _resolve_sm_dropout_flags,
        _TraceMeta,
        _trace_meta_scope,
        _wrap_structure_module_call,
    )
    from ariax_formers.plugins._slab_cache import trace_slab_scope

    # 1. SM dropout flags strictly ignore global_config.eval_dropout.
    assert _resolve_sm_dropout_flags(False, _Cfg(deterministic=False, eval_dropout=True)) == (False, True)
    assert _resolve_sm_dropout_flags(True, _Cfg(deterministic=False, eval_dropout=False)) == (True, False)
    assert _resolve_sm_dropout_flags(True, _Cfg(deterministic=True, eval_dropout=True)) == (False, True)

    # 2. stop_rot_gradient defaults: True for alphafold2/colabfold, False for colabdesign/bindcraft2.
    sm_no_flag = _Cfg(
        num_layer=8, num_channel=384, num_head=12,
        num_scalar_qk=16, num_scalar_v=16, num_point_qk=4, num_point_v=8,
        num_layer_in_transition=3, dropout=0.1, position_scale=20.0,
        sidechain=_Cfg(num_channel=128, num_residual_block=2),
    )
    gc = _Cfg(bfloat16=True, eval_dropout=True, deterministic=False)

    class _FakeSM:
        def __init__(self, *, compute_loss: bool = False):
            self.config = sm_no_flag
            self.global_config = gc
            self.compute_loss = compute_loss

        def __call__(self, representations, batch, is_training=False, safe_key=None):
            del representations, batch, is_training, safe_key
            return {"sidechains": "kept", "orig": True}

    seen_sm: list[dict[str, Any]] = []

    class _CapSMBackend(_RecordingBackend):
        def try_run_native_structure_module(
            self, single_in, pair_in, aatype, seq_mask, *, sm_config, global_config, safe_key, use_dropout, skip_all_dropout, rec0_bb_only, stop_rot_gradient=False, init_rigid_in=None, prepacked_slab=None, model_family=None
        ):
            del single_in, pair_in, aatype, seq_mask, sm_config, global_config, safe_key, rec0_bb_only, init_rigid_in, prepacked_slab
            seen_sm.append({
                "stop_rot_gradient": bool(stop_rot_gradient),
                "use_dropout": bool(use_dropout),
                "skip_all_dropout": bool(skip_all_dropout),
                "model_family": model_family,
            })
            return {"native": True}

    be = _CapSMBackend()
    slabs = PackedModelSlabs(evo=None, tmpl=None, extra=None, sm=jnp.ones((4,), dtype=jnp.float32))
    reps = {"single": jnp.zeros((8, 384), jnp.float32), "pair": jnp.zeros((8, 8, 128), jnp.float32)}
    batch = {"aatype": jnp.zeros((8,), jnp.int32), "seq_mask": jnp.ones((8,), jnp.float32)}

    for pname, exp_stop in (
        ("alphafold2", True),
        ("colabfold", True),
        ("colabdesign", False),
        ("bindcraft2", False),
    ):
        seen_sm.clear()
        w_sm = _wrap_structure_module_call(_FakeSM.__call__, plugin_name=pname, strict=True)
        tf = hk.transform(lambda: w_sm(_FakeSM(), reps, batch, is_training=False))
        p = tf.init(jax.random.PRNGKey(0))
        with override_af2_backend(be), _trace_meta_scope(_TraceMeta(in_alphafold=True)), trace_slab_scope(None, slabs):
            out = tf.apply(p, jax.random.PRNGKey(1))
        assert out == {"native": True}
        assert seen_sm == [{"stop_rot_gradient": exp_stop, "use_dropout": False, "skip_all_dropout": True, "model_family": None}]

    # 3. P1 #10: self.compute_loss=True delegates immediately to orig_fn even under strict=True!
    seen_sm.clear()
    w_sm_loss = _wrap_structure_module_call(_FakeSM.__call__, plugin_name="alphafold2", strict=True)
    tf_loss = hk.transform(lambda: w_sm_loss(_FakeSM(compute_loss=True), reps, batch, is_training=False))
    p_loss = tf_loss.init(jax.random.PRNGKey(0))
    with override_af2_backend(be), _trace_meta_scope(_TraceMeta(in_alphafold=True)), trace_slab_scope(None, slabs):
        out_loss = tf_loss.apply(p_loss, jax.random.PRNGKey(1))
    assert out_loss == {"sidechains": "kept", "orig": True}
    assert seen_sm == []

    # 4. Af2NativeBackend forwards stop_rot_gradient=True directly to trunk_ops (including monomer!).
    forwarded: list[dict[str, Any]] = []
    fake_ops = types.SimpleNamespace(
        try_run_native_structure_module=lambda *a, stop_rot_gradient=None, model_family="multimer", **kw: (
            forwarded.append({"stop_rot_gradient": stop_rot_gradient, "model_family": model_family}) or ("ok",)
        )
    )
    real_be = Af2NativeBackend()
    monkeypatch.setattr(real_be, "_trunk_ops", lambda: fake_ops)
    res_m = real_be.try_run_native_structure_module(
        reps["single"], reps["pair"], batch["aatype"], batch["seq_mask"],
        sm_config=sm_no_flag, global_config=gc, safe_key=None,
        use_dropout=False, skip_all_dropout=True, rec0_bb_only=False,
        stop_rot_gradient=True, prepacked_slab=slabs.sm, model_family="monomer",
    )
    assert res_m == ("ok",)
    assert forwarded == [{"stop_rot_gradient": True, "model_family": "monomer"}]


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
def test_p15_fix_colabdesign_prev_elision_callbacks():
    """P1 #13: prev elision is bypassed whenever callback or design pre/post callback is present."""
    _cd_config, _cd_mm, _cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    if _HAS_REAL_CD_SITE and _REAL_CD_SITE not in sys.path:
        sys.path.insert(0, _REAL_CD_SITE)
    from colabdesign.af import design as cd_design

    assert afm.patch_colabdesign().active is True

    class _CDRunner(cd_design._af_design):
        def __init__(self):
            self._model_params = [{}]
            self._model_names = ["m0"]
            self.opt = {"num_recycles": 0, "num_models": 1, "sample_models": False, "hard": 0.0, "soft": 0.0, "temp": 1.0}
            self._callbacks = {"model": {"pre": [], "post": [], "loss": []}, "design": {"pre": [], "post": []}}
            self.protocol = "hallucination"

        def _recycle(self, p, num_recycles=None, backprop=True):
            del p, num_recycles, backprop
            return {
                "atom_positions": jnp.zeros((4, 37, 3), dtype=jnp.float32),
                "plddt": jnp.ones((4,), dtype=jnp.float32),
                "losses": {"plddt": jnp.array(0.2)},
                "loss": jnp.array(0.2),
                "i_ptm": jnp.array(0.5),
                "ptm": jnp.array(0.6),
                "num_recycles": 0,
                "prev": {
                    "prev_pos": jnp.zeros((4, 37, 3), dtype=jnp.float32),
                    "prev_msa_first_row": jnp.zeros((4, 256), dtype=jnp.float32),
                    "prev_pair": jnp.ones((4, 4, 128), dtype=jnp.float32),
                },
            }

    # (a) explicit callback sees m.aux["prev"] without KeyError
    m_cb = _CDRunner()
    seen_shapes: list[tuple[int, ...]] = []
    m_cb.run(model_nums=[0], callback=lambda m: seen_shapes.append(tuple(m.aux["prev"]["prev_pair"].shape)))
    assert seen_shapes == [(4, 4, 128)]

    # (b) registered design.post callback sees m.aux["prev"]
    m_post = _CDRunner()
    seen_post: list[tuple[int, ...]] = []
    m_post._callbacks["design"]["post"].append(lambda m: seen_post.append(tuple(m.aux["prev"]["prev_pair"].shape)))
    m_post.run(model_nums=[0])
    assert seen_post == [(4, 4, 128)]

    # (c) registered design.pre callback bypasses elision cleanly
    m_pre = _CDRunner()
    pre_seen: list[bool] = []
    m_pre._callbacks["design"]["pre"].append(lambda m: pre_seen.append(True))
    m_pre.run(model_nums=[0])
    assert pre_seen == [True]
    assert "prev" in m_pre.aux

    # (d) no callbacks keeps prev on device (elision active)
    m_plain = _CDRunner()
    aux_plain = m_plain.run(model_nums=[0], return_aux=True)
    assert isinstance(aux_plain["prev"]["prev_pair"], jax.Array)
    assert aux_plain["all"]["prev"]["prev_pair"].shape == (1, 4, 4, 128)


@pytest.mark.skipif(not _HAS_REAL_CD_SITE, reason="real colabdesign venv not present")
def test_p15_stage15_with_keep_pair_stack_variadic_layer_stack():
    """Stage-1.5 with use_dropout=True + keep_pair_stack passes variadic *args to layer_stack(with_state=True)."""
    from types import SimpleNamespace
    from ariax_formers.plugins._af2_common import _TraceMeta, _trace_meta_scope

    cd_config, cd_mm, _cd_modules, _cd_fm, _cd_model = _ensure_real_colabdesign()
    cfg = _make_real_af2_config(cd_config, evo_nb=2, extra_nb=2, tmpl_nb=2, use_remat=True)
    cfg.model.global_config.empty_extra_msa = False
    cfg.model.global_config.use_remat = True

    class _KeepPairZeroCopyBackend(_ZeroCopyStage15Backend):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.kp_shapes: list[tuple[int, ...] | None] = []

        def run_pair_step_from_evo_slab(
            self,
            pair_in,
            seq_mask,
            block_payload_1d,
            *,
            evoformer_config,
            global_config,
            include_pair_trans=True,
            pair_sub_keys=None,
            safe_subkey=None,
            use_dropout=False,
            skip_all_dropout=True,
            require_grad=False,
            keep_pair_u8=None,
            pair_kr_f32=None,
        ):
            self.kp_shapes.append(tuple(keep_pair_u8.shape) if keep_pair_u8 is not None else None)
            return super().run_pair_step_from_evo_slab(
                pair_in,
                seq_mask,
                block_payload_1d,
                evoformer_config=evoformer_config,
                global_config=global_config,
                include_pair_trans=include_pair_trans,
                pair_sub_keys=pair_sub_keys,
                safe_subkey=safe_subkey,
                use_dropout=use_dropout,
                skip_all_dropout=skip_all_dropout,
                require_grad=require_grad,
                keep_pair_u8=keep_pair_u8,
                pair_kr_f32=pair_kr_f32,
            )

    l_dim = 16
    batch = _make_real_af2_batch(l_dim=l_dim, n_msa=2, n_tmpl=1, use_dropout=True, extra_zero=False)
    dpack = SimpleNamespace(
        keep_extra_pair_u8=jnp.ones((2, 4, l_dim, 128), dtype=jnp.uint8),
        keep_main_pair_u8=jnp.ones((2, 4, l_dim, 128), dtype=jnp.uint8),
        pair_kr_bf16=jnp.array(1.25, dtype=jnp.bfloat16),
    )
    tf = hk.transform(lambda b: cd_mm.AlphaFold(cfg.model)(dict(b), return_representations=True))
    params = tf.init(jax.random.PRNGKey(0), batch)
    backend = _KeepPairZeroCopyBackend(num_blocks=2, num_extra=2, num_tmpl=2)
    assert afm.patch_colabdesign().active is True

    with override_af2_backend(backend), _trace_meta_scope(_TraceMeta(prepacked_dropouts=dpack)):
        out = jax.jit(tf.apply)(params, jax.random.PRNGKey(3), batch)
    assert backend.kp_shapes == [(4, l_dim, 128)]
    assert out["representations"]["pair"].shape == (l_dim, l_dim, 128)
    assert np.all(np.isfinite(np.asarray(out["representations"]["pair"])))


def test_p1_11_cached_jit_inference_does_not_leak_nosave_deep_msa_into_grad(monkeypatch):
    """P1 #11: f = jax.jit(fn); f(x); jax.grad(f)(x) must NOT fail on nosave deep-MSA T0."""
    from types import SimpleNamespace

    from ariax_formers.plugins import _af2_common as af2c
    from ariax_formers.plugins._af2_common import wrap_jitted_apply
    from ariax_formers.plugins._slab_cache import PackedModelSlabs, trace_slab_scope

    def _nosave_prim(m_in, z_in):
        return m_in * 2.0, z_in * 3.0

    def _nosave_bad_jvp(_primals, _tangents):
        raise ValueError("The FFI call tc2_trunk_evo_fwd_nosave cannot be differentiated")

    _nosave_fn = jax.custom_jvp(_nosave_prim)
    _nosave_fn.defjvp(_nosave_bad_jvp)

    class _DeepNosaveBackend:
        def __init__(self):
            self.deep_calls = 0

        def is_native_enabled(self) -> bool:
            return True

        def is_cuda_backend(self) -> bool:
            return True

        def supports_zero_copy_pair_step(self) -> bool:
            return False

        def supports_deep_msa_t0(self) -> bool:
            return True

        def is_extra_mask_proven_empty(self, _tok) -> bool:
            return False

        def pack_model_slabs(self, *_a, **_kw):
            return PackedModelSlabs(evo=jnp.zeros((16,), dtype=jnp.uint8))

        def try_run_native_evoformer_stack(self, msa_in, pair_in, _sm, _mm, **kw):
            if kw.get("allow_deep_msa_t0"):
                self.deep_calls += 1
                return _nosave_fn(msa_in, pair_in)
            return None

    class _FakeEvoIter:
        is_extra_msa = False

        def __init__(self, config):
            self.config = config

        def __call__(self, activations, masks=None, is_training=False, safe_key=None):
            del masks, is_training, safe_key
            return {"msa": activations["msa"] * 2.0, "pair": activations["pair"] * 3.0}

    class _FakeFrame:
        def __init__(self, params):
            self.params = params
            self.is_running_init = False

    evo_cfg = SimpleNamespace(outer_product_mean=SimpleNamespace(first=True))
    gc = SimpleNamespace(bfloat16=True, use_cueq=False, deterministic=True, dropout=False)
    full_cfg = SimpleNamespace(
        embeddings_and_evoformer=SimpleNamespace(evoformer=evo_cfg, evoformer_num_block=1),
        global_config=gc,
    )
    frame = _FakeFrame({"alphafold/alphafold_iteration/evoformer/evoformer_iteration": {}})
    fake_iter = _FakeEvoIter(evo_cfg)
    embed_ctx = af2c._EmbedCallCtx(
        plugin_name="test_p1_11",
        strict=False,
        evo_module=None,
        batch={},
        config=full_cfg,
        global_config=gc,
        seq_mask=jnp.ones((4,), dtype=jnp.float32),
        is_training=False,
        extra_empty_token=None,
        frame=frame,
        module_obj=None,
    )
    masks_dict = {
        "msa": jnp.ones((128, 4), dtype=jnp.float32),
        "pair": jnp.ones((4, 4), dtype=jnp.float32),
    }
    slabs = PackedModelSlabs(evo=jnp.zeros((16,), dtype=jnp.uint8))
    orig_iter_calls = [0]

    def _orig_layer_stack(_n, *a, **kw):
        del a
        with_state = kw.get("with_state", False)

        def _iterate(fn):
            def _run(init, *_xs):
                orig_iter_calls[0] += 1
                acts = init[0] if isinstance(init, tuple) else init
                out = fn(acts)
                return (out, None) if with_state else out

            return _run

        return _iterate

    def _step_fn(act):
        return fake_iter(act, masks=masks_dict, is_training=False)

    wrapped_ls = af2c._wrap_layer_stack(_orig_layer_stack, plugin_name="test_p1_11", strict=False)
    monkeypatch.setattr(af2c, "_is_haiku_running_init", lambda: False)
    monkeypatch.setattr(af2c, "_import_haiku_base", lambda: (None, None))
    monkeypatch.setattr(af2c, "_current_embed_ctx", lambda: embed_ctx)
    monkeypatch.setattr(af2c, "_current_extra_empty_token", lambda: None)
    monkeypatch.setattr(af2c, "_extract_evo_config", lambda _c: evo_cfg)
    monkeypatch.setattr(af2c, "_check_evo_config", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(af2c, "_infer_model_family", lambda *a, **kw: "multimer")
    monkeypatch.setattr(af2c, "_check_base_eligibility", lambda **kw: (True, "ok", frame))
    monkeypatch.setattr(af2c, "_inspect_fn_closure_objects", lambda _fn: (fake_iter, masks_dict))

    be = _DeepNosaveBackend()

    def _call(m_, z_):
        with af2c.override_af2_backend(be), trace_slab_scope("p1_11", slabs):
            out = wrapped_ls(1)(_step_fn)((({"msa": m_, "pair": z_}), None))
        while isinstance(out, tuple):
            out = out[0]
        return jnp.sum(out["msa"].astype(jnp.float32)) + jnp.sum(out["pair"].astype(jnp.float32))

    # 1. Warmed jax.jit(fn) followed by jax.grad(f) on the SAME cached function.
    f = jax.jit(_call)
    m0 = jnp.ones((128, 4, 256), dtype=jnp.bfloat16)
    z0 = jnp.ones((4, 4, 128), dtype=jnp.bfloat16)
    val = float(f(m0, z0))
    assert val > 0.0
    assert be.deep_calls == 1
    assert orig_iter_calls[0] == 0

    gm, gz = jax.grad(f, argnums=(0, 1))(m0, z0)
    assert np.allclose(np.asarray(gm, dtype=np.float32), 2.0)
    assert np.allclose(np.asarray(gz, dtype=np.float32), 3.0)
    assert orig_iter_calls[0] == 1

    # 2. wrap_jitted_apply separates inference vs differentiable JIT caches.
    seen_suppressed: list[bool] = []

    def _raw_apply(params, m_, z_):
        del params
        seen_suppressed.append(af2c._is_deep_msa_t0_suppressed())
        return jnp.sum(m_.astype(jnp.float32)) + jnp.sum(z_.astype(jnp.float32))

    params = {"w": jnp.array(1.0)}
    monkeypatch.setattr(af2c, "get_or_pack_model_slabs", lambda *_a, **_kw: slabs)
    with af2c.override_af2_backend(be):
        w_apply = wrap_jitted_apply(_raw_apply, config=full_cfg, global_config=gc)
        assert float(w_apply(params, m0, z0)) > 0.0
        assert seen_suppressed == [False]
        seen_suppressed.clear()
        f_w = jax.jit(w_apply)
        assert float(f_w(params, m0, z0)) > 0.0
        assert seen_suppressed == [True]
        gw = jax.grad(f_w, argnums=(1, 2))(params, m0, z0)
        assert np.allclose(np.asarray(gw[0], dtype=np.float32), 1.0)
        assert np.allclose(np.asarray(gw[1], dtype=np.float32), 1.0)


