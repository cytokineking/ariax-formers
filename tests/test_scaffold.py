"""Phase 0 structural, contract, ABI, and regression tests for ariax-formers."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

import ariax_formers as afm
from ariax_formers.cli import build_accel_env
from ariax_formers.core import cuda_env, env as afm_env
from ariax_formers.core.paths import csrc_root, hook_dir
from ariax_formers.jax import prng_compat
from ariax_formers.plugins import ordered_trigger_map
from ariax_formers.plugins._slab_cache import (
    HostSlabCache,
    PackedModelSlabs,
    current_trace_slabs,
    trace_slab_scope,
)


def test_public_api_and_plugins_registered():
    plugins = afm.list_plugins()
    for expected in ("alphafold2", "alphafold3", "bindcraft2", "colabdesign", "colabfold", "mpnn"):
        assert expected in plugins
    for removed in ("freebindcraft", "protein_hunter", "esmfold2_pipeline"):
        assert removed not in plugins
    status = afm.get_status()
    assert status["version"] == afm.__version__
    assert status["fp8_opt_in"] is False
    assert status["sm_tf32_opt_in"] is False
    assert status["cmdbuf_enabled"] is True


def test_env_precedence_and_exact_opt_in(monkeypatch):
    for var in (
        "AFM_DISABLE",
        "AFM_NATIVE_TRUNK",
        "BC2_CUDA_NATIVE_TRUNK",
        "AFM_FP8",
        "BC2_CUDA_FP8",
        "AFM_SM_TF32",
        "BC2_CUDA_NATIVE_SM_TF32",
    ):
        monkeypatch.delenv(var, raising=False)

    assert afm_env.native_trunk_enabled() is True
    assert afm_env.fp8_opt_in_enabled() is False
    assert afm_env.sm_tf32_opt_in_enabled() is False

    # Legacy alias works when AFM_* is unset.
    monkeypatch.setenv("BC2_CUDA_FP8", "1")
    assert afm_env.fp8_opt_in_enabled() is True

    # Canonical AFM_* takes strict precedence over legacy alias.
    monkeypatch.setenv("AFM_FP8", "0")
    assert afm_env.fp8_opt_in_enabled() is False

    # Exact raw "1" only: whitespace-padded or truthy strings MUST NOT opt in.
    monkeypatch.setenv("AFM_FP8", " 1 ")
    assert afm_env.fp8_opt_in_enabled() is False
    monkeypatch.setenv("AFM_FP8", "true")
    assert afm_env.fp8_opt_in_enabled() is False
    monkeypatch.setenv("AFM_SM_TF32", " 1 ")
    assert afm_env.sm_tf32_opt_in_enabled() is False

    # Global disable overrides native trunk enable.
    monkeypatch.setenv("AFM_DISABLE", "1")
    assert afm_env.native_trunk_enabled() is False


def test_accel_env_prepends_hook_without_duplicates():
    base = {"PYTHONPATH": "/existing/one" + os.pathsep + str(hook_dir())}
    env = build_accel_env(base, targets="colabfold,colabdesign", strict=True)
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(hook_dir())
    assert parts.count(str(hook_dir())) == 1
    assert "/existing/one" in parts
    assert env["AFM_AUTO_PATCH"] == "colabfold,colabdesign"
    assert env["AFM_AUTO_PATCH_STRICT"] == "1"


def test_csrc_core_has_zero_framework_headers():
    """Architectural invariant: csrc/core/ must NEVER include XLA, JAX, or PyTorch headers."""
    core_dir = csrc_root() / "core"
    assert core_dir.is_dir()
    forbidden = re.compile(
        r'#\s*include\s*[<"](xla/|jax/|torch/|ATen/|c10/|pybind11/)',
        re.IGNORECASE,
    )
    exts = {".h", ".hpp", ".cuh", ".c", ".cc", ".cpp", ".cu", ".inc"}
    for path in core_dir.rglob("*"):
        if path.is_file() and path.suffix in exts:
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not forbidden.search(text), f"Forbidden framework include in {path}"


def test_python_package_has_zero_bindcraft_imports():
    """Architectural invariant: ariax_formers must never depend on bindcraft.* imports."""
    pkg_dir = Path(afm.__file__).resolve().parent
    forbidden = re.compile(r"^\s*(from\s+bindcraft\b|import\s+bindcraft\b)", re.MULTILINE)
    for path in pkg_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not forbidden.search(text), f"Forbidden bindcraft import in {path}"


def test_sitecustomize_chains_existing_and_imports_stdlib_cleanly(tmp_path):
    """P0 #1 & P1 #10 regression: chained sitecustomize + ordinary imports (json) never recurse."""
    prior_dir = tmp_path / "prior_site"
    prior_dir.mkdir()
    marker = tmp_path / "prior_ran.txt"
    (prior_dir / "sitecustomize.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('chained')\n",
        encoding="utf-8",
    )

    pkg_parent = str(Path(afm.__file__).resolve().parent.parent)
    base_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(prior_dir), pkg_parent]),
    }
    env = build_accel_env(base_env, targets="auto", strict=False)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, json, dataclasses, ariax_formers; "
                "finders = [type(f).__name__ for f in sys.meta_path]; "
                "assert '_AriaxAutoPatchFinder' in finders, finders; "
                "assert json.dumps({'ok': True}) == '{\"ok\": true}'; "
                "print('OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"
    assert marker.read_text(encoding="utf-8") == "chained"

    # Overlapping triggers preserve ordered candidates (colabfold before alphafold2).
    tmap = ordered_trigger_map()
    names = [name for name, _ in tmap["alphafold.model.modules_multimer"]]
    assert names == ["colabfold", "alphafold2"]


def test_cuda_env_and_safekey_pytree(monkeypatch):
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_FAST_KERNELS", raising=False)
    monkeypatch.delenv("BC2_FAST_KERNELS", raising=False)

    assert cuda_env.fast_kernels_enabled() is True
    with cuda_env.fast_kernels_context(False):
        assert cuda_env.fast_kernels_enabled() is False
    assert cuda_env.fast_kernels_enabled() is True

    assert cuda_env._parse_cc((9, 0)) == (9, 0)
    assert cuda_env._parse_cc(120) == (12, 0)
    assert cuda_env._parse_cc("8.9") == (8, 9)
    assert cuda_env._parse_cc(None) == (0, 0)

    class _DummyCallerKey:
        def __init__(self, k):
            self._key = k

    wrapped = prng_compat.wrap_like_safekey(_DummyCallerKey("orig"), "next")
    assert isinstance(wrapped, _DummyCallerKey)
    assert wrapped._key == "next"

    sk = prng_compat.SafeKey("k0")
    assert sk.get() == "k0"
    with pytest.raises(RuntimeError):
        sk.get()

    # P1 #9 regression: verify direct SafeKey and PackedModelSlabs are real JAX PyTrees.
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    sk_jax = prng_compat.SafeKey(jnp.array([0, 1], dtype=jnp.uint32))
    slabs = PackedModelSlabs(evo=jnp.zeros((4,), dtype=jnp.uint8), arch_id=120, model_family="multimer")
    out_sk, out_slabs = jax.eval_shape(lambda k, s: (k, s), sk_jax, slabs)
    assert isinstance(out_sk, prng_compat.SafeKey)
    assert isinstance(out_slabs, PackedModelSlabs)
    assert out_slabs.arch_id == 120
    assert out_slabs.model_family == "multimer"
    assert out_slabs.evo.shape == (4,)


def test_two_tier_slab_cache_immune_to_id_reuse():
    """P0 #2 regression: successive dicts/arrays reusing CPython addresses NEVER alias."""
    cache = HostSlabCache(max_entries=8)
    calls = 0

    def _build(tag: str) -> PackedModelSlabs:
        nonlocal calls
        calls += 1
        return PackedModelSlabs(evo=tag, arch_id=120)

    # Same live arrays -> cache hit.
    w1 = np.ones((4,), dtype=np.float32)
    p1 = {"layer": {"w": w1}}
    s1 = cache.get_or_build(p1, device_id="gpu0", arch_id=120, model_family="multimer", builder=lambda: _build("m1"))
    s1_hit = cache.get_or_build(p1, device_id="gpu0", arch_id=120, model_family="multimer", builder=lambda: _build("m1-dup"))
    assert s1 is s1_hit
    assert calls == 1

    # Different key structure with identical array leaf -> cache miss!
    p1_other_key = {"other_layer": {"w": w1}}
    s1_other = cache.get_or_build(
        p1_other_key, device_id="gpu0", arch_id=120, model_family="multimer", builder=lambda: _build("m1-other")
    )
    assert s1_other.evo == "m1-other"
    assert calls == 2

    # Dropping array leaf auto-evicts; creating fresh dicts/arrays across 16 iterations NEVER aliases!
    del p1, p1_other_key, w1
    gc.collect()
    assert len(cache) == 0

    seen_tags = []
    for i in range(16):
        arr = np.full((4,), float(i), dtype=np.float32)
        d = {"layer": {"w": arr}}
        sl = cache.get_or_build(
            d, device_id="gpu0", arch_id=120, model_family="multimer", builder=lambda idx=i: _build(f"iter-{idx}")
        )
        seen_tags.append(sl.evo)
        del d, arr
        gc.collect()
    assert seen_tags == [f"iter-{i}" for i in range(16)]
    assert len(cache) == 0

    # Non-weakrefable bare primitives bypass cache safely rather than aliasing.
    p_prim = {"w": [1, 2, 3]}
    a = cache.get_or_build(p_prim, device_id="gpu0", arch_id=120, model_family="multimer", builder=lambda: _build("p-a"))
    b = cache.get_or_build(p_prim, device_id="gpu0", arch_id=120, model_family="multimer", builder=lambda: _build("p-b"))
    assert a.evo == "p-a" and b.evo == "p-b"

    # Tier-2 trace scope nests and cleans up strictly on exit.
    assert current_trace_slabs() is None
    with trace_slab_scope("frame0", s1):
        assert current_trace_slabs("frame0") is s1
        assert current_trace_slabs("other") is None
    assert current_trace_slabs() is None


def test_csrc_phase0_headers_compile_and_reject_bad_packing(tmp_path):
    """P1 #11 regression: verify C11/C++20 -Werror (v2 & v1+v2) AND reject -fpack-struct=4."""
    cc = shutil.which("clang") or shutil.which("gcc")
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cc and cxx, "Need C/C++ compiler for ABI header gate"

    abi_dir = csrc_root() / "core" / "abi"
    core_dir = csrc_root() / "core" / "core"

    c_src = tmp_path / "check_abi.c"
    c_src.write_text('#include "afm_pairformer_abi.h"\nint main(void) { return 0; }\n')
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{abi_dir}", "-fsyntax-only", str(c_src)],
        check=True,
    )

    # Incompatible 4-byte packing MUST fail static_assert!
    bad_pack = subprocess.run(
        [cc, "-std=c11", "-fpack-struct=4", f"-I{abi_dir}", "-fsyntax-only", str(c_src)],
        capture_output=True,
        text=True,
    )
    assert bad_pack.returncode != 0, "ABI header must reject -fpack-struct=4"

    cpp_src = tmp_path / "check_abi.cpp"
    cpp_src.write_text(
        '#include "afm_pairformer_abi.h"\n'
        '#include "afm_env.hpp"\n'
        'int main() { return ariax_formers::afm_env_eq_1("AFM_NO_SUCH_VAR") ? 1 : 0; }\n'
    )
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{abi_dir}",
            f"-I{core_dir}",
            "-fsyntax-only",
            str(cpp_src),
        ],
        check=True,
    )


def test_sdist_manifest_includes_csrc_and_licenses():
    """P1 #8 regression: MANIFEST.in must graft csrc and LICENSES for sdist -> wheel builds."""
    repo_root = Path(afm.__file__).resolve().parent.parent.parent
    manifest_text = (repo_root / "MANIFEST.in").read_text(encoding="utf-8")
    assert "graft csrc" in manifest_text
    assert "graft LICENSES" in manifest_text
