"""Phase 1 Option-1 dual-DSO split verification suite (CPU-only, zero GPU)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ariax_formers.core.paths import csrc_root
import ariax_formers.jax as afm_jax
from ariax_formers.jax import build as trunk_build


def _cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "Need a C++20 host compiler (clang++ or g++)"
    return cxx


def _cc() -> str:
    cc = shutil.which("clang") or shutil.which("gcc")
    assert cc, "Need a C11 compiler (clang or gcc)"
    return cc


def test_dso_split_header_and_source_hygiene():
    root = csrc_root()
    api_h = (root / "core" / "abi" / "afm_core_api.h").read_text(encoding="utf-8")
    api_cpp = (root / "core" / "core" / "afm_core_api.cpp").read_text(encoding="utf-8")
    ffi_cpp = (root / "jax_ffi" / "trunk_ffi.cpp").read_text(encoding="utf-8")
    core_ver = (root / "core" / "abi" / "afm_core.ver").read_text(encoding="utf-8")
    ffi_ver = (root / "jax_ffi" / "afm_jax_ffi.ver").read_text(encoding="utf-8")

    # Zero framework headers in core API header or implementation.
    forbidden_fw = re.compile(r'#\s*include\s*[<"](xla/|jax/|torch/|ATen/|c10/|pybind11/)', re.I)
    assert not forbidden_fw.search(api_h)
    assert not forbidden_fw.search(api_cpp)

    # Zero CUDA headers in afm_core_api.h and trunk_ffi.cpp.
    forbidden_cuda_hdr = re.compile(r'#\s*include\s*[<"](cuda|cublas)', re.I)
    assert not forbidden_cuda_hdr.search(api_h)
    assert not forbidden_cuda_hdr.search(ffi_cpp)

    # Zero internal core/engine includes in thin JAX FFI adapter.
    forbidden_core_internal = re.compile(r'#\s*include\s*[<"]\.\./(core|engine)/')
    assert not forbidden_core_internal.search(ffi_cpp)

    # Zero direct cuda*( or cublas*( calls anywhere in trunk_ffi.cpp.
    assert not re.search(r"\bcuda[A-Z]\w*\s*\(", ffi_cpp)
    assert not re.search(r"\bcublas[A-Z]\w*\s*\(", ffi_cpp)

    # Version script hygiene: afm_core.ver must never wildcard tc2_trunk_*_ffi.
    assert "afm_core_*;" in core_ver
    assert "tc2_trunk_*;" not in core_ver
    assert "tc2_trunk_tmpl64_*;" not in core_ver
    assert "tc2_trunk_extra_msa_*;" not in core_ver
    assert "tc2_trunk_sm_*;" not in core_ver
    assert "_ffi" not in re.sub(r"/\*.*?\*/", "", core_ver, flags=re.S)
    assert "afm_jax_ffi_*;" in ffi_ver
    assert "tc2_trunk_*_ffi;" in ffi_ver

    # AFM_FP8 takes strict precedence over BC2_CUDA_FP8 in afm_core_api.cpp.
    assert 'ariax_formers::afm_getenv("AFM_FP8", "BC2_CUDA_FP8")' in api_cpp


def test_core_host_compile_all_six_arches_and_selftest(tmp_path):
    root = csrc_root()
    repo_root = root.parent
    abi_dir = root / "core" / "abi"
    core_dir = root / "core" / "core"
    engine_dir = root / "core" / "engine"
    tables_dir = root / "core" / "ops_tables"
    selftest_src = repo_root / "tests" / "csrc" / "tc2_host_selftest.cpp"
    cc = _cc()
    cxx = _cxx()

    # C11 clean parse of afm_core_api.h.
    c_chk = tmp_path / "check_core_api.c"
    c_chk.write_text('#include "afm_core_api.h"\nint main(void) { return (int)AFM_CORE_API_VERSION - 3; }\n')
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{abi_dir}", "-fsyntax-only", str(c_chk)],
        check=True,
    )

    core_cpps = [
        *sorted(core_dir.glob("*.cpp")),
        *sorted(engine_dir.glob("*.cpp")),
        *sorted(tables_dir.glob("*.cpp")),
    ]
    assert (core_dir / "afm_core_api.cpp") in core_cpps

    for aid in (80, 86, 89, 90, 100, 120):
        # An explicit zero must keep CUDA headers out of these host translation units.
        for src in (
            core_dir / "afm_core_api.cpp",
            engine_dir / "evoformer_48.cpp",
            engine_dir / "aux_evo_engine.cpp",
        ):
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=0", f"-DTC2_ARCH_ID={aid}",
                    f"-I{abi_dir}", f"-I{core_dir}",
                    "-c", str(src),
                    "-o", str(tmp_path / f"{src.stem}_nocuda_{aid}.o"),
                ],
                check=True,
            )
        # All core host TUs under non-CUDA CPU build.
        for src in core_cpps:
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}",
                    f"-I{abi_dir}", f"-I{core_dir}",
                    "-c", str(src),
                    "-o", str(tmp_path / f"{aid}_{src.stem}.o"),
                ],
                check=True,
            )

    # Link and execute tc2_host_selftest on SM90a and SM120a.
    for aid in (90, 120):
        exe = tmp_path / f"selftest_{aid}"
        subprocess.run(
            [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-DTC2_ARCH_ID={aid}",
                f"-I{abi_dir}", f"-I{core_dir}",
                str(selftest_src),
                str(tmp_path / f"{aid}_tc2_tape_planner.o"),
                "-o", str(exe),
            ],
            check=True,
        )
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "tc2_host_selftest: ALL PASSED" in res.stdout


def test_afm_core_api_cuda_branches_syntax_clean_sm90_and_sm120(tmp_path):
    """Compile afm_core_api.cpp with -DTC2_HAS_CUDA=1 against a stub cuda_runtime.h."""
    stub_inc = tmp_path / "cuda_stub"
    stub_inc.mkdir()
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaStreamCaptureStatus;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaEventDisableTiming = 2,
  cudaStreamNonBlocking = 1,
  cudaStreamCaptureStatusNone = 0,
  cudaMemcpyDeviceToDevice = 3,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
inline cudaError_t cudaGetDevice(int*) { return 0; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaDeviceSynchronize(void) { return 0; }
inline cudaError_t cudaMemGetInfo(size_t*, size_t*) { return 0; }
inline cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return 0; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*) { return 0; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
inline cudaError_t cudaMalloc(void**, size_t) { return 0; }
inline cudaError_t cudaFree(void*) { return 0; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
inline cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { return 0; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return 0; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
""",
        encoding="utf-8",
    )
    root = csrc_root()
    cxx = _cxx()
    for aid in (90, 120):
        subprocess.run(
            [
                cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                "-Wall", "-Wextra", "-Werror",
                "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={aid}",
                f"-I{root / 'core' / 'abi'}",
                f"-I{root / 'core' / 'core'}",
                f"-I{stub_inc}",
                "-c", str(root / "core" / "core" / "afm_core_api.cpp"),
                "-o", str(tmp_path / f"api_cuda_{aid}.o"),
            ],
            check=True,
        )


def test_trunk_ffi_compiles_with_real_jax_headers_and_nm_audit(tmp_path):
    jax_ffi = pytest.importorskip("jax.ffi")
    from ariax_formers.jax import trunk_ops

    root = csrc_root()
    cxx = _cxx()
    obj = tmp_path / "trunk_ffi.o"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
            "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}",
            "-isystem", str(jax_ffi.include_dir()),
            "-c", str(root / "jax_ffi" / "trunk_ffi.cpp"),
            "-o", str(obj),
        ],
        check=True,
    )

    undef_proc = subprocess.run(["nm", "-u", str(obj)], capture_output=True, text=True, check=True)
    undefs = [line.strip().lstrip("_") for line in undef_proc.stdout.splitlines() if line.strip()]

    # ZERO undefined cuda*, cublas*, or tc2_trunk_* symbols.
    bad = [s for s in undefs if re.search(r"^(cuda|cublas|tc2_trunk_)", s, re.I)]
    assert bad == [], f"Unexpected CUDA/cuBLAS/tc2_trunk undefined symbols in trunk_ffi.o: {bad}"

    # Every project undefined symbol must be afm_core_*.
    afm_undefs = sorted({s for s in undefs if s.startswith("afm_core_")})
    assert len(afm_undefs) >= 15
    api_h = (root / "core" / "abi" / "afm_core_api.h").read_text(encoding="utf-8")
    for sym in afm_undefs:
        assert re.search(rf"\b{re.escape(sym)}\s*\(", api_h), f"{sym} missing from afm_core_api.h"

    # All 27 tc2_trunk_*_ffi handler symbols defined globally in trunk_ffi.o.
    def_proc = subprocess.run(["nm", "-g", str(obj)], capture_output=True, text=True, check=True)
    defined_t = set()
    for line in def_proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "T":
            defined_t.add(parts[2].lstrip("_"))
    expected_ffi = {sym for _base, sym in trunk_ops._PAIR_TARGETS}
    assert len(expected_ffi) == 31
    assert expected_ffi == {s for s in defined_t if s.startswith("tc2_trunk_") and s.endswith("_ffi")}


def test_core_c_abi_runtime_smoke_cpu(tmp_path):
    """Link and call non-CUDA afm_core_* + tc2_trunk_* symbols via ctypes on CPU."""
    root = csrc_root()
    cxx = _cxx()
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = tmp_path / f"libafm_core_cpu{suffix}"
    sources = [
        root / "core" / "core" / "afm_core_api.cpp",
        root / "core" / "core" / "tc2_external_tape_pool.cpp",
        root / "core" / "core" / "tc2_tape_planner.cpp",
        root / "core" / "engine" / "structure_module.cpp",
        root / "core" / "ops_tables" / "sm80_table.cpp",
        root / "core" / "ops_tables" / "sm90a_table.cpp",
        root / "core" / "ops_tables" / "sm120a_table.cpp",
    ]
    # Provide minimal CPU stubs only for the two symbols implemented in CUDA-adjacent TUs.
    stub_cpp = tmp_path / "cpu_stub.cpp"
    stub_cpp.write_text(
        """#include "tc2_trunk_abi.h"
#include "tc2_arch_ops.h"
#include "tc2_trunk_internal.hpp"
extern "C" Tc2Status tc2_trunk_extra_msa_scratch_bytes(uint32_t, uint32_t, const Tc2TapePlan*, uint64_t* out) {
  if (!out) return TC2_ERR_INVALID_ARG;
  *out = 4096ULL;
  return TC2_OK;
}
extern "C" Tc2Status tc2_trunk_get_arch_ops(uint32_t arch_id, const Tc2ArchOps** out_ops) {
  if (!out_ops) return TC2_ERR_INVALID_ARG;
  if (arch_id == TC2_ARCH_SM120A) { *out_ops = tc2::trunk::tc2_get_arch_ops_sm120a(); return TC2_OK; }
  if (arch_id == TC2_ARCH_SM90A) { *out_ops = tc2::trunk::tc2_get_arch_ops_sm90a(); return TC2_OK; }
  *out_ops = tc2::trunk::tc2_get_arch_ops_sm80(arch_id);
  return *out_ops ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}
""",
        encoding="utf-8",
    )
    flag_shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden", flag_shared,
            "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}", f"-I{root / 'core' / 'core'}",
            *[str(s) for s in sources], str(stub_cpp),
            "-o", str(lib_path),
        ],
        check=True,
    )
    lib = trunk_build.load_trunk_library(lib_path)
    lib.afm_core_api_version.restype = ctypes.c_uint32
    lib.afm_core_compiled_arch_id.restype = ctypes.c_uint32
    lib.afm_core_status_str.argtypes = [ctypes.c_int]
    lib.afm_core_status_str.restype = ctypes.c_char_p
    lib.afm_core_weight_slab_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.afm_core_weight_slab_bytes.restype = ctypes.c_uint64
    lib.afm_core_sm_weight_slab_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    lib.afm_core_sm_weight_slab_bytes.restype = ctypes.c_int
    lib.afm_core_check_full_evo_slab.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
    ]
    lib.afm_core_check_full_evo_slab.restype = ctypes.c_int
    lib.tc2_trunk_weight_slab_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.tc2_trunk_weight_slab_bytes.restype = ctypes.c_uint64

    assert lib.afm_core_api_version() == 3
    assert lib.afm_core_compiled_arch_id() == 120
    assert lib.afm_core_status_str(0) == b"TC2_OK"
    slab_48 = int(lib.afm_core_weight_slab_bytes(120, 48))
    assert slab_48 > 0
    assert slab_48 == int(lib.tc2_trunk_weight_slab_bytes(120, 48))
    sm_bytes = ctypes.c_uint64(0)
    assert lib.afm_core_sm_weight_slab_bytes(ctypes.byref(sm_bytes)) == 0
    assert sm_bytes.value > 0
    # Alignment/provenance check rejects unaligned and non-full-evo slabs.
    assert lib.afm_core_check_full_evo_slab(None, 0x1000, slab_48, slab_48, 1) == 0
    assert lib.afm_core_check_full_evo_slab(None, 0x1000, slab_48, slab_48, 0) == 1
    assert lib.afm_core_check_full_evo_slab(None, 0x1008, slab_48, slab_48, 1) == 1


def test_build_py_digests_and_link_commands(tmp_path, monkeypatch):
    # core_source_digest MUST be independent of JAX version and csrc/jax_ffi/ changes.
    c1 = trunk_build.core_source_digest(arch_tag="sm120a", host_cxx_tag="g++", cuda_tag="12.8")
    c2 = trunk_build.core_source_digest(arch_tag="sm120a", host_cxx_tag="g++", cuda_tag="12.8")
    assert c1 == c2 and len(c1) == 16

    fake_ffi = tmp_path / "jax_ffi"
    fake_ffi.mkdir()
    (fake_ffi / "trunk_ffi.cpp").write_text("// v1\n", encoding="utf-8")
    (fake_ffi / "afm_jax_ffi.ver").write_text("AFM_JAX_FFI_1.0 { global: *; };\n", encoding="utf-8")
    f1 = trunk_build.jax_ffi_source_digest(
        ffi_dir=fake_ffi, core_digest=c1, arch_tag="sm120a",
        jax_tag="0.11.0", jaxlib_tag="0.11.0",
    )
    f_jax_bump = trunk_build.jax_ffi_source_digest(
        ffi_dir=fake_ffi, core_digest=c1, arch_tag="sm120a",
        jax_tag="0.11.2", jaxlib_tag="0.11.2",
    )
    f_core_bump = trunk_build.jax_ffi_source_digest(
        ffi_dir=fake_ffi, core_digest="0123456789abcdef", arch_tag="sm120a",
        jax_tag="0.11.0", jaxlib_tag="0.11.0",
    )
    assert f1 != f_jax_bump
    assert f1 != f_core_bump

    (fake_ffi / "trunk_ffi.cpp").write_text("// v2\n", encoding="utf-8")
    f_src_bump = trunk_build.jax_ffi_source_digest(
        ffi_dir=fake_ffi, core_digest=c1, arch_tag="sm120a",
        jax_tag="0.11.0", jaxlib_tag="0.11.0",
    )
    assert f1 != f_src_bump

    # Core link command: soname, cudart shared, cublas only (NO cublasLt, NO -lcuda).
    core_so = tmp_path / f"libariax_formers_core_sm120a_{c1}.so"
    core_cmd = trunk_build.core_cuda_link_command(
        "/usr/local/cuda/bin/nvcc",
        ["-gencode=arch=compute_120a,code=sm_120a"],
        ["a.o"],
        core_so,
        soname=core_so.name,
        host_cxx="g++",
        is_linux_elf=True,
        cudart_args=["-cudart", "shared"],
        cuda_lib_args=["-L", "/usr/local/cuda/lib64", "-l:libcublas.so.13"],
    )
    assert "-cudart" in core_cmd and "shared" in core_cmd
    assert f"-soname,{core_so.name}" in core_cmd
    assert "--exclude-libs,ALL" in core_cmd
    assert any("afm_core.ver" in tok for tok in core_cmd)
    assert not any("cublasLt" in tok for tok in core_cmd)
    assert "-lcuda" not in core_cmd

    # JAX FFI link command: plain g++, -l:<core_so>, $ORIGIN rpath, ZERO cudart/cublas.
    ffi_so = tmp_path / f"libariax_formers_jax_ffi_sm120a_0.11.2_{f1}.so"
    ffi_cmd = trunk_build.jax_ffi_link_command(
        "g++", ["trunk_ffi.o"], core_so, ffi_so, is_linux_elf=True,
    )
    assert ffi_cmd[0] == "g++"
    assert "nvcc" not in ffi_cmd[0]
    assert f"-L{core_so.parent}" in ffi_cmd
    assert f"-l:{core_so.name}" in ffi_cmd
    assert "-Wl,-rpath,$ORIGIN" in ffi_cmd
    assert "-Wl,--exclude-libs,ALL" in ffi_cmd
    assert any("afm_jax_ffi.ver" in tok for tok in ffi_cmd)
    joined = " ".join(ffi_cmd)
    assert "cudart" not in joined and "cublas" not in joined and "-lcuda" not in joined

    # Co-location and build_trunk_libs / build_trunk_lib wrappers.
    monkeypatch.setattr(trunk_build, "build_core_lib", lambda cc=None, force=False: core_so)
    monkeypatch.setattr(
        trunk_build, "build_jax_ffi_lib",
        lambda cc=None, core_so_path=None, force=False: Path(core_so_path).parent / ffi_so.name,
    )
    got_core, got_ffi = trunk_build.build_trunk_libs(cc=(12, 0))
    assert got_core == core_so
    assert got_ffi.parent == got_core.parent
    assert trunk_build.build_trunk_lib(cc=(12, 0)) == got_ffi
    assert trunk_build.build_trunk_extension(cc=(12, 0), with_ffi=True) == got_ffi
    assert trunk_build.build_trunk_extension(cc=(12, 0), with_ffi=False) == got_core

    # Verify lazy package exports in ariax_formers.jax (split framework-neutral build vs JAX trunk_ops).
    build_exports = (
        "build_core_lib", "build_jax_ffi_lib", "build_trunk_libs", "build_trunk_lib",
        "core_source_digest", "jax_ffi_source_digest", "load_trunk_libs",
    )
    jax_exports = ("ensure_trunk_registered", "try_run_native_structure_module")
    for name in (*build_exports, *jax_exports):
        assert name in afm_jax.__all__
    for name in build_exports:
        assert callable(getattr(afm_jax, name))
    pytest.importorskip("jax")
    for name in jax_exports:
        assert callable(getattr(afm_jax, name))


def test_trunk_ops_dual_dso_registration_and_stop_rot_gradient(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    from ariax_formers.core import cuda_env
    from ariax_formers.jax import trunk_ops

    load_order: list[str] = []
    registered: list[tuple[str, object, bool]] = []

    core_so = tmp_path / "libariax_formers_core_sm120a_0123456789abcdef.so"
    ffi_so = tmp_path / "libariax_formers_jax_ffi_sm120a_0.11.2_fedcba9876543210.so"
    core_so.write_bytes(b"")
    ffi_so.write_bytes(b"")

    class _FakeFn:
        def __init__(self, impl):
            self._impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._impl(*args)

    class _FakeCoreLib:
        def __init__(self):
            self.warmed = 0
            self.afm_core_api_version = _FakeFn(lambda: 3)
            self.tc2_trunk_warmup = _FakeFn(self._warmup)
            self.tc2_trunk_warmup_dev = _FakeFn(self._warmup_dev)
            self.tc2_trunk_meta = _FakeFn(lambda *a: 0)
            self.tc2_trunk_extra_scratch_bytes = _FakeFn(lambda *a: 0)
            self.tc2_trunk_weight_slab_bytes = _FakeFn(lambda *a: 0)

        def _warmup(self):
            self.warmed += 1
            return 0

        def _warmup_dev(self, _dev):
            self.warmed += 1
            return 0

    class _FakeFfiLib:
        def __getattr__(self, name):
            if name.endswith("_ffi"):
                return f"sym:{name}"
            raise AttributeError(name)

    fake_core = _FakeCoreLib()
    fake_ffi = _FakeFfiLib()

    def _fake_load(c_path, f_path):
        load_order.extend([str(c_path), str(f_path)])
        return fake_core, fake_ffi

    monkeypatch.setattr(cuda_env, "_preload_nvidia_pip_libs", lambda: None)
    monkeypatch.setattr(trunk_build, "build_trunk_libs", lambda cc=None, force=False: (core_so, ffi_so))
    monkeypatch.setattr(trunk_build, "load_trunk_libs", _fake_load)
    monkeypatch.setattr(trunk_ops.jax.ffi, "pycapsule", lambda fn: ("cap", fn))
    monkeypatch.setattr(
        trunk_ops.jax.ffi,
        "register_ffi_target",
        lambda name, cap, platform="CUDA", traits=None: registered.append((name, cap, traits is not None)),
    )
    monkeypatch.setattr(trunk_ops, "_gpu_device_for_ordinal", lambda _d: None)
    monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "cpu")

    # Reset caches for isolated test key (sm120a, 99).
    key = ("sm120a", 99)
    for store in (
        trunk_ops._LIBS, trunk_ops._FFI_LIBS, trunk_ops._CORE_SO_PATHS, trunk_ops._SO_PATHS,
        trunk_ops._WARMED_ENGINES,
    ):
        store.pop(key, None)
    for s in (
        trunk_ops._WARMED, trunk_ops._BLAS_WARMED, trunk_ops._AUX_WARMED,
        trunk_ops._FP8_WARMED, trunk_ops._CAPTURE_READY, trunk_ops._CPU_MOCK_CMD_READY,
    ):
        s.discard(key)

    ret_lib, arch_tag, dev_ord = trunk_ops.ensure_trunk_registered(cc=(12, 0), device_ordinal=99, cmdbuf=True)
    assert ret_lib is fake_core
    assert (arch_tag, dev_ord) == key
    assert load_order == [str(core_so), str(ffi_so)]
    assert fake_core.warmed == 1

    non_cmd = [r for r in registered if not r[2]]
    cmd = [r for r in registered if r[2]]
    assert len(non_cmd) == 31
    assert len(cmd) == 31
    expected_caps = {("cap", f"sym:{sym}") for _b, sym in trunk_ops._PAIR_TARGETS}
    assert {r[1] for r in non_cmd} == expected_caps
    assert {r[1] for r in cmd} == expected_caps

    # Verify stop_rot_gradient wiring in try_run_native_structure_module.
    captured_stop_rot: list[bool] = []
    monkeypatch.setattr(trunk_ops, "native_sm_enabled", lambda: True)
    monkeypatch.setattr(trunk_ops.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(
        trunk_ops, "trunk_structure_module",
        lambda *a, **kw: captured_stop_rot.append(kw["stop_rot_gradient"]) or ("ok",),
    )

    def _make_cfg(stop_val=None):
        d = {"stop_rot_gradient": stop_val} if stop_val is not None else {}
        return SimpleNamespace(
            num_layer=8, num_channel=384, num_head=12, num_scalar_qk=16, num_scalar_v=16,
            num_point_qk=4, num_point_v=8, num_layer_in_transition=3,
            sidechain=SimpleNamespace(num_channel=128, num_residual_block=2),
            dropout=trunk_ops.prng_pack.RATE_SM, position_scale=20.0,
            get=d.get,
        )

    import numpy as np
    s_in = np.zeros((4, 384), dtype=np.float32)
    p_in = np.zeros((4, 4, 128), dtype=np.float32)
    aa = np.zeros((4,), dtype=np.int32)
    sm = np.ones((4,), dtype=np.float32)

    common = dict(
        global_config={"use_cueq": False}, safe_key=None, use_dropout=False,
        skip_all_dropout=True, rec0_bb_only=False, prepacked_slab=np.zeros((1,), dtype=np.uint8),
    )
    trunk_ops.try_run_native_structure_module(s_in, p_in, aa, sm, sm_config=_make_cfg(), **common)
    trunk_ops.try_run_native_structure_module(s_in, p_in, aa, sm, sm_config=_make_cfg(True), **common)
    trunk_ops.try_run_native_structure_module(
        s_in, p_in, aa, sm, sm_config=_make_cfg(True), stop_rot_gradient=False, **common
    )
    trunk_ops.try_run_native_structure_module(
        s_in, p_in, aa, sm, sm_config=_make_cfg(False), stop_rot_gradient=True, **common
    )
    assert captured_stop_rot == [False, True, False, True]
